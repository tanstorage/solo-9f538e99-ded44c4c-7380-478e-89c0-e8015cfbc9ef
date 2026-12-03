"""批号调度器：把一批片段编成组发给单槽后端，并在 OOM 时拆组重试。

关键规则（与需求一一对应）
--------------------------
1. 一个批号对应一个异步任务；初始把整批（≤12 段）作为一个组发出。
2. 调度端事先不知道后端帧数上限；只有收到后端 ``oom`` 终态才知道超限，
   响应里带 ``padded_total_frames`` 与 ``limit``。
3. OOM 且组内多于 1 段：按原序二等分拆成两个子组，**先连续提交两个子组**，
   它们会按提交顺序排到后端单槽 FIFO 的队尾（其他批号已在排队的组不受影响）。
4. OOM 且只剩 1 段：该段永久标记 ``failed``（单段仍超限）。
5. 只有 ``succeeded`` 组里的片段会被标记 done 并写入向量；拆组只覆盖尚未
   成功的下标，因此成功片段绝不会重算；每个片段在整批中至多有一个成功组。
6. 片段状态/向量在算完的那一刻即写入 store，``GET /api/batches/{id}`` 可即时取到。
"""
from __future__ import annotations

import asyncio
import logging
import math
import time
from typing import Any

import httpx

from .backend_client import BackendClient
from .config import ApiSettings
from .store import Batch, BatchStore, Dispatch

logger = logging.getLogger("speech.scheduler")

TERMINAL_BACKEND_STATUSES = {"succeeded", "oom", "error"}

#: 无法交付的向量原因：NON_FINITE_VECTOR 不是“组太大”导致的，拆组不会改善。
NON_RETRYABLE_CODES = {"NON_FINITE_VECTOR"}


def _undeliverable_vector_reason(
    vectors: list[Any], vector_dim: Any, expected_dim: int | None
) -> str | None:
    """返回向量不可交付的原因；可交付时返回 ``None``。

    规则：每个向量都必须有维度正确（长度等于后端声明的 ``vector_dim``，
    且 ``vector_dim`` 为正整数），各坐标均为有限浮点数（拒绝 NaN/±Inf/
    非数值）；若本批已有交付维度（``expected_dim``，来自同批此前成功的
    向量），还必须与之一致——保证同一批号下的向量维度始终统一。
    """
    if not vectors:
        return "后端未返回任何向量"
    if not isinstance(vector_dim, int) or isinstance(vector_dim, bool) or vector_dim <= 0:
        return f"后端声明的向量维度无效 ({vector_dim!r})"
    if expected_dim is not None and vector_dim != expected_dim:
        return f"向量维度 {vector_dim} 与本批已交付维度 {expected_dim} 不符"
    for idx, vector in enumerate(vectors):
        if not isinstance(vector, (list, tuple)):
            return f"第 {idx} 段向量不是数值数组"
        if len(vector) != vector_dim:
            return f"第 {idx} 段向量长度 {len(vector)} 与声明维度 {vector_dim} 不符"
        for pos, value in enumerate(vector):
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                return f"第 {idx} 段向量第 {pos} 个坐标不是数值"
            if not math.isfinite(float(value)):
                return f"第 {idx} 段向量第 {pos} 个坐标不是有限值 ({value!r})"
    return None


class Scheduler:
    def __init__(self, store: BatchStore, client: BackendClient, settings: ApiSettings) -> None:
        self.store = store
        self.client = client
        self.settings = settings
        self._tasks: set[asyncio.Task[None]] = set()

    # ---- 批号生命周期 -----------------------------------------------------
    def start_batch(self, batch: Batch) -> None:
        task = asyncio.create_task(self._run_batch(batch), name=f"batch-{batch.batch_id}")
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def shutdown(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        await self.client.aclose()

    async def _run_batch(self, batch: Batch) -> None:
        batch.status = "processing"
        logger.info("batch %s started with %d segments", batch.batch_id, len(batch.segments))
        try:
            await self._settle(batch, await self._submit(batch, list(range(len(batch.segments))), None))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # 调度侧兜底：避免批号永远停在 processing
            logger.exception("batch %s scheduler failure: %r", batch.batch_id, exc)
            for seg in batch.segments:
                if seg.status not in ("done", "failed"):
                    seg.status = "failed"
                    seg.error = f"SCHEDULER_ERROR: {exc!r}"
        finally:
            done = batch.succeeded_count
            failed = batch.failed_count
            if failed == 0:
                batch.status = "completed"
            elif done > 0:
                batch.status = "partial_failed"
            else:
                batch.status = "failed"
            batch.finished_at = time.time()
            logger.info(
                "batch %s finished: status=%s done=%d failed=%d dispatches=%d",
                batch.batch_id, batch.status, done, failed, len(batch.dispatches),
            )

    # ---- 分组提交与结果等待 ----------------------------------------------
    async def _submit(
        self,
        batch: Batch,
        indices: list[int],
        parent_group_id: str | None,
    ) -> Dispatch:
        seq = batch.next_seq()
        group_id = f"{batch.batch_id}-g{seq:02d}"
        dispatch = Dispatch(
            seq=seq,
            group_id=group_id,
            indices=list(indices),
            parent_group_id=parent_group_id,
            submitted_at=time.time(),
            status="submitted",
        )
        batch.dispatches.append(dispatch)

        items = [
            {"key": f"{batch.batch_id}:{idx}", "frames": batch.segments[idx].frames}
            for idx in indices
        ]
        await self.client.submit_group(group_id, batch.batch_id, items)

        for idx in indices:
            seg = batch.segments[idx]
            seg.attempts += 1
            seg.group_id = group_id
            if seg.status != "done":
                seg.status = "running"
        logger.info(
            "batch %s dispatch %s indices=%s parent=%s",
            batch.batch_id, group_id, indices, parent_group_id,
        )
        return dispatch

    async def _wait_terminal(self, dispatch: Dispatch) -> dict[str, Any]:
        """轮询后端分组终态；传输层抖动时重试，不改变分组语义。"""
        while True:
            try:
                record = await self.client.get_group(dispatch.group_id)
            except httpx.HTTPError as exc:
                logger.warning("poll %s backend error: %r; retrying", dispatch.group_id, exc)
                await asyncio.sleep(self.settings.poll_interval)
                continue
            status = record.get("status")
            if status in TERMINAL_BACKEND_STATUSES:
                dispatch.finished_at = time.time()
                dispatch.latency_s = dispatch.finished_at - dispatch.submitted_at
                return record
            await asyncio.sleep(self.settings.poll_interval)

    # ---- 结果落地 + OOM 拆组递归 -----------------------------------------
    async def _settle(self, batch: Batch, dispatch: Dispatch) -> None:
        record = await self._wait_terminal(dispatch)
        status = record.get("status")
        dispatch.padded_total_frames = record.get("padded_total_frames")
        dispatch.limit = record.get("limit")

        if status == "succeeded":
            vectors = record.get("vectors") or []
            vector_dim = record.get("vector_dim")
            # 后端返回的 vectors 与提交 items（即 indices 顺序）逐一对齐
            if len(vectors) != len(dispatch.indices):
                raise RuntimeError(
                    f"group {dispatch.group_id} vector count {len(vectors)} "
                    f"!= segment count {len(dispatch.indices)}"
                )
            # 只把维度正确、各坐标均有限的向量记为成功；否则按失败处理，
            # 保留失败原因，避免 inf/NaN 或维度不符的向量进入交付。
            reason = _undeliverable_vector_reason(vectors, vector_dim, batch.vector_dim)
            if reason is None:
                dispatch.status = "succeeded"
                batch.vector_dim = vector_dim
                for idx, vector in zip(dispatch.indices, vectors):
                    seg = batch.segments[idx]
                    seg.status = "done"
                    seg.vector = [float(x) for x in vector]
                    seg.vector_dim = vector_dim
                    seg.error = None
                    seg.succeeded_group_id = dispatch.group_id
                logger.info(
                    "batch %s group %s succeeded for indices=%s frames=%s",
                    batch.batch_id, dispatch.group_id, dispatch.indices,
                    dispatch.padded_total_frames,
                )
                return
            status = "error"
            error = {
                "code": "NON_FINITE_VECTOR",
                "message": f"组 {dispatch.group_id} 的向量不可交付：{reason}",
                "detail": reason,
            }
        else:
            error = record.get("error") or {
                "code": "BACKEND_ERROR", "message": f"status={status}"
            }
        dispatch.error = error

        if status == "oom":
            dispatch.status = "oom"
            logger.warning(
                "batch %s group %s OOM indices=%s total=%s limit=%s",
                batch.batch_id, dispatch.group_id, dispatch.indices,
                error.get("padded_total_frames"), error.get("limit"),
            )
        else:
            dispatch.status = "error"
            logger.error(
                "batch %s group %s backend error: %s",
                batch.batch_id, dispatch.group_id, error,
            )

        # 单段组仍失败（OOM 或后端错误）=> 该段失败，不再拆分
        if len(dispatch.indices) == 1:
            idx = dispatch.indices[0]
            seg = batch.segments[idx]
            seg.status = "failed"
            code = error.get("code", status.upper())
            message = error.get("message", str(error))
            seg.error = f"{code}: {message}"
            return

        # 不可恢复的失败（例如向量不可交付）：拆组不会改善，整组片段直接失败，
        # 仍记录失败原因，不影响同批已交付的向量。
        if error.get("code") in NON_RETRYABLE_CODES:
            code = error.get("code", status.upper())
            message = error.get("message", str(error))
            for idx in dispatch.indices:
                seg = batch.segments[idx]
                if seg.status == "done":
                    continue
                seg.status = "failed"
                seg.error = f"{code}: {message}"
            return

        # 多段组失败：按原序二等分拆成两个子组。
        # 先按顺序把两个子组都提交到后端，保证它们作为一组排到单槽队尾，
        # 且左子组先于右子组入队；随后并发等待两个子组的终态。
        mid = len(dispatch.indices) // 2
        left_indices = dispatch.indices[:mid]
        right_indices = dispatch.indices[mid:]
        left_dispatch = await self._submit(batch, left_indices, dispatch.group_id)
        right_dispatch = await self._submit(batch, right_indices, dispatch.group_id)
        await asyncio.gather(
            self._settle(batch, left_dispatch),
            self._settle(batch, right_dispatch),
        )
