"""交付闸门单测：后端与调度端只把“维度正确、各坐标均有限”的向量记为成功。

运行（在仓库根目录）：
    python3 -m unittest discover -s tests -v
（本文件自行把仓库根目录与 backend/ 加入 sys.path，不依赖额外的 PYTHONPATH）
"""
from __future__ import annotations

import asyncio
import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from app import engine as backend_engine  # noqa: E402
from app.config import BackendSettings  # noqa: E402
from app.models import GroupItemIn  # noqa: E402
from app.queue import GroupLedger  # noqa: E402

from api.app import scheduler as api_scheduler  # noqa: E402
from api.app.config import ApiSettings  # noqa: E402
from api.app.models import SegmentIn  # noqa: E402
from api.app.store import BatchStore, Dispatch  # noqa: E402


def _backend_settings() -> BackendSettings:
    return BackendSettings(
        host="127.0.0.1",
        port=8001,
        max_padded_frames=10000,
        process_delay_seconds=0.0,
        vector_dim=4,
        engine_seed=20261202,
        max_groups_ledger=10,
    )


def _api_settings() -> ApiSettings:
    return ApiSettings(
        host="127.0.0.1",
        port=8000,
        backend_url="http://127.0.0.1:8001",
        poll_interval=0.01,
        backend_request_timeout=5.0,
        max_segments=12,
    )


class _FakeClient:
    """直接返回预置的分组记录，用于验证调度端的交付闸门。"""

    def __init__(self, record: dict) -> None:
        self._record = record

    async def get_group(self, group_id: str) -> dict:  # noqa: ARG002
        return self._record

    async def aclose(self) -> None:
        return None


class SchedulerDeliveryGateTests(unittest.TestCase):
    def _run_settle(self, record: dict, indices: list[int], batch_vector_dim=None) -> tuple:
        store = BatchStore()
        batch = store.create([SegmentIn(frames=[[0.1, 0.2], [0.3, 0.4]]) for _ in indices])
        batch.vector_dim = batch_vector_dim
        scheduler = api_scheduler.Scheduler(store, _FakeClient(record), _api_settings())
        dispatch = Dispatch(seq=1, group_id="g-01", indices=list(indices))
        batch.dispatches.append(dispatch)  # 真实流程中先派发再 settle
        asyncio.run(scheduler._settle(batch, dispatch))
        return batch, dispatch

    def test_valid_vectors_mark_segments_done(self) -> None:
        vectors = [[0.5, 0.5, 0.0, 0.0], [0.0, 0.6, 0.8, 0.0]]
        batch, dispatch = self._run_settle(
            {"status": "succeeded", "vectors": vectors, "vector_dim": 4}, [0, 1]
        )
        self.assertEqual(dispatch.status, "succeeded")
        for seg, expected in zip(batch.segments, vectors):
            self.assertEqual(seg.status, "done")
            self.assertEqual(seg.vector, expected)
            self.assertEqual(seg.vector_dim, 4)

    def test_nan_vector_is_rejected_and_reason_recorded(self) -> None:
        batch, dispatch = self._run_settle(
            {"status": "succeeded", "vectors": [[0.5, float("nan"), 0.0, 0.0]],
             "vector_dim": 4},
            [0],
        )
        seg = batch.segments[0]
        self.assertEqual(seg.status, "failed")
        self.assertIsNone(seg.vector)
        self.assertIn("NON_FINITE_VECTOR", seg.error)
        self.assertEqual(dispatch.status, "error")

    def test_inf_vector_is_rejected(self) -> None:
        batch, dispatch = self._run_settle(
            {"status": "succeeded", "vectors": [[float("inf"), 0.0, 0.0, 0.0]],
             "vector_dim": 4},
            [0],
        )
        self.assertEqual(batch.segments[0].status, "failed")
        self.assertIn("NON_FINITE_VECTOR", batch.segments[0].error)
        self.assertEqual(dispatch.status, "error")

    def test_wrong_dimension_is_rejected(self) -> None:
        # 后端返回的向量长度与它自己声明的 vector_dim 不一致
        batch, dispatch = self._run_settle(
            {"status": "succeeded", "vectors": [[0.5, 0.5, 0.0]], "vector_dim": 4}, [0]
        )
        self.assertEqual(batch.segments[0].status, "failed")
        self.assertIn("NON_FINITE_VECTOR", batch.segments[0].error)
        self.assertEqual(dispatch.status, "error")

    def test_dimension_inconsistent_with_batch_is_rejected(self) -> None:
        # 本批此前已交付 4 维向量，后续组却返回 3 维：不一致即不可交付
        batch, dispatch = self._run_settle(
            {"status": "succeeded", "vectors": [[0.5, 0.5, 0.0]], "vector_dim": 3},
            [0], batch_vector_dim=4,
        )
        self.assertEqual(batch.segments[0].status, "failed")
        self.assertIn("NON_FINITE_VECTOR", batch.segments[0].error)
        self.assertEqual(dispatch.status, "error")

    def test_non_numeric_coordinate_is_rejected(self) -> None:
        batch, dispatch = self._run_settle(
            {"status": "succeeded", "vectors": [[0.5, "x", 0.0, 0.0]], "vector_dim": 4}, [0]
        )
        self.assertEqual(batch.segments[0].status, "failed")
        self.assertEqual(dispatch.status, "error")

    def test_undeliverable_multi_segment_group_fails_without_split(self) -> None:
        # 非有限向量不是“组太大”，拆组不会改善：不再递归提交子组
        batch, dispatch = self._run_settle(
            {"status": "succeeded", "vectors": [[float("nan")] * 4, [0.5, 0.0, 0.0, 0.0]],
             "vector_dim": 4},
            [0, 1],
        )
        self.assertEqual(dispatch.status, "error")
        self.assertEqual(len(batch.dispatches), 1)  # 没有新派发子组
        for seg in batch.segments:
            self.assertEqual(seg.status, "failed")
            self.assertIn("NON_FINITE_VECTOR", seg.error)
            self.assertIsNone(seg.vector)

    def test_helper_accepts_valid_and_reports_reasons(self) -> None:
        self.assertIsNone(api_scheduler._undeliverable_vector_reason(
            [[0.1, 0.2, 0.3]], 3, None))
        self.assertIsNone(api_scheduler._undeliverable_vector_reason(
            [[0.1, 0.2, 0.3]], 3, 3))
        self.assertIn("未返回任何向量",
                      api_scheduler._undeliverable_vector_reason([], 3, None))
        self.assertIn("维度", api_scheduler._undeliverable_vector_reason(
            [[0.1, 0.2]], 3, None))
        self.assertIn("不符", api_scheduler._undeliverable_vector_reason(
            [[0.3, 0.2, 0.1]], 3, 4))
        self.assertIn("不是数值", api_scheduler._undeliverable_vector_reason(
            [["a", "b", "c"]], 3, None))
        self.assertIn("不是有限值", api_scheduler._undeliverable_vector_reason(
            [[0.1, float("inf"), 0.3]], 3, None))


class BackendDeliveryGateTests(unittest.TestCase):
    def _process(self, fake_vectors: np.ndarray, vector_dim: int = 4) -> "object":
        settings = _backend_settings()
        ledger = GroupLedger(settings)
        record = ledger.submit(
            items=[GroupItemIn(key="k0", frames=[[0.1, 0.2]]),
                   GroupItemIn(key="k1", frames=[[0.3, 0.4]])],
        )
        original = backend_engine.embed_segments

        def fake_embed(segments, dim, seed):  # noqa: ARG001
            return fake_vectors

        backend_engine.embed_segments = fake_embed
        try:
            asyncio.run(ledger._process(record))
        finally:
            backend_engine.embed_segments = original
        return record

    def test_non_finite_backend_vectors_marked_error(self) -> None:
        bad = np.array([[0.5, float("nan"), 0.0, 0.0], [0.1, 0.2, 0.3, 0.4]])
        record = self._process(bad)
        self.assertEqual(record.status, "error")
        self.assertIsNone(record.vectors)
        self.assertEqual(record.error["code"], "NON_FINITE_VECTOR")

    def test_infinite_backend_vectors_marked_error(self) -> None:
        bad = np.array([[0.5, float("inf"), 0.0, 0.0], [0.1, 0.2, 0.3, 0.4]])
        record = self._process(bad)
        self.assertEqual(record.status, "error")
        self.assertIsNone(record.vectors)
        self.assertEqual(record.error["code"], "NON_FINITE_VECTOR")

    def test_wrong_shape_backend_vectors_marked_error(self) -> None:
        bad = np.zeros((2, 3))  # 维度 3 != 配置 4
        record = self._process(bad)
        self.assertEqual(record.status, "error")
        self.assertIn("NON_FINITE_VECTOR", record.error["code"])

    def test_valid_backend_vectors_marked_succeeded(self) -> None:
        good = np.array([[0.5, 0.5, 0.0, 0.0], [0.1, 0.2, 0.3, 0.4]])
        record = self._process(good)
        self.assertEqual(record.status, "succeeded")
        self.assertEqual(record.vectors, good.tolist())


if __name__ == "__main__":
    unittest.main(verbosity=2)
