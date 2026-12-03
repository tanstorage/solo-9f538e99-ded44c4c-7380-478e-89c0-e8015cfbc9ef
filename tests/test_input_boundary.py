"""输入边界单测：非有限帧值（NaN/±Inf，含 JSON 字面量）必须得到干净的 422。

覆盖一个真实缺陷：Pydantic 默认接受 JSON 里的 ``NaN``/``Infinity``；若把原值
带进错误明细，FastAPI 默认 422 处理器在序列化时会抛
``ValueError: Out of range float values are not JSON compliant`` → 接口 500。
修复：两个服务的模型都显式拒绝非有限帧值，并注册 JSON 安全的 422 处理器。

api 与 backend 有同名顶层包 ``app``，无法在同一进程内同时导入；因此每个服务
在独立子进程（独立 ``sys.path`` 与工作目录）中用 FastAPI TestClient 验证。

运行：
    python3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import subprocess
import sys
import textwrap
import unittest

API_PROBE = textwrap.dedent(
    r"""
    import sys
    sys.path.insert(0, "/workspace/api")
    from fastapi.testclient import TestClient
    from app.main import app

    fails = []
    with TestClient(app) as c:
        for tok in ("NaN", "Infinity", "-Infinity", "1e400", "-1e400"):
            r = c.post(
                "/api/batches",
                content='{"segments":[{"frames":[[%s, 0.0]]}]}' % tok,
                headers={"Content-Type": "application/json"},
            )
            if r.status_code != 422 or "Internal Server Error" in r.text:
                fails.append((tok, r.status_code, r.text[:120]))
        ok = c.post("/api/batches", json={"segments": [{"frames": [[0.1, 0.2]]}]})
        if ok.status_code != 202:
            fails.append(("normal", ok.status_code, ok.text[:120]))
        empty = c.post("/api/batches", json={"segments": []})
        if empty.status_code != 422:
            fails.append(("empty", empty.status_code, empty.text[:120]))
        many = c.post(
            "/api/batches",
            json={"segments": [{"frames": [[1.0]]} for _ in range(13)]},
        )
        if many.status_code != 422:
            fails.append(("13seg", many.status_code, many.text[:120]))
        fmax = sys.float_info.max
        big = c.post(
            "/api/batches",
            json={"segments": [{"frames": [[fmax, fmax, 0.5], [fmax, -fmax, 0.25]]}]},
        )
        if big.status_code != 202:
            fails.append(("float64-max", big.status_code, big.text[:120]))
    print("FAILURES=" + repr(fails))
    """
)

BACKEND_PROBE = textwrap.dedent(
    r"""
    import sys
    sys.path.insert(0, "/workspace/backend")
    from fastapi.testclient import TestClient
    from app.main import app

    fails = []
    with TestClient(app) as c:
        for tok in ("NaN", "Infinity", "-Infinity", "1e400"):
            r = c.post(
                "/groups",
                content='{"group_id":"g-%s","items":[{"key":"k","frames":[[%s,0.0]]}]}'
                % (tok, tok),
                headers={"Content-Type": "application/json"},
            )
            if r.status_code != 422 or "Internal Server Error" in r.text:
                fails.append((tok, r.status_code, r.text[:120]))
        ok = c.post(
            "/groups",
            json={"group_id": "g-ok", "items": [{"key": "k", "frames": [[0.1, 0.2]]}]},
        )
        if ok.status_code != 202 or ok.json().get("status") != "queued":
            fails.append(("normal", ok.status_code, ok.text[:120]))
    print("FAILURES=" + repr(fails))
    """
)


def _run_probe(code: str, cwd: str) -> list:
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=cwd, capture_output=True, text=True, timeout=120
    )
    marker = [ln for ln in proc.stdout.splitlines() if ln.startswith("FAILURES=")]
    if not marker:
        raise AssertionError(
            f"probe crashed: rc={proc.returncode}\nstdout={proc.stdout[-800:]}\n"
            f"stderr={proc.stderr[-800:]}"
        )
    return eval(marker[-1].split("=", 1)[1])  # noqa: S307 - 受控子进程输出


class InputBoundaryTests(unittest.TestCase):
    def test_api_input_boundaries(self) -> None:
        fails = _run_probe(API_PROBE, cwd="/workspace")
        self.assertEqual(fails, [], msg=f"API boundary failures: {fails}")

    def test_backend_input_boundaries(self) -> None:
        fails = _run_probe(BACKEND_PROBE, cwd="/workspace")
        self.assertEqual(fails, [], msg=f"backend boundary failures: {fails}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
