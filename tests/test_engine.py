"""NumPy 引擎单测：定长输出、确定性、补齐不改变单段向量、上限帧数核算、
有限大数中间值溢出的修复，以及普通输入与原结果的容差一致。

运行（在仓库根目录）：
    PYTHONPATH=backend python3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app import engine  # noqa: E402

FMAX = float(np.finfo(np.float64).max)


def rng_frames(seed: int, t: int, d: int) -> list[list[float]]:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((t, d)).astype(np.float64).tolist()


def legacy_embed_segments(
    segments: list[list[list[float]]], vector_dim: int = 32, seed: int = 20261202
) -> np.ndarray:
    """修复前的参考实现（零填充 + 直接求和池化 + 直接投影），仅用于容差比对。

    普通量级输入下它没有溢出问题，因此可作为“原结果”的基准。
    """
    arrays = [np.asarray(s, dtype=np.float64) for s in segments]
    g = len(arrays)
    d_in = arrays[0].shape[1]
    lengths = [a.shape[0] for a in arrays]
    t_max = max(lengths)
    padded = np.zeros((g, t_max, d_in), dtype=np.float64)
    mask = np.zeros((g, t_max), dtype=np.float64)
    for i, arr in enumerate(arrays):
        padded[i, : lengths[i], :] = arr
        mask[i, : lengths[i]] = 1.0
    counts = mask.sum(axis=1)
    pooled = (padded * mask[:, :, None]).sum(axis=1) / counts[:, None]
    w = engine._projection_matrix(d_in, vector_dim, seed)
    activated = np.empty((g, vector_dim), dtype=np.float64)
    for i in range(g):
        activated[i] = np.tanh(pooled[i] @ w)
    norms = np.linalg.norm(activated, axis=1, keepdims=True)
    return activated / np.maximum(norms, engine._NORM_EPS)


class EngineTests(unittest.TestCase):
    D = 8
    V = 32
    SEED = 20261202

    def test_output_shape_dim_and_norm(self) -> None:
        segs = [rng_frames(1, 10, self.D), rng_frames(2, 20, self.D)]
        vecs = engine.embed_segments(segs, vector_dim=self.V, seed=self.SEED)
        self.assertEqual(vecs.shape, (2, self.V))
        norms = np.linalg.norm(vecs, axis=1)
        np.testing.assert_allclose(norms, np.ones(2), atol=1e-12)

    def test_deterministic_across_calls(self) -> None:
        seg = rng_frames(7, 37, self.D)
        v1 = engine.embed_one(seg, self.V, self.SEED)
        v2 = engine.embed_one(seg, self.V, self.SEED)
        np.testing.assert_array_equal(v1, v2)

    def test_group_vector_matches_single_inference(self) -> None:
        # 典型长短混批：A0 很长，其余很短；组内会补齐到最长
        long_seg = rng_frames(100, 500, self.D)
        shorts = [rng_frames(200 + i, 20 + i, self.D) for i in range(11)]
        group = [long_seg] + shorts

        group_vecs = engine.embed_segments(group, self.V, self.SEED)
        for i, seg in enumerate(group):
            single = engine.embed_one(seg, self.V, self.SEED)
            diff = float(np.abs(group_vecs[i] - single).max())
            # 掩码池化 + 按行 matvec 路径下应高度一致（实践中逐位相同）
            self.assertLess(diff, 1e-12, msg=f"segment {i} max abs diff {diff}")
            if i == 0:
                exact = np.array_equal(group_vecs[i], single)
                print(f"[consistency] long segment exact bitwise match: {exact}, maxdiff={diff:.3e}")

    def test_ordinary_input_matches_legacy_result(self) -> None:
        # 缩放求值只应引入浮点舍入级别差异：与修复前定义逐坐标一致
        segs = [rng_frames(11, 6, self.D), rng_frames(12, 33, self.D),
                rng_frames(13, 257, self.D)]
        new = engine.embed_segments(segs, self.V, self.SEED)
        old = legacy_embed_segments(segs, self.V, self.SEED)
        diff = float(np.abs(new - old).max())
        self.assertLess(diff, 1e-12, msg=f"max abs diff {diff}")
        np.testing.assert_array_equal(new, engine.embed_segments(segs, self.V, self.SEED))

    def test_padding_does_not_drag_short_segment(self) -> None:
        short = rng_frames(5, 13, self.D)
        longer = rng_frames(9, 99, self.D)
        v_short_alone = engine.embed_one(short, self.V, self.SEED)
        v_short_in_group = engine.embed_segments([short, longer], self.V, self.SEED)[0]
        np.testing.assert_allclose(v_short_in_group, v_short_alone, atol=1e-12)

    def test_padded_total_frames_accounting(self) -> None:
        self.assertEqual(engine.padded_total_frames([10, 20, 30]), 3 * 30)
        self.assertEqual(engine.padded_total_frames([500]), 500)
        self.assertEqual(engine.padded_total_frames([]), 0)
        # 与后端 OOM 判定同口径：12 段、最长 500 => 6000
        self.assertEqual(engine.padded_total_frames([500] + [20] * 11), 6000)

    def test_dimension_mismatch_rejected(self) -> None:
        with self.assertRaises(ValueError):
            engine.embed_segments([rng_frames(1, 4, 8), rng_frames(2, 4, 16)], self.V, self.SEED)

    def test_nan_rejected(self) -> None:
        bad = [[[0.1, float("nan")], [0.2, 0.3]]]
        with self.assertRaises(ValueError):
            engine.embed_segments(bad, self.V, self.SEED)

    # ---- 有限帧值的数值溢出 ------------------------------------------------

    def test_large_same_sign_frames_stay_finite(self) -> None:
        # T 帧 FMAX 直接相加会溢出成 inf（修复前的结果是 NaN，接口 500）
        segs = [[[FMAX, FMAX, 0.5], [FMAX, -FMAX, 0.25]]]
        vecs = engine.embed_segments(segs, self.V, self.SEED)
        self.assertTrue(np.all(np.isfinite(vecs)))
        self.assertEqual(vecs.shape, (1, self.V))
        # 只有第 0 维均值非零（FMAX/2，远大于 float64 范围也难以直接表示？
        # FMAX/2 仍有限）；第 1 维精确抵消、第 2 维为 0.375
        self.assertTrue(np.isfinite(np.linalg.norm(vecs)))

    def test_exact_cancellation_returns_zero_vector(self) -> None:
        # 正负帧恰好抵消 => 均值为 0 => 投影为 0 => tanh(0)=0 => 归一化后全 0
        # 修复前缩放不当时返回非零单位向量
        for seg in (
            [[FMAX, 0.0], [-FMAX, 0.0]],
            [[FMAX, FMAX], [-FMAX, -FMAX]],
            [[FMAX, 1.0], [-FMAX, -1.0]],
        ):
            vecs = engine.embed_segments([seg], self.V, self.SEED)
            self.assertTrue(np.all(np.isfinite(vecs)))
            np.testing.assert_array_equal(vecs, np.zeros((1, self.V)))

    def test_partial_cancellation_matches_defined_mean(self) -> None:
        # [FMAX, FMAX, -FMAX] 的均值是 FMAX/3，不能因中间溢出而丢失
        vecs = engine.embed_segments([[[FMAX], [FMAX], [-FMAX]]], self.V, self.SEED)
        self.assertTrue(np.all(np.isfinite(vecs)))
        pooled_expected = (FMAX + FMAX - FMAX) / 3  # = FMAX/3, 有限
        w = engine._projection_matrix(1, self.V, self.SEED)
        z = pooled_expected * w[0]
        expected = np.tanh(z)
        norm = np.linalg.norm(expected)
        expected = expected / max(norm, engine._NORM_EPS)
        np.testing.assert_allclose(vecs[0], expected, atol=1e-12)

    def test_projection_overflow_saturates_like_tanh_limit(self) -> None:
        # 均值有限但投影中间值超出 float64 => tanh 应取极限 ±1，而非 NaN
        w = engine._projection_matrix(3, self.V, self.SEED)
        vecs = engine.embed_segments([[[FMAX, FMAX, FMAX]]], self.V, self.SEED)
        self.assertTrue(np.all(np.isfinite(vecs)))
        with np.errstate(over="ignore", invalid="ignore"):
            z = np.array([FMAX, FMAX, FMAX]) @ w  # 定义为 ±inf
        saturated = np.where(z >= 0, 1.0, -1.0)  # tanh(±inf) 的极限
        expected = saturated / np.linalg.norm(saturated)
        np.testing.assert_allclose(vecs[0], expected, atol=1e-12)

    def test_mixed_batch_large_and_cancelling_matches_singles(self) -> None:
        # 同一段在混批与单算中的结果在浮点容差内一致；大数/抵消也不例外
        segments = [
            [[FMAX, FMAX, 0.5], [FMAX, -FMAX, 0.25]],
            [[0.3, -0.2, 0.1], [0.05, 0.4, -0.15], [0.0, 0.0, 0.0]],
            [[FMAX, 0.0, -FMAX], [-FMAX, 0.0, FMAX]],
        ]
        mixed = engine.embed_segments(segments, self.V, self.SEED)
        for i, seg in enumerate(segments):
            single = engine.embed_one(seg, self.V, self.SEED)
            diff = float(np.abs(mixed[i] - single).max())
            self.assertLess(diff, 1e-12, msg=f"segment {i} max abs diff {diff}")
        self.assertTrue(np.all(np.isfinite(mixed)))

    def test_assert_deliverable_rejects_bad_vectors(self) -> None:
        engine.assert_deliverable_vectors(np.zeros((2, self.V)), self.V)  # 合法
        with self.assertRaises(engine.NonFiniteVectorError):
            engine.assert_deliverable_vectors(np.zeros((2, self.V + 1)), self.V)
        bad = np.zeros((1, self.V))
        bad[0, 3] = np.nan
        with self.assertRaises(engine.NonFiniteVectorError):
            engine.assert_deliverable_vectors(bad, self.V)
        bad2 = np.zeros((1, self.V))
        bad2[0, 0] = np.inf
        with self.assertRaises(engine.NonFiniteVectorError):
            engine.assert_deliverable_vectors(bad2, self.V)

    def test_returned_vectors_are_always_finite(self) -> None:
        # 任意有限输入（含接近 float64 上限的随机值）都必须得到有限向量
        rng = np.random.default_rng(99)
        for trial in range(20):
            d = int(rng.integers(1, 9))
            t = int(rng.integers(1, 40))
            scale = float(10.0 ** rng.uniform(0, np.log10(FMAX / 4)))
            seg = (rng.uniform(-1, 1, (t, d)) * scale).tolist()
            vecs = engine.embed_segments([seg], self.V, self.SEED)
            self.assertTrue(np.all(np.isfinite(vecs)), msg=f"trial {trial} not finite")


if __name__ == "__main__":
    unittest.main(verbosity=2)
