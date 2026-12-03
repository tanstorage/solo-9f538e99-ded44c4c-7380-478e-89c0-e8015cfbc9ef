"""确定性 NumPy 定长向量引擎（样例后端的核心计算）。

业务语义
--------
* 一次分组包含若干段语音的帧特征，每段形状 ``(T_i, D)``，``D`` 相同。
* 组内按最长片段 ``T_max`` 零填充，得到 ``(G, T_max, D)`` 的补齐张量；
  补齐后的总帧数定义为 ``G * T_max``，由队列层据此判定内存上限。
* 每个片段只对自己的有效帧（补齐帧不参与）按原有定义求均值
  ``pooled_i = (Σ_t x_t) / T_i``，再经过固定种子的确定性线性投影 + tanh +
  L2 归一化，得到 ``(G, V)`` 的定长向量。

数值溢出
--------
输入帧本身必须是有限 float64，但“有限”并不代表中间结果安全：
``T`` 帧同号大数相加、或 ``pooled`` 与投影矩阵相乘时，float64 中间值可能
超过 ~1.8e308 变成 ``inf``；``inf`` 进入 tanh 会被饱和成 ±1，``+inf`` 与
``-inf`` 混合还会产生 ``NaN``，后者在 JSON 响应中直接导致 500。
反之，正负大数本应精确抵消时，溢出的中间值会让结果变成一个非零单位向量。

因此这里不改变数学定义，只改变**求值方式**：
* 均值：先按该片段的最大绝对值 ``s`` 缩放（``x/s ∈ [-1, 1]``），求和、
  除以帧数后再乘回 ``s``。数学上仍是 ``(Σ x)/T``，但中间和不会溢出；
  ``s == 0`` 时均值就是 0。
* 投影：同样先按 ``pooled`` 的最大绝对值缩放，``q = pooled/s`` 与固定矩阵
  逐行相乘得到有界的 ``z'``，再算 ``tanh(s * z')``。若 ``s * z'`` 超出
  float64 范围，tanh 的极限仍是 ±1，直接得到有限值；若 ``z' == 0``（精确
  抵消），结果为 0。
* 归一化：tanh 输出恒在 ``[-1, 1]``，范数不会溢出；零向量按 ``_NORM_EPS``
  下限处理，得到全 0 的有限向量。

一致性保证
----------
均值按片段自身缩放、投影按片段自身行缩放，因此每段的数值路径只取决于该段
自己的帧，与组内其他片段（尤其是不等长补齐）完全无关。同一段无论单独推理
还是混在更长片段的组里，产出向量都逐位一致。对普通量级输入，缩放只引入
若干 ulp 的舍入差异，远小于 1e-9 的浮点容差。
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

#: 向量归一化时的分母下限，避免零向量除零
_NORM_EPS = 1e-12


class NonFiniteVectorError(ValueError):
    """引擎无法产出可交付向量（维度不对或坐标含 NaN/Inf）。"""


def padded_total_frames(lengths: Sequence[int]) -> int:
    """补齐后的总帧数 = 段数 × 组内最长帧数。"""
    if not lengths:
        return 0
    return len(lengths) * max(lengths)


def _projection_matrix(d_in: int, d_out: int, seed: int) -> np.ndarray:
    """由 (输入维, 输出维, 种子) 确定性生成缩放高斯投影矩阵。"""
    rng = np.random.default_rng(int(seed) + d_in * 7919 + d_out * 104729)
    w = rng.standard_normal((d_in, d_out), dtype=np.float64)
    # 缩放使投影后方差与维度解耦，tanh 不会大面积饱和
    w *= 1.0 / np.sqrt(d_in)
    return w


def _as_float_arrays(segments: Sequence[Sequence[Sequence[float]]]) -> list[np.ndarray]:
    arrays: list[np.ndarray] = []
    expected_dim: int | None = None
    for idx, seg in enumerate(segments):
        arr = np.asarray(seg, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"segment[{idx}] 必须是二维帧特征 (T, D)，实际 ndim={arr.ndim}")
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"segment[{idx}] 帧特征不能为空")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"segment[{idx}] 帧特征包含 NaN/Inf")
        if expected_dim is None:
            expected_dim = arr.shape[1]
        elif arr.shape[1] != expected_dim:
            raise ValueError(
                f"segment[{idx}] 特征维度 {arr.shape[1]} 与首段维度 {expected_dim} 不一致"
            )
        arrays.append(arr)
    if not arrays:
        raise ValueError("至少需要一段语音特征")
    return arrays


def _masked_mean_row(arr: np.ndarray) -> np.ndarray:
    """按原有定义对有效帧求均值，但不让求和中间值溢出。

    数学定义：``mean_j = (Σ_t arr[t, j]) / T``。实现上先缩放到 [-1, 1]
    区间求和再乘回最大幅值，结果仍满足该定义且中间值不会超过 float64 范围。
    """
    scale = float(np.max(np.abs(arr)))
    if scale == 0.0:
        return np.zeros(arr.shape[1], dtype=np.float64)
    scaled = arr / scale
    # scaled.sum(axis=0) ∈ [-T, T]，除以 T 后 ∈ [-1, 1]；乘回 scale 仍有限
    return (scaled.sum(axis=0) / arr.shape[0]) * scale


def _project_and_activate(pooled: np.ndarray, w: np.ndarray) -> np.ndarray:
    """逐行做固定投影 + tanh，投影中间值溢出时也返回按定义（极限）的有限值。"""
    g = pooled.shape[0]
    activated = np.empty((g, w.shape[1]), dtype=np.float64)
    for i in range(g):
        row = pooled[i]
        scale = float(np.max(np.abs(row)))
        if scale == 0.0:
            # 均值精确为 0 => 投影为 0 => tanh(0) = 0
            activated[i] = 0.0
            continue
        z = (row / scale) @ w  # 有界，不会溢出
        with np.errstate(over="ignore", invalid="ignore"):
            # scale*z 若超出 float64 范围会得到 ±inf；tanh(±inf)=±1 正是
            # 该定义下 tanh 的极限，仍是有限值
            activated[i] = np.tanh(scale * z)
    return activated


def assert_deliverable_vectors(vectors: np.ndarray, vector_dim: int) -> None:
    """只接受维度正确、且各坐标均有限的向量。"""
    if vectors.ndim != 2 or vectors.shape[1] != vector_dim:
        raise NonFiniteVectorError(
            f"向量形状 {tuple(vectors.shape)} 与期望 (*, {vector_dim}) 不符"
        )
    if not np.all(np.isfinite(vectors)):
        raise NonFiniteVectorError("向量包含 NaN/Inf，不能作为成功结果交付")


def embed_segments(
    segments: Sequence[Sequence[Sequence[float]]],
    vector_dim: int = 32,
    seed: int = 20261202,
) -> np.ndarray:
    """对一个分组计算定长向量，返回 shape ``(G, vector_dim)`` 的 float64 数组。"""
    if vector_dim <= 0:
        raise ValueError("vector_dim 必须为正整数")

    arrays = _as_float_arrays(segments)
    g = len(arrays)
    d_in = arrays[0].shape[1]

    # 1) 对每段的**有效帧**按原有定义求均值（补齐帧不参与）
    pooled = np.empty((g, d_in), dtype=np.float64)
    for i, arr in enumerate(arrays):
        pooled[i] = _masked_mean_row(arr)  # (D,)

    # 2) 确定性投影 + tanh；按行独立，保证与单段调用同一条数值路径
    w = _projection_matrix(d_in, vector_dim, seed)  # (D, V)
    activated = _project_and_activate(pooled, w)

    # 3) L2 归一化，得到检索用定长向量
    norms = np.linalg.norm(activated, axis=1, keepdims=True)  # (G, 1)
    vectors = activated / np.maximum(norms, _NORM_EPS)

    # 4) 交付前最后一道闸：维度正确且全部坐标有限
    assert_deliverable_vectors(vectors, vector_dim)
    return vectors


def embed_one(
    frames: Sequence[Sequence[float]],
    vector_dim: int = 32,
    seed: int = 20261202,
) -> np.ndarray:
    """单段推理入口：等价于 ``embed_segments([frames])[0]``。"""
    return embed_segments([frames], vector_dim=vector_dim, seed=seed)[0]
