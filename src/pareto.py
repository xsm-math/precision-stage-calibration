"""多目标优化：Pareto 支配关系、非支配解筛选与加权折中决策。

三个最小化目标
--------------
* f1(S)：独立验证集上的定位补偿 RMSE（越小越好）；
* f2(S)：标定测量次数（越小越好，代表时间与资源成本）；
* f3(S)：列归一化设计矩阵的条件数（越小越好，代表数值稳定性）。

候选方案集合
------------
工程上无法穷举所有测量方案，本模块只对“有限个候选方案”做非支配筛选。
因此得到的 Pareto 前沿是**候选集内的近似前沿**，不能宣称为全局
Pareto 最优解。报告中必须保持这一表述。

Pareto 支配
-----------
对全部最小化目标，解 a 支配解 b 当且仅当：
    ∀j: f_j(a) ≤ f_j(b)  且  ∃j: f_j(a) < f_j(b)
非支配解：候选集中不存在任何解支配它。非支配排序按“逐层剥离”得到
Pareto 等级（rank 0 为第一前沿）。

折中决策
--------
先在各目标上做 min-max 归一化（消除量纲差异），再用加权和选择：
    score(S) = Σ_j w_j · normalized_j(S)
权重体现工程偏好（例如精度优先：w = [0.6, 0.2, 0.2]）。加权和法只能
选出前沿上的一个折中点，无法表达非凸前沿全部区域；这是方法的局限。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


# ---------------------------------------------------------------------------
# 支配关系
# ---------------------------------------------------------------------------
def dominates(a: Sequence[float], b: Sequence[float]) -> bool:
    """判断目标向量 a 是否 Pareto 支配 b（全部目标均为最小化）。"""
    a_arr = np.asarray(a, dtype=float).ravel()
    b_arr = np.asarray(b, dtype=float).ravel()
    if a_arr.size != b_arr.size:
        raise ValueError("目标向量维度不一致")
    return bool(np.all(a_arr <= b_arr) and np.any(a_arr < b_arr))


def non_dominated_mask(objectives: np.ndarray) -> np.ndarray:
    """返回候选集中非支配解的布尔掩码（O(n²) 精确比较）。"""
    f = np.asarray(objectives, dtype=float)
    if f.ndim != 2:
        raise ValueError("目标矩阵必须为二维 (n_candidates, n_objectives)")
    n = f.shape[0]
    if n == 0:
        return np.zeros(0, dtype=bool)
    mask = np.ones(n, dtype=bool)
    for i in range(n):
        if not mask[i]:
            continue
        for j in range(n):
            if i == j or not mask[j]:
                continue
            if dominates(f[j], f[i]):
                mask[i] = False
                break
    return mask


def non_dominated_sort(objectives: np.ndarray) -> np.ndarray:
    """逐层剥离的非支配排序，返回每个候选的 Pareto 等级（0 最优）。"""
    f = np.asarray(objectives, dtype=float)
    if f.ndim != 2:
        raise ValueError("目标矩阵必须为二维")
    n = f.shape[0]
    ranks = np.full(n, -1, dtype=int)
    remaining = np.arange(n)
    rank = 0
    while remaining.size > 0:
        sub = non_dominated_mask(f[remaining])
        front = remaining[sub]
        ranks[front] = rank
        remaining = remaining[~sub]
        rank += 1
    return ranks


def pareto_front_indices(objectives: np.ndarray) -> np.ndarray:
    """返回第一前沿候选的索引数组。"""
    return np.flatnonzero(non_dominated_mask(objectives))


# ---------------------------------------------------------------------------
# 归一化与加权折中
# ---------------------------------------------------------------------------
def normalize_minmax(objectives: np.ndarray) -> np.ndarray:
    """按列做 min-max 归一化；常数目标列归一化为 0。"""
    f = np.asarray(objectives, dtype=float)
    if f.ndim == 1:
        f = f.reshape(-1, 1)
    mins = np.min(f, axis=0)
    maxs = np.max(f, axis=0)
    span = maxs - mins
    normalized = np.zeros_like(f)
    valid = span > 0
    if np.any(valid):
        normalized[:, valid] = (f[:, valid] - mins[valid]) / span[valid]
    return normalized


def ideal_point_distance(objectives: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """归一化目标空间中到理想点（0 向量）的加权欧氏距离。"""
    norm = normalize_minmax(objectives)
    w = np.asarray(weights, dtype=float).ravel()
    if w.size != norm.shape[1]:
        raise ValueError("权重维度与目标数不一致")
    return np.sqrt(np.sum(w[None, :] * norm**2, axis=1))


@dataclass
class CompromiseDecision:
    """加权折中决策结果。"""

    chosen_index: int
    weights: np.ndarray
    normalized_objectives: np.ndarray
    scores: np.ndarray
    candidate_indices: np.ndarray

    def summary(self) -> dict[str, object]:
        return {
            "chosen_index_local": int(self.chosen_index),
            "chosen_index_global": int(self.candidate_indices[self.chosen_index]),
            "weights": self.weights.tolist(),
            "scores": self.scores.tolist(),
        }


def choose_weighted_compromise(
    objectives: np.ndarray,
    weights: Sequence[float],
    *,
    candidate_indices: Sequence[int] | None = None,
) -> CompromiseDecision:
    """在给定候选（通常是 Pareto 前沿）上按加权和选择折中解。

    Parameters
    ----------
    objectives : ndarray (m, 3)
        候选方案的三个目标值。
    weights : sequence of float
        权重向量，非负且和为正。
    candidate_indices : sequence of int, optional
        这些候选在原始方案表中的全局索引，便于回查。
    """
    f = np.asarray(objectives, dtype=float)
    if f.ndim != 2:
        raise ValueError("目标矩阵必须为二维")
    w = np.asarray(weights, dtype=float).ravel()
    if w.size != f.shape[1]:
        raise ValueError(f"权重维度 {w.size} 与目标数 {f.shape[1]} 不一致")
    if np.any(w < 0) or np.sum(w) <= 0:
        raise ValueError("权重必须非负且和为正")
    normalized = normalize_minmax(f)
    scores = normalized @ (w / np.sum(w))
    chosen = int(np.argmin(scores))
    if candidate_indices is None:
        global_indices = np.arange(f.shape[0])
    else:
        global_indices = np.asarray(candidate_indices, dtype=int)
    return CompromiseDecision(
        chosen_index=chosen,
        weights=w,
        normalized_objectives=normalized,
        scores=scores,
        candidate_indices=global_indices,
    )


def objective_table(
    names: Sequence[str],
    objectives: np.ndarray,
    *,
    ranks: np.ndarray | None = None,
    on_front: np.ndarray | None = None,
) -> list[dict[str, object]]:
    """把候选方案目标值整理成表格行。"""
    f = np.asarray(objectives, dtype=float)
    rows: list[dict[str, object]] = []
    for i, name in enumerate(names):
        row: dict[str, object] = {
            "scheme": name,
            "f1_validation_rmse_um": float(f[i, 0]),
            "f2_n_measurements": int(round(f[i, 1])),
            "f3_condition_number_normalized": float(f[i, 2]),
        }
        if ranks is not None:
            row["pareto_rank"] = int(ranks[i])
        if on_front is not None:
            row["on_candidate_front"] = bool(on_front[i])
        rows.append(row)
    return rows
