"""标定点方案设计：候选池、约束校验与三类基础生成算法。

标定方案 S
----------
一个标定方案是若干“测量条件”的集合，每个条件包含空间位置 (x, y) 与
温度 T。方案决定了设计矩阵 X 的行，因此直接影响：

* 参数可辨识性（X 是否列满秩）；
* 数值稳定性（X 的条件数、奇异值分布）；
* 热漂移参数能否与零点/比例/耦合误差分离（温度是否有足够变化）；
* 标定成本（测量次数 n）。

本模块实现
----------
1. 候选测量条件池（空间网格 × 温度水平）；
2. 方案约束校验（预算、范围、满秩、温度可辨识性）；
3. 随机方案 / 均匀网格方案 / 基于条件数的贪心方案；
4. 方案诊断量（原始与列归一化条件数、奇异值、秩）。

多目标选择（Pareto 非支配筛选 + 加权决策）在 pareto.py 中实现，
目标函数 f1（验证集补偿 RMSE）的实验计算在 experiments/common.py 中实现。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .error_model import StageConfig
from .least_squares import DesignDiagnostics, design_diagnostics
from .simulation import make_grid_positions


# ---------------------------------------------------------------------------
# 约束
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DesignConstraints:
    """标定点方案的可行性与预算约束。"""

    min_measurements: int = 12
    max_measurements: int = 80
    min_temperature_levels: int = 2
    min_measurements_per_temperature: int = 2
    min_temperature_span_c: float = 2.0

    def __post_init__(self) -> None:
        if self.min_measurements < 1:
            raise ValueError("最少测量次数必须为正")
        if self.max_measurements < self.min_measurements:
            raise ValueError("预算上限不能小于下限")

    def check_budget(self, n_measurements: int) -> list[str]:
        problems: list[str] = []
        if n_measurements < self.min_measurements:
            problems.append(
                f"测量次数 {n_measurements} 低于下限 {self.min_measurements}"
            )
        if n_measurements > self.max_measurements:
            problems.append(
                f"测量次数 {n_measurements} 超过预算上限 {self.max_measurements}"
            )
        return problems


# ---------------------------------------------------------------------------
# 候选测量条件池
# ---------------------------------------------------------------------------
@dataclass
class CandidatePool:
    """候选测量条件集合：空间网格位置 × 温度水平。"""

    x_mm: np.ndarray
    y_mm: np.ndarray
    delta_t_c: np.ndarray
    stage: StageConfig
    positions_x_mm: np.ndarray
    positions_y_mm: np.ndarray
    temperature_levels_c: np.ndarray

    def __post_init__(self) -> None:
        x = np.asarray(self.x_mm, float).ravel()
        y = np.asarray(self.y_mm, float).ravel()
        dt = np.asarray(self.delta_t_c, float).ravel()
        if not (x.size == y.size == dt.size):
            raise ValueError("候选池数组长度不一致")
        self.x_mm, self.y_mm, self.delta_t_c = x, y, dt

    @property
    def n_candidates(self) -> int:
        return int(self.x_mm.size)

    @property
    def n_positions(self) -> int:
        return int(self.positions_x_mm.size)

    @property
    def design_matrix(self) -> np.ndarray:
        return np.column_stack(
            [np.ones(self.n_candidates), self.x_mm, self.y_mm, self.delta_t_c]
        )

    def positions(self, indices: Sequence[int] | None = None) -> np.ndarray:
        if indices is None:
            return np.column_stack([self.x_mm, self.y_mm])
        idx = np.asarray(indices, int)
        return np.column_stack([self.x_mm[idx], self.y_mm[idx]])

    def indices_at_temperature(self, delta_t_c: float, atol: float = 1e-9) -> np.ndarray:
        return np.where(np.isclose(self.delta_t_c, delta_t_c, atol=atol))[0]

    def summary(self) -> dict[str, object]:
        return {
            "n_candidates": self.n_candidates,
            "n_positions": self.n_positions,
            "temperature_levels_c": (self.temperature_levels_c + self.stage.temperature_reference_c).tolist(),
            "x_range_mm": list(self.stage.calibration_x_range_mm),
            "y_range_mm": list(self.stage.calibration_y_range_mm),
        }


def make_candidate_pool(
    stage: StageConfig, nx: int = 11, ny: int = 9
) -> CandidatePool:
    """构造候选测量条件池：nx×ny 个空间位置 × 每个温度水平。"""
    if nx < 2 or ny < 2:
        raise ValueError("候选空间网格每维至少 2 个点")
    positions = make_grid_positions(
        stage.calibration_x_range_mm, stage.calibration_y_range_mm, nx, ny
    )
    levels = stage.delta_t_levels_c
    x_all, y_all, dt_all = [], [], []
    for dt in levels:
        x_all.append(positions[:, 0])
        y_all.append(positions[:, 1])
        dt_all.append(np.full(positions.shape[0], float(dt)))
    return CandidatePool(
        x_mm=np.concatenate(x_all),
        y_mm=np.concatenate(y_all),
        delta_t_c=np.concatenate(dt_all),
        stage=stage,
        positions_x_mm=positions[:, 0],
        positions_y_mm=positions[:, 1],
        temperature_levels_c=np.asarray(levels, float),
    )


# ---------------------------------------------------------------------------
# 标定方案
# ---------------------------------------------------------------------------
@dataclass
class CalibrationScheme:
    """一个具体标定方案及其数值诊断结果。"""

    name: str
    indices: np.ndarray
    x_mm: np.ndarray
    y_mm: np.ndarray
    delta_t_c: np.ndarray
    diagnostics: DesignDiagnostics
    violations: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    @property
    def n_measurements(self) -> int:
        return int(self.indices.size)

    @property
    def valid(self) -> bool:
        return len(self.violations) == 0

    @property
    def design_matrix(self) -> np.ndarray:
        return np.column_stack(
            [np.ones(self.n_measurements), self.x_mm, self.y_mm, self.delta_t_c]
        )

    @property
    def condition_number(self) -> float:
        return self.diagnostics.condition_number

    @property
    def condition_number_normalized(self) -> float:
        return self.diagnostics.condition_number_normalized

    @property
    def rank(self) -> int:
        return self.diagnostics.rank

    @property
    def singular_values(self) -> np.ndarray:
        return self.diagnostics.singular_values

    def temperature_counts(self) -> dict[float, int]:
        values, counts = np.unique(np.round(self.delta_t_c, 9), return_counts=True)
        return {float(v): int(c) for v, c in zip(values, counts)}

    def positions(self) -> np.ndarray:
        return np.column_stack([self.x_mm, self.y_mm])

    def to_row(self) -> dict[str, object]:
        """展开为一行结果表（便于写 CSV）。"""
        row: dict[str, object] = {
            "scheme_name": self.name,
            "n_measurements": self.n_measurements,
            "rank": self.rank,
            "full_column_rank": self.diagnostics.is_full_column_rank,
            "condition_number": self.condition_number,
            "condition_number_normalized": self.condition_number_normalized,
            "valid": self.valid,
            "violations": " | ".join(self.violations),
            "temperature_counts": str(sorted(self.temperature_counts().items())),
            "singular_values": " | ".join(f"{v:.6g}" for v in self.singular_values),
        }
        row.update(self.metadata)
        return row

    def to_dict(self) -> dict[str, object]:
        """可 JSON 序列化的方案记录（含 indices，便于复现）。"""
        return {
            "name": self.name,
            "indices": self.indices.tolist(),
            "n_measurements": self.n_measurements,
            "rank": self.rank,
            "condition_number": self.condition_number,
            "condition_number_normalized": self.condition_number_normalized,
            "valid": self.valid,
            "violations": self.violations,
            "metadata": self.metadata,
        }


def build_scheme(
    pool: CandidatePool,
    indices: Sequence[int],
    constraints: DesignConstraints,
    *,
    name: str,
    metadata: dict | None = None,
) -> CalibrationScheme:
    """由候选池索引构造方案并完成约束校验。"""
    idx = np.asarray(list(indices), dtype=int)
    if idx.size == 0:
        raise ValueError("方案不能为空")
    if np.any(idx < 0) or np.any(idx >= pool.n_candidates):
        raise ValueError("候选索引越界")
    if np.unique(idx).size != idx.size:
        raise ValueError("候选索引存在重复测量条件")

    x = pool.x_mm[idx]
    y = pool.y_mm[idx]
    dt = pool.delta_t_c[idx]
    X = np.column_stack([np.ones(idx.size), x, y, dt])
    diagnostics = design_diagnostics(X)

    violations: list[str] = []
    violations.extend(constraints.check_budget(int(idx.size)))
    if not diagnostics.is_full_column_rank:
        violations.append(
            f"设计矩阵秩 {diagnostics.rank}/{diagnostics.n_columns} 不满列秩"
        )

    temp_values, temp_counts = np.unique(np.round(dt, 9), return_counts=True)
    if temp_values.size < constraints.min_temperature_levels:
        violations.append(
            f"仅使用 {temp_values.size} 个温度水平，少于要求的 "
            f"{constraints.min_temperature_levels} 个"
        )
    if temp_values.size >= 2:
        span = float(temp_values.max() - temp_values.min())
        if span < constraints.min_temperature_span_c - 1e-9:
            violations.append(
                f"温度跨度 {span:.3f} °C 小于下限 "
                f"{constraints.min_temperature_span_c:.3f} °C"
            )
    low_count = [
        float(t) for t, c in zip(temp_values, temp_counts)
        if c < constraints.min_measurements_per_temperature
    ]
    if low_count:
        violations.append(
            f"温度水平 {low_count} 的测量次数低于 "
            f"{constraints.min_measurements_per_temperature} 次"
        )

    xmin, xmax = pool.stage.calibration_x_range_mm
    ymin, ymax = pool.stage.calibration_y_range_mm
    if np.any(x < xmin - 1e-9) or np.any(x > xmax + 1e-9):
        violations.append("存在超出标定候选范围的 x 坐标")
    if np.any(y < ymin - 1e-9) or np.any(y > ymax + 1e-9):
        violations.append("存在超出标定候选范围的 y 坐标")

    return CalibrationScheme(
        name=name,
        indices=idx,
        x_mm=x,
        y_mm=y,
        delta_t_c=dt,
        diagnostics=diagnostics,
        violations=violations,
        metadata=metadata or {},
    )


# ---------------------------------------------------------------------------
# 辅助：空间网格形状与温度分配
# ---------------------------------------------------------------------------
def _choose_grid_shape(n: int, aspect_ratio: float) -> tuple[int, int]:
    """选择 nx×ny=n 且长宽比最接近平台比例的网格形状。"""
    if n < 4:
        raise ValueError("均匀方案至少需要 4 个空间点")
    best: tuple[float, int, int] | None = None
    for nx in range(2, n + 1):
        if n % nx != 0:
            continue
        ny = n // nx
        if ny < 2:
            continue
        score = abs(np.log((nx / ny) / aspect_ratio))
        if best is None or score < best[0]:
            best = (score, nx, ny)
    if best is None:  # n 为质数等无法分解的情况
        nx = int(np.ceil(np.sqrt(n * aspect_ratio)))
        nx = max(2, min(n // 2, nx))
        ny = int(np.ceil(n / nx))
        while nx * ny < n and ny < n:
            ny += 1
    else:
        nx, ny = best[1], best[2]
    return nx, ny


def _balanced_temperature_labels(
    n: int, delta_t_levels: np.ndarray, constraints: DesignConstraints
) -> np.ndarray:
    """为 n 个测量分配温度标签，保证各水平次数均衡并交错分布。"""
    levels = np.asarray(delta_t_levels, float)
    k = min(levels.size, max(2, n // constraints.min_measurements_per_temperature))
    k = min(k, n)
    if k < min(constraints.min_temperature_levels, levels.size):
        raise ValueError("预算不足以覆盖要求的温度水平")
    selected = levels if k == levels.size else levels[:k]
    # 轮转分配：各温度计数相差不超过 1，且在空间顺序上交错出现
    return selected[np.arange(n) % k].astype(float)


def _assign_balanced_temperatures(
    n: int,
    delta_t_levels: np.ndarray,
    constraints: DesignConstraints,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """生成 n 个均衡温度标签；给出 rng 时随机选择使用的温度水平与顺序。"""
    levels = np.asarray(delta_t_levels, float)
    max_levels = int(levels.size)
    k = min(max_levels, max(2, n // constraints.min_measurements_per_temperature))
    k = min(k, n)
    if k < min(constraints.min_temperature_levels, max_levels):
        raise ValueError("预算不足以覆盖要求的温度水平")
    if rng is not None and k < max_levels:
        selected = np.sort(rng.choice(levels, size=k, replace=False))
    else:
        selected = levels if k == max_levels else levels[:k]
    base, remainder = divmod(n, k)
    counts = np.full(k, base, dtype=int)
    counts[:remainder] += 1
    labels = np.repeat(selected, counts)
    if rng is not None:
        rng.shuffle(labels)
    else:
        labels = selected[np.arange(n) % k].astype(float)
    return labels


# ---------------------------------------------------------------------------
# 方案生成算法 1：随机选取
# ---------------------------------------------------------------------------
def random_scheme(
    pool: CandidatePool,
    budget: int,
    constraints: DesignConstraints,
    rng: np.random.Generator,
    *,
    name: str | None = None,
    max_tries: int = 200,
) -> CalibrationScheme:
    """随机选取标定测量条件。

    为保证温度可辨识性，先抽取若干温度水平并均衡分配测量次数，
    再在每个温度水平内随机抽取空间位置；若满秩等约束不满足则重采样。
    """
    if not (constraints.min_measurements <= budget <= constraints.max_measurements):
        raise ValueError(f"预算 {budget} 超出允许范围")
    levels = pool.temperature_levels_c
    for attempt in range(1, max_tries + 1):
        labels = _assign_balanced_temperatures(budget, levels, constraints, rng=rng)
        selected: list[int] = []
        for dt in np.unique(labels):
            capacity = pool.indices_at_temperature(float(dt))
            count = int(np.sum(np.isclose(labels, dt)))
            if count > capacity.size:
                raise ValueError("某温度水平候选点数量不足")
            chosen = rng.choice(capacity, size=count, replace=False)
            selected.extend(chosen.tolist())
        idx = np.asarray(selected, dtype=int)
        rng.shuffle(idx)
        scheme = build_scheme(
            pool,
            idx,
            constraints,
            name=name or f"random_n{budget}_try{attempt}",
            metadata={"generator": "random", "attempt": attempt},
        )
        if scheme.valid:
            scheme.metadata["attempt"] = attempt
            return scheme
    raise RuntimeError(f"随机方案在 {max_tries} 次尝试内未满足约束")


# ---------------------------------------------------------------------------
# 方案生成算法 2：均匀网格选取
# ---------------------------------------------------------------------------
def uniform_scheme(
    pool: CandidatePool,
    budget: int,
    constraints: DesignConstraints,
    *,
    name: str | None = None,
) -> CalibrationScheme:
    """在标定区域内构造均匀空间网格，并按均衡方式分配温度。

    当 budget 可分解为 nx×ny 时，直接生成 nx×ny 规则网格；否则退化为
    “覆盖网格 + 等间隔抽取”。空间点顺序为行优先，温度按循环方式交错，
    使每个温度水平在空间上分布均匀。
    """
    if not (constraints.min_measurements <= budget <= constraints.max_measurements):
        raise ValueError(f"预算 {budget} 超出允许范围")
    aspect = (
        pool.stage.calibration_x_range_mm[1] - pool.stage.calibration_x_range_mm[0]
    ) / (pool.stage.calibration_y_range_mm[1] - pool.stage.calibration_y_range_mm[0])
    nx, ny = _choose_grid_shape(budget, aspect)
    grid = make_grid_positions(
        pool.stage.calibration_x_range_mm,
        pool.stage.calibration_y_range_mm,
        nx,
        ny,
    )
    if grid.shape[0] != budget:
        # 无法整除时：取覆盖网格的等间隔子集
        n_total = grid.shape[0]
        chosen = np.unique(
            np.round(np.linspace(0, n_total - 1, budget)).astype(int)
        )
        if chosen.size < budget:
            remaining = np.setdiff1d(np.arange(n_total), chosen)
            chosen = np.concatenate([chosen, remaining[: budget - chosen.size]])
        grid = grid[np.sort(chosen)]
    # 把网格点映射到候选池中对应温度块的空间位置索引
    temp_labels = _balanced_temperature_labels(budget, pool.temperature_levels_c, constraints)
    position_index = _match_positions(pool, grid)
    indices = np.array(
        [
            _candidate_index(pool, position_index[i], temp_labels[i])
            for i in range(budget)
        ],
        dtype=int,
    )
    return build_scheme(
        pool,
        indices,
        constraints,
        name=name or f"uniform_n{budget}",
        metadata={"generator": "uniform", "grid_shape": [nx, ny]},
    )


def _match_positions(pool: CandidatePool, positions: np.ndarray) -> np.ndarray:
    """把任意空间点匹配到候选池中最近的空间位置索引。"""
    base = np.column_stack([pool.positions_x_mm, pool.positions_y_mm])
    out = np.empty(positions.shape[0], dtype=int)
    for i, p in enumerate(positions):
        out[i] = int(np.argmin(np.sum((base - p) ** 2, axis=1)))
    return out


def _candidate_index(
    pool: CandidatePool, position_index: int, delta_t_c: float
) -> int:
    """由“空间位置索引 + 温度”查候选池全局索引。"""
    temp_idx = int(np.argmin(np.abs(pool.temperature_levels_c - delta_t_c)))
    return temp_idx * pool.n_positions + int(position_index)


# ---------------------------------------------------------------------------
# 方案生成算法 3：基于条件数的贪心选取
# ---------------------------------------------------------------------------
def greedy_condition_scheme(
    pool: CandidatePool,
    budget: int,
    constraints: DesignConstraints,
    *,
    name: str | None = None,
    initial_indices: Sequence[int] | None = None,
) -> CalibrationScheme:
    """贪心地逐点加入使“列归一化条件数”最小的测量条件。

    初始种子选用四个角落位置并覆盖至少两个温度水平，保证 4 列满秩；
    之后每步在剩余候选点中枚举，选择使归一化设计矩阵条件数最小者。
    温度多样性通过“欠采样温度水平优先补足”的规则强制执行。
    """
    if not (constraints.min_measurements <= budget <= constraints.max_measurements):
        raise ValueError(f"预算 {budget} 超出允许范围")
    levels = pool.temperature_levels_c

    if initial_indices is not None:
        selected = list(dict.fromkeys(int(i) for i in initial_indices))
    else:
        selected = _seed_corner_indices(pool, levels)
    selected = list(dict.fromkeys(selected))
    if len(selected) < 4:
        raise ValueError("贪心算法的初始种子至少需要 4 个不同测量条件")

    counts = {float(dt): 0 for dt in levels}
    for i in selected:
        counts[float(pool.delta_t_c[i])] += 1

    def _normalized_condition(indices: Sequence[int]) -> float:
        X = np.column_stack(
            [
                np.ones(len(indices)),
                pool.x_mm[np.asarray(indices, int)],
                pool.y_mm[np.asarray(indices, int)],
                pool.delta_t_c[np.asarray(indices, int)],
            ]
        )
        norms = np.linalg.norm(X, axis=0)
        if np.any(norms == 0):
            return float("inf")
        s = np.linalg.svd(X / norms, compute_uv=False)
        if s.size < 4 or s[-1] <= 1e-12 * s[0]:
            return float("inf")
        return float(s[0] / s[-1])

    remaining = np.setdiff1d(np.arange(pool.n_candidates), np.asarray(selected, int))
    while len(selected) < budget:
        # 温度覆盖不足时优先补足欠采样温度
        deficit = [
            dt for dt in levels
            if counts[float(dt)] < constraints.min_measurements_per_temperature
        ]
        if deficit:
            candidates = np.array(
                [i for i in remaining if float(pool.delta_t_c[i]) in deficit],
                dtype=int,
            )
            if candidates.size == 0:
                candidates = remaining
        else:
            candidates = remaining
        best_idx = None
        best_cond = float("inf")
        for cand in candidates:
            cond = _normalized_condition(selected + [int(cand)])
            if cond < best_cond - 1e-15:
                best_cond = cond
                best_idx = int(cand)
        if best_idx is None:
            best_idx = int(candidates[0])
        selected.append(best_idx)
        counts[float(pool.delta_t_c[best_idx])] += 1
        remaining = remaining[remaining != best_idx]

    scheme = build_scheme(
        pool,
        selected,
        constraints,
        name=name or f"greedy_cond_n{budget}",
        metadata={"generator": "greedy_condition", "final_normalized_condition": best_cond},
    )
    return scheme


def _seed_corner_indices(pool: CandidatePool, levels: np.ndarray) -> list[int]:
    """选取覆盖四角与多个温度的初始种子。"""
    base = np.column_stack([pool.positions_x_mm, pool.positions_y_mm])
    xmin, xmax = pool.stage.calibration_x_range_mm
    ymin, ymax = pool.stage.calibration_y_range_mm
    corners = np.array([[xmin, ymin], [xmax, ymin], [xmin, ymax], [xmax, ymax]])
    seed: list[int] = []
    for k, corner in enumerate(corners):
        pos_idx = int(np.argmin(np.sum((base - corner) ** 2, axis=1)))
        dt = float(levels[k % levels.size])
        seed.append(_candidate_index(pool, pos_idx, dt))
    # 至少保证两个温度且每个温度至少 2 次测量（若预算允许）
    if levels.size == 1:
        raise ValueError("只有一个温度水平，热漂移参数不可辨识")
    return seed


# ---------------------------------------------------------------------------
# 方案诊断与比较
# ---------------------------------------------------------------------------
def scheme_summary(scheme: CalibrationScheme) -> dict[str, object]:
    """输出方案的关键诊断信息（用于日志与报告）。"""
    return {
        "name": scheme.name,
        "n_measurements": scheme.n_measurements,
        "rank": scheme.rank,
        "condition_number": scheme.condition_number,
        "condition_number_normalized": scheme.condition_number_normalized,
        "valid": scheme.valid,
        "violations": scheme.violations,
        "temperature_counts": scheme.temperature_counts(),
        "singular_values": scheme.singular_values.tolist(),
    }


def compare_schemes(schemes: Sequence[CalibrationScheme]) -> list[dict[str, object]]:
    """把多个方案整理成对比表行。"""
    return [scheme.to_row() for scheme in schemes]
