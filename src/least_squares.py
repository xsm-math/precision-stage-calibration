"""线性最小二乘参数辨识：普通最小二乘（OLS）与显式 SVD 伪逆。

数学模型
--------
对每条测量记录 i：

    Δx_i = a0 + a1·x_i + a2·y_i + a3·ΔT_i + εx_i
    Δy_i = b0 + b1·x_i + b2·y_i + b3·ΔT_i + εy_i

写成矩阵形式 Y = X·Θ + E：

    X ∈ R^{n×4} = [1, x, y, ΔT]
    Θ ∈ R^{4×2} = [[a0,a1,a2,a3]^T, [b0,b1,b2,b3]^T]
    Y ∈ R^{n×2}

最小二乘解 Θ̂ = argmin ||XΘ - Y||_F² = (XᵀX)^{-1} Xᵀ Y
（当 X 列满秩时）。数值实现上不直接求逆，而是：
* OLS: numpy.linalg.lstsq（内部基于 SVD/QR，最小范数解）；
* SVD: 显式分解 X = UΣVᵀ，Θ̂ = VΣ⁺UᵀY，可显式截断小奇异值。

单位提醒：X 的列包含 mm 与 °C，Y 为 μm，因此系数 Θ 的单位是
μm、μm/mm、μm/mm、μm/°C。列尺度差异会使“原始条件数”偏大，故本模块
同时给出“列归一化后的条件数”，后者才用于标定点设计的数值稳定性评价。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .error_model import ErrorParameters

# 统一截断阈值：OLS 与 SVD 使用相同 rcond，保证满秩良态时结果一致
DEFAULT_RCOND: float = 1e-10


# ---------------------------------------------------------------------------
# 设计矩阵诊断
# ---------------------------------------------------------------------------
@dataclass
class DesignDiagnostics:
    """设计矩阵的秩、奇异值与条件数诊断。"""

    n_rows: int
    n_columns: int
    rank: int
    singular_values: np.ndarray
    condition_number: float
    condition_number_normalized: float
    rcond: float
    tolerance: float

    @property
    def is_full_column_rank(self) -> bool:
        return self.rank == self.n_columns

    def as_dict(self, include_singular_values: bool = False) -> dict[str, object]:
        data: dict[str, object] = {
            "n_rows": self.n_rows,
            "n_columns": self.n_columns,
            "rank": self.rank,
            "full_column_rank": self.is_full_column_rank,
            "condition_number": self.condition_number,
            "condition_number_normalized": self.condition_number_normalized,
            "rcond": self.rcond,
            "tolerance": self.tolerance,
        }
        if include_singular_values:
            data["singular_values"] = self.singular_values.tolist()
        return data


def normalize_columns(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """按列 L2 范数归一化，返回 (归一化矩阵, 原始列范数)。

    对应“归一化设计矩阵”定义：X_norm = X · diag(1/||X_j||)。
    它消除了 mm、°C 等量纲差异，使条件数只反映测量点布局的几何质量。
    """
    X = np.asarray(X, dtype=float)
    norms = np.linalg.norm(X, axis=0)
    if np.any(norms == 0):
        raise ValueError("设计矩阵存在零列，参数不可辨识")
    return X / norms, norms


def design_diagnostics(
    X: np.ndarray, rcond: float = DEFAULT_RCOND
) -> DesignDiagnostics:
    """计算设计矩阵的数值诊断量。

    * 奇异值 σ1 ≥ … ≥ σr；
    * 秩 rank = #{σi > rcond·σ1}；
    * 条件数 cond(X) = σ1/σmin；
    * 归一化条件数 cond(X_norm)（推荐用于布局评价）。
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("设计矩阵必须为二维")
    n_rows, n_columns = X.shape
    singular_values = np.linalg.svd(X, compute_uv=False)
    if singular_values.size == 0 or singular_values[0] <= 0:
        rank = 0
        condition_number = float("inf")
    else:
        tolerance = rcond * singular_values[0]
        rank = int(np.sum(singular_values > tolerance))
        smin = singular_values[-1]
        condition_number = (
            float(singular_values[0] / smin) if smin > 0 else float("inf")
        )
        # 数值秩亏（存在被截断的奇异值）意味着精确意义下矩阵奇异，
        # 条件数按定义报告为无穷大，而不是一个受浮点误差影响的巨大有限值。
        if rank < n_columns:
            condition_number = float("inf")

    try:
        Xn, _ = normalize_columns(X)
        sn = np.linalg.svd(Xn, compute_uv=False)
        if sn.size == 0 or sn[-1] <= rcond * sn[0]:
            normalized_cond = float("inf")
        else:
            normalized_cond = float(sn[0] / sn[-1])
            if int(np.sum(sn > rcond * sn[0])) < n_columns:
                normalized_cond = float("inf")
    except ValueError:
        normalized_cond = float("inf")

    return DesignDiagnostics(
        n_rows=n_rows,
        n_columns=n_columns,
        rank=rank,
        singular_values=singular_values,
        condition_number=condition_number,
        condition_number_normalized=normalized_cond,
        rcond=float(rcond),
        tolerance=float(rcond * singular_values[0]) if singular_values.size else 0.0,
    )


# ---------------------------------------------------------------------------
# 拟合结果
# ---------------------------------------------------------------------------
@dataclass
class FitResult:
    """参数辨识结果（OLS / SVD / Huber 共用的返回结构）。"""

    params: ErrorParameters
    method: str
    residuals_um: np.ndarray
    diagnostics: DesignDiagnostics | None = None
    rank_used: int | None = None
    extra: dict = field(default_factory=dict)

    @property
    def coefficient_matrix(self) -> np.ndarray:
        return self.params.as_matrix()

    @property
    def n_measurements(self) -> int:
        return int(self.residuals_um.shape[0])

    def predict(self, X: np.ndarray) -> np.ndarray:
        """给定设计矩阵，预测响应 (n, 2)，单位 μm。"""
        return np.asarray(X, float) @ self.coefficient_matrix.T

    def residual_norm(self) -> float:
        return float(np.linalg.norm(self.residuals_um))

    def summary(self) -> dict[str, object]:
        data: dict[str, object] = {
            "method": self.method,
            "rank_used": self.rank_used,
            "residual_norm_um": self.residual_norm(),
        }
        if self.diagnostics is not None:
            data.update(self.diagnostics.as_dict())
        data.update(self.extra)
        return data


def _validate_xy(X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if X.ndim != 2:
        raise ValueError("设计矩阵 X 必须为二维")
    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)
    if Y.ndim != 2:
        raise ValueError("响应矩阵 Y 必须为一维或二维")
    if X.shape[0] != Y.shape[0]:
        raise ValueError(f"X 与 Y 行数不一致: {X.shape[0]} vs {Y.shape[0]}")
    if X.shape[1] != 4:
        raise ValueError("本项目设计矩阵应为 4 列")
    if Y.shape[1] != 2:
        raise ValueError("本项目响应矩阵应为 2 列（Δx, Δy）")
    if not (np.all(np.isfinite(X)) and np.all(np.isfinite(Y))):
        raise ValueError("X 或 Y 含有非有限值")
    return X, Y


def solve_ols(
    X: np.ndarray, Y: np.ndarray, *, rcond: float = DEFAULT_RCOND
) -> tuple[np.ndarray, DesignDiagnostics, dict]:
    """普通最小二乘：使用 numpy.linalg.lstsq 求解（不显式求逆）。"""
    X, Y = _validate_xy(X, Y)
    coef_t, residuals, rank, singular_values = np.linalg.lstsq(X, Y, rcond=rcond)
    diagnostics = design_diagnostics(X, rcond=rcond)
    # lstsq 返回的 rank 与诊断一致；残差仅在全秩时由 lstsq 直接给出
    info = {
        "lstsq_rank": int(rank),
        "lstsq_residual_sum_of_squares": np.asarray(residuals).ravel().tolist(),
        "lstsq_singular_values": np.asarray(singular_values).ravel().tolist(),
        "solver": "numpy.linalg.lstsq",
    }
    return np.asarray(coef_t).T, diagnostics, info


def solve_svd(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    rcond: float = DEFAULT_RCOND,
    truncation: int | None = None,
) -> tuple[np.ndarray, DesignDiagnostics, dict]:
    """显式 SVD + 截断伪逆求解。

    X = U Σ Vᵀ，则 Θ̂ = V Σ⁺ Uᵀ Y，其中 Σ⁺ 对保留的奇异值取 1/σi，
    被截断的奇异值置 0。这样即使 X 秩亏或病态，也能得到唯一的
    最小范数最小二乘解（参数可辨识性下降）。
    """
    X, Y = _validate_xy(X, Y)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    if s.size == 0 or s[0] <= 0:
        raise ValueError("设计矩阵全零，无法辨识参数")

    tolerance = rcond * s[0]
    if truncation is None:
        keep_mask = s > tolerance
    else:
        k = int(np.clip(truncation, 0, s.size))
        keep_mask = np.zeros(s.size, dtype=bool)
        keep_mask[:k] = True
        # 显式截断时也不允许除零
        keep_mask &= s > 0

    rank_used = int(np.sum(keep_mask))
    if rank_used == 0:
        raise ValueError("所有奇异值均被截断，无法辨识参数")

    s_inv = np.zeros_like(s)
    s_inv[keep_mask] = 1.0 / s[keep_mask]
    # pinv = V Σ⁺ Uᵀ = (Vᵀ)ᵀ diag(1/σ) Uᵀ
    pseudo_inverse = (Vt.T * s_inv) @ U.T
    coef_t = pseudo_inverse @ Y
    diagnostics = design_diagnostics(X, rcond=rcond)
    retained_cond = (
        float(s[0] / s[keep_mask][-1]) if np.any(keep_mask) else float("inf")
    )
    info = {
        "solver": "explicit_svd",
        "truncation_requested": truncation,
        "rank_used": rank_used,
        "tolerance": float(tolerance),
        "retained_singular_values": s[keep_mask].tolist(),
        "retained_condition_number": retained_cond,
        "singular_values": s.tolist(),
    }
    return np.asarray(coef_t).T, diagnostics, info


def fit_ols(
    X: np.ndarray, Y: np.ndarray, *, rcond: float = DEFAULT_RCOND
) -> FitResult:
    """OLS 参数辨识的便捷封装。"""
    coef, diagnostics, info = solve_ols(X, Y, rcond=rcond)
    residuals = Y - X @ coef.T
    return FitResult(
        params=ErrorParameters.from_matrix(coef),
        method="OLS",
        residuals_um=residuals,
        diagnostics=diagnostics,
        rank_used=diagnostics.rank,
        extra=info,
    )


def fit_svd(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    rcond: float = DEFAULT_RCOND,
    truncation: int | None = None,
) -> FitResult:
    """显式 SVD 参数辨识的便捷封装。"""
    coef, diagnostics, info = solve_svd(X, Y, rcond=rcond, truncation=truncation)
    residuals = Y - X @ coef.T
    return FitResult(
        params=ErrorParameters.from_matrix(coef),
        method="SVD",
        residuals_um=residuals,
        diagnostics=diagnostics,
        rank_used=int(info["rank_used"]),
        extra=info,
    )


def effective_parameter_count(X: np.ndarray, rcond: float = DEFAULT_RCOND) -> int:
    """返回设计矩阵在当前阈值下的有效秩，用于判断参数可辨识性。"""
    return design_diagnostics(X, rcond=rcond).rank


def check_identifiability(
    X: np.ndarray, rcond: float = DEFAULT_RCOND
) -> tuple[bool, list[str]]:
    """检查 4 个设计矩阵列是否全部可辨识，并给出中文原因。"""
    diag = design_diagnostics(X, rcond=rcond)
    problems: list[str] = []
    if not diag.is_full_column_rank:
        problems.append(
            f"设计矩阵秩为 {diag.rank}/{diag.n_columns}，存在不可辨识参数方向"
        )
    if diag.n_rows < diag.n_columns:
        problems.append(
            f"测量次数 {diag.n_rows} 少于参数列数 {diag.n_columns}"
        )
    if np.unique(X[:, 3]).size < 2:
        problems.append("所有测量温度相同，温度漂移参数与零点偏移不可区分")
    return len(problems) == 0, problems
