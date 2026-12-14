"""Huber 鲁棒参数估计（IRLS 迭代重加权最小二乘）。

为什么 OLS 对异常点敏感
-----------------------
OLS 最小化残差平方和 Σ r_i²，二次损失在 |r| 较大时导数 2r 随残差线性增长，
一个 30 μm 的异常点会产生约 (30/0.5)² = 3600 倍于正常点的“话语权”，
足以把参数拉偏。

Huber 损失
----------
      ρ_δ(r) = 0.5·r²,              |r| ≤ δ
      ρ_δ(r) = δ·(|r| - 0.5·δ),     |r| > δ
其中 r 为按鲁棒尺度标准化的残差，δ 为调节常数（本工程 δ=1.345，对应
正态噪声下约 95% 的渐近效率）。当残差超过阈值后，损失由二次变为线性，
异常点的影响被限制。

IRLS 权重
---------
对 ρ_δ 求导得影响函数 ψ_δ(r) = min(δ, max(-δ, r))，令 ψ_δ(r) = w(r)·r：

      w(r) = 1,            |r| ≤ δ
      w(r) = δ / |r|,      |r| > δ

于是 Huber M 估计可写成迭代加权最小二乘：
      β^{(k+1)} = argmin_β Σ w_i^{(k)} (y_i - z_iᵀβ)²
      w_i^{(k)} = w(r_i^{(k)} / s)
其中 s 为残差鲁棒尺度（MAD：s = 1.4826·median(|r - median(r)|)）。

实现细节
--------
两个输出轴共享同一个设计矩阵 X。为了用标量残差做鲁棒加权，本模块把
两个方程“堆叠”为 2n×8 的块对角方程组：

    [X  0] [a]   [Ya_x]
    [0  X] [b] = [Ya_y]

再对标量残差逐条计算 Huber 权重。这样异常点对 Δx、Δy 两个方向的影响
分别被下降，而不必人为假设两个方向相关。
"""

from __future__ import annotations

import numpy as np

from .error_model import ErrorParameters
from .least_squares import (
    DEFAULT_RCOND,
    FitResult,
    _validate_xy,
    design_diagnostics,
)


# ---------------------------------------------------------------------------
# 损失、权重与尺度
# ---------------------------------------------------------------------------
def huber_loss(residuals: object, delta: float = 1.0) -> np.ndarray:
    """逐元素 Huber 损失 ρ_δ(r)。"""
    if delta <= 0:
        raise ValueError("Huber 阈值 delta 必须为正")
    r = np.abs(np.asarray(residuals, dtype=float))
    return np.where(r <= delta, 0.5 * r**2, delta * (r - 0.5 * delta))


def huber_weight(residuals: object, delta: float = 1.0) -> np.ndarray:
    """逐元素 IRLS 权重 w(r)。"""
    if delta <= 0:
        raise ValueError("Huber 阈值 delta 必须为正")
    r = np.abs(np.asarray(residuals, dtype=float))
    w = np.ones_like(r)
    mask = r > delta
    w[mask] = delta / r[mask]
    return w


def huber_loss_total(
    residuals: object,
    delta: float = 1.0,
    *,
    scale: float = 1.0,
) -> float:
    """标准化残差的 Huber 损失总和：Σ ρ_δ(r_i / s)。"""
    r = np.asarray(residuals, dtype=float).ravel() / float(scale)
    return float(np.sum(huber_loss(r, delta)))


def mad_scale(residuals: object, *, floor: float = 1e-12) -> float:
    """MAD 鲁棒尺度估计：s = 1.4826 · median(|r - median(r)|)。

    正态分布下 1.4826·MAD 是标准差的一致估计；对异常值不敏感。
    """
    r = np.asarray(residuals, dtype=float).ravel()
    if r.size == 0:
        return float(floor)
    med = np.median(r)
    mad = np.median(np.abs(r - med))
    return float(max(1.4826 * mad, floor))


# ---------------------------------------------------------------------------
# 块对角方程组
# ---------------------------------------------------------------------------
def build_stacked_system(
    X: np.ndarray, Y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """构造 2n×8 块对角设计矩阵与 2n 维响应向量。"""
    X, Y = _validate_xy(X, Y)
    n = X.shape[0]
    Z = np.zeros((2 * n, 8), dtype=float)
    Z[:n, :4] = X
    Z[n:, 4:] = X
    y_vec = np.concatenate([Y[:, 0], Y[:, 1]])
    return Z, y_vec


def stacked_beta_to_params(beta: np.ndarray) -> ErrorParameters:
    beta = np.asarray(beta, dtype=float).ravel()
    if beta.size != 8:
        raise ValueError("堆叠参数向量长度必须为 8")
    return ErrorParameters(a=beta[:4], b=beta[4:])


# ---------------------------------------------------------------------------
# 显式目标函数与梯度（便于用 SciPy 做交叉验证）
# ---------------------------------------------------------------------------
def huber_objective_and_gradient(
    beta: np.ndarray,
    Z: np.ndarray,
    y_vec: np.ndarray,
    *,
    delta: float = 1.345,
    scale: float = 1.0,
) -> tuple[float, np.ndarray]:
    """标准化残差 Huber 目标的函数值与解析梯度（用于 SciPy 优化）。"""
    r = (y_vec - Z @ beta) / scale
    loss = float(np.sum(huber_loss(r, delta)))
    psi = np.clip(r, -delta, delta)  # Huber 影响函数
    gradient = -(Z.T @ psi) / scale
    return loss, gradient


# ---------------------------------------------------------------------------
# IRLS 主算法
# ---------------------------------------------------------------------------
def fit_huber_irls(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    delta: float = 1.345,
    max_iter: int = 100,
    tol: float = 1e-8,
    rcond: float = DEFAULT_RCOND,
) -> FitResult:
    """用 IRLS 求解 Huber M 估计。

    Parameters
    ----------
    X : ndarray (n, 4)
        设计矩阵 [1, x, y, ΔT]。
    Y : ndarray (n, 2)
        观测误差 [Δx, Δy]，单位 μm。
    delta : float
        Huber 阈值（以鲁棒尺度 s 为单位），默认 1.345。
    max_iter : int
        最大迭代次数。
    tol : float
        参数相对变化收敛阈值。
    rcond : float
        SVD 截断阈值，与 OLS/SVD 保持一致。

    返回的 FitResult.extra 中包含迭代次数、收敛标记、尺度、阈值、
    每次迭代的损失与逐方程权重，便于分析鲁棒机制。
    """
    if delta <= 0:
        raise ValueError("Huber 阈值 delta 必须为正")
    if max_iter < 1:
        raise ValueError("max_iter 必须为正")
    X, Y = _validate_xy(X, Y)
    Z, y_vec = build_stacked_system(X, Y)

    # ---- 1) OLS 初始化 -------------------------------------------------
    beta, *_ = np.linalg.lstsq(Z, y_vec, rcond=rcond)
    residual = y_vec - Z @ beta
    # 初始尺度仅作为第一轮迭代的起点，之后每轮由当前残差的 MAD 重新估计。
    # 这样可避免“用被异常点污染过的 OLS 残差”一次性固定尺度的缺陷。
    scale = mad_scale(residual, floor=1e-9)
    loss_history: list[float] = [huber_loss_total(residual, delta, scale=max(scale, 1e-9))]
    converged = False
    iteration = 0
    weights = np.ones_like(y_vec)
    degenerate = False
    for iteration in range(1, max_iter + 1):
        residual = y_vec - Z @ beta
        scale = max(mad_scale(residual, floor=1e-9), 1e-9)
        if scale <= 1e-8 and np.linalg.norm(residual) <= 1e-8:
            # 无噪声且模型完全可辨识：MAD=0，退化为普通最小二乘
            degenerate = True
            weights = np.ones_like(y_vec)
            break
        standardized = residual / scale
        weights = huber_weight(standardized, delta)
        sqrt_w = np.sqrt(weights)
        # 加权最小二乘：min Σ w_i (y_i - z_iᵀβ)²
        beta_new, *_ = np.linalg.lstsq(Z * sqrt_w[:, None], y_vec * sqrt_w, rcond=rcond)
        change = np.linalg.norm(beta_new - beta) / (np.linalg.norm(beta) + 1e-12)
        beta = beta_new
        residual_new = y_vec - Z @ beta
        loss_scale = scale
        loss_history.append(
            huber_loss_total(residual_new, delta, scale=loss_scale)
        )
        if change < tol:
            converged = True
            break

    residual_new = y_vec - Z @ beta
    if not degenerate:
        scale = max(mad_scale(residual_new, floor=1e-9), 1e-9)
        weights = huber_weight(residual_new / scale, delta)
    else:
        weights = np.ones_like(y_vec)
    threshold_um = delta * scale

    params = stacked_beta_to_params(beta)
    residuals_matrix = Y - X @ params.as_matrix().T
    n = X.shape[0]
    weights_x = weights[:n]
    weights_y = weights[n:]
    per_measurement_weights = 0.5 * (weights_x + weights_y)
    diagnostics = design_diagnostics(X, rcond=rcond)

    return FitResult(
        params=params,
        method="Huber",
        residuals_um=residuals_matrix,
        diagnostics=diagnostics,
        rank_used=diagnostics.rank,
        extra={
            "solver": "IRLS",
            "huber_delta": float(delta),
            "scale_um": float(scale),
            "huber_threshold_um": float(threshold_um),
            "n_iterations": int(iteration),
            "converged": bool(converged or degenerate),
            "degenerate_to_ols": bool(degenerate),
            "loss_history": [float(v) for v in loss_history],
            "weights_x": weights_x.tolist(),
            "weights_y": weights_y.tolist(),
            "per_measurement_weights": per_measurement_weights.tolist(),
            "n_downweighted_equations": int(np.sum(weights < 1.0 - 1e-9)),
        },
    )


def fit_huber_scipy(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    delta: float = 1.345,
    scale: float | None = None,
    max_iter: int = 500,
) -> FitResult:
    """用 SciPy L-BFGS-B 直接优化 Huber 目标，作为 IRLS 的数值交叉验证。

    注意：这里固定与 IRLS 最终结果相同的鲁棒尺度 s（不传则先运行 IRLS
    以获得尺度，再交给 SciPy 独立优化），因此两种实现求解的是同一个优化
    问题，结果应在数值容差内一致。
    """
    from scipy.optimize import minimize

    X, Y = _validate_xy(X, Y)
    Z, y_vec = build_stacked_system(X, Y)
    beta0, *_ = np.linalg.lstsq(Z, y_vec, rcond=DEFAULT_RCOND)
    if scale is None:
        # 尺度必须用鲁棒方式估计；直接用被异常点污染的 OLS 残差 MAD 会偏大，
        # 因此这里复用 IRLS 的最终尺度作为 SciPy 优化的固定标准化尺度。
        irls_reference = fit_huber_irls(X, Y, delta=delta, max_iter=100)
        scale = max(float(irls_reference.extra["scale_um"]), 1e-12)
    result = minimize(
        lambda b: huber_objective_and_gradient(
            b, Z, y_vec, delta=delta, scale=scale
        ),
        beta0,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": max_iter, "ftol": 1e-14, "gtol": 1e-10},
    )
    params = stacked_beta_to_params(result.x)
    residuals = Y - X @ params.as_matrix().T
    diagnostics = design_diagnostics(X)
    return FitResult(
        params=params,
        method="Huber-SciPy",
        residuals_um=residuals,
        diagnostics=diagnostics,
        rank_used=diagnostics.rank,
        extra={
            "solver": "scipy.optimize.minimize(L-BFGS-B)",
            "huber_delta": float(delta),
            "scale_um": float(scale),
            "n_iterations": int(result.nit),
            "converged": bool(result.success),
            "objective": float(result.fun),
            "message": str(result.message),
        },
    )
