"""OLS / SVD 参数辨识与设计矩阵诊断测试。"""

from __future__ import annotations

import numpy as np
import pytest

from src.calibration_design import uniform_scheme
from src.error_model import ErrorParameters, LinearErrorModel, StageConfig
from src.least_squares import (
    check_identifiability,
    design_diagnostics,
    fit_ols,
    fit_svd,
    normalize_columns,
    solve_ols,
    solve_svd,
)
from src.simulation import generate_measurements


def _well_conditioned_system(seed: int = 0):
    rng = np.random.default_rng(seed)
    n = 40
    x = rng.uniform(0, 200, n)
    y = rng.uniform(0, 150, n)
    dt = rng.choice([0.0, 2.5, 5.0], size=n)
    X = np.column_stack([np.ones(n), x, y, dt])
    truth = ErrorParameters.from_lists([1, 0.02, 0.01, 0.1], [-1, 0.01, -0.03, 0.2])
    Y = X @ truth.as_matrix().T + rng.normal(0, 0.1, size=(n, 2))
    return X, Y, truth


def test_ols_and_svd_agree_on_well_conditioned_problem():
    X, Y, _truth = _well_conditioned_system()
    ols = fit_ols(X, Y)
    svd = fit_svd(X, Y)
    assert ols.diagnostics.is_full_column_rank
    assert svd.diagnostics.is_full_column_rank
    assert np.allclose(ols.params.a, svd.params.a, rtol=1e-10, atol=1e-12)
    assert np.allclose(ols.params.b, svd.params.b, rtol=1e-10, atol=1e-12)
    assert np.allclose(ols.residuals_um, svd.residuals_um, atol=1e-10)


def test_noiseless_exact_recovery_both_methods():
    X, _Y, truth = _well_conditioned_system()
    Y_exact = X @ truth.as_matrix().T
    for fit in (fit_ols(X, Y_exact), fit_svd(X, Y_exact)):
        assert np.allclose(fit.params.a, truth.a, atol=1e-10)
        assert np.allclose(fit.params.b, truth.b, atol=1e-10)


def test_rank_deficiency_detected_for_collinear_positions():
    x = np.linspace(0, 100, 20)
    y = 0.75 * x
    dt = np.repeat([0.0, 2.5, 5.0], 7)[:20]
    X = np.column_stack([np.ones(20), x, y, dt])
    diag = design_diagnostics(X)
    assert diag.rank == 3
    assert not diag.is_full_column_rank
    ok, problems = check_identifiability(X)
    assert not ok
    assert any("秩" in p for p in problems)
    # 矩阵奇异值的最小值应接近 0
    assert diag.singular_values[-1] < 1e-10 * diag.singular_values[0]


def test_same_temperature_breaks_thermal_identifiability():
    rng = np.random.default_rng(3)
    n = 20
    X = np.column_stack(
        [np.ones(n), rng.uniform(0, 200, n), rng.uniform(0, 150, n), np.full(n, 2.5)]
    )
    diag = design_diagnostics(X)
    assert diag.rank < 4
    ok, problems = check_identifiability(X)
    assert not ok
    assert any("温度" in p for p in problems)


def test_condition_number_of_known_diagonal_matrix():
    X = np.diag([1.0, 2.0, 3.0, 4.0])
    diag = design_diagnostics(X)
    assert diag.rank == 4
    assert diag.condition_number == pytest.approx(4.0)
    # 列归一化后单位矩阵的条件数为 1
    Xn, norms = normalize_columns(X)
    assert np.allclose(norms, [1.0, 2.0, 3.0, 4.0])
    assert np.allclose(Xn, np.eye(4))
    assert diag.condition_number_normalized == pytest.approx(1.0)


def test_svd_truncation_limits_rank_used():
    x = np.linspace(0, 100, 30)
    y = 0.5 * x
    dt = np.repeat([0.0, 2.5, 5.0], 10)
    X = np.column_stack([np.ones(30), x, y, dt])
    Y = X @ np.array([[1, 2, 3, 4], [5, 6, 7, 8]], float).T
    coef, diagnostics, info = solve_svd(X, Y, truncation=3)
    assert info["rank_used"] == 3
    assert coef.shape == (2, 4)
    with pytest.raises(ValueError):
        solve_svd(X, Y, truncation=0)


def test_ols_and_svd_return_same_solution_on_rank_deficient_min_norm():
    x = np.linspace(0, 100, 20)
    y = 0.75 * x
    dt = np.repeat([0.0, 2.5, 5.0], 7)[:20]
    X = np.column_stack([np.ones(20), x, y, dt])
    Y = X @ np.array([[1, 2, 3, 4], [5, 6, 7, 8]], float).T
    coef_ols, *_ = solve_ols(X, Y)
    coef_svd, *_ = solve_svd(X, Y)
    # 两种最小范数实现应给出相同解（可能在舍入误差内）
    assert np.allclose(coef_ols, coef_svd, atol=1e-8)


def test_fit_predictions_and_residuals(world):
    scheme = uniform_scheme(world.pool, 30, world.constraints, name="pred")
    data = generate_measurements(
        world.true_model, scheme.x_mm, scheme.y_mm, scheme.delta_t_c,
        noise_std_um=0.5, outlier_fraction=0.0, rng=np.random.default_rng(5),
    )
    fit = fit_ols(data.design_matrix, data.response_matrix)
    predicted = fit.predict(data.design_matrix)
    assert np.allclose(
        predicted + fit.residuals_um, data.response_matrix, atol=1e-10
    )
    assert fit.residual_norm() >= 0


def test_invalid_design_matrix_rejected():
    with pytest.raises(ValueError):
        fit_ols(np.ones((5, 3)), np.zeros((5, 2)))
    with pytest.raises(ValueError):
        fit_ols(np.ones((5, 4)), np.zeros((4, 2)))
