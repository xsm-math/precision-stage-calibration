"""Huber 鲁棒估计、IRLS 与鲁棒权重测试。"""

from __future__ import annotations

import numpy as np
import pytest

from src.calibration_design import uniform_scheme
from src.error_model import ErrorParameters
from src.least_squares import fit_ols
from src.robust_estimation import (
    build_stacked_system,
    fit_huber_irls,
    fit_huber_scipy,
    huber_loss,
    huber_loss_total,
    huber_weight,
    mad_scale,
    stacked_beta_to_params,
)
from src.simulation import generate_measurements


def test_huber_loss_formula():
    r = np.array([0.0, 1.0, 2.0, 3.0, -3.0])
    delta = 2.0
    expected = np.array([0.0, 0.5, 2.0, 2.0 * (3 - 1), 2.0 * (3 - 1)])
    assert np.allclose(huber_loss(r, delta), expected)
    with pytest.raises(ValueError):
        huber_loss(r, 0.0)


def test_huber_weight_formula():
    r = np.array([0.0, 1.0, 2.0, 3.0, -4.0])
    delta = 2.0
    expected = np.array([1.0, 1.0, 1.0, 2.0 / 3.0, 0.5])
    assert np.allclose(huber_weight(r, delta), expected)
    # 权重始终位于 (0, 1]
    w = huber_weight(np.linspace(-100, 100, 101), 1.345)
    assert np.all(w > 0) and np.all(w <= 1.0)


def test_mad_scale_matches_definition():
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    # median=3, |r-median|=[2,1,0,1,2], median=1 -> 1.4826
    assert mad_scale(values) == pytest.approx(1.4826)


def test_huber_loss_total_standardized():
    r = np.array([0.0, 2.0, 4.0])
    # scale=2 -> standardized [0,1,2], delta=2 -> 0 + 0.5 + 2 = 2.5
    assert huber_loss_total(r, 2.0, scale=2.0) == pytest.approx(2.5)


def test_stacked_system_structure():
    X = np.arange(12, dtype=float).reshape(3, 4)
    Y = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    Z, y = build_stacked_system(X, Y)
    assert Z.shape == (6, 8)
    assert np.allclose(Z[:3, :4], X)
    assert np.allclose(Z[:3, 4:], 0.0)
    assert np.allclose(Z[3:, :4], 0.0)
    assert np.allclose(Z[3:, 4:], X)
    assert np.allclose(y, [1, 3, 5, 2, 4, 6])
    params = stacked_beta_to_params(np.arange(8, dtype=float))
    assert np.allclose(params.a, [0, 1, 2, 3])
    assert np.allclose(params.b, [4, 5, 6, 7])


def test_irls_robust_against_outliers(world):
    scheme = uniform_scheme(world.pool, 60, world.constraints, name="huber_robust")
    data = generate_measurements(
        world.true_model,
        scheme.x_mm,
        scheme.y_mm,
        scheme.delta_t_c,
        noise_std_um=0.3,
        outlier_fraction=0.2,
        outlier_min_um=20.0,
        outlier_max_um=50.0,
        rng=np.random.default_rng(11),
    )
    ols = fit_ols(data.design_matrix, data.response_matrix)
    huber = fit_huber_irls(
        data.design_matrix, data.response_matrix, delta=1.345
    )
    def rel_error(params):
        return float(
            np.linalg.norm(params.to_flat() - world.truth.to_flat())
            / np.linalg.norm(world.truth.to_flat())
        )
    assert rel_error(huber.params) < rel_error(ols.params)
    assert rel_error(huber.params) < 0.2
    assert huber.extra["converged"] is True
    assert huber.extra["n_downweighted_equations"] > 0
    assert 1 <= huber.extra["n_iterations"] <= 100


def test_huber_with_large_delta_equals_ols(world):
    scheme = uniform_scheme(world.pool, 30, world.constraints, name="huber_ols")
    data = generate_measurements(
        world.true_model,
        scheme.x_mm,
        scheme.y_mm,
        scheme.delta_t_c,
        noise_std_um=0.5,
        outlier_fraction=0.0,
        rng=np.random.default_rng(12),
    )
    ols = fit_ols(data.design_matrix, data.response_matrix)
    huber = fit_huber_irls(
        data.design_matrix, data.response_matrix, delta=1e6
    )
    assert np.allclose(huber.params.a, ols.params.a, atol=1e-8)
    assert np.allclose(huber.params.b, ols.params.b, atol=1e-8)


def test_huber_scipy_matches_irls(world):
    scheme = uniform_scheme(world.pool, 40, world.constraints, name="huber_scipy")
    data = generate_measurements(
        world.true_model,
        scheme.x_mm,
        scheme.y_mm,
        scheme.delta_t_c,
        noise_std_um=0.5,
        outlier_fraction=0.05,
        rng=np.random.default_rng(13),
    )
    irls = fit_huber_irls(data.design_matrix, data.response_matrix, delta=1.345)
    scipy_fit = fit_huber_scipy(data.design_matrix, data.response_matrix, delta=1.345)
    diff = np.linalg.norm(scipy_fit.params.to_flat() - irls.params.to_flat())
    scale = np.linalg.norm(irls.params.to_flat())
    assert diff / scale < 1e-2


def test_irls_convergence_flags_and_weights_shape(world):
    scheme = uniform_scheme(world.pool, 20, world.constraints, name="huber_flags")
    data = generate_measurements(
        world.true_model,
        scheme.x_mm,
        scheme.y_mm,
        scheme.delta_t_c,
        noise_std_um=0.5,
        outlier_fraction=0.0,
        rng=np.random.default_rng(14),
    )
    fit = fit_huber_irls(data.design_matrix, data.response_matrix)
    assert fit.method == "Huber"
    assert fit.extra["converged"] is True
    assert len(fit.extra["per_measurement_weights"]) == data.n_measurements
    assert np.all(np.asarray(fit.extra["per_measurement_weights"]) > 0)


def test_parameter_only_difference_in_loss_scale():
    """Huber 估计应以固定尺度标准化残差，尺度参数不应改变损失形状。"""
    r = np.array([0.5, 1.0, 5.0])
    loss1 = huber_loss_total(r, delta=1.345, scale=1.0)
    loss2 = huber_loss_total(r / 2.0, delta=1.345, scale=1.0)
    assert loss1 != pytest.approx(loss2)
    assert huber_loss_total(r, delta=1.345, scale=1.0) == pytest.approx(
        huber_loss_total(r / 2.0, delta=1.345, scale=0.5)
    )
