"""仿真数据生成、目标点集与数据划分测试。"""

from __future__ import annotations

import numpy as np
import pytest

from src.calibration_design import uniform_scheme
from src.error_model import ErrorParameters, LinearErrorModel, StageConfig
from src.least_squares import fit_ols
from src.simulation import (
    generate_measurements,
    make_grid_positions,
    make_target_set,
    positions_overlap,
)


def test_noiseless_measurements_equal_true_position(world):
    scheme = uniform_scheme(world.pool, 30, world.constraints, name="noiseless")
    data = generate_measurements(
        world.true_model,
        scheme.x_mm,
        scheme.y_mm,
        scheme.delta_t_c,
        noise_std_um=0.0,
        outlier_fraction=0.0,
        rng=np.random.default_rng(0),
    )
    assert np.allclose(data.x_obs_mm, data.x_true_mm, atol=1e-15)
    assert np.allclose(data.y_obs_mm, data.y_true_mm, atol=1e-15)
    assert np.allclose(
        data.x_error_um,
        data.x_true_error_um,
        atol=1e-12,
    )
    expected_x = data.x_cmd_mm + data.x_true_error_um / 1000.0
    assert np.allclose(data.x_true_mm, expected_x, atol=1e-15)


def test_noiseless_parameter_recovery(world):
    scheme = uniform_scheme(world.pool, 40, world.constraints, name="recover")
    data = generate_measurements(
        world.true_model,
        scheme.x_mm,
        scheme.y_mm,
        scheme.delta_t_c,
        noise_std_um=0.0,
        outlier_fraction=0.0,
        rng=np.random.default_rng(1),
    )
    fit = fit_ols(data.design_matrix, data.response_matrix)
    assert np.allclose(fit.params.a, world.truth.a, atol=1e-9)
    assert np.allclose(fit.params.b, world.truth.b, atol=1e-9)


def test_outlier_flags_and_perturbations(world):
    scheme = uniform_scheme(world.pool, 60, world.constraints, name="outlier")
    data = generate_measurements(
        world.true_model,
        scheme.x_mm,
        scheme.y_mm,
        scheme.delta_t_c,
        noise_std_um=0.5,
        outlier_fraction=0.1,
        outlier_min_um=10.0,
        outlier_max_um=20.0,
        rng=np.random.default_rng(2),
    )
    assert data.n_measurements == scheme.n_measurements
    assert data.n_outliers == int(np.sum(data.is_outlier))
    # 异常点只污染观测，不应改变真实误差
    assert np.allclose(data.x_true_error_um, world.true_model.linear_error_um(
        data.x_cmd_mm, data.y_cmd_mm, data.delta_t_c
    )[:, 0], atol=1e-12)
    if data.n_outliers > 0:
        outlier_perturb = np.hypot(
            data.x_perturb_um[data.is_outlier], data.y_perturb_um[data.is_outlier]
        )
        assert np.all(outlier_perturb > 0)


def test_generation_reproducible_with_same_seed(world):
    scheme = uniform_scheme(world.pool, 24, world.constraints, name="repro")
    kwargs = dict(noise_std_um=0.5, outlier_fraction=0.05)
    data_a = generate_measurements(
        world.true_model, scheme.x_mm, scheme.y_mm, scheme.delta_t_c,
        rng=np.random.default_rng(42), **kwargs,
    )
    data_b = generate_measurements(
        world.true_model, scheme.x_mm, scheme.y_mm, scheme.delta_t_c,
        rng=np.random.default_rng(42), **kwargs,
    )
    assert np.array_equal(data_a.x_obs_mm, data_b.x_obs_mm)
    assert np.array_equal(data_a.is_outlier, data_b.is_outlier)

    data_c = generate_measurements(
        world.true_model, scheme.x_mm, scheme.y_mm, scheme.delta_t_c,
        rng=np.random.default_rng(43), **kwargs,
    )
    assert not np.array_equal(data_a.x_obs_mm, data_c.x_obs_mm)


def test_grid_positions_ordering_and_bounds():
    positions = make_grid_positions((0.0, 100.0), (0.0, 60.0), 5, 3)
    assert positions.shape == (15, 2)
    # 行优先：前 5 个点是同一 y、x 递增
    assert np.allclose(positions[:5, 1], 0.0)
    assert np.allclose(positions[:5, 0], [0.0, 25.0, 50.0, 75.0, 100.0])
    assert positions[:, 0].min() == 0.0 and positions[:, 0].max() == 100.0


def test_target_sets_are_disjoint_and_within_bounds(world):
    pool_positions = np.column_stack([world.pool.positions_x_mm, world.pool.positions_y_mm])
    val = world.validation_targets.unique_positions()
    test = world.test_targets.unique_positions()
    assert not positions_overlap(pool_positions, val)
    assert not positions_overlap(pool_positions, test)
    assert not positions_overlap(val, test)
    for positions in (pool_positions, val, test):
        assert np.all(positions[:, 0] >= world.stage.allowed_x_range_mm[0] - 1e-9)
        assert np.all(positions[:, 0] <= world.stage.allowed_x_range_mm[1] + 1e-9)
        assert np.all(positions[:, 1] >= world.stage.allowed_y_range_mm[0] - 1e-9)
        assert np.all(positions[:, 1] <= world.stage.allowed_y_range_mm[1] + 1e-9)


def test_target_set_temperature_blocks(world):
    targets = make_target_set(world.stage, 3, 2, name="tiny")
    assert targets.n_temperatures == 3
    assert targets.n_targets == 3 * 2 * 3
    assert np.allclose(np.unique(targets.delta_t_c), [0.0, 2.5, 5.0])
    ref = targets.subset_at_temperature(0.0)
    assert ref.n_targets == 6


def test_positions_overlap_detection():
    a = np.array([[0.0, 0.0], [1.0, 1.0]])
    b = np.array([[1.0, 1.0], [2.0, 2.0]])
    c = np.array([[0.5, 0.5], [2.0, 2.0]])
    assert positions_overlap(a, b)
    assert not positions_overlap(a, c)


def test_measurement_summary_fields(world):
    scheme = uniform_scheme(world.pool, 12, world.constraints, name="summary")
    data = generate_measurements(
        world.true_model, scheme.x_mm, scheme.y_mm, scheme.delta_t_c,
        noise_std_um=0.2, outlier_fraction=0.0, rng=np.random.default_rng(7),
    )
    summary = data.summary()
    assert summary["n_measurements"] == 12
    assert summary["n_outliers"] == 0
    assert len(summary["temperature_levels_used"]) == 3
    assert np.isfinite(summary["condition_number"])
