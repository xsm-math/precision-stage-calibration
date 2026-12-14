"""误差补偿（仿射逆映射）测试。"""

from __future__ import annotations

import numpy as np
import pytest

from src.compensation import (
    affine_matrix,
    affine_offset_mm,
    compensated_commands,
    evaluate_compensation,
    evaluate_without_compensation,
    execute_commands,
)
from src.error_model import ErrorParameters, LinearErrorModel, ModelMismatch, StageConfig
from src.metrics import error_metrics


def test_exact_inverse_with_true_parameters(world):
    result = evaluate_compensation(
        world.true_model,
        world.truth,
        world.test_targets,
        name="exact",
        observation_noise_um=0.0,
    )
    assert np.max(result.radial_error_um) < 1e-9
    assert np.allclose(result.actual_x_mm, result.target_x_mm, atol=1e-12)
    assert np.allclose(result.actual_y_mm, result.target_y_mm, atol=1e-12)


def test_zero_parameters_give_no_compensation(world):
    targets = world.test_targets
    zero = ErrorParameters.zeros()
    commands = compensated_commands(zero, targets.x_mm, targets.y_mm, targets.delta_t_c)
    assert np.allclose(commands[:, 0], targets.x_mm, atol=1e-15)
    assert np.allclose(commands[:, 1], targets.y_mm, atol=1e-15)
    result = evaluate_compensation(
        world.true_model, zero, targets, observation_noise_um=0.0
    )
    # 不补偿时的实际误差应等于真实模型误差
    truth_error = world.true_model.linear_error_um(
        targets.x_mm, targets.y_mm, targets.delta_t_c
    )
    assert np.allclose(result.error_x_um, truth_error[:, 0], atol=1e-10)
    assert np.allclose(result.error_y_um, truth_error[:, 1], atol=1e-10)


def test_actual_and_observed_positions_are_distinct_with_noise(world):
    result = evaluate_compensation(
        world.true_model,
        world.truth,
        world.test_targets,
        observation_noise_um=1.0,
        rng=np.random.default_rng(0),
    )
    assert not np.allclose(result.actual_x_mm, result.observed_x_mm)
    # 定位精度指标应基于实际位置，而不是观测位置
    expected_metrics = error_metrics(result.error_x_um, result.error_y_um)
    assert result.metrics()["rmse_um"] == pytest.approx(expected_metrics["rmse_um"])


def test_uncompensated_equals_true_model_error(world):
    targets = world.test_targets
    result = evaluate_without_compensation(
        world.true_model, targets, observation_noise_um=0.0
    )
    true_error = world.true_model.linear_error_um(
        targets.x_mm, targets.y_mm, targets.delta_t_c
    )
    assert np.allclose(result.error_x_um, true_error[:, 0], atol=1e-10)
    assert np.allclose(result.error_y_um, true_error[:, 1], atol=1e-10)
    assert np.allclose(result.command_x_mm, targets.x_mm)


def test_temperature_dependent_compensation(world):
    # 只取 ΔT=5 °C 的目标点，真实参数应完全补偿
    targets = world.test_targets.subset_at_temperature(5.0)
    result = evaluate_compensation(
        world.true_model, world.truth, targets, observation_noise_um=0.0
    )
    assert np.max(result.radial_error_um) < 1e-9

    # 若错误地忽略温度项（a3=b3=0），应残留约 b3*ΔT 的热漂移
    no_temp = ErrorParameters(
        a=np.array([world.truth.a[0], world.truth.a[1], world.truth.a[2], 0.0]),
        b=np.array([world.truth.b[0], world.truth.b[1], world.truth.b[2], 0.0]),
    )
    wrong = evaluate_compensation(
        world.true_model, no_temp, targets, observation_noise_um=0.0
    )
    expected_bias_x = world.truth.a[3] * 5.0
    expected_bias_y = world.truth.b[3] * 5.0
    assert np.mean(wrong.error_x_um) == pytest.approx(expected_bias_x, abs=1e-6)
    assert np.mean(wrong.error_y_um) == pytest.approx(expected_bias_y, abs=1e-6)


def test_execute_commands_matches_forward_model(world):
    targets = world.test_targets
    commands = compensated_commands(world.truth, targets.x_mm, targets.y_mm, targets.delta_t_c)
    actual, observed = execute_commands(
        world.true_model, commands[:, 0], commands[:, 1], targets.delta_t_c,
        observation_noise_um=0.0,
    )
    expected = world.true_model.command_to_actual_position(
        commands[:, 0], commands[:, 1], targets.delta_t_c
    )
    assert np.allclose(actual, expected, atol=1e-15)
    assert np.allclose(observed, actual, atol=1e-15)


def test_affine_constructions_consistent():
    stage = StageConfig()
    params = ErrorParameters.from_lists([1.0, 0.02, 0.01, 0.3], [-0.5, 0.01, -0.02, 0.2])
    A = affine_matrix(params)
    assert A.shape == (2, 2)
    c = affine_offset_mm(params, np.array([0.0, 2.5]))
    assert c.shape == (2, 2)
    assert c[0, 0] == pytest.approx(0.001)
    assert c[0, 1] == pytest.approx(-0.0005)
    assert c[1, 0] == pytest.approx(0.001 + 0.3 * 2.5 * 0.001)
    assert c[1, 1] == pytest.approx(-0.0005 + 0.2 * 2.5 * 0.001)


def test_command_shift_reports_compensation_amount(world):
    targets = world.test_targets
    result = evaluate_compensation(
        world.true_model, world.truth, targets, observation_noise_um=0.0
    )
    assert np.all(result.command_shift_um > 0)
    assert np.allclose(
        result.command_shift_um,
        np.hypot(result.command_x_mm - targets.x_mm, result.command_y_mm - targets.y_mm)
        * 1000.0,
        atol=1e-10,
    )


def test_model_mismatch_leaves_residual_error(world):
    mismatch = ModelMismatch(enabled=True, x2_um_per_mm2=0.0002, y2_um_per_mm2=-0.0002)
    mismatch_model = LinearErrorModel(world.truth, world.stage, mismatch)
    targets = world.test_targets
    result = evaluate_compensation(
        mismatch_model, world.truth, targets, observation_noise_um=0.0
    )
    # 即使参数完全正确，未建模的二阶项仍会留下残余误差
    assert np.max(result.radial_error_um) > 0.5


def test_metrics_by_temperature_partition(world):
    result = evaluate_compensation(
        world.true_model, world.truth, world.test_targets, observation_noise_um=0.0
    )
    metrics = result.at_temperature(2.5).metrics()
    assert metrics["n"] == 70
    assert np.isfinite(metrics["rmse_um"])
