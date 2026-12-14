"""端到端流程、数据划分无泄漏与随机种子可复现性测试。"""

from __future__ import annotations

import json

import numpy as np
import pytest

from experiments.common import (
    build_world,
    evaluate_scheme_objectives,
    fit_and_evaluate,
    generate_candidate_schemes,
    make_calibration_data,
    save_json,
    validation_rmse_for_scheme,
)
from src.calibration_design import uniform_scheme
from src.compensation import evaluate_compensation, evaluate_without_compensation
from src.least_squares import fit_ols
from src.simulation import save_true_parameters


def test_seeds_are_a_fixed_predeclared_sequence(config):
    world = build_world(config)
    n = int(config["experiments"]["seeds"])
    assert world.seeds == list(range(n))
    assert len(set(world.seeds)) == n


def test_calibration_data_reproducible_and_seed_dependent(world):
    scheme = uniform_scheme(world.pool, 24, world.constraints, name="pipeline")
    data_a = make_calibration_data(world, scheme, seed=7)
    data_b = make_calibration_data(world, scheme, seed=7)
    data_c = make_calibration_data(world, scheme, seed=8)
    assert np.array_equal(data_a.x_obs_mm, data_b.x_obs_mm)
    assert np.array_equal(data_a.y_obs_mm, data_b.y_obs_mm)
    assert not np.array_equal(data_a.x_obs_mm, data_c.x_obs_mm)
    # 真实误差只由真实模型决定，与测量种子无关
    assert np.array_equal(data_a.x_true_error_um, data_c.x_true_error_um)


def test_fit_and_evaluation_reproducible(world):
    scheme = uniform_scheme(world.pool, 30, world.constraints, name="pipeline_eval")
    row_a, fit_a, data_a, result_a = fit_and_evaluate(
        world, scheme, seed=3, method="OLS", targets=world.test_targets,
        eval_seed=999, observation_noise_um=0.0,
    )
    row_b, fit_b, data_b, result_b = fit_and_evaluate(
        world, scheme, seed=3, method="OLS", targets=world.test_targets,
        eval_seed=999, observation_noise_um=0.0,
    )
    assert row_a["rmse_um"] == pytest.approx(row_b["rmse_um"])
    assert np.allclose(fit_a.params.to_flat(), fit_b.params.to_flat())
    assert np.array_equal(result_a.actual_x_mm, result_b.actual_x_mm)

    row_other, *_ = fit_and_evaluate(
        world, scheme, seed=4, method="OLS", targets=world.test_targets,
        eval_seed=999, observation_noise_um=0.0,
    )
    assert row_other["rmse_um"] != pytest.approx(row_a["rmse_um"])


def test_observed_noise_does_not_change_actual_position_metrics(world):
    targets = world.test_targets
    result_clean = evaluate_compensation(
        world.true_model, world.truth, targets, observation_noise_um=0.0
    )
    result_noisy = evaluate_compensation(
        world.true_model, world.truth, targets, observation_noise_um=2.0,
        rng=np.random.default_rng(0),
    )
    assert np.allclose(result_clean.actual_x_mm, result_noisy.actual_x_mm)
    assert result_clean.metrics()["rmse_um"] == pytest.approx(
        result_noisy.metrics()["rmse_um"]
    )
    assert not np.allclose(result_clean.observed_x_mm, result_noisy.observed_x_mm)


def test_validation_objective_does_not_touch_test_targets(config):
    """改变测试集不应改变方案验证目标 f1，证明测试集未参与方案选择。"""
    world = build_world(config)
    scheme = uniform_scheme(world.pool, 20, world.constraints, name="leak_check")
    f1_before, _ = validation_rmse_for_scheme(world, scheme, n_seeds=3)
    # 把测试目标替换为完全不同的点集（模拟“测试数据换了一批”）
    backup = world.test_targets
    world.test_targets = backup.subset_at_temperature(5.0)
    try:
        f1_after, _ = validation_rmse_for_scheme(world, scheme, n_seeds=3)
    finally:
        world.test_targets = backup
    assert f1_before == pytest.approx(f1_after)


def test_candidate_generation_deterministic(config):
    world = build_world(config)
    schemes_a = generate_candidate_schemes(world, [12, 20], random_per_budget=2)
    schemes_b = generate_candidate_schemes(world, [12, 20], random_per_budget=2)
    assert len(schemes_a) == len(schemes_b)
    for a, b in zip(schemes_a, schemes_b):
        assert a.name == b.name
        assert np.array_equal(a.indices, b.indices)
        assert a.condition_number_normalized == pytest.approx(
            b.condition_number_normalized
        )


def test_scheme_objectives_have_three_targets(world):
    scheme = uniform_scheme(world.pool, 16, world.constraints, name="objectives")
    objectives = evaluate_scheme_objectives(world, [scheme])
    assert objectives.shape[0] == 1
    row = objectives.iloc[0]
    assert row["f2_n_measurements"] == 16
    assert np.isfinite(row["f1_validation_rmse_um"])
    assert np.isfinite(row["f3_condition_number_normalized"])


def test_true_parameters_snapshot_roundtrip(world, tmp_path):
    path = save_true_parameters(
        tmp_path / "truth.json",
        world.truth,
        world.stage,
        world.mismatch,
        extra={"seeds": world.seeds},
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["parameters"]["a"] == pytest.approx(world.truth.a.tolist())
    assert payload["parameters"]["b"] == pytest.approx(world.truth.b.tolist())
    assert "truth_note" in payload
    assert payload["extra"]["seeds"] == world.seeds


def test_save_json_handles_numpy(tmp_path):
    path = save_json(
        tmp_path / "payload.json",
        {"array": np.array([1, 2]), "value": np.float64(1.5), "flag": np.bool_(True)},
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload == {"array": [1, 2], "value": 1.5, "flag": True}


def test_evaluation_row_contains_required_protocol_fields(world):
    scheme = uniform_scheme(world.pool, 12, world.constraints, name="row")
    row, _fit, _data, _result = fit_and_evaluate(
        world, scheme, seed=0, method="Huber", targets=world.test_targets,
        eval_seed=123456, observation_noise_um=0.5,
    )
    for key in (
        "seed",
        "method",
        "scheme_name",
        "n_measurements",
        "condition_number_normalized",
        "param_relative_error",
        "rmse_um",
        "p95_um",
        "max_um",
        "rmse_ref_um",
        "huber_iterations",
    ):
        assert key in row
    assert row["method"] == "Huber"
    assert row["n_measurements"] == 12
