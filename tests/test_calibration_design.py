"""标定点方案、约束校验与生成算法测试。"""

from __future__ import annotations

import numpy as np
import pytest

from src.calibration_design import (
    CalibrationScheme,
    CandidatePool,
    DesignConstraints,
    build_scheme,
    greedy_condition_scheme,
    make_candidate_pool,
    random_scheme,
    uniform_scheme,
)
from src.error_model import StageConfig
from src.least_squares import design_diagnostics
from src.simulation import make_grid_positions


def _single_temperature_pool(stage: StageConfig) -> CandidatePool:
    positions = make_grid_positions(
        stage.calibration_x_range_mm, stage.calibration_y_range_mm, 4, 3
    )
    n = positions.shape[0]
    return CandidatePool(
        x_mm=positions[:, 0],
        y_mm=positions[:, 1],
        delta_t_c=np.zeros(n),
        stage=stage,
        positions_x_mm=positions[:, 0],
        positions_y_mm=positions[:, 1],
        temperature_levels_c=np.zeros(1),
    )


def test_candidate_pool_shape_and_bounds(world):
    pool = world.pool
    assert pool.n_candidates == pool.n_positions * 3
    positions = np.column_stack([pool.positions_x_mm, pool.positions_y_mm])
    assert np.all(positions[:, 0] >= world.stage.calibration_x_range_mm[0] - 1e-9)
    assert np.all(positions[:, 0] <= world.stage.calibration_x_range_mm[1] + 1e-9)
    assert np.all(positions[:, 1] >= world.stage.calibration_y_range_mm[0] - 1e-9)
    assert np.all(positions[:, 1] <= world.stage.calibration_y_range_mm[1] + 1e-9)
    assert len(pool.summary()["temperature_levels_c"]) == 3


def test_budget_lower_and_upper_violations(world):
    constraints = DesignConstraints(min_measurements=12, max_measurements=80)
    idx_small = np.arange(8)
    scheme = build_scheme(world.pool, idx_small, constraints, name="too_small")
    assert not scheme.valid
    assert any("低于下限" in v for v in scheme.violations)

    idx_large = np.arange(100)
    scheme_large = build_scheme(world.pool, idx_large, constraints, name="too_large")
    assert not scheme_large.valid
    assert any("超过预算" in v for v in scheme_large.violations)


def test_single_temperature_is_rejected(world):
    stage = StageConfig(
        temperature_levels_c=(20.0,),
        temperature_reference_c=20.0,
    )
    pool = _single_temperature_pool(stage)
    constraints = DesignConstraints(min_measurements=12, max_measurements=80)
    scheme = build_scheme(
        pool, np.arange(min(12, pool.n_candidates)), constraints, name="single_temp"
    )
    assert not scheme.valid
    assert any("温度" in v for v in scheme.violations)


def test_insufficient_temperature_span_is_rejected(world):
    stage = StageConfig(
        temperature_levels_c=(20.0, 20.5),
        temperature_reference_c=20.0,
    )
    positions = make_grid_positions(
        stage.calibration_x_range_mm, stage.calibration_y_range_mm, 3, 3
    )
    n = positions.shape[0]
    pool = CandidatePool(
        x_mm=np.concatenate([positions[:, 0], positions[:, 0]]),
        y_mm=np.concatenate([positions[:, 1], positions[:, 1]]),
        delta_t_c=np.concatenate([np.zeros(n), np.full(n, 0.5)]),
        stage=stage,
        positions_x_mm=positions[:, 0],
        positions_y_mm=positions[:, 1],
        temperature_levels_c=np.array([0.0, 0.5]),
    )
    constraints = DesignConstraints(min_measurements=12, max_measurements=80)
    scheme = build_scheme(pool, np.arange(pool.n_candidates), constraints, name="small_span")
    assert not scheme.valid
    assert any("温度跨度" in v for v in scheme.violations)


def test_random_scheme_valid_and_balanced(world):
    rng = np.random.default_rng(2024)
    scheme = random_scheme(world.pool, 20, world.constraints, rng)
    assert scheme.valid
    assert scheme.n_measurements == 20
    assert scheme.rank == 4
    counts = scheme.temperature_counts()
    assert len(counts) == 3
    assert all(c >= 2 for c in counts.values())


def test_uniform_scheme_valid_and_spatially_spread(world):
    scheme = uniform_scheme(world.pool, 20, world.constraints)
    assert scheme.valid
    positions = scheme.positions()
    assert positions[:, 0].min() == pytest.approx(world.stage.calibration_x_range_mm[0])
    assert positions[:, 0].max() == pytest.approx(world.stage.calibration_x_range_mm[1])
    assert positions[:, 1].min() == pytest.approx(world.stage.calibration_y_range_mm[0])
    assert positions[:, 1].max() == pytest.approx(world.stage.calibration_y_range_mm[1])


def test_greedy_scheme_valid_and_well_conditioned(world):
    scheme = greedy_condition_scheme(world.pool, 20, world.constraints)
    assert scheme.valid
    assert scheme.n_measurements == 20
    assert scheme.rank == 4
    assert np.isfinite(scheme.condition_number_normalized)
    assert scheme.condition_number_normalized < 50


def test_near_collinear_layout_is_rank_deficient(world):
    n_positions = 10
    x_pos = np.linspace(*world.stage.calibration_x_range_mm, n_positions)
    y_pos = world.stage.calibration_y_range_mm[0] + (
        world.stage.calibration_y_range_mm[1] - world.stage.calibration_y_range_mm[0]
    ) * (x_pos - world.stage.calibration_x_range_mm[0]) / (
        world.stage.calibration_x_range_mm[1] - world.stage.calibration_x_range_mm[0]
    )
    levels = world.stage.delta_t_levels_c
    x_all = np.tile(x_pos, levels.size)
    y_all = np.tile(y_pos, levels.size)
    dt_all = np.repeat(levels, n_positions)
    pool = CandidatePool(
        x_mm=x_all,
        y_mm=y_all,
        delta_t_c=dt_all,
        stage=world.stage,
        positions_x_mm=x_pos,
        positions_y_mm=y_pos,
        temperature_levels_c=np.asarray(levels, float),
    )
    scheme = build_scheme(
        pool, np.arange(pool.n_candidates), world.constraints, name="collinear"
    )
    assert scheme.rank == 3
    assert not scheme.valid
    assert any("秩" in v for v in scheme.violations)
    assert scheme.condition_number == pytest.approx(float("inf"))


def test_scheme_record_roundtrip(world):
    scheme = uniform_scheme(world.pool, 24, world.constraints, name="roundtrip")
    record = scheme.to_dict()
    rebuilt = build_scheme(
        world.pool,
        record["indices"],
        world.constraints,
        name=record["name"],
    )
    assert rebuilt.n_measurements == scheme.n_measurements
    assert np.allclose(rebuilt.design_matrix, scheme.design_matrix)
    assert rebuilt.condition_number_normalized == pytest.approx(
        scheme.condition_number_normalized
    )


def test_scheme_payload_has_required_diagnostics(world):
    scheme = uniform_scheme(world.pool, 30, world.constraints, name="payload")
    row = scheme.to_row()
    for key in (
        "scheme_name",
        "n_measurements",
        "rank",
        "condition_number",
        "condition_number_normalized",
        "valid",
    ):
        assert key in row
    assert row["full_column_rank"] is True
    diag = design_diagnostics(scheme.design_matrix)
    assert diag.rank == 4
