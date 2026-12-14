"""误差模型与单位转换测试。"""

from __future__ import annotations

import numpy as np
import pytest

from src.error_model import (
    MM_TO_UM,
    UM_TO_MM,
    ErrorParameters,
    LinearErrorModel,
    ModelMismatch,
    StageConfig,
    mm_to_um,
    um_to_mm,
)


def test_unit_conversion_constants_and_functions():
    assert MM_TO_UM == 1000.0
    assert UM_TO_MM == pytest.approx(0.001)
    assert mm_to_um([1.0, -2.5]).tolist() == [1000.0, -2500.0]
    assert um_to_mm([1000.0, -2500.0]).tolist() == [1.0, -2.5]
    # 往返转换保持数值
    values = np.array([0.0, 12.345, -67.89])
    assert np.allclose(um_to_mm(mm_to_um(values)), values)


def test_zero_error_model_maps_identity():
    stage = StageConfig()
    model = LinearErrorModel(ErrorParameters.zeros(), stage)
    x = np.array([0.0, 50.0, 180.0])
    y = np.array([0.0, 40.0, 120.0])
    dt = np.array([0.0, 2.5, 5.0])
    actual = model.command_to_actual_position(x, y, dt)
    assert np.allclose(actual, np.column_stack([x, y]), atol=1e-15)
    assert np.allclose(model.true_error_um(x, y, dt), 0.0)


def test_measurement_unit_conversion_micro_meter_to_mm():
    """10 μm 的零点误差应表现为 0.01 mm 的位置偏差。"""
    stage = StageConfig()
    params = ErrorParameters.from_lists([10.0, 0, 0, 0], [0, 0, 0, 0])
    model = LinearErrorModel(params, stage)
    actual = model.command_to_actual_position(50.0, 40.0, 0.0)
    assert actual[0, 0] == pytest.approx(50.01)
    assert actual[0, 1] == pytest.approx(40.0)


def test_design_matrix_columns_and_shape():
    stage = StageConfig()
    model = LinearErrorModel(ErrorParameters.zeros(), stage)
    x = [10.0, 20.0, 30.0]
    y = [5.0, 15.0, 25.0]
    dt = [0.0, 2.5, 5.0]
    X = model.design_matrix(x, y, dt)
    expected = np.array(
        [[1.0, 10.0, 5.0, 0.0], [1.0, 20.0, 15.0, 2.5], [1.0, 30.0, 25.0, 5.0]]
    )
    assert X.shape == (3, 4)
    assert np.allclose(X, expected)


def test_affine_map_matches_error_model():
    stage = StageConfig()
    params = ErrorParameters.from_lists([1.5, 0.04, 0.012, 0.35], [-1.0, 0.008, -0.05, 0.25])
    model = LinearErrorModel(params, stage)
    x = np.array([0.0, 50.0, 120.0, 180.0])
    y = np.array([0.0, 30.0, 90.0, 140.0])
    dt = np.array([0.0, 2.5, 5.0, 2.5])
    A, c = model.affine_map(dt)
    predicted = (A @ np.column_stack([x, y]).T).T + c
    actual = model.command_to_actual_position(x, y, dt, include_mismatch=False)
    assert np.allclose(predicted, actual, atol=1e-12)


def test_temperature_term_scales_linearly():
    stage = StageConfig()
    params = ErrorParameters.from_lists([0, 0, 0, 0.4], [0, 0, 0, -0.2])
    model = LinearErrorModel(params, stage)
    e0 = model.linear_error_um(50.0, 40.0, 0.0)
    e5 = model.linear_error_um(50.0, 40.0, 5.0)
    assert e5[0, 0] - e0[0, 0] == pytest.approx(2.0)
    assert e5[0, 1] - e0[0, 1] == pytest.approx(-1.0)


def test_mismatch_adds_quadratic_terms():
    stage = StageConfig()
    mismatch = ModelMismatch(
        enabled=True,
        x2_um_per_mm2=0.0001,
        y2_um_per_mm2=-0.0002,
        xy_um_per_mm2=0.00005,
        temp2_um_per_c2=0.02,
    )
    model = LinearErrorModel(ErrorParameters.zeros(), stage, mismatch)
    err = model.true_error_um(100.0, 50.0, 5.0)
    assert err[0, 0] == pytest.approx(0.0001 * 100**2 + 0.00005 * 100 * 50)
    assert err[0, 1] == pytest.approx(-0.0002 * 50**2 + 0.02 * 25)


def test_parameter_flat_vector_and_matrix_roundtrip():
    params = ErrorParameters.from_lists([1, 2, 3, 4], [5, 6, 7, 8])
    assert params.to_flat().tolist() == [1, 2, 3, 4, 5, 6, 7, 8]
    assert np.allclose(params.as_matrix(), [[1, 2, 3, 4], [5, 6, 7, 8]])
    rebuilt = ErrorParameters.from_flat(params.to_flat())
    assert np.allclose(rebuilt.a, params.a)
    assert np.allclose(rebuilt.b, params.b)


def test_invalid_parameter_shape_raises():
    with pytest.raises(ValueError):
        ErrorParameters(a=np.zeros(3), b=np.zeros(4))
    with pytest.raises(ValueError):
        ErrorParameters.from_flat(np.zeros(7))


def test_stage_config_delta_temperature_levels():
    stage = StageConfig(
        temperature_reference_c=20.0,
        temperature_levels_c=(20.0, 22.5, 25.0),
    )
    assert np.allclose(stage.delta_t_levels_c, [0.0, 2.5, 5.0])
    assert stage.temperature_span_c == pytest.approx(5.0)
    assert stage.allowed_x_range_mm == (5.0, 195.0)
