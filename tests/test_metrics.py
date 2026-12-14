"""评价指标、参数误差与统计汇总测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.error_model import ErrorParameters
from src.metrics import (
    error_metrics,
    improvement_rate,
    paired_differences,
    paired_t_test,
    parameter_error_metrics,
    parameter_error_table,
    radial_error_um,
    safe_improvement_rate,
    summarize_dataframe,
    summarize_samples,
)


def test_error_metrics_known_values():
    ex = np.array([3.0, 0.0])
    ey = np.array([4.0, 0.0])
    metrics = error_metrics(ex, ey)
    assert metrics["n"] == 2
    assert metrics["rmse_um"] == pytest.approx(np.sqrt((25.0 + 0.0) / 2.0))
    assert metrics["mae_um"] == pytest.approx(2.5)
    assert metrics["max_um"] == pytest.approx(5.0)
    assert metrics["p95_um"] == pytest.approx(np.percentile([5.0, 0.0], 95))
    assert metrics["rmse_x_um"] == pytest.approx(np.sqrt(4.5))
    assert metrics["rmse_y_um"] == pytest.approx(np.sqrt(8.0))
    assert metrics["mean_bias_x_um"] == pytest.approx(1.5)


def test_radial_error_um():
    assert radial_error_um([3.0], [4.0]).tolist() == [5.0]
    with pytest.raises(ValueError):
        radial_error_um([1.0, 2.0], [1.0])


def test_improvement_rate():
    assert improvement_rate(10.0, 2.0) == pytest.approx(0.8)
    assert improvement_rate(10.0, 10.0) == pytest.approx(0.0)
    assert np.isnan(safe_improvement_rate(0.0, 1.0))
    with pytest.raises(ValueError):
        improvement_rate(0.0, 1.0)


def test_parameter_error_metrics():
    truth = ErrorParameters.from_lists([1, 2, 3, 4], [5, 6, 7, 8])
    estimated = ErrorParameters.from_lists([2, 2, 3, 4], [5, 6, 7, 8])
    metrics = parameter_error_metrics(estimated, truth)
    assert metrics["param_relative_error"] == pytest.approx(
        1.0 / np.linalg.norm(truth.to_flat())
    )
    assert metrics["param_max_abs_error"] == pytest.approx(1.0)
    table = parameter_error_table(estimated, truth)
    assert len(table) == 8
    assert table[0]["参数"] == "a0"
    assert table[0]["绝对误差"] == pytest.approx(1.0)


def test_summarize_samples_mean_std_ci():
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    stats = summarize_samples(values)
    assert stats["n"] == 5
    assert stats["mean"] == pytest.approx(3.0)
    assert stats["std"] == pytest.approx(np.std(values, ddof=1))
    half = 2.7764451051977987 * np.std(values, ddof=1) / np.sqrt(5)
    assert stats["ci95_low"] == pytest.approx(3.0 - half)
    assert stats["ci95_high"] == pytest.approx(3.0 + half)


def test_summarize_samples_ignores_nan():
    stats = summarize_samples([1.0, 2.0, np.nan, 3.0])
    assert stats["n"] == 3
    assert stats["mean"] == pytest.approx(2.0)


def test_summarize_dataframe_groups():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "method": ["A"] * 10 + ["B"] * 10,
            "seed": list(range(10)) * 2,
            "rmse_um": np.concatenate([rng.normal(1, 0.1, 10), rng.normal(2, 0.2, 10)]),
        }
    )
    summary = summarize_dataframe(df, ["method"], ["rmse_um"])
    assert set(summary["method"]) == {"A", "B"}
    assert summary.loc[summary.method == "A", "n_seeds"].iloc[0] == 10
    assert summary.loc[summary.method == "A", "rmse_um_mean"].iloc[0] == pytest.approx(
        df.loc[df.method == "A", "rmse_um"].mean()
    )
    assert "rmse_um_ci95_low" in summary.columns


def test_paired_differences():
    df = pd.DataFrame(
        {
            "seed": [0, 1, 2, 0, 1, 2],
            "method": ["A", "A", "A", "B", "B", "B"],
            "rmse_um": [1.0, 2.0, 3.0, 1.5, 1.5, 4.0],
        }
    )
    diff = paired_differences(df, "rmse_um", "method", "A", "B")
    assert np.allclose(diff, [0.5, -0.5, 1.0])


def test_paired_t_test():
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    b = np.array([1.1, 2.2, 3.3, 4.4, 5.5])
    result = paired_t_test(a, b)
    assert result["mean_diff"] == pytest.approx(-0.3)
    assert result["n_pairs"] == 5
    assert result["p_value"] < 0.05
    assert result["ci95_low"] < result["mean_diff"] < result["ci95_high"]
    # 完全相同的样本：差值为 0，p 值为 1
    same = paired_t_test(a, a)
    assert same["mean_diff"] == 0.0
    assert same["p_value"] == 1.0
    with pytest.raises(ValueError):
        paired_t_test([1.0, 2.0], [1.0])
