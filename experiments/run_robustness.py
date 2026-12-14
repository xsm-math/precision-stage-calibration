"""实验二、三、四、六：鲁棒性、噪声、布局与模型失配实验。

* 实验二：异常测量值敏感性（0% / 5% / 10% / 20%）；
* 实验三：测量噪声敏感性（0.1 / 0.5 / 1.0 / 2.0 μm）；
* 实验四：标定点布局与数值稳定性（均匀 / 随机 / 局部聚集 / 近共线 / 优化后）；
* 实验六：模型失配（真实模型含轻微二阶非线性与未建模热漂移）。

所有实验使用 20 个独立随机种子，方法间为相同种子、相同标定数据的配对对照；
汇总给出均值、标准差与 95% 置信区间（见 results/tables/*_summary.csv）。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from experiments.common import (
    DEFAULT_METRIC_COLUMNS,
    FIGURES_DIR,
    RAW_DIR,
    TABLES_DIR,
    build_world,
    configure_plotting,
    dataframe_to_markdown,
    ensure_directories,
    ensure_metric_columns,
    fit_and_evaluate,
    get_global_pareto_scheme,
    load_config,
    save_config_snapshot,
    save_json,
    save_world_truth,
    setup_logging,
    summarize_experiment,
    uniform_scheme,
)
from src.calibration_design import (
    CalibrationScheme,
    CandidatePool,
    build_scheme,
    random_scheme,
)
from src.visualization import (
    plot_dual_axis_bars,
    plot_grouped_bars,
    plot_scheme_layouts,
    plot_sensitivity_curve,
    plot_singular_values,
)

METHODS = ("OLS", "SVD", "Huber")


# ---------------------------------------------------------------------------
# 公共：基础标定方案
# ---------------------------------------------------------------------------
def _baseline_scheme(world) -> CalibrationScheme:
    budget = int(world.config["calibration"]["default_budget"])
    scheme = uniform_scheme(
        world.pool, budget, world.constraints, name=f"baseline_uniform_n{budget}"
    )
    if not scheme.valid:
        raise RuntimeError(f"基础方案不合法: {scheme.violations}")
    return scheme


# ---------------------------------------------------------------------------
# 实验二：异常测量值敏感性
# ---------------------------------------------------------------------------
def run_outlier_experiment(world, logger) -> dict:
    logger.info("---------- 实验二：异常测量值敏感性 ----------")
    fractions = [float(v) for v in world.config["experiments"]["outlier_fractions"]]
    scheme = _baseline_scheme(world)
    logger.info("标定方案 %s (n=%d)", scheme.name, scheme.n_measurements)
    rows: list[dict] = []
    for fraction in fractions:
        for seed in world.seeds:
            eval_seed = 300_000 + seed
            for method in METHODS:
                row, _fit, _data, _res = fit_and_evaluate(
                    world,
                    scheme,
                    seed,
                    method,
                    world.test_targets,
                    eval_seed=eval_seed,
                    outlier_fraction=fraction,
                    extra_meta={
                        "experiment": "outlier_sensitivity",
                        "outlier_fraction_target": fraction,
                    },
                )
                rows.append(row)
        logger.info("异常比例 %.0f%% 完成", fraction * 100)
    raw = ensure_metric_columns(pd.DataFrame(rows))
    summary = summarize_experiment(
        raw, ["outlier_fraction_target", "method"], DEFAULT_METRIC_COLUMNS, "outlier_sensitivity"
    )

    series_rmse, errors_rmse, series_param, errors_param = {}, {}, {}, {}
    for method in METHODS:
        sub = summary[summary["method"] == method].sort_values("outlier_fraction_target")
        series_rmse[method] = sub["rmse_um_mean"].to_numpy()
        errors_rmse[method] = sub["rmse_um_std"].to_numpy()
        series_param[method] = sub["param_relative_error_mean"].to_numpy()
        errors_param[method] = sub["param_relative_error_std"].to_numpy()
    plot_sensitivity_curve(
        fractions,
        series_rmse,
        errors=errors_rmse,
        title="异常测量点比例对测试集补偿 RMSE 的影响（20 seeds，均值±标准差）",
        path=FIGURES_DIR / "fig12_outlier_sensitivity_rmse.png",
        xlabel="异常测量点比例",
        ylabel="测试集补偿 RMSE (μm)",
    )
    plot_sensitivity_curve(
        fractions,
        series_param,
        errors=errors_param,
        title="异常测量点比例对参数相对误差的影响",
        path=FIGURES_DIR / "fig13_outlier_sensitivity_param.png",
        xlabel="异常测量点比例",
        ylabel="参数相对误差 ||Δθ||/||θ||",
    )
    logger.info("实验二汇总:\n%s", summary[["outlier_fraction_target", "method", "rmse_um_mean", "param_relative_error_mean"]].to_string(index=False))
    return {"raw": raw, "summary": summary}


# ---------------------------------------------------------------------------
# 实验三：测量噪声敏感性
# ---------------------------------------------------------------------------
def run_noise_experiment(world, logger) -> dict:
    logger.info("---------- 实验三：测量噪声敏感性 ----------")
    noise_levels = [float(v) for v in world.config["experiments"]["noise_levels_um"]]
    # 噪声敏感性实验刻意关闭异常点，以隔离“高斯测量噪声”这一因素的影响；
    # 异常点的影响由实验二单独研究。这样可避免异常值偏差掩盖噪声趋势。
    outlier = 0.0
    scheme = _baseline_scheme(world)
    rows: list[dict] = []
    for noise in noise_levels:
        for seed in world.seeds:
            eval_seed = 400_000 + seed
            for method in METHODS:
                row, _fit, _data, _res = fit_and_evaluate(
                    world,
                    scheme,
                    seed,
                    method,
                    world.test_targets,
                    eval_seed=eval_seed,
                    noise_std_um=noise,
                    outlier_fraction=outlier,
                    extra_meta={"experiment": "noise_sensitivity", "noise_level_um": noise},
                )
                rows.append(row)
        logger.info("噪声 %.2f μm 完成", noise)
    raw = ensure_metric_columns(pd.DataFrame(rows))
    summary = summarize_experiment(
        raw, ["noise_level_um", "method"], DEFAULT_METRIC_COLUMNS, "noise_sensitivity"
    )

    series_rmse, errors_rmse, series_param, errors_param = {}, {}, {}, {}
    for method in METHODS:
        sub = summary[summary["method"] == method].sort_values("noise_level_um")
        series_rmse[method] = sub["rmse_um_mean"].to_numpy()
        errors_rmse[method] = sub["rmse_um_std"].to_numpy()
        series_param[method] = sub["param_relative_error_mean"].to_numpy()
        errors_param[method] = sub["param_relative_error_std"].to_numpy()
    plot_sensitivity_curve(
        noise_levels,
        series_rmse,
        errors=errors_rmse,
        title="测量噪声强度对测试集补偿 RMSE 的影响（无异常点，隔离噪声因素）",
        path=FIGURES_DIR / "fig14_noise_sensitivity_rmse.png",
        xlabel="每轴测量噪声标准差 (μm)",
        ylabel="测试集补偿 RMSE (μm)",
        log_x=True,
    )
    plot_sensitivity_curve(
        noise_levels,
        series_param,
        errors=errors_param,
        title="测量噪声强度对参数相对误差的影响",
        path=FIGURES_DIR / "fig15_noise_sensitivity_param.png",
        xlabel="每轴测量噪声标准差 (μm)",
        ylabel="参数相对误差",
        log_x=True,
    )
    logger.info("实验三汇总:\n%s", summary[["noise_level_um", "method", "rmse_um_mean", "param_relative_error_mean"]].to_string(index=False))
    return {"raw": raw, "summary": summary}


# ---------------------------------------------------------------------------
# 实验四：标定点布局与数值稳定性
# ---------------------------------------------------------------------------
def _clustered_scheme(world, budget: int, rng: np.random.Generator) -> CalibrationScheme:
    """局部聚集布局：所有标定点集中在左下角约 45%×45% 的区域。"""
    positions_x = world.pool.positions_x_mm
    positions_y = world.pool.positions_y_mm
    xmin, xmax = world.stage.calibration_x_range_mm
    ymin, ymax = world.stage.calibration_y_range_mm
    x_hi = xmin + 0.45 * (xmax - xmin)
    y_hi = ymin + 0.45 * (ymax - ymin)
    region_pos = np.where((positions_x <= x_hi) & (positions_y <= y_hi))[0]
    levels = world.pool.temperature_levels_c
    base, remainder = divmod(budget, levels.size)
    counts = np.full(levels.size, base, dtype=int)
    counts[:remainder] += 1
    indices: list[int] = []
    for temp_idx, dt in enumerate(levels):
        count = int(counts[temp_idx])
        if count > region_pos.size:
            raise RuntimeError("聚集区域内候选点不足")
        chosen_pos = rng.choice(region_pos, size=count, replace=False)
        indices.extend((temp_idx * world.pool.n_positions + chosen_pos).tolist())
    scheme = build_scheme(
        world.pool,
        indices,
        world.constraints,
        name=f"clustered_n{budget}",
        metadata={"generator": "clustered"},
    )
    return scheme


def _near_collinear_scheme(world, budget: int) -> CalibrationScheme:
    """近共线布局：全部标定点严格位于一条斜线上（故意构造秩亏）。"""
    n_positions = max(2, budget // 3)
    x_pos = np.linspace(*world.stage.calibration_x_range_mm, n_positions)
    x_min, x_max = world.stage.calibration_x_range_mm
    y_min, y_max = world.stage.calibration_y_range_mm
    y_pos = y_min + (y_max - y_min) * (x_pos - x_min) / (x_max - x_min)
    levels = world.stage.delta_t_levels_c
    n_total = n_positions * levels.size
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
        pool,
        np.arange(n_total),
        world.constraints,
        name=f"near_collinear_n{n_total}",
        metadata={"generator": "near_collinear"},
    )
    return scheme


def _optimized_scheme(world, budget: int) -> CalibrationScheme:
    """优化后布局：来自多目标候选集非支配筛选 + 加权折中（全局推荐方案）。"""
    scheme = get_global_pareto_scheme(world)
    scheme.name = f"optimized_n{scheme.n_measurements}"
    scheme.metadata.update({"generator": "optimized_pareto"})
    return scheme


def run_layout_experiment(world, logger) -> dict:
    logger.info("---------- 实验四：标定点布局与数值稳定性 ----------")
    budget = int(world.config["experiments"]["layout_budget"])
    scheme_rng = np.random.default_rng(int(world.config["experiments"]["scheme_rng_seed"]) + 5)
    layouts: dict[str, CalibrationScheme] = {
        "均匀网格": uniform_scheme(world.pool, budget, world.constraints, name=f"uniform_n{budget}"),
        "随机分布": random_scheme(world.pool, budget, world.constraints, scheme_rng, name=f"random_n{budget}"),
        "局部聚集": _clustered_scheme(world, budget, scheme_rng),
        "近共线": _near_collinear_scheme(world, budget),
        "优化后布局": _optimized_scheme(world, budget),
    }
    diagnostics_rows: list[dict] = []
    for layout, scheme in layouts.items():
        diagnostics_rows.append(
            {
                "layout": layout,
                "scheme_name": scheme.name,
                "n_measurements": scheme.n_measurements,
                "rank": scheme.rank,
                "full_column_rank": scheme.diagnostics.is_full_column_rank,
                "condition_number": scheme.condition_number,
                "condition_number_normalized": scheme.condition_number_normalized,
                "singular_values": " | ".join(f"{v:.6g}" for v in scheme.singular_values),
                "valid": scheme.valid,
                "violations": " | ".join(scheme.violations),
                "temperature_counts": str(sorted(scheme.temperature_counts().items())),
            }
        )
        logger.info(
            "布局 [%s]: n=%d, rank=%d, cond_norm=%.3f, valid=%s",
            layout,
            scheme.n_measurements,
            scheme.rank,
            scheme.condition_number_normalized,
            scheme.valid,
        )
    diagnostics_df = pd.DataFrame(diagnostics_rows)
    diagnostics_df.to_csv(
        TABLES_DIR / "layout_diagnostics.csv", index=False, encoding="utf-8-sig"
    )
    (TABLES_DIR / "layout_diagnostics.md").write_text(
        dataframe_to_markdown(
            diagnostics_df.drop(columns=["singular_values", "temperature_counts"])
        ),
        encoding="utf-8",
    )

    rows: list[dict] = []
    for layout, scheme in layouts.items():
        for seed in world.seeds:
            eval_seed = 500_000 + seed
            for method in METHODS:
                row, _fit, _data, _res = fit_and_evaluate(
                    world,
                    scheme,
                    seed,
                    method,
                    world.test_targets,
                    eval_seed=eval_seed,
                    extra_meta={
                        "experiment": "layout_stability",
                        "layout": layout,
                        "layout_rank": scheme.rank,
                        "layout_condition_normalized": scheme.condition_number_normalized,
                    },
                )
                rows.append(row)
        logger.info("布局 %s 完成", layout)
    raw = ensure_metric_columns(pd.DataFrame(rows))
    summary = summarize_experiment(raw, ["layout", "method"], DEFAULT_METRIC_COLUMNS, "layout_stability")

    # 图：奇异值谱
    plot_singular_values(
        {layout: scheme.singular_values for layout, scheme in layouts.items()},
        title=f"不同标定点布局的设计矩阵奇异值谱（n≈{budget}）",
        path=FIGURES_DIR / "fig16_layout_singular_values.png",
    )
    # 图：条件数与精度双轴（近共线条件数为 ∞，用 1e8 占位展示）
    ols_summary = summary[summary["method"] == "OLS"].set_index("layout")
    labels = list(layouts)
    cond_values = np.asarray(
        [layouts[name].condition_number_normalized for name in labels], float
    )
    finite_mask = np.isfinite(cond_values)
    cond_plot = cond_values.copy()
    cond_plot[~finite_mask] = 1e8
    plot_dual_axis_bars(
        labels,
        cond_plot,
        ols_summary.loc[labels, "rmse_um_mean"].to_numpy(),
        title="标定点布局的归一化条件数与测试集补偿 RMSE（红线，OLS）\n"
        "注：近共线方案条件数为 ∞，图中以 1e8 占位",
        path=FIGURES_DIR / "fig17_layout_condition_vs_rmse.png",
        bar_label="归一化条件数 (对数轴)",
        line_label="测试集 RMSE",
        ylabel_bar="归一化条件数",
        ylabel_line="测试集补偿 RMSE (μm)",
    )
    plot_scheme_layouts(
        list(layouts.values()),
        title="实验四中的五种标定点空间布局（颜色为温度水平）",
        path=FIGURES_DIR / "fig18_layout_schemes.png",
    )
    save_json(
        RAW_DIR / "layout_diagnostics.json",
        {
            name: scheme.to_dict() for name, scheme in layouts.items()
        },
    )
    logger.info("实验四汇总:\n%s", summary[["layout", "method", "rmse_um_mean", "param_relative_error_mean"]].to_string(index=False))
    return {"raw": raw, "summary": summary, "diagnostics": diagnostics_df, "layouts": layouts}


# ---------------------------------------------------------------------------
# 实验六：模型失配
# ---------------------------------------------------------------------------
def run_mismatch_experiment(config: dict, logger) -> dict:
    logger.info("---------- 实验六：线性模型失配 ----------")
    world_linear = build_world(config, mismatch_enabled=False)
    world_nonlinear = build_world(config, mismatch_enabled=True)
    scheme = _baseline_scheme(world_linear)
    scenarios = {
        "线性真值（模型正确）": world_linear,
        "二阶非线性真值（模型失配）": world_nonlinear,
    }
    rows: list[dict] = []
    for label, world in scenarios.items():
        save_world_truth(world, filename=f"true_parameters_mismatch_{'on' if world.mismatch_enabled else 'off'}.json")
        for seed in world.seeds:
            eval_seed = 600_000 + seed
            for method in METHODS:
                row, _fit, _data, _res = fit_and_evaluate(
                    world,
                    scheme,
                    seed,
                    method,
                    world.test_targets,
                    eval_seed=eval_seed,
                    extra_meta={"experiment": "model_mismatch", "scenario": label},
                )
                rows.append(row)
        logger.info("场景 %s 完成", label)
    raw = ensure_metric_columns(pd.DataFrame(rows))
    summary = summarize_experiment(raw, ["scenario", "method"], DEFAULT_METRIC_COLUMNS, "model_mismatch")

    # 退化率：同一方法在失配场景相对线性真值场景的 RMSE 上升比例
    degradation_rows: list[dict] = []
    for method in METHODS:
        lin = summary[(summary["scenario"] == "线性真值（模型正确）") & (summary["method"] == method)]
        nl = summary[(summary["scenario"] == "二阶非线性真值（模型失配）") & (summary["method"] == method)]
        lin_rmse = float(lin["rmse_um_mean"].iloc[0])
        nl_rmse = float(nl["rmse_um_mean"].iloc[0])
        degradation_rows.append(
            {
                "method": method,
                "linear_truth_rmse_um": lin_rmse,
                "nonlinear_truth_rmse_um": nl_rmse,
                "rmse_increase_ratio": (nl_rmse - lin_rmse) / lin_rmse,
                "nonlinear_truth_param_error": float(nl["param_relative_error_mean"].iloc[0]),
            }
        )
    degradation_df = pd.DataFrame(degradation_rows)
    degradation_df.to_csv(
        TABLES_DIR / "mismatch_degradation.csv", index=False, encoding="utf-8-sig"
    )
    (TABLES_DIR / "mismatch_degradation.md").write_text(
        dataframe_to_markdown(degradation_df), encoding="utf-8"
    )

    plot_grouped_bars(
        list(METHODS),
        {
            "线性真值（模型正确）": [
                float(
                    summary[
                        (summary["scenario"] == "线性真值（模型正确）")
                        & (summary["method"] == method)
                    ]["rmse_um_mean"].iloc[0]
                )
                for method in METHODS
            ],
            "二阶非线性真值（模型失配）": [
                float(
                    summary[
                        (summary["scenario"] == "二阶非线性真值（模型失配）")
                        & (summary["method"] == method)
                    ]["rmse_um_mean"].iloc[0]
                )
                for method in METHODS
            ],
        },
        title="模型失配前后测试集补偿 RMSE 对比（20 seeds）\n"
        "真实模型加入二阶非线性误差，辨识仍使用线性模型",
        path=FIGURES_DIR / "fig19_model_mismatch.png",
        ylabel="测试集补偿 RMSE (μm)",
    )
    logger.info("实验六汇总:\n%s", summary[["scenario", "method", "rmse_um_mean", "param_relative_error_mean"]].to_string(index=False))
    return {"raw": raw, "summary": summary, "degradation": degradation_df}


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def run(config: dict | None = None) -> dict:
    config = load_config() if config is None else config
    ensure_directories()
    configure_plotting()
    logger = setup_logging("run_robustness")
    save_config_snapshot(config)
    logger.info("========== 实验二/三/四/六：鲁棒性与模型失配 ==========")
    world = build_world(config, mismatch_enabled=False)
    save_world_truth(world)

    outlier = run_outlier_experiment(world, logger)
    noise = run_noise_experiment(world, logger)
    layout = run_layout_experiment(world, logger)
    mismatch = run_mismatch_experiment(config, logger)

    def _mean(summary_df: pd.DataFrame, **conditions) -> float:
        mask = np.ones(summary_df.shape[0], dtype=bool)
        for column, value in conditions.items():
            mask &= summary_df[column].values == value
        return float(summary_df.loc[mask, "rmse_um_mean"].iloc[0])

    key_metrics = {
        "outlier_0pct_OLS_rmse_um": _mean(
            outlier["summary"], outlier_fraction_target=0.0, method="OLS"
        ),
        "outlier_20pct_OLS_rmse_um": _mean(
            outlier["summary"], outlier_fraction_target=0.20, method="OLS"
        ),
        "outlier_20pct_Huber_rmse_um": _mean(
            outlier["summary"], outlier_fraction_target=0.20, method="Huber"
        ),
        "noise_0p1_OLS_rmse_um": _mean(noise["summary"], noise_level_um=0.1, method="OLS"),
        "noise_2p0_OLS_rmse_um": _mean(noise["summary"], noise_level_um=2.0, method="OLS"),
        "layout_uniform_OLS_rmse_um": _mean(layout["summary"], layout="均匀网格", method="OLS"),
        "layout_near_collinear_OLS_rmse_um": _mean(
            layout["summary"], layout="近共线", method="OLS"
        ),
        "layout_optimized_OLS_rmse_um": _mean(
            layout["summary"], layout="优化后布局", method="OLS"
        ),
        "mismatch_linear_truth_OLS_rmse_um": _mean(
            mismatch["summary"], scenario="线性真值（模型正确）", method="OLS"
        ),
        "mismatch_nonlinear_truth_OLS_rmse_um": _mean(
            mismatch["summary"], scenario="二阶非线性真值（模型失配）", method="OLS"
        ),
    }
    logger.info("鲁棒性/布局/失配实验关键指标: %s", key_metrics)
    return {
        "experiment": "robustness",
        "outlier": outlier,
        "noise": noise,
        "layout": layout,
        "mismatch": mismatch,
        "key_metrics": key_metrics,
    }


def main() -> None:
    result = run()
    print("\n实验二/三/四/六完成。关键指标：")
    for key, value in result["key_metrics"].items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
