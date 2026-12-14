"""实验一：基础误差补偿实验。

对照：
1. 不补偿；
2. OLS 参数辨识 + 仿射逆补偿；
3. 显式 SVD 参数辨识 + 仿射逆补偿；
4. Huber 鲁棒辨识 + 仿射逆补偿。

基础工况：高斯测量噪声 0.5 μm，异常测量点比例 5%，标定方案为 60 次测量的
均匀网格方案（20 个空间位置 × 3 个温度水平）。所有方法在相同随机种子下
使用同一批标定数据，属于配对对照。

同时生成模块一要求的“标定前位置误差矢量图 / 热力图”，以及模块三要求的
补偿前后误差场、误差分布与指标对比图。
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
    load_config,
    save_config_snapshot,
    save_json,
    save_world_truth,
    setup_logging,
    summarize_experiment,
    uncompensated_row,
)
from src.calibration_design import uniform_scheme
from src.metrics import improvement_rate, paired_t_test, parameter_error_table
from src.simulation import make_grid_positions
from src.visualization import (
    plot_error_distribution,
    plot_error_field,
    plot_error_field_before_after,
    plot_error_heatmap,
    plot_error_heatmap_before_after,
    plot_grouped_bars,
)

METHODS = ("None", "OLS", "SVD", "Huber")


def run(config: dict | None = None) -> dict:
    config = load_config() if config is None else config
    ensure_directories()
    configure_plotting()
    logger = setup_logging("run_baseline")
    save_config_snapshot(config)
    logger.info("========== 实验一：基础误差补偿实验 ==========")

    world = build_world(config)
    save_world_truth(world)
    logger.info("真实参数: %s", world.truth.to_dict())
    logger.info("候选池: %s", world.pool.summary())
    logger.info("验证集: %s", world.validation_targets.summary())
    logger.info("测试集: %s", world.test_targets.summary())

    budget = int(config["calibration"]["default_budget"])
    scheme = uniform_scheme(
        world.pool, budget, world.constraints, name=f"baseline_uniform_n{budget}"
    )
    if not scheme.valid:
        raise RuntimeError(f"基础标定方案不满足约束: {scheme.violations}")
    logger.info(
        "基础标定方案: %s, n=%d, rank=%d, cond=%.3f, cond_norm=%.3f",
        scheme.name,
        scheme.n_measurements,
        scheme.rank,
        scheme.condition_number,
        scheme.condition_number_normalized,
    )
    save_json(RAW_DIR / "baseline_scheme.json", scheme.to_dict())

    # ------------------------------------------------------------------
    # 模块一：标定前真实误差场（参考温度，无噪声）
    # ------------------------------------------------------------------
    nx_field, ny_field = 13, 10
    grid = make_grid_positions(
        world.stage.calibration_x_range_mm,
        world.stage.calibration_y_range_mm,
        nx_field,
        ny_field,
    )
    true_err = world.true_model.linear_error_um(grid[:, 0], grid[:, 1], 0.0)
    true_mag = np.hypot(true_err[:, 0], true_err[:, 1])
    plot_error_field(
        grid[:, 0],
        grid[:, 1],
        true_err[:, 0],
        true_err[:, 1],
        title="标定前位置误差矢量图（参考温度 ΔT=0，真实线性误差）",
        path=FIGURES_DIR / "fig01_error_field_before.png",
    )
    plot_error_heatmap(
        grid[:, 0],
        grid[:, 1],
        true_mag,
        title="标定前定位误差幅值热力图（参考温度 ΔT=0）",
        path=FIGURES_DIR / "fig02_error_heatmap_before.png",
    )
    logger.info(
        "标定前真实误差场: RMSE=%.3f μm, MAE=%.3f μm, MAX=%.3f μm",
        float(np.sqrt(np.mean(true_mag**2))),
        float(np.mean(true_mag)),
        float(np.max(true_mag)),
    )

    # ------------------------------------------------------------------
    # 配对蒙特卡洛实验
    # ------------------------------------------------------------------
    rows: list[dict] = []
    seed0_artifacts: dict = {}
    for seed in world.seeds:
        eval_seed = 100_000 + seed
        none_row, none_result = uncompensated_row(
            world,
            world.test_targets,
            seed=seed,
            eval_seed=eval_seed,
            extra_meta={"experiment": "baseline"},
        )
        rows.append(none_row)
        for method in ("OLS", "SVD", "Huber"):
            row, fit, data, comp_result = fit_and_evaluate(
                world,
                scheme,
                seed,
                method,
                world.test_targets,
                eval_seed=eval_seed,
                extra_meta={"experiment": "baseline"},
            )
            rows.append(row)
            if seed == 0:
                seed0_artifacts[method] = (fit, data, comp_result)
                if method == "OLS":
                    seed0_artifacts["none"] = none_result
                    seed0_artifacts["none_row"] = none_row
        logger.info(
            "seed=%02d | 未补偿 RMSE=%.3f μm | OLS=%.3f | SVD=%.3f | Huber=%.3f",
            seed,
            none_row["rmse_um"],
            [r["rmse_um"] for r in rows if r["seed"] == seed and r["method"] == "OLS"][-1],
            [r["rmse_um"] for r in rows if r["seed"] == seed and r["method"] == "SVD"][-1],
            [r["rmse_um"] for r in rows if r["seed"] == seed and r["method"] == "Huber"][-1],
        )

    raw = ensure_metric_columns(pd.DataFrame(rows))
    summary = summarize_experiment(raw, ["method"], DEFAULT_METRIC_COLUMNS, "baseline")
    logger.info("实验一汇总结果:\n%s", summary.to_string(index=False))

    # 改善率表（以“不补偿”的均值 RMSE 为基准，使用配对种子结果）
    baseline_mean_rmse = float(
        raw.loc[raw["method"] == "None", "rmse_um"].mean()
    )
    improvement_rows: list[dict] = []
    for method in ("None", "OLS", "SVD", "Huber"):
        sub = raw[raw["method"] == method]
        mean_rmse = float(sub["rmse_um"].mean())
        improvement_rows.append(
            {
                "method": method,
                "rmse_mean_um": mean_rmse,
                "rmse_std_um": float(sub["rmse_um"].std(ddof=1)),
                "p95_mean_um": float(sub["p95_um"].mean()),
                "max_mean_um": float(sub["max_um"].mean()),
                "rmse_improvement_vs_none": improvement_rate(baseline_mean_rmse, mean_rmse),
            }
        )
    improvement_df = pd.DataFrame(improvement_rows)
    improvement_df.to_csv(
        TABLES_DIR / "baseline_improvement.csv", index=False, encoding="utf-8-sig"
    )
    (TABLES_DIR / "baseline_improvement.md").write_text(
        dataframe_to_markdown(improvement_df), encoding="utf-8"
    )

    # 配对 t 检验：相同随机种子下比较各方法 RMSE / P95
    pivot_rmse = raw.pivot_table(index="seed", columns="method", values="rmse_um")
    pivot_p95 = raw.pivot_table(index="seed", columns="method", values="p95_um")
    paired_rows: list[dict] = []
    for metric, pivot in (("rmse_um", pivot_rmse), ("p95_um", pivot_p95)):
        for method_a, method_b in (
            ("OLS", "SVD"),
            ("OLS", "None"),
            ("Huber", "None"),
            ("Huber", "OLS"),
        ):
            stats_dict = paired_t_test(
                pivot[method_a].to_numpy(), pivot[method_b].to_numpy()
            )
            paired_rows.append(
                {
                    "metric": metric,
                    "comparison": f"{method_a} - {method_b}",
                    "mean_diff": stats_dict["mean_diff"],
                    "ci95_low": stats_dict["ci95_low"],
                    "ci95_high": stats_dict["ci95_high"],
                    "t_statistic": stats_dict["t_statistic"],
                    "p_value": stats_dict["p_value"],
                    "significant_at_0.05": bool(stats_dict["p_value"] < 0.05)
                    if np.isfinite(stats_dict["p_value"])
                    else False,
                }
            )
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(
        TABLES_DIR / "baseline_paired_tests.csv", index=False, encoding="utf-8-sig"
    )
    (TABLES_DIR / "baseline_paired_tests.md").write_text(
        dataframe_to_markdown(paired_df), encoding="utf-8"
    )

    # 参数估计误差表（种子 0，OLS）
    fit_ols_seed0 = seed0_artifacts["OLS"][0]
    param_df = pd.DataFrame(parameter_error_table(fit_ols_seed0.params, world.truth))
    param_df.to_csv(
        TABLES_DIR / "baseline_parameter_estimates.csv", index=False, encoding="utf-8-sig"
    )
    (TABLES_DIR / "baseline_parameter_estimates.md").write_text(
        dataframe_to_markdown(param_df), encoding="utf-8"
    )

    # 保存种子 0 的标定观测数据，便于人工复核
    calibration_seed0 = seed0_artifacts["OLS"][1]
    pd.DataFrame(
        {
            "x_cmd_mm": calibration_seed0.x_cmd_mm,
            "y_cmd_mm": calibration_seed0.y_cmd_mm,
            "delta_T_C": calibration_seed0.delta_t_c,
            "x_obs_mm": calibration_seed0.x_obs_mm,
            "y_obs_mm": calibration_seed0.y_obs_mm,
            "x_error_um": calibration_seed0.x_error_um,
            "y_error_um": calibration_seed0.y_error_um,
            "is_outlier": calibration_seed0.is_outlier,
        }
    ).to_csv(
        RAW_DIR / "baseline_seed0_measurements.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # ------------------------------------------------------------------
    # 模块三：补偿前后误差场 / 分布 / 指标对比图（种子 0）
    # ------------------------------------------------------------------
    none_result = seed0_artifacts["none"]
    ols_result = seed0_artifacts["OLS"][2].at_temperature(0.0)
    none_ref = none_result.at_temperature(0.0)
    # 测试点顺序为“温度块 × 行优先网格”，ΔT=0 时恰好是规则网格
    x_ref = ols_result.target_x_mm
    y_ref = ols_result.target_y_mm

    plot_error_field_before_after(
        x_ref,
        y_ref,
        none_ref.error_x_um,
        none_ref.error_y_um,
        ols_result.error_x_um,
        ols_result.error_y_um,
        title="测试集补偿前后定位误差矢量图（参考温度 ΔT=0，seed=0）",
        path=FIGURES_DIR / "fig03_error_field_before_after.png",
    )
    plot_error_heatmap_before_after(
        x_ref,
        y_ref,
        none_ref.radial_error_um,
        ols_result.radial_error_um,
        title="补偿前后定位误差幅值热力图对比（测试集，参考温度，seed=0）",
        path=FIGURES_DIR / "fig04_error_heatmap_before_after.png",
    )
    plot_error_distribution(
        {
            "不补偿": none_result.radial_error_um,
            "OLS 补偿": seed0_artifacts["OLS"][2].radial_error_um,
            "SVD 补偿": seed0_artifacts["SVD"][2].radial_error_um,
            "Huber 补偿": seed0_artifacts["Huber"][2].radial_error_um,
        },
        title="补偿前后径向定位误差分布（测试集，全部温度，seed=0）",
        path=FIGURES_DIR / "fig05_error_distribution.png",
    )

    metric_titles = {
        "rmse_um": "RMSE",
        "p95_um": "P95",
        "max_um": "最大误差",
    }
    metric_names = ["rmse_um", "p95_um", "max_um"]
    labels = summary["method"].tolist()
    plot_grouped_bars(
        labels,
        {
            metric_titles[m]: summary[f"{m}_mean"].to_numpy()
            for m in metric_names
        },
        errors={
            metric_titles[m]: summary[f"{m}_std"].to_numpy()
            for m in metric_names
        },
        title="不同辨识与补偿方法的定位误差指标对比（20 个随机种子，均值±标准差）",
        path=FIGURES_DIR / "fig06_metrics_comparison.png",
        ylabel="定位误差 (μm)",
    )

    logger.info("实验一完成，图表已保存到 %s", FIGURES_DIR)
    return {
        "experiment": "baseline",
        "raw": raw,
        "summary": summary,
        "improvement": improvement_df,
        "parameter_estimates": param_df,
        "paired_tests": paired_df,
        "scheme": scheme,
        "key_metrics": {
            "protocol": "20 seeds, noise=0.5um, outlier=5%, 60 measurements",
            "none_rmse_um": float(raw.loc[raw.method == "None", "rmse_um"].mean()),
            "ols_rmse_um": float(raw.loc[raw.method == "OLS", "rmse_um"].mean()),
            "svd_rmse_um": float(raw.loc[raw.method == "SVD", "rmse_um"].mean()),
            "huber_rmse_um": float(raw.loc[raw.method == "Huber", "rmse_um"].mean()),
            "ols_improvement": float(
                improvement_df.loc[improvement_df.method == "OLS", "rmse_improvement_vs_none"].iloc[0]
            ),
            "huber_improvement": float(
                improvement_df.loc[improvement_df.method == "Huber", "rmse_improvement_vs_none"].iloc[0]
            ),
            "ols_vs_svd_max_abs_diff": float(
                np.max(
                    np.abs(
                        raw.loc[raw.method == "OLS", "rmse_um"].to_numpy()
                        - raw.loc[raw.method == "SVD", "rmse_um"].to_numpy()
                    )
                )
            ),
            "huber_vs_ols_p_value": float(
                paired_df.loc[
                    (paired_df.metric == "rmse_um")
                    & (paired_df.comparison == "Huber - OLS"),
                    "p_value",
                ].iloc[0]
            ),
        },
    }


def main() -> None:
    result = run()
    print("\n实验一完成。关键指标：")
    for key, value in result["key_metrics"].items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
