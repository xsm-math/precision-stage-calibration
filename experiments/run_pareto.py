"""实验五：多目标标定点优化效果验证（重点模块）。

流程
----
1. 对每个测量预算 n ∈ {12,16,20,24,30,40,50,60,80} 生成候选方案：
   均匀网格方案、条件数贪心方案、若干随机方案；
2. 在**方案验证集**上计算 f1（补偿 RMSE），f2 = n，f3 = 归一化条件数；
3. 对有限候选集做 Pareto 非支配排序，得到候选集内的近似前沿（非全局最优）；
4. 多个权重方案做加权折中，推荐均衡方案；
5. 用**独立测试集**（20 个未参与任何选择的随机种子）评价推荐方案，
   并与同预算随机/均匀/贪心方案比较；
6. 进行“同预算比精度、同精度比成本”的分析。

注意：测试集只用于最终评价，不参与方案生成、目标计算或权重选择。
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
    evaluate_scheme_objectives,
    fit_and_evaluate,
    generate_candidate_schemes,
    load_config,
    save_budget_schemes,
    save_config_snapshot,
    save_json,
    save_world_truth,
    select_budget_compromise,
    select_pareto_compromise,
    setup_logging,
    summarize_experiment,
    uncompensated_row,
)
from src.calibration_design import CalibrationScheme
from src.metrics import paired_t_test
from src.pareto import choose_weighted_compromise, non_dominated_mask
from src.visualization import (
    plot_pareto_front,
    plot_scheme_layouts,
    plot_sensitivity_curve,
    plot_singular_values,
)


WEIGHT_SETS: dict[str, list[float]] = {
    "精度优先 (0.8/0.1/0.1)": [0.8, 0.1, 0.1],
    "均衡 (0.6/0.2/0.2)": [0.6, 0.2, 0.2],
    "成本优先 (0.4/0.4/0.2)": [0.4, 0.4, 0.2],
    "稳定性优先 (0.4/0.2/0.4)": [0.4, 0.2, 0.4],
}


def _find_generator(schemes: list[CalibrationScheme], budget: int, generator: str) -> CalibrationScheme:
    matches = [
        s for s in schemes
        if s.n_measurements == budget and s.metadata.get("generator") == generator
    ]
    if not matches:
        raise LookupError(f"预算 {budget} 下没有 {generator} 方案")
    return matches[0]


def run(config: dict | None = None) -> dict:
    config = load_config() if config is None else config
    ensure_directories()
    configure_plotting()
    logger = setup_logging("run_pareto")
    save_config_snapshot(config)
    logger.info("========== 实验五：多目标标定点优化 ==========")

    world = build_world(config)
    save_world_truth(world)
    budgets = [int(b) for b in config["experiments"]["budgets"]]
    logger.info("候选预算: %s", budgets)
    schemes = generate_candidate_schemes(world, budgets)
    logger.info("生成满足约束的候选方案数: %d", len(schemes))
    if len(schemes) < 10:
        raise RuntimeError("候选方案过少，无法进行有意义的 Pareto 分析")

    # ------------------------------------------------------------------
    # 三目标评价（标定数据噪声来自验证种子，不使用测试集）
    # ------------------------------------------------------------------
    objectives_df = evaluate_scheme_objectives(world, schemes)
    pareto_result = select_pareto_compromise(world, schemes, objectives_df)
    objectives_df = pareto_result["objectives"].copy()
    chosen_scheme: CalibrationScheme = pareto_result["chosen_scheme"]
    chosen_index = pareto_result["chosen_index"]
    front_mask = pareto_result["front_mask"]
    logger.info(
        "候选集非支配解: %d / %d；加权折中方案: %s (n=%d, f1=%.4f μm, cond_norm=%.3f)",
        int(front_mask.sum()),
        len(schemes),
        chosen_scheme.name,
        chosen_scheme.n_measurements,
        float(objectives_df.iloc[chosen_index]["f1_validation_rmse_um"]),
        chosen_scheme.condition_number_normalized,
    )

    objectives_df = objectives_df.copy()
    objectives_df["selected_compromise"] = False
    objectives_df.loc[chosen_index, "selected_compromise"] = True

    # 权重敏感性
    matrix = objectives_df[
        ["f1_validation_rmse_um", "f2_n_measurements", "f3_condition_number_normalized"]
    ].to_numpy(float)
    front_local = np.flatnonzero(front_mask)
    sensitivity_rows: list[dict] = []
    for label, weights in WEIGHT_SETS.items():
        decision = choose_weighted_compromise(
            matrix[front_local], weights, candidate_indices=front_local
        )
        row_global = int(front_local[decision.chosen_index])
        sensitivity_rows.append(
            {
                "权重方案": label,
                "权重": "/".join(str(w) for w in weights),
                "推荐方案": schemes[row_global].name,
                "n_measurements": schemes[row_global].n_measurements,
                "f1_validation_rmse_um": float(objectives_df.iloc[row_global]["f1_validation_rmse_um"]),
                "f3_condition_number_normalized": float(
                    objectives_df.iloc[row_global]["f3_condition_number_normalized"]
                ),
                "加权得分": float(decision.scores[decision.chosen_index]),
            }
        )
    sensitivity_df = pd.DataFrame(sensitivity_rows)
    sensitivity_df.to_csv(
        TABLES_DIR / "pareto_weight_sensitivity.csv", index=False, encoding="utf-8-sig"
    )
    (TABLES_DIR / "pareto_weight_sensitivity.md").write_text(
        dataframe_to_markdown(sensitivity_df), encoding="utf-8"
    )

    # 保存候选目标表
    index_map = {scheme.name: i for i, scheme in enumerate(schemes)}
    objectives_df["indices"] = [index_map[s.name] for s in schemes]
    objectives_df["scheme_indices"] = [
        ",".join(str(int(v)) for v in s.indices) for s in schemes
    ]
    objectives_df.to_csv(
        RAW_DIR / "pareto_candidates.csv", index=False, encoding="utf-8-sig"
    )
    front_df = objectives_df[front_mask].sort_values(
        ["f2_n_measurements", "f1_validation_rmse_um"]
    )
    front_df.to_csv(
        TABLES_DIR / "pareto_front.csv", index=False, encoding="utf-8-sig"
    )
    (TABLES_DIR / "pareto_front.md").write_text(
        dataframe_to_markdown(
            front_df[
                [
                    "scheme",
                    "generator",
                    "n_measurements",
                    "f1_validation_rmse_um",
                    "f3_condition_number_normalized",
                    "pareto_rank",
                ]
            ]
        ),
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # 固定预算折中方案（供实验四优化布局复用）
    # ------------------------------------------------------------------
    budget_chosen: dict[int, CalibrationScheme] = {}
    budget_info: dict[int, dict] = {}
    budget_rows: list[dict] = []
    for budget in budgets:
        try:
            chosen_b, info_b = select_budget_compromise(world, schemes, budget)
        except ValueError:
            continue
        budget_chosen[budget] = chosen_b
        budget_info[budget] = info_b
        f1_b = float(
            objectives_df.loc[objectives_df["scheme"] == chosen_b.name, "f1_validation_rmse_um"].iloc[0]
        )
        budget_rows.append(
            {
                "budget": budget,
                "chosen_scheme": chosen_b.name,
                "f1_validation_rmse_um": f1_b,
                "f3_condition_number_normalized": chosen_b.condition_number_normalized,
                "n_front": info_b["n_front"],
                "n_candidates": info_b["n_candidates"],
            }
        )
    save_budget_schemes(budget_chosen, budget_info)
    budget_df = pd.DataFrame(budget_rows)
    budget_df.to_csv(
        TABLES_DIR / "pareto_budget_compromises.csv", index=False, encoding="utf-8-sig"
    )
    (TABLES_DIR / "pareto_budget_compromises.md").write_text(
        dataframe_to_markdown(budget_df), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # 独立测试集评价（20 个种子，只用于最终评价）
    # ------------------------------------------------------------------
    chosen_budget = chosen_scheme.n_measurements
    same_budget = objectives_df[objectives_df["n_measurements"] == chosen_budget]
    random_same = same_budget[same_budget["generator"] == "random"].sort_values(
        "f1_validation_rmse_um"
    )
    if random_same.empty:
        raise RuntimeError("同预算下没有随机方案可供比较")
    best_random = schemes[index_map[random_same.iloc[0]["scheme"]]]
    uniform_same = _find_generator(schemes, chosen_budget, "uniform")
    greedy_same = _find_generator(schemes, chosen_budget, "greedy_condition")
    evaluation_schemes: dict[str, CalibrationScheme] = {
        "Pareto 折中方案": chosen_scheme,
        "同预算最佳随机方案": best_random,
        "同预算均匀方案": uniform_same,
        "同预算贪心条件数方案": greedy_same,
    }

    rows: list[dict] = []
    for seed in world.seeds:
        eval_seed = 200_000 + seed
        none_row, _ = uncompensated_row(
            world,
            world.test_targets,
            seed=seed,
            eval_seed=eval_seed,
            extra_meta={"experiment": "pareto_test", "role": "不补偿", "method": "None"},
        )
        rows.append(none_row)
        for role, scheme in evaluation_schemes.items():
            row, _fit, _data, _res = fit_and_evaluate(
                world,
                scheme,
                seed,
                "OLS",
                world.test_targets,
                eval_seed=eval_seed,
                extra_meta={
                    "experiment": "pareto_test",
                    "role": role,
                    "generator": scheme.metadata.get("generator", "unknown"),
                },
            )
            rows.append(row)
        logger.info(
            "测试 seed=%02d | 不补偿 %.3f | 折中 %.3f | 随机 %.3f | 均匀 %.3f | 贪心 %.3f",
            seed,
            none_row["rmse_um"],
            [r for r in rows if r["seed"] == seed and r["role"] == "Pareto 折中方案"][-1]["rmse_um"],
            [r for r in rows if r["seed"] == seed and r["role"] == "同预算最佳随机方案"][-1]["rmse_um"],
            [r for r in rows if r["seed"] == seed and r["role"] == "同预算均匀方案"][-1]["rmse_um"],
            [r for r in rows if r["seed"] == seed and r["role"] == "同预算贪心条件数方案"][-1]["rmse_um"],
        )

    raw = ensure_metric_columns(pd.DataFrame(rows))
    summary = summarize_experiment(raw, ["role", "method"], DEFAULT_METRIC_COLUMNS, "pareto_test")
    logger.info("独立测试集评价汇总:\n%s", summary.to_string(index=False))

    # 配对差值：折中 vs 同预算其他方案
    def _paired_stats(metric: str, other_role: str) -> dict[str, float]:
        pivot = raw.pivot_table(index="seed", columns="role", values=metric)
        return paired_t_test(
            pivot["Pareto 折中方案"].to_numpy(), pivot[other_role].to_numpy()
        )

    comparison_rows: list[dict] = []
    for role in list(evaluation_schemes)[1:]:
        rmse_stats = _paired_stats("rmse_um", role)
        p95_stats = _paired_stats("p95_um", role)
        comparison_rows.append(
            {
                "对比对象": role,
                "测试 RMSE 均值差 (折中-对照, μm)": rmse_stats["mean_diff"],
                "RMSE 差值 95% CI 下限": rmse_stats["ci95_low"],
                "RMSE 差值 95% CI 上限": rmse_stats["ci95_high"],
                "RMSE 配对 t 检验 p 值": rmse_stats["p_value"],
                "测试 P95 均值差 (μm)": p95_stats["mean_diff"],
                "P95 配对 t 检验 p 值": p95_stats["p_value"],
            }
        )
    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(
        TABLES_DIR / "pareto_paired_comparison.csv", index=False, encoding="utf-8-sig"
    )
    (TABLES_DIR / "pareto_paired_comparison.md").write_text(
        dataframe_to_markdown(comparison_df), encoding="utf-8"
    )

    # 同精度比成本：在所有候选中找满足 f1 ≤ 折中方案 f1 × 1.05 的最小预算
    chosen_f1 = float(objectives_df.iloc[chosen_index]["f1_validation_rmse_um"])
    threshold = chosen_f1 * 1.05
    eligible = objectives_df[objectives_df["f1_validation_rmse_um"] <= threshold]
    min_budget_row = eligible.sort_values(
        ["n_measurements", "f1_validation_rmse_um"]
    ).iloc[0]
    max_budget = int(objectives_df["n_measurements"].max())
    max_budget_row = objectives_df[objectives_df["n_measurements"] == max_budget].sort_values(
        "f1_validation_rmse_um"
    ).iloc[0]
    cost_accuracy = pd.DataFrame(
        [
            {
                "分析项": "推荐折中方案",
                "方案": chosen_scheme.name,
                "测量次数": chosen_scheme.n_measurements,
                "验证集 f1 (μm)": chosen_f1,
                "归一化条件数": chosen_scheme.condition_number_normalized,
            },
            {
                "分析项": "达到折中方案 f1×1.05 所需最小预算",
                "方案": min_budget_row["scheme"],
                "测量次数": int(min_budget_row["n_measurements"]),
                "验证集 f1 (μm)": float(min_budget_row["f1_validation_rmse_um"]),
                "归一化条件数": float(min_budget_row["f3_condition_number_normalized"]),
            },
            {
                "分析项": "最大预算下的最佳验证精度",
                "方案": max_budget_row["scheme"],
                "测量次数": int(max_budget_row["n_measurements"]),
                "验证集 f1 (μm)": float(max_budget_row["f1_validation_rmse_um"]),
                "归一化条件数": float(max_budget_row["f3_condition_number_normalized"]),
            },
        ]
    )
    cost_accuracy.to_csv(
        TABLES_DIR / "pareto_cost_accuracy.csv", index=False, encoding="utf-8-sig"
    )
    (TABLES_DIR / "pareto_cost_accuracy.md").write_text(
        dataframe_to_markdown(cost_accuracy), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # 图表
    # ------------------------------------------------------------------
    trade = (
        objectives_df.groupby(["generator", "n_measurements"], as_index=False)
        .agg(
            f1_validation_rmse_um_mean=("f1_validation_rmse_um", "mean"),
            f1_validation_rmse_um_std=("f1_validation_rmse_um", "std"),
            f3_condition_number_normalized_mean=("f3_condition_number_normalized", "mean"),
            f3_condition_number_normalized_std=("f3_condition_number_normalized", "std"),
        )
        .fillna(0.0)
    )
    trade.to_csv(
        TABLES_DIR / "pareto_budget_tradeoff.csv", index=False, encoding="utf-8-sig"
    )

    plot_sensitivity_curve(
        sorted(trade["n_measurements"].unique()),
        {
            gen: trade[trade["generator"] == gen].sort_values("n_measurements")[
                "f1_validation_rmse_um_mean"
            ].to_numpy()
            for gen in trade["generator"].unique()
        },
        errors={
            gen: trade[trade["generator"] == gen].sort_values("n_measurements")[
                "f1_validation_rmse_um_std"
            ].to_numpy()
            for gen in trade["generator"].unique()
        },
        title="标定测量次数与验证集补偿 RMSE 的关系（候选方案均值±标准差）",
        path=FIGURES_DIR / "fig07_budget_vs_rmse.png",
        xlabel="标定测量次数 n",
        ylabel="验证集补偿 RMSE (μm)",
    )
    plot_sensitivity_curve(
        sorted(trade["n_measurements"].unique()),
        {
            gen: trade[trade["generator"] == gen].sort_values("n_measurements")[
                "f3_condition_number_normalized_mean"
            ].to_numpy()
            for gen in trade["generator"].unique()
        },
        errors={
            gen: trade[trade["generator"] == gen].sort_values("n_measurements")[
                "f3_condition_number_normalized_std"
            ].to_numpy()
            for gen in trade["generator"].unique()
        },
        title="标定测量次数与归一化设计矩阵条件数的关系",
        path=FIGURES_DIR / "fig08_budget_vs_condition.png",
        xlabel="标定测量次数 n",
        ylabel="归一化条件数",
        log_x=False,
    )
    plot_pareto_front(
        objectives_df,
        title="候选方案集的 Pareto 前沿（f1 验证 RMSE – f2 测量次数 – f3 条件数）",
        path=FIGURES_DIR / "fig09_pareto_front.png",
        chosen_name=chosen_scheme.name,
    )
    layout_schemes = [chosen_scheme, uniform_same, greedy_same, best_random]
    for extra_budget in (12, 80):
        if extra_budget in budget_chosen:
            layout_schemes.append(budget_chosen[extra_budget])
    # 去重：若折中方案恰好就是贪心方案，只画一次
    unique_layouts: list[CalibrationScheme] = []
    seen_names: set[str] = set()
    for scheme in layout_schemes:
        if scheme.name not in seen_names:
            unique_layouts.append(scheme)
            seen_names.add(scheme.name)
    plot_scheme_layouts(
        unique_layouts,
        title=f"不同预算与生成策略的标定方案空间分布（推荐方案 n={chosen_budget}）",
        path=FIGURES_DIR / "fig10_scheme_layouts.png",
    )
    plot_singular_values(
        {
            "Pareto 折中": chosen_scheme.singular_values,
            "均匀": uniform_same.singular_values,
            "贪心条件数": greedy_same.singular_values,
            "最佳随机": best_random.singular_values,
        },
        title=f"同预算（n={chosen_budget}）不同方案的设计矩阵奇异值谱",
        path=FIGURES_DIR / "fig11_singular_values.png",
    )

    save_json(
        RAW_DIR / "pareto_selected_schemes.json",
        {
            "note": "候选集内非支配筛选 + 加权折中，非全局 Pareto 最优。",
            "weights_balanced": list(pareto_result["weights"]),
            "chosen_scheme": chosen_scheme.to_dict(),
            "chosen_validation_objectives": {
                "f1_validation_rmse_um": chosen_f1,
                "f2_n_measurements": chosen_scheme.n_measurements,
                "f3_condition_number_normalized": chosen_scheme.condition_number_normalized,
            },
            "same_budget_comparison": {
                role: scheme.to_dict() for role, scheme in evaluation_schemes.items()
            },
            "budget_compromises": {
                str(b): scheme.to_dict() for b, scheme in budget_chosen.items()
            },
        },
    )

    logger.info("实验五完成")
    return {
        "experiment": "pareto",
        "raw_test": raw,
        "test_summary": summary,
        "objectives": objectives_df,
        "front": front_df,
        "sensitivity": sensitivity_df,
        "comparison": comparison_df,
        "cost_accuracy": cost_accuracy,
        "chosen_scheme": chosen_scheme,
        "budget_compromises": budget_chosen,
        "key_metrics": {
            "n_candidates": len(schemes),
            "n_front": int(front_mask.sum()),
            "chosen_scheme": chosen_scheme.name,
            "chosen_budget": chosen_scheme.n_measurements,
            "chosen_validation_f1_um": chosen_f1,
            "chosen_condition_normalized": chosen_scheme.condition_number_normalized,
            "test_rmse_compromise_um": float(
                raw.loc[raw.role == "Pareto 折中方案", "rmse_um"].mean()
            ),
            "test_rmse_uniform_um": float(
                raw.loc[raw.role == "同预算均匀方案", "rmse_um"].mean()
            ),
            "test_rmse_greedy_um": float(
                raw.loc[raw.role == "同预算贪心条件数方案", "rmse_um"].mean()
            ),
            "test_rmse_best_random_um": float(
                raw.loc[raw.role == "同预算最佳随机方案", "rmse_um"].mean()
            ),
            "compromise_vs_uniform_p_value": float(
                comparison_df.loc[
                    comparison_df["对比对象"] == "同预算均匀方案",
                    "RMSE 配对 t 检验 p 值",
                ].iloc[0]
            ),
            "min_budget_within_5pct": int(min_budget_row["n_measurements"]),
        },
    }


def main() -> None:
    result = run()
    print("\n实验五完成。关键指标：")
    for key, value in result["key_metrics"].items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
