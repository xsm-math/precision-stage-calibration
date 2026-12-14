"""结果核验脚本：从保存的原始逐种子结果复算关键指标，并与汇总表/清单交叉检查。

用途
----
满足“主要指标可从保存的原始结果重新计算”的验收要求。该脚本不重新训练模型，
只读取 results/raw 与 results/tables 中的已保存数据，做独立复算与一致性检查。

运行：
    python experiments/verify_results.py
退出码 0 表示全部检查通过，1 表示存在不一致。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json

import numpy as np
import pandas as pd

from experiments.common import (
    FIGURES_DIR,
    RAW_DIR,
    TABLES_DIR,
    build_world,
    load_config,
)
from src.simulation import positions_overlap

TOL = 1e-9
checks: list[tuple[str, bool, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    checks.append((name, bool(condition), detail))
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f" | {detail}" if detail else ""))


def _read_csv(name: str) -> pd.DataFrame:
    path = RAW_DIR / name
    check(f"存在原始文件 {name}", path.exists())
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if "method" in df.columns:
        # pandas 默认把字符串 "None" 解析为 NaN，这里统一还原为标签
        df["method"] = df["method"].fillna("None")
    return df


def _read_table(name: str) -> pd.DataFrame:
    path = TABLES_DIR / name
    check(f"存在汇总表 {name}", path.exists())
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if "method" in df.columns:
        df["method"] = df["method"].fillna("None")
    return df


def compare_group_means(
    raw: pd.DataFrame,
    summary: pd.DataFrame,
    group_cols: list[str],
    metric: str,
    label: str,
) -> None:
    if raw.empty or summary.empty:
        return
    recomputed = raw.groupby(group_cols, dropna=False)[metric].mean().reset_index()
    recomputed = recomputed.rename(columns={metric: "recomputed"})
    merged = summary[group_cols + [f"{metric}_mean"]].merge(
        recomputed, on=group_cols, how="inner", validate="one_to_one"
    )
    max_diff = (
        float(np.max(np.abs(merged[f"{metric}_mean"] - merged["recomputed"])))
        if not merged.empty
        else float("inf")
    )
    check(f"{label}: {metric} 可由原始结果复算", max_diff <= TOL, f"最大差={max_diff:.3e}")


def main() -> int:
    print("========== 结果一致性核验 ==========")
    required_dirs = [FIGURES_DIR, TABLES_DIR, RAW_DIR]
    for directory in required_dirs:
        check(f"目录存在 {directory.name}", directory.exists())

    # ---------- 1. 实验一 ----------
    raw = _read_csv("baseline_raw.csv")
    summary = _read_table("baseline_summary.csv")
    if not raw.empty:
        check("实验一种子为 0–19", sorted(raw["seed"].unique().tolist()) == list(range(20)))
        compare_group_means(raw, summary, ["method"], "rmse_um", "实验一")
        compare_group_means(raw, summary, ["method"], "p95_um", "实验一")
        ols = raw[raw["method"] == "OLS"]["rmse_um"].to_numpy()
        svd = raw[raw["method"] == "SVD"]["rmse_um"].to_numpy()
        max_diff = float(np.max(np.abs(ols - svd))) if ols.size else float("inf")
        check("OLS 与 SVD 结果一致 (RMSE 差 < 1e-9)", max_diff < 1e-9, f"最大差={max_diff:.3e}")
        huber = float(raw[raw["method"] == "Huber"]["rmse_um"].mean())
        ols_mean = float(raw[raw["method"] == "OLS"]["rmse_um"].mean())
        check("Huber 优于 OLS（5% 异常工况）", huber < ols_mean, f"{huber:.4f} < {ols_mean:.4f}")

    # ---------- 2. 实验二 ----------
    raw = _read_csv("outlier_sensitivity_raw.csv")
    summary = _read_table("outlier_sensitivity_summary.csv")
    if not raw.empty:
        compare_group_means(raw, summary, ["outlier_fraction_target", "method"], "rmse_um", "实验二")
        ols20 = float(raw[(raw.method == "OLS") & (raw.outlier_fraction_target == 0.20)]["rmse_um"].mean())
        hub20 = float(raw[(raw.method == "Huber") & (raw.outlier_fraction_target == 0.20)]["rmse_um"].mean())
        check("20% 异常时 Huber 显著优于 OLS", hub20 < 0.5 * ols20, f"{hub20:.3f} vs {ols20:.3f}")

    # ---------- 3. 实验三 ----------
    raw = _read_csv("noise_sensitivity_raw.csv")
    summary = _read_table("noise_sensitivity_summary.csv")
    if not raw.empty:
        compare_group_means(raw, summary, ["noise_level_um", "method"], "rmse_um", "实验三")
        check(
            "噪声敏感性实验关闭异常点（目标值为 0）",
            float(raw["outlier_fraction_target"].abs().max() if "outlier_fraction_target" in raw else 0.0)
            <= 1e-12,
        )

    # ---------- 4. 实验四 ----------
    raw = _read_csv("layout_stability_raw.csv")
    summary = _read_table("layout_stability_summary.csv")
    if not raw.empty:
        compare_group_means(raw, summary, ["layout", "method"], "rmse_um", "实验四")
    diag_path = RAW_DIR / "layout_diagnostics.json"
    check("存在布局诊断 JSON", diag_path.exists())
    if diag_path.exists():
        diag = json.loads(diag_path.read_text(encoding="utf-8"))
        check(
            "近共线布局被检测为秩亏",
            diag.get("近共线", {}).get("rank") == 3,
            f"rank={diag.get('近共线', {}).get('rank')}",
        )
        check(
            "近共线布局条件数为 inf",
            diag.get("近共线", {}).get("condition_number") == float("inf")
            or "inf" in str(diag.get("近共线", {}).get("condition_number")),
        )

    # ---------- 5. 实验五 ----------
    raw = _read_csv("pareto_test_raw.csv")
    summary = _read_table("pareto_test_summary.csv")
    if not raw.empty:
        compare_group_means(raw, summary, ["role", "method"], "rmse_um", "实验五")
    cand_path = RAW_DIR / "pareto_candidates.csv"
    check("存在 Pareto 候选表", cand_path.exists())
    if cand_path.exists():
        candidates = pd.read_csv(cand_path)
        check("候选方案数为 72", candidates.shape[0] == 72, f"实际 {candidates.shape[0]}")
        check(
            "非支配解数量与清单一致",
            int(candidates["on_candidate_front"].sum()) == 11,
            f"实际 {int(candidates['on_candidate_front'].sum())}",
        )

    # ---------- 6. 实验六 ----------
    raw = _read_csv("model_mismatch_raw.csv")
    summary = _read_table("model_mismatch_summary.csv")
    if not raw.empty:
        compare_group_means(raw, summary, ["scenario", "method"], "rmse_um", "实验六")

    # ---------- 7. 数据划分无泄漏 ----------
    config = load_config()
    world = build_world(config)
    pool_pos = np.column_stack([world.pool.positions_x_mm, world.pool.positions_y_mm])
    check(
        "标定候选池与验证集无位置重合",
        not positions_overlap(pool_pos, world.validation_targets.unique_positions()),
    )
    check(
        "标定候选池与测试集无位置重合",
        not positions_overlap(pool_pos, world.test_targets.unique_positions()),
    )
    check(
        "验证集与测试集无位置重合",
        not positions_overlap(
            world.validation_targets.unique_positions(),
            world.test_targets.unique_positions(),
        ),
    )

    # ---------- 8. 运行清单一致性 ----------
    manifest_path = RAW_DIR / "run_manifest.json"
    check("存在运行清单", manifest_path.exists())
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        actual_figures = sorted(p.name for p in FIGURES_DIR.glob("*.png"))
        check(
            "图表数量与清单一致",
            manifest["figures"] == actual_figures,
            f"清单 {len(manifest['figures'])} / 实际 {len(actual_figures)}",
        )
        check(
            "清单记录了 20 个随机种子",
            manifest.get("n_seeds") == 20,
            str(manifest.get("n_seeds")),
        )
        truth_path = RAW_DIR / "true_parameters.json"
        check("存在真实参数快照", truth_path.exists())
        if truth_path.exists():
            truth = json.loads(truth_path.read_text(encoding="utf-8"))
            check(
                "真实参数快照包含 8 个参数",
                len(truth.get("parameters", {}).get("a", [])) == 4
                and len(truth.get("parameters", {}).get("b", [])) == 4,
            )

    # ---------- 汇总 ----------
    failures = [c for c in checks if not c[1]]
    print("\n========== 核验结果 ==========")
    print(f"检查项: {len(checks)}，通过: {len(checks) - len(failures)}，失败: {len(failures)}")
    if failures:
        for name, _ok, detail in failures:
            print(f"  FAIL: {name} {detail}")
        return 1
    print("全部检查通过：主要指标可由原始结果复算，数据划分无泄漏，清单一致。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
