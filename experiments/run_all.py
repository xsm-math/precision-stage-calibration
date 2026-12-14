"""一键运行全部主要实验（实验一至实验六）。

用法
----
    python experiments/run_all.py
    python experiments/run_all.py --config configs/default.yaml
    python experiments/run_all.py --run-tests     # 先跑 pytest 再跑实验

运行顺序：基础实验 → 多目标优化（为实验四提供优化布局缓存）→ 鲁棒性实验。
所有图表写入 results/figures/，表格写入 results/tables/，原始结果写入
results/raw/，日志写入 results/logs/。
"""

from __future__ import annotations

import argparse
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
import numpy as np
import pandas as pd
import scipy
import yaml

from experiments.common import (
    FIGURES_DIR,
    LOGS_DIR,
    RAW_DIR,
    TABLES_DIR,
    configure_plotting,
    dataframe_to_markdown,
    ensure_directories,
    load_config,
    save_json,
    save_world_truth,
    setup_logging,
)
from experiments.run_baseline import run as run_baseline
from experiments.run_pareto import run as run_pareto
from experiments.run_robustness import run as run_robustness
from experiments.verify_results import main as verify_results


def _package_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
        "pyyaml": yaml.__version__,
    }


def _list_files(directory: Path, pattern: str) -> list[str]:
    if not directory.exists():
        return []
    return sorted(p.name for p in directory.glob(pattern))


def _build_markdown_summary(
    manifest: dict,
    *,
    baseline: dict,
    pareto: dict,
    robustness: dict,
) -> str:
    lines: list[str] = []
    lines.append("# 全流程实验汇总（自动生成）\n")
    lines.append(f"- 生成时间：{manifest['timestamp']}")
    lines.append(f"- 配置文件：`{manifest['config_path']}`")
    lines.append(f"- 随机种子：{manifest['seeds']}")
    lines.append(f"- 计算环境：{manifest['environment']}")
    lines.append(f"- 总耗时：{manifest['elapsed_seconds']:.1f} s")
    lines.append(
        "- 数据划分：标定候选池 / 方案验证集 / 独立测试集在空间位置上互不重合，"
        "测试集不参与任何方案选择。\n"
    )

    lines.append("## 关键指标\n")
    lines.append("| 实验 | 指标 | 数值 |")
    lines.append("|---|---|---|")
    groups = [
        ("实验一 基础补偿", baseline["key_metrics"]),
        ("实验五 多目标优化", pareto["key_metrics"]),
        ("实验二/三/四/六 鲁棒性", robustness["key_metrics"]),
    ]
    for title, metrics in groups:
        for key, value in metrics.items():
            lines.append(f"| {title} | {key} | {value} |")
    lines.append("")

    lines.append("## 实验一汇总（均值 ± 标准差）\n")
    base_cols = ["method", "rmse_um_mean", "rmse_um_std", "p95_um_mean", "max_um_mean", "param_relative_error_mean"]
    base_cols = [c for c in base_cols if c in baseline["summary"].columns]
    lines.append(dataframe_to_markdown(baseline["summary"][base_cols]))
    lines.append("")
    lines.append("### 实验一配对 t 检验\n")
    lines.append(dataframe_to_markdown(baseline["paired_tests"]))
    lines.append("")

    lines.append("## 实验五独立测试集评价（均值 ± 标准差）\n")
    pareto_cols = ["role", "method", "rmse_um_mean", "rmse_um_std", "p95_um_mean", "max_um_mean"]
    pareto_cols = [c for c in pareto_cols if c in pareto["test_summary"].columns]
    lines.append(dataframe_to_markdown(pareto["test_summary"][pareto_cols]))
    lines.append("")

    lines.append("## 实验二/三/四/六汇总节选\n")
    for name in ("outlier", "noise", "layout", "mismatch"):
        summary = robustness[name]["summary"]
        cols = [
            c
            for c in (
                "outlier_fraction_target",
                "noise_level_um",
                "layout",
                "scenario",
                "method",
                "rmse_um_mean",
                "rmse_um_std",
                "p95_um_mean",
                "param_relative_error_mean",
            )
            if c in summary.columns
        ]
        lines.append(f"### {name}\n")
        lines.append(dataframe_to_markdown(summary[cols]))
        lines.append("")

    lines.append("## 输出文件\n")
    lines.append("### 图表\n")
    for name in _list_files(FIGURES_DIR, "*.png"):
        lines.append(f"- `results/figures/{name}`")
    lines.append("\n### 表格\n")
    for name in _list_files(TABLES_DIR, "*.csv"):
        lines.append(f"- `results/tables/{name}`")
    lines.append("\n### 原始结果\n")
    for name in _list_files(RAW_DIR, "*.csv"):
        lines.append(f"- `results/raw/{name}`")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="一键运行精密运动平台标定补偿全部实验")
    parser.add_argument("--config", type=str, default=None, help="配置文件路径")
    parser.add_argument("--run-tests", action="store_true", help="运行实验前先执行 pytest")
    parser.add_argument(
        "--skip-verify", action="store_true", help="实验结束后跳过结果一致性核验"
    )
    args = parser.parse_args()

    ensure_directories()
    configure_plotting()
    logger = setup_logging("run_all")
    config = load_config(args.config)
    config_path = str(Path(args.config).resolve()) if args.config else str(
        (ROOT / "configs" / "default.yaml").resolve()
    )
    started = time.perf_counter()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    logger.info("全流程实验开始：%s", timestamp)

    test_summary_text = "未运行"
    if args.run_tests:
        logger.info("运行 pytest ...")
        completed = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        tail = (completed.stdout or "") + (completed.stderr or "")
        logger.info("pytest 退出码=%d\n%s", completed.returncode, tail[-4000:])
        test_summary_text = tail[-4000:]
        if completed.returncode != 0:
            logger.error("测试未通过，仍继续运行实验（结果仅供排查）。")

    logger.info(">>> 第一阶段：实验一 基础误差补偿")
    t0 = time.perf_counter()
    baseline = run_baseline(config)
    baseline_elapsed = time.perf_counter() - t0
    logger.info("实验一耗时 %.1f s", baseline_elapsed)

    logger.info(">>> 第二阶段：实验五 多目标标定点优化")
    t0 = time.perf_counter()
    pareto = run_pareto(config)
    pareto_elapsed = time.perf_counter() - t0
    logger.info("实验五耗时 %.1f s", pareto_elapsed)

    logger.info(">>> 第三阶段：实验二/三/四/六 鲁棒性与模型失配")
    t0 = time.perf_counter()
    robustness = run_robustness(config)
    robustness_elapsed = time.perf_counter() - t0
    logger.info("鲁棒性实验耗时 %.1f s", robustness_elapsed)

    elapsed = time.perf_counter() - started
    manifest = {
        "timestamp": timestamp,
        "config_path": config_path,
        "seeds": robustness["layout"]["raw"]["seed"].unique().tolist(),
        "n_seeds": int(config["experiments"]["seeds"]),
        "environment": _package_versions(),
        "elapsed_seconds": elapsed,
        "phase_elapsed_seconds": {
            "baseline": baseline_elapsed,
            "pareto": pareto_elapsed,
            "robustness": robustness_elapsed,
        },
        "pytest_summary": test_summary_text,
        "key_metrics": {
            "baseline": baseline["key_metrics"],
            "pareto": pareto["key_metrics"],
            "robustness": robustness["key_metrics"],
        },
        "figures": _list_files(FIGURES_DIR, "*.png"),
        "tables": _list_files(TABLES_DIR, "*.csv"),
        "raw_results": _list_files(RAW_DIR, "*.csv"),
        "notes": [
            "全部结果由本机 CPU 运行仿真实验生成，非真实设备实测数据。",
            "测试集仅用于最终评价，未参与方案生成、目标计算或权重选择。",
            "Pareto 前沿为有限候选集内的近似前沿，不是全局 Pareto 最优。",
        ],
    }
    save_json(RAW_DIR / "run_manifest.json", manifest)
    summary_md = _build_markdown_summary(
        manifest,
        baseline=baseline,
        pareto=pareto,
        robustness=robustness,
    )
    (TABLES_DIR / "run_all_summary.md").write_text(summary_md, encoding="utf-8")
    logger.info("全流程实验完成，总耗时 %.1f s", elapsed)
    logger.info("汇总报告: %s", TABLES_DIR / "run_all_summary.md")

    verification_code = 0
    if not args.skip_verify:
        logger.info(">>> 结果一致性核验（从原始结果复算关键指标）")
        verification_code = int(verify_results())
        if verification_code != 0:
            logger.error("结果一致性核验未通过，请检查 results/ 下的原始数据与汇总表。")

    print("\n========== 全流程实验完成 ==========")
    print(f"总耗时: {elapsed:.1f} s")
    print(f"汇总: {TABLES_DIR / 'run_all_summary.md'}")
    print("图表数:", len(manifest["figures"]), " 表格数:", len(manifest["tables"]))
    print("结果核验:", "通过" if verification_code == 0 else "未通过")
    if verification_code != 0:
        raise SystemExit(verification_code)


if __name__ == "__main__":
    main()
