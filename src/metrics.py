"""定位误差与参数辨识精度的评价指标。

指标定义（全部基于“实际物理位置 - 目标位置”的误差，单位 μm）
-------------------------------------------------------------
对第 i 个评价点：
    e_xi, e_yi : 两轴定位误差 (μm)
    e_i        : 径向定位误差 e_i = sqrt(e_xi² + e_yi²)

* RMSE = sqrt(mean(e_i²)) = sqrt(mean(e_xi² + e_yi²))  —— 本工程主指标
* MAE  = mean(e_i)
* P95  = 径向误差的第 95 百分位数（线性插值）
* MAX  = max(e_i)
* 分轴 RMSE / 平均偏差用于诊断误差方向。

注意：RMSE 采用“合并两轴的均方根”，因此在没有各向异性偏差时，
它等于两轴 RMSE 的欧氏合成；文档中均以该定义为准。
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from .error_model import ErrorParameters


# ---------------------------------------------------------------------------
# 基础误差指标
# ---------------------------------------------------------------------------
def radial_error_um(error_x_um: object, error_y_um: object) -> np.ndarray:
    """径向定位误差 sqrt(ex² + ey²)，单位 μm。"""
    ex = np.asarray(error_x_um, dtype=float).ravel()
    ey = np.asarray(error_y_um, dtype=float).ravel()
    if ex.size != ey.size:
        raise ValueError("两轴误差长度不一致")
    return np.hypot(ex, ey)


def error_metrics(error_x_um: object, error_y_um: object) -> dict[str, float]:
    """计算一组定位误差的常用指标。"""
    ex = np.asarray(error_x_um, dtype=float).ravel()
    ey = np.asarray(error_y_um, dtype=float).ravel()
    if ex.size == 0:
        raise ValueError("误差数组为空")
    radial = radial_error_um(ex, ey)
    return {
        "n": int(radial.size),
        "rmse_um": float(np.sqrt(np.mean(radial**2))),
        "mae_um": float(np.mean(radial)),
        "p95_um": float(np.percentile(radial, 95)),
        "max_um": float(np.max(radial)),
        "rmse_x_um": float(np.sqrt(np.mean(ex**2))),
        "rmse_y_um": float(np.sqrt(np.mean(ey**2))),
        "mean_bias_x_um": float(np.mean(ex)),
        "mean_bias_y_um": float(np.mean(ey)),
        "std_x_um": float(np.std(ex, ddof=0)),
        "std_y_um": float(np.std(ey, ddof=0)),
    }


# ---------------------------------------------------------------------------
# 参数辨识误差
# ---------------------------------------------------------------------------
def parameter_error_metrics(
    estimated: ErrorParameters, truth: ErrorParameters
) -> dict[str, float]:
    """评价参数估计误差。

    * 相对参数误差 = ||θ̂ - θ||₂ / ||θ||₂（无量纲；θ 为 8 维参数向量）；
    * 绝对误差按各系数原始单位给出；
    * 由于不同系数单位不同，不对绝对误差直接求平均，只报告最大值。
    """
    est = estimated.to_flat()
    true = truth.to_flat()
    diff = est - true
    return {
        "param_relative_error": float(
            np.linalg.norm(diff) / max(np.linalg.norm(true), 1e-12)
        ),
        "param_max_abs_error": float(np.max(np.abs(diff))),
        "param_l2_abs_error": float(np.linalg.norm(diff)),
    }


def parameter_error_table(
    estimated: ErrorParameters, truth: ErrorParameters
) -> list[dict[str, object]]:
    """逐系数误差表（含单位），便于写入 CSV / 文档。"""
    rows: list[dict[str, object]] = []
    for name, unit, desc, est, true in zip(
        ErrorParameters.PARAMETER_NAMES,
        ErrorParameters.PARAMETER_UNITS,
        ErrorParameters.PARAMETER_DESCRIPTIONS,
        estimated.to_flat(),
        truth.to_flat(),
    ):
        rows.append(
            {
                "参数": name,
                "含义": desc,
                "单位": unit,
                "真实值": float(true),
                "估计值": float(est),
                "绝对误差": float(est - true),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# 改善率与统计汇总
# ---------------------------------------------------------------------------
def improvement_rate(before: float, after: float) -> float:
    """误差改善率 = (before - after) / before；before 必须为正。"""
    if before <= 0:
        raise ValueError("补偿前误差必须为正才能计算改善率")
    return float((before - after) / before)


def safe_improvement_rate(before: float, after: float) -> float:
    """不抛异常的改善率版本（before 为 0 时返回 nan）。"""
    return float("nan") if before <= 0 else float((before - after) / before)


def summarize_samples(
    values: Iterable[float], confidence: float = 0.95
) -> dict[str, float]:
    """对一组独立重复实验样本计算均值、标准差与均值置信区间。

    使用 t 分布（自由度 n-1），适用于 20 个左右的小样本蒙特卡洛实验：
        CI = mean ± t_{1-α/2, n-1} · std / sqrt(n)
    其中 std 为样本标准差（ddof=1）。
    """
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {
            "n": 0.0,
            "mean": float("nan"),
            "std": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
        }
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if n > 1:
        tcrit = float(stats.t.ppf(0.5 + confidence / 2.0, df=n - 1))
        half = tcrit * std / np.sqrt(n)
    else:
        half = float("nan")
    return {
        "n": float(n),
        "mean": mean,
        "std": std,
        "ci95_low": mean - half,
        "ci95_high": mean + half,
    }


def summarize_dataframe(
    df: pd.DataFrame,
    group_columns: Sequence[str],
    metric_columns: Sequence[str],
    confidence: float = 0.95,
) -> pd.DataFrame:
    """按分组列对多个指标做均值 / 标准差 / 置信区间汇总。"""
    rows: list[dict[str, object]] = []
    grouped = df.groupby(list(group_columns), dropna=False, sort=True)
    for keys, group in grouped:
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: dict[str, object] = dict(zip(group_columns, keys))
        row["n_seeds"] = int(group.shape[0])
        for metric in metric_columns:
            stats_dict = summarize_samples(group[metric].to_numpy(), confidence)
            row[f"{metric}_mean"] = stats_dict["mean"]
            row[f"{metric}_std"] = stats_dict["std"]
            row[f"{metric}_ci95_low"] = stats_dict["ci95_low"]
            row[f"{metric}_ci95_high"] = stats_dict["ci95_high"]
        rows.append(row)
    return pd.DataFrame(rows)


def format_mean_std(
    mean_value: float, std_value: float, digits: int = 3
) -> str:
    """格式化为 “均值 ± 标准差”，用于 Markdown 表格。"""
    return f"{mean_value:.{digits}f} ± {std_value:.{digits}f}"


def paired_differences(
    df: pd.DataFrame, metric: str, group_column: str, baseline: str, compare: str
) -> np.ndarray:
    """在相同随机种子上计算配对差值（compare - baseline）。"""
    pivot = df.pivot_table(index="seed", columns=group_column, values=metric)
    if baseline not in pivot.columns or compare not in pivot.columns:
        raise KeyError("指定的比较组不存在")
    diff = (pivot[compare] - pivot[baseline]).to_numpy()
    return diff[np.isfinite(diff)]


def paired_t_test(
    values_a: object,
    values_b: object,
    confidence: float = 0.95,
) -> dict[str, float]:
    """配对样本 t 检验：检验两种方法在同一批随机种子上的均值差异。

    返回差值 (a - b) 的均值、标准差、t 统计量、双侧 p 值与差值置信区间。
    使用配对设计可消除“随机种子难易程度”带来的方差，比独立样本检验更敏感。
    """
    a = np.asarray(values_a, dtype=float).ravel()
    b = np.asarray(values_b, dtype=float).ravel()
    if a.size != b.size:
        raise ValueError("配对样本长度必须相同")
    if a.size < 2:
        raise ValueError("配对检验至少需要 2 个样本")
    diff = a - b
    n = diff.size
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1))
    se = std_diff / np.sqrt(n)
    if se == 0:
        t_stat = float("inf") if mean_diff != 0 else 0.0
        p_value = 0.0 if mean_diff != 0 else 1.0
        half = 0.0
    else:
        t_stat, p_value = stats.ttest_rel(a, b)
        t_stat, p_value = float(t_stat), float(p_value)
        half = float(stats.t.ppf(0.5 + confidence / 2.0, df=n - 1) * se)
    return {
        "n_pairs": float(n),
        "mean_diff": mean_diff,
        "std_diff": std_diff,
        "ci95_low": mean_diff - half,
        "ci95_high": mean_diff + half,
        "t_statistic": t_stat,
        "p_value": p_value,
    }
