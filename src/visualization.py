"""Matplotlib 可视化（中文标注，非交互后端，适合批量生成报告图片）。

约定
----
* 所有图以 PNG 保存到 results/figures/；
* 平台位置单位 mm，误差单位 μm；
* 中文优先使用 Microsoft YaHei / SimHei，缺失时自动回退；
* 不显示图形窗口（Agg 后端），保证 CPU 服务器/无桌面环境可运行。
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


# ---------------------------------------------------------------------------
# 全局设置
# ---------------------------------------------------------------------------
def configure_matplotlib() -> str:
    """配置中文字体与绘图风格，返回实际使用的中文字体名。"""
    preferred = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "WenQuanYi Zen Hei",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = [name for name in preferred if name in available]
    if not chosen:
        chosen = ["DejaVu Sans"]
    plt.rcParams["font.sans-serif"] = chosen + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.autolayout"] = False
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25
    plt.rcParams["axes.axisbelow"] = True
    return chosen[0]


def save_figure(fig: plt.Figure, path: str | Path, *, dpi: int = 160) -> Path:
    """保存并关闭图形，自动创建目录。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def _as_arrays(*arrays: object) -> list[np.ndarray]:
    return [np.asarray(a, dtype=float).ravel() for a in arrays]


def _grid_from_points(
    x: np.ndarray, y: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """若点集是规则网格，返回 (x_unique, y_unique, Z[ny, nx])。"""
    xu = np.unique(np.round(x, 9))
    yu = np.unique(np.round(y, 9))
    if xu.size * yu.size != x.size:
        return None
    ix = np.searchsorted(xu, np.round(x, 9))
    iy = np.searchsorted(yu, np.round(y, 9))
    Z = np.full((yu.size, xu.size), np.nan)
    Z[iy, ix] = values
    if np.any(np.isnan(Z)):
        return None
    return xu, yu, Z


# ---------------------------------------------------------------------------
# 误差场图
# ---------------------------------------------------------------------------
def plot_error_field(
    x_mm: object,
    y_mm: object,
    error_x_um: object,
    error_y_um: object,
    *,
    title: str,
    path: str | Path,
    colorbar_label: str = "误差幅值 (μm)",
    arrow_span_mm: float = 12.0,
) -> Path:
    """位置误差矢量图：箭头方向为误差方向，颜色表示误差幅值。"""
    x, y, ex, ey = _as_arrays(x_mm, y_mm, error_x_um, error_y_um)
    mag = np.hypot(ex, ey)
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    max_mag = float(np.max(mag)) if mag.size else 1.0
    scale = max(max_mag / arrow_span_mm, 1e-12)
    quiver = ax.quiver(
        x,
        y,
        ex,
        ey,
        mag,
        cmap="viridis",
        angles="xy",
        scale_units="xy",
        scale=scale,
        width=0.0035,
        pivot="tail",
    )
    cbar = fig.colorbar(quiver, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(colorbar_label)
    ax.set_xlabel("x 位置 (mm)")
    ax.set_ylabel("y 位置 (mm)")
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(float(np.min(x)) - 8, float(np.max(x)) + 8)
    ax.set_ylim(float(np.min(y)) - 8, float(np.max(y)) + 8)
    return save_figure(fig, path)


def plot_error_heatmap(
    x_mm: object,
    y_mm: object,
    magnitude_um: object,
    *,
    title: str,
    path: str | Path,
    colorbar_label: str = "误差幅值 (μm)",
) -> Path:
    """误差幅值热力图；规则网格用 pcolormesh，散点用 tricontourf。"""
    x, y, values = _as_arrays(x_mm, y_mm, magnitude_um)
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    grid = _grid_from_points(x, y, values)
    if grid is not None:
        xu, yu, Z = grid
        mesh = ax.pcolormesh(xu, yu, Z, shading="auto", cmap="magma")
    else:
        mesh = ax.tricontourf(x, y, values, levels=24, cmap="magma")
    cbar = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(colorbar_label)
    ax.set_xlabel("x 位置 (mm)")
    ax.set_ylabel("y 位置 (mm)")
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    if grid is not None:
        ax.set_xlim(xu.min(), xu.max())
        ax.set_ylim(yu.min(), yu.max())
    return save_figure(fig, path)


def plot_error_field_before_after(
    x_mm: object,
    y_mm: object,
    before_x_um: object,
    before_y_um: object,
    after_x_um: object,
    after_y_um: object,
    *,
    title: str,
    path: str | Path,
    label_before: str = "补偿前",
    label_after: str = "补偿后",
) -> Path:
    """补偿前后误差矢量图并排对比（各自独立配色，便于看残余误差结构）。"""
    x, y = _as_arrays(x_mm, y_mm)
    groups = [
        (label_before, np.asarray(before_x_um, float).ravel(), np.asarray(before_y_um, float).ravel()),
        (label_after, np.asarray(after_x_um, float).ravel(), np.asarray(after_y_um, float).ravel()),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2))
    for ax, (label, ex, ey) in zip(axes, groups):
        mag = np.hypot(ex, ey)
        rms = float(np.sqrt(np.mean(mag**2)))
        max_mag = float(np.max(mag)) if mag.size else 1.0
        scale = max(max_mag / 12.0, 1e-12)
        quiver = ax.quiver(
            x, y, ex, ey, mag,
            cmap="viridis", angles="xy", scale_units="xy", scale=scale,
            width=0.0035, pivot="tail",
        )
        cbar = fig.colorbar(quiver, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("误差幅值 (μm)")
        ax.set_title(f"{label}（RMSE={rms:.2f} μm，最大={max_mag:.2f} μm）")
        ax.set_xlabel("x 位置 (mm)")
        ax.set_ylabel("y 位置 (mm)")
        ax.set_aspect("equal", adjustable="box")
    fig.suptitle(title)
    return save_figure(fig, path)


def plot_error_heatmap_before_after(
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    before_um: np.ndarray,
    after_um: np.ndarray,
    *,
    title: str,
    path: str | Path,
    label_before: str = "补偿前",
    label_after: str = "补偿后",
) -> Path:
    """补偿前后误差热力图并排对比；两图使用各自色标以显示残余误差结构。"""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0))
    before = np.asarray(before_um, float).ravel()
    after = np.asarray(after_um, float).ravel()
    for ax, values, label in zip(axes, (before, after), (label_before, label_after)):
        rms = float(np.sqrt(np.mean(values**2)))
        grid = _grid_from_points(
            np.asarray(x_mm, float).ravel(),
            np.asarray(y_mm, float).ravel(),
            values,
        )
        if grid is not None:
            xu, yu, Z = grid
            mesh = ax.pcolormesh(xu, yu, Z, shading="auto", cmap="magma")
        else:
            mesh = ax.tricontourf(x_mm, y_mm, values, levels=24, cmap="magma")
        cbar = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("误差幅值 (μm)")
        ax.set_title(f"{label}（RMSE={rms:.2f} μm）")
        ax.set_xlabel("x 位置 (mm)")
        ax.set_ylabel("y 位置 (mm)")
        ax.set_aspect("equal", adjustable="box")
    fig.suptitle(title)
    return save_figure(fig, path)


# ---------------------------------------------------------------------------
# 分布与指标对比
# ---------------------------------------------------------------------------
def plot_error_distribution(
    error_groups: Mapping[str, np.ndarray],
    *,
    title: str,
    path: str | Path,
    xlabel: str = "径向定位误差 (μm)",
) -> Path:
    """补偿前后定位误差分布直方图（同一坐标轴叠加）。"""
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    bins = np.histogram_bin_edges(
        np.concatenate([np.asarray(v, float).ravel() for v in error_groups.values()]),
        bins=40,
    )
    for label, values in error_groups.items():
        ax.hist(
            np.asarray(values, float).ravel(),
            bins=bins,
            alpha=0.5,
            label=label,
            density=True,
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel("概率密度")
    ax.set_title(title)
    ax.legend()
    return save_figure(fig, path)


def plot_grouped_bars(
    labels: Sequence[str],
    series: Mapping[str, Sequence[float]],
    *,
    title: str,
    path: str | Path,
    ylabel: str,
    errors: Mapping[str, Sequence[float]] | None = None,
    value_format: str = "{:.2f}",
) -> Path:
    """分组柱状图（可带误差棒），用于方法/布局对比。"""
    n_series = len(series)
    x = np.arange(len(labels))
    width = 0.8 / max(n_series, 1)
    fig, ax = plt.subplots(figsize=(max(8.0, 1.2 * len(labels) + 4), 5.2))
    for k, (name, values) in enumerate(series.items()):
        err = None
        if errors is not None and name in errors:
            err = np.asarray(errors[name], float)
        bars = ax.bar(
            x + (k - (n_series - 1) / 2) * width,
            np.asarray(values, float),
            width,
            label=name,
            yerr=err,
            capsize=3,
        )
        for bar, value in zip(bars, np.asarray(values, float)):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                value_format.format(value),
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=90,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    return save_figure(fig, path)


def plot_sensitivity_curve(
    x_values: Sequence[float],
    series: Mapping[str, Sequence[float]],
    *,
    title: str,
    path: str | Path,
    xlabel: str,
    ylabel: str,
    errors: Mapping[str, Sequence[float]] | None = None,
    log_x: bool = False,
) -> Path:
    """敏感性曲线：横轴为噪声/异常比例等工况，纵轴为指标均值。"""
    x = np.asarray(x_values, float)
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    markers = ["o", "s", "^", "D", "v", "P"]
    for k, (name, values) in enumerate(series.items()):
        err = None
        if errors is not None and name in errors:
            err = np.asarray(errors[name], float)
        ax.errorbar(
            x,
            np.asarray(values, float),
            yerr=err,
            marker=markers[k % len(markers)],
            capsize=3,
            linewidth=1.6,
            label=name,
        )
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    return save_figure(fig, path)


def plot_metric_bars_with_ci(
    summary_df,
    *,
    x_column: str,
    hue_column: str,
    metric_columns: Sequence[str],
    metric_titles: Mapping[str, str],
    path: str | Path,
    title: str,
) -> Path:
    """按多个指标分面板绘制“均值 ± 95% CI”柱状图。"""
    metrics = list(metric_columns)
    n = len(metrics)
    fig, axes = plt.subplots(1, n, figsize=(4.4 * n, 4.8), squeeze=False)
    for ax, metric in zip(axes[0], metrics):
        pivot = summary_df.pivot(index=x_column, columns=hue_column, values=f"{metric}_mean")
        err = summary_df.pivot(index=x_column, columns=hue_column, values=f"{metric}_std")
        # 用均值±标准差的一半作为误差棒视觉提示；完整 CI 见 CSV
        x = np.arange(pivot.shape[0])
        width = 0.8 / max(pivot.shape[1], 1)
        for k, col in enumerate(pivot.columns):
            ax.bar(
                x + (k - (pivot.shape[1] - 1) / 2) * width,
                pivot[col].to_numpy(),
                width,
                yerr=err[col].to_numpy(),
                capsize=3,
                label=str(col),
            )
        ax.set_xticks(x)
        ax.set_xticklabels(pivot.index.astype(str))
        ax.set_title(metric_titles.get(metric, metric))
        ax.set_ylabel("μm")
    axes[0][0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    return save_figure(fig, path)


# ---------------------------------------------------------------------------
# 标定点设计与多目标优化图
# ---------------------------------------------------------------------------
def plot_scheme_layouts(
    schemes: Sequence,
    *,
    title: str,
    path: str | Path,
    ncols: int = 3,
) -> Path:
    """多个标定方案的空间分布图（颜色表示温度水平）。"""
    n = len(schemes)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.9 * nrows), squeeze=False)
    sc = None
    for ax, scheme in zip(axes.ravel(), schemes):
        x = np.asarray(scheme.x_mm, float)
        y = np.asarray(scheme.y_mm, float)
        dt = np.asarray(scheme.delta_t_c, float)
        sc = ax.scatter(x, y, c=dt, cmap="coolwarm", s=26, edgecolor="k", linewidth=0.3)
        ax.set_title(
            f"{scheme.name}\nn={scheme.n_measurements}, "
            f"cond={scheme.condition_number_normalized:.2f}",
            fontsize=9,
        )
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_aspect("equal", adjustable="box")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    if sc is not None:
        cbar = fig.colorbar(sc, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02)
        cbar.set_label("ΔT (°C)")
    fig.suptitle(title)
    return save_figure(fig, path)


def plot_budget_tradeoff(
    summary_df,
    *,
    title: str,
    path: str | Path,
) -> Path:
    """标定测量次数与补偿精度/条件数的关系双面板图。"""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))
    markers = ["o", "s", "^", "D", "v"]
    groups = list(summary_df["generator"].unique()) if "generator" in summary_df else ["all"]
    for k, gen in enumerate(groups):
        sub = summary_df if "generator" not in summary_df else summary_df[summary_df["generator"] == gen]
        sub = sub.sort_values("n_measurements")
        x = sub["n_measurements"].to_numpy()
        for ax, metric, label in (
            (axes[0], "f1_validation_rmse_um", "验证集补偿 RMSE (μm)"),
            (axes[1], "f3_condition_number_normalized", "归一化条件数"),
        ):
            if metric not in sub:
                continue
            mean = sub[f"{metric}_mean"].to_numpy() if f"{metric}_mean" in sub else sub[metric].to_numpy()
            std = sub[f"{metric}_std"].to_numpy() if f"{metric}_std" in sub else None
            ax.errorbar(
                x,
                mean,
                yerr=std,
                marker=markers[k % len(markers)],
                capsize=3,
                label=str(gen),
                linewidth=1.5,
            )
            ax.set_xlabel("标定测量次数 n")
            ax.set_ylabel(label)
            if metric.startswith("f3"):
                ax.set_yscale("log")
    axes[0].set_title("测量次数-补偿精度关系")
    axes[1].set_title("测量次数-条件数关系")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.suptitle(title)
    return save_figure(fig, path)


def plot_pareto_front(
    candidate_df,
    *,
    title: str,
    path: str | Path,
    chosen_name: str | None = None,
) -> Path:
    """Pareto 前沿散点图：横轴测量次数，纵轴验证 RMSE，颜色为条件数。"""
    df = candidate_df.copy()
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    front = df[df["on_candidate_front"]] if "on_candidate_front" in df else df
    back = df[~df["on_candidate_front"]] if "on_candidate_front" in df else df.iloc[0:0]
    ax.scatter(
        back["f2_n_measurements"],
        back["f1_validation_rmse_um"],
        c="lightgray",
        s=26,
        label="被支配候选",
        zorder=2,
    )
    sc = ax.scatter(
        front["f2_n_measurements"],
        front["f1_validation_rmse_um"],
        c=front["f3_condition_number_normalized"],
        cmap="viridis",
        s=58,
        edgecolor="k",
        linewidth=0.4,
        label="候选集非支配解",
        zorder=3,
    )
    if chosen_name is not None and (df["scheme"] == chosen_name).any():
        row = df[df["scheme"] == chosen_name].iloc[0]
        ax.scatter(
            [row["f2_n_measurements"]],
            [row["f1_validation_rmse_um"]],
            marker="*",
            s=320,
            c="crimson",
            edgecolor="k",
            label=f"加权折中方案: {chosen_name}",
            zorder=4,
        )
    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("归一化条件数 f3")
    ax.set_xlabel("标定测量次数 f2")
    ax.set_ylabel("验证集补偿 RMSE f1 (μm)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    return save_figure(fig, path)


def plot_singular_values(
    singular_values: Mapping[str, np.ndarray],
    *,
    title: str,
    path: str | Path,
) -> Path:
    """不同布局设计矩阵的奇异值谱对比（对数纵轴）。"""
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    markers = ["o", "s", "^", "D", "v", "P"]
    for k, (name, values) in enumerate(singular_values.items()):
        s = np.asarray(values, float)
        ax.plot(
            np.arange(1, s.size + 1),
            s,
            marker=markers[k % len(markers)],
            linewidth=1.5,
            label=name,
        )
    ax.set_yscale("log")
    ax.set_xlabel("奇异值序号")
    ax.set_ylabel("奇异值 (log)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    return save_figure(fig, path)


def plot_dual_axis_bars(
    labels: Sequence[str],
    values_bar: Sequence[float],
    values_line: Sequence[float],
    *,
    title: str,
    path: str | Path,
    bar_label: str,
    line_label: str,
    ylabel_bar: str,
    ylabel_line: str,
    log_bar: bool = True,
) -> Path:
    """双纵轴柱状图 + 折线图，用于同时展示条件数与精度。"""
    fig, ax1 = plt.subplots(figsize=(8.6, 5.0))
    x = np.arange(len(labels))
    bars = ax1.bar(x, values_bar, width=0.55, color="tab:blue", alpha=0.75, label=bar_label)
    ax1.set_ylabel(ylabel_bar)
    if log_bar:
        ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax2 = ax1.twinx()
    line = ax2.plot(x, values_line, color="tab:red", marker="o", linewidth=1.8, label=line_label)
    ax2.set_ylabel(ylabel_line)
    handles = [bars] + line
    names = [bar_label, line_label]
    ax1.legend(handles, names, loc="upper right", fontsize=8)
    ax1.set_title(title)
    return save_figure(fig, path)
