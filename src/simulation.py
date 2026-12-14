"""合成测量数据生成与实验数据集划分。

本模块只负责“真实设备”侧的数据生成：
1. 按真实误差模型计算误差；
2. 叠加高斯测量噪声与少量异常测量值；
3. 保存测量位置、真实位置、真实误差、噪声与异常标记，供后续辨识与验证使用。

重要约定
--------
* 平台位置、目标位置、测量位置：mm；
* 误差、噪声、异常值：μm；
* 温度差 ΔT：°C。
* 测量模型为 x_measured = x_command + Δx(x_command) + εx。
  其中 εx 包含“高斯噪声 + 异常值扰动”，异常测量点仅污染观测量，不改变真实物理误差。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from .error_model import LinearErrorModel, StageConfig, UM_TO_MM, _prepare_inputs


# ---------------------------------------------------------------------------
# 测量数据容器
# ---------------------------------------------------------------------------
@dataclass
class MeasurementData:
    """一次标定实验的全部测量结果。

    Attributes
    ----------
    x_cmd_mm, y_cmd_mm : ndarray
        平台运动指令位置（理想目标位置），单位 mm。
    delta_t_c : ndarray
        相对参考温度的温度差，单位 °C。
    x_obs_mm, y_obs_mm : ndarray
        带测量噪声的观测位置，单位 mm。
    x_true_mm, y_true_mm : ndarray
        无噪声的真实物理位置，单位 mm。
    x_error_um, y_error_um : ndarray
        由观测位置减指令位置得到的“测量误差”，单位 μm（含噪声/异常值）。
    x_true_error_um, y_true_error_um : ndarray
        真实误差（线性模型 + 未建模误差），单位 μm。
    x_perturb_um, y_perturb_um : ndarray
        观测误差相对真实误差的偏差（高斯噪声 + 异常扰动），单位 μm。
    is_outlier : ndarray of bool
        异常测量点标记（仅用于诊断与实验统计，不参与参数估计）。
    """

    x_cmd_mm: np.ndarray
    y_cmd_mm: np.ndarray
    delta_t_c: np.ndarray
    x_obs_mm: np.ndarray
    y_obs_mm: np.ndarray
    x_true_mm: np.ndarray
    y_true_mm: np.ndarray
    x_error_um: np.ndarray
    y_error_um: np.ndarray
    x_true_error_um: np.ndarray
    y_true_error_um: np.ndarray
    x_perturb_um: np.ndarray
    y_perturb_um: np.ndarray
    is_outlier: np.ndarray
    noise_std_um: float = 0.0
    outlier_fraction: float = 0.0

    def __post_init__(self) -> None:
        n = np.asarray(self.x_cmd_mm).size
        for name in (
            "y_cmd_mm",
            "delta_t_c",
            "x_obs_mm",
            "y_obs_mm",
            "x_true_mm",
            "y_true_mm",
            "x_error_um",
            "y_error_um",
            "x_true_error_um",
            "y_true_error_um",
            "x_perturb_um",
            "y_perturb_um",
            "is_outlier",
        ):
            if np.asarray(getattr(self, name)).size != n:
                raise ValueError(f"字段 {name} 长度与测量数不一致")
        self.is_outlier = np.asarray(self.is_outlier, dtype=bool)

    @property
    def n_measurements(self) -> int:
        return int(np.asarray(self.x_cmd_mm).size)

    @property
    def n_outliers(self) -> int:
        return int(np.sum(self.is_outlier))

    @property
    def design_matrix(self) -> np.ndarray:
        """标定设计矩阵 X = [1, x, y, ΔT]，形状 (n, 4)。"""
        return np.column_stack(
            [
                np.ones(self.n_measurements),
                np.asarray(self.x_cmd_mm, float),
                np.asarray(self.y_cmd_mm, float),
                np.asarray(self.delta_t_c, float),
            ]
        )

    @property
    def response_matrix(self) -> np.ndarray:
        """响应矩阵 Y = [Δx_measured, Δy_measured]，形状 (n, 2)，单位 μm。"""
        return np.column_stack([self.x_error_um, self.y_error_um])

    @property
    def true_response_matrix(self) -> np.ndarray:
        """真实误差响应 [Δx_true, Δy_true]，形状 (n, 2)，单位 μm。"""
        return np.column_stack([self.x_true_error_um, self.y_true_error_um])

    def conditions(self) -> np.ndarray:
        """测量条件 [x, y, ΔT]，形状 (n, 3)。"""
        return np.column_stack([self.x_cmd_mm, self.y_cmd_mm, self.delta_t_c])

    def summary(self) -> dict[str, object]:
        return {
            "n_measurements": self.n_measurements,
            "n_outliers": self.n_outliers,
            "outlier_fraction_realized": (
                self.n_outliers / self.n_measurements if self.n_measurements else 0.0
            ),
            "noise_std_um": self.noise_std_um,
            "temperature_levels_used": sorted(
                np.unique(np.asarray(self.delta_t_c, float)).tolist()
            ),
            "condition_number": float(np.linalg.cond(self.design_matrix)),
        }


# ---------------------------------------------------------------------------
# 数据生成
# ---------------------------------------------------------------------------
def generate_measurements(
    model: LinearErrorModel,
    x_cmd_mm: object,
    y_cmd_mm: object,
    delta_t_c: object,
    *,
    noise_std_um: float = 0.5,
    outlier_fraction: float = 0.0,
    outlier_min_um: float = 8.0,
    outlier_max_um: float = 30.0,
    rng: np.random.Generator | None = None,
) -> MeasurementData:
    """按测量模型生成合成标定数据。

    Parameters
    ----------
    model : LinearErrorModel
        真实误差模型（可包含未建模误差）。
    x_cmd_mm, y_cmd_mm, delta_t_c :
        测量条件；位置 mm，温度差 °C。
    noise_std_um : float
        每轴独立高斯测量噪声标准差，单位 μm。
    outlier_fraction : float
        异常测量点比例，0~1。
    outlier_min_um, outlier_max_um : float
        异常扰动幅值范围，单位 μm。
    rng : np.random.Generator
        随机数生成器；传入固定种子可复现。
    """
    if noise_std_um < 0:
        raise ValueError("噪声标准差不能为负")
    if not 0.0 <= outlier_fraction <= 1.0:
        raise ValueError("异常点比例必须位于 [0, 1]")
    if outlier_max_um < outlier_min_um:
        raise ValueError("异常值幅值范围上界不能小于下界")
    if rng is None:
        rng = np.random.default_rng(0)

    x, y, dt = _prepare_inputs(x_cmd_mm, y_cmd_mm, delta_t_c)
    n = x.size

    true_error_um = model.true_error_um(x, y, dt)

    gaussian_noise_um = rng.normal(0.0, noise_std_um, size=(n, 2)) if noise_std_um > 0 else np.zeros((n, 2))
    outlier_mask = rng.random(n) < outlier_fraction
    outlier_offset_um = np.zeros((n, 2))
    if np.any(outlier_mask):
        n_out = int(np.sum(outlier_mask))
        magnitudes = rng.uniform(outlier_min_um, outlier_max_um, size=(n_out, 2))
        signs = rng.choice([-1.0, 1.0], size=(n_out, 2))
        outlier_offset_um[outlier_mask] = magnitudes * signs

    perturb_um = gaussian_noise_um + outlier_offset_um
    measured_error_um = true_error_um + perturb_um

    cmd_mm = np.column_stack([x, y])
    true_pos_mm = cmd_mm + UM_TO_MM * true_error_um
    obs_pos_mm = cmd_mm + UM_TO_MM * measured_error_um

    return MeasurementData(
        x_cmd_mm=x,
        y_cmd_mm=y,
        delta_t_c=dt,
        x_obs_mm=obs_pos_mm[:, 0],
        y_obs_mm=obs_pos_mm[:, 1],
        x_true_mm=true_pos_mm[:, 0],
        y_true_mm=true_pos_mm[:, 1],
        x_error_um=measured_error_um[:, 0],
        y_error_um=measured_error_um[:, 1],
        x_true_error_um=true_error_um[:, 0],
        y_true_error_um=true_error_um[:, 1],
        x_perturb_um=perturb_um[:, 0],
        y_perturb_um=perturb_um[:, 1],
        is_outlier=outlier_mask,
        noise_std_um=float(noise_std_um),
        outlier_fraction=float(outlier_fraction),
    )


# ---------------------------------------------------------------------------
# 空间点集
# ---------------------------------------------------------------------------
def make_grid_positions(
    x_range_mm: tuple[float, float],
    y_range_mm: tuple[float, float],
    nx: int,
    ny: int,
) -> np.ndarray:
    """生成规则空间网格点，返回 (nx*ny, 2)，行优先（y 外层、x 内层）。"""
    if nx < 2 or ny < 2:
        raise ValueError("网格每维至少需要 2 个点")
    xmin, xmax = x_range_mm
    ymin, ymax = y_range_mm
    gx, gy = np.meshgrid(
        np.linspace(xmin, xmax, nx), np.linspace(ymin, ymax, ny), indexing="xy"
    )
    return np.column_stack([gx.ravel(), gy.ravel()])


@dataclass
class TargetSet:
    """独立验证/测试目标点集（可含多个温度条件）。

    x_mm, y_mm, delta_t_c 为逐点展开后的数组；若由网格生成，
    nx/ny 记录空间网格维度，顺序为“温度块 × 行优先网格”。
    """

    name: str
    x_mm: np.ndarray
    y_mm: np.ndarray
    delta_t_c: np.ndarray
    nx: int | None = None
    ny: int | None = None

    def __post_init__(self) -> None:
        x = np.asarray(self.x_mm, float).ravel()
        y = np.asarray(self.y_mm, float).ravel()
        dt = np.broadcast_to(np.asarray(self.delta_t_c, float), x.shape).ravel()
        if y.size != x.size or dt.size != x.size:
            raise ValueError("目标点集数组长度不一致")
        self.x_mm, self.y_mm, self.delta_t_c = x, y, dt

    @property
    def n_targets(self) -> int:
        return int(self.x_mm.size)

    @property
    def n_temperatures(self) -> int:
        return int(np.unique(self.delta_t_c).size)

    def positions(self) -> np.ndarray:
        return np.column_stack([self.x_mm, self.y_mm])

    def unique_positions(self) -> np.ndarray:
        return np.unique(self.positions(), axis=0)

    def subset_at_temperature(self, delta_t_c: float, atol: float = 1e-9) -> "TargetSet":
        mask = np.isclose(self.delta_t_c, delta_t_c, atol=atol)
        return TargetSet(
            name=f"{self.name}@dT={delta_t_c:g}",
            x_mm=self.x_mm[mask],
            y_mm=self.y_mm[mask],
            delta_t_c=self.delta_t_c[mask],
            nx=self.nx,
            ny=self.ny,
        )

    def summary(self) -> dict[str, object]:
        return {
            "name": self.name,
            "n_targets": self.n_targets,
            "n_unique_positions": int(self.unique_positions().shape[0]),
            "temperature_levels": sorted(np.unique(self.delta_t_c).tolist()),
        }


def make_target_set(
    stage: StageConfig,
    nx: int,
    ny: int,
    *,
    name: str = "targets",
    margin_mm: float | None = None,
    temperatures_c: Sequence[float] | None = None,
) -> TargetSet:
    """生成包含全部温度水平的网格目标点集。

    默认使用平台允许测量范围（allowed_margin_mm 内缩），因此与标定候选点
    （使用更大的 calibration_margin_mm 内缩）在空间上不重合，便于构造无泄漏
    的验证集与测试集。
    """
    if margin_mm is None:
        margin_mm = stage.allowed_margin_mm
    xr = (margin_mm, stage.size_x_mm - margin_mm)
    yr = (margin_mm, stage.size_y_mm - margin_mm)
    positions = make_grid_positions(xr, yr, nx, ny)
    temps = (
        np.asarray(stage.temperature_levels_c, float)
        if temperatures_c is None
        else np.asarray(temperatures_c, float)
    )
    xs, ys, dts = [], [], []
    for temp in temps:
        xs.append(positions[:, 0])
        ys.append(positions[:, 1])
        dts.append(np.full(positions.shape[0], temp - stage.temperature_reference_c))
    return TargetSet(
        name=name,
        x_mm=np.concatenate(xs),
        y_mm=np.concatenate(ys),
        delta_t_c=np.concatenate(dts),
        nx=nx,
        ny=ny,
    )


def positions_overlap(
    positions_a: np.ndarray, positions_b: np.ndarray, atol: float = 1e-6
) -> bool:
    """判断两组空间点是否存在重合点（用于数据划分泄漏检查）。"""
    a = np.asarray(positions_a, float)
    b = np.asarray(positions_b, float)
    a = np.unique(np.round(a / atol).astype(np.int64), axis=0)
    b = np.unique(np.round(b / atol).astype(np.int64), axis=0)
    # 采用集合交集：规模有限，直接使用结构化比较
    a_view = np.ascontiguousarray(a).view([("x", np.int64), ("y", np.int64)])
    b_view = np.ascontiguousarray(b).view([("x", np.int64), ("y", np.int64)])
    return bool(np.isin(a_view, b_view).any())


def check_positions_within_bounds(
    positions_mm: np.ndarray, stage: StageConfig
) -> np.ndarray:
    """返回每个点是否位于平台允许范围内。"""
    p = np.atleast_2d(np.asarray(positions_mm, float))
    xmin, xmax = stage.allowed_x_range_mm
    ymin, ymax = stage.allowed_y_range_mm
    return (
        (p[:, 0] >= xmin - 1e-9)
        & (p[:, 0] <= xmax + 1e-9)
        & (p[:, 1] >= ymin - 1e-9)
        & (p[:, 1] <= ymax + 1e-9)
    )


# ---------------------------------------------------------------------------
# 真实参数快照（用于独立验证，不参与辨识）
# ---------------------------------------------------------------------------
def save_true_parameters(
    path: str | Path,
    parameters,
    stage: StageConfig,
    mismatch,
    extra: dict | None = None,
) -> Path:
    """把真实仿真参数写入 JSON，供独立验证与结果追溯。"""
    import json

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "truth_note": "以下参数仅用于生成仿真数据与独立验证，辨识算法不可见。",
        "parameters": parameters.to_dict(),
        "parameter_units": dict(
            zip(parameters.PARAMETER_NAMES, parameters.PARAMETER_UNITS)
        ),
        "stage": {
            "size_x_mm": stage.size_x_mm,
            "size_y_mm": stage.size_y_mm,
            "allowed_margin_mm": stage.allowed_margin_mm,
            "calibration_margin_mm": stage.calibration_margin_mm,
            "temperature_reference_c": stage.temperature_reference_c,
            "temperature_levels_c": list(stage.temperature_levels_c),
        },
        "mismatch": {
            "enabled": mismatch.enabled,
            "x2_um_per_mm2": mismatch.x2_um_per_mm2,
            "y2_um_per_mm2": mismatch.y2_um_per_mm2,
            "xy_um_per_mm2": mismatch.xy_um_per_mm2,
            "temp2_um_per_c2": mismatch.temp2_um_per_c2,
        },
        "extra": extra or {},
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
