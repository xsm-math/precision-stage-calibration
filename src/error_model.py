"""运动平台几何误差参数化模型。

本模块把工程上的定位偏差抽象成可辨识的线性模型：

    Δx = a0 + a1·x + a2·y + a3·ΔT          (单位: μm)
    Δy = b0 + b1·x + b2·y + b3·ΔT          (单位: μm)

其中平台指令位置 x、y 使用 mm，温度差 ΔT = T - T_ref 使用 °C。
系数单位必须与位置/温度单位严格匹配：

    a0, b0 : μm            —— 零点偏移
    a1, b2 : μm/mm         —— 比例（尺度）误差
    a2, b1 : μm/mm         —— 轴间耦合误差
    a3, b3 : μm/°C         —— 线性温度漂移系数

真实物理位置（mm）为：

    x_actual = x_cmd + Δx(x_cmd, y_cmd, ΔT) / 1000
    y_actual = y_cmd + Δy(x_cmd, y_cmd, ΔT) / 1000

这是一个仿射映射 p_actual = A·p_cmd + c，其中 A = I + 1e-3·[[a1,a2],[b1,b2]]，
c = 1e-3·[a0 + a3ΔT, b0 + b3ΔT]。补偿模块正是利用该仿射结构的逆映射求
补偿后的运动指令。

说明：本模块的模型是工程误差的一阶线性化近似，真实设备还存在高阶几何误差、
动态误差、热场时空分布等，详见 docs/mathematical_model.md 的假设说明。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# 单位转换常量与函数
# ---------------------------------------------------------------------------
MM_TO_UM: float = 1000.0
UM_TO_MM: float = 1.0 / 1000.0


def mm_to_um(value: object) -> np.ndarray:
    """把 mm 数值转换为 μm（返回 float 数组）。"""
    return np.asarray(value, dtype=float) * MM_TO_UM


def um_to_mm(value: object) -> np.ndarray:
    """把 μm 数值转换为 mm（返回 float 数组）。"""
    return np.asarray(value, dtype=float) * UM_TO_MM


def _prepare_inputs(
    x_mm: object, y_mm: object, delta_t_c: object
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """把输入整理为等长一维 float 数组；delta_T 允许标量广播。"""
    x = np.atleast_1d(np.asarray(x_mm, dtype=float)).ravel()
    y = np.atleast_1d(np.asarray(y_mm, dtype=float)).ravel()
    if x.size != y.size:
        raise ValueError(f"x 与 y 长度不一致: {x.size} vs {y.size}")
    dt = np.broadcast_to(np.asarray(delta_t_c, dtype=float), x.shape).ravel()
    return x, y, dt


# ---------------------------------------------------------------------------
# 误差参数
# ---------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class ErrorParameters:
    """二维平台的一阶误差参数。

    Attributes
    ----------
    a : ndarray shape (4,)
        Δx 的 4 个系数 [a0, a1, a2, a3]。
    b : ndarray shape (4,)
        Δy 的 4 个系数 [b0, b1, b2, b3]。
    """

    a: np.ndarray
    b: np.ndarray

    PARAMETER_NAMES: ClassVar[tuple[str, ...]] = (
        "a0",
        "a1",
        "a2",
        "a3",
        "b0",
        "b1",
        "b2",
        "b3",
    )
    PARAMETER_UNITS: ClassVar[tuple[str, ...]] = (
        "μm",
        "μm/mm",
        "μm/mm",
        "μm/°C",
        "μm",
        "μm/mm",
        "μm/mm",
        "μm/°C",
    )
    PARAMETER_DESCRIPTIONS: ClassVar[tuple[str, ...]] = (
        "x 零点偏移",
        "x 比例误差",
        "x 受 y 的轴间耦合",
        "x 温度漂移",
        "y 零点偏移",
        "y 受 x 的轴间耦合",
        "y 比例误差",
        "y 温度漂移",
    )

    def __post_init__(self) -> None:
        a = np.asarray(self.a, dtype=float).ravel()
        b = np.asarray(self.b, dtype=float).ravel()
        if a.size != 4 or b.size != 4:
            raise ValueError(f"a 与 b 必须各含 4 个系数，当前为 {a.size} 与 {b.size}")
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            raise ValueError("误差参数必须为有限数值")
        object.__setattr__(self, "a", a.copy())
        object.__setattr__(self, "b", b.copy())

    # ---- 构造与导出 -------------------------------------------------------
    @classmethod
    def from_lists(cls, a: Sequence[float], b: Sequence[float]) -> "ErrorParameters":
        return cls(a=np.asarray(a, dtype=float), b=np.asarray(b, dtype=float))

    @classmethod
    def from_flat(cls, flat: Sequence[float]) -> "ErrorParameters":
        """由 8 维向量 [a0..a3, b0..b3] 构造参数。"""
        v = np.asarray(flat, dtype=float).ravel()
        if v.size != 8:
            raise ValueError(f"参数向量长度必须为 8，当前为 {v.size}")
        return cls(a=v[:4], b=v[4:])

    @classmethod
    def from_matrix(cls, matrix: np.ndarray) -> "ErrorParameters":
        """由 2×4 系数矩阵构造参数（第一行 Δx，第二行 Δy）。"""
        m = np.asarray(matrix, dtype=float)
        if m.shape != (2, 4):
            raise ValueError(f"系数矩阵形状必须为 (2, 4)，当前为 {m.shape}")
        return cls(a=m[0], b=m[1])

    @classmethod
    def zeros(cls) -> "ErrorParameters":
        return cls(a=np.zeros(4), b=np.zeros(4))

    def to_flat(self) -> np.ndarray:
        return np.concatenate([self.a, self.b])

    def as_matrix(self) -> np.ndarray:
        """返回 2×4 系数矩阵 [[a0..a3], [b0..b3]]。"""
        return np.vstack([self.a, self.b])

    def to_dict(self) -> dict[str, list[float]]:
        return {"a": self.a.tolist(), "b": self.b.tolist()}

    @classmethod
    def from_dict(cls, data: dict[str, Sequence[float]]) -> "ErrorParameters":
        return cls(a=np.asarray(data["a"], float), b=np.asarray(data["b"], float))

    def parameter_table(self) -> list[dict[str, object]]:
        """生成便于写入 CSV / Markdown 的参数说明表。"""
        rows: list[dict[str, object]] = []
        for name, unit, desc, value in zip(
            self.PARAMETER_NAMES,
            self.PARAMETER_UNITS,
            self.PARAMETER_DESCRIPTIONS,
            self.to_flat(),
        ):
            rows.append(
                {"参数": name, "含义": desc, "单位": unit, "数值": float(value)}
            )
        return rows


# ---------------------------------------------------------------------------
# 平台配置
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StageConfig:
    """平台几何尺寸、允许测量范围与温度条件。"""

    size_x_mm: float = 200.0
    size_y_mm: float = 150.0
    allowed_margin_mm: float = 5.0
    calibration_margin_mm: float = 15.0
    temperature_reference_c: float = 20.0
    temperature_levels_c: tuple[float, ...] = (20.0, 22.5, 25.0)

    def __post_init__(self) -> None:
        if self.size_x_mm <= 0 or self.size_y_mm <= 0:
            raise ValueError("平台尺寸必须为正")
        if self.allowed_margin_mm < 0:
            raise ValueError("允许范围边距不能为负")
        levels = tuple(float(t) for t in self.temperature_levels_c)
        if len(levels) < 1:
            raise ValueError("至少需要一个温度水平")
        if len(set(levels)) != len(levels):
            raise ValueError("温度水平不能重复")
        if self.calibration_margin_mm < self.allowed_margin_mm:
            raise ValueError("标定候选网格边距不能小于允许测量边距")
        object.__setattr__(self, "temperature_levels_c", levels)

    @property
    def delta_t_levels_c(self) -> np.ndarray:
        """各温度水平相对参考温度的差值 ΔT（°C）。"""
        return np.asarray(self.temperature_levels_c, float) - self.temperature_reference_c

    @property
    def allowed_x_range_mm(self) -> tuple[float, float]:
        return (self.allowed_margin_mm, self.size_x_mm - self.allowed_margin_mm)

    @property
    def allowed_y_range_mm(self) -> tuple[float, float]:
        return (self.allowed_margin_mm, self.size_y_mm - self.allowed_margin_mm)

    @property
    def calibration_x_range_mm(self) -> tuple[float, float]:
        return (self.calibration_margin_mm, self.size_x_mm - self.calibration_margin_mm)

    @property
    def calibration_y_range_mm(self) -> tuple[float, float]:
        return (self.calibration_margin_mm, self.size_y_mm - self.calibration_margin_mm)

    @property
    def temperature_span_c(self) -> float:
        return float(max(self.temperature_levels_c) - min(self.temperature_levels_c))


# ---------------------------------------------------------------------------
# 未建模误差（模型失配）
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelMismatch:
    """真实模型中的轻微二阶非线性 / 未建模热漂移。

    仅在“模型失配实验”中启用，用于说明线性误差模型的适用范围。
    系数单位分别为 μm/mm²、μm/°C²。
    """

    enabled: bool = False
    x2_um_per_mm2: float = 0.0
    y2_um_per_mm2: float = 0.0
    xy_um_per_mm2: float = 0.0
    temp2_um_per_c2: float = 0.0

    def error_um(self, x_mm: np.ndarray, y_mm: np.ndarray, delta_t_c: np.ndarray) -> np.ndarray:
        """返回未建模误差 (n, 2)，单位 μm。"""
        x = np.asarray(x_mm, float).ravel()
        y = np.asarray(y_mm, float).ravel()
        dt = np.asarray(delta_t_c, float).ravel()
        n = x.size
        if not self.enabled:
            return np.zeros((n, 2), dtype=float)
        ex = self.x2_um_per_mm2 * x**2 + self.xy_um_per_mm2 * x * y
        ey = self.y2_um_per_mm2 * y**2 + self.temp2_um_per_c2 * dt**2
        return np.column_stack([ex, ey])


# ---------------------------------------------------------------------------
# 线性误差模型（真实数据生成 / 辨识共用）
# ---------------------------------------------------------------------------
class LinearErrorModel:
    """参数化二维误差模型。

    Parameters
    ----------
    parameters : ErrorParameters
        误差系数（真实或估计）。
    stage : StageConfig
        平台尺寸与温度配置。
    mismatch : ModelMismatch | None
        可选未建模误差项。辨识算法只使用线性部分，失配项只出现在“真实设备”侧。
    """

    def __init__(
        self,
        parameters: ErrorParameters,
        stage: StageConfig,
        mismatch: ModelMismatch | None = None,
    ) -> None:
        self.parameters = parameters
        self.stage = stage
        self.mismatch = mismatch if mismatch is not None else ModelMismatch()

    # ---- 误差 ------------------------------------------------------------
    def linear_error_um(
        self,
        x_mm: object,
        y_mm: object,
        delta_t_c: object = 0.0,
    ) -> np.ndarray:
        """线性误差模型输出 (n, 2)，单位 μm。"""
        x, y, dt = _prepare_inputs(x_mm, y_mm, delta_t_c)
        a = self.parameters.a
        b = self.parameters.b
        ex = a[0] + a[1] * x + a[2] * y + a[3] * dt
        ey = b[0] + b[1] * x + b[2] * y + b[3] * dt
        return np.column_stack([ex, ey])

    def unmodeled_error_um(
        self,
        x_mm: object,
        y_mm: object,
        delta_t_c: object = 0.0,
    ) -> np.ndarray:
        x, y, dt = _prepare_inputs(x_mm, y_mm, delta_t_c)
        return self.mismatch.error_um(x, y, dt)

    def true_error_um(
        self,
        x_mm: object,
        y_mm: object,
        delta_t_c: object = 0.0,
    ) -> np.ndarray:
        """真实总误差 = 线性误差 + 未建模误差 (n, 2)，单位 μm。"""
        return self.linear_error_um(x_mm, y_mm, delta_t_c) + self.unmodeled_error_um(
            x_mm, y_mm, delta_t_c
        )

    # ---- 设计矩阵 --------------------------------------------------------
    def design_matrix(
        self,
        x_mm: object,
        y_mm: object,
        delta_t_c: object = 0.0,
    ) -> np.ndarray:
        """构造标定设计矩阵 X = [1, x, y, ΔT]，形状 (n, 4)。

        列顺序与 ErrorParameters 的 a / b 系数顺序一致。
        """
        x, y, dt = _prepare_inputs(x_mm, y_mm, delta_t_c)
        return np.column_stack([np.ones_like(x), x, y, dt])

    # ---- 仿射映射 --------------------------------------------------------
    def affine_map(self, delta_t_c: object = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """返回仿射映射 p_actual = A·p_cmd + c 的 (A, c)。

        平台位置单位为 mm；A 无量纲，c 单位为 mm。
        """
        a, b = self.parameters.a, self.parameters.b
        A = np.eye(2) + UM_TO_MM * np.array([[a[1], a[2]], [b[1], b[2]]])
        dt = np.atleast_1d(np.asarray(delta_t_c, float)).ravel()
        c = UM_TO_MM * np.column_stack(
            [a[0] + a[3] * dt, b[0] + b[3] * dt]
        )
        if c.shape[0] == 1 and np.asarray(delta_t_c).size > 1:
            c = np.repeat(c, np.asarray(delta_t_c).size, axis=0)
        return A, c

    def command_to_actual_position(
        self,
        x_cmd_mm: object,
        y_cmd_mm: object,
        delta_t_c: object = 0.0,
        *,
        include_mismatch: bool = True,
    ) -> np.ndarray:
        """执行运动指令后的真实物理位置 (n, 2)，单位 mm。"""
        x, y, dt = _prepare_inputs(x_cmd_mm, y_cmd_mm, delta_t_c)
        err_um = (
            self.true_error_um(x, y, dt)
            if include_mismatch
            else self.linear_error_um(x, y, dt)
        )
        return np.column_stack([x, y]) + UM_TO_MM * err_um

    def parameter_units_frame(self) -> list[dict[str, object]]:
        return self.parameters.parameter_table()
