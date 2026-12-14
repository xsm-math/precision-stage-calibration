"""定位误差补偿：由辨识参数构造仿射逆映射并评价真实定位精度。

四个必须严格区分的量
--------------------
1. **目标位置** target      ：工艺要求的理想位置 p_t (mm)；
2. **补偿后运动指令** command：送给运动平台的位置指令 p_c (mm)；
3. **实际物理位置** actual   ：真实设备执行指令后的位置 p_a (mm)；
4. **带测量噪声的观测位置** observed：测量系统读到的位置 p_o (mm)。

补偿流程
--------
估计出的线性误差模型给出仿射正向映射（平台位置单位 mm）：

    p_actual ≈ Â·p_cmd + ĉ
    Â = I + 1e-3·[[â1, â2], [b̂1, b̂2]]
    ĉ = 1e-3·[â0 + â3·ΔT, b̂0 + b̂3·ΔT]

对目标 p_t 求逆映射得到补偿指令：

    p_cmd = Â^{-1}·(p_t - ĉ)

随后把 p_cmd 送入**真实仿真模型**（可含未建模误差）得到 p_actual，并以
p_actual - p_t 评价补偿效果。绝不能直接用“观测误差减拟合误差”冒充物理补偿。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .error_model import ErrorParameters, LinearErrorModel, UM_TO_MM
from .metrics import error_metrics
from .simulation import TargetSet


# ---------------------------------------------------------------------------
# 仿射映射工具
# ---------------------------------------------------------------------------
def affine_matrix(params: ErrorParameters) -> np.ndarray:
    """由误差参数构造正向仿射矩阵 A（无量纲，2×2）。"""
    a, b = params.a, params.b
    return np.eye(2) + UM_TO_MM * np.array([[a[1], a[2]], [b[1], b[2]]])


def affine_offset_mm(params: ErrorParameters, delta_t_c: object) -> np.ndarray:
    """由误差参数构造仿射平移项 c(ΔT)，单位 mm，形状 (n, 2)。"""
    a, b = params.a, params.b
    dt = np.atleast_1d(np.asarray(delta_t_c, dtype=float)).ravel()
    return UM_TO_MM * np.column_stack([a[0] + a[3] * dt, b[0] + b[3] * dt])


def compensated_commands(
    params: ErrorParameters,
    x_target_mm: object,
    y_target_mm: object,
    delta_t_c: object,
) -> np.ndarray:
    """计算补偿后的运动指令 (n, 2)，单位 mm。

    使用仿射逆变换：p_cmd = A^{-1}·(p_target - c(ΔT))。
    不同温度条件下的 c 不同，按行逐点计算。
    """
    x = np.atleast_1d(np.asarray(x_target_mm, dtype=float)).ravel()
    y = np.atleast_1d(np.asarray(y_target_mm, dtype=float)).ravel()
    if x.size != y.size:
        raise ValueError("目标位置 x 与 y 长度不一致")
    target = np.column_stack([x, y])
    dt = np.broadcast_to(np.asarray(delta_t_c, dtype=float), x.shape).ravel()
    A = affine_matrix(params)
    c = affine_offset_mm(params, dt)
    # 解 A·p_cmd = p_target - c，逐点求解（A 对所有点相同）
    commands = np.linalg.solve(A, (target - c).T).T
    return commands


# ---------------------------------------------------------------------------
# 补偿结果容器
# ---------------------------------------------------------------------------
@dataclass
class CompensationResult:
    """一次补偿实验的完整输入、指令与位置结果。

    所有位置数组单位为 mm，误差数组单位为 μm。
    """

    name: str
    target_x_mm: np.ndarray
    target_y_mm: np.ndarray
    delta_t_c: np.ndarray
    command_x_mm: np.ndarray
    command_y_mm: np.ndarray
    actual_x_mm: np.ndarray
    actual_y_mm: np.ndarray
    observed_x_mm: np.ndarray
    observed_y_mm: np.ndarray
    error_x_um: np.ndarray
    error_y_um: np.ndarray
    radial_error_um: np.ndarray

    @property
    def n_targets(self) -> int:
        return int(self.target_x_mm.size)

    @property
    def command_shift_um(self) -> np.ndarray:
        """补偿指令相对目标位置的偏移（μm），用于直观展示补偿量。"""
        return (
            np.hypot(
                self.command_x_mm - self.target_x_mm,
                self.command_y_mm - self.target_y_mm,
            )
            * 1000.0
        )

    def metrics(self) -> dict[str, object]:
        m = error_metrics(self.error_x_um, self.error_y_um)
        m["name"] = self.name
        m["n_targets"] = self.n_targets
        m["mean_command_shift_um"] = float(np.mean(self.command_shift_um))
        m["max_command_shift_um"] = float(np.max(self.command_shift_um))
        return m

    def at_temperature(self, delta_t_c: float, atol: float = 1e-9) -> "CompensationResult":
        mask = np.isclose(self.delta_t_c, delta_t_c, atol=atol)
        return CompensationResult(
            name=f"{self.name}@dT={delta_t_c:g}",
            target_x_mm=self.target_x_mm[mask],
            target_y_mm=self.target_y_mm[mask],
            delta_t_c=self.delta_t_c[mask],
            command_x_mm=self.command_x_mm[mask],
            command_y_mm=self.command_y_mm[mask],
            actual_x_mm=self.actual_x_mm[mask],
            actual_y_mm=self.actual_y_mm[mask],
            observed_x_mm=self.observed_x_mm[mask],
            observed_y_mm=self.observed_y_mm[mask],
            error_x_um=self.error_x_um[mask],
            error_y_um=self.error_y_um[mask],
            radial_error_um=self.radial_error_um[mask],
        )


# ---------------------------------------------------------------------------
# 仿真执行与评价
# ---------------------------------------------------------------------------
def execute_commands(
    true_model: LinearErrorModel,
    command_x_mm: np.ndarray,
    command_y_mm: np.ndarray,
    delta_t_c: np.ndarray,
    *,
    observation_noise_um: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """用真实仿真模型执行运动指令，返回 (实际位置, 观测位置)，单位 mm。"""
    actual = true_model.command_to_actual_position(
        command_x_mm, command_y_mm, delta_t_c, include_mismatch=True
    )
    if observation_noise_um <= 0:
        observed = actual.copy()
    else:
        if rng is None:
            rng = np.random.default_rng(0)
        noise_mm = rng.normal(0.0, observation_noise_um, size=actual.shape) * UM_TO_MM
        observed = actual + noise_mm
    return actual, observed


def _build_result(
    name: str,
    target_x: np.ndarray,
    target_y: np.ndarray,
    delta_t_c: np.ndarray,
    command_x: np.ndarray,
    command_y: np.ndarray,
    actual: np.ndarray,
    observed: np.ndarray,
) -> CompensationResult:
    error_um = (actual - np.column_stack([target_x, target_y])) * 1000.0
    radial = np.hypot(error_um[:, 0], error_um[:, 1])
    return CompensationResult(
        name=name,
        target_x_mm=np.asarray(target_x, float),
        target_y_mm=np.asarray(target_y, float),
        delta_t_c=np.asarray(delta_t_c, float),
        command_x_mm=command_x,
        command_y_mm=command_y,
        actual_x_mm=actual[:, 0],
        actual_y_mm=actual[:, 1],
        observed_x_mm=observed[:, 0],
        observed_y_mm=observed[:, 1],
        error_x_um=error_um[:, 0],
        error_y_um=error_um[:, 1],
        radial_error_um=radial,
    )


def evaluate_compensation(
    true_model: LinearErrorModel,
    estimated_params: ErrorParameters,
    targets: TargetSet,
    *,
    name: str = "compensated",
    observation_noise_um: float = 0.0,
    rng: np.random.Generator | None = None,
) -> CompensationResult:
    """按“目标 → 补偿指令 → 真实位置”的完整链路评价补偿效果。

    注意：评价误差使用**实际物理位置**减目标位置，观测噪声只写入
    observed_x/y_mm，不参与定位精度指标计算。
    """
    commands = compensated_commands(
        estimated_params, targets.x_mm, targets.y_mm, targets.delta_t_c
    )
    actual, observed = execute_commands(
        true_model,
        commands[:, 0],
        commands[:, 1],
        targets.delta_t_c,
        observation_noise_um=observation_noise_um,
        rng=rng,
    )
    return _build_result(
        name,
        targets.x_mm,
        targets.y_mm,
        targets.delta_t_c,
        commands[:, 0],
        commands[:, 1],
        actual,
        observed,
    )


def evaluate_without_compensation(
    true_model: LinearErrorModel,
    targets: TargetSet,
    *,
    name: str = "uncompensated",
    observation_noise_um: float = 0.0,
    rng: np.random.Generator | None = None,
) -> CompensationResult:
    """不补偿：直接把目标位置作为运动指令，评价真实定位误差。"""
    target_x = targets.x_mm
    target_y = targets.y_mm
    actual, observed = execute_commands(
        true_model,
        target_x,
        target_y,
        targets.delta_t_c,
        observation_noise_um=observation_noise_um,
        rng=rng,
    )
    return _build_result(
        name,
        target_x,
        target_y,
        targets.delta_t_c,
        target_x.copy(),
        targets.y_mm.copy(),
        actual,
        observed,
    )


def compensation_metrics_by_temperature(
    result: CompensationResult,
) -> list[dict[str, object]]:
    """按温度水平拆分补偿指标，便于分析热漂移补偿效果。"""
    rows: list[dict[str, object]] = []
    for dt in np.unique(result.delta_t_c):
        sub = result.at_temperature(float(dt))
        row = sub.metrics()
        row["delta_t_c"] = float(dt)
        rows.append(row)
    return rows
