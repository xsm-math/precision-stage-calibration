"""实验公共基础设施：配置、世界构建、数据划分、拟合与结果落盘。

本模块把各实验脚本共用的流程集中起来，保证：
* 标定集 / 方案验证集 / 最终测试集严格分离；
* 所有实验共享同一真实模型与同一方案生成逻辑；
* 原始逐种子结果、汇总统计（均值 / 标准差 / 95% CI）、图表可复现；
* 随机种子显式记录，不允许按结果挑种子。
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import yaml

from src import visualization
from src.calibration_design import (
    CalibrationScheme,
    CandidatePool,
    DesignConstraints,
    build_scheme,
    greedy_condition_scheme,
    make_candidate_pool,
    random_scheme,
    uniform_scheme,
)
from src.compensation import (
    CompensationResult,
    evaluate_compensation,
    evaluate_without_compensation,
)
from src.error_model import (
    ErrorParameters,
    LinearErrorModel,
    ModelMismatch,
    StageConfig,
)
from src.least_squares import FitResult, fit_ols, fit_svd
from src.metrics import (
    error_metrics,
    parameter_error_metrics,
    summarize_dataframe,
)
from src.pareto import (
    choose_weighted_compromise,
    non_dominated_mask,
    non_dominated_sort,
)
from src.robust_estimation import fit_huber_irls
from src.simulation import (
    MeasurementData,
    TargetSet,
    generate_measurements,
    make_target_set,
    positions_overlap,
    save_true_parameters,
)

# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
RAW_DIR = RESULTS_DIR / "raw"
LOGS_DIR = RESULTS_DIR / "logs"


def ensure_directories() -> None:
    for directory in (FIGURES_DIR, TABLES_DIR, RAW_DIR, LOGS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 配置与日志
# ---------------------------------------------------------------------------
def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """读取 YAML 配置并做基本校验。"""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("配置文件格式错误")
    for key in ("stage", "true_parameters", "calibration", "experiments"):
        if key not in config:
            raise KeyError(f"配置缺少必需段: {key}")
    return config


def get_config_value(config: dict, dotted_key: str, default: Any = None) -> Any:
    """按 'a.b.c' 形式读取嵌套配置。"""
    node: Any = config
    for part in dotted_key.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def setup_logging(name: str) -> logging.Logger:
    """配置同时输出到控制台与 results/logs/<name>.log 的日志器。"""
    ensure_directories()
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S"
        )
        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(formatter)
        logger.addHandler(console)
        file_handler = logging.FileHandler(
            LOGS_DIR / f"{name}.log", mode="w", encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger


def configure_plotting() -> str:
    ensure_directories()
    return visualization.configure_matplotlib()


# ---------------------------------------------------------------------------
# 世界（真实模型 + 数据划分）
# ---------------------------------------------------------------------------
@dataclass
class World:
    """实验世界：真实参数、仿真模型、候选池、验证集与测试集。"""

    config: dict[str, Any]
    stage: StageConfig
    truth: ErrorParameters
    true_model: LinearErrorModel
    pool: CandidatePool
    validation_targets: TargetSet
    test_targets: TargetSet
    constraints: DesignConstraints
    seeds: list[int]
    mismatch_enabled: bool
    mismatch: ModelMismatch

    def info(self) -> dict[str, Any]:
        return {
            "stage_size_mm": [self.stage.size_x_mm, self.stage.size_y_mm],
            "temperature_levels_c": list(self.stage.temperature_levels_c),
            "true_parameters": self.truth.to_dict(),
            "mismatch_enabled": self.mismatch_enabled,
            "candidate_pool": self.pool.summary(),
            "validation_targets": self.validation_targets.summary(),
            "test_targets": self.test_targets.summary(),
            "seeds": self.seeds,
        }


def build_world(
    config: dict[str, Any],
    *,
    mismatch_enabled: bool | None = None,
) -> World:
    """由配置构建真值模型、候选池与独立验证/测试集。"""
    stage_cfg = config["stage"]
    stage = StageConfig(
        size_x_mm=float(stage_cfg["size_x_mm"]),
        size_y_mm=float(stage_cfg["size_y_mm"]),
        allowed_margin_mm=float(stage_cfg.get("allowed_margin_mm", 5.0)),
        calibration_margin_mm=float(stage_cfg.get("calibration_margin_mm", 15.0)),
        temperature_reference_c=float(stage_cfg["temperature_reference_c"]),
        temperature_levels_c=tuple(float(t) for t in stage_cfg["temperature_levels_c"]),
    )
    truth = ErrorParameters.from_lists(
        config["true_parameters"]["a"], config["true_parameters"]["b"]
    )
    mismatch_cfg = config["true_parameters"].get("mismatch", {})
    enabled = bool(mismatch_cfg.get("enabled", False)) if mismatch_enabled is None else bool(mismatch_enabled)
    mismatch = ModelMismatch(
        enabled=enabled,
        x2_um_per_mm2=float(mismatch_cfg.get("x2_um_per_mm2", 0.0)),
        y2_um_per_mm2=float(mismatch_cfg.get("y2_um_per_mm2", 0.0)),
        xy_um_per_mm2=float(mismatch_cfg.get("xy_um_per_mm2", 0.0)),
        temp2_um_per_c2=float(mismatch_cfg.get("temp2_um_per_c2", 0.0)),
    )
    true_model = LinearErrorModel(truth, stage, mismatch)

    nx, ny = config["calibration"]["candidate_grid"]
    pool = make_candidate_pool(stage, int(nx), int(ny))
    validation_targets = make_target_set(
        stage,
        int(config["validation"]["target_grid"][0]),
        int(config["validation"]["target_grid"][1]),
        name="validation",
        margin_mm=stage.allowed_margin_mm,
    )
    test_margin = float(config.get("test", {}).get("margin_mm", stage.allowed_margin_mm + 3.0))
    test_targets = make_target_set(
        stage,
        int(config["test"]["target_grid"][0]),
        int(config["test"]["target_grid"][1]),
        name="test",
        margin_mm=test_margin,
    )

    calibration = config["calibration"]
    constraints = DesignConstraints(
        min_measurements=int(calibration["min_measurements"]),
        max_measurements=int(calibration["max_measurements"]),
        min_temperature_levels=int(calibration["min_temperature_levels"]),
        min_measurements_per_temperature=int(
            calibration["min_measurements_per_temperature"]
        ),
        min_temperature_span_c=float(calibration["min_temperature_span_c"]),
    )

    _assert_no_leakage(pool, validation_targets, test_targets)
    seeds = list(range(int(config["experiments"]["seeds"])))
    return World(
        config=config,
        stage=stage,
        truth=truth,
        true_model=true_model,
        pool=pool,
        validation_targets=validation_targets,
        test_targets=test_targets,
        constraints=constraints,
        seeds=seeds,
        mismatch_enabled=enabled,
        mismatch=mismatch,
    )


def _assert_no_leakage(
    pool: CandidatePool, validation: TargetSet, test: TargetSet
) -> None:
    """检查标定候选、验证与测试空间位置无重合（防止数据泄漏）。"""
    pool_positions = np.column_stack([pool.positions_x_mm, pool.positions_y_mm])
    val_positions = validation.unique_positions()
    test_positions = test.unique_positions()
    if positions_overlap(pool_positions, val_positions):
        raise AssertionError("验证集空间位置与标定候选池重合，存在数据泄漏")
    if positions_overlap(pool_positions, test_positions):
        raise AssertionError("测试集空间位置与标定候选池重合，存在数据泄漏")
    if positions_overlap(val_positions, test_positions):
        raise AssertionError("验证集与测试集空间位置重合")


def save_world_truth(world: World, *, filename: str = "true_parameters.json") -> Path:
    """保存真值与划分信息（每次实验前调用，内容覆盖但可追溯）。"""
    ensure_directories()
    return save_true_parameters(
        RAW_DIR / filename,
        world.truth,
        world.stage,
        world.mismatch,
        extra={
            "seeds": world.seeds,
            "validation_targets": world.validation_targets.summary(),
            "test_targets": world.test_targets.summary(),
            "candidate_pool": world.pool.summary(),
            "note": "仿真真值，仅用于生成数据与独立评价。",
        },
    )


# ---------------------------------------------------------------------------
# 标定数据生成与拟合
# ---------------------------------------------------------------------------
def make_calibration_data(
    world: World,
    scheme: CalibrationScheme,
    seed: int,
    *,
    noise_std_um: float | None = None,
    outlier_fraction: float | None = None,
) -> MeasurementData:
    """按方案与随机种子生成一组标定测量数据。"""
    calibration_cfg = world.config["calibration"]
    noise = (
        float(calibration_cfg["noise_std_um"])
        if noise_std_um is None
        else float(noise_std_um)
    )
    outlier = (
        float(calibration_cfg["outlier_fraction"])
        if outlier_fraction is None
        else float(outlier_fraction)
    )
    rng = np.random.default_rng(seed)
    return generate_measurements(
        world.true_model,
        scheme.x_mm,
        scheme.y_mm,
        scheme.delta_t_c,
        noise_std_um=noise,
        outlier_fraction=outlier,
        outlier_min_um=float(calibration_cfg.get("outlier_min_um", 8.0)),
        outlier_max_um=float(calibration_cfg.get("outlier_max_um", 30.0)),
        rng=rng,
    )


def fit_calibration_data(
    world: World,
    data: MeasurementData,
    method: str,
) -> FitResult:
    """对一组标定数据执行 OLS / SVD / Huber 参数辨识。"""
    robust_cfg = world.config["robust"]
    X = data.design_matrix
    Y = data.response_matrix
    key = method.upper()
    if key == "OLS":
        return fit_ols(X, Y)
    if key == "SVD":
        return fit_svd(X, Y)
    if key == "HUBER":
        return fit_huber_irls(
            X,
            Y,
            delta=float(robust_cfg["huber_delta"]),
            max_iter=int(robust_cfg["max_iter"]),
            tol=float(robust_cfg["tol"]),
        )
    raise ValueError(f"未支持的辨识方法: {method}")


def fit_and_evaluate(
    world: World,
    scheme: CalibrationScheme,
    seed: int,
    method: str,
    targets: TargetSet,
    *,
    eval_seed: int,
    noise_std_um: float | None = None,
    outlier_fraction: float | None = None,
    observation_noise_um: float | None = None,
    extra_meta: dict | None = None,
) -> tuple[dict[str, Any], FitResult, MeasurementData, CompensationResult]:
    """一站式“生成标定数据 → 参数辨识 → 补偿 → 测试集评价”。"""
    data = make_calibration_data(
        world,
        scheme,
        seed,
        noise_std_um=noise_std_um,
        outlier_fraction=outlier_fraction,
    )
    fit = fit_calibration_data(world, data, method)
    obs_noise = (
        float(world.config["test"].get("observation_noise_um", 0.0))
        if observation_noise_um is None
        else float(observation_noise_um)
    )
    result = evaluate_compensation(
        world.true_model,
        fit.params,
        targets,
        name=f"{method}@{scheme.name}",
        observation_noise_um=obs_noise,
        rng=np.random.default_rng(eval_seed),
    )
    row = evaluation_row(
        world,
        result,
        fit=fit,
        data=data,
        scheme=scheme,
        method=method,
        seed=seed,
        extra_meta=extra_meta,
    )
    return row, fit, data, result


def evaluation_row(
    world: World,
    result: CompensationResult,
    *,
    fit: FitResult | None,
    data: MeasurementData | None,
    scheme: CalibrationScheme | None,
    method: str,
    seed: int,
    extra_meta: dict | None = None,
) -> dict[str, Any]:
    """把一次补偿评价整理为逐种子原始结果行。"""
    row: dict[str, Any] = {
        "seed": int(seed),
        "method": method,
        "scheme_name": scheme.name if scheme is not None else "",
        "n_measurements": scheme.n_measurements if scheme is not None else 0,
        "condition_number": scheme.condition_number if scheme is not None else np.nan,
        "condition_number_normalized": (
            scheme.condition_number_normalized if scheme is not None else np.nan
        ),
        "design_rank": scheme.rank if scheme is not None else np.nan,
        "scheme_valid": bool(scheme.valid) if scheme is not None else False,
        "n_outliers": data.n_outliers if data is not None else 0,
        "realized_outlier_fraction": (
            data.n_outliers / data.n_measurements if data is not None and data.n_measurements else 0.0
        ),
        "noise_std_um": data.noise_std_um if data is not None else np.nan,
    }
    if fit is not None:
        row.update(parameter_error_metrics(fit.params, world.truth))
        row["fit_method"] = fit.method
        row["fit_residual_norm_um"] = fit.residual_norm()
        if method.upper() == "HUBER":
            row["huber_iterations"] = fit.extra.get("n_iterations", np.nan)
            row["huber_converged"] = fit.extra.get("converged", np.nan)
            row["huber_scale_um"] = fit.extra.get("scale_um", np.nan)
            row["huber_downweighted_equations"] = fit.extra.get(
                "n_downweighted_equations", np.nan
            )
    else:
        row["param_relative_error"] = np.nan
        row["param_max_abs_error"] = np.nan
        row["param_l2_abs_error"] = np.nan
        row["fit_method"] = "none"
        row["fit_residual_norm_um"] = np.nan
    row.update(result.metrics())
    ref = result.at_temperature(0.0)
    row["rmse_ref_um"] = ref.metrics()["rmse_um"]
    row["max_ref_um"] = ref.metrics()["max_um"]
    if extra_meta:
        row.update(extra_meta)
    return row


def uncompensated_row(
    world: World,
    targets: TargetSet,
    *,
    seed: int,
    eval_seed: int,
    extra_meta: dict | None = None,
) -> tuple[dict[str, Any], CompensationResult]:
    """不补偿对照组：目标位置直接作为指令。"""
    obs_noise = float(world.config["test"].get("observation_noise_um", 0.0))
    result = evaluate_without_compensation(
        world.true_model,
        targets,
        name="uncompensated",
        observation_noise_um=obs_noise,
        rng=np.random.default_rng(eval_seed),
    )
    row = evaluation_row(
        world,
        result,
        fit=None,
        data=None,
        scheme=None,
        method="None",
        seed=seed,
        extra_meta=extra_meta,
    )
    return row, result


# ---------------------------------------------------------------------------
# 方案目标函数（f1 验证集补偿 RMSE）
# ---------------------------------------------------------------------------
def validation_rmse_for_scheme(
    world: World,
    scheme: CalibrationScheme,
    *,
    fit_method: str = "OLS",
    n_seeds: int | None = None,
    seed_base: int | None = None,
) -> tuple[float, float]:
    """在方案验证集上评价补偿 RMSE，返回 (均值, 标准差)。

    每个验证种子独立生成标定噪声/异常数据并辨识参数，再在验证目标点上
    用真实模型执行补偿指令。验证目标点与测试目标点、标定候选点均不重合。
    """
    exp_cfg = world.config["experiments"]
    n = int(exp_cfg["validation_seeds"] if n_seeds is None else n_seeds)
    base = int(exp_cfg["validation_seed_base"] if seed_base is None else seed_base)
    val_noise = float(world.config["validation"].get("noise_std_um", 0.5))
    val_outlier = float(world.config["validation"].get("outlier_fraction", 0.05))
    rmse_values: list[float] = []
    for k in range(n):
        seed = base + k
        data = make_calibration_data(
            world,
            scheme,
            seed,
            noise_std_um=val_noise,
            outlier_fraction=val_outlier,
        )
        fit = fit_calibration_data(world, data, fit_method)
        result = evaluate_compensation(
            world.true_model,
            fit.params,
            world.validation_targets,
            name=f"validation_{scheme.name}",
            observation_noise_um=0.0,
        )
        rmse_values.append(result.metrics()["rmse_um"])
    return float(np.mean(rmse_values)), float(np.std(rmse_values, ddof=1)) if n > 1 else 0.0


def evaluate_scheme_objectives(
    world: World,
    schemes: Sequence[CalibrationScheme],
    *,
    fit_method: str = "OLS",
) -> pd.DataFrame:
    """计算所有候选方案的三目标值 f1、f2、f3。"""
    rows: list[dict[str, Any]] = []
    for scheme in schemes:
        f1_mean, f1_std = validation_rmse_for_scheme(world, scheme, fit_method=fit_method)
        rows.append(
            {
                "scheme": scheme.name,
                "generator": scheme.metadata.get("generator", "unknown"),
                "n_measurements": scheme.n_measurements,
                "f1_validation_rmse_um": f1_mean,
                "f1_validation_rmse_std_um": f1_std,
                "f2_n_measurements": scheme.n_measurements,
                "f3_condition_number_normalized": scheme.condition_number_normalized,
                "rank": scheme.rank,
                "valid": scheme.valid,
                "indices": json.dumps(scheme.indices.tolist()),
            }
        )
    return pd.DataFrame(rows)


def select_pareto_compromise(
    world: World,
    schemes: Sequence[CalibrationScheme],
    objectives_df: pd.DataFrame,
    *,
    weights: Sequence[float] | None = None,
) -> dict[str, Any]:
    """在候选方案中做非支配筛选，并按加权和选择折中方案。"""
    if objectives_df.empty:
        raise ValueError("没有候选方案可用于 Pareto 选择")
    matrix = objectives_df[
        ["f1_validation_rmse_um", "f2_n_measurements", "f3_condition_number_normalized"]
    ].to_numpy(dtype=float)
    front_mask = non_dominated_mask(matrix)
    ranks = non_dominated_sort(matrix)
    weight_vector = np.asarray(
        weights if weights is not None else world.config["experiments"]["pareto_weights"],
        dtype=float,
    )
    front_indices_local = np.flatnonzero(front_mask)
    decision = choose_weighted_compromise(
        matrix[front_indices_local],
        weight_vector,
        candidate_indices=front_indices_local,
    )
    chosen_global = int(front_indices_local[decision.chosen_index])
    objectives_df = objectives_df.copy()
    objectives_df["on_candidate_front"] = front_mask
    objectives_df["pareto_rank"] = ranks
    return {
        "objectives": objectives_df,
        "front_mask": front_mask,
        "ranks": ranks,
        "weights": weight_vector,
        "decision": decision,
        "chosen_index": chosen_global,
        "chosen_scheme": schemes[chosen_global],
        "chosen_row": objectives_df.iloc[chosen_global].to_dict(),
    }


def generate_candidate_schemes(
    world: World,
    budgets: Sequence[int],
    *,
    random_per_budget: int | None = None,
    scheme_seed: int | None = None,
) -> list[CalibrationScheme]:
    """对每个预算生成随机 / 均匀 / 贪心条件数三类候选方案。"""
    exp_cfg = world.config["experiments"]
    n_random = int(
        exp_cfg.get("random_schemes_per_budget", 6)
        if random_per_budget is None
        else random_per_budget
    )
    base_seed = int(exp_cfg["scheme_rng_seed"] if scheme_seed is None else scheme_seed)
    constraints = world.constraints
    schemes: list[CalibrationScheme] = []
    for budget in budgets:
        budget = int(budget)
        schemes.append(
            uniform_scheme(world.pool, budget, constraints, name=f"uniform_n{budget}")
        )
        schemes.append(
            greedy_condition_scheme(
                world.pool, budget, constraints, name=f"greedy_cond_n{budget}"
            )
        )
        for k in range(n_random):
            rng = np.random.default_rng(base_seed + budget * 1000 + k)
            scheme = random_scheme(
                world.pool,
                budget,
                constraints,
                rng,
                name=f"random_n{budget}_r{k:02d}",
            )
            scheme.metadata["candidate_seed"] = base_seed + budget * 1000 + k
            schemes.append(scheme)
    # 过滤不满足约束的候选（例如意外的秩亏）
    return [s for s in schemes if s.valid]


def select_budget_compromise(
    world: World, scheme_pool: Sequence[CalibrationScheme], budget: int
) -> tuple[CalibrationScheme, dict[str, Any]]:
    """固定预算下按 f1/f3 两目标做非支配筛选与加权折中。

    用于实验四“优化后布局”的构造；固定 n 时 f2 不参与比较。
    """
    candidates = [s for s in scheme_pool if s.n_measurements == budget]
    if not candidates:
        raise ValueError(f"没有预算为 {budget} 的候选方案")
    objectives = np.array(
        [
            [
                validation_rmse_for_scheme(world, s)[0],
                s.condition_number_normalized,
            ]
            for s in candidates
        ],
        dtype=float,
    )
    front_local = np.flatnonzero(non_dominated_mask(objectives))
    weights = np.asarray([0.7, 0.3], dtype=float)  # 固定预算下精度优先
    decision = choose_weighted_compromise(
        objectives[front_local], weights, candidate_indices=front_local
    )
    chosen = candidates[int(front_local[decision.chosen_index])]
    return chosen, {
        "budget": budget,
        "n_candidates": len(candidates),
        "n_front": int(front_local.size),
        "weights_f1_f3": weights.tolist(),
        "chosen_scheme": chosen.name,
        "objectives": objectives.tolist(),
        "front_local_indices": front_local.tolist(),
    }


# ---------------------------------------------------------------------------
# 多目标优化得到的“预算内折中方案”缓存（供实验四复用）
# ---------------------------------------------------------------------------
BUDGET_SCHEMES_PATH = RAW_DIR / "pareto_budget_schemes.json"
GLOBAL_SCHEME_PATH = RAW_DIR / "pareto_selected_schemes.json"


def save_budget_schemes(
    chosen_by_budget: dict[int, CalibrationScheme],
    selection_info: dict[int, dict[str, Any]],
) -> Path:
    """保存各预算下 Pareto 折中方案的索引，保证跨脚本可复现。"""
    ensure_directories()
    payload: dict[str, Any] = {
        "note": "固定预算下在候选方案集内做非支配筛选 + 加权折中，非全局 Pareto 最优。",
        "budgets": {},
    }
    for budget, scheme in sorted(chosen_by_budget.items()):
        info = selection_info.get(int(budget), {})
        payload["budgets"][str(int(budget))] = {
            "name": scheme.name,
            "indices": scheme.indices.tolist(),
            "n_measurements": scheme.n_measurements,
            "condition_number_normalized": scheme.condition_number_normalized,
            "selection": {
                "n_candidates": info.get("n_candidates"),
                "n_front": info.get("n_front"),
                "weights_f1_f3": info.get("weights_f1_f3"),
            },
        }
    return save_json(BUDGET_SCHEMES_PATH, payload)


def load_budget_schemes() -> dict[str, Any]:
    if not BUDGET_SCHEMES_PATH.exists():
        return {}
    return load_json(BUDGET_SCHEMES_PATH)


def get_budget_compromise_scheme(
    world: World, budget: int
) -> CalibrationScheme:
    """读取（或补算）预算内折中方案，供实验四“优化后布局”使用。"""
    records = load_budget_schemes()
    record = records.get("budgets", {}).get(str(int(budget)))
    if record is not None:
        scheme = build_scheme(
            world.pool,
            record["indices"],
            world.constraints,
            name=str(record.get("name", f"pareto_compromise_n{budget}")),
            metadata={"generator": "pareto_compromise", "source": "cache"},
        )
        if scheme.valid:
            return scheme
    # 缓存不存在或不合法：现场生成候选并做固定预算折中
    candidates = generate_candidate_schemes(world, [int(budget)])
    chosen, _info = select_budget_compromise(world, candidates, int(budget))
    chosen.metadata["source"] = "recomputed"
    return chosen


def save_config_snapshot(config: dict[str, Any], *, filename: str = "config_used.yaml") -> Path:
    """保存本次运行实际使用的配置快照。"""
    ensure_directories()
    path = RAW_DIR / filename
    path.write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return path


def get_global_pareto_scheme(world: World) -> CalibrationScheme:
    """读取（或补算）多目标全局加权折中方案，供实验四“优化后布局”使用。

    优先读取 run_pareto.py 保存的 pareto_selected_schemes.json；
    若缓存不存在（单独运行实验四），则现场生成候选并完成非支配筛选。
    """
    if GLOBAL_SCHEME_PATH.exists():
        payload = load_json(GLOBAL_SCHEME_PATH)
        record = payload.get("chosen_scheme")
        if record is not None:
            scheme = build_scheme(
                world.pool,
                record["indices"],
                world.constraints,
                name="optimized_pareto_compromise",
                metadata={
                    "generator": "optimized_pareto",
                    "source": "cache",
                    "original_name": record.get("name"),
                },
            )
            if scheme.valid:
                return scheme
    # 缓存不可用：现场做一次与 run_pareto 相同的候选集搜索
    budgets = [int(b) for b in world.config["experiments"]["budgets"]]
    candidates = generate_candidate_schemes(world, budgets)
    objectives = evaluate_scheme_objectives(world, candidates)
    result = select_pareto_compromise(world, candidates, objectives)
    chosen = result["chosen_scheme"]
    chosen.name = "optimized_pareto_compromise"
    chosen.metadata.update({"generator": "optimized_pareto", "source": "recomputed"})
    return chosen


# ---------------------------------------------------------------------------
# 结果落盘
# ---------------------------------------------------------------------------
def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    raise TypeError(f"无法序列化类型: {type(obj)}")


def save_json(path: str | Path, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )
    return path


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dataframe_to_markdown(df: pd.DataFrame, *, digits: int = 4) -> str:
    """轻量 DataFrame → Markdown 表格（避免依赖 tabulate）。"""
    def fmt(value: Any) -> str:
        if isinstance(value, (float, np.floating)):
            if np.isnan(value):
                return "—"
            if value != 0 and (abs(value) < 1e-3 or abs(value) >= 1e5):
                return f"{value:.{digits}e}"
            return f"{value:.{digits}f}"
        return str(value)

    columns = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in columns) + " |"]
    lines.append("|" + "|".join(["---"] * len(columns)) + "|")
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(fmt(row[c]) for c in columns) + " |")
    return "\n".join(lines)


def save_table_bundle(
    raw_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    stem: str,
) -> None:
    """保存原始逐种子结果、汇总表（CSV + Markdown）。"""
    ensure_directories()
    raw_df.to_csv(RAW_DIR / f"{stem}_raw.csv", index=False, encoding="utf-8-sig")
    summary_df.to_csv(TABLES_DIR / f"{stem}_summary.csv", index=False, encoding="utf-8-sig")
    (TABLES_DIR / f"{stem}_summary.md").write_text(
        dataframe_to_markdown(summary_df), encoding="utf-8"
    )


def summarize_experiment(
    raw_df: pd.DataFrame,
    group_columns: Sequence[str],
    metric_columns: Sequence[str],
    stem: str,
    *,
    save: bool = True,
) -> pd.DataFrame:
    """对逐种子结果分组汇总并落盘。"""
    summary = summarize_dataframe(raw_df, group_columns, metric_columns)
    if save:
        save_table_bundle(raw_df, summary, stem)
    return summary


# 实验汇总默认使用的指标列
DEFAULT_METRIC_COLUMNS: tuple[str, ...] = (
    "rmse_um",
    "mae_um",
    "p95_um",
    "max_um",
    "rmse_ref_um",
    "rmse_x_um",
    "rmse_y_um",
    "param_relative_error",
    "param_max_abs_error",
    "mean_command_shift_um",
)


def ensure_metric_columns(df: pd.DataFrame, columns: Iterable[str] = DEFAULT_METRIC_COLUMNS) -> pd.DataFrame:
    """补齐全实验统一的指标列（缺失填 NaN），便于分组汇总。"""
    df = df.copy()
    for column in columns:
        if column not in df.columns:
            df[column] = np.nan
    return df
