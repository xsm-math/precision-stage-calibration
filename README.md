# 精密运动平台几何误差辨识与定位精度补偿算法

这是一个 **XY 双轴平台定位补偿仿真**。代码包含误差建模、参数辨识、逆映射补偿与标定点位选择，没有实体设备数据。

| 仿真对照 | 未补偿 | OLS | Huber IRLS |
|---|---:|---:|---:|
| 5% 异常点，20 个测试种子平均定位 RMSE | 8.704 μm | 1.585 μm | **0.213 μm** |

50 次测量下，贪心布点的归一化条件数由 6.373 降至 3.888；**这不等于测试定位 RMSE 更低**。

[基线汇总](results/tables/baseline_summary.md) · [布点对照](results/tables/pareto_paired_comparison.md) · [实验入口](experiments/run_all.py)

![定位补偿对照](results/figures/fig06_metrics_comparison.png)

## 项目概览

面向二维 XY 精密运动平台的**仿真工程研究**：从参数化误差建模、标定数据生成、参数辨识
（OLS / SVD / Huber 鲁棒估计）、仿射逆映射补偿，到多目标标定点优化（候选集 Pareto 非支配
筛选 + 加权折中）与蒙特卡洛鲁棒性验证，形成一套完整、可运行、可复现的算法工程。

> **重要声明**：本项目属于模拟工程研究。全部数据由程序按公开的简化数学模型仿真生成，
> **不包含任何企业合作、真实设备实测数据、实际部署或项目验收结果**。文档中的精度数字均为
> 仿真实验结果。

---

## 1. 主要结论（真实运行结果）

实验设置：平台 200 mm × 150 mm，温度 20 / 22.5 / 25 °C，真实误差参数见
`configs/default.yaml`；基础标定方案 60 次测量（20 个空间位置 × 3 个温度）；
测量噪声 0.5 μm/轴，异常测量点 5%；20 个独立随机种子、方法间配对对照。
指标为独立测试集上“实际物理位置 − 目标位置”的径向误差。

| 方法 | 补偿后 RMSE (μm) | P95 (μm) | 最大误差 (μm) | 相对不补偿改善 |
|---|---|---|---|---|
| 不补偿 | 8.704 | 12.055 | 13.706 | — |
| OLS | 1.585 | 2.759 | 3.420 | 81.79% |
| 显式 SVD | 1.585 | 2.759 | 3.420 | 81.79% |
| Huber (IRLS) | **0.213** | **0.354** | **0.434** | **97.55%** |

* OLS 与 SVD 在满秩良态下结果一致（20 个种子上 RMSE 最大差 4.9×10⁻¹⁴），未人为制造差异；
* Huber 与 OLS 的 RMSE 差异配对 t 检验 p = 9.1×10⁻⁸，在 5% 异常点工况下优势显著；
* 异常点比例升到 20% 时：OLS 补偿 RMSE 3.159 μm，Huber 仅 0.303 μm（降低 90.4%）；
* 无异常点时 Huber 略逊于 OLS（0.1848 vs 0.1789 μm，约 +3.3%），符合鲁棒估计的正常代价；
* 近共线布局设计矩阵秩亏（rank 3/4），条件数 ∞，OLS 测试 RMSE 高达 30.39 μm；
* 模型失配（真实模型含二阶非线性）时，OLS 补偿 RMSE 由 1.585 升至 2.088 μm（+31.8%），
  Huber 由 0.213 升至 1.302 μm（约 6.1 倍），说明线性模型的适用范围有限；
* 多目标优化在 72 个候选方案中得到 11 个候选集非支配解，推荐 50 次测量的贪心条件数方案
  （验证 RMSE 1.582 μm、归一化条件数 3.888）；其独立测试 RMSE 1.739 μm 与同预算均匀方案
  1.588 μm 差异不显著（配对 p = 0.496），**未观察到显著精度优势**，主要价值在于把条件数
  从 6.373 降到 3.888，并在验证精度允许 5% 损失时把测量成本从 50 次降到 40 次。

完整数据见 `results/tables/`，图表见 `results/figures/`，逐种子原始结果见 `results/raw/`。

---

## 2. 项目结构

```
precision-stage-calibration/
├── README.md
├── requirements.txt
├── configs/
│   └── default.yaml                 # 平台、真值参数、噪声、预算、实验设置
├── src/
│   ├── error_model.py               # 参数化误差模型、单位转换、仿射映射
│   ├── simulation.py                # 合成测量数据、目标点集、真值快照
│   ├── least_squares.py             # OLS、显式 SVD 伪逆、秩/条件数诊断
│   ├── robust_estimation.py         # Huber 损失、IRLS、SciPy 交叉验证
│   ├── compensation.py              # 仿射逆映射补偿与四类位置区分
│   ├── calibration_design.py        # 候选池、约束、随机/均匀/贪心条件数方案
│   ├── pareto.py                    # 支配关系、非支配排序、加权折中
│   ├── metrics.py                   # RMSE/MAE/P95/max、参数误差、CI、配对 t 检验
│   └── visualization.py             # 19 张中文图表
├── experiments/
│   ├── common.py                    # 世界构建、划分检查、拟合/评价、结果落盘
│   ├── run_baseline.py              # 实验一：基础误差补偿
│   ├── run_robustness.py            # 实验二/三/四/六：异常、噪声、布局、失配
│   ├── run_pareto.py                # 实验五：多目标标定点优化
│   ├── run_all.py                   # 一键运行全部实验
│   └── verify_results.py            # 从原始结果复算并核验汇总表/清单一致性
├── tests/                           # 86 个 pytest 测试
├── results/
│   ├── figures/                     # 19 张 PNG
│   ├── tables/                      # 汇总表 CSV/Markdown + 全流程汇总
│   └── raw/                         # 逐种子原始结果、真值、方案索引、manifest
└── docs/
    ├── mathematical_model.md        # 数学模型与公式推导
    ├── algorithm_explanation.md     # 算法流程、代码映射与调参说明
    └── engineering_report.md        # 工程技术报告（含真实实验结果）
```

---

## 3. 环境配置

* Python 3.10+（本项目在 **Python 3.14.7** 上实际运行）；
* 仅 CPU；依赖 NumPy、SciPy、pandas、Matplotlib、PyYAML、pytest。

Windows PowerShell（推荐，项目已带独立 `.venv`）：

```powershell
cd precision-stage-calibration
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Linux / macOS：

```bash
cd precision-stage-calibration
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

实际验证环境：numpy 2.5.5、scipy 1.18.1、pandas 3.1.1、matplotlib 3.11.2、
PyYAML 6.0.4、pytest 9.2.0。

---

## 4. 一键运行

```powershell
# 运行全部实验（基础 → 多目标优化 → 鲁棒性实验），约 20 秒
.\.venv\Scripts\python.exe experiments\run_all.py

# 先运行 86 个测试，再运行全部实验
.\.venv\Scripts\python.exe experiments\run_all.py --run-tests

# 只运行测试
.\.venv\Scripts\python.exe -m pytest -q
```

单独运行某个实验：

```powershell
.\.venv\Scripts\python.exe experiments\run_baseline.py
.\.venv\Scripts\python.exe experiments\run_pareto.py
.\.venv\Scripts\python.exe experiments\run_robustness.py
```

运行后自动生成：

| 目录 | 内容 |
|---|---|
| `results/figures/` | 19 张中文图表（误差场、热力图、分布、敏感性、Pareto 前沿、布局等） |
| `results/tables/` | 汇总统计 CSV 与 Markdown、配对检验、`run_all_summary.md` |
| `results/raw/` | 逐种子原始结果、真值参数快照、方案索引、运行清单 `run_manifest.json` |
| `results/logs/` | 本地复跑后生成，不随仓库分发 |

`results/raw/run_manifest.json` 记录运行时间、环境版本、种子、各阶段耗时、关键指标与
全部输出文件清单；主要指标可使用 `results/raw/*_raw.csv` 重新计算。

---

## 5. 统一的单位与模型

| 量 | 单位 | 说明 |
|---|---|---|
| 平台/目标/测量位置 | mm | 运动指令与物理坐标 |
| 定位误差/噪声/异常值 | μm | 1 mm = 1000 μm |
| 温度差 ΔT | °C | ΔT = T − T_ref |
| a0, b0 | μm | 零点偏移 |
| a1, b2 | μm/mm | 比例（尺度）误差 |
| a2, b1 | μm/mm | 轴间耦合误差 |
| a3, b3 | μm/°C | 线性温度漂移 |

模型：

```
Δx = a0 + a1·x + a2·y + a3·ΔT
Δy = b0 + b1·x + b2·y + b3·ΔT
x_measured = x + Δx/1000 + εx      (εx 单位 μm)
y_measured = y + Δy/1000 + εy
```

真实物理位置由 `p_actual = A·p_cmd + c` 给出，其中
`A = I + 1e-3·[[a1,a2],[b1,b2]]`、`c = 1e-3·[a0+a3ΔT, b0+b3ΔT]`。
补偿即求逆映射 `p_cmd = A⁻¹(p_target − c)`，再送入**真实仿真模型**执行，而不是从
观测误差中直接减去拟合值。

---

## 6. 数据划分与可复现性

* **标定候选池**：11×9 空间网格 × 3 个温度 = 297 个候选测量条件；
* **方案验证集**：8×6 空间网格 × 3 个温度，与标定候选点不重合，仅用于 f1 与方案选择；
* **独立测试集**：10×7 空间网格 × 3 个温度，与标定/验证点均不重合，仅用于最终评价；
* `build_world()` 会显式断言三组空间位置无重合，防止数据泄漏；
* 20 个测试随机种子固定为 0–19，方案验证使用独立种子 1001–1020，测试集不参与任何
  方案生成、目标计算或权重选择；
* 所有方案生成器使用固定 RNG 种子（`configs/default.yaml` 中的 `scheme_rng_seed`），
  重复运行结果一致。

> 该数据集采用“固定真实参数 + 改变噪声/异常实现”的蒙特卡洛方式；真实参数的泛化误差
> 研究可作为后续工作扩展。

---

## 7. 主要实验与结果表

### 实验一：基础误差补偿（20 seeds，噪声 0.5 μm，异常 5%，60 次测量）

| method | RMSE 均值±标准差 (μm) | P95 (μm) | 最大误差 (μm) | 参数相对误差 |
|---|---|---|---|---|
| None | 8.704 ± 0.000 | 12.055 | 13.706 | — |
| OLS | 1.585 ± 0.777 | 2.759 | 3.420 | 1.270 |
| SVD | 1.585 ± 0.777 | 2.759 | 3.420 | 1.270 |
| Huber | 0.213 ± 0.072 | 0.354 | 0.434 | 0.164 |

详见 `results/tables/baseline_summary.csv` 与 `baseline_paired_tests.csv`。

### 实验二：异常点敏感性（RMSE，μm）

| 异常比例 | 0% | 5% | 10% | 20% |
|---|---|---|---|---|
| OLS | 0.179 | 1.585 | 2.224 | 3.159 |
| Huber | 0.185 | 0.213 | 0.242 | **0.303** |

### 实验三：噪声敏感性（无异常点，RMSE，μm）

| 噪声 (μm) | 0.1 | 0.5 | 1.0 | 2.0 |
|---|---|---|---|---|
| OLS | 0.036 | 0.179 | 0.358 | 0.716 |
| Huber | 0.037 | 0.185 | 0.370 | 0.739 |

### 实验四：布局与数值稳定性（预算约 50，OLS，20 seeds）

| 布局 | 秩 | 归一化条件数 | 测试 RMSE (μm) |
|---|---|---|---|
| 均匀网格 | 4 | 6.373 | 1.588 ± 0.588 |
| 随机分布 | 4 | 6.696 | 1.646 ± 0.639 |
| 局部聚集 | 4 | 7.416 | 3.569 ± 1.659 |
| 近共线 | 3（秩亏） | ∞ | 30.393 ± 15.380 |
| 优化后布局 | 4 | **3.888** | 1.739 ± 1.013 |

### 实验五：多目标标定点优化

* 72 个候选方案、11 个候选集非支配解；
* 推荐方案：50 次测量的 `greedy_cond_n50`，验证 RMSE 1.582 μm、归一化条件数 3.888；
* 独立测试集：折中方案 1.739 μm vs 同预算均匀 1.588 μm，配对 t 检验 p = 0.496
  （差异不显著）；同预算最佳随机 1.637 μm；
* 在验证精度允许 5% 损失时，40 次测量的均匀方案即可达到要求，相对 50 次方案降低
  20% 测量成本；
* 权重敏感性：精度优先选 50 次随机方案（验证 f1 1.307 μm），成本优先选 16 次贪心
  方案（f1 2.445 μm），稳定性优先选 50 次贪心方案——体现不同工程偏好的可解释折中。

### 实验六：模型失配（真实模型含二阶非线性）

| 方法 | 线性真值 RMSE (μm) | 失配真值 RMSE (μm) | 升幅 |
|---|---|---|---|
| OLS | 1.585 | 2.088 | +31.8% |
| Huber | 0.213 | 1.302 | 约 6.1 倍 |

结论：线性模型在轻微二阶非线性下仍优于不补偿，但精度明显下降；真实设备若存在显著
非线性/时变热场，需要引入二次项、分段模型或数据驱动残差补偿。

---

## 8. 已知局限（必须如实说明）

1. **模型失配**：线性模型无法表达高阶几何误差、动态误差、热场时空分布；实验六显示
   失配会使 RMSE 上升 31.8%（OLS）至 6 倍（Huber）。
2. **仿真而非实测**：噪声近似为独立高斯，异常点为随机大偏差；真实测量误差可能存在
   相关性、漂移与非高斯性。
3. **温度假设**：假设 ΔT 可精确测量且全平台均匀，未建模温度传感器噪声与热梯度。
4. **多目标前沿是候选集近似**：仅对 72 个有限候选做非支配筛选，不能宣称全局 Pareto 最优。
5. **优化效果有限**：推荐方案在独立测试集上未显著优于同预算均匀方案（p = 0.496），
   说明条件数优化主要改善数值稳定性，而非必然提升小样本精度。
6. **单一真值参数**：蒙特卡洛只改变噪声/异常实现，未对真实参数做分布抽样，结论的
   参数泛化性有限。
7. **未考虑动态特性**：无速度/加速度、伺服滞后、反向间隙等动态误差。

---

## 9. 文档索引

* [数学建模说明](docs/mathematical_model.md)
* [算法说明与代码映射](docs/algorithm_explanation.md)
* [工程技术报告](docs/engineering_report.md)

---

## 10. 测试

执行：

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

实际结果：**86 passed**（约 1 秒），覆盖误差模型与单位转换、无噪声参数恢复、
OLS/SVD 一致性、秩亏检测、Huber 损失/权重/IRLS、仿射逆补偿、四类位置区分、
标定预算与温度可辨识性约束、Pareto 支配/非支配排序/加权决策、指标计算、
数据划分无泄漏与随机种子可复现性。详细测试清单见 `tests/`。

---

## 11. 复现实验与结果核验

```powershell
# 1) 清理旧结果（可选）
Remove-Item results\figures\* -Force
Remove-Item results\tables\* -Force
Remove-Item results\raw\* -Force

# 2) 重新运行并自动重建全部图表/表格/原始结果
.\.venv\Scripts\python.exe experiments\run_all.py --run-tests

# 3) 从原始逐种子结果复算某组均值（示例：实验一 OLS 的测试 RMSE）
.\.venv\Scripts\python.exe -c "import pandas as pd; df=pd.read_csv('results/raw/baseline_raw.csv'); print(df[df.method=='OLS'].rmse_um.mean())"

# 4) 自动核验：从原始结果复算关键指标、检查数据划分无泄漏与清单一致性
.\.venv\Scripts\python.exe experiments\verify_results.py
```

`verify_results.py` 会输出 41 项检查结果；全部通过表示汇总表可由原始结果复算、
标定/验证/测试空间位置无重合、图表清单与运行清单一致。

`results/raw/run_manifest.json` 可用于核对图表/表格数量、环境版本、运行耗时与关键指标。
