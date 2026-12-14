# 算法说明与代码映射

本文档面向第一次阅读本工程的算法工程师，说明每个算法“做什么、怎么做、代码在哪、
为什么这样设计、如何调参、出错时怎么排查”。数学推导的严格版本见
[mathematical_model.md](mathematical_model.md)。

---

## 1. 全流程数据流

```
configs/default.yaml
        │
        ▼
build_world() ──► 真实参数 + 仿真模型 + 候选测量池 + 验证集 + 测试集
        │                 （三组空间位置互不重合，构建时断言检查）
        ▼
标定方案生成（uniform / random / greedy / Pareto）
        │
        ▼
generate_measurements() ──► 测量误差（含高斯噪声、异常点）
        │
        ▼
参数辨识（OLS / SVD / Huber IRLS）──► 估计参数 θ̂
        │
        ▼
compensated_commands() ──► 补偿指令 p_cmd = Â⁻¹(p_target − ĉ)
        │
        ▼
真实仿真模型执行 ──► 实际物理位置 p_actual
        │
        ▼
误差指标（RMSE/MAE/P95/max、参数误差）──► results/raw、tables、figures
```

关键原则：**标定数据、方案验证集、最终测试集严格分离；补偿效果用实际物理位置评价，
而不是观测位置。**

---

## 2. 数据生成与划分

### 2.1 世界构建

`experiments/common.py:167` `build_world` 完成：

1. 读取平台尺寸、温度水平、真实误差参数；
2. 创建 `LinearErrorModel`（可选未建模误差 `ModelMismatch`）；
3. 生成候选测量池：标定范围内 11×9 空间网格 × 3 个温度 = 297 个条件；
4. 生成验证集：8×6 网格 × 3 温度 = 144 个目标点；
5. 生成测试集：10×7 网格 × 3 温度 = 210 个目标点（使用不同边距，保证位置不重合）；
6. 断言候选池、验证集、测试集空间位置两两不重合；
7. 固定测试种子为 0–19。

### 2.2 单次测量生成

`src/simulation.py:145` `generate_measurements` 伪代码：

```
输入：真实模型 f, 条件 (x, y, ΔT), 噪声 σ, 异常比例 p, 随机数 rng
真误差 e_true = f.true_error_um(x, y, ΔT)                # 线性 + 未建模
噪声       e_noise ~ N(0, σ²)，每轴独立
异常掩码   m = Bernoulli(p)
异常扰动   e_out(m) ~ Sign · Uniform[e_min, e_max]
观测误差   e_obs = e_true + e_noise + e_out
观测位置   p_obs = p_cmd + e_obs / 1000
返回：p_obs, p_true, e_true, e_obs, 异常标记
```

异常点只污染观测，不改变真实误差。无噪声、无异常时，`p_obs == p_true`，
参数可被精确恢复（测试 `tests/test_simulation.py::test_noiseless_parameter_recovery`）。

### 2.3 温度水平

默认 20 / 22.5 / 25 °C，对应 ΔT = 0 / 2.5 / 5 °C。温度水平数 ≥ 2 是热漂移参数
可辨识的必要条件。

---

## 3. OLS（普通最小二乘）

### 3.1 算法

```
输入 X (n×4), Y (n×2)
对两个输出轴分别/联合调用 np.linalg.lstsq(X, Y, rcond=1e-10)
返回 Θ̂ (4×2)，转置为 2×4 系数矩阵
```

实现：`src/least_squares.py:202` `solve_ols`；封装：`src/least_squares.py:272` `fit_ols`。

### 3.2 设计要点

* **不要显式求逆**：`lstsq` 内部使用 SVD/QR，数值更稳；
* rcond 固定为 `1e-10`，OLS 与 SVD 共用，保证满秩良态时两方法结果一致；
* 返回残差、秩、奇异值诊断，便于判断可辨识性；
* 两个输出轴共享 $X$，可一次求解多响应。

### 3.3 何时会失败

* 设计矩阵秩亏：返回最小范数解，部分参数不可辨识；
* 异常点比例高：参数被拉偏（实验二：20% 异常时测试 RMSE 3.16 μm）；
* 条件数过大：噪声被放大，参数方差大。

---

## 4. 显式 SVD 与截断伪逆

### 4.1 算法

```
输入 X (n×4), Y (n×2), rcond, 可选 truncation k
U, s, Vt = svd(X, full_matrices=False)
τ = rcond * s[0]
keep = (s > τ) 或前 k 个
Σ⁺ = diag(1/s_i)（仅 keep）
X⁺ = (Vt.T * Σ⁺) @ U.T
Θ̂ᵀ = X⁺ Y
```

实现：`src/least_squares.py:219` `solve_svd`。

### 4.2 与 OLS 的关系

* 满秩且数值良态：$X^+=(X^{\mathsf T}X)^{-1}X^{\mathsf T}$，两者结果相同；
* 秩亏：两者都给出最小范数最小二乘解；
* 显式截断允许人为丢弃小奇异值方向，研究“降秩/正则化”对参数与补偿的影响。

### 4.3 为什么单独实现

面试常问“SVD 和 OLS 什么关系”。直接调用 `lstsq` 无法展示奇异值截断、秩判定、
最小范数等机制；显式实现 + 诊断量可解释数值行为。实验一验证两者 RMSE 最大差
4.9×10⁻¹⁴，说明没有人为制造性能差异。

---

## 5. Huber 鲁棒估计（IRLS）

### 5.1 算法伪代码

```
输入 X (n×4), Y (n×2), δ=1.345, tol=1e-8
构造堆叠系统 Z (2n×8), y_vec (2n)：
    Z[:n,:4]=X; Z[n:,4:]=X; y_vec=[Yx; Yy]
β = lstsq(Z, y_vec)                       # OLS 初始化
for k in 1..max_iter:
    r = y_vec - Zβ
    s = 1.4826 * median(|r − median(r)|)  # 每轮更新鲁棒尺度
    w = 1 if |r/s| ≤ δ else δ/|r/s|
    β_new = lstsq(Z·√w, y_vec·√w)
    if ||β_new−β|| / ||β|| < tol: break
    β = β_new
返回 β（拆成 a,b），权重、尺度、迭代次数、收敛标记
```

实现：`src/robust_estimation.py:145` `fit_huber_irls`。

### 5.2 设计要点

* **堆叠两轴**：两个输出共享设计矩阵，但异常点对两轴影响可分别降权；
* **尺度自适应**：初始 OLS 尺度会被异常点污染，因此每轮用当前残差 MAD 更新；
* **退化处理**：无噪声无异常时 MAD≈0，自动退化为 OLS（权重全 1）；
* **可解释的诊断**：每次迭代的 Huber 损失、最终尺度、被降权方程数都写入
  `FitResult.extra`，可直接用于报告；
* **交叉验证**：`fit_huber_scipy` 用 L-BFGS-B 直接优化同一目标，验证 IRLS 正确性
  （测试中两者参数差异 < 1e-2 相对量级，实际约 1e-7）。

### 5.3 参数选择

| 参数 | 默认 | 说明 |
|---|---|---|
| `huber_delta` | 1.345 | 正态 95% 效率；噪声重尾可增大，异常多可减小 |
| `scale` | MAD 自适应 | 噪声尺度未知时的标准做法 |
| `max_iter` | 100 | 通常 10–30 次收敛 |
| `tol` | 1e-8 | 参数相对变化阈值 |

---

## 6. 补偿

### 6.1 算法

```
输入 θ̂, 目标 p_t, 温度 ΔT
Â = I + 1e-3 [[a1,a2],[b1,b2]]
ĉ = 1e-3 [a0+a3ΔT, b0+b3ΔT]
p_cmd = Â⁻¹ (p_t − ĉ)
p_actual = 真实模型(p_cmd, ΔT)
误差 = p_actual − p_t
```

实现：`src/compensation.py:53` `compensated_commands`、
`src/compensation.py:198` `evaluate_compensation`。

### 6.2 关键区分

代码中 `CompensationResult` 同时保存：

* `target_*`：目标位置；
* `command_*`：补偿后指令；
* `actual_*`：真实物理位置；
* `observed_*`：带测量噪声的观测位置。

指标只由 `actual_* − target_*` 计算。即使估计参数完全正确，若真实模型含未建模误差，
补偿也会留下残余（测试 `test_model_mismatch_leaves_residual_error`）。

### 6.3 温度处理

不同目标点的 ΔT 可能不同。`compensated_commands` 逐点计算 $c(\Delta T)$，
再用同一个 $A^{-1}$ 求解。测试验证：ΔT=5 °C 时若错误忽略温度项，会残留
$a_3\Delta T$、$b_3\Delta T$ 的热漂移偏置。

---

## 7. 标定方案生成

### 7.1 候选池与约束

* 候选池：`src/calibration_design.py:72` `CandidatePool`；
* 约束：`src/calibration_design.py:40` `DesignConstraints`；
* 方案构建与校验：`src/calibration_design.py:235` `build_scheme`。

校验项：测量次数上下限、设计矩阵满列秩、温度水平数/跨度/每水平次数、位置范围。
违反项以中文写入 `scheme.violations`，不合法方案不会被用于后续优化。

### 7.2 随机方案

`src/calibration_design.py:381` `random_scheme`：

1. 随机选择使用的温度水平，均衡分配每个水平的测量次数；
2. 在每个温度水平内随机抽取空间位置；
3. 打乱顺序，调用 `build_scheme` 校验；
4. 不满足则重采样，最多 200 次。

### 7.3 均匀网格方案

`src/calibration_design.py:426` `uniform_scheme`：

1. 根据预算与平台长宽比选择 $n_x\times n_y=n$ 的网格（不可整除时等间隔抽取）；
2. 把理想网格点映射到候选池最近位置；
3. 温度标签轮转分配，使温度在空间上交错；
4. 校验。

### 7.4 贪心条件数方案

`src/calibration_design.py:500` `greedy_condition_scheme`：

1. 用四角 + 多温度构造 4 点初始种子，保证满秩；
2. 每步枚举剩余候选，选择使**列归一化条件数**最小的点加入；
3. 温度覆盖不足时优先补足欠采样温度；
4. 直到达到预算。

复杂度 $O(n\cdot N\cdot \text{SVD}(n\times4))$，本工程 $n\le80$、$N=297$，毫秒级。

---

## 8. 多目标优化

### 8.1 候选生成

`experiments/common.py` `generate_candidate_schemes`：对每个预算生成
均匀、贪心条件数、若干随机方案。默认 9 个预算 × 8 个方案 = 72 个候选。

### 8.2 目标计算

`experiments/common.py:473` `validation_rmse_for_scheme`：

* 使用方案验证集（与测试集独立）；
* 20 个验证种子（1001–1020）生成标定噪声/异常数据；
* 每个种子：拟合 OLS → 补偿验证目标 → 计算 RMSE；
* 取均值作为 $f_1$。

### 8.3 Pareto 与折中

`experiments/common.py:540` `select_pareto_compromise`：

1. 目标矩阵 $[f_1,f_2,f_3]$；
2. `non_dominated_mask` 与 `non_dominated_sort` 得到前沿与等级；
3. 在前沿上用 min-max 归一化 + 加权和选择折中；
4. 保存全部候选目标值、前沿标记、等级、选中方案索引。

### 8.4 输出

* `results/tables/pareto_front.csv`：候选集非支配解；
* `results/raw/pareto_candidates.csv`：全部 72 个候选的目标值与索引；
* `results/raw/pareto_selected_schemes.json`：推荐方案与同预算对照方案；
* `results/tables/pareto_weight_sensitivity.csv`：四组权重的推荐结果；
* `results/tables/pareto_cost_accuracy.csv`：同精度比成本分析。

---

## 9. 实验编排与结果落盘

`experiments/run_all.py:152` `main` 按顺序执行：

1. `run_baseline.py`：基础补偿 + 模块一/三图表；
2. `run_pareto.py`：多目标优化，生成实验四所需的推荐方案缓存；
3. `run_robustness.py`：异常、噪声、布局、失配实验；
4. 汇总 `results/tables/run_all_summary.md` 与 `results/raw/run_manifest.json`。

每个实验：

* 固定随机种子并记录；
* 逐种子原始结果写 `results/raw/*_raw.csv`；
* 分组汇总（均值/标准差/95% CI）写 `results/tables/*_summary.csv/.md`；
* 所有图表由 `src/visualization.py` 生成，Agg 后端，无图形界面依赖。

---

## 10. 调参指南

| 场景 | 建议 |
|---|---|
| 标定预算紧（< 20） | 优先均匀/贪心条件数方案；确认满秩与温度覆盖 |
| 异常点多发 | Huber，δ=1.345，检查被降权方程数与尺度 |
| 噪声较大 | 增加测量次数或温度点；SVD/OLS 已足够，Huber 无必要 |
| 设计矩阵病态 | 检查布局、温度；看归一化条件数与奇异值谱 |
| 补偿后仍有明显残差 | 检查模型失配（残差随位置呈曲率）、温度是否可测 |
| Pareto 权重 | 精度优先 0.8/0.1/0.1；均衡 0.6/0.2/0.2；成本优先 0.4/0.4/0.2 |

---

## 11. 常见问题排查

| 现象 | 可能原因 | 检查 |
|---|---|---|
| 参数恢复误差大 | 设计矩阵秩亏/病态 | `scheme.rank`、奇异值、条件数 |
| 所有方法 RMSE 都很高 | 未补偿/单位错误/温度缺失 | 检查 `linear_error_um` 量级与 `ΔT` |
| Huber 没有优势 | 异常比例低或 δ 设置不当 | 实验二 0% 工况、`n_downweighted_equations` |
| 补偿后残差呈弯曲 | 模型失配 | 实验六、残差—位置散点 |
| 温度参数估不准 | 温度水平太少/跨度不足 | `temperature_counts`、`min_temperature_span_c` |
| 测试结果异常好/坏 | 数据泄漏 | 三组空间位置是否重合、测试集是否参与选择 |
| 图中文乱码 | 字体缺失 | `configure_matplotlib` 的字体回退列表 |

---

## 12. 代码地图与运行

| 功能 | 文件 |
|---|---|
| 误差模型/单位/仿射 | `src/error_model.py` |
| 数据生成/划分 | `src/simulation.py` |
| OLS/SVD/诊断 | `src/least_squares.py` |
| Huber/IRLS | `src/robust_estimation.py` |
| 补偿 | `src/compensation.py` |
| 标定设计 | `src/calibration_design.py` |
| Pareto | `src/pareto.py` |
| 指标/统计 | `src/metrics.py` |
| 图表 | `src/visualization.py` |
| 实验公共 | `experiments/common.py` |
| 实验一 | `experiments/run_baseline.py` |
| 实验五 | `experiments/run_pareto.py` |
| 实验二/三/四/六 | `experiments/run_robustness.py` |
| 一键运行 | `experiments/run_all.py` |
| 测试 | `tests/`（86 个） |

```powershell
.\.venv\Scripts\python.exe experiments\run_all.py --run-tests
.\.venv\Scripts\python.exe -m pytest -q
```

---

## 13. 关键设计决策（面试可直接讲）

1. **为什么用线性仿射模型**：参数少、可解释、可辨识，覆盖一阶几何误差；
   高阶项留作失配实验，明确模型边界。
2. **为什么两个轴共享设计矩阵**：同一测量条件同时产生 Δx、Δy，联合求解；
   Huber 中堆叠成 8 参数问题以统一加权。
3. **为什么 Huber 用 MAD + 每轮更新尺度**：初始 OLS 尺度被异常点污染，
   固定会偏大（本工程实测：固定尺度导致 Huber 参数误差 1.53，自适应后 0.16）。
4. **为什么 Pareto 只对候选集**：工程上不可能穷举连续设计空间，必须诚实说明
   近似前沿；报告不称“全局最优”。
5. **为什么测试集不参与选择**：避免过拟合测试集；验证集单独用于 f1 与权重决策，
   测试集只在最后评价一次（本工程 20 个种子全部用于最终评价，不挑种子）。
