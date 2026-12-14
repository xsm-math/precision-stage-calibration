# 数学建模说明：从工程误差到可辨识的参数模型

本文档按照“工程背景 → 数学定义 → 公式推导 → 算法流程 → 代码实现 → 工程意义”
的顺序，说明本项目的全部数学基础。所有公式与源码一一对应，代码位置以
`文件:行号` 标注（行号可能随版本小幅变化，函数名为准）。

---

## 1. 工程背景与建模目标

### 1.1 工程背景

二维精密运动平台（XY stage）通过两个直线轴实现工件定位。实际平台存在：

1. **零点偏移**：光栅/编码器零位与机械零点不一致；
2. **比例误差**：丝杠导程、光栅尺刻度、安装角度导致的尺度偏差；
3. **轴间非正交/耦合**：X、Y 轴不严格垂直，或导轨直线度引入交叉影响；
4. **温度漂移**：材料热膨胀、丝杠温升导致位置随温度变化；
5. **测量噪声与异常点**：干涉仪/光栅读数噪声、环境扰动、偶发粗大误差。

这些因素综合表现为：平台走到指令位置 $p_{cmd}$ 时，实际物理位置 $p_{actual}$ 偏离
理想位置。若不做补偿，精密加工/检测的定位精度无法满足要求。

### 1.2 建模目标

建立一个**低维、可解释、可辨识**的参数化模型：

* 能解释主要定位偏差（零点、比例、耦合、温度）；
* 参数可通过有限次标定测量估计；
* 能据此计算补偿指令，提高实际定位精度；
* 在噪声、异常点、布局不佳、模型失配等工况下可分析、可验证。

### 1.3 建模边界

本项目明确是**模拟工程研究**：

* 不使用任何真实设备数据、企业数据或验收结果；
* 模型是一阶线性化近似，不追求覆盖全部物理误差；
* 所有精度数字由本工程代码在 CPU 上运行仿真产生。

---

## 2. 符号、单位与假设

### 2.1 符号

| 符号 | 含义 | 单位 |
|---|---|---|
| $x, y$ | 平台运动指令位置（也是标定测量条件） | mm |
| $\Delta x, \Delta y$ | 平台定位误差（实际 − 指令） | μm |
| $T$ | 平台温度 | °C |
| $T_{ref}$ | 参考温度（20 °C） | °C |
| $\Delta T = T - T_{ref}$ | 相对参考温度 | °C |
| $a_0,b_0$ | 零点偏移 | μm |
| $a_1,b_2$ | 比例（尺度）误差 | μm/mm |
| $a_2,b_1$ | 轴间耦合误差 | μm/mm |
| $a_3,b_3$ | 线性温度漂移系数 | μm/°C |
| $\varepsilon_x,\varepsilon_y$ | 测量噪声 + 异常扰动 | μm |
| $n$ | 标定测量次数 | — |
| $X$ | 设计矩阵 $[1, x, y, \Delta T]$ | 混合量纲 |
| $\Theta$ | 系数矩阵 $[[a_0..a_3]^T,[b_0..b_3]^T]$ | 混合量纲 |

### 2.2 单位约定（全工程统一）

* 位置一律 **mm**；
* 误差、噪声、异常值一律 **μm**；
* 温度差 **°C**；
* 换算：$1\ \text{mm} = 1000\ \mu\text{m}$，即 $x[\mu m] = 1000 \cdot x[mm]$。

误差模型输出 μm：

$$
\begin{aligned}
\Delta x &= a_0 + a_1 x + a_2 y + a_3 \Delta T,\\
\Delta y &= b_0 + b_1 x + b_2 y + b_3 \Delta T.
\end{aligned}
$$

代入系数单位可验证量纲一致：

$$
[a_1][x] = \frac{\mu m}{mm}\cdot mm = \mu m,\quad
[a_3][\Delta T] = \frac{\mu m}{°C}\cdot °C = \mu m.
$$

**常见工程错误**：把位置直接以 μm 代入却使用 μm/mm 系数，导致 1000 倍量纲错误；
本工程在 `src/simulation.py` 中统一“先按 mm 计算误差（μm），再除以 1000 转为 mm 加到
指令位置”，并用单元测试 `tests/test_error_model.py::test_measurement_unit_conversion_micro_meter_to_mm`
和 `tests/test_error_model.py::test_unit_conversion_constants_and_functions` 锁定该约定。

### 2.3 核心假设

| 假设 | 含义 | 破坏时的后果 |
|---|---|---|
| 一阶线性 | 误差在平台行程内近似线性 | 二阶非线性导致失配（实验六） |
| 温度均匀 | 平台各处温度近似一致，$\Delta T$ 可用单点温度代表 | 热梯度引入位置相关漂移 |
| 温度可测 | $\Delta T$ 无噪声、无滞后 | 热漂移补偿不准确 |
| 静态误差 | 忽略速度、加速度、伺服滞后、反向间隙 | 动态工况下精度下降 |
| 独立同分布噪声 | 测量噪声零均值、独立、同方差 | 相关噪声使 OLS 不再最优 |
| 异常点稀疏 | 大部分测量可信 | 异常比例过高时任何鲁棒估计都会退化 |

---

## 3. 从工程误差到数学变量

### 3.1 误差定义

设平台指令位置为 $p_{cmd}=(x,y)$，实际物理位置为 $p_{actual}$，则定位误差（μm）为

$$
e_x = 1000\,(p_{actual,x} - x),\qquad
e_y = 1000\,(p_{actual,y} - y).
$$

测量系统读数 $p_{obs}$ 含测量噪声：

$$
p_{obs} = p_{actual} + \varepsilon_{mm}
= p_{cmd} + \frac{1}{1000}\left[(\Delta x,\Delta y) + (\varepsilon_x,\varepsilon_y)\right].
$$

### 3.2 为什么选择这 8 个参数

* 常数项 $a_0,b_0$：坐标原点/零位偏差，与位置无关；
* 一次项 $a_1,b_2$：尺度误差，沿各自轴随位置线性增长；
* 交叉项 $a_2,b_1$：轴间耦合/非正交，X 误差随 Y 位置变化、Y 误差随 X 位置变化；
* 温度项 $a_3,b_3$：热膨胀引起的线性漂移。

这 8 个参数构成一个**仿射映射**，既覆盖半导体设备中一阶几何误差的主要成分，又保持
参数少、可解释、可用线性最小二乘求解的优点。更高阶项（$x^2,xy,y^2$）在实验六中作为
“真实但未建模”的失配项，用来检验模型边界。

### 3.3 代码实现

* 参数容器与单位：`src/error_model.py:69` `ErrorParameters`；
* 平台配置与温度水平：`src/error_model.py:182` `StageConfig`；
* 误差计算：`src/error_model.py:265` `LinearErrorModel.linear_error_um`；
* 测量数据生成：`src/simulation.py:145` `generate_measurements`。

---

## 4. 参数化误差模型与矩阵形式

### 4.1 单点方程

第 $i$ 次测量（条件 $x_i,y_i,\Delta T_i$）：

$$
\begin{aligned}
\Delta x_i &= a_0 + a_1 x_i + a_2 y_i + a_3 \Delta T_i + \varepsilon_{x,i},\\
\Delta y_i &= b_0 + b_1 x_i + b_2 y_i + b_3 \Delta T_i + \varepsilon_{y,i}.
\end{aligned}
$$

### 4.2 矩阵形式

定义设计矩阵

$$
X =
\begin{bmatrix}
1 & x_1 & y_1 & \Delta T_1\\
1 & x_2 & y_2 & \Delta T_2\\
\vdots & \vdots & \vdots & \vdots\\
1 & x_n & y_n & \Delta T_n
\end{bmatrix}
\in \mathbb{R}^{n\times 4},
$$

系数矩阵

$$
\Theta =
\begin{bmatrix}
a_0 & a_1 & a_2 & a_3\\
b_0 & b_1 & b_2 & b_3
\end{bmatrix}
\in \mathbb{R}^{2\times 4},
$$

响应矩阵

$$
Y =
\begin{bmatrix}
\Delta x_1 & \Delta y_1\\
\vdots & \vdots\\
\Delta x_n & \Delta y_n
\end{bmatrix}
\in \mathbb{R}^{n\times 2},
$$

则

$$
Y = X\Theta^{\mathsf T} + E.
$$

由于两个输出轴共享同一个设计矩阵，$x$ 与 $y$ 的参数可以联合、但彼此独立的求解。

### 4.3 代码实现

* 设计矩阵：`src/error_model.py:324` `LinearErrorModel.design_matrix`；
* 测量数据中的设计矩阵/响应：`src/simulation.py:102` 与 `src/simulation.py:114`；
* 构造与求解入口：`src/least_squares.py:202` `solve_ols`、`src/least_squares.py:219` `solve_svd`。

---

## 5. 仿射映射与逆映射：补偿的数学基础

### 5.1 正向映射

由误差模型可得实际位置（mm）：

$$
\begin{aligned}
p_{actual,x} &= x + \frac{1}{1000}(a_0 + a_1 x + a_2 y + a_3\Delta T)\\
&= \left(1+\frac{a_1}{1000}\right)x + \frac{a_2}{1000}y + \frac{a_0+a_3\Delta T}{1000}.
\end{aligned}
$$

同理

$$
p_{actual} = A\,p_{cmd} + c(\Delta T),
$$

其中

$$
A = I + \frac{1}{1000}
\begin{bmatrix}
a_1 & a_2\\
b_1 & b_2
\end{bmatrix},
\qquad
c(\Delta T) = \frac{1}{1000}
\begin{bmatrix}
a_0 + a_3\Delta T\\
b_0 + b_3\Delta T
\end{bmatrix}.
$$

### 5.2 逆映射（补偿指令）

给定目标位置 $p_t$，希望平台实际到达 $p_t$：

$$
A\,p_{cmd} + c = p_t
\;\Longrightarrow\;
p_{cmd} = A^{-1}(p_t - c).
$$

只要 $A$ 可逆即可。工程上 $|a_1|,|a_2|,\dots \ll 1000$，$A$ 接近单位阵，条件良好。

### 5.3 四个必须区分的量

| 量 | 数学符号 | 代码字段 | 说明 |
|---|---|---|---|
| 目标位置 | $p_t$ | `target_x_mm, target_y_mm` | 工艺要求位置 |
| 补偿后指令 | $p_{cmd}$ | `command_x_mm, command_y_mm` | 送给平台的位置 |
| 实际物理位置 | $p_{actual}$ | `actual_x_mm, actual_y_mm` | 真实模型执行结果 |
| 带噪声观测位置 | $p_{obs}$ | `observed_x_mm, observed_y_mm` | 测量系统读数 |

定位精度指标必须用 $p_{actual}-p_t$ 计算，**不能**用 $p_{obs}-p_t$，更不能
“把观测误差减掉拟合误差”当作物理补偿。代码：
`src/compensation.py:198` `evaluate_compensation` 与
`src/compensation.py:235` `evaluate_without_compensation`。

### 5.4 代码实现

* 仿射矩阵/平移：`src/compensation.py:40`、`src/compensation.py:46`；
* 逆映射：`src/compensation.py:53` `compensated_commands`；
* 正向执行：`src/error_model.py:353` `command_to_actual_position`。

---

## 6. 最小二乘推导

### 6.1 目标函数

对每个输出轴分别求解：

$$
\hat\theta = \arg\min_{\theta\in\mathbb R^4} \|X\theta - y\|_2^2
= \sum_{i=1}^{n}\left(y_i - x_i^{\mathsf T}\theta\right)^2.
$$

### 6.2 正规方程

展开目标函数：

$$
J(\theta) = (X\theta-y)^{\mathsf T}(X\theta-y)
= \theta^{\mathsf T}X^{\mathsf T}X\theta - 2\theta^{\mathsf T}X^{\mathsf T}y + y^{\mathsf T}y.
$$

对 $\theta$ 求梯度并令其为零：

$$
\nabla_\theta J = 2X^{\mathsf T}X\theta - 2X^{\mathsf T}y = 0
\;\Longrightarrow\;
X^{\mathsf T}X\,\hat\theta = X^{\mathsf T}y.
$$

当 $X$ 列满秩（$\operatorname{rank}(X)=4$）时，

$$
\hat\theta = (X^{\mathsf T}X)^{-1}X^{\mathsf T}y.
$$

### 6.3 为什么实际代码不显式求逆

* 显式计算 $X^{\mathsf T}X$ 会把条件数平方：$\kappa(X^{\mathsf T}X)=\kappa(X)^2$；
* 直接求逆在病态/秩亏时数值不稳定，甚至溢出；
* 工程实现使用 QR 或 SVD 分解，例如 `numpy.linalg.lstsq`：
  `src/least_squares.py:202` `solve_ols`。

### 6.4 统计性质（在噪声假设下）

若 $E$ 的均值为 0、协方差为 $\sigma^2 I$，则 OLS 是无偏最小方差线性估计（Gauss–Markov
定理），参数协方差为

$$
\operatorname{Cov}(\hat\theta) = \sigma^2 (X^{\mathsf T}X)^{-1}.
$$

这说明设计矩阵越“病态”，参数估计方差越大——这是标定点设计需要优化条件数的根本原因。

---

## 7. SVD、伪逆与数值秩

### 7.1 SVD

任意实矩阵 $X\in\mathbb R^{n\times 4}$ 可分解为

$$
X = U\Sigma V^{\mathsf T},
$$

其中 $U^{\mathsf T}U=I$、$V^{\mathsf T}V=I$，$\Sigma=\operatorname{diag}(\sigma_1,\dots,\sigma_r,0,\dots)$，
$\sigma_1\ge\cdots\ge\sigma_r>0$。

### 7.2 伪逆与最小二乘解

定义截断伪逆（阈值 $\tau$）：

$$
X^+ = V\Sigma^+U^{\mathsf T},\qquad
\Sigma^+ = \operatorname{diag}(1/\sigma_1,\dots,1/\sigma_k,0,\dots),\quad \sigma_k>\tau.
$$

则

$$
\hat\Theta^{\mathsf T} = X^+Y
$$

给出所有最小二乘解中**范数最小**的解。当 $X$ 列满秩时，$X^+=(X^{\mathsf T}X)^{-1}X^{\mathsf T}$，
与 OLS 解相同；当秩亏时，OLS/SVD 都只能给出最小范数解，被截断方向的参数不可辨识。

### 7.3 数值秩与秩亏

数值秩定义为

$$
\operatorname{rank}_\tau(X) = \#\{i:\sigma_i>\tau\},\qquad
\tau = \text{rcond}\cdot\sigma_1.
$$

本工程默认 `rcond = 1e-10`，并统一用于 OLS 与 SVD，保证满秩良态时两者结果一致
（`src/least_squares.py:35` `DEFAULT_RCOND`）。实验一验证两者 RMSE 最大差仅 $4.9\times10^{-14}$。

### 7.4 代码实现

* 诊断（秩、奇异值、条件数）：`src/least_squares.py:87` `design_diagnostics`；
* 显式 SVD 伪逆：`src/least_squares.py:219` `solve_svd`；
* 可辨识性检查：`src/least_squares.py:313` `check_identifiability`；
* 测试：`tests/test_least_squares.py`。

---

## 8. 条件数与误差放大

### 8.1 定义

$$
\kappa(X) = \frac{\sigma_{\max}}{\sigma_{\min}}.
$$

若 $X$ 或 $Y$ 有相对扰动 $\delta$，则解的相对误差满足（一阶近似）：

$$
\frac{\|\delta\theta\|}{\|\theta\|}
\lesssim \kappa(X)\left(
\frac{\|\delta X\|}{\|X\|} + \frac{\|\delta Y\|}{\|Y\|}
\right).
$$

条件数越大，同样的测量噪声会被放大得越厉害。

### 8.2 为什么使用“列归一化条件数”

设计矩阵各列量纲不同（$1$、mm、mm、°C），原始条件数会被人为放大。例如本工程
均匀方案原始条件数约 400，但列归一化后仅 6.37。列归一化：

$$
\tilde X = X\,\operatorname{diag}(1/\|X_{:,1}\|,\dots,1/\|X_{:,4}\|),
$$

消除量纲后，$\kappa(\tilde X)$ 才真正反映标定点几何布局的数值质量。因此多目标优化
的 $f_3$ 与实验四均使用**归一化条件数**（`src/least_squares.py:74` `normalize_columns`）。

### 8.3 代码实现

* 条件数/归一化条件数：`src/least_squares.py:87`；
* 实验四条件数与误差关系：`experiments/run_robustness.py` 中 `run_layout_experiment`；
* 图：`results/figures/fig17_layout_condition_vs_rmse.png`。

---

## 9. Huber 损失与 IRLS

### 9.1 为什么 OLS 对异常点敏感

OLS 的损失 $\rho(r)=r^2$，影响函数 $\psi(r)=\rho'(r)=2r$ 随残差线性增长。一个
50 μm 的异常点对目标函数的“话语权”是 0.5 μm 正常点的 $(50/0.5)^2=10^4$ 倍，
足以把参数拉偏。实验二显示：5% 异常点时 OLS 参数相对误差从 0.125 升到 1.27。

### 9.2 Huber 损失

$$
\rho_\delta(r)=
\begin{cases}
\dfrac{1}{2}r^2, & |r|\le\delta,\\[4pt]
\delta\left(|r|-\dfrac{1}{2}\delta\right), & |r|>\delta.
\end{cases}
$$

影响函数

$$
\psi_\delta(r)=\rho_\delta'(r)=
\begin{cases}
r, & |r|\le\delta,\\
\delta\,\operatorname{sign}(r), & |r|>\delta,
\end{cases}
$$

在超过阈值后影响被“截断”为常数，异常点不再主导目标函数。$\delta=1.345$
对应正态噪声下约 95% 的渐近效率，是经典默认值（`configs/default.yaml` 中
`robust.huber_delta`）。

### 9.3 IRLS 权重

令 $\psi_\delta(r)=w(r)\,r$，则

$$
w(r)=
\begin{cases}
1, & |r|\le\delta,\\
\dfrac{\delta}{|r|}, & |r|>\delta.
\end{cases}
$$

残差按鲁棒尺度 $s$ 标准化：$r_i/s$。本工程使用 MAD 尺度：

$$
s = 1.4826\cdot\operatorname{median}\left(|r_i-\operatorname{median}(r)|\right).
$$

IRLS 迭代：

$$
\beta^{(k+1)}
= \arg\min_\beta \sum_i w_i^{(k)}\left(y_i-z_i^{\mathsf T}\beta\right)^2,
\qquad
w_i^{(k)}=w\!\left(\frac{r_i^{(k)}}{s^{(k)}}\right),
$$

其中 $z_i$ 是两个输出轴“堆叠”后的 8 维设计行（见 `src/robust_estimation.py:103`
`build_stacked_system`）。每轮用当前残差的 MAD 更新尺度 $s^{(k)}$，避免被异常点
污染的初始 OLS 尺度偏大。收敛条件为参数相对变化小于 `tol=1e-8`。

### 9.4 鲁棒估计的局限

* 异常比例很高（如 > 30%）或异常点集中在杠杆位置时，任何鲁棒估计都会退化；
* 无异常点时，Huber 相对 OLS 有轻微效率损失（本工程约 3.3%，实验三）；
* $\delta$ 需要结合噪声尺度选择；过小会误伤正常点，过大则失去鲁棒性；
* 本工程用 MAD 估计尺度，要求“正常点占多数”。

### 9.5 代码实现

* 损失/权重/MAD：`src/robust_estimation.py:57`、`65`、`87`；
* IRLS：`src/robust_estimation.py:145` `fit_huber_irls`；
* SciPy 目标函数交叉验证：`src/robust_estimation.py:255` `fit_huber_scipy`；
* 测试：`tests/test_robust_estimation.py`（含 IRLS 与 L-BFGS-B 一致性、权重公式）。

---

## 10. 参数可辨识性

### 10.1 定义

参数可辨识 ⇔ 设计矩阵 $X$ 列满秩（$\operatorname{rank}(X)=4$）。等价地，
不存在非零向量 $v$ 使 $Xv=0$；否则沿 $v$ 方向改变参数不会改变任何预测，参数无法唯一确定。

### 10.2 温度不可辨识的典型例子

若所有测量都在同一温度 $T_0$ 下进行，则 $\Delta T_i\equiv\Delta T_0$，
第 4 列是第 1 列的常数倍：

$$
X_{:,4}=\Delta T_0\cdot X_{:,1}
\;\Longrightarrow\;
\operatorname{rank}(X)\le 3.
$$

此时 $a_0$ 与 $a_3$ 只能辨识其组合 $a_0+a_3\Delta T_0$，热漂移系数不可单独辨识。
本项目通过约束“至少 2 个温度水平、温度跨度 ≥ 2 °C、每个温度至少 2 次测量”以及
满秩检查共同保证。对应代码：`src/calibration_design.py:40` `DesignConstraints` 与
`src/calibration_design.py:235` `build_scheme`。

### 10.3 空间布局与条件数

即使满秩，布局不佳也会使条件数极大：

* **局部聚集**：点集中在一角，空间列近似相关，条件数升高；
* **近共线**：所有点位于一条直线，空间 3 列（$1,x,y$）秩为 2，加温度列后总秩仍为 3，
  直接秩亏（实验四：rank=3，条件数 ∞，测试 RMSE 30.39 μm）；
* **均匀网格/优化布局**：覆盖行程、温度交错，条件数较低。

### 10.4 检查清单

1. `rank(X) == 4`；
2. 温度水平数 ≥ 2 且跨度足够；
3. 每个温度水平测量次数 ≥ 2；
4. 位置在设计允许范围内；
5. 归一化条件数尽量小（如 < 10 为良好）；
6. 测量次数足够（本工程下限 12，推荐 30–60）。

---

## 11. 多目标优化与 Pareto 最优

### 11.1 三个目标

标定方案 $S$（测量条件集合）：

$$
\begin{aligned}
f_1(S) &= \text{独立验证集上的补偿 RMSE} && \text{(越小越好)}\\
f_2(S) &= |S| = \text{标定测量次数} && \text{(越小越好)}\\
f_3(S) &= \kappa(\tilde X(S)) = \text{归一化设计矩阵条件数} && \text{(越小越好)}
\end{aligned}
$$

约束：

* $|S| \in [12,80]$；
* $X(S)$ 列满秩；
* 位置在标定允许范围内；
* 温度条件足以辨识热漂移参数；
* 不超过测量预算。

### 11.2 Pareto 支配

对全部最小化目标：

$$
a\prec b \iff \forall j,\ f_j(a)\le f_j(b)\ \text{且}\ \exists j,\ f_j(a)<f_j(b).
$$

非支配解：候选集中不被任何其他候选支配的解。Pareto 前沿 = 全部非支配解的集合。

### 11.3 非支配排序

逐步剥离法：

1. 在未排序候选集中找全部非支配解，赋 rank 0；
2. 移除它们，对剩余集合重复，得到 rank 1,2,…。

代码：`src/pareto.py:50` `non_dominated_mask`、`src/pareto.py:71` `non_dominated_sort`。

> **重要限定**：本工程只对 72 个有限候选方案做非支配筛选，得到的是**候选集内的
> 近似前沿**，不能称为全局 Pareto 最优解。

### 11.4 加权折中决策

先对每个目标做 min-max 归一化：

$$
\tilde f_j(S)=\frac{f_j(S)-\min_{S'}f_j(S')}{\max_{S'}f_j(S')-\min_{S'}f_j(S')},
$$

再最小化加权和：

$$
S^\star = \arg\min_S \sum_{j=1}^{3} w_j\tilde f_j(S),\qquad
w=(0.6,0.2,0.2)\ \text{(均衡偏好)}.
$$

权重体现工程偏好，本项目还做了精度优先、成本优先、稳定性优先的敏感性分析
（`results/tables/pareto_weight_sensitivity.csv`）。加权和法的局限：无法覆盖非凸前沿、
权重选择具有主观性，因此报告必须说明所选权重与折中依据。

代码：`src/pareto.py:140` `choose_weighted_compromise`；
实验：`experiments/run_pareto.py:82`。

### 11.5 单目标优化、加权决策与 Pareto 多目标优化的区别

| 层次 | 做法 | 本工程对应 |
|---|---|---|
| 单目标优化 | 固定其他目标，只最小化一个标量目标 | 固定预算下最小化 $f_1$；贪心条件数方案最小化 $f_3$ |
| 加权目标决策 | 事先给定权重，把多目标压成标量后选一个解 | 在前沿上按 $w=(0.6,0.2,0.2)$ 选折中；权重敏感性分析 |
| Pareto 多目标优化 | 先保留全部非支配解，不提前压成单目标 | 72 个候选的支配判断、非支配排序与前沿保存 |

三者的关系是：**Pareto 筛选提供候选折中集合 → 加权决策在集合中选一个工程方案**；
单目标优化只是这个框架在固定预算或单指标偏好下的特例。工程报告必须区分这三层，
不能把“加权选出的一个点”说成“多目标优化的全部结论”，也不能把候选集前沿说成
全局 Pareto 最优。

---

## 12. 蒙特卡洛仿真与统计评价

### 12.1 误差指标

对第 $i$ 个评价点，径向误差

$$
e_i=\sqrt{e_{x,i}^2+e_{y,i}^2}.
$$

$$
\begin{aligned}
\text{RMSE} &= \sqrt{\frac{1}{N}\sum_i e_i^2}
= \sqrt{\frac{1}{N}\sum_i(e_{x,i}^2+e_{y,i}^2)},\\
\text{MAE} &= \frac{1}{N}\sum_i e_i,\\
\text{P95} &= \text{径向误差的 95\% 分位数},\\
\text{Max} &= \max_i e_i.
\end{aligned}
$$

### 12.2 参数估计误差

本工程使用归一化参数向量误差

$$
e_\theta = \frac{\|\hat\theta-\theta\|_2}{\|\theta\|_2},
$$

避免不同单位系数直接平均。逐系数绝对误差表见
`results/tables/baseline_parameter_estimates.csv`。

### 12.3 置信区间

对 $m$ 个独立随机种子的指标样本：

$$
\bar x \pm t_{1-\alpha/2,\,m-1}\frac{s}{\sqrt{m}},
$$

其中 $s$ 为样本标准差。代码：`src/metrics.py:128` `summarize_samples`。

### 12.4 配对对照与 t 检验

所有方法在**相同随机种子、相同标定数据**上评价，差值

$$
d_k = \text{RMSE}_A^{(k)}-\text{RMSE}_B^{(k)}
$$

消除“种子难易程度”带来的方差。配对 t 检验：

$$
t=\frac{\bar d}{s_d/\sqrt{m}},\qquad
\text{df}=m-1.
$$

代码：`src/metrics.py:206` `paired_t_test`。实验一 OLS−SVD 的 p≈0.28（无显著差异，
实质数值相同），Huber−OLS 的 p=9.1×10⁻⁸（显著改善）。

### 12.5 防止数据泄漏与挑种子

* 标定候选池、验证集、测试集空间位置互不重合（`build_world` 断言检查）；
* 测试集不参与方案生成、f1 计算、权重选择；
* 种子固定为 0–19，不根据结果剔除任何种子；
* 失败/无优势结果如实报告（如 Pareto 推荐方案测试精度未显著优于均匀方案）。

---

## 13. 模型假设与真实物理的差距

| 模型成分 | 简化假设 | 真实设备可能需要 |
|---|---|---|
| 一阶几何误差 | 线性、时不变 | 二次/高阶多项式、分区间分段模型 |
| 温度 | 单点ΔT、均匀、线性漂移 | 多测点热场、热网络/状态空间、滞后 |
| 噪声 | 独立高斯 + 稀疏异常 | 相关噪声、非高斯、周期误差 |
| 误差 | 静态 | 速度/加速度相关动态误差、反向间隙 |
| 标定 | 一次性离线 | 在线标定、漂移监测与自适应更新 |
| 补偿 | 仿射逆映射 | 迭代学习控制、前馈+反馈复合控制 |

实验六量化了其中一种失配的代价：加入约 12 μm 量级的二阶项后，OLS 的测试 RMSE
由 1.585 μm 升至 2.088 μm（+31.8%）。因此本项目的定位是：**在模型成立的工作区间内
提供清晰、可解释、可复现的基线算法**，而不是宣称适用于所有工况。

---

## 14. 公式—代码对照表

| 数学内容 | 代码位置 |
|---|---|
| 误差模型 / 单位 | `src/error_model.py:265` `LinearErrorModel` |
| 设计矩阵 | `src/error_model.py:324` |
| 仿射映射 | `src/error_model.py:353`、`src/error_model.py:338` |
| 测量生成 | `src/simulation.py:145` `generate_measurements` |
| OLS | `src/least_squares.py:202` `solve_ols` |
| SVD 伪逆 | `src/least_squares.py:219` `solve_svd` |
| 秩/条件数/奇异值 | `src/least_squares.py:87` `design_diagnostics` |
| 可辨识性 | `src/least_squares.py:313` `check_identifiability` |
| Huber 损失/权重 | `src/robust_estimation.py:57,65` |
| MAD 尺度 | `src/robust_estimation.py:87` |
| IRLS | `src/robust_estimation.py:145` |
| 逆映射补偿 | `src/compensation.py:53` `compensated_commands` |
| 补偿评价 | `src/compensation.py:198` `evaluate_compensation` |
| 方案约束 | `src/calibration_design.py:40,235` |
| 贪心条件数 | `src/calibration_design.py:500` |
| Pareto | `src/pareto.py:41,50,71,140` |
| 指标/CI/配对检验 | `src/metrics.py:42,128,206` |
