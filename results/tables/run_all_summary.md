# 全流程实验汇总（自动生成）

- 生成时间：2026-11-30 22:37:22
- 配置文件：`configs\default.yaml`
- 随机种子：[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
- 计算环境：{'python': '3.14.7', 'numpy': '2.5.5', 'scipy': '1.18.1', 'pandas': '3.1.1', 'matplotlib': '3.11.2', 'pyyaml': '6.0.4'}
- 总耗时：17.9 s
- 数据划分：标定候选池 / 方案验证集 / 独立测试集在空间位置上互不重合，测试集不参与任何方案选择。

## 关键指标

| 实验 | 指标 | 数值 |
|---|---|---|
| 实验一 基础补偿 | protocol | 20 seeds, noise=0.5um, outlier=5%, 60 measurements |
| 实验一 基础补偿 | none_rmse_um | 8.704316294123762 |
| 实验一 基础补偿 | ols_rmse_um | 1.5846776556208138 |
| 实验一 基础补偿 | svd_rmse_um | 1.5846776556208169 |
| 实验一 基础补偿 | huber_rmse_um | 0.21288970456799308 |
| 实验一 基础补偿 | ols_improvement | 0.8179434659686458 |
| 实验一 基础补偿 | huber_improvement | 0.9755420532326342 |
| 实验一 基础补偿 | ols_vs_svd_max_abs_diff | 4.929390229335695e-14 |
| 实验一 基础补偿 | huber_vs_ols_p_value | 9.126755253869142e-08 |
| 实验五 多目标优化 | n_candidates | 72 |
| 实验五 多目标优化 | n_front | 11 |
| 实验五 多目标优化 | chosen_scheme | greedy_cond_n50 |
| 实验五 多目标优化 | chosen_budget | 50 |
| 实验五 多目标优化 | chosen_validation_f1_um | 1.5818450037896217 |
| 实验五 多目标优化 | chosen_condition_normalized | 3.887811535856034 |
| 实验五 多目标优化 | test_rmse_compromise_um | 1.738825531233872 |
| 实验五 多目标优化 | test_rmse_uniform_um | 1.5879279070278636 |
| 实验五 多目标优化 | test_rmse_greedy_um | 1.738825531233872 |
| 实验五 多目标优化 | test_rmse_best_random_um | 1.636931555428164 |
| 实验五 多目标优化 | compromise_vs_uniform_p_value | 0.4959731979921569 |
| 实验五 多目标优化 | min_budget_within_5pct | 40 |
| 实验二/三/四/六 鲁棒性 | outlier_0pct_OLS_rmse_um | 0.17890625970606897 |
| 实验二/三/四/六 鲁棒性 | outlier_20pct_OLS_rmse_um | 3.1594586434154275 |
| 实验二/三/四/六 鲁棒性 | outlier_20pct_Huber_rmse_um | 0.303246481127121 |
| 实验二/三/四/六 鲁棒性 | noise_0p1_OLS_rmse_um | 0.03578124418404094 |
| 实验二/三/四/六 鲁棒性 | noise_2p0_OLS_rmse_um | 0.7156256206196538 |
| 实验二/三/四/六 鲁棒性 | layout_uniform_OLS_rmse_um | 1.5879279070278636 |
| 实验二/三/四/六 鲁棒性 | layout_near_collinear_OLS_rmse_um | 30.393121909092276 |
| 实验二/三/四/六 鲁棒性 | layout_optimized_OLS_rmse_um | 1.738825531233872 |
| 实验二/三/四/六 鲁棒性 | mismatch_linear_truth_OLS_rmse_um | 1.5846776556208138 |
| 实验二/三/四/六 鲁棒性 | mismatch_nonlinear_truth_OLS_rmse_um | 2.088440757634627 |

## 实验一汇总（均值 ± 标准差）

| method | rmse_um_mean | rmse_um_std | p95_um_mean | max_um_mean | param_relative_error_mean |
|---|---|---|---|---|---|
| Huber | 0.2129 | 0.0724 | 0.3541 | 0.4339 | 0.1642 |
| None | 8.7043 | 1.8225e-15 | 12.0554 | 13.7061 | — |
| OLS | 1.5847 | 0.7774 | 2.7592 | 3.4195 | 1.2704 |
| SVD | 1.5847 | 0.7774 | 2.7592 | 3.4195 | 1.2704 |

### 实验一配对 t 检验

| metric | comparison | mean_diff | ci95_low | ci95_high | t_statistic | p_value | significant_at_0.05 |
|---|---|---|---|---|---|---|---|
| rmse_um | OLS - SVD | -3.0642e-15 | -8.8058e-15 | 2.6774e-15 | -1.1170 | 0.2779 | False |
| rmse_um | OLS - None | -7.1196 | -7.4835 | -6.7558 | -40.9547 | 5.3330e-20 | True |
| rmse_um | Huber - None | -8.4914 | -8.5253 | -8.4575 | -524.4885 | 5.3673e-41 | True |
| rmse_um | Huber - OLS | -1.3718 | -1.7164 | -1.0272 | -8.3312 | 9.1268e-08 | True |
| p95_um | OLS - SVD | -2.1005e-14 | -6.4970e-14 | 2.2959e-14 | -1.0000 | 0.3299 | False |
| p95_um | OLS - None | -9.2962 | -9.9426 | -8.6498 | -30.1003 | 1.7007e-17 | True |
| p95_um | Huber - None | -11.7013 | -11.7565 | -11.6462 | -443.9456 | 1.2746e-39 | True |
| p95_um | Huber - OLS | -2.4051 | -3.0190 | -1.7912 | -8.1997 | 1.1597e-07 | True |

## 实验五独立测试集评价（均值 ± 标准差）

| role | method | rmse_um_mean | rmse_um_std | p95_um_mean | max_um_mean |
|---|---|---|---|---|---|
| Pareto 折中方案 | OLS | 1.7388 | 1.0131 | 3.0075 | 3.7022 |
| 不补偿 | None | 8.7043 | 1.8225e-15 | 12.0554 | 13.7061 |
| 同预算均匀方案 | OLS | 1.5879 | 0.5882 | 2.7711 | 3.4935 |
| 同预算最佳随机方案 | OLS | 1.6369 | 0.5327 | 2.8669 | 3.5635 |
| 同预算贪心条件数方案 | OLS | 1.7388 | 1.0131 | 3.0075 | 3.7022 |

## 实验二/三/四/六汇总节选

### outlier

| outlier_fraction_target | method | rmse_um_mean | rmse_um_std | p95_um_mean | param_relative_error_mean |
|---|---|---|---|---|---|
| 0.0000 | Huber | 0.1848 | 0.0527 | 0.3057 | 0.1246 |
| 0.0000 | OLS | 0.1789 | 0.0483 | 0.2976 | 0.1251 |
| 0.0000 | SVD | 0.1789 | 0.0483 | 0.2976 | 0.1251 |
| 0.0500 | Huber | 0.2129 | 0.0724 | 0.3541 | 0.1642 |
| 0.0500 | OLS | 1.5847 | 0.7774 | 2.7592 | 1.2704 |
| 0.0500 | SVD | 1.5847 | 0.7774 | 2.7592 | 1.2704 |
| 0.1000 | Huber | 0.2424 | 0.0754 | 0.4102 | 0.1727 |
| 0.1000 | OLS | 2.2236 | 0.7830 | 3.7066 | 1.5211 |
| 0.1000 | SVD | 2.2236 | 0.7830 | 3.7066 | 1.5211 |
| 0.2000 | Huber | 0.3032 | 0.0970 | 0.5023 | 0.1886 |
| 0.2000 | OLS | 3.1595 | 0.7213 | 5.1609 | 2.2788 |
| 0.2000 | SVD | 3.1595 | 0.7213 | 5.1609 | 2.2788 |

### noise

| noise_level_um | method | rmse_um_mean | rmse_um_std | p95_um_mean | param_relative_error_mean |
|---|---|---|---|---|---|
| 0.1000 | Huber | 0.0370 | 0.0105 | 0.0611 | 0.0249 |
| 0.1000 | OLS | 0.0358 | 0.0097 | 0.0595 | 0.0250 |
| 0.1000 | SVD | 0.0358 | 0.0097 | 0.0595 | 0.0250 |
| 0.5000 | Huber | 0.1848 | 0.0527 | 0.3057 | 0.1246 |
| 0.5000 | OLS | 0.1789 | 0.0483 | 0.2976 | 0.1251 |
| 0.5000 | SVD | 0.1789 | 0.0483 | 0.2976 | 0.1251 |
| 1.0000 | Huber | 0.3696 | 0.1054 | 0.6113 | 0.2492 |
| 1.0000 | OLS | 0.3578 | 0.0967 | 0.5952 | 0.2502 |
| 1.0000 | SVD | 0.3578 | 0.0967 | 0.5952 | 0.2502 |
| 2.0000 | Huber | 0.7393 | 0.2108 | 1.2226 | 0.4985 |
| 2.0000 | OLS | 0.7156 | 0.1933 | 1.1903 | 0.5005 |
| 2.0000 | SVD | 0.7156 | 0.1933 | 1.1903 | 0.5005 |

### layout

| layout | method | rmse_um_mean | rmse_um_std | p95_um_mean | param_relative_error_mean |
|---|---|---|---|---|---|
| 优化后布局 | Huber | 0.2540 | 0.0733 | 0.4290 | 0.1001 |
| 优化后布局 | OLS | 1.7388 | 1.0131 | 3.0075 | 0.6916 |
| 优化后布局 | SVD | 1.7388 | 1.0131 | 3.0075 | 0.6916 |
| 均匀网格 | Huber | 0.2211 | 0.0569 | 0.3654 | 0.1398 |
| 均匀网格 | OLS | 1.5879 | 0.5882 | 2.7711 | 1.1169 |
| 均匀网格 | SVD | 1.5879 | 0.5882 | 2.7711 | 1.1169 |
| 局部聚集 | Huber | 0.5557 | 0.2005 | 0.9598 | 0.1808 |
| 局部聚集 | OLS | 3.5695 | 1.6588 | 6.1366 | 1.2236 |
| 局部聚集 | SVD | 3.5695 | 1.6588 | 6.1366 | 1.2236 |
| 近共线 | Huber | 22.3294 | 2.8931 | 42.9348 | 0.9361 |
| 近共线 | OLS | 30.3931 | 15.3801 | 57.7838 | 0.9994 |
| 近共线 | SVD | 30.3931 | 15.3801 | 57.7838 | 0.9994 |
| 随机分布 | Huber | 0.2232 | 0.0637 | 0.3767 | 0.1487 |
| 随机分布 | OLS | 1.6456 | 0.6395 | 2.9023 | 1.2628 |
| 随机分布 | SVD | 1.6456 | 0.6395 | 2.9023 | 1.2628 |

### mismatch

| scenario | method | rmse_um_mean | rmse_um_std | p95_um_mean | param_relative_error_mean |
|---|---|---|---|---|---|
| 二阶非线性真值（模型失配） | Huber | 1.3018 | 0.0250 | 2.4090 | 2.1642 |
| 二阶非线性真值（模型失配） | OLS | 2.0884 | 0.5884 | 3.7153 | 2.6290 |
| 二阶非线性真值（模型失配） | SVD | 2.0884 | 0.5884 | 3.7153 | 2.6290 |
| 线性真值（模型正确） | Huber | 0.2129 | 0.0724 | 0.3541 | 0.1642 |
| 线性真值（模型正确） | OLS | 1.5847 | 0.7774 | 2.7592 | 1.2704 |
| 线性真值（模型正确） | SVD | 1.5847 | 0.7774 | 2.7592 | 1.2704 |

## 输出文件

### 图表

- `results/figures/fig01_error_field_before.png`
- `results/figures/fig02_error_heatmap_before.png`
- `results/figures/fig03_error_field_before_after.png`
- `results/figures/fig04_error_heatmap_before_after.png`
- `results/figures/fig05_error_distribution.png`
- `results/figures/fig06_metrics_comparison.png`
- `results/figures/fig07_budget_vs_rmse.png`
- `results/figures/fig08_budget_vs_condition.png`
- `results/figures/fig09_pareto_front.png`
- `results/figures/fig10_scheme_layouts.png`
- `results/figures/fig11_singular_values.png`
- `results/figures/fig12_outlier_sensitivity_rmse.png`
- `results/figures/fig13_outlier_sensitivity_param.png`
- `results/figures/fig14_noise_sensitivity_rmse.png`
- `results/figures/fig15_noise_sensitivity_param.png`
- `results/figures/fig16_layout_singular_values.png`
- `results/figures/fig17_layout_condition_vs_rmse.png`
- `results/figures/fig18_layout_schemes.png`
- `results/figures/fig19_model_mismatch.png`

### 表格

- `results/tables/baseline_improvement.csv`
- `results/tables/baseline_paired_tests.csv`
- `results/tables/baseline_parameter_estimates.csv`
- `results/tables/baseline_summary.csv`
- `results/tables/layout_diagnostics.csv`
- `results/tables/layout_stability_summary.csv`
- `results/tables/mismatch_degradation.csv`
- `results/tables/model_mismatch_summary.csv`
- `results/tables/noise_sensitivity_summary.csv`
- `results/tables/outlier_sensitivity_summary.csv`
- `results/tables/pareto_budget_compromises.csv`
- `results/tables/pareto_budget_tradeoff.csv`
- `results/tables/pareto_cost_accuracy.csv`
- `results/tables/pareto_front.csv`
- `results/tables/pareto_paired_comparison.csv`
- `results/tables/pareto_test_summary.csv`
- `results/tables/pareto_weight_sensitivity.csv`

### 原始结果

- `results/raw/baseline_raw.csv`
- `results/raw/baseline_seed0_measurements.csv`
- `results/raw/layout_stability_raw.csv`
- `results/raw/model_mismatch_raw.csv`
- `results/raw/noise_sensitivity_raw.csv`
- `results/raw/outlier_sensitivity_raw.csv`
- `results/raw/pareto_candidates.csv`
- `results/raw/pareto_test_raw.csv`
