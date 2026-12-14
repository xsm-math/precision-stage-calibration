"""精密运动平台几何误差辨识与定位补偿算法包。

模块结构
--------
* error_model      : 参数化误差模型、单位转换、仿射映射；
* simulation       : 合成测量数据生成、目标点集与数据划分；
* least_squares    : OLS 与显式 SVD 伪逆辨识；
* robust_estimation: Huber 损失、IRLS 鲁棒估计、SciPy 交叉验证；
* compensation     : 仿射逆变换补偿与真实定位误差评价；
* calibration_design: 标定候选池、约束、随机/均匀/贪心条件数方案；
* pareto           : Pareto 支配、非支配排序与加权折中决策；
* metrics          : RMSE/MAE/P95/最大误差、参数误差与置信区间；
* visualization    : 中文图表生成。
"""

__version__ = "1.0.0"

__all__ = [
    "error_model",
    "simulation",
    "least_squares",
    "robust_estimation",
    "compensation",
    "calibration_design",
    "pareto",
    "metrics",
    "visualization",
]
