| layout | scheme_name | n_measurements | rank | full_column_rank | condition_number | condition_number_normalized | valid | violations |
|---|---|---|---|---|---|---|---|---|
| 均匀网格 | uniform_n50 | 50 | 4 | True | 400.7911 | 6.3733 | True |  |
| 随机分布 | random_n50 | 50 | 4 | True | 430.1826 | 6.6959 | True |  |
| 局部聚集 | clustered_n50 | 50 | 4 | True | 215.8485 | 7.4157 | True |  |
| 近共线 | near_collinear_n48 | 48 | 3 | False | inf | inf | False | 设计矩阵秩 3/4 不满列秩 |
| 优化后布局 | optimized_n50 | 50 | 4 | True | 196.6261 | 3.8878 | True |  |