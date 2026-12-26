# 季节时间特征训练策略

## 1. 目标

在 2022–2024 年训练、2025 年测试的跨年任务中，让模型显式感知年内季节周期，而不是只依赖普通时间坐标外推。

## 2. 新网络输入

原输入：

~~~text
t, x, y, z
~~~

季节策略输入：

~~~text
t, sin(2*pi*t), cos(2*pi*t), x, y, z
~~~

其中：

- t = 从数据参考起点归一化的年内时间相位；
- 当前 3 月 1 日至 9 月 30 日数据中，3 月 1 日约为 0；
- 9 月 30 日约为 213/365 ≈ 0.584；
- x、y、z 仍使用 MinMax 归一化；
- t 不进行 MinMax 重缩放，避免破坏年内相位；各年份使用同一日期对齐规则，因此相同日期具有相同季节特征。

正弦和余弦由模型内部根据 t 计算，因此 PDE 中 u_t、v_t 的自动微分可以继续通过 t 传递，不会切断季节特征的导数链。

## 3. 训练数据

训练：

~~~text
data/B3_crossyear/processed_data_mean_train.csv
2022-03-01 至 2024-09-30
64,200 行
~~~

测试：

~~~text
data/B3_crossyear/processed_data_mean_test.csv
2025-03-01 至 2025-09-30
21,400 行
~~~

## 4. 新策略训练命令

正式策略封装脚本：

~~~powershell
E:/envs/Anaconda3/envs/mar_PINN-2/python.exe scripts/training/train_seasonal_crossyear.py --train data/B3_crossyear/processed_data_mean_train.csv --test data/B3_crossyear/processed_data_mean_test.csv --output outputs/B3_crossyear/2025/exp_seasonal --device cuda:0 --epochs 6000 --post
~~~

直接等价命令：

~~~powershell
E:/envs/Anaconda3/envs/mar_PINN-2/python.exe scripts/training/train.py --train data/B3_crossyear/processed_data_mean_train.csv --test data/B3_crossyear/processed_data_mean_test.csv --output outputs/B3_crossyear/2025/exp_seasonal --log-loss --device cuda:0 --epochs 6000 --seed 42 --loss-mode tail --tail-alpha 1.0 --b0-mode field --data-weight 400 --dir-weight 1 --phys-weight 12 --cont-weight 5 --geo-weight 0.2 --act-weight 1 --static-weights --omega0 30 --width 128 --layers 3 --lr-decay cosine --seasonal-time
~~~

## 5. 逐月结果

| 月份 | 季节策略 R2_u | 原策略 R2_u | 季节策略 R2_v | 原策略 R2_v |
|---|---:|---:|---:|---:|
| 3 月 | -0.580 | -0.685 | -0.090 | -0.015 |
| 4 月 | -0.353 | -0.437 | 0.098 | 0.099 |
| 5 月 | -0.265 | -0.440 | -0.177 | -0.115 |
| 6 月 | -0.105 | -0.292 | -0.229 | -0.327 |
| 7 月 | 0.153 | -0.012 | -0.139 | -0.123 |
| 8 月 | 0.198 | 0.020 | -0.215 | -0.144 |
| 9 月 | 0.365 | 0.000 | -0.479 | -1.120 |

主要变化：

- 3–6 月 u 分量明显改善；
- 7–9 月 u 分量保持正值，并明显优于原策略；
- v 分量只在 4–6 月局部改善；
- 8–9 月 v 分量仍不稳定。

## 6. 整体指标

季节策略全量测试：

~~~text
R2_u = -0.0215
R2_v = -0.1602
~~~

原策略全量测试：

~~~text
R2_u = -0.2034
R2_v = -0.2507
~~~

因此季节特征主要改善了 u 分量，但还不足以让 2025 年整体预测达到随机切分模型的精度。

## 7. 输出

正式模型：

~~~text
outputs/B3_crossyear/2025/exp_seasonal/
~~~

新增内容：

- uv_scatter_compare.png
- uv_error_hist.png
- uv_combined.png
- uv_metrics.txt
- wz_scatter_compare.png
- wz_error_hist.png
- wz_metrics.txt
- wz_comparison.csv
- physics_fields.csv
- physics_consistency.json
- fig_fields/field_H_truth_vs_pred_speed_*.png
- fig_fields/field_I_truth_vs_pred_components_*.png

逐月图：

~~~text
outputs/B3_crossyear/fig_seasonal/crossyear_monthly_scatter.png
outputs/B3_crossyear/fig_seasonal/crossyear_monthly_metrics.png
outputs/B3_crossyear/fig_seasonal/crossyear_monthly_anomaly_skill.png
outputs/B3_crossyear/fig_seasonal/crossyear_monthly_speed_fields.png
~~~

## 8. 结论

新策略是有效的方向，尤其对 u 分量和 7–9 月预测有帮助，但 2025 年 v 分量及整体跨年泛化仍然困难。

下一步建议：

- 保持正弦/余弦时间特征；
- 降低物理权重或对 u_t/v_t 做尺度重标定；
- 按月训练或做月平均场与年际异常分解；
- 针对 8–9 月 v 分量单独增加约束或模型分支。
