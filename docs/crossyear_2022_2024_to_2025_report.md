# 2022–2024 训练、2025 年逐月预测报告

## 1. 实验设置

- 训练：2022、2023、2024 年完整 3 月 1 日–9 月 30 日；
- 测试：2025 年完整 3 月 1 日–9 月 30 日；
- 训练样本：64,200 行；
- 测试样本：21,400 行；
- 时间特征：年内季节日序 0–213；
- 网络：exp_15 结构；
- PDE：未修改。

这不是“2025 年末期外推”，而是：

> 用前三年完整季节训练，预测 2025 年同季节各月。

数据与输出：

~~~text
data/B3_crossyear/
outputs/B3_crossyear/2025/exp_15/
~~~

## 2. 逐月预测指标

| 月份 | R2_u | R2_v | RMSE_u | RMSE_v | 矢量 MAE | 2025 u 异常 z | 2025 v 异常 z |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3 月 | -0.685 | -0.015 | 0.1456 | 0.1093 | 0.1412 | +0.372 | -0.164 |
| 4 月 | -0.437 | 0.099 | 0.1288 | 0.1186 | 0.1426 | +0.438 | -0.330 |
| 5 月 | -0.440 | -0.115 | 0.1064 | 0.0921 | 0.1147 | +0.355 | -0.225 |
| 6 月 | -0.292 | -0.327 | 0.0948 | 0.1120 | 0.1157 | -0.010 | -0.327 |
| 7 月 | -0.012 | -0.123 | 0.1013 | 0.1109 | 0.1232 | -0.018 | -0.268 |
| 8 月 | 0.020 | -0.144 | 0.1068 | 0.0965 | 0.1205 | -0.088 | -0.070 |
| 9 月 | -0.000 | -1.120 | 0.1261 | 0.1662 | 0.1678 | -0.066 | -0.150 |

## 3. 全年合并结果

2025 年 3–9 月合并测试：

- R2_u = -0.203；
- R2_v = -0.251；
- RMSE_u = 0.1169 m/s；
- RMSE_v = 0.1170 m/s。

因此，虽然 8 月等少数月份有一些局部稳定信号，但跨年整体预测仍未达到可接受的泛化水平。

## 4. 哪些月份相对稳定

相对稳定的是：

### 8 月

- R2_u = 0.020；
- R2_v = -0.144；
- 2025 年 u、v 相对 2022–2024 同月均值的异常最小；
- 说明 8 月仍保留一定的跨年份季节规律。

### 7 月

- R2_u = -0.012；
- R2_v = -0.123；
- u 分量接近零解释力；
- 异常 z 约 -0.02 和 -0.27；
- 说明 u 偏稳定，v 仍受年际差异影响。

### 4 月 v 分量

- R2_v = 0.099；
- 是全年 v 分量中最好的月份之一；
- 但 u 分量 R2_u = -0.437，说明东西向流场受 2025 年春季异常影响较大。

## 5. 哪些月份受异常影响大

### 3–5 月 u 分量

2025 年 3–5 月 u 异常 z 分别为：

~~~text
+0.372, +0.438, +0.355
~~~

同时：

- 3 月 R2_u = -0.685；
- 4 月 R2_u = -0.437；
- 5 月 R2_u = -0.440。

这说明 2025 年春季东西向流速相对 2022–2024 年气候均值明显偏移，模型没有预测到这个异常。

### 6 月

6 月：

- R2_u = -0.292；
- R2_v = -0.327；
- v 的 2025 异常 z = -0.327。

因此 6 月整体受 v 分量异常影响较大。

### 9 月

9 月：

- R2_u ≈ 0；
- R2_v = -1.120；
- 矢量 MAE 达到 0.1678 m/s。

这是全年最差的月份。说明 2025 年 9 月流速场与 2022–2024 年同月规律差异最大，尤其南北向流速。

## 6. 细化边界

进一步用 7 天滚动和 10 天窗口分析后，主要边界如下：

- 4 月 10 日–5 月 9 日：v 分量较稳定，R2_v 约 0.11–0.27；同期 u 分量仍不稳定。
- 5 月 10 日–6 月 28 日：u、v 多数窗口同时不稳定，是最明显的失稳段。
- 7 月 9 日–8 月 17 日：u 分量最稳定，R2_u 约 0.00–0.08，v 仍偏弱。
- 8 月 18 日–8 月 27 日：两个分量同时回落，属于短期过渡边界。
- 8 月 28 日–9 月 6 日：u 分量短暂稳定，v 仍不稳定。
- 9 月 7 日以后：v 分量快速恶化，10 天窗口 R2_v 降至 -0.48、-1.41、-2.01。

因此，更细的边界可以概括为：

~~~text
v 相对稳定区：4 月 10 日–5 月 9 日
u 相对稳定区：7 月 9 日–8 月 17 日
明显失稳区：5 月 10 日–6 月 28 日
v 快速崩塌区：9 月 7 日以后
~~~

细化结果文件：

- outputs/B3_crossyear/boundary_refined/daily_metrics.csv
- outputs/B3_crossyear/boundary_refined/rolling7_metrics.csv
- outputs/B3_crossyear/boundary_refined/window10_boundaries.csv

细化图：

- outputs/B3_crossyear/boundary_refined/refined_boundary_7day.png
- outputs/B3_crossyear/boundary_refined/refined_boundary_10day_classes.png
- outputs/B3_crossyear/boundary_refined/refined_boundary_spatial_map.png

## 6. 异常与预测能力的关系

可以概括为：

| 月份 | 主要问题 | 判断 |
|---|---|---|
| 3 月 | u 异常偏正 | 春季 u 受异常影响大 |
| 4 月 | u 异常偏正，v 相对好 | u 不稳定，v 较稳定 |
| 5 月 | u 异常偏正 | u 不稳定 |
| 6 月 | v 异常偏负 | 主要受 v 异常影响 |
| 7 月 | 异常小但精度有限 | 相对稳定 |
| 8 月 | 异常最小 | 最稳定的月份 |
| 9 月 | v 分量严重失配 | 最不稳定 |

结论：

- **8 月最稳定**；
- **7 月次之**；
- **4 月 v 分量相对稳定**；
- **3–5 月 u 分量、6 月 v 分量、9 月 v 分量受 2025 年异常影响最大**；
- 模型有一定的季节规律学习能力，但对 2025 年局部年际异常仍缺乏解释能力。

## 7. 图表

逐月散点图：

~~~text
outputs/B3_crossyear/fig/crossyear_monthly_scatter.png
~~~

逐月 R2/RMSE：

~~~text
outputs/B3_crossyear/fig/crossyear_monthly_metrics.png
~~~

异常幅度与预测能力：

~~~text
outputs/B3_crossyear/fig/crossyear_monthly_anomaly_skill.png
~~~

逐月速度场：

~~~text
outputs/B3_crossyear/fig/crossyear_monthly_speed_fields.png
~~~

单日多风格场图：

~~~text
outputs/B3_crossyear/2025/exp_15/fig_fields/
~~~

## 8. 命令

准备数据：

~~~powershell
E:/envs/Anaconda3/envs/mar_PINN-2/python.exe scripts/data_prep/prepare_crossyear.py --train-years 2022 2023 2024 --test-year 2025 --source-root data/B3 --out-root data/B3_crossyear
~~~

训练：

~~~powershell
E:/envs/Anaconda3/envs/mar_PINN-2/python.exe scripts/training/run_train_env.py --train data/B3_crossyear/processed_data_mean_train.csv --test data/B3_crossyear/processed_data_mean_test.csv --output outputs/B3_crossyear/2025/exp_15 --log-loss --device cuda:0 --epochs 6000 --seed 42 --loss-mode tail --tail-alpha 1.0 --b0-mode field --data-weight 400 --dir-weight 1 --phys-weight 12 --cont-weight 5 --geo-weight 0.2 --act-weight 1 --static-weights --omega0 30 --width 128 --layers 3 --lr-decay cosine
~~~

逐月汇总：

~~~powershell
E:/envs/Anaconda3/envs/mar_PINN-2/python.exe scripts/analysis/summarize_crossyear_months.py --run outputs/B3_crossyear/2025/exp_15 --out outputs/B3_crossyear/monthly_metrics.csv
~~~

逐月绘图：

~~~powershell
E:/envs/Anaconda3/envs/mar_PINN-2/python.exe scripts/plots/plot_crossyear_months.py --run outputs/B3_crossyear/2025/exp_15 --monthly-csv outputs/B3_crossyear/monthly_metrics.csv --outdir outputs/B3_crossyear/fig
~~~


## 附录：垂直速度梯度输出

新增输出：

- fig/wz_scatter_compare.png
- fig/wz_error_hist.png
- fig/wz_metrics.txt
- wz_comparison.csv

其中 dw/dz = -(du/dx + dv/dy)，真实值和预测值使用同一套局部有限差分算子。

## 9. 综合诊断图

逐月真实/预测空间场与 u/v 散点已合并为一张图：

outputs/B3_crossyear/fig/crossyear_monthly_combined.png

