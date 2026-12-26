# B3 光滑温跃层提取与四年训练报告

## 1. 版本定位

B3 是在 B2 基础上新增的温跃层版本：

- 保留 B2 的 100 个空间段；
- 替换 B2 的逐点最大梯度后直接平均深度；
- 新增稳健去尖峰和时间-空间联合高斯光滑；
- 输出光滑后的逐段逐日温跃层深度；
- 使用 B3 数据重新训练 2022–2025 年 PINN；
- 生成多种温跃层图和速度场备选图。

B3 不修改原始 PINN 微分方程，只修改数据准备和可视化。

## 2. B3 数据流程

### 2.1 原始剖面

输入：

~~~text
data/B2/raw/<year>_0_150.nc
~~~

使用变量：

~~~text
thetao, so, uo, vo
~~~

### 2.2 原始温跃层深度

首先按 B2 方式计算：

~~~text
z_raw = max(|dT/dz|) 所在的深度层中点
~~~

该结果保留为对照，不直接作为最终入参。

### 2.3 去尖峰

对 z_raw 按时间方向做 5 天 nan-median 滤波：

~~~text
z_med(t) = median(z_raw(t-2 ... t+2))
~~~

如果某一天与短期中值偏离超过 18 m，则将其视为孤立尖峰并替换为局部中值。

### 2.4 平滑

使用归一化三维高斯滤波：

~~~text
sigma_time  = 5.0 天
sigma_space = 1.8 个网格
~~~

即在时间、纬度和经度三个方向同时平滑。

归一化高斯的作用是：

- 有效格点参与加权；
- 陆地和缺测格点不会被误当作 0 m；
- 平滑后仍保持海洋掩膜；
- 最终深度限制在 5–120 m。

### 2.5 输出

每年输出：

~~~text
data/B3/<year>/processed_data_mean.csv
data/B3/<year>/thermocline_depth_field.nc
data/B3/<year>/thermocline_depth_segments.csv
data/B3/<year>/smoothing_diagnostics.json
~~~

标准训练入参为 100 段 × 214 天，共 21,400 行。

## 3. 光滑性验证

指标定义：

- 空间粗糙度：相邻网格点温跃层深度差的平均绝对值；
- 时间粗糙度：相邻日期温跃层深度差的平均绝对值；
- 段粗糙度：相邻日期 segment 深度差的平均绝对值；
- 保真 RMSE：光滑深度与原始最大梯度深度的差异。

| 年份 | 原始深度均值 | B3 平滑深度均值 | 保真 RMSE | 空间粗糙度降低 | 时间粗糙度降低 | 段粗糙度降低 |
|---|---:|---:|---:|---:|---:|---:|
| 2022 | 28.83 m | 29.86 m | 9.08 m | 64.0% | 79.0% | 84.2% |
| 2023 | 27.29 m | 30.48 m | 8.02 m | 58.3% | 73.0% | 79.0% |
| 2024 | 28.74 m | 31.36 m | 7.32 m | 58.7% | 64.4% | 71.8% |
| 2025 | 31.54 m | 34.16 m | 9.25 m | 58.0% | 73.8% | 78.5% |

结论：

- 空间方向粗糙度降低约 58–64%；
- 时间方向粗糙度降低约 64–79%；
- segment 曲线粗糙度降低约 72–84%；
- 平均深度仍保持在约 30–34 m；
- 保真 RMSE 约 7–9 m，说明保留了原始季节变化和主要空间结构。

## 4. 温跃层图

每一年生成以下图：

- data/B3/<year>/fig/thermocline_compare_raw_smooth.png
- data/B3/<year>/fig/thermocline_monthly_smooth_panels.png
- data/B3/<year>/fig/thermocline_surface_3d.png
- data/B3/<year>/fig/thermocline_segment_time_series.png
- data/B3/<year>/fig/thermocline_hovmoller.png
- data/B3/<year>/fig/thermocline_visual_styles.png

快捷总览：

- outputs/B3/fig/thermocline_contact_sheet.png
- outputs/B3/fig/field_contact_sheet.png

跨年图：

- data/B3/fig/thermocline_multiyear_fields.png
- data/B3/fig/thermocline_multiyear_time_series.png
- data/B3/fig/thermocline_smoothness_summary.png

其中：

- compare 图展示原始、平滑和差异；
- monthly 图展示 3–9 月月度平均场；
- 3d 图展示三维温跃层曲面；
- segment_time_series 图展示代表段的原始与平滑时间序列；
- hovmoller 图展示经度-时间演化；
- visual_styles 图给出三种不同绘图风格。

## 5. PINN 训练结果

训练策略继续使用 exp_15：

~~~text
epochs=6000
seed=42
loss-mode=tail
tail-alpha=1.0
b0-mode=field
data-weight=400
dir-weight=1
phys-weight=12
cont-weight=5
geo-weight=0.2
act-weight=1
static-weights
omega0=30
width=128
layers=3
lr-decay=cosine
~~~

四年测试集结果：

| 年份 | R²_u | R²_v | 斜率_u | 斜率_v | 动量失衡_u | 动量失衡_v | 连续性失衡 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2022 | 0.942 | 0.891 | 0.936 | 0.891 | 0.0670 | 0.0619 | 0.0529 |
| 2023 | 0.903 | 0.940 | 0.914 | 0.945 | 0.0427 | 0.0458 | 0.0436 |
| 2024 | 0.908 | 0.944 | 0.916 | 0.942 | 0.0414 | 0.0463 | 0.0454 |
| 2025 | 0.920 | 0.959 | 0.922 | 0.968 | 0.0245 | 0.0249 | 0.0444 |

四年均满足：

~~~text
R2_u >= 0.90
R2_v >= 0.89
~~~

## 6. 速度场图

每年生成 7 种备选速度场图，位于：

~~~text
outputs/B3/<year>/exp_15/fig_fields/
~~~

包括：

- field_A_filled_contour_quiver.png：填色等值场 + 矢量箭头；
- field_B_streamplot.png：流线图；
- field_C_components_and_error.png：u、v、速度、误差四联图；
- field_D_error_alternatives.png：带符号误差和绝对矢量误差；
- field_E_speed_surface_3d.png：三维速度曲面；
- field_F_visual_styles.png：三种不同绘图风格；
- field_G_period_mean_quiver.png：全时段平均速度场；
- field_H_truth_vs_pred_speed.png：真实与预测速度场左右对比；
- field_I_truth_vs_pred_components.png：真实与预测 u、v、speed 分量对比。

跨年速度场图：

- outputs/B3/fig/field_multiyear_period_mean.png
- outputs/B3/fig/field_multiyear_period_mean_error.png

## 7. 训练命令

~~~powershell
$env:PYTHONIOENCODING='utf-8'
& 'E:/envs/Anaconda3/envs/mar_PINN-2/python.exe' scripts/training/train_all_years.py --years 2022 2023 2024 2025 --data-root data/B3 --out-root outputs/B3 --device cuda:0 --exp exp_15 --post
~~~

## 8. 全量预测命令

~~~powershell
foreach ($y in 2022,2023,2024,2025) {
  & 'E:/envs/Anaconda3/envs/mar_PINN-2/python.exe' scripts/analysis/predict_full.py --model outputs/B3/$y/exp_15/model_final.pt --train-csv data/B3/$y/processed_data_mean_train.csv --input-csv data/B3/$y/processed_data_mean.csv --output outputs/B3/$y/exp_15/full_field_prediction.csv --device cuda:0
}
~~~

## 9. 绘图命令

温跃层图：

~~~powershell
foreach ($y in 2022,2023,2024,2025) {
  & 'E:/envs/Anaconda3/envs/mar_PINN-2/python.exe' scripts/plots/plot_b3_thermocline.py --year $y
}
& 'E:/envs/Anaconda3/envs/mar_PINN-2/python.exe' scripts/plots/plot_b3_multiyear.py
~~~

速度场图：

~~~powershell
foreach ($y in 2022,2023,2024,2025) {
  & 'E:/envs/Anaconda3/envs/mar_PINN-2/python.exe' scripts/plots/plot_field_alternatives.py --run outputs/B3/$y/exp_15 --outdir outputs/B3/$y/exp_15/fig_fields
}
& 'E:/envs/Anaconda3/envs/mar_PINN-2/python.exe' scripts/plots/plot_field_multiyear.py
~~~

## 10. 合理性判断

B3 的平滑是有限度的：

- 不使用固定常数替代温跃层；
- 不跨陆地区域外推；
- 时间平滑窗口为 5 天量级，空间平滑为约 2 个网格；
- 原始季节变化仍保留；
- 深度平滑前后差异 RMSE 为约 7–9 m；
- 模型 R2 在四年均超过 0.89。

因此 B3 可以理解为：

> 在保留 B2 空间结构和原始季节变化的前提下，去除最大梯度算法产生的孤立尖峰，并让温跃层深度场在空间和时间上更连续、更适合可视化。

## 11. 已知限制

- B3 仍是数据预处理版本，不改变物理方程；
- 平滑参数是根据 2023 结果比较后选定的，不是唯一最优参数；
- 若研究目标转向更细尺度日变化，应减小 sigma_time 和 sigma_space；
- 若后续更换原始区域或网格，应重新检查平滑尺度和掩膜范围。


## 12. exp_11 与 exp_15 随机切分对照（2023）

数据使用随机切分的 data/B3/2023，训练/测试为 17,120/4,280 行。exp_11 使用默认 baseline 损失、默认动态权重；exp_15 使用 tail 损失、强数据项和静态权重。两者均使用 seed=42。

| 指标 | exp_11 | exp_15 | 变化 |
|---|---:|---:|---|
| R2_u | 0.5687 | 0.9032 | +0.3345 |
| R2_v | 0.5674 | 0.9402 | +0.3728 |
| MAE_u | 0.03868 | 0.01760 | 降低约 54.5% |
| MAE_v | 0.03540 | 0.01363 | 降低约 61.5% |
| slope_u | 0.5986 | 0.9137 | 更接近 1 |
| slope_v | 0.5169 | 0.9446 | 更接近 1 |
| 相对失衡_u | 0.2291 | 0.0427 | 降低约 81.4% |
| 相对失衡_v | 0.2763 | 0.0458 | 降低约 83.4% |
| 连续性相对失衡 | 0.1338 | 0.0436 | 降低约 67.4% |

结论：在同样的随机切分数据上，exp_15 的精度、幅度恢复和相对物理一致性都优于 exp_11。exp_11 未达到 R2 >= 0.8，exp_15 达到。

对照文件：

- outputs/B3/2023/exp11_vs_exp15.csv
- outputs/B3/2023/exp11_vs_exp15.md
- outputs/B3/2023/comparison_fig/tail_comparison.png


## 附录：垂直速度梯度输出

新增输出：

- fig/wz_scatter_compare.png
- fig/wz_error_hist.png
- fig/wz_metrics.txt
- wz_comparison.csv

其中 dw/dz = -(du/dx + dv/dy)，真实值和预测值使用同一套局部有限差分算子。
