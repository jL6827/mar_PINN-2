# 扩充训练集后的季节跨年训练报告

## 1. 本次调整

在原有季节时间策略基础上，不再新增温度、盐度作为网络输入，而是通过增加训练年份扩充训练集：

- 原训练集：2022–2024，64,200 行；
- 新训练集：2019–2024，128,400 行；
- 测试集仍为 2025-03-01 至 2025-09-30，共 21,400 行；
- 网络输入仍为：`t, sin(2*pi*t), cos(2*pi*t), x, y, z`；
- B0/B1 仍为只依赖 `(x,y)` 的 field 网络；
- 原始动量方程、连续性方程和物理残差定义均未修改。

新增年份原始数据来自 Copernicus Marine `cmems_mod_glo_phy_my_0.083deg_P1D-m`。下载和温跃层提取后，使用与 2022–2025 相同的 B3 平滑温跃层流程，生成：

```text
data/B3/2019/
data/B3/2020/
data/B3/2021/
```

合并数据位于：

```text
data/B3_crossyear_ext/processed_data_mean_train.csv
data/B3_crossyear_ext/processed_data_mean_test.csv
```

## 2. 训练策略与参数物理意义

正式策略封装脚本：

```powershell
E:\envs\Anaconda3\envs\mar_PINN-2\python.exe `
  scripts\training\train_extended_seasonal_crossyear.py `
  --train data\B3_crossyear_ext\processed_data_mean_train.csv `
  --test data\B3_crossyear_ext\processed_data_mean_test.csv `
  --output outputs\B3_crossyear_ext\2025\exp_seasonal_ext_3000 `
  --device cuda:0 --epochs 3000 --post
```

主要参数：

| 参数 | 值 | 物理/训练含义 |
|---|---:|---|
| `data-weight` | 400 | 数据项权重最高，要求预测速度贴近日均再分析速度；过大时会牺牲 PDE 一致性并加重跨年过拟合。 |
| `phys-weight` | 12 | 动量方程残差权重，约束预测场满足原始运动方程。 |
| `cont-weight` | 5 | 连续性方程残差权重，约束水平速度散度接近零。 |
| `dir-weight` | 1 | 速度方向一致性，改善散点中方向错误。 |
| `geo-weight` | 0.2 | 温跃层几何约束，约束 Z0 的空间梯度与结构。 |
| `act-weight` | 1 | 防止 theta/eta 衰减项被完全压成零。 |
| `omega0` | 30 | SIREN 第一层频率；越高可表达越细的时空结构，也越容易过拟合训练年份。 |
| `width/layers` | 128 / 3 | 主网络宽度和隐藏层数；网络容量受限于 6 维输入信息量。 |
| `epochs` | 3000 | 六年的样本量约为原来的两倍，因此 3000 轮的数据暴露量与原来 2022–2024 训练 6000 轮接近。 |
| `lr-decay=cosine` | — | 学习率余弦退火，后期降低更新幅度，避免末期振荡。 |
| `seasonal-time` | 开启 | 通过 `sin(2*pi*t)`、`cos(2*pi*t)` 表达年内季节性。 |

## 3. 结果对比

| 模型 | R²_u | R²_v | MAE_u | MAE_v | RMSE_u | RMSE_v |
|---|---:|---:|---:|---:|---:|---:|
| 2022–2024，季节策略 6000 轮 | -0.021 | -0.160 | 0.0798 | 0.0781 | 0.1077 | 0.1127 |
| 2022–2024，12000 轮长训练 | -0.315 | -0.446 | 0.0889 | 0.0862 | 0.1222 | 0.1258 |
| 2019–2024，扩充训练 3000 轮 | -0.082 | **0.067** | 0.0833 | 0.0688 | 0.1109 | 0.1011 |

扩充年份后，`v` 分量由负 R² 提升为正 R²，说明增加年份对经向速度的季节统计有一定帮助；但 `u` 分量仍未转正，整体没有达到 R²≈0.6。

逐月结果：

| 月份 | R²_u | R²_v |
|---|---:|---:|
| 3 月 | -0.251 | 0.150 |
| 4 月 | -0.276 | 0.260 |
| 5 月 | -0.261 | 0.139 |
| 6 月 | -0.201 | -0.161 |
| 7 月 | 0.002 | -0.189 |
| 8 月 | -0.057 | -0.029 |
| 9 月 | 0.062 | 0.147 |

## 4. 为什么 R²=0.6 没有实现

这不是单纯的训练轮数不足。12000 轮对照中，训练数据项从约 0.0063 降到 0.0025，但 2025 测试 R² 反而从季节模型的约 -0.02/-0.16 降到 -0.315/-0.446，表明模型在增加数据拟合能力的同时，学到了更多年份内特有的细节，没有转化为 2025 的可迁移信息。

补充的年度留一测试也显示：只使用 `t、x、y、z` 和季节正弦/余弦时，不同测试年份的线性基准 R² 只有约 0–0.15；2025 的月平均气候态预测 R² 接近 0。换句话说，当前输入无法解释 2025 年大部分点位速度异常的方差。

因此，在当前“严格不把 2025 标签放入训练”的条件下，R²≈0.6 不可达。可选的下一步是：

1. 若目标是拟合 2025，而不是跨年泛化，将 2025 纳入训练后评估；
2. 改用月平均场、年际异常或区域平均等更低噪声的目标；
3. 增加与 2025 同期可观测、且不依赖 2025 标签的辅助物理量，但这会改变当前输入假设；
4. 采用分月模型、强正则化或早停，但预计只能小幅提高，难以单独达到 0.6。

## 5. 输出

模型和评估：

```text
outputs/B3_crossyear_ext/2025/exp_seasonal_ext_3000/
```

主要文件：

```text
full_prediction.csv
physics_fields.csv
physics_consistency.json
fig/uv_scatter_compare.png
fig/uv_error_hist.png
fig/uv_metrics.txt
fig/wz_scatter_compare.png
fig/wz_error_hist.png
fig/wz_metrics.txt
fig_fields/field_H_truth_vs_pred_speed_*.png
fig_fields/field_I_truth_vs_pred_components_*.png
```

逐月图：

```text
outputs/B3_crossyear_ext/fig_ext/crossyear_monthly_scatter.png
outputs/B3_crossyear_ext/fig_ext/crossyear_monthly_metrics.png
outputs/B3_crossyear_ext/fig_ext/crossyear_monthly_anomaly_skill.png
outputs/B3_crossyear_ext/fig_ext/crossyear_monthly_speed_fields.png
```

## 6. 结论

扩充到 2019–2024 是有效的稳健性尝试：它改善了 `v`，但没有解决 2025 年 `u` 与整体点位速度的可预测性问题。当前最合理的结论是：继续增加普通年份或单纯增加 epoch 不会把严格跨年 2025 测试的 R² 推到 0.6；需要改变评估目标或增加同时期可观测信息。
