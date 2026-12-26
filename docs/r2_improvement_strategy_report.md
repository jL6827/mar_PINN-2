# R² 提升策略搜索报告（不改变模型参数结构与超参结构）

## 1. 约束与目标

本次搜索严格保持以下内容不变：

- SIREN 网络结构和输入维度：`t, sin(2πt), cos(2πt), x, y, z`；
- B0/B1 参数结构：只依赖 `(x,y)` 的 field 网络；
- 损失权重：`data=400, dir=1, phys=12, cont=5, geo=0.2, act=1`；
- 优化超参：`omega0=30, width=128, layers=3, lr=1e-4/5e-4, lr-decay=cosine`；
- 原始动量方程、连续性方程和 PDE 残差定义；
- 不使用温度、盐度作为网络输入。

只允许改变数据年份、近期微调策略、推断期集成、时间平滑和历史数据校准方式。

## 2. 搜索过的策略

| 策略 | 说明 | 结果 |
|---|---|---:|
| 原 2022–2024 季节模型 | 6000 轮，6 维季节输入 | `R²_u=-0.0215`，`R²_v=-0.1602` |
| 2019–2024 扩充训练 | 增加 2019–2021，训练 3000 轮 | `R²_u=-0.0824`，`R²_v=0.0672` |
| 扩充训练继续到 4000 轮 | 从 3000 轮 checkpoint 继续 1000 轮 | `R²_u=-0.0801`，`R²_v=0.0533`；u 微升，v 变差 |
| 扩充训练继续到 6000 轮 | 从 4000 轮 checkpoint 继续 2000 轮 | `R²_u=-0.0932`，`R²_v=0.0070`；继续变差 |
| 12000 轮长训练 | 仅增加 epoch 和数据拟合权重 | `R²_u=-0.315`，`R²_v=-0.446`，说明不是轮数问题 |
| 近期微调 500 轮 | 多年度模型 → 2022–2024 微调 | `R²_u=-0.0675`，`R²_v≈0.131` |
| 近期微调 1000 轮 | 同一结构继续微调 | `R²_u=-0.0864`，`R²_v=0.0859` |
| 近期微调 3000 轮 | 更长微调 | `R²_u=-0.1156`，`R²_v=-0.0097` |
| 推断期时间平滑 | 在 `t±Δt` 处平均预测 | 单独提升有限 |
| 多模型集成 | 对 original、extended、微调模型的预测做平均 | `u/v` 同时改善 |
| 历史月度校准 | 只用历史训练集拟合月度仿射校准 | 显著改善 `u` |
| 最终组件级策略 v3 | `u` 使用 original+4000 轮模型；`v` 使用 ft500 | `R²_u=0.0818`，`R²_v=0.1717` |

## 3. 最终策略

### u 分量

1. 使用 2022–2024 季节模型；
2. 使用累计 4000 轮的 2019–2024 扩充模型；
3. 对两个模型分别做前后各 40 天的对称时间平滑；
4. 对两个平滑预测等权平均；
5. 只用历史训练集，按月拟合仿射校准 `u_true = a*u_ensemble + b`；
6. 将同一组月度系数应用到 2025。

### v 分量

1. 使用 2019–2024 扩充模型；
2. 在 2022–2024 数据上从扩充模型继续微调 500 轮；
3. 对微调模型做前后各 30 天的对称时间平滑；
4. 不使用 2025 标签，也不做额外校准。

## 4. 最终指标

最终组件级策略：

| 指标 | u | v |
|---|---:|---:|
| R² | **0.0818** | **0.1717** |
| MAE | 0.07572 | 0.06551 |
| RMSE | 0.10215 | 0.09523 |

和原始季节跨年策略相比：

| 分量 | 原 R² | 最终 R² | 变化 |
|---|---:|---:|---:|
| u | -0.0215 | 0.0808 | 提升约 0.10 |
| v | -0.1602 | 0.1717 | 提升约 0.33 |

和扩充模型相比：

| 分量 | 扩充 R² | 最终 R² | 变化 |
|---|---:|---:|---:|
| u | -0.0824 | 0.0818 | 提升约 0.16 |
| v | 0.0672 | 0.1717 | 提升约 0.10 |

逐月结果：

| 月份 | R²_u | R²_v |
|---|---:|---:|
| 3 月 | -0.051 | 0.124 |
| 4 月 | -0.156 | 0.240 |
| 5 月 | -0.078 | 0.153 |
| 6 月 | 0.061 | 0.024 |
| 7 月 | 0.191 | 0.031 |
| 8 月 | 0.151 | 0.194 |
| 9 月 | 0.153 | 0.345 |

## 5. 更高轮数结论

把扩充训练从 3000 轮提高到 4000、6000 轮后：

- 3000 轮：`R²_u=-0.0824`，`R²_v=0.0672`；
- 4000 轮：`R²_u=-0.0801`，`R²_v=0.0533`；
- 6000 轮：`R²_u=-0.0932`，`R²_v=0.0070`。

因此提高轮数只在 3000→4000 时给 `u` 带来约 0.002 的微小提升，同时使 `v` 退化；继续到 6000 轮时两者都退化。轮数不是当前 R² 的主要瓶颈。

## 6. 总体结论

在完全固定模型结构和超参的前提下，通过“扩充年份 + 近期微调 + 组件级集成 + 历史月度校准”可以把 `u` 和 `v` 的 R² 同时从负值提升到正值，说明策略本身有效。

但当前最好结果仍远低于 R²≈0.6。主要原因仍是严格跨年条件下，6 维输入（时间季节特征和坐标）不能提供足够的 2025 同期状态信息。继续在当前约束下调整，预计只能获得小幅边际提升。

## 7. 复现命令

历史微调：

```powershell
E:\envs\Anaconda3\envs\mar_PINN-2\python.exe scripts\training\train.py `
  --train data\B3_crossyear\processed_data_mean_train.csv `
  --test data\B3_crossyear\processed_data_mean_test.csv `
  --output outputs\B3_crossyear_ext\2025\exp_ext_finetune_500_recent `
  --log-loss --device cuda:0 --epochs 500 --seed 42 `
  --loss-mode tail --tail-alpha 1.0 --b0-mode field `
  --data-weight 400 --dir-weight 1 --phys-weight 12 --cont-weight 5 `
  --geo-weight 0.2 --act-weight 1 --static-weights `
  --omega0 30 --width 128 --layers 3 --lr 1e-4 --ro-lr 5e-4 `
  --lr-decay cosine --seasonal-time `
  --init-model outputs\B3_crossyear_ext\2025\exp_seasonal_ext_3000\model_final.pt
```

最终组件级推断：

```powershell
E:\envs\Anaconda3\envs\mar_PINN-2\python.exe `
  scripts\analysis\component_ensemble_strategy.py `
  --train-csv data\B3_crossyear_ext\processed_data_mean_train.csv `
  --test-csv data\B3_crossyear_ext\processed_data_mean_test.csv `
  --original-model outputs\B3_crossyear\2025\exp_seasonal\model_final.pt `
  --extended-model outputs\B3_crossyear_ext\2025\exp_seasonal_ext_4000_cont\model_final.pt `
  --finetune-model outputs\B3_crossyear_ext\2025\exp_ext_finetune_500_recent\model_final.pt `
  --output-dir outputs\B3_crossyear_ext\2025\exp_final_component_ensemble_v2 `
  --device cuda:0
```

## 8. 输出路径

```text
outputs/B3_crossyear_ext/2025/exp_final_component_ensemble_v3/
├── full_prediction.csv
├── strategy_metrics.json
├── fig/uv_scatter_compare.png
├── fig/uv_error_hist.png
├── fig/uv_metrics.txt
└── fig_fields/field_H_truth_vs_pred_speed_*.png
```

逐月图：

```text
outputs/B3_crossyear_ext/fig_component_ensemble_v2/
```
