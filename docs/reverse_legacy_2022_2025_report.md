# Legacy 逆向数据与 2022–2025 训练报告

## 1. 目标与结论

本报告记录从原 2023 processed_data_mean.csv 与 GLORYS12V1 原始剖面反推 legacy-compatible 聚合规则，并据此重算 2022–2025、重新训练 PINN 的完整过程。

结论先行：

- 原预处理脚本未在 MathSim、VSCode 历史、Office 文档或本地项目目录中保留，因此无法做到逐语句还原。
- 旧文件不是简单的“0–150 m 最大温度梯度中点”规则。旧段深度为 72.2–90.1 m（均值 80.14 m），而最大梯度中点约 24–26 m，二者不可比。
- 数据反推中最稳定的是：旧 2023 深度的全局均值与相对表层降温 5.45 °C 的温跃层底层深度一致（均值 80.02 m）。
- 旧 100 个段坐标是空间均值/嵌入坐标，不保证落在原始网格点上；因此使用 2023 旧文件的 100 个 anchor 作为固定段坐标，并用段级仿射校准恢复旧的后处理偏置。
- 在 2023 上按 (time, segment_id) 对齐，最终重建 RMSE 为：so 0.0152、thetao 0.1081 °C、uo 0.00977 m/s、vo 0.01042 m/s；深度与旧文件完全一致。

> 严格意义：这是“行为等价的逆向重建”，不是原始脚本的逐字恢复。其作用是生成与旧数据同规模、同空间锚点、同统计尺度的逐年数据；不能据此断言旧代码就是 5.45 °C 阈值。

## 2. 逆向算法

实现文件：scripts/data_prep/reverse_legacy_thermocline.py

步骤：

1. 读取原始 0–150 m 日均场，水平范围 23–26°E、34.5–35.75°N。
2. 逐 (time, lat, lon) 找到温度首次满足 T(z) <= T(0.494 m) - 5.45 °C 的深度；在相邻两层间线性插值。
3. 对全年、全部有效剖面的阈值深度求均值，得到该年的深度基准；段深度的空间形态由 2023 参考 anchor 恢复，并叠加年度深度平移。
4. 在该深度对 so、thetao、uo、vo 做垂向线性插值，并形成区域平均时间序列。
5. 以原 2023 processed_data_mean.csv 为参考，对每个变量和每个 segment 拟合仿射校准 legacy = a * reconstructed + b。
6. 将 2023 校准系数应用到 2022、2024、2025；段深度保留旧 2023 的空间形态，并叠加各年推断深度相对 2023 的平移量。

该校准只作用于数据准备，不进入 core/physics_model.py，原始动量方程和连续性方程未修改。

## 3. 数据生成命令

~~~powershell
$env:PYTHONIOENCODING='utf-8'

# 2023：拟合逆向校准并生成新副本，不覆盖 MathSim 原文件
& 'E:/envs/Anaconda3/envs/marine_env/python.exe' scripts/data_prep/reverse_legacy_thermocline.py --year 2023

# 2022/2024/2025：复用 2023 逆向校准
foreach ($y in 2022,2024,2025) {
  & 'E:/envs/Anaconda3/envs/marine_env/python.exe' scripts/data_prep/reverse_legacy_thermocline.py --year $y --calibration data/legacy/calibration_2023.json
}

# 80/20 随机切分，字段和数量同原 data/2023
foreach ($y in 2022,2023,2024,2025) {
  & 'E:/envs/Anaconda3/envs/mar_PINN-2/python.exe' scripts/data_prep/prepare_year_data.py --input data/legacy/$y/processed_data_mean.csv --year $y --out-root data/legacy
}
~~~

生成规模：每年 100 段 × 214 天 = 21,400 行；切分后训练 17,120 行、测试 4,280 行。

## 4. 2023 与旧 processed_data_mean 对比

按 (time, segment_id) 严格对齐：

| 字段 | RMSE | MAE | 偏差 |
|---|---:|---:|---:|
| so | 0.01517 PSU | 0.01145 | ~0 |
| thetao | 0.10807 °C | 0.08106 | ~0 |
| uo | 0.00977 m/s | 0.00749 | ~0 |
| vo | 0.01042 m/s | 0.00815 | ~0 |
| depth | 0 m | 0 m | 0 |

对照旧 B2 方案的差异来源：B2 段深度约 18.6 ± 1.3 m，legacy 旧文件约 80.14 ± 3.72 m；深度口径不同，直接比较速度 RMSE 会失真。

## 5. 训练命令

固定 epochs=6000、seed=42。该命令同时完成训练、导出、物理一致性分析和出图：

~~~powershell
$env:PYTHONIOENCODING='utf-8'
& 'E:/envs/Anaconda3/envs/mar_PINN-2/python.exe' scripts/training/train_all_years.py --years 2022 2023 2024 2025 --data-root data/legacy --out-root outputs/legacy --device cuda:0 --exp exp_15 --post
~~~

单年等价训练命令：

~~~powershell
& 'E:/envs/Anaconda3/envs/mar_PINN-2/python.exe' scripts/training/train.py --train data/legacy/<year>/processed_data_mean_train.csv --test data/legacy/<year>/processed_data_mean_test.csv --output outputs/legacy/<year>/exp_15 --log-loss --device cuda:0 --epochs 6000 --seed 42 --loss-mode tail --tail-alpha 1.0 --b0-mode field --data-weight 400 --dir-weight 1 --phys-weight 12 --cont-weight 5 --geo-weight 0.2 --act-weight 1 --static-weights --omega0 30 --width 128 --layers 3 --lr-decay cosine
~~~

单年导出命令：

~~~powershell
& 'E:/envs/Anaconda3/envs/mar_PINN-2/python.exe' scripts/analysis/export_physics_params.py --input-csv data/legacy/<year>/processed_data_mean_test.csv --train-csv data/legacy/<year>/processed_data_mean_train.csv --model outputs/legacy/<year>/exp_15/model_final.pt --output-dir outputs/legacy/<year>/exp_15 --b0-mode field --omega0 30 --width 128 --layers 3
~~~

## 6. 训练参数的物理意义

- epochs=6000：固定优化预算，保证不同年份使用相同的收敛时间窗，便于比较物理残差。
- loss-mode=tail、tail-alpha=1.0：提高强流/尾部样本权重，抑制预测幅度收缩和散点拖尾。
- b0-mode=field：B0/B1 为仅依赖 (x,y) 的独立 SIREN 空间头；不依赖 t、z。其作用是将未解析的基础流/局地平均漂移从主干网络中分离，增强物理残差的可解释性。
- data-weight=400：要求预测拟合重建的 u/v 观测，但权重低于早期高数据依赖设置；数据项负责时变结构，物理项负责方程一致性。
- dir-weight=1：约束速度方向，避免仅拟合幅值。
- phys-weight=12：强约束动量残差，重点检验“原始微分方程模型”的理论一致性。
- cont-weight=5：约束连续性，抑制产生非物理的局部源汇。
- geo-weight=0.2：温跃层几何一致性弱约束，避免几何项压过动量主约束。
- act-weight=1：限制 theta/eta 激活幅度，减少网络把物理残差吸收到无约束自由度中。
- static-weights：固定损失权重，避免训练后半段动态调度改变优化目标。
- omega0=30、width=128、layers=3：SIREN 主干容量和频谱尺度；保持与 exp_15 一致。
- lr-decay=cosine：余弦退火到 10%，提高后期稳定性。

## 7. 训练与预测结果

指标来自各年 outputs/legacy/<year>/exp_15/fig/uv_metrics.txt 与 physics_consistency.json：

| 年份 | R²_u | R²_v | 矢量 MAE | RMSE_u | RMSE_v | 动量失衡_u | 动量失衡_v | 连续性失衡 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2022 | 0.922 | 0.942 | 0.00625 | 0.00565 | 0.00457 | 0.137 | 0.146 | 0.0119 |
| 2023 | 0.920 | 0.810 | 0.00915 | 0.00704 | 0.00854 | 0.123 | 0.271 | 0.0182 |
| 2024 | 0.920 | 0.826 | 0.00803 | 0.00576 | 0.00831 | 0.124 | 0.117 | 0.0302 |
| 2025 | 0.890 | 0.928 | 0.00924 | 0.00725 | 0.00803 | 0.0889 | 0.0740 | 0.0147 |

四年均满足 R²_u >= 0.89、R²_v >= 0.81。

模型参数摘要：

| 年份 | Ro | B0 均值 ± 标准差 | B1 均值 ± 标准差 | Z0 均值 ± 标准差 (m) |
|---|---:|---:|---:|---:|
| 2022 | 0.0609 | +0.0299 ± 0.0375 | +0.0233 ± 0.0450 | 74.21 ± 3.10 |
| 2023 | 0.0634 | -0.0236 ± 0.0420 | +0.0694 ± 0.0676 | 72.36 ± 3.57 |
| 2024 | 0.0615 | +0.0457 ± 0.0126 | +0.0147 ± 0.0154 | 73.57 ± 2.03 |
| 2025 | 0.0629 | +0.0667 ± 0.0734 | +0.1158 ± 0.0621 | 80.82 ± 3.37 |

## 8. 产物

- 数据：data/legacy/<year>/processed_data_mean.csv
- 切分：data/legacy/<year>/processed_data_mean_train.csv、_test.csv
- 诊断：data/legacy/<year>/reverse_diagnostics.json
- 2023 逆向对比图：data/legacy/2023/reverse_compare.png
- 汇总：data/legacy/legacy_reverse_summary.csv、outputs/legacy/legacy_year_summary.csv
- 跨年图：outputs/legacy/fig/tail_comparison.png
- 模型与预测：outputs/legacy/<year>/exp_15/
  - model_final.pt
  - full_prediction.csv
  - physics_fields.csv
  - physics_consistency.json
  - fig/uv_scatter_compare.png、fig/uv_combined.png、fig/panel_B0_B1_fields.png

## 9. 限制

- 原 legacy 脚本未保存，逆向规则是数据行为拟合结果；后续若找到原脚本，应以原脚本为准重新验证。
- 段级仿射校准由 2023 单年拟合，目标是与旧处理后结果保持同一统计尺度，不应把系数解释为新的物理定律。
- 2023 的 R²_v 为 0.810，虽满足 >0.8，但明显低于其他年份；后续若继续迭代，应优先针对 2023 的 v 分量做物理残差与数据权重的协同调整，而不是单独压低数据权重。
