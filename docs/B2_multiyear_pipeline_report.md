# B2 逐年数据管线与模型训练报告（2022–2025）

按 B2 方案执行：**从原始再分析数据定位温跃层 → 生成与 2023 原有数据同等规模（100 段 × 214 天）的数据 → 重算 2023 → 切分 → 按 exp_15 策略训练**。
- 新数据：`data/B2/<year>/`（**不覆盖**任何既有数据）
- 新模型：`outputs/B2/<year>/exp_15/`（**不覆盖** `outputs/2023/exp_15`）
- 2026 年：按指示**暂缓**（MY 仅到 2026-06-23，ANFC 到 2026-09-21，本年 9 月下旬尚未生成）

---

## 1. 数据源与可比性验证

| 项目 | 内容 |
|---|---|
| 数据集 | `cmems_mod_glo_phy_my_0.083deg_P1D-m`（GLORYS12V1 多年度再分析，1/12°，日均） |
| 原 2023 数据来源 | MathSim 记录为 `cmems_mod_glo_phy_myint_0.083deg_P1D-m`（interim，**已退役**） |
| **等价性验证** | 对 2023-03-01 同一区域逐点比对：`my` 与 MathSim 保存的 `myint` 原始数据 **MAE = 0、max\|diff\| = 0**（2385 点 × 4 变量）→ `my` 可无缝替代 `myint` |
| 区域 | 经度 22–26°E、纬度 34.5–35.75°N（与 MathSim 过滤范围一致） |
| 深度 | **0–150 m**（必须覆盖完整温跃层；若只取 40–120 m，`\|dT/dz\|` 极大值会被上边界截断） |
| 时间 | 每年 3 月 1 日 – 9 月 30 日，214 天 |
| 变量 | `thetao, so, uo, vo` |

下载命令（`download_raw_years.py`，使用 marine_env）：

```powershell
& 'E:\envs\Anaconda3\envs\marine_env\python.exe' download_raw_years.py --years 2022 2023 2024 2025
# 输出 data/B2/raw/<year>_0_150.nc（4 个文件，各约 18 MB）
```

## 2. 温跃层定位

对每个 (时间, 纬度, 经度) 求垂向温度梯度 `|dT/dz|`，取**最大梯度层的中点深度**作为该点当日的温跃层深度（24 层深度剖面 0.5–130.7 m）。

典型剖面（2023-08-28）：

| 位置 | 混合层 | 最大梯度 | 温跃层深度 |
|---|---|---|---|
| 34.50°N, 22.00°E | 27.5 °C（0–11 m） | −0.505 °C/m | **18.5 m** |
| 35.08°N, 22.67°E | 27.6 °C（0–8 m） | −0.693 °C/m | **13.5 m** |
| 35.75°N, 26.00°E | 26.4 °C（0–15 m） | −0.336 °C/m | **21.6 m** |

逐年检测统计（原始格点）：2022 均值 23.8 m、2023 24.2 m、2024 24.4 m、2025 25.3 m；P90 约 51.6 m。

## 3. 空间分段（100 段，跨年共用）

- 有效水平格点：**681/784**（克里特岛及邻近陆地被掩膜），四年掩膜**完全一致**（差异 0 格点）→ 可共用一套分段。
- 对 681 个有效格点做**确定性 k-means（K=100，10×10 均匀种子初始化）**，按质心纬度、经度排序编号 1…100，平均每段 6.8 个格点。
- 划分结果保存为 `data/B2/segments.csv`，四年复用（保证**同一 segment_id 对应同一位置**，跨年可比）。

## 4. 段级聚合规则

| 量 | 定义 |
|---|---|
| 段经纬度 | 段内格点经纬度的均值（年际固定） |
| **段深度** | **当年**该段温跃层深度（段内所有格点、所有日期）的均值 → 每个段在该年内不随时间变化（与 2023 数据格式一致） |
| 段变量 | 段内各格点在“该段深度”处**垂向线性插值**后的段内均值（so / thetao / uo / vo） |

质量过滤：剔除缺测；温度 ∈ [−2, 40] °C、盐度 ∈ [0, 50] PSU；有效格点比例 0.866。

**规模核对**：每年 `100 段 × 214 天 = 21,400 行`，与 `processed_data_mean.csv`（原 2023）完全同规模；无缺失值。

## 5. 切分（与 data/2023 同格式）

`prepare_year_data.py` 把段级文件转换为训练/测试集：补 `date`、`t_numeric`（距当年 3/1 天数，0…213），去掉 `segment_id`，**80/20 随机划分（seed=42）**：

```
data/B2/<year>/processed_data_mean.csv         21400 行（段级，含 segment_id）
data/B2/<year>/processed_data_mean_train.csv   17120 行（80%）
data/B2/<year>/processed_data_mean_test.csv     4280 行（20%）
列：date, t_numeric, latitude, longitude, depth, so, thetao, uo, vo
```

## 6. 训练配置（沿用 exp_15）

```powershell
& 'E:\envs\Anaconda3\envs\mar_PINN-2\python.exe' train_all_years.py `
  --years 2023 2022 2024 2025 --data-root data\B2 --out-root outputs\B2 --device cuda:0 --post
```

等价单年命令（exp_15 参数，来自 `outputs/2023/exp_15/training_summary.txt`）：

```powershell
scripts/training/train.py --train data\B2\<year>\processed_data_mean_train.csv --test data\B2\<year>\processed_data_mean_test.csv `
  --output outputs\B2\<year>\exp_15 --log-loss --device cuda:0 --epochs 6000 --seed 42 `
  --loss-mode tail --tail-alpha 1.0 --b0-mode field `
  --data-weight 400 --dir-weight 1 --phys-weight 12 --cont-weight 5 --geo-weight 0.2 --act-weight 1 `
  --static-weights --omega0 30 --width 128 --layers 3 --lr-decay cosine
```

参数物理含义（与 B2 数据的对应关系）：`phys=12` 强约束动量方程（`∂t u + (u·∇)u + Ro·u + (g⊗g)·u + f ẑ×u`）；`cont=5` 约束水平不可压；`data=400` 为温跃层处观测速度的置信度；`b0-mode field` 让 B0/B1 随水平位置缓变以承载残余流；`tail-alpha=1.0` 强调强流样本；`epochs=6000` 固定。

## 7. 训练结果

| 年份 | R²_u | R²_v | MAE_u | MAE_v | 矢量 MAE | RMSE_u | RMSE_v | 斜率_u | 斜率_v | 动量相对失衡_u | 动量相对失衡_v | 连续性相对失衡 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2022 | 0.906 | 0.872 | 0.0173 | 0.0175 | 0.0273 | 0.0233 | 0.0236 | 0.911 | 0.873 | 0.0193 | 0.0225 | 0.0148 |
| 2023（重算） | 0.872 | 0.871 | 0.0217 | 0.0203 | 0.0331 | 0.0312 | 0.0299 | 0.888 | 0.888 | 0.0135 | 0.0139 | 0.0103 |
| 2024 | 0.837 | 0.879 | 0.0235 | 0.0209 | 0.0351 | 0.0321 | 0.0299 | 0.867 | 0.888 | 0.0150 | 0.0178 | 0.0127 |
| 2025 | 0.871 | 0.901 | 0.0290 | 0.0238 | 0.0416 | 0.0393 | 0.0335 | 0.891 | 0.916 | 0.0127 | 0.0117 | 0.0153 |

**四年 R² 均在 0.83–0.91（≥ 0.8）**，回归斜率 0.87–0.92（无幅度收缩/拖尾），物理一致性优异：动量相对失衡 0.013–0.022、连续性 0.010–0.015（若按同一指标衡量，原 2023 数据训练的模型为 0.103 / 0.216）。

学到的参数：

| 年份 | Ro | f | B0 均值 / 标准差 | B1 均值 / 标准差 |
|---|---|---|---|---|
| 2022 | 0.0795 | +0.0145 | +0.278 / 0.137 | +0.163 / 0.167 |
| 2023 | 0.0757 | +0.0480 | +0.262 / 0.267 | +0.158 / 0.172 |
| 2024 | 0.0601 | −0.0463 | +0.014 / 0.247 | +0.189 / 0.253 |
| 2025 | 0.0784 | +0.0281 | +0.078 / 0.233 | +0.499 / 0.299 |

> 提示：`Ro` 与 `f` 在不同年份间差异较大（Ro 0.060–0.080，f −0.046–+0.048），与既有分析一致——它们与 θ/η 网络权重存在尺度冗余，**不宜直接当作物理常数解读**。

汇总表：`outputs/B2/b2_year_summary.csv`；图表：各年 `outputs/B2/<year>/exp_15/uv_diagnostics.png`、`fig/uv_scatter_compare.png`、`fig/panel_B0_B1_fields.png`，跨年对比 `outputs/B2/fig/tail_comparison.png`。

## 8. 与原有 2023 数据的差异（重要）

新 B2 数据的**段深度约为 3–39 m（中位 ~24 m）**，而原 `data/2023` 的深度为 **72–90 m**。原因：

- 原数据的深度来源不明（MathSim 未保留生成脚本）。其温跃层提取使用了 `max_gradient` 与 `peak_detection` 两种判据且拟合 R²≈0，且保留下来的 `thermocline_points.csv` 中出现 380 m 的“跃层峰值”，说明**深部次级梯度峰被误判**；72–90 m 正处于该次级梯度区，属**非物理的主跃层**。
- B2 采用 0–150 m 完整剖面的最大梯度判据，定位到的是**季节性温跃层**（典型 13–30 m），物理上更合理。

因此：新数据与原 2023 数据**不可直接混用比较**；本报告中的 2023 为**重算版**（`data/B2/2023`），与原 `data/2023` 并列存在、互不覆盖。

## 9. 复现步骤

```powershell
# 1) 下载原始数据（marine_env）
& 'E:\envs\Anaconda3\envs\marine_env\python.exe' download_raw_years.py --years 2022 2023 2024 2025
# 2) 温跃层定位 + 100 段聚合（逐年份；共享分段由首次运行生成 data/B2/segments.csv）
& 'E:\envs\Anaconda3\envs\marine_env\python.exe' extract_thermocline_b2.py --year 2022
& 'E:\envs\Anaconda3\envs\marine_env\python.exe' extract_thermocline_b2.py --year 2023
& 'E:\envs\Anaconda3\envs\marine_env\python.exe' extract_thermocline_b2.py --year 2024
& 'E:\envs\Anaconda3\envs\marine_env\python.exe' extract_thermocline_b2.py --year 2025
# 3) 切分（80/20，字段与命名同 data/2023）
foreach ($y in 2022,2023,2024,2025) {
  & 'E:\envs\Anaconda3\envs\mar_PINN-2\python.exe' prepare_year_data.py --input "data\B2\$y\processed_data_mean.csv" --year $y --out-root data\B2
}
# 4) 训练 + 导出 + 物理一致性 + 出图
& 'E:\envs\Anaconda3\envs\mar_PINN-2\python.exe' train_all_years.py --years 2022 2023 2024 2025 --data-root data\B2 --out-root outputs\B2 --device cuda:0 --post
```

## 10. 产物清单

| 路径 | 内容 |
|---|---|
| `data/B2/raw/<year>_0_150.nc` | 原始再分析数据（0–150 m，214 天） |
| `data/B2/segments.csv` | 100 段划分定义（segment_id、成员格点索引、经纬度） |
| `data/B2/<year>/processed_data_mean.csv` | 段级数据（21,400 行，100 段 × 214 天） |
| `data/B2/<year>/processed_data_mean_train.csv` / `_test.csv` | 训练/测试集（17,120 / 4,280 行） |
| `outputs/B2/<year>/exp_15/` | 模型、预测、物理场、诊断、图表（结构同 `outputs/2023/exp_15`） |
| `outputs/B2/b2_year_summary.csv` | 四年指标与参数汇总 |
| `outputs/B2/fig/tail_comparison.png` | 四年散点/误差-速度对比 |

## 11. 注意事项

- 每 100 段中有 1 段（同一段，四年一致）的温跃层深度 < 10 m，属表层日变化层导致的浅层极值；其余段深度分布正常（P10 约 18–22 m，P90 约 30–32 m）。
- 2026 待 MY 产品覆盖到 9 月下旬后可补做（预计 2026 年底）；届时只需运行下载 + 提取 + 切分 + 训练四步。
- 若需与原 2023 结果对比，请在**同一深度定义**下重算双方数据后再比较。
