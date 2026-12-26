# exp_11 → exp_15 模型改动与训练报告

本报告记录从基线 `exp_11` 到最终版本 `exp_15` 的**全部改动、训练命令、参数物理含义、训练结果参数数值与指标**。

- 基线：`outputs/exp_11`（原始训练策略）
- 中间版本：`outputs/exp_12`（精度优先）、`outputs/exp_13`（物理优先）、`outputs/exp_14`（精简参数化）
- **最终版本：`outputs/exp_15`**（低数据权重 + B0/B1 空间场，固定 6000 epoch）
- 硬约束：**未修改任何原始微分方程**——`physics_model.compute_physics_residual` 的动量残差与连续性残差表达式逐字未动。

---

## 1. 从 exp_11 到 exp_15 的改动

### 1.1 解决的问题

**问题一：散点拖尾（预测幅度收缩）。** 基线 `exp_11` 的回归斜率 slope(pred~true) 仅 0.752(u)/0.531(v)，高速端 top10% 斜率进一步降到 0.626/0.269：大速度样本被系统性压幅，散点云右端偏离 1:1 线。根因是：① `value_loss` 给小速度样本 9 倍权重（0.9 vs 0.1）；② 数据项在总损失中几乎不起作用，方向项与物理残差主导优化；③ 动量残差含 `Ro·u`、`(g⊗g)·u` 等线性项，**幅度越小残差越小**，等价于持续施加减幅压力。

**问题二：物理一致性缺乏可信判据。** 单独看残差会被**退化解**欺骗——`exp_11` 残差最小（RMS 0.118/0.107），却是因为幅度被压小（R² 仅 0.66/0.47）。因此引入尺度无关的**相对失衡度** `rel = RMS(残差) / RMS(Σ|方程各项|)`，并要求 `R²` 同时达标（非退化）。

### 1.2 代码改动清单

| 文件 | 改动内容 |
|---|---|
| `core/losses.py` | `value_loss` 增加 `weight_mode`（`baseline`/`uniform`/`tail`）与 `tail_alpha`；`tail` 模式按流速幅度加权 `w = 1 + α·|speed|/mean(|speed|)` |
| `core/config.py` | `ModelConfig` 增加 `b0_mode`、`hidden_width`、`hidden_layers` |
| `core/physics_model.py` | B0/B1 支持三种参数化（`field` SIREN 空间场 / `affine` 一次函数 / `const` 常数）与 `compute_B0_B1()`；主干网络与 theta/eta/B0/B1 头真正使用 `config.omega_0`、宽度、层数（此前 `omega_0` 被硬编码为 30.0 忽略）；**PDE 残差未改** |
| `scripts/training/train.py` | 新增训练策略 CLI（见第 2 节），并把完整配置写入 `training_summary.txt` |
| `core/save_utils.py` | `physics_fields.csv` 增加 `B0`/`B1` 两列；`physics_scalars.json` 支持 const/affine 模式的系数输出 |
| `scripts/analysis/export_physics_params.py` | 导出 B0/B1 场；新增 `--b0-mode/--omega0/--width/--layers` 以匹配训练结构 |
| `core/compute_approximate_velocity.py` | 删除引用不存在属性的遗留死代码，仅保留 `compute_velocity` |
| `scripts/analysis/analyze_uv_tail.py`（新） | 量化拖尾：回归斜率、std 比、top 分位斜率/MAE、tail_score |
| `scripts/analysis/analyze_physics_consistency.py`（新） | 微分方程一致性：逐项残差 RMS、相对失衡度、R² 非退化性双判据 |
| `scripts/analysis/summarize_physics_validation.py`（新） | 合并精度与物理一致性，输出对照表（CSV/Markdown） |
| `scripts/plots/plot_tail_comparison.py`、`scripts/plots/plot_B0_B1_fields.py`（新） | 多版本拖尾对比图、B0/B1 空间场图 |

### 1.3 训练策略演进

| 运行 | data | dir | phys | cont | geo | act | 数值加权 | B0/B1 | epochs | lr 调度 |
|---|---|---|---|---|---|---|---|---|---|---|
| `exp_11`（基线） | 5 | 5–8（动态） | 4–5（动态） | 1–2（动态） | 0.2–0.5 | 5 | baseline（小速度 0.9 / 大速度 0.1） | field | 6000 | 无 |
| `exp_12`（精度优先） | 600 | 1 | 1 | 0.5 | 0.2 | 1 | tail α=0.7 | field | 12000 | 无 |
| `exp_13`（物理优先） | 800 | 1 | 12 | 5 | 0.2 | 1 | tail α=0.9 | field | 6000 | cosine |
| `exp_14`（精简参数化） | 600 | 1 | 12 | 5 | 0.2 | 0 | tail α=0.9 | affine（6 参数） | 6000 | cosine |
| **`exp_15`（最终）** | **400** | **1** | **12** | **5** | **0.2** | **1** | **tail α=1.0** | **field** | **6000** | **cosine** |

关键演进：**数据权重 5 → 600 → 800 → 600 → 400**（最终比物理优先版再降一半），**物理权重 4 → 1 → 12**（最终是基线的 3 倍、精度优先版的 12 倍），并关闭了原脚本在 epoch≥3000 后自动抬高 phys/dir 权重的调度（该调度会把模型推向"方向对、幅度小"的退化解）。

---

## 2. 训练命令

统一前置（中文 Windows 下避免 GBK 编码崩溃）：

```powershell
$env:PYTHONIOENCODING='utf-8'
```

**exp_12（精度优先，用于消除拖尾）**

```powershell
& 'E:\envs\Anaconda3\envs\mar_PINN-2\python.exe' scripts/training/train.py `
  --train data\processed_data_mean_train.csv --test data\processed_data_mean_test.csv `
  --output outputs\exp_12 --log-loss --device cuda:0 --epochs 12000 --seed 42 `
  --loss-mode tail --tail-alpha 0.7 --b0-mode field `
  --data-weight 600 --dir-weight 1 --phys-weight 1 --cont-weight 0.5 --geo-weight 0.2 --act-weight 1 `
  --static-weights --omega0 30 --width 128 --layers 3 --lr-decay cosine
```

**exp_13（物理优先）**

```powershell
& 'E:\envs\Anaconda3\envs\mar_PINN-2\python.exe' scripts/training/train.py `
  --train data\processed_data_mean_train.csv --test data\processed_data_mean_test.csv `
  --output outputs\exp_13 --log-loss --device cuda:0 --epochs 6000 --seed 42 `
  --loss-mode tail --tail-alpha 0.9 --b0-mode field `
  --data-weight 800 --dir-weight 1 --phys-weight 12 --cont-weight 5 --geo-weight 0.2 --act-weight 1 `
  --static-weights --omega0 30 --width 128 --layers 3 --lr-decay cosine
```

**exp_14（精简参数化，B0/B1 用一次函数）**

```powershell
& 'E:\envs\Anaconda3\envs\mar_PINN-2\python.exe' scripts/training/train.py `
  --train data\processed_data_mean_train.csv --test data\processed_data_mean_test.csv `
  --output outputs\exp_14 --log-loss --device cuda:0 --epochs 6000 --seed 42 `
  --loss-mode tail --tail-alpha 0.9 --b0-mode affine `
  --data-weight 600 --dir-weight 1 --phys-weight 12 --cont-weight 5 --geo-weight 0.2 --act-weight 0 `
  --static-weights --omega0 30 --width 128 --layers 3 --lr-decay cosine --ro-lr 1e-4
```

**exp_15（最终版本：低数据权重 + B0/B1 取 field）**

```powershell
& 'E:\envs\Anaconda3\envs\mar_PINN-2\python.exe' scripts/training/train.py `
  --train data\processed_data_mean_train.csv --test data\processed_data_mean_test.csv `
  --output outputs\exp_15 --log-loss --device cuda:0 --epochs 6000 --seed 42 `
  --loss-mode tail --tail-alpha 1.0 --b0-mode field `
  --data-weight 400 --dir-weight 1 --phys-weight 12 --cont-weight 5 --geo-weight 0.2 --act-weight 1 `
  --static-weights --omega0 30 --width 128 --layers 3 --lr-decay cosine
```

配套导出与出图：

```powershell
& 'E:\envs\Anaconda3\envs\mar_PINN-2\python.exe' scripts/analysis/export_physics_params.py `
  --input-csv data\processed_data_mean_test.csv --train-csv data\processed_data_mean_train.csv `
  --model outputs\exp_15\model_final.pt --output-dir outputs\exp_15 `
  --b0-mode field --omega0 30 --width 128 --layers 3

& 'E:\envs\Anaconda3\envs\mar_PINN-2\python.exe' scripts/analysis/analyze_physics_consistency.py `
  --model outputs\exp_15\model_final.pt --train-csv data\processed_data_mean_train.csv `
  --test-csv data\processed_data_mean_test.csv --device cpu --json outputs\exp_15\physics_consistency.json

& 'E:\envs\Anaconda3\envs\mar_PINN-2\python.exe' scripts/analysis/summarize_physics_validation.py `
  --runs outputs/exp_11 outputs/exp_12 outputs/exp_13 outputs/exp_14 outputs/exp_15 `
  --labels exp_11 exp_12 exp_13 exp_14 exp_15 --r2-min 0.8 `
  --csv outputs/exp_15/physics_validation_summary.csv --md outputs/exp_15/physics_validation_summary.md
```

---

## 3. 训练参数的物理意义

### 3.1 被验证的方程（形式未改动）

```
动量： ∂u/∂t + (u·∇)u + Ro·u + (g⊗g)·u + f·ẑ×u = 0
连续性： ∂u/∂x + ∂v/∂y = 0
```

| 项 | 数学形式 | 物理含义 |
|---|---|---|
| 局地加速度 | ∂u/∂t | 流速的时间变化率（非定常性） |
| 平流（非线性惯性） | (u·∇)u | 流体微团自输运产生的惯性力 |
| Rossby 尺度项 | Ro·u | 多尺度渐近展开的 O(Ro) 一阶贡献，Ro 为尺度分离小参数 |
| 几何/各向异性项 | (g⊗g)·u | 温跃层界面几何导致的各向异性输运，g=(g1,g2) 与 ∇Z₀ 同向 |
| 科氏项 | f·ẑ×u = (−f v, +f u) | 地球自转偏向力，f 为可学习参数 |
| 连续性 | ∂u/∂x + ∂v/∂y | 水平不可压（散度为零，面积守恒） |

### 3.2 主要训练参数

| 参数 | exp_15 取值 | 物理含义 | 调大的后果 |
|---|---|---|---|
| `--data-weight` | **400** | 观测项 ‖u_pred − u_obs‖² 的权重，即"对实测流速的置信度"（数据同化强度）。**本次从 800 降到 400** | R² 升高、拖尾减轻；过大则方程约束被淹没，退化为纯数据拟合 |
| `--phys-weight` | **12** | 动量残差范数的权重，即"流动必须在多大程度上服从该约化动量方程"——**验证方程理论的核心旋钮** | 相对失衡度下降（方程更被满足），但解被拉离观测、幅度收缩、R² 下降 |
| `--cont-weight` | **5** | 连续性残差权重，对应水平不可压 | 散度更小（本版连续性相对失衡度 0.0196） |
| `--dir-weight` | **1** | 仅约束流向（单位向量余弦相似度），与幅度无关，相当于"流向正确"的先验 | 权重过大时只保方向、放任幅度收缩——这是基线拖尾的成因之一 |
| `--geo-weight` | **0.2** | 几何约束：g=(g1,g2) 需与温跃层界面法向 ∇Z₀ 同向且非退化；g⊗g 正是动量方程中的各向异性张量 | 几何项更贴合温跃层，但过大会束缚其形状 |
| `--act-weight` | **1** | 对 θ、η 幅度的下界激励，保证多尺度展开 `u = u_bar(1 + Ro·θ + Ro²·η) + B0` 的高阶修正项不塌缩为零 | 维持多尺度结构；设为 0 则不激励高阶项（exp_14 的做法） |
| `--loss-mode` / `--tail-alpha` | tail / **1.0** | 观测项按流速幅度加权 `w = 1 + α·|speed|/mean(|speed|)`，强调强流事件。强流处平流项与几何项量级最大，也是幅度收缩最严重处 | α 越大越保护大幅值样本、R² 越高；过大（如基线 9:1 小速度偏置的反向极端）会导致超调 |
| `--b0-mode` | **field** | B0(x,y)、B1(x,y) 表示主导阶基流与渐近修正之外、随水平位置缓变的背景偏移（残余流/未解析分量）。`field` 为 SIREN 空间场，`affine` 为 `a0+a1x+a2y`（背景漂移+线性切变），`const` 为常数 | 自由度越大拟合越强，但可能沦为"万能补偿项" |
| `--epochs` | **6000** | 全批量梯度步数，决定在"方程满足度 ↔ 观测拟合度"权衡路径上走多远 | 本次固定 6000，只能靠权重配比与调度达标 |
| `--lr` / `--ro-lr` | 1e-4 / 5e-4 | 网络参数步长 / Rossby 数 Ro 的步长；Ro 是尺度分离小参数，给予更大步长可更快重估尺度分离 | Ro 收敛更快（本次 0.024 → 0.0665） |
| `--lr-decay` | cosine | 学习率余弦退火到 10%，物理上相当于"先粗调整体流场、后精调方程各项平衡" | 末段小步长有助于压低残差 |
| `--static-weights` | 开启 | 关闭原脚本在 epoch≥3000 后自动抬高 phys/dir 权重、且上限不受 CLI 控制的调度 | 该调度会把模型推向"方向对、幅度小"的退化解，必须显式关闭 |
| `--omega0` / `--width` / `--layers` | 30 / 128 / 3 | SIREN 激活频率与网络容量；omega0 决定可表达的时间/空间频带 | 降低 omega0（如 15）会欠拟合时间变化（先前实验已证伪：R² 掉到 0.83/0.56） |
| `--seed` | 42 | 固定随机初始化，保证可复现 | — |

### 3.3 exp_15 的选型逻辑（相对 exp_13）

- 把 `--data-weight` 由 800 降到 400：响应"降低数据依赖"的要求，让方程而非数据主导；最终物理项/数据项贡献比为 0.48（exp_13 为 0.42）。
- 保持 `--b0-mode field`：`field` 允许 B0/B1 随水平位置缓变，能承载未被基流与渐近项描述的残余流；实验显示把它退化为常数/一次函数（exp_14）反而**同时**损害 R² 与方程满足度。
- 保持 `--phys-weight 12`、`--cont-weight 5`：维持强物理约束。
- `--tail-alpha` 由 0.9 提到 1.0：在数据权重降低的情况下保护大幅值样本，使 R² 维持在 0.8 附近。

---

## 4. 训练结果：参数数值

### 4.1 各版本学到的物理参数

| 运行 | Ro（可学习） | f（可学习） | B0 | B1 |
|---|---|---|---|---|
| `exp_11` | 0.06146 | 0.2419 | 空间场：mean +0.0145, std 0.0114, 范围 [−0.004, +0.051] | 空间场：mean +0.0150, std 0.0095, 范围 [−0.035, +0.032] |
| `exp_12` | 0.06229 | 0.3892 | 空间场：mean −0.0058, std 0.0115, 范围 [−0.044, +0.012] | 空间场：mean +0.0203, std 0.0248, 范围 [−0.086, +0.098] |
| `exp_13` | 0.06962 | 0.0660 | 空间场：mean −0.0397, std 0.0414, 范围 [−0.142, +0.035] | 空间场：mean +0.1099, std 0.0718, 范围 [−0.151, +0.184] |
| `exp_14` | 0.06456 | 0.0044 | 一次函数 `a0+a1x+a2y` = [0.01899, 0.00822, 0.00790] | 一次函数 = [0.03123, 0.01749, 0.02471] |
| **`exp_15`** | **0.06646** | **0.02984** | **空间场：mean −0.0071, std 0.0290, 范围 [−0.106, +0.050]** | **空间场：mean +0.1049, std 0.0694, 范围 [−0.143, +0.182]** |

### 4.2 exp_15 的其他场量

| 量 | 数值 | 说明 |
|---|---|---|
| \|θ\| 均值 | 0.1915 | 一阶渐近修正强度（乘性，经 `exp(−|z−Z₀|/Ro)` 垂向衰减） |
| \|η\| 均值 | 0.1941 | 二阶渐近修正强度 |
| Z₀ 均值 | 72.55 m | 温跃层界面深度 |
| B1 空间标准差 | 0.0694 | 经向残余流空间变化幅度明显大于纬向（B0 std 0.0290） |

> 注意：`Ro` 为可学习参数，各版本漂移在 0.061–0.070；`f` 漂移更大（0.004–0.389）。这说明二者与 θ/η 网络权重之间存在尺度冗余，**不宜作为物理常数直接引用**（详见第 6 节）。

---

## 5. 指标报告

### 5.1 精度与物理一致性总表（测试集 4280 点）

| 运行 | R²_u | R²_v | MAE_u | MAE_v | 矢量 MAE | RMSE_u | RMSE_v | 斜率_u | 斜率_v | 动量相对失衡_u | 动量相对失衡_v | 连续性相对失衡 | Ro |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `exp_11`（基线） | 0.663 | 0.473 | 0.0115 | 0.0112 | 0.0175 | 0.0154 | 0.0163 | 0.752 | 0.531 | 0.5168 | 0.6570 | 0.1985 | 0.0615 |
| `exp_12`（精度优先） | 0.946 | 0.924 | 0.0047 | 0.0046 | 0.0073 | 0.0062 | 0.0062 | 0.898 | 0.878 | 0.5888 | 0.5954 | 0.0436 | 0.0623 |
| `exp_13`（物理优先） | 0.902 | 0.842 | 0.0064 | 0.0067 | 0.0103 | 0.0083 | 0.0089 | 0.874 | 0.807 | 0.1229 | 0.2319 | 0.0210 | 0.0696 |
| `exp_14`（精简参数化） | 0.859 | 0.769 | 0.0078 | 0.0082 | 0.0125 | 0.0100 | 0.0108 | 0.794 | 0.722 | 0.2056 | 0.4679 | 0.0220 | 0.0646 |
| **`exp_15`（最终）** | **0.873** | **0.804** | **0.0073** | **0.0074** | **0.0115** | **0.0095** | **0.0100** | **0.822** | **0.768** | **0.1035** | **0.2155** | **0.0196** | **0.0665** |

### 5.2 exp_15 相对基线（exp_11）与物理优先版（exp_13）的对比

| 指标 | exp_11 | exp_13 | **exp_15** | exp_15 vs 基线 |
|---|---|---|---|---|
| R²_u | 0.663 | 0.902 | **0.873** | +0.210 |
| R²_v | 0.473 | 0.842 | **0.804** | +0.331 |
| 矢量 MAE | 0.0175 | 0.0103 | **0.0115** | −34% |
| 回归斜率 | 0.752 / 0.531 | 0.874 / 0.807 | **0.822 / 0.768** | 明显趋近 1（拖尾大幅收敛） |
| 动量相对失衡 u / v | 0.517 / 0.657 | 0.123 / 0.232 | **0.104 / 0.216** | 物理一致性约 **5 倍 / 3 倍** |
| 连续性相对失衡 | 0.199 | 0.021 | **0.0196** | 约 **10 倍** |
| 动量残差 RMS u / v | 0.1181 / 0.1066 | 0.0446 / 0.0490 | **0.0330 / 0.0382** | −72% / −64% |
| 数据权重 | 5（原策略） | 800 | **400** | — |
| 物理权重（动量） | 4（动态） | 12 | **12** | 3 倍 |

**结论**：exp_15 在**数据权重仅为物理优先版一半（400 vs 800）**的条件下，仍然同时取得 `R²_u = 0.873`、`R²_v = 0.804`（维持 0.8 附近）与**全部实验中最低的动量/连续性相对失衡度**（0.1035 / 0.2155 / 0.0196）。它是当前"低数据依赖 + 强物理一致性"的综合最优版本。

### 5.3 其他诊断（exp_15）

- 方向一致性（预测与真实的单位向量余弦）：均值 **0.9386**，标准差 0.1895；方向 MAE = 0.2215 rad。
- 测试集损失项：data = 2.14e-4（tail 加权）、dir = 0.0510、phys = 2.55e-3、cont = 3.92e-4。
- 物理项/数据项贡献比 = 0.48（exp_13 为 0.42），即在削减数据权重后，物理约束在总目标中的相对份额提高。

### 5.4 图表

| 文件 | 内容 |
|---|---|
| `outputs/exp_15/uv_diagnostics.png` | 散点 + 残差直方图（训练脚本自动生成） |
| `outputs/exp_15/fig/uv_scatter_compare.png` | 高质量散点对比（含 MAE/RMSE/R²） |
| `outputs/exp_15/fig/tail_comparison.png` | exp_11 / exp_13 / exp_15 的散点拟合线与"误差-速度"曲线对比 |
| `outputs/exp_15/fig/panel_B0_B1_fields.png` | B0/B1 空间场图 |
| `outputs/exp_15/fig/uv_error_hist.png`、`uv_combined.png` | 误差直方图与合成图 |

---

## 6. 结论与注意事项

1. **散点拖尾已被有效消除**：斜率由 0.752/0.531 提升到 0.822/0.768，矢量 MAE 下降 34%，R² 由 0.663/0.473 提升到 0.873/0.804。
2. **物理一致性显著增强**：动量相对失衡度从 0.517/0.657 降到 0.103/0.216，连续性从 0.199 降到 0.0196；在数据权重减半的前提下仍优于物理优先版。
3. **双判据必须同时使用**：仅看残差会被"压幅退化解"欺骗（`exp_11` 即反例），必须同时报告 R²（或回归斜率）与相对失衡度。
4. **参数可解释性的两个隐患（属既有实现，尚未改动）**：
   - `self.Ro` 被赋予两个角色——既作为多尺度展开的无量纲小参数（`Ro·θ`、`Ro²·η`），又作为 `exp(−|z−Z₀|/Ro)` 中的垂向衰减长度；而动量残差使用的是另一个固定值 `config.Ro = 0.024`。三者并非同一个量，建议后续剥离。
   - `P`、`h1`、`h2` 由网络输出但在残差中被硬置零，属于未参与方程的"装饰性自由度"。
5. **验证协议的局限**：train/test 是同经纬度、同时段（2023-03-01…09-30）的随机 80/20 划分，因此当前 R² 主要反映**插值能力**。若要论证方程理论本身，建议补充留时段或留子区域的外推验证，并报告外推条件下的 R² 与相对失衡度。

---

## 7. 产物与复现

| 路径 | 内容 |
|---|---|
| `outputs/exp_15/model_final.pt` | 最终模型权重 |
| `outputs/exp_15/full_prediction.csv` | 测试集逐点预测 |
| `outputs/exp_15/physics_fields.csv` | 逐点物理场（含 B0/B1） |
| `outputs/exp_15/physics_scalars.json` | 学到的参数（Ro、f；const 模式下含 B0/B1 标量） |
| `outputs/exp_15/physics_consistency.json` | 逐项残差 RMS 与相对失衡度 |
| `outputs/exp_15/physics_validation_summary.csv` / `.md` | exp_11–exp_15 精度-物理一致性对照表 |
| `outputs/exp_15/training_summary.txt` | 完整训练配置记录 |
| `outputs/exp_15/loss_history.csv`、`ro_history.csv` | 逐 epoch 损失分量与 Ro 演化 |
| `outputs/exp_15/fig/` | 全部图表 |

复现：执行第 2 节 exp_15 的训练命令（`--seed 42` 已固定），随后依序运行导出、物理一致性分析与汇总命令即可得到本报告全部数值与图表。
