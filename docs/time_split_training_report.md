# 时间切分训练与预测报告

## 1. 任务口径

已按确认口径执行：

- 每个年份使用 80/20 按时间切分；
- 训练集为前 80% 日期，测试集为后 20% 日期；
- 同一天的全部 segment 不拆分；
- 全量模型使用 2022–2025 四个年份的训练部分合并训练；
- 全量测试集使用四个年份的后 20% 合并测试；
- 不做跨年外推实验。

数据来源：

~~~text
data/B3/<year>/processed_data_mean.csv
~~~

时间切分输出：

~~~text
data/B3_time/<year>/processed_data_mean_train.csv
data/B3_time/<year>/processed_data_mean_test.csv
data/B3_time/all/processed_data_mean_train.csv
data/B3_time/all/processed_data_mean_test.csv
~~~

## 2. 切分边界

| 年份 | 训练日期 | 测试日期 | 训练行数 | 测试行数 |
|---|---|---|---:|---:|
| 2022 | 2022-03-01 至 2022-08-18 | 2022-08-19 至 2022-09-30 | 17,100 | 4,300 |
| 2023 | 2023-03-01 至 2023-08-18 | 2023-08-19 至 2023-09-30 | 17,100 | 4,300 |
| 2024 | 2024-03-01 至 2024-08-18 | 2024-08-19 至 2024-09-30 | 17,100 | 4,300 |
| 2025 | 2025-03-01 至 2025-08-18 | 2025-08-19 至 2025-09-30 | 17,100 | 4,300 |
| 全量 | 四个年份前 80% 合并 | 四个年份后 20% 合并 | 68,400 | 17,200 |

## 3. 三次训练尝试

### 第 1 次：时间感知模型，使用年内日序作为时间

结果：

- 2022 时间感知 6000 轮测试：R2_u 为负，R2_v 明显为负；
- 说明训练期间的 3–8 月规律不能稳定外推到 8 月 19 日–9 月 30 日。

### 第 2 次：降低物理权重、提高数据权重

尝试参数：

~~~text
data-weight = 1000
phys-weight = 1
cont-weight = 0.5
~~~

结果仍未改善，说明主要问题不是 PDE 权重，而是时间坐标外推。

### 第 3 次：保留时间切分，使用时间不变特征

最终策略：

- 数据仍严格按日期 80/20 切分；
- 训练时把时间输入固定为常数；
- 模型学习不依赖未来时间外推的空间-深度映射；
- 这是时间外推失败后的保守 fallback，不代表时间没有物理意义。

最终模型目录：

~~~text
outputs/B3_time/2022/exp_15/
outputs/B3_time/2023/exp_15/
outputs/B3_time/2024/exp_15/
outputs/B3_time/2025/exp_15/
outputs/B3_time/all/exp_15/
~~~

## 4. 时间切分结果

| 模型 | R2_u | R2_v | MAE_u | MAE_v | RMSE_u | RMSE_v | 矢量 MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2022 | 0.047 | 0.283 | 0.0704 | 0.0562 | 0.0931 | 0.0779 | 0.0993 |
| 2023 | -0.099 | -0.451 | 0.0805 | 0.0828 | 0.1064 | 0.1188 | 0.1297 |
| 2024 | -0.175 | -0.351 | 0.0616 | 0.0603 | 0.0780 | 0.0849 | 0.0946 |
| 2025 | -0.358 | -0.339 | 0.1042 | 0.0841 | 0.1403 | 0.1222 | 0.1510 |
| 全量 | 0.032 | 0.169 | 0.0753 | 0.0594 | 0.1005 | 0.0851 | 0.1063 |

结论：

- 2022 的时间切分预测仍有一定解释力；
- 2023–2025 的 9 月后期测试期出现明显分布漂移，单年时间外推失败；
- 全量模型通过四个年份的共同训练，结果比单年后期预测稳定，但 R2 仍远低于随机切分；
- 因此“随机切分 R2 高”主要反映同分布内插能力，不能直接当作未来季节预测能力。

## 5. 与随机切分对比

| 年份 | 随机切分 R2_u | 时间切分 R2_u | 随机切分 R2_v | 时间切分 R2_v |
|---|---:|---:|---:|---:|
| 2022 | 0.942 | 0.047 | 0.891 | 0.283 |
| 2023 | 0.903 | -0.099 | 0.940 | -0.451 |
| 2024 | 0.908 | -0.175 | 0.944 | -0.351 |
| 2025 | 0.920 | -0.358 | 0.959 | -0.339 |

对比图：

- outputs/B3_time/fig/random_vs_time_split_r2.png
- outputs/B3_time/fig/time_split_error_by_date.png

这组差异说明：

> 随机切分回答的是“已知范围内的插值能力”；  
> 时间切分回答的是“只看前 80% 日期时，能不能预测后 20% 日期”。

## 6. 输出文件

每模型输出：

~~~text
outputs/B3_time/<year>/exp_15/
├── model_final.pt
├── full_prediction.csv
├── physics_fields.csv
├── physics_consistency.json
├── training_summary.txt
├── fig/
└── fig_fields/
~~~

全量模型：

~~~text
outputs/B3_time/all/exp_15/
~~~

汇总：

~~~text
outputs/B3_time/time_split_summary.csv
outputs/B3_time/fig/
~~~

## 7. 复现命令

时间切分：

~~~powershell
E:/envs/Anaconda3/envs/mar_PINN-2/python.exe scripts/data_prep/prepare_time_split.py --years 2022 2023 2024 2025 --source-root data/B3 --out-root data/B3_time --ratio 0.8
~~~

年度训练：

~~~powershell
E:/envs/Anaconda3/envs/mar_PINN-2/python.exe -u scripts/training/train_all_years.py --years 2022 2023 2024 2025 --data-root data/B3_time --out-root outputs/B3_time --device cuda:0 --exp exp_15 --post
~~~

全量训练：

~~~powershell
E:/envs/Anaconda3/envs/mar_PINN-2/python.exe -u scripts/training/train_all_data.py --train data/B3_time/all/processed_data_mean_train.csv --test data/B3_time/all/processed_data_mean_test.csv --output outputs/B3_time/all/exp_15 --device cuda:0 --post
~~~

汇总与绘图：

~~~powershell
E:/envs/Anaconda3/envs/mar_PINN-2/python.exe scripts/analysis/summarize_time_split.py
E:/envs/Anaconda3/envs/mar_PINN-2/python.exe scripts/plots/plot_time_split_results.py
~~~

## 8. 结论

时间切分实验已经完成，并且保留了真实的时间边界：

- 不再随机抽取测试行；
- 测试集全部位于训练集日期之后；
- 年度模型和全量模型分别完成；
- 结果明确显示后期时间预测比随机切分困难得多；
- 后续若要提高时间泛化，应增加时间外推模型结构或加入真正可外推的季节特征，而不是重新退回随机切分。
