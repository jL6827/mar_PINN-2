# 从原始数据到最终入参：温跃层数据说明

本文档只说明一件事：

原始海洋数据如何一步步变成模型训练文件中的温跃层数据。

对应训练文件：

~~~text
data/legacy/<year>/processed_data_mean_train.csv
data/legacy/<year>/processed_data_mean_test.csv
~~~

## 1. 最终要给模型什么

模型训练文件每一行表示：

~~~text
某一天 + 某一个空间段 + 该段的温跃层深度 + 该深度的海洋变量
~~~

最终训练文件的核心列是：

| 列名 | 通俗解释 |
|---|---|
| date | 日期 |
| t_numeric | 距当年 3 月 1 日的天数 |
| latitude | 空间段的代表纬度 |
| longitude | 空间段的代表经度 |
| depth | 该空间段的代表温跃层深度 |
| so | 该深度的盐度 |
| thetao | 该深度的温度 |
| uo | 东西向流速 |
| vo | 南北向流速 |

当前 PINN 实际使用的网络输入是：

~~~text
time、longitude、latitude、depth
~~~

预测目标是：

~~~text
uo、vo
~~~

规则是：

- 每一行给出一个时间、位置和深度；
- 模型学习该位置、该深度的东西向和南北向流速；
- so 和 thetao 仍保留在文件中，便于检查和后续扩展，但当前训练网络不把它们作为直接输入。

## 2. 原始数据是什么

原始数据来自逐日海洋再分析 NetCDF 文件：

~~~text
data/B2/raw/<year>_0_150.nc
~~~

原始数据是四维的：

~~~text
时间 × 深度 × 纬度 × 经度
~~~

包含变量：

~~~text
thetao、so、uo、vo
~~~

通俗地说，原始文件相当于：

> 每天、每个经纬度位置，都有一根从海面到 150 m 深度的垂直剖面。

## 3. 第一步：选取研究区域

从原始文件中截取：

~~~text
经度：23–26°E
纬度：34.5–35.75°N
深度：0–150 m
~~~

这样得到的是目标海域内每天的垂向温度、盐度和流速剖面。

## 4. 第二步：剔除不完整剖面

某些网格点可能位于陆地、岛屿附近，或者部分深度缺测。

处理原则是：

> 只有整根温度、盐度、流速剖面都完整的点，才参与温跃层深度计算。

这样做的原因是：

- 如果深层数据缺失，温度下降位置会被误判；
- 如果只使用部分深度，得到的温跃层深度不具有可比性；
- 去掉不完整点后，每年的计算口径一致。

## 5. 第三步：确定温跃层深度

温跃层可以通俗理解为：

> 海水温度随深度快速下降的那一层。

本代码采用的判断规则是：

1. 先读取最浅层的温度，作为表层温度；
2. 规定温度相对表层下降 5.45 °C；
3. 从浅到深寻找温度第一次降到这个值的位置；
4. 如果正好落在两个深度层之间，就用线性插值算出准确深度。

例如：

~~~text
表层温度：25.0 °C
要求下降：5.45 °C
目标温度：25.0 - 5.45 = 19.55 °C
~~~

然后寻找温度第一次到达 19.55 °C 的深度。

这个深度就是该点当天的温跃层代表深度。

## 6. 第四步：把空间点整理成 100 个段

原始海域中有很多水平网格点。如果每一个点、每一天都单独训练，数据会过多，而且相邻点信息重复。

因此把研究区域整理成 100 个空间段：

- 每个 segment_id 代表一个空间段；
- 段有固定的代表经纬度；
- 2023 年的 100 个段坐标直接沿用旧 processed_data_mean.csv；
- 其他年份复用同一套空间段，保证年份之间可比。

最终每个空间段、每一天产生一行数据。

因此每年的数据规模为：

~~~text
100 个空间段 × 214 天 = 21,400 行
~~~

## 7. 第五步：给每个段确定一个代表深度

温跃层深度会随日期和位置变化。旧 processed_data_mean.csv 的格式要求：

> 同一个 segment 在一年内使用一个固定 depth，但每天的数据值可以变化。

所以处理方法是：

1. 先计算这一年所有有效剖面的温跃层深度平均值；
2. 用该平均值相对于 2023 年的变化量，调整每个段的深度；
3. 每个段在一年内的 depth 保持不变；
4. 不同年份的 depth 可以略有不同，反映年际变化。

通俗地说：

> 经纬度决定这是哪个空间段，depth 表示这个段这一年应该在多深的位置读取海洋变量。

## 8. 第六步：在温跃层深度读取海洋变量

确定每个段的 depth 后，对每一天执行：

1. 在该深度对温度 thetao 做垂向插值；
2. 在该深度对盐度 so 做垂向插值；
3. 在该深度对东西向流速 uo 做垂向插值；
4. 在该深度对南北向流速 vo 做垂向插值；
5. 对同一空间段内的有效点求平均；
6. 得到该 segment 当天的 so、thetao、uo、vo。

这一步就是“把原始三维剖面压缩成最终入参中的一行”。

## 9. 第七步：与旧 2023 数据对齐尺度

旧 2023 processed_data_mean.csv 的生成方式已经无法完整恢复，因此不能假设新算出的数值与旧文件完全一致。

为了让新旧数据处于同一统计尺度：

1. 先用上面的方法计算 2023 数据；
2. 将计算结果与旧 2023 processed_data_mean.csv 按日期和 segment_id 对齐；
3. 对每个变量、每个 segment 拟合一个简单线性关系；
4. 用这个关系校正尺度；
5. 2022、2024、2025 使用同一套校正关系。

通俗地说：

> 先算出物理上的温跃层采样值，再把它们校准到旧训练数据相同的数值尺度。

这一步只影响数据准备，不修改 PINN 方程。

## 10. 第八步：切分训练集和测试集

校正后的每年数据先保存为：

~~~text
processed_data_mean.csv
~~~

然后随机按 80% / 20% 切分：

~~~text
processed_data_mean_train.csv  17,120 行
processed_data_mean_test.csv    4,280 行
~~~

切分字段与最终训练文件完全一致：

~~~text
date, t_numeric, latitude, longitude,
depth, so, thetao, uo, vo
~~~

随机种子固定为 42，因此切分可以重复得到相同结果。

## 11. 用一行数据理解整个过程

以 2023 年 segment 1 为例，最终一行大致表示为：

~~~text
日期：2023-03-01
空间段：1
纬度：35.1159°N
经度：24.8804°E
温跃层深度：73.61 m
盐度：约 39.15 PSU
温度：约 16.06 °C
东西向流速：约 -0.0105 m/s
南北向流速：约 0.0164 m/s
~~~

它的含义是：

> 2023 年 3 月 1 日，在 35.1159°N、24.8804°E 附近这个空间段，把温跃层代表深度取为 73.61 m，然后读取该深度的温盐和流速，作为这一天的训练数据。

## 12. 最终数据流

完整数据流可以概括为：

~~~text
原始逐日四维海洋数据
        ↓
截取研究海域
        ↓
剔除不完整剖面
        ↓
寻找温度相对表层下降 5.45 °C 的深度
        ↓
整理为 100 个空间段
        ↓
每个段确定一个固定温跃层深度
        ↓
在该深度插值读取 so、thetao、uo、vo
        ↓
与旧 2023 数据做尺度校正
        ↓
得到每年 21,400 行数据
        ↓
按 80% / 20% 随机切分
        ↓
得到最终训练入参 processed_data_mean_train.csv
和测试入参 processed_data_mean_test.csv
~~~

## 13. 生成文件位置

每年数据：

~~~text
data/legacy/<year>/processed_data_mean.csv
data/legacy/<year>/processed_data_mean_train.csv
data/legacy/<year>/processed_data_mean_test.csv
~~~

对应提取脚本：

~~~text
scripts/data_prep/reverse_legacy_thermocline.py
~~~

对应切分脚本：

~~~text
scripts/data_prep/prepare_year_data.py
~~~

## 14. 运行命令

生成 2023 温跃层数据：

~~~powershell
$env:PYTHONIOENCODING='utf-8'
& 'E:/envs/Anaconda3/envs/marine_env/python.exe' scripts/data_prep/reverse_legacy_thermocline.py --year 2023
~~~

生成 2022、2024、2025：

~~~powershell
foreach ($y in 2022,2024,2025) {
  & 'E:/envs/Anaconda3/envs/marine_env/python.exe' scripts/data_prep/reverse_legacy_thermocline.py --year $y --calibration data/legacy/calibration_2023.json
}
~~~

切分训练集和测试集：

~~~powershell
foreach ($y in 2022,2023,2024,2025) {
  & 'E:/envs/Anaconda3/envs/mar_PINN-2/python.exe' scripts/data_prep/prepare_year_data.py --input data/legacy/$y/processed_data_mean.csv --year $y --out-root data/legacy
}
~~~

## 15. 需要记住的三句话

1. 温跃层深度不是固定值，它是每天、每个空间点根据温度剖面计算出来的。
2. 最终训练文件中的 depth 是空间段在该年的代表深度，不是每天单独变化的深度。
3. 模型真正使用的输入是日期、经度、纬度和深度，uo、vo 是要预测的流速目标。
