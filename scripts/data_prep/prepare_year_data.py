#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prepare_year_data.py —— 把某年的原始 segment 级数据切分成与 data/2023 完全同格式的
                       训练/测试集，并按年份建立文件夹。

输入（与 mar_THC/processed_data_mean.csv 同结构）：
    至少包含列：time 或 date，latitude, longitude, depth, so, thetao, uo, vo
    可选包含：segment_id（会被丢弃）

输出：
    data/<year>/processed_data_mean_train.csv
    data/<year>/processed_data_mean_test.csv
    列顺序与 data/2023 一致：date,t_numeric,latitude,longitude,depth,so,thetao,uo,vo
    t_numeric = 该日期距当年 3 月 1 日的天数（0..213）
    训练/测试 = 80% / 20%（随机、可按 --seed 复现），与 data/2023 一致

用法：
    python prepare_year_data.py --input data/raw/2022/segments_2022.csv --year 2022
    python prepare_year_data.py --input ... --year 2024 --test-size 0.2 --seed 42
"""

# --- 把项目根目录加入模块搜索路径（脚本/模块已按功能分类）---
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

OUT_COLS = ["date", "t_numeric", "latitude", "longitude", "depth", "so", "thetao", "uo", "vo"]
NUM_COLS = ["latitude", "longitude", "depth", "so", "thetao", "uo", "vo"]


def build_year_frame(df: pd.DataFrame, year: int) -> pd.DataFrame:
    """转换为 data/2023 的列结构与 t_numeric 定义。"""
    time_col = next((c for c in ("time", "date", "datetime", "timestamp") if c in df.columns), None)
    if time_col is None:
        raise ValueError("缺少时间列（time/date/datetime/timestamp）")

    out = df.copy()
    out["date"] = pd.to_datetime(out[time_col], errors="coerce").dt.strftime("%Y-%m-%d")
    # t_numeric = 距当年 3 月 1 日的天数（0 基）
    base = pd.Timestamp(year=int(year), month=3, day=1)
    out["t_numeric"] = (pd.to_datetime(out[time_col], errors="coerce") - base).dt.days

    missing = [c for c in OUT_COLS if c not in out.columns]
    if missing:
        raise ValueError(f"缺少必要列: {missing}")

    out = out[OUT_COLS].copy()
    for c in NUM_COLS:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    before = len(out)
    out = out.dropna(subset=OUT_COLS)
    out = out.drop_duplicates().reset_index(drop=True)
    if len(out) != before:
        print(f"[清洗] {before} -> {len(out)} 行（去缺失/重复）")
    return out


def main():
    ap = argparse.ArgumentParser(description="按年份切分数据为 data/2023 同格式的训练/测试集")
    ap.add_argument("--input", required=True, help="segment 级原始 CSV 路径")
    ap.add_argument("--year", type=int, required=True, help="年份，用于 t_numeric 基准与输出目录")
    ap.add_argument("--out-root", default="data", help="输出根目录（默认 data）")
    ap.add_argument("--test-size", type=float, default=0.2, help="测试集比例（默认 0.2，与 data/2023 一致）")
    ap.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    print(f"[读取] {args.input}: {df.shape}, 列={list(df.columns)}")

    frame = build_year_frame(df, args.year)
    dates = pd.to_datetime(frame["date"])
    print(f"[范围] {dates.min().date()} .. {dates.max().date()} | 唯一日期 {frame['date'].nunique()} | "
          f"唯一空间点 {frame.groupby(['latitude', 'longitude']).ngroups} | 总行数 {len(frame)}")
    if frame["t_numeric"].min() < 0 or frame["t_numeric"].max() > 250:
        print("⚠️ 注意：t_numeric 超出 0..213（3 月 1 日—9 月 30 日）范围，请确认日期区间")

    train_df, test_df = train_test_split(frame, test_size=args.test_size,
                                         random_state=args.seed, shuffle=True)
    out_dir = os.path.join(args.out_root, str(args.year))
    os.makedirs(out_dir, exist_ok=True)
    tr = os.path.join(out_dir, "processed_data_mean_train.csv")
    te = os.path.join(out_dir, "processed_data_mean_test.csv")
    train_df.to_csv(tr, index=False)
    test_df.to_csv(te, index=False)
    print(f"[输出] {tr} ({len(train_df)} rows, {len(train_df)/len(frame):.1%})")
    print(f"[输出] {te} ({len(test_df)} rows, {len(test_df)/len(frame):.1%})")


if __name__ == "__main__":
    main()
