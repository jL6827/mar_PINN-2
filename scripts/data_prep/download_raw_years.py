#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
download_raw_years.py —— 按 B2 方案下载逐年原始数据（Copernicus Marine）。

说明：
- 数据源：cmems_mod_glo_phy_my_0.083deg_P1D-m（GLORYS12V1 多年度再分析，1/12°，日均）。
  该产品与 MathSim 原用的 cmems_mod_glo_phy_myint_0.083deg_P1D-m（已退役）在 2023 年逐点核对
  完全一致（MAE = 0，max|diff| = 0），因此可无缝替代。
- 区域与 MathSim 一致：经度 22–26°E、纬度 34.5–35.75°N；
  深度取 0–150 m（必须覆盖完整温跃层，否则 |dT/dz| 极大会被上边界截断）。
- 时间窗口：每年 3 月 1 日 – 9 月 30 日（214 天）。
- 输出：data/B2/raw/<year>.nc（不覆盖既有数据）

用法：
  & 'E:\\envs\\Anaconda3\\envs\\marine_env\\python.exe' download_raw_years.py --years 2022 2023 2024 2025
"""

# --- 把项目根目录加入模块搜索路径（脚本/模块已按功能分类）---
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))

import argparse
import os

import copernicusmarine as cm

DATASET = "cmems_mod_glo_phy_my_0.083deg_P1D-m"
VARS = ["thetao", "so", "uo", "vo"]
BOX = dict(minimum_longitude=22.0, maximum_longitude=26.0,
           minimum_latitude=34.5, maximum_latitude=35.75,
           minimum_depth=0.0, maximum_depth=150.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", type=int, required=True)
    ap.add_argument("--outdir", default=os.path.join("data", "B2", "raw"))
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    for y in args.years:
        out = os.path.join(args.outdir, f"{y}_0_150.nc")
        if os.path.exists(out):
            print(f"[跳过] 已存在 {out}")
            continue
        print(f"[下载] {y}: {DATASET} {y}-03-01 .. {y}-09-30 -> {out}", flush=True)
        r = cm.subset(dataset_id=DATASET, variables=VARS,
                      start_datetime=f"{y}-03-01", end_datetime=f"{y}-09-30",
                      output_directory=args.outdir, output_filename=f"{y}_0_150.nc", **BOX)
        print("  完成:", r.file_path, flush=True)


if __name__ == "__main__":
    main()
