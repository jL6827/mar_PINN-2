#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
download_raw_scs.py —— 下载南海（South China Sea）原始再分析数据（Copernicus Marine）。

说明：
- 数据源：cmems_mod_glo_phy_my_0.083deg_P1D-m（GLORYS12V1 多年度再分析，1/12°，日均，
  版本 202311），与 data/Mediterranean/raw 使用同一产品、同一版本，便于跨海盆对比。
- 区域：南海全海盆，经度 99–122°E、纬度 0–24°N（含北部湾、泰国湾、吕宋海峡西侧）。
  原始场按海盆整幅下载，“小区域训练”时再在提取脚本里按子框取温跃层，无需重复下载。
- 深度：0–150 m（必须覆盖完整温跃层；该产品在此区间为 24 层，0.49–130.67 m）。
- 时间：每年 3 月 1 日 – 9 月 30 日（2023 年 214 天，与地中海实验时间窗一致）。
- 输出：data/SouthChinaSea/raw/<year>_0_150.nc（已存在则跳过，不覆盖）

用法：
  & 'E:\\envs\\Anaconda3\\envs\\marine_env\\python.exe' scripts\\data_prep\\download_raw_scs.py --years 2023
"""

# --- 把项目根目录加入模块搜索路径（脚本/模块已按功能分类）---
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))

import argparse
import os

import copernicusmarine as cm

DATASET = "cmems_mod_glo_phy_my_0.083deg_P1D-m"
DATASET_VERSION = "202311"
VARS = ["thetao", "so", "uo", "vo"]
BOX = dict(minimum_longitude=99.0, maximum_longitude=122.0,
           minimum_latitude=0.0, maximum_latitude=24.0,
           minimum_depth=0.0, maximum_depth=150.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", type=int, default=[2023])
    ap.add_argument("--start", default="03-01", help="每年起始日（MM-DD）")
    ap.add_argument("--end", default="09-30", help="每年结束日（MM-DD）")
    ap.add_argument("--outdir", default=os.path.join("data", "SouthChinaSea", "raw"))
    ap.add_argument("--overwrite", action="store_true", help="覆盖已存在文件")
    ap.add_argument("--disable-progress-bar", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    for y in args.years:
        out = os.path.join(args.outdir, f"{y}_0_150.nc")
        if os.path.exists(out) and not args.overwrite:
            print(f"[跳过] 已存在 {out}（{os.path.getsize(out) / 1e9:.2f} GB）", flush=True)
            continue
        print(f"[下载] {y}: {DATASET} v{DATASET_VERSION} {y}-{args.start} .. {y}-{args.end}",
              flush=True)
        print(f"       区域 lon {BOX['minimum_longitude']}-{BOX['maximum_longitude']}, "
              f"lat {BOX['minimum_latitude']}-{BOX['maximum_latitude']}, "
              f"depth {BOX['minimum_depth']}-{BOX['maximum_depth']} m", flush=True)
        r = cm.subset(dataset_id=DATASET, dataset_version=DATASET_VERSION, variables=VARS,
                      start_datetime=f"{y}-{args.start}", end_datetime=f"{y}-{args.end}",
                      output_directory=args.outdir, output_filename=f"{y}_0_150.nc",
                      overwrite=args.overwrite, **BOX,
                      disable_progress_bar=args.disable_progress_bar)
        print(f"  完成: {r.file_path}（{os.path.getsize(out) / 1e9:.2f} GB）", flush=True)


if __name__ == "__main__":
    main()
