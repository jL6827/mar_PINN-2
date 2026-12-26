#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_thermocline_scs_b3.py —— 南海区域 B3 式光滑温跃层提取（无阈值 / 无删行）。

与 extract_thermocline_scs.py 的区别：
  - **不使用** 密度梯度阈值、格点合格率、段-日达标比例等工程筛选规则；
  - 全部海洋格点参与 KMeans 分段；全部日期保留；
  - 温跃层深度 = 逐格点逐日 max|dσ0/dz| 中点深度，然后做 B3 式处理：
    时间中值去尖峰 → 三维高斯平滑（时间×纬度×经度）→ 段内平均 → 段序列时间平滑；
  - 每段每天在自己的（随时间变化的）深度处采样 so/thetao/uo/vo。

平滑参数默认沿用 B3：median_window=5 天、sigma_time=3 天、sigma_space=1.2 格、
spike_limit=18 m、segment_time_sigma=2 天、裁剪 [5, 120] m。

用法：
  & 'E:\\envs\\Anaconda3\\envs\\mar_PINN-2\\python.exe' scripts\\data_prep\\extract_thermocline_scs_b3.py `
      --box 110 116 10 13 --k 150 --out-dir data\\SouthChinaSea\\2023_k150_smooth_10_13
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr
from sklearn.cluster import KMeans

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:  # pragma: no cover
        pass

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, _ROOT)

from scripts.data_prep.extract_thermocline_scs import sigma0_of  # noqa: E402
from scripts.data_prep.extract_thermocline_b3 import (  # noqa: E402
    nan_median_time, nan_gaussian, smooth_depth_field, nan_gaussian_1d,
    sample_segment_variable,
)

BASE_DATE = pd.Timestamp("2023-03-01")


def raw_density_depth(sig, dep):
    """max|dσ0/dz| 层中点深度，shape (time, lat, lon)。"""
    d = np.diff(sig, axis=1) / np.diff(dep)[None, :, None, None]
    d[~np.isfinite(d)] = np.nan
    z_mid = 0.5 * (dep[:-1] + dep[1:])
    any_valid = np.isfinite(d).any(axis=1)
    kmax = np.where(np.isfinite(d), np.abs(d), -np.inf).argmax(axis=1)
    z = np.take_along_axis(z_mid[None, :, None, None], kmax[:, None, :, :], axis=1)[:, 0, :, :]
    return np.where(any_valid, z, np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nc", default=os.path.join("data", "SouthChinaSea", "raw", "2023_0_150.nc"))
    ap.add_argument("--box", nargs=4, type=float, default=[110.0, 116.0, 10.0, 13.0],
                    metavar=("LON0", "LON1", "LAT0", "LAT1"))
    ap.add_argument("--k", type=int, default=150)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--sigma-time", type=float, default=3.0)
    ap.add_argument("--sigma-space", type=float, default=1.2)
    ap.add_argument("--median-window", type=int, default=5)
    ap.add_argument("--spike-limit", type=float, default=18.0)
    ap.add_argument("--min-depth", type=float, default=5.0)
    ap.add_argument("--max-depth", type=float, default=120.0)
    ap.add_argument("--segment-time-sigma", type=float, default=2.0)
    ap.add_argument("--split-date", default="2023-09-15")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=os.path.join("data", "SouthChinaSea", "2023_k150_smooth_10_13"))
    ap.add_argument("--segments-cache", default=None)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    seg_cache = args.segments_cache or os.path.join(args.out_dir, "segments.csv")

    ds = xr.open_dataset(args.nc)
    try:
        lat_all = ds.latitude.values.astype(float)
        lon_all = ds.longitude.values.astype(float)
        dep = ds.depth.values.astype(float)
        time = pd.to_datetime(ds.time.values)
        lon0, lon1, lat0, lat1 = args.box
        i0, i1 = np.searchsorted(lat_all, lat0 - 1e-6), np.searchsorted(lat_all, lat1 + 1e-6)
        j0, j1 = np.searchsorted(lon_all, lon0 - 1e-6), np.searchsorted(lon_all, lon1 + 1e-6)
        lat, lon = lat_all[i0:i1], lon_all[j0:j1]
        nt, ny, nx = len(time), len(lat), len(lon)
        lat_b, lon_b = lat[:, None], lon[None, :]
        ocean = np.isfinite(ds.uo.isel(time=0, depth=0, latitude=slice(i0, i1),
                                       longitude=slice(j0, j1)).values)
        print(f"[读取] 子框 lon {lon0}-{lon1}（{nx} 点）, lat {lat0}-{lat1}（{ny} 点）, "
              f"time={nt}, depth={len(dep)}；海洋格点 {int(ocean.sum())}/{ocean.size}", flush=True)

        # ---- 逐日 max|dσ0/dz| 深度 + 保存 T/S/U/V（float32）供后续采样 ----
        raw_z = np.full((nt, ny, nx), np.nan, dtype=np.float32)
        T_all = np.empty((nt, len(dep), ny, nx), dtype=np.float32)
        S_all = np.empty_like(T_all)
        U_all = np.empty_like(T_all)
        V_all = np.empty_like(T_all)
        for t0 in range(0, nt, args.chunk):
            t1 = min(t0 + args.chunk, nt)
            sl = dict(time=slice(t0, t1), latitude=slice(i0, i1), longitude=slice(j0, j1))
            T = ds.thetao.isel(**sl).values.astype(np.float32)
            S = ds.so.isel(**sl).values.astype(np.float32)
            U = ds.uo.isel(**sl).values.astype(np.float32)
            V = ds.vo.isel(**sl).values.astype(np.float32)
            T_all[t0:t1], S_all[t0:t1], U_all[t0:t1], V_all[t0:t1] = T, S, U, V
            sig = sigma0_of(T, S, lon_b, lat_b)
            raw_z[t0:t1] = raw_density_depth(sig, dep)
            print(f"  [原始深度] {t1}/{nt}", end="\r", flush=True)
        print()
    finally:
        ds.close()

    z_raw, z_clean, z_med, z_smooth = smooth_depth_field(
        raw_z, sigma_time=args.sigma_time, sigma_space=args.sigma_space,
        median_window=args.median_window, min_depth=args.min_depth,
        max_depth=args.max_depth, spike_limit=args.spike_limit)
    valid = np.isfinite(z_raw)
    print(f"[原始深度] 有效 {valid.sum()} 点；min {np.nanmin(z_raw):.1f}, "
          f"max {np.nanmax(z_raw):.1f}, mean {np.nanmin(z_raw) * 0 + np.nanmean(z_raw):.1f}")
    print(f"[平滑深度] min {np.nanmin(z_smooth):.1f}, max {np.nanmax(z_smooth):.1f}, "
          f"mean {np.nanmean(z_smooth):.1f}；与原始差 RMSE "
          f"{np.sqrt(np.nanmean((z_smooth - z_raw) ** 2)):.2f} m")

    # ---- 全海洋格点做 KMeans 分段（无合格率筛选）----
    ys, xs = np.where(ocean)
    km = KMeans(n_clusters=args.k, random_state=args.seed, n_init=10)
    lab = km.fit_predict(np.column_stack([lat[ys], lon[xs]]))
    centers = km.cluster_centers_
    order = np.lexsort((centers[:, 1], centers[:, 0]))
    remap = np.empty(args.k, dtype=int)
    remap[order] = np.arange(1, args.k + 1)
    lab = remap[lab] - 1
    centers = centers[order]
    lab_grid = np.full((ny, nx), -1, dtype=int)
    lab_grid[ys, xs] = lab
    seg_size = np.bincount(lab, minlength=args.k)
    print(f"[分段] K={args.k}，全部海洋格点 {len(ys)}，平均 {len(ys) / args.k:.1f} 格点/段", flush=True)

    seg_ids = np.arange(args.k)
    seg_depth = np.full((nt, args.k), np.nan, dtype=float)
    for s in seg_ids:
        m = lab_grid == s
        vals = z_smooth[:, m]
        seg_depth[:, s] = np.nanmean(vals, axis=1) if np.isfinite(vals).any() else np.nan
    for s in seg_ids:
        seg_depth[:, s] = nan_gaussian_1d(seg_depth[:, s], sigma=args.segment_time_sigma)
    print(f"[段深度] {np.nanmin(seg_depth):.2f}-{np.nanmax(seg_depth):.2f} m，"
          f"均值 {np.nanmean(seg_depth):.2f} m", flush=True)

    # ---- 采样 ----
    rows = []
    for s in seg_ids:
        m = lab_grid == s
        yi, xi = np.where(m)
        seg_lat = float(lat[yi].mean())
        seg_lon = float(lon[xi].mean())
        vals = {}
        for name, A in (("so", S_all), ("thetao", T_all), ("uo", U_all), ("vo", V_all)):
            vals[name] = sample_segment_variable(A.astype(float), dep, seg_depth[:, s], yi, xi)
        for t in range(nt):
            rows.append((time[t], s + 1, seg_lat, seg_lon, float(seg_depth[t, s]),
                         vals["so"][t], vals["thetao"][t], vals["uo"][t], vals["vo"][t]))
        print(f"  [采样] 段 {s + 1}/{args.k}", end="\r", flush=True)
    print()
    df = pd.DataFrame(rows, columns=["date", "segment_id", "latitude", "longitude",
                                     "depth", "so", "thetao", "uo", "vo"])
    df["date"] = pd.to_datetime(df["date"])
    df["t_numeric"] = ((df["date"] - BASE_DATE) / pd.Timedelta(days=1)).astype(int)
    df["time"] = (df["t_numeric"] * 86400.0).astype(float)
    for name in ("so", "thetao", "uo", "vo"):
        df[name] = df.groupby("segment_id")[name].transform(
            lambda x: x.interpolate(limit_direction="both").ffill().bfill())
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    df = df[["date", "t_numeric", "time", "segment_id", "latitude", "longitude",
             "depth", "so", "thetao", "uo", "vo"]]

    # ---- 切分：与之前相同的 9-15 测试窗 ----
    dts = pd.to_datetime(df["date"])
    cutoff = pd.Timestamp(args.split_date)
    train_df = df[dts < cutoff].copy()
    test_df = df[dts >= cutoff].copy()
    df.to_csv(os.path.join(args.out_dir, "processed_data_mean.csv"), index=False, encoding="utf-8")
    train_df.to_csv(os.path.join(args.out_dir, "processed_data_mean_train.csv"), index=False, encoding="utf-8")
    test_df.to_csv(os.path.join(args.out_dir, "processed_data_mean_test.csv"), index=False, encoding="utf-8")

    seg_df = pd.DataFrame({
        "segment_id": np.arange(1, args.k + 1), "latitude": centers[:, 0], "longitude": centers[:, 1],
        "depth_mean": seg_depth.mean(axis=0), "depth_min": seg_depth.min(axis=0),
        "depth_max": seg_depth.max(axis=0), "n_points": seg_size,
    })
    seg_df.to_csv(seg_cache, index=False, encoding="utf-8")

    depth_rows = []
    for s in seg_ids:
        for t in range(nt):
            depth_rows.append((str(time[t].date()), int(s + 1), float(seg_depth[t, s])))
    pd.DataFrame(depth_rows, columns=["date", "segment_id", "depth"]).to_csv(
        os.path.join(args.out_dir, "thermocline_depth_segments.csv"), index=False, encoding="utf-8")

    meta = {
        "source_nc": args.nc, "box": [lon0, lon1, lat0, lat1],
        "grid": {"nx": nx, "ny": ny, "nz": len(dep), "nt": nt},
        "k": args.k, "criterion": "max |dσ0/dz| midpoint, no threshold / no row dropping",
        "smoothing": {"median_window": args.median_window, "sigma_time": args.sigma_time,
                      "sigma_space": args.sigma_space, "spike_limit": args.spike_limit,
                      "segment_time_sigma": args.segment_time_sigma,
                      "min_depth": args.min_depth, "max_depth": args.max_depth},
        "ocean_points": int(ocean.sum()), "ocean_fraction": float(ocean.mean()),
        "rows": int(len(df)), "segments": args.k,
        "depth_stats": {"min": float(df.depth.min()), "max": float(df.depth.max()),
                        "mean": float(df.depth.mean())},
        "segment_depth_raw_min": float(np.nanmin(z_raw)), "segment_depth_raw_max": float(np.nanmax(z_raw)),
        "segment_depth_smooth_min": float(np.nanmin(z_smooth)),
        "segment_depth_smooth_max": float(np.nanmax(z_smooth)),
        "split": {"mode": "time", "split_date": args.split_date,
                  "train_rows": int(len(train_df)), "test_rows": int(len(test_df)),
                  "train_days": int(train_df.date.nunique()), "test_days": int(test_df.date.nunique()),
                  "train_start": str(train_df.date.min()), "train_end": str(train_df.date.max()),
                  "test_start": str(test_df.date.min()), "test_end": str(test_df.date.max())},
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[样本] {len(df)} 行；段 {args.k}；训练 {len(train_df)}（{train_df.date.nunique()} 天），"
          f"测试 {len(test_df)}（{test_df.date.nunique()} 天）", flush=True)
    print(f"[输出] {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
