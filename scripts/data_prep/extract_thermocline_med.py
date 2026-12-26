#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_thermocline_med.py —— 地中海鲜温跃层定位 + K 段聚合（K=600 默认）。

与 B2 的 extract_thermocline_b2.py 使用同一套温跃层/插值/分段思想，差异：
  - 输入为整个地中海（经度 -6–36.5°E，纬度 30–46°N）
  - 剔除黑海、比斯开湾/直布罗陀以西、红海北角
  - K 可配置（默认 600）
  - 按时间分块读取，避免 4 GB NetCDF 一次性载入内存
  - 输出同时包含绝对时间列 `time`（秒，2023-03-01 起），
    避免 train/test 分别以各自最小日期归一化造成的错位

输出：
  data/Mediterranean/2023_k600/processed_data_mean.csv
  data/Mediterranean/2023_k600/processed_data_mean_train.csv
  data/Mediterranean/2023_k600/processed_data_mean_test.csv
  data/Mediterranean/segments_k600.csv
"""

from __future__ import annotations

import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd
import xarray as xr
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split

T_RANGE = (-2.0, 40.0)
S_RANGE = (0.0, 50.0)
BASE_DATE = pd.Timestamp("2023-03-01")


def thermocline_depth(T: np.ndarray, dep: np.ndarray) -> np.ndarray:
    """|dT/dz| 最大层的中点深度 -> (t, y, x)。"""
    dTdz = np.diff(T, axis=1) / np.diff(dep)[None, :, None, None]
    dTdz[~np.isfinite(dTdz)] = np.nan
    z_mid = 0.5 * (dep[:-1] + dep[1:])
    allnan = ~np.isfinite(dTdz).any(axis=1)
    k = np.where(np.isfinite(dTdz), np.abs(dTdz), -np.inf).argmax(axis=1)
    return np.where(allnan, np.nan, z_mid[k]).astype(np.float32)


def vert_interp_members(A: np.ndarray, dep: np.ndarray, z0: float) -> np.ndarray:
    """A: (t, z, n_member) -> (t, n_member)，在标量 z0 处线性插值。"""
    if not np.isfinite(z0):
        return np.full((A.shape[0], A.shape[2]), np.nan, dtype=np.float32)
    if z0 <= dep[0]:
        return A[:, 0, :]
    if z0 >= dep[-1]:
        return A[:, -1, :]
    k = int(np.clip(np.searchsorted(dep, z0) - 1, 0, len(dep) - 2))
    w = float((z0 - dep[k]) / (dep[k + 1] - dep[k]))
    return A[:, k, :] * (1.0 - w) + A[:, k + 1, :] * w


def build_mask(lat: np.ndarray, lon: np.ndarray, ocean2d: np.ndarray,
               mask_black_sea: bool = True) -> np.ndarray:
    """保留地中海海盆，剔除黑海/比斯开湾/直布罗陀以西/红海北角。"""
    yy, xx = np.meshgrid(lat, lon, indexing="ij")
    m = ocean2d.copy()
    m &= xx >= -5.6                      # 直布罗陀以西大西洋
    m &= ~((yy > 43.0) & (xx < 3.0))     # 比斯开湾/法国大西洋沿岸
    if mask_black_sea:
        m &= ~((yy > 40.9) & (xx > 27.0))  # 黑海（马尔马拉海以北海域）
    m &= ~((yy < 31.0) & (xx > 32.0))    # 红海北角
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nc", default=os.path.join("data", "Mediterranean", "raw", "2023_0_150.nc"))
    ap.add_argument("--k", type=int, default=600)
    ap.add_argument("--out-dir", default=os.path.join("data", "Mediterranean", "2023_k600"))
    ap.add_argument("--segments-cache", default=os.path.join("data", "Mediterranean", "segments_k600.csv"))
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split-mode", choices=["random", "time"], default="random",
                    help="random=随机划分；time=按日期顺序划分")
    ap.add_argument("--split-date", default="2023-09-11",
                    help="time 模式下测试集起始日期（含）")
    ap.add_argument("--chunk", type=int, default=8, help="时间分块大小（天）")
    ap.add_argument("--no-black-sea-mask", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    try:
        ds = xr.open_dataset(args.nc, engine="h5netcdf")  # 兼容中文路径
    except (ImportError, ValueError):
        ds = xr.open_dataset(args.nc)
    try:
        lat = ds.latitude.values.astype(float)
        lon = ds.longitude.values.astype(float)
        dep = ds.depth.values.astype(float)
        time = pd.to_datetime(ds.time.values)
        nt, nz, ny, nx = (len(time), len(dep), len(lat), len(lon))
        print(f"[读取] {args.nc}: time={nt}, depth={nz} ({dep[0]:.2f}-{dep[-1]:.2f} m), "
              f"lat={ny}, lon={nx}", flush=True)

        ocean2d = np.isfinite(ds.uo.isel(time=0).values).any(axis=0)
        mask = build_mask(lat, lon, ocean2d, mask_black_sea=not args.no_black_sea_mask)
        yy, xx = np.meshgrid(lat, lon, indexing="ij")
        pts = np.column_stack([yy[mask], xx[mask]])
        print(f"[掩膜] 海洋点 {int(ocean2d.sum())} -> 地中海有效点 {len(pts)}", flush=True)

        # ---- 空间分段（按经纬度 k-means，段号按纬度/经度排序）----
        km = KMeans(n_clusters=args.k, random_state=args.seed, n_init=10)
        lab = km.fit_predict(pts)
        centers = km.cluster_centers_
        order = np.lexsort((centers[:, 1], centers[:, 0]))
        remap = np.empty(args.k, dtype=int)
        remap[order] = np.arange(1, args.k + 1)
        lab = remap[lab] - 1  # 0-based
        centers = centers[order]

        labels_grid = np.full((ny, nx), -1, dtype=int)
        labels_grid[mask] = lab
        members = [np.where(labels_grid == k) for k in range(args.k)]
        seg_lat = np.array([lat[yi].mean() for yi, _ in members])
        seg_lon = np.array([lon[xi].mean() for _, xi in members])
        print(f"[分段] K={args.k}，每段平均 {len(pts) / args.k:.1f} 个格点", flush=True)

        # ---- 第一遍：分段平均温跃层深度 ----
        seg_sum = np.zeros(args.k, dtype=np.float64)
        seg_cnt = np.zeros(args.k, dtype=np.float64)
        for t0 in range(0, nt, args.chunk):
            t1 = min(t0 + args.chunk, nt)
            T = ds.thetao.isel(time=slice(t0, t1)).values.astype(np.float32)
            z_th = thermocline_depth(T, dep)
            for i in range(z_th.shape[0]):
                zi = z_th[i][mask]
                ok = np.isfinite(zi)
                if ok.any():
                    seg_sum += np.bincount(lab[ok], weights=zi[ok], minlength=args.k)
                    seg_cnt += np.bincount(lab[ok], minlength=args.k)
            print(f"  [跃层] {t1}/{nt}", end="\r", flush=True)
        print()
        seg_z = np.where(seg_cnt > 0, seg_sum / np.maximum(seg_cnt, 1), np.nan)
        print(f"[跃层] 段平均深度：{np.nanmin(seg_z):.2f}-{np.nanmax(seg_z):.2f} m，"
              f"均值 {np.nanmean(seg_z):.2f} m", flush=True)

        # ---- 第二遍：在段深度处插值并聚合 ----
        vals = {name: np.full((nt, args.k), np.nan, dtype=np.float32)
                for name in ("so", "thetao", "uo", "vo")}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for t0 in range(0, nt, args.chunk):
                t1 = min(t0 + args.chunk, nt)
                arrays = {
                    name: ds[name].isel(time=slice(t0, t1)).values.astype(np.float32)
                    for name in ("so", "thetao", "uo", "vo")
                }
                T = arrays["thetao"]
                T[(T < T_RANGE[0]) | (T > T_RANGE[1])] = np.nan
                S = arrays["so"]
                S[(S < S_RANGE[0]) | (S > S_RANGE[1])] = np.nan

                for sid, (yi, xi) in enumerate(members):
                    z0 = seg_z[sid]
                    for name, A in arrays.items():
                        B = vert_interp_members(A[:, :, yi, xi], dep, z0)
                        vals[name][t0:t1, sid] = np.nanmean(B, axis=1)
                print(f"  [聚合] {t1}/{nt}", end="\r", flush=True)
        print()

        # ---- 输出表 ----
        t_days = ((time - BASE_DATE) / pd.Timedelta(days=1)).to_numpy()
        df = pd.DataFrame({
            "date": np.repeat(time.strftime("%Y-%m-%d"), args.k),
            "t_numeric": np.repeat(t_days, args.k).astype(int),
            "time": np.repeat(t_days * 86400.0, args.k).astype(float),
            "segment_id": np.tile(np.arange(1, args.k + 1), nt),
            "latitude": np.tile(seg_lat, nt),
            "longitude": np.tile(seg_lon, nt),
            "depth": np.tile(seg_z, nt),
            "so": vals["so"].reshape(-1),
            "thetao": vals["thetao"].reshape(-1),
            "uo": vals["uo"].reshape(-1),
            "vo": vals["vo"].reshape(-1),
        })
        before = len(df)
        df = df.dropna(subset=["so", "thetao", "uo", "vo"]).reset_index(drop=True)
        print(f"[清洗] {before} -> {len(df)} 行（剔除缺测）", flush=True)

        seg_df = pd.DataFrame({
            "segment_id": np.arange(1, args.k + 1),
            "latitude": seg_lat,
            "longitude": seg_lon,
            "depth": seg_z,
            "n_points": [len(yi) for yi, _ in members],
        })
        seg_df.to_csv(args.segments_cache, index=False, encoding="utf-8")

        all_path = os.path.join(args.out_dir, "processed_data_mean.csv")
        df.to_csv(all_path, index=False, encoding="utf-8")
        if args.split_mode == "time":
            cutoff = pd.Timestamp(args.split_date)
            dates = pd.to_datetime(df["date"])
            train_df = df[dates < cutoff].copy()
            test_df = df[dates >= cutoff].copy()
            split_info = {
                "mode": "time",
                "split_date": args.split_date,
                "train_rows": int(len(train_df)),
                "test_rows": int(len(test_df)),
                "train_start": str(dates.min().date()),
                "train_end": str(dates[dates < cutoff].max().date()),
                "test_start": str(dates[dates >= cutoff].min().date()),
                "test_end": str(dates.max().date()),
            }
        else:
            train_df, test_df = train_test_split(
                df, test_size=args.test_size, random_state=args.seed, shuffle=True
            )
            split_info = {
                "mode": "random",
                "test_size": args.test_size,
                "seed": args.seed,
                "train_rows": int(len(train_df)),
                "test_rows": int(len(test_df)),
            }
        train_path = os.path.join(args.out_dir, "processed_data_mean_train.csv")
        test_path = os.path.join(args.out_dir, "processed_data_mean_test.csv")
        train_df.to_csv(train_path, index=False, encoding="utf-8")
        test_df.to_csv(test_path, index=False, encoding="utf-8")
        with open(os.path.join(args.out_dir, "split_info.json"), "w", encoding="utf-8") as f:
            json.dump(split_info, f, ensure_ascii=False, indent=2)

        print(f"[输出] {all_path}: {df.shape}")
        print(f"[输出] {train_path}: {train_df.shape}")
        print(f"[输出] {test_path}: {test_df.shape}")
        print(f"[统计] depth {df.depth.min():.2f}-{df.depth.max():.2f} m，"
              f"日期 {df.date.min()}..{df.date.max()}，段数 {df.segment_id.nunique()}")
        return 0
    finally:
        ds.close()


if __name__ == "__main__":
    raise SystemExit(main())
