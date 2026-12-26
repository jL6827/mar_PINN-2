#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_thermocline_scs.py —— 南海小区域密跃层定位 + K 段聚合。

与 scripts/data_prep/extract_thermocline_med.py 的区别：
  1. 只读南海的一个子框（默认 110–116°E、7–13°N），解压后几百 MB，速度快；
  2. 跃层判据改为垂向密度梯度 dσ0/dz（gsw / TEOS-10），不再用 |dT/dz|；
  3. 新增梯度阈值 --dsig-dz-min（默认 0.08 kg/m³/m）：
       - 每个格点每天取 z > --min-depth 范围内的最大 dσ0/dz 及其所在深度；
       - 格点最大梯度低于阈值的日不参与跃层定位，且该格点若通过率 < --min-valid-frac
         则不进入分段（即剔除弱层化水域）；
       - 段-日均最大梯度低于阈值的样本整行剔除（“阈值越高样本越干净”）；
  4. 跳过近表层（--min-depth，默认 10 m），避免日照暖层把跃层锁在 0–5 m
     （地中海 K=600 的 3–42 m 浅跃层就是这个问题）。

输出（默认 K=200、阈值 0.08）：
  data/SouthChinaSea/2023_k200/processed_data_mean.csv
  data/SouthChinaSea/2023_k200/processed_data_mean_train.csv
  data/SouthChinaSea/2023_k200/processed_data_mean_test.csv
  data/SouthChinaSea/segments_k200.csv
  data/SouthChinaSea/2023_k200/meta.json
  data/SouthChinaSea/2023_k200/segments_map.png（可选）

依赖：numpy / pandas / xarray / scikit-learn / gsw（绘图另需 matplotlib）。
建议用训练环境运行（自带 sklearn + matplotlib）：
  & 'E:\\envs\\Anaconda3\\envs\\mar_PINN-2\\python.exe' scripts\\data_prep\\extract_thermocline_scs.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
import xarray as xr
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split

# Windows 控制台默认 GBK，脚本里的 σ0 / ≥ / kg·m⁻³ 等符号会触发 UnicodeEncodeError
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except Exception:  # pragma: no cover
        pass

try:  # gsw 只在提取时用；缺失时给出明确提示
    import gsw
except ImportError as _e:  # pragma: no cover
    raise SystemExit("需要 gsw：pip install gsw") from _e

BASE_DATE = pd.Timestamp("2023-03-01")


# ----------------------------------------------------------------------------- 物理
def sigma0_of(T: np.ndarray, S: np.ndarray, lon2d: np.ndarray, lat2d: np.ndarray) -> np.ndarray:
    """位温/实用盐度 -> 0 dbar 位密度异常 σ0（gsw，TEOS-10）。"""
    SA = gsw.SA_from_SP(S.astype(np.float64), 0.0, lon2d, lat2d)
    CT = gsw.CT_from_pt(SA, T.astype(np.float64))
    return gsw.sigma0(SA, CT)


def pycnocline(D: np.ndarray, zmid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """D: (t, nz-1, ny, nx) 的 dσ0/dz -> (最大梯度 g, 对应深度 z)。"""
    finite_any = np.isfinite(D).any(axis=1)
    Dm = np.where(np.isfinite(D), D, -np.inf)
    k = Dm.argmax(axis=1)                                # (t, ny, nx)
    g = np.take_along_axis(Dm, k[:, None], axis=1)[:, 0]
    z = zmid[k]
    g = np.where(finite_any, g, np.nan)
    z = np.where(finite_any, z, np.nan)
    return g.astype(np.float32), z.astype(np.float32)


def prep_z0_lookup(z0_pt: np.ndarray, coord: np.ndarray):
    """每个格点的跃层深度 -> 垂向线性插值所需的整数层号与权重。"""
    k = np.clip(np.searchsorted(coord, z0_pt) - 1, 0, len(coord) - 2)
    w = (z0_pt - coord[k]) / (coord[k + 1] - coord[k])
    return k.astype(np.int32), w.astype(np.float64)


def interp_at_z0(A: np.ndarray, k_pt: np.ndarray, w_pt: np.ndarray) -> np.ndarray:
    """A: (t, z, ny, nx)，按每格点固定的 z0 做线性插值 -> (t, ny, nx)。"""
    iy = np.arange(A.shape[2])[:, None]
    ix = np.arange(A.shape[3])[None, :]
    a0 = A[:, k_pt, iy, ix]
    a1 = A[:, k_pt + 1, iy, ix]
    return a0 * (1.0 - w_pt)[None, :, :] + a1 * w_pt[None, :, :]


# ----------------------------------------------------------------------------- 主体
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nc", default=os.path.join("data", "SouthChinaSea", "raw", "2023_0_150.nc"))
    ap.add_argument("--box", nargs=4, type=float, default=[110.0, 116.0, 7.0, 13.0],
                    metavar=("LON0", "LON1", "LAT0", "LAT1"),
                    help="子框（默认 110–116°E、7–13°N）")
    ap.add_argument("--k", type=int, default=200)
    ap.add_argument("--dsig-dz-min", type=float, default=0.08,
                    help="垂向密度梯度阈值 kg/m³/m（越大越严格，默认 0.08）")
    ap.add_argument("--min-depth", type=float, default=10.0,
                    help="只在此深度以下找跃层，避开日照暖层（默认 10 m）")
    ap.add_argument("--min-valid-frac", type=float, default=0.5,
                    help="格点通过阈值的天数比例下限（默认 0.5）")
    ap.add_argument("--fit-end", default=None,
                    help="只在这一天（含）之前的数据上算格点合格率、KMeans 分段与段深度 z*；"
                         "默认用全部日期（测试期信息会进入 z*/分段）")
    ap.add_argument("--min-seg-frac", type=float, default=0.5,
                    help="段-日有效格点比例下限（默认 0.5）")
    ap.add_argument("--chunk", type=int, default=8, help="时间分块（天）")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--segments-cache", default=None)
    ap.add_argument("--split-mode", choices=["time", "random"], default="time")
    ap.add_argument("--train-frac", type=float, default=0.9,
                    help="time 模式下训练集样本占比（按样本累计、以整日为界，默认 0.9）")
    ap.add_argument("--split-date", default=None,
                    help="time 模式下显式指定测试集起始日期（给出时忽略 --train-frac）")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--plot", action="store_true", default=True)
    ap.add_argument("--no-plot", dest="plot", action="store_false")
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join("data", "SouthChinaSea", "2023_k%d" % args.k)
    seg_cache = args.segments_cache or os.path.join("data", "SouthChinaSea",
                                                    "segments_k%d.csv" % args.k)
    os.makedirs(out_dir, exist_ok=True)
    lon0, lon1, lat0, lat1 = args.box
    thr = float(args.dsig_dz_min)

    try:
        ds = xr.open_dataset(args.nc, engine="h5netcdf")
    except (ImportError, ValueError):
        ds = xr.open_dataset(args.nc)
    try:
        lat_all = ds.latitude.values.astype(float)
        lon_all = ds.longitude.values.astype(float)
        dep = ds.depth.values.astype(float)
        time = pd.to_datetime(ds.time.values)
        i0, i1 = np.searchsorted(lat_all, lat0 - 1e-6), np.searchsorted(lat_all, lat1 + 1e-6)
        j0, j1 = np.searchsorted(lon_all, lon0 - 1e-6), np.searchsorted(lon_all, lon1 + 1e-6)
        if i1 <= i0 or j1 <= j0:
            raise SystemExit("子框与数据网格无交集")
        lat = lat_all[i0:i1]
        lon = lon_all[j0:j1]
        nt, nz, ny, nx = len(time), len(dep), len(lat), len(lon)
        print(f"[读取] {args.nc}: 子框 lon {lon[0]:.2f}-{lon[-1]:.2f}（{nx} 点）, "
              f"lat {lat[0]:.2f}-{lat[-1]:.2f}（{ny} 点）, time={nt}, depth={nz} "
              f"({dep[0]:.2f}-{dep[-1]:.2f} m)", flush=True)

        dz = np.diff(dep)
        zmid = 0.5 * (dep[:-1] + dep[1:])
        YY, XX = np.meshgrid(lat, lon, indexing="ij")
        lat_b = lat[:, None]
        lon_b = lon[None, :]

        ocean = np.isfinite(ds.uo.isel(time=0, depth=0, latitude=slice(i0, i1),
                                       longitude=slice(j0, j1)).values)
        print(f"[掩膜] 子框海洋格点 {int(ocean.sum())}/{ocean.size}", flush=True)

        # ---------------- 第一遍：逐格点逐日 dσ0/dz 最大层 ----------------
        g_all = np.full((nt, ny, nx), np.nan, dtype=np.float32)
        z_all = np.full((nt, ny, nx), np.nan, dtype=np.float32)
        for t0 in range(0, nt, args.chunk):
            t1 = min(t0 + args.chunk, nt)
            sl = dict(time=slice(t0, t1), latitude=slice(i0, i1), longitude=slice(j0, j1))
            T = ds.thetao.isel(**sl).values
            S = ds.so.isel(**sl).values
            sig = sigma0_of(T, S, lon_b, lat_b)
            D = np.diff(sig, axis=1) / dz[None, :, None, None]
            D[:, zmid < args.min_depth, :, :] = np.nan     # 跳过近表层
            g_all[t0:t1], z_all[t0:t1] = pycnocline(D, zmid)
            print(f"  [梯度] {t1}/{nt}", end="\r", flush=True)
        print()

        # ---------------- 拟合期（避免测试期信息进入 z*/分段）----------------
        fit_mask = (time <= pd.Timestamp(args.fit_end)) if args.fit_end else np.ones(nt, bool)
        n_fit = int(fit_mask.sum())
        g_fit, z_fit = g_all[fit_mask], z_all[fit_mask]
        print(f"[拟合期] 合格率/分段/段深度只用 {n_fit}/{nt} 天"
              + (f"（≤{args.fit_end}）" if args.fit_end else "（全部日期）"), flush=True)

        # ---------------- 阈值诊断 ----------------
        sweep = []
        for t in (0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12):
            m = ocean[None, :, :] & (g_fit >= t)
            zz = z_fit[m]
            sweep.append(dict(threshold=t, coverage=float(m.sum() / ocean.sum() / n_fit),
                              z50=float(np.nanmedian(zz)) if zz.size else None,
                              z90=float(np.nanpercentile(zz, 90)) if zz.size else None))
        print("[阈值扫描] 阈值 kg/m³/m | 格点-日通过率 | 跃层深度 p50/p90 (m)")
        for s in sweep:
            print("   %.2f  %6.1f%%  %5.0f / %5.0f" % (
                s["threshold"], 100 * s["coverage"], s["z50"] or np.nan, s["z90"] or np.nan))

        # ---------------- 分段 ----------------
        frac_valid = np.nanmean(np.where(np.isfinite(g_fit), g_fit >= thr, np.nan), axis=0)
        eligible = ocean & (frac_valid >= args.min_valid_frac)
        ys, xs = np.where(eligible)
        if len(ys) < args.k:
            raise SystemExit(f"有效格点 {len(ys)} 少于 K={args.k}，请降低 K 或阈值")
        print(f"[筛选] 通过率≥{args.min_valid_frac:.0%} 的格点 {len(ys)}/{int(ocean.sum())} "
              f"({100 * len(ys) / max(int(ocean.sum()), 1):.1f}%)", flush=True)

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
        print(f"[分段] K={args.k}，每段平均 {len(ys) / args.k:.1f} 个格点", flush=True)

        # 段跃层深度：段内“通过阈值”的格点-日 z* 均值（只用拟合期），固定不随时间变化
        seg_z = np.full(args.k, np.nan)
        seg_cnt = np.zeros(args.k, dtype=np.int64)
        for s in range(args.k):
            m = (lab_grid == s)
            gs = g_fit[:, m]
            zs = z_fit[:, m]
            ok = np.isfinite(gs) & (gs >= thr)
            seg_cnt[s] = int(ok.sum())
            if seg_cnt[s] > 0:
                seg_z[s] = float(np.nanmean(zs[ok]))
        need = 0.2 * seg_size * n_fit
        bad = seg_cnt < need
        if bad.any():
            print(f"[警告] {int(bad.sum())} 个段有效样本过少，置空", flush=True)
            seg_z[bad] = np.nan
            lab_grid[np.isin(lab_grid, np.where(bad)[0])] = -1
        z0_pt = np.full((ny, nx), np.nan)
        for s in range(args.k):
            if np.isfinite(seg_z[s]):
                z0_pt[lab_grid == s] = seg_z[s]
        print(f"[跃层] 段深度 {np.nanmin(seg_z):.2f}-{np.nanmax(seg_z):.2f} m，"
              f"均值 {np.nanmean(seg_z):.2f} m", flush=True)

        # ---------------- 第二遍：在段深度取 T/S/u/v ----------------
        k_pt_all, w_pt_all = prep_z0_lookup(np.nan_to_num(z0_pt, nan=dep[0]), dep)
        lab_flat = lab_grid[ys, xs].astype(np.int64)
        keep = lab_flat >= 0
        lab_flat = lab_flat[keep]
        yk, xk = ys[keep], xs[keep]
        nseg = args.k
        rows = []
        for t0 in range(0, nt, args.chunk):
            t1 = min(t0 + args.chunk, nt)
            sl = dict(time=slice(t0, t1), latitude=slice(i0, i1), longitude=slice(j0, j1))
            T = ds.thetao.isel(**sl).values
            S = ds.so.isel(**sl).values
            U = ds.uo.isel(**sl).values
            V = ds.vo.isel(**sl).values
            vals = {
                "so": interp_at_z0(S, k_pt_all, w_pt_all),
                "thetao": interp_at_z0(T, k_pt_all, w_pt_all),
                "uo": interp_at_z0(U, k_pt_all, w_pt_all),
                "vo": interp_at_z0(V, k_pt_all, w_pt_all),
            }
            g_chunk = g_all[t0:t1]
            for di in range(t1 - t0):
                ti = t0 + di
                m = np.isfinite(vals["so"][di, yk, xk]) & np.isfinite(vals["thetao"][di, yk, xk]) \
                    & np.isfinite(vals["uo"][di, yk, xk]) & np.isfinite(vals["vo"][di, yk, xk]) \
                    & np.isfinite(g_chunk[di, yk, xk])
                cnt = np.bincount(lab_flat[m], minlength=nseg)
                ok_seg = (cnt >= args.min_seg_frac * seg_size) & (cnt > 0)
                if not ok_seg.any():
                    continue
                s_idx = np.where(ok_seg)[0]
                idx = m & np.isin(lab_flat, s_idx)
                l = lab_flat[idx]
                sums_g = np.bincount(l, weights=g_chunk[di, yk, xk][idx], minlength=nseg)
                gmean = np.where(ok_seg, sums_g / np.maximum(cnt, 1), np.nan)
                rows_day = {}
                for name in ("so", "thetao", "uo", "vo"):
                    v = vals[name][di, yk, xk][idx]
                    sums = np.bincount(l, weights=v, minlength=nseg)
                    rows_day[name] = np.where(ok_seg, sums / np.maximum(cnt, 1), np.nan)
                d = time[ti]
                for s in s_idx:
                    if not np.isfinite(gmean[s]) or gmean[s] < thr:
                        continue
                    rows.append((d, ti, s + 1, centers[s, 0], centers[s, 1], seg_z[s],
                                 rows_day["so"][s], rows_day["thetao"][s],
                                 rows_day["uo"][s], rows_day["vo"][s], gmean[s]))
            print(f"  [聚合] {t1}/{nt}", end="\r", flush=True)
        print()

        df = pd.DataFrame(rows, columns=["date", "t_index", "segment_id", "latitude",
                                         "longitude", "depth", "so", "thetao",
                                         "uo", "vo", "dsig_dz"])
        df = df.dropna(subset=["so", "thetao", "uo", "vo"]).reset_index(drop=True)
        df["date"] = pd.to_datetime(df["date"])
        df["t_numeric"] = ((df["date"] - BASE_DATE) / pd.Timedelta(days=1)).astype(int)
        df["time"] = (df["t_numeric"] * 86400.0).astype(float)
        df = df[["date", "t_numeric", "time", "segment_id", "latitude", "longitude",
                 "depth", "so", "thetao", "uo", "vo", "dsig_dz"]].copy()
        df["date"] = df["date"].dt.strftime("%Y-%m-%d")
        print(f"[样本] {len(df)} 行；段数 {df.segment_id.nunique()}；"
              f"日期 {df.date.min()}..{df.date.max()}", flush=True)

        # ---------------- 切分 ----------------
        if args.split_mode == "time":
            dts = pd.to_datetime(df["date"])
            dates = np.sort(dts.unique())
            if args.split_date is not None:
                cutoff = pd.Timestamp(args.split_date)
                split_i = int(np.searchsorted(dates, np.datetime64(cutoff)))
                by = "split_date"
            else:
                # 按时序累计样本数切：取“训练样本不超过 train_frac”的最后一个整日，
                # 保证不跨日、不混入未来样本，同时 train/test 行数比例贴近 90/10。
                per_day = dts.value_counts().sort_index()
                cum = np.cumsum(per_day.values)
                split_i = int(np.searchsorted(cum, args.train_frac * len(df), side="right"))
                by = "train_frac"
            split_i = max(1, min(split_i, len(dates) - 1))
            train_dates, test_dates = dates[:split_i], dates[split_i:]
            train_df = df[dts.isin(train_dates)].copy()
            test_df = df[dts.isin(test_dates)].copy()
            split_info = {
                "mode": "time", "by": by,
                "train_frac_target": float(args.train_frac),
                "split_date": str(pd.Timestamp(test_dates[0]).date()),
                "train_dates": int(len(train_dates)), "test_dates": int(len(test_dates)),
                "train_rows": int(len(train_df)), "test_rows": int(len(test_df)),
                "train_row_frac": float(len(train_df) / len(df)),
                "train_day_frac": float(len(train_dates) / len(dates)),
                "train_start": str(pd.Timestamp(train_dates[0]).date()),
                "train_end": str(pd.Timestamp(train_dates[-1]).date()),
                "test_start": str(pd.Timestamp(test_dates[0]).date()),
                "test_end": str(pd.Timestamp(test_dates[-1]).date()),
            }
            print(f"[切分] 训练 {split_info['train_start']}..{split_info['train_end']} "
                  f"（{split_info['train_dates']} 天, {len(train_df)} 行, "
                  f"{100 * split_info['train_row_frac']:.1f}%）| "
                  f"测试 {split_info['test_start']}..{split_info['test_end']} "
                  f"（{split_info['test_dates']} 天, {len(test_df)} 行, "
                  f"{100 * (1 - split_info['train_row_frac']):.1f}%）", flush=True)
        else:
            train_df, test_df = train_test_split(df, test_size=args.test_size,
                                                 random_state=args.seed, shuffle=True)
            split_info = {"mode": "random", "test_size": args.test_size, "seed": args.seed,
                          "train_rows": int(len(train_df)), "test_rows": int(len(test_df))}

        # ---------------- 落盘 ----------------
        df.to_csv(os.path.join(out_dir, "processed_data_mean.csv"), index=False, encoding="utf-8")
        train_df.to_csv(os.path.join(out_dir, "processed_data_mean_train.csv"),
                        index=False, encoding="utf-8")
        test_df.to_csv(os.path.join(out_dir, "processed_data_mean_test.csv"),
                       index=False, encoding="utf-8")
        seg_df = pd.DataFrame({
            "segment_id": np.arange(1, args.k + 1),
            "latitude": centers[:, 0],
            "longitude": centers[:, 1],
            "depth": seg_z,
            "n_points": seg_size,
            "n_samples": seg_cnt,
        })
        seg_df.to_csv(seg_cache, index=False, encoding="utf-8")

        meta = {
            "source_nc": args.nc, "box": [lon0, lon1, lat0, lat1],
            "grid": {"nx": nx, "ny": ny, "nz": nz, "nt": nt},
            "k": args.k, "dsig_dz_min": thr, "min_depth": args.min_depth,
            "min_valid_frac": args.min_valid_frac, "min_seg_frac": args.min_seg_frac,
            "fit_end": args.fit_end,
            "eligible_points": int(len(ys)), "ocean_points": int(ocean.sum()),
            "rows": int(len(df)), "segments": int(df.segment_id.nunique()),
            "depth_stats": {"min": float(df.depth.min()), "max": float(df.depth.max()),
                            "mean": float(df.depth.mean())},
            "dsig_stats": {"min": float(df.dsig_dz.min()), "max": float(df.dsig_dz.max()),
                           "mean": float(df.dsig_dz.mean())},
            "sweep": sweep, "split": split_info, "gsw_version": gsw.__version__,
        }
        with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        print(f"[输出] {os.path.join(out_dir, 'processed_data_mean.csv')}: {df.shape}")
        print(f"[输出] train {train_df.shape} / test {test_df.shape}；"
              f"段文件 {seg_cache}", flush=True)
        print(f"[统计] 深度 {df.depth.min():.2f}-{df.depth.max():.2f} m（均值 "
              f"{df.depth.mean():.2f}）；dσ0/dz 均值 {df.dsig_dz.mean():.3f} kg/m³/m", flush=True)

        # ---------------- 段位图 ----------------
        if args.plot:
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(figsize=(7.2, 6.2))
                sc = ax.scatter(seg_df.longitude, seg_df.latitude, c=seg_df.depth,
                                s=18, cmap="viridis", edgecolors="none")
                ax.set_xlabel("Longitude (°E)")
                ax.set_ylabel("Latitude (°N)")
                ax.set_title("SCS segments (K=%d, dσ0/dz ≥ %.2f, z>%.0f m)"
                             % (args.k, thr, args.min_depth), fontsize=10)
                ax.set_xlim(lon0, lon1)
                ax.set_ylim(lat0, lat1)
                ax.set_aspect(1.0 / np.cos(np.deg2rad(float(np.mean(lat)))))
                ax.grid(alpha=0.3, ls=":")
                cb = fig.colorbar(sc, ax=ax, shrink=0.9)
                cb.set_label("pycnocline depth (m)")
                fig.tight_layout()
                fig.savefig(os.path.join(out_dir, "segments_map.png"), dpi=150)
                plt.close(fig)
                print("[图] segments_map.png", flush=True)
            except ImportError:
                print("[提示] 未安装 matplotlib，跳过段位图", flush=True)

        return 0
    finally:
        ds.close()


if __name__ == "__main__":
    raise SystemExit(main())
