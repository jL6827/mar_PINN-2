#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scs_leakage_diag.py —— 量化南海数据集里“测试期信息”进入 z* 与分段两条通路的程度。

不重训、不改数据，只做诊断：
  1) 复现现有 K=200 分段与段深度 z*（全 214 天，应当与 data/SouthChinaSea/segments_k200.csv 一致）；
  2) 用训练期（3-01..9-14）单独重算同一套分段的 z*，给出 |Δz*| 的 p50/p90/max；
  3) 用训练期单独重跑 KMeans(K=200)，与现有分段做 Hungarian 匹配，给出被换段格点比例、
     ARI，以及被换段格点的 z* 变化量级；
  4) 按任务给定阈值判定是否“泄漏影响可忽略”。

输出（默认 outputs/SouthChinaSea/baselines/）：
  leakage_zstar.csv       每个 segment 的 z_all / z_train_same_seg / delta
  leakage_segments.json   分段对比统计与判定
  leakage_summary.csv     一行摘要

用法：
  & 'E:\\envs\\Anaconda3\\envs\\mar_PINN-2\\python.exe' scripts\\analysis\\scs_leakage_diag.py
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
from sklearn.metrics import adjusted_rand_score

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:  # pragma: no cover
        pass

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, _ROOT)
from scripts.data_prep.extract_thermocline_scs import sigma0_of, pycnocline  # noqa: E402

BASE_DATE = pd.Timestamp("2023-03-01")
TRAIN_END = pd.Timestamp("2023-09-14")


def segment_labels(points_xy, k, seed):
    """KMeans + 按（纬度,经度）排序重编号，与提取脚本一致。"""
    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    lab = km.fit_predict(points_xy)
    centers = km.cluster_centers_
    order = np.lexsort((centers[:, 1], centers[:, 0]))
    remap = np.empty(k, dtype=int)
    remap[order] = np.arange(1, k + 1)
    return remap[lab] - 1, centers[order]


def seg_depths(labels_grid, g_all, z_all, thr, nseg):
    """段深度：段内达标格点-日的 z* 均值。"""
    z = np.full(nseg, np.nan)
    cnt = np.zeros(nseg, dtype=np.int64)
    for s in range(nseg):
        m = labels_grid == s
        if not m.any():
            continue
        gs, zs = g_all[:, m], z_all[:, m]
        ok = np.isfinite(gs) & (gs >= thr)
        cnt[s] = int(ok.sum())
        if cnt[s] > 0:
            z[s] = float(np.nanmean(zs[ok]))
    return z, cnt


def hungarian_map(ca, cb):
    """把 cb 的簇映射到 ca 的簇（按质心距离最小）。ca=旧, cb=新。"""
    from scipy.optimize import linear_sum_assignment
    d = np.linalg.norm(ca[:, None, :] - cb[None, :, :], axis=2)
    ia, ib = linear_sum_assignment(d)
    inv = np.full(len(cb), -1, dtype=int)
    inv[ib] = ia
    return inv, float(d[ia, ib].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nc", default=os.path.join("data", "SouthChinaSea", "raw", "2023_0_150.nc"))
    ap.add_argument("--segments", default=os.path.join("data", "SouthChinaSea", "segments_k200.csv"))
    ap.add_argument("--out-dir", default=os.path.join("outputs", "SouthChinaSea", "baselines"))
    ap.add_argument("--box", nargs=4, type=float, default=[110.0, 116.0, 7.0, 13.0])
    ap.add_argument("--k", type=int, default=200)
    ap.add_argument("--dsig-dz-min", type=float, default=0.08)
    ap.add_argument("--min-depth", type=float, default=10.0)
    ap.add_argument("--min-valid-frac", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--zstar-tol", type=float, default=2.0)
    ap.add_argument("--change-tol", type=float, default=0.10)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    thr = float(args.dsig_dz_min)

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
        dz = np.diff(dep)
        zmid = 0.5 * (dep[:-1] + dep[1:])
        lat_b, lon_b = lat[:, None], lon[None, :]
        ocean = np.isfinite(ds.uo.isel(time=0, depth=0, latitude=slice(i0, i1),
                                       longitude=slice(j0, j1)).values)
        print(f"[读取] 子框 {ny}x{nx}, {nt} 天, 海洋格点 {int(ocean.sum())}", flush=True)

        g_all = np.full((nt, ny, nx), np.nan, dtype=np.float32)
        z_all = np.full((nt, ny, nx), np.nan, dtype=np.float32)
        cache = os.path.join(args.out_dir, "_grad_cache.npz")
        if os.path.exists(cache):
            cc = np.load(cache)
            if cc["g"].shape == g_all.shape:
                g_all, z_all = cc["g"], cc["z"]
                print(f"[缓存] 读取 {cache}", flush=True)
        if not np.isfinite(g_all).any():
            for t0 in range(0, nt, args.chunk):
                t1 = min(t0 + args.chunk, nt)
                sl = dict(time=slice(t0, t1), latitude=slice(i0, i1), longitude=slice(j0, j1))
                T = ds.thetao.isel(**sl).values
                S = ds.so.isel(**sl).values
                sig = sigma0_of(T, S, lon_b, lat_b)
                D = np.diff(sig, axis=1) / dz[None, :, None, None]
                D[:, zmid < args.min_depth, :, :] = np.nan
                g_all[t0:t1], z_all[t0:t1] = pycnocline(D, zmid)
                print(f"  [梯度] {t1}/{nt}", end="\r", flush=True)
            print()
            np.savez_compressed(cache, g=g_all, z=z_all)
    finally:
        ds.close()

    train_mask = (time <= TRAIN_END)
    print(f"[时段] 训练 {train_mask.sum()} 天, 测试 {(~train_mask).sum()} 天", flush=True)

    def elig(g_arr, days):
        frac = np.nanmean(np.where(np.isfinite(g_arr[days]), g_arr[days] >= thr, np.nan), axis=0)
        return ocean & (frac >= args.min_valid_frac)

    # ---------- 复现全时段分段 ----------
    el_all = elig(g_all, slice(None))
    ys, xs = np.where(el_all)
    lab_all, cen_all = segment_labels(np.column_stack([lat[ys], lon[xs]]), args.k, args.seed)
    lg_all = np.full((ny, nx), -1, dtype=int)
    lg_all[ys, xs] = lab_all
    z_all_rep, cnt_all = seg_depths(lg_all, g_all, z_all, thr, args.k)
    print(f"[复现] 合格格点 {len(ys)}, 段深度 {np.nanmin(z_all_rep):.2f}-{np.nanmax(z_all_rep):.2f} m",
          flush=True)

    seg_ref = pd.read_csv(args.segments)
    d_cen = np.nanmax(np.linalg.norm(cen_all - seg_ref[["latitude", "longitude"]].values, axis=1))
    d_z = np.nanmax(np.abs(z_all_rep - seg_ref["depth"].values))
    print(f"[复现] 与 segments_k200.csv 对比：质心最大偏差 {d_cen:.4f}°, z* 最大偏差 {d_z:.3f} m",
          flush=True)

    # ---------- (a) 同一分段、训练期单独重算 z* ----------
    z_train_same, _ = seg_depths(lg_all, g_all[train_mask], z_all[train_mask], thr, args.k)
    delta = z_train_same - z_all_rep
    absd = np.abs(delta[np.isfinite(delta)])
    z_p50, z_p90, z_max = (float(np.percentile(absd, 50)), float(np.percentile(absd, 90)),
                           float(absd.max()))
    leak_z = pd.DataFrame({
        "segment_id": np.arange(1, args.k + 1),
        "z_all_days": z_all_rep,
        "z_train_days_same_seg": z_train_same,
        "delta_train_minus_all": delta,
    })
    leak_z.to_csv(os.path.join(args.out_dir, "leakage_zstar.csv"), index=False, encoding="utf-8")
    print(f"[z*] |Δz*| p50={z_p50:.3f} m, p90={z_p90:.3f} m, max={z_max:.3f} m", flush=True)

    # ---------- (b) 训练期单独重跑 KMeans ----------
    el_tr = elig(g_all, train_mask)
    yt, xt = np.where(el_tr)
    lab_tr, cen_tr = segment_labels(np.column_stack([lat[yt], lon[xt]]), args.k, args.seed)
    lg_tr = np.full((ny, nx), -1, dtype=int)
    lg_tr[yt, xt] = lab_tr
    z_tr, _ = seg_depths(lg_tr, g_all[train_mask], z_all[train_mask], thr, args.k)

    # Hungarian：训练期簇 -> 全时段簇
    inv, mean_shift = hungarian_map(cen_all, cen_tr)  # inv[tr_label] = all_label

    common = el_all & el_tr
    same = common & (lg_all >= 0) & (lg_tr >= 0)
    old_lab = lg_all[same]
    new_lab_matched = inv[lg_tr[same]]
    changed = old_lab != new_lab_matched
    changed_frac = float(changed.mean()) if same.any() else float("nan")
    ari = float(adjusted_rand_score(old_lab, new_lab_matched)) if same.any() else float("nan")
    n_only_all = int((el_all & ~el_tr).sum())
    n_only_tr = int((el_tr & ~el_all).sum())
    n_common = int(common.sum())

    # 被换段格点的 z* 变化：新旧段（都用训练期-only 的 z*）
    dz_changed = np.abs(z_tr[lg_tr[same][changed]] - z_tr[old_lab[changed]]) \
        if changed.any() else np.array([np.nan])
    dz_changed = dz_changed[np.isfinite(dz_changed)]
    dz_p50 = float(np.percentile(dz_changed, 50)) if dz_changed.size else float("nan")
    dz_p90 = float(np.percentile(dz_changed, 90)) if dz_changed.size else float("nan")
    dz_max = float(dz_changed.max()) if dz_changed.size else float("nan")

    negligible = bool(z_p90 < args.zstar_tol and changed_frac < args.change_tol)
    seg_stats = {
        "k": args.k, "seed": args.seed, "threshold": thr,
        "grid": {"ny": ny, "nx": nx},
        "reproduction": {"center_max_dlonlat": float(d_cen), "zstar_max_diff_m": float(d_z),
                         "matched_reference": bool(d_cen < 1e-3 and d_z < 0.05)},
        "zstar_leak": {"p50_m": z_p50, "p90_m": z_p90, "max_m": z_max,
                       "n_segments": int(np.isfinite(delta).sum())},
        "segmentation_leak": {
            "n_eligible_all": int(el_all.sum()), "n_eligible_train": int(el_tr.sum()),
            "n_common": n_common, "n_only_all": n_only_all, "n_only_train": n_only_tr,
            "changed_fraction_common": changed_frac, "ari": ari,
            "matched_centroid_mean_shift_deg": float(mean_shift),
            "zstar_change_changed_points_p50_m": dz_p50,
            "zstar_change_changed_points_p90_m": dz_p90,
            "zstar_change_changed_points_max_m": dz_max,
        },
        "criteria": {"zstar_p90_below_m": args.zstar_tol, "changed_fraction_below": args.change_tol},
        "negligible": negligible,
    }
    with open(os.path.join(args.out_dir, "leakage_segments.json"), "w", encoding="utf-8") as f:
        json.dump(seg_stats, f, ensure_ascii=False, indent=2)

    pd.DataFrame([{
        "zstar_p50_m": z_p50, "zstar_p90_m": z_p90, "zstar_max_m": z_max,
        "changed_fraction_common": changed_frac, "ari": ari,
        "n_common": n_common, "n_only_all": n_only_all, "n_only_train": n_only_tr,
        "zstar_change_changed_p50_m": dz_p50, "zstar_change_changed_p90_m": dz_p90,
        "negligible": negligible,
    }]).to_csv(os.path.join(args.out_dir, "leakage_summary.csv"), index=False, encoding="utf-8")

    print(f"[分段] 共同格点 {n_common}，换段比例 {changed_frac:.3%}，ARI={ari:.3f}，"
          f"质心平均位移 {mean_shift:.3f}°", flush=True)
    print(f"[换段点] |Δz*| p50={dz_p50:.2f} m, p90={dz_p90:.2f} m, max={dz_max:.2f} m", flush=True)
    print(f"[判定] 泄漏是否可忽略：{'是' if negligible else '否'} "
          f"(需要 |Δz*|p90<{args.zstar_tol} m 且 换段<{args.change_tol:.0%})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
