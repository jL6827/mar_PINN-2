#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_thermocline_b2.py —— B2 方案：从原始 Copernicus 数据定位温跃层，聚合为 100 段 × 214 天。

流程
 1. 读取 data/B2/raw/<year>_0_150.nc（thetao/so/uo/vo，深度 0–150 m，覆盖完整温跃层）
 2. 质量过滤：剔除缺测；温度 [-2,40] °C、盐度 [0,50] PSU
 3. 温跃层定位：逐 (时间, 纬, 经) 取垂向温度梯度 |dT/dz| 最大层的中点深度
 4. 空间分段（100 段，跨年共用）：在“常年有效”的水平格点上做确定性 k-means（K=100），
    中心按纬度/经度排序编号 1..100，并保存到 data/B2/segments.csv 供所有年份复用
      - 段坐标 = 段内格点经纬均值（年际一致）
      - 段深度 = 当年该段温跃层深度的均值（逐点逐日平均；格式与 2023 一致：段内不随时间变化）
      - 段变量 = 段内各格点在“该段深度”处垂向线性插值后的均值
 5. 输出 data/B2/<year>/processed_data_mean.csv
    （列：time, segment_id, latitude, longitude, depth, so, thetao, uo, vo；100×214 = 21,400 行）

用法
  & 'E:\\envs\\Anaconda3\\envs\\marine_env\\python.exe' extract_thermocline_b2.py --year 2023 [--rebuild-segments]
"""

# --- 把项目根目录加入模块搜索路径（脚本/模块已按功能分类）---
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))

import argparse
import os

import numpy as np
import pandas as pd
import xarray as xr

K_SEG = 100
T_RANGE = (-2.0, 40.0)
S_RANGE = (0.0, 50.0)


def vert_interp(A, dep, z0):
    """沿深度线性插值到标量 z0；A: (t, z, y, x) -> (t, y, x)"""
    if z0 <= dep[0]:
        return A[:, 0]
    if z0 >= dep[-1]:
        return A[:, -1]
    k = int(np.clip(np.searchsorted(dep, z0) - 1, 0, len(dep) - 2))
    w = (z0 - dep[k]) / (dep[k + 1] - dep[k])
    return A[:, k] * (1.0 - w) + A[:, k + 1] * w


def thermocline_depth(T, dep):
    """|dT/dz| 最大层的中点深度 -> (t, y, x)"""
    dTdz = np.diff(T, axis=1) / np.diff(dep)[None, :, None, None]
    dTdz[~np.isfinite(dTdz)] = np.nan
    z_mid = 0.5 * (dep[:-1] + dep[1:])
    allnan = ~np.isfinite(dTdz).any(axis=1)
    k = np.where(np.isfinite(dTdz), np.abs(dTdz), -np.inf).argmax(axis=1)
    return np.where(allnan, np.nan, z_mid[k])


def kmeans_labels(pts, K=K_SEG, iters=300):
    """确定性 k-means（10×10 均匀种子初始化），返回标签（长度 n）"""
    y0, x0 = pts.min(axis=0)
    y1, x1 = pts.max(axis=0)
    n_side = int(np.round(np.sqrt(K)))
    gy = np.linspace(y0, y1, n_side)
    gx = np.linspace(x0, x1, n_side)
    cents = np.array([[a, b] for a in gy for b in gx], dtype=float)
    K = len(cents)
    lab = np.zeros(len(pts), dtype=int)
    for _ in range(iters):
        d = ((pts[:, None, :] - cents[None, :, :]) ** 2).sum(-1)
        new_lab = d.argmin(axis=1)
        new_cents = cents.copy()
        for k in range(K):
            m = new_lab == k
            if m.any():
                new_cents[k] = pts[m].mean(axis=0)
        # 空簇：把离自身质心最远的点划给它
        for k in range(K):
            if not (new_lab == k).any():
                dd = d[np.arange(len(pts)), new_lab]
                i = int(np.argmax(dd))
                new_lab[i] = k
                new_cents[k] = pts[i]
        if np.array_equal(new_lab, lab) and np.allclose(new_cents, cents):
            lab = new_lab
            break
        lab, cents = new_lab, new_cents
    return lab, cents


def build_segments(nc, cache, K=K_SEG, rebuild=False):
    """在“常年有效”的水平格点上建立/复用 100 段划分。"""
    if os.path.exists(cache) and not rebuild:
        seg = pd.read_csv(cache)
        print(f"[分段] 复用 {cache}（{seg.segment_id.nunique()} 段）")
        return seg
    ds = xr.open_dataset(nc)
    lat = ds.latitude.values.astype(float)
    lon = ds.longitude.values.astype(float)
    mask = np.isfinite(ds.uo.values).any(axis=(0, 1))          # (ny, nx) 常年有效水平点
    yy, xx = np.meshgrid(lat, lon, indexing="ij")
    pts = np.column_stack([yy[mask], xx[mask]])
    lab, cents = kmeans_labels(pts, K=K)
    # 段号按质心纬度、经度排序，保证跨年稳定
    order = np.lexsort((cents[:, 1], cents[:, 0]))
    remap = {old: new + 1 for new, old in enumerate(order)}
    seg_id = np.array([remap[l] for l in lab])
    iy, ix = np.where(mask)
    seg = pd.DataFrame({"segment_id": seg_id, "latitude": pts[:, 0], "longitude": pts[:, 1],
                        "lat_index": iy, "lon_index": ix})
    seg = seg.sort_values(["segment_id", "latitude", "longitude"]).reset_index(drop=True)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    seg.to_csv(cache, index=False)
    print(f"[分段] 新建 {cache}：{seg.segment_id.nunique()} 段，平均每段 {len(seg)/seg.segment_id.nunique():.1f} 个格点")
    return seg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--raw-dir", default=os.path.join("data", "B2", "raw"))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--segments-cache", default=os.path.join("data", "B2", "segments.csv"))
    ap.add_argument("--rebuild-segments", action="store_true")
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join("data", "B2", str(args.year))
    os.makedirs(out_dir, exist_ok=True)
    nc = os.path.join(args.raw_dir, f"{args.year}_0_150.nc")

    seg = build_segments(nc, args.segments_cache, rebuild=args.rebuild_segments)

    ds = xr.open_dataset(nc)
    dep = ds.depth.values.astype(float)
    time = pd.to_datetime(ds.time.values)
    T = ds.thetao.values.astype(float)
    S = ds.so.values.astype(float)
    U = ds.uo.values.astype(float)
    V = ds.vo.values.astype(float)
    nt, nz, ny, nx = T.shape
    print(f"[读取] {nc}: time={nt}, depth={nz} ({dep.min():.1f}-{dep.max():.1f} m), lat={ny}, lon={nx}")

    ok = (np.isfinite(T) & np.isfinite(S) & np.isfinite(U) & np.isfinite(V)
          & (T >= T_RANGE[0]) & (T <= T_RANGE[1]) & (S >= S_RANGE[0]) & (S <= S_RANGE[1]))
    print(f"[QC] 有效格点比例 {ok.mean():.3f}")

    z_th = thermocline_depth(T, dep)
    print(f"[跃层] |dT/dz| 最大层深度：均值 {np.nanmean(z_th):.2f} m，"
          f"P10 {np.nanpercentile(z_th,10):.2f}，P90 {np.nanpercentile(z_th,90):.2f} m")

    rows = []
    for sid, g in seg.groupby("segment_id"):
        yi = g.lat_index.values
        xi = g.lon_index.values
        seg_lat = float(g.latitude.mean())
        seg_lon = float(g.longitude.mean())
        seg_z = float(np.nanmean(z_th[:, yi][:, :, xi]))
        vals = {}
        for name, A in [("so", S), ("thetao", T), ("uo", U), ("vo", V)]:
            B = vert_interp(A, dep, seg_z)[:, yi][:, :, xi]        # (t, n_member)
            B = np.where(np.isfinite(B), B, np.nan)
            vals[name] = np.nanmean(B, axis=(1, 2))   # 同时对纬度/经度成员轴求均值
        for t_i in range(nt):
            rows.append((time[t_i], int(sid), seg_lat, seg_lon, seg_z,
                         vals["so"][t_i], vals["thetao"][t_i], vals["uo"][t_i], vals["vo"][t_i]))

    df = pd.DataFrame(rows, columns=["time", "segment_id", "latitude", "longitude",
                                     "depth", "so", "thetao", "uo", "vo"])
    path = os.path.join(out_dir, "processed_data_mean.csv")
    df.to_csv(path, index=False, date_format="%Y-%m-%d")
    print(f"[输出] {path}: {df.shape}（段数 {df.segment_id.nunique()}，天数 {df.time.nunique()}）")
    print(f"       depth 均值 {df.depth.mean():.2f} 标准差 {df.depth.std():.2f} 范围 {df.depth.min():.2f}..{df.depth.max():.2f}")
    for c in ["so", "thetao", "uo", "vo"]:
        print(f"       {c:7s} 均值 {df[c].mean():+.4f} 标准差 {df[c].std():.4f}"
              f" 缺失 {int(df[c].isna().sum())}")


if __name__ == "__main__":
    main()
