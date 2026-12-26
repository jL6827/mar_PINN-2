#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""B3 smooth thermocline extraction.

B3 keeps the existing 100 spatial segments but replaces the raw maximum-
gradient depth with a robust, space-time smoothed depth field.

Pipeline
--------
1. Compute the max |dT/dz| midpoint depth for every valid (time, lat, lon).
2. Remove isolated spikes using a short temporal nan-median filter.
3. Smooth the depth field with a normalized 3-D Gaussian kernel:
       time x latitude x longitude.
4. Average the smoothed field over each existing B2 segment.
5. Smooth each segment time series and sample so/thetao/uo/vo at the daily
   smoothed segment depth.
6. Save standard processed_data_mean.csv plus gridded diagnostics for plots.

The original physical equations are not touched.
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import argparse, json, os, warnings
import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import gaussian_filter

VARS = ["so", "thetao", "uo", "vo"]
T_RANGE = (-2.0, 40.0)
S_RANGE = (0.0, 50.0)


def raw_thermocline_depth(T, dep):
    """Return max |dT/dz| midpoint depth, shape (time, lat, lon)."""
    dtdz = np.diff(T, axis=1) / np.diff(dep)[None, :, None, None]
    dtdz[~np.isfinite(dtdz)] = np.nan
    z_mid = 0.5 * (dep[:-1] + dep[1:])
    any_valid = np.isfinite(dtdz).any(axis=1)
    kmax = np.where(np.isfinite(dtdz), np.abs(dtdz), -np.inf).argmax(axis=1)
    z = np.take_along_axis(z_mid[None, :, None, None], kmax[:, None, :, :], axis=1)[:, 0, :, :]
    return np.where(any_valid, z, np.nan)


def nan_median_time(z, window=5):
    """Small temporal nan-median filter, shape (time, lat, lon)."""
    if window <= 1:
        return z.copy()
    if window % 2 == 0:
        window += 1
    pad = window // 2
    zz = np.pad(z, ((pad, pad), (0, 0), (0, 0)), mode="constant", constant_values=np.nan)
    win = np.lib.stride_tricks.sliding_window_view(zz, window, axis=0)
    # win shape: (time, lat, lon, window)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = np.nanmedian(win, axis=-1)
    valid_count = np.sum(np.isfinite(win), axis=-1)
    out = np.where(valid_count >= max(2, window // 2), out, np.nan)
    return out


def nan_gaussian(z, sigma):
    """Normalized Gaussian smoothing that keeps land/missing areas masked."""
    sigma = tuple(float(v) for v in sigma)
    valid = np.isfinite(z).astype(float)
    if valid.sum() == 0:
        return z.copy()
    z0 = np.where(np.isfinite(z), z, 0.0)
    num = gaussian_filter(z0, sigma=sigma, mode="nearest", truncate=4.0)
    den = gaussian_filter(valid, sigma=sigma, mode="nearest", truncate=4.0)
    out = num / np.maximum(den, 1e-8)
    supported = den > 0.02
    return np.where(supported, out, np.nan)


def smooth_depth_field(raw, sigma_time=3.0, sigma_space=1.2, median_window=5,
                       min_depth=5.0, max_depth=120.0, spike_limit=18.0):
    """Robustly clean and smooth a 3-D thermocline depth field."""
    z = raw.astype(float).copy()
    z = np.where((z >= min_depth) & (z <= max_depth), z, np.nan)

    med = nan_median_time(z, median_window)
    # Keep points close to their short temporal median; replace isolated spikes.
    residual = z - med
    z_clean = np.where(np.isfinite(residual) & (np.abs(residual) <= spike_limit), z, np.nan)
    # For gaps caused only by the median support, keep the median estimate.
    z_clean = np.where(~np.isfinite(z_clean) & np.isfinite(med), med, z_clean)

    # Initial light smoothing for a stable field, then the requested final smooth.
    light = nan_gaussian(z_clean, (0.8, 0.45, 0.45))
    z_clean = np.where(np.isfinite(z_clean), z_clean, light)
    smooth = nan_gaussian(z_clean, (sigma_time, sigma_space, sigma_space))
    smooth = np.clip(smooth, min_depth, max_depth)
    return z, z_clean, med, smooth


def nan_gaussian_1d(x, sigma=2.0):
    """Normalized Gaussian smoothing for one time series."""
    x = np.asarray(x, dtype=float)
    valid = np.isfinite(x).astype(float)
    if valid.sum() == 0:
        return x.copy()
    z = np.where(np.isfinite(x), x, 0.0)
    num = gaussian_filter(z, sigma=float(sigma), mode="nearest", truncate=4.0)
    den = gaussian_filter(valid, sigma=float(sigma), mode="nearest", truncate=4.0)
    return num / np.maximum(den, 1e-8)


def vertical_sample(field, depth, z0):
    """Linear vertical interpolation at scalar z0 for one time slice."""
    z0 = float(np.clip(z0, depth[0], depth[-1]))
    k = int(np.clip(np.searchsorted(depth, z0) - 1, 0, len(depth) - 2))
    w = (z0 - depth[k]) / (depth[k + 1] - depth[k])
    return field[k] * (1.0 - w) + field[k + 1] * w


def sample_segment_variable(A, dep, z_seg_t, yi, xi):
    """Sample a variable for one segment on all days."""
    nt = A.shape[0]
    out = np.empty(nt, dtype=float)
    for t in range(nt):
        plane = vertical_sample(A[t], dep, z_seg_t[t])
        vals = plane[yi, xi]
        out[t] = np.nanmean(vals) if np.isfinite(vals).any() else np.nan
    return out


def load_segments(path):
    seg = pd.read_csv(path)
    required = {"segment_id", "latitude", "longitude", "lat_index", "lon_index"}
    missing = required - set(seg.columns)
    if missing:
        raise ValueError(f"segments file missing columns: {sorted(missing)}")
    return seg.sort_values(["segment_id", "latitude", "longitude"]).reset_index(drop=True)


def build_year(args):
    raw_path = args.raw or os.path.join("data", "B2", "raw", f"{args.year}_0_150.nc")
    ds = xr.open_dataset(raw_path)
    dep = ds.depth.values.astype(float)
    lat = ds.latitude.values.astype(float)
    lon = ds.longitude.values.astype(float)
    time = pd.to_datetime(ds.time.values)
    T = ds.thetao.values.astype(float)
    S = ds.so.values.astype(float)
    U = ds.uo.values.astype(float)
    V = ds.vo.values.astype(float)
    nt, nz, ny, nx = T.shape

    raw_z = raw_thermocline_depth(T, dep)
    raw_z, clean_z, med_z, smooth_z = smooth_depth_field(
        raw_z,
        sigma_time=args.sigma_time,
        sigma_space=args.sigma_space,
        median_window=args.median_window,
        min_depth=args.min_depth,
        max_depth=args.max_depth,
        spike_limit=args.spike_limit,
    )

    seg = load_segments(args.segments)
    seg_ids = sorted(seg.segment_id.unique())
    seg_smooth = np.full((nt, len(seg_ids)), np.nan, dtype=float)
    seg_raw = np.full((nt, len(seg_ids)), np.nan, dtype=float)
    for j, sid in enumerate(seg_ids):
        g = seg[seg.segment_id == sid]
        yi = g.lat_index.to_numpy(int)
        xi = g.lon_index.to_numpy(int)
        for t in range(nt):
            vals_raw = raw_z[t, yi, xi]
            vals_smooth = smooth_z[t, yi, xi]
            seg_raw[t, j] = np.nanmean(vals_raw) if np.isfinite(vals_raw).any() else np.nan
            seg_smooth[t, j] = np.nanmean(vals_smooth) if np.isfinite(vals_smooth).any() else np.nan
        # Extra time smoothing of the segment curve makes the plotted/extracted
        # thermocline line visually and physically coherent.
        seg_smooth[:, j] = nan_gaussian_1d(seg_smooth[:, j], sigma=args.segment_time_sigma)

    rows = []
    for j, sid in enumerate(seg_ids):
        g = seg[seg.segment_id == sid]
        yi = g.lat_index.to_numpy(int)
        xi = g.lon_index.to_numpy(int)
        seg_lat = float(g.latitude.mean())
        seg_lon = float(g.longitude.mean())
        vals = {}
        for name, A in [("so", S), ("thetao", T), ("uo", U), ("vo", V)]:
            vals[name] = sample_segment_variable(A, dep, seg_smooth[:, j], yi, xi)
        for t in range(nt):
            rows.append((time[t], int(sid), seg_lat, seg_lon, float(seg_smooth[t, j]),
                         vals["so"][t], vals["thetao"][t], vals["uo"][t], vals["vo"][t]))
    df = pd.DataFrame(rows, columns=["time", "segment_id", "latitude", "longitude", "depth"] + VARS)
    # Fill rare all-NaN segment days by linear interpolation in time within that segment.
    for name in VARS:
        df[name] = df.groupby("segment_id")[name].transform(
            lambda x: x.interpolate(limit_direction="both").ffill().bfill()
        )
    df.to_csv(os.path.join(args.out_dir, "processed_data_mean.csv"), index=False, date_format="%Y-%m-%d")

    # Save segment-level depth for diagnostics and plots.
    seg_rows = []
    for j, sid in enumerate(seg_ids):
        for t in range(nt):
            seg_rows.append((time[t], int(sid), float(seg_raw[t, j]), float(seg_smooth[t, j])))
    seg_df = pd.DataFrame(seg_rows, columns=["time", "segment_id", "depth_raw", "depth_smoothed"])
    seg_df.to_csv(os.path.join(args.out_dir, "thermocline_depth_segments.csv"), index=False, date_format="%Y-%m-%d")

    # Save the complete gridded field for beautiful contour/surface plots.
    mask = np.isfinite(raw_z)
    ds_out = xr.Dataset(
        data_vars={
            "depth_raw": (("time", "latitude", "longitude"), raw_z),
            "depth_clean": (("time", "latitude", "longitude"), clean_z),
            "depth_smoothed": (("time", "latitude", "longitude"), smooth_z),
            "valid_mask": (("time", "latitude", "longitude"), mask.astype(np.int8)),
        },
        coords={"time": time, "latitude": lat, "longitude": lon},
        attrs={
            "method": "robust temporal median cleanup + normalized 3-D Gaussian smoothing",
            "sigma_time_days": float(args.sigma_time),
            "sigma_space_grid": float(args.sigma_space),
            "median_window_days": int(args.median_window),
            "segment_time_sigma_days": float(args.segment_time_sigma),
        },
    )
    ds_out.to_netcdf(os.path.join(args.out_dir, "thermocline_depth_field.nc"))

    # Diagnostics
    valid = np.isfinite(raw_z)
    diff = smooth_z[valid] - raw_z[valid]
    # Roughness on the common valid mask: mean absolute neighbor differences.
    def rough_spatial(a):
        dx = np.abs(np.diff(a, axis=2)); dx = dx[np.isfinite(dx)]
        dy = np.abs(np.diff(a, axis=1)); dy = dy[np.isfinite(dy)]
        return float(np.mean(np.concatenate([dx, dy]))) if len(dx) + len(dy) else float("nan")
    def rough_temporal(a):
        dt = np.abs(np.diff(a, axis=0)); dt = dt[np.isfinite(dt)]
        return float(np.mean(dt)) if len(dt) else float("nan")
    diag = {
        "year": int(args.year),
        "raw": raw_path,
        "segments": os.path.abspath(args.segments),
        "valid_columns": int(valid.sum()),
        "depth_raw_mean": float(np.nanmean(raw_z)),
        "depth_raw_min": float(np.nanmin(raw_z)),
        "depth_raw_max": float(np.nanmax(raw_z)),
        "depth_smoothed_mean": float(np.nanmean(smooth_z)),
        "depth_smoothed_min": float(np.nanmin(smooth_z)),
        "depth_smoothed_max": float(np.nanmax(smooth_z)),
        "fidelity_rmse_m": float(np.sqrt(np.mean(diff * diff))),
        "fidelity_mae_m": float(np.mean(np.abs(diff))),
        "roughness_raw_spatial": rough_spatial(raw_z),
        "roughness_smoothed_spatial": rough_spatial(smooth_z),
        "roughness_raw_temporal": rough_temporal(raw_z),
        "roughness_smoothed_temporal": rough_temporal(smooth_z),
        "segment_depth_raw_roughness": float(np.nanmean(np.abs(np.diff(seg_raw, axis=0)))),
        "segment_depth_smooth_roughness": float(np.nanmean(np.abs(np.diff(seg_smooth, axis=0)))),
        "rows": int(len(df)),
    }
    with open(os.path.join(args.out_dir, "smoothing_diagnostics.json"), "w", encoding="utf-8") as fh:
        json.dump(diag, fh, ensure_ascii=False, indent=2)
    print(json.dumps(diag, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser(description="B3: smooth thermocline extraction")
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--raw", default=None)
    ap.add_argument("--segments", default=os.path.join("data", "B2", "segments.csv"))
    ap.add_argument("--out-root", default=os.path.join("data", "B3"))
    ap.add_argument("--sigma-time", type=float, default=3.0, help="Gaussian sigma in days")
    ap.add_argument("--sigma-space", type=float, default=1.2, help="Gaussian sigma in grid cells")
    ap.add_argument("--median-window", type=int, default=5, help="temporal nan-median window")
    ap.add_argument("--segment-time-sigma", type=float, default=2.0, help="segment curve sigma in days")
    ap.add_argument("--min-depth", type=float, default=5.0)
    ap.add_argument("--max-depth", type=float, default=120.0)
    ap.add_argument("--spike-limit", type=float, default=18.0, help="maximum allowed deviation from temporal median")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out_root, str(args.year)), exist_ok=True)
    args.out_dir = os.path.join(args.out_root, str(args.year))
    build_year(args)


if __name__ == "__main__":
    main()
