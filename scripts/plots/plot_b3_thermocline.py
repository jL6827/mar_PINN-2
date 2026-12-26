#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Beautiful multi-style plots for the B3 smooth thermocline field."""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import argparse, os
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "figure.facecolor": "white",
    "axes.facecolor": "#f7f9fb",
    "savefig.facecolor": "white",
})


def _masked(a):
    return np.ma.masked_invalid(a)


def _save(fig, path, dpi=260):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print("[saved]", path)


def _plot_compare(ds, outdir):
    time = pd.to_datetime(ds.time.values)
    nt = len(time)
    idx = sorted(set([0, max(0, nt // 3), max(0, 2 * nt // 3), nt - 1]))
    lat = ds.latitude.values
    lon = ds.longitude.values
    raw = ds.depth_raw.values
    smooth = ds.depth_smoothed.values
    diff = smooth - raw
    fig, axes = plt.subplots(len(idx), 3, figsize=(15, 3.5 * len(idx)), constrained_layout=True)
    if len(idx) == 1:
        axes = np.asarray([axes])
    vmin = np.nanpercentile(smooth, 2)
    vmax = np.nanpercentile(smooth, 98)
    dmax = np.nanpercentile(np.abs(diff[np.isfinite(diff)]), 98) if np.isfinite(diff).any() else 1.0
    for row, t in enumerate(idx):
        for col, (arr, title, cmap, lim) in enumerate([
            (raw[t], "Raw max-gradient depth", "magma", (vmin, vmax)),
            (smooth[t], "B3 smoothed depth", "viridis", (vmin, vmax)),
            (diff[t], "Smoothing change (smoothed - raw)", "coolwarm", (-dmax, dmax)),
        ]):
            ax = axes[row, col]
            cf = ax.contourf(lon, lat, _masked(arr), levels=36, cmap=cmap, vmin=lim[0], vmax=lim[1])
            cb = fig.colorbar(cf, ax=ax, shrink=0.86, pad=0.02)
            cb.set_label("depth (m)")
            ax.set_title(f"{title}\n{time[t].date()}")
            ax.set_xlabel("Longitude (°E)")
            ax.set_ylabel("Latitude (°N)")
            ax.set_aspect("equal", adjustable="box")
    _save(fig, os.path.join(outdir, "thermocline_compare_raw_smooth.png"))


def _plot_monthly_panels(ds, outdir):
    time = pd.to_datetime(ds.time.values)
    smooth = ds.depth_smoothed.values
    lat = ds.latitude.values
    lon = ds.longitude.values
    months = sorted(set(time.month))
    ncols = min(4, len(months))
    nrows = int(np.ceil(len(months) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), constrained_layout=True)
    axes = np.asarray(axes).reshape(nrows, ncols)
    vmin = np.nanpercentile(smooth, 2)
    vmax = np.nanpercentile(smooth, 98)
    for ax, month in zip(axes.ravel(), months):
        arr = np.nanmean(smooth[time.month == month], axis=0)
        cf = ax.contourf(lon, lat, _masked(arr), levels=32, cmap="turbo", vmin=vmin, vmax=vmax)
        fig.colorbar(cf, ax=ax, shrink=0.82, pad=0.02, label="depth (m)")
        ax.set_title(f"Monthly mean — {month:02d}")
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        ax.set_aspect("equal", adjustable="box")
    for ax in axes.ravel()[len(months):]:
        ax.axis("off")
    _save(fig, os.path.join(outdir, "thermocline_monthly_smooth_panels.png"))


def _plot_3d(ds, outdir):
    time = pd.to_datetime(ds.time.values)
    smooth = ds.depth_smoothed.values
    arr = np.nanmean(smooth, axis=0)
    lon, lat = np.meshgrid(ds.longitude.values, ds.latitude.values)
    Z = np.ma.masked_invalid(arr)
    fig = plt.figure(figsize=(11, 8), constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(lon, lat, Z, cmap="turbo", linewidth=0, antialiased=True, alpha=0.96)
    fig.colorbar(surf, ax=ax, shrink=0.62, pad=0.08, label="mean smoothed depth (m)")
    ax.set_title("B3 thermocline depth surface (season mean)")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_zlabel("Depth (m)")
    ax.view_init(elev=28, azim=-132)
    _save(fig, os.path.join(outdir, "thermocline_surface_3d.png"))


def _plot_segment_series(ds, seg_df, outdir):
    time = pd.to_datetime(seg_df.time.unique())
    piv_raw = seg_df.pivot(index="time", columns="segment_id", values="depth_raw")
    piv_sm = seg_df.pivot(index="time", columns="segment_id", values="depth_smoothed")
    ids = list(piv_sm.columns)
    # Show four representative segments: west, central-west, central-east, east.
    sel = [ids[0], ids[len(ids)//3], ids[2*len(ids)//3], ids[-1]]
    fig, axes = plt.subplots(2, 2, figsize=(15, 8), constrained_layout=True)
    for ax, sid in zip(axes.ravel(), sel):
        ax.plot(time, piv_raw[sid].values, color="#999999", lw=1.1, alpha=0.85, label="raw")
        ax.plot(time, piv_sm[sid].values, color="#0b6e99", lw=2.4, label="B3 smoothed")
        ax.set_title(f"segment {sid}: thermocline depth")
        ax.set_ylabel("Depth (m)")
        ax.grid(alpha=0.25, ls=":")
        ax.legend(frameon=False, loc="best")
    for ax in axes[1]:
        ax.set_xlabel("Date")
    _save(fig, os.path.join(outdir, "thermocline_segment_time_series.png"))


def _plot_hovmoller(ds, outdir):
    time = pd.to_datetime(ds.time.values)
    arr = np.nanmean(ds.depth_smoothed.values, axis=1)  # average latitude
    fig, ax = plt.subplots(figsize=(13, 5.5), constrained_layout=True)
    cf = ax.contourf(time, ds.longitude.values, _masked(arr.T), levels=40, cmap="turbo")
    fig.colorbar(cf, ax=ax, label="smoothed depth (m)")
    ax.set_title("B3 thermocline depth Hovmöller (latitude mean)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Longitude (°E)")
    ax.grid(alpha=0.20, ls=":")
    _save(fig, os.path.join(outdir, "thermocline_hovmoller.png"))


def _plot_styles(ds, outdir):
    """Several visual alternatives for the same smooth field."""
    time = pd.to_datetime(ds.time.values)
    t = len(time) // 2
    arr = ds.depth_smoothed.values[t]
    lon, lat = np.meshgrid(ds.longitude.values, ds.latitude.values)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.7), constrained_layout=True)
    vmin, vmax = np.nanpercentile(arr, 2), np.nanpercentile(arr, 98)
    cf = axes[0].pcolormesh(ds.longitude.values, ds.latitude.values, _masked(arr), cmap="turbo", shading="auto", vmin=vmin, vmax=vmax)
    fig.colorbar(cf, ax=axes[0], label="depth (m)")
    axes[0].set_title("风格 A: pcolormesh")
    cf2 = axes[1].contourf(ds.longitude.values, ds.latitude.values, _masked(arr), levels=28, cmap="Spectral_r", vmin=vmin, vmax=vmax)
    fig.colorbar(cf2, ax=axes[1], label="depth (m)")
    axes[1].set_title("风格 B: filled contour")
    ct = axes[2].contour(ds.longitude.values, ds.latitude.values, _masked(arr), levels=14, cmap="viridis")
    axes[2].clabel(ct, inline=True, fontsize=7)
    axes[2].set_title("风格 C: contour lines")
    for ax in axes:
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        ax.set_aspect("equal", adjustable="box")
    _save(fig, os.path.join(outdir, "thermocline_visual_styles.png"))


def main():
    ap = argparse.ArgumentParser(description="Plot B3 smooth thermocline fields")
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--data-root", default=os.path.join("data", "B3"))
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()
    base = os.path.join(args.data_root, str(args.year))
    outdir = args.outdir or os.path.join(base, "fig")
    os.makedirs(outdir, exist_ok=True)
    ds = xr.open_dataset(os.path.join(base, "thermocline_depth_field.nc"))
    seg = pd.read_csv(os.path.join(base, "thermocline_depth_segments.csv"))
    _plot_compare(ds, outdir)
    _plot_monthly_panels(ds, outdir)
    _plot_3d(ds, outdir)
    _plot_segment_series(ds, seg, outdir)
    _plot_hovmoller(ds, outdir)
    _plot_styles(ds, outdir)
    ds.close()


if __name__ == "__main__":
    main()
