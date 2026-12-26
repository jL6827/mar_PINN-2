#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cross-year B3 comparison plots."""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import argparse, os, json
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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


def _save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=260, bbox_inches="tight")
    plt.close(fig)
    print("[saved]", path)


def main():
    ap = argparse.ArgumentParser(description="Cross-year B3 smooth-thermocline plots")
    ap.add_argument("--data-root", default=os.path.join("data", "B3"))
    ap.add_argument("--years", nargs="+", type=int, default=[2022, 2023, 2024, 2025])
    ap.add_argument("--outdir", default=os.path.join("data", "B3", "fig"))
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    vals = []
    for year, ax in zip(args.years, axes.ravel()):
        ds = xr.open_dataset(os.path.join(args.data_root, str(year), "thermocline_depth_field.nc"))
        arr = np.nanmean(ds.depth_smoothed.values, axis=0)
        cf = ax.contourf(ds.longitude.values, ds.latitude.values, np.ma.masked_invalid(arr), levels=32, cmap="turbo")
        fig.colorbar(cf, ax=ax, shrink=0.85, pad=0.02, label="depth (m)")
        ax.set_title(f"{year} season-mean smooth thermocline")
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        ax.set_aspect("equal", adjustable="box")
        vals.append(np.nanmean(ds.depth_smoothed.values, axis=(1, 2)))
        ds.close()
    fig.suptitle("B3 annual comparison: season-mean thermocline depth", fontsize=15, fontweight="bold")
    _save(fig, os.path.join(args.outdir, "thermocline_multiyear_fields.png"))

    # Daily regional-mean depth curves.
    fig, ax = plt.subplots(figsize=(13, 5.5), constrained_layout=True)
    for year, curve in zip(args.years, vals):
        ax.plot(np.arange(len(curve)), curve, lw=2.0, label=str(year))
    ax.set_title("B3 regional-mean thermocline depth")
    ax.set_xlabel("Day index (March 1 = 0)")
    ax.set_ylabel("Depth (m)")
    ax.grid(alpha=0.25, ls=":")
    ax.legend(ncol=4, frameon=False)
    _save(fig, os.path.join(args.outdir, "thermocline_multiyear_time_series.png"))

    # Smoothness diagnostics bars.
    rows = []
    for year in args.years:
        with open(os.path.join(args.data_root, str(year), "smoothing_diagnostics.json"), "r", encoding="utf-8") as fh:
            d = json.load(fh)
        rows.append(d)
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    pairs = [
        ("roughness_raw_spatial", "roughness_smoothed_spatial", "Spatial roughness"),
        ("roughness_raw_temporal", "roughness_smoothed_temporal", "Temporal roughness"),
        ("segment_depth_raw_roughness", "segment_depth_smooth_roughness", "Segment roughness"),
    ]
    for ax, (prefix, smooth_prefix, title) in zip(axes, pairs):
        x = np.arange(len(df))
        ax.bar(x - 0.18, df[prefix], width=0.36, label="raw", color="#9aa5b1")
        ax.bar(x + 0.18, df[smooth_prefix], width=0.36, label="B3 smooth", color="#1b9e77")
        ax.set_xticks(x, df["year"])
        ax.set_title(title)
        ax.set_ylabel("mean absolute difference (m)")
        ax.grid(axis="y", alpha=0.25, ls=":")
        ax.legend(frameon=False)
    fig.suptitle("B3 smoothness improvement by year", fontsize=15, fontweight="bold")
    _save(fig, os.path.join(args.outdir, "thermocline_smoothness_summary.png"))


if __name__ == "__main__":
    main()
