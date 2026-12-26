#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cross-year B3 velocity-field comparison."""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import griddata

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


def interp(lon, lat, val, X, Y):
    Z = griddata((lon, lat), val, (X, Y), method="linear")
    Zn = griddata((lon, lat), val, (X, Y), method="nearest")
    return np.where(np.isfinite(Z), Z, Zn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", default=os.path.join("outputs", "B3"))
    ap.add_argument("--years", nargs="+", type=int, default=[2022, 2023, 2024, 2025])
    ap.add_argument("--outdir", default=os.path.join("outputs", "B3", "fig"))
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    data = []
    for year in args.years:
        p = os.path.join(args.run_root, str(year), "exp_15", "full_field_prediction.csv")
        d = pd.read_csv(p)
        g = d.groupby(["longitude", "latitude"], as_index=False)[["u_pred", "v_pred", "u_true", "v_true"]].mean()
        g["year"] = year
        data.append(g)
    all_pts = pd.concat(data, ignore_index=True)
    x = np.linspace(all_pts.longitude.min(), all_pts.longitude.max(), 280)
    y = np.linspace(all_pts.latitude.min(), all_pts.latitude.max(), 220)
    X, Y = np.meshgrid(x, y)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    for year, ax in zip(args.years, axes.ravel()):
        g = all_pts[all_pts.year == year]
        up = interp(g.longitude.values, g.latitude.values, g.u_pred.values, X, Y)
        vp = interp(g.longitude.values, g.latitude.values, g.v_pred.values, X, Y)
        sp = np.hypot(up, vp)
        cf = ax.contourf(X, Y, sp, levels=30, cmap="turbo")
        fig.colorbar(cf, ax=ax, shrink=0.84, pad=0.02, label="speed (m/s)")
        step = max(1, X.shape[0] // 25)
        ax.quiver(X[::step, ::step], Y[::step, ::step], up[::step, ::step], vp[::step, ::step],
                  color="white", pivot="middle", angles="xy", scale_units="xy", width=0.003,
                  edgecolor="#222222", linewidth=0.2)
        ax.set_title(f"{year} period-mean velocity")
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        ax.set_aspect("equal", adjustable="box")
    fig.suptitle("B3 multi-year period-mean velocity fields", fontsize=15, fontweight="bold")
    p1 = os.path.join(args.outdir, "field_multiyear_period_mean.png")
    fig.savefig(p1, dpi=260, bbox_inches="tight"); plt.close(fig); print("[saved]", p1)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    for year, ax in zip(args.years, axes.ravel()):
        g = all_pts[all_pts.year == year]
        up = interp(g.longitude.values, g.latitude.values, g.u_pred.values, X, Y)
        vp = interp(g.longitude.values, g.latitude.values, g.v_pred.values, X, Y)
        ut = interp(g.longitude.values, g.latitude.values, g.u_true.values, X, Y)
        vt = interp(g.longitude.values, g.latitude.values, g.v_true.values, X, Y)
        err = np.hypot(up - ut, vp - vt)
        cf = ax.contourf(X, Y, err, levels=30, cmap="magma")
        fig.colorbar(cf, ax=ax, shrink=0.84, pad=0.02, label="vector error (m/s)")
        ax.set_title(f"{year} period-mean error")
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        ax.set_aspect("equal", adjustable="box")
    fig.suptitle("B3 multi-year period-mean velocity error", fontsize=15, fontweight="bold")
    p2 = os.path.join(args.outdir, "field_multiyear_period_mean_error.png")
    fig.savefig(p2, dpi=260, bbox_inches="tight"); plt.close(fig); print("[saved]", p2)


if __name__ == "__main__":
    main()
