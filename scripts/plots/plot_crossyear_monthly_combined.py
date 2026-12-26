#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One combined figure per month: true field, predicted field, u scatter, v scatter."""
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
    "font.size": 8,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "figure.facecolor": "white",
    "axes.facecolor": "#f7f9fb",
    "savefig.facecolor": "white",
})


def interp(g, val, X, Y):
    z = griddata((g.longitude, g.latitude), g[val], (X, Y), method="linear")
    if np.isnan(z).any():
        zn = griddata((g.longitude, g.latitude), g[val], (X, Y), method="nearest")
        z = np.where(np.isfinite(z), z, zn)
    return z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join("outputs", "B3_crossyear", "2025", "exp_15"))
    ap.add_argument("--monthly-csv", default=os.path.join("outputs", "B3_crossyear", "monthly_metrics.csv"))
    ap.add_argument("--out", default=os.path.join("outputs", "B3_crossyear", "fig", "crossyear_monthly_combined.png"))
    ap.add_argument("--nx", type=int, default=180)
    ap.add_argument("--ny", type=int, default=140)
    args = ap.parse_args()
    d = pd.read_csv(os.path.join(args.run, "full_prediction.csv"))
    dcol = "date_str" if "date_str" in d.columns else ("date" if "date" in d.columns else "time")
    d["date"] = pd.to_datetime(d[dcol]); d["month"] = d.date.dt.month
    m = pd.read_csv(args.monthly_csv).set_index("month")
    months = sorted(d.month.unique())
    x = np.linspace(d.longitude.min(), d.longitude.max(), args.nx)
    y = np.linspace(d.latitude.min(), d.latitude.max(), args.ny)
    X, Y = np.meshgrid(x, y)
    field_data = {}
    all_speed = []
    for month in months:
        g = d[d.month == month].groupby(["longitude", "latitude"], as_index=False)[["u_true", "v_true", "u_pred", "v_pred"]].mean()
        st = interp(g.assign(speed=np.hypot(g.u_true, g.v_true)), "speed", X, Y)
        sp = interp(g.assign(speed=np.hypot(g.u_pred, g.v_pred)), "speed", X, Y)
        field_data[month] = (g, st, sp)
        all_speed.extend([np.nanmin(st), np.nanmax(st), np.nanmin(sp), np.nanmax(sp)])
    vmin, vmax = np.nanpercentile(all_speed, [2, 98])
    fig, axes = plt.subplots(len(months), 4, figsize=(19, 3.1 * len(months)), constrained_layout=True)
    if len(months) == 1:
        axes = np.asarray([axes])
    for r, month in enumerate(months):
        g, st, sp = field_data[month]
        rec = m.loc[month]
        for c, (arr, title, cmap) in enumerate([
            (st, "真实速度场", "turbo"),
            (sp, "预测速度场", "turbo"),
        ]):
            ax = axes[r, c]
            cf = ax.contourf(X, Y, arr, levels=24, cmap=cmap, vmin=vmin, vmax=vmax)
            fig.colorbar(cf, ax=ax, shrink=0.82, pad=0.02, label="speed (m/s)")
            ax.set_title(f"{month:02d}月 {title}")
            ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
            ax.set_aspect("equal", adjustable="box")
        for c, v in [(2, "u"), (3, "v")]:
            ax = axes[r, c]
            ax.scatter(g[f"{v}_true"], g[f"{v}_pred"], s=9, alpha=0.35, c="#1f77b4", linewidths=0)
            lo = min(g[f"{v}_true"].min(), g[f"{v}_pred"].min()); hi = max(g[f"{v}_true"].max(), g[f"{v}_pred"].max())
            ax.plot([lo, hi], [lo, hi], "r--", lw=1)
            ax.set_title(f"{month:02d}月 {v} 散点  R2={rec[f'R2_{v}']:.3f}")
            ax.set_xlabel("true (m/s)"); ax.set_ylabel("pred (m/s)")
            ax.grid(alpha=0.2, ls=":"); ax.set_aspect("equal", adjustable="box")
    fig.suptitle("2025 逐月诊断：真实/预测空间场 + 预测散点", fontsize=16, fontweight="bold")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=220, bbox_inches="tight"); plt.close(fig)
    print("[saved]", args.out)


if __name__ == "__main__":
    main()
