#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Monthly plots for the 2022-2024 -> 2025 cross-year prediction."""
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
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "figure.facecolor": "white",
    "axes.facecolor": "#f7f9fb",
    "savefig.facecolor": "white",
})


def r2(y, yp):
    return 1.0 - np.sum((yp - y) ** 2) / np.sum((y - y.mean()) ** 2)


def interp(df, val, X, Y):
    z = griddata((df.longitude, df.latitude), df[val], (X, Y), method="linear")
    if np.isnan(z).any():
        zn = griddata((df.longitude, df.latitude), df[val], (X, Y), method="nearest")
        z = np.where(np.isfinite(z), z, zn)
    return z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join("outputs", "B3_crossyear", "2025", "exp_15"))
    ap.add_argument("--monthly-csv", default=os.path.join("outputs", "B3_crossyear", "monthly_metrics.csv"))
    ap.add_argument("--outdir", default=os.path.join("outputs", "B3_crossyear", "fig"))
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    d = pd.read_csv(os.path.join(args.run, "full_prediction.csv"))
    dcol = "date_str" if "date_str" in d.columns else ("date" if "date" in d.columns else "time")
    d["date"] = pd.to_datetime(d[dcol])
    d["month"] = d.date.dt.month
    months = sorted(d.month.unique())

    # Monthly scatter panels.
    fig, axes = plt.subplots(2, len(months), figsize=(3.1*len(months), 9), constrained_layout=True)
    for col, month in enumerate(months):
        x = d[d.month == month]
        for row, v in enumerate(["u", "v"]):
            ax = axes[row, col]
            true = x[f"{v}_true"].to_numpy(float); pred = x[f"{v}_pred"].to_numpy(float)
            ax.scatter(true, pred, s=5, alpha=0.20, c="#1f77b4", linewidths=0)
            lo = min(true.min(), pred.min()); hi = max(true.max(), pred.max())
            ax.plot([lo, hi], [lo, hi], "r--", lw=1)
            ax.set_title(f"{month:02d}月 {v}\nR2={r2(true,pred):.3f}")
            ax.grid(alpha=0.2, ls=":"); ax.set_aspect("equal", adjustable="box")
            if row == 1: ax.set_xlabel("true (m/s)")
            if col == 0: ax.set_ylabel("pred (m/s)")
    fig.suptitle("2022–2024 训练，2025 年逐月预测散点图", fontsize=15, fontweight="bold")
    p1 = os.path.join(args.outdir, "crossyear_monthly_scatter.png")
    fig.savefig(p1, dpi=260, bbox_inches="tight"); plt.close(fig); print("[saved]", p1)

    # Monthly metrics and anomaly relation.
    m = pd.read_csv(args.monthly_csv)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    axes[0].plot(m.month, m.R2_u, "o-", lw=2, label="R2_u")
    axes[0].plot(m.month, m.R2_v, "s-", lw=2, label="R2_v")
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_xticks(m.month)
    axes[0].set_xlabel("2025 month"); axes[0].set_ylabel("R2")
    axes[0].set_title("Monthly prediction skill")
    axes[0].grid(alpha=0.25, ls=":"); axes[0].legend(frameon=False)
    axes[1].plot(m.month, m.RMSE_u, "o-", lw=2, label="RMSE_u")
    axes[1].plot(m.month, m.RMSE_v, "s-", lw=2, label="RMSE_v")
    axes[1].set_xticks(m.month)
    axes[1].set_xlabel("2025 month"); axes[1].set_ylabel("RMSE (m/s)")
    axes[1].set_title("Monthly RMSE")
    axes[1].grid(alpha=0.25, ls=":"); axes[1].legend(frameon=False)
    p2 = os.path.join(args.outdir, "crossyear_monthly_metrics.png")
    fig.savefig(p2, dpi=260, bbox_inches="tight"); plt.close(fig); print("[saved]", p2)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for ax, v in zip(axes, ["u", "v"]):
        ax.scatter(np.abs(m[f"anomaly_z_{v}"]), m[f"R2_{v}"], s=80, c=m.month, cmap="viridis")
        for _, row in m.iterrows():
            ax.annotate(str(int(row.month)), (abs(row[f"anomaly_z_{v}"]), row[f"R2_{v}"]), xytext=(4,4), textcoords="offset points")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xlabel("|2025 monthly anomaly z-score|")
        ax.set_ylabel(f"R2_{v}")
        ax.set_title(f"{v}: anomaly vs prediction skill")
        ax.grid(alpha=0.25, ls=":")
    p3 = os.path.join(args.outdir, "crossyear_monthly_anomaly_skill.png")
    fig.savefig(p3, dpi=260, bbox_inches="tight"); plt.close(fig); print("[saved]", p3)

    # Monthly mean field maps: true vs predicted speed.
    xgrid = np.linspace(d.longitude.min(), d.longitude.max(), 220)
    ygrid = np.linspace(d.latitude.min(), d.latitude.max(), 180)
    X, Y = np.meshgrid(xgrid, ygrid)
    fig, axes = plt.subplots(len(months), 2, figsize=(10, 3.3*len(months)), constrained_layout=True)
    for row, month in enumerate(months):
        x = d[d.month == month]
        g = x.groupby(["longitude", "latitude"], as_index=False)[["u_true", "v_true", "u_pred", "v_pred"]].mean()
        ts = np.hypot(g.u_true, g.v_true); ps = np.hypot(g.u_pred, g.v_pred)
        zt = interp(g.assign(speed=ts), "speed", X, Y); zp = interp(g.assign(speed=ps), "speed", X, Y)
        vmin = min(np.nanmin(zt), np.nanmin(zp)); vmax = max(np.nanmax(zt), np.nanmax(zp))
        for col, (arr, title) in enumerate([(zt, "true"), (zp, "pred")]):
            ax = axes[row, col]
            cf = ax.contourf(X, Y, arr, levels=25, cmap="turbo", vmin=vmin, vmax=vmax)
            fig.colorbar(cf, ax=ax, shrink=0.8, pad=0.02, label="speed")
            ax.set_title(f"{month:02d}月 {title} speed")
            ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
            ax.set_aspect("equal", adjustable="box")
    fig.suptitle("2025 monthly mean speed: true vs prediction", fontsize=15, fontweight="bold")
    p4 = os.path.join(args.outdir, "crossyear_monthly_speed_fields.png")
    fig.savefig(p4, dpi=260, bbox_inches="tight"); plt.close(fig); print("[saved]", p4)


if __name__ == "__main__":
    main()
