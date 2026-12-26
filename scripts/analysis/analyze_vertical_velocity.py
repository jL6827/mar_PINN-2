#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compute and plot vertical velocity gradient dw/dz prediction vs truth.

The current model reconstructs u and v but does not explicitly output w.
Using incompressibility:
    du/dx + dv/dy + dw/dz = 0
so:
    dw/dz = -(du/dx + dv/dy)

Both truth and prediction are evaluated with the same local finite-difference
operator on the 2-D segment field for each date.
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import argparse, os
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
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
EARTH_X = 111320.0
EARTH_Y = 110540.0


def r2(y, yp):
    return float(1.0 - np.sum((yp - y) ** 2) / np.sum((y - y.mean()) ** 2))


def local_divergence(lon, lat, u, v, k=8):
    """Local plane-fit finite difference for div=du/dx+dv/dy."""
    pts = np.column_stack([lon * np.cos(np.deg2rad(np.mean(lat))), lat])
    n = len(pts)
    if n < 4:
        return np.full(n, np.nan)
    tree = cKDTree(pts)
    kk = min(max(4, int(k)), n)
    dist, idx = tree.query(pts, k=kk)
    if idx.ndim == 1:
        idx = idx[:, None]
    out = np.full(n, np.nan)
    for i in range(n):
        j = idx[i]
        dx = (lon[j] - lon[i]) * EARTH_X * np.cos(np.deg2rad(lat[i]))
        dy = (lat[j] - lat[i]) * EARTH_Y
        A = np.column_stack([dx, dy])
        # center each local plane; this removes the constant term.
        bu = u[j] - u[i]
        bv = v[j] - v[i]
        gu, *_ = np.linalg.lstsq(A, bu, rcond=None)
        gv, *_ = np.linalg.lstsq(A, bv, rcond=None)
        out[i] = gu[0] + gv[1]
    return out


def compute_wz(df, k=8):
    dcol = "date_str" if "date_str" in df.columns else ("date" if "date" in df.columns else "time")
    work = df.copy()
    work["_date"] = pd.to_datetime(work[dcol], errors="coerce").dt.strftime("%Y-%m-%d")
    wz_true = np.full(len(work), np.nan)
    wz_pred = np.full(len(work), np.nan)
    for _, idx in work.groupby("_date").groups.items():
        sub = work.iloc[list(idx)]
        # The field is already one representative depth per segment/day.
        div_t = local_divergence(sub.longitude.to_numpy(float), sub.latitude.to_numpy(float),
                                 sub.u_true.to_numpy(float), sub.v_true.to_numpy(float), k=k)
        div_p = local_divergence(sub.longitude.to_numpy(float), sub.latitude.to_numpy(float),
                                 sub.u_pred.to_numpy(float), sub.v_pred.to_numpy(float), k=k)
        wz_true[list(idx)] = -div_t
        wz_pred[list(idx)] = -div_p
    work["wz_true"] = wz_true
    work["wz_pred"] = wz_pred
    return work


def plot_wz(df, outdir):
    x = df.wz_true.to_numpy(float)
    y = df.wz_pred.to_numpy(float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 5:
        raise SystemExit("too few finite dw/dz samples")
    err = y - x
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    rr2 = r2(x, y)
    os.makedirs(outdir, exist_ok=True)

    # Match scripts/plots/plot_uv_compare.py style.
    fig, ax = plt.subplots(1, 1, figsize=(6, 4.5), dpi=300)
    ax.scatter(x, y, s=20, alpha=0.4)
    mn = min(np.min(x), np.min(y))
    mx = max(np.max(x), np.max(y))
    ax.plot([mn, mx], [mn, mx], "r--", lw=1.5, label="1:1 line")
    ax.set_xlabel("True Value")
    ax.set_ylabel("Predicted Value")
    ax.set_title(r"Vertical Velocity Gradient ($\partial w/\partial z$)" + f"\nMAE={mae:.4g}, RMSE={rmse:.4g}, R²={rr2:.4g}")
    ax.grid(alpha=0.3, ls=":")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    scatter_path = os.path.join(outdir, "wz_scatter_compare.png")
    fig.savefig(scatter_path, bbox_inches="tight")
    plt.close(fig)

    # Same histogram style as uv_error_hist.png.
    fig2, ax2 = plt.subplots(1, 1, figsize=(5, 4), dpi=300)
    ax2.hist(err, bins=60, alpha=0.85, color="#1f77b4")
    ax2.set_title(r"$\partial w/\partial z$ Prediction Error Histogram (pred - true)")
    ax2.set_xlabel("Error")
    ax2.set_ylabel("Count")
    ax2.grid(alpha=0.3, ls=":")
    fig2.tight_layout()
    hist_path = os.path.join(outdir, "wz_error_hist.png")
    fig2.savefig(hist_path, bbox_inches="tight")
    plt.close(fig2)

    metrics = {
        "samples": int(len(x)),
        "R2": rr2,
        "MAE": mae,
        "RMSE": rmse,
        "slope": float(np.polyfit(x, y, 1)[0]),
        "intercept": float(np.polyfit(x, y, 1)[1]),
        "std_ratio": float(np.std(y) / (np.std(x) + 1e-30)),
        "true_std": float(np.std(x)),
        "pred_std": float(np.std(y)),
    }
    with open(os.path.join(outdir, "wz_metrics.txt"), "w", encoding="utf-8") as fh:
        for k, v in metrics.items():
            fh.write(f"{k}: {v}\n")
    print("[saved]", scatter_path)
    print("[saved]", hist_path)
    print("[saved]", os.path.join(outdir, "wz_metrics.txt"))
    return metrics


def main():
    ap = argparse.ArgumentParser(description="Compute dw/dz comparison from predicted velocity fields")
    ap.add_argument("--prediction-csv", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--k-neighbors", type=int, default=8)
    args = ap.parse_args()
    df = pd.read_csv(args.prediction_csv)
    wz = compute_wz(df, k=args.k_neighbors)
    os.makedirs(args.output_dir, exist_ok=True)
    csv_path = os.path.join(args.output_dir, "wz_comparison.csv")
    wz.to_csv(csv_path, index=False)
    figdir = os.path.join(args.output_dir, "fig")
    plot_wz(wz, figdir)
    print("[saved]", csv_path)


if __name__ == "__main__":
    main()
