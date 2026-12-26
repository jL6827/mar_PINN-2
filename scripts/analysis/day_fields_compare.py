#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One test day: observed field vs predictions (x1 baseline, x100, x100 early-stop).

Figures
  day_fields_<date>.png          u and v: observed | x1 | x100 | x100-e3000
  day_speed_vectors_<date>.png   speed + vectors for the x100 model, and vector error
  day_scatter_<date>.png         predicted vs observed scatter for all three models
  day_values_<date>.csv          per-station values for that day
"""
import os as _os
import sys as _sys

try:
    _sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))

import argparse
import os

import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core.data_loader import load_csv_data_from_df
from scripts.analysis.compare_single_day import (
    build_model, predict, _metrics, _vector_metrics,
    _interp, _field_axes, _decorate,
)

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 10,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "figure.facecolor": "white",
    "axes.facecolor": "#f7f9fb",
    "savefig.facecolor": "white",
})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", default=os.path.join("data", "B3_time", "2023_sep10", "processed_data_mean_train.csv"))
    ap.add_argument("--test-csv", default=os.path.join("data", "B3_time", "2023_sep10", "processed_data_mean_test.csv"))
    ap.add_argument("--x1", default=os.path.join("outputs", "B3_time", "2023_sep10", "reproduction_fresh"))
    ap.add_argument("--x100", default=os.path.join("outputs", "B3_time", "2023_sep10_x100", "reproduction"))
    ap.add_argument("--x100-early", default=os.path.join("outputs", "B3_time", "2023_sep10_x100", "reproduction_e3000"))
    ap.add_argument("--date", default=None, help="default: the day with the median x100 u-RMSE in that split")
    ap.add_argument("--split", choices=["train", "test"], default="test")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    outdir = _os.path.abspath(args.outdir) if args.outdir else _os.path.abspath(os.path.join(
        "outputs", "B3_time", "2023_sep10_x100",
        "day_fields" if args.split == "test" else "day_fields_train"))
    os.makedirs(outdir, exist_ok=True)

    train_df = pd.read_csv(args.train_csv)
    _t, _x, _y, _z, _u, _v, sm, _tr = load_csv_data_from_df(train_df, device="cpu", fit_scaler=True)
    if args.split == "train":
        t, x, y, z, u_true, v_true, orig = _t, _x, _y, _z, _u, _v, _tr
    else:
        test_df = pd.read_csv(args.test_csv)
        t, x, y, z, u_true, v_true, _, orig = load_csv_data_from_df(
            test_df, device="cpu", scaler_mgr=sm, fit_scaler=False)

    runs = [("x1 baseline", args.x1, 1.0), ("x100", args.x100, 100.0), ("x100 early-stop", args.x100_early, 100.0)]
    preds = {}
    for name, d, scale in runs:
        if not os.path.exists(os.path.join(d, "model_final.pt")):
            print(f"[skip] {name}: {d}")
            continue
        m, _ = build_model(d, sm)
        up, vp, _ = predict(m, x, y, z, t)
        preds[name] = (up / scale, vp / scale, m)

    dates = list(dict.fromkeys(orig["date"].values))
    if args.date:
        date = args.date
    else:
        scores = []
        for d in dates:
            m = (orig["date"] == d).values
            scores.append((float(np.sqrt(np.mean((preds["x100"][0][m] - u_true.numpy().ravel()[m]) ** 2))), d))
        scores.sort()
        date = scores[len(scores) // 2][1]
    mday = (orig["date"] == date).values
    print(f"day = {date}   points = {int(mday.sum())}")

    lon = orig.loc[mday, "longitude"].values
    lat = orig.loc[mday, "latitude"].values
    depth = orig.loc[mday, "depth"].values
    ut = u_true.numpy().ravel()[mday]
    vt = v_true.numpy().ravel()[mday]

    X, Y = _field_axes(lon, lat)
    cols = ["Observed (truth)"] + [k for k in preds]
    fig, axes = plt.subplots(2, len(cols), figsize=(4.3 * len(cols), 5.4), constrained_layout=True)
    for r, (arr_t, comp) in enumerate([(ut, "u"), (vt, "v")]):
        arrs = [arr_t] + [preds[k][0 if comp == "u" else 1][mday] for k in preds]
        lo = float(np.percentile(np.concatenate(arrs), 1))
        hi = float(np.percentile(np.concatenate(arrs), 99))
        for c, (arr, title) in enumerate(zip(arrs, cols)):
            ax = axes[r, c]
            cf = ax.contourf(X, Y, _interp(lon, lat, arr, X, Y), levels=np.linspace(lo, hi, 41),
                             cmap="RdBu_r", vmin=lo, vmax=hi, extend="both")
            cb = fig.colorbar(cf, ax=ax, fraction=0.030, pad=0.012)
            cb.set_label("m/s", fontsize=8)
            cb.ax.tick_params(labelsize=7)
            if c == 0:
                tag = ""
            else:
                mm = _metrics(arr_t, arr)
                tag = f"MAE={mm['mae']:.4f}  RMSE={mm['rmse']:.4f}  r={mm['corr']:.2f}"
            ax.set_title(title + (("\n" + tag) if tag else ""), fontsize=9.5)
            _decorate(ax, lon, lat)
            ax.tick_params(labelsize=8)
            if r == 0:
                ax.set_xlabel("")
        axes[r, 0].set_ylabel(f"{'Zonal u' if comp == 'u' else 'Meridional v'} (m/s)\nLatitude (°N)")
    fig.suptitle(f"B3 2023 — {args.split} day {date}: observed vs predicted velocity field "
                 f"(each station's thermocline depth, {int(mday.sum())} stations)",
                 fontsize=13, fontweight="bold")
    f1 = os.path.join(outdir, f"day_fields_{date}.png")
    fig.savefig(f1, dpi=230, bbox_inches="tight")
    plt.close(fig)

    # ---- speed + vectors for the x100 model
    up_x, vp_x, _ = preds["x100"]
    keep = {"x1 baseline": "x1", "x100": "x100", "x100 early-stop": "x100 early-stop"}
    ux, vx = up_x[mday], vp_x[mday]
    sp_t, sp_p = np.hypot(ut, vt), np.hypot(ux, vx)
    err = np.hypot(ux - ut, vx - vt)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.0), constrained_layout=True)
    vmax = float(np.percentile(np.concatenate([sp_t, sp_p]), 98))
    qs = 0.30
    for ax, arr, uu, vv, title in [
        (axes[0], sp_t, ut, vt, "Observed: speed + vectors"),
        (axes[1], sp_p, ux, vx, "x100 model: speed + vectors"),
    ]:
        cf = ax.contourf(X, Y, _interp(lon, lat, arr, X, Y), levels=np.linspace(0, vmax, 33),
                         cmap="turbo", vmin=0, vmax=vmax, extend="max")
        cb = fig.colorbar(cf, ax=ax, fraction=0.030, pad=0.012)
        cb.set_label("speed (m/s)", fontsize=8)
        cb.ax.tick_params(labelsize=7)
        ax.quiver(lon, lat, uu, vv, color="k", pivot="middle", angles="xy",
                  scale_units="xy", scale=qs, width=0.0035, zorder=6)
        ax.set_title(title)
        _decorate(ax, lon, lat)
        ax.tick_params(labelsize=8)
    emax = float(np.percentile(err, 90)) or 1e-6
    cf = axes[2].contourf(X, Y, _interp(lon, lat, err, X, Y), levels=np.linspace(0, emax, 33),
                          cmap="magma", vmin=0, vmax=emax, extend="max")
    cb = fig.colorbar(cf, ax=axes[2], fraction=0.030, pad=0.012)
    cb.set_label("|Δu| (m/s)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    axes[2].quiver(lon, lat, ux - ut, vx - vt, color="#00e5ff", pivot="middle", angles="xy",
                   scale_units="xy", scale=qs, width=0.0035, zorder=6)
    axes[2].set_title("x100 vector error (cyan: pred − truth)")
    _decorate(axes[2], lon, lat)
    axes[2].tick_params(labelsize=8)
    fig.suptitle(f"B3 2023 — {args.split} day {date}: speed and vectors "
                 f"(x100 RMSE(u)={_metrics(ut, ux)['rmse']:.4f}, RMSE(v)={_metrics(vt, vx)['rmse']:.4f} m/s)",
                 fontsize=13, fontweight="bold")
    f2 = os.path.join(outdir, f"day_speed_vectors_{date}.png")
    fig.savefig(f2, dpi=230, bbox_inches="tight")
    plt.close(fig)

    # ---- scatter
    fig, axes = plt.subplots(2, len(preds), figsize=(4.6 * len(preds), 8.4), constrained_layout=True,
                             squeeze=False)
    for c, (k, (up, vp, _m)) in enumerate(preds.items()):
        for r, (tt, pp, lab) in enumerate([(ut, up[mday], "u"), (vt, vp[mday], "v")]):
            ax = axes[r, c]
            mm = _metrics(tt, pp)
            ax.scatter(tt, pp, s=28, alpha=0.6, c="#1f77b4" if c == 0 else "#d62728",
                       edgecolors="k", linewidths=0.3)
            lim = [min(tt.min(), pp.min()), max(tt.max(), pp.max())]
            ax.plot(lim, lim, "k--", lw=1.1)
            ax.set_xlabel(f"observed {lab} (m/s)")
            ax.set_ylabel(f"predicted {lab} (m/s)")
            ax.set_title(f"{k} — {lab}: MAE={mm['mae']:.4f}, RMSE={mm['rmse']:.4f}, r={mm['corr']:.2f}",
                         fontsize=9.5)
            ax.grid(alpha=0.3, ls=":")
    fig.suptitle(f"B3 2023 — {args.split} day {date}: pointwise agreement", fontsize=13, fontweight="bold")
    f3 = os.path.join(outdir, f"day_scatter_{date}.png")
    fig.savefig(f3, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ---- per-station table
    tab = pd.DataFrame({"date": date, "longitude": lon, "latitude": lat, "depth": depth,
                        "u_true": ut, "v_true": vt})
    for k, (up, vp, _m) in preds.items():
        key = keep.get(k, k).replace(" ", "_")
        tab[f"u_pred_{key}"] = up[mday]
        tab[f"v_pred_{key}"] = vp[mday]
    tab["u_err_x100"] = tab["u_pred_x100"] - tab["u_true"]
    tab["v_err_x100"] = tab["v_pred_x100"] - tab["v_true"]
    f4 = os.path.join(outdir, f"day_values_{date}.csv")
    tab.to_csv(f4, index=False)

    print("files:", f1, f2, f3, f4, sep="\n  ")


if __name__ == "__main__":
    main()
