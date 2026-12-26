#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare a target-amplified (x100) run against the baseline run.

The x100 run is trained on uo/vo multiplied by 100; its predictions are divided
by 100 before any metric, i.e. everything below is in the original m/s scale.

Outputs (default: outputs/B3_time/2023_x100/compare):
  metrics_x100_vs_baseline.json / .txt
  test_scatter_compare.png        2x2 scatter: baseline / x100, u and v
  test_metrics_bars.png           bar chart of test metrics
  test_day_fields_<date>.png      one test day: obs vs baseline vs x100 (u, v)
  loss_curves_x100_vs_baseline.png
  full_prediction_original_scale.csv  (x100 model, converted back)
"""
import os as _os
import sys as _sys

try:
    _sys.stdout.reconfigure(encoding="utf-8")
    _sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))

import argparse
import json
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
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "figure.facecolor": "white",
    "axes.facecolor": "#f7f9fb",
    "savefig.facecolor": "white",
})

SCALE = 100.0


def load_run(run_dir, scaler_mgr):
    model, n_layers = build_model(run_dir, scaler_mgr)
    return model, n_layers


def evaluate(model, scale, t, x, y, z, u_true, v_true):
    up, vp, _ = predict(model, x, y, z, t)
    up, vp = up / scale, vp / scale
    ut, vt = u_true.numpy().ravel(), v_true.numpy().ravel()
    return {
        "u": _metrics(ut, up),
        "v": _metrics(vt, vp),
        "vector": _vector_metrics(ut, vt, up, vp),
        "u_pred": up, "v_pred": vp, "u_true": ut, "v_true": vt,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default=os.path.join("outputs", "B3_time", "2023", "reproduction"))
    ap.add_argument("--x100", default=os.path.join("outputs", "B3_time", "2023_x100", "reproduction"))
    ap.add_argument("--train-csv", default=os.path.join("data", "B3_time", "2023", "processed_data_mean_train.csv"))
    ap.add_argument("--test-csv", default=os.path.join("data", "B3_time", "2023", "processed_data_mean_test.csv"))
    ap.add_argument("--outdir", default=os.path.join("outputs", "B3_time", "2023_x100", "compare"))
    ap.add_argument("--field-date", default=None, help="test day for the field figure (default: first test day)")
    args = ap.parse_args()

    outdir = _os.path.abspath(args.outdir)
    os.makedirs(outdir, exist_ok=True)
    base_dir, x100_dir = _os.path.abspath(args.baseline), _os.path.abspath(args.x100)

    train_df = pd.read_csv(args.train_csv)
    _t, _x, _y, _z, _u, _v, scaler_mgr, _tr = load_csv_data_from_df(train_df, device="cpu", fit_scaler=True)
    test_df = pd.read_csv(args.test_csv)
    t_te, x_te, y_te, z_te, u_te, v_te, _, test_orig = load_csv_data_from_df(
        test_df, device="cpu", scaler_mgr=scaler_mgr, fit_scaler=False
    )

    base_model, nl_b = load_run(base_dir, scaler_mgr)
    x_model, nl_x = load_run(x100_dir, scaler_mgr)
    print(f"baseline: layers={nl_b} Ro={base_model.Ro.item():.6f} B0={base_model.B0_scalar.item():.4f} B1={base_model.B1_scalar.item():.4f}")
    print(f"x100    : layers={nl_x} Ro={x_model.Ro.item():.6f} B0={x_model.B0_scalar.item():.4f} B1={x_model.B1_scalar.item():.4f}")

    res_b = evaluate(base_model, 1.0, t_te, x_te, y_te, z_te, u_te, v_te)
    res_x = evaluate(x_model, SCALE, t_te, x_te, y_te, z_te, u_te, v_te)

    # ---- training-set fit as well (in-sample), to see whether x100 overfits
    tr_b = evaluate(base_model, 1.0, _t, _x, _y, _z, _u, _v)
    tr_x = evaluate(x_model, SCALE, _t, _x, _y, _z, _u, _v)

    # ---- per-day test metrics
    def per_day(res, dates):
        rows = []
        for d in dates:
            m = (test_orig["date"] == d).values
            ut, vt = res["u_true"][m], res["v_true"][m]
            up, vp = res["u_pred"][m], res["v_pred"][m]
            md, mv = _metrics(ut, up), _metrics(vt, vp)
            vm = _vector_metrics(ut, vt, up, vp)
            rows.append({"date": d, "u_rmse": md["rmse"], "v_rmse": mv["rmse"],
                         "u_r2": md["r2"], "v_r2": mv["r2"],
                         "u_r": md["corr"], "v_r": mv["corr"],
                         "vector_rmse": vm["vector_rmse"], "mean_cosine": vm["mean_cosine"]})
        return pd.DataFrame(rows)

    test_dates = sorted(test_orig["date"].unique())
    pd_b, pd_x = per_day(res_b, test_dates), per_day(res_x, test_dates)
    pd_b.assign(run="baseline").to_csv(os.path.join(outdir, "per_day_test_baseline.csv"), index=False)
    pd_x.assign(run="x100").to_csv(os.path.join(outdir, "per_day_test_x100.csv"), index=False)

    summary = {
        "test": {
            "baseline": {k: res_b[k] for k in ("u", "v", "vector")},
            "x100": {k: res_x[k] for k in ("u", "v", "vector")},
        },
        "train_in_sample": {
            "baseline": {k: tr_b[k] for k in ("u", "v", "vector")},
            "x100": {k: tr_x[k] for k in ("u", "v", "vector")},
        },
        "test_per_day_median": {
            run: {c: float(df[c].median()) for c in ["u_rmse", "v_rmse", "u_r", "v_r", "vector_rmse", "mean_cosine"]}
            for run, df in (("baseline", pd_b), ("x100", pd_x))
        },
        "params": {
            "baseline": {"Ro": base_model.Ro.item(), "B0": base_model.B0_scalar.item(), "B1": base_model.B1_scalar.item()},
            "x100": {"Ro": x_model.Ro.item(), "B0_scaled": x_model.B0_scalar.item(),
                      "B1_scaled": x_model.B1_scalar.item(),
                      "B0_original_scale": x_model.B0_scalar.item() / SCALE,
                      "B1_original_scale": x_model.B1_scalar.item() / SCALE},
        },
    }

    # ---- scatter comparison
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.6), constrained_layout=True)
    for r, (name, res) in enumerate([("Baseline (original scale)", res_b), ("x100 targets", res_x)]):
        for c, (key, lab) in enumerate([("u", "u"), ("v", "v")]):
            ax = axes[r, c]
            tt = res["u_true"] if key == "u" else res["v_true"]
            pp = res["u_pred"] if key == "u" else res["v_pred"]
            m = res[key]
            ax.scatter(tt, pp, s=9, alpha=0.35, c="#1f77b4" if name.startswith("Base") else "#d62728", linewidths=0)
            mn, mx = min(tt.min(), pp.min()), max(tt.max(), pp.max())
            ax.plot([mn, mx], [mn, mx], "k--", lw=1.0)
            ax.set_xlabel(f"observed {lab} (m/s)")
            ax.set_ylabel(f"predicted {lab} (m/s)")
            ax.set_title(f"{name} — {lab}: RMSE={m['rmse']:.4f}, r={m['corr']:.3f}, R²={m['r2']:.3f}")
            ax.grid(alpha=0.3, ls=":")
    fig.suptitle(f"Test set ({test_orig['date'].min()}..{test_orig['date'].max()}, {len(test_orig)} points): "
                 f"baseline vs x100-targets model, back in m/s",
                 fontsize=13, fontweight="bold")
    f_scatter = os.path.join(outdir, "test_scatter_compare.png")
    fig.savefig(f_scatter, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ---- bar chart
    keys = [("u", "rmse", "u RMSE"), ("v", "rmse", "v RMSE"), ("u", "mae", "u MAE"), ("v", "mae", "v MAE")]
    fig, ax = plt.subplots(figsize=(8.6, 4.6), constrained_layout=True)
    xs = np.arange(len(keys))
    w = 0.36
    vb = [res_b[k][m] for k, m, _ in keys]
    vx = [res_x[k][m] for k, m, _ in keys]
    b1 = ax.bar(xs - w / 2, vb, w, label="baseline", color="#4c72b0")
    b2 = ax.bar(xs + w / 2, vx, w, label="x100 targets", color="#c44e52")
    for bars in (b1, b2):
        for b in bars:
            ax.annotate(f"{b.get_height():.4f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                        ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xs, [lab for _, _, lab in keys])
    ax.set_ylabel("m/s")
    ax.set_title("Test-set error (lower is better)")
    ax.grid(alpha=0.3, axis="y", ls=":")
    ax.legend()
    f_bar = os.path.join(outdir, "test_metrics_bars.png")
    fig.savefig(f_bar, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ---- loss curves (data term converted to original-scale RMSE)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), constrained_layout=True)
    for run, d, scale, color in [("baseline", base_dir, 1.0, "#4c72b0"), ("x100", x100_dir, SCALE, "#c44e52")]:
        p = os.path.join(d, "loss_history.csv")
        if not os.path.exists(p):
            continue
        h = pd.read_csv(p)
        axes[0].plot(h["epoch"], np.sqrt(h["data"]) / scale, color=color, lw=1.2, label=run)
        axes[1].plot(h["epoch"], h["dir"], color=color, lw=1.2, label=run)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("sqrt(data MSE)  (m/s, original scale)")
    axes[0].set_title("Data-term convergence")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("direction loss (1 - cos)")
    axes[1].set_title("Direction-term convergence (scale-invariant)")
    for ax in axes:
        ax.grid(alpha=0.3, ls=":")
        ax.legend()
    f_loss = os.path.join(outdir, "loss_curves_x100_vs_baseline.png")
    fig.savefig(f_loss, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ---- one test day field comparison
    date = args.field_date or test_dates[0]
    m = (test_orig["date"] == date).values
    lon, lat = test_orig.loc[m, "longitude"].values, test_orig.loc[m, "latitude"].values
    X, Y = _field_axes(lon, lat)
    ut, vt = res_b["u_true"][m], res_b["v_true"][m]
    ub, vbb = res_b["u_pred"][m], res_b["v_pred"][m]
    ux, vx = res_x["u_pred"][m], res_x["v_pred"][m]

    fig, axes = plt.subplots(2, 3, figsize=(17, 5.9), constrained_layout=True)
    for r, (name, t_arr, b_arr, x_arr) in enumerate([
        ("u", ut, ub, ux), ("v", vt, vbb, vx),
    ]):
        lo = float(np.percentile(np.concatenate([t_arr, b_arr, x_arr]), 1))
        hi = float(np.percentile(np.concatenate([t_arr, b_arr, x_arr]), 99))
        for c, (arr, title) in enumerate([
            (t_arr, "Observed (truth)"), (b_arr, "Baseline"), (x_arr, "x100 targets"),
        ]):
            ax = axes[r, c]
            cf = ax.contourf(X, Y, _interp(lon, lat, arr, X, Y), levels=np.linspace(lo, hi, 41),
                             cmap="RdBu_r", vmin=lo, vmax=hi, extend="both")
            cb = fig.colorbar(cf, ax=ax, fraction=0.030, pad=0.012)
            cb.set_label("m/s", fontsize=8)
            cb.ax.tick_params(labelsize=7)
            mae = float(np.mean(np.abs(arr - t_arr)))
            ax.set_title(f"{title}   MAE={mae:.4f}" if c else title, fontsize=10)
            _decorate(ax, lon, lat)
            ax.tick_params(labelsize=8)
            if r == 0:
                ax.set_xlabel("")
        axes[r, 0].set_ylabel(f"{'Zonal' if r == 0 else 'Meridional'} velocity ({name})(m/s)\nLatitude (°N)")
    fig.suptitle(f"Test day {date}: observed vs baseline vs x100-targets model (back in m/s)",
                 fontsize=13, fontweight="bold")
    f_field = os.path.join(outdir, f"test_day_fields_{date}.png")
    fig.savefig(f_field, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ---- x100 test predictions on the original scale (the training script's own
    #      saver crashed on a GBK console print, so build the table here)
    d = pd.DataFrame({
        "date": test_orig["date"].values,
        "longitude": test_orig["longitude"].values,
        "latitude": test_orig["latitude"].values,
        "depth": test_orig["depth"].values,
        "u_true": res_x["u_true"],
        "v_true": res_x["v_true"],
        "u_pred": res_x["u_pred"],
        "v_pred": res_x["v_pred"],
        "u_err": res_x["u_pred"] - res_x["u_true"],
        "v_err": res_x["v_pred"] - res_x["v_true"],
        "u_pred_baseline": res_b["u_pred"],
        "v_pred_baseline": res_b["v_pred"],
    })
    d.to_csv(os.path.join(outdir, "full_prediction_original_scale.csv"), index=False)

    with open(os.path.join(outdir, "metrics_x100_vs_baseline.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    tb, tx = summary["test"]["baseline"], summary["test"]["x100"]
    lines = [
        "目标放大 100 倍训练（uo/vo×100），预测再 ÷100 回原尺度",
        f"基线：{base_dir}",
        f"×100：{x100_dir}",
        "",
        f"测试集（{test_orig['date'].min()}..{test_orig['date'].max()}，{len(test_orig)} 点，单位 m/s）：",
        "              u_MAE   u_RMSE   u_r    v_MAE   v_RMSE   v_r    矢量RMSE  平均余弦",
        "  基线      " + f"{tb['u']['mae']:.4f}  {tb['u']['rmse']:.4f}  {tb['u']['corr']:+.3f}  "
                       f"{tb['v']['mae']:.4f}  {tb['v']['rmse']:.4f}  {tb['v']['corr']:+.3f}  "
                       f"{tb['vector']['vector_rmse']:.4f}   {tb['vector']['mean_cosine']:+.3f}",
        "  ×100      " + f"{tx['u']['mae']:.4f}  {tx['u']['rmse']:.4f}  {tx['u']['corr']:+.3f}  "
                       f"{tx['v']['mae']:.4f}  {tx['v']['rmse']:.4f}  {tx['v']['corr']:+.3f}  "
                       f"{tx['vector']['vector_rmse']:.4f}   {tx['vector']['mean_cosine']:+.3f}",
        "",
        f"训练集（样本内，{len(_tr)} 点）：",
        f"  基线   u RMSE={summary['train_in_sample']['baseline']['u']['rmse']:.4f}  "
        f"v RMSE={summary['train_in_sample']['baseline']['v']['rmse']:.4f}  "
        f"r=({summary['train_in_sample']['baseline']['u']['corr']:.3f}, {summary['train_in_sample']['baseline']['v']['corr']:.3f})",
        f"  ×100   u RMSE={summary['train_in_sample']['x100']['u']['rmse']:.4f}  "
        f"v RMSE={summary['train_in_sample']['x100']['v']['rmse']:.4f}  "
        f"r=({summary['train_in_sample']['x100']['u']['corr']:.3f}, {summary['train_in_sample']['x100']['v']['corr']:.3f})",
        "",
        f"逐日中位数（测试集 {len(test_dates)} 天）：",
        f"  基线   u RMSE={summary['test_per_day_median']['baseline']['u_rmse']:.4f}  "
        f"r={summary['test_per_day_median']['baseline']['u_r']:.3f}  "
        f"余弦={summary['test_per_day_median']['baseline']['mean_cosine']:.3f}",
        f"  ×100   u RMSE={summary['test_per_day_median']['x100']['u_rmse']:.4f}  "
        f"r={summary['test_per_day_median']['x100']['u_r']:.3f}  "
        f"余弦={summary['test_per_day_median']['x100']['mean_cosine']:.3f}",
        "",
        "学到的参数：",
        f"  基线   Ro={summary['params']['baseline']['Ro']:.6f}  B0={summary['params']['baseline']['B0']:+.4f}  B1={summary['params']['baseline']['B1']:+.4f}",
        f"  ×100   Ro={summary['params']['x100']['Ro']:.6f}  B0={summary['params']['x100']['B0_original_scale']:+.4f}  "
        f"B1={summary['params']['x100']['B1_original_scale']:+.4f}（原始尺度）",
        "",
        f"输出目录：{outdir}",
    ]
    txt = "\n".join(lines)
    with open(os.path.join(outdir, "metrics_x100_vs_baseline.txt"), "w", encoding="utf-8") as fh:
        fh.write(txt + "\n")
    print(txt)
    print("figures:", f_scatter, f_bar, f_loss, f_field, sep="\n  ")


if __name__ == "__main__":
    main()
