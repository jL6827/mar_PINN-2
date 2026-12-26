#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One TEST day: observed field vs the chronological-streaming models (and the
full-batch baseline), all evaluated at each station's thermocline depth.

Every run is reloaded with the data pipeline it was trained with
(--time-mode dead keeps time_abs = 0, --time-mode day uses time_abs = t_numeric).

Outputs (default <outdir> = outputs/B3_time/2023_sep10/chrono_compare):
  day_fields_<date>.png      u and v: observed | each model
  day_scatter_<date>.png     predicted vs observed, all models
  day_values_<date>.csv      per-station values
  test_overall.csv / .md     whole-test-set metrics for every model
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
import os

import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core.config import ModelConfig
from core.data_loader import load_csv_data_from_df
from core.physics_model import EnhancedPhysicsInformedThermocline
from core.compute_approximate_velocity import compute_velocity
from scripts.analysis.compare_single_day import (
    _metrics, _vector_metrics, _interp, _field_axes, _decorate,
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

TRAIN_CSV = {
    "x1": os.path.join("data", "B3_time", "2023_sep10", "processed_data_mean_train.csv"),
    "x100": os.path.join("data", "B3_time", "2023_sep10_x100", "processed_data_mean_train.csv"),
}
TEST_CSV = {
    "x1": os.path.join("data", "B3_time", "2023_sep10", "processed_data_mean_test.csv"),
    "x100": os.path.join("data", "B3_time", "2023_sep10_x100", "processed_data_mean_test.csv"),
}

DEFAULT_RUNS = [
    f"full-batch x1=outputs/B3_time/2023_sep10/reproduction_fresh:model_final.pt:1:x1:dead",
    f"full-batch x100=outputs/B3_time/2023_sep10_x100/reproduction:model_final.pt:100:x100:dead",
    f"chrono x1 dead=outputs/B3_time/2023_sep10/chrono_dead:model_final.pt:1:x1:dead",
    f"chrono x1 day=outputs/B3_time/2023_sep10/chrono_day:model_final.pt:1:x1:day",
    f"chrono x100=outputs/B3_time/2023_sep10_x100/chrono_dead:model_final.pt:100:x100:dead",
]


def _load(data_key, time_mode):
    tr = pd.read_csv(TRAIN_CSV[data_key])
    te = pd.read_csv(TEST_CSV[data_key])
    if time_mode == "day":
        for df in (tr, te):
            df["time_abs"] = pd.to_numeric(df["t_numeric"], errors="coerce").astype(float)
    t, x, y, z, u, v, sm, orig = load_csv_data_from_df(tr, device="cpu", fit_scaler=True)
    tt, xt, yt, zt, ut, vt, _, orig_t = load_csv_data_from_df(te, device="cpu", scaler_mgr=sm, fit_scaler=False)
    return {"train": (t, x, y, z, u, v, orig), "test": (tt, xt, yt, zt, ut, vt, orig_t), "scaler": sm}


@torch.no_grad()
def _predict(model, x, y, z, t):
    (u, v, _ub, _vb, _th, _et, _z0, _P, _g1, _g2, _h1, _h2, _c2, _c3) = compute_velocity(model, x, y, z, t)
    return u.detach().cpu().numpy().ravel(), v.detach().cpu().numpy().ravel()


def _build(run_dir, ckpt, sm):
    path = os.path.join(run_dir, ckpt)
    state = torch.load(path, map_location="cpu")
    layers = 5
    for key, val in state.items():
        if key.startswith("main_net.") and key.endswith(".weight") and val.dim() == 2 and val.shape[0] == 12:
            layers = int(key.split(".")[1])
    config = ModelConfig(Ro=0.024, omega_0=30.0, use_scaler=True, scaler_mgr=sm,
                         depth_scaler=sm.depth_scaler, velocity_scale=1.0, grad_clip=10.0,
                         b0_mode="const", hidden_width=128, hidden_layers=layers)
    model = EnhancedPhysicsInformedThermocline(config)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", default=None,
                    help="label=run_dir:ckpt:scale(1|100):data(x1|x100):time_mode(dead|day)")
    ap.add_argument("--date", default=None, help="YYYY-MM-DD (test set); default = median-error day")
    ap.add_argument("--outdir", default=os.path.join("outputs", "B3_time", "2023_sep10", "chrono_compare"))
    args = ap.parse_args()

    outdir = _os.path.abspath(args.outdir)
    os.makedirs(outdir, exist_ok=True)

    specs = []
    for line in (args.run or DEFAULT_RUNS):
        label, rest = line.split("=", 1)
        run_dir, ckpt, scale, data_key, tmode = rest.split(":")
        if not os.path.exists(os.path.join(run_dir, ckpt)):
            print(f"[skip] {label}: {os.path.join(run_dir, ckpt)}")
            continue
        specs.append(dict(label=label, dir=_os.path.abspath(run_dir), ckpt=ckpt,
                          scale=float(scale), data=data_key, tmode=tmode))

    cache, models = {}, {}
    for s in specs:
        key = (s["data"], s["tmode"])
        if key not in cache:
            cache[key] = _load(*key)
        s["data_obj"] = cache[key]
        m, path = _build(s["dir"], s["ckpt"], cache[key]["scaler"])
        models[s["label"]] = m
        print(f"[{s['label']}] {path}  Ro={m.Ro.item():.4f} B0={m.B0_scalar.item():+.4f}")

    # ---- whole-test-set metrics
    rows = []
    for s in specs:
        tt, xt, yt, zt, ut, vt, _o = s["data_obj"]["test"]
        up, vp = _predict(models[s["label"]], xt, yt, zt, tt)
        sc = s["scale"]
        mu, mv = _metrics(ut.numpy().ravel() / sc, up / sc), _metrics(vt.numpy().ravel() / sc, vp / sc)
        mvv = _vector_metrics(ut.numpy().ravel() / sc, vt.numpy().ravel() / sc, up / sc, vp / sc)
        rows.append({"model": s["label"], "test_u_mae": mu["mae"], "test_u_rmse": mu["rmse"],
                     "test_u_r": mu["corr"], "test_u_slope": float(np.polyfit(ut.numpy().ravel() / sc, up / sc, 1)[0]),
                     "test_v_mae": mv["mae"], "test_v_rmse": mv["rmse"], "test_v_r": mv["corr"],
                     "test_vec_rmse": mvv["vector_rmse"], "test_cos": mvv["mean_cosine"],
                     "pred_speed_mean": mvv["pred_speed_mean"], "true_speed_mean": mvv["true_speed_mean"]})
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(outdir, "test_overall.csv"), index=False)
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # ---- one test day (use the x1 data frame as the plotting grid; 100 stations/day)
    base = specs[0]["data_obj"]["test"]
    tt, xt, yt, zt, ut, vt, orig = base
    dates = list(dict.fromkeys(orig["date"].values))
    ut_a, vt_a = ut.numpy().ravel(), vt.numpy().ravel()

    if args.date:
        date = args.date
        assert date in dates, f"{date} not in test set ({dates[0]}..{dates[-1]})"
    else:
        probe = specs[-1]
        ptt, pxt, pyt, pzt = probe["data_obj"]["test"][:4]
        pup, pvp = _predict(models[probe["label"]], pxt, pyt, pzt, ptt)
        scores = []
        for d in dates:
            m = (orig["date"] == d).values
            scores.append((float(np.sqrt(np.mean((pup[m] / probe["scale"] - ut_a[m]) ** 2))), d))
        scores.sort()
        date = scores[len(scores) // 2][1]
    mday = (orig["date"] == date).values
    lon = orig.loc[mday, "longitude"].values
    lat = orig.loc[mday, "latitude"].values
    depth = orig.loc[mday, "depth"].values
    u_t, v_t = ut_a[mday], vt_a[mday]
    print(f"day = {date}  points = {int(mday.sum())}")

    preds = {}
    for s in specs:
        ptt, pxt, pyt, pzt = s["data_obj"]["test"][:4]
        up, vp = _predict(models[s["label"]], pxt, pyt, pzt, ptt)
        preds[s["label"]] = (up[mday] / s["scale"], vp[mday] / s["scale"])

    X, Y = _field_axes(lon, lat)
    labels = list(preds)
    fig, axes = plt.subplots(2, 1 + len(labels), figsize=(4.25 * (1 + len(labels)), 5.5), constrained_layout=True)
    for r, (arr_t, comp) in enumerate([(u_t, "u"), (v_t, "v")]):
        arrs = [arr_t] + [preds[k][0 if comp == "u" else 1] for k in labels]
        lo = float(np.percentile(np.concatenate(arrs), 1))
        hi = float(np.percentile(np.concatenate(arrs), 99))
        for c, arr in enumerate(arrs):
            ax = axes[r, c]
            cf = ax.contourf(X, Y, _interp(lon, lat, arr, X, Y), levels=np.linspace(lo, hi, 41),
                             cmap="RdBu_r", vmin=lo, vmax=hi, extend="both")
            cb = fig.colorbar(cf, ax=ax, fraction=0.030, pad=0.012)
            cb.set_label("m/s", fontsize=8)
            cb.ax.tick_params(labelsize=7)
            title = "Observed (truth)" if c == 0 else labels[c - 1]
            if c > 0:
                mm = _metrics(arr_t, arr)
                title += f"\nMAE={mm['mae']:.4f}  RMSE={mm['rmse']:.4f}  r={mm['corr']:.2f}"
            ax.set_title(title, fontsize=9.5)
            _decorate(ax, lon, lat)
            ax.tick_params(labelsize=8)
        axes[r, 0].set_ylabel(f"{'Zonal u' if comp == 'u' else 'Meridional v'} (m/s)\nLatitude (°N)")
    fig.suptitle(f"B3 2023 — TEST day {date} (unseen, 09-11..09-30): observed vs predicted "
                 f"velocity field, {int(mday.sum())} stations at their thermocline depth",
                 fontsize=13, fontweight="bold")
    f1 = os.path.join(outdir, f"day_fields_{date}.png")
    fig.savefig(f1, dpi=230, bbox_inches="tight")
    plt.close(fig)

    # ---- scatter
    fig, axes = plt.subplots(2, len(labels), figsize=(4.5 * len(labels), 8.2), constrained_layout=True,
                             squeeze=False)
    for c, k in enumerate(labels):
        for r, (t_arr, p_arr, lab) in enumerate([(u_t, preds[k][0], "u"), (v_t, preds[k][1], "v")]):
            ax = axes[r, c]
            mm = _metrics(t_arr, p_arr)
            ax.scatter(t_arr, p_arr, s=26, alpha=0.6, c="#1f77b4", edgecolors="k", linewidths=0.3)
            lim = [min(t_arr.min(), p_arr.min()), max(t_arr.max(), p_arr.max())]
            ax.plot(lim, lim, "k--", lw=1.1)
            ax.set_xlabel(f"observed {lab} (m/s)")
            ax.set_ylabel(f"predicted {lab} (m/s)")
            ax.set_title(f"{k} — {lab}: MAE={mm['mae']:.4f}, RMSE={mm['rmse']:.4f}, r={mm['corr']:.2f}",
                         fontsize=9)
            ax.grid(alpha=0.3, ls=":")
    fig.suptitle(f"B3 2023 — TEST day {date}: pointwise agreement", fontsize=13, fontweight="bold")
    f2 = os.path.join(outdir, f"day_scatter_{date}.png")
    fig.savefig(f2, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ---- per-station table
    tab_day = pd.DataFrame({"date": date, "longitude": lon, "latitude": lat, "depth": depth,
                            "u_true": u_t, "v_true": v_t})
    for k in labels:
        key = k.replace(" ", "_")
        tab_day[f"u_pred_{key}"] = preds[k][0]
        tab_day[f"v_pred_{key}"] = preds[k][1]
    f3 = os.path.join(outdir, f"day_values_{date}.csv")
    tab_day.to_csv(f3, index=False)

    with open(os.path.join(outdir, "test_overall.md"), "w", encoding="utf-8") as fh:
        try:
            fh.write(tab.to_markdown(index=False, floatfmt=".4f"))
        except Exception:
            fh.write(tab.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("files:", f1, f2, f3, os.path.join(outdir, "test_overall.csv"), sep="\n  ")


if __name__ == "__main__":
    main()
