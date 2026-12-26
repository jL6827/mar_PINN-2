#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Is the rising error over 09-11..09-30 'forgetting' or simply more energetic water?

For every test day this script computes the RMSE(u) of each model from its saved
full_prediction.csv, and compares it with
  * the no-skill reference (predicting the training-period mean u, v), and
  * the observed variability of that day (std of u, mean speed).

If the three model curves and the no-skill curve all rise together, the rise is a
property of the data (stronger flow in late September), not of the streaming order.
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
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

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

RUNS = [
    ("full-batch x1", "outputs/B3_time/2023_sep10/reproduction_fresh", 1.0, "#7f7f7f"),
    ("full-batch x100", "outputs/B3_time/2023_sep10_x100/reproduction", 100.0, "#9467bd"),
    ("chrono x1 dead", "outputs/B3_time/2023_sep10/chrono_dead", 1.0, "#d62728"),
    ("chrono x1 day", "outputs/B3_time/2023_sep10/chrono_day", 1.0, "#1f77b4"),
    ("chrono x100", "outputs/B3_time/2023_sep10_x100/chrono_dead", 100.0, "#2ca02c"),
]
TRAIN_CSV = os.path.join("data", "B3_time", "2023_sep10", "processed_data_mean_train.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=os.path.join("outputs", "B3_time", "2023_sep10", "chrono_compare"))
    args = ap.parse_args()
    outdir = _os.path.abspath(args.outdir)
    os.makedirs(outdir, exist_ok=True)

    tr = pd.read_csv(TRAIN_CSV)
    cu, cv = float(tr.uo.mean()), float(tr.vo.mean())
    print(f"train-period mean u={cu:+.4f} v={cv:+.4f}")

    per_day = {}
    for label, d, scale, _c in RUNS:
        p = os.path.join(d, "full_prediction.csv")
        if not os.path.exists(p):
            print(f"[skip] {label}")
            continue
        df = pd.read_csv(p)
        df["date"] = pd.to_datetime(df["date_str"]).dt.strftime("%Y-%m-%d")
        rows = []
        for date, g in df.groupby("date"):
            ut, vt = g.u_true.values / scale, g.v_true.values / scale
            up, vp = g.u_pred.values / scale, g.v_pred.values / scale
            rows.append({"date": date, "u_rmse": float(np.sqrt(np.mean((up - ut) ** 2))),
                         "v_rmse": float(np.sqrt(np.mean((vp - vt) ** 2))),
                         "u_r": float(np.corrcoef(ut, up)[0, 1]) if ut.std() > 0 else np.nan,
                         "true_u_std": float(ut.std()),
                         "true_speed": float(np.mean(np.hypot(ut, vt))),
                         "pred_speed": float(np.mean(np.hypot(up, vp)))})
        per_day[label] = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)

    base = per_day["full-batch x1"]
    # exact no-skill RMSE per day needs the values, not just the std -> recompute from the csv
    df0 = pd.read_csv(os.path.join(RUNS[0][1], "full_prediction.csv"))
    df0["date"] = pd.to_datetime(df0["date_str"]).dt.strftime("%Y-%m-%d")
    ns = []
    for date, g in df0.groupby("date"):
        u = g.u_true.values
        ns.append({"date": date, "no_skill_u": float(np.sqrt(np.mean((u - cu) ** 2))),
                   "no_skill_v": float(np.sqrt(np.mean((g.v_true.values - cv) ** 2)))})
    base = base.merge(pd.DataFrame(ns), on="date")

    out = base[["date", "true_speed", "true_u_std", "no_skill_u", "no_skill_v"]].copy()
    for label in per_day:
        s = per_day[label]
        out = out.merge(s[["date", "u_rmse", "v_rmse", "u_r", "pred_speed"]].rename(
            columns={"u_rmse": f"{label}_u", "v_rmse": f"{label}_v", "u_r": f"{label}_r",
                     "pred_speed": f"{label}_spd"}), on="date")
    out.to_csv(os.path.join(outdir, "daily_rmse_all_models.csv"), index=False)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    x = np.arange(len(out))
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), constrained_layout=True)
    for label, _d, _s, c in RUNS:
        if f"{label}_u" in out:
            axes[0].plot(x, out[f"{label}_u"], "-o", ms=3.2, lw=1.6, color=c, label=label)
    axes[0].plot(x, out.no_skill_u, "--", lw=1.8, color="k", label="no skill (train-period mean)")
    axes[0].set_title("TEST RMSE(u) per day")
    axes[0].set_ylabel("m/s")

    axes[1].plot(x, out.true_speed, "-o", ms=3.2, lw=1.8, color="#ff7f0e", label="observed mean speed")
    axes[1].plot(x, out.true_u_std, "-s", ms=3.2, lw=1.6, color="#8c564b", label="observed std(u)")
    for label, _d, _s, c in RUNS:
        if f"{label}_spd" in out:
            axes[1].plot(x, out[f"{label}_spd"], ":", lw=1.5, color=c, label=f"{label}: predicted speed")
    axes[1].set_title("Signal strength per day vs what the models predict")
    axes[1].set_ylabel("m/s")

    for label, _d, _s, c in RUNS:
        if f"{label}_r" in out:
            axes[2].plot(x, out[f"{label}_r"], "-o", ms=3.2, lw=1.6, color=c, label=label)
    axes[2].axhline(0, color="k", lw=0.8)
    axes[2].set_title("TEST r(u) per day")
    axes[2].set_ylabel("correlation")

    for ax in axes:
        ax.set_xticks(x[::4])
        ax.set_xticklabels([d[5:] for d in out.date.values[::4]], rotation=45, fontsize=8)
        ax.set_xlabel("test day (2023-)")
        ax.grid(alpha=0.3, ls=":")
        ax.legend(fontsize=7.5)
    fig.suptitle("B3 2023 — test period 09-11..09-30: error growth vs the water getting stronger",
                 fontsize=13, fontweight="bold")
    f = os.path.join(outdir, "daily_rmse_check.png")
    fig.savefig(f, dpi=210, bbox_inches="tight")
    plt.close(fig)
    print("saved:", f)


if __name__ == "__main__":
    main()
