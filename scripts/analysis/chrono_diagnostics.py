#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Diagnostics for the chronological-streaming runs.

Panels
  1  test RMSE(u) vs optimiser step        (how the unseen 09-11..09-30 window evolves)
  2  train RMSE(u) vs optimiser step
  3  Ro vs step                            (the regularisation lever)
  4  per-day RMSE(u) vs calendar day index (recency bias of the stream)

Reads eval_history.csv / daily_metrics.csv written by scripts/training/train_chrono.py,
so it needs no GPU.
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
    ("chrono x1, time=const", os.path.join("outputs", "B3_time", "2023_sep10", "chrono_dead"), "#d62728"),
    ("chrono x1, time=day", os.path.join("outputs", "B3_time", "2023_sep10", "chrono_day"), "#1f77b4"),
    ("chrono x100, time=const", os.path.join("outputs", "B3_time", "2023_sep10_x100", "chrono_dead"), "#2ca02c"),
]

REF = {
    "full-batch x1": 0.1434,
    "full-batch x100": 0.0987,
    "best constant": 0.1018,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=os.path.join("outputs", "B3_time", "2023_sep10", "chrono_compare"))
    args = ap.parse_args()
    outdir = _os.path.abspath(args.outdir)
    os.makedirs(outdir, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), constrained_layout=True)

    for label, d, c in RUNS:
        p = os.path.join(d, "eval_history.csv")
        if not os.path.exists(p):
            print(f"[skip] {label}")
            continue
        e = pd.read_csv(p)
        axes[0, 0].plot(e.step, e.test_u_rmse, color=c, lw=1.8, label=label)
        axes[0, 1].plot(e.step, e.train_u_rmse, color=c, lw=1.8, label=label)
        axes[1, 0].plot(e.step, e.Ro, color=c, lw=1.8, label=label)

        dpath = os.path.join(d, "daily_metrics.csv")
        if os.path.exists(dpath):
            dm = pd.read_csv(dpath)
            dm = dm[(dm.variant == "final")]
            for split, style in (("train", "-"), ("test", "-")):
                s = dm[dm.split == split].sort_values("day")
                axes[1, 1].plot(s.day, s.u_rmse, style, color=c, lw=1.8,
                                label=f"{label} ({split})")
        print(f"[{label}] last eval: step={e.step.iloc[-1]} test u={e.test_u_rmse.iloc[-1]:.4f} "
              f"v={e.test_v_rmse.iloc[-1]:.4f} cos={e.test_cos.iloc[-1]:.3f} Ro={e.Ro.iloc[-1]:.4f}")

    for k, v in REF.items():
        axes[0, 0].axhline(v, ls=":", lw=1.2, color="#666666")
        axes[0, 0].text(120, v, f" {k} ({v:.3f})", fontsize=8, va="bottom", color="#444444")

    axes[1, 1].axvline(193.5, color="k", ls="--", lw=1.2)
    axes[1, 1].text(194.5, axes[1, 1].get_ylim()[1] * 0.95, "train | test  (2023-09-10 | 09-11)",
                    fontsize=8.5, va="top")

    axes[0, 0].set_title("TEST RMSE(u) while training  (dotted = full-batch reference)")
    axes[0, 1].set_title("TRAIN RMSE(u) while training")
    axes[1, 0].set_title("Ro vs step (regularised towards 0.02-0.10)")
    axes[1, 1].set_title("Per-day RMSE(u) vs calendar day — recency bias")
    for ax in axes.ravel():
        ax.set_xlabel("optimiser step" if ax is not axes[1, 1] else "day index (0 = 2023-03-01, 193 = 2023-09-10)")
        ax.grid(alpha=0.3, ls=":")
        ax.legend(fontsize=7.5, ncol=1)
    axes[0, 0].set_ylabel("m/s")
    axes[0, 1].set_ylabel("m/s")
    axes[1, 1].set_ylabel("m/s")
    fig.suptitle("B3 2023 — chronological streaming (1 day per step, never shuffled), Sep-10 split",
                 fontsize=13, fontweight="bold")
    out = os.path.join(outdir, "chrono_diagnostics.png")
    fig.savefig(out, dpi=210, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out)


if __name__ == "__main__":
    main()
