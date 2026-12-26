#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_scs_time_encoding_compare.py —— 对比两次训练（原始时间 vs 季节时间编码）
在测试集上的逐日指标，用于说明时间外推的衰减。

用法：
  & 'E:\\envs\\Anaconda3\\envs\\mar_PINN-2\\python.exe' scripts\\plots\\plot_scs_time_encoding_compare.py
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:  # pragma: no cover
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=[
        os.path.join("outputs", "SouthChinaSea", "exp_k200"),
        os.path.join("outputs", "SouthChinaSea", "exp_k200_seasonal")])
    ap.add_argument("--labels", nargs="+", default=["raw time", "seasonal sin/cos"])
    ap.add_argument("--out", default=os.path.join("outputs", "SouthChinaSea", "fig",
                                                  "time_encoding_compare.png"))
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    mets = []
    for run in args.runs:
        p = os.path.join(run, "field_test_metrics.csv")
        mets.append(pd.read_csv(p))
        m = mets[-1]
        print(f"[读取] {p}: {len(m)} 天, mean R2u {m.r2_u.mean():.3f}, "
              f"mean R2v {m.r2_v.mean():.3f}, mean dir {m.dir_mae_deg.mean():.2f}°")

    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    styles = ["o-", "s--", "^-."]
    for met, label, ls in zip(mets, args.labels, styles):
        dates = pd.to_datetime(met.date)
        axes[0].plot(dates, met.r2_u, ls, label=f"R²(u) {label}", alpha=0.85)
        axes[0].plot(dates, met.r2_v, ls, label=f"R²(v) {label}", alpha=0.55)
        axes[1].plot(dates, met.mae_u, ls, label=f"MAE(u) {label}", alpha=0.85)
        axes[1].plot(dates, met.mae_v, ls, label=f"MAE(v) {label}", alpha=0.55)
        axes[2].plot(dates, met.dir_mae_deg, ls, label=f"dir MAE {label}", alpha=0.85)
    axes[0].axhline(0, color="k", lw=0.6)
    axes[0].set_ylabel("R²")
    axes[0].set_title("SCS test-set skill vs lead time (train ends 2023-09-14)")
    axes[1].set_ylabel("MAE (m/s)")
    axes[2].set_ylabel("direction MAE (°)")
    for ax in axes:
        ax.grid(alpha=0.3, ls=":")
        ax.legend(fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    plt.close(fig)
    print("[图]", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
