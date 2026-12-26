#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_tail_comparison.py —— 对比多次运行的 u/v 散点拖尾与“误差随速度”趋势。

上图：u、v 的 预测-真实散点（多次运行叠加，含 1:1 参考线与线性拟合线）
下图：按真实速度分箱的平均误差（误差随速度的拖尾/膨胀趋势）

用法：
  python plot_tail_comparison.py --runs outputs/exp_11 outputs/exp_t5 --labels baseline final \
      --outdir outputs/tail_compare
"""

# --- 把项目根目录加入模块搜索路径（脚本/模块已按功能分类）---
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))

import argparse
import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = ["#7f7f7f", "#1f77b4", "#d62728", "#2ca02c", "#9467bd"]


def load(run):
    csv = os.path.join(run, "full_prediction.csv") if os.path.isdir(run) else run
    return pd.read_csv(csv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", default=None)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--bins", type=int, default=12)
    args = ap.parse_args()

    labels = args.labels or [os.path.basename(r.rstrip("\\/")) for r in args.runs]
    data = [load(r) for r in args.runs]
    os.makedirs(args.outdir, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(13, 11), dpi=150)

    # ---------- 上排：散点 + 拟合线 ----------
    for j, (comp, name) in enumerate([("u", "Zonal u"), ("v", "Meridional v")]):
        ax = axes[0, j]
        for k, (df, lab) in enumerate(zip(data, labels)):
            t = df[f"{comp}_true"].to_numpy(float)
            p = df[f"{comp}_pred"].to_numpy(float)
            ax.scatter(t, p, s=6, alpha=0.25, color=COLORS[k % len(COLORS)], label=lab)
            sl, ic = np.polyfit(t, p, 1)
            xs = np.array([t.min(), t.max()])
            ax.plot(xs, sl * xs + ic, color=COLORS[k % len(COLORS)], lw=2.0,
                    label=f"{lab}: slope={sl:.2f}")
        lim = [min(df[f"{comp}_true"].min() for df in data), max(df[f"{comp}_true"].max() for df in data)]
        ax.plot(lim, lim, "k--", lw=1.2, label="1:1")
        ax.set_xlabel(f"True {comp}")
        ax.set_ylabel(f"Predicted {comp}")
        ax.set_title(f"{name}: predicted vs true (slope -> 1 means no amplitude shrinkage)")
        ax.grid(alpha=0.3, ls=":")
        ax.legend(fontsize=8, loc="upper left")

    # ---------- 下排：误差-速度分箱 ----------
    for j, (comp, name) in enumerate([("u", "Zonal u"), ("v", "Meridional v")]):
        ax = axes[1, j]
        df0 = data[0]
        sp = np.hypot(df0["u_true"], df0["v_true"])
        edges = np.linspace(np.percentile(sp, 1), np.percentile(sp, 99.5), args.bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        for k, (df, lab) in enumerate(zip(data, labels)):
            sp_k = np.hypot(df["u_true"], df["v_true"])
            err = np.abs(df[f"{comp}_pred"] - df[f"{comp}_true"])
            idx = np.digitize(sp_k, edges) - 1
            means = [err[idx == b].mean() for b in range(args.bins)]
            ax.plot(centers, means, "o-", color=COLORS[k % len(COLORS)], label=lab, ms=4)
        ax.set_xlabel("true speed |(u,v)|")
        ax.set_ylabel(f"mean |{comp}_pred - {comp}_true|")
        ax.set_title(f"{name}: mean error vs true speed (tail = error growth at large speed)")
        ax.grid(alpha=0.3, ls=":")
        ax.legend(fontsize=8)

    fig.tight_layout()
    out = os.path.join(args.outdir, "tail_comparison.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"对比图已保存: {out}")


if __name__ == "__main__":
    main()
