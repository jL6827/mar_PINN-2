#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_scs_day_fields.py —— 南海测试集逐日速度场，参照 B3 day_fields 风格。

输出（默认 outputs/SouthChinaSea/exp_k200_seasonal/fig/）：
  day_fields_<date>.png   2 行（u、v）× 3 列（Observed / Prediction / Prediction−Observed），
                          等值填色 + 站点空心圈 + 标题带 MAE/RMSE/r
  scatter_uv_test.png     整段测试集的 u、v 预测-真实散点图

用法：
  & 'E:\\envs\\Anaconda3\\envs\\mar_PINN-2\\python.exe' scripts\\plots\\plot_scs_day_fields.py `
      --pred outputs\\SouthChinaSea\\exp_k200_seasonal\\full_prediction.csv `
      --out-dir outputs\\SouthChinaSea\\exp_k200_seasonal\\fig
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:  # pragma: no cover
    pass
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, _ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import Delaunay

from scripts.analysis.compare_single_day import _metrics, _interp, _field_axes, _decorate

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


def plot_day(df, date, out_dir, max_tri_edge=1.0, label="SCS PINN"):
    d = df[df.date == date]
    lon, lat = d.longitude.values, d.latitude.values
    X, Y = _field_axes(lon, lat)
    # 只在站点凸包内填色；凸包外以及跨越空洞的大三角形（边长 > max_tri_edge）不插值
    pts = np.column_stack([lon, lat])
    tri = Delaunay(pts)
    simplex = tri.find_simplex(np.column_stack([X.ravel(), Y.ravel()]))
    inside = (simplex >= 0).reshape(X.shape)
    if max_tri_edge and max_tri_edge > 0 and inside.any():
        verts = pts[tri.simplices]
        edges = np.stack([
            np.linalg.norm(verts[:, 0] - verts[:, 1], axis=1),
            np.linalg.norm(verts[:, 1] - verts[:, 2], axis=1),
            np.linalg.norm(verts[:, 2] - verts[:, 0], axis=1)], axis=1).max(axis=1)
        big = inside & (edges[np.clip(simplex, 0, None)].reshape(X.shape) > max_tri_edge)
        inside = inside & ~big

    fig, axes = plt.subplots(2, 3, figsize=(14.4, 6.0), constrained_layout=True)
    for r, comp in enumerate(("u", "v")):
        t = d[f"{comp}_true"].values
        p = d[f"{comp}_pred"].values
        ft = _interp(lon, lat, t, X, Y)
        fp = _interp(lon, lat, p, X, Y)
        fd = fp - ft
        lo = float(np.percentile(np.concatenate([ft[inside], fp[inside]]), 1))
        hi = float(np.percentile(np.concatenate([ft[inside], fp[inside]]), 99))
        emax = float(np.percentile(np.abs(fd[inside]), 98)) or 1e-6
        mm = _metrics(t, p)
        bias = float(np.mean(p - t))

        panels = [
            (ft, "Observed (truth)", (lo, hi)),
            (fp, "%s\nMAE=%.4f  RMSE=%.4f  r=%.2f" % (label, mm["mae"], mm["rmse"], mm["corr"]),
             (lo, hi)),
            (fd, "Prediction − Observed\nMAE=%.4f  bias=%+.4f" % (mm["mae"], bias), (-emax, emax)),
        ]
        for c, (arr, title, (vmin, vmax)) in enumerate(panels):
            ax = axes[r, c]
            masked = np.ma.masked_where(~inside, arr)
            cf = ax.contourf(X, Y, masked, levels=np.linspace(vmin, vmax, 41),
                             cmap="RdBu_r", vmin=vmin, vmax=vmax, extend="both")
            cb = fig.colorbar(cf, ax=ax, fraction=0.030, pad=0.012)
            cb.set_label("m/s", fontsize=8)
            cb.ax.tick_params(labelsize=7)
            ax.set_title(title, fontsize=9.5)
            _decorate(ax, lon, lat)
            ax.tick_params(labelsize=8)
        axes[r, 0].set_ylabel(f"{'Zonal u' if comp == 'u' else 'Meridional v'} (m/s)\nLatitude (°N)")

    fig.suptitle(f"SCS 2023 — TEST day {date}: observed vs predicted velocity field "
                 f"({len(d)} stations at their pycnocline depth)", fontsize=13, fontweight="bold")
    path = os.path.join(out_dir, f"day_fields_{date}.png")
    fig.savefig(path, dpi=230, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_scatter(df, out_path, title_suffix=""):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.2), constrained_layout=True)
    for ax, comp in zip(axes, ("u", "v")):
        t = df[f"{comp}_true"].values
        p = df[f"{comp}_pred"].values
        mm = _metrics(t, p)
        slope = float(np.polyfit(t, p, 1)[0])
        ax.scatter(t, p, s=13, alpha=0.35, c="#1f77b4", edgecolors="none")
        lim = [float(min(t.min(), p.min())), float(max(t.max(), p.max()))]
        ax.plot(lim, lim, "k--", lw=1.1, label="1:1")
        ax.plot(lim, [np.polyval(np.polyfit(t, p, 1), v) for v in lim], "r-", lw=1.0, alpha=0.8,
                label=f"fit (slope={slope:.2f})")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel(f"observed {comp} (m/s)")
        ax.set_ylabel(f"predicted {comp} (m/s)")
        ax.set_title(f"{comp}: MAE={mm['mae']:.4f}  RMSE={mm['rmse']:.4f}  "
                     f"R²={mm['r2']:.3f}  r={mm['corr']:.2f}", fontsize=10)
        ax.grid(alpha=0.3, ls=":")
        ax.legend(fontsize=8, loc="upper left")
        ax.set_aspect("equal", adjustable="box")
    fig.suptitle(f"SCS test set (n={len(df)}): predicted vs observed velocity{title_suffix}",
                 fontsize=12, fontweight="bold")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default=os.path.join("outputs", "SouthChinaSea",
                                                   "exp_k200_seasonal", "full_prediction.csv"))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--dates", nargs="+", default=None)
    ap.add_argument("--n-dates", type=int, default=3)
    ap.add_argument("--label", default="SCS PINN", help="图面板标题")
    ap.add_argument("--max-tri-edge", type=float, default=1.0,
                    help="Delaunay 三角形最大边长（度），超过则该区域不填色，默认 1.0；设大值关闭")
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join(os.path.dirname(args.pred), "fig")
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_csv(args.pred)
    df["date"] = pd.to_datetime(df["date_str"]).dt.strftime("%Y-%m-%d")
    df = df.rename(columns={"u_true": "u_true", "v_true": "v_true"})
    df = df.dropna(subset=["u_true", "v_true", "u_pred", "v_pred"]).reset_index(drop=True)
    dates_all = sorted(df.date.unique())
    print(f"[读取] {args.pred}: {len(df)} 行, {len(dates_all)} 天, "
          f"{df.segment_id.nunique()} 段, {dates_all[0]}..{dates_all[-1]}")

    if args.dates:
        dates = [d for d in args.dates if d in dates_all]
    else:
        idx = np.linspace(0, len(dates_all) - 1, min(args.n_dates, len(dates_all))).round().astype(int)
        dates = [dates_all[i] for i in sorted(set(idx))]

    for date in dates:
        print("[图]", plot_day(df, date, out_dir, max_tri_edge=args.max_tri_edge, label=args.label))
    print("[图]", plot_scatter(df, os.path.join(out_dir, "scatter_uv_test.png")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
