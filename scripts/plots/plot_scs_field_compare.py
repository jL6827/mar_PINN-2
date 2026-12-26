#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_scs_field_compare.py —— 南海测试集空间场（真实 vs 预测）对比图。

输入：训练脚本在测试集上保存的 `full_prediction.csv`
      （默认 outputs/SouthChinaSea/exp_k200/full_prediction.csv，
       含 longitude/latitude/date_str/u_true/v_true/u_pred/v_pred）。

输出：
  fig/field_test_speed_<date>.png        单日 速度场 真实 | 预测 | 差值
  fig/field_test_components_<date>.png   单日 u、v 分量 真实 | 预测 | 差值
  fig/field_test_speed_summary.png       多日速度场对比总览
  field_test_metrics.csv                 逐日指标（MAE/RMSE/R²/方向误差）

用法：
  & 'E:\\envs\\Anaconda3\\envs\\mar_PINN-2\\python.exe' scripts\\plots\\plot_scs_field_compare.py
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


def metrics(u_true, v_true, u_pred, v_pred):
    out = {}
    for name, a, b in (("u", u_true, u_pred), ("v", v_true, v_pred)):
        mae = float(np.mean(np.abs(b - a)))
        rmse = float(np.sqrt(np.mean((b - a) ** 2)))
        ss_res = float(np.sum((b - a) ** 2))
        ss_tot = float(np.sum((a - a.mean()) ** 2))
        out[f"mae_{name}"] = mae
        out[f"rmse_{name}"] = rmse
        out[f"r2_{name}"] = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    sp_true = np.hypot(u_true, v_true)
    sp_pred = np.hypot(u_pred, v_pred)
    ss_res = float(np.sum((sp_pred - sp_true) ** 2))
    ss_tot = float(np.sum((sp_true - sp_true.mean()) ** 2))
    out["r2_speed"] = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    out["corr_speed"] = float(np.corrcoef(sp_true, sp_pred)[0, 1])
    cosang = (u_true * u_pred + v_true * v_pred) / (
        np.hypot(u_true, v_true) * np.hypot(u_pred, v_pred) + 1e-12)
    mask = sp_true > 0.02
    out["dir_mae_deg"] = float(np.degrees(np.mean(np.arccos(np.clip(cosang[mask], -1, 1)))))
    out["speed_mean_true"] = float(sp_true.mean())
    out["speed_mean_pred"] = float(sp_pred.mean())
    out["n"] = int(len(u_true))
    return out


def field_axes(ax, lat0, lat1, lon0, lon1):
    ax.set_xlim(lon0, lon1)
    ax.set_ylim(lat0, lat1)
    ax.set_aspect(1.0 / np.cos(np.deg2rad(0.5 * (lat0 + lat1))))
    ax.grid(alpha=0.25, ls=":")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")


def unit_quiver(ax, lon, lat, u, v, color="k", alpha=0.6, scale=7.0):
    n = np.hypot(u, v) + 1e-9
    ax.quiver(lon, lat, u / n, v / n, angles="xy", scale_units="xy", scale=scale,
              width=0.003, color=color, alpha=alpha, pivot="middle")


def plot_speed_day(df, date, out_dir, vmax):
    d = df[df.date == date]
    sp_t = np.hypot(d.u_true, d.v_true)
    sp_p = np.hypot(d.u_pred, d.v_pred)
    dm = sp_p - sp_t
    panels = [
        (sp_t, "Truth speed", "viridis", (0, vmax), (d.u_true, d.v_true)),
        (sp_p, "Prediction speed", "viridis", (0, vmax), (d.u_pred, d.v_pred)),
        (dm, "Prediction − Truth", "RdBu_r", (-vmax * 0.6, vmax * 0.6), None),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.6), sharey=True)
    for ax, (vals, title, cmap, lim, quiver_uv) in zip(axes, panels):
        sc = ax.scatter(d.longitude, d.latitude, c=vals, s=40, cmap=cmap,
                        vmin=lim[0], vmax=lim[1], edgecolors="none")
        fig.colorbar(sc, ax=ax, shrink=0.82, pad=0.02).set_label("m/s")
        ax.set_title(title, fontsize=11)
        field_axes(ax, df.latitude.min(), df.latitude.max(),
                   df.longitude.min(), df.longitude.max())
        if quiver_uv is not None:
            unit_quiver(ax, d.longitude, d.latitude, quiver_uv[0], quiver_uv[1])
    fig.suptitle(f"SCS test field  {date}  (n={len(d)} segments)", fontsize=12)
    fig.tight_layout()
    path = os.path.join(out_dir, f"field_test_speed_{date}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_components_day(df, date, out_dir):
    d = df[df.date == date]
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.2), sharex=True, sharey=True)
    for r, (name, true, pred) in enumerate((("u", d.u_true, d.u_pred),
                                            ("v", d.v_true, d.v_pred))):
        lim = float(np.nanpercentile(np.abs(np.r_[true, pred]), 99))
        lim = max(lim, 1e-3)
        panels = [
            (true, f"{name} truth", (-lim, lim), (d.u_true, d.v_true)),
            (pred, f"{name} prediction", (-lim, lim), (d.u_pred, d.v_pred)),
            (pred - true, f"{name} prediction − truth", (-lim * 0.6, lim * 0.6), None),
        ]
        for c, (vals, title, vlim, quiver_uv) in enumerate(panels):
            ax = axes[r, c]
            sc = ax.scatter(d.longitude, d.latitude, c=vals, s=26, cmap="RdBu_r",
                            vmin=vlim[0], vmax=vlim[1], edgecolors="none")
            fig.colorbar(sc, ax=ax, shrink=0.82, pad=0.02).set_label("m/s")
            ax.set_title(title, fontsize=11)
            field_axes(ax, df.latitude.min(), df.latitude.max(),
                       df.longitude.min(), df.longitude.max())
            if quiver_uv is not None:
                unit_quiver(ax, d.longitude, d.latitude, quiver_uv[0], quiver_uv[1],
                            scale=5.5, alpha=0.75)
    fig.suptitle(f"SCS test field components  {date}  (n={len(d)} segments)", fontsize=12)
    fig.tight_layout()
    path = os.path.join(out_dir, f"field_test_components_{date}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def summary_sheet(df, dates, out_dir, vmax):
    fig, axes = plt.subplots(len(dates), 3, figsize=(16.5, 4.9 * len(dates)),
                             sharex=True, sharey=True, squeeze=False)
    for r, date in enumerate(dates):
        d = df[df.date == date]
        sp_t = np.hypot(d.u_true, d.v_true)
        sp_p = np.hypot(d.u_pred, d.v_pred)
        for c, (vals, title, lim) in enumerate((
                (sp_t, "Truth", (0, vmax)),
                (sp_p, "Prediction", (0, vmax)),
                (sp_p - sp_t, "Prediction − Truth", (-vmax * 0.6, vmax * 0.6)))):
            ax = axes[r, c]
            sc = ax.scatter(d.longitude, d.latitude, c=vals, s=34, cmap="viridis",
                            vmin=lim[0], vmax=lim[1], edgecolors="none")
            fig.colorbar(sc, ax=ax, shrink=0.85, pad=0.02).set_label("m/s")
            ax.set_title(f"{date}  {title}", fontsize=10)
            field_axes(ax, df.latitude.min(), df.latitude.max(),
                       df.longitude.min(), df.longitude.max())
    fig.tight_layout()
    path = os.path.join(out_dir, "field_test_speed_summary.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_metrics_series(met, out_dir):
    dates = pd.to_datetime(met.date)
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 7.2), sharex=True)
    axes[0].plot(dates, met.r2_u, "o-", label="R²(u)")
    axes[0].plot(dates, met.r2_v, "s-", label="R²(v)")
    axes[0].plot(dates, met.r2_speed, "^-", label="R²(speed)")
    axes[0].axhline(0, color="k", lw=0.6)
    axes[0].set_ylabel("R²")
    axes[0].set_title("Test-set skill vs date (time extrapolation)")
    axes[0].grid(alpha=0.3, ls=":")
    axes[0].legend()
    axes[1].plot(dates, met.dir_mae_deg, "o-", color="tab:red", label="direction MAE (°)")
    axes[1].set_ylabel("direction MAE (°)", color="tab:red")
    axes[1].tick_params(axis="y", labelcolor="tab:red")
    axes[1].grid(alpha=0.3, ls=":")
    axb = axes[1].twinx()
    axb.plot(dates, met.mae_u, "s--", color="tab:blue", label="MAE(u)")
    axb.plot(dates, met.mae_v, "^--", color="tab:green", label="MAE(v)")
    axb.set_ylabel("MAE (m/s)")
    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = axb.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    path = os.path.join(out_dir, "field_test_metrics.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default=os.path.join("outputs", "SouthChinaSea", "exp_k200",
                                                   "full_prediction.csv"))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--dates", nargs="+", default=None,
                    help="要画图的日期（默认取测试期首、中、尾三天）")
    ap.add_argument("--n-dates", type=int, default=3)
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join(os.path.dirname(args.pred), "fig")
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_csv(args.pred)
    df["date"] = pd.to_datetime(df["date_str"]).dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["u_true", "v_true", "u_pred", "v_pred"]).reset_index(drop=True)
    dates_all = sorted(df.date.unique())
    print(f"[读取] {args.pred}: {len(df)} 行, {len(dates_all)} 天, "
          f"{df.segment_id.nunique()} 段, {dates_all[0]}..{dates_all[-1]}")

    if args.dates:
        dates = [d for d in args.dates if d in dates_all]
    else:
        idx = np.linspace(0, len(dates_all) - 1, min(args.n_dates, len(dates_all))).round().astype(int)
        dates = [dates_all[i] for i in sorted(set(idx))]

    # 逐日指标
    rows = []
    for date in dates_all:
        d = df[df.date == date]
        rows.append({"date": date, **metrics(d.u_true.values, d.v_true.values,
                                             d.u_pred.values, d.v_pred.values)})
    met = pd.DataFrame(rows)
    met_path = os.path.join(os.path.dirname(args.pred), "field_test_metrics.csv")
    met.to_csv(met_path, index=False, encoding="utf-8")
    print(f"[输出] 逐日指标 {met_path}")
    print(met[["date", "n", "mae_u", "mae_v", "r2_u", "r2_v", "r2_speed",
               "dir_mae_deg"]].round(3).to_string(index=False))
    print("[图]", plot_metrics_series(met, out_dir))

    vmax = float(np.nanpercentile(np.r_[np.hypot(df.u_true, df.v_true),
                                        np.hypot(df.u_pred, df.v_pred)], 97))
    vmax = max(vmax, 0.05)
    for date in dates:
        print("[图]", plot_speed_day(df, date, out_dir, vmax))
        print("[图]", plot_components_day(df, date, out_dir))
    print("[图]", summary_sheet(df, dates, out_dir, vmax))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
