#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Refine the 2022-2024 -> 2025 boundary from monthly to daily/rolling/10-day."""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 9,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "figure.facecolor": "white",
    "axes.facecolor": "#f7f9fb",
    "savefig.facecolor": "white",
})


def r2(y, yp):
    return 1.0 - np.sum((yp - y) ** 2) / np.sum((y - y.mean()) ** 2)


def metric_row(x, label, start, end):
    rec = {"label": label, "start": str(start), "end": str(end), "n": len(x)}
    for v in ["u", "v"]:
        y = x[f"{v}_true"].to_numpy(float)
        yp = x[f"{v}_pred"].to_numpy(float)
        rec[f"R2_{v}"] = r2(y, yp)
        rec[f"RMSE_{v}"] = float(np.sqrt(np.mean((yp - y) ** 2)))
        rec[f"MAE_{v}"] = float(np.mean(np.abs(yp - y)))
    rec["vector_MAE"] = float(np.mean(np.hypot(x.u_pred - x.u_true, x.v_pred - x.v_true)))
    return rec


def classify(rec):
    good = int(rec["R2_u"] >= 0) + int(rec["R2_v"] >= 0)
    if good == 2:
        return "both_stable"
    if good == 1:
        return "one_component_stable"
    return "both_unstable"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join("outputs", "B3_crossyear", "2025", "exp_15"))
    ap.add_argument("--train-csv", default=os.path.join("data", "B3_crossyear", "processed_data_mean_train.csv"))
    ap.add_argument("--test-csv", default=os.path.join("data", "B3_crossyear", "processed_data_mean_test.csv"))
    ap.add_argument("--outdir", default=os.path.join("outputs", "B3_crossyear", "boundary_refined"))
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    pred = pd.read_csv(os.path.join(args.run, "full_prediction.csv"))
    dcol = "date_str" if "date_str" in pred.columns else ("date" if "date" in pred.columns else "time")
    pred["date"] = pd.to_datetime(pred[dcol]).dt.normalize()
    pred["month"] = pred.date.dt.month
    tr = pd.read_csv(args.train_csv); tr["date"] = pd.to_datetime(tr.date)
    te = pd.read_csv(args.test_csv); te["date"] = pd.to_datetime(te.date)
    # Daily metrics and daily anomaly relative to the 2022-24 daily climatology.
    rows = []
    for date, x in pred.groupby("date"):
        rec = metric_row(x, date.strftime("%Y-%m-%d"), date, date)
        a = tr[tr.date == date.replace(year=2022)]
        b = tr[tr.date == date.replace(year=2023)]
        c = tr[tr.date == date.replace(year=2024)]
        clim = pd.concat([a, b, c], ignore_index=True)
        for v, raw in [("u", "uo"), ("v", "vo")]:
            rec[f"clim_{raw}"] = float(clim[raw].mean())
            rec[f"test_{raw}"] = float(x[f"{v}_true"].mean())
            rec[f"anomaly_{raw}"] = rec[f"test_{raw}"] - rec[f"clim_{raw}"]
            rec[f"anomaly_z_{raw}"] = rec[f"anomaly_{raw}"] / (float(clim[raw].std()) + 1e-12)
        rows.append(rec)
    daily = pd.DataFrame(rows).sort_values("start").reset_index(drop=True)
    daily.to_csv(os.path.join(args.outdir, "daily_metrics.csv"), index=False)

    # 7-day rolling boundary curve.
    roll = daily.copy()
    for col in ["R2_u", "R2_v", "RMSE_u", "RMSE_v", "vector_MAE", "anomaly_z_uo", "anomaly_z_vo"]:
        roll[col + "_roll7"] = roll[col].rolling(7, min_periods=4).mean()
    roll.to_csv(os.path.join(args.outdir, "rolling7_metrics.csv"), index=False)

    # Non-overlapping 10-day windows.
    bins = []
    start = pred.date.min(); end = pred.date.max(); cur = start
    while cur <= end:
        nxt = cur + pd.Timedelta(days=9)
        x = pred[(pred.date >= cur) & (pred.date <= nxt)]
        rec = metric_row(x, f"{cur:%m-%d}_{nxt:%m-%d}", cur, nxt)
        a = tr[(tr.date >= cur.replace(year=2022)) & (tr.date <= nxt.replace(year=2022))]
        b = tr[(tr.date >= cur.replace(year=2023)) & (tr.date <= nxt.replace(year=2023))]
        c = tr[(tr.date >= cur.replace(year=2024)) & (tr.date <= nxt.replace(year=2024))]
        clim = pd.concat([a,b,c], ignore_index=True)
        for v, raw in [("u", "uo"), ("v", "vo")]:
            rec[f"anomaly_z_{raw}"] = (x[f"{v}_true"].mean() - clim[raw].mean()) / (clim[raw].std() + 1e-12)
        rec["stability"] = classify(rec)
        bins.append(rec); cur = nxt + pd.Timedelta(days=1)
    win = pd.DataFrame(bins)
    win.to_csv(os.path.join(args.outdir, "window10_boundaries.csv"), index=False)

    # Daily/rolling plot.
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), constrained_layout=True, sharex=True)
    axes[0].plot(daily.date if "date" in daily else pd.to_datetime(daily.start), daily.R2_u, color="#777777", alpha=0.35, lw=1, label="daily R2_u")
    axes[0].plot(pd.to_datetime(daily.start), roll.R2_u_roll7, color="#1f77b4", lw=2.4, label="7-day R2_u")
    axes[0].plot(pd.to_datetime(daily.start), roll.R2_v_roll7, color="#d95f02", lw=2.4, label="7-day R2_v")
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_ylim(-1.5, 0.8); axes[0].set_ylabel("R2"); axes[0].legend(ncol=3, frameon=False); axes[0].grid(alpha=.2, ls=":")
    axes[1].plot(pd.to_datetime(daily.start), roll.RMSE_u_roll7, color="#1f77b4", lw=2.4, label="7-day RMSE_u")
    axes[1].plot(pd.to_datetime(daily.start), roll.RMSE_v_roll7, color="#d95f02", lw=2.4, label="7-day RMSE_v")
    axes[1].plot(pd.to_datetime(daily.start), roll.vector_MAE_roll7, color="#2ca02c", lw=2.4, label="7-day vector MAE")
    axes[1].set_ylabel("error (m/s)"); axes[1].legend(ncol=3, frameon=False); axes[1].grid(alpha=.2, ls=":")
    axes[2].plot(pd.to_datetime(daily.start), roll.anomaly_z_uo_roll7, color="#1f77b4", lw=2.0, label="anomaly z u")
    axes[2].plot(pd.to_datetime(daily.start), roll.anomaly_z_vo_roll7, color="#d95f02", lw=2.0, label="anomaly z v")
    axes[2].axhline(0, color="black", lw=0.8); axes[2].set_ylabel("anomaly z"); axes[2].set_xlabel("2025 date"); axes[2].legend(ncol=2, frameon=False); axes[2].grid(alpha=.2, ls=":")
    fig.suptitle("2025 refined boundary: 7-day rolling metrics and anomaly", fontsize=15, fontweight="bold")
    p1 = os.path.join(args.outdir, "refined_boundary_7day.png")
    fig.savefig(p1, dpi=260, bbox_inches="tight"); plt.close(fig); print("[saved]", p1)

    # 10-day window classification heatmap.
    fig, ax = plt.subplots(figsize=(14, 4.5), constrained_layout=True)
    x = np.arange(len(win)); colors = win.stability.map({"both_stable":"#2ca02c","one_component_stable":"#ffb000","both_unstable":"#d62728"})
    ax.bar(x, np.ones(len(win)), color=colors)
    ax.set_xticks(x, win.label, rotation=45, ha="right")
    ax.set_yticks([]); ax.set_title("10-day stability boundary classes")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#2ca02c",label="both stable"),Patch(color="#ffb000",label="one component"),Patch(color="#d62728",label="both unstable")], ncol=3, frameon=False)
    p2 = os.path.join(args.outdir, "refined_boundary_10day_classes.png")
    fig.savefig(p2, dpi=260, bbox_inches="tight"); plt.close(fig); print("[saved]", p2)

    # Spatial boundary: mean vector error per segment.
    def spatial_row(x):
        lat0 = float(x.latitude.mean()); lon0 = float(x.longitude.mean())
        clim = tr[np.isclose(tr.latitude, lat0, atol=1e-6) & np.isclose(tr.longitude, lon0, atol=1e-6)]
        return pd.Series({
            "vector_MAE": np.mean(np.hypot(x.u_pred-x.u_true, x.v_pred-x.v_true)),
            "anomaly_z_u": (x.u_true.mean() - clim.uo.mean()) / (clim.uo.std()+1e-12),
            "anomaly_z_v": (x.v_true.mean() - clim.vo.mean()) / (clim.vo.std()+1e-12),
        })
    seg = pred.groupby(["latitude", "longitude"]).apply(spatial_row).reset_index()
    seg.to_csv(os.path.join(args.outdir, "segment_spatial_boundary.csv"), index=False)
    fig, ax = plt.subplots(figsize=(9, 6.5), constrained_layout=True)
    sc = ax.scatter(seg.longitude, seg.latitude, c=seg.vector_MAE, s=60, cmap="magma", edgecolors="black", linewidths=.3)
    fig.colorbar(sc, ax=ax, label="vector MAE")
    ax.set_title("2025 spatial prediction boundary: segment error")
    ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)"); ax.set_aspect("equal", adjustable="box"); ax.grid(alpha=.2, ls=":")
    p3 = os.path.join(args.outdir, "refined_boundary_spatial_map.png")
    fig.savefig(p3, dpi=260, bbox_inches="tight"); plt.close(fig); print("[saved]", p3)

    print(win[["label","R2_u","R2_v","vector_MAE","anomaly_z_uo","anomaly_z_vo","stability"]].to_string(index=False))


if __name__ == "__main__":
    main()
