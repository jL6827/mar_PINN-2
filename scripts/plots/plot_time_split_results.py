#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plots for chronological 80/20 and random-vs-time comparison."""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import argparse, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "figure.facecolor": "white",
    "axes.facecolor": "#f7f9fb",
    "savefig.facecolor": "white",
})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", type=int, default=[2022, 2023, 2024, 2025])
    ap.add_argument("--outdir", default=os.path.join("outputs", "B3_time", "fig"))
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    for year, ax in zip(args.years, axes.ravel()):
        p = os.path.join("outputs", "B3_time", str(year), "exp_15", "full_prediction.csv")
        d = pd.read_csv(p)
        date_col = "date_str" if "date_str" in d.columns else ("date" if "date" in d.columns else "time")
        d["_date"] = pd.to_datetime(d[date_col]).dt.strftime("%Y-%m-%d")
        g = d.groupby("_date").apply(lambda x: pd.Series({
            "u_rmse": np.sqrt(np.mean((x.u_pred - x.u_true) ** 2)),
            "v_rmse": np.sqrt(np.mean((x.v_pred - x.v_true) ** 2)),
            "vec_mae": np.mean(np.hypot(x.u_pred - x.u_true, x.v_pred - x.v_true)),
        })).reset_index().rename(columns={"_date": "date"})
        ax.plot(pd.to_datetime(g.date), g.u_rmse, lw=1.8, label="u RMSE")
        ax.plot(pd.to_datetime(g.date), g.v_rmse, lw=1.8, label="v RMSE")
        ax.plot(pd.to_datetime(g.date), g.vec_mae, lw=1.8, label="vector MAE")
        ax.set_title(f"{year} chronological test: Aug 19 - Sep 30")
        ax.set_ylabel("error (m/s)")
        ax.grid(alpha=0.25, ls=":")
        ax.legend(frameon=False)
    fig.suptitle("Chronological split test errors by date", fontsize=15, fontweight="bold")
    p1 = os.path.join(args.outdir, "time_split_error_by_date.png")
    fig.savefig(p1, dpi=260, bbox_inches="tight"); plt.close(fig); print("[saved]", p1)

    summary_path = os.path.join("outputs", "B3_time", "time_split_summary.csv")
    if os.path.exists(summary_path):
        s = pd.read_csv(summary_path)
        years = s[s["model"] != "all"]["model"].astype(str).tolist()
        fig, ax = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
        x = np.arange(len(years)); width = 0.35
        random_r2u, random_r2v, time_r2u, time_r2v = [], [], [], []
        for y in years:
            try:
                with open(os.path.join("outputs", "B3", y, "exp_15", "physics_consistency.json"), "r", encoding="utf-8") as fh:
                    r = json.load(fh)
                random_r2u.append(r["R2_u"]); random_r2v.append(r["R2_v"])
            except Exception:
                random_r2u.append(np.nan); random_r2v.append(np.nan)
            rr = s[s["model"].astype(str) == y].iloc[0]
            time_r2u.append(rr["R2_u"]); time_r2v.append(rr["R2_v"])
        ax.bar(x - 1.5*width, random_r2u, width, label="random split R2_u", color="#8da0cb")
        ax.bar(x - 0.5*width, time_r2u, width, label="time split R2_u", color="#1f77b4")
        ax.bar(x + 0.5*width, random_r2v, width, label="random split R2_v", color="#fc8d62")
        ax.bar(x + 1.5*width, time_r2v, width, label="time split R2_v", color="#d95f02")
        ax.set_xticks(x, years)
        ax.set_ylim(0, 1.02)
        ax.set_ylabel("R²")
        ax.set_title("Random split vs chronological split")
        ax.grid(axis="y", alpha=0.25, ls=":")
        ax.legend(ncol=2, frameon=False)
        p2 = os.path.join(args.outdir, "random_vs_time_split_r2.png")
        fig.savefig(p2, dpi=260, bbox_inches="tight"); plt.close(fig); print("[saved]", p2)


if __name__ == "__main__":
    main()
