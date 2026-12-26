#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_time_ablation.py —— 时间切分下 full / flat / no_rotation / data-only 对照。

输出：outputs/paper_time/ablation/
  summary.csv
  fig_time_ablation_r2.png
  fig_time_lead_r2.png
  fig_time_ablation_rel.png
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from core.config import ModelConfig
from core.data_loader import load_csv_data_from_df
from core.compute_approximate_velocity import compute_velocity
from core.paper_physics import PaperPhysicsModel

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BASE = os.path.join(ROOT, "outputs", "paper_time")
TRAIN = os.path.join(ROOT, "data", "Mediterranean", "2023_k800_time", "processed_data_mean_train.csv")
TEST = os.path.join(ROOT, "data", "Mediterranean", "2023_k800_time", "processed_data_mean_test.csv")
OUT = os.path.join(BASE, "ablation")
os.makedirs(OUT, exist_ok=True)

RUNS = {
    "Full": "full_seasonal_s42",
    "Flat (g=0)": "flat_seasonal_s42",
    "No rotation": "no_rotation_seasonal_s42",
    "Data-only": "data_only_seasonal_s42",
}
COLORS = {"Full": "tab:blue", "Flat (g=0)": "tab:orange",
          "No rotation": "tab:green", "Data-only": "tab:gray"}

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
                     "legend.fontsize": 9, "savefig.dpi": 300, "savefig.bbox": "tight"})


def load_predict(name):
    run = os.path.join(BASE, RUNS[name])
    cfg = json.load(open(os.path.join(run, "run_config.json"), encoding="utf-8"))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    train_df = pd.read_csv(TRAIN)
    _, _, _, _, _, _, scaler, _ = load_csv_data_from_df(
        train_df, device=device, fit_scaler=True, seasonal_time=cfg["seasonal_time"])
    mc = ModelConfig(Ro=0.024, omega_0=cfg["omega0"], use_scaler=True, scaler_mgr=scaler,
                     depth_scaler=scaler.depth_scaler, velocity_scale=1.0, grad_clip=10.0,
                     b0_mode=cfg["b0_mode"], hidden_width=cfg["width"], hidden_layers=cfg["layers"],
                     seasonal_time=cfg["seasonal_time"], seasonal_raw_time=cfg["seasonal_raw_time"])
    model = PaperPhysicsModel(mc).to(device)
    model.load_state_dict(torch.load(os.path.join(run, "model_final.pt"), map_location=device, weights_only=True))
    model.eval()
    test_df = pd.read_csv(TEST)
    t, x, y, z, u, v, _, orig = load_csv_data_from_df(
        test_df, device=device, scaler_mgr=scaler, fit_scaler=False, seasonal_time=cfg["seasonal_time"])
    with torch.no_grad():
        up, vp, *_ = compute_velocity(model, x, y, z, t)
    orig = orig.copy()
    orig["u_pred"] = up.cpu().numpy().ravel()
    orig["v_pred"] = vp.cpu().numpy().ravel()
    orig["u_true"] = u.cpu().numpy().ravel()
    orig["v_true"] = v.cpu().numpy().ravel()
    orig["date"] = pd.to_datetime(orig["date"])
    return model, orig


def metrics(orig):
    out = {}
    for c in ("u", "v"):
        y, p = orig[f"{c}_true"].values, orig[f"{c}_pred"].values
        out[f"r2_{c}"] = 1 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2)
        out[f"mae_{c}"] = np.mean(np.abs(p - y))
        out[f"slope_{c}"] = np.polyfit(y, p, 1)[0]
        out[f"std_ratio_{c}"] = np.std(p) / np.std(y)
    return out


def daily(orig):
    rows = []
    for date, g in orig.groupby("date"):
        row = {"date": date, "lead": (date - pd.Timestamp("2023-09-11")).days}
        for c in ("u", "v"):
            y, p = g[f"{c}_true"].values, g[f"{c}_pred"].values
            row[f"r2_{c}"] = 1 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    preds, dailies, rows = {}, {}, []
    for name in RUNS:
        model, orig = load_predict(name)
        m = metrics(orig)
        d = daily(orig)
        preds[name] = orig
        dailies[name] = d
        rows.append({"model": name, **m, "mean_r2": 0.5 * (m["r2_u"] + m["r2_v"])})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "summary.csv"), index=False, encoding="utf-8-sig")
    print(df.round(4).to_string(index=False))

    # R2 bars
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(len(df)); w = 0.36
    axes[0].bar(x - w / 2, df["r2_u"], w, label="R² u", color="tab:blue")
    axes[0].bar(x + w / 2, df["r2_v"], w, label="R² v", color="tab:cyan")
    axes[0].set_xticks(x); axes[0].set_xticklabels(df["model"], rotation=15)
    axes[0].set_ylabel("R²"); axes[0].set_title("(a) Time-split accuracy"); axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25); axes[0].axhline(0, color="k", lw=0.8)
    for i, row in df.iterrows():
        for off, key in [(-w / 2, "r2_u"), (w / 2, "r2_v")]:
            axes[0].text(i + off, row[key], f"{row[key]:.2f}", ha="center", va="bottom", fontsize=8)
    axes[1].bar(x - w / 2, df["mae_u"], w, label="MAE u", color="tab:red")
    axes[1].bar(x + w / 2, df["mae_v"], w, label="MAE v", color="tab:purple")
    axes[1].set_xticks(x); axes[1].set_xticklabels(df["model"], rotation=15)
    axes[1].set_ylabel("MAE (m/s)"); axes[1].set_title("(b) Time-split MAE"); axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Time-split ablation (2023-09-11 – 09-30)", y=1.02)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_time_ablation_r2.png")); plt.close(fig)

    # lead-time R2
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for name in RUNS:
        d = dailies[name]
        for ax, c in zip(axes, ("u", "v")):
            ax.plot(d["lead"], d[f"r2_{c}"], marker="o", ms=3, lw=1.5, color=COLORS[name], label=name)
    for ax, c in zip(axes, ("u", "v")):
        ax.axhline(0, color="k", ls="--", lw=0.8)
        ax.set_xlabel("Lead time (days)")
        ax.set_ylabel("Daily R²")
        ax.set_title(f"({c}) {'u' if c == 'u' else 'v'} velocity")
        ax.grid(alpha=0.25)
    axes[0].legend()
    fig.suptitle("Time-split R² decay over the 20-day forecast window", y=1.02)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_time_lead_r2.png")); plt.close(fig)

    # rel imbalance bars
    rel = []
    for name in RUNS:
        m = json.load(open(os.path.join(BASE, RUNS[name], "metrics.json"), encoding="utf-8"))
        d = m["diagnostics"]
        rel.append({"model": name, "rel_u": d["rel_imbalance_u"], "rel_v": d["rel_imbalance_v"],
                    "rel_cont": d["rel_imbalance_cont"]})
    rdf = pd.DataFrame(rel)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(rdf)); w = 0.26
    ax.bar(x - w, rdf["rel_u"], w, label="u", color="tab:red")
    ax.bar(x, rdf["rel_v"], w, label="v", color="tab:purple")
    ax.bar(x + w, rdf["rel_cont"], w, label="continuity", color="tab:brown")
    ax.set_xticks(x); ax.set_xticklabels(rdf["model"], rotation=15)
    ax.set_ylabel("Relative imbalance"); ax.set_title("Time-split PDE consistency")
    ax.legend(); ax.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_time_ablation_rel.png")); plt.close(fig)
    print("saved:", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
