#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_paper_time_figures.py —— 时间切分（90/10）strict Eq.(1) 训练结果图。

输出：outputs/paper_time/figures/
  fig_time_loss.png
  fig_time_uv.png
  fig_time_daily_r2.png
  fig_time_ro_c0.png
  time_candidates_contact_sheet.png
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
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from core.config import ModelConfig
from core.data_loader import load_csv_data_from_df
from core.compute_approximate_velocity import compute_velocity
from core.paper_physics import PaperPhysicsModel

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RUN = os.path.join(ROOT, "outputs", "paper_time", "full_seasonal_s42")
TRAIN = os.path.join(ROOT, "data", "Mediterranean", "2023_k800_time", "processed_data_mean_train.csv")
TEST = os.path.join(ROOT, "data", "Mediterranean", "2023_k800_time", "processed_data_mean_test.csv")
OUT = os.path.join(ROOT, "outputs", "paper_time", "figures")

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
                     "legend.fontsize": 9, "savefig.dpi": 300, "savefig.bbox": "tight"})


def load():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = json.load(open(os.path.join(RUN, "run_config.json"), encoding="utf-8"))
    train_df = pd.read_csv(TRAIN)
    _, _, _, _, _, _, scaler, _ = load_csv_data_from_df(
        train_df, device=device, fit_scaler=True, seasonal_time=cfg["seasonal_time"])
    mc = ModelConfig(
        Ro=0.024, omega_0=cfg["omega0"], use_scaler=True, scaler_mgr=scaler,
        depth_scaler=scaler.depth_scaler, velocity_scale=1.0, grad_clip=10.0,
        b0_mode=cfg["b0_mode"], hidden_width=cfg["width"], hidden_layers=cfg["layers"],
        seasonal_time=cfg["seasonal_time"], seasonal_raw_time=cfg["seasonal_raw_time"],
    )
    model = PaperPhysicsModel(mc).to(device)
    model.load_state_dict(torch.load(os.path.join(RUN, "model_final.pt"), map_location=device, weights_only=True))
    model.eval()
    test_df = pd.read_csv(TEST)
    t, x, y, z, u, v, _, orig = load_csv_data_from_df(
        test_df, device=device, scaler_mgr=scaler, fit_scaler=False, seasonal_time=cfg["seasonal_time"])
    return model, scaler, t, x, y, z, u, v, orig


def predict(model, t, x, y, z):
    with torch.no_grad():
        up, vp, *_ = compute_velocity(model, x, y, z, t)
        z0 = model.forward(t, x, y, z)[:, 9:10]
    return up.cpu().numpy().ravel(), vp.cpu().numpy().ravel(), z0.cpu().numpy().ravel()


def figs(model, scaler, t, x, y, z, u, v, orig, up, vp):
    os.makedirs(OUT, exist_ok=True)
    u_np, v_np = u.cpu().numpy().ravel(), v.cpu().numpy().ravel()

    # 1. loss
    df = pd.read_csv(os.path.join(RUN, "loss_history.csv"))
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, (col, lab, logy) in zip(axes.ravel(), [
        ("Lval", "Data loss $L_{val}$", True), ("Ldir", "Direction loss $L_{dir}$", False),
        ("LPDE", "PDE residual $L_{PDE}$", True), ("Lgeo", "Geometric loss $L_{geo}$", True)]):
        ax.plot(df["epoch"], df[col], color="tab:blue", lw=1.8)
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel("Epoch"); ax.set_ylabel(lab); ax.grid(alpha=0.25)
    fig.suptitle("Time-split training dynamics (strict Eq.1, 90/10, seed 42)", y=1.02)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_time_loss.png")); plt.close(fig)

    # 2. uv scatter
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 8.5))
    for name, yt, yp, axs, axh in [("u", u_np, up, axes[0, 0], axes[1, 0]),
                                  ("v", v_np, vp, axes[0, 1], axes[1, 1])]:
        axs.scatter(yt, yp, s=4, alpha=0.25, color="tab:blue", edgecolors="none")
        lim = [min(yt.min(), yp.min()), max(yt.max(), yp.max())]
        axs.plot(lim, lim, "k--", lw=0.8)
        r2 = 1 - np.sum((yp - yt) ** 2) / np.sum((yt - yt.mean()) ** 2)
        axs.set_xlabel(f"Observed {name} (m/s)"); axs.set_ylabel(f"Predicted {name} (m/s)")
        axs.set_title(f"{name}: R²={r2:.3f}, MAE={np.mean(np.abs(yp-yt)):.4f} m/s")
        axs.grid(alpha=0.25)
        axh.hist(yp - yt, bins=60, color="tab:gray", alpha=0.85)
        axh.axvline(0, color="k", ls="--", lw=0.8)
        axh.set_xlabel(f"{name}_pred − {name}_obs (m/s)"); axh.set_ylabel("Count")
        axh.set_title(f"{name}: error histogram (std={np.std(yp-yt):.4f})")
        axh.grid(alpha=0.25)
    fig.suptitle("Time-split test (2023-09-11 – 09-30): strict Eq.1 prediction", y=1.0)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_time_uv.png")); plt.close(fig)

    # 3. daily R2/bias
    d = orig.copy(); d["u_pred"] = up; d["v_pred"] = vp
    d["u_true"] = u_np; d["v_true"] = v_np
    d["date"] = pd.to_datetime(d["date"])
    daily = []
    for date, g in d.groupby("date"):
        row = {"date": date}
        for c in ("u", "v"):
            yt, yp = g[f"{c}_true"], g[f"{c}_pred"]
            row[f"{c}_r2"] = 1 - np.sum((yp - yt) ** 2) / np.sum((yt - yt.mean()) ** 2)
            row[f"{c}_bias"] = np.mean(yp - yt)
        daily.append(row)
    dd = pd.DataFrame(daily)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for c, color in [("u", "tab:blue"), ("v", "tab:red")]:
        axes[0].plot(dd["date"], dd[f"{c}_r2"], marker="o", ms=3, color=color, label=f"R² {c}")
        axes[1].plot(dd["date"], dd[f"{c}_bias"], marker="o", ms=3, color=color, label=f"bias {c}")
    axes[0].axhline(0, color="k", ls="--", lw=0.8); axes[0].axhline(0.75, color="g", ls=":", lw=1)
    axes[0].set_ylabel("Daily R²"); axes[0].set_title("(a) Daily R²"); axes[0].legend(); axes[0].grid(alpha=0.25)
    axes[1].axhline(0, color="k", ls="--", lw=0.8)
    axes[1].set_ylabel("Daily bias (m/s)"); axes[1].set_title("(b) Daily bias"); axes[1].legend(); axes[1].grid(alpha=0.25)
    fig.suptitle("Time-split drift over the 20-day forecast window", y=1.02)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_time_daily_r2.png")); plt.close(fig)

    # 4. Ro / c0
    fig, ax1 = plt.subplots(figsize=(8, 4.2))
    ax1.plot(df["epoch"], df["Ro"], color="tab:red", lw=2, label="Ro")
    ax1.axhline(0.06, color="tab:red", ls=":", lw=1, label="paper Ro≈0.0606")
    ax1.axhline(0.5, color="tab:red", ls="--", lw=0.8, alpha=0.6)
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Ro", color="tab:red"); ax1.grid(alpha=0.25)
    ax2 = ax1.twinx(); ax2.plot(df["epoch"], df["c0"], color="tab:blue", lw=2, label="c0")
    ax2.set_ylabel("c0", color="tab:blue")
    l1, n1 = ax1.get_legend_handles_labels(); l2, n2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, n1 + n2, loc="center right")
    ax1.set_title("Time split: Ro still reaches the clamp (0.5)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_time_ro_c0.png")); plt.close(fig)

    # contact sheet
    paths = [os.path.join(OUT, n) for n in ("fig_time_loss.png", "fig_time_uv.png",
                                            "fig_time_daily_r2.png", "fig_time_ro_c0.png")]
    imgs = [Image.open(p).convert("RGB") for p in paths]
    target_w = 900
    imgs = [im.resize((target_w, int(im.height * target_w / im.width)), Image.LANCZOS) for im in imgs]
    gap = 24; cols = 2; rows = 2
    rowh = [max(imgs[r * cols + c].height for c in range(cols) if r * cols + c < len(imgs)) for r in range(rows)]
    sheet = Image.new("RGB", (cols * target_w + (cols + 1) * gap, sum(rowh) + (rows + 1) * gap), "white")
    y = gap
    for r in range(rows):
        x = gap
        for c in range(cols):
            i = r * cols + c
            if i < len(imgs):
                sheet.paste(imgs[i], (x, y))
            x += target_w + gap
        y += rowh[r] + gap
    sheet.save(os.path.join(OUT, "time_candidates_contact_sheet.png"))

    # metrics text
    def r2(yt, yp):
        return 1 - np.sum((yp - yt) ** 2) / np.sum((yt - yt.mean()) ** 2)
    lines = ["Time-split (2023-09-11..09-30) strict Eq.1, 3000 epochs",
             f"R2_u={r2(u_np, up):.4f}  R2_v={r2(v_np, vp):.4f}",
             f"MAE_u={np.mean(np.abs(up-u_np)):.4f}  MAE_v={np.mean(np.abs(vp-v_np)):.4f}",
             f"slope_u={np.polyfit(u_np,up,1)[0]:.3f}  slope_v={np.polyfit(v_np,vp,1)[0]:.3f}",
             f"std_ratio_u={np.std(up)/np.std(u_np):.3f}  std_ratio_v={np.std(vp)/np.std(v_np):.3f}"]
    open(os.path.join(OUT, "metrics.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return paths + [os.path.join(OUT, "time_candidates_contact_sheet.png")]


def main():
    model, scaler, t, x, y, z, u, v, orig = load()
    up, vp, z0 = predict(model, t, x, y, z)
    paths = figs(model, scaler, t, x, y, z, u, v, orig, up, vp)
    print("saved:")
    for p in paths:
        print(" ", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
