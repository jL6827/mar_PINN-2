#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_paper_figures.py —— 从 paper_ablation 的成功运行生成论文候选图。

输出目录：outputs/paper_figures/
  fig1_training_dynamics.png
  fig2_ablation_free_ro.png
  fig3_ro_c0.png
  fig4_uv_scatter.png
  fig5_g_alignment.png
  fig6_Z0_map.png
  paper_candidates_contact_sheet.png
  CAPTIONS.md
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
ABL = os.path.join(ROOT, "outputs", "paper_ablation")
OUT = os.path.join(ROOT, "outputs", "paper_figures")
TRAIN = os.path.join(ROOT, "data", "processed_data_mean_train.csv")
TEST = os.path.join(ROOT, "data", "processed_data_mean_test.csv")

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def load_model(run_dir: str, device):
    with open(os.path.join(run_dir, "run_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    train_df = pd.read_csv(TRAIN)
    _, _, _, _, _, _, scaler, _ = load_csv_data_from_df(train_df, device=device, fit_scaler=True, seasonal_time=False)
    mc = ModelConfig(
        Ro=0.024, omega_0=cfg["omega0"], use_scaler=True, scaler_mgr=scaler,
        depth_scaler=scaler.depth_scaler, velocity_scale=1.0, grad_clip=10.0,
        b0_mode=cfg["b0_mode"], hidden_width=cfg["width"], hidden_layers=cfg["layers"],
        seasonal_time=False,
    )
    model = PaperPhysicsModel(mc).to(device)
    sd = torch.load(os.path.join(run_dir, "model_final.pt"), map_location=device, weights_only=True)
    model.load_state_dict(sd)
    model.eval()
    test_df = pd.read_csv(TEST)
    t, x, y, z, u, v, _, orig = load_csv_data_from_df(
        test_df, device=device, scaler_mgr=scaler, fit_scaler=False, seasonal_time=False)
    return model, scaler, t, x, y, z, u, v, orig, cfg


def predict(model, t, x, y, z):
    with torch.no_grad():
        up, vp, *_ = compute_velocity(model, x, y, z, t)
        z0 = model.forward(t, x, y, z)[:, 9:10]
    return up.detach().cpu().numpy().ravel(), vp.detach().cpu().numpy().ravel(), z0.detach().cpu().numpy().ravel()


def r2(y, p):
    return 1.0 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2)


def fig_training_dynamics():
    df = pd.read_csv(os.path.join(ABL, "full_s42", "loss_history.csv"))
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    items = [
        ("Lval", "Data loss $L_{val}$", True),
        ("Ldir", "Direction loss $L_{dir}$", False),
        ("LPDE", "PDE residual $L_{PDE}$", True),
        ("Lgeo", "Geometric loss $L_{geo}$", True),
    ]
    for ax, (col, label, logy) in zip(axes.ravel(), items):
        ax.plot(df["epoch"], df[col], color="tab:blue", lw=1.8)
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
    fig.suptitle("TBL-Net training dynamics (full equation, seed 42)", y=1.02)
    fig.tight_layout()
    path = os.path.join(OUT, "fig1_training_dynamics.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def _bar_panel(ax, df, metric, ylabel, title):
    labels = df["label"].tolist()
    vals = df[metric].values
    colors = ["tab:blue", "tab:orange", "tab:green"][:len(labels)]
    bars = ax.bar(labels, vals, color=colors, width=0.6)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)


def fig_ablation():
    s = pd.read_csv(os.path.join(ABL, "summary.csv"))
    # 只取正式 3000 轮运行，排除 _probe_full 和 Lbc 敏感性
    free = s[(s["run"].isin(["full_s42", "flat_s42", "no_rotation_s42"]))].copy()
    free["label"] = free["variant"].map({"full": "Full", "flat": "Flat (g=0)", "no_rotation": "No rotation"})
    free = free.set_index("variant").loc[["full", "flat", "no_rotation"]].reset_index()

    fixed = s[(s["run"].isin(["full_ro006", "flat_ro006", "no_rotation_ro006"]))].copy()
    fixed["label"] = fixed["variant"].map({"full": "Full", "flat": "Flat (g=0)", "no_rotation": "No rotation"})
    fixed = fixed.set_index("variant").loc[["full", "flat", "no_rotation"]].reset_index()

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    w = 0.36
    x = np.arange(3)

    def r2_panel(ax, df, title):
        ax.bar(x - w / 2, df["r2_u"], w, label="R² u", color="tab:blue")
        ax.bar(x + w / 2, df["r2_v"], w, label="R² v", color="tab:cyan")
        ax.set_xticks(x); ax.set_xticklabels(df["label"])
        ax.set_ylabel("R²"); ax.set_title(title)
        ax.set_ylim(0.78, 0.94); ax.legend(loc="lower right"); ax.grid(axis="y", alpha=0.25)

    def rel_panel(ax, df, title):
        ax.bar(x - w, df["rel_u"], w, label="u", color="tab:red")
        ax.bar(x, df["rel_v"], w, label="v", color="tab:purple")
        ax.bar(x + w, df["rel_cont"], w, label="continuity", color="tab:brown")
        ax.set_xticks(x); ax.set_xticklabels(df["label"])
        ax.set_ylabel("Relative imbalance"); ax.set_title(title)
        ax.set_ylim(0, 0.19); ax.legend(); ax.grid(axis="y", alpha=0.25)

    r2_panel(axes[0, 0], free, "(a) Accuracy, Ro learned (reaches 0.5)")
    rel_panel(axes[0, 1], free, "(b) PDE consistency, Ro learned")
    r2_panel(axes[1, 0], fixed, "(c) Accuracy, Ro fixed at 0.06")
    rel_panel(axes[1, 1], fixed, "(d) PDE consistency, Ro fixed at 0.06")

    fig.suptitle("Ablation: geometry (g) and rotation (E₁) terms", y=1.01)
    fig.tight_layout()
    path = os.path.join(OUT, "fig2_ablation_free_ro.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_ro_c0():
    df = pd.read_csv(os.path.join(ABL, "full_s42", "loss_history.csv"))
    fig, ax1 = plt.subplots(figsize=(8, 4.2))
    ax1.plot(df["epoch"], df["Ro"], color="tab:red", lw=2, label="Ro (learned)")
    ax1.axhline(0.06, color="tab:red", ls=":", lw=1, label="paper Ro≈0.0606")
    ax1.axhline(0.5, color="tab:red", ls="--", lw=0.8, alpha=0.6, label="clamp upper bound 0.5")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Ro", color="tab:red")
    ax1.tick_params(axis="y", labelcolor="tab:red")
    ax1.grid(alpha=0.25)
    ax2 = ax1.twinx()
    ax2.plot(df["epoch"], df["c0"], color="tab:blue", lw=2, label="c0 (learned)")
    ax2.set_ylabel("c0", color="tab:blue")
    ax2.tick_params(axis="y", labelcolor="tab:blue")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right")
    ax1.set_title("Parameter evolution: Ro reaches the clamp, c0≈0.57")
    fig.tight_layout()
    path = os.path.join(OUT, "fig3_ro_c0.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_uv_scatter(up, vp, ut, vt):
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 8.5))
    pairs = [("u", ut, up, axes[0, 0], axes[1, 0]), ("v", vt, vp, axes[0, 1], axes[1, 1])]
    for name, y, p, axs, axh in pairs:
        axs.scatter(y, p, s=4, alpha=0.25, color="tab:blue", edgecolors="none")
        lim = [min(y.min(), p.min()), max(y.max(), p.max())]
        axs.plot(lim, lim, "k--", lw=0.8)
        axs.set_xlabel(f"Observed {name} (m/s)"); axs.set_ylabel(f"Predicted {name} (m/s)")
        axs.set_title(f"{name}: R²={r2(y, p):.3f}, MAE={np.mean(np.abs(p-y)):.4f} m/s")
        axs.grid(alpha=0.25)
        axh.hist(p - y, bins=60, color="tab:gray", alpha=0.85)
        axh.axvline(0, color="k", ls="--", lw=0.8)
        axh.set_xlabel(f"{name}_pred − {name}_obs (m/s)"); axh.set_ylabel("Count")
        axh.set_title(f"{name}: error histogram (std={np.std(p-y):.4f})")
        axh.grid(alpha=0.25)
    fig.suptitle("Reconstruction on the 20% random test set (full equation)", y=1.0)
    fig.tight_layout()
    path = os.path.join(OUT, "fig4_uv_scatter.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_g_alignment(model, t, x, y, z):
    res = model.paper_residual(x, y, z, t, variant="full")
    g1, g2 = res["g1"].detach(), res["g2"].detach()
    zx, zy = res["Z0_x"].detach(), res["Z0_y"].detach()
    cos = ((g1 * zx + g2 * zy) / (torch.sqrt(g1 ** 2 + g2 ** 2 + 1e-8)
                                  * torch.sqrt(zx ** 2 + zy ** 2 + 1e-8))).cpu().numpy().ravel()
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.hist(cos, bins=50, color="tab:green", alpha=0.85)
    ax.axvline(np.mean(cos), color="k", ls="--", lw=1, label=f"mean={np.mean(cos):.3f}")
    ax.set_xlabel(r"$\hat{g}\cdot\hat{\nabla}Z_0$")
    ax.set_ylabel("Count")
    ax.set_title("Geometric alignment on test set (constrained by $L_{geo}$)")
    ax.legend(); ax.grid(alpha=0.25)
    fig.tight_layout()
    path = os.path.join(OUT, "fig5_g_alignment.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_z0_map(z0_depth, orig):
    df = orig.copy()
    df["Z0_depth"] = z0_depth
    # one point per segment (mean over test days)
    seg = df.groupby(["latitude", "longitude"], as_index=False)["Z0_depth"].mean()
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sc = ax.scatter(seg["longitude"], seg["latitude"], c=seg["Z0_depth"], s=38, cmap="viridis")
    ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
    ax.set_title("Predicted thermocline depth $Z_0$ (test segments)")
    ax.set_aspect("equal"); ax.grid(alpha=0.25)
    cb = fig.colorbar(sc, ax=ax); cb.set_label("Z0 (m)")
    fig.tight_layout()
    path = os.path.join(OUT, "fig6_Z0_map.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_loss_ablation():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    styles = [("full", "Full", "tab:blue"), ("flat", "Flat (g=0)", "tab:orange"),
              ("no_rotation", "No rotation", "tab:green")]
    for variant, label, color in styles:
        df = pd.read_csv(os.path.join(ABL, f"{variant}_s42", "loss_history.csv"))
        axes[0].plot(df["epoch"], df["LPDE"], label=label, color=color, lw=1.8)
        axes[1].plot(df["epoch"], df["Ldir"], label=label, color=color, lw=1.8)
    axes[0].set_yscale("log"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("$L_{PDE}$")
    axes[0].set_title("(a) PDE residual"); axes[0].grid(alpha=0.25); axes[0].legend()
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("$L_{dir}$")
    axes[1].set_title("(b) Direction loss"); axes[1].grid(alpha=0.25); axes[1].legend()
    fig.suptitle("Training losses across ablation variants (Ro learned)", y=1.02)
    fig.tight_layout()
    path = os.path.join(OUT, "fig7_loss_ablation.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def contact_sheet(paths):
    imgs = [Image.open(p).convert("RGB") for p in paths]
    target_w = 900
    resized = []
    for im in imgs:
        h = int(im.height * target_w / im.width)
        resized.append(im.resize((target_w, h), Image.LANCZOS))
    cols, gap = 2, 24
    rows = (len(resized) + cols - 1) // cols
    col_w = target_w
    row_h = [max(im.height for im in resized[r * cols:(r + 1) * cols]) for r in range(rows)]
    W = cols * col_w + (cols + 1) * gap
    H = sum(row_h) + (rows + 1) * gap
    sheet = Image.new("RGB", (W, H), "white")
    y = gap
    for r in range(rows):
        x = gap
        for c in range(cols):
            idx = r * cols + c
            if idx >= len(resized):
                break
            sheet.paste(resized[idx], (x, y))
            x += col_w + gap
        y += row_h[r] + gap
    path = os.path.join(OUT, "paper_candidates_contact_sheet.png")
    sheet.save(path)
    return path


def main():
    os.makedirs(OUT, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, scaler, t, x, y, z, u, v, orig, cfg = load_model(os.path.join(ABL, "full_s42"), device)
    up, vp, z0 = predict(model, t, x, y, z)
    z0_depth = scaler.inverse_transform_depth(z0.reshape(-1, 1)).ravel()
    u_np, v_np = u.detach().cpu().numpy().ravel(), v.detach().cpu().numpy().ravel()

    paths = [
        fig_training_dynamics(),
        fig_ablation(),
        fig_ro_c0(),
        fig_uv_scatter(up, vp, u_np, v_np),
        fig_g_alignment(model, t, x, y, z),
        fig_z0_map(z0_depth, orig),
    ]
    loss_ablation = fig_loss_ablation()
    sheet = contact_sheet(paths)
    print("saved:")
    for p in paths + [loss_ablation, sheet]:
        print(" ", p)
    print("R2 u/v:", round(r2(u_np, up), 4), round(r2(v_np, vp), 4))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
