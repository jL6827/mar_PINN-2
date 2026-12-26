#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_pilot.py —— 短程试跑（不保存最终模型），用于损失权重搜索与收敛轮数估计。

特点：
  - 从训练 CSV 再切 10% 作验证集（不污染最终 test）
  - 固定权重（不做 epoch>=3000 的动态调度），其余训练逻辑与 train.py 一致
  - 每 eval_every 轮记录验证集 MAE / RMSE / R² / 方向误差
  - 只保存 CSV/JSON 指标，不保存模型与预测大文件

用法示例：
  python scripts/training/train_pilot.py --name W0 --epochs 800 `
    --weights '{"data":400,"dir":1,"phys":12,"cont":5,"geo":0.2,"act":1}' `
    --loss-mode tail --tail-alpha 1.0 --b0-mode field --lr-decay cosine
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from core.compute_approximate_velocity import compute_velocity
from core.compute_physics_residual import compute_residuals
from core.config import ModelConfig
from core.data_loader import load_csv_data_from_df
from core.losses import activation_loss, direction_loss, value_loss
from core.physics_model import EnhancedPhysicsInformedThermocline
from core.physics_residual import geometric_constraint
from core.utils import LossManager, prepare_inputs


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train", default=os.path.join("data", "Mediterranean", "2023_k600", "processed_data_mean_train.csv"))
    p.add_argument("--name", required=True, help="试跑名称，用于输出目录")
    p.add_argument("--output-root", default=os.path.join("outputs", "weight_search"))
    p.add_argument("--epochs", type=int, default=800)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--split-seed", type=int, default=123)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--weights", default="{}",
                   help='JSON，例如 {"data":400,"dir":1,"phys":12,"cont":5,"geo":0.2,"act":1}')
    p.add_argument("--data-weight", type=float, default=None)
    p.add_argument("--dir-weight", type=float, default=None)
    p.add_argument("--phys-weight", type=float, default=None)
    p.add_argument("--cont-weight", type=float, default=None)
    p.add_argument("--geo-weight", type=float, default=None)
    p.add_argument("--act-weight", type=float, default=None)
    p.add_argument("--loss-mode", choices=["baseline", "uniform", "tail"], default="tail")
    p.add_argument("--tail-alpha", type=float, default=1.0)
    p.add_argument("--b0-mode", choices=["field", "affine", "const"], default="field")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--ro-lr", type=float, default=5e-4)
    p.add_argument("--omega0", type=float, default=30.0)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--lr-decay", choices=["none", "cosine"], default="cosine")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    out_dir = os.path.join(args.output_root, args.name)
    os.makedirs(out_dir, exist_ok=True)

    weights = json.loads(args.weights)
    for key, val in (("data", args.data_weight), ("dir", args.dir_weight), ("phys", args.phys_weight),
                     ("cont", args.cont_weight), ("geo", args.geo_weight), ("act", args.act_weight)):
        if val is not None:
            weights[key] = val
    for key in ("data", "dir", "phys", "cont", "geo", "act"):
        weights.setdefault(key, 0.0)

    df = pd.read_csv(args.train)
    tr_df, val_df = train_test_split(df, test_size=args.val_frac, random_state=args.split_seed, shuffle=True)
    tr_df = tr_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    t, x, y, z, u_true, v_true, scaler_mgr, _ = load_csv_data_from_df(tr_df, device=device, fit_scaler=True)
    t_val, x_val, y_val, z_val, u_val, v_val, _, _ = load_csv_data_from_df(
        val_df, device=device, scaler_mgr=scaler_mgr, fit_scaler=False
    )

    config = ModelConfig(
        Ro=0.024, omega_0=args.omega0, use_scaler=True, scaler_mgr=scaler_mgr,
        depth_scaler=scaler_mgr.depth_scaler, velocity_scale=1.0, grad_clip=10.0,
        b0_mode=args.b0_mode, hidden_width=args.width, hidden_layers=args.layers,
    )
    model = EnhancedPhysicsInformedThermocline(config).to(device)

    ro_params = [p for n, p in model.named_parameters() if n == "Ro"]
    other_params = [p for n, p in model.named_parameters() if n != "Ro"]
    optimizer = torch.optim.Adam([
        {"params": other_params, "lr": args.lr},
        {"params": ro_params, "lr": args.ro_lr},
    ])
    loss_manager = LossManager(weights)

    def get_ro_weight(epoch: int) -> float:
        if epoch < 3000:
            return 0.5 * (1 - 0.5 * epoch / 3000)
        if epoch < 6000:
            return 0.25 * (1 - 0.6 * (epoch - 3000) / 3000)
        return 0.1

    def update_ro_lr(epoch: int) -> None:
        scale = max(0.1, get_ro_weight(epoch) / 0.5)
        for pg in optimizer.param_groups:
            if len(pg["params"]) == 1 and pg["params"][0] is model.Ro:
                pg["lr"] = args.ro_lr * scale
                break

    @torch.no_grad()
    def evaluate(epoch: int) -> dict:
        was_training = model.training
        model.eval()
        up, vp, *_ = compute_velocity(model, x_val, y_val, z_val, t_val)
        u_err = up - u_val
        v_err = vp - v_val
        ss_u = torch.sum((u_val - u_val.mean()) ** 2)
        ss_v = torch.sum((v_val - v_val.mean()) ** 2)
        r2_u = 1.0 - torch.sum(u_err ** 2) / (ss_u + 1e-12)
        r2_v = 1.0 - torch.sum(v_err ** 2) / (ss_v + 1e-12)
        true_mag = torch.sqrt(u_val ** 2 + v_val ** 2)
        mask = true_mag > 0.005
        if mask.any():
            pred_angle = torch.atan2(vp, up)
            true_angle = torch.atan2(v_val, u_val)
            diff = torch.abs(pred_angle - true_angle)
            diff = torch.minimum(diff, 2 * math.pi - diff)
            dir_mae = float(diff[mask].mean().item())
        else:
            dir_mae = float("nan")
        row = {
            "epoch": int(epoch),
            "mae_u": float(u_err.abs().mean().item()),
            "mae_v": float(v_err.abs().mean().item()),
            "mae_vec": float(0.5 * (u_err.abs().mean().item() + v_err.abs().mean().item())),
            "rmse_u": float(torch.sqrt(torch.mean(u_err ** 2)).item()),
            "rmse_v": float(torch.sqrt(torch.mean(v_err ** 2)).item()),
            "r2_u": float(r2_u.item()),
            "r2_v": float(r2_v.item()),
            "dir_mae_deg": float(dir_mae * 180.0 / math.pi),
        }
        if was_training:
            model.train()
        return row

    loss_rows, val_rows = [], []
    t_start = time.time()
    for epoch in range(args.epochs):
        update_ro_lr(epoch)
        if args.lr_decay == "cosine":
            m = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * epoch / max(1, args.epochs - 1)))
            for pg in optimizer.param_groups:
                if len(pg["params"]) == 1 and pg["params"][0] is model.Ro:
                    pg["lr"] = args.ro_lr * m * max(0.1, get_ro_weight(epoch) / 0.5)
                else:
                    pg["lr"] = args.lr * m

        optimizer.zero_grad()
        x, y, z, t = prepare_inputs(x, y, z, t)
        (u_pred, v_pred, u_bar, v_bar, theta, eta, Z0,
         P, g1, g2, h1, h2, _, _) = compute_velocity(model, x, y, z, t)
        losses = {
            "data": value_loss(u_pred, v_pred, u_true, v_true,
                               weight_mode=args.loss_mode, tail_alpha=args.tail_alpha),
            "dir": direction_loss(u_pred, v_pred, u_true, v_true),
            "act": activation_loss(theta, eta),
            "geo": geometric_constraint(g1, g2, Z0, x, y),
        }
        res_u, res_v, res_cont = compute_residuals(model, x, y, z, t)
        losses["phys"] = torch.mean(res_u ** 2 + res_v ** 2)
        losses["cont"] = torch.mean(res_cont ** 2)

        grad_z0 = [torch.autograd.grad(Z0, v, grad_outputs=torch.ones_like(Z0), create_graph=True)[0]
                   for v in (x, y)]
        z0_reg = (0.5 * torch.mean(Z0) ** 2 + 0.2 * (torch.var(Z0) - 0.1) ** 2
                  + 0.1 * torch.mean(sum(g ** 2 for g in grad_z0)))
        ro_w = get_ro_weight(epoch)
        ro_reg = ro_w * (F.softplus(50 * (0.02 - model.Ro)) + F.softplus(50 * (model.Ro - 0.1)))
        B0, B1 = model.compute_B0_B1(x, y)
        b_reg = 0.02 * (F.softplus(20 * (torch.mean(torch.abs(B0)) - 0.05))
                        + F.softplus(20 * (torch.mean(torch.abs(B1)) - 0.05)))
        total = loss_manager.compute_total_loss(losses, epoch=epoch) + z0_reg + ro_reg + b_reg
        total.backward()
        if model.Ro.grad is not None and torch.abs(model.Ro.grad) > 1.0:
            model.Ro.grad.data.clamp_(-0.5, 0.5)
        optimizer.step()
        with torch.no_grad():
            model.Ro.clamp_(1e-2, 0.5)

        if torch.isnan(total):
            print(f"[{args.name}] NaN at epoch {epoch}, stop.", flush=True)
            break

        loss_rows.append({
            "epoch": epoch,
            "total": float(total.detach().cpu()),
            "data": float(losses["data"].detach().cpu()),
            "dir": float(losses["dir"].detach().cpu()),
            "phys": float(losses["phys"].detach().cpu()),
            "cont": float(losses["cont"].detach().cpu()),
            "geo": float(losses["geo"].detach().cpu()),
            "act": float(losses["act"].detach().cpu()),
            "z0_reg": float(z0_reg.detach().cpu()),
            "Ro": float(model.Ro.detach().cpu()),
        })

        if epoch % args.eval_every == 0 or epoch == args.epochs - 1:
            row = evaluate(epoch)
            val_rows.append(row)
            print(f"[{args.name}] ep {epoch:4d} loss={float(total):.4f} "
                  f"MAE={row['mae_vec']:.5f} R2u={row['r2_u']:.3f} R2v={row['r2_v']:.3f} "
                  f"dir={row['dir_mae_deg']:.1f}° Ro={float(model.Ro):.4f}", flush=True)

    elapsed = time.time() - t_start
    pd.DataFrame(loss_rows).to_csv(os.path.join(out_dir, "pilot_loss.csv"), index=False)
    pd.DataFrame(val_rows).to_csv(os.path.join(out_dir, "pilot_val.csv"), index=False)
    summary = {
        "name": args.name,
        "args": vars(args),
        "weights": weights,
        "train_rows": int(len(tr_df)),
        "val_rows": int(len(val_df)),
        "elapsed_sec": round(elapsed, 1),
        "sec_per_epoch": round(elapsed / max(1, len(loss_rows)), 4),
        "final": val_rows[-1] if val_rows else None,
        "best_mae": min(val_rows, key=lambda r: r["mae_vec"]) if val_rows else None,
        "final_Ro": float(model.Ro.detach().cpu()),
    }
    with open(os.path.join(out_dir, "pilot_summary.json"), "w", encoding="utf-8") as fobj:
        json.dump(summary, fobj, ensure_ascii=False, indent=2)
    print(f"[{args.name}] done in {elapsed / 60:.1f} min -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
