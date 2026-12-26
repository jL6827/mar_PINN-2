#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_paper.py —— 严格按论文 Eq.(1)/(19) + 论文损失训练的消融脚本。

与 scripts/training/train.py 的区别：
  - 使用 core.paper_physics.PaperPhysicsModel（c0 可学习；Eq.1 残差）
  - 损失按论文：Ldata(=Lval) + Ldir + LPDE + Lbc + Lgeo
  - 无 act/slope/Ro 正则；c0>0，Ro 仅做数值 clamp
  - 支持消融：--variant full | flat | no_rotation

用法：
  python scripts/training/train_paper.py --variant full --epochs 3000 --output outputs/paper_ablation/full_s42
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
from tqdm.auto import tqdm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from core.config import ModelConfig
from core.data_loader import load_csv_data_from_df
from core.compute_approximate_velocity import compute_velocity
from core.paper_physics import (
    PaperPhysicsModel, paper_boundary_loss, paper_direction_loss,
    paper_geo_loss, paper_value_loss,
)
from core.utils import get_device


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train", default=os.path.join("data", "processed_data_mean_train.csv"))
    p.add_argument("--test", default=os.path.join("data", "processed_data_mean_test.csv"))
    p.add_argument("--output", required=True)
    p.add_argument("--variant", choices=["full", "flat", "no_rotation"], default="full")
    p.add_argument("--epochs", type=int, default=3000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--data-weight", type=float, default=400.0, help="Lval 权重")
    p.add_argument("--dir-weight", type=float, default=1.0, help="Ldir 权重")
    p.add_argument("--pde-weight", type=float, default=12.0, help="LPDE 权重")
    p.add_argument("--bc-weight", type=float, default=0.0, help="Lbc 权重（默认 0，避免与 Ldata 重复计权）")
    p.add_argument("--bc-dir", type=float, default=1.0, help="Lbc 内部方向项系数 λdir")
    p.add_argument("--geo-weight", type=float, default=0.2, help="Lgeo 权重")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--param-lr", type=float, default=5e-4, help="Ro/c0 学习率")
    p.add_argument("--omega0", type=float, default=30.0)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--b0-mode", choices=["field", "affine", "const"], default="field")
    p.add_argument("--seasonal-time", action="store_true",
                   help="使用年内相位 t/365 + sin/cos，避免时间切分时 MinMax 外推")
    p.add_argument("--seasonal-no-raw-time", action="store_true",
                   help="季节模式只输入 sin/cos，不输入原始相位")
    p.add_argument("--grad-clip", type=float, default=10.0)
    p.add_argument("--fix-ro", type=float, default=None,
                   help="诊断用：固定 Ro 为给定值（不学习），检验几何消融是否依赖 Ro 不可辨识性")
    p.add_argument("--accum-steps", type=int, default=1,
                   help="梯度累积步数（显存不足时用 2–4；每个 epoch 仍只更新一次）")
    return p.parse_args()


def _r2(true, pred):
    true = true.reshape(-1)
    pred = pred.reshape(-1)
    return float(1.0 - torch.sum((true - pred) ** 2) / (torch.sum((true - true.mean()) ** 2) + 1e-12))


def _slope(true, pred):
    true = true.reshape(-1)
    pred = pred.reshape(-1)
    tc = true - true.mean()
    pc = pred - pred.mean()
    return float((pc * tc).mean() / ((tc ** 2).mean() + 1e-12))


@torch.no_grad()
def _test_metrics(model, x, y, z, t, u_true, v_true):
    u_pred, v_pred, *_ = compute_velocity(model, x, y, z, t)
    return {
        "r2_u": _r2(u_true, u_pred), "r2_v": _r2(v_true, v_pred),
        "mae_u": float((u_pred - u_true).abs().mean()),
        "mae_v": float((v_pred - v_true).abs().mean()),
        "rmse_u": float(torch.sqrt(torch.mean((u_pred - u_true) ** 2))),
        "rmse_v": float(torch.sqrt(torch.mean((v_pred - v_true) ** 2))),
        "slope_u": _slope(u_true, u_pred), "slope_v": _slope(v_true, v_pred),
        "std_ratio_u": float(u_pred.std() / u_true.std()),
        "std_ratio_v": float(v_pred.std() / v_true.std()),
    }


def _residual_diagnostics(model, x, y, z, t, variant):
    res = model.paper_residual(x, y, z, t, variant=variant)

    def rel(r, terms):
        num = torch.sqrt(torch.mean(r ** 2))
        den = torch.sqrt(torch.mean(sum(torch.abs(v) for v in terms) ** 2))
        return float((num / (den + 1e-12)).item())

    u_terms = [res["u_t"], res["adv_u"], res["H0u"], res["cor_u"], res["P_x"]]
    v_terms = [res["v_t"], res["adv_v"], res["H0v"], res["cor_v"], res["P_y"]]
    cont_terms = [res["u_x"], res["v_y"]]
    g1, g2 = res["g1"], res["g2"]
    zx, zy = res["Z0_x"], res["Z0_y"]
    cos = (g1 * zx + g2 * zy) / (torch.sqrt(g1 ** 2 + g2 ** 2 + 1e-8) * torch.sqrt(zx ** 2 + zy ** 2 + 1e-8))
    return {
        "rel_imbalance_u": rel(res["res_u"], u_terms),
        "rel_imbalance_v": rel(res["res_v"], v_terms),
        "rel_imbalance_cont": rel(res["cont"], cont_terms),
        "rms_res_u": float(torch.sqrt(torch.mean(res["res_u"] ** 2))),
        "rms_res_v": float(torch.sqrt(torch.mean(res["res_v"] ** 2))),
        "rms_cont": float(torch.sqrt(torch.mean(res["cont"] ** 2))),
        "g_dot_gradZ0_mean": float(cos.mean()),
        "g_dot_gradZ0_std": float(cos.std()),
        "w_mean": float(res["w"].mean()),
        "w_std": float(res["w"].std()),
        "c0": float(res["c0"]),
        "Ro": float(model.Ro),
    }


def main():
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device) if args.device else get_device()

    train_df = pd.read_csv(args.train)
    test_df = pd.read_csv(args.test)
    t, x, y, z, u_true, v_true, scaler_mgr, _ = load_csv_data_from_df(
        train_df, device=device, fit_scaler=True, seasonal_time=args.seasonal_time)
    t_te, x_te, y_te, z_te, u_te, v_te, _, _ = load_csv_data_from_df(
        test_df, device=device, scaler_mgr=scaler_mgr, fit_scaler=False, seasonal_time=args.seasonal_time)

    config = ModelConfig(
        Ro=0.024, omega_0=args.omega0, use_scaler=True, scaler_mgr=scaler_mgr,
        depth_scaler=scaler_mgr.depth_scaler, velocity_scale=1.0, grad_clip=10.0,
        b0_mode=args.b0_mode, hidden_width=args.width, hidden_layers=args.layers,
        seasonal_time=args.seasonal_time,
        seasonal_raw_time=not args.seasonal_no_raw_time,
    )
    model = PaperPhysicsModel(config).to(device)
    if args.fix_ro is not None:
        with torch.no_grad():
            model.Ro.fill_(float(args.fix_ro))
        model.Ro.requires_grad_(False)

    param_names = {"Ro", "c0_raw"}
    fast = [p for n, p in model.named_parameters() if (n == "c0_raw" or (n == "Ro" and p.requires_grad))]
    fast_ids = {id(p) for p in fast}
    slow = [p for _, p in model.named_parameters() if id(p) not in fast_ids]
    optimizer = torch.optim.Adam([
        {"params": slow, "lr": args.lr},
        {"params": fast, "lr": args.param_lr},
    ])

    run_config = {
        "variant": args.variant, "epochs": args.epochs, "seed": args.seed,
        "train": os.path.abspath(args.train), "test": os.path.abspath(args.test),
        "train_rows": int(len(train_df)), "test_rows": int(len(test_df)),
        "weights": {"data": args.data_weight, "dir": args.dir_weight,
                    "pde": args.pde_weight, "bc": args.bc_weight, "geo": args.geo_weight},
        "bc_dir": args.bc_dir, "lr": args.lr, "param_lr": args.param_lr,
        "omega0": args.omega0, "width": args.width, "layers": args.layers,
        "b0_mode": args.b0_mode, "torch": torch.__version__,
        "fix_ro": args.fix_ro,
        "accum_steps": int(args.accum_steps),
        "seasonal_time": bool(args.seasonal_time),
        "seasonal_raw_time": not args.seasonal_no_raw_time,
        "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    with open(os.path.join(args.output, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(run_config, f, ensure_ascii=False, indent=2)

    rows = []
    t0 = time.time()
    pbar = tqdm(range(args.epochs), desc=f"paper-{args.variant}", unit="epoch")
    for epoch in pbar:
        optimizer.zero_grad()
        accum = max(1, int(args.accum_steps))
        batch_n = int(t.shape[0])
        chunk = (batch_n + accum - 1) // accum
        agg = {"Lval": 0.0, "Ldir": 0.0, "LPDE": 0.0, "Lbc": 0.0, "Lgeo": 0.0}
        total_value = 0.0

        for _s in range(0, batch_n, chunk):
            _e = min(_s + chunk, batch_n)
            xb, yb, zb, tb = x[_s:_e], y[_s:_e], z[_s:_e], t[_s:_e]
            ub, vb = u_true[_s:_e], v_true[_s:_e]

            u_pred, v_pred, *_ = compute_velocity(model, xb, yb, zb, tb)
            l_val = paper_value_loss(u_pred, v_pred, ub, vb)
            l_dir = paper_direction_loss(u_pred, v_pred, ub, vb)
            res = model.paper_residual(xb, yb, zb, tb, variant=args.variant)
            l_pde = torch.mean(res["res_u"] ** 2 + res["res_v"] ** 2 + res["cont"] ** 2)
            l_geo = paper_geo_loss(res["g1"], res["g2"], res["Z0_x"], res["Z0_y"])
            l_bc = paper_boundary_loss(u_pred, v_pred, ub, vb, lambda_dir=args.bc_dir)
            chunk_total = (args.data_weight * l_val + args.dir_weight * l_dir
                           + args.pde_weight * l_pde + args.bc_weight * l_bc
                           + args.geo_weight * l_geo)
            (chunk_total / accum).backward()
            total_value += float(chunk_total.detach().cpu()) / accum
            for k, v in (("Lval", l_val), ("Ldir", l_dir), ("LPDE", l_pde),
                         ("Lbc", l_bc), ("Lgeo", l_geo)):
                agg[k] += float(v.detach().cpu()) / accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        with torch.no_grad():
            model.Ro.clamp_(5e-3, 0.5)

        if math.isnan(total_value):
            pbar.write(f"NaN at epoch {epoch}; stop.")
            break
        if epoch % 50 == 0 or epoch == args.epochs - 1:
            rows.append({
                "epoch": epoch,
                "total": total_value,
                "Lval": agg["Lval"],
                "Ldir": agg["Ldir"],
                "LPDE": agg["LPDE"],
                "Lbc": agg["Lbc"],
                "Lgeo": agg["Lgeo"],
                "c0": float(model.c0.detach().cpu()),
                "Ro": float(model.Ro.detach().cpu()),
            })
            pbar.set_postfix({"total": f"{total_value:.4f}", "c0": f"{float(model.c0):.3f}",
                              "Ro": f"{float(model.Ro):.4f}"})

    pd.DataFrame(rows).to_csv(os.path.join(args.output, "loss_history.csv"), index=False)
    torch.save(model.state_dict(), os.path.join(args.output, "model_final.pt"))

    test_metrics = _test_metrics(model, x_te, y_te, z_te, t_te, u_te, v_te)
    diag = _residual_diagnostics(model, x_te, y_te, z_te, t_te, args.variant)
    metrics = {
        **run_config,
        "elapsed_sec": round(time.time() - t0, 1),
        "test": test_metrics,
        "diagnostics": diag,
        "final_c0": float(model.c0.detach().cpu()),
        "final_Ro": float(model.Ro.detach().cpu()),
    }
    with open(os.path.join(args.output, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: metrics[k] for k in ("variant", "test", "diagnostics", "final_c0", "final_Ro")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
