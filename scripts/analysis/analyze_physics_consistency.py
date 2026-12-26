#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analyze_physics_consistency.py —— 对已训练模型做“微分方程一致性”验证。

同时给出两类信息，缺一不可：
  (1) 物理残差：动量方程各项与连续性残差的 RMS，以及“相对失衡度”
      rel = RMS(res) / RMS(Σ|各项|)  —— 残差相对于方程各项量级的大小；
  (2) 非退化性：u/v 的 R² 与回归斜率 —— 防止“把解压成接近零”来伪造低残差。

用法：
  python analyze_physics_consistency.py --model outputs/exp_p5/model_final.pt \
      --train-csv data/processed_data_mean_train.csv --test-csv data/processed_data_mean_test.csv \
      --device cuda:0 --json outputs/exp_p5/physics_consistency.json
"""

# --- 把项目根目录加入模块搜索路径（脚本/模块已按功能分类）---
import os as _os
import sys as _sys
try:
    _sys.stdout.reconfigure(encoding='utf-8')
    _sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from core.config import ModelConfig
from core.data_loader import load_csv_data_from_df
from core.physics_model import EnhancedPhysicsInformedThermocline
from core.compute_approximate_velocity import compute_velocity


def rms(t):
    return float(torch.sqrt(torch.mean(t ** 2)).item())


def r2_np(t, p):
    t = np.asarray(t, float); p = np.asarray(p, float)
    return float(1.0 - np.sum((t - p) ** 2) / np.sum((t - t.mean()) ** 2))


def main():
    ap = argparse.ArgumentParser(description="微分方程一致性验证（残差 + R² 联合判据）")
    ap.add_argument("--model", required=True)
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--test-csv", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--b0-mode", choices=["field", "affine", "const"], default="field")
    ap.add_argument("--omega0", type=float, default=30.0)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--seasonal-time", action="store_true")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    device = torch.device(args.device)
    train_df = pd.read_csv(args.train_csv)
    _, _, _, _, _, _, scaler_mgr, _ = load_csv_data_from_df(train_df, device=device, fit_scaler=True, seasonal_time=args.seasonal_time)
    test_df = pd.read_csv(args.test_csv)
    t, x, y, z, u_true, v_true, _, _ = load_csv_data_from_df(
        test_df, device=device, scaler_mgr=scaler_mgr, fit_scaler=False, seasonal_time=args.seasonal_time)

    cfg = ModelConfig(Ro=0.024, omega_0=args.omega0, use_scaler=True, scaler_mgr=scaler_mgr,
                      depth_scaler=scaler_mgr.depth_scaler, velocity_scale=1.0, grad_clip=10.0,
                      b0_mode=args.b0_mode, hidden_width=args.width, hidden_layers=args.layers,
                      seasonal_time=args.seasonal_time)
    model = EnhancedPhysicsInformedThermocline(cfg).to(device)
    try:
        sd = torch.load(args.model, map_location=device, weights_only=True)
    except TypeError:
        sd = torch.load(args.model, map_location=device)
    if isinstance(sd, dict) and any(k.startswith("module.") for k in sd):
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
    model.load_state_dict(sd)
    model.eval()

    # ---------- (2) 非退化性：R² 与斜率 ----------
    with torch.no_grad():
        u_pred, v_pred, *_ = compute_velocity(model, x, y, z, t)
    un = u_pred.detach().cpu().numpy().ravel(); ut = u_true.detach().cpu().numpy().ravel()
    vn = v_pred.detach().cpu().numpy().ravel(); vt = v_true.detach().cpu().numpy().ravel()
    fit = {
        "R2_u": r2_np(ut, un), "R2_v": r2_np(vt, vn),
        "slope_u": float(np.polyfit(ut, un, 1)[0]), "slope_v": float(np.polyfit(vt, vn, 1)[0]),
        "std_ratio_u": float(np.std(un) / np.std(ut)), "std_ratio_v": float(np.std(vn) / np.std(vt)),
    }

    # ---------- (1) 物理残差逐项 ----------
    for var in (x, y, t):
        var.requires_grad_(True)

    base = model.forward(t, x, y, z)
    u_bar = base[:, 0:1]; v_bar = base[:, 1:2]
    g1 = base[:, 5:6]; g2 = base[:, 6:7]

    def g_(out, inp):
        gr = torch.autograd.grad(out, inp, grad_outputs=torch.ones_like(out),
                                 create_graph=False, retain_graph=True, allow_unused=True)[0]
        if gr is None:
            gr = torch.zeros_like(out)
        return torch.clamp(gr, -cfg.grad_clip, cfg.grad_clip)

    u_t, u_x, u_y = g_(u_bar, t), g_(u_bar, x), g_(u_bar, y)
    v_t, v_x, v_y = g_(v_bar, t), g_(v_bar, x), g_(v_bar, y)

    adv_u = u_bar * u_x + v_bar * u_y
    adv_v = u_bar * v_x + v_bar * v_y
    # 注意：模型 compute_physics_residual 中的 Ro 项使用 config.Ro（固定值），
    # 而近似速度 u_appr 中使用的是可学习 model.Ro；此处严格复现残差部分。
    ro_u = cfg.Ro * u_bar
    ro_v = cfg.Ro * v_bar
    M11 = g1 ** 2; M12 = g1 * g2; M21 = M12; M22 = g2 ** 2
    m_u = M11 * u_bar + M12 * v_bar
    m_v = M21 * u_bar + M22 * v_bar
    f = getattr(model, "f", 1e-4)
    cor_u = -f * v_bar
    cor_v = f * u_bar

    res_u = u_t + adv_u + ro_u + m_u + cor_u
    res_v = v_t + adv_v + ro_v + m_v + cor_v
    cont = u_x + v_y

    def rel(res, terms):
        # 相对失衡度 = RMS(残差) / RMS(Σ|方程各项|)
        # 分母取各项绝对值之和，衡量方程各项的量级尺度（直接相加会恒等于残差，故不可用）
        num = torch.sqrt(torch.mean(res ** 2))
        den = torch.sqrt(torch.mean(sum(torch.abs(x) for x in terms) ** 2))
        return float((num / (den + 1e-12)).item())

    phys = {
        "rms_u_t": rms(u_t), "rms_adv_u": rms(adv_u), "rms_Ro_u": rms(ro_u),
        "rms_M_u": rms(m_u), "rms_cor_u": rms(cor_u), "rms_res_u": rms(res_u),
        "rms_v_t": rms(v_t), "rms_adv_v": rms(adv_v), "rms_Ro_v": rms(ro_v),
        "rms_M_v": rms(m_v), "rms_cor_v": rms(cor_v), "rms_res_v": rms(res_v),
        "rms_du_dx": rms(u_x), "rms_dv_dy": rms(v_y), "rms_cont": rms(cont),
        "rel_imbalance_u": rel(res_u, [u_t, adv_u, ro_u, m_u, cor_u]),
        "rel_imbalance_v": rel(res_v, [v_t, adv_v, ro_v, m_v, cor_v]),
        "rel_imbalance_cont": rel(cont, [u_x, v_y]),
        "momentum_loss": float(torch.mean(res_u ** 2 + res_v ** 2).item()),
        "continuity_loss": float(torch.mean(cont ** 2).item()),
        "Ro": float(model.Ro.item()),
    }

    out = {**fit, **phys}
    order = ["R2_u", "R2_v", "slope_u", "slope_v", "std_ratio_u", "std_ratio_v",
             "rms_res_u", "rms_res_v", "rms_cont", "rel_imbalance_u", "rel_imbalance_v",
             "rel_imbalance_cont", "momentum_loss", "continuity_loss", "Ro"]
    print("=" * 78)
    print("微分方程一致性验证")
    print("=" * 78)
    print("[非退化性]   R²_u=%.4f  R²_v=%.4f  slope_u=%.3f  slope_v=%.3f  std_ratio_u=%.3f  std_ratio_v=%.3f"
          % (out["R2_u"], out["R2_v"], out["slope_u"], out["slope_v"], out["std_ratio_u"], out["std_ratio_v"]))
    print("[残差 RMS]   res_u=%.5f  res_v=%.5f  continuity=%.6f" % (out["rms_res_u"], out["rms_res_v"], out["rms_cont"]))
    print("[相对失衡]  momentum_u=%.3f  momentum_v=%.3f  continuity=%.3f"
          % (out["rel_imbalance_u"], out["rel_imbalance_v"], out["rel_imbalance_cont"]))
    print("[项量级]    |u_t|=%.5f |adv_u|=%.5f |Ro·u|=%.5f |M·u|=%.5f |cor_u|=%.5f"
          % (out["rms_u_t"], out["rms_adv_u"], out["rms_Ro_u"], out["rms_M_u"], out["rms_cor_u"]))
    print("[项量级]    |v_t|=%.5f |adv_v|=%.5f |Ro·v|=%.5f |M·v|=%.5f |cor_v|=%.5f"
          % (out["rms_v_t"], out["rms_adv_v"], out["rms_Ro_v"], out["rms_M_v"], out["rms_cor_v"]))
    print("[Ro]        %.5f" % out["Ro"])

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=2)
        print(f"结果已写入: {args.json}")


if __name__ == "__main__":
    main()
