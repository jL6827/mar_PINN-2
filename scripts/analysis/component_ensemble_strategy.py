#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""No-architecture-change component ensemble strategy for 2025 prediction.

The strategy keeps every trained network and all training hyperparameters fixed.
It only changes inference/data-combination strategy:

u: average three seasonal models after 20-day temporal smoothing, then fit a
   monthly affine calibration on the historical training years;
v: average the multi-year model and the recent fine-tuned model after 30-day
   temporal smoothing.

No 2025 label is used to fit either component.
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import argparse, json, os
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

from core.config import ModelConfig
from core.data_loader import load_csv_data_from_df
from core.physics_model import EnhancedPhysicsInformedThermocline
from core.compute_approximate_velocity import compute_velocity


def load_model(path, config, device):
    model = EnhancedPhysicsInformedThermocline(config).to(device)
    state = torch.load(path, map_location=device, weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if isinstance(state, dict) and any(str(k).startswith("module.") for k in state):
        state = {str(k).replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()
    return model


def smooth_predict(model, tensors, days):
    t, x, y, z = tensors
    us, vs = [], []
    for lag in (-1, 0, 1):
        tv = (t + lag * days / 365.0).clone().requires_grad_(True)
        xv = x.clone().requires_grad_(True)
        yv = y.clone().requires_grad_(True)
        zv = z.clone().requires_grad_(True)
        with torch.enable_grad():
            out = compute_velocity(model, xv, yv, zv, tv)
        us.append(out[0].detach().cpu().numpy().reshape(-1))
        vs.append(out[1].detach().cpu().numpy().reshape(-1))
    return np.mean(us, axis=0), np.mean(vs, axis=0)


def main():
    ap = argparse.ArgumentParser(description="Fixed component ensemble inference strategy")
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--test-csv", required=True)
    ap.add_argument("--original-model", required=True)
    ap.add_argument("--extended-model", required=True)
    ap.add_argument("--finetune-model", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device if (args.device != "cuda:0" or torch.cuda.is_available()) else "cpu")
    train_df = pd.read_csv(args.train_csv)
    test_df = pd.read_csv(args.test_csv)
    _, _, _, _, _, _, scaler, _ = load_csv_data_from_df(
        train_df, device=device, fit_scaler=True, seasonal_time=True
    )
    tr = load_csv_data_from_df(train_df, device=device, scaler_mgr=scaler, fit_scaler=False, seasonal_time=True)
    te = load_csv_data_from_df(test_df, device=device, scaler_mgr=scaler, fit_scaler=False, seasonal_time=True)
    t_tr, x_tr, y_tr, z_tr, u_tr, v_tr, _, orig_tr = tr
    t_te, x_te, y_te, z_te, u_te, v_te, _, orig_te = te
    tr_tensors = (t_tr, x_tr, y_tr, z_tr)
    te_tensors = (t_te, x_te, y_te, z_te)

    cfg = ModelConfig(
        Ro=0.024, omega_0=30.0, use_scaler=True, scaler_mgr=scaler,
        depth_scaler=scaler.depth_scaler, velocity_scale=1.0, grad_clip=10.0,
        b0_mode="field", hidden_width=128, hidden_layers=3, seasonal_time=True,
    )
    original = load_model(args.original_model, cfg, device)
    extended = load_model(args.extended_model, cfg, device)
    finetuned = load_model(args.finetune_model, cfg, device)

    u_tr_parts = [smooth_predict(m, tr_tensors, 40)[0] for m in (original, extended)]
    u_te_parts = [smooth_predict(m, te_tensors, 40)[0] for m in (original, extended)]
    u_tr_raw = np.mean(u_tr_parts, axis=0)
    u_te_raw = np.mean(u_te_parts, axis=0)
    month_tr = pd.to_datetime(orig_tr["date"]).dt.month.to_numpy()
    month_te = pd.to_datetime(orig_te["date"]).dt.month.to_numpy()
    y_u_tr = u_tr.detach().cpu().numpy().reshape(-1)
    y_u_te = u_te.detach().cpu().numpy().reshape(-1)
    u_pred = np.empty_like(u_te_raw)
    for month in np.unique(month_tr):
        fit = LinearRegression().fit(u_tr_raw[month_tr == month].reshape(-1, 1),
                                     y_u_tr[month_tr == month])
        u_pred[month_te == month] = fit.predict(u_te_raw[month_te == month].reshape(-1, 1))

    v_tr_raw = smooth_predict(finetuned, tr_tensors, 30)[1]
    v_te_raw = smooth_predict(finetuned, te_tensors, 30)[1]
    v_pred = v_te_raw
    y_v_te = v_te.detach().cpu().numpy().reshape(-1)

    out = test_df.copy()
    if "date_str" not in out.columns:
        out["date_str"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    out["u_pred"] = u_pred
    out["v_pred"] = v_pred
    out["u_true"] = y_u_te
    out["v_true"] = y_v_te
    out.to_csv(os.path.join(args.output_dir, "full_prediction.csv"), index=False)

    metrics = {
        "strategy": "component_ensemble",
        "u": {"R2": float(r2_score(y_u_te, u_pred)),
              "MAE": float(np.mean(np.abs(y_u_te - u_pred))),
              "RMSE": float(np.sqrt(np.mean((y_u_te - u_pred) ** 2)))},
        "v": {"R2": float(r2_score(y_v_te, v_pred)),
              "MAE": float(np.mean(np.abs(y_v_te - v_pred))),
              "RMSE": float(np.sqrt(np.mean((y_v_te - v_pred) ** 2)))},
        "u_pipeline": {"models": ["original", "extended"],
                       "smoothing_days": 40, "calibration": "monthly_affine_on_train"},
        "v_pipeline": {"models": ["ft500"],
                       "smoothing_days": 30, "calibration": "none"},
    }
    with open(os.path.join(args.output_dir, "strategy_metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=2)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
