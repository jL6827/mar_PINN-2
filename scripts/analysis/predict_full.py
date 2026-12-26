#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Predict a trained PINN on an arbitrary data CSV (including the full 21,400 rows)."""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import argparse, os
import numpy as np
import pandas as pd
import torch

from core.config import ModelConfig
from core.scaler_manager import ScalerManager
from core.physics_model import EnhancedPhysicsInformedThermocline
from core.data_loader import load_csv_data_from_df, _ensure_time_column
from core.compute_approximate_velocity import compute_velocity


def load_model(model_path, scaler_mgr, device, b0_mode, omega0, width, layers, seasonal_time=False):
    cfg = ModelConfig(
        Ro=0.024, omega_0=omega0, use_scaler=True,
        scaler_mgr=scaler_mgr, depth_scaler=scaler_mgr.depth_scaler,
        velocity_scale=1.0, grad_clip=10.0,
        b0_mode=b0_mode, hidden_width=width, hidden_layers=layers,
        seasonal_time=seasonal_time,
    )
    model = EnhancedPhysicsInformedThermocline(cfg).to(device)
    try:
        state = torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(model_path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if isinstance(state, dict) and any(str(k).startswith("module.") for k in state):
        state = {str(k).replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser(description="Full-data prediction for PINN models")
    ap.add_argument("--model", required=True)
    ap.add_argument("--train-csv", required=True, help="CSV used only to fit the input scaler")
    ap.add_argument("--input-csv", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--b0-mode", default="field", choices=["field", "affine", "const"])
    ap.add_argument("--omega0", type=float, default=30.0)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--seasonal-time", action="store_true")
    args = ap.parse_args()

    device = torch.device(args.device if (args.device != "cuda:0" or torch.cuda.is_available()) else "cpu")
    train_df = _ensure_time_column(pd.read_csv(args.train_csv))
    scaler = ScalerManager(seasonal_time=args.seasonal_time); scaler.fit(train_df)
    input_df = pd.read_csv(args.input_csv)
    input_dates = None
    if "time" in input_df.columns:
        input_dates = pd.to_datetime(input_df["time"], errors="coerce").dt.strftime("%Y-%m-%d").to_numpy()
    elif "date" in input_df.columns:
        input_dates = pd.to_datetime(input_df["date"], errors="coerce").dt.strftime("%Y-%m-%d").to_numpy()
    df = input_df.copy()
    t, x, y, z, u_true, v_true, _, original = load_csv_data_from_df(
        df, device=device, scaler_mgr=scaler, fit_scaler=False, seasonal_time=args.seasonal_time
    )
    model = load_model(args.model, scaler, device, args.b0_mode, args.omega0, args.width, args.layers, args.seasonal_time)
    x.requires_grad_(True); y.requires_grad_(True); z.requires_grad_(True); t.requires_grad_(True)
    with torch.enable_grad():
        out = compute_velocity(model, x, y, z, t)
        u_pred, v_pred = out[0], out[1]
    out_df = original.copy()
    out_df["u_pred"] = u_pred.detach().cpu().numpy().reshape(-1)
    out_df["v_pred"] = v_pred.detach().cpu().numpy().reshape(-1)
    out_df["u_true"] = u_true.detach().cpu().numpy().reshape(-1)
    out_df["v_true"] = v_true.detach().cpu().numpy().reshape(-1)
    if input_dates is not None:
        out_df["date_str"] = input_dates
    elif "date" in out_df.columns and "date_str" not in out_df.columns:
        out_df["date_str"] = pd.to_datetime(out_df["date"]).dt.strftime("%Y-%m-%d")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    out_df.to_csv(args.output, index=False)
    print("saved", args.output, out_df.shape)


if __name__ == "__main__":
    main()
