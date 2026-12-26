#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Summarize legacy-reconstruction annual PINN runs."""
import json, os
import numpy as np
import pandas as pd

ROOT = os.path.join("outputs", "legacy")
DATA = os.path.join("data", "legacy")
years = [2022, 2023, 2024, 2025]
rows = []
for year in years:
    out = os.path.join(ROOT, str(year), "exp_15")
    pred = pd.read_csv(os.path.join(out, "full_prediction.csv"))
    with open(os.path.join(out, "physics_consistency.json"), "r", encoding="utf-8") as fh:
        phys = json.load(fh)
    rec = {"year": year, "R2_u": phys["R2_u"], "R2_v": phys["R2_v"]}
    for name, col in [("u", "u"), ("v", "v")]:
        e = pred[f"{col}_pred"].to_numpy() - pred[f"{col}_true"].to_numpy()
        rec[f"MAE_{name}"] = float(np.mean(np.abs(e)))
        rec[f"RMSE_{name}"] = float(np.sqrt(np.mean(e * e)))
    rec["vector_MAE"] = float(np.mean(np.sqrt((pred.u_pred - pred.u_true) ** 2 + (pred.v_pred - pred.v_true) ** 2)))
    rec["slope_u"] = phys["slope_u"]
    rec["slope_v"] = phys["slope_v"]
    rec["std_ratio_u"] = phys["std_ratio_u"]
    rec["std_ratio_v"] = phys["std_ratio_v"]
    rec["rel_imbalance_u"] = phys["rel_imbalance_u"]
    rec["rel_imbalance_v"] = phys["rel_imbalance_v"]
    rec["rel_imbalance_cont"] = phys["rel_imbalance_cont"]
    rec["Ro"] = phys.get("Ro", np.nan)
    fields = pd.read_csv(os.path.join(out, "physics_fields.csv"))
    for name in ["B0", "B1", "Z0"]:
        rec[f"{name}_mean"] = float(fields[name].mean())
        rec[f"{name}_std"] = float(fields[name].std())
    rows.append(rec)
summary = pd.DataFrame(rows)
summary.to_csv(os.path.join(ROOT, "legacy_year_summary.csv"), index=False)

# Data-level reverse diagnostics.
diag_rows = []
for year in years:
    with open(os.path.join(DATA, str(year), "reverse_diagnostics.json"), "r", encoding="utf-8") as fh:
        d = json.load(fh)
    row = {"year": year, "valid_columns": d["valid_columns"], "mean_inferred_depth": d["mean_inferred_depth"],
           "segment_depth_min": d["segment_depth_min"], "segment_depth_mean": d["segment_depth_mean"],
           "segment_depth_max": d["segment_depth_max"], "rows": d["rows"]}
    comp = d.get("comparison_2023", {})
    for key in ["so", "thetao", "uo", "vo", "depth"]:
        row[f"vs2023_rmse_{key}"] = comp.get(key, {}).get("rmse", np.nan)
    diag_rows.append(row)
pd.DataFrame(diag_rows).to_csv(os.path.join(DATA, "legacy_reverse_summary.csv"), index=False)
print(summary.to_string(index=False))
