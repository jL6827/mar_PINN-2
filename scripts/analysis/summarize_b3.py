#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Summarize B3 smoothness and PINN metrics by year."""
import json, os
import numpy as np
import pandas as pd

DATA = os.path.join("data", "B3")
RUNS = os.path.join("outputs", "B3")
years = [2022, 2023, 2024, 2025]
rows = []
for year in years:
    with open(os.path.join(DATA, str(year), "smoothing_diagnostics.json"), "r", encoding="utf-8") as fh:
        sm = json.load(fh)
    rec = {"year": year}
    rec.update({k: sm.get(k, np.nan) for k in [
        "valid_columns", "depth_raw_mean", "depth_smoothed_mean",
        "fidelity_rmse_m", "fidelity_mae_m",
        "roughness_raw_spatial", "roughness_smoothed_spatial",
        "roughness_raw_temporal", "roughness_smoothed_temporal",
        "segment_depth_raw_roughness", "segment_depth_smooth_roughness",
    ]})
    rec["spatial_roughness_reduction_pct"] = 100.0 * (1.0 - rec["roughness_smoothed_spatial"] / rec["roughness_raw_spatial"])
    rec["temporal_roughness_reduction_pct"] = 100.0 * (1.0 - rec["roughness_smoothed_temporal"] / rec["roughness_raw_temporal"])
    rec["segment_roughness_reduction_pct"] = 100.0 * (1.0 - rec["segment_depth_smooth_roughness"] / rec["segment_depth_raw_roughness"])
    run = os.path.join(RUNS, str(year), "exp_15")
    phys_path = os.path.join(run, "physics_consistency.json")
    if os.path.exists(phys_path):
        with open(phys_path, "r", encoding="utf-8") as fh:
            phys = json.load(fh)
        for k in ["R2_u", "R2_v", "slope_u", "slope_v", "std_ratio_u", "std_ratio_v",
                  "rel_imbalance_u", "rel_imbalance_v", "rel_imbalance_cont", "Ro"]:
            rec[k] = phys.get(k, np.nan)
    rows.append(rec)
out = pd.DataFrame(rows)
os.makedirs(RUNS, exist_ok=True)
out.to_csv(os.path.join(RUNS, "B3_year_summary.csv"), index=False)
print(out.to_string(index=False))
