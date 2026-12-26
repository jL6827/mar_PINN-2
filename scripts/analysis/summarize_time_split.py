#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Summarize chronological-split annual and all-year B3 runs."""
import json, os
import numpy as np
import pandas as pd

years = [2022, 2023, 2024, 2025]
rows = []
for name in [str(y) for y in years] + ["all"]:
    run = os.path.join("outputs", "B3_time", name, "exp_15")
    pred_path = os.path.join(run, "full_prediction.csv")
    phys_path = os.path.join(run, "physics_consistency.json")
    if not (os.path.exists(pred_path) and os.path.exists(phys_path)):
        continue
    pred = pd.read_csv(pred_path)
    with open(phys_path, "r", encoding="utf-8") as fh:
        phys = json.load(fh)
    rec = {"model": name, "is_all": name == "all"}
    rec.update({k: phys.get(k, np.nan) for k in [
        "R2_u", "R2_v", "slope_u", "slope_v", "std_ratio_u", "std_ratio_v",
        "rel_imbalance_u", "rel_imbalance_v", "rel_imbalance_cont", "Ro"
    ]})
    for v in ["u", "v"]:
        e = pred[f"{v}_pred"].to_numpy(float) - pred[f"{v}_true"].to_numpy(float)
        rec[f"MAE_{v}"] = float(np.mean(np.abs(e)))
        rec[f"RMSE_{v}"] = float(np.sqrt(np.mean(e * e)))
    rec["vector_MAE"] = float(np.mean(np.hypot(pred.u_pred - pred.u_true, pred.v_pred - pred.v_true)))
    meta_path = os.path.join("data", "B3_time", name, "split_metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        rec.update({
            "train_start": meta.get("train_start"), "train_end": meta.get("train_end"),
            "test_start": meta.get("test_start"), "test_end": meta.get("test_end"),
            "train_rows": meta.get("train_rows"), "test_rows": meta.get("test_rows"),
        })
    rows.append(rec)
out = pd.DataFrame(rows)
os.makedirs(os.path.join("outputs", "B3_time"), exist_ok=True)
out.to_csv(os.path.join("outputs", "B3_time", "time_split_summary.csv"), index=False)
print(out.to_string(index=False))
