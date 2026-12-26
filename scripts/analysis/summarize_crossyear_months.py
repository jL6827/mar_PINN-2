#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Monthly diagnostics for the 2022-2024 -> 2025 cross-year experiment."""
import argparse, os
import numpy as np
import pandas as pd

METRICS = ["u", "v"]


def r2(y, yp):
    return 1.0 - np.sum((yp - y) ** 2) / np.sum((y - y.mean()) ** 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join("outputs", "B3_crossyear", "2025", "exp_15"))
    ap.add_argument("--train-csv", default=os.path.join("data", "B3_crossyear", "processed_data_mean_train.csv"))
    ap.add_argument("--test-csv", default=os.path.join("data", "B3_crossyear", "processed_data_mean_test.csv"))
    ap.add_argument("--out", default=os.path.join("outputs", "B3_crossyear", "monthly_metrics.csv"))
    args = ap.parse_args()
    pred_path = os.path.join(args.run, "full_prediction.csv")
    d = pd.read_csv(pred_path)
    date_col = "date_str" if "date_str" in d.columns else ("date" if "date" in d.columns else "time")
    d["month"] = pd.to_datetime(d[date_col]).dt.month
    tr = pd.read_csv(args.train_csv)
    te = pd.read_csv(args.test_csv)
    tr["month"] = pd.to_datetime(tr["date"]).dt.month
    te["month"] = pd.to_datetime(te["date"]).dt.month
    rows = []
    for month in sorted(d.month.unique()):
        x = d[d.month == month]
        rec = {"month": int(month), "n": len(x)}
        for v in METRICS:
            y = x[f"{v}_true"].to_numpy(float)
            yp = x[f"{v}_pred"].to_numpy(float)
            rec[f"R2_{v}"] = r2(y, yp)
            rec[f"MAE_{v}"] = float(np.mean(np.abs(yp - y)))
            rec[f"RMSE_{v}"] = float(np.sqrt(np.mean((yp - y) ** 2)))
            rec[f"slope_{v}"] = float(np.polyfit(y, yp, 1)[0]) if len(y) > 2 else np.nan
            rec[f"std_ratio_{v}"] = float(yp.std() / (y.std() + 1e-12))
        rec["vector_MAE"] = float(np.mean(np.hypot(x.u_pred - x.u_true, x.v_pred - x.v_true)))
        for v, raw_v in [("u", "uo"), ("v", "vo")]:
            a = tr[tr.month == month][raw_v].to_numpy(float)
            b = te[te.month == month][raw_v].to_numpy(float)
            rec[f"train_mean_{v}"] = float(np.mean(a))
            rec[f"test_mean_{v}"] = float(np.mean(b))
            rec[f"anomaly_mean_{v}"] = float(np.mean(b) - np.mean(a))
            rec[f"anomaly_z_{v}"] = float((np.mean(b) - np.mean(a)) / (np.std(a) + 1e-12))
        rows.append(rec)
    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out.to_csv(args.out, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
