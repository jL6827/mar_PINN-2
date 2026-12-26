#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Create a custom time split with a fixed train-end date."""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import argparse, json, os
import pandas as pd

OUT = ["date", "t_numeric", "latitude", "longitude", "depth", "so", "thetao", "uo", "vo", "time_abs"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--train-end", required=True)
    ap.add_argument("--constant-time", action="store_true", default=True)
    args = ap.parse_args()
    d = pd.read_csv(args.source)
    tcol = next((c for c in ("time", "date", "datetime", "timestamp") if c in d.columns), None)
    if tcol is None:
        raise ValueError("missing time column")
    d["date"] = pd.to_datetime(d[tcol], errors="coerce").dt.strftime("%Y-%m-%d")
    base = pd.Timestamp(year=args.year, month=3, day=1)
    d["t_numeric"] = (pd.to_datetime(d[tcol], errors="coerce") - base).dt.days
    d["time_abs"] = 0.0 if args.constant_time else d["t_numeric"].astype(float)
    d = d.dropna(subset=["date", "t_numeric", "latitude", "longitude", "depth", "so", "thetao", "uo", "vo"])
    d = d[OUT].sort_values(["date", "latitude", "longitude", "depth"]).reset_index(drop=True)
    cutoff = pd.Timestamp(args.train_end)
    train = d[pd.to_datetime(d.date) <= cutoff].reset_index(drop=True)
    test = d[pd.to_datetime(d.date) > cutoff].reset_index(drop=True)
    os.makedirs(args.out_dir, exist_ok=True)
    train.to_csv(os.path.join(args.out_dir, "processed_data_mean_train.csv"), index=False)
    test.to_csv(os.path.join(args.out_dir, "processed_data_mean_test.csv"), index=False)
    meta = {
        "year": args.year, "train_end": args.train_end,
        "train_start": str(pd.to_datetime(train.date).min().date()),
        "train_last": str(pd.to_datetime(train.date).max().date()),
        "test_start": str(pd.to_datetime(test.date).min().date()),
        "test_last": str(pd.to_datetime(test.date).max().date()),
        "train_rows": len(train), "test_rows": len(test),
        "time_feature": "constant zero" if args.constant_time else "day-of-season",
        "chronological_check": bool(pd.to_datetime(train.date).max() < pd.to_datetime(test.date).min()),
    }
    with open(os.path.join(args.out_dir, "split_metadata.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
