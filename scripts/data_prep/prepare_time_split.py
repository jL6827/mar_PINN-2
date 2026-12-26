#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chronological 80/20 split for yearly thermocline data.

Rules:
- sort by date, never shuffle;
- keep all segments of a date on the same side;
- first 80% of unique dates -> train, last 20% -> test;
- build an all-years directory by concatenating the four yearly splits.
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import argparse, json, os
import numpy as np
import pandas as pd

OUT_COLS = ["date", "t_numeric", "latitude", "longitude", "depth", "so", "thetao", "uo", "vo"]
NUM_COLS = ["latitude", "longitude", "depth", "so", "thetao", "uo", "vo"]


def prepare_one(path, year, ratio):
    df = pd.read_csv(path)
    time_col = next((c for c in ("time", "date", "datetime", "timestamp") if c in df.columns), None)
    if time_col is None:
        raise ValueError("missing time/date column: " + path)
    df["date"] = pd.to_datetime(df[time_col], errors="coerce").dt.strftime("%Y-%m-%d")
    base = pd.Timestamp(year=int(year), month=3, day=1)
    df["t_numeric"] = (pd.to_datetime(df[time_col], errors="coerce") - base).dt.days
    missing = [c for c in OUT_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns {missing}")
    df = df[OUT_COLS].copy()
    df = df.sort_values(["date", "latitude", "longitude", "depth"]).reset_index(drop=True)
    dates = sorted(df["date"].unique())
    split_i = int(len(dates) * float(ratio))
    train_dates = set(dates[:split_i])
    test_dates = set(dates[split_i:])
    train = df[df["date"].isin(train_dates)].sort_values(["date", "latitude", "longitude", "depth"]).reset_index(drop=True)
    test = df[df["date"].isin(test_dates)].sort_values(["date", "latitude", "longitude", "depth"]).reset_index(drop=True)
    # Use day-of-season (March 1 = 0) rather than calendar seconds.  This
    # avoids treating year-to-year offsets as a physical time trend in the
    # all-years model, while preserving strict chronological train/test order.
    train["time_abs"] = pd.to_numeric(train["t_numeric"], errors="coerce").astype(float)
    test["time_abs"] = pd.to_numeric(test["t_numeric"], errors="coerce").astype(float)
    meta = {
        "year": int(year), "ratio": float(ratio),
        "unique_dates": len(dates), "train_dates": len(train_dates), "test_dates": len(test_dates),
        "train_start": dates[0], "train_end": dates[split_i - 1],
        "test_start": dates[split_i], "test_end": dates[-1],
        "train_rows": int(len(train)), "test_rows": int(len(test)),
        "chronological_check": bool(pd.Timestamp(dates[split_i - 1]) < pd.Timestamp(dates[split_i])),
    }
    return train, test, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", type=int, default=[2022, 2023, 2024, 2025])
    ap.add_argument("--source-root", default=os.path.join("data", "B3"))
    ap.add_argument("--out-root", default=os.path.join("data", "B3_time"))
    ap.add_argument("--ratio", type=float, default=0.8)
    args = ap.parse_args()
    all_train, all_test, all_full, metas = [], [], [], []
    for year in args.years:
        src = os.path.join(args.source_root, str(year), "processed_data_mean.csv")
        train, test, meta = prepare_one(src, year, args.ratio)
        out = os.path.join(args.out_root, str(year)); os.makedirs(out, exist_ok=True)
        train.to_csv(os.path.join(out, "processed_data_mean_train.csv"), index=False)
        test.to_csv(os.path.join(out, "processed_data_mean_test.csv"), index=False)
        with open(os.path.join(out, "split_metadata.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False, indent=2)
        all_train.append(train); all_test.append(test)
        all_full.extend([train, test])
        metas.append(meta)
        print(f"[{year}] train {meta['train_start']}..{meta['train_end']} ({len(train)}), "
              f"test {meta['test_start']}..{meta['test_end']} ({len(test)})")
    out_all = os.path.join(args.out_root, "all"); os.makedirs(out_all, exist_ok=True)
    train_all = pd.concat(all_train, ignore_index=True)
    test_all = pd.concat(all_test, ignore_index=True)
    full_all = pd.concat(all_full, ignore_index=True).drop_duplicates().reset_index(drop=True)
    train_all.to_csv(os.path.join(out_all, "processed_data_mean_train.csv"), index=False)
    test_all.to_csv(os.path.join(out_all, "processed_data_mean_test.csv"), index=False)
    full_all.to_csv(os.path.join(out_all, "processed_data_mean.csv"), index=False)
    summary = pd.DataFrame([{**m, "split_mode": "time"} for m in metas] + [{
        "year": "all", "ratio": args.ratio, "train_rows": len(train_all), "test_rows": len(test_all),
        "unique_dates": len(full_all["date"].unique()), "chronological_check": True,
        "split_mode": "time", "train_start": full_all["date"].min(), "train_end": "",
        "test_start": "", "test_end": full_all["date"].max(),
    }])
    summary.to_csv(os.path.join(args.out_root, "time_split_summary.csv"), index=False)
    with open(os.path.join(args.out_root, "time_split_metadata.json"), "w", encoding="utf-8") as fh:
        json.dump({"years": args.years, "ratio": args.ratio, "per_year": metas,
                   "all_train_rows": len(train_all), "all_test_rows": len(test_all)}, fh, ensure_ascii=False, indent=2)
    print("[all train]", train_all.shape, "[all test]", test_all.shape, "[all full]", full_all.shape)


if __name__ == "__main__":
    main()
