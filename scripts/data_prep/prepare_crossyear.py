#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prepare a cross-year experiment: train 2022-2024, test 2025."""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import argparse, json, os
import pandas as pd

OUT_COLS = ["date", "t_numeric", "latitude", "longitude", "depth", "so", "thetao", "uo", "vo", "time_abs"]


def load_year(path, year):
    d = pd.read_csv(path)
    tcol = next((c for c in ("time", "date", "datetime", "timestamp") if c in d.columns), None)
    if tcol is None:
        raise ValueError("missing time column: " + path)
    d["date"] = pd.to_datetime(d[tcol], errors="coerce").dt.strftime("%Y-%m-%d")
    base = pd.Timestamp(year=int(year), month=3, day=1)
    d["t_numeric"] = (pd.to_datetime(d[tcol], errors="coerce") - base).dt.days
    # Seasonal day index, shared by all years.  This avoids treating 2022->2025
    # as a continuous calendar-time trend.
    d["time_abs"] = d["t_numeric"].astype(float)
    d = d.dropna(subset=["date", "t_numeric", "latitude", "longitude", "depth", "so", "thetao", "uo", "vo"])
    return d[OUT_COLS].sort_values(["date", "latitude", "longitude", "depth"]).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-years", nargs="+", type=int, default=[2022, 2023, 2024])
    ap.add_argument("--test-year", type=int, default=2025)
    ap.add_argument("--source-root", default=os.path.join("data", "B3"))
    ap.add_argument("--out-root", default=os.path.join("data", "B3_crossyear"))
    args = ap.parse_args()
    train_parts = []
    for year in args.train_years:
        p = os.path.join(args.source_root, str(year), "processed_data_mean.csv")
        train_parts.append(load_year(p, year))
    test = load_year(os.path.join(args.source_root, str(args.test_year), "processed_data_mean.csv"), args.test_year)
    train = pd.concat(train_parts, ignore_index=True)
    os.makedirs(args.out_root, exist_ok=True)
    train.to_csv(os.path.join(args.out_root, "processed_data_mean_train.csv"), index=False)
    test.to_csv(os.path.join(args.out_root, "processed_data_mean_test.csv"), index=False)
    test.to_csv(os.path.join(args.out_root, "processed_data_mean.csv"), index=False)
    meta = {
        "train_years": args.train_years, "test_year": args.test_year,
        "train_rows": len(train), "test_rows": len(test),
        "train_dates": sorted(train["date"].unique())[:1] + ["..."],
        "test_dates": sorted(test["date"].unique())[:1] + ["..."],
        "time_feature": "day-of-season t_numeric (0..213), shared across years",
    }
    with open(os.path.join(args.out_root, "crossyear_metadata.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    print("train", train.shape, "test", test.shape)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
