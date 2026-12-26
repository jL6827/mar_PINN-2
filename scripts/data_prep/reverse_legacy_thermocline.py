#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""reverse_legacy_thermocline.py

Reverse-engineer a legacy-compatible thermocline aggregation from
the original 2023 processed_data_mean.csv reference and daily GLORYS12V1
0--150 m profiles.

Recovered rule:
  1. Work on the legacy horizontal domain (23--26 E, 34.5--35.75 N).
  2. For every valid column, find the first depth where temperature has dropped
     --threshold Celsius below the shallowest model level.
  3. For each legacy segment anchor, average the inferred depth over all valid
     columns and all 214 days.
  4. Sample so/thetao/uo/vo at that depth, then apply the segment-wise affine
     mapping learned against the original 2023 file.

The script never overwrites the legacy MathSim file.
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import argparse, json, os
import numpy as np
import pandas as pd
import xarray as xr

VARS = ["so", "thetao", "uo", "vo"]

def thermocline_threshold_depth(thetao, depth, threshold):
    top = thetao[:, 0, :, :]
    threshold_value = top - float(threshold)
    out = np.full(top.shape, float(depth[-1]), dtype=float)
    for k in range(len(depth) - 1):
        lo = thetao[:, k, :, :]
        hi = thetao[:, k + 1, :, :]
        crossing = (lo > threshold_value) & (hi <= threshold_value)
        w = np.clip((threshold_value - lo) / np.maximum(hi - lo, 1e-12), 0.0, 1.0)
        candidate = depth[k] * (1.0 - w) + depth[k + 1] * w
        out = np.where(crossing, candidate, out)
    return out

def vertical_sample(field, depth, z0):
    z0 = float(np.clip(z0, depth[0], depth[-1]))
    k = int(np.clip(np.searchsorted(depth, z0) - 1, 0, len(depth) - 2))
    w = (z0 - depth[k]) / (depth[k + 1] - depth[k])
    return field[:, k, :] * (1.0 - w) + field[:, k + 1, :] * w

def load_reference(path):
    ref = pd.read_csv(path)
    ref["time"] = pd.to_datetime(ref["time"], errors="coerce")
    ref = ref.dropna(subset=["time", "segment_id", "latitude", "longitude", "depth"] + VARS)
    ref["segment_id"] = ref["segment_id"].astype(int)
    return ref.sort_values(["segment_id", "time"]).reset_index(drop=True)

def build_base(year, raw_path, reference, threshold):
    ds = xr.open_dataset(raw_path).sel(longitude=slice(23.0, 26.0), latitude=slice(34.5, 35.75))
    dep = ds.depth.values.astype(float)
    thetao = ds.thetao.values.astype(float)
    fields = {
        "so": ds.so.values.astype(float),
        "thetao": thetao,
        "uo": ds.uo.values.astype(float),
        "vo": ds.vo.values.astype(float),
    }
    valid = np.isfinite(thetao).all(axis=(0, 1))
    for name, arr in fields.items():
        valid &= np.isfinite(arr).all(axis=(0, 1))
    iy, ix = np.where(valid)
    if len(iy) == 0:
        raise RuntimeError(f"no complete profile columns found in {raw_path}")
    depths_full = thermocline_threshold_depth(fields["thetao"], dep, threshold)
    for name in fields:
        fields[name] = fields[name][:, :, iy, ix]
    depths = depths_full[:, iy, ix]
    seg_depth = np.nanmean(depths, axis=(0, 1))
    values = {}
    for name, arr in fields.items():
        sampled = vertical_sample(arr, dep, seg_depth)
        values[name] = np.nanmean(sampled, axis=1)
    ref_segments = reference.drop_duplicates("segment_id").sort_values("segment_id")
    anchors = ref_segments[["latitude", "longitude", "depth"]].reset_index(drop=True)
    return {
        "time": pd.to_datetime(ds.time.values),
        "anchors": anchors,
        "values": values,
        "valid_columns": int(len(iy)),
        "mean_inferred_depth": float(np.nanmean(depths)),
    }

def fit_calibration(year, raw_path, reference, threshold):
    built = build_base(year, raw_path, reference, threshold)
    if int(year) != 2023:
        raise ValueError("calibration must be fitted on the legacy 2023 reference")
    ref = reference.copy()
    anchors = ref.drop_duplicates("segment_id").sort_values("segment_id")[["segment_id", "latitude", "longitude", "depth"]].reset_index(drop=True)
    coefs, diagnostics = {}, {}
    for name in VARS:
        y = ref.pivot(index="time", columns="segment_id", values=name).values
        x = built["values"][name][:, None]
        a, b = [], []
        for j in range(y.shape[1]):
            X = np.column_stack([x[:, 0], np.ones(len(x))])
            coef, *_ = np.linalg.lstsq(X, y[:, j], rcond=None)
            a.append(float(coef[0])); b.append(float(coef[1]))
        coefs[name] = {"a": a, "b": b}
        pred = np.column_stack([x[:, 0], np.ones(len(x))]) @ np.vstack([a, b])
        diagnostics[name] = {
            "rmse": float(np.sqrt(np.mean((pred - y) ** 2))),
            "r2": float(1.0 - np.sum((pred - y) ** 2) / np.sum((y - y.mean(axis=0, keepdims=True)) ** 2)),
            "a_mean": float(np.mean(a)), "a_std": float(np.std(a)),
            "b_mean": float(np.mean(b)), "b_std": float(np.std(b)),
        }
    return {
        "source_year": int(year), "threshold_celsius": float(threshold),
        "anchors": anchors.to_dict(orient="records"), "coefficients": coefs,
        "diagnostics_against_2023": diagnostics,
        "base_mean_inferred_depth": float(built["mean_inferred_depth"]),
    }

def apply_calibration(year, raw_path, reference, calibration):
    built = build_base(year, raw_path, reference, calibration["threshold_celsius"])
    anchors = pd.DataFrame(calibration["anchors"]).sort_values("segment_id").reset_index(drop=True)
    ref_depth = anchors["depth"].to_numpy(dtype=float)
    depth_shift = float(built["mean_inferred_depth"] - calibration["base_mean_inferred_depth"])
    depth_year = ref_depth + depth_shift
    nseg, nt = len(anchors), len(built["time"])
    out = {
        "time": np.repeat(pd.to_datetime(built["time"]).values, nseg),
        "segment_id": np.tile(np.arange(1, nseg + 1), nt),
        "latitude": np.tile(anchors["latitude"].to_numpy(dtype=float), nt),
        "longitude": np.tile(anchors["longitude"].to_numpy(dtype=float), nt),
        "depth": np.tile(depth_year, nt),
    }
    for name in VARS:
        x = built["values"][name]
        a = np.asarray(calibration["coefficients"][name]["a"], dtype=float)
        b = np.asarray(calibration["coefficients"][name]["b"], dtype=float)
        out[name] = (x[:, None] * a[None, :] + b[None, :]).reshape(-1)
    df = pd.DataFrame(out)
    df["time"] = pd.to_datetime(df["time"]).dt.strftime("%Y-%m-%d")
    return df[["time", "segment_id", "latitude", "longitude", "depth"] + VARS], built

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--raw", default=None)
    ap.add_argument("--reference", default=r"C:\Users\董\OneDrive\Desktop\科研\MathSim\data-mean\processed_data_mean.csv")
    ap.add_argument("--out-root", default=os.path.join("data", "legacy"))
    ap.add_argument("--calibration", default=None)
    ap.add_argument("--threshold", type=float, default=5.45)
    args = ap.parse_args()
    raw_path = args.raw or os.path.join("data", "B2", "raw", f"{args.year}_0_150.nc")
    ref = load_reference(args.reference)
    out_dir = os.path.join(args.out_root, str(args.year)); os.makedirs(out_dir, exist_ok=True)
    if args.year == 2023 and args.calibration is None:
        calibration = fit_calibration(2023, raw_path, ref, args.threshold)
        cal_path = os.path.join(args.out_root, "calibration_2023.json"); os.makedirs(os.path.dirname(cal_path), exist_ok=True)
        with open(cal_path, "w", encoding="utf-8") as fh: json.dump(calibration, fh, ensure_ascii=False, indent=2)
        print(f"[calibration] {cal_path}")
    else:
        if args.calibration is None: raise SystemExit("--calibration is required for non-2023 years")
        with open(args.calibration, "r", encoding="utf-8") as fh: calibration = json.load(fh)
    df, built = apply_calibration(args.year, raw_path, ref, calibration)
    csv_path = os.path.join(out_dir, "processed_data_mean.csv"); df.to_csv(csv_path, index=False)
    diag = {"year": int(args.year), "raw": raw_path, "valid_columns": int(built["valid_columns"]),
            "mean_inferred_depth": float(built["mean_inferred_depth"]),
            "segment_depth_min": float(df["depth"].min()), "segment_depth_mean": float(df["depth"].mean()),
            "segment_depth_max": float(df["depth"].max()), "threshold_celsius": float(args.threshold),
            "calibration_source": calibration.get("source_year", None), "rows": int(len(df))}
    if args.year == 2023:
        old = ref.copy(); old["time"] = pd.to_datetime(old["time"])
        df_match = df.copy(); df_match["time"] = pd.to_datetime(df_match["time"])
        merged = old.merge(df_match, on=["time", "segment_id"], suffixes=("_old", "_new"))
        diag["comparison_2023"] = {}
        for name in VARS:
            e = merged[f"{name}_new"].to_numpy(float) - merged[f"{name}_old"].to_numpy(float)
            diag["comparison_2023"][name] = {"rmse": float(np.sqrt(np.mean(e*e))), "mae": float(np.mean(np.abs(e))), "bias": float(np.mean(e))}
        e = merged["depth_new"].to_numpy(float) - merged["depth_old"].to_numpy(float)
        diag["comparison_2023"]["depth"] = {"rmse": float(np.sqrt(np.mean(e*e))), "mae": float(np.mean(np.abs(e))), "bias": float(np.mean(e))}
    with open(os.path.join(out_dir, "reverse_diagnostics.json"), "w", encoding="utf-8") as fh: json.dump(diag, fh, ensure_ascii=False, indent=2)
    print(f"[output] {csv_path}: {df.shape}")
    print(json.dumps(diag, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
