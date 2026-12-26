#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export GLORYS 0-150 m NetCDF raw fields to compact XLSX workbooks.

Layout for each year workbook:
  metadata          dataset attributes and dimensions
  grid_index        point_id, latitude, longitude
  time_depth_index  row_id, time_index, time, depth_index, depth
  thetao/so/uo/vo   matrix: time_index, depth_index, p0001 ... pNNNN

The matrix layout avoids Excel's 1,048,576-row sheet limit: one sheet holds
all time-depth combinations as rows and all horizontal grid columns.
"""
import argparse, os
import numpy as np
import xarray as xr
import xlsxwriter

VARS = ["thetao", "so", "uo", "vo"]

def finite_or_none(values):
    return [None if not np.isfinite(v) else float(v) for v in values]

def export_year(raw_path, out_path):
    ds = xr.open_dataset(raw_path)
    if ds.latitude.values[0] > ds.latitude.values[-1]:
        ds = ds.sortby("latitude")
    if ds.longitude.values[0] > ds.longitude.values[-1]:
        ds = ds.sortby("longitude")
    nt, nz, ny, nx = ds.thetao.shape
    lat = ds.latitude.values.astype(float)
    lon = ds.longitude.values.astype(float)
    dep = ds.depth.values.astype(float)
    times = np.asarray(ds.time.values)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    wb = xlsxwriter.Workbook(out_path, {"constant_memory": True, "strings_to_numbers": False})
    ws = wb.add_worksheet("metadata")
    ws.write_row(0, 0, ["key", "value"])
    meta = [
        ("source_file", os.path.abspath(raw_path)),
        ("time_count", nt),
        ("depth_count", nz),
        ("latitude_count", ny),
        ("longitude_count", nx),
        ("point_count", ny * nx),
        ("row_count_per_variable", nt * nz),
        ("time_start", str(times[0])[:19]),
        ("time_end", str(times[-1])[:19]),
        ("depth_min", float(dep.min())),
        ("depth_max", float(dep.max())),
    ]
    for r, row in enumerate(meta, start=1):
        ws.write_row(r, 0, row)
    for c, name in enumerate(VARS):
        attrs = ds[name].attrs
        ws.write_row(len(meta) + 3 + c, 0, [name + "_units", str(attrs.get("units", ""))])
        ws.write_row(len(meta) + 3 + c, 2, [name + "_long_name", str(attrs.get("long_name", ""))])

    ws = wb.add_worksheet("grid_index")
    ws.write_row(0, 0, ["point_id", "latitude", "longitude"])
    pid = 0
    for iy in range(ny):
        for ix in range(nx):
            pid += 1
            ws.write_row(pid, 0, [pid, float(lat[iy]), float(lon[ix])])

    ws = wb.add_worksheet("time_depth_index")
    ws.write_row(0, 0, ["row_id", "time_index", "time", "depth_index", "depth"])
    row_id = 0
    for it in range(nt):
        for iz in range(nz):
            row_id += 1
            ws.write_row(row_id, 0, [row_id, it + 1, str(times[it])[:19], iz + 1, float(dep[iz])])

    for var in VARS:
        ws = wb.add_worksheet(var)
        header = ["time_index", "depth_index"] + ["p%04d" % (i + 1) for i in range(ny * nx)]
        ws.write_row(0, 0, header)
        arr = np.asarray(ds[var].values).reshape(nt * nz, ny * nx)
        for r in range(nt * nz):
            it = r // nz + 1
            iz = r % nz + 1
            ws.write_row(r + 1, 0, [it, iz] + finite_or_none(arr[r]))
        ws.freeze_panes(1, 2)
        print(f"  {var}: {nt*nz} rows x {ny*nx} columns", flush=True)
    wb.close()
    ds.close()
    print(f"[saved] {out_path} ({os.path.getsize(out_path)/1024/1024:.1f} MB)", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", type=int, default=[2022, 2023, 2024, 2025])
    ap.add_argument("--raw-dir", default=os.path.join("data", "B2", "raw"))
    ap.add_argument("--out-dir", default=os.path.join("data", "xlsx", "raw"))
    args = ap.parse_args()
    for year in args.years:
        raw = os.path.join(args.raw_dir, f"{year}_0_150.nc")
        out = os.path.join(args.out_dir, f"{year}_raw_0_150.xlsx")
        print(f"[year {year}] {raw} -> {out}", flush=True)
        export_year(raw, out)

if __name__ == "__main__":
    main()
