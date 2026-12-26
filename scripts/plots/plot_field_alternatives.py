#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Create several beautiful alternative velocity-field plots for one B3 run."""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import argparse, os, shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "figure.facecolor": "white",
    "axes.facecolor": "#f7f9fb",
    "savefig.facecolor": "white",
})


def _find_date_col(df):
    for c in ["date_str", "date", "time"]:
        if c in df.columns:
            return c
    raise SystemExit("prediction CSV has no date/time column")


def _r2(y, yp):
    y = np.asarray(y, dtype=float); yp = np.asarray(yp, dtype=float)
    den = np.sum((y - y.mean()) ** 2)
    if den <= 0 or len(y) < 3:
        return np.nan
    return 1.0 - np.sum((yp - y) ** 2) / den


def _date_metrics(df):
    col = _find_date_col(df)
    dates = pd.to_datetime(df[col], errors="coerce").dt.normalize()
    rows = []
    for d, x in df.assign(_date=dates).groupby("_date"):
        if len(x) < 8:
            continue
        ut = x.u_true.to_numpy(float); vt = x.v_true.to_numpy(float)
        up = x.u_pred.to_numpy(float); vp = x.v_pred.to_numpy(float)
        rows.append({
            "date": d,
            "n": len(x),
            "R2_u": _r2(ut, up),
            "R2_v": _r2(vt, vp),
            "vector_MAE": float(np.mean(np.hypot(up - ut, vp - vt))),
        })
    out = pd.DataFrame(rows)
    if len(out) == 0:
        raise SystemExit("no date has enough points for field plots")
    med = float(out.vector_MAE.median())
    med = med if med > 0 else 1.0
    out["score"] = 0.6 * (out.R2_u.fillna(-1.0) + out.R2_v.fillna(-1.0)) / 2.0 - 0.4 * out.vector_MAE / med
    return out.sort_values("date").reset_index(drop=True)


def _choose_good_dates(df, requested=None, n_dates=3, min_gap=14):
    metrics = _date_metrics(df)
    if requested:
        target = pd.Timestamp(requested).normalize()
        if target in set(metrics.date):
            metrics["selected"] = metrics.date == target
            return [target.strftime("%Y-%m-%d")], metrics
        nearest = metrics.iloc[(metrics.date - target).abs().argsort().iloc[0]].date
        metrics["selected"] = metrics.date == nearest
        return [nearest.strftime("%Y-%m-%d")], metrics
    ranked = metrics.sort_values(["score", "vector_MAE"], ascending=[False, True])
    selected = []
    for _, row in ranked.iterrows():
        d = pd.Timestamp(row.date)
        if all(abs((d - pd.Timestamp(x)).days) >= int(min_gap) for x in selected):
            selected.append(d.strftime("%Y-%m-%d"))
        if len(selected) >= int(n_dates):
            break
    if len(selected) < int(n_dates):
        for d in ranked.date.tolist():
            ds = pd.Timestamp(d).strftime("%Y-%m-%d")
            if ds not in selected:
                selected.append(ds)
            if len(selected) >= int(n_dates):
                break
    selected = sorted(selected)
    metrics["selected"] = metrics.date.dt.strftime("%Y-%m-%d").isin(selected)
    return selected, metrics


def _choose_date(df, requested=None):
    dates, _ = _choose_good_dates(df, requested=requested, n_dates=1, min_gap=0)
    return dates[0]


def _grid(df, nx=320, ny=240):
    lon = df["longitude"].to_numpy(float)
    lat = df["latitude"].to_numpy(float)
    xi = np.linspace(np.nanmin(lon), np.nanmax(lon), nx)
    yi = np.linspace(np.nanmin(lat), np.nanmax(lat), ny)
    X, Y = np.meshgrid(xi, yi)
    return X, Y


def _interp(df, X, Y, value_col, method="linear"):
    from scipy.interpolate import griddata
    pts = df[["longitude", "latitude"]].to_numpy(float)
    vals = df[value_col].to_numpy(float)
    Z = griddata(pts, vals, (X, Y), method=method)
    if np.isnan(Z).any():
        Zn = griddata(pts, vals, (X, Y), method="nearest")
        Z = np.where(np.isfinite(Z), Z, Zn)
    return Z


def _save(fig, path, dpi=260):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print("[saved]", path)


def _speed_fields(pred, X, Y):
    up = _interp(pred, X, Y, "u_pred")
    vp = _interp(pred, X, Y, "v_pred")
    ut = _interp(pred, X, Y, "u_true")
    vt = _interp(pred, X, Y, "v_true")
    return up, vp, ut, vt, np.hypot(up, vp), np.hypot(ut, vt)


def _plot_quiver(pred, outdir, date, X, Y):
    up, vp, ut, vt, sp, st = _speed_fields(pred, X, Y)
    fig, ax = plt.subplots(figsize=(10, 7.5), constrained_layout=True)
    vmin, vmax = np.nanpercentile(sp, 2), np.nanpercentile(sp, 98)
    cf = ax.contourf(X, Y, sp, levels=32, cmap="turbo", vmin=vmin, vmax=vmax)
    step = max(1, len(X) // 28)
    ax.quiver(X[::step, ::step], Y[::step, ::step], up[::step, ::step], vp[::step, ::step],
              color="white", pivot="middle", scale_units="xy", angles="xy", width=0.003,
              edgecolor="#222222", linewidth=0.25)
    fig.colorbar(cf, ax=ax, label="predicted speed (m/s)")
    ax.set_title(f"B3 predicted velocity field — {date}")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_aspect("equal", adjustable="box")
    _save(fig, os.path.join(outdir, "field_A_filled_contour_quiver.png"))


def _safe_limits(*arrays):
    vals = np.concatenate([np.asarray(a, dtype=float).ravel() for a in arrays])
    vals = vals[np.isfinite(vals)]
    return np.nanpercentile(vals, 2), np.nanpercentile(vals, 98)


def _draw_speed_quiver(ax, X, Y, speed, u, v, title, vmin, vmax, scale):
    cf = ax.contourf(X, Y, speed, levels=32, cmap="turbo", vmin=vmin, vmax=vmax)
    step = max(1, len(X) // 28)
    q = ax.quiver(X[::step, ::step], Y[::step, ::step], u[::step, ::step], v[::step, ::step],
                  color="white", pivot="middle", scale_units="xy", angles="xy",
                  scale=scale, width=0.003, edgecolor="#222222", linewidth=0.25)
    ax.quiverkey(q, 0.88, 1.02, 0.1, "0.1 m/s", labelpos="E", coordinates="axes")
    ax.set_title(title)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_aspect("equal", adjustable="box")
    return cf


def _plot_truth_vs_pred_speed(pred, outdir, date, X, Y, suffix=""):
    up, vp, ut, vt, sp, st = _speed_fields(pred, X, Y)
    vmin, vmax = _safe_limits(st, sp)
    xspan = float(np.nanmax(X) - np.nanmin(X))
    scale = max(float(np.nanmax([np.nanmax(st), np.nanmax(sp)])) / (0.14 * xspan), 1e-6)
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), constrained_layout=True)
    cf1 = _draw_speed_quiver(axes[0], X, Y, st, ut, vt, f"TRUE speed + flow — {date}", vmin, vmax, scale)
    cf2 = _draw_speed_quiver(axes[1], X, Y, sp, up, vp, f"PREDICTED speed + flow — {date}", vmin, vmax, scale)
    fig.colorbar(cf1, ax=axes[0], shrink=0.88, pad=0.02, label="speed (m/s)")
    fig.colorbar(cf2, ax=axes[1], shrink=0.88, pad=0.02, label="speed (m/s)")
    err = float(np.nanmean(np.hypot(up - ut, vp - vt)))
    fig.suptitle(f"Truth vs prediction velocity field — {date}   vector MAE={err:.4f} m/s", fontsize=15, fontweight="bold")
    path = os.path.join(outdir, f"field_H_truth_vs_pred_speed{suffix}.png")
    _save(fig, path)
    return path


def _plot_truth_vs_pred_components(pred, outdir, date, X, Y, suffix=""):
    up, vp, ut, vt, sp, st = _speed_fields(pred, X, Y)
    rows = [
        (ut, up, "u", "RdBu_r"),
        (vt, vp, "v", "RdBu_r"),
        (st, sp, "speed", "turbo"),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(15, 16), constrained_layout=True)
    for row, (true, ppp, name, cmap) in enumerate(rows):
        if name == "speed":
            vmin, vmax = _safe_limits(true, ppp)
        else:
            lim = float(np.nanpercentile(np.abs(np.concatenate([true.ravel(), ppp.ravel()])), 98))
            vmin, vmax = -lim, lim
        for col, (arr, label) in enumerate([(true, "TRUE"), (ppp, "PREDICTED")]):
            ax = axes[row, col]
            cf = ax.contourf(X, Y, arr, levels=32, cmap=cmap, vmin=vmin, vmax=vmax)
            fig.colorbar(cf, ax=ax, shrink=0.9, pad=0.02, label="m/s")
            ax.set_title(f"{label} {name} — {date}")
            ax.set_xlabel("Longitude (°E)")
            ax.set_ylabel("Latitude (°N)")
            ax.set_aspect("equal", adjustable="box")
    fig.suptitle(f"Truth vs prediction components — {date}", fontsize=15, fontweight="bold")
    path = os.path.join(outdir, f"field_I_truth_vs_pred_components{suffix}.png")
    _save(fig, path)
    return path


def _plot_stream(pred, outdir, date, X, Y):
    up, vp, ut, vt, sp, st = _speed_fields(pred, X, Y)
    fig, ax = plt.subplots(figsize=(10, 7.5), constrained_layout=True)
    cf = ax.contourf(X, Y, sp, levels=32, cmap="cividis")
    ax.streamplot(X, Y, up, vp, color="white", linewidth=0.7, density=1.4, arrowsize=0.8)
    fig.colorbar(cf, ax=ax, label="predicted speed (m/s)")
    ax.set_title(f"B3 streamline style — {date}")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_aspect("equal", adjustable="box")
    _save(fig, os.path.join(outdir, "field_B_streamplot.png"))


def _plot_components(pred, outdir, date, X, Y):
    up, vp, ut, vt, sp, st = _speed_fields(pred, X, Y)
    err = np.hypot(up - ut, vp - vt)
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), constrained_layout=True)
    panels = [
        (up, "u prediction", "RdBu_r"),
        (vp, "v prediction", "RdBu_r"),
        (sp, "predicted speed", "turbo"),
        (err, "vector error", "magma"),
    ]
    for ax, (arr, title, cmap) in zip(axes.ravel(), panels):
        vmin, vmax = np.nanpercentile(arr, 2), np.nanpercentile(arr, 98)
        cf = ax.contourf(X, Y, arr, levels=32, cmap=cmap, vmin=vmin, vmax=vmax)
        fig.colorbar(cf, ax=ax, shrink=0.9, pad=0.02, label="m/s")
        ax.set_title(title)
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        ax.set_aspect("equal", adjustable="box")
    fig.suptitle(f"B3 velocity components and error — {date}", fontsize=14, fontweight="bold")
    _save(fig, os.path.join(outdir, "field_C_components_and_error.png"))


def _plot_error(pred, outdir, date, X, Y):
    up, vp, ut, vt, sp, st = _speed_fields(pred, X, Y)
    signed = sp - st
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), constrained_layout=True)
    for ax, arr, title, cmap in [
        (axes[0], signed, "signed speed error (pred - true)", "coolwarm"),
        (axes[1], np.hypot(up - ut, vp - vt), "absolute vector error", "magma"),
    ]:
        vmax = np.nanpercentile(np.abs(arr), 98)
        lim = (-vmax, vmax) if "signed" in title else (0, vmax)
        cf = ax.contourf(X, Y, arr, levels=32, cmap=cmap, vmin=lim[0], vmax=lim[1])
        fig.colorbar(cf, ax=ax, label="m/s")
        ax.set_title(title)
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        ax.set_aspect("equal", adjustable="box")
    fig.suptitle(f"B3 velocity error fields — {date}", fontsize=14, fontweight="bold")
    _save(fig, os.path.join(outdir, "field_D_error_alternatives.png"))


def _plot_3d(pred, outdir, date, X, Y):
    up, vp, ut, vt, sp, st = _speed_fields(pred, X, Y)
    fig = plt.figure(figsize=(11, 8), constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(X, Y, np.ma.masked_invalid(sp), cmap="turbo", linewidth=0, antialiased=True)
    fig.colorbar(surf, ax=ax, shrink=0.62, pad=0.08, label="speed (m/s)")
    ax.set_title(f"B3 predicted speed surface — {date}")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_zlabel("Speed (m/s)")
    ax.view_init(elev=28, azim=-130)
    _save(fig, os.path.join(outdir, "field_E_speed_surface_3d.png"))


def _plot_styles(pred, outdir, date, X, Y):
    up, vp, ut, vt, sp, st = _speed_fields(pred, X, Y)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.8), constrained_layout=True)
    vmin, vmax = np.nanpercentile(sp, 2), np.nanpercentile(sp, 98)
    cf1 = axes[0].pcolormesh(X, Y, sp, cmap="turbo", shading="auto", vmin=vmin, vmax=vmax)
    fig.colorbar(cf1, ax=axes[0], label="speed (m/s)")
    axes[0].set_title("风格 A: pcolormesh")
    cf2 = axes[1].contourf(X, Y, sp, levels=32, cmap="Spectral_r", vmin=vmin, vmax=vmax)
    fig.colorbar(cf2, ax=axes[1], label="speed (m/s)")
    axes[1].set_title("风格 B: filled contour")
    axes[2].contour(X, Y, sp, levels=16, cmap="viridis")
    axes[2].set_title("风格 C: contour lines")
    for ax in axes:
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        ax.set_aspect("equal", adjustable="box")
    fig.suptitle(f"B3 field visual alternatives — {date}", fontsize=14, fontweight="bold")
    _save(fig, os.path.join(outdir, "field_F_visual_styles.png"))


def _plot_period_mean(pred, outdir, X, Y):
    agg = pred.groupby(["longitude", "latitude"], as_index=False)[["u_pred", "v_pred", "u_true", "v_true"]].mean()
    up = _interp(agg, X, Y, "u_pred")
    vp = _interp(agg, X, Y, "v_pred")
    sp = np.hypot(up, vp)
    fig, ax = plt.subplots(figsize=(10, 7.5), constrained_layout=True)
    cf = ax.contourf(X, Y, sp, levels=32, cmap="turbo")
    step = max(1, len(X)//28)
    ax.quiver(X[::step,::step], Y[::step,::step], up[::step,::step], vp[::step,::step],
              color="white", pivot="middle", scale_units="xy", angles="xy", width=0.003,
              edgecolor="#222222", linewidth=0.25)
    fig.colorbar(cf, ax=ax, label="period-mean speed (m/s)")
    ax.set_title("B3 period-mean velocity field")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_aspect("equal", adjustable="box")
    _save(fig, os.path.join(outdir, "field_G_period_mean_quiver.png"))


def main():
    ap = argparse.ArgumentParser(description="Plot multiple alternative B3 velocity fields")
    ap.add_argument("--run", required=True, help="run directory containing full_prediction.csv")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--date", default=None, help="one explicit YYYY-MM-DD")
    ap.add_argument("--num-dates", type=int, default=3, help="number of automatically chosen good dates")
    ap.add_argument("--min-date-gap", type=int, default=14, help="minimum day gap between chosen dates")
    ap.add_argument("--grid-nx", type=int, default=320)
    ap.add_argument("--grid-ny", type=int, default=240)
    args = ap.parse_args()
    full_field = os.path.join(args.run, "full_field_prediction.csv")
    pred_path = full_field if os.path.exists(full_field) else os.path.join(args.run, "full_prediction.csv")
    if not os.path.exists(pred_path):
        raise SystemExit("missing " + pred_path)
    pred = pd.read_csv(pred_path)
    selected_dates, date_metrics = _choose_good_dates(
        pred, requested=args.date, n_dates=args.num_dates, min_gap=args.min_date_gap
    )
    outdir = args.outdir or os.path.join(args.run, "fig_fields")
    os.makedirs(outdir, exist_ok=True)
    date_metrics.to_csv(os.path.join(outdir, "field_good_dates.csv"), index=False)
    dcol = _find_date_col(pred)
    X, Y = _grid(pred, args.grid_nx, args.grid_ny)
    date = selected_dates[0]
    mask = pd.to_datetime(pred[dcol], errors="coerce").dt.strftime("%Y-%m-%d") == date
    sel = pred.loc[mask].copy()
    if len(sel) < 4:
        raise SystemExit("too few points for date " + date)
    # Keep A-G on the best date for backward compatibility.
    _plot_quiver(sel, outdir, date, X, Y)
    _plot_stream(sel, outdir, date, X, Y)
    _plot_components(sel, outdir, date, X, Y)
    _plot_error(sel, outdir, date, X, Y)
    _plot_3d(sel, outdir, date, X, Y)
    _plot_styles(sel, outdir, date, X, Y)
    _plot_period_mean(pred, outdir, X, Y)
    # H/I are generated for every automatically selected good date.
    for i, date in enumerate(selected_dates):
        mask = pd.to_datetime(pred[dcol], errors="coerce").dt.strftime("%Y-%m-%d") == date
        sel = pred.loc[mask].copy()
        if len(sel) < 4:
            continue
        suffix = "_" + date
        h_path = _plot_truth_vs_pred_speed(sel, outdir, date, X, Y, suffix=suffix)
        i_path = _plot_truth_vs_pred_components(sel, outdir, date, X, Y, suffix=suffix)
        if i == 0:
            shutil.copyfile(h_path, os.path.join(outdir, "field_H_truth_vs_pred_speed.png"))
            shutil.copyfile(i_path, os.path.join(outdir, "field_I_truth_vs_pred_components.png"))
    print("[selected good dates]", selected_dates)


if __name__ == "__main__":
    main()
