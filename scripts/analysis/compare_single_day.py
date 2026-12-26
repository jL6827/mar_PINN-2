#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Take ONE day from the training set, run the trained model on it, and compare
the predicted velocity field with the observed (true) field.

Pipeline mirrors training exactly:
  * read the full training CSV (so the MinMax scaler is fitted on the same rows
    as during training, and `time` is the same absolute seconds axis),
  * select the rows of the requested date AFTER normalisation,
  * load `model_final.pt` into the same architecture used by train_reproduction.py,
  * forward pass, metrics, field maps.

Outputs (default: <run-dir>/day_compare):
  day_predictions_<date>.csv      per-station true/pred values
  field_uv_<date>.png             u and v: true / pred / error field maps
  field_speed_vectors_<date>.png  speed + vectors, true vs pred, vector error
  scatter_depth_<date>.png        pred-vs-true scatter and velocity-vs-depth views
  metrics_<date>.json / .txt      day metrics + distribution over all training days
"""
import os as _os
import sys as _sys

try:
    _sys.stdout.reconfigure(encoding="utf-8")
    _sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import griddata

from core.config import ModelConfig
from core.data_loader import _ensure_time_column, load_csv_data_from_df
from core.physics_model import EnhancedPhysicsInformedThermocline
from core.compute_approximate_velocity import compute_velocity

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


# ---------------------------------------------------------------- metrics
def _metrics(true, pred):
    true = np.asarray(true, dtype=float)
    pred = np.asarray(pred, dtype=float)
    err = pred - true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))
    ss_res = float(np.sum((true - pred) ** 2))
    ss_tot = float(np.sum((true - np.mean(true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    corr = float(np.corrcoef(true, pred)[0, 1]) if np.std(true) > 0 and np.std(pred) > 0 else float("nan")
    return {"mae": mae, "rmse": rmse, "bias": bias, "r2": r2, "corr": corr}


def _vector_metrics(ut, vt, up, vp):
    st = np.hypot(ut, vt)
    sp = np.hypot(up, vp)
    err = np.hypot(up - ut, vp - vt)
    nt = st + 1e-12
    npd = sp + 1e-12
    cos = (ut * up + vt * vp) / (nt * npd)
    mask = st > 0.005
    ang_t = np.arctan2(vt[mask], ut[mask])
    ang_p = np.arctan2(vp[mask], up[mask])
    d = np.abs(ang_p - ang_t)
    d = np.minimum(d, 2 * np.pi - d)
    return {
        "vector_rmse": float(np.sqrt(np.mean(err ** 2))),
        "vector_mae": float(np.mean(err)),
        "mean_cosine": float(np.mean(cos)),
        "median_cosine": float(np.median(cos)),
        "direction_mae_deg": float(np.degrees(np.mean(d))) if mask.any() else float("nan"),
        "speed_rmse": float(np.sqrt(np.mean((sp - st) ** 2))),
        "true_speed_mean": float(np.mean(st)),
        "pred_speed_mean": float(np.mean(sp)),
    }


# ---------------------------------------------------------------- model
def build_model(run_dir, scaler_mgr, device="cpu"):
    ckpt = torch.load(os.path.join(run_dir, "model_final.pt"), map_location="cpu")
    # reproduce the exact architecture of scripts/training/train_reproduction.py
    layers = 5
    for key in ckpt:
        if key.startswith("main_net.") and key.endswith(".weight") and ckpt[key].dim() == 2:
            if ckpt[key].shape[0] == 12:  # final Linear(128 -> 12) sits after the SIREN stack
                ckpt_layers = int(key.split(".")[1])  # 0-based module index of the last layer
                layers = ckpt_layers  # n_hidden SIREN layers + 1 Linear
    config = ModelConfig(
        Ro=0.024, omega_0=30.0, use_scaler=True, scaler_mgr=scaler_mgr,
        depth_scaler=scaler_mgr.depth_scaler, velocity_scale=1.0, grad_clip=10.0,
        b0_mode="const", hidden_width=128, hidden_layers=layers,
    )
    model = EnhancedPhysicsInformedThermocline(config).to(device)
    model.load_state_dict(ckpt, strict=True)
    model.eval()
    return model, layers


@torch.no_grad()
def predict(model, x, y, z, t):
    (u, v, _u_bar, _v_bar, _theta, _eta, Z0,
     _P, _g1, _g2, _h1, _h2, _c2, _c3) = compute_velocity(model, x, y, z, t)
    return (u.detach().cpu().numpy().ravel(),
            v.detach().cpu().numpy().ravel(),
            Z0.detach().cpu().numpy().ravel())


# ---------------------------------------------------------------- plotting helpers
def _interp(lon, lat, val, X, Y):
    Z = griddata((lon, lat), val, (X, Y), method="linear")
    Zn = griddata((lon, lat), val, (X, Y), method="nearest")
    return np.where(np.isfinite(Z), Z, Zn)


def _field_axes(lon, lat, n=320):
    x = np.linspace(lon.min(), lon.max(), n)
    y = np.linspace(lat.min(), lat.max(), max(80, int(n * 0.42)))
    return np.meshgrid(x, y)


def _decorate(ax, lon, lat):
    ax.scatter(lon, lat, s=9, facecolors="none", edgecolors="#333333", linewidths=0.45, alpha=0.75, zorder=5)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_aspect("equal", adjustable="box")


def plot_uv_fields(df, date, out_png):
    X, Y = _field_axes(df.longitude.values, df.latitude.values)
    lon, lat = df.longitude.values, df.latitude.values

    def f(col):
        return _interp(lon, lat, df[col].values, X, Y)

    panels = [
        ("Zonal velocity u", "uo_true", "u_pred", "u_err"),
        ("Meridional velocity v", "vo_true", "v_pred", "v_err"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(17.0, 5.9), constrained_layout=True)
    for r, (label, tc, pc, ec) in enumerate(panels):
        arr_t, arr_p, arr_e = f(tc), f(pc), f(ec)
        vmin = float(np.nanpercentile(np.concatenate([arr_t, arr_p]), 1))
        vmax = float(np.nanpercentile(np.concatenate([arr_t, arr_p]), 99))
        emax = float(np.nanpercentile(np.abs(arr_e), 98)) or 1e-6
        m = _metrics(df[tc].values, df[pc].values)
        for c, (arr, title, cmap, lo, hi) in enumerate([
            (arr_t, "Observed (truth)", "RdBu_r", vmin, vmax),
            (arr_p, "PINN prediction", "RdBu_r", vmin, vmax),
            (arr_e, f"Error (pred − truth)   RMSE={m['rmse']:.4f} m/s", "PuOr_r", -emax, emax),
        ]):
            ax = axes[r, c]
            cf = ax.contourf(X, Y, arr, levels=np.linspace(lo, hi, 41), cmap=cmap, vmin=lo, vmax=hi, extend="both")
            cb = fig.colorbar(cf, ax=ax, fraction=0.030, pad=0.012)
            cb.ax.tick_params(labelsize=7)
            cb.set_label("m/s", fontsize=8)
            ax.set_title(title, fontsize=10)
            _decorate(ax, lon, lat)
            ax.tick_params(labelsize=8)
            if r == 0:
                ax.set_xlabel("")
        axes[r, 0].set_ylabel(f"{label} (m/s)\nLatitude (°N)")
    fig.suptitle(f"B3 2023 — training-set day {date}: velocity field, model vs observation "
                 f"(sampled at each station's thermocline depth)", fontsize=13, fontweight="bold")
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return out_png


def plot_speed_vectors(df, date, out_png):
    X, Y = _field_axes(df.longitude.values, df.latitude.values)
    lon, lat = df.longitude.values, df.latitude.values
    up, vp = df.u_pred.values, df.v_pred.values
    ut, vt = df.uo_true.values, df.vo_true.values
    sp_t = np.hypot(ut, vt)
    sp_p = np.hypot(up, vp)
    err = np.hypot(up - ut, vp - vt)

    def f(v):
        return _interp(lon, lat, v, X, Y)

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.0), constrained_layout=True)
    vmax = float(np.nanpercentile(np.concatenate([sp_t, sp_p]), 98))
    qscale = 0.30
    for ax, arr, uu, vv, title in [
        (axes[0], f(sp_t), ut, vt, "Observed: speed + vectors"),
        (axes[1], f(sp_p), up, vp, "PINN: speed + vectors"),
    ]:
        cf = ax.contourf(X, Y, arr, levels=np.linspace(0, vmax, 33), cmap="turbo", vmin=0, vmax=vmax, extend="max")
        cb = fig.colorbar(cf, ax=ax, fraction=0.030, pad=0.012)
        cb.set_label("speed (m/s)", fontsize=8)
        cb.ax.tick_params(labelsize=7)
        ax.quiver(lon, lat, uu, vv, color="k", pivot="middle", angles="xy",
                  scale_units="xy", scale=qscale, width=0.0035, zorder=6)
        ax.set_title(title, fontsize=10)
        _decorate(ax, lon, lat)
        ax.tick_params(labelsize=8)
    emax = float(np.nanpercentile(err, 90)) or 1e-6
    cf = axes[2].contourf(X, Y, f(err), levels=np.linspace(0, emax, 33), cmap="magma", vmin=0, vmax=emax, extend="max")
    cb = fig.colorbar(cf, ax=axes[2], fraction=0.030, pad=0.012)
    cb.set_label("|Δu| (m/s)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    axes[2].quiver(lon, lat, up - ut, vp - vt, color="#00e5ff", pivot="middle", angles="xy",
                   scale_units="xy", scale=qscale, width=0.0035, zorder=6)
    axes[2].set_title("Vector error (cyan arrows: pred − truth)", fontsize=10)
    _decorate(axes[2], lon, lat)
    axes[2].tick_params(labelsize=8)
    fig.suptitle(f"B3 2023 — day {date}: speed and velocity vectors "
                 f"(RMSE(u)={_metrics(ut, up)['rmse']:.4f}, RMSE(v)={_metrics(vt, vp)['rmse']:.4f} m/s)",
                 fontsize=13, fontweight="bold")
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return out_png


def plot_scatter_depth(df, date, out_png):
    ut, vt = df.uo_true.values, df.vo_true.values
    up, vp = df.u_pred.values, df.v_pred.values
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.5), constrained_layout=True)

    for ax, t, p, name in [(axes[0, 0], ut, up, "u"), (axes[0, 1], vt, vp, "v")]:
        m = _metrics(t, p)
        ax.scatter(t, p, s=26, alpha=0.65, c="#1f77b4", edgecolors="k", linewidths=0.3)
        lim = [min(t.min(), p.min()), max(t.max(), p.max())]
        ax.plot(lim, lim, "r--", lw=1.3, label="1:1")
        ax.set_xlabel(f"observed {name} (m/s)")
        ax.set_ylabel(f"predicted {name} (m/s)")
        ax.set_title(f"{name}: MAE={m['mae']:.4f}, RMSE={m['rmse']:.4f}, R²={m['r2']:.3f}")
        ax.grid(alpha=0.3, ls=":")
        ax.legend(fontsize=8, loc="upper left")

    for ax, t, p, name in [(axes[1, 0], ut, up, "u"), (axes[1, 1], vt, vp, "v")]:
        ax.scatter(df.depth, t, s=24, c="k", alpha=0.55, label="observed", zorder=3)
        ax.scatter(df.depth, p, s=24, c="#d62728", alpha=0.55, marker="^", label="PINN", zorder=4)
        ax.set_xlabel("depth of the station = thermocline depth (m)")
        ax.set_ylabel(f"{name} (m/s)")
        ax.set_title(f"{name} vs depth")
        ax.grid(alpha=0.3, ls=":")
        ax.legend(fontsize=8)

    fig.suptitle(f"B3 2023 — day {date}: pointwise agreement and vertical structure",
                 fontsize=14, fontweight="bold")
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return out_png


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=os.path.join("outputs", "B3_time", "2023", "reproduction"))
    ap.add_argument("--train-csv", default=os.path.join("data", "B3_time", "2023", "processed_data_mean_train.csv"))
    ap.add_argument("--test-csv", default=os.path.join("data", "B3_time", "2023", "processed_data_mean_test.csv"))
    ap.add_argument("--date", default=None, help="YYYY-MM-DD; default = middle day of the training set")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    run_dir = _os.path.abspath(args.run_dir)
    outdir = _os.path.abspath(args.outdir) if args.outdir else _os.path.join(run_dir, "day_compare")
    os.makedirs(outdir, exist_ok=True)

    # ---- full training set, exactly as in training (scaler fitted on all rows)
    train_df = pd.read_csv(args.train_csv)
    t, x, y, z, u_true, v_true, scaler_mgr, original_df = load_csv_data_from_df(
        train_df, device="cpu", fit_scaler=True
    )
    dates = sorted(original_df["date"].unique())
    date = args.date or dates[len(dates) // 2]
    assert date in dates, f"{date} not in training set ({dates[0]} .. {dates[-1]})"

    model, n_layers = build_model(run_dir, scaler_mgr)
    print(f"loaded {os.path.join(run_dir, 'model_final.pt')}  (hidden_layers={n_layers}, "
          f"Ro={model.Ro.item():.6f}, B0={model.B0_scalar.item():.6f}, B1={model.B1_scalar.item():.6f})")

    # ---- sanity check: reproduce the saved test-set predictions
    test_check = {}
    test_csv_pred = os.path.join(run_dir, "full_prediction.csv")
    if os.path.exists(test_csv_pred) and os.path.exists(args.test_csv):
        test_df = pd.read_csv(args.test_csv)
        tt, xt, yt, zt, ut_test, vt_test, _, _ = load_csv_data_from_df(
            test_df, device="cpu", scaler_mgr=scaler_mgr, fit_scaler=False
        )
        up_t, vp_t, _ = predict(model, xt, yt, zt, tt)
        saved = pd.read_csv(test_csv_pred)
        n = min(len(saved), len(up_t))
        su, sv = saved["u_true"].values[:n], saved["v_true"].values[:n]
        su_p, sv_p = saved["u_pred"].values[:n], saved["v_pred"].values[:n]
        test_check = {
            "n_rows": int(n),
            "max_abs_diff_u": float(np.max(np.abs(su_p - up_t[:n]))),
            "max_abs_diff_v": float(np.max(np.abs(sv_p - vp_t[:n]))),
            "saved_test_u_mae": float(np.mean(np.abs(su_p - su))),
            "recomputed_test_u_mae": float(np.mean(np.abs(up_t[:n] - su))),
            "saved_test_u_rmse": float(np.sqrt(np.mean((su_p - su) ** 2))),
            "saved_test_v_rmse": float(np.sqrt(np.mean((sv_p - sv) ** 2))),
            "saved_test_u_r": float(np.corrcoef(su, su_p)[0, 1]),
            "saved_test_v_r": float(np.corrcoef(sv, sv_p)[0, 1]),
        }
        print("test-set consistency:", json.dumps(test_check, ensure_ascii=False))

    # ---- one day
    mask = (original_df["date"] == date).values
    df = original_df.loc[mask].reset_index(drop=True)
    t_d, x_d, y_d, z_d = t[mask], x[mask], y[mask], z[mask]
    u_d, v_d, z0_d = predict(model, x_d, y_d, z_d, t_d)

    z0_m = scaler_mgr.inverse_transform_depth(z0_d).ravel()
    out = pd.DataFrame({
        "date": date,
        "longitude": df["longitude"].values,
        "latitude": df["latitude"].values,
        "depth": df["depth"].values,
        "t": df["time"].values,
        "uo_true": df["uo"].values,
        "vo_true": df["vo"].values,
        "u_pred": u_d,
        "v_pred": v_d,
        "u_err": u_d - df["uo"].values,
        "v_err": v_d - df["vo"].values,
        "speed_true": np.hypot(df["uo"].values, df["vo"].values),
        "speed_pred": np.hypot(u_d, v_d),
        "Z0_pred_m": z0_m,
    })
    csv_path = os.path.join(outdir, f"day_predictions_{date}.csv")
    out.to_csv(csv_path, index=False, encoding="utf-8")

    # ---- metrics for this day
    day_m = {
        "date": date,
        "n_points": int(len(out)),
        "u": _metrics(out.uo_true.values, out.u_pred.values),
        "v": _metrics(out.vo_true.values, out.v_pred.values),
        "vector": _vector_metrics(out.uo_true.values, out.vo_true.values,
                                  out.u_pred.values, out.v_pred.values),
        "Z0_vs_depth": {
            "r": float(np.corrcoef(out.depth.values, out.Z0_pred_m.values)[0, 1]),
            "bias_m": float(np.mean(out.Z0_pred_m.values - out.depth.values)),
            "mae_m": float(np.mean(np.abs(out.Z0_pred_m.values - out.depth.values))),
            "mean_Z0_m": float(np.mean(out.Z0_pred_m.values)),
            "mean_depth_m": float(np.mean(out.depth.values)),
        },
    }
    print("day metrics:", json.dumps(day_m, ensure_ascii=False, indent=2))

    # ---- distribution over all training days (same scaler, same model)
    per_day = []
    for d in dates:
        m = (original_df["date"] == d).values
        up, vp, _ = predict(model, x[m], y[m], z[m], t[m])
        ut, vt = u_true[m].numpy().ravel(), v_true[m].numpy().ravel()
        md = _metrics(ut, up)
        mv = _metrics(vt, vp)
        vm = _vector_metrics(ut, vt, up, vp)
        per_day.append({"date": d, "u_rmse": md["rmse"], "v_rmse": mv["rmse"],
                        "u_mae": md["mae"], "v_mae": mv["mae"],
                        "u_r2": md["r2"], "v_r2": mv["r2"],
                        "vector_rmse": vm["vector_rmse"], "mean_cosine": vm["mean_cosine"]})
    pd_df = pd.DataFrame(per_day)
    summary = {}
    for col in ["u_rmse", "v_rmse", "u_mae", "v_mae", "u_r2", "v_r2", "vector_rmse", "mean_cosine"]:
        summary[col] = {
            "mean": float(pd_df[col].mean()),
            "median": float(pd_df[col].median()),
            "p10": float(pd_df[col].quantile(0.10)),
            "p90": float(pd_df[col].quantile(0.90)),
            "min": float(pd_df[col].min()),
            "max": float(pd_df[col].max()),
            "this_day": float(pd_df.loc[pd_df.date == date, col].iloc[0]),
            "percentile_of_this_day": float((pd_df[col] <= pd_df.loc[pd_df.date == date, col].iloc[0]).mean() * 100),
        }
    pd_df.to_csv(os.path.join(outdir, f"daily_metrics_all_{len(dates)}days.csv"), index=False, encoding="utf-8")

    # ---- figures
    p1 = plot_uv_fields(out, date, os.path.join(outdir, f"field_uv_{date}.png"))
    p2 = plot_speed_vectors(out, date, os.path.join(outdir, f"field_speed_vectors_{date}.png"))
    p3 = plot_scatter_depth(out, date, os.path.join(outdir, f"scatter_depth_{date}.png"))

    metrics = {"run_dir": run_dir, "train_csv": _os.path.abspath(args.train_csv),
               "date": date, "day": day_m, "all_days": summary,
               "test_set_consistency": test_check}
    with open(os.path.join(outdir, f"metrics_{date}.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=2)

    repo = [
        f"B3 2023 单日对比：{date}（训练集共 {len(dates)} 天，取中间一天）",
        f"模型：{os.path.join(run_dir, 'model_final.pt')}   Ro={model.Ro.item():.6f}",
        f"点数：{len(out)}（每点深度 = 该点温跃层深度）",
        "",
        "本日误差：",
        f"  u : MAE={day_m['u']['mae']:.4f}  RMSE={day_m['u']['rmse']:.4f}  bias={day_m['u']['bias']:+.4f}  R2={day_m['u']['r2']:.3f}  r={day_m['u']['corr']:.3f}",
        f"  v : MAE={day_m['v']['mae']:.4f}  RMSE={day_m['v']['rmse']:.4f}  bias={day_m['v']['bias']:+.4f}  R2={day_m['v']['r2']:.3f}  r={day_m['v']['corr']:.3f}",
        f"  矢量：RMSE={day_m['vector']['vector_rmse']:.4f}  m/s；平均余弦={day_m['vector']['mean_cosine']:.3f}；方向 MAE={day_m['vector']['direction_mae_deg']:.1f}°",
        f"  模型 Z0 vs 数据 depth：r={day_m['Z0_vs_depth']['r']:.3f}, bias={day_m['Z0_vs_depth']['bias_m']:+.1f} m, MAE={day_m['Z0_vs_depth']['mae_m']:.1f} m",
        "",
        "训练集全部天数的分布（同日同模型）：",
        f"  u RMSE  中位数={summary['u_rmse']['median']:.4f}  P10={summary['u_rmse']['p10']:.4f}  P90={summary['u_rmse']['p90']:.4f}",
        f"  v RMSE  中位数={summary['v_rmse']['median']:.4f}  P10={summary['v_rmse']['p10']:.4f}  P90={summary['v_rmse']['p90']:.4f}",
        f"  u MAE   中位数={summary['u_mae']['median']:.4f}；v MAE 中位数={summary['v_mae']['median']:.4f}",
        f"  本日 u RMSE 处于第 {summary['u_rmse']['percentile_of_this_day']:.0f} 百分位；v RMSE 处于第 {summary['v_rmse']['percentile_of_this_day']:.0f} 百分位",
        "",
        "对照（同一模型，训练时保存的测试集 full_prediction.csv，2023-08-19..09-30）：",
        f"  u : MAE={test_check.get('saved_test_u_mae', float('nan')):.4f}  RMSE={test_check.get('saved_test_u_rmse', float('nan')):.4f}  r={test_check.get('saved_test_u_r', float('nan')):.3f}",
        f"  v : RMSE={test_check.get('saved_test_v_rmse', float('nan')):.4f}  r={test_check.get('saved_test_v_r', float('nan')):.3f}",
        "",
        f"测试集加载校验：与训练时保存的 full_prediction.csv 最大差 "
        f"u={test_check.get('max_abs_diff_u', float('nan')):.2e}, v={test_check.get('max_abs_diff_v', float('nan')):.2e}",
        "",
        f"输出目录：{outdir}",
    ]
    txt = "\n".join(repo)
    with open(os.path.join(outdir, f"metrics_{date}.txt"), "w", encoding="utf-8") as fh:
        fh.write(txt + "\n")
    print(txt)
    print("figures:", p1, p2, p3, sep="\n  ")


if __name__ == "__main__":
    main()
