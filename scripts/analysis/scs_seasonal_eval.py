#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scs_seasonal_eval.py —— 逐日温跃层方案（保留季节特征）的月度评估。

回答两个问题：
  1) 模型拟合出的温跃层 Z0(t, x, y) 是否跟随逐段逐日的温跃层深度（3–9 月）；
  2) 速度预测在逐月（以及测试期 9/15–9/30）上的表现。

做法：用训练时的 scaler 与模型结构，对完整数据（214 天 × 150 段）逐步推理，
得到 u/v 与 Z0（米），再按自然月汇总。注意：3–9 月中除 9/15–9/30 外都是
训练期样本，因此逐月速度指标属于“全时段拟合诊断”，不是独立测试；
测试集本身只有 9 月一个自然月，测试集口径的指标见 baselines/ 与
field_test_metrics.csv。

输出（默认写到 run_dir）：
  z0_depth_monthly.csv       逐月：数据深度 / Z0 均值、标准差、相关、偏差、MAE
  velocity_monthly.csv       逐月（并区分 train/test 行）：MAE/RMSE/R²/方向误差
  seasonal_summary.json      汇总结论（幅度、相关、测试窗 Z0 指标）
  thermocline_seasonal_cycle.png  月均值与逐段季节幅度图

用法：
  & 'E:\\envs\\Anaconda3\\envs\\mar_PINN-2\\python.exe' scripts\\analysis\\scs_seasonal_eval.py `
      --run-dir outputs\\SouthChinaSea\\exp_k150_smooth_10_13_z0sup `
      --data-dir data\\SouthChinaSea\\2023_k150_smooth_10_13
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:  # pragma: no cover
        pass

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, _ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from core.compute_approximate_velocity import compute_velocity  # noqa: E402
from core.config import ModelConfig  # noqa: E402
from core.data_loader import load_csv_data_from_df  # noqa: E402
from core.physics_model import EnhancedPhysicsInformedThermocline  # noqa: E402
from scripts.analysis.scs_baselines import (  # noqa: E402
    dir_err_deg, r2_1d, r2_vec,
)

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "axes.facecolor": "#f7f9fb",
})


def load_model(run_dir, scaler, device):
    with open(os.path.join(run_dir, "run_config.json"), "r", encoding="utf-8") as f:
        rc = json.load(f)
    cfg = ModelConfig(
        Ro=0.024, omega_0=rc["omega0"], use_scaler=True,
        scaler_mgr=scaler, depth_scaler=scaler.depth_scaler,
        velocity_scale=1.0, grad_clip=10.0,
        b0_mode=rc["b0_mode"], hidden_width=rc["width"],
        hidden_layers=rc["layers"], seasonal_time=rc["seasonal_time"],
        seasonal_raw_time=rc.get("seasonal_raw_time", True),
    )
    model = EnhancedPhysicsInformedThermocline(cfg).to(device)
    state = torch.load(os.path.join(run_dir, "model_final.pt"), map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, rc


def predict_full(model, scaler, df, device, seasonal_time, chunk=4096):
    t, x, y, z, u_true, v_true, _, original = load_csv_data_from_df(
        df.copy(), device=device, scaler_mgr=scaler, fit_scaler=False,
        seasonal_time=seasonal_time)
    n = float(t.shape[0])
    z0_chunks = []
    u_pred, v_pred = [], []
    with torch.no_grad():
        for start in range(0, int(n), chunk):
            end = min(start + chunk, int(n))
            out = compute_velocity(model, x[start:end], y[start:end], z[start:end], t[start:end])
            u_pred.append(out[0].detach().cpu().numpy().reshape(-1))
            v_pred.append(out[1].detach().cpu().numpy().reshape(-1))
            z0_chunks.append(out[6].detach().cpu().numpy().reshape(-1))
    out_df = original.copy()
    out_df["u_pred"] = np.concatenate(u_pred)
    out_df["v_pred"] = np.concatenate(v_pred)
    out_df["u_true"] = u_true.detach().cpu().numpy().reshape(-1)
    out_df["v_true"] = v_true.detach().cpu().numpy().reshape(-1)
    out_df["Z0"] = scaler.inverse_transform_depth(np.concatenate(z0_chunks)).reshape(-1)
    return out_df


def vel_metrics(g):
    tu, tv = g["u_true"].values, g["v_true"].values
    pu, pv = g["u_pred"].values, g["v_pred"].values
    return {
        "n": int(len(g)),
        "MAE_u": float(np.mean(np.abs(pu - tu))),
        "MAE_v": float(np.mean(np.abs(pv - tv))),
        "RMSE_u": float(np.sqrt(np.mean((pu - tu) ** 2))),
        "RMSE_v": float(np.sqrt(np.mean((pv - tv) ** 2))),
        "R2_u": r2_1d(tu, pu), "R2_v": r2_1d(tv, pv),
        "R2_vec": r2_vec(tu, tv, pu, pv),
        "dir_err_deg": dir_err_deg(tu, tv, pu, pv),
    }


def z0_metrics(g):
    d, z = g["depth"].values.astype(float), g["Z0"].values.astype(float)
    return {
        "n": int(len(g)),
        "depth_mean": float(np.mean(d)), "depth_std": float(np.std(d)),
        "Z0_mean": float(np.mean(z)), "Z0_std": float(np.std(z)),
        "corr": float(np.corrcoef(d, z)[0, 1]) if np.std(d) > 0 and np.std(z) > 0 else float("nan"),
        "bias": float(np.mean(z - d)),
        "MAE": float(np.mean(np.abs(z - d))),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data-dir", default=os.path.join("data", "SouthChinaSea", "2023_k150_smooth_10_13"))
    ap.add_argument("--train-csv", default=None)
    ap.add_argument("--test-csv", default=None)
    ap.add_argument("--full-csv", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    out_dir = args.out_dir or args.run_dir
    os.makedirs(out_dir, exist_ok=True)
    train_csv = args.train_csv or os.path.join(args.data_dir, "processed_data_mean_train.csv")
    test_csv = args.test_csv or os.path.join(args.data_dir, "processed_data_mean_test.csv")
    full_csv = args.full_csv or os.path.join(args.data_dir, "processed_data_mean.csv")
    device = torch.device(args.device if (args.device != "cuda:0" or torch.cuda.is_available()) else "cpu")

    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)
    _, _, _, _, _, _, scaler, _ = load_csv_data_from_df(
        train_df, device=device, fit_scaler=True, seasonal_time=True)
    model, rc = load_model(args.run_dir, scaler, device)
    print(f"[模型] {args.run_dir}  z0_sup={rc.get('z0_supervision_weight', 0.0)}  "
          f"seasonal_time={rc.get('seasonal_time')}")

    full_df = pd.read_csv(full_csv)
    out = predict_full(model, scaler, full_df, device, rc.get("seasonal_time", True))
    out["month"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m")
    test_start = pd.Timestamp(test_df["date"].min())
    out["split"] = np.where(pd.to_datetime(out["date"]) >= test_start, "test", "train")
    out.to_csv(os.path.join(out_dir, "full_prediction_all_days.csv"), index=False, encoding="utf-8")

    z0_rows, vel_rows = [], []
    for m, g in out.groupby("month"):
        z0_rows.append({"month": m, **z0_metrics(g)})
        for sp in ("all", "train", "test"):
            gg = g if sp == "all" else g[g["split"] == sp]
            if len(gg) == 0:
                continue
            vel_rows.append({"month": m, "split": sp, **vel_metrics(gg)})
    z0_tab = pd.DataFrame(z0_rows)
    vel_tab = pd.DataFrame(vel_rows)
    z0_tab.to_csv(os.path.join(out_dir, "z0_depth_monthly.csv"), index=False, encoding="utf-8")
    vel_tab.to_csv(os.path.join(out_dir, "velocity_monthly.csv"), index=False, encoding="utf-8")
    print("\n[Z0 与数据深度 逐月]")
    print(z0_tab[["month", "n", "depth_mean", "Z0_mean", "corr", "bias", "MAE"]].round(3).to_string(index=False))
    print("\n[速度 逐月（全部行）]")
    print(vel_tab[vel_tab["split"] == "all"][
        ["month", "n", "MAE_u", "MAE_v", "R2_u", "R2_v", "R2_vec", "dir_err_deg"]].round(3).to_string(index=False))

    # 逐段月均的季节幅度
    sm = out.groupby(["month", "segment_id"]).agg(depth=("depth", "mean"), Z0=("Z0", "mean")).reset_index()
    amp = sm.groupby("segment_id").agg(
        depth_amp=("depth", lambda s: float(s.max() - s.min())),
        Z0_amp=("Z0", lambda s: float(s.max() - s.min())),
    )
    amp_tab = amp.describe(percentiles=[0.5, 0.9]).T
    amp_tab.to_csv(os.path.join(out_dir, "segment_seasonal_amplitude.csv"), encoding="utf-8")
    seg_month_corr = float(np.corrcoef(sm["depth"], sm["Z0"])[0, 1])
    test_rows = out[out["split"] == "test"]
    test_z0 = z0_metrics(test_rows)
    test_vel = vel_metrics(test_rows)
    summary = {
        "run_dir": os.path.abspath(args.run_dir),
        "z0_supervision_weight": rc.get("z0_supervision_weight", 0.0),
        "global_corr_Z0_depth": z0_metrics(out)["corr"],
        "global_bias_m": z0_metrics(out)["bias"],
        "global_MAE_m": z0_metrics(out)["MAE"],
        "monthly_mean_depth_range_m": float(z0_tab["depth_mean"].max() - z0_tab["depth_mean"].min()),
        "monthly_mean_Z0_range_m": float(z0_tab["Z0_mean"].max() - z0_tab["Z0_mean"].min()),
        "segment_month_mean_corr": seg_month_corr,
        "per_segment_depth_amp_median_m": float(amp["depth_amp"].median()),
        "per_segment_Z0_amp_median_m": float(amp["Z0_amp"].median()),
        "per_segment_depth_amp_p90_m": float(amp["depth_amp"].quantile(0.9)),
        "per_segment_Z0_amp_p90_m": float(amp["Z0_amp"].quantile(0.9)),
        "test_window": test_z0,
        "test_velocity": test_vel,
        "note": "逐月速度指标中 3/1-9/14 为训练期拟合诊断；测试集只有 9/15-9/30。",
    }
    with open(os.path.join(out_dir, "seasonal_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n[汇总]", json.dumps({k: v for k, v in summary.items() if k not in ("test_window", "test_velocity", "note")},
                             ensure_ascii=False, indent=2))

    # ---- 图：月均深度/Z0 + 逐段季节幅度 ----
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4), constrained_layout=True)
    months = z0_tab["month"].tolist()
    xpos = np.arange(len(months))
    ax = axes[0]
    ax.plot(xpos, z0_tab["depth_mean"], "o-", color="#1f77b4", lw=1.8, label="data depth (daily mean)")
    ax.fill_between(xpos, z0_tab["depth_mean"] - z0_tab["depth_std"],
                    z0_tab["depth_mean"] + z0_tab["depth_std"], color="#1f77b4", alpha=0.12)
    ax.plot(xpos, z0_tab["Z0_mean"], "s--", color="#d62728", lw=1.6, label="model Z0")
    ax.fill_between(xpos, z0_tab["Z0_mean"] - z0_tab["Z0_std"],
                    z0_tab["Z0_mean"] + z0_tab["Z0_std"], color="#d62728", alpha=0.10)
    ax.set_xticks(xpos, months, rotation=0)
    ax.invert_yaxis()
    ax.set_ylabel("thermocline depth (m)")
    ax.set_title("Monthly mean thermocline depth")
    ax.grid(alpha=0.3, ls=":")
    ax.legend(fontsize=8)
    axb = ax.twinx()
    axb.plot(xpos, z0_tab["corr"], "k^:", lw=1.0, ms=4, label="corr(Z0, depth)")
    axb.set_ylabel("within-month corr")
    axb.set_ylim(0.5, 1.02)
    axb.legend(fontsize=7, loc="lower right")

    ax = axes[1]
    mcol = {"2023-03": "#4c72b0", "2023-04": "#55a868", "2023-05": "#c44e52",
            "2023-06": "#8172b2", "2023-07": "#ccb974", "2023-08": "#64b5cd",
            "2023-09": "#dd8452"}
    for m, g in out.groupby("month"):
        ax.scatter(g["depth"], g["Z0"], s=3, alpha=0.18, color=mcol.get(m, "gray"), label=m, rasterized=True)
    lim = [float(min(out.depth.min(), out.Z0.min())), float(max(out.depth.max(), out.Z0.max()))]
    ax.plot(lim, lim, "k--", lw=1.0)
    ax.set_xlabel("extracted thermocline depth (m)")
    ax.set_ylabel("model Z0 (m)")
    ax.set_title(f"Z0 vs data depth (all days)\ncorr={summary['global_corr_Z0_depth']:.3f}, "
                 f"MAE={summary['global_MAE_m']:.1f} m")
    ax.grid(alpha=0.3, ls=":")
    ax.legend(fontsize=6, markerscale=3, loc="upper left", ncol=2)

    ax = axes[2]
    bins = np.arange(0, max(amp["depth_amp"].max(), amp["Z0_amp"].max()) + 5, 5)
    ax.hist(amp["depth_amp"], bins=bins, alpha=0.55, color="#1f77b4", label="data depth")
    ax.hist(amp["Z0_amp"], bins=bins, alpha=0.55, color="#d62728", label="model Z0")
    ax.set_xlabel("seasonal amplitude per segment (max month - min month, m)")
    ax.set_ylabel("number of segments")
    ax.set_title("Per-segment seasonal amplitude")
    ax.grid(alpha=0.3, ls=":")
    ax.legend(fontsize=8)
    fig.suptitle(f"Seasonal thermocline check — {os.path.basename(os.path.normpath(args.run_dir))}",
                 fontsize=12, fontweight="bold")
    fig.savefig(os.path.join(out_dir, "thermocline_z0_seasonal_cycle.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"[输出] {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
