#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scs_split_study.py —— A3-2 切分方式受控对照（S1 随机 / S2 时序 / S3 中间块留出）。

同一区域、同一数据（data/SouthChinaSea/2023_k200_clean/）、同一模型与预算、同一 seed，
只改切分方式，量化“插值”与“时间外推”的差距。

准备（--prepare）：在 outputs/SouthChinaSea/split_study/data/ 下生成
  S1_{train,test}.csv  随机 80/20（按行、seed 42）
  S2_{train,test}.csv  时序（3-01..9-14 训练 / 9-15..9-30 测试，即现有切分）
  S3_{train,test}.csv  中间块留出（训练 3-01..6-30 + 8-01..9-14；测试 7-01..7-31）

评估（--evaluate）：读取三组训练输出的 full_prediction.csv，配各自的 persistence 基线
  S1: 同段前一日值（nowcast）
  S2: 2023-09-14 冻结（B2）
  S3: 2023-06-30 冻结（B2'）
输出 split_metrics.csv（三口径 R²、MAE、方向误差、SS_vec）。

用法：
  & 'E:\\envs\\Anaconda3\\envs\\mar_PINN-2\\python.exe' scripts\\analysis\\scs_split_study.py --prepare
  & ... --evaluate
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:  # pragma: no cover
        pass

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, _ROOT)
from scripts.analysis.scs_baselines import metrics, calibers, dir_err_deg  # noqa: E402

BASE_DATE = pd.Timestamp("2023-03-01")
SPLIT_DIR = os.path.join("outputs", "SouthChinaSea", "split_study")


def prepare(args):
    os.makedirs(os.path.join(SPLIT_DIR, "data"), exist_ok=True)
    df = pd.read_csv(args.full)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    d = pd.to_datetime(df["date"])
    print(f"[数据] {args.full}: {len(df)} 行, {df.date.min()}..{df.date.max()}, "
          f"{df.segment_id.nunique()} 段")

    # S1 随机 80/20
    tr1, te1 = train_test_split(df, test_size=0.2, random_state=args.seed, shuffle=True)
    # S2 时序（现有）
    tr2 = df[d <= pd.Timestamp("2023-09-14")].copy()
    te2 = df[d >= pd.Timestamp("2023-09-15")].copy()
    # S3 中间块留出
    july = (d >= pd.Timestamp("2023-07-01")) & (d <= pd.Timestamp("2023-07-31"))
    te3 = df[july].copy()
    tr3 = df[~july].copy()

    info = {}
    for tag, tr, te in (("S1", tr1, te1), ("S2", tr2, te2), ("S3", tr3, te3)):
        tr = tr.sort_values(["date", "segment_id"]).reset_index(drop=True)
        te = te.sort_values(["date", "segment_id"]).reset_index(drop=True)
        tr.to_csv(os.path.join(SPLIT_DIR, "data", f"{tag}_train.csv"), index=False, encoding="utf-8")
        te.to_csv(os.path.join(SPLIT_DIR, "data", f"{tag}_test.csv"), index=False, encoding="utf-8")
        info[tag] = {
            "train_rows": int(len(tr)), "test_rows": int(len(te)),
            "train_days": int(tr.date.nunique()), "test_days": int(te.date.nunique()),
            "train_dates": [str(tr.date.min()), str(tr.date.max())],
            "test_dates": [str(te.date.min()), str(te.date.max())],
            "test_day_list": sorted(te.date.unique().tolist()),
            "overlap_rows": int(len(set(zip(tr.date, tr.segment_id)) &
                                  set(zip(te.date, te.segment_id)))),
        }
        print(f"[{tag}] 训练 {len(tr)} 行/{tr.date.nunique()} 天 ({tr.date.min()}..{tr.date.max()}) | "
              f"测试 {len(te)} 行/{te.date.nunique()} 天 ({te.date.min()}..{te.date.max()}) | "
              f"段-日重叠 {info[tag]['overlap_rows']}")
    with open(os.path.join(SPLIT_DIR, "split_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(f"[输出] {os.path.join(SPLIT_DIR, 'data')}")


def evaluate(args):
    full = pd.read_csv(args.full)
    full["date"] = pd.to_datetime(full["date"]).dt.strftime("%Y-%m-%d")
    obs = full[["date", "segment_id", "uo", "vo"]].copy()
    obs["d"] = pd.to_datetime(obs["date"])

    pers = {
        "S1": None,  # 前一日（按行）
        "S2": ("2023-09-14", "B2"),
        "S3": ("2023-06-30", "B2'"),
    }
    rows = []
    detail = {}
    for tag in ("S1", "S2", "S3"):
        pred = pd.read_csv(os.path.join(SPLIT_DIR, f"exp_{tag}", "full_prediction.csv"))
        pred["date"] = pd.to_datetime(pred["date_str"]).dt.strftime("%Y-%m-%d")
        pred["d"] = pd.to_datetime(pred["date"])
        if tag == "S1":
            prev = obs[["d", "segment_id", "uo", "vo"]].copy()
            prev["d"] = prev["d"] + pd.Timedelta(days=1)
            m = pred.merge(prev.rename(columns={"uo": "pu", "vo": "pv"}),
                           on=["d", "segment_id"], how="left")
            base_name = "U(t-1)"
        else:
            day, base_name = pers[tag]
            end = obs[obs["d"] == pd.Timestamp(day)][["segment_id", "uo", "vo"]].rename(
                columns={"uo": "pu", "vo": "pv"})
            m = pred.merge(end, on="segment_id", how="left")
        n0 = len(m)
        m = m.dropna(subset=["pu", "pv", "u_pred", "v_pred", "u_true", "v_true"])
        mm = metrics(m, m["u_pred"].values, m["v_pred"].values)
        mb = metrics(m, m["pu"].values, m["pv"].values)
        cal = calibers(m, m["u_pred"].values, m["v_pred"].values)
        ss = 1.0 - mm["MSE_vec"] / mb["MSE_vec"]
        rows.append({
            "split": tag, "persistence": base_name,
            "MAE_u": mm["MAE_u"], "MAE_v": mm["MAE_v"], "dir_err_deg": mm["dir_err_deg"],
            "R2_pooled": mm["R2_pooled"], "R2_per_day": cal["R2_per_day"],
            "R2_per_segment": cal["R2_per_segment"],
            "R2_u": mm["u"], "R2_v": mm["v"], "R2_speed": mm["speed"],
            "SS_vec": ss,
            "MAE_u_pers": mb["MAE_u"], "MAE_v_pers": mb["MAE_v"],
            "R2_pooled_pers": mb["R2_pooled"], "R2_per_day_pers": calibers(
                m, m["pu"].values, m["pv"].values)["R2_per_day"],
            "SS_u": 1.0 - mm["RMSE_u"] ** 2 / mb["RMSE_u"] ** 2,
            "SS_v": 1.0 - mm["RMSE_v"] ** 2 / mb["RMSE_v"] ** 2,
            "n_rows": int(len(m)), "n_dropped": int(n0 - len(m)),
            "n_days": int(m.date.nunique()), "n_segments": int(m.segment_id.nunique()),
        })
        detail[tag] = {"date_min": m.date.min(), "date_max": m.date.max()}
        print(f"[{tag}] n={len(m)} ({n0 - len(m)} 行无 persistence 被排除) | "
              f"MAE_u {mm['MAE_u']:.4f}, MAE_v {mm['MAE_v']:.4f}, dir {mm['dir_err_deg']:.1f}°, "
              f"R2_pooled {mm['R2_pooled']:.3f}, R2/day {cal['R2_per_day']:.3f}, "
              f"R2/seg {cal['R2_per_segment']:.3f}, SS_vec {ss:+.3f}", flush=True)

    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(SPLIT_DIR, "split_metrics.csv"), index=False, encoding="utf-8")

    # 结论表 + MAE 比值
    mae_s1 = float(tab.loc[tab.split == "S1", "MAE_u"].iloc[0])
    mae_s2 = float(tab.loc[tab.split == "S2", "MAE_u"].iloc[0])
    mae_s3 = float(tab.loc[tab.split == "S3", "MAE_u"].iloc[0])
    ratio = mae_s2 / mae_s1
    summary = {
        "MAE_u_S1": mae_s1, "MAE_u_S2": mae_s2, "MAE_u_S3": mae_s3,
        "MAE_u_ratio_S2_over_S1": ratio,
        "S3_over_S1": mae_s3 / mae_s1,
        "SS_vec_S1": float(tab.loc[tab.split == "S1", "SS_vec"].iloc[0]),
        "SS_vec_S2": float(tab.loc[tab.split == "S2", "SS_vec"].iloc[0]),
        "SS_vec_S3": float(tab.loc[tab.split == "S3", "SS_vec"].iloc[0]),
        "R2_per_day_S1": float(tab.loc[tab.split == "S1", "R2_per_day"].iloc[0]),
        "R2_per_day_S2": float(tab.loc[tab.split == "S2", "R2_per_day"].iloc[0]),
        "R2_per_day_S3": float(tab.loc[tab.split == "S3", "R2_per_day"].iloc[0]),
    }
    with open(os.path.join(SPLIT_DIR, "split_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n[结论表]")
    print(f"  MAE_u  S1 {mae_s1:.4f} | S2 {mae_s2:.4f} | S3 {mae_s3:.4f}")
    print(f"  S2/S1 = {ratio:.2f} ; S3/S1 = {mae_s3 / mae_s1:.2f}")
    print(f"  SS_vec S1 {summary['SS_vec_S1']:+.3f} | S2 {summary['SS_vec_S2']:+.3f} | "
          f"S3 {summary['SS_vec_S3']:+.3f}")
    print(f"  R2 per-day S1 {summary['R2_per_day_S1']:.3f} | S2 {summary['R2_per_day_S2']:.3f} | "
          f"S3 {summary['R2_per_day_S3']:.3f}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--full", default=os.path.join("data", "SouthChinaSea", "2023_k200_clean",
                                                   "processed_data_mean.csv"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.prepare:
        prepare(args)
    if args.evaluate:
        evaluate(args)
    if not (args.prepare or args.evaluate):
        ap.error("需要 --prepare 或 --evaluate")


if __name__ == "__main__":
    raise SystemExit(main())
