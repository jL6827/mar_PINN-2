#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scs_baselines.py —— 南海 PINN 结果的零训练基线、三口径 R² 与技巧分。

回答的问题：这套 PINN 在 1/7/16 天上是否真的优于“什么都不做”？
所有方法都在与模型完全相同的测试行集上比较（B1/B2/B3/B4 与 model 取交集）。

基线：
  B1 上一日 persistence      U(t) = U(t-1)              （对测试期每一天）
  B2 训练末尾 persistence    U(t) = U(2023-09-14)       （对测试期全部 16 天）
  B3 段气候态                segment 训练期 u/v 均值
  B4 段线性趋势              每段在训练期拟合 u(t)、v(t) 一阶多项式并外推

输出（默认 outputs/SouthChinaSea/baselines/）：
  baseline_metrics.csv     model × lead_day 的指标（含 u/v/speed 池化 R²、三口径）
  baseline_predictions.csv 逐行真值/各方法预测（便于复核）
  caliber_metrics.csv      五种方法 × 三口径 R²（全测试窗）
  skill_scores.csv         SS = 1 - MSE_model / MSE_B2（lead 1/7/16/all）
  baseline_summary.json    行集、定义、口径说明

用法：
  & 'E:\\envs\\Anaconda3\\envs\\mar_PINN-2\\python.exe' scripts\\analysis\\scs_baselines.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:  # pragma: no cover
        pass

BASE_DATE = pd.Timestamp("2023-03-01")
TRAIN_END = pd.Timestamp("2023-09-14")
MIN_SPEED_DIR = 0.02   # 方向误差只统计真实速度 > 0.02 m/s 的行


# ------------------------------------------------------------------ 指标
def r2_1d(true, pred):
    true = np.asarray(true, float)
    pred = np.asarray(pred, float)
    sst = float(np.sum((true - true.mean()) ** 2))
    if sst <= 0:
        return float("nan")
    return float(1.0 - np.sum((pred - true) ** 2) / sst)


def r2_vec(tu, tv, pu, pv):
    tu, tv, pu, pv = (np.asarray(a, float) for a in (tu, tv, pu, pv))
    sst = float(np.sum((tu - tu.mean()) ** 2 + (tv - tv.mean()) ** 2))
    if sst <= 0:
        return float("nan")
    sse = float(np.sum((pu - tu) ** 2 + (pv - tv) ** 2))
    return 1.0 - sse / sst


def dir_err_deg(tu, tv, pu, pv, min_speed=MIN_SPEED_DIR):
    tu, tv, pu, pv = (np.asarray(a, float) for a in (tu, tv, pu, pv))
    st = np.hypot(tu, tv)
    sp = np.hypot(pu, pv)
    m = st > min_speed
    if not m.any():
        return float("nan")
    cos = (tu * pu + tv * pv)[m] / (st[m] * sp[m] + 1e-12)
    return float(np.degrees(np.mean(np.arccos(np.clip(cos, -1.0, 1.0)))))


def metrics(df, pu, pv):
    tu, tv = df["uo"].values, df["vo"].values
    pu, pv = np.asarray(pu), np.asarray(pv)
    du, dv = pu - tu, pv - tv
    st, sp = np.hypot(tu, tv), np.hypot(pu, pv)
    return {
        "MAE_u": float(np.mean(np.abs(du))),
        "MAE_v": float(np.mean(np.abs(dv))),
        "RMSE_u": float(np.sqrt(np.mean(du ** 2))),
        "RMSE_v": float(np.sqrt(np.mean(dv ** 2))),
        "dir_err_deg": dir_err_deg(tu, tv, pu, pv),
        "u": r2_1d(tu, pu),
        "v": r2_1d(tv, pv),
        "speed": r2_1d(st, sp),
        "R2_pooled": r2_vec(tu, tv, pu, pv),
        "MSE_vec": float(np.mean(du ** 2 + dv ** 2)),
        "mean_speed_true": float(np.mean(st)),
        "mean_speed_pred": float(np.mean(sp)),
    }


def calibers(df, pu, pv):
    """三口径：pooled / per-day 中位数 / per-segment 中位数（u、v、speed、vector）。"""
    d = pd.DataFrame({
        "date": df["date"].values, "segment_id": df["segment_id"].values,
        "tu": df["uo"].values, "tv": df["vo"].values,
        "pu": np.asarray(pu), "pv": np.asarray(pv),
    })
    d["st"] = np.hypot(d.tu, d.tv)
    d["sp"] = np.hypot(d.pu, d.pv)

    def med_by(group_col, min_rows):
        out = {"u": [], "v": [], "speed": [], "vec": []}
        for _, g in d.groupby(group_col):
            if len(g) < min_rows:
                continue
            out["u"].append(r2_1d(g.tu, g.pu))
            out["v"].append(r2_1d(g.tv, g.pv))
            out["speed"].append(r2_1d(g.st, g.sp))
            out["vec"].append(r2_vec(g.tu, g.tv, g.pu, g.pv))
        return {k: float(np.nanmedian(v)) if len(v) else float("nan") for k, v in out.items()}

    by_day = med_by("date", 10)
    by_seg = med_by("segment_id", 3)
    # c) 段平均速度的空间场 R²（n≈187 段，对应“speed(n=200 段)”口径）
    gcount = d.groupby("segment_id").size()
    seg_mean = d.groupby("segment_id").agg(st=("st", "mean"), sp=("sp", "mean"))
    seg_mean = seg_mean[gcount.reindex(seg_mean.index) >= 3]
    speed_segmean = r2_1d(seg_mean.st, seg_mean.sp) if len(seg_mean) >= 5 else float("nan")
    return {
        "R2_u_per_day": by_day["u"], "R2_v_per_day": by_day["v"],
        "R2_speed_per_day": by_day["speed"], "R2_per_day": by_day["vec"],
        "R2_u_per_segment": by_seg["u"], "R2_v_per_segment": by_seg["v"],
        "R2_speed_per_segment": by_seg["speed"], "R2_per_segment": by_seg["vec"],
        "R2_speed_segmean": speed_segmean, "n_seg_speed": int(len(seg_mean)),
    }


# ------------------------------------------------------------------ 数据与基线
def build_frame(train_csv, test_csv, pred_csv):
    tr = pd.read_csv(train_csv)
    te = pd.read_csv(test_csv)
    pred = pd.read_csv(pred_csv)
    for df in (tr, te):
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    pred["date"] = pd.to_datetime(pred["date_str"]).dt.strftime("%Y-%m-%d")

    obs = pd.concat([tr[["date", "segment_id", "uo", "vo"]],
                     te[["date", "segment_id", "uo", "vo"]]], ignore_index=True)
    if obs.duplicated(["date", "segment_id"]).any():
        raise SystemExit("观测表存在重复 (date, segment_id)")
    obs["d"] = pd.to_datetime(obs["date"])
    obs["dit"] = (obs["d"] - BASE_DATE).dt.days

    ev = te[["date", "segment_id", "uo", "vo", "latitude", "longitude", "depth"]].copy()
    ev["d"] = pd.to_datetime(ev["date"])
    ev["dit"] = (ev["d"] - BASE_DATE).dt.days
    ev["lead_day"] = (ev["d"] - TRAIN_END).dt.days

    # B1：上一日
    prev = obs[["d", "segment_id", "uo", "vo"]].copy()
    prev["d"] = prev["d"] + pd.Timedelta(days=1)
    ev = ev.merge(prev.rename(columns={"uo": "B1u", "vo": "B1v"}), on=["d", "segment_id"], how="left")
    # B2：训练末尾 9-14
    end = obs[obs["d"] == TRAIN_END][["segment_id", "uo", "vo"]].rename(
        columns={"uo": "B2u", "vo": "B2v"})
    ev = ev.merge(end, on="segment_id", how="left")
    # B3：训练期段气候态
    clim = tr.groupby("segment_id")[["uo", "vo"]].mean().rename(
        columns={"uo": "B3u", "vo": "B3v"})
    ev = ev.merge(clim, on="segment_id", how="left")
    # B4：训练期线性趋势
    tr2 = tr.assign(dit=(pd.to_datetime(tr["date"]) - BASE_DATE).dt.days)
    rows = []
    for s, g in tr2.groupby("segment_id"):
        if len(g) < 5:
            continue
        cu = np.polyfit(g["dit"].values, g["uo"].values, 1)
        cv = np.polyfit(g["dit"].values, g["vo"].values, 1)
        rows.append((s, cu[0], cu[1], cv[0], cv[1], len(g)))
    b4 = pd.DataFrame(rows, columns=["segment_id", "au", "bu", "av", "bv", "n_train"])
    ev = ev.merge(b4, on="segment_id", how="left")
    ev["B4u"] = ev["au"] * ev["dit"] + ev["bu"]
    ev["B4v"] = ev["av"] * ev["dit"] + ev["bv"]
    # model
    ev = ev.merge(pred[["date", "segment_id", "u_pred", "v_pred"]],
                  on=["date", "segment_id"], how="left")
    return ev, tr, te, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=os.path.join("data", "SouthChinaSea", "2023_k200",
                                                    "processed_data_mean_train.csv"))
    ap.add_argument("--test", default=os.path.join("data", "SouthChinaSea", "2023_k200",
                                                   "processed_data_mean_test.csv"))
    ap.add_argument("--pred", default=os.path.join("outputs", "SouthChinaSea", "exp_k200_seasonal",
                                                   "full_prediction.csv"))
    ap.add_argument("--out-dir", default=os.path.join("outputs", "SouthChinaSea", "baselines"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    ev, tr, te, pred = build_frame(args.train, args.test, args.pred)
    need = ["u_pred", "B1u", "B2u", "B3u", "B4u"]
    n_before = len(ev)
    common = ev.dropna(subset=need).copy()
    print(f"[行集] 测试行 {n_before} -> 五种方法齐全的公共行 {len(common)} "
          f"（丢 {n_before - len(common)} 行：B1 缺 60、B2 缺 47 等）", flush=True)
    print(f"[行集] 覆盖 {common.segment_id.nunique()} 段, {common.date.nunique()} 天",
          flush=True)

    methods = {
        "model": ("u_pred", "v_pred"),
        "B1_prev_day": ("B1u", "B1v"),
        "B2_train_end": ("B2u", "B2v"),
        "B3_climatology": ("B3u", "B3v"),
        "B4_linear_trend": ("B4u", "B4v"),
    }

    rows = []
    for lead_label, sub in [("1", common[common.lead_day == 1]),
                            ("7", common[common.lead_day == 7]),
                            ("16", common[common.lead_day == 16]),
                            ("all", common)]:
        for name, (cu, cv) in methods.items():
            m = metrics(sub, sub[cu].values, sub[cv].values)
            cal = calibers(sub, sub[cu].values, sub[cv].values)
            rows.append({
                "model": name, "lead_day": lead_label,
                "n_rows": int(len(sub)), "n_segments": int(sub.segment_id.nunique()),
                **m, **cal,
                "mean_speed_pred": m["mean_speed_pred"],
            })
    tab = pd.DataFrame(rows)
    tab["note"] = tab["model"].map(
        lambda m: "nowcast baseline (lead-1 only); at lead>1 it uses observations inside the test block"
        if m == "B1_prev_day" else "")
    cols = ["model", "lead_day", "u", "v", "speed", "n_rows", "n_segments",
            "MAE_u", "MAE_v", "RMSE_u", "RMSE_v", "dir_err_deg", "R2_pooled",
            "R2_per_day", "R2_per_segment",
            "R2_u_per_day", "R2_v_per_day", "R2_speed_per_day",
            "R2_u_per_segment", "R2_v_per_segment", "R2_speed_per_segment",
            "R2_speed_segmean", "n_seg_speed",
            "mean_speed_true", "mean_speed_pred", "note"]
    tab = tab[cols]
    tab.to_csv(os.path.join(args.out_dir, "baseline_metrics.csv"), index=False, encoding="utf-8")
    print(tab.round(4).to_string(index=False), flush=True)

    # 逐行预测（复核用）
    pred_out = common[["date", "segment_id", "latitude", "longitude", "depth",
                       "lead_day", "uo", "vo"]].copy()
    for name, (cu, cv) in methods.items():
        pred_out[f"{name}_u"] = common[cu].values
        pred_out[f"{name}_v"] = common[cv].values
    pred_out.to_csv(os.path.join(args.out_dir, "baseline_predictions.csv"),
                    index=False, encoding="utf-8")

    # 三口径汇总（全测试窗，一行一个方法）
    cal_rows = []
    for name, (cu, cv) in methods.items():
        m = metrics(common, common[cu].values, common[cv].values)
        c = calibers(common, common[cu].values, common[cv].values)
        cal_rows.append({"method": name, **m, **c, "n_rows": int(len(common)),
                         "n_segments": int(common.segment_id.nunique())})
    cal_tab = pd.DataFrame(cal_rows)
    cal_tab.to_csv(os.path.join(args.out_dir, "caliber_metrics.csv"), index=False, encoding="utf-8")

    # 技巧分（相对 B2）
    ss_rows = []
    for lead_label, sub in [("1", common[common.lead_day == 1]),
                            ("7", common[common.lead_day == 7]),
                            ("16", common[common.lead_day == 16]),
                            ("all", common)]:
        b2 = metrics(sub, sub["B2u"].values, sub["B2v"].values)
        b2c = calibers(sub, sub["B2u"].values, sub["B2v"].values)
        for name, (cu, cv) in methods.items():
            m = metrics(sub, sub[cu].values, sub[cv].values)
            mc = calibers(sub, sub[cu].values, sub[cv].values)
            ss_rows.append({
                "lead_day": lead_label, "model": name,
                "n_rows": int(len(sub)),
                "MSE_u": m["RMSE_u"] ** 2, "MSE_v": m["RMSE_v"] ** 2,
                "MSE_vec": m["MSE_vec"],
                "SS_u": 1.0 - (m["RMSE_u"] ** 2) / (b2["RMSE_u"] ** 2),
                "SS_v": 1.0 - (m["RMSE_v"] ** 2) / (b2["RMSE_v"] ** 2),
                "SS_vec": 1.0 - m["MSE_vec"] / b2["MSE_vec"],
                "R2_per_day": mc["R2_per_day"], "R2_per_day_B2": b2c["R2_per_day"],
                "R2_per_segment": mc["R2_per_segment"],
                "R2_per_segment_B2": b2c["R2_per_segment"],
            })
    ss = pd.DataFrame(ss_rows)
    # B1 是 nowcast 基线：只有 lead 1 与 B2 同源可比；lead>1 时它使用了测试块内的观测，
    # 不能与 7/16 天预报并列，这里直接从跨 lead 对比中移除。
    ss = ss[~((ss["model"] == "B1_prev_day") & (ss["lead_day"] != "1"))].copy()
    ss["note"] = ss["model"].map(
        lambda m: "nowcast baseline (lead-1 only); at lead>1 it uses observations inside the test block"
        if m == "B1_prev_day" else "")
    ss.to_csv(os.path.join(args.out_dir, "skill_scores.csv"), index=False, encoding="utf-8")
    print("\n[技巧分 SS vs B2]")
    print(ss[["lead_day", "model", "SS_u", "SS_v", "SS_vec",
              "R2_per_day", "R2_per_day_B2"]].round(4).to_string(index=False), flush=True)

    summary = {
        "pred_source": os.path.abspath(args.pred),
        "train_rows": int(len(tr)), "test_rows": int(len(te)),
        "test_rows_used": int(len(common)),
        "dropped_rows": int(n_before - len(common)),
        "n_segments": int(common.segment_id.nunique()),
        "n_days": int(common.date.nunique()),
        "leads": {"1": "2023-09-15", "7": "2023-09-21", "16": "2023-09-30", "all": "16 天"},
        "definitions": {
            "u/v/speed": "各分量的池化 R²（在共同行集上）",
            "R2_pooled": "u、v 联合池化 R²（各自去均值后合并 SSE/SST）",
            "R2_per_day": "逐日跨段 R²（联合）再取 16 天中位数",
            "R2_per_segment": "逐段跨天 R²（联合）再取中位数",
            "dir_err_deg": f"真实速度>{MIN_SPEED_DIR} m/s 行的平均夹角误差",
            "SS": "1 - MSE_method / MSE_B2（同一行集）",
        },
    }
    with open(os.path.join(args.out_dir, "baseline_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n[输出] {args.out_dir}/baseline_metrics.csv 等 5 个文件")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
