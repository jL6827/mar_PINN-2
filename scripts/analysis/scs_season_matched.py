#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scs_season_matched.py —— A3-3 季节匹配重算 + 混淆归因（不重训）。

用已有的 exp_S1/full_prediction.csv，把 S1（随机切分、全季）的指标限制到
  W1 = 2023-09-15..09-30（与 S2 同窗口）
  W2 = 2023-07-01..07-31（与 S3 同窗口）
重算；persistence 取窗口内同段前一日观测 U(t−1)。S2/S3 用各自完整测试块作参照。

输出 outputs/SouthChinaSea/split_study/season_matched.csv 与 attribution.json。

用法：
  & 'E:\\envs\\Anaconda3\\envs\\mar_PINN-2\\python.exe' scripts\\analysis\\scs_season_matched.py
"""

from __future__ import annotations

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

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, _ROOT)
from scripts.analysis.scs_baselines import metrics, calibers  # noqa: E402

SPLIT_DIR = os.path.join("outputs", "SouthChinaSea", "split_study")
FULL = os.path.join("data", "SouthChinaSea", "2023_k200_clean", "processed_data_mean.csv")
WINDOWS = {"W1": ("2023-09-15", "2023-09-30"), "W2": ("2023-07-01", "2023-07-31")}


def eval_window(pred_csv, w0, w1, obs, tag):
    pred = pd.read_csv(pred_csv)
    pred["date"] = pd.to_datetime(pred["date_str"]).dt.strftime("%Y-%m-%d")
    pred["d"] = pd.to_datetime(pred["date"])
    m = pred[(pred["d"] >= pd.Timestamp(w0)) & (pred["d"] <= pd.Timestamp(w1))].copy()
    prev = obs[["d", "segment_id", "uo", "vo"]].copy()
    prev["d"] = prev["d"] + pd.Timedelta(days=1)
    m = m.merge(prev.rename(columns={"uo": "pu", "vo": "pv"}),
                on=["d", "segment_id"], how="left")
    n0 = len(m)
    m = m.dropna(subset=["pu", "pv", "u_pred", "v_pred", "u_true", "v_true"])
    mm = metrics(m, m["u_pred"].values, m["v_pred"].values)
    mb = metrics(m, m["pu"].values, m["pv"].values)
    cal = calibers(m, m["u_pred"].values, m["v_pred"].values)
    calb = calibers(m, m["pu"].values, m["pv"].values)
    ss = 1.0 - mm["MSE_vec"] / mb["MSE_vec"]
    row = {
        "split": tag, "window": f"{w0}..{w1}",
        "n_rows": int(len(m)), "n_dropped": int(n0 - len(m)),
        "n_days": int(m["date"].nunique()), "n_segments": int(m["segment_id"].nunique()),
        "MAE_u": mm["MAE_u"], "MAE_v": mm["MAE_v"], "dir_err_deg": mm["dir_err_deg"],
        "R2_pooled": mm["R2_pooled"], "R2_per_day": cal["R2_per_day"],
        "R2_per_segment": cal["R2_per_segment"],
        "R2_u": mm["u"], "R2_v": mm["v"], "R2_speed": mm["speed"],
        "MAE_u_pers": mb["MAE_u"], "MAE_v_pers": mb["MAE_v"],
        "R2_pooled_pers": mb["R2_pooled"], "R2_per_day_pers": calb["R2_per_day"],
        "R2_per_segment_pers": calb["R2_per_segment"],
        "SS_vec": ss,
        "baseline": "U(t-1)", "baseline_lead_days": "1",
        "note": "S1 随机切分在该窗口的重算，persistence=同窗口 U(t-1)",
    }
    print(f"[{tag}] {w0}..{w1} n={len(m)}（丢 {n0 - len(m)} 行）| MAE_u {mm['MAE_u']:.4f} | "
          f"R2 池化 {mm['R2_pooled']:.3f} | R2 逐日 {cal['R2_per_day']:.3f} | "
          f"R2 逐段 {cal['R2_per_segment']:.3f} | 方向 {mm['dir_err_deg']:.1f}° | "
          f"pers MAE_u {mb['MAE_u']:.4f} | SS_vec {ss:+.3f}", flush=True)
    return row


def main():
    full = pd.read_csv(FULL)
    full["date"] = pd.to_datetime(full["date"]).dt.strftime("%Y-%m-%d")
    obs = full[["date", "segment_id", "uo", "vo"]].copy()
    obs["d"] = pd.to_datetime(obs["date"])

    rows = []
    s1 = os.path.join(SPLIT_DIR, "exp_S1", "full_prediction.csv")
    for w, (a, b) in WINDOWS.items():
        rows.append(eval_window(s1, a, b, obs, f"S1_{w}"))

    # 参照行沿用 A3-2 已公布的 S2 / S3（各自 persistence 行集），保证与 split_metrics.csv 一致
    sm = pd.read_csv(os.path.join(SPLIT_DIR, "split_metrics.csv")).set_index("split")
    ref = {
        "S2": ("2023-09-15..2023-09-30", "B2 (2023-09-14 frozen)", "1-16"),
        "S3": ("2023-07-01..2023-07-31", "B2' (2023-06-30 frozen)", "1-31"),
    }
    for tag, (win, base, lead) in ref.items():
        r = sm.loc[tag]
        rows.append({
            "split": tag, "window": win, "baseline": base, "baseline_lead_days": lead,
            "n_rows": int(r.n_rows), "n_dropped": int(r.n_dropped),
            "n_days": int(r.n_days), "n_segments": int(r.n_segments),
            "MAE_u": float(r.MAE_u), "MAE_v": float(r.MAE_v),
            "dir_err_deg": float(r.dir_err_deg), "R2_pooled": float(r.R2_pooled),
            "R2_per_day": float(r.R2_per_day), "R2_per_segment": float(r.R2_per_segment),
            "R2_u": float(r.R2_u), "R2_v": float(r.R2_v), "R2_speed": float(r.R2_speed),
            "MAE_u_pers": float(r.MAE_u_pers), "MAE_v_pers": float(r.MAE_v_pers),
            "R2_pooled_pers": float(r.R2_pooled_pers),
            "R2_per_day_pers": float(r.R2_per_day_pers),
            "R2_per_segment_pers": (float(r.R2_per_segment_pers)
                                    if "R2_per_segment_pers" in r.index else float("nan")),
            "SS_vec": float(r.SS_vec),
            "note": "参照行，取自 A3-2 split_metrics.csv（各自 persistence 行集）",
        })
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(SPLIT_DIR, "season_matched.csv"), index=False, encoding="utf-8")

    g = tab.set_index("split")
    s1w1, s1w2, s2, s3 = g.loc["S1_W1"], g.loc["S1_W2"], g.loc["S2"], g.loc["S3"]
    attr = {
        "split_effect_W1": {
            "pair": "S1_W1 vs S2", "MAE_u_S1W1": float(s1w1.MAE_u), "MAE_u_S2": float(s2.MAE_u),
            "dMAE_u_S2_minus_S1W1": float(s2.MAE_u - s1w1.MAE_u),
            "ratio_S2_over_S1W1": float(s2.MAE_u / s1w1.MAE_u),
            "dR2seg_S1W1_minus_S2": float(s1w1.R2_per_segment - s2.R2_per_segment),
        },
        "split_effect_W2": {
            "pair": "S1_W2 vs S3", "MAE_u_S1W2": float(s1w2.MAE_u), "MAE_u_S3": float(s3.MAE_u),
            "dMAE_u_S3_minus_S1W2": float(s3.MAE_u - s1w2.MAE_u),
            "ratio_S3_over_S1W2": float(s3.MAE_u / s1w2.MAE_u),
            "dR2seg_S1W2_minus_S3": float(s1w2.R2_per_segment - s3.R2_per_segment),
        },
        "season_effect_S1": {
            "pair": "S1_W2 vs S1_W1", "MAE_u_W1": float(s1w1.MAE_u), "MAE_u_W2": float(s1w2.MAE_u),
            "dMAE_u_W2_minus_W1": float(s1w2.MAE_u - s1w1.MAE_u),
            "ratio_W2_over_W1": float(s1w2.MAE_u / s1w1.MAE_u),
            "dR2seg_W1_minus_W2": float(s1w1.R2_per_segment - s1w2.R2_per_segment),
        },
    }
    split_d = abs(attr["split_effect_W1"]["dMAE_u_S2_minus_S1W1"])
    season_d = abs(attr["season_effect_S1"]["dMAE_u_W2_minus_W1"])
    attr["dominant"] = "split" if split_d > season_d else "season"
    attr["split_vs_season_MAE"] = {"split_abs": split_d, "season_abs": season_d,
                                   "ratio": float(split_d / season_d) if season_d > 0 else None}
    with open(os.path.join(SPLIT_DIR, "attribution.json"), "w", encoding="utf-8") as f:
        json.dump(attr, f, ensure_ascii=False, indent=2)

    print("\n[归因表]")
    print(f"  S1-W1 vs S2（同季节，异切分）: MAE_u {s1w1.MAE_u:.4f} vs {s2.MAE_u:.4f} "
          f"(S2/S1W1={attr['split_effect_W1']['ratio_S2_over_S1W1']:.2f}); "
          f"R2逐段 {s1w1.R2_per_segment:+.3f} vs {s2.R2_per_segment:+.3f}")
    print(f"  S1-W2 vs S3（同季节，异切分）: MAE_u {s1w2.MAE_u:.4f} vs {s3.MAE_u:.4f} "
          f"(S3/S1W2={attr['split_effect_W2']['ratio_S3_over_S1W2']:.2f}); "
          f"R2逐段 {s1w2.R2_per_segment:+.3f} vs {s3.R2_per_segment:+.3f}")
    print(f"  S1-W1 vs S1-W2（同切分，异季节）: MAE_u {s1w1.MAE_u:.4f} vs {s1w2.MAE_u:.4f} "
          f"(W2/W1={attr['season_effect_S1']['ratio_W2_over_W1']:.2f})")
    print(f"  主导项: {attr['dominant']}（split |ΔMAE|={split_d:.4f} vs "
          f"season |ΔMAE|={season_d:.4f}，比值 {attr['split_vs_season_MAE']['ratio']:.1f}）")
    print(f"[输出] {os.path.join(SPLIT_DIR, 'season_matched.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
