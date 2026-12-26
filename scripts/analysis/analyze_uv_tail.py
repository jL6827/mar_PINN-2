#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analyze_uv_tail.py —— 量化 u/v 预测-真实散点图的“拖尾”（幅度收缩）与精度指标。

拖尾的数值特征：
  1) 回归斜率 slope(pred ~ true) 明显小于 1（大值被压幅，散点偏离 1:1 线）；
  2) 高速度分位（默认 top 10%）的斜率进一步下降、MAE 增大；
  3) std(pred)/std(true) < 1。

用法：
  python analyze_uv_tail.py --pred outputs/exp_11/full_prediction.csv
  python analyze_uv_tail.py --pred outputs/exp_11 outputs/exp_12 outputs/exp_13
  python analyze_uv_tail.py --pred outputs/exp_11 --json outputs/exp_11/tail_metrics.json
"""

# --- 把项目根目录加入模块搜索路径（脚本/模块已按功能分类）---
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))

import argparse
import json
import os

import numpy as np
import pandas as pd


def _slope(t, p):
    if len(t) < 3 or np.std(t) < 1e-12:
        return float("nan")
    return float(np.polyfit(t, p, 1)[0])


def compute_metrics(df, tail_q=90.0):
    u_t = df["u_true"].to_numpy(dtype=float)
    v_t = df["v_true"].to_numpy(dtype=float)
    u_p = df["u_pred"].to_numpy(dtype=float)
    v_p = df["v_pred"].to_numpy(dtype=float)

    sp_true = np.hypot(u_t, v_t)
    sp_pred = np.hypot(u_p, v_p)
    thr = float(np.percentile(sp_true, tail_q))
    big = sp_true > thr

    m = {
        "n": int(len(df)),
        "mae_u": float(np.abs(u_p - u_t).mean()),
        "mae_v": float(np.abs(v_p - v_t).mean()),
        "rmse_u": float(np.sqrt(np.mean((u_p - u_t) ** 2))),
        "rmse_v": float(np.sqrt(np.mean((v_p - v_t) ** 2))),
        "vec_mae": float(np.hypot(u_p - u_t, v_p - v_t).mean()),
        "slope_u": _slope(u_t, u_p),
        "slope_v": _slope(v_t, v_p),
        "corr_u": float(np.corrcoef(u_t, u_p)[0, 1]),
        "corr_v": float(np.corrcoef(v_t, v_p)[0, 1]),
        "std_ratio_u": float(np.std(u_p) / (np.std(u_t) + 1e-12)),
        "std_ratio_v": float(np.std(v_p) / (np.std(v_t) + 1e-12)),
        "std_ratio_speed": float(np.std(sp_pred) / (np.std(sp_true) + 1e-12)),
        f"top{int(100 - tail_q)}pct_threshold": thr,
        f"top{int(100 - tail_q)}pct_slope_u": _slope(u_t[big], u_p[big]),
        f"top{int(100 - tail_q)}pct_slope_v": _slope(v_t[big], v_p[big]),
        f"top{int(100 - tail_q)}pct_mae_u": float(np.abs(u_p[big] - u_t[big]).mean()),
        f"top{int(100 - tail_q)}pct_mae_v": float(np.abs(v_p[big] - v_t[big]).mean()),
    }
    # 拖尾评分：越接近 0 越好（斜率偏离 1 + 幅度收缩）
    m["tail_score"] = float(
        abs(1 - m["slope_u"]) + abs(1 - m["slope_v"])
        + abs(1 - m["std_ratio_u"]) + abs(1 - m["std_ratio_v"])
    )
    return m


def resolve(path):
    """接受目录（自动找 full_prediction.csv）或 CSV 文件路径。"""
    if os.path.isdir(path):
        csv = os.path.join(path, "full_prediction.csv")
        if not os.path.exists(csv):
            raise SystemExit(f"目录中没有 full_prediction.csv: {path}")
        return path, csv
    return os.path.dirname(os.path.abspath(path)), path


def main():
    ap = argparse.ArgumentParser(description="分析 u/v 散点拖尾与精度指标")
    ap.add_argument("--pred", nargs="+", required=True, help="full_prediction.csv 路径或所在目录（可多个）")
    ap.add_argument("--tail-q", type=float, default=90.0, help="高速度分位阈值（默认 90，即 top 10%%）")
    ap.add_argument("--json", default=None, help="把所有结果写入该 JSON 文件（仅最后指定的层级可省略）")
    ap.add_argument("--csv", default=None, help="把所有结果汇总写入该 CSV 文件")
    args = ap.parse_args()

    rows = []
    for p in args.pred:
        run_dir, csv_path = resolve(p)
        df = pd.read_csv(csv_path)
        m = compute_metrics(df, tail_q=args.tail_q)
        m["run"] = os.path.basename(run_dir.rstrip("\\/")) or run_dir
        m["path"] = csv_path
        rows.append(m)

        if args.json:
            out = args.json if len(args.pred) == 1 else os.path.join(run_dir, "tail_metrics.json")
            with open(out, "w", encoding="utf-8") as f:
                json.dump(m, f, ensure_ascii=False, indent=2)
            print(f"指标已写入: {out}")

    cols = ["run", "mae_u", "mae_v", "vec_mae", "rmse_u", "rmse_v",
            "slope_u", "slope_v", "std_ratio_u", "std_ratio_v", "std_ratio_speed",
            "corr_u", "corr_v", "tail_score",
            f"top{int(100-args.tail_q)}pct_slope_u", f"top{int(100-args.tail_q)}pct_slope_v",
            f"top{int(100-args.tail_q)}pct_mae_u", f"top{int(100-args.tail_q)}pct_mae_v"]
    table = pd.DataFrame(rows)[cols]
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 50)
    print(table.round(4).to_string(index=False))

    if args.csv:
        table.to_csv(args.csv, index=False, encoding="utf-8")
        print(f"汇总表已写入: {args.csv}")


if __name__ == "__main__":
    main()
