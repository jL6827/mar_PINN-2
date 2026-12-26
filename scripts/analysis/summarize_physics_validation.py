#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
summarize_physics_validation.py —— 汇总“精度（R²）”与“微分方程一致性（相对失衡度）”。

判据：R² 用于排除“把解压成接近零”的退化解；相对失衡度用于衡量方程被满足的程度。
只有两者同时满足（R² ≥ 阈值 且 相对失衡度尽量低），才说明方程理论得到了数据支持的验证。

用法：
  python summarize_physics_validation.py --runs outputs/exp_p3 outputs/exp_p4 outputs/exp_p5 \
      --labels p3 p4 final --r2-min 0.8 --csv outputs/physics_validation_summary.csv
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


def acc(run):
    csv = os.path.join(run, "full_prediction.csv")
    d = pd.read_csv(csv)
    out = {}
    for c in ("u", "v"):
        t = d[c + "_true"].to_numpy(float); p = d[c + "_pred"].to_numpy(float)
        out[f"R2_{c}"] = 1 - np.sum((t - p) ** 2) / np.sum((t - t.mean()) ** 2)
        out[f"mae_{c}"] = float(np.abs(p - t).mean())
        out[f"slope_{c}"] = float(np.polyfit(t, p, 1)[0])
    return out


def phys(run):
    """读取 analyze_physics_consistency.py 的输出；缺失时填 NaN（便于横向比较老运行）。"""
    keys = ["rms_res_u", "rms_res_v", "rms_cont",
            "rel_imbalance_u", "rel_imbalance_v", "rel_imbalance_cont", "Ro"]
    path = os.path.join(run, "physics_consistency.json")
    if not os.path.exists(path):
        return {k: float("nan") for k in keys}
    with open(path, encoding="utf-8") as f:
        j = json.load(f)
    return {k: j.get(k, float("nan")) for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", default=None)
    ap.add_argument("--r2-min", type=float, default=0.8)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--md", default=None)
    args = ap.parse_args()

    labels = args.labels or [os.path.basename(r.rstrip("\\/")) for r in args.runs]
    rows = []
    for run, lab in zip(args.runs, labels):
        row = {"run": lab, **acc(run), **phys(run)}
        row["pass_R2"] = bool(row["R2_u"] >= args.r2_min and row["R2_v"] >= args.r2_min)
        # 物理一致性综合分：三个相对失衡度的均值（越小越好）
        row["phys_score"] = float(np.mean([row["rel_imbalance_u"], row["rel_imbalance_v"],
                                           row["rel_imbalance_cont"]]))
        rows.append(row)

    df = pd.DataFrame(rows)
    cols = ["run", "R2_u", "R2_v", "pass_R2", "mae_u", "mae_v", "slope_u", "slope_v",
            "rms_res_u", "rms_res_v", "rms_cont",
            "rel_imbalance_u", "rel_imbalance_v", "rel_imbalance_cont", "phys_score", "Ro"]
    df = df[cols]

    pd.set_option("display.width", 240); pd.set_option("display.max_columns", 40)
    print(df.round(4).to_string(index=False))

    if args.csv:
        df.to_csv(args.csv, index=False, encoding="utf-8")
        print(f"CSV 已写入: {args.csv}")

    if args.md:
        # 手写 Markdown 表格，避免依赖可选的 tabulate 包
        cols_md = [str(c) for c in df.columns]
        lines = ["| " + " | ".join(cols_md) + " |",
                 "|" + "|".join(["---"] * len(cols_md)) + "|"]
        for _, r in df.iterrows():
            cells = []
            for c in df.columns:
                v = r[c]
                if isinstance(v, bool):
                    cells.append("是" if v else "否")
                elif isinstance(v, (int, float)):
                    cells.append("nan" if v != v else f"{v:.4f}")
                else:
                    cells.append(str(v))
            lines.append("| " + " | ".join(cells) + " |")
        with open(args.md, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"Markdown 已写入: {args.md}")


if __name__ == "__main__":
    main()
