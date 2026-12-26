#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
summarize_weight_search.py —— 汇总 train_pilot.py 的短程试跑结果。

输出：
  outputs/weight_search/summary.csv
  outputs/weight_search/summary.md
  outputs/weight_search/val_curves.png
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SEARCH = os.path.join(ROOT, "outputs", "weight_search")


def main() -> int:
    rows, curves = [], []
    for name in sorted(os.listdir(SEARCH)):
        d = os.path.join(SEARCH, name)
        sp = os.path.join(d, "pilot_summary.json")
        vp = os.path.join(d, "pilot_val.csv")
        if not (os.path.isfile(sp) and os.path.isfile(vp)):
            continue
        with open(sp, encoding="utf-8") as f:
            j = json.load(f)
        val = pd.read_csv(vp)
        curves.append((name, val))
        w = j["weights"]
        last = j["final"] or {}
        rows.append({
            "run": name,
            "data": w.get("data"), "dir": w.get("dir"), "phys": w.get("phys"),
            "cont": w.get("cont"), "geo": w.get("geo"), "act": w.get("act"),
            "tail_alpha": j["args"].get("tail_alpha"),
            "epochs": j["args"].get("epochs"),
            "mae_u": last.get("mae_u"), "mae_v": last.get("mae_v"),
            "mae_vec": last.get("mae_vec"),
            "r2_u": last.get("r2_u"), "r2_v": last.get("r2_v"),
            "dir_mae_deg": last.get("dir_mae_deg"),
            "final_Ro": j.get("final_Ro"),
            "sec_per_epoch": j.get("sec_per_epoch"),
        })

    df = pd.DataFrame(rows).sort_values("mae_vec").reset_index(drop=True)
    df.to_csv(os.path.join(SEARCH, "summary.csv"), index=False, encoding="utf-8-sig")

    lines = ["# 损失权重短程试跑汇总", "",
             "| run | data | dir | phys | cont | geo | tail α | MAE(u+v)/2 | R²u | R²v | 方向误差 | Ro |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r in df.iterrows():
        lines.append(
            f"| {r['run']} | {r['data']:g} | {r['dir']:g} | {r['phys']:g} | {r['cont']:g} | "
            f"{r['geo']:g} | {r['tail_alpha']:g} | {r['mae_vec']:.5f} | {r['r2_u']:.3f} | "
            f"{r['r2_v']:.3f} | {r['dir_mae_deg']:.1f}° | {r['final_Ro']:.4f} |"
        )
    with open(os.path.join(SEARCH, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    fig, ax = plt.subplots(figsize=(9, 5))
    for name, val in curves:
        ax.plot(val["epoch"], val["mae_vec"], label=name)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation MAE(u,v) [m/s]")
    ax.set_title("Loss-weight search: validation MAE")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(SEARCH, "val_curves.png"), dpi=140)

    print("\n".join(lines))
    print(f"\nSaved: {os.path.join(SEARCH, 'summary.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
