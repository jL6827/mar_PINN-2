#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_all_years.py —— 按年份批量训练，策略与参数完全沿用 outputs/2023/exp_15。

对每个年份 y：
  输入：data/<y>/processed_data_mean_train.csv 与 _test.csv
  输出：outputs/<y>/exp_15/（结构与 outputs/2023/exp_15 一致）

exp_15 参数（来自 outputs/2023/exp_15/training_summary.txt）：
  epochs=6000, seed=42, loss-mode=tail, tail-alpha=1.0, b0-mode=field,
  data=400, dir=1, phys=12, cont=5, geo=0.2, act=1,
  static-weights, omega0=30, width=128, layers=3, lr-decay=cosine

用法：
  python train_all_years.py --years 2022 2024 2025 2026
  python train_all_years.py --years 2022 --post        # 训练后自动导出+诊断+出图
  python train_all_years.py --years 2022 --dry-run     # 只打印将执行的命令
"""

# --- 把项目根目录加入模块搜索路径（脚本/模块已按功能分类）---
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))

import argparse
import os
import subprocess
import sys

PY = sys.executable
EXP15_ARGS = [
    "--log-loss",
    "--epochs", "6000",
    "--seed", "42",
    "--loss-mode", "tail",
    "--tail-alpha", "1.0",
    "--b0-mode", "field",
    "--data-weight", "400",
    "--dir-weight", "1",
    "--phys-weight", "12",
    "--cont-weight", "5",
    "--geo-weight", "0.2",
    "--act-weight", "1",
    "--static-weights",
    "--omega0", "30",
    "--width", "128",
    "--layers", "3",
    "--lr-decay", "cosine",
]


def run(cmd, log_path=None):
    print(">>", " ".join(cmd), flush=True)
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"          # 中文 Windows 下避免 GBK 崩溃
    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as fh:
            return subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    return subprocess.call(cmd, env=env)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", type=int, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--exp", default="exp_15", help="输出实验目录名（默认 exp_15）")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--post", action="store_true", help="训练后执行导出/物理一致性/出图")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    for y in args.years:
        tr = os.path.join(args.data_root, str(y), "processed_data_mean_train.csv")
        te = os.path.join(args.data_root, str(y), "processed_data_mean_test.csv")
        out = os.path.join(args.out_root, str(y), args.exp)
        if not (os.path.exists(tr) and os.path.exists(te)):
            print(f"[跳过] {y}: 缺少数据文件\n        {tr}\n        {te}")
            continue

        os.makedirs(out, exist_ok=True)
        cmd = [PY, os.path.join("scripts", "training", "train.py"), "--train", tr, "--test", te, "--output", out,
               "--device", args.device] + EXP15_ARGS
        if args.dry_run:
            print(">>", " ".join(cmd)); continue

        rc = run(cmd, log_path=os.path.join(out, "train_console.log"))
        print(f"[训练] {y} 完成，returncode={rc}")
        if rc != 0:
            continue

        if args.post:
            model = os.path.join(out, "model_final.pt")
            run([PY, os.path.join("scripts", "analysis", "export_physics_params.py"), "--input-csv", te, "--train-csv", tr,
                 "--model", model, "--output-dir", out, "--b0-mode", "field",
                 "--omega0", "30", "--width", "128", "--layers", "3"],
                log_path=os.path.join(out, "export_console.log"))
            run([PY, os.path.join("scripts", "analysis", "analyze_physics_consistency.py"), "--model", model, "--train-csv", tr,
                 "--test-csv", te, "--device", "cpu", "--json",
                 os.path.join(out, "physics_consistency.json")],
                log_path=os.path.join(out, "physics_consistency_console.log"))
            run([PY, os.path.join("scripts", "plots", "plot_uv_compare.py"), "--csv", os.path.join(out, "full_prediction.csv"),
                 "--outdir", os.path.join(out, "fig")],
                log_path=os.path.join(out, "plot_console.log"))
            pred_for_wz = os.path.join(out, "full_field_prediction.csv") if os.path.exists(os.path.join(out, "full_field_prediction.csv")) else os.path.join(out, "full_prediction.csv")
            run([PY, os.path.join("scripts", "analysis", "analyze_vertical_velocity.py"),
                 "--prediction-csv", pred_for_wz, "--output-dir", out],
                log_path=os.path.join(out, "vertical_velocity_console.log"))


if __name__ == "__main__":
    main()
