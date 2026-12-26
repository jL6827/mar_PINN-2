#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Extended seasonal cross-year training strategy.

Train on 2019-2024 and test on 2025 using the same network inputs as the
seasonal strategy:
    t, sin(2*pi*t), cos(2*pi*t), x, y, z

The expanded dataset is prepared in data/B3_crossyear_ext.  This wrapper keeps
the original momentum/continuity equations unchanged and writes all artefacts
to a new output directory.
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import argparse, os, subprocess, sys

PY = sys.executable


def run(cmd, log_path=None):
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    print(">>", " ".join(cmd), flush=True)
    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as fh:
            return subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    return subprocess.call(cmd, env=env)


def main():
    ap = argparse.ArgumentParser(description="2019-2024 extended seasonal strategy")
    ap.add_argument("--train", default=os.path.join("data", "B3_crossyear_ext", "processed_data_mean_train.csv"))
    ap.add_argument("--test", default=os.path.join("data", "B3_crossyear_ext", "processed_data_mean_test.csv"))
    ap.add_argument("--output", default=os.path.join("outputs", "B3_crossyear_ext", "2025", "exp_seasonal_ext"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=3000)
    ap.add_argument("--post", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)

    train_cmd = [PY, os.path.join("scripts", "training", "train.py"),
                 "--train", args.train, "--test", args.test, "--output", args.output,
                 "--log-loss", "--log-loss-every", "50", "--device", args.device,
                 "--epochs", str(args.epochs), "--seed", "42", "--loss-mode", "tail",
                 "--tail-alpha", "1.0", "--b0-mode", "field", "--data-weight", "400",
                 "--dir-weight", "1", "--phys-weight", "12", "--cont-weight", "5",
                 "--geo-weight", "0.2", "--act-weight", "1", "--static-weights",
                 "--omega0", "30", "--width", "128", "--layers", "3",
                 "--lr", "1e-4", "--ro-lr", "5e-4", "--lr-decay", "cosine",
                 "--seasonal-time", "--log-every", "500"]
    rc = run(train_cmd, os.path.join(args.output, "train_console.log"))
    print("train returncode", rc)
    if rc != 0 or not args.post:
        return rc

    run([PY, os.path.join("scripts", "analysis", "export_physics_params.py"),
         "--input-csv", args.test, "--train-csv", args.train,
         "--model", os.path.join(args.output, "model_final.pt"),
         "--output-dir", args.output, "--b0-mode", "field", "--omega0", "30",
         "--width", "128", "--layers", "3", "--seasonal-time"],
        os.path.join(args.output, "export_console.log"))
    run([PY, os.path.join("scripts", "analysis", "analyze_physics_consistency.py"),
         "--model", os.path.join(args.output, "model_final.pt"),
         "--train-csv", args.train, "--test-csv", args.test,
         "--device", "cpu", "--seasonal-time",
         "--json", os.path.join(args.output, "physics_consistency.json")],
        os.path.join(args.output, "physics_consistency_console.log"))
    run([PY, os.path.join("scripts", "plots", "plot_uv_compare.py"),
         "--csv", os.path.join(args.output, "full_prediction.csv"),
         "--outdir", os.path.join(args.output, "fig")],
        os.path.join(args.output, "plot_console.log"))
    run([PY, os.path.join("scripts", "analysis", "analyze_vertical_velocity.py"),
         "--prediction-csv", os.path.join(args.output, "full_prediction.csv"),
         "--output-dir", args.output],
        os.path.join(args.output, "vertical_velocity_console.log"))
    run([PY, os.path.join("scripts", "plots", "plot_field_alternatives.py"),
         "--run", args.output,
         "--outdir", os.path.join(args.output, "fig_fields"),
         "--num-dates", "3", "--min-date-gap", "14"],
        os.path.join(args.output, "field_plot_console.log"))
    monthly = os.path.join("outputs", "B3_crossyear_ext", "monthly_metrics_ext.csv")
    run([PY, os.path.join("scripts", "analysis", "summarize_crossyear_months.py"),
         "--run", args.output, "--out", monthly],
        os.path.join(args.output, "monthly_console.log"))
    run([PY, os.path.join("scripts", "plots", "plot_crossyear_months.py"),
         "--run", args.output, "--monthly-csv", monthly,
         "--outdir", os.path.join("outputs", "B3_crossyear_ext", "fig_ext")],
        os.path.join(args.output, "monthly_plot_console.log"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
