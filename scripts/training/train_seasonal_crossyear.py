#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""New seasonal-time cross-year training strategy.

Train on 2022-2024 and test on 2025 while giving the network:
    t, sin(2*pi*t), cos(2*pi*t), x, y, z
where t is annual phase in [0, 1].
"""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import argparse, os, subprocess, sys

PY = sys.executable


def run(cmd, log_path=None):
    env = dict(os.environ); env["PYTHONIOENCODING"] = "utf-8"
    print(">>", " ".join(cmd), flush=True)
    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as fh:
            return subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    return subprocess.call(cmd, env=env)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=6000)
    ap.add_argument("--post", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)
    train_cmd = [PY, os.path.join("scripts", "training", "train.py"),
                 "--train", args.train, "--test", args.test, "--output", args.output,
                 "--log-loss", "--device", args.device, "--epochs", str(args.epochs),
                 "--seed", "42", "--loss-mode", "tail", "--tail-alpha", "1.0",
                 "--b0-mode", "field", "--data-weight", "400", "--dir-weight", "1",
                 "--phys-weight", "12", "--cont-weight", "5", "--geo-weight", "0.2",
                 "--act-weight", "1", "--static-weights", "--omega0", "30",
                 "--width", "128", "--layers", "3", "--lr-decay", "cosine", "--seasonal-time"]
    rc = run(train_cmd, os.path.join(args.output, "train_console.log"))
    print("train returncode", rc)
    if rc != 0 or not args.post:
        return
    # Post processing uses the same seasonal feature construction.
    run([PY, os.path.join("scripts", "analysis", "export_physics_params.py"),
         "--input-csv", args.test, "--train-csv", args.train,
         "--model", os.path.join(args.output, "model_final.pt"), "--output-dir", args.output,
         "--b0-mode", "field", "--omega0", "30", "--width", "128", "--layers", "3", "--seasonal-time"],
        os.path.join(args.output, "export_console.log"))
    run([PY, os.path.join("scripts", "analysis", "analyze_physics_consistency.py"),
         "--model", os.path.join(args.output, "model_final.pt"), "--train-csv", args.train,
         "--test-csv", args.test, "--device", "cpu", "--seasonal-time",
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


if __name__ == "__main__":
    main()
