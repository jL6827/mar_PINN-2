#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chronological streaming training for the B3 2023 (Sep-10 split) dataset.

Difference to scripts/training/train_reproduction.py (full batch, one step = all
19 400 rows, row order irrelevant):

  * the training rows are streamed as *consecutive day blocks in calendar order*,
    a fixed number of days per optimizer step,
  * the stream is never shuffled: step k+1 always sees the days that follow
    step k, wrapping around to 2023-03-01 after 2023-09-10,
  * so the model sees the season in the order it happened, and the training
    trajectory ends at the end of the training window (09-10), i.e. right
    before the test period (09-11 .. 09-30) -- a sequential / online-style
    protocol instead of a shuffled or full-batch one.

Everything else (losses, weights, optimiser, Ro/B0/B1 regularisation, clamps,
architecture) is byte-for-byte the same as train_reproduction.py, so the only
changed variable is the *order/batching of the input* (plus optionally the time
input itself, see --time-mode).

--time-mode dead : keep time_abs = 0 (what all previous runs used); the model
                   cannot see the date at all, so the input order can only act
                   through the optimisation path.
--time-mode day  : feed time_abs = t_numeric (day index), normalised by the
                   scaler fitted on the training window -> the test days
                   (194..213) sit just above 1.0, a mild extrapolation.

Usage:
  python scripts/training/train_chrono.py --train data/B3_time/2023_sep10/processed_data_mean_train.csv \
      --test data/B3_time/2023_sep10/processed_data_mean_test.csv \
      --output outputs/B3_time/2023_sep10/chrono_dead --steps 20000 --batch-days 1 --time-mode dead
"""
import os as _os
import sys as _sys

try:
    _sys.stdout.reconfigure(encoding="utf-8")
    _sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from core.config import ModelConfig
from core.data_loader import load_csv_data_from_df
from core.physics_model import EnhancedPhysicsInformedThermocline
from core.compute_approximate_velocity import compute_velocity
from core.compute_physics_residual import compute_residuals
from core.physics_residual import geometric_constraint
from core.utils import prepare_inputs
from core.save_utils import PredictionSaver
from scripts.training.train_reproduction import (
    old_direction_loss, old_value_loss, old_activation_loss,
)


# ------------------------------------------------------------------ metrics
def _m(true, pred):
    true = np.asarray(true, dtype=float).ravel()
    pred = np.asarray(pred, dtype=float).ravel()
    err = pred - true
    ss_tot = float(np.sum((true - true.mean()) ** 2))
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "bias": float(np.mean(err)),
        "r2": float(1.0 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else float("nan"),
        "r": float(np.corrcoef(true, pred)[0, 1]) if np.std(true) > 0 and np.std(pred) > 0 else float("nan"),
        "slope": float(np.polyfit(true, pred, 1)[0]) if np.std(true) > 0 else float("nan"),
        "pred_std": float(np.std(pred)),
        "true_std": float(np.std(true)),
    }


def _vm(ut, vt, up, vp):
    st = np.hypot(ut, vt)
    sp = np.hypot(up, vp)
    err = np.hypot(up - ut, vp - vt)
    cos = (ut * up + vt * vp) / (st * sp + 1e-12)
    return {
        "vector_rmse": float(np.sqrt(np.mean(err ** 2))),
        "mean_cosine": float(np.mean(cos)),
        "speed_rmse": float(np.sqrt(np.mean((sp - st) ** 2))),
        "true_speed_mean": float(np.mean(st)),
        "pred_speed_mean": float(np.mean(sp)),
    }


def _report(u_true, v_true, u_pred, v_pred, scale):
    ut, vt = u_true / scale, v_true / scale
    up, vp = u_pred / scale, v_pred / scale
    out = {"u": _m(ut, up), "v": _m(vt, vp)}
    out.update({"vector": _vm(ut, vt, up, vp), "n": int(ut.size)})
    return out


@torch.no_grad()
def _predict(model, x, y, z, t):
    (u, v, _ub, _vb, _th, _et, _z0, _P, _g1, _g2, _h1, _h2, _c2, _c3) = compute_velocity(model, x, y, z, t)
    return u.detach().cpu().numpy().ravel(), v.detach().cpu().numpy().ravel()


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=20000, help="optimiser steps (= mini-batch updates)")
    ap.add_argument("--batch-days", type=int, default=1, help="consecutive calendar days per step")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--time-mode", choices=["dead", "day"], default="dead")
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--target-scale", type=float, default=1.0, help="100.0 when the CSV holds uo/vo x100")
    args = ap.parse_args()

    os.makedirs(args.output, exist_ok=True)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device if (args.device != "cuda:0" or torch.cuda.is_available()) else "cpu")
    print(f"device={device}  steps={args.steps}  batch_days={args.batch_days}  "
          f"time_mode={args.time_mode}  target_scale={args.target_scale}", flush=True)

    train_df = pd.read_csv(args.train)
    test_df = pd.read_csv(args.test)
    if args.time_mode == "day":
        for df in (train_df, test_df):
            df["time_abs"] = pd.to_numeric(df["t_numeric"], errors="coerce").astype(float)
    else:
        for df in (train_df, test_df):
            if "time_abs" in df.columns:
                df["time_abs"] = 0.0

    t, x, y, z, u_true, v_true, sm, orig = load_csv_data_from_df(train_df, device=device, fit_scaler=True)
    t_t, x_t, y_t, z_t, u_true_t, v_true_t, _, orig_t = load_csv_data_from_df(
        test_df, device=device, scaler_mgr=sm, fit_scaler=False)

    # ---- chronological day stream -------------------------------------------------
    day_key = orig["t_numeric"].to_numpy().astype(int)
    days = np.unique(day_key)
    per_day = int(len(day_key) // len(days))
    blocks = [np.where(day_key == d)[0] for d in days]
    assert all(len(b) == per_day for b in blocks), "each day must have the same number of stations"
    perm = np.concatenate(blocks)                     # rows in calendar order
    N = len(perm)
    bs = args.batch_days * per_day
    idx_buf = np.concatenate([perm, perm])            # wraps around at the end of the season
    n_per_pass = len(days)                            # days per full pass
    print(f"train rows={N}  days={len(days)} ({days[0]}..{days[-1]})  stations/day={per_day}  "
          f"rows/step={bs}  steps/pass={-(-len(days) // args.batch_days):.0f}", flush=True)

    config = ModelConfig(
        Ro=0.024, omega_0=30.0, use_scaler=True, scaler_mgr=sm,
        depth_scaler=sm.depth_scaler, velocity_scale=1.0, grad_clip=10.0,
        b0_mode="const", hidden_width=128, hidden_layers=5,
    )
    model = EnhancedPhysicsInformedThermocline(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    weights = {"data": 3.5, "dir": 4.5, "phys": 3.0, "cont": 1.0, "geo": 0.2, "act": 4.0}
    history, eval_hist, order_log = [], [], []
    best = {"train_data": float("inf"), "test_vec": float("inf")}
    t0 = time.time()

    for step in range(args.steps):
        s0 = (step * bs) % N
        d0 = (s0 // per_day) % len(days)
        first_day, last_day = int(days[d0]), int(days[(d0 + args.batch_days - 1) % len(days)])
        idx = torch.as_tensor(idx_buf[s0:s0 + bs], dtype=torch.long, device=device)
        xb, yb, zb, tb = x[idx], y[idx], z[idx], t[idx]
        ub, vb = u_true[idx], v_true[idx]
        if step < 5 or step % 1000 == 0:
            order_log.append({"step": step, "first_day": first_day, "last_day": last_day})

        optimizer.zero_grad()
        xb, yb, zb, tb = prepare_inputs(xb, yb, zb, tb)
        (u_pred, v_pred, u_bar, v_bar, theta, eta, Z0,
         P, g1, g2, h1, h2, c2, c3) = compute_velocity(model, xb, yb, zb, tb)
        data_loss = old_value_loss(u_pred, v_pred, ub, vb)
        dir_loss = old_direction_loss(u_pred, v_pred, ub, vb)
        res_u, res_v, res_cont = compute_residuals(model, xb, yb, zb, tb)
        phys_loss = torch.mean(res_u ** 2 + res_v ** 2)
        cont_loss = torch.mean(res_cont ** 2)
        geo_loss = geometric_constraint(g1, g2, Z0, xb, yb)
        act_loss = old_activation_loss(theta, eta)

        ro_reg = 0.5 * (F.softplus(10.0 * (0.02 - model.Ro)) + F.softplus(10.0 * (model.Ro - 0.1)))
        b0_reg = 2.0 * F.softplus(10.0 * (model.B0_scalar - 0.1))
        b1_reg = 2.0 * F.softplus(10.0 * (model.B1_scalar - 0.12))
        z0_center = torch.mean(Z0) ** 2
        z0_var = (torch.var(Z0) - 0.1) ** 2
        gzx = torch.autograd.grad(Z0, xb, grad_outputs=torch.ones_like(Z0), create_graph=True)[0]
        gzy = torch.autograd.grad(Z0, yb, grad_outputs=torch.ones_like(Z0), create_graph=True)[0]
        z0_reg = 0.5 * z0_center + 0.2 * z0_var + 0.1 * torch.mean(gzx ** 2 + gzy ** 2)

        total = (weights["data"] * data_loss + weights["dir"] * dir_loss + weights["phys"] * phys_loss
                 + weights["cont"] * cont_loss + weights["geo"] * geo_loss + weights["act"] * act_loss
                 + ro_reg + b0_reg + b1_reg + z0_reg)
        total.backward()
        if model.Ro.grad is not None:
            model.Ro.grad.data.clamp_(-2.0, 2.0)
        optimizer.step()
        with torch.no_grad():
            model.Ro.clamp_(min=1e-2, max=0.5)
        if torch.isnan(total):
            print("[NaN] stopping at step", step, flush=True)
            break

        history.append({"step": step, "pass": (step + 1) * bs / N, "first_day": first_day,
                        "last_day": last_day,
                        "total": float(total.detach().cpu()), "data": float(data_loss.detach().cpu()),
                        "dir": float(dir_loss.detach().cpu()), "phys": float(phys_loss.detach().cpu()),
                        "cont": float(cont_loss.detach().cpu()), "geo": float(geo_loss.detach().cpu()),
                        "act": float(act_loss.detach().cpu()), "ro_reg": float(ro_reg.detach().cpu()),
                        "b0_reg": float(b0_reg.detach().cpu()), "b1_reg": float(b1_reg.detach().cpu()),
                        "z0_reg": float(z0_reg.detach().cpu()), "Ro": model.Ro.item(),
                        "B0": model.B0_scalar.item(), "B1": model.B1_scalar.item()})

        if step % args.eval_every == 0 or step == args.steps - 1:
            upd, vpd = _predict(model, x, y, z, t)
            upt, vpt = _predict(model, x_t, y_t, z_t, t_t)
            tr = _report(u_true.cpu().numpy(), v_true.cpu().numpy(), upd, vpd, args.target_scale)
            te = _report(u_true_t.cpu().numpy(), v_true_t.cpu().numpy(), upt, vpt, args.target_scale)
            row = {"step": step, "pass": (step + 1) * bs / N, "Ro": model.Ro.item(),
                   "B0": model.B0_scalar.item(),
                   "train_data_loss": float(data_loss.detach().cpu()),
                   "train_u_rmse": tr["u"]["rmse"], "train_v_rmse": tr["v"]["rmse"],
                   "train_u_r": tr["u"]["r"], "train_v_r": tr["v"]["r"],
                   "test_u_rmse": te["u"]["rmse"], "test_v_rmse": te["v"]["rmse"],
                   "test_u_r": te["u"]["r"], "test_v_r": te["v"]["r"],
                   "test_vec_rmse": te["vector"]["vector_rmse"],
                   "test_cos": te["vector"]["mean_cosine"]}
            eval_hist.append(row)
            print(f"[step {step:6d} pass {(step + 1) * bs / N:6.1f}] total={float(total.detach()):.5f} "
                  f"data={float(data_loss.detach()):.5f} Ro={model.Ro.item():.4f} B0={model.B0_scalar.item():+.3f} | "
                  f"train u={tr['u']['rmse']:.4f} v={tr['v']['rmse']:.4f} | "
                  f"test u={te['u']['rmse']:.4f} v={te['v']['rmse']:.4f} cos={te['vector']['mean_cosine']:.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)

            if row["train_data_loss"] < best["train_data"]:
                best["train_data"] = row["train_data_loss"]
                torch.save(model.state_dict(), os.path.join(args.output, "model_best_train.pt"))
                best["train_step"] = step
            if row["test_vec_rmse"] < best["test_vec"]:
                best["test_vec"] = row["test_vec_rmse"]
                torch.save(model.state_dict(), os.path.join(args.output, "model_best_test.pt"))
                best["test_step"] = step

    torch.save(model.state_dict(), os.path.join(args.output, "model_final.pt"))
    pd.DataFrame(history).to_csv(os.path.join(args.output, "loss_history.csv"), index=False)
    pd.DataFrame(eval_hist).to_csv(os.path.join(args.output, "eval_history.csv"), index=False)
    pd.DataFrame(order_log).to_csv(os.path.join(args.output, "batch_order.csv"), index=False)

    # ---- per-day diagnostics for both checkpoints ----------------------------------
    def evaluate(state_path, tag):
        m = EnhancedPhysicsInformedThermocline(config).to(device)
        m.load_state_dict(torch.load(state_path, map_location=device), strict=True)
        m.eval()
        res = {}
        for name, (xx, yy, zz, tt, uu, vv, oo) in {
            "train": (x, y, z, t, u_true, v_true, orig),
            "test": (x_t, y_t, z_t, t_t, u_true_t, v_true_t, orig_t),
        }.items():
            upd, vpd = _predict(m, xx, yy, zz, tt)
            res[name] = _report(uu.cpu().numpy(), vv.cpu().numpy(), upd, vpd, args.target_scale)
            rows = []
            dk = oo["t_numeric"].to_numpy().astype(int)
            for d in np.unique(dk):
                k = np.where(dk == d)[0]
                ut, vt = uu.cpu().numpy().ravel()[k] / args.target_scale, vv.cpu().numpy().ravel()[k] / args.target_scale
                up, vp = upd[k] / args.target_scale, vpd[k] / args.target_scale
                md, mv, mvv = _m(ut, up), _m(vt, vp), _vm(ut, vt, up, vp)
                rows.append({"split": name, "day": int(d), "date": str(oo["date"].values[k][0]),
                             "u_rmse": md["rmse"], "v_rmse": mv["rmse"], "u_r": md["r"], "v_r": mv["r"],
                             "u_slope": md["slope"], "v_slope": mv["slope"],
                             "vector_rmse": mvv["vector_rmse"], "cos": mvv["mean_cosine"]})
            res[name]["daily"] = pd.DataFrame(rows)
        return res, m

    variants = {"final": os.path.join(args.output, "model_final.pt")}
    if os.path.exists(os.path.join(args.output, "model_best_train.pt")):
        variants["best_train"] = os.path.join(args.output, "model_best_train.pt")
    if os.path.exists(os.path.join(args.output, "model_best_test.pt")):
        variants["best_test"] = os.path.join(args.output, "model_best_test.pt")

    all_daily, summary = [], {}
    for tag, path in variants.items():
        r, m = evaluate(path, tag)
        summary[tag] = {s: {k: v for k, v in r[s].items() if k != "daily"} for s in ("train", "test")}
        for s in ("train", "test"):
            df = r[s]["daily"]
            summary[tag][s]["daily_mean"] = {
                "u_rmse": float(df.u_rmse.mean()), "v_rmse": float(df.v_rmse.mean()),
                "u_r": float(df.u_r.mean()), "v_r": float(df.v_r.mean()),
            }
            # recency bias: does the per-day error depend on where the day sits in the stream?
            summary[tag][s]["recency_corr_u"] = float(np.corrcoef(df.day.values, df.u_rmse.values)[0, 1]) \
                if df.day.nunique() > 2 else float("nan")
            df = df.assign(variant=tag)
            all_daily.append(df)
        summary[tag]["Ro"] = m.Ro.item()
        summary[tag]["B0"] = m.B0_scalar.item()
        summary[tag]["B1"] = m.B1_scalar.item()

    pd.concat(all_daily, ignore_index=True).to_csv(os.path.join(args.output, "daily_metrics.csv"), index=False)

    # ---- standard artifacts (test predictions) for the final checkpoint ------------
    model.load_state_dict(torch.load(variants["final"], map_location=device), strict=True)
    model.eval()
    xt, yt2, zt2, tt2 = prepare_inputs(x_t, y_t, z_t, t_t)
    (u_pred_t, v_pred_t, u_bar, v_bar, theta, eta, Z0,
     P, g1, g2, h1, h2, c2, c3) = compute_velocity(model, xt, yt2, zt2, tt2)
    final_losses = {"data": old_value_loss(u_pred_t, v_pred_t, u_true_t, v_true_t),
                    "dir": old_direction_loss(u_pred_t, v_pred_t, u_true_t, v_true_t),
                    "act": old_activation_loss(theta, eta)}
    saver = PredictionSaver(model, sm, args.output)
    saver.save_all(original_df=orig_t, u_pred=u_pred_t, v_pred=v_pred_t,
                   u_true=u_true_t, v_true=v_true_t, Z0=Z0,
                   x=xt, y=yt2, z=zt2, t=tt2, g1=g1, g2=g2,
                   final_losses=final_losses, extra_metrics={"Ro": model.Ro.item()})

    def _strip(d):
        return json.loads(json.dumps(d, default=float))

    out = {
        "protocol": ("chronological streaming: consecutive calendar-day blocks, never shuffled; "
                     "stream wraps 09-10 -> 03-01"),
        "train_csv": _os.path.abspath(args.train), "test_csv": _os.path.abspath(args.test),
        "steps": args.steps, "batch_days": args.batch_days, "rows_per_step": bs,
        "passes": (args.steps) * bs / N, "lr": args.lr, "seed": args.seed,
        "time_mode": args.time_mode, "target_scale": args.target_scale,
        "train_days": [int(days[0]), int(days[-1])], "n_train_days": int(len(days)),
        "weights": weights, "omega0": 30.0, "width": 128, "layers": 5, "b0_mode": "const",
        "best": best, "wall_seconds": time.time() - t0,
        "variants": _strip(summary),
        "batch_order_head": order_log[:8],
    }
    with open(os.path.join(args.output, "chrono_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print(json.dumps({k: out[k] for k in ("steps", "batch_days", "passes", "time_mode", "best")},
                     ensure_ascii=False, indent=2), flush=True)
    print("variants:", json.dumps(_strip(summary), ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
