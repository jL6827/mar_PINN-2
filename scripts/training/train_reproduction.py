#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reproduce the training strategy from MathSim/PINN-2_副本 on a time-split CSV."""
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import argparse
import json
import os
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


def old_direction_loss(u_pred, v_pred, u_true, v_true):
    pv = torch.cat([u_pred, v_pred], dim=1)
    tv = torch.cat([u_true, v_true], dim=1)
    pn = torch.norm(pv, dim=1, keepdim=True) + 1e-8
    tn = torch.norm(tv, dim=1, keepdim=True) + 1e-8
    return 1.0 - torch.sum((pv / pn) * (tv / tn), dim=1).mean()


def old_value_loss(u_pred, v_pred, u_true, v_true):
    return torch.mean((u_pred - u_true) ** 2 + (v_pred - v_true) ** 2)


def old_activation_loss(theta, eta):
    ta = torch.mean(torch.abs(theta))
    ea = torch.mean(torch.abs(eta))
    lt = torch.relu(0.02 - ta) ** 2
    le = torch.relu(0.01 - ea) ** 2
    lr = torch.relu(3.0 * ea - ta) ** 2
    return lt + le + lr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', required=True)
    ap.add_argument('--test', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--epochs', type=int, default=6000)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device if (args.device != 'cuda:0' or torch.cuda.is_available()) else 'cpu')

    train_df = pd.read_csv(args.train)
    test_df = pd.read_csv(args.test)
    t, x, y, z, u_true, v_true, scaler_mgr, original_df = load_csv_data_from_df(
        train_df, device=device, fit_scaler=True
    )
    t_test, x_test, y_test, z_test, u_true_test, v_true_test, _, original_test = load_csv_data_from_df(
        test_df, device=device, scaler_mgr=scaler_mgr, fit_scaler=False
    )

    config = ModelConfig(
        Ro=0.024, omega_0=30.0, use_scaler=True, scaler_mgr=scaler_mgr,
        depth_scaler=scaler_mgr.depth_scaler, velocity_scale=1.0, grad_clip=10.0,
        b0_mode='const', hidden_width=128, hidden_layers=5,
    )
    model = EnhancedPhysicsInformedThermocline(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    weights = {'data': 3.5, 'dir': 4.5, 'phys': 3.0, 'cont': 1.0, 'geo': 0.2, 'act': 4.0}
    history = []
    ro_history = []
    param_history = []
    for epoch in range(args.epochs):
        optimizer.zero_grad()
        x, y, z, t = prepare_inputs(x, y, z, t)
        (u_pred, v_pred, u_bar, v_bar, theta, eta, Z0,
         P, g1, g2, h1, h2, c2, c3) = compute_velocity(model, x, y, z, t)
        data_loss = old_value_loss(u_pred, v_pred, u_true, v_true)
        dir_loss = old_direction_loss(u_pred, v_pred, u_true, v_true)
        res_u, res_v, res_cont = compute_residuals(model, x, y, z, t)
        phys_loss = torch.mean(res_u ** 2 + res_v ** 2)
        cont_loss = torch.mean(res_cont ** 2)
        geo_loss = geometric_constraint(g1, g2, Z0, x, y)
        act_loss = old_activation_loss(theta, eta)

        ro_reg = 0.5 * (F.softplus(10.0 * (0.02 - model.Ro)) + F.softplus(10.0 * (model.Ro - 0.1)))
        b0_reg = 2.0 * F.softplus(10.0 * (model.B0_scalar - 0.1))
        b1_reg = 2.0 * F.softplus(10.0 * (model.B1_scalar - 0.12))
        z0_center = torch.mean(Z0) ** 2
        z0_var = (torch.var(Z0) - 0.1) ** 2
        gzx = torch.autograd.grad(Z0, x, grad_outputs=torch.ones_like(Z0), create_graph=True)[0]
        gzy = torch.autograd.grad(Z0, y, grad_outputs=torch.ones_like(Z0), create_graph=True)[0]
        z0_reg = 0.5 * z0_center + 0.2 * z0_var + 0.1 * torch.mean(gzx ** 2 + gzy ** 2)

        total = weights['data'] * data_loss + weights['dir'] * dir_loss + weights['phys'] * phys_loss + weights['cont'] * cont_loss + weights['geo'] * geo_loss + weights['act'] * act_loss + ro_reg + b0_reg + b1_reg + z0_reg
        total.backward()
        if model.Ro.grad is not None:
            model.Ro.grad.data.clamp_(-2.0, 2.0)
        optimizer.step()
        with torch.no_grad():
            model.Ro.clamp_(min=1e-2, max=0.5)
        if torch.isnan(total):
            print('[NaN] stopping at epoch', epoch, flush=True)
            break
        ro_history.append(model.Ro.item())
        param_history.append({'epoch': epoch, 'Ro': model.Ro.item(), 'B0_scalar': model.B0_scalar.item(), 'B1_scalar': model.B1_scalar.item()})
        history.append({'epoch': epoch, 'total': float(total.detach().cpu()), 'data': float(data_loss.detach().cpu()), 'dir': float(dir_loss.detach().cpu()), 'phys': float(phys_loss.detach().cpu()), 'cont': float(cont_loss.detach().cpu()), 'geo': float(geo_loss.detach().cpu()), 'act': float(act_loss.detach().cpu()), 'ro_reg': float(ro_reg.detach().cpu()), 'b0_reg': float(b0_reg.detach().cpu()), 'b1_reg': float(b1_reg.detach().cpu()), 'z0_reg': float(z0_reg.detach().cpu())})
        if epoch % 1000 == 0:
            print(f'[Epoch {epoch}] total={total.item():.6f} data={data_loss.item():.6f} dir={dir_loss.item():.6f} phys={phys_loss.item():.6f} Ro={model.Ro.item():.6f}', flush=True)

    torch.save(model.state_dict(), os.path.join(args.output, 'model_final.pt'))
    pd.DataFrame(history).to_csv(os.path.join(args.output, 'loss_history.csv'), index=False)
    pd.DataFrame(param_history).to_csv(os.path.join(args.output, 'parameter_history.csv'), index=False)
    pd.DataFrame({'Ro': ro_history}).to_csv(os.path.join(args.output, 'ro_history.csv'), index=False)

    # Test prediction and standard artifacts.
    x_test, y_test, z_test, t_test = prepare_inputs(x_test, y_test, z_test, t_test)
    (u_pred_test, v_pred_test, u_bar, v_bar, theta, eta, Z0,
     P, g1, g2, h1, h2, c2, c3) = compute_velocity(model, x_test, y_test, z_test, t_test)
    final_losses = {
        'data': old_value_loss(u_pred_test, v_pred_test, u_true_test, v_true_test),
        'dir': old_direction_loss(u_pred_test, v_pred_test, u_true_test, v_true_test),
        'act': old_activation_loss(theta, eta),
    }
    saver = PredictionSaver(model, scaler_mgr, args.output)
    saver.save_all(
        original_df=original_test, u_pred=u_pred_test, v_pred=v_pred_test,
        u_true=u_true_test, v_true=v_true_test, Z0=Z0,
        x=x_test, y=y_test, z=z_test, t=t_test, g1=g1, g2=g2,
        final_losses=final_losses, extra_metrics={'Ro': model.Ro.item()},
    )
    summary = {
        'source_strategy': 'MathSim/PINN-2_副本/train.py',
        'epochs': args.epochs, 'seed': args.seed, 'optimizer': 'Adam', 'lr': 1e-4,
        'omega0': 30.0, 'width': 128, 'layers': 5, 'b0_mode': 'const',
        'weights': weights, 'activation_loss': 'legacy', 'value_loss': 'uniform MSE',
        'train_rows': len(train_df), 'test_rows': len(test_df),
        'ro_final': model.Ro.item(), 'b0_scalar': model.B0_scalar.item(), 'b1_scalar': model.B1_scalar.item(),
    }
    with open(os.path.join(args.output, 'reproduction_summary.json'), 'w', encoding='utf-8') as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
