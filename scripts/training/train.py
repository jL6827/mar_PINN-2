

# --- 把项目根目录加入模块搜索路径（脚本/模块已按功能分类）---
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
"usage: python train.py --train data\processed_data_mean_train.csv --test data\processed_data_mean_test.csv --output outputs\exp_8 --log-loss --device cuda:0"

import argparse
import json
import math
import os
import platform
import torch
import pandas as pd
import torch.nn.functional as F
from tqdm.auto import tqdm

from core.losses import direction_loss, value_loss, activation_loss, slope_loss
from core.config import ModelConfig
from core.data_loader import split_dataset_random, load_csv_data_from_df
from core.physics_model import EnhancedPhysicsInformedThermocline
from core.compute_approximate_velocity import compute_velocity
from core.compute_physics_residual import compute_residuals
from core.physics_residual import geometric_constraint
from core.utils import get_device, prepare_inputs, LossManager
from core.save_utils import PredictionSaver


def parse_args_for_train():
    p = argparse.ArgumentParser()
    # 支持显式传入训练/测试文件；为兼容之前的单 file 参数，也保留 --input（如只传 input 则仍会做随机划分）
    p.add_argument("--input", "-i", default=None,
                   help="若只传入一个文件，将对其随机划分为训练/测试（向后兼容）。")
    p.add_argument("--train", default=None, help="训练集 CSV 文件（优先于 --input）")
    p.add_argument("--test", default=None, help="测试集 CSV 文件（与 --train 一起使用）")
    p.add_argument("--output", "-o", default="outputs/run1",
                   help="训练输出目录（默认: outputs/run1）")
    p.add_argument("--device", default=None, help="可选：cuda:0 或 cpu")

    # 新增：loss 曲线记录
    p.add_argument("--log-loss", action="store_true",
                   help="记录训练过程各分量损失到 CSV（用于画收敛曲线）。")
    p.add_argument("--log-loss-every", type=int, default=1,
                   help="每隔多少个 epoch 记录一次损失（默认: 1，每轮都记；设大一点可减小文件大小）。")

    # 训练策略可配置项（用于抑制预测幅度收缩/散点拖尾，默认值与历史行为一致）
    p.add_argument("--epochs", type=int, default=6000, help="训练轮数（默认: 6000）")
    p.add_argument("--seed", type=int, default=None, help="随机种子（默认: None，不固定）")
    p.add_argument("--loss-mode", choices=["baseline", "uniform", "tail"], default="baseline",
                   help="数值损失加权策略：baseline=原策略、uniform=等权、tail=按速度幅度加权")
    p.add_argument("--b0-mode", choices=["field", "affine", "const"], default="field",
                   help="B0/B1 参数化：field=SIREN 空间场、affine=a0+a1*x+a2*y、const=常数")
    p.add_argument("--data-weight", type=float, default=5.0, help="数据损失权重（默认: 5.0）")
    p.add_argument("--dir-weight", type=float, default=5.0, help="方向损失权重（默认: 5.0）")
    p.add_argument("--phys-weight", type=float, default=3.0, help="PDE 残差权重（默认: 3.0）")
    p.add_argument("--cont-weight", type=float, default=1.0, help="连续性残差权重（默认: 1.0）")
    p.add_argument("--geo-weight", type=float, default=0.2, help="几何约束权重（默认: 0.2）")
    p.add_argument("--act-weight", type=float, default=5.0, help="theta/eta 激活项权重（默认: 5.0）")
    p.add_argument("--slope-weight", type=float, default=0.0,
                   help="回归斜率损失权重（抑制幅度收缩；默认: 0.0）")
    p.add_argument("--accum-steps", type=int, default=1,
                   help="梯度累积步数（显存不足时用 2–4；每个 epoch 仍只更新一次参数）")
    p.add_argument("--lr", type=float, default=1e-4, help="主网络学习率（默认: 1e-4）")
    p.add_argument("--ro-lr", type=float, default=5e-4, help="Ro 学习率（默认: 5e-4）")
    p.add_argument("--static-weights", action="store_true",
                   help="关闭 epoch>=3000 后 phys/dir/geo 权重逐步升高的动态调度")
    p.add_argument("--omega0", type=float, default=30.0, help="SIREN 激活频率 omega_0（默认: 30.0）")
    p.add_argument("--width", type=int, default=128, help="主干网络隐藏层宽度（默认: 128）")
    p.add_argument("--layers", type=int, default=3, help="主干网络隐藏层数量（默认: 3）")
    p.add_argument("--tail-alpha", type=float, default=1.0,
                   help="tail 加权强度（仅 --loss-mode tail 生效；0 等价等权，默认: 1.0）")
    p.add_argument("--lr-decay", choices=["none", "cosine"], default="none",
                   help="学习率调度：none=常数、cosine=余弦退火到 10%%（默认: none）")
    p.add_argument("--log-every", type=int, default=1000, help="监控打印间隔 epoch（默认: 1000）")
    p.add_argument("--seasonal-time", action="store_true",
                   help="使用年内相位 t/365 并加入 sin(2πt)、cos(2πt) 网络输入特征")
    p.add_argument("--seasonal-no-raw-time", action="store_true",
                   help="季节模式下不再把原始相位 t 送入网络，只用 sin/cos（改善时间外推）")
    p.add_argument("--init-model", default=None,
                   help="可选：从已有 checkpoint 初始化后再训练，用于保持结构不变的迁移/微调")
    p.add_argument("--z0-supervision-weight", type=float, default=0.0,
                   help="可选：Z0 对样本深度（归一化）的 SmoothL1 监督权重；0=关闭（默认）。"
                        "深度为逐段逐日温跃层深度，保留季节变化，不做跨天平均。")

    return p.parse_args()


def train_prediction_model(train_path=None, test_path=None, input_path=None, output_dir="outputs/run1", device=None,
                           log_loss: bool = False, log_loss_every: int = 1,
                           epochs: int = 6000, seed=None, loss_mode: str = "baseline", b0_mode: str = "field",
                           data_weight: float = 5.0, dir_weight: float = 5.0, phys_weight: float = 3.0,
                           cont_weight: float = 1.0, geo_weight: float = 0.2, act_weight: float = 5.0,
                           slope_weight: float = 0.0, accum_steps: int = 1,
                           base_lr: float = 1e-4, ro_base_lr: float = 5e-4, static_weights: bool = False,
                           omega_0: float = 30.0, width: int = 128, layers: int = 3,
                           tail_alpha: float = 1.0, lr_decay: str = "none", log_every: int = 1000,
                           seasonal_time: bool = False, init_model: str = None,
                           seasonal_raw_time: bool = True,
                           z0_supervision_weight: float = 0.0):
    os.makedirs(output_dir, exist_ok=True)

    if seed is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if device is not None:
        device = torch.device(device)
    else:
        device = get_device()

    # 完整训练配置（便于最终实验复现；中间试跑不会写这个文件）
    run_config = {
        "train_path": os.path.abspath(train_path) if train_path else None,
        "test_path": os.path.abspath(test_path) if test_path else None,
        "input_path": os.path.abspath(input_path) if input_path else None,
        "output_dir": os.path.abspath(output_dir),
        "epochs": int(epochs),
        "seed": seed,
        "device": str(device),
        "loss_mode": loss_mode,
        "tail_alpha": float(tail_alpha),
        "b0_mode": b0_mode,
        "log_loss": bool(log_loss),
        "log_loss_every": int(log_loss_every),
        "data_weight": float(data_weight),
        "dir_weight": float(dir_weight),
        "phys_weight": float(phys_weight),
        "cont_weight": float(cont_weight),
        "geo_weight": float(geo_weight),
        "act_weight": float(act_weight),
        "slope_weight": float(slope_weight),
        "accum_steps": int(accum_steps),
        "base_lr": float(base_lr),
        "ro_base_lr": float(ro_base_lr),
        "static_weights": bool(static_weights),
        "omega0": float(omega_0),
        "width": int(width),
        "layers": int(layers),
        "lr_decay": lr_decay,
        "seasonal_time": bool(seasonal_time),
        "seasonal_raw_time": bool(seasonal_raw_time),
        "z0_supervision_weight": float(z0_supervision_weight),
        "init_model": os.path.abspath(init_model) if init_model else None,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "platform": platform.platform(),
    }

    def _dump_run_config(extra: dict | None = None) -> None:
        cfg = dict(run_config)
        if extra:
            cfg.update(extra)
        with open(os.path.join(output_dir, "run_config.json"), "w", encoding="utf-8") as fobj:
            json.dump(cfg, fobj, ensure_ascii=False, indent=2)

    _dump_run_config()

    # -------- 加载训练/测试数据的逻辑 --------
    if train_path is not None and test_path is not None:
        # 直接从文件读取（你现在的场景）
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)

        # 训练集：fit scaler 并返回 scaler_mgr
        t, x, y, z, u_true, v_true, scaler_mgr, original_df = load_csv_data_from_df(
            train_df, device=device, fit_scaler=True, seasonal_time=seasonal_time)

        # 测试集：复用训练时的 scaler_mgr（fit_scaler=False）
        t_test, x_test, y_test, z_test, u_true_test, v_true_test, _, original_test_df = load_csv_data_from_df(
            test_df, device=device, scaler_mgr=scaler_mgr, fit_scaler=False, seasonal_time=seasonal_time
        )

    elif input_path is not None:
        # 向后兼容：只传入单个文件，使用随机划分
        train_df, test_df = split_dataset_random(input_path)
        t, x, y, z, u_true, v_true, scaler_mgr, original_df = load_csv_data_from_df(
            train_df, device=device, fit_scaler=True, seasonal_time=seasonal_time)
        t_test, x_test, y_test, z_test, u_true_test, v_true_test, _, original_test_df = load_csv_data_from_df(
            test_df, device=device, scaler_mgr=scaler_mgr, fit_scaler=False, seasonal_time=seasonal_time
        )
    else:
        raise ValueError("请传入 --train 与 --test（首选），或传入单个 --input 以随机划分。")

    run_config["train_rows"] = int(len(train_df))
    run_config["test_rows"] = int(len(test_df))
    run_config["train_date_min"] = str(pd.to_datetime(train_df["date"]).min().date()) if "date" in train_df else None
    run_config["train_date_max"] = str(pd.to_datetime(train_df["date"]).max().date()) if "date" in train_df else None
    _dump_run_config()

    # ============ 以下为原训练逻辑（保持不变，仅使用上面准备好的 t,x,y,z,u_true,v_true 变量） ============
    config = ModelConfig(
        Ro=0.024,
        omega_0=omega_0,
        use_scaler=True,
        scaler_mgr=scaler_mgr,
        depth_scaler=scaler_mgr.depth_scaler,
        velocity_scale=1.0,
        grad_clip=10.0,
        b0_mode=b0_mode,
        hidden_width=width,
        hidden_layers=layers,
        seasonal_time=seasonal_time,
        seasonal_raw_time=seasonal_raw_time
    )
    model = EnhancedPhysicsInformedThermocline(config).to(device)
    if init_model:
        state = torch.load(init_model, map_location=device, weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if isinstance(state, dict) and any(str(k).startswith("module.") for k in state):
            state = {str(k).replace("module.", ""): v for k, v in state.items()}
        model.load_state_dict(state)

    # 学习率（由 CLI 传入）

    ro_params = [p for n, p in model.named_parameters() if n == 'Ro']
    other_params = [p for n, p in model.named_parameters() if n != 'Ro']

    optimizer = torch.optim.Adam([
        {'params': other_params, 'lr': base_lr},
        {'params': ro_params, 'lr': ro_base_lr}
    ])

    loss_manager = LossManager({
        'data': data_weight, 'dir': dir_weight, 'phys': phys_weight,
        'cont': cont_weight, 'geo': geo_weight, 'act': act_weight,
        'slope': slope_weight,
    })

    def get_dynamic_weights(epoch):
        if epoch < 3000:
            ro_w = 0.5 * (1 - 0.5 * epoch / 3000)
        elif epoch < 6000:
            ro_w = 0.25 * (1 - 0.6 * (epoch - 3000) / 3000)
        else:
            ro_w = 0.1
        return ro_w, 0.02

    def update_ro_lr(epoch):
        initial_ro_weight = 0.5
        ro_weight, _ = get_dynamic_weights(epoch)
        lr_scale = max(0.1, ro_weight / initial_ro_weight)
        for pg in optimizer.param_groups:
            if len(pg['params']) == 1 and pg['params'][0] is getattr(model, 'Ro', None):
                pg['lr'] = ro_base_lr * lr_scale
                break
        return lr_scale

    def compute_ro_regularization(model, ro_weight, b_weight, x, y):
        ro_min, ro_max = 0.02, 0.1
        ro_reg = ro_weight * (
            F.softplus(50 * (ro_min - model.Ro)) +
            F.softplus(50 * (model.Ro - ro_max))
        )
        # B0/B1 现为空间场：用逐点均值 |B0|、|B1| 代替原标量值，惩罚形式沿用 softplus(20*(x-0.05))
        B0, B1 = model.compute_B0_B1(x, y)
        b0_reg = b_weight * F.softplus(20 * (torch.mean(torch.abs(B0)) - 0.05))
        b1_reg = b_weight * F.softplus(20 * (torch.mean(torch.abs(B1)) - 0.05))
        total_reg = ro_reg + b0_reg + b1_reg
        return total_reg, ro_reg, b0_reg, b1_reg

    # loss 日志：用 list 收集，训练结束统一写 CSV
    loss_rows = []
    loss_csv_path = os.path.join(output_dir, "loss_history.csv")

    ro_history = []
    num_epochs = int(epochs)
    final_train_loss = None

    pbar = tqdm(range(num_epochs), desc="Training", unit="epoch")

    for epoch in pbar:
        ro_lr_scale = update_ro_lr(epoch)
        if lr_decay == "cosine":
            _m = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * epoch / max(1, num_epochs - 1)))
            for _pg in optimizer.param_groups:
                if len(_pg['params']) == 1 and _pg['params'][0] is getattr(model, 'Ro', None):
                    _pg['lr'] = ro_base_lr * _m * ro_lr_scale
                else:
                    _pg['lr'] = base_lr * _m
        ro_weight, b_weight = get_dynamic_weights(epoch)

        if (not static_weights) and epoch >= 3000 and epoch % 500 == 0:
            step = (epoch - 3000) // 500
            loss_manager.set_weights({
                'phys': min(5.0, 3.0 + 0.2 * step),
                'cont': min(2.0, 1.0 + 0.1 * step),
                'geo': min(0.5, 0.2 + 0.05 * step),
                'dir': min(8.0, 5.0 + 0.2 * step)
            })

        optimizer.zero_grad()
        accum = max(1, int(accum_steps))
        batch_n = int(t.shape[0])
        chunk_n = (batch_n + accum - 1) // accum
        agg = {k: 0.0 for k in loss_manager.weights}
        total_loss_value = 0.0
        z0_reg = torch.tensor(0.0, device=device)
        z0_sup_agg = 0.0
        ro_reg = torch.tensor(0.0, device=device)
        b0_reg = torch.tensor(0.0, device=device)
        b1_reg = torch.tensor(0.0, device=device)
        ro_change_penalty = torch.tensor(0.0, device=device)

        for _start in range(0, batch_n, chunk_n):
            _end = min(_start + chunk_n, batch_n)
            xb, yb, zb, tb = prepare_inputs(
                x[_start:_end], y[_start:_end], z[_start:_end], t[_start:_end]
            )
            ub = u_true[_start:_end]
            vb = v_true[_start:_end]

            (u_pred, v_pred, u_bar, v_bar, theta, eta, Z0,
             P, g1, g2, h1, h2, time_phase_C2, time_phase_C3) = compute_velocity(model, xb, yb, zb, tb)

            losses = {
                'data': value_loss(u_pred, v_pred, ub, vb, weight_mode=loss_mode, tail_alpha=tail_alpha),
                'dir': direction_loss(u_pred, v_pred, ub, vb),
                'act': activation_loss(theta, eta),
                'geo': geometric_constraint(g1, g2, Z0, xb, yb),
                'slope': slope_loss(u_pred, v_pred, ub, vb),
            }

            res_u, res_v, res_cont = compute_residuals(model, xb, yb, zb, tb)
            losses['phys'] = torch.mean(res_u ** 2 + res_v ** 2)
            losses['cont'] = torch.mean(res_cont ** 2)

            grad_z0 = [torch.autograd.grad(Z0, v, grad_outputs=torch.ones_like(Z0),
                                           create_graph=True)[0] for v in [xb, yb]]
            z0_reg = (0.5 * torch.mean(Z0) ** 2 +
                      0.2 * (torch.var(Z0) - 0.1) ** 2 +
                      0.1 * torch.mean(sum(g ** 2 for g in grad_z0)))

            reg_total, ro_reg, b0_reg, b1_reg = compute_ro_regularization(model, ro_weight, b_weight, xb, yb)

            chunk_loss = sum(loss_manager.weights[k] * losses[k] for k in loss_manager.weights)
            chunk_loss = chunk_loss + reg_total + z0_reg
            if z0_supervision_weight > 0:
                # 逐段逐日温跃层深度监督（归一化深度空间），保留季节变化
                z0_sup = F.smooth_l1_loss(Z0, zb, beta=1.0)
                chunk_loss = chunk_loss + z0_supervision_weight * z0_sup
                z0_sup_agg += float(z0_sup.detach().cpu().item()) / accum
            if _start == 0 and epoch > 7000 and ro_history:
                ro_change_penalty = 0.1 * (model.Ro - ro_history[-1]) ** 2
                chunk_loss = chunk_loss + ro_change_penalty

            (chunk_loss / accum).backward()
            total_loss_value += float(chunk_loss.detach().cpu().item()) / accum
            for k in agg:
                agg[k] += float(losses[k].detach().cpu().item()) / accum

        loss_manager.history.append({
            'epoch': epoch,
            'total_loss': total_loss_value,
            **{f"{k}_loss": v for k, v in agg.items()},
        })
        losses = agg

        if hasattr(model, 'Ro') and model.Ro.grad is not None and torch.abs(model.Ro.grad) > 1.0:
            model.Ro.grad.data.clamp_(-0.5, 0.5)

        optimizer.step()
        with torch.no_grad():
            if hasattr(model, 'Ro'):
                model.Ro.clamp_(1e-2, 0.5)

        if math.isnan(total_loss_value):
            pbar.write(f"[Epoch {epoch}] NaN detected, stopping.")
            final_train_loss = float('nan')
            break

        ro_history.append(model.Ro.item() if hasattr(model, 'Ro') else float('nan'))
        final_train_loss = total_loss_value

        # 记录损失（用于画收敛曲线）
        if log_loss and (epoch % max(1, log_loss_every) == 0):
            row = {
                'epoch': int(epoch),
                'total': float(total_loss_value),
                'data': float(losses['data']),
                'dir': float(losses['dir']),
                'phys': float(losses['phys']),
                'cont': float(losses['cont']),
                'geo': float(losses['geo']),
                'act': float(losses['act']),
                'slope': float(losses.get('slope', 0.0)),
                'z0_reg': float(z0_reg.detach().cpu().item()),
                'z0_sup': float(z0_sup_agg),
                'ro_reg': float(ro_reg.detach().cpu().item()),
                'b0_reg': float(b0_reg.detach().cpu().item()),
                'b1_reg': float(b1_reg.detach().cpu().item()),
                'ro_change_penalty': float(ro_change_penalty.detach().cpu().item()),
                'Ro': float(model.Ro.detach().cpu().item()) if hasattr(model, 'Ro') else float('nan'),
                'lr_other': float(next(
                    (pg['lr'] for pg in optimizer.param_groups
                     if not (len(pg['params']) == 1 and pg['params'][0] is getattr(model, 'Ro', None))),
                    base_lr
                )),
                'lr_Ro': float(next(
                    (pg['lr'] for pg in optimizer.param_groups
                     if len(pg['params']) == 1 and pg['params'][0] is getattr(model, 'Ro', None)),
                    ro_base_lr
                )),
            }
            loss_rows.append(row)

        try:
            current_lr_other = next(
                (pg['lr'] for pg in optimizer.param_groups
                 if not (len(pg['params']) == 1 and pg['params'][0] is getattr(model, 'Ro', None))),
                base_lr
            )
            current_lr_ro = next(
                (pg['lr'] for pg in optimizer.param_groups
                 if len(pg['params']) == 1 and pg['params'][0] is getattr(model, 'Ro', None)),
                ro_base_lr
            )
        except Exception:
            current_lr_other, current_lr_ro = base_lr, ro_base_lr

        # 辅助函数：把秒数格式化为 H:MM:SS
        def _format_seconds(s):
            if s is None:
                return "N/A"
            s = int(s)
            m, sec = divmod(s, 60)
            h, m = divmod(m, 60)
            if h > 0:
                return f"{h:d}h{m:02d}m{sec:02d}s"
            if m > 0:
                return f"{m:d}m{sec:02d}s"
            return f"{sec:d}s"

        remaining = pbar.format_dict.get('remaining', None)
        eta_str = _format_seconds(remaining)

        pbar.set_postfix({
            'loss': f"{final_train_loss:.6f}",
            'Ro': f"{ro_history[-1]:.6f}",
            'lr_other': f"{current_lr_other:.2e}",
            'lr_Ro': f"{current_lr_ro:.2e}",
            'ETA': eta_str
        })
        pbar.refresh()

        if epoch % max(1, int(log_every)) == 0:
            pbar.write("=" * 70)
            pbar.write(f"[Epoch {epoch}] 状态监控")
            pbar.write("=" * 70)
            pbar.write(f"  学习率: Ro: {current_lr_ro:.2e}, Other: {current_lr_other:.2e}")
            pbar.write(f"  Ro正则权重: {ro_weight:.4f}, Ro学习率缩放: {ro_lr_scale:.4f}")
            pbar.write(f"  θ mean: {theta.mean().item():.6f}, η mean: {eta.mean().item():.6f}")
            pbar.write(f"  u_pred mean: {u_pred.mean().item():.6f}, v_pred mean: {v_pred.mean().item():.6f}")
            pbar.write(f"  Z₀ mean: {Z0.mean().item():.6f}, Z₀ var: {Z0.var().item():.6f}")
            pbar.write(f"  Ro value: {model.Ro.item():.6f}")
            pbar.write(f"  Ro regularization: {ro_reg.item():.6f}")
            with torch.no_grad():
                B0_cur, B1_cur = model.compute_B0_B1(x, y)
            pbar.write(f"  B0 mean|·|: {B0_cur.abs().mean().item():.6f}, B0_reg: {b0_reg.item():.6f}")
            pbar.write(f"  B1 mean|·|: {B1_cur.abs().mean().item():.6f}, B1_reg: {b1_reg.item():.6f}")
            if epoch > 7000:
                pbar.write(f"  Ro change penalty: {ro_change_penalty.item():.6f}")
            pbar.write("损失分量:")
            pbar.write(f"    Data: {float(losses['data']):.6f}")
            pbar.write(f"    Dir:  {float(losses['dir']):.6f}")
            pbar.write(f"    Phys: {float(losses['phys']):.6f}")
            pbar.write(f"    Cont: {float(losses['cont']):.6f}")
            pbar.write(f"    Geo:  {float(losses['geo']):.6f}")
            pbar.write(f"    Act:  {float(losses['act']):.6f}")
            pbar.write(f"    Slope:{float(losses.get('slope', 0.0)):.6f}")
            pbar.write(f"    Z0_reg: {z0_reg.item():.6f}")
            if z0_supervision_weight > 0:
                pbar.write(f"    Z0_sup: {z0_sup_agg:.6f}")
            pbar.write(f"    Ro_reg: {ro_reg.item():.6f}")
            pbar.write(f"  Total Loss: {final_train_loss:.6f}")
            if hasattr(model, 'Ro') and model.Ro.grad is not None:
                pbar.write(f"  Ro grad: {model.Ro.grad.item():.6f}")
            pbar.write("=" * 70)

    # 保存训练结果
    pd.DataFrame({'Ro': ro_history}).to_csv(os.path.join(output_dir, 'ro_history.csv'), index=False)
    torch.save(model.state_dict(), os.path.join(output_dir, 'model_final.pt'))

    # 写 loss_history.csv（如果启用）
    if log_loss and loss_rows:
        pd.DataFrame(loss_rows).to_csv(loss_csv_path, index=False)
        print(f"✅ 已保存损失曲线数据到: {loss_csv_path}")

    print(f"✅ 模型训练完成，Ro 演化与参数已保存到: {output_dir}")

    summary = [
        "✅ 模型训练参数记录",
        f"Ro 初始值: {config.Ro}",
        f"Ro 最终值: {model.Ro.item():.6f}",
        f"omega_0: {config.omega_0}",
        f"velocity_scale: {config.velocity_scale}",
        f"grad_clip: {config.grad_clip}",
        f"训练轮数: {len(ro_history)}",
        f"基础学习率: {base_lr}",
        f"Ro基准学习率: {ro_base_lr}",
        "损失权重:"
    ] + [f"  {k}: {v}" for k, v in loss_manager.weights.items()] + [
        "学习率策略: Ro学习率随正则权重同步衰减",
        f"物理权重上限: {phys_weight if static_weights else 5.0}",
        "Ro正则约束系数: 50",
        f"训练轮数(epochs): {num_epochs}",
        f"随机种子(seed): {seed}",
        f"数值损失加权策略(loss_mode): {loss_mode}",
        f"B0/B1 参数化(b0_mode): {b0_mode}",
        f"动态权重调度: {'off (static)' if static_weights else 'on'}",
        f"slope_weight: {slope_weight}",
        f"accum_steps: {accum_steps}",
        f"学习率(lr/Ro): {base_lr} / {ro_base_lr}",
        f"网络结构(main_net): {6 if seasonal_time else 4} -> [{'x'.join([str(width)] * max(1, layers))}] -> 12",
        f"SIREN omega_0: {omega_0}",
        f"tail_alpha: {tail_alpha}",
        f"学习率调度: {lr_decay}",
        f"季节时间特征(seasonal_time): {seasonal_time}",
        f"季节模式原始相位(seasonal_raw_time): {seasonal_raw_time}",
        f"Z0 监督权重(z0_supervision_weight): {z0_supervision_weight}"
    ]
    theta_abs = torch.mean(torch.abs(theta)).item()
    eta_abs = torch.mean(torch.abs(eta)).item()
    summary += [f"theta_abs: {theta_abs:.6f}", f"eta_abs: {eta_abs:.6f}"]

    with open(os.path.join(output_dir, "training_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(summary))

    # 预测阶段（使用训练开始时已加载的 t_test/x_test/...）
    print("✅ 开始使用测试集进行预测...")

    (u_pred_test, v_pred_test, u_bar, v_bar, theta, eta, Z0,
     P, g1, g2, h1, h2, time_phase_C2, time_phase_C3) = compute_velocity(model, x_test, y_test, z_test, t_test)

    # 注意：测试阶段默认只做前向预测与误差评估，不强制计算需要 x/y 梯度连接的约束项（例如 geo）。
    # 这样可以避免在 requires_grad=False 或 no_grad 场景下出现 “未建立梯度连接” 报错。
    final_losses = {
        'data': value_loss(u_pred_test, v_pred_test, u_true_test, v_true_test, weight_mode=loss_mode, tail_alpha=tail_alpha),
        'dir': direction_loss(u_pred_test, v_pred_test, u_true_test, v_true_test),
        'act': activation_loss(theta, eta),
        'slope': slope_loss(u_pred_test, v_pred_test, u_true_test, v_true_test),
    }

    # 这些 residual 也可能依赖 autograd；若 compute_residuals 内部要求梯度连接，这里也做 try/except
    try:
        res_u_t, res_v_t, res_cont_t = compute_residuals(model, x_test, y_test, z_test, t_test)
        final_losses['phys'] = torch.mean(res_u_t ** 2 + res_v_t ** 2)
        final_losses['cont'] = torch.mean(res_cont_t ** 2)
    except Exception as e:
        print(f"⚠️  测试阶段跳过 phys/cont residual 计算（原因: {e}）")

    # geo 需要 Z0 对 x/y 的梯度连接；这里默认跳过
    # 如需启用，请确保 x_test/y_test.requires_grad_(True) 且不在 no_grad 作用域内计算 Z0

    true_mag = torch.sqrt(u_true_test ** 2 + v_true_test ** 2)
    mask = (true_mag > 0.005)
    pred_angle = torch.atan2(v_pred_test, u_pred_test)
    true_angle = torch.atan2(v_true_test, u_true_test)
    angle_diff = torch.abs(pred_angle - true_angle)
    angle_diff = torch.min(angle_diff, 2 * torch.pi - angle_diff)
    direction_mae_rad = angle_diff[mask].mean().item()
    final_losses['direction_mae'] = torch.tensor(direction_mae_rad)

    with torch.no_grad():
        _u_err = (u_pred_test - u_true_test).detach().cpu()
        _v_err = (v_pred_test - v_true_test).detach().cpu()
        _up = u_pred_test.detach().cpu()
        _vp = v_pred_test.detach().cpu()
        _ut = u_true_test.detach().cpu()
        _vt = v_true_test.detach().cpu()
        _slope_u = ((_up - _up.mean()) * (_ut - _ut.mean())).mean() / ((_ut - _ut.mean()) ** 2).mean()
        _slope_v = ((_vp - _vp.mean()) * (_vt - _vt.mean())).mean() / ((_vt - _vt.mean()) ** 2).mean()
        test_metrics = {
            "mae_u": float(_u_err.abs().mean().item()),
            "mae_v": float(_v_err.abs().mean().item()),
            "rmse_u": float(torch.sqrt(torch.mean(_u_err ** 2)).item()),
            "rmse_v": float(torch.sqrt(torch.mean(_v_err ** 2)).item()),
            "direction_mae_rad": float(direction_mae_rad),
            "direction_mae_deg": float(direction_mae_rad * 180.0 / math.pi),
            "slope_u": float(_slope_u.item()),
            "slope_v": float(_slope_v.item()),
            "std_ratio_u": float((_up.std() / _ut.std()).item()),
            "std_ratio_v": float((_vp.std() / _vt.std()).item()),
        }

    saver = PredictionSaver(model, scaler_mgr, output_dir)
    saver.save_all(
        original_df=original_test_df,
        u_pred=u_pred_test, v_pred=v_pred_test,
        u_true=u_true_test, v_true=v_true_test,
        Z0=Z0, x=x_test, y=y_test, z=z_test, t=t_test,
        g1=g1, g2=g2,
        final_losses=final_losses,
        extra_metrics={'Ro': model.Ro.item()}
    )
    print("✅ 测试集预测完成，结果已保存到:", output_dir)

    _dump_run_config({
        "final_Ro": float(model.Ro.item()),
        "epochs_completed": int(len(ro_history)),
        "test_metrics": test_metrics,
    })

    # 后续绘图与保存保持不变（略）
    ...


if __name__ == "__main__":
    args = parse_args_for_train()
    train_prediction_model(train_path=args.train, test_path=args.test, input_path=args.input,
                           output_dir=args.output, device=args.device,
                           log_loss=args.log_loss, log_loss_every=args.log_loss_every,
                           epochs=args.epochs, seed=args.seed,
                           loss_mode=args.loss_mode, b0_mode=args.b0_mode,
                           data_weight=args.data_weight, dir_weight=args.dir_weight,
                           phys_weight=args.phys_weight, cont_weight=args.cont_weight,
                           geo_weight=args.geo_weight, act_weight=args.act_weight,
                           slope_weight=args.slope_weight, accum_steps=args.accum_steps,
                           base_lr=args.lr, ro_base_lr=args.ro_lr,
                           static_weights=args.static_weights,
                           omega_0=args.omega0, width=args.width, layers=args.layers,
                           tail_alpha=args.tail_alpha, lr_decay=args.lr_decay,
                           log_every=args.log_every, seasonal_time=args.seasonal_time,
                           seasonal_raw_time=not args.seasonal_no_raw_time,
                           init_model=args.init_model,
                           z0_supervision_weight=args.z0_supervision_weight)
