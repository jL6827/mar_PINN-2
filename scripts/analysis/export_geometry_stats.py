
"""
导出 Z0 几何统计量：梯度、平均曲率、cos_gamma（法向量与垂直方向的夹角余弦）
用法：python export_geometry_stats.py --model_dir outputs/exp_9 --train_csv data/processed_data_mean_train.csv --test_csv data/processed_data_mean_test.csv
"""

# --- 把项目根目录加入模块搜索路径（脚本/模块已按功能分类）---
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))

import argparse
import os
import numpy as np
import pandas as pd
import torch

from core.data_loader import load_csv_data_from_df
from core.config import ModelConfig
from core.physics_model import EnhancedPhysicsInformedThermocline
from core.compute_approximate_velocity import compute_velocity


def compute_geometry_stats(model, x, y, z, t):
    # 确保需要求导的变量开启梯度
    x = x.clone().detach().requires_grad_(True)
    y = y.clone().detach().requires_grad_(True)

    with torch.enable_grad():
        # compute_velocity 返回元组，第7个元素是 Z0
        (u_pred, v_pred, u_bar, v_bar, theta, eta, Z0,
         P, g1, g2, h1, h2, time_phase_C2, time_phase_C3) = compute_velocity(model, x, y, z, t)

        # 一阶梯度
        Zx = torch.autograd.grad(Z0, x, grad_outputs=torch.ones_like(Z0), create_graph=True, retain_graph=True)[0]
        Zy = torch.autograd.grad(Z0, y, grad_outputs=torch.ones_like(Z0), create_graph=True, retain_graph=True)[0]

        # 二阶梯度（Hessian 分量）
        Zxx = torch.autograd.grad(Zx, x, grad_outputs=torch.ones_like(Zx), create_graph=True, retain_graph=True)[0]
        Zxy = torch.autograd.grad(Zx, y, grad_outputs=torch.ones_like(Zx), create_graph=True, retain_graph=True)[0]
        Zyy = torch.autograd.grad(Zy, y, grad_outputs=torch.ones_like(Zy), create_graph=True, retain_graph=True)[0]

        # 梯度范数
        grad_norm = torch.sqrt(Zx**2 + Zy**2 + 1e-12)

        # 平均曲率 H = ((1+Zy^2)*Zxx - 2*Zx*Zy*Zxy + (1+Zx^2)*Zyy) / (2*(1+Zx^2+Zy^2)^(3/2))
        numerator = (1 + Zy**2) * Zxx - 2 * Zx * Zy * Zxy + (1 + Zx**2) * Zyy
        denominator = 2 * (1 + Zx**2 + Zy**2)**(1.5) + 1e-12
        mean_curvature = numerator / denominator

        # ✅ 修正：cos_gamma = 曲面法向量 (Zx, Zy, -1) 与垂直方向 (0,0,-1) 的夹角余弦
        cos_gamma = 1.0 / torch.sqrt(1.0 + Zx**2 + Zy**2 + 1e-12)

    result = {
        'Z0': Z0.detach().cpu().numpy().flatten(),
        'Zx': Zx.detach().cpu().numpy().flatten(),
        'Zy': Zy.detach().cpu().numpy().flatten(),
        'grad_norm': grad_norm.detach().cpu().numpy().flatten(),
        'mean_curvature': mean_curvature.detach().cpu().numpy().flatten(),
        'cos_gamma': cos_gamma.detach().cpu().numpy().flatten(),
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_dir', required=True)
    parser.add_argument('--train_csv', required=True)
    parser.add_argument('--test_csv', required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()

    device = torch.device(args.device)

    # 加载训练集并拟合 Scaler
    print("Loading training data and fitting scaler...")
    train_df = pd.read_csv(args.train_csv)
    _, _, _, _, _, _, scaler_mgr, _ = load_csv_data_from_df(train_df, device=device, fit_scaler=True)

    # 加载测试集
    print("Loading test data...")
    test_df = pd.read_csv(args.test_csv)
    t_norm, x_norm, y_norm, z_norm, _, _, _, _ = load_csv_data_from_df(
        test_df, device=device, scaler_mgr=scaler_mgr, fit_scaler=False
    )

    # 构建模型并加载权重
    print("Loading model...")
    config = ModelConfig(
        Ro=0.024, omega_0=30.0, use_scaler=True,
        scaler_mgr=scaler_mgr, depth_scaler=scaler_mgr.depth_scaler,
        velocity_scale=1.0, grad_clip=10.0
    )
    model = EnhancedPhysicsInformedThermocline(config).to(device)
    model_path = os.path.join(args.model_dir, 'model_final.pt')
    sd = torch.load(model_path, map_location=device)
    if 'state_dict' in sd:
        sd = sd['state_dict']
    if any(k.startswith('module.') for k in sd.keys()):
        sd = {k.replace('module.', ''): v for k, v in sd.items()}
    model.load_state_dict(sd)
    model.eval()

    # 计算几何量
    print("Computing geometry statistics...")
    stats = compute_geometry_stats(model, x_norm, y_norm, z_norm, t_norm)

    # 保存详细数据
    df_geo = pd.DataFrame({
        'Z0': stats['Z0'],
        'Zx': stats['Zx'],
        'Zy': stats['Zy'],
        'grad_norm': stats['grad_norm'],
        'mean_curvature': stats['mean_curvature'],
        'cos_gamma': stats['cos_gamma'],
    })
    detail_path = os.path.join(args.model_dir, 'geometry_detailed.csv')
    df_geo.to_csv(detail_path, index=False)
    print(f"Detailed data saved to {detail_path}")

    # 汇总统计
    summary = {}
    for col in ['Z0', 'Zx', 'Zy', 'grad_norm', 'mean_curvature', 'cos_gamma']:
        arr = df_geo[col].values
        summary[col] = {
            'min': np.min(arr), 'max': np.max(arr), 'mean': np.mean(arr),
            'std': np.std(arr), 'q25': np.percentile(arr, 25),
            'q50': np.percentile(arr, 50), 'q75': np.percentile(arr, 75),
        }

    summary_path = os.path.join(args.model_dir, 'geometry_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("Geometry Statistics Summary (cos_gamma defined as normal·(0,0,-1))\n")
        f.write("=" * 70 + "\n")
        for col, stats in summary.items():
            f.write(f"\n{col}:\n")
            for k, v in stats.items():
                f.write(f"  {k}: {v:.6f}\n")
    print(f"Summary saved to {summary_path}")

    print("\n=== Quick Stats ===")
    for col in ['Z0', 'grad_norm', 'mean_curvature', 'cos_gamma']:
        print(f"{col:>15}: mean={summary[col]['mean']:.4f}, std={summary[col]['std']:.4f}, "
              f"min={summary[col]['min']:.4f}, max={summary[col]['max']:.4f}")
    print("Done.")


if __name__ == '__main__':
    main()