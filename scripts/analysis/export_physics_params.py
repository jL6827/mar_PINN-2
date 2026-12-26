'''
    powershell调用命令：python export_physics_params.py `
  --input-csv "E:\Python_where\Python\PythonProject\mar_PINN-2\data\processed_data_mean_test.csv" `
  --train-csv "E:\Python_where\Python\PythonProject\mar_PINN-2\data\processed_data_mean_train.csv" `
  --model "E:\Python_where\Python\PythonProject\mar_PINN-2\outputs\exp_1\model_final.pt" `
  --output-dir "E:\Python_where\Python\PythonProject\mar_PINN-2\outputs"
'''

# --- 把项目根目录加入模块搜索路径（脚本/模块已按功能分类）---
import os as _os
import sys as _sys
try:
    _sys.stdout.reconfigure(encoding='utf-8')
    _sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))

import argparse
import os
import torch
import pandas as pd

from core.config import ModelConfig
from core.scaler_manager import ScalerManager
from core.physics_model import EnhancedPhysicsInformedThermocline
from core.data_loader import load_csv_data_from_df
from core.compute_approximate_velocity import compute_velocity
from core.save_utils import PredictionSaver

def main():
    parser = argparse.ArgumentParser(description="导出 PINN-2 学习到的物理参数（无需重新训练）")
    parser.add_argument("--input-csv", required=True, help="用于导出的数据 CSV（通常为测试集）")
    parser.add_argument("--model", required=True, help="已训练好的模型权重路径（如 model_final.pt）")
    parser.add_argument("--output-dir", required=True, help="输出目录")
    parser.add_argument("--train-csv", default=None, help="可选，训练集 CSV（用于拟合 scaler，与训练时一致）")
    parser.add_argument("--b0-mode", choices=["field", "affine", "const"], default="field",
                        help="必须与训练时一致：B0/B1 参数化方式（默认: field）")
    parser.add_argument("--omega0", type=float, default=30.0, help="必须与训练时一致：SIREN omega_0（默认: 30.0）")
    parser.add_argument("--width", type=int, default=128, help="必须与训练时一致：主干网络宽度（默认: 128）")
    parser.add_argument("--layers", type=int, default=3, help="必须与训练时一致：主干网络隐藏层数（默认: 3）")
    parser.add_argument("--seasonal-time", action="store_true", help="必须与训练时一致：启用时间正余弦输入")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 拟合/复用 scaler，与 evaluate.py 逻辑保持一致
    if args.train_csv is not None:
        train_df = pd.read_csv(args.train_csv)
        _, _, _, _, _, _, scaler_mgr_train, _ = load_csv_data_from_df(train_df, device=device, fit_scaler=True, seasonal_time=args.seasonal_time)
        input_df = pd.read_csv(args.input_csv)
        t, x, y, z, u_true, v_true, scaler_mgr, original_df = load_csv_data_from_df(
            input_df, device=device, scaler_mgr=scaler_mgr_train, fit_scaler=False, seasonal_time=args.seasonal_time
        )
    else:
        input_df = pd.read_csv(args.input_csv)
        t, x, y, z, u_true, v_true, scaler_mgr, original_df = load_csv_data_from_df(
            input_df, device=device, fit_scaler=True, seasonal_time=args.seasonal_time
        )

    # 模型配置（与训练保持一致，use_scaler=True）
    config = ModelConfig(
        Ro=0.024,  # 初始化会被已训练权重覆盖
        omega_0=args.omega0,
        use_scaler=True,
        scaler_mgr=scaler_mgr,
        depth_scaler=scaler_mgr.depth_scaler,
        velocity_scale=1.0,
        grad_clip=10.0,
        b0_mode=args.b0_mode,
        hidden_width=args.width,
        hidden_layers=args.layers,
        seasonal_time=args.seasonal_time
    )

    # 加载模型
    model = EnhancedPhysicsInformedThermocline(config).to(device)
    state = torch.load(args.model, map_location=device)
    model.load_state_dict(state)
    model.eval()

    # 预测并提取物理量
    x.requires_grad_(True)
    y.requires_grad_(True)
    (
        u_pred, v_pred, u_bar, v_bar, theta, eta, Z0,
        P, g1, g2, h1, h2, time_phase_C2, time_phase_C3
    ) = compute_velocity(model, x, y, z, t)

    # B0/B1 空间偏移场（仅依赖 x, y）
    B0, B1 = model.compute_B0_B1(x, y)

    # 保存：完整预测（含 u/v/Z0）+ 物理场 + 标量参数
    saver = PredictionSaver(model, scaler_mgr, args.output_dir)

    # 可选：保存完整预测（含原始字段对齐）
    saver.save_full_prediction(
        original_df=original_df,
        u_pred=u_pred, v_pred=v_pred,
        u_true=u_true, v_true=v_true,
        Z0=Z0, x=x, y=y, z=z, t=t
    )

    # 保存物理场逐点输出
    saver.save_physics_fields(
        x=x, y=y, z=z, t=t,
        Z0=Z0, theta=theta, eta=eta,
        P=P, g1=g1, g2=g2, h1=h1, h2=h2,
        time_phase_C2=time_phase_C2, time_phase_C3=time_phase_C3,
        B0=B0, B1=B1
    )

    # 保存全局标量参数
    saver.save_physics_scalars()

    print("✅ 导出完成：physics_fields.csv 与 physics_scalars.json 已生成。")

if __name__ == "__main__":
    main()