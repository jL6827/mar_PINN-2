'''
    计算并导出垂向流速 w

    根据连续性方程: ∂u/∂x + ∂v/∂y + ∂w/∂z = 0
    得到: w = -∫(∂u/∂x + ∂v/∂y)dz

    假设刚盖条件: 海面(z=0)处 w = 0，从海面向下积分

    使用示例:
    python export_vertical_velocity.py `
      --prediction-csv "outputs/exp_9/full_prediction.csv" `
      --output-dir "outputs/exp_9"
'''

# --- 把项目根目录加入模块搜索路径（脚本/模块已按功能分类）---
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))

import argparse
import os
import torch
import pandas as pd
import numpy as np


def compute_horizontal_divergence(u, v, x, y, clip_value=100):
    """
    计算水平散度: div = ∂u/∂x + ∂v/∂y
    使用数值差分计算梯度

    Args:
        u, v: 速度张量 (N, 1)，物理单位
        x, y: 坐标张量 (N, 1)，物理单位
        clip_value: 散度裁剪值

    Returns:
        div: 水平散度张量 (N, 1)，单位: 1/s
    """
    N = len(u)
    div = torch.zeros_like(u)

    # 使用中心差分计算 ∂u/∂x 和 ∂v/∂y
    for i in range(N):
        # 寻找 x 方向相邻点
        dx_neighbors = []
        du_dx_values = []

        for j in range(N):
            if i == j:
                continue
            # 只考虑同一深度层和同一时间
            if abs(y[i] - y[j]) < 1e-6:  # y 相同
                dx = abs(x[i] - x[j])
                if dx > 1e-6:  # x 不同
                    dx_neighbors.append(dx)
                    du_dx_values.append((u[j] - u[i]) / (x[j] - x[i]))

        # 寻找 y 方向相邻点
        dy_neighbors = []
        dv_dy_values = []

        for j in range(N):
            if i == j:
                continue
            if abs(x[i] - x[j]) < 1e-6:  # x 相同
                dy = abs(y[i] - y[j])
                if dy > 1e-6:  # y 不同
                    dy_neighbors.append(dy)
                    dv_dy_values.append((v[j] - v[i]) / (y[j] - y[i]))

        # 使用最近的邻居计算梯度
        if dx_neighbors:
            min_idx = dx_neighbors.index(min(dx_neighbors))
            du_dx = du_dx_values[min_idx]
        else:
            du_dx = torch.tensor(0.0, device=u.device)

        if dy_neighbors:
            min_idx = dy_neighbors.index(min(dy_neighbors))
            dv_dy = dv_dy_values[min_idx]
        else:
            dv_dy = torch.tensor(0.0, device=v.device)

        div[i] = du_dx + dv_dy

    # 梯度裁剪，防止数值爆炸
    div = torch.clamp(div, -clip_value, clip_value)

    return div


def compute_w_from_divergence(div, z_sorted):
    """
    从水平散度积分计算垂向流速 w

    Args:
        div: 水平散度 (M, K) - M个位置，每个位置K个深度层，单位: 1/s
        z_sorted: 排序后的深度 (M, K)，单位: m

    Returns:
        w: 垂向流速 (M, K)，单位: m/s
    """
    M, K = div.shape

    # 初始化 w（海面处 w = 0）
    w = torch.zeros_like(div)

    # 从海面（最小深度）向下积分
    # 假设 z_sorted 按深度从小到大排列
    for k in range(1, K):
        # 计算当前层和上一层的深度差
        dz = torch.abs(z_sorted[:, k] - z_sorted[:, k-1])

        # 使用梯形法则积分
        div_mean = 0.5 * (div[:, k-1] + div[:, k])

        # w[k] = w[k-1] - div_mean * dz
        w[:, k:k+1] = w[:, k-1:k] - div_mean * dz.unsqueeze(1)

    return w


def group_and_sort_by_depth(x, y, z, t, u, v, tolerance=1e-6):
    """
    按 (x, y, t) 分组，在每个组内按深度排序

    返回:
        groups: 字典，key 为位置索引，value 为该位置的数据索引
    """
    N = len(x)
    # 创建位置键（使用四舍五入到小数点后5位）
    x_rounded = np.round(x, 5)
    y_rounded = np.round(y, 5)
    # t_rounded = np.round(t, 5)  # 时间可以忽略，因为每条船的轨迹是独立的

    # 创建位置键 - 只使用 (x, y) 分组
    location_keys = list(zip(x_rounded.tolist(), y_rounded.tolist()))

    # 分组
    groups = {}
    for idx, key in enumerate(location_keys):
        if key not in groups:
            groups[key] = []
        groups[key].append(idx)

    # 对每个组按深度排序（从小到大，即从海面向下）
    sorted_indices = []
    for key, indices in groups.items():
        z_values = z[indices].flatten()
        sorted_group = [idx for _, idx in sorted(zip(z_values.tolist(), indices))]
        sorted_indices.extend(sorted_group)

    return torch.tensor(sorted_indices), groups


def export_vertical_velocity(prediction_csv, output_dir):
    """
    主函数：直接从已有预测数据计算并导出垂向流速

    Args:
        prediction_csv: 包含 u_pred, v_pred, x, y, z, t 的预测结果 CSV 文件
        output_dir: 输出目录
    """
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ========== 1. 加载预测数据 ==========
    print("Loading prediction data...")
    df = pd.read_csv(prediction_csv)
    print(f"Loaded {len(df)} data points from {prediction_csv}")

    # 检查必要列
    required_cols = ['u_pred', 'v_pred', 'x', 'y', 'z', 't']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # 提取数据并转换为 PyTorch 张量
    x = torch.tensor(df['x'].values, dtype=torch.float32, device=device).unsqueeze(1)
    y = torch.tensor(df['y'].values, dtype=torch.float32, device=device).unsqueeze(1)
    z = torch.tensor(df['z'].values, dtype=torch.float32, device=device).unsqueeze(1)
    t = torch.tensor(df['t'].values, dtype=torch.float32, device=device).unsqueeze(1)
    u = torch.tensor(df['u_pred'].values, dtype=torch.float32, device=device).unsqueeze(1)
    v = torch.tensor(df['v_pred'].values, dtype=torch.float32, device=device).unsqueeze(1)

    N = len(x)
    print(f"Total data points: {N}")

    # ========== 2. 按位置分组并排序 ==========
    print("Grouping by location and sorting by depth...")
    sorted_indices, groups = group_and_sort_by_depth(
        x.cpu().numpy().flatten(),
        y.cpu().numpy().flatten(),
        z.cpu().numpy().flatten(),
        t.cpu().numpy().flatten(),
        u.cpu().numpy().flatten(),
        v.cpu().numpy().flatten()
    )

    # 使用排序后的索引重新排列数据
    x_sorted = x[sorted_indices]
    y_sorted = y[sorted_indices]
    z_sorted = z[sorted_indices]
    t_sorted = t[sorted_indices]
    u_sorted = u[sorted_indices]
    v_sorted = v[sorted_indices]

    # ========== 3. 计算水平散度并积分得到 w ==========
    print("Computing vertical velocity...")
    w_sorted = torch.zeros_like(u_sorted)

    # 对每个位置单独计算
    group_idx = 0
    for key, indices in groups.items():
        K = len(indices)
        if K < 2:
            # 只有一个深度层，无法计算，设为0
            for _ in indices:
                w_sorted[group_idx] = 0
                group_idx += 1
            continue

        # 提取该位置的数据
        x_loc = x_sorted[group_idx:group_idx+K]
        y_loc = y_sorted[group_idx:group_idx+K]
        z_loc = z_sorted[group_idx:group_idx+K]
        u_loc = u_sorted[group_idx:group_idx+K]
        v_loc = v_sorted[group_idx:group_idx+K]

        # 计算水平散度
        div = compute_horizontal_divergence(u_loc, v_loc, x_loc, y_loc)

        # 积分得到 w
        w_loc = compute_w_from_divergence(div, z_loc)

        w_sorted[group_idx:group_idx+K] = w_loc
        group_idx += K

        if (group_idx % 100) == 0:
            print(f"  Processed {group_idx} / {N} points")

    # 恢复原始顺序
    inverse_indices = torch.argsort(sorted_indices)
    w_final = w_sorted[inverse_indices]

    # ========== 4. 导出结果 ==========
    print("Exporting results...")

    # 复制原始数据并添加 w_pred
    df_output = df.copy()
    df_output['w_pred'] = w_final.detach().cpu().numpy().flatten()

    # 保存到 CSV
    output_path = os.path.join(output_dir, "vertical_velocity.csv")
    df_output.to_csv(output_path, index=False, encoding="utf-8")

    print(f"\n✅ 垂向流速已导出到: {output_path}")
    print(f"   - w 均值: {df_output['w_pred'].mean():.6e} m/s")
    print(f"   - w 标准差: {df_output['w_pred'].std():.6e} m/s")
    print(f"   - w 最小值: {df_output['w_pred'].min():.6e} m/s")
    print(f"   - w 最大值: {df_output['w_pred'].max():.6e} m/s")


def main():
    parser = argparse.ArgumentParser(description="从已有预测数据计算并导出垂向流速 w")
    parser.add_argument("--prediction-csv", required=True, help="包含 u_pred, v_pred, x, y, z, t 的预测结果 CSV 文件")
    parser.add_argument("--output-dir", required=True, help="输出目录")

    args = parser.parse_args()

    export_vertical_velocity(
        prediction_csv=args.prediction_csv,
        output_dir=args.output_dir
    )


if __name__ == "__main__":
    main()
