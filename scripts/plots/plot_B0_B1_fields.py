#!/usr/bin/env python3
# plot_B0_B1_fields.py
# 说明：
#   读取 export_physics_params.py 生成的 physics_fields.csv（含新增的 B0/B1 空间偏移场列），
#   将 B0(x,y)、B1(x,y) 插值到规则网格并绘制 1x2 场图。
#
# 用法示例：
#   python .\plot_B0_B1_fields.py --csv outputs\exp_11\physics_fields.csv --outdir outputs\exp_11
#
# 输出：
#   <outdir>/fig/panel_B0_B1_fields.png



# --- 把项目根目录加入模块搜索路径（脚本/模块已按功能分类）---
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import argparse
import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # 避免无 GUI 环境报错
import matplotlib.pyplot as plt


def interpolate_to_grid(x, y, z, nx=400, ny=400, method="linear"):
    """把散点 (x,y,z) 插值到规则网格 (X,Y,Zg)。优先用 SciPy；没有 SciPy 时用 matplotlib.tri。"""
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    z = np.asarray(z, dtype=float).ravel()

    xi = np.linspace(np.nanmin(x), np.nanmax(x), nx)
    yi = np.linspace(np.nanmin(y), np.nanmax(y), ny)
    X, Y = np.meshgrid(xi, yi)

    # 1) SciPy griddata（最平滑、可控）
    try:
        from scipy.interpolate import griddata  # type: ignore
        Zg = griddata((x, y), z, (X, Y), method=method)
        return X, Y, Zg
    except Exception:
        pass

    # 2) fallback: matplotlib Triangulation + LinearTriInterpolator
    import matplotlib.tri as mtri

    tri = mtri.Triangulation(x, y)
    interp = mtri.LinearTriInterpolator(tri, z) if method == "linear" else mtri.CubicTriInterpolator(tri, z)
    Zg = interp(X, Y)
    if hasattr(Zg, "filled"):
        Zg = Zg.filled(np.nan)
    return X, Y, Zg


def main():
    p = argparse.ArgumentParser(description="绘制 B0/B1 空间偏移场图（读取 physics_fields.csv）")
    p.add_argument("--csv", required=True, help="physics_fields.csv 路径")
    p.add_argument("--outdir", default=None,
                   help="输出目录（默认取 CSV 所在目录），图片保存到 <outdir>/fig/panel_B0_B1_fields.png")
    p.add_argument("--grid-nx", type=int, default=400, help="插值网格 x 方向点数")
    p.add_argument("--grid-ny", type=int, default=400, help="插值网格 y 方向点数")
    p.add_argument("--cmap", default="RdBu_r", help="颜色映射（默认 RdBu_r，适合正负场）")
    p.add_argument("--levels", type=int, default=60, help="contourf 等值线层数")
    args = p.parse_args()

    df = pd.read_csv(args.csv)
    for col in ("x", "y", "B0", "B1"):
        if col not in df.columns:
            raise SystemExit(f"缺少列 '{col}'，请确认 CSV 由更新后的 export_physics_params.py 生成（含 B0/B1 列）。")

    outdir = args.outdir or os.path.dirname(os.path.abspath(args.csv))
    fig_dir = os.path.join(outdir, "fig")
    os.makedirs(fig_dir, exist_ok=True)
    out_path = os.path.join(fig_dir, "panel_B0_B1_fields.png")

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), dpi=150)
    for ax, col, title in zip(axes, ("B0", "B1"), ("B0(x, y)", "B1(x, y)")):
        X, Y, Zg = interpolate_to_grid(df["x"], df["y"], df[col], args.grid_nx, args.grid_ny)
        cf = ax.contourf(X, Y, Zg, levels=args.levels, cmap=args.cmap)
        fig.colorbar(cf, ax=ax, shrink=0.9, label=col)
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.grid(True, ls=":", lw=0.6, alpha=0.6)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ B0/B1 场图已保存到: {out_path}")


if __name__ == "__main__":
    main()
