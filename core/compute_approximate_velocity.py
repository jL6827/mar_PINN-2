"""
多尺度渐近速度预测：
    u_appr ≈ ū + Ro·θ·ū + Ro²·η·ū + B0(x, y)
    v_appr ≈ v̄ + Ro·θ·v̄ + Ro²·η·v̄ + B1(x, y)

说明：
- B0/B1 为空间偏移场（仅依赖 x, y），由模型内部 B0_net/B1_net 输出；
- 本文件仅保留对外包装函数 compute_velocity，已移除遗留的同名死代码。
"""

# --- 把项目根目录加入模块搜索路径（脚本/模块已按功能分类）---
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))

def compute_velocity(model, x, y, z, t):
    """
    外部调用接口：返回速度预测 + 物理量
    """
    # 🔹 主速度近似部分
    u_appr, v_appr, u_bar, v_bar, theta, eta, Z0 = model.compute_approximate_velocity(x, y, z, t)

    # ✅ 修正参数顺序：t 在前
    output = model.forward(t, x, y, z)

    # 🔹 提取物理量
    P = output[:, 4:5]
    g1 = output[:, 5:6]
    g2 = output[:, 6:7]
    h1 = output[:, 7:8]
    h2 = output[:, 8:9]
    time_phase_C2 = output[:, 10:11]
    time_phase_C3 = output[:, 11:12]

    return (
        u_appr, v_appr, u_bar, v_bar, theta, eta, Z0,
        P, g1, g2, h1, h2, time_phase_C2, time_phase_C3
    )

