
# --- 把项目根目录加入模块搜索路径（脚本/模块已按功能分类）---
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
class ModelConfig:
    def __init__(
        self,
        Ro=0.024,
        omega_0=30.0,
        use_scaler=True,
        scaler_mgr=None,
        depth_scaler=None,
        siren_layers=None,
        velocity_scale=1.0,
        grad_clip=10.0,
        b0_mode="field",
        hidden_width=128,
        hidden_layers=3,
        seasonal_time=False,
        seasonal_raw_time=True
    ):
        """
        模型配置类，用于集中管理所有可调参数。

        参数说明：
        - Ro: Rossby 数（控制非量纲展开）
        - omega_0: SIREN 激活频率
        - use_scaler: 是否使用归一化器
        - scaler_mgr: 全局归一化器管理器
        - depth_scaler: 专用于深度的归一化器
        - siren_layers: SIREN 网络结构，例如 [4, 128, 128, 128, 128, 128, 15]
        - velocity_scale: 非量纲速度恢复为物理单位的比例（如 m/s）
        - grad_clip: 自动裁剪导数的阈值，防止梯度爆破
        - b0_mode: B0/B1 偏移项参数化方式，可选
                   "field"（SIREN 空间场）/ "affine"（a0 + a1·x + a2·y 一次函数）/ "const"（常数）
        - hidden_width: 主干网络隐藏层宽度（默认 128，仅影响 main_net / theta_net / eta_net / B0_net / B1_net）
        - hidden_layers: 主干网络隐藏层数量（默认 3）
        """
        self.Ro = Ro
        self.omega_0 = omega_0
        self.use_scaler = use_scaler
        self.scaler_mgr = scaler_mgr
        self.depth_scaler = depth_scaler
        self.siren_layers = siren_layers or [4, 128, 128, 128, 128, 128, 15]
        self.velocity_scale = velocity_scale
        self.grad_clip = grad_clip
        self.b0_mode = b0_mode
        self.hidden_width = int(hidden_width)
        self.hidden_layers = int(hidden_layers)
        self.seasonal_time = bool(seasonal_time)
        self.seasonal_raw_time = bool(seasonal_raw_time)
