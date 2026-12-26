
# --- 把项目根目录加入模块搜索路径（脚本/模块已按功能分类）---
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import math
import torch
import torch.nn as nn
import numpy as np
from core.siren import SIRENLayer

class EnhancedPhysicsInformedThermocline(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        # 网络超参（默认值与历史实现一致：omega_0=30, 3 层隐藏层, 宽度 128）
        omega_0 = float(getattr(config, "omega_0", 30.0))
        width = int(getattr(config, "hidden_width", 128))
        n_hidden = int(getattr(config, "hidden_layers", 3))
        self.seasonal_time = bool(getattr(config, "seasonal_time", False))
        self.seasonal_raw_time = bool(getattr(config, "seasonal_raw_time", True))
        if self.seasonal_time:
            input_dim = 6 if self.seasonal_raw_time else 5
        else:
            input_dim = 4

        # 主网络：用于输出基础速度、Z0 等
        main_layers = [SIRENLayer(input_dim, width, omega_0=omega_0, is_first_layer=True)]
        for _ in range(max(1, n_hidden) - 1):
            main_layers.append(SIRENLayer(width, width, omega_0=omega_0))
        main_layers.append(nn.Linear(width, 12))
        self.main_net = nn.Sequential(*main_layers)

        # 可训练偏移项 B0/B1（仅依赖 x, y），参数化方式由 config.b0_mode 决定
        self.b0_mode = getattr(config, "b0_mode", "field")

        if self.b0_mode == "field":
            self.B0_net = nn.Sequential(
                SIRENLayer(2, 64, omega_0=omega_0, is_first_layer=True),
                SIRENLayer(64, 64, omega_0=omega_0),
                nn.Linear(64, 1)
            )
            self.B1_net = nn.Sequential(
                SIRENLayer(2, 64, omega_0=omega_0, is_first_layer=True),
                SIRENLayer(64, 64, omega_0=omega_0),
                nn.Linear(64, 1)
            )
            # 末层 Linear 用 N(0, 0.001) 初始化，使 B0/B1 初始量级 ≈ 0.01（沿用旧标量初值）
            with torch.no_grad():
                for _net in (self.B0_net, self.B1_net):
                    nn.init.normal_(_net[-1].weight, mean=0.0, std=0.001)
                    nn.init.zeros_(_net[-1].bias)
        elif self.b0_mode == "affine":
            # B(x, y) = a0 + a1·x + a2·y
            self.B0_affine = nn.Parameter(torch.tensor([0.01, 0.0, 0.0]))
            self.B1_affine = nn.Parameter(torch.tensor([0.01, 0.0, 0.0]))
        elif self.b0_mode == "const":
            self.B0_scalar = nn.Parameter(torch.tensor(0.01))
            self.B1_scalar = nn.Parameter(torch.tensor(0.01))
        else:
            raise ValueError(f"未知的 b0_mode: {self.b0_mode}")
        self.Ro = nn.Parameter(torch.tensor(config.Ro))
        self.f = nn.Parameter(torch.tensor(1e-4), requires_grad=True)

        # ✅ 新增：theta_net 和 eta_net
        self.theta_net = nn.Sequential(
            SIRENLayer(input_dim, 64, omega_0=omega_0, is_first_layer=True),
            SIRENLayer(64, 64, omega_0=omega_0),
            SIRENLayer(64, 1, omega_0=omega_0)
        )

        self.eta_net = nn.Sequential(
            SIRENLayer(input_dim, 64, omega_0=omega_0, is_first_layer=True),
            SIRENLayer(64, 64, omega_0=omega_0),
            SIRENLayer(64, 1, omega_0=omega_0)
        )

    def _input_features(self, t, x, y, z):
        """Construct network inputs, optionally adding annual sine/cosine time features."""
        if self.seasonal_time:
            two_pi = 2.0 * math.pi
            time_sin = torch.sin(two_pi * t)
            time_cos = torch.cos(two_pi * t)
            if self.seasonal_raw_time:
                return torch.cat([t, time_sin, time_cos, x, y, z], dim=1)
            return torch.cat([time_sin, time_cos, x, y, z], dim=1)
        return torch.cat([t, x, y, z], dim=1)

    def forward(self, t, x, y, z):
        return self.main_net(self._input_features(t, x, y, z))

    def compute_approximate_velocity(self, x, y, z, t):
        output = self.forward(t, x, y, z)
        u_bar = output[:, 0:1]
        v_bar = output[:, 1:2]
        Z0 = output[:, 9:10]

        # ✅ 构造 theta_raw 和 eta_raw；季节模式下与主网络共享正余弦输入
        theta_input = self._input_features(t, x, y, z)
        eta_input = self._input_features(t, x, y, z)
        theta_raw = self.theta_net(theta_input)
        eta_raw = self.eta_net(eta_input)

        # ✅ 构造指数衰减项
        decay = torch.exp(-torch.abs(z - Z0) / self.Ro)

        # ✅ 构造最终 theta 和 eta
        theta = theta_raw * decay
        eta = eta_raw * decay

        # 构造偏移场（仅依赖 x, y）
        B0, B1 = self.compute_B0_B1(x, y)

        # 构造近似速度
        u_appr = u_bar + self.Ro * theta * u_bar + self.Ro ** 2 * eta * u_bar + B0
        v_appr = v_bar + self.Ro * theta * v_bar + self.Ro ** 2 * eta * v_bar + B1

        return u_appr, v_appr, u_bar, v_bar, theta, eta, Z0

    def compute_B0_B1(self, x, y):
        """
        计算偏移项 B0、B1（仅依赖 x, y；输入必须是归一化后的 x, y）

        由 config.b0_mode 决定参数化方式：
          - field : SIREN 空间场（默认）
          - affine: a0 + a1·x + a2·y
          - const : 常数
        """
        if self.b0_mode == "field":
            offset_input = torch.cat([x, y], dim=1)
            return self.B0_net(offset_input), self.B1_net(offset_input)
        if self.b0_mode == "affine":
            feats = torch.cat([torch.ones_like(x), x, y], dim=1)          # (N, 3)
            B0 = (feats * self.B0_affine.unsqueeze(0)).sum(dim=1, keepdim=True)
            B1 = (feats * self.B1_affine.unsqueeze(0)).sum(dim=1, keepdim=True)
            return B0, B1
        return self.B0_scalar * torch.ones_like(x), self.B1_scalar * torch.ones_like(x)

    def compute_Z0(self, t, x, y):
        """
        计算 Z₀(t, x, y) 地形场
        输入必须是归一化后的 t, x, y
        """
        return self.dynamic_z0_net(t, x, y)

    def compute_base_velocity(self, x, y, z, t):
        output = self.forward(t, x, y, z)
        return output[:, 0:1], output[:, 1:2]

    def data_constraints(self, u_appr, v_appr, u_true, v_true):
        u_appr_unit = u_appr / (u_appr.norm(dim=1, keepdim=True) + 1e-6)
        v_appr_unit = v_appr / (v_appr.norm(dim=1, keepdim=True) + 1e-6)
        u_true_unit = u_true / (u_true.norm(dim=1, keepdim=True) + 1e-6)
        v_true_unit = v_true / (v_true.norm(dim=1, keepdim=True) + 1e-6)

        direction_loss = 1 - (u_appr_unit * u_true_unit + v_appr_unit * v_true_unit).sum(dim=1).mean()
        value_loss = torch.mean((u_appr - u_true)**2 + (v_appr - v_true)**2)
        return direction_loss, value_loss

    def rescale_to_physical_units(self, u_pred, v_pred):
        scale = self.config.velocity_scale
        return u_pred * scale, v_pred * scale

    def compute_physics_residual(self, x_norm, y_norm, depth_norm, t_norm):
        x_norm.requires_grad_(True)
        y_norm.requires_grad_(True)
        t_norm.requires_grad_(True)

        inputs = torch.cat([x_norm, y_norm, depth_norm, t_norm], dim=1)
        base_flow = self.forward(t_norm, x_norm, y_norm, depth_norm)
        u_bar = base_flow[:, 0:1]
        v_bar = base_flow[:, 1:2]
        g1 = base_flow[:, 5:6]
        g2 = base_flow[:, 6:7]

        def safe_grad(y, x):
            grad = torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y),
                                       create_graph=True, retain_graph=True)[0]
            return torch.clamp(grad, -self.config.grad_clip, self.config.grad_clip)

        u_t = safe_grad(u_bar, t_norm)
        v_t = safe_grad(v_bar, t_norm)
        u_x = safe_grad(u_bar, x_norm)
        u_y = safe_grad(u_bar, y_norm)
        v_x = safe_grad(v_bar, x_norm)
        v_y = safe_grad(v_bar, y_norm)

        continuity = u_x + v_y

        M11 = g1 ** 2
        M12 = g1 * g2
        M21 = g1 * g2
        M22 = g2 ** 2

        f = getattr(self, "f", 1e-4)
        coriolis_u = -f * v_bar
        coriolis_v = f * u_bar

        P_x = torch.zeros_like(u_bar)
        P_y = torch.zeros_like(v_bar)
        h1 = torch.zeros_like(u_bar)
        h2 = torch.zeros_like(v_bar)

        res_u = u_t + u_bar * u_x + v_bar * u_y + self.config.Ro * u_bar \
                + M11 * u_bar + M12 * v_bar + coriolis_u + P_x - h1
        res_v = v_t + u_bar * v_x + v_bar * v_y + self.config.Ro * v_bar \
                + M21 * u_bar + M22 * v_bar + coriolis_v + P_y - h2

        return res_u, res_v, continuity

    def get_all_parameters(self):
        return {
            name: param.detach().cpu().numpy().tolist()
            for name, param in self.named_parameters()
        }
