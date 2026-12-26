#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
paper_physics.py —— 严格按论文 Eq.(1)/(19) 实现的 reduced model 与损失。

论文 reduced model（Eq.1，等价 Eq.19）：

  ∂t uh + (uh·∇h)uh + c0(H0 − E1)uh + ∇h p = 0
  H0 = I + g⊗g = [[1+g1², g1g2], [g1g2, 1+g2²]]
  E1 = [[0, 1], [-1, 0]]
  w  = ∇h Z0 · uh
  ∇h·uh = 0

其中 c0 为可学习正标量；g1,g2 为网络输出（论文 Section 3：系数作为可学习参数反演）。

损失（论文 Section 3.1）：
  Ldata = Ldir + Lval
  Ldir  = mean_{|ut|>0.005}(1 − up·ut/(|up||ut|))
  Lval  = mean(w(ut)[(up−ut)²+(vp−vt)²]), w=0.9 if |ut|>0.005 else 0.1
  LPDE  = mean(ru² + rv² + rc²)
  Lbc   = mean(|up−ut|²) + λdir·mean(1 − cos)
  Lgeo  = mean((1 − ĝ·∇Z0/(|g||∇Z0|))²)

说明：论文 Ltotal 同时写了 Ldata 与 Ldir，而 Ldata 又包含 Ldir，存在重复计权。
本实现把 Ldata 解释为 Lval，Ldir 单独计权，避免重复；报告中会记录。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.physics_model import EnhancedPhysicsInformedThermocline


class PaperPhysicsModel(EnhancedPhysicsInformedThermocline):
    """在现有 SIREN 主干上增加论文的 c0，并提供 Eq.(1) 残差。"""

    def __init__(self, config):
        super().__init__(config)
        # softplus(c0_raw) 保证 c0>0；初值 softplus(0)=0.693
        self.c0_raw = nn.Parameter(torch.tensor(0.0))

    @property
    def c0(self) -> torch.Tensor:
        return F.softplus(self.c0_raw) + 1e-8

    @staticmethod
    def _grad(output, inp, clip=10.0):
        g = torch.autograd.grad(
            output, inp, grad_outputs=torch.ones_like(output),
            create_graph=True, retain_graph=True, allow_unused=True
        )[0]
        if g is None:
            g = torch.zeros_like(output)
        return torch.clamp(g, -clip, clip)

    def paper_residual(self, x, y, z, t, variant: str = "full") -> dict:
        """按 Eq.(1) 计算残差与诊断项。

        variant:
          full        : H0 = I + g⊗g, E1 生效（论文完整方程）
          flat        : g=0, H0 = I, E1 生效（平界面经典 Ekman）
          no_rotation : H0 = I + g⊗g, E1=0（去掉旋转项）
        """
        if variant not in ("full", "flat", "no_rotation"):
            raise ValueError(f"unknown variant: {variant}")

        x = x.clone().detach().requires_grad_(True)
        y = y.clone().detach().requires_grad_(True)
        t = t.clone().detach().requires_grad_(True)

        base = self.forward(t, x, y, z)
        u = base[:, 0:1]
        v = base[:, 1:2]
        P = base[:, 4:5]
        g1 = base[:, 5:6]
        g2 = base[:, 6:7]
        Z0 = base[:, 9:10]

        Z0_x = self._grad(Z0, x)
        Z0_y = self._grad(Z0, y)
        P_x = self._grad(P, x)
        P_y = self._grad(P, y)
        u_t = self._grad(u, t)
        u_x = self._grad(u, x)
        u_y = self._grad(u, y)
        v_t = self._grad(v, t)
        v_x = self._grad(v, x)
        v_y = self._grad(v, y)

        if variant == "flat":
            g1 = torch.zeros_like(g1)
            g2 = torch.zeros_like(g2)

        c0 = self.c0
        H0u = (1.0 + g1 ** 2) * u + g1 * g2 * v
        H0v = g1 * g2 * u + (1.0 + g2 ** 2) * v

        if variant == "no_rotation":
            cor_u = torch.zeros_like(u)
            cor_v = torch.zeros_like(v)
        else:
            cor_u = -v
            cor_v = u

        adv_u = u * u_x + v * u_y
        adv_v = u * v_x + v * v_y
        res_u = u_t + adv_u + c0 * (H0u + cor_u) + P_x
        res_v = v_t + adv_v + c0 * (H0v + cor_v) + P_y
        cont = u_x + v_y
        w = Z0_x * u + Z0_y * v

        return {
            "res_u": res_u, "res_v": res_v, "cont": cont,
            "u": u, "v": v, "w": w, "Z0": Z0,
            "Z0_x": Z0_x, "Z0_y": Z0_y,
            "g1": g1, "g2": g2, "P_x": P_x, "P_y": P_y,
            "u_x": u_x, "v_y": v_y,
            "u_t": u_t, "adv_u": adv_u, "H0u": c0 * H0u, "cor_u": c0 * cor_u,
            "v_t": v_t, "adv_v": adv_v, "H0v": c0 * H0v, "cor_v": c0 * cor_v,
            "c0": c0,
        }


def paper_value_loss(u_pred, v_pred, u_true, v_true, high_w=0.9, low_w=0.1, threshold=0.005):
    """论文 Lval：高流速 0.9、低流速 0.1（注意与旧 baseline 相反）。"""
    mag = torch.sqrt(u_true ** 2 + v_true ** 2)
    w = torch.where(mag > threshold, torch.full_like(mag, high_w), torch.full_like(mag, low_w))
    return torch.mean(w * ((u_pred - u_true) ** 2 + (v_pred - v_true) ** 2))


def paper_direction_loss(u_pred, v_pred, u_true, v_true, threshold=0.005, eps=1e-8):
    """论文 Ldir：只在 |ut|>0.005 上计算 1−cos。"""
    mag = torch.sqrt(u_true ** 2 + v_true ** 2)
    mask = mag > threshold
    if not mask.any():
        return torch.zeros((), device=u_pred.device)
    pred_n = torch.sqrt(u_pred ** 2 + v_pred ** 2 + eps)
    true_n = torch.sqrt(u_true ** 2 + v_true ** 2 + eps)
    cos = (u_pred * u_true + v_pred * v_true) / (pred_n * true_n + eps)
    return torch.mean(1.0 - cos[mask])


def paper_boundary_loss(u_pred, v_pred, u_true, v_true, lambda_dir=1.0, eps=1e-8):
    """论文 Lbc：均匀 MSE + λdir(1−cos)，边界点（本数据所有点都在 Z0）。"""
    mse = torch.mean((u_pred - u_true) ** 2 + (v_pred - v_true) ** 2)
    pred_n = torch.sqrt(u_pred ** 2 + v_pred ** 2 + eps)
    true_n = torch.sqrt(u_true ** 2 + v_true ** 2 + eps)
    cos = (u_pred * u_true + v_pred * v_true) / (pred_n * true_n + eps)
    return mse + lambda_dir * torch.mean(1.0 - cos)


def paper_geo_loss(g1, g2, Z0_x, Z0_y, eps=1e-8):
    """论文 Lgeo = mean((1 − ĝ·∇Z0/(|g||∇Z0|))²)。"""
    g_norm = torch.sqrt(g1 ** 2 + g2 ** 2 + eps)
    z_norm = torch.sqrt(Z0_x ** 2 + Z0_y ** 2 + eps)
    cos = (g1 * Z0_x + g2 * Z0_y) / (g_norm * z_norm + eps)
    return torch.mean((1.0 - cos) ** 2)
