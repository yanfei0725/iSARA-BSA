"""iSARA 组合损失：在 iREPA 空间里做 SARA 路由的 token-relation distillation。"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def trd_loss(s_norm: torch.Tensor, t_norm: torch.Tensor,
             W: torch.Tensor) -> torch.Tensor:
    """token-relation distillation，按 OR pair 权重加权。

    计算结构说明（2026-12-12 审计，非算法改动）：
      本函数会物化 A_s = SS^T、A_t = TT^T 两个 [B,N,N] 关系矩阵，以及
      (A_s-A_t)^2 * W 的 [B,N,N] 中间量。N 是参与蒸馏的 token 数。
      当前生产路径（nextgen/training/isara_native.py）在调用前把 encoder tap
      adaptive-avg-pool 到 256 token，故实际 N=256，关系矩阵 [B,256,256] 仅
      约 262K 元素，不是显存/步时瓶颈。
      若要在不降监督质量的前提下恢复到每帧 1344 token（N=1344 → 1.8M 关系元素），
      需要 Sampled / Blockwise TRD：按局部/全局/高显著性重要性采样，或按 tile
      计算不物化完整关系矩阵，并做概率/重要性校正。该优化尚未实现，此处仅记录
      结构与触发条件，避免误以为当前实现物化了 1344×1344 的大矩阵。
    """
    s = F.normalize(s_norm, dim=-1)
    t = F.normalize(t_norm.detach(), dim=-1)
    A_s = torch.matmul(s, s.transpose(-1, -2))
    A_t = torch.matmul(t, t.transpose(-1, -2))
    return (((A_s - A_t).pow(2) * W).sum()
            / W.sum().clamp_min(1.0))

