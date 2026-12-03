#!/usr/bin/env python3
"""CPU-only checks for the standalone iSARA modules (no host trainer required)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from isara.irepa_proj import conv_project, spatial_zscore  # noqa: E402
from isara.sara_router import or_pair_weights, saliency  # noqa: E402
from isara.combined_loss import trd_loss  # noqa: E402


def main() -> int:
    torch.manual_seed(20261204)

    # 1. Conv2d projection keeps the (T,H,W) grid.
    proj = nn.Conv2d(4, 6, kernel_size=3, padding=1)
    feat = torch.randn(2, 1 * 3 * 4, 4)
    out, grid = conv_project(feat, proj, (1, 3, 4))
    assert out.shape == (2, 12, 6) and grid == (1, 3, 4)
    print("PASS 1 conv projection")

    # 2. Spatial z-score: zero mean / unit std over tokens.
    z = spatial_zscore(torch.randn(2, 12, 6))
    assert torch.allclose(z.mean(dim=1), torch.zeros(2, 6), atol=1e-4)
    assert torch.allclose(z.std(dim=1), torch.ones(2, 6), atol=1e-3)
    print("PASS 2 spatial z-score")

    # 3. SARA-lite saliency with bf16 aligner weights (dtype pitfall covered).
    aligner = nn.Linear(5, 6, bias=False).bfloat16()
    raw_s = torch.randn(2, 12, 6)
    raw_t = torch.randn(2, 12, 6)
    text = torch.randn(2, 5)
    w = saliency(aligner, raw_s, raw_t, text)
    assert w.shape == (2, 12) and bool(((w >= 0) & (w <= 1)).all())
    w.sum().backward()
    assert aligner.weight.grad is not None and bool(torch.isfinite(aligner.weight.grad).all())
    print("PASS 3 SARA saliency + bf16 text aligner gradient")

    # 4. Full iSARA TRD loss: finite, gradients reach the Conv2d projection.
    proj2 = nn.Conv2d(4, 6, kernel_size=3, padding=1)
    s_norm, _ = conv_project(feat, proj2, (1, 3, 4))
    t_norm = spatial_zscore(torch.randn(2, 12, 6)).detach()
    W = or_pair_weights(w.detach())
    assert W.shape == (2, 12, 12)
    loss = trd_loss(s_norm, t_norm, W)
    assert bool(torch.isfinite(loss))
    loss.backward()
    assert proj2.weight.grad is not None and bool(torch.isfinite(proj2.weight.grad).all())
    print("PASS 4 iSARA TRD loss")

    print("ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
