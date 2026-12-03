#!/usr/bin/env python3
"""CPU-only checks for the annealed trainable BSA / VSA2 attention modules."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from isara.bsa_attention import (  # noqa: E402
    AnnealedSparsitySchedule, bsa_attention, vsa2_attention, set_global_step,
)


def main() -> int:
    torch.manual_seed(20261204)
    sch = AnnealedSparsitySchedule(warmup_steps=100, step_every=10,
                                   increment=0.05, max_sparsity=0.9,
                                   kv_min_ratio=0.1,
                                   tau_start=2.0, tau_end=0.5, tau_steps=100)

    a = sch.state(50)
    assert a["active"] is False and a["sparsity"] == 0.0
    b = sch.state(100)
    assert b["active"] is True and b["sparsity"] == 0.0 and b["tau"] > 1.9
    c = sch.state(130)
    assert abs(c["sparsity"] - 0.15) < 1e-6, c
    d = sch.state(1000)
    assert d["sparsity"] == sch.max_sparsity
    assert d["kv_keep"] == sch.kv_min_ratio
    assert abs(d["tau"] - sch.tau_end) < 1e-6
    print("PASS 1 annealed schedule")

    B, H, N, D = 1, 2, 32, 8
    q = torch.randn(B, H, N, D, requires_grad=True)
    k = torch.randn(B, H, N, D, requires_grad=True)
    v = torch.randn(B, H, N, D, requires_grad=True)

    set_global_step(50)
    y_full = bsa_attention(q, k, v, schedule=sch, block_size=8)
    y_ref = F.scaled_dot_product_attention(q, k, v)
    assert torch.allclose(y_full, y_ref, atol=1e-5), (y_full - y_ref).abs().max()
    print("PASS 2 warmup == full attention")

    set_global_step(300)
    y_sparse = bsa_attention(q, k, v, schedule=sch, block_size=8)
    assert y_sparse.shape == q.shape and bool(torch.isfinite(y_sparse).all())
    y_sparse.sum().backward()
    for name, t in (("q", q), ("k", k), ("v", v)):
        assert t.grad is not None and bool(torch.isfinite(t.grad).all()), name
    print("PASS 3 sparse forward/backward finite")

    set_global_step(300)
    assert bool(torch.isfinite(bsa_attention(q, k, v, is_causal=True,
                                             schedule=sch, block_size=8)).all())
    print("PASS 4 causal path")

    set_global_step(300)
    assert bool(torch.isfinite(bsa_attention(q, k, v, schedule=sch, block_size=8,
                                             rope_grid=(2, 4, 4))).all())
    print("PASS 4b temporal/spatial routed path")

    set_global_step(300)
    assert bool(torch.isfinite(vsa2_attention(q, k, v, schedule=sch,
                                              block_size=8)).all())
    print("PASS 5 VSA2 approximation finite")

    print("ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
