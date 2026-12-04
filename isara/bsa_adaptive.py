"""Adaptive BSA dispatch: enable sparse attention only when it is measurably faster.

Motivation
----------
BSA's benefit depends almost entirely on sequence length. On short sequences
(N ~ 336) the gather/scatter overhead exceeds the saved compute, so sparse
attention is slower than native SDPA. On longer sequences (N >= 1344) it is
1.8-3.1x faster at the single-layer level. A fixed "always on" switch therefore
makes short-sequence layers regress.

This module benchmarks both paths once per (shape, dtype, bias, tier) and
caches the decision. Subsequent calls for the same shape have zero overhead.

Usage
-----
    from isara.bsa_adaptive import AdaptiveBsaGate
    gate = AdaptiveBsaGate(min_gain=1.10)   # require >10% speedup
    if gate.should_use(q, k, v, bsa_fn=my_sparse_attn, ...):
        y = bsa_fn(...)
    else:
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, ...)

Environment (optional, read at decision time)
----------------------------------------------
    BSA_ADAPT_MIN_GAIN   speedup threshold, default 1.10
    BSA_ADAPT_REP        timing repetitions, default 10
    BSA_ADAPT_WARMUP     warmup repetitions, default 3
"""

from __future__ import annotations

import os
import statistics

import torch
import torch.nn.functional as F


class AdaptiveBsaGate:
    """One-shot per-shape benchmark that gates a sparse attention function.

    The baseline uses the *same* SDPA call that would run in production,
    including attn_mask, so bias cost is not accidentally omitted.
    """

    def __init__(self, min_gain: float | None = None):
        self.min_gain = min_gain
        self.cache: dict = {}
        self.log: list[dict] = []

    def reset(self) -> None:
        self.cache.clear()
        self.log.clear()

    def report(self, verbose: bool = False) -> list[dict]:
        if verbose:
            print("[bsa-adaptive] decisions:", flush=True)
            for r in self.log:
                print(f"  {r['shape']} sdpa={r['sdpa_ms']:.3f}ms "
                      f"bsa={r['bsa_ms']:.3f}ms gain={r['gain']:.2f}x "
                      f"-> {'BSA' if r['use_bsa'] else 'SDPA'}", flush=True)
        return [dict(r) for r in self.log]

    def _bench_ms(self, fn, warmup: int, rep: int) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        e0 = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
        e1 = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
        for i in range(rep):
            e0[i].record()
            fn()
            e1[i].record()
        torch.cuda.synchronize()
        return statistics.median(
            [a.elapsed_time(b) for a, b in zip(e0, e1)])

    def should_use(self, q, k, v, *, bsa_fn, sched=None, block_size=64,
                   scale=None, policy="protected", rope_grid=None,
                   attn_bias=None, is_causal=False, tier="default") -> bool:
        """Return True only when sparse attention beats SDPA by the margin."""
        if not q.is_cuda:
            return True
        key = (tuple(q.shape), tuple(k.shape), str(q.dtype),
               None if attn_bias is None else tuple(attn_bias.shape),
               tier, policy, bool(is_causal), int(block_size))
        if key in self.cache:
            return self.cache[key]

        def sdpa():
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_bias, dropout_p=0.0,
                is_causal=is_causal, scale=scale)

        def sparse():
            return bsa_fn(q, k, v, is_causal=is_causal,
                          schedule=sched, block_size=block_size, scale=scale,
                          rope_grid=rope_grid, policy=policy,
                          attn_bias=attn_bias)

        threshold = (self.min_gain if self.min_gain is not None else
                     float(os.environ.get("BSA_ADAPT_MIN_GAIN", "1.10")))
        rep = int(os.environ.get("BSA_ADAPT_REP", "10"))
        warmup = int(os.environ.get("BSA_ADAPT_WARMUP", "3"))

        try:
            sdpa_ms = self._bench_ms(sdpa, warmup, rep)
            bsa_ms = self._bench_ms(sparse, warmup, rep)
            gain = sdpa_ms / max(bsa_ms, 1e-6)
        except Exception as exc:
            sdpa_ms = bsa_ms = 0.0
            gain = 0.0
            import warnings
            warnings.warn(f"[bsa-adaptive] benchmark failed: {str(exc)[:120]}",
                          RuntimeWarning, stacklevel=2)

        use = gain >= threshold
        self.cache[key] = use
        self.log.append({"shape": str(key), "sdpa_ms": sdpa_ms,
                         "bsa_ms": bsa_ms, "gain": gain,
                         "use_bsa": use, "threshold": threshold})
        if len(self.log) <= 40:
            print(f"[bsa-adaptive] {tuple(q.shape)} gain={gain:.2f}x "
                  f"-> {'BSA' if use else 'SDPA'}", flush=True)
        return use
