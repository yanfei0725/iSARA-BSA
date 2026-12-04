#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""验证 BSA 稀疏路径折入 attn_bias 后的数值正确性。

关键：keep=1.0（不稀疏）时，稀疏路径的输出必须与稠密 SDPA **完全一致**；
否则说明 bias 折入有误，训练/推理数值都会被污染。
"""
from __future__ import annotations
import os, sys
from pathlib import Path

os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")
import torch
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from isara.bsa_sparse import bsa_attention_sparse
from isara.bsa_policy import ProgressiveSparsitySchedule

PASS = FAIL = 0


def check(name, a, b, tol=2e-2):
    global PASS, FAIL
    d = (a.float() - b.float()).abs().max().item()
    scale = max(b.float().abs().max().item(), 1e-6)
    rel = d / scale
    ok = rel < tol
    print(f"  {'PASS' if ok else 'FAIL'}  {name:34s} absdiff={d:.3e} rel={rel:.3e}")
    if ok:
        PASS += 1
    else:
        FAIL += 1


def ref(q, k, v, bias, causal, scale):
    s = (q.float() @ k.float().transpose(-1, -2)) * scale
    if bias is not None:
        s = s + bias.float()
    if causal:
        n, m = s.shape[-2], s.shape[-1]
        mask = torch.ones(n, m, device=s.device, dtype=torch.bool).triu(1)
        s = s.masked_fill(mask, float("-inf"))
    p = torch.softmax(s, dim=-1)
    return (p @ v.float()).to(q.dtype)


def case(N, Nk, D, H, with_bias, causal, tag, keep=1.0):
    """keep=1.0 走早退路径，keep=0.9999 走稀疏路径（query 全选）。"""
    torch.manual_seed(7)
    B = 1
    q = torch.randn(B, H, N, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, H, Nk, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(B, H, Nk, D, device="cuda", dtype=torch.bfloat16)
    bias = None
    if with_bias:
        # 只给最后一小段列加偏置，才能检验「bias 是否加到正确位置」
        # （常数 bias 因 softmax 平移不变而测不出来）
        bias = torch.zeros(B, H, N, Nk, device="cuda", dtype=torch.float32)
        bias[..., -min(32, Nk):] = 6.0
    sc = D ** -0.5
    sch = ProgressiveSparsitySchedule(target_keep=keep, warmup_steps=0, ramp_steps=1)
    y = bsa_attention_sparse(q, k, v, is_causal=causal, schedule=sch,
                             block_size=64, scale=sc, policy="baseline",
                             attn_bias=bias, global_step=10)
    r = ref(q, k, v, bias, causal, sc)
    label = f"{tag} N={N} Nk={Nk} D={D} bias={with_bias} causal={causal}"
    check(label, y, r)


print("=" * 78)
print("1a. keep=1.0（早退路径）：也必须正确折入 bias")
print("=" * 78)
case(336, 336, 128, 4, True, False, "早退")
case(336, 368, 128, 4, True, False, "早退-不等长")

print("\n" + "=" * 78)
print("1b. keep=0.9999（稀疏路径，query/kv 全选）：应与稠密一致")
print("=" * 78)
case(336, 336, 128, 4, False, False, "稀疏全选", keep=0.9999)
case(336, 336, 128, 4, True, False, "稀疏全选", keep=0.9999)
case(336, 368, 128, 4, False, False, "稀疏全选-不等长", keep=0.9999)
case(336, 368, 128, 4, True, False, "稀疏全选-不等长", keep=0.9999)

print("\n" + "=" * 78)
print("2. keep=0.6（真稀疏）：允许偏差但不应崩溃/NaN")
print("=" * 78)
for N, Nk in ((336, 336), (336, 368), (1344, 1344)):
    torch.manual_seed(3)
    q = torch.randn(1, 4, N, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 4, Nk, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, 4, Nk, 128, device="cuda", dtype=torch.bfloat16)
    sch = ProgressiveSparsitySchedule(target_keep=0.6, warmup_steps=0, ramp_steps=1)
    y = bsa_attention_sparse(q, k, v, is_causal=False, schedule=sch,
                             block_size=64, scale=128 ** -0.5, policy="protected",
                             global_step=10)
    bad = int((~torch.isfinite(y)).sum())
    r = ref(q, k, v, None, False, 128 ** -0.5)
    rel = (y.float() - r.float()).abs().max().item() / max(r.float().abs().max().item(), 1e-6)
    ok = bad == 0
    print(f"  {'PASS' if ok else 'FAIL'}  N={N:5d} Nk={Nk:5d} nan={bad} "
          f"rel_vs_dense={rel:.3e}（稀疏本身有偏差，只要有限且量级合理）")
    if ok:
        PASS += 1
    else:
        FAIL += 1

print(f"\n{'='*78}\n通过 {PASS} / 失败 {FAIL}")
sys.exit(1 if FAIL else 0)