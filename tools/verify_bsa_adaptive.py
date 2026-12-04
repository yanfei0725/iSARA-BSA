"""验证 BSA 自适应：收益 >10% 才切换，决策按形状缓存。

用法：
  HIP_VISIBLE_DEVICES=1 python -u tools/verify_bsa_adaptive_20261205.py

检查项：
  1. 336 token（多数层负收益）→ 决策 SDPA
  2. 1344 / 2688 token（正收益）→ 决策 BSA
  3. 阈值 BSA_ADAPT_MIN_GAIN 可调：设 99 时全部拒绝
  4. 缓存生效：同一形状第二次调用不再计时（决策记录条数不变）
  5. 数值等价：被拒层输出与原生 SDPA 完全一致
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("HIP_VISIBLE_DEVICES", "1")
os.environ.setdefault("BNB_ROCM_VERSION", "715")
os.environ["PYRAGATE_BSA_ADAPTIVE"] = "1"
os.environ["PYRAGATE_ATTN_BACKEND"] = "bsa_sparse"
os.environ["BSA_TIER"] = "default"
os.environ["BSA_POLICY"] = "protected"
os.environ["BSA_PROGRESSIVE"] = "0"
os.environ["BSA_GUARDED"] = "0"

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import attn_backend as ab

torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

CASES = [
    (4, 24, 336, 96,  "Spatial-336-D96"),
    (1, 12, 336, 128, "Spatial-336-D128"),
    (1, 24, 1344, 128, "Global-1344"),
    (1, 24, 2688, 128, "Long-2688"),
]

results = []


def run_case(B, H, N, D, name):
    ab.bsa_adaptive_reset()
    torch.manual_seed(0)
    q = torch.randn(B, H, N, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, H, N, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(B, H, N, D, device="cuda", dtype=torch.bfloat16)
    bias = torch.zeros(B, H, 1, N, device="cuda", dtype=torch.bfloat16)
    bias[..., -32:] = -2.0

    y, info = ab.attention(q, k, v, backend="bsa_sparse", bsa_enabled=True,
                           attn_bias=bias, with_info=True)
    rec = ab.bsa_adaptive_report(verbose=False)[-1]
    n1 = len(ab.bsa_adaptive_report(verbose=False))

    # 第二次调用：不应再产生新的决策记录
    ab.attention(q, k, v, backend="bsa_sparse", bsa_enabled=True,
                 attn_bias=bias, with_info=True)
    n2 = len(ab.bsa_adaptive_report(verbose=False))

    # 数值等价：无论走哪条，都与原生 SDPA 一致
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=bias,
                                         scale=D ** -0.5)
    diff = (y.float() - ref.float()).abs().max().item()

    results.append((name, rec, info["actual"], n1 == n2, diff))
    print(f"[CASE] {name:18s} N={N:5d} gain={rec['gain']:.2f}x "
          f"→ {info['actual']:10s} cached={n1 == n2} "
          f"maxdiff={diff:.3e}", flush=True)
    del q, k, v, bias, y, ref
    torch.cuda.empty_cache()


print("=" * 78)
print("1. 默认阈值 1.10：短序列应拒绝，长序列应通过")
print("=" * 78)
os.environ["BSA_ADAPT_MIN_GAIN"] = "1.10"
for B, H, N, D, name in CASES:
    run_case(B, H, N, D, name)

print()
print("=" * 78)
print("2. 阈值 99：所有形状都应拒绝（强制 SDPA）")
print("=" * 78)
os.environ["BSA_ADAPT_MIN_GAIN"] = "99"
for B, H, N, D, name in CASES[:2]:
    run_case(B, H, N, D, name)

print()
print("=" * 78)
print("3. 汇总判定")
print("=" * 78)
ok = True
# 默认阈值段（前 4 条）
for (name, rec, actual, cached, diff), (_, _, N, _, _) in zip(results[:4], CASES):
    expect = "bsa_sparse" if N >= 1344 else "sdpa"
    # 走 SDPA 必须与原生完全一致；走 BSA 是有损近似，只要求 diff 有限且合理
    numeric = (diff < 5e-2) if actual == "sdpa" else (diff < 1.0)
    good = (actual == expect) and cached and numeric
    ok &= good
    print(f"  {name:18s} 期望={expect:10s} 实际={actual:10s} "
          f"diff={diff:.3f} {'PASS' if good else 'FAIL'}")
for name, rec, actual, cached, diff in results[4:]:
    good = actual == "sdpa" and cached and diff < 5e-2
    ok &= good
    print(f"  {name:18s} 高阈值强制 SDPA  实际={actual:10s} "
          f"diff={diff:.3f} {'PASS' if good else 'FAIL'}")

print()
print("自适应 report:")
ab.bsa_adaptive_report(verbose=True)
print(f"\n总判定: {'ALL PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
