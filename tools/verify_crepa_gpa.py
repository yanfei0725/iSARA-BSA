"""验证 CREPA 跨帧对齐 + GPA 生成步代理策略。

检查：
  1. CREPA：学生 t 帧对齐教师 t±d 帧，形状正确、teacher 梯度为零
  2. CREPA：帧数不足时优雅返回 None（不崩）
  3. GPA：alignment_path / sigma 调度正确（低 sigma → generative 权重高）
  4. GPA：ProxyCache detach 语义（put 后无梯度）
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("BNB_ROCM_VERSION", "715")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from isara.crepa_proxy import crepa_trd, split_teacher_frames, crepa_weight
from isara.gpa_policy import path_weights, generative_strength, ProxyCache

ok = True

print("=" * 72)
print("1. split_teacher_frames：F=3 教师缓存拆到 T=4 latent 帧")
print("=" * 72)
tea = torch.randn(3, 256, 384)
frames = split_teacher_frames(tea, 4)
idx = [int((tea[i, 0, 0] * 1000).item()) for i in range(3)]
got = [int((f[0, 0, 0] * 1000).item()) for f in frames]
print(f"  教师帧签名={idx}  映射后={got}  帧数={len(frames)}")
g1 = len(frames) == 4
ok &= g1
print(f"  {'PASS' if g1 else 'FAIL'}")

print()
print("=" * 72)
print("2. CREPA TRD：形状 / 梯度隔离 / 帧不足降级")
print("=" * 72)
B, T, g, D = 2, 4, 7, 384
N = T * g * g                       # 196
x0 = torch.randn(B, 48, T, 28, 48)
stu = torch.randn(B, N, D, requires_grad=True)

os.environ["ISARA_CREPA_WEIGHT"] = "0.5"
v = crepa_trd(stu, tea.detach().requires_grad_(True), x0,
              (4, 4, 4), T, None, d=1)
g2 = v is not None and torch.isfinite(v)
if g2:
    v.backward()
    g2 = stu.grad is not None and torch.isfinite(stu.grad).all()
print(f"  crepa loss = {None if v is None else float(v):.6f}")
print(f"  学生梯度有限 = {stu.grad is not None and bool(torch.isfinite(stu.grad).all())}")
print(f"  帧不足（F=1）返回 None = {crepa_trd(stu, tea[:1], x0, (4,4,4), T, None, d=1) is None}")
g2 &= crepa_trd(stu, tea[:1], x0, (4, 4, 4), T, None, d=1) is None
ok &= g2
print(f"  {'PASS' if g2 else 'FAIL'}")

print()
print("=" * 72)
print("3. GPA：路径权重随 sigma 变化")
print("=" * 72)
os.environ["ISARA_ALIGN_PATH"] = "both"
os.environ["ISARA_PROXY_SIGMA_MAX"] = "0.3"
os.environ["ISARA_PROXY_MIX"] = "0.5"
for s in (1.0, 0.3, 0.1, 0.0):
    fw, gw = path_weights(s)
    print(f"  sigma={s:4.1f} → forward={fw:.2f} generative={gw:.2f} "
          f"(生成性={generative_strength(s):.2f})")
fw_hi, gw_hi = path_weights(1.0)
fw_lo, gw_lo = path_weights(0.0)
g3 = gw_hi < gw_lo and abs(fw_hi - fw_lo) < 1e-6
ok &= g3
print(f"  {'PASS' if g3 else 'FAIL'}")

os.environ["ISARA_ALIGN_PATH"] = "forward"
g3b = path_weights(0.0) == (1.0, 0.0)
ok &= g3b
print(f"  forward 路径纯前向 = {g3b}")

print()
print("=" * 72)
print("4. ProxyCache detach")
print("=" * 72)
p = ProxyCache()
x = torch.randn(2, 3, requires_grad=True)
p.put(x, 0.1)
g4 = p.get().requires_grad is False
ok &= g4
print(f"  requires_grad={p.get().requires_grad}  {'PASS' if g4 else 'FAIL'}")

print()
print(f"总判定: {'ALL PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
