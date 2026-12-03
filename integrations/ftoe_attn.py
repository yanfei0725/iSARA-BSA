"""FTOE Attention 执行策略 —— 方案 C 实测结论的默认落地。

定位
----
这是 HELIOS-X FTOE 独立算子分支的执行策略模块，**不修改** ``model/attn_backend.py``
（冻结基线的一部分，且主干 forward 本阶段一行不改）。它通过一个可选的
``install_patch()`` 在运行时替换 ``attn_backend.attention``；未调用时零残留。

默认策略（来自 outputs/fa_rdna3_probe_20261130.json，2026-11-30 实测）
-----------------------------------------------------------------------
* **S 链 / head_dim=128**：fa_rdna3 (Triton FA2, gfx1100) 实测 0.2605ms vs
  sdpa_flash 0.5396ms，**2.07× 快** → 定为**默认后端**；数值等价已过
  （fwd/dq/dk/dv bf16 舍入级）。运行时若 kernel 抛异常 → **回退 sdpa_flash**。
* **R 链 / head_dim=96**：实测慢 1.24× → **不纳入**，维持 sdpa_flash。
* **Cross / head_dim=32**：实测慢 6.6× → **不纳入**，维持 sdpa_flash。

"其他实测变慢的不管" = 这些形状既不走 fa_rdna3，也不做特殊处理，保持原执行路径。
这不是"可选后端"：对 S 链 D128，fa_rdna3 是无需额外开关的默认选择。

设计纪律
--------
1. 默认全 baseline 等价前置：只有 head_dim==128 且 GPU 可用 + fa_rdna3 可用
   时才切；任何异常都降级到 sdpa_flash，不改变数值语义。
2. 不预先假定所有形状适合融合 —— 慢的形状显式排除，有实测数据支撑。
3. 安装是显式的：``install_patch()`` 由调用方决定何时生效；不匹配形状直接透传。

对外 API
--------
- ``select_backend(q, k, v, backend="auto")`` -> (actual, reason)
- ``attention(q, k, v, is_causal=False, backend="auto", softmax_scale=None,
              with_info=False)``  —— 与 model.attn_backend.attention 同签名，可 drop-in
- ``install_patch()`` / ``uninstall_patch()``  —— 运行时替换，可逆
- ``policy_diagnose()``  —— 只读画像，不分配 GPU 张量
"""
from __future__ import annotations

import functools
import os
import sys
import warnings
from pathlib import Path

import torch
import torch.nn.functional as F

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
    _HAS_SDPA_KERNEL = True
except Exception:                                    # pragma: no cover
    SDPBackend = None
    sdpa_kernel = None
    _HAS_SDPA_KERNEL = False

# ---- fa_rdna3 路径 setup：从独立 third_party 引入，不安装到环境 --------------
_HERE = Path(__file__).resolve().parent
_FA_REPO = _HERE / "third_party" / "flash-attention-rdna3"
if str(_FA_REPO) not in sys.path:
    sys.path.insert(0, str(_FA_REPO))

_WARNED: set = set()
_FAST_HEAD_DIM = 128                 # S 链，实测 2.07× 快
_EXCLUDED_HEAD_DIMS = (96, 32)       # R 链 / Cross，实测变慢，显式不纳入

# 实测数据（ms，bf16，RX 7900 XT / gfx1100 / ROCm 7.2.1 / torch 2.9.1）
_MEASURED = {
    "S_chain_d128": {"fa_rdna3_ms": 0.2605, "sdpa_flash_ms": 0.5396, "speedup": 2.07, "enable": True},
    "R_chain_d96":  {"fa_rdna3_ms": 0.6693, "sdpa_flash_ms": 0.5396, "speedup": 0.81, "enable": False},
    "Cross_d32":    {"fa_rdna3_ms": 0.3339, "sdpa_flash_ms": 0.0506, "speedup": 0.15, "enable": False},
}


def _warn_once(key: str, msg: str):
    if key in _WARNED:
        return
    _WARNED.add(key)
    warnings.warn(msg, RuntimeWarning, stacklevel=3)


@functools.lru_cache(maxsize=1)
def _fa_available():
    """fa_rdna3 是否可 import 且当前 device 受支持（只读，不分配张量）。"""
    try:
        from fa_rdna3 import is_available
        return bool(torch.cuda.is_available() and is_available(torch.device("cuda")))
    except Exception:
        return False


def _is_fast_shape(q, k, v) -> bool:
    """S 链判定：head_dim==128 + 合法 4D + 同 dtype/device（双眼注意力）。"""
    if not (isinstance(q, torch.Tensor) and isinstance(k, torch.Tensor)
            and isinstance(v, torch.Tensor)):
        return False
    return (
        q.is_cuda and k.is_cuda and v.is_cuda
        and q.dim() == 4 and k.dim() == 4 and v.dim() == 4
        and q.shape[-1] == _FAST_HEAD_DIM
        and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and q.dtype == k.dtype == v.dtype
        and q.device == k.device == v.device
    )


def select_backend(q, k, v, backend: str = "auto"):
    """把请求解析成 (actual, reason)。

    backend:
      - "auto"        → 默认策略：S 链 D128 走 fa_rdna3，其余 sdpa_flash
      - "fa_rdna3"    → 强制 S 链 kernel（仍保留异常回退）
      - "sdpa_flash"  → 强制原方案（回退/对照用）
      - "math"        → 显式 math，便于数值对齐
    """
    # 主干 attn_backend.resolve_backend 的合法值是 flash2/auto/sdpa/math；
    # sakiko 默认传 "auto"，但 --attn-backend flash2 / sdpa 也会到达这里。
    # 必须全兼容，否则真实训练会 ValueError 崩溃。
    if backend not in ("auto", "flash2", "sdpa", "math",
                       "fa_rdna3", "sdpa_flash"):
        raise ValueError(f"未知 FTOE 后端: {backend}")

    if backend == "math":
        return "math", "explicit_math"
    if backend == "sdpa":
        return "sdpa", "explicit_sdpa"
    if backend == "sdpa_flash":
        return "sdpa_flash", "explicit_original_backend"
    if backend == "fa_rdna3":
        if _is_fast_shape(q, k, v) and _fa_available():
            return "fa_rdna3", "explicit_fast_backend_d128"
        return "sdpa_flash", "explicit_fast_backend_unavailable_for_shape"

    # backend in ("auto", "flash2")：默认策略。
    # "flash2" 在主干语义里就是"真 FA2 优先，否则降级"；FTOE 下即默认策略。
    if q is None or not getattr(q, "is_cuda", False):
        return "sdpa_flash", "not_cuda_keep_original"
    hd = q.shape[-1] if q.dim() == 4 else -1
    if hd in _EXCLUDED_HEAD_DIMS:
        return "sdpa_flash", f"head_dim_{hd}_measured_slower_excluded"
    if _is_fast_shape(q, k, v) and _fa_available():
        return "fa_rdna3", "default_fast_s_chain_d128"
    return "sdpa_flash", "default_original_backend"


def _run_sdpa_flash(q, k, v, is_causal, softmax_scale):
    if _HAS_SDPA_KERNEL and torch.backends.cuda.flash_sdp_enabled():
        try:
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                return F.scaled_dot_product_attention(
                    q, k, v, dropout_p=0.0, is_causal=is_causal, scale=softmax_scale)
        except RuntimeError as exc:
            _warn_once(("sdpa_flash", str(exc)[:80]),
                       f"[ftoe_attn] sdpa_flash 运行失败，降级普通 SDPA: {str(exc)[:120]}")
    return F.scaled_dot_product_attention(
        q, k, v, dropout_p=0.0, is_causal=is_causal, scale=softmax_scale)


# 2026-12-04 BSA 接线后，主干 dispatch_attention 多了 bsa_enabled/rope_grid 两个
# 关键字。采样端 install_patch() 会把主干的导入时绑定换成下面的 attention，
# 若签名不兼容会直接 TypeError（step500 五档测评实测）。这里对齐签名；
# BSA 由环境变量显式门控，未显式请求时保持 FTOE 全注意力快路径不变。
_ORIGINAL_ATTENTION = None


def attention(q, k, v, is_causal: bool = False, backend: str = "auto",
              softmax_scale=None, with_info: bool = False,
              bsa_enabled: bool = False, rope_grid=None):
    """q/k/v [B,H,N,D] -> [B,H,N,D]；与 model.attn_backend.attention 同签名。

    S 链 D128 默认走 fa_rdna3；失败自动回退 sdpa_flash（原方案）。
    R/Cross 及任何不支持形状保持 sdpa_flash，不改变数值语义。
    显式请求 PYRAGATE_ATTN_BACKEND=bsa|vsa2 时，把 BSA 层透传给主干原始实现。
    """
    if (bsa_enabled and
            str(os.environ.get("PYRAGATE_ATTN_BACKEND", "full")).lower() in ("bsa", "vsa2")):
        _orig = _ORIGINAL_ATTENTION
        if _orig is None:
            try:
                import attn_backend as _ab
                _cand = getattr(_ab, "attention", None)
                if getattr(_cand, "__module__", "") != __name__:
                    _orig = _cand
            except Exception:
                _orig = None
        if _orig is not None:
            return _orig(q, k, v, is_causal=is_causal, backend=backend,
                         softmax_scale=softmax_scale, with_info=with_info,
                         bsa_enabled=True, rope_grid=rope_grid)
    actual, reason = select_backend(q, k, v, backend)
    fallback_used = False

    if actual == "fa_rdna3":
        try:
            from fa_rdna3 import flash_attention
            y = flash_attention(q, k, v, causal=is_causal, softmax_scale=softmax_scale)
        except Exception as exc:                     # kernel 不可用/报错 → 回退
            _warn_once(("fa_rdna3", str(exc)[:80]),
                       f"[ftoe_attn] fa_rdna3 失败，回退 sdpa_flash: {str(exc)[:120]}")
            y = _run_sdpa_flash(q, k, v, is_causal, softmax_scale)
            actual, reason, fallback_used = "sdpa_flash", "fa_rdna3_runtime_fallback", True
    elif actual == "sdpa_flash":
        y = _run_sdpa_flash(q, k, v, is_causal, softmax_scale)
    elif actual == "sdpa":
        # 主干显式 sdpa：不强制 FLASH backend，交给 torch 自选
        y = F.scaled_dot_product_attention(
            q, k, v, dropout_p=0.0, is_causal=is_causal, scale=softmax_scale)
    else:                                            # math
        if _HAS_SDPA_KERNEL:
            with sdpa_kernel(SDPBackend.MATH):
                y = F.scaled_dot_product_attention(
                    q, k, v, dropout_p=0.0, is_causal=is_causal, scale=softmax_scale)
        else:                                        # pragma: no cover
            y = F.scaled_dot_product_attention(
                q, k, v, dropout_p=0.0, is_causal=is_causal, scale=softmax_scale)

    if with_info:
        return y, {"requested": backend, "actual": actual, "reason": reason,
                   "fallback_used": fallback_used,
                   "bsa_enabled": bool(bsa_enabled), "grid": rope_grid}
    return y


# ---- 可选运行时安装：显式调用才生效，冻结文件一字不改 ----------------------
# 关键：sakiko.py:43 用 `from attn_backend import attention as dispatch_attention`
# 是**导入时绑定引用**。只替换 attn_backend.attention 不会生效——主干仍持有旧函数。
# 因此 install_patch 必须扫描 sys.modules，把所有指向原函数的模块属性一起替换。
_PATCH_LOG: dict = {}   # (module_name, attr) -> original_func


def install_patch(verbose: bool = False):
    """把全进程内所有 attn_backend.attention 的绑定引用替换为 FTOE 策略版。

    扫描 sys.modules，覆盖 ``from attn_backend import attention as ...`` 的导入时绑定
    （sakiko / asymmetric_crossmodal / linear_attn / raster_tile_x 等）。
    默认**不调用**。这是 FTOE 分支的显式激活点；当前训练/主 forward 不受影响。
    """
    global _ORIGINAL_ATTENTION
    import importlib
    backend = importlib.import_module("attn_backend")   # model/ 在 sys.path 中
    original = backend.attention
    if getattr(original, "__module__", "") == __name__:
        return 0                                          # 已安装（幂等）
    _ORIGINAL_ATTENTION = original

    patched = 0
    # attn_backend 自身 + 所有 from-import 绑定
    candidates = [(backend, "attention", original)]
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or mod is backend:
            continue
        for attr, val in list(vars(mod).items()):
            if val is original and callable(val):
                candidates.append((mod, attr, val))

    for mod, attr, original_fn in candidates:
        setattr(mod, attr, attention)
        _PATCH_LOG[(getattr(mod, "__name__", "?"), attr)] = original_fn
        patched += 1
        if verbose:
            print(f"[ftoe_attn] patched {getattr(mod, '__name__', '?')}.{attr}")
    return patched


def uninstall_patch():
    """恢复所有被替换的引用；返回恢复数量。"""
    restored = 0
    for (mod_name, attr), original_fn in list(_PATCH_LOG.items()):
        mod = sys.modules.get(mod_name)
        if mod is not None and getattr(mod, attr, None) is attention:
            setattr(mod, attr, original_fn)
            restored += 1
    _PATCH_LOG.clear()
    return restored


def policy_diagnose() -> dict:
    return {
        "fast_head_dim": _FAST_HEAD_DIM,
        "excluded_head_dims": list(_EXCLUDED_HEAD_DIMS),
        "fa_rdna3_available": _fa_available(),
        "fa_repo": str(_FA_REPO),
        "measured": _MEASURED,
        "default_for_s_chain": "fa_rdna3" if _fa_available() else "sdpa_flash(unavailable)",
        "fallback": "sdpa_flash",
        "installed_bindings": len(_PATCH_LOG),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(policy_diagnose(), ensure_ascii=False, indent=2))
