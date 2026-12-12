# iSARA-BSA

Offline VFM caching, spatially enhanced text-routed alignment, and trainable bidirectional sparse attention for video diffusion transformers.

Four decoupled pieces:

1. **Offline VFM cache** — DINOv2 patch features are precomputed to disk and loaded with `detach()`; the teacher never enters the optimizer graph.
2. **iREPA** — student-side `Conv2d` projection plus teacher-side spatial z-score, preserving local texture/structure.
3. **SARA-lite** — text-conditioned saliency routing with OR pair weights; saliency uses **unnormalized** features, the TRD loss uses **iREPA-normalized** features.
4. **BSA** — annealed, differentiable bidirectional Query/KV sparse attention for the deeper decoder layers.

> SARA-lite and VSA2 are independent lightweight approximations, not official reproductions. See [Caveats](#caveats).

> **Naming note (2026-12-08)**: the CLI flag `--repa-weight` used by the host training pipeline controls this repo's **iSARA semantic alignment weight** (through `crepa_proxy` / TRD + `ISARA_ALIGN_PATH=both`), not the community REPA algorithm. Weight history in the host project: 0.05 → 0.18 → 0.20. This module repo is standalone; the host model version is v3.2.

## Data flow

```text
[offline] DINOv2 patches -> .pt cache (CPU)
                              |
                              v  load + detach()
[train]   data loader ------> teacher tokens ----------------+
              |                                              |
              v                                              v
        shallow tap (full attention)                    iSARA loss
          |- iREPA: student Conv2d + teacher z-score -----+
          |- SARA: text saliency on RAW features ---------+
          |                                              v
        deep decoder (BSA: Query+KV sparse) -------> TRD loss (normalized)
              |
              v
        model output ---------------------------------> MSE loss
```

BSA is attached only to deep decoder blocks so sparse pruning cannot remove token pairs that SARA wants to supervise.

## Layout

```text
isara/
  dataset_repa.py      offline feature loading + detach
  irepa_proj.py        Conv2d projection, spatial z-score, token alignment
  sara_router.py       saliency + OR pair routing
  combined_loss.py     token-relation distillation
  bsa_attention.py     annealed schedule, Gumbel-ST top-k, Query/KV routing, VSA2
integrations/
  ftoe_attn.py         signature-compatible FTOE attention wrapper
configs/
  train_bsa_isara.yaml documented training hyper-parameters
tools/
  verify_isara.py      CPU-only checks (4/4)
  verify_bsa.py        CPU-only checks (6/6)
  plot_repo_figures.py regenerate the figures below
figures/               quality bars, training scalars, resource profile
```

## Quick start

```bash
python tools/verify_isara.py    # 4/4 PASS
python tools/verify_bsa.py      # 6/6 PASS

# Regenerate figures from your own reports/logs
python tools/plot_repo_figures.py \
  --old-report PATH/report.json --new-report PATH/report.json \
  --log PATH/supervise.log --out figures/

# TensorBoard scalars exported by the plotting tool
tensorboard --logdir figures/tensorboard
```

Minimal usage:

```python
from isara.bsa_attention import AnnealedSparsitySchedule, bsa_attention, set_global_step

schedule = AnnealedSparsitySchedule(
    warmup_steps=1000, step_every=30, increment=0.03,
    max_sparsity=0.95, kv_min_ratio=0.10,
    tau_start=2.0, tau_end=0.5, tau_steps=2000,
)
set_global_step(1500)
y = bsa_attention(q, k, v, schedule=schedule, rope_grid=(T, H, W))
```

Environment switches: `PYRAGATE_ATTN_BACKEND=full|bsa|vsa2`, plus `BSA_WARMUP_STEPS`, `BSA_STEP_EVERY`, `BSA_SPARSITY_INCREMENT`, `BSA_MAX_SPARSITY`, `BSA_KV_MIN_RATIO`, `BSA_TAU_START/END/STEPS`, `BSA_BLOCK_SIZE`, `BSA_LATE_LAYERS`, `BSA_TIME_BIAS`, `BSA_SPACE_BIAS`, `BSA_AXIS_KEEP_MULT`.

## Results

### Quality by noise tier

Same evaluation protocol: 30 steps, 13 frames, uniform schedule, CFG scale 3.0. `step200` is the earlier checkpoint of the same training line; `step500` is the iSARA+BSA checkpoint.

| tier | step200 PSNR / SSIM / motion | step500 PSNR / SSIM / motion |
|---|---|---|
| low  | 26.89 / 0.788 / 4.39 | 27.17 / 0.795 / 4.18 |
| mid  | 21.45 / 0.580 / 8.20 | 22.00 / 0.612 / 7.23 |
| high | 17.32 / 0.431 / 12.55 | 18.25 / 0.474 / 10.90 |
| pure | 14.81 / 0.387 / 14.27 | 14.29 / 0.445 / 11.39 |

Structural similarity and motion stability improve at every tier; the largest PSNR gain is at high noise. The pure-noise tier has a small PSNR regression but a clear SSIM gain. This comparison includes both extra training steps and the architecture change, so it is not a controlled single-variable A/B.

![Quality bars](figures/quality_bars_step200_vs_step500.png)

### Training scalars (steps 261-500)

Loss mean 1.823, gradient-norm mean 4.52, SARA route weight 0.504 -> 0.366. BSA sparsity annealed 0.21 -> 0.45 and KV keep 0.79 -> 0.55. One raw gradient spike (4.98e7) at step 468 was intercepted by the `gnorm-skip` guard; no NaN halt occurred.

![Training scalars](figures/train_curves_261_500.png)

### Full training run (steps 261-1000)

The full run continued past step 500 to step 1000. Five non-finite gradient events triggered a safe halt and rollback (steps 654, 729, 877, 929, 965); fourteen large-gradient events were intercepted by the `gnorm-skip` guard. The final checkpoint is finite and the run completed successfully.

![Full training curves](figures/curves_step1000.png)

Detailed statistics: [`curves_step1000_summary.json`](figures/curves_step1000_summary.json).

![Early training curves](figures/curves.png)

### Resource profile

Peak allocated VRAM stayed inside 16.53-16.86 GB (mean 16.83 GB) with steady throughput 3.35-3.60 s/step after startup.

![Resource profile](figures/vram_resource_261_500.png)


## Sparse-attention correctness and adaptive dispatch

This section records a later validation pass over the BSA path. It does not
change the training recipe above; it documents what was actually measured and
the guard that now prevents regressions.

### Correctness fixes

Earlier end-to-end comparisons were invalid because the sparse branch was
never reached. Four independent issues were found and fixed:

| Issue | Effect |
|---|---|
| Bias branch returned before sparse dispatch | sparse path never executed |
| Sparse flag set on temporal layers (T = 4) | no computation to save, and shape errors |
| Single-step schedule returned keep = 1.0 | sparsity silently disabled |
| Cross-attention KV length differed from query length | reshape failure |

A fifth issue appeared only at sampling time: an external attention wrapper
replaced the original entry point and recursively called itself. The wrapper
now keeps an immutable reference to the true original function and forwards
`bsa_enabled` / `rope_grid` unchanged.

Bias injection was verified independently: `tools/verify_bsa_bias.py` passes 9/9
cases, including equal and unequal KV lengths, causal masks and additive bias.
When sparsity is 1.0 (no pruning) the sparse output matches SDPA exactly.

### Measured single-layer speedup

Benchmarked on a 7900 XT in bf16, median of many repetitions, using the
production SDPA call (with mask) as baseline:

| Sequence | SDPA | keep 0.55 | keep 0.40 | keep 0.20 | keep 0.10 |
|---|---:|---:|---:|---:|---:|
| 336 (spatial) | 1.69 ms | 0.81x | 1.09x | 1.36x | 1.32x |
| 1344 (global) | 4.90 ms | 1.79x | 1.96x | 3.01x | 3.14x |
| 2688 | 18.09 ms | 2.72x | 4.15x | 6.65x | 8.88x |

The crossover is around N = 800-1000. Below it, sparse attention is slower;
above it, the gain grows quickly. This explains why end-to-end measurements
on a 336-token model showed no speedup even though the single-layer numbers
looked large.

An important caveat: the paper reports FLOP reduction and quality metrics,
with training throughput 3.35-3.60 s/step. It does not claim wall-clock
training acceleration. The single-layer speedups above are a separate result.

### Adaptive gate

`isara/bsa_adaptive.py` provides `AdaptiveBsaGate`. It benchmarks SDPA and
BSA once per shape and caches the decision; BSA is used only when it is at
least 10% faster (configurable via `BSA_ADAPT_MIN_GAIN`).

Observed decisions with the default threshold:

| Shape | measured gain | decision |
|---|---:|---|
| (4, 24, 336, 96) | 0.69x | SDPA |
| (1, 12, 336, 128) | 0.15x | SDPA |
| (1, 24, 1344, 128) | 1.25x | BSA |
| (1, 24, 2688, 128) | 2.22x | BSA |

The gate is conservative on failure: if benchmarking raises, it falls back
to SDPA. `report(verbose=True)` prints every decision and measured time.

### Practical guidance

- For a 336-token latent grid, attention is not the bottleneck; optimize the
  feed-forward and convolution path instead.
- To benefit from BSA, use a longer sequence (higher resolution or longer
  clips) so that N >= 1344.
- Do not quote single-layer speedups as end-to-end acceleration without
  reporting the sequence length and the fraction of layers covered.


### Cross-frame alignment and generative-path proxy (exploratory)

Two optional alignment extensions are provided as standalone modules. Both are
**off by default** and do not change any existing training behavior. They add
auxiliary regularization only; they do not touch the attention, router, or
sparse-gating paths.

**CREPA-style cross-frame alignment** (`isara/crepa_proxy.py`). The offline
DINOv2 cache stores three frames per sample (`[F=3, P, D]`), but the original
`align_tokens` collapsed all frames to frame 0. This module aligns the student
hidden state of frame t against teacher features of adjacent frames (t±d),
following the cross-frame regularization idea of Hwang et al. (arXiv:2506.09229).
Student frames are interpolated to the teacher token grid before computing a
token-relation loss with uniform pair weights. No extra I/O is needed because
the adjacent frames are already in the cache. Teacher features stay detached.

**Generative-path proxy alignment** (`isara/gpa_policy.py`). The alignment
path becomes a schedulable dimension alongside noise scheduling and BSA gating:

- `ISARA_ALIGN_PATH = forward | generative | both` (default `forward`)
- `ISARA_PROXY_SIGMA_MAX = 0.3` — generative strength is `1 - clamp(sigma / max, 0, 1)`
- `ISARA_PROXY_MIX = 0.5` — overlay strength in `both` mode
- `ISARA_CREPA_WEIGHT = 0` — cross-frame term weight (zero disables it)

`ProxyCache` detaches student proxy features so that alignment gradients do not
flow back into the proxy branch. This GPA design is specific to this framework;
it is not a reproduction of any published method.

Verification (`tools/verify_crepa_gpa.py`) passes: frame mapping, finite loss,
gradient isolation, graceful degradation when only one teacher frame exists,
sigma-dependent path weights, and detach semantics. A short training run
confirmed both terms enter the loss with no extra step time.

## Caveats

1. **BSA vs SARA interaction** — compute SARA routing on full-attention shallow layers; apply BSA only to deeper layers so pruning does not hide supervised token pairs.
2. **Never start at full sparsity** — the annealed schedule keeps full attention for a warmup period; short A/B runs may override the warmup explicitly.
3. **Offline cache alignment** — if preprocessing uses random crops, the cached `.pt` must use the identical seed/crop policy or the iREPA convolution projects onto the wrong spatial positions.
4. **SARA-lite** — the official Stage 1 aligner needs V-JEPA / SAM3.1 / Qwen3-VL embeddings. This repository only uses pooled text embeddings; it is an approximation and is not officially affiliated.
5. **VSA2** — no official code is available; this is a fine-grained block-routing plus sparse-rebasing approximation for A/B only.
6. **Attention wrapper** — sampling stacks that replace `attn_backend.attention` at runtime must accept `bsa_enabled` and `rope_grid`; `integrations/ftoe_attn.py` shows the compatible wrapper and forwards BSA layers back to the original implementation.

## NextGen integration and TRD cost structure (2026-12-12)

`integrations/isara_native_nextgen.py` is the port of iSARA onto the NextGen
full-width dual-strand backbone (depth 36 / hidden 2304 / 48 channels, 3.49B
params). It attaches a tap hook right after the block stack (before `final_norm`)
that exposes `[B,N,D]`, and reuses the same loss kernels (`isara/combined_loss.py`,
`isara/sara_router.py`, `isara/irepa_proj.py`).

Two supervision levels are supported:

| level | contents | measured cost (b4a1, real b2) |
|---|---|---|
| `full` | iREPA + TRD + CREPA + GPA | — |
| `lite` | iREPA + TRD | **11.5 ms/step** (0.4% of a 2.7 s step) |

At `lite` the whole iSARA branch is only 11.5 ms of a 2.705 s step — it is **not**
the bottleneck. The backbone's execution-paradigm optimizations (opbasis fusion,
SCOB/STR layout splits) are what cut the step from 5.628 s to 2.705 s; those live
in the model, not in iSARA.

### TRD memory/compute structure (honest note)

`trd_loss` materialises `A_s = SS^T` and `A_t = TT^T` (each `[B,N,N]`) plus the
weighted difference. The **current production path pools the tap to 256 tokens
before TRD**, so the real relation matrix is `[B,256,256]` (~262K elements) and is
cheap. To restore supervision at the native 1344 tokens/frame (N=1344 → 1.8M
relation elements) without paying O(N²), a **Sampled / Blockwise TRD** is needed
(local/global/saliency importance sampling or tiled computation with importance
correction). That is **not implemented yet** and is tracked as future work; the
code comment in `isara/combined_loss.py` records the exact trigger condition so the
current 256-token pooling is not mistaken for a 1344×1344 materialisation.

## References

- iREPA: arXiv:2512.10794
- SARA: arXiv:2605.07800
- BSA: arXiv:2509.01085
- REPA: arXiv:2410.05258

## License

MIT for the rewritten modules in this repository. See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md). SARA's original work declares CC BY-NC-SA 4.0; if official SARA code is ever imported, the whole repository must switch to CC BY-NC-SA 4.0.
