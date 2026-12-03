# iSARA-BSA

Offline VFM caching, spatially enhanced text-routed alignment, and trainable bidirectional sparse attention for video diffusion transformers.

Four decoupled pieces:

1. **Offline VFM cache** — DINOv2 patch features are precomputed to disk and loaded with `detach()`; the teacher never enters the optimizer graph.
2. **iREPA** — student-side `Conv2d` projection plus teacher-side spatial z-score, preserving local texture/structure.
3. **SARA-lite** — text-conditioned saliency routing with OR pair weights; saliency uses **unnormalized** features, the TRD loss uses **iREPA-normalized** features.
4. **BSA** — annealed, differentiable bidirectional Query/KV sparse attention for the deeper decoder layers.

> SARA-lite and VSA2 are independent lightweight approximations, not official reproductions. See [Caveats](#caveats).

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

## Caveats

1. **BSA vs SARA interaction** — compute SARA routing on full-attention shallow layers; apply BSA only to deeper layers so pruning does not hide supervised token pairs.
2. **Never start at full sparsity** — the annealed schedule keeps full attention for a warmup period; short A/B runs may override the warmup explicitly.
3. **Offline cache alignment** — if preprocessing uses random crops, the cached `.pt` must use the identical seed/crop policy or the iREPA convolution projects onto the wrong spatial positions.
4. **SARA-lite** — the official Stage 1 aligner needs V-JEPA / SAM3.1 / Qwen3-VL embeddings. This repository only uses pooled text embeddings; it is an approximation and is not officially affiliated.
5. **VSA2** — no official code is available; this is a fine-grained block-routing plus sparse-rebasing approximation for A/B only.
6. **Attention wrapper** — sampling stacks that replace `attn_backend.attention` at runtime must accept `bsa_enabled` and `rope_grid`; `integrations/ftoe_attn.py` shows the compatible wrapper and forwards BSA layers back to the original implementation.

## References

- iREPA: arXiv:2512.10794
- SARA: arXiv:2605.07800
- BSA: arXiv:2509.01085
- REPA: arXiv:2410.05258

## License

MIT for the rewritten modules in this repository. See [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md). SARA's original work declares CC BY-NC-SA 4.0; if official SARA code is ever imported, the whole repository must switch to CC BY-NC-SA 4.0.
