#!/usr/bin/env python3
"""Generate the three figures shipped in the iSARA-BSA repository.

Also writes TensorBoard scalar events for the 261-500 training segment.

All paths are resolved relative to the repository root (parent of ``tools/``),
so no machine-specific absolute path is embedded in this file.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "outputs" / "repo_figures"

TIERS = ("low", "mid", "high", "pure")
METRIC_LABEL = {
    "psnr": "PSNR (dB), higher is better",
    "ssim": "SSIM, higher is better",
    "motion": "Motion (lower is better; ref = 2.981)",
}
STEP_RE = re.compile(
    r"^\[step\s+(\d+)\].*?loss=([\d.eE+-]+).*?avg=([\d.eE+-]+)"
    r".*?gnorm=([\d.eE+-]+).*?peak=([\d.eE+-]+)GB.*?spd=([\d.eE+-]+)s"
    r".*?repa=([\d.eE+-]+)\s+route=([\d.eE+-]+)\s+bsasp=([\d.eE+-]+)"
)


def parse_log(path: Path) -> dict:
    rows = []
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = STEP_RE.search(line)
            if not m:
                continue
            rows.append({
                "step": int(m.group(1)),
                "loss": float(m.group(2)),
                "avg": float(m.group(3)),
                "gnorm": float(m.group(4)),
                "peak": float(m.group(5)),
                "spd": float(m.group(6)),
                "repa": float(m.group(7)),
                "route": float(m.group(8)),
                "bsasp": float(m.group(9)),
            })
    if not rows:
        raise RuntimeError(f"no step rows parsed from {path}")
    return {k: np.array([r[k] for r in rows], dtype=float) for k in rows[0]}


def read_tiers(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {t: {m: float(data["tiers"][t][m]) for m in ("psnr", "ssim", "motion")}
            for t in TIERS}


def fig_quality(old: dict, new: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.8), dpi=150)
    x = np.arange(len(TIERS))
    width = 0.36
    c_old, c_new = "#9aa5b1", "#2878b5"
    for ax, metric in zip(axes, ("psnr", "ssim", "motion")):
        a = np.array([old[t][metric] for t in TIERS])
        b = np.array([new[t][metric] for t in TIERS])
        ax.bar(x - width / 2, a, width, label="step200 (same line)", color=c_old)
        ax.bar(x + width / 2, b, width, label="step500 (iSARA+BSA)", color=c_new)
        nd = 3 if metric == "ssim" else 2
        for i, (va, vb) in enumerate(zip(a, b)):
            ax.text(i - width / 2, va, f"{va:.{nd}f}", ha="center", va="bottom", fontsize=8)
            ax.text(i + width / 2, vb, f"{vb:.{nd}f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(TIERS)
        ax.set_title(METRIC_LABEL[metric], fontsize=11)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    axes[0].legend(loc="upper left", fontsize=9)
    fig.suptitle("Quality by noise tier: step200 vs step500 (30 steps, 13 frames, CFG 3.0)",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "quality_bars_step200_vs_step500.png", bbox_inches="tight")
    plt.close(fig)


def fig_curves(rows: dict, out: Path) -> None:
    steps = rows["step"]
    fig, axes = plt.subplots(3, 1, figsize=(11.5, 9.5), dpi=150, sharex=True)
    specs = [
        ("loss", "Loss", "#1f77b4"),
        ("gnorm", "Gradient norm", "#d97706"),
        ("route", "SARA route weight", "#2ca02c"),
    ]
    for ax, (key, label, color) in zip(axes, specs):
        ax.plot(steps, rows[key], color=color, linewidth=2, marker="o", markersize=3.5,
                label=label)
        ax.axvline(468, color="#d62728", linestyle="--", linewidth=1.8, zorder=5)
        ax.grid(alpha=0.25)
        ax.set_axisbelow(True)
        ax.set_ylabel(label, fontsize=10)
        ax.legend(loc="upper right", fontsize=9)
    axes[-1].set_xlabel("Training step (261-500)")
    _gmax = float(np.nanmax(rows["gnorm"]))
    axes[1].scatter([468], [_gmax], s=48, facecolors="white",
                    edgecolors="#d62728", linewidths=1.6, zorder=6)
    axes[1].annotate("step 468: raw gnorm 4.98e7 (off-scale), intercepted by GNORM-SKIP",
                     xy=(468, _gmax),
                     xytext=(372, _gmax * 0.80),
                     color="#d62728", fontsize=8.5,
                     arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2))
    fig.suptitle("iSARA + BSA training scalars (TensorBoard exported: Loss / Gnorm / Route)",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out / "train_curves_261_500.png", bbox_inches="tight")
    plt.close(fig)


def fig_resource(rows: dict, out: Path) -> None:
    steps, peak, spd = rows["step"], rows["peak"], rows["spd"]
    lo, hi, mean = float(peak.min()), float(peak.max()), float(peak.mean())
    stable_spd = spd[spd < 10.0]
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 6.8), dpi=150, sharex=True)
    axes[0].axhspan(lo, hi, color="#b9d7ea", alpha=0.75, label="observed range")
    axes[0].plot(steps, peak, color="#2878b5", marker="o", markersize=3.5,
                 linewidth=1.8, label="peak allocated (GB)")
    axes[0].axhline(mean, color="#d62728", linestyle=":", linewidth=1.3,
                    label=f"mean {mean:.2f} GB")
    axes[0].set_ylabel("Peak VRAM (GB)")
    axes[0].set_ylim(16.2, 17.2)
    axes[0].text(0.02, 0.12,
                 f"stable band {lo:.2f}-{hi:.2f} GB  |  mean {mean:.2f} GB\n"
                 f"source: train log 'peak=' field (GPU memory counter)",
                 transform=axes[0].transAxes, fontsize=9)
    axes[0].legend(loc="upper right", fontsize=9)
    axes[1].plot(steps, spd, color="#6b7280",
                 marker="s", markersize=3.5, linewidth=1.6)
    axes[1].set_ylabel("s / step")
    axes[1].text(0.02, 0.75,
                 f"steady {stable_spd.min():.2f}-{stable_spd.max():.2f} s/step "
                 f"(first sample {spd[0]:.1f}s = startup)",
                 transform=axes[1].transAxes, fontsize=9)
    axes[1].axvline(468, color="#d62728", linestyle="--", linewidth=1.5)
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.set_axisbelow(True)
    axes[-1].set_xlabel("Training step (261-500)")
    fig.suptitle("Resource profile: stable memory under annealed BSA", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "vram_resource_261_500.png", bbox_inches="tight")
    plt.close(fig)


def write_tensorboard(rows: dict, out: Path) -> Path:
    from torch.utils.tensorboard import SummaryWriter
    logdir = out / "tensorboard" / "isara_bsa_261_500"
    w = SummaryWriter(log_dir=str(logdir))
    for key, tag in (("loss", "Loss"), ("gnorm", "Gnorm"), ("route", "Route"),
                     ("avg", "Avg"), ("repa", "REPA"), ("bsasp", "BSA/sparsity"),
                     ("peak", "Mem/peak_GB"), ("spd", "Speed/s_per_step")):
        for step, value in zip(rows["step"], rows[key]):
            w.add_scalar(tag, float(value), int(step))
    w.add_text("note", "step 468: raw gnorm 4.98e7 intercepted by GNORM-SKIP; "
                       "optimizer step skipped", 500)
    w.close()
    return logdir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-report", type=Path,
                    default=ROOT / "outputs/accept_scratch_step200_20261204/report.json")
    ap.add_argument("--new-report", type=Path,
                    default=ROOT / "outputs/accept_scratch_step500_isara_bsa_20261204/report.json")
    ap.add_argument("--log", type=Path,
                    default=ROOT / "outputs/v3_1_b2_scratch_20261204/logs/"
                                   "sup_isara_bsa2_a1_from260.log")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    rows = parse_log(a.log)
    fig_quality(read_tiers(a.old_report), read_tiers(a.new_report), a.out)
    fig_curves(rows, a.out)
    fig_resource(rows, a.out)
    tb = write_tensorboard(rows, a.out)
    print(f"[figures] {a.out}")
    print(f"[tensorboard] tensorboard --logdir {tb.parent}")


if __name__ == "__main__":
    main()
