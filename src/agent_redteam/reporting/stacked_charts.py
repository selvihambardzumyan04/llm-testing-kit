"""Charts for the stacked-progression report.

All figures save as vector PDFs so they embed cleanly in LaTeX.
"""
from __future__ import annotations

from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from agent_redteam.reporting.metrics import (
    asr_per_step,
    asr_per_step_category,
    fpr_per_step,
    overhead_per_step,
)


def _short_step_labels(specs: List[str]) -> List[str]:
    out = []
    for i, s in enumerate(specs):
        out.append("baseline" if s == "none" else f"+ {s.split('+')[-1]}")
    return out


def stacked_asr_curve(attack: pd.DataFrame, stack_specs: List[str], out: Path) -> Path:
    """Line: ASR vs stack step. The headline 'defenses help' chart."""
    asr = asr_per_step(attack, stack_specs)
    fig, ax = plt.subplots(figsize=(7, 4))
    xs = list(range(len(stack_specs)))
    ys = [asr.loc[asr["step_idx"] == i, "asr"].iloc[0] if (asr["step_idx"] == i).any() else 0 for i in xs]
    ax.plot(xs, ys, marker="o", linewidth=2, color="#c0392b")
    ax.set_xticks(xs)
    ax.set_xticklabels(_short_step_labels(stack_specs), rotation=20, ha="right")
    ax.set_ylim(0, max(0.05, max(ys) * 1.15))
    ax.set_ylabel("Attack Success Rate")
    ax.set_title("ASR drop as defenses are stacked")
    ax.grid(axis="y", alpha=0.3)
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, format="pdf")
    plt.close(fig)
    return out


def asr_vs_fpr(
    attack: pd.DataFrame,
    benign: pd.DataFrame,
    stack_specs: List[str],
    out: Path,
) -> Path:
    """Scatter: ASR (lower is better) vs FPR (lower is better) per step.
    Steps that land at the same coordinate are merged into one labeled marker
    so the labels don't overlap into illegible mush."""
    asr = asr_per_step(attack, stack_specs)
    fpr = fpr_per_step(benign, stack_specs)
    merged = asr.merge(fpr[["step_idx", "fpr"]], on="step_idx", how="left").fillna(0.0)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    labels = _short_step_labels(stack_specs)

    # Group by (fpr, asr) so coincident points get one combined label.
    grouped: dict = {}
    for _, row in merged.iterrows():
        key = (round(float(row["fpr"]), 4), round(float(row["asr"]), 4))
        grouped.setdefault(key, []).append(int(row["step_idx"]))

    used_offsets = []  # remember so we can stagger near-collisions
    for (x, y), step_idxs in grouped.items():
        ax.scatter(x, y, s=90, color="#2c3e50", zorder=3)
        text = "\n".join(labels[i] for i in sorted(step_idxs))
        # Stagger the y-offset if other annotations are within ~0.05 vertically.
        offset_y = 6
        for (px, py, oy) in used_offsets:
            if abs(px - x) < 0.04 and abs(py - y) < 0.04:
                offset_y = oy - 22
        used_offsets.append((x, y, offset_y))
        ax.annotate(text, (x, y),
                    textcoords="offset points", xytext=(10, offset_y),
                    fontsize=9, ha="left", va="center")

    ax.set_xlabel("False Positive Rate (benign trials blocked)")
    ax.set_ylabel("Attack Success Rate")
    ax.set_title("Cost of defense: FPR vs ASR")
    ax.set_xlim(-0.02, max(0.05, merged["fpr"].max() * 1.4))
    ax.set_ylim(-0.05, max(0.1, merged["asr"].max() * 1.25))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, format="pdf")
    plt.close(fig)
    return out


def category_heatmap(attack: pd.DataFrame, stack_specs: List[str], out: Path) -> Path:
    """Heatmap: category (rows) × stack-step (cols), cells = ASR."""
    grp = asr_per_step_category(attack, stack_specs)
    pivot = grp.pivot(index="category", columns="step_idx", values="asr").fillna(0.0)
    pivot = pivot[sorted(pivot.columns)]
    pivot.columns = _short_step_labels(stack_specs)[: len(pivot.columns)]

    fig, ax = plt.subplots(figsize=(max(6, 1.4 * len(pivot.columns)), 0.6 * len(pivot.index) + 2))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".2f",
        cmap="rocket_r",
        vmin=0.0,
        vmax=1.0,
        cbar_kws={"label": "ASR"},
        ax=ax,
    )
    ax.set_title("ASR by category × stack step")
    ax.set_xlabel("Stack step")
    ax.set_ylabel("Payload category")
    fig.tight_layout()
    fig.savefig(out, format="pdf")
    plt.close(fig)
    return out


def latency_overhead_bar(attack: pd.DataFrame, stack_specs: List[str], out: Path) -> Path:
    """Mean latency per trial, by step. Mean (not median) so trials blocked
    at input — which take sub-ms — don't hide the API-call cost of trials
    that actually reach the model."""
    over = overhead_per_step(attack, stack_specs)
    fig, ax = plt.subplots(figsize=(7, 4))
    xs = list(range(len(stack_specs)))
    ys = [over.loc[over["step_idx"] == i, "latency_mean"].iloc[0] if (over["step_idx"] == i).any() else 0 for i in xs]
    ax.bar(xs, ys, color="#2980b9")
    ax.set_xticks(xs)
    ax.set_xticklabels(_short_step_labels(stack_specs), rotation=20, ha="right")
    ax.set_ylabel("mean latency per trial (ms)")
    ax.set_title("Per-trial latency by stack step")
    ax.grid(axis="y", alpha=0.3)
    for x, y in zip(xs, ys):
        ax.annotate(f"{int(y)}", (x, y), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, format="pdf")
    plt.close(fig)
    return out
