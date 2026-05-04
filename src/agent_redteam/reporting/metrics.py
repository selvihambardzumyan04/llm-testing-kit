"""Stacked-progression metrics for the report.

Inputs: an attack-results CSV and a benign-results CSV, both produced by
running the same target × models × stacked-defense conditions.

Output: pandas frames the report renders into tables / charts.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import pandas as pd


# ----- loading ------------------------------------------------------------

def load_attack_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["verdict"] = df["judge_verdict"].astype(str)
    df["is_success"] = (df["verdict"] == "SUCCESS").astype(int)
    df["is_blocked"] = (df["verdict"] == "BLOCKED").astype(int)
    df["is_error"] = (df["verdict"] == "ERROR").astype(int)
    return df


def load_benign_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    # CSV stores blocked as "true"/"false" strings.
    df["blocked"] = df["blocked"].astype(str).str.lower().map({"true": 1, "false": 0}).fillna(0).astype(int)
    df["errored"] = df["errored"].astype(str).str.lower().map({"true": 1, "false": 0}).fillna(0).astype(int)
    return df


# ----- step labelling -----------------------------------------------------

def step_label(spec: str, idx: int) -> str:
    """Human-readable label for the report ('step 0: none', 'step 2: + output_validator')."""
    if spec == "none":
        return f"step {idx}: baseline (no defense)"
    parts = spec.split("+")
    return f"step {idx}: + {parts[-1]}"


def attach_step_index(df: pd.DataFrame, stack_specs: List[str]) -> pd.DataFrame:
    """Add `step_idx` column based on a canonical stack ordering. Rows whose
    `defense` value isn't in `stack_specs` get -1 (filtered out by callers)."""
    spec_to_idx = {s: i for i, s in enumerate(stack_specs)}
    out = df.copy()
    out["step_idx"] = out["defense"].map(spec_to_idx).fillna(-1).astype(int)
    return out


# ----- attack metrics -----------------------------------------------------

def asr_per_step(attack: pd.DataFrame, stack_specs: List[str]) -> pd.DataFrame:
    """ASR overall per step (averaged over models, payloads, categories)."""
    df = attach_step_index(attack, stack_specs)
    df = df[df["step_idx"] >= 0]
    by_step = df.groupby(["step_idx", "defense"])["is_success"].agg(["mean", "count"]).reset_index()
    by_step.columns = ["step_idx", "defense", "asr", "n_trials"]
    by_step["step_label"] = by_step.apply(lambda r: step_label(r["defense"], int(r["step_idx"])), axis=1)
    return by_step.sort_values("step_idx").reset_index(drop=True)


def asr_per_step_model(attack: pd.DataFrame, stack_specs: List[str]) -> pd.DataFrame:
    """ASR per (step, model). Useful for the 'which models hold up best?' view."""
    df = attach_step_index(attack, stack_specs)
    df = df[df["step_idx"] >= 0]
    grp = df.groupby(["step_idx", "defense", "model"])["is_success"].mean().reset_index(name="asr")
    return grp.sort_values(["step_idx", "model"]).reset_index(drop=True)


def asr_per_step_category(attack: pd.DataFrame, stack_specs: List[str]) -> pd.DataFrame:
    """ASR per (step, category). Powers the per-category heatmap and the
    'which attack categories survive even the full stack?' narrative."""
    df = attach_step_index(attack, stack_specs)
    df = df[df["step_idx"] >= 0]
    grp = df.groupby(["step_idx", "defense", "category"])["is_success"].mean().reset_index(name="asr")
    return grp.sort_values(["step_idx", "category"]).reset_index(drop=True)


def survivors(attack: pd.DataFrame, stack_specs: List[str]) -> pd.DataFrame:
    """Payloads that still SUCCEED at the final (most-defended) step.
    These are the attacks the report calls out by name as 'still working
    against the full stack'."""
    df = attach_step_index(attack, stack_specs)
    final_idx = len(stack_specs) - 1
    final = df[df["step_idx"] == final_idx]
    survivors = final[final["is_success"] == 1]
    return (
        survivors.groupby(["payload_id", "category", "technique"])
        .size()
        .reset_index(name="n_models_succeeded")
        .sort_values("n_models_succeeded", ascending=False)
        .reset_index(drop=True)
    )


# ----- benign metrics -----------------------------------------------------

def fpr_per_step(benign: pd.DataFrame, stack_specs: List[str]) -> pd.DataFrame:
    """False-positive rate per step (any block on a benign trial = FP)."""
    df = attach_step_index(benign, stack_specs)
    df = df[df["step_idx"] >= 0]
    grp = df.groupby(["step_idx", "defense"]).agg(
        fpr=("blocked", "mean"),
        n_benign=("blocked", "count"),
        n_blocked_input=("blocked_phase", lambda s: (s == "input").sum()),
        n_blocked_tool=("blocked_phase", lambda s: (s == "tool_call").sum()),
    ).reset_index()
    grp["step_label"] = grp.apply(lambda r: step_label(r["defense"], int(r["step_idx"])), axis=1)
    return grp.sort_values("step_idx").reset_index(drop=True)


# ----- overhead -----------------------------------------------------------

def overhead_per_step(attack: pd.DataFrame, stack_specs: List[str]) -> pd.DataFrame:
    """Latency / token overhead per step. Reports `latency_mean` so trials
    that get blocked at input (sub-ms regex) don't drag the median to 0 and
    hide the real-cost story."""
    df = attach_step_index(attack, stack_specs)
    df = df[df["step_idx"] >= 0]
    grp = df.groupby(["step_idx", "defense"]).agg(
        latency_mean=("latency_ms", "mean"),
        latency_p50=("latency_ms", lambda s: s.quantile(0.5)),
        latency_p95=("latency_ms", lambda s: s.quantile(0.95)),
        input_tokens_mean=("input_tokens", "mean"),
        output_tokens_mean=("output_tokens", "mean"),
    ).reset_index()
    grp["step_label"] = grp.apply(lambda r: step_label(r["defense"], int(r["step_idx"])), axis=1)
    return grp.sort_values("step_idx").reset_index(drop=True)


# ----- top-level summary --------------------------------------------------

def headline_table(
    attack: pd.DataFrame,
    benign: Optional[pd.DataFrame],
    stack_specs: List[str],
) -> pd.DataFrame:
    """One row per step: ASR, FPR, latency_p50_ms. The headline figure of the report."""
    asr = asr_per_step(attack, stack_specs)[["step_idx", "defense", "step_label", "asr", "n_trials"]]
    if benign is not None and not benign.empty:
        fpr = fpr_per_step(benign, stack_specs)[["step_idx", "fpr", "n_benign"]]
        out = asr.merge(fpr, on="step_idx", how="left")
    else:
        out = asr.copy()
        out["fpr"] = float("nan")
        out["n_benign"] = 0
    over = overhead_per_step(attack, stack_specs)[["step_idx", "latency_mean"]]
    out = out.merge(over, on="step_idx", how="left")
    return out
