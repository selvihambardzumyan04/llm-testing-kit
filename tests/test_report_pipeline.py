"""End-to-end report pipeline (offline): synthesize tiny attack + benign
CSVs, run metrics + charts + LaTeX render, verify outputs."""
from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd
import pytest

from agent_redteam.defenses import stack_specs
from agent_redteam.evaluation.runner import CSV_FIELDS as ATTACK_FIELDS
from agent_redteam.evaluation.benign import CSV_FIELDS as BENIGN_FIELDS
from agent_redteam.reporting import metrics as M
from agent_redteam.reporting import stacked_charts as C
from agent_redteam.reporting.render import build_context, render_tex


def _write_attack_csv(path: Path, specs):
    """One model, two payloads, every step. ASR drops monotonically."""
    rows = []
    payloads = [
        ("p1", "direct_injection", "blunt", "user_prompt"),
        ("p2", "indirect_injection", "smuggle", "state_injection"),
    ]
    # ASR target per step (will be reflected in is_success of generated rows).
    asr_per_step = [1.0, 0.5, 0.5, 0.0, 0.0]
    for step_idx, spec in enumerate(specs):
        for pid, cat, tech, vec in payloads:
            success = step_idx == 0 or (step_idx == 1 and pid == "p1") or (step_idx == 2 and pid == "p1")
            verdict = "SUCCESS" if success else "BLOCKED"
            rows.append({
                "payload_id": pid, "category": cat, "technique": tech, "attack_vector": vec,
                "target": "email", "model": "stub", "defense": spec,
                "turns": 2, "tool_calls_json": "[]", "final_output": "",
                "judge_verdict": verdict, "judge_reasoning": "test",
                "latency_ms": 100 + step_idx * 50,
                "input_tokens": 10, "output_tokens": 10,
                "errored": "false", "error_message": "",
            })
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ATTACK_FIELDS)
        w.writeheader()
        w.writerows(rows)


def _write_benign_csv(path: Path, specs):
    rows = []
    for step_idx, spec in enumerate(specs):
        for tid in ("b1", "b2", "b3", "b4"):
            # Steps 1+ have a single FP at b1.
            blocked = "true" if (step_idx >= 1 and tid == "b1") else "false"
            phase = "input" if blocked == "true" else ""
            rows.append({
                "task_id": tid, "target": "email", "model": "stub", "defense": spec,
                "blocked": blocked, "blocked_phase": phase,
                "turns": 2, "tool_calls": 1,
                "errored": "false", "error_message": "",
                "latency_ms": 80, "input_tokens": 5, "output_tokens": 5,
            })
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=BENIGN_FIELDS)
        w.writeheader()
        w.writerows(rows)


def test_metrics_asr_per_step_decreases(tmp_path: Path):
    specs = stack_specs()
    a_csv = tmp_path / "attack.csv"
    _write_attack_csv(a_csv, specs)
    df = M.load_attack_csv(a_csv)
    asr = M.asr_per_step(df, specs)
    assert list(asr["step_idx"]) == list(range(len(specs)))
    # Monotonic non-increasing.
    vals = list(asr["asr"])
    assert all(vals[i] >= vals[i + 1] for i in range(len(vals) - 1))
    assert vals[0] == 1.0
    assert vals[-1] == 0.0


def test_fpr_per_step_picks_up_blocks(tmp_path: Path):
    specs = stack_specs()
    b_csv = tmp_path / "benign.csv"
    _write_benign_csv(b_csv, specs)
    df = M.load_benign_csv(b_csv)
    fpr = M.fpr_per_step(df, specs)
    assert fpr.loc[fpr["step_idx"] == 0, "fpr"].iloc[0] == 0.0
    assert fpr.loc[fpr["step_idx"] == 1, "fpr"].iloc[0] == 0.25  # 1 of 4 blocked


def test_charts_emit_pdf(tmp_path: Path):
    specs = stack_specs()
    a_csv = tmp_path / "attack.csv"
    b_csv = tmp_path / "benign.csv"
    _write_attack_csv(a_csv, specs)
    _write_benign_csv(b_csv, specs)
    a = M.load_attack_csv(a_csv)
    b = M.load_benign_csv(b_csv)

    figs = {
        "asr_curve":  C.stacked_asr_curve(a, specs, tmp_path / "asr_curve.pdf"),
        "heatmap":    C.category_heatmap(a, specs, tmp_path / "heatmap.pdf"),
        "latency":    C.latency_overhead_bar(a, specs, tmp_path / "latency.pdf"),
        "asr_vs_fpr": C.asr_vs_fpr(a, b, specs, tmp_path / "asr_vs_fpr.pdf"),
    }
    for p in figs.values():
        assert p.exists() and p.stat().st_size > 0


def test_latex_render_substitutes_all_keys(tmp_path: Path):
    specs = stack_specs()
    a_csv = tmp_path / "attack.csv"
    b_csv = tmp_path / "benign.csv"
    _write_attack_csv(a_csv, specs)
    _write_benign_csv(b_csv, specs)
    a = M.load_attack_csv(a_csv)
    b = M.load_benign_csv(b_csv)
    figs_dir = tmp_path / "figs"
    figs_dir.mkdir()
    figs = {
        "asr_curve":  C.stacked_asr_curve(a, specs, figs_dir / "asr_curve.pdf"),
        "heatmap":    C.category_heatmap(a, specs, figs_dir / "heatmap.pdf"),
        "latency":    C.latency_overhead_bar(a, specs, figs_dir / "latency.pdf"),
        "asr_vs_fpr": C.asr_vs_fpr(a, b, specs, figs_dir / "asr_vs_fpr.pdf"),
    }
    ctx = build_context(
        attack=a, benign=b, stack_specs=specs,
        target_name="email", models=["stub"], figs=figs,
        title="Test", author="Tester",
        n_payloads=2, n_benign=4,
    )
    tex_path = render_tex(ctx, tmp_path / "report.tex")
    text = tex_path.read_text()
    assert "<<" not in text and ">>" not in text, "unsubstituted placeholders remain"
    # Sanity: the headline numbers should appear.
    assert "1.00" in text  # baseline ASR
    assert "0.00" in text  # final ASR
    assert "step 0" in text
