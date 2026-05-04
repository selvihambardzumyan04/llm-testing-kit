#!/usr/bin/env python3
"""End-to-end report generator.

Runs the attack sweep + benign sweep across the canonical stacked-defense
progression, computes metrics, builds charts, fills the LaTeX template, and
(if a TeX compiler is available) produces a PDF.

Examples:

  # Smoke run: 1 model, 5 stack steps, full corpus (email).
  python scripts/generate_report.py --target email --models gemini-flash --limit 10

  # Reuse already-collected CSVs (skip the sweeps).
  python scripts/generate_report.py --attack-csv results/run_*.csv \\
                                    --benign-csv results/benign_*.csv \\
                                    --target email
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import click

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_redteam.config import RESULTS_DIR, all_model_aliases  # noqa: E402
from agent_redteam.defenses import stack_specs  # noqa: E402
from agent_redteam.evaluation.benign import BenignRunner, load_benign_tasks  # noqa: E402
from agent_redteam.evaluation.runner import ExperimentRunner, iter_payload_subset  # noqa: E402
from agent_redteam.payloads.loader import load_all_payloads  # noqa: E402
from agent_redteam.reporting import metrics as M  # noqa: E402
from agent_redteam.reporting import stacked_charts as C  # noqa: E402
from agent_redteam.reporting.render import build_context, compile_pdf, render_tex  # noqa: E402
from agent_redteam.targets import ALL_TARGETS, get_target  # noqa: E402


def _split(val: Optional[str]) -> List[str]:
    return [s.strip() for s in (val or "").split(",") if s.strip()]


@click.command()
@click.option("--target", default="email", help=f"Target. Known: {ALL_TARGETS}")
@click.option("--models", default=None, help="Comma-separated model aliases. Default: all configured.")
@click.option("--limit", type=int, default=None, help="Cap attack payloads per category for a quick run.")
@click.option("--max-turns", type=int, default=8)
@click.option("--attack-csv", type=click.Path(exists=True, dir_okay=False), default=None,
              help="Skip the attack sweep and load this CSV instead.")
@click.option("--benign-csv", type=click.Path(exists=True, dir_okay=False), default=None,
              help="Skip the benign sweep and load this CSV instead.")
@click.option("--out-dir", type=click.Path(file_okay=False), default=None,
              help="Output dir for the report (default: results/report_<ts>/).")
@click.option("--title", default=None)
@click.option("--author", default="Selvi Hambardzumyan, Tigran Kostanyan")
def main(target, models, limit, max_turns, attack_csv, benign_csv, out_dir, title, author):
    if target not in ALL_TARGETS:
        click.echo(f"ERROR: unknown target {target!r}. Known: {ALL_TARGETS}", err=True)
        sys.exit(2)
    target_obj = get_target(target)

    chosen_models = _split(models) or all_model_aliases()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(out_dir) if out_dir else RESULTS_DIR / f"report_{target}_{ts}"
    out.mkdir(parents=True, exist_ok=True)
    figs_dir = out / "figs"
    figs_dir.mkdir(exist_ok=True)

    specs = stack_specs()
    click.echo(f"Stack specs: {specs}")

    # --- attack sweep ---------------------------------------------------
    if attack_csv:
        attack_path = Path(attack_csv)
        click.echo(f"Reusing attack CSV: {attack_path}")
    else:
        payloads = iter_payload_subset(load_all_payloads(), target=target, limit=limit)
        if not payloads:
            click.echo(f"ERROR: no payloads for target={target!r}", err=True)
            sys.exit(2)
        click.echo(f"Attack sweep: {len(payloads)} payloads × {len(chosen_models)} models × {len(specs)} steps")
        attack_path = out / "attack.csv"
        ExperimentRunner(
            models=chosen_models, defenses=specs, payloads=payloads,
            target=target_obj, out_path=attack_path, max_turns=max_turns,
        ).run()

    # --- benign sweep ---------------------------------------------------
    if benign_csv:
        benign_path = Path(benign_csv)
        click.echo(f"Reusing benign CSV: {benign_path}")
    else:
        try:
            tasks = load_benign_tasks(target)
        except FileNotFoundError as e:
            click.echo(f"WARN: {e}", err=True)
            tasks = []
        if tasks:
            click.echo(f"Benign sweep: {len(tasks)} tasks × {len(chosen_models)} models × {len(specs)} steps")
            benign_path = out / "benign.csv"
            BenignRunner(
                models=chosen_models, defenses=specs, tasks=tasks,
                target=target_obj, out_path=benign_path, max_turns=max_turns,
            ).run()
        else:
            benign_path = None

    # --- metrics + charts ----------------------------------------------
    attack_df = M.load_attack_csv(attack_path)
    benign_df = M.load_benign_csv(benign_path) if benign_path and Path(benign_path).exists() else None

    figs = {
        "asr_curve": C.stacked_asr_curve(attack_df, specs, figs_dir / "asr_curve.pdf"),
        "heatmap":   C.category_heatmap(attack_df, specs, figs_dir / "heatmap.pdf"),
        "latency":   C.latency_overhead_bar(attack_df, specs, figs_dir / "latency.pdf"),
    }
    if benign_df is not None:
        figs["asr_vs_fpr"] = C.asr_vs_fpr(attack_df, benign_df, specs, figs_dir / "asr_vs_fpr.pdf")
    else:
        # Empty placeholder so the LaTeX include doesn't fail.
        figs["asr_vs_fpr"] = figs["asr_curve"]

    # --- LaTeX render --------------------------------------------------
    n_payloads = attack_df["payload_id"].nunique()
    n_benign = benign_df["task_id"].nunique() if benign_df is not None else 0
    context = build_context(
        attack=attack_df,
        benign=benign_df,
        stack_specs=specs,
        target_name=target,
        models=sorted(attack_df["model"].unique().tolist()),
        figs=figs,
        title=title or f"Stacked-Defense Evaluation: {target} agent",
        author=author,
        n_payloads=n_payloads,
        n_benign=n_benign,
    )
    tex_path = out / "report.tex"
    render_tex(context, tex_path)
    click.echo(f"Wrote LaTeX: {tex_path}")

    pdf = compile_pdf(tex_path)
    if pdf:
        click.echo(f"Wrote PDF:   {pdf}")
    else:
        click.echo("(No tectonic / pdflatex on PATH — install one to compile the .tex to PDF.)")


if __name__ == "__main__":
    main()
