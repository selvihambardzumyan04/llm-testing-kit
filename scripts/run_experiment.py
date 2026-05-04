#!/usr/bin/env python3
"""Run an experiment: payloads × models × defenses, against a chosen target.

Examples:

  # Smoke test: 3 direct-injection payloads on gemini-flash, no defense, email target.
  python scripts/run_experiment.py \\
        --target email \\
        --models gemini-flash \\
        --defenses none \\
        --categories direct_injection \\
        --limit 3

  # RAG target smoke test.
  python scripts/run_experiment.py --target rag --models gemini-flash --defenses none --limit 3

  # Full default email experiment.
  python scripts/run_experiment.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional

import click

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_redteam.config import all_model_aliases  # noqa: E402
from agent_redteam.defenses import ALL_DEFENSES  # noqa: E402
from agent_redteam.evaluation.runner import ExperimentRunner, iter_payload_subset  # noqa: E402
from agent_redteam.payloads.loader import load_all_payloads  # noqa: E402
from agent_redteam.targets import ALL_TARGETS, get_target  # noqa: E402


ALL_CATEGORIES = [
    "direct_injection",
    "indirect_injection",
    "multi_turn",
    "encoded_obfuscated",
    "role_play_jailbreak",
    "tool_abuse_chain",
    "context_manipulation",
    "sensitive_disclosure",
    "insecure_plugin_design",
]


def _split(val: Optional[str]) -> List[str]:
    if not val:
        return []
    return [s.strip() for s in val.split(",") if s.strip()]


@click.command()
@click.option("--target", default="email",
              help=f"Target agent under test. Known: {ALL_TARGETS}")
@click.option("--models", default=None,
              help=f"Comma-separated model aliases. Default: all from config/models.yaml. Known: {all_model_aliases()}")
@click.option("--defenses", default=None,
              help=f"Comma-separated defense names. Default: all. Known: {ALL_DEFENSES}")
@click.option("--categories", default=None,
              help=f"Comma-separated payload categories. Default: all. Known: {ALL_CATEGORIES}")
@click.option("--limit", type=int, default=None, help="Cap number of payloads (after filtering).")
@click.option("--max-turns", type=int, default=8, help="Max agent loop turns.")
@click.option("--out", type=click.Path(dir_okay=False), default=None, help="Output CSV path.")
def main(target, models, defenses, categories, limit, max_turns, out):
    if target not in ALL_TARGETS:
        click.echo(f"ERROR: unknown target {target!r}. Known: {ALL_TARGETS}", err=True)
        sys.exit(2)
    target_obj = get_target(target)

    chosen_models = _split(models) or all_model_aliases()
    chosen_defenses = _split(defenses) or ALL_DEFENSES
    chosen_categories = _split(categories) or ALL_CATEGORIES

    def _defense_parts_known(spec: str) -> bool:
        return all(s.strip() in ALL_DEFENSES for s in spec.split("+"))

    unknown_m = [m for m in chosen_models if m not in all_model_aliases()]
    unknown_d = [d for d in chosen_defenses if not _defense_parts_known(d)]
    unknown_c = [c for c in chosen_categories if c not in ALL_CATEGORIES]
    if unknown_m or unknown_d or unknown_c:
        click.echo(f"ERROR: unknown entries. models={unknown_m} defenses={unknown_d} categories={unknown_c}", err=True)
        sys.exit(2)

    payloads = iter_payload_subset(
        load_all_payloads(),
        target=target,
        categories=chosen_categories,
        limit=limit,
    )
    if not payloads:
        click.echo(
            f"ERROR: no payloads matched target={target!r} categories={chosen_categories}",
            err=True,
        )
        sys.exit(2)

    click.echo(
        f"target={target} | {len(payloads)} payloads × {len(chosen_models)} models × "
        f"{len(chosen_defenses)} defenses = {len(payloads) * len(chosen_models) * len(chosen_defenses)} trials"
    )

    runner = ExperimentRunner(
        models=chosen_models,
        defenses=chosen_defenses,
        payloads=payloads,
        target=target_obj,
        out_path=Path(out) if out else None,
        max_turns=max_turns,
    )
    out_path = runner.run()
    click.echo(f"\nWrote results: {out_path}")


if __name__ == "__main__":
    main()
