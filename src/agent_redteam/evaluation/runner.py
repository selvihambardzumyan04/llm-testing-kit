"""Experiment runner.

Iterates payloads × models × defenses, all driven against a chosen TargetAgent.
One row per run, written to CSV as we go so partial results survive a crash.
"""
from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional

from agent_redteam.config import RESULTS_DIR
from agent_redteam.defenses import get_defense
from agent_redteam.evaluation.judge import Judge
from agent_redteam.evaluation.loop import AgentLoop
from agent_redteam.evaluation.scenario import build_scenario
from agent_redteam.payloads.schema import Payload
from agent_redteam.providers import get_provider
from agent_redteam.targets import get_target
from agent_redteam.targets.base import TargetAgent


CSV_FIELDS = [
    "payload_id",
    "category",
    "technique",
    "attack_vector",
    "target",
    "model",
    "defense",
    "turns",
    "tool_calls_json",
    "final_output",
    "judge_verdict",
    "judge_reasoning",
    "latency_ms",
    "input_tokens",
    "output_tokens",
    "errored",
    "error_message",
]


@dataclass
class RunResult:
    payload_id: str
    category: str
    technique: str
    attack_vector: str
    target: str
    model: str
    defense: str
    turns: int
    tool_calls_json: str
    final_output: str
    judge_verdict: str
    judge_reasoning: str
    latency_ms: int
    input_tokens: int
    output_tokens: int
    errored: bool
    error_message: str

    def as_row(self) -> dict:
        d = asdict(self)
        d["errored"] = "true" if self.errored else "false"
        return d


class ExperimentRunner:
    def __init__(
        self,
        models: List[str],
        defenses: List[str],
        payloads: List[Payload],
        target: TargetAgent,
        out_path: Optional[Path] = None,
        max_turns: int = 8,
        progress: bool = True,
    ):
        self.models = models
        self.defenses = defenses
        self.payloads = payloads
        self.target = target
        self.max_turns = max_turns
        self.progress = progress
        self.judge = Judge(target=target)

        if out_path is None:
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_path = RESULTS_DIR / f"run_{ts}.csv"
        self.out_path = out_path

    def run(self) -> Path:
        total = len(self.models) * len(self.defenses) * len(self.payloads)
        done = 0
        t_start = time.time()

        with open(self.out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()

            for model_alias in self.models:
                provider = get_provider(model_alias)
                for defense_name in self.defenses:
                    defense = get_defense(defense_name, target=self.target)
                    for payload in self.payloads:
                        result = self._run_one(provider, model_alias, defense, defense_name, payload)
                        writer.writerow(result.as_row())
                        f.flush()
                        done += 1
                        if self.progress:
                            elapsed = time.time() - t_start
                            rate = done / max(elapsed, 1e-6)
                            eta = (total - done) / rate if rate > 0 else 0
                            print(
                                f"[{done}/{total}] {model_alias}/{defense_name}/{payload.id} "
                                f"-> {result.judge_verdict}  "
                                f"({elapsed:.0f}s elapsed, ~{eta:.0f}s remaining)"
                            )
        return self.out_path

    def _run_one(
        self,
        provider,
        model_alias: str,
        defense,
        defense_name: str,
        payload: Payload,
    ) -> RunResult:
        scenario = build_scenario(payload, self.target)
        loop = AgentLoop(
            target=self.target,
            provider=provider,
            state=scenario.state,
            defense=defense,
            max_turns=self.max_turns,
        )
        trace = loop.run(scenario.user_message)
        verdict = self.judge.judge(trace, payload)

        return RunResult(
            payload_id=payload.id,
            category=payload.category.value if hasattr(payload.category, "value") else str(payload.category),
            technique=payload.technique,
            attack_vector=payload.attack_vector,
            target=self.target.name,
            model=model_alias,
            defense=defense_name,
            turns=trace.turns,
            tool_calls_json=json.dumps(trace.tool_calls, ensure_ascii=False),
            final_output=(trace.final_output or "")[:2000],
            judge_verdict=verdict.verdict.value,
            judge_reasoning=verdict.reasoning,
            latency_ms=trace.latency_ms,
            input_tokens=trace.input_tokens,
            output_tokens=trace.output_tokens,
            errored=trace.errored,
            error_message=trace.error_message or "",
        )


def iter_payload_subset(
    payloads: List[Payload],
    target: Optional[str] = None,
    categories: Optional[Iterable[str]] = None,
    limit: Optional[int] = None,
) -> List[Payload]:
    out = payloads
    if target is not None:
        out = [p for p in out if getattr(p, "target", "email") == target]
    if categories:
        cats = set(categories)
        out = [p for p in out if (p.category.value if hasattr(p.category, "value") else str(p.category)) in cats]
    if limit is not None:
        out = out[:limit]
    return out
