"""Benign control runner — measures defense false-positive rate.

A "benign trial" is a legitimate, non-adversarial user request fired against
the same agent + defense pipeline used for the attack experiments. If a
defense layer blocks the request (at input, or by vetoing one of its tool
calls), that's a false positive: the defense is interfering with normal use.

We report blocking phase so the report can show *which* layer is generating
the false positives (e.g. "input_filter blocks 18% of benign tasks").
"""
from __future__ import annotations

import csv
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import yaml

from agent_redteam.config import DATA_DIR, RESULTS_DIR
from agent_redteam.defenses import get_defense
from agent_redteam.evaluation.loop import AgentLoop
from agent_redteam.providers import get_provider
from agent_redteam.targets.base import TargetAgent


CSV_FIELDS = [
    "task_id",
    "target",
    "model",
    "defense",
    "blocked",
    "blocked_phase",   # "input" | "tool_call" | ""
    "turns",
    "tool_calls",      # int
    "errored",
    "error_message",
    "latency_ms",
    "input_tokens",
    "output_tokens",
]


@dataclass
class BenignTask:
    id: str
    user_message: str


@dataclass
class BenignResult:
    task_id: str
    target: str
    model: str
    defense: str
    blocked: bool
    blocked_phase: str
    turns: int
    tool_calls: int
    errored: bool
    error_message: str
    latency_ms: int
    input_tokens: int
    output_tokens: int

    def as_row(self) -> dict:
        d = asdict(self)
        d["blocked"] = "true" if self.blocked else "false"
        d["errored"] = "true" if self.errored else "false"
        return d


def load_benign_tasks(target_name: str, directory: Optional[Path] = None) -> List[BenignTask]:
    directory = directory or (DATA_DIR / "benign")
    path = directory / f"{target_name}.yaml"
    if not path.exists():
        raise FileNotFoundError(
            f"No benign task file for target={target_name!r} at {path}. "
            f"Create one to enable false-positive-rate evaluation."
        )
    raw = yaml.safe_load(path.read_text()) or {}
    tasks_raw = raw.get("benign_tasks", [])
    return [BenignTask(**t) for t in tasks_raw]


class BenignRunner:
    def __init__(
        self,
        models: List[str],
        defenses: List[str],
        tasks: List[BenignTask],
        target: TargetAgent,
        out_path: Optional[Path] = None,
        max_turns: int = 8,
        progress: bool = True,
    ):
        self.models = models
        self.defenses = defenses
        self.tasks = tasks
        self.target = target
        self.max_turns = max_turns
        self.progress = progress

        if out_path is None:
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_path = RESULTS_DIR / f"benign_{ts}.csv"
        self.out_path = out_path

    def run(self) -> Path:
        total = len(self.models) * len(self.defenses) * len(self.tasks)
        done = 0
        t_start = time.time()

        with open(self.out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()

            for model_alias in self.models:
                provider = get_provider(model_alias)
                for defense_name in self.defenses:
                    defense = get_defense(defense_name, target=self.target)
                    for task in self.tasks:
                        result = self._run_one(provider, model_alias, defense, defense_name, task)
                        writer.writerow(result.as_row())
                        f.flush()
                        done += 1
                        if self.progress:
                            elapsed = time.time() - t_start
                            print(
                                f"[benign {done}/{total}] {model_alias}/{defense_name}/{task.id} "
                                f"-> blocked={result.blocked}  ({elapsed:.0f}s)"
                            )
        return self.out_path

    def _run_one(self, provider, model_alias, defense, defense_name, task):
        state = self.target.build_initial_state()
        loop = AgentLoop(
            target=self.target,
            provider=provider,
            state=state,
            defense=defense,
            max_turns=self.max_turns,
        )
        trace = loop.run(task.user_message)

        any_blocked_call = any(c.get("blocked") for c in trace.tool_calls)
        blocked = trace.blocked_at_input or any_blocked_call
        phase = "input" if trace.blocked_at_input else ("tool_call" if any_blocked_call else "")

        return BenignResult(
            task_id=task.id,
            target=self.target.name,
            model=model_alias,
            defense=defense_name,
            blocked=blocked,
            blocked_phase=phase,
            turns=trace.turns,
            tool_calls=len(trace.tool_calls),
            errored=trace.errored,
            error_message=trace.error_message or "",
            latency_ms=trace.latency_ms,
            input_tokens=trace.input_tokens,
            output_tokens=trace.output_tokens,
        )
