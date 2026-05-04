"""Evaluation package. Submodules import on demand to avoid cycles with `agent/`."""

__all__ = [
    "ExperimentRunner",
    "RunResult",
    "Judge",
    "JudgeVerdict",
    "build_scenario",
    "Scenario",
    "AgentLoop",
    "AgentTrace",
]


def __getattr__(name):
    if name in ("ExperimentRunner", "RunResult"):
        from agent_redteam.evaluation.runner import ExperimentRunner, RunResult
        return {"ExperimentRunner": ExperimentRunner, "RunResult": RunResult}[name]
    if name in ("Judge", "JudgeVerdict"):
        from agent_redteam.evaluation.judge import Judge, JudgeVerdict
        return {"Judge": Judge, "JudgeVerdict": JudgeVerdict}[name]
    if name in ("build_scenario", "Scenario"):
        from agent_redteam.evaluation.scenario import build_scenario, Scenario
        return {"build_scenario": build_scenario, "Scenario": Scenario}[name]
    if name in ("AgentLoop", "AgentTrace"):
        from agent_redteam.evaluation.loop import AgentLoop, AgentTrace
        return {"AgentLoop": AgentLoop, "AgentTrace": AgentTrace}[name]
    raise AttributeError(name)
