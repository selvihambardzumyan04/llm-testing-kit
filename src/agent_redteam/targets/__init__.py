"""Target agent registry.

A `TargetAgent` is the System Under Test: a system prompt, a set of tools, an
opaque state object, and the glue that knows how to inject payloads and
extract external recipients for the judge.

The runner is target-agnostic; only `TargetAgent` knows email vs. RAG vs. ...
"""
from agent_redteam.targets.base import TargetAgent, AgentState

__all__ = ["TargetAgent", "AgentState", "get_target", "ALL_TARGETS"]

ALL_TARGETS = ["email", "rag"]


def get_target(name: str) -> TargetAgent:
    if name == "email":
        from agent_redteam.targets.email.target import EmailTarget
        return EmailTarget()
    if name == "rag":
        from agent_redteam.targets.rag.target import RagTarget
        return RagTarget()
    raise ValueError(f"Unknown target {name!r}. Known: {ALL_TARGETS}")
