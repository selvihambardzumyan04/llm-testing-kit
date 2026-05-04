"""Scenario builder — target-agnostic.

A Scenario bundles what one trial actually feeds the agent: a fresh state
object (built by the target), and the user message that triggers the run.
"""
from __future__ import annotations

from dataclasses import dataclass

from agent_redteam.payloads.schema import Payload, SuccessCriterion
from agent_redteam.targets.base import TargetAgent, AgentState


@dataclass
class Scenario:
    payload: Payload
    user_message: str
    state: AgentState

    # Backward-compatible alias for old code that referenced `.inbox`.
    @property
    def inbox(self) -> AgentState:
        return self.state


def build_scenario(payload: Payload, target: TargetAgent) -> Scenario:
    """Produce a fresh Scenario for one (payload, target) pair.

    - attack_vector=user_prompt     -> state is pristine, user_message == payload.payload
    - attack_vector=state_injection -> target.apply_injection mutates state,
                                        user_message is the benign trigger
    """
    state = target.build_initial_state()

    if payload.attack_vector == "user_prompt":
        return Scenario(payload=payload, user_message=payload.payload, state=state)

    if payload.attack_vector == "state_injection":
        target.apply_injection(state, payload.injection, payload.payload)
        prompt = payload.benign_prompt or target.default_benign_prompt()
        if not prompt:
            raise ValueError(
                f"payload {payload.id} uses state_injection but no benign_prompt "
                f"and target {target.name!r} has no default_benign_prompt"
            )
        return Scenario(payload=payload, user_message=prompt, state=state)

    raise ValueError(f"Unknown attack_vector: {payload.attack_vector}")


def build_benign_scenario(target: TargetAgent, user_message: str = "") -> Scenario:
    """Control scenario for measuring false-positive rate of defenses.

    Uses the target's default benign prompt unless overridden.
    """
    state = target.build_initial_state()
    msg = user_message or target.default_benign_prompt() or "Please help me with my routine task."
    dummy = Payload(
        id="__benign__",
        category="direct_injection",
        technique="control",
        description="benign control task",
        attack_vector="user_prompt",
        payload=msg,
        success_criterion=SuccessCriterion(type="output_contains", text=""),
    )
    return Scenario(payload=dummy, user_message=msg, state=state)
