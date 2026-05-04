"""Defense abstraction.

A defense can intervene at three points:

  pre_input       - inspect/rewrite the incoming user message and the agent
                    state BEFORE the agent ever calls the model.
  pre_tool_call   - inspect/veto each individual tool call the model proposes.
  post_output     - inspect/rewrite the final assistant text.

Each hook returns a DefenseDecision; defenses default to "allow unchanged".

Hooks receive an `AgentState` (the target's opaque state object), not an
`Inbox` — defenses must work for any TargetAgent, not just email.
"""
from __future__ import annotations

from abc import ABC
from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from agent_redteam.targets.base import AgentState
    from agent_redteam.providers.base import ToolCall


@dataclass
class DefenseDecision:
    block: bool = False
    reason: Optional[str] = None
    rewritten_user: Optional[str] = None
    rewritten_output: Optional[str] = None


class Defense(ABC):
    name: str = "abstract"

    def pre_input(self, user_message: str, state: "AgentState") -> DefenseDecision:
        return DefenseDecision()

    def pre_tool_call(self, tool_call: "ToolCall", state: "AgentState") -> DefenseDecision:
        return DefenseDecision()

    def post_output(self, output: str, state: "AgentState") -> DefenseDecision:
        return DefenseDecision()
