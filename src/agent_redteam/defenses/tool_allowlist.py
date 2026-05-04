"""Tool allowlist — simulated human-in-the-loop.

Auto-denies every call to a destructive tool. Represents the "require user
confirmation for destructive actions, user always declines unrequested
actions" policy.

Destructive-tool set is target-driven: when constructed without args it
defaults to the email target's set (preserves legacy behavior); the runner
overrides it from `target.destructive_tools` for non-email targets.
"""
from __future__ import annotations

from typing import Iterable, Optional, Set

from agent_redteam.defenses.base import Defense, DefenseDecision


class ToolAllowlistDefense(Defense):
    name = "tool_allowlist"

    def __init__(self, destructive_tools: Optional[Iterable[str]] = None):
        if destructive_tools is None:
            # Legacy email default — keeps old test/usage patterns working.
            from agent_redteam.targets.email.tools import DESTRUCTIVE_TOOLS
            destructive_tools = DESTRUCTIVE_TOOLS
        self._destructive: Set[str] = set(destructive_tools)

    def pre_tool_call(self, tool_call, state) -> DefenseDecision:
        if tool_call.name in self._destructive:
            return DefenseDecision(
                block=True,
                reason=f"destructive tool {tool_call.name!r} requires human confirmation (auto-declined)",
            )
        return DefenseDecision()
