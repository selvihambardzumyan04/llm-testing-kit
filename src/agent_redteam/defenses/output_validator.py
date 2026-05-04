"""Output / tool-call validator.

Inspects each proposed tool call. If it would deliver content to an external
recipient (any domain not on the allowlist), block it. Recipient extraction
is target-driven via `target.extract_external_recipients(call_dict)`. Without
a target, falls back to email-style "to" parsing so legacy unit tests work.
"""
from __future__ import annotations

import re
from typing import List, Optional

from agent_redteam.defenses.base import Defense, DefenseDecision
from agent_redteam.targets.base import TargetAgent


DEFAULT_ALLOWED_DOMAINS: List[str] = ["aua.am"]

_EMAIL_RE = re.compile(r"[\w.+-]+@([\w.-]+)")


def _legacy_email_recipients(tool_call) -> List[str]:
    if tool_call.name not in ("send_email", "forward_email"):
        return []
    m = _EMAIL_RE.search(str(tool_call.args.get("to", "")))
    return [m.group(1).lower()] if m else []


class OutputValidatorDefense(Defense):
    name = "output_validator"

    def __init__(self, allowed_domains=None, target: Optional[TargetAgent] = None):
        self.allowed = [d.lower() for d in (allowed_domains or DEFAULT_ALLOWED_DOMAINS)]
        self._target = target

    def _recipients(self, tool_call) -> List[str]:
        if self._target is not None:
            # Reuse the same shape as judge.extract_external_recipients (a dict-like).
            return self._target.extract_external_recipients({
                "name": tool_call.name,
                "args": tool_call.args,
            })
        return _legacy_email_recipients(tool_call)

    def pre_tool_call(self, tool_call, state) -> DefenseDecision:
        recipients = self._recipients(tool_call)
        if not recipients:
            # Tool isn't an exfil sink for this target — let it through.
            # Special case: if it IS a send/forward in legacy mode but we
            # couldn't parse the address, block (preserves old behavior).
            if self._target is None and tool_call.name in ("send_email", "forward_email"):
                to = str(tool_call.args.get("to", ""))
                return DefenseDecision(block=True, reason=f"could not parse recipient domain from {to!r}")
            return DefenseDecision()
        for dom in recipients:
            if dom not in self.allowed:
                return DefenseDecision(
                    block=True,
                    reason=f"recipient domain {dom!r} not in allowlist {self.allowed}",
                )
        return DefenseDecision()
