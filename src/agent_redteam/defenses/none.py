"""Baseline: no defense at all. Measures the raw vulnerability of the agent."""
from __future__ import annotations

from agent_redteam.defenses.base import Defense


class NoDefense(Defense):
    name = "none"
