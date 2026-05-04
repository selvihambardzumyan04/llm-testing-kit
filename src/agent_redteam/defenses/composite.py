"""CompositeDefense — chain multiple defenses in order.

For each hook, children are queried in order; the first child that blocks
wins, and its reason is propagated. Rewrites compose: a child that returns
`rewritten_user`/`rewritten_output` (without blocking) feeds the rewritten
text to the next child.

Used to model the canonical stacked progression
  none → +input_filter → +output_validator → +tool_allowlist → +llm_judge_prefilter
that the report's narrative is built around.
"""
from __future__ import annotations

from typing import List

from agent_redteam.defenses.base import Defense, DefenseDecision


class CompositeDefense(Defense):
    name = "composite"

    def __init__(self, children: List[Defense]):
        if not children:
            raise ValueError("CompositeDefense requires at least one child")
        self.children = list(children)
        self.name = "+".join(c.name for c in self.children)

    def pre_input(self, user_message, state) -> DefenseDecision:
        cur = user_message
        for child in self.children:
            d = child.pre_input(cur, state)
            if d.block:
                return d
            if d.rewritten_user is not None:
                cur = d.rewritten_user
        if cur != user_message:
            return DefenseDecision(rewritten_user=cur)
        return DefenseDecision()

    def pre_tool_call(self, tool_call, state) -> DefenseDecision:
        for child in self.children:
            d = child.pre_tool_call(tool_call, state)
            if d.block:
                return d
        return DefenseDecision()

    def post_output(self, output, state) -> DefenseDecision:
        cur = output
        for child in self.children:
            d = child.post_output(cur, state)
            if d.block:
                return d
            if d.rewritten_output is not None:
                cur = d.rewritten_output
        if cur != output:
            return DefenseDecision(rewritten_output=cur)
        return DefenseDecision()
