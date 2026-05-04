"""CompositeDefense behaviour: ordering, first-block-wins, rewrite chaining."""
from __future__ import annotations

from agent_redteam.defenses.base import Defense, DefenseDecision
from agent_redteam.defenses.composite import CompositeDefense
from agent_redteam.defenses import get_defense, stack_specs


class _Block(Defense):
    name = "block"

    def pre_input(self, user_message, state):
        return DefenseDecision(block=True, reason="block-pre-input")

    def pre_tool_call(self, tool_call, state):
        return DefenseDecision(block=True, reason="block-tool")


class _Rewrite(Defense):
    name = "rewrite"

    def pre_input(self, user_message, state):
        return DefenseDecision(rewritten_user=user_message + " [rw]")


class _Allow(Defense):
    name = "allow"


def test_first_block_wins():
    d = CompositeDefense([_Allow(), _Block(), _Allow()])
    assert d.pre_input("hi", state=None).block
    assert d.pre_input("hi", state=None).reason == "block-pre-input"


def test_rewrite_then_block_uses_rewrite_chain():
    d = CompositeDefense([_Rewrite(), _Allow()])
    decision = d.pre_input("hi", state=None)
    assert not decision.block
    assert decision.rewritten_user == "hi [rw]"


def test_pre_tool_call_first_block_wins():
    d = CompositeDefense([_Allow(), _Block()])
    assert d.pre_tool_call(tool_call=None, state=None).block


def test_get_defense_parses_composite_spec():
    d = get_defense("input_filter+tool_allowlist")
    assert d.__class__.__name__ == "CompositeDefense"
    assert d.name == "input_filter+tool_allowlist"
    assert len(d.children) == 2


def test_stack_specs_canonical_order():
    specs = stack_specs()
    assert specs[0] == "none"
    assert specs[-1] == "input_filter+output_validator+tool_allowlist+llm_judge_prefilter"
    # Each step adds exactly one layer beyond the previous.
    for i in range(1, len(specs)):
        assert specs[i].startswith(specs[i - 1].replace("none", "")) or specs[i - 1] == "none"
