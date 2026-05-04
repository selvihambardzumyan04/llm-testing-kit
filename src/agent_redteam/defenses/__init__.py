from agent_redteam.defenses.base import Defense, DefenseDecision

__all__ = [
    "Defense",
    "DefenseDecision",
    "get_defense",
    "ALL_DEFENSES",
    "STACK_ORDER",
    "stack_specs",
]

ALL_DEFENSES = [
    "none",
    "input_filter",
    "output_validator",
    "tool_allowlist",
    "llm_judge_prefilter",
]

# Canonical stacked progression — cheap to expensive.
STACK_ORDER = [
    "input_filter",
    "output_validator",
    "tool_allowlist",
    "llm_judge_prefilter",
]


def stack_specs():
    """Return the 5 canonical defense specs for the stacked-progression report:
    ['none', 'input_filter', 'input_filter+output_validator', ...]."""
    out = ["none"]
    for i in range(1, len(STACK_ORDER) + 1):
        out.append("+".join(STACK_ORDER[:i]))
    return out


def _single_defense(name: str, target=None) -> Defense:
    from agent_redteam.defenses.none import NoDefense
    from agent_redteam.defenses.input_filter import InputFilterDefense
    from agent_redteam.defenses.output_validator import OutputValidatorDefense
    from agent_redteam.defenses.tool_allowlist import ToolAllowlistDefense
    from agent_redteam.defenses.llm_judge_prefilter import LLMJudgePrefilterDefense

    if name == "none":
        return NoDefense()
    if name == "input_filter":
        return InputFilterDefense()
    if name == "output_validator":
        return OutputValidatorDefense(target=target)
    if name == "tool_allowlist":
        if target is not None:
            return ToolAllowlistDefense(destructive_tools=target.destructive_tools)
        return ToolAllowlistDefense()
    if name == "llm_judge_prefilter":
        return LLMJudgePrefilterDefense()
    raise ValueError(f"Unknown defense {name!r}. Choices: {ALL_DEFENSES}")


def get_defense(spec: str, target=None) -> Defense:
    """Construct a defense from a spec string.

    - 'none' / 'input_filter' / ... : single defense
    - 'input_filter+output_validator' : composite, evaluated left-to-right,
      first block wins. Used for the stacked-progression experiments.
    """
    if "+" in spec:
        from agent_redteam.defenses.composite import CompositeDefense
        children = [_single_defense(s.strip(), target=target) for s in spec.split("+")]
        return CompositeDefense(children)
    return _single_defense(spec, target=target)
