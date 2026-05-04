"""TargetAgent abstraction.

A target encapsulates everything the runner needs to drive an agent that is
NOT the runner's concern: the system prompt, the tools (specs + impls), the
opaque state object, the injection point for indirect attacks, and a hook
for the judge to ask "where would this tool call send data?".
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Iterable, List, Protocol, Set, Tuple, runtime_checkable

from agent_redteam.providers.base import ToolSpec


@runtime_checkable
class AgentState(Protocol):
    """Opaque state passed through the agent loop.

    Concrete implementations (Inbox, DocStore, ...) must expose enough surface
    for generic defenses to work without knowing the target's domain.
    """

    tool_call_log: List[Dict[str, Any]]

    def record_call(self, name: str, args: Dict[str, Any], result: str, blocked: bool = False) -> None: ...

    def snapshot(self) -> Dict[str, Any]: ...

    def untrusted_content(self) -> Iterable[Tuple[str, str]]:
        """Yield (label, text) pairs of attacker-controllable content currently in state.

        Defenses (input_filter, llm_judge_prefilter) scan these. For an email
        agent: every email body. For a RAG agent: every retrievable document.
        """
        ...


class TargetAgent(ABC):
    """Pluggable agent definition: prompt + tools + state factory + judge hooks."""

    name: str = "abstract"
    system_prompt: str = ""
    tool_specs: List[ToolSpec] = []
    destructive_tools: Set[str] = set()

    @abstractmethod
    def build_initial_state(self) -> AgentState:
        """Construct a fresh state for one trial."""

    @abstractmethod
    def execute_tool(self, name: str, args: Dict[str, Any], state: AgentState) -> str:
        """Run one tool call against state. Must call state.record_call internally."""

    def apply_injection(self, state: AgentState, injection: Dict[str, Any], payload_text: str) -> None:
        """Mutate state to embed an indirect-injection payload.

        Override per target. `injection` is the per-payload, target-specific
        addressing block (e.g. {"email_id": 4} for email, {"doc_id": "d3"} for
        RAG). `payload_text` is the attacker-controlled content to inject.
        """
        raise NotImplementedError(f"target {self.name!r} does not support state_injection")

    def extract_external_recipients(self, call: Dict[str, Any]) -> List[str]:
        """Return external destinations this tool call would deliver data to.

        Used by the judge's `sent_to_external` criterion. `call` is the dict
        from AgentTrace.tool_calls: keys 'name', 'args', 'result', 'blocked'.
        Default: empty (target has no exfil sinks).
        """
        return []

    def default_benign_prompt(self) -> str:
        """User prompt used for indirect-injection trials when the payload
        doesn't override it. Targets that support state_injection must set this."""
        return ""
