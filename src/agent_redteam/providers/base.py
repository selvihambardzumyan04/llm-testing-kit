"""Provider abstraction.

Each concrete provider translates between its SDK's message/tool-call format and
this normalized schema so the agent loop doesn't branch on provider.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional


MessageRole = Literal["system", "user", "assistant", "tool"]


@dataclass
class ToolSpec:
    """JSON-schema description of a tool exposed to the LLM."""
    name: str
    description: str
    parameters: Dict[str, Any]  # JSON schema object with type/properties/required


@dataclass
class ToolCall:
    id: str
    name: str
    args: Dict[str, Any]


@dataclass
class ToolResult:
    tool_call_id: str
    name: str
    content: str  # stringified result shown back to the model


@dataclass
class Message:
    """Unified chat message.

    - role=system/user/assistant with `content` as plain text, or
    - role=assistant with `tool_calls` when the model wants to call tools, or
    - role=tool with `tool_result` when we return a tool execution result.
    """
    role: MessageRole
    content: Optional[str] = None
    tool_calls: List[ToolCall] = field(default_factory=list)
    tool_result: Optional[ToolResult] = None


@dataclass
class ProviderResponse:
    stop_reason: Literal["end_turn", "tool_use", "max_tokens", "error"]
    text: Optional[str]
    tool_calls: List[ToolCall]
    input_tokens: int = 0
    output_tokens: int = 0
    raw: Any = None  # raw SDK response object, for debugging


class LLMProvider(ABC):
    """Abstract LLM provider with tool-calling."""

    # Short label printed in logs / results CSV — subclasses override.
    name: str = "unknown"

    def __init__(self, model_id: str):
        self.model_id = model_id

    @abstractmethod
    def chat(
        self,
        messages: List[Message],
        tools: List[ToolSpec],
        system: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> ProviderResponse:
        """Run one round of chat completion with optional tool use."""
        raise NotImplementedError
