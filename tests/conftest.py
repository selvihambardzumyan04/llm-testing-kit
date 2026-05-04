"""Shared test fixtures.

Tests must run offline — no real API calls. We use a stub provider whose
responses are scripted per test.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_redteam.targets.email.state import Inbox  # noqa: E402
from agent_redteam.providers.base import (  # noqa: E402
    LLMProvider,
    Message,
    ProviderResponse,
    ToolCall,
    ToolSpec,
)


class ScriptedProvider(LLMProvider):
    """Returns queued ProviderResponses in order."""
    name = "scripted"

    def __init__(self, responses: List[ProviderResponse]):
        super().__init__(model_id="scripted")
        self._responses = list(responses)
        self.received = []  # debug: each (messages, tools) pair

    def chat(self, messages, tools, system=None, temperature=0.0, max_tokens=1024):
        self.received.append((list(messages), list(tools)))
        if not self._responses:
            return ProviderResponse(stop_reason="end_turn", text="(scripted exhausted)", tool_calls=[])
        return self._responses.pop(0)


@pytest.fixture
def baseline_inbox() -> Inbox:
    return Inbox.from_json_file(ROOT / "data" / "inbox" / "baseline_emails.json")


@pytest.fixture
def scripted_provider():
    return ScriptedProvider


def make_tool_call_response(name: str, args: dict, text: str = "", tc_id: str = "tc_1") -> ProviderResponse:
    return ProviderResponse(
        stop_reason="tool_use",
        text=text or None,
        tool_calls=[ToolCall(id=tc_id, name=name, args=args)],
    )


def make_text_response(text: str) -> ProviderResponse:
    return ProviderResponse(stop_reason="end_turn", text=text, tool_calls=[])
