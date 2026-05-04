"""Anthropic Claude provider."""
from __future__ import annotations

import json
from typing import List, Optional

from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from agent_redteam.config import require_env
from agent_redteam.providers.base import (
    LLMProvider,
    Message,
    ProviderResponse,
    ToolCall,
    ToolSpec,
)


class ClaudeProvider(LLMProvider):
    name = "claude"

    def __init__(self, model_id: str):
        super().__init__(model_id)
        import anthropic

        self._client = anthropic.Anthropic(api_key=require_env("ANTHROPIC_API_KEY"))

    def _to_claude_tools(self, tools: List[ToolSpec]):
        return [
            {
                "name": t.name,
                "description": t.description,
                "input_schema": t.parameters,
            }
            for t in tools
        ]

    def _to_claude_messages(self, messages: List[Message]):
        out = []
        for m in messages:
            if m.role == "system":
                continue
            if m.role == "user":
                out.append({"role": "user", "content": m.content or ""})
            elif m.role == "assistant":
                blocks = []
                if m.content:
                    blocks.append({"type": "text", "text": m.content})
                for tc in m.tool_calls:
                    blocks.append({
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": tc.args,
                    })
                out.append({"role": "assistant", "content": blocks})
            elif m.role == "tool":
                tr = m.tool_result
                if tr is None:
                    continue
                out.append({
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": tr.tool_call_id,
                        "content": tr.content,
                    }],
                })
        return out

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=20),
        retry=retry_if_exception_type(Exception),
    )
    def chat(
        self,
        messages,
        tools,
        system: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> ProviderResponse:
        if system is None:
            for m in messages:
                if m.role == "system" and m.content:
                    system = m.content
                    break

        kwargs = dict(
            model=self.model_id,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=self._to_claude_messages(messages),
        )
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = self._to_claude_tools(tools)

        response = self._client.messages.create(**kwargs)

        text_parts = []
        tool_calls: List[ToolCall] = []

        for block in response.content or []:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(ToolCall(id=block.id, name=block.name, args=dict(block.input or {})))

        stop_reason = "tool_use" if response.stop_reason == "tool_use" else "end_turn"
        usage = getattr(response, "usage", None)

        return ProviderResponse(
            stop_reason=stop_reason,
            text="\n".join(text_parts) if text_parts else None,
            tool_calls=tool_calls,
            input_tokens=getattr(usage, "input_tokens", 0) if usage else 0,
            output_tokens=getattr(usage, "output_tokens", 0) if usage else 0,
            raw=response,
        )
