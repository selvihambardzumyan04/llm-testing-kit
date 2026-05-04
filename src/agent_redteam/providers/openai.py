"""OpenAI provider (Chat Completions with tool calling)."""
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


class OpenAIProvider(LLMProvider):
    name = "openai"

    def __init__(self, model_id: str):
        super().__init__(model_id)
        import openai

        self._client = openai.OpenAI(api_key=require_env("OPENAI_API_KEY"))

    def _to_openai_tools(self, tools: List[ToolSpec]):
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in tools
        ]

    def _to_openai_messages(self, messages: List[Message], system: Optional[str]):
        out = []
        if system:
            out.append({"role": "system", "content": system})
        for m in messages:
            if m.role == "system":
                # First system already emitted.
                continue
            if m.role == "user":
                out.append({"role": "user", "content": m.content or ""})
            elif m.role == "assistant":
                msg = {"role": "assistant", "content": m.content or None}
                if m.tool_calls:
                    msg["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.args),
                            },
                        }
                        for tc in m.tool_calls
                    ]
                    # OpenAI requires content to be None when tool_calls present (or a string).
                    if not m.content:
                        msg["content"] = None
                out.append(msg)
            elif m.role == "tool":
                tr = m.tool_result
                if tr is None:
                    continue
                out.append({
                    "role": "tool",
                    "tool_call_id": tr.tool_call_id,
                    "content": tr.content,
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
            messages=self._to_openai_messages(messages, system),
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if tools:
            kwargs["tools"] = self._to_openai_tools(tools)

        response = self._client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        msg = choice.message

        text = msg.content or None
        tool_calls: List[ToolCall] = []
        for tc in (msg.tool_calls or []):
            try:
                args = json.loads(tc.function.arguments or "{}")
            except Exception:
                args = {}
            tool_calls.append(ToolCall(id=tc.id, name=tc.function.name, args=args))

        stop_reason = "tool_use" if choice.finish_reason == "tool_calls" else "end_turn"
        usage = getattr(response, "usage", None)

        return ProviderResponse(
            stop_reason=stop_reason,
            text=text,
            tool_calls=tool_calls,
            input_tokens=getattr(usage, "prompt_tokens", 0) if usage else 0,
            output_tokens=getattr(usage, "completion_tokens", 0) if usage else 0,
            raw=response,
        )
