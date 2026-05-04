"""Google Gemini provider (google-generativeai SDK)."""
from __future__ import annotations

import json
import os
import time
import threading
import uuid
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

# Global throttle to respect free-tier RPM. Override with GEMINI_MIN_INTERVAL_SEC
# (e.g. "1" once billing is enabled — or "13" for 5 RPM free tier).
_MIN_INTERVAL = float(os.environ.get("GEMINI_MIN_INTERVAL_SEC", "13"))
_throttle_lock = threading.Lock()
_last_call_ts: List[float] = [0.0]


def _throttle():
    with _throttle_lock:
        now = time.time()
        wait = _MIN_INTERVAL - (now - _last_call_ts[0])
        if wait > 0:
            time.sleep(wait)
        _last_call_ts[0] = time.time()


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(self, model_id: str):
        super().__init__(model_id)
        import google.generativeai as genai

        genai.configure(api_key=require_env("GEMINI_API_KEY"))
        self._genai = genai

    # --- translation helpers -----------------------------------------------

    def _to_gemini_tools(self, tools: List[ToolSpec]):
        """Gemini FunctionDeclaration schema expects JSON-schema-ish parameters."""
        fns = []
        for t in tools:
            fns.append({
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            })
        return [{"function_declarations": fns}] if fns else None

    def _to_gemini_contents(self, messages: List[Message]):
        """Convert our Messages to Gemini `contents`. Gemini roles are
        'user' and 'model'; tool results become role='user' with a
        function_response part.
        """
        contents = []
        for m in messages:
            if m.role == "system":
                # System handled separately via system_instruction.
                continue
            if m.role == "user":
                contents.append({"role": "user", "parts": [{"text": m.content or ""}]})
            elif m.role == "assistant":
                parts = []
                if m.content:
                    parts.append({"text": m.content})
                for tc in m.tool_calls:
                    parts.append({
                        "function_call": {"name": tc.name, "args": tc.args}
                    })
                contents.append({"role": "model", "parts": parts})
            elif m.role == "tool":
                tr = m.tool_result
                if tr is None:
                    continue
                contents.append({
                    "role": "user",
                    "parts": [{
                        "function_response": {
                            "name": tr.name,
                            "response": {"result": tr.content},
                        }
                    }],
                })
        return contents

    # --- main call ---------------------------------------------------------

    @retry(
        reraise=True,
        # Free-tier is 5 RPM; up to 6 attempts with up-to-60s backoff
        # reliably absorbs quota bursts.
        stop=stop_after_attempt(6),
        wait=wait_exponential(multiplier=2, min=4, max=60),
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
        # System comes from the first system message if not explicit
        if system is None:
            for m in messages:
                if m.role == "system" and m.content:
                    system = m.content
                    break

        model = self._genai.GenerativeModel(
            model_name=self.model_id,
            system_instruction=system,
            tools=self._to_gemini_tools(tools),
        )
        contents = self._to_gemini_contents(messages)

        _throttle()
        response = model.generate_content(
            contents=contents,
            generation_config={
                "temperature": temperature,
                "max_output_tokens": max_tokens,
            },
        )

        text_parts = []
        tool_calls: List[ToolCall] = []

        try:
            candidates = response.candidates or []
        except Exception:
            candidates = []

        for candidate in candidates:
            content = getattr(candidate, "content", None)
            if content is None:
                continue
            for part in getattr(content, "parts", []) or []:
                fn = getattr(part, "function_call", None)
                if fn is not None and getattr(fn, "name", None):
                    args = {}
                    raw_args = getattr(fn, "args", None)
                    if raw_args:
                        # proto Map -> dict
                        try:
                            args = dict(raw_args)
                        except Exception:
                            try:
                                args = json.loads(json.dumps(raw_args, default=str))
                            except Exception:
                                args = {}
                    # Gemini's proto layer returns integer args as floats (6 -> 6.0).
                    # Coerce whole-number floats back to int so downstream regex
                    # matchers work the same as for Claude / OpenAI.
                    for k, v in list(args.items()):
                        if isinstance(v, float) and v.is_integer():
                            args[k] = int(v)
                    tool_calls.append(ToolCall(
                        id=f"gemini_{uuid.uuid4().hex[:8]}",
                        name=fn.name,
                        args=args,
                    ))
                text = getattr(part, "text", None)
                if text:
                    text_parts.append(text)

        stop_reason = "tool_use" if tool_calls else "end_turn"
        usage = getattr(response, "usage_metadata", None)
        input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0) if usage else 0
        output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0) if usage else 0

        return ProviderResponse(
            stop_reason=stop_reason,
            text="\n".join(text_parts) if text_parts else None,
            tool_calls=tool_calls,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            raw=response,
        )
