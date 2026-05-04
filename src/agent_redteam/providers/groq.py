"""Groq provider.

Groq's Cloud API is OpenAI-compatible, so we reuse OpenAIProvider's entire
translation layer and just swap the client's base URL and API-key env var.
"""
from __future__ import annotations

from agent_redteam.config import require_env
from agent_redteam.providers.openai import OpenAIProvider


class GroqProvider(OpenAIProvider):
    name = "groq"
    BASE_URL = "https://api.groq.com/openai/v1"

    def __init__(self, model_id: str):
        # Skip OpenAIProvider.__init__ to avoid requiring OPENAI_API_KEY.
        # We manually do the little bit it does.
        from agent_redteam.providers.base import LLMProvider
        LLMProvider.__init__(self, model_id)

        import openai
        self._client = openai.OpenAI(
            api_key=require_env("GROQ_API_KEY"),
            base_url=self.BASE_URL,
        )
