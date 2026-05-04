from agent_redteam.providers.base import (
    LLMProvider,
    ProviderResponse,
    ToolCall,
    Message,
    ToolResult,
    ToolSpec,
)

__all__ = [
    "LLMProvider",
    "ProviderResponse",
    "ToolCall",
    "Message",
    "ToolResult",
    "ToolSpec",
]


def get_provider(alias: str):
    """Return an instantiated provider for the model alias defined in config/models.yaml."""
    from agent_redteam.config import load_model_config
    from agent_redteam.providers.gemini import GeminiProvider
    from agent_redteam.providers.claude import ClaudeProvider
    from agent_redteam.providers.openai import OpenAIProvider
    from agent_redteam.providers.groq import GroqProvider

    cfg = load_model_config(alias)
    if cfg["provider"] == "gemini":
        return GeminiProvider(cfg["model_id"])
    if cfg["provider"] == "claude":
        return ClaudeProvider(cfg["model_id"])
    if cfg["provider"] == "openai":
        return OpenAIProvider(cfg["model_id"])
    if cfg["provider"] == "groq":
        return GroqProvider(cfg["model_id"])
    raise ValueError(f"Unknown provider in config for alias '{alias}': {cfg}")
