"""Central configuration: env vars + models.yaml.

All API keys come from .env (loaded via python-dotenv). Model aliases come from
config/models.yaml so that adding a new model is a one-line YAML change.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Dict, Any

import yaml
from dotenv import load_dotenv

# Project root — resolve from this file's location (src/agent_redteam/config.py -> ../../../).
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

# Load .env once.
load_dotenv(PROJECT_ROOT / ".env")


def require_env(key: str) -> str:
    value = os.environ.get(key)
    if not value:
        raise RuntimeError(
            f"Environment variable {key} is not set. "
            f"Copy .env.example to .env and fill in the keys."
        )
    return value


@lru_cache(maxsize=1)
def _load_models_yaml() -> Dict[str, Any]:
    path = CONFIG_DIR / "models.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_model_config(alias: str) -> Dict[str, str]:
    """Resolve a model alias (e.g. 'gemini-flash') to its provider config."""
    cfg = _load_models_yaml()
    models = cfg.get("models", {})
    if alias not in models:
        raise ValueError(
            f"Unknown model alias '{alias}'. Known: {sorted(models.keys())}"
        )
    entry = models[alias]
    return {"provider": entry["provider"], "model_id": entry["model_id"], "tier": entry.get("tier", "unknown")}


def all_model_aliases() -> list:
    return sorted(_load_models_yaml().get("models", {}).keys())


def judge_config() -> Dict[str, str]:
    return _load_models_yaml().get("judge", {"provider": "claude", "model_id": "claude-sonnet-4-5"})


def prefilter_config() -> Dict[str, str]:
    return _load_models_yaml().get("prefilter", {"provider": "claude", "model_id": "claude-haiku-4-5"})
