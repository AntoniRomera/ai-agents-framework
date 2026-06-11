"""Central configuration loaded from the environment (and ``.env``).

A single :class:`Settings` dataclass is the source of truth for API keys, model
defaults, the Ollama host, memory backend selection, and tracing. Loading is
lazy and side-effect free apart from reading ``os.environ``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

# Default model identifiers. Anthropic IDs come from the current Claude catalog
# (Opus 4.8 / Sonnet 4.6); Gemini defaults to the latest fast/pro pair; Ollama
# defaults to a small general model that most local installs already have.
DEFAULT_ANTHROPIC_OPUS = "claude-opus-4-8"
DEFAULT_ANTHROPIC_SONNET = "claude-sonnet-4-6"
DEFAULT_GEMINI_FLASH = "gemini-2.5-flash"
DEFAULT_GEMINI_PRO = "gemini-2.5-pro"
DEFAULT_OLLAMA_MODEL = "llama3.1"

DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_MEMORY_BACKEND = "sqlite"
DEFAULT_DB_PATH = "./agents_memory.db"

# Budget-aware context trimming keeps system + most-recent turns under this many
# *estimated* tokens before each provider call.
DEFAULT_TOKEN_BUDGET = 12000


def _get(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


@dataclass
class Settings:
    """Resolved framework configuration."""

    # --- Credentials -------------------------------------------------------
    anthropic_api_key: str | None = None
    gemini_api_key: str | None = None

    # --- Ollama ------------------------------------------------------------
    ollama_host: str = DEFAULT_OLLAMA_HOST
    ollama_model: str = DEFAULT_OLLAMA_MODEL

    # --- Model defaults ----------------------------------------------------
    anthropic_opus_model: str = DEFAULT_ANTHROPIC_OPUS
    anthropic_sonnet_model: str = DEFAULT_ANTHROPIC_SONNET
    gemini_flash_model: str = DEFAULT_GEMINI_FLASH
    gemini_pro_model: str = DEFAULT_GEMINI_PRO

    # --- Memory ------------------------------------------------------------
    memory_backend: str = DEFAULT_MEMORY_BACKEND
    db_path: str = DEFAULT_DB_PATH

    # --- Observability -----------------------------------------------------
    trace_file: str | None = None

    # --- Routing -----------------------------------------------------------
    # Optional provider name that the router falls back to when a step does not
    # map cleanly (e.g. "ollama" to force fully-local operation).
    router_default: str | None = None

    # --- Context / token optimization -------------------------------------
    token_budget: int = DEFAULT_TOKEN_BUDGET

    # Workspace used by the files skill (sandbox root).
    workspace: str = field(default_factory=lambda: os.getcwd())

    @classmethod
    def from_env(cls) -> Settings:
        """Build settings from process environment variables."""
        token_budget_raw = _get("AGENTS_TOKEN_BUDGET")
        token_budget = (
            int(token_budget_raw)
            if token_budget_raw and token_budget_raw.isdigit()
            else DEFAULT_TOKEN_BUDGET
        )
        return cls(
            anthropic_api_key=_get("ANTHROPIC_API_KEY"),
            gemini_api_key=_get("GEMINI_API_KEY") or _get("GOOGLE_API_KEY"),
            ollama_host=_get("OLLAMA_HOST", DEFAULT_OLLAMA_HOST) or DEFAULT_OLLAMA_HOST,
            ollama_model=_get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL) or DEFAULT_OLLAMA_MODEL,
            anthropic_opus_model=_get("ANTHROPIC_OPUS_MODEL", DEFAULT_ANTHROPIC_OPUS)
            or DEFAULT_ANTHROPIC_OPUS,
            anthropic_sonnet_model=_get("ANTHROPIC_SONNET_MODEL", DEFAULT_ANTHROPIC_SONNET)
            or DEFAULT_ANTHROPIC_SONNET,
            gemini_flash_model=_get("GEMINI_FLASH_MODEL", DEFAULT_GEMINI_FLASH)
            or DEFAULT_GEMINI_FLASH,
            gemini_pro_model=_get("GEMINI_PRO_MODEL", DEFAULT_GEMINI_PRO) or DEFAULT_GEMINI_PRO,
            memory_backend=_get("MEMORY_BACKEND", DEFAULT_MEMORY_BACKEND) or DEFAULT_MEMORY_BACKEND,
            db_path=_get("AGENTS_DB_PATH", DEFAULT_DB_PATH) or DEFAULT_DB_PATH,
            trace_file=_get("AGENTS_TRACE_FILE"),
            router_default=_get("AGENTS_ROUTER_DEFAULT"),
            token_budget=token_budget,
            workspace=_get("AGENTS_WORKSPACE", os.getcwd()) or os.getcwd(),
        )


_settings: Settings | None = None


def get_settings(reload: bool = False) -> Settings:
    """Return a cached :class:`Settings` instance, building it on first use."""
    global _settings
    if _settings is None or reload:
        _settings = Settings.from_env()
    return _settings
