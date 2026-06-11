"""Tests for environment-driven configuration."""

from __future__ import annotations

import agents.config as config
from agents.config import (
    DEFAULT_MEMORY_BACKEND,
    DEFAULT_OLLAMA_HOST,
    DEFAULT_TOKEN_BUDGET,
    Settings,
    get_settings,
)


def test_defaults_when_env_empty(monkeypatch) -> None:
    for var in (
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OLLAMA_HOST",
        "MEMORY_BACKEND",
        "AGENTS_TOKEN_BUDGET",
        "AGENTS_ROUTER_DEFAULT",
    ):
        monkeypatch.delenv(var, raising=False)
    s = Settings.from_env()
    assert s.anthropic_api_key is None
    assert s.ollama_host == DEFAULT_OLLAMA_HOST
    assert s.memory_backend == DEFAULT_MEMORY_BACKEND
    assert s.token_budget == DEFAULT_TOKEN_BUDGET


def test_blank_env_var_falls_back_to_default(monkeypatch) -> None:
    monkeypatch.setenv("OLLAMA_HOST", "   ")
    assert Settings.from_env().ollama_host == DEFAULT_OLLAMA_HOST


def test_gemini_key_falls_back_to_google_key(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "g-123")
    assert Settings.from_env().gemini_api_key == "g-123"


def test_token_budget_parsed_from_env(monkeypatch) -> None:
    monkeypatch.setenv("AGENTS_TOKEN_BUDGET", "5000")
    assert Settings.from_env().token_budget == 5000


def test_token_budget_ignores_non_numeric(monkeypatch) -> None:
    monkeypatch.setenv("AGENTS_TOKEN_BUDGET", "lots")
    assert Settings.from_env().token_budget == DEFAULT_TOKEN_BUDGET


def test_values_are_stripped(monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "  sk-abc  ")
    assert Settings.from_env().anthropic_api_key == "sk-abc"


def test_get_settings_caches_and_reloads(monkeypatch) -> None:
    config._settings = None
    monkeypatch.setenv("MEMORY_BACKEND", "memory")
    first = get_settings()
    assert first.memory_backend == "memory"
    monkeypatch.setenv("MEMORY_BACKEND", "sqlite")
    # Cached: unchanged.
    assert get_settings().memory_backend == "memory"
    # Reload picks up the new value.
    assert get_settings(reload=True).memory_backend == "sqlite"
    config._settings = None
