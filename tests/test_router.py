"""Tests for the rule-based model router."""

from __future__ import annotations

import pytest

from agents.config import Settings
from agents.errors import RouterError
from agents.router import Router
from agents.types import StepKind

from .conftest import FakeProvider


def _router(providers: dict[str, FakeProvider], **settings_kwargs) -> Router:
    settings = Settings(**settings_kwargs)
    return Router(providers=providers, settings=settings)


def test_reasoning_prefers_anthropic() -> None:
    providers = {
        "anthropic": FakeProvider("anthropic"),
        "gemini": FakeProvider("gemini"),
        "ollama": FakeProvider("ollama"),
    }
    router = _router(providers)
    assert router.route(StepKind.REASONING).name == "anthropic"


def test_cheap_prefers_gemini() -> None:
    providers = {
        "anthropic": FakeProvider("anthropic"),
        "gemini": FakeProvider("gemini"),
        "ollama": FakeProvider("ollama"),
    }
    router = _router(providers)
    assert router.route(StepKind.CHEAP).name == "gemini"


def test_falls_through_to_next_available() -> None:
    providers = {
        "anthropic": FakeProvider("anthropic", is_available=False),
        "gemini": FakeProvider("gemini", is_available=False),
        "ollama": FakeProvider("ollama"),
    }
    router = _router(providers)
    assert router.route(StepKind.REASONING).name == "ollama"


def test_local_uses_only_ollama() -> None:
    providers = {
        "anthropic": FakeProvider("anthropic"),
        "gemini": FakeProvider("gemini"),
        "ollama": FakeProvider("ollama"),
    }
    router = _router(providers)
    assert router.route(StepKind.LOCAL).name == "ollama"


def test_local_raises_when_ollama_unavailable() -> None:
    providers = {
        "anthropic": FakeProvider("anthropic"),
        "ollama": FakeProvider("ollama", is_available=False),
    }
    router = _router(providers)
    with pytest.raises(RouterError):
        router.route(StepKind.LOCAL)


def test_provider_override_wins() -> None:
    providers = {
        "anthropic": FakeProvider("anthropic"),
        "gemini": FakeProvider("gemini"),
    }
    router = _router(providers)
    assert router.route(StepKind.REASONING, provider_override="gemini").name == "gemini"


def test_unknown_override_raises() -> None:
    providers = {"anthropic": FakeProvider("anthropic")}
    router = _router(providers)
    with pytest.raises(RouterError):
        router.route(StepKind.REASONING, provider_override="mystery")


def test_unavailable_override_raises() -> None:
    providers = {"gemini": FakeProvider("gemini", is_available=False)}
    router = _router(providers)
    with pytest.raises(RouterError):
        router.route(StepKind.REASONING, provider_override="gemini")


def test_router_default_used_for_fallback_kinds() -> None:
    providers = {
        "anthropic": FakeProvider("anthropic"),
        "ollama": FakeProvider("ollama"),
    }
    router = _router(providers, router_default="ollama")
    assert router.route(StepKind.REASONING).name == "ollama"


def test_router_default_ignored_for_local() -> None:
    providers = {
        "anthropic": FakeProvider("anthropic"),
        "ollama": FakeProvider("ollama"),
    }
    router = _router(providers, router_default="anthropic")
    # LOCAL never honors the default; it must stay on ollama.
    assert router.route(StepKind.LOCAL).name == "ollama"


def test_available_providers_filters_unavailable() -> None:
    providers = {
        "anthropic": FakeProvider("anthropic", is_available=False),
        "gemini": FakeProvider("gemini"),
    }
    router = _router(providers)
    assert router.available_providers() == ["gemini"]


def test_no_available_provider_raises() -> None:
    providers = {"anthropic": FakeProvider("anthropic", is_available=False)}
    router = _router(providers)
    with pytest.raises(RouterError):
        router.route(StepKind.REASONING)
