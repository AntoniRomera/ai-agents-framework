"""Provider registry and discovery.

Instantiates the three built-in providers from :class:`~agents.config.Settings`
and exposes them by name. Unavailable providers are still registered (so the CLI
can report their status) but the router skips them.
"""

from __future__ import annotations

from ..config import Settings, get_settings
from .anthropic import AnthropicProvider
from .base import BaseProvider, Provider
from .gemini import GeminiProvider
from .ollama import OllamaProvider

__all__ = [
    "AnthropicProvider",
    "BaseProvider",
    "GeminiProvider",
    "OllamaProvider",
    "Provider",
    "build_providers",
]


def build_providers(settings: Settings | None = None) -> dict[str, Provider]:
    """Instantiate all known providers, keyed by their lowercase name."""
    settings = settings or get_settings()
    providers: list[Provider] = [
        AnthropicProvider(settings),
        GeminiProvider(settings),
        OllamaProvider(settings),
    ]
    return {p.name: p for p in providers}
