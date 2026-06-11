"""Provider protocol and shared base logic.

A *provider* wraps a single LLM backend (Anthropic, Gemini, Ollama) behind one
async interface: :meth:`Provider.chat` and :meth:`Provider.stream`. Providers
degrade gracefully — :meth:`Provider.available` returns ``False`` when the
backend's credentials/host are missing, and the actual call raises
:class:`~agents.errors.ProviderUnavailable` only if invoked anyway.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable

from ..config import Settings
from ..types import ChatRequest, ChatResponse


@runtime_checkable
class Provider(Protocol):
    """The structural interface every provider implements."""

    #: Stable, lowercase provider name (e.g. ``"anthropic"``).
    name: str

    def available(self) -> bool:
        """Return whether this provider can currently service requests."""
        ...

    async def chat(self, request: ChatRequest) -> ChatResponse:
        """Run a single non-streaming chat completion."""
        ...

    async def stream(self, request: ChatRequest) -> AsyncIterator[str]:
        """Yield text chunks for a streaming chat completion."""
        ...


class BaseProvider:
    """Mixin with shared construction and helpers for concrete providers."""

    name: str = "base"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def available(self) -> bool:  # pragma: no cover - overridden
        return False

    def __repr__(self) -> str:
        return f"<{type(self).__name__} name={self.name!r} available={self.available()}>"
