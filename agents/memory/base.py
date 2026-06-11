"""Memory store protocol.

A memory store persists conversation history (append-only messages) plus a small
key/value state, both namespaced so multiple agents/sessions can share one
backend. The interface is async to match the rest of the framework.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..types import Message


@runtime_checkable
class MemoryStore(Protocol):
    """Structural interface implemented by every memory backend."""

    async def append(self, namespace: str, message: Message) -> None:
        """Append a single message to a namespace's conversation log."""
        ...

    async def load(self, namespace: str, limit: int | None = None) -> list[Message]:
        """Load a namespace's conversation, optionally limited to the last N."""
        ...

    async def get_state(self, namespace: str, key: str) -> str | None:
        """Get a key/value state entry for a namespace."""
        ...

    async def set_state(self, namespace: str, key: str, value: str) -> None:
        """Set a key/value state entry for a namespace."""
        ...

    async def namespaces(self) -> list[str]:
        """List all namespaces known to the store."""
        ...

    async def clear(self, namespace: str) -> None:
        """Remove all messages and state for a namespace."""
        ...
