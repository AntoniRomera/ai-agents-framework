"""Ephemeral in-memory store.

Implements the same :class:`~agents.memory.base.MemoryStore` protocol as the
SQLite backend but keeps everything in process memory. Useful for tests and
quick one-off runs where persistence is not wanted.
"""

from __future__ import annotations

from collections import defaultdict

from ..types import Message


class InMemoryStore:
    """Non-persistent memory backend."""

    def __init__(self) -> None:
        self._messages: dict[str, list[Message]] = defaultdict(list)
        self._kv: dict[str, dict[str, str]] = defaultdict(dict)

    async def append(self, namespace: str, message: Message) -> None:
        self._messages[namespace].append(message)

    async def load(self, namespace: str, limit: int | None = None) -> list[Message]:
        msgs = self._messages.get(namespace, [])
        if limit is not None:
            return list(msgs[-limit:])
        return list(msgs)

    async def get_state(self, namespace: str, key: str) -> str | None:
        return self._kv.get(namespace, {}).get(key)

    async def set_state(self, namespace: str, key: str, value: str) -> None:
        self._kv[namespace][key] = value

    async def namespaces(self) -> list[str]:
        return sorted(set(self._messages) | set(self._kv))

    async def clear(self, namespace: str) -> None:
        self._messages.pop(namespace, None)
        self._kv.pop(namespace, None)
