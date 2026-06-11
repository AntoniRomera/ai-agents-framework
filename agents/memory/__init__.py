"""Memory backends and a factory that selects one from configuration."""

from __future__ import annotations

from ..config import Settings, get_settings
from ..errors import MemoryError as MemoryStoreError
from .base import MemoryStore
from .inmemory import InMemoryStore
from .sqlite import SqliteMemory

__all__ = [
    "InMemoryStore",
    "MemoryStore",
    "SqliteMemory",
    "build_memory",
]


def build_memory(settings: Settings | None = None) -> MemoryStore:
    """Return a memory store based on ``MEMORY_BACKEND`` (default: sqlite)."""
    settings = settings or get_settings()
    backend = (settings.memory_backend or "sqlite").lower()
    if backend == "sqlite":
        return SqliteMemory(db_path=settings.db_path)
    if backend in ("memory", "inmemory", "in-memory"):
        return InMemoryStore()
    raise MemoryStoreError(f"Unknown MEMORY_BACKEND {backend!r}. Supported: 'sqlite', 'memory'.")
