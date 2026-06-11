"""Persistent SQLite-backed memory store.

Uses the stdlib :mod:`sqlite3` (zero extra dependencies, single-file, survives
restarts). All blocking DB work runs in a thread executor so the async contract
holds. Two tables: ``messages`` (append-only conversation log) and ``kv``
(per-namespace key/value state).
"""

from __future__ import annotations

import asyncio
import sqlite3
import time
from pathlib import Path

from ..errors import MemoryError as MemoryStoreError
from ..types import Message, Role

_SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    namespace TEXT NOT NULL,
    role      TEXT NOT NULL,
    content   TEXT NOT NULL,
    name      TEXT,
    ts        REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_ns ON messages(namespace, id);

CREATE TABLE IF NOT EXISTS kv (
    namespace TEXT NOT NULL,
    key       TEXT NOT NULL,
    value     TEXT NOT NULL,
    PRIMARY KEY (namespace, key)
);
"""


class SqliteMemory:
    """File-based persistent memory store."""

    def __init__(self, db_path: str = "./agents_memory.db") -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        try:
            with self._connect() as conn:
                conn.executescript(_SCHEMA)
        except sqlite3.Error as exc:  # pragma: no cover - filesystem edge case
            raise MemoryStoreError(f"Failed to initialize SQLite memory: {exc}") from exc

    # -- async wrappers -----------------------------------------------------
    async def append(self, namespace: str, message: Message) -> None:
        await asyncio.to_thread(self._append, namespace, message)

    async def load(self, namespace: str, limit: int | None = None) -> list[Message]:
        return await asyncio.to_thread(self._load, namespace, limit)

    async def get_state(self, namespace: str, key: str) -> str | None:
        return await asyncio.to_thread(self._get_state, namespace, key)

    async def set_state(self, namespace: str, key: str, value: str) -> None:
        await asyncio.to_thread(self._set_state, namespace, key, value)

    async def namespaces(self) -> list[str]:
        return await asyncio.to_thread(self._namespaces)

    async def clear(self, namespace: str) -> None:
        await asyncio.to_thread(self._clear, namespace)

    # -- blocking implementations ------------------------------------------
    def _append(self, namespace: str, message: Message) -> None:
        try:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO messages (namespace, role, content, name, ts) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (namespace, message.role.value, message.content, message.name, time.time()),
                )
        except sqlite3.Error as exc:
            raise MemoryStoreError(f"append failed: {exc}") from exc

    def _load(self, namespace: str, limit: int | None) -> list[Message]:
        try:
            with self._connect() as conn:
                if limit is not None:
                    rows = conn.execute(
                        "SELECT role, content, name FROM messages WHERE namespace = ? "
                        "ORDER BY id DESC LIMIT ?",
                        (namespace, limit),
                    ).fetchall()
                    rows = list(reversed(rows))
                else:
                    rows = conn.execute(
                        "SELECT role, content, name FROM messages WHERE namespace = ? "
                        "ORDER BY id ASC",
                        (namespace,),
                    ).fetchall()
        except sqlite3.Error as exc:
            raise MemoryStoreError(f"load failed: {exc}") from exc
        return [Message(role=Role(r["role"]), content=r["content"], name=r["name"]) for r in rows]

    def _get_state(self, namespace: str, key: str) -> str | None:
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT value FROM kv WHERE namespace = ? AND key = ?",
                    (namespace, key),
                ).fetchone()
        except sqlite3.Error as exc:
            raise MemoryStoreError(f"get_state failed: {exc}") from exc
        return row["value"] if row else None

    def _set_state(self, namespace: str, key: str, value: str) -> None:
        try:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO kv (namespace, key, value) VALUES (?, ?, ?) "
                    "ON CONFLICT(namespace, key) DO UPDATE SET value = excluded.value",
                    (namespace, key, value),
                )
        except sqlite3.Error as exc:
            raise MemoryStoreError(f"set_state failed: {exc}") from exc

    def _namespaces(self) -> list[str]:
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT DISTINCT namespace FROM ("
                    "  SELECT namespace FROM messages UNION SELECT namespace FROM kv"
                    ") ORDER BY namespace"
                ).fetchall()
        except sqlite3.Error as exc:
            raise MemoryStoreError(f"namespaces failed: {exc}") from exc
        return [r["namespace"] for r in rows]

    def _clear(self, namespace: str) -> None:
        try:
            with self._connect() as conn:
                conn.execute("DELETE FROM messages WHERE namespace = ?", (namespace,))
                conn.execute("DELETE FROM kv WHERE namespace = ?", (namespace,))
        except sqlite3.Error as exc:
            raise MemoryStoreError(f"clear failed: {exc}") from exc
