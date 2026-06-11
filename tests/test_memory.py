"""Tests for the memory backends (in-memory and SQLite) and the factory."""

from __future__ import annotations

import pytest

from agents.config import Settings
from agents.errors import MemoryError as MemoryStoreError
from agents.memory import InMemoryStore, SqliteMemory, build_memory
from agents.types import Message, Role


@pytest.fixture(params=["memory", "sqlite"])
def store(request, tmp_path):
    if request.param == "memory":
        return InMemoryStore()
    return SqliteMemory(db_path=str(tmp_path / "mem.db"))


async def test_append_and_load_roundtrip(store) -> None:
    await store.append("ns", Message.user("hello"))
    await store.append("ns", Message.assistant("hi there"))
    loaded = await store.load("ns")
    assert [m.content for m in loaded] == ["hello", "hi there"]
    assert loaded[0].role is Role.USER
    assert loaded[1].role is Role.ASSISTANT


async def test_load_limit_returns_most_recent(store) -> None:
    for i in range(5):
        await store.append("ns", Message.user(f"m{i}"))
    last_two = await store.load("ns", limit=2)
    assert [m.content for m in last_two] == ["m3", "m4"]


async def test_namespaces_are_isolated(store) -> None:
    await store.append("a", Message.user("in-a"))
    await store.append("b", Message.user("in-b"))
    assert [m.content for m in await store.load("a")] == ["in-a"]
    assert [m.content for m in await store.load("b")] == ["in-b"]


async def test_state_get_set(store) -> None:
    assert await store.get_state("ns", "k") is None
    await store.set_state("ns", "k", "v1")
    assert await store.get_state("ns", "k") == "v1"
    await store.set_state("ns", "k", "v2")  # upsert
    assert await store.get_state("ns", "k") == "v2"


async def test_namespaces_listing(store) -> None:
    await store.append("alpha", Message.user("x"))
    await store.set_state("beta", "k", "v")
    assert await store.namespaces() == ["alpha", "beta"]


async def test_clear_removes_messages_and_state(store) -> None:
    await store.append("ns", Message.user("x"))
    await store.set_state("ns", "k", "v")
    await store.clear("ns")
    assert await store.load("ns") == []
    assert await store.get_state("ns", "k") is None


async def test_tool_message_name_persisted(store) -> None:
    await store.append("ns", Message(Role.TOOL, "result", name="web_fetch"))
    loaded = await store.load("ns")
    assert loaded[0].name == "web_fetch"


async def test_sqlite_persists_across_instances(tmp_path) -> None:
    path = str(tmp_path / "persist.db")
    first = SqliteMemory(db_path=path)
    await first.append("ns", Message.user("durable"))
    second = SqliteMemory(db_path=path)
    assert [m.content for m in await second.load("ns")] == ["durable"]


def test_build_memory_selects_backend() -> None:
    assert isinstance(build_memory(Settings(memory_backend="memory")), InMemoryStore)


def test_build_memory_sqlite(tmp_path) -> None:
    s = Settings(memory_backend="sqlite", db_path=str(tmp_path / "f.db"))
    assert isinstance(build_memory(s), SqliteMemory)


def test_build_memory_unknown_backend_raises() -> None:
    with pytest.raises(MemoryStoreError):
        build_memory(Settings(memory_backend="redis"))
