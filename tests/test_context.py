"""Tests for token estimation and budget-aware context trimming."""

from __future__ import annotations

from agents.context import (
    estimate_message_tokens,
    estimate_messages_tokens,
    estimate_tokens,
    trim_messages,
)
from agents.types import Message, Role


def test_estimate_tokens_empty_is_zero() -> None:
    assert estimate_tokens("") == 0


def test_estimate_tokens_rounds_up() -> None:
    # 4 chars -> 1 token; 5 chars -> 2 tokens (ceil division).
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2


def test_estimate_message_tokens_includes_overhead() -> None:
    msg = Message.user("abcd")  # 1 content token + 4 overhead
    assert estimate_message_tokens(msg) == 5


def test_estimate_messages_tokens_adds_system() -> None:
    messages = [Message.user("abcd")]
    without = estimate_messages_tokens(messages)
    with_system = estimate_messages_tokens(messages, system="abcd")
    assert with_system == without + estimate_tokens("abcd") + 4


def test_trim_keeps_everything_when_under_budget() -> None:
    messages = [Message.user("a"), Message.assistant("b")]
    assert trim_messages(messages, budget=10_000) == messages


def test_trim_drops_oldest_first() -> None:
    messages = [
        Message.user("oldest message here"),
        Message.assistant("middle message here"),
        Message.user("newest message here"),
    ]
    # Budget large enough only for the two most recent turns.
    trimmed = trim_messages(messages, budget=20)
    assert trimmed[-1].content == "newest message here"
    assert messages[0] not in trimmed or len(trimmed) < len(messages)
    assert len(trimmed) <= len(messages)


def test_trim_always_keeps_most_recent_even_if_oversized() -> None:
    messages = [Message.user("x" * 1000)]
    trimmed = trim_messages(messages, budget=1)
    assert trimmed == messages


def test_trim_pins_leading_system_messages() -> None:
    messages = [
        Message.system("system pin"),
        Message.user("old user turn one"),
        Message.user("old user turn two"),
        Message.user("recent user turn"),
    ]
    trimmed = trim_messages(messages, budget=18)
    assert trimmed[0].role is Role.SYSTEM
    assert trimmed[-1].content == "recent user turn"


def test_trim_nonpositive_budget_returns_copy() -> None:
    messages = [Message.user("a")]
    out = trim_messages(messages, budget=0)
    assert out == messages
    assert out is not messages
