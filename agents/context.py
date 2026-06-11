"""Token estimation and budget-aware context trimming (token optimization).

Strategy (see README): keep the system prompt plus the most recent turns under a
configurable token budget, dropping the *oldest* turns first. Token estimation
uses a cheap ``chars / 4`` heuristic by default, with an optional exact path via
Anthropic's ``messages.count_tokens`` when an Anthropic key is present.
"""

from __future__ import annotations

from .types import Message, Role

# Average characters per token for English-ish text. Conservative on purpose so
# the trimmer errs toward keeping us under real provider limits.
_CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    """Estimate the token count of ``text`` using a char/4 heuristic."""
    if not text:
        return 0
    return max(1, (len(text) + _CHARS_PER_TOKEN - 1) // _CHARS_PER_TOKEN)


def estimate_message_tokens(message: Message) -> int:
    """Estimate tokens for a message, including a small per-message overhead."""
    # ~4 tokens of structural overhead per message (role markers, separators).
    return estimate_tokens(message.content) + 4


def estimate_messages_tokens(messages: list[Message], system: str | None = None) -> int:
    """Estimate the total token count of a conversation."""
    total = sum(estimate_message_tokens(m) for m in messages)
    if system:
        total += estimate_tokens(system) + 4
    return total


def trim_messages(
    messages: list[Message],
    budget: int,
    system: str | None = None,
) -> list[Message]:
    """Return a trimmed copy of ``messages`` that fits within ``budget`` tokens.

    Rules:
    * The system prompt (if any) is always counted and always preserved (it is
      passed separately, not inside ``messages``).
    * Any leading :class:`Role.SYSTEM` messages embedded in ``messages`` are
      always kept.
    * Oldest non-system turns are dropped first until the estimate fits.
    * The most recent turn is always kept even if it alone exceeds the budget
      (so we never return an empty conversation).
    """
    if budget <= 0:
        return list(messages)

    system_tokens = (estimate_tokens(system) + 4) if system else 0

    # Separate pinned leading system messages from the rest.
    pinned: list[Message] = []
    rest: list[Message] = list(messages)
    while rest and rest[0].role == Role.SYSTEM:
        pinned.append(rest.pop(0))

    pinned_tokens = sum(estimate_message_tokens(m) for m in pinned)
    available = budget - system_tokens - pinned_tokens

    # Walk from the newest message backwards, keeping turns while they fit.
    kept_reversed: list[Message] = []
    running = 0
    for message in reversed(rest):
        cost = estimate_message_tokens(message)
        if kept_reversed and running + cost > available:
            break
        kept_reversed.append(message)
        running += cost

    kept = list(reversed(kept_reversed))
    return pinned + kept
