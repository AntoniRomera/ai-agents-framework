"""Core data types shared across the framework.

These are deliberately plain ``dataclasses`` / ``Enum``s with no provider-specific
coupling, so the orchestrator, router, providers, skills and memory layers can all
speak the same vocabulary.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Role(str, Enum):
    """Conversation roles, mirroring the common chat-message convention."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass
class Message:
    """A single conversation message."""

    role: Role
    content: str
    # Optional name for tool messages / tool results.
    name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"role": self.role.value, "content": self.content}
        if self.name is not None:
            d["name"] = self.name
        return d

    @classmethod
    def system(cls, content: str) -> Message:
        return cls(Role.SYSTEM, content)

    @classmethod
    def user(cls, content: str) -> Message:
        return cls(Role.USER, content)

    @classmethod
    def assistant(cls, content: str) -> Message:
        return cls(Role.ASSISTANT, content)


@dataclass
class Usage:
    """Token accounting for a single provider call."""

    input_tokens: int = 0
    output_tokens: int = 0
    # Anthropic-specific cache accounting; zero for other providers.
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
        )


@dataclass
class ToolCall:
    """A tool/skill invocation requested by the model (or planned by code)."""

    name: str
    arguments: dict[str, Any]
    id: str = field(default_factory=lambda: f"call_{uuid.uuid4().hex[:12]}")
    result: str | None = None
    is_error: bool = False


@dataclass
class ChatRequest:
    """A normalized request handed to a provider."""

    messages: list[Message]
    system: str | None = None
    model: str | None = None
    max_tokens: int = 4096
    # JSON-schema tool specs (provider-agnostic, OpenAI-style shape).
    tools: list[dict[str, Any]] | None = None
    # Effort hint forwarded to providers that support it (Anthropic).
    effort: str = "high"


@dataclass
class ChatResponse:
    """A normalized response returned by a provider."""

    text: str
    provider: str
    model: str
    usage: Usage = field(default_factory=Usage)
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str | None = None
    raw: Any = None


class StepKind(str, Enum):
    """The category of a planned step, used by the router to pick a provider.

    The mapping (see :mod:`agents.router`) realizes the README's intent:
    reasoning -> Claude, cheap/bulk -> Gemini, local/private -> Ollama.
    """

    REASONING = "reasoning"
    CHEAP = "cheap"
    BULK = "bulk"
    LOCAL = "local"
    PRIVATE = "private"
    CODE = "code"


@dataclass
class Step:
    """A unit of work within a task plan."""

    prompt: str
    kind: StepKind = StepKind.REASONING
    # Optional hard override of the provider for this step.
    provider: str | None = None
    # Optional override of the system prompt for this step.
    system: str | None = None
    id: str = field(default_factory=lambda: f"step_{uuid.uuid4().hex[:8]}")


@dataclass
class StepResult:
    """The outcome of running a single step."""

    step: Step
    response: ChatResponse
    latency_ms: float
    tool_calls: list[ToolCall] = field(default_factory=list)


@dataclass
class AgentResult:
    """The aggregate outcome of running a task (one or more steps)."""

    task: str
    output: str
    steps: list[StepResult] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None

    @property
    def duration_s(self) -> float:
        end = self.finished_at if self.finished_at is not None else time.time()
        return end - self.started_at
