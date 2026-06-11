"""Shared pytest fixtures and a fake provider for orchestrator-level tests."""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest

from agents.config import Settings
from agents.types import ChatRequest, ChatResponse, ToolCall, Usage


class FakeProvider:
    """An in-memory provider used to drive orchestrator/router tests offline.

    It records every request it receives and returns scripted responses. A
    queue of responses can be supplied; once exhausted it falls back to echoing
    the last user message.
    """

    def __init__(
        self,
        name: str = "fake",
        *,
        is_available: bool = True,
        responses: list[ChatResponse] | None = None,
    ) -> None:
        self.name = name
        self._available = is_available
        self._responses = list(responses or [])
        self.requests: list[ChatRequest] = []

    def available(self) -> bool:
        return self._available

    async def chat(self, request: ChatRequest) -> ChatResponse:
        self.requests.append(request)
        if self._responses:
            return self._responses.pop(0)
        last_user = request.messages[-1].content if request.messages else ""
        return ChatResponse(
            text=f"echo: {last_user}",
            provider=self.name,
            model="fake-model",
            usage=Usage(input_tokens=5, output_tokens=3),
        )

    async def stream(self, request: ChatRequest) -> AsyncIterator[str]:
        response = await self.chat(request)
        yield response.text


def make_response(
    text: str = "ok",
    *,
    provider: str = "fake",
    model: str = "fake-model",
    tool_calls: list[ToolCall] | None = None,
    input_tokens: int = 1,
    output_tokens: int = 1,
) -> ChatResponse:
    return ChatResponse(
        text=text,
        provider=provider,
        model=model,
        usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
        tool_calls=tool_calls or [],
    )


@pytest.fixture
def settings(tmp_path) -> Settings:
    """A Settings instance isolated to a temporary workspace and DB."""
    return Settings(
        anthropic_api_key=None,
        gemini_api_key=None,
        memory_backend="memory",
        db_path=str(tmp_path / "memory.db"),
        workspace=str(tmp_path),
        token_budget=12000,
    )
