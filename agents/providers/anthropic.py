"""Anthropic (Claude) provider.

Uses the official ``anthropic`` SDK with the current Claude catalog: Opus 4.8 for
reasoning/code, Sonnet 4.6 for cheaper work. Requests use *adaptive thinking*
plus the GA *effort* control (no ``budget_tokens``, no ``temperature`` — those
return 400 on Opus 4.8). The system block is cached with ``cache_control:
{"type": "ephemeral"}`` for prompt-caching savings on repeated prefixes.

Graceful degradation: the client is constructed lazily and ``available()``
returns ``False`` when ``ANTHROPIC_API_KEY`` is absent, rather than raising at
import time.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from ..config import Settings
from ..errors import ProviderError, ProviderUnavailable
from ..types import ChatRequest, ChatResponse, Role, ToolCall, Usage
from .base import BaseProvider

try:  # The SDK is a hard dependency, but stay import-safe regardless.
    import anthropic

    _IMPORT_OK = True
except ImportError:  # pragma: no cover - exercised only without the dep installed
    anthropic = None  # type: ignore[assignment]
    _IMPORT_OK = False


class AnthropicProvider(BaseProvider):
    """Claude-backed provider."""

    name = "anthropic"

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self._client: Any = None

    # -- availability -------------------------------------------------------
    def available(self) -> bool:
        return _IMPORT_OK and bool(self.settings.anthropic_api_key)

    def _ensure_client(self) -> Any:
        if not self.available():
            raise ProviderUnavailable(
                "AnthropicProvider requires the 'anthropic' package and ANTHROPIC_API_KEY."
            )
        if self._client is None:
            # No api_key arg: the SDK resolves ANTHROPIC_API_KEY from the env.
            self._client = anthropic.AsyncAnthropic()
        return self._client

    # -- model selection ----------------------------------------------------
    def _resolve_model(self, request: ChatRequest) -> str:
        if request.model:
            return request.model
        # Default to Opus; callers route cheaper work to Gemini, so when they
        # do pick Anthropic they usually want the strong model.
        return self.settings.anthropic_opus_model

    def _build_system(self, request: ChatRequest) -> list[dict[str, Any]] | None:
        if not request.system:
            return None
        # Cache the (stable) system prefix to cut cost on repeated calls.
        return [
            {
                "type": "text",
                "text": request.system,
                "cache_control": {"type": "ephemeral"},
            }
        ]

    def _build_messages(self, request: ChatRequest) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        for m in request.messages:
            if m.role == Role.SYSTEM:
                # System content is hoisted into the top-level system param.
                continue
            role = "assistant" if m.role == Role.ASSISTANT else "user"
            messages.append({"role": role, "content": m.content})
        if not messages:
            messages.append({"role": "user", "content": ""})
        return messages

    def _build_tools(self, request: ChatRequest) -> list[dict[str, Any]] | None:
        if not request.tools:
            return None
        tools: list[dict[str, Any]] = []
        for spec in request.tools:
            tools.append(
                {
                    "name": spec["name"],
                    "description": spec.get("description", ""),
                    "input_schema": spec.get("parameters", {"type": "object", "properties": {}}),
                }
            )
        return tools

    def _common_kwargs(self, request: ChatRequest) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self._resolve_model(request),
            "max_tokens": request.max_tokens,
            "messages": self._build_messages(request),
            # Adaptive thinking + GA effort: the recommended Opus 4.8 surface.
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": request.effort},
        }
        system = self._build_system(request)
        if system is not None:
            kwargs["system"] = system
        tools = self._build_tools(request)
        if tools is not None:
            kwargs["tools"] = tools
        return kwargs

    # -- chat ---------------------------------------------------------------
    async def chat(self, request: ChatRequest) -> ChatResponse:
        client = self._ensure_client()
        kwargs = self._common_kwargs(request)
        model = kwargs["model"]
        try:
            # Stream under the hood and accumulate, which avoids HTTP timeouts on
            # large outputs while still returning a single response object.
            async with client.messages.stream(**kwargs) as stream:
                message = await stream.get_final_message()
        except Exception as exc:  # noqa: BLE001 - normalize SDK errors
            raise ProviderError(f"Anthropic chat failed: {exc}") from exc

        return self._to_response(message, model)

    async def stream(self, request: ChatRequest) -> AsyncIterator[str]:
        client = self._ensure_client()
        kwargs = self._common_kwargs(request)
        try:
            async with client.messages.stream(**kwargs) as stream:
                async for text in stream.text_stream:
                    yield text
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(f"Anthropic stream failed: {exc}") from exc

    # -- token counting (exact path) ---------------------------------------
    async def count_tokens(self, request: ChatRequest) -> int:
        """Exact input-token count via Anthropic's count_tokens endpoint."""
        client = self._ensure_client()
        kwargs: dict[str, Any] = {
            "model": self._resolve_model(request),
            "messages": self._build_messages(request),
        }
        system = self._build_system(request)
        if system is not None:
            kwargs["system"] = system
        try:
            result = await client.messages.count_tokens(**kwargs)
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(f"Anthropic count_tokens failed: {exc}") from exc
        return int(result.input_tokens)

    # -- helpers ------------------------------------------------------------
    def _to_response(self, message: Any, model: str) -> ChatResponse:
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in message.content:
            btype = getattr(block, "type", None)
            if btype == "text":
                text_parts.append(block.text)
            elif btype == "tool_use":
                tool_calls.append(
                    ToolCall(name=block.name, arguments=dict(block.input or {}), id=block.id)
                )
        raw_usage = getattr(message, "usage", None)
        usage = Usage(
            input_tokens=getattr(raw_usage, "input_tokens", 0) or 0,
            output_tokens=getattr(raw_usage, "output_tokens", 0) or 0,
            cache_read_tokens=getattr(raw_usage, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(raw_usage, "cache_creation_input_tokens", 0) or 0,
        )
        return ChatResponse(
            text="".join(text_parts),
            provider=self.name,
            model=model,
            usage=usage,
            tool_calls=tool_calls,
            stop_reason=getattr(message, "stop_reason", None),
            raw=message,
        )
