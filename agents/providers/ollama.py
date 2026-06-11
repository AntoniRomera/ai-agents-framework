"""Ollama provider (fully local, offline-capable).

Talks to a local Ollama server over HTTP using ``httpx``. ``available()`` does a
fast health check against ``/api/tags``; ``chat``/``stream`` use ``/api/chat``.
No API key is required, so this provider works offline against any running
Ollama instance.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from ..config import Settings
from ..errors import ProviderError
from ..types import ChatRequest, ChatResponse, Role, Usage
from .base import BaseProvider

_ROLE_MAP = {
    Role.SYSTEM: "system",
    Role.USER: "user",
    Role.ASSISTANT: "assistant",
    Role.TOOL: "tool",
}


class OllamaProvider(BaseProvider):
    """Local LLM provider backed by an Ollama server."""

    name = "ollama"

    def __init__(self, settings: Settings, timeout: float = 120.0) -> None:
        super().__init__(settings)
        self.timeout = timeout
        self._available_cache: bool | None = None

    @property
    def host(self) -> str:
        return self.settings.ollama_host.rstrip("/")

    def available(self) -> bool:
        """Synchronous best-effort health check against ``/api/tags``."""
        if self._available_cache is not None:
            return self._available_cache
        try:
            resp = httpx.get(f"{self.host}/api/tags", timeout=2.0)
            self._available_cache = resp.status_code == 200
        except (httpx.HTTPError, OSError):
            self._available_cache = False
        return self._available_cache

    async def health(self) -> bool:
        """Async health check; also refreshes the cached availability flag."""
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                resp = await client.get(f"{self.host}/api/tags")
                ok = resp.status_code == 200
        except (httpx.HTTPError, OSError):
            ok = False
        self._available_cache = ok
        return ok

    def _resolve_model(self, request: ChatRequest) -> str:
        return request.model or self.settings.ollama_model

    def _build_messages(self, request: ChatRequest) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        if request.system:
            messages.append({"role": "system", "content": request.system})
        for m in request.messages:
            messages.append({"role": _ROLE_MAP.get(m.role, "user"), "content": m.content})
        return messages

    async def chat(self, request: ChatRequest) -> ChatResponse:
        model = self._resolve_model(request)
        payload = {
            "model": model,
            "messages": self._build_messages(request),
            "stream": False,
            "options": {"num_predict": request.max_tokens},
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(f"{self.host}/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as exc:
            raise ProviderError(f"Ollama chat failed: {exc}") from exc

        text = (data.get("message") or {}).get("content", "")
        usage = Usage(
            input_tokens=data.get("prompt_eval_count", 0) or 0,
            output_tokens=data.get("eval_count", 0) or 0,
        )
        return ChatResponse(
            text=text,
            provider=self.name,
            model=model,
            usage=usage,
            stop_reason=data.get("done_reason"),
            raw=data,
        )

    async def stream(self, request: ChatRequest) -> AsyncIterator[str]:
        model = self._resolve_model(request)
        payload = {
            "model": model,
            "messages": self._build_messages(request),
            "stream": True,
            "options": {"num_predict": request.max_tokens},
        }
        try:
            async with (
                httpx.AsyncClient(timeout=self.timeout) as client,
                client.stream("POST", f"{self.host}/api/chat", json=payload) as resp,
            ):
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    chunk = json.loads(line)
                    piece = (chunk.get("message") or {}).get("content", "")
                    if piece:
                        yield piece
        except httpx.HTTPError as exc:
            raise ProviderError(f"Ollama stream failed: {exc}") from exc
