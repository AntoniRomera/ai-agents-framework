"""Google Gemini provider.

Uses ``google-generativeai``. Gemini's SDK is synchronous, so calls are run in a
thread executor to keep the framework's async surface intact. Implicit caching is
left enabled (it requires no client-side configuration).

Graceful degradation: if the package is missing or ``GEMINI_API_KEY`` is absent,
``available()`` returns ``False`` and the package still imports.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from ..config import Settings
from ..errors import ProviderError, ProviderUnavailable
from ..types import ChatRequest, ChatResponse, Role, Usage
from .base import BaseProvider

try:
    import google.generativeai as genai

    _IMPORT_OK = True
except ImportError:  # pragma: no cover - only without the dep installed
    genai = None  # type: ignore[assignment]
    _IMPORT_OK = False


# Gemini uses "model" for assistant turns and "user" for everything else.
_ROLE_MAP = {
    Role.ASSISTANT: "model",
    Role.USER: "user",
    Role.TOOL: "user",
}


class GeminiProvider(BaseProvider):
    """Gemini-backed provider."""

    name = "gemini"

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self._configured = False

    def available(self) -> bool:
        return _IMPORT_OK and bool(self.settings.gemini_api_key)

    def _ensure_configured(self) -> None:
        if not self.available():
            raise ProviderUnavailable(
                "GeminiProvider requires 'google-generativeai' and GEMINI_API_KEY."
            )
        if not self._configured:
            genai.configure(api_key=self.settings.gemini_api_key)
            self._configured = True

    def _resolve_model(self, request: ChatRequest) -> str:
        if request.model:
            return request.model
        return self.settings.gemini_flash_model

    def _build_contents(self, request: ChatRequest) -> list[dict[str, Any]]:
        contents: list[dict[str, Any]] = []
        for m in request.messages:
            if m.role == Role.SYSTEM:
                continue
            contents.append({"role": _ROLE_MAP.get(m.role, "user"), "parts": [m.content]})
        if not contents:
            contents.append({"role": "user", "parts": [""]})
        return contents

    def _sync_chat(self, request: ChatRequest, model_name: str) -> Any:
        self._ensure_configured()
        model = genai.GenerativeModel(
            model_name=model_name,
            system_instruction=request.system or None,
        )
        return model.generate_content(
            self._build_contents(request),
            generation_config={"max_output_tokens": request.max_tokens},
        )

    async def chat(self, request: ChatRequest) -> ChatResponse:
        if not self.available():
            raise ProviderUnavailable(
                "GeminiProvider requires 'google-generativeai' and GEMINI_API_KEY."
            )
        model_name = self._resolve_model(request)
        try:
            result = await asyncio.to_thread(self._sync_chat, request, model_name)
        except ProviderUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001 - normalize SDK errors
            raise ProviderError(f"Gemini chat failed: {exc}") from exc
        return self._to_response(result, model_name)

    async def stream(self, request: ChatRequest) -> AsyncIterator[str]:
        # The Gemini SDK streams synchronously; pull the whole iterator in a
        # thread and re-yield. For a portfolio framework this keeps the public
        # async contract without a bespoke bridge.
        if not self.available():
            raise ProviderUnavailable(
                "GeminiProvider requires 'google-generativeai' and GEMINI_API_KEY."
            )
        model_name = self._resolve_model(request)

        def _collect() -> list[str]:
            self._ensure_configured()
            model = genai.GenerativeModel(
                model_name=model_name,
                system_instruction=request.system or None,
            )
            chunks: list[str] = []
            for chunk in model.generate_content(
                self._build_contents(request),
                generation_config={"max_output_tokens": request.max_tokens},
                stream=True,
            ):
                if getattr(chunk, "text", None):
                    chunks.append(chunk.text)
            return chunks

        try:
            chunks = await asyncio.to_thread(_collect)
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(f"Gemini stream failed: {exc}") from exc
        for c in chunks:
            yield c

    def _to_response(self, result: Any, model: str) -> ChatResponse:
        text = getattr(result, "text", "") or ""
        meta = getattr(result, "usage_metadata", None)
        usage = Usage(
            input_tokens=getattr(meta, "prompt_token_count", 0) or 0,
            output_tokens=getattr(meta, "candidates_token_count", 0) or 0,
        )
        return ChatResponse(
            text=text,
            provider=self.name,
            model=model,
            usage=usage,
            raw=result,
        )
