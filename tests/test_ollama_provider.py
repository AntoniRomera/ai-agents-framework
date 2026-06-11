"""Tests for the Ollama provider using mocked HTTP (respx)."""

from __future__ import annotations

import httpx
import pytest
import respx

from agents.config import Settings
from agents.errors import ProviderError
from agents.providers.ollama import OllamaProvider
from agents.types import ChatRequest, Message

HOST = "http://localhost:11434"


def _provider() -> OllamaProvider:
    return OllamaProvider(Settings(ollama_host=HOST, ollama_model="llama3.1"))


@respx.mock
def test_available_true_when_tags_ok() -> None:
    respx.get(f"{HOST}/api/tags").mock(return_value=httpx.Response(200, json={"models": []}))
    assert _provider().available() is True


@respx.mock
def test_available_false_on_connection_error() -> None:
    respx.get(f"{HOST}/api/tags").mock(side_effect=httpx.ConnectError("down"))
    assert _provider().available() is False


@respx.mock
async def test_chat_parses_response_and_usage() -> None:
    respx.post(f"{HOST}/api/chat").mock(
        return_value=httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": "hello back"},
                "prompt_eval_count": 12,
                "eval_count": 7,
                "done_reason": "stop",
            },
        )
    )
    provider = _provider()
    resp = await provider.chat(ChatRequest(messages=[Message.user("hello")]))
    assert resp.text == "hello back"
    assert resp.provider == "ollama"
    assert resp.usage.input_tokens == 12
    assert resp.usage.output_tokens == 7
    assert resp.stop_reason == "stop"


@respx.mock
async def test_chat_includes_system_message() -> None:
    route = respx.post(f"{HOST}/api/chat").mock(
        return_value=httpx.Response(200, json={"message": {"content": "ok"}})
    )
    provider = _provider()
    await provider.chat(ChatRequest(messages=[Message.user("hi")], system="be terse"))
    sent = route.calls.last.request
    import json

    body = json.loads(sent.content)
    assert body["messages"][0] == {"role": "system", "content": "be terse"}
    assert body["model"] == "llama3.1"


@respx.mock
async def test_chat_raises_provider_error_on_http_failure() -> None:
    respx.post(f"{HOST}/api/chat").mock(return_value=httpx.Response(500))
    provider = _provider()
    with pytest.raises(ProviderError):
        await provider.chat(ChatRequest(messages=[Message.user("hi")]))


@respx.mock
async def test_stream_yields_chunks() -> None:
    lines = (
        '{"message": {"content": "Hel"}}\n'
        '{"message": {"content": "lo"}}\n'
        '{"message": {"content": ""}, "done": true}\n'
    )
    respx.post(f"{HOST}/api/chat").mock(return_value=httpx.Response(200, text=lines))
    provider = _provider()
    chunks = [c async for c in provider.stream(ChatRequest(messages=[Message.user("hi")]))]
    assert "".join(chunks) == "Hello"
