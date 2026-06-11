"""Tests for skills: registry dispatch, files sandbox, web HTML extraction."""

from __future__ import annotations

import httpx
import respx

from agents.skills import FilesSkill, SkillRegistry, WebSkill, default_registry
from agents.skills.web import html_to_text
from agents.types import ToolCall

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class _EchoSkill(WebSkill):
    name = "echo"

    async def run(self, args):  # type: ignore[override]
        return f"echoed:{args.get('value')}"


def test_registry_register_and_lookup() -> None:
    reg = SkillRegistry()
    reg.register(_EchoSkill())
    assert "echo" in reg
    assert len(reg) == 1
    assert reg.names() == ["echo"]
    assert reg.get("echo") is not None
    assert reg.get("missing") is None


def test_registry_tool_specs_shape() -> None:
    reg = default_registry()
    specs = {s["name"]: s for s in reg.tool_specs()}
    assert "web_fetch" in specs
    assert "files" in specs
    assert specs["files"]["parameters"]["type"] == "object"


async def test_dispatch_runs_skill() -> None:
    reg = SkillRegistry()
    reg.register(_EchoSkill())
    call = ToolCall(name="echo", arguments={"value": "hi"})
    out = await reg.dispatch(call)
    assert out.result == "echoed:hi"
    assert out.is_error is False


async def test_dispatch_unknown_skill_marks_error() -> None:
    reg = SkillRegistry()
    call = ToolCall(name="nope", arguments={})
    out = await reg.dispatch(call)
    assert out.is_error is True
    assert "unknown skill" in out.result


async def test_dispatch_captures_skill_exception() -> None:
    class _Boom(_EchoSkill):
        name = "boom"

        async def run(self, args):  # type: ignore[override]
            raise RuntimeError("kaboom")

    reg = SkillRegistry()
    reg.register(_Boom())
    out = await reg.dispatch(ToolCall(name="boom", arguments={}))
    assert out.is_error is True
    assert "kaboom" in out.result


# ---------------------------------------------------------------------------
# Files skill (sandbox)
# ---------------------------------------------------------------------------


async def test_files_write_then_read(tmp_path) -> None:
    skill = FilesSkill(workspace=str(tmp_path))
    write = await skill.run({"operation": "write", "path": "a.txt", "content": "hello"})
    assert "Wrote 5 bytes" in write
    read = await skill.run({"operation": "read", "path": "a.txt"})
    assert read == "hello"


async def test_files_list(tmp_path) -> None:
    skill = FilesSkill(workspace=str(tmp_path))
    await skill.run({"operation": "write", "path": "x.txt", "content": "1"})
    await skill.run({"operation": "write", "path": "sub/y.txt", "content": "2"})
    listing = await skill.run({"operation": "list", "path": "."})
    assert "x.txt" in listing
    assert "sub/" in listing


async def test_files_read_missing_file(tmp_path) -> None:
    skill = FilesSkill(workspace=str(tmp_path))
    out = await skill.run({"operation": "read", "path": "ghost.txt"})
    assert "is not a file" in out


async def test_files_path_traversal_blocked(tmp_path) -> None:
    skill = FilesSkill(workspace=str(tmp_path))
    out = await skill.run({"operation": "read", "path": "../../etc/passwd"})
    assert "escapes the workspace sandbox" in out


async def test_files_unknown_operation(tmp_path) -> None:
    skill = FilesSkill(workspace=str(tmp_path))
    out = await skill.run({"operation": "delete", "path": "a.txt"})
    assert "unknown operation" in out


async def test_files_missing_operation(tmp_path) -> None:
    skill = FilesSkill(workspace=str(tmp_path))
    out = await skill.run({"path": "a.txt"})
    assert "'operation' is required" in out


# ---------------------------------------------------------------------------
# Web skill
# ---------------------------------------------------------------------------


def test_html_to_text_strips_scripts_and_style() -> None:
    html = (
        "<html><head><style>.x{color:red}</style></head>"
        "<body><h1>Title</h1><script>evil()</script><p>Body text</p></body></html>"
    )
    text = html_to_text(html)
    assert "Title" in text
    assert "Body text" in text
    assert "evil" not in text
    assert "color:red" not in text


async def test_web_rejects_non_http_url() -> None:
    skill = WebSkill()
    out = await skill.run({"url": "ftp://example.com"})
    assert "only http(s) URLs are supported" in out


async def test_web_requires_url() -> None:
    skill = WebSkill()
    out = await skill.run({})
    assert "'url' argument is required" in out


@respx.mock
async def test_web_fetch_extracts_text() -> None:
    respx.get("https://example.com/page").mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/html"},
            html="<html><body><p>Hello from the web</p></body></html>",
        )
    )
    skill = WebSkill()
    out = await skill.run({"url": "https://example.com/page"})
    assert "Hello from the web" in out


@respx.mock
async def test_web_fetch_handles_http_error() -> None:
    respx.get("https://example.com/boom").mock(return_value=httpx.Response(500))
    skill = WebSkill()
    out = await skill.run({"url": "https://example.com/boom"})
    assert out.startswith("Error fetching")


@respx.mock
async def test_web_fetch_returns_plain_text_passthrough() -> None:
    respx.get("https://example.com/raw").mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/plain"},
            text="raw plain content",
        )
    )
    skill = WebSkill()
    out = await skill.run({"url": "https://example.com/raw"})
    assert "raw plain content" in out
