"""Web skill: fetch a URL and return readable text.

Uses ``httpx`` for the request and a small, dependency-free HTML-to-text pass.
Guards: request timeout, a maximum response size, and a maximum returned length.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from typing import Any

import httpx

from .base import Skill

# Tags whose text content we drop entirely.
_SKIP_TAGS = {"script", "style", "noscript", "head", "template"}
_MAX_BYTES = 2_000_000  # 2 MB hard cap on downloaded content
_MAX_TEXT = 8_000  # characters returned to the model


class _TextExtractor(HTMLParser):
    """Collects visible text, skipping script/style/etc."""

    def __init__(self) -> None:
        super().__init__()
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: Any) -> None:  # noqa: ARG002
        if tag in _SKIP_TAGS:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            text = data.strip()
            if text:
                self._parts.append(text)

    @property
    def text(self) -> str:
        return re.sub(r"\n{3,}", "\n\n", "\n".join(self._parts)).strip()


def html_to_text(html: str) -> str:
    """Convert an HTML document to a compact plain-text representation."""
    extractor = _TextExtractor()
    extractor.feed(html)
    return extractor.text


class WebSkill(Skill):
    """Fetch a web page (GET) and return its text content."""

    name = "web_fetch"
    description = (
        "Fetch the contents of an HTTP(S) URL and return readable plain text. "
        "Use this to look up information from a web page."
    )
    parameters = {
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "The absolute http(s) URL to fetch.",
            }
        },
        "required": ["url"],
    }

    def __init__(self, timeout: float = 15.0) -> None:
        self.timeout = timeout

    async def run(self, args: dict[str, Any]) -> str:
        url = (args.get("url") or "").strip()
        if not url:
            return "Error: 'url' argument is required."
        if not url.startswith(("http://", "https://")):
            return "Error: only http(s) URLs are supported."

        try:
            async with httpx.AsyncClient(timeout=self.timeout, follow_redirects=True) as client:
                resp = await client.get(url, headers={"User-Agent": "ai-agents-framework/0.1"})
                resp.raise_for_status()
                raw = resp.content[:_MAX_BYTES]
        except httpx.HTTPError as exc:
            return f"Error fetching {url}: {exc}"

        content_type = resp.headers.get("content-type", "")
        body = raw.decode(resp.encoding or "utf-8", errors="replace")
        text = html_to_text(body) if "html" in content_type else body
        if len(text) > _MAX_TEXT:
            text = text[:_MAX_TEXT] + "\n... [truncated]"
        return text or "(no readable text content)"
