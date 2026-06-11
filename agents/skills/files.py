"""Files skill: sandboxed read / write / list within a workspace directory.

All paths are resolved relative to a workspace root and validated to prevent
path traversal outside it. The model passes ``operation`` (read|write|list) plus
the relevant arguments.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .base import Skill

_MAX_WRITE = 1_000_000  # 1 MB per write
_MAX_READ = 200_000  # characters returned per read


class FilesSkill(Skill):
    """Read, write, and list files inside a sandboxed workspace."""

    name = "files"
    description = (
        "Read, write, or list files within the agent's workspace directory. "
        "Operations: 'read' (returns file contents), 'write' (creates/overwrites "
        "a file), 'list' (lists files under a directory). Paths are relative to "
        "the workspace and cannot escape it."
    )
    parameters = {
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "enum": ["read", "write", "list"],
                "description": "The file operation to perform.",
            },
            "path": {
                "type": "string",
                "description": "Workspace-relative path (file for read/write, dir for list).",
            },
            "content": {
                "type": "string",
                "description": "Content to write (only for the 'write' operation).",
            },
        },
        "required": ["operation", "path"],
    }

    def __init__(self, workspace: str | None = None) -> None:
        self.workspace = Path(workspace or os.getcwd()).resolve()

    def _resolve(self, rel: str) -> Path | None:
        """Resolve ``rel`` under the workspace, or ``None`` if it escapes it."""
        candidate = (self.workspace / rel).resolve()
        try:
            candidate.relative_to(self.workspace)
        except ValueError:
            return None
        return candidate

    async def run(self, args: dict[str, Any]) -> str:
        operation = (args.get("operation") or "").strip().lower()
        rel = (args.get("path") or "").strip()
        if not operation:
            return "Error: 'operation' is required (read|write|list)."
        if rel in ("", None):
            rel = "."

        target = self._resolve(rel)
        if target is None:
            return f"Error: path {rel!r} escapes the workspace sandbox."

        if operation == "read":
            return self._read(target, rel)
        if operation == "write":
            return self._write(target, rel, args.get("content", ""))
        if operation == "list":
            return self._list(target, rel)
        return f"Error: unknown operation {operation!r}."

    def _read(self, target: Path, rel: str) -> str:
        if not target.is_file():
            return f"Error: {rel!r} is not a file."
        try:
            text = target.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return f"Error reading {rel!r}: {exc}"
        if len(text) > _MAX_READ:
            text = text[:_MAX_READ] + "\n... [truncated]"
        return text

    def _write(self, target: Path, rel: str, content: str) -> str:
        if len(content) > _MAX_WRITE:
            return f"Error: content exceeds the {_MAX_WRITE}-byte write limit."
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        except OSError as exc:
            return f"Error writing {rel!r}: {exc}"
        return f"Wrote {len(content)} bytes to {rel}."

    def _list(self, target: Path, rel: str) -> str:
        if not target.exists():
            return f"Error: {rel!r} does not exist."
        if target.is_file():
            return rel
        try:
            entries = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())
        except OSError as exc:
            return f"Error listing {rel!r}: {exc}"
        return "\n".join(entries) if entries else "(empty directory)"
