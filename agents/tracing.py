"""Structured per-step tracing (the observability layer).

The :class:`Tracer` emits one structured record per orchestrator step to the
stdlib :mod:`logging` system and, when ``AGENTS_TRACE_FILE`` is configured, to a
JSONL trace file. No external tracing dependency is required, which keeps the
framework runnable fully offline.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Any

logger = logging.getLogger("agents.trace")


@dataclass
class TraceRecord:
    """A single structured trace event."""

    step_id: str
    kind: str
    provider: str
    model: str
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    tool_calls: list[str] = field(default_factory=list)
    error: str | None = None
    timestamp: float = field(default_factory=time.time)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


class Tracer:
    """Collects trace records, logs them, and optionally writes JSONL."""

    def __init__(self, trace_file: str | None = None) -> None:
        self.trace_file = trace_file
        self.records: list[TraceRecord] = []

    def record(self, record: TraceRecord) -> None:
        """Persist a single trace record."""
        self.records.append(record)
        if record.error:
            logger.warning(
                "step=%s provider=%s model=%s latency=%.1fms ERROR=%s",
                record.step_id,
                record.provider,
                record.model,
                record.latency_ms,
                record.error,
            )
        else:
            logger.info(
                "step=%s kind=%s provider=%s model=%s latency=%.1fms in=%d out=%d tools=%s",
                record.step_id,
                record.kind,
                record.provider,
                record.model,
                record.latency_ms,
                record.input_tokens,
                record.output_tokens,
                ",".join(record.tool_calls) or "-",
            )
        if self.trace_file:
            self._append_jsonl(record)

    def _append_jsonl(self, record: TraceRecord) -> None:
        try:
            with open(self.trace_file, "a", encoding="utf-8") as fh:  # type: ignore[arg-type]
                fh.write(record.to_json() + "\n")
        except OSError as exc:  # pragma: no cover - filesystem edge case
            logger.error("failed to write trace file %s: %s", self.trace_file, exc)

    def summary(self) -> dict[str, Any]:
        """Aggregate counters across all collected records."""
        return {
            "steps": len(self.records),
            "input_tokens": sum(r.input_tokens for r in self.records),
            "output_tokens": sum(r.output_tokens for r in self.records),
            "errors": sum(1 for r in self.records if r.error),
            "total_latency_ms": sum(r.latency_ms for r in self.records),
        }
