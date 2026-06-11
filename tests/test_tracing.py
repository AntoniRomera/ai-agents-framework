"""Tests for the tracing / observability layer."""

from __future__ import annotations

import json

from agents.tracing import Tracer, TraceRecord


def _record(**overrides) -> TraceRecord:
    base = {
        "step_id": "step_1",
        "kind": "reasoning",
        "provider": "anthropic",
        "model": "claude-opus-4-8",
        "latency_ms": 12.5,
        "input_tokens": 10,
        "output_tokens": 4,
    }
    base.update(overrides)
    return TraceRecord(**base)


def test_record_appends_to_memory() -> None:
    tracer = Tracer()
    tracer.record(_record())
    assert len(tracer.records) == 1


def test_summary_aggregates_counters() -> None:
    tracer = Tracer()
    tracer.record(_record(input_tokens=10, output_tokens=4, latency_ms=10))
    tracer.record(_record(step_id="step_2", input_tokens=5, output_tokens=6, latency_ms=20))
    tracer.record(_record(step_id="step_3", error="boom", latency_ms=5))
    summary = tracer.summary()
    assert summary["steps"] == 3
    assert summary["input_tokens"] == 25
    assert summary["output_tokens"] == 14
    assert summary["errors"] == 1
    assert summary["total_latency_ms"] == 35


def test_trace_record_to_json_roundtrip() -> None:
    rec = _record(tool_calls=["web_fetch"])
    data = json.loads(rec.to_json())
    assert data["provider"] == "anthropic"
    assert data["tool_calls"] == ["web_fetch"]


def test_jsonl_file_is_written(tmp_path) -> None:
    path = tmp_path / "trace.jsonl"
    tracer = Tracer(trace_file=str(path))
    tracer.record(_record())
    tracer.record(_record(step_id="step_2"))
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["step_id"] == "step_1"
