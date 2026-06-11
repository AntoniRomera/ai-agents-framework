"""Tests for core data types."""

from __future__ import annotations

from agents.types import (
    AgentResult,
    Message,
    Role,
    Step,
    StepKind,
    ToolCall,
    Usage,
)


def test_message_constructors_set_roles() -> None:
    assert Message.system("s").role is Role.SYSTEM
    assert Message.user("u").role is Role.USER
    assert Message.assistant("a").role is Role.ASSISTANT


def test_message_to_dict_omits_name_when_absent() -> None:
    assert Message.user("hi").to_dict() == {"role": "user", "content": "hi"}


def test_message_to_dict_includes_name_for_tool() -> None:
    msg = Message(Role.TOOL, "result", name="web_fetch")
    assert msg.to_dict() == {"role": "tool", "content": "result", "name": "web_fetch"}


def test_usage_total_and_addition() -> None:
    a = Usage(input_tokens=10, output_tokens=5, cache_read_tokens=2)
    b = Usage(input_tokens=3, output_tokens=7, cache_write_tokens=4)
    total = a + b
    assert a.total_tokens == 15
    assert total.input_tokens == 13
    assert total.output_tokens == 12
    assert total.cache_read_tokens == 2
    assert total.cache_write_tokens == 4
    assert total.total_tokens == 25


def test_tool_call_generates_unique_ids() -> None:
    c1 = ToolCall(name="x", arguments={})
    c2 = ToolCall(name="x", arguments={})
    assert c1.id != c2.id
    assert c1.id.startswith("call_")


def test_step_defaults() -> None:
    step = Step(prompt="do it")
    assert step.kind is StepKind.REASONING
    assert step.provider is None
    assert step.id.startswith("step_")


def test_agent_result_duration_uses_finished_at() -> None:
    result = AgentResult(task="t", output="o", started_at=100.0, finished_at=103.5)
    assert result.duration_s == 3.5
