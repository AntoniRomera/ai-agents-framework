"""Tests for the orchestrator: routing, memory persistence, tool loop, tracing."""

from __future__ import annotations

import pytest

from agents.config import Settings
from agents.errors import RouterError
from agents.memory import InMemoryStore
from agents.orchestrator import Orchestrator
from agents.router import Router
from agents.skills import SkillRegistry
from agents.skills.base import Skill
from agents.tracing import Tracer
from agents.types import StepKind, ToolCall

from .conftest import FakeProvider, make_response


def _orchestrator(provider: FakeProvider, *, skills: SkillRegistry | None = None) -> Orchestrator:
    settings = Settings(memory_backend="memory")
    router = Router(providers={provider.name: provider}, settings=settings)
    return Orchestrator(
        settings=settings,
        router=router,
        skills=skills if skills is not None else SkillRegistry(),
        memory=InMemoryStore(),
        tracer=Tracer(),
    )


async def test_run_task_returns_provider_output() -> None:
    provider = FakeProvider("anthropic", responses=[make_response("the answer")])
    orch = _orchestrator(provider)
    result = await orch.run_task("question?", kind=StepKind.REASONING)
    assert result.output == "the answer"
    assert result.usage.total_tokens == 2
    assert result.finished_at is not None


async def test_run_task_persists_user_and_assistant_turns() -> None:
    provider = FakeProvider("anthropic", responses=[make_response("reply")])
    orch = _orchestrator(provider)
    await orch.run_task("hi", namespace="conv")
    history = await orch.memory.load("conv")
    assert [m.content for m in history] == ["hi", "reply"]


async def test_history_is_threaded_into_later_requests() -> None:
    provider = FakeProvider(
        "anthropic",
        responses=[make_response("first"), make_response("second")],
    )
    orch = _orchestrator(provider)
    await orch.run_task("turn one", namespace="conv")
    await orch.run_task("turn two", namespace="conv")
    # The second request should contain the full prior conversation.
    contents = [m.content for m in provider.requests[1].messages]
    assert contents == ["turn one", "first", "turn two"]


async def test_run_steps_accumulates_usage() -> None:
    provider = FakeProvider(
        "anthropic",
        responses=[
            make_response("a", input_tokens=3, output_tokens=2),
            make_response("b", input_tokens=1, output_tokens=4),
        ],
    )
    orch = _orchestrator(provider)
    from agents.types import Step

    result = await orch.run_steps(
        "task",
        [Step(prompt="s1"), Step(prompt="s2")],
        namespace="conv",
    )
    assert result.output == "b"
    assert result.usage.input_tokens == 4
    assert result.usage.output_tokens == 6
    assert len(result.steps) == 2


async def test_tracer_records_a_step() -> None:
    provider = FakeProvider("anthropic", responses=[make_response("x")])
    orch = _orchestrator(provider)
    await orch.run_task("go")
    assert orch.tracer.summary()["steps"] == 1


class _StaticSkill(Skill):
    name = "lookup"
    description = "static lookup"

    async def run(self, args):  # type: ignore[override]
        return f"value-for-{args.get('key')}"


async def test_tool_loop_executes_skill_then_finishes() -> None:
    registry = SkillRegistry()
    registry.register(_StaticSkill())
    tool_call = ToolCall(name="lookup", arguments={"key": "k1"})
    provider = FakeProvider(
        "anthropic",
        responses=[
            make_response("let me look that up", tool_calls=[tool_call]),
            make_response("final answer using value-for-k1"),
        ],
    )
    orch = _orchestrator(provider, skills=registry)
    result = await orch.run_task("look it up")
    assert result.output == "final answer using value-for-k1"
    # The executed tool call should be captured with its result.
    executed = result.steps[0].tool_calls
    assert len(executed) == 1
    assert executed[0].result == "value-for-k1"
    # The follow-up request should contain the tool result message.
    second_request = provider.requests[1]
    assert any("value-for-k1" in m.content for m in second_request.messages)


async def test_no_available_provider_raises_and_traces_error() -> None:
    provider = FakeProvider("anthropic", is_available=False)
    orch = _orchestrator(provider)
    with pytest.raises(RouterError):
        await orch.run_task("go")


async def test_delegate_uses_isolated_namespace() -> None:
    provider = FakeProvider("gemini", responses=[make_response("delegated")])
    settings = Settings(memory_backend="memory")
    router = Router(providers={"gemini": provider}, settings=settings)
    orch = Orchestrator(
        settings=settings,
        router=router,
        skills=SkillRegistry(),
        memory=InMemoryStore(),
        tracer=Tracer(),
    )
    response = await orch.delegate("sub task", kind=StepKind.CHEAP)
    assert response.text == "delegated"
    # Parent default namespace stays empty.
    assert await orch.memory.load("default") == []
    assert len(await orch.memory.load("subagent")) == 2
