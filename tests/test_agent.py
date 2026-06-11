"""Tests for the high-level Agent wrapper."""

from __future__ import annotations

from agents.agent import Agent
from agents.config import Settings
from agents.memory import InMemoryStore
from agents.orchestrator import Orchestrator
from agents.router import Router
from agents.skills import SkillRegistry
from agents.tracing import Tracer
from agents.types import StepKind

from .conftest import FakeProvider, make_response


def _orchestrator(provider: FakeProvider) -> Orchestrator:
    settings = Settings(memory_backend="memory")
    return Orchestrator(
        settings=settings,
        router=Router(providers={provider.name: provider}, settings=settings),
        skills=SkillRegistry(),
        memory=InMemoryStore(),
        tracer=Tracer(),
    )


def test_agent_default_namespace_derived_from_name() -> None:
    agent = Agent("researcher", orchestrator=_orchestrator(FakeProvider("anthropic")))
    assert agent.namespace == "agent:researcher"


async def test_agent_run_returns_result() -> None:
    provider = FakeProvider("anthropic", responses=[make_response("done")])
    agent = Agent("worker", system="be helpful", orchestrator=_orchestrator(provider))
    result = await agent.run("do the thing")
    assert result.output == "done"
    # The agent's system prompt is forwarded to the provider request.
    assert provider.requests[0].system == "be helpful"


async def test_agent_history_is_namespaced() -> None:
    provider = FakeProvider("anthropic", responses=[make_response("hi")])
    agent = Agent("nina", orchestrator=_orchestrator(provider))
    await agent.run("hello")
    history = await agent.history()
    assert [m.content for m in history] == ["hello", "hi"]


async def test_agent_uses_default_kind() -> None:
    provider = FakeProvider("gemini", responses=[make_response("cheap")])
    agent = Agent(
        "budget",
        orchestrator=_orchestrator(provider),
        default_kind=StepKind.CHEAP,
    )
    result = await agent.run("summarize")
    assert result.output == "cheap"
