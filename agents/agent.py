"""High-level single-agent abstraction.

An :class:`Agent` bundles a name, a system prompt, a default step kind, and a
memory namespace, then offers a thin :meth:`run` over the orchestrator. Use it
when you want a named, reusable agent rather than driving the orchestrator
directly.
"""

from __future__ import annotations

from .orchestrator import Orchestrator
from .types import AgentResult, StepKind


class Agent:
    """A named agent with a persona and its own memory namespace."""

    def __init__(
        self,
        name: str,
        *,
        system: str | None = None,
        orchestrator: Orchestrator | None = None,
        default_kind: StepKind = StepKind.REASONING,
        namespace: str | None = None,
    ) -> None:
        self.name = name
        self.system = system
        self.orchestrator = orchestrator or Orchestrator()
        self.default_kind = default_kind
        # Namespace isolates this agent's memory from others sharing a backend.
        self.namespace = namespace or f"agent:{name}"

    async def run(
        self,
        task: str,
        *,
        kind: StepKind | None = None,
        provider: str | None = None,
        use_tools: bool = True,
    ) -> AgentResult:
        """Run a task as this agent and return the aggregate result."""
        return await self.orchestrator.run_task(
            task,
            namespace=self.namespace,
            system=self.system,
            kind=kind or self.default_kind,
            provider=provider,
            use_tools=use_tools,
        )

    async def history(self, limit: int | None = None):
        """Return this agent's persisted conversation history."""
        return await self.orchestrator.memory.load(self.namespace, limit=limit)

    def __repr__(self) -> str:
        return f"<Agent name={self.name!r} namespace={self.namespace!r}>"
