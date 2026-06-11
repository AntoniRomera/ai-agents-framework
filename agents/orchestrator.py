"""The orchestrator: plan and run multi-step agent tasks.

For each step it: trims context to the token budget, routes to the best available
provider, runs the chat (executing any requested skills/tools in a bounded loop),
persists messages to memory, and emits a structured trace record. It also
supports sub-agent delegation via :meth:`Orchestrator.delegate`.
"""

from __future__ import annotations

import time

from .config import Settings, get_settings
from .context import trim_messages
from .memory import MemoryStore, build_memory
from .router import Router
from .skills import SkillRegistry, default_registry
from .tracing import Tracer, TraceRecord
from .types import (
    AgentResult,
    ChatRequest,
    ChatResponse,
    Message,
    Role,
    Step,
    StepKind,
    StepResult,
    ToolCall,
    Usage,
)

# Safety bound on the tool-execution loop within a single step.
_MAX_TOOL_ITERATIONS = 5


class Orchestrator:
    """Drives task execution across providers, skills and memory."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        router: Router | None = None,
        skills: SkillRegistry | None = None,
        memory: MemoryStore | None = None,
        tracer: Tracer | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.router = router or Router(settings=self.settings)
        self.skills = skills if skills is not None else default_registry(self.settings)
        self.memory = memory or build_memory(self.settings)
        self.tracer = tracer or Tracer(trace_file=self.settings.trace_file)

    # -- public API ---------------------------------------------------------
    async def run_task(
        self,
        task: str,
        *,
        namespace: str = "default",
        system: str | None = None,
        kind: StepKind = StepKind.REASONING,
        provider: str | None = None,
        use_tools: bool = True,
    ) -> AgentResult:
        """Run a single-step task (the common case) and return the result."""
        step = Step(prompt=task, kind=kind, provider=provider, system=system)
        return await self.run_steps(task, [step], namespace=namespace, use_tools=use_tools)

    async def run_steps(
        self,
        task: str,
        steps: list[Step],
        *,
        namespace: str = "default",
        use_tools: bool = True,
    ) -> AgentResult:
        """Run an ordered list of steps, threading prior output into context."""
        result = AgentResult(task=task, output="")
        for step in steps:
            step_result = await self._run_step(step, namespace=namespace, use_tools=use_tools)
            result.steps.append(step_result)
            result.usage = result.usage + step_result.response.usage
        result.output = result.steps[-1].response.text if result.steps else ""
        result.finished_at = time.time()
        return result

    async def delegate(
        self,
        prompt: str,
        *,
        kind: StepKind = StepKind.CHEAP,
        namespace: str = "subagent",
        system: str | None = None,
    ) -> ChatResponse:
        """Run a sub-agent step in isolation and return its raw response.

        Sub-agents get their own namespace so their scratch conversation does not
        pollute the parent agent's memory.
        """
        step = Step(prompt=prompt, kind=kind, system=system)
        step_result = await self._run_step(step, namespace=namespace, use_tools=True)
        return step_result.response

    # -- internals ----------------------------------------------------------
    async def _run_step(self, step: Step, *, namespace: str, use_tools: bool) -> StepResult:
        provider = self.router.route(step.kind, provider_override=step.provider)

        # Persist the user turn, then load the trimmed conversation context.
        user_msg = Message(Role.USER, step.prompt)
        await self.memory.append(namespace, user_msg)
        history = await self.memory.load(namespace)
        history = trim_messages(history, self.settings.token_budget, system=step.system)

        tools = self.skills.tool_specs() if (use_tools and len(self.skills)) else None
        request = ChatRequest(
            messages=history,
            system=step.system,
            tools=tools,
            effort="high" if step.kind in (StepKind.REASONING, StepKind.CODE) else "medium",
        )

        started = time.perf_counter()
        error: str | None = None
        executed_calls: list[ToolCall] = []
        try:
            response = await self._chat_with_tools(provider, request, namespace, executed_calls)
        except Exception as exc:  # noqa: BLE001 - trace then re-raise
            latency_ms = (time.perf_counter() - started) * 1000
            error = str(exc)
            self.tracer.record(
                TraceRecord(
                    step_id=step.id,
                    kind=step.kind.value,
                    provider=provider.name,
                    model=request.model or "?",
                    latency_ms=latency_ms,
                    error=error,
                )
            )
            raise

        latency_ms = (time.perf_counter() - started) * 1000

        # Persist the assistant turn.
        await self.memory.append(namespace, Message(Role.ASSISTANT, response.text))

        self.tracer.record(
            TraceRecord(
                step_id=step.id,
                kind=step.kind.value,
                provider=response.provider,
                model=response.model,
                latency_ms=latency_ms,
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                tool_calls=[c.name for c in executed_calls],
            )
        )

        return StepResult(
            step=step,
            response=response,
            latency_ms=latency_ms,
            tool_calls=executed_calls,
        )

    async def _chat_with_tools(
        self,
        provider,  # noqa: ANN001 - duck-typed Provider
        request: ChatRequest,
        namespace: str,
        executed_calls: list[ToolCall],
    ) -> ChatResponse:
        """Run the chat, executing skill/tool calls until the model is done.

        Only providers that emit ``tool_calls`` (currently Anthropic) drive the
        loop; others return after one call. Usage is accumulated across turns.
        """
        messages = list(request.messages)
        total_usage = Usage()
        last_response: ChatResponse | None = None

        for _ in range(_MAX_TOOL_ITERATIONS):
            turn_request = ChatRequest(
                messages=messages,
                system=request.system,
                model=request.model,
                max_tokens=request.max_tokens,
                tools=request.tools,
                effort=request.effort,
            )
            response = await provider.chat(turn_request)
            total_usage = total_usage + response.usage
            last_response = response

            if not response.tool_calls:
                break

            # Record the assistant's tool-call turn for context continuity.
            if response.text:
                messages.append(Message(Role.ASSISTANT, response.text))

            # Execute each requested skill and append results.
            for call in response.tool_calls:
                await self.skills.dispatch(call)
                executed_calls.append(call)
                messages.append(
                    Message(
                        Role.TOOL,
                        f"[{call.name}] {call.result}",
                        name=call.name,
                    )
                )

        assert last_response is not None
        last_response.usage = total_usage
        return last_response
