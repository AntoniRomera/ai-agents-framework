"""Skill registry: register, look up, and dispatch skills.

The registry produces provider-agnostic tool specs (consumed by the providers)
and dispatches :class:`~agents.types.ToolCall`s to the matching skill handler,
capturing errors as tool-result errors rather than crashing the run.
"""

from __future__ import annotations

from typing import Any

from ..errors import SkillError
from ..types import ToolCall
from .base import Skill


class SkillRegistry:
    """Holds skills and routes tool calls to them."""

    def __init__(self) -> None:
        self._skills: dict[str, Skill] = {}

    def register(self, skill: Skill) -> Skill:
        """Register a skill, returning it for convenient chaining."""
        if not skill.name:
            raise SkillError("Skill must define a non-empty name.")
        self._skills[skill.name] = skill
        return skill

    def unregister(self, name: str) -> None:
        self._skills.pop(name, None)

    def get(self, name: str) -> Skill | None:
        return self._skills.get(name)

    def names(self) -> list[str]:
        return sorted(self._skills)

    def __contains__(self, name: object) -> bool:
        return name in self._skills

    def __len__(self) -> int:
        return len(self._skills)

    def tool_specs(self) -> list[dict[str, Any]]:
        """Return tool specs for every registered skill."""
        return [s.to_tool_spec() for s in self._skills.values()]

    async def dispatch(self, call: ToolCall) -> ToolCall:
        """Execute the skill named by ``call`` and populate its result in place.

        Errors are captured on the returned :class:`ToolCall` (``is_error=True``)
        so the orchestrator can feed them back to the model.
        """
        skill = self._skills.get(call.name)
        if skill is None:
            call.result = f"Error: unknown skill {call.name!r}."
            call.is_error = True
            return call
        try:
            call.result = await skill.run(call.arguments)
            call.is_error = False
        except Exception as exc:  # noqa: BLE001 - surface as a tool error
            call.result = f"Error running skill {call.name!r}: {exc}"
            call.is_error = True
        return call
