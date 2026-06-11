"""Skill base class / protocol.

A *skill* is a self-contained, testable tool the agent can call. Each skill
declares a name, a human description, and a JSON-schema describing its input;
:meth:`run` executes it asynchronously and returns a string result.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class Skill(ABC):
    """Abstract base for all skills."""

    #: Unique, snake_case skill name (used as the tool name for providers).
    name: str = "skill"
    #: Description shown to the model so it knows when to call the skill.
    description: str = ""
    #: JSON Schema (object) describing the skill's arguments.
    parameters: dict[str, Any] = {"type": "object", "properties": {}}

    @abstractmethod
    async def run(self, args: dict[str, Any]) -> str:
        """Execute the skill and return a string result."""
        raise NotImplementedError

    def to_tool_spec(self) -> dict[str, Any]:
        """Return an OpenAI-style tool spec for this skill."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }
