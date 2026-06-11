"""Skills package: the registry plus built-in skills.

:func:`default_registry` returns a registry pre-loaded with the web and files
skills, which is what the orchestrator uses unless a custom registry is supplied.
"""

from __future__ import annotations

from ..config import Settings, get_settings
from .base import Skill
from .files import FilesSkill
from .registry import SkillRegistry
from .web import WebSkill

__all__ = [
    "FilesSkill",
    "Skill",
    "SkillRegistry",
    "WebSkill",
    "default_registry",
]


def default_registry(settings: Settings | None = None) -> SkillRegistry:
    """Build a registry with the built-in web and files skills registered."""
    settings = settings or get_settings()
    registry = SkillRegistry()
    registry.register(WebSkill())
    registry.register(FilesSkill(workspace=settings.workspace))
    return registry
