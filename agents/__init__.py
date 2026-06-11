"""ai-agents-framework: a multi-provider AI agent framework.

Public surface:

* :class:`Orchestrator` — plan/run multi-step tasks across providers.
* :class:`Agent`        — a named single-agent wrapper over the orchestrator.
* :class:`Router`       — rule-based provider selection.
* :class:`SkillRegistry`— register and dispatch tools/skills.
* :func:`build_memory`  — construct the configured memory backend.

Importing this package loads a ``.env`` file (if ``python-dotenv`` is installed)
so credentials and config are available without manual wiring.
"""

from __future__ import annotations

# Lazy .env loading: never fail the import if python-dotenv is missing.
try:
    from dotenv import load_dotenv as _load_dotenv

    _load_dotenv()
except Exception:  # pragma: no cover - optional convenience only
    pass

from .agent import Agent
from .config import Settings, get_settings
from .memory import InMemoryStore, MemoryStore, SqliteMemory, build_memory
from .orchestrator import Orchestrator
from .router import Router
from .skills import FilesSkill, Skill, SkillRegistry, WebSkill, default_registry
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

__version__ = "0.1.0"

__all__ = [
    "Agent",
    "AgentResult",
    "ChatRequest",
    "ChatResponse",
    "FilesSkill",
    "InMemoryStore",
    "Message",
    "MemoryStore",
    "Orchestrator",
    "Role",
    "Router",
    "Settings",
    "Skill",
    "SkillRegistry",
    "SqliteMemory",
    "Step",
    "StepKind",
    "StepResult",
    "ToolCall",
    "Usage",
    "WebSkill",
    "__version__",
    "build_memory",
    "default_registry",
    "get_settings",
]
