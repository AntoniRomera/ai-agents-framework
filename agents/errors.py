"""Exception hierarchy for the ai-agents-framework.

All framework errors derive from :class:`AgentError` so callers can catch the
whole family with a single ``except`` while still being able to distinguish
specific failure modes.
"""

from __future__ import annotations


class AgentError(Exception):
    """Base class for every error raised by the framework."""


class ProviderUnavailable(AgentError):
    """Raised when a provider is invoked without the credentials/host it needs.

    Providers degrade gracefully at import and discovery time (``available()``
    returns ``False``); this is only raised if you actually try to *call* an
    unavailable provider.
    """


class ProviderError(AgentError):
    """Raised when a provider call fails (network error, API error, etc.)."""


class SkillError(AgentError):
    """Raised when a skill cannot be dispatched or fails during execution."""


class MemoryError(AgentError):  # noqa: A001 - intentional domain name
    """Raised when a memory backend operation fails."""


class RouterError(AgentError):
    """Raised when the router cannot find any available provider for a step."""
