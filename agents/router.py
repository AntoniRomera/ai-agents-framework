"""Rule-based model router.

Maps a step's declared :class:`~agents.types.StepKind` to an ordered preference
list of providers, then picks the first one that is :meth:`available`. This
realizes the README's architecture diagram:

* reasoning / code  -> Claude (Anthropic), then Gemini, then Ollama
* cheap / bulk      -> Gemini, then Ollama, then Anthropic
* local / private   -> Ollama only (never leaves the machine)

Per-step overrides (``Step.provider``) and an environment-level default
(``AGENTS_ROUTER_DEFAULT``) take precedence over the rules.
"""

from __future__ import annotations

from .config import Settings, get_settings
from .errors import RouterError
from .providers import Provider, build_providers
from .types import StepKind

# Ordered provider preferences per kind. The first available() provider wins.
_PREFERENCES: dict[StepKind, list[str]] = {
    StepKind.REASONING: ["anthropic", "gemini", "ollama"],
    StepKind.CODE: ["anthropic", "gemini", "ollama"],
    StepKind.CHEAP: ["gemini", "ollama", "anthropic"],
    StepKind.BULK: ["gemini", "ollama", "anthropic"],
    StepKind.LOCAL: ["ollama"],
    StepKind.PRIVATE: ["ollama"],
}


class Router:
    """Selects a provider for each step."""

    def __init__(
        self,
        providers: dict[str, Provider] | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.providers = providers or build_providers(self.settings)

    def available_providers(self) -> list[str]:
        """Names of providers that are currently usable."""
        return [name for name, p in self.providers.items() if p.available()]

    def route(self, kind: StepKind, provider_override: str | None = None) -> Provider:
        """Return the provider that should handle a step of ``kind``.

        Resolution order:
        1. An explicit ``provider_override`` (from ``Step.provider``).
        2. The configured ``AGENTS_ROUTER_DEFAULT`` provider, if available.
        3. The rule-based preference list for ``kind``.

        Raises :class:`RouterError` if nothing usable is found.
        """
        # 1. Hard per-step override.
        if provider_override:
            provider = self.providers.get(provider_override)
            if provider is None:
                raise RouterError(f"Unknown provider override: {provider_override!r}")
            if not provider.available():
                raise RouterError(
                    f"Provider {provider_override!r} was requested but is not available."
                )
            return provider

        # 2. Environment-level default (only for kinds that allow fallback).
        default = self.settings.router_default
        if default and kind not in (StepKind.LOCAL, StepKind.PRIVATE):
            provider = self.providers.get(default)
            if provider is not None and provider.available():
                return provider

        # 3. Rule-based preference list.
        for name in _PREFERENCES.get(kind, ["anthropic", "gemini", "ollama"]):
            provider = self.providers.get(name)
            if provider is not None and provider.available():
                return provider

        raise RouterError(
            f"No available provider for step kind {kind.value!r}. "
            f"Available: {self.available_providers() or 'none'}."
        )
