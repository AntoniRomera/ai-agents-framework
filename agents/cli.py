"""Command-line interface.

Subcommands:
* ``run``       — run a task through the orchestrator.
* ``providers`` — show provider availability.
* ``memory``    — inspect or clear persisted memory.

Driven with ``asyncio.run``; the framework core is async.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

from .config import get_settings
from .memory import build_memory
from .orchestrator import Orchestrator
from .providers import build_providers
from .types import StepKind


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )


async def _cmd_run(args: argparse.Namespace) -> int:
    orch = Orchestrator()
    kind = StepKind(args.kind)
    result = await orch.run_task(
        args.task,
        namespace=args.namespace,
        system=args.system,
        kind=kind,
        provider=args.provider,
        use_tools=not args.no_tools,
    )
    print(result.output)
    if args.stats:
        summary = orch.tracer.summary()
        print(
            f"\n[stats] steps={summary['steps']} "
            f"in={summary['input_tokens']} out={summary['output_tokens']} "
            f"latency={summary['total_latency_ms']:.0f}ms duration={result.duration_s:.2f}s",
            file=sys.stderr,
        )
    return 0


async def _cmd_providers(_: argparse.Namespace) -> int:
    settings = get_settings()
    providers = build_providers(settings)
    print(f"{'PROVIDER':<12} {'AVAILABLE':<10} DETAIL")
    for name, provider in providers.items():
        available = provider.available()
        detail = ""
        if name == "anthropic":
            detail = "ANTHROPIC_API_KEY set" if available else "missing ANTHROPIC_API_KEY"
        elif name == "gemini":
            detail = "GEMINI_API_KEY set" if available else "missing GEMINI_API_KEY/package"
        elif name == "ollama":
            detail = (
                f"reachable at {settings.ollama_host}"
                if available
                else f"unreachable at {settings.ollama_host}"
            )
        print(f"{name:<12} {'yes' if available else 'no':<10} {detail}")
    return 0


async def _cmd_memory(args: argparse.Namespace) -> int:
    memory = build_memory()
    if args.clear:
        await memory.clear(args.namespace)
        print(f"Cleared namespace {args.namespace!r}.")
        return 0
    if args.list_namespaces:
        for ns in await memory.namespaces():
            print(ns)
        return 0
    messages = await memory.load(args.namespace, limit=args.limit)
    if not messages:
        print(f"(no messages in namespace {args.namespace!r})")
        return 0
    for m in messages:
        print(f"{m.role.value:>9}: {m.content}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agents",
        description="Multi-provider AI agent framework (Claude / Gemini / Ollama).",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="enable debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="run a task")
    run_p.add_argument("--task", required=True, help="the task/prompt to run")
    run_p.add_argument("--namespace", default="default", help="memory namespace")
    run_p.add_argument("--system", default=None, help="optional system prompt")
    run_p.add_argument(
        "--kind",
        default=StepKind.REASONING.value,
        choices=[k.value for k in StepKind],
        help="step kind, used for routing",
    )
    run_p.add_argument("--provider", default=None, help="force a specific provider")
    run_p.add_argument("--no-tools", action="store_true", help="disable skill/tool use")
    run_p.add_argument("--stats", action="store_true", help="print run stats to stderr")
    run_p.set_defaults(func=_cmd_run)

    prov_p = sub.add_parser("providers", help="show provider availability")
    prov_p.set_defaults(func=_cmd_providers)

    mem_p = sub.add_parser("memory", help="inspect persisted memory")
    mem_p.add_argument("--namespace", default="default", help="memory namespace")
    mem_p.add_argument("--limit", type=int, default=None, help="limit to last N messages")
    mem_p.add_argument("--list-namespaces", action="store_true", help="list all namespaces")
    mem_p.add_argument("--clear", action="store_true", help="clear the namespace")
    mem_p.set_defaults(func=_cmd_memory)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)
    try:
        return asyncio.run(args.func(args))
    except KeyboardInterrupt:  # pragma: no cover
        print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - top-level friendly error
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
