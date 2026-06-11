"""Tests for the CLI argument parser and command wiring."""

from __future__ import annotations

import pytest

from agents.cli import build_parser
from agents.types import StepKind


def test_run_requires_task() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["run"])


def test_run_parses_options() -> None:
    parser = build_parser()
    args = parser.parse_args(
        ["run", "--task", "do it", "--kind", "cheap", "--provider", "gemini", "--no-tools"]
    )
    assert args.task == "do it"
    assert args.kind == StepKind.CHEAP.value
    assert args.provider == "gemini"
    assert args.no_tools is True


def test_kind_choices_are_validated() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["run", "--task", "x", "--kind", "nonsense"])


def test_providers_subcommand_parses() -> None:
    parser = build_parser()
    args = parser.parse_args(["providers"])
    assert args.command == "providers"


def test_memory_subcommand_flags() -> None:
    parser = build_parser()
    args = parser.parse_args(["memory", "--namespace", "ns", "--clear"])
    assert args.namespace == "ns"
    assert args.clear is True


def test_command_is_required() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])
