"""Module entry point enabling ``python -m agents.run --task "..."``.

This is a thin shim that delegates to :func:`agents.cli.main`, kept as a separate
module to match the documented invocation in the README.
"""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
