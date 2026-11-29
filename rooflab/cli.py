"""CLI entry point shim for ``rooflab``."""

from __future__ import annotations

from orion_opt_lab.cli import build_parser, main

__all__ = ["build_parser", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
