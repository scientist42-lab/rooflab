"""Orion Opt Lab: Portable Multi-Hardware Roofline, GGUF Weight-Space Inspector, and Hash-Chained Ledger."""

from __future__ import annotations

from importlib import import_module
from typing import Any

__version__ = "0.1.0"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "render_api_bench_table": (".api_bench", "render_api_bench_table"),
    "run_api_bench": (".api_bench", "run_api_bench"),
    "run_autopilot": (".autopilot", "run_autopilot"),
    "diagnose_report_to_ascii": (".diagnose", "diagnose_report_to_ascii"),
    "diagnose_session": (".diagnose", "diagnose_session"),
    "render_fit_table": (".model_fit", "render_fit_table"),
    "run_fit_matrix": (".model_fit", "run_fit_matrix"),
    "optimize_report_to_ascii": (".optimize", "optimize_report_to_ascii"),
    "solve_coupled_optimum": (".optimize", "solve_coupled_optimum"),
}

__all__ = [
    "__version__",
    "diagnose_report_to_ascii",
    "diagnose_session",
    "optimize_report_to_ascii",
    "render_api_bench_table",
    "render_fit_table",
    "run_api_bench",
    "run_autopilot",
    "run_fit_matrix",
    "solve_coupled_optimum",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = import_module(mod_name, __name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
