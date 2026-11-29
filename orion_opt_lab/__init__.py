"""Orion Opt Lab: Portable Multi-Hardware Roofline, GGUF Weight-Space Inspector, and Hash-Chained Ledger."""

from .api_bench import render_api_bench_table, run_api_bench
from .autopilot import run_autopilot
from .diagnose import diagnose_report_to_ascii, diagnose_session
from .model_fit import render_fit_table, run_fit_matrix
from .optimize import optimize_report_to_ascii, solve_coupled_optimum

__version__ = "0.1.0"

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
