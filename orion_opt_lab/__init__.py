"""Orion Opt Lab: Portable Multi-Hardware Roofline, GGUF Weight-Space Inspector, and Hash-Chained Ledger."""

from .diagnose import diagnose_report_to_ascii, diagnose_session
from .optimize import optimize_report_to_ascii, solve_coupled_optimum

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "diagnose_report_to_ascii",
    "diagnose_session",
    "optimize_report_to_ascii",
    "solve_coupled_optimum",
]
