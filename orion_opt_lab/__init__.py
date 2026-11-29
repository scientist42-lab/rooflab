"""Orion Opt Lab: Portable Multi-Hardware Roofline, GGUF Weight-Space Inspector, and Hash-Chained Ledger."""

from __future__ import annotations

from importlib import import_module
from typing import Any

__version__ = "0.4.1"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "analyze_layer_xray": (".layer_model", "analyze_layer_xray"),
    "compare_runs": (".compare", "compare_runs"),
    "compare_to_json": (".compare", "compare_to_json"),
    "compute_ocr_parity": (".ocr_pipeline", "compute_ocr_parity"),
    "detect_available_engines": (".engine_adapters", "detect_available_engines"),
    "diagnose_report_to_ascii": (".diagnose", "diagnose_report_to_ascii"),
    "diagnose_session": (".diagnose", "diagnose_session"),
    "doctor_to_json": (".doctor", "doctor_to_json"),
    "explain_preset": (".layer_model", "explain_preset"),
    "get_engine_adapter": (".engine_adapters", "get_engine_adapter"),
    "inspect_remote_hf_gguf": (".model_fit", "inspect_remote_hf_gguf"),
    "inspect_remote_hf_model": (".model_fit", "inspect_remote_hf_model"),
    "inspect_remote_hf_safetensors": (".model_fit", "inspect_remote_hf_safetensors"),
    "list_engine_adapters": (".engine_adapters", "list_engine_adapters"),
    "load_silicon_roofs": (".layer_model", "load_silicon_roofs"),
    "optimize_report_to_ascii": (".optimize", "optimize_report_to_ascii"),
    "recommend_engine_for_model": (".engine_adapters", "recommend_engine_for_model"),
    "render_api_bench_table": (".api_bench", "render_api_bench_table"),
    "render_compare_ascii": (".compare", "render_compare_ascii"),
    "render_compare_markdown": (".compare", "render_compare_markdown"),
    "render_doctor_ascii": (".doctor", "render_doctor_ascii"),
    "render_fit_table": (".model_fit", "render_fit_table"),
    "render_ocr_bench_table": (".ocr_pipeline", "render_ocr_bench_table"),
    "render_svg_card": (".card", "render_svg_card"),
    "render_tier_b_ascii": (".tier_b_probe", "render_tier_b_ascii"),
    "render_tui_frame": (".live_monitor", "render_tui_frame"),
    "render_xray_html": (".layer_model", "render_xray_html"),
    "render_xray_terminal": (".layer_model", "render_xray_terminal"),
    "run_api_bench": (".api_bench", "run_api_bench"),
    "run_autopilot": (".autopilot", "run_autopilot"),
    "run_doctor": (".doctor", "run_doctor"),
    "run_fit_matrix": (".model_fit", "run_fit_matrix"),
    "run_live_cli": (".live_monitor", "run_live_cli"),
    "run_ocr_bench": (".ocr_pipeline", "run_ocr_bench"),
    "run_ocr_bench_demo": (".ocr_pipeline", "run_ocr_bench_demo"),
    "run_tier_b_probe": (".tier_b_probe", "run_tier_b_probe"),
    "solve_coupled_optimum": (".optimize", "solve_coupled_optimum"),
    "write_svg_card": (".card", "write_svg_card"),
    "xray_to_json": (".layer_model", "xray_to_json"),
}

__all__ = [
    "__version__",
    "analyze_layer_xray",
    "compare_runs",
    "compare_to_json",
    "compute_ocr_parity",
    "detect_available_engines",
    "diagnose_report_to_ascii",
    "diagnose_session",
    "doctor_to_json",
    "explain_preset",
    "get_engine_adapter",
    "inspect_remote_hf_gguf",
    "inspect_remote_hf_model",
    "inspect_remote_hf_safetensors",
    "list_engine_adapters",
    "load_silicon_roofs",
    "optimize_report_to_ascii",
    "recommend_engine_for_model",
    "render_api_bench_table",
    "render_compare_ascii",
    "render_compare_markdown",
    "render_doctor_ascii",
    "render_fit_table",
    "render_ocr_bench_table",
    "render_svg_card",
    "render_tier_b_ascii",
    "render_tui_frame",
    "render_xray_html",
    "render_xray_terminal",
    "run_api_bench",
    "run_autopilot",
    "run_doctor",
    "run_fit_matrix",
    "run_live_cli",
    "run_ocr_bench",
    "run_ocr_bench_demo",
    "run_tier_b_probe",
    "solve_coupled_optimum",
    "write_svg_card",
    "xray_to_json",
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
