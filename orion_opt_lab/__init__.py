"""Orion Opt Lab: Portable Multi-Hardware Roofline, GGUF Weight-Space Inspector, and Hash-Chained Ledger."""

from __future__ import annotations

from importlib import import_module
from typing import Any

__version__ = "0.4.1"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "aggregate_engine_reports": (".engine_compare", "aggregate_engine_reports"),
    "analyze_gguf_entropy": (".model_fit", "analyze_gguf_entropy"),
    "analyze_layer_xray": (".layer_model", "analyze_layer_xray"),
    "append_calibration_entry": (".falsification_ledger", "append_calibration_entry"),
    "check_known_falsifications": (".falsification_ledger", "check_known_falsifications"),
    "compare_runs": (".compare", "compare_runs"),
    "compare_to_json": (".compare", "compare_to_json"),
    "compute_ocr_parity": (".ocr_pipeline", "compute_ocr_parity"),
    "contract_smoke_to_json": (".contract_smoke", "contract_smoke_to_json"),
    "detect_available_engines": (".engine_adapters", "detect_available_engines"),
    "diagnose_report_to_ascii": (".diagnose", "diagnose_report_to_ascii"),
    "diagnose_session": (".diagnose", "diagnose_session"),
    "doctor_to_json": (".doctor", "doctor_to_json"),
    "engine_compare_to_json": (".engine_compare", "engine_compare_to_json"),
    "evaluate_three_stage_parity": (".parity_gate", "evaluate_three_stage_parity"),
    "explain_preset": (".layer_model", "explain_preset"),
    "get_engine_adapter": (".engine_adapters", "get_engine_adapter"),
    "inspect_remote_hf_gguf": (".model_fit", "inspect_remote_hf_gguf"),
    "inspect_remote_hf_model": (".model_fit", "inspect_remote_hf_model"),
    "inspect_remote_hf_safetensors": (".model_fit", "inspect_remote_hf_safetensors"),
    "list_engine_adapters": (".engine_adapters", "list_engine_adapters"),
    "load_falsification_registry": (".falsification_ledger", "load_falsification_registry"),
    "load_silicon_roofs": (".layer_model", "load_silicon_roofs"),
    "optimize_report_to_ascii": (".optimize", "optimize_report_to_ascii"),
    "parity_gate_to_json": (".parity_gate", "parity_gate_to_json"),
    "recommend_engine_for_model": (".engine_adapters", "recommend_engine_for_model"),
    "render_api_bench_table": (".api_bench", "render_api_bench_table"),
    "render_compare_ascii": (".compare", "render_compare_ascii"),
    "render_compare_markdown": (".compare", "render_compare_markdown"),
    "render_contract_smoke_ascii": (".contract_smoke", "render_contract_smoke_ascii"),
    "render_doctor_ascii": (".doctor", "render_doctor_ascii"),
    "render_engine_compare_ascii": (".engine_compare", "render_engine_compare_ascii"),
    "render_fit_table": (".model_fit", "render_fit_table"),
    "render_ocr_bench_table": (".ocr_pipeline", "render_ocr_bench_table"),
    "render_parity_gate_ascii": (".parity_gate", "render_parity_gate_ascii"),
    "render_svg_card": (".card", "render_svg_card"),
    "render_tier_b_ascii": (".tier_b_probe", "render_tier_b_ascii"),
    "render_tui_frame": (".live_monitor", "render_tui_frame"),
    "render_xray_html": (".layer_model", "render_xray_html"),
    "render_xray_terminal": (".layer_model", "render_xray_terminal"),
    "run_api_bench": (".api_bench", "run_api_bench"),
    "run_autopilot": (".autopilot", "run_autopilot"),
    "run_contract_smoke": (".contract_smoke", "run_contract_smoke"),
    "run_doctor": (".doctor", "run_doctor"),
    "run_engine_compare": (".engine_compare", "run_engine_compare"),
    "run_fit_matrix": (".model_fit", "run_fit_matrix"),
    "run_live_cli": (".live_monitor", "run_live_cli"),
    "run_ocr_bench": (".ocr_pipeline", "run_ocr_bench"),
    "run_ocr_bench_demo": (".ocr_pipeline", "run_ocr_bench_demo"),
    "run_tier_b_probe": (".tier_b_probe", "run_tier_b_probe"),
    "solve_coupled_optimum": (".optimize", "solve_coupled_optimum"),
    "summarize_calibration_ledger": (".falsification_ledger", "summarize_calibration_ledger"),
    "write_svg_card": (".card", "write_svg_card"),
    "xray_to_json": (".layer_model", "xray_to_json"),
}

__all__ = [
    "__version__",
    "aggregate_engine_reports",
    "analyze_gguf_entropy",
    "analyze_layer_xray",
    "append_calibration_entry",
    "check_known_falsifications",
    "compare_runs",
    "compare_to_json",
    "compute_ocr_parity",
    "contract_smoke_to_json",
    "detect_available_engines",
    "diagnose_report_to_ascii",
    "diagnose_session",
    "doctor_to_json",
    "engine_compare_to_json",
    "evaluate_three_stage_parity",
    "explain_preset",
    "get_engine_adapter",
    "inspect_remote_hf_gguf",
    "inspect_remote_hf_model",
    "inspect_remote_hf_safetensors",
    "list_engine_adapters",
    "load_falsification_registry",
    "load_silicon_roofs",
    "optimize_report_to_ascii",
    "parity_gate_to_json",
    "recommend_engine_for_model",
    "render_api_bench_table",
    "render_compare_ascii",
    "render_compare_markdown",
    "render_contract_smoke_ascii",
    "render_doctor_ascii",
    "render_engine_compare_ascii",
    "render_fit_table",
    "render_ocr_bench_table",
    "render_parity_gate_ascii",
    "render_svg_card",
    "render_tier_b_ascii",
    "render_tui_frame",
    "render_xray_html",
    "render_xray_terminal",
    "run_api_bench",
    "run_autopilot",
    "run_contract_smoke",
    "run_doctor",
    "run_engine_compare",
    "run_fit_matrix",
    "run_live_cli",
    "run_ocr_bench",
    "run_ocr_bench_demo",
    "run_tier_b_probe",
    "solve_coupled_optimum",
    "summarize_calibration_ledger",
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
