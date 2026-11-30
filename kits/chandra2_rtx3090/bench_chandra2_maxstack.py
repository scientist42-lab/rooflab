#!/usr/bin/env python3
"""Chandra-OCR-2 Maximum-Stack Benchmark & Zero-CER Parity Gate.

Integrates directly with `orion_opt_lab.ocr_pipeline` (`rooflab ocr-bench`) to
measure, compare, and quality-gate the 5-stage multiplicative OCR stack on
RTX 3090 (sm_86, 24 GiB) and compatible GPUs/engines:
  1. Stock BF16
  2. +rooflab Pipeline (Prefetch=4 + Margin-Trim + 28px Grid + Loop-Guard)
  3. +MTP v2 (0B + Radix)
  4. +MMFlash D-PACE
  5. +W8A16 Marlin + MMFlash

Pure Python >= 3.10 standard library (zero numpy). Supports --demo (deterministic
offline 5-stage simulation), live OpenAI Vision endpoints (--url / --stage-url),
incremental merging (--merge-json), and --self-test (mock SSE + CER gate).
"""

from __future__ import annotations

import argparse
import contextlib
import http.server
import io
import json
import math
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from orion_opt_lab.card import _atomic_write_text
    from orion_opt_lab.ocr_pipeline import (
        OCR_BENCH_SCHEMA_VERSION,
        _assert_finite,
        _clean_ascii,
        compute_ocr_parity,
        compute_vision_tokens_est,
        ocr_bench_to_json,
        run_ocr_bench,
    )
except ImportError:
    _REPO_ROOT = Path(__file__).resolve().parents[2]
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))
    from orion_opt_lab.card import _atomic_write_text
    from orion_opt_lab.ocr_pipeline import (
        OCR_BENCH_SCHEMA_VERSION,
        _assert_finite,
        _clean_ascii,
        compute_ocr_parity,
        compute_vision_tokens_est,
        ocr_bench_to_json,
        run_ocr_bench,
    )

MAXSTACK_SCHEMA_VERSION = "1.0.0"

MAXSTACK_STAGES: tuple[str, ...] = (
    "Stock BF16",
    "+rooflab Pipeline",
    "+MTP v2 (0B + Radix)",
    "+MMFlash D-PACE",
    "+W8A16 Marlin + MMFlash",
)

STAGE_DESCRIPTIONS: dict[str, str] = {
    "Stock BF16": "C=1, prefetch=0, no margin trim, no speculative drafter",
    "+rooflab Pipeline": "Async prefetch=4, margin-trim, 28px patch align, loop-guard, C=1..4",
    "+MTP v2 (0B + Radix)": "Drop-in MTP v2 (0 B extra VRAM) + Radix/Prefix cache + rooflab pipeline",
    "+MMFlash D-PACE": "MMFlash D-PACE (B=16, E[tau]=5.00) + rooflab pipeline",
    "+W8A16 Marlin + MMFlash": "W8A16 Marlin target + MMFlash D-PACE + rooflab pipeline",
}

STAGE_PRESETS: dict[str, dict[str, Any]] = {
    "Stock BF16": {
        "concurrency": (1,),
        "prefetch": 0,
        "trim_margins": False,
        "pad_to_patch": False,
        "loop_guard": False,
        "cache_mode": "cold",
    },
    "+rooflab Pipeline": {
        "concurrency": (1, 2, 4),
        "prefetch": 4,
        "trim_margins": True,
        "pad_to_patch": True,
        "loop_guard": True,
        "cache_mode": "cold",
    },
    "+MTP v2 (0B + Radix)": {
        "concurrency": (1, 2, 4),
        "prefetch": 4,
        "trim_margins": True,
        "pad_to_patch": True,
        "loop_guard": True,
        "cache_mode": "warm",
    },
    "+MMFlash D-PACE": {
        "concurrency": (1, 2, 4),
        "prefetch": 4,
        "trim_margins": True,
        "pad_to_patch": True,
        "loop_guard": True,
        "cache_mode": "cold",
    },
    "+W8A16 Marlin + MMFlash": {
        "concurrency": (1, 2, 4),
        "prefetch": 4,
        "trim_margins": True,
        "pad_to_patch": True,
        "loop_guard": True,
        "cache_mode": "cold",
    },
}

_STAGE_ALIASES: dict[str, str] = {
    "stock": "Stock BF16",
    "stock bf16": "Stock BF16",
    "rooflab": "+rooflab Pipeline",
    "+rooflab pipeline": "+rooflab Pipeline",
    "pipeline": "+rooflab Pipeline",
    "mtp": "+MTP v2 (0B + Radix)",
    "mtp-v2": "+MTP v2 (0B + Radix)",
    "mtp-v2-radix": "+MTP v2 (0B + Radix)",
    "+mtp v2 (0b + radix)": "+MTP v2 (0B + Radix)",
    "mmflash": "+MMFlash D-PACE",
    "mmflash-bf16": "+MMFlash D-PACE",
    "+mmflash d-pace": "+MMFlash D-PACE",
    "w8a16": "+W8A16 Marlin + MMFlash",
    "mmflash-w8a16": "+W8A16 Marlin + MMFlash",
    "+w8a16 marlin + mmflash": "+W8A16 Marlin + MMFlash",
}

DEMO_DOMAIN_TEXTS: list[dict[str, Any]] = [
    {
        "page_idx": 0,
        "domain": "de_docs",
        "text": (
            "# Quartalsbericht Werkstoffpruefung (Seite 1)\n"
            "<table><tr><th>Pruefung</th><th>Wert</th><th>Status</th></tr>"
            "<tr><td>Zugfestigkeit</td><td>482 MPa</td><td>OK</td></tr></table>\n"
            "Abweichung innerhalb der Toleranz $\\Delta \\sigma \\le 1.5\\%$."
        ),
    },
    {
        "page_idx": 1,
        "domain": "math_latex",
        "text": (
            "# Asymptotische Roofline-Analyse (Seite 2)\n"
            "$$T_{\\text{step}}(B) = T_{\\text{base}} + \\sum_{k=1}^{B} \\alpha_k \\Delta t_k$$\n"
            "Inline Grenze: $E[\\tau] = 5.0041$ bei $B = 16$."
        ),
    },
    {
        "page_idx": 2,
        "domain": "tables_html",
        "text": (
            "# Pipeline Durchsatz-Matrix (Seite 3)\n"
            "| Stage | TTFT (ms) | Pages/min | CER |\n"
            "| --- | --- | --- | --- |\n"
            "| Stock BF16 | 320.0 | 7.40 | 0.00% |\n"
            "| +MMFlash D-PACE | 235.0 | 70.00 | 0.00% |"
        ),
    },
    {
        "page_idx": 3,
        "domain": "handwriting_forms",
        "text": (
            "# Laborprotokoll Handschrift (Seite 4)\n"
            "Datum: 2026-11-29 | Probe: C-3090-R86 | Freigabe: erteilt.\n"
            "Messwert korrigiert: $U_{\\text{eff}} = 0.875\\,\\text{V}$."
        ),
    },
    {
        "page_idx": 4,
        "domain": "en_papers",
        "text": (
            "# Speculative Visual Decoding Audit (Page 5)\n"
            "Lossless rejection sampling preserves target token probabilities identically "
            "while batching $28\\text{ px}$ patch tokens across $C=4$ streams.\n"
            "$$\\mathrm{KL}(p_{\\text{target}} \\parallel p_{\\text{accepted}}) = 0.0000$$"
        ),
    },
]


def resolve_stage_name(raw: str) -> str:
    """Normalize a stage label or short alias to one of MAXSTACK_STAGES."""
    clean = raw.strip()
    if clean in MAXSTACK_STAGES:
        return clean
    alias = _STAGE_ALIASES.get(clean.lower())
    if alias is not None:
        return alias
    return clean


def _best_level(report: Mapping[str, Any]) -> Mapping[str, Any]:
    levels = [lv for lv in (report.get("levels") or []) if isinstance(lv, Mapping)]
    if not levels:
        return {}
    return max(levels, key=lambda lv: float(lv.get("pages_per_min", 0.0) or 0.0))


def _summarize_stage_row(
    stage_name: str,
    report: Mapping[str, Any] | None,
    *,
    stock_pages_per_min: float | None,
    stock_baseline_pages: Sequence[Mapping[str, Any]] | None,
    max_cer_pct: float,
) -> dict[str, Any]:
    if report is None:
        return {
            "stage": stage_name,
            "description": STAGE_DESCRIPTIONS.get(stage_name, ""),
            "status": "pending",
            "concurrency": None,
            "ttft_p50_ms": None,
            "decode_tps": None,
            "aggregate_tps": None,
            "pages_per_min": None,
            "gpu_idle_gap_p50_ms": None,
            "vision_tokens_mean": None,
            "speedup_vs_stock": None,
            "cer_pct": None,
            "wer_pct": None,
            "table_match_pct": None,
            "latex_match_pct": None,
            "parity_gate": "PENDING",
            "verdict": "PENDING",
            "void": False,
        }

    lv = _best_level(report)
    ppm = float(report.get("pages_per_min") or lv.get("pages_per_min") or 0.0)
    ttft = float(report.get("ttft_p50_ms") or lv.get("ttft_p50_ms") or 0.0)
    dec = float(report.get("decode_tps") or lv.get("decode_tps") or 0.0)
    agg = float(report.get("aggregate_tps") or lv.get("aggregate_tps") or 0.0)
    gap = float(report.get("gpu_idle_gap_p50_ms") or lv.get("gpu_idle_gap_p50_ms") or 0.0)
    vis_tok = float(report.get("vision_tokens_mean") or lv.get("vision_tokens_mean") or 0.0)
    conc = int(lv.get("concurrency") or 1)

    parity = dict(report.get("parity") or {})
    pages = report.get("pages")
    if (
        stage_name != "Stock BF16"
        and stock_baseline_pages
        and isinstance(pages, Sequence)
        and pages
    ):
        ok_pages = [p for p in pages if isinstance(p, Mapping) and p.get("ok", True)]
        if ok_pages:
            by_idx: dict[int, Mapping[str, Any]] = {}
            for p in ok_pages:
                idx = int(p.get("page_idx", 0))
                if idx not in by_idx:
                    by_idx[idx] = p
            parity = compute_ocr_parity(
                [by_idx[k] for k in sorted(by_idx)],
                stock_baseline_pages,
                max_cer_pct=max_cer_pct,
            )

    is_void = bool(report.get("void", False))
    verdict = str(report.get("verdict") or "UNKNOWN")
    if stage_name == "Stock BF16":
        cer_pct: float | None = 0.0
        wer_pct: float | None = 0.0
        tbl_pct: float | None = 100.0
        tex_pct: float | None = 100.0
        gate = "PASS_REF" if not is_void else "VOID"
    elif parity.get("evaluated"):
        cer_pct = float(parity.get("mean_cer_pct", 0.0))
        wer_pct = float(parity.get("mean_wer_pct", 0.0))
        tbl_pct = float(parity.get("table_match_pct", float(parity.get("table_structure_match_ratio", 1.0)) * 100.0))
        tex_pct = float(parity.get("latex_match_pct", float(parity.get("latex_block_match_ratio", 1.0)) * 100.0))
        passed = bool(parity.get("parity_passed", False))
        if not passed:
            gate = "PARITY_FAIL"
            verdict = "PARITY_FAIL"
            is_void = True
        elif is_void:
            gate = "VOID"
        else:
            gate = "PASS"
    else:
        cer_pct = None
        wer_pct = None
        tbl_pct = None
        tex_pct = None
        gate = "VOID" if is_void else "UNVERIFIED"

    speedup = (
        round(ppm / stock_pages_per_min, 2)
        if (stock_pages_per_min is not None and stock_pages_per_min > 0.0 and ppm > 0.0)
        else None
    )

    return {
        "stage": stage_name,
        "description": STAGE_DESCRIPTIONS.get(stage_name, ""),
        "status": "measured" if report.get("source_mode") != "demo" else "demo",
        "concurrency": conc,
        "ttft_p50_ms": round(ttft, 2),
        "decode_tps": round(dec, 2),
        "aggregate_tps": round(agg, 2),
        "pages_per_min": round(ppm, 2),
        "gpu_idle_gap_p50_ms": round(gap, 2),
        "vision_tokens_mean": round(vis_tok, 1),
        "speedup_vs_stock": speedup,
        "cer_pct": round(cer_pct, 4) if cer_pct is not None else None,
        "wer_pct": round(wer_pct, 4) if wer_pct is not None else None,
        "table_match_pct": round(tbl_pct, 2) if tbl_pct is not None else None,
        "latex_match_pct": round(tex_pct, 2) if tex_pct is not None else None,
        "parity_gate": gate,
        "verdict": verdict,
        "void": is_void,
    }


def build_maxstack_comparison(
    stage_reports: Mapping[str, Mapping[str, Any]],
    *,
    max_cer_pct: float = 0.0,
    source_mode: str = "live",
) -> dict[str, Any]:
    """Assemble the 5-stage multiplicative comparison table & enforce CER parity."""
    stock_rep = stage_reports.get("Stock BF16")
    stock_ppm: float | None = None
    stock_pages: Sequence[Mapping[str, Any]] | None = None
    if stock_rep is not None:
        stock_lv = _best_level(stock_rep)
        raw_ppm = float(stock_rep.get("pages_per_min") or stock_lv.get("pages_per_min") or 0.0)
        if raw_ppm > 0.0:
            stock_ppm = raw_ppm
        raw_pages = stock_rep.get("pages")
        if isinstance(raw_pages, Sequence) and raw_pages:
            stock_pages = [p for p in raw_pages if isinstance(p, Mapping)]

    rows: list[dict[str, Any]] = []
    ordered_names = list(MAXSTACK_STAGES) + [k for k in stage_reports if k not in MAXSTACK_STAGES]
    for name in ordered_names:
        rows.append(
            _summarize_stage_row(
                name,
                stage_reports.get(name),
                stock_pages_per_min=stock_ppm,
                stock_baseline_pages=stock_pages,
                max_cer_pct=max_cer_pct,
            )
        )

    any_void = any(bool(r["void"]) for r in rows)
    any_parity_fail = any(r["parity_gate"] == "PARITY_FAIL" for r in rows)
    best_row = max(
        [r for r in rows if r["pages_per_min"] is not None and not r["void"]],
        key=lambda r: float(r["pages_per_min"]),
        default=None,
    )

    overall_parity_gate = "PARITY_FAIL" if any_parity_fail else ("VOID" if any_void else "PASS")
    return {
        "schema_version": MAXSTACK_SCHEMA_VERSION,
        "ocr_bench_schema_version": OCR_BENCH_SCHEMA_VERSION,
        "benchmark": "chandra2_maxstack",
        "source_mode": source_mode,
        "model": "datalab-to/chandra-ocr-2",
        "hardware": "RTX 3090 (24 GiB GDDR6X, sm_86)",
        "max_cer_pct": float(max_cer_pct),
        "void": any_void,
        "parity_gate": overall_parity_gate,
        "best_stage": best_row["stage"] if best_row else None,
        "best_pages_per_min": best_row["pages_per_min"] if best_row else None,
        "max_speedup_vs_stock": best_row["speedup_vs_stock"] if best_row else None,
        "comparison_table": rows,
        "stages": {k: dict(v) for k, v in stage_reports.items()},
    }


def render_maxstack_markdown(report: Mapping[str, Any]) -> str:
    """Render clean pure-ASCII GitHub-flavored Markdown comparison table."""
    mode = str(report.get("source_mode") or "live").upper()
    lines: list[str] = [
        f"# Chandra-OCR-2 Maximum-Stack Benchmark [{mode}]",
        "",
        f"- **Target Model:** `{_clean_ascii(report.get('model', 'datalab-to/chandra-ocr-2'))}`",
        f"- **Hardware:** `{_clean_ascii(report.get('hardware', 'RTX 3090'))}`",
        f"- **CER Quality Gate:** `<= {float(report.get('max_cer_pct', 0.0)):.2f}%` | "
        f"**Overall Gate:** `{_clean_ascii(report.get('parity_gate', 'UNKNOWN'))}` | "
        f"**VOID:** `{bool(report.get('void', False))}`",
        "",
        "| Stage | C | TTFT (ms) | Decode (t/s) | Agg (t/s) | Pages/min | Speedup vs Stock | CER % | Parity Gate | Verdict |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]

    for r in report.get("comparison_table") or []:
        stage = _clean_ascii(r.get("stage", ""))
        if r.get("status") == "pending":
            lines.append(f"| {stage} | - | - | - | - | - | - | - | PENDING | PENDING |")
            continue
        conc = f"C={int(r.get('concurrency') or 1)}"
        ttft = f"{float(r['ttft_p50_ms']):.1f}" if r.get("ttft_p50_ms") is not None else "-"
        dec = f"{float(r['decode_tps']):.1f}" if r.get("decode_tps") is not None else "-"
        agg = f"{float(r['aggregate_tps']):.1f}" if r.get("aggregate_tps") is not None else "-"
        ppm = f"{float(r['pages_per_min']):.2f}" if r.get("pages_per_min") is not None else "-"
        spd = f"{float(r['speedup_vs_stock']):.2f}x" if r.get("speedup_vs_stock") is not None else "-"
        cer = f"{float(r['cer_pct']):.2f}%" if r.get("cer_pct") is not None else "n/a"
        pg = _clean_ascii(r.get("parity_gate", "UNKNOWN"))
        verd = _clean_ascii(r.get("verdict", "UNKNOWN"))
        lines.append(f"| {stage} | {conc} | {ttft} | {dec} | {agg} | {ppm} | {spd} | {cer} | {pg} | {verd} |")

    lines.append("")
    if report.get("best_stage"):
        lines.append(
            f"**Best Lossless Stage:** `{_clean_ascii(report['best_stage'])}` at "
            f"**{float(report.get('best_pages_per_min') or 0.0):.2f} pages/min** "
            f"({float(report.get('max_speedup_vs_stock') or 1.0):.2f}x vs Stock BF16)."
        )
        lines.append("")
    return "\n".join(lines)


def _make_demo_stage_report(
    *,
    stage_name: str,
    conc: int,
    prefetch: int,
    trim_margins: bool,
    cache_mode: str,
    ttft_ms: float,
    decode_tps: float,
    agg_tps: float,
    pages_per_min: float,
    gpu_idle_gap_ms: float,
    vis_tokens: float,
    step_cycle_ms: float,
    spec_burst: bool,
    peak_vram_mib: float,
    pages_payload: list[dict[str, Any]],
    parity: dict[str, Any],
) -> dict[str, Any]:
    sec_per_page = round((60.0 * conc) / pages_per_min, 3)
    level = {
        "concurrency": conc,
        "requests_total": len(pages_payload),
        "requests_ok": len(pages_payload),
        "requests_failed": 0,
        "level_wall_s": round(len(pages_payload) * 60.0 / pages_per_min, 3),
        "total_output_tokens": len(pages_payload) * 450,
        "pages_per_min": pages_per_min,
        "sec_per_page_p50": sec_per_page,
        "sec_per_page_p95": round(sec_per_page * 1.06, 3),
        "render_ms_p50": 38.0 if prefetch > 0 else 42.0,
        "preprocess_ms_p50": 21.0 if trim_margins else 18.0,
        "queue_wait_ms_p50": gpu_idle_gap_ms,
        "gpu_idle_gap_p50_ms": gpu_idle_gap_ms,
        "ttft_p50_ms": ttft_ms,
        "ttft_p95_ms": round(ttft_ms * 1.12, 1),
        "itl_p50_ms": 0.4 if spec_burst else round(1000.0 / decode_tps, 2),
        "itl_p95_ms": round(step_cycle_ms * 1.15, 2) if spec_burst else round(1120.0 / decode_tps, 2),
        "decode_tps": decode_tps,
        "per_stream_decode_tps": decode_tps,
        "aggregate_tps": agg_tps,
        "step_cycle_p50_ms": step_cycle_ms,
        "step_cycle_p95_ms": round(step_cycle_ms * 1.15, 2),
        "speculative_burst_detected": spec_burst,
        "vision_tokens_mean": vis_tokens,
        "loop_aborts": 0,
        "config_label": stage_name,
    }
    return {
        "schema_version": OCR_BENCH_SCHEMA_VERSION,
        "benchmark": "ocr_pipeline",
        "source_mode": "demo",
        "provenance": "PRIOR",
        "label": stage_name,
        "url": "demo://rtx3090/chandra-ocr-2",
        "model": "datalab-to/chandra-ocr-2",
        "cache_mode": cache_mode,
        "prefetch": prefetch,
        "patch_align": 28,
        "trim_margins": trim_margins,
        "pages_per_min": pages_per_min,
        "sec_per_page_p50": sec_per_page,
        "ttft_p50_ms": ttft_ms,
        "decode_tps": decode_tps,
        "aggregate_tps": agg_tps,
        "gpu_idle_gap_p50_ms": gpu_idle_gap_ms,
        "vision_tokens_mean": vis_tokens,
        "loop_aborts": 0,
        "peak_vram_mib": peak_vram_mib,
        "vm_swap_kb": 0,
        "memory": {
            "poller_source": "demo_rtx3090_sim",
            "peak_vram_mib": peak_vram_mib,
            "min_free_vram_mib": round(24576.0 - peak_vram_mib, 1),
            "vm_swap_kb": 0,
        },
        "parity": parity,
        "verdict": "MEMORY_BW_BOUND",
        "void": False,
        "roofline_verdict": {"verdict": "MEMORY_BW_BOUND", "void": False},
        "levels": [level],
        "pages": pages_payload,
    }


def run_maxstack_demo(*, max_cer_pct: float = 0.0) -> dict[str, Any]:
    """Run deterministic 5-stage RTX 3090 multiplicative stack comparison (zero GPU)."""
    raw_vis_tokens = float(compute_vision_tokens_est(1024, 1408, patch_align=28))  # 1887
    trimmed_vis_tokens = float(compute_vision_tokens_est(860, 1200, patch_align=28))  # 1333 (-29.4%)
    pages_payload = [{"page_idx": p["page_idx"], "ok": True, "text": p["text"]} for p in DEMO_DOMAIN_TEXTS]
    parity_exact = compute_ocr_parity(pages_payload, pages_payload, max_cer_pct=max_cer_pct)

    specs = [
        ("Stock BF16", 1, 0, False, "cold", 320.0, 58.0, 55.5, 7.40, 68.0, raw_vis_tokens, 17.2, False, 19840.0),
        ("+rooflab Pipeline", 4, 4, True, "cold", 226.0, 46.0, 174.0, 23.20, 0.5, trimmed_vis_tokens, 21.7, False, 20680.0),
        ("+MTP v2 (0B + Radix)", 4, 4, True, "warm", 198.0, 94.0, 346.0, 46.13, 0.5, trimmed_vis_tokens, 24.4, True, 20680.0),
        ("+MMFlash D-PACE", 4, 4, True, "cold", 235.0, 146.0, 525.0, 70.00, 0.5, trimmed_vis_tokens, 28.1, True, 21740.0),
        ("+W8A16 Marlin + MMFlash", 4, 4, True, "cold", 220.0, 185.0, 660.0, 88.00, 0.5, trimmed_vis_tokens, 22.8, True, 13420.0),
    ]
    stage_reports: dict[str, dict[str, Any]] = {}
    for (
        name, conc, pref, trim, cmode, ttft, dec, agg, ppm, gap, vtok, step_ms, burst, vram
    ) in specs:
        stage_reports[name] = _make_demo_stage_report(
            stage_name=name,
            conc=conc,
            prefetch=pref,
            trim_margins=trim,
            cache_mode=cmode,
            ttft_ms=ttft,
            decode_tps=dec,
            agg_tps=agg,
            pages_per_min=ppm,
            gpu_idle_gap_ms=gap,
            vis_tokens=vtok,
            step_cycle_ms=step_ms,
            spec_burst=burst,
            peak_vram_mib=vram,
            pages_payload=pages_payload,
            parity=parity_exact,
        )

    return build_maxstack_comparison(
        stage_reports,
        max_cer_pct=max_cer_pct,
        source_mode="demo",
    )


def benchmark_stage_live(
    stage_name: str,
    url: str,
    *,
    model: str | None = None,
    input_path: str | Path | None = None,
    num_pages: int = 5,
    width: int = 1024,
    height: int = 1408,
    concurrency_override: Sequence[int] | None = None,
    rounds: int = 1,
    max_tokens: int = 1024,
    timeout: float = 180.0,
    api_key: str | None = None,
    baseline_pages: Sequence[Any] | Mapping[str, Any] | str | Path | None = None,
    max_cer_pct: float = 0.0,
    poll_memory: bool = True,
    allow_insecure_http: bool = False,
    pixel_lossless: bool = False,
) -> dict[str, Any]:
    """Run `orion_opt_lab.ocr_pipeline.run_ocr_bench` configured for one Maximum-Stack stage."""
    canonical = resolve_stage_name(stage_name)
    preset = dict(STAGE_PRESETS.get(canonical, STAGE_PRESETS["+MMFlash D-PACE"]))
    if pixel_lossless:
        preset["trim_margins"] = False
        preset["pad_to_patch"] = False
    conc = tuple(concurrency_override) if concurrency_override else tuple(preset["concurrency"])
    report = run_ocr_bench(
        url=url,
        model=model,
        input_path=input_path,
        num_pages=num_pages,
        max_pages=num_pages if input_path is not None else None,
        width=width,
        height=height,
        prompt_preset="chandra",
        concurrency=conc,
        rounds=rounds,
        warmup=0,
        max_tokens=max_tokens,
        temperature=0.0,
        timeout=timeout,
        api_key=api_key,
        prefetch=int(preset["prefetch"]),
        trim_margins=bool(preset["trim_margins"]),
        min_keep_margin_px=16,
        max_trim_ratio=0.35,
        patch_align=28,
        pad_to_patch=bool(preset["pad_to_patch"]),
        cache_mode=str(preset["cache_mode"]),
        loop_guard=bool(preset["loop_guard"]),
        retry_on_loop=False,
        baseline_pages=baseline_pages,
        max_cer_pct=max_cer_pct,
        poll_memory=poll_memory,
        allow_insecure_http=allow_insecure_http,
    )
    report["label"] = canonical
    return report


def _load_merged_stage_reports(paths: Sequence[str | Path]) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for p in paths:
        raw = json.loads(Path(p).read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected JSON object in {p}")
        if "stages" in raw and isinstance(raw["stages"], Mapping):
            for k, v in raw["stages"].items():
                if isinstance(v, Mapping):
                    merged[resolve_stage_name(str(k))] = dict(v)
        else:
            lbl = resolve_stage_name(str(raw.get("label") or raw.get("stage") or Path(p).stem))
            merged[lbl] = dict(raw)
    return merged


def maxstack_to_json(report: Mapping[str, Any]) -> str:
    """Serialize Maximum-Stack benchmark report to strict finite JSON (allow_nan=False)."""
    _assert_finite(report)
    return json.dumps(report, indent=2, allow_nan=False) + "\n"


def _make_mock_vision_handler(
    *,
    ttft_delay_s: float,
    burst_delay_s: float,
    speculative: bool,
    page_texts: Sequence[str],
    corrupt: bool = False,
) -> type[http.server.BaseHTTPRequestHandler]:
    class MockHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/v1/models":
                body = json.dumps({"object": "list", "data": [{"id": "datalab-to/chandra-ocr-2"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self) -> None:
            clen = int(self.headers.get("Content-Length") or "0")
            payload = json.loads(self.rfile.read(clen).decode("utf-8"))
            prompt_txt = str(payload["messages"][0]["content"][0]["text"])
            p_idx = 0
            for idx in range(len(page_texts)):
                if f"-p{idx}" in prompt_txt:
                    p_idx = idx
                    break
            txt = page_texts[p_idx]
            if corrupt:
                txt = txt.replace("MHz", "BAD").replace("Quartalsbericht", "FEHLER")

            n = len(txt)
            step = max(1, n // 6)
            pieces = [txt[i : i + step] for i in range(0, n, step)]
            ev_lines = [
                f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'content': pc}}]})}\n\n"
                for pc in pieces
            ]
            tail = {
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 512, "completion_tokens": 12, "total_tokens": 524},
            }
            tail_str = f"data: {json.dumps(tail)}\n\ndata: [DONE]\n\n"
            split_i = max(1, len(ev_lines) // 2)
            part_a = "".join(ev_lines[:split_i]).encode("utf-8")
            part_b = ("".join(ev_lines[split_i:]) + tail_str).encode("utf-8")

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(part_a) + len(part_b)))
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            time.sleep(ttft_delay_s)
            self.wfile.write(part_a)
            self.wfile.flush()
            time.sleep(burst_delay_s if speculative else burst_delay_s * 3.0)
            self.wfile.write(part_b)
            self.wfile.flush()

    return MockHandler


def run_self_test() -> int:
    """Pure-CPU self-test verifying demo mode, live mock SSE stack, and PARITY_FAIL gate."""
    t0 = time.perf_counter()

    # 1. Verify --demo 5-stage report + strict finite JSON + Markdown
    demo = run_maxstack_demo(max_cer_pct=0.0)
    assert demo["schema_version"] == MAXSTACK_SCHEMA_VERSION
    assert demo["void"] is False
    assert demo["parity_gate"] == "PASS"
    assert len(demo["comparison_table"]) == 5
    row_map = {r["stage"]: r for r in demo["comparison_table"]}
    assert row_map["Stock BF16"]["speedup_vs_stock"] == 1.0
    assert row_map["+W8A16 Marlin + MMFlash"]["speedup_vs_stock"] > 5.0
    for st in MAXSTACK_STAGES:
        assert row_map[st]["cer_pct"] == 0.0
    parsed_demo = json.loads(maxstack_to_json(demo))
    assert parsed_demo["best_stage"] == "+W8A16 Marlin + MMFlash"
    md_demo = render_maxstack_markdown(demo)
    for st in MAXSTACK_STAGES:
        assert st in md_demo

    # 2. Spin up local mock OpenAI Vision SSE servers for Stock vs +MMFlash D-PACE vs Corrupted
    texts = [d["text"] for d in DEMO_DOMAIN_TEXTS[:2]]
    srv_stock = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0),
        _make_mock_vision_handler(ttft_delay_s=0.030, burst_delay_s=0.025, speculative=False, page_texts=texts),
    )
    srv_fast = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0),
        _make_mock_vision_handler(ttft_delay_s=0.006, burst_delay_s=0.020, speculative=True, page_texts=texts),
    )
    srv_bad = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0),
        _make_mock_vision_handler(ttft_delay_s=0.006, burst_delay_s=0.020, speculative=True, page_texts=texts, corrupt=True),
    )
    threads = [
        threading.Thread(target=srv.serve_forever, daemon=True)
        for srv in (srv_stock, srv_fast, srv_bad)
    ]
    for th in threads:
        th.start()

    try:
        u_stock = f"http://127.0.0.1:{srv_stock.server_address[1]}/v1"
        u_fast = f"http://127.0.0.1:{srv_fast.server_address[1]}/v1"
        u_bad = f"http://127.0.0.1:{srv_bad.server_address[1]}/v1"

        rep_stock = benchmark_stage_live(
            "Stock BF16", u_stock, num_pages=2, width=280, height=392, concurrency_override=(1,), poll_memory=False
        )
        rep_fast = benchmark_stage_live(
            "+MMFlash D-PACE",
            u_fast,
            num_pages=2,
            width=280,
            height=392,
            concurrency_override=(2,),
            baseline_pages=rep_stock["pages"],
            max_cer_pct=0.0,
            poll_memory=False,
        )
        rep_bad = benchmark_stage_live(
            "+W8A16 Marlin + MMFlash",
            u_bad,
            num_pages=2,
            width=280,
            height=392,
            concurrency_override=(2,),
            baseline_pages=rep_stock["pages"],
            max_cer_pct=0.0,
            poll_memory=False,
        )

        cmp_ok = build_maxstack_comparison({"Stock BF16": rep_stock, "+MMFlash D-PACE": rep_fast}, max_cer_pct=0.0)
        assert cmp_ok["void"] is False
        assert cmp_ok["parity_gate"] == "PASS"
        ok_rows = {r["stage"]: r for r in cmp_ok["comparison_table"]}
        assert ok_rows["+MMFlash D-PACE"]["speedup_vs_stock"] > 1.5
        assert ok_rows["+MMFlash D-PACE"]["cer_pct"] == 0.0

        cmp_fail = build_maxstack_comparison(
            {"Stock BF16": rep_stock, "+W8A16 Marlin + MMFlash": rep_bad}, max_cer_pct=0.0
        )
        assert cmp_fail["void"] is True
        assert cmp_fail["parity_gate"] == "PARITY_FAIL"
        bad_rows = {r["stage"]: r for r in cmp_fail["comparison_table"]}
        assert bad_rows["+W8A16 Marlin + MMFlash"]["parity_gate"] == "PARITY_FAIL"
        assert bad_rows["+W8A16 Marlin + MMFlash"]["cer_pct"] > 0.0

        # Verify JSON/MD round-trip & merge
        with tempfile.TemporaryDirectory(prefix="chandra2_maxstack_test_") as td:
            td_p = Path(td)
            j_s = td_p / "stock.json"
            j_f = td_p / "fast.json"
            j_out = td_p / "merged.json"
            m_out = td_p / "merged.md"
            _atomic_write_text(j_s, ocr_bench_to_json(rep_stock), mode=0o644)
            _atomic_write_text(j_f, ocr_bench_to_json(rep_fast), mode=0o644)
            with contextlib.redirect_stdout(io.StringIO()):
                rc_merge = main(["--merge-json", str(j_s), "--merge-json", str(j_f), "--merge-only", "--out-json", str(j_out), "--out-md", str(m_out)])
            assert rc_merge == 0
            assert j_out.is_file() and m_out.is_file()
            assert json.loads(j_out.read_text(encoding="utf-8"))["parity_gate"] == "PASS"
    finally:
        for srv in (srv_stock, srv_fast, srv_bad):
            srv.shutdown()
            srv.server_close()

    dt = time.perf_counter() - t0
    print(f"[SELF-TEST PASS] 5-stage demo + live mock SSE speedup + 0.0% CER PASS & PARITY_FAIL gate OK in {dt:.2f}s")
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Chandra-OCR-2 Maximum-Stack Benchmark & Zero-CER Parity Gate (integrates rooflab ocr-bench)."
    )
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1", help="OpenAI Vision endpoint URL (default: http://127.0.0.1:8000/v1)")
    ap.add_argument("--stage", default="+MMFlash D-PACE", help="Stage name for single --url benchmark (default: '+MMFlash D-PACE')")
    ap.add_argument("--stage-url", action="append", default=[], help="Repeatable STAGE=URL pairs to benchmark multiple servers")
    ap.add_argument("--model", default=None, help="Optional model ID override")
    ap.add_argument("--input", "-i", default=None, help="Optional PDF/image/folder path (defaults to deterministic synthetic PNGs)")
    ap.add_argument("--pages", type=int, default=5, help="Synthetic or max input pages (default: 5)")
    ap.add_argument("--width", type=int, default=1024, help="Synthetic PNG width (default: 1024)")
    ap.add_argument("--height", type=int, default=1408, help="Synthetic PNG height (default: 1408)")
    ap.add_argument("--concurrency", default=None, help="Optional comma-separated concurrency override")
    ap.add_argument("--rounds", type=int, default=1, help="Timed rounds per concurrency level (default: 1)")
    ap.add_argument("--max-tokens", type=int, default=1024, help="Max output tokens per page (default: 1024)")
    ap.add_argument("--timeout", type=float, default=180.0, help="Per-request timeout in seconds (default: 180)")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"), help="Optional Bearer API key")
    ap.add_argument("--allow-insecure-http", action="store_true", help="Allow Bearer key over non-loopback http://")
    ap.add_argument("--no-mem-poll", action="store_true", help="Disable background NVML/AMD sysfs memory polling")
    ap.add_argument("--pixel-lossless", action="store_true", help="Disable margin-trim and 28px padding to preserve exact data-bbox coordinates (0.0%% CER)")
    ap.add_argument("--baseline", "--baseline-json", dest="baseline", default=None, help="Optional Stock BF16 baseline JSON for CER gate")
    ap.add_argument("--max-cer-pct", type=float, default=0.0, help="Maximum allowed CER %% for parity gate (default: 0.0)")
    ap.add_argument("--merge-json", action="append", default=[], help="Optional prior stage/maxstack JSONs to merge")
    ap.add_argument("--merge-only", action="store_true", help="Only merge --merge-json files without live HTTP requests")
    ap.add_argument("--out-json", default=None, help="Optional output path for merged strict finite JSON report")
    ap.add_argument("--out-md", default=None, help="Optional output path for Markdown comparison table")
    ap.add_argument("--json", action="store_true", help="Print strict finite JSON report to stdout")
    ap.add_argument("--demo", action="store_true", help="Run deterministic 5-stage offline RTX 3090 stack simulation")
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU self-test with mock OpenAI Vision SSE servers")
    return ap.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    if args.demo:
        report = run_maxstack_demo(max_cer_pct=float(args.max_cer_pct))
    else:
        stage_reports = _load_merged_stage_reports(args.merge_json) if args.merge_json else {}
        conc_override = (
            [int(tok.strip()) for tok in str(args.concurrency).split(",") if tok.strip()]
            if args.concurrency
            else None
        )
        baseline_obj: Any = args.baseline
        if isinstance(baseline_obj, str) and Path(baseline_obj).is_file():
            loaded_bl = _load_merged_stage_reports([baseline_obj])
            if "Stock BF16" in loaded_bl:
                baseline_obj = loaded_bl["Stock BF16"]
            elif len(loaded_bl) == 1:
                baseline_obj = next(iter(loaded_bl.values()))
        if baseline_obj is None and "Stock BF16" in stage_reports:
            baseline_obj = stage_reports["Stock BF16"]

        if not args.merge_only:
            targets: list[tuple[str, str]] = []
            if args.stage_url:
                for item in args.stage_url:
                    if "=" not in item:
                        raise ValueError(f"--stage-url expects STAGE=URL, got {item!r}")
                    st_raw, u_raw = item.split("=", 1)
                    targets.append((resolve_stage_name(st_raw), u_raw.strip()))
            else:
                targets.append((resolve_stage_name(args.stage), str(args.url).strip()))

            # Ensure Stock BF16 runs first if present so its output serves as CER baseline
            targets.sort(key=lambda pair: (0 if pair[0] == "Stock BF16" else 1, pair[0]))
            for st_name, u_str in targets:
                rep = benchmark_stage_live(
                    st_name,
                    u_str,
                    model=args.model,
                    input_path=args.input,
                    num_pages=int(args.pages),
                    width=int(args.width),
                    height=int(args.height),
                    concurrency_override=conc_override,
                    rounds=int(args.rounds),
                    max_tokens=int(args.max_tokens),
                    timeout=float(args.timeout),
                    api_key=args.api_key,
                    baseline_pages=None if st_name == "Stock BF16" else baseline_obj,
                    max_cer_pct=float(args.max_cer_pct),
                    poll_memory=not bool(args.no_mem_poll),
                    allow_insecure_http=bool(args.allow_insecure_http),
                    pixel_lossless=bool(args.pixel_lossless),
                )
                stage_reports[st_name] = rep
                if st_name == "Stock BF16" and baseline_obj is None:
                    baseline_obj = rep

        if not stage_reports:
            raise ValueError("No benchmark stages to report (pass --demo, --url, --stage-url, or --merge-json)")

        report = build_maxstack_comparison(
            stage_reports,
            max_cer_pct=float(args.max_cer_pct),
            source_mode="live",
        )

    json_txt = maxstack_to_json(report)
    md_txt = render_maxstack_markdown(report)
    if args.out_json:
        _atomic_write_text(args.out_json, json_txt, mode=0o644)
    if args.out_md:
        _atomic_write_text(args.out_md, md_txt, mode=0o644)

    if args.json:
        print(json_txt, end="")
    else:
        print(md_txt, end="")
    return 2 if report.get("void") is True else 0


if __name__ == "__main__":
    raise SystemExit(main())
