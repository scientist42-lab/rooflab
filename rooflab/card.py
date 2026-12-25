"""Zero-dependency 880 x 440 px pure-SVG benchmark scorecard renderer (`rooflab card`).

Pure Python >= 3.10 standard library (zero numpy, zero matplotlib, zero em/en-dashes).
Renders a publication-grade, Okabe-Ito colorblind-safe SVG scorecard (light or dark
theme) purely from any `bench-api`, `compare`, `autopilot`, `fit`, `tier_b_probe`,
or `ab_gate` JSON report with zero hardcoded campaign numbers.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping
from xml.sax.saxutils import escape

__all__ = [
    "BOTTLENECK_TAGS",
    "CARD_HEIGHT",
    "CARD_WIDTH",
    "OKABE_ITO",
    "render_svg_card",
    "write_svg_card",
]

CARD_WIDTH = 880
CARD_HEIGHT = 440

BOTTLENECK_TAGS: tuple[str, ...] = (
    "MEMORY_BW",
    "PCIe/UMA",
    "COMPUTE",
    "LAUNCH",
)

# Okabe-Ito colorblind-safe palette
OKABE_ITO: dict[str, str] = {
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "reddish_purple": "#CC79A7",
    "black": "#000000",
}

_THEMES: dict[str, dict[str, str]] = {
    "light": {
        "bg": "#F8FAFC",
        "panel": "#FFFFFF",
        "panel_alt": "#F1F5F9",
        "border": "#CBD5E1",
        "text": "#0F172A",
        "muted": "#475569",
        "track": "#E2E8F0",
        "brand_bg": "#0F172A",
        "brand_fg": "#F8FAFC",
        "accent": OKABE_ITO["blue"],
        "good": OKABE_ITO["bluish_green"],
        "warn": OKABE_ITO["orange"],
        "void": OKABE_ITO["vermilion"],
        "compute": OKABE_ITO["reddish_purple"],
    },
    "dark": {
        "bg": "#0F172A",
        "panel": "#1E293B",
        "panel_alt": "#0B1220",
        "border": "#334155",
        "text": "#F8FAFC",
        "muted": "#94A3B8",
        "track": "#334155",
        "brand_bg": OKABE_ITO["sky_blue"],
        "brand_fg": "#0F172A",
        "accent": OKABE_ITO["sky_blue"],
        "good": OKABE_ITO["bluish_green"],
        "warn": OKABE_ITO["orange"],
        "void": OKABE_ITO["vermilion"],
        "compute": OKABE_ITO["reddish_purple"],
    },
}


_CTRL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")


def _ascii_clean(text: Any) -> str:
    s = str(text or "").replace("\u2014", "-").replace("\u2013", "-").replace("\t", " ")
    s = _CTRL_CHARS_RE.sub(" ", s)
    return s.encode("ascii", errors="replace").decode("ascii")


def _clip(text: Any, max_chars: int) -> str:
    clean = _ascii_clean(text).strip()
    if len(clean) <= max_chars:
        return clean
    if max_chars <= 3:
        return clean[:max_chars]
    return clean[: max_chars - 3] + "..."


def _xml_text(text: Any, max_chars: int | None = None) -> str:
    s = _clip(text, max_chars) if max_chars is not None else _ascii_clean(text)
    return escape(s, {'"': "&quot;", "'": "&apos;"})


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _is_bad_telemetry(val: Any) -> bool:
    """Return True when a non-None telemetry sample is non-numeric, non-finite, or negative."""
    if val is None:
        return False
    if isinstance(val, bool):
        return True
    try:
        f = float(val)
    except (TypeError, ValueError):
        return True
    return (not math.isfinite(f)) or f < 0.0


def _atomic_write_text(path: str | Path, text: str, *, mode: int = 0o644) -> Path:
    """Atomically write UTF-8 text via sibling temp file + os.fchmod + os.replace, refusing symlinks."""
    target = Path(path)
    if target.is_symlink():
        raise OSError(f"Refusing to write through symlink: {target}")
    for parent in target.parents:
        if parent.is_symlink():
            if sys.platform == "darwin" and str(parent) in ("/tmp", "/var", "/etc"):
                continue
            raise ValueError(f"Refusing to write through symlinked parent directory: {parent}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        raise OSError(f"Refusing to overwrite symlink: {target}")
    if target.exists() and target.is_dir():
        raise IsADirectoryError(f"Output path is a directory: {target}")
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            if hasattr(os, "fchmod"):
                os.fchmod(fh.fileno(), mode)
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        if target.is_symlink():
            raise OSError(f"Refusing to overwrite symlink: {target}")
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def _normalize_bottleneck_tag(raw: Any, *, is_void: bool = False) -> str:
    if is_void:
        return "VOID"
    s = str(raw or "").strip().upper()
    if not s:
        return "MEMORY_BW"
    if any(k in s for k in ("PCIE", "DMA", "UMA", "HOST_RAM")):
        return "PCIe/UMA"
    if any(k in s for k in ("COMPUTE", "ALU", "TENSOR")):
        return "COMPUTE"
    if any(k in s for k in ("LAUNCH", "DISPATCH", "BARRIER", "CLIFF", "GRAPH")):
        return "LAUNCH"
    if any(k in s for k in ("MEM", "BANDWIDTH", "BW")):
        return "MEMORY_BW"
    return "MEMORY_BW"


def _detect_card_schema(report: Mapping[str, Any]) -> str:
    if "arms" in report and "metrics" in report and "verdict" in report:
        return "compare"
    if "stage0_hardware" in report and "stage1_plan" in report:
        return "autopilot"
    if report.get("source") == "rooflab_tier_b_probe" or ("facts" in report and "tier_b" in report):
        return "tier_b_probe"
    if isinstance(report.get("levels"), list) and (
        "roofline_verdict" in report or "url" in report or "memory" in report
    ):
        return "bench-api"
    if "models" in report and "counts" in report and "hardware" in report:
        return "fit"
    if ("off_values" in report and "on_values" in report) or "pairs_executed" in report:
        return "ab_gate"
    return "generic"


def _report_fingerprint(report: Mapping[str, Any]) -> str:
    try:
        canon = json.dumps(report, sort_keys=True, default=str, allow_nan=False)
    except (TypeError, ValueError):
        canon = repr(sorted((str(k), str(v)) for k, v in report.items()))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:12]


def _extract_card_view(report: Mapping[str, Any], title_override: str | None) -> dict[str, Any]:
    schema = _detect_card_schema(report)
    timestamp = _ascii_clean(
        report.get("timestamp_utc") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    )

    hw_name = "unknown"
    topology = "unknown"
    engine = "auto"
    prov_badge = "PRIOR"
    is_void = False
    pct_ceiling: float | None = None
    bottleneck_raw = ""
    insight = ""

    kpi_decode_val = "n/a"
    kpi_decode_sub = "No decode rate"
    kpi_decode_note = ""

    kpi_prefill_val = "n/a"
    kpi_prefill_sub = "No prefill / TTFT"
    kpi_prefill_note = ""

    kpi_vram_val = "n/a"
    kpi_vram_sub = "No memory data"
    kpi_vram_note = ""

    kpi_safety_val = "SAFE"
    kpi_safety_sub = "Swap: n/a"
    kpi_safety_note = ""

    title = title_override or ""

    if schema == "bench-api":
        levels = sorted(
            [lv for lv in (report.get("levels") or []) if isinstance(lv, Mapping)],
            key=lambda x: _to_float(x.get("concurrency")) or 1.0,
        )
        lv0 = levels[0] if levels else {}
        lv_hi = levels[-1] if levels else {}
        mem = report.get("memory") or {}
        rv = report.get("roofline_verdict") or {}

        if not title:
            title = str(report.get("model") or "API Benchmark")
        hw_name = str(report.get("hardware") or mem.get("poller_source") or "API Endpoint")
        topology = str(report.get("topology") or "openai-sse")
        url_s = str(report.get("url") or "")
        ea = report.get("engine_adapter") or {}
        engine = str(
            (ea.get("engine") if isinstance(ea, Mapping) else None)
            or report.get("engine")
            or report.get("engine_preference")
            or ("vllm" if ":8000" in url_s else "sglang" if ":30000" in url_s else "ollama" if ":11434" in url_s else "openai-http")
        )

        raw_swap = report.get("vm_swap_kb") if "vm_swap_kb" in report else mem.get("vm_swap_kb")
        vm_swap = _to_float(raw_swap)
        raw_pv = mem.get("peak_vram_mib") if "peak_vram_mib" in mem else report.get("peak_vram_mib")
        pv = _to_float(raw_pv)
        raw_pg = mem.get("peak_gtt_mib") if "peak_gtt_mib" in mem else report.get("peak_gtt_mib")
        pg = _to_float(raw_pg)
        vram_cap = _to_float(report.get("vram_cap_mib") if report.get("vram_cap_mib") is not None else mem.get("vram_cap_mib"))
        gtt_cap = _to_float(report.get("gtt_cap_mib") if report.get("gtt_cap_mib") is not None else mem.get("gtt_cap_mib"))
        rv_verdict = str(rv.get("verdict") or "MEMORY_BW_BOUND")
        ok_tot = sum(int(_to_float(lv.get("requests_ok")) or 0) for lv in levels)
        req_tot = sum(int(_to_float(lv.get("requests_total")) or 0) for lv in levels)

        vram_breach = bool((pv is not None and vram_cap is not None and vram_cap > 0.0 and pv > vram_cap) or mem.get("vram_breach"))
        gtt_breach = bool((pg is not None and gtt_cap is not None and gtt_cap > 0.0 and pg > gtt_cap) or mem.get("gtt_breach"))
        bad_tel = _is_bad_telemetry(raw_swap) or _is_bad_telemetry(raw_pv) or _is_bad_telemetry(raw_pg)
        is_void = bool(
            report.get("void")
            or report.get("safety_void")
            or mem.get("swap_breach")
            or rv_verdict.upper() == "VOID"
            or (vm_swap is not None and vm_swap > 0.0)
            or bad_tel
            or vram_breach
            or gtt_breach
            or (req_tot > 0 and ok_tot == 0)
        )
        prov_raw = str(report.get("provenance") or "MEAS").upper()
        prov_badge = "VOID" if is_void else ("PRIOR" if prov_raw == "PRIOR" else "MEAS/B")

        tg = _to_float(lv0.get("per_stream_decode_tps"))
        agg = _to_float(lv_hi.get("aggregate_tps"))
        c0 = int(_to_float(lv0.get("concurrency")) or 1)
        chi = int(_to_float(lv_hi.get("concurrency")) or 1)
        if is_void:
            kpi_decode_val = "VOID"
            kpi_decode_sub = "VRAM cap breach" if (vram_breach or gtt_breach) else "Safety breach"
        elif tg is not None:
            kpi_decode_val = f"{tg:.1f} t/s"
            kpi_decode_sub = f"C={c0} per-stream"
            if agg is not None and chi > c0:
                kpi_decode_note = f"Peak agg {agg:.1f} t/s @ C={chi}"

        ttft50 = _to_float(lv0.get("ttft_p50_ms"))
        itl50 = _to_float(lv0.get("itl_p50_ms"))
        itl95 = _to_float(lv0.get("itl_p95_ms"))
        if ttft50 is not None:
            kpi_prefill_val = f"{ttft50:.0f} ms"
            kpi_prefill_sub = f"TTFT p50 (C={c0})"
            if itl50 is not None and itl95 is not None:
                kpi_prefill_note = f"ITL p50/95: {itl50:.1f}/{itl95:.1f} ms"

        mf = _to_float(mem.get("min_free_vram_mib"))
        if pv is not None:
            kpi_vram_val = f"{pv:.0f} MiB"
            kpi_vram_sub = f"Cap {vram_cap:.0f} MiB" if vram_cap is not None else f"Peak VRAM ({mem.get('poller_source', 'poller')})"
            if mf is not None:
                kpi_vram_note = f"Min free: {mf:.0f} MiB"
        elif pg is not None:
            kpi_vram_val = f"{pg:.0f} MiB"
            kpi_vram_sub = "Peak AMD GTT"

        sw_s = (
            f"{int(round(vm_swap))} kB"
            if vm_swap is not None
            else ("INVALID" if _is_bad_telemetry(raw_swap) else "N/A")
        )
        if is_void:
            kpi_safety_val = "VOID"
            kpi_safety_sub = f"Swap: {sw_s} | OK {ok_tot}/{req_tot}" if req_tot > 0 else f"Swap: {sw_s}"
            kpi_safety_note = "VRAM/GTT cap exceeded" if (vram_breach or gtt_breach) else "Gate invalidated"
        else:
            kpi_safety_val = f"OK {ok_tot}/{req_tot}" if req_tot > 0 else "SAFE"
            kpi_safety_sub = f"Swap: {sw_s}"
            scale_v = _to_float(lv_hi.get("scaling_vs_c1"))
            if scale_v is not None:
                kpi_safety_note = f"Scale C={chi}: {scale_v:.2f}x"

        pct_ceiling = _to_float(report.get("pct_silicon_ceiling") or report.get("pct_of_silicon_ceiling"))
        bottleneck_raw = rv_verdict
        if vram_breach and rv_verdict.upper() != "VOID":
            insight = f"VOID: VRAM cap exceeded ({pv:.0f} > {vram_cap:.0f} MiB)"
        elif gtt_breach and rv_verdict.upper() != "VOID":
            insight = f"VOID: GTT cap exceeded ({pg:.0f} > {gtt_cap:.0f} MiB)"
        else:
            insight = str(rv.get("reason") or f"API endpoint {url_s}")

    elif schema == "compare":
        arms = report.get("arms") or {}
        aa = arms.get("a") or {}
        ab = arms.get("b") or {}
        m_map = {str(m.get("key")): m for m in (report.get("metrics") or []) if isinstance(m, Mapping)}
        if not title:
            title = f"{aa.get('label', 'Arm A')} vs {ab.get('label', 'Arm B')}"
        hw_b = str(ab.get("hardware") or "unknown")
        hw_a = str(aa.get("hardware") or "unknown")
        hw_name = hw_b if hw_b != "unknown" else hw_a
        topology = f"{aa.get('schema', '?')} vs {ab.get('schema', '?')}"
        eng_a = str(
            aa.get("engine")
            or ((aa.get("engine_adapter") or {}).get("engine") if isinstance(aa.get("engine_adapter"), Mapping) else None)
            or aa.get("engine_preference")
            or "?"
        )
        eng_b = str(
            ab.get("engine")
            or ((ab.get("engine_adapter") or {}).get("engine") if isinstance(ab.get("engine_adapter"), Mapping) else None)
            or ab.get("engine_preference")
            or "?"
        )
        engine = eng_a if eng_a == eng_b else f"{eng_a} vs {eng_b}"

        tg_m = m_map.get("tg_tps") or {}
        pp_m = m_map.get("pp_tps") or {}
        ttft_m = m_map.get("ttft_ms") or {}
        vram_m = m_map.get("peak_vram_mib") or {}
        sw_m = m_map.get("vm_swap_kb") or {}
        ceil_m = m_map.get("pct_silicon_ceiling") or {}

        raw_swa, raw_swb = sw_m.get("val_a"), sw_m.get("val_b")
        swa = _to_float(raw_swa)
        swb = _to_float(raw_swb)
        raw_vra, raw_vrb = vram_m.get("val_a"), vram_m.get("val_b")
        va_vr = _to_float(raw_vra)
        vb_vr = _to_float(raw_vrb)

        bad_cmp_tel = any(_is_bad_telemetry(x) for x in (raw_swa, raw_swb, raw_vra, raw_vrb))
        is_void = bool(
            report.get("void")
            or str(report.get("verdict") or "").upper() == "VOID"
            or bad_cmp_tel
            or (swa is not None and swa > 0.0)
            or (swb is not None and swb > 0.0)
        )
        provs = {str(aa.get("provenance") or "UNKNOWN"), str(ab.get("provenance") or "UNKNOWN")}
        prov_badge = "VOID" if is_void else ("MEAS/B" if "MEAS" in provs else "PRIOR")

        tg_a = _to_float(tg_m.get("val_a"))
        tg_b = _to_float(tg_m.get("val_b"))
        tg_d = _to_float(tg_m.get("delta_pct"))
        if is_void:
            kpi_decode_val = "VOID"
            kpi_decode_sub = "No winner declared"
            kpi_decode_note = "Deltas suppressed"
        elif tg_a is not None and tg_b is not None:
            kpi_decode_val = f"{tg_a:.1f} -> {tg_b:.1f}"
            d_s = f"{tg_d:+.2f}%" if tg_d is not None else "n/a"
            kpi_decode_sub = f"t/s ({d_s})"
            kpi_decode_note = f"Winner: {report.get('winner_label', 'TIE')}"
        elif tg_b is not None or tg_a is not None:
            v = tg_b if tg_b is not None else tg_a
            kpi_decode_val = f"{v:.1f} t/s"
            kpi_decode_sub = "Single-arm decode"

        pp_a = _to_float(pp_m.get("val_a"))
        pp_b = _to_float(pp_m.get("val_b"))
        pp_d = _to_float(pp_m.get("delta_pct"))
        ttft_a = _to_float(ttft_m.get("val_a"))
        ttft_b = _to_float(ttft_m.get("val_b"))
        ttft_d = _to_float(ttft_m.get("delta_pct"))
        if pp_a is not None and pp_b is not None:
            kpi_prefill_val = f"{pp_a:.0f} -> {pp_b:.0f}"
            d_s = f"{pp_d:+.2f}%" if (not is_void and pp_d is not None) else ("VOID" if is_void else "")
            kpi_prefill_sub = f"Prefill t/s ({d_s})" if d_s else "Prefill t/s"
        elif ttft_a is not None and ttft_b is not None:
            kpi_prefill_val = f"{ttft_a:.0f} -> {ttft_b:.0f}"
            d_s = f"{ttft_d:+.2f}%" if (not is_void and ttft_d is not None) else ("VOID" if is_void else "")
            kpi_prefill_sub = f"TTFT ms ({d_s})" if d_s else "TTFT ms"

        if va_vr is not None and vb_vr is not None:
            kpi_vram_val = f"{va_vr:.0f} -> {vb_vr:.0f}"
            kpi_vram_sub = "Peak VRAM (MiB)"
        elif va_vr is not None or vb_vr is not None:
            v = vb_vr if vb_vr is not None else va_vr
            kpi_vram_val = f"{v:.0f} MiB"
            kpi_vram_sub = "Peak VRAM"

        aa_a = (aa.get("aa_status") or {}).get("status") if isinstance(aa.get("aa_status"), Mapping) else None
        aa_b = (ab.get("aa_status") or {}).get("status") if isinstance(ab.get("aa_status"), Mapping) else None
        swa_s = f"{int(round(swa))}" if swa is not None else ("INVALID" if _is_bad_telemetry(raw_swa) else "N/A")
        swb_s = f"{int(round(swb))}" if swb is not None else ("INVALID" if _is_bad_telemetry(raw_swb) else "N/A")
        if swa is None and swb is None and not _is_bad_telemetry(raw_swa) and not _is_bad_telemetry(raw_swb):
            sw_sub_s = "Swap: N/A"
            sw_note_s = "Swap: N/A"
        else:
            sw_sub_s = f"Swap: {swa_s}/{swb_s} kB"
            sw_note_s = f"Swap A={swa_s} B={swb_s} kB"
        if is_void:
            kpi_safety_val = "VOID"
            reasons = report.get("void_reasons") or ["Safety breach"]
            kpi_safety_sub = str(reasons[0])
            kpi_safety_note = sw_note_s
        else:
            kpi_safety_val = str(report.get("verdict") or "SAFE")
            kpi_safety_sub = sw_sub_s
            if aa_a or aa_b:
                kpi_safety_note = f"A/A: {aa_a or 'n/a'} / {aa_b or 'n/a'}"

        pct_ceiling = _to_float(ceil_m.get("val_b") if ceil_m.get("val_b") is not None else ceil_m.get("val_a"))
        ps = report.get("primary_stats") or {}
        pt = ps.get("paired_student_t")
        hl = ps.get("hodges_lehmann")
        pt_m = _to_float(pt.get("mean_delta_pct")) if isinstance(pt, Mapping) else None
        pt_lo = _to_float(pt.get("ci95_low_pct")) if isinstance(pt, Mapping) else None
        pt_hi = _to_float(pt.get("ci95_high_pct")) if isinstance(pt, Mapping) else None
        pt_p = _to_float(pt.get("p_value")) if isinstance(pt, Mapping) else None
        hl_s = _to_float(hl.get("shift_pct")) if isinstance(hl, Mapping) else None
        hl_p = _to_float(hl.get("mann_whitney_p_value")) if isinstance(hl, Mapping) else None
        if is_void:
            insight = "VOID: " + "; ".join(str(r) for r in (report.get("void_reasons") or ["safety breach"]))
        elif pt_m is not None and pt_lo is not None and pt_hi is not None and pt_p is not None:
            insight = (
                f"Paired t: {pt_m:+.2f}% "
                f"95%CI [{pt_lo:+.2f}%, {pt_hi:+.2f}%] "
                f"(p={pt_p:.4f})"
            )
        elif hl_s is not None and hl_p is not None:
            insight = (
                f"Hodges-Lehmann: {hl_s:+.2f}% "
                f"(MW p={hl_p:.4f})"
            )
        else:
            insight = f"Verdict: {report.get('verdict', 'INCONCLUSIVE')} | Winner: {report.get('winner_label', 'n/a')}"

    elif schema == "autopilot":
        st0 = report.get("stage0_hardware") or {}
        st1 = report.get("stage1_plan") or {}
        st2 = report.get("stage2_ab_gate") or {}
        bn = st1.get("bottleneck_breakdown") or {}
        ms = st1.get("model_summary") or {}
        mem0 = st0.get("memory_summary") or {}
        pareto0 = (st1.get("pareto_candidates") or [{}])[0]

        if not title:
            title = str(ms.get("name") or "Autopilot Report")
        hw_name = str(st0.get("gpu_name") or st0.get("profile_name") or "unknown")
        topology = str(st0.get("topology_class") or "unknown")
        ea_top = report.get("engine_adapter") or st1.get("engine_adapter") or {}
        engine = str(
            (ea_top.get("engine") if isinstance(ea_top, Mapping) else None)
            or (st1.get("selected_knobs") or {}).get("engine")
            or report.get("engine_preference")
            or st1.get("engine_preference")
            or report.get("engine")
            or "llamacpp"
        )

        executed = str(st2.get("status") or "").upper() == "EXECUTED"
        raw_sw_kb = st2.get("max_swap_delta_kb")
        sw_kb = _to_float(raw_sw_kb)
        raw_pv = st2.get("peak_vram_mib") if executed else pareto0.get("vram_mib")
        raw_pg = st2.get("peak_gtt_mib")
        pv = _to_float(raw_pv)
        pg = _to_float(raw_pg)
        bad_auto_tel = _is_bad_telemetry(raw_sw_kb) or _is_bad_telemetry(raw_pv) or _is_bad_telemetry(raw_pg)
        is_void = bool(
            st2.get("void")
            or st2.get("safety_void")
            or report.get("void")
            or report.get("safety_void")
            or str(st2.get("verdict") or "").upper() == "VOID"
            or (sw_kb is not None and sw_kb > 0.0)
            or bad_auto_tel
        )
        prov_badge = "VOID" if is_void else ("MEAS/B" if executed else "PRIOR")

        on_vals = [v for v in (_to_float(x) for x in (st2.get("on_values") or [])) if v is not None]
        tg_meas = statistics.mean(on_vals) if (executed and on_vals) else _to_float((st2.get("stats") or {}).get("mean_on"))
        tg_pred = _to_float(bn.get("predicted_tok_s"))
        tg_show = tg_meas if (executed and tg_meas is not None) else tg_pred
        if is_void:
            kpi_decode_val = "VOID"
            kpi_decode_sub = "Gate invalidated"
        elif tg_show is not None:
            kpi_decode_val = f"{tg_show:.1f} t/s"
            kpi_decode_sub = "Measured (AB/BA ON)" if (executed and tg_meas is not None) else "Predicted (F0/DAG)"
            if tg_pred is not None and tg_meas is not None and not is_void:
                kpi_decode_note = f"Model pred: {tg_pred:.1f} t/s"

        ceil_tps = _to_float(bn.get("silicon_ceiling_tok_s"))
        if tg_show is not None and tg_show > 0.0:
            kpi_prefill_val = f"{1000.0 / tg_show:.1f} ms"
            kpi_prefill_sub = "Decode TPOT"
            if ceil_tps is not None:
                kpi_prefill_note = f"Ceiling: {ceil_tps:.1f} t/s"

        usable_gpu = _to_float(mem0.get("usable_gpu_mib"))
        if pv is not None:
            kpi_vram_val = f"{pv:.0f} MiB"
            kpi_vram_sub = f"Cap {usable_gpu:.0f} MiB" if usable_gpu is not None else "Cap ? MiB"
            if pg is not None:
                kpi_vram_note = f"Peak GTT: {pg:.0f} MiB"

        sw_s = (
            f"Swap: {int(round(sw_kb))} kB"
            if sw_kb is not None
            else ("Swap: INVALID" if _is_bad_telemetry(raw_sw_kb) else "Swap: N/A")
        )
        par_s = str(st2.get("parity_status") or "NOT_RUN")
        if is_void:
            kpi_safety_val = "VOID"
            reasons = st2.get("failure_reasons") or (["Host swap detected"] if (sw_kb is not None and sw_kb > 0.0) else ["Safety breach"])
            kpi_safety_sub = str(reasons[0])
            kpi_safety_note = sw_s
        else:
            kpi_safety_val = str(st2.get("verdict") or "PLAN_ONLY")
            kpi_safety_sub = sw_s
            kpi_safety_note = f"Parity: {par_s}"

        pct_ceiling = _to_float(bn.get("pct_of_silicon_ceiling"))
        bottleneck_raw = str(bn.get("dominant_bottleneck") or "")
        insight = (
            "VOID: " + "; ".join(str(r) for r in (st2.get("failure_reasons") or ["Safety gate breach"]))
            if is_void
            else str(bn.get("next_highest_roi") or f"Placement: {pareto0.get('placement', 'auto')}")
        )

    elif schema == "fit":
        hw = report.get("hardware") or {}
        models = [m for m in (report.get("models") or []) if isinstance(m, Mapping)]
        runnable = [m for m in models if m.get("placement_mode") != "OOM"]
        best = max(runnable, key=lambda m: _to_float(m.get("pred_tg_tps")) or 0.0) if runnable else (models[0] if models else {})
        if not title:
            title = f"Fit: {best.get('model_name') or hw.get('name', 'Catalog')}"
        hw_name = str(hw.get("name") or "unknown")
        topology = str(hw.get("topology") or "unknown")
        ea = report.get("engine_adapter") or {}
        recs = report.get("engine_recommendations") or []
        first_rec_eng = recs[0].get("engine") if (isinstance(recs, list) and recs and isinstance(recs[0], Mapping)) else None
        engine = str(
            (ea.get("engine") if isinstance(ea, Mapping) else None)
            or best.get("recommended_engine")
            or first_rec_eng
            or report.get("engine")
            or report.get("engine_preference")
            or "llamacpp"
        )
        hw_prov = str(hw.get("provenance") or "PRIOR").upper()
        hw_meas = hw_prov.startswith("MEAS")
        prov_badge = "EST" if hw_meas else "PRIOR"
        hw_prov_label = "MEAS/A" if "MEAS/A" in hw_prov else ("MEAS/B" if hw_meas else hw_prov)

        pred_tg = _to_float(best.get("pred_tg_tps"))
        pred_pp = _to_float(best.get("pred_pp_tps") if best.get("pred_pp_tps") is not None else best.get("pred_pp512_tps"))
        if pred_tg is not None:
            kpi_decode_val = f"{pred_tg:.1f} t/s"
            kpi_decode_sub = str(best.get("model_name") or "Best runnable")
            kpi_decode_note = f"Mode: {best.get('placement_mode', '?')}"
        if pred_pp is not None:
            kpi_prefill_val = f"{pred_pp:.0f} t/s"
            kpi_prefill_sub = f"Prefill ({report.get('kv_dtype', 'q8_0')} KV)"
            kpi_prefill_note = f"Runnable: {len(runnable)}/{len(models)}"
        v_used = _to_float(best.get("vram_used_mib") if best.get("vram_used_mib") is not None else best.get("est_primary_mem_mib"))
        v_cap = _to_float(hw.get("vram_usable_mib") if hw.get("vram_usable_mib") is not None else hw.get("usable_vram_mib"))
        if v_used is not None:
            kpi_vram_val = f"{v_used:.0f} MiB"
            kpi_vram_sub = f"Usable cap {v_cap:.0f} MiB" if v_cap is not None else "Est. VRAM"
            safe_ctx = _to_float(best.get("max_safe_ctx"))
            if safe_ctx is not None:
                kpi_vram_note = f"Safe ctx: {int(round(safe_ctx))}"
        raw_fit_sw = report.get("vm_swap_kb")
        vm_sw = _to_float(raw_fit_sw)
        is_void = bool(report.get("void") or (vm_sw is not None and vm_sw > 0.0) or _is_bad_telemetry(raw_fit_sw))
        if is_void:
            prov_badge = "VOID"
            kpi_safety_val = "VOID"
            kpi_safety_sub = f"Swap: {int(round(vm_sw))} kB" if vm_sw is not None else "Swap: INVALID"
        else:
            kpi_safety_val = f"{len(runnable)}/{len(models)} FIT"
            kpi_safety_sub = f"Swap: {int(round(vm_sw))} kB" if vm_sw is not None else "Swap: N/A"
        kpi_safety_note = f"Fastest: {(report.get('recommendations') or {}).get('fastest_runnable') or 'none'}"
        pct_ceiling = _to_float(best.get("pct_silicon_ceiling"))
        bottleneck_raw = "PCIe/UMA" if best.get("placement_mode") == "HYBRID_MOE_CACHE" else "MEMORY_BW"
        insight = f"HW: {hw_prov_label} | Largest runnable: {(report.get('recommendations') or {}).get('largest_runnable') or 'none'}"

    elif schema == "tier_b_probe":
        tb = report.get("tier_b") or {}
        facts = report.get("facts") or {}
        gdev = report.get("gpu_device") or {}
        hmeta = report.get("host_meta") or {}
        lb_rows = [r for r in (tb.get("llama_bench_runs") or []) if isinstance(r, Mapping)]
        tg_rows = [r for r in lb_rows if r.get("phase") == "tg" and (_to_float(r.get("avg_ts")) or 0.0) > 0.0]
        pp_rows = [r for r in lb_rows if r.get("phase") == "pp" and (_to_float(r.get("avg_ts")) or 0.0) > 0.0]

        if not title:
            title = str(gdev.get("name") or report.get("profile_id") or "Tier-B Silicon Profile")
        hw_name = str(gdev.get("name") or hmeta.get("cpu_model") or "unknown")
        topology = "UMA" if gdev.get("integrated") else ("discrete_gpu" if report.get("gpu_available") else "cpu_only")
        devs = tb.get("target_devices") or []
        ea = report.get("engine_adapter") or {}
        raw_eng = (
            (ea.get("engine") if isinstance(ea, Mapping) else None)
            or report.get("engine")
            or report.get("engine_preference")
        )
        engine = str(raw_eng) if raw_eng else (f"llamacpp ({devs[0]})" if devs else "llamacpp")

        has_b = str(tb.get("status") or "").upper() == "MEASURED"
        has_a = str((facts.get("cpu_ram_total_mib") or {}).get("prov") or "").upper() == "MEAS"
        raw_sw_mib = hmeta.get("swap_used_mib")
        raw_sw_kb = report.get("vm_swap_kb")
        sw_mib = _to_float(raw_sw_mib)
        sw_kb = _to_float(raw_sw_kb)
        bad_tb_sw = _is_bad_telemetry(raw_sw_mib) or _is_bad_telemetry(raw_sw_kb)
        is_void = bool(
            report.get("void")
            or report.get("safety_void")
            or (sw_mib is not None and sw_mib > 0.0)
            or (sw_kb is not None and sw_kb > 0.0)
            or bad_tb_sw
        )
        prov_badge = "VOID" if is_void else ("MEAS/B" if has_b else ("MEAS/A" if has_a else "PRIOR"))

        gpu_bw = _to_float((facts.get("gpu_mem_bw_gbps") or {}).get("value"))
        cpu_bw = _to_float((facts.get("cpu_mem_bw_gbps") or {}).get("value"))
        if is_void:
            kpi_decode_val = "VOID"
            kpi_decode_sub = "Swap/Safety breach"
        elif tg_rows:
            tg_vals = [v for v in (_to_float(r.get("avg_ts")) for r in tg_rows) if v is not None]
            if tg_vals:
                tg = statistics.median(tg_vals)
                kpi_decode_val = f"{tg:.1f} t/s"
                kpi_decode_sub = "llama-bench tg"
                if gpu_bw is not None:
                    kpi_decode_note = f"GPU BW: {gpu_bw:.1f} GB/s"
        elif gpu_bw is not None:
            kpi_decode_val = f"{gpu_bw:.1f} GB/s"
            kpi_decode_sub = "GPU CPY (>64 MiB)"
            if cpu_bw is not None:
                kpi_decode_note = f"CPU BW: {cpu_bw:.1f} GB/s"
        elif cpu_bw is not None:
            kpi_decode_val = f"{cpu_bw:.1f} GB/s"
            kpi_decode_sub = "CPU CPY (>64 MiB)"

        fa_us = _to_float((facts.get("flash_attn_long_ctx_floor_us") or {}).get("value"))
        if pp_rows:
            pp_vals = [v for v in (_to_float(r.get("avg_ts")) for r in pp_rows) if v is not None]
            if pp_vals:
                pp = statistics.median(pp_vals)
                kpi_prefill_val = f"{pp:.0f} t/s"
                kpi_prefill_sub = "llama-bench pp"
                if fa_us is not None:
                    kpi_prefill_note = f"FA floor: {fa_us:.0f} us"
        elif fa_us is not None:
            kpi_prefill_val = f"{fa_us:.0f} us"
            kpi_prefill_sub = "FLASH_ATTN floor"

        v_tot = _to_float(gdev.get("total_vram_mib"))
        g_tot = _to_float(gdev.get("gtt_total_mib"))
        free_vr = _to_float(gdev.get("free_vram_mib"))
        if v_tot is not None:
            kpi_vram_val = f"{v_tot:.0f} MiB"
            kpi_vram_sub = f"Free: {free_vr:.0f} MiB" if free_vr is not None else "Free: ? MiB"
            if g_tot is not None:
                kpi_vram_note = f"GTT: {g_tot:.0f} MiB"

        aa = tb.get("aa_determinism") or {}
        if is_void:
            kpi_safety_val = "VOID"
        elif aa.get("self_consistent") is True and (sw_mib is not None and sw_mib == 0.0):
            kpi_safety_val = "PASS"
        else:
            kpi_safety_val = "SAFE"
        if sw_mib is not None:
            kpi_safety_sub = f"Host swap: {int(round(sw_mib))} MiB"
        elif sw_kb is not None:
            kpi_safety_sub = f"Swap: {int(round(sw_kb))} kB"
        elif bad_tb_sw:
            kpi_safety_sub = "Swap: INVALID"
        else:
            kpi_safety_sub = "Swap: N/A"
        aa_cv = _to_float(aa.get("aa_cv_pct"))
        if aa:
            kpi_safety_note = f"A/A CV={aa_cv:.2f}%" if aa_cv is not None else "A/A CV=?"

        pct_ceiling = _to_float(report.get("pct_silicon_ceiling"))
        mmap_cmp = tb.get("mmap_comparison") or {}
        if is_void:
            if sw_mib is not None and sw_mib > 0.0:
                insight = f"VOID: host swap active ({sw_mib:.1f} MiB)"
            elif sw_kb is not None and sw_kb > 0.0:
                insight = f"VOID: swap active ({sw_kb:.0f} kB)"
            elif bad_tb_sw:
                insight = "VOID: non-finite or negative swap telemetry"
            else:
                insight = "VOID: probe safety breach"
        elif mmap_cmp:
            d_pct = _to_float(mmap_cmp.get("tg_delta_pct"))
            d_s = f"{d_pct:+.2f}%" if d_pct is not None else "n/a"
            insight = (
                f"load_mode={mmap_cmp.get('recommended_load_mode', '?')} "
                f"(none vs mmap: {d_s})"
            )
        else:
            warns = report.get("os_warnings") or []
            insight = str(warns[0]) if warns else f"Devices probed: {', '.join(str(d) for d in devs) or 'none'}"

    else:
        # Generic or ab_gate report
        if not title:
            title = str(report.get("label") or report.get("model") or "rooflab Report")
        hw_name = str(report.get("hardware") or "unknown")
        topology = str(report.get("topology") or "unknown")
        ea = report.get("engine_adapter") or {}
        engine = str(
            (ea.get("engine") if isinstance(ea, Mapping) else None)
            or report.get("engine")
            or report.get("engine_preference")
            or "auto"
        )
        raw_sw = report.get("vm_swap_kb") if "vm_swap_kb" in report else report.get("max_swap_delta_kb")
        vm_sw = _to_float(raw_sw)
        raw_pv = report.get("peak_vram_mib")
        pv = _to_float(raw_pv)
        vram_cap = _to_float(report.get("vram_cap_mib"))
        vram_breach = bool(pv is not None and vram_cap is not None and vram_cap > 0.0 and pv > vram_cap)
        bad_gen_tel = _is_bad_telemetry(raw_sw) or _is_bad_telemetry(raw_pv)
        is_void = bool(
            report.get("void")
            or report.get("safety_void")
            or str(report.get("verdict") or "").upper() == "VOID"
            or (vm_sw is not None and vm_sw > 0.0)
            or bad_gen_tel
            or vram_breach
        )
        prov_raw = str(report.get("provenance") or "MEAS").upper()
        prov_badge = "VOID" if is_void else ("PRIOR" if prov_raw == "PRIOR" else "MEAS/B")

        tg = _to_float(report.get("tg_tps") or (report.get("stats") or {}).get("mean_on"))
        pp = _to_float(report.get("pp_tps"))
        ttft = _to_float(report.get("ttft_ms"))
        if is_void:
            kpi_decode_val = "VOID"
            kpi_decode_sub = "VRAM cap breach" if vram_breach else "Safety breach"
        elif tg is not None:
            kpi_decode_val = f"{tg:.1f} t/s"
            kpi_decode_sub = "Decode throughput"
        if pp is not None:
            kpi_prefill_val = f"{pp:.0f} t/s"
            kpi_prefill_sub = "Prefill throughput"
        elif ttft is not None:
            kpi_prefill_val = f"{ttft:.0f} ms"
            kpi_prefill_sub = "TTFT"
        if pv is not None:
            kpi_vram_val = f"{pv:.0f} MiB"
            kpi_vram_sub = f"Cap {vram_cap:.0f} MiB" if vram_cap is not None else "Peak VRAM"
        kpi_safety_val = "VOID" if is_void else str(report.get("verdict") or "SAFE")
        kpi_safety_sub = (
            f"Swap: {int(round(vm_sw))} kB"
            if vm_sw is not None
            else ("Swap: INVALID" if _is_bad_telemetry(raw_sw) else "Swap: N/A")
        )
        kpi_safety_note = f"Parity: {report.get('parity_status', 'n/a')}"
        pct_ceiling = _to_float(report.get("pct_silicon_ceiling") or report.get("pct_of_silicon_ceiling"))
        bottleneck_raw = str(report.get("bottleneck") or report.get("dominant_bottleneck") or "")
        insight = "; ".join(str(r) for r in (report.get("failure_reasons") or [])) if is_void else str(report.get("summary") or "")

    b_tag = _normalize_bottleneck_tag(bottleneck_raw, is_void=is_void)
    return {
        "schema": schema,
        "title": title,
        "hw_name": hw_name,
        "topology": topology,
        "engine": engine,
        "prov_badge": prov_badge,
        "is_void": is_void,
        "timestamp": timestamp,
        "fingerprint": _report_fingerprint(report),
        "pct_ceiling": pct_ceiling,
        "bottleneck_tag": b_tag,
        "insight": insight or "Pure-report physics telemetry (zero hardcoded baselines)",
        "kpis": [
            ("DECODE T/S", kpi_decode_val, kpi_decode_sub, kpi_decode_note),
            ("TTFT / PREFILL", kpi_prefill_val, kpi_prefill_sub, kpi_prefill_note),
            ("PEAK VRAM / GTT", kpi_vram_val, kpi_vram_sub, kpi_vram_note),
            ("SWAP & PARITY", kpi_safety_val, kpi_safety_sub, kpi_safety_note),
        ],
    }


def render_svg_card(
    report: Mapping[str, Any],
    *,
    title: str | None = None,
    theme: str = "light",
) -> str:
    """Render an 880 x 440 px pure-SVG benchmark scorecard from a report dict."""
    t_key = str(theme or "light").strip().lower()
    if t_key not in _THEMES:
        raise ValueError(f"Invalid theme {theme!r}; expected 'light' or 'dark'")
    pal = _THEMES[t_key]
    view = _extract_card_view(report, title_override=title)

    prov = view["prov_badge"]
    if prov == "VOID":
        badge_bg = pal["void"]
    elif prov == "MEAS/B":
        badge_bg = pal["good"]
    elif prov in ("MEAS/A", "EST"):
        badge_bg = pal["accent"]
    else:
        badge_bg = pal["warn"]

    btag = view["bottleneck_tag"]
    if btag == "VOID":
        btag_bg = pal["void"]
    elif btag == "PCIe/UMA":
        btag_bg = pal["warn"]
    elif btag == "COMPUTE":
        btag_bg = pal["compute"]
    elif btag == "LAUNCH":
        btag_bg = pal["warn"]
    else:
        btag_bg = pal["accent"]

    pct = view["pct_ceiling"]
    if view["is_void"] or pct is None:
        pct_text = "VOID" if view["is_void"] else "n/a"
        fill_w = 0.0
    else:
        pct_clamped = max(0.0, min(100.0, float(pct)))
        pct_text = f"{pct_clamped:.1f}%"
        fill_w = round(796.0 * (pct_clamped / 100.0), 1)

    font_sans = "ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif"
    font_mono = "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{CARD_WIDTH}" height="{CARD_HEIGHT}" '
        f'viewBox="0 0 {CARD_WIDTH} {CARD_HEIGHT}" role="img" '
        f'aria-label="rooflab scorecard: {_xml_text(view["title"], 80)}">',
        f'  <rect x="0" y="0" width="{CARD_WIDTH}" height="{CARD_HEIGHT}" rx="12" fill="{pal["bg"]}" stroke="{pal["border"]}" stroke-width="1.5"/>',
        # Header panel
        f'  <rect x="24" y="16" width="832" height="74" rx="10" fill="{pal["panel"]}" stroke="{pal["border"]}" stroke-width="1"/>',
        f'  <rect x="36" y="26" width="80" height="24" rx="6" fill="{pal["brand_bg"]}"/>',
        f'  <text x="76" y="42" text-anchor="middle" font-family="{font_mono}" font-size="12" font-weight="700" fill="{pal["brand_fg"]}">rooflab</text>',
        f'  <text x="128" y="44" font-family="{font_sans}" font-size="18" font-weight="700" fill="{pal["text"]}">{_xml_text(view["title"], 52)}</text>',
        f'  <text x="36" y="74" font-family="{font_sans}" font-size="12" fill="{pal["muted"]}">'
        f'HW: {_xml_text(view["hw_name"], 32)} | Topo: {_xml_text(view["topology"], 22)} | Engine: {_xml_text(view["engine"], 22)}</text>',
        # Provenance badge
        f'  <rect x="736" y="28" width="106" height="30" rx="8" fill="{badge_bg}"/>',
        f'  <text x="789" y="48" text-anchor="middle" font-family="{font_mono}" font-size="13" font-weight="700" fill="#FFFFFF">{_xml_text(prov, 12)}</text>',
    ]

    # 4 Hero KPI cards
    kpi_accents = [
        pal["void"] if view["is_void"] else pal["accent"],
        pal["good"],
        pal["compute"],
        pal["void"] if view["is_void"] else pal["good"],
    ]
    for idx, (lbl, val, sub, note) in enumerate(view["kpis"]):
        cx = 24 + idx * (196 + 16)
        cy = 104
        acc = kpi_accents[idx]
        val_size = 16 if len(val) > 13 else (19 if len(val) > 9 else 23)
        parts.extend(
            [
                f'  <rect x="{cx}" y="{cy}" width="196" height="130" rx="10" fill="{pal["panel"]}" stroke="{pal["border"]}" stroke-width="1"/>',
                f'  <rect x="{cx}" y="{cy}" width="196" height="5" rx="2" fill="{acc}"/>',
                f'  <text x="{cx + 14}" y="{cy + 28}" font-family="{font_mono}" font-size="11" font-weight="700" fill="{pal["muted"]}">{_xml_text(lbl, 22)}</text>',
                f'  <text x="{cx + 14}" y="{cy + 68}" font-family="{font_sans}" font-size="{val_size}" font-weight="700" fill="{acc if val == "VOID" else pal["text"]}">{_xml_text(val, 18)}</text>',
                f'  <text x="{cx + 14}" y="{cy + 95}" font-family="{font_sans}" font-size="12" fill="{pal["muted"]}">{_xml_text(sub, 25)}</text>',
                f'  <text x="{cx + 14}" y="{cy + 115}" font-family="{font_sans}" font-size="11" fill="{pal["muted"]}">{_xml_text(note, 27)}</text>',
            ]
        )

    # Silicon Ceiling panel + bottleneck tag
    parts.extend(
        [
            f'  <rect x="24" y="250" width="832" height="124" rx="10" fill="{pal["panel"]}" stroke="{pal["border"]}" stroke-width="1"/>',
            f'  <text x="42" y="278" font-family="{font_sans}" font-size="14" font-weight="700" fill="{pal["text"]}">% of Silicon Ceiling</text>',
            f'  <text x="692" y="278" text-anchor="end" font-family="{font_mono}" font-size="14" font-weight="700" fill="{pal["void"] if view["is_void"] else pal["text"]}">{_xml_text(pct_text, 10)}</text>',
            f'  <rect x="706" y="260" width="132" height="24" rx="6" fill="{btag_bg}"/>',
            f'  <text x="772" y="276" text-anchor="middle" font-family="{font_mono}" font-size="11" font-weight="700" fill="#FFFFFF">{_xml_text(btag, 14)}</text>',
            f'  <rect x="42" y="298" width="796" height="16" rx="8" fill="{pal["track"]}"/>',
        ]
    )
    if fill_w > 0.0:
        parts.append(
            f'  <rect x="42" y="298" width="{fill_w}" height="16" rx="8" fill="{btag_bg}"/>'
        )

    for tick_pct, tx in ((0, 42), (25, 241), (50, 440), (75, 639), (100, 838)):
        anc = "start" if tick_pct == 0 else ("end" if tick_pct == 100 else "middle")
        parts.append(
            f'  <text x="{tx}" y="330" text-anchor="{anc}" font-family="{font_mono}" font-size="10" fill="{pal["muted"]}">{tick_pct}%</text>'
        )

    parts.extend(
        [
            f'  <text x="42" y="356" font-family="{font_sans}" font-size="12" fill="{pal["void"] if view["is_void"] else pal["muted"]}">{_xml_text(view["insight"], 92)}</text>',
            # Footer
            f'  <line x1="24" y1="392" x2="856" y2="392" stroke="{pal["border"]}" stroke-width="1"/>',
            f'  <text x="24" y="418" font-family="{font_mono}" font-size="11" fill="{pal["muted"]}">schema={_xml_text(view["schema"], 16)} | ts={_xml_text(view["timestamp"], 24)} | theme={_xml_text(t_key, 8)}</text>',
            f'  <text x="856" y="418" text-anchor="end" font-family="{font_mono}" font-size="11" fill="{pal["muted"]}">fingerprint: {_xml_text(view["fingerprint"], 16)}</text>',
            "</svg>",
        ]
    )
    return "\n".join(parts) + "\n"


def write_svg_card(
    report: Mapping[str, Any],
    out_path: str | Path,
    *,
    title: str | None = None,
    theme: str = "light",
) -> Path:
    """Render an SVG scorecard and atomically write it to `out_path`, returning the Path."""
    svg = render_svg_card(report, title=title, theme=theme)
    return _atomic_write_text(out_path, svg, mode=0o644)
