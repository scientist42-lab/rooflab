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
import statistics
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


def _ascii_clean(text: Any) -> str:
    s = str(text or "").replace("\u2014", "-").replace("\u2013", "-").replace("\t", " ")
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
            key=lambda x: int(x.get("concurrency") or 1),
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
        engine = str(report.get("engine") or ("vllm" if ":8000" in url_s else "sglang" if ":30000" in url_s else "ollama" if ":11434" in url_s else "openai-http"))

        vm_swap = _to_float(report.get("vm_swap_kb") if report.get("vm_swap_kb") is not None else mem.get("vm_swap_kb"))
        rv_verdict = str(rv.get("verdict") or "MEMORY_BW_BOUND")
        ok_tot = sum(int(lv.get("requests_ok") or 0) for lv in levels)
        req_tot = sum(int(lv.get("requests_total") or 0) for lv in levels)
        is_void = bool(
            report.get("void")
            or rv_verdict.upper() == "VOID"
            or (vm_swap is not None and vm_swap > 0.0)
            or (req_tot > 0 and ok_tot == 0)
        )
        prov_raw = str(report.get("provenance") or "MEAS").upper()
        prov_badge = "VOID" if is_void else ("PRIOR" if prov_raw == "PRIOR" else "MEAS/B")

        tg = _to_float(lv0.get("per_stream_decode_tps"))
        agg = _to_float(lv_hi.get("aggregate_tps"))
        c0 = int(lv0.get("concurrency") or 1)
        chi = int(lv_hi.get("concurrency") or 1)
        if is_void:
            kpi_decode_val = "VOID"
            kpi_decode_sub = "Safety breach"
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

        pv = _to_float(mem.get("peak_vram_mib"))
        pg = _to_float(mem.get("peak_gtt_mib"))
        mf = _to_float(mem.get("min_free_vram_mib"))
        if pv is not None:
            kpi_vram_val = f"{pv:.0f} MiB"
            kpi_vram_sub = f"Peak VRAM ({mem.get('poller_source', 'poller')})"
            if mf is not None:
                kpi_vram_note = f"Min free: {mf:.0f} MiB"
        elif pg is not None:
            kpi_vram_val = f"{pg:.0f} MiB"
            kpi_vram_sub = "Peak AMD GTT"

        sw_s = f"{int(round(vm_swap))} kB" if vm_swap is not None else "0 kB"
        if is_void:
            kpi_safety_val = "VOID"
            kpi_safety_sub = f"Swap: {sw_s} | OK {ok_tot}/{req_tot}"
            kpi_safety_note = "Gate invalidated"
        else:
            kpi_safety_val = f"OK {ok_tot}/{req_tot}" if req_tot > 0 else "SAFE"
            kpi_safety_sub = f"Swap: {sw_s}"
            if lv_hi.get("scaling_vs_c1") is not None:
                kpi_safety_note = f"Scale C={chi}: {float(lv_hi['scaling_vs_c1']):.2f}x"

        pct_ceiling = _to_float(report.get("pct_silicon_ceiling") or report.get("pct_of_silicon_ceiling"))
        bottleneck_raw = rv_verdict
        insight = str(rv.get("reason") or f"API endpoint {url_s}")

    elif schema == "compare":
        arms = report.get("arms") or {}
        aa = arms.get("a") or {}
        ab = arms.get("b") or {}
        m_map = {str(m.get("key")): m for m in (report.get("metrics") or []) if isinstance(m, Mapping)}
        is_void = bool(report.get("void"))
        if not title:
            title = f"{aa.get('label', 'Arm A')} vs {ab.get('label', 'Arm B')}"
        hw_b = str(ab.get("hardware") or "unknown")
        hw_a = str(aa.get("hardware") or "unknown")
        hw_name = hw_b if hw_b != "unknown" else hw_a
        topology = f"{aa.get('schema', '?')} vs {ab.get('schema', '?')}"
        eng_a = str(aa.get("engine") or "?")
        eng_b = str(ab.get("engine") or "?")
        engine = eng_a if eng_a == eng_b else f"{eng_a} vs {eng_b}"

        provs = {str(aa.get("provenance") or "UNKNOWN"), str(ab.get("provenance") or "UNKNOWN")}
        prov_badge = "VOID" if is_void else ("MEAS/B" if "MEAS" in provs else "PRIOR")

        tg_m = m_map.get("tg_tps") or {}
        pp_m = m_map.get("pp_tps") or {}
        ttft_m = m_map.get("ttft_ms") or {}
        vram_m = m_map.get("peak_vram_mib") or {}
        sw_m = m_map.get("vm_swap_kb") or {}
        ceil_m = m_map.get("pct_silicon_ceiling") or {}

        if is_void:
            kpi_decode_val = "VOID"
            kpi_decode_sub = "No winner declared"
            kpi_decode_note = "Deltas suppressed"
        elif tg_m.get("val_a") is not None and tg_m.get("val_b") is not None:
            kpi_decode_val = f"{float(tg_m['val_a']):.1f} -> {float(tg_m['val_b']):.1f}"
            d_s = f"{float(tg_m['delta_pct']):+.2f}%" if tg_m.get("delta_pct") is not None else "n/a"
            kpi_decode_sub = f"t/s ({d_s})"
            kpi_decode_note = f"Winner: {report.get('winner_label', 'TIE')}"
        elif tg_m.get("val_b") is not None or tg_m.get("val_a") is not None:
            v = tg_m.get("val_b") if tg_m.get("val_b") is not None else tg_m.get("val_a")
            kpi_decode_val = f"{float(v):.1f} t/s"
            kpi_decode_sub = "Single-arm decode"

        if pp_m.get("val_a") is not None and pp_m.get("val_b") is not None:
            kpi_prefill_val = f"{float(pp_m['val_a']):.0f} -> {float(pp_m['val_b']):.0f}"
            d_s = f"{float(pp_m['delta_pct']):+.2f}%" if (not is_void and pp_m.get("delta_pct") is not None) else ("VOID" if is_void else "")
            kpi_prefill_sub = f"Prefill t/s ({d_s})" if d_s else "Prefill t/s"
        elif ttft_m.get("val_a") is not None and ttft_m.get("val_b") is not None:
            kpi_prefill_val = f"{float(ttft_m['val_a']):.0f} -> {float(ttft_m['val_b']):.0f}"
            d_s = f"{float(ttft_m['delta_pct']):+.2f}%" if (not is_void and ttft_m.get("delta_pct") is not None) else ("VOID" if is_void else "")
            kpi_prefill_sub = f"TTFT ms ({d_s})" if d_s else "TTFT ms"

        va_vr, vb_vr = vram_m.get("val_a"), vram_m.get("val_b")
        if va_vr is not None and vb_vr is not None:
            kpi_vram_val = f"{float(va_vr):.0f} -> {float(vb_vr):.0f}"
            kpi_vram_sub = "Peak VRAM (MiB)"
        elif va_vr is not None or vb_vr is not None:
            v = vb_vr if vb_vr is not None else va_vr
            kpi_vram_val = f"{float(v):.0f} MiB"
            kpi_vram_sub = "Peak VRAM"

        swa, swb = sw_m.get("val_a"), sw_m.get("val_b")
        aa_a = (aa.get("aa_status") or {}).get("status") if isinstance(aa.get("aa_status"), Mapping) else None
        aa_b = (ab.get("aa_status") or {}).get("status") if isinstance(ab.get("aa_status"), Mapping) else None
        if is_void:
            kpi_safety_val = "VOID"
            reasons = report.get("void_reasons") or ["Safety breach"]
            kpi_safety_sub = str(reasons[0])
            kpi_safety_note = f"Swap A={swa or 0:.0f} B={swb or 0:.0f} kB"
        else:
            kpi_safety_val = str(report.get("verdict") or "SAFE")
            kpi_safety_sub = f"Swap: {int(round(swa or 0))}/{int(round(swb or 0))} kB"
            if aa_a or aa_b:
                kpi_safety_note = f"A/A: {aa_a or 'n/a'} / {aa_b or 'n/a'}"

        pct_ceiling = _to_float(ceil_m.get("val_b") if ceil_m.get("val_b") is not None else ceil_m.get("val_a"))
        ps = report.get("primary_stats") or {}
        pt = ps.get("paired_student_t")
        hl = ps.get("hodges_lehmann")
        if is_void:
            insight = "VOID: " + "; ".join(str(r) for r in (report.get("void_reasons") or ["safety breach"]))
        elif pt:
            insight = (
                f"Paired t: {pt['mean_delta_pct']:+.2f}% "
                f"95%CI [{pt['ci95_low_pct']:+.2f}%, {pt['ci95_high_pct']:+.2f}%] "
                f"(p={pt['p_value']:.4f})"
            )
        elif hl and hl.get("shift_pct") is not None:
            insight = (
                f"Hodges-Lehmann: {hl['shift_pct']:+.2f}% "
                f"(MW p={hl['mann_whitney_p_value']:.4f})"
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
        engine = str((st1.get("selected_knobs") or {}).get("engine") or "llamacpp")

        executed = str(st2.get("status") or "").upper() == "EXECUTED"
        is_void = bool(st2.get("void") or str(st2.get("verdict") or "").upper() == "VOID")
        prov_badge = "VOID" if is_void else ("MEAS/B" if executed else "PRIOR")

        on_vals = [float(x) for x in (st2.get("on_values") or []) if _to_float(x) is not None]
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

        pv = _to_float(st2.get("peak_vram_mib")) if executed else _to_float(pareto0.get("vram_mib"))
        pg = _to_float(st2.get("peak_gtt_mib"))
        if pv is not None:
            kpi_vram_val = f"{pv:.0f} MiB"
            kpi_vram_sub = f"Cap {mem0.get('usable_gpu_mib', '?')} MiB"
            if pg is not None:
                kpi_vram_note = f"Peak GTT: {pg:.0f} MiB"

        sw_kb = int(st2.get("max_swap_delta_kb") or 0)
        par_s = str(st2.get("parity_status") or "NOT_RUN")
        if is_void:
            kpi_safety_val = "VOID"
            reasons = st2.get("failure_reasons") or ["Safety breach"]
            kpi_safety_sub = str(reasons[0])
            kpi_safety_note = f"Swap: {sw_kb} kB"
        else:
            kpi_safety_val = str(st2.get("verdict") or "PLAN_ONLY")
            kpi_safety_sub = f"Swap: {sw_kb} kB"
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
        best = max(runnable, key=lambda m: float(m.get("pred_tg_tps") or 0.0)) if runnable else (models[0] if models else {})
        if not title:
            title = f"Fit: {best.get('model_name') or hw.get('name', 'Catalog')}"
        hw_name = str(hw.get("name") or "unknown")
        topology = str(hw.get("topology") or "unknown")
        engine = str(report.get("engine") or "llamacpp")
        hw_prov = str(hw.get("provenance") or "PRIOR").upper()
        prov_badge = "MEAS/B" if hw_prov.startswith("MEAS") else "PRIOR"

        pred_tg = _to_float(best.get("pred_tg_tps"))
        pred_pp = _to_float(best.get("pred_pp_tps"))
        if pred_tg is not None:
            kpi_decode_val = f"{pred_tg:.1f} t/s"
            kpi_decode_sub = str(best.get("model_name") or "Best runnable")
            kpi_decode_note = f"Mode: {best.get('placement_mode', '?')}"
        if pred_pp is not None:
            kpi_prefill_val = f"{pred_pp:.0f} t/s"
            kpi_prefill_sub = f"Prefill ({report.get('kv_dtype', 'q8_0')} KV)"
            kpi_prefill_note = f"Runnable: {len(runnable)}/{len(models)}"
        v_used = _to_float(best.get("vram_used_mib"))
        v_cap = _to_float(hw.get("vram_usable_mib"))
        if v_used is not None:
            kpi_vram_val = f"{v_used:.0f} MiB"
            kpi_vram_sub = f"Usable cap {v_cap:.0f} MiB" if v_cap is not None else "Est. VRAM"
            if best.get("max_safe_ctx"):
                kpi_vram_note = f"Safe ctx: {best['max_safe_ctx']}"
        kpi_safety_val = f"{len(runnable)}/{len(models)} FIT"
        kpi_safety_sub = "Swap: 0 kB (planned)"
        kpi_safety_note = f"Fastest: {(report.get('recommendations') or {}).get('fastest_runnable') or 'none'}"
        pct_ceiling = _to_float(best.get("pct_silicon_ceiling"))
        bottleneck_raw = "PCIe/UMA" if best.get("placement_mode") == "HYBRID_MOE_CACHE" else "MEMORY_BW"
        insight = f"Largest runnable: {(report.get('recommendations') or {}).get('largest_runnable') or 'none'}"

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
        engine = f"llamacpp ({devs[0]})" if devs else "llamacpp"

        has_b = str(tb.get("status") or "").upper() == "MEASURED"
        has_a = str((facts.get("cpu_ram_total_mib") or {}).get("prov") or "").upper() == "MEAS"
        is_void = bool(report.get("void"))
        prov_badge = "VOID" if is_void else ("MEAS/B" if has_b else ("MEAS/A" if has_a else "PRIOR"))

        gpu_bw = _to_float((facts.get("gpu_mem_bw_gbps") or {}).get("value"))
        cpu_bw = _to_float((facts.get("cpu_mem_bw_gbps") or {}).get("value"))
        if tg_rows:
            tg = statistics.median(float(r["avg_ts"]) for r in tg_rows)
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
            pp = statistics.median(float(r["avg_ts"]) for r in pp_rows)
            kpi_prefill_val = f"{pp:.0f} t/s"
            kpi_prefill_sub = "llama-bench pp"
            if fa_us is not None:
                kpi_prefill_note = f"FA floor: {fa_us:.0f} us"
        elif fa_us is not None:
            kpi_prefill_val = f"{fa_us:.0f} us"
            kpi_prefill_sub = "FLASH_ATTN floor"

        v_tot = _to_float(gdev.get("total_vram_mib"))
        g_tot = _to_float(gdev.get("gtt_total_mib"))
        if v_tot is not None:
            kpi_vram_val = f"{v_tot:.0f} MiB"
            kpi_vram_sub = f"Free: {gdev.get('free_vram_mib') or '?'} MiB"
            if g_tot is not None:
                kpi_vram_note = f"GTT: {g_tot:.0f} MiB"

        aa = tb.get("aa_determinism") or {}
        sw_mib = int(hmeta.get("swap_used_mib") or 0)
        kpi_safety_val = "PASS" if (aa.get("self_consistent") is True and sw_mib == 0) else ("WARN" if sw_mib > 0 else "SAFE")
        kpi_safety_sub = f"Host swap: {sw_mib} MiB"
        if aa:
            kpi_safety_note = f"A/A CV={aa.get('aa_cv_pct', '?')}%"

        pct_ceiling = _to_float(report.get("pct_silicon_ceiling"))
        mmap_cmp = tb.get("mmap_comparison") or {}
        if mmap_cmp:
            insight = (
                f"load_mode={mmap_cmp.get('recommended_load_mode', '?')} "
                f"(none vs mmap: {mmap_cmp.get('tg_delta_pct', 0):+.2f}%)"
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
        engine = str(report.get("engine") or "auto")
        vm_sw = _to_float(report.get("vm_swap_kb") if report.get("vm_swap_kb") is not None else report.get("max_swap_delta_kb"))
        is_void = bool(
            report.get("void")
            or str(report.get("verdict") or "").upper() == "VOID"
            or (vm_sw is not None and vm_sw > 0.0)
        )
        prov_raw = str(report.get("provenance") or "MEAS").upper()
        prov_badge = "VOID" if is_void else ("PRIOR" if prov_raw == "PRIOR" else "MEAS/B")

        tg = _to_float(report.get("tg_tps") or (report.get("stats") or {}).get("mean_on"))
        pp = _to_float(report.get("pp_tps"))
        ttft = _to_float(report.get("ttft_ms"))
        pv = _to_float(report.get("peak_vram_mib"))
        if is_void:
            kpi_decode_val = "VOID"
            kpi_decode_sub = "Safety breach"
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
            kpi_vram_sub = "Peak VRAM"
        kpi_safety_val = "VOID" if is_void else str(report.get("verdict") or "SAFE")
        kpi_safety_sub = f"Swap: {int(round(vm_sw or 0))} kB"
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
    elif prov == "MEAS/A":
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
    """Render an SVG scorecard and write it to `out_path`, returning the resolved Path."""
    svg = render_svg_card(report, title=title, theme=theme)
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(svg, encoding="utf-8")
    return dst
