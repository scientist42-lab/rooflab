"""Schema-aware run comparator for rooflab (`rooflab compare`).

Pure Python >= 3.10 standard library (zero numpy).
Auto-detects `bench-api`, `tier_b_probe`, `autopilot`, and paired `ab_gate` JSONs,
compares core decode/prefill/latency/memory/roofline KPIs, propagates hard `VOID`
on any safety breach (refusing to declare a winner or ranking deltas when VOID),
tracks provenance (`MEAS` / `PRIOR` / `UNKNOWN`) and A/A self-determinism, and
computes paired Student-t and Hodges-Lehmann / Mann-Whitney U statistics when
sample arrays are present (reusing pure-stdlib functions from `stats_gate.py`).
"""

from __future__ import annotations

import json
import math
import re
import statistics
import time
from typing import Any, Mapping, Sequence

from .stats_gate import (
    _mw_exact_counts,
    _mw_exact_tied_p,
    _norm_ppf,
    student_t_sf_two_sided,
    t_critical_95,
)

__all__ = [
    "COMPARE_METRIC_SPECS",
    "COMPARE_SCHEMA_VERSION",
    "compare_runs",
    "compare_to_json",
    "detect_run_schema",
    "render_compare_ascii",
    "render_compare_markdown",
]

COMPARE_SCHEMA_VERSION = "1.0.0"

COMPARE_METRIC_SPECS: tuple[dict[str, Any], ...] = (
    {"key": "tg_tps", "label": "Decode (t/s)", "unit": "t/s", "higher_is_better": True},
    {"key": "pp_tps", "label": "Prefill (t/s)", "unit": "t/s", "higher_is_better": True},
    {"key": "ttft_ms", "label": "TTFT (ms)", "unit": "ms", "higher_is_better": False},
    {"key": "tpot_ms", "label": "TPOT (ms/tok)", "unit": "ms", "higher_is_better": False},
    {"key": "itl_p95_ms", "label": "ITL p95 (ms)", "unit": "ms", "higher_is_better": False},
    {"key": "peak_vram_mib", "label": "Peak VRAM (MiB)", "unit": "MiB", "higher_is_better": False},
    {"key": "vm_swap_kb", "label": "VmSwap (kB)", "unit": "kB", "higher_is_better": False},
    {"key": "pct_silicon_ceiling", "label": "Silicon Ceiling (%)", "unit": "%", "higher_is_better": True},
)

_SAFETY_BREACH_TOKENS = (
    "VOID",
    "VMSWAP",
    "SWAP_DELTA_NONZERO",
    "VRAM_CAP_EXCEEDED",
    "GTT_CAP_EXCEEDED",
    "INVALID_VRAM",
    "INVALID_GTT",
    "INVALID_VMSWAP",
)


_CTRL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")


def _ascii_clean(text: Any) -> str:
    s = str(text or "").replace("\u2014", "-").replace("\u2013", "-").replace("\t", " ")
    s = _CTRL_CHARS_RE.sub(" ", s)
    return s.encode("ascii", errors="replace").decode("ascii")


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _to_float_list(seq: Any) -> list[float]:
    if not isinstance(seq, (list, tuple)):
        return []
    out: list[float] = []
    for item in seq:
        f = _to_float(item)
        if f is not None:
            out.append(f)
    return out


def _norm_prov(raw: Any) -> str:
    s = str(raw or "").strip().upper()
    if s in ("MEAS", "MEASURED", "MEAS/B", "MEAS/A"):
        return "MEAS"
    if s in ("PRIOR", "ANALYTICAL", "ESTIMATE", "PLAN_ONLY"):
        return "PRIOR"
    if s:
        return s
    return "UNKNOWN"


def _median(vals: Sequence[float]) -> float:
    return float(statistics.median(vals))


def _mean(vals: Sequence[float]) -> float:
    return float(sum(vals)) / float(len(vals))


def detect_run_schema(run: Mapping[str, Any]) -> str:
    """Auto-detect the schema family of a rooflab JSON report."""
    if "stage0_hardware" in run and "stage1_plan" in run:
        return "autopilot"
    if run.get("source") == "rooflab_tier_b_probe" or ("facts" in run and "tier_b" in run):
        return "tier_b_probe"
    if isinstance(run.get("levels"), list) and (
        "roofline_verdict" in run or "url" in run or "memory" in run
    ):
        return "bench-api"
    if ("off_values" in run and "on_values" in run) or (
        isinstance(run.get("stats"), Mapping) and "mean_on" in run["stats"]
    ) or ("pairs_executed" in run):
        return "ab_gate"
    if "models" in run and "counts" in run and "hardware" in run:
        return "fit"
    return "generic"


def _check_arm_safety(
    *,
    explicit_void: bool,
    verdict_str: str,
    vm_swap_kb: float | None,
    peak_vram_mib: float | None,
    vram_cap_mib: float | None,
    peak_gtt_mib: float | None,
    gtt_cap_mib: float | None,
    failure_reasons: Sequence[str],
    allow_swap: bool = False,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if explicit_void or verdict_str.strip().upper() == "VOID":
        reasons.append("EXPLICIT_VOID")
    if not allow_swap and vm_swap_kb is not None and vm_swap_kb > 0.0:
        reasons.append(f"VMSWAP_NONZERO: {int(round(vm_swap_kb))} kB > 0 kB")
    if (
        peak_vram_mib is not None
        and vram_cap_mib is not None
        and vram_cap_mib > 0.0
        and peak_vram_mib > vram_cap_mib
    ):
        reasons.append(f"VRAM_CAP_EXCEEDED: {peak_vram_mib:.1f} MiB > {vram_cap_mib:.1f} MiB")
    if (
        peak_gtt_mib is not None
        and gtt_cap_mib is not None
        and gtt_cap_mib > 0.0
        and peak_gtt_mib > gtt_cap_mib
    ):
        reasons.append(f"GTT_CAP_EXCEEDED: {peak_gtt_mib:.1f} MiB > {gtt_cap_mib:.1f} MiB")
    for fr in failure_reasons:
        fr_up = str(fr).upper()
        if any(tok in fr_up for tok in _SAFETY_BREACH_TOKENS):
            if str(fr) not in reasons:
                reasons.append(str(fr))
    if explicit_void and len(reasons) > 1:
        reasons = [r for r in reasons if r != "EXPLICIT_VOID"]
    return bool(reasons), reasons


def _extract_aa_info(obj: Mapping[str, Any]) -> dict[str, Any] | None:
    if not isinstance(obj, Mapping):
        return None
    if "aa_determinism" in obj and isinstance(obj["aa_determinism"], Mapping):
        aa = obj["aa_determinism"]
        sc = aa.get("self_consistent")
        return {
            "status": "PASS" if sc is True else ("WARN" if sc is False else "UNKNOWN"),
            "aa_delta_pct": _to_float(aa.get("aa_delta_pct")),
            "aa_cv_pct": _to_float(aa.get("aa_cv_pct")),
            "repeats": aa.get("repeats"),
        }
    if "aa_status" in obj and obj["aa_status"] is not None:
        return {"status": str(obj["aa_status"]), "aa_delta_pct": None, "aa_cv_pct": None, "repeats": None}
    if "parity_status" in obj and obj["parity_status"] is not None:
        ps = str(obj["parity_status"])
        if ps.upper() != "NOT_RUN":
            return {"status": ps, "aa_delta_pct": None, "aa_cv_pct": None, "repeats": None}
    return None


def _extract_arm(
    run: Mapping[str, Any],
    override_label: str | None,
    fallback_label: str,
    *,
    allow_swap: bool = False,
) -> dict[str, Any]:
    schema = detect_run_schema(run)
    metrics: dict[str, float | None] = {m["key"]: None for m in COMPARE_METRIC_SPECS}
    samples: dict[str, list[float]] = {}
    provenance = "UNKNOWN"
    aa_info: dict[str, Any] | None = None
    ea_top = run.get("engine_adapter")
    engine = str(
        (ea_top.get("engine") if isinstance(ea_top, Mapping) else None)
        or run.get("engine")
        or run.get("engine_preference")
        or ""
    )
    model_name = str(run.get("model") or "")
    hardware_name = str(run.get("hardware") or "")
    verdict_raw = str(run.get("verdict") or "")
    explicit_void = bool(run.get("void", False) or run.get("safety_void") is True)
    failure_reasons: list[str] = [str(r) for r in (run.get("failure_reasons") or [])]

    def _read_safety_num(raw_val: Any, tag: str) -> float | None:
        if raw_val is None:
            return None
        if isinstance(raw_val, bool):
            failure_reasons.append(f"INVALID_{tag}_NONNUMERIC")
            return None
        try:
            f = float(raw_val)
        except (TypeError, ValueError):
            failure_reasons.append(f"INVALID_{tag}_NONNUMERIC")
            return None
        if not math.isfinite(f):
            failure_reasons.append(f"INVALID_{tag}_NONFINITE")
            return None
        if f < 0.0:
            failure_reasons.append(f"INVALID_{tag}_NEGATIVE: {f}")
            return None
        return f

    vram_cap = _to_float(run.get("vram_cap_mib"))
    gtt_cap = _to_float(run.get("gtt_cap_mib"))
    peak_gtt: float | None = _read_safety_num(run.get("peak_gtt_mib"), "GTT")

    if schema == "bench-api":
        levels = [lv for lv in (run.get("levels") or []) if isinstance(lv, Mapping)]
        levels_sorted = sorted(levels, key=lambda lv: _to_float(lv.get("concurrency")) or 1.0)
        lv0 = levels_sorted[0] if levels_sorted else {}
        mem = run.get("memory") or {}
        rv = run.get("roofline_verdict") or {}

        metrics["tg_tps"] = _to_float(lv0.get("per_stream_decode_tps"))
        if metrics["tg_tps"] is None:
            metrics["tg_tps"] = _to_float(lv0.get("aggregate_tps"))
        metrics["pp_tps"] = _to_float(run.get("pp_tps") or lv0.get("pp_tps"))
        metrics["ttft_ms"] = _to_float(lv0.get("ttft_p50_ms"))
        itl50 = _to_float(lv0.get("itl_p50_ms"))
        if itl50 is not None and itl50 > 0.0:
            metrics["tpot_ms"] = itl50
        elif metrics["tg_tps"] is not None and metrics["tg_tps"] > 0.0:
            metrics["tpot_ms"] = round(1000.0 / float(metrics["tg_tps"]), 4)
        metrics["itl_p95_ms"] = _to_float(lv0.get("itl_p95_ms"))
        metrics["peak_vram_mib"] = _read_safety_num(mem.get("peak_vram_mib"), "VRAM")
        if peak_gtt is None and "peak_gtt_mib" in mem:
            peak_gtt = _read_safety_num(mem.get("peak_gtt_mib"), "GTT")
        if metrics["peak_vram_mib"] is None and peak_gtt is not None:
            metrics["peak_vram_mib"] = peak_gtt
        if vram_cap is None:
            vram_cap = _to_float(mem.get("vram_cap_mib"))
        if gtt_cap is None:
            gtt_cap = _to_float(mem.get("gtt_cap_mib"))

        if "vm_swap_kb" in run:
            raw_sw = run.get("vm_swap_kb")
        elif "max_swap_delta_kb" in run:
            raw_sw = run.get("max_swap_delta_kb")
        else:
            raw_sw = mem.get("vm_swap_kb")
        metrics["vm_swap_kb"] = _read_safety_num(raw_sw, "VMSWAP")
        if mem.get("swap_breach") or mem.get("vram_breach") or mem.get("gtt_breach"):
            explicit_void = True
        metrics["pct_silicon_ceiling"] = _to_float(
            run.get("pct_silicon_ceiling") or run.get("pct_of_silicon_ceiling") or rv.get("pct_silicon_ceiling")
        )

        # Optional per-request sample arrays if supplied
        for skey in ("tg_tps", "ttft_ms", "tpot_ms", "itl_p95_ms"):
            cand = _to_float_list(
                lv0.get(f"{skey}_samples") or run.get(f"{skey}_samples")
            )
            if len(cand) >= 2:
                samples[skey] = cand

        provenance = _norm_prov(run.get("provenance") or "MEAS")
        aa_info = _extract_aa_info(run)
        if not engine:
            url_s = str(run.get("url") or "")
            if ":8000" in url_s or "vllm" in url_s.lower():
                engine = "vllm"
            elif ":30000" in url_s or "sglang" in url_s.lower():
                engine = "sglang"
            elif ":11434" in url_s or "ollama" in url_s.lower():
                engine = "ollama"
            else:
                engine = "openai-http"
        if not hardware_name:
            hardware_name = str(mem.get("poller_source") or "api-server")
        rv_verdict = str(rv.get("verdict") or "")
        if rv_verdict.upper() == "VOID":
            explicit_void = True
        if levels_sorted and all(int(lv.get("requests_ok") or 0) == 0 and int(lv.get("requests_total") or 0) > 0 for lv in levels_sorted):
            failure_reasons.append("VOID: ZERO_SUCCESSFUL_API_REQUESTS")
            explicit_void = True

    elif schema == "tier_b_probe":
        tb = run.get("tier_b") or {}
        facts = run.get("facts") or {}
        gdev = run.get("gpu_device") or {}
        hmeta = run.get("host_meta") or {}
        lb_rows = [r for r in (tb.get("llama_bench_runs") or []) if isinstance(r, Mapping)]

        tg_rows = [r for r in lb_rows if r.get("phase") == "tg" and (_to_float(r.get("avg_ts")) or 0.0) > 0.0]
        pp_rows = [r for r in lb_rows if r.get("phase") == "pp" and (_to_float(r.get("avg_ts")) or 0.0) > 0.0]

        mmap_cmp = tb.get("mmap_comparison") or {}
        pref_lm = str(mmap_cmp.get("recommended_load_mode") or "").lower()
        if pref_lm in ("none", "mmap"):
            pref_tg = [r for r in tg_rows if str(r.get("load_mode") or "").lower() == pref_lm]
            pref_pp = [r for r in pp_rows if str(r.get("load_mode") or "").lower() == pref_lm]
            if pref_tg:
                tg_rows = pref_tg
            if pref_pp:
                pp_rows = pref_pp

        if tg_rows:
            tg_vals = [v for v in (_to_float(r.get("avg_ts")) for r in tg_rows) if v is not None]
            if tg_vals:
                metrics["tg_tps"] = round(_median(tg_vals), 4)
            tg_samp: list[float] = []
            for r in tg_rows:
                tg_samp.extend(_to_float_list(r.get("samples_ts")))
            if len(tg_samp) >= 2:
                samples["tg_tps"] = tg_samp
        if pp_rows:
            pp_vals = [v for v in (_to_float(r.get("avg_ts")) for r in pp_rows) if v is not None]
            if pp_vals:
                metrics["pp_tps"] = round(_median(pp_vals), 4)
            pp_samp: list[float] = []
            for r in pp_rows:
                pp_samp.extend(_to_float_list(r.get("samples_ts")))
            if len(pp_samp) >= 2:
                samples["pp_tps"] = pp_samp

        if metrics["tg_tps"] is None:
            metrics["tg_tps"] = _to_float(run.get("tg_tps"))
        if metrics["pp_tps"] is None:
            metrics["pp_tps"] = _to_float(run.get("pp_tps"))
        if metrics["tg_tps"] is not None and metrics["tg_tps"] > 0.0:
            metrics["tpot_ms"] = round(1000.0 / float(metrics["tg_tps"]), 4)
        metrics["ttft_ms"] = _to_float(run.get("ttft_ms"))
        metrics["itl_p95_ms"] = _to_float(run.get("itl_p95_ms"))

        pv = _read_safety_num(run.get("peak_vram_mib"), "VRAM")
        if run.get("peak_vram_mib") is None and pv is None:
            v_tot = _to_float(gdev.get("total_vram_mib"))
            v_free = _to_float(gdev.get("free_vram_mib"))
            if v_tot is not None and v_free is not None and v_tot >= v_free:
                pv = round(v_tot - v_free, 1)
        metrics["peak_vram_mib"] = pv

        raw_sw = run.get("vm_swap_kb") if "vm_swap_kb" in run else run.get("max_swap_delta_kb")
        vm_sw = _read_safety_num(raw_sw, "VMSWAP")
        host_sw_mib = _read_safety_num(hmeta.get("swap_used_mib"), "VMSWAP")
        if host_sw_mib is not None and host_sw_mib > 0.0 and not allow_swap:
            failure_reasons.append(f"VMSWAP_HOST_ACTIVE: {host_sw_mib:.1f} MiB > 0 MiB")
        if vm_sw is None and host_sw_mib is not None and host_sw_mib > 0.0:
            vm_sw = round(host_sw_mib * 1024.0, 1)
        metrics["vm_swap_kb"] = vm_sw
        metrics["pct_silicon_ceiling"] = _to_float(run.get("pct_silicon_ceiling") or run.get("pct_of_silicon_ceiling"))

        is_meas = (
            _norm_prov(run.get("provenance")) == "MEAS"
            or str(tb.get("status") or "").upper() == "MEASURED"
            or bool(tg_rows or pp_rows)
        )
        provenance = "MEAS" if is_meas else _norm_prov(run.get("provenance"))
        aa_raw = tb.get("aa_determinism") or (facts.get("aa_self_determinism") or {}).get("value")
        if isinstance(aa_raw, Mapping):
            aa_info = _extract_aa_info({"aa_determinism": aa_raw})
        else:
            aa_info = _extract_aa_info(run)
        if not engine:
            bk_name = ""
            if lb_rows:
                bk_name = str(lb_rows[0].get("backends") or "")
            elif tb.get("target_devices"):
                bk_name = str(tb["target_devices"][0])
            engine = f"llamacpp ({bk_name})" if bk_name else "llamacpp"
        if not model_name and lb_rows:
            model_name = str(lb_rows[0].get("model_filename") or lb_rows[0].get("model_type") or "")
        if not hardware_name:
            hardware_name = str(gdev.get("name") or run.get("profile_id") or hmeta.get("cpu_model") or "")

    elif schema == "autopilot":
        st0 = run.get("stage0_hardware") or {}
        st1 = run.get("stage1_plan") or {}
        st2 = run.get("stage2_ab_gate") or {}
        bn = st1.get("bottleneck_breakdown") or {}
        ms = st1.get("model_summary") or {}
        mem0 = st0.get("memory_summary") or {}
        pareto0 = (st1.get("pareto_candidates") or [{}])[0]

        executed = str(st2.get("status") or "").upper() == "EXECUTED"
        on_vals = _to_float_list(st2.get("on_values"))
        st2_stats = st2.get("stats") or {}
        if executed and on_vals:
            metrics["tg_tps"] = round(_mean(on_vals), 4)
            if len(on_vals) >= 2:
                samples["tg_tps"] = on_vals
        elif executed and _to_float(st2_stats.get("mean_on")) is not None:
            metrics["tg_tps"] = _to_float(st2_stats.get("mean_on"))
        else:
            metrics["tg_tps"] = _to_float(bn.get("predicted_tok_s"))

        if metrics["tg_tps"] is not None and metrics["tg_tps"] > 0.0:
            metrics["tpot_ms"] = round(1000.0 / float(metrics["tg_tps"]), 4)
        metrics["pp_tps"] = _to_float(run.get("pp_tps") or st2.get("pp_tps"))
        metrics["ttft_ms"] = _to_float(run.get("ttft_ms") or st2.get("ttft_ms"))
        metrics["itl_p95_ms"] = _to_float(run.get("itl_p95_ms") or st2.get("itl_p95_ms"))
        raw_pv = st2.get("peak_vram_mib")
        pv = _read_safety_num(raw_pv, "VRAM")
        if raw_pv is None or (not executed and pv == 0.0):
            pv = _read_safety_num(pareto0.get("vram_mib"), "VRAM")
        metrics["peak_vram_mib"] = pv
        if peak_gtt is None and "peak_gtt_mib" in st2:
            peak_gtt = _read_safety_num(st2.get("peak_gtt_mib"), "GTT")
        if gtt_cap is None:
            gtt_cap = _to_float(mem0.get("gtt_total_mib"))
        if vram_cap is None:
            vram_cap = _to_float(mem0.get("usable_gpu_mib"))
        raw_sw = st2.get("max_swap_delta_kb") if "max_swap_delta_kb" in st2 else run.get("vm_swap_kb")
        metrics["vm_swap_kb"] = _read_safety_num(raw_sw, "VMSWAP")
        metrics["pct_silicon_ceiling"] = _to_float(bn.get("pct_of_silicon_ceiling"))

        provenance = "MEAS" if executed else "PRIOR"
        aa_info = _extract_aa_info(st2) or _extract_aa_info(run)
        ea_st1 = st1.get("engine_adapter")
        engine = str(
            (ea_top.get("engine") if isinstance(ea_top, Mapping) else None)
            or (ea_st1.get("engine") if isinstance(ea_st1, Mapping) else None)
            or (st1.get("selected_knobs") or {}).get("engine")
            or engine
            or st1.get("engine_preference")
            or "llamacpp"
        )
        model_name = str(ms.get("name") or model_name)
        hardware_name = str(st0.get("gpu_name") or st0.get("profile_name") or hardware_name)
        if st2.get("void") is True or str(st2.get("verdict") or "").upper() == "VOID" or st2.get("safety_void") is True:
            explicit_void = True
        if isinstance(st2.get("safety_void"), Mapping) and st2["safety_void"].get("void"):
            explicit_void = True
            failure_reasons.extend(str(r) for r in (st2["safety_void"].get("reasons") or []))
        failure_reasons.extend(str(r) for r in (st2.get("failure_reasons") or []))

    elif schema == "ab_gate":
        arm_sel = str(run.get("compare_arm") or run.get("arm") or "on").strip().lower()
        stats_d = run.get("stats") if isinstance(run.get("stats"), Mapping) else {}
        vals = _to_float_list(run.get("off_values" if arm_sel == "off" else "on_values"))
        if not vals:
            vals = _to_float_list(run.get("on_values") or run.get("off_values"))
        mean_key = "mean_off" if arm_sel == "off" else "mean_on"
        tg_val = _mean(vals) if vals else _to_float(stats_d.get(mean_key) or stats_d.get("mean_on") or stats_d.get("mean_off") or run.get("tg_tps"))
        metrics["tg_tps"] = round(tg_val, 4) if tg_val is not None else None
        if len(vals) >= 2:
            samples["tg_tps"] = vals
        if metrics["tg_tps"] is not None and metrics["tg_tps"] > 0.0:
            metrics["tpot_ms"] = round(1000.0 / float(metrics["tg_tps"]), 4)
        metrics["pp_tps"] = _to_float(run.get("pp_tps"))
        metrics["ttft_ms"] = _to_float(run.get("ttft_ms"))
        metrics["itl_p95_ms"] = _to_float(run.get("itl_p95_ms"))
        metrics["peak_vram_mib"] = _read_safety_num(run.get("peak_vram_mib"), "VRAM")
        raw_sw = run.get("max_swap_delta_kb") if "max_swap_delta_kb" in run else run.get("vm_swap_kb")
        metrics["vm_swap_kb"] = _read_safety_num(raw_sw, "VMSWAP")
        metrics["pct_silicon_ceiling"] = _to_float(run.get("pct_silicon_ceiling") or run.get("pct_of_silicon_ceiling"))
        provenance = _norm_prov(run.get("provenance") or ("MEAS" if (vals or stats_d) else "UNKNOWN"))
        aa_info = _extract_aa_info(run)
        if not model_name:
            model_name = str(run.get("label") or "")

    elif schema == "fit":
        models = [m for m in (run.get("models") or []) if isinstance(m, Mapping)]
        runnable = [m for m in models if m.get("placement_mode") != "OOM"]
        best = max(runnable, key=lambda m: _to_float(m.get("pred_tg_tps")) or 0.0) if runnable else (models[0] if models else {})
        metrics["tg_tps"] = _to_float(best.get("pred_tg_tps"))
        metrics["pp_tps"] = _to_float(best.get("pred_pp_tps"))
        if metrics["tg_tps"] is not None and metrics["tg_tps"] > 0.0:
            metrics["tpot_ms"] = round(1000.0 / float(metrics["tg_tps"]), 4)
        metrics["peak_vram_mib"] = _read_safety_num(best.get("vram_used_mib"), "VRAM")
        metrics["vm_swap_kb"] = _read_safety_num(run.get("vm_swap_kb"), "VMSWAP")
        metrics["pct_silicon_ceiling"] = _to_float(best.get("pct_silicon_ceiling"))
        hw = run.get("hardware") or {}
        provenance = _norm_prov(hw.get("provenance") or "PRIOR")
        hardware_name = str(hw.get("name") or hardware_name)
        model_name = str(best.get("model_name") or model_name)
        recs = run.get("engine_recommendations") or []
        rec0_eng = recs[0].get("engine") if (isinstance(recs, list) and recs and isinstance(recs[0], Mapping)) else None
        if not engine:
            engine = str(best.get("recommended_engine") or rec0_eng or "llamacpp")

    else:
        metrics["tg_tps"] = _to_float(run.get("tg_tps") if run.get("tg_tps") is not None else run.get("tok_s") or run.get("decode_tps"))
        metrics["pp_tps"] = _to_float(run.get("pp_tps") if run.get("pp_tps") is not None else run.get("prefill_tps"))
        metrics["ttft_ms"] = _to_float(run.get("ttft_ms"))
        metrics["tpot_ms"] = _to_float(run.get("tpot_ms"))
        if metrics["tpot_ms"] is None and metrics["tg_tps"] is not None and metrics["tg_tps"] > 0.0:
            metrics["tpot_ms"] = round(1000.0 / float(metrics["tg_tps"]), 4)
        metrics["itl_p95_ms"] = _to_float(run.get("itl_p95_ms"))
        raw_pv = run.get("peak_vram_mib") if "peak_vram_mib" in run else run.get("vram_mib")
        metrics["peak_vram_mib"] = _read_safety_num(raw_pv, "VRAM")
        raw_sw = run.get("vm_swap_kb") if "vm_swap_kb" in run else run.get("max_swap_delta_kb")
        metrics["vm_swap_kb"] = _read_safety_num(raw_sw, "VMSWAP")
        metrics["pct_silicon_ceiling"] = _to_float(run.get("pct_silicon_ceiling") or run.get("pct_of_silicon_ceiling"))
        for skey in ("tg_tps", "pp_tps", "ttft_ms", "tpot_ms", "itl_p95_ms"):
            s_arr = _to_float_list(run.get(f"{skey}_samples"))
            if skey == "tg_tps" and not s_arr:
                s_arr = _to_float_list(run.get("samples_ts") or run.get("tg_samples") or run.get("values"))
            if len(s_arr) >= 2:
                samples[skey] = s_arr
                if metrics[skey] is None:
                    metrics[skey] = round(_mean(s_arr), 4)
        provenance = _norm_prov(run.get("provenance") or ("MEAS" if any(v is not None for v in metrics.values()) else "UNKNOWN"))
        aa_info = _extract_aa_info(run)

    is_void, void_reasons = _check_arm_safety(
        explicit_void=explicit_void,
        verdict_str=verdict_raw,
        vm_swap_kb=metrics["vm_swap_kb"],
        peak_vram_mib=metrics["peak_vram_mib"],
        vram_cap_mib=vram_cap,
        peak_gtt_mib=peak_gtt,
        gtt_cap_mib=gtt_cap,
        failure_reasons=failure_reasons,
        allow_swap=bool(allow_swap),
    )

    label = override_label or str(run.get("label") or engine or model_name or fallback_label)
    return {
        "label": _ascii_clean(label),
        "schema": schema,
        "provenance": provenance,
        "engine": _ascii_clean(engine or "unknown"),
        "model": _ascii_clean(model_name or "unknown"),
        "hardware": _ascii_clean(hardware_name or "unknown"),
        "void": is_void,
        "void_reasons": [_ascii_clean(r) for r in void_reasons],
        "aa_status": aa_info,
        "metrics": metrics,
        "samples": samples,
    }


def _compute_paired_student_t(
    samples_a: Sequence[float],
    samples_b: Sequence[float],
    *,
    higher_is_better: bool,
) -> dict[str, Any] | None:
    if len(samples_a) != len(samples_b) or len(samples_a) < 2:
        return None
    if any(a <= 0.0 or not math.isfinite(a) for a in samples_a) or any(
        b <= 0.0 or not math.isfinite(b) for b in samples_b
    ):
        return None
    n = len(samples_a)
    if higher_is_better:
        deltas = [((b - a) / a) * 100.0 for a, b in zip(samples_a, samples_b)]
    else:
        deltas = [((a - b) / a) * 100.0 for a, b in zip(samples_a, samples_b)]

    mean_d = _mean(deltas)
    var_d = sum((d - mean_d) ** 2 for d in deltas) / float(n - 1)
    std_d = math.sqrt(max(0.0, var_d))
    sem_d = std_d / math.sqrt(float(n))
    t_crit = t_critical_95(n - 1)
    half_w = t_crit * sem_d
    ci_lo = mean_d - half_w
    ci_hi = mean_d + half_w

    if sem_d > 1e-12:
        t_stat: float | None = mean_d / sem_d
        p_val = student_t_sf_two_sided(abs(t_stat), n - 1)
    else:
        t_stat = 0.0 if abs(mean_d) <= 1e-12 else None
        p_val = 1.0 if abs(mean_d) <= 1e-12 else 0.0

    significant = bool(p_val < 0.05 and (ci_lo > 0.0 or ci_hi < 0.0))
    return {
        "n_pairs": n,
        "mean_delta_pct": round(mean_d, 4),
        "std_delta_pct": round(std_d, 4),
        "sem_delta_pct": round(sem_d, 4),
        "t_crit_95": round(t_crit, 4),
        "t_stat": round(t_stat, 4) if t_stat is not None else None,
        "ci95_low_pct": round(ci_lo, 4),
        "ci95_high_pct": round(ci_hi, 4),
        "p_value": round(p_val, 6),
        "significant": significant,
    }


def _median_sorted(sorted_vals: Sequence[float]) -> float:
    m = len(sorted_vals)
    mid = m // 2
    if m % 2 == 1:
        return float(sorted_vals[mid])
    return 0.5 * (float(sorted_vals[mid - 1]) + float(sorted_vals[mid]))


def _compute_hodges_lehmann_mw(
    samples_a: Sequence[float],
    samples_b: Sequence[float],
    *,
    higher_is_better: bool,
    alpha: float = 0.05,
    exact_max_n: int = 20,
) -> dict[str, Any] | None:
    if not samples_a or not samples_b:
        return None
    n1 = len(samples_a)
    n2 = len(samples_b)
    n_tot = n1 + n2
    m = n1 * n2

    # Pairwise shifts in improvement direction (positive => B improved over A)
    if higher_is_better:
        diffs = sorted(float(b) - float(a) for a in samples_a for b in samples_b)
    else:
        diffs = sorted(float(a) - float(b) for a in samples_a for b in samples_b)
    shift = _median_sorted(diffs)

    all_pos = all(a > 0.0 for a in samples_a) and all(b > 0.0 for b in samples_b)
    if all_pos:
        if higher_is_better:
            rel_pct = sorted(((float(b) - float(a)) / float(a)) * 100.0 for a in samples_a for b in samples_b)
        else:
            rel_pct = sorted(((float(a) - float(b)) / float(a)) * 100.0 for a in samples_a for b in samples_b)
        shift_pct: float | None = _median_sorted(rel_pct)
    else:
        rel_pct = []
        shift_pct = None

    use_exact_hl = (n1 <= exact_max_n) and (n2 <= exact_max_n) and (m <= 400)
    if use_exact_hl:
        counts = _mw_exact_counts(n1, n2)
        total_ways = float(sum(counts))
        half_alpha = 0.5 * float(alpha)
        cum = 0
        c_alpha = 1
        achieved_tail = counts[0] / total_ways
        for u in range(0, m // 2):
            cum += counts[u]
            tail_p = float(cum) / total_ways
            if tail_p <= half_alpha + 1e-12:
                c_alpha = u + 1
                achieved_tail = tail_p
            else:
                break
        lo_idx = max(0, min(m - 1, c_alpha - 1))
        hi_idx = max(lo_idx, min(m - 1, m - c_alpha))
        achieved_conf = max(0.0, min(1.0, 1.0 - 2.0 * achieved_tail))
        ci_method = "exact"
    else:
        z_crit = _norm_ppf(1.0 - 0.5 * float(alpha))
        sd_u = math.sqrt(float(n1 * n2 * (n1 + n2 + 1)) / 12.0)
        c_alpha = int(round(0.5 * float(m) - z_crit * sd_u))
        c_alpha = max(1, min(max(1, m // 2), c_alpha))
        lo_idx = c_alpha - 1
        hi_idx = m - c_alpha
        achieved_conf = 1.0 - float(alpha)
        ci_method = "asymptotic"

    # Mann-Whitney U two-sided p-value (pure stdlib)
    pooled = [(float(v), 0) for v in samples_a] + [(float(v), 1) for v in samples_b]
    pooled.sort(key=lambda item: item[0])
    r1 = 0.0
    r2 = 0.0
    doubled_ranks: list[int] = []
    r1_doubled_obs = 0
    tie_sum = 0.0
    has_ties = False
    i = 0
    while i < n_tot:
        j = i + 1
        while j < n_tot and pooled[j][0] == pooled[i][0]:
            j += 1
        t_k = j - i
        if t_k > 1:
            has_ties = True
            tie_sum += float(t_k * t_k * t_k - t_k)
        doubled_mid = i + 1 + j
        mid = 0.5 * float(doubled_mid)
        for k in range(i, j):
            doubled_ranks.append(doubled_mid)
            if pooled[k][1] == 0:
                r1 += mid
                r1_doubled_obs += doubled_mid
            else:
                r2 += mid
        i = j

    u_a = r1 - 0.5 * float(n1 * (n1 + 1))
    u_b = r2 - 0.5 * float(n2 * (n2 + 1))
    u_stat = min(u_a, u_b)
    prod = float(m)
    mu_u = 0.5 * prod
    denom_tie = float(n_tot * (n_tot - 1)) if n_tot > 1 else 1.0
    var_u = (prod / 12.0) * (float(n_tot + 1) - (tie_sum / denom_tie))
    if var_u <= 1e-12:
        p_asym = 1.0
    else:
        z_abs = max(0.0, abs(u_b - mu_u) - 0.5) / math.sqrt(var_u)
        p_asym = float(math.erfc(z_abs / math.sqrt(2.0)))

    if (not has_ties) and use_exact_hl:
        counts_mw = _mw_exact_counts(n1, n2)
        p_mw = min(1.0, 2.0 * (float(sum(counts_mw[: int(round(u_stat)) + 1])) / float(sum(counts_mw))))
        mw_method = "exact"
    elif has_ties and (n1 <= exact_max_n) and (n2 <= exact_max_n) and (math.comb(n_tot, n1) <= 20000):
        p_mw = _mw_exact_tied_p(doubled_ranks, n1, r1_doubled_obs)
        mw_method = "exact_tied"
    else:
        p_mw = p_asym
        mw_method = "asymptotic"

    return {
        "n_a": n1,
        "n_b": n2,
        "shift": round(shift, 6),
        "ci_low": round(diffs[lo_idx], 6),
        "ci_high": round(diffs[hi_idx], 6),
        "shift_pct": round(shift_pct, 4) if shift_pct is not None else None,
        "ci_low_pct": round(rel_pct[lo_idx], 4) if all_pos else None,
        "ci_high_pct": round(rel_pct[hi_idx], 4) if all_pos else None,
        "achieved_confidence": round(achieved_conf, 6),
        "ci_method": ci_method,
        "mann_whitney_p_value": round(p_mw, 6),
        "mann_whitney_method": mw_method,
        "significant": bool(p_mw < alpha),
    }


def _first_diff_char(text_a: str, text_b: str) -> int | None:
    if text_a == text_b:
        return None
    lim = min(len(text_a), len(text_b))
    for i in range(lim):
        if text_a[i] != text_b[i]:
            return i
    return lim


def _compare_api_outputs(
    run_a: Mapping[str, Any],
    run_b: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Compare per-request prompt and output SHA-256 digests between two bench-api runs."""
    recs_a = run_a.get("output_records")
    recs_b = run_b.get("output_records")
    if not (isinstance(recs_a, list) and isinstance(recs_b, list) and recs_a and recs_b):
        return None

    map_a: dict[str, Mapping[str, Any]] = {}
    for rec in recs_a:
        if isinstance(rec, Mapping) and rec.get("key"):
            map_a[str(rec["key"])] = rec
    map_b: dict[str, Mapping[str, Any]] = {}
    for rec in recs_b:
        if isinstance(rec, Mapping) and rec.get("key"):
            map_b[str(rec["key"])] = rec

    common_keys = sorted(
        set(map_a.keys()) & set(map_b.keys()),
        key=lambda k: (
            int(map_a[k].get("concurrency") or 0),
            int(map_a[k].get("pass_idx") or 0),
            int(map_a[k].get("request_idx") or 0),
            k,
        ),
    )
    if not common_keys:
        return None

    compared = 0
    prompts_identical = 0
    exact_matches = 0
    by_conc: dict[str, dict[str, Any]] = {}
    mismatches: list[dict[str, Any]] = []

    for key in common_keys:
        ra = map_a[key]
        rb = map_b[key]
        if not (ra.get("ok") and rb.get("ok")):
            continue
        compared += 1
        conc_k = str(int(ra.get("concurrency") or 1))
        bucket = by_conc.setdefault(
            conc_k,
            {"matched": 0, "prompts_identical": 0, "total": 0, "exact_match_pct": 0.0},
        )
        bucket["total"] += 1

        p_a = str(ra.get("prompt_sha256") or "")
        p_b = str(rb.get("prompt_sha256") or "")
        o_a = str(ra.get("output_sha256") or "")
        o_b = str(rb.get("output_sha256") or "")
        same_prompt = bool(p_a and p_b and p_a == p_b)
        if same_prompt:
            prompts_identical += 1
            bucket["prompts_identical"] += 1

        same_out = bool(same_prompt and o_a and o_b and o_a == o_b)
        if same_out:
            exact_matches += 1
            bucket["matched"] += 1
        elif len(mismatches) < 10:
            mm: dict[str, Any] = {
                "key": key,
                "concurrency": int(ra.get("concurrency") or 1),
                "request_idx": int(ra.get("request_idx") or 0),
                "prompt_matched": same_prompt,
                "output_sha256_a": o_a[:16],
                "output_sha256_b": o_b[:16],
            }
            if isinstance(ra.get("output_text"), str) and isinstance(rb.get("output_text"), str):
                ta = str(ra["output_text"])
                tb = str(rb["output_text"])
                fdiff = _first_diff_char(ta, tb)
                mm["first_diff_char"] = fdiff
                if fdiff is not None:
                    lo = max(0, fdiff - 12)
                    mm["snippet_a"] = _ascii_clean(ta[lo : fdiff + 24])
                    mm["snippet_b"] = _ascii_clean(tb[lo : fdiff + 24])
            mismatches.append(mm)

    if compared == 0:
        return None

    for bucket in by_conc.values():
        tot = int(bucket["total"])
        bucket["exact_match_pct"] = round(100.0 * float(bucket["matched"]) / float(tot), 2) if tot > 0 else 0.0

    prompt_mismatch_count = compared - prompts_identical
    exact_match_pct = round(100.0 * float(exact_matches) / float(compared), 2)
    if prompt_mismatch_count > 0:
        status = "PROMPT_MISMATCH"
        advisory = (
            "Prompts differed across arms (e.g. random --cache-mode cold salts); "
            "use --cold-salt <id> or --cache-mode cold-frozen for valid parity."
        )
    elif exact_matches == compared:
        status = "EXACT_MATCH"
        advisory = ""
    else:
        status = "DIVERGED"
        advisory = ""

    return {
        "status": status,
        "compared_requests": compared,
        "prompts_identical": prompts_identical,
        "prompt_mismatch_count": prompt_mismatch_count,
        "exact_matches": exact_matches,
        "exact_match_pct": exact_match_pct,
        "by_concurrency": by_conc,
        "mismatches": mismatches,
        "advisory": advisory,
    }


def compare_runs(
    run_a: Mapping[str, Any],
    run_b: Mapping[str, Any],
    *,
    label_a: str | None = None,
    label_b: str | None = None,
    allow_swap: bool = False,
) -> dict[str, Any]:
    """Compare two benchmark / probe / autopilot / AB-gate reports with VOID safety propagation."""
    arm_a = _extract_arm(run_a, label_a, "Arm A", allow_swap=allow_swap)
    arm_b = _extract_arm(run_b, label_b, "Arm B", allow_swap=allow_swap)

    void_reasons: list[str] = []
    for r in arm_a["void_reasons"]:
        void_reasons.append(f"[{arm_a['label']}] {r}")
    for r in arm_b["void_reasons"]:
        void_reasons.append(f"[{arm_b['label']}] {r}")
    is_void = bool(arm_a["void"] or arm_b["void"])

    metrics_cmp: list[dict[str, Any]] = []
    stats_by_metric: dict[str, dict[str, Any]] = {}

    for spec in COMPARE_METRIC_SPECS:
        k = spec["key"]
        hib = bool(spec["higher_is_better"])
        va = arm_a["metrics"].get(k)
        vb = arm_b["metrics"].get(k)

        delta_abs: float | None = None
        delta_pct: float | None = None
        improvement_pct: float | None = None
        better_arm: str | None = None

        if not is_void and va is not None and vb is not None:
            delta_abs = round(float(vb) - float(va), 4)
            if abs(float(va)) > 1e-12:
                raw_pct = ((float(vb) - float(va)) / float(va)) * 100.0
                imp_pct = raw_pct if hib else -raw_pct
                delta_pct = round(raw_pct, 3)
                improvement_pct = round(imp_pct, 3)
                if abs(imp_pct) < 0.05:
                    better_arm = "TIE"
                elif imp_pct > 0.0:
                    better_arm = "B"
                else:
                    better_arm = "A"
            elif abs(float(vb) - float(va)) > 1e-12:
                better_arm = ("B" if vb > va else "A") if hib else ("B" if vb < va else "A")
            else:
                better_arm = "TIE"

        sa = arm_a["samples"].get(k) or []
        sb = arm_b["samples"].get(k) or []
        metric_stats: dict[str, Any] | None = None
        if not is_void and len(sa) >= 2 and len(sb) >= 2:
            pt = _compute_paired_student_t(sa, sb, higher_is_better=hib)
            hl = _compute_hodges_lehmann_mw(sa, sb, higher_is_better=hib)
            metric_stats = {
                "paired_student_t": pt,
                "hodges_lehmann": hl,
            }
            stats_by_metric[k] = metric_stats

        metrics_cmp.append(
            {
                "key": k,
                "label": spec["label"],
                "unit": spec["unit"],
                "higher_is_better": hib,
                "val_a": round(float(va), 4) if va is not None else None,
                "val_b": round(float(vb), 4) if vb is not None else None,
                "delta_abs": delta_abs,
                "delta_pct": delta_pct,
                "improvement_pct": improvement_pct,
                "better_arm": better_arm,
                "suppressed_due_to_void": is_void,
            }
        )

    # Select primary decision metric & verdict
    primary_order = ("tg_tps", "pp_tps", "ttft_ms", "tpot_ms", "pct_silicon_ceiling")
    cmp_map = {m["key"]: m for m in metrics_cmp}
    primary_key: str | None = None
    for pk in primary_order:
        row = cmp_map.get(pk)
        if row and row["val_a"] is not None and row["val_b"] is not None:
            primary_key = pk
            break

    primary_stats = stats_by_metric.get(primary_key) if primary_key else None
    winner: str | None = None
    winner_label = "VOID" if is_void else "NO_COMPARABLE_METRICS"
    verdict = "VOID" if is_void else "INCONCLUSIVE"

    if not is_void and primary_key is not None:
        prow = cmp_map[primary_key]
        imp = prow.get("improvement_pct")
        if primary_stats:
            pt = primary_stats.get("paired_student_t")
            hl = primary_stats.get("hodges_lehmann")
            if pt and pt.get("significant"):
                winner = "B" if float(pt["mean_delta_pct"]) > 0.0 else "A"
                verdict = "B_WINS" if winner == "B" else "A_WINS"
            elif hl and hl.get("significant") and hl.get("shift") is not None:
                winner = "B" if float(hl["shift"]) > 0.0 else "A"
                verdict = "B_WINS" if winner == "B" else "A_WINS"
            else:
                winner = "TIE"
                verdict = "TIE_OR_UNDERPOWERED"
        elif imp is not None:
            if abs(float(imp)) < 1.0:
                winner = "TIE"
                verdict = "TIE"
            elif float(imp) > 0.0:
                winner = "B"
                verdict = "B_WINS"
            else:
                winner = "A"
                verdict = "A_WINS"
        if winner == "A":
            winner_label = arm_a["label"]
        elif winner == "B":
            winner_label = arm_b["label"]
        elif winner == "TIE":
            winner_label = "TIE"

    output_parity = (
        _compare_api_outputs(run_a, run_b)
        if arm_a["schema"] == "bench-api" and arm_b["schema"] == "bench-api"
        else None
    )

    return {
        "schema_version": COMPARE_SCHEMA_VERSION,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "void": is_void,
        "verdict": verdict,
        "winner": winner,
        "winner_label": winner_label,
        "void_reasons": void_reasons,
        "primary_metric": primary_key,
        "arms": {
            "a": {k: v for k, v in arm_a.items() if k != "samples"},
            "b": {k: v for k, v in arm_b.items() if k != "samples"},
        },
        "metrics": metrics_cmp,
        "stats": stats_by_metric,
        "primary_stats": primary_stats,
        "output_parity": output_parity,
    }


def _fmt_val(val: float | None, unit: str) -> str:
    if val is None:
        return "n/a"
    if unit == "kB":
        return f"{int(round(val))}"
    if abs(val) >= 100.0:
        return f"{val:.1f}"
    return f"{val:.2f}"


def render_compare_ascii(report: Mapping[str, Any], *, max_width: int = 78) -> str:
    """Render a crisp pure-ASCII Glass-Box comparison table (<= 78 cols, zero em/en-dashes)."""
    w = max(68, min(78, int(max_width)))
    inner = w - 4
    bar = "+" + "-" * (w - 2) + "+"

    def _row(text: str) -> str:
        c = _ascii_clean(text)
        if len(c) > inner:
            c = c[: inner - 3] + "..."
        return f"| {c:<{inner}} |"

    arms = report.get("arms") or {}
    aa = arms.get("a") or {}
    ab = arms.get("b") or {}
    is_void = bool(report.get("void"))

    def _aa_tag(arm: Mapping[str, Any]) -> str:
        st = arm.get("aa_status")
        if not isinstance(st, Mapping):
            return "n/a"
        cv = st.get("aa_cv_pct")
        return f"{st.get('status')} (CV={cv}%)" if cv is not None else str(st.get("status"))

    lines: list[str] = [
        bar,
        _row(f"ROOFLAB COMPARE | {aa.get('label', 'Arm A')} vs {ab.get('label', 'Arm B')}"),
        _row(
            f"Arm A: {aa.get('schema', '?')} [{aa.get('provenance', 'UNKNOWN')}] | "
            f"Engine: {aa.get('engine', '?')} | A/A: {_aa_tag(aa)}"
        ),
        _row(
            f"Arm B: {ab.get('schema', '?')} [{ab.get('provenance', 'UNKNOWN')}] | "
            f"Engine: {ab.get('engine', '?')} | A/A: {_aa_tag(ab)}"
        ),
        bar,
    ]

    if is_void:
        lines.append(_row("VERDICT: VOID (SAFETY GATE BREACHED - NO WINNER DECLARED)"))
        lines.append(_row("Deltas : suppressed (0 rankings/speedups allowed from a VOID trial)"))
        for reason in report.get("void_reasons") or []:
            lines.append(_row(f"  [VOID] {reason}"))
    else:
        lines.append(
            _row(
                f"VERDICT: {report.get('verdict', 'INCONCLUSIVE')} | "
                f"Winner: {report.get('winner_label', 'n/a')} "
                f"(primary: {report.get('primary_metric') or 'n/a'})"
            )
        )

    lines.append(bar)
    lines.append(_row(f"{'Metric':<20} {'Arm A':>11} {'Arm B':>11} {'Delta':>11} {'Better':>8}"))
    lines.append(bar)

    for m in report.get("metrics") or []:
        va, vb = m.get("val_a"), m.get("val_b")
        if va is None and vb is None:
            continue
        unit = str(m.get("unit") or "")
        sa = _fmt_val(va, unit)
        sb = _fmt_val(vb, unit)
        if is_void:
            sd = "VOID"
            sb_arm = "VOID"
        elif m.get("delta_pct") is not None:
            sd = f"{float(m['delta_pct']):+.2f}%"
            sb_arm = str(m.get("better_arm") or "-")
        else:
            sd = "-"
            sb_arm = str(m.get("better_arm") or "-")
        lines.append(_row(f"{str(m.get('label', m['key'])):<20} {sa:>11} {sb:>11} {sd:>11} {sb_arm:>8}"))

    if not is_void and report.get("primary_stats"):
        ps = report["primary_stats"]
        lines.append(bar)
        pt = ps.get("paired_student_t")
        hl = ps.get("hodges_lehmann")
        if pt:
            lines.append(
                _row(
                    f"Student-t ({report.get('primary_metric')}): {pt['mean_delta_pct']:+.2f}% "
                    f"95%CI [{pt['ci95_low_pct']:+.2f}%, {pt['ci95_high_pct']:+.2f}%] "
                    f"p={pt['p_value']:.4f}"
                )
            )
        if hl:
            if hl.get("shift_pct") is not None:
                lines.append(
                    _row(
                        f"Hodges-Lehmann: {hl['shift_pct']:+.2f}% "
                        f"CI [{hl['ci_low_pct']:+.2f}%, {hl['ci_high_pct']:+.2f}%] "
                        f"MW p={hl['mann_whitney_p_value']:.4f}"
                    )
                )
            else:
                lines.append(
                    _row(
                        f"Hodges-Lehmann shift={hl['shift']:+.4f} "
                        f"MW p={hl['mann_whitney_p_value']:.4f}"
                    )
                )

    op = report.get("output_parity")
    if isinstance(op, Mapping):
        lines.append(bar)
        lines.append(
            _row(
                f"Output Parity [{op.get('status', '?')}]: "
                f"{op.get('exact_matches', 0)}/{op.get('compared_requests', 0)} "
                f"({float(op.get('exact_match_pct') or 0.0):.1f}%) | "
                f"Prompts: {op.get('prompts_identical', 0)}/{op.get('compared_requests', 0)}"
            )
        )
        if op.get("advisory"):
            lines.append(_row(f"Note: {op['advisory']}"))

    lines.append(bar)
    return "\n".join(lines) + "\n"


def render_compare_markdown(report: Mapping[str, Any]) -> str:
    """Render a clean GitHub-flavored Markdown comparison report (zero em/en-dashes)."""
    arms = report.get("arms") or {}
    aa = arms.get("a") or {}
    ab = arms.get("b") or {}
    is_void = bool(report.get("void"))

    lines: list[str] = [
        f"## rooflab Compare: `{aa.get('label', 'Arm A')}` vs `{ab.get('label', 'Arm B')}`",
        "",
        f"- **Arm A:** `{aa.get('label', 'Arm A')}` | schema=`{aa.get('schema', '?')}` | prov=`{aa.get('provenance', 'UNKNOWN')}` | engine=`{aa.get('engine', '?')}`",
        f"- **Arm B:** `{ab.get('label', 'Arm B')}` | schema=`{ab.get('schema', '?')}` | prov=`{ab.get('provenance', 'UNKNOWN')}` | engine=`{ab.get('engine', '?')}`",
    ]
    if aa.get("aa_status") or ab.get("aa_status"):
        lines.append(
            f"- **A/A Self-Determinism:** Arm A=`{(aa.get('aa_status') or {}).get('status', 'n/a')}` | "
            f"Arm B=`{(ab.get('aa_status') or {}).get('status', 'n/a')}`"
        )

    if is_void:
        lines.extend(
            [
                "",
                "> [!CAUTION]",
                "> **VOID:** A hard safety gate was breached. Winner declaration and relative deltas are suppressed.",
                "",
            ]
        )
        for reason in report.get("void_reasons") or []:
            lines.append(f"- **VOID Reason:** `{_ascii_clean(reason)}`")
    else:
        lines.append(
            f"- **Verdict:** `{report.get('verdict', 'INCONCLUSIVE')}` | "
            f"**Winner:** `{report.get('winner_label', 'n/a')}` (primary: `{report.get('primary_metric') or 'n/a'}`)"
        )

    lines.extend(
        [
            "",
            "| Metric | Arm A | Arm B | Delta (B vs A) | Better |",
            "| :--- | ---: | ---: | ---: | :---: |",
        ]
    )
    for m in report.get("metrics") or []:
        va, vb = m.get("val_a"), m.get("val_b")
        if va is None and vb is None:
            continue
        unit = str(m.get("unit") or "")
        sa = _fmt_val(va, unit)
        sb = _fmt_val(vb, unit)
        if is_void:
            sd = "`VOID`"
            sb_arm = "`VOID`"
        else:
            sd = f"`{float(m['delta_pct']):+.2f}%`" if m.get("delta_pct") is not None else "-"
            sb_arm = f"`{m.get('better_arm') or '-'}`"
        lines.append(f"| {_ascii_clean(m.get('label', m['key']))} | `{sa}` | `{sb}` | {sd} | {sb_arm} |")

    if not is_void and report.get("primary_stats"):
        ps = report["primary_stats"]
        lines.extend(["", f"### Statistical Confidence (`{report.get('primary_metric')}`)", ""])
        pt = ps.get("paired_student_t")
        hl = ps.get("hodges_lehmann")
        if pt:
            lines.append(
                f"- **Paired Student-t (N={pt['n_pairs']}):** `{pt['mean_delta_pct']:+.2f}%` "
                f"(95% CI `[{pt['ci95_low_pct']:+.2f}%, {pt['ci95_high_pct']:+.2f}%]`, "
                f"`p={pt['p_value']:.4f}`, `significant={pt['significant']}`)"
            )
        if hl:
            if hl.get("shift_pct") is not None:
                lines.append(
                    f"- **Hodges-Lehmann / Mann-Whitney U (N={hl['n_a']} vs {hl['n_b']}):** "
                    f"`{hl['shift_pct']:+.2f}%` (`{hl['achieved_confidence']*100:.1f}%` CI "
                    f"`[{hl['ci_low_pct']:+.2f}%, {hl['ci_high_pct']:+.2f}%]`, "
                    f"`MW p={hl['mann_whitney_p_value']:.4f}` [{hl['mann_whitney_method']}])"
                )
            else:
                lines.append(
                    f"- **Hodges-Lehmann / Mann-Whitney U:** shift=`{hl['shift']:+.4f}` "
                    f"(`MW p={hl['mann_whitney_p_value']:.4f}` [{hl['mann_whitney_method']}])"
                )

    op = report.get("output_parity")
    if isinstance(op, Mapping):
        lines.extend(
            [
                "",
                "### Output Agreement (Cross-Lane Parity)",
                "",
                f"- **Status:** `{op.get('status', '?')}` | "
                f"**Exact Match:** `{op.get('exact_matches', 0)}/{op.get('compared_requests', 0)}` "
                f"(`{float(op.get('exact_match_pct') or 0.0):.2f}%`) | "
                f"**Prompts Identical:** `{op.get('prompts_identical', 0)}/{op.get('compared_requests', 0)}`",
            ]
        )
        if op.get("advisory"):
            lines.append(f"- **Advisory:** {_ascii_clean(op['advisory'])}")
        by_c = op.get("by_concurrency")
        if isinstance(by_c, Mapping) and by_c:
            parts = [
                f"`C={ck}`: `{cv['matched']}/{cv['total']}` ({float(cv['exact_match_pct']):.1f}%)"
                for ck, cv in by_c.items()
            ]
            lines.append(f"- **By Concurrency:** {', '.join(parts)}")

    return "\n".join(lines) + "\n"


def _assert_finite(obj: Any) -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float in compare output: {obj}")
    elif isinstance(obj, Mapping):
        for v in obj.values():
            _assert_finite(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _assert_finite(v)


def compare_to_json(report: Mapping[str, Any]) -> str:
    """Serialize compare report to strict finite JSON (`allow_nan=False`)."""
    _assert_finite(report)
    return json.dumps(report, indent=2, allow_nan=False) + "\n"
