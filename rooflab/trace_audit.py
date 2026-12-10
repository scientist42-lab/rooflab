"""Dark-Microsecond Conservation Analyzer for profiler JSONL traces.

Pure Python >= 3.10 standard library (zero external dependencies, zero numpy,
cross-OS safe, zero em/en-dashes).

Ingests per-op async GPU/CPU profiler JSONL traces and computes:
  1. Conservation-law 5-bar time/bandwidth budget per steady-state token:
     T_wall_us = T_weights_roof + T_kv_state_roof + T_kernel_bw_gap
                 + T_launch_tax + T_host_sync + residual_us
     with an explicit warning flag whenever |residual_us| / T_wall_us >= 1.0%.
  2. Time-resolved Bandwidth-Valley Duty Cycle anchored to T_wall_us:
     % time < 75% STREAM, % time < 10% STREAM (dead ops + launch + host),
     and recoverable us/tok at target utilization (default 92% STREAM).
  3. Ranked dark-microsecond op categories, architectural subsystem rollup,
     and adjacent 2-op / 3-op kernel fusion sequence opportunities.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from .bubble_trace import (
    TraceEvent,
    _merge_intervals,
    effective_sparse_op_bytes,
    parse_trace_records,
)
from .sensor_forensics import (
    _box_lines,
    _clean_ascii,
    _finite_float,
    _percentile,
    _sanitize_finite,
)

TRACE_AUDIT_SCHEMA_VERSION = "rooflab_trace_audit_v1"
DEFAULT_STREAM_GBPS = 820.0
DEFAULT_TARGET_UTIL = 0.92
DEFAULT_RESIDUAL_WARN_PCT = 1.0
DEFAULT_LAUNCH_GAP_CAP_US = 500.0

_KV_STATE_OP_TOKENS: tuple[str, ...] = (
    "FLASH_ATTN",
    "GATED_DELTA_NET",
    "SSM_CONV",
    "SSM_SCAN",
    "LIGHTNING_INDEXER",
    "SET_ROWS",
    "RWKV",
    "WKV",
)

_KV_STATE_NAME_TOKENS: tuple[str, ...] = (
    "cache_k",
    "cache_v",
    "cache_s",
    "cache_r",
    "cache_idx_k",
    "cache_ple_r",
    "kv_cache",
    "ssm_state",
    "delta_net",
    "indexer",
)


def _assert_finite(obj: Any) -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float in trace_audit output: {obj}")
    elif isinstance(obj, dict):
        for v in obj.values():
            _assert_finite(v)
    elif isinstance(obj, list):
        for v in obj:
            _assert_finite(v)


def _classify_op_role(ev: TraceEvent) -> str:
    """Classify a GPU op into 'weights', 'kv_state', or 'glue_dark'."""
    ot = ev.op_type.upper()
    nm = ev.op_name.lower()
    if "MUL_MAT" in ot:
        return "weights"
    if any(tok in ot for tok in _KV_STATE_OP_TOKENS):
        return "kv_state"
    if any(tok in nm for tok in _KV_STATE_NAME_TOKENS):
        return "kv_state"
    return "glue_dark"


def _classify_subsystem(ev: TraceEvent, role: str) -> str:
    """Group ops into high-level architectural subsystems for dark-us rollups."""
    ot = ev.op_type.upper()
    nm = ev.op_name.lower()
    if "HC_" in ot or "_HC_" in ot or "hc_" in nm or "mhc_" in nm:
        return "Hyper-Connection"
    if "MUL_MAT_ID" in ot or "moe" in nm or "shexp" in nm or "_exps" in nm:
        return "MoE Experts/Router"
    if "GATED_DELTA_NET" in ot or "SSM_" in ot or "cache_s_" in nm or "cache_r_" in nm or "beta_alpha" in nm:
        return "GDN/SSM State"
    if (
        "FLASH_ATTN" in ot
        or "INDEXER" in ot
        or "TOP_K" in ot
        or "ROPE" in ot
        or "cache_k_" in nm
        or "cache_v_" in nm
        or "cache_idx_k" in nm
        or "indexer" in nm
    ):
        return "Attn/KV/Indexer"
    if "MUL_MAT" in ot:
        return "Dense/Attn GEMV"
    if any(tok in ot for tok in ("CPY", "CONT", "CONCAT", "FILL", "GET_ROWS", "SET_ROWS", "REPEAT")):
        return "Memory/View/Copy"
    if any(tok in ot for tok in ("RMS_NORM", "NORM", "UNARY", "SCALE", "ADD", "MUL", "CLAMP", "SQRT", "SUM_ROWS", "ARGMAX")):
        return "Elementwise/Norm Glue"
    return "KV/State" if role == "kv_state" else "Other"


def _resolve_stream_gbps(
    stream_gbps: float | None,
    profile: str | None,
    meta_records: Sequence[Mapping[str, Any]],
) -> tuple[float, str]:
    """Resolve STREAM memory bandwidth ceiling (GB/s) and provenance label."""
    if stream_gbps is not None:
        val = _finite_float(stream_gbps, 0.0)
        if val <= 0.0:
            raise ValueError(f"stream_gbps must be > 0, got {stream_gbps!r}")
        return (val, "cli")

    if profile:
        from .model_fit import resolve_fit_hardware

        env = resolve_fit_hardware(profile)
        bw = float(env.silicon.bw_gpu_gbps)
        if bw > 0.0:
            return (bw, f"profile:{profile}")

    for rec in meta_records:
        for key in ("stream_gbps", "vram_stream_gbps", "bw_gpu_gbps"):
            if rec.get(key) is not None:
                val = _finite_float(rec.get(key), 0.0)
                if val > 0.0:
                    return (val, "trace_meta")

    return (DEFAULT_STREAM_GBPS, "default_reference")


def _select_steady_tokens(
    token_ids: Sequence[int],
    raw_spans: Mapping[int, float],
    op_counts: Mapping[int, int],
    *,
    warmup: int | str = "auto",
    token_idx: int | None = None,
) -> tuple[list[int], list[int]]:
    """Partition token indices into (selected_tokens, skipped_warmup_tokens)."""
    ordered = sorted(token_ids)
    if not ordered:
        return ([], [])

    if token_idx is not None:
        tid = int(token_idx)
        if tid not in raw_spans:
            raise ValueError(f"Requested token_idx={tid} not found in trace (available: {ordered})")
        return ([tid], [t for t in ordered if t != tid])

    if isinstance(warmup, int) or (isinstance(warmup, str) and warmup.strip().isdigit()):
        skip_n = max(0, int(warmup))
        if skip_n >= len(ordered):
            return ([ordered[-1]], ordered[:-1])
        return (ordered[skip_n:], ordered[:skip_n])

    # Auto warmup detection: drop leading cold/init tokens whose wall span > 1.25x
    # steady tail median or whose op count differs from steady tail modal op count.
    n = len(ordered)
    if n == 1:
        return (ordered, [])
    if n == 2:
        t0, t1 = ordered[0], ordered[1]
        if raw_spans[t0] > 1.5 * max(1e-6, raw_spans[t1]) or op_counts[t0] != op_counts[t1]:
            return ([t1], [t0])
        return (ordered, [])

    tail = ordered[n // 2 :]
    tail_med_wall = statistics.median(raw_spans[t] for t in tail)
    tail_modal_ops = Counter(op_counts[t] for t in tail).most_common(1)[0][0]

    steady: list[int] = []
    skipped: list[int] = []
    still_leading = True
    for t in ordered:
        is_cold = (
            raw_spans[t] > 1.25 * max(1e-6, tail_med_wall)
            or op_counts[t] != tail_modal_ops
        )
        if still_leading and is_cold:
            skipped.append(t)
        else:
            still_leading = False
            steady.append(t)

    if not steady:
        return ([ordered[-1]], ordered[:-1])
    return (steady, skipped)


def _analyze_single_token(
    tok_id: int,
    events: Sequence[TraceEvent],
    meta_recs: Sequence[Mapping[str, Any]],
    *,
    stream_gbps: float,
    target_util: float,
    residual_warn_pct: float,
    wall_us_override: float | None = None,
    launch_gap_cap_us: float = DEFAULT_LAUNCH_GAP_CAP_US,
) -> dict[str, Any]:
    """Compute exact 5-bar conservation, valley duty cycle, and fusion patterns for one token."""
    all_starts: list[float] = []
    all_ends: list[float] = []
    meta_wall_override: float | None = None

    for ev in events:
        all_starts.append(ev.host_start_us)
        all_ends.append(ev.host_end_us)
        if ev.gpu_start_us is not None and ev.gpu_end_us is not None and ev.gpu_end_us >= ev.gpu_start_us:
            all_starts.append(ev.gpu_start_us)
            all_ends.append(ev.gpu_end_us)

    cpu_intervals: list[tuple[float, float]] = [
        (ev.host_start_us, ev.host_end_us)
        for ev in events
        if ev.backend == "cpu" and ev.host_end_us > ev.host_start_us
    ]

    for rec in meta_recs:
        hs = _finite_float(rec.get("host_start_us"), -1.0)
        he = _finite_float(rec.get("host_end_us"), -1.0)
        if hs >= 0.0 and he >= hs:
            all_starts.append(hs)
            all_ends.append(he)
            if he > hs:
                cpu_intervals.append((hs, he))
        if rec.get("wall_us") is not None:
            mw = _finite_float(rec.get("wall_us"), 0.0)
            if mw > 0.0:
                meta_wall_override = mw

    if not all_starts or not all_ends:
        raise ValueError(f"Token {tok_id} has no valid timestamps")

    step_start_us = min(all_starts)
    step_end_us = max(all_ends)
    trace_span_us = max(0.0, step_end_us - step_start_us)

    if wall_us_override is not None:
        t_wall_us = _finite_float(wall_us_override, 0.0)
    elif meta_wall_override is not None:
        t_wall_us = meta_wall_override
    else:
        t_wall_us = trace_span_us

    if t_wall_us <= 0.0:
        raise ValueError(f"Token {tok_id} wall_us must be > 0, got {t_wall_us}")

    gpu_events = [
        ev
        for ev in events
        if ev.backend in ("gpu", "dma")
        and ev.gpu_start_us is not None
        and ev.gpu_end_us is not None
        and ev.gpu_end_us >= ev.gpu_start_us
    ]
    gpu_events.sort(key=lambda e: (float(e.gpu_start_us or 0.0), float(e.gpu_end_us or 0.0), e.op_idx))

    cpu_merged = _merge_intervals(cpu_intervals)

    def _cpu_overlaps_gap(g_s: float, g_e: float) -> bool:
        for cs, ce in cpu_merged:
            if ce > g_s and cs < g_e:
                return True
        return False

    bw_75 = 0.75 * stream_gbps
    bw_10 = 0.10 * stream_gbps
    bw_target = target_util * stream_gbps

    t_weights_roof = 0.0
    t_kv_state_roof = 0.0
    t_kernel_bw_gap = 0.0
    t_launch_tax = 0.0
    t_host_sync = 0.0
    l2_super_stream_saved_us = 0.0

    dead_ops_us = 0.0
    mid_ops_us = 0.0
    sat_ops_us = 0.0
    recov_kernel_us = 0.0
    total_eff_bytes = 0.0
    weights_eff_bytes = 0.0
    kv_state_eff_bytes = 0.0

    op_cat_stats: dict[str, dict[str, Any]] = {}
    subsys_stats: dict[str, dict[str, Any]] = {}
    seq_stats: dict[tuple[str, int], dict[str, Any]] = {}

    if gpu_events:
        gpu_intervals = [(float(e.gpu_start_us or 0.0), float(e.gpu_end_us or 0.0)) for e in gpu_events]
        gpu_union = _merge_intervals(gpu_intervals)
        gpu_busy_us = sum(e - s for s, e in gpu_union)
        gpu_span_start = gpu_union[0][0]
        gpu_span_end = gpu_union[-1][1]

        lead_host_us = max(0.0, gpu_span_start - step_start_us)
        tail_host_us = max(0.0, step_end_us - gpu_span_end)
        mid_host_gaps_us = 0.0
        for idx in range(1, len(gpu_union)):
            gs_prev_end = gpu_union[idx - 1][1]
            gs_cur_start = gpu_union[idx][0]
            gap = max(0.0, gs_cur_start - gs_prev_end)
            if gap <= 0.0:
                continue
            if gap > launch_gap_cap_us or _cpu_overlaps_gap(gs_prev_end, gs_cur_start):
                mid_host_gaps_us += gap
            else:
                t_launch_tax += gap
        t_host_sync = lead_host_us + tail_host_us + mid_host_gaps_us

        raw_gpu_op_sum = sum(max(0.0, float(e.gpu_end_us or 0.0) - float(e.gpu_start_us or 0.0)) for e in gpu_events)
        ovl_scale = (gpu_busy_us / raw_gpu_op_sum) if (raw_gpu_op_sum > 1e-9 and gpu_busy_us < raw_gpu_op_sum) else 1.0

        # Track per-op preceding launch gap on the unified GPU timeline so category
        # launch gaps sum cleanly to t_launch_tax without double-counting.
        op_metrics: list[dict[str, Any]] = []
        running_end = float(gpu_events[0].gpu_end_us or 0.0)
        for i, ev in enumerate(gpu_events):
            g_s = float(ev.gpu_start_us or 0.0)
            g_e = float(ev.gpu_end_us or 0.0)
            dur = max(0.0, g_e - g_s)
            eff_r, eff_w = effective_sparse_op_bytes(ev)
            eff_b = eff_r + eff_w
            total_eff_bytes += eff_b

            role = _classify_op_role(ev)
            subsys = _classify_subsystem(ev, role)
            raw_roof_us = eff_b / (stream_gbps * 1e3)
            if role == "weights":
                weights_eff_bytes += eff_b
                eff_roof_us = min(dur, raw_roof_us)
                if raw_roof_us > dur:
                    l2_super_stream_saved_us += (raw_roof_us - dur) * ovl_scale
                t_weights_roof += eff_roof_us * ovl_scale
                gap_bw_us = max(0.0, dur - eff_roof_us)
            elif role == "kv_state":
                kv_state_eff_bytes += eff_b
                eff_roof_us = min(dur, raw_roof_us)
                if raw_roof_us > dur:
                    l2_super_stream_saved_us += (raw_roof_us - dur) * ovl_scale
                t_kv_state_roof += eff_roof_us * ovl_scale
                gap_bw_us = max(0.0, dur - eff_roof_us)
            else:
                eff_roof_us = 0.0
                gap_bw_us = dur
            t_kernel_bw_gap += gap_bw_us * ovl_scale

            eff_gbps = (eff_b / (dur * 1e3)) if dur > 0.0 else 0.0
            ideal_tgt_us = eff_b / (bw_target * 1e3)
            recov_i = max(0.0, dur - ideal_tgt_us) * ovl_scale
            recov_kernel_us += recov_i

            if eff_gbps < bw_10:
                dead_ops_us += dur * ovl_scale
                band = "DEAD_LT10"
            elif eff_gbps < bw_75:
                mid_ops_us += dur * ovl_scale
                band = "MID_10_75"
            else:
                sat_ops_us += dur * ovl_scale
                band = "SAT_GE75"

            pre_launch_gap = 0.0
            if i > 0 and g_s > running_end:
                g_gap = g_s - running_end
                if g_gap <= launch_gap_cap_us and not _cpu_overlaps_gap(running_end, g_s):
                    pre_launch_gap = g_gap
            if g_e > running_end:
                running_end = g_e

            cat_key = _clean_ascii(ev.op_type)
            cat = op_cat_stats.get(cat_key)
            if cat is None:
                cat = {
                    "op_type": cat_key,
                    "role": role,
                    "count": 0,
                    "gpu_us": 0.0,
                    "launch_gap_us": 0.0,
                    "recoverable_kernel_us": 0.0,
                    "bytes": 0.0,
                }
                op_cat_stats[cat_key] = cat
            cat["count"] += 1
            cat["gpu_us"] += dur * ovl_scale
            cat["launch_gap_us"] += pre_launch_gap
            cat["recoverable_kernel_us"] += recov_i
            cat["bytes"] += eff_b

            ss = subsys_stats.get(subsys)
            if ss is None:
                ss = {
                    "subsystem": subsys,
                    "count": 0,
                    "gpu_us": 0.0,
                    "launch_gap_us": 0.0,
                    "recoverable_kernel_us": 0.0,
                    "bytes": 0.0,
                }
                subsys_stats[subsys] = ss
            ss["count"] += 1
            ss["gpu_us"] += dur * ovl_scale
            ss["launch_gap_us"] += pre_launch_gap
            ss["recoverable_kernel_us"] += recov_i
            ss["bytes"] += eff_b

            op_metrics.append(
                {
                    "op_type": cat_key,
                    "stream_id": ev.stream_id,
                    "g_s": g_s,
                    "g_e": g_e,
                    "dur": dur * ovl_scale,
                    "bytes": eff_b,
                    "eff_gbps": eff_gbps,
                    "band": band,
                    "recov": recov_i,
                }
            )

        # Mine adjacent 2-op and 3-op same-stream valley fusion sequences
        for n_len in (2, 3):
            for i in range(0, len(op_metrics) - n_len + 1):
                window = op_metrics[i : i + n_len]
                s0 = window[0]["stream_id"]
                if any(w["stream_id"] != s0 for w in window[1:]):
                    continue
                if any(w["band"] == "SAT_GE75" for w in window):
                    continue
                inter_gap = 0.0
                valid_chain = True
                for k in range(1, n_len):
                    gap_k = max(0.0, window[k]["g_s"] - window[k - 1]["g_e"])
                    if gap_k > launch_gap_cap_us:
                        valid_chain = False
                        break
                    inter_gap += gap_k
                if not valid_chain:
                    continue
                seq_label = " -> ".join(w["op_type"] for w in window)
                skey = (seq_label, n_len)
                entry = seq_stats.get(skey)
                if entry is None:
                    entry = {
                        "sequence": seq_label,
                        "length": n_len,
                        "count": 0,
                        "op_us": 0.0,
                        "inter_gap_us": 0.0,
                        "recoverable_us": 0.0,
                        "bytes": 0.0,
                    }
                    seq_stats[skey] = entry
                entry["count"] += 1
                entry["op_us"] += sum(w["dur"] for w in window)
                entry["inter_gap_us"] += inter_gap
                entry["recoverable_us"] += sum(w["recov"] for w in window) + inter_gap
                entry["bytes"] += sum(w["bytes"] for w in window)
    else:
        # CPU-only trace fallback: all trace span is host/CPU execution
        t_host_sync = trace_span_us
        for ev in events:
            eff_r, eff_w = effective_sparse_op_bytes(ev)
            total_eff_bytes += eff_r + eff_w

    t_accounted_us = t_weights_roof + t_kv_state_roof + t_kernel_bw_gap + t_launch_tax + t_host_sync
    residual_us = t_wall_us - t_accounted_us
    residual_pct = (abs(residual_us) / t_wall_us) * 100.0
    residual_warning = round(residual_pct, 4) >= round(residual_warn_pct, 4)

    dead_valley_us = dead_ops_us + t_launch_tax + t_host_sync
    mid_valley_us = mid_ops_us
    saturated_us = sat_ops_us
    below_75_us = dead_valley_us + mid_valley_us
    recoverable_total_us = recov_kernel_us + t_launch_tax + t_host_sync

    return {
        "token_idx": tok_id,
        "op_count": len(events),
        "gpu_op_count": len(gpu_events),
        "step_start_us": step_start_us,
        "step_end_us": step_end_us,
        "trace_span_us": trace_span_us,
        "T_wall_us": t_wall_us,
        "T_weights_roof": t_weights_roof,
        "T_kv_state_roof": t_kv_state_roof,
        "T_kernel_bw_gap": t_kernel_bw_gap,
        "T_launch_tax": t_launch_tax,
        "T_host_sync": t_host_sync,
        "T_accounted_us": t_accounted_us,
        "residual_us": residual_us,
        "residual_pct": residual_pct,
        "residual_warning": residual_warning,
        "l2_super_stream_saved_us": l2_super_stream_saved_us,
        "dead_valley_us": dead_valley_us,
        "mid_valley_us": mid_valley_us,
        "saturated_us": saturated_us,
        "below_75_us": below_75_us,
        "recoverable_kernel_us": recov_kernel_us,
        "recoverable_total_us": recoverable_total_us,
        "total_eff_bytes": total_eff_bytes,
        "weights_eff_bytes": weights_eff_bytes,
        "kv_state_eff_bytes": kv_state_eff_bytes,
        "op_cat_stats": op_cat_stats,
        "subsys_stats": subsys_stats,
        "seq_stats": seq_stats,
    }


def audit_trace_records(
    records: Sequence[Mapping[str, Any]],
    *,
    stream_gbps: float | None = None,
    profile: str | None = None,
    wall_us: float | None = None,
    target_util: float = DEFAULT_TARGET_UTIL,
    residual_warn_pct: float = DEFAULT_RESIDUAL_WARN_PCT,
    warmup: int | str = "auto",
    token_idx: int | None = None,
    top_k: int = 10,
    launch_gap_cap_us: float = DEFAULT_LAUNCH_GAP_CAP_US,
    source_label: str = "records",
) -> dict[str, Any]:
    """Run Dark-Microsecond Conservation Audit on parsed JSONL trace records."""
    if not records:
        raise ValueError("Trace contains no records")

    tgt_u = max(0.05, min(1.0, _finite_float(target_util, DEFAULT_TARGET_UTIL)))
    warn_pct = max(0.0, _finite_float(residual_warn_pct, DEFAULT_RESIDUAL_WARN_PCT))
    gap_cap = max(1.0, _finite_float(launch_gap_cap_us, DEFAULT_LAUNCH_GAP_CAP_US))
    k_top = max(1, int(top_k))

    meta_records: list[Mapping[str, Any]] = [
        r for r in records if isinstance(r, Mapping) and r.get("record_type") == "meta"
    ]
    events = parse_trace_records([dict(r) for r in records if isinstance(r, Mapping)])
    if not events:
        raise ValueError("Trace contains no valid timed op events")

    eff_stream_gbps, stream_source = _resolve_stream_gbps(stream_gbps, profile, meta_records)

    events_by_tok: dict[int, list[TraceEvent]] = defaultdict(list)
    for ev in events:
        events_by_tok[ev.token_idx].append(ev)

    meta_by_tok: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for rec in meta_records:
        tid = int(rec.get("token_idx", 0) or 0)
        meta_by_tok[tid].append(rec)

    raw_spans: dict[int, float] = {}
    op_counts: dict[int, int] = {}
    for tid, evs in events_by_tok.items():
        starts = [e.host_start_us for e in evs] + [e.gpu_start_us for e in evs if e.gpu_start_us is not None]
        ends = [e.host_end_us for e in evs] + [e.gpu_end_us for e in evs if e.gpu_end_us is not None]
        for m in meta_by_tok.get(tid, ()):
            hs = _finite_float(m.get("host_start_us"), -1.0)
            he = _finite_float(m.get("host_end_us"), -1.0)
            if hs >= 0.0 and he >= hs:
                starts.append(hs)
                ends.append(he)
        raw_spans[tid] = max(0.0, max(ends) - min(starts))
        op_counts[tid] = len(evs)

    selected_toks, skipped_toks = _select_steady_tokens(
        list(events_by_tok.keys()),
        raw_spans,
        op_counts,
        warmup=warmup,
        token_idx=token_idx,
    )

    per_tok_results: list[dict[str, Any]] = []
    for tid in selected_toks:
        per_tok_results.append(
            _analyze_single_token(
                tid,
                events_by_tok[tid],
                meta_by_tok.get(tid, ()),
                stream_gbps=eff_stream_gbps,
                target_util=tgt_u,
                residual_warn_pct=warn_pct,
                wall_us_override=wall_us,
                launch_gap_cap_us=gap_cap,
            )
        )

    n_sel = float(len(per_tok_results))
    # Arithmetic mean across steady tokens strictly preserves 5-bar linear conservation.
    t_wall_us = sum(r["T_wall_us"] for r in per_tok_results) / n_sel
    t_weights_roof = sum(r["T_weights_roof"] for r in per_tok_results) / n_sel
    t_kv_state_roof = sum(r["T_kv_state_roof"] for r in per_tok_results) / n_sel
    t_kernel_bw_gap = sum(r["T_kernel_bw_gap"] for r in per_tok_results) / n_sel
    t_launch_tax = sum(r["T_launch_tax"] for r in per_tok_results) / n_sel
    t_host_sync = sum(r["T_host_sync"] for r in per_tok_results) / n_sel
    t_accounted_us = t_weights_roof + t_kv_state_roof + t_kernel_bw_gap + t_launch_tax + t_host_sync
    residual_us = t_wall_us - t_accounted_us
    residual_pct = (abs(residual_us) / max(1e-9, t_wall_us)) * 100.0
    any_tok_violation = any(r["residual_warning"] for r in per_tok_results)
    residual_warning = (round(residual_pct, 4) >= round(warn_pct, 4)) or any_tok_violation

    dead_valley_us = sum(r["dead_valley_us"] for r in per_tok_results) / n_sel
    mid_valley_us = sum(r["mid_valley_us"] for r in per_tok_results) / n_sel
    saturated_us = sum(r["saturated_us"] for r in per_tok_results) / n_sel
    below_75_us = dead_valley_us + mid_valley_us
    dead_incl_resid_us = dead_valley_us + max(0.0, residual_us)

    pct_below_75 = (below_75_us / max(1e-9, t_wall_us)) * 100.0
    pct_below_10 = (dead_valley_us / max(1e-9, t_wall_us)) * 100.0
    pct_below_10_incl_resid = (dead_incl_resid_us / max(1e-9, t_wall_us)) * 100.0
    pct_mid_10_75 = (mid_valley_us / max(1e-9, t_wall_us)) * 100.0
    pct_sat_75 = (saturated_us / max(1e-9, t_wall_us)) * 100.0

    recov_kernel_us = sum(r["recoverable_kernel_us"] for r in per_tok_results) / n_sel
    recov_total_us = recov_kernel_us + t_launch_tax + t_host_sync
    agg_bytes = sum(r["total_eff_bytes"] for r in per_tok_results) / n_sel
    weights_bytes = sum(r["weights_eff_bytes"] for r in per_tok_results) / n_sel
    kv_bytes = sum(r["kv_state_eff_bytes"] for r in per_tok_results) / n_sel
    agg_eff_gbps = agg_bytes / max(1e-9, t_wall_us * 1e3)
    agg_stream_pct = (agg_eff_gbps / eff_stream_gbps) * 100.0
    l2_saved_us = sum(r["l2_super_stream_saved_us"] for r in per_tok_results) / n_sel

    # Inter-token cadence (step-to-step wall time & inter-token host tail)
    itl_ms_samples: list[float] = []
    inter_tok_tails_us: list[float] = []
    if len(per_tok_results) >= 2:
        for i in range(len(per_tok_results) - 1):
            cur_r = per_tok_results[i]
            nxt_r = per_tok_results[i + 1]
            dt_step = nxt_r["step_start_us"] - cur_r["step_start_us"]
            if dt_step > 0.0:
                itl_ms_samples.append(dt_step / 1000.0)
            tail_gap = nxt_r["step_start_us"] - cur_r["step_end_us"]
            if tail_gap >= 0.0:
                inter_tok_tails_us.append(tail_gap)

    itl_summary: dict[str, Any] | None = None
    if itl_ms_samples:
        itl_summary = {
            "n_intervals": len(itl_ms_samples),
            "p50_ms": _percentile(itl_ms_samples, 50.0),
            "p95_ms": _percentile(itl_ms_samples, 95.0),
            "p99_ms": _percentile(itl_ms_samples, 99.0),
            "mean_inter_token_host_tail_us": round(
                statistics.mean(inter_tok_tails_us), 3
            ) if inter_tok_tails_us else 0.0,
        }

    # Aggregate op categories across steady tokens
    cat_agg: dict[str, dict[str, Any]] = {}
    for r in per_tok_results:
        for ck, cv in r["op_cat_stats"].items():
            dst = cat_agg.get(ck)
            if dst is None:
                dst = {
                    "op_type": ck,
                    "role": cv["role"],
                    "count": 0.0,
                    "gpu_us": 0.0,
                    "launch_gap_us": 0.0,
                    "recoverable_kernel_us": 0.0,
                    "bytes": 0.0,
                }
                cat_agg[ck] = dst
            dst["count"] += float(cv["count"])
            dst["gpu_us"] += float(cv["gpu_us"])
            dst["launch_gap_us"] += float(cv["launch_gap_us"])
            dst["recoverable_kernel_us"] += float(cv["recoverable_kernel_us"])
            dst["bytes"] += float(cv["bytes"])

    ranked_categories: list[dict[str, Any]] = []
    for ck, cv in cat_agg.items():
        cnt_t = cv["count"] / n_sel
        gpu_t = cv["gpu_us"] / n_sel
        gap_t = cv["launch_gap_us"] / n_sel
        rec_k = cv["recoverable_kernel_us"] / n_sel
        nb_t = cv["bytes"] / n_sel
        dark_t = rec_k + gap_t
        eff_g = (nb_t / (gpu_t * 1e3)) if gpu_t > 0.0 else 0.0
        ranked_categories.append(
            {
                "op_type": ck,
                "role": cv["role"],
                "count_per_tok": round(cnt_t, 2),
                "gpu_us_per_tok": round(gpu_t, 3),
                "launch_gap_us_per_tok": round(gap_t, 3),
                "total_with_launch_us_per_tok": round(gpu_t + gap_t, 3),
                "recoverable_kernel_us_per_tok": round(rec_k, 3),
                "dark_us_per_tok": round(dark_t, 3),
                "traffic_mb_per_tok": round(nb_t / 1e6, 4),
                "eff_gbps": round(eff_g, 2),
                "stream_util_pct": round((eff_g / eff_stream_gbps) * 100.0, 2),
                "pct_wall": round(((gpu_t + gap_t) / max(1e-9, t_wall_us)) * 100.0, 2),
            }
        )
    ranked_categories.sort(
        key=lambda x: (-x["dark_us_per_tok"], -x["total_with_launch_us_per_tok"], x["op_type"])
    )

    # Aggregate architectural subsystems
    sub_agg: dict[str, dict[str, Any]] = {}
    for r in per_tok_results:
        for sk, sv in r["subsys_stats"].items():
            dst = sub_agg.get(sk)
            if dst is None:
                dst = {
                    "subsystem": sk,
                    "count": 0.0,
                    "gpu_us": 0.0,
                    "launch_gap_us": 0.0,
                    "recoverable_kernel_us": 0.0,
                    "bytes": 0.0,
                }
                sub_agg[sk] = dst
            dst["count"] += float(sv["count"])
            dst["gpu_us"] += float(sv["gpu_us"])
            dst["launch_gap_us"] += float(sv["launch_gap_us"])
            dst["recoverable_kernel_us"] += float(sv["recoverable_kernel_us"])
            dst["bytes"] += float(sv["bytes"])

    subsystem_summary: list[dict[str, Any]] = []
    for sk, sv in sub_agg.items():
        cnt_t = sv["count"] / n_sel
        gpu_t = sv["gpu_us"] / n_sel
        gap_t = sv["launch_gap_us"] / n_sel
        rec_k = sv["recoverable_kernel_us"] / n_sel
        nb_t = sv["bytes"] / n_sel
        eff_g = (nb_t / (gpu_t * 1e3)) if gpu_t > 0.0 else 0.0
        subsystem_summary.append(
            {
                "subsystem": sk,
                "count_per_tok": round(cnt_t, 2),
                "gpu_us_per_tok": round(gpu_t, 3),
                "launch_gap_us_per_tok": round(gap_t, 3),
                "dark_us_per_tok": round(rec_k + gap_t, 3),
                "traffic_mb_per_tok": round(nb_t / 1e6, 4),
                "eff_gbps": round(eff_g, 2),
                "pct_wall": round(((gpu_t + gap_t) / max(1e-9, t_wall_us)) * 100.0, 2),
            }
        )
    subsystem_summary.sort(key=lambda x: (-x["dark_us_per_tok"], -x["gpu_us_per_tok"], x["subsystem"]))

    # Aggregate 2-op and 3-op fusion sequences
    seq_agg: dict[tuple[str, int], dict[str, Any]] = {}
    for r in per_tok_results:
        for skey, sv in r["seq_stats"].items():
            dst = seq_agg.get(skey)
            if dst is None:
                dst = {
                    "sequence": sv["sequence"],
                    "length": sv["length"],
                    "count": 0.0,
                    "op_us": 0.0,
                    "inter_gap_us": 0.0,
                    "recoverable_us": 0.0,
                    "bytes": 0.0,
                }
                seq_agg[skey] = dst
            dst["count"] += float(sv["count"])
            dst["op_us"] += float(sv["op_us"])
            dst["inter_gap_us"] += float(sv["inter_gap_us"])
            dst["recoverable_us"] += float(sv["recoverable_us"])
            dst["bytes"] += float(sv["bytes"])

    min_seq_count = 2.0 if any((v["count"] / n_sel) >= 2.0 for v in seq_agg.values()) else 1.0
    ranked_sequences: list[dict[str, Any]] = []
    for (_, n_len), sv in seq_agg.items():
        cnt_t = sv["count"] / n_sel
        if cnt_t < min_seq_count:
            continue
        op_t = sv["op_us"] / n_sel
        gap_t = sv["inter_gap_us"] / n_sel
        rec_t = sv["recoverable_us"] / n_sel
        nb_t = sv["bytes"] / n_sel
        eff_g = (nb_t / (op_t * 1e3)) if op_t > 0.0 else 0.0
        ranked_sequences.append(
            {
                "sequence": sv["sequence"],
                "length": int(n_len),
                "count_per_tok": round(cnt_t, 2),
                "op_us_per_tok": round(op_t, 3),
                "inter_gap_us_per_tok": round(gap_t, 3),
                "total_us_per_tok": round(op_t + gap_t, 3),
                "recoverable_us_per_tok": round(rec_t, 3),
                "launches_eliminated_per_tok": round(float(n_len - 1) * cnt_t, 2),
                "avg_eff_gbps": round(eff_g, 2),
            }
        )
    ranked_sequences.sort(
        key=lambda x: (-x["recoverable_us_per_tok"], -x["launches_eliminated_per_tok"], x["sequence"])
    )

    if residual_warning:
        verdict = "CONSERVATION_VIOLATION"
        saturation_claim_allowed = False
    elif pct_below_75 > 25.0 or pct_below_10 > 10.0:
        verdict = "VALLEY_DOMINATED"
        saturation_claim_allowed = False
    elif agg_stream_pct >= 85.0 and pct_below_75 <= 25.0:
        verdict = "TIME_RESOLVED_SATURATED"
        saturation_claim_allowed = True
    else:
        verdict = "HEADROOM_AVAILABLE"
        saturation_claim_allowed = False

    per_token_compact = [
        {
            "token_idx": r["token_idx"],
            "op_count": r["op_count"],
            "gpu_op_count": r["gpu_op_count"],
            "T_wall_us": round(r["T_wall_us"], 3),
            "T_weights_roof": round(r["T_weights_roof"], 3),
            "T_kv_state_roof": round(r["T_kv_state_roof"], 3),
            "T_kernel_bw_gap": round(r["T_kernel_bw_gap"], 3),
            "T_launch_tax": round(r["T_launch_tax"], 3),
            "T_host_sync": round(r["T_host_sync"], 3),
            "residual_us": round(r["residual_us"], 3),
            "residual_pct": round(r["residual_pct"], 4),
            "residual_warning": bool(r["residual_warning"]),
        }
        for r in per_tok_results
    ]

    report: dict[str, Any] = {
        "schema_version": TRACE_AUDIT_SCHEMA_VERSION,
        "source": _clean_ascii(source_label),
        "tokens_total": len(events_by_tok),
        "tokens_analyzed": selected_toks,
        "tokens_skipped_warmup": skipped_toks,
        "avg_ops_per_tok": round(sum(r["op_count"] for r in per_tok_results) / n_sel, 1),
        "avg_gpu_ops_per_tok": round(sum(r["gpu_op_count"] for r in per_tok_results) / n_sel, 1),
        "stream_gbps": round(eff_stream_gbps, 2),
        "stream_source": stream_source,
        "target_util": round(tgt_u, 4),
        "target_bw_gbps": round(tgt_u * eff_stream_gbps, 2),
        "conservation": {
            "T_wall_us": round(t_wall_us, 3),
            "T_weights_roof": round(t_weights_roof, 3),
            "T_kv_state_roof": round(t_kv_state_roof, 3),
            "T_kernel_bw_gap": round(t_kernel_bw_gap, 3),
            "T_launch_tax": round(t_launch_tax, 3),
            "T_host_sync": round(t_host_sync, 3),
            "T_accounted_us": round(t_accounted_us, 3),
            "residual_us": round(residual_us, 3),
            "residual_pct": round(residual_pct, 4),
            "residual_warn_pct": round(warn_pct, 4),
            "residual_warning": bool(residual_warning),
            "conservation_violation": bool(residual_warning),
            "status": "VIOLATION" if residual_warning else "PASS",
            "l2_super_stream_saved_us": round(l2_saved_us, 3),
            "shares_pct": {
                "weights_roof": round((t_weights_roof / max(1e-9, t_wall_us)) * 100.0, 2),
                "kv_state_roof": round((t_kv_state_roof / max(1e-9, t_wall_us)) * 100.0, 2),
                "kernel_bw_gap": round((t_kernel_bw_gap / max(1e-9, t_wall_us)) * 100.0, 2),
                "launch_tax": round((t_launch_tax / max(1e-9, t_wall_us)) * 100.0, 2),
                "host_sync": round((t_host_sync / max(1e-9, t_wall_us)) * 100.0, 2),
                "residual": round((residual_us / max(1e-9, t_wall_us)) * 100.0, 4),
            },
        },
        "valleys": {
            "pct_below_75_stream": round(pct_below_75, 2),
            "pct_below_10_stream": round(pct_below_10, 2),
            "pct_below_10_stream_incl_residual": round(pct_below_10_incl_resid, 2),
            "pct_mid_10_to_75_stream": round(pct_mid_10_75, 2),
            "pct_saturated_ge_75_stream": round(pct_sat_75, 2),
            "dead_valley_us": round(dead_valley_us, 3),
            "mid_valley_us": round(mid_valley_us, 3),
            "saturated_us": round(saturated_us, 3),
            "recoverable_us_per_tok_at_target": round(recov_total_us, 3),
            "recoverable_kernel_us_at_target": round(recov_kernel_us, 3),
            "recoverable_launch_us": round(t_launch_tax, 3),
            "recoverable_host_sync_us": round(t_host_sync, 3),
            "aggregate_traffic_mb_per_tok": round(agg_bytes / 1e6, 3),
            "weights_traffic_mb_per_tok": round(weights_bytes / 1e6, 3),
            "kv_state_traffic_mb_per_tok": round(kv_bytes / 1e6, 3),
            "aggregate_eff_gbps": round(agg_eff_gbps, 2),
            "aggregate_stream_util_pct": round(agg_stream_pct, 2),
        },
        "itl_ms": itl_summary,
        "verdict": verdict,
        "saturation_claim_allowed": saturation_claim_allowed,
        "subsystem_summary": subsystem_summary,
        "top_op_categories": ranked_categories[:k_top],
        "top_fusion_sequences": ranked_sequences[:k_top],
        "per_token": per_token_compact,
    }
    clean = _sanitize_finite(report)
    _assert_finite(clean)
    return clean


def audit_trace_file(
    path: str | Path,
    *,
    stream_gbps: float | None = None,
    profile: str | None = None,
    wall_us: float | None = None,
    target_util: float = DEFAULT_TARGET_UTIL,
    residual_warn_pct: float = DEFAULT_RESIDUAL_WARN_PCT,
    warmup: int | str = "auto",
    token_idx: int | None = None,
    top_k: int = 10,
    launch_gap_cap_us: float = DEFAULT_LAUNCH_GAP_CAP_US,
) -> dict[str, Any]:
    """Load a profiler JSONL trace file and run audit_trace_records()."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Trace file does not exist: {p}")

    records: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {p.name}:{line_no}: {exc}") from exc
            if isinstance(obj, dict):
                records.append(obj)

    return audit_trace_records(
        records,
        stream_gbps=stream_gbps,
        profile=profile,
        wall_us=wall_us,
        target_util=target_util,
        residual_warn_pct=residual_warn_pct,
        warmup=warmup,
        token_idx=token_idx,
        top_k=top_k,
        launch_gap_cap_us=launch_gap_cap_us,
        source_label=p.name,
    )


def trace_audit_to_json(report: Mapping[str, Any]) -> str:
    """Serialize trace audit report to strict finite JSON (allow_nan=False)."""
    clean = _sanitize_finite(dict(report))
    _assert_finite(clean)
    return json.dumps(clean, indent=2, ensure_ascii=True, allow_nan=False) + "\n"


def render_trace_audit_ascii(report: Mapping[str, Any], *, max_width: int = 78) -> str:
    """Render a <= 78-col pure-ASCII summary of a Dark-Microsecond Conservation Audit."""
    con = report.get("conservation") or {}
    sh = con.get("shares_pct") or {}
    val = report.get("valleys") or {}
    itl = report.get("itl_ms")
    tgt_pct = int(round(float(report.get("target_util") or 0.92) * 100.0))

    toks_an = report.get("tokens_analyzed") or []
    toks_sk = report.get("tokens_skipped_warmup") or []
    tok_s = f"{len(toks_an)} steady (skipped {len(toks_sk)} warmup)"
    res_flag = "WARN >=1.0%" if con.get("residual_warning") else "PASS <1.0%"

    rows: list[str] = [
        f"Trace     : {report.get('source', '-')} | Tokens: {tok_s}",
        f"Roof/Ver  : STREAM={report.get('stream_gbps')} GB/s ({report.get('stream_source')}) | {report.get('verdict')}",
        f"Traffic   : {float(val.get('aggregate_traffic_mb_per_tok') or 0.0):.1f} MB/tok "
        f"({float(val.get('aggregate_eff_gbps') or 0.0):.1f} GB/s, "
        f"{float(val.get('aggregate_stream_util_pct') or 0.0):.2f}% STREAM)",
        "---",
        "CONSERVATION BUDGET (per steady token, us)",
        f"  T_wall_us       : {float(con.get('T_wall_us') or 0.0):9.1f} us  (100.0%) | GPU ops/tok={float(report.get('avg_gpu_ops_per_tok') or 0.0):.0f}",
        f"  T_weights_roof  : {float(con.get('T_weights_roof') or 0.0):9.1f} us  ({float(sh.get('weights_roof') or 0.0):5.1f}%) [Weight SOL @ STREAM]",
        f"  T_kv_state_roof : {float(con.get('T_kv_state_roof') or 0.0):9.1f} us  ({float(sh.get('kv_state_roof') or 0.0):5.1f}%) [KV + GDN/SSM SOL]",
        f"  T_kernel_bw_gap : {float(con.get('T_kernel_bw_gap') or 0.0):9.1f} us  ({float(sh.get('kernel_bw_gap') or 0.0):5.1f}%) [Kernel BW + dark ops]",
        f"  T_launch_tax    : {float(con.get('T_launch_tax') or 0.0):9.1f} us  ({float(sh.get('launch_tax') or 0.0):5.1f}%) [Inter-kernel GPU gaps]",
        f"  T_host_sync     : {float(con.get('T_host_sync') or 0.0):9.1f} us  ({float(sh.get('host_sync') or 0.0):5.1f}%) [CPU/H2D/D2H host tax]",
        f"  Residual        : {float(con.get('residual_us') or 0.0):+9.2f} us  ({float(con.get('residual_pct') or 0.0):5.2f}%) [{res_flag}]",
        "---",
        f"Valleys   : <75%={float(val.get('pct_below_75_stream') or 0.0):.2f}% | "
        f"<10% dead+lnch+host={float(val.get('pct_below_10_stream') or 0.0):.2f}% | "
        f">=75%={float(val.get('pct_saturated_ge_75_stream') or 0.0):.2f}%",
        f"Recov@{tgt_pct}% : {float(val.get('recoverable_us_per_tok_at_target') or 0.0):.1f} us/tok "
        f"(kern={float(val.get('recoverable_kernel_us_at_target') or 0.0):.1f} "
        f"+ lnch={float(val.get('recoverable_launch_us') or 0.0):.1f} "
        f"+ host={float(val.get('recoverable_host_sync_us') or 0.0):.1f})",
    ]
    if itl:
        rows.append(
            f"ITL (ms)  : p50={float(itl.get('p50_ms') or 0.0):.2f} | "
            f"p95={float(itl.get('p95_ms') or 0.0):.2f} | "
            f"p99={float(itl.get('p99_ms') or 0.0):.2f} | "
            f"inter-tok tail={float(itl.get('mean_inter_token_host_tail_us') or 0.0):.1f} us"
        )

    cats = report.get("top_op_categories") or []
    if cats:
        rows.append("---")
        rows.append(f"{'Top Dark-us Op Category':<32} {'Cnt':>5} {'GPUus':>8} {'Gapus':>7} {'GB/s':>6} {'Darkus':>8}")
        for c in cats[:8]:
            nm = _clean_ascii(c.get("op_type", ""))[:32]
            rows.append(
                f"{nm:<32} {float(c.get('count_per_tok') or 0.0):>5.0f} "
                f"{float(c.get('gpu_us_per_tok') or 0.0):>8.1f} "
                f"{float(c.get('launch_gap_us_per_tok') or 0.0):>7.1f} "
                f"{float(c.get('eff_gbps') or 0.0):>6.1f} "
                f"{float(c.get('dark_us_per_tok') or 0.0):>8.1f}"
            )

    seqs = report.get("top_fusion_sequences") or []
    if seqs:
        rows.append("---")
        rows.append(f"{'Top Fusion Op Sequence':<47} {'Cnt':>4} {'Totus':>7} {'Recov':>7} {'-Lnch':>5}")
        for sq in seqs[:8]:
            nm = _clean_ascii(sq.get("sequence", ""))
            if len(nm) > 47:
                nm = nm[:44] + "..."
            rows.append(
                f"{nm:<47} {float(sq.get('count_per_tok') or 0.0):>4.0f} "
                f"{float(sq.get('total_us_per_tok') or 0.0):>7.1f} "
                f"{float(sq.get('recoverable_us_per_tok') or 0.0):>7.1f} "
                f"{float(sq.get('launches_eliminated_per_tok') or 0.0):>5.0f}"
            )

    return _box_lines("ROOFLAB DARK-MICROSECOND CONSERVATION AUDIT", rows, max_width=max_width)


# ---------------------------------------------------------------------------
# NaN-in-padding CUDA-graph poison verification (Numeric/Memory Conservation)
# ---------------------------------------------------------------------------
#
# A poison run sets the runtime flag <PREFIX>_POISON_NAN_PADDING=1 (any build
# prefix; matched by NAN_POISON_ENV_SUFFIX) so every padded (non-valid) element
# of the CUDA-graph input/scratch buffers is filled with NaN before replay. The
# run emits one JSON report (schema NAN_POISON_SCHEMA_VERSION):
#
#   {"schema_version": "rooflab_nan_padding_poison_v1",
#    "env": {"<PREFIX>_POISON_NAN_PADDING": "1"},
#    "cuda_graph": true,
#    "cases": [{"case_id": "b3_pad8",            # unique non-empty string
#               "poisoned": true,                # false = clean control replay
#               "padding_elems_poisoned": 5120,  # int >= 0 (must be 0 on controls)
#               "valid_elems_checked": 6144,     # int > 0
#               "valid_nan_count": 0,            # int >= 0
#               "valid_inf_count": 0,            # optional int >= 0
#               "nan_check_flagged": false,      # runtime NaN detector verdict
#               "max_abs_diff_vs_clean": 0.0}]}  # optional, valid outputs vs clean replay

NAN_POISON_SCHEMA_VERSION = "rooflab_nan_padding_poison_v1"
NAN_POISON_ENV_SUFFIX = "POISON_NAN_PADDING"
NAN_POISON_PASS_VERDICT = "NAN_PADDING_ISOLATED"

# Most severe first: the first kind present decides the verdict.
_NAN_POISON_VERDICT_ORDER: tuple[str, ...] = (
    "NAN_LEAK",
    "CONTROL_NAN",
    "OUTPUT_DRIFT",
    "MISSED_DETECTION",
    "FALSE_POSITIVE",
    "POISON_NOT_ARMED",
)


def _poison_count(case: Mapping[str, Any], key: str, errors: list[str], label: str, *, required: bool = True) -> int:
    """Read a non-negative integer counter (bools and floats are schema errors)."""
    if key not in case:
        if required:
            errors.append(f"{label}: missing required field '{key}'")
        return 0
    val = case[key]
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        errors.append(f"{label}: field '{key}' must be a non-negative int, got {val!r}")
        return 0
    return int(val)


def _poison_flag(case: Mapping[str, Any], key: str, errors: list[str], label: str) -> bool:
    if key not in case:
        errors.append(f"{label}: missing required field '{key}'")
        return False
    val = case[key]
    if not isinstance(val, bool):
        errors.append(f"{label}: field '{key}' must be a bool, got {val!r}")
        return False
    return val


def verify_nan_padding_poison_report(
    report: Any,
    *,
    max_abs_diff_tol: float = 0.0,
    min_poisoned_cases: int = 1,
    strict: bool = False,
) -> dict[str, Any]:
    """Validate a NaN-in-padding CUDA-graph poison report (schema + isolation verdict).

    PASS (`NAN_PADDING_ISOLATED`) requires a schema-valid report in which poison was
    really armed, no NaN/Inf reached any valid output element, valid outputs match
    the clean replay within `max_abs_diff_tol`, and the runtime NaN detector raised
    zero false positives (and missed nothing). With `strict=True` a failing report
    raises ValueError instead of returning `ok=False`.
    """
    tol = _finite_float(max_abs_diff_tol, 0.0)
    if tol < 0.0:
        raise ValueError(f"max_abs_diff_tol must be >= 0, got {max_abs_diff_tol!r}")
    min_poisoned = max(1, int(min_poisoned_cases))

    errors: list[str] = []
    violations: list[dict[str, Any]] = []
    stats = {
        "cases_total": 0,
        "cases_poisoned": 0,
        "cases_control": 0,
        "padding_elems_poisoned": 0,
        "valid_elems_checked": 0,
        "leaked_nan_elems": 0,
        "leaked_inf_elems": 0,
        "leak_cases": 0,
        "false_positives": 0,
        "missed_detections": 0,
        "parity_cases_checked": 0,
    }
    max_diff = 0.0
    env_var = NAN_POISON_ENV_SUFFIX

    def _violate(case_id: str, kind: str, detail: str) -> None:
        violations.append({"case_id": _clean_ascii(case_id), "kind": kind, "detail": _clean_ascii(detail)})

    cases: list[Any] = []
    if not isinstance(report, Mapping):
        errors.append(f"report must be a JSON object, got {type(report).__name__}")
    else:
        if report.get("schema_version") != NAN_POISON_SCHEMA_VERSION:
            errors.append(
                f"schema_version must be '{NAN_POISON_SCHEMA_VERSION}', got {report.get('schema_version')!r}"
            )
        env = report.get("env")
        env_keys = sorted(
            k
            for k in (env if isinstance(env, Mapping) else ())
            if isinstance(k, str) and (k == NAN_POISON_ENV_SUFFIX or k.endswith("_" + NAN_POISON_ENV_SUFFIX))
        )
        if not env_keys:
            errors.append(f"env must record a *_{NAN_POISON_ENV_SUFFIX} flag set to '1'")
        else:
            env_var = env_keys[0]
        for key in env_keys:
            env_val = env[key]
            if isinstance(env_val, bool) or str(env_val).strip() != "1":
                errors.append(f"env.{key} must be '1', got {env_val!r}")
        if report.get("cuda_graph") is not True:
            errors.append(f"cuda_graph must be true, got {report.get('cuda_graph')!r}")
        raw_cases = report.get("cases")
        if not isinstance(raw_cases, list) or not raw_cases:
            errors.append("cases must be a non-empty list")
        else:
            cases = raw_cases

    seen_ids: set[str] = set()
    for idx, case in enumerate(cases):
        label = f"cases[{idx}]"
        if not isinstance(case, Mapping):
            errors.append(f"{label}: must be a JSON object, got {type(case).__name__}")
            continue
        cid = case.get("case_id")
        if not isinstance(cid, str) or not cid.strip():
            errors.append(f"{label}: case_id must be a non-empty string, got {cid!r}")
            cid = label
        elif cid in seen_ids:
            errors.append(f"{label}: duplicate case_id {cid!r}")
        seen_ids.add(cid)

        n_err_before = len(errors)
        poisoned = _poison_flag(case, "poisoned", errors, label)
        flagged = _poison_flag(case, "nan_check_flagged", errors, label)
        pad_n = _poison_count(case, "padding_elems_poisoned", errors, label)
        valid_n = _poison_count(case, "valid_elems_checked", errors, label)
        nan_n = _poison_count(case, "valid_nan_count", errors, label)
        inf_n = _poison_count(case, "valid_inf_count", errors, label, required=False)
        if "valid_elems_checked" in case and valid_n == 0 and len(errors) == n_err_before:
            errors.append(f"{label}: valid_elems_checked must be > 0")
        if nan_n + inf_n > valid_n and len(errors) == n_err_before:
            errors.append(f"{label}: non-finite count {nan_n + inf_n} exceeds valid_elems_checked {valid_n}")
        if not poisoned and pad_n > 0 and len(errors) == n_err_before:
            errors.append(f"{label}: control case reports padding_elems_poisoned={pad_n} (must be 0)")

        diff_val: float | None = None
        diff_bad = False
        if case.get("max_abs_diff_vs_clean") is not None:
            raw_diff = case["max_abs_diff_vs_clean"]
            if isinstance(raw_diff, bool) or not isinstance(raw_diff, (int, float)):
                errors.append(f"{label}: max_abs_diff_vs_clean must be a number, got {raw_diff!r}")
            elif not math.isfinite(float(raw_diff)) or float(raw_diff) < 0.0:
                diff_bad = True
            else:
                diff_val = float(raw_diff)
        if len(errors) != n_err_before:
            continue

        stats["cases_total"] += 1
        stats["cases_poisoned" if poisoned else "cases_control"] += 1
        stats["padding_elems_poisoned"] += pad_n
        stats["valid_elems_checked"] += valid_n
        bad_n = nan_n + inf_n

        if poisoned and pad_n == 0:
            _violate(cid, "POISON_NOT_ARMED", "poisoned case reports 0 poisoned padding elements")
        if bad_n > 0:
            if poisoned:
                stats["leaked_nan_elems"] += nan_n
                stats["leaked_inf_elems"] += inf_n
                stats["leak_cases"] += 1
                _violate(cid, "NAN_LEAK", f"{nan_n} NaN + {inf_n} Inf in {valid_n} valid output elements")
            else:
                _violate(cid, "CONTROL_NAN", f"{nan_n} NaN + {inf_n} Inf in valid outputs without poison")
            if not flagged:
                stats["missed_detections"] += 1
                _violate(cid, "MISSED_DETECTION", "NaN detector stayed silent on non-finite valid outputs")
        elif flagged:
            stats["false_positives"] += 1
            _violate(cid, "FALSE_POSITIVE", "NaN detector flagged a case with fully finite valid outputs")

        if diff_bad:
            stats["parity_cases_checked"] += 1
            _violate(cid, "OUTPUT_DRIFT", "max_abs_diff_vs_clean is negative or non-finite")
        elif diff_val is not None:
            stats["parity_cases_checked"] += 1
            max_diff = max(max_diff, diff_val)
            if diff_val > tol:
                _violate(cid, "OUTPUT_DRIFT", f"max_abs_diff_vs_clean {diff_val:.6g} > tolerance {tol:.6g}")

    if not errors and stats["cases_poisoned"] < min_poisoned:
        _violate(
            "*",
            "POISON_NOT_ARMED",
            f"{stats['cases_poisoned']} poisoned case(s) < required {min_poisoned}",
        )

    kinds = {v["kind"] for v in violations}
    if errors:
        verdict = "SCHEMA_INVALID"
    else:
        verdict = next((k for k in _NAN_POISON_VERDICT_ORDER if k in kinds), NAN_POISON_PASS_VERDICT)
    ok = verdict == NAN_POISON_PASS_VERDICT

    result: dict[str, Any] = {
        "schema_version": NAN_POISON_SCHEMA_VERSION,
        "env_var": _clean_ascii(env_var),
        "ok": ok,
        "status": "PASS" if ok else "FAIL",
        "verdict": verdict,
        **stats,
        "max_abs_diff_vs_clean": max_diff,
        "max_abs_diff_tol": tol,
        "schema_errors": [_clean_ascii(e) for e in errors],
        "violations": violations,
    }
    _assert_finite(result)
    if strict and not ok:
        first = errors[0] if errors else f"{violations[0]['case_id']}: {violations[0]['detail']}"
        raise ValueError(f"NaN-padding poison verification failed ({verdict}): {first}")
    return result


def _reject_json_constant(name: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {name} is not allowed in a poison report")


def verify_nan_padding_poison_file(
    path: str | Path,
    *,
    max_abs_diff_tol: float = 0.0,
    min_poisoned_cases: int = 1,
    strict: bool = False,
) -> dict[str, Any]:
    """Load a poison report JSON file (NaN/Infinity constants rejected) and verify it."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Poison report does not exist: {p}")
    try:
        obj = json.loads(p.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {p.name}: {exc}") from exc
    return verify_nan_padding_poison_report(
        obj,
        max_abs_diff_tol=max_abs_diff_tol,
        min_poisoned_cases=min_poisoned_cases,
        strict=strict,
    )


def nan_padding_poison_to_json(result: Mapping[str, Any]) -> str:
    """Serialize a poison verification result to strict finite JSON (allow_nan=False)."""
    clean = _sanitize_finite(dict(result))
    _assert_finite(clean)
    return json.dumps(clean, indent=2, ensure_ascii=True, allow_nan=False) + "\n"


def render_nan_padding_poison_ascii(result: Mapping[str, Any], *, max_width: int = 78) -> str:
    """Render a <= 78-col pure-ASCII summary of a poison verification result."""
    rows: list[str] = [
        f"Verdict   : {result.get('verdict')} [{result.get('status')}] ({result.get('env_var')}=1)",
        f"Cases     : {result.get('cases_total', 0)} total | {result.get('cases_poisoned', 0)} poisoned | "
        f"{result.get('cases_control', 0)} control",
        f"Elements  : {result.get('padding_elems_poisoned', 0)} padding poisoned | "
        f"{result.get('valid_elems_checked', 0)} valid checked",
        f"Leaks     : {result.get('leaked_nan_elems', 0)} NaN + {result.get('leaked_inf_elems', 0)} Inf "
        f"in {result.get('leak_cases', 0)} case(s)",
        f"Detector  : {result.get('false_positives', 0)} false positive(s) | "
        f"{result.get('missed_detections', 0)} missed",
        f"Parity    : {result.get('parity_cases_checked', 0)} case(s) | max |diff|="
        f"{float(result.get('max_abs_diff_vs_clean') or 0.0):.3g} (tol {float(result.get('max_abs_diff_tol') or 0.0):.3g})",
    ]
    problems = [f"schema: {e}" for e in (result.get("schema_errors") or [])]
    problems += [f"{v.get('kind')}: {v.get('case_id')}: {v.get('detail')}" for v in (result.get("violations") or [])]
    if problems:
        rows.append("---")
        rows.extend(problems[:8])
        if len(problems) > 8:
            rows.append(f"... {len(problems) - 8} more")
    return _box_lines("ROOFLAB NAN-IN-PADDING POISON VERIFICATION", rows, max_width=max_width)
