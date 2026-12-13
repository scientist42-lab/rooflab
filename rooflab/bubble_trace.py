"""Law 1: Zero-Sync Causal Trace Parser & Exact 7-Class Bubble Attribution.

Parses `ORION_CUDA_PROFILE=2` async event ringbuffer JSONL traces (zero mid-graph
cudaEventSynchronize) and computes exact resource-domain conservation, critical-path
7-class bubble attribution, per-backend active/idle breakdown, and overlap ceiling.
"""

from __future__ import annotations

import bisect
import json
import math
from dataclasses import asdict, dataclass, field, replace
from functools import reduce
from math import gcd
from pathlib import Path
from typing import Any, Sequence

BUBBLE_CLASSES: tuple[str, ...] = (
    "B_sync", "B_launch", "B_bus_cont", "B_thermal", "B_mem_hyst", "B_mispredict", "B_unattr",
)

TRACE_BYTES_UNDERREPORT_RATIO: float = 0.95
TRACE_BYTES_OVERCOUNT_RATIO: float = 1.08

_SPARSE_NAME_TOKENS: tuple[str, ...] = (
    "embed", "embd", "per_layer", "cache_k", "cache_v", "cache_r",
)


@dataclass(frozen=True)
class TraceEvent:
    op_idx: int
    op_name: str
    op_type: str
    backend: str
    start_us: float
    end_us: float
    host_start_us: float
    host_end_us: float
    gpu_start_us: float | None = None
    gpu_end_us: float | None = None
    bytes_read: int = 0
    bytes_written: int = 0
    layer_id: int = -1
    stream_id: int = 0
    token_idx: int = 0
    deps: tuple[int, ...] | None = None
    bubble_class: str | None = None
    split_id: int = -1
    loop_pass_idx: int = 0

    @property
    def duration_us(self) -> float:
        return max(0.0, self.end_us - self.start_us)


@dataclass
class BubbleReport:
    event_count: int
    t_start_us: float
    t_end_us: float
    t_wall_us: float
    backend_busy_us: dict[str, float]
    backend_idle_us: dict[str, float]
    backend_idle_pct: dict[str, float]
    t_overlap_us: float
    t_dead_us: float
    resource_conservation_err_us: float
    t_useful_crit_us: float
    bubbles_us: dict[str, float]
    bubbles_pct: dict[str, float]
    crit_conservation_err_us: float
    sync_overhead_us: float
    launch_overhead_us: float
    max_busy_us: float
    overlap_ceiling_us: float
    overlap_headroom_us: float
    overlap_headroom_pct: float
    ideal_overlap_speedup: float
    critical_path_len: int
    top_critical_ops: list[dict[str, Any]] = field(default_factory=list)
    trace_bytes_read: float = 0.0
    fit_active_bytes: float | None = None
    trace_to_fit_bytes_ratio: float | None = None
    trace_bytes_underreport_warning: bool = False
    trace_bytes_warning_detail: str | None = None


def _finite_nonneg_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if (math.isfinite(f) and f >= 0.0) else None


def check_trace_bytes_integrity(
    trace_bytes_read: float | int | None,
    fit_active_bytes: float | int | None,
    *,
    min_ratio: float = TRACE_BYTES_UNDERREPORT_RATIO,
    max_ratio: float = TRACE_BYTES_OVERCOUNT_RATIO,
) -> dict[str, Any]:
    """Verify trace-logged read bytes match static `rooflab fit` active weight bytes (two-sided gate).

    Catches BOTH:
    - Under-counting (`trace_bytes_read < min_ratio * fit_active_bytes`): e.g. super-fusion or GDN skip
      nodes logging only a subset of active weight tensors.
    - Over-counting (`trace_bytes_read > max_ratio * fit_active_bytes`): e.g. fused `SET_ROWS` / `GET_ROWS`
      logging full KV ring-buffer or embedding-table `nbytes` (creating fake >100% STREAM reports).
    """
    tb = _finite_nonneg_float(trace_bytes_read)
    fb = _finite_nonneg_float(fit_active_bytes)
    thresh_raw = _finite_nonneg_float(min_ratio)
    thresh = TRACE_BYTES_UNDERREPORT_RATIO if (thresh_raw is None or thresh_raw <= 0.0) else min(1.0, float(thresh_raw))
    max_raw = _finite_nonneg_float(max_ratio)
    max_thresh = TRACE_BYTES_OVERCOUNT_RATIO if (max_raw is None or max_raw < 1.0) else float(max_raw)

    if tb is None or fb is None or fb <= 0.0:
        return {
            "checked": False,
            "trace_bytes_read": round(tb, 2) if tb is not None else None,
            "fit_active_bytes": round(fb, 2) if (fb is not None and fb > 0.0) else None,
            "trace_bytes_gb": round(tb / 1e9, 4) if tb is not None else None,
            "fit_active_gb": round(fb / 1e9, 4) if (fb is not None and fb > 0.0) else None,
            "min_ratio_threshold": round(thresh, 4),
            "max_ratio_threshold": round(max_thresh, 4),
            "trace_to_fit_bytes_ratio": None,
            "trace_bytes_deficit_bytes": None,
            "trace_bytes_underreport_warning": False,
            "trace_bytes_overcount_warning": False,
            "trace_bytes_void": False,
            "status": "NOT_CHECKED",
            "warning_detail": None,
        }

    ratio = tb / fb
    underreported = tb < (thresh * fb)
    overcounted = tb > (max_thresh * fb)
    deficit = max(0.0, fb - tb)
    if underreported:
        status = "UNDERREPORT_WARNING"
        detail = (
            f"Profiler trace_bytes_read ({tb / 1e9:.3f} GB) < {thresh:.2f}x fit_active_bytes "
            f"({fb / 1e9:.3f} GB); ratio={ratio:.4f}. Likely super-fusion profiler byte under-counting."
        )
    elif overcounted:
        status = "OVERCOUNT_WARNING"
        detail = (
            f"Profiler trace_bytes_read ({tb / 1e9:.3f} GB) > {max_thresh:.2f}x fit_active_bytes "
            f"({fb / 1e9:.3f} GB); ratio={ratio:.4f}. Likely fused SET_ROWS/GET_ROWS table-size over-counting."
        )
    else:
        status = "OK"
        detail = None
    return {
        "checked": True,
        "trace_bytes_read": round(tb, 2),
        "fit_active_bytes": round(fb, 2),
        "trace_bytes_gb": round(tb / 1e9, 4),
        "fit_active_gb": round(fb / 1e9, 4),
        "min_ratio_threshold": round(thresh, 4),
        "max_ratio_threshold": round(max_thresh, 4),
        "trace_to_fit_bytes_ratio": round(ratio, 4),
        "trace_bytes_deficit_bytes": round(deficit, 2),
        "trace_bytes_underreport_warning": bool(underreported),
        "trace_bytes_overcount_warning": bool(overcounted),
        "trace_bytes_void": bool(underreported or overcounted),
        "status": status,
        "warning_detail": detail,
    }


def _normalize_backend(raw: str) -> str:
    low = (raw or "cpu").strip().lower()
    if low.startswith(("cuda", "gpu", "rocm", "hip", "metal", "vulkan")):
        return "gpu"
    if low in ("dma", "pcie", "h2d", "d2h", "copy"):
        return "dma"
    return "cpu" if low.startswith("cpu") else (low or "cpu")


def _f_or_none(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if f == f else None


def parse_trace_records(records: Sequence[dict[str, Any]]) -> list[TraceEvent]:
    """Parse raw ORION_CUDA_PROFILE=2 event dicts into TraceEvent objects."""
    events: list[TraceEvent] = []
    for idx, rec in enumerate(records):
        if not isinstance(rec, dict) or rec.get("record_type") == "meta":
            continue
        if "op_idx" not in rec and "host_start_us" not in rec and "gpu_start_us" not in rec:
            continue
        backend = _normalize_backend(str(rec.get("backend", "cpu")))
        h_s, h_e = _f_or_none(rec.get("host_start_us")), _f_or_none(rec.get("host_end_us"))
        g_s, g_e = _f_or_none(rec.get("gpu_start_us")), _f_or_none(rec.get("gpu_end_us"))
        if backend in ("gpu", "dma") and g_s is not None and g_e is not None and g_e >= g_s:
            s_us, e_us = g_s, g_e
        elif h_s is not None and h_e is not None and h_e >= h_s:
            s_us, e_us = h_s, h_e
        elif g_s is not None and g_e is not None and g_e >= g_s:
            s_us, e_us = g_s, g_e
        else:
            continue
        raw_deps = rec.get("deps")
        bcls = rec.get("bubble_class") if rec.get("bubble_class") in BUBBLE_CLASSES else None
        events.append(TraceEvent(
            op_idx=int(rec.get("op_idx", idx)), op_name=str(rec.get("op_name", f"op_{idx}")),
            op_type=str(rec.get("op_type", "UNKNOWN")), backend=backend, start_us=s_us, end_us=e_us,
            host_start_us=h_s if h_s is not None else s_us, host_end_us=h_e if h_e is not None else e_us,
            gpu_start_us=g_s, gpu_end_us=g_e, bytes_read=int(rec.get("bytes_read", 0) or 0),
            bytes_written=int(rec.get("bytes_written", 0) or 0),
            layer_id=int(rec.get("layer_id", -1) if rec.get("layer_id") is not None else -1),
            stream_id=int(rec.get("stream_id", 0) or 0), token_idx=int(rec.get("token_idx", 0) or 0),
            deps=tuple(int(d) for d in raw_deps) if isinstance(raw_deps, list) else None,
            bubble_class=bcls,
            split_id=int(rec.get("split_id", -1) if rec.get("split_id") is not None else -1),
        ))
    return events


def load_trace_jsonl(path: str | Path) -> list[TraceEvent]:
    """Load an ORION_CUDA_PROFILE=2 JSONL file from disk."""
    recs: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s and not s.startswith("#"):
                obj = json.loads(s)
                if isinstance(obj, dict):
                    recs.append(obj)
    return parse_trace_records(recs)


def _merge_intervals(intervals: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda x: (x[0], x[1]))
    merged: list[tuple[float, float]] = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def _classify_gap(prev_ev: TraceEvent | None, next_ev: TraceEvent, gap_us: float) -> str:
    if next_ev.bubble_class in BUBBLE_CLASSES:
        return str(next_ev.bubble_class)
    op_low = f"{next_ev.op_type} {next_ev.op_name}".lower()
    if prev_ev is not None and prev_ev.backend != next_ev.backend:
        return "B_bus_cont" if ("dma" in (prev_ev.backend, next_ev.backend) or "upload" in op_low) else "B_sync"
    if any(k in op_low for k in ("sync", "barrier", "d2h", "h2d", "cpy_split")):
        return "B_sync"
    if any(k in op_low for k in ("upload", "dma", "pcie")):
        return "B_bus_cont"
    if any(k in op_low for k in ("cache", "evict", "admit")):
        return "B_mem_hyst"
    if any(k in op_low for k in ("draft", "rollback", "reject")):
        return "B_mispredict"
    if any(k in op_low for k in ("thermal", "throttle")):
        return "B_thermal"
    return "B_launch" if (next_ev.backend == "gpu" and gap_us <= 60.0) else "B_unattr"


def _fused_op_tokens(op_type: str) -> tuple[str, ...]:
    raw = str(op_type or "").strip().upper()
    if raw.startswith("FUSED:"):
        raw = raw[6:]
    return tuple(tok.strip() for tok in raw.split("->") if tok.strip())


def is_sparse_table_op(ev: TraceEvent) -> bool:
    """Detect sparse lookup/scatter table ops (GET_ROWS, SET_ROWS, fused variants, PLE/embed, in-place KV views).

    llama.cpp logs full table tensor nbytes on these ops (including `FUSED:RMS_NORM->SET_ROWS` and
    `FUSED:GET_ROWS->...`) even though actual DRAM/VRAM traffic is O(B * row_bytes).
    Filtering them prevents GB-scale phantom weight/PCIe inflation.
    """
    toks = _fused_op_tokens(ev.op_type)
    if "GET_ROWS" in toks or "SET_ROWS" in toks:
        return True
    if ev.backend == "cpu" and ev.op_type == "CPU_SPLIT":
        low = ev.op_name.lower()
        if ev.split_id == 0 and ev.layer_id < 0 and ev.bytes_read >= 16_000_000:
            return True
        if ev.bytes_read >= 1_000_000 and any(tok in low for tok in _SPARSE_NAME_TOKENS):
            return True
        if ev.bytes_read >= 16_000_000 and ev.bytes_written >= int(0.75 * ev.bytes_read):
            return True
    return False


def effective_sparse_op_bytes(ev: TraceEvent, *, batch_size: int = 1) -> tuple[float, float]:
    """Return physical (bytes_read, bytes_written) for an op, bounding sparse table ops to O(B)."""
    if not is_sparse_table_op(ev):
        return (float(ev.bytes_read), float(ev.bytes_written))
    b = max(1, int(batch_size))
    row_cap = 16384.0 * float(b)
    br = float(ev.bytes_read)
    bw = float(ev.bytes_written)
    toks = _fused_op_tokens(ev.op_type)
    # In-place KV-cache scatter (SET_ROWS, FUSED:*->SET_ROWS, or full-ring CPU_SPLIT view)
    if "SET_ROWS" in toks or (br >= 16_000_000.0 and bw >= 0.75 * br):
        return (min(br, row_cap), min(bw, row_cap))
    # Embedding / PLE row gather (GET_ROWS, FUSED:GET_ROWS->*, or split-0 CPU_SPLIT)
    eff_w = min(bw, max(row_cap, 65536.0 * float(b))) if bw > 0.0 else 0.0
    eff_r = min(br, max(eff_w, row_cap))
    return (eff_r, eff_w)


def segment_loop_passes(events: Sequence[TraceEvent]) -> list[TraceEvent]:
    """Assign monotonic `loop_pass_idx` to disambiguate LoopLM physical weight `layer_id` aliasing.

    When a looped model (e.g. Inkling-2-Mini 3-pass LoopLM) re-executes physical layers 6..17
    multiple times in one eval, GPU `layer_id` drops backward (e.g. 17 -> 6) while `split_id`
    and `op_idx` increase monotonically. Incrementing `loop_pass_idx` on each backward GPU
    layer drop >= 2 isolates each pass cleanly without affecting non-looped graphs.
    """
    if not events:
        return []
    indexed = list(enumerate(events))
    # Order by execution sequence within the eval (monotonic split_id when present, then op_idx)
    has_splits = any(ev.split_id >= 0 for ev in events)
    if has_splits:
        indexed.sort(key=lambda pair: (pair[1].token_idx, pair[1].split_id if pair[1].split_id >= 0 else 10**9, pair[1].op_idx, pair[0]))
    else:
        indexed.sort(key=lambda pair: (pair[1].token_idx, pair[1].op_idx, pair[0]))

    # Track loop pass rollbacks on GPU MUL_MAT_ID (physical expert layers) when present;
    # otherwise track the minimum GPU MUL_MAT layer_id per split_id so mixed physical/virtual
    # layer_ids inside a single prefill split do not false-trigger extra passes.
    has_gpu_mmid = any(ev.backend == "gpu" and ev.op_type == "MUL_MAT_ID" and ev.layer_id >= 0 for ev in events)

    out: list[TraceEvent | None] = [None] * len(events)
    cur_tok: int | None = None
    cur_pass = 0
    max_anchor_layer = -1

    if has_gpu_mmid:
        for orig_idx, ev in indexed:
            if cur_tok is None or ev.token_idx != cur_tok:
                cur_tok = ev.token_idx
                cur_pass = 0
                max_anchor_layer = -1
            if ev.backend == "gpu" and ev.op_type == "MUL_MAT_ID" and ev.layer_id >= 0:
                if max_anchor_layer >= 0 and ev.layer_id <= max_anchor_layer - 2:
                    cur_pass += 1
                    max_anchor_layer = ev.layer_id
                elif ev.layer_id > max_anchor_layer:
                    max_anchor_layer = ev.layer_id
            out[orig_idx] = replace(ev, loop_pass_idx=cur_pass) if ev.loop_pass_idx != cur_pass else ev
    else:
        split_min_layer: dict[tuple[int, int], int] = {}
        for _, ev in indexed:
            if ev.backend == "gpu" and ev.op_type == "MUL_MAT" and ev.layer_id >= 0 and ev.split_id >= 0:
                sk = (ev.token_idx, ev.split_id)
                prev = split_min_layer.get(sk)
                if prev is None or ev.layer_id < prev:
                    split_min_layer[sk] = ev.layer_id
        seen_splits: set[tuple[int, int]] = set()
        for orig_idx, ev in indexed:
            if cur_tok is None or ev.token_idx != cur_tok:
                cur_tok = ev.token_idx
                cur_pass = 0
                max_anchor_layer = -1
                seen_splits.clear()
            if ev.backend == "gpu" and ev.op_type == "MUL_MAT" and ev.layer_id >= 0 and ev.split_id >= 0:
                sk = (ev.token_idx, ev.split_id)
                if sk not in seen_splits:
                    seen_splits.add(sk)
                    sp_l = split_min_layer[sk]
                    if max_anchor_layer >= 0 and sp_l <= max_anchor_layer - 2:
                        cur_pass += 1
                        max_anchor_layer = sp_l
                    elif sp_l > max_anchor_layer:
                        max_anchor_layer = sp_l
            out[orig_idx] = replace(ev, loop_pass_idx=cur_pass) if ev.loop_pass_idx != cur_pass else ev
    return [e for e in out if e is not None]


def count_loop_passes(events: Sequence[TraceEvent]) -> int:
    """Return number of distinct loop passes present in an eval's events (>= 1 when non-empty)."""
    if not events:
        return 0
    return 1 + max(ev.loop_pass_idx for ev in events)


def infer_session_sp0_unit_bytes(eval_events: dict[int, list[TraceEvent]], target_tokens: Sequence[int]) -> int:
    """Infer 1-token embedding output byte stride across target evals via GCD of split-0 bytes_written."""
    sp0_sizes: list[int] = []
    is_ple = False
    for tok in target_tokens:
        for ev in eval_events.get(tok, ()):
            if ev.backend == "cpu" and ev.split_id == 0 and ev.bytes_written > 0:
                sp0_sizes.append(int(ev.bytes_written))
                if "per_layer" in ev.op_name.lower():
                    is_ple = True
                break
    if not sp0_sizes:
        return 0
    unit = int(reduce(gcd, sp0_sizes))
    # If every target eval ran at the same speculative verify batch B > 1 (e.g. constant B=3..4),
    # split-0 GCD equals B * d_model * 4; reduce against standard F32 embedding row widths unless PLE.
    if not is_ple and unit > 16384:
        for cand_u in (8192, 11264, 9216, 12288, 16384):
            if unit % cand_u == 0:
                unit = cand_u
                break
    return max(1, unit)


def infer_eval_batch_size(events: Sequence[TraceEvent], *, unit_sp0_bytes: int = 0) -> int:
    """Estimate active token batch size B for a single eval from split-0 output bytes."""
    if unit_sp0_bytes > 0:
        for ev in events:
            if ev.backend == "cpu" and ev.split_id == 0 and ev.bytes_written > 0:
                return max(1, int(round(float(ev.bytes_written) / float(unit_sp0_bytes))))
    return 1


def extract_critical_path(
    events: Sequence[TraceEvent],
) -> tuple[list[TraceEvent], list[tuple[TraceEvent | None, TraceEvent, float, str]]]:
    """Extract backward critical-path op chain and exact classified gaps (sum == t_wall)."""
    if not events:
        return ([], [])
    t_start = min(ev.start_us for ev in events)
    ordered = sorted(events, key=lambda e: (e.end_us, e.start_us, e.token_idx, e.op_idx))
    end_times = [e.end_us for e in ordered]
    by_tok_op = {(e.token_idx, e.op_idx): i for i, e in enumerate(ordered)}
    cur_idx = max(range(len(ordered)), key=lambda i: (ordered[i].end_us, ordered[i].duration_us))
    crit_rev, visited = [ordered[cur_idx]], {cur_idx}
    while True:
        cur = ordered[cur_idx]
        pred_idx: int | None = None
        if cur.deps:
            dep_cands = [
                by_tok_op[(cur.token_idx, d)]
                for d in cur.deps
                if (cur.token_idx, d) in by_tok_op
                and by_tok_op[(cur.token_idx, d)] not in visited
                and ordered[by_tok_op[(cur.token_idx, d)]].end_us <= cur.start_us + 1e-9
            ]
            if dep_cands:
                pred_idx = max(dep_cands, key=lambda i: (ordered[i].end_us, ordered[i].duration_us))
        if pred_idx is None:
            hi = bisect.bisect_right(end_times, cur.start_us + 1e-9) - 1
            while hi >= 0 and hi in visited:
                hi -= 1
            if hi >= 0:
                best_end = end_times[hi]
                best_i = hi
                best_dur = ordered[hi].duration_us
                k = hi - 1
                while k >= 0 and end_times[k] == best_end:
                    if k not in visited:
                        kd = ordered[k].duration_us
                        if kd > best_dur:
                            best_dur = kd
                            best_i = k
                    k -= 1
                pred_idx = best_i
        if pred_idx is None:
            break
        crit_rev.append(ordered[pred_idx])
        visited.add(pred_idx)
        cur_idx = pred_idx

    crit_path = list(reversed(crit_rev))
    crit_gaps: list[tuple[TraceEvent | None, TraceEvent, float, str]] = []
    lead_gap = max(0.0, crit_path[0].start_us - t_start)
    if lead_gap > 0.0:
        crit_gaps.append((None, crit_path[0], lead_gap, _classify_gap(None, crit_path[0], lead_gap)))
    for idx in range(1, len(crit_path)):
        prev_ev, ev = crit_path[idx - 1], crit_path[idx]
        gap = max(0.0, ev.start_us - prev_ev.end_us)
        if gap > 0.0:
            crit_gaps.append((prev_ev, ev, gap, _classify_gap(prev_ev, ev, gap)))
    return (crit_path, crit_gaps)


def analyze_trace(
    events: Sequence[TraceEvent],
    *,
    top_k: int = 5,
    fit_active_bytes: float | int | None = None,
    trace_bytes_read: float | int | None = None,
    min_trace_fit_ratio: float = TRACE_BYTES_UNDERREPORT_RATIO,
) -> BubbleReport:
    """Compute exact Law 1 resource-domain and critical-path bubble decomposition."""
    if not events:
        z = {k: 0.0 for k in BUBBLE_CLASSES}
        tb_empty = _finite_nonneg_float(trace_bytes_read)
        integrity_empty = check_trace_bytes_integrity(
            tb_empty,
            fit_active_bytes,
            min_ratio=min_trace_fit_ratio,
        )
        return BubbleReport(
            0, 0.0, 0.0, 0.0, {}, {}, {}, 0.0, 0.0, 0.0, 0.0, z, dict(z), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0,
            trace_bytes_read=round(tb_empty, 2) if tb_empty is not None else 0.0,
            fit_active_bytes=integrity_empty["fit_active_bytes"],
            trace_to_fit_bytes_ratio=integrity_empty["trace_to_fit_bytes_ratio"],
            trace_bytes_underreport_warning=integrity_empty["trace_bytes_underreport_warning"],
            trace_bytes_warning_detail=integrity_empty["warning_detail"],
        )

    t_start = min(ev.start_us for ev in events)
    t_end = max(ev.end_us for ev in events)
    t_wall = max(0.0, t_end - t_start)

    by_backend: dict[str, list[tuple[float, float]]] = {}
    for ev in events:
        by_backend.setdefault(ev.backend, [])
        if ev.end_us > ev.start_us:
            by_backend[ev.backend].append((ev.start_us, ev.end_us))
    merged = {b: _merge_intervals(ivs) for b, ivs in sorted(by_backend.items())}
    busy_us = {b: sum(e - s for s, e in ivs) for b, ivs in merged.items()}
    idle_us = {b: max(0.0, t_wall - busy_us[b]) for b in merged}
    idle_pct = {b: round(100.0 * idle_us[b] / t_wall, 2) if t_wall > 1e-9 else 0.0 for b in merged}

    sweep = sorted([(t, d) for ivs in merged.values() for s, e in ivs for t, d in ((s, 1), (e, -1))])
    t_overlap = t_dead = 0.0
    cur_t, active_n = t_start, 0
    for ts, delta in sweep:
        dt = ts - cur_t
        if dt > 0.0:
            if active_n == 0:
                t_dead += dt
            elif active_n >= 2:
                t_overlap += (active_n - 1) * dt
            cur_t = ts
        active_n += delta
    if t_end > cur_t and active_n == 0:
        t_dead += t_end - cur_t
    res_err = abs((sum(busy_us.values()) - t_overlap + t_dead) - t_wall)

    crit_path, crit_gaps = extract_critical_path(events)
    bubbles = {k: 0.0 for k in BUBBLE_CLASSES}
    for _, _, gap_us, bcls in crit_gaps:
        bubbles[bcls] += gap_us
    t_useful = sum(ev.duration_us for ev in crit_path)

    crit_err = abs((t_useful + sum(bubbles.values())) - t_wall)
    max_busy = max(busy_us.values(), default=0.0)
    headroom = max(0.0, t_wall - max_busy)
    top_ops = [
        {"op_idx": e.op_idx, "op_name": e.op_name, "op_type": e.op_type, "backend": e.backend, "layer_id": e.layer_id,
         "duration_us": round(e.duration_us, 3), "wall_share_pct": round(100.0 * e.duration_us / t_wall, 2) if t_wall > 1e-9 else 0.0}
        for e in sorted(crit_path, key=lambda x: x.duration_us, reverse=True)[: max(1, top_k)]
    ]

    explicit_tb = _finite_nonneg_float(trace_bytes_read)
    if explicit_tb is not None:
        eff_trace_bytes = explicit_tb
    else:
        n_tokens = max(1, len({ev.token_idx for ev in events}))
        total_eff_read = sum(effective_sparse_op_bytes(ev)[0] for ev in events)
        eff_trace_bytes = total_eff_read / float(n_tokens)
    integrity = check_trace_bytes_integrity(
        eff_trace_bytes,
        fit_active_bytes,
        min_ratio=min_trace_fit_ratio,
    )

    return BubbleReport(
        event_count=len(events), t_start_us=round(t_start, 3), t_end_us=round(t_end, 3), t_wall_us=round(t_wall, 3),
        backend_busy_us={k: round(v, 3) for k, v in busy_us.items()},
        backend_idle_us={k: round(v, 3) for k, v in idle_us.items()}, backend_idle_pct=idle_pct,
        t_overlap_us=round(t_overlap, 3), t_dead_us=round(t_dead, 3), resource_conservation_err_us=res_err,
        t_useful_crit_us=round(t_useful, 3), bubbles_us={k: round(v, 3) for k, v in bubbles.items()},
        bubbles_pct={k: round(100.0 * v / t_wall, 2) if t_wall > 1e-9 else 0.0 for k, v in bubbles.items()},
        crit_conservation_err_us=crit_err, sync_overhead_us=round(bubbles["B_sync"], 3),
        launch_overhead_us=round(bubbles["B_launch"], 3), max_busy_us=round(max_busy, 3),
        overlap_ceiling_us=round(max_busy, 3), overlap_headroom_us=round(headroom, 3),
        overlap_headroom_pct=round(100.0 * headroom / t_wall, 2) if t_wall > 1e-9 else 0.0,
        ideal_overlap_speedup=round(t_wall / max_busy, 3) if max_busy > 1e-9 else 1.0,
        critical_path_len=len(crit_path), top_critical_ops=top_ops,
        trace_bytes_read=round(eff_trace_bytes, 2),
        fit_active_bytes=integrity["fit_active_bytes"],
        trace_to_fit_bytes_ratio=integrity["trace_to_fit_bytes_ratio"],
        trace_bytes_underreport_warning=integrity["trace_bytes_underreport_warning"],
        trace_bytes_warning_detail=integrity["warning_detail"],
    )


def bubble_report_to_dict(rep: BubbleReport) -> dict[str, Any]:
    return asdict(rep)


def bubble_report_to_ascii(rep: BubbleReport, max_width: int = 74) -> str:
    w = max(56, min(74, int(max_width)))
    inner, bar = w - 4, "+" + "-" * (w - 2) + "+"
    def _row(s: str) -> str:
        c = s.replace("\t", " ").replace("\u2014", "-").replace("\u2013", "-")
        return f"| {(c[: inner - 3] + '...') if len(c) > inner else c:<{inner}} |"
    lines = [
        bar, _row("LAW 1: ZERO-SYNC CAUSAL TRACE & 7-CLASS BUBBLE ATTRIBUTION"), bar,
        _row(f"Wall={rep.t_wall_us / 1e3:.3f} ms | Ops={rep.event_count} | Crit={rep.t_useful_crit_us / 1e3:.3f} ms ({rep.critical_path_len} ops)"),
        _row(f"Ovl={rep.t_overlap_us / 1e3:.3f} ms | Dead={rep.t_dead_us / 1e3:.3f} ms | Ceil={rep.overlap_ceiling_us / 1e3:.3f} ms ({rep.ideal_overlap_speedup:.2f}x)"),
    ]
    for b, bus in rep.backend_busy_us.items():
        lines.append(_row(f"  {b:<4}: busy={bus / 1e3:.3f} ms idle={rep.backend_idle_us[b] / 1e3:.3f} ms ({rep.backend_idle_pct[b]:.1f}%)"))
    b = rep.bubbles_us
    lines.extend([
        bar,
        _row(f"Bubbles: sync={b['B_sync']:.1f}us launch={b['B_launch']:.1f}us bus={b['B_bus_cont']:.1f}us"),
        _row(f"  therm={b['B_thermal']:.1f}us hyst={b['B_mem_hyst']:.1f}us misp={b['B_mispredict']:.1f}us unat={b['B_unattr']:.1f}us"),
    ])
    if rep.trace_bytes_underreport_warning and rep.fit_active_bytes and rep.trace_to_fit_bytes_ratio is not None:
        lines.append(
            _row(
                f"WARN trace={rep.trace_bytes_read / 1e9:.3f}GB < 0.95*fit({rep.fit_active_bytes / 1e9:.3f}GB) "
                f"r={rep.trace_to_fit_bytes_ratio:.4f}"
            )
        )
    lines.append(bar)
    return "\n".join(lines) + "\n"
