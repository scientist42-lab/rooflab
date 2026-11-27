"""Law 1: Zero-Sync Causal Trace Parser & Exact 7-Class Bubble Attribution.

Parses `ORION_CUDA_PROFILE=2` async event ringbuffer JSONL traces (zero mid-graph
cudaEventSynchronize) and computes exact resource-domain conservation, critical-path
7-class bubble attribution, per-backend active/idle breakdown, and overlap ceiling.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

BUBBLE_CLASSES: tuple[str, ...] = (
    "B_sync", "B_launch", "B_bus_cont", "B_thermal", "B_mem_hyst", "B_mispredict", "B_unattr",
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


def extract_critical_path(
    events: Sequence[TraceEvent],
) -> tuple[list[TraceEvent], list[tuple[TraceEvent | None, TraceEvent, float, str]]]:
    """Extract backward critical-path op chain and exact classified gaps (sum == t_wall)."""
    if not events:
        return ([], [])
    t_start = min(ev.start_us for ev in events)
    ordered = sorted(events, key=lambda e: (e.end_us, e.start_us, e.token_idx, e.op_idx))
    by_tok_op = {(e.token_idx, e.op_idx): i for i, e in enumerate(ordered)}
    cur_idx = max(range(len(ordered)), key=lambda i: (ordered[i].end_us, ordered[i].duration_us))
    crit_rev, visited = [ordered[cur_idx]], {cur_idx}
    while True:
        cur = ordered[cur_idx]
        cands = [
            by_tok_op[(cur.token_idx, d)]
            for d in (cur.deps or ())
            if (cur.token_idx, d) in by_tok_op
            and by_tok_op[(cur.token_idx, d)] not in visited
            and ordered[by_tok_op[(cur.token_idx, d)]].end_us <= cur.start_us + 1e-9
        ]
        if not cands:
            cands = [
                i for i, ev in enumerate(ordered)
                if i not in visited and ev.end_us <= cur.start_us + 1e-9
            ]
        if not cands:
            break
        pred_idx = max(cands, key=lambda i: (ordered[i].end_us, ordered[i].duration_us))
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


def analyze_trace(events: Sequence[TraceEvent], *, top_k: int = 5) -> BubbleReport:
    """Compute exact Law 1 resource-domain and critical-path bubble decomposition."""
    if not events:
        z = {k: 0.0 for k in BUBBLE_CLASSES}
        return BubbleReport(0, 0.0, 0.0, 0.0, {}, {}, {}, 0.0, 0.0, 0.0, 0.0, z, dict(z), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0)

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
        bar,
    ])
    return "\n".join(lines) + "\n"
