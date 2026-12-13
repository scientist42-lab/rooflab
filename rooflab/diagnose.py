"""Top-Down L4 -> L0 MECE Triage & Gray-Box Residual/NIS Diagnostic Engine.

Operationalizes the 5-Layer Top-Down methodology (`rooflab diagnose`):
  1. Exact 7-bucket MECE wall-time conservation (err < 1e-6 us) across L4..L0.
  2. Hybrid MoE `neg-skip` 2x byte de-duplication matching real ORION_CUDA_PROFILE=2
     naming (`cpu_split_<id>:node_<N>` and `ffn_moe*`).
  3. Gray-Box Residual (r = T_wall - T_hat) and Wilson-Hilferty chi-squared NIS
     anomaly gate preventing silent silicon-constant aliasing.
  4. 7-check Layer-0 hardware health hygiene gate (VmSwap, NVML 0xEC/0xE0, RAPL,
     vCPU steal, active PCIe link speed, NUMA/UMA, probe telemetry sanity).
  5. Strict Top-Down L4 -> L3 -> L2 -> L1 -> L0 decision gate with L1 suppression
     and Top-3 ROI lever ranking in <=74-col ASCII and strict RFC 8259 JSON.
"""

from __future__ import annotations

import json
import math
import re
import statistics
import struct
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .api_bench import _parse_endpoint

from .bubble_trace import (
    TraceEvent,
    _classify_gap,
    _merge_intervals,
    analyze_trace,
    count_loop_passes,
    effective_sparse_op_bytes,
    extract_critical_path,
    infer_eval_batch_size,
    infer_session_sp0_unit_bytes,
    is_sparse_table_op,
    parse_trace_records,
    segment_loop_passes,
)
from .dag_solver import (
    SiliconModel,
    cc_logged_bytes_dedup,
    evaluate_overlap_theorem1,
    gpu_mem_attainment,
    loggp_control_us,
    predict_hybrid_step,
    thermal_penalty_us,
)
from .hw_probe import fit_silicon_parameters, validate_silicon_profile
from .hw_probe_v2 import (
    NvmlSidecar,
    _parse_gt_s,
    classify_nvml_throttle_window,
    parse_proc_stat_steal_ticks,
)
from .hysteresis_cache import compute_r_min, replay_moe_trace
from .spec_control import make_silicon_verify_cost_fn, solve_optimal_k

DIAGNOSE_SCHEMA_VERSION = "1.0.0"

MECE_KEYS: tuple[str, ...] = (
    "L4_control_draft_gap",
    "L3_moe_miss_refill",
    "L2_dag_sync_imc",
    "L1_crit_kernel_gap",
    "L0_throttle_tax",
    "L0_silicon_floor",
    "unattributed_dead",
)

_RE_MOE_STATS = re.compile(
    r"llama_moe_cache:\s*(ubatch\s*<=\s*8|ubatch\s*>\s*8):\s*"
    r"hits\s*=\s*(\d+),\s*misses\s*=\s*(\d+)\s*"
    r"\((\d+)\s+on the CPU,\s*(\d+)\s+W4-rejected\),\s*"
    r"hit rate\s*=\s*([0-9.]+)%,\s*uploaded\s*=\s*([0-9.]+)\s*MiB",
    re.IGNORECASE,
)
_RE_W4_CFG = re.compile(
    r"W4 admission guard\s*=\s*(enabled|disabled)\s*"
    r"\(admit_margin=([0-9.]+),\s*ghost_margin=([0-9.]+),\s*reset_mult=(\d+)",
    re.IGNORECASE,
)
_RE_PROM_LINE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)\s*$"
)
_RE_LAYER_SUFFIX = re.compile(r"-\d+(?=\b|$)")
_RE_NODE_SPLIT = re.compile(r"^cpu_split_\d+:node_\d+$")

HOST_GAP_COMPONENT_KEYS: tuple[str, ...] = (
    "smpl_clone_us",
    "verify_us",
    "accept_us",
    "prompt_cpy_us",
    "draft_us",
    "seq_rm_us",
)
_RE_W4_HOST_GAP = re.compile(
    r"\[ORION_W4_HOST_GAP\]\s+evals=(\d+)\s+total_us=([0-9.eE+-]+)\s+"
    r"smpl_clone_us=([0-9.eE+-]+)\s+verify_us=([0-9.eE+-]+)\s+"
    r"accept_us=([0-9.eE+-]+)\s+prompt_cpy_us=([0-9.eE+-]+)\s+"
    r"draft_us=([0-9.eE+-]+)\s+seq_rm_us=([0-9.eE+-]+)"
)


@dataclass(frozen=True)
class MetaSpan:
    phase: str
    host_start_us: float
    host_end_us: float
    split_id: int = -1
    token_idx: int = 0

    @property
    def duration_us(self) -> float:
        return max(0.0, self.host_end_us - self.host_start_us)


@dataclass
class MetricsSnapshot:
    prompt_tokens_total: float = 0.0
    prompt_tokens_cached_total: float = 0.0
    prompt_seconds_total: float = 0.0
    tokens_predicted_total: float = 0.0
    tokens_predicted_seconds_total: float = 0.0
    n_decode_total: float = 0.0
    spec_draft_tokens_total: float = 0.0
    spec_accepted_tokens_total: float = 0.0
    spec_drafts_total: float = 0.0
    requests_deferred: float = 0.0
    n_busy_slots_per_decode: float = 0.0
    accepted_per_pos: dict[int, float] = field(default_factory=dict)


@dataclass
class MoeCacheDiag:
    small_hits: int = 0
    small_misses: int = 0
    small_cpu_misses: int = 0
    small_w4_rejected: int = 0
    small_hit_rate_pct: float | None = None
    small_uploaded_mib: float = 0.0
    large_hits: int = 0
    large_misses: int = 0
    large_hit_rate_pct: float | None = None
    large_uploaded_mib: float = 0.0
    w4_guard_enabled: bool | None = None
    w4_admit_margin: float | None = None
    w4_ghost_margin: float | None = None
    w4_reset_mult: int | None = None


@dataclass(frozen=True)
class LeverRecommendation:
    lever_id: str
    layer: str
    est_saving_ms_per_eval: float
    est_speedup_x: float
    effort: str
    evidence: str
    action: str
    title: str
    suppression_reason: str | None = None


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _interval_overlap_len(
    start: float, end: float, merged_ivs: Sequence[tuple[float, float]]
) -> float:
    if end <= start or not merged_ivs:
        return 0.0
    total = 0.0
    for s, e in merged_ivs:
        if e <= start:
            continue
        if s >= end:
            break
        ov = min(end, e) - max(start, s)
        if ov > 0.0:
            total += ov
    return total


def _subtract_intervals(
    segments: Sequence[tuple[float, float]], cut_ivs: Sequence[tuple[float, float]]
) -> list[tuple[float, float]]:
    if not segments or not cut_ivs:
        return list(segments)
    out: list[tuple[float, float]] = []
    for s, e in segments:
        cur = s
        for cs, ce in cut_ivs:
            if ce <= cur:
                continue
            if cs >= e:
                break
            if cs > cur:
                out.append((cur, min(e, cs)))
            cur = max(cur, ce)
            if cur >= e:
                break
        if cur < e:
            out.append((cur, e))
    return out


def is_moe_cpu_split(
    ev: TraceEvent,
    layer_has_gpu_moe: set[int],
    gpu_mmid_splits: set[int] | None = None,
) -> bool:
    """Canonical predicate matching named `ffn_moe*`, split-adjacent, and live `cpu_split_<id>:node_<N>`."""
    if is_sparse_table_op(ev):
        return False
    return (
        ev.backend == "cpu"
        and ev.op_type == "CPU_SPLIT"
        and ev.bytes_read > 0
        and (
            "ffn_moe" in ev.op_name.lower()
            or ev.layer_id in layer_has_gpu_moe
            or (gpu_mmid_splits is not None and ev.split_id >= 0 and (ev.split_id - 1) in gpu_mmid_splits)
            or (ev.layer_id >= 0 and ev.bytes_read >= 1_048_576)
        )
    )


def _is_shared_expert_gpu_op(ev: TraceEvent) -> bool:
    if ev.backend != "gpu" or ev.layer_id < 0 or ev.op_type == "MUL_MAT_ID":
        return False
    low = ev.op_name.lower()
    if "shexp" in low or "shared_expert" in low:
        return True
    if "moe" in low:
        return False
    return low.startswith(("ffn_gate-", "ffn_up-", "ffn_down-", "ffn_swiglu-", "ffn_gate_up-"))


def _normalize_op_name(name: str, op_type: str) -> str:
    if _RE_NODE_SPLIT.match(name):
        return f"cpu_split_moe:{op_type}"
    return _RE_LAYER_SUFFIX.sub("-L", name)


# ---------------------------------------------------------------------------
# 1. Input Parsers (prof2 JSONL, Prometheus, MoE Log, MCT1, Live Health)
# ---------------------------------------------------------------------------


def parse_prof2_trace(
    path: str | Path,
) -> tuple[dict[int, list[TraceEvent]], dict[int, list[MetaSpan]]]:
    """Stream ORION_CUDA_PROFILE=2 JSONL into compute events and meta spans by token_idx."""
    p = Path(path)
    raw_compute: list[dict[str, Any]] = []
    eval_meta: dict[int, list[MetaSpan]] = {}
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            obj = json.loads(s)
            if not isinstance(obj, dict):
                continue
            if obj.get("record_type") == "meta":
                hs = _safe_float(obj.get("host_start_us"), -1.0)
                he = _safe_float(obj.get("host_end_us"), -1.0)
                if hs >= 0.0 and he >= hs:
                    tok = int(obj.get("token_idx", 0) or 0)
                    span = MetaSpan(
                        phase=str(obj.get("phase", "")).strip().lower(),
                        host_start_us=hs,
                        host_end_us=he,
                        split_id=int(obj.get("split_id", -1) if obj.get("split_id") is not None else -1),
                        token_idx=tok,
                    )
                    eval_meta.setdefault(tok, []).append(span)
            else:
                raw_compute.append(obj)

    events = parse_trace_records(raw_compute)
    eval_events: dict[int, list[TraceEvent]] = {}
    for ev in events:
        eval_events.setdefault(ev.token_idx, []).append(ev)
    return eval_events, eval_meta


_MAX_PROMETHEUS_BYTES = 8 * 1024 * 1024


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        if fp is not None:
            try:
                fp.close()
            except Exception:
                pass
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"HTTP redirects are disabled for security (refused redirect to {newurl})",
            headers,
            None,
        )


def parse_prometheus_metrics(src: str | Path) -> MetricsSnapshot:
    """Parse Prometheus metrics text from a file path, raw text, or http(s):// URL."""
    s_src = str(src)
    looks_like_url = (
        "\n" not in s_src
        and "\r" not in s_src
        and not s_src.lstrip().startswith("#")
        and bool(re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", s_src.strip()))
    )
    if looks_like_url:
        scheme, host, port, base_path = _parse_endpoint(s_src)
        safe_url = f"{scheme}://{host}:{port}{base_path}"
        opener = urllib.request.build_opener(_NoRedirectHandler())
        req = urllib.request.Request(safe_url, headers={"Accept": "text/plain"})
        with opener.open(req, timeout=5.0) as resp:
            raw = resp.read(_MAX_PROMETHEUS_BYTES + 1)
        if len(raw) > _MAX_PROMETHEUS_BYTES:
            raise ValueError(f"Prometheus metrics response exceeded {_MAX_PROMETHEUS_BYTES} bytes limit")
        text = raw.decode("utf-8", errors="replace")
    else:
        p = Path(s_src)
        text = p.read_text(encoding="utf-8", errors="replace") if p.exists() else s_src

    snap = MetricsSnapshot()
    key_map = {
        "llamacpp:prompt_tokens_total": "prompt_tokens_total",
        "llamacpp:prompt_tokens_cached_total": "prompt_tokens_cached_total",
        "llamacpp:prompt_seconds_total": "prompt_seconds_total",
        "llamacpp:tokens_predicted_total": "tokens_predicted_total",
        "llamacpp:tokens_predicted_seconds_total": "tokens_predicted_seconds_total",
        "llamacpp:n_decode_total": "n_decode_total",
        "llamacpp:spec_decode_num_draft_tokens_total": "spec_draft_tokens_total",
        "llamacpp:spec_decode_num_accepted_tokens_total": "spec_accepted_tokens_total",
        "llamacpp:spec_decode_num_drafts_total": "spec_drafts_total",
        "llamacpp:requests_deferred": "requests_deferred",
        "llamacpp:n_busy_slots_per_decode": "n_busy_slots_per_decode",
    }
    for line in text.splitlines():
        st = line.strip()
        if not st or st.startswith("#"):
            continue
        m = _RE_PROM_LINE.match(st)
        if not m:
            continue
        metric, labels, raw_val = m.group(1), m.group(2) or "", m.group(3)
        val = _safe_float(raw_val, 0.0)
        if metric in key_map:
            setattr(snap, key_map[metric], val)
        elif metric == "llamacpp:spec_decode_num_accepted_tokens_per_pos_total":
            pm = re.search(r'position="(\d+)"', labels)
            if pm:
                snap.accepted_per_pos[int(pm.group(1))] = val
    return snap


def parse_moe_cache_log(path: str | Path) -> MoeCacheDiag:
    """Parse llama_moe_cache::impl::log_stats() and W4 admission guard lines."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    diag = MoeCacheDiag()
    for m in _RE_W4_CFG.finditer(text):
        diag.w4_guard_enabled = m.group(1).lower() == "enabled"
        diag.w4_admit_margin = _safe_float(m.group(2), 1.0)
        diag.w4_ghost_margin = _safe_float(m.group(3), 0.5)
        diag.w4_reset_mult = int(m.group(4))
    for m in _RE_MOE_STATS.finditer(text):
        bucket = re.sub(r"\s+", " ", m.group(1).strip().lower())
        hits, misses = int(m.group(2)), int(m.group(3))
        cpu_m, w4_rej = int(m.group(4)), int(m.group(5))
        hr, up = _safe_float(m.group(6), 0.0), _safe_float(m.group(7), 0.0)
        if "<=" in bucket:
            diag.small_hits, diag.small_misses = hits, misses
            diag.small_cpu_misses, diag.small_w4_rejected = cpu_m, w4_rej
            diag.small_hit_rate_pct, diag.small_uploaded_mib = hr, up
        else:
            diag.large_hits, diag.large_misses = hits, misses
            diag.large_hit_rate_pct, diag.large_uploaded_mib = hr, up
    return diag


def parse_host_gap_log(log_text: str | Path) -> dict[str, Any] | None:
    """Parse [ORION_W4_HOST_GAP] telemetry lines into eval-weighted microsecond buckets."""
    if isinstance(log_text, Path):
        text = log_text.read_text(encoding="utf-8", errors="replace")
    else:
        text = str(log_text)

    records: list[dict[str, float]] = []
    for m in _RE_W4_HOST_GAP.finditer(text):
        evals = int(m.group(1))
        if evals <= 0:
            continue
        vals = {
            "evals": float(evals),
            "total_us": max(0.0, _safe_float(m.group(2), 0.0)),
            "smpl_clone_us": max(0.0, _safe_float(m.group(3), 0.0)),
            "verify_us": max(0.0, _safe_float(m.group(4), 0.0)),
            "accept_us": max(0.0, _safe_float(m.group(5), 0.0)),
            "prompt_cpy_us": max(0.0, _safe_float(m.group(6), 0.0)),
            "draft_us": max(0.0, _safe_float(m.group(7), 0.0)),
            "seq_rm_us": max(0.0, _safe_float(m.group(8), 0.0)),
        }
        records.append(vals)

    if not records:
        return None

    total_evals = int(sum(int(r["evals"]) for r in records))
    denom = float(max(1, total_evals))
    avg: dict[str, float] = {}
    for key in ("total_us",) + HOST_GAP_COMPONENT_KEYS:
        avg[key] = sum(r[key] * r["evals"] for r in records) / denom

    comp_sum_us = sum(avg[k] for k in HOST_GAP_COMPONENT_KEYS)
    tot_us = avg["total_us"] if avg["total_us"] > 0.0 else comp_sum_us
    dom_key = max(HOST_GAP_COMPONENT_KEYS, key=lambda k: avg[k])
    pct_of_total = {
        k[:-3]: round(100.0 * avg[k] / max(1e-9, tot_us), 2) if tot_us > 0.0 else 0.0
        for k in HOST_GAP_COMPONENT_KEYS
    }

    return {
        "evals": total_evals,
        "n_records": len(records),
        "total_us": round(tot_us, 3),
        "total_ms": round(tot_us / 1000.0, 4),
        "smpl_clone_us": round(avg["smpl_clone_us"], 3),
        "verify_us": round(avg["verify_us"], 3),
        "accept_us": round(avg["accept_us"], 3),
        "prompt_cpy_us": round(avg["prompt_cpy_us"], 3),
        "draft_us": round(avg["draft_us"], 3),
        "seq_rm_us": round(avg["seq_rm_us"], 3),
        "components_sum_us": round(comp_sum_us, 3),
        "dominant_component": dom_key[:-3],
        "dominant_us": round(avg[dom_key], 3),
        "pct_of_total": pct_of_total,
    }


def decompose_l4_inter_eval_gap(
    l4_inter_eval_gap_us: float,
    host_gap: dict[str, Any],
) -> dict[str, Any]:
    """MECE-exact decomposition of L4_inter_eval_gap using [ORION_W4_HOST_GAP] telemetry."""
    gap_us = max(0.0, float(l4_inter_eval_gap_us))
    raw_comp_us = {k[:-3]: max(0.0, float(host_gap.get(k, 0.0) or 0.0)) for k in HOST_GAP_COMPONENT_KEYS}
    raw_sum_us = sum(raw_comp_us.values())

    if raw_sum_us <= 0.0:
        scale_factor = 1.0
        scaled_to_fit = False
        attr_us = {name: 0.0 for name in raw_comp_us}
        attr_us["other_unattributed"] = gap_us
        coverage_pct = 0.0
    elif raw_sum_us <= gap_us:
        scale_factor = 1.0
        scaled_to_fit = False
        attr_us = dict(raw_comp_us)
        attr_us["other_unattributed"] = max(0.0, gap_us - raw_sum_us)
        coverage_pct = 100.0 * raw_sum_us / max(1e-9, gap_us)
    else:
        scale_factor = gap_us / raw_sum_us if gap_us > 0.0 else 0.0
        scaled_to_fit = True
        attr_us = {name: val * scale_factor for name, val in raw_comp_us.items()}
        attr_us["other_unattributed"] = 0.0
        coverage_pct = 100.0 if gap_us > 0.0 else 0.0

    conservation_err_us = abs(sum(attr_us.values()) - gap_us)
    dom_comp = max(raw_comp_us.items(), key=lambda kv: kv[1])[0]
    return {
        "l4_inter_eval_gap_ms": round(gap_us / 1000.0, 4),
        "host_gap_raw_total_ms": round(raw_sum_us / 1000.0, 4),
        "evals": int(host_gap.get("evals", 0)),
        "n_records": int(host_gap.get("n_records", 1)),
        "scaled_to_fit": scaled_to_fit,
        "scale_factor": round(scale_factor, 4),
        "coverage_pct": round(coverage_pct, 2),
        "dominant_component": dom_comp,
        "raw_us": {name: round(val, 3) for name, val in raw_comp_us.items()},
        "attributed_ms_per_eval": {name: round(val / 1000.0, 4) for name, val in attr_us.items()},
        "pct_of_inter_eval_gap": {
            name: round(100.0 * val / max(1e-9, gap_us), 2) if gap_us > 0.0 else 0.0
            for name, val in attr_us.items()
        },
        "conservation_err_us": conservation_err_us,
    }


def parse_mct1_trace(path: str | Path) -> dict[str, Any]:
    """Parse binary MCT1 trace emitted by llama-moe-cache.cpp:1122-1158."""
    data = Path(path).read_bytes()
    if len(data) < 16 or data[:4] != b"MCT1":
        raise ValueError("Invalid MCT1 trace magic or truncated header")
    off = 4
    n_layer, n_expert_used, n_group = struct.unpack_from("<III", data, off)
    off += 12
    groups: list[dict[str, Any]] = []
    expert_bytes_list: list[int] = []
    total_distinct = 0
    for _ in range(n_group):
        dev_id, n_exp, g_nl = struct.unpack_from("<III", data, off)
        off += 12
        g_layers = list(struct.unpack_from(f"<{g_nl}I", data, off))
        off += 4 * g_nl
        split_v, split_sum = struct.unpack_from("<dd", data, off)
        off += 16
        g_host_b, d_host_b, align_b = struct.unpack_from("<QQQ", data, off)
        off += 24
        (n_tensors,) = struct.unpack_from("<I", data, off)
        off += 4
        t_bytes = list(struct.unpack_from(f"<{n_tensors}Q", data, off))
        off += 8 * n_tensors
        exp_b = sum(t_bytes)
        if exp_b > 0:
            expert_bytes_list.append(exp_b)
        total_distinct += int(n_exp) * max(1, int(g_nl))
        groups.append({
            "device": dev_id,
            "n_expert": n_exp,
            "n_layers": g_nl,
            "layers": g_layers,
            "split": split_v,
            "split_sum": split_sum,
            "group_host_bytes": g_host_b,
            "device_host_bytes": d_host_b,
            "alignment": align_b,
            "expert_bytes": exp_b,
        })

    trace: list[tuple[int, int]] = []
    while off + 12 <= len(data):
        il, _n_used, n_ids = struct.unpack_from("<iii", data, off)
        off += 12
        if n_ids < 0 or off + 4 * n_ids > len(data):
            break
        ids = struct.unpack_from(f"<{n_ids}i", data, off)
        off += 4 * n_ids
        for eid in ids:
            if eid >= 0:
                trace.append((int(il), int(eid)))

    mean_exp_mib = (
        (sum(expert_bytes_list) / float(len(expert_bytes_list))) / (1024.0 * 1024.0)
        if expert_bytes_list
        else None
    )
    distinct_observed = len(set(trace))
    return {
        "n_layer": int(n_layer),
        "n_expert_used": int(n_expert_used),
        "n_group": int(n_group),
        "groups": groups,
        "total_distinct_experts": max(total_distinct, distinct_observed),
        "mean_expert_mib": round(mean_exp_mib, 4) if mean_exp_mib is not None else None,
        "trace": trace,
    }


def _parse_proc_stat_total_and_steal(proc_stat_text: str) -> tuple[int, int] | None:
    """Parse aggregate (total_ticks, steal_ticks) from the `/proc/stat` `cpu ` line."""
    stl = parse_proc_stat_steal_ticks(proc_stat_text)
    if stl is None:
        return None
    for line in proc_stat_text.splitlines():
        if line.startswith("cpu "):
            parts = line.split()
            if len(parts) <= 8:
                return None
            try:
                tot = sum(int(tok) for tok in parts[1:])
            except ValueError:
                return None
            return (tot, int(stl))
    return None


def sample_live_host_health() -> dict[str, Any]:
    """Optional opt-in live host hygiene probe (ONLY called when --live-health is passed)."""
    snap: dict[str, Any] = {}
    try:
        status = Path("/proc/self/status").read_text(encoding="utf-8", errors="replace")
        m = re.search(r"^VmSwap:\s+(\d+)\s+kB", status, re.M)
        if m:
            snap["vm_swap_kb"] = int(m.group(1))
    except OSError:
        pass
    try:
        meminfo = Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace")
        st_m = re.search(r"^SwapTotal:\s+(\d+)\s+kB", meminfo, re.M)
        sf_m = re.search(r"^SwapFree:\s+(\d+)\s+kB", meminfo, re.M)
        if st_m and sf_m:
            snap["swap_used_mib"] = round(max(0, int(st_m.group(1)) - int(sf_m.group(1))) / 1024.0, 2)
    except OSError:
        pass
    try:
        st_text = Path("/proc/stat").read_text(encoding="utf-8", errors="replace")
        parsed_stat = _parse_proc_stat_total_and_steal(st_text)
        if parsed_stat is not None:
            tot, stl = parsed_stat
            snap["steal_pct"] = round(100.0 * stl / float(max(1, tot)), 3)
    except (OSError, ValueError):
        pass
    try:
        nodes = [p for p in Path("/sys/devices/system/node").glob("node[0-9]*") if p.is_dir()]
        snap["numa_nodes"] = max(1, len(nodes))
    except OSError:
        pass
    nvml = NvmlSidecar(0)
    if nvml.open():
        try:
            s = nvml.sample()
            if s.get("clocks_event_reasons") is not None:
                snap["nvml_reason_samples"] = [int(s["clocks_event_reasons"])]
            if s.get("gpu_clock_sm_mhz") is not None:
                snap["gpu_clock_sm_mhz"] = float(s["gpu_clock_sm_mhz"])
            if s.get("gpu_power_w") is not None:
                snap["gpu_power_w"] = float(s["gpu_power_w"])
            if s.get("mem_free_mib") is not None:
                snap["gpu_vram_free_mib"] = float(s["mem_free_mib"])
        finally:
            nvml.close()
    return snap


# ---------------------------------------------------------------------------
# 2. Eval Classification & Per-Eval MECE Decomposition
# ---------------------------------------------------------------------------


def _classify_evals(
    eval_events: dict[int, list[TraceEvent]],
) -> dict[int, dict[str, Any]]:
    meta_by_tok: dict[int, dict[str, Any]] = {}
    max_layers = 0
    for tok, evs in sorted(eval_events.items()):
        if not evs:
            continue
        layers = {e.layer_id for e in evs if e.layer_id >= 0}
        max_layers = max(max_layers, len(layers))
        t_s = min(e.start_us for e in evs)
        t_e = max(e.end_us for e in evs)
        l_gpu_moe = {e.layer_id for e in evs if e.backend == "gpu" and e.op_type == "MUL_MAT_ID" and e.layer_id >= 0}
        has_moe_cpu = any(is_moe_cpu_split(e, l_gpu_moe) for e in evs)
        max_moe_cpu_b = max((e.bytes_read for e in evs if is_moe_cpu_split(e, l_gpu_moe)), default=0)
        has_graph = any(e.op_type == "CUDA_GRAPH_REPLAY" for e in evs)
        has_output_proj = any(
            ("output" in e.op_name.lower() or "lm_head" in e.op_name.lower())
            and e.op_type in ("MUL_MAT", "MUL_MAT_ID")
            for e in evs
        )
        meta_by_tok[tok] = {
            "token_idx": tok,
            "start_us": t_s,
            "end_us": t_e,
            "dur_us": max(0.0, t_e - t_s),
            "n_layers": len(layers),
            "has_moe_cpu": has_moe_cpu,
            "max_moe_cpu_bytes": max_moe_cpu_b,
            "has_output_proj": has_output_proj,
            "opaque_graph": has_graph,
            "batch_size": 1,
            "kind": "target_decode_verify",
        }

    if not meta_by_tok:
        return meta_by_tok

    large_durs = [
        m["dur_us"]
        for m in meta_by_tok.values()
        if max_layers == 0 or m["n_layers"] > 0.35 * max_layers or m["has_moe_cpu"]
    ]
    med_target = statistics.median(large_durs) if large_durs else 0.0
    first_tok = min(meta_by_tok.keys())

    # Pass 1: tag draft evals so non-draft unit batch stride excludes drafter shapes
    prelim_non_draft: list[int] = []
    for tok, info in meta_by_tok.items():
        if (
            max_layers >= 4
            and info["n_layers"] > 0
            and info["n_layers"] <= 0.35 * max_layers
            and not info["has_moe_cpu"]
            and med_target > 0.0
            and info["dur_us"] < 0.35 * med_target
        ):
            info["kind"] = "draft_eval"
        else:
            prelim_non_draft.append(tok)

    unit_sp0 = infer_session_sp0_unit_bytes(eval_events, prelim_non_draft) if prelim_non_draft else 0

    # Pass 2: classify target_prefill vs target_decode_verify (hybrid MoE + dense GPU)
    for tok in prelim_non_draft:
        info = meta_by_tok[tok]
        b_est = infer_eval_batch_size(eval_events[tok], unit_sp0_bytes=unit_sp0)
        info["batch_size"] = b_est
        is_moe_prefill = (
            info["max_moe_cpu_bytes"] > 100 * 1024 * 1024
            and (med_target <= 0.0 or info["dur_us"] > 2.0 * med_target)
        ) or (
            tok == first_tok
            and len(meta_by_tok) >= 3
            and med_target > 0.0
            and info["dur_us"] > 3.0 * med_target
            and info["max_moe_cpu_bytes"] > 100 * 1024 * 1024
        )
        is_dense_prefill = (
            not info["has_moe_cpu"]
            and (
                b_est > 8
                or (
                    max_layers >= 8
                    and info["n_layers"] > 0.35 * max_layers
                    and info["n_layers"] < 0.80 * max_layers
                    and not info["has_output_proj"]
                )
            )
        )
        if is_moe_prefill or is_dense_prefill:
            info["kind"] = "target_prefill"
        else:
            info["kind"] = "target_decode_verify"
    return meta_by_tok


def _compute_hybrid_moe_hit_shares(
    events: Sequence[TraceEvent],
    silicon: SiliconModel,
    moe_log_hit_pct: float | None,
    *,
    batch_size: int = 1,
    n_gpu_launches: int = 0,
) -> tuple[dict[int, float], set[int], set[int], str, set[int], set[int], set[int], dict[tuple[int, int], float]]:
    """Compute GPU hit share h_eff across layers, LoopLM passes, and adjacent split pairs."""
    gpu_mmid_splits: set[int] = {
        ev.split_id
        for ev in events
        if ev.backend == "gpu" and ev.op_type == "MUL_MAT_ID" and ev.split_id >= 0
    }
    layer_has_gpu_moe: set[int] = {
        ev.layer_id
        for ev in events
        if ev.backend == "gpu" and ev.op_type == "MUL_MAT_ID" and ev.layer_id >= 0
    }
    layer_has_zero_skip: set[int] = {
        ev.layer_id
        for ev in events
        if ev.backend == "cpu" and ev.op_type == "CPU_SPLIT_ZERO_SKIP" and ev.layer_id >= 0
    }
    cpu_moe_evs = [ev for ev in events if is_moe_cpu_split(ev, layer_has_gpu_moe, gpu_mmid_splits)]
    layer_has_cpu_moe: set[int] = {ev.layer_id for ev in cpu_moe_evs if ev.layer_id >= 0}

    # Split-adjacent pairing disambiguates LoopLM virtual CPU layer_ids (e.g. 24..47) vs physical GPU layer_ids (6..17)
    dual_gpu_splits: set[int] = {
        ev.split_id - 1
        for ev in cpu_moe_evs
        if ev.split_id >= 0 and (ev.split_id - 1) in gpu_mmid_splits
    }
    dual_cpu_splits: set[int] = {sid + 1 for sid in dual_gpu_splits}
    dual_layers = layer_has_gpu_moe & layer_has_cpu_moe
    if dual_gpu_splits:
        dual_layers = dual_layers | {
            ev.layer_id
            for ev in events
            if ev.backend == "gpu" and ev.op_type == "MUL_MAT_ID" and ev.split_id in dual_gpu_splits and ev.layer_id >= 0
        }

    h_by_layer: dict[int, float] = {}
    h_by_pass: dict[tuple[int, int], float] = {}
    for ev in events:
        if ev.backend == "cpu" and ev.op_type == "CPU_SPLIT_ZERO_SKIP" and ev.layer_id >= 0:
            h_by_layer[ev.layer_id] = 1.0
            h_by_pass[(ev.layer_id, ev.loop_pass_idx)] = 1.0
    for ev in cpu_moe_evs:
        if ev.layer_id >= 0 and ev.split_id not in dual_cpu_splits and ev.layer_id not in dual_layers:
            h_by_layer[ev.layer_id] = 0.0
            h_by_pass[(ev.layer_id, ev.loop_pass_idx)] = 0.0

    source = "none"
    has_dual = bool(dual_gpu_splits or dual_layers)
    if has_dual:
        if moe_log_hit_pct is not None:
            h_val = _clamp(moe_log_hit_pct / 100.0, 0.0, 1.0)
            source = "moe_log"
        else:
            if dual_gpu_splits:
                t_gpu_mmid = sum(
                    ev.duration_us
                    for ev in events
                    if ev.backend == "gpu" and ev.op_type == "MUL_MAT_ID" and ev.split_id in dual_gpu_splits
                )
                t_cpu_moe = sum(ev.duration_us for ev in cpu_moe_evs if ev.split_id in dual_cpu_splits)
            else:
                t_gpu_mmid = sum(
                    ev.duration_us
                    for ev in events
                    if ev.backend == "gpu" and ev.op_type == "MUL_MAT_ID" and ev.layer_id in dual_layers
                )
                t_cpu_moe = sum(ev.duration_us for ev in cpu_moe_evs if ev.layer_id in dual_layers)
            eta_g = gpu_mem_attainment(silicon, batch_size, n_gpu_launches)
            bw_g_ref = max(0.1, silicon.bw_gpu_gbps * eta_g)
            bw_c_ref = (
                silicon.bw_cpu_knee_gbps
                if (silicon.bw_cpu_knee_gbps is not None and silicon.bw_cpu_knee_gbps > 0.1 and len(cpu_moe_evs) >= 2)
                else max(0.1, silicon.bw_cpu_gbps)
            )
            w_gpu = t_gpu_mmid * bw_g_ref
            w_cpu = t_cpu_moe * bw_c_ref
            h_val = _clamp(w_gpu / max(1e-9, w_gpu + w_cpu), 0.0, 1.0)
            source = "bandwidth_ratio_estimate"
        for lid in dual_layers:
            h_by_layer[lid] = h_val
        for ev in events:
            if (ev.backend == "gpu" and ev.op_type == "MUL_MAT_ID" and (ev.split_id in dual_gpu_splits or ev.layer_id in dual_layers)) or (
                ev in cpu_moe_evs and (ev.split_id in dual_cpu_splits or ev.layer_id in dual_layers)
            ):
                if ev.layer_id >= 0:
                    h_by_pass[(ev.layer_id, ev.loop_pass_idx)] = h_val
    elif layer_has_zero_skip:
        source = "zero_skip_exact"
    elif cpu_moe_evs:
        source = "uncached_cpu_moe"

    return (
        h_by_layer,
        layer_has_gpu_moe,
        dual_layers,
        source,
        gpu_mmid_splits,
        dual_gpu_splits,
        dual_cpu_splits,
        h_by_pass,
    )


def _effective_op_bytes_read(
    ev: TraceEvent,
    h_by_layer: dict[int, float],
    layer_has_gpu_moe: set[int],
    dual_layers: set[int],
    *,
    gpu_mmid_splits: set[int] | None = None,
    dual_gpu_splits: set[int] | None = None,
    dual_cpu_splits: set[int] | None = None,
    h_by_pass: dict[tuple[int, int], float] | None = None,
    h_default: float = 0.5,
    batch_size: int = 1,
) -> float:
    if is_sparse_table_op(ev):
        return effective_sparse_op_bytes(ev, batch_size=batch_size)[0]
    in_dual_gpu = bool(dual_gpu_splits and ev.split_id in dual_gpu_splits) or (
        not dual_gpu_splits and ev.layer_id in dual_layers
    )
    in_dual_cpu = bool(dual_cpu_splits and ev.split_id in dual_cpu_splits) or (
        not dual_cpu_splits and ev.layer_id in dual_layers
    )
    h_eff = (
        h_by_pass.get((ev.layer_id, ev.loop_pass_idx), h_by_layer.get(ev.layer_id, h_default))
        if h_by_pass
        else h_by_layer.get(ev.layer_id, h_default)
    )
    if ev.backend == "gpu" and ev.op_type == "MUL_MAT_ID" and in_dual_gpu:
        return float(ev.bytes_read) * h_eff
    if is_moe_cpu_split(ev, layer_has_gpu_moe, gpu_mmid_splits) and in_dual_cpu:
        return float(ev.bytes_read) * (1.0 - h_eff)
    return float(ev.bytes_read)


def decompose_eval_mece(
    events: Sequence[TraceEvent],
    meta: Sequence[MetaSpan],
    silicon: SiliconModel,
    raw_silicon_json: dict[str, Any],
    health: dict[str, Any] | None = None,
    *,
    moe_log_hit_pct: float | None = None,
    batch_size: int = 1,
    expert_count_hint: int | None = None,
    experts_active_hint: int | None = None,
) -> dict[str, Any]:
    """Decompose a single target eval into exact 7 MECE buckets + L1/L2/L3 diagnostics."""
    health = health or {}
    buckets = {k: 0.0 for k in MECE_KEYS}
    sub_buckets = {
        "L3_cpu_miss_excess": 0.0,
        "L3_copy_wgt": 0.0,
        "L3_dma_refill_crit": 0.0,
        "L2_copy_inp_sync": 0.0,
        "L2_launch_ctrl": 0.0,
        "L2_imc_bus_cont": 0.0,
    }
    if not events:
        return {
            "t_eval_us": 0.0,
            "buckets_us": buckets,
            "sub_buckets_us": sub_buckets,
            "mece_err_us": 0.0,
            "bubble_report": analyze_trace(events),
            "crit_ops_diag": [],
            "off_crit_ops": 0,
            "h_by_layer": {},
            "h_by_pass": {},
            "loop_pass_count": 0,
            "batch_size": max(1, int(batch_size)),
            "dual_layers": set(),
            "layer_has_gpu_moe": set(),
            "moe_hit_rate_source": "none",
            "shared_expert_overlap_gain_us": 0.0,
            "shared_expert_serialized_layers": 0,
            "copy_inp_by_split": {},
            "workload_counters": {},
            "opaque_graph": False,
        }

    seg_events = segment_loop_passes(events)
    loop_pass_count = count_loop_passes(seg_events)
    b_est = max(1, int(batch_size))
    n_gpu_launches = sum(1 for ev in seg_events if ev.backend == "gpu")

    t_start = min(ev.start_us for ev in seg_events)
    t_end = max(ev.end_us for ev in seg_events)
    t_eval_us = max(0.0, t_end - t_start)
    rep = analyze_trace(seg_events)
    crit_path, crit_gaps = extract_critical_path(seg_events)
    (
        h_by_layer,
        layer_has_gpu_moe,
        dual_layers,
        moe_hr_src,
        gpu_mmid_splits,
        dual_gpu_splits,
        dual_cpu_splits,
        h_by_pass,
    ) = _compute_hybrid_moe_hit_shares(
        seg_events,
        silicon,
        moe_log_hit_pct,
        batch_size=b_est,
        n_gpu_launches=n_gpu_launches,
    )
    h_dual_default = (
        next((h_by_layer[lid] for lid in dual_layers if lid in h_by_layer), 0.5)
        if dual_layers
        else (next(iter(h_by_pass.values()), 0.5) if h_by_pass else 0.5)
    )

    dma_ivs = _merge_intervals([(ev.start_us, ev.end_us) for ev in seg_events if ev.backend == "dma" and ev.end_us > ev.start_us])
    cpu_ivs = _merge_intervals([(ev.start_us, ev.end_us) for ev in seg_events if ev.backend == "cpu" and ev.end_us > ev.start_us])
    gpu_ivs = _merge_intervals([(ev.start_us, ev.end_us) for ev in seg_events if ev.backend == "gpu" and ev.end_us > ev.start_us])

    wgt_ivs = _merge_intervals([(m.host_start_us, m.host_end_us) for m in meta if m.phase == "copy_wgt" and m.host_end_us > m.host_start_us])
    sync_meta_ivs = _merge_intervals([
        (m.host_start_us, m.host_end_us)
        for m in meta
        if m.phase in ("copy_inp", "prev_sync", "prefetch") and m.host_end_us > m.host_start_us
    ])

    copy_inp_by_split: dict[int, float] = {}
    for m in meta:
        if m.phase == "copy_inp" and m.duration_us > 0.0:
            copy_inp_by_split[m.split_id] = copy_inp_by_split.get(m.split_id, 0.0) + m.duration_us

    # Step A: Critical-path gaps
    b_launch_crit = 0.0
    b_sync_crit = 0.0
    for prev_ev, next_ev, gap_us, _bcls in crit_gaps:
        g_end = next_ev.start_us
        g_start = prev_ev.end_us if prev_ev is not None else t_start
        if g_end <= g_start:
            continue
        # Only attribute copy_wgt / sync meta spans on true split or backend boundaries;
        # host copy_wgt of split i runs asynchronously while split i-1 drains on GPU, so
        # intra-split GPU launch gaps must remain L2_launch_ctrl (not L3_copy_wgt).
        is_intra_split_gap = (
            prev_ev is not None
            and prev_ev.split_id >= 0
            and next_ev.split_id >= 0
            and prev_ev.split_id == next_ev.split_id
            and prev_ev.backend == next_ev.backend
        )
        if is_intra_split_gap:
            dt_wgt = 0.0
            dt_sync_meta = 0.0
        else:
            dt_wgt = _interval_overlap_len(g_start, g_end, wgt_ivs)
            rem_segs = _subtract_intervals([(g_start, g_end)], wgt_ivs)
            dt_sync_meta = sum(_interval_overlap_len(s, e, sync_meta_ivs) for s, e in rem_segs)
        dt_wgt = min(gap_us, dt_wgt)
        dt_sync_meta = min(max(0.0, gap_us - dt_wgt), dt_sync_meta)
        dt_rem = max(0.0, gap_us - dt_wgt - dt_sync_meta)

        if dt_wgt > 0.0:
            buckets["L3_moe_miss_refill"] += dt_wgt
            sub_buckets["L3_copy_wgt"] += dt_wgt
        if dt_sync_meta > 0.0:
            buckets["L2_dag_sync_imc"] += dt_sync_meta
            sub_buckets["L2_copy_inp_sync"] += dt_sync_meta
            b_sync_crit += dt_sync_meta
        if dt_rem > 0.0:
            cls_rem = _classify_gap(prev_ev, next_ev, dt_rem)
            if cls_rem == "B_sync":
                buckets["L2_dag_sync_imc"] += dt_rem
                sub_buckets["L2_copy_inp_sync"] += dt_rem
                b_sync_crit += dt_rem
            elif cls_rem == "B_launch":
                buckets["L2_dag_sync_imc"] += dt_rem
                sub_buckets["L2_launch_ctrl"] += dt_rem
                b_launch_crit += dt_rem
            elif cls_rem == "B_bus_cont":
                buckets["L2_dag_sync_imc"] += dt_rem
                sub_buckets["L2_imc_bus_cont"] += dt_rem
            elif cls_rem == "B_mem_hyst":
                buckets["L3_moe_miss_refill"] += dt_rem
            elif cls_rem == "B_mispredict":
                buckets["L4_control_draft_gap"] += dt_rem
            elif cls_rem == "B_thermal":
                buckets["L0_throttle_tax"] += dt_rem
            else:
                buckets["unattributed_dead"] += dt_rem

    # Layer-0 clock retention + L2 cache details
    der = raw_silicon_json.get("derived") or {}
    gmem = der.get("gpu_mem") or {}
    gdev = raw_silicon_json.get("gpu_device") or {}
    l2_cache_bytes = int(gdev.get("l2_cache_bytes") or 0)
    l2_peak_read_gbps = gmem.get("l2_peak_read_gbps")
    f_cpu_obs = _safe_float(health.get("cpu_freq_mhz"), 0.0)
    f_cpu_nom = _safe_float(health.get("cpu_base_mhz"), 0.0)
    f_gpu_obs = _safe_float(health.get("gpu_clock_sm_mhz"), 0.0)
    f_gpu_nom = _safe_float(health.get("gpu_max_clock_sm_mhz"), 0.0)
    k_cd = _clamp(silicon.k_cpu_dma, 0.1, 1.0)
    bw_cpu_roof = (
        min(silicon.bw_cpu_gbps, silicon.bw_cpu_knee_gbps)
        if (silicon.bw_cpu_knee_gbps is not None and silicon.bw_cpu_knee_gbps > 0.1 and health.get("loaded_latency_saturated"))
        else silicon.bw_cpu_gbps
    )

    def _clock_ret(backend: str, ev: TraceEvent) -> tuple[float, float]:
        if backend == "cpu":
            if f_cpu_obs > 0.0 and f_cpu_nom > 0.0:
                return (min(f_cpu_obs, f_cpu_nom), f_cpu_nom)
            if silicon.shared_tdp_detected and _interval_overlap_len(ev.start_us, ev.end_us, gpu_ivs) > 0.0:
                return (_clamp(silicon.cpu_clock_ret_both, 0.2, 1.0), 1.0)
            return (1.0, 1.0)
        if f_gpu_obs > 0.0 and f_gpu_nom > 0.0:
            return (min(f_gpu_obs, f_gpu_nom), f_gpu_nom)
        if silicon.shared_tdp_detected and _interval_overlap_len(ev.start_us, ev.end_us, cpu_ivs) > 0.0:
            return (_clamp(silicon.gpu_clock_ret_both, 0.2, 1.0), 1.0)
        return (1.0, 1.0)

    # Step B: Critical-path ops
    crit_ops_diag: list[dict[str, Any]] = []
    for ev in crit_path:
        t_obs = ev.duration_us
        if t_obs <= 0.0:
            continue
        if ev.backend == "dma":
            buckets["L3_moe_miss_refill"] += t_obs
            sub_buckets["L3_dma_refill_crit"] += t_obs
            continue
        if ev.backend == "cpu" and ev.op_type == "CPU_SPLIT_ZERO_SKIP":
            buckets["L2_dag_sync_imc"] += t_obs
            sub_buckets["L2_copy_inp_sync"] += t_obs
            continue

        eff_br = _effective_op_bytes_read(
            ev,
            h_by_layer,
            layer_has_gpu_moe,
            dual_layers,
            gpu_mmid_splits=gpu_mmid_splits,
            dual_gpu_splits=dual_gpu_splits,
            dual_cpu_splits=dual_cpu_splits,
            h_by_pass=h_by_pass,
            h_default=h_dual_default,
            batch_size=b_est,
        )
        eff_bw = effective_sparse_op_bytes(ev, batch_size=b_est)[1] if is_sparse_table_op(ev) else float(ev.bytes_written)
        bytes_total = max(0.0, eff_br + eff_bw)

        if is_moe_cpu_split(ev, layer_has_gpu_moe, gpu_mmid_splits) and eff_br > 0.0:
            f_o, f_n = _clock_ret("cpu", ev)
            t_th = _clamp(thermal_penalty_us(t_obs, f_o, f_n), 0.0, t_obs)
            t_rem1 = t_obs - t_th
            t_dma_ovl = _interval_overlap_len(ev.start_us, ev.end_us, dma_ivs)
            t_imc = min(t_dma_ovl * (1.0 - k_cd), t_rem1 * (1.0 - k_cd)) if t_dma_ovl > 0.0 else 0.0
            t_uncont = t_rem1 - t_imc
            t_gpu_roof = (bytes_total / 1e9) / max(0.1, silicon.bw_gpu_gbps) * 1e6
            t_cpu_roof = (bytes_total / 1e9) / max(0.1, bw_cpu_roof) * 1e6
            t_floor = min(t_uncont, t_gpu_roof)
            t_l3_miss = max(0.0, min(t_uncont, t_cpu_roof) - t_floor)
            t_l1_gap = max(0.0, t_uncont - max(t_cpu_roof, t_floor))

            buckets["L0_throttle_tax"] += t_th
            buckets["L2_dag_sync_imc"] += t_imc
            sub_buckets["L2_imc_bus_cont"] += t_imc
            buckets["L0_silicon_floor"] += t_floor
            buckets["L3_moe_miss_refill"] += t_l3_miss
            sub_buckets["L3_cpu_miss_excess"] += t_l3_miss
            buckets["L1_crit_kernel_gap"] += t_l1_gap
            crit_ops_diag.append({
                "backend": "cpu",
                "op_type": ev.op_type,
                "norm_name": _normalize_op_name(ev.op_name, ev.op_type),
                "obs_us": t_uncont,
                "roof_us": min(t_uncont, t_cpu_roof),
                "l1_gap_us": t_l1_gap,
                "bytes_total": bytes_total,
                "tier_roof_bw_gbps": bw_cpu_roof,
                "knee_bw_gbps": silicon.bw_cpu_knee_gbps,
            })
            continue

        # Case 4: GPU ops and non-MoE CPU ops
        f_o, f_n = _clock_ret(ev.backend, ev)
        t_th = _clamp(thermal_penalty_us(t_obs, f_o, f_n), 0.0, t_obs)
        t_rem = t_obs - t_th
        if ev.backend == "gpu":
            bw_eff = silicon.bw_gpu_gbps
            if l2_cache_bytes > 0 and l2_peak_read_gbps is not None and 0.0 < bytes_total <= 0.5 * l2_cache_bytes:
                bw_eff = max(bw_eff, float(l2_peak_read_gbps))
            if silicon.is_uma and _interval_overlap_len(ev.start_us, ev.end_us, cpu_ivs) > 0.0:
                bw_eff = max(0.1, bw_eff * silicon.k_gpu_cpu)
        else:
            bw_eff = silicon.bw_cpu_gbps
            if silicon.is_uma and _interval_overlap_len(ev.start_us, ev.end_us, gpu_ivs) > 0.0:
                bw_eff = max(0.1, bw_eff * silicon.k_cpu_gpu)

        if bytes_total <= 0.0:
            t_roof = min(t_rem, silicon.g_graph_us if silicon.g_graph_us > 0.0 else 1.0)
        else:
            t_roof = (bytes_total / 1e9) / max(0.1, bw_eff) * 1e6
        t_floor = min(t_rem, t_roof)
        t_l1_gap = max(0.0, t_rem - t_floor)
        buckets["L0_throttle_tax"] += t_th
        buckets["L0_silicon_floor"] += t_floor
        buckets["L1_crit_kernel_gap"] += t_l1_gap
        crit_ops_diag.append({
            "backend": ev.backend,
            "op_type": ev.op_type,
            "norm_name": _normalize_op_name(ev.op_name, ev.op_type),
            "obs_us": t_rem,
            "roof_us": t_roof,
            "l1_gap_us": t_l1_gap,
            "bytes_total": bytes_total,
            "tier_roof_bw_gbps": bw_eff,
            "knee_bw_gbps": silicon.bw_cpu_knee_gbps if ev.backend == "cpu" else None,
        })

    # Shared-Expert || Routed-Expert serialization detector (Section 5.3), keyed by (layer_id, loop_pass_idx)
    shexp_by_pass: dict[tuple[int, int], list[TraceEvent]] = {}
    cpu_moe_by_pass: dict[tuple[int, int], list[TraceEvent]] = {}
    for ev in seg_events:
        if ev.layer_id >= 0 and _is_shared_expert_gpu_op(ev):
            shexp_by_pass.setdefault((ev.layer_id, ev.loop_pass_idx), []).append(ev)
        if ev.layer_id >= 0 and is_moe_cpu_split(ev, layer_has_gpu_moe, gpu_mmid_splits):
            cpu_moe_by_pass.setdefault((ev.layer_id, ev.loop_pass_idx), []).append(ev)

    shexp_gain_us = 0.0
    shexp_ser_layers = 0
    for key_lp, sh_evs in shexp_by_pass.items():
        cm_evs = cpu_moe_by_pass.get(key_lp)
        if not cm_evs:
            continue
        sh_ivs = _merge_intervals([(e.start_us, e.end_us) for e in sh_evs if e.end_us > e.start_us])
        cm_ivs = _merge_intervals([(e.start_us, e.end_us) for e in cm_evs if e.end_us > e.start_us])
        t_sh = sum(e - s for s, e in sh_ivs)
        t_cm = sum(e - s for s, e in cm_ivs)
        if t_sh <= 0.0 or t_cm <= 0.0:
            continue
        ovl = sum(_interval_overlap_len(s, e, cm_ivs) for s, e in sh_ivs)
        if ovl < 0.15 * min(t_sh, t_cm):
            tdp_tax = (
                min(t_sh, t_cm) * max(0.0, 1.0 - min(silicon.cpu_clock_ret_both, silicon.gpu_clock_ret_both))
                if silicon.shared_tdp_detected
                else 0.0
            )
            thm1 = evaluate_overlap_theorem1(
                d_x_us=t_sh,
                d_y_shadow_us=t_cm,
                delta_cont_us=0.0,
                delta_tdp_us=tdp_tax,
                g_async_us=silicon.t_sync_us,
            )
            if thm1["beneficial"]:
                shexp_gain_us += float(thm1["net_gain_us"])
                shexp_ser_layers += 1

    # Workload counters for System Model v3 Gray-Box predict_hybrid_step() (Section 6.1)
    cpu_moe_all = [ev for ev in seg_events if is_moe_cpu_split(ev, layer_has_gpu_moe, gpu_mmid_splits)]
    n_cpu_splits = len(cpu_moe_all)
    has_shexp_ops = bool(shexp_by_pass) or any(
        ev.backend == "gpu"
        and (
            any(k in ev.op_name.lower() for k in ("shexp", "shared_expert"))
            or (ev.op_type == "MUL_MAT" and "ffn_gate" in ev.op_name.lower() and ev.layer_id >= 0 and bool(cpu_moe_all))
        )
        for ev in seg_events
    )
    e_cnt_eff = int(expert_count_hint) if (expert_count_hint is not None and expert_count_hint > 1) else 128
    k_act_eff = int(experts_active_hint) if (experts_active_hint is not None and experts_active_hint > 0) else 8
    dedup_cpu, comp_mult_cpu = cc_logged_bytes_dedup(b_est, expert_count=e_cnt_eff, experts_active=k_act_eff, gamma=0.31)

    gpu_bytes = 0.0
    gpu_weight_bytes = 0.0
    gpu_shadow_bytes = 0.0
    n_small_gpu_ops = 0
    for ev in seg_events:
        if ev.backend != "gpu":
            continue
        if is_sparse_table_op(ev):
            sr, sw = effective_sparse_op_bytes(ev, batch_size=b_est)
            gpu_bytes += sr + sw
            n_small_gpu_ops += 1
            continue
        br = _effective_op_bytes_read(
            ev,
            h_by_layer,
            layer_has_gpu_moe,
            dual_layers,
            gpu_mmid_splits=gpu_mmid_splits,
            dual_gpu_splits=dual_gpu_splits,
            dual_cpu_splits=dual_cpu_splits,
            h_by_pass=h_by_pass,
            h_default=h_dual_default,
            batch_size=b_est,
        )
        bw = float(ev.bytes_written)
        gpu_bytes += br + bw
        if "MUL_MAT" in ev.op_type:
            gpu_weight_bytes += br
        else:
            n_small_gpu_ops += 1
        # Dual-dispatch GPU MoE splits overlap concurrent CPU MoE splits even on
        # architectures without a dense shared expert (has_shexp_ops=False).
        in_dual_gpu_shadow = (
            ev.op_type == "MUL_MAT_ID"
            and (
                (bool(dual_gpu_splits) and ev.split_id in dual_gpu_splits)
                or (not dual_gpu_splits and ev.layer_id in dual_layers)
            )
        )
        if in_dual_gpu_shadow or (
            has_shexp_ops
            and any(
                tok in ev.op_name.lower() for tok in ("shexp", "shared_expert", "ffn_gate", "ffn_up", "ffn_down")
            )
        ):
            gpu_shadow_bytes += br + bw

    cpu_bytes = 0.0
    cpu_compute_bytes = 0.0
    for ev in seg_events:
        if ev.backend != "cpu" or ev.op_type == "CPU_SPLIT_ZERO_SKIP":
            continue
        if is_sparse_table_op(ev):
            sr, sw = effective_sparse_op_bytes(ev, batch_size=b_est)
            cpu_bytes += sr + sw
            continue
        raw_br = _effective_op_bytes_read(
            ev,
            h_by_layer,
            layer_has_gpu_moe,
            dual_layers,
            gpu_mmid_splits=gpu_mmid_splits,
            dual_gpu_splits=dual_gpu_splits,
            dual_cpu_splits=dual_cpu_splits,
            h_by_pass=h_by_pass,
            h_default=h_dual_default,
            batch_size=b_est,
        )
        if is_moe_cpu_split(ev, layer_has_gpu_moe, gpu_mmid_splits):
            cpu_compute_bytes += raw_br * comp_mult_cpu
            cpu_bytes += raw_br * dedup_cpu + float(ev.bytes_written)
        else:
            cpu_bytes += raw_br + float(ev.bytes_written)

    dma_bytes = sum(float(ev.bytes_read) for ev in seg_events if ev.backend == "dma")
    n_dma = sum(1 for ev in seg_events if ev.backend == "dma")
    n_wgt_stages = sum(1 for m in meta if m.phase == "copy_wgt" and m.duration_us > 0.0)
    opaque_graph = any(ev.op_type == "CUDA_GRAPH_REPLAY" for ev in seg_events)
    copy_inp_splits = {m.split_id for m in meta if m.phase == "copy_inp" and m.split_id >= 0}
    n_pcie_xfers = sum(1 for m in meta if m.phase == "copy_inp")
    # Estimate boundary activation bytes entering each split_id from preceding non-sparse split's final op
    last_out_by_split: dict[int, float] = {}
    for ev in seg_events:
        if ev.split_id >= 0 and not is_sparse_table_op(ev):
            last_out_by_split[ev.split_id] = float(ev.bytes_written)
    pcie_act_bytes = sum(
        last_out_by_split.get(sid - 1, 16384.0 * float(b_est)) for sid in copy_inp_splits
    ) if copy_inp_splits else 0.0

    busy_gpu = float(rep.backend_busy_us.get("gpu", 0.0))
    busy_cpu = float(rep.backend_busy_us.get("cpu", 0.0))
    dma_busy = sum(e - s for s, e in dma_ivs)
    dma_cpu_ovl = sum(_interval_overlap_len(s, e, cpu_ivs) for s, e in dma_ivs)
    overlap_gpu_cpu = rep.t_overlap_us > 0.05 * min(busy_gpu, busy_cpu) if (busy_gpu > 0.0 and busy_cpu > 0.0) else False
    defer_dma_after_cpu = (dma_cpu_ovl < 0.15 * dma_busy) if dma_busy > 0.0 else True
    # Deferred mmap host-weight MoE cache refills pass through Jacob-Ng-Wang two-stage copy_wgt bounce
    stage_wgt_replaces_dma = bool(n_wgt_stages > 0 and dma_bytes > 0.0 and defer_dma_after_cpu)
    stage_wgt_bytes = dma_bytes if stage_wgt_replaces_dma else 0.0

    has_dual_gpu_moe_shadow = bool(dual_gpu_splits or dual_layers) and gpu_shadow_bytes > 0.0
    if overlap_gpu_cpu:
        if n_gpu_launches <= 8:
            gpu_overlap_shadow_frac = 1.0
        elif has_shexp_ops or has_dual_gpu_moe_shadow:
            gpu_overlap_shadow_frac = _clamp(gpu_shadow_bytes / max(1.0, gpu_bytes), 0.18, 0.45)
        else:
            gpu_overlap_shadow_frac = 0.08 if b_est > 1 else 0.03
    else:
        gpu_overlap_shadow_frac = 0.0

    mece_err_us = abs(sum(buckets.values()) - t_eval_us)
    return {
        "t_eval_us": t_eval_us,
        "buckets_us": buckets,
        "sub_buckets_us": sub_buckets,
        "mece_err_us": mece_err_us,
        "bubble_report": rep,
        "crit_ops_diag": crit_ops_diag,
        "off_crit_ops": max(0, len(seg_events) - len(crit_path)),
        "h_by_layer": h_by_layer,
        "h_by_pass": h_by_pass,
        "loop_pass_count": loop_pass_count,
        "batch_size": b_est,
        "dual_layers": dual_layers,
        "layer_has_gpu_moe": layer_has_gpu_moe,
        "moe_hit_rate_source": moe_hr_src,
        "shared_expert_overlap_gain_us": shexp_gain_us,
        "shared_expert_serialized_layers": shexp_ser_layers,
        "copy_inp_by_split": copy_inp_by_split,
        "opaque_graph": opaque_graph,
        "b_launch_crit_us": b_launch_crit,
        "b_sync_crit_us": b_sync_crit,
        "dma_total_us": dma_busy,
        "dma_exposed_us": sub_buckets["L3_dma_refill_crit"],
        "workload_counters": {
            "gpu_bytes": gpu_bytes,
            "gpu_weight_bytes": gpu_weight_bytes,
            "cpu_bytes": cpu_bytes,
            "cpu_compute_bytes": cpu_compute_bytes,
            "pcie_act_bytes": pcie_act_bytes,
            "n_pcie_xfers": n_pcie_xfers,
            "dma_upload_bytes": dma_bytes,
            "n_dma_uploads": n_dma,
            "stage_wgt_bytes": stage_wgt_bytes,
            "n_wgt_stages": n_wgt_stages,
            "stage_wgt_replaces_dma": stage_wgt_replaces_dma,
            "n_gpu_launches": n_gpu_launches,
            "n_small_gpu_ops": n_small_gpu_ops,
            "n_cpu_splits": n_cpu_splits,
            "batch_size": b_est,
            "gpu_overlap_shadow_frac": round(gpu_overlap_shadow_frac, 4),
            "use_cuda_graph": opaque_graph,
            "overlap_gpu_cpu": overlap_gpu_cpu,
            "defer_dma_after_cpu": defer_dma_after_cpu,
            "busy_gpu_us": busy_gpu,
            "busy_cpu_us": busy_cpu,
        },
    }


# ---------------------------------------------------------------------------
# 3. Gray-Box Residual & Wilson-Hilferty NIS Anomaly Gate (Section 6)
# ---------------------------------------------------------------------------


def _chi2_crit_per_df(df: int, z: float) -> float:
    d = max(1.0, float(df))
    term = 1.0 - 2.0 / (9.0 * d) + float(z) * math.sqrt(2.0 / (9.0 * d))
    return max(1.0, term ** 3)


def wilson_hilferty_z(nis: float, df: int) -> float:
    """Wilson-Hilferty cube-root normal score z_WH for chi-squared NIS (Bar-Shalom et al.)."""
    d = max(1.0, float(df))
    ratio = max(0.0, float(nis) / d)
    v = 2.0 / (9.0 * d)
    return ((ratio ** (1.0 / 3.0)) - (1.0 - v)) / math.sqrt(v)


def _extract_bw_ci_half(raw_silicon: dict[str, Any]) -> tuple[float, float, float, float]:
    """Return (delta_bw_gpu, delta_bw_cpu, delta_beta_h2d, clock_align_bound_ns)."""
    der = raw_silicon.get("derived") or {}
    p1 = raw_silicon.get("probe1_cpu_imc") or raw_silicon.get("probe1_cpu_dram") or {}
    p2 = raw_silicon.get("probe2_pcie_bus") or raw_silicon.get("probe2_pcie") or {}
    p5 = raw_silicon.get("probe5_gpu_mem_controller") or raw_silicon.get("probe5_gpu_mem") or {}
    gdev = raw_silicon.get("gpu_device") or {}
    l2_bytes = int(gdev.get("l2_cache_bytes") or 0)

    def _half(st: Any) -> float:
        if not isinstance(st, dict):
            return 0.0
        lo, hi = st.get("median_ci_lo"), st.get("median_ci_hi")
        if lo is not None and hi is not None:
            return max(0.0, 0.5 * (float(hi) - float(lo)))
        return 0.0

    d_cpu = 0.0
    for pt in p1.get("stream_scaling") or []:
        if isinstance(pt, dict):
            d_cpu = max(d_cpu, _half(pt.get("read_gbps")))

    d_gpu = 0.0
    gpu_rows = [
        pt for pt in (p5.get("coalesced_bw") or p5.get("bandwidth_sweep") or [])
        if isinstance(pt, dict)
    ]
    if gpu_rows:
        min_offchip = max(1, 4 * l2_bytes) if l2_bytes > 0 else 0
        offchip_rows = [pt for pt in gpu_rows if int(pt.get("size_bytes", 0) or 0) >= min_offchip]
        if not offchip_rows:
            offchip_rows = [max(gpu_rows, key=lambda pt: int(pt.get("size_bytes", 0) or 0))]
        for pt in offchip_rows:
            d_gpu = max(d_gpu, _half(pt.get("read_gbps")))

    d_beta = 0.0
    pinned = (p2.get("pinned") or {}).get("h2d") or []
    if pinned and isinstance(pinned[-1], dict):
        d_beta = _half(pinned[-1].get("gbps"))
    align_ns = _safe_float((der.get("gpu_control") or {}).get("clock_align_bound_ns"), 1000.0)
    return (d_gpu, d_cpu, d_beta, max(100.0, align_ns))


def compute_gray_box_residual(
    eval_diags: Sequence[dict[str, Any]],
    silicon: SiliconModel,
    raw_silicon_json: dict[str, Any],
    *,
    quant_type: str | None = None,
    use_instruction_roofline: bool | None = None,
    layer_dims: Sequence[Any] | None = None,
    apply_tail_wave: bool | None = None,
    free_vram_mib: float | None = None,
    graph_vram_floor_mib: float = 144.0,
    verify_batch_scratch_mib: float = 0.0,
) -> dict[str, Any]:
    """Compare observed steady-state target evals against white-box predict_hybrid_step()."""
    eff_use_ir = (quant_type is not None) if use_instruction_roofline is None else bool(use_instruction_roofline)
    eff_apply_tw = (layer_dims is not None) if apply_tail_wave is None else bool(apply_tail_wave)
    if not eval_diags:
        return {
            "df": 0,
            "mean_t_obs_ms": 0.0,
            "mean_t_hat_ms": 0.0,
            "mean_residual_ms": 0.0,
            "mae_ms": 0.0,
            "median_ape_pct": 0.0,
            "max_ape_pct": 0.0,
            "smape_pct": 0.0,
            "unexplained_pct": 0.0,
            "mean_nis": 0.0,
            "z_wh": 0.0,
            "chi2_95_per_df": _chi2_crit_per_df(1, 1.64485),
            "chi2_99_per_df": _chi2_crit_per_df(1, 2.32635),
            "status": "CALIBRATED",
            "sub_residuals_ms": {"gpu": 0.0, "cpu": 0.0, "ctrl_launch": 0.0, "sync_copy": 0.0},
            "primary_residual_source": "none",
            "anti_aliasing_warning": None,
            "overlap_gpu_cpu_any": False,
            "eta_source": None,
            "quant_type": quant_type,
            "wave_eff_lt": 1.0,
            "tail_wave_applied": False,
            "graph_cliff_active_any": False,
            "mean_skip_low_vram_penalty_ms": 0.0,
            "recommended_mc_trim_mib": 0.0,
        }

    d_gpu_bw, d_cpu_bw, d_beta_bw, align_ns = _extract_bw_ci_half(raw_silicon_json)
    t_walls = [float(d["t_eval_us"]) for d in eval_diags]
    med_wall = statistics.median(t_walls)
    if len(t_walls) >= 3:
        mad = statistics.median(abs(t - med_wall) for t in t_walls)
        sigma_mad = 1.4826 * mad
    else:
        sigma_mad = 0.0
    sigma_align = align_ns / 1000.0
    sigma_meas = max(sigma_mad, sigma_align, 0.02 * med_wall, 1.0)

    t_hats: list[float] = []
    residuals: list[float] = []
    nis_vals: list[float] = []
    sub_gpu_v, sub_cpu_v, sub_ctrl_v, sub_sync_v = [], [], [], []
    ovl_any = False
    eta_sources: set[str] = set()
    wave_effs: list[float] = []
    tw_applied_any = False
    quant_norm_seen: str | None = None
    cliff_active_any = False
    skip_penalties_us: list[float] = []
    max_trim_mib = 0.0

    for d in eval_diags:
        wc = d["workload_counters"]
        ovl = bool(wc["overlap_gpu_cpu"])
        ovl_any = ovl_any or ovl
        stg_bytes = float(wc.get("stage_wgt_bytes", 0.0) or 0.0)
        stg_n = int(wc.get("n_wgt_stages", 0) or 0)
        stg_replaces = bool(wc.get("stage_wgt_replaces_dma", False))
        eff_dma_bytes = 0.0 if (stg_replaces and stg_bytes > 0.0) else wc["dma_upload_bytes"]
        eff_n_dma = 0 if (stg_replaces and stg_bytes > 0.0) else wc["n_dma_uploads"]
        pred = predict_hybrid_step(
            silicon,
            gpu_bytes=wc["gpu_bytes"],
            gpu_weight_bytes=wc.get("gpu_weight_bytes"),
            cpu_bytes=wc["cpu_bytes"],
            cpu_compute_bytes=wc.get("cpu_compute_bytes", 0.0),
            pcie_act_bytes=wc["pcie_act_bytes"],
            n_pcie_xfers=wc["n_pcie_xfers"],
            dma_upload_bytes=eff_dma_bytes,
            n_dma_uploads=eff_n_dma,
            stage_wgt_bytes=stg_bytes,
            n_wgt_stages=stg_n,
            n_gpu_launches=wc["n_gpu_launches"],
            n_small_gpu_ops=wc.get("n_small_gpu_ops", 0),
            n_cpu_splits=wc.get("n_cpu_splits", 0),
            batch_size=wc.get("batch_size", 1),
            gpu_overlap_shadow_frac=wc.get("gpu_overlap_shadow_frac", 1.0),
            use_cuda_graph=wc["use_cuda_graph"],
            overlap_gpu_cpu=ovl,
            defer_dma_after_cpu=wc["defer_dma_after_cpu"],
            quant_type=quant_type,
            use_instruction_roofline=eff_use_ir,
            layer_dims=layer_dims,
            apply_tail_wave=eff_apply_tw,
            free_vram_mib=free_vram_mib,
            graph_vram_floor_mib=float(graph_vram_floor_mib),
            verify_batch_scratch_mib=float(verify_batch_scratch_mib),
        )
        if pred.get("eta_source"):
            eta_sources.add(str(pred["eta_source"]))
        wave_effs.append(float(pred.get("wave_eff_lt", 1.0)))
        tw_applied_any = tw_applied_any or bool(pred.get("tail_wave_applied", False))
        if pred.get("quant_type") is not None:
            quant_norm_seen = str(pred["quant_type"])
        cliff_active_any = cliff_active_any or bool(pred.get("graph_cliff_active", False))
        skip_penalties_us.append(float(pred.get("skip_low_vram_penalty_us", 0.0)))
        max_trim_mib = max(max_trim_mib, float(pred.get("recommended_mc_trim_mib", 0.0)))

        t_hat = float(pred["overlapped_us"] if ovl else pred["serial_us"])
        t_wall = float(d["t_eval_us"])
        r_e = t_wall - t_hat

        dt_gpu = float(pred["t_gpu_us"]) * (d_gpu_bw / max(0.1, silicon.bw_gpu_gbps))
        dt_cpu = float(pred["t_cpu_eff_us"]) * (d_cpu_bw / max(0.1, silicon.bw_cpu_gbps))
        dt_dma = (float(pred["t_dma_us"]) + float(pred.get("t_copy_wgt_us", 0.0))) * (
            d_beta_bw / max(0.1, silicon.beta_h2d_gbps)
        )
        sigma_model = math.sqrt(dt_gpu ** 2 + dt_cpu ** 2 + dt_dma ** 2 + (0.04 * max(1.0, t_hat)) ** 2)
        s_var = max(1e-6, sigma_model ** 2 + sigma_meas ** 2)
        nis_e = (r_e ** 2) / s_var

        t_hats.append(t_hat)
        residuals.append(r_e)
        nis_vals.append(nis_e)
        sb = d["sub_buckets_us"]
        sub_gpu_v.append(wc["busy_gpu_us"] - float(pred["t_gpu_us"]))
        sub_cpu_v.append(wc["busy_cpu_us"] - float(pred["t_cpu_eff_us"]))
        sub_ctrl_v.append(float(d["b_launch_crit_us"]) - float(pred["t_ctrl_us"]))
        sub_sync_v.append(
            (float(sb["L2_copy_inp_sync"]) + float(sb["L3_copy_wgt"]) + float(sb["L3_dma_refill_crit"]))
            - (float(pred["t_pcie_act_us"]) + float(pred["exposed_dma_us"]) + float(pred.get("t_copy_wgt_us", 0.0)))
        )

    n = len(eval_diags)
    mean_obs = sum(t_walls) / float(n)
    mean_hat = sum(t_hats) / float(n)
    mean_r = sum(residuals) / float(n)
    nis_sum = sum(nis_vals)
    mean_nis = nis_sum / float(n)
    z_wh = wilson_hilferty_z(nis_sum, n)
    abs_errs_us = [abs(r) for r in residuals]
    mae_ms = (sum(abs_errs_us) / float(n)) / 1000.0
    ape_pcts = [100.0 * abs(r) / max(1e-6, abs(obs)) for obs, r in zip(t_walls, residuals)]
    median_ape_pct = statistics.median(ape_pcts)
    max_ape_pct = max(ape_pcts)
    smape_pcts = [
        0.0 if (abs(obs) + abs(hat)) <= 1e-12 else 200.0 * abs(r) / (abs(obs) + abs(hat))
        for obs, hat, r in zip(t_walls, t_hats, residuals)
    ]
    smape_pct = sum(smape_pcts) / float(n)
    unexpl_pct = 100.0 * abs(mean_r) / max(1e-6, mean_obs)
    th95 = _chi2_crit_per_df(n, 1.64485)
    th99 = _chi2_crit_per_df(n, 2.32635)

    if (mean_nis > th99 and unexpl_pct > 15.0) or unexpl_pct > 25.0:
        status = "UNMODELED_FAULT"
    elif (mean_nis > th95) or (unexpl_pct > 10.0):
        status = "DRIFT_WARN"
    else:
        status = "CALIBRATED"

    sub_ms = {
        "gpu": round((sum(sub_gpu_v) / float(n)) / 1000.0, 3),
        "cpu": round((sum(sub_cpu_v) / float(n)) / 1000.0, 3),
        "ctrl_launch": round((sum(sub_ctrl_v) / float(n)) / 1000.0, 3),
        "sync_copy": round((sum(sub_sync_v) / float(n)) / 1000.0, 3),
    }
    primary_src = max(sub_ms.items(), key=lambda kv: abs(kv[1]))[0]
    warn_msg = None
    if status != "CALIBRATED":
        warn_msg = (
            f"Unmodeled {primary_src} residual ({sub_ms[primary_src]:+.2f} ms); "
            "do not refit bw_gpu or bw_cpu."
        )

    # ORION_CUDA_PROFILE=2 wraps each non-graph GPU op in 2x cudaEventRecord (~0.89 us/op).
    # Report this purely as diagnostic context (never added to production t_hat) so trace
    # ctrl_launch deltas stay transparent without refitting Layer-0 silicon constants.
    prof2_bracket_us_per_op = 0.89
    prof2_bracket_vals = [
        0.0
        if bool(d["workload_counters"].get("use_cuda_graph"))
        else float(d["workload_counters"].get("n_gpu_launches", 0) or 0) * prof2_bracket_us_per_op
        for d in eval_diags
    ]
    prof2_bracket_est_ms = round((sum(prof2_bracket_vals) / float(n)) / 1000.0, 3)

    return {
        "df": n,
        "mean_t_obs_ms": round(mean_obs / 1000.0, 3),
        "mean_t_hat_ms": round(mean_hat / 1000.0, 3),
        "mean_residual_ms": round(mean_r / 1000.0, 3),
        "mae_ms": round(mae_ms, 3),
        "median_ape_pct": round(median_ape_pct, 2),
        "max_ape_pct": round(max_ape_pct, 2),
        "smape_pct": round(smape_pct, 2),
        "unexplained_pct": round(unexpl_pct, 2),
        "mean_nis": round(mean_nis, 3),
        "z_wh": round(z_wh, 4),
        "chi2_95_per_df": round(th95, 3),
        "chi2_99_per_df": round(th99, 3),
        "status": status,
        "sub_residuals_ms": sub_ms,
        "primary_residual_source": primary_src,
        "anti_aliasing_warning": warn_msg,
        "overlap_gpu_cpu_any": ovl_any,
        "eta_source": (
            sorted(eta_sources)[0]
            if len(eta_sources) == 1
            else (",".join(sorted(eta_sources)) if eta_sources else None)
        ),
        "quant_type": quant_norm_seen or quant_type,
        "wave_eff_lt": round(sum(wave_effs) / float(n), 4),
        "tail_wave_applied": tw_applied_any,
        "graph_cliff_active_any": cliff_active_any,
        "mean_skip_low_vram_penalty_ms": round((sum(skip_penalties_us) / float(n)) / 1000.0, 3),
        "recommended_mc_trim_mib": round(max_trim_mib, 1),
        "prof2_event_bracket_est_ms": prof2_bracket_est_ms,
        "prof2_event_bracket_note": (
            "Diagnostic-only estimate (~0.89 us/op for 2x cudaEventRecord in prof2 stream traces); "
            "excluded from production t_hat."
        ),
        "sub_residuals_note": (
            "Orthogonal per-domain deltas (non-additive under overlap_gpu_cpu=True)"
            if ovl_any
            else "Per-domain deltas"
        ),
    }


# ---------------------------------------------------------------------------
# 4. Layer-0 7-Check Hardware Health Gate (Section 5.5)
# ---------------------------------------------------------------------------


def evaluate_l0_health(
    raw_silicon_json: dict[str, Any],
    health_snap: dict[str, Any] | None,
    trace_duration_s: float,
) -> dict[str, Any]:
    """Evaluate 7 Layer-0 hygiene checks offline (never probes local host unless opted in)."""
    hs = health_snap or {}
    der = raw_silicon_json.get("derived") or {}
    therm = der.get("thermal_coupling") or {}
    pcie = der.get("pcie") or {}
    gmem = der.get("gpu_mem") or {}
    ctrl = der.get("gpu_control") or {}
    ovl = der.get("overlap_tensor") or {}
    hygiene = raw_silicon_json.get("env_hygiene") or raw_silicon_json.get("host_hygiene") or {}
    gdev = raw_silicon_json.get("gpu_device") or {}
    checks: list[dict[str, Any]] = []

    # 1. VmSwap zero invariant
    vm_swap = int(hs.get("vm_swap_kb", 0) or 0)
    swap_used = _safe_float(hs.get("swap_used_mib"), 0.0)
    checks.append({
        "check_id": "vm_swap",
        "status": "FAIL" if vm_swap > 0 else ("WARN" if swap_used > 64.0 else "PASS"),
        "detail": f"VmSwap={vm_swap}kB swap_used={swap_used:.1f}MiB",
    })

    # 2. GPU NVML throttle / violation health
    reason_samples = hs.get("nvml_reason_samples")
    if reason_samples is None and hs.get("clocks_event_reasons") is not None:
        raw_r = hs["clocks_event_reasons"]
        reason_samples = raw_r if isinstance(raw_r, list) else [int(raw_r)]
    therm_viol = hs.get("thermal_violation_ns_delta")
    pwr_viol = hs.get("power_violation_ns_delta")
    sm_clks = hs.get("sm_clocks_mhz") or ()
    nvml_cls: dict[str, Any] | None = None
    if reason_samples is None:
        # Reuse pre-classified Probe 6 sustained-phase summary directly (preserving debounce, CV%, violations)
        both_nvml = (therm.get("phases_nvml") or {}).get("both") or {}
        if not both_nvml:
            p6 = raw_silicon_json.get("probe6_thermal_coupling") or {}
            both_nvml = ((p6.get("phases") or {}).get("both") or {}).get("nvml_throttle") or {}
        if isinstance(both_nvml, dict) and "hard_fault_detected" in both_nvml:
            nvml_cls = dict(both_nvml)
            nvml_cls.setdefault("throttle_bitmask_hex", f"0x{int(nvml_cls.get('throttle_bitmask_debounced', 0)):x}")
            nvml_cls.setdefault("hw_slowdown_debounced", False)
            nvml_cls.setdefault("sw_power_cap_seen", False)
            nvml_cls.setdefault("sm_clock_cv_pct", None)
            if therm_viol is None:
                therm_viol = nvml_cls.get("thermal_violation_ns_delta")
            if pwr_viol is None:
                pwr_viol = nvml_cls.get("power_violation_ns_delta")
        else:
            reason_samples = [int(both_nvml.get("throttle_bitmask_debounced", 0))] if both_nvml else []
    if nvml_cls is None:
        nvml_cls = classify_nvml_throttle_window(
            reason_samples or (),
            sm_clocks_mhz=sm_clks,
            thermal_violation_ns_delta=int(therm_viol) if therm_viol is not None else None,
            power_violation_ns_delta=int(pwr_viol) if pwr_viol is not None else None,
        )
    if nvml_cls["hard_fault_detected"] or (therm_viol is not None and int(therm_viol) > 0):
        nvml_st = "FAIL"
        nvml_lbl = f"HARD_FAULT({nvml_cls['throttle_bitmask_hex']}, viol={therm_viol})"
    elif nvml_cls["hw_slowdown_debounced"] or (
        nvml_cls.get("sm_clock_cv_pct") is not None and float(nvml_cls["sm_clock_cv_pct"]) > 5.0
    ):
        nvml_st = "WARN"
        nvml_lbl = f"HW_SLOWDOWN_OR_JITTER({nvml_cls['throttle_bitmask_hex']})"
    elif nvml_cls["sw_power_cap_seen"]:
        nvml_st = "PASS"
        nvml_lbl = "SW_POWER_CAP_STEADY(0x04_ok)"
    else:
        nvml_st = "PASS"
        nvml_lbl = f"OK({nvml_cls['throttle_bitmask_hex']})"
    checks.append({"check_id": "nvml_throttle", "status": nvml_st, "detail": nvml_lbl, "nvml": nvml_cls})

    # 3. CPU Thermal / RAPL horizon
    shared_tdp = bool(therm.get("shared_tdp_detected", False))
    cpu_ret = _safe_float(therm.get("cpu_clock_retention_under_both"), 1.0)
    rapl = therm.get("rapl_constraints") or {}
    pl1_win = _safe_float(rapl.get("pl1_time_window_s"), 28.0)
    f_cpu_obs = _safe_float(hs.get("cpu_freq_mhz"), 0.0)
    f_cpu_base = _safe_float(hs.get("cpu_base_mhz"), 0.0)
    rapl_warn = (shared_tdp and cpu_ret < 0.94) or (
        trace_duration_s > pl1_win and f_cpu_obs > 0.0 and f_cpu_base > 0.0 and f_cpu_obs < 0.92 * f_cpu_base
    )
    checks.append({
        "check_id": "cpu_thermal_rapl",
        "status": "WARN" if rapl_warn else "PASS",
        "detail": f"shared_tdp={shared_tdp} cpu_ret={cpu_ret:.3f} pl1_win={pl1_win:.1f}s",
    })

    # 4. OS Preemption / vCPU steal
    steal_pct = _safe_float(hs.get("steal_pct"), _safe_float(hygiene.get("steal_pct"), 0.0))
    run_delay_pct = _safe_float(hs.get("run_delay_pct"), 0.0)
    if steal_pct > 5.0 or run_delay_pct > 5.0:
        st_status = "FAIL"
    elif steal_pct > 1.0 or run_delay_pct > 1.0:
        st_status = "WARN"
    else:
        st_status = "PASS"
    checks.append({
        "check_id": "os_steal_preemption",
        "status": st_status,
        "detail": f"steal={steal_pct:.2f}% run_delay={run_delay_pct:.2f}%",
    })

    # 5. PCIe Active Link Speed (ASPM guard using real probe2_pcie_bus.pcie_link + active_window_sampled)
    p2_raw = raw_silicon_json.get("probe2_pcie_bus") or raw_silicon_json.get("probe2_pcie") or {}
    p2_link = p2_raw.get("pcie_link") or p2_raw.get("link") or {}
    wire_eff = pcie.get("wire_efficiency") or {}
    p2_active = bool(p2_link.get("active_window_sampled", False))
    p2_cur = _parse_gt_s(p2_link.get("current_link_speed"))
    if p2_cur is None and p2_link.get("current_link_speed_gts") is not None:
        p2_cur = _safe_float(p2_link.get("current_link_speed_gts"), 0.0) or None
    p2_max = _parse_gt_s(p2_link.get("max_link_speed"))
    if p2_max is None and p2_link.get("max_link_speed_gts") is not None:
        p2_max = _safe_float(p2_link.get("max_link_speed_gts"), 0.0) or None

    hs_cur = hs.get("pcie_current_link_speed_gts")
    hs_max = hs.get("pcie_max_link_speed_gts")
    if hs_cur is not None:
        cur_gts = _safe_float(hs_cur, 0.0)
        max_gts = _safe_float(hs_max, p2_max if p2_max is not None else _safe_float(pcie.get("max_link_speed_gts"), cur_gts))
        aspm_fail = cur_gts > 0.0 and max_gts > 0.0 and cur_gts < 0.9 * max_gts
    elif p2_active and p2_cur is not None:
        cur_gts = float(p2_cur)
        max_gts = float(p2_max) if p2_max is not None else _safe_float(pcie.get("max_link_speed_gts"), cur_gts)
        aspm_fail = cur_gts > 0.0 and max_gts > 0.0 and cur_gts < 0.9 * max_gts
    else:
        # Guard against idle Gen1 2.5 GT/s ASPM trap when not sampled inside an active transfer
        fallback_gts = (
            float(p2_max)
            if p2_max is not None
            else _safe_float(wire_eff.get("link_gt_s"), _safe_float(pcie.get("active_link_speed_gts"), 0.0))
        )
        cur_gts = fallback_gts
        max_gts = _safe_float(pcie.get("max_link_speed_gts"), fallback_gts)
        aspm_fail = cur_gts > 0.0 and max_gts > 0.0 and cur_gts < 0.9 * max_gts
    checks.append({
        "check_id": "pcie_link_aspm",
        "status": "FAIL" if aspm_fail else "PASS",
        "detail": f"link={cur_gts:.1f}/{max_gts:.1f}GT/s" if max_gts > 0.0 else "link=n/a",
    })

    # 6. NUMA / UMA domain integrity
    numa_nodes = int(hs.get("numa_nodes", hygiene.get("numa_nodes", 1)) or 1)
    numa_pinned = bool(hs.get("numa_pinned", numa_nodes <= 1))
    is_uma = bool(gdev.get("integrated", False))
    e_mem = _safe_float(ovl.get("e_mem_cpu_gpu"), 1.0)
    checks.append({
        "check_id": "numa_uma_integrity",
        "status": "WARN" if (numa_nodes > 1 and not numa_pinned) else "PASS",
        "detail": f"numa={numa_nodes} pinned={numa_pinned} uma={is_uma} E_mem={e_mem:.3f}",
    })

    # 7. Probe telemetry sanity
    vram_aliased = bool(gmem.get("vram_aliased_flag", False))
    align_ns = _safe_float(ctrl.get("clock_align_bound_ns"), 0.0)
    checks.append({
        "check_id": "probe_telemetry_sanity",
        "status": "WARN" if (vram_aliased or align_ns > 5000.0) else "PASS",
        "detail": f"vram_aliased={vram_aliased} clock_align={align_ns:.0f}ns",
    })

    statuses = {c["status"] for c in checks}
    overall = "FAIL" if "FAIL" in statuses else ("WARN" if "WARN" in statuses else "PASS")
    return {
        "health_status": overall,
        "critical_failed_checks": [c["check_id"] for c in checks if c["status"] == "FAIL"],
        "checks": checks,
        "summary_tokens": {
            "vm_swap_kb": vm_swap,
            "nvml_label": nvml_lbl,
            "steal_pct": round(steal_pct, 2),
            "pcie_gts": round(cur_gts, 1) if cur_gts > 0.0 else None,
        },
    }


# ---------------------------------------------------------------------------
# 5. Session Orchestrator (Section 4, 5, 7, 8)
# ---------------------------------------------------------------------------


def diagnose_session(
    *,
    silicon_path: str | Path | dict[str, Any],
    trace_path: str | Path,
    metrics_src: str | Path | None = None,
    moe_log_path: str | Path | None = None,
    host_gap_log_path: str | Path | None = None,
    mct1_path: str | Path | None = None,
    health_json_path: str | Path | dict[str, Any] | None = None,
    live_health: bool = False,
    skip_warmup_evals: int = 2,
    eval_kind: str = "auto",
    expert_mib: float = 4.27,
    moe_slots: int = 0,
    top_levers: int = 3,
    expert_count_hint: int | None = None,
    experts_active_hint: int | None = None,
    quant_type: str | None = None,
    use_instruction_roofline: bool | None = None,
    layer_dims: Sequence[Any] | None = None,
    apply_tail_wave: bool | None = None,
    free_vram_mib: float | None = None,
    graph_vram_floor_mib: float = 144.0,
    verify_batch_scratch_mib: float = 0.0,
) -> dict[str, Any]:
    """Run full Top-Down L4 -> L0 MECE Triage + Gray-Box NIS diagnosis."""
    if isinstance(silicon_path, dict):
        raw_silicon = dict(silicon_path)
    else:
        raw_silicon = json.loads(Path(silicon_path).read_text(encoding="utf-8"))
    val_errs = validate_silicon_profile(raw_silicon)
    if val_errs:
        raise ValueError(f"Invalid silicon_profile.json: {'; '.join(val_errs[:3])}")
    if not raw_silicon.get("derived"):
        raw_silicon["derived"] = fit_silicon_parameters(raw_silicon)
    silicon = SiliconModel.from_silicon_json(raw_silicon)

    eval_events, eval_meta = parse_prof2_trace(trace_path)
    if not eval_events:
        raise ValueError("Trace file contains zero compute events")

    metrics = parse_prometheus_metrics(metrics_src) if metrics_src is not None else None
    moe_log = parse_moe_cache_log(moe_log_path) if moe_log_path is not None else None
    host_gap: dict[str, Any] | None = None
    if host_gap_log_path is not None:
        if isinstance(host_gap_log_path, Path):
            host_gap = parse_host_gap_log(host_gap_log_path)
        else:
            raw_hg = str(host_gap_log_path)
            is_file = False
            if "\n" not in raw_hg and len(raw_hg) <= 4096:
                try:
                    is_file = Path(raw_hg).is_file()
                except OSError:
                    is_file = False
            host_gap = parse_host_gap_log(Path(raw_hg) if is_file else raw_hg)
    mct1 = parse_mct1_trace(mct1_path) if mct1_path is not None else None
    if isinstance(health_json_path, dict):
        health_snap = dict(health_json_path)
    elif health_json_path is not None:
        health_snap = json.loads(Path(health_json_path).read_text(encoding="utf-8"))
    elif live_health:
        health_snap = sample_live_host_health()
    else:
        health_snap = {}

    eval_info = _classify_evals(eval_events)
    all_target_toks = [
        tok
        for tok, inf in sorted(eval_info.items())
        if inf["kind"] != "draft_eval"
        and (
            eval_kind in ("auto", "all")
            or (eval_kind == "decode" and inf["kind"] == "target_decode_verify")
            or (eval_kind == "prefill" and inf["kind"] == "target_prefill")
        )
    ]
    if not all_target_toks:
        all_target_toks = sorted(eval_info.keys())

    warnings: list[str] = []
    eff_skip = max(0, int(skip_warmup_evals))
    if len(all_target_toks) <= eff_skip:
        eff_skip = max(0, len(all_target_toks) - 1)
        warnings.append("low_sample_count: clamped skip_warmup_evals to preserve >= 1 target eval")

    sel_target_toks = all_target_toks[eff_skip:]
    sel_t0 = min(eval_info[t]["start_us"] for t in sel_target_toks)
    sel_t1 = max(eval_info[t]["end_us"] for t in sel_target_toks)

    sel_toks = [
        tok
        for tok, inf in sorted(eval_info.items(), key=lambda kv: (kv[1]["start_us"], kv[1]["end_us"]))
        if tok in sel_target_toks
        or (inf["kind"] == "draft_eval" and inf["start_us"] >= sel_t0 - 1e-6 and inf["end_us"] <= sel_t1 + 1e-6)
    ]
    sel_toks.sort(key=lambda t: (eval_info[t]["start_us"], eval_info[t]["end_us"]))
    sel_tok_set = set(sel_toks)
    excluded_eval_ivs = [
        (float(inf["start_us"]), float(inf["end_us"]))
        for tok, inf in eval_info.items()
        if tok not in sel_tok_set and float(inf["end_us"]) > float(inf["start_us"])
    ]
    sel_target_durs = [float(eval_info[t]["dur_us"]) for t in sel_target_toks if float(eval_info[t]["dur_us"]) > 0.0]
    med_sel_dur_us = statistics.median(sel_target_durs) if sel_target_durs else 0.0
    decode_idle_cut_us = max(200_000.0, 5.0 * med_sel_dur_us)

    s_0 = eval_info[sel_toks[0]]["start_us"]
    raw_span_us = max(0.0, max(eval_info[t]["end_us"] for t in sel_toks) - s_0)

    # Outer session overlap-safe partition (Section 4.1)
    session_buckets = {k: 0.0 for k in MECE_KEYS}
    session_sub = {
        "L4_inter_eval_gap": 0.0,
        "L4_traced_draft": 0.0,
        "L3_cpu_miss_excess": 0.0,
        "L3_copy_wgt": 0.0,
        "L3_dma_refill_crit": 0.0,
        "L2_copy_inp_sync": 0.0,
        "L2_launch_ctrl": 0.0,
        "L2_imc_bus_cont": 0.0,
    }
    hi = s_0
    excluded_span_us = 0.0
    inter_eval_overlap_us = 0.0
    target_diags: list[dict[str, Any]] = []
    draft_durs_us: list[float] = []
    moe_hit_pct = moe_log.small_hit_rate_pct if (moe_log and moe_log.small_hit_rate_pct is not None) else None
    moe_hr_sources: set[str] = set()
    copy_inp_split_tot: dict[int, float] = {}
    opaque_graph_count = 0

    all_non_draft_toks = [tok for tok, inf in sorted(eval_info.items()) if inf["kind"] != "draft_eval"]
    unit_sp0_bytes = infer_session_sp0_unit_bytes(eval_events, all_non_draft_toks)

    for tok in sel_toks:
        inf = eval_info[tok]
        s_j, f_j = float(inf["start_us"]), float(inf["end_us"])
        if s_j > hi:
            gap_j = s_j - hi
            has_excluded_between = any(es < s_j - 1e-6 and ee > hi + 1e-6 for es, ee in excluded_eval_ivs)
            is_decode_idle_pause = (eval_kind == "decode" and gap_j > decode_idle_cut_us)
            if has_excluded_between or is_decode_idle_pause:
                excluded_span_us += gap_j
            else:
                session_buckets["L4_control_draft_gap"] += gap_j
                session_sub["L4_inter_eval_gap"] += gap_j
            hi = s_j
        ovl_j = max(0.0, min(f_j, hi) - s_j)
        inter_eval_overlap_us += ovl_j
        net_dur_j = max(0.0, f_j - max(s_j, hi))
        hi = max(hi, f_j)
        w_j = net_dur_j / max(1e-9, f_j - s_j) if net_dur_j > 0.0 else 0.0

        if inf["kind"] == "draft_eval":
            draft_durs_us.append(max(0.0, f_j - s_j))
            session_buckets["L4_control_draft_gap"] += net_dur_j
            session_sub["L4_traced_draft"] += net_dur_j
            continue

        ed = decompose_eval_mece(
            eval_events[tok],
            eval_meta.get(tok, ()),
            silicon,
            raw_silicon,
            health_snap,
            moe_log_hit_pct=moe_hit_pct,
            batch_size=infer_eval_batch_size(eval_events[tok], unit_sp0_bytes=unit_sp0_bytes),
            expert_count_hint=expert_count_hint,
            experts_active_hint=experts_active_hint,
        )
        target_diags.append(ed)
        if ed["opaque_graph"]:
            opaque_graph_count += 1
        if ed["moe_hit_rate_source"] != "none":
            moe_hr_sources.add(ed["moe_hit_rate_source"])
        for sid, dus in ed["copy_inp_by_split"].items():
            copy_inp_split_tot[sid] = copy_inp_split_tot.get(sid, 0.0) + dus
        for k in MECE_KEYS:
            session_buckets[k] += ed["buckets_us"][k] * w_j
        for sk in ("L3_cpu_miss_excess", "L3_copy_wgt", "L3_dma_refill_crit", "L2_copy_inp_sync", "L2_launch_ctrl", "L2_imc_bus_cont"):
            session_sub[sk] += ed["sub_buckets_us"][sk] * w_j

    t_total_us = max(0.0, raw_span_us - excluded_span_us)
    mece_err_us = abs(sum(session_buckets.values()) - t_total_us)
    n_tgt = max(1, len(target_diags))
    target_durs_us = [float(d["t_eval_us"]) for d in target_diags]
    mean_tgt_ms = (sum(target_durs_us) / float(n_tgt)) / 1000.0 if target_durs_us else 0.0
    med_tgt_ms = statistics.median(target_durs_us) / 1000.0 if target_durs_us else 0.0
    t_tot_denom = max(1e-9, t_total_us)
    pct_of_total = {k: round(100.0 * session_buckets[k] / t_tot_denom, 2) for k in MECE_KEYS}
    per_eval_ms = {k: round((session_buckets[k] / float(n_tgt)) / 1000.0, 3) for k in MECE_KEYS}
    sub_per_eval_ms = {k: round((v / float(n_tgt)) / 1000.0, 3) for k, v in session_sub.items()}

    host_gap_decomp: dict[str, Any] | None = None
    if host_gap is not None:
        l4_gap_per_eval_us = session_sub["L4_inter_eval_gap"] / float(n_tgt)
        host_gap_decomp = decompose_l4_inter_eval_gap(l4_gap_per_eval_us, host_gap)
        for comp_name, comp_ms in host_gap_decomp["attributed_ms_per_eval"].items():
            sub_per_eval_ms[f"L4_hg_{comp_name}"] = round(float(comp_ms), 4)

    # Gray-Box Residual & NIS (Section 6 + v3.2/v3.4 opt-in roofline/tail-wave/VRAM cliff wiring)
    eff_free_vram = free_vram_mib
    if eff_free_vram is None:
        for fk in ("gpu_vram_free_mib", "mem_free_mib", "free_vram_mib"):
            if health_snap.get(fk) is not None:
                cand_free = _safe_float(health_snap.get(fk), -1.0)
                if cand_free >= 0.0:
                    eff_free_vram = cand_free
                break
    gray_box = compute_gray_box_residual(
        target_diags,
        silicon,
        raw_silicon,
        quant_type=quant_type,
        use_instruction_roofline=bool(use_instruction_roofline),
        layer_dims=layer_dims,
        apply_tail_wave=bool(apply_tail_wave),
        free_vram_mib=eff_free_vram,
        graph_vram_floor_mib=float(graph_vram_floor_mib),
        verify_batch_scratch_mib=float(verify_batch_scratch_mib),
    )

    # Layer-0 Health (Section 5.5)
    l0_health = evaluate_l0_health(raw_silicon, health_snap, t_total_us / 1e6)

    # Layer-4 Diagnostics (Section 5.1)
    l4_wall_pct = 100.0 * session_buckets["L4_control_draft_gap"] / t_tot_denom
    spec_loss_pct: float | None = None
    alpha_hat: float | None = None
    optimal_k: int | None = None
    k_obs: float | None = None
    rho_pfx_obs: float | None = None
    prefill_share_pct: float | None = None
    spec_est_saving_ms = 0.0
    if metrics is not None:
        if metrics.spec_drafts_total > 0.0 and metrics.spec_draft_tokens_total > 0.0:
            d_tot = metrics.spec_draft_tokens_total
            a_tot = metrics.spec_accepted_tokens_total
            n_st = metrics.spec_drafts_total
            k_obs = d_tot / n_st
            a_obs = a_tot / n_st
            e_tau_obs = 1.0 + a_obs
            n_tested = min(d_tot, a_tot + n_st)
            alpha_hat = round(_clamp(a_tot / max(1.0, n_tested), 0.0, 0.9999), 4)
            t_ver_base = max(0.5, mean_tgt_ms)
            t_dr_step = (
                (sum(draft_durs_us) / float(len(draft_durs_us))) / 1000.0 / max(1.0, k_obs)
                if draft_durs_us
                else 0.05 * t_ver_base
            )
            mean_launches = int(round(sum(d["workload_counters"]["n_gpu_launches"] for d in target_diags) / float(n_tgt)))
            has_moe_trace = any(bool(d["layer_has_gpu_moe"] or d["sub_buckets_us"]["L3_cpu_miss_excess"] > 0.0) for d in target_diags)
            use_moe_spec = (expert_count_hint is not None and expert_count_hint > 1) or has_moe_trace
            eff_e_cnt = int(expert_count_hint) if (expert_count_hint is not None and expert_count_hint > 1) else (256 if has_moe_trace else 0)
            eff_k_act = int(experts_active_hint) if (experts_active_hint is not None and experts_active_hint > 0) else (8 if use_moe_spec else 0)
            v_fn = make_silicon_verify_cost_fn(
                silicon,
                t_verify_base_ms=t_ver_base,
                n_gpu_launches=mean_launches,
                use_cuda_graph=(opaque_graph_count > 0),
                expert_count=eff_e_cnt,
                experts_active=eff_k_act,
                expert_time_share=0.55 if use_moe_spec else 0.0,
            )
            sol = solve_optimal_k(
                t_verify_base_ms=t_ver_base,
                t_draft_step_ms=t_dr_step,
                k_max=max(8, int(round(k_obs)) + 2),
                alpha=alpha_hat,
                t_verify_fn=v_fn,
            )
            tpot_obs_ms = (k_obs * t_dr_step + float(v_fn(max(1, int(round(k_obs)) + 1)))) / max(1.0, e_tau_obs)
            spec_loss_pct = round(max(0.0, 100.0 * (1.0 - sol.tpot_optimal_ms / max(1e-6, tpot_obs_ms))), 2)
            optimal_k = sol.optimal_k
            spec_est_saving_ms = max(0.0, (tpot_obs_ms - sol.tpot_optimal_ms) * e_tau_obs)
        p_tot = metrics.prompt_tokens_total + metrics.prompt_tokens_cached_total
        if p_tot > 0.0:
            rho_pfx_obs = round(metrics.prompt_tokens_cached_total / p_tot, 4)
        s_tot = metrics.prompt_seconds_total + metrics.tokens_predicted_seconds_total
        if s_tot > 0.0:
            prefill_share_pct = round(100.0 * metrics.prompt_seconds_total / s_tot, 2)

    # Layer-3 Diagnostics (Section 5.2)
    l3_wall_pct = 100.0 * session_buckets["L3_moe_miss_refill"] / t_tot_denom
    copy_wgt_pct = 100.0 * session_sub["L3_copy_wgt"] / t_tot_denom
    dma_refill_pct = 100.0 * session_sub["L3_dma_refill_crit"] / t_tot_denom
    tot_dma_us = sum(float(d["dma_total_us"]) for d in target_diags)
    exp_dma_us = sum(float(d["dma_exposed_us"]) for d in target_diags)
    async_hide = _clamp(1.0 - exp_dma_us / tot_dma_us, 0.0, 0.98) if tot_dma_us > 0.0 else 0.0
    eff_exp_mib = float(mct1["mean_expert_mib"]) if (mct1 and mct1.get("mean_expert_mib")) else float(expert_mib)
    rmin = compute_r_min(
        expert_mib=eff_exp_mib,
        bw_cpu_gbps=silicon.bw_cpu_gbps,
        bw_gpu_gbps=silicon.bw_gpu_gbps,
        alpha_us=silicon.alpha_us,
        beta_h2d_gbps=silicon.beta_h2d_gbps,
        k_cpu_dma=silicon.k_cpu_dma,
        k_dma_cpu=silicon.k_dma_cpu,
        async_hide_frac=async_hide,
        bw_cpu_knee_gbps=silicon.bw_cpu_knee_gbps,
    )
    w4_disabled_high_up = bool(
        moe_log is not None
        and moe_log.w4_guard_enabled is False
        and (moe_log.small_uploaded_mib / float(n_tgt)) > 10.0
    )
    mrc_gap_pct: float | None = None
    mct1_replay: dict[str, Any] | None = None
    if mct1 is not None and mct1["trace"]:
        slots = int(moe_slots) if moe_slots > 0 else max(8, int(round(0.25 * max(8, mct1["total_distinct_experts"]))))
        rep_lru = replay_moe_trace(mct1["trace"], capacity_slots=slots, policy="lru", r_min_result=rmin)
        rep_cus = replay_moe_trace(mct1["trace"], capacity_slots=slots, policy="cusum_guard", r_min_result=rmin)
        mrc_gap_pct = round(max(0.0, 100.0 * (rep_cus["hit_rate"] - rep_lru["hit_rate"])), 2)
        mct1_replay = {
            "capacity_slots": slots,
            "lru_hit_rate": rep_lru["hit_rate"],
            "cusum_hit_rate": rep_cus["hit_rate"],
            "phase_shifts_detected": rep_cus["phase_shifts_detected"],
            "net_saved_ms": round(rep_cus["net_saved_ms"] - rep_lru["net_saved_ms"], 3),
        }

    # Layer-2 Diagnostics (Section 5.3)
    l2_wall_pct = 100.0 * session_buckets["L2_dag_sync_imc"] / t_tot_denom
    copy_inp_sync_pct = 100.0 * session_sub["L2_copy_inp_sync"] / t_tot_denom
    ovl_headroom_pct = round(
        sum(float(d["bubble_report"].overlap_headroom_pct) for d in target_diags) / float(n_tgt), 2
    )
    shexp_gain_ms = round(
        (sum(float(d["shared_expert_overlap_gain_us"]) for d in target_diags) / float(n_tgt)) / 1000.0, 3
    )
    shexp_ser_layers = max((int(d["shared_expert_serialized_layers"]) for d in target_diags), default=0)
    shexp_gain_pct = (100.0 * shexp_gain_ms / max(1e-6, mean_tgt_ms)) if mean_tgt_ms > 0.0 else 0.0
    top_copy_inp = [
        {"split_id": sid, "ms_per_eval": round((dus / float(n_tgt)) / 1000.0, 3)}
        for sid, dus in sorted(copy_inp_split_tot.items(), key=lambda kv: kv[1], reverse=True)[:5]
    ]
    mean_gpu_ops = sum(d["workload_counters"]["n_gpu_launches"] for d in target_diags) / float(n_tgt)
    delta_graph_ms = 0.0
    if opaque_graph_count == 0 and mean_gpu_ops > 10.0:
        stream_us = loggp_control_us(int(round(mean_gpu_ops)), silicon, use_cuda_graph=False)
        graph_us = loggp_control_us(int(round(mean_gpu_ops)), silicon, use_cuda_graph=True)
        delta_graph_ms = round(max(0.0, min(sub_per_eval_ms["L2_launch_ctrl"], (stream_us - graph_us) / 1000.0)), 3)

    # Layer-1 Diagnostics (Section 5.4, strict zero-slack filter)
    l1_gap_pct = 100.0 * session_buckets["L1_crit_kernel_gap"] / t_tot_denom
    off_crit_tot = sum(int(d["off_crit_ops"]) for d in target_diags)
    op_agg: dict[tuple[str, str, str], dict[str, Any]] = {}
    tot_crit_obs = 0.0
    tot_crit_roof = 0.0
    for d in target_diags:
        for item in d["crit_ops_diag"]:
            key = (item["backend"], item["op_type"], item["norm_name"])
            slot = op_agg.setdefault(key, {
                "backend": item["backend"],
                "op_type": item["op_type"],
                "op_name": item["norm_name"],
                "obs_us": 0.0,
                "roof_us": 0.0,
                "l1_gap_us": 0.0,
                "bytes_total": 0.0,
                "tier_roof_bw_gbps": item["tier_roof_bw_gbps"],
                "knee_bw_gbps": item["knee_bw_gbps"],
            })
            slot["obs_us"] += float(item["obs_us"])
            slot["roof_us"] += float(item["roof_us"])
            slot["l1_gap_us"] += float(item["l1_gap_us"])
            slot["bytes_total"] += float(item["bytes_total"])
            tot_crit_obs += float(item["obs_us"])
            tot_crit_roof += min(float(item["obs_us"]), float(item["roof_us"]))

    mean_crit_att = round(100.0 * tot_crit_roof / max(1e-6, tot_crit_obs), 2) if tot_crit_obs > 0.0 else 100.0
    top_crit_kernels: list[dict[str, Any]] = []
    any_low_eta = False
    for slot in sorted(op_agg.values(), key=lambda x: x["l1_gap_us"], reverse=True):
        obs_s = max(1e-9, slot["obs_us"] * 1e-6)
        eta = _clamp(slot["roof_us"] / max(1e-6, slot["obs_us"]), 0.0, 1.0)
        if eta < 0.75 and slot["l1_gap_us"] > 50.0:
            any_low_eta = True
        ach_bw = (slot["bytes_total"] / 1e9) / obs_s
        if eta < 0.75 and len(top_crit_kernels) < 5:
            drill = (
                "perf stat -e cycles,instructions,LLC-load-misses,L1-dcache-load-misses"
                if slot["backend"] == "cpu"
                else "ncu --set roofline --kernel-name-base demangled"
            )
            top_crit_kernels.append({
                "backend": slot["backend"],
                "op_type": slot["op_type"],
                "op_name": slot["op_name"],
                "total_obs_ms": round(slot["obs_us"] / 1000.0 / float(n_tgt), 3),
                "total_roof_ms": round(slot["roof_us"] / 1000.0 / float(n_tgt), 3),
                "l1_gap_ms": round(slot["l1_gap_us"] / 1000.0 / float(n_tgt), 3),
                "attainment_pct": round(100.0 * eta, 2),
                "achieved_bw_gbps": round(ach_bw, 2),
                "tier_roof_bw_gbps": round(float(slot["tier_roof_bw_gbps"]), 2),
                "knee_bw_gbps": round(float(slot["knee_bw_gbps"]), 2) if slot["knee_bw_gbps"] is not None else None,
                "drill_cmd": drill,
            })

    # Top-Down Decision Gate (Section 7.1)
    l0_crit_trig = l0_health["health_status"] == "FAIL"
    l4_trig = (
        l4_wall_pct > 10.0
        or (spec_loss_pct is not None and spec_loss_pct > 10.0)
        or (rho_pfx_obs is not None and prefill_share_pct is not None and rho_pfx_obs < 0.50 and prefill_share_pct > 20.0)
    )
    l3_trig = l3_wall_pct > 15.0 and (
        (mrc_gap_pct is not None and mrc_gap_pct > 5.0)
        or copy_wgt_pct > 5.0
        or dma_refill_pct > 5.0
        or w4_disabled_high_up
        or l3_wall_pct > 25.0
    )
    l2_trig = (
        l2_wall_pct > 10.0
        or ovl_headroom_pct > 15.0
        or copy_inp_sync_pct > 8.0
        or shexp_gain_pct > 5.0
    )
    upper_sum_pct = l4_wall_pct + l3_wall_pct + l2_wall_pct
    l1_suppressed = l0_crit_trig or l4_trig or l3_trig or l2_trig or (upper_sum_pct > 25.0)
    l1_trig = (not l1_suppressed) and (l1_gap_pct > 12.0) and any_low_eta
    l0_therm_trig = (
        not l0_crit_trig
        and not l4_trig
        and not l3_trig
        and not l2_trig
        and not l1_trig
        and mean_crit_att >= 75.0
        and (silicon.shared_tdp_detected or pct_of_total["L0_throttle_tax"] > 5.0)
    )

    active_gates: list[str] = []
    if l0_crit_trig:
        active_gates.append("L0_HEALTH")
    if l4_trig:
        active_gates.append("L4")
    if l3_trig:
        active_gates.append("L3")
    if l2_trig:
        active_gates.append("L2")
    if l1_trig:
        active_gates.append("L1")
    if l0_therm_trig:
        active_gates.append("L0_THERMAL")

    if l0_crit_trig:
        primary_verdict = "L0_HEALTH_CRITICAL"
    elif l4_trig:
        primary_verdict = "L4_CONTROL_BOUND"
    elif l3_trig:
        primary_verdict = "L3_CACHE_WORKING_SET_BOUND"
    elif l2_trig:
        primary_verdict = "L2_DAG_OVERLAP_SYNC_BOUND"
    elif l1_trig:
        primary_verdict = "L1_KERNEL_ROOFLINE_BOUND"
    elif l0_therm_trig:
        primary_verdict = "L0_THERMAL_POWER_BOUND"
    else:
        primary_verdict = "L0_SILICON_SATURATED"

    l1_supp_reason = None
    if l1_suppressed:
        if l0_crit_trig:
            l1_supp_reason = f"L0 health FAIL ({','.join(l0_health['critical_failed_checks'])}); fix host hygiene first."
        else:
            l1_supp_reason = f"L4+L3+L2 overhead is {upper_sum_pct:.1f}% (> 25.0% or upper gate active); fix upper layers before micro-kernels."

    # Deterministic Lever Catalog (Section 7.2)
    raw_levers: list[LeverRecommendation] = []
    t_base = max(1e-3, mean_tgt_ms)

    def _sp(sav: float) -> float:
        return round(t_base / max(1e-3, t_base - min(sav, 0.9 * t_base)), 2)

    if l0_crit_trig:
        sav = max(0.5, per_eval_ms["L0_throttle_tax"])
        raw_levers.append(LeverRecommendation(
            lever_id="l0_fix_swap_or_thermal",
            layer="L0",
            est_saving_ms_per_eval=round(sav, 2),
            est_speedup_x=_sp(sav),
            effort="HW",
            evidence=f"FAIL checks: {','.join(l0_health['critical_failed_checks'])}",
            action="Eliminate VmSwap/thermal/steal/PCIe ASPM downgrade before tuning.",
            title="Fix Layer-0 host hygiene critical fault",
        ))
    if l4_trig:
        if spec_loss_pct is not None and spec_loss_pct > 10.0 and optimal_k is not None:
            sav = max(0.5, spec_est_saving_ms)
            raw_levers.append(LeverRecommendation(
                lever_id="l4_adapt_spec_k",
                layer="L4",
                est_saving_ms_per_eval=round(sav, 2),
                est_speedup_x=_sp(sav),
                effort="CONFIG",
                evidence=f"a={alpha_hat:.2f} K_obs={k_obs:.1f} -> K*={optimal_k} ({spec_loss_pct:.1f}% loss)",
                action=f"--spec-draft-n-max {optimal_k}",
                title=f"Tune speculative depth to K*={optimal_k}",
            ))
        elif l4_wall_pct > 10.0:
            sav = round(0.7 * per_eval_ms["L4_control_draft_gap"], 2)
            l4_evid = f"L4 gap+draft={per_eval_ms['L4_control_draft_gap']:.2f}ms ({l4_wall_pct:.1f}%)"
            l4_act = "Reduce inter-eval sampling/HTTP/draft overhead."
            if host_gap_decomp is not None:
                dom_c = str(host_gap_decomp["dominant_component"])
                dom_ms = float(host_gap_decomp["attributed_ms_per_eval"].get(dom_c, 0.0))
                l4_evid = f"{l4_evid}; hg_dom={dom_c}({dom_ms:.2f}ms)"
                l4_act = f"Target dominant [ORION_W4_HOST_GAP] phase '{dom_c}' (verify ORION_DISABLE_W4_HOST_GAP_OPT=0)."
            raw_levers.append(LeverRecommendation(
                lever_id="l4_reduce_inter_eval_gap",
                layer="L4",
                est_saving_ms_per_eval=sav,
                est_speedup_x=_sp(sav),
                effort="CONFIG",
                evidence=l4_evid,
                action=l4_act,
                title="Reduce L4 inter-eval and draft overhead",
            ))
    if sub_per_eval_ms["L3_copy_wgt"] > 0.5 and (copy_wgt_pct > 5.0 or l3_trig):
        sav = round(0.85 * sub_per_eval_ms["L3_copy_wgt"], 2)
        raw_levers.append(LeverRecommendation(
            lever_id="l3_async_copy_wgt",
            layer="L3",
            est_saving_ms_per_eval=sav,
            est_speedup_x=_sp(sav),
            effort="PATCH",
            evidence=f"copy_wgt={sub_per_eval_ms['L3_copy_wgt']:.2f}ms/ev; R_min={rmin.r_min_eff:.2f} hits",
            action="Defer/pipeline copy_wgt MoE slot sync off critical path.",
            title="Async/eliminate copy_wgt MoE sync",
        ))
    if w4_disabled_high_up or (mrc_gap_pct is not None and mrc_gap_pct > 5.0) or (l3_trig and sub_per_eval_ms["L3_cpu_miss_excess"] > 1.0):
        sav = round(
            max(
                0.35 * sub_per_eval_ms["L3_cpu_miss_excess"],
                (mct1_replay["net_saved_ms"] / float(n_tgt)) if (mct1_replay and mct1_replay["net_saved_ms"] > 0.0) else 0.0,
            ),
            2,
        )
        raw_levers.append(LeverRecommendation(
            lever_id="l3_enable_w4_guard",
            layer="L3",
            est_saving_ms_per_eval=sav,
            est_speedup_x=_sp(sav),
            effort="CONFIG",
            evidence=f"L3 miss={sub_per_eval_ms['L3_cpu_miss_excess']:.2f}ms/ev R_min={rmin.r_min_eff:.2f}",
            action="ORION_DISABLE_W4_MOE_ADMISSION_GUARD=0 + maximize --moe-cache-mib",
            title="Enable W4 admission guard / grow MoE cache",
        ))
    if shexp_gain_ms > 0.5 and (shexp_gain_pct > 5.0 or l2_trig):
        raw_levers.append(LeverRecommendation(
            lever_id="l2_shared_expert_overlap",
            layer="L2",
            est_saving_ms_per_eval=round(shexp_gain_ms, 2),
            est_speedup_x=_sp(shexp_gain_ms),
            effort="PATCH",
            evidence=f"{shexp_ser_layers}L shexp serialized before cpu_moe, Thm1 OK",
            action="Overlap GPU Shared-Expert || CPU Routed MoE split.",
            title="Overlap GPU Shared-Expert || CPU Routed",
        ))
    if sub_per_eval_ms["L2_copy_inp_sync"] > 0.5 and (copy_inp_sync_pct > 8.0 or l2_trig):
        sav = round(0.75 * sub_per_eval_ms["L2_copy_inp_sync"], 2)
        top_sids = ",".join(f"#{x['split_id']}" for x in top_copy_inp[:2]) if top_copy_inp else "splits"
        raw_levers.append(LeverRecommendation(
            lever_id="l2_eliminate_copy_inp",
            layer="L2",
            est_saving_ms_per_eval=sav,
            est_speedup_x=_sp(sav),
            effort="PATCH",
            evidence=f"copy_inp/sync={sub_per_eval_ms['L2_copy_inp_sync']:.2f}ms/ev (top:{top_sids})",
            action="Eliminate synchronous copy_inp split waits / reduce CPU-GPU handoffs.",
            title="Eliminate sync copy_inp split waits",
        ))
    if delta_graph_ms > 0.5 and l2_trig:
        raw_levers.append(LeverRecommendation(
            lever_id="l2_enable_cuda_graphs",
            layer="L2",
            est_saving_ms_per_eval=round(delta_graph_ms, 2),
            est_speedup_x=_sp(delta_graph_ms),
            effort="CONFIG",
            evidence=f"launch={sub_per_eval_ms['L2_launch_ctrl']:.2f}ms/ev ({int(mean_gpu_ops)} ops)",
            action="Enable CUDA Graphs (remove --no-cuda-graph).",
            title="Enable CUDA Graphs for launch bubbles",
        ))
    if sub_per_eval_ms["L2_imc_bus_cont"] > 0.5 and l2_trig:
        sav = round(0.8 * sub_per_eval_ms["L2_imc_bus_cont"], 2)
        raw_levers.append(LeverRecommendation(
            lever_id="l2_defer_dma_off_cpu",
            layer="L2",
            est_saving_ms_per_eval=sav,
            est_speedup_x=_sp(sav),
            effort="PATCH",
            evidence=f"IMC DMA tax={sub_per_eval_ms['L2_imc_bus_cont']:.2f}ms/ev (k_cd={silicon.k_cpu_dma:.3f})",
            action="Defer MoE H2D uploads until after CPU split + S_merge.",
            title="Defer DMA uploads off CPU IMC window",
        ))
    if top_crit_kernels:
        k0 = top_crit_kernels[0]
        sav = round(0.7 * float(k0["l1_gap_ms"]), 2)
        raw_levers.append(LeverRecommendation(
            lever_id="l1_critical_kernel_tma_ncu",
            layer="L1",
            est_saving_ms_per_eval=sav,
            est_speedup_x=_sp(sav),
            effort="KERNEL",
            evidence=f"{k0['op_name']} ({k0['backend']}) eta={k0['attainment_pct']:.1f}%",
            action=k0["drill_cmd"],
            title=f"Optimize zero-slack kernel {k0['op_name']}",
            suppression_reason=l1_supp_reason if l1_suppressed else None,
        ))

    layer_order = {"L0": 0, "L4": 1, "L3": 2, "L2": 3, "L1": 4}
    active_levers: list[LeverRecommendation] = []
    suppressed_levers: list[LeverRecommendation] = []
    for lv in raw_levers:
        if lv.layer == "L1" and l1_suppressed:
            suppressed_levers.append(lv)
        else:
            active_levers.append(lv)
    active_levers.sort(
        key=lambda lv: (
            0 if (lv.layer == "L0" and l0_crit_trig) else 1,
            layer_order.get(lv.layer, 9),
            -lv.est_saving_ms_per_eval,
        )
    )
    top_k = max(1, int(top_levers))

    completeness_notes: list[str] = []
    if metrics is None:
        completeness_notes.append("No --metrics supplied: L4 spec_loss_pct and rho_pfx_obs omitted.")
    if "bandwidth_ratio_estimate" in moe_hr_sources:
        completeness_notes.append("Hybrid MoE hit rate estimated from bandwidth ratio; pass --moe-log for exact hit_rate_obs.")
    if mct1 is None:
        completeness_notes.append("No --mct1 trace supplied: mrc_policy_gap_pct omitted.")
    if host_gap_log_path is not None and host_gap is None:
        completeness_notes.append("host_gap_log_path supplied but contained no [ORION_W4_HOST_GAP] lines.")
    if opaque_graph_count > 0:
        completeness_notes.append(
            "partially_observed (disable CUDA graphs or inspect capture eval for per-op L1 drill-down)"
        )

    return {
        "schema_version": DIAGNOSE_SCHEMA_VERSION,
        "silicon_summary": {
            "profile_id": silicon.profile_id,
            "schema_version": str(raw_silicon.get("schema_version", "1.0.0")),
            "is_uma": silicon.is_uma,
            "bw_gpu_gbps": round(silicon.bw_gpu_gbps, 2),
            "bw_cpu_gbps": round(silicon.bw_cpu_gbps, 2),
            "bw_cpu_knee_20pct_gbps": round(silicon.bw_cpu_knee_gbps, 2) if silicon.bw_cpu_knee_gbps is not None else None,
            "k_cpu_dma": round(silicon.k_cpu_dma, 3),
            "k_dma_cpu": round(silicon.k_dma_cpu, 3),
            "shared_tdp_detected": silicon.shared_tdp_detected,
        },
        "trace_summary": {
            "total_evals_parsed": len(eval_info),
            "warmup_evals_skipped": eff_skip,
            "target_evals_analyzed": len(target_diags),
            "draft_evals_analyzed": len(draft_durs_us),
            "loop_pass_count": max((int(d.get("loop_pass_count", 1)) for d in target_diags), default=1),
            "median_batch_size": int(statistics.median([int(d.get("batch_size", 1)) for d in target_diags])) if target_diags else 1,
            "opaque_cuda_graph_replays": opaque_graph_count,
            "t_total_ms": round(t_total_us / 1000.0, 3),
            "excluded_span_ms": round(excluded_span_us / 1000.0, 3),
            "mean_target_eval_ms": round(mean_tgt_ms, 3),
            "median_target_eval_ms": round(med_tgt_ms, 3),
            "inter_eval_overlap_us": round(inter_eval_overlap_us, 3),
            "warnings": warnings,
            "data_completeness": {
                "has_metrics": metrics is not None,
                "has_moe_log": moe_log is not None,
                "has_host_gap_log": host_gap is not None,
                "has_mct1": mct1 is not None,
                "has_live_health": bool(live_health or health_json_path is not None),
                "moe_hit_rate_source": sorted(moe_hr_sources)[0] if moe_hr_sources else "none",
                "notes": completeness_notes,
            },
        },
        "mece_waterfall": {
            "t_total_us": round(t_total_us, 6),
            "buckets_us": {k: round(session_buckets[k], 6) for k in MECE_KEYS},
            "per_eval_ms": per_eval_ms,
            "pct_of_total": pct_of_total,
            "sub_buckets_ms_per_eval": sub_per_eval_ms,
            "l4_host_gap_decomposition": host_gap_decomp,
            "excluded_inter_segment_ms": round(excluded_span_us / 1000.0, 3),
            "mece_conservation_err_us": mece_err_us,
        },
        "gray_box_residual": gray_box,
        "layers": {
            "L4": {
                "triggered": l4_trig,
                "l4_wall_pct": round(l4_wall_pct, 2),
                "spec_loss_pct": spec_loss_pct,
                "alpha_hat": alpha_hat,
                "k_obs": round(k_obs, 3) if k_obs is not None else None,
                "optimal_k": optimal_k,
                "rho_pfx_obs": rho_pfx_obs,
                "prefill_share_pct": prefill_share_pct,
                "requests_deferred": metrics.requests_deferred if metrics else None,
                "n_busy_slots_per_decode": metrics.n_busy_slots_per_decode if metrics else None,
                "host_gap_telemetry": host_gap,
                "l4_inter_eval_gap_decomposition": host_gap_decomp,
            },
            "L3": {
                "triggered": l3_trig,
                "l3_wall_pct": round(l3_wall_pct, 2),
                "r_min_sync": rmin.r_min_sync,
                "r_min_eff": rmin.r_min_eff,
                "hit_rate_obs_pct": moe_hit_pct,
                "moe_hit_rate_source": sorted(moe_hr_sources)[0] if moe_hr_sources else "none",
                "w4_guard_disabled_on_high_upload": w4_disabled_high_up,
                "mrc_policy_gap_pct": mrc_gap_pct,
                "mct1_replay": mct1_replay,
            },
            "L2": {
                "triggered": l2_trig,
                "l2_wall_pct": round(l2_wall_pct, 2),
                "overlap_headroom_pct": ovl_headroom_pct,
                "shared_expert_overlap_gain_ms": shexp_gain_ms,
                "shared_expert_serialized_layers": shexp_ser_layers,
                "delta_graph_ms": delta_graph_ms,
                "top_copy_inp_splits": top_copy_inp,
            },
            "L1": {
                "triggered": l1_trig,
                "suppressed": l1_suppressed,
                "mean_crit_attainment_pct": mean_crit_att,
                "off_crit_ops_ignored": off_crit_tot,
                "partially_observed": opaque_graph_count > 0,
                "top_crit_kernels": top_crit_kernels if not l1_suppressed else [],
                "suppressed_crit_kernels": top_crit_kernels if l1_suppressed else [],
            },
            "L0": l0_health,
        },
        "primary_verdict": primary_verdict,
        "active_gates": active_gates,
        "l1_suppressed": l1_suppressed,
        "l1_suppression_reason": l1_supp_reason,
        "top_levers": [asdict(lv) for lv in active_levers[:top_k]],
        "suppressed_levers": [asdict(lv) for lv in suppressed_levers],
    }


# ---------------------------------------------------------------------------
# 6. <=74-Column Pure ASCII Formatter (Section 8.1)
# ---------------------------------------------------------------------------


def _bar20(pct: float) -> str:
    n = int(round(_clamp(pct, 0.0, 100.0) / 5.0))
    return "[" + ("#" * n) + (" " * (20 - n)) + "]"


def diagnose_report_to_ascii(report: dict[str, Any], max_width: int = 74) -> str:
    """Render strict <=74-column ASCII Top-Down MECE Waterfall (zero em/en-dashes)."""
    w = max(60, min(74, int(max_width)))
    inner = w - 4
    border = "+" + "-" * (w - 2) + "+"

    def _row(text: str) -> str:
        c = text.replace("\t", " ").replace("\u2014", "-").replace("\u2013", "-")
        clipped = c if len(c) <= inner else (c[: inner - 3] + "...")
        return f"| {clipped:<{inner}} |"

    ss = report["silicon_summary"]
    ts = report["trace_summary"]
    wf = report["mece_waterfall"]
    gb = report["gray_box_residual"]
    l0 = report["layers"]["L0"]
    pe = wf["per_eval_ms"]
    pc = wf["pct_of_total"]
    sb = wf["sub_buckets_ms_per_eval"]
    knee_s = f" B_k20={ss['bw_cpu_knee_20pct_gbps']:.1f}" if ss.get("bw_cpu_knee_20pct_gbps") is not None else ""

    lines = [
        border,
        _row("ROOFLAB TOP-DOWN DIAGNOSE (L4 -> L3 -> L2 -> L1 -> L0 MECE TRIAGE)"),
        border,
        _row(f"Silicon: {ss['profile_id']} (VRAM={ss['bw_gpu_gbps']:.1f} CPU={ss['bw_cpu_gbps']:.1f}{knee_s} GB/s k_cd={ss['k_cpu_dma']:.3f})"),
        _row(f"Trace: {ts['target_evals_analyzed']} target evals ({ts['warmup_evals_skipped']} warm skip) | T_ev={ts['mean_target_eval_ms']:.2f}ms | T={ts['t_total_ms']:.0f}ms"),
        _row(f"Primary Verdict: {report['primary_verdict']} (gates={','.join(report['active_gates']) or 'NONE'})"),
        border,
        _row(f"MECE WALL-TIME WATERFALL (100.00% conserved, err={wf['mece_conservation_err_us']:.3f} us)"),
        _row(f"  L4 Control/Draft/Gap : {pe['L4_control_draft_gap']:6.2f} ms/ev ({pc['L4_control_draft_gap']:4.1f}%) {_bar20(pc['L4_control_draft_gap'])}"),
    ]
    hg_dec = wf.get("l4_host_gap_decomposition")
    if isinstance(hg_dec, dict):
        am = hg_dec.get("attributed_ms_per_eval") or {}
        lines.append(
            _row(
                f"     - host_gap: cln={am.get('smpl_clone', 0.0):.2f} ver={am.get('verify', 0.0):.2f} "
                f"cpy={am.get('prompt_cpy', 0.0):.2f} drf={am.get('draft', 0.0):.2f} oth={am.get('other_unattributed', 0.0):.2f}ms"
            )
        )
    lines.extend([
        _row(f"  L3 MoE Miss + Refill : {pe['L3_moe_miss_refill']:6.2f} ms/ev ({pc['L3_moe_miss_refill']:4.1f}%) {_bar20(pc['L3_moe_miss_refill'])}"),
        _row(f"     - CPU miss excess : {sb['L3_cpu_miss_excess']:6.2f} ms/ev | copy_wgt+DMA: {sb['L3_copy_wgt'] + sb['L3_dma_refill_crit']:.2f} ms/ev"),
        _row(f"  L2 DAG/Sync/IMC Bus  : {pe['L2_dag_sync_imc']:6.2f} ms/ev ({pc['L2_dag_sync_imc']:4.1f}%) {_bar20(pc['L2_dag_sync_imc'])}"),
        _row(f"     - copy_inp + sync : {sb['L2_copy_inp_sync']:6.2f} ms/ev | launch+IMC: {sb['L2_launch_ctrl'] + sb['L2_imc_bus_cont']:.2f} ms/ev"),
        _row(f"  L1 Crit Kernel Gap   : {pe['L1_crit_kernel_gap']:6.2f} ms/ev ({pc['L1_crit_kernel_gap']:4.1f}%) {_bar20(pc['L1_crit_kernel_gap'])}"),
        _row(f"  L0 Throttle Tax      : {pe['L0_throttle_tax']:6.2f} ms/ev ({pc['L0_throttle_tax']:4.1f}%) {_bar20(pc['L0_throttle_tax'])}"),
        _row(f"  L0 Silicon Floor     : {pe['L0_silicon_floor']:6.2f} ms/ev ({pc['L0_silicon_floor']:4.1f}%) {_bar20(pc['L0_silicon_floor'])}"),
        _row(f"  Unattributed Dead    : {pe['unattributed_dead']:6.2f} ms/ev ({pc['unattributed_dead']:4.1f}%) {_bar20(pc['unattributed_dead'])}"),
        border,
        _row("GRAY-BOX RESIDUAL & NIS ANOMALY GATE"),
        _row(f"  T_obs={gb['mean_t_obs_ms']:.2f}ms vs T_hat={gb['mean_t_hat_ms']:.2f}ms | r={gb['mean_residual_ms']:+.2f}ms ({gb['unexplained_pct']:.1f}%)"),
        _row(f"  NIS={gb['mean_nis']:.2f} z_WH={gb.get('z_wh', 0.0):+.2f} (c99={gb['chi2_99_per_df']:.2f}) -> [{gb['status']}]"),
        _row(f"  MAE={gb.get('mae_ms', 0.0):.2f}ms MdAPE={gb.get('median_ape_pct', 0.0):.1f}% MaxAPE={gb.get('max_ape_pct', 0.0):.1f}% sMAPE={gb.get('smape_pct', 0.0):.1f}%"),
    ])
    if gb.get("anti_aliasing_warning"):
        src = gb["primary_residual_source"]
        sv = gb["sub_residuals_ms"][src]
        lines.append(_row(f"  Root sub-residual: {src} ({sv:+.2f} ms) [DO NOT REFIT BW!]"))
    lines.append(border)

    toks = l0["summary_tokens"]
    pcie_s = f"{toks['pcie_gts']:.1f}GT/s" if toks.get("pcie_gts") is not None else "n/a"
    lines.append(_row(f"LAYER 0 HEALTH: {l0['health_status']} (Swap={toks['vm_swap_kb']}kB NVML={toks['nvml_label']} Steal={toks['steal_pct']:.1f}% PCIe={pcie_s})"))
    lines.append(border)

    l1_hdr = (
        f"TOP-{len(report['top_levers'])} ROI LEVERS (L1 SUPPRESSED)"
        if report["l1_suppressed"]
        else f"TOP-{len(report['top_levers'])} ROI LEVERS (L1 ACTIVE)"
    )
    lines.append(_row(l1_hdr))
    if not report["top_levers"]:
        lines.append(_row("  No high-impact levers triggered; silicon floor saturated."))
    else:
        for i, lv in enumerate(report["top_levers"], start=1):
            lines.append(_row(f"{i}. [{lv['layer']}/{lv['effort']}] {lv['title']} (-{lv['est_saving_ms_per_eval']:.1f}ms, {lv['est_speedup_x']:.2f}x)"))
            lines.append(_row(f"   Evid: {lv['evidence']}"))
    lines.append(border)
    return "\n".join(lines) + "\n"
