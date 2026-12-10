"""Multi-model, multi-regime Fleet Audit Runner & Conservation Scorecard Synthesizer.

Pure Python >= 3.10 standard library (zero external dependencies, cross-OS safe
across Linux, macOS, and Windows, zero em/en-dashes, zero PII).

Synthesizes per-(model, regime) audit artifacts across the Four Canonical Regimes
(`Plain B=1`, `Speculative`, `Long-Ctx`, `Concurrency`) and enforces the Three
Conservation Laws plus counterbalanced AB/BA statistical rigor:
  1. Time/Bandwidth Conservation (`|unexplained_residual_us| / wall_us < 1.0%`),
     Bandwidth-Valley Duty Cycle (`% < 75%` STREAM, `% < 10%` dead+host),
     recoverable `us/tok @ 92%` STREAM, Tail-Wave SM cliffs, and ITL p50/p95/p99.
  2. Energy/Clock/Bus Conservation: GPU NVML hardware energy (`mJ`) + Host Intel
     RAPL (`uJ`, wraparound-safe) -> `J/tok`, `VmSwap == 0 kB`, `majflt == 0`,
     PCIe AER / replay hygiene, and throttle/P2-clamp diagnostics.
  3. Numeric/Memory Conservation: `ptxas` 0-spill / 0-stack verification,
     `compute-sanitizer` cleanliness, and quantitative Logit-KLD parity
     (`max_abs_logprob_diff`, `kl_div`, `top1_agreement`, `0` NaNs).
  4. Counterbalanced AB/BA Statistical Gate (`N >= 6`, `p_perm <= 0.0312`,
     `position_bias_warning == False`, `drift_warning == False`,
     `confound_warning == False`).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .contract_guard import has_concrete_parity_metrics, validate_bench_contract
from .gate_policy import p_perm_passes
from .sensor_forensics import (
    HostBusAndSchedSensor,
    _box_lines,
    _clean_ascii,
    _finite_float,
    _sanitize_finite,
    compute_bandwidth_valleys,
    compute_logit_parity,
    compute_rapl_delta_uj,
)
from .stats_gate import analyze_paired_ab

FLEET_AUDIT_SCHEMA = "rooflab_fleet_audit_v1"

CANONICAL_REGIMES: tuple[str, ...] = (
    "Plain B=1",
    "Speculative",
    "Long-Ctx",
    "Concurrency",
)

_REGIME_ALIASES: dict[str, str] = {
    "plain": "Plain B=1",
    "plain_b1": "Plain B=1",
    "plain b=1": "Plain B=1",
    "plain-b1": "Plain B=1",
    "b1": "Plain B=1",
    "b=1": "Plain B=1",
    "decode": "Plain B=1",
    "decode_b1": "Plain B=1",
    "spec": "Speculative",
    "speculative": "Speculative",
    "spec_decode": "Speculative",
    "spec-decode": "Speculative",
    "mtp": "Speculative",
    "dflash": "Speculative",
    "tree": "Speculative",
    "tree_spec": "Speculative",
    "long": "Long-Ctx",
    "long_ctx": "Long-Ctx",
    "long-ctx": "Long-Ctx",
    "longctx": "Long-Ctx",
    "long_context": "Long-Ctx",
    "long-context": "Long-Ctx",
    "32k": "Long-Ctx",
    "64k": "Long-Ctx",
    "128k": "Long-Ctx",
    "concurrency": "Concurrency",
    "concurrent": "Concurrency",
    "multi_slot": "Concurrency",
    "multi-slot": "Concurrency",
    "batched": "Concurrency",
    "batch": "Concurrency",
    "c4": "Concurrency",
    "c8": "Concurrency",
    "c16": "Concurrency",
}


def normalize_regime(raw: str | None) -> str:
    """Normalize regime aliases into canonical names (`Plain B=1`, `Speculative`, `Long-Ctx`, `Concurrency`)."""
    if not raw or not str(raw).strip():
        return "Plain B=1"
    cleaned = _clean_ascii(str(raw)).strip()
    key = cleaned.lower().replace(" ", "_")
    if key in _REGIME_ALIASES:
        return _REGIME_ALIASES[key]
    key_space = cleaned.lower()
    if key_space in _REGIME_ALIASES:
        return _REGIME_ALIASES[key_space]
    return cleaned


@dataclass(frozen=True)
class FleetGatePolicy:
    """Configurable thresholds for automatic fleet pass/fail gate enforcement."""

    target_util: float = 0.92
    residual_warn_pct: float = 1.0
    max_kl_div: float = 1e-4
    max_abs_logprob_diff: float = 1e-2
    min_top1_agreement: float = 0.95
    min_ab_pairs: int = 6
    max_p_perm: float = 1.0 / 32.0
    min_speedup_pct: float = 0.0
    require_zero_spills: bool = True
    require_zero_vmswap: bool = True
    require_zero_majflt: bool = True
    require_zero_aer_errors: bool = True
    require_sanitizer_clean: bool = False
    require_ab_win: bool = False
    require_all_gates: bool = False
    strict_bus_hygiene: bool = False


def _opt_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _opt_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _load_json_file(path: Path) -> Any:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(f"Empty JSON file: {path}")
    return json.loads(raw)


def _resolve_optional_ref(entry: dict[str, Any], key: str, ref_key: str, base_dir: Path | None) -> None:
    if key in entry and entry[key] is not None:
        return
    ref = entry.get(ref_key)
    if not ref or not isinstance(ref, str):
        return
    p = Path(ref)
    if not p.is_absolute() and base_dir is not None:
        p = (base_dir / p).resolve()
    entry[key] = _load_json_file(p)


def _expand_raw_document(
    data: Any,
    *,
    source_path: Path | None = None,
    default_regime: str | None = None,
) -> list[dict[str, Any]]:
    """Expand any supported JSON artifact (manifest, forensics bundle, slice gate, single entry) into entry dicts."""
    base_dir = source_path.parent if source_path is not None else None
    src_name = source_path.name if source_path is not None else "inline"

    if isinstance(data, list):
        out: list[dict[str, Any]] = []
        for item in data:
            if isinstance(item, Mapping):
                out.extend(_expand_raw_document(item, source_path=source_path, default_regime=default_regime))
        return out

    if not isinstance(data, Mapping):
        raise ValueError(f"Fleet audit input must be a JSON object or list, got {type(data).__name__} ({src_name})")

    # 1. Explicit manifest container (`entries` or `runs`)
    for container_key in ("entries", "runs"):
        if isinstance(data.get(container_key), list):
            doc_regime = data.get("regime") or default_regime
            out = []
            for item in data[container_key]:
                if not isinstance(item, Mapping):
                    continue
                ent = dict(item)
                if "regime" not in ent and doc_regime:
                    ent["regime"] = doc_regime
                for field_key, file_key in (
                    ("valleys", "valleys_file"),
                    ("sensors", "sensors_file"),
                    ("energy", "energy_file"),
                    ("parity", "parity_file"),
                    ("ptxas", "ptxas_file"),
                    ("sass_audit", "sass_file"),
                    ("sanitizer", "sanitizer_file"),
                    ("ab_ba", "ab_file"),
                ):
                    _resolve_optional_ref(ent, field_key, file_key, base_dir)
                ent.setdefault("_source", src_name)
                out.append(ent)
            return out

    # 2. Multi-model ceiling forensics bundle (`models_9_five_bar` or `models_five_bar`)
    for fb_key in ("models_9_five_bar", "models_five_bar"):
        if isinstance(data.get(fb_key), list):
            silicon = data.get("silicon_constants") if isinstance(data.get("silicon_constants"), Mapping) else {}
            sm_count = _opt_int(silicon.get("sm_count"))
            stream_default = _opt_float(
                silicon.get("vram_stream_p2_gbps") or silicon.get("vram_stream_p0_gbps")
            )
            out = []
            for item in data[fb_key]:
                if not isinstance(item, Mapping):
                    continue
                model_name = str(item.get("model") or item.get("name") or "unknown")
                measured = item.get("measured_plain_b1") if isinstance(item.get("measured_plain_b1"), Mapping) else {}
                roof = item.get("static_roofline") if isinstance(item.get("static_roofline"), Mapping) else {}
                prof = item.get("profiling_raw") if isinstance(item.get("profiling_raw"), Mapping) else {}
                ent: dict[str, Any] = {
                    "model": model_name,
                    "regime": item.get("regime") or default_regime or "Plain B=1",
                    "arch": item.get("arch") or roof.get("arch"),
                    "measured_tps": _opt_float(measured.get("avg_tps")),
                    "wall_us": _opt_float(
                        measured.get("us_per_tok")
                        or (item.get("five_bar_decomposition_us") or {}).get("T_total_us")
                    ),
                    "stream_gbps": _opt_float(
                        roof.get("stream_gbps_used")
                        or (item.get("bandwidth_valley_duty_cycle") or {}).get("stream_gbps_ref")
                        or stream_default
                    ),
                    "sm_count": sm_count,
                    "five_bar_decomposition_us": item.get("five_bar_decomposition_us"),
                    "bandwidth_valley_duty_cycle": item.get("bandwidth_valley_duty_cycle"),
                    "ops": prof.get("top_10_ops") if isinstance(prof.get("top_10_ops"), list) else None,
                    "energy": measured.get("telemetry") if isinstance(measured.get("telemetry"), Mapping) else None,
                    "vmswap_kb": measured.get("vmswap_kb"),
                    "ptxas": item.get("ptxas") or item.get("sass_audit"),
                    "parity": item.get("parity") or item.get("logit_parity"),
                    "ab_ba": item.get("ab_ba"),
                    "sanitizer": item.get("sanitizer"),
                    "_source": src_name,
                }
                out.append(ent)
            return out

    # 3. Slice gate report dict (`models`: {model_name: {ab_ba, parity, ptxas, ...}})
    if isinstance(data.get("models"), Mapping):
        doc_regime = data.get("regime") or default_regime or "Plain B=1"
        shared_ptxas = data.get("ptxas") or data.get("ptxas_multiarch") or data.get("sass_audit")
        shared_sanitizer = data.get("sanitizer")
        out = []
        for model_name, payload in data["models"].items():
            if not isinstance(payload, Mapping):
                continue
            ent = dict(payload)
            ent.setdefault("model", str(model_name))
            ent.setdefault("regime", doc_regime)
            if shared_ptxas is not None and "ptxas" not in ent and "sass_audit" not in ent:
                ent["ptxas"] = shared_ptxas
            if shared_sanitizer is not None and "sanitizer" not in ent:
                ent["sanitizer"] = shared_sanitizer
            ent.setdefault("_source", src_name)
            out.append(ent)
        return out

    # 4. Single `rooflab valleys` output
    if data.get("schema") == "rooflab_bandwidth_valleys_v1":
        model_name = str(data.get("model") or (source_path.stem if source_path is not None else "model"))
        return [
            {
                "model": model_name,
                "regime": data.get("regime") or default_regime or "Plain B=1",
                "valleys": dict(data),
                "_source": src_name,
            }
        ]

    # 5. Single `rooflab sensors` output
    if data.get("schema") == "rooflab_sensors_probe_v1":
        model_name = str(data.get("model") or (source_path.stem if source_path is not None else "host_probe"))
        return [
            {
                "model": model_name,
                "regime": data.get("regime") or default_regime or "Plain B=1",
                "sensors": dict(data),
                "_source": src_name,
            }
        ]

    # 6. Single flat entry dict
    ent = dict(data)
    if "model" not in ent:
        ent["model"] = str(ent.get("name") or (source_path.stem if source_path is not None else "model"))
    if "regime" not in ent and default_regime:
        ent["regime"] = default_regime
    for field_key, file_key in (
        ("valleys", "valleys_file"),
        ("sensors", "sensors_file"),
        ("energy", "energy_file"),
        ("parity", "parity_file"),
        ("ptxas", "ptxas_file"),
        ("sass_audit", "sass_file"),
        ("sanitizer", "sanitizer_file"),
        ("ab_ba", "ab_file"),
    ):
        _resolve_optional_ref(ent, field_key, file_key, base_dir)
    ent.setdefault("_source", src_name)
    return [ent]


def load_fleet_inputs(
    inputs: Sequence[str | Path | Mapping[str, Any]],
    *,
    default_regime: str | None = None,
) -> list[dict[str, Any]]:
    """Load fleet audit entries from files, directories, or in-memory dicts."""
    entries: list[dict[str, Any]] = []
    for item in inputs:
        if isinstance(item, Mapping):
            entries.extend(_expand_raw_document(item, source_path=None, default_regime=default_regime))
            continue
        p = Path(item)
        if not p.exists():
            raise FileNotFoundError(f"Fleet audit input not found: {p}")
        if p.is_dir():
            json_files = sorted(
                fp for fp in p.rglob("*.json")
                if not any(part.startswith(".") for part in fp.relative_to(p).parts)
            )
            if not json_files:
                raise ValueError(f"No .json files found under directory: {p}")
            for jf in json_files:
                entries.extend(
                    _expand_raw_document(_load_json_file(jf), source_path=jf, default_regime=default_regime)
                )
        else:
            entries.extend(
                _expand_raw_document(_load_json_file(p), source_path=p, default_regime=default_regime)
            )
    return entries


def _merge_entry_dicts(base: dict[str, Any], extra: Mapping[str, Any]) -> dict[str, Any]:
    """Merge complementary sections for the same (model, regime) pair without losing existing data."""
    merged = dict(base)
    sources = list(merged.get("_sources") or ([merged["_source"]] if "_source" in merged else []))
    if extra.get("_source") and extra["_source"] not in sources:
        sources.append(str(extra["_source"]))
    for k, v in extra.items():
        if k in ("_source", "_sources") or v is None:
            continue
        if k not in merged or merged[k] is None:
            merged[k] = v
        elif isinstance(merged[k], Mapping) and isinstance(v, Mapping):
            sub = dict(merged[k])
            for sk, sv in v.items():
                if sv is not None:
                    sub[sk] = sv
            merged[k] = sub
        else:
            merged[k] = v
    merged["_sources"] = sources
    return merged


def _evaluate_conservation_and_valleys(
    entry: Mapping[str, Any],
    policy: FleetGatePolicy,
) -> dict[str, Any]:
    """Evaluate Conservation Law 1 (<1.0% residual) and Bandwidth-Valley Duty Cycle."""
    valleys = entry.get("valleys")
    if isinstance(valleys, Mapping) and valleys.get("schema") == "rooflab_bandwidth_valleys_v1":
        wall_us = _opt_float(valleys.get("wall_us"))
        res_pct = _opt_float(valleys.get("unexplained_residual_pct"))
        res_us = _opt_float(valleys.get("unexplained_residual_us"))
        violation = bool(
            valleys.get("conservation_violation", False)
            or (res_pct is not None and res_pct > policy.residual_warn_pct)
        )
        tw = valleys.get("tail_wave_summary") if isinstance(valleys.get("tail_wave_summary"), Mapping) else {}
        return {
            "present": True,
            "passed": not violation,
            "conservation_violation": violation,
            "conservation_mode": str(valleys.get("conservation_mode") or "valleys_v1"),
            "wall_us": round(wall_us, 3) if wall_us is not None else None,
            "stream_gbps": _opt_float(valleys.get("stream_gbps")),
            "aggregate_eff_gbps": _opt_float(valleys.get("aggregate_eff_gbps")),
            "aggregate_stream_util_pct": _opt_float(valleys.get("aggregate_stream_util_pct")),
            "unexplained_residual_us": round(res_us, 3) if res_us is not None else None,
            "unexplained_residual_pct": round(res_pct, 4) if res_pct is not None else None,
            "five_bar_decomposition_us": valleys.get("five_bar_decomposition_us"),
            "pct_time_below_75_stream": _opt_float(valleys.get("pct_time_below_75_stream")),
            "pct_time_dead_below_10_stream": _opt_float(valleys.get("pct_time_dead_below_10_stream")),
            "recoverable_us_valleys": _opt_float(valleys.get("recoverable_us_valleys")),
            "recoverable_us_valleys_incl_host": _opt_float(valleys.get("recoverable_us_valleys_incl_host")),
            "tail_wave_cliff_count": int(tw.get("cliff_count") or 0),
            "itl_ms": valleys.get("itl_ms"),
            "verdict": str(valleys.get("verdict") or ("CONSERVATION_VIOLATION" if violation else "PASS")),
            "saturation_claim_allowed": bool(valleys.get("saturation_claim_allowed", False)) and not violation,
            "top_valley_offenders": list(valleys.get("top_valley_offenders") or []),
        }

    five_bar_raw = entry.get("five_bar_decomposition_us") or entry.get("decomposition_us")
    bvdc = entry.get("bandwidth_valley_duty_cycle")
    ops = entry.get("ops")

    # Recompute directly via compute_bandwidth_valleys when raw ops + wall_us + stream_gbps are present
    # and no precomputed bandwidth_valley_duty_cycle summary overrides partial top-K ops.
    wall_us = _opt_float(
        entry.get("wall_us")
        or entry.get("us_per_tok")
        or (five_bar_raw.get("T_total_us") if isinstance(five_bar_raw, Mapping) else None)
        or (five_bar_raw.get("T_wall_us") if isinstance(five_bar_raw, Mapping) else None)
    )
    stream_gbps = _opt_float(
        entry.get("stream_gbps")
        or (bvdc.get("stream_gbps_ref") if isinstance(bvdc, Mapping) else None)
    )

    if isinstance(ops, list) and not isinstance(bvdc, Mapping) and wall_us and wall_us > 0 and stream_gbps and stream_gbps > 0:
        computed = compute_bandwidth_valleys(
            ops,
            wall_us,
            stream_gbps,
            target_util=policy.target_util,
            residual_warn_pct=policy.residual_warn_pct,
            sm_count=_opt_int(entry.get("sm_count")),
            decomposition_us=five_bar_raw if isinstance(five_bar_raw, Mapping) else None,
            itl_samples_ms=entry.get("itl_samples_ms") if isinstance(entry.get("itl_samples_ms"), list) else None,
            host_sync_us=_opt_float(entry.get("host_sync_us")),
        )
        return _evaluate_conservation_and_valleys({"valleys": computed}, policy)

    # Otherwise evaluate 5-bar decomposition + precomputed bandwidth_valley_duty_cycle directly
    if isinstance(five_bar_raw, Mapping):
        t_w = _finite_float(five_bar_raw.get("T_weights_roof_us", five_bar_raw.get("T_weights_roof")), 0.0)
        t_kv = _finite_float(five_bar_raw.get("T_kv_state_roof_us", five_bar_raw.get("T_kv_state_roof")), 0.0)
        t_gap = _finite_float(five_bar_raw.get("T_kernel_bw_gap_us", five_bar_raw.get("T_kernel_bw_gap")), 0.0)
        t_gr = _finite_float(five_bar_raw.get("T_graph_launch_tax_us", five_bar_raw.get("T_graph_launch_tax")), 0.0)
        t_host = _finite_float(five_bar_raw.get("T_host_sync_d2h_us", five_bar_raw.get("T_host_sync_d2h")), 0.0)
        accounted = t_w + t_kv + t_gap + t_gr + t_host
        wall = wall_us if (wall_us is not None and wall_us > 0.0) else accounted
        if wall <= 0.0:
            return {"present": False, "passed": None, "conservation_violation": False}
        res_us = wall - accounted
        res_pct = abs(res_us) / wall * 100.0
        violation = res_pct > policy.residual_warn_pct

        pct_lt75 = _opt_float(bvdc.get("lt_75pct_stream_pct_of_op_time")) if isinstance(bvdc, Mapping) else None
        pct_lt10 = _opt_float(bvdc.get("lt_10pct_dead_valley_pct_of_op_time")) if isinstance(bvdc, Mapping) else None
        recov_v = _opt_float(
            bvdc.get("recoverable_us_all_valleys_lt75_at_92pct") or bvdc.get("recoverable_us_valleys")
        ) if isinstance(bvdc, Mapping) else None
        recov_incl_host = (
            round(recov_v + max(0.0, t_host), 3)
            if recov_v is not None
            else round(max(0.0, t_gap + t_gr + t_host), 3)
        )
        offenders: list[dict[str, Any]] = []
        raw_off = (
            (bvdc.get("top_5_valley_offenders") if isinstance(bvdc, Mapping) else None)
            or (bvdc.get("top_valley_offenders") if isinstance(bvdc, Mapping) else None)
            or (ops if isinstance(ops, list) else [])
        )
        for o in raw_off:
            if not isinstance(o, Mapping):
                continue
            rec = _opt_float(o.get("recoverable_us_at_92pct_stream") or o.get("recoverable_us_at_target"))
            if rec is None:
                rec = _opt_float(o.get("gap_vs_stream_us")) or 0.0
            offenders.append(
                {
                    "name": _clean_ascii(o.get("site") or o.get("name") or o.get("op_type") or "op"),
                    "op_type": _clean_ascii(o.get("op_type") or o.get("name") or "op"),
                    "quant_type": _clean_ascii(o.get("quant_type") or ""),
                    "shape": _clean_ascii(o.get("shape") or ""),
                    "valley_band": _clean_ascii(o.get("valley_band") or "UNKNOWN"),
                    "us": round(_finite_float(o.get("us_per_tok", o.get("us")), 0.0), 3),
                    "eff_gbps": round(_finite_float(o.get("eff_gbps"), 0.0), 2),
                    "stream_util_pct": round(_finite_float(o.get("stream_util_pct"), 0.0), 2),
                    "recoverable_us_at_target": round(max(0.0, rec), 3),
                }
            )
        offenders.sort(key=lambda x: (-x["recoverable_us_at_target"], -x["us"]))

        agg_roof_pct = _opt_float(five_bar_raw.get("true_corrected_roof_pct"))
        if violation:
            verdict = "CONSERVATION_VIOLATION"
            sat_ok = False
        elif (pct_lt75 is not None and pct_lt75 > 25.0) or (pct_lt10 is not None and pct_lt10 > 10.0):
            verdict = "VALLEY_DOMINATED"
            sat_ok = False
        elif agg_roof_pct is not None and agg_roof_pct >= 85.0 and (pct_lt75 is None or pct_lt75 <= 25.0):
            verdict = "TIME_RESOLVED_SATURATED"
            sat_ok = True
        else:
            verdict = "HEADROOM_AVAILABLE"
            sat_ok = False

        return {
            "present": True,
            "passed": not violation,
            "conservation_violation": violation,
            "conservation_mode": "five_bar",
            "wall_us": round(wall, 3),
            "stream_gbps": round(stream_gbps, 2) if stream_gbps is not None else None,
            "aggregate_eff_gbps": None,
            "aggregate_stream_util_pct": round(agg_roof_pct, 2) if agg_roof_pct is not None else None,
            "unexplained_residual_us": round(res_us, 3),
            "unexplained_residual_pct": round(res_pct, 4),
            "five_bar_decomposition_us": {
                "T_weights_roof_us": round(t_w, 4),
                "T_kv_state_roof_us": round(t_kv, 4),
                "T_kernel_bw_gap_us": round(t_gap, 4),
                "T_graph_launch_tax_us": round(t_gr, 4),
                "T_host_sync_d2h_us": round(t_host, 4),
            },
            "pct_time_below_75_stream": round(pct_lt75, 2) if pct_lt75 is not None else None,
            "pct_time_dead_below_10_stream": round(pct_lt10, 2) if pct_lt10 is not None else None,
            "recoverable_us_valleys": round(recov_v, 3) if recov_v is not None else None,
            "recoverable_us_valleys_incl_host": recov_incl_host,
            "tail_wave_cliff_count": 0,
            "itl_ms": entry.get("itl_ms"),
            "verdict": verdict,
            "saturation_claim_allowed": sat_ok,
            "top_valley_offenders": offenders[:10],
        }

    return {"present": False, "passed": None, "conservation_violation": False}


def _evaluate_energy_and_hygiene(
    entry: Mapping[str, Any],
    policy: FleetGatePolicy,
) -> dict[str, Any]:
    """Evaluate Conservation Law 2: GPU NVML mJ + Host Intel RAPL uJ + Bus/Memory hygiene."""
    en = entry.get("energy") if isinstance(entry.get("energy"), Mapping) else {}
    ab = entry.get("ab_ba") if isinstance(entry.get("ab_ba"), Mapping) else {}
    ab_en = ab.get("energy_summary") if isinstance(ab.get("energy_summary"), Mapping) else {}
    sens = entry.get("sensors") if isinstance(entry.get("sensors"), Mapping) else {}
    nv_sens = sens.get("nvml") if isinstance(sens.get("nvml"), Mapping) else {}
    host_sens = sens.get("host") if isinstance(sens.get("host"), Mapping) else {}

    tokens = _opt_int(entry.get("tokens") or en.get("tokens") or entry.get("n_tokens"))
    wall_s = _opt_float(en.get("wall_s") or en.get("duration_s") or entry.get("wall_s"))

    # GPU NVML hardware energy (mJ -> J)
    gpu_delta_mj = _opt_float(
        en.get("nvml_delta_mj")
        or en.get("gpu_delta_mj")
        or en.get("gpu_energy_mj")
        or en.get("delta_mj")
        or ab_en.get("on_mean_gpu_mj")
    )
    if gpu_delta_mj is None and en.get("nvml_start_mj") is not None and en.get("nvml_end_mj") is not None:
        s_mj = _opt_float(en.get("nvml_start_mj"))
        e_mj = _opt_float(en.get("nvml_end_mj"))
        if s_mj is not None and e_mj is not None and e_mj >= s_mj:
            gpu_delta_mj = e_mj - s_mj
    gpu_joules = (
        gpu_delta_mj / 1000.0
        if gpu_delta_mj is not None
        else _opt_float(en.get("nvml_hw_joules") or en.get("gpu_joules"))
    )

    # Host Intel RAPL energy (uJ -> J, wraparound-safe when start/end snapshots supplied)
    pkg_uj: float | None = None
    dram_uj: float | None = None
    core_uj: float | None = None
    uncore_uj: float | None = None

    if isinstance(en.get("rapl_start"), Mapping) and isinstance(en.get("rapl_end"), Mapping):
        rdelta = HostBusAndSchedSensor.compute_rapl_energy_delta(
            en["rapl_start"],
            en["rapl_end"],
            tokens=tokens,
            duration_s=wall_s,
        )
        doms = rdelta.get("domains") or {}
        for dname, dinfo in doms.items():
            low = str(dname).lower()
            duj = _opt_float(dinfo.get("delta_uj"))
            if duj is None:
                continue
            if low.startswith("package"):
                pkg_uj = (pkg_uj or 0.0) + duj
            elif low.startswith("dram"):
                dram_uj = (dram_uj or 0.0) + duj
            elif low.startswith("core"):
                core_uj = (core_uj or 0.0) + duj
            elif low.startswith("uncore"):
                uncore_uj = (uncore_uj or 0.0) + duj
    else:
        if en.get("rapl_start_pkg_uj") is not None and en.get("rapl_end_pkg_uj") is not None:
            duj_p = compute_rapl_delta_uj(
                en.get("rapl_start_pkg_uj"),
                en.get("rapl_end_pkg_uj"),
                en.get("rapl_max_range_uj"),
            )
            if duj_p is not None:
                pkg_uj = float(duj_p)
        if pkg_uj is None:
            pkg_uj = _opt_float(
                en.get("rapl_package0_uj")
                or en.get("rapl_pkg_uj")
                or en.get("cpu_pkg_uj")
                or ab_en.get("on_mean_rapl_package0_uj")
            )
        if dram_uj is None:
            dram_uj = _opt_float(
                en.get("rapl_dram_uj")
                or en.get("dram_uj")
                or ab_en.get("on_mean_rapl_dram_uj")
            )
        core_uj = _opt_float(en.get("rapl_core_uj") or en.get("core_uj"))
        uncore_uj = _opt_float(en.get("rapl_uncore_uj") or en.get("uncore_uj"))

    host_pkg_j = (pkg_uj / 1e6) if pkg_uj is not None else _opt_float(en.get("cpu_pkg_joules"))
    host_dram_j = (dram_uj / 1e6) if dram_uj is not None else _opt_float(en.get("dram_joules"))
    host_total_j: float | None = _opt_float(en.get("host_pkg_plus_dram_joules"))
    if host_total_j is None and (host_pkg_j is not None or host_dram_j is not None):
        host_total_j = (host_pkg_j or 0.0) + (host_dram_j or 0.0)

    total_system_j: float | None = None
    if gpu_joules is not None or host_total_j is not None:
        total_system_j = (gpu_joules or 0.0) + (host_total_j or 0.0)

    gpu_j_tok = _opt_float(en.get("gpu_j_per_tok") or en.get("j_per_tok"))
    if gpu_j_tok is None and gpu_joules is not None and tokens and tokens > 0:
        gpu_j_tok = gpu_joules / float(tokens)
    host_j_tok = _opt_float(en.get("host_j_per_tok") or en.get("host_pkg_plus_dram_j_per_tok"))
    if host_j_tok is None and host_total_j is not None and tokens and tokens > 0:
        host_j_tok = host_total_j / float(tokens)
    total_j_tok: float | None = None
    if gpu_j_tok is not None or host_j_tok is not None:
        total_j_tok = (gpu_j_tok or 0.0) + (host_j_tok or 0.0)
    elif total_system_j is not None and tokens and tokens > 0:
        total_j_tok = total_system_j / float(tokens)

    gpu_avg_w = _opt_float(en.get("nvml_hw_watts_mean") or en.get("gpu_avg_w"))
    if gpu_avg_w is None and gpu_joules is not None and wall_s and wall_s > 0:
        gpu_avg_w = gpu_joules / wall_s
    host_avg_w = (host_total_j / wall_s) if (host_total_j is not None and wall_s and wall_s > 0) else None
    smi_err_pct = _opt_float(en.get("smi_raw_vs_hw_err_pct") or en.get("smi_active_vs_hw_err_pct"))

    # Hygiene checks (VmSwap, majflt, PCIe AER, replays, P2 clamp, throttle)
    mem_hyg = host_sens.get("memory_hygiene") if isinstance(host_sens.get("memory_hygiene"), Mapping) else {}
    flt_hyg = host_sens.get("page_faults") if isinstance(host_sens.get("page_faults"), Mapping) else {}
    aer_hyg = host_sens.get("pcie_aer") if isinstance(host_sens.get("pcie_aer"), Mapping) else {}

    vmswap_kb = _opt_int(
        entry.get("vmswap_kb")
        if entry.get("vmswap_kb") is not None
        else (
            en.get("vmswap_kb")
            if en.get("vmswap_kb") is not None
            else (ab.get("max_vmswap_kb") if ab.get("max_vmswap_kb") is not None else mem_hyg.get("vm_swap_kb"))
        )
    )
    majflt = _opt_int(
        entry.get("majflt")
        if entry.get("majflt") is not None
        else (en.get("majflt") if en.get("majflt") is not None else flt_hyg.get("majflt"))
    )
    aer_cor = _opt_int(en.get("aer_correctable") if en.get("aer_correctable") is not None else aer_hyg.get("correctable_total"))
    aer_nf = _opt_int(en.get("aer_nonfatal") if en.get("aer_nonfatal") is not None else aer_hyg.get("nonfatal_total"))
    aer_fat = _opt_int(en.get("aer_fatal") if en.get("aer_fatal") is not None else aer_hyg.get("fatal_total"))
    aer_total = (
        (aer_cor or 0) + (aer_nf or 0) + (aer_fat or 0)
        if any(x is not None for x in (aer_cor, aer_nf, aer_fat))
        else None
    )
    pcie_replays = _opt_int(
        en.get("pcie_replay_counter")
        if en.get("pcie_replay_counter") is not None
        else nv_sens.get("pcie_replay_counter")
    )
    p2_clamped = bool(en.get("p2_mem_clamped") or nv_sens.get("p2_mem_clamped"))
    pcie_down = bool(en.get("pcie_downgraded") or nv_sens.get("pcie_downgraded"))
    sw_pcap = bool(
        en.get("sw_power_cap")
        or nv_sens.get("sw_power_cap")
        or ((_opt_float(en.get("sw_power_cap_frac")) or 0.0) > 0.05)
    )
    thermal_throt = bool(en.get("thermal_throttled") or nv_sens.get("thermal_throttled"))

    hygiene_failures: list[str] = []
    hygiene_warnings: list[str] = []

    if vmswap_kb is not None and vmswap_kb > 0 and policy.require_zero_vmswap:
        hygiene_failures.append(f"VMSWAP_NONZERO ({vmswap_kb} kB)")
    if majflt is not None and majflt > 0 and policy.require_zero_majflt:
        hygiene_failures.append(f"MAJFLT_NONZERO ({majflt})")
    if aer_total is not None and aer_total > 0 and policy.require_zero_aer_errors:
        hygiene_failures.append(f"PCIE_AER_ERRORS (total={aer_total})")

    for cond, label in (
        (p2_clamped, "P2_MEM_CLAMP"),
        (pcie_down, "PCIE_DOWNGRADED"),
        (sw_pcap, "SW_POWER_CAP"),
        (thermal_throt, "THERMAL_THROTTLE"),
        ((pcie_replays or 0) > 0, f"PCIE_REPLAYS ({pcie_replays})"),
    ):
        if cond:
            if policy.strict_bus_hygiene:
                hygiene_failures.append(label)
            else:
                hygiene_warnings.append(label)

    present = any(
        x is not None
        for x in (gpu_joules, host_total_j, gpu_j_tok, vmswap_kb, majflt, aer_total, pcie_replays)
    ) or bool(sens)

    return {
        "present": present,
        "passed": len(hygiene_failures) == 0 if present else None,
        "gpu_nvml_mj": round(gpu_delta_mj, 3) if gpu_delta_mj is not None else None,
        "gpu_joules": round(gpu_joules, 6) if gpu_joules is not None else None,
        "host_rapl_pkg_uj": round(pkg_uj, 3) if pkg_uj is not None else None,
        "host_rapl_core_uj": round(core_uj, 3) if core_uj is not None else None,
        "host_rapl_uncore_uj": round(uncore_uj, 3) if uncore_uj is not None else None,
        "host_rapl_dram_uj": round(dram_uj, 3) if dram_uj is not None else None,
        "host_cpu_pkg_joules": round(host_pkg_j, 6) if host_pkg_j is not None else None,
        "host_dram_joules": round(host_dram_j, 6) if host_dram_j is not None else None,
        "host_total_joules": round(host_total_j, 6) if host_total_j is not None else None,
        "total_system_joules": round(total_system_j, 6) if total_system_j is not None else None,
        "gpu_j_per_tok": round(gpu_j_tok, 6) if gpu_j_tok is not None else None,
        "host_j_per_tok": round(host_j_tok, 6) if host_j_tok is not None else None,
        "total_j_per_tok": round(total_j_tok, 6) if total_j_tok is not None else None,
        "gpu_avg_watts": round(gpu_avg_w, 2) if gpu_avg_w is not None else None,
        "host_avg_watts": round(host_avg_w, 2) if host_avg_w is not None else None,
        "smi_vs_hw_err_pct": round(smi_err_pct, 2) if smi_err_pct is not None else None,
        "full_system_energy_available": bool(gpu_joules is not None and host_total_j is not None),
        "vmswap_kb": vmswap_kb,
        "majflt": majflt,
        "pcie_aer_total": aer_total,
        "pcie_replays": pcie_replays,
        "p2_mem_clamped": p2_clamped,
        "pcie_downgraded": pcie_down,
        "sw_power_cap": sw_pcap,
        "thermal_throttled": thermal_throt,
        "hygiene_failures": hygiene_failures,
        "hygiene_warnings": hygiene_warnings,
    }


def _evaluate_parity(
    entry: Mapping[str, Any],
    policy: FleetGatePolicy,
) -> dict[str, Any]:
    """Evaluate Conservation Law 3: Logit-KLD parity (`max_abs_logprob_diff`, `KL_div`, `top1_agreement`, 0 NaNs)."""
    raw = entry.get("parity") if entry.get("parity") is not None else entry.get("logit_parity")
    if not isinstance(raw, Mapping):
        return {"present": False, "passed": None}

    if not has_concrete_parity_metrics(raw):
        return {
            "present": True,
            "passed": False,
            "classification": "MISSING_PARITY_METRICS",
            "n_tokens": _opt_int(raw.get("n_tokens")),
            "max_abs_logprob_diff": None,
            "kl_div": None,
            "top1_agreement": None,
            "nan_detected": False,
            "first_div_token_idx": None,
        }

    if raw.get("ref_logprobs") is not None and raw.get("cand_logprobs") is not None:
        lp = compute_logit_parity(
            raw["ref_logprobs"],
            raw["cand_logprobs"],
            tie_break_kl_max=policy.max_kl_div,
            tie_break_lp_max=policy.max_abs_logprob_diff,
            top1_safe_min=policy.min_top1_agreement,
        )
        return {
            "present": True,
            "passed": bool(lp["passed"]),
            "classification": lp["classification"],
            "n_tokens": lp["n_tokens"],
            "max_abs_logprob_diff": lp["max_abs_logprob_diff"],
            "kl_div": lp["kl_div"],
            "top1_agreement": lp["top1_agreement"],
            "nan_detected": bool(lp["nan_detected"]),
            "first_div_token_idx": lp["first_div_token_idx"],
        }

    max_lp = _opt_float(raw.get("max_abs_logprob_diff"))
    kl_div = _opt_float(
        raw.get("kl_div")
        if raw.get("kl_div") is not None
        else (raw.get("KL_div") if raw.get("KL_div") is not None else raw.get("max_kl_div"))
    )
    top1 = _opt_float(
        raw.get("top1_agreement")
        if raw.get("top1_agreement") is not None
        else raw.get("top1_match_rate")
    )
    nan_det = bool(raw.get("nan_detected", False)) or ((_opt_int(raw.get("nan_count")) or 0) > 0)
    n_tok = _opt_int(raw.get("n_tokens"))

    # Classify deterministically against policy tolerances
    if nan_det:
        cls = "QUANT_OR_KERNEL_DRIFT"
        passed = False
    else:
        lp_ok = (max_lp is None) or (max_lp <= policy.max_abs_logprob_diff)
        kl_ok = (kl_div is None) or (kl_div <= policy.max_kl_div)
        top1_ok = (top1 is None) or (top1 >= policy.min_top1_agreement)
        margin = _opt_float(raw.get("first_div_top1_top2_margin"))
        near_tie_ok = margin is not None and margin <= policy.max_abs_logprob_diff * 2.0

        if (
            (top1 is not None and top1 == 1.0)
            and (max_lp is not None and max_lp <= 1e-6)
            and (kl_div is not None and kl_div <= 1e-9)
        ):
            cls = "BIT_EXACT"
            passed = True
        elif lp_ok and kl_ok and (top1_ok or near_tie_ok):
            cls = str(raw.get("classification") or "TIE_BREAK_SAFE")
            if cls == "QUANT_OR_KERNEL_DRIFT":
                passed = False
            else:
                passed = True
        else:
            cls = "QUANT_OR_KERNEL_DRIFT"
            passed = False

    return {
        "present": True,
        "passed": passed,
        "classification": cls,
        "n_tokens": n_tok,
        "max_abs_logprob_diff": round(max_lp, 8) if max_lp is not None else None,
        "kl_div": round(kl_div, 10) if kl_div is not None else None,
        "top1_agreement": round(top1, 6) if top1 is not None else None,
        "nan_detected": nan_det,
        "first_div_token_idx": _opt_int(raw.get("first_div_token_idx")),
    }


def _evaluate_spill_and_sanitizer(
    entry: Mapping[str, Any],
    policy: FleetGatePolicy,
) -> dict[str, Any]:
    """Evaluate ptxas 0-spill / 0-stack status and optional compute-sanitizer cleanliness."""
    ptx = entry.get("ptxas") or entry.get("sass_audit")
    san = entry.get("sanitizer")

    ptx_present = isinstance(ptx, Mapping)
    total_spill_bytes = 0
    total_stack_bytes = 0
    nonzero_spills = 0
    max_regs: int | None = None
    arches_checked: list[str] = []
    fma_eff: float | None = None
    c2s_ratio: float | None = None

    if ptx_present:
        assert isinstance(ptx, Mapping)
        fma_eff = _opt_float(ptx.get("fma_efficiency_ratio"))
        c2s_ratio = _opt_float(ptx.get("compute_to_shuffle_ratio"))

        # Flat fields
        sb = _opt_int(ptx.get("spill_bytes"))
        if sb is None:
            ss = _opt_int(ptx.get("spill_store_bytes"))
            sl = _opt_int(ptx.get("spill_load_bytes"))
            if ss is not None or sl is not None:
                sb = (ss or 0) + (sl or 0)
        if sb is not None:
            total_spill_bytes += max(0, sb)
            if sb > 0:
                nonzero_spills += 1
        stk = _opt_int(ptx.get("stack_bytes"))
        if stk is not None:
            total_stack_bytes += max(0, stk)
        nz = _opt_int(ptx.get("total_nonzero_spills") if ptx.get("total_nonzero_spills") is not None else ptx.get("nonzero_spills"))
        if nz is not None:
            nonzero_spills = max(nonzero_spills, max(0, nz))
        rg = _opt_int(ptx.get("regs_per_thread") or ptx.get("max_regs"))
        if rg is not None:
            max_regs = rg if max_regs is None else max(max_regs, rg)

        # Nested per-arch or kernel lists (`sm_80`, `sm_86`, ..., `kernels`, `entries`)
        for k, v in ptx.items():
            if isinstance(v, Mapping) and (str(k).startswith("sm_") or "nonzero_spills" in v or "spill_bytes" in v):
                arches_checked.append(str(k))
                a_nz = _opt_int(v.get("nonzero_spills") or v.get("spilling_entries"))
                if a_nz is not None and a_nz > 0:
                    nonzero_spills += a_nz
                a_sb = _opt_int(v.get("spill_bytes"))
                if a_sb is None:
                    a_ss = _opt_int(v.get("spill_store_bytes"))
                    a_sl = _opt_int(v.get("spill_load_bytes"))
                    if a_ss is not None or a_sl is not None:
                        a_sb = (a_ss or 0) + (a_sl or 0)
                if a_sb is not None:
                    total_spill_bytes += max(0, a_sb)
                    if a_sb > 0:
                        nonzero_spills = max(nonzero_spills, 1)
                a_stk = _opt_int(v.get("stack_bytes"))
                if a_stk is not None:
                    total_stack_bytes += max(0, a_stk)
                a_rg = _opt_int(v.get("max_regs") or v.get("regs_per_thread"))
                if a_rg is not None:
                    max_regs = a_rg if max_regs is None else max(max_regs, a_rg)
        if isinstance(ptx.get("kernels"), list):
            for kern in ptx["kernels"]:
                if not isinstance(kern, Mapping):
                    continue
                ks = (_opt_int(kern.get("spill_store_bytes")) or 0) + (_opt_int(kern.get("spill_load_bytes")) or 0)
                ks = max(ks, _opt_int(kern.get("spill_bytes")) or 0)
                kstk = _opt_int(kern.get("stack_bytes")) or 0
                total_spill_bytes += ks
                total_stack_bytes += kstk
                if ks > 0:
                    nonzero_spills += 1
                krg = _opt_int(kern.get("registers") or kern.get("regs_per_thread"))
                if krg is not None:
                    max_regs = krg if max_regs is None else max(max_regs, krg)

        ptx_zero_spill = (total_spill_bytes == 0 and nonzero_spills == 0 and total_stack_bytes == 0)
        if ptx.get("all_zero_spills") is False:
            ptx_zero_spill = False
    else:
        ptx_zero_spill = None

    san_present = isinstance(san, Mapping)
    san_passed: bool | None = None
    san_errors = 0
    if san_present:
        assert isinstance(san, Mapping)
        for ek in ("memcheck_errors", "racecheck_errors", "synccheck_errors", "initcheck_errors", "total_errors"):
            ev = _opt_int(san.get(ek))
            if ev is not None and ev > 0:
                san_errors += ev
        if san.get("passed") is False:
            san_passed = False
        elif san_errors > 0:
            san_passed = False
        else:
            san_passed = True

    overall_ok: bool | None = None
    if ptx_present or san_present:
        ok = True
        if ptx_present and policy.require_zero_spills and not ptx_zero_spill:
            ok = False
        if san_present and not san_passed:
            ok = False
        overall_ok = ok

    return {
        "present": ptx_present,
        "passed": overall_ok,
        "zero_spill_ok": ptx_zero_spill,
        "total_spill_bytes": total_spill_bytes if ptx_present else None,
        "total_stack_bytes": total_stack_bytes if ptx_present else None,
        "nonzero_spills": nonzero_spills if ptx_present else None,
        "max_regs": max_regs,
        "arches_checked": sorted(set(arches_checked)),
        "fma_efficiency_ratio": round(fma_eff, 4) if fma_eff is not None else None,
        "compute_to_shuffle_ratio": round(c2s_ratio, 4) if c2s_ratio is not None else None,
        "sanitizer_present": san_present,
        "sanitizer_passed": san_passed,
        "sanitizer_errors": san_errors if san_present else None,
    }


def _evaluate_ab_stats(
    entry: Mapping[str, Any],
    policy: FleetGatePolicy,
) -> dict[str, Any]:
    """Evaluate counterbalanced AB/BA statistical gate (using rooflab.stats_gate when raw samples given)."""
    ab = entry.get("ab_ba") or entry.get("ab_stats")
    if not isinstance(ab, Mapping):
        return {"present": False, "passed": None, "verdict": "NOT_PROVIDED"}

    # Compute directly via paired_ab_analysis if raw baseline/candidate arrays are supplied
    base_arr = ab.get("baseline_samples") or ab.get("off_samples")
    cand_arr = ab.get("candidate_samples") or ab.get("on_samples")
    if isinstance(base_arr, list) and isinstance(cand_arr, list) and len(base_arr) >= 2 and len(base_arr) == len(cand_arr):
        orders = ab.get("pair_orders") if isinstance(ab.get("pair_orders"), list) else None
        rep = analyze_paired_ab(
            base_arr,
            cand_arr,
            pair_orders=orders,
            higher_is_better=bool(ab.get("higher_is_better", True)),
        )
        n_pairs = int(rep.n_pairs)
        mean_delta_pct = float(rep.mean_delta_pct)
        ci_lo = float(rep.t_ci95_low_pct)
        ci_hi = float(rep.t_ci95_high_pct)
        p_perm = float(rep.perm_p_two_sided)
        wins_str = f"{rep.wins}/{rep.n_pairs}"
        pos_bias = bool((rep.position_bias or {}).get("position_bias_warning", False))
        drift_warn = bool(rep.drift_warning)
        confound_warn = bool((rep.telemetry_correlation or {}).get("confound_warning", False)) or bool(ab.get("confound_warning", False))
        off_mean = float(rep.mean_off)
        on_mean = float(rep.mean_on)
        delta_us = _opt_float(ab.get("mean_delta_us_per_tok"))
    else:
        n_pairs = _opt_int(ab.get("n_pairs")) or 0
        mean_delta_pct = _opt_float(ab.get("mean_delta_pct"))
        ci_lo = _opt_float(ab.get("t_ci95_low_pct") if ab.get("t_ci95_low_pct") is not None else ab.get("ci95_low_pct"))
        ci_hi = _opt_float(ab.get("t_ci95_high_pct") if ab.get("t_ci95_high_pct") is not None else ab.get("ci95_high_pct"))
        ci_half = _opt_float(ab.get("ci95_half_pct"))
        if ci_lo is None and mean_delta_pct is not None and ci_half is not None:
            ci_lo = mean_delta_pct - ci_half
            ci_hi = mean_delta_pct + ci_half
        p_perm = _opt_float(
            ab.get("p_perm")
            if ab.get("p_perm") is not None
            else (
                ab.get("p_perm_one_sided")
                if ab.get("p_perm_one_sided") is not None
                else ab.get("perm_p_two_sided")
            )
        )
        wins_raw = ab.get("wins")
        wins_str = str(wins_raw) if wins_raw is not None else None
        pos_bias = bool(ab.get("position_bias_warning", False))
        if isinstance(ab.get("position_bias"), Mapping):
            pos_bias = pos_bias or bool(ab["position_bias"].get("position_bias_warning", False))
        drift_warn = bool(ab.get("drift_warning", False))
        confound_warn = bool(ab.get("confound_warning", False))
        if isinstance(ab.get("telemetry_correlation"), Mapping):
            confound_warn = confound_warn or bool(ab["telemetry_correlation"].get("confound_warning", False))
        off_mean = _opt_float(ab.get("off_mean_tps") if ab.get("off_mean_tps") is not None else ab.get("mean_off"))
        on_mean = _opt_float(ab.get("on_mean_tps") if ab.get("on_mean_tps") is not None else ab.get("mean_on"))
        delta_us = _opt_float(ab.get("mean_delta_us_per_tok"))

    if pos_bias or drift_warn or confound_warn:
        verdict = "CONFOUNDED"
        passed = False
    elif n_pairs < policy.min_ab_pairs:
        verdict = "INSUFFICIENT_N"
        passed = not policy.require_ab_win
    elif mean_delta_pct is not None and mean_delta_pct < 0.0 and (ci_hi is None or ci_hi < 0.0) and (p_perm is None or p_perm_passes(p_perm, max_p_perm=policy.max_p_perm)):
        verdict = "REGRESSION"
        passed = False
    elif (
        mean_delta_pct is not None
        and mean_delta_pct > policy.min_speedup_pct
        and (p_perm is not None and p_perm_passes(p_perm, max_p_perm=policy.max_p_perm))
        and (ci_lo is None or ci_lo > 0.0)
    ):
        verdict = "STAT_WIN"
        passed = True
    else:
        verdict = "NEUTRAL"
        passed = not policy.require_ab_win

    return {
        "present": True,
        "passed": passed,
        "verdict": verdict,
        "n_pairs": n_pairs,
        "off_mean": round(off_mean, 4) if off_mean is not None else None,
        "on_mean": round(on_mean, 4) if on_mean is not None else None,
        "mean_delta_pct": round(mean_delta_pct, 4) if mean_delta_pct is not None else None,
        "mean_delta_us_per_tok": round(delta_us, 3) if delta_us is not None else None,
        "ci95_low_pct": round(ci_lo, 4) if ci_lo is not None else None,
        "ci95_high_pct": round(ci_hi, 4) if ci_hi is not None else None,
        "p_perm": round(p_perm, 6) if p_perm is not None else None,
        "wins": wins_str,
        "position_bias_warning": pos_bias,
        "drift_warning": drift_warn,
        "confound_warning": confound_warn,
    }


def evaluate_fleet_entry(
    entry: Mapping[str, Any],
    *,
    policy: FleetGatePolicy | None = None,
) -> dict[str, Any]:
    """Evaluate a single (model, regime) record against all conservation and statistical gates."""
    pol = policy or FleetGatePolicy()
    model = _clean_ascii(entry.get("model") or entry.get("name") or "unknown").strip() or "unknown"
    regime = normalize_regime(entry.get("regime"))
    entry_id = _clean_ascii(entry.get("entry_id") or f"{model}::{regime}")

    cons = _evaluate_conservation_and_valleys(entry, pol)
    energy = _evaluate_energy_and_hygiene(entry, pol)
    parity = _evaluate_parity(entry, pol)
    spill = _evaluate_spill_and_sanitizer(entry, pol)
    ab = _evaluate_ab_stats(entry, pol)

    blocking_failures: list[str] = []
    warnings: list[str] = []

    # Law 1
    if cons["present"]:
        if not cons["passed"]:
            blocking_failures.append(
                f"CONSERVATION_VIOLATION: residual={cons['unexplained_residual_pct']}% > {pol.residual_warn_pct}%"
            )
    elif pol.require_all_gates:
        blocking_failures.append("MISSING_CONSERVATION_VALLEYS")
    else:
        warnings.append("NO_CONSERVATION_DATA")

    # Law 2
    if energy["present"]:
        for hf in energy["hygiene_failures"]:
            blocking_failures.append(f"HYGIENE_FAIL: {hf}")
        for hw in energy["hygiene_warnings"]:
            warnings.append(f"HYGIENE_WARN: {hw}")
    elif pol.require_all_gates:
        blocking_failures.append("MISSING_ENERGY_HYGIENE")

    # Law 3a: Logit-KLD parity
    if parity["present"]:
        if not parity["passed"]:
            blocking_failures.append(
                f"PARITY_FAIL: {parity['classification']} (kl={parity['kl_div']}, max_lp={parity['max_abs_logprob_diff']}, top1={parity['top1_agreement']}, nan={parity['nan_detected']})"
            )
    elif pol.require_all_gates:
        blocking_failures.append("MISSING_LOGIT_PARITY")

    # Law 3c: Output / rollback / zero-token contract (when output metadata or pages present)
    has_output_fields = any(
        entry.get(k) is not None for k in ("samples", "pages", "output_tokens", "n_pages", "complete_pages", "log_text")
    )
    if has_output_fields:
        out_contract = validate_bench_contract(
            samples=entry.get("samples") or entry.get("pages"),
            n_pages=entry.get("n_pages"),
            complete_pages=entry.get("complete_pages"),
            output_tokens=entry.get("output_tokens"),
            log_text=entry.get("log_text"),
            require_parity=False,
        )
        for bf in out_contract["blocking_failures"]:
            blocking_failures.append(f"OUTPUT_CONTRACT_FAIL: {bf}")

    # Law 3b: ptxas 0-spill + compute-sanitizer
    if spill["present"]:
        if pol.require_zero_spills and not spill["zero_spill_ok"]:
            blocking_failures.append(
                f"PTXAS_SPILL_FAIL: spill_bytes={spill['total_spill_bytes']}, nonzero_spills={spill['nonzero_spills']}, stack_bytes={spill['total_stack_bytes']}"
            )
    elif pol.require_all_gates:
        blocking_failures.append("MISSING_PTXAS_AUDIT")

    if spill["sanitizer_present"]:
        if not spill["sanitizer_passed"]:
            blocking_failures.append(f"SANITIZER_FAIL: errors={spill['sanitizer_errors']}")
    elif pol.require_sanitizer_clean:
        blocking_failures.append("MISSING_SANITIZER")

    # Law 4: Counterbalanced AB/BA stats
    if ab["present"]:
        if ab["verdict"] == "CONFOUNDED":
            blocking_failures.append(
                f"AB_CONFOUNDED: pos_bias={ab['position_bias_warning']}, drift={ab['drift_warning']}, confound={ab['confound_warning']}"
            )
        elif ab["verdict"] == "REGRESSION":
            blocking_failures.append(
                f"AB_REGRESSION: delta={ab['mean_delta_pct']}%, p_perm={ab['p_perm']}"
            )
        elif ab["verdict"] == "INSUFFICIENT_N":
            msg = f"AB_INSUFFICIENT_N: n_pairs={ab['n_pairs']} < {pol.min_ab_pairs}"
            if pol.require_ab_win:
                blocking_failures.append(msg)
            else:
                warnings.append(msg)
        elif ab["verdict"] == "NEUTRAL" and pol.require_ab_win:
            blocking_failures.append(
                f"AB_NO_STAT_WIN: delta={ab['mean_delta_pct']}%, p_perm={ab['p_perm']} > {pol.max_p_perm}"
            )
    elif pol.require_ab_win:
        blocking_failures.append("MISSING_AB_BA_STATS")

    if blocking_failures:
        gate_status = "FAIL"
    elif warnings:
        gate_status = "WARN"
    else:
        gate_status = "PASS"

    measured_tps = _opt_float(entry.get("measured_tps"))
    if measured_tps is None and ab.get("on_mean") is not None:
        measured_tps = _opt_float(ab.get("on_mean"))
    elif measured_tps is None and cons.get("wall_us") and cons["wall_us"] > 0:
        measured_tps = round(1e6 / float(cons["wall_us"]), 2)

    return _sanitize_finite(
        {
            "entry_id": entry_id,
            "model": model,
            "regime": regime,
            "arch": _clean_ascii(entry.get("arch")) if entry.get("arch") else None,
            "measured_tps": round(measured_tps, 2) if measured_tps is not None else None,
            "gate_status": gate_status,
            "passed": len(blocking_failures) == 0,
            "blocking_failures": blocking_failures,
            "warnings": warnings,
            "conservation_valleys": cons,
            "energy_hygiene": energy,
            "logit_parity": parity,
            "spill_sanitizer": spill,
            "ab_stats": ab,
            "sources": list(entry.get("_sources") or ([entry["_source"]] if entry.get("_source") else [])),
        }
    )


def audit_fleet(
    inputs: Sequence[str | Path | Mapping[str, Any]],
    *,
    policy: FleetGatePolicy | None = None,
    default_regime: str | None = None,
    merge_same_key: bool = True,
    label: str | None = None,
) -> dict[str, Any]:
    """Run a 1-command fleet audit synthesizing multi-model x multi-regime conservation scorecards."""
    pol = policy or FleetGatePolicy()
    raw_entries = load_fleet_inputs(inputs, default_regime=default_regime)
    if not raw_entries:
        raise ValueError("No fleet audit entries loaded from inputs")

    if merge_same_key:
        by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
        ordered_keys: list[tuple[str, str, str]] = []
        for raw in raw_entries:
            m = _clean_ascii(raw.get("model") or raw.get("name") or "unknown").strip() or "unknown"
            r = normalize_regime(raw.get("regime"))
            eid = _clean_ascii(raw.get("entry_id") or "")
            key = (m, r, eid)
            if key in by_key:
                by_key[key] = _merge_entry_dicts(by_key[key], raw)
            else:
                base = dict(raw)
                base["model"] = m
                base["regime"] = r
                by_key[key] = base
                ordered_keys.append(key)
        prepared = [by_key[k] for k in ordered_keys]
    else:
        prepared = [dict(r) for r in raw_entries]

    evaluated = [evaluate_fleet_entry(e, policy=pol) for e in prepared]

    # Build multi-model x multi-regime matrix
    models = list(dict.fromkeys(e["model"] for e in evaluated))
    seen_regimes = list(dict.fromkeys(e["regime"] for e in evaluated))
    regimes = [r for r in CANONICAL_REGIMES if r in seen_regimes] + [
        r for r in seen_regimes if r not in CANONICAL_REGIMES
    ]

    matrix: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in models}
    for e in evaluated:
        cv = e["conservation_valleys"]
        eh = e["energy_hygiene"]
        lp = e["logit_parity"]
        sp = e["spill_sanitizer"]
        ab = e["ab_stats"]
        matrix[e["model"]][e["regime"]] = {
            "gate_status": e["gate_status"],
            "passed": e["passed"],
            "measured_tps": e["measured_tps"],
            "wall_us": cv.get("wall_us"),
            "residual_pct": cv.get("unexplained_residual_pct"),
            "pct_below_75_stream": cv.get("pct_time_below_75_stream"),
            "recoverable_us": cv.get("recoverable_us_valleys_incl_host"),
            "total_j_per_tok": eh.get("total_j_per_tok"),
            "gpu_j_per_tok": eh.get("gpu_j_per_tok"),
            "parity_class": lp.get("classification") if lp.get("present") else None,
            "zero_spill_ok": sp.get("zero_spill_ok"),
            "ab_verdict": ab.get("verdict"),
            "ab_delta_pct": ab.get("mean_delta_pct"),
            "n_blocking_failures": len(e["blocking_failures"]),
        }

    # Aggregate ranked top recoverable microsecond valleys across all models and regimes
    valley_queue: list[dict[str, Any]] = []
    for e in evaluated:
        cv = e["conservation_valleys"]
        if not cv.get("present"):
            continue
        wall_us = _opt_float(cv.get("wall_us")) or 0.0
        for op in cv.get("top_valley_offenders") or []:
            rec = _opt_float(op.get("recoverable_us_at_target")) or 0.0
            if rec <= 0.0:
                continue
            speedup_cap = (wall_us / max(1e-6, wall_us - rec)) if wall_us > rec else None
            valley_queue.append(
                {
                    "model": e["model"],
                    "regime": e["regime"],
                    "target_site": op.get("name"),
                    "op_type": op.get("op_type"),
                    "valley_band": op.get("valley_band"),
                    "op_us": op.get("us"),
                    "eff_gbps": op.get("eff_gbps"),
                    "stream_util_pct": op.get("stream_util_pct"),
                    "recoverable_us": round(rec, 3),
                    "wall_us": round(wall_us, 3) if wall_us > 0 else None,
                    "est_speedup_ceiling_x": round(speedup_cap, 4) if speedup_cap is not None else None,
                }
            )
        fb = cv.get("five_bar_decomposition_us")
        if isinstance(fb, Mapping):
            t_host = _finite_float(fb.get("T_host_sync_d2h_us"), 0.0)
            if t_host >= 5.0:
                speedup_cap = (wall_us / max(1e-6, wall_us - t_host)) if wall_us > t_host else None
                valley_queue.append(
                    {
                        "model": e["model"],
                        "regime": e["regime"],
                        "target_site": "T_host_sync_d2h",
                        "op_type": "HOST_SYNC_D2H",
                        "valley_band": "DEAD_VALLEY_LT10",
                        "op_us": round(t_host, 3),
                        "eff_gbps": 0.0,
                        "stream_util_pct": 0.0,
                        "recoverable_us": round(t_host, 3),
                        "wall_us": round(wall_us, 3) if wall_us > 0 else None,
                        "est_speedup_ceiling_x": round(speedup_cap, 4) if speedup_cap is not None else None,
                    }
                )
    valley_queue.sort(key=lambda x: (-x["recoverable_us"], x["model"], x["regime"], str(x["target_site"])))
    for rank_idx, item in enumerate(valley_queue, start=1):
        item["rank"] = rank_idx

    # Aggregate energy totals
    gpu_j_vals = [e["energy_hygiene"]["gpu_joules"] for e in evaluated if e["energy_hygiene"].get("gpu_joules") is not None]
    host_j_vals = [e["energy_hygiene"]["host_total_joules"] for e in evaluated if e["energy_hygiene"].get("host_total_joules") is not None]
    sys_j_vals = [e["energy_hygiene"]["total_system_joules"] for e in evaluated if e["energy_hygiene"].get("total_system_joules") is not None]

    n_pass = sum(1 for e in evaluated if e["gate_status"] == "PASS")
    n_warn = sum(1 for e in evaluated if e["gate_status"] == "WARN")
    n_fail = sum(1 for e in evaluated if e["gate_status"] == "FAIL")

    def _gate_tally(section: str) -> dict[str, int]:
        p = sum(1 for e in evaluated if e[section].get("present") and e[section].get("passed") is True)
        f = sum(1 for e in evaluated if e[section].get("present") and e[section].get("passed") is False)
        m = sum(1 for e in evaluated if not e[section].get("present"))
        return {"passed": p, "failed": f, "missing": m}

    return _sanitize_finite(
        {
            "schema": FLEET_AUDIT_SCHEMA,
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "label": _clean_ascii(label) if label else "Fleet Conservation Audit",
            "policy": asdict(pol),
            "models": models,
            "regimes": regimes,
            "canonical_regimes": list(CANONICAL_REGIMES),
            "n_entries": len(evaluated),
            "n_pass": n_pass,
            "n_warn": n_warn,
            "n_fail": n_fail,
            "overall_passed": n_fail == 0,
            "gate_summary": {
                "conservation_valleys": _gate_tally("conservation_valleys"),
                "energy_hygiene": _gate_tally("energy_hygiene"),
                "logit_parity": _gate_tally("logit_parity"),
                "spill_sanitizer": _gate_tally("spill_sanitizer"),
                "ab_stats": _gate_tally("ab_stats"),
            },
            "energy_totals": {
                "gpu_joules_sum": round(sum(gpu_j_vals), 4) if gpu_j_vals else None,
                "host_joules_sum": round(sum(host_j_vals), 4) if host_j_vals else None,
                "total_system_joules_sum": round(sum(sys_j_vals), 4) if sys_j_vals else None,
                "entries_with_full_system_energy": sum(
                    1 for e in evaluated if e["energy_hygiene"].get("full_system_energy_available")
                ),
            },
            "matrix": matrix,
            "top_recoverable_valleys": valley_queue[:25],
            "entries": evaluated,
        }
    )


def fleet_audit_to_json(report: Mapping[str, Any]) -> str:
    """Serialize fleet audit report to strict finite JSON (`allow_nan=False`)."""
    return json.dumps(_sanitize_finite(report), indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _fmt_num(val: Any, fmt: str = ".2f", suffix: str = "") -> str:
    f = _opt_float(val)
    if f is None:
        return "-"
    return f"{f:{fmt}}{suffix}"


def render_fleet_audit_markdown(report: Mapping[str, Any]) -> str:
    """Render a clean GitHub-Flavored Markdown fleet conservation scorecard (zero em/en-dashes)."""
    lines: list[str] = []
    title = _clean_ascii(report.get("label") or "Fleet Conservation Audit")
    overall = "PASS" if report.get("overall_passed") else "FAIL"
    lines.append(f"# Rooflab Fleet Audit Scorecard: {title}")
    lines.append("")
    lines.append(
        f"- **Overall Gate:** `{overall}` "
        f"(`{report.get('n_pass', 0)}` PASS, `{report.get('n_warn', 0)}` WARN, `{report.get('n_fail', 0)}` FAIL "
        f"across `{report.get('n_entries', 0)}` model-regime entries)"
    )
    lines.append(f"- **Generated (UTC):** `{report.get('generated_utc', '-')}`")
    et = report.get("energy_totals") or {}
    if et.get("gpu_joules_sum") is not None or et.get("host_joules_sum") is not None:
        lines.append(
            f"- **Measured Energy Totals:** GPU `{_fmt_num(et.get('gpu_joules_sum'), '.2f', ' J')}` | "
            f"Host RAPL `{_fmt_num(et.get('host_joules_sum'), '.2f', ' J')}` | "
            f"System `{_fmt_num(et.get('total_system_joules_sum'), '.2f', ' J')}` "
            f"(full-system pairs: `{et.get('entries_with_full_system_energy', 0)}`)"
        )
    lines.append("")

    # 1. Multi-Model x Multi-Regime Matrix
    models = report.get("models") or []
    regimes = report.get("regimes") or list(CANONICAL_REGIMES)
    matrix = report.get("matrix") or {}
    lines.append("## Multi-Model x Multi-Regime Matrix")
    lines.append("")
    header = "| Model | " + " | ".join(_clean_ascii(r) for r in regimes) + " |"
    sep = "| :--- | " + " | ".join(":---" for _ in regimes) + " |"
    lines.append(header)
    lines.append(sep)
    for m in models:
        cells: list[str] = []
        row_map = matrix.get(m) or {}
        for r in regimes:
            cell = row_map.get(r)
            if not cell:
                cells.append("-")
                continue
            tps = _fmt_num(cell.get("measured_tps"), ".1f", " t/s") if cell.get("measured_tps") is not None else ""
            ab_d = cell.get("ab_delta_pct")
            ab_s = f" ({ab_d:+.2f}%)" if ab_d is not None else ""
            cells.append(f"`{cell['gate_status']}` {tps}{ab_s}".strip())
        lines.append(f"| `{_clean_ascii(m)}` | " + " | ".join(cells) + " |")
    lines.append("")

    # 2. Detailed Conservation, Energy, Parity, Spill & AB/BA Table
    lines.append("## Detailed Gate Breakdown")
    lines.append("")
    lines.append(
        "| Model | Regime | Gate | Wall (us) | Resid % | <75% Valley | Recov (us) | GPU+Host J/tok | Parity | Spill | AB/BA |"
    )
    lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- |")
    for e in report.get("entries") or []:
        cv = e.get("conservation_valleys") or {}
        eh = e.get("energy_hygiene") or {}
        lp = e.get("logit_parity") or {}
        sp = e.get("spill_sanitizer") or {}
        ab = e.get("ab_stats") or {}

        par_s = "-"
        if lp.get("present"):
            par_s = f"{lp.get('classification')} (KL={_fmt_num(lp.get('kl_div'), '.2e')})"
        sp_s = "-"
        if sp.get("present"):
            sp_s = "0-spill" if sp.get("zero_spill_ok") else f"SPILL({sp.get('total_spill_bytes')}B)"
        ab_s = "-"
        if ab.get("present"):
            d_s = f"{ab['mean_delta_pct']:+.2f}%" if ab.get("mean_delta_pct") is not None else "-"
            ab_s = f"{ab.get('verdict')} ({d_s}, N={ab.get('n_pairs')})"

        lines.append(
            f"| `{_clean_ascii(e.get('model'))}` | {_clean_ascii(e.get('regime'))} | `{e.get('gate_status')}` | "
            f"{_fmt_num(cv.get('wall_us'), '.1f')} | {_fmt_num(cv.get('unexplained_residual_pct'), '.3f', '%')} | "
            f"{_fmt_num(cv.get('pct_time_below_75_stream'), '.1f', '%')} | "
            f"{_fmt_num(cv.get('recoverable_us_valleys_incl_host'), '.1f')} | "
            f"{_fmt_num(eh.get('total_j_per_tok'), '.4f')} | "
            f"{_clean_ascii(par_s)} | {_clean_ascii(sp_s)} | {_clean_ascii(ab_s)} |"
        )
    lines.append("")

    # 3. Top Recoverable Microsecond Valleys
    top_v = report.get("top_recoverable_valleys") or []
    if top_v:
        lines.append("## Top Recoverable Microsecond Valleys")
        lines.append("")
        lines.append("| Rank | Model | Regime | Target Site | Band | Eff GB/s | Recov (us/tok) | Ceil (x) |")
        lines.append("| ---: | :--- | :--- | :--- | :--- | ---: | ---: | ---: |")
        for v in top_v[:10]:
            lines.append(
                f"| {v.get('rank')} | `{_clean_ascii(v.get('model'))}` | {_clean_ascii(v.get('regime'))} | "
                f"`{_clean_ascii(v.get('target_site'))}` | `{_clean_ascii(v.get('valley_band'))}` | "
                f"{_fmt_num(v.get('eff_gbps'), '.1f')} | {_fmt_num(v.get('recoverable_us'), '.1f')} | "
                f"{_fmt_num(v.get('est_speedup_ceiling_x'), '.3f', 'x')} |"
            )
        lines.append("")

    # 4. Blocking Failures
    failed_entries = [e for e in (report.get("entries") or []) if e.get("blocking_failures")]
    if failed_entries:
        lines.append("## Blocking Gate Failures")
        lines.append("")
        for e in failed_entries:
            lines.append(f"- `{_clean_ascii(e.get('model'))}` [{_clean_ascii(e.get('regime'))}]:")
            for bf in e["blocking_failures"]:
                lines.append(f"  - {_clean_ascii(bf)}")
        lines.append("")

    return "\n".join(lines)


def render_fleet_audit_ascii(report: Mapping[str, Any], *, max_width: int = 78) -> str:
    """Render a <= 78-col pure-ASCII terminal summary of audit_fleet()."""
    overall = "PASS" if report.get("overall_passed") else "FAIL"
    gs = report.get("gate_summary") or {}
    et = report.get("energy_totals") or {}

    rows: list[str] = [
        f"Overall   : {overall} (PASS={report.get('n_pass', 0)} WARN={report.get('n_warn', 0)} FAIL={report.get('n_fail', 0)} / {report.get('n_entries', 0)})",
        f"Regimes   : {', '.join(_clean_ascii(r) for r in (report.get('regimes') or []))}",
        f"Law 1 Con : pass={gs.get('conservation_valleys', {}).get('passed', 0)} fail={gs.get('conservation_valleys', {}).get('failed', 0)}",
        f"Law 2 Hyg : pass={gs.get('energy_hygiene', {}).get('passed', 0)} fail={gs.get('energy_hygiene', {}).get('failed', 0)} "
        f"| SysJ={_fmt_num(et.get('total_system_joules_sum'), '.1f', 'J')}",
        f"Law 3 Par : pass={gs.get('logit_parity', {}).get('passed', 0)} fail={gs.get('logit_parity', {}).get('failed', 0)} "
        f"| 0-Spill pass={gs.get('spill_sanitizer', {}).get('passed', 0)} fail={gs.get('spill_sanitizer', {}).get('failed', 0)}",
        f"AB/BA Gate: pass={gs.get('ab_stats', {}).get('passed', 0)} fail={gs.get('ab_stats', {}).get('failed', 0)}",
        "---",
        f"{'Model':<22} {'Regime':<12} {'Gate':<5} {'Resid%':>7} {'Recov':>8} {'AB/BA':>10}",
    ]

    for e in (report.get("entries") or [])[:12]:
        cv = e.get("conservation_valleys") or {}
        ab = e.get("ab_stats") or {}
        m_nm = _clean_ascii(e.get("model", ""))[:22]
        r_nm = _clean_ascii(e.get("regime", ""))[:12]
        g_nm = _clean_ascii(e.get("gate_status", ""))[:5]
        res_s = _fmt_num(cv.get("unexplained_residual_pct"), ".2f", "%")
        rec_s = _fmt_num(cv.get("recoverable_us_valleys_incl_host"), ".1f")
        ab_s = (
            f"{ab['mean_delta_pct']:+.2f}%"
            if (ab.get("present") and ab.get("mean_delta_pct") is not None)
            else "-"
        )
        rows.append(f"{m_nm:<22} {r_nm:<12} {g_nm:<5} {res_s:>7} {rec_s:>8} {ab_s:>10}")

    top_v = report.get("top_recoverable_valleys") or []
    if top_v:
        v0 = top_v[0]
        rows.append("---")
        rows.append(
            f"#1 Valley : {v0.get('model')} [{v0.get('regime')}] {v0.get('target_site')} "
            f"({v0.get('recoverable_us')} us/tok)"
        )

    return _box_lines("ROOFLAB FLEET CONSERVATION SCORECARD", rows, max_width=max_width)
