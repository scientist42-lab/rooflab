"""Inside-Out 5-Layer Opportunity Scanner & NO-GO Feedback Loop (`rooflab discover`).

Pure Python >= 3.10 standard library (zero numpy, zero third-party deps, zero GPU execution).

Audits all 5 Inside-Out optimization layers from empirical hardware probes
(`rooflab cuda-bench layer-probe` / `profiles/layer_probe_atlas_v3.json`), host
health diagnostics (`rooflab doctor --json`), model sizing (`rooflab fit --json`),
and optional read-only GGUF headers/entropy (`--gguf`):

  Layer 0: Register pressure, occupancy retention, ptxas spills, & FMA/shuffle ratio
  Layer 1: L1/SMEM carveout, small-K tail alignment, router wave fill, & Q4_0 bias fold
  Layer 2: L2 bandwidth cliff, hardware cudaAccessPolicyWindow pinning, & op fusion
  Layer 3: VRAM/GDDR6X 18B Q4_0 SoA-128 repack, Shannon entropy, lm_head pruning, P2/TDP
  Layer 4: PCIe D2H logits elimination (GPU argmax/sampling) & Speculative K*/tree ROI

Every `NO-GO` includes a structured `nogo_feedback_loop` post-mortem (`failure_class`,
`root_cause_why`, `recheck_trigger`, `pivot_hypothesis`) supporting automatic
post-wave re-evaluation via `--recheck-nogos` and `rooflab autopilot`.
"""

from __future__ import annotations

import importlib.resources
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from .bubble_trace import TRACE_BYTES_UNDERREPORT_RATIO, check_trace_bytes_integrity
from .card import _atomic_write_text
from .cuda_microbench import compute_cross_layer_couplings
from .model_fit import (
    QUANT_BYTES_PER_WEIGHT,
    REFERENCE_FIT_CATALOG,
    _parse_gguf_stream,
    analyze_gguf_entropy,
    load_gguf_fit_spec,
)
from .spec_control import expected_unique_experts_cc

__all__ = [
    "DISCOVER_SCHEMA_VERSION",
    "HEADROOM_PUSH_PCT",
    "HEADROOM_WALL_PCT",
    "LAYER_LABELS",
    "NOGO_FAILURE_CLASSES",
    "TARGET_CEILING_FRACTION",
    "TRACE_BYTES_UNDERREPORT_RATIO",
    "check_trace_bytes_integrity",
    "classify_headroom_status",
    "compute_measured_ceiling_target",
    "discover_to_json",
    "load_json_strict",
    "recheck_nogo_items",
    "render_discover_ascii",
    "render_discover_markdown",
    "run_discover",
    "write_discover_json",
]

DISCOVER_SCHEMA_VERSION = "1.0.0"

HEADROOM_WALL_PCT = 90.0
HEADROOM_PUSH_PCT = 70.0
TARGET_CEILING_FRACTION = 0.95

def _resolve_default_atlas_path() -> Path:
    """Locate packaged layer_probe_atlas_v3.json (wheel-safe via importlib.resources) with repo-root fallback."""
    try:
        res = importlib.resources.files("rooflab").joinpath("data/layer_probe_atlas_v3.json")
        cand = Path(str(res))
        if cand.is_file():
            return cand
    except Exception:
        pass
    pkg_cand = Path(__file__).resolve().parent / "data" / "layer_probe_atlas_v3.json"
    if pkg_cand.is_file():
        return pkg_cand
    return Path(__file__).resolve().parent.parent / "profiles" / "layer_probe_atlas_v3.json"


DEFAULT_ATLAS_PATH = _resolve_default_atlas_path()

NOGO_FAILURE_CLASSES: tuple[str, ...] = (
    "HARD_PHYSICS",
    "REGIME_BOUND",
    "DEPENDENCY_BLOCKED",
    "IMPLEMENTATION_BUG",
)

LAYER_LABELS: dict[int, str] = {
    0: "L0 Register/SASS",
    1: "L1 SMEM/K-Tail",
    2: "L2 Pinning/Fusion",
    3: "L3 VRAM/Quant/LMHead",
    4: "L4 PCIe/Spec-K*",
}

_STATUS_PRIORITY: dict[str, int] = {
    "GO": 0,
    "RECHECK_PROMOTED": 0,
    "PROBE_REQUIRED": 1,
    "NO-GO": 2,
}

_CTRL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")


def _ascii_clean(text: Any) -> str:
    """Enforce pure-ASCII with zero em/en-dashes and stripped control chars."""
    s = (
        str(text if text is not None else "")
        .replace("\u2014", "-")
        .replace("\u2013", "-")
        .replace("\u2212", "-")
        .replace("\t", " ")
    )
    s = _CTRL_CHARS_RE.sub(" ", s)
    return s.encode("ascii", errors="replace").decode("ascii")


def _finite_float(val: Any, default: float | None = None) -> float | None:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _finite_int(val: Any, default: int | None = None) -> int | None:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _sanitize_for_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float encountered in discover payload: {obj!r}")
        return obj
    if isinstance(obj, str):
        return _ascii_clean(obj)
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    return _ascii_clean(obj)


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not permitted: {token}")


def load_json_strict(path: str | Path) -> dict[str, Any]:
    """Load a regular JSON object file while rejecting NaN/Infinity tokens."""
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in {p.name}")
    return raw


def _canonical_quant(label: str | None) -> str:
    raw = str(label or "UNKNOWN").strip().upper()
    if not raw or raw == "UNKNOWN":
        return "UNKNOWN"
    for prefix in ("Q4_0", "Q4_K", "Q5_K", "Q6_K", "Q8_0", "IQ4_NL", "IQ4_XS", "F16", "BF16", "FP16", "F32", "NVFP4", "MXFP4"):
        if raw.startswith(prefix):
            return prefix if prefix != "FP16" else "F16"
    return raw


def _guess_catalog_spec(model_name: str | None) -> Any | None:
    if not model_name:
        return None
    target = re.sub(r"[^a-z0-9]+", "", model_name.lower())
    best = None
    best_score = 0
    for spec in REFERENCE_FIT_CATALOG:
        cand = re.sub(r"[^a-z0-9]+", "", spec.model_name.lower())
        if cand == target:
            return spec
        if cand in target or target in cand:
            if len(cand) > best_score:
                best = spec
                best_score = len(cand)
    return best


def _extract_atlas_context(
    atlas_data: Mapping[str, Any] | None,
    *,
    arch: str | None = None,
    preferred_gpu_name: str | None = None,
) -> dict[str, Any]:
    """Normalize either a multi-arch atlas JSON or single layer-probe JSON into flat Layer 0..3 metrics."""
    if atlas_data is None:
        return {
            "source": "missing",
            "arch": arch or "unknown",
            "probe_available": False,
            "gpu_name": "Unknown GPU",
            "cc_major": None,
            "cc_minor": None,
            "sm_count": None,
            "is_uma": False,
            "is_cpu_only": False,
            "couplings": {},
        }

    # Case 1: Single layer-probe report (`probe_vector`, `cross_layer_couplings`, `layers`, or flat fields)
    is_multi_atlas = isinstance(atlas_data.get("profiles"), Mapping) and isinstance(atlas_data.get("summary"), Mapping)
    has_single_probe_shape = (
        isinstance(atlas_data.get("probe_vector"), Mapping)
        or isinstance(atlas_data.get("layers"), Mapping)
        or (
            isinstance(atlas_data.get("cross_layer_couplings"), Mapping)
            and isinstance(atlas_data["cross_layer_couplings"].get("layers"), Mapping)
        )
        or "vram_stream_gbps" in atlas_data
        or "vram_stream_ldcg_gbps" in atlas_data
    )
    if has_single_probe_shape and not is_multi_atlas:
        raw_probe: dict[str, Any] = dict(atlas_data)
        pv_blk = atlas_data.get("probe_vector")
        if isinstance(pv_blk, Mapping):
            for k, v in pv_blk.items():
                if v is not None:
                    raw_probe.setdefault(k, v)
        cp_blk = atlas_data.get("cache_paths")
        if isinstance(cp_blk, Mapping):
            ldcs_blk = cp_blk.get("ldcs_streaming")
            if isinstance(ldcs_blk, Mapping) and ldcs_blk.get("ws_2mb_gbps") is not None:
                raw_probe.setdefault("ldcs_ws_2mb_gbps", ldcs_blk.get("ws_2mb_gbps"))
        clc_blk = atlas_data.get("cross_layer_couplings") if isinstance(atlas_data.get("cross_layer_couplings"), Mapping) else {}
        layers = atlas_data.get("layers") if isinstance(atlas_data.get("layers"), Mapping) else clc_blk.get("layers")
        if isinstance(layers, Mapping):
            l0 = layers.get("layer0_registers_exec") or {}
            l1 = layers.get("layer1_smem_l1_l2") or {}
            l2 = layers.get("layer2_vram_graph_sync") or {}
            l3 = layers.get("layer3_pcie_host") or {}
            raw_probe.setdefault("alpha_fma_vs_add_shfl", l0.get("alpha_fma_vs_add_shfl"))
            raw_probe.setdefault("measured_sm_ghz", l0.get("measured_sm_ghz"))
            raw_probe.setdefault("max_co_resident_blocks", l0.get("max_co_resident_blocks"))
            raw_probe.setdefault("L1_bw_gbps", l1.get("l1_bw_gbps"))
            raw_probe.setdefault("L1_cliff_mb", l1.get("l1_cliff_mb"))
            raw_probe.setdefault("l2_hw_mb", l1.get("l2_hw_mb"))
            raw_probe.setdefault("L2_cliff_mb", l1.get("l2_cliff_mb"))
            raw_probe.setdefault("L2_bw_gbps", l1.get("l2_bw_gbps"))
            raw_probe.setdefault("vram_stream_ldcs_gbps", l1.get("vram_stream_ldcs_gbps"))
            raw_probe.setdefault("smem_per_sm_bytes", l1.get("smem_per_sm_bytes"))
            raw_probe.setdefault("vram_stream_gbps", l2.get("vram_stream_gbps"))
            raw_probe.setdefault("cuda_graph_launch_overhead_us", l2.get("cuda_graph_launch_overhead_us"))
            raw_probe.setdefault("cuda_graph_us_per_node", l2.get("cuda_graph_us_per_node"))
            raw_probe.setdefault("atomic_grid_barrier_us", l2.get("atomic_grid_barrier_us"))
            raw_probe.setdefault("threadfence_us", l2.get("threadfence_us"))
            raw_probe.setdefault("pcie_d2h_gbps", l3.get("pcie_d2h_gbps"))
            raw_probe.setdefault("pcie_h2d_gbps", l3.get("pcie_h2d_gbps"))
            raw_probe.setdefault("pcie_logits_1mb_d2h_us", l3.get("pcie_logits_1mb_d2h_us"))
        couplings = dict(atlas_data.get("couplings") or clc_blk.get("couplings") or {})
        if not couplings and (raw_probe.get("vram_stream_gbps") or raw_probe.get("vram_stream_ldcg_gbps")):
            flat_for_c = dict(raw_probe)
            if "vram_stream_gbps" not in flat_for_c and raw_probe.get("vram_stream_ldcg_gbps"):
                flat_for_c["vram_stream_gbps"] = raw_probe["vram_stream_ldcg_gbps"]
            couplings = compute_cross_layer_couplings(flat_for_c).get("couplings") or {}
        gpu_blk = atlas_data.get("gpu") if isinstance(atlas_data.get("gpu"), Mapping) else {}
        gname = str(raw_probe.get("gpu_name") or gpu_blk.get("name") or "Probe GPU")
        pv_cc_maj = _finite_int(raw_probe.get("cc_major") or gpu_blk.get("cc_major"))
        pv_cc_min = _finite_int(raw_probe.get("cc_minor") or gpu_blk.get("cc_minor"))
        derived_arch = f"sm_{pv_cc_maj}{pv_cc_min}" if (pv_cc_maj is not None and pv_cc_min is not None) else None
        raw_arch = str(arch or raw_probe.get("arch") or gpu_blk.get("arch") or derived_arch or "sm_86")
        cc_m = re.match(r"^sm_(\d+)(\d)$", raw_arch)
        cc_major = pv_cc_maj if pv_cc_maj is not None else (int(cc_m.group(1)) if cc_m else None)
        cc_minor = pv_cc_min if pv_cc_min is not None else (int(cc_m.group(2)) if cc_m else None)
        vram_bw = _finite_float(raw_probe.get("vram_stream_ldcg_gbps")) or _finite_float(raw_probe.get("vram_stream_gbps"))
        ptxas_info = atlas_data.get("ptxas_audit") if isinstance(atlas_data.get("ptxas_audit"), Mapping) else {}
        spill_cnt = _finite_int(
            ((couplings.get("smem_to_co_residency_and_spills") or {}).get("kernels_with_local_spills")),
            0,
        ) or 0
        ptxas_zero_spills = raw_probe.get("ptxas_zero_spills")
        if ptxas_zero_spills is None and ptxas_info:
            ptxas_zero_spills = int(ptxas_info.get("spilling_kernels", 0) or 0) == 0
        if ptxas_zero_spills is None:
            ptxas_zero_spills = spill_cnt == 0
        tel_corr = atlas_data.get("telemetry_correlation") if isinstance(atlas_data.get("telemetry_correlation"), Mapping) else {}
        tel = (
            atlas_data.get("nvml_telemetry")
            if isinstance(atlas_data.get("nvml_telemetry"), Mapping)
            else atlas_data.get("telemetry_summary")
            if isinstance(atlas_data.get("telemetry_summary"), Mapping)
            else tel_corr.get("sensor_summary")
            if isinstance(tel_corr.get("sensor_summary"), Mapping)
            else {}
        )
        pcie_tel = atlas_data.get("pcie_link") if isinstance(atlas_data.get("pcie_link"), Mapping) else tel
        return {
            "source": "single_layer_probe",
            "arch": raw_arch,
            "probe_available": vram_bw is not None and vram_bw > 0.0,
            "gpu_name": gname,
            "cc_major": cc_major,
            "cc_minor": cc_minor,
            "sm_count": _finite_int(raw_probe.get("sm_count") or gpu_blk.get("sm_count")),
            "measured_sm_ghz": _finite_float(raw_probe.get("measured_sm_ghz")),
            "alpha_fma_vs_add_shfl": _finite_float(raw_probe.get("alpha_fma_vs_add_shfl")),
            "max_co_resident_blocks": _finite_int(raw_probe.get("max_co_resident_blocks")),
            "barrier_max_blocks_per_sm": _finite_int(raw_probe.get("barrier_max_blocks_per_sm")),
            "l1_bw_gbps": _finite_float(raw_probe.get("L1_bw_gbps") or raw_probe.get("l1_bw_gbps")),
            "l1_cliff_mb": _finite_float(raw_probe.get("L1_cliff_mb") or raw_probe.get("l1_cliff_mb")),
            "l2_bw_gbps": _finite_float(raw_probe.get("L2_bw_gbps") or raw_probe.get("l2_bw_gbps")),
            "l2_cliff_mb": _finite_float(raw_probe.get("L2_cliff_mb") or raw_probe.get("l2_cliff_mb")),
            "l2_hw_mb": _finite_float(raw_probe.get("l2_hw_mb") or gpu_blk.get("l2_hw_mb")),
            "ldcs_ws_2mb_gbps": _finite_float(raw_probe.get("ldcs_ws_2mb_gbps")),
            "vram_stream_gbps": vram_bw,
            "cuda_graph_us_per_node": _finite_float(raw_probe.get("cuda_graph_us_per_node")),
            "cuda_graph_launch_overhead_us": _finite_float(raw_probe.get("cuda_graph_launch_overhead_us")),
            "atomic_grid_barrier_us": _finite_float(raw_probe.get("atomic_grid_barrier_us")),
            "threadfence_us": _finite_float(raw_probe.get("threadfence_us")),
            "pcie_d2h_gbps": _finite_float(raw_probe.get("pcie_d2h_gbps")),
            "pcie_h2d_gbps": _finite_float(raw_probe.get("pcie_h2d_gbps")),
            "pcie_logits_1mb_d2h_us": _finite_float(raw_probe.get("pcie_logits_1mb_d2h_us")),
            "pcie_link_width": _finite_int(raw_probe.get("pcie_link_width") or pcie_tel.get("link_width")),
            "pcie_link_width_max": _finite_int(raw_probe.get("pcie_link_width_max") or pcie_tel.get("link_width_max")),
            "clk_mem_min_mhz": _finite_float(raw_probe.get("clk_mem_min_mhz") or tel.get("clk_mem_min_mhz")),
            "clk_mem_max_mhz": _finite_float(raw_probe.get("clk_mem_max_mhz") or tel.get("clk_mem_max_mhz")),
            "throttled_sample_count": _finite_int(raw_probe.get("throttled_sample_count") or tel.get("throttled_sample_count"), 0),
            "ptxas_zero_spills": bool(ptxas_zero_spills),
            "kernels_with_local_spills": spill_cnt,
            "is_uma": False,
            "is_cpu_only": False,
            "couplings": couplings,
        }

    # Case 2: Multi-arch Atlas (`summary`, `gpu.devices`, `plugin_slots`)
    summary_map = atlas_data.get("summary") if isinstance(atlas_data.get("summary"), Mapping) else {}
    gpu_sec = atlas_data.get("gpu") if isinstance(atlas_data.get("gpu"), Mapping) else {}
    devices_map = gpu_sec.get("devices") if isinstance(gpu_sec.get("devices"), Mapping) else {}
    plugin_slots = atlas_data.get("plugin_slots") if isinstance(atlas_data.get("plugin_slots"), Mapping) else {}
    couplings_map = atlas_data.get("couplings") if isinstance(atlas_data.get("couplings"), Mapping) else {}

    sel_arch = arch
    if not sel_arch and preferred_gpu_name:
        low_pref = preferred_gpu_name.lower()
        for candidate_arch, entry in summary_map.items():
            if isinstance(entry, Mapping):
                gn = str(entry.get("gpu_name") or "").lower()
                if gn and (gn in low_pref or low_pref in gn):
                    sel_arch = str(candidate_arch)
                    break
    if not sel_arch:
        ref = str(gpu_sec.get("reference_arch") or "")
        if ref and ref in summary_map:
            sel_arch = ref
        elif summary_map:
            sel_arch = next(iter(summary_map.keys()))
        else:
            sel_arch = "sm_86"

    s_entry = summary_map.get(sel_arch)
    d_entry = devices_map.get(sel_arch)
    if not isinstance(s_entry, Mapping):
        slot = plugin_slots.get(sel_arch) if isinstance(plugin_slots.get(sel_arch), Mapping) else {}
        return {
            "source": "atlas_plugin_slot_pending",
            "arch": sel_arch,
            "probe_available": False,
            "plugin_status": str(slot.get("status") or "PENDING_INGESTION"),
            "ingest_command": str(slot.get("ingest_command") or f"rooflab cuda-bench layer-probe --arch {sel_arch}"),
            "gpu_name": f"Pending Atlas Slot ({sel_arch})",
            "cc_major": _finite_int(slot.get("cc_major")),
            "cc_minor": _finite_int(slot.get("cc_minor")),
            "sm_count": None,
            "is_uma": False,
            "is_cpu_only": False,
            "couplings": {},
        }

    dev = d_entry if isinstance(d_entry, Mapping) else {}
    cc_str = str(s_entry.get("cc") or "")
    cc_parts = cc_str.split(".") if "." in cc_str else []
    cc_major = _finite_int(dev.get("cc_major") or (cc_parts[0] if len(cc_parts) >= 1 else None))
    cc_minor = _finite_int(dev.get("cc_minor") or (cc_parts[1] if len(cc_parts) >= 2 else None))
    c_entry = couplings_map.get(sel_arch) if isinstance(couplings_map.get(sel_arch), Mapping) else {}
    c_nested = c_entry.get("couplings") if isinstance(c_entry.get("couplings"), Mapping) else c_entry
    spill_cnt = _finite_int(
        ((c_nested.get("smem_to_co_residency_and_spills") or {}).get("kernels_with_local_spills"))
        if isinstance(c_nested, Mapping)
        else 0,
        0,
    ) or 0
    return {
        "source": "multi_arch_atlas",
        "arch": sel_arch,
        "probe_available": True,
        "gpu_name": str(s_entry.get("gpu_name") or dev.get("name") or sel_arch),
        "cc_major": cc_major,
        "cc_minor": cc_minor,
        "sm_count": _finite_int(s_entry.get("sm_count") or dev.get("sm_count")),
        "measured_sm_ghz": _finite_float(s_entry.get("measured_sm_ghz") or dev.get("measured_sm_ghz")),
        "alpha_fma_vs_add_shfl": _finite_float(s_entry.get("alpha_fma_vs_add_shfl")),
        "max_co_resident_blocks": _finite_int(s_entry.get("max_co_resident_blocks")),
        "barrier_max_blocks_per_sm": _finite_int(s_entry.get("barrier_max_blocks_per_sm")),
        "l1_bw_gbps": _finite_float(s_entry.get("l1_bw_gbps")),
        "l1_cliff_mb": _finite_float(s_entry.get("l1_cliff_mb")),
        "l2_bw_gbps": _finite_float(s_entry.get("l2_bw_gbps")),
        "l2_cliff_mb": _finite_float(s_entry.get("l2_cliff_mb")),
        "l2_hw_mb": _finite_float(s_entry.get("l2_hw_mb") or dev.get("l2_hw_mb")),
        "ldcs_ws_2mb_gbps": _finite_float(s_entry.get("ldcs_ws_2mb_gbps")),
        "vram_stream_gbps": _finite_float(s_entry.get("vram_stream_ldcg_gbps") or dev.get("vram_stream_gbps")),
        "cuda_graph_us_per_node": _finite_float(s_entry.get("cuda_graph_us_per_node")),
        "cuda_graph_launch_overhead_us": _finite_float(s_entry.get("cuda_graph_launch_overhead_us")),
        "atomic_grid_barrier_us": _finite_float(s_entry.get("atomic_grid_barrier_us")),
        "threadfence_us": _finite_float(s_entry.get("threadfence_us")),
        "pcie_d2h_gbps": _finite_float(s_entry.get("pcie_d2h_gbps")),
        "pcie_h2d_gbps": _finite_float(s_entry.get("pcie_h2d_gbps")),
        "pcie_logits_1mb_d2h_us": _finite_float(s_entry.get("pcie_logits_1mb_d2h_us")),
        "pcie_link_width": _finite_int(s_entry.get("pcie_link_width")),
        "pcie_link_width_max": _finite_int(s_entry.get("pcie_link_width_max")),
        "clk_mem_min_mhz": _finite_float(s_entry.get("clk_mem_min_mhz")),
        "clk_mem_max_mhz": _finite_float(s_entry.get("clk_mem_max_mhz")),
        "throttled_sample_count": _finite_int(s_entry.get("throttled_sample_count"), 0),
        "ptxas_zero_spills": bool(s_entry.get("ptxas_zero_spills", spill_cnt == 0)),
        "kernels_with_local_spills": spill_cnt,
        "is_uma": False,
        "is_cpu_only": False,
        "couplings": dict(c_nested) if isinstance(c_nested, Mapping) else {},
    }


def _select_doctor_nvidia_gpu(
    nv_devs: Sequence[Mapping[str, Any]],
    *,
    target_arch: str | None = None,
    preferred_gpu_name: str | None = None,
) -> tuple[int, Mapping[str, Any]]:
    """Select the target NVIDIA GPU from doctor telemetry instead of blindly taking GPU0."""
    arch_norm = str(target_arch or "").strip().lower()
    pref_norm = str(preferred_gpu_name or "").strip().lower()

    def _dev_arch(dev: Mapping[str, Any]) -> str:
        a = str(dev.get("arch") or "").strip().lower()
        if a:
            return a
        maj = _finite_int(dev.get("cc_major"))
        mn = _finite_int(dev.get("cc_minor"))
        if maj is not None and mn is not None:
            return f"sm_{maj}{mn}"
        return ""

    if arch_norm:
        for i, d in enumerate(nv_devs):
            if isinstance(d, Mapping) and _dev_arch(d) == arch_norm:
                idx = _finite_int(d.get("index"), i)
                return (idx if idx is not None else i), d

    if pref_norm:
        for i, d in enumerate(nv_devs):
            if isinstance(d, Mapping):
                gn = str(d.get("name") or "").strip().lower()
                if gn and (gn in pref_norm or pref_norm in gn):
                    idx = _finite_int(d.get("index"), i)
                    return (idx if idx is not None else i), d

    best_pos = 0
    best_vram = -1.0
    for i, d in enumerate(nv_devs):
        if not isinstance(d, Mapping):
            continue
        vram = _finite_float(d.get("vram_total_mib") or d.get("total_vram_mib"), 0.0) or 0.0
        if vram > best_vram:
            best_vram = vram
            best_pos = i
    sel = nv_devs[best_pos] if isinstance(nv_devs[best_pos], Mapping) else {}
    idx = _finite_int(sel.get("index"), best_pos)
    return (idx if idx is not None else best_pos), sel


def _extract_doctor_context(
    doctor_data: Mapping[str, Any] | None,
    *,
    target_arch: str | None = None,
    preferred_gpu_name: str | None = None,
) -> dict[str, Any]:
    """Extract NVML P2 clamp, sub-TDP cap, PCIe link downgrade, and swap state from `doctor --json`."""
    ctx: dict[str, Any] = {
        "available": doctor_data is not None,
        "overall_status": None,
        "gpu_names": [],
        "selected_gpu_index": None,
        "selected_gpu_name": None,
        "pstate": None,
        "p2_clamped": None,
        "p2_idle_unverified": False,
        "mem_clock_mhz": None,
        "max_mem_clock_mhz": None,
        "sub_tdp_power": None,
        "power_limit_w": None,
        "default_power_limit_w": None,
        "pcie_downgraded": None,
        "pcie_width": None,
        "pcie_width_max": None,
        "vm_swap_kb": None,
    }
    if not isinstance(doctor_data, Mapping):
        return ctx

    ctx["overall_status"] = str(doctor_data.get("overall_status") or "UNKNOWN")
    host_blk = doctor_data.get("host") if isinstance(doctor_data.get("host"), Mapping) else {}
    devs = doctor_data.get("devices") if isinstance(doctor_data.get("devices"), Mapping) else {}
    host_gpus = host_blk.get("gpus") if isinstance(host_blk.get("gpus"), list) else []
    dev_nv_gpus = devs.get("nvidia_gpus") if isinstance(devs.get("nvidia_gpus"), list) else []
    nv_devs = [
        d
        for d in (dev_nv_gpus or host_gpus)
        if isinstance(d, Mapping)
        and (
            dev_nv_gpus
            or str(d.get("vendor") or "nvidia").strip().lower() == "nvidia"
            or "nvidia" in str(d.get("name") or "").lower()
            or "geforce" in str(d.get("name") or "").lower()
            or "quadro" in str(d.get("name") or "").lower()
            or "rtx" in str(d.get("name") or "").lower()
        )
    ]
    sel_idx: int | None = None
    if nv_devs:
        sel_idx, d_sel = _select_doctor_nvidia_gpu(
            nv_devs,
            target_arch=target_arch,
            preferred_gpu_name=preferred_gpu_name,
        )
        ctx["gpu_names"] = [str(d.get("name") or "") for d in nv_devs if d.get("name")]
        ctx["selected_gpu_index"] = sel_idx
        ctx["selected_gpu_name"] = str(d_sel.get("name") or "") or None
        mem_c = _finite_float(d_sel.get("mem_clock_mhz"))
        max_c = _finite_float(d_sel.get("max_mem_clock_mhz"))
        ps = _finite_int(d_sel.get("pstate"))
        ctx["pstate"] = ps
        ctx["mem_clock_mhz"] = mem_c
        ctx["max_mem_clock_mhz"] = max_c
        is_idle_pstate = (ps is not None and ps >= 3) or (
            ps is None
            and mem_c is not None
            and max_c is not None
            and max_c > 0.0
            and mem_c < (0.75 * max_c)
        )
        if is_idle_pstate:
            ctx["p2_clamped"] = None
            ctx["p2_idle_unverified"] = True
        elif mem_c is not None and max_c is not None and max_c > 0.0:
            active_clamped = (0.75 * max_c) <= mem_c < (0.99 * max_c) and (ps is None or ps <= 2)
            ctx["p2_clamped"] = bool(ps == 2 or active_clamped)
        elif ps == 2:
            ctx["p2_clamped"] = True

        plim = _finite_float(d_sel.get("power_limit_w"))
        dlim = _finite_float(d_sel.get("default_power_limit_w") or d_sel.get("power_default_limit_w"))
        ctx["power_limit_w"] = plim
        ctx["default_power_limit_w"] = dlim
        if plim is not None and dlim is not None and dlim > 0.0:
            ctx["sub_tdp_power"] = plim < (0.97 * dlim)

        w_cur = _finite_int(d_sel.get("pcie_link_width") or d_sel.get("pcie_width"))
        w_max = _finite_int(d_sel.get("pcie_link_width_max") or d_sel.get("pcie_width_max"))
        ctx["pcie_width"] = w_cur
        ctx["pcie_width_max"] = w_max
        if w_cur is not None and w_max is not None:
            ctx["pcie_downgraded"] = w_cur < w_max

    sel_pfx = f"nvidia_gpu{sel_idx}_" if (sel_idx is not None and len(nv_devs) > 1) else None
    for chk in doctor_data.get("checks") or []:
        if not isinstance(chk, Mapping):
            continue
        cid = str(chk.get("id") or "")
        st = str(chk.get("status") or "").upper()
        meas_low = str(chk.get("measured") or "").lower()
        gpu_check_matches = (sel_pfx is None) or cid.startswith(sel_pfx) or (not cid.startswith("nvidia_gpu"))
        if gpu_check_matches and cid.endswith("_p2_clamp"):
            if st in ("WARN", "FAIL"):
                ctx["p2_clamped"] = True
                ctx["p2_idle_unverified"] = False
            elif "idle" in meas_low or "unverified" in meas_low:
                if ctx["p2_clamped"] is None:
                    ctx["p2_idle_unverified"] = True
            elif st == "PASS" and ctx["p2_clamped"] is None:
                ctx["p2_clamped"] = False
        if gpu_check_matches and cid.endswith("_power_limit"):
            if st in ("WARN", "FAIL"):
                ctx["sub_tdp_power"] = True
            elif st == "PASS" and ctx["sub_tdp_power"] is None:
                ctx["sub_tdp_power"] = False
        if gpu_check_matches and cid.endswith("_pcie_link") and st in ("WARN", "FAIL"):
            ctx["pcie_downgraded"] = True
        if cid == "host_swap_used" and st in ("WARN", "FAIL"):
            meas_s = str(chk.get("measured") or "")
            m_kb = re.search(r"VmSwap\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*kB", meas_s, re.IGNORECASE)
            m_mib = re.search(r"SwapUsed\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*MiB", meas_s, re.IGNORECASE)
            if m_kb:
                ctx["vm_swap_kb"] = int(round(float(m_kb.group(1))))
            elif m_mib:
                ctx["vm_swap_kb"] = int(round(float(m_mib.group(1)) * 1024.0))
            else:
                m_any = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(kB|KiB|MiB|MB)?", meas_s, re.IGNORECASE)
                if m_any:
                    val = float(m_any.group(1))
                    unit = (m_any.group(2) or "").lower()
                    if unit in ("mib", "mb"):
                        ctx["vm_swap_kb"] = int(round(val * 1024.0))
                    else:
                        ctx["vm_swap_kb"] = int(round(val))
    if ctx["vm_swap_kb"] is None:
        host_vm_sw = _finite_int(host_blk.get("vm_swap_kb"))
        if host_vm_sw is not None and host_vm_sw > 0:
            ctx["vm_swap_kb"] = host_vm_sw
    return ctx


def _extract_gguf_context(gguf_path: str | Path) -> dict[str, Any]:
    """Inspect GGUF header + bounded Shannon entropy + tensor quant composition using pure stdlib."""
    p = Path(gguf_path)
    if not p.is_file():
        raise FileNotFoundError(f"GGUF file not found: {gguf_path}")

    spec = load_gguf_fit_spec(p)
    ent = analyze_gguf_entropy(spec.local_paths or [p], time_budget_s=1.0)

    q_bytes: dict[str, int] = {}
    tot_bytes = 0
    fsize = p.stat().st_size
    with p.open("rb") as fh:
        parsed = _parse_gguf_stream(fh, total_len=fsize, source_label=p.name, file_bytes=fsize)
        for _tname, t_label, _off, nb, _blk, _tsz in parsed.get("tensor_entries") or ():
            q_bytes[t_label] = q_bytes.get(t_label, 0) + int(nb)
            tot_bytes += int(nb)
    q_shares = {
        k: round(float(v) / float(max(1, tot_bytes)), 4)
        for k, v in sorted(q_bytes.items(), key=lambda kv: -kv[1])
    }
    return {
        "source": "gguf",
        "model_name": spec.model_name,
        "quant": spec.quant,
        "architecture": spec.architecture,
        "total_weight_mib": round(spec.total_weight_mib, 2),
        "active_weight_mib": round(spec.active_weight_mib, 2),
        "shared_weight_mib": round(spec.shared_weight_mib, 2),
        "expert_weight_mib": round(spec.expert_weight_mib, 2),
        "lm_head_mib": round(spec.lm_head_mib, 2),
        "tied_embeddings": bool(spec.tied_embeddings),
        "vocab_size": int(spec.vocab_size),
        "d_model": int(spec.d_model),
        "dense_ff_dim": int(spec.dense_ff_dim),
        "expert_ff_dim": int(spec.expert_ff_dim),
        "n_layers": int(spec.n_layers),
        "expert_count": int(spec.expert_count),
        "experts_active": int(spec.experts_active),
        "is_sparse_moe": bool(spec.is_sparse_moe),
        "quant_byte_shares": q_shares,
        "entropy_analysis": ent,
    }


def _extract_model_context(
    *,
    fit_data: Mapping[str, Any] | None = None,
    gguf_ctx: Mapping[str, Any] | None = None,
    workload_preset: str | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Build normalized model context from `--gguf`, `--fit`, or catalog preset."""
    if gguf_ctx is not None:
        return dict(gguf_ctx)

    if isinstance(fit_data, Mapping):
        results = fit_data.get("models") or fit_data.get("results") or []
        row: Mapping[str, Any] | None = None
        if isinstance(results, list) and results:
            if model_name:
                low_m = model_name.lower()
                row = next((r for r in results if isinstance(r, Mapping) and low_m in str(r.get("model_name") or "").lower()), None)
            if row is None:
                rec_name = str((fit_data.get("recommendations") or {}).get("fastest_runnable") or "")
                if rec_name:
                    row = next((r for r in results if isinstance(r, Mapping) and r.get("model_name") == rec_name), None)
            if row is None:
                row = next((r for r in results if isinstance(r, Mapping) and r.get("placement_mode") != "OOM"), results[0])
        elif "active_weight_mib" in fit_data and "model_name" in fit_data:
            row = fit_data

        if isinstance(row, Mapping):
            mname = str(row.get("model_name") or model_name or "Model")
            cat = _guess_catalog_spec(mname)
            quant_str = str(row.get("quant") or (cat.quant if cat else "Q4_K"))
            vocab_sz = _finite_int(row.get("vocab_size") or (cat.vocab_size if cat else 0), 0) or 0
            if vocab_sz <= 0:
                vocab_sz = 128256
            active_mib = _finite_float(row.get("active_weight_mib"), 1024.0) or 1024.0
            d_model = _finite_int(row.get("d_model") or (cat.d_model if cat else 0), 0) or 0
            lm_head_mib = _finite_float(row.get("lm_head_mib") or (cat.lm_head_mib if cat else 0.0), 0.0) or 0.0
            if lm_head_mib <= 0.0 and vocab_sz > 0 and d_model > 0:
                bpe = QUANT_BYTES_PER_WEIGHT.get(_canonical_quant(quant_str), 0.5625)
                lm_head_mib = (float(vocab_sz) * float(d_model) * float(bpe)) / (1024.0 * 1024.0)
            deep_blk = row.get("deep_analysis") if isinstance(row.get("deep_analysis"), Mapping) else {}
            ent_blk = deep_blk.get("entropy_analysis") if isinstance(deep_blk.get("entropy_analysis"), Mapping) else None
            return {
                "source": "fit_json",
                "model_name": mname,
                "quant": quant_str,
                "architecture": str(row.get("architecture") or (cat.architecture if cat else "unknown")),
                "total_weight_mib": _finite_float(row.get("total_weight_mib"), active_mib) or active_mib,
                "active_weight_mib": active_mib,
                "lm_head_mib": round(lm_head_mib, 2),
                "tied_embeddings": bool(row.get("tied_embeddings", cat.tied_embeddings if cat else False)),
                "vocab_size": vocab_sz,
                "d_model": d_model or (cat.d_model if cat else 4096),
                "dense_ff_dim": _finite_int(row.get("dense_ff_dim") or (cat.dense_ff_dim if cat else 0), 0) or 0,
                "expert_ff_dim": _finite_int(row.get("expert_ff_dim") or (cat.expert_ff_dim if cat else 0), 0) or 0,
                "n_layers": _finite_int(row.get("n_layers") or (cat.n_layers if cat else 32), 32) or 32,
                "expert_count": _finite_int(row.get("expert_count") or (cat.expert_count if cat else 0), 0) or 0,
                "experts_active": _finite_int(row.get("experts_active") or (cat.experts_active if cat else 0), 0) or 0,
                "is_sparse_moe": bool(row.get("is_sparse_moe", cat.is_sparse_moe if cat else False)),
                "pred_tg_tps": _finite_float(row.get("pred_tg_tps")),
                "measured_tg_tps": _finite_float(row.get("measured_tg_tps") or row.get("measured_tok_s")),
                "silicon_ceiling_tg_tps": _finite_float(row.get("silicon_ceiling_tg_tps")),
                "placement_mode": str(row.get("placement_mode") or "FULL_GPU"),
                "vocab_d2h_us": _finite_float(row.get("vocab_d2h_us")),
                "entropy_analysis": dict(ent_blk) if ent_blk else None,
                "fit_hardware": dict(fit_data.get("hardware") or {}) if isinstance(fit_data.get("hardware"), Mapping) else {},
            }

    # Optional catalog fallback when --workload or --model-name is given
    cat = _guess_catalog_spec(workload_preset or model_name)
    if cat is not None:
        return {
            "source": "catalog_preset",
            "model_name": cat.model_name,
            "quant": cat.quant,
            "architecture": cat.architecture,
            "total_weight_mib": round(cat.total_weight_mib, 2),
            "active_weight_mib": round(cat.active_weight_mib, 2),
            "lm_head_mib": round(cat.lm_head_mib or cat.token_embd_mib, 2),
            "tied_embeddings": bool(cat.tied_embeddings),
            "vocab_size": int(cat.vocab_size) if cat.vocab_size > 0 else 128256,
            "d_model": int(cat.d_model),
            "dense_ff_dim": int(cat.dense_ff_dim),
            "expert_ff_dim": int(cat.expert_ff_dim),
            "n_layers": int(cat.n_layers),
            "expert_count": int(cat.expert_count),
            "experts_active": int(cat.experts_active),
            "is_sparse_moe": bool(cat.is_sparse_moe),
            "quant_byte_shares": {},
            "entropy_analysis": None,
        }

    return {
        "source": "generic_prior",
        "model_name": model_name or "Generic-Model",
        "quant": "UNKNOWN",
        "total_weight_mib": None,
        "active_weight_mib": None,
        "lm_head_mib": None,
        "tied_embeddings": False,
        "vocab_size": 0,
        "d_model": 0,
        "dense_ff_dim": 0,
        "expert_ff_dim": 0,
        "n_layers": 32,
        "expert_count": 0,
        "experts_active": 0,
        "is_sparse_moe": False,
        "quant_byte_shares": {},
        "entropy_analysis": None,
    }


def _nogo_postmortem(
    *,
    failure_class: str,
    root_cause_why: str,
    recheck_trigger: str,
    pivot_hypothesis: str,
    blocked_potential_us: float = 0.0,
    min_t_tok_drop_pct: float = 15.0,
    regime_share_pct: float = 1.5,
    blocking_deps: Sequence[str] = (),
    bug_key: str | None = None,
    require_hardware_change: bool = False,
) -> dict[str, Any]:
    if failure_class not in NOGO_FAILURE_CLASSES:
        raise ValueError(f"Unsupported NO-GO failure_class {failure_class!r}")
    return {
        "failure_class": failure_class,
        "root_cause_why": root_cause_why,
        "recheck_trigger": recheck_trigger,
        "pivot_hypothesis": pivot_hypothesis,
        "blocked_potential_us": round(max(0.0, float(blocked_potential_us)), 2),
        "nogo_rule": {
            "failure_class": failure_class,
            "min_t_tok_drop_pct": round(float(min_t_tok_drop_pct), 2),
            "regime_share_pct": round(float(regime_share_pct), 2),
            "blocking_deps": [str(d) for d in blocking_deps],
            "bug_key": str(bug_key) if bug_key else None,
            "require_hardware_change": bool(require_hardware_change),
        },
    }


def _make_opportunity(
    *,
    opp_id: str,
    layer: int,
    title: str,
    status: str,
    est_savings_us: float,
    baseline_us: float,
    stop_threshold: str,
    action: str,
    evidence: Mapping[str, Any],
    blocker_key: str | None = None,
    nogo_postmortem: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    sav = round(max(0.0, float(est_savings_us)), 2)
    pct = round((sav / max(1.0, baseline_us)) * 100.0, 2) if status != "NO-GO" else 0.0
    rec: dict[str, Any] = {
        "id": opp_id,
        "layer": int(layer),
        "layer_label": LAYER_LABELS[int(layer)],
        "title": title,
        "status": status,
        "est_savings_us": 0.0 if status == "NO-GO" else sav,
        "est_pct_of_baseline": pct,
        "stop_threshold": stop_threshold,
        "action": action,
        "evidence": dict(evidence),
    }
    if blocker_key:
        rec["blocker_key"] = blocker_key
    if status == "NO-GO":
        if nogo_postmortem is None:
            raise ValueError(f"NO-GO opportunity {opp_id!r} missing mandatory nogo_postmortem")
        pm = dict(nogo_postmortem)
        rec["failure_class"] = pm["failure_class"]
        rec["root_cause_why"] = pm["root_cause_why"]
        rec["recheck_trigger"] = pm["recheck_trigger"]
        rec["pivot_hypothesis"] = pm["pivot_hypothesis"]
        rec["nogo_postmortem"] = pm
    return rec


def _ozaki_fp64_decode_nogo(baseline_us: float) -> dict[str, Any]:
    """Classify Ozaki-II INT8 CRT FP64 emulation (arXiv:2609.37693) cleanly across LLM vs HPC."""
    return _make_opportunity(
        opp_id="L0_ozaki_fp64_emulation",
        layer=0,
        title="Ozaki-II INT8 Tensor Core FP64 CRT Emulation (LLM Decode vs HPC GEMM)",
        status="NO-GO",
        est_savings_us=0.0,
        baseline_us=baseline_us,
        stop_threshold="HARD NO-GO for memory-bound LLM decode; GO only for compute-bound FP64 HPC GEMMs via `rooflab cuda-bench ozaki-fp64`.",
        action="Keep Q4/Q8 weights for LLM decode; run `rooflab cuda-bench ozaki-fp64` when benchmarking scientific FP64 HPC GEMMs on consumer Tensor Cores.",
        evidence={"reference": "arXiv:2609.37693", "regime_llm_decode": "VRAM_BW_BOUND", "hpc_probe": "rooflab cuda-bench ozaki-fp64"},
        nogo_postmortem=_nogo_postmortem(
            failure_class="HARD_PHYSICS",
            root_cause_why="Autoregressive LLM decode is VRAM-bandwidth bound (I~2 op/B); CRT FP64 slicing (arXiv:2609.37693) inflates memory traffic and precision unnecessarily.",
            recheck_trigger="Re-evaluate only when targeting compute-bound dense FP64 scientific HPC GEMMs on consumer GPUs (e.g. RTX 3090 0.55 TF FP64 vs 284 TOPS INT8).",
            pivot_hypothesis="Keep Ozaki-II CRT emulation (`rooflab cuda-bench ozaki-fp64`) for FP64 HPC GEMMs while keeping Q4/Q8 SoA-128 for LLM decode.",
            require_hardware_change=True,
        ),
    )


def _audit_layer0_register_sass(
    atlas: Mapping[str, Any],
    model: Mapping[str, Any],
    baseline_us: float,
) -> list[dict[str, Any]]:
    ozaki_item = _ozaki_fp64_decode_nogo(baseline_us)
    if atlas.get("is_uma") or atlas.get("is_cpu_only"):
        return [
            _make_opportunity(
                opp_id="L0_register_sass",
                layer=0,
                title="CUDA Register & Warp-Shuffle Tuning",
                status="NO-GO",
                est_savings_us=0.0,
                baseline_us=baseline_us,
                stop_threshold="Requires discrete CUDA target.",
                action="Host uses non-CUDA UMA/CPU topology; optimize AVX2/Vulkan/ROCm backend instead.",
                evidence={"is_uma": bool(atlas.get("is_uma")), "is_cpu_only": bool(atlas.get("is_cpu_only"))},
                nogo_postmortem=_nogo_postmortem(
                    failure_class="HARD_PHYSICS",
                    root_cause_why="Target host uses CPU or integrated UMA topology rather than discrete NVIDIA CUDA SM register files.",
                    recheck_trigger="Re-evaluate when targeting discrete NVIDIA CUDA silicon.",
                    pivot_hypothesis="Pivot to AVX2 SIMD register packing, Vulkan/ROCm backend fusion, and zero-mmap residency.",
                    require_hardware_change=True,
                ),
            ),
            ozaki_item,
        ]
    if not atlas.get("probe_available"):
        return [
            _make_opportunity(
                opp_id="L0_register_sass",
                layer=0,
                title="Register Pressure, Occupancy & FMA-to-Shuffle Ratio",
                status="PROBE_REQUIRED",
                est_savings_us=0.0,
                baseline_us=baseline_us,
                stop_threshold="STOP if ptxas spills == 0 AND regs <= 64/thread AND alpha_fma_vs_add_shfl < 1.25.",
                action=f"Run `{atlas.get('ingest_command', 'rooflab cuda-bench layer-probe')}` first.",
                evidence={"arch": atlas.get("arch"), "probe_available": False},
            ),
            ozaki_item,
        ]

    alpha = _finite_float(atlas.get("alpha_fma_vs_add_shfl"), 1.0) or 1.0
    spills = bool(not atlas.get("ptxas_zero_spills", True) or (atlas.get("kernels_with_local_spills") or 0) > 0)
    occ_ratio = _finite_float(((atlas.get("couplings") or {}).get("regs_to_occupancy_to_vram_bw") or {}).get("high_vs_low_occupancy_ratio"))
    active_gib = ((_finite_float(model.get("active_weight_mib"), 2048.0) or 2048.0) / 1024.0)
    vram_bw = max(10.0, _finite_float(atlas.get("vram_stream_gbps"), 250.0) or 250.0)
    ideal_bw_us = (active_gib * 1e6) / vram_bw
    ev = {
        "arch": atlas.get("arch"),
        "alpha_fma_vs_add_shfl": round(alpha, 4),
        "ptxas_zero_spills": not spills,
        "high_vs_low_occ_ratio": occ_ratio,
        "max_co_resident_blocks": atlas.get("max_co_resident_blocks"),
    }

    if spills:
        sav = max(45.0, min(ideal_bw_us * 0.14, 400.0))
        return [
            _make_opportunity(
                opp_id="L0_register_sass",
                layer=0,
                title="Eliminate ptxas Local Stack Spills & Excess __shfl Stalls",
                status="GO",
                est_savings_us=sav,
                baseline_us=baseline_us,
                stop_threshold="STOP if ptxas reports 0 B stack/spills AND <= 64 regs/thread.",
                action="Cap accumulators <= 64 regs/thread (`__launch_bounds__`), verify 0 B local spill in `rooflab cuda-bench sass-audit`.",
                evidence=ev,
                blocker_key="register_spill",
            ),
            ozaki_item,
        ]

    if alpha >= 1.25 or (occ_ratio is not None and occ_ratio < 0.50):
        sav = round(ideal_bw_us * min(0.08, max(0.02, (alpha - 1.0) * 0.055)), 2)
        sav = max(35.0, sav)
        return [
            _make_opportunity(
                opp_id="L0_register_sass",
                layer=0,
                title="Reduce Warp __shfl Stalls & Hold <= 64 Regs/Thread Occupancy",
                status="GO",
                est_savings_us=sav,
                baseline_us=baseline_us,
                stop_threshold="STOP if sass-audit compute_to_shuffle_ratio improves < 3% OR occupancy stays < 50% of low-reg peak.",
                action="Defer cross-lane `__shfl` reductions until K-loop exit; accumulate vector DP4A sums in registers (<= 64 regs/thread).",
                evidence=ev,
            ),
            ozaki_item,
        ]

    return [
        _make_opportunity(
            opp_id="L0_register_sass",
            layer=0,
            title="Register Pressure, Occupancy & FMA-to-Shuffle Ratio",
            status="NO-GO",
            est_savings_us=0.0,
            baseline_us=baseline_us,
            stop_threshold="STOP while ptxas spills == 0 and alpha_fma_vs_add_shfl < 1.25.",
            action="No Layer-0 register rewrite required; retain current register allocation.",
            evidence=ev,
            nogo_postmortem=_nogo_postmortem(
                failure_class="REGIME_BOUND",
                root_cause_why=f"Zero ptxas spills and low shuffle tax (alpha={alpha:.3f} < 1.25) leave < 1% Layer-0 margin at {baseline_us:.0f} us/tok.",
                recheck_trigger="Re-evaluate if baseline t_tok drops >= 15% OR a fused megakernel increases register count > 64/thread.",
                pivot_hypothesis="Pivot compute budget to Layer-1 K-tail unrolling and Layer-3 coalesced weight loads.",
                blocked_potential_us=round(ideal_bw_us * 0.015, 2),
                min_t_tok_drop_pct=15.0,
                regime_share_pct=1.0,
            ),
        ),
        ozaki_item,
    ]


def _audit_layer1_smem_ktail(
    atlas: Mapping[str, Any],
    model: Mapping[str, Any],
    baseline_us: float,
) -> list[dict[str, Any]]:
    opps: list[dict[str, Any]] = []
    probe_ok = bool(atlas.get("probe_available"))
    cc_maj = _finite_int(atlas.get("cc_major"), 8) or 8
    l1_bw = _finite_float(atlas.get("l1_bw_gbps"))
    ldcs_2mb = _finite_float(atlas.get("ldcs_ws_2mb_gbps"))

    # 1a. L1/SMEM Carveout tuning
    if atlas.get("is_uma") or atlas.get("is_cpu_only"):
        opps.append(
            _make_opportunity(
                opp_id="L1_smem_carveout",
                layer=1,
                title="CUDA PreferredSharedMemoryCarveout (L1 vs SMEM)",
                status="NO-GO",
                est_savings_us=0.0,
                baseline_us=baseline_us,
                stop_threshold="Requires CUDA cc >= 8.0.",
                action="Use host L1d cache blocking (AVX2) or UMA GPU backend shared buffers.",
                evidence={"is_uma": bool(atlas.get("is_uma")), "is_cpu_only": bool(atlas.get("is_cpu_only"))},
                nogo_postmortem=_nogo_postmortem(
                    failure_class="HARD_PHYSICS",
                    root_cause_why="CUDA dynamic L1/SMEM carveout does not apply to CPU/UMA non-CUDA host.",
                    recheck_trigger="Re-evaluate when running on CUDA Ampere+ GPU.",
                    pivot_hypothesis="Pivot to Layer-1 small-K alignment and OpenMP/Zen L3 tiling.",
                    require_hardware_change=True,
                ),
            )
        )
    elif not probe_ok or l1_bw is None:
        opps.append(
            _make_opportunity(
                opp_id="L1_smem_carveout",
                layer=1,
                title="PreferredSharedMemoryCarveout (50%/0% SMEM -> L1 Data Dedication)",
                status="PROBE_REQUIRED",
                est_savings_us=0.0,
                baseline_us=baseline_us,
                stop_threshold="STOP if microbench L1-carveout toggle gains < 1.0% BW.",
                action=f"Run `{atlas.get('ingest_command', 'rooflab cuda-bench layer-probe')}` to measure L1/SMEM ceiling.",
                evidence={"arch": atlas.get("arch"), "probe_available": probe_ok},
            )
        )
    elif cc_maj >= 8:
        sav_carve = round(max(25.0, baseline_us * 0.011), 2)
        if sav_carve / max(1.0, baseline_us) < 0.007:
            opps.append(
                _make_opportunity(
                    opp_id="L1_smem_carveout",
                    layer=1,
                    title="PreferredSharedMemoryCarveout (SMEM vs L1 Data Partition)",
                    status="NO-GO",
                    est_savings_us=0.0,
                    baseline_us=baseline_us,
                    stop_threshold="STOP if activation reuse gain < 0.7% TPOT.",
                    action="Keep default L1/SMEM carveout until inner-loop memory bottlenecks shrink TPOT.",
                    evidence={"l1_bw_gbps": l1_bw, "ldcs_ws_2mb_gbps": ldcs_2mb, "cc_major": cc_maj},
                    nogo_postmortem=_nogo_postmortem(
                        failure_class="REGIME_BOUND",
                        root_cause_why=f"L1 carveout tuning saves only ~{sav_carve:.1f} us (< 0.7% of {baseline_us:.0f} us TPOT).",
                        recheck_trigger="Re-evaluate automatically when total t_tok drops >= 15% from outer/inner wins.",
                        pivot_hypothesis="Pivot first to Layer-2 L2 pinning and Layer-3 SoA-128 weight coalescing.",
                        blocked_potential_us=sav_carve,
                        min_t_tok_drop_pct=15.0,
                        regime_share_pct=0.7,
                    ),
                )
            )
        else:
            opps.append(
                _make_opportunity(
                    opp_id="L1_smem_carveout",
                    layer=1,
                    title="PreferredSharedMemoryCarveout = 50% (64 KiB Dedicated L1 for Q8_1 Vectors)",
                    status="GO",
                    est_savings_us=sav_carve,
                    baseline_us=baseline_us,
                    stop_threshold="STOP if L2-flushed microbench delta < 1.0% OR occupancy drops below max_co_resident_blocks.",
                    action="Set `cudaFuncAttributePreferredSharedMemoryCarveout` to 50% (or 0% on zero-SMEM MMVQ) on hot decode kernels.",
                    evidence={"l1_bw_gbps": l1_bw, "ldcs_ws_2mb_gbps": ldcs_2mb, "cc_major": cc_maj},
                )
            )
    else:
        opps.append(
            _make_opportunity(
                opp_id="L1_smem_carveout",
                layer=1,
                title="PreferredSharedMemoryCarveout (Unified L1/SMEM Carveout)",
                status="NO-GO",
                est_savings_us=0.0,
                baseline_us=baseline_us,
                stop_threshold="Requires cc >= 8.0 dynamic carveout control.",
                action="Use explicit __shared__ staging on cc < 8.0 architectures.",
                evidence={"cc_major": cc_maj, "arch": atlas.get("arch")},
                nogo_postmortem=_nogo_postmortem(
                    failure_class="HARD_PHYSICS",
                    root_cause_why=f"Architecture cc_major={cc_maj} (< 8.0) does not expose Ampere dynamic L1/SMEM carveout.",
                    recheck_trigger="Re-evaluate only when targeting Ampere/Ada/Hopper/Blackwell (cc >= 8.0).",
                    pivot_hypothesis="Use static shared-memory src1 tiling instead of L1 carveout hints.",
                    require_hardware_change=True,
                ),
            )
        )

    # 1b. K-tail / small router tail-wave / Q4_0 -8 nibble bias folding
    dims = [
        int(k)
        for k in (model.get("expert_ff_dim"), model.get("dense_ff_dim"), model.get("d_model"))
        if (_finite_int(k, 0) or 0) > 0
    ]
    non_512_dims = sorted({k for k in dims if k % 512 != 0})
    n_exp = _finite_int(model.get("expert_count"), 0) or 0
    sm_cnt = _finite_int(atlas.get("sm_count"), 82) or 82
    router_wave_fill = float((n_exp + 3) // 4) / float(max(1, sm_cnt)) if n_exp > 1 else 1.0
    q_up = _canonical_quant(model.get("quant"))
    q40_share = _finite_float(((model.get("quant_byte_shares") or {}).get("Q4_0")), 1.0 if q_up == "Q4_0" else 0.0) or 0.0

    ev_kt = {
        "dims_checked": dims,
        "non_512_dims": non_512_dims,
        "expert_count": n_exp,
        "sm_count": sm_cnt,
        "router_wave_fill_pct": round(router_wave_fill * 100.0, 1),
        "q40_share": q40_share,
    }
    if not dims and model.get("source") == "generic_prior":
        opps.append(
            _make_opportunity(
                opp_id="L1_ktail_and_q40_bias",
                layer=1,
                title="Small-K Tail-Peel (K % 512 != 0), Router Tail-Wave & Q4_0 -8 Bias Folding",
                status="PROBE_REQUIRED",
                est_savings_us=0.0,
                baseline_us=baseline_us,
                stop_threshold="STOP if all matrix K dims divide 512 AND router wave fill >= 75% SMs.",
                action="Pass `--gguf <model.gguf>` or `--fit <fit.json>` to inspect K-tail and MoE router dimensions.",
                evidence=ev_kt,
            )
        )
    elif non_512_dims or (n_exp > 1 and router_wave_fill < 0.75) or q40_share >= 0.40:
        sav_kt = round(max(45.0, min(baseline_us * 0.045, 220.0)), 2)
        opps.append(
            _make_opportunity(
                opp_id="L1_ktail_and_q40_bias",
                layer=1,
                title="Small-K Tail-Peel + Router Split-K + Q4_0 -8 Bias Fold into Q8_1.s",
                status="GO",
                est_savings_us=sav_kt,
                baseline_us=baseline_us,
                stop_threshold="STOP if non-512 GEMV reaches >= 92% STREAM OR Q4_0 -8 bias fold flips >= 1 greedy token.",
                action="Use uint4 width-16 tail-peel on non-512 K dims, split-K on sparse MoE router, and fold -8 bias via Q8_1 sum(x) when bit-exact.",
                evidence=ev_kt,
                blocker_key="k_tail",
            )
        )
    else:
        opps.append(
            _make_opportunity(
                opp_id="L1_ktail_and_q40_bias",
                layer=1,
                title="Small-K Tail-Peel & Q4_0 -8 Nibble Bias Folding",
                status="NO-GO",
                est_savings_us=0.0,
                baseline_us=baseline_us,
                stop_threshold="Requires non-512 K dims, small router grid, or Q4_0 >= 40%.",
                action="Keep standard aligned K=512 kernel path.",
                evidence=ev_kt,
                nogo_postmortem=_nogo_postmortem(
                    failure_class="HARD_PHYSICS",
                    root_cause_why=f"Model K dims {dims} are 512-aligned with Q4_0_share={q40_share:.2f} and router wave fill={router_wave_fill*100:.0f}%.",
                    recheck_trigger="Re-evaluate only when switching to a Q4_0 or non-512 hidden/FFN model (e.g. K=704, 2112).",
                    pivot_hypothesis="Pivot effort to Layer-2 fusion and Layer-4 speculative depth optimization.",
                    require_hardware_change=True,
                ),
            )
        )
    return opps


def _audit_layer2_l2_fusion(
    atlas: Mapping[str, Any],
    model: Mapping[str, Any],
    baseline_us: float,
    failed_variants: Sequence[str] = (),
) -> list[dict[str, Any]]:
    opps: list[dict[str, Any]] = []
    probe_ok = bool(atlas.get("probe_available"))
    cc_maj = _finite_int(atlas.get("cc_major"), 8) or 8
    l2_bw = _finite_float(atlas.get("l2_bw_gbps"))
    vram_bw = _finite_float(atlas.get("vram_stream_gbps"))
    l2_hw = _finite_float(atlas.get("l2_hw_mb"), 0.0) or 0.0
    l2_cliff = _finite_float(atlas.get("l2_cliff_mb"), l2_hw) or l2_hw

    # 2a. Ampere+ Hardware cudaAccessPolicyWindow L2 Pinning
    if atlas.get("is_uma") or atlas.get("is_cpu_only"):
        opps.append(
            _make_opportunity(
                opp_id="L2_l2_persisting_pinning",
                layer=2,
                title="CUDA Hardware L2 Pinning (cudaAccessPolicyWindow)",
                status="NO-GO",
                est_savings_us=0.0,
                baseline_us=baseline_us,
                stop_threshold="Requires discrete NVIDIA CUDA cc >= 8.0.",
                action="Use CPU/UMA MALL/L3 cache blocking instead of CUDA persisting L2 APIs.",
                evidence={"is_uma": bool(atlas.get("is_uma")), "is_cpu_only": bool(atlas.get("is_cpu_only"))},
                nogo_postmortem=_nogo_postmortem(
                    failure_class="HARD_PHYSICS",
                    root_cause_why="CUDA cudaAccessPolicyWindow does not apply on CPU/UMA non-CUDA topology.",
                    recheck_trigger="Re-evaluate when targeting discrete NVIDIA cc >= 8.0.",
                    pivot_hypothesis="Pivot to Layer-2 host RMSNorm+MoE operator fusion and OpenMP barrier reduction.",
                    require_hardware_change=True,
                ),
            )
        )
    elif not probe_ok or l2_bw is None or vram_bw is None:
        opps.append(
            _make_opportunity(
                opp_id="L2_l2_persisting_pinning",
                layer=2,
                title="Hardware L2 Pinning (cudaLimitPersistingL2CacheSize + Streaming Weights)",
                status="PROBE_REQUIRED",
                est_savings_us=0.0,
                baseline_us=baseline_us,
                stop_threshold="STOP if L2_bw <= 1.5x VRAM_bw OR hot scratch > 0.75 * l2_hw_mb.",
                action=f"Run `{atlas.get('ingest_command', 'rooflab cuda-bench layer-probe')}` to measure L2 cliff and BW.",
                evidence={"probe_available": probe_ok, "arch": atlas.get("arch")},
            )
        )
    elif cc_maj < 8:
        opps.append(
            _make_opportunity(
                opp_id="L2_l2_persisting_pinning",
                layer=2,
                title="Hardware L2 Pinning (cudaAccessPolicyWindow)",
                status="NO-GO",
                est_savings_us=0.0,
                baseline_us=baseline_us,
                stop_threshold="Requires Ampere+ cc >= 8.0 hardware L2 persistence.",
                action="Use explicit __ldcs streaming loads to avoid polluting small pre-Ampere L2.",
                evidence={"cc_major": cc_maj, "l2_hw_mb": l2_hw, "l2_bw_gbps": l2_bw},
                nogo_postmortem=_nogo_postmortem(
                    failure_class="HARD_PHYSICS",
                    root_cause_why=f"Hardware cc={cc_maj} (< 8.0) lacks cudaAccessPolicyWindow persisting L2 hardware partition.",
                    recheck_trigger="Re-evaluate when migrating workload to sm_80/86/89/90/120 hardware.",
                    pivot_hypothesis="Pivot to shared-memory activation caching and fused Norm+Q8_1 operators.",
                    require_hardware_change=True,
                ),
            )
        )
    else:
        ratio_l2_vram = l2_bw / max(1.0, vram_bw)
        pin_budget_mb = min(max(1.5, l2_hw * 0.65), max(1.5, l2_cliff * 0.60))
        bw_diff = max(0.0, (1.0 / vram_bw) - (1.0 / max(l2_bw, vram_bw + 1.0)))
        hot_act_gb = 0.22  # ~220 MB/tok hot activation + norm + router working set across layers
        sav_pin = round(max(45.0, min(hot_act_gb * 1e6 * bw_diff * 0.85, 240.0)), 2)
        if ratio_l2_vram < 1.5 or l2_hw < 2.0:
            opps.append(
                _make_opportunity(
                    opp_id="L2_l2_persisting_pinning",
                    layer=2,
                    title="Hardware L2 Pinning (cudaAccessPolicyWindow)",
                    status="NO-GO",
                    est_savings_us=0.0,
                    baseline_us=baseline_us,
                    stop_threshold="STOP if L2/VRAM BW ratio < 1.5x.",
                    action="Skip persisting L2 windowing.",
                    evidence={"l2_bw_gbps": l2_bw, "vram_stream_gbps": vram_bw, "l2_hw_mb": l2_hw},
                    nogo_postmortem=_nogo_postmortem(
                        failure_class="HARD_PHYSICS",
                        root_cause_why=f"L2/VRAM BW ratio ({ratio_l2_vram:.2f}x) or capacity ({l2_hw} MB) too small for L2 pinning gain.",
                        recheck_trigger="Re-evaluate on hardware with L2 >= 4 MB and L2/VRAM ratio >= 1.5x.",
                        pivot_hypothesis="Focus on kernel fusion in VRAM/SRAM directly.",
                        require_hardware_change=True,
                    ),
                )
            )
        else:
            opps.append(
                _make_opportunity(
                    opp_id="L2_l2_persisting_pinning",
                    layer=2,
                    title=f"Pin Hot Scratch (~{pin_budget_mb:.1f} MiB) in Hardware L2 + Streaming Weights",
                    status="GO",
                    est_savings_us=sav_pin,
                    baseline_us=baseline_us,
                    stop_threshold=f"STOP if hot scratch > {0.75 * max(l2_hw, 1.0):.1f} MiB OR L2-pin microbench delta < 1.5%.",
                    action=f"Set `cudaLimitPersistingL2CacheSize={pin_budget_mb:.1f}MB` + Persisting policy on activations/router and Streaming policy on active weights.",
                    evidence={
                        "l2_hw_mb": l2_hw,
                        "l2_cliff_mb": l2_cliff,
                        "l2_bw_gbps": l2_bw,
                        "vram_stream_gbps": vram_bw,
                        "l2_vram_ratio": round(ratio_l2_vram, 2),
                    },
                )
            )

    # 2b. Fused Norm+Q8_1+Residual / Persistent Grid Barrier vs Graph Launch Tax
    graph_node_us = _finite_float(atlas.get("cuda_graph_us_per_node"), 1.0) or 1.0
    barrier_us = _finite_float(atlas.get("atomic_grid_barrier_us"), 1.0) or 1.0
    n_layers = _finite_int(model.get("n_layers"), 32) or 32
    max_blk_sm = _finite_int(atlas.get("barrier_max_blocks_per_sm"), 8) or 8
    sm_cnt = _finite_int(atlas.get("sm_count"), 82) or 82

    if atlas.get("is_uma") or atlas.get("is_cpu_only"):
        opps.append(
            _make_opportunity(
                opp_id="L2_fused_norm_barrier",
                layer=2,
                title="CUDA Persistent Barrier vs CPU/UMA Operator Fusion",
                status="NO-GO",
                est_savings_us=0.0,
                baseline_us=baseline_us,
                stop_threshold="Requires CUDA GPU backend.",
                action="Use ggml-cpu S2/M7 single-pass MoE super-op fusion on CPU/hybrid nodes.",
                evidence={"n_layers": n_layers, "is_uma": bool(atlas.get("is_uma")), "is_cpu_only": bool(atlas.get("is_cpu_only"))},
                nogo_postmortem=_nogo_postmortem(
                    failure_class="HARD_PHYSICS",
                    root_cause_why="CUDA atomic grid barrier and graph node timings apply only to CUDA GPU execution.",
                    recheck_trigger="Re-evaluate on CUDA GPU host.",
                    pivot_hypothesis="Enable M7 CPU gate+up+down MoE super-op and W5 Split-KV FlashAttention.",
                    require_hardware_change=True,
                ),
            )
        )
    elif not probe_ok:
        opps.append(
            _make_opportunity(
                opp_id="L2_fused_norm_barrier",
                layer=2,
                title="Fused RMSNorm+Q8_1+Residual / Persistent Megakernel Barrier",
                status="PROBE_REQUIRED",
                est_savings_us=0.0,
                baseline_us=baseline_us,
                stop_threshold="STOP if fused launch + barrier tax exceeds standalone CUDA Graph launch + SRAM savings.",
                action=f"Run `{atlas.get('ingest_command', 'rooflab cuda-bench layer-probe')}` first.",
                evidence={"n_layers": n_layers, "probe_available": False},
            )
        )
    elif any("stage1" in str(v).lower() or "guard" in str(v).lower() or "f1.2" in str(v).lower() for v in failed_variants):
        est_pot = round(max(60.0, min(n_layers * 3.8, 320.0)), 2)
        opps.append(
            _make_opportunity(
                opp_id="L2_fused_norm_barrier",
                layer=2,
                title="Fused RMSNorm+Q8_1+Residual (Guarded vs Megakernel Stage-1)",
                status="NO-GO",
                est_savings_us=0.0,
                baseline_us=baseline_us,
                stop_threshold="STOP if `!ggml_cuda_g4_mega_has_stage1` guard is missing OR gridDim.x > max_co_resident_blocks.",
                action="Add explicit Stage-1 / megakernel mutex guard before re-enabling fused residual norm kernel.",
                evidence={"failed_variants": list(failed_variants), "n_layers": n_layers, "graph_us_per_node": graph_node_us},
                nogo_postmortem=_nogo_postmortem(
                    failure_class="IMPLEMENTATION_BUG",
                    root_cause_why="Unprotected fusion variant collides with active megakernel Stage-1 pass (missing `!ggml_cuda_g4_mega_has_stage1` guard).",
                    recheck_trigger="Re-evaluate immediately after guard / concurrency fix clears `test-backend-ops` parity.",
                    pivot_hypothesis="Pivot to guarded residual+Q8_1 fusion or host-side event gap elimination first.",
                    blocked_potential_us=est_pot,
                    bug_key="stage1_guard_fix",
                ),
            )
        )
    else:
        # Roughly ~3-4 redundant launches + quant round-trips eliminated per transformer layer
        sav_fuse = round(max(45.0, min(float(n_layers) * max(1.8, graph_node_us * 2.8), 320.0)), 2)
        opps.append(
            _make_opportunity(
                opp_id="L2_fused_norm_barrier",
                layer=2,
                title="Fuse RMSNorm+Q8_1+Residual & Host-Gap Overlap (Verify Barrier Co-Residency)",
                status="GO",
                est_savings_us=sav_fuse,
                baseline_us=baseline_us,
                stop_threshold=f"STOP if persistent gridDim.x > {max_blk_sm * sm_cnt} OR barrier overhead ({barrier_us:.3f} us/sync) exceeds saved graph launches.",
                action="Land fused RMSNorm+Q8_1+Residual with megakernel Stage-1 guard + verify `cudaOccupancyMaxActiveBlocksPerMultiprocessor`.",
                evidence={
                    "n_layers": n_layers,
                    "cuda_graph_us_per_node": graph_node_us,
                    "atomic_grid_barrier_us": barrier_us,
                    "max_persistent_grid": max_blk_sm * sm_cnt,
                },
            )
        )

    # 2b. Hyper-Q Parallel Roads (2-Stream CUDA Graph Fork/Join on under-filled independent branches)
    is_moe = bool(model.get("is_sparse_moe"))
    if not atlas.get("is_cpu_only") and not atlas.get("is_uma") and is_moe and n_layers >= 8:
        # Independent Router/Gate + Shared-Expert or Attention/FFN parallel branch overlap
        est_par_us = round(min(320.0, max(20.0, float(n_layers) * 3.4)), 2)
        est_par_pct = (est_par_us / max(1.0, baseline_us)) * 100.0
        ev_par = {
            "n_layers": n_layers,
            "is_sparse_moe": True,
            "sm_count": sm_cnt,
            "est_parallel_overlap_us": est_par_us,
            "est_parallel_overlap_pct": round(est_par_pct, 2),
        }
        if est_par_us >= 40.0 and est_par_pct >= 1.5:
            opps.append(
                _make_opportunity(
                    opp_id="L2_parallel_road_overlap",
                    layer=2,
                    title="Hyper-Q Parallel Roads (2-Stream CUDA Graph Fork/Join: Router || SharedExp)",
                    status="GO",
                    est_savings_us=est_par_us,
                    baseline_us=baseline_us,
                    stop_threshold="STOP if both branches individually saturate >= 80% STREAM or fork/join event tax exceeds branch duration.",
                    action="Place independent small-grid branches (e.g. Router + TopK || SharedExpert or Q/K/V || Dense) on 2 concurrent CUDA streams inside the captured graph.",
                    evidence=ev_par,
                )
            )
        else:
            opps.append(
                _make_opportunity(
                    opp_id="L2_parallel_road_overlap",
                    layer=2,
                    title="Hyper-Q Parallel Roads (2-Stream CUDA Graph Fork/Join)",
                    status="NO-GO",
                    est_savings_us=0.0,
                    baseline_us=baseline_us,
                    stop_threshold="GO only when estimated parallel-branch overlap >= 40 us AND >= 1.5% TPOT.",
                    action="Skip 2-stream fork/join when serial 1-pass fusion already hides small branch latency.",
                    evidence=ev_par,
                    nogo_postmortem=_nogo_postmortem(
                        failure_class="REGIME_BOUND",
                        root_cause_why=f"Estimated 2-stream fork/join overlap is {est_par_us:.1f} us ({est_par_pct:.2f}% < 1.5% cutoff).",
                        recheck_trigger="Re-evaluate when serial branches drop below 60% SM occupancy or model depth increases.",
                        pivot_hypothesis="Prefer 1-pass algebraic-linearity fusion over 2-stream fork/join for tiny router matrices.",
                        blocked_potential_us=est_par_us,
                        min_t_tok_drop_pct=20.0,
                        regime_share_pct=1.5,
                    ),
                )
            )
    return opps


def _audit_layer3_memory_quant_lmhead(
    atlas: Mapping[str, Any],
    doctor: Mapping[str, Any],
    model: Mapping[str, Any],
    baseline_us: float,
    *,
    lm_head_audit: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    opps: list[dict[str, Any]] = []
    vram_bw = max(10.0, _finite_float(atlas.get("vram_stream_gbps"), 850.0) or 850.0)
    active_mib = _finite_float(model.get("active_weight_mib"), 2200.0) or 2200.0
    active_gb = active_mib / 1024.0
    ideal_stream_us = (active_gb * 1e6) / vram_bw

    # 3a. P2 Memory-Clock Clamp & Sub-TDP Power Cap
    doc_p2 = doctor.get("p2_clamped")
    doc_idle = bool(doctor.get("p2_idle_unverified"))
    doc_subtdp = doctor.get("sub_tdp_power")
    doc_mem_c = _finite_float(doctor.get("mem_clock_mhz"))
    doc_max_c = _finite_float(doctor.get("max_mem_clock_mhz"))
    atlas_mem_c = _finite_float(atlas.get("clk_mem_min_mhz"))
    atlas_max_c = _finite_float(atlas.get("clk_mem_max_mhz"))
    mem_c = doc_mem_c if (doc_mem_c is not None and not doc_idle) else (atlas_mem_c or doc_mem_c)
    max_c = doc_max_c if (doc_max_c is not None and not doc_idle) else (atlas_max_c or doc_max_c)
    plim = _finite_float(doctor.get("power_limit_w"))
    dlim = _finite_float(doctor.get("default_power_limit_w"))
    atlas_active_p2 = (
        atlas_mem_c is not None
        and atlas_max_c is not None
        and atlas_max_c > 0.0
        and (0.75 * atlas_max_c) <= atlas_mem_c < (0.99 * atlas_max_c)
    )
    atlas_p0_verified = (
        atlas_mem_c is not None
        and atlas_max_c is not None
        and atlas_max_c > 0.0
        and atlas_mem_c >= (0.99 * atlas_max_c)
    )
    p2_active = doc_p2 if doc_p2 is not None else atlas_active_p2
    sub_tdp = bool(doc_subtdp)

    ev_clk = {
        "selected_gpu_name": doctor.get("selected_gpu_name"),
        "pstate": doctor.get("pstate"),
        "mem_clock_mhz": mem_c,
        "max_mem_clock_mhz": max_c,
        "p2_clamped": bool(p2_active),
        "p2_idle_unverified": bool(doc_idle and not atlas_p0_verified and not p2_active),
        "power_limit_w": plim,
        "default_power_limit_w": dlim,
        "sub_tdp_power": sub_tdp,
    }
    if p2_active or sub_tdp:
        clk_frac = ((max_c - mem_c) / max_c) if (p2_active and mem_c and max_c) else 0.025
        tdp_frac = ((dlim - plim) / dlim * 0.25) if (sub_tdp and plim and dlim) else 0.0
        sav_clk = round(max(35.0, min(baseline_us * min(0.18, max(0.015, clk_frac + tdp_frac)), 650.0)), 2)
        opps.append(
            _make_opportunity(
                opp_id="L3_p2_clock_and_power",
                layer=3,
                title="Eliminate NVML P2 Memory-Clock Clamp & Sub-TDP Power Sag",
                status="GO",
                est_savings_us=sav_clk,
                baseline_us=baseline_us,
                stop_threshold="STOP when clocks.current.memory >= 0.99 * clocks.max.memory AND power.limit >= 0.97 * power.default_limit.",
                action="Inspect NVML ctypes reset/restore guidance via `rooflab doctor` and lock P0 memory clock / default TDP before A/B gating.",
                evidence=ev_clk,
                blocker_key="p2_clamp",
            )
        )
    elif doc_idle and not atlas_p0_verified:
        opps.append(
            _make_opportunity(
                opp_id="L3_p2_clock_and_power",
                layer=3,
                title="NVML P2 Memory-Clock & Sub-TDP Power Hygiene (Idle Sample Unverified)",
                status="PROBE_REQUIRED",
                est_savings_us=0.0,
                baseline_us=baseline_us,
                stop_threshold="STOP when active-load clocks.mem >= 0.99 * clocks.max.mem and power >= 0.97 * default.",
                action=(
                    "GPU was sampled idle in a low-power P-state; verify P0 vs P2 memory clock under "
                    "active CUDA load via `nvidia-smi --query-gpu=pstate,clocks.current.memory,clocks.max.memory "
                    "--format=csv -l 1` or `rooflab cuda-bench layer-probe`."
                ),
                evidence=ev_clk,
            )
        )
    elif (doc_p2 is False) or atlas_p0_verified or (
        mem_c is not None and max_c is not None and max_c > 0.0 and mem_c >= 0.99 * max_c
    ):
        opps.append(
            _make_opportunity(
                opp_id="L3_p2_clock_and_power",
                layer=3,
                title="NVML P2 Memory-Clock & Sub-TDP Power Hygiene",
                status="NO-GO",
                est_savings_us=0.0,
                baseline_us=baseline_us,
                stop_threshold="Already at >= 99% max memory clock and >= 97% default TDP.",
                action="No clock or power cap remediation needed; verify zero boost sag via telemetry correlation.",
                evidence=ev_clk,
                nogo_postmortem=_nogo_postmortem(
                    failure_class="HARD_PHYSICS",
                    root_cause_why="Memory clock is already at P0 maximum (>= 0.99 * max) and board power limit >= 97% default TDP.",
                    recheck_trigger="Re-evaluate if `rooflab doctor` later reports P2 clamp or SW_POWER_CAP thermal sag.",
                    pivot_hypothesis="Bandwidth loss cannot be recovered from clocks; pivot to SoA-128 weight coalescing.",
                    require_hardware_change=True,
                ),
            )
        )
    else:
        opps.append(
            _make_opportunity(
                opp_id="L3_p2_clock_and_power",
                layer=3,
                title="NVML P2 Memory-Clock & Sub-TDP Power Hygiene",
                status="PROBE_REQUIRED",
                est_savings_us=0.0,
                baseline_us=baseline_us,
                stop_threshold="STOP if clocks.mem >= 0.99 * max and power >= 0.97 * default.",
                action="Run `rooflab doctor --json` under active load to capture live memory clocks and board TDP limits.",
                evidence=ev_clk,
            )
        )

    # 3b. Unaligned 18B Q4_0 -> Coalesced SoA-128 Repack & 12-Partition CTA Swizzle
    q_up = _canonical_quant(model.get("quant"))
    shares = model.get("quant_byte_shares") or {}
    q40_share = _finite_float(shares.get("Q4_0"), 1.0 if q_up == "Q4_0" else 0.0) or 0.0
    ev_soa = {"quant": model.get("quant"), "q40_share": q40_share, "active_weight_mib": active_mib, "vram_stream_gbps": vram_bw}
    if q40_share >= 0.25:
        sav_soa = round(max(80.0, min(ideal_stream_us * 0.105 * q40_share, 500.0)), 2)
        opps.append(
            _make_opportunity(
                opp_id="L3_q40_soa128_repack",
                layer=3,
                title="Repack Unaligned 18B Q4_0 -> Coalesced SoA-128 + Controller CTA Swizzle",
                status="GO",
                est_savings_us=sav_soa,
                baseline_us=baseline_us,
                stop_threshold="STOP if Q4_0 share < 25% OR L2-flushed SoA-128 microbench < +3% BW over AoS OR greedy parity fails.",
                action="Separate 2B fp16 scales `d[]` and 16B `qs[]` into 128B-aligned SoA arrays at model load with controller CTA swizzle.",
                evidence=ev_soa,
                blocker_key="aos_18b_q40",
            )
        )
    elif model.get("source") == "generic_prior":
        opps.append(
            _make_opportunity(
                opp_id="L3_q40_soa128_repack",
                layer=3,
                title="Repack Unaligned 18B Q4_0 -> Coalesced SoA-128",
                status="PROBE_REQUIRED",
                est_savings_us=0.0,
                baseline_us=baseline_us,
                stop_threshold="STOP if Q4_0 weight byte share < 25%.",
                action="Pass `--gguf <model.gguf>` or `--fit <fit.json>` to inspect tensor quant layout.",
                evidence=ev_soa,
            )
        )
    else:
        opps.append(
            _make_opportunity(
                opp_id="L3_q40_soa128_repack",
                layer=3,
                title="Repack Unaligned 18B Q4_0 -> Coalesced SoA-128",
                status="NO-GO",
                est_savings_us=0.0,
                baseline_us=baseline_us,
                stop_threshold="Requires >= 25% unaligned 18B Q4_0 active weights.",
                action="Skip Q4_0 SoA-128 repack for already 16B/32B-aligned quant format.",
                evidence=ev_soa,
                nogo_postmortem=_nogo_postmortem(
                    failure_class="HARD_PHYSICS",
                    root_cause_why=f"Dominant quant `{q_up}` has Q4_0_share={q40_share:.2f} (< 0.25); 18B AoS sector split does not dominate.",
                    recheck_trigger="Re-evaluate only when switching to a Q4_0/Q4_0-UD model.",
                    pivot_hypothesis="Pivot to Layer-2 persistence + K-block dequant register reduction on current quant.",
                    require_hardware_change=True,
                ),
            )
        )

    # 3c. Lossless Shannon Entropy Weight Compression Reality Check
    ent = model.get("entropy_analysis") if isinstance(model.get("entropy_analysis"), Mapping) else None
    if ent and ent.get("status") == "SAMPLED":
        ideal_pct = _finite_float(ent.get("ideal_saving_pct"), 0.0) or 0.0
        real_pct = _finite_float(ent.get("realistic_gpu_saving_pct"), 0.0) or 0.0
        nib_h = _finite_float(ent.get("nibble_entropy_bits"))
        ev_ent = {
            "status": "SAMPLED",
            "ideal_saving_pct": ideal_pct,
            "realistic_gpu_saving_pct": real_pct,
            "nibble_entropy_bits": nib_h,
        }
        if real_pct >= 20.0:
            opps.append(
                _make_opportunity(
                    opp_id="L3_shannon_entropy_compress",
                    layer=3,
                    title="Lossless Exponent/Weight Entropy Compression (>20% Realistic Net Gain)",
                    status="GO",
                    est_savings_us=round(ideal_stream_us * (real_pct / 100.0) * 0.8, 2),
                    baseline_us=baseline_us,
                    stop_threshold="STOP if GPU ANS/bitplane decompression bottleneck exceeds 35% of saved VRAM transfer time.",
                    action="Prototype GPU bitplane/exponent entropy codec on skewed F16/BF16 tensors.",
                    evidence=ev_ent,
                )
            )
        else:
            opps.append(
                _make_opportunity(
                    opp_id="L3_shannon_entropy_compress",
                    layer=3,
                    title="Lossless Weight Shannon Entropy Compression",
                    status="NO-GO",
                    est_savings_us=0.0,
                    baseline_us=baseline_us,
                    stop_threshold="GO only if realistic_gpu_saving_pct >= 20.0% after decode overhead.",
                    action="Do NOT deploy runtime entropy compression on saturated quantized tensors.",
                    evidence=ev_ent,
                    nogo_postmortem=_nogo_postmortem(
                        failure_class="HARD_PHYSICS",
                        root_cause_why=f"Shannon entropy probe measured ideal={ideal_pct:.2f}% / realistic GPU={real_pct:.2f}% (< 20% break-even, nibble H={nib_h}).",
                        recheck_trigger="Re-evaluate only when targeting unquantized BF16/F16 weights or sparse ternary formats.",
                        pivot_hypothesis="Pivot from weight entropy coding to SoA-128 18B alignment and Q8_0->Q4_0 KV quantization.",
                        require_hardware_change=True,
                    ),
                )
            )
    elif q_up in ("Q4_0", "Q4_K", "Q5_K", "Q6_K", "Q8_0", "IQ4_NL", "IQ4_XS", "NVFP4", "MXFP4"):
        opps.append(
            _make_opportunity(
                opp_id="L3_shannon_entropy_compress",
                layer=3,
                title="Lossless Weight Shannon Entropy Compression",
                status="NO-GO",
                est_savings_us=0.0,
                baseline_us=baseline_us,
                stop_threshold="GO only if GGUF entropy probe realistic_gpu_saving_pct >= 20%.",
                action="Skip runtime lossless compression on already entropy-dense 4-8 bit weights.",
                evidence={"quant": q_up, "prior": "high_nibble_entropy"},
                nogo_postmortem=_nogo_postmortem(
                    failure_class="HARD_PHYSICS",
                    root_cause_why=f"Quantized `{q_up}` blocks approach 4-bit nibble entropy (~3.8-3.98 b/nibble), leaving < 8% ideal (< 1% net GPU) margin.",
                    recheck_trigger="Re-evaluate only if targeting BF16/F16 models (`--gguf` probe shows >= 20% realistic GPU headroom).",
                    pivot_hypothesis="Pivot to SoA-128 coalescing, speculative decoding, and L2 activation pinning.",
                    require_hardware_change=True,
                ),
            )
        )
    else:
        opps.append(
            _make_opportunity(
                opp_id="L3_shannon_entropy_compress",
                layer=3,
                title="Lossless Weight Shannon Entropy Compression Probe",
                status="PROBE_REQUIRED",
                est_savings_us=0.0,
                baseline_us=baseline_us,
                stop_threshold="STOP if realistic_gpu_saving_pct < 20%.",
                action="Run `rooflab discover --gguf <model.gguf>` or `rooflab fit --deep` to sample weight entropy.",
                evidence={"quant": q_up},
            )
        )

    # 3d. Tied/Untied lm_head Safe Upper-Bound Exact Pruning
    lm_mib = _finite_float(model.get("lm_head_mib"), 0.0) or 0.0
    vocab_n = _finite_int(model.get("vocab_size"), 0) or 0
    if lm_mib <= 0.0 and vocab_n > 0:
        d_m = _finite_int(model.get("d_model"), 2816) or 2816
        bpe = QUANT_BYTES_PER_WEIGHT.get(q_up, 0.5625)
        lm_mib = (float(vocab_n) * float(d_m) * bpe) / (1024.0 * 1024.0)
    lm_share = lm_mib / max(1.0, active_mib)
    lm_us_max = ((lm_mib / 1024.0) * 1e6) / vram_bw
    ev_lm = {
        "lm_head_mib": round(lm_mib, 2),
        "active_weight_mib": round(active_mib, 2),
        "lm_head_share_pct": round(lm_share * 100.0, 2),
        "lm_head_ideal_us": round(lm_us_max, 2),
        "vocab_size": vocab_n,
    }
    if lm_head_audit and isinstance(lm_head_audit, Mapping) and lm_head_audit.get("best_provable_skip_rate") is not None:
        skip = _finite_float(lm_head_audit.get("best_provable_skip_rate"), 0.0) or 0.0
        ev_lm["measured_skip_rate"] = round(skip, 4)
        if skip >= 0.35 and lm_share >= 0.05:
            opps.append(
                _make_opportunity(
                    opp_id="L3_lm_head_exact_pruning",
                    layer=3,
                    title="Bit-Exact lm_head Upper-Bound Block Pruning (PCA + Cauchy-Schwarz)",
                    status="GO",
                    est_savings_us=round(lm_us_max * skip, 2),
                    baseline_us=baseline_us,
                    stop_threshold="STOP if bit-exact greedy argmax mismatch > 0 OR measured skip < 35%.",
                    action="Deploy two-stage Top-r PCA + Cauchy-Schwarz residual bound check over vocab row blocks.",
                    evidence=ev_lm,
                )
            )
        else:
            opps.append(
                _make_opportunity(
                    opp_id="L3_lm_head_exact_pruning",
                    layer=3,
                    title="Bit-Exact lm_head Upper-Bound Block Pruning",
                    status="NO-GO",
                    est_savings_us=0.0,
                    baseline_us=baseline_us,
                    stop_threshold="STOP / HARD NO-GO if provable block-skip < 15% (< 35% breakthrough threshold).",
                    action="Retain full lm_head projection; tight Cauchy-Schwarz residual bounds cannot skip enough blocks.",
                    evidence=ev_lm,
                    nogo_postmortem=_nogo_postmortem(
                        failure_class="HARD_PHYSICS",
                        root_cause_why=f"Empirical CPU reality-filter skip rate={skip*100:.1f}% (< 15% NO-GO threshold) for high-norm residual rows.",
                        recheck_trigger="Re-evaluate only for structured low-rank vocab embeddings OR approximate top-k with verified zero parity drift.",
                        pivot_hypothesis="Pivot lm_head optimization to Q6_K->Q4_0 or GPU-side argmax after full lm_head GEMV.",
                        require_hardware_change=True,
                    ),
                )
            )
    elif lm_mib > 0.0 and lm_share < 0.05:
        opps.append(
            _make_opportunity(
                opp_id="L3_lm_head_exact_pruning",
                layer=3,
                title="Bit-Exact lm_head Upper-Bound Block Pruning",
                status="NO-GO",
                est_savings_us=0.0,
                baseline_us=baseline_us,
                stop_threshold="Requires lm_head >= 5% of active token bytes.",
                action="Skip lm_head pruning; vocab projection share is negligible.",
                evidence=ev_lm,
                nogo_postmortem=_nogo_postmortem(
                    failure_class="REGIME_BOUND",
                    root_cause_why=f"lm_head is only {lm_share*100:.1f}% ({lm_mib:.1f}/{active_mib:.0f} MiB) of active bytes (< 5% cutoff).",
                    recheck_trigger="Re-evaluate if inner transformer bytes shrink >= 50% or switching to 256K+ vocab MoE.",
                    pivot_hypothesis="Pivot to core MoE/FFN bandwidth and Layer-4 speculative depth.",
                    blocked_potential_us=round(lm_us_max * 0.35, 2),
                    min_t_tok_drop_pct=50.0,
                    regime_share_pct=3.0,
                ),
            )
        )
    else:
        opps.append(
            _make_opportunity(
                opp_id="L3_lm_head_exact_pruning",
                layer=3,
                title="Audit Tied/Untied lm_head Safe Upper-Bound Block Pruning",
                status="PROBE_REQUIRED",
                est_savings_us=round(lm_us_max * 0.35, 2),
                baseline_us=baseline_us,
                stop_threshold="HARD NO-GO if CPU hidden-state Cauchy-Schwarz + Top-r PCA block-skip < 15%; GO only if >= 35% exact argmax skip.",
                action="Run 60s CPU reality-filter audit on actual pre-lm_head hidden states + `token_embd`/`output.weight` before writing any CUDA kernel.",
                evidence=ev_lm,
            )
        )
    return opps


def _audit_layer4_pcie_spec(
    atlas: Mapping[str, Any],
    doctor: Mapping[str, Any],
    model: Mapping[str, Any],
    baseline_us: float,
    batch_size: int,
) -> list[dict[str, Any]]:
    opps: list[dict[str, Any]] = []
    is_uma = bool(atlas.get("is_uma")) or str((model.get("fit_hardware") or {}).get("topology") or "") in ("uma_amd_apu", "uma_apple_metal")
    is_cpu = bool(atlas.get("is_cpu_only")) or str((model.get("fit_hardware") or {}).get("topology") or "") == "cpu_only"
    vocab_n = _finite_int(model.get("vocab_size"), 0) or 0
    if vocab_n <= 0:
        vocab_n = 262144 if "gemma" in str(model.get("model_name") or "").lower() else 151936

    pcie_d2h = _finite_float(atlas.get("pcie_d2h_gbps"), 3.0) or 3.0
    logits_1mb_us = _finite_float(atlas.get("pcie_logits_1mb_d2h_us"))
    logits_bytes = float(max(1, batch_size) * vocab_n * 4)
    if logits_1mb_us is not None:
        d2h_us = round((logits_bytes / 1048576.0) * logits_1mb_us, 2)
    else:
        d2h_us = round((logits_bytes / (max(0.2, pcie_d2h) * 1000.0)) + 10.0, 2)
    d2h_pct = (d2h_us / max(1.0, baseline_us)) * 100.0
    link_w = _finite_int(doctor.get("pcie_width") or atlas.get("pcie_link_width"))
    link_w_max = _finite_int(doctor.get("pcie_width_max") or atlas.get("pcie_link_width_max"))
    ev_pcie = {
        "vocab_size": vocab_n,
        "batch_size": int(batch_size),
        "logits_bytes": int(logits_bytes),
        "pcie_d2h_gbps": pcie_d2h,
        "est_d2h_us": d2h_us,
        "est_d2h_pct_tpot": round(d2h_pct, 2),
        "pcie_link_width": link_w,
        "pcie_link_width_max": link_w_max,
    }

    # 4a. PCIe D2H Logits Copy -> GPU Argmax / Top-K / Rejection Sampling
    in_graph_argmax = bool(model.get("in_graph_argmax_active", False))
    if in_graph_argmax:
        opps.append(
            _make_opportunity(
                opp_id="L4_pcie_gpu_argmax_sampling",
                layer=4,
                title="GPU-Side Argmax / Top-K & Rejection Sampling (Already Active In-Graph)",
                status="NO-GO",
                est_savings_us=0.0,
                baseline_us=baseline_us,
                stop_threshold="Already active in trace (in-graph GPU ARGMAX detected); do not double-credit.",
                action="Keep existing in-graph GPU ARGMAX active (4 B int32 D2H instead of full logits copy).",
                evidence={**ev_pcie, "in_graph_argmax_active": True},
                nogo_postmortem=_nogo_postmortem(
                    failure_class="REGIME_BOUND",
                    root_cause_why="In-graph GPU ARGMAX is already executing on device; logits PCIe D2H has already been eliminated.",
                    recheck_trigger="Re-evaluate only for temperature>0 non-greedy sampling paths bypassing GPU ARGMAX.",
                    pivot_hypothesis="Focus Layer-4 budget on Speculative Decoding K* or GPU-side Top-K/Top-P sampling.",
                    blocked_potential_us=0.0,
                ),
            )
        )
    elif is_uma or is_cpu:
        opps.append(
            _make_opportunity(
                opp_id="L4_pcie_gpu_argmax_sampling",
                layer=4,
                title="GPU-Side Argmax / Top-K & Speculative Rejection Sampling (Zero-Copy Logits)",
                status="NO-GO",
                est_savings_us=0.0,
                baseline_us=baseline_us,
                stop_threshold="Requires discrete PCIe GPU topology.",
                action="Zero PCIe logits D2H penalty on UMA/CPU; keep host zero-copy sampling.",
                evidence=ev_pcie,
                nogo_postmortem=_nogo_postmortem(
                    failure_class="HARD_PHYSICS",
                    root_cause_why="UMA / CPU-only unified memory shares physical DRAM with host (0 us PCIe logits copy).",
                    recheck_trigger="Re-evaluate only when deploying on discrete PCIe GPU.",
                    pivot_hypothesis="Pivot Layer-4 budget to K* speculative draft optimization and OpenMP sync reduction.",
                    require_hardware_change=True,
                ),
            )
        )
    elif d2h_us >= 40.0 or d2h_pct >= 1.5:
        sav_d2h = round(max(10.0, d2h_us - 4.0), 2)
        opps.append(
            _make_opportunity(
                opp_id="L4_pcie_gpu_argmax_sampling",
                layer=4,
                title="GPU-Side Argmax, Top-K & Rejection Sampling (Eliminate Logits PCIe D2H)",
                status="GO",
                est_savings_us=sav_d2h,
                baseline_us=baseline_us,
                stop_threshold="STOP if logits D2H < 40 us AND < 1.5% TPOT, OR GPU vs host sampler parity diverges.",
                action="Compute greedy argmax / Top-K / rejection sampling on GPU and transfer only `int32_t` token IDs across PCIe.",
                evidence=ev_pcie,
                blocker_key="pcie_x4" if (link_w and link_w_max and link_w < link_w_max) else None,
            )
        )
    else:
        opps.append(
            _make_opportunity(
                opp_id="L4_pcie_gpu_argmax_sampling",
                layer=4,
                title="GPU-Side Argmax & Rejection Sampling (PCIe Logits D2H)",
                status="NO-GO",
                est_savings_us=0.0,
                baseline_us=baseline_us,
                stop_threshold="Triggers automatically when D2H >= 40 us or >= 1.5% of TPOT (Amdahl shift).",
                action="Keep host sampling while fast x16 PCIe keeps logits copy < 1.5% of TPOT.",
                evidence=ev_pcie,
                nogo_postmortem=_nogo_postmortem(
                    failure_class="REGIME_BOUND",
                    root_cause_why=f"Fast PCIe D2H ({pcie_d2h:.1f} GB/s) puts logits transfer at {d2h_us:.1f} us ({d2h_pct:.2f}% < 1.5% of {baseline_us:.0f} us TPOT).",
                    recheck_trigger="Re-evaluate automatically when inner/VRAM optimizations cut t_tok >= 15% (driving D2H >= 1.5% TPOT).",
                    pivot_hypothesis="Re-prioritize Layer-3 bandwidth saturation first; GPU argmax becomes critical post-megakernel.",
                    blocked_potential_us=round(max(5.0, d2h_us - 3.0), 2),
                    min_t_tok_drop_pct=15.0,
                    regime_share_pct=1.5,
                ),
            )
        )

    # 4b. Dense vs Sparse-MoE Renewal-Reward Speculative K* & Tree-Verify ROI
    is_moe = bool(model.get("is_sparse_moe"))
    n_exp = _finite_int(model.get("expert_count"), 0) or 0
    k_act = _finite_int(model.get("experts_active"), 0) or 0
    if is_moe and n_exp > 1 and k_act > 0:
        # Compare K=6 vs K=16 Coupon-Collector active expert expansion
        u_6 = expected_unique_experts_cc(n_exp, k_act, 7, gamma=0.319)
        u_16 = expected_unique_experts_cc(n_exp, k_act, 16, gamma=0.319)
        v_7 = u_6 / float(k_act)
        v_16 = u_16 / float(k_act)
        # Shared-head DFlash/MTP at optimal K*=5..7 boosts net decode ~1.40x..1.65x
        exp_acc_6 = 3.2
        net_speedup_k6 = max(1.10, (1.0 + exp_acc_6) / (0.18 + 1.0 + 0.65 * (v_7 - 1.0)))
        sav_k6 = round(max(150.0, baseline_us * (1.0 - (1.0 / net_speedup_k6))), 2)
        opps.append(
            _make_opportunity(
                opp_id="L4_speculative_kstar_tree",
                layer=4,
                title="Renewal-Reward Optimal K* (Sparse MoE DFlash/MTP Shared-Head Verify)",
                status="GO",
                est_savings_us=sav_k6,
                baseline_us=baseline_us,
                stop_threshold="STOP raising K* when Coupon-Collector V(K+1) grows faster than E[tau(K)] (Theorem-3 gain <= 1.05x).",
                action="Use online Renewal-Reward K* controller (typically K*=5..7 for MoE) with GPU-resident shared-head DFlash/MTP.",
                evidence={
                    "is_sparse_moe": True,
                    "expert_count": n_exp,
                    "experts_active": k_act,
                    "u_eff_b7": round(u_6, 2),
                    "verify_fanout_b7": round(v_7, 2),
                    "est_net_speedup": round(net_speedup_k6, 2),
                },
            )
        )
        # Wide B=16 Tree-Verify on MoE is DEPENDENCY_BLOCKED by Coupon-Collector fan-out + AoS/mmq-few penalty!
        opps.append(
            _make_opportunity(
                opp_id="L4_moe_wide_tree_verify",
                layer=4,
                title="Wide Speculative Tree-Verify (B >= 16 Branches on Sparse MoE)",
                status="NO-GO",
                est_savings_us=0.0,
                baseline_us=baseline_us,
                stop_threshold="STOP until verify batch B=16 routing fan-out V(16) is amortized by SoA-128 + MMQ-few coalescing.",
                action="Cap speculative depth at optimal K* (B <= 8) rather than naive wide tree verification on sparse MoE.",
                evidence={
                    "u_eff_b16": round(u_16, 2),
                    "verify_fanout_b16": round(v_16, 2),
                },
                nogo_postmortem=_nogo_postmortem(
                    failure_class="DEPENDENCY_BLOCKED",
                    root_cause_why=f"MoE expert fan-out expands {k_act} -> {u_16:.1f} active experts at B=16 (V(16)={v_16:.2f}x), exceeding draft acceptance gain on uncoalesced AoS.",
                    recheck_trigger="Re-evaluate when `aos_18b_q40` SoA-128 coalescing AND `k_tail` TensorCore batch MMQ transitions resolve.",
                    pivot_hypothesis="Pivot to narrow chain K*=5..7 with high-acceptance D-PACE DFlash/MTP LoRA drafter.",
                    blocked_potential_us=round(baseline_us * 0.14, 2),
                    blocking_deps=("aos_18b_q40", "k_tail"),
                ),
            )
        )
    else:
        # Dense model: verify B=8..16 enjoys TensorCore reuse with V(B) ~ 1.05..1.18!
        net_speedup_dense = 2.05
        sav_dense = round(max(200.0, baseline_us * (1.0 - 1.0 / net_speedup_dense)), 2)
        opps.append(
            _make_opportunity(
                opp_id="L4_speculative_kstar_tree",
                layer=4,
                title="High-K* / Tree-Verify Speculative Decoding (Dense TensorCore Reuse)",
                status="GO",
                est_savings_us=sav_dense,
                baseline_us=baseline_us,
                stop_threshold="STOP raising K* when verify TensorCore saturation makes V(K+1) > E[tau(K)].",
                action="Use K*=8..15 or lightweight tree verification with MTP/DFlash/N-Gram since dense weights fit in B=8..16 MMQ tile reuse.",
                evidence={
                    "is_sparse_moe": False,
                    "verify_fanout_b8": 1.08,
                    "est_net_speedup": net_speedup_dense,
                },
            )
        )
    return opps


def recheck_nogo_items(
    current_report: Mapping[str, Any],
    prior_report: Mapping[str, Any] | None = None,
    *,
    prev_t_tok_us: float | None = None,
    resolved_blockers: Sequence[str] = (),
) -> dict[str, Any]:
    """Re-evaluate logged NO-GO items against updated latency/blockers (NO-GO Post-Mortem Feedback Loop).

    Returns updated report dict with promoted `RECHECK_PROMOTED` items and summary diagnostics.
    """
    rep = json.loads(json.dumps(current_report, allow_nan=False))
    cur_t = _finite_float((rep.get("baseline") or {}).get("t_tok_us"), 5000.0) or 5000.0
    prev_t = _finite_float(prev_t_tok_us)
    if prev_t is None and isinstance(prior_report, Mapping):
        prev_t = _finite_float((prior_report.get("baseline") or {}).get("t_tok_us"))
    drop_pct = ((prev_t - cur_t) / prev_t * 100.0) if (prev_t is not None and prev_t > 0.0) else 0.0

    resolved_set = {str(x).strip().lower() for x in resolved_blockers if str(x).strip()}
    # Automatically infer blockers cleared between prior_report and current_report
    cur_go_blockers = {
        str(o.get("blocker_key")).lower()
        for o in rep.get("opportunities") or []
        if o.get("status") in ("GO", "RECHECK_PROMOTED") and o.get("blocker_key")
    }
    if isinstance(prior_report, Mapping):
        prior_go_blockers = {
            str(o.get("blocker_key")).lower()
            for o in prior_report.get("opportunities") or []
            if o.get("status") == "GO" and o.get("blocker_key")
        }
        resolved_set |= (prior_go_blockers - cur_go_blockers)

    prior_nogo_map: dict[str, Mapping[str, Any]] = {}
    if isinstance(prior_report, Mapping):
        for o in prior_report.get("opportunities") or []:
            if o.get("status") == "NO-GO" and o.get("id"):
                prior_nogo_map[str(o["id"])] = o

    cur_opps = list(rep.get("opportunities") or [])
    recheck_results: list[dict[str, Any]] = []
    promoted_ids: list[str] = []

    for opp in cur_opps:
        oid = str(opp.get("id") or "")
        src_nogo = opp if opp.get("status") == "NO-GO" else prior_nogo_map.get(oid)
        if not src_nogo or src_nogo.get("status") != "NO-GO":
            continue
        pm = src_nogo.get("nogo_postmortem") or {}
        fclass = str(pm.get("failure_class") or src_nogo.get("failure_class") or "HARD_PHYSICS")
        rule = pm.get("nogo_rule") if isinstance(pm.get("nogo_rule"), Mapping) else {}
        pot_us = _finite_float(pm.get("blocked_potential_us"), 0.0) or 0.0
        min_drop = _finite_float(rule.get("min_t_tok_drop_pct"), 15.0) or 15.0
        req_share = _finite_float(rule.get("regime_share_pct"), 1.5) or 1.5
        deps = [str(d).lower() for d in (rule.get("blocking_deps") or ()) if str(d).strip()]
        bug_key = str(rule.get("bug_key") or "").lower()

        unlocked = False
        unlock_reason = "No recheck condition triggered yet."
        if opp.get("status") in ("GO", "RECHECK_PROMOTED"):
            unlocked = True
            unlock_reason = f"Resolved on current target state (reclassified from prior {fclass} NO-GO)."
        elif fclass == "REGIME_BOUND":
            cur_share = (pot_us / max(1.0, cur_t)) * 100.0 if pot_us > 0.0 else 0.0
            if (drop_pct >= min_drop and pot_us > 0.0) or (pot_us > 0.0 and cur_share >= req_share and drop_pct > 0.0):
                unlocked = True
                unlock_reason = (
                    f"REGIME_BOUND shift: baseline t_tok dropped {drop_pct:.1f}% "
                    f"({prev_t:.0f} -> {cur_t:.0f} us), elevating share to {cur_share:.2f}%."
                )
        elif fclass == "DEPENDENCY_BLOCKED":
            if deps and all(d in resolved_set for d in deps):
                unlocked = True
                unlock_reason = f"All blocking inner-layer dependencies resolved: {', '.join(deps)}."
            else:
                missing = [d for d in deps if d not in resolved_set]
                unlock_reason = f"Still waiting on dependencies: {', '.join(missing) or 'unspecified'}."
        elif fclass == "IMPLEMENTATION_BUG":
            if (bug_key and bug_key in resolved_set) or (oid.lower() in resolved_set):
                unlocked = True
                unlock_reason = f"Implementation fix `{bug_key or oid}` verified resolved."
            else:
                unlock_reason = f"Implementation bug `{bug_key or oid}` still pending verification."
        elif fclass == "HARD_PHYSICS":
            unlock_reason = "HARD_PHYSICS bound remains invariant across speedup unless hardware/quant changes."

        if unlocked and opp.get("status") == "NO-GO":
            opp["status"] = "RECHECK_PROMOTED"
            opp["est_savings_us"] = round(max(10.0, pot_us), 2)
            opp["est_pct_of_baseline"] = round((opp["est_savings_us"] / max(1.0, cur_t)) * 100.0, 2)
            opp["recheck_unlock_reason"] = unlock_reason
            promoted_ids.append(oid)
        elif unlocked:
            opp["status"] = "RECHECK_PROMOTED"
            opp["recheck_unlock_reason"] = unlock_reason
            promoted_ids.append(oid)

        recheck_results.append(
            {
                "id": oid,
                "failure_class": fclass,
                "unlocked": unlocked,
                "new_status": opp.get("status"),
                "reason": unlock_reason,
            }
        )

    cur_opps.sort(key=lambda o: (_STATUS_PRIORITY.get(str(o.get("status")), 9), -float(o.get("est_savings_us") or 0.0), str(o.get("id") or "")))
    for rank_idx, o in enumerate(cur_opps, start=1):
        o["rank"] = rank_idx
    rep["opportunities"] = cur_opps
    _refresh_nogo_summary(rep, recheck_results=recheck_results, promoted_ids=promoted_ids, t_tok_drop_pct=round(drop_pct, 2))
    return _sanitize_for_json(rep)


def _refresh_nogo_summary(
    rep: dict[str, Any],
    *,
    recheck_results: Sequence[Mapping[str, Any]] = (),
    promoted_ids: Sequence[str] = (),
    t_tok_drop_pct: float = 0.0,
) -> None:
    opps = list(rep.get("opportunities") or [])
    by_class: dict[str, int] = {c: 0 for c in NOGO_FAILURE_CLASSES}
    entries: list[dict[str, Any]] = []
    for o in opps:
        if o.get("status") == "NO-GO":
            pm = o.get("nogo_postmortem") or {}
            fc = str(pm.get("failure_class") or o.get("failure_class") or "HARD_PHYSICS")
            by_class[fc] = by_class.get(fc, 0) + 1
            entries.append(
                {
                    "id": o["id"],
                    "layer": o["layer"],
                    "failure_class": fc,
                    "root_cause_why": o.get("root_cause_why"),
                    "recheck_trigger": o.get("recheck_trigger"),
                    "pivot_hypothesis": o.get("pivot_hypothesis"),
                    "blocked_potential_us": pm.get("blocked_potential_us", 0.0),
                }
            )

    go_items = [o for o in opps if o.get("status") in ("GO", "RECHECK_PROMOTED")]
    probe_items = [o for o in opps if o.get("status") == "PROBE_REQUIRED"]
    rep["counts"] = {
        "total": len(opps),
        "GO": sum(1 for o in opps if o.get("status") == "GO"),
        "RECHECK_PROMOTED": sum(1 for o in opps if o.get("status") == "RECHECK_PROMOTED"),
        "PROBE_REQUIRED": len(probe_items),
        "NO-GO": len(entries),
    }
    rep["rank1_pick"] = (
        {
            "id": go_items[0]["id"],
            "layer": go_items[0]["layer"],
            "status": go_items[0]["status"],
            "title": go_items[0]["title"],
            "est_savings_us": go_items[0]["est_savings_us"],
            "stop_threshold": go_items[0]["stop_threshold"],
            "action": go_items[0]["action"],
        }
        if go_items
        else None
    )
    rep["nogo_feedback_loop"] = {
        "schema_version": "1.0.0",
        "nogo_count": len(entries),
        "by_failure_class": by_class,
        "entries": entries,
        "recheck_evaluated": bool(recheck_results),
        "t_tok_drop_pct": float(t_tok_drop_pct),
        "promoted_ids": list(promoted_ids),
        "recheck_results": [dict(r) for r in recheck_results],
    }


def classify_headroom_status(
    measured_stream_pct: float | None,
    *,
    is_speculative: bool = False,
    batch_size: int = 1,
) -> str:
    """Classify measured throughput against 90%/70% live STREAM utilization thresholds.

    Multi-token speculative or >105% single-pass ratios are never labeled AT_SILICON_WALL,
    because dividing multi-token/pass throughput by a B=1 single-pass ceiling is unphysical.
    """
    pct = _finite_float(measured_stream_pct)
    if pct is None:
        return "UNKNOWN"
    if is_speculative and pct > 105.0:
        return "REGIME_MISMATCH_SPECULATIVE"
    if int(batch_size) > 1 and pct > 105.0:
        return "REGIME_MISMATCH_BATCHED"
    if pct > 105.0:
        return "REGIME_MISMATCH_OVER_100PCT"
    if pct >= HEADROOM_WALL_PCT:
        return "AT_SILICON_WALL"
    if pct >= HEADROOM_PUSH_PCT:
        return "PUSH_FURTHER"
    return "MASSIVE_HEADROOM"


def compute_measured_ceiling_target(
    *,
    vram_stream_gbps: float | None,
    active_weight_mib: float | None,
    measured_tps: float | None = None,
    measured_us: float | None = None,
    baseline_us: float | None = None,
    measured_source: str | None = None,
    target_fraction: float = TARGET_CEILING_FRACTION,
    stream_source: str = "layer_probe",
    prior_ceiling_tps: float | None = None,
    prior_bw_gbps: float | None = None,
    active_bytes_estimated: bool = False,
    is_speculative: bool = False,
    batch_size: int = 1,
    trace_bytes_read: float | int | None = None,
    fit_active_bytes: float | int | None = None,
) -> dict[str, Any]:
    """Re-anchor model performance targets directly from live STREAM GB/s and active bytes."""
    bw = _finite_float(vram_stream_gbps)
    act_mib = _finite_float(active_weight_mib)
    frac = _finite_float(target_fraction, TARGET_CEILING_FRACTION) or TARGET_CEILING_FRACTION
    frac = max(0.10, min(1.0, float(frac)))

    eff_fit_bytes = _finite_float(fit_active_bytes)
    if (eff_fit_bytes is None or eff_fit_bytes <= 0.0) and act_mib is not None and act_mib > 0.0 and not active_bytes_estimated:
        eff_fit_bytes = float(act_mib) * 1024.0 * 1024.0
    trace_check = check_trace_bytes_integrity(trace_bytes_read, eff_fit_bytes)

    eff_tps = _finite_float(measured_tps)
    eff_source = measured_source or "modeled_baseline_est"
    if eff_tps is not None and eff_tps > 0.0:
        eff_us = 1_000_000.0 / eff_tps
        if measured_source is None:
            eff_source = "explicit_measured_tps"
    else:
        cand_us = _finite_float(measured_us)
        if cand_us is not None and cand_us > 0.0:
            eff_us = cand_us
            eff_tps = 1_000_000.0 / eff_us
            if measured_source is None:
                eff_source = "explicit_measured_us"
        else:
            b_us = _finite_float(baseline_us)
            if b_us is not None and b_us > 0.0:
                eff_us = b_us
                eff_tps = 1_000_000.0 / eff_us
            else:
                eff_us = None
                eff_tps = None

    prior_ceil = _finite_float(prior_ceiling_tps)
    prior_bw = _finite_float(prior_bw_gbps)
    if bw is None or bw <= 0.0 or act_mib is None or act_mib <= 0.0:
        return {
            "available": False,
            "stream_bw_gbps": round(bw, 2) if (bw is not None and bw > 0.0) else None,
            "stream_source": _ascii_clean(stream_source),
            "active_weight_mib": round(act_mib, 2) if (act_mib is not None and act_mib > 0.0) else None,
            "active_weight_gb": None,
            "active_bytes_estimated": bool(active_bytes_estimated),
            "stream_100pct_tps": None,
            "stream_100pct_us": None,
            "target_fraction": round(frac, 4),
            "target_95pct_tps": None,
            "target_95pct_us": None,
            "target_90pct_tps": None,
            "measured_tps": round(eff_tps, 2) if eff_tps is not None else None,
            "measured_us": round(eff_us, 2) if eff_us is not None else None,
            "measured_source": _ascii_clean(eff_source),
            "measured_stream_pct": None,
            "gap_to_95pct_us": None,
            "signed_gap_to_95pct_us": None,
            "headroom_status": "UNKNOWN",
            "is_speculative": bool(is_speculative),
            "batch_size": max(1, int(batch_size)),
            "regime_warning": None,
            "prior_stale_ceiling_tps": round(prior_ceil, 2) if (prior_ceil is not None and prior_ceil > 0.0) else None,
            "prior_bw_gbps": round(prior_bw, 2) if (prior_bw is not None and prior_bw > 0.0) else None,
            "ceiling_reanchored": False,
            "stale_prior_flagged": False,
            "reanchor_note": "Insufficient live STREAM bandwidth or active byte accounting to anchor ceiling.",
            "trace_bytes_read": trace_check["trace_bytes_read"],
            "fit_active_bytes": trace_check["fit_active_bytes"],
            "trace_to_fit_bytes_ratio": trace_check["trace_to_fit_bytes_ratio"],
            "trace_bytes_underreport_warning": trace_check["trace_bytes_underreport_warning"],
            "trace_bytes_warning_detail": trace_check["warning_detail"],
        }

    active_bytes = float(act_mib) * 1024.0 * 1024.0
    active_gb_si = active_bytes / 1e9
    stream_100_us = (active_gb_si * 1e6) / float(bw)
    stream_100_tps = float(bw) / active_gb_si
    target_95_tps = frac * stream_100_tps
    target_95_us = stream_100_us / frac
    target_90_tps = 0.90 * stream_100_tps

    eff_batch = max(1, int(batch_size))
    regime_warning: str | None = None
    if eff_tps is not None and eff_tps > 0.0 and eff_us is not None and eff_us > 0.0:
        pct_stream = 100.0 * (eff_tps / stream_100_tps)
        signed_gap = eff_us - target_95_us
        gap_95_us = max(0.0, signed_gap)
        status = classify_headroom_status(
            pct_stream,
            is_speculative=bool(is_speculative),
            batch_size=eff_batch,
        )
        if status.startswith("REGIME_MISMATCH_"):
            regime_warning = (
                f"Measured {eff_tps:.2f} t/s is {pct_stream:.1f}% of plain B=1 single-pass STREAM "
                f"ceiling ({stream_100_tps:.2f} t/s); this reflects multi-token/pass speculative or "
                f"batched (B={eff_batch}) throughput and cannot be judged against a plain B=1 wall."
            )
        elif bool(is_speculative):
            regime_warning = (
                "Speculative mode enabled: compare against plain B=1 ceiling for reference only; "
                "use spec_control / spec_xray for true speculative headroom."
            )
        elif eff_batch > 1:
            regime_warning = (
                f"Batched mode (B={eff_batch}): plain B=1 single-pass STREAM ceiling understates "
                "multi-token amortized throughput and omits MoE unique-expert fan-out."
            )
    else:
        pct_stream = None
        signed_gap = None
        gap_95_us = None
        status = "UNKNOWN"

    stale_ceil = prior_ceil is not None and prior_ceil > 0.0 and prior_ceil < 0.99 * stream_100_tps
    stale_bw = prior_bw is not None and prior_bw > 0.0 and prior_bw < 0.99 * float(bw)
    reanchored = bool(
        stale_ceil
        or stale_bw
        or (prior_ceil is not None and prior_ceil > 0.0 and abs(prior_ceil - stream_100_tps) >= 0.5)
        or (prior_bw is not None and prior_bw > 0.0 and abs(prior_bw - float(bw)) >= 0.5)
    )
    stale_flagged = bool(stale_ceil or stale_bw)

    if pct_stream is not None and gap_95_us is not None:
        if status.startswith("REGIME_MISMATCH_"):
            note = regime_warning or (
                f"Regime mismatch ({status}): {eff_tps:.2f} t/s vs plain B=1 ceiling {stream_100_tps:.2f} t/s."
            )
        elif status == "AT_SILICON_WALL":
            note = (
                f"Anchored to {bw:.2f} GB/s ({stream_source}): {eff_tps:.2f} t/s = {pct_stream:.2f}% "
                f"[AT_SILICON_WALL], gap to 95% ({target_95_tps:.2f} t/s) = {gap_95_us:.2f} us/tok."
            )
        elif status == "PUSH_FURTHER":
            note = (
                f"Anchored to {bw:.2f} GB/s ({stream_source}): {eff_tps:.2f} t/s = {pct_stream:.2f}% "
                f"[PUSH_FURTHER], {gap_95_us:.2f} us/tok left to 95% target ({target_95_tps:.2f} t/s)."
            )
        else:
            note = (
                f"Do not settle early ({bw:.2f} GB/s {stream_source}): {eff_tps:.2f} t/s = {pct_stream:.2f}% "
                f"[MASSIVE_HEADROOM]; target 95% = {target_95_tps:.2f} t/s (gap {gap_95_us:.2f} us/tok)."
            )
    else:
        note = f"Anchored to {bw:.2f} GB/s ({stream_source}): 100% floor = {stream_100_tps:.2f} t/s, 95% target = {target_95_tps:.2f} t/s."

    return {
        "available": True,
        "stream_bw_gbps": round(float(bw), 2),
        "stream_source": _ascii_clean(stream_source),
        "active_weight_mib": round(float(act_mib), 2),
        "active_weight_gb": round(active_gb_si, 4),
        "active_bytes_estimated": bool(active_bytes_estimated),
        "stream_100pct_tps": round(stream_100_tps, 2),
        "stream_100pct_us": round(stream_100_us, 2),
        "target_fraction": round(frac, 4),
        "target_95pct_tps": round(target_95_tps, 2),
        "target_95pct_us": round(target_95_us, 2),
        "target_90pct_tps": round(target_90_tps, 2),
        "measured_tps": round(eff_tps, 2) if eff_tps is not None else None,
        "measured_us": round(eff_us, 2) if eff_us is not None else None,
        "measured_source": _ascii_clean(eff_source),
        "measured_stream_pct": round(pct_stream, 2) if pct_stream is not None else None,
        "gap_to_95pct_us": round(gap_95_us, 2) if gap_95_us is not None else None,
        "signed_gap_to_95pct_us": round(signed_gap, 2) if signed_gap is not None else None,
        "headroom_status": status,
        "is_speculative": bool(is_speculative),
        "batch_size": eff_batch,
        "regime_warning": _ascii_clean(regime_warning) if regime_warning else None,
        "prior_stale_ceiling_tps": round(prior_ceil, 2) if (prior_ceil is not None and prior_ceil > 0.0) else None,
        "prior_bw_gbps": round(prior_bw, 2) if (prior_bw is not None and prior_bw > 0.0) else None,
        "ceiling_reanchored": bool(reanchored),
        "stale_prior_flagged": bool(stale_flagged),
        "reanchor_note": _ascii_clean(note),
        "trace_bytes_read": trace_check["trace_bytes_read"],
        "fit_active_bytes": trace_check["fit_active_bytes"],
        "trace_to_fit_bytes_ratio": trace_check["trace_to_fit_bytes_ratio"],
        "trace_bytes_underreport_warning": trace_check["trace_bytes_underreport_warning"],
        "trace_bytes_warning_detail": trace_check["warning_detail"],
    }


def run_discover(
    *,
    atlas_path: str | Path | None = None,
    atlas_data: Mapping[str, Any] | None = None,
    fit_path: str | Path | None = None,
    fit_data: Mapping[str, Any] | None = None,
    doctor_path: str | Path | None = None,
    doctor_data: Mapping[str, Any] | None = None,
    gguf_path: str | Path | None = None,
    lm_head_audit_path: str | Path | None = None,
    lm_head_audit_data: Mapping[str, Any] | None = None,
    bubble_trace_path: str | Path | None = None,
    bubble_trace_data: Mapping[str, Any] | None = None,
    trace_bytes_read: float | int | None = None,
    fit_active_bytes: float | int | None = None,
    arch: str | None = None,
    workload_preset: str | None = None,
    model_name: str | None = None,
    batch_size: int = 1,
    baseline_us: float | None = None,
    measured_tps: float | None = None,
    measured_us: float | None = None,
    stream_gbps: float | None = None,
    is_speculative: bool = False,
    failed_variants: Sequence[str] = (),
    prior_discover_path: str | Path | None = None,
    prior_discover_data: Mapping[str, Any] | None = None,
    prev_t_tok_us: float | None = None,
    resolved_blockers: Sequence[str] = (),
    run_recheck: bool = False,
) -> dict[str, Any]:
    """Run the 5-Layer Inside-Out Opportunity Scanner + NO-GO Post-Mortem Feedback Loop."""
    loaded_doctor = load_json_strict(doctor_path) if (doctor_path and doctor_data is None) else doctor_data

    loaded_fit = load_json_strict(fit_path) if (fit_path and fit_data is None) else fit_data
    gguf_ctx = _extract_gguf_context(gguf_path) if gguf_path else None
    model_ctx = _extract_model_context(
        fit_data=loaded_fit,
        gguf_ctx=gguf_ctx,
        workload_preset=workload_preset,
        model_name=model_name,
    )

    loaded_atlas = atlas_data
    if loaded_atlas is None and atlas_path is not None:
        loaded_atlas = load_json_strict(atlas_path)
    elif loaded_atlas is None and DEFAULT_ATLAS_PATH.is_file():
        loaded_atlas = load_json_strict(DEFAULT_ATLAS_PATH)

    fit_hw_name = (model_ctx.get("fit_hardware") or {}).get("name")
    eff_arch = arch or (model_ctx.get("fit_hardware") or {}).get("profile_id")
    if eff_arch and not str(eff_arch).startswith("sm_"):
        if eff_arch == "rtx3090":
            eff_arch = "sm_86"
        elif eff_arch == "p52":
            eff_arch = "sm_61"
        else:
            eff_arch = None
    doctor_ctx = _extract_doctor_context(
        loaded_doctor,
        target_arch=eff_arch,
        preferred_gpu_name=fit_hw_name,
    )
    pref_gpu = (
        doctor_ctx.get("selected_gpu_name")
        or (doctor_ctx.get("gpu_names") or [None])[0]
        or fit_hw_name
    )
    atlas_ctx = _extract_atlas_context(loaded_atlas, arch=eff_arch, preferred_gpu_name=pref_gpu)

    fit_hw = model_ctx.get("fit_hardware") or {}
    if fit_hw.get("topology") in ("uma_amd_apu", "uma_apple_metal"):
        atlas_ctx["is_uma"] = True
    if fit_hw.get("topology") == "cpu_only":
        atlas_ctx["is_cpu_only"] = True

    eff_stream_override = _finite_float(stream_gbps)
    if eff_stream_override is not None and eff_stream_override > 0.0:
        atlas_ctx["vram_stream_gbps"] = eff_stream_override
        atlas_ctx["probe_available"] = True

    loaded_lm = load_json_strict(lm_head_audit_path) if (lm_head_audit_path and lm_head_audit_data is None) else lm_head_audit_data

    # Determine explicit/fit measured throughput if available before fallback baseline TPOT
    obs_tps = _finite_float(measured_tps)
    obs_us = _finite_float(measured_us)
    obs_source: str | None = None
    if obs_tps is not None and obs_tps > 0.0:
        obs_us = 1_000_000.0 / obs_tps
        obs_source = "explicit_measured_tps"
    elif obs_us is not None and obs_us > 0.0:
        obs_tps = 1_000_000.0 / obs_us
        obs_source = "explicit_measured_us"
    else:
        fit_meas_tps = _finite_float(model_ctx.get("measured_tg_tps"))
        if fit_meas_tps is not None and fit_meas_tps > 0.0:
            obs_tps = fit_meas_tps
            obs_us = 1_000_000.0 / fit_meas_tps
            obs_source = "fit_measured_tg_tps"

    # Compute honest baseline TPOT (us/tok)
    eff_base_us = _finite_float(baseline_us)
    if eff_base_us is not None:
        if obs_tps is None:
            obs_us = eff_base_us
            obs_tps = 1_000_000.0 / eff_base_us
            obs_source = "explicit_baseline_us"
    elif obs_us is not None and obs_us > 0.0:
        eff_base_us = obs_us
    else:
        pred_tg = _finite_float(model_ctx.get("pred_tg_tps"))
        if pred_tg and pred_tg > 0.0:
            eff_base_us = 1_000_000.0 / pred_tg
            obs_tps = pred_tg
            obs_us = eff_base_us
            obs_source = "fit_predicted_tg_tps"
        else:
            act_gb = ((_finite_float(model_ctx.get("active_weight_mib"), 2200.0) or 2200.0) / 1024.0)
            vram_bw = max(20.0, _finite_float(atlas_ctx.get("vram_stream_gbps"), 850.0) or 850.0)
            eff_base_us = ((act_gb * 1e6) / vram_bw) * 1.95
            obs_us = eff_base_us
            obs_tps = 1_000_000.0 / eff_base_us
            obs_source = "modeled_baseline_est"
    eff_base_us = max(50.0, round(float(eff_base_us), 2))

    # Dynamic Measured-Ceiling Target Re-Anchoring (exact SI bytes vs live STREAM GB/s)
    if eff_stream_override is not None and eff_stream_override > 0.0:
        ceil_bw, ceil_bw_src = eff_stream_override, "explicit_stream_gbps"
    elif _finite_float(atlas_ctx.get("vram_stream_gbps")):
        ceil_bw = float(atlas_ctx["vram_stream_gbps"])
        ceil_bw_src = str(atlas_ctx.get("source") or "layer_probe")
    elif atlas_ctx.get("is_cpu_only") and _finite_float(fit_hw.get("bw_cpu_gbps")):
        ceil_bw = float(fit_hw["bw_cpu_gbps"])
        ceil_bw_src = "cpu_dram_fallback"
    elif _finite_float(fit_hw.get("bw_gpu_gbps")):
        ceil_bw = float(fit_hw["bw_gpu_gbps"])
        ceil_bw_src = "fit_hardware_fallback"
    else:
        ceil_bw, ceil_bw_src = None, "unavailable"

    act_mib_raw = _finite_float(model_ctx.get("active_weight_mib"))
    act_mib_est = act_mib_raw is None or act_mib_raw <= 0.0
    eff_act_mib = 2200.0 if act_mib_est else float(act_mib_raw)
    loaded_bt = (
        load_json_strict(bubble_trace_path)
        if (bubble_trace_path and bubble_trace_data is None)
        else bubble_trace_data
    )
    eff_trace_bytes = _finite_float(trace_bytes_read)
    if eff_trace_bytes is None and isinstance(loaded_bt, Mapping):
        eff_trace_bytes = _finite_float(loaded_bt.get("trace_bytes_read"))
    if isinstance(loaded_bt, Mapping):
        top_bt_ops = loaded_bt.get("top_critical_ops") or ()
        if loaded_bt.get("in_graph_argmax_active") or any(
            isinstance(op, Mapping) and "ARGMAX" in str(op.get("op_type") or "").upper()
            for op in top_bt_ops
        ):
            model_ctx["in_graph_argmax_active"] = True
    eff_fit_active_bytes = _finite_float(fit_active_bytes)
    if (eff_fit_active_bytes is None or eff_fit_active_bytes <= 0.0) and not act_mib_est:
        eff_fit_active_bytes = float(act_mib_raw) * 1024.0 * 1024.0
    trace_integrity = check_trace_bytes_integrity(eff_trace_bytes, eff_fit_active_bytes)

    prior_bw = None if atlas_ctx.get("is_cpu_only") else _finite_float(fit_hw.get("bw_gpu_gbps"))
    measured_ceiling = compute_measured_ceiling_target(
        vram_stream_gbps=ceil_bw,
        active_weight_mib=eff_act_mib,
        measured_tps=obs_tps,
        measured_us=obs_us,
        baseline_us=eff_base_us,
        measured_source=obs_source,
        stream_source=ceil_bw_src,
        prior_ceiling_tps=model_ctx.get("silicon_ceiling_tg_tps"),
        prior_bw_gbps=prior_bw,
        active_bytes_estimated=act_mib_est,
        is_speculative=bool(is_speculative),
        batch_size=max(1, int(batch_size)),
        trace_bytes_read=eff_trace_bytes,
        fit_active_bytes=eff_fit_active_bytes,
    )

    opps: list[dict[str, Any]] = []
    opps.extend(_audit_layer0_register_sass(atlas_ctx, model_ctx, eff_base_us))
    opps.extend(_audit_layer1_smem_ktail(atlas_ctx, model_ctx, eff_base_us))
    opps.extend(_audit_layer2_l2_fusion(atlas_ctx, model_ctx, eff_base_us, failed_variants=failed_variants))
    opps.extend(_audit_layer3_memory_quant_lmhead(atlas_ctx, doctor_ctx, model_ctx, eff_base_us, lm_head_audit=loaded_lm))
    opps.extend(_audit_layer4_pcie_spec(atlas_ctx, doctor_ctx, model_ctx, eff_base_us, batch_size=max(1, int(batch_size))))

    opps.sort(key=lambda o: (_STATUS_PRIORITY.get(str(o.get("status")), 9), -float(o.get("est_savings_us") or 0.0), str(o.get("id") or "")))
    for rank_idx, o in enumerate(opps, start=1):
        o["rank"] = rank_idx

    report: dict[str, Any] = {
        "schema_version": DISCOVER_SCHEMA_VERSION,
        "target": {
            "arch": atlas_ctx.get("arch"),
            "gpu_name": atlas_ctx.get("gpu_name"),
            "atlas_source": atlas_ctx.get("source"),
            "probe_available": bool(atlas_ctx.get("probe_available")),
            "model_name": model_ctx.get("model_name"),
            "quant": model_ctx.get("quant"),
            "is_sparse_moe": bool(model_ctx.get("is_sparse_moe")),
            "active_weight_mib": model_ctx.get("active_weight_mib"),
            "vocab_size": model_ctx.get("vocab_size"),
            "batch_size": max(1, int(batch_size)),
        },
        "baseline": {
            "t_tok_us": eff_base_us,
            "tok_per_sec_est": round(1_000_000.0 / eff_base_us, 2),
            "stream_100pct_tps": measured_ceiling.get("stream_100pct_tps"),
            "target_95pct_tps": measured_ceiling.get("target_95pct_tps"),
            "measured_stream_pct": measured_ceiling.get("measured_stream_pct"),
            "gap_to_95pct_us": measured_ceiling.get("gap_to_95pct_us"),
            "headroom_status": measured_ceiling.get("headroom_status"),
        },
        "measured_ceiling": measured_ceiling,
        "trace_integrity": trace_integrity,
        "opportunities": opps,
    }
    _refresh_nogo_summary(report)

    loaded_prior = load_json_strict(prior_discover_path) if (prior_discover_path and prior_discover_data is None) else prior_discover_data
    if run_recheck or loaded_prior is not None or prev_t_tok_us is not None or resolved_blockers:
        report = recheck_nogo_items(
            report,
            prior_report=loaded_prior,
            prev_t_tok_us=prev_t_tok_us,
            resolved_blockers=resolved_blockers,
        )
    return _sanitize_for_json(report)


def discover_to_json(report: Mapping[str, Any]) -> str:
    return json.dumps(_sanitize_for_json(report), indent=2, allow_nan=False) + "\n"


def write_discover_json(report: Mapping[str, Any], out_path: str | Path) -> Path:
    return _atomic_write_text(out_path, discover_to_json(report), mode=0o644)


def render_discover_markdown(report: Mapping[str, Any]) -> str:
    """Render ranked Inside-Out 5-Layer Opportunity table + NO-GO feedback post-mortems in Markdown."""
    tgt = report.get("target") or {}
    base = report.get("baseline") or {}
    ceil = report.get("measured_ceiling") or {}
    cnt = report.get("counts") or {}
    r1 = report.get("rank1_pick")
    lines = [
        "# rooflab Inside-Out 5-Layer Opportunity Scan (`rooflab discover`)",
        "",
        f"- **Target Silicon:** `{tgt.get('gpu_name')}` (`{tgt.get('arch')}`, source=`{tgt.get('atlas_source')}`)",
        f"- **Model:** `{tgt.get('model_name')}` (`{tgt.get('quant')}`, sparse_moe=`{tgt.get('is_sparse_moe')}`, batch=`{tgt.get('batch_size')}`)",
        f"- **Baseline Estimate:** `{base.get('t_tok_us')} us/tok` (`{base.get('tok_per_sec_est')} t/s`)",
    ]
    if ceil.get("available"):
        lines.append(
            f"- **Measured STREAM Ceiling:** `{ceil.get('stream_100pct_tps')} t/s` (`100%` @ `{ceil.get('stream_bw_gbps')} GB/s` `{ceil.get('stream_source')}`) "
            f"| **Target 95%:** `{ceil.get('target_95pct_tps')} t/s` "
            f"| **Measured:** `{ceil.get('measured_tps')} t/s` (`{ceil.get('measured_stream_pct')}%`) "
            f"| **Gap to 95%:** `{ceil.get('gap_to_95pct_us')} us/tok` "
            f"| **Status:** `{ceil.get('headroom_status')}`"
        )
    ti = report.get("trace_integrity") or {}
    if ti.get("trace_bytes_underreport_warning"):
        lines.append(
            f"- **Trace Bytes Integrity Warning:** `trace_bytes_read={ti.get('trace_bytes_gb')} GB` < `0.95 * fit_active_bytes={ti.get('fit_active_gb')} GB` "
            f"(`ratio={ti.get('trace_to_fit_bytes_ratio')}` - super-fusion profiler under-counting)"
        )
    lines.append(
        f"- **Counts:** `GO={cnt.get('GO', 0)}` | `RECHECK_PROMOTED={cnt.get('RECHECK_PROMOTED', 0)}` | `PROBE_REQUIRED={cnt.get('PROBE_REQUIRED', 0)}` | `NO-GO={cnt.get('NO-GO', 0)}`"
    )
    if r1:
        lines.append(f"- **Autonomous Rank 1 Pick:** `{r1['id']}` (+`{r1['est_savings_us']} us/tok`) - {r1['title']}")
    lines.extend(
        [
            "",
            "| Rank | Layer | ID | Status | Est. Save (us/tok) | Baseline % | Stop Threshold |",
            "|---:|---|---|---|---:|---:|---|",
        ]
    )
    for o in report.get("opportunities") or []:
        lines.append(
            f"| {o['rank']} | {o['layer_label']} | `{o['id']}` | `{o['status']}` | "
            f"{o['est_savings_us']:.1f} | {o['est_pct_of_baseline']:.2f}% | {o['stop_threshold']} |"
        )

    fb = report.get("nogo_feedback_loop") or {}
    entries = fb.get("entries") or []
    if entries or fb.get("promoted_ids"):
        lines.extend(["", "## NO-GO Post-Mortem Feedback Loop"])
        if fb.get("promoted_ids"):
            lines.append(f"- **RECHECK_PROMOTED:** `{', '.join(fb['promoted_ids'])}` (t_tok drop `{fb.get('t_tok_drop_pct', 0.0):.1f}%`)")
        for ent in entries:
            lines.append(
                f"- `{ent['id']}` [`{ent['failure_class']}`]: {ent['root_cause_why']} "
                f"| Recheck: {ent['recheck_trigger']} | Pivot: {ent['pivot_hypothesis']}"
            )
    return "\n".join(_ascii_clean(ln) for ln in lines) + "\n"


def render_discover_ascii(report: Mapping[str, Any], *, max_width: int = 78) -> str:
    """Render concise <=78-col pure-ASCII terminal summary of ranked Inside-Out opportunities."""
    w = max(64, min(78, int(max_width)))
    inner = w - 4
    bar = "+" + "-" * (w - 2) + "+"
    tgt = report.get("target") or {}
    base = report.get("baseline") or {}
    ceil = report.get("measured_ceiling") or {}
    hdr_gpu = f"GPU: {tgt.get('gpu_name')} ({tgt.get('arch')}) | Model: {tgt.get('model_name')} ({tgt.get('quant')})"
    hdr_base = f"Baseline: {base.get('t_tok_us')} us/tok ({base.get('tok_per_sec_est')} t/s)"
    lines = [
        bar,
        f"| {_ascii_clean('ROOFLAB DISCOVER // 5-LAYER INSIDE-OUT OPPORTUNITY SCAN')[:inner]:<{inner}} |",
        bar,
        f"| {_ascii_clean(hdr_gpu)[:inner]:<{inner}} |",
        f"| {_ascii_clean(hdr_base)[:inner]:<{inner}} |",
    ]
    if ceil.get("available"):
        hdr_ceil = (
            f"Ceil:{ceil.get('stream_100pct_tps')} t/s 95%:{ceil.get('target_95pct_tps')} "
            f"| {ceil.get('measured_stream_pct')}% [{ceil.get('headroom_status')}] gap={ceil.get('gap_to_95pct_us')}us"
        )
        lines.append(f"| {_ascii_clean(hdr_ceil)[:inner]:<{inner}} |")
    ti = report.get("trace_integrity") or {}
    if ti.get("trace_bytes_underreport_warning"):
        warn_tb = (
            f"WARN trace_bytes={ti.get('trace_bytes_gb')}GB < 0.95*fit({ti.get('fit_active_gb')}GB) "
            f"r={ti.get('trace_to_fit_bytes_ratio')}"
        )
        lines.append(f"| {_ascii_clean(warn_tb)[:inner]:<{inner}} |")
    lines.append(bar)
    for o in report.get("opportunities") or []:
        row = f"#{o['rank']} [{o['status']}] {o['id']} (+{o['est_savings_us']:.1f}us) {o['layer_label']}"
        lines.append(f"| {_ascii_clean(row)[:inner]:<{inner}} |")
        if o["status"] == "NO-GO":
            pm_line = f"  [{o.get('failure_class')}] Pivot: {o.get('pivot_hypothesis')}"
            lines.append(f"| {_ascii_clean(pm_line)[:inner]:<{inner}} |")
    fb = report.get("nogo_feedback_loop") or {}
    if fb.get("promoted_ids"):
        p_line = f"RECHECK_PROMOTED: {', '.join(fb['promoted_ids'])}"
        lines.append(bar)
        lines.append(f"| {_ascii_clean(p_line)[:inner]:<{inner}} |")
    lines.append(bar)
    return "\n".join(lines) + "\n"
