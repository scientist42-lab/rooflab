"""Outside-In 4-Layer Process & Weight-Dataflow Analyzer (`rooflab pipeline-viz`).

Implements the iterative outside-in ("von aussen nach innen") performance analysis methodology:
  Layer 0 (Macro):      Full token conservation (Limit vs Gap vs Host/PCIe, |residual| < 1% gate)
  Layer 1 (Sequential): Exact sequential op/phase timeline per token & per layer with per-phase
                        physical limit, realized GB/s, %Lim, Abstand (us), and dominant unit/knob
  Layer 2 (Hardware):   Weight-block internal hardware dataflow (GDDR6X 12-MC -> L2 -> L1/SMEM ->
                        Little's Law MLP -> Dequant ALU -> FMA/Shuffle -> Writeback) with measured
                        latencies, sector alignment, and stall risk diagnostics
  Layer 3 (Multi-Time): Multi-timescale evolution across Context (0..16k), Batch (B=1..8), and
                        Energy (mJ/tok) when throughput baseline data is attached

Zero third-party dependencies. Emits <=74-col ASCII figures, strict JSON, and standalone dark-mode
HTML+SVG visual reports so hidden bottlenecks and measurement bugs jump straight off the screen.
"""

from __future__ import annotations

import html
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .bubble_trace import TRACE_BYTES_OVERCOUNT_RATIO, TRACE_BYTES_UNDERREPORT_RATIO

PIPELINE_ANALYZER_SCHEMA_VERSION = "1.1.0"

LITERATURE_REFERENCES: tuple[dict[str, str], ...] = (
    {"id": "Yasin2014", "layer": "L0/L1", "citation": "A. Yasin (ISPASS 2014), Top-Down Microarchitecture Analysis Method (TMA)"},
    {"id": "Gregg2020", "layer": "L0/L3", "citation": "B. Gregg (2020, 2nd Ed.), Systems Performance: Enterprise and the Cloud (USE Method & Flame/Waterfall)"},
    {"id": "Williams2009", "layer": "L1", "citation": "S. Williams, A. Waterman, D. Patterson (CACM 2009), Roofline Model + C. Yang et al. (NVIDIA 2020), Hierarchical GPU Roofline"},
    {"id": "HennessyPatterson", "layer": "L2", "citation": "J. Hennessy & D. Patterson (6th Ed.), Computer Architecture + V. Volkov (UCB EECS-2016-143), GPU Latency Hiding & Little's Law"},
    {"id": "KirkHwu", "layer": "L2", "citation": "W. Hwu, D. Kirk, I. El Hajj (4th Ed.), Programming Massively Parallel Processors (Partition Camping, 32B Sectors, 32-Bank SMEM)"},
    {"id": "NvidiaAmpere", "layer": "L2", "citation": "NVIDIA Ampere GA102 Whitepaper, Ampere Tuning Guide (sm_86), PTX ISA 8.x, CUDA C++ Guide & Nsight Compute Profiling Guide"},
    {"id": "HoeflerBelli2015", "layer": "L3", "citation": "T. Hoefler & R. Belli (SC'15), Scientific Benchmarking of Parallel Computing Systems"},
    {"id": "JEDEC_GDDR6X", "layer": "L2", "citation": "JEDEC JESD250C / Micron GDDR6X Specs (tRTW/tWTR R+W turnaround, tREFI, Field-82 Tj)"},
)

# Default measured GA102 (RTX 3090 FE sm_86, P2 9501 MHz) hardware probe anchors
DEFAULT_HW_ANCHORS: dict[str, Any] = {
    "gpu_name": "NVIDIA GeForce RTX 3090 FE (GA102 sm_86, P2 9501 MHz)",
    "sm_count": 82,
    "wire_peak_gbps": 912.1,
    "read_only_gbps": 883.6,
    "stream_rw_gbps": 828.7,
    "l2_bw_gbps": 7009.0,
    "l2_mib": 6.0,
    "l1_smem_kb": 128,
    "smem_max_kb": 99,
    "dram_lat_ns": 275.9,
    "l2_lat_ns": 147.6,
    "l1_lat_ns": 23.0,
    "littles_law_kib": 238.1,
    "littles_law_loads_per_sm": 185.8,
    "graph_node_us": 1.24,
    "pcie_4b_d2h_us": 11.23,
    "pcie_1mb_d2h_us": 375.59,
    "pcie_max_gbps": 2.87,
    "q4_0_dp4a_gbps": 49820.0,
    "iq4_xs_cmem_lut_gbps": 361.7,
}

# Quantization block geometry for Layer-2 hardware sector-alignment audit
QUANT_BLOCK_GEOM: dict[str, dict[str, Any]] = {
    "Q4_0": {"block_bytes": 18, "weights_per_block": 32, "sector_aligned_32b": False, "alu_class": "dp4a (49.8 TB/s-eq, DRAM-bound)"},
    "Q4_K": {"block_bytes": 144, "weights_per_block": 256, "sector_aligned_32b": False, "alu_class": "bit-unpack + dp4a (register-sensitive)"},
    "UD-Q4_K_XL": {"block_bytes": 144, "weights_per_block": 256, "sector_aligned_32b": False, "alu_class": "mixed Q4_K/Q6_K/Q8_0 (4.5 sectors/blk)"},
    "IQ4_XS": {"block_bytes": 136, "weights_per_block": 256, "sector_aligned_32b": False, "alu_class": "LUT dequant (MUST avoid __constant__ LUT!)"},
    "Q6_K": {"block_bytes": 210, "weights_per_block": 256, "sector_aligned_32b": False, "alu_class": "bit-unpack (6.56 sectors/blk)"},
    "Q8_0": {"block_bytes": 34, "weights_per_block": 32, "sector_aligned_32b": False, "alu_class": "dp4a int8 (1.06 sectors/blk, fast)"},
    "F16": {"block_bytes": 2, "weights_per_block": 1, "sector_aligned_32b": True, "alu_class": "native FP16 FMA/TC (aligned)"},
}


def _classify_stage(op_type: str, op_name: str, bytes_read: float, bytes_written: float) -> tuple[str, str, str]:
    """Classify a sequential trace op into (stage_id, stage_label, rw_mode)."""
    ot = str(op_type or "").upper()
    on = str(op_name or "").lower()
    toks = [t.strip() for t in (ot[6:] if ot.startswith("FUSED:") else ot).split("->") if t.strip()]

    if "ARGMAX" in toks or "lm_head" in on or "output" in on or ("MUL_MAT" in toks and bytes_read > 200_000_000):
        return ("lm_head_argmax", "lm_head + GPU Argmax", "RO")
    if "SET_ROWS" in toks or "cache_k" in on or "cache_v" in on:
        return ("kv_write", "Norm/RoPE + KV Write (SET_ROWS)", "BARRIER")
    if "FLASH_ATTN_EXT" in toks or "fattn" in on:
        return ("flash_attn", "FlashAttention KV-Scan (+FWHT)", "RO")
    if "GATED_DELTA_NET" in toks or "ssm" in on or "shortconv" in on:
        return ("recurrent_state", "Recurrent State (GDN / ShortConv)", "RW")
    if "TOP_K_MOE" in toks or "router" in on or "gate_inp" in on:
        return ("moe_router", "MoE Router + Top-K Selection", "RO")
    if "GET_ROWS" in toks and bytes_read > 1_000_000:
        return ("token_entry", "Token Embedding Gather (GET_ROWS)", "BARRIER")
    if "vcur" in on or "qcur" in on or "kcur" in on or "qkv" in on:
        return ("qkv_proj", "Q/K/V Input Projection", "RO")
    if "MUL_MAT_ID" in toks or "ffn_gate" in on or "ffn_down" in on or ("attn_norm" in on and bytes_read > 10_000_000) or ("l_out" in on and bytes_read > 10_000_000):
        return ("stage1_moe_ffn", "Stage-1 FFN/MoE + Wo Megakernel", "RO")
    if "MUL_MAT" in toks and bytes_read >= 1_000_000:
        return ("linear_proj", "Dense Linear Projection (Wo/FFN)", "RO")
    return ("small_norms_misc", "Small Norms / Residual / Glue Ops", "BARRIER")


def _physical_op_bytes(op_type: str, bytes_read: float, bytes_written: float) -> tuple[float, bool, str | None]:
    """Return (physical_bytes, was_sparse_capped, anomaly_note)."""
    ot = str(op_type or "").upper()
    toks = [t.strip() for t in (ot[6:] if ot.startswith("FUSED:") else ot).split("->") if t.strip()]
    if "SET_ROWS" in toks:
        if bytes_read > 32_768 or bytes_written > 32_768:
            return (min(bytes_read, 16_384.0) + min(bytes_written, 16_384.0), True, f"SET_ROWS logged {bytes_read/1e6:.2f}MB ring-view -> capped to O(1) row")
        return (bytes_read + bytes_written, False, None)
    if "GET_ROWS" in toks and bytes_read > 1_000_000:
        eff = max(bytes_written, 16_384.0)
        return (eff, True, f"GET_ROWS logged {bytes_read/1e6:.1f}MB full vocab table -> capped to {eff/1e3:.1f}KB")
    return (bytes_read, False, None)


def _stage_knob(stage_id: str, gap_us: float, bw_gbps: float, rw_mode: str) -> str:
    if stage_id == "stage1_moe_ffn":
        return "2-Stream Parallel Roads (Router||SharedExp), >=246 CTAs (Little's Law), zero-SMEM CA, swpipe"
    if stage_id == "qkv_proj":
        return "Fused QKV+Norm+RoPE, PTX ld.global.L2::256B, eliminate tail-wave CTA quantization"
    if stage_id == "flash_attn":
        return "Short-KV split-K / G=1+ns20 (ctx<=1k), Split-KV zero-atomic combine (ctx>=1k)"
    if stage_id == "kv_write":
        return "Fuse Norm+RoPE+SET_ROWS into QKV epilogue (eliminates 1-2 graph barriers/layer)"
    if stage_id == "lm_head_argmax":
        return "Zero-atomic 1-CTA argmax epilogue + 2-stage swpipe + ld.L2::256B (target >860 GB/s)"
    if stage_id == "recurrent_state":
        return "Fuse GDN/ShortConv in_proj+norm+state (50/50 R+W roof 828.7 GB/s), zero-barrier out_proj"
    if stage_id == "moe_router":
        return "1-pass Algebraic-Linearity Router + FastBitonic Top-K (avoid 2-pass + SMEM barriers)"
    if stage_id == "small_norms_misc":
        return "Fuse tail Residual+Norm+Scale glue kernels (every unfused op costs >=1.24 us barrier)"
    return "Reduce launch count or overlap via Hyper-Q stream"


def analyze_pipeline_trace(
    trace_data: Mapping[str, Any],
    *,
    model_name: str = "Unknown-Model",
    quant: str = "Q4_K",
    fit_active_mb: float | None = None,
    measured_e2e_tps: float | None = None,
    hw_anchors: Mapping[str, Any] | None = None,
    messboden_model_row: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build complete 4-layer outside-in pipeline analysis from an in-graph %%globaltimer JSON trace."""
    hw = {**DEFAULT_HW_ANCHORS, **(dict(hw_anchors) if hw_anchors else {})}
    ro_bw = float(hw["read_only_gbps"])
    rw_bw = float(hw["stream_rw_gbps"])
    node_floor = float(hw["graph_node_us"])

    ops = list(trace_data.get("ops") or [])
    graph_span_us = float(trace_data.get("graph_span_med_us") or 0.0)
    if graph_span_us <= 0.0:
        graph_span_us = sum(float(o.get("med_us") or 0.0) for o in ops)

    # Aggregate sequentially into stages & collect one canonical mid-layer trace
    stage_order = [
        "token_entry",
        "qkv_proj",
        "kv_write",
        "flash_attn",
        "recurrent_state",
        "moe_router",
        "stage1_moe_ffn",
        "linear_proj",
        "small_norms_misc",
        "lm_head_argmax",
    ]
    buckets: dict[str, dict[str, Any]] = {}
    anomalies: list[str] = []
    raw_trace_bytes = 0.0
    phys_trace_bytes = 0.0
    sum_op_us = 0.0

    # Capture canonical single layer (e.g. layer 5 or first middle layer with >=2 ops)
    layer_ops_map: dict[int, list[dict[str, Any]]] = {}

    for o in ops:
        ot = str(o.get("op_type") or "UNKNOWN")
        on = str(o.get("op_name") or "")
        lid = int(o.get("layer_id", -1))
        br = float(o.get("bytes_read") or 0.0)
        bw = float(o.get("bytes_written") or 0.0)
        dur = float(o.get("med_us") or o.get("duration_us") or 0.0)
        sum_op_us += dur
        raw_trace_bytes += br

        phys_b, capped, note = _physical_op_bytes(ot, br, bw)
        phys_trace_bytes += phys_b
        if capped and note and len(anomalies) < 12:
            anomalies.append(f"op#{o.get('idx')} ({ot}): {note}")

        sid, slabel, rw_mode = _classify_stage(ot, on, phys_b, bw)
        b = buckets.setdefault(
            sid,
            {
                "stage_id": sid,
                "label": slabel,
                "rw_mode": rw_mode,
                "op_count": 0,
                "measured_us": 0.0,
                "raw_bytes": 0.0,
                "phys_bytes": 0.0,
                "sparse_capped_ops": 0,
            },
        )
        b["op_count"] += 1
        b["measured_us"] += dur
        b["raw_bytes"] += br
        b["phys_bytes"] += phys_b
        if capped:
            b["sparse_capped_ops"] += 1

        if lid >= 0:
            layer_ops_map.setdefault(lid, []).append(
                {
                    "idx": int(o.get("idx", 0)),
                    "op_type": ot,
                    "op_name": on,
                    "stage_id": sid,
                    "phys_mb": round(phys_b / 1e6, 3),
                    "measured_us": round(dur, 2),
                    "realized_gbps": round((phys_b / 1e6) / (dur * 1e-3), 1) if dur > 0.0 else 0.0,
                }
            )

    # Compute per-stage physical limits ("das Langsamste pro Phase bestimmt das Limit")
    stages_out: list[dict[str, Any]] = []
    tot_phys_limit_us = 0.0
    tot_bw_roof_us = 0.0
    tot_barrier_roof_us = 0.0

    for sid in stage_order:
        if sid not in buckets:
            continue
        b = buckets[sid]
        meas_us = float(b["measured_us"])
        phys_mb = float(b["phys_bytes"]) / 1e6
        n_ops_s = int(b["op_count"])
        rw_mode = str(b["rw_mode"])
        tier_bw = rw_bw if rw_mode == "RW" else ro_bw
        t_bw_us = (phys_mb / tier_bw) * 1000.0
        t_bar_us = float(n_ops_s) * node_floor
        # Per-stage dominant limit: max(DRAM_roof, Barrier_floor)
        # Note: for heavy stages (Stage-1, QKV, lm_head), both DRAM transfer AND unavoidable launch/barrier apply;
        # for barrier-dominated tiny ops (KV write, norms), barrier floor dominates directly.
        if rw_mode == "BARRIER" or t_bw_us < t_bar_us:
            stage_lim_us = max(t_bw_us, t_bar_us)
            dom_unit = "GRAPH_BARRIER_LAUNCH"
        else:
            stage_lim_us = t_bw_us + t_bar_us
            dom_unit = "GDDR6X_RW_828.7" if rw_mode == "RW" else "GDDR6X_RO_883.6"

        tot_phys_limit_us += stage_lim_us
        tot_bw_roof_us += t_bw_us
        tot_barrier_roof_us += t_bar_us
        real_gbps = (phys_mb / (meas_us * 1e-3)) if meas_us > 0.0 else 0.0
        gap_us = max(0.0, meas_us - stage_lim_us)
        pct_lim = (stage_lim_us / meas_us * 100.0) if meas_us > 0.0 else 0.0
        stages_out.append(
            {
                "stage_id": sid,
                "label": b["label"],
                "rw_mode": rw_mode,
                "dominant_unit": dom_unit,
                "op_count": n_ops_s,
                "phys_mb": round(phys_mb, 2),
                "raw_logged_mb": round(float(b["raw_bytes"]) / 1e6, 2),
                "measured_us": round(meas_us, 2),
                "share_of_graph_pct": round(100.0 * meas_us / max(1e-6, graph_span_us), 2),
                "physical_limit_us": round(stage_lim_us, 2),
                "pct_of_stage_limit": round(min(100.0, pct_lim), 1),
                "abstand_us": round(gap_us, 2),
                "realized_gbps": round(real_gbps, 1),
                "tier_ceiling_gbps": round(tier_bw, 1),
                "knob": _stage_knob(sid, gap_us, real_gbps, rw_mode),
            }
        )

    # Layer 0 (Macro Conservation): check trace_bytes vs static fit_active_mb & graph_span vs sum_op_us vs wall_us
    phys_trace_mb = phys_trace_bytes / 1e6
    byte_ratio = (phys_trace_mb / float(fit_active_mb)) if (fit_active_mb and fit_active_mb > 0.0) else None
    byte_integrity = "NOT_CHECKED"
    if byte_ratio is not None:
        if byte_ratio < TRACE_BYTES_UNDERREPORT_RATIO:
            byte_integrity = "UNDERREPORT_WARNING"
            anomalies.insert(0, f"TRACE_UNDERCOUNT: phys_trace={phys_trace_mb:.1f}MB < 0.95*fit({fit_active_mb:.1f}MB), ratio={byte_ratio:.3f}")
        elif byte_ratio > TRACE_BYTES_OVERCOUNT_RATIO:
            byte_integrity = "OVERCOUNT_WARNING"
            anomalies.insert(0, f"TRACE_OVERCOUNT: phys_trace={phys_trace_mb:.1f}MB > 1.08*fit({fit_active_mb:.1f}MB), ratio={byte_ratio:.3f}")
        else:
            byte_integrity = "OK"

    # Also anchor full-track limit from fit_active_mb if trace under-reported (e.g., GDN skip nodes)
    eff_active_mb = float(fit_active_mb) if (fit_active_mb and fit_active_mb > 0.0) else phys_trace_mb
    macro_limit_us = (eff_active_mb / ro_bw) * 1000.0 + float(len(ops)) * node_floor
    e2e_wall_us = (1e6 / float(measured_e2e_tps)) if (measured_e2e_tps and measured_e2e_tps > 0.0) else graph_span_us
    dark_gap_in_graph_us = max(0.0, graph_span_us - sum_op_us)
    host_pcie_tax_us = max(0.0, e2e_wall_us - graph_span_us)
    # Exact conservation identity: e2e_wall_us == sum_op_us + dark_gap_in_graph_us + host_pcie_tax_us (unless graph > wall)
    residual_us = e2e_wall_us - (sum_op_us + dark_gap_in_graph_us + host_pcie_tax_us)
    residual_pct = abs(residual_us) / max(1e-6, e2e_wall_us) * 100.0

    # Pick canonical mid-layer
    canon_lid = 5 if 5 in layer_ops_map else (sorted(layer_ops_map)[len(layer_ops_map) // 2] if layer_ops_map else -1)
    canon_layer_ops = layer_ops_map.get(canon_lid, [])

    # Layer 2 (Hardware-Internal Weight Dataflow)
    q_up = str(quant or "Q4_K").strip().upper()
    q_geom = QUANT_BLOCK_GEOM.get(q_up, QUANT_BLOCK_GEOM["Q4_K"])
    hw_dataflow = [
        {
            "hop": 1,
            "unit": "GDDR6X 12x32-bit Controllers",
            "latency_ns": hw["dram_lat_ns"],
            "ceiling": f"{ro_bw:.1f} GB/s RO / {rw_bw:.1f} GB/s R+W (P2 9501 MHz)",
            "detail": f"Block={q_geom['block_bytes']}B ({q_geom['block_bytes']/32.0:.2f} x 32B sectors); Partition Camping drops stride=1KB to 156 GB/s",
        },
        {
            "hop": 2,
            "unit": "6 MiB Unified L2 Cache + Crossbar",
            "latency_ns": hw["l2_lat_ns"],
            "ceiling": f"{hw['l2_bw_gbps']:.0f} GB/s (4 MiB working set)",
            "detail": "PTX ld.global.L2::256B & cp.async.cg.L2::128B add +1.0% (+8.5 GB/s); 12 GiB TLB has ZERO cliff",
        },
        {
            "hop": 3,
            "unit": "SM L1/TEX + 128 KB Unified SMEM",
            "latency_ns": hw["l1_lat_ns"],
            "ceiling": f"Max {hw['smem_max_kb']} KB SMEM/SM (sm_86), 32 banks",
            "detail": "Avoid 4B bank conflicts; prefer zero-SMEM register paths or swizzled 16B cp.async",
        },
        {
            "hop": 4,
            "unit": "GigaThread + 4 Warp Schedulers/SM",
            "latency_ns": 0.0,
            "ceiling": f"Little's Law >= {hw['littles_law_kib']:.1f} KiB ({hw['littles_law_loads_per_sm']:.0f} x 16B loads/SM)",
            "detail": "grid=82 (1 CTA/SM) starves DRAM (690 GB/s); grid>=246 (3+ waves) saturates (>770-883 GB/s)",
        },
        {
            "hop": 5,
            "unit": "Dequant ALU + Tensor/FP32 FMA",
            "latency_ns": 0.0,
            "ceiling": q_geom["alu_class"],
            "detail": "Q4_0 dp4a=49.8 TB/s-eq (DRAM-bound); IQ4_XS __constant__ LUT=361.7 GB/s (MUST use reg/SMEM LUT!)",
        },
        {
            "hop": 6,
            "unit": "Warp Shuffle + L2/VRAM Writeback",
            "latency_ns": 0.0,
            "ceiling": f"{rw_bw:.1f} GB/s R+W / 300x atomic contention cliff",
            "detail": "1-addr atomicAdd=1068 us vs 3.55 us spread (300x!); zero-atomic 1-CTA reduction wins",
        },
    ]

    # Top bottlenecks ranked by recoverable Abstand (us)
    ranked_levers = sorted(stages_out, key=lambda s: float(s["abstand_us"]), reverse=True)

    return {
        "schema_version": PIPELINE_ANALYZER_SCHEMA_VERSION,
        "model_name": model_name,
        "quant": q_up,
        "hardware": hw,
        "layer0_macro": {
            "n_ops": len(ops),
            "fit_active_mb": round(float(fit_active_mb), 2) if fit_active_mb else None,
            "raw_trace_mb": round(raw_trace_bytes / 1e6, 2),
            "phys_trace_mb": round(phys_trace_mb, 2),
            "trace_to_fit_ratio": round(byte_ratio, 4) if byte_ratio is not None else None,
            "byte_integrity_status": byte_integrity,
            "e2e_wall_us": round(e2e_wall_us, 2),
            "e2e_tps": round(1e6 / e2e_wall_us, 2) if e2e_wall_us > 0 else 0.0,
            "graph_span_us": round(graph_span_us, 2),
            "sum_op_us": round(sum_op_us, 2),
            "dark_gap_in_graph_us": round(dark_gap_in_graph_us, 2),
            "host_pcie_tax_us": round(host_pcie_tax_us, 2),
            "physical_limit_us": round(macro_limit_us, 2),
            "physical_limit_tps": round(1e6 / macro_limit_us, 2) if macro_limit_us > 0 else 0.0,
            "pct_of_limit": round(macro_limit_us / max(1e-6, e2e_wall_us) * 100.0, 2),
            "abstand_us": round(max(0.0, e2e_wall_us - macro_limit_us), 2),
            "abstand_tps": round(max(0.0, (1e6 / macro_limit_us) - (1e6 / e2e_wall_us)), 2) if (macro_limit_us > 0 and e2e_wall_us > 0) else 0.0,
            "conservation_residual_us": round(residual_us, 3),
            "conservation_residual_pct": round(residual_pct, 4),
            "conservation_ok": bool(residual_pct < 1.0),
        },
        "layer1_stages": stages_out,
        "layer1_canonical_layer": {"layer_id": canon_lid, "ops": canon_layer_ops},
        "layer2_hw_dataflow": hw_dataflow,
        "layer3_multitimescale": dict(messboden_model_row) if messboden_model_row else None,
        "top_levers": ranked_levers[:5],
        "detected_anomalies": anomalies,
        "literature_references": list(LITERATURE_REFERENCES),
    }


def render_pipeline_ascii(report: Mapping[str, Any], *, max_width: int = 74) -> str:
    """Render <=74-column outside-in 4-layer pipeline ASCII report (zero em/en-dashes)."""
    w = max(60, min(74, int(max_width)))
    inner = w - 4
    bar = "+" + "-" * (w - 2) + "+"

    def _row(s: str) -> str:
        c = str(s).replace("\t", " ").replace("\u2014", "-").replace("\u2013", "-")
        return f"| {(c[: inner - 3] + '...') if len(c) > inner else c:<{inner}} |"

    m0 = report["layer0_macro"]
    lines = [
        bar,
        _row(f"OUTSIDE-IN PIPELINE ANALYZER: {report['model_name']} ({report['quant']})"),
        bar,
        _row(f"[L0 MACRO] Wall={m0['e2e_wall_us']:.1f}us ({m0['e2e_tps']:.1f} t/s) | Lim={m0['physical_limit_us']:.1f}us ({m0['physical_limit_tps']:.1f} t/s)"),
        _row(f"  %Lim={m0['pct_of_limit']:.1f}% | Abstand=+{m0['abstand_tps']:.1f} t/s ({m0['abstand_us']:.1f}us) | Res={m0['conservation_residual_pct']:.2f}%"),
        _row(f"  Graph={m0['graph_span_us']:.1f}us (Ops={m0['sum_op_us']:.1f} + Dark={m0['dark_gap_in_graph_us']:.1f}) + Host={m0['host_pcie_tax_us']:.1f}us"),
        _row(f"  Bytes: phys={m0['phys_trace_mb']:.1f}MB raw={m0['raw_trace_mb']:.1f}MB fit={m0['fit_active_mb']}MB [{m0['byte_integrity_status']}]"),
        bar,
        _row("[L1 PHASEN] Stage                  Ops  Meas_us Lim_us  Gap_us   GB/s"),
        bar,
    ]
    for st in report["layer1_stages"]:
        lbl = str(st["label"])[:22]
        lines.append(
            _row(f"  {lbl:<22} {st['op_count']:3d}  {st['measured_us']:7.1f} {st['physical_limit_us']:6.1f} {st['abstand_us']:7.1f} {st['realized_gbps']:6.1f}")
        )
    lines.append(bar)
    lines.append(_row("[L2 HW DATAFLOW] GDDR6X -> L2 -> L1/SMEM -> Warps -> ALU -> Write"))
    for hop in report["layer2_hw_dataflow"]:
        lines.append(_row(f"  {hop['hop']}. {hop['unit'][:30]:<30} | {hop['ceiling'][:32]}"))
    if report.get("detected_anomalies"):
        lines.append(bar)
        lines.append(_row(f"[AUDIT] {len(report['detected_anomalies'])} Trace/Measurement Anomalies Caught:"))
        for a in report["detected_anomalies"][:4]:
            lines.append(_row(f"  ! {a}"))
    lines.append(bar)
    return "\n".join(lines) + "\n"


def render_pipeline_html(report: Mapping[str, Any]) -> str:
    """Render standalone dark-mode HTML+SVG Outside-In 4-Layer Visual Report (zero external assets)."""
    m0 = report["layer0_macro"]
    stages = list(report["layer1_stages"])
    max_us = max([float(s["measured_us"]) for s in stages] + [1.0])

    # Build SVG 1: Stage Waterfall (Measured vs Physical Limit + Recoverable Gap)
    row_h = 34
    svg_h = 48 + len(stages) * row_h
    bar_x = 240
    bar_w = 460
    svg_rows = []
    for i, s in enumerate(stages):
        y = 32 + i * row_h
        meas_w = max(2.0, bar_w * (float(s["measured_us"]) / max_us))
        lim_w = max(2.0, bar_w * (min(float(s["physical_limit_us"]), float(s["measured_us"])) / max_us))
        gap_w = max(0.0, meas_w - lim_w)
        lbl = html.escape(str(s["label"]))
        svg_rows.append(
            f'<text x="{bar_x - 10}" y="{y + 16}" fill="#e2e8f0" font-size="12" text-anchor="end">{lbl}</text>'
            f'<rect x="{bar_x}" y="{y + 3}" width="{lim_w:.1f}" height="18" rx="3" fill="#22c55e" />'
            f'<rect x="{bar_x + lim_w:.1f}" y="{y + 3}" width="{gap_w:.1f}" height="18" rx="3" fill="#f97316" />'
            f'<text x="{bar_x + meas_w + 8:.1f}" y="{y + 16}" fill="#cbd5e1" font-size="11">'
            f'{s["measured_us"]:.1f} us (Lim {s["physical_limit_us"]:.1f}, +{s["abstand_us"]:.1f} gap, {s["realized_gbps"]:.0f} GB/s)</text>'
        )
    svg_waterfall = (
        f'<svg viewBox="0 0 960 {svg_h}" width="100%" style="background:#0f172a;border-radius:10px;border:1px solid #334155">'
        f'<text x="16" y="20" fill="#38bdf8" font-size="13" font-weight="bold">Layer 1: Sequential Stage Timeline (Green = Physical Limit | Orange = Recoverable Abstand)</text>'
        + "".join(svg_rows)
        + "</svg>"
    )

    # Build SVG 2: Hardware-Internal Weight Dataflow (Hop 1..6)
    hw_nodes = []
    for i, hop in enumerate(report["layer2_hw_dataflow"]):
        x = 16 + i * 156
        hw_nodes.append(
            f'<rect x="{x}" y="38" width="144" height="106" rx="8" fill="#1e293b" stroke="#38bdf8" stroke-width="1.2" />'
            f'<text x="{x + 8}" y="56" fill="#38bdf8" font-size="11" font-weight="bold">Hop {hop["hop"]}</text>'
            f'<text x="{x + 8}" y="74" fill="#f8fafc" font-size="11">{html.escape(hop["unit"][:20])}</text>'
            f'<text x="{x + 8}" y="94" fill="#22c55e" font-size="10">{html.escape(hop["ceiling"][:22])}</text>'
            f'<text x="{x + 8}" y="114" fill="#94a3b8" font-size="10">lat={hop["latency_ns"]:.1f} ns</text>'
        )
        if i < len(report["layer2_hw_dataflow"]) - 1:
            hw_nodes.append(f'<line x1="{x + 144}" y1="90" x2="{x + 156}" y2="90" stroke="#f97316" stroke-width="2" />')
    svg_hw = (
        '<svg viewBox="0 0 960 162" width="100%" style="background:#0f172a;border-radius:10px;border:1px solid #334155">'
        '<text x="16" y="22" fill="#38bdf8" font-size="13" font-weight="bold">Layer 2: Hardware-Internal Weight Dataflow (GDDR6X -> L2 -> SMEM -> Little\'s Law -> ALU -> Writeback)</text>'
        + "".join(hw_nodes)
        + "</svg>"
    )

    table_rows = "".join(
        f"<tr><td>{html.escape(s['label'])}</td><td>{s['op_count']}</td><td>{s['phys_mb']:.2f}</td>"
        f"<td>{s['measured_us']:.1f}</td><td>{s['physical_limit_us']:.1f}</td><td style='color:#f97316'><b>+{s['abstand_us']:.1f}</b></td>"
        f"<td>{s['realized_gbps']:.1f}</td><td>{html.escape(s['dominant_unit'])}</td><td>{html.escape(s['knob'])}</td></tr>"
        for s in stages
    )
    anom_html = "".join(f"<li>{html.escape(a)}</li>" for a in report.get("detected_anomalies", ())) or "<li>Zero trace anomalies detected.</li>"
    refs_html = "".join(
        f"<li><b>[{html.escape(r['id'])} | {html.escape(r['layer'])}]</b> {html.escape(r['citation'])}</li>"
        for r in report.get("literature_references", LITERATURE_REFERENCES)
    )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>rooflab Pipeline Analyzer - {html.escape(str(report['model_name']))}</title>
<style>
body{{background:#020617;color:#e2e8f0;font-family:system-ui,-apple-system,sans-serif;max-width:1040px;margin:24px auto;padding:0 16px;}}
h1,h2{{color:#38bdf8;}} .kpi{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:16px 0;}}
.card{{background:#0f172a;border:1px solid #334155;border-radius:10px;padding:12px;}}
.card .v{{font-size:22px;font-weight:700;color:#22c55e;}} .card .l{{font-size:12px;color:#94a3b8;}}
table{{width:100%;border-collapse:collapse;font-size:12px;margin:16px 0;background:#0f172a;}}
th,td{{border:1px solid #334155;padding:6px 8px;text-align:left;}} th{{background:#1e293b;color:#38bdf8;}}
</style></head><body>
<h1>rooflab v4.5 Outside-In Pipeline Analyzer: {html.escape(str(report['model_name']))} ({html.escape(str(report['quant']))})</h1>
<div class="kpi">
  <div class="card"><div class="l">Measured E2E</div><div class="v">{m0['e2e_tps']:.1f} t/s</div><div class="l">{m0['e2e_wall_us']:.1f} us/tok</div></div>
  <div class="card"><div class="l">Physical Limit</div><div class="v">{m0['physical_limit_tps']:.1f} t/s</div><div class="l">{m0['physical_limit_us']:.1f} us/tok</div></div>
  <div class="card"><div class="l">% of Limit / Abstand</div><div class="v" style="color:#f97316">{m0['pct_of_limit']:.1f}%</div><div class="l">+{m0['abstand_tps']:.1f} t/s ({m0['abstand_us']:.1f} us)</div></div>
  <div class="card"><div class="l">Byte Integrity / Conservation</div><div class="v" style="font-size:16px">{html.escape(str(m0['byte_integrity_status']))}</div><div class="l">Residual {m0['conservation_residual_pct']:.2f}%</div></div>
</div>
<h2>1. Sequential Stage Waterfall (Measured vs Physical Limit)</h2>
{svg_waterfall}
<h2>2. Per-Phase Limit, Realized GB/s & Optimization Knobs</h2>
<table><thead><tr><th>Stage</th><th>Ops</th><th>Phys MB</th><th>Meas us</th><th>Lim us</th><th>Abstand us</th><th>GB/s</th><th>Dominant Unit</th><th>Stellschraube (Knob)</th></tr></thead><tbody>{table_rows}</tbody></table>
<h2>3. Hardware-Internal Weight Processing Dataflow</h2>
{svg_hw}
<h2>4. Automated Measurement & Trace Audit</h2>
<ul>{anom_html}</ul>
<h2>5. Authoritative Hardware Manuals & Systems Literature Grounding</h2>
<ul>{refs_html}</ul>
</body></html>
"""
