#!/usr/bin/env python3
"""
Deterministic, pure-stdlib Baustein renderer for ORION_CUDA_GSTEP_PROF JSON traces.
Reads raw hardware-measured fields emitted directly by ggml-cuda.cu:
  - gpu_name, sm_count, mem_clock_mhz, bus_bits, bus_peak_gbps, measured_ro_stream_gbps
  - per-step bytes_r, bytes_w, bytes_phys, raw_us, cal_us, op_type, op_name, w_name, w_type, w_shape
Zero manual byte offsets. Full wall-time Baustein conservation (VRAM P2/P0, L2/SMEM <4MB,
Compute/FA TensorCore, 2-stream overlap, Launch+Host gaps) with |residual| / T_wall < 1.0%.

Optional matplotlib/numpy visualization (`render_png`, `render_sections_png`) is lazy-loaded
only when PNG output is requested (`pip install rooflab[viz]`).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
import sys
from typing import Any, Dict, List, Optional

from .falsification_ledger import check_known_falsifications
from .instruction_roofline import QUANT_KERNEL_SPECS, compute_tail_wave_efficiency
from .spec_control import expected_unique_experts_cc

L2_MICRO_THRESHOLD_BYTES = 4_000_000.0

_FALLBACK_HW_IM_DEFAULTS: Dict[str, float] = {
    "wire_peak_gbps": 936.1,
    "p2_clamped_gbps": 912.1,
    "l2_bw_gbps": 2950.0,
    "tc_fp16_fp32_tflops": 71.0,
    "tc_fp16_fp16_tflops": 142.0,
    "tc_int8_tops": 284.0,
}


def _require_viz() -> tuple[Any, Any, Any]:
    """Lazily import matplotlib/numpy only when PNG chart rendering is requested."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            "PNG chart rendering requires optional visualization dependencies; "
            "install them with: pip install rooflab[viz]"
        ) from exc
    return plt, Patch, np


def _hw_im_defaults(profile_id: str = "orion_rtx3090_e5_1650v4") -> Dict[str, float]:
    """Query canonical HW-IM v1.0 roofs instead of duplicating hardware constants."""
    try:
        from .hw_info_model import get_engine_roofs, get_profile

        prof = get_profile(profile_id)
        roofs = get_engine_roofs(profile_id, "dgpu0")
        eng = next(e for e in prof["engines"] if e["engine_id"] == "dgpu0")
        tops = eng["layer0_topology_isa"]["matrix_units"]["sustained_tops_by_dtype"]
        l2 = eng["layer1_onchip_memory"]["l2_private_or_engine"]
        return {
            "wire_peak_gbps": float(roofs["wire_peak_gbps"]["value"]),
            "p2_clamped_gbps": float((roofs.get("p2_clamped_wire_peak_gbps") or roofs["wire_peak_gbps"])["value"]),
            "l2_bw_gbps": float(l2["bandwidth_ro_gbps"]["value"]),
            "tc_fp16_fp32_tflops": float(tops["fp16_fp32acc"]["value"]),
            "tc_fp16_fp16_tflops": float(tops["fp16_fp16acc"]["value"]),
            "tc_int8_tops": float(tops["int8_s32acc"]["value"]),
        }
    except (ImportError, FileNotFoundError, KeyError, StopIteration):
        return dict(_FALLBACK_HW_IM_DEFAULTS)


# Five exhaustive mutually-exclusive wall-time components (Sum == 100% of T_wall):
WALL_BUCKETS = [
    ("vram_ge85",   "VRAM >=85% P2",        "#2ecc71"),
    ("vram_stall",  "VRAM-Stalled <85% P2", "#3498db"),
    ("l2_micro",    "L2/Micro <4MB",        "#f1c40f"),
    ("compute_fa",  "Compute/FA",           "#e67e22"),
    ("launch_host", "Launch+Host Gap",      "#9b59b6"),
]
WB_IDX = {k: i for i, (k, _, _) in enumerate(WALL_BUCKETS)}

# Legacy step-bandwidth color map for chronological per-step bar heights
BW_COLORS = [
    ("b0_lt15",  "<15% P2",   0.00, 0.15, "#e74c3c"),
    ("b1_15_45", "15-45% P2", 0.15, 0.45, "#e67e22"),
    ("b2_45_70", "45-70% P2", 0.45, 0.70, "#f1c40f"),
    ("b3_70_85", "70-85% P2", 0.70, 0.85, "#3498db"),
    ("b4_85_95", "85-95% P2", 0.85, 0.95, "#1abc9c"),
    ("b5_ge95",  ">=95% P2",  0.95, 1e9,  "#2ecc71"),
]

SECTIONS = [
    ("Dense FFN",          "#2ecc71"),
    ("MoE / Stage-1 FFN",  "#1abc9c"),
    ("GDN (Linear Attn)",  "#3498db"),
    ("Attn QKV / Gate",    "#5dade2"),
    ("Attn OutProj",       "#6c5ce7"),
    ("FlashAttn (+Wo)",    "#e67e22"),
    ("PLE / HC / Loop",    "#f1c40f"),
    ("MoE Router (F32)",   "#ff7675"),
    ("Norm / KV / Micro",  "#e74c3c"),
    ("LM_HEAD",            "#e84393"),
]
SEC_IDX = {name: i for i, (name, _) in enumerate(SECTIONS)}


def base_op_name(s: str) -> str:
    if not s:
        return "-"
    if s.startswith("node_") and s[5:].isdigit():
        return "node"
    parts = s.rsplit("-", 1)
    if len(parts) == 2 and parts[1].isdigit():
        return parts[0]
    return s


def fmt_shape(sh: Any) -> str:
    if not sh or sh[0] == 0:
        return "-"
    if len(sh) >= 3 and sh[2] > 1:
        return f"{sh[0]}x{sh[1]}x{sh[2]}"
    return f"{sh[0]}x{sh[1]}"


def classify_step_section(s: dict, model_name: str = "") -> int:
    op = s.get("op_type", "")
    nm = base_op_name(s.get("op_name", ""))
    wn = s.get("w_name", "")
    wt = s.get("w_type", "")
    ws = s.get("w_shape", [])
    mb = float(s.get("bytes_phys", s.get("bytes_r", 0) + s.get("bytes_w", 0))) / 1e6

    if s.get("is_colbound") or "ARGMAX" in op or "result_output" in nm or (ws and len(ws) >= 2 and ws[1] >= 100000):
        return SEC_IDX["LM_HEAD"]
    if "GATED_DELTA_NET" in op or "SSM" in op:
        return SEC_IDX["GDN (Linear Attn)"]
    if "FLASH_ATTN" in op:
        return SEC_IDX["FlashAttn (+Wo)"]
    if "ffn_gate_inp" in wn or "moe_logits" in nm or "moe_weights" in nm:
        return SEC_IDX["MoE Router (F32)"]
    if "MedGemma-2-26B" in model_name and op in ("FUSED:MUL_MAT->MUL", "FUSED:RMS_NORM->MUL") and mb > 20.0:
        return SEC_IDX["MoE / Stage-1 FFN"]
    if "MUL_MAT_ID" in op or "exps" in wn or ("UNARY->ADD" in op and wt == "nvfp4") or "ffn_moe" in nm or "ffn_shexp" in nm:
        return SEC_IDX["MoE / Stage-1 FFN"]
    if "hc_" in wn or "hc_" in nm or "HC_" in op or "DSV4_HC" in op or "ple" in wn or "ple" in nm or "inp_gate" in wn or ".proj." in wn or "loop" in wn or "res_bank" in wn or "ctrl" in wn:
        return SEC_IDX["PLE / HC / Loop"]
    if "Qwen4" in model_name and op == "FUSED:UNARY->MUL" and int(s.get("n_fused", 1)) == 5 and not wn:
        return SEC_IDX["PLE / HC / Loop"]
    if "attn_qgr" in wn or "attn_q" in wn or "attn_k" in wn or "attn_v" in wn or "attn_gate" in wn or "qkv" in wn or nm in ("Qcur", "Kcur", "Vcur"):
        return SEC_IDX["Attn QKV / Gate"]
    if "attn_output" in wn or "attn_out" in wn or "ssm_out" in wn or "linear_attn_out" in nm or nm == "attn_residual":
        return SEC_IDX["Attn OutProj"]
    if "ffn_" in wn or "ffn_" in nm or "geglu" in nm or "swiglu" in nm:
        return SEC_IDX["Dense FFN"]
    if "MUL_MAT" in op and mb >= 0.5:
        if "attn_rel" in wn or "sink" in wn or "indexer" in nm:
            return SEC_IDX["Attn QKV / Gate"]
        return SEC_IDX["Dense FFN"]
    return SEC_IDX["Norm / KV / Micro"]


def short_step_label(s: dict, model_name: str = "") -> str:
    op = s.get("op_type", "")
    nm = base_op_name(s.get("op_name", ""))
    wn = s.get("w_name", "")
    mb = float(s.get("bytes_phys", 0)) / 1e6
    if s.get("is_colbound") or "ARGMAX" in op:
        return "LM_HEAD"
    if "GATED_DELTA_NET" in op:
        return "GDN"
    if "FLASH_ATTN" in op:
        return "FA+Wo" if ("ADD" in op or "attn_output" in wn) else "FA"
    if "ffn_gate_inp" in wn or "moe_logits" in nm or "moe_weights" in nm:
        return "Router"
    if "MedGemma-2-26B" in model_name and op in ("FUSED:MUL_MAT->MUL", "FUSED:RMS_NORM->MUL") and mb > 20.0:
        return "Stage1\n(Wo+MoE+FFN)"
    if "ffn_gate_up_exps" in wn or ("UNARY->ADD" in op and s.get("w_type") == "nvfp4"):
        return "MoE\nGU+DN"
    if "ffn_up_exps" in wn or "ffn_shexp" in nm or "MUL_MAT_ID->GLU" in op:
        return "MoE_GU"
    if "ffn_down_exps" in wn or "MUL_MAT_ID->ADD" in op:
        return "MoE_DN"
    if "hc_attn_down" in wn or "hc_ffn_down" in wn:
        return "HC_dn"
    if "hc_attn_up" in wn or "hc_ffn_up" in wn or "HC_PRE" in op:
        return "HC_up"
    if "ple_key" in wn:
        return "PLE_K"
    if "ple_value" in wn:
        return "PLE_V"
    if "inp_gate" in wn:
        return "PLE_g"
    if ".proj." in wn:
        return "PLE_p"
    if "attn_qgr" in wn:
        return "QGRKV"
    if "attn_gate" in wn:
        return "A_Gate"
    if "attn_q" in wn or nm in ("Qcur", "Kcur", "Vcur"):
        return "QKV"
    if "attn_rel" in wn:
        return "RelPos"
    if "attn_output" in wn or "ssm_out" in wn or "linear_attn_out" in nm or nm == "attn_residual":
        return "OutProj"
    if "ffn_up" in wn or "geglu" in nm or "swiglu" in nm:
        return "FFN_GU"
    if "ffn_down" in wn or nm == "ffn_out":
        return "FFN_DN"
    if "SET_ROWS" in op:
        return "KV"
    if "RMS_NORM" in op:
        return "Norm"
    if "HC_POST" in op or "UNARY->MUL" in op:
        return "HC"
    return "Op"


def bw_color_index(gbps: float, bus_ref_gbps: float) -> int:
    frac = (gbps / bus_ref_gbps) if bus_ref_gbps > 0 else 0.0
    for idx, (_, _, lo, hi, _) in enumerate(BW_COLORS):
        if lo <= frac < hi:
            return idx
    return len(BW_COLORS) - 1


def _estimate_step_flops(s: dict, batch_b: int) -> float:
    op = s.get("op_type", "")
    ws = s.get("w_shape", [])
    if not ws or len(ws) < 2 or ws[0] <= 0 or ws[1] <= 0:
        return 0.0
    b = max(1, int(batch_b))
    ne0, ne1 = int(ws[0]), int(ws[1])
    ne2 = int(ws[2]) if len(ws) >= 3 and int(ws[2]) > 0 else 1
    if "MUL_MAT_ID" in op:
        # Weight tensor ne2 holds total expert count; active expert FLOPs scale with active bytes
        return 0.0
    if "MUL_MAT" in op:
        return 2.0 * float(ne0) * float(ne1) * float(ne2) * float(b)
    return 0.0


def _resolve_clocks_and_ceilings(
    raw: dict,
    entry: dict,
    *,
    p0_mem_mhz_override: float = 0.0,
    l2_bw_gbps: float = 0.0,
    tc_fp16_fp32_tflops: float = 0.0,
    tc_fp16_fp16_tflops: float = 0.0,
    tc_int8_tops: float = 0.0,
) -> Dict[str, Any]:
    hw_def = _hw_im_defaults()
    l2_def = l2_bw_gbps if l2_bw_gbps > 0.0 else hw_def["l2_bw_gbps"]
    tc32_def = tc_fp16_fp32_tflops if tc_fp16_fp32_tflops > 0.0 else hw_def["tc_fp16_fp32_tflops"]
    tc16_def = tc_fp16_fp16_tflops if tc_fp16_fp16_tflops > 0.0 else hw_def["tc_fp16_fp16_tflops"]
    tc8_def = tc_int8_tops if tc_int8_tops > 0.0 else hw_def["tc_int8_tops"]

    bus_bits = int(raw.get("bus_bits", entry.get("bus_bits", 384)))
    ro_gbps = float(raw.get("measured_ro_stream_gbps", 0.0))
    mem_mhz = float(raw.get("mem_clock_mhz", 0.0))
    bus_p2_gbps = float(raw.get("bus_peak_gbps", 0.0))
    if bus_p2_gbps <= 0.0 and mem_mhz > 0.0 and bus_bits > 0:
        bus_p2_gbps = 2.0 * mem_mhz * 1e6 * (bus_bits / 8.0) * 1e-9

    live_mem_mhz = float(entry.get("live_mem_mhz", raw.get("live_mem_mhz", mem_mhz)))
    max_mem_mhz = float(entry.get("max_mem_mhz", raw.get("max_mem_mhz", mem_mhz)))
    supported_clocks = [
        float(c)
        for c in (raw.get("supported_mem_clocks_mhz") or entry.get("supported_mem_clocks_mhz") or [])
        if float(c) > 0.0
    ]
    if p0_mem_mhz_override > 0.0:
        p0_mem_mhz = float(p0_mem_mhz_override)
    elif float(entry.get("p0_mem_mhz", 0.0)) > 0.0:
        p0_mem_mhz = float(entry["p0_mem_mhz"])
    elif supported_clocks:
        p0_mem_mhz = max(supported_clocks)
    elif max_mem_mhz > mem_mhz + 1.0:
        p0_mem_mhz = max_mem_mhz
    elif mem_mhz > 0.0 or max_mem_mhz > 0.0:
        p0_mem_mhz = max(mem_mhz, max_mem_mhz)
    elif "RTX 3090" in str(raw.get("gpu_name", "")) and bus_bits == 384:
        p0_mem_mhz = round(hw_def["wire_peak_gbps"] * 1e9 / (2.0 * 1e6 * (bus_bits / 8.0)), 1)
    else:
        p0_mem_mhz = 0.0

    p0_peak_gbps = (
        2.0 * p0_mem_mhz * 1e6 * (bus_bits / 8.0) * 1e-9
        if (p0_mem_mhz > 0.0 and bus_bits > 0)
        else bus_p2_gbps
    )
    live_wire_gbps = (
        2.0 * live_mem_mhz * 1e6 * (bus_bits / 8.0) * 1e-9
        if (live_mem_mhz > 0.0 and bus_bits > 0)
        else bus_p2_gbps
    )
    p2_clamp_flagged = (live_mem_mhz > 0.0 and p0_mem_mhz > live_mem_mhz + 1.0) or (
        mem_mhz > 0.0 and p0_mem_mhz > mem_mhz + 1.0
    )

    return {
        "bus_bits": bus_bits,
        "mem_mhz": mem_mhz,
        "live_mem_mhz": live_mem_mhz,
        "max_mem_mhz": max_mem_mhz,
        "p0_mem_mhz": p0_mem_mhz,
        "bus_p2_gbps": bus_p2_gbps,
        "live_wire_gbps": live_wire_gbps,
        "p0_peak_gbps": p0_peak_gbps,
        "ro_gbps": ro_gbps,
        "hw_im_p2_clamped_gbps": hw_def["p2_clamped_gbps"],
        "hw_im_wire_peak_gbps": hw_def["wire_peak_gbps"],
        "l2_bw_gbps": float(entry.get("l2_bw_gbps", l2_def)),
        "tc_fp16_fp32_tflops": float(entry.get("tc_fp16_fp32_tflops", tc32_def)),
        "tc_fp16_fp16_tflops": float(entry.get("tc_fp16_fp16_tflops", tc16_def)),
        "tc_int8_tops": float(entry.get("tc_int8_tops", tc8_def)),
        "p2_clamp_flagged": bool(p2_clamp_flagged),
    }


def load_model_data(
    entry: dict,
    *,
    p0_mem_mhz: float = 0.0,
    l2_bw_gbps: float = 0.0,
    tc_fp16_fp32_tflops: float = 0.0,
    tc_fp16_fp16_tflops: float = 0.0,
    tc_int8_tops: float = 0.0,
) -> dict:
    with open(entry["gstep_json"], encoding="utf-8") as f:
        raw = json.load(f)
    clk = _resolve_clocks_and_ceilings(
        raw,
        entry,
        p0_mem_mhz_override=p0_mem_mhz,
        l2_bw_gbps=l2_bw_gbps,
        tc_fp16_fp32_tflops=tc_fp16_fp32_tflops,
        tc_fp16_fp16_tflops=tc_fp16_fp16_tflops,
        tc_int8_tops=tc_int8_tops,
    )

    bus_p2 = clk["bus_p2_gbps"]
    bus_p0 = clk["p0_peak_gbps"]
    ro_gbps = clk["ro_gbps"]
    l2_bw = clk["l2_bw_gbps"]
    tc_cap_flops_per_us = clk["tc_fp16_fp32_tflops"] * 1e6

    batch_b = max(1, int(entry.get("batch_B", raw.get("batch_B", 1)) or 1))
    tot_cal_us = float(raw.get("tot_cal_us", 0.0))
    wall_span_us = float(raw.get("wall_span_us", tot_cal_us))
    steps = raw.get("steps", [])
    sum_cal_us = float(raw.get("sum_cal_us", sum(float(s.get("cal_us", 0.0)) for s in steps)))
    if sum_cal_us <= 0.0:
        sum_cal_us = sum(float(s.get("cal_us", 0.0)) for s in steps)
    if tot_cal_us <= 0.0:
        tot_cal_us = sum_cal_us

    # Determine actual wall time for ONE execution of this captured CUDA Graph
    live_tps = float(entry.get("live_greedy_tps", 0.0))
    live_step_wall_us = float(entry.get("live_step_wall_us", 0.0))
    exp_tau = float(entry.get("expected_accepted_tokens", 0.0))
    draft_step_us = float(entry.get("draft_step_us", 0.0))
    if live_step_wall_us > 0.0:
        step_wall_us = live_step_wall_us
    elif batch_b > 1 and live_tps > 0.0 and exp_tau > 0.0:
        step_wall_us = max(tot_cal_us, exp_tau * (1e6 / live_tps) - draft_step_us)
    elif batch_b > 1 and live_tps > 0.0 and (1e6 / live_tps) >= tot_cal_us * 0.90:
        step_wall_us = 1e6 / live_tps
    elif batch_b <= 1 and live_tps > 0.0:
        step_wall_us = 1e6 / live_tps
    else:
        step_wall_us = tot_cal_us

    # Multi-stream concurrency inside the CUDA Graph (sum_cal_us > tot_cal_us)
    stream_overlap_us = max(0.0, sum_cal_us - tot_cal_us)
    scale_ovl = (tot_cal_us / sum_cal_us) if (sum_cal_us > tot_cal_us + 1e-6) else 1.0
    intra_launch_gap_us = max(0.0, tot_cal_us - sum_cal_us)

    # Host / PCIe / dispatch gap strictly against graph wall span (never negative bogus %).
    # If an explicit measured_host_gap_us is provided, preserve a true non-tautological residual;
    # otherwise flag when positive wall deltas are absorbed into host_gap_us.
    raw_host_delta_us = step_wall_us - tot_cal_us
    measured_host_gap = entry.get("measured_host_gap_us")
    if measured_host_gap is not None:
        host_gap_us = max(0.0, float(measured_host_gap))
        launch_host_total_us = intra_launch_gap_us + host_gap_us
        graph_residual_us = raw_host_delta_us - host_gap_us
        host_gap_is_unattributed_residual = False
    else:
        host_gap_us = max(0.0, raw_host_delta_us)
        launch_host_total_us = intra_launch_gap_us + host_gap_us
        graph_residual_us = min(0.0, raw_host_delta_us)  # only nonzero if external live_step < tot_cal_us
        host_gap_is_unattributed_residual = bool(raw_host_delta_us > 0.0)

    t_cur = 0.0
    enriched: List[Dict[str, Any]] = []
    wb_us = [0.0] * len(WALL_BUCKETS)
    wb_mb = [0.0] * len(WALL_BUCKETS)
    wb_cnt = [0] * len(WALL_BUCKETS)
    s_us = [0.0] * len(SECTIONS)
    s_mb = [0.0] * len(SECTIONS)
    s_cnt = [0] * len(SECTIONS)

    t_floor_p2_sum = 0.0
    t_floor_p0_sum = 0.0
    t_floor_l2_sum = 0.0
    t_clock_clamp_sum = 0.0
    t_tail_stall_sum = 0.0
    t_l2_tax_sum = 0.0
    t_compute_fa_gap_sum = 0.0
    total_flops = 0.0

    for s in steps:
        cus = float(s.get("cal_us", 0.0))
        br_val = float(s.get("bytes_r", 0))
        bw_val = float(s.get("bytes_w", 0))
        log_b = br_val + bw_val
        phys_b = float(s.get("bytes_phys", log_b))
        op_type = s.get("op_type", "")
        if "SET_ROWS" in op_type and bw_val > 16.0 * max(1.0, br_val):
            # Strided view SET_ROWS (e.g. cache_ple_r_l1) inflates nrows*nb[1]; bound to actual row payload
            phys_b = 2.0 * br_val
        phys_mb = phys_b / 1e6
        log_mb = log_b / 1e6
        # When batch_B > 1 on MoE MUL_MAT_ID, ggml-cuda.cu sums non-deduped active*B slots;
        # use rooflab.spec_control.expected_unique_experts_cc for L2-deduped wire DRAM bytes.
        ws = s.get("w_shape", [])
        wire_mb = phys_mb
        if batch_b > 1 and "MUL_MAT_ID" in op_type and len(ws) >= 3 and int(ws[2]) > 8 and cus > 0.05:
            n_exp = int(ws[2])
            k_act = 8 if n_exp >= 128 else 4
            u_eff = expected_unique_experts_cc(n_exp, k_act, batch_b, gamma=0.31)
            naive = float(min(n_exp, k_act * batch_b))
            if naive > 0:
                wire_mb = phys_mb * (u_eff / naive)

        wire_gbps = (wire_mb / (cus / 1e3)) if cus > 0.05 else 0.0
        log_gbps = (log_mb / (cus / 1e3)) if cus > 0.05 else 0.0

        flops = _estimate_step_flops(s, batch_b)
        total_flops += flops
        t_comp_us = (flops / tc_cap_flops_per_us) if flops > 0.0 else 0.0
        t_vram_p2 = max((wire_mb / (bus_p2 / 1e3)) if bus_p2 > 0 else 0.0, t_comp_us)
        t_vram_p0 = max((wire_mb / (bus_p0 / 1e3)) if bus_p0 > 0 else 0.0, t_comp_us)
        t_l2 = (wire_mb / (l2_bw / 1e3)) if l2_bw > 0 else 0.0

        is_fa = "FLASH_ATTN" in op_type
        wt_str = str(s.get("w_type", "") or "").strip()
        ws_val = s.get("w_shape", [])
        wn_str = str(s.get("w_name", "") or "").strip()
        has_cold_weight = bool(
            wt_str
            and wt_str != "-"
            and isinstance(ws_val, (list, tuple))
            and len(ws_val) >= 2
            and int(ws_val[0] or 0) > 0
            and int(ws_val[1] or 0) > 0
            and ("MUL_MAT" in op_type or wn_str)
        )
        is_l2_micro = (not is_fa) and (not has_cold_weight) and ((wire_mb * 1e6) < L2_MICRO_THRESHOLD_BYTES)

        if is_fa:
            comp_kind = "compute_fa"
            t_step_p2 = t_vram_p2
            t_step_p0 = t_vram_p0
            gap_p2 = max(0.0, cus - t_step_p2)
            t_compute_fa_gap_sum += gap_p2 * scale_ovl
        elif is_l2_micro:
            comp_kind = "l2_micro"
            t_step_p2 = t_l2
            t_step_p0 = t_l2
            gap_p2 = max(0.0, cus - t_l2)
            t_floor_l2_sum += min(cus, t_l2) * scale_ovl
            t_l2_tax_sum += max(0.0, cus - t_l2) * scale_ovl
        else:
            if bus_p0 > 0 and cus > 1.0 and not (batch_b > 1 and "MUL_MAT_ID" in op_type):
                assert wire_gbps <= bus_p0 * 1.02, (
                    f"VRAM step {op_type} ({s.get('op_name')}) wire_gbps={wire_gbps:.1f} > P0*1.02 ({bus_p0*1.02:.1f})"
                )
            comp_kind = "vram_ge85" if (bus_p2 > 0 and wire_gbps >= 0.85 * bus_p2) else "vram_stall"
            t_step_p2 = t_vram_p2
            t_step_p0 = t_vram_p0
            gap_p2 = max(0.0, cus - t_step_p2)
            t_tail_stall_sum += gap_p2 * scale_ovl

        t_floor_p2_sum += min(cus, t_step_p2) * scale_ovl
        t_floor_p0_sum += min(cus, t_step_p0) * scale_ovl
        t_clock_clamp_sum += max(0.0, min(cus, t_step_p2) - min(cus, t_step_p0)) * scale_ovl

        wbi = WB_IDX[comp_kind]
        wb_us[wbi] += cus * scale_ovl
        wb_mb[wbi] += wire_mb
        wb_cnt[wbi] += 1

        si = classify_step_section(s, entry["name"])
        s_us[si] += cus * scale_ovl
        s_mb[si] += wire_mb
        s_cnt[si] += 1

        e = dict(s)
        e["t0"] = t_cur
        e["t1"] = t_cur + cus
        e["phys_mb"] = wire_mb
        e["logical_mb"] = phys_mb
        e["dedup_mb"] = wire_mb
        e["log_mb"] = log_mb
        e["phys_gbps"] = wire_gbps
        e["log_gbps"] = log_gbps
        e["pct_p2"] = (wire_gbps / bus_p2 * 100.0) if bus_p2 > 0 else 0.0
        e["pct_p0"] = (wire_gbps / bus_p0 * 100.0) if bus_p0 > 0 else 0.0
        e["pct_ro"] = (wire_gbps / ro_gbps * 100.0) if ro_gbps > 0 else 0.0
        e["t_floor_p2_us"] = t_step_p2
        e["t_floor_p0_us"] = t_step_p0
        e["t_l2_us"] = t_l2
        e["gap_p2_us"] = gap_p2
        e["gap_p0_us"] = max(0.0, cus - t_step_p0)
        e["comp_kind"] = comp_kind
        e["is_l2_micro"] = is_l2_micro
        e["bw_color"] = bw_color_index(wire_gbps, bus_p2)
        e["section"] = si
        e["short_lbl"] = short_step_label(s, entry["name"])
        enriched.append(e)
        t_cur += cus

    wb_us[WB_IDX["launch_host"]] = launch_host_total_us
    wb_cnt[WB_IDX["launch_host"]] = 1 if launch_host_total_us > 0.0 else 0

    tot_logical_mb = sum(e["logical_mb"] for e in enriched)
    tot_phys_mb = sum(e["phys_mb"] for e in enriched)
    tot_dedup_mb = tot_phys_mb
    tot_log_mb = sum(e["log_mb"] for e in enriched)
    eff_bw_wall_gbps = (tot_phys_mb * 1e3 / step_wall_us) if step_wall_us > 0 else 0.0
    eff_bw_wall_logical_gbps = (tot_logical_mb * 1e3 / step_wall_us) if step_wall_us > 0 else 0.0
    eff_bw_wall_pct_p2 = (eff_bw_wall_gbps / bus_p2 * 100.0) if bus_p2 > 0 else 0.0
    eff_bw_wall_pct_p0 = (eff_bw_wall_gbps / bus_p0 * 100.0) if bus_p0 > 0 else 0.0
    eff_bw_wall_pct_ro = (eff_bw_wall_gbps / ro_gbps * 100.0) if ro_gbps > 0 else 0.0

    # Conservation sum: T_step_floor_P0 + T_clock_clamp + T_tail_stall + T_l2_tax + T_fa_gap + T_launch_host + residual == step_wall_us
    conserved_sum_us = (
        t_floor_p0_sum
        + t_clock_clamp_sum
        + t_tail_stall_sum
        + t_l2_tax_sum
        + t_compute_fa_gap_sum
        + launch_host_total_us
    )
    residual_us = step_wall_us - conserved_sum_us
    residual_pct = 100.0 * abs(residual_us) / max(1e-6, step_wall_us)

    # Group strictly by identical (op_type, base_op_name, w_type, shape)
    classes: Dict[tuple, Dict[str, Any]] = defaultdict(
        lambda: {
            "n": 0, "cus": 0.0, "phys_mb": 0.0, "logical_mb": 0.0, "log_mb": 0.0,
            "gap_p2": 0.0, "gap_p0": 0.0, "floor_p2": 0.0, "floor_p0": 0.0,
            "is_cb": 0, "max_nf": 1, "is_l2_micro": True, "comp_kind": "l2_micro",
        }
    )
    for e in enriched:
        k = (e["op_type"], base_op_name(e["op_name"]), e["w_type"], fmt_shape(e.get("w_shape", [])))
        c = classes[k]
        c["n"] += 1
        c["cus"] += e["cal_us"]
        c["phys_mb"] += e["phys_mb"]
        c["logical_mb"] += e["logical_mb"]
        c["log_mb"] += e["log_mb"]
        c["gap_p2"] += e["gap_p2_us"]
        c["gap_p0"] += e["gap_p0_us"]
        c["floor_p2"] += e["t_floor_p2_us"]
        c["floor_p0"] += e["t_floor_p0_us"]
        c["is_cb"] = max(c["is_cb"], int(e.get("is_colbound", 0)))
        c["max_nf"] = max(c["max_nf"], int(e.get("n_fused", 1)))
        c["is_l2_micro"] = c["is_l2_micro"] and e["is_l2_micro"]
        c["comp_kind"] = e["comp_kind"]

    return {
        "name": entry["name"],
        "batch_B": batch_b,
        "raw": raw,
        "gpu_name": raw.get("gpu_name", "GPU"),
        "clocks": clk,
        "mem_mhz": clk["mem_mhz"],
        "bus_gbps": bus_p2,
        "p0_gbps": bus_p0,
        "ro_gbps": ro_gbps,
        "live_tps": live_tps,
        "live_while_tps": float(entry.get("live_greedy_while_tps", live_tps)),
        "live_mfg_tps": float(entry.get("live_mfg_while_tps", live_tps)),
        "mfg_name": entry.get("mfg_name", ""),
        "live_wall_us": step_wall_us,
        "wall_span_us": wall_span_us,
        "tot_cal_us": tot_cal_us,
        "sum_cal_us": sum_cal_us,
        "stream_overlap_us": stream_overlap_us,
        "intra_launch_gap_us": intra_launch_gap_us,
        "raw_host_delta_us": raw_host_delta_us,
        "host_gap_us": host_gap_us,
        "host_gap_is_unattributed_residual": host_gap_is_unattributed_residual,
        "launch_host_total_us": launch_host_total_us,
        "graph_residual_us": graph_residual_us,
        "tot_log_mb": tot_log_mb,
        "tot_phys_mb": tot_phys_mb,
        "tot_logical_mb": tot_logical_mb,
        "tot_dedup_mb": tot_dedup_mb,
        "env_disclosure": str(entry.get("env_disclosure", "")),
        "eff_bw_wall_gbps": eff_bw_wall_gbps,
        "eff_bw_wall_logical_gbps": eff_bw_wall_logical_gbps,
        "eff_bw_wall_pct_p2": eff_bw_wall_pct_p2,
        "eff_bw_wall_pct_p0": eff_bw_wall_pct_p0,
        "eff_bw_wall_pct_ro": eff_bw_wall_pct_ro,
        "t_floor_p2_us": t_floor_p2_sum,
        "t_floor_p0_us": t_floor_p0_sum,
        "t_floor_l2_us": t_floor_l2_sum,
        "t_clock_clamp_us": t_clock_clamp_sum,
        "t_tail_stall_us": t_tail_stall_sum,
        "t_l2_tax_us": t_l2_tax_sum,
        "t_compute_fa_gap_us": t_compute_fa_gap_sum,
        "tot_gap_p2_us": max(0.0, step_wall_us - t_floor_p2_sum),
        "tot_gap_p0_us": max(0.0, step_wall_us - t_floor_p0_sum),
        "residual_us": residual_us,
        "residual_pct": residual_pct,
        "total_gflops_est": total_flops * 1e-9,
        "wb_us": wb_us,
        "wb_mb": wb_mb,
        "wb_cnt": wb_cnt,
        "s_us": s_us,
        "s_mb": s_mb,
        "s_cnt": s_cnt,
        "steps": enriched,
        "classes": classes,
        "fit_mb": float(entry.get("fit_active_mb", 0.0)),
    }


def _load_vlm_xray(path: str | None) -> Optional[dict]:
    if not path or not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_summary_dict(models: List[dict], vlm_xray: Optional[dict] = None) -> dict:
    # Unfiltered ranked step-class gaps across all models against P2 & P0
    ranked_gaps = []
    for m in models:
        w = max(1e-6, m["live_wall_us"])
        p2 = m["bus_gbps"]
        p0 = m["p0_gbps"]
        for k, c in m["classes"].items():
            # Rank all material gaps >= 15 us against P0 ceiling
            if c["gap_p0"] >= 15.0:
                gbps = (c["phys_mb"] / (c["cus"] / 1e3)) if c["cus"] > 0.05 else 0.0
                tw_eff = None
                split_k_rec = None
                q_up = str(k[2]).upper()
                if "MUL_MAT" in k[0] and "MUL_MAT_ID" not in k[0] and "x" in k[3] and q_up in QUANT_KERNEL_SPECS:
                    try:
                        dims = [int(x) for x in k[3].split("x")]
                        if len(dims) >= 2 and dims[0] > 0 and dims[1] > 0:
                            tw = compute_tail_wave_efficiency("sm_86", q_up, dims[1], dims[0], max(1, int(m["batch_B"])))
                            tw_eff = round(tw.wave_eff_lt, 4)
                            split_k_rec = bool(tw.split_k_recommended)
                    except Exception:
                        pass
                prop_text = f"{m['name']} {k[0]} {k[1]} {k[2]} sm_86"
                fals_hits = check_known_falsifications(proposal_text=prop_text).get("matches", [])
                ranked_gaps.append({
                    "model": m["name"],
                    "batch_B": m["batch_B"],
                    "op_type": k[0],
                    "op_name": k[1],
                    "quant": k[2],
                    "shape": k[3],
                    "component": c["comp_kind"],
                    "is_l2_micro": c["is_l2_micro"],
                    "calls": c["n"],
                    "phys_mb_per_step": round(c["phys_mb"], 3),
                    "logical_mb_per_step": round(c["logical_mb"], 3),
                    "time_us": round(c["cus"], 2),
                    "pct_wall": round(100.0 * c["cus"] / w, 2),
                    "step_gbps": round(gbps, 1),
                    "pct_p2": round(100.0 * gbps / p2, 1) if p2 > 0 else 0.0,
                    "pct_p0": round(100.0 * gbps / p0, 1) if p0 > 0 else 0.0,
                    "gap_p2_us": round(c["gap_p2"], 2),
                    "gap_p0_us": round(c["gap_p0"], 2),
                    "gap_p2_pct_wall": round(100.0 * c["gap_p2"] / w, 2),
                    "gap_p0_pct_wall": round(100.0 * c["gap_p0"] / w, 2),
                    "reg_fuse_ceiling_us": round(c["cus"], 2) if c["is_l2_micro"] else None,
                    "wave_eff_lt": tw_eff,
                    "split_k_recommended": split_k_rec,
                    "falsification_hits": [h["id"] for h in fals_hits],
                })
    # Also include host/launch gap per model as a ranked structural gap candidate
    for m in models:
        w = max(1e-6, m["live_wall_us"])
        if m["launch_host_total_us"] >= 15.0:
            ranked_gaps.append({
                "model": m["name"],
                "batch_B": m["batch_B"],
                "op_type": "LAUNCH_HOST_SYNC",
                "op_name": "graph_launch_and_host_sync",
                "quant": "-",
                "shape": "-",
                "component": "launch_host",
                "is_l2_micro": False,
                "calls": 1,
                "phys_mb_per_step": 0.0,
                "time_us": round(m["launch_host_total_us"], 2),
                "pct_wall": round(100.0 * m["launch_host_total_us"] / w, 2),
                "step_gbps": 0.0,
                "pct_p2": 0.0,
                "pct_p0": 0.0,
                "gap_p2_us": round(m["launch_host_total_us"], 2),
                "gap_p0_us": round(m["launch_host_total_us"], 2),
                "gap_p2_pct_wall": round(100.0 * m["launch_host_total_us"] / w, 2),
                "gap_p0_pct_wall": round(100.0 * m["launch_host_total_us"] / w, 2),
                "reg_fuse_ceiling_us": None,
                "wave_eff_lt": None,
                "split_k_recommended": None,
                "falsification_hits": [],
            })
    ranked_gaps.sort(key=lambda r: -r["gap_p0_pct_wall"])

    summary_models = []
    for m in models:
        w = max(1e-6, m["live_wall_us"])
        summary_models.append({
            "name": m["name"],
            "batch_B": m["batch_B"],
            "live_greedy_tps": round(m["live_tps"], 2),
            "step_wall_us": round(m["live_wall_us"], 2),
            "tot_cal_us": round(m["tot_cal_us"], 2),
            "sum_cal_us": round(m["sum_cal_us"], 2),
            "stream_overlap_us": round(m["stream_overlap_us"], 2),
            "tot_phys_mb": round(m["tot_phys_mb"], 2),
            "tot_logical_mb": round(m["tot_logical_mb"], 2),
            "tot_dedup_mb": round(m["tot_dedup_mb"], 2),
            "env_disclosure": m.get("env_disclosure", ""),
            "eff_bw_wall_gbps": round(m["eff_bw_wall_gbps"], 2),
            "eff_bw_wall_logical_gbps": round(m["eff_bw_wall_logical_gbps"], 2),
            "eff_bw_wall_pct_p2": round(m["eff_bw_wall_pct_p2"], 2),
            "eff_bw_wall_pct_p0": round(m["eff_bw_wall_pct_p0"], 2),
            "eff_bw_wall_pct_ro_info": round(m["eff_bw_wall_pct_ro"], 2),
            "clocks": m["clocks"],
            "wall_buckets_us": {WALL_BUCKETS[i][0]: round(m["wb_us"][i], 2) for i in range(len(WALL_BUCKETS))},
            "wall_buckets_pct": {WALL_BUCKETS[i][0]: round(100.0 * m["wb_us"][i] / w, 2) for i in range(len(WALL_BUCKETS))},
            "conservation": {
                "t_floor_p0_us": round(m["t_floor_p0_us"], 2),
                "t_floor_p2_us": round(m["t_floor_p2_us"], 2),
                "t_clock_clamp_us": round(m["t_clock_clamp_us"], 2),
                "t_tail_stall_us": round(m["t_tail_stall_us"], 2),
                "t_l2_tax_us": round(m["t_l2_tax_us"], 2),
                "t_compute_fa_gap_us": round(m["t_compute_fa_gap_us"], 2),
                "t_launch_host_us": round(m["launch_host_total_us"], 2),
                "t_stream_overlap_us": round(m["stream_overlap_us"], 2),
                "residual_us": round(m["residual_us"], 2),
                "residual_pct": round(m["residual_pct"], 4),
            },
        })
    return {
        "schema": "orion_baustein_step_audit_v2",
        "models": summary_models,
        "ranked_gaps_unfiltered": ranked_gaps,
        "vlm_xray_ingested": bool(vlm_xray is not None),
        "vlm_xray_summary": _summarize_vlm_xray(vlm_xray, models[0]["clocks"]) if vlm_xray else None,
    }


def _summarize_vlm_xray(vlm_xray: dict, clk: dict) -> dict:
    e2e = vlm_xray.get("e2e_conservation", {})
    prof = vlm_xray.get("op_profile_eager_vision_and_prefill", {})
    tc_cap = clk["tc_fp16_fp32_tflops"]
    tc_unl = clk["tc_fp16_fp16_tflops"]
    pages = {}
    for pname in ("bench", "multilingual", "handwritten"):
        p = prof.get(pname, {})
        vit = p.get("vit_encoder", {})
        pre = p.get("llm_prefill_all_chunks", {})
        c_dd = e2e.get(f"ddtree_{pname}", {})
        pages[pname] = {
            "prompt_tokens": c_dd.get("prompt_tokens"),
            "pred_tokens": c_dd.get("pred_tokens"),
            "total_client_ms": c_dd.get("T_total_client_ms"),
            "cpu_img_tok_ms": c_dd.get("T_cpu_img_decode_resize_tok_plus_first_sse_ms"),
            "vit_clean_ms": c_dd.get("T_vit_clean_srv_ms"),
            "prefill_clean_ms": c_dd.get("T_llm_prefill_clean_srv_ms"),
            "decode_ms": c_dd.get("T_decode_srv_ms"),
            "vit_top_classes": vit.get("by_class", [])[:4],
            "prefill_top_classes": pre.get("by_class", [])[:4],
        }
    return {
        "tc_fp16_fp32_capped_tflops": tc_cap,
        "tc_fp16_fp16_unlocked_tflops": tc_unl,
        "tc_int8_tops": clk["tc_int8_tops"],
        "pages": pages,
        "np4_concurrent": vlm_xray.get("np4_concurrent_timeline", {}),
    }


def render_markdown_text(models: List[dict], vlm_xray: Optional[dict] = None) -> str:
    """Render deterministic Baustein Markdown text using only the Python stdlib."""
    c0 = models[0]["clocks"]
    gpu_ref = models[0]["gpu_name"]

    lines: List[str] = []
    lines.append("# Orion Baustein Per-Step Conservation Report (100% Machine-Generated)")
    lines.append("")
    clamp_note = "P2 CLOCK CLAMP ACTIVE" if c0["p2_clamp_flagged"] else "No P2 clamp"
    lines.append(
        f"- **Hardware Ceilings (Baustein):** `{gpu_ref}`, `bus_bits = {c0['bus_bits']}`, "
        f"Configured `bus_peak_gbps = {c0['bus_p2_gbps']:.1f} GB/s` (`{c0['mem_mhz']:.0f} MHz`; `% P2` denominator), "
        f"Live NVML under load = `{c0['live_wire_gbps']:.1f} GB/s` (`{c0['live_mem_mhz']:.0f} MHz`), "
        f"P0 Peak = `{c0['p0_peak_gbps']:.1f} GB/s` (`{c0['p0_mem_mhz']:.0f} MHz`, {clamp_note}), "
        f"L2 Cache `{c0['l2_bw_gbps']:.0f} GB/s` (`< 4 MB` micro-ops; `0 us` register-fusion floor), "
        f"TensorCore `{c0['tc_fp16_fp32_tflops']:.0f}` capped / `{c0['tc_fp16_fp16_tflops']:.0f}` FP16 / `{c0['tc_int8_tops']:.0f}` INT8 TOPS, "
        f"Informational L2-cold RO-STREAM `{c0['ro_gbps']:.1f} GB/s`."
    )
    lines.append(
        "- **Conservation Law:** Every step floor = `max(t_VRAM(P0/P2), t_L2, t_Compute)`; "
        "`T_wall = T_floor_P0 + T_clock_clamp + T_tail_stall + T_l2_tax + T_fa_gap + T_launch_host + residual` (`|residual| / T_wall < 1.0%`), "
        "with multi-stream overlap (`T_stream_ovl`) tracked separately so 2-stream/B>1 graphs never emit negative host gaps."
    )
    lines.append("")

    # Section 1: Headline True Wall-Time Utilization + 5 Exhaustive Buckets
    lines.append("## 1. Headline Wall-Time Utilization (`Eff_BW_wall = Bytes_phys / T_wall`) & Exhaustive 5-Component Split")
    lines.append("")
    wb_hdr = " | ".join(lbl for _, lbl, _ in WALL_BUCKETS)
    lines.append(
        f"| Model | `B` | Live `t/s` | `T_wall` (`us`) | `T_graph` (`us`) | `Ovl` (`us`) | `Phys MB` | "
        f"**`Eff_BW_wall` (`GB/s` | `% P2` | `% P0`)** | {wb_hdr} | `Gap@P2` / `Gap@P0` (`us`) | `Residual` |"
    )
    lines.append(
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | "
        + " | ".join(["---:"] * len(WALL_BUCKETS))
        + " | ---: | ---: |"
    )
    for m in models:
        w = max(1e-6, m["live_wall_us"])
        cells = [f"{m['wb_us'][i]/w*100:.1f}% (`{m['wb_us'][i]:.0f}us`)" for i in range(len(WALL_BUCKETS))]
        tps_s = f"{m['live_tps']:.1f}" if m["live_tps"] > 0 else "-"
        ovl_s = f"{m['stream_overlap_us']:.0f}" if m["stream_overlap_us"] > 0.5 else "0"
        mb_str = (
            f"{m['tot_phys_mb']:.1f} (log {m['tot_logical_mb']:.1f})"
            if abs(m["tot_logical_mb"] - m["tot_phys_mb"]) > 1.0
            else f"{m['tot_phys_mb']:.1f}"
        )
        env_note = f" [{m['env_disclosure']}]" if m.get("env_disclosure") else ""
        lines.append(
            f"| **{m['name']}{env_note}** | {m['batch_B']} | `{tps_s}` | `{w:.1f}` | `{m['tot_cal_us']:.1f}` | `{ovl_s}` | "
            f"{mb_str} | **`{m['eff_bw_wall_gbps']:.1f}` ({m['eff_bw_wall_pct_p2']:.1f}% P2 / {m['eff_bw_wall_pct_p0']:.1f}% P0)** | "
            + " | ".join(cells)
            + f" | `{m['tot_gap_p2_us']:.0f}` / **`{m['tot_gap_p0_us']:.0f}`** | {m['residual_pct']:.2f}% |"
        )
    lines.append("")

    # Section 1B: Exact Conservation Decomposition Table
    lines.append("## 1B. Exact Critical-Path Conservation Decomposition (`|residual| < 1.0%`)")
    lines.append("")
    lines.append("| Model | `T_wall` (`us`) | `Floor@P0` (`us`) | `P2 Clamp` (`us`) | `VRAM Stall` (`us`) | `L2/Micro Tax` (`us`) | `FA/Comp Gap` (`us`) | `Launch+Host` (`us`) | `Residual` (`us` / `%`) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for m in models:
        lines.append(
            f"| **{m['name']}** | `{m['live_wall_us']:.1f}` | `{m['t_floor_p0_us']:.1f}` | `{m['t_clock_clamp_us']:.1f}` | "
            f"`{m['t_tail_stall_us']:.1f}` | `{m['t_l2_tax_us']:.1f}` | `{m['t_compute_fa_gap_us']:.1f}` | "
            f"`{m['launch_host_total_us']:.1f}` | `{m['residual_us']:+.2f}` ({m['residual_pct']:.2f}%) |"
        )
    lines.append("")

    # Section 1C: Model Sections Breakdown
    sec_hdr = " | ".join(lbl for lbl, _ in SECTIONS)
    lines.append("## 1C. Wall-Time Split by Model Section (Projected onto Graph Wall, + Launch/Host)")
    lines.append("")
    lines.append(f"| Model | `T_wall` (`us`) | {sec_hdr} | Launch+Host |")
    lines.append("| :--- | ---: | " + " | ".join(["---:"] * len(SECTIONS)) + " | ---: |")
    for m in models:
        w = max(1e-6, m["live_wall_us"])
        scells = ["-" if m["s_us"][i] < 0.5 else f"{m['s_us'][i]/w*100:.1f}% (`{m['s_us'][i]:.0f}us`)" for i in range(len(SECTIONS))]
        lh = m["launch_host_total_us"]
        lines.append(f"| **{m['name']}** | `{w:.0f}` | " + " | ".join(scells) + f" | {lh/w*100:.1f}% (`{lh:.0f}us`) |")
    lines.append("")

    # Section 2: Top Unfiltered Gaps vs P2 & P0
    summary = build_summary_dict(models, vlm_xray)
    lines.append(f"## 2. Top Concrete Step-Class Gaps vs Hardware Ceilings (`P2 {c0['bus_p2_gbps']:.1f}` / `P0 {c0['p0_peak_gbps']:.1f}` GB/s, Unfiltered)")
    lines.append("")
    lines.append("| Rank | Model | Class (`Op / Name`) | Component | Quant | Shape | Calls | `Phys MB` | `Time (us)` | `Step GB/s` | `% P2` | `Gap@P2` | **`Gap@P0 (% Wall)`** |")
    lines.append("| ---: | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for rank, g in enumerate(summary["ranked_gaps_unfiltered"][:25], 1):
        lines.append(
            f"| {rank} | **{g['model']}** | `{g['op_type']}` (`{g['op_name']}`) | `{g['component']}` | `{g['quant']}` | `{g['shape']}` | "
            f"{g['calls']} | {g['phys_mb_per_step']:.1f} | {g['time_us']:.1f} | **{g['step_gbps']:.0f}** | {g['pct_p2']:.1f}% | "
            f"`{g['gap_p2_us']:.1f}us` | **`{g['gap_p0_us']:.1f}us` ({g['gap_p0_pct_wall']:.2f}%)** |"
        )
    lines.append("")

    # Section 2B: Optional VLM Eager Vision & Prefill Baustein Ingestion
    if vlm_xray is not None:
        vs = summary["vlm_xray_summary"]
        lines.append(f"## 2B. VLM Eager Vision & Prefill Conservation (`chandra_vlm_xray.json`, TC `{vs['tc_fp16_fp32_capped_tflops']:.0f}` capped / `{vs['tc_fp16_fp16_unlocked_tflops']:.0f}` FP16 TFLOPS)")
        lines.append("")
        lines.append("| Page | Prompt / Pred | Total (ms) | CPU Img+Tok (ms) | ViT Clean (ms) | Prefill Clean (ms) | Decode (ms) | Top ViT & Prefill Ops |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |")
        for pname, pv in vs["pages"].items():
            vt = ", ".join(f"{r['op']} {r['gpu_ms']:.1f}ms" for r in pv["vit_top_classes"][:2])
            pt = ", ".join(f"{r['op']} {r['gpu_ms']:.1f}ms" for r in pv["prefill_top_classes"][:2])
            lines.append(
                f"| `{pname}` | {pv['prompt_tokens']}/{pv['pred_tokens']} | {pv['total_client_ms']:.2f} | "
                f"{pv['cpu_img_tok_ms']:.2f} | {pv['vit_clean_ms']:.2f} | {pv['prefill_clean_ms']:.2f} | "
                f"{pv['decode_ms']:.2f} | ViT: {vt}; Pre: {pt} |"
            )
        lines.append("")

    # Section 3: Per-Model Detailed Breakdown
    lines.append("## 3. Per-Model Baustein Split, Layer Execution Trace, and Full Step-Class Table")
    lines.append("")
    for m in models:
        w = max(1e-6, m["live_wall_us"])
        p2 = m["bus_gbps"]
        lines.append(
            f"### {m['name']} (`B={m['batch_B']}`, `T_wall = {w:.1f} us`, `Eff_BW_wall = {m['eff_bw_wall_gbps']:.1f} GB/s` = `{m['eff_bw_wall_pct_p2']:.1f}% P2` / `{m['eff_bw_wall_pct_p0']:.1f}% P0`, "
            f"`In-Graph = {m['tot_cal_us']:.1f} us`, `Ovl = {m['stream_overlap_us']:.1f} us`, `{m['raw']['n_steps']}` steps, `residual = {m['residual_pct']:.2f}%`)"
        )
        lines.append("")
        lines.append("| Wall Bucket | Steps | `Time (us)` | `% Wall` | `Phys MB` |")
        lines.append("| :--- | ---: | ---: | ---: | ---: |")
        for i, (_, lbl, _) in enumerate(WALL_BUCKETS):
            lines.append(f"| **{lbl}** | {m['wb_cnt'][i]} | `{m['wb_us'][i]:.1f}` | `{m['wb_us'][i]/w*100:.1f}%` | {m['wb_mb'][i]:.1f} |")
        lines.append("")

        lines.append("| Op Type (`nf`) | Name | Comp | Quant | Shape | Calls | `Phys MB` | `us/tok` | `% Wall` | `Step GB/s` | `% P2` | `Gap@P2` | `Gap@P0` |")
        lines.append("| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for k, c in sorted(m["classes"].items(), key=lambda kv: -kv[1]["cus"])[:20]:
            if c["cus"] < 8.0:
                continue
            gbps = (c["phys_mb"] / (c["cus"] / 1e3)) if c["cus"] > 0.05 else 0.0
            cb_s = f" (eff {c['log_mb']/(c['cus']/1e3):.0f})" if c["is_cb"] else ""
            op_s = f"{k[0]} (nf={c['max_nf']})" if c["max_nf"] > 1 else k[0]
            lines.append(
                f"| `{op_s}` | `{k[1]}` | `{c['comp_kind']}` | `{k[2]}` | `{k[3]}` | {c['n']} | "
                f"{c['phys_mb']:.1f} | `{c['cus']:.1f}` | `{c['cus']/w*100:.1f}%` | **{gbps:.0f}**{cb_s} | "
                f"{(gbps/p2*100 if p2 > 0 else 0):.1f}% | `{c['gap_p2']:.1f}` | `{c['gap_p0']:.1f}` |"
            )
        lines.append("")

    txt = "\n".join(lines) + "\n"
    assert "\u2013" not in txt and "\u2014" not in txt, "Unexpected em/en dash in generated Markdown!"
    return txt


def render_markdown(models: List[dict], out_md: str, vlm_xray: Optional[dict] = None) -> None:
    txt = render_markdown_text(models, vlm_xray=vlm_xray)
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(txt)


def render_png(models: List[dict], out_png: str) -> None:
    plt, Patch, np = _require_viz()

    plt.rcParams.update({
        "figure.facecolor": "#0d1117",
        "axes.facecolor": "#161b22",
        "axes.edgecolor": "#30363d",
        "axes.labelcolor": "#c9d1d9",
        "xtick.color": "#8b949e",
        "ytick.color": "#8b949e",
        "text.color": "#e6edf3",
        "grid.color": "#21262d",
        "font.size": 8.2,
    })

    n = len(models)
    show_n = min(n, 10)
    if show_n == 1:
        fig = plt.figure(figsize=(16, 10), dpi=150)
        gs_top = fig.add_gridspec(1, 1, left=0.06, right=0.98, top=0.83, bottom=0.45)
        gs_bot = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.15], wspace=0.48, left=0.11, right=0.98, top=0.35, bottom=0.07)
        title_y, sub_y, leg_y = 0.96, 0.925, 0.895
    else:
        n_rows = (show_n + 1) // 2
        fig = plt.figure(figsize=(20, 3.8 * n_rows + 5.6), dpi=150)
        gs_top = fig.add_gridspec(n_rows, 2, hspace=0.52, wspace=0.16,
                                  left=0.055, right=0.980, top=0.900, bottom=0.250)
        gs_bot = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.10], wspace=0.52,
                                  left=0.110, right=0.980, top=0.195, bottom=0.032)
        title_y, sub_y, leg_y = 0.982, 0.966, 0.950

    c0 = models[0]["clocks"]
    fig.suptitle(
        f"Orion Baustein Per-Step Conservation Profile ({models[0]['gpu_name']})",
        fontsize=15, fontweight="bold", y=title_y, color="#f0f6fc"
    )
    fig.text(
        0.5, sub_y,
        f"P2 Bus: {c0['bus_p2_gbps']:.1f} GB/s ({c0['mem_mhz']:.0f} MHz) | P0 Peak: {c0['p0_peak_gbps']:.1f} GB/s ({c0['p0_mem_mhz']:.0f} MHz) | L2: {c0['l2_bw_gbps']:.0f} GB/s | Info RO: {c0['ro_gbps']:.1f} GB/s",
        ha="center", fontsize=9.8, color="#8b949e"
    )

    handles = [Patch(facecolor=col, label=lbl) for _, lbl, col in WALL_BUCKETS]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, leg_y),
               ncol=5, frameon=False, fontsize=8.8)

    for idx, m in enumerate(models[:show_n]):
        ax = fig.add_subplot(gs_top[0, 0] if show_n == 1 else gs_top[idx // 2, idx % 2])
        p2 = m["bus_gbps"]
        p0 = m["p0_gbps"]
        use_ms = m["sum_cal_us"] > 10000.0
        scale = 1e-3 if use_ms else 1.0
        unit = "ms" if use_ms else "us"

        lefts = [e["t0"] * scale for e in m["steps"]]
        widths = [max(e["cal_us"] * scale, 1e-4) for e in m["steps"]]
        heights = [min(e["phys_gbps"], max(p0, p2) * 1.10) for e in m["steps"]]
        colors = [WALL_BUCKETS[WB_IDX[e["comp_kind"]]][2] for e in m["steps"]]

        ax.bar(lefts, heights, width=widths, align="edge", color=colors, edgecolor="none", linewidth=0)
        ax.axhline(p2, color="#ff6b6b", linestyle="--", linewidth=1.0)
        if p0 > p2 + 1.0:
            ax.axhline(p0, color="#f1c40f", linestyle=":", linewidth=1.0)
        ax.set_xlim(0, max(1.0, m["sum_cal_us"] * scale * 1.01))
        ax.set_ylim(0, max(p0, p2) * 1.15)
        ax.grid(axis="y", linestyle="-", alpha=0.42)

        ax.set_title(
            f"{m['name']} (B={m['batch_B']}) | Wall {m['live_wall_us']:.0f} us | "
            f"Eff_BW_wall {m['eff_bw_wall_gbps']:.0f} GB/s ({m['eff_bw_wall_pct_p2']:.1f}% P2 / {m['eff_bw_wall_pct_p0']:.1f}% P0)",
            fontsize=8.6, fontweight="bold", pad=5
        )
        ax.set_xlabel(f"Step Sum Time ({unit})", fontsize=7.8)
        ax.set_ylabel("Step Phys BW (GB/s)", fontsize=7.8)

    # Bottom-left: 100% Exhaustive 5-Component Wall-Time Split
    ax_bl = fig.add_subplot(gs_bot[0, 0])
    y_pos = np.arange(len(models))
    left_acc = np.zeros(len(models))
    for i, (_, lbl, col) in enumerate(WALL_BUCKETS):
        vals = np.array([m["wb_us"][i] / max(1e-6, m["live_wall_us"]) * 100.0 for m in models])
        ax_bl.barh(y_pos, vals, left=left_acc, color=col, height=0.62, edgecolor="#0d1117", linewidth=0.5)
        for j, v in enumerate(vals):
            if v >= 6.5:
                tc = "#0d1117" if col in ("#2ecc71", "#f1c40f", "#e67e22") else "#ffffff"
                ax_bl.text(left_acc[j] + v / 2.0, j, f"{v:.0f}%", ha="center", va="center",
                           fontsize=7.3, fontweight="bold", color=tc)
        left_acc += vals
    ax_bl.set_yticks(y_pos)
    ax_bl.set_yticklabels([f"{m['name']} ({m['eff_bw_wall_pct_p0']:.0f}% P0)" for m in models], fontsize=8.0, fontweight="bold")
    ax_bl.invert_yaxis()
    ax_bl.set_xlim(0, 101)
    ax_bl.set_xlabel("% of Live Wall Time (Exact Sum = 100%)", fontsize=8.3)
    ax_bl.set_title("Exhaustive 5-Component Wall-Time Split", fontsize=9.8, fontweight="bold")
    ax_bl.grid(axis="x", linestyle="-", alpha=0.35)

    # Bottom-right: Top 12 Concrete Gaps vs P0 Hardware Ceiling
    ax_br = fig.add_subplot(gs_bot[0, 1])
    summary = build_summary_dict(models)
    top12 = summary["ranked_gaps_unfiltered"][:12]
    y2 = np.arange(len(top12))
    ax_br.barh(
        y2,
        [g["gap_p0_pct_wall"] for g in top12],
        color=[WALL_BUCKETS[WB_IDX.get(g["component"], 1)][2] for g in top12],
        height=0.65,
    )
    for j, g in enumerate(top12):
        ax_br.text(g["gap_p0_pct_wall"] + 0.15, j, f"{g['gap_p0_pct_wall']:.2f}% ({g['gap_p0_us']:.0f} us)", va="center", fontsize=7.3, color="#e6edf3")
    ax_br.set_yticks(y2)
    ax_br.set_yticklabels([f"{g['model'][:14]}: {g['op_name'][:18]} @{g['step_gbps']:.0f}" for g in top12], fontsize=7.4)
    ax_br.invert_yaxis()
    ax_br.set_xlim(0, max([g["gap_p0_pct_wall"] for g in top12] + [5]) * 1.35)
    ax_br.set_xlabel(f"Gap vs P0 Hardware Ceiling ({c0['p0_peak_gbps']:.1f} GB/s) as % Wall", fontsize=8.3)
    ax_br.set_title("Top 12 Concrete Step-Class Gaps vs P0 Ceiling", fontsize=9.8, fontweight="bold")
    ax_br.grid(axis="x", linestyle="-", alpha=0.35)

    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def extract_representative_layer_slice(m: dict) -> tuple[str, List[dict]]:
    steps = m["steps"]
    l_bounds: Dict[int, List[int]] = {}
    for pos, e in enumerate(steps):
        lid = e.get("layer", -1)
        if lid >= 0:
            if lid not in l_bounds:
                l_bounds[lid] = [pos, pos]
            else:
                l_bounds[lid][1] = pos
    lids = sorted(l_bounds.keys())
    if not lids:
        return "All Steps", steps[:16]
    if 0 in l_bounds and 1 in l_bounds:
        return "1 Complete Layer (L0)", steps[l_bounds[0][0]:l_bounds[1][0]]
    lid = lids[0]
    return f"Layer L{lid}", steps[l_bounds[lid][0]:l_bounds[lid][1] + 1]


def render_sections_png(models: List[dict], out_png: str) -> None:
    plt, Patch, np = _require_viz()

    plt.rcParams.update({
        "figure.facecolor": "#0d1117",
        "axes.facecolor": "#161b22",
        "axes.edgecolor": "#30363d",
        "axes.labelcolor": "#c9d1d9",
        "xtick.color": "#8b949e",
        "ytick.color": "#8b949e",
        "text.color": "#e6edf3",
        "grid.color": "#21262d",
        "font.size": 8.2,
    })

    n = len(models)
    show_n = min(n, 10)
    c0 = models[0]["clocks"]

    if show_n == 1:
        fig = plt.figure(figsize=(16, 10.5), dpi=150)
        gs_hero = fig.add_gridspec(1, 1, left=0.11, right=0.92, top=0.82, bottom=0.60)
        gs_lay = fig.add_gridspec(1, 1, left=0.07, right=0.98, top=0.49, bottom=0.08)
        title_y, sub_y, leg_y = 0.96, 0.925, 0.892
    else:
        n_rows = (show_n + 1) // 2
        fig = plt.figure(figsize=(21, 5.5 + 3.8 * n_rows), dpi=150)
        gs_hero = fig.add_gridspec(1, 1, left=0.115, right=0.920, top=0.895, bottom=0.735)
        gs_lay = fig.add_gridspec(n_rows, 2, hspace=0.52, wspace=0.16,
                                  left=0.055, right=0.980, top=0.680, bottom=0.032)
        title_y, sub_y, leg_y = 0.982, 0.966, 0.948

    fig.suptitle(
        f"Orion Model Sections & Inside-1-Layer Time Anatomy ({models[0]['gpu_name']})",
        fontsize=15.0, fontweight="bold", y=title_y, color="#f0f6fc"
    )
    fig.text(
        0.5, sub_y,
        f"P2 Bus: {c0['bus_p2_gbps']:.1f} GB/s | P0 Peak: {c0['p0_peak_gbps']:.1f} GB/s | Bar width = exact us, height = exact GB/s",
        ha="center", fontsize=9.8, color="#8b949e"
    )

    handles = [Patch(facecolor=col, label=lbl) for lbl, col in SECTIONS]
    handles.append(Patch(facecolor=WALL_BUCKETS[WB_IDX["launch_host"]][2], label="Launch+Host Gap"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, leg_y),
               ncol=6, frameon=False, fontsize=8.3)

    ax_h = fig.add_subplot(gs_hero[0, 0])
    y_pos = np.arange(n)
    left_acc = np.zeros(n)
    for si, (slbl, scol) in enumerate(SECTIONS):
        vals = np.array([m["s_us"][si] / max(1e-6, m["live_wall_us"]) * 100.0 for m in models])
        ax_h.barh(y_pos, vals, left=left_acc, color=scol, height=0.64, edgecolor="#0d1117", linewidth=0.6)
        for j, v in enumerate(vals):
            if v >= 5.5:
                tc = "#0d1117" if scol in ("#2ecc71", "#1abc9c", "#5dade2", "#f1c40f", "#ff7675") else "#ffffff"
                ax_h.text(left_acc[j] + v / 2.0, j, f"{v:.0f}%", ha="center", va="center",
                          fontsize=7.6, fontweight="bold", color=tc)
        left_acc += vals
    host_vals = np.array([m["launch_host_total_us"] / max(1e-6, m["live_wall_us"]) * 100.0 for m in models])
    ax_h.barh(y_pos, host_vals, left=left_acc, color=WALL_BUCKETS[WB_IDX["launch_host"]][2], height=0.64, edgecolor="#0d1117", linewidth=0.6)
    for j, m in enumerate(models):
        ax_h.text(101.0, j, f"{m['live_wall_us']:.0f} us ({m['eff_bw_wall_pct_p0']:.0f}% P0)",
                  va="center", ha="left", fontsize=8.0, fontweight="bold", color="#e6edf3")
    ax_h.set_yticks(y_pos)
    ax_h.set_yticklabels([m["name"] for m in models], fontsize=8.6, fontweight="bold")
    ax_h.invert_yaxis()
    ax_h.set_xlim(0, 100.5)
    ax_h.set_xlabel("% of Live Wall Time by Model Section (Sum = 100%)", fontsize=8.8)
    ax_h.set_title("Where Every Microsecond Goes: Full-Model Wall-Time Breakdown by Section", fontsize=10.8, fontweight="bold", pad=6)
    ax_h.grid(axis="x", linestyle="-", alpha=0.35)

    for idx, m in enumerate(models[:show_n]):
        ax = fig.add_subplot(gs_lay[0, 0] if show_n == 1 else gs_lay[idx // 2, idx % 2])
        p2 = m["bus_gbps"]
        p0 = m["p0_gbps"]
        ltitle, lsteps = extract_representative_layer_slice(m)
        t_cur = 0.0
        tot_l = sum(e["cal_us"] for e in lsteps)
        lefts, widths, heights, cols = [], [], [], []
        for e in lsteps:
            lefts.append(t_cur)
            widths.append(max(e["cal_us"], 0.05))
            heights.append(min(e["phys_gbps"], max(p0, p2) * 1.05))
            cols.append(SECTIONS[e["section"]][1])
            t_cur += e["cal_us"]
        ax.bar(lefts, heights, width=widths, align="edge", color=cols, edgecolor="#0d1117", linewidth=0.6)
        ax.axhline(p2, color="#ff6b6b", linestyle="--", linewidth=1.0)
        if p0 > p2 + 1.0:
            ax.axhline(p0, color="#f1c40f", linestyle=":", linewidth=1.0)
        ax.set_xlim(0, max(tot_l, 1.0) * 1.02)
        ax.set_ylim(0, max(p0, p2) * 1.22)
        ax.grid(axis="y", linestyle="-", alpha=0.4)
        ax.set_title(f"{m['name']} | {ltitle} ({tot_l:.1f} us)", fontsize=8.8, fontweight="bold", pad=5)
        ax.set_xlabel("Chronological Time Inside 1 Layer (us)", fontsize=7.8)
        ax.set_ylabel("Step Phys BW (GB/s)", fontsize=7.8)

    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def render_step_audit_artifacts(
    *,
    single_json: Optional[str] = None,
    manifest_json: Optional[str] = None,
    model_name: str = "Model",
    live_tps: float = 0.0,
    out_md: Optional[str] = None,
    out_png: Optional[str] = None,
    out_sections_png: Optional[str] = None,
    out_json: Optional[str] = None,
    vlm_xray_path: Optional[str] = None,
    p0_mem_mhz: float = 0.0,
    l2_bw_gbps: float = 0.0,
    tc_fp16_fp32_tflops: float = 0.0,
    tc_fp16_fp16_tflops: float = 0.0,
    tc_int8_tops: float = 0.0,
) -> dict:
    """In-process pure-stdlib renderer entrypoint; loads viz deps only when out_png is set."""
    vlm_xray = _load_vlm_xray(vlm_xray_path or None)
    models: List[dict] = []
    kw = dict(
        p0_mem_mhz=p0_mem_mhz,
        l2_bw_gbps=l2_bw_gbps,
        tc_fp16_fp32_tflops=tc_fp16_fp32_tflops,
        tc_fp16_fp16_tflops=tc_fp16_fp16_tflops,
        tc_int8_tops=tc_int8_tops,
    )
    if single_json:
        models.append(
            load_model_data(
                {
                    "name": model_name,
                    "gstep_json": single_json,
                    "live_greedy_tps": live_tps,
                },
                **kw,
            )
        )
    elif manifest_json:
        with open(manifest_json, encoding="utf-8") as f:
            manifest = json.load(f)
        for name, info in manifest.items():
            if not os.path.exists(info["gstep_json"]):
                print(f"WARN: missing {info['gstep_json']}, skipping {name}", file=sys.stderr)
                continue
            entry = dict(info)
            entry["name"] = name
            if not vlm_xray and entry.get("vlm_xray_json"):
                vlm_xray = _load_vlm_xray(entry["vlm_xray_json"])
            models.append(load_model_data(entry, **kw))
    else:
        raise ValueError("Specify either single_json or manifest_json")

    if not models:
        raise RuntimeError("No valid gstep traces loaded")

    summary = build_summary_dict(models, vlm_xray=vlm_xray)
    if out_md:
        render_markdown(models, out_md, vlm_xray=vlm_xray)
    if out_png:
        render_png(models, out_png)
        sec_png = out_sections_png
        if not sec_png:
            root, ext = os.path.splitext(out_png)
            sec_png = f"{root}_sections{ext or '.png'}"
        render_sections_png(models, sec_png)
    if out_json:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
            f.write("\n")
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", help="Multi-model JSON manifest")
    ap.add_argument("--single-json", help="Single ORION_CUDA_GSTEP_PROF JSON file")
    ap.add_argument("--model-name", default="Model", help="Display name for --single-json")
    ap.add_argument("--live-tps", type=float, default=0.0, help="Measured live greedy tok/s for --single-json")
    ap.add_argument("--out-md", default="", help="Output Markdown report path")
    ap.add_argument("--out-png", default="", help="Optional output PNG chart path (requires rooflab[viz])")
    ap.add_argument("--out-json", default="", help="Optional path for machine-generated Baustein conservation JSON")
    ap.add_argument("--out-sections-png", default="", help="Optional path for Model Sections + Inside-1-Layer PNG")
    ap.add_argument("--vlm-xray", default="", help="Optional chandra_vlm_xray.json for Vision/Prefill conservation")
    ap.add_argument("--p0-mem-mhz", type=float, default=0.0, help="Optional P0 memory clock MHz ceiling override")
    ap.add_argument("--l2-bw-gbps", type=float, default=0.0, help="L2 cache read-only bandwidth ceiling (GB/s; 0 = HW-IM default)")
    ap.add_argument("--tc-fp16-fp32-tflops", type=float, default=0.0, help="Capped FP16->FP32 TensorCore TFLOPS (0 = HW-IM default)")
    ap.add_argument("--tc-fp16-fp16-tflops", type=float, default=0.0, help="Unlocked FP16->FP16 TensorCore TFLOPS (0 = HW-IM default)")
    ap.add_argument("--tc-int8-tops", type=float, default=0.0, help="INT8 TensorCore TOPS (0 = HW-IM default)")
    args = ap.parse_args(argv)

    if not args.manifest and not args.single_json:
        ap.error("Specify either --manifest or --single-json")
    if not args.out_md and not args.out_png and not args.out_json:
        ap.error("Specify at least one of --out-md, --out-png, or --out-json")

    render_step_audit_artifacts(
        single_json=args.single_json,
        manifest_json=args.manifest,
        model_name=args.model_name,
        live_tps=args.live_tps,
        out_md=args.out_md or None,
        out_png=args.out_png or None,
        out_sections_png=args.out_sections_png or None,
        out_json=args.out_json or None,
        vlm_xray_path=args.vlm_xray or None,
        p0_mem_mhz=args.p0_mem_mhz,
        l2_bw_gbps=args.l2_bw_gbps,
        tc_fp16_fp32_tflops=args.tc_fp16_fp32_tflops,
        tc_fp16_fp16_tflops=args.tc_fp16_fp16_tflops,
        tc_int8_tops=args.tc_int8_tops,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
