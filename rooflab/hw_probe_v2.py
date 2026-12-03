"""Tier-A Layer 0 v2 math, noise-gating, RAPL/PCIe sysfs, and non-root NVML sidecar.

Implements all cross-model audited Tier-A v2 statistical and physical estimators:
  - Exact binomial order-statistic median CIs (n_min >= 11, zero BCa bootstrap).
  - Closed-loop finite-population loaded IMC latency bound L(Z) = max(L_0, N_eff*64/B_sat - Z)
    plus empirical interpolation operational knees B_knee(delta) and Write-Allocate RFO flags.
  - Split LogGP models for CUDA Graph replay (o_s_graph paid once) vs Stream bursts.
  - Exact PCIe Gen3 128b/130b wire-efficiency math (4B STP + 12/16B hdr + 4B LCRC [+ 4B ECRC]).
  - 5-entry fixed-window overlap tensor & normalized aggregate retention E_mem.
  - Non-root ctypes libnvidia-ml.so.1 sidecar with 0xEC mask, >=2 sample 0x08 debounce,
    violation counters, vGPU-guarded PCIe throughput, and MemoryInfo_v2 fallback.
  - World-readable 0644 RAPL PL1/PL2/time-window reader and /proc/stat token-8 steal parser.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Sequence

# Exact CUDA 12.8 nvml.h clock throttle / event reason bitmasks
NVML_CLOCK_SM = 1
NVML_CLOCK_MEM = 2
NVML_TEMPERATURE_GPU = 0
NVML_PCIE_UTIL_TX_BYTES = 0
NVML_PCIE_UTIL_RX_BYTES = 1
NVML_PERF_POLICY_POWER = 0
NVML_PERF_POLICY_THERMAL = 1

NVML_REASON_GPU_IDLE = 0x01
NVML_REASON_APP_CLOCKS = 0x02
NVML_REASON_SW_POWER_CAP = 0x04
NVML_REASON_HW_SLOWDOWN = 0x08
NVML_REASON_SYNC_BOOST = 0x10
NVML_REASON_SW_THERMAL = 0x20
NVML_REASON_HW_THERMAL = 0x40
NVML_REASON_HW_POWER_BRAKE = 0x80
NVML_REASON_DISPLAY_CLOCK = 0x100
NVML_REASON_THROTTLE_0XEC = 0xEC
NVML_REASON_HARD_FAULT_MASK = 0xE0  # 0x20 | 0x40 | 0x80


# ---------------------------------------------------------------------------
# 1. Exact Binomial Order-Statistic Median CIs (Zero BCa Bootstrap)
# ---------------------------------------------------------------------------


def binomial_median_ci(
    values: Sequence[float],
    *,
    target_confidence: float = 0.95,
) -> dict[str, Any]:
    """Compute exact distribution-free binomial order-statistic CI for the median.

    For n sorted samples x_(1) <= ... <= x_(n), P(x_(r) <= med <= x_(n-r+1))
    = 1 - 2 * sum_{k=0}^{r-1} C(n, k) * 0.5^n.
    At n=11, r=2 gives [x_(2), x_(10)] at 98.83% coverage (never NaN on ties).
    """
    clean = sorted(float(v) for v in values if math.isfinite(float(v)))
    n = len(clean)
    if n == 0:
        return {
            "n": 0,
            "ci_lo": 0.0,
            "ci_hi": 0.0,
            "ci_level": 0.0,
            "order_lo_1based": 0,
            "order_hi_1based": 0,
            "n_meets_min_11": False,
        }
    if n == 1:
        return {
            "n": 1,
            "ci_lo": round(clean[0], 4),
            "ci_hi": round(clean[0], 4),
            "ci_level": 0.0,
            "order_lo_1based": 1,
            "order_hi_1based": 1,
            "n_meets_min_11": False,
        }

    denom = float(1 << n)
    best_r = 1
    best_cov = max(0.0, 1.0 - 2.0 / denom)
    cum = 0
    for r in range(1, (n // 2) + 1):
        cum += math.comb(n, r - 1)
        cov = 1.0 - 2.0 * (float(cum) / denom)
        if cov >= target_confidence:
            best_r = r
            best_cov = cov
        else:
            if r == 1:
                best_r = 1
                best_cov = max(0.0, cov)
            break

    lo_idx = max(0, best_r - 1)
    hi_idx = min(n - 1, n - best_r)
    return {
        "n": n,
        "ci_lo": round(clean[lo_idx], 4),
        "ci_hi": round(clean[hi_idx], 4),
        "ci_level": round(best_cov, 5),
        "order_lo_1based": lo_idx + 1,
        "order_hi_1based": hi_idx + 1,
        "n_meets_min_11": n >= 11,
    }


def _pct_sorted(clean: Sequence[float], p: float) -> float:
    if not clean:
        return 0.0
    if len(clean) == 1:
        return clean[0]
    pos = p * float(len(clean) - 1)
    lo = int(math.floor(pos))
    hi = min(len(clean) - 1, int(math.ceil(pos)))
    frac = pos - float(lo)
    return clean[lo] * (1.0 - frac) + clean[hi] * frac


def summarize_samples_v2(values: Sequence[float], *, target_confidence: float = 0.95) -> dict[str, Any]:
    """Return full v2 sample summary with median, p10 floor, IQR, and exact binomial median CI."""
    clean = sorted(float(v) for v in values if math.isfinite(float(v)))
    if not clean:
        return {
            "median": 0.0,
            "p10": 0.0,
            "p90": 0.0,
            "iqr": 0.0,
            "min": 0.0,
            "max": 0.0,
            "mean": 0.0,
            "n": 0,
            "median_ci_lo": 0.0,
            "median_ci_hi": 0.0,
            "median_ci_level": 0.0,
        }
    ci = binomial_median_ci(clean, target_confidence=target_confidence)
    p25 = _pct_sorted(clean, 0.25)
    p75 = _pct_sorted(clean, 0.75)
    return {
        "median": round(_pct_sorted(clean, 0.50), 4),
        "p10": round(_pct_sorted(clean, 0.10), 4),
        "p90": round(_pct_sorted(clean, 0.90), 4),
        "iqr": round(p75 - p25, 4),
        "min": round(clean[0], 4),
        "max": round(clean[-1], 4),
        "mean": round(sum(clean) / float(len(clean)), 4),
        "n": len(clean),
        "median_ci_lo": ci["ci_lo"],
        "median_ci_hi": ci["ci_hi"],
        "median_ci_level": ci["ci_level"],
    }


# ---------------------------------------------------------------------------
# 2. Closed-Loop Loaded IMC Latency & Empirical Operational Knee Fitter
# ---------------------------------------------------------------------------


def _stat_val(obj: Any, key: str = "median", default: float = 0.0) -> float:
    if isinstance(obj, dict):
        v = obj.get(key, default)
        try:
            fv = float(v)
            return fv if math.isfinite(fv) else default
        except (TypeError, ValueError):
            return default
    try:
        fv = float(obj)
        return fv if math.isfinite(fv) else default
    except (TypeError, ValueError):
        return default


def _interp_knee_bw(bw_lat: Sequence[tuple[float, float]], target_lat: float) -> float | None:
    """Return smallest bandwidth B where piecewise-linear L(B) >= target_lat."""
    if len(bw_lat) < 2:
        return None
    for i in range(1, len(bw_lat)):
        b0, l0 = bw_lat[i - 1]
        b1, l1 = bw_lat[i]
        if l0 >= target_lat:
            return b0
        if l1 >= target_lat and l1 > l0 + 1e-9:
            frac = (target_lat - l0) / (l1 - l0)
            return b0 + frac * (b1 - b0)
    return None


def fit_loaded_latency_closed_loop(
    points: Sequence[dict[str, Any]],
    *,
    dram_write_rfo_factor: float = 2.0,
) -> dict[str, Any]:
    """Fit both closed-loop MVA bound L(Z) = max(L_0, N_eff*64/B_sat - Z) and empirical knees.

    B_sat is pinned from the d=0 (maximum achieved bandwidth) point, and L_0 from
    the unloaded (minimum bandwidth) point, preventing B_sat/k_q collinearity.
    """
    parsed: list[tuple[float, float, float]] = []  # (bw_gbps, lat_ns, think_z_ns)
    for row in points:
        if not isinstance(row, dict):
            continue
        bw = _stat_val(row.get("achieved_bw_gbps"), "median", 0.0)
        lat = _stat_val(row.get("chase_ns"), "median", 0.0)
        z_ns = max(0.0, _stat_val(row.get("think_time_z_ns"), "median", 0.0))
        if lat > 0.0 and bw >= 0.0:
            parsed.append((bw, lat, z_ns))

    if len(parsed) < 2:
        return {
            "ok": False,
            "l0_ns": None,
            "b_sat_gbps": None,
            "n_eff_lines": None,
            "l_sat_ns": None,
            "b_knee_20pct_gbps": None,
            "rho_knee_20pct": None,
            "b_knee_50pct_gbps": None,
            "rho_knee_50pct": None,
            "k_q_descriptive": None,
            "dram_write_rfo_factor": round(float(dram_write_rfo_factor), 2),
        }

    parsed.sort(key=lambda t: t[0])
    l0_ns = parsed[0][1]
    b_sat = max(t[0] for t in parsed)
    if b_sat <= 1e-6 or l0_ns <= 1e-6:
        return {
            "ok": False,
            "l0_ns": round(l0_ns, 3) if l0_ns > 0 else None,
            "b_sat_gbps": round(b_sat, 3) if b_sat > 0 else None,
            "n_eff_lines": None,
            "l_sat_ns": None,
            "b_knee_20pct_gbps": None,
            "rho_knee_20pct": None,
            "b_knee_50pct_gbps": None,
            "rho_knee_50pct": None,
            "k_q_descriptive": None,
            "dram_write_rfo_factor": round(float(dram_write_rfo_factor), 2),
        }

    # Closed-loop MVA saturation estimate: in saturated region L(Z) ~ N_eff * 64 / B_sat - Z
    # 1 GB/s == 1 B/ns => N_eff [cache lines] = (L + Z) [ns] * B_sat [B/ns] / 64 [B/line]
    sat_n_vals = [
        ((lat + z_ns) * b_sat) / 64.0
        for bw, lat, z_ns in parsed
        if (bw / b_sat) >= 0.70 and lat > l0_ns * 1.05
    ]
    if not sat_n_vals:
        max_bw_pt = max(parsed, key=lambda t: t[0])
        sat_n_vals = [((max_bw_pt[1] + max_bw_pt[2]) * b_sat) / 64.0]
    sat_n_vals.sort()
    n_eff = _pct_sorted(sat_n_vals, 0.50)
    l_sat = max(l0_ns, (n_eff * 64.0) / b_sat)

    # Monotone envelope for empirical operational knees B_knee(delta)
    mono_curve: list[tuple[float, float]] = []
    running_lat = 0.0
    for bw, lat, _ in parsed:
        running_lat = max(running_lat, lat)
        mono_curve.append((bw, running_lat))

    b_k20 = _interp_knee_bw(mono_curve, l0_ns * 1.20)
    b_k50 = _interp_knee_bw(mono_curve, l0_ns * 1.50)

    # Descriptive open-loop slope k_q (secondary diagnostic only, interior 0.15 <= rho <= 0.90)
    kq_cands: list[float] = []
    for bw, lat, _ in parsed:
        rho = bw / b_sat
        if 0.15 <= rho <= 0.90 and lat > l0_ns:
            kq_cands.append(((lat / l0_ns) - 1.0) * (1.0 - rho) / rho)
    kq_desc = round(_pct_sorted(sorted(kq_cands), 0.50), 4) if kq_cands else None

    # Closed-loop fit R^2 on L(Z) = max(L_0, L_sat - Z); unloaded bw == 0 has Z = +inf -> pred = L_0
    mean_l = sum(t[1] for t in parsed) / float(len(parsed))
    ss_tot = sum((t[1] - mean_l) ** 2 for t in parsed)
    ss_res = sum(
        (t[1] - (l0_ns if t[0] <= 1e-6 else max(l0_ns, l_sat - t[2]))) ** 2
        for t in parsed
    )
    r2 = max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 1.0

    return {
        "ok": True,
        "l0_ns": round(l0_ns, 3),
        "b_sat_gbps": round(b_sat, 3),
        "n_eff_lines": round(n_eff, 2),
        "l_sat_ns": round(l_sat, 3),
        "b_knee_20pct_gbps": round(b_k20, 3) if b_k20 is not None else None,
        "rho_knee_20pct": round(b_k20 / b_sat, 4) if b_k20 is not None else None,
        "b_knee_50pct_gbps": round(b_k50, 3) if b_k50 is not None else None,
        "rho_knee_50pct": round(b_k50 / b_sat, 4) if b_k50 is not None else None,
        "k_q_descriptive": kq_desc,
        "closed_loop_r2": round(r2, 4),
        "dram_write_rfo_factor": round(float(dram_write_rfo_factor), 2),
    }


# ---------------------------------------------------------------------------
# 3. Split LogGP Model (CUDA Graph Replay vs Stream Burst)
# ---------------------------------------------------------------------------


def fit_loggp_split(
    probe4: dict[str, Any],
    *,
    pcie_pinned: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit separate Stream-burst and CUDA-Graph-replay LogGP parameters.

    Stream burst: T_stream(K) = o_s + (K - 1) * max(o_s, g_stream) + (L + o_r)
    Graph replay: T_graph(K)  = o_s_graph + (K - 1) * g_graph + (L + o_r)
    T_sync(n)     = o_s + (L + o_r) + max(0, n) * G  (consistent at n=0 and K=1).
    """
    o_s = _stat_val(probe4.get("empty_launch_host_submit_us"), "median", 0.0)
    t_single = _stat_val(probe4.get("empty_launch_single_sync_us"), "median", 0.0)
    burst_node = _stat_val(probe4.get("empty_launch_burst100_per_node_us"), "median", 0.0)
    graph_tot = _stat_val(probe4.get("cuda_graph_100_total_us"), "median", 0.0)
    graph_node = _stat_val(probe4.get("cuda_graph_100_per_node_us"), "median", 0.0)
    g_gpu_ev = _stat_val(probe4.get("gpu_event_stream_gap_us"), "median", 0.0)

    l_plus_or = max(0.0, t_single - o_s)
    g_stream = g_gpu_ev if g_gpu_ev > 1e-6 else burst_node

    # Fit T_graph(K) = intercept + (K - 1) * g_graph over graph_k_sweep if present
    sweep = probe4.get("graph_k_sweep") or []
    pts: list[tuple[float, float]] = []
    for row in sweep:
        if isinstance(row, dict):
            k_val = int(row.get("k_nodes", 0))
            tot_us = _stat_val(row.get("total_us"), "median", 0.0)
            if k_val >= 1 and tot_us > 0.0:
                pts.append((float(k_val - 1), tot_us))

    o_s_graph = 0.0
    g_graph = graph_node
    graph_r2 = None
    if len(pts) >= 2:
        n = float(len(pts))
        sx = sum(x for x, _ in pts)
        sy = sum(y for _, y in pts)
        sxx = sum(x * x for x, _ in pts)
        sxy = sum(x * y for x, y in pts)
        det = n * sxx - sx * sx
        if abs(det) > 1e-12:
            slope = max(0.0, (n * sxy - sx * sy) / det)
            intercept = max(0.0, (sxx * sy - sx * sxy) / det)
            g_graph = slope
            o_s_graph = max(0.0, intercept - l_plus_or)
            y_bar = sy / n
            ss_tot = sum((y - y_bar) ** 2 for _, y in pts)
            ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in pts)
            graph_r2 = round(max(0.0, 1.0 - ss_res / ss_tot), 5) if ss_tot > 1e-12 else 1.0
    elif graph_tot > 0.0:
        # Fallback from K=100 total when v1 profile lacks graph_k_sweep
        o_s_graph = max(0.0, min(o_s, graph_tot - l_plus_or))
        g_graph = max(0.0, (graph_tot - o_s_graph - l_plus_or) / 99.0) if graph_tot > (o_s_graph + l_plus_or) else graph_node

    beta_h2d = float((pcie_pinned or {}).get("h2d", {}).get("beta_gbps", 0.0)) if isinstance(pcie_pinned, dict) else 0.0
    beta_d2h = float((pcie_pinned or {}).get("d2h", {}).get("beta_gbps", 0.0)) if isinstance(pcie_pinned, dict) else 0.0
    g_h2d_ns_b = round(1.0 / beta_h2d, 5) if beta_h2d > 1e-6 else None
    g_d2h_ns_b = round(1.0 / beta_d2h, 5) if beta_d2h > 1e-6 else None

    cal = probe4.get("clock_align") or {}
    gt_step = cal.get("globaltimer_step_ns")
    identifiable = bool(gt_step is not None and float(gt_step) <= 64.0)

    return {
        "o_s_stream_us": round(o_s, 4),
        "g_stream_us": round(g_stream, 4),
        "o_s_graph_us": round(o_s_graph, 4),
        "g_graph_us": round(g_graph, 4),
        "graph_fit_r2": graph_r2,
        "l_plus_or_us": round(l_plus_or, 4),
        "t_single_sync_us": round(t_single, 4),
        "l_and_or_separately_identifiable": identifiable,
        "G_h2d_ns_per_byte": g_h2d_ns_b,
        "G_d2h_ns_per_byte": g_d2h_ns_b,
    }


def predict_loggp_burst_us(
    k_ops: int,
    *,
    o_s_stream_us: float,
    g_stream_us: float,
    o_s_graph_us: float,
    g_graph_us: float,
    l_plus_or_us: float,
    use_cuda_graph: bool = True,
    payload_bytes: float = 0.0,
    g_ns_per_byte: float = 0.0,
) -> float:
    """Predict K-op stream or CUDA Graph burst latency using audited split LogGP."""
    k = max(0, int(k_ops))
    if k == 0:
        return 0.0
    payload_us = (max(0.0, payload_bytes) * max(0.0, g_ns_per_byte)) / 1000.0
    if use_cuda_graph:
        return o_s_graph_us + float(k - 1) * max(g_graph_us, payload_us) + payload_us + l_plus_or_us
    inter = max(o_s_stream_us, g_stream_us + payload_us)
    return o_s_stream_us + float(k - 1) * inter + payload_us + l_plus_or_us


# ---------------------------------------------------------------------------
# 4. PCIe Gen3 128b/130b Wire-Efficiency & Active-Window Link Parser
# ---------------------------------------------------------------------------


def _parse_gt_s(speed_str: str | None) -> float | None:
    if not speed_str:
        return None
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*GT/s", str(speed_str), re.IGNORECASE)
    return float(m.group(1)) if m else None


def _parse_width(width_val: Any) -> int | None:
    if width_val is None:
        return None
    if isinstance(width_val, int):
        return width_val if width_val > 0 else None
    m = re.search(r"([0-9]+)", str(width_val))
    return int(m.group(1)) if m else None


def compute_pcie_wire_efficiency(
    link_info: dict[str, Any] | None,
    *,
    beta_h2d_gbps: float,
    beta_d2h_gbps: float,
) -> dict[str, Any]:
    """Compute exact PCIe line rate and Gen3 128b/130b TLP wire efficiency.

    Gen3 wire overhead per TLP = 4B STP (embeds 12-bit SeqNum, no END)
      + 12B (3DW) or 16B (4DW) hdr + 4B LCRC [+ 4B ECRC] = 20-24B (no ECRC), 24-28B (ECRC).
    Never claims MPS is identifiable from efficiency alone; MPS is null unless
    privileged extended config space (>= 256 B) was read.
    """
    info = link_info if isinstance(link_info, dict) else {}
    active_sampled = bool(info.get("active_window_sampled", False))
    cur_gt = _parse_gt_s(info.get("current_link_speed"))
    max_gt = _parse_gt_s(info.get("max_link_speed"))
    cur_w = _parse_width(info.get("current_link_width"))
    max_w = _parse_width(info.get("max_link_width"))

    # Guard against Gen1 2.5 GT/s ASPM idle trap when not sampled inside an active transfer
    if active_sampled and cur_gt is not None and cur_w is not None:
        eff_gt, eff_w, src = cur_gt, cur_w, "active_current_link"
    elif max_gt is not None and max_w is not None:
        eff_gt, eff_w, src = max_gt, max_w, "max_link_fallback"
    elif cur_gt is not None and cur_w is not None:
        eff_gt, eff_w, src = cur_gt, cur_w, "current_link_only"
    else:
        return {
            "line_rate_gbps": None,
            "encoding": None,
            "link_source": "unavailable",
            "tlp_efficiency_h2d": None,
            "tlp_efficiency_d2h": None,
            "gen3_mps128_ceil_3dw_gbps": None,
            "gen3_mps128_ceil_4dw_gbps": None,
            "gen3_mps256_ceil_4dw_gbps": None,
            "mps_bytes": info.get("mps_bytes"),
            "mps_identifiable": info.get("mps_bytes") is not None,
        }

    if eff_gt <= 5.5:
        enc_ratio, enc_name = 8.0 / 10.0, "8b/10b"
    else:
        enc_ratio, enc_name = 128.0 / 130.0, "128b/130b"

    line_rate = (eff_gt * enc_ratio * float(eff_w)) / 8.0
    eff_h2d = round(beta_h2d_gbps / line_rate, 4) if line_rate > 1e-6 and beta_h2d_gbps > 0 else None
    eff_d2h = round(beta_d2h_gbps / line_rate, 4) if line_rate > 1e-6 and beta_d2h_gbps > 0 else None

    # Exact Gen3+ framing: 4B STP + 12B(3DW)/16B(4DW) hdr + 4B LCRC = 20B / 24B (no ECRC)
    ceil_128_3dw = round(line_rate * (128.0 / (128.0 + 20.0)), 3)
    ceil_128_4dw = round(line_rate * (128.0 / (128.0 + 24.0)), 3)
    ceil_256_4dw = round(line_rate * (256.0 / (256.0 + 24.0)), 3)

    return {
        "line_rate_gbps": round(line_rate, 3),
        "link_gt_s": eff_gt,
        "link_width": eff_w,
        "encoding": enc_name,
        "link_source": src,
        "active_window_sampled": active_sampled,
        "tlp_efficiency_h2d": eff_h2d,
        "tlp_efficiency_d2h": eff_d2h,
        "gen3_mps128_ceil_3dw_gbps": ceil_128_3dw,
        "gen3_mps128_ceil_4dw_gbps": ceil_128_4dw,
        "gen3_mps256_ceil_4dw_gbps": ceil_256_4dw,
        "mps_bytes": info.get("mps_bytes"),
        "mps_identifiable": info.get("mps_bytes") is not None,
    }


# ---------------------------------------------------------------------------
# 5. 5-Entry Fixed-Window Overlap Tensor & Normalized E_mem Evaluator
# ---------------------------------------------------------------------------


def evaluate_overlap_tensor(
    tensor: dict[str, Any] | None,
    *,
    integrated: bool = False,
) -> dict[str, Any] | None:
    """Evaluate 5-entry fixed-window overlap tensor using normalized throughput E_tput & E_mem.

    Domain UMA vs discrete is decided STRICTLY by cudaDevAttrIntegrated (never alpha_p
    and never cudaDevAttrPageableMemoryAccess).
    """
    if not isinstance(tensor, dict) or not tensor.get("ok"):
        return None

    def _ratio(joint: float, solo: float) -> float:
        return round(joint / solo, 4) if solo > 1e-6 else 1.0

    def _entry_tput(ent: dict[str, Any] | None, keys: Sequence[str]) -> dict[str, Any] | None:
        if not isinstance(ent, dict) or not ent.get("ok"):
            return None
        ratios: dict[str, float] = {}
        for k in keys:
            solo = _stat_val(ent.get(f"{k}_solo_gbps"), "median", 0.0)
            joint = _stat_val(ent.get(f"{k}_joint_gbps"), "median", 0.0)
            ratios[f"k_{k}"] = _ratio(joint, solo)
        e_tput = round(sum(ratios.values()) / float(max(1, len(ratios))), 4)
        return {"e_tput": e_tput, **ratios}

    h2d_d2h = _entry_tput(tensor.get("h2d_d2h"), ("h2d", "d2h"))
    gpu_h2d = _entry_tput(tensor.get("gpu_mem_h2d"), ("gpu_mem", "h2d"))
    gpu_d2h = _entry_tput(tensor.get("gpu_mem_d2h"), ("gpu_mem", "d2h"))
    gpu_3way = _entry_tput(tensor.get("gpu_mem_h2d_d2h"), ("gpu_mem", "h2d", "d2h"))

    cg_raw = tensor.get("cpu_dram_gpu_vram")
    cpu_gpu_out: dict[str, Any] | None = None
    e_mem = 1.0
    s_ret = 2.0
    k_cg = 1.0
    k_gc = 1.0
    if isinstance(cg_raw, dict) and cg_raw.get("ok"):
        c_solo = _stat_val(cg_raw.get("cpu_dram_solo_gbps"), "median", 0.0)
        g_solo = _stat_val(cg_raw.get("gpu_vram_solo_gbps"), "median", 0.0)
        c_joint = _stat_val(cg_raw.get("cpu_dram_joint_gbps"), "median", 0.0)
        g_joint = _stat_val(cg_raw.get("gpu_vram_joint_gbps"), "median", 0.0)
        k_cg = _ratio(c_joint, c_solo)
        k_gc = _ratio(g_joint, g_solo)
        s_ret = round(k_cg + k_gc, 4)
        e_tput_cg = round(0.5 * (k_cg + k_gc), 4)
        denom = c_solo + g_solo
        e_mem = round((c_joint + g_joint) / denom, 4) if denom > 1e-6 else 1.0
        cpu_gpu_out = {
            "e_tput": e_tput_cg,
            "e_mem": e_mem,
            "s_ret": s_ret,
            "k_cpu_gpu": k_cg,
            "k_gpu_cpu": k_gc,
            "cpu_dram_solo_gbps": round(c_solo, 3),
            "gpu_vram_solo_gbps": round(g_solo, 3),
            "cpu_dram_joint_gbps": round(c_joint, 3),
            "gpu_vram_joint_gbps": round(g_joint, 3),
        }

    pools_independent = (not bool(integrated)) and (e_mem >= 0.85) and (min(k_cg, k_gc) >= 0.85)
    return {
        "h2d_d2h": h2d_d2h,
        "gpu_mem_h2d": gpu_h2d,
        "gpu_mem_d2h": gpu_d2h,
        "gpu_mem_h2d_d2h": gpu_3way,
        "cpu_dram_gpu_vram": cpu_gpu_out,
        "e_mem_cpu_gpu": e_mem,
        "s_ret_cpu_gpu": s_ret,
        "k_cpu_gpu": k_cg,
        "k_gpu_cpu": k_gc,
        "domain_is_uma": bool(integrated),
        "memory_pools_independent": pools_independent,
    }


# ---------------------------------------------------------------------------
# 6. World-Readable RAPL Constraints (0644) & Host Noise-Gating Readers
# ---------------------------------------------------------------------------


def _read_int_file(path: Path) -> int | None:
    try:
        if path.is_file():
            return int(path.read_text(encoding="utf-8", errors="ignore").strip())
    except (OSError, ValueError):
        pass
    return None


def read_rapl_constraints(rapl_root: Path | None = None) -> dict[str, Any]:
    """Read world-readable 0644 Intel RAPL PL1/PL2 power limits and PL1 averaging window."""
    base = rapl_root if rapl_root is not None else Path("/sys/class/powercap/intel-rapl:0")
    if not base.is_dir():
        return {
            "available": False,
            "domain_name": None,
            "pl1_w": None,
            "pl1_time_window_s": None,
            "pl2_w": None,
            "pl2_time_window_s": None,
        }
    name = None
    try:
        np = base / "name"
        if np.is_file():
            name = np.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        pass
    pl1_uw = _read_int_file(base / "constraint_0_power_limit_uw")
    pl1_tw_us = _read_int_file(base / "constraint_0_time_window_us")
    pl2_uw = _read_int_file(base / "constraint_1_power_limit_uw")
    pl2_tw_us = _read_int_file(base / "constraint_1_time_window_us")
    avail = any(v is not None for v in (pl1_uw, pl1_tw_us, pl2_uw, pl2_tw_us))
    return {
        "available": avail,
        "domain_name": name,
        "pl1_w": round(pl1_uw / 1e6, 2) if pl1_uw is not None else None,
        "pl1_time_window_s": round(pl1_tw_us / 1e6, 4) if pl1_tw_us is not None else None,
        "pl2_w": round(pl2_uw / 1e6, 2) if pl2_uw is not None else None,
        "pl2_time_window_s": round(pl2_tw_us / 1e6, 6) if pl2_tw_us is not None else None,
    }


def parse_proc_stat_steal_ticks(proc_stat_text: str) -> int | None:
    """Parse aggregate CPU steal ticks strictly from 0-indexed token 8 (split()[8])."""
    for line in proc_stat_text.splitlines():
        if line.startswith("cpu "):
            parts = line.split()
            if len(parts) > 8:
                try:
                    return int(parts[8])
                except ValueError:
                    return None
            return None
    return None


def read_proc_stat_steal_ticks() -> int | None:
    try:
        txt = Path("/proc/stat").read_text(encoding="utf-8", errors="ignore")
        return parse_proc_stat_steal_ticks(txt)
    except OSError:
        return None


def sample_host_hygiene_sysctls() -> dict[str, Any]:
    """Snapshot runtime-detected kernel sysctls affecting PMU and preemption visibility."""
    paranoid = _read_int_file(Path("/proc/sys/kernel/perf_event_paranoid"))
    schedstats = _read_int_file(Path("/proc/sys/kernel/sched_schedstats"))
    nmi_wd = _read_int_file(Path("/proc/sys/kernel/nmi_watchdog"))
    steal = read_proc_stat_steal_ticks()
    psi_avail = Path("/proc/pressure/cpu").is_file()
    return {
        "perf_event_paranoid": paranoid,
        "sched_schedstats": schedstats,
        "schedstats_enabled": bool(schedstats == 1),
        "nmi_watchdog": nmi_wd,
        "proc_stat_steal_ticks": steal,
        "psi_cpu_available": psi_avail,
        "rapl_constraints": read_rapl_constraints(),
    }


# ---------------------------------------------------------------------------
# 7. Single-Exponential Short-Horizon Cooldown Helper (No 15s Prony tau_2!)
# ---------------------------------------------------------------------------


def fit_cooldown_single_exp(
    times_s: Sequence[float],
    temps_c: Sequence[float],
) -> dict[str, Any]:
    """Fit single effective tau_cool with T_inf free over short cooldown windows.

    Explicitly marks tau2_identifiable=False unless window >= 180 s (never Prony on 15s).
    """
    n = min(len(times_s), len(temps_c))
    pts = [
        (float(times_s[i]), float(temps_c[i]))
        for i in range(n)
        if math.isfinite(float(times_s[i])) and math.isfinite(float(temps_c[i]))
    ]
    if len(pts) < 4:
        return {
            "ok": False,
            "tau_cool_fast_s": None,
            "t_inf_est_c": None,
            "delta_t_cool_c": None,
            "window_s": 0.0,
            "tau2_identifiable": False,
        }
    t0 = pts[0][0]
    rel = [(t - t0, tc) for t, tc in pts]
    span = rel[-1][0]
    t_start = rel[0][1]
    t_end = rel[-1][1]
    delta_t = t_start - t_end
    if span <= 1.0 or delta_t < 1.5:
        return {
            "ok": False,
            "tau_cool_fast_s": None,
            "t_inf_est_c": round(t_end, 2),
            "delta_t_cool_c": round(delta_t, 2),
            "window_s": round(span, 2),
            "tau2_identifiable": span >= 180.0,
        }

    # Grid search tau in [1.0, 120.0] s solving exact linear LS for (T_inf, A) per tau
    best_sse = float("inf")
    best_tau = 15.0
    best_tinf = t_end
    best_a = delta_t
    for step in range(1, 121):
        tau = float(step)
        es = [math.exp(-t / tau) for t, _ in rel]
        m = float(len(rel))
        se = sum(es)
        see = sum(e * e for e in es)
        sy = sum(y for _, y in rel)
        sey = sum(e * y for e, (_, y) in zip(es, rel))
        det = m * see - se * se
        if abs(det) < 1e-12:
            continue
        a_est = (m * sey - se * sy) / det
        tinf_est = (see * sy - se * sey) / det
        if a_est <= 0.0:
            continue
        sse = sum((y - (tinf_est + a_est * e)) ** 2 for e, (_, y) in zip(es, rel))
        if sse < best_sse:
            best_sse, best_tau, best_tinf, best_a = sse, tau, tinf_est, a_est

    return {
        "ok": True,
        "tau_cool_fast_s": round(best_tau, 2),
        "t_inf_est_c": round(best_tinf, 2),
        "amp_c": round(best_a, 2),
        "delta_t_cool_c": round(delta_t, 2),
        "window_s": round(span, 2),
        "tau2_identifiable": span >= 180.0,
    }


# ---------------------------------------------------------------------------
# 8. Non-Root ctypes libnvidia-ml.so.1 Sidecar & Throttle Classifier
# ---------------------------------------------------------------------------


class _NvmlUtilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _NvmlMemoryV1(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class _NvmlMemoryV2(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint),
        ("total", ctypes.c_ulonglong),
        ("reserved", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlViolationTime(ctypes.Structure):
    _fields_ = [("referenceTime", ctypes.c_ulonglong), ("violationTime", ctypes.c_ulonglong)]


def classify_nvml_throttle_window(
    reason_samples: Sequence[int],
    *,
    supported_mask: int | None = None,
    sm_clocks_mhz: Sequence[float] = (),
    thermal_violation_ns_delta: int | None = None,
    power_violation_ns_delta: int | None = None,
) -> dict[str, Any]:
    """Classify NVML throttle bitmasks without false-rejecting SwPowerCap (0x04) or 1-sample 0x08.

    Rules from cross-model audits:
      - Mask against supported_mask if known; exclude GpuIdle (0x1) & AppClocks (0x2).
      - SwPowerCap (0x04) is a label (normal saturating GEMV operating point), NOT a hard fault.
      - HwSlowdown (0x08) is debounced across >= 2 consecutive steady-state samples.
      - Hard faults: SwThermal (0x20) | HwThermal (0x40) | HwPowerBrake (0x80) = 0xE0.
      - Non-stationarity (change in debounced reason set) or thermal_violation_ns_delta > 0 flags drift.
    """
    mask_sup = int(supported_mask) if (supported_mask is not None and int(supported_mask) > 0) else 0xFFFFFFFFFFFFFFFF
    cleaned = [(int(r) & mask_sup & NVML_REASON_THROTTLE_0XEC) for r in reason_samples]
    union_mask = 0
    for r in cleaned:
        union_mask |= r

    # >= 2 consecutive sample debounce for 0x08 (HwSlowdown)
    hw_slow_consec = 0
    hw_slow_debounced = False
    debounced_seq: list[int] = []
    for r in cleaned:
        if r & NVML_REASON_HW_SLOWDOWN:
            hw_slow_consec += 1
            if hw_slow_consec >= 2:
                hw_slow_debounced = True
        else:
            hw_slow_consec = 0
    for i, r in enumerate(cleaned):
        has_08 = bool(r & NVML_REASON_HW_SLOWDOWN)
        prev_08 = bool(i > 0 and (cleaned[i - 1] & NVML_REASON_HW_SLOWDOWN))
        next_08 = bool(i + 1 < len(cleaned) and (cleaned[i + 1] & NVML_REASON_HW_SLOWDOWN))
        keep_08 = has_08 and (prev_08 or next_08)
        eff_r = (r & ~NVML_REASON_HW_SLOWDOWN) | (NVML_REASON_HW_SLOWDOWN if keep_08 else 0)
        debounced_seq.append(eff_r)

    debounced_union = 0
    for r in debounced_seq:
        debounced_union |= r

    hard_fault = bool((debounced_union & NVML_REASON_HARD_FAULT_MASK) != 0)
    sw_power_cap = bool((debounced_union & NVML_REASON_SW_POWER_CAP) != 0)
    reason_set_changed = len(set(debounced_seq)) > 1 if debounced_seq else False
    therm_viol_hit = bool(thermal_violation_ns_delta is not None and thermal_violation_ns_delta > 0)

    # Clock CV% across steady samples
    clk_vals = [float(c) for c in sm_clocks_mhz if math.isfinite(float(c)) and float(c) > 0.0]
    sm_clk_cv_pct = None
    if len(clk_vals) >= 2:
        mu = sum(clk_vals) / float(len(clk_vals))
        var = sum((c - mu) ** 2 for c in clk_vals) / float(len(clk_vals) - 1)
        sm_clk_cv_pct = round(100.0 * math.sqrt(max(0.0, var)) / max(1e-9, mu), 3)

    dvfs_drift = bool(hard_fault or therm_viol_hit or (reason_set_changed and (hw_slow_debounced or hard_fault)))
    return {
        "throttle_bitmask_union": union_mask,
        "throttle_bitmask_debounced": debounced_union,
        "throttle_bitmask_hex": f"0x{debounced_union:x}",
        "sw_power_cap_seen": sw_power_cap,
        "hw_slowdown_debounced": hw_slow_debounced,
        "hard_fault_detected": hard_fault,
        "reason_set_changed": reason_set_changed,
        "thermal_violation_ns_delta": thermal_violation_ns_delta,
        "power_violation_ns_delta": power_violation_ns_delta,
        "sm_clock_cv_pct": sm_clk_cv_pct,
        "dvfs_drift_detected": dvfs_drift,
    }


class NvmlSidecar:
    """Zero-dependency ctypes wrapper around libnvidia-ml.so.1 using dedicated NVML calls."""

    def __init__(self, device_index: int = 0) -> None:
        self.device_index = int(device_index)
        self._lib: Any = None
        self._handle: ctypes.c_void_p | None = None
        self._initialized = False
        self.supported_reasons_mask: int | None = None

    @property
    def available(self) -> bool:
        return self._initialized and self._handle is not None

    def open(self) -> bool:
        if self._initialized:
            return self.available
        for libname in ("libnvidia-ml.so.1", "libnvidia-ml.so"):
            try:
                self._lib = ctypes.CDLL(libname)
                break
            except OSError:
                continue
        if self._lib is None:
            return False
        try:
            init_fn = getattr(self._lib, "nvmlInit_v2", None) or getattr(self._lib, "nvmlInit", None)
            if init_fn is None or init_fn() != 0:
                return False
            self._initialized = True
            get_h = getattr(self._lib, "nvmlDeviceGetHandleByIndex_v2", None) or getattr(
                self._lib, "nvmlDeviceGetHandleByIndex", None
            )
            if get_h is None:
                self.close()
                return False
            handle = ctypes.c_void_p()
            if get_h(ctypes.c_uint(self.device_index), ctypes.byref(handle)) != 0:
                self.close()
                return False
            self._handle = handle
            sup_fn = getattr(self._lib, "nvmlDeviceGetSupportedClocksEventReasons", None) or getattr(
                self._lib, "nvmlDeviceGetSupportedClocksThrottleReasons", None
            )
            if sup_fn is not None:
                mask = ctypes.c_ulonglong(0)
                if sup_fn(self._handle, ctypes.byref(mask)) == 0:
                    self.supported_reasons_mask = int(mask.value)
            return True
        except Exception:
            self.close()
            return False

    def close(self) -> None:
        if self._initialized and self._lib is not None:
            try:
                shut = getattr(self._lib, "nvmlShutdown", None)
                if shut is not None:
                    shut()
            except Exception:
                pass
        self._initialized = False
        self._handle = None

    def violation_snapshot(self) -> dict[str, int | None]:
        out: dict[str, int | None] = {"power_violation_ns": None, "thermal_violation_ns": None}
        if not self.available or self._lib is None:
            return out
        fn = getattr(self._lib, "nvmlDeviceGetViolationStatus", None)
        if fn is None:
            return out
        for key, pol in (("power_violation_ns", NVML_PERF_POLICY_POWER), ("thermal_violation_ns", NVML_PERF_POLICY_THERMAL)):
            vt = _NvmlViolationTime()
            try:
                if fn(self._handle, ctypes.c_int(pol), ctypes.byref(vt)) == 0:
                    out[key] = int(vt.violationTime)
            except Exception:
                pass
        return out

    def sample(self) -> dict[str, Any]:
        """Take one dedicated-API NVML snapshot; unsupported/vGPU fields return None."""
        out: dict[str, Any] = {
            "gpu_clock_sm_mhz": None,
            "gpu_clock_mem_mhz": None,
            "gpu_max_clock_sm_mhz": None,
            "gpu_max_clock_mem_mhz": None,
            "gpu_temp_c": None,
            "gpu_power_w": None,
            "gpu_energy_mj": None,
            "clocks_event_reasons": None,
            "pcie_tx_kbps": None,
            "pcie_rx_kbps": None,
            "gpu_util_pct": None,
            "mem_util_pct": None,
            "mem_used_mib": None,
            "mem_free_mib": None,
        }
        if not self.available or self._lib is None:
            return out

        uval = ctypes.c_uint(0)
        clk_fn = getattr(self._lib, "nvmlDeviceGetClockInfo", None)
        if clk_fn is not None:
            if clk_fn(self._handle, ctypes.c_int(NVML_CLOCK_SM), ctypes.byref(uval)) == 0:
                out["gpu_clock_sm_mhz"] = float(uval.value)
            if clk_fn(self._handle, ctypes.c_int(NVML_CLOCK_MEM), ctypes.byref(uval)) == 0:
                out["gpu_clock_mem_mhz"] = float(uval.value)

        mclk_fn = getattr(self._lib, "nvmlDeviceGetMaxClockInfo", None)
        if mclk_fn is not None:
            if mclk_fn(self._handle, ctypes.c_int(NVML_CLOCK_SM), ctypes.byref(uval)) == 0:
                out["gpu_max_clock_sm_mhz"] = float(uval.value)
            if mclk_fn(self._handle, ctypes.c_int(NVML_CLOCK_MEM), ctypes.byref(uval)) == 0:
                out["gpu_max_clock_mem_mhz"] = float(uval.value)

        tmp_fn = getattr(self._lib, "nvmlDeviceGetTemperature", None)
        if tmp_fn is not None and tmp_fn(self._handle, ctypes.c_int(NVML_TEMPERATURE_GPU), ctypes.byref(uval)) == 0:
            out["gpu_temp_c"] = float(uval.value)

        pwr_fn = getattr(self._lib, "nvmlDeviceGetPowerUsage", None)
        if pwr_fn is not None and pwr_fn(self._handle, ctypes.byref(uval)) == 0:
            out["gpu_power_w"] = round(float(uval.value) / 1000.0, 3)

        en_fn = getattr(self._lib, "nvmlDeviceGetTotalEnergyConsumption", None)
        if en_fn is not None:
            ull = ctypes.c_ulonglong(0)
            if en_fn(self._handle, ctypes.byref(ull)) == 0:
                out["gpu_energy_mj"] = int(ull.value)

        rsn_fn = getattr(self._lib, "nvmlDeviceGetCurrentClocksEventReasons", None) or getattr(
            self._lib, "nvmlDeviceGetCurrentClocksThrottleReasons", None
        )
        if rsn_fn is not None:
            ull = ctypes.c_ulonglong(0)
            if rsn_fn(self._handle, ctypes.byref(ull)) == 0:
                out["clocks_event_reasons"] = int(ull.value)

        # vGPU-guarded PCIe throughput (20 ms rolling window, KB/s)
        pcie_fn = getattr(self._lib, "nvmlDeviceGetPcieThroughput", None)
        if pcie_fn is not None:
            if pcie_fn(self._handle, ctypes.c_int(NVML_PCIE_UTIL_TX_BYTES), ctypes.byref(uval)) == 0:
                out["pcie_tx_kbps"] = int(uval.value)
            if pcie_fn(self._handle, ctypes.c_int(NVML_PCIE_UTIL_RX_BYTES), ctypes.byref(uval)) == 0:
                out["pcie_rx_kbps"] = int(uval.value)

        util_fn = getattr(self._lib, "nvmlDeviceGetUtilizationRates", None)
        if util_fn is not None:
            ut = _NvmlUtilization()
            if util_fn(self._handle, ctypes.byref(ut)) == 0:
                out["gpu_util_pct"] = int(ut.gpu)
                out["mem_util_pct"] = int(ut.memory)

        # MemoryInfo_v2 with explicit version header + v1 fallback
        mem2_fn = getattr(self._lib, "nvmlDeviceGetMemoryInfo_v2", None)
        mem_ok = False
        if mem2_fn is not None:
            m2 = _NvmlMemoryV2()
            m2.version = (2 << 24) | ctypes.sizeof(_NvmlMemoryV2)
            if mem2_fn(self._handle, ctypes.byref(m2)) == 0:
                out["mem_used_mib"] = round(float(m2.used) / (1024.0 * 1024.0), 2)
                out["mem_free_mib"] = round(float(m2.free) / (1024.0 * 1024.0), 2)
                mem_ok = True
        if not mem_ok:
            mem1_fn = getattr(self._lib, "nvmlDeviceGetMemoryInfo", None)
            if mem1_fn is not None:
                m1 = _NvmlMemoryV1()
                if mem1_fn(self._handle, ctypes.byref(m1)) == 0:
                    out["mem_used_mib"] = round(float(m1.used) / (1024.0 * 1024.0), 2)
                    out["mem_free_mib"] = round(float(m1.free) / (1024.0 * 1024.0), 2)
        return out


# ---------------------------------------------------------------------------
# 9. System Model v3.4 Layer-0 Micro-Probes (Slice M2: omp_barrier, small_op_floor, eta_q_anchors)
# ---------------------------------------------------------------------------

OMP_BARRIER_PROBE_CPP = r'''// Orion Layer-0 v3.4 Micro-Probe 1: CPU OpenMP / Thread Split Barrier Latency (us)
// Build: g++ -O3 -std=c++17 -fopenmp omp_barrier_probe.cpp -o omp_barrier_probe
// Fallback (no OpenMP): g++ -O3 -std=c++17 -pthread omp_barrier_probe.cpp -o omp_barrier_probe
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <thread>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

static inline double now_us() {
#if !defined(_WIN32) && defined(CLOCK_MONOTONIC_RAW)
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
#else
    auto now = std::chrono::steady_clock::now().time_since_epoch();
    return (double)std::chrono::duration_cast<std::chrono::nanoseconds>(now).count() * 1e-3;
#endif
}

int main(int argc, char** argv) {
    int n_threads = (argc > 1) ? std::atoi(argv[1]) : 6;
    int n_samples = (argc > 2) ? std::atoi(argv[2]) : 21;
    int iters = (argc > 3) ? std::atoi(argv[3]) : 200;
    if (n_threads < 1) n_threads = 1;
    if (n_samples < 3) n_samples = 3;
    if (iters < 10) iters = 10;

    std::vector<double> samples;
    samples.reserve((size_t)n_samples);
    int sink = 0;

#ifdef _OPENMP
    omp_set_num_threads(n_threads);
    // Warmup thread pool and barrier ring
    for (int w = 0; w < 20; ++w) {
        #pragma omp parallel reduction(+:sink)
        {
            sink += omp_get_thread_num();
        }
    }
    for (int s = 0; s < n_samples; ++s) {
        double t0 = now_us();
        for (int i = 0; i < iters; ++i) {
            #pragma omp parallel reduction(+:sink)
            {
                sink += (omp_get_thread_num() & 1);
            }
        }
        double t1 = now_us();
        samples.push_back((t1 - t0) / (double)iters);
    }
    const char* method = "openmp_fork_join";
#else
    std::atomic<int> phase{0};
    std::atomic<int> arrived{0};
    std::atomic<bool> stop{false};
    std::vector<std::thread> workers;
    for (int t = 1; t < n_threads; ++t) {
        workers.emplace_back([&, t]() {
            int local_phase = 0;
            while (!stop.load(std::memory_order_acquire)) {
                int p = phase.load(std::memory_order_acquire);
                if (p != local_phase) {
                    local_phase = p;
                    arrived.fetch_add(1, std::memory_order_release);
                }
            }
        });
    }
    int cur_phase = 0;
    for (int s = 0; s < n_samples; ++s) {
        double t0 = now_us();
        for (int i = 0; i < iters; ++i) {
            arrived.store(0, std::memory_order_relaxed);
            phase.store(++cur_phase, std::memory_order_release);
            while (arrived.load(std::memory_order_acquire) < n_threads - 1) {}
        }
        double t1 = now_us();
        samples.push_back((t1 - t0) / (double)iters);
    }
    stop.store(true, std::memory_order_release);
    for (auto& w : workers) w.join();
    const char* method = "atomic_spin_barrier";
#endif

    std::printf(
        "{\"mode\": \"omp_barrier_probe\", \"method\": \"%s\", \"threads\": %d, "
        "\"iters_per_sample\": %d, \"sink\": %d, \"samples_us\": [",
        method, n_threads, iters, (int)sink
    );
    for (size_t i = 0; i < samples.size(); ++i) {
        std::printf("%s%.4f", (i > 0 ? ", " : ""), samples[i]);
    }
    std::printf("]}\n");
    return 0;
}
'''


def fit_omp_barrier_us(
    samples_us: Sequence[float],
    *,
    threads: int = 0,
    method: str = "unknown",
    provenance: str | None = None,
    fallback_used: bool | None = None,
    fallback_warning: str | None = None,
) -> dict[str, Any]:
    """Summarize Layer-0 CPU split/OpenMP barrier latency samples (us) with exact binomial CI."""
    clean = [float(x) for x in samples_us if math.isfinite(float(x)) and float(x) >= 0.0]
    m_str = str(method)
    eff_fb = (
        bool(fallback_used)
        if fallback_used is not None
        else (m_str == "python_threading_barrier")
    )
    eff_prov = provenance or (
        "python_gil_futex_fallback"
        if m_str == "python_threading_barrier"
        else ("native_openmp_cpp" if "openmp" in m_str else "native_cpp")
    )
    if not clean:
        return {
            "ok": False,
            "omp_barrier_us": None,
            "p10_us": None,
            "iqr_us": None,
            "median_ci_lo": None,
            "median_ci_hi": None,
            "n_samples": 0,
            "threads": int(threads),
            "method": m_str,
            "provenance": eff_prov,
            "fallback_used": eff_fb,
            "fallback_warning": fallback_warning,
        }
    st = summarize_samples_v2(clean)
    return {
        "ok": True,
        "omp_barrier_us": st["median"],
        "p10_us": st["p10"],
        "iqr_us": st["iqr"],
        "median_ci_lo": st["median_ci_lo"],
        "median_ci_hi": st["median_ci_hi"],
        "median_ci_level": st["median_ci_level"],
        "n_samples": st["n"],
        "threads": int(threads),
        "method": m_str,
        "provenance": eff_prov,
        "fallback_used": eff_fb,
        "fallback_warning": fallback_warning,
    }


def parse_omp_barrier_probe(stdout_text: str) -> dict[str, Any]:
    """Parse JSON stdout emitted by OMP_BARRIER_PROBE_CPP and fit omp_barrier_us."""
    for line in stdout_text.splitlines():
        s = line.strip()
        if not s or not s.startswith("{"):
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict) or obj.get("mode") != "omp_barrier_probe":
            continue
        samples = obj.get("samples_us")
        if isinstance(samples, list) and samples:
            meth = str(obj.get("method", "omp_barrier_probe"))
            return fit_omp_barrier_us(
                samples,
                threads=int(obj.get("threads", 0) or 0),
                method=meth,
                provenance="native_openmp_cpp" if "openmp" in meth else "native_pthread_cpp",
                fallback_used=False,
            )
    return fit_omp_barrier_us([], threads=0, method="parse_failed", provenance="parse_failed", fallback_used=True)


def _find_omp_cxx() -> str | None:
    import shutil as _shutil

    for env_key in ("ORION_CXX", "ORION_CCBIN", "CXX"):
        val = os.environ.get(env_key, "").strip()
        if val and (Path(val).is_file() or _shutil.which(val)):
            return val
    for name in ("g++", "clang++", "c++"):
        found = _shutil.which(name)
        if found:
            return found
    return None


def _run_native_omp_barrier_probe(
    n_threads: int,
    n_samples: int,
    iters_per_sample: int,
    *,
    cache_dir: str | Path | None = None,
    cxx_compiler: str | None = None,
) -> dict[str, Any] | None:
    """Compile and execute native C++ OpenMP (or pthread) barrier probe (pure CPU, 0% GPU)."""
    import hashlib as _hashlib
    import stat as _stat
    import subprocess as _subprocess
    import tempfile as _tempfile

    def _validate_omp_cache_dir(cdir: Path) -> Path:
        if cdir.is_symlink():
            raise PermissionError(f"Refusing to use symlinked cache directory: {cdir}")
        for anc in cdir.parents:
            if anc.is_symlink() and not (os.name == "posix" and str(anc) in ("/tmp", "/var", "/etc")):
                raise PermissionError(f"Refusing to traverse symlinked cache ancestor: {anc}")
        existed = cdir.exists()
        cdir.mkdir(mode=0o700, parents=True, exist_ok=True)
        st = cdir.lstat()
        if _stat.S_ISLNK(st.st_mode) or not _stat.S_ISDIR(st.st_mode):
            raise PermissionError(f"Cache path is not a regular directory: {cdir}")
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise PermissionError(f"Cache directory {cdir} is not owned by uid={os.getuid()}")
        if os.name != "nt" and (st.st_mode & 0o022) != 0:
            raise PermissionError(f"Cache directory {cdir} has insecure group/world write permissions: {oct(st.st_mode)}")
        if not existed:
            try:
                os.chmod(cdir, 0o700)
            except OSError:
                pass
        return cdir

    cxx = cxx_compiler or _find_omp_cxx()
    if not cxx:
        return None
    src_hash = _hashlib.sha256(OMP_BARRIER_PROBE_CPP.encode("utf-8")).hexdigest()[:16]
    key = _hashlib.sha256(f"{src_hash}|{cxx}".encode("utf-8")).hexdigest()[:16]

    tmp_ctx = None
    if cache_dir is not None:
        work_dir = _validate_omp_cache_dir(Path(cache_dir))
    else:
        xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
        cand_cache = (Path(xdg) if xdg else (Path.home() / ".cache")) / "rooflab" / "omp_probe"
        try:
            work_dir = _validate_omp_cache_dir(cand_cache)
        except PermissionError:
            raise
        except OSError:
            tmp_ctx = _tempfile.TemporaryDirectory()
            work_dir = Path(tmp_ctx.name)

    try:
        exe_suf = ".exe" if os.name == "nt" else ""
        bin_omp = work_dir / f"omp_barrier_probe_omp_{key}{exe_suf}"
        bin_pth = work_dir / f"omp_barrier_probe_pth_{key}{exe_suf}"
        src_file = work_dir / f"omp_barrier_probe_{src_hash}.cpp"
        if bin_omp.is_symlink() or bin_pth.is_symlink() or src_file.is_symlink():
            raise PermissionError(f"Refusing to execute or overwrite symlink in cache directory: {work_dir}")
        chosen_bin: Path | None = None
        used_omp = False

        if bin_omp.is_file() and os.access(bin_omp, os.X_OK):
            chosen_bin = bin_omp
            used_omp = True
        else:
            if not src_file.is_file():
                sfd, tmp_src_s = _tempfile.mkstemp(dir=str(work_dir), prefix=f".omp_src_{os.getpid()}_", suffix=".cpp")
                tmp_src = Path(tmp_src_s)
                try:
                    with os.fdopen(sfd, "w", encoding="utf-8") as fh:
                        fh.write(OMP_BARRIER_PROBE_CPP)
                    os.replace(str(tmp_src), str(src_file))
                except Exception:
                    tmp_src.unlink(missing_ok=True)
                    raise
            tmp_suf = ".exe" if os.name == "nt" else ".tmp"
            bfd, tmp_out_s = _tempfile.mkstemp(dir=str(work_dir), prefix=f".omp_barrier_{os.getpid()}_", suffix=tmp_suf)
            os.close(bfd)
            tmp_out = Path(tmp_out_s)
            compile_env = dict(os.environ)
            if Path("/usr/bin/as").is_file():
                compile_env["PATH"] = "/usr/bin:/bin:" + compile_env.get("PATH", "")
            res_omp = _subprocess.run(
                [cxx, "-O3", "-std=c++17", "-fopenmp", str(src_file), "-o", str(tmp_out)],
                stdin=_subprocess.DEVNULL,
                capture_output=True,
                text=True,
                env=compile_env,
                timeout=30,
                check=False,
            )
            if res_omp.returncode == 0 and tmp_out.is_file():
                os.chmod(tmp_out, 0o755)
                os.replace(str(tmp_out), str(bin_omp))
                chosen_bin = bin_omp
                used_omp = True
            else:
                tmp_out.unlink(missing_ok=True)
                if bin_pth.is_file() and os.access(bin_pth, os.X_OK):
                    chosen_bin = bin_pth
                else:
                    pfd, tmp_out2_s = _tempfile.mkstemp(dir=str(work_dir), prefix=f".omp_barrier_{os.getpid()}_", suffix=tmp_suf)
                    os.close(pfd)
                    tmp_out = Path(tmp_out2_s)
                    res_pth = _subprocess.run(
                        [cxx, "-O3", "-std=c++17", "-pthread", str(src_file), "-o", str(tmp_out)],
                        stdin=_subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        env=compile_env,
                        timeout=30,
                        check=False,
                    )
                    if res_pth.returncode == 0 and tmp_out.is_file():
                        os.chmod(tmp_out, 0o755)
                        os.replace(str(tmp_out), str(bin_pth))
                        chosen_bin = bin_pth
                    else:
                        tmp_out.unlink(missing_ok=True)

        if chosen_bin is None:
            return None

        run_res = _subprocess.run(
            [str(chosen_bin), str(n_threads), str(n_samples), str(iters_per_sample)],
            stdin=_subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if run_res.returncode != 0 or not run_res.stdout.strip():
            return None
        parsed = parse_omp_barrier_probe(run_res.stdout)
        if not parsed.get("ok"):
            return None
        parsed["compiler"] = cxx
        parsed["openmp_enabled"] = used_omp
        parsed["provenance"] = "native_openmp_cpp" if used_omp else "native_pthread_cpp"
        parsed["fallback_used"] = not used_omp
        if not used_omp:
            parsed["fallback_warning"] = "Compiler lacked -fopenmp; fell back to C++ atomic spin barrier."
        return parsed
    except Exception:
        return None
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def measure_cpu_omp_barrier_us(
    *,
    n_threads: int | None = None,
    n_samples: int = 15,
    iters_per_sample: int = 100,
    warmup: int = 3,
    prefer_native_omp: bool = True,
    cache_dir: str | Path | None = None,
    cxx_compiler: str | None = None,
) -> dict[str, Any]:
    """Pure-CPU, zero-GPU OpenMP barrier micro-probe (compiles native -fopenmp C++ first).

    Falls back to Python threading.Barrier ONLY when no C++ compiler is available (or
    prefer_native_omp=False), marking provenance='python_gil_futex_fallback' and
    fallback_used=True so GIL/futex overhead is never silently conflated with libgomp.
    """
    n_cpu = os.cpu_count() or 2
    t_cnt = max(2, int(n_threads) if n_threads is not None else min(6, max(2, n_cpu // 2)))
    s_cnt = max(3, int(n_samples))
    iters = max(10, int(iters_per_sample))
    warm = max(0, int(warmup))

    if prefer_native_omp:
        native = _run_native_omp_barrier_probe(
            t_cnt,
            s_cnt,
            iters,
            cache_dir=cache_dir,
            cxx_compiler=cxx_compiler,
        )
        if native is not None:
            return native

    total_rounds = (warm + s_cnt) * iters
    barrier = threading.Barrier(t_cnt)

    def _worker() -> None:
        for _ in range(total_rounds):
            barrier.wait()

    workers = [threading.Thread(target=_worker, daemon=True) for _ in range(t_cnt - 1)]
    for w in workers:
        w.start()

    samples_us: list[float] = []
    try:
        for _ in range(warm * iters):
            barrier.wait()
        for _ in range(s_cnt):
            t0 = time.perf_counter_ns()
            for _ in range(iters):
                barrier.wait()
            dt_ns = time.perf_counter_ns() - t0
            samples_us.append((float(dt_ns) / 1000.0) / float(iters))
    finally:
        for w in workers:
            w.join(timeout=5.0)

    return fit_omp_barrier_us(
        samples_us,
        threads=t_cnt,
        method="python_threading_barrier",
        provenance="python_gil_futex_fallback",
        fallback_used=True,
        fallback_warning=(
            "Native OpenMP C++ compiler unavailable or disabled; Python threading.Barrier "
            "measures CPython GIL/futex overhead rather than libgomp barrier latency."
        ),
    )


def fit_small_op_floor_us(
    chain_samples_us: Sequence[float],
    *,
    ops_per_chain: int = 64,
    graph_launch_overhead_us: float = 0.0,
    op_mix: str = "rmsnorm_rope_silu",
) -> dict[str, Any]:
    """Fit per-op non-GEMM GPU execution floor T_nOL (small_op_floor_us) from chain samples."""
    n_ops = max(1, int(ops_per_chain))
    ovh = max(0.0, float(graph_launch_overhead_us))
    per_op = [
        max(0.0, (float(x) - ovh) / float(n_ops))
        for x in chain_samples_us
        if math.isfinite(float(x)) and float(x) > 0.0
    ]
    if not per_op:
        return {
            "ok": False,
            "small_op_floor_us": None,
            "p10_us": None,
            "iqr_us": None,
            "median_ci_lo": None,
            "median_ci_hi": None,
            "n_samples": 0,
            "ops_per_chain": n_ops,
            "graph_launch_overhead_us": round(ovh, 4),
            "op_mix": str(op_mix),
        }
    st = summarize_samples_v2(per_op)
    return {
        "ok": True,
        "small_op_floor_us": st["median"],
        "p10_us": st["p10"],
        "iqr_us": st["iqr"],
        "median_ci_lo": st["median_ci_lo"],
        "median_ci_hi": st["median_ci_hi"],
        "median_ci_level": st["median_ci_level"],
        "n_samples": st["n"],
        "ops_per_chain": n_ops,
        "graph_launch_overhead_us": round(ovh, 4),
        "op_mix": str(op_mix),
    }


def _norm_probe_quant(raw_q: str) -> str:
    q = str(raw_q or "").strip().upper()
    if q in ("F32", "FP32"):
        return "FP32"
    if "Q8" in q:
        return "Q8_0"
    if "Q6_K" in q or "Q6K" in q:
        return "Q6_K"
    if "Q4_K" in q or "Q4K" in q or "Q5_K" in q or "Q5K" in q:
        return "Q4_K"
    if "Q4_0" in q or "Q4_1" in q or "IQ4" in q:
        return "Q4_0"
    return q or "Q4_K"


def fit_eta_q_anchors(
    records: Sequence[dict[str, Any]],
    *,
    peak_vram_bw_gbps: float,
) -> dict[str, Any]:
    """Fit measured Cold-L2 B={1, 4, 8} quantized GEMV/MMQ bandwidth attainment anchors."""
    peak_bw = float(peak_vram_bw_gbps)
    if not math.isfinite(peak_bw) or peak_bw <= 0.1:
        return {
            "ok": False,
            "peak_vram_bw_gbps": 0.0,
            "anchors": {},
            "anchor_tuples": [],
            "quants_covered": [],
            "batches_covered": [],
        }

    grouped: dict[tuple[str, int], list[float]] = {}
    for rec in records:
        if not isinstance(rec, dict):
            continue
        q_raw = rec.get("quant", rec.get("quant_type"))
        b_raw = rec.get("batch_size", rec.get("batch", rec.get("b")))
        if q_raw is None or b_raw is None:
            continue
        try:
            b_int = int(b_raw)
        except (TypeError, ValueError):
            continue
        if b_int < 1:
            continue

        bw_ach: float | None = None
        if rec.get("achieved_bw_gbps") is not None:
            val = float(rec["achieved_bw_gbps"])
            if math.isfinite(val) and val > 0.0:
                bw_ach = val
        elif rec.get("bytes_read") is not None and rec.get("median_us") is not None:
            nb = float(rec["bytes_read"])
            us = float(rec["median_us"])
            if math.isfinite(nb) and math.isfinite(us) and nb > 0.0 and us > 0.0:
                bw_ach = (nb / 1e9) / (us * 1e-6)
        if bw_ach is None:
            continue
        eta = max(0.05, min(1.50, bw_ach / peak_bw))
        q_norm = _norm_probe_quant(str(q_raw))
        grouped.setdefault((q_norm, b_int), []).append(eta)

    anchors: dict[str, dict[str, float]] = {}
    anchor_tuples: list[tuple[str, int, float]] = []
    batches_seen: set[int] = set()
    for (q_norm, b_int), vals in sorted(grouped.items()):
        med_eta = summarize_samples_v2(vals)["median"]
        anchors.setdefault(q_norm, {})[str(b_int)] = med_eta
        anchor_tuples.append((q_norm, b_int, med_eta))
        batches_seen.add(b_int)

    return {
        "ok": bool(anchor_tuples),
        "peak_vram_bw_gbps": round(peak_bw, 3),
        "anchors": anchors,
        "anchor_tuples": anchor_tuples,
        "quants_covered": sorted(anchors.keys()),
        "batches_covered": sorted(batches_seen),
    }
