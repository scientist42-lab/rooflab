"""Laws 1-3: Coupled Resource, Contention, and Max-Plus Critical-Path DAG Solver.

Explicit two-layer parameterization (System Model v3.1 / v3.2):
  - Layer 0 (`SiliconModel`): Pure silicon constants measured by micro-probes
    (`silicon_profile.json`), with zero LLM trace fitting.
  - Layer 1 (kernel/arch priors): First-principles attainment (`gpu_mem_attainment`,
    upgraded in v3.2 with Ding & Williams SC19 Instruction Roofline `eta_q(B)`),
    small-op non-overlapping floor (`T_nOL`), CPU split barrier, and Classical
    Occupancy / XShare skewed occupancy with multiplicative `(gamma_skew, gamma_temporal)`.
  - Law 2: Exact periodic Max-Plus cycle mean (Dinkelbach/Lawler cycle-ratio for
    delays h >= 0), finite-DAG CPM, Theorem 1 overlap, and Theorem 2 buffer depth.
  - Law 3: Coupled IMC+PCIe-DMA contention (`k_cpu_dma`, `k_dma_cpu`), PCIe
    `alpha + size/beta`, Jacob-Ng-Wang two-stage `copy_wgt` staging (serial
    harmonic default + optional chunked pipeline), UMA sub-additive pool scaling,
    and exact piecewise multiplicative shared-TDP slowdown.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .instruction_roofline import (
    GPU_ARCH_SPECS,
    QUANT_KERNEL_SPECS,
    MatrixShapeSpec,
    compute_model_tail_wave_summary,
    predict_instruction_roofline,
)


@dataclass(frozen=True)
class SiliconModel:
    """Measured Layer 0 (v1/v2/v3) silicon constants driving Laws 1-4."""

    profile_id: str = "silicon-generic"
    bw_cpu_gbps: float = 36.71
    bw_gpu_gbps: float = 82.39
    alpha_us: float = 8.2
    beta_h2d_gbps: float = 12.95
    beta_d2h_gbps: float = 13.03
    k_cpu_dma: float = 0.702
    k_dma_cpu: float = 0.865
    k_cpu_d2h: float = 1.0
    k_d2h_cpu: float = 1.0
    t_launch_us: float = 9.4
    t_graph_node_us: float = 0.68
    o_s_stream_us: float = 0.0
    g_stream_us: float = 0.0
    o_s_graph_us: float = 0.0
    g_graph_us: float = 0.0
    l_plus_or_us: float = 0.0
    t_sync_us: float = 1.9
    d2h_flag_us: float = 7.6
    bw_cpu_knee_gbps: float | None = None
    e_mem_cpu_gpu: float = 1.0
    s_ret_cpu_gpu: float = 2.0
    k_cpu_gpu: float = 1.0
    k_gpu_cpu: float = 1.0
    cpu_clock_ret_both: float = 1.0
    gpu_clock_ret_both: float = 1.0
    shared_tdp_detected: bool = False
    is_uma: bool = False
    uma_pool_alpha: float = 0.0
    # System Model v3 Layer-0 hardware geometry & pageable/bounce staging parameters
    gpu_cc_major: int = 0
    gpu_sm_count: int = 0
    gpu_fp32_tflops: float = 0.0
    gpu_quant_tops: float = 0.0
    gpu_l2_bytes: int = 0
    beta_h2d_pageable_gbps: float = 0.0
    bw_cpu_copy_gbps: float = 0.0
    cpu_phys_cores: int = 0
    # System Model v3.4 Layer-0 micro-probe anchors (opt-in; None/() = exact v3.3 defaults)
    omp_barrier_us: float | None = None
    small_op_floor_us: float | None = None
    eta_q_anchors: tuple[tuple[str, int, float], ...] = ()
    gpu_arch: str = ""
    routing_skew_zipf: float = 0.0

    @classmethod
    def from_silicon_json(cls, source: dict[str, Any] | str | Path) -> "SiliconModel":
        raw = json.loads(Path(source).read_text(encoding="utf-8")) if isinstance(source, (str, Path)) else dict(source)
        der = raw.get("derived") or {}
        cpu, pcie, cont = der.get("cpu") or {}, der.get("pcie") or {}, der.get("contention") or {}
        ctrl, gmem, therm = der.get("gpu_control") or {}, der.get("gpu_mem") or {}, der.get("thermal_coupling") or {}
        ovl = der.get("overlap_tensor") or {}
        loggp = ctrl.get("loggp") or {}
        ll = cpu.get("loaded_latency") or {}
        gdev = raw.get("gpu_device") or {}
        quirks_raw = raw.get("backend_quirks") if isinstance(raw.get("backend_quirks"), dict) else {}
        bw_cpu = max(0.5, float(cpu.get("peak_read_gbps") or cpu.get("peak_triad_gbps") or 36.0))
        bw_gpu = max(0.5, float(gmem.get("peak_read_gbps") or gmem.get("peak_copy_gbps") or (bw_cpu if not raw.get("gpu_available") else 80.0)))
        arch_str = str(gdev.get("arch") or "cpu_only")
        arch_low = arch_str.strip().lower()
        arch_spec = GPU_ARCH_SPECS.get(arch_low)
        is_uma = bool(gdev.get("integrated", False) or (arch_spec is not None and arch_spec.is_uma))
        raw_uma_alpha = gdev.get("uma_pool_alpha")
        if raw_uma_alpha is None:
            raw_uma_alpha = ovl.get("uma_pool_alpha")
        if raw_uma_alpha is None:
            raw_uma_alpha = quirks_raw.get("uma_pool_alpha")
        if raw_uma_alpha is not None and math.isfinite(float(raw_uma_alpha)):
            uma_alpha = max(0.0, float(raw_uma_alpha)) if is_uma else 0.0
        else:
            uma_alpha = 0.18 if is_uma else 0.0
        knee_v = ll.get("b_knee_20pct_gbps")
        cc_maj = int(gdev.get("cc_major") or 0)
        if cc_maj == 0 and arch_low.startswith("sm_"):
            suffix = arch_low[3:]
            if suffix.isdigit():
                cc_maj = int(suffix[:-1]) if len(suffix) >= 2 else int(suffix)
        sm_cnt = max(0, int(gdev.get("sm_count") or (arch_spec.sm_count if arch_spec is not None else 0)))
        clk_khz = float(gdev.get("clock_khz") or 0.0)
        fp32_tflops = float(gdev.get("fp32_tflops") or 0.0)
        quant_tops = float(gdev.get("quant_tops") or 0.0)
        if fp32_tflops <= 0.0 and cc_maj > 0 and sm_cnt > 0:
            clk_ghz = max(0.5, clk_khz / 1e6) if clk_khz > 0.0 else 1.5
            cores_per_sm = 128 if cc_maj in (6, 8, 9, 12) else 64
            fp32_tflops = (float(sm_cnt) * float(cores_per_sm) * 2.0 * clk_ghz) / 1000.0
            quant_tops = fp32_tflops * (8.0 if cc_maj >= 7 else 4.0)
        elif fp32_tflops <= 0.0 and arch_spec is not None and sm_cnt > 0:
            clk_ghz = max(0.5, clk_khz / 1e6) if clk_khz > 0.0 else arch_spec.clock_ghz
            fp32_tflops = (float(sm_cnt) * float(arch_spec.cuda_cores_per_sm) * 2.0 * clk_ghz) / 1000.0
            quant_tops = fp32_tflops * (4.0 if arch_spec.has_tensor_cores else 2.0)
        gpu_l2 = max(0, int(gdev.get("l2_cache_bytes") or (arch_spec.l2_bytes if arch_spec is not None else 0)))
        pag_h2d = max(0.0, float(((pcie.get("pageable") or {}).get("h2d") or {}).get("beta_gbps") or 0.0))
        cpu_copy = max(0.0, float(cpu.get("peak_copy_gbps") or bw_cpu))
        raw_phys = cpu.get("physical_cores")
        if raw_phys is not None and int(raw_phys) > 0:
            phys_cores = int(raw_phys)
        else:
            log_cpus = int(cpu.get("logical_cpus") or (raw.get("host_cpu") or {}).get("logical_cpus") or 0)
            phys_cores = max(1, log_cpus // 2) if log_cpus >= 2 else max(0, log_cpus)
        omp_bar_raw = cpu.get("omp_barrier_us")
        if omp_bar_raw is None and isinstance(cpu.get("omp_barrier"), dict):
            omp_bar_raw = cpu["omp_barrier"].get("omp_barrier_us", cpu["omp_barrier"].get("median_us"))
        omp_bar_v = (
            float(omp_bar_raw)
            if (omp_bar_raw is not None and math.isfinite(float(omp_bar_raw)) and float(omp_bar_raw) >= 0.0)
            else None
        )
        small_op_raw = ctrl.get("small_op_floor_us")
        if small_op_raw is None and isinstance(ctrl.get("small_op_floor"), dict):
            small_op_raw = ctrl["small_op_floor"].get("small_op_floor_us", ctrl["small_op_floor"].get("per_op_floor_us"))
        small_op_v = (
            float(small_op_raw)
            if (small_op_raw is not None and math.isfinite(float(small_op_raw)) and float(small_op_raw) > 0.0)
            else None
        )
        eta_anchors_raw = gmem.get("eta_q_anchors") if gmem.get("eta_q_anchors") is not None else der.get("eta_q_anchors")
        eta_anchors = _normalize_eta_q_anchors(eta_anchors_raw)
        return cls(
            profile_id=arch_str, bw_cpu_gbps=bw_cpu, bw_gpu_gbps=bw_gpu,
            alpha_us=0.0 if is_uma else max(0.0, float(pcie.get("alpha_us") or 0.0)),
            beta_h2d_gbps=max(0.1, float(pcie.get("beta_gbps") or bw_cpu)),
            beta_d2h_gbps=max(0.1, float(pcie.get("beta_d2h_gbps") or pcie.get("beta_gbps") or bw_cpu)),
            k_cpu_dma=max(0.1, min(1.0, float(cont.get("k_cpu_dma") or 1.0))),
            k_dma_cpu=max(0.1, min(1.0, float(cont.get("k_dma_cpu") or 1.0))),
            k_cpu_d2h=max(0.1, min(1.0, float(cont.get("k_cpu_d2h") or 1.0))),
            k_d2h_cpu=max(0.1, min(1.0, float(cont.get("k_d2h_cpu") or 1.0))),
            t_launch_us=max(0.0, float(ctrl.get("launch_bubble_us") or 0.0)),
            t_graph_node_us=max(0.0, float(ctrl.get("graph100_per_node_us") or 0.0)),
            o_s_stream_us=max(0.0, float(loggp.get("o_s_stream_us") or 0.0)),
            g_stream_us=max(0.0, float(loggp.get("g_stream_us") or 0.0)),
            o_s_graph_us=max(0.0, float(loggp.get("o_s_graph_us") or 0.0)),
            g_graph_us=max(0.0, float(loggp.get("g_graph_us") or 0.0)),
            l_plus_or_us=max(0.0, float(loggp.get("l_plus_or_us") or 0.0)),
            t_sync_us=max(0.0, float(ctrl.get("stream_sync_rt_us") or 0.0)),
            d2h_flag_us=max(0.0, float(ctrl.get("d2h_4b_flag_us") or 0.0)),
            bw_cpu_knee_gbps=float(knee_v) if knee_v is not None else None,
            e_mem_cpu_gpu=max(0.1, min(1.5, float(ovl.get("e_mem_cpu_gpu") or 1.0))),
            s_ret_cpu_gpu=max(0.1, min(2.5, float(ovl.get("s_ret_cpu_gpu") or 2.0))),
            k_cpu_gpu=max(0.1, min(1.0, float(ovl.get("k_cpu_gpu") or 1.0))),
            k_gpu_cpu=max(0.1, min(1.0, float(ovl.get("k_gpu_cpu") or 1.0))),
            cpu_clock_ret_both=float(therm.get("cpu_clock_retention_under_both") or 1.0),
            gpu_clock_ret_both=float(therm.get("gpu_clock_retention_under_both") or 1.0),
            shared_tdp_detected=bool(therm.get("shared_tdp_detected", False)),
            is_uma=is_uma,
            uma_pool_alpha=uma_alpha,
            gpu_cc_major=cc_maj,
            gpu_sm_count=sm_cnt,
            gpu_fp32_tflops=round(fp32_tflops, 4),
            gpu_quant_tops=round(quant_tops, 4),
            gpu_l2_bytes=gpu_l2,
            beta_h2d_pageable_gbps=pag_h2d,
            bw_cpu_copy_gbps=cpu_copy,
            cpu_phys_cores=phys_cores,
            omp_barrier_us=omp_bar_v,
            small_op_floor_us=small_op_v,
            eta_q_anchors=eta_anchors,
            gpu_arch=arch_low if raw.get("gpu_available") else "",
            routing_skew_zipf=max(0.0, float(raw.get("routing_skew_zipf") or 0.0)),
        )

    @classmethod
    def from_vn_profile(cls, profile: Any) -> "SiliconModel":
        prim, host = profile.primary_tier(), profile.host_tier()
        q = getattr(profile, "backend_quirks", None) or {}
        is_uma = bool(profile.is_unified_memory())
        bw_cpu = max(0.5, float(host.measured_bw_gbs))
        bw_gpu = max(0.5, float(prim.measured_bw_gbs)) if prim is not None else bw_cpu
        h2d = float(profile.transfer_bw_gbs(host.tier_id, prim.tier_id)) if prim is not None else bw_cpu
        d2h = float(profile.transfer_bw_gbs(prim.tier_id, host.tier_id)) if prim is not None else bw_cpu
        knee_v = q.get("bw_cpu_knee_20pct_gbps")
        cu_arch = ""
        cu_fp32 = 0.0
        cu_tops = 0.0
        if prim is not None:
            try:
                pcu = profile.primary_compute_unit()
                cu_arch = str(pcu.arch or "")
                cu_fp32 = float(pcu.fp32_tflops or 0.0)
                cu_tops = float(pcu.quant_tops or 0.0)
            except Exception:
                cu_arch = ""
        arch_hint = str(q.get("cuda_arch") or q.get("gpu_arch") or cu_arch or "").strip().lower()
        cc_maj = int(q.get("gpu_cc_major", 0) or 0)
        if cc_maj == 0 and arch_hint.startswith("sm_"):
            suf = arch_hint[3:]
            if suf.isdigit():
                cc_maj = int(suf[:-1]) if len(suf) >= 2 else int(suf)
        sm_cnt = int(q.get("gpu_sm_count", 0) or 0)
        l2_b = int(q.get("gpu_l2_bytes", 0) or 0)
        if arch_hint in GPU_ARCH_SPECS:
            if sm_cnt <= 0:
                sm_cnt = int(GPU_ARCH_SPECS[arch_hint].sm_count)
            if l2_b <= 0:
                l2_b = int(GPU_ARCH_SPECS[arch_hint].l2_bytes)
        fp32_val = float(q.get("gpu_fp32_tflops", 0.0) or 0.0) or cu_fp32
        tops_val = float(q.get("gpu_quant_tops", 0.0) or 0.0) or cu_tops
        return cls(
            profile_id=str(profile.profile_id), bw_cpu_gbps=bw_cpu, bw_gpu_gbps=bw_gpu,
            alpha_us=0.0 if is_uma else float(q.get("pcie_alpha_us", 8.2)),
            beta_h2d_gbps=max(0.1, h2d if h2d > 0 else bw_cpu),
            beta_d2h_gbps=max(0.1, d2h if d2h > 0 else bw_cpu),
            k_cpu_dma=max(0.1, min(1.0, float(q.get("k_cpu_dma", 1.0 if is_uma else 0.702)))),
            k_dma_cpu=max(0.1, min(1.0, float(q.get("k_dma_cpu", 1.0 if is_uma else 0.865)))),
            k_cpu_d2h=max(0.1, min(1.0, float(q.get("k_cpu_d2h", 1.0)))),
            k_d2h_cpu=max(0.1, min(1.0, float(q.get("k_d2h_cpu", 1.0)))),
            t_launch_us=float(q.get("launch_bubble_us", 9.0 if prim is not None else 0.0)),
            t_graph_node_us=float(q.get("graph100_per_node_us", 0.7 if prim is not None else 0.0)),
            o_s_stream_us=max(0.0, float(q.get("o_s_stream_us", 0.0))),
            g_stream_us=max(0.0, float(q.get("g_stream_us", 0.0))),
            o_s_graph_us=max(0.0, float(q.get("o_s_graph_us", 0.0))),
            g_graph_us=max(0.0, float(q.get("g_graph_us", 0.0))),
            l_plus_or_us=max(0.0, float(q.get("l_plus_or_us", 0.0))),
            t_sync_us=float(q.get("stream_sync_rt_us", 2.0 if prim is not None else 0.0)),
            d2h_flag_us=float(q.get("d2h_4b_flag_us", 7.6 if prim is not None else 0.0)),
            bw_cpu_knee_gbps=float(knee_v) if knee_v is not None else None,
            e_mem_cpu_gpu=max(0.1, min(1.5, float(q.get("e_mem_cpu_gpu", 1.0)))),
            s_ret_cpu_gpu=max(0.1, min(2.5, float(q.get("s_ret_cpu_gpu", 2.0)))),
            k_cpu_gpu=max(0.1, min(1.0, float(q.get("k_cpu_gpu", 1.0)))),
            k_gpu_cpu=max(0.1, min(1.0, float(q.get("k_gpu_cpu", 1.0)))),
            cpu_clock_ret_both=float(q.get("cpu_clock_retention_under_both") or 1.0),
            gpu_clock_ret_both=float(q.get("gpu_clock_retention_under_both") or 1.0),
            shared_tdp_detected=bool(q.get("shared_tdp_detected", False)), is_uma=is_uma,
            uma_pool_alpha=float(q.get("uma_pool_alpha", 0.18 if is_uma else 0.0)),
            gpu_cc_major=cc_maj,
            gpu_sm_count=sm_cnt,
            gpu_fp32_tflops=fp32_val,
            gpu_quant_tops=tops_val,
            gpu_l2_bytes=l2_b,
            beta_h2d_pageable_gbps=float(q.get("beta_h2d_pageable_gbps", 0.0) or 0.0),
            bw_cpu_copy_gbps=float(q.get("bw_cpu_copy_gbps", 0.0) or 0.0),
            cpu_phys_cores=int(q.get("cpu_phys_cores", getattr(profile, "cpu_cores", 0)) or 0),
            omp_barrier_us=(
                float(q["omp_barrier_us"])
                if (q.get("omp_barrier_us") is not None and math.isfinite(float(q["omp_barrier_us"])) and float(q["omp_barrier_us"]) >= 0.0)
                else None
            ),
            small_op_floor_us=(
                float(q["small_op_floor_us"])
                if (q.get("small_op_floor_us") is not None and math.isfinite(float(q["small_op_floor_us"])) and float(q["small_op_floor_us"]) > 0.0)
                else None
            ),
            eta_q_anchors=_normalize_eta_q_anchors(q.get("eta_q_anchors")),
            gpu_arch=arch_hint if prim is not None else "",
        )


@dataclass(frozen=True)
class DagNode:
    node_id: str
    duration_us: float
    resource: str = "gpu"
    deps: tuple[str, ...] = ()


@dataclass(frozen=True)
class CycleEdge:
    src: str
    dst: str
    weight_us: float
    delay_h: int = 0


def solve_dag_cpm(nodes: Sequence[DagNode]) -> dict[str, Any]:
    """Finite-DAG Critical Path Method (ES/EF/LS/LF/slack) in O(|V|+|E|)."""
    by_id = {n.node_id: n for n in nodes}
    indeg = {n.node_id: 0 for n in nodes}
    succ: dict[str, list[str]] = {n.node_id: [] for n in nodes}
    for n in nodes:
        for d in n.deps:
            if d not in by_id:
                raise ValueError(f"Unknown dependency {d!r} for node {n.node_id!r}")
            indeg[n.node_id] += 1
            succ[d].append(n.node_id)
    order = [nid for nid, deg in indeg.items() if deg == 0]
    head = 0
    while head < len(order):
        u = order[head]
        head += 1
        for v in succ[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                order.append(v)
    if len(order) != len(nodes):
        raise ValueError("Finite DAG contains a cycle")

    es, ef = {}, {}
    for nid in order:
        es[nid] = max((ef[d] for d in by_id[nid].deps), default=0.0)
        ef[nid] = es[nid] + max(0.0, by_id[nid].duration_us)
    makespan = max(ef.values(), default=0.0)
    lf, ls = {}, {}
    for nid in reversed(order):
        lf[nid] = min((ls[v] for v in succ[nid]), default=makespan)
        ls[nid] = lf[nid] - max(0.0, by_id[nid].duration_us)

    sched = {
        nid: {"es_us": round(es[nid], 4), "ef_us": round(ef[nid], 4), "ls_us": round(ls[nid], 4),
              "lf_us": round(lf[nid], 4), "slack_us": round(max(0.0, ls[nid] - es[nid]), 4)}
        for nid in order
    }
    return {
        "makespan_us": round(makespan, 4),
        "critical_nodes": [nid for nid in order if sched[nid]["slack_us"] <= 1e-6],
        "zero_derivative_nodes": [nid for nid in order if sched[nid]["slack_us"] > 1e-6],
        "schedule": sched,
    }


def _find_negative_cycle(
    verts: list[str],
    we: list[tuple[str, str, float, int]],
    *,
    tol: float = 1e-12,
) -> list[int] | None:
    dist = {v: 0.0 for v in verts}
    p_edge: dict[str, int] = {}
    p_node: dict[str, str] = {}
    last: str | None = None
    for _ in range(len(verts)):
        last = None
        for idx, (u, v, cost, _) in enumerate(we):
            if dist[u] + cost < dist[v] - tol:
                dist[v], p_node[v], p_edge[v], last = dist[u] + cost, u, idx, v
        if last is None:
            return None
    x = last
    assert x is not None
    for _ in range(len(verts)):
        x = p_node[x]
    cyc, cur = [], x
    while True:
        cyc.append(p_edge[cur])
        cur = p_node[cur]
        if cur == x:
            break
    cyc.reverse()
    return cyc


def karp_max_cycle_mean(edges: Sequence[CycleEdge]) -> dict[str, Any]:
    """Exact Max-Plus periodic cycle bound lambda* = max_c (sum w / sum h) for h >= 0."""
    if not edges:
        return {"lambda_star_us": 0.0, "critical_cycle": [], "iterations": 0}
    verts = sorted({e.src for e in edges} | {e.dst for e in edges})
    for e in edges:
        if e.delay_h < 0:
            raise ValueError(f"Negative delay_h={e.delay_h} on {e.src}->{e.dst}")
    max_abs_w = max(abs(e.weight_us) for e in edges)
    max_h = max(e.delay_h for e in edges)
    zero_h = [(e.src, e.dst, -e.weight_us, i) for i, e in enumerate(edges) if e.delay_h == 0]
    zero_tol = max(1e-12, 1e-11 * max(1.0, max_abs_w))
    if zero_h and _find_negative_cycle(verts, zero_h, tol=zero_tol) is not None:
        raise ValueError("Periodic graph contains a positive-weight zero-delay (h=0) cycle")

    min_w = min(e.weight_us for e in edges)
    lam: float | None = None
    best_idx: list[int] = []
    iters = 0
    for _ in range(max(8, len(edges) * 4)):
        iters += 1
        cur_lam = min(0.0, min_w * len(verts) - 1.0) if lam is None else lam
        tol = max(1e-12, 1e-11 * max(1.0, max_abs_w, abs(cur_lam) * max(1, max_h)))
        cyc = _find_negative_cycle(
            verts,
            [(e.src, e.dst, cur_lam * e.delay_h - e.weight_us, i) for i, e in enumerate(edges)],
            tol=tol,
        )
        if cyc is None:
            break
        sum_w = sum(edges[i].weight_us for i in cyc)
        sum_h = sum(edges[i].delay_h for i in cyc)
        if sum_h <= 0:
            raise ValueError("Zero-delay positive cycle detected")
        new_lam = sum_w / float(sum_h)
        if lam is not None and new_lam <= lam + tol / max(1.0, float(sum_h)):
            break
        lam, best_idx = new_lam, cyc
    return {
        "lambda_star_us": round(0.0 if lam is None else lam, 4),
        "critical_cycle": [{"src": edges[i].src, "dst": edges[i].dst, "weight_us": edges[i].weight_us, "delay_h": edges[i].delay_h} for i in best_idx],
        "iterations": iters,
    }


def evaluate_overlap_theorem1(
    d_x_us: float, d_y_shadow_us: float, *, delta_cont_us: float = 0.0, delta_tdp_us: float = 0.0, g_async_us: float = 0.0,
) -> dict[str, Any]:
    """Theorem 1: Overlap wins iff min(d_X, d_Y^shadow) > cont + tdp + async."""
    gross = min(max(0.0, d_x_us), max(0.0, d_y_shadow_us))
    tax = max(0.0, delta_cont_us) + max(0.0, delta_tdp_us) + max(0.0, g_async_us)
    net = gross - tax
    regime = "NO_SHADOW" if d_y_shadow_us <= 0.0 else ("OVERLAP_WIN" if net > 0.0 else ("ASYNC_OVERHEAD_EXCEEDS_WORK" if d_x_us <= g_async_us else "CONTENTION_TDP_EXCEEDS_GAIN"))
    return {"beneficial": net > 0.0, "gross_hidden_us": round(gross, 3), "tax_us": round(tax, 3), "net_gain_us": round(net, 3), "regime": regime}


def min_buffer_depth(reuse_weight_us: float, bottleneck_us: float) -> int:
    """Theorem 2: Minimum disjoint buffers b >= ceil(W_reuse / T_bot)."""
    return 1 if (reuse_weight_us <= 0.0 or bottleneck_us <= 0.0) else max(1, int(math.ceil(reuse_weight_us / bottleneck_us)))


def effective_pool_bw(solo_bw_gbps: float, active_consumers: int, alpha_pool: float = 0.0) -> float:
    return max(1e-6, solo_bw_gbps / (1.0 + max(0.0, alpha_pool) * max(0, int(active_consumers) - 1)))


def thermal_penalty_us(obs_us: float, f_obs_mhz: float, f_nom_mhz: float, beta_freq: float = 1.0) -> float:
    """Exact inverse thermal penalty from observed duration: t_obs - t_nom = t_obs * (1 - s)."""
    return 0.0 if (f_nom_mhz <= 1e-6 or obs_us <= 0.0) else obs_us * max(0.0, 1.0 - f_obs_mhz / f_nom_mhz) * max(0.0, beta_freq)


def multiplicative_tdp_overlap_us(
    t_gpu_shadow_us: float,
    t_cpu_eff_us: float,
    gpu_clock_ret_both: float = 1.0,
    cpu_clock_ret_both: float = 1.0,
    shared_tdp_detected: bool = True,
) -> float:
    """Exact piecewise-constant multiplicative clock-retention integral for concurrent CPU+GPU.

    While both engines execute concurrently, GPU advances at rate s_g and CPU at rate s_c.
    The overlap window ends at T_ovl = min(t_g / s_g, t_c / s_c); remaining solo work then
    completes at nominal rate 1.0. Guaranteed >= max(t_g, t_c) for all s_g, s_c in (0, 1].
    """
    t_g = max(0.0, float(t_gpu_shadow_us))
    t_c = max(0.0, float(t_cpu_eff_us))
    base = max(t_g, t_c)
    if not shared_tdp_detected or t_g <= 0.0 or t_c <= 0.0:
        return base
    s_g = max(0.1, min(1.0, float(gpu_clock_ret_both)))
    s_c = max(0.1, min(1.0, float(cpu_clock_ret_both)))
    if s_g >= 1.0 and s_c >= 1.0:
        return base
    t_ovl = min(t_g / s_g, t_c / s_c)
    rem_g = max(0.0, t_g - s_g * t_ovl)
    rem_c = max(0.0, t_c - s_c * t_ovl)
    return max(base, t_ovl + rem_g + rem_c)


def pcie_transfer_us(size_bytes: float, model: SiliconModel, *, direction: str = "h2d", cpu_concurrent: bool = False, n_transfers: int = 1) -> float:
    if model.is_uma or (size_bytes <= 0.0 and n_transfers <= 0):
        return 0.0
    is_h2d = (direction == "h2d")
    beta = model.beta_h2d_gbps if is_h2d else model.beta_d2h_gbps
    k_cont = model.k_dma_cpu if is_h2d else model.k_d2h_cpu
    eff_beta = max(0.1, beta * (k_cont if cpu_concurrent else 1.0))
    return max(0, int(n_transfers)) * model.alpha_us + (max(0.0, size_bytes) / 1e9) / eff_beta * 1e6


def loggp_control_us(n_gpu_launches: int, model: SiliconModel, *, use_cuda_graph: bool = True) -> float:
    """Split LogGP launch-overhead model: Graph pays o_s_graph once; Stream pays o_s per node."""
    k = max(0, int(n_gpu_launches))
    if k == 0:
        return 0.0
    if use_cuda_graph:
        if model.g_graph_us > 0.0 or model.o_s_graph_us > 0.0:
            return model.o_s_graph_us + float(k - 1) * model.g_graph_us + model.l_plus_or_us
        return float(k) * model.t_graph_node_us
    if model.o_s_stream_us > 0.0 or model.g_stream_us > 0.0:
        return model.o_s_stream_us + float(k - 1) * max(model.o_s_stream_us, model.g_stream_us) + model.l_plus_or_us
    return float(k) * model.t_launch_us


def cuda_graph_vram_cliff_penalty(
    n_gpu_launches: int,
    model: SiliconModel,
    *,
    use_cuda_graph: bool = True,
    free_vram_mib: float | None = None,
    graph_vram_floor_mib: float = 144.0,
    verify_batch_scratch_mib: float = 0.0,
    transition_width_mib: float = 32.0,
) -> dict[str, Any]:
    """Model the 144 MiB CUDA-Graph skip_low_vram VRAM cliff (System Model v3.4 Slice M3).

    When `free_vram_mib is None`, returns exact v3.3 `loggp_control_us` with zero penalty.
    When `use_cuda_graph=True` on discrete GPUs and
    `eff_free = free_vram_mib - verify_batch_scratch_mib < graph_vram_floor_mib`, smoothly
    transitions `t_ctrl_us` from CUDA-Graph dispatch (`t_graph_node_us` / LogGP graph) to
    unbatched direct stream launches (`max(loggp_stream, n_gpu_launches * t_launch_us)`),
    and computes the 16 MiB-aligned `recommended_mc_trim_mib` needed to clear the cliff.
    """
    k = max(0, int(n_gpu_launches))
    t_base = loggp_control_us(k, model, use_cuda_graph=use_cuda_graph)
    t_graph = loggp_control_us(k, model, use_cuda_graph=True)
    t_stream_loggp = loggp_control_us(k, model, use_cuda_graph=False)
    t_stream_bubble = float(k) * max(0.0, float(model.t_launch_us))
    t_direct = max(t_stream_loggp, t_stream_bubble)

    if free_vram_mib is None or model.is_uma or not use_cuda_graph:
        return {
            "t_ctrl_us": float(t_base),
            "t_ctrl_graph_us": float(t_graph),
            "t_ctrl_direct_us": float(t_direct),
            "graph_cliff_active": False,
            "graph_skip_fraction": 0.0,
            "skip_low_vram_penalty_us": 0.0,
            "effective_free_vram_mib": (
                round(float(free_vram_mib) - max(0.0, float(verify_batch_scratch_mib)), 2)
                if free_vram_mib is not None
                else None
            ),
            "vram_deficit_mib": 0.0,
            "recommended_mc_trim_mib": 0.0,
        }

    floor_mib = max(0.0, float(graph_vram_floor_mib))
    scratch_mib = max(0.0, float(verify_batch_scratch_mib))
    eff_free = float(free_vram_mib) - scratch_mib
    deficit = max(0.0, floor_mib - eff_free)
    if deficit <= 0.0:
        return {
            "t_ctrl_us": float(t_base),
            "t_ctrl_graph_us": float(t_graph),
            "t_ctrl_direct_us": float(t_direct),
            "graph_cliff_active": False,
            "graph_skip_fraction": 0.0,
            "skip_low_vram_penalty_us": 0.0,
            "effective_free_vram_mib": round(eff_free, 2),
            "vram_deficit_mib": 0.0,
            "recommended_mc_trim_mib": 0.0,
        }

    width = float(transition_width_mib)
    if width <= 1e-9:
        skip_frac = 1.0
    else:
        u = max(0.0, min(1.0, deficit / width))
        # C1-continuous smoothstep transition over [0, transition_width_mib]
        skip_frac = u * u * (3.0 - 2.0 * u)

    penalty = skip_frac * max(0.0, t_direct - t_graph)
    t_ctrl_eff = t_graph + penalty
    trim_mib = round(math.ceil(deficit / 16.0) * 16.0, 1)
    return {
        "t_ctrl_us": float(t_ctrl_eff),
        "t_ctrl_graph_us": float(t_graph),
        "t_ctrl_direct_us": float(t_direct),
        "graph_cliff_active": True,
        "graph_skip_fraction": round(skip_frac, 4),
        "skip_low_vram_penalty_us": round(penalty, 3),
        "effective_free_vram_mib": round(eff_free, 2),
        "vram_deficit_mib": round(deficit, 2),
        "recommended_mc_trim_mib": trim_mib,
    }


def xshare_skewed_occupancy(
    batch_size: int,
    expert_count: int = 128,
    experts_active: int = 8,
    *,
    expert_probs: Sequence[float] | None = None,
    gamma_skew: float = 0.0,
    gamma_temporal: float = 0.28,
) -> dict[str, Any]:
    """XShare skewed occupancy & multiplicative (gamma_skew, gamma_temporal) decomposition.

    Implements Vankov et al. (2026) uniform baseline E_unif = E*(1 - (1 - k/E)^B),
    skewed extension E_skew = sum_i [1 - (1 - p_i)^B], and exact multiplicative identity:
      (1 - gamma_total) = (1 - gamma_skew) * (1 - gamma_temporal).
    """
    b = max(1, int(batch_size))
    e_cnt = max(1, int(expert_count))
    k_act = max(1, min(e_cnt, int(experts_active)))
    logged_slots = float(min(e_cnt, b * k_act))
    comp_mult = float(b * k_act) / max(1.0, logged_slots)

    if b <= 1 or e_cnt <= 1:
        g_t = max(0.0, min(0.95, float(gamma_temporal)))
        g_s = max(0.0, min(0.95, float(gamma_skew))) if not expert_probs else 0.0
        g_tot = 1.0 - (1.0 - g_s) * (1.0 - g_t)
        return {
            "e_unif": float(k_act),
            "e_skew": float(k_act),
            "e_eff": float(k_act),
            "gamma_skew": round(g_s, 6),
            "gamma_temporal": round(g_t, 6),
            "gamma_total": round(g_tot, 6),
            "mem_dedup_ratio": 1.0,
            "compute_mult": 1.0,
            "used_empirical_probs": bool(expert_probs),
        }

    p_hit = min(1.0, float(k_act) / float(e_cnt))
    e_unif = float(e_cnt) * (1.0 - (1.0 - p_hit) ** float(b))

    used_emp = False
    if expert_probs is not None:
        raw_w = [float(x) for x in expert_probs if math.isfinite(float(x)) and float(x) > 0.0]
        w_sum = sum(raw_w)
        if raw_w and w_sum > 0.0:
            used_emp = True
            probs = [min(1.0, float(k_act) * (w / w_sum)) for w in raw_w]
            e_skew = sum(1.0 - (1.0 - p) ** float(b) for p in probs)
            e_skew = max(float(k_act), min(e_unif, e_skew))
            denom = e_unif - float(k_act)
            g_skew = max(0.0, min(0.95, (e_unif - e_skew) / denom)) if denom > 1e-9 else 0.0
        else:
            g_skew = max(0.0, min(0.95, float(gamma_skew)))
            e_skew = float(k_act) + (1.0 - g_skew) * max(0.0, e_unif - float(k_act))
    else:
        g_skew = max(0.0, min(0.95, float(gamma_skew)))
        e_skew = float(k_act) + (1.0 - g_skew) * max(0.0, e_unif - float(k_act))

    g_temp = max(0.0, min(0.95, float(gamma_temporal)))
    g_total = 1.0 - (1.0 - g_skew) * (1.0 - g_temp)
    e_eff = float(k_act) + (1.0 - g_total) * max(0.0, e_unif - float(k_act))
    mem_ratio = max(0.25, min(1.0, e_eff / max(1.0, logged_slots)))
    return {
        "e_unif": round(e_unif, 4),
        "e_skew": round(e_skew, 4),
        "e_eff": round(e_eff, 4),
        "gamma_skew": round(g_skew, 6),
        "gamma_temporal": round(g_temp, 6),
        "gamma_total": round(g_total, 6),
        "mem_dedup_ratio": round(mem_ratio, 6),
        "compute_mult": round(comp_mult, 6),
        "used_empirical_probs": used_emp,
    }


def cc_logged_bytes_dedup(
    batch_size: int,
    expert_count: int = 128,
    experts_active: int = 8,
    gamma: float = 0.31,
    *,
    expert_probs: Sequence[float] | None = None,
    gamma_skew: float | None = None,
    gamma_temporal: float | None = None,
) -> tuple[float, float]:
    """Return (mem_dedup_ratio, compute_mult) via Classical / XShare Skewed Occupancy.

    Models ggml's min(E, B*k) logged MUL_MAT_ID bytes:
      - Default (expert_probs=None, gamma_skew=None, gamma_temporal=None): exact v3.1
        Classical Occupancy with correlation strength `gamma` in [0, 0.95].
      - v3.2 opt-in: pass `expert_probs` and/or `(gamma_skew, gamma_temporal)` for
        XShare skewed occupancy sum_i [1 - (1 - p_i)^B] with multiplicative gamma.
    """
    if expert_probs is not None or gamma_skew is not None or gamma_temporal is not None:
        res = xshare_skewed_occupancy(
            batch_size,
            expert_count=expert_count,
            experts_active=experts_active,
            expert_probs=expert_probs,
            gamma_skew=0.0 if gamma_skew is None else float(gamma_skew),
            gamma_temporal=float(gamma) if gamma_temporal is None else float(gamma_temporal),
        )
        return (float(res["mem_dedup_ratio"]), float(res["compute_mult"]))

    b = max(1, int(batch_size))
    e_cnt = max(1, int(expert_count))
    k_act = max(1, int(experts_active))
    if b <= 1 or e_cnt <= 1:
        return (1.0, 1.0)
    p_hit = min(1.0, float(k_act) / float(e_cnt))
    e_indep = float(e_cnt) * (1.0 - (1.0 - p_hit) ** float(b))
    e_eff = float(k_act) + (1.0 - max(0.0, min(0.95, gamma))) * max(0.0, e_indep - float(k_act))
    logged_slots = float(min(e_cnt, b * k_act))
    mem_ratio = max(0.25, min(1.0, e_eff / max(1.0, logged_slots)))
    comp_mult = float(b * k_act) / max(1.0, logged_slots)
    return (mem_ratio, comp_mult)


occupancy_logged_bytes_dedup = cc_logged_bytes_dedup


def _normalize_quant_type(quant_type: str | None) -> str | None:
    if quant_type is None:
        return None
    q = str(quant_type).strip().upper()
    if not q:
        return None
    if q in QUANT_KERNEL_SPECS:
        return q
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
    return "Q4_K"


def _normalize_eta_q_anchors(raw_anchors: Any) -> tuple[tuple[str, int, float], ...]:
    """Normalize dict/list/tuple eta_q(B) probe anchors into a canonical sorted frozen tuple."""
    if not raw_anchors:
        return ()
    src = raw_anchors.get("anchors", raw_anchors) if isinstance(raw_anchors, dict) else raw_anchors
    dedup: dict[tuple[str, int], float] = {}
    if isinstance(src, dict):
        for q_key, batch_map in src.items():
            q_norm = _normalize_quant_type(str(q_key))
            if not q_norm or not isinstance(batch_map, dict):
                continue
            for b_key, eta_val in batch_map.items():
                try:
                    b_int = int(b_key)
                    e_f = float(eta_val)
                except (TypeError, ValueError):
                    continue
                if b_int >= 1 and math.isfinite(e_f) and 0.05 <= e_f <= 1.50:
                    dedup[(q_norm, b_int)] = round(e_f, 4)
    elif isinstance(src, (list, tuple)):
        for item in src:
            if not isinstance(item, (list, tuple)) or len(item) < 3:
                continue
            q_norm = _normalize_quant_type(str(item[0]))
            try:
                b_int = int(item[1])
                e_f = float(item[2])
            except (TypeError, ValueError):
                continue
            if q_norm and b_int >= 1 and math.isfinite(e_f) and 0.05 <= e_f <= 1.50:
                dedup[(q_norm, b_int)] = round(e_f, 4)
    return tuple((q, b, dedup[(q, b)]) for (q, b) in sorted(dedup))


def _interpolate_eta_q_anchor(
    anchors: Sequence[tuple[str, int, float]],
    quant_norm: str | None,
    batch_size: int,
    *,
    eta_hi: float = 0.96,
) -> float | None:
    """Piecewise-linear log2(B) interpolation across measured Cold-L2 eta_q(B) anchors."""
    if not anchors or not quant_norm:
        return None
    pts = sorted((int(b), float(e)) for (q, b, e) in anchors if q == quant_norm)
    if not pts:
        return None
    b_int = max(1, int(batch_size))
    for b_p, e_p in pts:
        if b_p == b_int:
            return e_p
    if b_int < pts[0][0]:
        return pts[0][1]
    for idx in range(len(pts) - 1):
        b0, e0 = pts[idx]
        b1, e1 = pts[idx + 1]
        if b0 <= b_int <= b1:
            denom = math.log2(float(b1)) - math.log2(float(b0))
            if denom <= 1e-12:
                return e0
            t = (math.log2(float(b_int)) - math.log2(float(b0))) / denom
            return e0 + (e1 - e0) * t
    # Above highest measured anchor (e.g. B > 8 up to B = 64): smooth monotone blend to eta_hi
    b_max, e_max = pts[-1]
    if eta_hi <= e_max or b_max >= 64:
        return e_max
    log_b_max = math.log2(float(b_max))
    s_hi = max(0.0, min(1.0, (math.log2(float(b_int)) - log_b_max) / max(1.0, 6.0 - log_b_max)))
    return e_max + (eta_hi - e_max) * s_hi


def _resolve_roofline_arch(model: SiliconModel) -> str | None:
    pid = str(model.profile_id or "").lower()
    garch = str(getattr(model, "gpu_arch", "") or "").lower()
    combined = f"{garch} {pid}".strip()
    cc = int(model.gpu_cc_major or 0)

    # Explicit CPU-only profiles resolve to None when no GPU arch/cc is set.
    if cc <= 0 and not garch and any(tok in pid for tok in ("cpu_only", "cpu-only", "epyc-cpu", "detected-cpu")):
        return None

    # Match explicit GPU_ARCH_SPECS keys longest-first (sm_120, gfx1151, apple_metal_uma, etc.),
    # accepting both underscore ("sm_80") and compact ("sm80") tags with digit boundaries.
    for arch in sorted(GPU_ARCH_SPECS, key=len, reverse=True):
        compact = arch.replace("_", "")
        if re.search(rf"(?<![0-9a-z])(?:{re.escape(arch)}|{re.escape(compact)})(?![0-9])", combined):
            return arch

    # Multi-vendor non-CUDA architecture aliases (AMD RDNA 3.5 / RDNA 3 / RDNA 2, Apple Metal UMA)
    if "gfx1151" in GPU_ARCH_SPECS and any(
        tok in combined for tok in ("strix-halo", "strix_halo", "strix halo", "8060s", "rdna3.5", "rdna 3.5", "rdna35")
    ):
        return "gfx1151"
    if "gfx1100" in GPU_ARCH_SPECS and any(
        tok in combined for tok in ("gfx1101", "gfx1102", "7900", "rdna3", "rdna 3")
    ):
        return "gfx1100"
    if "gfx1030" in GPU_ARCH_SPECS and any(
        tok in combined for tok in ("gfx1035", "gfx1031", "6900", "6800", "680m", "rdna2", "rdna 2")
    ):
        return "gfx1030"
    if "apple_metal_uma" in GPU_ARCH_SPECS and (
        any(tok in combined for tok in ("apple", "metal"))
        or re.search(r"(?<![a-z0-9])m[1-5](?:[-_\s]?(?:pro|max|ultra))?(?![a-z0-9])", combined) is not None
    ):
        return "apple_metal_uma"

    if cc <= 0:
        if "sm_86" in GPU_ARCH_SPECS and any(tok in combined for tok in ("rtx-3090", "rtx_3090", "rtx 3090", "ga102")):
            return "sm_86"
        return None
    if cc <= 6:
        return "sm_61"
    if cc == 7:
        return "sm_75"
    if cc >= 12 and "sm_120" in GPU_ARCH_SPECS:
        return "sm_120"
    if cc == 8:
        if "sm_80" in GPU_ARCH_SPECS and (
            "a100" in pid or (int(model.gpu_sm_count or 0) >= 100 and float(model.bw_gpu_gbps or 0.0) >= 1000.0)
        ):
            return "sm_80"
        if "sm_86" in GPU_ARCH_SPECS and (
            any(tok in pid for tok in ("3090", "3080", "3070", "3060", "ga10", "rtx-30", "rtx_30", "rtx 30", "a40", "a6000"))
            or (0 < int(model.gpu_l2_bytes or 0) <= 12_000_000 and float(model.bw_gpu_gbps or 0.0) >= 400.0)
            or (int(model.gpu_sm_count or 0) >= 68 and 0 < int(model.gpu_l2_bytes or 0) <= 12_000_000)
        ):
            return "sm_86"
    return "sm_89"


def _coerce_layer_dims_to_matrix_specs(
    layer_dims: Sequence[Any],
    default_quant: str,
) -> list[MatrixShapeSpec]:
    """Normalize flexible layer_dims descriptors into MatrixShapeSpec entries."""
    q_def = _normalize_quant_type(default_quant) or "Q4_K"
    if q_def not in QUANT_KERNEL_SPECS:
        q_def = "Q4_K"
    specs: list[MatrixShapeSpec] = []
    for idx, item in enumerate(layer_dims):
        if isinstance(item, MatrixShapeSpec):
            specs.append(item)
            continue
        if isinstance(item, dict):
            rows_m = int(item.get("rows_m", item.get("m", 0)))
            cols_k = int(item.get("cols_k", item.get("k", 0)))
            if rows_m <= 0 or cols_k <= 0:
                continue
            q_item = _normalize_quant_type(item.get("quant", item.get("quant_type"))) or q_def
            if q_item not in QUANT_KERNEL_SPECS:
                q_item = q_def
            qk = QUANT_KERNEL_SPECS[q_item]
            default_bytes = int(round((float(rows_m) * float(cols_k) / float(qk.block_weights)) * float(qk.block_bytes)))
            n_bytes = int(item.get("n_bytes", item.get("bytes", default_bytes)))
            specs.append(
                MatrixShapeSpec(
                    name=str(item.get("name", f"layer_{idx}")),
                    rows_m=rows_m,
                    cols_k=cols_k,
                    quant=q_item,
                    n_bytes=max(1, n_bytes),
                    is_moe=bool(item.get("is_moe", False)),
                    active_experts=max(1, int(item.get("active_experts", 1))),
                )
            )
            continue
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            rows_m = int(item[0])
            cols_k = int(item[1])
            if rows_m <= 0 or cols_k <= 0:
                continue
            q_item = _normalize_quant_type(str(item[3])) if len(item) >= 4 and item[3] is not None else q_def
            if q_item not in QUANT_KERNEL_SPECS:
                q_item = q_def
            qk = QUANT_KERNEL_SPECS[q_item]
            default_bytes = int(round((float(rows_m) * float(cols_k) / float(qk.block_weights)) * float(qk.block_bytes)))
            n_bytes = int(item[2]) if len(item) >= 3 and item[2] is not None else default_bytes
            specs.append(
                MatrixShapeSpec(
                    name=f"layer_{idx}",
                    rows_m=rows_m,
                    cols_k=cols_k,
                    quant=q_item,
                    n_bytes=max(1, n_bytes),
                )
            )
    return specs


def gpu_mem_attainment_details(
    model: SiliconModel,
    batch_size: int,
    n_gpu_launches: int,
    *,
    quant_type: str | None = None,
    use_instruction_roofline: bool = False,
    layer_dims: Sequence[Any] | None = None,
    apply_tail_wave: bool = False,
) -> dict[str, Any]:
    """Layer-1 GPU memory bandwidth attainment eta_gpu_mem(B, arch, quant) with source metadata.

    - Default (`quant_type=None, use_instruction_roofline=False, apply_tail_wave=False`): exact v3.1 prior.
    - v3.2 opt-in (`quant_type` provided or `use_instruction_roofline=True`): derives eta_q(B)
      analytically via Ding & Williams (SC19) Instruction Roofline (`instruction_roofline.py`).
    - v3.4 opt-in (`apply_tail_wave=True` with `layer_dims`): scales B=1..8 MMVQ attainment by the
      post-C3 monotonic Little's Law worst-SM tail-wave efficiency `wave_eff_LT`.
    """
    resolved_arch = _resolve_roofline_arch(model)
    if n_gpu_launches <= 8 or (model.gpu_cc_major <= 0 and resolved_arch is None):
        return {
            "eta": 1.0,
            "eta_pre_tail_wave": 1.0,
            "wave_eff_lt": 1.0,
            "tail_wave_applied": False,
            "split_k_gain_pct": 0.0,
            "source": "bypass_low_launch_or_cpu",
            "arch": None,
            "quant_norm": _normalize_quant_type(quant_type),
            "primary_limiter": "NONE",
            "r_inst_headroom": None,
            "unpack_share_pct": None,
        }
    b_int = max(1, int(batch_size))
    cc = model.gpu_cc_major
    is_pascal = (0 < cc <= 6)

    def _apply_optional_tail_wave(
        eta_base: float,
        arch_name: str | None,
        q_default: str,
        base_source: str,
    ) -> tuple[float, float, bool, float, str]:
        if not apply_tail_wave or not layer_dims or arch_name not in GPU_ARCH_SPECS or b_int > 8:
            return eta_base, 1.0, False, 0.0, base_source
        specs = _coerce_layer_dims_to_matrix_specs(layer_dims, q_default)
        if not specs:
            return eta_base, 1.0, False, 0.0, base_source
        tw = compute_model_tail_wave_summary(arch_name, specs, batch_size=b_int, eval_split_k=True)
        w_eff = max(0.05, min(1.0, float(tw["wave_eff_lt"])))
        sk_gain = float(tw["split_k_gain_pct"])
        src = "v34_instruction_roofline_tail_wave" if base_source == "v32_instruction_roofline" else f"{base_source}_tail_wave"
        return eta_base * w_eff, w_eff, True, sk_gain, src

    if quant_type is not None or use_instruction_roofline:
        arch = resolved_arch
        q_norm = _normalize_quant_type(quant_type or "Q4_K")
        if arch in GPU_ARCH_SPECS and q_norm in QUANT_KERNEL_SPECS:
            if is_pascal:
                b_eval = min(b_int, 8)
                ir = predict_instruction_roofline(arch, q_norm, batch_size=b_eval)
                eta_ir = ir.eta_pred
                # Stock Pascal DP4A MMQ (__launch_bounds__(256, 2) in mmq-config-pascal-dp4a.cuh)
                # caps quantized B=2..8 tiles at 16 active warps/SM (2 blocks * 8 warps).
                if b_eval >= 2 and q_norm != "FP32" and ir.active_warps_per_sm > 16 and ir.eta_occ > 1e-9:
                    occ_cap = min(1.0, 16.0 / max(1e-9, ir.w_min_latency_hiding))
                    if occ_cap < ir.eta_occ:
                        mem_cap = ir.eta_mem_ceiling * (occ_cap / ir.eta_occ)
                        lsu_term = (
                            (ir.r_lsu_headroom ** -4.0)
                            if (ir.r_lsu_headroom > 1e-9 and ir.r_lsu_headroom < 1e9)
                            else 0.0
                        )
                        eta_ir = min(
                            ir.eta_pred,
                            mem_cap,
                            ir.r_inst_headroom,
                            ir.r_lsu_headroom,
                            (mem_cap ** -4.0 + ir.r_inst_headroom ** -4.0 + lsu_term) ** -0.25,
                        )
                eta_pre = max(0.52, eta_ir) if b_int > 8 else eta_ir
            else:
                # Tensor-Core NVIDIA (sm_75/sm_80/sm_86/sm_89/sm_120) + AMD RDNA + Apple Metal UMA:
                # use measured Cold-L2 B={1,4,8} eta_q_anchors when present, else anchor B=1 on
                # exact MMVQ Instruction Roofline and scale smoothly via log2(B).
                ir = predict_instruction_roofline(arch, q_norm, batch_size=1)
                arch_spec = GPU_ARCH_SPECS[arch]
                if arch_spec.is_uma:
                    eta_hi = 0.94
                elif cc == 7:
                    eta_hi = 0.88
                elif model.gpu_l2_bytes >= 16_000_000 and arch_spec.vendor == "nvidia":
                    eta_hi = 1.15
                else:
                    eta_hi = 0.96
                anchored_eta = _interpolate_eta_q_anchor(
                    model.eta_q_anchors, q_norm, b_int, eta_hi=eta_hi
                )
                if anchored_eta is not None:
                    eta_pre = anchored_eta
                    base_src = "v34_measured_eta_q_anchors"
                else:
                    s_b = max(0.0, min(1.0, math.log2(max(1.0, float(b_int))) / 6.0))
                    eta_pre = ir.eta_pred + (eta_hi - ir.eta_pred) * s_b
                    base_src = "v32_instruction_roofline"
            eta_eff, w_eff, tw_applied, sk_gain, src = _apply_optional_tail_wave(
                eta_pre, arch, q_norm, "v32_instruction_roofline" if is_pascal else base_src
            )
            return {
                "eta": round(float(eta_eff), 4),
                "eta_pre_tail_wave": round(float(eta_pre), 4),
                "wave_eff_lt": round(float(w_eff), 4),
                "tail_wave_applied": tw_applied,
                "split_k_gain_pct": round(float(sk_gain), 2),
                "source": src,
                "arch": arch,
                "quant_norm": q_norm,
                "primary_limiter": ir.primary_limiter,
                "r_inst_headroom": ir.r_inst_headroom,
                "unpack_share_pct": ir.unpack_share_pct,
            }

    if is_pascal:
        # Pascal sm_61 (no Tensor Cores): MMVQ at B=1 (~0.68), small-M MMQ dip at B=4..8 (~0.44), wider at B>8
        if b_int == 1:
            eta_v31 = 0.68
        elif b_int <= 8:
            t_m = min(1.0, (float(b_int) - 1.0) / 3.0)
            eta_v31 = 0.68 - 0.24 * t_m
        else:
            eta_v31 = 0.52
    else:
        eta_hi = 0.94 if model.is_uma else (0.88 if cc == 7 else (1.15 if model.gpu_l2_bytes >= 16_000_000 else 0.96))
        q_fallback = _normalize_quant_type(quant_type or "Q4_K")
        anchored_v31 = _interpolate_eta_q_anchor(model.eta_q_anchors, q_fallback, b_int, eta_hi=eta_hi)
        if anchored_v31 is not None:
            eta_v31 = anchored_v31
            base_v31_src = "v34_measured_eta_q_anchors"
        else:
            s_b = max(0.0, min(1.0, math.log2(max(1.0, float(b_int))) / 6.0))
            if cc == 7:
                eta_v31 = 0.64 + (0.88 - 0.64) * s_b
            else:
                eta_v31 = 0.78 + (eta_hi - 0.78) * s_b
            base_v31_src = "v31_arch_prior"
    arch_v31 = resolved_arch
    eta_eff, w_eff, tw_applied, sk_gain, src = _apply_optional_tail_wave(
        eta_v31, arch_v31, "Q4_K", "v31_arch_prior" if is_pascal else base_v31_src
    )
    return {
        "eta": round(float(eta_eff), 4) if tw_applied else float(eta_v31),
        "eta_pre_tail_wave": round(float(eta_v31), 4),
        "wave_eff_lt": round(float(w_eff), 4),
        "tail_wave_applied": tw_applied,
        "split_k_gain_pct": round(float(sk_gain), 2),
        "source": src,
        "arch": arch_v31,
        "quant_norm": None,
        "primary_limiter": "ARCH_PRIOR",
        "r_inst_headroom": None,
        "unpack_share_pct": None,
    }


def gpu_mem_attainment(
    model: SiliconModel,
    batch_size: int,
    n_gpu_launches: int,
    *,
    quant_type: str | None = None,
    use_instruction_roofline: bool = False,
    layer_dims: Sequence[Any] | None = None,
    apply_tail_wave: bool = False,
) -> float:
    """Layer-1 architecture/kernel prior: GPU memory bandwidth attainment eta_gpu_mem(B, arch, quant)."""
    return float(
        gpu_mem_attainment_details(
            model,
            batch_size,
            n_gpu_launches,
            quant_type=quant_type,
            use_instruction_roofline=use_instruction_roofline,
            layer_dims=layer_dims,
            apply_tail_wave=apply_tail_wave,
        )["eta"]
    )


def stage_wgt_transfer_us(
    stage_wgt_bytes: float,
    model: SiliconModel,
    *,
    n_stages: int = 1,
    pinned: bool = False,
    pipelined: bool = False,
    chunk_bytes: float = 0.0,
) -> float:
    """Predict S1b copy_wgt PCIe staging latency via Jacob-Ng-Wang two-stage bounce physics.

    Host mmap -> pinned bounce ring transfers 2*S DRAM bytes (1R+1W), so payload bounce rate
    is bw_bounce = 0.5 * bw_cpu_copy_gbps.
      - pinned=True: direct PCIe H2D at beta_h2d_gbps.
      - pinned=False, pipelined=False (default): exact serial harmonic sum
        beta_serial = 1 / (1/beta_pin + 1/bw_bounce).
      - pinned=False, pipelined=True: double-buffered chunk pipeline at
        beta_pipe = min(beta_pin, bw_bounce), plus exact fill/drain when chunk_bytes > 0.
    """
    if stage_wgt_bytes <= 0.0 or model.is_uma:
        return 0.0
    stages = float(max(1, int(n_stages)))
    fixed_us = stages * (model.alpha_us + model.t_sync_us)
    beta_pin = max(0.1, model.beta_h2d_gbps)
    if pinned:
        return fixed_us + (stage_wgt_bytes / 1e9) / beta_pin * 1e6
    cpu_copy = model.bw_cpu_copy_gbps if model.bw_cpu_copy_gbps > 0.1 else model.bw_cpu_gbps
    if cpu_copy > 0.1:
        bw_bounce = max(0.1, 0.5 * cpu_copy)
        if pipelined:
            beta_pipe = min(beta_pin, bw_bounce)
            xfer_us = (stage_wgt_bytes / 1e9) / beta_pipe * 1e6
            if chunk_bytes > 0.0:
                s_avg = stage_wgt_bytes / stages
                c_eff = min(s_avg, float(chunk_bytes))
                fill_drain_s = (c_eff / 1e9) * ((1.0 / beta_pin) + (1.0 / bw_bounce) - (1.0 / beta_pipe))
                xfer_us += stages * fill_drain_s * 1e6
            return fixed_us + xfer_us
        beta_stage = 1.0 / ((1.0 / beta_pin) + (1.0 / bw_bounce))
    elif model.beta_h2d_pageable_gbps > 0.1:
        beta_stage = model.beta_h2d_pageable_gbps
    else:
        beta_stage = beta_pin
    return fixed_us + (stage_wgt_bytes / 1e9) / max(0.1, beta_stage) * 1e6


def moe_router_sync_us(
    model: SiliconModel,
    *,
    n_moe_router_syncs: int,
    n_experts: int = 128,
    slot_map_elem_bytes: int = 4,
) -> float:
    """Pure Layer-0 MoE router D2H + sync + slot_map H2D + cold-launch restart latency (us).

    Formula per MoE layer boundary (zero fitted parameters):
        (d2h_flag_us + t_sync_us)
      + (alpha_us + slot_map_bytes / beta_h2d_gbps)
      + l_plus_or_us
    Returns 0.0 on UMA platforms or when n_moe_router_syncs <= 0.
    """
    n_syncs = int(n_moe_router_syncs)
    if n_syncs <= 0 or model.is_uma:
        return 0.0
    slot_map_bytes = float(max(1, int(n_experts))) * float(max(1, int(slot_map_elem_bytes)))
    per_layer_us = (
        (model.d2h_flag_us + model.t_sync_us)
        + (model.alpha_us + (slot_map_bytes / 1e9) / max(0.1, model.beta_h2d_gbps) * 1e6)
        + model.l_plus_or_us
    )
    return float(n_syncs) * per_layer_us


def compute_moe_admission_margin(
    model: SiliconModel,
    expert_bytes: float,
    *,
    async_hide_frac: float = 0.95,
    use_knee_bw: bool = False,
    min_admit_margin: float = 0.5,
    max_admit_margin: float = 2.0,
    min_ghost_margin: float = 0.25,
    max_ghost_margin: float = 0.8,
) -> dict[str, Any]:
    """Physics-derived Law-4 R_min break-even & adaptive ORION_W4_ADMIT_MARGIN (Slice M5).

    Derives the exact synchronous and async-effective break-even hit count:
        R_min_sync = T_upload_pcie / max(eps, T_cpu_expert - T_gpu_expert)
        C_up_eff   = (1 - h) * T_up_async + h * T_up_async * (1 - k_cpu_dma)
        R_min_eff  = C_up_eff / max(eps, T_cpu_expert - T_gpu_expert)
    Calibrated against bare-metal Gate R7b (async DMA hides ~95% of PCIe uploads on P52,
    so admit_margin=1.5 regresses gemma4-26b-mtp by -3.40% while ~1.0 is optimal):
      - Async PCIe 3.0/4.0/5.0 (`async_hide_frac ~ 0.92..0.95`): `admit_margin ~ 0.85..1.10`
      - Sync / low-overlap PCIe fallback (`async_hide_frac <= 0.50`): `admit_margin ~ 1.6..2.0`
      - UMA (`Strix Halo`, zero PCIe upload): `R_min = 0.0`, `admit_margin = 0.50`, `ghost = 0.25`
    """
    s_bytes = max(0.0, float(expert_bytes))
    hide = max(0.0, min(1.0, float(async_hide_frac)))
    lo_m = max(0.0, float(min_admit_margin))
    hi_m = max(lo_m, float(max_admit_margin))
    lo_g = max(0.0, float(min_ghost_margin))
    hi_g = max(lo_g, float(max_ghost_margin))

    bw_cpu_eff = (
        min(float(model.bw_cpu_gbps), float(model.bw_cpu_knee_gbps))
        if (use_knee_bw and model.bw_cpu_knee_gbps is not None and float(model.bw_cpu_knee_gbps) > 0.1)
        else float(model.bw_cpu_gbps)
    )
    bw_cpu_eff = max(0.1, bw_cpu_eff)
    bw_gpu_eff = max(0.1, float(model.bw_gpu_gbps))

    t_cpu_expert_us = (s_bytes / 1e9) / bw_cpu_eff * 1e6
    t_gpu_expert_us = (s_bytes / 1e9) / bw_gpu_eff * 1e6
    delta_t_hit_us = max(0.0, t_cpu_expert_us - t_gpu_expert_us)

    if model.is_uma or s_bytes <= 0.0:
        return {
            "expert_bytes": round(s_bytes, 1),
            "t_upload_pcie_us": 0.0,
            "t_cpu_expert_us": round(t_cpu_expert_us, 3),
            "t_gpu_expert_us": round(t_gpu_expert_us, 3),
            "delta_t_hit_us": round(delta_t_hit_us, 3),
            "imc_contention_tax_us": 0.0,
            "c_up_eff_us": 0.0,
            "r_min_sync": 0.0,
            "r_min_eff": 0.0,
            "admit_margin": round(lo_m, 3),
            "ghost_margin": round(lo_g, 3),
            "reset_mult": 8,
            "async_hide_frac": round(hide, 3),
            "regime": "UMA_ZERO_COPY" if model.is_uma else "ZERO_EXPERT_BYTES",
        }

    t_upload_pcie_us = pcie_transfer_us(s_bytes, model, direction="h2d", cpu_concurrent=False, n_transfers=1)
    t_upload_async_us = pcie_transfer_us(s_bytes, model, direction="h2d", cpu_concurrent=True, n_transfers=1)
    k_cd = max(0.1, min(1.0, float(model.k_cpu_dma)))
    imc_tax_us = (hide * t_upload_async_us * (1.0 - k_cd)) if hide > 0.0 else 0.0
    c_up_eff_us = ((1.0 - hide) * t_upload_async_us + imc_tax_us) if hide > 0.0 else t_upload_pcie_us

    if delta_t_hit_us <= 1e-9:
        return {
            "expert_bytes": round(s_bytes, 1),
            "t_upload_pcie_us": round(t_upload_pcie_us, 3),
            "t_cpu_expert_us": round(t_cpu_expert_us, 3),
            "t_gpu_expert_us": round(t_gpu_expert_us, 3),
            "delta_t_hit_us": 0.0,
            "imc_contention_tax_us": round(imc_tax_us, 3),
            "c_up_eff_us": round(c_up_eff_us, 3),
            "r_min_sync": 999999.0,
            "r_min_eff": 999999.0,
            "admit_margin": round(hi_m, 3),
            "ghost_margin": round(hi_g, 3),
            "reset_mult": 8,
            "async_hide_frac": round(hide, 3),
            "regime": "NO_GPU_SPEEDUP",
        }

    r_min_sync = t_upload_pcie_us / delta_t_hit_us
    r_min_eff = c_up_eff_us / delta_t_hit_us
    # Discrete VRAM eviction hysteresis baseline (0.80) + Law-4 exposed/IMC upload break-even (0.40 * R_min_eff)
    admit_margin = max(lo_m, min(hi_m, 0.80 + 0.40 * r_min_eff))
    ghost_margin = max(lo_g, min(hi_g, 0.45 * admit_margin))
    if admit_margin >= 1.45:
        regime = "PCIE_STRICT_GATE"
    elif admit_margin >= 0.75:
        regime = "PCIE_ASYNC_BALANCED"
    else:
        regime = "PCIE_FAST_LIBERAL"

    return {
        "expert_bytes": round(s_bytes, 1),
        "t_upload_pcie_us": round(t_upload_pcie_us, 3),
        "t_cpu_expert_us": round(t_cpu_expert_us, 3),
        "t_gpu_expert_us": round(t_gpu_expert_us, 3),
        "delta_t_hit_us": round(delta_t_hit_us, 3),
        "imc_contention_tax_us": round(imc_tax_us, 3),
        "c_up_eff_us": round(c_up_eff_us, 3),
        "r_min_sync": round(r_min_sync, 3),
        "r_min_eff": round(r_min_eff, 3),
        "admit_margin": round(admit_margin, 3),
        "ghost_margin": round(ghost_margin, 3),
        "reset_mult": 8,
        "async_hide_frac": round(hide, 3),
        "regime": regime,
    }


def predict_long_context_kv_scan_us(
    model: SiliconModel,
    *,
    ctx_len: int,
    n_kv_layers_gpu: int = 0,
    n_kv_layers_cpu: int = 0,
    n_kv_heads: int = 8,
    head_dim: int = 128,
    bytes_per_elem: float = 2.0,
    swa_window: int | None = None,
    n_swa_layers_gpu: int = 0,
    batch_size: int = 1,
    bt_verify_split: int | None = None,
    l3_cache_bytes: float = 9_437_184.0,
    gpu_kv_bw_eff: float = 0.85,
    cpu_kv_bw_eff: float = 0.85,
) -> dict[str, Any]:
    """Analytical O(L) long-context KV-cache memory scan roofline across GPU GDDR + CPU DDR.

    Computes exact K+V bytes scanned per step:
        bytes_per_tok_layer = 2 * n_kv_heads * head_dim * bytes_per_elem
    Splits global KV across GPU and CPU (Hybrid-ISWA / offloaded global KV) and caps optional
    sliding-window (SWA) GPU layers at min(ctx_len, swa_window).

    When bt_verify_split == 1 and batch_size > 1, models and flags the BT=1 B*L re-read bug
    where CPU FlashAttention scans the full CPU KV working set once per query token instead of
    tiling across the speculative verify batch.
    """
    L = max(0, int(ctx_len))
    b_int = max(1, int(batch_size))
    n_lg = max(0, int(n_kv_layers_gpu))
    n_lc = max(0, int(n_kv_layers_cpu))
    n_lswa = max(0, int(n_swa_layers_gpu))
    h_kv = max(0, int(n_kv_heads))
    hd = max(0, int(head_dim))
    bpe = max(0.0, float(bytes_per_elem))

    bytes_per_tok_layer = 2.0 * float(h_kv) * float(hd) * bpe
    eff_swa_len = min(L, max(0, int(swa_window))) if swa_window is not None else L

    gpu_global_bytes = float(n_lg) * float(L) * bytes_per_tok_layer
    gpu_swa_bytes = float(n_lswa) * float(eff_swa_len) * bytes_per_tok_layer
    gpu_kv_bytes = gpu_global_bytes + gpu_swa_bytes

    cpu_kv_bytes_1tok = float(n_lc) * float(L) * bytes_per_tok_layer
    if bt_verify_split is not None and int(bt_verify_split) > 0 and b_int > int(bt_verify_split):
        cpu_reread_mult = float(math.ceil(float(b_int) / float(int(bt_verify_split))))
    else:
        cpu_reread_mult = 1.0
    bt1_reread_bug = bool(bt_verify_split == 1 and b_int > 1 and cpu_kv_bytes_1tok > 0.0)
    cpu_kv_bytes_total = cpu_kv_bytes_1tok * cpu_reread_mult

    bw_gpu_kv = max(0.1, model.bw_gpu_gbps * max(0.05, min(1.0, float(gpu_kv_bw_eff))))
    bw_cpu_base = (
        model.bw_cpu_knee_gbps
        if (model.bw_cpu_knee_gbps is not None and model.bw_cpu_knee_gbps > 0.1)
        else model.bw_cpu_gbps
    )
    bw_cpu_kv = max(0.1, bw_cpu_base * max(0.05, min(1.0, float(cpu_kv_bw_eff))))

    t_gpu_kv_us = (gpu_kv_bytes / 1e9) / bw_gpu_kv * 1e6 if gpu_kv_bytes > 0.0 else 0.0
    t_cpu_kv_tiled_us = (cpu_kv_bytes_1tok / 1e9) / bw_cpu_kv * 1e6 if cpu_kv_bytes_1tok > 0.0 else 0.0
    t_cpu_kv_us = (cpu_kv_bytes_total / 1e9) / bw_cpu_kv * 1e6 if cpu_kv_bytes_total > 0.0 else 0.0
    bt1_excess_us = max(0.0, t_cpu_kv_us - t_cpu_kv_tiled_us)

    return {
        "ctx_len": L,
        "batch_size": b_int,
        "bytes_per_tok_layer": round(bytes_per_tok_layer, 3),
        "gpu_kv_bytes": round(gpu_kv_bytes, 1),
        "cpu_kv_bytes_1tok": round(cpu_kv_bytes_1tok, 1),
        "cpu_kv_bytes_total": round(cpu_kv_bytes_total, 1),
        "cpu_kv_reread_mult": round(cpu_reread_mult, 3),
        "cpu_kv_exceeds_l3": bool(cpu_kv_bytes_1tok > max(0.0, float(l3_cache_bytes))),
        "bt_verify_split": int(bt_verify_split) if bt_verify_split is not None else None,
        "bt1_reread_bug": bt1_reread_bug,
        "t_gpu_kv_us": round(t_gpu_kv_us, 3),
        "t_cpu_kv_us": round(t_cpu_kv_us, 3),
        "t_cpu_kv_tiled_us": round(t_cpu_kv_tiled_us, 3),
        "bt1_excess_cpu_kv_us": round(bt1_excess_us, 3),
        "t_total_kv_us": round(t_gpu_kv_us + t_cpu_kv_us, 3),
    }


def predict_moe_routing_skew_step(
    model: SiliconModel,
    *,
    batch_size: int = 1,
    expert_count: int = 128,
    experts_active: int = 8,
    ctas_per_expert: int = 16,
    zipf_s: float | None = None,
    empirical_counts: Sequence[int | float] | None = None,
    empirical_batch_b: int | None = None,
    gamma: float = 0.31,
    sm_count: int | None = None,
    tile_tokens: int | None = 8,
    blocks_per_sm: int = 2,
    kappa_tail: float = 0.0,
    beta_col: float = 0.025,
    static_partition: bool = False,
    moe_time_share: float = 0.65,
) -> dict[str, Any]:
    """Predict Weave E1-E5 MoE routing-skew straggler tail-wave penalty for a decode/verify batch."""
    from .spec_control import compute_moe_skew_tail_factor

    eff_sms = int(sm_count) if (sm_count is not None and int(sm_count) > 0) else (
        int(model.gpu_sm_count) if int(model.gpu_sm_count) > 0 else 82
    )
    eff_zipf = float(model.routing_skew_zipf) if zipf_s is None else max(0.0, float(zipf_s))
    res = compute_moe_skew_tail_factor(
        batch_size,
        expert_count,
        experts_active,
        sm_count=eff_sms,
        ctas_per_expert=ctas_per_expert,
        zipf_s=eff_zipf,
        empirical_counts=empirical_counts,
        empirical_batch_b=empirical_batch_b,
        gamma=gamma,
        tile_tokens=tile_tokens,
        blocks_per_sm=blocks_per_sm,
        kappa_tail=kappa_tail,
        beta_col=beta_col,
        static_partition=static_partition,
    )
    share = max(0.0, min(1.0, float(moe_time_share)))
    res["moe_time_share"] = round(share, 4)
    res["e2e_step_penalty_pct"] = round(float(res["straggler_wave_penalty_pct"]) * share, 4)
    return res


def predict_hybrid_step(
    model: SiliconModel, *, gpu_bytes: float, cpu_bytes: float, pcie_act_bytes: float = 0.0,
    n_pcie_xfers: int = 0, dma_upload_bytes: float = 0.0, n_dma_uploads: int = 0,
    n_gpu_launches: int = 0, use_cuda_graph: bool = True, overlap_gpu_cpu: bool = True, defer_dma_after_cpu: bool = True,
    batch_size: int = 1, gpu_weight_bytes: float | None = None, b_eff_compute: float | None = None,
    bytes_per_weight: float = 0.62, n_small_gpu_ops: int = 0, n_cpu_splits: int = 0,
    cpu_compute_bytes: float = 0.0, stage_wgt_bytes: float = 0.0, n_wgt_stages: int = 0,
    stage_pinned: bool = False, gpu_overlap_shadow_frac: float = 1.0, cpu_split_barrier_us: float | None = None,
    quant_type: str | None = None, use_instruction_roofline: bool = False,
    n_moe_router_syncs: int = 0, n_experts: int = 128,
    kv_scan: dict[str, Any] | None = None,
    free_vram_mib: float | None = None,
    graph_vram_floor_mib: float = 144.0,
    verify_batch_scratch_mib: float = 0.0,
    layer_dims: Sequence[Any] | None = None,
    apply_tail_wave: bool = False,
    routing_skew_zipf: float | None = None,
    experts_active: int = 8,
    ctas_per_expert: int = 16,
    empirical_expert_counts: Sequence[int | float] | None = None,
    moe_time_share: float = 0.65,
) -> dict[str, Any]:
    """Predict coupled hybrid CPU+GPU step time using System Model v3.1/v3.2/v3.3 Layer-0/1 physics."""
    bw_gpu_solo, bw_cpu_solo = model.bw_gpu_gbps, model.bw_cpu_gbps
    bw_gpu, bw_cpu = bw_gpu_solo, bw_cpu_solo
    if overlap_gpu_cpu and gpu_bytes > 0.0 and cpu_bytes > 0.0:
        if model.is_uma:
            if model.k_gpu_cpu < 0.99 or model.k_cpu_gpu < 0.99:
                bw_gpu = max(0.1, bw_gpu * model.k_gpu_cpu)
                bw_cpu = max(0.1, bw_cpu * model.k_cpu_gpu)
            else:
                bw_gpu = effective_pool_bw(bw_gpu, 2, model.uma_pool_alpha)
                bw_cpu = effective_pool_bw(bw_cpu, 2, model.uma_pool_alpha)
        elif model.e_mem_cpu_gpu < 0.99 and (model.k_cpu_gpu < 0.99 or model.k_gpu_cpu < 0.99):
            bw_gpu = max(0.1, bw_gpu * model.k_gpu_cpu)
            bw_cpu = max(0.1, bw_cpu * model.k_cpu_gpu)
    cpu_bw_scale = bw_cpu / max(1e-6, bw_cpu_solo)

    b_int = max(1, int(batch_size))
    b_eff = float(b_eff_compute) if b_eff_compute is not None else float(b_int)
    w_bytes = float(gpu_weight_bytes) if gpu_weight_bytes is not None else max(0.0, gpu_bytes)

    # 1. GPU memory attainment + FLOPS compute roofline + non-GEMM small-op execution floor
    eta_det = gpu_mem_attainment_details(
        model,
        b_int,
        n_gpu_launches,
        quant_type=quant_type,
        use_instruction_roofline=use_instruction_roofline,
        layer_dims=layer_dims,
        apply_tail_wave=apply_tail_wave,
    )
    eta_mem = float(eta_det["eta"])
    t_gpu_mem = (max(0.0, gpu_bytes) / 1e9) / max(0.1, bw_gpu * eta_mem) * 1e6
    t_gpu_mem_solo = (max(0.0, gpu_bytes) / 1e9) / max(0.1, bw_gpu_solo * eta_mem) * 1e6
    t_gpu_comp = 0.0
    t_gpu_small = 0.0
    t_per_sm_used = (
        float(model.small_op_floor_us)
        if (model.small_op_floor_us is not None and float(model.small_op_floor_us) > 0.0)
        else (max(2.5, model.l_plus_or_us) if model.l_plus_or_us > 0.0 else 4.5)
    )
    if n_gpu_launches > 8 and (model.gpu_cc_major > 0 or eta_det["arch"] is not None):
        n_sm_ops = n_small_gpu_ops if n_small_gpu_ops > 0 else int(round(0.45 * n_gpu_launches))
        t_gpu_small = float(n_sm_ops) * t_per_sm_used
        is_pascal_comp = (0 < model.gpu_cc_major <= 6)
        min_b_comp = 16 if is_pascal_comp else 8
        if w_bytes > 0.0 and model.gpu_quant_tops > 0.0 and b_int >= min_b_comp:
            bpw = max(0.25, float(bytes_per_weight))
            gpu_flops = 2.0 * b_eff * (w_bytes / bpw)
            if is_pascal_comp:
                peak_eff_tops = 0.42 * model.gpu_quant_tops * (b_eff / (b_eff + 8.0))
            elif model.gpu_cc_major == 7:
                peak_eff_tops = 0.48 * model.gpu_quant_tops * (b_eff / (b_eff + 48.0))
            else:
                peak_eff_tops = 0.40 * model.gpu_quant_tops * (b_eff / (b_eff + 40.0))
            t_gpu_comp = (gpu_flops / 1e12) / max(0.05, peak_eff_tops) * 1e6
    t_kv_gpu = max(0.0, float(kv_scan.get("t_gpu_kv_us", 0.0))) if kv_scan else 0.0
    t_kv_cpu = max(0.0, float(kv_scan.get("t_cpu_kv_us", 0.0))) if kv_scan else 0.0
    eff_skew = max(0.0, float(model.routing_skew_zipf) if routing_skew_zipf is None else float(routing_skew_zipf))
    skew_res: dict[str, Any] | None = None
    t_gpu_skew = 0.0
    if (eff_skew > 0.0 or empirical_expert_counts is not None or routing_skew_zipf is not None) and n_experts > 1:
        skew_res = predict_moe_routing_skew_step(
            model,
            batch_size=b_int,
            expert_count=n_experts,
            experts_active=experts_active,
            ctas_per_expert=ctas_per_expert,
            zipf_s=eff_skew,
            empirical_counts=empirical_expert_counts,
            moe_time_share=moe_time_share,
        )
        t_gpu_skew = t_gpu_mem * max(0.0, min(1.0, float(moe_time_share))) * max(0.0, float(skew_res["tail_factor"]) - 1.0)
    t_gpu = max(t_gpu_mem, t_gpu_comp) + t_gpu_small + t_kv_gpu + t_gpu_skew
    t_gpu_uncontended = max(t_gpu_mem_solo, t_gpu_comp) + t_gpu_small + t_kv_gpu + t_gpu_skew

    # 2. CPU-MoE B_k20 loaded-latency knee + split barrier + AVX2 prefill compute roofline
    eff_barrier_us = (
        max(0.0, float(cpu_split_barrier_us))
        if cpu_split_barrier_us is not None
        else (
            max(0.0, float(model.omp_barrier_us))
            if (model.omp_barrier_us is not None and math.isfinite(float(model.omp_barrier_us)))
            else 95.0
        )
    )
    if n_cpu_splits >= 2 and cpu_bytes > 0.0:
        bw_cpu_eff_solo = (
            model.bw_cpu_knee_gbps
            if (model.bw_cpu_knee_gbps is not None and model.bw_cpu_knee_gbps > 0.1)
            else 0.72 * bw_cpu_solo
        )
        bw_cpu_eff = max(0.1, bw_cpu_eff_solo * cpu_bw_scale)
        t_cpu_mem = (max(0.0, cpu_bytes) / 1e9) / max(0.1, bw_cpu_eff) * 1e6
        t_cpu_mem_solo = (max(0.0, cpu_bytes) / 1e9) / max(0.1, bw_cpu_eff_solo) * 1e6
        t_cpu_comp = 0.0
        if b_int > 8 and cpu_compute_bytes > 0.0:
            phys_c = model.cpu_phys_cores if model.cpu_phys_cores > 0 else 6
            cpu_flops = 2.0 * (cpu_compute_bytes / max(0.25, float(bytes_per_weight)))
            cpu_tops_eff = max(0.05, float(phys_c) * 0.042)
            t_cpu_comp = (cpu_flops / 1e12) / cpu_tops_eff * 1e6
        t_cpu_ovl_base = float(n_cpu_splits) * eff_barrier_us + max(t_cpu_mem, t_cpu_comp) + t_kv_cpu
        t_cpu_solo = float(n_cpu_splits) * eff_barrier_us + max(t_cpu_mem_solo, t_cpu_comp) + t_kv_cpu
    else:
        t_cpu_ovl_base = (max(0.0, cpu_bytes) / 1e9) / max(0.1, bw_cpu) * 1e6 + t_kv_cpu
        t_cpu_solo = (max(0.0, cpu_bytes) / 1e9) / max(0.1, bw_cpu_solo) * 1e6 + t_kv_cpu

    # 3. DMA + IMC contention + S1b copy_wgt staging + opt-in v3.3 MoE router sync
    dma_ovl = (dma_upload_bytes > 0.0) and (not defer_dma_after_cpu) and (cpu_bytes > 0.0)
    t_dma_serial = pcie_transfer_us(dma_upload_bytes, model, direction="h2d", cpu_concurrent=False, n_transfers=n_dma_uploads)
    t_dma = pcie_transfer_us(dma_upload_bytes, model, direction="h2d", cpu_concurrent=dma_ovl, n_transfers=n_dma_uploads)
    k_cd = max(0.1, min(1.0, model.k_cpu_dma))
    imc_pen = min(t_dma * (1.0 - k_cd), t_cpu_ovl_base * ((1.0 / k_cd) - 1.0)) if dma_ovl else 0.0
    t_cpu_eff = t_cpu_ovl_base + imc_pen
    exposed_dma = max(0.0, t_dma - t_cpu_eff) if dma_ovl else (t_dma if dma_upload_bytes > 0.0 else 0.0)

    t_copy_wgt = stage_wgt_transfer_us(
        stage_wgt_bytes, model, n_stages=max(1, n_wgt_stages), pinned=stage_pinned,
    ) if stage_wgt_bytes > 0.0 else 0.0

    t_pcie = pcie_transfer_us(pcie_act_bytes, model, direction="d2h", n_transfers=n_pcie_xfers)
    t_sync_handoff = (
        float(n_pcie_xfers) * (model.d2h_flag_us + model.t_sync_us)
        if (n_pcie_xfers >= 2 and not model.is_uma and n_cpu_splits >= 2)
        else 0.0
    )
    t_sync_router = moe_router_sync_us(
        model,
        n_moe_router_syncs=n_moe_router_syncs,
        n_experts=n_experts,
    )
    t_pcie_tot = t_pcie + t_sync_handoff + t_sync_router
    cliff = cuda_graph_vram_cliff_penalty(
        n_gpu_launches,
        model,
        use_cuda_graph=use_cuda_graph,
        free_vram_mib=free_vram_mib,
        graph_vram_floor_mib=graph_vram_floor_mib,
        verify_batch_scratch_mib=verify_batch_scratch_mib,
    )
    t_ctrl = float(cliff["t_ctrl_us"])

    # 4. Partial GPU shadow overlap + exact piecewise multiplicative shared-TDP slowdown
    sh_frac = max(0.0, min(1.0, float(gpu_overlap_shadow_frac)))
    t_gpu_shadow = t_gpu * sh_frac
    t_gpu_serial = t_gpu - t_gpu_shadow
    if overlap_gpu_cpu and model.shared_tdp_detected and t_gpu_shadow > 0.0 and t_cpu_eff > 0.0:
        t_ovl_both = multiplicative_tdp_overlap_us(
            t_gpu_shadow,
            t_cpu_eff,
            gpu_clock_ret_both=model.gpu_clock_ret_both,
            cpu_clock_ret_both=model.cpu_clock_ret_both,
            shared_tdp_detected=True,
        )
        t_tdp = max(0.0, t_ovl_both - max(t_gpu_shadow, t_cpu_eff))
    else:
        t_tdp = 0.0

    serial = t_gpu_uncontended + t_cpu_solo + t_pcie_tot + t_dma_serial + t_copy_wgt + t_ctrl
    overlapped = (
        t_gpu_serial + max(t_gpu_shadow, t_cpu_eff) + t_pcie_tot + exposed_dma + t_copy_wgt + t_ctrl + t_tdp
    ) if overlap_gpu_cpu else serial
    out = {
        "t_gpu_us": round(t_gpu, 3), "t_gpu_mem_us": round(t_gpu_mem, 3),
        "t_gpu_comp_us": round(t_gpu_comp, 3), "t_gpu_small_us": round(t_gpu_small, 3),
        "t_kv_scan_gpu_us": round(t_kv_gpu, 3), "t_kv_scan_cpu_us": round(t_kv_cpu, 3),
        "t_kv_scan_total_us": round(t_kv_gpu + t_kv_cpu, 3),
        "eta_gpu_mem": round(eta_mem, 4),
        "eta_source": str(eta_det["source"]),
        "wave_eff_lt": float(eta_det["wave_eff_lt"]),
        "tail_wave_applied": bool(eta_det["tail_wave_applied"]),
        "split_k_gain_pct": float(eta_det["split_k_gain_pct"]),
        "quant_type": eta_det["quant_norm"],
        "eta_primary_limiter": str(eta_det["primary_limiter"]),
        "t_cpu_solo_us": round(t_cpu_solo, 3), "t_cpu_eff_us": round(t_cpu_eff, 3),
        "imc_penalty_us": round(imc_pen, 3), "t_pcie_act_us": round(t_pcie_tot, 3),
        "t_sync_router_us": round(t_sync_router, 3),
        "t_dma_us": round(t_dma, 3), "exposed_dma_us": round(exposed_dma, 3),
        "t_copy_wgt_us": round(t_copy_wgt, 3),
        "t_ctrl_us": round(t_ctrl, 3), "t_tdp_us": round(t_tdp, 3),
        "graph_cliff_active": bool(cliff["graph_cliff_active"]),
        "graph_skip_fraction": float(cliff["graph_skip_fraction"]),
        "skip_low_vram_penalty_us": float(cliff["skip_low_vram_penalty_us"]),
        "recommended_mc_trim_mib": float(cliff["recommended_mc_trim_mib"]),
        "serial_us": round(serial, 3), "overlapped_us": round(overlapped, 3),
        "overlap_speedup": round(serial / max(1e-6, overlapped), 3),
        "optimal_gpu_hit_fraction": round(bw_gpu / max(1e-6, bw_gpu + bw_cpu), 4),
        "e_mem_cpu_gpu": round(model.e_mem_cpu_gpu, 4),
        "cpu_knee_bw_gbps": round(model.bw_cpu_knee_gbps, 3) if model.bw_cpu_knee_gbps is not None else None,
        "omp_barrier_us_used": round(eff_barrier_us, 3),
        "small_op_floor_us_used": round(t_per_sm_used, 3),
    }
    if skew_res is not None:
        out["t_gpu_skew_us"] = round(t_gpu_skew, 3)
        out["u_eff"] = float(skew_res["u_eff"])
        out["max_expert_tokens"] = float(skew_res["max_expert_tokens"])
        out["straggler_wave_penalty_pct"] = float(skew_res["straggler_wave_penalty_pct"])
        out["recommended_schedule"] = str(skew_res["recommended_schedule"])
        out["moe_routing_skew"] = skew_res
    return out


def dag_report_to_ascii(result: dict[str, Any], title: str = "LAWS 2-3 DAG SOLVER", max_width: int = 74) -> str:
    w = max(56, min(74, int(max_width)))
    inner, bar = w - 4, "+" + "-" * (w - 2) + "+"
    def _row(s: str) -> str:
        c = s.replace("\t", " ").replace("\u2014", "-").replace("\u2013", "-")
        return f"| {(c[: inner - 3] + '...') if len(c) > inner else c:<{inner}} |"
    lines = [bar, _row(title), bar] + [_row(f"  {k}: {v}") for k, v in result.items() if isinstance(v, (int, float, str, bool))] + [bar]
    return "\n".join(lines) + "\n"
