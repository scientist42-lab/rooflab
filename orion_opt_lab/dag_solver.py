"""Laws 1-3: Coupled Resource, Contention, and Max-Plus Critical-Path DAG Solver.

Parameterized directly from Layer 0 `silicon_profile.json` measurements:
  - Law 2: Exact periodic Max-Plus cycle mean (Dinkelbach/Lawler cycle-ratio for
    delays h >= 0), finite-DAG CPM, Theorem 1 overlap, and Theorem 2 buffer depth.
  - Law 3: Coupled IMC+PCIe-DMA contention (`k_cpu_dma`, `k_dma_cpu`), PCIe
    `alpha + size/beta`, UMA sub-additive pool scaling, and shared-TDP slowdown.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


@dataclass(frozen=True)
class SiliconModel:
    """Measured Layer 0 (v1/v2) silicon constants driving Laws 1-4."""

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
        bw_cpu = max(0.5, float(cpu.get("peak_read_gbps") or cpu.get("peak_triad_gbps") or 36.0))
        bw_gpu = max(0.5, float(gmem.get("peak_read_gbps") or gmem.get("peak_copy_gbps") or (bw_cpu if not raw.get("gpu_available") else 80.0)))
        is_uma = bool(gdev.get("integrated", False))
        knee_v = ll.get("b_knee_20pct_gbps")
        return cls(
            profile_id=str(gdev.get("arch") or "cpu_only"), bw_cpu_gbps=bw_cpu, bw_gpu_gbps=bw_gpu,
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
            shared_tdp_detected=bool(therm.get("shared_tdp_detected", False)), is_uma=is_uma,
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


def _find_negative_cycle(verts: list[str], we: list[tuple[str, str, float, int]]) -> list[int] | None:
    dist = {v: 0.0 for v in verts}
    p_edge: dict[str, int] = {}
    p_node: dict[str, str] = {}
    last: str | None = None
    for _ in range(len(verts)):
        last = None
        for idx, (u, v, cost, _) in enumerate(we):
            if dist[u] + cost < dist[v] - 1e-12:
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
    zero_h = [(e.src, e.dst, -e.weight_us, i) for i, e in enumerate(edges) if e.delay_h == 0]
    if zero_h and _find_negative_cycle(verts, zero_h) is not None:
        raise ValueError("Periodic graph contains a positive-weight zero-delay (h=0) cycle")

    lam, best_idx, iters = -1e18, [], 0
    for _ in range(max(8, len(edges) * 4)):
        iters += 1
        cur_lam = 0.0 if lam < -1e17 else lam
        cyc = _find_negative_cycle(verts, [(e.src, e.dst, cur_lam * e.delay_h - e.weight_us, i) for i, e in enumerate(edges)])
        if cyc is None:
            break
        sum_w = sum(edges[i].weight_us for i in cyc)
        sum_h = sum(edges[i].delay_h for i in cyc)
        if sum_h <= 0:
            raise ValueError("Zero-delay positive cycle detected")
        new_lam = sum_w / float(sum_h)
        if new_lam <= lam + 1e-12:
            break
        lam, best_idx = new_lam, cyc
    return {
        "lambda_star_us": round(0.0 if lam < -1e17 else lam, 4),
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
    return 0.0 if (f_nom_mhz <= 1e-6 or obs_us <= 0.0) else obs_us * max(0.0, 1.0 - f_obs_mhz / f_nom_mhz) * max(0.0, beta_freq)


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


def predict_hybrid_step(
    model: SiliconModel, *, gpu_bytes: float, cpu_bytes: float, pcie_act_bytes: float = 0.0,
    n_pcie_xfers: int = 0, dma_upload_bytes: float = 0.0, n_dma_uploads: int = 0,
    n_gpu_launches: int = 0, use_cuda_graph: bool = True, overlap_gpu_cpu: bool = True, defer_dma_after_cpu: bool = True,
) -> dict[str, Any]:
    """Predict coupled hybrid CPU+GPU step time using Layer 0 (v1/v2) silicon constants."""
    bw_gpu, bw_cpu = model.bw_gpu_gbps, model.bw_cpu_gbps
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
    t_gpu = (max(0.0, gpu_bytes) / 1e9) / max(0.1, bw_gpu) * 1e6
    t_cpu_solo = (max(0.0, cpu_bytes) / 1e9) / max(0.1, bw_cpu) * 1e6

    dma_ovl = (dma_upload_bytes > 0.0) and (not defer_dma_after_cpu) and (cpu_bytes > 0.0)
    t_dma = pcie_transfer_us(dma_upload_bytes, model, direction="h2d", cpu_concurrent=dma_ovl, n_transfers=n_dma_uploads)
    k_cd = max(0.1, min(1.0, model.k_cpu_dma))
    imc_pen = min(t_dma * (1.0 - k_cd), t_cpu_solo * ((1.0 / k_cd) - 1.0)) if dma_ovl else 0.0
    t_cpu_eff = t_cpu_solo + imc_pen
    exposed_dma = max(0.0, t_dma - t_cpu_eff) if dma_ovl else (t_dma if dma_upload_bytes > 0.0 else 0.0)
    t_pcie = pcie_transfer_us(pcie_act_bytes, model, direction="d2h", n_transfers=n_pcie_xfers)
    t_ctrl = loggp_control_us(n_gpu_launches, model, use_cuda_graph=use_cuda_graph)
    t_tdp = (min(t_gpu, t_cpu_eff) * max(0.0, 1.0 - min(model.cpu_clock_ret_both, model.gpu_clock_ret_both))) if (overlap_gpu_cpu and model.shared_tdp_detected and t_gpu > 0.0 and t_cpu_eff > 0.0) else 0.0

    serial = t_gpu + t_cpu_solo + t_pcie + t_dma + t_ctrl
    overlapped = (max(t_gpu, t_cpu_eff) + t_pcie + exposed_dma + t_ctrl + t_tdp) if overlap_gpu_cpu else serial
    return {
        "t_gpu_us": round(t_gpu, 3), "t_cpu_solo_us": round(t_cpu_solo, 3), "t_cpu_eff_us": round(t_cpu_eff, 3),
        "imc_penalty_us": round(imc_pen, 3), "t_pcie_act_us": round(t_pcie, 3), "t_dma_us": round(t_dma, 3),
        "exposed_dma_us": round(exposed_dma, 3), "t_ctrl_us": round(t_ctrl, 3), "t_tdp_us": round(t_tdp, 3),
        "serial_us": round(serial, 3), "overlapped_us": round(overlapped, 3),
        "overlap_speedup": round(serial / max(1e-6, overlapped), 3),
        "optimal_gpu_hit_fraction": round(bw_gpu / max(1e-6, bw_gpu + bw_cpu), 4),
        "e_mem_cpu_gpu": round(model.e_mem_cpu_gpu, 4),
        "cpu_knee_bw_gbps": round(model.bw_cpu_knee_gbps, 3) if model.bw_cpu_knee_gbps is not None else None,
    }


def dag_report_to_ascii(result: dict[str, Any], title: str = "LAWS 2-3 DAG SOLVER", max_width: int = 74) -> str:
    w = max(56, min(74, int(max_width)))
    inner, bar = w - 4, "+" + "-" * (w - 2) + "+"
    def _row(s: str) -> str:
        c = s.replace("\t", " ").replace("\u2014", "-").replace("\u2013", "-")
        return f"| {(c[: inner - 3] + '...') if len(c) > inner else c:<{inner}} |"
    lines = [bar, _row(title), bar] + [_row(f"  {k}: {v}") for k, v in result.items() if isinstance(v, (int, float, str, bool))] + [bar]
    return "\n".join(lines) + "\n"
