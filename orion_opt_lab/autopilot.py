"""Cross-Hardware 1-Command Autonomous Optimizer (`orion-opt-lab autopilot`).

Unified 4-stage pipeline with Glass-Box pure-ASCII live terminal output (<= 78 cols):
  Stage 0: Multi-vendor host hardware auto-discovery (NVIDIA CUDA, AMD ROCm/Vulkan
           UMA + TTM/GTT health check, Apple Silicon Metal UMA, CPU-only) + emits
           Layer-0 v2 `host_silicon_profile.json`.
  Stage 1: GGUF target (+ optional drafter) geometry parsing, coupled Von-Neumann
           solver across Top-K Pareto profiles (`speed`, `long_ctx`, `multi_slot`),
           hardware-specific backend/flag matrix, Von-Neumann Bottleneck Breakdown
           (% of Silicon Ceiling), and explicit 1-line "Why" per chosen flag.
  Stage 1.5 (opt-in `--sweep`): Physics-pruned Taguchi L9 orthogonal array centered
           around the Von-Neumann optimum (`doe_tuner.py`), dropping infeasible
           OOM / CUDA-Graph cliff points before execution.
  Stage 2 (opt-in `--run-ab`): Alternating AB/BA benchmark gate (`test_runner.py`)
           with live per-pair Glass-Box line (delta %, 95% CI, Peak VRAM/GTT, Swap,
           Parity, STAT_WIN/REJECT). Gracefully skipped under `--plan-only`.
  Stage 3: Emits ready-to-use `autopilot_preset.ini`, executable `run_optimized.sh`,
           `autopilot_report.md`, and strict finite `autopilot_summary.json`.
"""

from __future__ import annotations

import json
import math
import os
import shlex
import sys
from pathlib import Path
from typing import Any, Callable, TextIO

from .dag_solver import SiliconModel, predict_hybrid_step
from .doe_tuner import Factor, analyze_taguchi, generate_taguchi_design
from .hw_probe import validate_silicon_profile
from .optimize import (
    geometry_from_preset,
    read_gguf_model_geometry,
    solve_coupled_optimum,
)
from .roofline_probe import detect_host_silicon
from .test_runner import run_oneshot_gate

__all__ = [
    "AUTOPILOT_SCHEMA_VERSION",
    "build_physics_pruned_l9_sweep",
    "render_autopilot_glass_box",
    "run_autopilot",
]

AUTOPILOT_SCHEMA_VERSION = "1.0.0"
MAX_BOX_WIDTH = 78


# ---------------------------------------------------------------------------
# Pure-ASCII Glass-Box Formatting Helpers (<= 78 cols, 0 em/en-dashes)
# ---------------------------------------------------------------------------


def _ascii_clean(text: str) -> str:
    """Enforce strict pure-ASCII with zero em-dashes or en-dashes."""
    cleaned = (
        str(text)
        .replace("\u2014", "-")
        .replace("\u2013", "-")
        .replace("\u2212", "-")
        .replace("\u00d7", "x")
        .replace("\u2264", "<=")
        .replace("\u2265", ">=")
    )
    return cleaned.encode("ascii", errors="replace").decode("ascii")


def _wrap_line(text: str, max_len: int) -> list[str]:
    clean = _ascii_clean(text)
    if len(clean) <= max_len:
        return [clean]
    out: list[str] = []
    cur = clean
    while len(cur) > max_len:
        cut = cur.rfind(" ", 0, max_len + 1)
        if cut <= max_len // 3:
            cut = max_len
        out.append(cur[:cut].rstrip())
        cur = "  " + cur[cut:].lstrip()
    if cur.strip():
        out.append(cur)
    return out or [""]


def _box_panel(title: str, body_lines: list[str], width: int = MAX_BOX_WIDTH) -> str:
    w = min(MAX_BOX_WIDTH, max(60, int(width)))
    inner = w - 4
    border = "+" + "-" * (w - 2) + "+"
    rows = [border]
    for tline in _wrap_line(title, inner):
        rows.append(f"| {tline:<{inner}} |")
    rows.append(border)
    for line in body_lines:
        if line == "---":
            rows.append(border)
            continue
        for wline in _wrap_line(line, inner):
            rows.append(f"| {wline:<{inner}} |")
    rows.append(border)
    return "\n".join(rows)


def _ascii_bar(pct: float, width: int = 16) -> str:
    p = max(0.0, min(100.0, float(pct)))
    filled = int(round((p / 100.0) * width))
    return "[" + ("#" * filled) + ("." * (width - filled)) + "]"


def _sanitize_for_json(obj: Any) -> Any:
    """Guarantee strict finite JSON values (no NaN/Inf)."""
    if isinstance(obj, float):
        return round(obj, 6) if math.isfinite(obj) else 0.0
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Hardware-Specific Flag Synthesis & 1-Line "Why" Rationales
# ---------------------------------------------------------------------------


def _select_runtime_ubatch(
    topology_class: str,
    placement: str,
    solver_ubatch: int,
    usable_gpu_mib: float,
) -> tuple[int, str]:
    """Select serving micro-batch `-ub` per hardware topology and placement."""
    if placement == "hybrid_moe_cache":
        return (
            int(solver_ubatch),
            f"Verify/decode micro-batch={solver_ubatch} keeps hybrid MoE expert fan-out and VRAM scratch below cliff.",
        )
    if topology_class == "discrete_cuda" and usable_gpu_mib >= 16000.0 and placement == "full_gpu":
        return (
            2048 if usable_gpu_mib >= 22000.0 else 1024,
            "Large prefill micro-batch saturates Tensor Core GEMM tiles on 24 GiB GDDR6X without VRAM pressure.",
        )
    if topology_class in ("uma_amd_apu", "uma_apple_metal", "discrete_rocm") and placement == "full_gpu":
        return (
            1024,
            "1024-token micro-batch balances prompt prefill throughput against UMA/RDNA scratchpad residency.",
        )
    if placement == "cpu_only":
        return (
            512,
            "512-token micro-batch fits CPU L2/L3 cache tiles during prompt processing while avoiding RAM spikes.",
        )
    return (
        512,
        "Balanced 512-token micro-batch avoids transient VRAM spikes during prompt ingestion.",
    )


def _select_spec_draft_max(
    topology_class: str,
    placement: str,
    solver_k_star: int,
    has_drafter: bool,
    is_moe: bool,
) -> tuple[int, str]:
    if not has_drafter:
        return 0, "No drafter GGUF supplied; speculative decoding disabled."
    if placement == "cpu_only":
        return 0, "Disabled on CPU-only placement where extra verification weights amplify DDR bandwidth."
    if topology_class == "discrete_cuda" and placement == "full_gpu" and not is_moe:
        k_val = max(5, min(8, solver_k_star if solver_k_star >= 5 else 6))
        return k_val, f"Full-GPU dense verify amortizes GDDR6X reads up to K={k_val} draft tokens per step."
    if topology_class == "discrete_cuda" and placement == "full_gpu" and is_moe:
        k_val = max(3, min(6, solver_k_star if solver_k_star >= 3 else 5))
        return k_val, f"Full-GPU MoE verify caps draft depth at K={k_val} before unique-expert fan-out saturates bus."
    k_val = max(2, min(4, solver_k_star if solver_k_star > 0 else 3))
    return k_val, f"Bounded draft depth K={k_val} avoids MoE expert fan-out cliff on constrained VRAM/UMA bus."


def _build_candidate_flags_and_why(
    *,
    opt_report: dict[str, Any],
    geom: Any,
    ctx_size: int,
    slots: int,
    topology_class: str,
    gpu_arch: str,
    phys_cores: int,
    usable_gpu_mib: float,
    model_arg: str,
    drafter_arg: str | None,
    backend_recs: list[dict[str, Any]],
) -> tuple[list[str], dict[str, str], list[dict[str, str]], dict[str, Any]]:
    """Build hardware-specific llama-server flags, env vars, and explicit 1-line 'Why' rationales."""
    best = opt_report["stage1_static_config"]
    ms = opt_report["model_summary"]
    wl = geom.workload
    placement = str(best["placement"])
    kv_dtype = str(best["kv_dtype"])
    kv_loc = str(best.get("kv_location", "vram"))
    is_moe = bool(wl.is_sparse_moe)
    moe_cache_mib = int(round(float(best.get("moe_cache_mib", 0.0))))
    k_table = (opt_report.get("stage2_online_policy") or {}).get("table") or []
    solver_k_star = max((int(r.get("k_star", 0)) for r in k_table), default=0)

    ubatch, ub_why = _select_runtime_ubatch(
        topology_class, placement, int(best.get("ubatch", 8)), usable_gpu_mib
    )
    has_drafter = bool(drafter_arg) or str(ms.get("draft_kind", "none")) != "none"
    k_draft, k_why = _select_spec_draft_max(topology_class, placement, solver_k_star, has_drafter, is_moe)

    flags: list[str] = ["-m", model_arg, "-fit", "off", "-c", str(ctx_size)]
    rationales: list[dict[str, str]] = []
    env_vars: dict[str, str] = dict(best.get("env_vars") or {})

    # 1. Placement / -ngl / --moe-cache-mib
    if placement == "full_gpu":
        flags.extend(["-ngl", "99"])
        if topology_class in ("uma_amd_apu", "uma_apple_metal"):
            rationales.append(
                {
                    "flag": "-ngl 99",
                    "why": f"Model ({wl.total_weight_mib:.0f} MiB) fits inside {usable_gpu_mib:.0f} MiB UMA GPU pool; zero CPU-GPU split.",
                }
            )
        else:
            rationales.append(
                {
                    "flag": "-ngl 99",
                    "why": f"All {wl.n_layers} layers + KV fit inside {usable_gpu_mib:.0f} MiB VRAM; zero PCIe weight traffic.",
                }
            )
    elif placement == "hybrid_moe_cache":
        flags.extend(["-ngl", "99", "-ot", r"\.ffn_.*_exps=CPU"])
        rationales.append(
            {
                "flag": "-ngl 99 -ot \\.ffn_.*_exps=CPU",
                "why": "Pins dense attention/shared tensors on GPU while streaming sparse MoE experts from host RAM.",
            }
        )
        if moe_cache_mib >= 64:
            flags.extend(["--moe-cache-mib", str(moe_cache_mib)])
            cliff_note = (
                "clamped below 144 MiB CUDA-Graph skip cliff"
                if topology_class == "discrete_cuda"
                else "sized for hot-expert hit rate"
            )
            rationales.append(
                {
                    "flag": f"--moe-cache-mib {moe_cache_mib}",
                    "why": f"Caches hot routed MoE experts in VRAM ({cliff_note}); cuts host RAM traffic.",
                }
            )
    elif placement == "hybrid_layer_split":
        ngl_val = max(1, int(wl.n_layers) // 2)
        flags.extend(["-ngl", str(ngl_val)])
        rationales.append(
            {
                "flag": f"-ngl {ngl_val}",
                "why": f"Partial layer offload ({ngl_val}/{wl.n_layers} layers) fits {usable_gpu_mib:.0f} MiB VRAM safely without OOM.",
            }
        )
    else:
        flags.extend(["-ngl", "0"])
        rationales.append(
            {
                "flag": "-ngl 0",
                "why": "CPU-only execution avoids invalid GPU offload and routes full model through host DRAM IMC.",
            }
        )

    # 2. FlashAttention (-fa)
    flags.extend(["-fa", "on"])
    if topology_class == "discrete_cuda" and gpu_arch != "sm_61":
        fa_why = f"Enables fused {gpu_arch} Tensor Core FlashAttention and lossless Q8_0 KV cache."
    elif topology_class == "uma_amd_apu":
        fa_why = "Reduces attention memory traffic on unified LPDDR5X bus and unlocks Q8_0 KV cache."
    elif topology_class == "uma_apple_metal":
        fa_why = "Uses fused Metal FlashAttention kernel to minimize unified memory round-trips."
    else:
        fa_why = "Enables fused FlashAttention tiling and permits lossless Q8_0 KV quantization."
    rationales.append({"flag": "-fa on", "why": fa_why})

    # 3. KV Cache (-ctk / -ctv)
    flags.extend(["-ctk", kv_dtype, "-ctv", kv_dtype])
    kv_why = (
        "Lossless Q8_0 KV halves KV VRAM/bandwidth vs F16 with negligible perplexity impact."
        if kv_dtype == "q8_0"
        else "F16 KV selected where headroom is abundant and maximum numerical fidelity is desired."
    )
    rationales.append({"flag": f"-ctk {kv_dtype} -ctv {kv_dtype}", "why": kv_why})
    if kv_loc == "ddr4" and placement != "cpu_only":
        flags.append("--no-kv-offload")
        rationales.append(
            {
                "flag": "--no-kv-offload",
                "why": "Places global KV in host RAM so VRAM stays clear for weights and graph floor.",
            }
        )

    # 4. UMA memory loading (--no-mmap / load-mode none)
    load_mode = "mmap"
    if topology_class in ("uma_amd_apu", "uma_apple_metal"):
        load_mode = "none"
        flags.append("--no-mmap")
        rationales.append(
            {
                "flag": "--no-mmap (load-mode none)",
                "why": "Avoids UMA double-buffering between OS page cache and GPU GTT/Metal wired pool.",
            }
        )
    else:
        rationales.append(
            {
                "flag": "mmap (default)",
                "why": "Discrete VRAM/CPU topology benefits from OS page-cached mmap startup without GTT duplication.",
            }
        )

    # 5. Micro-batch (-ub)
    flags.extend(["-ub", str(ubatch)])
    rationales.append({"flag": f"-ub {ubatch}", "why": ub_why})

    # 6. CPU threads (-t)
    t_rec = max(1, int(phys_cores))
    if topology_class == "discrete_cuda" and placement == "full_gpu":
        t_rec = min(8, max(2, phys_cores // 2 if phys_cores >= 4 else phys_cores))
        t_why = f"Caps host helper threads at {t_rec} so full-GPU token dispatch avoids OS wake jitter."
    elif topology_class == "uma_amd_apu":
        t_rec = min(12, max(4, phys_cores))
        t_why = f"Uses {t_rec} Zen physical cores for sampling/host work without competing with iGPU LPDDR5X."
    else:
        t_why = f"Matches {t_rec} physical CPU cores to saturate host DRAM IMC without SMT thrashing."
    flags.extend(["-t", str(t_rec)])
    rationales.append({"flag": f"-t {t_rec}", "why": t_why})

    # 7. Multi-slot serving (-np)
    if slots > 1:
        flags.extend(["-np", str(slots), "--kv-unified", "--cont-batching"])
        rationales.append(
            {
                "flag": f"-np {slots} --kv-unified --cont-batching",
                "why": f"Shares one unified KV pool across {slots} concurrent slots with continuous batching.",
            }
        )

    # 8. Speculative decoding (--spec-draft-n-max / -md)
    if drafter_arg and k_draft > 0:
        flags.extend(["-md", drafter_arg, "-ngld", "99", "--spec-draft-n-max", str(k_draft)])
        rationales.append({"flag": f"--spec-draft-n-max {k_draft}", "why": k_why})
    elif has_drafter and k_draft > 0:
        spec_type = str(ms.get("draft_kind", "draft-dflash2"))
        flags.extend(["--spec-type", spec_type, "--spec-draft-n-max", str(k_draft)])
        rationales.append({"flag": f"--spec-draft-n-max {k_draft}", "why": k_why})

    # Clean env vars for non-hybrid placements (keep W4 vars only for hybrid MoE cache)
    if placement != "hybrid_moe_cache":
        env_vars = {}
    if topology_class == "uma_amd_apu":
        primary_bk = backend_recs[0]["backend"] if backend_recs else "vulkan-radv"
        env_vars.setdefault("ORION_PREFERRED_BACKEND", primary_bk)
        if primary_bk == "rocm-hip":
            env_vars.setdefault("HSA_ENABLE_SDMA", "0")

    knobs = {
        "placement": placement,
        "kv_dtype": kv_dtype,
        "kv_location": kv_loc,
        "ubatch": ubatch,
        "threads": t_rec,
        "moe_cache_mib": moe_cache_mib,
        "load_mode": load_mode,
        "spec_draft_n_max": k_draft,
        "flash_attn": True,
        "ctx_size": ctx_size,
        "parallel_slots": slots,
    }
    return flags, env_vars, rationales, knobs


# ---------------------------------------------------------------------------
# Von-Neumann Bottleneck Breakdown (% of Silicon Ceiling)
# ---------------------------------------------------------------------------


def _compute_bottleneck_breakdown(
    opt_report: dict[str, Any],
    geom: Any,
    silicon: SiliconModel,
    topology_class: str,
) -> dict[str, Any]:
    """Decompose step latency into MEM, ALU, PCIe/UMA, Launch/Barrier, and Graph Cliff shares."""
    best = opt_report["stage1_static_config"]
    cp = best["constraint_proof"]
    wl = geom.workload
    placement = str(best["placement"])

    active_expert_mib = (
        float(wl.expert_weight_mib) * (float(wl.experts_active) / float(max(1, wl.expert_count)))
        if wl.is_sparse_moe
        else 0.0
    )
    active_total_mib = max(1.0, float(wl.shared_weight_mib) + active_expert_mib)
    if placement == "full_gpu":
        gpu_mib, cpu_mib, pcie_kib, pcie_xfers, launches = active_total_mib, 0.0, 64.0, 2, wl.n_layers * 10
    elif placement == "hybrid_moe_cache":
        hit_est = min(0.80, float(best.get("moe_cache_mib", 0.0)) / max(1.0, float(wl.expert_weight_mib)) * 2.2)
        gpu_mib = float(wl.shared_weight_mib) + active_expert_mib * hit_est
        cpu_mib = max(0.0, active_expert_mib * (1.0 - hit_est))
        pcie_kib, pcie_xfers, launches = wl.n_layers * 16.0, wl.n_layers * 2, wl.n_layers * 12
    elif placement == "hybrid_layer_split":
        gpu_mib, cpu_mib = active_total_mib * 0.5, active_total_mib * 0.5
        pcie_kib, pcie_xfers, launches = wl.n_layers * 8.0, wl.n_layers, wl.n_layers * 8
    else:
        gpu_mib, cpu_mib, pcie_kib, pcie_xfers, launches = 0.0, active_total_mib, 0.0, 0, 0

    dag = predict_hybrid_step(
        silicon,
        gpu_bytes=gpu_mib * 1024.0 * 1024.0,
        cpu_bytes=cpu_mib * 1024.0 * 1024.0,
        pcie_act_bytes=pcie_kib * 1024.0,
        n_pcie_xfers=pcie_xfers,
        n_gpu_launches=launches,
        use_cuda_graph=(placement != "cpu_only"),
        quant_type=str(best.get("quant_type") or wl.weight_dtype),
        use_instruction_roofline=True,
        free_vram_mib=cp.get("free_vram_mib"),
        graph_vram_floor_mib=float(cp.get("graph_vram_floor_mib") or 144.0),
    )

    mem_us = float(dag.get("t_gpu_mem_us") or 0.0) + float(dag.get("t_cpu_eff_us") or 0.0)
    alu_us = float(dag.get("t_gpu_comp_us") or 0.0)
    pcie_uma_us = float(dag.get("t_pcie_act_us") or 0.0) + float(dag.get("t_dma_us") or 0.0)
    if silicon.is_uma and silicon.uma_pool_alpha > 0.0 and mem_us > 0.0:
        uma_share_us = mem_us * min(0.25, silicon.uma_pool_alpha * 0.5)
        pcie_uma_us += uma_share_us
        mem_us = max(0.0, mem_us - uma_share_us)
    cliff_pen = float(cp.get("skip_low_vram_penalty_us") or dag.get("skip_low_vram_penalty_us") or 0.0)
    cliff_hit = bool(cp.get("graph_cliff_active", dag.get("graph_cliff_active", False)))
    launch_us = max(
        0.0,
        float(dag.get("t_ctrl_us") or 0.0) - cliff_pen
        + float(dag.get("t_gpu_small_us") or 0.0)
        + float(dag.get("t_sync_router_us") or 0.0),
    )
    total_us = max(1e-6, mem_us + alu_us + pcie_uma_us + launch_us + cliff_pen)

    shares = {
        "mem_pct": round(100.0 * mem_us / total_us, 1),
        "alu_pct": round(100.0 * alu_us / total_us, 1),
        "pcie_uma_pct": round(100.0 * pcie_uma_us / total_us, 1),
        "launch_barrier_pct": round(100.0 * launch_us / total_us, 1),
        "graph_cliff_pct": round(100.0 * cliff_pen / total_us, 1),
    }

    active_gb = (active_total_mib * 1024.0 * 1024.0) / 1e9
    eff_bw = float(silicon.bw_cpu_gbps) if placement == "cpu_only" else max(1.0, float(silicon.bw_gpu_gbps))
    ceiling_tps = eff_bw / max(1e-6, active_gb)
    exp_tpot = max(0.1, float(opt_report["search_stats"]["expected_tpot_ms"]))
    pred_tps = 1000.0 / exp_tpot
    pct_ceiling = min(100.0, max(0.0, 100.0 * pred_tps / max(1e-6, ceiling_tps)))

    dominant = max(
        [
            ("MEMORY_BW", shares["mem_pct"]),
            ("ALU_COMPUTE", shares["alu_pct"]),
            ("UMA_CONTENTION" if silicon.is_uma else "PCIE_DMA", shares["pcie_uma_pct"]),
            ("LAUNCH_BARRIER", shares["launch_barrier_pct"]),
            ("GRAPH_CLIFF", shares["graph_cliff_pct"]),
        ],
        key=lambda x: x[1],
    )[0]

    # Highest-ROI next opportunity tailored to bottleneck + topology
    if cliff_hit:
        next_roi = "Reduce --moe-cache-mib or KV footprint to stay >=144 MiB above CUDA-Graph skip cliff."
    elif topology_class == "uma_amd_apu":
        next_roi = "A/B vulkan-radv vs rocm-hip (rocWMMA) and verify ttm.pages_limit >= 80% RAM for full UMA speed."
    elif topology_class == "discrete_cuda" and placement == "hybrid_moe_cache":
        next_roi = "Collect real MCT1 MoE trace + run --sweep to maximize hot-expert cache hit rate & K*(H_sem)."
    elif topology_class == "discrete_cuda" and placement == "full_gpu":
        next_roi = "Add a fast small drafter (-md) with K=5..8 or run --sweep on ubatch/KV to push past memory wall."
    elif topology_class == "uma_apple_metal":
        next_roi = "Benchmark Q4_K vs Q8_0 KV + draft model to amortize Apple unified LPDDR5X decode reads."
    else:
        next_roi = "Ensure NUMA-local allocation, Transparent HugePages (always), and Q4_0/Q4_K repacked weights."

    return {
        "dominant_bottleneck": dominant,
        "predicted_tok_s": round(pred_tps, 2),
        "silicon_ceiling_tok_s": round(ceiling_tps, 2),
        "pct_of_silicon_ceiling": round(pct_ceiling, 1),
        "graph_cliff_triggered": cliff_hit,
        "shares_pct": shares,
        "components_us": {
            "mem_us": round(mem_us, 1),
            "alu_us": round(alu_us, 1),
            "pcie_uma_us": round(pcie_uma_us, 1),
            "launch_barrier_us": round(launch_us, 1),
            "graph_cliff_us": round(cliff_pen, 1),
        },
        "next_highest_roi": next_roi,
    }


# ---------------------------------------------------------------------------
# Stage 1.5 (Opt-In `--sweep`): Physics-Pruned Taguchi L9 Orthogonal Sweep
# ---------------------------------------------------------------------------


def _centered_int_levels(center: int, candidates: list[int]) -> list[int]:
    """Pick 3 ordered levels centered around `center` from an ordered ladder."""
    uniq = sorted(set(int(x) for x in candidates if int(x) > 0))
    if center not in uniq:
        uniq = sorted(set(uniq + [int(center)]))
    idx = uniq.index(int(center))
    if len(uniq) <= 3:
        return uniq
    if idx == 0:
        return uniq[:3]
    if idx == len(uniq) - 1:
        return uniq[-3:]
    return [uniq[idx - 1], uniq[idx], uniq[idx + 1]]


def build_physics_pruned_l9_sweep(
    *,
    silicon: SiliconModel,
    topology_class: str,
    opt_report: dict[str, Any],
    geom: Any,
    base_knobs: dict[str, Any],
    usable_gpu_mib: float,
    total_vram_mib: float,
    graph_vram_floor_mib: float = 144.0,
    sweep_runner: Callable[[dict[str, Any]], float] | None = None,
) -> dict[str, Any]:
    """Build and evaluate a physics-pruned Taguchi L9 orthogonal array centered on the VN optimum."""
    placement = str(base_knobs["placement"])
    wl = geom.workload
    best = opt_report["stage1_static_config"]
    cp = best["constraint_proof"]
    base_vram = float(cp.get("peak_vram_mib") or 0.0)
    base_tpot = max(0.5, float(opt_report["search_stats"]["expected_tpot_ms"]))
    phys_t = max(1, int(base_knobs["threads"]))

    # Construct 4x3 Taguchi L9 factor space centered on the physics optimum
    if topology_class == "uma_amd_apu":
        ub_lvls = _centered_int_levels(int(base_knobs["ubatch"]), [256, 512, 1024, 2048])
        t_lvls = _centered_int_levels(phys_t, [4, 8, 12, 16])
        factors = [
            Factor("backend", ["vulkan-radv", "rocm-hip"]),
            Factor("ubatch", ub_lvls),
            Factor("threads", t_lvls),
            Factor("kv_dtype", ["q8_0", "f16"]),
        ]
    elif placement == "hybrid_moe_cache":
        mc = max(64, int(base_knobs["moe_cache_mib"]))
        mc_lo = max(0, int(round((mc * 0.75) / 32.0)) * 32)
        mc_hi = int(round((mc * 1.35) / 32.0)) * 32
        mc_lvls = sorted({mc_lo, mc, max(mc + 192, mc_hi)})
        ub_lvls = _centered_int_levels(int(base_knobs["ubatch"]), [4, 8, 16, 32])
        t_lvls = _centered_int_levels(phys_t, [4, 5, 6, 8, 12])
        k_lvls = _centered_int_levels(max(2, int(base_knobs["spec_draft_n_max"] or 3)), [2, 3, 4])
        factors = [
            Factor("moe_cache_mib", mc_lvls),
            Factor("ubatch", ub_lvls),
            Factor("threads", t_lvls),
            Factor("spec_draft_n_max", k_lvls),
        ]
    elif topology_class == "cpu_only":
        ub_lvls = _centered_int_levels(int(base_knobs["ubatch"]), [128, 256, 512, 1024])
        t_lvls = _centered_int_levels(phys_t, [max(1, phys_t - 2), phys_t, phys_t + 2])
        factors = [
            Factor("ubatch", ub_lvls),
            Factor("threads", t_lvls),
            Factor("kv_dtype", ["q8_0", "f16"]),
            Factor("mmap_mode", ["mmap", "no-mmap"]),
        ]
    else:
        ub_lvls = _centered_int_levels(int(base_knobs["ubatch"]), [512, 1024, 2048])
        t_lvls = _centered_int_levels(phys_t, [2, 4, 6, 8, 12])
        k_lvls = _centered_int_levels(max(3, int(base_knobs["spec_draft_n_max"] or 5)), [3, 5, 8])
        factors = [
            Factor("ubatch", ub_lvls),
            Factor("threads", t_lvls),
            Factor("kv_dtype", ["q8_0", "f16"]),
            Factor("spec_draft_n_max", k_lvls),
        ]

    design = generate_taguchi_design(factors)
    kv_q8_mib = float(wl.estimate_kv_mib("q8_0"))
    feasible_runs: list[dict[str, Any]] = []
    pruned_runs: list[dict[str, Any]] = []
    all_responses: list[float] = []

    for run in design["runs"]:
        params = dict(run["params"])
        est_vram = base_vram
        if "moe_cache_mib" in params:
            est_vram += float(params["moe_cache_mib"]) - float(base_knobs["moe_cache_mib"])
        if params.get("kv_dtype") == "f16" and base_knobs["kv_dtype"] == "q8_0":
            est_vram += kv_q8_mib
        elif params.get("kv_dtype") == "q8_0" and base_knobs["kv_dtype"] == "f16":
            est_vram -= 0.5 * kv_q8_mib
        ub_p = int(params.get("ubatch", base_knobs["ubatch"]))
        k_p = int(params.get("spec_draft_n_max", base_knobs["spec_draft_n_max"]))
        scratch_delta = 0.0
        if placement == "hybrid_moe_cache":
            scratch_delta = max(0.0, (ub_p - int(base_knobs["ubatch"])) * 1.5) + max(0.0, (k_p - 2) * 8.0)
        est_vram = max(0.0, est_vram + scratch_delta)

        prune_reason: str | None = None
        if placement != "cpu_only" and usable_gpu_mib > 0.0 and est_vram > usable_gpu_mib:
            prune_reason = f"OOM: est_vram={est_vram:.0f} MiB > usable_gpu={usable_gpu_mib:.0f} MiB"
        elif (
            topology_class == "discrete_cuda"
            and not silicon.is_uma
            and total_vram_mib > 0.0
            and (total_vram_mib - est_vram) < graph_vram_floor_mib
        ):
            headroom = total_vram_mib - est_vram
            prune_reason = f"GRAPH_CLIFF: headroom={headroom:.0f} MiB < {graph_vram_floor_mib:.0f} MiB floor"

        if prune_reason is not None:
            pruned_runs.append(
                {
                    "run_id": run["run_id"],
                    "params": params,
                    "est_vram_mib": round(est_vram, 1),
                    "prune_reason": prune_reason,
                }
            )
            all_responses.append(0.1)
            continue

        if sweep_runner is not None:
            score_tps = max(0.1, float(sweep_runner(params)))
            source = "measured"
        else:
            mult = 1.0
            if params.get("backend") == "rocm-hip":
                mult *= 0.97
            if params.get("kv_dtype") == "f16":
                mult *= 0.96
            if params.get("mmap_mode") == "no-mmap" and topology_class == "cpu_only":
                mult *= 0.99
            if "moe_cache_mib" in params:
                delta_mc = float(params["moe_cache_mib"]) - float(base_knobs["moe_cache_mib"])
                mult *= 1.0 + max(-0.08, min(0.06, delta_mc / max(512.0, float(wl.expert_weight_mib or 2048.0))))
            t_p = int(params.get("threads", phys_t))
            if t_p != phys_t:
                mult *= max(0.88, 1.0 - 0.015 * abs(t_p - phys_t))
            if ub_p != int(base_knobs["ubatch"]):
                mult *= 0.985
            score_tps = round((1000.0 / base_tpot) * mult, 3)
            source = "physics_proxy"

        all_responses.append(score_tps)
        feasible_runs.append(
            {
                "run_id": run["run_id"],
                "params": params,
                "est_vram_mib": round(est_vram, 1),
                "tok_s": round(score_tps, 3),
                "source": source,
            }
        )

    analysis = analyze_taguchi(design, all_responses, higher_is_better=True)
    return {
        "array": design["array"],
        "n_design_runs": design["n_runs"],
        "full_grid_runs": design["full_grid_runs"],
        "speedup_vs_grid": design["speedup_vs_grid"],
        "n_feasible": len(feasible_runs),
        "n_pruned": len(pruned_runs),
        "pruned_runs": pruned_runs,
        "feasible_runs": feasible_runs,
        "factor_ranks": analysis["factor_ranks"],
        "recommended_params": analysis["recommended_optimal_params"],
        "best_feasible_run": max(feasible_runs, key=lambda r: r["tok_s"]) if feasible_runs else None,
        "evaluation_mode": "measured" if sweep_runner is not None else "physics_proxy",
    }


# ---------------------------------------------------------------------------
# Artifact Writers (`preset.ini`, `run_optimized.sh`, `autopilot_report.md`)
# ---------------------------------------------------------------------------


def _build_preset_ini(
    *,
    model_name: str,
    model_arg: str,
    drafter_arg: str | None,
    knobs: dict[str, Any],
    flags: list[str],
    env_vars: dict[str, str],
    profile_name: str,
    topology_class: str,
) -> str:
    section = "".join(ch if (ch.isalnum() or ch in "-_.") else "-" for ch in model_name).strip("-") or "autopilot-model"
    lines = [
        f"# Auto-generated by orion-opt-lab autopilot (profile={profile_name}, topology={topology_class})",
        f"[{section}]",
        f"model = {model_arg}",
        f"ctx-size = {knobs['ctx_size']}",
        f"ubatch-size = {knobs['ubatch']}",
        f"threads = {knobs['threads']}",
        "flash-attn = on",
        f"cache-type-k = {knobs['kv_dtype']}",
        f"cache-type-v = {knobs['kv_dtype']}",
        "fit = off",
    ]
    if knobs["placement"] == "full_gpu":
        lines.append("n-gpu-layers = 99")
    elif knobs["placement"] == "hybrid_moe_cache":
        lines.append("n-gpu-layers = 99")
        lines.append(r"override-tensor = \.ffn_.*_exps=CPU")
        if knobs["moe_cache_mib"] >= 64:
            lines.append(f"moe-cache-mib = {knobs['moe_cache_mib']}")
    elif knobs["placement"] == "hybrid_layer_split":
        ngl_idx = flags.index("-ngl") + 1 if "-ngl" in flags else -1
        lines.append(f"n-gpu-layers = {flags[ngl_idx] if ngl_idx > 0 else 16}")
    else:
        lines.append("n-gpu-layers = 0")
    if knobs["load_mode"] == "none":
        lines.append("no-mmap = true")
    if knobs["kv_location"] == "ddr4" and knobs["placement"] != "cpu_only":
        lines.append("no-kv-offload = true")
    if knobs["parallel_slots"] > 1:
        lines.append(f"parallel = {knobs['parallel_slots']}")
        lines.append("kv-unified = true")
        lines.append("cont-batching = true")
    if drafter_arg and knobs["spec_draft_n_max"] > 0:
        lines.append(f"model-draft = {drafter_arg}")
        lines.append("n-gpu-layers-draft = 99")
        lines.append(f"draft-max = {knobs['spec_draft_n_max']}")
    elif knobs["spec_draft_n_max"] > 0:
        lines.append(f"draft-max = {knobs['spec_draft_n_max']}")
    for k, v in sorted(env_vars.items()):
        lines.append(f"# env: {k}={v}")
    return _ascii_clean("\n".join(lines) + "\n")


def _build_run_script(
    *,
    llama_server_bin: str,
    flags: list[str],
    env_vars: dict[str, str],
    profile_name: str,
    topology_class: str,
    host: str = "127.0.0.1",
    port: int = 8081,
) -> str:
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"# Auto-generated by orion-opt-lab autopilot (profile={profile_name}, topology={topology_class})",
        f'LLAMA_SERVER="${{LLAMA_SERVER:-{llama_server_bin}}}"',
    ]
    for k, v in sorted(env_vars.items()):
        lines.append(f"export {k}={shlex.quote(str(v))}")
    quoted_flags = " \\\n  ".join(shlex.quote(str(f)) for f in flags)
    lines.append('exec "${LLAMA_SERVER}" \\')
    lines.append(f"  --host {shlex.quote(host)} --port {int(port)} \\")
    lines.append(f"  {quoted_flags} \\")
    lines.append('  "$@"')
    return _ascii_clean("\n".join(lines) + "\n")


def _build_markdown_report(summary: dict[str, Any]) -> str:
    st0 = summary["stage0_hardware"]
    st1 = summary["stage1_plan"]
    bn = st1["bottleneck_breakdown"]
    mem = st0["memory_summary"]
    lines = [
        "# Orion Opt Lab Autopilot Report",
        "",
        "## Stage 0: Hardware Discovery & OS Health",
        f"- **Profile:** `{st0['profile_name']}` (`{st0['topology_class']}` / `{st0['gpu_arch']}`)",
        f"- **GPU:** {st0['gpu_name']} | Usable GPU Pool: {mem['usable_gpu_mib']} MiB | UMA: {mem['is_uma']}",
        f"- **CPU / RAM:** {st0['cpu_model']} ({st0['cpu_cores']}C) | RAM: {mem['ram_total_mib']} MiB | Swap Used: {mem['swap_used_mib']} MiB",
    ]
    if mem.get("gtt_total_mib") is not None:
        lines.append(f"- **AMD GTT Pool:** {mem['gtt_free_mib']}/{mem['gtt_total_mib']} MiB free")
    if st0["os_warnings"]:
        lines.append("")
        lines.append("### OS / Kernel Health Warnings")
        for w in st0["os_warnings"]:
            lines.append(f"- {w}")

    lines.extend(
        [
            "",
            "## Stage 1: Coupled Physics Plan & Top-K Pareto Candidates",
            f"- **Model:** {st1['model_summary']['name']} ({st1['model_summary']['total_weight_mib']:.1f} MiB, {st1['model_summary']['weight_dtype']})",
            f"- **Dominant Bottleneck:** `{bn['dominant_bottleneck']}` ({bn['pct_of_silicon_ceiling']:.1f}% of {bn['silicon_ceiling_tok_s']:.1f} t/s silicon ceiling)",
            "",
            "| Candidate | Placement | Ctx | Slots | KV | ubatch | VRAM (MiB) | Pred (t/s) |",
            "|---|---|---:|---:|---|---:|---:|---:|",
        ]
    )
    for cand in st1["pareto_candidates"]:
        lines.append(
            f"| {cand['tier']} | {cand['placement']} | {cand['ctx_size']} | {cand['parallel_slots']} | "
            f"{cand['kv_dtype']} | {cand['ubatch']} | {cand['vram_mib']:.0f} | {cand['predicted_tok_s']:.2f} |"
        )

    lines.extend(["", "### Backend Matrix"])
    for bk in st0["backend_recommendations"]:
        lines.append(f"- **P{bk['priority']} `{bk['backend']}`** (detected={bk['detected']}): {bk['why']}")

    lines.extend(["", "### Chosen Flags & 1-Line Rationales"])
    for item in st1["flag_rationales"]:
        lines.append(f"- `{item['flag']}`: {item['why']}")

    if summary.get("stage1_5_sweep"):
        sw = summary["stage1_5_sweep"]
        lines.extend(
            [
                "",
                f"## Stage 1.5: Physics-Pruned Taguchi {sw['array']} Sweep",
                f"- **Design:** {sw['n_design_runs']} runs ({sw['speedup_vs_grid']}x smaller than {sw['full_grid_runs']}-point full grid)",
                f"- **Physics Pruning:** {sw['n_feasible']} feasible, {sw['n_pruned']} pruned (OOM/Graph Cliff)",
                f"- **Recommended Factors:** `{json.dumps(sw['recommended_params'], sort_keys=True)}`",
            ]
        )

    st2 = summary["stage2_ab_gate"]
    lines.extend(["", "## Stage 2: Empirical A/B Gate"])
    if st2["status"] == "SKIPPED_PLAN_ONLY":
        lines.append("- Skipped (`--plan-only` mode). Re-run with `--run-ab --llama-server <bin>` to measure empirical AB/BA delta.")
    else:
        lines.append(f"- **Verdict:** `{st2.get('verdict', 'UNKNOWN')}` | Gate Passed: `{st2.get('gate_passed')}`")
        if st2.get("stats"):
            s = st2["stats"]
            lines.append(
                f"- **Delta:** {s.get('pct_delta', 0.0):+.2f}% | 95% CI: [{s.get('ci_low_pct', 0.0):+.2f}%, {s.get('ci_high_pct', 0.0):+.2f}%] | "
                f"Peak VRAM: {st2.get('peak_vram_mib', 0.0):.1f} MiB | Swap Delta: {st2.get('max_swap_delta_kb', 0)} kB"
            )

    lines.extend(
        [
            "",
            "## Next Highest-ROI Opportunity",
            f"- {bn['next_highest_roi']}",
        ]
    )
    return _ascii_clean("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Glass-Box Live Terminal Rendering (<= 78 cols, pure ASCII)
# ---------------------------------------------------------------------------


def render_autopilot_glass_box(summary: dict[str, Any], *, width: int = MAX_BOX_WIDTH) -> str:
    """Render all Autopilot stages into clean <=78-column pure-ASCII Glass-Box panels."""
    st0 = summary["stage0_hardware"]
    st1 = summary["stage1_plan"]
    bn = st1["bottleneck_breakdown"]
    mem = st0["memory_summary"]
    panels: list[str] = []

    # Stage 0 Panel
    s0_lines = [
        f"Profile : {st0['profile_name']} [{st0['topology_class']} / {st0['gpu_arch']}]",
        f"GPU     : {st0['gpu_name']}",
        f"CPU/RAM : {st0['cpu_model']} ({st0['cpu_cores']}C) | RAM {mem['ram_total_mib']} MiB | Swap {mem['swap_used_mib']} MiB",
    ]
    if mem["is_uma"] and mem.get("gtt_total_mib") is not None:
        s0_lines.append(
            f"UMA/GTT : Usable {mem['usable_gpu_mib']} MiB | GTT free {mem['gtt_free_mib']}/{mem['gtt_total_mib']} MiB"
        )
    elif mem["vram_total_mib"] > 0:
        s0_lines.append(
            f"VRAM    : Free {mem['vram_free_mib']}/{mem['vram_total_mib']} MiB | Usable cap {mem['usable_gpu_mib']} MiB"
        )
    else:
        s0_lines.append("VRAM    : None (CPU-only DRAM bandwidth mode)")
    bk_str = ", ".join(f"P{b['priority']}:{b['backend']}" for b in st0["backend_recommendations"])
    s0_lines.append(f"Backends: {bk_str}")
    if st0["os_warnings"]:
        s0_lines.append("---")
        s0_lines.append("OS / Kernel Health:")
        for w in st0["os_warnings"]:
            s0_lines.append(f"  [!] {w}")
    panels.append(_box_panel("ORION AUTOPILOT // STAGE 0: HARDWARE DISCOVERY & OS HEALTH", s0_lines, width))

    # Stage 1 Panel
    ms = st1["model_summary"]
    sh = bn["shares_pct"]
    s1_lines = [
        f"Model   : {ms['name']} ({ms['total_weight_mib']:.0f} MiB, {ms['weight_dtype']}, L={ms['n_layers']})",
    ]
    if st1.get("drafter_summary"):
        ds = st1["drafter_summary"]
        s1_lines.append(f"Drafter : {ds['name']} ({ds['total_weight_mib']:.0f} MiB, {ds['weight_dtype']})")
    s1_lines.extend(
        [
            "---",
            "Top-K Pareto Frontier (Coupled Von-Neumann Solver):",
            "  Tier        Placement          Ctx    Slots  KV    VRAM    Pred t/s",
        ]
    )
    for c in st1["pareto_candidates"]:
        s1_lines.append(
            f"  {c['tier']:<11} {c['placement']:<18} {c['ctx_size']:<6} {c['parallel_slots']:<6} "
            f"{c['kv_dtype']:<5} {c['vram_mib']:>5.0f}M  {c['predicted_tok_s']:>6.2f}"
        )
    s1_lines.extend(
        [
            "---",
            f"Von-Neumann Bottleneck Breakdown ({bn['pct_of_silicon_ceiling']:.1f}% of {bn['silicon_ceiling_tok_s']:.1f} t/s ceiling):",
            f"  MEM BW        {_ascii_bar(sh['mem_pct'])} {sh['mem_pct']:5.1f}%  (dom: {bn['dominant_bottleneck']})",
            f"  ALU Compute   {_ascii_bar(sh['alu_pct'])} {sh['alu_pct']:5.1f}%",
            f"  PCIe / UMA    {_ascii_bar(sh['pcie_uma_pct'])} {sh['pcie_uma_pct']:5.1f}%",
            f"  Launch/Barr   {_ascii_bar(sh['launch_barrier_pct'])} {sh['launch_barrier_pct']:5.1f}%",
            f"  Graph Cliff   {_ascii_bar(sh['graph_cliff_pct'])} {sh['graph_cliff_pct']:5.1f}%",
            "---",
            "Chosen Flags (1-Line Physics 'Why'):",
        ]
    )
    for item in st1["flag_rationales"]:
        s1_lines.append(f"  {item['flag']}: {item['why']}")
    panels.append(_box_panel("ORION AUTOPILOT // STAGE 1: PHYSICS PLAN & PARETO MATRIX", s1_lines, width))

    # Optional Stage 1.5 Taguchi L9 Sweep Panel
    if summary.get("stage1_5_sweep"):
        sw = summary["stage1_5_sweep"]
        sw_lines = [
            f"Array   : Taguchi {sw['array']} ({sw['n_design_runs']} runs vs {sw['full_grid_runs']} full grid = {sw['speedup_vs_grid']}x faster)",
            f"Pruning : {sw['n_feasible']} feasible, {sw['n_pruned']} pruned before run (OOM / Graph Cliff)",
            f"Mode    : {sw['evaluation_mode']} | Best params: {json.dumps(sw['recommended_params'], sort_keys=True)}",
        ]
        if sw["pruned_runs"]:
            for pr in sw["pruned_runs"][:3]:
                sw_lines.append(f"  [PRUNED #{pr['run_id']}] {pr['prune_reason']}")
        panels.append(_box_panel("ORION AUTOPILOT // STAGE 1.5: PHYSICS-PRUNED TAGUCHI L9 SWEEP", sw_lines, width))

    # Stage 2 Panel
    st2 = summary["stage2_ab_gate"]
    s2_lines: list[str] = []
    if st2["status"] == "SKIPPED_PLAN_ONLY":
        s2_lines.append("Status  : SKIPPED (--plan-only mode; 0 GPU runs executed)")
        s2_lines.append("Run live: add --run-ab --llama-server /path/to/llama-server")
    else:
        s2_lines.append(
            f"Verdict : {st2.get('verdict', 'UNKNOWN')} | GatePassed={st2.get('gate_passed')} | Parity={st2.get('parity_status', 'N/A')}"
        )
        for pline in st2.get("pair_lines") or []:
            s2_lines.append(f"  {pline}")
        s = st2.get("stats") or {}
        s2_lines.append(
            f"Summary : delta={s.get('pct_delta', 0.0):+.2f}% 95%CI=[{s.get('ci_low_pct', 0.0):+.2f}%,{s.get('ci_high_pct', 0.0):+.2f}%] "
            f"PeakVRAM={st2.get('peak_vram_mib', 0.0):.0f}M Swap={st2.get('max_swap_delta_kb', 0)}kB"
        )
    panels.append(_box_panel("ORION AUTOPILOT // STAGE 2: EMPIRICAL AB/BA GATE", s2_lines, width))

    # Stage 3 Final Summary Card
    arts = summary["stage3_artifacts"]
    s3_lines = [
        f"Silicon : {arts['host_silicon_profile']}",
        f"Preset  : {arts['autopilot_preset_ini']}",
        f"Script  : {arts['run_optimized_sh']} (executable 0755)",
        f"Report  : {arts['autopilot_report_md']}",
        f"JSON    : {arts['autopilot_summary_json']}",
        "---",
        f"Next Highest-ROI Lever: {bn['next_highest_roi']}",
    ]
    panels.append(_box_panel("ORION AUTOPILOT // STAGE 3: ARTIFACTS & NEXT ROI LEVER", s3_lines, width))
    return "\n".join(panels) + "\n"


# ---------------------------------------------------------------------------
# Main Autopilot Entrypoint
# ---------------------------------------------------------------------------


def _format_ab_pair_lines(ab_report: dict[str, Any]) -> list[str]:
    off_vals = list(ab_report.get("off_values") or [])
    on_vals = list(ab_report.get("on_values") or [])
    orders = list(ab_report.get("pair_order") or [])
    peak_v = float(ab_report.get("peak_vram_mib") or 0.0)
    swap_kb = int(ab_report.get("max_swap_delta_kb") or 0)
    par = str(ab_report.get("parity_status") or "N/A")
    stats = ab_report.get("stats") or {}
    verdict = str(stats.get("stat_verdict") or ("STAT_WIN" if ab_report.get("gate_passed") else "REJECT"))
    ci_lo = float(stats.get("ci_low_pct") or 0.0)
    ci_hi = float(stats.get("ci_high_pct") or 0.0)
    out: list[str] = []
    for idx, (v_off, v_on) in enumerate(zip(off_vals, on_vals), start=1):
        ord_s = orders[idx - 1] if idx - 1 < len(orders) else ("OFF/ON" if idx % 2 == 1 else "ON/OFF")
        d_pct = (100.0 * (v_on - v_off) / v_off) if abs(v_off) > 1e-9 else 0.0
        out.append(
            f"Pair {idx} ({ord_s}): OFF={v_off:.2f} ON={v_on:.2f} d={d_pct:+.2f}% "
            f"CI=[{ci_lo:+.1f},{ci_hi:+.1f}]% VRAM={peak_v:.0f}M Swap={swap_kb}kB {par} {verdict}"
        )
    return out


def run_autopilot(
    *,
    model_path: str | Path | None = None,
    workload_preset: str | None = None,
    drafter_path: str | Path | None = None,
    llama_server_bin: str | None = None,
    profile: str = "auto",
    silicon_json_path: str | Path | None = None,
    ctx_override: int | None = None,
    parallel_slots: int = 1,
    plan_only: bool = True,
    run_ab: bool = False,
    pairs: int = 3,
    sweep: bool = False,
    out_dir: str | Path = ".",
    json_mode: bool = False,
    quiet: bool = False,
    stream: TextIO | None = None,
    host_info: dict[str, Any] | None = None,
    drm_root: str | Path | None = None,
    ttm_root: str | Path | None = None,
    ab_runner: Callable[..., dict[str, Any]] | None = None,
    sweep_runner: Callable[[dict[str, Any]], float] | None = None,
    cmd_runner: Callable[..., Any] | None = None,
    which_fn: Callable[[str], str | None] | None = None,
    system_name: str | None = None,
) -> dict[str, Any]:
    """Run the 4-stage cross-hardware Orion Autopilot pipeline and write ready-to-run artifacts."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    effective_run_ab = bool(run_ab) and not bool(plan_only and not run_ab)
    if run_ab:
        effective_run_ab = True

    # --- STAGE 0: Multi-Vendor Host Discovery & OS Health ---
    det = detect_host_silicon(
        profile_override=None if str(profile).lower() == "auto" else profile,
        silicon_json_path=silicon_json_path,
        host_info=host_info,
        drm_root=drm_root,
        ttm_root=ttm_root,
        cmd_runner=cmd_runner,
        which_fn=which_fn,
        system_name=system_name,
    )
    sil_profile = _sanitize_for_json(det["silicon_profile"])
    val_errs = validate_silicon_profile(sil_profile)
    if val_errs:
        raise ValueError("Synthesized host_silicon_profile.json failed validation: " + "; ".join(val_errs))

    sil_json_file = out_path / "host_silicon_profile.json"
    sil_json_file.write_text(json.dumps(sil_profile, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    sil_model: SiliconModel = det["silicon_model"]
    hw_prof = det["hardware_profile"]
    topology_class = str(det["topology_class"])
    gpu_arch = str(det["gpu_arch"])
    mem_summary = det["memory_summary"]
    backend_recs = det["backend_recommendations"]

    # --- STAGE 1: Model (+ Optional Drafter) Geometry & Top-K Pareto Solver ---
    model_file = Path(model_path) if model_path is not None else None
    use_real_gguf = bool(model_file is not None and model_file.is_file())
    if use_real_gguf:
        geom = read_gguf_model_geometry(model_file, ctx_override=ctx_override, parallel_slots=parallel_slots)
        model_display_arg = model_file.name
    else:
        preset_key = workload_preset or "qwen36-35b-a3b"
        geom = geometry_from_preset(preset_key, ctx_override=ctx_override, parallel_slots=parallel_slots)
        model_display_arg = str(model_path) if model_path is not None else f"{preset_key}.gguf"

    drafter_summary: dict[str, Any] | None = None
    drafter_display_arg: str | None = None
    draft_kind_arg = "auto"
    if drafter_path is not None:
        df = Path(drafter_path)
        drafter_display_arg = df.name if df.is_file() else str(drafter_path)
        draft_kind_arg = "draft-dflash2"
        if df.is_file():
            dgeom = read_gguf_model_geometry(df)
            drafter_summary = {
                "name": dgeom.workload.model_name,
                "arch": dgeom.workload.architecture,
                "total_weight_mib": round(float(dgeom.workload.total_weight_mib), 2),
                "weight_dtype": dgeom.workload.weight_dtype,
                "n_layers": int(dgeom.workload.n_layers),
            }
        else:
            drafter_summary = {
                "name": df.stem,
                "arch": "drafter",
                "total_weight_mib": 420.0,
                "weight_dtype": "Q8_0",
                "n_layers": 16,
            }

    base_ctx = int(ctx_override or geom.workload.ctx_size)
    long_ctx_target = max(base_ctx * 2, 32768) if mem_summary["usable_gpu_mib"] >= 16000 else max(base_ctx, 16384)
    multi_slot_target = max(2, int(parallel_slots))

    tier_specs = [
        ("speed", base_ctx, 1),
        ("long_ctx", long_ctx_target, 1),
        ("multi_slot", base_ctx, multi_slot_target),
    ]

    pareto_candidates: list[dict[str, Any]] = []
    primary_opt: dict[str, Any] | None = None
    for tier_name, t_ctx, t_slots in tier_specs:
        eff_ctx, eff_slots = t_ctx, t_slots
        try:
            opt_r = solve_coupled_optimum(
                silicon_path=sil_profile,
                model_path=model_file if use_real_gguf else None,
                workload_preset=None if use_real_gguf else (workload_preset or "qwen36-35b-a3b"),
                ctx_override=t_ctx,
                parallel_slots=t_slots,
                draft_kind=draft_kind_arg,
                use_instruction_roofline=True,
                apply_tail_wave=True,
                avoid_graph_cliff=not sil_model.is_uma,
            )
        except ValueError:
            eff_ctx, eff_slots = base_ctx, 1
            opt_r = solve_coupled_optimum(
                silicon_path=sil_profile,
                model_path=model_file if use_real_gguf else None,
                workload_preset=None if use_real_gguf else (workload_preset or "qwen36-35b-a3b"),
                ctx_override=base_ctx,
                parallel_slots=1,
                draft_kind=draft_kind_arg,
                use_instruction_roofline=True,
                apply_tail_wave=True,
                avoid_graph_cliff=not sil_model.is_uma,
            )
        if tier_name == "speed":
            primary_opt = opt_r
        bc = opt_r["stage1_static_config"]
        cp = bc["constraint_proof"]
        exp_tpot = max(0.1, float(opt_r["search_stats"]["expected_tpot_ms"]))
        t_flags, t_env, _, t_knobs = _build_candidate_flags_and_why(
            opt_report=opt_r,
            geom=geom,
            ctx_size=eff_ctx,
            slots=eff_slots,
            topology_class=topology_class,
            gpu_arch=gpu_arch,
            phys_cores=hw_prof.cpu_cores,
            usable_gpu_mib=float(mem_summary["usable_gpu_mib"]),
            model_arg=model_display_arg,
            drafter_arg=drafter_display_arg,
            backend_recs=backend_recs,
        )
        pareto_candidates.append(
            {
                "tier": tier_name,
                "placement": str(bc["placement"]),
                "ctx_size": int(eff_ctx),
                "parallel_slots": int(eff_slots),
                "kv_dtype": str(bc["kv_dtype"]),
                "ubatch": int(t_knobs["ubatch"]),
                "threads": int(t_knobs["threads"]),
                "moe_cache_mib": int(t_knobs["moe_cache_mib"]),
                "load_mode": str(t_knobs["load_mode"]),
                "spec_draft_n_max": int(t_knobs["spec_draft_n_max"]),
                "vram_mib": round(float(cp["peak_vram_mib"]), 1),
                "host_ram_mib": round(float(cp.get("peak_host_ram_mib", 0.0)), 1),
                "tpot_ms": round(exp_tpot, 2),
                "predicted_tok_s": round(1000.0 / exp_tpot, 2),
                "flags": t_flags,
                "env_vars": t_env,
            }
        )

    assert primary_opt is not None
    opt_flags, opt_env, flag_rationales, opt_knobs = _build_candidate_flags_and_why(
        opt_report=primary_opt,
        geom=geom,
        ctx_size=base_ctx,
        slots=int(parallel_slots),
        topology_class=topology_class,
        gpu_arch=gpu_arch,
        phys_cores=hw_prof.cpu_cores,
        usable_gpu_mib=float(mem_summary["usable_gpu_mib"]),
        model_arg=model_display_arg,
        drafter_arg=drafter_display_arg,
        backend_recs=backend_recs,
    )
    bottleneck = _compute_bottleneck_breakdown(primary_opt, geom, sil_model, topology_class)

    # --- Optional STAGE 1.5: Physics-Pruned Taguchi L9 Sweep (`--sweep`) ---
    sweep_result: dict[str, Any] | None = None
    if sweep:
        sweep_result = build_physics_pruned_l9_sweep(
            silicon=sil_model,
            topology_class=topology_class,
            opt_report=primary_opt,
            geom=geom,
            base_knobs=opt_knobs,
            usable_gpu_mib=float(mem_summary["usable_gpu_mib"]),
            total_vram_mib=float(mem_summary["vram_total_mib"]),
            sweep_runner=sweep_runner,
        )

    # --- STAGE 2: Optional Empirical AB/BA Gate (`--run-ab`) ---
    if effective_run_ab:
        runner_fn = ab_runner or run_oneshot_gate
        server_bin = llama_server_bin or "llama-server"
        baseline_cmd = f"{shlex.quote(server_bin)} -m {shlex.quote(model_display_arg)} -c {opt_knobs['ctx_size']}"
        optimized_cmd = f"{shlex.quote(server_bin)} " + " ".join(shlex.quote(f) for f in opt_flags)
        vram_cap = float(mem_summary["usable_gpu_mib"]) if mem_summary["usable_gpu_mib"] > 0 else 4096.0
        ab_raw = runner_fn(
            label=f"autopilot-{det['profile_name']}",
            cmd_off=baseline_cmd,
            cmd_on=optimized_cmd,
            pairs=int(pairs),
            vram_cap_mib=vram_cap,
            allow_no_vram=(topology_class in ("cpu_only", "uma_apple_metal", "uma_amd_apu")),
            cooldown=False,
        )
        ab_stats = ab_raw.get("stats") or {}
        stage2_ab: dict[str, Any] = {
            "status": "EXECUTED",
            "pairs": int(ab_raw.get("pairs_executed", pairs)),
            "gate_passed": bool(ab_raw.get("gate_passed", False)),
            "verdict": str(ab_stats.get("stat_verdict") or ("STAT_WIN" if ab_raw.get("gate_passed") else "REJECT")),
            "parity_status": str(ab_raw.get("parity_status", "N/A")),
            "peak_vram_mib": float(ab_raw.get("peak_vram_mib", 0.0)),
            "max_swap_delta_kb": int(ab_raw.get("max_swap_delta_kb", 0)),
            "off_values": list(ab_raw.get("off_values") or []),
            "on_values": list(ab_raw.get("on_values") or []),
            "pair_order": list(ab_raw.get("pair_order") or []),
            "pair_lines": _format_ab_pair_lines(ab_raw),
            "stats": ab_stats,
            "failure_reasons": list(ab_raw.get("failure_reasons") or []),
        }
    else:
        stage2_ab = {
            "status": "SKIPPED_PLAN_ONLY",
            "pairs": 0,
            "gate_passed": None,
            "verdict": "PLAN_ONLY",
            "parity_status": "NOT_RUN",
            "peak_vram_mib": 0.0,
            "max_swap_delta_kb": 0,
            "pair_lines": [],
            "stats": None,
            "failure_reasons": [],
        }

    # --- STAGE 3: Write Ready-to-Use Artifacts ---
    preset_file = out_path / "autopilot_preset.ini"
    script_file = out_path / "run_optimized.sh"
    report_file = out_path / "autopilot_report.md"
    summary_file = out_path / "autopilot_summary.json"

    preset_text = _build_preset_ini(
        model_name=str(geom.workload.model_name),
        model_arg=model_display_arg,
        drafter_arg=drafter_display_arg,
        knobs=opt_knobs,
        flags=opt_flags,
        env_vars=opt_env,
        profile_name=str(det["profile_name"]),
        topology_class=topology_class,
    )
    preset_file.write_text(preset_text, encoding="utf-8")

    script_text = _build_run_script(
        llama_server_bin=llama_server_bin or "llama-server",
        flags=opt_flags,
        env_vars=opt_env,
        profile_name=str(det["profile_name"]),
        topology_class=topology_class,
    )
    script_file.write_text(script_text, encoding="utf-8")
    try:
        os.chmod(script_file, 0o755)
    except OSError:
        pass

    summary: dict[str, Any] = _sanitize_for_json(
        {
            "schema_version": AUTOPILOT_SCHEMA_VERSION,
            "mode": "run_ab" if effective_run_ab else "plan_only",
            "stage0_hardware": {
                "profile_name": det["profile_name"],
                "topology_class": topology_class,
                "gpu_arch": gpu_arch,
                "gpu_name": hw_prof.gpu_name,
                "cpu_model": hw_prof.cpu_model,
                "cpu_cores": hw_prof.cpu_cores,
                "memory_summary": mem_summary,
                "backend_recommendations": backend_recs,
                "os_warnings": list(det["os_warnings"]),
            },
            "stage1_plan": {
                "model_summary": {
                    "name": geom.workload.model_name,
                    "arch": geom.workload.architecture,
                    "total_weight_mib": round(float(geom.workload.total_weight_mib), 2),
                    "shared_weight_mib": round(float(geom.workload.shared_weight_mib), 2),
                    "expert_weight_mib": round(float(geom.workload.expert_weight_mib), 2),
                    "n_layers": int(geom.workload.n_layers),
                    "weight_dtype": geom.workload.weight_dtype,
                    "is_sparse_moe": bool(geom.workload.is_sparse_moe),
                },
                "drafter_summary": drafter_summary,
                "selected_knobs": opt_knobs,
                "recommended_flags": opt_flags,
                "env_vars": opt_env,
                "flag_rationales": flag_rationales,
                "pareto_candidates": pareto_candidates,
                "bottleneck_breakdown": bottleneck,
            },
            "stage1_5_sweep": sweep_result,
            "stage2_ab_gate": stage2_ab,
            "stage3_artifacts": {
                "host_silicon_profile": sil_json_file.name,
                "autopilot_preset_ini": preset_file.name,
                "run_optimized_sh": script_file.name,
                "autopilot_report_md": report_file.name,
                "autopilot_summary_json": summary_file.name,
            },
        }
    )

    report_md = _build_markdown_report(summary)
    report_file.write_text(report_md, encoding="utf-8")
    summary_file.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    glass_box = render_autopilot_glass_box(summary)
    summary["glass_box_ascii"] = glass_box

    out_stream = stream if stream is not None else sys.stdout
    if not quiet:
        if json_mode:
            payload = dict(summary)
            payload.pop("glass_box_ascii", None)
            out_stream.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        else:
            out_stream.write(glass_box)

    return summary
