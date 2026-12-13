"""6-Stage Physical System Model & X-Ray Engine for rooflab v0.4.

Strict terminology separation (zero collision between hardware caches, neural
network blocks, and analytical model stages):
  - Hardware caches: `L1/L2/L3 Cache`
  - Neural network layers: `Block 0..N-1` (Transformer/SSM blocks)
  - Physical System Model: `Stage 1..6`

Stages (pure Python >= 3.10 standard library, zero numpy, zero third-party deps):
  Stage 1: Hardware Roofs (`SiliconRoofs`, `load_silicon_roofs`)
      "What is the hard speed of light?" (VRAM/RAM/PCIe GB/s, TFLOPS, L2/L3 Cache, Launch Floor).
  Stage 2: Memory Layout (`LayerPlacement`, `MemoryMap`, `compute_memory_map`)
      "Where does every byte live?" (Block 0..N-1 GPU/UMA/CPU placement, MoE MRC Hit%,
      GQA/MLA/SWA/SSM KV cache across n_slots, VmSwap risk).
  Stage 3: Block Workload (`TokenLatencyBreakdown`, `PrefillBreakdown`)
      "How much traffic does 1 token move?" (MB/tok per bus, 100% bus Ideal Roofline ms,
      plus 2D-Roofline Prefill AI vs Ridge with O(L^2) attn vs O(L) SSM).
  Stage 4: Kernel Reality (`KernelEfficiency`, `compute_token_latency`)
      "How much roof does our code waste?" (Realized eta, quant_alu_eta, L2/L3 Cache
      thrash penalty, launch floor, Kernel Tax = Real - Ideal ms, DAG overlap).
  Stage 5: Spec & Batching (`compute_expected_unique_experts`, L5 spec verify)
      "How many tokens per bus pass?" (Draft + batch verify B=n_slots*(1+k), 1+E[a],
      Zipf/XShare E_unique(B), net speedup multiplier, multi-slot concurrency).
  Stage 6: Measured Reality (`diagnose_residual`, `StageSummary`)
      "Where does real silicon diverge from theory?" (Measured vs Predicted ms & tok/s,
      Residual Delta, Explained %, ORION_LAYER_PROFILE=1 per-op deltas, [IMC]/[RAPL]/
      [NVML]/[CUDA-EV]/[ITL] sensors, and ranked actionable levers by Stage).
"""

from __future__ import annotations

import html
import json
import math
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

__all__ = [
    "BUILTIN_PRESETS",
    "DEFAULT_SWEEP_CONTEXTS",
    "BOTTLENECK_CLASSES",
    "QUANT_BYTES_PER_WEIGHT",
    "QUANT_ALU_ETA_DEFAULTS",
    "SiliconRoofs",
    "ModelSpec",
    "LayerPlacement",
    "MemoryMap",
    "KernelEfficiency",
    "LayerCost",
    "TokenLatencyBreakdown",
    "PrefillBreakdown",
    "ContextSweepPoint",
    "ContextSweepResult",
    "OpDelta",
    "Recommendation",
    "ResidualDiagnostic",
    "StageSummary",
    "LayerXRayReport",
    "load_silicon_roofs",
    "normalize_model_spec",
    "compute_expected_unique_experts",
    "compute_memory_map",
    "default_kernel_efficiency",
    "compute_token_latency",
    "compute_prefill_breakdown",
    "compute_context_sweep",
    "diagnose_residual",
    "analyze_layer_xray",
    "explain_preset",
    "render_xray_terminal",
    "render_xray_html",
    "xray_to_json",
]

LAYER_MODEL_SCHEMA_VERSION = "0.4.0"

DEFAULT_SWEEP_CONTEXTS: tuple[int, ...] = (512, 2048, 4096, 8192, 16384, 32768, 65536)

BOTTLENECK_CLASSES: tuple[str, ...] = (
    "MEMORY_BOUND_VRAM",
    "MEMORY_BOUND_DDR4",
    "PCIE_BOUND",
    "KV_CACHE_BOUND",
    "LAUNCH_BOUND",
    "SPEC_VERIFY_BOUND",
    "UNEXPLAINED_OVERHEAD",
)

# Bytes per weight parameter for common GGUF / Safetensors quantization formats.
QUANT_BYTES_PER_WEIGHT: dict[str, float] = {
    "F32": 4.0,
    "FP32": 4.0,
    "F16": 2.0,
    "FP16": 2.0,
    "BF16": 2.0,
    "F8_E4M3": 1.0,
    "FP8": 1.0,
    "INT8": 1.0,
    "Q8_0": 34.0 / 32.0,
    "Q6_K": 210.0 / 256.0,
    "Q5_K": 176.0 / 256.0,
    "Q5_K_M": 176.0 / 256.0,
    "Q5_1": 24.0 / 32.0,
    "Q5_0": 22.0 / 32.0,
    "Q4_K": 144.0 / 256.0,
    "Q4_K_M": 144.0 / 256.0,
    "Q4_K_S": 144.0 / 256.0,
    "UD-Q4_K_XL": 152.0 / 256.0,
    "Q4_1": 20.0 / 32.0,
    "Q4_0": 18.0 / 32.0,
    "IQ4_NL": 18.0 / 32.0,
    "IQ4_XS": 136.0 / 256.0,
    "AWQ": 9.0 / 16.0,
    "GPTQ4": 9.0 / 16.0,
    "MLX4": 9.0 / 16.0,
    "MXFP4": 17.0 / 32.0,
    "NVFP4": 36.0 / 64.0,
    "Q3_K": 110.0 / 256.0,
    "Q3_K_M": 110.0 / 256.0,
    "IQ3_XS": 98.0 / 256.0,
    "Q2_K": 84.0 / 256.0,
    "IQ2_XXS": 66.0 / 256.0,
    "TQ2_0": 66.0 / 256.0,
    "TQ1_0": 54.0 / 256.0,
}

# Dequantization ALU efficiency factor (1.0 = zero bit-unpack tax).
QUANT_ALU_ETA_DEFAULTS: dict[str, float] = {
    "F32": 1.00,
    "FP32": 1.00,
    "F16": 1.00,
    "FP16": 1.00,
    "BF16": 1.00,
    "FP8": 0.98,
    "F8_E4M3": 0.98,
    "INT8": 0.98,
    "Q8_0": 0.97,
    "Q4_0": 0.95,
    "AWQ": 0.94,
    "GPTQ4": 0.93,
    "MLX4": 0.95,
    "MXFP4": 0.92,
    "NVFP4": 0.93,
    "Q5_0": 0.90,
    "Q5_K": 0.87,
    "Q6_K": 0.86,
    "Q4_K": 0.84,
    "Q4_K_M": 0.84,
    "Q4_K_S": 0.85,
    "UD-Q4_K_XL": 0.85,
    "Q3_K": 0.78,
    "IQ3_XS": 0.72,
    "Q2_K": 0.72,
    "IQ2_XXS": 0.65,
    "TQ2_0": 0.68,
    "TQ1_0": 0.66,
}

_BASE_MEM_COALESCE_ETA: dict[str, float] = {
    "F32": 0.935,
    "F16": 0.880,
    "BF16": 0.880,
    "FP8": 0.875,
    "Q8_0": 0.875,
    "Q6_K": 0.810,
    "Q5_K": 0.825,
    "Q4_K": 0.800,
    "Q4_0": 0.858,
    "AWQ": 0.870,
    "MLX4": 0.885,
    "IQ3_XS": 0.780,
    "IQ2_XXS": 0.750,
}

_KERNEL_REGIME_NOTES: dict[str, str] = {
    "mmvq_q4_0": "MMVQ B=1 Q4_0 ldg32 weight-reuse (~81.5% realized VRAM BW)",
    "mmvq_q4_k": "MMVQ B=1 Q4_K bit-unpack (~67.2% realized VRAM BW; 35.9% unpack ALU)",
    "mmvq_q8_0": "MMVQ B=1 Q8_0 dp4a (~84.9% realized VRAM BW)",
    "mmq_j8": "MMQ J=8 tile (SMEM + 4-barrier + tail-wave penalty; ~48.9% BW at small B)",
    "marlin_fp16": "Ampere Marlin/TensorCore dequant GEMM (~84% realized VRAM BW)",
    "mlx_metal": "Apple Metal UMA contiguous SIMD GEMV (~85% realized unified BW)",
    "uma_rdna": "AMD RDNA 3.5 UMA Wave32 (~78% realized unified BW)",
    "cpu_only": "Host DDR AVX2/AVX-512 streaming (~72% realized IMC BW)",
}

_MIB = 1024.0 * 1024.0


def _ascii_safe(text: Any) -> str:
    """Return string guaranteed free of em-dashes and en-dashes."""
    s = str(text if text is not None else "")
    return s.replace("\u2014", "-").replace("\u2013", "-").replace("\t", " ")


def _finite_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return float(default)
    try:
        f = float(val)
    except (TypeError, ValueError):
        return float(default)
    return f if math.isfinite(f) else float(default)


def _opt_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _sanitize_json_obj(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return _sanitize_json_obj(asdict(obj))
    if isinstance(obj, float):
        return round(obj, 6) if math.isfinite(obj) else 0.0
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(v) for v in obj]
    if isinstance(obj, str):
        return _ascii_safe(obj)
    return obj


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _normalize_quant_key(quant: str | None) -> str:
    q = str(quant or "").strip().upper()
    if not q:
        return "Q4_K"
    if q in QUANT_BYTES_PER_WEIGHT:
        return q
    for prefix in (
        "IQ2_XXS", "IQ3_XS", "Q4_K_M", "Q4_K_S", "Q4_K", "Q5_K", "Q6_K",
        "Q3_K", "Q2_K", "Q8_0", "Q4_0", "BF16", "FP16", "F16", "FP8",
    ):
        if prefix in q:
            return prefix
    return q


def _resolve_bytes_per_weight(quant_bpw: Any, quant_name: str | None) -> float:
    """Normalize quant_bpw whether supplied as bytes-per-weight (<=2.2) or bits-per-weight (>2.2)."""
    q_norm = _normalize_quant_key(quant_name)
    raw = _opt_float(quant_bpw)
    if raw is not None and raw > 0.0:
        if q_norm in ("F32", "FP32"):
            return raw / 8.0 if raw > 8.0 else raw
        if raw > 2.2:
            return _clamp(raw / 8.0, 0.1, 4.0)
        return _clamp(raw, 0.1, 4.0)
    return QUANT_BYTES_PER_WEIGHT.get(q_norm, 0.5625)


# ==============================================================================
# Stage 1: Hardware Roofs (Bandwidth + Compute FLOPS + L2/L3 Cache Hierarchy)
# ==============================================================================


@dataclass(frozen=True)
class SiliconRoofs:
    """Stage 1 physical silicon ceilings, compute roofs, L2/L3 Cache sizes, and bus capacities."""

    vram_gbps: float
    ram_gbps: float
    pcie_h2d_gbps: float
    pcie_d2h_gbps: float
    launch_floor_us: float
    vram_gib: float
    ram_gib: float
    is_unified_memory: bool
    gpu_name: str
    measured: bool = False
    provenance: str = "PRIOR"
    topology: str = "discrete_gpu"
    arch: str = ""
    gpu_tflops_fp16: float = 0.0
    gpu_tflops_fp16_f32acc: float = 0.0
    gpu_tflops_fp16_f32acc_unlocked: float = 0.0
    cpu_gflops_avx2: float = 240.0
    gpu_l2_mib: float = 1.0
    cpu_l3_mib: float = 16.0
    uma_pool_alpha: float = 0.0
    pcie_alpha_us: float = 6.5
    runtime_overhead_mib: float = 340.0
    graph_vram_floor_mib: float = 72.0
    eta_anchors: dict[str, dict[str, float]] = field(default_factory=dict)
    vram_rw_gbps: float | None = None
    wire_peak_gbps: float = 0.0
    read_only_gbps: float = 0.0
    stream_rw_gbps: float = 0.0
    mem_clock_active_mhz: float = 0.0
    mem_clock_max_mhz: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json_obj(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, allow_nan=False)


_FALLBACK_SILICON_PROFILES: dict[str, SiliconRoofs] = {
    "orion-p52": SiliconRoofs(
        vram_gbps=82.41,
        ram_gbps=34.50,
        pcie_h2d_gbps=12.83,
        pcie_d2h_gbps=13.08,
        launch_floor_us=3.07,
        vram_gib=3.81,
        ram_gib=31.09,
        is_unified_memory=False,
        gpu_name="NVIDIA Quadro P1000 (4 GiB sm_61)",
        measured=False,
        provenance="PRIOR",
        topology="discrete_gpu",
        arch="sm_61",
        gpu_tflops_fp16=3.10,
        cpu_gflops_avx2=320.0,
        gpu_l2_mib=1.0,
        cpu_l3_mib=9.0,
        uma_pool_alpha=0.0,
        pcie_alpha_us=6.91,
        runtime_overhead_mib=340.0,
        graph_vram_floor_mib=72.0,
    ),
    "rtx3090": SiliconRoofs(
        vram_gbps=860.0,
        ram_gbps=50.0,
        pcie_h2d_gbps=24.0,
        pcie_d2h_gbps=24.0,
        launch_floor_us=4.0,
        vram_gib=24.0,
        ram_gib=64.0,
        is_unified_memory=False,
        gpu_name="NVIDIA GeForce RTX 3090 (24 GiB sm_86)",
        measured=False,
        wire_peak_gbps=912.1,
        read_only_gbps=883.6,
        stream_rw_gbps=828.7,
        mem_clock_active_mhz=9501.0,
        mem_clock_max_mhz=9751.0,
        provenance="PRIOR",
        topology="discrete_gpu",
        arch="sm_86",
        gpu_tflops_fp16=142.0,
        gpu_tflops_fp16_f32acc=71.0,
        gpu_tflops_fp16_f32acc_unlocked=136.5,
        cpu_gflops_avx2=450.0,
        gpu_l2_mib=6.0,
        cpu_l3_mib=32.0,
        uma_pool_alpha=0.0,
        pcie_alpha_us=4.5,
        runtime_overhead_mib=650.0,
        graph_vram_floor_mib=144.0,
    ),
    "m4max": SiliconRoofs(
        vram_gbps=546.0,
        ram_gbps=546.0,
        pcie_h2d_gbps=0.0,
        pcie_d2h_gbps=0.0,
        launch_floor_us=3.5,
        vram_gib=48.0,
        ram_gib=64.0,
        is_unified_memory=True,
        gpu_name="Apple M4 Max (64 GiB Unified Memory)",
        measured=False,
        provenance="PRIOR",
        topology="unified_memory",
        arch="apple_metal_uma",
        gpu_tflops_fp16=54.0,
        cpu_gflops_avx2=520.0,
        gpu_l2_mib=24.0,
        cpu_l3_mib=48.0,
        uma_pool_alpha=0.14,
        pcie_alpha_us=0.0,
        runtime_overhead_mib=650.0,
        graph_vram_floor_mib=0.0,
    ),
    "strix-halo": SiliconRoofs(
        vram_gbps=215.0,
        ram_gbps=215.0,
        pcie_h2d_gbps=0.0,
        pcie_d2h_gbps=0.0,
        launch_floor_us=5.0,
        vram_gib=106.0,
        ram_gib=128.0,
        is_unified_memory=True,
        gpu_name="AMD Radeon 8060S (Strix Halo 128 GiB UMA)",
        measured=False,
        provenance="PRIOR",
        topology="unified_memory",
        arch="gfx1151",
        gpu_tflops_fp16=59.0,
        cpu_gflops_avx2=960.0,
        gpu_l2_mib=32.0,
        cpu_l3_mib=32.0,
        uma_pool_alpha=0.18,
        pcie_alpha_us=0.0,
        runtime_overhead_mib=800.0,
        graph_vram_floor_mib=0.0,
    ),
}


def _extract_fact_val(node: Any) -> tuple[float | None, bool]:
    if isinstance(node, Mapping):
        val = _opt_float(node.get("value", node.get("median")))
        prov = str(node.get("prov") or node.get("provenance") or "").strip().upper()
        is_meas = prov in ("MEAS", "MEASURED") and not bool(node.get("synthetic", False))
        return val, is_meas
    return _opt_float(node), False


def _first_present(candidates: Sequence[Any]) -> float | None:
    for c in candidates:
        v = _opt_float(c)
        if v is not None:
            return v
    return None


def _coerce_eta_anchors(raw_eta: Any) -> dict[str, dict[str, float]]:
    if not isinstance(raw_eta, Mapping):
        return {}
    out: dict[str, dict[str, float]] = {}
    for q_name, batches in raw_eta.items():
        if not isinstance(batches, Mapping):
            continue
        q_key = _normalize_quant_key(str(q_name))
        b_map: dict[str, float] = {}
        for b_key, b_val in batches.items():
            fv, _ = _extract_fact_val(b_val)
            if fv is not None and 0.0 < fv <= 1.25:
                b_map[str(b_key)] = _clamp(fv, 0.05, 1.0)
        if b_map:
            out[q_key] = b_map
    return out


def _coerce_silicon_roofs_from_dict(
    raw: Mapping[str, Any],
    *,
    fallback: SiliconRoofs,
) -> SiliconRoofs:
    """Safely parse flat, nested v4 (`facts`), or v2 (`derived`/`vn_profile`) silicon JSON."""
    s1_sub = raw.get("stage1") or raw.get("l1")
    s1_map = s1_sub if isinstance(s1_sub, Mapping) else {}
    flat = {**raw, **s1_map}

    facts = raw.get("facts") if isinstance(raw.get("facts"), Mapping) else {}
    der = raw.get("derived") if isinstance(raw.get("derived"), Mapping) else {}
    der_cpu = der.get("cpu") if isinstance(der.get("cpu"), Mapping) else {}
    der_gmem = der.get("gpu_mem") if isinstance(der.get("gpu_mem"), Mapping) else {}
    der_pcie = der.get("pcie") if isinstance(der.get("pcie"), Mapping) else {}
    der_ctrl = der.get("gpu_control") if isinstance(der.get("gpu_control"), Mapping) else {}
    der_ovl = der.get("overlap_tensor") if isinstance(der.get("overlap_tensor"), Mapping) else {}
    gdev = raw.get("gpu_device") if isinstance(raw.get("gpu_device"), Mapping) else {}
    host_meta = raw.get("host_meta") if isinstance(raw.get("host_meta"), Mapping) else {}
    env_hyg = raw.get("env_hygiene") if isinstance(raw.get("env_hygiene"), Mapping) else {}
    vn_prof = raw.get("vn_profile") if isinstance(raw.get("vn_profile"), Mapping) else {}
    vn_tiers = vn_prof.get("tiers") if isinstance(vn_prof.get("tiers"), Mapping) else {}
    vn_vram = vn_tiers.get("vram") if isinstance(vn_tiers.get("vram"), Mapping) else {}
    vn_ram = vn_tiers.get("host_ram") if isinstance(vn_tiers.get("host_ram"), Mapping) else {}
    tier_b = raw.get("tier_b") if isinstance(raw.get("tier_b"), Mapping) else {}
    probe5 = raw.get("probe5_gpu_mem_controller") if isinstance(raw.get("probe5_gpu_mem_controller"), Mapping) else {}
    probe_vec = raw.get("probe_vector") if isinstance(raw.get("probe_vector"), Mapping) else {}
    gpu_raw_blk = raw.get("gpu") if isinstance(raw.get("gpu"), Mapping) else {}
    probe_gpu = gpu_raw_blk if ("devices" not in gpu_raw_blk) else {}
    atlas_entry: Mapping[str, Any] = {}
    atlas_dev: Mapping[str, Any] = {}
    atlas_arch_key = ""
    if not probe_vec and isinstance(raw.get("summary"), Mapping):
        sum_map = raw["summary"]
        devs_map = gpu_raw_blk.get("devices") if isinstance(gpu_raw_blk.get("devices"), Mapping) else {}
        ref_arch = str(raw.get("arch") or gpu_raw_blk.get("reference_arch") or "").strip()
        if ref_arch and isinstance(sum_map.get(ref_arch), Mapping):
            atlas_arch_key = ref_arch
            atlas_entry = sum_map[ref_arch]
            if isinstance(devs_map.get(ref_arch), Mapping):
                atlas_dev = devs_map[ref_arch]
        elif sum_map:
            first_k = next(iter(sum_map.keys()))
            if isinstance(sum_map.get(first_k), Mapping):
                atlas_arch_key = str(first_k)
                atlas_entry = sum_map[first_k]
                if isinstance(devs_map.get(first_k), Mapping):
                    atlas_dev = devs_map[first_k]

    f_gpu_bw, f_gpu_meas = _extract_fact_val(facts.get("gpu_mem_bw_gbps"))
    f_gpu_rw_bw, _ = _extract_fact_val(facts.get("gpu_mem_rw_bw_gbps"))
    f_cpu_bw, f_cpu_meas = _extract_fact_val(facts.get("cpu_mem_bw_gbps"))
    f_vram_mib, f_vram_meas = _extract_fact_val(facts.get("gpu_vram_total_mib"))
    f_ram_mib, f_ram_meas = _extract_fact_val(facts.get("cpu_ram_total_mib"))
    f_fa_floor, _ = _extract_fact_val(facts.get("flash_attn_long_ctx_floor_us"))

    gpu_avail = raw.get("gpu_available")
    is_uma_raw = flat.get("is_unified_memory")
    if is_uma_raw is None:
        is_uma_raw = flat.get("is_uma")
    if is_uma_raw is None:
        is_uma_raw = gdev.get("integrated")
    if is_uma_raw is None:
        is_uma_raw = der_ovl.get("domain_is_uma")
    if is_uma_raw is None and str(vn_prof.get("domain") or "").lower().startswith("uma"):
        is_uma_raw = True
    is_uma = bool(is_uma_raw) if is_uma_raw is not None else fallback.is_unified_memory

    gpu_name = str(
        flat.get("gpu_name")
        or gdev.get("name")
        or probe_gpu.get("name")
        or atlas_entry.get("gpu_name")
        or atlas_dev.get("name")
        or vn_prof.get("name")
        or ("CPU-only" if gpu_avail is False else fallback.gpu_name)
    )
    arch = str(
        flat.get("arch")
        or gdev.get("arch")
        or probe_gpu.get("arch")
        or atlas_entry.get("arch")
        or atlas_dev.get("arch")
        or atlas_arch_key
        or fallback.arch
    )

    vram_gib_direct = _first_present([flat.get("vram_gib")])
    if vram_gib_direct is not None:
        vram_gib = max(0.0, vram_gib_direct)
    else:
        usable_mib = _first_present([gdev.get("usable_vram_mib")])
        total_vram_mib = _first_present([
            flat.get("vram_mib"),
            flat.get("total_vram_mib"),
            gdev.get("total_vram_mib"),
            gdev.get("vram_total_mib"),
            probe_gpu.get("vram_total_mib"),
            probe_gpu.get("total_vram_mib"),
            atlas_dev.get("vram_total_mib"),
            atlas_dev.get("total_vram_mib"),
            f_vram_mib,
            vn_vram.get("capacity_mib"),
        ])
        gtt_mib = _first_present([gdev.get("gtt_total_mib"), gdev.get("gtt_free_mib")])
        if gpu_avail is False:
            vram_gib = 0.0
        elif is_uma and usable_mib is not None and usable_mib > 0.0:
            vram_gib = usable_mib / 1024.0
        elif is_uma and gtt_mib is not None and total_vram_mib is not None and gtt_mib > total_vram_mib:
            vram_gib = (total_vram_mib + gtt_mib) / 1024.0
        elif total_vram_mib is not None:
            vram_gib = max(0.0, total_vram_mib / 1024.0)
        else:
            vram_gib = fallback.vram_gib

    ram_gib_direct = _first_present([flat.get("ram_gib")])
    if ram_gib_direct is not None:
        ram_gib = max(0.5, ram_gib_direct)
    else:
        ram_mib = _first_present([
            flat.get("ram_mib"),
            flat.get("total_ram_mib"),
            f_ram_mib,
            host_meta.get("total_ram_mib"),
            der_cpu.get("total_ram_mib"),
            vn_ram.get("capacity_mib"),
        ])
        ram_gib = max(0.5, ram_mib / 1024.0) if ram_mib is not None else fallback.ram_gib

    vram_gbps = _first_present([
        flat.get("vram_gbps"),
        flat.get("bw_gpu_gbps"),
        f_gpu_bw,
        probe_vec.get("vram_stream_gbps"),
        probe_vec.get("vram_stream_ldcg_gbps"),
        probe_vec.get("vram_stream_ldg_gbps"),
        atlas_entry.get("vram_stream_ldcg_gbps"),
        atlas_entry.get("vram_stream_gbps"),
        atlas_dev.get("vram_stream_gbps"),
        der_gmem.get("peak_read_gbps"),
        der_gmem.get("peak_copy_gbps"),
        vn_vram.get("measured_bw_gbs"),
        (probe5.get("peak_read_gbps") or {}).get("median") if isinstance(probe5.get("peak_read_gbps"), Mapping) else None,
        (probe5.get("peak_copy_gbps") or {}).get("median") if isinstance(probe5.get("peak_copy_gbps"), Mapping) else None,
    ])
    if gpu_avail is False or (vram_gib <= 0.0 and vram_gbps is None):
        vram_gbps = 0.0
    elif vram_gbps is None:
        vram_gbps = fallback.vram_gbps

    vram_rw_gbps = _first_present([
        flat.get("vram_rw_gbps"),
        flat.get("gdn_rw_gbps"),
        flat.get("stream_rw_gbps"),
        f_gpu_rw_bw,
        probe_vec.get("vram_rw_gbps"),
        probe_vec.get("gdn_rw_gbps"),
        atlas_entry.get("vram_rw_gbps"),
        atlas_entry.get("gdn_rw_gbps"),
        der_gmem.get("peak_rw_gbps"),
        der_gmem.get("peak_copy_gbps") if der_gmem.get("peak_read_gbps") else None,
    ])
    if vram_rw_gbps is not None and vram_rw_gbps <= 0.0:
        vram_rw_gbps = None

    ram_gbps = _first_present([
        flat.get("ram_gbps"),
        flat.get("bw_cpu_gbps"),
        f_cpu_bw,
        der_cpu.get("peak_read_gbps"),
        der_cpu.get("peak_copy_gbps"),
        vn_ram.get("measured_bw_gbs"),
    ])
    if ram_gbps is None:
        ram_gbps = vram_gbps if (is_uma and vram_gbps > 0.0) else fallback.ram_gbps
    ram_gbps = max(0.5, ram_gbps)

    if is_uma and vram_gbps <= 0.0 and ram_gbps > 0.0:
        vram_gbps = ram_gbps

    if is_uma or gpu_avail is False:
        pcie_h2d_gbps = 0.0
        pcie_d2h_gbps = 0.0
        pcie_alpha_us = 0.0
    else:
        pcie_h2d_gbps = _first_present([
            flat.get("pcie_h2d_gbps"),
            flat.get("beta_h2d_gbps"),
            probe_vec.get("pcie_h2d_gbps"),
            atlas_entry.get("pcie_h2d_gbps"),
            der_pcie.get("beta_gbps"),
            ((der_pcie.get("pinned") or {}).get("h2d") or {}).get("beta_gbps")
            if isinstance(der_pcie.get("pinned"), Mapping)
            else None,
        ])
        pcie_d2h_gbps = _first_present([
            flat.get("pcie_d2h_gbps"),
            flat.get("beta_d2h_gbps"),
            probe_vec.get("pcie_d2h_gbps"),
            atlas_entry.get("pcie_d2h_gbps"),
            der_pcie.get("beta_d2h_gbps"),
            ((der_pcie.get("pinned") or {}).get("d2h") or {}).get("beta_gbps")
            if isinstance(der_pcie.get("pinned"), Mapping)
            else None,
            pcie_h2d_gbps,
        ])
        if pcie_h2d_gbps is None:
            pcie_h2d_gbps = fallback.pcie_h2d_gbps
        if pcie_d2h_gbps is None:
            pcie_d2h_gbps = fallback.pcie_d2h_gbps
        pcie_alpha_us = _first_present([
            flat.get("pcie_alpha_us"),
            der_pcie.get("alpha_us"),
        ])
        if pcie_alpha_us is None:
            pcie_alpha_us = fallback.pcie_alpha_us

    launch_floor_us = _first_present([
        flat.get("launch_floor_us"),
        flat.get("small_op_floor_us"),
        flat.get("t_launch_us"),
        probe_vec.get("cuda_graph_us_per_node"),
        atlas_entry.get("cuda_graph_us_per_node"),
        der_ctrl.get("small_op_floor_us"),
        der_ctrl.get("launch_bubble_us"),
        f_fa_floor * 0.05 if (f_fa_floor is not None and f_fa_floor > 0.0) else None,
    ])
    if launch_floor_us is None or launch_floor_us <= 0.0:
        launch_floor_us = fallback.launch_floor_us

    # Read explicit FP16 TFLOPS keys first; never alias INT8 TOPS or FP32 TFLOPS 1:1 to FP16 TFLOPS.
    gpu_tflops_fp16 = _first_present([
        flat.get("gpu_tflops_fp16"),
        gdev.get("fp16_tflops"),
    ])
    if gpu_avail is False or vram_gib <= 0.0:
        gpu_tflops_fp16 = 0.0
    elif gpu_tflops_fp16 is None:
        arch_low = arch.lower()
        if "sm_86" in arch_low:
            gpu_tflops_fp16 = 142.0
        elif "sm_80" in arch_low:
            gpu_tflops_fp16 = 312.0
        elif "sm_89" in arch_low:
            gpu_tflops_fp16 = 121.0
        elif "sm_61" in arch_low:
            gpu_tflops_fp16 = 3.10
        elif "gfx1151" in arch_low:
            gpu_tflops_fp16 = 59.0
        else:
            # Convert INT8 quant TOPS (2x FP16) or FP32 TFLOPS cleanly if present, without 1:1 unit conflation.
            q_tops = _first_present([flat.get("gpu_quant_tops"), gdev.get("quant_tops")])
            fp32_tf = _first_present([flat.get("gpu_tflops_fp32"), gdev.get("fp32_tflops")])
            if q_tops is not None and q_tops > 0.0:
                gpu_tflops_fp16 = 0.5 * q_tops
            elif fp32_tf is not None and fp32_tf > 0.0:
                gpu_tflops_fp16 = 2.0 * fp32_tf
            else:
                gpu_tflops_fp16 = max(2.0, vram_gbps * 0.08)

    gpu_tflops_fp16_f32acc = _first_present([flat.get("gpu_tflops_fp16_f32acc")])
    gpu_tflops_fp16_f32acc_unlocked = _first_present([flat.get("gpu_tflops_fp16_f32acc_unlocked")])
    if gpu_avail is False or vram_gib <= 0.0:
        gpu_tflops_fp16_f32acc = 0.0
        gpu_tflops_fp16_f32acc_unlocked = 0.0
    else:
        if gpu_tflops_fp16_f32acc is None:
            gpu_tflops_fp16_f32acc = 71.0 if "sm_86" in arch.lower() else fallback.gpu_tflops_fp16_f32acc
        if gpu_tflops_fp16_f32acc_unlocked is None:
            gpu_tflops_fp16_f32acc_unlocked = (
                136.5 if "sm_86" in arch.lower() else fallback.gpu_tflops_fp16_f32acc_unlocked
            )

    phys_cores = int(_finite_float(host_meta.get("physical_cores") or der_cpu.get("physical_cores"), 6))
    cpu_gflops_avx2 = _first_present([
        flat.get("cpu_gflops_avx2"),
        float(phys_cores) * 48.0 if phys_cores > 0 else None,
    ])
    if cpu_gflops_avx2 is None or cpu_gflops_avx2 <= 0.0:
        cpu_gflops_avx2 = fallback.cpu_gflops_avx2

    l2_bytes = _first_present([gdev.get("l2_cache_bytes")])
    gpu_l2_mib = _first_present([
        flat.get("gpu_l2_mib"),
        probe_vec.get("l2_hw_mb"),
        probe_gpu.get("l2_hw_mb"),
        atlas_entry.get("l2_hw_mb"),
        atlas_dev.get("l2_hw_mb"),
        (l2_bytes / _MIB) if l2_bytes is not None and l2_bytes > 0 else None,
    ])
    if gpu_l2_mib is None or gpu_l2_mib <= 0.0:
        gpu_l2_mib = 0.0 if gpu_avail is False else fallback.gpu_l2_mib

    l3_bytes = _first_present([env_hyg.get("l3_cache_bytes"), host_meta.get("l3_cache_bytes")])
    cpu_l3_mib = _first_present([
        flat.get("cpu_l3_mib"),
        (l3_bytes / _MIB) if l3_bytes is not None and l3_bytes > 0 else None,
    ])
    if cpu_l3_mib is None or cpu_l3_mib <= 0.0:
        cpu_l3_mib = fallback.cpu_l3_mib

    synthetic = bool(raw.get("synthetic", False))
    prov_str = str(raw.get("provenance") or "").strip().upper()
    explicit_meas = flat.get("measured")
    if synthetic or prov_str == "PRIOR":
        is_measured = False
    elif isinstance(explicit_meas, bool):
        is_measured = explicit_meas
    elif prov_str in ("MEAS", "MEASURED"):
        is_measured = True
    elif str(tier_b.get("status") or "").strip().upper() == "MEASURED":
        is_measured = True
    elif f_gpu_meas or f_cpu_meas or f_vram_meas or f_ram_meas:
        is_measured = True
    elif bool(probe5.get("measured")) or bool(raw.get("probe_binary")) or bool(probe_vec) or bool(atlas_entry):
        is_measured = True
    else:
        is_measured = False

    provenance = "MEASURED" if is_measured else "PRIOR"
    if gpu_avail is False or vram_gib <= 0.0:
        topology = "cpu_only"
    elif is_uma:
        topology = "unified_memory"
    else:
        topology = "discrete_gpu"

    vn_quirks = vn_prof.get("backend_quirks") if isinstance(vn_prof.get("backend_quirks"), Mapping) else {}
    raw_uma_a = _first_present([
        flat.get("uma_pool_alpha"),
        der_ovl.get("uma_pool_alpha") if is_uma else None,
        vn_quirks.get("uma_pool_alpha") if is_uma else None,
    ])
    uma_pool_alpha = float(raw_uma_a) if (is_uma and raw_uma_a is not None) else (fallback.uma_pool_alpha if is_uma else 0.0)
    if not is_uma:
        uma_pool_alpha = 0.0

    bw_tiers = raw.get("bandwidth_tiers") if isinstance(raw.get("bandwidth_tiers"), Mapping) else {}
    wire_peak_gbps = _first_present([
        flat.get("wire_peak_gbps"),
        bw_tiers.get("wire_peak_gbps"),
        fallback.wire_peak_gbps if fallback.wire_peak_gbps > 0.0 else None,
    ])
    read_only_gbps = _first_present([
        flat.get("read_only_gbps"),
        bw_tiers.get("read_only_gbps"),
        fallback.read_only_gbps if fallback.read_only_gbps > 0.0 else None,
    ])
    stream_rw_gbps = _first_present([
        flat.get("stream_rw_gbps"),
        bw_tiers.get("stream_rw_gbps"),
        vram_rw_gbps,
        fallback.stream_rw_gbps if fallback.stream_rw_gbps > 0.0 else None,
    ])
    mem_clock_active_mhz = _first_present([
        flat.get("mem_clock_active_mhz"),
        bw_tiers.get("mem_clock_active_mhz"),
        fallback.mem_clock_active_mhz if fallback.mem_clock_active_mhz > 0.0 else None,
    ])
    mem_clock_max_mhz = _first_present([
        flat.get("mem_clock_max_mhz"),
        bw_tiers.get("mem_clock_max_mhz"),
        fallback.mem_clock_max_mhz if fallback.mem_clock_max_mhz > 0.0 else None,
    ])

    eta_anchors = _coerce_eta_anchors(
        facts.get("eta_q") or tier_b.get("eta_q") or der_gmem.get("eta_q_anchors")
    )

    graph_floor = _first_present([
        flat.get("graph_vram_floor_mib"),
        0.0 if (is_uma or topology == "cpu_only") else None,
        fallback.graph_vram_floor_mib,
    ])
    overhead_mib = _first_present([
        flat.get("runtime_overhead_mib"),
        vn_prof.get("runtime_overhead_mib"),
        fallback.runtime_overhead_mib,
    ])

    return SiliconRoofs(
        vram_gbps=max(0.0, float(vram_gbps)),
        ram_gbps=max(0.5, float(ram_gbps)),
        pcie_h2d_gbps=max(0.0, float(pcie_h2d_gbps)),
        pcie_d2h_gbps=max(0.0, float(pcie_d2h_gbps)),
        launch_floor_us=max(0.0, float(launch_floor_us)),
        vram_gib=max(0.0, float(vram_gib)),
        ram_gib=max(0.5, float(ram_gib)),
        is_unified_memory=bool(is_uma),
        gpu_name=_ascii_safe(gpu_name),
        measured=bool(is_measured),
        provenance=provenance,
        topology=topology,
        arch=_ascii_safe(arch),
        gpu_tflops_fp16=max(0.0, float(gpu_tflops_fp16 or 0.0)),
        gpu_tflops_fp16_f32acc=max(0.0, float(gpu_tflops_fp16_f32acc or 0.0)),
        gpu_tflops_fp16_f32acc_unlocked=max(0.0, float(gpu_tflops_fp16_f32acc_unlocked or 0.0)),
        cpu_gflops_avx2=max(1.0, float(cpu_gflops_avx2)),
        gpu_l2_mib=max(0.0, float(gpu_l2_mib)),
        cpu_l3_mib=max(0.5, float(cpu_l3_mib)),
        uma_pool_alpha=max(0.0, uma_pool_alpha),
        pcie_alpha_us=max(0.0, float(pcie_alpha_us)),
        runtime_overhead_mib=max(0.0, float(overhead_mib or 340.0)),
        graph_vram_floor_mib=max(0.0, float(graph_floor or 0.0)),
        eta_anchors=eta_anchors,
        vram_rw_gbps=float(vram_rw_gbps) if vram_rw_gbps is not None else fallback.vram_rw_gbps,
        wire_peak_gbps=max(0.0, float(wire_peak_gbps or 0.0)),
        read_only_gbps=max(0.0, float(read_only_gbps or 0.0)),
        stream_rw_gbps=max(0.0, float(stream_rw_gbps or 0.0)),
        mem_clock_active_mhz=max(0.0, float(mem_clock_active_mhz or 0.0)),
        mem_clock_max_mhz=max(0.0, float(mem_clock_max_mhz or 0.0)),
    )


def load_silicon_roofs(
    profile_path: str | Path | Mapping[str, Any] | SiliconRoofs | None = None,
    *,
    fallback_preset: str = "orion-p52",
) -> SiliconRoofs:
    """Safely load Stage 1 SiliconRoofs from silicon_profile_v4.json, v2 profile, dict, or fallback."""
    if isinstance(profile_path, SiliconRoofs):
        return profile_path

    fb_key = fallback_preset.strip().lower()
    fallback = _FALLBACK_SILICON_PROFILES.get(fb_key, _FALLBACK_SILICON_PROFILES["orion-p52"])

    if profile_path is None:
        return fallback
    if isinstance(profile_path, Mapping):
        return _coerce_silicon_roofs_from_dict(profile_path, fallback=fallback)
    if isinstance(profile_path, str):
        key_s = profile_path.strip().lower()
        if key_s in _FALLBACK_SILICON_PROFILES:
            return _FALLBACK_SILICON_PROFILES[key_s]

    path = Path(profile_path)
    if not path.is_file():
        return fallback
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return fallback
    if not isinstance(raw, Mapping):
        return fallback
    return _coerce_silicon_roofs_from_dict(raw, fallback=fallback)


# ==============================================================================
# Stage 2: Memory Layout (Block 0..N-1 Placement, MoE Cache & Swap Risk)
# ==============================================================================


@dataclass(frozen=True)
class ModelSpec:
    """Normalized model geometry & serving configuration for 6-Stage analysis."""

    name: str
    n_layers: int
    n_embd: int
    n_head: int
    n_head_kv: int
    n_ff: int
    n_expert: int
    n_expert_used: int
    quant_bpw: float
    is_moe: bool
    is_mla: bool
    kv_lora_rank: int
    n_ssm_layers: int
    vocab_size: int
    ngl: int | None
    moe_cache_mib: float | None
    kv_quant_bytes: float
    context_len: int
    quant_name: str = "Q4_K"
    head_dim: int = 128
    qk_rope_head_dim: int = 64
    qk_nope_head_dim: int = 128
    v_head_dim: int = 128
    n_ff_shared: int = 0
    n_swa_layers: int = 0
    sliding_window: int = 0
    tied_embeddings: bool = False
    mrc_gamma: float = 0.31
    zipf_alpha: float = 0.85
    n_slots: int = 1
    draft_k: int = 0
    draft_alpha: float = 0.65
    expected_accepted: float | None = None
    draft_cost_ms: float | None = None
    draft_weight_mib: float = 0.0
    total_weight_mib_override: float | None = None
    shared_weight_mib_override: float | None = None
    expert_weight_mib_override: float | None = None
    embed_lm_head_mib_override: float | None = None
    vision_projector_mib: float = 0.0
    loop_count: int = 1
    loop_start: int = 0
    loop_end: int = 0
    loop_extra_shared_mib: float = 0.0
    loop_extra_expert_mib: float = 0.0
    active_weight_mib_override: float | None = None
    n_kv_layers_override: int | None = None
    kv_elems_full_override: int | None = None
    kv_elems_swa_override: int | None = None
    gguf_sha256: str = ""
    quant_mix_mib: dict[str, float] = field(default_factory=dict)
    lm_head_mib_override: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json_obj(self)


def normalize_model_spec(spec: ModelSpec | Mapping[str, Any] | Any) -> ModelSpec:
    """Normalize a standalone dict, ModelSpec, or FitModelSpec into ModelSpec."""
    if isinstance(spec, ModelSpec):
        return spec

    if isinstance(spec, Mapping):
        d = dict(spec)
    elif is_dataclass(spec) and not isinstance(spec, type):
        d = asdict(spec)
        for prop in ("n_experts", "active_experts", "is_sparse_moe"):
            if hasattr(spec, prop):
                d.setdefault(prop, getattr(spec, prop))
    else:
        d = {
            k: getattr(spec, k)
            for k in dir(spec)
            if not k.startswith("_") and not callable(getattr(spec, k))
        }

    name = _ascii_safe(d.get("name") or d.get("model_name") or "unknown-model")
    n_layers = max(1, int(_finite_float(d.get("n_layers"), 32)))
    n_embd = max(64, int(_finite_float(d.get("n_embd") or d.get("d_model") or d.get("hidden_size"), 4096)))
    n_head = max(1, int(_finite_float(d.get("n_head") or d.get("num_attention_heads"), max(1, n_embd // 128))))

    kv_elems_override = _opt_float(d.get("kv_elems_per_layer_per_token"))
    head_dim_raw = _opt_float(d.get("head_dim"))
    if head_dim_raw is not None and head_dim_raw > 0:
        head_dim = int(head_dim_raw)
    else:
        head_dim = max(32, n_embd // n_head) if n_embd >= n_head else 128

    n_head_kv_raw = d.get("n_head_kv") or d.get("num_key_value_heads")
    if n_head_kv_raw is not None:
        n_head_kv = max(1, int(_finite_float(n_head_kv_raw, 1)))
    elif kv_elems_override is not None and kv_elems_override > 0:
        n_head_kv = max(1, int(round(kv_elems_override / max(1.0, 2.0 * head_dim))))
    else:
        n_head_kv = max(1, n_head // 4)

    n_expert = max(
        0,
        int(_finite_float(d.get("n_expert") or d.get("expert_count") or d.get("num_local_experts"), 0)),
    )
    n_expert_used = max(
        0,
        int(_finite_float(d.get("n_expert_used") or d.get("experts_active") or d.get("num_experts_per_tok"), 0)),
    )

    is_moe_raw = d.get("is_moe")
    if is_moe_raw is None:
        is_moe_raw = d.get("is_sparse_moe")
    is_moe = bool(is_moe_raw) if is_moe_raw is not None else (n_expert > 1 and n_expert_used > 0)
    if is_moe and n_expert <= 1:
        n_expert = 8
    if is_moe and n_expert_used <= 0:
        n_expert_used = min(2, n_expert)
    if not is_moe:
        n_expert = 0
        n_expert_used = 0

    kv_lora_rank = max(0, int(_finite_float(d.get("kv_lora_rank"), 0)))
    is_mla = bool(d.get("is_mla", False) or kv_lora_rank > 0)
    if is_mla and kv_lora_rank <= 0:
        kv_lora_rank = 512

    loop_count = max(1, int(_finite_float(d.get("loop_count"), 1)))
    loop_start = max(0, int(_finite_float(d.get("loop_start"), 0)))
    loop_end = max(0, int(_finite_float(d.get("loop_end"), 0)))
    if loop_count > 1:
        if not (0 <= loop_start < loop_end <= n_layers):
            loop_start = 0
            loop_end = n_layers
        n_logical_layers = n_layers + (loop_count - 1) * (loop_end - loop_start)
    else:
        loop_start = 0
        loop_end = 0
        n_logical_layers = n_layers

    n_ssm_raw = d.get("n_ssm_layers")
    if n_ssm_raw is None:
        n_ssm_raw = d.get("n_recurrent_layers")
    if n_ssm_raw is not None:
        n_ssm_layers = max(0, min(n_layers, int(_finite_float(n_ssm_raw, 0))))
    elif d.get("n_kv_layers") is not None:
        n_kv_raw = max(0, int(_finite_float(d.get("n_kv_layers"), n_logical_layers)))
        if loop_count > 1 and n_logical_layers > n_layers and n_kv_raw > n_layers:
            n_kv_l = max(0, min(n_layers, int(round(float(n_kv_raw) * float(n_layers) / float(n_logical_layers)))))
        else:
            n_kv_l = max(0, min(n_layers, n_kv_raw))
        n_ssm_layers = max(0, n_layers - n_kv_l)
    else:
        n_ssm_layers = 0

    n_ff_default = n_embd * 3 if not is_moe else max(512, n_embd // 2)
    raw_ff = d.get("n_ff") or d.get("intermediate_size")
    if raw_ff is None:
        raw_ff = (d.get("expert_ff_dim") or d.get("dense_ff_dim")) if is_moe else d.get("dense_ff_dim")
    n_ff = max(64, int(_finite_float(raw_ff, n_ff_default)))
    raw_ff_shared = d.get("n_ff_shared")
    if raw_ff_shared is None and is_moe:
        raw_ff_shared = d.get("dense_ff_dim")
    n_ff_shared = max(0, int(_finite_float(raw_ff_shared, 0)))
    vocab_raw = _finite_float(d.get("vocab_size"), 0.0)
    vocab_size = max(1000, int(vocab_raw)) if vocab_raw > 0 else 128000

    quant_name = _ascii_safe(d.get("quant") or "Q4_K").strip()
    bytes_pw = _resolve_bytes_per_weight(
        d.get("quant_bpw") if d.get("quant_bpw") is not None else d.get("bytes_per_weight"),
        quant_name,
    )

    ngl_raw = d.get("ngl")
    ngl = None if ngl_raw is None else max(0, int(_finite_float(ngl_raw, n_layers)))

    mc_raw = d.get("moe_cache_mib")
    moe_cache_mib = None if mc_raw is None else max(0.0, _finite_float(mc_raw, 0.0))

    kv_q_raw = d.get("kv_quant_bytes")
    kv_quant_bytes = _clamp(_finite_float(kv_q_raw, 1.0625), 0.25, 4.0) if kv_q_raw is not None else 1.0625

    context_len = max(1, int(_finite_float(d.get("context_len") or d.get("ctx_len"), 4096)))
    n_swa_raw = max(0, int(_finite_float(d.get("n_swa_layers"), 0)))
    if loop_count > 1 and n_logical_layers > n_layers and n_swa_raw > (n_layers - n_ssm_layers):
        n_swa_raw = int(round(float(n_swa_raw) * float(n_layers) / float(n_logical_layers)))
    n_swa_layers = max(0, min(n_layers - n_ssm_layers, n_swa_raw))
    sliding_window = max(0, int(_finite_float(d.get("sliding_window"), 0)))
    mrc_gamma = _clamp(_finite_float(d.get("mrc_gamma"), 0.31), 0.12, 0.85)
    zipf_alpha = _clamp(_finite_float(d.get("zipf_alpha"), 0.85), 0.0, 2.5)
    n_slots = max(1, int(_finite_float(d.get("n_slots"), 1)))

    draft_k = max(0, int(_finite_float(d.get("draft_k"), 0)))
    draft_alpha = _clamp(_finite_float(d.get("draft_alpha"), 0.65), 0.0, 0.99)
    exp_acc_raw = _opt_float(d.get("expected_accepted"))
    expected_accepted = _clamp(exp_acc_raw, 0.0, float(max(1, draft_k))) if exp_acc_raw is not None else None
    draft_cost_ms = _opt_float(d.get("draft_cost_ms"))
    draft_weight_mib = max(0.0, _finite_float(d.get("draft_weight_mib"), 0.0))

    tied_emb = bool(d.get("tied_embeddings", False))
    tot_ovr = _opt_float(d.get("total_weight_mib"))
    sh_ovr = _opt_float(d.get("shared_weight_mib"))
    exp_ovr = _opt_float(d.get("expert_weight_mib"))
    lm_head_ovr = _opt_float(d.get("lm_head_mib"))
    if lm_head_ovr is not None and lm_head_ovr <= 0.0:
        lm_head_ovr = None
    emb_explicit = _opt_float(d.get("embed_lm_head_mib"))
    if emb_explicit is not None:
        emb_ovr = emb_explicit
    else:
        tok_emb = _opt_float(d.get("token_embd_mib"))
        if lm_head_ovr is not None:
            emb_ovr = max(lm_head_ovr, tok_emb or 0.0) if tied_emb else ((tok_emb or 0.0) + lm_head_ovr)
        else:
            emb_ovr = tok_emb
    vis_mib = max(0.0, _finite_float(d.get("vision_projector_mib"), 0.0))
    loop_extra_sh = max(0.0, _finite_float(d.get("loop_extra_shared_mib"), 0.0))
    loop_extra_exp = max(0.0, _finite_float(d.get("loop_extra_expert_mib"), 0.0))
    act_ovr = _opt_float(
        d.get("active_weight_mib") if d.get("active_weight_mib") is not None else d.get("active_weight_mib_override")
    )
    g_sha = _ascii_safe(d.get("gguf_sha256") or "").strip()
    raw_qmix = d.get("quant_mix_mib")
    qmix: dict[str, float] = {}
    if isinstance(raw_qmix, Mapping):
        for qk, qv in raw_qmix.items():
            fv = _finite_float(qv, 0.0)
            if fv > 0.0:
                qmix[_ascii_safe(str(qk))] = round(fv, 2)

    return ModelSpec(
        name=name,
        n_layers=n_layers,
        n_embd=n_embd,
        n_head=n_head,
        n_head_kv=n_head_kv,
        n_ff=n_ff,
        n_expert=n_expert,
        n_expert_used=n_expert_used,
        quant_bpw=bytes_pw,
        is_moe=is_moe,
        is_mla=is_mla,
        kv_lora_rank=kv_lora_rank,
        n_ssm_layers=n_ssm_layers,
        vocab_size=vocab_size,
        ngl=ngl,
        moe_cache_mib=moe_cache_mib,
        kv_quant_bytes=kv_quant_bytes,
        context_len=context_len,
        quant_name=quant_name,
        head_dim=head_dim,
        qk_rope_head_dim=max(16, int(_finite_float(d.get("qk_rope_head_dim"), 64))),
        qk_nope_head_dim=max(32, int(_finite_float(d.get("qk_nope_head_dim"), head_dim))),
        v_head_dim=max(32, int(_finite_float(d.get("v_head_dim"), head_dim))),
        n_ff_shared=n_ff_shared,
        n_swa_layers=n_swa_layers,
        sliding_window=sliding_window,
        tied_embeddings=tied_emb,
        mrc_gamma=mrc_gamma,
        zipf_alpha=zipf_alpha,
        n_slots=n_slots,
        draft_k=draft_k,
        draft_alpha=draft_alpha,
        expected_accepted=expected_accepted,
        draft_cost_ms=draft_cost_ms,
        draft_weight_mib=draft_weight_mib,
        total_weight_mib_override=tot_ovr,
        shared_weight_mib_override=sh_ovr,
        expert_weight_mib_override=exp_ovr,
        embed_lm_head_mib_override=emb_ovr,
        vision_projector_mib=vis_mib,
        loop_count=loop_count,
        loop_start=loop_start,
        loop_end=loop_end,
        loop_extra_shared_mib=loop_extra_sh,
        loop_extra_expert_mib=loop_extra_exp,
        active_weight_mib_override=act_ovr,
        n_kv_layers_override=(
            int(_finite_float(d.get("n_kv_layers"), 0)) if d.get("n_kv_layers") is not None else None
        ),
        kv_elems_full_override=(
            int(_finite_float(d.get("kv_elems_per_layer_per_token"), 0))
            if d.get("kv_elems_per_layer_per_token") is not None
            and _finite_float(d.get("kv_elems_per_layer_per_token"), 0) > 0
            else None
        ),
        kv_elems_swa_override=(
            int(_finite_float(d.get("kv_elems_swa_per_layer_per_token"), 0))
            if d.get("kv_elems_swa_per_layer_per_token") is not None
            and _finite_float(d.get("kv_elems_swa_per_layer_per_token"), 0) > 0
            else None
        ),
        gguf_sha256=g_sha,
        quant_mix_mib=qmix,
        lm_head_mib_override=lm_head_ovr,
    )


def compute_expected_unique_experts(
    batch_size: int,
    n_expert: int,
    n_expert_used: int,
    *,
    zipf_alpha: float = 0.85,
    measured_e_unique: float | None = None,
) -> float:
    """Expected unique active routed experts E_unique(B) bounded in [k, min(E, B*k)]."""
    e_tot = max(0, int(n_expert))
    k_act = max(0, min(e_tot, int(n_expert_used)))
    b = max(1, int(batch_size))
    if e_tot == 0 or k_act == 0:
        return 0.0
    upper = float(min(e_tot, b * k_act))
    lower = float(k_act)
    if measured_e_unique is not None and math.isfinite(float(measured_e_unique)):
        return _clamp(float(measured_e_unique), lower, upper)
    if b <= 1:
        return lower

    alpha = max(0.0, float(zipf_alpha))
    if alpha <= 1e-6:
        p_u = min(1.0, float(k_act) / float(e_tot))
        e_val = float(e_tot) * (1.0 - (1.0 - p_u) ** float(b))
        return _clamp(e_val, lower, upper)

    raw_w = [(float(i + 1)) ** (-alpha) for i in range(e_tot)]
    w_sum = sum(raw_w)
    probs = [min(1.0, float(k_act) * (w / w_sum)) for w in raw_w]
    s_p = sum(probs)
    if s_p > 0.0 and abs(s_p - float(k_act)) > 1e-4:
        sat = sum(1.0 for p in probs if p >= 0.999999)
        rem_k = max(0.0, float(k_act) - float(sat))
        rem_w = sum(p for p in probs if p < 0.999999)
        if rem_w > 0.0:
            probs = [1.0 if p >= 0.999999 else min(1.0, p * (rem_k / rem_w)) for p in probs]

    e_zipf = sum(1.0 - (1.0 - p) ** float(b) for p in probs)
    return _clamp(e_zipf, lower, upper)


def _layer_kind_schedule(spec: ModelSpec) -> list[str]:
    n = spec.n_layers
    n_ssm = max(0, min(n, spec.n_ssm_layers))
    n_attn = n - n_ssm
    attn_label = "mla_attn" if spec.is_mla else "attn"

    kinds: list[str] = []
    if n_attn == 0:
        return ["ssm"] * n
    if n_ssm == 0:
        kinds = [attn_label] * n
    else:
        prev = 0
        for i in range(n):
            cur = ((i + 1) * n_attn) // n
            kinds.append(attn_label if cur > prev else "ssm")
            prev = cur

    if spec.n_swa_layers > 0 and not spec.is_mla:
        swa_left = spec.n_swa_layers
        for idx, k in enumerate(kinds):
            if k == attn_label and swa_left > 0:
                kinds[idx] = "swa_attn"
                swa_left -= 1
    return kinds


def _layer_pass_multiplier(spec: ModelSpec, layer_idx: int) -> int:
    """Return how many times physical block `layer_idx` executes per token (looped transformers)."""
    if spec.loop_count <= 1:
        return 1
    end = spec.loop_end if (0 <= spec.loop_start < spec.loop_end <= spec.n_layers) else spec.n_layers
    start = spec.loop_start if (0 <= spec.loop_start < end) else 0
    return spec.loop_count if (start <= layer_idx < end) else 1


def _layer_kv_mib(spec: ModelSpec, layer_kind: str, context_len: int, *, n_slots: int = 1) -> float:
    if layer_kind == "ssm" or context_len <= 0:
        return 0.0
    eff_ctx = context_len
    if layer_kind == "swa_attn" and spec.sliding_window > 0:
        eff_ctx = min(context_len, spec.sliding_window)

    if spec.is_mla:
        elems_per_tok = float(spec.kv_lora_rank + spec.qk_rope_head_dim)
    else:
        elems_per_tok = float(2 * spec.n_head_kv * spec.head_dim)
    return (elems_per_tok * spec.kv_quant_bytes * float(eff_ctx) * float(max(1, n_slots))) / _MIB


def _estimate_weight_components_mib(spec: ModelSpec) -> tuple[float, float, float, float]:
    bpw = spec.quant_bpw
    n_embd = float(spec.n_embd)
    n_layers = float(spec.n_layers)

    if spec.embed_lm_head_mib_override is not None and spec.embed_lm_head_mib_override > 0:
        embed_lm_mib = spec.embed_lm_head_mib_override
    else:
        emb_mult = 1.0 if spec.tied_embeddings else 2.0
        lm_bpw = max(bpw, min(1.0625, bpw * 1.25)) if bpw < 1.0 else bpw
        embed_lm_mib = (float(spec.vocab_size) * n_embd * emb_mult * lm_bpw) / _MIB

    if spec.is_mla:
        q_dim = float(spec.n_head) * float(spec.qk_nope_head_dim + spec.qk_rope_head_dim)
        kv_comp = n_embd * float(spec.kv_lora_rank + spec.qk_rope_head_dim)
        kv_expand = float(spec.kv_lora_rank) * float(spec.n_head) * float(spec.qk_nope_head_dim + spec.v_head_dim)
        o_proj = float(spec.n_head) * float(spec.v_head_dim) * n_embd
        attn_params = n_embd * q_dim + kv_comp + kv_expand + o_proj
    else:
        q_dim = float(spec.n_head * spec.head_dim)
        kv_dim = float(spec.n_head_kv * spec.head_dim)
        attn_params = 2.0 * n_embd * q_dim + 2.0 * n_embd * kv_dim
    attn_mib_geom = (attn_params * bpw) / _MIB

    if spec.is_moe:
        shared_ffn_params = (3.0 * n_embd * float(spec.n_ff_shared)) if spec.n_ff_shared > 0 else 0.0
        router_params = n_embd * float(spec.n_expert)
        shared_ffn_mib_geom = ((shared_ffn_params + router_params) * bpw) / _MIB
        routed_mib_geom = ((float(spec.n_expert) * 3.0 * n_embd * float(spec.n_ff)) * bpw) / _MIB
    else:
        shared_ffn_mib_geom = ((3.0 * n_embd * float(spec.n_ff)) * bpw) / _MIB
        routed_mib_geom = 0.0

    if spec.shared_weight_mib_override is not None and spec.shared_weight_mib_override > 0:
        tot_shared = spec.shared_weight_mib_override
        geom_shared = max(1e-6, attn_mib_geom + shared_ffn_mib_geom)
        attn_frac = attn_mib_geom / geom_shared
        per_layer_shared_total = tot_shared / n_layers
        attn_mib = per_layer_shared_total * attn_frac
        shared_ffn_mib = per_layer_shared_total * (1.0 - attn_frac)
    elif spec.total_weight_mib_override is not None and spec.total_weight_mib_override > 0 and not spec.is_moe:
        non_emb = max(1.0, spec.total_weight_mib_override - embed_lm_mib)
        geom_shared = max(1e-6, attn_mib_geom + shared_ffn_mib_geom)
        attn_frac = attn_mib_geom / geom_shared
        per_layer_shared_total = non_emb / n_layers
        attn_mib = per_layer_shared_total * attn_frac
        shared_ffn_mib = per_layer_shared_total * (1.0 - attn_frac)
    else:
        attn_mib = attn_mib_geom
        shared_ffn_mib = shared_ffn_mib_geom

    if spec.expert_weight_mib_override is not None and spec.expert_weight_mib_override > 0 and spec.is_moe:
        routed_mib = spec.expert_weight_mib_override / n_layers
    else:
        routed_mib = routed_mib_geom

    return embed_lm_mib, attn_mib, shared_ffn_mib, routed_mib


@dataclass(frozen=True)
class LayerPlacement:
    """Stage 2 memory placement of a single Transformer/SSM block (Block 0..N-1)."""

    layer_idx: int
    layer_name: str
    layer_kind: str
    is_moe: bool
    placement: str
    shared_mib: float
    routed_expert_mib: float
    kv_cache_mib: float
    moe_cache_mib: float
    gpu_mib: float
    cpu_mib: float

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json_obj(self)


@dataclass(frozen=True)
class MemoryMap:
    """Stage 2 complete model placement across Block 0..N-1, MoE cache hit rate, KV cache, and swap risk."""

    model_name: str
    context_len: int
    n_slots: int
    n_layers: int
    ngl_effective: int
    placement_mode: str
    embed_lm_head_mib: float
    embed_lm_head_on_gpu: bool
    shared_weights_total_mib: float
    routed_experts_total_mib: float
    total_weights_mib: float
    kv_cache_total_mib: float
    moe_cache_mib: float
    moe_cache_hit_rate: float
    moe_hit_rate_source: str
    runtime_overhead_mib: float
    draft_weight_mib: float
    vision_projector_mib: float
    total_vram_used_mib: float
    total_ram_used_mib: float
    vram_budget_mib: float
    ram_budget_mib: float
    vram_utilization_pct: float
    ram_utilization_pct: float
    vram_overflow_mib: float
    graph_cliff_active: bool
    swap_risk: str
    swap_risk_reason: str
    layers: tuple[LayerPlacement, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json_obj(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, allow_nan=False)


def compute_memory_map(
    model_spec: ModelSpec | Mapping[str, Any] | Any,
    roofs: SiliconRoofs | str | Path | Mapping[str, Any] | None = None,
    *,
    n_slots: int | None = None,
    measured_moe_hit_rate: float | None = None,
) -> MemoryMap:
    """Compute Stage 2 per-block placement (Block 0..N-1), MoE MRC hit rate, KV MiB, and swap risk."""
    spec = normalize_model_spec(model_spec)
    rf = load_silicon_roofs(roofs)
    slots = max(1, int(n_slots if n_slots is not None else spec.n_slots))

    vram_budget_mib = max(0.0, rf.vram_gib * 1024.0)
    ram_budget_mib = max(512.0, rf.ram_gib * 1024.0)
    is_cpu_only = rf.topology == "cpu_only" or vram_budget_mib <= 0.0
    is_uma = rf.is_unified_memory and not is_cpu_only

    embed_lm_mib, attn_mib, shared_ffn_mib, routed_mib = _estimate_weight_components_mib(spec)
    layer_shared_mib = attn_mib + shared_ffn_mib
    kinds = _layer_kind_schedule(spec)
    layer_kv_list = [
        _layer_kv_mib(spec, k, spec.context_len, n_slots=slots) * float(_layer_pass_multiplier(spec, idx))
        for idx, k in enumerate(kinds)
    ]

    total_shared_mib = layer_shared_mib * spec.n_layers + embed_lm_mib + spec.vision_projector_mib
    total_routed_mib = routed_mib * spec.n_layers
    total_weights_mib = total_shared_mib + total_routed_mib
    total_kv_mib = sum(layer_kv_list)
    overhead = rf.runtime_overhead_mib
    draft_mib = spec.draft_weight_mib

    per_layer_full_gpu_mib = layer_shared_mib + routed_mib
    fixed_gpu_mib = overhead + spec.vision_projector_mib + draft_mib + embed_lm_mib

    if is_cpu_only:
        ngl_eff = 0
        hybrid_moe = False
    elif spec.ngl is not None:
        ngl_eff = max(0, min(spec.n_layers, spec.ngl))
        full_req = fixed_gpu_mib + total_kv_mib + ngl_eff * per_layer_full_gpu_mib
        hybrid_moe = spec.is_moe and ngl_eff > 0 and (not is_uma) and (full_req > vram_budget_mib)
    else:
        full_req = fixed_gpu_mib + total_kv_mib + total_weights_mib
        if full_req <= vram_budget_mib:
            ngl_eff = spec.n_layers
            hybrid_moe = False
        elif spec.is_moe and (fixed_gpu_mib + total_kv_mib + spec.n_layers * layer_shared_mib) <= vram_budget_mib:
            ngl_eff = spec.n_layers
            hybrid_moe = True
        else:
            avail = max(0.0, vram_budget_mib - fixed_gpu_mib)
            step_cost = (layer_shared_mib if spec.is_moe else per_layer_full_gpu_mib) + (
                total_kv_mib / max(1, spec.n_layers)
            )
            ngl_eff = min(spec.n_layers, int(avail // max(1.0, step_cost)))
            hybrid_moe = spec.is_moe and ngl_eff > 0

    if not spec.is_moe or total_routed_mib <= 0.0:
        moe_cache_mib = 0.0
        hit_rate = 0.0
        hit_src = "N/A"
    elif measured_moe_hit_rate is not None and math.isfinite(float(measured_moe_hit_rate)):
        moe_cache_mib = float(spec.moe_cache_mib or 0.0)
        hit_rate = _clamp(float(measured_moe_hit_rate), 0.0, 1.0)
        hit_src = "MEASURED"
    elif ngl_eff == spec.n_layers and not hybrid_moe and not is_cpu_only:
        moe_cache_mib = 0.0
        hit_rate = 1.0
        hit_src = "FULL_RESIDENT"
    elif hybrid_moe and ngl_eff > 0:
        gpu_shared_used = (
            overhead
            + spec.vision_projector_mib
            + draft_mib
            + embed_lm_mib
            + ngl_eff * layer_shared_mib
            + sum(layer_kv_list[:ngl_eff])
        )
        headroom_for_cache = max(0.0, vram_budget_mib - gpu_shared_used - rf.graph_vram_floor_mib)
        if spec.moe_cache_mib is not None:
            moe_cache_mib = min(total_routed_mib, max(0.0, spec.moe_cache_mib))
        else:
            moe_cache_mib = min(total_routed_mib, headroom_for_cache)
        cache_frac = _clamp(moe_cache_mib / max(1.0, total_routed_mib), 0.0, 1.0)
        base_hit = (cache_frac ** spec.mrc_gamma) if cache_frac > 0.0 else 0.0
        dilution = 1.0 / (1.0 + 0.18 * float(max(0, slots - 1)))
        hit_rate = _clamp(base_hit * dilution, 0.0, 1.0)
        hit_src = "MRC_ZIPF_DILUTED" if slots > 1 else "MRC_ZIPF"
    else:
        moe_cache_mib = 0.0
        hit_rate = 0.0
        hit_src = "CPU_ONLY"

    embed_on_gpu = (not is_cpu_only) and ngl_eff > 0 and (
        is_uma or ngl_eff == spec.n_layers or (fixed_gpu_mib <= vram_budget_mib)
    )

    per_layer_cache = (moe_cache_mib / float(ngl_eff)) if (hybrid_moe and ngl_eff > 0) else 0.0
    layers_out: list[LayerPlacement] = []
    sum_gpu_layers_mib = 0.0
    sum_cpu_layers_mib = 0.0

    for i in range(spec.n_layers):
        kv_i = layer_kv_list[i]
        if i < ngl_eff and not is_cpu_only:
            if hybrid_moe:
                pl_str = "HYBRID_GPU_SHARED_CPU_MOE"
                gpu_i = layer_shared_mib + kv_i + per_layer_cache
                cpu_i = routed_mib
                cache_i = per_layer_cache
            else:
                pl_str = "UMA" if is_uma else "GPU"
                gpu_i = layer_shared_mib + routed_mib + kv_i
                cpu_i = 0.0
                cache_i = 0.0
        else:
            pl_str = "CPU"
            gpu_i = 0.0
            cpu_i = layer_shared_mib + routed_mib + kv_i
            cache_i = 0.0

        sum_gpu_layers_mib += gpu_i
        sum_cpu_layers_mib += cpu_i
        layers_out.append(
            LayerPlacement(
                layer_idx=i,
                layer_name=f"Block {i}",
                layer_kind=kinds[i],
                is_moe=spec.is_moe,
                placement=pl_str,
                shared_mib=round(layer_shared_mib, 3),
                routed_expert_mib=round(routed_mib, 3),
                kv_cache_mib=round(kv_i, 3),
                moe_cache_mib=round(cache_i, 3),
                gpu_mib=round(gpu_i, 3),
                cpu_mib=round(cpu_i, 3),
            )
        )

    if is_cpu_only:
        total_vram_used = 0.0
        total_ram_used = sum_cpu_layers_mib + embed_lm_mib + spec.vision_projector_mib + draft_mib + overhead
    else:
        total_vram_used = (
            sum_gpu_layers_mib
            + (embed_lm_mib if embed_on_gpu else 0.0)
            + spec.vision_projector_mib
            + draft_mib
            + overhead
        )
        if is_uma:
            total_ram_used = total_vram_used + sum_cpu_layers_mib
        else:
            total_ram_used = sum_cpu_layers_mib + (0.0 if embed_on_gpu else embed_lm_mib) + overhead * 0.5

    vram_overflow = max(0.0, total_vram_used - vram_budget_mib) if not is_cpu_only else 0.0
    vram_util_pct = (100.0 * total_vram_used / vram_budget_mib) if vram_budget_mib > 0.0 else 0.0
    ram_util_pct = (100.0 * total_ram_used / ram_budget_mib) if ram_budget_mib > 0.0 else 0.0

    free_vram_mib = vram_budget_mib - total_vram_used
    graph_cliff_active = (
        (not is_cpu_only)
        and (not is_uma)
        and ngl_eff > 0
        and rf.graph_vram_floor_mib > 0.0
        and free_vram_mib < rf.graph_vram_floor_mib
    )

    if total_ram_used > ram_budget_mib:
        swap_risk = "OOM"
        swap_risk_reason = f"Host RAM required ({total_ram_used:.0f} MiB) exceeds usable RAM ({ram_budget_mib:.0f} MiB)."
    elif vram_overflow > 0.0 and not is_uma:
        if total_ram_used + vram_overflow > ram_budget_mib * 0.92:
            swap_risk = "OOM"
            swap_risk_reason = f"VRAM overflow (+{vram_overflow:.0f} MiB) pushes host RAM into swap/OOM."
        else:
            swap_risk = "HIGH"
            swap_risk_reason = f"VRAM budget exceeded by {vram_overflow:.0f} MiB (driver spill / OOM risk)."
    elif ram_util_pct >= 88.0:
        swap_risk = "HIGH"
        swap_risk_reason = f"Host RAM utilization {ram_util_pct:.1f}% leaves < 12% page-cache headroom."
    elif ram_util_pct >= 72.0 or (not is_cpu_only and vram_util_pct >= 96.0):
        swap_risk = "LOW"
        swap_risk_reason = f"Tight memory headroom (VRAM {vram_util_pct:.1f}%, RAM {ram_util_pct:.1f}%)."
    else:
        swap_risk = "NONE"
        swap_risk_reason = "Clean VRAM and host RAM margin (VmSwap = 0 risk)."

    if swap_risk == "OOM":
        placement_mode = "OOM"
    elif is_cpu_only or ngl_eff == 0:
        placement_mode = "CPU_ONLY"
    elif hybrid_moe:
        placement_mode = "HYBRID_MOE_CACHE"
    elif ngl_eff == spec.n_layers:
        placement_mode = "FULL_UMA" if is_uma else "FULL_GPU"
    else:
        placement_mode = "PARTIAL_OFFLOAD"

    return MemoryMap(
        model_name=spec.name,
        context_len=spec.context_len,
        n_slots=slots,
        n_layers=spec.n_layers,
        ngl_effective=ngl_eff,
        placement_mode=placement_mode,
        embed_lm_head_mib=round(embed_lm_mib, 2),
        embed_lm_head_on_gpu=embed_on_gpu,
        shared_weights_total_mib=round(total_shared_mib, 2),
        routed_experts_total_mib=round(total_routed_mib, 2),
        total_weights_mib=round(total_weights_mib, 2),
        kv_cache_total_mib=round(total_kv_mib, 2),
        moe_cache_mib=round(moe_cache_mib, 2),
        moe_cache_hit_rate=round(hit_rate, 4),
        moe_hit_rate_source=hit_src,
        runtime_overhead_mib=round(overhead, 2),
        draft_weight_mib=round(draft_mib, 2),
        vision_projector_mib=round(spec.vision_projector_mib, 2),
        total_vram_used_mib=round(total_vram_used, 2),
        total_ram_used_mib=round(total_ram_used, 2),
        vram_budget_mib=round(vram_budget_mib, 2),
        ram_budget_mib=round(ram_budget_mib, 2),
        vram_utilization_pct=round(vram_util_pct, 2),
        ram_utilization_pct=round(ram_util_pct, 2),
        vram_overflow_mib=round(vram_overflow, 2),
        graph_cliff_active=graph_cliff_active,
        swap_risk=swap_risk,
        swap_risk_reason=swap_risk_reason,
        layers=tuple(layers_out),
    )


# ==============================================================================
# Stage 4: Kernel Reality (Coalescing + Quant ALU Tax + L2/L3 Cache Hierarchy)
# ==============================================================================


@dataclass(frozen=True)
class KernelEfficiency:
    """Stage 4 realized bandwidth efficiency (eta) and dequant/cache factors per op class."""

    gpu_dense_eta: float = 0.80
    gpu_kv_eta: float = 0.72
    cpu_moe_eta: float = 0.72
    pcie_eta: float = 0.82
    quant_alu_eta: float = 0.90
    gpu_moe_eta: float = 0.68
    ssm_eta: float = 0.78
    cache_l2_eta: float = 1.0
    cache_l3_eta: float = 1.0
    kernel_regime: str = "mmvq"
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json_obj(self)


def _compute_cache_hierarchy_etas(
    roofs: SiliconRoofs,
    spec: ModelSpec,
    batch_total: int,
) -> tuple[float, float]:
    """Model GPU L2 Cache and CPU L3 Cache working-set spill penalties in (0.65, 1.0]."""
    kv_slice_b = (
        float(spec.context_len)
        * float(spec.kv_lora_rank + spec.qk_rope_head_dim if spec.is_mla else 2 * spec.n_head_kv * spec.head_dim)
        * spec.kv_quant_bytes
        * 0.15
    )
    gpu_ws_mib = (float(batch_total) * float(spec.n_embd * 4 + spec.n_ff) * 4.0 + kv_slice_b) / _MIB
    if roofs.gpu_l2_mib > 0.0 and gpu_ws_mib > roofs.gpu_l2_mib:
        spill_ratio = gpu_ws_mib / roofs.gpu_l2_mib - 1.0
        cache_l2_eta = max(0.74, 1.0 / (1.0 + 0.09 * math.log1p(spill_ratio)))
    else:
        cache_l2_eta = 1.0

    cpu_ws_mib = (
        float(batch_total * max(1, spec.n_expert_used)) * float(spec.n_embd + 3 * spec.n_ff) * 4.0 * 4.0
    ) / _MIB
    if roofs.cpu_l3_mib > 0.0 and cpu_ws_mib > roofs.cpu_l3_mib:
        spill_ratio_c = cpu_ws_mib / roofs.cpu_l3_mib - 1.0
        cache_l3_eta = max(0.72, 1.0 / (1.0 + 0.11 * math.log1p(spill_ratio_c)))
    else:
        cache_l3_eta = 1.0

    return round(cache_l2_eta, 4), round(cache_l3_eta, 4)


def default_kernel_efficiency(
    roofs: SiliconRoofs,
    model_spec: ModelSpec | Mapping[str, Any] | Any,
    *,
    kernel_efficiency: KernelEfficiency | Mapping[str, float] | None = None,
    batch_size: int = 1,
) -> KernelEfficiency:
    """Resolve Stage 4 KernelEfficiency from Tier-B eta anchors, quant ALU tax, L2/L3 Cache, and overrides."""
    if isinstance(kernel_efficiency, KernelEfficiency):
        return kernel_efficiency

    spec = normalize_model_spec(model_spec)
    q_key = _normalize_quant_key(spec.quant_name)
    b = max(1, int(batch_size))

    quant_alu_eta = QUANT_ALU_ETA_DEFAULTS.get(q_key, 0.86)
    base_mem_eta = _BASE_MEM_COALESCE_ETA.get(q_key, 0.82)
    gpu_dense_eta = base_mem_eta * quant_alu_eta
    regime = f"mmvq_{q_key.lower()}"

    if roofs.eta_anchors and q_key in roofs.eta_anchors:
        b_map = roofs.eta_anchors[q_key]
        if str(b) in b_map:
            gpu_dense_eta = b_map[str(b)]
            regime = f"tier_b_{q_key.lower()}_b{b}"
        elif "1" in b_map:
            gpu_dense_eta = b_map["1"]
            regime = f"tier_b_{q_key.lower()}_b1"
    else:
        arch_low = roofs.arch.lower()
        is_high_alu = any(tag in arch_low for tag in ("apple", "metal", "sm_86", "sm_80", "sm_89", "sm_120", "gfx"))
        if is_high_alu:
            alu_scale = 1.0 if quant_alu_eta >= 0.82 else (quant_alu_eta / 0.84)
            if "apple" in arch_low or "metal" in arch_low:
                gpu_dense_eta = (0.86 if b <= 4 else 0.79) * alu_scale
                regime = "mlx_metal"
            elif "gfx" in arch_low or "rdna" in arch_low:
                gpu_dense_eta = (0.82 if b <= 4 else 0.74) * alu_scale
                regime = "uma_rdna"
            else:
                gpu_dense_eta = (0.87 if b <= 4 else 0.82) * alu_scale
                if q_key in ("FP16", "F16", "BF16", "AWQ", "GPTQ4"):
                    regime = "marlin_fp16"
        elif "sm_61" in arch_low and b >= 2:
            if q_key == "Q4_0" and b <= 4:
                gpu_dense_eta = 0.785
                regime = "mmvq_q4_0"
            elif q_key == "Q8_0":
                gpu_dense_eta = 0.63 if b <= 8 else 0.54
                regime = "mmq_j8"
            elif spec.is_moe and b <= 4:
                gpu_dense_eta = 0.76 * quant_alu_eta
                regime = f"mmq_m6_{q_key.lower()}"
            else:
                gpu_dense_eta = 0.489
                regime = "mmq_j8"

    if roofs.topology == "cpu_only":
        regime = "cpu_only"

    cache_l2_eta, cache_l3_eta = _compute_cache_hierarchy_etas(roofs, spec, b)

    gpu_kv_eta = 0.74 if roofs.is_unified_memory else (0.72 if "sm_61" not in roofs.arch.lower() else 0.70)
    cpu_moe_eta = (0.76 if roofs.is_unified_memory else 0.74) * (0.92 + 0.08 * quant_alu_eta) * cache_l3_eta
    pcie_eta = 0.0 if roofs.is_unified_memory else 0.82
    gpu_moe_eta = (0.74 if b == 1 else max(0.58, 0.74 - 0.02 * (b - 1))) * quant_alu_eta
    ssm_eta = 0.80
    notes = _KERNEL_REGIME_NOTES.get(regime, "Stage 4 realized BW efficiency with dequant ALU and L2/L3 Cache factors")

    if isinstance(kernel_efficiency, Mapping):
        if "quant_alu_eta" in kernel_efficiency:
            quant_alu_eta = _clamp(_finite_float(kernel_efficiency.get("quant_alu_eta"), quant_alu_eta), 0.1, 1.0)
        if "gpu_dense_eta" in kernel_efficiency:
            gpu_dense_eta = _clamp(_finite_float(kernel_efficiency.get("gpu_dense_eta"), gpu_dense_eta), 0.05, 1.0)
        gpu_kv_eta = _clamp(_finite_float(kernel_efficiency.get("gpu_kv_eta"), gpu_kv_eta), 0.05, 1.0)
        cpu_moe_eta = _clamp(_finite_float(kernel_efficiency.get("cpu_moe_eta"), cpu_moe_eta), 0.05, 1.0)
        pcie_eta = (
            0.0
            if roofs.is_unified_memory
            else _clamp(_finite_float(kernel_efficiency.get("pcie_eta"), pcie_eta), 0.05, 1.0)
        )
        gpu_moe_eta = _clamp(_finite_float(kernel_efficiency.get("gpu_moe_eta"), gpu_moe_eta), 0.05, 1.0)
        ssm_eta = _clamp(_finite_float(kernel_efficiency.get("ssm_eta"), ssm_eta), 0.05, 1.0)
        if kernel_efficiency.get("kernel_regime"):
            regime = _ascii_safe(kernel_efficiency.get("kernel_regime"))
        if kernel_efficiency.get("notes"):
            notes = _ascii_safe(kernel_efficiency.get("notes"))

    return KernelEfficiency(
        gpu_dense_eta=round(_clamp(gpu_dense_eta * cache_l2_eta, 0.05, 1.0), 4),
        gpu_kv_eta=round(_clamp(gpu_kv_eta * cache_l2_eta, 0.05, 1.0), 4),
        cpu_moe_eta=round(_clamp(cpu_moe_eta, 0.05, 1.0), 4),
        pcie_eta=round(pcie_eta, 4),
        quant_alu_eta=round(quant_alu_eta, 4),
        gpu_moe_eta=round(_clamp(gpu_moe_eta, 0.05, 1.0), 4),
        ssm_eta=round(ssm_eta, 4),
        cache_l2_eta=cache_l2_eta,
        cache_l3_eta=cache_l3_eta,
        kernel_regime=regime,
        notes=notes,
    )


# ==============================================================================
# Stage 3 + Stage 4 + Stage 5: Workload, Kernel Tax, DAG Overlap & 2D Prefill
# ==============================================================================


@dataclass(frozen=True)
class LayerCost:
    """Per-block latency breakdown in ms for one forward/verify step (Block 0..N-1)."""

    layer_idx: int
    layer_name: str
    layer_kind: str
    placement: str
    attn_kv_gpu_ms: float
    kv_read_ms: float
    ssm_state_ms: float
    dense_ffn_gpu_ms: float
    moe_gpu_ms: float
    moe_cpu_read_ms: float
    cpu_dense_ms: float
    pcie_staging_ms: float
    launch_overhead_ms: float
    layer_total_ms: float

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json_obj(self)


@dataclass(frozen=True)
class TokenLatencyBreakdown:
    """Stages 3-5 per-token traffic (MB/tok), ideal vs real ms, kernel tax, DAG overlap, and speculation."""

    model_name: str
    context_len: int
    n_slots: int
    batch_size: int
    attn_kv_gpu_ms: float
    ssm_state_ms: float
    dense_ffn_gpu_ms: float
    moe_gpu_ms: float
    moe_cpu_read_ms: float
    pcie_staging_ms: float
    embed_lm_head_ms: float
    launch_overhead_ms: float
    spec_overhead_ms: float
    spec_effective_multiplier: float
    cpu_dense_ms: float = 0.0
    kv_read_ms: float = 0.0
    weight_read_ms: float = 0.0
    bandwidth_lost_ms: float = 0.0
    cache_thrash_penalty_ms: float = 0.0
    e_unique_experts: float = 0.0
    overlap_efficiency: float = 0.0
    serial_sum_ms: float = 0.0
    overlap_saved_ms: float = 0.0
    critical_path_ms: float = 0.0
    step_ms: float = 0.0
    tokens_per_step: float = 1.0
    total_ms: float = 0.0
    predicted_tok_s: float = 0.0
    per_slot_tok_s: float = 0.0
    draft_k: int = 0
    expected_accepted: float = 0.0
    # Stage 3 traffic (decimal MB/tok so MB/tok / GB/s == ms/tok) and ideal bus roof
    attn_kv_gpu_mb_per_tok: float = 0.0
    ssm_state_mb_per_tok: float = 0.0
    dense_ffn_gpu_mb_per_tok: float = 0.0
    moe_gpu_mb_per_tok: float = 0.0
    moe_cpu_mb_per_tok: float = 0.0
    cpu_dense_mb_per_tok: float = 0.0
    pcie_mb_per_tok: float = 0.0
    embed_lm_head_mb_per_tok: float = 0.0
    total_mb_per_tok: float = 0.0
    ideal_roofline_ms: float = 0.0
    kernel_tax_ms: float = 0.0
    attn_kv_ideal_ms: float = 0.0
    ssm_ideal_ms: float = 0.0
    dense_ffn_ideal_ms: float = 0.0
    moe_gpu_ideal_ms: float = 0.0
    moe_cpu_ideal_ms: float = 0.0
    cpu_dense_ideal_ms: float = 0.0
    pcie_ideal_ms: float = 0.0
    embed_lm_ideal_ms: float = 0.0
    layers: tuple[LayerCost, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json_obj(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, allow_nan=False)


@dataclass(frozen=True)
class PrefillBreakdown:
    """2D-Roofline Prefill TTFT model (Memory BW vs Compute FLOPS Ridge + O(L^2) vs O(L) SSM)."""

    model_name: str
    prompt_len: int
    n_slots: int
    total_bytes_mib: float
    total_flops_g: float
    arithmetic_intensity: float
    ridge_point_flop_per_byte: float
    regime: str
    weight_scan_ms: float
    attn_quadratic_ms: float
    ssm_linear_ms: float
    compute_bound_ms: float
    memory_bound_ms: float
    launch_and_pcie_ms: float
    total_ttft_ms: float
    prefill_tok_s: float

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json_obj(self)


def _expected_spec_accepted(draft_k: int, draft_alpha: float, explicit_accepted: float | None) -> float:
    if draft_k <= 0:
        return 0.0
    if explicit_accepted is not None:
        return _clamp(explicit_accepted, 0.0, float(draft_k))
    a = _clamp(draft_alpha, 0.0, 0.99)
    if a <= 0.0:
        return 0.0
    if a >= 0.99:
        return float(draft_k) * a
    return a * (1.0 - (a ** float(draft_k))) / (1.0 - a)


def compute_token_latency(
    model_spec: ModelSpec | Mapping[str, Any] | Any,
    roofs: SiliconRoofs | str | Path | Mapping[str, Any] | None = None,
    memory_map: MemoryMap | None = None,
    *,
    kernel_efficiency: KernelEfficiency | Mapping[str, float] | None = None,
    n_slots: int | None = None,
    overlap_efficiency: float | None = None,
    draft_k: int | None = None,
    draft_alpha: float | None = None,
    expected_accepted: float | None = None,
    draft_cost_ms: float | None = None,
    measured_moe_hit_rate: float | None = None,
    measured_e_unique: float | None = None,
    use_cuda_graph: bool = True,
) -> TokenLatencyBreakdown:
    """Compute Stage 3-5 per-block and per-token traffic, ideal roof, kernel tax, DAG overlap, and speculation."""
    spec = normalize_model_spec(model_spec)
    rf = load_silicon_roofs(roofs)
    slots = max(1, int(n_slots if n_slots is not None else spec.n_slots))
    mmap = (
        memory_map
        if memory_map is not None
        else compute_memory_map(spec, rf, n_slots=slots, measured_moe_hit_rate=measured_moe_hit_rate)
    )

    eff_k = spec.draft_k if draft_k is None else max(0, int(draft_k))
    eff_alpha = spec.draft_alpha if draft_alpha is None else _clamp(float(draft_alpha), 0.0, 0.99)
    eff_exp_in = spec.expected_accepted if expected_accepted is None else expected_accepted
    eff_draft_cost = spec.draft_cost_ms if draft_cost_ms is None else draft_cost_ms

    batch_per_slot = 1 + eff_k
    batch_total = slots * batch_per_slot
    keff = default_kernel_efficiency(rf, spec, kernel_efficiency=kernel_efficiency, batch_size=batch_total)

    gpu_active = mmap.ngl_effective > 0 and rf.vram_gbps > 0.0
    cpu_active = (mmap.ngl_effective < spec.n_layers) or (
        mmap.placement_mode in ("HYBRID_MOE_CACHE", "CPU_ONLY")
    )
    uma_scale = (1.0 / (1.0 + rf.uma_pool_alpha)) if (rf.is_unified_memory and gpu_active and cpu_active) else 1.0

    bw_gpu_raw = max(0.5, rf.vram_gbps * uma_scale) if gpu_active else max(0.5, rf.ram_gbps)
    rw_base = rf.vram_rw_gbps if (rf.vram_rw_gbps is not None and rf.vram_rw_gbps > 0.0) else (rf.vram_gbps * 0.92)
    bw_gpu_rw_raw = max(0.5, rw_base * uma_scale) if gpu_active else max(0.5, rf.ram_gbps)
    bw_cpu_raw = max(0.5, rf.ram_gbps * uma_scale)

    bw_gpu_dense = bw_gpu_raw * keff.gpu_dense_eta
    bw_gpu_kv = bw_gpu_raw * keff.gpu_kv_eta
    bw_gpu_moe = bw_gpu_raw * keff.gpu_moe_eta
    bw_gpu_ssm = bw_gpu_raw * keff.ssm_eta
    bw_gpu_ssm_rw = bw_gpu_rw_raw * keff.ssm_eta
    bw_cpu_eff = bw_cpu_raw * keff.cpu_moe_eta

    embed_lm_mib, attn_mib, shared_ffn_mib, routed_mib = _estimate_weight_components_mib(spec)

    if spec.is_moe and spec.n_expert > 0 and spec.n_expert_used > 0:
        e_unique_b = compute_expected_unique_experts(
            batch_total,
            spec.n_expert,
            spec.n_expert_used,
            zipf_alpha=spec.zipf_alpha,
            measured_e_unique=measured_e_unique,
        )
        active_exp_frac = min(1.0, e_unique_b / float(spec.n_expert))
        e_unique_b1 = float(spec.n_expert_used)
        active_exp_frac_b1 = min(1.0, e_unique_b1 / float(spec.n_expert))
    else:
        e_unique_b = 0.0
        active_exp_frac = 0.0
        active_exp_frac_b1 = 0.0

    graph_active = use_cuda_graph and gpu_active and (not mmap.graph_cliff_active) and rf.topology != "cpu_only"
    eff_launch_us = (rf.launch_floor_us * 0.22) if graph_active else rf.launch_floor_us

    if overlap_efficiency is not None:
        ovl_eff = _clamp(float(overlap_efficiency), 0.0, 1.0)
    elif mmap.placement_mode == "HYBRID_MOE_CACHE":
        ovl_eff = 0.55
    else:
        ovl_eff = 0.0

    def _evaluate_step(exp_frac: float, b_tot: int) -> dict[str, Any]:
        tot_attn_kv_gpu = 0.0
        tot_kv_read = 0.0
        tot_ssm = 0.0
        tot_dense_gpu = 0.0
        tot_moe_gpu = 0.0
        tot_moe_cpu = 0.0
        tot_cpu_dense = 0.0
        tot_pcie = 0.0
        tot_launch = 0.0
        tot_weight_read = 0.0
        tot_no_cache_spill_ms = 0.0

        # Ideal ms & exact bytes moved per component
        ideal_attn_kv = 0.0
        ideal_ssm = 0.0
        ideal_dense_gpu = 0.0
        ideal_moe_gpu = 0.0
        ideal_moe_cpu = 0.0
        ideal_cpu_dense = 0.0
        ideal_pcie = 0.0

        bytes_attn_kv_gpu = 0.0
        bytes_ssm = 0.0
        bytes_dense_gpu = 0.0
        bytes_moe_gpu = 0.0
        bytes_moe_cpu = 0.0
        bytes_cpu_dense = 0.0
        bytes_pcie = 0.0

        layer_costs: list[LayerCost] = []
        kv_verify_factor = 1.0 + 0.03 * float(max(0, batch_per_slot - 1))

        for lp in mmap.layers:
            is_gpu_layer = lp.placement != "CPU" and gpu_active
            pass_mult = float(_layer_pass_multiplier(spec, lp.layer_idx))
            kv_bytes = lp.kv_cache_mib * _MIB * kv_verify_factor
            attn_bytes = attn_mib * _MIB * pass_mult
            shared_bytes = shared_ffn_mib * _MIB * pass_mult
            active_routed_bytes = (lp.routed_expert_mib * _MIB) * exp_frac * pass_mult

            l_attn_kv_gpu = 0.0
            l_kv_read = 0.0
            l_ssm = 0.0
            l_dense_gpu = 0.0
            l_moe_gpu = 0.0
            l_moe_cpu = 0.0
            l_cpu_dense = 0.0
            l_pcie = 0.0

            if is_gpu_layer:
                if lp.layer_kind == "ssm":
                    ssm_state_bytes = float(spec.n_embd) * 64.0 * 4.0 * float(b_tot) * pass_mult
                    l_ssm = (((attn_bytes / 1e9) / bw_gpu_ssm) + ((ssm_state_bytes / 1e9) / bw_gpu_ssm_rw)) * 1e3
                    ideal_ssm += (((attn_bytes / 1e9) / bw_gpu_raw) + ((ssm_state_bytes / 1e9) / bw_gpu_rw_raw)) * 1e3
                    bytes_ssm += attn_bytes + ssm_state_bytes
                    tot_no_cache_spill_ms += l_ssm
                    tot_weight_read += ((attn_bytes / 1e9) / bw_gpu_ssm) * 1e3
                else:
                    l_attn_proj = ((attn_bytes / 1e9) / bw_gpu_dense) * 1e3
                    l_kv_read = ((kv_bytes / 1e9) / bw_gpu_kv) * 1e3
                    l_attn_kv_gpu = l_attn_proj + l_kv_read
                    ideal_attn_kv += ((attn_bytes + kv_bytes) / 1e9) / bw_gpu_raw * 1e3
                    bytes_attn_kv_gpu += attn_bytes + kv_bytes
                    tot_no_cache_spill_ms += l_attn_kv_gpu * keff.cache_l2_eta
                    tot_weight_read += l_attn_proj

                l_dense_gpu = ((shared_bytes / 1e9) / bw_gpu_dense) * 1e3
                ideal_dense_gpu += ((shared_bytes / 1e9) / bw_gpu_raw) * 1e3
                bytes_dense_gpu += shared_bytes
                tot_no_cache_spill_ms += l_dense_gpu * keff.cache_l2_eta
                tot_weight_read += l_dense_gpu

                if spec.is_moe and active_routed_bytes > 0.0:
                    if lp.placement == "HYBRID_GPU_SHARED_CPU_MOE":
                        hit_b = active_routed_bytes * mmap.moe_cache_hit_rate
                        miss_b = active_routed_bytes * (1.0 - mmap.moe_cache_hit_rate)
                        l_moe_gpu = ((hit_b / 1e9) / bw_gpu_moe) * 1e3
                        l_moe_cpu = ((miss_b / 1e9) / bw_cpu_eff) * 1e3
                        ideal_moe_gpu += ((hit_b / 1e9) / bw_gpu_raw) * 1e3
                        ideal_moe_cpu += ((miss_b / 1e9) / bw_cpu_raw) * 1e3
                        bytes_moe_gpu += hit_b
                        bytes_moe_cpu += miss_b
                        tot_no_cache_spill_ms += l_moe_gpu + l_moe_cpu * keff.cache_l3_eta
                        tot_weight_read += l_moe_gpu + l_moe_cpu

                        if not rf.is_unified_memory and rf.pcie_h2d_gbps > 0.0 and rf.pcie_d2h_gbps > 0.0:
                            act_bytes = float(b_tot) * float(spec.n_embd) * 4.0
                            pcie_d2h_eff = max(0.5, rf.pcie_d2h_gbps * max(0.1, keff.pcie_eta))
                            pcie_h2d_eff = max(0.5, rf.pcie_h2d_gbps * max(0.1, keff.pcie_eta))
                            xfer_ms = ((act_bytes / 1e9) / pcie_d2h_eff + (act_bytes / 1e9) / pcie_h2d_eff) * 1e3
                            lat_ms = (2.0 * rf.pcie_alpha_us) / 1e3
                            l_pcie = xfer_ms + lat_ms
                            ideal_pcie += ((act_bytes / 1e9) / rf.pcie_d2h_gbps + (act_bytes / 1e9) / rf.pcie_h2d_gbps) * 1e3 + lat_ms
                            bytes_pcie += 2.0 * act_bytes
                            tot_no_cache_spill_ms += l_pcie
                    else:
                        l_moe_gpu = ((active_routed_bytes / 1e9) / bw_gpu_moe) * 1e3
                        ideal_moe_gpu += ((active_routed_bytes / 1e9) / bw_gpu_raw) * 1e3
                        bytes_moe_gpu += active_routed_bytes
                        tot_no_cache_spill_ms += l_moe_gpu
                        tot_weight_read += l_moe_gpu

                n_ops = int((14 if spec.is_moe else 10) * pass_mult)
                l_launch = (float(n_ops) * eff_launch_us) / 1e3
            else:
                l_kv_read = ((kv_bytes / 1e9) / bw_cpu_eff) * 1e3
                l_cpu_dense = (((attn_bytes + shared_bytes) / 1e9) / bw_cpu_eff) * 1e3 + l_kv_read
                ideal_cpu_dense += (((attn_bytes + shared_bytes + kv_bytes) / 1e9) / bw_cpu_raw) * 1e3
                bytes_cpu_dense += attn_bytes + shared_bytes + kv_bytes
                tot_no_cache_spill_ms += l_cpu_dense * keff.cache_l3_eta
                tot_weight_read += (((attn_bytes + shared_bytes) / 1e9) / bw_cpu_eff) * 1e3
                if spec.is_moe and active_routed_bytes > 0.0:
                    l_moe_cpu = ((active_routed_bytes / 1e9) / bw_cpu_eff) * 1e3
                    ideal_moe_cpu += ((active_routed_bytes / 1e9) / bw_cpu_raw) * 1e3
                    bytes_moe_cpu += active_routed_bytes
                    tot_no_cache_spill_ms += l_moe_cpu * keff.cache_l3_eta
                    tot_weight_read += l_moe_cpu
                l_launch = (0.045 if (spec.is_moe and active_routed_bytes > 0.0) else 0.020) * pass_mult

                if gpu_active and not rf.is_unified_memory and rf.pcie_h2d_gbps > 0.0 and lp.layer_idx == mmap.ngl_effective:
                    act_bytes = float(b_tot) * float(spec.n_embd) * 4.0
                    pcie_d2h_eff = max(0.5, rf.pcie_d2h_gbps * max(0.1, keff.pcie_eta))
                    pcie_h2d_eff = max(0.5, rf.pcie_h2d_gbps * max(0.1, keff.pcie_eta))
                    l_pcie = (((act_bytes / 1e9) / pcie_d2h_eff) + ((act_bytes / 1e9) / pcie_h2d_eff)) * 1e3 + (
                        2.0 * rf.pcie_alpha_us / 1e3
                    )
                    ideal_pcie += ((act_bytes / 1e9) / rf.pcie_d2h_gbps + (act_bytes / 1e9) / rf.pcie_h2d_gbps) * 1e3 + (
                        2.0 * rf.pcie_alpha_us / 1e3
                    )
                    bytes_pcie += 2.0 * act_bytes
                    tot_no_cache_spill_ms += l_pcie

            l_tot = l_attn_kv_gpu + l_ssm + l_dense_gpu + l_moe_gpu + l_moe_cpu + l_cpu_dense + l_pcie + l_launch
            tot_attn_kv_gpu += l_attn_kv_gpu
            tot_kv_read += l_kv_read
            tot_ssm += l_ssm
            tot_dense_gpu += l_dense_gpu
            tot_moe_gpu += l_moe_gpu
            tot_moe_cpu += l_moe_cpu
            tot_cpu_dense += l_cpu_dense
            tot_pcie += l_pcie
            tot_launch += l_launch

            layer_costs.append(
                LayerCost(
                    layer_idx=lp.layer_idx,
                    layer_name=lp.layer_name,
                    layer_kind=lp.layer_kind,
                    placement=lp.placement,
                    attn_kv_gpu_ms=round(l_attn_kv_gpu, 5),
                    kv_read_ms=round(l_kv_read, 5),
                    ssm_state_ms=round(l_ssm, 5),
                    dense_ffn_gpu_ms=round(l_dense_gpu, 5),
                    moe_gpu_ms=round(l_moe_gpu, 5),
                    moe_cpu_read_ms=round(l_moe_cpu, 5),
                    cpu_dense_ms=round(l_cpu_dense, 5),
                    pcie_staging_ms=round(l_pcie, 5),
                    launch_overhead_ms=round(l_launch, 5),
                    layer_total_ms=round(l_tot, 5),
                )
            )

        if spec.lm_head_mib_override is not None and spec.lm_head_mib_override > 0.0:
            lm_head_bytes = spec.lm_head_mib_override * _MIB
        else:
            lm_head_bytes = (embed_lm_mib / (1.0 if spec.tied_embeddings else 2.0)) * _MIB
        if mmap.embed_lm_head_on_gpu and gpu_active:
            embed_lm_ms = ((lm_head_bytes / 1e9) / bw_gpu_dense) * 1e3
            ideal_embed_lm = ((lm_head_bytes / 1e9) / bw_gpu_raw) * 1e3
            tot_no_cache_spill_ms += embed_lm_ms * keff.cache_l2_eta
        else:
            embed_lm_ms = ((lm_head_bytes / 1e9) / bw_cpu_eff) * 1e3
            ideal_embed_lm = ((lm_head_bytes / 1e9) / bw_cpu_raw) * 1e3
            tot_no_cache_spill_ms += embed_lm_ms * keff.cache_l3_eta
        tot_weight_read += embed_lm_ms

        pcie_final = 0.0 if rf.is_unified_memory else tot_pcie
        ideal_pcie_final = 0.0 if rf.is_unified_memory else ideal_pcie
        bytes_pcie_final = 0.0 if rf.is_unified_memory else bytes_pcie

        tot_ideal_bw_ms = (
            ideal_attn_kv + ideal_ssm + ideal_dense_gpu + ideal_moe_gpu + ideal_moe_cpu + ideal_cpu_dense + ideal_pcie_final + ideal_embed_lm
        )
        serial_ms = (
            tot_attn_kv_gpu
            + tot_ssm
            + tot_dense_gpu
            + tot_moe_gpu
            + tot_moe_cpu
            + tot_cpu_dense
            + pcie_final
            + embed_lm_ms
            + tot_launch
        )
        gpu_ovl_pool = tot_dense_gpu + tot_moe_gpu
        cpu_ovl_pool = tot_moe_cpu + tot_cpu_dense
        overlap_saved = ovl_eff * min(gpu_ovl_pool + pcie_final, cpu_ovl_pool)
        overlap_saved = min(overlap_saved, max(0.0, serial_ms * 0.45))
        crit_ms = max(0.01, serial_ms - overlap_saved)

        bw_active = tot_attn_kv_gpu + tot_ssm + tot_dense_gpu + tot_moe_gpu + tot_moe_cpu + tot_cpu_dense + pcie_final + embed_lm_ms
        bw_lost = max(0.0, bw_active - tot_ideal_bw_ms)
        cache_penalty = max(0.0, bw_active - tot_no_cache_spill_ms)

        return {
            "attn_kv_gpu_ms": tot_attn_kv_gpu,
            "kv_read_ms": tot_kv_read,
            "ssm_state_ms": tot_ssm,
            "dense_ffn_gpu_ms": tot_dense_gpu,
            "moe_gpu_ms": tot_moe_gpu,
            "moe_cpu_read_ms": tot_moe_cpu,
            "cpu_dense_ms": tot_cpu_dense,
            "pcie_staging_ms": pcie_final,
            "embed_lm_head_ms": embed_lm_ms,
            "launch_overhead_ms": tot_launch,
            "weight_read_ms": tot_weight_read,
            "bandwidth_lost_ms": bw_lost,
            "cache_thrash_penalty_ms": cache_penalty,
            "ideal_bw_ms": tot_ideal_bw_ms,
            "ideal_attn_kv": ideal_attn_kv,
            "ideal_ssm": ideal_ssm,
            "ideal_dense_gpu": ideal_dense_gpu,
            "ideal_moe_gpu": ideal_moe_gpu,
            "ideal_moe_cpu": ideal_moe_cpu,
            "ideal_cpu_dense": ideal_cpu_dense,
            "ideal_pcie": ideal_pcie_final,
            "ideal_embed_lm": ideal_embed_lm,
            "bytes_attn_kv_gpu": bytes_attn_kv_gpu,
            "bytes_ssm": bytes_ssm,
            "bytes_dense_gpu": bytes_dense_gpu,
            "bytes_moe_gpu": bytes_moe_gpu,
            "bytes_moe_cpu": bytes_moe_cpu,
            "bytes_cpu_dense": bytes_cpu_dense,
            "bytes_pcie": bytes_pcie_final,
            "bytes_embed_lm": lm_head_bytes,
            "serial_ms": serial_ms,
            "overlap_saved_ms": overlap_saved,
            "critical_ms": crit_ms,
            "layers": layer_costs,
        }

    step_verify = _evaluate_step(active_exp_frac, batch_total)

    if eff_k > 0:
        keff_b1 = default_kernel_efficiency(rf, spec, kernel_efficiency=kernel_efficiency, batch_size=slots)
        if keff_b1 == keff:
            step_b1_ms = _evaluate_step(active_exp_frac_b1, slots)["critical_ms"] / float(slots)
        else:
            b1_break = compute_token_latency(
                spec,
                rf,
                mmap,
                kernel_efficiency=keff_b1,
                n_slots=slots,
                overlap_efficiency=ovl_eff,
                draft_k=0,
                use_cuda_graph=use_cuda_graph,
            )
            step_b1_ms = b1_break.total_ms

        exp_acc = _expected_spec_accepted(eff_k, eff_alpha, eff_exp_in)
        tokens_per_slot_step = 1.0 + exp_acc
    else:
        exp_acc = 0.0
        tokens_per_slot_step = 1.0

    if eff_k > 0:
        if eff_draft_cost is not None:
            draft_step_ms = max(0.0, float(eff_draft_cost))
        elif spec.draft_weight_mib > 0.0 and gpu_active:
            draft_step_ms = ((spec.draft_weight_mib * _MIB / 1e9) / bw_gpu_dense) * 1e3 + (eff_k * 0.12 * slots)
        else:
            draft_step_ms = max(0.4, 0.45 * float(eff_k) + (0.04 * step_b1_ms))
    else:
        draft_step_ms = 0.0

    total_tokens_per_step = float(slots) * tokens_per_slot_step
    amort_div = total_tokens_per_step

    attn_kv_ms = step_verify["attn_kv_gpu_ms"] / amort_div
    ssm_ms = step_verify["ssm_state_ms"] / amort_div
    dense_ffn_ms = step_verify["dense_ffn_gpu_ms"] / amort_div
    moe_gpu_ms = step_verify["moe_gpu_ms"] / amort_div
    moe_cpu_ms = step_verify["moe_cpu_read_ms"] / amort_div
    cpu_dense_ms = step_verify["cpu_dense_ms"] / amort_div
    pcie_ms = step_verify["pcie_staging_ms"] / amort_div
    embed_ms = step_verify["embed_lm_head_ms"] / amort_div
    launch_ms = step_verify["launch_overhead_ms"] / amort_div
    spec_ms = draft_step_ms / amort_div
    kv_read_ms = step_verify["kv_read_ms"] / amort_div
    weight_read_ms = step_verify["weight_read_ms"] / amort_div
    bw_lost_ms = step_verify["bandwidth_lost_ms"] / amort_div
    cache_pen_ms = step_verify["cache_thrash_penalty_ms"] / amort_div
    ideal_ms = step_verify["ideal_bw_ms"] / amort_div
    kernel_tax_ms = bw_lost_ms + launch_ms

    # Decimal MB/tok (1e6 bytes) so MB/tok / GB/s == ms/tok directly
    mb_div = 1e6 * amort_div
    attn_kv_mb = step_verify["bytes_attn_kv_gpu"] / mb_div
    ssm_mb = step_verify["bytes_ssm"] / mb_div
    dense_ffn_mb = step_verify["bytes_dense_gpu"] / mb_div
    moe_gpu_mb = step_verify["bytes_moe_gpu"] / mb_div
    moe_cpu_mb = step_verify["bytes_moe_cpu"] / mb_div
    cpu_dense_mb = step_verify["bytes_cpu_dense"] / mb_div
    pcie_mb = step_verify["bytes_pcie"] / mb_div
    embed_mb = step_verify["bytes_embed_lm"] / mb_div
    tot_mb = attn_kv_mb + ssm_mb + dense_ffn_mb + moe_gpu_mb + moe_cpu_mb + cpu_dense_mb + pcie_mb + embed_mb

    serial_sum_ms = (step_verify["serial_ms"] + draft_step_ms) / amort_div
    overlap_saved_ms = step_verify["overlap_saved_ms"] / amort_div
    critical_path_ms = max(0.01, serial_sum_ms - overlap_saved_ms)
    step_total_ms = step_verify["critical_ms"] + draft_step_ms

    spec_mult = (step_b1_ms / max(1e-6, critical_path_ms)) if eff_k > 0 else 1.0
    agg_tok_s = 1000.0 / max(1e-6, critical_path_ms)
    per_slot_tok_s = agg_tok_s / float(slots)

    return TokenLatencyBreakdown(
        model_name=spec.name,
        context_len=spec.context_len,
        n_slots=slots,
        batch_size=batch_total,
        attn_kv_gpu_ms=round(attn_kv_ms, 4),
        ssm_state_ms=round(ssm_ms, 4),
        dense_ffn_gpu_ms=round(dense_ffn_ms, 4),
        moe_gpu_ms=round(moe_gpu_ms, 4),
        moe_cpu_read_ms=round(moe_cpu_ms, 4),
        pcie_staging_ms=round(pcie_ms, 4),
        embed_lm_head_ms=round(embed_ms, 4),
        launch_overhead_ms=round(launch_ms, 4),
        spec_overhead_ms=round(spec_ms, 4),
        spec_effective_multiplier=round(spec_mult, 4),
        cpu_dense_ms=round(cpu_dense_ms, 4),
        kv_read_ms=round(kv_read_ms, 4),
        weight_read_ms=round(weight_read_ms, 4),
        bandwidth_lost_ms=round(bw_lost_ms, 4),
        cache_thrash_penalty_ms=round(cache_pen_ms, 4),
        e_unique_experts=round(e_unique_b, 3),
        overlap_efficiency=round(ovl_eff, 4),
        serial_sum_ms=round(serial_sum_ms, 4),
        overlap_saved_ms=round(overlap_saved_ms, 4),
        critical_path_ms=round(critical_path_ms, 4),
        step_ms=round(step_total_ms, 4),
        tokens_per_step=round(total_tokens_per_step, 4),
        total_ms=round(critical_path_ms, 4),
        predicted_tok_s=round(agg_tok_s, 2),
        per_slot_tok_s=round(per_slot_tok_s, 2),
        draft_k=eff_k,
        expected_accepted=round(exp_acc, 4),
        attn_kv_gpu_mb_per_tok=round(attn_kv_mb, 2),
        ssm_state_mb_per_tok=round(ssm_mb, 2),
        dense_ffn_gpu_mb_per_tok=round(dense_ffn_mb, 2),
        moe_gpu_mb_per_tok=round(moe_gpu_mb, 2),
        moe_cpu_mb_per_tok=round(moe_cpu_mb, 2),
        cpu_dense_mb_per_tok=round(cpu_dense_mb, 2),
        pcie_mb_per_tok=round(pcie_mb, 2),
        embed_lm_head_mb_per_tok=round(embed_mb, 2),
        total_mb_per_tok=round(tot_mb, 2),
        ideal_roofline_ms=round(ideal_ms, 4),
        kernel_tax_ms=round(kernel_tax_ms, 4),
        attn_kv_ideal_ms=round(step_verify["ideal_attn_kv"] / amort_div, 4),
        ssm_ideal_ms=round(step_verify["ideal_ssm"] / amort_div, 4),
        dense_ffn_ideal_ms=round(step_verify["ideal_dense_gpu"] / amort_div, 4),
        moe_gpu_ideal_ms=round(step_verify["ideal_moe_gpu"] / amort_div, 4),
        moe_cpu_ideal_ms=round(step_verify["ideal_moe_cpu"] / amort_div, 4),
        cpu_dense_ideal_ms=round(step_verify["ideal_cpu_dense"] / amort_div, 4),
        pcie_ideal_ms=round(step_verify["ideal_pcie"] / amort_div, 4),
        embed_lm_ideal_ms=round(step_verify["ideal_embed_lm"] / amort_div, 4),
        layers=tuple(step_verify["layers"]),
    )


def compute_prefill_breakdown(
    spec: ModelSpec | Mapping[str, Any] | Any,
    roofs: SiliconRoofs | str | Path | Mapping[str, Any] | None = None,
    prompt_len: int = 512,
    *,
    memory_map: MemoryMap | None = None,
    kernel_efficiency: KernelEfficiency | Mapping[str, float] | None = None,
    n_slots: int | None = None,
) -> PrefillBreakdown:
    """2D-Roofline prefill TTFT model: FLOPS compute roof, ridge point, and O(L^2) attn vs O(L) SSM."""
    ms = normalize_model_spec(spec)
    rf = load_silicon_roofs(roofs)
    L = max(1, int(prompt_len))
    slots = max(1, int(n_slots if n_slots is not None else ms.n_slots))
    mmap = memory_map if memory_map is not None else compute_memory_map(ms, rf, n_slots=slots)
    keff = default_kernel_efficiency(rf, ms, kernel_efficiency=kernel_efficiency, batch_size=L * slots)

    embed_lm_mib, attn_mib, shared_ffn_mib, routed_mib = _estimate_weight_components_mib(ms)
    kinds = _layer_kind_schedule(ms)
    pass_mults = [float(_layer_pass_multiplier(ms, idx)) for idx in range(ms.n_layers)]
    n_global = sum(pass_mults[idx] for idx, k in enumerate(kinds) if k in ("attn", "mla_attn"))
    n_swa = sum(pass_mults[idx] for idx, k in enumerate(kinds) if k == "swa_attn")
    n_ssm = sum(pass_mults[idx] for idx, k in enumerate(kinds) if k == "ssm")

    if ms.is_moe and ms.n_expert > 0 and ms.n_expert_used > 0:
        e_prefill = compute_expected_unique_experts(
            min(L * slots, 128),
            ms.n_expert,
            ms.n_expert_used,
            zipf_alpha=ms.zipf_alpha,
        )
        exp_read_frac = e_prefill / float(ms.n_expert)
    else:
        exp_read_frac = 0.0

    lm_head_read_mib = (
        ms.lm_head_mib_override
        if (ms.lm_head_mib_override is not None and ms.lm_head_mib_override > 0.0)
        else (embed_lm_mib / (1.0 if ms.tied_embeddings else 2.0))
    )
    gpu_pass_sum = sum(pass_mults[: mmap.ngl_effective])
    cpu_pass_sum = sum(pass_mults[mmap.ngl_effective :])
    tot_pass_sum = gpu_pass_sum + cpu_pass_sum

    gpu_weight_mib = gpu_pass_sum * (attn_mib + shared_ffn_mib) + lm_head_read_mib
    cpu_weight_mib = cpu_pass_sum * (attn_mib + shared_ffn_mib)
    if ms.is_moe:
        routed_active_mib = tot_pass_sum * routed_mib * exp_read_frac
        if mmap.placement_mode == "HYBRID_MOE_CACHE":
            gpu_weight_mib += routed_active_mib * mmap.moe_cache_hit_rate
            cpu_weight_mib += routed_active_mib * (1.0 - mmap.moe_cache_hit_rate)
        elif mmap.placement_mode in ("FULL_GPU", "FULL_UMA"):
            gpu_weight_mib += routed_active_mib
        else:
            cpu_weight_mib += routed_active_mib

    kv_write_mib = sum(
        _layer_kv_mib(ms, k, L, n_slots=slots) * pass_mults[idx]
        for idx, k in enumerate(kinds)
    )
    total_bytes_mib = gpu_weight_mib + cpu_weight_mib + kv_write_mib
    total_bytes = total_bytes_mib * _MIB

    active_per_tok_mib = tot_pass_sum * (attn_mib + shared_ffn_mib)
    if ms.is_moe and ms.n_expert > 0:
        active_per_tok_mib += tot_pass_sum * routed_mib * (float(ms.n_expert_used) / float(ms.n_expert))
    active_params = (active_per_tok_mib * _MIB) / max(0.15, ms.quant_bpw)
    linear_flops = 2.0 * float(L * slots) * active_params

    attn_quad_flops_global = float(n_global) * 2.0 * float(ms.n_embd) * float(L) * float(L) * float(slots)
    eff_swa_w = min(L, ms.sliding_window) if ms.sliding_window > 0 else L
    attn_quad_flops_swa = float(n_swa) * 2.0 * float(ms.n_embd) * float(L) * float(eff_swa_w) * float(slots)
    attn_quad_flops = attn_quad_flops_global + attn_quad_flops_swa

    ssm_flops = float(n_ssm) * 12.0 * float(ms.n_embd) * 64.0 * float(L * slots)
    total_flops = linear_flops + attn_quad_flops + ssm_flops
    total_flops_g = total_flops / 1e9

    gpu_active = mmap.ngl_effective > 0 and rf.vram_gbps > 0.0 and rf.gpu_tflops_fp16 > 0.0
    if gpu_active and mmap.placement_mode in ("FULL_GPU", "FULL_UMA"):
        eff_peak_bw_gbps = rf.vram_gbps * keff.gpu_dense_eta
        eff_peak_tflops = rf.gpu_tflops_fp16 * 0.72 * keff.quant_alu_eta
    elif gpu_active and mmap.placement_mode == "HYBRID_MOE_CACHE":
        gpu_frac = gpu_weight_mib / max(1e-6, gpu_weight_mib + cpu_weight_mib)
        eff_peak_bw_gbps = max(
            1.0,
            1.0 / (gpu_frac / max(0.5, rf.vram_gbps * keff.gpu_dense_eta) + (1.0 - gpu_frac) / max(0.5, rf.ram_gbps * keff.cpu_moe_eta)),
        )
        eff_peak_tflops = max(
            0.1,
            1.0 / (gpu_frac / max(0.1, rf.gpu_tflops_fp16 * 0.65) + (1.0 - gpu_frac) / max(0.05, rf.cpu_gflops_avx2 / 1000.0)),
        )
    else:
        eff_peak_bw_gbps = rf.ram_gbps * keff.cpu_moe_eta
        eff_peak_tflops = (rf.cpu_gflops_avx2 / 1000.0) * 0.78

    eff_bw_bps = max(1e6, eff_peak_bw_gbps * 1e9)
    eff_flops_ps = max(1e6, eff_peak_tflops * 1e12)

    ridge_point = eff_flops_ps / eff_bw_bps
    arith_intensity = total_flops / max(1.0, total_bytes)
    regime = "COMPUTE_BOUND" if arith_intensity >= ridge_point else "MEMORY_BW_BOUND"

    weight_scan_ms = ((gpu_weight_mib + cpu_weight_mib) * _MIB / eff_bw_bps) * 1e3
    memory_bound_ms = (total_bytes / eff_bw_bps) * 1e3
    compute_bound_ms = (total_flops / eff_flops_ps) * 1e3
    attn_quad_ms = (attn_quad_flops / eff_flops_ps) * 1e3
    ssm_linear_ms = (ssm_flops / eff_flops_ps) * 1e3

    launch_ms = (float(ms.n_layers * 10) * rf.launch_floor_us) / 1e3
    pcie_ms = 0.0
    if not rf.is_unified_memory and cpu_weight_mib > 0.0 and rf.pcie_h2d_gbps > 0.0:
        act_b = float(L * slots) * float(ms.n_embd) * 4.0 * float(mmap.ngl_effective)
        pcie_ms = ((act_b / 1e9) / max(0.5, rf.pcie_h2d_gbps * max(0.1, keff.pcie_eta))) * 1e3

    roof_ms = ((memory_bound_ms ** 4.0) + (compute_bound_ms ** 4.0)) ** 0.25
    total_ttft_ms = roof_ms + launch_ms + pcie_ms
    prefill_tok_s = (float(L * slots) * 1000.0) / max(1e-6, total_ttft_ms)

    return PrefillBreakdown(
        model_name=ms.name,
        prompt_len=L,
        n_slots=slots,
        total_bytes_mib=round(total_bytes_mib, 2),
        total_flops_g=round(total_flops_g, 2),
        arithmetic_intensity=round(arith_intensity, 2),
        ridge_point_flop_per_byte=round(ridge_point, 2),
        regime=regime,
        weight_scan_ms=round(weight_scan_ms, 3),
        attn_quadratic_ms=round(attn_quad_ms, 3),
        ssm_linear_ms=round(ssm_linear_ms, 3),
        compute_bound_ms=round(compute_bound_ms, 3),
        memory_bound_ms=round(memory_bound_ms, 3),
        launch_and_pcie_ms=round(launch_ms + pcie_ms, 3),
        total_ttft_ms=round(total_ttft_ms, 3),
        prefill_tok_s=round(prefill_tok_s, 1),
    )


# ==============================================================================
# Context-Length Sweep
# ==============================================================================


@dataclass(frozen=True)
class ContextSweepPoint:
    context_len: int
    tok_s: float
    ms_per_tok: float
    kv_mib: float
    kv_read_ms: float
    weight_read_ms: float
    kv_read_share_pct: float
    dominant_limit: str
    fits_vram: bool
    swap_risk: str

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json_obj(self)


@dataclass(frozen=True)
class ContextSweepResult:
    model_name: str
    points: tuple[ContextSweepPoint, ...]
    kv_crossover_ctx: int | None
    kv_crossover_note: str

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json_obj(self)


def _classify_point_limit(breakdown: TokenLatencyBreakdown, mmap: MemoryMap) -> str:
    tot = max(1e-6, breakdown.total_ms)
    kv_share = breakdown.kv_read_ms / tot
    ddr_share = (breakdown.moe_cpu_read_ms + breakdown.cpu_dense_ms) / tot
    pcie_share = breakdown.pcie_staging_ms / tot
    launch_share = breakdown.launch_overhead_ms / tot
    vram_weight_share = max(
        0.0,
        (breakdown.attn_kv_gpu_ms - breakdown.kv_read_ms)
        + breakdown.ssm_state_ms
        + breakdown.dense_ffn_gpu_ms
        + breakdown.moe_gpu_ms
        + breakdown.embed_lm_head_ms,
    ) / tot

    if breakdown.spec_effective_multiplier < 1.0:
        return "SPEC_VERIFY_BOUND"
    if mmap.swap_risk == "OOM":
        return "MEMORY_BOUND_DDR4" if ddr_share >= 0.25 else "KV_CACHE_BOUND"
    if kv_share >= 0.35 and breakdown.kv_read_ms >= breakdown.weight_read_ms * 0.85:
        return "KV_CACHE_BOUND"
    if pcie_share >= 0.25 and pcie_share >= max(ddr_share, vram_weight_share):
        return "PCIE_BOUND"
    if launch_share >= 0.25 and launch_share >= max(ddr_share, vram_weight_share):
        return "LAUNCH_BOUND"
    if ddr_share >= vram_weight_share and ddr_share > 0.05:
        return "MEMORY_BOUND_DDR4"
    return "MEMORY_BOUND_VRAM"


def _compute_exact_kv_crossover_ctx(
    spec: ModelSpec,
    roofs: SiliconRoofs,
    keff: KernelEfficiency,
    base_mmap: MemoryMap,
    base_breakdown: TokenLatencyBreakdown,
) -> tuple[int | None, str]:
    kinds = _layer_kind_schedule(spec)
    n_global = sum(1 for k in kinds if k in ("attn", "mla_attn"))
    n_swa = sum(1 for k in kinds if k == "swa_attn")

    if n_global == 0 and n_swa == 0:
        return None, "Pure SSM/DeltaNet architecture (0 KV-cache layers; KV never overtakes weights)."

    gpu_active = base_mmap.ngl_effective > 0 and roofs.vram_gbps > 0.0
    cpu_active = (base_mmap.ngl_effective < spec.n_layers) or (
        base_mmap.placement_mode in ("HYBRID_MOE_CACHE", "CPU_ONLY")
    )
    uma_scale = (1.0 / (1.0 + roofs.uma_pool_alpha)) if (roofs.is_unified_memory and gpu_active and cpu_active) else 1.0
    bw_kv_gpu = max(0.5, roofs.vram_gbps * uma_scale * keff.gpu_kv_eta) if gpu_active else max(
        0.5, roofs.ram_gbps * uma_scale * keff.cpu_moe_eta
    )
    bw_kv_cpu = max(0.5, roofs.ram_gbps * uma_scale * keff.cpu_moe_eta)

    if spec.is_mla:
        elems_per_tok = float(spec.kv_lora_rank + spec.qk_rope_head_dim)
    else:
        elems_per_tok = float(2 * spec.n_head_kv * spec.head_dim)
    slots = max(1, base_mmap.n_slots)
    bytes_per_tok_per_layer = elems_per_tok * spec.kv_quant_bytes * float(slots)

    batch_per_slot = max(1, base_breakdown.batch_size // slots)
    kv_verify_factor = 1.0 + 0.03 * float(max(0, batch_per_slot - 1))
    amort_div = max(1.0, base_breakdown.tokens_per_step)

    slope_global = 0.0
    slope_swa = 0.0
    for idx, k in enumerate(kinds):
        bw_l = bw_kv_gpu if (idx < base_mmap.ngl_effective and gpu_active) else bw_kv_cpu
        ms_per_tok = ((bytes_per_tok_per_layer * kv_verify_factor / 1e9) / bw_l) * 1e3 / amort_div
        if k in ("attn", "mla_attn"):
            slope_global += ms_per_tok
        elif k == "swa_attn":
            slope_swa += ms_per_tok

    w_ms = max(1e-6, base_breakdown.weight_read_ms)
    if slope_global <= 0.0:
        if spec.sliding_window > 0 and slope_swa > 0.0:
            max_swa_ms = slope_swa * float(spec.sliding_window)
            if max_swa_ms < w_ms:
                return (
                    None,
                    f"SWA-only KV capped at W={spec.sliding_window} ({max_swa_ms:.2f} ms < {w_ms:.2f} ms weights).",
                )
            cross = max(1, int(round(w_ms / slope_swa)))
            return cross, f"KV read overtakes weights at ~{cross:,} tokens (within SWA window)."
        return None, "KV slope is zero."

    if n_swa > 0 and spec.sliding_window > 0:
        kv_at_swa = (slope_global + slope_swa) * float(spec.sliding_window)
        if kv_at_swa >= w_ms:
            cross = max(1, int(round(w_ms / max(1e-12, slope_global + slope_swa))))
        else:
            swa_cap_ms = slope_swa * float(spec.sliding_window)
            cross = max(1, int(round((w_ms - swa_cap_ms) / slope_global)))
    else:
        cross = max(1, int(round(w_ms / slope_global)))

    return cross, f"KV-cache read time overtakes weight read time at ~{cross:,} tokens."


def compute_context_sweep(
    model_spec: ModelSpec | Mapping[str, Any] | Any,
    roofs: SiliconRoofs | str | Path | Mapping[str, Any] | None = None,
    *,
    contexts: Sequence[int] = DEFAULT_SWEEP_CONTEXTS,
    kernel_efficiency: KernelEfficiency | Mapping[str, float] | None = None,
    n_slots: int | None = None,
    overlap_efficiency: float | None = None,
    draft_k: int | None = None,
    draft_alpha: float | None = None,
    expected_accepted: float | None = None,
    use_cuda_graph: bool = True,
) -> ContextSweepResult:
    """Sweep context_len across [512..65536] returning tok/s, kv_mib, share %, and kv_crossover_ctx."""
    spec = normalize_model_spec(model_spec)
    rf = load_silicon_roofs(roofs)
    slots = max(1, int(n_slots if n_slots is not None else spec.n_slots))
    points: list[ContextSweepPoint] = []

    base_mmap = compute_memory_map(spec, rf, n_slots=slots)
    base_bd = compute_token_latency(
        spec,
        rf,
        base_mmap,
        kernel_efficiency=kernel_efficiency,
        n_slots=slots,
        overlap_efficiency=overlap_efficiency,
        draft_k=draft_k,
        draft_alpha=draft_alpha,
        expected_accepted=expected_accepted,
        use_cuda_graph=use_cuda_graph,
    )
    keff = default_kernel_efficiency(rf, spec, kernel_efficiency=kernel_efficiency, batch_size=base_bd.batch_size)
    crossover_ctx, crossover_note = _compute_exact_kv_crossover_ctx(spec, rf, keff, base_mmap, base_bd)

    for ctx in contexts:
        c_int = max(1, int(ctx))
        spec_c = ModelSpec(**{**asdict(spec), "context_len": c_int})
        mmap_c = compute_memory_map(spec_c, rf, n_slots=slots)
        bd_c = compute_token_latency(
            spec_c,
            rf,
            mmap_c,
            kernel_efficiency=kernel_efficiency,
            n_slots=slots,
            overlap_efficiency=overlap_efficiency,
            draft_k=draft_k,
            draft_alpha=draft_alpha,
            expected_accepted=expected_accepted,
            use_cuda_graph=use_cuda_graph,
        )
        kv_share = 100.0 * bd_c.kv_read_ms / max(1e-6, bd_c.total_ms)
        dom_limit = _classify_point_limit(bd_c, mmap_c)
        points.append(
            ContextSweepPoint(
                context_len=c_int,
                tok_s=bd_c.predicted_tok_s,
                ms_per_tok=bd_c.total_ms,
                kv_mib=mmap_c.kv_cache_total_mib,
                kv_read_ms=bd_c.kv_read_ms,
                weight_read_ms=bd_c.weight_read_ms,
                kv_read_share_pct=round(kv_share, 2),
                dominant_limit=dom_limit,
                fits_vram=(mmap_c.vram_overflow_mib <= 0.0),
                swap_risk=mmap_c.swap_risk,
            )
        )

    return ContextSweepResult(
        model_name=spec.name,
        points=tuple(points),
        kv_crossover_ctx=crossover_ctx,
        kv_crossover_note=crossover_note,
    )


# ==============================================================================
# Stage 6: Measured Reality (Residual Diagnostics, Sensors & Actionable Levers)
# ==============================================================================


@dataclass(frozen=True)
class OpDelta:
    op_name: str
    modeled_ms: float
    measured_ms: float
    delta_ms: float
    delta_pct: float
    status: str

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json_obj(self)


@dataclass(frozen=True)
class Recommendation:
    rank: int
    title: str
    action: str
    target_component: str
    est_gain_tok_s: float
    est_gain_pct: float
    confidence: str = "HIGH"
    target_stage: int = 4

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json_obj(self)


@dataclass(frozen=True)
class ResidualDiagnostic:
    """Stage 6 measured-vs-modeled residual attribution, hardware sensors, and ranked levers."""

    predicted_ms: float
    measured_ms: float
    predicted_tok_s: float
    measured_tok_s: float
    residual_ms: float
    residual_pct: float
    explained_pct: float
    bottleneck_class: str
    is_measured: bool
    op_deltas: tuple[OpDelta, ...] = ()
    recommendations: tuple[Recommendation, ...] = ()
    diagnosis_summary: str = ""
    sensor_telemetry: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json_obj(self)


@dataclass(frozen=True)
class StageSummary:
    """Structured Stage 1..6 summary record for JSON, terminal, and HTML rendering."""

    stage: int
    name: str
    question: str
    summary: str
    metrics: dict[str, Any]
    provenance: str
    ideal_ms: float
    real_ms: float
    waste_ms: float
    lever: str

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json_obj(self)


def _coerce_breakdown(obj: TokenLatencyBreakdown | LayerXRayReport | Mapping[str, Any]) -> TokenLatencyBreakdown:
    if isinstance(obj, TokenLatencyBreakdown):
        return obj
    if isinstance(obj, LayerXRayReport):
        return obj.breakdown
    if isinstance(obj, Mapping):
        src = obj.get("breakdown") if isinstance(obj.get("breakdown"), Mapping) else obj
        return TokenLatencyBreakdown(
            model_name=_ascii_safe(src.get("model_name") or "model"),
            context_len=int(_finite_float(src.get("context_len"), 4096)),
            n_slots=max(1, int(_finite_float(src.get("n_slots"), 1))),
            batch_size=max(1, int(_finite_float(src.get("batch_size"), 1))),
            attn_kv_gpu_ms=_finite_float(src.get("attn_kv_gpu_ms"), 0.0),
            ssm_state_ms=_finite_float(src.get("ssm_state_ms"), 0.0),
            dense_ffn_gpu_ms=_finite_float(src.get("dense_ffn_gpu_ms"), 0.0),
            moe_gpu_ms=_finite_float(src.get("moe_gpu_ms"), 0.0),
            moe_cpu_read_ms=_finite_float(src.get("moe_cpu_read_ms"), 0.0),
            pcie_staging_ms=_finite_float(src.get("pcie_staging_ms"), 0.0),
            embed_lm_head_ms=_finite_float(src.get("embed_lm_head_ms"), 0.0),
            launch_overhead_ms=_finite_float(src.get("launch_overhead_ms"), 0.0),
            spec_overhead_ms=_finite_float(src.get("spec_overhead_ms"), 0.0),
            spec_effective_multiplier=_finite_float(src.get("spec_effective_multiplier"), 1.0),
            cpu_dense_ms=_finite_float(src.get("cpu_dense_ms"), 0.0),
            kv_read_ms=_finite_float(src.get("kv_read_ms"), 0.0),
            weight_read_ms=_finite_float(src.get("weight_read_ms"), 0.0),
            bandwidth_lost_ms=_finite_float(src.get("bandwidth_lost_ms"), 0.0),
            cache_thrash_penalty_ms=_finite_float(src.get("cache_thrash_penalty_ms"), 0.0),
            e_unique_experts=_finite_float(src.get("e_unique_experts"), 0.0),
            overlap_efficiency=_finite_float(src.get("overlap_efficiency"), 0.0),
            serial_sum_ms=_finite_float(src.get("serial_sum_ms"), _finite_float(src.get("total_ms"), 10.0)),
            overlap_saved_ms=_finite_float(src.get("overlap_saved_ms"), 0.0),
            critical_path_ms=max(1e-6, _finite_float(src.get("critical_path_ms"), _finite_float(src.get("total_ms"), 10.0))),
            step_ms=_finite_float(src.get("step_ms"), _finite_float(src.get("total_ms"), 10.0)),
            tokens_per_step=max(1.0, _finite_float(src.get("tokens_per_step"), 1.0)),
            total_ms=max(1e-6, _finite_float(src.get("total_ms"), 10.0)),
            predicted_tok_s=_finite_float(src.get("predicted_tok_s"), 100.0),
            per_slot_tok_s=_finite_float(src.get("per_slot_tok_s"), _finite_float(src.get("predicted_tok_s"), 100.0)),
            draft_k=int(_finite_float(src.get("draft_k"), 0)),
            expected_accepted=_finite_float(src.get("expected_accepted"), 0.0),
            total_mb_per_tok=_finite_float(src.get("total_mb_per_tok"), 0.0),
            ideal_roofline_ms=_finite_float(src.get("ideal_roofline_ms"), 0.0),
            kernel_tax_ms=_finite_float(src.get("kernel_tax_ms"), 0.0),
        )
    raise TypeError(f"Unsupported breakdown type: {type(obj).__name__}")


def _map_measured_ops_to_deltas(
    bd: TokenLatencyBreakdown,
    measured_ops_ms: Mapping[str, float],
) -> tuple[list[OpDelta], dict[str, float]]:
    modeled_map: dict[str, float] = {
        "attn_kv": bd.attn_kv_gpu_ms,
        "ssm": bd.ssm_state_ms,
        "dense_gpu": bd.dense_ffn_gpu_ms + bd.embed_lm_head_ms,
        "moe_cpu": bd.moe_cpu_read_ms + bd.cpu_dense_ms,
        "moe_gpu": bd.moe_gpu_ms,
        "pcie_copy": bd.pcie_staging_ms,
        "topk": bd.launch_overhead_ms * 0.35 if bd.moe_cpu_read_ms + bd.moe_gpu_ms > 0.0 else 0.0,
        "draft_verify": bd.spec_overhead_ms,
        "other": bd.launch_overhead_ms * (0.65 if bd.moe_cpu_read_ms + bd.moe_gpu_ms > 0.0 else 1.0),
    }

    aliases: dict[str, str] = {
        "attn_kv_gpu_ms": "attn_kv",
        "ssm_state_ms": "ssm",
        "dense_ffn_gpu_ms": "dense_gpu",
        "moe_cpu_read_ms": "moe_cpu",
        "moe_gpu_ms": "moe_gpu",
        "pcie_staging_ms": "pcie_copy",
        "launch_overhead_ms": "other",
        "spec_overhead_ms": "draft_verify",
        "embed_lm_head_ms": "dense_gpu",
    }

    accum_meas: dict[str, float] = {}
    for raw_k, raw_v in measured_ops_ms.items():
        val = _opt_float(raw_v)
        if val is None or val < 0.0:
            continue
        k_norm = aliases.get(str(raw_k).strip(), str(raw_k).strip())
        accum_meas[k_norm] = accum_meas.get(k_norm, 0.0) + val

    all_keys = list(dict.fromkeys(list(accum_meas.keys()) + [k for k, v in modeled_map.items() if v > 0.01]))
    deltas: list[OpDelta] = []
    for k in all_keys:
        m_val = modeled_map.get(k, 0.0)
        obs_val = accum_meas.get(k, 0.0)
        if k not in accum_meas and m_val <= 0.01:
            continue
        diff = obs_val - m_val
        base = max(m_val, 0.05)
        diff_pct = (100.0 * diff / base) if (k in accum_meas) else 0.0
        if k not in accum_meas:
            status = "UNMEASURED"
        elif m_val <= 0.01 and obs_val > 0.25:
            status = "UNMODELED"
        elif diff > max(0.35, 0.20 * m_val):
            status = "SLOWER_THAN_MODELED"
        elif diff < -max(0.35, 0.20 * m_val):
            status = "FASTER_THAN_MODELED"
        else:
            status = "OK"
        deltas.append(
            OpDelta(
                op_name=_ascii_safe(k),
                modeled_ms=round(m_val, 4),
                measured_ms=round(obs_val, 4),
                delta_ms=round(diff, 4),
                delta_pct=round(diff_pct, 2),
                status=status,
            )
        )
    deltas.sort(key=lambda x: abs(x.delta_ms), reverse=True)
    return deltas, accum_meas


def _build_recommendations(
    bd: TokenLatencyBreakdown,
    *,
    base_tok_s: float,
    base_ms: float,
    residual_ms: float,
    bottleneck_class: str,
    memory_map: MemoryMap | None,
    roofs: SiliconRoofs | None,
    model_spec: ModelSpec | None,
    keff: KernelEfficiency | None,
    op_deltas: Sequence[OpDelta],
    sensor_telemetry: Mapping[str, float],
) -> tuple[Recommendation, ...]:
    # (gain_tok_s, title, action, target_component, confidence, target_stage)
    candidates: list[tuple[float, str, str, str, str, int]] = []

    def _gain_for_saved_ms(saved_ms: float) -> float:
        new_ms = max(0.2, base_ms - max(0.0, saved_ms))
        return max(0.0, (1000.0 / new_ms) - base_tok_s)

    if keff is not None and keff.gpu_dense_eta < 0.78:
        gpu_matmul_ms = bd.dense_ffn_gpu_ms + bd.embed_lm_head_ms + max(0.0, bd.attn_kv_gpu_ms - bd.kv_read_ms)
        if gpu_matmul_ms > 0.5:
            target_eta = 0.815
            saved = gpu_matmul_ms * max(0.0, 1.0 - (keff.gpu_dense_eta / target_eta))
            gain = _gain_for_saved_ms(saved)
            if gain >= 0.2:
                candidates.append(
                    (
                        gain,
                        f"Eliminate {keff.kernel_regime} kernel inefficiency (eta {keff.gpu_dense_eta:.2f} -> {target_eta:.2f})",
                        "Switch narrow-batch matmuls to weight-reusing MMVQ (Slice M6/M6b) or Q4_0/Q8_0/Marlin layout.",
                        "dense_ffn_gpu_ms",
                        "HIGH",
                        4,
                    )
                )

    if bd.moe_cpu_read_ms > 1.0:
        cur_hit = sensor_telemetry.get("measured_moe_hit_rate", memory_map.moe_cache_hit_rate if memory_map else 0.35)
        target_hit = min(0.85, cur_hit + 0.14)
        if target_hit > cur_hit and cur_hit < 0.99:
            saved_cpu = bd.moe_cpu_read_ms * ((target_hit - cur_hit) / max(0.05, 1.0 - cur_hit)) * 0.75
            gain = _gain_for_saved_ms(saved_cpu)
            if gain >= 0.2:
                candidates.append(
                    (
                        gain,
                        f"Raise MoE VRAM cache / fused CPU MoE (DDR4 read {bd.moe_cpu_read_ms:.1f} ms)",
                        "Increase --moe-cache-mib (with ORION_W3_GRAPH_MIN_FREE_MIB=72) and enable fused CPU MoE (M7a).",
                        "moe_cpu_read_ms",
                        "HIGH",
                        2,
                    )
                )

    gpu_idle_obs = sensor_telemetry.get("measured_gpu_idle_ms")
    if gpu_idle_obs is not None and gpu_idle_obs > max(2.0, 0.20 * base_ms):
        gain = _gain_for_saved_ms(gpu_idle_obs * 0.45)
        candidates.append(
            (
                gain,
                f"Hide {gpu_idle_obs:.2f} ms GPU idle bubble (CPU/sync wait)",
                "Enable async CPU||GPU PipeSpec overlap and eliminate host router readback barriers (Slice M7).",
                "overlap_saved_ms",
                "HIGH",
                4,
            )
        )

    kv_share = bd.kv_read_ms / max(1e-6, bd.total_ms)
    if bd.kv_read_ms > 1.0 and (kv_share >= 0.20 or bottleneck_class == "KV_CACHE_BOUND"):
        kv_b = model_spec.kv_quant_bytes if model_spec else 1.5
        if kv_b > 1.15:
            gain = _gain_for_saved_ms(bd.kv_read_ms * 0.45)
            candidates.append(
                (
                    gain,
                    f"Quantize KV Cache to Q8_0 (KV read {bd.kv_read_ms:.1f} ms, {kv_share * 100:.0f}%)",
                    "Pass -ctk q8_0 -ctv q8_0 -fa on (cuts KV traffic and footprint by ~47%).",
                    "attn_kv_gpu_ms",
                    "HIGH",
                    3,
                )
            )
        else:
            gain = _gain_for_saved_ms(bd.kv_read_ms * 0.22)
            candidates.append(
                (
                    gain,
                    f"Enable FlashAttention Split-KV / hybrid CPU KV ({bd.kv_read_ms:.1f} ms KV scan)",
                    "Use -fa on with multi-core Split-KV / parallel_blocks for long-context decode.",
                    "attn_kv_gpu_ms",
                    "MEDIUM",
                    4,
                )
            )

    topk_op = next((d for d in op_deltas if d.op_name == "topk" and d.delta_ms > 0.3), None)
    if topk_op is not None:
        gain = _gain_for_saved_ms(topk_op.delta_ms * 0.85)
        candidates.append(
            (
                gain,
                f"Fuse TopK + Scale/Norm router kernels (+{topk_op.delta_ms:.2f} ms anomaly)",
                "Enable Slice M7b TopK router fusion (eliminates unfused scale/norm launches per eval).",
                "launch_overhead_ms",
                "HIGH",
                4,
            )
        )
    elif bd.launch_overhead_ms > 1.5 or (memory_map is not None and memory_map.graph_cliff_active):
        gain = _gain_for_saved_ms(bd.launch_overhead_ms * 0.65)
        if gain >= 0.2:
            candidates.append(
                (
                    gain,
                    f"Recover CUDA/HIP Graph capture (launch overhead {bd.launch_overhead_ms:.2f} ms)",
                    "Trim VRAM below graph floor (ORION_W3_GRAPH_MIN_FREE_MIB=72) to eliminate launch bubbles.",
                    "launch_overhead_ms",
                    "HIGH",
                    4,
                )
            )

    p50 = sensor_telemetry.get("measured_itl_p50_ms")
    p99 = sensor_telemetry.get("measured_itl_p99_ms")
    if p50 is not None and p99 is not None and p50 > 0.1 and (p99 / p50) >= 1.6:
        tail_excess = max(0.0, p99 - p50) * 0.35
        gain = _gain_for_saved_ms(tail_excess)
        if gain >= 0.2:
            candidates.append(
                (
                    gain,
                    f"Eliminate ITL p99/p50 tail jitter ({p99:.1f} vs {p50:.1f} ms)",
                    "Check VmSwap==0, page-cache pin (--cache-ram), and CPU schedstat contention via `rooflab doctor`.",
                    "itl_tail_jitter",
                    "MEDIUM",
                    6,
                )
            )

    if bd.draft_k > 0 and bd.spec_effective_multiplier < 1.05:
        saved = max(0.3, (1.0 - bd.spec_effective_multiplier * 0.85) * base_ms * 0.12)
        gain = _gain_for_saved_ms(saved)
        candidates.append(
            (
                gain,
                f"Trim speculative verify cliff (spec mult {bd.spec_effective_multiplier:.2f}x at B={bd.batch_size})",
                "Lower --draft-max K or enable dynamic K*(H_sem) to avoid MoE coupon-collector verify overhead.",
                "spec_overhead_ms",
                "HIGH",
                5,
            )
        )
    elif bd.draft_k == 0 and bd.moe_cpu_read_ms < 5.0:
        gain = max(1.0, base_tok_s * 0.45)
        candidates.append(
            (
                gain,
                "Enable speculative decoding (MTP / DFlash / ngram-mod)",
                "Attach a small Q4_0/Q8_0 drafter or --spec-type ngram-mod to amortize weight reads.",
                "spec_overhead_ms",
                "MEDIUM",
                5,
            )
        )

    if bd.pcie_staging_ms > 1.0 and (roofs is None or not roofs.is_unified_memory):
        gain = _gain_for_saved_ms(bd.pcie_staging_ms * 0.40)
        if gain >= 0.15:
            candidates.append(
                (
                    gain,
                    f"Reduce PCIe staging & handoff latency ({bd.pcie_staging_ms:.2f} ms)",
                    "Use pinned staging buffers and fuse GPU/CPU boundary ops.",
                    "pcie_staging_ms",
                    "MEDIUM",
                    3,
                )
            )

    if residual_ms > max(2.0, 0.15 * base_ms):
        gain = _gain_for_saved_ms(residual_ms * 0.80)
        candidates.append(
            (
                gain,
                f"Investigate +{residual_ms:.2f} ms unexplained runtime overhead",
                "Run `rooflab doctor` (check P2 clock clamp, VmSwap > 0, thermal) and `ORION_LAYER_PROFILE=1`.",
                "unexplained_overhead",
                "MEDIUM",
                6,
            )
        )

    candidates.sort(key=lambda item: item[0], reverse=True)
    recs: list[Recommendation] = []
    for idx, (gain, title, action, target, conf, t_stage) in enumerate(candidates[:5], start=1):
        pct = 100.0 * gain / max(1e-6, base_tok_s)
        recs.append(
            Recommendation(
                rank=idx,
                title=title,
                action=action,
                target_component=target,
                est_gain_tok_s=round(gain, 2),
                est_gain_pct=round(pct, 1),
                confidence=conf,
                target_stage=t_stage,
            )
        )
    return tuple(recs)


def diagnose_residual(
    breakdown: TokenLatencyBreakdown | LayerXRayReport | Mapping[str, Any],
    measured_tok_s: float | None,
    *,
    measured_ops_ms: Mapping[str, float] | None = None,
    measured_ddr4_gbps: float | None = None,
    measured_pcie_gbps: float | None = None,
    measured_gpu_idle_ms: float | None = None,
    measured_moe_hit_rate: float | None = None,
    measured_e_unique: float | None = None,
    measured_joules_per_tok: float | None = None,
    measured_itl_p50_ms: float | None = None,
    measured_itl_p95_ms: float | None = None,
    measured_itl_p99_ms: float | None = None,
    memory_map: MemoryMap | None = None,
    roofs: SiliconRoofs | None = None,
    model_spec: ModelSpec | Mapping[str, Any] | Any = None,
    kernel_efficiency: KernelEfficiency | None = None,
) -> ResidualDiagnostic:
    """Stage 6 diagnosis comparing modeled latency against measured tok/s, per-op telemetry, and sensors."""
    bd = _coerce_breakdown(breakdown)
    if isinstance(breakdown, LayerXRayReport):
        memory_map = memory_map or breakdown.memory_map
        roofs = roofs or breakdown.roofs
        model_spec = model_spec or breakdown.model_spec
        kernel_efficiency = kernel_efficiency or breakdown.kernel_efficiency

    spec_norm = normalize_model_spec(model_spec) if model_spec is not None else None
    predicted_ms = max(1e-6, bd.total_ms)
    predicted_tok_s = 1000.0 / predicted_ms

    is_measured = measured_tok_s is not None
    if measured_tok_s is not None:
        m_tps = _opt_float(measured_tok_s)
        if m_tps is None or m_tps <= 0.0:
            raise ValueError(f"measured_tok_s must be a positive finite number, got {measured_tok_s!r}")
        measured_ms = 1000.0 / m_tps
    else:
        m_tps = predicted_tok_s
        measured_ms = predicted_ms

    residual_ms = measured_ms - predicted_ms
    residual_pct = (100.0 * residual_ms / max(1e-6, measured_ms)) if is_measured else 0.0
    explained_pct = (
        _clamp((1.0 - abs(residual_ms) / max(measured_ms, predicted_ms, 1e-6)) * 100.0, 0.0, 100.0)
        if is_measured
        else 100.0
    )

    sensor_telemetry: dict[str, float] = {}
    for s_key, s_raw in (
        ("measured_ddr4_gbps", measured_ddr4_gbps),
        ("measured_pcie_gbps", measured_pcie_gbps),
        ("measured_gpu_idle_ms", measured_gpu_idle_ms),
        ("measured_moe_hit_rate", measured_moe_hit_rate),
        ("measured_e_unique", measured_e_unique),
        ("measured_joules_per_tok", measured_joules_per_tok),
        ("measured_itl_p50_ms", measured_itl_p50_ms),
        ("measured_itl_p95_ms", measured_itl_p95_ms),
        ("measured_itl_p99_ms", measured_itl_p99_ms),
    ):
        sv = _opt_float(s_raw)
        if sv is not None and sv >= 0.0:
            sensor_telemetry[s_key] = round(sv, 4)

    if roofs is not None and "measured_ddr4_gbps" in sensor_telemetry and roofs.ram_gbps > 0.0:
        sensor_telemetry["ddr4_bw_utilization_pct"] = round(
            _clamp(100.0 * sensor_telemetry["measured_ddr4_gbps"] / roofs.ram_gbps, 0.0, 150.0), 1
        )
    if (
        roofs is not None
        and "measured_pcie_gbps" in sensor_telemetry
        and max(roofs.pcie_h2d_gbps, roofs.pcie_d2h_gbps) > 0.0
    ):
        sensor_telemetry["pcie_bw_utilization_pct"] = round(
            _clamp(
                100.0 * sensor_telemetry["measured_pcie_gbps"] / max(roofs.pcie_h2d_gbps, roofs.pcie_d2h_gbps),
                0.0,
                150.0,
            ),
            1,
        )
    if "measured_joules_per_tok" in sensor_telemetry and sensor_telemetry["measured_joules_per_tok"] > 0.0:
        sensor_telemetry["tok_per_kilojoule"] = round(1000.0 / sensor_telemetry["measured_joules_per_tok"], 1)

    op_deltas: list[OpDelta] = []
    meas_map: dict[str, float] = {}
    if measured_ops_ms:
        op_deltas, meas_map = _map_measured_ops_to_deltas(bd, measured_ops_ms)

    denom = max(1e-6, measured_ms)
    if meas_map:
        kv_ms_eff = bd.kv_read_ms if "attn_kv" not in meas_map else max(
            bd.kv_read_ms, meas_map["attn_kv"] - max(0.0, bd.attn_kv_gpu_ms - bd.kv_read_ms)
        )
        vram_w_eff = (
            max(0.0, meas_map.get("attn_kv", bd.attn_kv_gpu_ms) - kv_ms_eff)
            + meas_map.get("ssm", bd.ssm_state_ms)
            + meas_map.get("dense_gpu", bd.dense_ffn_gpu_ms + bd.embed_lm_head_ms)
            + meas_map.get("moe_gpu", bd.moe_gpu_ms)
        )
        ddr_eff = meas_map.get("moe_cpu", bd.moe_cpu_read_ms + bd.cpu_dense_ms)
        pcie_eff = meas_map.get("pcie_copy", bd.pcie_staging_ms)
        launch_eff = meas_map.get("topk", 0.0) + meas_map.get("other", 0.0)
        spec_eff = meas_map.get("draft_verify", bd.spec_overhead_ms)
        other_delta = meas_map.get("other", 0.0) - (bd.launch_overhead_ms * 0.65)
    else:
        kv_ms_eff = bd.kv_read_ms
        vram_w_eff = (
            max(0.0, bd.attn_kv_gpu_ms - bd.kv_read_ms)
            + bd.ssm_state_ms
            + bd.dense_ffn_gpu_ms
            + bd.moe_gpu_ms
            + bd.embed_lm_head_ms
        )
        ddr_eff = bd.moe_cpu_read_ms + bd.cpu_dense_ms
        pcie_eff = bd.pcie_staging_ms
        launch_eff = bd.launch_overhead_ms
        spec_eff = bd.spec_overhead_ms
        other_delta = 0.0

    kv_share = kv_ms_eff / denom
    vram_share = vram_w_eff / denom
    ddr_share = ddr_eff / denom
    pcie_share = pcie_eff / denom
    launch_share = launch_eff / denom
    spec_share = spec_eff / denom

    ddr_sensor_sat = sensor_telemetry.get("ddr4_bw_utilization_pct", 0.0) >= 75.0
    pcie_sensor_sat = sensor_telemetry.get("pcie_bw_utilization_pct", 0.0) >= 70.0

    unexplained_share = (residual_ms / denom) if (is_measured and residual_ms > 0.0) else 0.0
    if is_measured and (
        (not meas_map and unexplained_share > 0.20)
        or (meas_map and other_delta > max(2.0, 0.22 * measured_ms))
    ):
        bottleneck_class = "UNEXPLAINED_OVERHEAD"
    elif bd.draft_k > 0 and (
        bd.spec_effective_multiplier < 1.0 or (spec_share >= 0.30 and spec_share >= max(ddr_share, vram_share))
    ):
        bottleneck_class = "SPEC_VERIFY_BOUND"
    elif kv_share >= 0.35 and kv_share >= vram_share:
        bottleneck_class = "KV_CACHE_BOUND"
    elif pcie_sensor_sat or (pcie_share >= 0.25 and pcie_share >= max(ddr_share, vram_share)):
        bottleneck_class = "PCIE_BOUND"
    elif launch_share >= 0.22 and launch_share >= max(ddr_share, vram_share):
        bottleneck_class = "LAUNCH_BOUND"
    elif (ddr_sensor_sat and ddr_eff > 0.5) or (ddr_share >= vram_share and ddr_share > 0.05):
        bottleneck_class = "MEMORY_BOUND_DDR4"
    else:
        bottleneck_class = "MEMORY_BOUND_VRAM"

    recs = _build_recommendations(
        bd,
        base_tok_s=m_tps,
        base_ms=measured_ms,
        residual_ms=residual_ms,
        bottleneck_class=bottleneck_class,
        memory_map=memory_map,
        roofs=roofs,
        model_spec=spec_norm,
        keff=kernel_efficiency,
        op_deltas=op_deltas,
        sensor_telemetry=sensor_telemetry,
    )

    if not is_measured:
        summary = f"Modeled {predicted_tok_s:.2f} t/s ({predicted_ms:.2f} ms/tok), primary bottleneck {bottleneck_class}."
    elif abs(residual_ms) <= max(0.5, 0.08 * measured_ms):
        summary = (
            f"Tight physical match ({explained_pct:.1f}% explained): measured {m_tps:.2f} t/s vs "
            f"modeled {predicted_tok_s:.2f} t/s; primary limiter {bottleneck_class}."
        )
    elif residual_ms > 0.0:
        summary = (
            f"Measured {m_tps:.2f} t/s is +{residual_ms:.2f} ms/tok slower than modeled "
            f"({explained_pct:.1f}% explained); culprit {bottleneck_class}."
        )
    else:
        summary = (
            f"Measured {m_tps:.2f} t/s outperforms model by {abs(residual_ms):.2f} ms/tok "
            f"({explained_pct:.1f}% explained); primary limiter {bottleneck_class}."
        )

    return ResidualDiagnostic(
        predicted_ms=round(predicted_ms, 4),
        measured_ms=round(measured_ms, 4),
        predicted_tok_s=round(predicted_tok_s, 2),
        measured_tok_s=round(m_tps, 2),
        residual_ms=round(residual_ms, 4),
        residual_pct=round(residual_pct, 2),
        explained_pct=round(explained_pct, 2),
        bottleneck_class=bottleneck_class,
        is_measured=is_measured,
        op_deltas=tuple(op_deltas),
        recommendations=recs,
        diagnosis_summary=summary,
        sensor_telemetry=sensor_telemetry,
    )


def _build_stage_summaries(
    rf: SiliconRoofs,
    spec: ModelSpec,
    mm: MemoryMap,
    ke: KernelEfficiency,
    bd: TokenLatencyBreakdown,
    pf: PrefillBreakdown,
    res: ResidualDiagnostic,
) -> tuple[StageSummary, ...]:
    """Build the sequential Stage 1..6 structured list."""
    prov_s1 = "[MEAS]" if rf.measured else "[PRIOR]"
    prov_s2 = "[MEAS]" if mm.moe_hit_rate_source == "MEASURED" else "[MODELED]"
    sens = res.sensor_telemetry
    s6_tags = ["[MEAS]"] if res.is_measured else ["[MODELED]"]
    if "measured_ddr4_gbps" in sens:
        s6_tags.append("[IMC]")
    if "measured_joules_per_tok" in sens:
        s6_tags.append("[RAPL]")
    if "measured_pcie_gbps" in sens:
        s6_tags.append("[NVML]")
    if "measured_gpu_idle_ms" in sens:
        s6_tags.append("[CUDA-EV]")
    if "measured_itl_p50_ms" in sens:
        s6_tags.append("[ITL]")

    top_lever = (
        f"Stage {res.recommendations[0].target_stage} (+{res.recommendations[0].est_gain_tok_s:.1f} t/s): {res.recommendations[0].title}"
        if res.recommendations
        else "Operating near modeled physical ceiling."
    )

    s1 = StageSummary(
        stage=1,
        name="Hardware Roofs",
        question="What is the hard speed of light?",
        summary=(
            f"{rf.gpu_name} | VRAM {rf.vram_gbps:.1f} GB/s, DDR {rf.ram_gbps:.1f} GB/s, "
            f"PCIe {rf.pcie_h2d_gbps:.1f}/{rf.pcie_d2h_gbps:.1f} GB/s, FP16 {rf.gpu_tflops_fp16:.1f} TF, "
            f"L2/L3 Cache {rf.gpu_l2_mib:.0f}/{rf.cpu_l3_mib:.0f} MiB"
        ),
        metrics={
            "vram_gbps": rf.vram_gbps,
            "ram_gbps": rf.ram_gbps,
            "pcie_h2d_gbps": rf.pcie_h2d_gbps,
            "pcie_d2h_gbps": rf.pcie_d2h_gbps,
            "gpu_tflops_fp16": rf.gpu_tflops_fp16,
            "cpu_gflops_avx2": rf.cpu_gflops_avx2,
            "gpu_l2_cache_mib": rf.gpu_l2_mib,
            "cpu_l3_cache_mib": rf.cpu_l3_mib,
            "launch_floor_us": rf.launch_floor_us,
            "is_unified_memory": rf.is_unified_memory,
        },
        provenance=prov_s1,
        ideal_ms=0.0,
        real_ms=0.0,
        waste_ms=0.0,
        lever="Run `rooflab probe --engine` for Tier-B measured roofs." if not rf.measured else "Measured physical roofs locked.",
    )

    s2 = StageSummary(
        stage=2,
        name="Memory Layout",
        question="Where does every byte live?",
        summary=(
            f"{mm.placement_mode} | ngl={mm.ngl_effective}/{mm.n_layers} Blocks | "
            f"VRAM {mm.total_vram_used_mib:.0f}/{mm.vram_budget_mib:.0f} MiB ({mm.vram_utilization_pct:.0f}%), "
            f"KV {mm.kv_cache_total_mib:.1f} MiB, MoE Cache {mm.moe_cache_mib:.0f} MiB ({mm.moe_cache_hit_rate * 100:.1f}%), Swap={mm.swap_risk}"
        ),
        metrics={
            "placement_mode": mm.placement_mode,
            "ngl_effective": mm.ngl_effective,
            "n_blocks": mm.n_layers,
            "n_slots": mm.n_slots,
            "context_len": mm.context_len,
            "vram_used_mib": mm.total_vram_used_mib,
            "vram_budget_mib": mm.vram_budget_mib,
            "ram_used_mib": mm.total_ram_used_mib,
            "kv_cache_mib": mm.kv_cache_total_mib,
            "moe_cache_mib": mm.moe_cache_mib,
            "moe_hit_rate_pct": round(mm.moe_cache_hit_rate * 100.0, 2),
            "swap_risk": mm.swap_risk,
        },
        provenance=prov_s2,
        ideal_ms=0.0,
        real_ms=0.0,
        waste_ms=0.0,
        lever="Increase --moe-cache-mib safely below graph floor" if mm.placement_mode == "HYBRID_MOE_CACHE" else "Keep VmSwap=0 and free VRAM >= graph floor",
    )

    s3 = StageSummary(
        stage=3,
        name="Block Workload",
        question="How much traffic does 1 token move?",
        summary=(
            f"{bd.total_mb_per_tok:.1f} MB/tok moved (DDR4 MoE {bd.moe_cpu_mb_per_tok:.1f}, "
            f"Attn+KV {bd.attn_kv_gpu_mb_per_tok:.1f}, Dense/Sh {bd.dense_ffn_gpu_mb_per_tok:.1f}, "
            f"PCIe {bd.pcie_mb_per_tok:.1f}) -> 100% Roof Ideal {bd.ideal_roofline_ms:.2f} ms"
        ),
        metrics={
            "total_mb_per_tok": bd.total_mb_per_tok,
            "attn_kv_gpu_mb_per_tok": bd.attn_kv_gpu_mb_per_tok,
            "ssm_state_mb_per_tok": bd.ssm_state_mb_per_tok,
            "dense_ffn_gpu_mb_per_tok": bd.dense_ffn_gpu_mb_per_tok,
            "moe_gpu_mb_per_tok": bd.moe_gpu_mb_per_tok,
            "moe_cpu_mb_per_tok": bd.moe_cpu_mb_per_tok,
            "cpu_dense_mb_per_tok": bd.cpu_dense_mb_per_tok,
            "pcie_mb_per_tok": bd.pcie_mb_per_tok,
            "embed_lm_head_mb_per_tok": bd.embed_lm_head_mb_per_tok,
            "ideal_roofline_ms": bd.ideal_roofline_ms,
            "prefill_ttft_ms": pf.total_ttft_ms,
            "prefill_regime": pf.regime,
        },
        provenance="[MODELED]",
        ideal_ms=round(bd.ideal_roofline_ms, 4),
        real_ms=round(bd.ideal_roofline_ms, 4),
        waste_ms=0.0,
        lever="Quantize KV (-ctk q8_0) or shift hot experts into VRAM cache to cut MB/tok",
    )

    s4_real_ms = max(0.0, bd.ideal_roofline_ms + bd.kernel_tax_ms - bd.overlap_saved_ms)
    s4 = StageSummary(
        stage=4,
        name="Kernel Reality",
        question="How much roof does our code waste?",
        summary=(
            f"Regime {ke.kernel_regime}: gpu={ke.gpu_dense_eta * 100:.0f}%, alu={ke.quant_alu_eta * 100:.0f}%, "
            f"cpu={ke.cpu_moe_eta * 100:.0f}%, L2/L3 Cache={ke.cache_l2_eta * 100:.0f}%/{ke.cache_l3_eta * 100:.0f}% | "
            f"Kernel Tax +{bd.kernel_tax_ms:.2f} ms, DAG overlap -{bd.overlap_saved_ms:.2f} ms"
        ),
        metrics={
            "kernel_regime": ke.kernel_regime,
            "gpu_dense_eta": ke.gpu_dense_eta,
            "gpu_kv_eta": ke.gpu_kv_eta,
            "cpu_moe_eta": ke.cpu_moe_eta,
            "pcie_eta": ke.pcie_eta,
            "quant_alu_eta": ke.quant_alu_eta,
            "cache_l2_eta": ke.cache_l2_eta,
            "cache_l3_eta": ke.cache_l3_eta,
            "bandwidth_lost_ms": bd.bandwidth_lost_ms,
            "launch_overhead_ms": bd.launch_overhead_ms,
            "cache_thrash_penalty_ms": bd.cache_thrash_penalty_ms,
            "kernel_tax_ms": bd.kernel_tax_ms,
            "overlap_saved_ms": bd.overlap_saved_ms,
            "serial_sum_ms": bd.serial_sum_ms,
            "critical_path_ms": bd.critical_path_ms,
        },
        provenance="[MODELED+CUDA-EV]" if "measured_gpu_idle_ms" in sens else "[MODELED]",
        ideal_ms=round(bd.ideal_roofline_ms, 4),
        real_ms=round(s4_real_ms, 4),
        waste_ms=round(bd.kernel_tax_ms, 4),
        lever="Use weight-reusing MMVQ / TopK router fusion (Slice M6/M7) and async CPU||GPU overlap",
    )

    s5 = StageSummary(
        stage=5,
        name="Spec & Batching",
        question="How many tokens per bus pass?",
        summary=(
            f"N={bd.n_slots} slot(s) | K={bd.draft_k} draft (B={bd.batch_size}) | "
            f"1+E[a]={bd.tokens_per_step:.2f} tok/step | E_unique={bd.e_unique_experts:.1f} | "
            f"Draft tax {bd.spec_overhead_ms:.2f} ms -> Net {bd.spec_effective_multiplier:.2f}x"
        ),
        metrics={
            "n_slots": bd.n_slots,
            "draft_k": bd.draft_k,
            "batch_size": bd.batch_size,
            "expected_accepted": bd.expected_accepted,
            "tokens_per_step": bd.tokens_per_step,
            "e_unique_experts": bd.e_unique_experts,
            "spec_overhead_ms": bd.spec_overhead_ms,
            "spec_effective_multiplier": bd.spec_effective_multiplier,
            "per_slot_tok_s": bd.per_slot_tok_s,
            "aggregate_tok_s": bd.predicted_tok_s,
        },
        provenance="[MEAS]" if "measured_e_unique" in sens else "[MODELED]",
        ideal_ms=0.0,
        real_ms=round(bd.spec_overhead_ms, 4),
        waste_ms=round(bd.spec_overhead_ms, 4),
        lever="Adjust --draft-max K or dynamic K*(H_sem) to stay ahead of verify MoE cliff" if bd.draft_k > 0 else "Enable MTP/DFlash/ngram speculation for +1.4x..2.4x decode",
    )

    s6 = StageSummary(
        stage=6,
        name="Measured Reality",
        question="Where does real silicon diverge from theory?",
        summary=(
            f"Pred {res.predicted_ms:.2f} ms ({res.predicted_tok_s:.1f} t/s) vs "
            f"Meas {res.measured_ms:.2f} ms ({res.measured_tok_s:.1f} t/s) | "
            f"Residual {res.residual_ms:+.2f} ms ({res.explained_pct:.1f}% explained) | {res.bottleneck_class}"
        ),
        metrics={
            "predicted_ms": res.predicted_ms,
            "measured_ms": res.measured_ms,
            "predicted_tok_s": res.predicted_tok_s,
            "measured_tok_s": res.measured_tok_s,
            "residual_ms": res.residual_ms,
            "explained_pct": res.explained_pct,
            "bottleneck_class": res.bottleneck_class,
            "sensor_telemetry": dict(sens),
            "op_deltas_count": len(res.op_deltas),
        },
        provenance="".join(s6_tags),
        ideal_ms=round(bd.ideal_roofline_ms, 4),
        real_ms=round(res.measured_ms, 4),
        waste_ms=round(max(0.0, res.residual_ms), 4),
        lever=top_lever,
    )

    return (s1, s2, s3, s4, s5, s6)


# ==============================================================================
# Full Report Container, Presets & Orchestrator
# ==============================================================================


@dataclass(frozen=True)
class LayerXRayReport:
    """Complete 6-Stage hardware/model X-Ray report (Stage 1..6 + prefill + sweep + residual)."""

    schema_version: str
    preset_id: str
    roofs: SiliconRoofs
    model_spec: ModelSpec
    memory_map: MemoryMap
    kernel_efficiency: KernelEfficiency
    breakdown: TokenLatencyBreakdown
    prefill: PrefillBreakdown
    context_sweep: ContextSweepResult
    residual: ResidualDiagnostic
    stages: tuple[StageSummary, ...] = ()
    full_track_limit: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json_obj(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, allow_nan=False)


BUILTIN_PRESETS: dict[str, dict[str, Any]] = {
    "gemma4-26b-mtp": {
        "description": "ThinkPad P52 hybrid MoE (Gemma-4-26B-A4B Q4_K_M + 912 MiB VRAM MoE cache + MTP)",
        "silicon": {
            "vram_gbps": 82.41,
            "ram_gbps": 34.50,
            "pcie_h2d_gbps": 12.83,
            "pcie_d2h_gbps": 13.08,
            "launch_floor_us": 3.07,
            "vram_gib": 3.81,
            "ram_gib": 31.09,
            "is_unified_memory": False,
            "gpu_name": "NVIDIA Quadro P1000 (4 GiB sm_61)",
            "arch": "sm_61",
            "gpu_tflops_fp16": 3.10,
            "cpu_gflops_avx2": 320.0,
            "gpu_l2_mib": 1.0,
            "cpu_l3_mib": 9.0,
            "pcie_alpha_us": 6.91,
            "graph_vram_floor_mib": 72.0,
            "measured": True,
        },
        "model": {
            "name": "Gemma-4-26B-A4B-Q4_K_M-MTP",
            "quant": "Q4_K_M",
            "quant_bpw": 0.5625,
            "n_layers": 30,
            "n_embd": 2816,
            "n_head": 16,
            "n_head_kv": 8,
            "n_ff": 704,
            "n_expert": 128,
            "n_expert_used": 8,
            "is_moe": True,
            "is_mla": False,
            "kv_lora_rank": 0,
            "n_ssm_layers": 0,
            "n_swa_layers": 25,
            "sliding_window": 1024,
            "vocab_size": 262144,
            "ngl": 30,
            "moe_cache_mib": 912.0,
            "kv_quant_bytes": 1.0625,
            "context_len": 8192,
            "total_weight_mib": 13588.5,
            "shared_weight_mib": 1350.0,
            "expert_weight_mib": 11878.5,
            "embed_lm_head_mib": 360.0,
            "mrc_gamma": 0.28,
            "zipf_alpha": 1.05,
            "draft_k": 3,
            "draft_alpha": 0.62,
            "draft_weight_mib": 90.0,
        },
        "measured_tok_s": 28.84,
    },
    "gemma4-e2b-mtp": {
        "description": "ThinkPad P52 full-GPU dense (Gemma-4-E2B UD-Q4_K_XL + MTP, Slice M6 verified)",
        "silicon": {
            "vram_gbps": 82.41,
            "ram_gbps": 34.50,
            "pcie_h2d_gbps": 12.83,
            "pcie_d2h_gbps": 13.08,
            "launch_floor_us": 3.07,
            "vram_gib": 3.81,
            "ram_gib": 31.09,
            "is_unified_memory": False,
            "gpu_name": "NVIDIA Quadro P1000 (4 GiB sm_61)",
            "arch": "sm_61",
            "gpu_tflops_fp16": 3.10,
            "cpu_gflops_avx2": 320.0,
            "gpu_l2_mib": 1.0,
            "cpu_l3_mib": 9.0,
            "pcie_alpha_us": 6.91,
            "graph_vram_floor_mib": 72.0,
            "measured": True,
        },
        "model": {
            "name": "Gemma-4-E2B-Q4_0-MTP",
            "quant": "Q4_0",
            "quant_bpw": 0.5625,
            "n_layers": 35,
            "n_embd": 1536,
            "n_head": 8,
            "n_head_kv": 1,
            "n_ff": 6144,
            "n_expert": 0,
            "n_expert_used": 0,
            "is_moe": False,
            "is_mla": False,
            "kv_lora_rank": 0,
            "n_ssm_layers": 15,
            "n_swa_layers": 16,
            "sliding_window": 1024,
            "vocab_size": 262144,
            "ngl": 35,
            "moe_cache_mib": 0.0,
            "kv_quant_bytes": 1.0625,
            "context_len": 8192,
            "total_weight_mib": 2498.6,
            "shared_weight_mib": 1850.0,
            "embed_lm_head_mib": 220.0,
            "vision_projector_mib": 220.0,
            "tied_embeddings": True,
            "draft_k": 3,
            "draft_alpha": 0.72,
            "draft_weight_mib": 140.0,
        },
        "measured_tok_s": 70.12,
    },
    "lfm3-1.7b-dflash": {
        "description": "ThinkPad P52 hybrid SSM-Attention Q8_0 (LFM3-1.7B + DSpark DFlash)",
        "silicon": {
            "vram_gbps": 82.41,
            "ram_gbps": 34.50,
            "pcie_h2d_gbps": 12.83,
            "pcie_d2h_gbps": 13.08,
            "launch_floor_us": 3.07,
            "vram_gib": 3.81,
            "ram_gib": 31.09,
            "is_unified_memory": False,
            "gpu_name": "NVIDIA Quadro P1000 (4 GiB sm_61)",
            "arch": "sm_61",
            "gpu_tflops_fp16": 6.22,
            "cpu_gflops_avx2": 320.0,
            "gpu_l2_mib": 1.0,
            "cpu_l3_mib": 9.0,
            "pcie_alpha_us": 6.91,
            "graph_vram_floor_mib": 72.0,
            "measured": True,
        },
        "model": {
            "name": "LFM3-1.7B-Q8_0-DFlash",
            "quant": "Q8_0",
            "quant_bpw": 1.0625,
            "n_layers": 24,
            "n_embd": 2048,
            "n_head": 32,
            "n_head_kv": 8,
            "n_ff": 7680,
            "n_expert": 0,
            "n_expert_used": 0,
            "is_moe": False,
            "is_mla": False,
            "kv_lora_rank": 0,
            "n_ssm_layers": 18,
            "vocab_size": 128000,
            "ngl": 24,
            "moe_cache_mib": 0.0,
            "kv_quant_bytes": 1.0625,
            "context_len": 8192,
            "total_weight_mib": 1836.0,
            "shared_weight_mib": 1558.0,
            "embed_lm_head_mib": 278.0,
            "tied_embeddings": True,
            "draft_k": 6,
            "draft_alpha": 0.64,
            "draft_weight_mib": 301.0,
        },
        "measured_tok_s": 52.13,
    },
    "rtx3090-llama3-8b": {
        "description": "NVIDIA RTX 3090 (24 GiB sm_86) dense Llama-3.1-8B Q4_K_M @ 8K FP16 KV",
        "silicon": {
            "vram_gbps": 860.0,
            "ram_gbps": 50.0,
            "pcie_h2d_gbps": 24.0,
            "pcie_d2h_gbps": 24.0,
            "launch_floor_us": 4.0,
            "vram_gib": 24.0,
            "ram_gib": 64.0,
            "is_unified_memory": False,
            "gpu_name": "NVIDIA GeForce RTX 3090 (24 GiB sm_86)",
            "arch": "sm_86",
            "gpu_tflops_fp16": 142.0,
            "cpu_gflops_avx2": 450.0,
            "gpu_l2_mib": 6.0,
            "cpu_l3_mib": 32.0,
            "pcie_alpha_us": 4.5,
            "graph_vram_floor_mib": 144.0,
            "runtime_overhead_mib": 650.0,
            "measured": False,
        },
        "model": {
            "name": "Llama-3.1-8B-Instruct-Q4_K_M",
            "quant": "Q4_K_M",
            "quant_bpw": 0.5625,
            "n_layers": 32,
            "n_embd": 4096,
            "n_head": 32,
            "n_head_kv": 8,
            "n_ff": 14336,
            "n_expert": 0,
            "n_expert_used": 0,
            "is_moe": False,
            "is_mla": False,
            "kv_lora_rank": 0,
            "n_ssm_layers": 0,
            "vocab_size": 128256,
            "ngl": 32,
            "moe_cache_mib": 0.0,
            "kv_quant_bytes": 2.0,
            "context_len": 8192,
            "total_weight_mib": 4920.0,
            "shared_weight_mib": 4520.0,
            "embed_lm_head_mib": 400.0,
        },
        "measured_tok_s": 126.0,
    },
    "m4max-qwen-32b": {
        "description": "Apple M4 Max (64 GiB Unified Memory) dense Qwen-32B Q4_K_M @ 8K FP16 KV",
        "silicon": {
            "vram_gbps": 546.0,
            "ram_gbps": 546.0,
            "pcie_h2d_gbps": 0.0,
            "pcie_d2h_gbps": 0.0,
            "launch_floor_us": 3.5,
            "vram_gib": 48.0,
            "ram_gib": 64.0,
            "is_unified_memory": True,
            "gpu_name": "Apple M4 Max (64 GiB Unified Memory)",
            "arch": "apple_metal_uma",
            "gpu_tflops_fp16": 54.0,
            "cpu_gflops_avx2": 520.0,
            "gpu_l2_mib": 24.0,
            "cpu_l3_mib": 48.0,
            "pcie_alpha_us": 0.0,
            "graph_vram_floor_mib": 0.0,
            "runtime_overhead_mib": 650.0,
            "measured": False,
        },
        "model": {
            "name": "Qwen3-32B-Q4_K_M",
            "quant": "Q4_K_M",
            "quant_bpw": 0.5625,
            "n_layers": 64,
            "n_embd": 5120,
            "n_head": 40,
            "n_head_kv": 8,
            "n_ff": 27648,
            "n_expert": 0,
            "n_expert_used": 0,
            "is_moe": False,
            "is_mla": False,
            "kv_lora_rank": 0,
            "n_ssm_layers": 0,
            "vocab_size": 152064,
            "ngl": 64,
            "moe_cache_mib": 0.0,
            "kv_quant_bytes": 2.0,
            "context_len": 8192,
            "total_weight_mib": 19800.0,
            "shared_weight_mib": 19100.0,
            "embed_lm_head_mib": 700.0,
        },
        "measured_tok_s": 21.4,
    },
}


def analyze_layer_xray(
    model_spec: ModelSpec | Mapping[str, Any] | Any,
    roofs_or_path: SiliconRoofs | str | Path | Mapping[str, Any] | None = None,
    *,
    preset_id: str = "custom",
    n_slots: int | None = None,
    overlap_efficiency: float | None = None,
    prompt_len: int = 512,
    measured_tok_s: float | None = None,
    measured_ops_ms: Mapping[str, float] | None = None,
    measured_ddr4_gbps: float | None = None,
    measured_pcie_gbps: float | None = None,
    measured_gpu_idle_ms: float | None = None,
    measured_moe_hit_rate: float | None = None,
    measured_e_unique: float | None = None,
    measured_joules_per_tok: float | None = None,
    measured_itl_p50_ms: float | None = None,
    measured_itl_p95_ms: float | None = None,
    measured_itl_p99_ms: float | None = None,
    kernel_efficiency: KernelEfficiency | Mapping[str, float] | None = None,
    contexts: Sequence[int] = DEFAULT_SWEEP_CONTEXTS,
    use_cuda_graph: bool = True,
) -> LayerXRayReport:
    """Run the complete 6-Stage Physical Model (decode + prefill + sweep + sensor residual)."""
    rf = load_silicon_roofs(roofs_or_path)
    spec = normalize_model_spec(model_spec)
    slots = max(1, int(n_slots if n_slots is not None else spec.n_slots))

    mmap = compute_memory_map(spec, rf, n_slots=slots, measured_moe_hit_rate=measured_moe_hit_rate)
    keff = default_kernel_efficiency(
        rf,
        spec,
        kernel_efficiency=kernel_efficiency,
        batch_size=slots * (1 + spec.draft_k),
    )
    bd = compute_token_latency(
        spec,
        rf,
        mmap,
        kernel_efficiency=keff,
        n_slots=slots,
        overlap_efficiency=overlap_efficiency,
        measured_moe_hit_rate=measured_moe_hit_rate,
        measured_e_unique=measured_e_unique,
        use_cuda_graph=use_cuda_graph,
    )
    prefill = compute_prefill_breakdown(
        spec,
        rf,
        prompt_len=prompt_len,
        memory_map=mmap,
        kernel_efficiency=keff,
        n_slots=slots,
    )
    sweep = compute_context_sweep(
        spec,
        rf,
        contexts=contexts,
        kernel_efficiency=kernel_efficiency,
        n_slots=slots,
        overlap_efficiency=overlap_efficiency,
        use_cuda_graph=use_cuda_graph,
    )
    residual = diagnose_residual(
        bd,
        measured_tok_s,
        measured_ops_ms=measured_ops_ms,
        measured_ddr4_gbps=measured_ddr4_gbps,
        measured_pcie_gbps=measured_pcie_gbps,
        measured_gpu_idle_ms=measured_gpu_idle_ms,
        measured_moe_hit_rate=measured_moe_hit_rate,
        measured_e_unique=measured_e_unique,
        measured_joules_per_tok=measured_joules_per_tok,
        measured_itl_p50_ms=measured_itl_p50_ms,
        measured_itl_p95_ms=measured_itl_p95_ms,
        measured_itl_p99_ms=measured_itl_p99_ms,
        memory_map=mmap,
        roofs=rf,
        model_spec=spec,
        kernel_efficiency=keff,
    )
    stages = _build_stage_summaries(rf, spec, mmap, keff, bd, prefill, residual)

    # Full-track physical limit & Abstand block (explicit 4-tier BW + looped active weights + ctx ladder)
    eff_ro_gbps = rf.read_only_gbps if rf.read_only_gbps > 0.0 else (rf.vram_gbps * 1.025 if rf.vram_gbps > 0.0 else 1.0)
    eff_rw_gbps = rf.stream_rw_gbps if rf.stream_rw_gbps > 0.0 else (rf.vram_gbps if rf.vram_gbps > 0.0 else 1.0)
    eff_wire_gbps = rf.wire_peak_gbps if rf.wire_peak_gbps > 0.0 else round(eff_ro_gbps / 0.965, 2)
    eff_ldg_gbps = rf.vram_gbps if rf.vram_gbps > 0.0 else eff_ro_gbps

    if spec.active_weight_mib_override is not None and spec.active_weight_mib_override > 0.0:
        active_w_mib = float(spec.active_weight_mib_override)
    else:
        lm_active_mib = mmap.embed_lm_head_mib / (1.0 if spec.tied_embeddings else 2.0)
        sh_active_mib = max(0.0, mmap.shared_weights_total_mib - mmap.embed_lm_head_mib) + lm_active_mib
        exp_frac = (float(spec.n_expert_used) / float(max(1, spec.n_expert))) if spec.is_moe else 0.0
        exp_active_mib = mmap.routed_experts_total_mib * exp_frac
        loop_extra_mib = float(spec.loop_extra_shared_mib) + float(spec.loop_extra_expert_mib) * exp_frac
        if spec.loop_count > 1 and loop_extra_mib <= 0.0:
            span = (spec.loop_end - spec.loop_start) if (0 <= spec.loop_start < spec.loop_end <= spec.n_layers) else spec.n_layers
            span_frac = float(span) / float(max(1, spec.n_layers))
            loop_extra_mib = max(0.0, sh_active_mib - lm_active_mib + exp_active_mib) * span_frac * float(spec.loop_count - 1)
        active_w_mib = sh_active_mib + exp_active_mib + loop_extra_mib

    active_w_mb = active_w_mib * (_MIB / 1e6)
    eff_layers = spec.n_layers + (spec.loop_count - 1) * (
        (spec.loop_end - spec.loop_start) if (0 <= spec.loop_start < spec.loop_end <= spec.n_layers) else spec.n_layers
    )
    barriers_per_layer = 5.0 if spec.is_moe else 4.0
    n_min_barriers = int(round(eff_layers * barriers_per_layer))
    t_graph_node_us = min(rf.launch_floor_us, 1.24) if use_cuda_graph else rf.launch_floor_us
    t_sync_floor_us = float(n_min_barriers) * t_graph_node_us
    t_w_ro_us = (active_w_mb / eff_ro_gbps) * 1000.0
    t_w_stream_us = (active_w_mb / eff_rw_gbps) * 1000.0

    kv_bpe = float(spec.kv_quant_bytes) if float(spec.kv_quant_bytes) > 0.0 else (34.0 / 32.0)
    kv_elems_default = float(2 * max(1, spec.n_head_kv) * max(1, spec.head_dim))
    kv_elems_full = (
        float(spec.kv_elems_full_override)
        if (spec.kv_elems_full_override is not None and spec.kv_elems_full_override > 0)
        else kv_elems_default
    )
    kv_elems_swa = (
        float(spec.kv_elems_swa_override)
        if (spec.kv_elems_swa_override is not None and spec.kv_elems_swa_override > 0)
        else kv_elems_full
    )
    n_kv_eff = (
        max(0, int(spec.n_kv_layers_override))
        if spec.n_kv_layers_override is not None
        else max(0, int(spec.n_layers) - int(spec.n_ssm_layers))
    )
    n_swa_eff = min(n_kv_eff, max(0, int(spec.n_swa_layers)))
    n_full_kv = max(0, n_kv_eff - n_swa_eff)
    swa_win = max(0, int(spec.sliding_window))

    def _kv_mb_at_ctx(c_tok: int) -> float:
        if c_tok <= 0 or n_kv_eff <= 0:
            return 0.0
        full_b = float(n_full_kv) * kv_elems_full * kv_bpe * float(c_tok)
        swa_tok = float(min(c_tok, swa_win)) if swa_win > 0 else float(c_tok)
        swa_b = float(n_swa_eff) * kv_elems_swa * kv_bpe * swa_tok
        return (full_b + swa_b) / 1e6

    t_kv_us = (_kv_mb_at_ctx(spec.context_len) / eff_ro_gbps) * 1000.0
    t_phys_limit_us = t_w_ro_us + t_kv_us + t_sync_floor_us
    ts_phys_limit = (1e6 / t_phys_limit_us) if t_phys_limit_us > 0.0 else 0.0

    measured_us_val = (1e6 / float(measured_tok_s)) if (measured_tok_s is not None and measured_tok_s > 0.0) else None
    abstand_us = (measured_us_val - t_phys_limit_us) if measured_us_val is not None else None
    pct_of_limit = (t_phys_limit_us / measured_us_val * 100.0) if (measured_us_val is not None and measured_us_val > 0.0) else None
    abstand_tps = (ts_phys_limit - float(measured_tok_s)) if measured_tok_s is not None else None
    abstand_gain_pct = ((measured_us_val / t_phys_limit_us - 1.0) * 100.0) if (measured_us_val is not None and t_phys_limit_us > 0.0) else None

    ctx_ladder_rows = []
    for c_pt in (0, 4096, 16384, 32768):
        kv_c_mb = _kv_mb_at_ctx(c_pt)
        t_kv_c_us = (kv_c_mb / eff_ro_gbps) * 1000.0
        t_lim_c = t_w_ro_us + t_kv_c_us + t_sync_floor_us
        phases = {"weights_ro": t_w_ro_us, "kv_scan": t_kv_c_us, "barrier_floor": t_sync_floor_us}
        dom_phase = max(phases.items(), key=lambda kv: kv[1])[0]
        ctx_ladder_rows.append({
            "context_len": c_pt,
            "kv_active_mb": round(kv_c_mb, 2),
            "kv_share_of_weights_pct": round((kv_c_mb / max(1e-6, active_w_mb)) * 100.0, 2),
            "t_weights_ro_us": round(t_w_ro_us, 1),
            "t_kv_us": round(t_kv_c_us, 1),
            "t_sync_floor_us": round(t_sync_floor_us, 1),
            "dominant_phase": dom_phase,
            "physical_limit_us": round(t_lim_c, 1),
            "physical_limit_tps": round(1e6 / t_lim_c, 2) if t_lim_c > 0.0 else 0.0,
        })

    full_track_limit: dict[str, Any] = {
        "active_weight_mib": round(active_w_mib, 2),
        "active_weight_mb": round(active_w_mb, 2),
        "effective_layers": int(eff_layers),
        "loop_count": int(spec.loop_count),
        "bandwidth_tiers": {
            "wire_peak_gbps": round(eff_wire_gbps, 2),
            "read_only_gbps": round(eff_ro_gbps, 2),
            "stream_rw_gbps": round(eff_rw_gbps, 2),
            "ldg_steady_gbps": round(eff_ldg_gbps, 2),
        },
        "t_weights_ro_us": round(t_w_ro_us, 1),
        "t_weights_stream_us": round(t_w_stream_us, 1),
        "t_kv_us": round(t_kv_us, 1),
        "t_sync_floor_us": round(t_sync_floor_us, 1),
        "n_min_barriers": n_min_barriers,
        "physical_limit_us": round(t_phys_limit_us, 1),
        "physical_limit_tps": round(ts_phys_limit, 2),
        "measured_tps": round(float(measured_tok_s), 2) if measured_tok_s is not None else None,
        "measured_us": round(measured_us_val, 1) if measured_us_val is not None else None,
        "pct_of_limit": round(pct_of_limit, 2) if pct_of_limit is not None else None,
        "abstand_us": round(abstand_us, 1) if abstand_us is not None else None,
        "abstand_tps": round(abstand_tps, 2) if abstand_tps is not None else None,
        "abstand_gain_pct": round(abstand_gain_pct, 2) if abstand_gain_pct is not None else None,
        "ctx_ladder": ctx_ladder_rows,
        "ctx_0_mirage_warning": bool(spec.context_len <= 512 and ctx_ladder_rows[-1]["kv_share_of_weights_pct"] >= 10.0),
    }

    return LayerXRayReport(
        schema_version=LAYER_MODEL_SCHEMA_VERSION,
        preset_id=_ascii_safe(preset_id),
        roofs=rf,
        model_spec=spec,
        memory_map=mmap,
        kernel_efficiency=keff,
        breakdown=bd,
        prefill=prefill,
        context_sweep=sweep,
        residual=residual,
        stages=stages,
        full_track_limit=full_track_limit,
    )


def explain_preset(
    preset_name: str = "gemma4-26b-mtp",
    *,
    measured_tok_s: float | None = None,
    measured_ops_ms: Mapping[str, float] | None = None,
    context_len: int | None = None,
    n_slots: int | None = None,
) -> LayerXRayReport:
    """Generate a full 6-Stage X-Ray report for one of the built-in presets."""
    key = preset_name.strip().lower()
    if key not in BUILTIN_PRESETS:
        avail = ", ".join(sorted(BUILTIN_PRESETS))
        raise KeyError(f"Unknown preset {preset_name!r}; available: {avail}")
    preset = BUILTIN_PRESETS[key]
    model_d = dict(preset["model"])
    if context_len is not None:
        model_d["context_len"] = max(1, int(context_len))
    m_tps = preset.get("measured_tok_s") if measured_tok_s is None else measured_tok_s
    return analyze_layer_xray(
        model_d,
        preset["silicon"],
        preset_id=key,
        n_slots=n_slots,
        measured_tok_s=m_tps,
        measured_ops_ms=measured_ops_ms,
    )


# ==============================================================================
# Terminal Box Renderer (`width=74`) - Collision-Free Stage 1..6 Layout
# ==============================================================================


def _bar_blocks(frac: float, width: int = 12) -> str:
    f = _clamp(frac, 0.0, 1.0)
    filled = int(round(f * float(width)))
    return "#" * filled + "." * max(0, width - filled)


def _fmt_ctx(ctx: int) -> str:
    if ctx >= 1024 and ctx % 1024 == 0:
        return f"{ctx // 1024}K"
    return str(ctx)


def _unpack_report(report: LayerXRayReport | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(report, LayerXRayReport):
        return report.to_dict()
    if isinstance(report, Mapping):
        return _sanitize_json_obj(dict(report))
    raise TypeError(f"Expected LayerXRayReport or dict, got {type(report).__name__}")


def render_xray_terminal(report: LayerXRayReport | Mapping[str, Any], width: int = 74) -> str:
    """Render a crisp width-bounded ASCII box layout across sequential Stage 1..6."""
    w = max(56, min(120, int(width)))
    inner = w - 4
    rule = "+" + "-" * (w - 2) + "+"

    def _row(text: str) -> str:
        clean = _ascii_safe(text).replace("\n", " ")
        if len(clean) > inner:
            clean = clean[: max(0, inner - 3)] + "..."
        return f"| {clean:<{inner}} |"

    d = _unpack_report(report)
    rf = d.get("roofs") or {}
    ms = d.get("model_spec") or {}
    mm = d.get("memory_map") or {}
    ke = d.get("kernel_efficiency") or {}
    bd = d.get("breakdown") or {}
    pf = d.get("prefill") or {}
    sw = d.get("context_sweep") or {}
    res = d.get("residual") or {}

    prov_tag = "MEAS" if rf.get("measured") else "PRIOR"
    topo_tag = "UMA" if rf.get("is_unified_memory") else ("CPU" if rf.get("topology") == "cpu_only" else "PCIe")

    lines = [
        rule,
        _row(f"ROOFLAB 6-STAGE PHYSICAL X-RAY | {ms.get('name', 'model')} ({ms.get('quant_name', '?')})"),
        rule,
        _row(f"[Stage 1/6] HARDWARE ROOFS [{prov_tag}/{topo_tag}] (Speed of Light)"),
        _row(
            f"  {rf.get('gpu_name', '?')} | VRAM {rf.get('vram_gbps', 0):.1f} | DDR {rf.get('ram_gbps', 0):.1f} GB/s"
        ),
        _row(
            f"  PCIe {rf.get('pcie_h2d_gbps', 0):.1f}/{rf.get('pcie_d2h_gbps', 0):.1f} GB/s | "
            f"FP16 {rf.get('gpu_tflops_fp16', 0):.1f} TF | GPU L2 {rf.get('gpu_l2_mib', 0):.0f}M / CPU L3 {rf.get('cpu_l3_mib', 0):.0f}M"
        ),
        rule,
        _row(
            f"[Stage 2/6] MEMORY LAYOUT [MODELED] | {mm.get('placement_mode', '?')} | "
            f"{mm.get('ngl_effective', 0)}/{mm.get('n_layers', 0)} Blks"
        ),
        _row(
            f"  VRAM {mm.get('total_vram_used_mib', 0):.0f}/{mm.get('vram_budget_mib', 0):.0f} MiB "
            f"({mm.get('vram_utilization_pct', 0):.0f}%) | RAM {mm.get('total_ram_used_mib', 0):.0f} MiB | Swap={mm.get('swap_risk', '?')}"
        ),
        _row(
            f"  KV {mm.get('kv_cache_total_mib', 0):.1f} MiB (ctx={mm.get('context_len', 0)}) | "
            f"MoE Cache {mm.get('moe_cache_mib', 0):.0f} MiB ({float(mm.get('moe_cache_hit_rate', 0)) * 100:.1f}%)"
        ),
        rule,
        _row(
            f"[Stage 3/6] BLOCK WORKLOAD [MODELED] | {bd.get('total_mb_per_tok', 0):.1f} MB/tok -> "
            f"Ideal {bd.get('ideal_roofline_ms', 0):.2f} ms"
        ),
    ]

    tot_ms = max(1e-6, float(bd.get("serial_sum_ms") or bd.get("total_ms") or 1.0))
    bus_rows = [
        ("Attn+KV GPU", float(bd.get("attn_kv_gpu_mb_per_tok") or 0.0), float(bd.get("attn_kv_ideal_ms") or 0.0), float(bd.get("attn_kv_gpu_ms") or 0.0)),
        ("SSM State", float(bd.get("ssm_state_mb_per_tok") or 0.0), float(bd.get("ssm_ideal_ms") or 0.0), float(bd.get("ssm_state_ms") or 0.0)),
        ("Dense/Sh FFN", float(bd.get("dense_ffn_gpu_mb_per_tok") or 0.0), float(bd.get("dense_ffn_ideal_ms") or 0.0), float(bd.get("dense_ffn_gpu_ms") or 0.0)),
        ("MoE GPU Hit", float(bd.get("moe_gpu_mb_per_tok") or 0.0), float(bd.get("moe_gpu_ideal_ms") or 0.0), float(bd.get("moe_gpu_ms") or 0.0)),
        ("MoE CPU DDR", float(bd.get("moe_cpu_mb_per_tok") or 0.0), float(bd.get("moe_cpu_ideal_ms") or 0.0), float(bd.get("moe_cpu_read_ms") or 0.0)),
        ("CPU Dense", float(bd.get("cpu_dense_mb_per_tok") or 0.0), float(bd.get("cpu_dense_ideal_ms") or 0.0), float(bd.get("cpu_dense_ms") or 0.0)),
        ("PCIe Stage", float(bd.get("pcie_mb_per_tok") or 0.0), float(bd.get("pcie_ideal_ms") or 0.0), float(bd.get("pcie_staging_ms") or 0.0)),
        ("Embed/LMHead", float(bd.get("embed_lm_head_mb_per_tok") or 0.0), float(bd.get("embed_lm_ideal_ms") or 0.0), float(bd.get("embed_lm_head_ms") or 0.0)),
    ]
    for label, mb_t, id_ms, rl_ms in bus_rows:
        if rl_ms <= 0.005 and mb_t <= 0.05:
            continue
        tax = max(0.0, rl_ms - id_ms)
        bar = _bar_blocks(rl_ms / tot_ms, width=8)
        lines.append(_row(f"  {label:<12} {mb_t:6.1f}MB/t | Id {id_ms:5.2f}->Rl {rl_ms:5.2f} (+{tax:4.2f}) [{bar}]"))

    if pf:
        lines.append(
            _row(
                f"  2D Prefill(L={pf.get('prompt_len', 512)}): {pf.get('total_ttft_ms', 0):.1f}ms "
                f"({pf.get('prefill_tok_s', 0):.0f}t/s) | AI {pf.get('arithmetic_intensity', 0):.1f} vs Ridge {pf.get('ridge_point_flop_per_byte', 0):.1f}"
            )
        )

    lines.append(rule)
    lines.append(
        _row(
            f"[Stage 4/6] KERNEL REALITY [MODELED] | {ke.get('kernel_regime', '?')} | "
            f"Tax +{bd.get('kernel_tax_ms', 0):.2f} ms"
        )
    )
    lines.append(
        _row(
            f"  eta: gpu={float(ke.get('gpu_dense_eta', 0)) * 100:.0f}% alu={float(ke.get('quant_alu_eta', 1)) * 100:.0f}% "
            f"cpu={float(ke.get('cpu_moe_eta', 0)) * 100:.0f}% | L2/L3 Cache={float(ke.get('cache_l2_eta', 1)) * 100:.0f}%/{float(ke.get('cache_l3_eta', 1)) * 100:.0f}%"
        )
    )
    lines.append(
        _row(
            f"  BW Waste +{bd.get('bandwidth_lost_ms', 0):.2f}ms | Launch +{bd.get('launch_overhead_ms', 0):.2f}ms | "
            f"DAG Ovl -{bd.get('overlap_saved_ms', 0):.2f}ms (eff={float(bd.get('overlap_efficiency', 0)) * 100:.0f}%)"
        )
    )

    lines.append(rule)
    lines.append(
        _row(
            f"[Stage 5/6] SPEC & BATCHING [MODELED] | N={bd.get('n_slots', 1)} slot | "
            f"K={bd.get('draft_k', 0)} (B={bd.get('batch_size', 1)})"
        )
    )
    lines.append(
        _row(
            f"  1+E[a]={bd.get('tokens_per_step', 1):.2f} | E_uniq={bd.get('e_unique_experts', 0):.1f} | "
            f"Draft {bd.get('spec_overhead_ms', 0):.2f}ms | Net {bd.get('spec_effective_multiplier', 1):.2f}x -> {bd.get('predicted_tok_s', 0):.1f} t/s"
        )
    )

    lines.append(rule)
    s6_prov = "[MEAS]" if res.get("is_measured") else "[MODELED]"
    lines.append(_row(f"[Stage 6/6] MEASURED REALITY {s6_prov} | {res.get('bottleneck_class', '?')}"))
    if res.get("is_measured"):
        lines.append(
            _row(
                f"  Pred {res.get('predicted_ms', 0):.2f}ms ({res.get('predicted_tok_s', 0):.1f} t/s) vs "
                f"Meas {res.get('measured_ms', 0):.2f}ms ({res.get('measured_tok_s', 0):.1f} t/s)"
            )
        )
        lines.append(
            _row(
                f"  Residual {float(res.get('residual_ms', 0)):+.2f} ms ({float(res.get('residual_pct', 0)):+.1f}%) | "
                f"Explained {res.get('explained_pct', 0):.1f}%"
            )
        )
    else:
        lines.append(
            _row(
                f"  Critical Path {res.get('predicted_ms', 0):.2f} ms -> {res.get('predicted_tok_s', 0):.2f} t/s (no live sample)"
            )
        )

    sens = res.get("sensor_telemetry") or {}
    if sens:
        parts = []
        if "measured_ddr4_gbps" in sens:
            parts.append(f"[IMC]DDR4={sens['measured_ddr4_gbps']:.1f}GB/s")
        if "measured_pcie_gbps" in sens:
            parts.append(f"[NVML]PCIe={sens['measured_pcie_gbps']:.1f}GB/s")
        if "measured_gpu_idle_ms" in sens:
            parts.append(f"[CUDA-EV]Idle={sens['measured_gpu_idle_ms']:.1f}ms")
        if "measured_joules_per_tok" in sens:
            parts.append(f"[RAPL]{sens['measured_joules_per_tok']:.2f}J/t")
        if "measured_itl_p50_ms" in sens and "measured_itl_p99_ms" in sens:
            parts.append(f"[ITL]{sens['measured_itl_p50_ms']:.1f}/{sens['measured_itl_p99_ms']:.1f}ms")
        if parts:
            lines.append(_row("  SENSORS: " + " | ".join(parts)))

    op_deltas = res.get("op_deltas") or []
    if op_deltas:
        lines.append(_row("  Per-Op Telemetry vs Modeled:"))
        for od in op_deltas[:4]:
            lines.append(
                _row(
                    f"    {od.get('op_name', '?'):<12} mod={od.get('modeled_ms', 0):5.2f} "
                    f"obs={od.get('measured_ms', 0):5.2f} d={float(od.get('delta_ms', 0)):+5.2f}ms ({od.get('status')})"
                )
            )

    lines.append(rule)
    cross_ctx = sw.get("kv_crossover_ctx")
    cross_s = f"{int(cross_ctx):,} tok" if cross_ctx is not None else "None (SSM/SWA)"
    lines.append(_row(f"CONTEXT SWEEP | KV-vs-Weight Crossover: {cross_s}"))
    for pt in (sw.get("points") or []):
        c_lbl = _fmt_ctx(int(pt.get("context_len", 0)))
        lines.append(
            _row(
                f"  {c_lbl:>4}: {pt.get('tok_s', 0):6.1f} t/s | KV {pt.get('kv_mib', 0):7.1f} MiB "
                f"({pt.get('kv_read_share_pct', 0):4.1f}%) | {pt.get('dominant_limit', '?')}"
            )
        )

    recs = res.get("recommendations") or []
    if recs:
        lines.append(rule)
        lines.append(_row("ACTIONABLE LEVERS (Top 3 Next Wins):"))
        for rc in recs[:3]:
            lines.append(
                _row(
                    f"  {rc.get('rank')}. [Stage {rc.get('target_stage', 4)} | +{rc.get('est_gain_tok_s', 0):.1f} t/s] "
                    f"{rc.get('title', '')}"
                )
            )
            lines.append(_row(f"     -> {rc.get('action', '')}"))

    lines.append(rule)
    return "\n".join(lines) + "\n"


# ==============================================================================
# Standalone Dark-Mode Offline HTML + SVG X-Ray Renderer (Stage 1..6)
# ==============================================================================


def _esc(val: Any) -> str:
    return html.escape(_ascii_safe(val), quote=True)


def render_xray_html(report: LayerXRayReport | Mapping[str, Any]) -> str:
    """Render a standalone, offline, XSS-escaped dark-mode HTML+SVG 6-Stage X-Ray report."""
    d = _unpack_report(report)
    rf = d.get("roofs") or {}
    ms = d.get("model_spec") or {}
    mm = d.get("memory_map") or {}
    bd = d.get("breakdown") or {}
    pf = d.get("prefill") or {}
    sw = d.get("context_sweep") or {}
    res = d.get("residual") or {}
    stages = d.get("stages") or []

    model_name = _esc(ms.get("name", "Model"))
    quant_name = _esc(ms.get("quant_name", "?"))
    gpu_name = _esc(rf.get("gpu_name", "GPU"))
    prov_badge = "MEASURED" if rf.get("measured") else "PRIOR"
    topo_badge = "Unified Memory (UMA)" if rf.get("is_unified_memory") else (
        "CPU Only" if rf.get("topology") == "cpu_only" else "Discrete PCIe"
    )

    # Ideal vs Real stacked waterfall bars
    comp_items = [
        ("Attn + KV GPU", float(bd.get("attn_kv_gpu_mb_per_tok") or 0.0), float(bd.get("attn_kv_ideal_ms") or 0.0), float(bd.get("attn_kv_gpu_ms") or 0.0), "#38bdf8"),
        ("SSM State", float(bd.get("ssm_state_mb_per_tok") or 0.0), float(bd.get("ssm_ideal_ms") or 0.0), float(bd.get("ssm_state_ms") or 0.0), "#818cf8"),
        ("Dense / Shared FFN", float(bd.get("dense_ffn_gpu_mb_per_tok") or 0.0), float(bd.get("dense_ffn_ideal_ms") or 0.0), float(bd.get("dense_ffn_gpu_ms") or 0.0), "#0ea5e9"),
        ("MoE GPU Hit", float(bd.get("moe_gpu_mb_per_tok") or 0.0), float(bd.get("moe_gpu_ideal_ms") or 0.0), float(bd.get("moe_gpu_ms") or 0.0), "#10b981"),
        ("MoE CPU DDR4", float(bd.get("moe_cpu_mb_per_tok") or 0.0), float(bd.get("moe_cpu_ideal_ms") or 0.0), float(bd.get("moe_cpu_read_ms") or 0.0), "#f59e0b"),
        ("CPU Dense", float(bd.get("cpu_dense_mb_per_tok") or 0.0), float(bd.get("cpu_dense_ideal_ms") or 0.0), float(bd.get("cpu_dense_ms") or 0.0), "#d97706"),
        ("PCIe Staging", float(bd.get("pcie_mb_per_tok") or 0.0), float(bd.get("pcie_ideal_ms") or 0.0), float(bd.get("pcie_staging_ms") or 0.0), "#f43f5e"),
        ("Embed / LM Head", float(bd.get("embed_lm_head_mb_per_tok") or 0.0), float(bd.get("embed_lm_ideal_ms") or 0.0), float(bd.get("embed_lm_head_ms") or 0.0), "#a855f7"),
        ("Launch Floor", 0.0, 0.0, float(bd.get("launch_overhead_ms") or 0.0), "#ec4899"),
        ("Spec Draft Tax", 0.0, 0.0, float(bd.get("spec_overhead_ms") or 0.0), "#14b8a6"),
    ]
    active_items = [(lbl, mbt, id_m, rl_m, col) for lbl, mbt, id_m, rl_m, col in comp_items if rl_m > 0.001]
    if not active_items:
        active_items = [("Total Modeled", float(bd.get("total_mb_per_tok") or 0.0), float(bd.get("ideal_roofline_ms") or 0.0), float(bd.get("total_ms") or 1.0), "#38bdf8")]

    extra_rows = 1 if res.get("is_measured") else 0
    wf_w, wf_h = 760, 66 + 24 * (len(active_items) + extra_rows) + 20
    max_bar_ms = max(
        float(bd.get("serial_sum_ms") or bd.get("total_ms") or 1.0),
        float(res.get("measured_ms") or 0.0),
        max((rl_m for _, _, _, rl_m, _ in active_items), default=1.0),
        1e-4,
    )
    bar_left = 175
    bar_max_w = 370
    ideal_tot = float(bd.get("ideal_roofline_ms") or 0.0)
    crit_tot = float(bd.get("critical_path_ms") or bd.get("total_ms") or 1.0)
    ideal_w = max(2.0, (ideal_tot / max_bar_ms) * bar_max_w)
    wf_rows: list[str] = [
        f'<text x="12" y="22" fill="#94a3b8" font-size="11" font-weight="600">STAGE 3 IDEAL ({ideal_tot:.2f} ms)</text>',
        f'<rect x="{bar_left}" y="10" width="{bar_max_w}" height="14" fill="#1e293b" rx="2"/>',
        f'<rect x="{bar_left}" y="10" width="{ideal_w:.1f}" height="14" fill="#22c55e" rx="2"/>',
        f'<text x="{bar_left + bar_max_w + 12}" y="22" fill="#86efac" font-size="11">{float(bd.get("total_mb_per_tok") or 0):.1f} MB/tok @ 100% roof</text>',
        f'<text x="12" y="44" fill="#94a3b8" font-size="11" font-weight="600">STAGE 4-5 REAL ({crit_tot:.2f} ms)</text>',
    ]
    cur_x = float(bar_left)
    for lbl, mbt, id_m, rl_m, col in active_items:
        seg_w = (rl_m / max_bar_ms) * bar_max_w
        if seg_w >= 0.8:
            wf_rows.append(
                f'<rect x="{cur_x:.1f}" y="32" width="{seg_w:.1f}" height="15" fill="{col}" rx="2">'
                f'<title>{_esc(lbl)}: {mbt:.1f} MB/t | Ideal {id_m:.2f} ms -> Real {rl_m:.2f} ms</title></rect>'
            )
            cur_x += seg_w
    wf_rows.append(
        f'<text x="{bar_left + bar_max_w + 12}" y="44" fill="#f8fafc" font-size="11" font-weight="600">'
        f'{float(bd.get("predicted_tok_s") or 0):.2f} t/s (+{float(bd.get("kernel_tax_ms") or 0):.2f}ms tax)</text>'
    )

    y_pos = 64
    for lbl, mbt, id_m, rl_m, col in active_items:
        w_id = max(1.0, (id_m / max_bar_ms) * bar_max_w) if id_m > 0 else 0.0
        w_rl = max(2.0, (rl_m / max_bar_ms) * bar_max_w)
        tax = max(0.0, rl_m - id_m)
        mb_str = f"{mbt:.1f} MB/t | " if mbt > 0.0 else ""
        wf_rows.append(
            f'<text x="12" y="{y_pos + 13}" fill="#cbd5e1" font-size="11">{_esc(lbl)}</text>'
            f'<rect x="{bar_left}" y="{y_pos + 2}" width="{bar_max_w}" height="14" fill="#1e293b" rx="3" />'
            f'<rect x="{bar_left}" y="{y_pos + 2}" width="{w_rl:.1f}" height="14" fill="{col}" fill-opacity="0.45" rx="3" />'
            f'<rect x="{bar_left}" y="{y_pos + 2}" width="{w_id:.1f}" height="14" fill="{col}" rx="3" />'
            f'<text x="{bar_left + bar_max_w + 12}" y="{y_pos + 13}" fill="#e2e8f0" font-size="11">'
            f'{_esc(mb_str)}{id_m:.2f}->{rl_m:.2f} ms (+{tax:.2f})</text>'
        )
        y_pos += 24

    if res.get("is_measured"):
        meas_ms = float(res.get("measured_ms") or 0.0)
        meas_w = max(2.0, (meas_ms / max_bar_ms) * bar_max_w)
        res_col = "#10b981" if abs(float(res.get("residual_pct") or 0.0)) <= 10.0 else "#f97316"
        wf_rows.append(
            f'<text x="12" y="{y_pos + 15}" fill="#f8fafc" font-size="11" font-weight="700">Stage 6 Measured</text>'
            f'<rect x="{bar_left}" y="{y_pos + 4}" width="{bar_max_w}" height="15" fill="#1e293b" rx="3" />'
            f'<rect x="{bar_left}" y="{y_pos + 4}" width="{meas_w:.1f}" height="15" fill="{res_col}" rx="3" />'
            f'<text x="{bar_left + bar_max_w + 12}" y="{y_pos + 15}" fill="#f8fafc" font-size="11" font-weight="700">'
            f'{meas_ms:.2f} ms ({float(res.get("measured_tok_s") or 0):.2f} t/s)</text>'
        )

    waterfall_svg = (
        f'<svg viewBox="0 0 {wf_w} {wf_h}" width="100%" height="{wf_h}" role="img" aria-label="Stage 3-6 Ideal vs Real Waterfall">'
        + "".join(wf_rows)
        + "</svg>"
    )

    layers = mm.get("layers") or []
    n_l = max(1, len(layers))
    strip_w, strip_h, pad_x = 760, 74, 12
    avail_w = strip_w - 2 * pad_x
    cell_w = max(4.0, (avail_w / float(n_l)) - 2.0)
    step_x = avail_w / float(n_l)
    strip_elems: list[str] = []
    for lp in layers:
        idx = int(lp.get("layer_idx", 0))
        pl = str(lp.get("placement", "CPU"))
        kind = str(lp.get("layer_kind", "attn"))
        if pl == "GPU":
            fill = "#0ea5e9"
        elif pl == "UMA":
            fill = "#10b981"
        elif pl == "HYBRID_GPU_SHARED_CPU_MOE":
            fill = "#f59e0b"
        else:
            fill = "#ef4444"
        x_p = pad_x + idx * step_x
        stroke = "#a5b4fc" if kind == "ssm" else "#0f172a"
        tip = _esc(
            f"Block {idx} ({kind}): {pl} | GPU={lp.get('gpu_mib', 0):.1f} MiB, "
            f"CPU={lp.get('cpu_mib', 0):.1f} MiB, KV={lp.get('kv_cache_mib', 0):.1f} MiB"
        )
        strip_elems.append(
            f'<rect x="{x_p:.1f}" y="12" width="{cell_w:.1f}" height="32" rx="2" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1"><title>{tip}</title></rect>'
        )
        if n_l <= 36 or idx % 4 == 0 or idx == n_l - 1:
            strip_elems.append(
                f'<text x="{x_p + cell_w / 2:.1f}" y="58" fill="#94a3b8" font-size="9" text-anchor="middle">{idx}</text>'
            )
    layer_strip_svg = (
        f'<svg viewBox="0 0 {strip_w} {strip_h}" width="100%" height="{strip_h}" role="img" aria-label="Per-Block Placement Map">'
        + "".join(strip_elems)
        + "</svg>"
    )

    pts = sw.get("points") or []
    sw_w, sw_h = 760, 200
    c_pad_l, c_pad_r, c_pad_t, c_pad_b = 54, 24, 20, 34
    plot_w = sw_w - c_pad_l - c_pad_r
    plot_h = sw_h - c_pad_t - c_pad_b
    max_tps = max((float(p.get("tok_s") or 0.0) for p in pts), default=10.0) * 1.15
    max_tps = max(max_tps, 1.0)
    sw_elems: list[str] = [
        f'<line x1="{c_pad_l}" y1="{c_pad_t}" x2="{c_pad_l}" y2="{c_pad_t + plot_h}" stroke="#475569" stroke-width="1"/>',
        f'<line x1="{c_pad_l}" y1="{c_pad_t + plot_h}" x2="{c_pad_l + plot_w}" y2="{c_pad_t + plot_h}" stroke="#475569" stroke-width="1"/>',
    ]
    if pts:
        n_pts = len(pts)
        coords: list[tuple[float, float, dict[str, Any]]] = []
        for idx, pt in enumerate(pts):
            fx = float(idx) / float(max(1, n_pts - 1))
            px = c_pad_l + fx * plot_w
            tps = float(pt.get("tok_s") or 0.0)
            py = c_pad_t + plot_h - (tps / max_tps) * plot_h
            coords.append((px, py, pt))
        poly = " ".join(f"{px:.1f},{py:.1f}" for px, py, _ in coords)
        sw_elems.append(f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="{poly}"/>')
        for px, py, pt in coords:
            c_lbl = _esc(_fmt_ctx(int(pt.get("context_len", 0))))
            tps = float(pt.get("tok_s") or 0.0)
            kv_share = float(pt.get("kv_read_share_pct") or 0.0)
            col = "#10b981" if pt.get("fits_vram") else "#ef4444"
            sw_elems.append(
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{col}" stroke="#0f172a" stroke-width="1.2">'
                f'<title>{c_lbl}: {tps:.1f} t/s | KV {float(pt.get("kv_mib") or 0):.1f} MiB ({kv_share:.1f}%)</title></circle>'
                f'<text x="{px:.1f}" y="{c_pad_t + plot_h + 15}" fill="#94a3b8" font-size="10" text-anchor="middle">{c_lbl}</text>'
                f'<text x="{px:.1f}" y="{max(12.0, py - 9):.1f}" fill="#e2e8f0" font-size="10" text-anchor="middle">{tps:.1f}</text>'
            )
    sw_elems.append(
        f'<text x="10" y="{c_pad_t + 8}" fill="#94a3b8" font-size="10">{max_tps:.0f} t/s</text>'
        f'<text x="10" y="{c_pad_t + plot_h}" fill="#94a3b8" font-size="10">0</text>'
    )
    sweep_svg = (
        f'<svg viewBox="0 0 {sw_w} {sw_h}" width="100%" height="{sw_h}" role="img" aria-label="Context Length Scaling Curve">'
        + "".join(sw_elems)
        + "</svg>"
    )

    stage_cards_html = ""
    if stages:
        sc_items = []
        for st in stages:
            st_num = int(st.get("stage", 0))
            st_waste = float(st.get("waste_ms") or 0.0)
            waste_badge = (
                f'<span class="badge warn">+{st_waste:.2f} ms waste</span>'
                if st_waste > 0.05
                else '<span class="badge good">0.00 ms waste</span>'
            )
            sc_items.append(
                "<div class=\"card\">"
                f"<div class=\"kpi-lbl\">Stage {st_num}/6: {_esc(st.get('name'))} "
                f"<span class=\"badge\">{_esc(st.get('provenance'))}</span> {waste_badge}</div>"
                f"<div style=\"font-size:13px;font-weight:600;color:#f8fafc;margin:4px 0\">{_esc(st.get('question'))}</div>"
                f"<div class=\"muted\">{_esc(st.get('summary'))}</div>"
                f"<div class=\"muted\" style=\"margin-top:4px;color:#7dd3fc\">Lever: {_esc(st.get('lever'))}</div>"
                "</div>"
            )
        stage_cards_html = f"<div class=\"grid-2\">{''.join(sc_items)}</div>"

    sens_html = ""
    sens = res.get("sensor_telemetry") or {}
    if sens:
        s_cells = []
        labels = [
            ("measured_ddr4_gbps", "[IMC] DDR4 BW", "GB/s"),
            ("measured_pcie_gbps", "[NVML] PCIe BW", "GB/s"),
            ("measured_gpu_idle_ms", "[CUDA-EV] GPU Idle", "ms/tok"),
            ("measured_moe_hit_rate", "Observed MoE Hit", "ratio"),
            ("measured_e_unique", "Observed E_unique", "experts"),
            ("measured_joules_per_tok", "[RAPL] Energy / Tok", "J/tok"),
            ("measured_itl_p50_ms", "[ITL] p50", "ms"),
            ("measured_itl_p95_ms", "[ITL] p95", "ms"),
            ("measured_itl_p99_ms", "[ITL] p99", "ms"),
        ]
        for key, lbl, unit in labels:
            if key in sens:
                s_cells.append(
                    f"<div><span class=\"muted\">{_esc(lbl)}:</span> <strong>{float(sens[key]):.2f} {_esc(unit)}</strong></div>"
                )
        if s_cells:
            sens_html = (
                "<div class=\"card\"><h3>Stage 6 Hardware Sensor Calibration ([IMC] / [RAPL] / [NVML] / [CUDA-EV])</h3>"
                f"<div class=\"grid\">{''.join(s_cells)}</div></div>"
            )

    op_rows_html = ""
    op_deltas = res.get("op_deltas") or []
    if op_deltas:
        trs = []
        for od in op_deltas:
            st = str(od.get("status", "OK"))
            st_col = "#f97316" if "SLOWER" in st or "UNMODELED" in st else ("#10b981" if st == "OK" else "#38bdf8")
            trs.append(
                "<tr>"
                f"<td><code>{_esc(od.get('op_name'))}</code></td>"
                f"<td>{float(od.get('modeled_ms') or 0):.2f} ms</td>"
                f"<td>{float(od.get('measured_ms') or 0):.2f} ms</td>"
                f"<td>{float(od.get('delta_ms') or 0):+.2f} ms ({float(od.get('delta_pct') or 0):+.1f}%)</td>"
                f"<td style=\"color:{st_col};font-weight:600\">{_esc(st)}</td>"
                "</tr>"
            )
        op_rows_html = (
            "<div class=\"card\">"
            "<h3>Stage 6 Per-Op Telemetry vs. Modeled Stages 3-5</h3>"
            "<table><thead><tr><th>Op Bucket</th><th>Modeled</th><th>Measured</th><th>Delta</th><th>Status</th></tr></thead>"
            f"<tbody>{''.join(trs)}</tbody></table></div>"
        )

    recs_html = ""
    recs = res.get("recommendations") or []
    if recs:
        items = []
        for rc in recs:
            items.append(
                "<div class=\"rec-item\">"
                f"<div class=\"rec-head\"><span class=\"badge good\">+{float(rc.get('est_gain_tok_s') or 0):.1f} t/s "
                f"(+{float(rc.get('est_gain_pct') or 0):.0f}%)</span> "
                f"<span class=\"badge\">Fixes Stage {int(rc.get('target_stage', 4))}</span> "
                f"<strong>#{int(rc.get('rank', 0))} {_esc(rc.get('title'))}</strong></div>"
                f"<div class=\"muted\">{_esc(rc.get('action'))} "
                f"[target: <code>{_esc(rc.get('target_component'))}</code>, confidence: {_esc(rc.get('confidence'))}]</div>"
                "</div>"
            )
        recs_html = f"<div class=\"card\"><h3>Ranked Actionable Levers</h3>{''.join(items)}</div>"

    cross_ctx = sw.get("kv_crossover_ctx")
    cross_str = f"{int(cross_ctx):,} tokens" if cross_ctx is not None else "None (SSM / SWA capped)"

    prefill_html = ""
    if pf:
        prefill_html = (
            "<div class=\"card\">"
            f"<h3>Stage 3 2D-Roofline Prefill TTFT (prompt_len={int(pf.get('prompt_len') or 0)}, n_slots={int(pf.get('n_slots') or 1)})</h3>"
            f"<div class=\"muted\">TTFT: <strong>{float(pf.get('total_ttft_ms') or 0):.2f} ms</strong> "
            f"(<strong>{float(pf.get('prefill_tok_s') or 0):.1f} tok/s</strong>) | "
            f"Arithmetic Intensity: <strong>{float(pf.get('arithmetic_intensity') or 0):.1f} FLOP/B</strong> vs "
            f"Ridge: <strong>{float(pf.get('ridge_point_flop_per_byte') or 0):.1f} FLOP/B</strong> "
            f"[<span class=\"badge\">{_esc(pf.get('regime', '?'))}</span>] | "
            f"O(L^2) Attn={float(pf.get('attn_quadratic_ms') or 0):.2f} ms, O(L) SSM={float(pf.get('ssm_linear_ms') or 0):.2f} ms</div>"
            "</div>"
        )

    return (
        "<!DOCTYPE html>\n"
        "<html lang=\"en\">\n"
        "<head>\n"
        "<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        f"<title>rooflab 6-Stage Physical X-Ray - {model_name}</title>\n"
        "<style>\n"
        ":root { color-scheme: dark; }\n"
        "body { margin: 0; padding: 24px; background: #0b1120; color: #e2e8f0; "
        "font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif; line-height: 1.45; }\n"
        ".wrap { max-width: 980px; margin: 0 auto; }\n"
        ".header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; "
        "gap: 12px; margin-bottom: 18px; border-bottom: 1px solid #1e293b; padding-bottom: 14px; }\n"
        ".title { font-size: 20px; font-weight: 700; color: #f8fafc; }\n"
        ".sub { font-size: 13px; color: #94a3b8; }\n"
        ".grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin-bottom: 16px; }\n"
        ".grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 12px; margin-bottom: 16px; }\n"
        ".card { background: #111827; border: 1px solid #1f2937; border-radius: 10px; padding: 14px 16px; margin-bottom: 16px; }\n"
        ".kpi-lbl { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: #94a3b8; }\n"
        ".kpi-val { font-size: 22px; font-weight: 700; color: #f8fafc; margin-top: 4px; }\n"
        ".badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; "
        "background: #1e293b; color: #38bdf8; border: 1px solid #334155; }\n"
        ".badge.good { background: #064e3b; color: #6ee7b7; border-color: #065f46; }\n"
        ".badge.warn { background: #451a03; color: #fcd34d; border-color: #78350f; }\n"
        "h3 { margin: 0 0 10px 0; font-size: 14px; color: #f1f5f9; letter-spacing: 0.02em; }\n"
        ".muted { font-size: 12px; color: #94a3b8; }\n"
        ".rec-item { padding: 8px 0; border-top: 1px solid #1f2937; }\n"
        ".rec-item:first-of-type { border-top: none; }\n"
        "table { width: 100%; border-collapse: collapse; font-size: 12px; }\n"
        "th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid #1f2937; }\n"
        "th { color: #94a3b8; font-weight: 600; }\n"
        ".legend { display: flex; flex-wrap: wrap; gap: 12px; font-size: 11px; color: #94a3b8; margin-top: 6px; }\n"
        ".dot { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; vertical-align: middle; }\n"
        "</style>\n"
        "</head>\n"
        "<body>\n"
        "<div class=\"wrap\">\n"
        "  <div class=\"header\">\n"
        "    <div>\n"
        f"      <div class=\"title\">rooflab 6-Stage Physical X-Ray: {model_name} <span class=\"badge\">{quant_name}</span></div>\n"
        f"      <div class=\"sub\">{gpu_name} | {_esc(topo_badge)} | Provenance: <strong>{_esc(prov_badge)}</strong> | Slots: {int(mm.get('n_slots', 1))}</div>\n"
        "    </div>\n"
        f"    <div><span class=\"badge warn\">{_esc(res.get('bottleneck_class', '?'))}</span></div>\n"
        "  </div>\n"
        "  <div class=\"grid\">\n"
        f"    <div class=\"card\"><div class=\"kpi-lbl\">Predicted Speed</div>"
        f"<div class=\"kpi-val\">{float(bd.get('predicted_tok_s') or 0):.2f} t/s</div>"
        f"<div class=\"muted\">{float(bd.get('critical_path_ms') or bd.get('total_ms') or 0):.2f} ms/tok (Stage 5 {float(bd.get('spec_effective_multiplier') or 1):.2f}x)</div></div>\n"
        f"    <div class=\"card\"><div class=\"kpi-lbl\">Measured vs Modeled</div>"
        f"<div class=\"kpi-val\">{float(res.get('measured_tok_s') or 0):.2f} t/s</div>"
        f"<div class=\"muted\">Explained {float(res.get('explained_pct') or 0):.1f}% (delta {float(res.get('residual_ms') or 0):+.2f} ms)</div></div>\n"
        f"    <div class=\"card\"><div class=\"kpi-lbl\">Stage 2 Layout &amp; Swap</div>"
        f"<div class=\"kpi-val\">{_esc(mm.get('placement_mode', '?'))}</div>"
        f"<div class=\"muted\">VRAM {float(mm.get('total_vram_used_mib') or 0):.0f}/{float(mm.get('vram_budget_mib') or 0):.0f} MiB | Swap={_esc(mm.get('swap_risk', '?'))}</div></div>\n"
        f"    <div class=\"card\"><div class=\"kpi-lbl\">KV Crossover Context</div>"
        f"<div class=\"kpi-val\">{_esc(cross_str)}</div>"
        f"<div class=\"muted\">KV @ ctx={int(ms.get('context_len') or 0)}: {float(mm.get('kv_cache_total_mib') or 0):.1f} MiB</div></div>\n"
        "  </div>\n"
        f"  {stage_cards_html}\n"
        "  <div class=\"card\">\n"
        "    <h3>Stage 3 Ideal vs. Stage 4-6 Real Latency Waterfall (MB/tok &amp; Kernel Tax)</h3>\n"
        f"    {waterfall_svg}\n"
        "  </div>\n"
        f"  {prefill_html}\n"
        "  <div class=\"card\">\n"
        f"    <h3>Stage 2 Per-Block Placement Strip (Block 0..Block {max(0, n_l - 1)})</h3>\n"
        f"    {layer_strip_svg}\n"
        "    <div class=\"legend\">"
        "<span><i class=\"dot\" style=\"background:#0ea5e9\"></i>GPU VRAM</span>"
        "<span><i class=\"dot\" style=\"background:#10b981\"></i>Unified Memory (UMA)</span>"
        "<span><i class=\"dot\" style=\"background:#f59e0b\"></i>Hybrid GPU Shared + CPU MoE</span>"
        "<span><i class=\"dot\" style=\"background:#ef4444\"></i>CPU RAM</span>"
        "<span><i class=\"dot\" style=\"background:#0f172a;border:1px solid #a5b4fc\"></i>SSM Block Border</span>"
        "</div>\n"
        "  </div>\n"
        "  <div class=\"card\">\n"
        "    <h3>Context-Length Scaling Sweep (512..65,536)</h3>\n"
        f"    <div class=\"muted\" style=\"margin-bottom:6px\">{_esc(sw.get('kv_crossover_note', ''))}</div>\n"
        f"    {sweep_svg}\n"
        "  </div>\n"
        f"  {sens_html}\n"
        f"  {op_rows_html}\n"
        f"  {recs_html}\n"
        f"  <div class=\"muted\">Diagnosis: {_esc(res.get('diagnosis_summary', ''))}</div>\n"
        "</div>\n"
        "</body>\n"
        "</html>\n"
    )


def xray_to_json(report: LayerXRayReport | Mapping[str, Any]) -> str:
    """Serialize LayerXRayReport or dict cleanly to strict finite JSON."""
    return json.dumps(_unpack_report(report), indent=2, allow_nan=False)
