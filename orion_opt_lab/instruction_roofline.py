"""First-Principles GPU Instruction Roofline Model (Ding & Williams, PMBS@SC19).

Analytically derives quantized GEMV/GEMM memory-bandwidth attainment eta_q(B) from:
  1. Warp-instruction throughput ceiling WIPS_eff = N_SM * warp_rate * f_clk * issue_eff
     vs Layer-0 measured VRAM read bandwidth BW_peak -> hardware ridge I_ridge = WIPS_eff / BW_peak.
  2. Real quantized block instruction intensity I_inst(q, B) (warp-instructions per weight byte)
     accounting for bit-unpack/shift/mask/scale extraction and __dp4a / FMA accumulation
     (modeled directly from llama.cpp vecdotq.cuh / MMQ tiles for FP32, Q8_0, Q4_0, Q4_K, Q6_K).
  3. Little's Law latency-hiding occupancy W_active / W_min from exact SM register/SMEM geometry
     and Layer-0 measured VRAM latency.

Directly explains why Pascal sm_61 (Quadro P1000, 4 SMs) attains ~0.935 on FP32 GEMV
(82.39 / 88.09 GB/s) yet drops to ~0.67..0.82 on Q4_K/Q6_K/Q4_0 B=1 and ~0.43 on B=4 MMQ,
while higher-SM GPUs (Tesla T4 sm_75, NVIDIA L4 sm_89) remain memory-bandwidth bound.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence


@dataclass(frozen=True)
class GpuArchSpec:
    arch: str
    name: str
    sm_count: int
    clock_ghz: float
    cuda_cores_per_sm: int
    warp_schedulers_per_sm: int
    int_warp_inst_per_cycle_per_sm: float
    fp_warp_inst_per_cycle_per_sm: float
    issue_efficiency: float
    bw_peak_gbps: float
    dram_controller_eff: float
    vram_latency_ns: float
    l2_bytes: int
    smem_per_sm_bytes: int
    max_smem_per_block_bytes: int
    smem_alloc_gran: int
    regs_per_sm: int
    reg_alloc_gran: int
    max_warps_per_sm: int
    max_blocks_per_sm: int
    coalesce_sector_bytes: int
    has_tensor_cores: bool
    dp4a_native: bool = True


@dataclass(frozen=True)
class QuantKernelSpec:
    quant: str
    block_weights: int
    block_bytes: int
    bytes_per_warp_mmvq: float
    mmvq_load_addr_inst: float
    mmvq_unpack_inst: float
    mmvq_dp4a_fma_inst: float
    mmvq_regs_per_thread: int
    mmvq_smem_per_block: int
    mmvq_threads_per_block: int
    coalesce_eff_128b: float
    coalesce_eff_32b: float
    mmq_stage_inst_per_byte: float
    mmq_dot_inst_per_byte_per_col: float
    mmq_regs_per_thread: int
    mmq_smem_per_block: int
    mmq_threads_per_block: int
    is_floating_point: bool = False


@dataclass(frozen=True)
class InstructionRooflineResult:
    arch: str
    gpu_name: str
    quant: str
    batch_size: int
    kernel_regime: str
    wips_peak_gwips: float
    wips_eff_gwips: float
    bw_peak_gbps: float
    i_ridge_peak: float
    i_ridge_eff: float
    i_inst_warp_per_byte: float
    unpack_share_pct: float
    r_inst_headroom: float
    active_warps_per_sm: int
    w_min_latency_hiding: float
    eta_occ: float
    eta_coalesce: float
    eta_mem_ceiling: float
    eta_inst_ceiling: float
    eta_roofline_min: float
    eta_pred: float
    predicted_bw_gbps: float
    primary_limiter: str


# Silicon constants verified from Layer-0 hardware profiles (P1000 sm_61, T4 sm_75, L4 sm_89)
GPU_ARCH_SPECS: dict[str, GpuArchSpec] = {
    "sm_61": GpuArchSpec(
        arch="sm_61",
        name="Quadro P1000",
        sm_count=4,
        clock_ghz=1.5185,
        cuda_cores_per_sm=128,
        warp_schedulers_per_sm=4,
        int_warp_inst_per_cycle_per_sm=4.0,
        fp_warp_inst_per_cycle_per_sm=4.0,
        issue_efficiency=0.78,
        bw_peak_gbps=88.086,
        dram_controller_eff=0.9353,  # Measured FP32 GEMV 82.39 / 88.086 GB/s
        vram_latency_ns=292.272,
        l2_bytes=524288,
        smem_per_sm_bytes=98304,
        max_smem_per_block_bytes=49152,
        smem_alloc_gran=256,
        regs_per_sm=65536,
        reg_alloc_gran=256,
        max_warps_per_sm=64,
        max_blocks_per_sm=32,
        coalesce_sector_bytes=128,
        has_tensor_cores=False,
    ),
    "sm_75": GpuArchSpec(
        arch="sm_75",
        name="Tesla T4",
        sm_count=40,
        clock_ghz=1.590,
        cuda_cores_per_sm=64,
        warp_schedulers_per_sm=4,
        int_warp_inst_per_cycle_per_sm=2.0,
        fp_warp_inst_per_cycle_per_sm=2.0,
        issue_efficiency=0.82,
        bw_peak_gbps=279.919,
        dram_controller_eff=0.87,
        vram_latency_ns=318.750,
        l2_bytes=4194304,
        smem_per_sm_bytes=65536,
        max_smem_per_block_bytes=65536,
        smem_alloc_gran=256,
        regs_per_sm=65536,
        reg_alloc_gran=256,
        max_warps_per_sm=32,
        max_blocks_per_sm=16,
        coalesce_sector_bytes=32,
        has_tensor_cores=True,
    ),
    "sm_89": GpuArchSpec(
        arch="sm_89",
        name="NVIDIA L4",
        sm_count=58,
        clock_ghz=2.040,
        cuda_cores_per_sm=128,
        warp_schedulers_per_sm=4,
        int_warp_inst_per_cycle_per_sm=2.0,
        fp_warp_inst_per_cycle_per_sm=4.0,
        issue_efficiency=0.85,
        bw_peak_gbps=258.270,
        dram_controller_eff=0.91,
        vram_latency_ns=331.036,
        l2_bytes=50331648,
        smem_per_sm_bytes=102400,
        max_smem_per_block_bytes=101376,
        smem_alloc_gran=128,
        regs_per_sm=65536,
        reg_alloc_gran=256,
        max_warps_per_sm=48,
        max_blocks_per_sm=24,
        coalesce_sector_bytes=32,
        has_tensor_cores=True,
    ),
}

# Warp-instruction breakdowns derived directly from llama.cpp vecdotq.cuh (MMVQ) & mmq.cuh (MMQ)
QUANT_KERNEL_SPECS: dict[str, QuantKernelSpec] = {
    "FP32": QuantKernelSpec(
        quant="FP32",
        block_weights=32,
        block_bytes=128,
        bytes_per_warp_mmvq=128.0,
        mmvq_load_addr_inst=2.5,
        mmvq_unpack_inst=0.0,
        mmvq_dp4a_fma_inst=1.5,
        mmvq_regs_per_thread=28,
        mmvq_smem_per_block=256,
        mmvq_threads_per_block=256,
        coalesce_eff_128b=1.00,
        coalesce_eff_32b=1.00,
        mmq_stage_inst_per_byte=0.030,
        mmq_dot_inst_per_byte_per_col=0.020,
        mmq_regs_per_thread=32,
        mmq_smem_per_block=8192,
        mmq_threads_per_block=128,
        is_floating_point=True,
    ),
    "Q8_0": QuantKernelSpec(
        quant="Q8_0",
        block_weights=32,
        block_bytes=34,
        bytes_per_warp_mmvq=272.0,
        mmvq_load_addr_inst=12.0,
        mmvq_unpack_inst=2.0,
        mmvq_dp4a_fma_inst=8.0,
        mmvq_regs_per_thread=36,
        mmvq_smem_per_block=1024,
        mmvq_threads_per_block=256,
        coalesce_eff_128b=0.91,
        coalesce_eff_32b=0.97,
        mmq_stage_inst_per_byte=0.055,
        mmq_dot_inst_per_byte_per_col=0.032,
        mmq_regs_per_thread=48,
        mmq_smem_per_block=16384,
        mmq_threads_per_block=128,
    ),
    "Q4_0": QuantKernelSpec(
        quant="Q4_0",
        block_weights=32,
        block_bytes=18,
        bytes_per_warp_mmvq=288.0,
        mmvq_load_addr_inst=14.0,
        mmvq_unpack_inst=10.0,
        mmvq_dp4a_fma_inst=10.0,
        mmvq_regs_per_thread=40,
        mmvq_smem_per_block=1024,
        mmvq_threads_per_block=256,
        coalesce_eff_128b=0.88,
        coalesce_eff_32b=0.95,
        mmq_stage_inst_per_byte=0.095,
        mmq_dot_inst_per_byte_per_col=0.048,
        mmq_regs_per_thread=52,
        mmq_smem_per_block=20480,
        mmq_threads_per_block=128,
    ),
    "Q4_K": QuantKernelSpec(
        quant="Q4_K",
        block_weights=256,
        block_bytes=144,
        bytes_per_warp_mmvq=288.0,
        mmvq_load_addr_inst=22.0,
        mmvq_unpack_inst=28.0,  # Branchless 6-bit sc/m unpack + nibble shift/mask + F2F
        mmvq_dp4a_fma_inst=28.0,  # 8 dp4a + 4 IMUL + 4 I2F + 6 FFMA + loop/epilogue
        mmvq_regs_per_thread=48,
        mmvq_smem_per_block=1024,
        mmvq_threads_per_block=256,
        coalesce_eff_128b=0.86,
        coalesce_eff_32b=0.93,
        mmq_stage_inst_per_byte=0.150,
        mmq_dot_inst_per_byte_per_col=0.055,
        mmq_regs_per_thread=64,
        mmq_smem_per_block=24576,
        mmq_threads_per_block=128,
    ),
    "Q6_K": QuantKernelSpec(
        quant="Q6_K",
        block_weights=256,
        block_bytes=210,
        bytes_per_warp_mmvq=420.0,
        mmvq_load_addr_inst=30.0,
        mmvq_unpack_inst=38.0,  # get_int_b2 ql/qh reassembly + 6-bit OR/shift + scales + F2F
        mmvq_dp4a_fma_inst=28.0,
        mmvq_regs_per_thread=56,
        mmvq_smem_per_block=1024,
        mmvq_threads_per_block=256,
        coalesce_eff_128b=0.81,
        coalesce_eff_32b=0.90,
        mmq_stage_inst_per_byte=0.170,
        mmq_dot_inst_per_byte_per_col=0.062,
        mmq_regs_per_thread=64,
        mmq_smem_per_block=28672,
        mmq_threads_per_block=128,
    ),
}


def compute_active_warps_per_sm(
    spec: GpuArchSpec,
    regs_per_thread: int,
    smem_per_block: int,
    threads_per_block: int,
) -> int:
    """Compute exact hardware-limited active warps per SM."""
    warps_per_block = max(1, (int(threads_per_block) + 31) // 32)
    regs_per_warp = math.ceil((max(1, int(regs_per_thread)) * 32) / spec.reg_alloc_gran) * spec.reg_alloc_gran
    max_warps_by_regs = spec.regs_per_sm // max(1, regs_per_warp)
    blocks_by_regs = max_warps_by_regs // warps_per_block
    blocks_by_warps = spec.max_warps_per_sm // warps_per_block
    if smem_per_block > 0:
        if smem_per_block > spec.max_smem_per_block_bytes:
            return 0
        smem_alloc = math.ceil(smem_per_block / spec.smem_alloc_gran) * spec.smem_alloc_gran
        blocks_by_smem = spec.smem_per_sm_bytes // max(1, smem_alloc)
    else:
        blocks_by_smem = spec.max_blocks_per_sm
    active_blocks = max(0, min(spec.max_blocks_per_sm, blocks_by_regs, blocks_by_warps, blocks_by_smem))
    return min(spec.max_warps_per_sm, active_blocks * warps_per_block)


def predict_instruction_roofline(
    arch: str,
    quant: str,
    batch_size: int = 1,
    *,
    ilp_requests_per_warp: float = 2.0,
    use_skip_inactive_j: bool = True,
    overlap_norm_p: float = 4.0,
) -> InstructionRooflineResult:
    """Derive memory-bandwidth attainment eta_q(B) via Ding & Williams Instruction Roofline."""
    if arch not in GPU_ARCH_SPECS:
        raise ValueError(f"Unknown GPU arch {arch!r}; expected one of {sorted(GPU_ARCH_SPECS)}")
    if quant not in QUANT_KERNEL_SPECS:
        raise ValueError(f"Unknown quant {quant!r}; expected one of {sorted(QUANT_KERNEL_SPECS)}")
    b_int = max(1, int(batch_size))
    if ilp_requests_per_warp <= 0.0 or overlap_norm_p <= 0.0:
        raise ValueError("ilp_requests_per_warp and overlap_norm_p must be positive")

    gpu = GPU_ARCH_SPECS[arch]
    qk = QUANT_KERNEL_SPECS[quant]

    warp_rate = gpu.fp_warp_inst_per_cycle_per_sm if qk.is_floating_point else gpu.int_warp_inst_per_cycle_per_sm
    wips_peak = gpu.sm_count * warp_rate * gpu.clock_ghz
    wips_eff = wips_peak * gpu.issue_efficiency
    i_ridge_peak = wips_peak / gpu.bw_peak_gbps
    i_ridge_eff = wips_eff / gpu.bw_peak_gbps

    # Select MMVQ (B=1) vs tiled SMEM MMQ (B>=2) execution regime
    if b_int == 1:
        regime = "GEMV_FP32" if qk.is_floating_point else "MMVQ_B1"
        total_inst = qk.mmvq_load_addr_inst + qk.mmvq_unpack_inst + qk.mmvq_dp4a_fma_inst
        i_inst = total_inst / qk.bytes_per_warp_mmvq
        unpack_share_pct = 100.0 * qk.mmvq_unpack_inst / max(1e-9, total_inst)
        regs = qk.mmvq_regs_per_thread
        smem = qk.mmvq_smem_per_block
        tpb = qk.mmvq_threads_per_block
        eta_coalesce = qk.coalesce_eff_128b if gpu.coalesce_sector_bytes >= 128 else qk.coalesce_eff_32b
    else:
        regime = "MMQ_TILED"
        tile_j = 8 if b_int <= 8 else (16 if b_int <= 16 else (32 if b_int <= 32 else 64))
        j_eff = (
            min(float(tile_j), float(b_int) + 0.35 * float(tile_j - b_int))
            if use_skip_inactive_j
            else float(tile_j)
        )
        dot_scale = 0.25 if (gpu.has_tensor_cores and b_int >= 8) else 1.0
        dot_inst = j_eff * qk.mmq_dot_inst_per_byte_per_col * dot_scale
        i_inst = qk.mmq_stage_inst_per_byte + dot_inst
        # Staging includes bit-unpacking into SMEM tiles on quantized types
        unpack_share_pct = 0.0 if qk.is_floating_point else (100.0 * (0.65 * qk.mmq_stage_inst_per_byte) / max(1e-9, i_inst))
        regs = qk.mmq_regs_per_thread
        smem = qk.mmq_smem_per_block
        tpb = qk.mmq_threads_per_block
        # Tiled SMEM loaders coalesce better than B=1 strided MMVQ
        base_coal = qk.coalesce_eff_128b if gpu.coalesce_sector_bytes >= 128 else qk.coalesce_eff_32b
        eta_coalesce = min(1.0, base_coal + 0.06)

    active_warps = compute_active_warps_per_sm(gpu, regs, smem, tpb)
    bdp_bytes_per_sm = (gpu.bw_peak_gbps * gpu.vram_latency_ns) / float(gpu.sm_count)
    # 32B-sector architectures sustain slightly higher effective transaction ILP via L2 sectoring
    eff_ilp = ilp_requests_per_warp * (1.25 if gpu.coalesce_sector_bytes <= 32 else 1.0)
    w_min = bdp_bytes_per_sm / max(1.0, float(gpu.coalesce_sector_bytes) * eff_ilp)
    eta_occ = min(1.0, float(active_warps) / max(1e-9, w_min))

    eta_mem_ceiling = gpu.dram_controller_eff * eta_coalesce * eta_occ
    r_inst_headroom = i_ridge_eff / max(1e-9, i_inst)
    eta_inst_ceiling = min(1.0, r_inst_headroom)
    eta_roofline_min = min(eta_mem_ceiling, eta_inst_ceiling)

    # Smooth Minkowski p-norm pipe contention between memory and instruction pipelines:
    # equals min(eta_mem, r_inst) far from the ridge and captures non-overlapping stalls at the knee
    p = float(overlap_norm_p)
    eta_pred = (eta_mem_ceiling ** (-p) + r_inst_headroom ** (-p)) ** (-1.0 / p)
    eta_pred = min(eta_roofline_min, max(0.0, eta_pred))

    if r_inst_headroom < eta_mem_ceiling:
        primary_limiter = "DEQUANT_INSTRUCTION_BOUND" if unpack_share_pct >= 25.0 else "INSTRUCTION_BOUND"
    elif eta_occ < 0.90:
        primary_limiter = "OCCUPANCY_LATENCY_BOUND"
    elif eta_coalesce < 0.92:
        primary_limiter = "MEMORY_COALESCING_BOUND"
    else:
        primary_limiter = "MEMORY_BW_BOUND"

    return InstructionRooflineResult(
        arch=gpu.arch,
        gpu_name=gpu.name,
        quant=qk.quant,
        batch_size=b_int,
        kernel_regime=regime,
        wips_peak_gwips=round(wips_peak, 3),
        wips_eff_gwips=round(wips_eff, 3),
        bw_peak_gbps=round(gpu.bw_peak_gbps, 3),
        i_ridge_peak=round(i_ridge_peak, 4),
        i_ridge_eff=round(i_ridge_eff, 4),
        i_inst_warp_per_byte=round(i_inst, 4),
        unpack_share_pct=round(unpack_share_pct, 1),
        r_inst_headroom=round(r_inst_headroom, 3),
        active_warps_per_sm=active_warps,
        w_min_latency_hiding=round(w_min, 2),
        eta_occ=round(eta_occ, 3),
        eta_coalesce=round(eta_coalesce, 3),
        eta_mem_ceiling=round(eta_mem_ceiling, 3),
        eta_inst_ceiling=round(eta_inst_ceiling, 3),
        eta_roofline_min=round(eta_roofline_min, 3),
        eta_pred=round(eta_pred, 3),
        predicted_bw_gbps=round(eta_pred * gpu.bw_peak_gbps, 2),
        primary_limiter=primary_limiter,
    )


def sweep_quant_batch(
    arch: str,
    *,
    quants: Sequence[str] = ("FP32", "Q8_0", "Q4_0", "Q4_K", "Q6_K"),
    batches: Sequence[int] = (1, 4, 8),
) -> list[InstructionRooflineResult]:
    """Evaluate Instruction Roofline across quant formats and batch sizes for one GPU SKU."""
    return [predict_instruction_roofline(arch, q, b) for q in quants for b in batches]


def compare_architectures(
    quant: str,
    batch_size: int = 1,
    *,
    arches: Sequence[str] = ("sm_61", "sm_75", "sm_89"),
) -> dict[str, dict[str, Any]]:
    """Compare predicted Instruction Roofline ceilings across multiple GPU architectures."""
    return {arch: instruction_roofline_to_dict(predict_instruction_roofline(arch, quant, batch_size)) for arch in arches}


def instruction_roofline_to_dict(res: InstructionRooflineResult) -> dict[str, Any]:
    return asdict(res)
