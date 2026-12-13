"""First-Principles GPU Instruction & Dual-Pipe ALU+LSU Roofline Model (v3.3).

Grounded in Ding & Williams (PMBS@SC19) and Little's Law occupancy, this module
analytically derives quantized GEMV/GEMM memory-bandwidth attainment eta_q(B)
without per-model curve fitting from four silicon-level mechanisms:

  1. ALU/DP4A warp-instruction ceiling WIPS_eff = N_SM * warp_rate * f_clk * issue_eff
     vs Layer-0 measured VRAM read bandwidth BW_peak -> I_ridge_ALU = WIPS_eff / BW_peak.
  2. Dedicated Load/Store Unit (LSU) pipeline ceiling WIPS_LSU_eff = N_SM * lsu_rate
     * f_clk * issue_eff -> I_ridge_LSU = WIPS_LSU_eff / BW_peak (0 new fitted constants;
     on sm_61 GP107, 32 LD/ST units vs 128 CUDA cores creates a 4:1 ALU-to-LSU ratio
     that governs Q8_0 MMQ B=4..8 throughput).
  3. Little's Law latency-hiding occupancy W_active / W_min from exact SM register/SMEM
     geometry and Layer-0 measured VRAM latency, combined via smooth p=4 Minkowski norm.
  4. Zero-new-parameter multi-SM finite-grid tail-wave quantization (wave_eff_LT)
     reusing w_min across full occupancy waves C_wave = N_SM * B_sm and straggler tails,
     closing L4/T4/A100/Blackwell small-hidden-dim residuals and quantifying mmvq split-K
     headroom while remaining neutral (~0.998) on 4-SM Pascal sm_61.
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
    lsu_warp_inst_per_cycle_per_sm: float = 1.0  # 32 LD/ST units per SM -> 1 warp/cycle/SM
    vendor: str = "nvidia"
    is_uma: bool = False
    wave_size: int = 32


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
    mmvq_lsu_inst: float = 8.0
    mmq_lsu_stage_inst_per_byte: float = 0.025
    mmq_lsu_dot_inst_per_byte_per_col: float = 0.008
    mmq_aligned_loader: bool = True
    mmvq_qi: int = 8
    mmvq_vdr: int = 2


@dataclass(frozen=True)
class MatrixShapeSpec:
    """Static 2D/3D matmul tensor geometry extracted from GGUF metadata."""

    name: str
    rows_m: int
    cols_k: int
    quant: str
    n_bytes: int
    is_moe: bool = False
    active_experts: int = 1


@dataclass(frozen=True)
class TailWaveResult:
    """Analytical multi-SM finite-grid tail-wave efficiency and split-K headroom."""

    arch: str
    quant: str
    batch_size: int
    rows_m: int
    cols_k: int
    nblocks: int
    nwarps: int
    rows_per_block: int
    small_k: bool
    blocks_per_sm: int
    c_wave: int
    w_min_per_sm: float
    rate_full: float
    wave_eff_sm: float
    wave_eff_full: float
    wave_eff_lt: float
    split_k_recommended: bool
    split_k_factor: int
    wave_eff_lt_split_k: float
    split_k_gain_pct: float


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
    # v3.3 additive dual-pipe LSU & finite-grid tail-wave diagnostics
    wips_lsu_eff_gwips: float = 0.0
    i_ridge_lsu_eff: float = 0.0
    i_lsu_warp_per_byte: float = 0.0
    r_lsu_headroom: float = 1.0
    eta_lsu_ceiling: float = 1.0
    wave_eff_lt: float = 1.0
    eta_pred_with_wave: float = 0.0


# Silicon constants verified from Layer-0 hardware profiles (P1000 sm_61, T4 sm_75,
# L4 sm_89, A100-SXM4 sm_80) plus Blackwell G4 (sm_120) architectural datasheet.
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
        lsu_warp_inst_per_cycle_per_sm=1.0,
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
        lsu_warp_inst_per_cycle_per_sm=1.0,
    ),
    "sm_80": GpuArchSpec(
        arch="sm_80",
        name="NVIDIA A100-SXM4-80GB",
        sm_count=108,
        clock_ghz=1.410,
        cuda_cores_per_sm=64,
        warp_schedulers_per_sm=4,
        int_warp_inst_per_cycle_per_sm=2.0,
        fp_warp_inst_per_cycle_per_sm=2.0,
        issue_efficiency=0.85,
        bw_peak_gbps=1702.230,  # Layer-0 measured HBM2e read bandwidth
        dram_controller_eff=0.96,
        vram_latency_ns=340.000,
        l2_bytes=41943040,
        smem_per_sm_bytes=167936,
        max_smem_per_block_bytes=166912,
        smem_alloc_gran=128,
        regs_per_sm=65536,
        reg_alloc_gran=256,
        max_warps_per_sm=64,
        max_blocks_per_sm=32,
        coalesce_sector_bytes=32,
        has_tensor_cores=True,
        lsu_warp_inst_per_cycle_per_sm=1.0,
    ),
    "sm_86": GpuArchSpec(
        arch="sm_86",
        name="NVIDIA GeForce RTX 3090",
        sm_count=82,
        clock_ghz=1.700,
        cuda_cores_per_sm=128,
        warp_schedulers_per_sm=4,
        int_warp_inst_per_cycle_per_sm=2.0,
        fp_warp_inst_per_cycle_per_sm=4.0,
        issue_efficiency=0.85,
        bw_peak_gbps=936.000,  # 24 GiB 384-bit GDDR6X wire peak (936 GB/s at 19.5 Gbps)
        dram_controller_eff=0.944,  # Calibrated to measured GA102 RO ~883.6 GB/s (883.6 / 936.0)
        vram_latency_ns=275.900,  # Measured GA102 256 MiB pointer-chase DRAM latency (Little's Law W_min = 37.2 warps/SM)
        l2_bytes=6291456,  # 6 MiB L2 (GA102)
        smem_per_sm_bytes=102400,
        max_smem_per_block_bytes=101376,
        smem_alloc_gran=128,
        regs_per_sm=65536,
        reg_alloc_gran=256,
        max_warps_per_sm=48,
        max_blocks_per_sm=16,
        coalesce_sector_bytes=32,
        has_tensor_cores=True,
        lsu_warp_inst_per_cycle_per_sm=1.0,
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
        lsu_warp_inst_per_cycle_per_sm=1.0,
    ),
    "sm_120": GpuArchSpec(
        arch="sm_120",
        name="NVIDIA Blackwell G4",
        sm_count=188,
        clock_ghz=2.400,
        cuda_cores_per_sm=128,
        warp_schedulers_per_sm=4,
        int_warp_inst_per_cycle_per_sm=2.0,
        fp_warp_inst_per_cycle_per_sm=4.0,
        issue_efficiency=0.85,
        bw_peak_gbps=1792.000,
        dram_controller_eff=0.92,
        vram_latency_ns=300.000,
        l2_bytes=100663296,
        smem_per_sm_bytes=102400,
        max_smem_per_block_bytes=101376,
        smem_alloc_gran=128,
        regs_per_sm=65536,
        reg_alloc_gran=256,
        max_warps_per_sm=48,
        max_blocks_per_sm=24,
        coalesce_sector_bytes=32,
        has_tensor_cores=True,
        lsu_warp_inst_per_cycle_per_sm=1.0,
    ),
    "gfx1151": GpuArchSpec(
        arch="gfx1151",
        name="AMD Radeon 8060S (Strix Halo RDNA 3.5 UMA)",
        sm_count=40,  # 40 RDNA 3.5 CUs (20 WGPs)
        clock_ghz=2.900,
        cuda_cores_per_sm=64,  # 64 SPs/CU (2560 SPs, Wave32/Wave64)
        warp_schedulers_per_sm=4,
        int_warp_inst_per_cycle_per_sm=2.0,
        fp_warp_inst_per_cycle_per_sm=4.0,  # Dual-issue FP32 + WMMA Wave32
        issue_efficiency=0.80,
        bw_peak_gbps=256.000,  # 256-bit LPDDR5X-8000 unified memory peak
        dram_controller_eff=0.84,  # ~215 GB/s realistic sustained UMA bandwidth
        vram_latency_ns=120.000,
        l2_bytes=33554432,  # 32 MiB MALL Infinity Cache
        smem_per_sm_bytes=65536,  # 64 KiB LDS per CU
        max_smem_per_block_bytes=65536,
        smem_alloc_gran=256,
        regs_per_sm=65536,  # 256 KiB VGPR/WGP -> 64K 32-bit regs per CU
        reg_alloc_gran=256,
        max_warps_per_sm=32,  # Wave32 occupancy ceiling per CU
        max_blocks_per_sm=16,
        coalesce_sector_bytes=64,
        has_tensor_cores=True,  # RDNA 3.5 WMMA FP16/BF16/INT8
        dp4a_native=True,
        lsu_warp_inst_per_cycle_per_sm=1.0,
        vendor="amd",
        is_uma=True,
        wave_size=32,
    ),
    "gfx1100": GpuArchSpec(
        arch="gfx1100",
        name="AMD Radeon RX 7900 XTX (RDNA 3 Discrete)",
        sm_count=96,
        clock_ghz=2.500,
        cuda_cores_per_sm=64,
        warp_schedulers_per_sm=4,
        int_warp_inst_per_cycle_per_sm=2.0,
        fp_warp_inst_per_cycle_per_sm=4.0,
        issue_efficiency=0.82,
        bw_peak_gbps=960.000,  # 384-bit GDDR6 discrete peak
        dram_controller_eff=0.88,
        vram_latency_ns=260.000,
        l2_bytes=100663296,  # 96 MiB Infinity Cache
        smem_per_sm_bytes=65536,
        max_smem_per_block_bytes=65536,
        smem_alloc_gran=256,
        regs_per_sm=65536,
        reg_alloc_gran=256,
        max_warps_per_sm=32,
        max_blocks_per_sm=16,
        coalesce_sector_bytes=64,
        has_tensor_cores=True,
        dp4a_native=True,
        lsu_warp_inst_per_cycle_per_sm=1.0,
        vendor="amd",
        is_uma=False,
        wave_size=32,
    ),
    "gfx1030": GpuArchSpec(
        arch="gfx1030",
        name="AMD Radeon RX 6900 XT (RDNA 2 Discrete)",
        sm_count=80,
        clock_ghz=2.250,
        cuda_cores_per_sm=64,
        warp_schedulers_per_sm=4,
        int_warp_inst_per_cycle_per_sm=2.0,
        fp_warp_inst_per_cycle_per_sm=2.0,
        issue_efficiency=0.80,
        bw_peak_gbps=512.000,  # 256-bit GDDR6 discrete peak
        dram_controller_eff=0.86,
        vram_latency_ns=290.000,
        l2_bytes=134217728,  # 128 MiB Infinity Cache
        smem_per_sm_bytes=65536,
        max_smem_per_block_bytes=65536,
        smem_alloc_gran=256,
        regs_per_sm=65536,
        reg_alloc_gran=256,
        max_warps_per_sm=32,
        max_blocks_per_sm=16,
        coalesce_sector_bytes=64,
        has_tensor_cores=False,
        dp4a_native=True,
        lsu_warp_inst_per_cycle_per_sm=1.0,
        vendor="amd",
        is_uma=False,
        wave_size=32,
    ),
    "apple_metal_uma": GpuArchSpec(
        arch="apple_metal_uma",
        name="Apple Silicon Metal GPU (UMA)",
        sm_count=40,
        clock_ghz=1.400,
        cuda_cores_per_sm=128,
        warp_schedulers_per_sm=4,
        int_warp_inst_per_cycle_per_sm=2.0,
        fp_warp_inst_per_cycle_per_sm=4.0,
        issue_efficiency=0.82,
        bw_peak_gbps=400.000,  # Unified LPDDR5X reference (M3/M4 Max tier)
        dram_controller_eff=0.86,
        vram_latency_ns=110.000,
        l2_bytes=25165824,  # 24 MiB System Level Cache / L2
        smem_per_sm_bytes=32768,  # 32 KiB threadgroup memory per core
        max_smem_per_block_bytes=32768,
        smem_alloc_gran=256,
        regs_per_sm=65536,
        reg_alloc_gran=256,
        max_warps_per_sm=32,
        max_blocks_per_sm=16,
        coalesce_sector_bytes=64,
        has_tensor_cores=True,  # simdgroup_matrix multiply-accumulate
        dp4a_native=False,  # Apple Metal uses simdgroup/FP16 paths, not NVIDIA __dp4a
        lsu_warp_inst_per_cycle_per_sm=1.0,
        vendor="apple",
        is_uma=True,
        wave_size=32,
    ),
}

# Warp-instruction & LSU breakdowns derived directly from llama.cpp vecdotq.cuh (MMVQ),
# mmq.cuh (MMQ), and verified sm_61 ELF .cubin SASS opcode counts.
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
        mmvq_threads_per_block=128,  # 4 warps/block in llama.cpp GEMV/MMVQ
        coalesce_eff_128b=1.00,
        coalesce_eff_32b=1.00,
        mmq_stage_inst_per_byte=0.030,
        mmq_dot_inst_per_byte_per_col=0.020,
        mmq_regs_per_thread=32,
        mmq_smem_per_block=8192,
        mmq_threads_per_block=128,
        is_floating_point=True,
        mmvq_lsu_inst=1.0,
        mmq_lsu_stage_inst_per_byte=0.008,
        mmq_lsu_dot_inst_per_byte_per_col=0.004,
        mmq_aligned_loader=True,
        mmvq_qi=1,
        mmvq_vdr=1,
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
        mmvq_threads_per_block=128,  # 4 warps/block in mmvq.cu:650-674
        coalesce_eff_128b=0.91,
        coalesce_eff_32b=0.97,
        # Verified sm_61 ELF SASS (mul_mat_q<Q8_0, J=8, fb=0, v7_opt=1>, 2,176 B/warp/ITER_K):
        # 64r / 256t (8w/blk, 19,872 B SMEM -> 32w/SM occ=4 post-W5-1E-v2; 104r -> 16w/SM pre-W5-1E),
        # 44 LDG (34 LDG.E.CI.U16 + 10 tile_y) + 24 STS = 68 staging LSU, 20.5 LDS/trip dot LSU.
        mmq_stage_inst_per_byte=0.064,
        mmq_dot_inst_per_byte_per_col=0.033,
        mmq_regs_per_thread=64,
        mmq_smem_per_block=19872,
        mmq_threads_per_block=256,
        mmvq_lsu_inst=8.0,
        mmq_lsu_stage_inst_per_byte=68.0 / 2176.0,
        mmq_lsu_dot_inst_per_byte_per_col=20.5 / 2176.0,
        mmq_aligned_loader=False,  # 34B block_q8_0 loaded via 16-bit get_int_b2 (LDG.E.CI.U16)
        mmvq_qi=8,
        mmvq_vdr=2,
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
        mmvq_threads_per_block=128,  # 4 warps/block in mmvq.cu:650-674
        coalesce_eff_128b=0.88,
        coalesce_eff_32b=0.95,
        mmq_stage_inst_per_byte=0.095,
        mmq_dot_inst_per_byte_per_col=0.048,
        mmq_regs_per_thread=52,
        mmq_smem_per_block=20480,
        mmq_threads_per_block=256,  # 8 warps/block in mmq-config-pascal-dp4a.cuh:12-17
        mmvq_lsu_inst=8.0,
        mmq_lsu_stage_inst_per_byte=0.030,
        mmq_lsu_dot_inst_per_byte_per_col=0.011,
        mmq_aligned_loader=False,  # 18B block_q4_0 loaded via 16-bit get_int_b2 (mmq-load-tiles.cuh:244)
        mmvq_qi=4,  # QI4_0 = 4 in ggml-common.h:103-104
        mmvq_vdr=2,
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
        mmvq_threads_per_block=128,  # 4 warps/block (64 on sm_75 Turing via mmvq.cu:667)
        coalesce_eff_128b=0.86,
        coalesce_eff_32b=0.93,
        mmq_stage_inst_per_byte=0.150,
        mmq_dot_inst_per_byte_per_col=0.055,
        mmq_regs_per_thread=64,
        mmq_smem_per_block=24576,
        mmq_threads_per_block=256,  # 8 warps/block in mmq-config-pascal-dp4a.cuh:4-10
        mmvq_lsu_inst=8.0,
        # Verified sm_61 ELF SASS (mul_mat_q<Q4_K, J=8, fb=0, v7_opt=1>, 1,152 B/warp/ITER_K):
        # 21 LDG + 16 STS = 37 staging LSU, 119 / 8 = 14.875 LDS/trip dot LSU.
        mmq_lsu_stage_inst_per_byte=37.0 / 1152.0,
        mmq_lsu_dot_inst_per_byte_per_col=14.875 / 1152.0,
        mmq_aligned_loader=True,
        mmvq_qi=32,
        mmvq_vdr=2,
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
        mmvq_threads_per_block=128,  # 4 warps/block (64 on sm_75 Turing via mmvq.cu:669)
        coalesce_eff_128b=0.81,
        coalesce_eff_32b=0.90,
        mmq_stage_inst_per_byte=0.170,
        mmq_dot_inst_per_byte_per_col=0.062,
        mmq_regs_per_thread=64,
        mmq_smem_per_block=28672,
        mmq_threads_per_block=256,  # 8 warps/block in mmq-config-pascal-dp4a.cuh:26-30
        mmvq_lsu_inst=12.0,
        mmq_lsu_stage_inst_per_byte=0.032,
        mmq_lsu_dot_inst_per_byte_per_col=0.011,
        mmq_aligned_loader=False,  # 210B block_q6_K loaded via 16-bit get_int_b2 (mmq-load-tiles.cuh:1013-1064)
        mmvq_qi=32,
        mmvq_vdr=2,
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


def _compute_w_min_per_sm(gpu: GpuArchSpec, ilp_requests_per_warp: float = 2.0) -> float:
    """Little's Law minimum warps per SM needed to hide Layer-0 VRAM latency."""
    bdp_bytes_per_sm = (gpu.bw_peak_gbps * gpu.vram_latency_ns) / float(gpu.sm_count)
    eff_ilp = float(ilp_requests_per_warp) * (1.25 if gpu.coalesce_sector_bytes <= 32 else 1.0)
    return bdp_bytes_per_sm / max(1.0, float(gpu.coalesce_sector_bytes) * eff_ilp)


def compute_mmvq_launch_geometry(
    arch: str,
    quant: str,
    rows_m: int,
    cols_k: int,
    batch_size: int = 1,
    *,
    is_moe: bool = False,
    active_experts: int = 1,
) -> tuple[int, int, int, bool]:
    """Return exact llama.cpp mmvq.cu (nblocks, nwarps, rows_per_block, small_k)."""
    if arch not in GPU_ARCH_SPECS:
        raise ValueError(f"Unknown GPU arch {arch!r}; expected one of {sorted(GPU_ARCH_SPECS)}")
    if quant not in QUANT_KERNEL_SPECS:
        raise ValueError(f"Unknown quant {quant!r}; expected one of {sorted(QUANT_KERNEL_SPECS)}")
    m_int = max(1, int(rows_m))
    k_int = max(1, int(cols_k))
    b_int = max(1, int(batch_size))
    exp_mult = max(1, int(active_experts)) if is_moe else 1
    qk = QUANT_KERNEL_SPECS[quant]

    if qk.is_floating_point:
        return m_int * exp_mult, 4, 1, False

    if is_moe and b_int > 1:
        # mul_mat_vec_q_moe: rows_per_block=2, nwarps=ncols_dst, grid=(ceil(M/2), n_exp_used)
        return math.ceil(m_int / 2) * exp_mult, b_int, 2, False

    blocks_per_row_x = k_int // max(1, qk.block_weights)
    blocks_per_iter_1warp = max(1, (qk.mmvq_vdr * 32) // max(1, qk.mmvq_qi))

    if arch == "sm_61":
        nwarps = 4 if b_int <= 4 else 2
        small_k = (b_int == 1 and quant in ("Q4_0", "Q8_0", "Q4_K") and m_int >= 256) or (
            b_int == 1 and blocks_per_row_x < nwarps * blocks_per_iter_1warp
        )
        rpb = 8 if (b_int == 1 and small_k) else (4 if b_int == 1 else 2)
    elif arch == "sm_75":
        if b_int == 1:
            nwarps = 2 if quant in ("Q4_K", "Q6_K") else 4
            small_k = blocks_per_row_x < nwarps * blocks_per_iter_1warp
            rpb = nwarps if small_k else 1
        elif b_int <= 4:
            nwarps = 4
            small_k = False
            rpb = 2
        else:
            nwarps = 2
            small_k = False
            rpb = 2
    else:
        # MMVQ_PARAMETERS_GENERIC (sm_80, sm_86, sm_89, sm_120)
        nwarps = 4 if b_int <= 4 else 2
        small_k = b_int == 1 and blocks_per_row_x < nwarps * blocks_per_iter_1warp
        rpb = nwarps if small_k else (1 if b_int == 1 else 2)

    nblocks = math.ceil(m_int / rpb) * exp_mult
    return nblocks, nwarps, rpb, small_k


def _wave_eff_lt_for_blocks(
    nblocks: int,
    nwarps: int,
    gpu: GpuArchSpec,
    b_sm: int,
    w_min_sm: float,
) -> tuple[float, float, float, float]:
    """Compute (rate_full, wave_eff_sm, wave_eff_full, wave_eff_lt) for nblocks."""
    s_sm = max(1, gpu.sm_count)
    c_wave = max(1, s_sm * max(1, b_sm))
    eff_sm = float(nblocks) / float(math.ceil(nblocks / s_sm) * s_sm)
    eff_full = float(nblocks) / float(math.ceil(nblocks / c_wave) * c_wave)

    rate_full = min(1.0, float(b_sm * nwarps) / max(1e-9, w_min_sm))
    n_full, rem = divmod(nblocks, c_wave)
    t_ideal = float(nblocks) / max(1e-9, rate_full)
    t_full = float(n_full * c_wave) / max(1e-9, rate_full)
    if rem == 0:
        t_tail = 0.0
    else:
        m_max = math.ceil(rem / s_sm)
        rate_heavy = min(1.0, float(m_max * nwarps) / max(1e-9, w_min_sm))
        t_tail = float(m_max * s_sm) / max(1e-9, rate_heavy)
    eff_lt = t_ideal / max(1e-9, t_full + t_tail)
    return rate_full, eff_sm, eff_full, min(1.0, max(0.0, eff_lt))


def compute_tail_wave_efficiency(
    arch: str,
    quant: str,
    rows_m: int,
    cols_k: int,
    batch_size: int = 1,
    *,
    is_moe: bool = False,
    active_experts: int = 1,
    ilp_requests_per_warp: float = 2.0,
    regs_per_thread_override: int | None = None,
    eval_split_k: bool = True,
    split_k_trigger_eff: float = 0.88,
    min_k_per_split: int = 1024,
) -> TailWaveResult:
    """Compute zero-new-parameter Little's Law straggler-tail wave efficiency (wave_eff_LT).

    Reuses the exact Little's Law w_min formula from predict_instruction_roofline and
    normalizes by steady-state full-wave rate so steady-state eta_occ is never double-counted.
    Also quantifies deterministic scratch-reduced split-K headroom in mmvq.cu for N_SM >= 16.
    """
    if arch not in GPU_ARCH_SPECS:
        raise ValueError(f"Unknown GPU arch {arch!r}; expected one of {sorted(GPU_ARCH_SPECS)}")
    if quant not in QUANT_KERNEL_SPECS:
        raise ValueError(f"Unknown quant {quant!r}; expected one of {sorted(QUANT_KERNEL_SPECS)}")
    if ilp_requests_per_warp <= 0.0:
        raise ValueError("ilp_requests_per_warp must be positive")

    gpu = GPU_ARCH_SPECS[arch]
    qk = QUANT_KERNEL_SPECS[quant]
    m_int = max(1, int(rows_m))
    k_int = max(1, int(cols_k))
    b_int = max(1, int(batch_size))

    nblocks, nwarps, rpb, small_k = compute_mmvq_launch_geometry(
        arch, quant, m_int, k_int, b_int, is_moe=is_moe, active_experts=active_experts
    )
    regs = int(regs_per_thread_override) if regs_per_thread_override is not None else qk.mmvq_regs_per_thread
    active_warps = compute_active_warps_per_sm(gpu, regs, qk.mmvq_smem_per_block, nwarps * 32)
    b_sm = max(1, active_warps // max(1, nwarps))
    c_wave = gpu.sm_count * b_sm
    w_min_sm = _compute_w_min_per_sm(gpu, ilp_requests_per_warp=ilp_requests_per_warp)

    rate_full, eff_sm, eff_full, eff_lt = _wave_eff_lt_for_blocks(nblocks, nwarps, gpu, b_sm, w_min_sm)

    best_s = 1
    best_eff = eff_lt
    if (
        eval_split_k
        and not is_moe
        and not qk.is_floating_point
        and gpu.sm_count >= 16
        and eff_lt < float(split_k_trigger_eff)
        and k_int >= 2 * int(min_k_per_split)
    ):
        weight_bytes = max(1.0, (float(m_int) * float(k_int) / float(qk.block_weights)) * float(qk.block_bytes))
        for s_cand in (2, 3, 4, 6, 8):
            if k_int // s_cand < int(min_k_per_split):
                continue
            _, _, _, eff_s = _wave_eff_lt_for_blocks(nblocks * s_cand, nwarps, gpu, b_sm, w_min_sm)
            # Deterministic L2-resident FP32 partial-sum buffer + 1% fixup epilogue overhead
            reduction_bytes = 4.0 * float(m_int) * float(b_int) * float(s_cand + 1)
            eff_net = eff_s * (weight_bytes / (weight_bytes + reduction_bytes)) * 0.99
            if eff_net > best_eff * 1.01:
                best_eff = eff_net
                best_s = s_cand

    gain_pct = 100.0 * (best_eff / max(1e-9, eff_lt) - 1.0)
    return TailWaveResult(
        arch=gpu.arch,
        quant=qk.quant,
        batch_size=b_int,
        rows_m=m_int,
        cols_k=k_int,
        nblocks=nblocks,
        nwarps=nwarps,
        rows_per_block=rpb,
        small_k=small_k,
        blocks_per_sm=b_sm,
        c_wave=c_wave,
        w_min_per_sm=round(w_min_sm, 2),
        rate_full=round(rate_full, 4),
        wave_eff_sm=round(eff_sm, 4),
        wave_eff_full=round(eff_full, 4),
        wave_eff_lt=round(eff_lt, 4),
        split_k_recommended=(best_s > 1),
        split_k_factor=best_s,
        wave_eff_lt_split_k=round(best_eff, 4),
        split_k_gain_pct=round(gain_pct, 2),
    )


def compute_model_tail_wave_summary(
    arch: str,
    matrices: Sequence[MatrixShapeSpec],
    batch_size: int = 1,
    *,
    ilp_requests_per_warp: float = 2.0,
    eval_split_k: bool = True,
    split_k_trigger_eff: float = 0.88,
) -> dict[str, Any]:
    """Aggregate byte-weighted harmonic mean tail-wave efficiency across a model's matrices."""
    if not matrices:
        raise ValueError("matrices must be non-empty")
    tot_bytes = 0.0
    t_sm = 0.0
    t_full = 0.0
    t_lt = 0.0
    t_sk = 0.0
    split_k_bytes = 0.0
    per_matrix: list[dict[str, Any]] = []

    for mat in matrices:
        nb = float(max(1, int(mat.n_bytes)))
        tw = compute_tail_wave_efficiency(
            arch,
            mat.quant,
            mat.rows_m,
            mat.cols_k,
            batch_size=batch_size,
            is_moe=mat.is_moe,
            active_experts=mat.active_experts,
            ilp_requests_per_warp=ilp_requests_per_warp,
            eval_split_k=eval_split_k,
            split_k_trigger_eff=split_k_trigger_eff,
        )
        tot_bytes += nb
        t_sm += nb / max(1e-9, tw.wave_eff_sm)
        t_full += nb / max(1e-9, tw.wave_eff_full)
        t_lt += nb / max(1e-9, tw.wave_eff_lt)
        t_sk += nb / max(1e-9, tw.wave_eff_lt_split_k)
        if tw.split_k_recommended:
            split_k_bytes += nb
        row = asdict(tw)
        row["name"] = mat.name
        row["n_bytes"] = int(mat.n_bytes)
        per_matrix.append(row)

    eff_sm = tot_bytes / max(1e-9, t_sm)
    eff_full = tot_bytes / max(1e-9, t_full)
    eff_lt = tot_bytes / max(1e-9, t_lt)
    eff_sk = tot_bytes / max(1e-9, t_sk)
    return {
        "arch": arch,
        "batch_size": max(1, int(batch_size)),
        "total_bytes": int(tot_bytes),
        "wave_eff_sm": round(eff_sm, 4),
        "wave_eff_full": round(eff_full, 4),
        "wave_eff_lt": round(eff_lt, 4),
        "wave_eff_lt_split_k": round(eff_sk, 4),
        "split_k_gain_pct": round(100.0 * (eff_sk / max(1e-9, eff_lt) - 1.0), 2),
        "split_k_byte_share_pct": round(100.0 * split_k_bytes / max(1.0, tot_bytes), 2),
        "matrices": per_matrix,
    }


def predict_instruction_roofline(
    arch: str,
    quant: str,
    batch_size: int = 1,
    *,
    ilp_requests_per_warp: float = 2.0,
    use_skip_inactive_j: bool = True,
    overlap_norm_p: float = 4.0,
    use_lsu_pipe: bool = True,
    mmq_regs_override: int | None = None,
    mmq_lsu_dot_scale: float = 1.0,
    matrix_rows: int | None = None,
    matrix_cols: int | None = None,
    bw_peak_gbps_override: float | None = None,
    vram_latency_ns_override: float | None = None,
) -> InstructionRooflineResult:
    """Derive memory-bandwidth attainment eta_q(B) via 3-pipe MEM+ALU+LSU Instruction Roofline."""
    if arch not in GPU_ARCH_SPECS:
        raise ValueError(f"Unknown GPU arch {arch!r}; expected one of {sorted(GPU_ARCH_SPECS)}")
    if quant not in QUANT_KERNEL_SPECS:
        raise ValueError(f"Unknown quant {quant!r}; expected one of {sorted(QUANT_KERNEL_SPECS)}")
    b_int = max(1, int(batch_size))
    if ilp_requests_per_warp <= 0.0 or overlap_norm_p <= 0.0 or mmq_lsu_dot_scale <= 0.0:
        raise ValueError("ilp_requests_per_warp, overlap_norm_p, and mmq_lsu_dot_scale must be positive")

    gpu = GPU_ARCH_SPECS[arch]
    if bw_peak_gbps_override is not None or vram_latency_ns_override is not None:
        from dataclasses import replace as _dc_replace

        bw_ovr = float(bw_peak_gbps_override) if bw_peak_gbps_override is not None else gpu.bw_peak_gbps
        lat_ovr = float(vram_latency_ns_override) if vram_latency_ns_override is not None else gpu.vram_latency_ns
        if bw_ovr <= 0.0 or lat_ovr <= 0.0:
            raise ValueError("bw_peak_gbps_override and vram_latency_ns_override must be positive")
        gpu = _dc_replace(gpu, bw_peak_gbps=bw_ovr, vram_latency_ns=lat_ovr)
    qk = QUANT_KERNEL_SPECS[quant]

    warp_rate = gpu.fp_warp_inst_per_cycle_per_sm if qk.is_floating_point else gpu.int_warp_inst_per_cycle_per_sm
    wips_peak = gpu.sm_count * warp_rate * gpu.clock_ghz
    wips_eff = wips_peak * gpu.issue_efficiency
    i_ridge_peak = wips_peak / gpu.bw_peak_gbps
    i_ridge_eff = wips_eff / gpu.bw_peak_gbps

    wips_lsu_eff = gpu.sm_count * gpu.lsu_warp_inst_per_cycle_per_sm * gpu.clock_ghz * gpu.issue_efficiency
    i_ridge_lsu_eff = wips_lsu_eff / gpu.bw_peak_gbps

    # Select MMVQ (B=1) vs tiled SMEM MMQ (B>=2) execution regime
    if b_int == 1:
        regime = "GEMV_FP32" if qk.is_floating_point else "MMVQ_B1"
        total_inst = qk.mmvq_load_addr_inst + qk.mmvq_unpack_inst + qk.mmvq_dp4a_fma_inst
        i_inst = total_inst / qk.bytes_per_warp_mmvq
        i_lsu = qk.mmvq_lsu_inst / qk.bytes_per_warp_mmvq
        unpack_share_pct = 100.0 * qk.mmvq_unpack_inst / max(1e-9, total_inst)
        regs = qk.mmvq_regs_per_thread
        smem = qk.mmvq_smem_per_block
        # Match mmvq.cu:662-674: Turing sm_75 uses 2 warps (64t) for Q4_K/Q6_K at B=1, else 4 warps (128t).
        tpb = 64 if (arch == "sm_75" and quant in ("Q4_K", "Q6_K")) else qk.mmvq_threads_per_block
        eta_coalesce = qk.coalesce_eff_128b if gpu.coalesce_sector_bytes >= 128 else qk.coalesce_eff_32b
    else:
        regime = "MMQ_TILED"
        tile_j = 8 if b_int <= 8 else (16 if b_int <= 16 else (32 if b_int <= 32 else 64))
        j_eff = (
            min(float(tile_j), float(b_int) + 0.35 * float(tile_j - b_int))
            if use_skip_inactive_j
            else float(tile_j)
        )
        # Under U4b skip_inactive_j, skipped warps issue zero LDS instructions into the SM LSU pipe.
        j_eff_lsu = min(float(tile_j), float(b_int)) if use_skip_inactive_j else float(tile_j)
        dot_scale = 0.25 if (gpu.has_tensor_cores and b_int >= 8) else 1.0
        dot_inst = j_eff * qk.mmq_dot_inst_per_byte_per_col * dot_scale
        i_inst = qk.mmq_stage_inst_per_byte + dot_inst
        i_lsu = qk.mmq_lsu_stage_inst_per_byte + (
            j_eff_lsu * qk.mmq_lsu_dot_inst_per_byte_per_col * dot_scale * float(mmq_lsu_dot_scale)
        )
        # Staging includes bit-unpacking into SMEM tiles on quantized types
        unpack_share_pct = 0.0 if qk.is_floating_point else (100.0 * (0.65 * qk.mmq_stage_inst_per_byte) / max(1e-9, i_inst))
        regs = int(mmq_regs_override) if mmq_regs_override is not None else qk.mmq_regs_per_thread
        smem = qk.mmq_smem_per_block
        tpb = qk.mmq_threads_per_block
        # Aligned 32b/128b tiled SMEM loaders coalesce better than B=1 strided MMVQ;
        # unaligned 34B Q8_0 (LDG.E.CI.U16 via get_int_b2) does not receive the +0.06 bonus.
        base_coal = qk.coalesce_eff_128b if gpu.coalesce_sector_bytes >= 128 else qk.coalesce_eff_32b
        eta_coalesce = min(1.0, base_coal + (0.06 if qk.mmq_aligned_loader else 0.0))

    active_warps = compute_active_warps_per_sm(gpu, regs, smem, tpb)
    w_min = _compute_w_min_per_sm(gpu, ilp_requests_per_warp=ilp_requests_per_warp)
    eta_occ = min(1.0, float(active_warps) / max(1e-9, w_min))

    eta_mem_ceiling = gpu.dram_controller_eff * eta_coalesce * eta_occ
    r_inst_headroom = i_ridge_eff / max(1e-9, i_inst)
    eta_inst_ceiling = min(1.0, r_inst_headroom)
    r_lsu_headroom = i_ridge_lsu_eff / max(1e-9, i_lsu)
    eta_lsu_ceiling = min(1.0, r_lsu_headroom)

    p = float(overlap_norm_p)
    if use_lsu_pipe:
        eta_roofline_min = min(eta_mem_ceiling, eta_inst_ceiling, eta_lsu_ceiling)
        eta_pred = (eta_mem_ceiling ** (-p) + r_inst_headroom ** (-p) + r_lsu_headroom ** (-p)) ** (-1.0 / p)
    else:
        eta_roofline_min = min(eta_mem_ceiling, eta_inst_ceiling)
        eta_pred = (eta_mem_ceiling ** (-p) + r_inst_headroom ** (-p)) ** (-1.0 / p)
    eta_pred = min(eta_roofline_min, max(0.0, eta_pred))

    # Identify dominant bottleneck across MEM, ALU/DP4A, and LSU pipelines
    lsu_dominant = use_lsu_pipe and (r_lsu_headroom < r_inst_headroom) and (r_lsu_headroom < eta_mem_ceiling)
    if lsu_dominant:
        primary_limiter = "LSU_PIPE_BOUND"
    elif r_inst_headroom < eta_mem_ceiling:
        primary_limiter = "DEQUANT_INSTRUCTION_BOUND" if unpack_share_pct >= 25.0 else "INSTRUCTION_BOUND"
    elif eta_occ < 0.90:
        primary_limiter = "OCCUPANCY_LATENCY_BOUND"
    elif eta_coalesce < 0.92:
        primary_limiter = "MEMORY_COALESCING_BOUND"
    else:
        primary_limiter = "MEMORY_BW_BOUND"

    wave_eff = 1.0
    if matrix_rows is not None and matrix_cols is not None:
        tw = compute_tail_wave_efficiency(
            arch,
            quant,
            matrix_rows,
            matrix_cols,
            batch_size=b_int,
            ilp_requests_per_warp=ilp_requests_per_warp,
            eval_split_k=False,
        )
        wave_eff = tw.wave_eff_lt
    eta_with_wave = eta_pred * wave_eff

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
        wips_lsu_eff_gwips=round(wips_lsu_eff, 3),
        i_ridge_lsu_eff=round(i_ridge_lsu_eff, 5),
        i_lsu_warp_per_byte=round(i_lsu, 5),
        r_lsu_headroom=round(r_lsu_headroom, 3),
        eta_lsu_ceiling=round(eta_lsu_ceiling, 3),
        wave_eff_lt=round(wave_eff, 4),
        eta_pred_with_wave=round(eta_with_wave, 3),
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
