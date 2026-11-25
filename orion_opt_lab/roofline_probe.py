"""Portable Multi-Hardware Roofline Probe and Decode Ceiling Predictor.

Supports:
  - Calibrated target hardware profiles: Workstation Orion (ThinkPad P52 sm_61),
    RTX 3090 (sm_86), AMD Strix Halo 128 GB (gfx1151 UMA), and Lenovo Yoga 7 6800U.
  - Zero-load live hardware detection (--detect-only): safe to run even during
    active inference benchmarks (reads sysfs/procfs and lightweight metadata only).
  - Explicit idle-only STREAM-style host memory bandwidth probe (--bench-mem).
  - Model-vs-Hardware roofline calculator combining GGUF inspection output with
    hardware bus ceilings (B=1 decode tok/s, MoE speculative break-even tau_min,
    VRAM residency strategy).
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .wsp_inspect import expected_unique_experts


@dataclass
class HardwareProfile:
    name: str
    description: str
    architecture_class: str  # discrete_cuda, discrete_rocm, uma_rocm_vulkan, cpu_only
    cpu_model: str
    cpu_cores: int
    cpu_isa: list[str]
    host_ram_mib: int
    host_mem_bw_gbs: float
    gpu_name: str
    gpu_arch: str
    gpu_vram_mib: int
    gpu_usable_vram_mib: int
    gpu_mem_bw_gbs: float
    gpu_fp32_tflops: float
    gpu_int8_or_fp16_tops: float
    pcie_bw_gbs: float
    is_unified_memory: bool = False
    notes: list[str] = field(default_factory=list)


BUILTIN_PROFILES: dict[str, HardwareProfile] = {
    "orion-p52": HardwareProfile(
        name="orion-p52",
        description="Workstation Orion (2018 Lenovo ThinkPad P52: i7-8850H + Quadro P1000 Mobile)",
        architecture_class="discrete_cuda",
        cpu_model="Intel Core i7-8850H",
        cpu_cores=6,
        cpu_isa=["AVX2", "FMA", "F16C"],
        host_ram_mib=31836,
        host_mem_bw_gbs=36.71,
        gpu_name="NVIDIA Quadro P1000 Mobile",
        gpu_arch="sm_61",
        gpu_vram_mib=4031,
        gpu_usable_vram_mib=3900,
        gpu_mem_bw_gbs=82.39,
        gpu_fp32_tflops=1.55,
        gpu_int8_or_fp16_tops=6.22,
        pcie_bw_gbs=13.03,
        is_unified_memory=False,
        notes=[
            "Measured Orion ceilings: GDDR5 82.39 GB/s, DDR4 36.71 GB/s, PCIe Gen3 x16 13.03 GB/s.",
            "Hard safety cap: Peak VRAM < 3900 MiB and VmSwap == 0 kB.",
            "sm_61 has native __dp4a INT8 dot4, NO Tensor Cores, slow F2F.F32.F16 (1/4 rate).",
        ],
    ),
    "rtx-3090": HardwareProfile(
        name="rtx-3090",
        description="Desktop RTX 3090 24 GB (Ampere sm_86, GDDR6X)",
        architecture_class="discrete_cuda",
        cpu_model="Desktop x86_64 Host",
        cpu_cores=8,
        cpu_isa=["AVX2", "FMA", "F16C"],
        host_ram_mib=65536,
        host_mem_bw_gbs=50.0,
        gpu_name="NVIDIA GeForce RTX 3090",
        gpu_arch="sm_86",
        gpu_vram_mib=24576,
        gpu_usable_vram_mib=23000,
        gpu_mem_bw_gbs=820.0,  # Realistic sustained (~88% of 936.2 GB/s peak)
        gpu_fp32_tflops=35.6,
        gpu_int8_or_fp16_tops=142.0,
        pcie_bw_gbs=24.0,
        is_unified_memory=False,
        notes=[
            "Sustained GDDR6X ~800-850 GB/s (peak 936.2 GB/s); FP16/BF16 Tensor Cores active.",
            "Sweet spot: full GPU residency up to 32B-35B Q4_K / 24B Q6_K + fast FA + speculative decoding.",
        ],
    ),
    "strix-halo-128g": HardwareProfile(
        name="strix-halo-128g",
        description="AMD Ryzen AI Max+ 395 Strix Halo 128 GB UMA (gfx1151 RDNA 3.5)",
        architecture_class="uma_rocm_vulkan",
        cpu_model="AMD Ryzen AI Max+ 395 (Zen 5)",
        cpu_cores=16,
        cpu_isa=["AVX2", "FMA", "F16C", "AVX512F", "AVX512_VNNI", "AVX512_BF16"],
        host_ram_mib=131072,
        host_mem_bw_gbs=215.0,  # Realistic sustained out of 256 GB/s LPDDR5X-8000
        gpu_name="AMD Radeon 8060S (Strix Halo 40 CU)",
        gpu_arch="gfx1151",
        gpu_vram_mib=114688,  # Up to ~96-112 GiB GTT/UMA under Linux kernel params
        gpu_usable_vram_mib=106000,
        gpu_mem_bw_gbs=215.0,
        gpu_fp32_tflops=23.0,
        gpu_int8_or_fp16_tops=59.0,
        pcie_bw_gbs=215.0,  # Zero-copy unified LPDDR5X pool
        is_unified_memory=True,
        notes=[
            "Linux GRUB recommended: amdgpu.gttsize + ttm.pages_limit for 96-112 GiB GPU pool.",
            "Unified ~215 GB/s sustained bus: huge sparse MoE models (70B-235B active 3B-12B) shine here.",
            "Compare ROCm (HIP/rocWMMA) vs Vulkan (RADV) per model for best prefill vs decode.",
        ],
    ),
    "yoga7-6800u": HardwareProfile(
        name="yoga7-6800u",
        description="Lenovo Yoga 7 14ARB7 (82QF: Ryzen 7 6800U + Radeon 680M, 16 GB soldered LPDDR5)",
        architecture_class="uma_rocm_vulkan",
        cpu_model="AMD Ryzen 7 6800U",
        cpu_cores=8,
        cpu_isa=["AVX2", "FMA", "F16C"],
        host_ram_mib=16384,
        host_mem_bw_gbs=58.0,
        gpu_name="AMD Radeon 680M (RDNA 2 12 CU)",
        gpu_arch="gfx1035",
        gpu_vram_mib=9216,  # Windows 11 WDDM ~8-9.5 GB shared GPU budget
        gpu_usable_vram_mib=8200,
        gpu_mem_bw_gbs=58.0,
        gpu_fp32_tflops=3.38,
        gpu_int8_or_fp16_tops=6.76,
        pcie_bw_gbs=58.0,
        is_unified_memory=True,
        notes=[
            "16 GB soldered LPDDR5-6400 (non-upgradable); keep models <= 7B-9B Q4_K_M on Vulkan.",
        ],
    ),
}


def detect_host_hardware(bench_mem: bool = False) -> dict[str, Any]:
    """Detect local CPU, RAM, swap, hugepages, PCIe, and GPU topology without stressing the system."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": "unknown",
        "logical_cpus": os.cpu_count() or 1,
        "cpu_isa": [],
        "ram_total_mib": 0,
        "ram_available_mib": 0,
        "swap_used_mib": 0,
        "thp_mode": "unknown",
        "gpus": [],
        "host_mem_bench_gbs": None,
    }

    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        txt = cpuinfo.read_text(encoding="utf-8", errors="ignore")
        for line in txt.splitlines():
            if line.startswith("model name") and info["cpu_model"] == "unknown":
                info["cpu_model"] = line.split(":", 1)[1].strip()
            if line.startswith("flags") and not info["cpu_isa"]:
                flags = set(line.split(":", 1)[1].strip().split())
                wanted = ["avx2", "fma", "f16c", "avx512f", "avx512_vnni", "avx512_bf16", "amx_tile"]
                info["cpu_isa"] = [f.upper() for f in wanted if f in flags]

    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        kv: dict[str, int] = {}
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                kv[parts[0].rstrip(":")] = int(parts[1])
        info["ram_total_mib"] = kv.get("MemTotal", 0) // 1024
        info["ram_available_mib"] = kv.get("MemAvailable", 0) // 1024
        swap_tot = kv.get("SwapTotal", 0)
        swap_free = kv.get("SwapFree", 0)
        info["swap_used_mib"] = max(0, (swap_tot - swap_free) // 1024)

    thp = Path("/sys/kernel/mm/transparent_hugepage/enabled")
    if thp.exists():
        info["thp_mode"] = thp.read_text(encoding="utf-8", errors="ignore").strip()

    # Lightweight NVIDIA probe (metadata query only, does not allocate CUDA context)
    if shutil.which("nvidia-smi"):
        try:
            res = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,memory.used,pcie.link.gen.current,pcie.link.width.current",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if res.returncode == 0:
                for line in res.stdout.strip().splitlines():
                    cols = [c.strip() for c in line.split(",")]
                    if len(cols) >= 5:
                        info["gpus"].append(
                            {
                                "vendor": "NVIDIA",
                                "name": cols[0],
                                "vram_total_mib": int(cols[1]) if cols[1].isdigit() else cols[1],
                                "vram_used_mib": int(cols[2]) if cols[2].isdigit() else cols[2],
                                "pcie_gen": cols[3],
                                "pcie_width": cols[4],
                            }
                        )
        except Exception:
            pass

    # Lightweight AMD sysfs probe (works on Strix Halo / RDNA / Vega without rocminfo load)
    drm = Path("/sys/class/drm")
    if drm.exists():
        for card in sorted(drm.glob("card[0-9]/device")):
            vendor_f = card / "vendor"
            if vendor_f.exists() and vendor_f.read_text(errors="ignore").strip().lower() == "0x1002":
                vram_tot = card / "mem_info_vram_total"
                gtt_tot = card / "mem_info_gtt_total"
                info["gpus"].append(
                    {
                        "vendor": "AMD",
                        "device_path": str(card),
                        "vram_total_mib": int(vram_tot.read_text().strip()) // (1024 * 1024) if vram_tot.exists() else None,
                        "gtt_total_mib": int(gtt_tot.read_text().strip()) // (1024 * 1024) if gtt_tot.exists() else None,
                    }
                )

    if bench_mem:
        info["host_mem_bench_gbs"] = benchmark_host_memory_gbs()

    return info


def benchmark_host_memory_gbs(array_mib: int = 128, repeats: int = 5) -> float:
    """Explicit idle-only NumPy STREAM-copy/triad bandwidth probe (GB/s)."""
    n_floats = (array_mib * 1024 * 1024) // 8
    a = np.ones(n_floats, dtype=np.float64)
    b = np.full(n_floats, 2.0, dtype=np.float64)
    c = np.empty(n_floats, dtype=np.float64)
    # Warmup
    np.copyto(c, a)
    best_gbs = 0.0
    bytes_moved = 2.0 * n_floats * 8.0  # read a + write c
    for _ in range(repeats):
        t0 = time.perf_counter()
        np.copyto(c, a)
        dt = time.perf_counter() - t0
        if dt > 0:
            best_gbs = max(best_gbs, (bytes_moved / dt) / 1e9)
    # Keep b referenced so compiler/GC cannot optimize away allocation realism
    _ = float(b[0] + c[0])
    return round(best_gbs, 2)


def estimate_active_bytes_per_token(inspect_report: dict[str, Any]) -> dict[str, Any]:
    """Estimate active weight bytes read per B=1 decode token (Dense vs Sparse MoE)."""
    total_bytes = int(inspect_report.get("total_tensor_bytes", 0))
    arch = inspect_report.get("arch_summary", {})
    n_exp = int(arch.get("expert_count") or 0)
    k_act = int(arch.get("expert_used_count") or 0)

    if n_exp <= 1 or k_act <= 0:
        return {
            "mode": "dense",
            "total_weight_mib": round(total_bytes / (1024**2), 2),
            "active_weight_mib": round(total_bytes / (1024**2), 2),
            "active_fraction": 1.0,
        }

    # Approximate shared non-expert fraction (~15% for typical sparse MoEs, refine if expert tensors present)
    shared_frac = 0.15
    expert_frac = 1.0 - shared_frac
    active_frac = min(1.0, shared_frac + expert_frac * (k_act / float(n_exp)))
    active_bytes = total_bytes * active_frac
    return {
        "mode": "sparse_moe",
        "expert_count": n_exp,
        "expert_used_count": k_act,
        "total_weight_mib": round(total_bytes / (1024**2), 2),
        "active_weight_mib": round(active_bytes / (1024**2), 2),
        "active_fraction": round(active_frac, 4),
    }


def predict_roofline(inspect_report: dict[str, Any], profile: HardwareProfile) -> dict[str, Any]:
    """Compute hardware-specific B=1 decode ceiling, placement strategy, and speculative cliff."""
    active = estimate_active_bytes_per_token(inspect_report)
    total_mib = float(active["total_weight_mib"])
    active_gb = (float(active["active_weight_mib"]) * 1024.0 * 1024.0) / 1e9

    # Reserve ~8% (bounded to 512..2048 MiB) for q8_0 KV cache + compute scratch
    kv_reserve_mib = min(2048.0, max(512.0, profile.gpu_usable_vram_mib * 0.08))
    fit_budget_mib = max(256.0, profile.gpu_usable_vram_mib - kv_reserve_mib)

    if total_mib <= fit_budget_mib:
        placement = "FULL_GPU_RESIDENT" if not profile.is_unified_memory else "FULL_UMA_GPU_RESIDENT"
        effective_bw_gbs = profile.gpu_mem_bw_gbs
    elif total_mib <= (profile.host_ram_mib * 0.85):
        placement = "HYBRID_GPU_ATTENTION_CPU_MOE" if active["mode"] == "sparse_moe" else "HYBRID_LAYER_SPLIT"
        # Shared layers (~15-35%) on GPU + remaining active weights streamed from host RAM
        gpu_share = min(0.65, max(0.15, fit_budget_mib / max(1.0, total_mib)))
        gpu_time = (active_gb * gpu_share) / max(1.0, profile.gpu_mem_bw_gbs)
        cpu_time = (active_gb * (1.0 - gpu_share)) / max(1.0, profile.host_mem_bw_gbs)
        effective_bw_gbs = active_gb / max(1e-9, gpu_time + cpu_time)
    else:
        placement = "EXCEEDS_HOST_RAM_NEEDS_NVME_STREAMING"
        effective_bw_gbs = 5.0  # Rough Gen4 NVMe direct streaming placeholder

    # 85% realistic bandwidth utilization ceiling (Orion empirically reaches 80-90%)
    peak_tok_s = (effective_bw_gbs / active_gb) if active_gb > 1e-6 else 0.0
    realistic_tok_s = peak_tok_s * 0.85

    spec_cliff: dict[str, Any] = {}
    if active["mode"] == "sparse_moe":
        n_exp = int(active["expert_count"])
        k_act = int(active["expert_used_count"])
        for bk in (2, 4, 8):
            u = expected_unique_experts(n_exp, k_act, bk)
            fanout_mult = u / float(k_act)
            spec_cliff[f"K={bk}"] = {
                "expected_unique_experts": round(u, 2),
                "weight_traffic_multiplier": round(fanout_mult, 2),
                "min_accepted_tokens_for_breakeven": round(fanout_mult, 2),
            }
    else:
        spec_cliff["dense_note"] = (
            "Dense model: K=4 verification reads 1.0x weights (amortizes memory wall up to ridge point)."
        )

    recs: list[str] = []
    if profile.gpu_arch == "sm_61":
        recs.append("Use __dp4a Q8_0/Q4_0 kernels, avoid F16 SMEM F2F paths, enforce VRAM < 3900 MiB & VmSwap = 0.")
    elif profile.gpu_arch == "sm_86":
        recs.append("Enable FlashAttention (-fa on), Tensor Core FP16/MMQ paths, and full GPU offload where feasible.")
    elif profile.gpu_arch == "gfx1151":
        recs.append("Benchmark both ROCm (HIP/rocWMMA) and Vulkan (RADV); allocate >=96 GiB UMA GTT pool in Linux.")
    if placement == "HYBRID_GPU_ATTENTION_CPU_MOE":
        recs.append("Use GPU MoE Expert Cache (S3-FIFO/ClassLRU) + adaptive speculative gating (W2/W4).")

    return {
        "hardware_profile": profile.name,
        "gpu_arch": profile.gpu_arch,
        "placement_strategy": placement,
        "model_active_summary": active,
        "effective_bus_bw_gbs": round(effective_bw_gbs, 2),
        "theoretical_b1_decode_tok_s": round(peak_tok_s, 2),
        "realistic_b1_decode_tok_s": round(realistic_tok_s, 2),
        "speculative_cliff": spec_cliff,
        "recommendations": recs,
    }


def profile_to_dict(profile: HardwareProfile) -> dict[str, Any]:
    return asdict(profile)
