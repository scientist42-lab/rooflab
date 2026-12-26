"""Portable Multi-Hardware Roofline Probe and Decode Ceiling Predictor.

Supports:
  - Calibrated target hardware profiles: ThinkPad P52 (sm_61),
    RTX 3090 (sm_86), AMD Strix Halo 128 GB (gfx1151 UMA), and Lenovo Yoga 7 6800U.
  - Zero-load live hardware detection (--detect-only): safe to run even during
    active inference benchmarks (reads sysfs/procfs and lightweight metadata only).
  - Explicit idle-only STREAM-style host memory bandwidth probe (--bench-mem).
  - Model-vs-Hardware roofline calculator combining GGUF inspection output with
    hardware bus ceilings (B=1 decode tok/s, MoE speculative break-even tau_min,
    VRAM residency strategy).
"""

from __future__ import annotations

import ctypes
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from .instruction_roofline import GPU_ARCH_SPECS
from .windows_host import collect_windows_host_info, is_windows_system
from .wsp_inspect import expected_unique_experts

NVML_FI_DEV_MEMORY_TEMP: int = 82


class _NvmlValue(ctypes.Union):
    _fields_ = [
        ("dVal", ctypes.c_double),
        ("uiVal", ctypes.c_uint),
        ("ulVal", ctypes.c_ulong),
        ("ullVal", ctypes.c_ulonglong),
        ("sllVal", ctypes.c_longlong),
        ("siVal", ctypes.c_int),
        ("usVal", ctypes.c_ushort),
    ]


class _NvmlFieldValue(ctypes.Structure):
    _fields_ = [
        ("fieldId", ctypes.c_uint),
        ("scopeId", ctypes.c_uint),
        ("timestamp", ctypes.c_longlong),
        ("latencyUsec", ctypes.c_longlong),
        ("valueType", ctypes.c_int),
        ("nvmlReturn", ctypes.c_int),
        ("value", _NvmlValue),
    ]


class _NvmlBAR1Memory(ctypes.Structure):
    _fields_ = [
        ("bar1Total", ctypes.c_ulonglong),
        ("bar1Free", ctypes.c_ulonglong),
        ("bar1Used", ctypes.c_ulonglong),
    ]


def _decode_nvml_field_numeric(fv: _NvmlFieldValue) -> float | None:
    if int(fv.nvmlReturn) != 0:
        return None
    vtype = int(fv.valueType)
    if vtype == 0:
        val = float(fv.value.dVal)
        return val if math.isfinite(val) else None
    if vtype == 1:
        return float(fv.value.uiVal)
    if vtype == 2:
        return float(fv.value.ulVal)
    if vtype == 3:
        return float(fv.value.ullVal)
    if vtype == 4:
        return float(fv.value.sllVal)
    if vtype == 5:
        return float(fv.value.siVal)
    if vtype == 6:
        return float(fv.value.usVal)
    return None


def probe_nvml_device_telemetry(
    device_index: int = 0,
    *,
    lib_loader: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Read-only NVML C-API helper querying Field 82 memory temp, P-state, and BAR1.

    Returns graceful ``None`` fields with ``available=False`` when NVML is absent
    or unsupported (never allocates a CUDA context and never crashes on non-NVIDIA hosts).
    """
    out: dict[str, Any] = {
        "available": False,
        "device_index": int(device_index),
        "memory_temp_c": None,
        "pstate": None,
        "pstate_label": None,
        "mem_clock_mhz": None,
        "max_mem_clock_mhz": None,
        "power_limit_w": None,
        "default_power_limit_w": None,
        "max_power_limit_w": None,
        "bar1_total_mib": None,
        "bar1_used_mib": None,
        "bar1_free_mib": None,
        "rebar_enabled": None,
    }
    loader = lib_loader or ctypes.CDLL
    lib: Any = None
    if sys.platform == "win32":
        lib_candidates = ("nvml.dll", "libnvidia-ml.so.1", "libnvidia-ml.so")
    else:
        lib_candidates = ("libnvidia-ml.so.1", "libnvidia-ml.so", "nvml.dll")
    for libname in lib_candidates:
        try:
            lib = loader(libname)
            if lib is not None:
                break
        except OSError:
            lib = None
        except Exception:
            lib = None
    if lib is None:
        return out

    initialized = False
    try:
        init_fn = getattr(lib, "nvmlInit_v2", None) or getattr(lib, "nvmlInit", None)
        if init_fn is None or init_fn() != 0:
            return out
        initialized = True

        get_h = getattr(lib, "nvmlDeviceGetHandleByIndex_v2", None) or getattr(
            lib, "nvmlDeviceGetHandleByIndex", None
        )
        if get_h is None:
            return out
        handle = ctypes.c_void_p()
        if get_h(ctypes.c_uint(int(device_index)), ctypes.byref(handle)) != 0:
            return out

        out["available"] = True

        # 1. NVML_FI_DEV_MEMORY_TEMP (Field 82) for GDDR6X/GDDR7/HBM junction monitoring
        fv_fn = getattr(lib, "nvmlDeviceGetFieldValues", None)
        if fv_fn is not None:
            try:
                fvs = (_NvmlFieldValue * 1)()
                fvs[0].fieldId = NVML_FI_DEV_MEMORY_TEMP
                if fv_fn(handle, ctypes.c_int(1), fvs) == 0:
                    mem_t = _decode_nvml_field_numeric(fvs[0])
                    if mem_t is not None and 0.0 < mem_t < 200.0:
                        out["memory_temp_c"] = round(mem_t, 1)
            except Exception:
                pass

        # 2. Performance state (P0..P15) to detect P2 memory-clock clamping
        ps_fn = getattr(lib, "nvmlDeviceGetPerformanceState", None)
        if ps_fn is not None:
            try:
                pstate_c = ctypes.c_int(-1)
                if ps_fn(handle, ctypes.byref(pstate_c)) == 0 and 0 <= int(pstate_c.value) <= 32:
                    ps_val = int(pstate_c.value)
                    out["pstate"] = ps_val
                    out["pstate_label"] = f"P{ps_val}"
            except Exception:
                pass

        # 3. BAR1 aperture size (ReBAR detection: > 512 MiB vs legacy 256 MiB window)
        bar1_fn = getattr(lib, "nvmlDeviceGetBAR1MemoryInfo", None)
        if bar1_fn is not None:
            try:
                bar1 = _NvmlBAR1Memory()
                if bar1_fn(handle, ctypes.byref(bar1)) == 0 and int(bar1.bar1Total) > 0:
                    mib = 1024.0 * 1024.0
                    tot_mib = round(float(bar1.bar1Total) / mib, 2)
                    used_mib = round(float(bar1.bar1Used) / mib, 2)
                    free_mib = round(float(bar1.bar1Free) / mib, 2)
                    out["bar1_total_mib"] = tot_mib
                    out["bar1_used_mib"] = used_mib
                    out["bar1_free_mib"] = free_mib
                    out["rebar_enabled"] = bool(tot_mib > 512.0)
            except Exception:
                pass

        # 4. Active vs max memory clock (detect CUDA Force P2 clamping without allocating a context)
        clk_fn = getattr(lib, "nvmlDeviceGetClockInfo", None)
        max_clk_fn = getattr(lib, "nvmlDeviceGetMaxClockInfo", None)
        if clk_fn is not None:
            try:
                clk_val = ctypes.c_uint(0)
                if clk_fn(handle, ctypes.c_int(2), ctypes.byref(clk_val)) == 0 and int(clk_val.value) > 0:
                    out["mem_clock_mhz"] = float(int(clk_val.value))
            except Exception:
                pass
        if max_clk_fn is not None:
            try:
                max_clk_val = ctypes.c_uint(0)
                if max_clk_fn(handle, ctypes.c_int(2), ctypes.byref(max_clk_val)) == 0 and int(max_clk_val.value) > 0:
                    out["max_mem_clock_mhz"] = float(int(max_clk_val.value))
            except Exception:
                pass

        # 5. Power management limit vs board default TDP (detect sub-TDP caps)
        pl_fn = getattr(lib, "nvmlDeviceGetPowerManagementLimit", None)
        def_pl_fn = getattr(lib, "nvmlDeviceGetPowerManagementDefaultLimit", None)
        cons_pl_fn = getattr(lib, "nvmlDeviceGetPowerManagementLimitConstraints", None)
        if pl_fn is not None:
            try:
                pl_mw = ctypes.c_uint(0)
                if pl_fn(handle, ctypes.byref(pl_mw)) == 0 and int(pl_mw.value) > 0:
                    out["power_limit_w"] = round(float(int(pl_mw.value)) / 1000.0, 2)
            except Exception:
                pass
        if def_pl_fn is not None:
            try:
                def_mw = ctypes.c_uint(0)
                if def_pl_fn(handle, ctypes.byref(def_mw)) == 0 and int(def_mw.value) > 0:
                    out["default_power_limit_w"] = round(float(int(def_mw.value)) / 1000.0, 2)
            except Exception:
                pass
        if cons_pl_fn is not None:
            try:
                min_mw = ctypes.c_uint(0)
                max_mw = ctypes.c_uint(0)
                if cons_pl_fn(handle, ctypes.byref(min_mw), ctypes.byref(max_mw)) == 0 and int(max_mw.value) > 0:
                    out["max_power_limit_w"] = round(float(int(max_mw.value)) / 1000.0, 2)
            except Exception:
                pass
    except Exception:
        return out
    finally:
        if initialized:
            shut_fn = getattr(lib, "nvmlShutdown", None)
            if shut_fn is not None:
                try:
                    shut_fn()
                except Exception:
                    pass
    return out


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
        description="2018 Lenovo ThinkPad P52 (i7-8850H + Quadro P1000 Mobile)",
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
            "Measured ThinkPad P52 ceilings: GDDR5 82.39 GB/s, DDR4 36.71 GB/s, PCIe Gen3 x16 13.03 GB/s.",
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
            "Linux GRUB recommended: ttm.pages_limit + ttm.page_pool_size (legacy: amdgpu.gttsize) for 96-112 GiB GPU pool.",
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
    "apple-silicon-uma": HardwareProfile(
        name="apple-silicon-uma",
        description="Apple Silicon M3/M4 Max 64 GB UMA (Metal unified memory)",
        architecture_class="uma_apple_metal",
        cpu_model="Apple Silicon ARM64",
        cpu_cores=16,
        cpu_isa=["NEON", "DOTPROD", "FP16", "AMX"],
        host_ram_mib=65536,
        host_mem_bw_gbs=400.0,
        gpu_name="Apple Silicon GPU (40-core Metal UMA)",
        gpu_arch="apple_metal_uma",
        gpu_vram_mib=49152,
        gpu_usable_vram_mib=46080,
        gpu_mem_bw_gbs=400.0,
        gpu_fp32_tflops=14.2,
        gpu_int8_or_fp16_tops=28.4,
        pcie_bw_gbs=400.0,
        is_unified_memory=True,
        notes=[
            "Apple Silicon Metal default wired GPU working set is ~75% of unified RAM.",
            "Unified 400 GB/s LPDDR5X bus: full UMA residency (-ngl 99 -fa on --no-mmap) is optimal.",
        ],
    ),
    "cpu-only": HardwareProfile(
        name="cpu-only",
        description="Generic Multi-Core CPU-Only Host (no discrete or integrated GPU offload)",
        architecture_class="cpu_only",
        cpu_model="Generic x86_64/ARM64 CPU",
        cpu_cores=8,
        cpu_isa=["AVX2", "FMA", "F16C"],
        host_ram_mib=32768,
        host_mem_bw_gbs=42.0,
        gpu_name="None (CPU-only)",
        gpu_arch="cpu",
        gpu_vram_mib=0,
        gpu_usable_vram_mib=0,
        gpu_mem_bw_gbs=0.0,
        gpu_fp32_tflops=0.0,
        gpu_int8_or_fp16_tops=0.0,
        pcie_bw_gbs=0.0,
        is_unified_memory=False,
        notes=[
            "CPU-only host: bind -t to physical cores, enable THP, and use Q4_K/Q4_0 for DDR bandwidth.",
        ],
    ),
}

PROFILE_ALIASES: dict[str, str] = {
    "p52": "orion-p52",
    "orion": "orion-p52",
    "orion-p52": "orion-p52",
    "orion-p52-p1000": "orion-p52",
    "p1000": "orion-p52",
    "rtx3090": "rtx-3090",
    "rtx-3090": "rtx-3090",
    "rtx-3090-24g": "rtx-3090",
    "3090": "rtx-3090",
    "strix-halo": "strix-halo-128g",
    "strix-halo-128g": "strix-halo-128g",
    "strix": "strix-halo-128g",
    "gfx1151": "strix-halo-128g",
    "yoga7": "yoga7-6800u",
    "yoga7-6800u": "yoga7-6800u",
    "apple": "apple-silicon-uma",
    "apple-silicon": "apple-silicon-uma",
    "apple-silicon-uma": "apple-silicon-uma",
    "apple-metal": "apple-silicon-uma",
    "metal": "apple-silicon-uma",
    "cpu": "cpu-only",
    "cpu-only": "cpu-only",
}


def resolve_profile_name(name: str) -> str:
    """Resolve friendly hardware profile aliases into canonical BUILTIN_PROFILES keys."""
    key = str(name or "").strip().lower()
    if key in PROFILE_ALIASES:
        return PROFILE_ALIASES[key]
    if key in BUILTIN_PROFILES:
        return key
    raise ValueError(
        f"Unknown hardware profile {name!r}. Valid options: "
        + ", ".join(sorted(BUILTIN_PROFILES.keys()))
        + " (aliases: p52, rtx3090, strix-halo, apple, cpu)."
    )


def _read_int_file(path: Path) -> int | None:
    if not path.exists():
        return None
    try:
        raw = path.read_text(encoding="utf-8", errors="ignore").strip()
        if not raw:
            return None
        return int(raw.split()[0], 0)
    except Exception:
        return None


def _run_probe_cmd(
    cmd: list[str],
    *,
    cmd_runner: Callable[..., Any] | None = None,
    timeout: float = 3.0,
) -> tuple[int, str]:
    runner = cmd_runner or subprocess.run
    try:
        try:
            res = runner(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        except TypeError:
            res = runner(cmd)
        if isinstance(res, tuple):
            rc = int(res[0]) if len(res) >= 1 else 1
            out = str(res[1]) if len(res) >= 2 and res[1] is not None else ""
            return rc, out
        rc = int(getattr(res, "returncode", 1))
        out = str(getattr(res, "stdout", "") or "")
        return rc, out
    except Exception:
        return 1, ""


def _parse_int_opt(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    s = str(raw).strip()
    if not s or s.startswith("["):
        return None
    try:
        val = float(s)
    except (TypeError, ValueError):
        return None
    return int(round(val)) if math.isfinite(val) else None


def _parse_float_opt(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    s = str(raw).strip()
    if not s or s.startswith("["):
        return None
    try:
        val = float(s)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def estimate_pcie_unidir_gbps(
    pcie_gen: Any,
    pcie_width: Any,
    *,
    pcie_gen_max: Any = None,
    pstate: Any = None,
    fallback: float = 13.0,
) -> float:
    """Estimate sustained pinned unidirectional PCIe DMA BW (GB/s) from link gen & lane width.

    When an idle GPU ASPM state drops link generation to Gen1 while max link generation
    is >= 3 (e.g. P8 idle Gen1 x4 on a Gen3 x4 slot), use active link generation `gen_max`
    alongside current physical width so decode/D2H latency matches active inference load.
    """
    gen = _parse_int_opt(pcie_gen)
    gen_max = _parse_int_opt(pcie_gen_max)
    width = _parse_int_opt(pcie_width)
    ps = _parse_int_opt(pstate)
    if gen is None and gen_max is None and width is None:
        return round(float(fallback), 2)
    eff_gen = gen if (gen is not None and gen > 0) else (gen_max or 3)
    if gen == 1 and gen_max is not None and gen_max >= 3 and (ps is None or ps >= 3):
        eff_gen = gen_max
    eff_width = max(1, min(16, int(width if (width is not None and width > 0) else 16)))
    # Sustained pinned DMA per lane (~81-83% wire protocol efficiency)
    per_lane_gbps = {
        1: 0.21,
        2: 0.42,
        3: 0.8125,
        4: 1.5625,
        5: 3.125,
        6: 6.25,
    }.get(eff_gen, 0.8125 if eff_gen <= 3 else 1.5625)
    return round(max(0.2, per_lane_gbps * float(eff_width)), 2)


def query_nvidia_smi_telemetry_extra(
    cmd_runner: Callable[..., Any] | None = None,
) -> dict[int, dict[str, Any]]:
    """Query GPU UUID, P-state, memory clocks, and current/max PCIe link telemetry."""
    if cmd_runner is None and not shutil.which("nvidia-smi"):
        return {}
    rc, out = _run_probe_cmd(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,pstate,clocks.current.memory,clocks.max.memory,"
            "pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max",
            "--format=csv,noheader,nounits",
        ],
        cmd_runner=cmd_runner,
    )
    if rc != 0 or not out.strip():
        return {}
    parsed: dict[int, dict[str, Any]] = {}
    for row_idx, line in enumerate(out.strip().splitlines()):
        cols = [c.strip() for c in line.split(",")]
        if len(cols) < 9:
            continue
        idx = _parse_int_opt(cols[0])
        if idx is None:
            idx = row_idx
        ps_raw = cols[2].upper()
        if not ps_raw.startswith("P") and not ps_raw.isdigit():
            continue
        ps_int = _parse_int_opt(ps_raw[1:]) if ps_raw.startswith("P") else _parse_int_opt(ps_raw)
        parsed[idx] = {
            "index": idx,
            "uuid": cols[1] if cols[1] and not cols[1].startswith("[") else None,
            "pstate": ps_int,
            "pstate_label": f"P{ps_int}" if ps_int is not None else None,
            "mem_clock_mhz": _parse_float_opt(cols[3]),
            "max_mem_clock_mhz": _parse_float_opt(cols[4]),
            "pcie_gen": _parse_int_opt(cols[5]) or cols[5],
            "pcie_gen_max": _parse_int_opt(cols[6]),
            "pcie_width": _parse_int_opt(cols[7]) or cols[7],
            "pcie_width_max": _parse_int_opt(cols[8]),
        }
    return parsed


def _parse_mib_int(raw: str) -> int | None:
    s = str(raw or "").strip()
    if not s or s.startswith("["):
        return None
    try:
        val = float(s)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val) or val < 0.0:
        return None
    return int(round(val))


def _parse_ttm_parameters(
    ttm_root: Path,
    ram_total_mib: int,
    has_amd_gpu: bool,
) -> tuple[dict[str, Any], list[str]]:
    """Read Linux /sys/module/ttm/parameters/{pages_limit,page_pool_size} and check 50% RAM floor."""
    ttm_info: dict[str, Any] = {
        "present": False,
        "pages_limit_pages": None,
        "pages_limit_mib": None,
        "pages_limit_default": False,
        "page_pool_size_pages": None,
        "page_pool_size_mib": None,
        "below_half_ram": False,
        "recommended_gttsize_mib": None,
        "recommended_pages_limit": None,
    }
    warnings: list[str] = []
    if not ttm_root.exists():
        return ttm_info, warnings

    pages_limit = _read_int_file(ttm_root / "pages_limit")
    page_pool = _read_int_file(ttm_root / "page_pool_size")
    if pages_limit is None and page_pool is None:
        return ttm_info, warnings

    ttm_info["present"] = True
    if pages_limit is not None and pages_limit > 0:
        ttm_info["pages_limit_pages"] = int(pages_limit)
        ttm_info["pages_limit_mib"] = int((pages_limit * 4096) // (1024 * 1024))
    elif pages_limit == 0:
        ttm_info["pages_limit_pages"] = 0
        ttm_info["pages_limit_default"] = True
        if ram_total_mib > 0:
            ttm_info["pages_limit_mib"] = int(ram_total_mib * 0.50)
    if page_pool is not None and page_pool >= 0:
        ttm_info["page_pool_size_pages"] = int(page_pool)
        ttm_info["page_pool_size_mib"] = int((page_pool * 4096) // (1024 * 1024))

    pl_mib = ttm_info["pages_limit_mib"]
    if ttm_info["pages_limit_default"]:
        # pages_limit == 0 selects the Linux kernel default 50% RAM cap.
        if ram_total_mib > 0:
            reserve_mib = min(16384, max(4096, int(ram_total_mib * 0.15)))
            rec_gtt_mib = max(4096, ((ram_total_mib - reserve_mib) // 1024) * 1024)
            rec_pages = int((rec_gtt_mib * 1024 * 1024) // 4096)
        else:
            rec_gtt_mib = 110592
            rec_pages = 28311552
        ttm_info["recommended_gttsize_mib"] = rec_gtt_mib
        ttm_info["recommended_pages_limit"] = rec_pages
        if has_amd_gpu:
            cap_s = f"~{pl_mib} MiB of {ram_total_mib} MiB RAM" if (pl_mib is not None and ram_total_mib > 0) else "50% of system RAM"
            warnings.append(
                f"AMD UMA/GTT cap at Linux default 50% RAM: ttm.pages_limit=0 ({cap_s}). "
                f"Fix in GRUB_CMDLINE_LINUX: ttm.pages_limit={rec_pages} ttm.page_pool_size={rec_pages} (legacy kernel: amdgpu.gttsize={rec_gtt_mib})"
            )
    elif pl_mib is not None and ram_total_mib > 0 and pl_mib < int(ram_total_mib * 0.50):
        ttm_info["below_half_ram"] = True
        # Target ~85% of RAM (keeping >= 12-16 GiB for Linux OS + page cache)
        reserve_mib = min(16384, max(4096, int(ram_total_mib * 0.15)))
        rec_gtt_mib = max(4096, ((ram_total_mib - reserve_mib) // 1024) * 1024)
        rec_pages = int((rec_gtt_mib * 1024 * 1024) // 4096)
        ttm_info["recommended_gttsize_mib"] = rec_gtt_mib
        ttm_info["recommended_pages_limit"] = rec_pages
        if has_amd_gpu:
            pct = (100.0 * pl_mib) / float(max(1, ram_total_mib))
            warnings.append(
                f"AMD UMA/GTT cap low: ttm.pages_limit={pl_mib} MiB ({pct:.1f}% of {ram_total_mib} MiB RAM < 50%). "
                f"Fix in GRUB_CMDLINE_LINUX: ttm.pages_limit={rec_pages} ttm.page_pool_size={rec_pages} (legacy kernel: amdgpu.gttsize={rec_gtt_mib})"
            )
    return ttm_info, warnings


def detect_host_hardware(
    bench_mem: bool = False,
    *,
    drm_root: str | Path | None = None,
    ttm_root: str | Path | None = None,
    proc_root: str | Path | None = None,
    cmd_runner: Callable[..., Any] | None = None,
    which_fn: Callable[[str], str | None] | None = None,
    system_name: str | None = None,
    nvml_probe_fn: Callable[[int], dict[str, Any]] | None = None,
    windows_probe_fn: Callable[[], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Detect local CPU, RAM, swap, hugepages, PCIe, TTM/GTT, and multi-vendor GPU topology."""
    sys_name = (system_name or platform.system()).strip().lower()
    is_win_mode = is_windows_system(sys_name) and proc_root is None and drm_root is None and ttm_root is None
    win_adapters: list[dict[str, Any]] = []
    which = which_fn or shutil.which
    proc_base = Path(proc_root) if proc_root is not None else Path("/proc")
    drm_base = Path(drm_root) if drm_root is not None else Path("/sys/class/drm")
    ttm_base = Path(ttm_root) if ttm_root is not None else Path("/sys/module/ttm/parameters")

    info: dict[str, Any] = {
        "platform": f"{sys_name} {platform.machine()}" if system_name else platform.platform(),
        "system": sys_name,
        "machine": platform.machine(),
        "cpu_model": "unknown",
        "logical_cpus": os.cpu_count() or 1,
        "physical_cores": 0,
        "cpu_isa": [],
        "ram_total_mib": 0,
        "ram_available_mib": 0,
        "swap_used_mib": None,
        "thp_mode": "unknown",
        "gpus": [],
        "ttm": {},
        "vulkan": {"available": False, "devices": [], "drivers": []},
        "backends_detected": {
            "cuda": False,
            "rocm": False,
            "amd_smi": False,
            "rocm_smi": False,
            "vulkan": False,
            "vulkan_radv": False,
            "metal": False,
        },
        "os_warnings": [],
        "host_mem_bench_gbs": None,
    }

    # --- CPU / RAM / THP detection ---
    if sys_name == "darwin":
        rc_b, brand = _run_probe_cmd(["sysctl", "-n", "machdep.cpu.brand_string"], cmd_runner=cmd_runner)
        if rc_b == 0 and brand.strip():
            info["cpu_model"] = brand.strip()
        rc_m, mem_s = _run_probe_cmd(["sysctl", "-n", "hw.memsize"], cmd_runner=cmd_runner)
        if rc_m == 0 and mem_s.strip().isdigit():
            total_mib = int(mem_s.strip()) // (1024 * 1024)
            info["ram_total_mib"] = total_mib
            info["ram_available_mib"] = int(total_mib * 0.80)
        rc_p, phys_s = _run_probe_cmd(["sysctl", "-n", "hw.physicalcpu"], cmd_runner=cmd_runner)
        if rc_p == 0 and phys_s.strip().isdigit():
            info["physical_cores"] = int(phys_s.strip())
        rc_l, log_s = _run_probe_cmd(["sysctl", "-n", "hw.logicalcpu"], cmd_runner=cmd_runner)
        if rc_l == 0 and log_s.strip().isdigit():
            info["logical_cpus"] = int(log_s.strip())
        rc_sw, sw_s = _run_probe_cmd(["sysctl", "-n", "vm.swapusage"], cmd_runner=cmd_runner)
        if rc_sw == 0 and sw_s.strip():
            m_sw = re.search(r"used\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGTP]?)(?:i?B)?", sw_s, re.IGNORECASE)
            if m_sw:
                sw_val = float(m_sw.group(1))
                sw_unit = (m_sw.group(2) or "M").upper()
                sw_mult = {"K": 1.0 / 1024.0, "M": 1.0, "G": 1024.0, "T": 1024.0 * 1024.0, "P": 1024.0 ** 3}.get(sw_unit, 1.0)
                if math.isfinite(sw_val) and sw_val >= 0.0:
                    info["swap_used_mib"] = max(0, int(round(sw_val * sw_mult)))
        wired_limit_mb: int | None = None
        rc_wl, wl_s = _run_probe_cmd(["sysctl", "-n", "iogpu.wired_limit_mb"], cmd_runner=cmd_runner)
        if rc_wl == 0 and wl_s.strip():
            wl_parsed = _parse_mib_int(wl_s)
            if wl_parsed is not None:
                wired_limit_mb = wl_parsed
                info["iogpu_wired_limit_mb"] = wl_parsed
        if "apple" in info["cpu_model"].lower() or platform.machine().lower() in ("arm64", "aarch64"):
            info["cpu_isa"] = ["NEON", "DOTPROD", "FP16", "AMX"]
            info["backends_detected"]["metal"] = True
            ram_mib = int(info["ram_total_mib"] or 0)
            if wired_limit_mb is not None and wired_limit_mb > 0:
                wired_mib: int | None = wired_limit_mb
            elif ram_mib > 0:
                wired_mib = int(ram_mib * 0.75)
            else:
                wired_mib = None
            info["gpus"].append(
                {
                    "vendor": "Apple",
                    "name": f"{info['cpu_model']} Metal GPU" if info["cpu_model"] != "unknown" else "Apple Silicon Metal GPU",
                    "arch": "apple_metal_uma",
                    "is_uma": True,
                    "vram_total_mib": wired_mib,
                    "vram_used_mib": 0 if wired_mib is not None else None,
                    "vram_free_mib": wired_mib,
                }
            )
    elif is_win_mode:
        win_info = (
            dict(windows_probe_fn() or {})
            if windows_probe_fn is not None
            else collect_windows_host_info(
                cmd_runner=cmd_runner,
                allow_live=(cmd_runner is None and which_fn is None),
            )
        )
        if win_info.get("cpu_model"):
            info["cpu_model"] = str(win_info["cpu_model"])
        if win_info.get("logical_cpus"):
            info["logical_cpus"] = int(win_info["logical_cpus"])
        if win_info.get("physical_cores"):
            info["physical_cores"] = int(win_info["physical_cores"])
        if win_info.get("cpu_isa"):
            info["cpu_isa"] = list(win_info["cpu_isa"])
        if win_info.get("ram_total_mib"):
            info["ram_total_mib"] = int(win_info["ram_total_mib"])
        if win_info.get("ram_available_mib") is not None:
            info["ram_available_mib"] = int(win_info["ram_available_mib"])
        if win_info.get("swap_used_mib") is not None:
            info["swap_used_mib"] = int(win_info["swap_used_mib"])
        for opt_k in ("commit_limit_mib", "commit_used_mib", "power_plan", "power_plan_name", "power_plan_guid"):
            if win_info.get(opt_k) is not None:
                info[opt_k] = win_info[opt_k]
        win_adapters = [dict(a) for a in (win_info.get("display_adapters") or []) if isinstance(a, dict)]
    else:
        cpuinfo = proc_base / "cpuinfo"
        if cpuinfo.exists():
            txt = cpuinfo.read_text(encoding="utf-8", errors="ignore")
            phys_pairs: set[tuple[str, str]] = set()
            cur_phys = "0"
            cpu_cores_field = 0
            logical_seen = 0
            for line in txt.splitlines():
                low = line.lower()
                if low.startswith("processor"):
                    logical_seen += 1
                elif low.startswith("model name") and info["cpu_model"] == "unknown":
                    info["cpu_model"] = line.split(":", 1)[1].strip()
                elif low.startswith("physical id"):
                    cur_phys = line.split(":", 1)[1].strip()
                elif low.startswith("core id"):
                    phys_pairs.add((cur_phys, line.split(":", 1)[1].strip()))
                elif low.startswith("cpu cores") and cpu_cores_field == 0:
                    val_s = line.split(":", 1)[1].strip()
                    if val_s.isdigit():
                        cpu_cores_field = int(val_s)
                elif low.startswith("flags") and not info["cpu_isa"]:
                    flags = set(line.split(":", 1)[1].strip().split())
                    wanted = ["avx2", "fma", "f16c", "avx512f", "avx512_vnni", "avx512_bf16", "amx_tile"]
                    info["cpu_isa"] = [f.upper() for f in wanted if f in flags]
            if logical_seen > 0:
                info["logical_cpus"] = logical_seen
            if phys_pairs:
                info["physical_cores"] = len(phys_pairs)
            elif cpu_cores_field > 0:
                info["physical_cores"] = cpu_cores_field

        meminfo = proc_base / "meminfo"
        if meminfo.exists():
            kv: dict[str, int] = {}
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    kv[parts[0].rstrip(":")] = int(parts[1])
            info["ram_total_mib"] = kv.get("MemTotal", 0) // 1024
            info["ram_available_mib"] = kv.get("MemAvailable", 0) // 1024
            if "SwapTotal" in kv and "SwapFree" in kv:
                info["swap_used_mib"] = max(0, (kv["SwapTotal"] - kv["SwapFree"]) // 1024)

        thp = Path("/sys/kernel/mm/transparent_hugepage/enabled")
        if proc_root is None and thp.exists():
            info["thp_mode"] = thp.read_text(encoding="utf-8", errors="ignore").strip()

    if info["physical_cores"] <= 0:
        info["physical_cores"] = max(1, int(info["logical_cpus"]) // 2 if int(info["logical_cpus"]) >= 2 else 1)

    if info["swap_used_mib"] is not None and int(info["swap_used_mib"]) > 0:
        if is_win_mode:
            info["os_warnings"].append(
                f"Windows committed memory exceeds physical RAM by {info['swap_used_mib']} MiB (pagefile spill). "
                "Close memory-heavy apps before benchmarking for deterministic memory timing."
            )
        else:
            info["os_warnings"].append(
                f"Host swap is non-zero ({info['swap_used_mib']} MiB used). Clear swap before benchmarking for deterministic memory timing."
            )

    # --- Lightweight NVIDIA probe (metadata query only, does not allocate CUDA context) ---
    if which("nvidia-smi"):
        rc_nv, out_nv = _run_probe_cmd(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,compute_cap,pcie.link.gen.current,pcie.link.width.current",
                "--format=csv,noheader,nounits",
            ],
            cmd_runner=cmd_runner,
        )
        if rc_nv == 0 and out_nv.strip():
            info["backends_detected"]["cuda"] = True
            smi_extra = query_nvidia_smi_telemetry_extra(cmd_runner=cmd_runner)
            for nv_idx, line in enumerate(out_nv.strip().splitlines()):
                cols = [c.strip() for c in line.split(",")]
                nv_extra: dict[str, Any] = {}
                if nvml_probe_fn is not None:
                    try:
                        nv_extra = dict(nvml_probe_fn(nv_idx) or {})
                    except Exception:
                        nv_extra = {}
                elif cmd_runner is None and which_fn is None:
                    nv_extra = probe_nvml_device_telemetry(nv_idx)
                extra_row = smi_extra.get(nv_idx) or {}
                nv_fields = {
                    "index": nv_idx,
                    "uuid": nv_extra.get("uuid") or extra_row.get("uuid"),
                    "memory_temp_c": nv_extra.get("memory_temp_c"),
                    "pstate": nv_extra.get("pstate") if nv_extra.get("pstate") is not None else extra_row.get("pstate"),
                    "pstate_label": nv_extra.get("pstate_label") or extra_row.get("pstate_label"),
                    "mem_clock_mhz": extra_row.get("mem_clock_mhz"),
                    "max_mem_clock_mhz": extra_row.get("max_mem_clock_mhz"),
                    "pcie_gen_max": extra_row.get("pcie_gen_max"),
                    "pcie_width_max": extra_row.get("pcie_width_max"),
                    "bar1_total_mib": nv_extra.get("bar1_total_mib"),
                    "bar1_used_mib": nv_extra.get("bar1_used_mib"),
                    "bar1_free_mib": nv_extra.get("bar1_free_mib"),
                    "rebar_enabled": nv_extra.get("rebar_enabled"),
                }
                if len(cols) >= 7:
                    v_tot = _parse_mib_int(cols[1])
                    v_used = _parse_mib_int(cols[2])
                    v_free = _parse_mib_int(cols[3])
                    if v_free is None and v_tot is not None and v_used is not None:
                        v_free = max(0, v_tot - v_used)
                    cc_raw = cols[4]
                    cc_maj, cc_min, arch_s = 0, 0, ""
                    m_cc = re.match(r"^(\d+)\.(\d+)$", cc_raw)
                    if m_cc:
                        cc_maj, cc_min = int(m_cc.group(1)), int(m_cc.group(2))
                        arch_s = f"sm_{cc_maj}{cc_min}"
                    info["gpus"].append(
                        {
                            "vendor": "NVIDIA",
                            "name": cols[0],
                            "arch": arch_s,
                            "cc_major": cc_maj,
                            "cc_minor": cc_min,
                            "is_uma": False,
                            "vram_total_mib": v_tot,
                            "vram_used_mib": v_used,
                            "vram_free_mib": v_free,
                            "pcie_gen": cols[5],
                            "pcie_width": cols[6],
                            **nv_fields,
                        }
                    )
                elif len(cols) >= 5:
                    v_tot = _parse_mib_int(cols[1])
                    v_used = _parse_mib_int(cols[2])
                    v_free = max(0, v_tot - v_used) if (v_tot is not None and v_used is not None) else None
                    info["gpus"].append(
                        {
                            "vendor": "NVIDIA",
                            "name": cols[0],
                            "is_uma": False,
                            "vram_total_mib": v_tot,
                            "vram_used_mib": v_used,
                            "vram_free_mib": v_free,
                            "pcie_gen": cols[3],
                            "pcie_width": cols[4],
                            **nv_fields,
                        }
                    )

    # --- Lightweight AMD sysfs probe (VRAM + GTT total/used/free without allocating GPU context) ---
    amd_indices: list[int] = []
    if drm_base.exists():
        for card in sorted(drm_base.glob("card[0-9]*/device")):
            vendor_f = card / "vendor"
            if vendor_f.exists() and vendor_f.read_text(encoding="utf-8", errors="ignore").strip().lower() == "0x1002":
                vram_tot_b = _read_int_file(card / "mem_info_vram_total")
                vram_used_b = _read_int_file(card / "mem_info_vram_used")
                gtt_tot_b = _read_int_file(card / "mem_info_gtt_total")
                gtt_used_b = _read_int_file(card / "mem_info_gtt_used")
                vram_tot = (vram_tot_b // (1024 * 1024)) if vram_tot_b is not None else None
                vram_used = (vram_used_b // (1024 * 1024)) if vram_used_b is not None else None
                vram_free = max(0, vram_tot - vram_used) if (vram_tot is not None and vram_used is not None) else None
                gtt_tot = (gtt_tot_b // (1024 * 1024)) if gtt_tot_b is not None else None
                gtt_used = (gtt_used_b // (1024 * 1024)) if gtt_used_b is not None else None
                gtt_free = max(0, gtt_tot - gtt_used) if (gtt_tot is not None and gtt_used is not None) else None
                prod_f = card / "product_name"
                prod_name = prod_f.read_text(encoding="utf-8", errors="ignore").strip() if prod_f.is_file() else ""
                dev_id_f = card / "device"
                pci_dev_id = dev_id_f.read_text(encoding="utf-8", errors="ignore").strip().lower() if dev_id_f.is_file() else ""
                is_uma_amd = bool(
                    gtt_tot is not None
                    and gtt_tot >= 8192
                    and (vram_tot is None or vram_tot <= 16384 or gtt_tot >= vram_tot)
                )
                amd_indices.append(len(info["gpus"]))
                info["gpus"].append(
                    {
                        "vendor": "AMD",
                        "name": prod_name or "AMD Radeon GPU",
                        "card": card.parent.name,
                        "arch": "",
                        "pci_device_id": pci_dev_id,
                        "is_uma": is_uma_amd,
                        "vram_total_mib": vram_tot,
                        "vram_used_mib": vram_used,
                        "vram_free_mib": vram_free,
                        "gtt_total_mib": gtt_tot,
                        "gtt_used_mib": gtt_used,
                        "gtt_free_mib": gtt_free,
                    }
                )

    # --- AMD ROCm CLI enrichment (amd-smi / rocm-smi / rocminfo) ---
    if which("amd-smi"):
        info["backends_detected"]["amd_smi"] = True
        info["backends_detected"]["rocm"] = True
    if which("rocm-smi"):
        info["backends_detected"]["rocm_smi"] = True
        info["backends_detected"]["rocm"] = True
    if which("rocminfo"):
        rc_ri, out_ri = _run_probe_cmd(["rocminfo"], cmd_runner=cmd_runner)
        if rc_ri == 0 and out_ri:
            gfx_matches = re.findall(r"\b(gfx[0-9a-f]{3,5})\b", out_ri.lower())
            mkt_matches = [m.strip() for m in re.findall(r"Marketing Name:\s*(.+)", out_ri) if "cpu" not in m.lower() and "ryzen" not in m.lower()]
            if gfx_matches:
                info["backends_detected"]["rocm"] = True
                if amd_indices:
                    for idx_pos, g_idx in enumerate(amd_indices):
                        gfx = gfx_matches[min(idx_pos, len(gfx_matches) - 1)]
                        info["gpus"][g_idx]["arch"] = gfx
                        if gfx in ("gfx1151", "gfx1035", "gfx1103"):
                            info["gpus"][g_idx]["is_uma"] = True
                        if mkt_matches and info["gpus"][g_idx]["name"] == "AMD Radeon GPU":
                            info["gpus"][g_idx]["name"] = mkt_matches[min(idx_pos, len(mkt_matches) - 1)]
                else:
                    gfx = gfx_matches[0]
                    info["gpus"].append(
                        {
                            "vendor": "AMD",
                            "name": mkt_matches[0] if mkt_matches else f"AMD Radeon ({gfx})",
                            "arch": gfx,
                            "is_uma": gfx in ("gfx1151", "gfx1035", "gfx1103"),
                            "vram_total_mib": None,
                            "vram_used_mib": None,
                            "vram_free_mib": None,
                            "gtt_total_mib": None,
                            "gtt_used_mib": None,
                            "gtt_free_mib": None,
                        }
                    )
                    amd_indices.append(len(info["gpus"]) - 1)

    # --- Windows registry display-adapter fallback for AMD/Intel (or driverless NVIDIA) ---
    if win_adapters:
        present_vendors = {str(g.get("vendor") or "").upper() for g in info["gpus"]}
        for adapter in win_adapters:
            ad_vendor = str(adapter.get("vendor") or "").upper()
            if ad_vendor in present_vendors:
                continue
            info["gpus"].append(adapter)
            if ad_vendor == "AMD":
                amd_indices.append(len(info["gpus"]) - 1)

    # --- Linux TTM parameters check (/sys/module/ttm/parameters/pages_limit & page_pool_size) ---
    if not is_win_mode:
        ttm_info, ttm_warns = _parse_ttm_parameters(ttm_base, int(info["ram_total_mib"]), has_amd_gpu=bool(amd_indices))
        info["ttm"] = ttm_info
        info["os_warnings"].extend(ttm_warns)

    # --- Vulkan summary probe (RADV / NVIDIA / Apple MoltenVK) ---
    if which("vulkaninfo"):
        rc_vk, out_vk = _run_probe_cmd(["vulkaninfo", "--summary"], cmd_runner=cmd_runner)
        if rc_vk == 0 and out_vk:
            vk_devs = [m.strip() for m in re.findall(r"deviceName\s*=\s*(.+)", out_vk)]
            vk_drvs = [m.strip() for m in re.findall(r"(?:driverID|driverName)\s*=\s*(.+)", out_vk)]
            low_vk = out_vk.lower()
            has_radv = ("radv" in low_vk) or ("mesa_radv" in low_vk)
            info["vulkan"] = {
                "available": True,
                "devices": vk_devs,
                "drivers": vk_drvs,
                "has_radv": has_radv,
            }
            info["backends_detected"]["vulkan"] = True
            info["backends_detected"]["vulkan_radv"] = has_radv
            # Enrich AMD GPU name from vulkaninfo if generic
            if amd_indices and vk_devs:
                for g_idx in amd_indices:
                    if info["gpus"][g_idx]["name"] == "AMD Radeon GPU":
                        for dname in vk_devs:
                            if any(k in dname.lower() for k in ("radeon", "amd", "gfx", "8060s", "8050s", "strix")):
                                info["gpus"][g_idx]["name"] = dname
                                break

    if bench_mem:
        info["host_mem_bench_gbs"] = benchmark_host_memory_gbs()

    return info


def _classify_topology_class(profile: HardwareProfile) -> str:
    if profile.architecture_class == "cpu_only" or profile.gpu_vram_mib <= 0 or profile.gpu_arch == "cpu":
        return "cpu_only"
    if profile.is_unified_memory:
        if "apple" in profile.gpu_arch.lower() or "metal" in profile.gpu_arch.lower() or profile.architecture_class == "uma_apple_metal":
            return "uma_apple_metal"
        return "uma_amd_apu"
    if profile.gpu_arch.startswith("gfx") or profile.architecture_class == "discrete_rocm":
        return "discrete_rocm"
    return "discrete_cuda"


def _is_strix_halo_apu(garch: str, gname_low: str, cpu_model_low: str, pci_id: str) -> bool:
    """Strictly match AMD Strix Halo (gfx1151) using explicit hardware markers only."""
    if garch == "gfx1151":
        return True
    combined = f"{gname_low} {cpu_model_low}"
    if any(tok in combined for tok in ("strix halo", "strix-halo", "radeon 8060s", "8060s", "radeon 8050s", "8050s", "ai max")):
        return True
    pci_clean = pci_id.lower().strip()
    if pci_clean.startswith("0x"):
        pci_clean = pci_clean[2:]
    return bool(pci_clean == "1586" or re.search(r"(?<![0-9a-f])(?:0x)?1586(?![0-9a-f])", pci_id.lower()))


def _select_primary_gpu(gpus: list[dict[str, Any]]) -> dict[str, Any]:
    """Select active GPU: honor CUDA_VISIBLE_DEVICES if set, else prefer largest discrete VRAM."""
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if raw:
        sel = raw.split(",")[0].strip()
        if sel and sel not in ("-1", "NoDevFiles", "void"):
            for idx, g in enumerate(gpus):
                gid = str(g.get("uuid") or "").strip()
                gidx = g.get("index", idx)
                if sel == gid or (sel.isdigit() and int(sel) == int(gidx)):
                    return g
    return max(
        gpus,
        key=lambda g: (
            0 if g.get("is_uma") else 1,
            float(g.get("vram_total_mib") or 0.0),
        ),
    )


def _profile_from_detected_host(host_info: dict[str, Any]) -> tuple[HardwareProfile, str]:
    """Map live detected host_info into a calibrated HardwareProfile (with live RAM/VRAM/GTT)."""
    gpus = host_info.get("gpus") or []
    ram_mib = max(4096, int(host_info.get("ram_total_mib") or 32768))
    phys_cores = max(1, int(host_info.get("physical_cores") or host_info.get("logical_cpus") or 4))
    cpu_model = str(host_info.get("cpu_model") or "Host CPU")
    cpu_isa = list(host_info.get("cpu_isa") or ["AVX2"])
    bench_bw = host_info.get("host_mem_bench_gbs")

    if not gpus:
        base = BUILTIN_PROFILES["cpu-only"]
        est_bw = float(bench_bw) if (bench_bw and float(bench_bw) > 2.0) else base.host_mem_bw_gbs
        return (
            HardwareProfile(
                name="detected-cpu-only",
                description=f"Detected CPU-Only Host ({cpu_model}, {phys_cores}C)",
                architecture_class="cpu_only",
                cpu_model=cpu_model,
                cpu_cores=phys_cores,
                cpu_isa=cpu_isa,
                host_ram_mib=ram_mib,
                host_mem_bw_gbs=round(est_bw, 2),
                gpu_name="None (CPU-only)",
                gpu_arch="cpu",
                gpu_vram_mib=0,
                gpu_usable_vram_mib=0,
                gpu_mem_bw_gbs=0.0,
                gpu_fp32_tflops=0.0,
                gpu_int8_or_fp16_tops=0.0,
                pcie_bw_gbs=0.0,
                is_unified_memory=False,
                notes=list(base.notes),
            ),
            "cpu-only",
        )

    # Pick primary GPU (prefer CUDA_VISIBLE_DEVICES pin, then first detected GPU)
    gpu = _select_primary_gpu(gpus)
    vendor = str(gpu.get("vendor") or "").upper()
    gname = str(gpu.get("name") or "GPU")
    gname_low = gname.lower()
    garch = str(gpu.get("arch") or "").lower()

    if vendor == "APPLE" or "apple" in garch or "metal" in garch:
        base = BUILTIN_PROFILES["apple-silicon-uma"]
        wired = int(gpu.get("vram_total_mib") or int(ram_mib * 0.75))
        usable = int(gpu.get("vram_free_mib") or int(wired * 0.94))
        bw_est = 400.0 if ram_mib >= 49152 else (200.0 if ram_mib >= 24576 else 120.0)
        return (
            HardwareProfile(
                name="apple-silicon-uma",
                description=f"Detected Apple Silicon UMA ({gname}, {ram_mib // 1024} GiB RAM)",
                architecture_class="uma_apple_metal",
                cpu_model=cpu_model,
                cpu_cores=phys_cores,
                cpu_isa=cpu_isa or list(base.cpu_isa),
                host_ram_mib=ram_mib,
                host_mem_bw_gbs=bw_est,
                gpu_name=gname,
                gpu_arch="apple_metal_uma",
                gpu_vram_mib=wired,
                gpu_usable_vram_mib=min(wired, max(1024, usable)),
                gpu_mem_bw_gbs=bw_est,
                gpu_fp32_tflops=base.gpu_fp32_tflops,
                gpu_int8_or_fp16_tops=base.gpu_int8_or_fp16_tops,
                pcie_bw_gbs=bw_est,
                is_unified_memory=True,
                notes=list(base.notes),
            ),
            "apple-silicon-uma",
        )

    if vendor == "NVIDIA":
        v_tot = int(gpu.get("vram_total_mib") or 4096)
        v_free = int(gpu.get("vram_free_mib") or int(v_tot * 0.94))
        if not garch:
            if "p1000" in gname_low or "1080" in gname_low or "1070" in gname_low or "1060" in gname_low:
                garch = "sm_61"
            elif "3090" in gname_low or "3080" in gname_low or "3070" in gname_low or "a6000" in gname_low:
                garch = "sm_86"
            elif "5090" in gname_low or "5080" in gname_low or "pro 6000" in gname_low:
                garch = "sm_120"
            elif "4090" in gname_low or "4080" in gname_low or "4070" in gname_low:
                garch = "sm_89"
            elif "2080" in gname_low or "t4" in gname_low:
                garch = "sm_75"
            else:
                garch = "sm_86" if v_tot >= 16000 else "sm_61"

        if "p1000" in gname_low or (garch == "sm_61" and v_tot <= 4200):
            base = BUILTIN_PROFILES["orion-p52"]
            canon = "orion-p52"
        elif "3090" in gname_low or (garch == "sm_86" and v_tot >= 20000):
            base = BUILTIN_PROFILES["rtx-3090"]
            canon = "rtx-3090"
        else:
            spec = GPU_ARCH_SPECS.get(garch)
            base = BUILTIN_PROFILES["rtx-3090"] if v_tot >= 12000 else BUILTIN_PROFILES["orion-p52"]
            canon = f"detected-{garch}"
            if spec is not None:
                est_bw = round(spec.bw_peak_gbps * spec.dram_controller_eff, 2)
                return (
                    HardwareProfile(
                        name=canon,
                        description=f"Detected NVIDIA {gname} ({garch}, {v_tot} MiB VRAM)",
                        architecture_class="discrete_cuda",
                        cpu_model=cpu_model,
                        cpu_cores=phys_cores,
                        cpu_isa=cpu_isa,
                        host_ram_mib=ram_mib,
                        host_mem_bw_gbs=round(float(bench_bw), 2) if bench_bw else base.host_mem_bw_gbs,
                        gpu_name=gname,
                        gpu_arch=garch,
                        gpu_vram_mib=v_tot,
                        gpu_usable_vram_mib=min(v_tot - 128, max(512, v_free)),
                        gpu_mem_bw_gbs=est_bw,
                        gpu_fp32_tflops=round(spec.sm_count * 128 * 2.0 * spec.clock_ghz / 1000.0, 2),
                        gpu_int8_or_fp16_tops=round(spec.sm_count * 128 * 2.0 * spec.clock_ghz / 1000.0 * 4.0, 2),
                        pcie_bw_gbs=estimate_pcie_unidir_gbps(
                            gpu.get("pcie_gen"),
                            gpu.get("pcie_width"),
                            pcie_gen_max=gpu.get("pcie_gen_max"),
                            pstate=gpu.get("pstate"),
                            fallback=24.0 if str(gpu.get("pcie_gen")) in ("4", "5") else 13.0,
                        ),
                        is_unified_memory=False,
                        notes=list(base.notes),
                    ),
                    canon,
                )
        return (
            HardwareProfile(
                name=canon,
                description=f"Detected {gname} ({garch}, {v_tot} MiB VRAM)",
                architecture_class="discrete_cuda",
                cpu_model=cpu_model if cpu_model != "unknown" else base.cpu_model,
                cpu_cores=phys_cores,
                cpu_isa=cpu_isa or list(base.cpu_isa),
                host_ram_mib=ram_mib,
                host_mem_bw_gbs=round(float(bench_bw), 2) if bench_bw else base.host_mem_bw_gbs,
                gpu_name=gname,
                gpu_arch=garch,
                gpu_vram_mib=v_tot,
                gpu_usable_vram_mib=min(base.gpu_usable_vram_mib if canon == "orion-p52" else (v_tot - 256), max(512, v_free)),
                gpu_mem_bw_gbs=base.gpu_mem_bw_gbs,
                gpu_fp32_tflops=base.gpu_fp32_tflops,
                gpu_int8_or_fp16_tops=base.gpu_int8_or_fp16_tops,
                pcie_bw_gbs=estimate_pcie_unidir_gbps(
                    gpu.get("pcie_gen"),
                    gpu.get("pcie_width"),
                    pcie_gen_max=gpu.get("pcie_gen_max"),
                    pstate=gpu.get("pstate"),
                    fallback=base.pcie_bw_gbs,
                ),
                is_unified_memory=False,
                notes=list(base.notes),
            ),
            canon,
        )

    if vendor == "INTEL":
        v_tot = int(gpu.get("vram_total_mib") or 0)
        is_igpu = bool(gpu.get("is_uma", False)) or v_tot <= 2048
        if is_igpu:
            pool_tot = max(v_tot, int(ram_mib * 0.50))
            bw_est = round(float(bench_bw), 2) if bench_bw else 50.0
            return (
                HardwareProfile(
                    name="intel-igpu-prior",
                    description=f"Detected Intel Integrated {gname} (UMA ~{pool_tot} MiB)",
                    architecture_class="uma_intel_vulkan",
                    cpu_model=cpu_model,
                    cpu_cores=phys_cores,
                    cpu_isa=cpu_isa,
                    host_ram_mib=ram_mib,
                    host_mem_bw_gbs=bw_est,
                    gpu_name=gname,
                    gpu_arch="intel_igpu",
                    gpu_vram_mib=pool_tot,
                    gpu_usable_vram_mib=max(1024, int(pool_tot * 0.90)),
                    gpu_mem_bw_gbs=bw_est,
                    gpu_fp32_tflops=4.0,
                    gpu_int8_or_fp16_tops=8.0,
                    pcie_bw_gbs=bw_est,
                    is_unified_memory=True,
                    notes=["uncalibrated: Generic Intel integrated GPU prior; calibrate with llama-bench."],
                ),
                "intel-igpu-prior",
            )
        eff_vram = max(4096, v_tot)
        bw_est = 450.0 if eff_vram >= 12000 else 256.0
        return (
            HardwareProfile(
                name="intel-arc",
                description=f"Detected Discrete Intel {gname} ({eff_vram} MiB VRAM)",
                architecture_class="discrete_vulkan",
                cpu_model=cpu_model,
                cpu_cores=phys_cores,
                cpu_isa=cpu_isa,
                host_ram_mib=ram_mib,
                host_mem_bw_gbs=round(float(bench_bw), 2) if bench_bw else 50.0,
                gpu_name=gname,
                gpu_arch="intel_arc",
                gpu_vram_mib=eff_vram,
                gpu_usable_vram_mib=max(1024, eff_vram - 256),
                gpu_mem_bw_gbs=bw_est,
                gpu_fp32_tflops=16.0 if eff_vram >= 12000 else 10.0,
                gpu_int8_or_fp16_tops=64.0 if eff_vram >= 12000 else 40.0,
                pcie_bw_gbs=24.0,
                is_unified_memory=False,
                notes=["uncalibrated: Intel Arc discrete GPU prior; benchmark Vulkan/SYCL with llama-bench."],
            ),
            "intel-arc",
        )

    # AMD GPU (APU UMA vs discrete ROCm/Vulkan)
    v_tot = int(gpu.get("vram_total_mib") or 0)
    gtt_tot = int(gpu.get("gtt_total_mib") or 0)
    gtt_free = int(gpu.get("gtt_free_mib") or gtt_tot)
    v_free = int(gpu.get("vram_free_mib") or v_tot)
    pci_id = str(gpu.get("pci_device_id") or gpu.get("device_id") or "").lower()
    cpu_low = cpu_model.lower()
    is_strix_halo = _is_strix_halo_apu(garch, gname_low, cpu_low, pci_id)
    is_uma = bool(gpu.get("is_uma", False)) or garch in ("gfx1151", "gfx1035", "gfx1103", "gfx1150") or is_strix_halo

    if is_uma:
        if is_strix_halo:
            base = BUILTIN_PROFILES["strix-halo-128g"]
            garch = garch or "gfx1151"
            canon = "strix-halo-128g"
            uma_bw_est = round(float(bench_bw), 2) if bench_bw else base.gpu_mem_bw_gbs
            host_bw_est = round(float(bench_bw), 2) if bench_bw else base.host_mem_bw_gbs
            fp32_est = base.gpu_fp32_tflops
            tops_est = base.gpu_int8_or_fp16_tops
            notes_out = list(base.notes)
        elif garch == "gfx1035" or "680m" in gname_low or "6800u" in cpu_low:
            base = BUILTIN_PROFILES["yoga7-6800u"]
            garch = garch or "gfx1035"
            canon = "yoga7-6800u"
            uma_bw_est = round(float(bench_bw), 2) if bench_bw else base.gpu_mem_bw_gbs
            host_bw_est = round(float(bench_bw), 2) if bench_bw else base.host_mem_bw_gbs
            fp32_est = base.gpu_fp32_tflops
            tops_est = base.gpu_int8_or_fp16_tops
            notes_out = list(base.notes)
        else:
            # Generic conservative prior for uncalibrated AMD UMA APUs (e.g., Ryzen 8845HS gfx1103 64 GiB)
            base = BUILTIN_PROFILES["yoga7-6800u"]
            garch = garch or "amd_uma_prior"
            canon = "amd_uma_prior"
            uma_bw_est = round(float(bench_bw), 2) if bench_bw else 65.0
            host_bw_est = uma_bw_est
            fp32_est = 8.0
            tops_est = 16.0
            notes_out = [
                f"uncalibrated: Generic AMD UMA prior ({garch}, {ram_mib} MiB RAM, est {uma_bw_est:.1f} GB/s). "
                "Do not assume Strix Halo 215 GB/s without --bench-mem / llama-bench calibration."
            ]
        ttm_lim = (host_info.get("ttm") or {}).get("pages_limit_mib")
        if is_windows_system(str(host_info.get("system") or "")) and gtt_tot <= 0 and ram_mib > 0:
            # Windows WDDM exposes dedicated BIOS/VGM carve-out + ~50% of OS-visible RAM as shared GPU memory.
            pool_tot = v_tot + int(ram_mib * 0.50)
        else:
            pool_tot = max(v_tot + gtt_tot, gtt_tot, v_tot) or int(ram_mib * 0.85)
        if ttm_lim is not None and int(ttm_lim) > 0:
            pool_tot = min(pool_tot, int(ttm_lim) + v_tot)
        pool_free = max(v_free + gtt_free, gtt_free, v_free) if (gtt_free or v_free) else int(pool_tot * 0.92)
        usable = min(pool_tot, max(1024, int(pool_free * 0.95)))
        return (
            HardwareProfile(
                name=canon,
                description=f"Detected AMD UMA {gname} ({garch}, pool={pool_tot} MiB)",
                architecture_class="uma_rocm_vulkan",
                cpu_model=cpu_model if cpu_model != "unknown" else base.cpu_model,
                cpu_cores=phys_cores,
                cpu_isa=cpu_isa or list(base.cpu_isa),
                host_ram_mib=ram_mib,
                host_mem_bw_gbs=host_bw_est,
                gpu_name=gname,
                gpu_arch=garch,
                gpu_vram_mib=pool_tot,
                gpu_usable_vram_mib=usable,
                gpu_mem_bw_gbs=uma_bw_est,
                gpu_fp32_tflops=fp32_est,
                gpu_int8_or_fp16_tops=tops_est,
                pcie_bw_gbs=uma_bw_est,
                is_unified_memory=True,
                notes=notes_out,
            ),
            canon,
        )

    # Discrete AMD ROCm/Vulkan GPU
    garch = garch or ("gfx1100" if v_tot >= 20000 else "gfx1030")
    spec = GPU_ARCH_SPECS.get(garch) or GPU_ARCH_SPECS["gfx1100"]
    bw_est = round(spec.bw_peak_gbps * spec.dram_controller_eff, 2)
    eff_vram = max(4096, v_tot or 16384)
    return (
        HardwareProfile(
            name=f"amd-{garch}",
            description=f"Detected Discrete AMD {gname} ({garch}, {eff_vram} MiB VRAM)",
            architecture_class="discrete_rocm",
            cpu_model=cpu_model,
            cpu_cores=phys_cores,
            cpu_isa=cpu_isa,
            host_ram_mib=ram_mib,
            host_mem_bw_gbs=round(float(bench_bw), 2) if bench_bw else 50.0,
            gpu_name=gname,
            gpu_arch=garch,
            gpu_vram_mib=eff_vram,
            gpu_usable_vram_mib=min(eff_vram - 256, max(1024, v_free or int(eff_vram * 0.94))),
            gpu_mem_bw_gbs=bw_est,
            gpu_fp32_tflops=round(spec.sm_count * 128 * 2.0 * spec.clock_ghz / 1000.0, 2),
            gpu_int8_or_fp16_tops=round(spec.sm_count * 128 * 2.0 * spec.clock_ghz / 1000.0 * 2.0, 2),
            pcie_bw_gbs=24.0,
            is_unified_memory=False,
            notes=[f"Discrete AMD {garch}: benchmark ROCm HIP vs Vulkan RADV."],
        ),
        f"amd-{garch}",
    )


def synthesize_silicon_profile_json(
    profile: HardwareProfile,
    *,
    host_info: dict[str, Any] | None = None,
    profile_id: str | None = None,
) -> dict[str, Any]:
    """Synthesize a strict, finite, PII-free Layer-0 v2 silicon_profile JSON dict from a HardwareProfile."""
    host_bw = max(1.0, float(profile.host_mem_bw_gbs))
    gpu_bw = max(0.0, float(profile.gpu_mem_bw_gbs))
    is_uma = bool(profile.is_unified_memory)
    has_gpu = bool(profile.gpu_vram_mib > 0 and profile.architecture_class != "cpu_only" and profile.gpu_arch != "cpu")
    phys_cores = max(1, int(profile.cpu_cores))
    logical_cpus = int((host_info or {}).get("logical_cpus") or (phys_cores * 2))
    ram_total_mib = max(2048, int(profile.host_ram_mib))
    ram_avail_mib = int((host_info or {}).get("ram_available_mib") or int(ram_total_mib * 0.85))
    arch_spec = GPU_ARCH_SPECS.get(profile.gpu_arch)

    cc_major, cc_minor = 0, 0
    if profile.gpu_arch.startswith("sm_"):
        digits = profile.gpu_arch.split("_", 1)[1]
        if len(digits) >= 2 and digits.isdigit():
            cc_major, cc_minor = int(digits[0]), int(digits[1])

    out: dict[str, Any] = {
        "schema_version": "2.0.0",
        "source": "orion_autopilot_auto_discovery",
        "provenance": "PRIOR",
        "synthetic": True,
        "profile_id": str(profile_id or profile.name),
        "elapsed_s": 0.0,
        "gpu_available": has_gpu,
        "host_meta": {
            "cpu_model": str(profile.cpu_model),
            "cpu_isa": list(profile.cpu_isa),
            "physical_cores": phys_cores,
            "logical_cpus": logical_cpus,
            "total_ram_mib": ram_total_mib,
            "available_ram_mib": ram_avail_mib,
        },
        "probe1_cpu_imc": {
            "ok": False,
            "synthetic": True,
            "provenance": "PRIOR",
            "logical_cpus": logical_cpus,
            "physical_cores": phys_cores,
            "total_ram_mib": ram_total_mib,
            "latency_ladder": [
                {"size_kib": 16, "ns": 1.1},
                {"size_kib": 256, "ns": 3.5},
                {"size_kib": 16384, "ns": 14.0},
                {"size_kib": 131072, "ns": 78.0},
            ],
            "stream_scaling": [
                {
                    "threads": phys_cores,
                    "read_gbps": round(host_bw, 2),
                    "write_gbps": round(host_bw * 0.88, 2),
                    "copy_gbps": round(host_bw * 0.90, 2),
                    "triad_gbps": round(host_bw * 0.94, 2),
                }
            ],
            "strided_access": {"row_miss_ratio": 1.15},
        },
        "derived": {
            "cpu": {
                "physical_cores": phys_cores,
                "logical_cpus": logical_cpus,
                "total_ram_mib": ram_total_mib,
                "best_read_threads": phys_cores,
                "peak_read_gbps": round(host_bw, 2),
                "peak_write_gbps": round(host_bw * 0.88, 2),
                "peak_copy_gbps": round(host_bw * 0.90, 2),
                "peak_triad_gbps": round(host_bw * 0.94, 2),
                "l1_ns": 1.1,
                "dram_ns": 78.0,
                "tlb_delta_ns": 0.8,
                "row_miss_ratio": 1.15,
                "loaded_latency": {
                    "ok": False,
                    "synthetic": True,
                    "provenance": "PRIOR",
                    "b_sat_gbps": round(host_bw, 2),
                    "b_knee_20pct_gbps": round(host_bw * 0.85, 2),
                    "n_eff_lines": 12.0,
                },
                "drama_row_conflict": {"ok": False, "synthetic": True, "provenance": "PRIOR"},
            },
            "pcie": None,
            "contention": None,
            "overlap_tensor": None,
            "gpu_control": None,
            "gpu_mem": None,
            "thermal_coupling": {
                "ok": False,
                "synthetic": True,
                "provenance": "PRIOR",
                "shared_tdp_detected": bool(is_uma or profile.gpu_arch == "sm_61"),
                "cpu_clock_retention_under_both": 0.92 if (is_uma or profile.gpu_arch == "sm_61") else 0.98,
                "gpu_clock_retention_under_both": 0.94 if (is_uma or profile.gpu_arch == "sm_61") else 0.99,
                "cpu_temp_peak_c": None,
                "gpu_temp_peak_c": None,
                "gpu_power_peak_w": None,
            },
        },
    }

    if has_gpu:
        default_sm_est = 12 if profile.name == "amd_uma_prior" else (5 if profile.gpu_arch == "sm_61" else 40)
        sm_count = arch_spec.sm_count if arch_spec is not None else default_sm_est
        clock_khz = int(round((arch_spec.clock_ghz if arch_spec is not None else 1.8) * 1e6))
        l2_bytes = int(arch_spec.l2_bytes if arch_spec is not None else 4 * 1024 * 1024)
        smem_bytes = int(arch_spec.smem_per_sm_bytes if arch_spec is not None else 65536)
        vendor_name = (
            arch_spec.vendor
            if arch_spec is not None
            else ("amd" if profile.gpu_arch.startswith("gfx") or "amd" in profile.gpu_arch else ("apple" if "apple" in profile.gpu_arch else "nvidia"))
        )
        pcie_bw = max(1.0, float(profile.pcie_bw_gbs or (gpu_bw if is_uma else 13.0)))
        uma_alpha = 0.18 if is_uma else 0.0
        vram_tot = int(profile.gpu_vram_mib)
        vram_usable = int(profile.gpu_usable_vram_mib or int(vram_tot * 0.94))
        live_gpu = _select_primary_gpu(list(host_info["gpus"])) if (host_info and host_info.get("gpus")) else {}
        gtt_tot = live_gpu.get("gtt_total_mib")
        gtt_free = live_gpu.get("gtt_free_mib")

        out["gpu_device"] = {
            "name": str(profile.gpu_name),
            "vendor": vendor_name,
            "arch": str(profile.gpu_arch),
            "cc_major": cc_major,
            "cc_minor": cc_minor,
            "sm_count": sm_count,
            "clock_khz": clock_khz,
            "total_vram_mib": vram_tot,
            "vram_total_mib": vram_tot,
            "free_vram_mib": vram_usable,
            "gtt_total_mib": gtt_tot if gtt_tot is not None else (vram_tot if is_uma else None),
            "gtt_free_mib": gtt_free if gtt_free is not None else (vram_usable if is_uma else None),
            "integrated": is_uma,
            "uma_pool_alpha": uma_alpha,
            "l2_bytes": l2_bytes,
            "smem_per_sm_bytes": smem_bytes,
            "fp32_tflops": round(float(profile.gpu_fp32_tflops), 2),
            "quant_tops": round(float(profile.gpu_int8_or_fp16_tops), 2),
        }
        out["probe2_pcie_bus"] = {
            "ok": False,
            "synthetic": True,
            "provenance": "PRIOR",
            "h2d_pinned_gbps": round(pcie_bw, 2),
            "d2h_pinned_gbps": round(pcie_bw * 0.95, 2),
            "alpha_us": 0.0 if is_uma else (8.2 if profile.gpu_arch == "sm_61" else 5.5),
        }
        out["probe3_coupled_contention"] = {
            "ok": False,
            "synthetic": True,
            "provenance": "PRIOR",
            "k_cpu_dma": 1.0 if is_uma else (0.702 if profile.gpu_arch == "sm_61" else 0.85),
            "k_dma_cpu": 1.0 if is_uma else (0.865 if profile.gpu_arch == "sm_61" else 0.90),
        }
        out["probe4_gpu_control_path"] = {
            "ok": False,
            "synthetic": True,
            "provenance": "PRIOR",
            "launch_bubble_us": 6.5 if is_uma else (9.0 if profile.gpu_arch == "sm_61" else 4.5),
            "graph100_per_node_us": 0.6 if is_uma else (0.7 if profile.gpu_arch == "sm_61" else 0.45),
        }
        out["probe5_gpu_mem_controller"] = {
            "ok": False,
            "synthetic": True,
            "provenance": "PRIOR",
            "peak_read_gbps": round(gpu_bw, 2),
            "peak_write_gbps": round(gpu_bw * 0.92, 2),
            "peak_copy_gbps": round(gpu_bw, 2),
            "l2_peak_read_gbps": round(gpu_bw * 3.5, 2),
        }
        out["derived"]["pcie"] = {
            "provenance": "PRIOR",
            "synthetic": True,
            "alpha_us": 0.0 if is_uma else (8.2 if profile.gpu_arch == "sm_61" else 5.5),
            "beta_gbps": round(pcie_bw, 2),
            "beta_d2h_gbps": round(pcie_bw * 0.95, 2),
            "beta_duplex_gbps": round(pcie_bw * (1.0 if is_uma else 1.75), 2),
            "s_half_kib": 0.0 if is_uma else round(pcie_bw * 8.0, 1),
            "pinned_vs_pageable_h2d_x": 1.0 if is_uma else 1.65,
            "tlp_efficiency_h2d": None if is_uma else 0.83,
        }
        out["derived"]["contention"] = {
            "provenance": "PRIOR",
            "synthetic": True,
            "k_cpu_dma": 1.0 if is_uma else (0.702 if profile.gpu_arch == "sm_61" else 0.85),
            "k_dma_cpu": 1.0 if is_uma else (0.865 if profile.gpu_arch == "sm_61" else 0.90),
            "k_cpu_d2h": 1.0 if is_uma else 0.88,
            "k_d2h_cpu": 1.0 if is_uma else 0.92,
            "combined_imc_gbps": round(host_bw if is_uma else (host_bw + pcie_bw * 0.7), 2),
        }
        out["derived"]["overlap_tensor"] = {
            "provenance": "PRIOR",
            "synthetic": True,
            "e_mem_cpu_gpu": round(1.0 - uma_alpha, 3) if is_uma else 1.0,
            "s_ret_cpu_gpu": round(1.0 + (1.0 - uma_alpha), 3) if is_uma else 2.0,
            "k_cpu_gpu": round(1.0 - uma_alpha, 3) if is_uma else 1.0,
            "k_gpu_cpu": round(1.0 - uma_alpha, 3) if is_uma else 1.0,
            "uma_pool_alpha": uma_alpha,
            "memory_pools_independent": not is_uma,
        }
        out["derived"]["gpu_control"] = {
            "provenance": "PRIOR",
            "synthetic": True,
            "launch_bubble_us": 6.5 if is_uma else (9.0 if profile.gpu_arch == "sm_61" else 4.5),
            "graph100_per_node_us": 0.6 if is_uma else (0.7 if profile.gpu_arch == "sm_61" else 0.45),
            "o_s_stream_us": 4.2 if is_uma else (6.5 if profile.gpu_arch == "sm_61" else 3.2),
            "g_stream_us": 2.8 if is_uma else (3.5 if profile.gpu_arch == "sm_61" else 1.8),
            "o_s_graph_us": 1.8 if is_uma else (2.4 if profile.gpu_arch == "sm_61" else 1.4),
            "g_graph_us": 0.55 if is_uma else (0.70 if profile.gpu_arch == "sm_61" else 0.42),
            "l_plus_or_us": 4.5 if is_uma else 6.0,
            "event_sync_us": 2.2 if is_uma else 3.0,
            "stream_sync_rt_us": 2.0 if is_uma else 3.2,
            "d2h_4b_flag_us": 1.5 if is_uma else 7.6,
            "loggp": {
                "ok": False,
                "synthetic": True,
                "provenance": "PRIOR",
                "stream_o_s_us": 4.2 if is_uma else 6.5,
            },
        }
        out["derived"]["gpu_mem"] = {
            "provenance": "PRIOR",
            "synthetic": True,
            "peak_read_gbps": round(gpu_bw, 2),
            "peak_write_gbps": round(gpu_bw * 0.92, 2),
            "peak_copy_gbps": round(gpu_bw, 2),
            "l2_peak_read_gbps": round(gpu_bw * 3.5, 2),
            "coalesce_penalty_s32": 1.25,
            "l1_ns": 28.0,
            "vram_ns": 140.0 if is_uma else 260.0,
            "vram_cycles": 320.0,
            "vram_aliased_flag": False,
        }
    return out


def _build_backend_recommendations(
    topology_class: str,
    profile: HardwareProfile,
    host_info: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    backends = (host_info or {}).get("backends_detected") or {}
    recs: list[dict[str, Any]] = []
    if topology_class == "uma_amd_apu":
        recs.append(
            {
                "backend": "vulkan-radv",
                "priority": 1,
                "detected": bool(backends.get("vulkan_radv") or backends.get("vulkan")),
                "why": "Lowest per-op dispatch overhead on RDNA 3.5 UMA; strongest B=1 decode and instant setup.",
            }
        )
        recs.append(
            {
                "backend": "rocm-hip",
                "priority": 2,
                "detected": bool(backends.get("rocm")),
                "why": "rocWMMA FlashAttention & matrix cores excel on long-prompt prefill (pp512/pp2048); A/B against RADV.",
            }
        )
    elif topology_class == "discrete_rocm":
        recs.append(
            {
                "backend": "rocm-hip",
                "priority": 1,
                "detected": bool(backends.get("rocm")),
                "why": "Native HIP/rocWMMA kernels saturate discrete RDNA GDDR6 bandwidth.",
            }
        )
        recs.append(
            {
                "backend": "vulkan-radv",
                "priority": 2,
                "detected": bool(backends.get("vulkan")),
                "why": "Portable low-overhead fallback if ROCm runtime is absent or unstable.",
            }
        )
    elif topology_class == "uma_apple_metal":
        recs.append(
            {
                "backend": "metal",
                "priority": 1,
                "detected": bool(backends.get("metal", True)),
                "why": "Zero-copy Apple Silicon UMA with simdgroup_matrix FP16/Q4 kernels and native FlashAttention.",
            }
        )
    elif topology_class == "discrete_cuda":
        if profile.gpu_arch == "sm_61":
            recs.append(
                {
                    "backend": "cuda-dp4a",
                    "priority": 1,
                    "detected": bool(backends.get("cuda", True)),
                    "why": "Pascal sm_61 lacks Tensor Cores; native __dp4a Q4_0/Q8_0 MMQ + hybrid MoE cache maximizes GDDR5.",
                }
            )
        else:
            recs.append(
                {
                    "backend": "cuda-tensor",
                    "priority": 1,
                    "detected": bool(backends.get("cuda", True)),
                    "why": f"{profile.gpu_arch} FP16/BF16 Tensor Cores + FlashAttention (-fa on) saturate GDDR6X.",
                }
            )
    else:
        isa_str = "/".join(profile.cpu_isa[:3]) if profile.cpu_isa else "SIMD"
        recs.append(
            {
                "backend": f"cpu-{isa_str.lower()}",
                "priority": 1,
                "detected": True,
                "why": f"No GPU detected; saturate host DRAM IMC with -t {profile.cpu_cores} physical cores and Q4_K/Q4_0.",
            }
        )
    return recs


def detect_host_silicon(
    *,
    profile_override: str | None = None,
    silicon_json_path: str | Path | None = None,
    host_info: dict[str, Any] | None = None,
    bench_mem: bool = False,
    drm_root: str | Path | None = None,
    ttm_root: str | Path | None = None,
    proc_root: str | Path | None = None,
    cmd_runner: Callable[..., Any] | None = None,
    which_fn: Callable[[str], str | None] | None = None,
    system_name: str | None = None,
    nvml_probe_fn: Callable[[int], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Unified multi-vendor host discovery returning SiliconModel, v2 silicon_profile JSON, and OS health."""
    import json as _json
    from .dag_solver import SiliconModel

    os_warnings: list[str] = []
    live_host: dict[str, Any] | None = dict(host_info) if host_info is not None else None

    if silicon_json_path is not None:
        raw_sil = _json.loads(Path(silicon_json_path).read_text(encoding="utf-8"))
        dev_meta = raw_sil.get("device_meta") if isinstance(raw_sil.get("device_meta"), dict) else {}
        gpu_dev = raw_sil.get("gpu_device") if isinstance(raw_sil.get("gpu_device"), dict) else {}
        gdev = {**dev_meta, **gpu_dev}
        norm_sil = dict(raw_sil)
        if gdev and "gpu_device" not in norm_sil:
            norm_sil["gpu_device"] = gdev
        sil_model = SiliconModel.from_silicon_json(norm_sil)
        hmeta = raw_sil.get("host_meta") or {}
        hmem = raw_sil.get("host_memory") or raw_sil.get("memory") or {}
        p1 = raw_sil.get("probe1_cpu_imc") or {}
        dcpu = (raw_sil.get("derived") or {}).get("cpu", {})
        has_gpu = bool(raw_sil.get("gpu_available", bool(gdev)))
        is_uma = bool(gdev.get("integrated", sil_model.is_uma))
        garch = str(gdev.get("arch") or sil_model.gpu_arch or ("cpu" if not has_gpu else "sm_80"))
        v_tot_f = float(
            gdev.get("total_vram_mib")
            or gdev.get("vram_total_mib")
            or gdev.get("vram_mib")
            or (float(gdev.get("total_vram_bytes") or gdev.get("total_global_mem_bytes") or 0.0) / (1024.0 * 1024.0))
            or 0.0
        )
        v_tot = int(round(v_tot_f))
        v_usable_f = float(
            gdev.get("usable_vram_mib")
            or gdev.get("free_vram_mib")
            or (v_tot_f * 0.94 if v_tot_f > 0 else 0.0)
        )
        v_free = int(round(v_usable_f))
        gtt_tot = gdev.get("gtt_total_mib")
        gtt_free = gdev.get("gtt_free_mib")
        ram_tot_f = float(
            hmeta.get("total_ram_mib")
            or p1.get("total_ram_mib")
            or dcpu.get("total_ram_mib")
            or hmem.get("total_mib")
            or (float(hmem.get("total_bytes") or 0.0) / (1024.0 * 1024.0))
            or 0.0
        )
        ram_tot = int(round(ram_tot_f))
        raw_prov = str(raw_sil.get("provenance") or "").strip().upper()
        if raw_sil.get("synthetic") or raw_prov == "PRIOR":
            provenance = "PRIOR"
        elif raw_prov in ("MEAS", "MEASURED"):
            provenance = "MEASURED"
        else:
            provenance = "UNKNOWN"
        hw_prof = HardwareProfile(
            name=str(raw_sil.get("profile_id") or sil_model.profile_id or "custom-silicon"),
            description=f"Loaded silicon_profile.json ({gdev.get('name', 'CPU-only')})",
            architecture_class=(
                "cpu_only"
                if not has_gpu
                else (
                    "uma_apple_metal"
                    if (is_uma and ("apple" in garch or "metal" in garch))
                    else ("uma_rocm_vulkan" if is_uma else ("discrete_rocm" if garch.startswith("gfx") else "discrete_cuda"))
                )
            ),
            cpu_model=str(hmeta.get("cpu_model") or (raw_sil.get("host_cpu") or {}).get("model_name") or "Measured CPU"),
            cpu_cores=max(1, int(sil_model.cpu_phys_cores or hmeta.get("physical_cores") or 4)),
            cpu_isa=list(hmeta.get("cpu_isa") or ["AVX2"]),
            host_ram_mib=ram_tot,
            host_mem_bw_gbs=round(float(sil_model.bw_cpu_gbps), 2),
            gpu_name=str(gdev.get("name") or ("None (CPU-only)" if not has_gpu else "GPU")),
            gpu_arch=garch,
            gpu_vram_mib=v_tot,
            gpu_usable_vram_mib=v_free,
            gpu_mem_bw_gbs=round(float(sil_model.bw_gpu_gbps), 2),
            gpu_fp32_tflops=round(float(sil_model.gpu_fp32_tflops), 2),
            gpu_int8_or_fp16_tops=round(float(sil_model.gpu_quant_tops), 2),
            pcie_bw_gbs=round(float(sil_model.beta_h2d_gbps), 2),
            is_unified_memory=is_uma,
        )
        topo = _classify_topology_class(hw_prof)
        ram_avail = int(hmeta.get("available_ram_mib") or dcpu.get("avail_ram_mib") or int(ram_tot * 0.85))
        hmeta_swap = hmeta.get("swap_used_mib")
        mem_summary = {
            "ram_total_mib": ram_tot,
            "ram_available_mib": ram_avail,
            "swap_used_mib": int(hmeta_swap) if hmeta_swap is not None else None,
            "vram_total_mib": v_tot,
            "vram_used_mib": max(0, v_tot - v_free),
            "vram_free_mib": v_free,
            "gtt_total_mib": gtt_tot,
            "gtt_used_mib": (max(0, int(gtt_tot) - int(gtt_free)) if (gtt_tot is not None and gtt_free is not None) else None),
            "gtt_free_mib": gtt_free,
            "usable_gpu_mib": v_free,
            "is_uma": is_uma,
            "ttm": {},
        }
        return {
            "silicon_model": sil_model,
            "silicon_profile": raw_sil,
            "hardware_profile": hw_prof,
            "profile_name": hw_prof.name,
            "topology_class": topo,
            "gpu_arch": garch,
            "provenance": provenance,
            "memory_summary": mem_summary,
            "backend_recommendations": _build_backend_recommendations(topo, hw_prof, None),
            "os_warnings": os_warnings,
            "host_hardware": None,
            "pcie_link": {
                "gen": gdev.get("pcie_gen"),
                "gen_max": gdev.get("pcie_gen_max"),
                "width": gdev.get("pcie_width"),
                "width_max": gdev.get("pcie_width_max"),
                "downgraded": bool(
                    gdev.get("pcie_width") is not None
                    and gdev.get("pcie_width_max") is not None
                    and int(gdev["pcie_width"]) < int(gdev["pcie_width_max"])
                ),
                "beta_d2h_gbps": round(float(sil_model.beta_d2h_gbps), 2),
            },
            "clock_state": {
                "pstate": gdev.get("pstate"),
                "mem_clock_mhz": gdev.get("mem_clock_mhz"),
                "max_mem_clock_mhz": gdev.get("max_mem_clock_mhz"),
                "p2_clamped": False,
            },
        }

    use_override = profile_override is not None and str(profile_override).strip().lower() not in ("", "auto")
    if use_override:
        canon_name = resolve_profile_name(str(profile_override))
        hw_prof = BUILTIN_PROFILES[canon_name]
        # Still honor caller-injected host_info (e.g. TTM/GTT tests) if explicitly passed
        if live_host is not None:
            os_warnings.extend(list(live_host.get("os_warnings") or []))
    else:
        if live_host is None:
            live_host = detect_host_hardware(
                bench_mem=bench_mem,
                drm_root=drm_root,
                ttm_root=ttm_root,
                proc_root=proc_root,
                cmd_runner=cmd_runner,
                which_fn=which_fn,
                system_name=system_name,
                nvml_probe_fn=nvml_probe_fn,
            )
        hw_prof, canon_name = _profile_from_detected_host(live_host)
        os_warnings.extend(list(live_host.get("os_warnings") or []))

    topo = _classify_topology_class(hw_prof)
    if canon_name == "amd_uma_prior" or any("uncalibrated" in n.lower() for n in hw_prof.notes):
        os_warnings.append(
            f"Uncalibrated AMD UMA APU ({hw_prof.gpu_arch}, {hw_prof.host_ram_mib} MiB RAM): "
            f"using conservative amd_uma_prior (~{hw_prof.gpu_mem_bw_gbs:.1f} GB/s) instead of Strix Halo (215 GB/s); "
            "run --bench-mem / llama-bench to calibrate."
        )
    if topo in ("uma_amd_apu", "uma_apple_metal"):
        os_warnings.append(
            "UMA host: prefer --no-mmap (load-mode none) to avoid double-buffering weights across CPU page cache and GPU GTT/wired pool."
        )
    if topo == "uma_amd_apu" and not (live_host and (live_host.get("ttm") or {}).get("present")):
        os_warnings.append(
            "AMD APU tip: verify /sys/module/ttm/parameters/pages_limit >= 50% of RAM (e.g. ttm.pages_limit=28311552 ttm.page_pool_size=28311552 on 128 GiB; amdgpu.gttsize=110592 on older kernels)."
        )

    raw_sil = synthesize_silicon_profile_json(hw_prof, host_info=live_host, profile_id=canon_name)
    sil_model = SiliconModel.from_silicon_json(raw_sil)

    live_gpus = list((live_host or {}).get("gpus") or [])
    live_gpu = _select_primary_gpu(live_gpus) if live_gpus else {}
    p_gen = _parse_int_opt(live_gpu.get("pcie_gen"))
    p_gen_max = _parse_int_opt(live_gpu.get("pcie_gen_max"))
    p_width = _parse_int_opt(live_gpu.get("pcie_width"))
    p_width_max = _parse_int_opt(live_gpu.get("pcie_width_max"))
    p_state = _parse_int_opt(live_gpu.get("pstate"))
    m_clk = _parse_float_opt(live_gpu.get("mem_clock_mhz"))
    m_clk_max = _parse_float_opt(live_gpu.get("max_mem_clock_mhz"))
    pcie_downgraded = bool(
        (p_width is not None and p_width_max is not None and p_width < p_width_max)
        or (p_gen is not None and p_gen_max is not None and p_gen < p_gen_max and (p_state is None or p_state <= 2))
    )
    p2_clamped = bool(
        (p_state == 2)
        or (
            m_clk is not None
            and m_clk_max is not None
            and m_clk_max > 0.0
            and (p_state is None or p_state <= 2)
            and m_clk < 0.99 * m_clk_max
        )
    )
    pcie_link = {
        "gen": p_gen,
        "gen_max": p_gen_max,
        "width": p_width,
        "width_max": p_width_max,
        "downgraded": pcie_downgraded,
        "beta_d2h_gbps": round(float(sil_model.beta_d2h_gbps), 2),
    }
    clock_state = {
        "pstate": p_state,
        "mem_clock_mhz": m_clk,
        "max_mem_clock_mhz": m_clk_max,
        "p2_clamped": p2_clamped,
    }
    v_tot = int(live_gpu.get("vram_total_mib") if live_gpu.get("vram_total_mib") is not None else hw_prof.gpu_vram_mib)
    v_free = int(live_gpu.get("vram_free_mib") if live_gpu.get("vram_free_mib") is not None else hw_prof.gpu_usable_vram_mib)
    v_used = int(live_gpu.get("vram_used_mib") if live_gpu.get("vram_used_mib") is not None else max(0, v_tot - v_free))
    gtt_tot = live_gpu.get("gtt_total_mib") if live_gpu.get("gtt_total_mib") is not None else (hw_prof.gpu_vram_mib if hw_prof.is_unified_memory else None)
    gtt_free = live_gpu.get("gtt_free_mib") if live_gpu.get("gtt_free_mib") is not None else (hw_prof.gpu_usable_vram_mib if hw_prof.is_unified_memory else None)
    gtt_used = live_gpu.get("gtt_used_mib") if live_gpu.get("gtt_used_mib") is not None else (
        max(0, int(gtt_tot) - int(gtt_free)) if (gtt_tot is not None and gtt_free is not None) else None
    )

    live_swap = (live_host or {}).get("swap_used_mib")
    mem_summary = {
        "ram_total_mib": int(hw_prof.host_ram_mib),
        "ram_available_mib": int((live_host or {}).get("ram_available_mib") or int(hw_prof.host_ram_mib * 0.85)),
        "swap_used_mib": int(live_swap) if live_swap is not None else None,
        "vram_total_mib": v_tot,
        "vram_used_mib": v_used,
        "vram_free_mib": v_free,
        "gtt_total_mib": gtt_tot,
        "gtt_used_mib": gtt_used,
        "gtt_free_mib": gtt_free,
        "usable_gpu_mib": int(hw_prof.gpu_usable_vram_mib),
        "is_uma": bool(hw_prof.is_unified_memory),
        "ttm": dict((live_host or {}).get("ttm") or {}),
    }

    return {
        "silicon_model": sil_model,
        "silicon_profile": raw_sil,
        "hardware_profile": hw_prof,
        "profile_name": canon_name,
        "topology_class": topo,
        "gpu_arch": hw_prof.gpu_arch,
        "provenance": "PRIOR",
        "memory_summary": mem_summary,
        "backend_recommendations": _build_backend_recommendations(topo, hw_prof, live_host),
        "os_warnings": os_warnings,
        "host_hardware": live_host,
        "pcie_link": pcie_link,
        "clock_state": clock_state,
    }


def benchmark_host_memory_gbs(array_mib: int = 128, repeats: int = 5) -> float:
    """Explicit idle-only STREAM-copy bandwidth probe (NumPy if installed, pure-stdlib bytearray fallback)."""
    n_bytes = max(1024 * 1024, int(array_mib) * 1024 * 1024)
    bytes_moved = 2.0 * float(n_bytes)  # read a + write c
    try:
        import numpy as np  # lazy optional import so stdlib CLI verbs start without numpy

        n_floats = n_bytes // 8
        a = np.ones(n_floats, dtype=np.float64)
        b = np.full(n_floats, 2.0, dtype=np.float64)
        c = np.empty(n_floats, dtype=np.float64)
        np.copyto(c, a)
        best_gbs = 0.0
        for _ in range(repeats):
            t0 = time.perf_counter()
            np.copyto(c, a)
            dt = time.perf_counter() - t0
            if dt > 0:
                best_gbs = max(best_gbs, (bytes_moved / dt) / 1e9)
        _ = float(b[0] + c[0])
        return round(best_gbs, 2)
    except ImportError:
        a_buf = bytearray(b"\x01") * n_bytes
        c_buf = bytearray(n_bytes)
        c_buf[:] = a_buf
        best_gbs = 0.0
        for _ in range(repeats):
            t0 = time.perf_counter()
            c_buf[:] = a_buf
            dt = time.perf_counter() - t0
            if dt > 0:
                best_gbs = max(best_gbs, (bytes_moved / dt) / 1e9)
        _ = int(c_buf[0])
        return round(best_gbs, 2)


def estimate_active_bytes_per_token(inspect_report: dict[str, Any]) -> dict[str, Any]:
    """Estimate active weight bytes read per B=1 decode token (Dense vs Sparse MoE)."""
    total_bytes = int(inspect_report.get("total_tensor_bytes", 0))
    arch = inspect_report.get("arch_summary", {})
    n_exp = int(arch.get("expert_count") or 0)
    k_act = int(arch.get("expert_used_count") or 0)
    roles = inspect_report.get("tensor_role_bytes")

    if isinstance(roles, dict) and "shared_non_emb_bytes" in roles:
        tok_b = int(roles.get("token_embd_bytes") or 0)
        out_b = int(roles.get("output_bytes") or 0)
        exp_b = int(roles.get("expert_bytes") or 0)
        shared_b = int(roles.get("shared_non_emb_bytes") or 0)
        # Tied models (output_bytes == 0) read token_embd.weight as lm_head; untied models read output.weight only.
        lm_head_b = out_b if out_b > 0 else tok_b
        if n_exp <= 1 or k_act <= 0:
            active_bytes = float(shared_b + lm_head_b)
            return {
                "mode": "dense",
                "exact_tensor_sum": True,
                "total_weight_mib": round(total_bytes / (1024**2), 2),
                "active_weight_mib": round(active_bytes / (1024**2), 2),
                "active_fraction": round(active_bytes / max(1, total_bytes), 4),
            }
        active_bytes = float(shared_b + lm_head_b) + float(exp_b) * (k_act / float(n_exp))
        return {
            "mode": "sparse_moe",
            "exact_tensor_sum": True,
            "expert_count": n_exp,
            "expert_used_count": k_act,
            "total_weight_mib": round(total_bytes / (1024**2), 2),
            "active_weight_mib": round(active_bytes / (1024**2), 2),
            "active_fraction": round(active_bytes / max(1, total_bytes), 4),
        }

    if n_exp <= 1 or k_act <= 0:
        return {
            "mode": "dense",
            "total_weight_mib": round(total_bytes / (1024**2), 2),
            "active_weight_mib": round(total_bytes / (1024**2), 2),
            "active_fraction": 1.0,
        }

    # Approximate shared non-expert fraction fallback when tensor_role_bytes is unavailable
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

    # 85% realistic bandwidth utilization ceiling (empirically reaches 80-90%)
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
