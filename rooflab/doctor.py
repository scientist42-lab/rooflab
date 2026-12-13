"""Zero-root 5-second system pitfall scanner for rooflab (`rooflab doctor`).

Pure Python >= 3.10 standard library (zero numpy, zero privileged mutations).
Reuses `detect_host_hardware` and `probe_nvml_device_telemetry` from
`roofline_probe.py` when `host_info`/`nvml_info` are not injected.

Checks cover:
  - AMD UMA / Strix Halo: ttm.pages_limit (< 50% RAM -> FAIL with GRUB fix),
    amdgpu GTT vs VRAM split, ACPI platform_profile, --no-mmap (-lm none).
  - NVIDIA Discrete (RTX 3090 / P52): CUDA P2 memory clock clamp, GDDR6X
    junction temp via NVML_FI_DEV_MEMORY_TEMP (Field 82: >=95 C WARN, >=105 C FAIL),
    PCIe link gen/width downtraining, ReBAR / BAR1 aperture (< VRAM), and
    display-attached baseline VRAM consumption.
  - Apple Silicon UMA: iogpu.wired_limit_mb advisory, MLX vs llama.cpp Metal.
  - General Linux Host: active SwapUsed / VmSwap, CPU scaling governor,
    ulimit -c core-dump guard, and MemAvailable headroom.
"""

from __future__ import annotations

import json
import math
import os
import platform
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

resource: Any = None
try:
    import resource as _resource

    resource = _resource
except ImportError:
    resource = None

from .falsification_ledger import (
    check_known_falsifications,
    summarize_calibration_ledger,
)
from .roofline_probe import (
    NVML_FI_DEV_MEMORY_TEMP,
    detect_host_hardware,
    probe_nvml_device_telemetry,
)

__all__ = [
    "DOCTOR_SCHEMA_VERSION",
    "VALID_CHECK_STATUSES",
    "doctor_to_json",
    "render_doctor_ascii",
    "run_doctor",
    "write_doctor_json",
]

DOCTOR_SCHEMA_VERSION = "1.0.0"
VALID_CHECK_STATUSES: frozenset[str] = frozenset({"PASS", "WARN", "FAIL", "UNKNOWN"})

_STATUS_RANK: dict[str, int] = {
    "UNKNOWN": 0,
    "PASS": 1,
    "WARN": 2,
    "FAIL": 3,
}


def _ascii_clean(text: Any) -> str:
    s = str(text or "").replace("\u2014", "-").replace("\u2013", "-").replace("\t", " ")
    s = re.sub(r"[\x00-\x1f\x7f]+", " ", s)
    return s.encode("ascii", errors="replace").decode("ascii")


def _read_text_file(path: Path) -> str | None:
    try:
        if path.is_file():
            return path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return None
    return None


def _read_int_file(path: Path) -> int | None:
    raw = _read_text_file(path)
    if raw is None:
        return None
    try:
        return int(raw.strip())
    except ValueError:
        return None


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _to_int(val: Any) -> int | None:
    f = _to_float(val)
    if f is None:
        return None
    return int(round(f))


def _invoke_cmd(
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


def _resolve_nvml_for_index(
    nvml_info: dict[str, Any] | list[dict[str, Any]] | None,
    idx: int,
) -> dict[str, Any] | None:
    if nvml_info is None:
        return None
    if isinstance(nvml_info, list):
        if 0 <= idx < len(nvml_info) and isinstance(nvml_info[idx], Mapping):
            return dict(nvml_info[idx])
        return None
    if isinstance(nvml_info, Mapping):
        if idx in nvml_info and isinstance(nvml_info[idx], Mapping):
            return dict(nvml_info[idx])
        if str(idx) in nvml_info and isinstance(nvml_info[str(idx)], Mapping):
            return dict(nvml_info[str(idx)])
        if idx == 0:
            return dict(nvml_info)
    return None


def _make_check(
    check_id: str,
    *,
    status: str,
    category: str,
    title: str,
    measured: str,
    detail: str = "",
    fix_cmd: str = "",
) -> dict[str, str]:
    st = status.upper()
    if st not in VALID_CHECK_STATUSES:
        st = "UNKNOWN"
    return {
        "id": _ascii_clean(check_id),
        "status": st,
        "category": _ascii_clean(category),
        "title": _ascii_clean(title),
        "measured": _ascii_clean(measured),
        "detail": _ascii_clean(detail),
        "fix_cmd": _ascii_clean(fix_cmd),
    }


def _parse_meminfo(proc_base: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    txt = _read_text_file(proc_base / "meminfo")
    if not txt:
        return out
    kv: dict[str, int] = {}
    for line in txt.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1].isdigit():
            kv[parts[0].rstrip(":")] = int(parts[1])
    if "MemTotal" in kv:
        out["ram_total_mib"] = kv["MemTotal"] // 1024
    if "MemAvailable" in kv:
        out["ram_available_mib"] = kv["MemAvailable"] // 1024
    if "SwapTotal" in kv and "SwapFree" in kv:
        out["swap_used_mib"] = max(0, (kv["SwapTotal"] - kv["SwapFree"]) // 1024)
    return out


def _read_ttm_from_sys(sys_base: Path) -> dict[str, Any]:
    ttm_dir = sys_base / "module" / "ttm" / "parameters"
    if not ttm_dir.is_dir():
        return {}
    pl_pages = _read_int_file(ttm_dir / "pages_limit")
    pp_pages = _read_int_file(ttm_dir / "page_pool_size")
    if pl_pages is None and pp_pages is None:
        return {}
    return {
        "present": True,
        "pages_limit_pages": pl_pages,
        "pages_limit_default": (pl_pages == 0),
        "pages_limit_mib": int((pl_pages * 4096) // (1024 * 1024)) if pl_pages is not None and pl_pages > 0 else None,
        "page_pool_size_pages": pp_pages,
        "page_pool_size_mib": int((pp_pages * 4096) // (1024 * 1024)) if pp_pages is not None and pp_pages >= 0 else None,
    }


def _read_scaling_governor(sys_base: Path) -> str | None:
    cpu_dir = sys_base / "devices" / "system" / "cpu"
    if not cpu_dir.is_dir():
        return None
    gov0 = _read_text_file(cpu_dir / "cpu0" / "cpufreq" / "scaling_governor")
    if gov0:
        return gov0.lower()
    for p in sorted(cpu_dir.glob("cpu[0-9]*/cpufreq/scaling_governor")):
        val = _read_text_file(p)
        if val:
            return val.lower()
    return None


def _read_platform_profile(sys_base: Path) -> str | None:
    val = _read_text_file(sys_base / "firmware" / "acpi" / "platform_profile")
    return val.lower() if val else None


def _query_nvidia_smi_extra(cmd_runner: Callable[..., Any] | None) -> dict[int, dict[str, Any]]:
    if cmd_runner is None and not shutil.which("nvidia-smi"):
        return {}
    rc, out = _invoke_cmd(
        [
            "nvidia-smi",
            "--query-gpu=index,pstate,clocks.current.memory,clocks.max.memory,"
            "pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,display_active",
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
        idx = _to_int(cols[0])
        if idx is None:
            idx = row_idx
        ps_raw = cols[1].upper()
        ps_int = _to_int(ps_raw[1:]) if ps_raw.startswith("P") and ps_raw[1:].isdigit() else _to_int(ps_raw)
        disp_raw = cols[8].strip().lower()
        if disp_raw in ("enabled", "yes", "true", "1", "active"):
            disp_active: bool | None = True
        elif disp_raw in ("disabled", "no", "false", "0", "inactive"):
            disp_active = False
        else:
            disp_active = None
        parsed[idx] = {
            "pstate": ps_int,
            "pstate_label": f"P{ps_int}" if ps_int is not None else None,
            "mem_clock_mhz": _to_float(cols[2]),
            "max_mem_clock_mhz": _to_float(cols[3]),
            "pcie_gen": _to_int(cols[4]),
            "pcie_gen_max": _to_int(cols[5]),
            "pcie_width": _to_int(cols[6]),
            "pcie_width_max": _to_int(cols[7]),
            "display_active": disp_active,
        }
    return parsed


_NVIDIA_REF_PEAK_BW_GBPS: tuple[tuple[str, float], ...] = (
    ("rtx 5090", 1792.0),
    ("rtx 4090", 1008.0),
    ("rtx 4080", 716.8),
    ("rtx 4070", 504.2),
    ("rtx 3090 ti", 1008.0),
    ("rtx 3090", 936.2),
    ("rtx 3080 ti", 912.4),
    ("rtx 3080", 760.3),
    ("h100", 3350.0),
    ("a100", 1935.0),
    ("l40", 864.0),
    ("l4", 300.0),
    ("t4", 300.0),
)


_NVIDIA_VRAM_TEMP_CAPABLE_TOKENS: tuple[str, ...] = (
    "rtx 3070 ti",
    "rtx 3080",
    "rtx 3090",
    "rtx 4070",
    "rtx 4080",
    "rtx 4090",
    "rtx 5070",
    "rtx 5080",
    "rtx 5090",
    "rtx 6000",
    "rtx a6000",
    "l40",
    "a100",
    "a800",
    "h100",
    "h200",
    "b100",
    "b200",
)


def _gpu_likely_has_vram_temp_sensor(gpu_info: Mapping[str, Any]) -> bool:
    """Return True if the NVIDIA GPU architecture or SKU class exposes GDDR6X/GDDR7/HBM Field 82 temp."""
    cc_maj = _to_int(gpu_info.get("cc_major"))
    if cc_maj is not None and cc_maj >= 8:
        return True
    arch_s = str(gpu_info.get("arch") or "").lower()
    if arch_s.startswith("sm_"):
        arch_digits = "".join(ch for ch in arch_s[3:] if ch.isdigit())
        if len(arch_digits) >= 2 and int(arch_digits[:-1]) >= 8:
            return True
    name_low = str(gpu_info.get("name") or "").lower()
    return any(tok in name_low for tok in _NVIDIA_VRAM_TEMP_CAPABLE_TOKENS)


def _estimate_nvidia_peak_bw_gbps(gpu_info: Mapping[str, Any]) -> float | None:
    """Estimate peak VRAM bandwidth (GB/s) from telemetry fields, bus width, or SKU name."""
    for key in (
        "vram_stream_gbps",
        "vram_bw_gbps",
        "peak_vram_bw_gbps",
        "peak_bw_gbps",
        "vram_theoretical_peak_gbps",
        "bandwidth_gbps",
        "bw_gbps",
    ):
        bw = _to_float(gpu_info.get(key))
        if bw is not None and bw > 0.0:
            return bw
    bus_bits = _to_float(gpu_info.get("mem_bus_width_bits"))
    max_mem_clk = _to_float(gpu_info.get("max_mem_clock_mhz"))
    if bus_bits is not None and bus_bits > 0.0 and max_mem_clk is not None and max_mem_clk > 0.0:
        return (max_mem_clk * 2.0 * bus_bits) / 8000.0
    name_l = str(gpu_info.get("name") or "").lower()
    for token, ref_bw in _NVIDIA_REF_PEAK_BW_GBPS:
        if token in name_l:
            return ref_bw
    return None


def _format_p2_bw_loss(
    gpu_info: Mapping[str, Any],
    mem_clk: float | None,
    max_mem_clk: float | None,
    *,
    p0_label: bool = False,
) -> tuple[str, float | None]:
    """Format P2 memory-clock percentage drop and estimated lost VRAM GB/s."""
    if mem_clk is None or max_mem_clk is None or max_mem_clk <= 0.0 or mem_clk >= max_mem_clk:
        return "", None
    drop_pct = 100.0 * (max_mem_clk - mem_clk) / max_mem_clk
    peak_bw = _estimate_nvidia_peak_bw_gbps(gpu_info)
    lost_gbps = (peak_bw * (drop_pct / 100.0)) if peak_bw is not None else None
    suffix = " vs P0 max" if p0_label else " vs max"
    if lost_gbps is not None and lost_gbps > 0.0:
        return f" (-{drop_pct:.1f}% ~ -{lost_gbps:.0f} GB/s{suffix})", lost_gbps
    return f" (-{drop_pct:.1f}%{suffix})", None


def _nvml_mem_clock_restore_guidance(
    idx: int,
    mem_clk: float | None,
    max_mem_clk: float | None,
) -> str:
    """Return zero-dependency ctypes libnvidia-ml.so.1 Wayland-native P2 memory clock offset & reset guidance."""
    delta_mhz = (
        int(round(max_mem_clk - mem_clk))
        if (mem_clk is not None and max_mem_clk is not None and max_mem_clk > mem_clk)
        else 0
    )
    # nvmlDeviceSetClockOffsets expects MHz offset on P2 (e.g. +250 MHz: 9501 -> 9751 MHz on RTX 3090).
    # Note: nvmlDeviceSetMemoryLockedClocks and deprecated nvmlDeviceSetMemClkVfOffset remain P2-clamped on 580.x drivers.
    offset_mhz = delta_mhz if delta_mhz > 0 else 250
    return (
        f"ctypes libnvidia-ml.so.1 Wayland-native P2 offset (needs CAP_SYS_ADMIN/root): "
        f"python3 -c 'import ctypes as c; nv=c.CDLL(\"libnvidia-ml.so.1\"); nv.nvmlInit_v2(); "
        f"h=c.c_void_p(); nv.nvmlDeviceGetHandleByIndex_v2({idx},c.byref(h)); "
        f"class O(c.Structure): _fields_=[(\"v\",c.c_uint),(\"t\",c.c_uint),(\"p\",c.c_uint),(\"o\",c.c_int)]; "
        f"o=O(16777232,2,2,{offset_mhz}); nv.nvmlDeviceSetClockOffsets(h,c.byref(o)); nv.nvmlShutdown()' "
        f"| reset: nvmlDeviceSetClockOffsets(h, offset=0) or nvidia-smi -i {idx} -rmc"
    )


def _nvml_power_limit_restore_guidance(idx: int, default_tdp_w: float) -> str:
    """Return zero-dependency ctypes libnvidia-ml.so.1 power-limit restore & reset guidance."""
    target_w = int(round(default_tdp_w))
    target_mw = target_w * 1000
    return (
        f"ctypes libnvidia-ml.so.1 restore/reset (needs CAP_SYS_ADMIN/root): "
        f"python3 -c 'import ctypes as c; nv=c.CDLL(\"libnvidia-ml.so.1\"); nv.nvmlInit_v2(); "
        f"h=c.c_void_p(); nv.nvmlDeviceGetHandleByIndex_v2({idx},c.byref(h)); "
        f"nv.nvmlDeviceSetPowerManagementLimit(h,{target_mw}); nv.nvmlShutdown()' "
        f"| or: nvidia-smi -i {idx} -pl {target_w} (default TDP via nvmlDeviceGetPowerManagementDefaultLimit)"
    )


def _query_nvidia_smi_power_limits(cmd_runner: Callable[..., Any] | None) -> dict[int, dict[str, Any]]:
    """Query active/default/max power limits via nvidia-smi without altering extra query columns."""
    if cmd_runner is None and not shutil.which("nvidia-smi"):
        return {}
    rc, out = _invoke_cmd(
        [
            "nvidia-smi",
            "--query-gpu=power.limit,power.default_limit,power.max_limit,index",
            "--format=csv,noheader,nounits",
        ],
        cmd_runner=cmd_runner,
    )
    if rc != 0 or not out.strip():
        return {}
    parsed: dict[int, dict[str, Any]] = {}
    for row_idx, line in enumerate(out.splitlines()):
        cols = [c.strip() for c in line.split(",")]
        if len(cols) < 4:
            continue
        p_lim = _to_float(cols[0])
        p_def = _to_float(cols[1])
        p_max = _to_float(cols[2])
        idx = _to_int(cols[3])
        if idx is None:
            idx = row_idx
        if p_lim is None and p_def is None and p_max is None:
            continue
        parsed[idx] = {
            "power_limit_w": round(p_lim, 2) if p_lim is not None else None,
            "default_power_limit_w": round(p_def, 2) if p_def is not None else None,
            "max_power_limit_w": round(p_max, 2) if p_max is not None else None,
        }
    return parsed


def _query_nvidia_smi_bar1_mib(cmd_runner: Callable[..., Any] | None) -> dict[int, float]:
    """Fallback query for BAR1 total MiB via `nvidia-smi -q -d MEMORY`."""
    if cmd_runner is None and not shutil.which("nvidia-smi"):
        return {}
    rc, out = _invoke_cmd(["nvidia-smi", "-q", "-d", "MEMORY"], cmd_runner=cmd_runner)
    if rc != 0 or not out.strip():
        return {}
    parsed: dict[int, float] = {}
    cur_idx = -1
    in_bar1 = False
    for raw_line in out.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if re.match(r"^GPU\s+(?:\d+|[0-9a-fA-F]{4,}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.\d)", line):
            cur_idx += 1
            in_bar1 = False
            continue
        m_inline = re.match(r"^bar1(?:\.total|_total_mib)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", line, re.I)
        if m_inline:
            idx = max(0, cur_idx)
            parsed[idx] = float(m_inline.group(1))
            continue
        if "BAR1 Memory Usage" in line:
            in_bar1 = True
            continue
        if in_bar1:
            if line.startswith(("FB Memory Usage", "Conf Compute", "ECC")):
                in_bar1 = False
                continue
            m_tot = re.match(r"^Total\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*MiB", line, re.I)
            if m_tot:
                idx = max(0, cur_idx)
                parsed[idx] = float(m_tot.group(1))
                in_bar1 = False
    return parsed


def _parse_nvidia_params_text(text: str) -> int | None:
    """Parse RmProfilingAdminOnly / NVreg_RestrictProfilingToAdminUsers from driver params."""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(
            r"^(?:RmProfilingAdminOnly|NVreg_RestrictProfilingToAdminUsers)\s*[:=]\s*(\d+)\b",
            line,
            re.I,
        )
        if m:
            return int(m.group(1))
    return None


def _check_nvidia_profiling_counters(
    host: Mapping[str, Any],
    nvidia_gpus: list[dict[str, Any]],
    *,
    proc_base: Path,
    host_injected: bool,
    proc_root: str | Path | None,
    nvidia_params_path: str | Path | None,
) -> list[dict[str, str]]:
    """Check whether non-root CUPTI/ncu hardware profiling counters are restricted."""
    admin_only: int | None = None
    explicit_injected = False
    if "rm_profiling_admin_only" in host and host.get("rm_profiling_admin_only") is not None:
        admin_only = _to_int(host.get("rm_profiling_admin_only"))
        explicit_injected = True
    elif isinstance(host.get("nvidia_params"), Mapping):
        nvp = host["nvidia_params"]
        for k in ("RmProfilingAdminOnly", "NVreg_RestrictProfilingToAdminUsers", "rm_profiling_admin_only"):
            if k in nvp and nvp[k] is not None:
                admin_only = _to_int(nvp[k])
                explicit_injected = True
                break

    if not explicit_injected:
        should_read = (
            nvidia_params_path is not None
            or proc_root is not None
            or (not host_injected and bool(nvidia_gpus))
        )
        if not should_read:
            return []
        params_file = (
            Path(nvidia_params_path)
            if nvidia_params_path is not None
            else (proc_base / "driver" / "nvidia" / "params")
        )
        txt = _read_text_file(params_file)
        if txt is None:
            if nvidia_params_path is not None:
                return [
                    _make_check(
                        "nvidia_profiling_counters",
                        status="UNKNOWN",
                        category="nvidia_gpu",
                        title="NVIDIA non-root hardware counters (ncu/CUPTI)",
                        measured=f"unreadable ({params_file.name})",
                        detail="Could not read NVIDIA driver profiling counter parameter.",
                    )
                ]
            return []
        admin_only = _parse_nvidia_params_text(txt)
        if admin_only is None:
            return []

    if admin_only is None:
        return []
    if admin_only == 1:
        return [
            _make_check(
                "nvidia_profiling_counters",
                status="PASS",
                category="nvidia_gpu",
                title="NVIDIA non-root hardware counters (ncu/CUPTI)",
                measured="RmProfilingAdminOnly=1 (admin-restricted)",
                detail="L1/L2/warp-stall hardware counters in ncu/CUPTI require root unless unlocked via modprobe config.",
                fix_cmd="options nvidia NVreg_RestrictProfilingToAdminUsers=0",
            )
        ]
    return [
        _make_check(
            "nvidia_profiling_counters",
            status="PASS",
            category="nvidia_gpu",
            title="NVIDIA non-root hardware counters (ncu/CUPTI)",
            measured=f"RmProfilingAdminOnly={admin_only} (non-root unlocked)",
            detail="Non-root ncu/CUPTI L1/L2 and warp-stall hardware counters are enabled.",
        )
    ]


def _parse_nvidia_topo_p2p(out: str) -> tuple[int, int, dict[str, int]] | None:
    """Parse `nvidia-smi topo -p2p r` off-diagonal peer matrix."""
    col_ids: list[int] = []
    rows: list[tuple[int, list[str]]] = []
    for raw_line in out.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.lower().startswith("legend"):
            break
        parts = line.split()
        if all(re.match(r"^GPU\d+$", tok, re.I) for tok in parts):
            col_ids = [int(tok[3:]) for tok in parts]
            continue
        m = re.match(r"^GPU(\d+)\s+(.+)$", line, re.I)
        if not m:
            continue
        gpu_i = int(m.group(1))
        cells = m.group(2).split()
        rows.append((gpu_i, cells))
    if len(rows) < 2:
        return None
    total_pairs = 0
    ok_pairs = 0
    blocked: dict[str, int] = {}
    for pos, (row_gpu_i, cells) in enumerate(rows):
        for col_i, raw_cell in enumerate(cells):
            if col_i < len(col_ids):
                is_self = col_ids[col_i] == row_gpu_i
            else:
                is_self = col_i == pos
            if is_self:
                continue
            code = raw_cell.upper()
            total_pairs += 1
            if code == "OK":
                ok_pairs += 1
            else:
                blocked[code] = blocked.get(code, 0) + 1
    if total_pairs == 0:
        return None
    return total_pairs, ok_pairs, blocked


def _check_nvidia_multi_gpu_p2p(
    nvidia_gpus: list[dict[str, Any]],
    host: Mapping[str, Any],
    *,
    cmd_runner: Callable[..., Any] | None,
    allow_smi: bool,
) -> list[dict[str, str]]:
    """Verify multi-GPU peer-to-peer read support via `nvidia-smi topo -p2p r` when n_gpus >= 2."""
    if len(nvidia_gpus) < 2:
        return []
    topo_out = host.get("p2p_topo_output")
    if isinstance(topo_out, str) and topo_out.strip():
        rc = 0
    elif allow_smi and (cmd_runner is not None or shutil.which("nvidia-smi")):
        rc, topo_out = _invoke_cmd(["nvidia-smi", "topo", "-p2p", "r"], cmd_runner=cmd_runner)
    else:
        return []

    parsed = _parse_nvidia_topo_p2p(topo_out) if (rc == 0 and isinstance(topo_out, str)) else None
    if parsed is None:
        return [
            _make_check(
                "nvidia_multi_gpu_p2p",
                status="UNKNOWN",
                category="nvidia_gpu",
                title="Multi-GPU PCIe/NVLink P2P read matrix",
                measured=f"{len(nvidia_gpus)} GPUs detected, topo -p2p r unavailable",
                detail="Could not parse multi-GPU P2P read topology matrix.",
                fix_cmd="nvidia-smi topo -p2p r",
            )
        ]
    total_pairs, ok_pairs, blocked = parsed
    if ok_pairs == total_pairs:
        return [
            _make_check(
                "nvidia_multi_gpu_p2p",
                status="PASS",
                category="nvidia_gpu",
                title="Multi-GPU PCIe/NVLink P2P read matrix",
                measured=f"{ok_pairs}/{total_pairs} directional pairs P2P=OK",
                detail="All NVIDIA GPU pairs support direct peer-to-peer reads.",
            )
        ]
    blocked_s = ", ".join(f"{k}:{v}" for k, v in sorted(blocked.items()))
    return [
        _make_check(
            "nvidia_multi_gpu_p2p",
            status="WARN",
            category="nvidia_gpu",
            title="Multi-GPU PCIe/NVLink P2P read matrix",
            measured=f"{ok_pairs}/{total_pairs} directional pairs OK (blocked: {blocked_s})",
            detail="Missing GPU peer-to-peer read links force tensor-parallel collectives through host RAM.",
            fix_cmd="nvidia-smi topo -p2p r  # verify IOMMU/ACS/PCIe root-complex P2P",
        )
    ]


def _check_amd_uma(
    host: Mapping[str, Any],
    amd_gpus: list[dict[str, Any]],
    *,
    sys_base: Path,
    read_sysfs: bool,
) -> list[dict[str, str]]:
    checks: list[dict[str, str]] = []
    ram_total_mib = _to_int(host.get("ram_total_mib")) or 0

    ttm = dict(host.get("ttm") or {})
    if (not ttm or not ttm.get("present")) and read_sysfs:
        sys_ttm = _read_ttm_from_sys(sys_base)
        if sys_ttm:
            ttm = sys_ttm

    pl_pages = _to_int(ttm.get("pages_limit_pages"))
    is_default_zero = bool(ttm.get("pages_limit_default")) or (pl_pages == 0)
    pl_mib = _to_int(ttm.get("pages_limit_mib"))
    if pl_mib is None and pl_pages is not None and pl_pages > 0:
        pl_mib = int(pl_pages * 4096 // (1024 * 1024))

    pp_mib = _to_int(ttm.get("page_pool_size_mib"))
    if pp_mib is None and _to_int(ttm.get("page_pool_size_pages")) is not None:
        pp_mib = int((_to_int(ttm.get("page_pool_size_pages")) or 0) * 4096 // (1024 * 1024))

    reserve_mib = min(16384, max(4096, int(ram_total_mib * 0.15))) if ram_total_mib > 0 else 16384
    rec_gtt_mib = max(4096, ((ram_total_mib - reserve_mib) // 1024) * 1024) if ram_total_mib > 0 else 114688
    rec_pages = int((rec_gtt_mib * 1024 * 1024) // 4096)
    grub_fix = (
        f'Add to GRUB_CMDLINE_LINUX: ttm.pages_limit={rec_pages} ttm.page_pool_size={rec_pages} '
        f'(legacy kernel: amdgpu.gttsize={rec_gtt_mib})'
    )

    pool_note = f", page_pool_size={pp_mib} MiB" if pp_mib is not None else ""
    if is_default_zero:
        eff_mib = int(ram_total_mib * 0.50) if ram_total_mib > 0 else None
        cap_s = (
            f"pages_limit=0 (Linux default 50% RAM = {eff_mib} / {ram_total_mib} MiB){pool_note}"
            if (eff_mib is not None and ram_total_mib > 0)
            else f"pages_limit=0 (Linux default 50% RAM cap){pool_note}"
        )
        checks.append(
            _make_check(
                "amd_ttm_pages_limit",
                status="WARN",
                category="amd_uma",
                title="AMD TTM unified page pool cap (ttm.pages_limit)",
                measured=cap_s,
                detail="ttm.pages_limit=0 uses the Linux default 50% RAM cap; set explicit GRUB params to unlock ~85% unified memory.",
                fix_cmd=grub_fix,
            )
        )
    elif pl_mib is not None and ram_total_mib > 0:
        vram_carveout_mib = sum(
            max(0, int(_to_int(g.get("vram_total_mib")) or 0))
            for g in amd_gpus
        )
        phys_uma_mib = ram_total_mib + vram_carveout_mib if (vram_carveout_mib > 0 and pl_mib > ram_total_mib) else ram_total_mib
        pct = 100.0 * float(pl_mib) / float(phys_uma_mib)
        os_pct = 100.0 * float(pl_mib) / float(ram_total_mib)
        if phys_uma_mib > ram_total_mib:
            measured = f"pages_limit={pl_mib} MiB ({pct:.1f}% of {phys_uma_mib} MiB phys UMA; {os_pct:.1f}% of {ram_total_mib} MiB OS RAM){pool_note}"
        else:
            measured = f"pages_limit={pl_mib} MiB ({pct:.1f}% of {ram_total_mib} MiB RAM){pool_note}"
        if pct < 50.0 or bool(ttm.get("below_half_ram")):
            checks.append(
                _make_check(
                    "amd_ttm_pages_limit",
                    status="FAIL",
                    category="amd_uma",
                    title="AMD TTM unified page pool cap (ttm.pages_limit)",
                    measured=measured,
                    detail="Linux TTM cap < 50% of system RAM artificially starves large AMD UMA models into OOM.",
                    fix_cmd=grub_fix,
                )
            )
        elif pct < 75.0:
            checks.append(
                _make_check(
                    "amd_ttm_pages_limit",
                    status="WARN",
                    category="amd_uma",
                    title="AMD TTM unified page pool cap (ttm.pages_limit)",
                    measured=measured,
                    detail="TTM pool is above 50% but below 75% RAM; raising to ~85% unlocks maximum model capacity.",
                    fix_cmd=grub_fix,
                )
            )
        else:
            checks.append(
                _make_check(
                    "amd_ttm_pages_limit",
                    status="PASS",
                    category="amd_uma",
                    title="AMD TTM unified page pool cap (ttm.pages_limit)",
                    measured=measured,
                    detail="TTM pool exposes >= 75% of unified system memory for GPU weights and KV cache.",
                )
            )
    else:
        checks.append(
            _make_check(
                "amd_ttm_pages_limit",
                status="UNKNOWN",
                category="amd_uma",
                title="AMD TTM unified page pool cap (ttm.pages_limit)",
                measured="ttm sysfs parameters unreadable",
                detail="Could not read /sys/module/ttm/parameters/pages_limit.",
                fix_cmd="cat /sys/module/ttm/parameters/pages_limit /sys/module/ttm/parameters/page_pool_size",
            )
        )

    # amdgpu GTT vs VRAM carve-out split
    for idx, g in enumerate(amd_gpus):
        vram_tot = _to_int(g.get("vram_total_mib"))
        gtt_tot = _to_int(g.get("gtt_total_mib"))
        vram_used = _to_int(g.get("vram_used_mib"))
        gtt_used = _to_int(g.get("gtt_used_mib"))
        is_uma = bool(g.get("is_uma")) or ("gfx1151" in str(g.get("arch") or "").lower())
        suffix = f"_{idx}" if len(amd_gpus) > 1 else ""
        if vram_tot is not None and gtt_tot is not None:
            v_str = f"VRAM={vram_tot} MiB" + (f" (used {vram_used})" if vram_used is not None else "")
            g_str = f"GTT={gtt_tot} MiB" + (f" (used {gtt_used})" if gtt_used is not None else "")
            measured = f"{v_str}, {g_str}"
            if is_uma and ram_total_mib > 0 and vram_tot > int(ram_total_mib * 0.25):
                checks.append(
                    _make_check(
                        f"amdgpu_gtt_vram_split{suffix}",
                        status="WARN",
                        category="amd_uma",
                        title="amdgpu static VRAM carve-out vs GTT split",
                        measured=measured,
                        detail="Large BIOS UMA carve-out pins RAM away from CPU/OS; prefer 512 MiB-4 GiB BIOS VRAM + dynamic GTT.",
                        fix_cmd="Set BIOS UMA Frame Buffer Size to 512M-4G and rely on ttm.pages_limit for unified pool.",
                    )
                )
            elif is_uma and ram_total_mib > 0 and gtt_tot < int(ram_total_mib * 0.50):
                checks.append(
                    _make_check(
                        f"amdgpu_gtt_vram_split{suffix}",
                        status="WARN",
                        category="amd_uma",
                        title="amdgpu static VRAM carve-out vs GTT split",
                        measured=measured,
                        detail="GTT aperture is under 50% of system RAM.",
                        fix_cmd=grub_fix,
                    )
                )
            else:
                checks.append(
                    _make_check(
                        f"amdgpu_gtt_vram_split{suffix}",
                        status="PASS",
                        category="amd_uma",
                        title="amdgpu static VRAM carve-out vs GTT split",
                        measured=measured,
                        detail="Dynamic GTT pool is sized cleanly without excessive static carve-out.",
                    )
                )
        else:
            checks.append(
                _make_check(
                    f"amdgpu_gtt_vram_split{suffix}",
                    status="UNKNOWN",
                    category="amd_uma",
                    title="amdgpu static VRAM carve-out vs GTT split",
                    measured="mem_info_vram_total / mem_info_gtt_total unavailable",
                    detail="amdgpu DRM sysfs memory counters not present.",
                )
            )

    # ACPI platform_profile check
    pprof = str(host.get("platform_profile") or "").strip().lower() or None
    if pprof is None and read_sysfs:
        pprof = _read_platform_profile(sys_base)
    if pprof is None:
        checks.append(
            _make_check(
                "amd_platform_profile",
                status="UNKNOWN",
                category="amd_uma",
                title="ACPI platform_profile power policy",
                measured="unreadable",
                detail="/sys/firmware/acpi/platform_profile not exposed on this kernel/board.",
            )
        )
    elif pprof == "performance":
        checks.append(
            _make_check(
                "amd_platform_profile",
                status="PASS",
                category="amd_uma",
                title="ACPI platform_profile power policy",
                measured=pprof,
                detail="Full STAPM/TDP envelope unlocked for sustained UMA bandwidth.",
            )
        )
    else:
        checks.append(
            _make_check(
                "amd_platform_profile",
                status="WARN",
                category="amd_uma",
                title="ACPI platform_profile power policy",
                measured=pprof,
                detail=f"platform_profile={pprof!r} throttles APU STAPM/power envelope during long prefill/decode.",
                fix_cmd="echo performance | sudo tee /sys/firmware/acpi/platform_profile",
            )
        )

    # --no-mmap (-lm none) advisory for AMD UMA
    if any(bool(g.get("is_uma")) or "gfx1151" in str(g.get("arch") or "").lower() or (_to_int(g.get("gtt_total_mib")) or 0) >= 8192 for g in amd_gpus):
        load_mode = str(host.get("load_mode") or "").strip().lower()
        no_mmap_ok = bool(host.get("no_mmap")) or load_mode == "none"
        if no_mmap_ok:
            checks.append(
                _make_check(
                    "amd_uma_no_mmap",
                    status="PASS",
                    category="amd_uma",
                    title="AMD UMA --no-mmap (-lm none) load mode",
                    measured="load_mode=none (--no-mmap active)",
                    detail="Avoids Linux page-cache/GTT double buffering and minor-fault jitter.",
                )
            )
        else:
            checks.append(
                _make_check(
                    "amd_uma_no_mmap",
                    status="WARN",
                    category="amd_uma",
                    title="AMD UMA --no-mmap (-lm none) load mode",
                    measured="advisory (verify -lm none vs -lm mmap)",
                    detail="On AMD UMA, mmap can double-buffer weights across page cache and GTT and trigger page-fault stalls.",
                    fix_cmd="Pass --no-mmap (llama-server) or -lm none (llama-bench); verify with rooflab probe --engine --model <gguf>",
                )
            )
    return checks


def _check_nvidia_gpus(
    nvidia_gpus: list[dict[str, Any]],
    *,
    nvml_info: dict[str, Any] | list[dict[str, Any]] | None,
    use_host_nvml: bool,
    smi_extra: Mapping[int, Mapping[str, Any]],
    smi_power: Mapping[int, Mapping[str, Any]] | None = None,
    cmd_runner: Callable[..., Any] | None = None,
    allow_smi_fallback: bool = False,
) -> list[dict[str, str]]:
    checks: list[dict[str, str]] = []
    smi_bar1_cache: dict[int, float] | None = None
    for idx, g in enumerate(nvidia_gpus):
        nv_over = _resolve_nvml_for_index(nvml_info, idx)
        if nv_over is None and use_host_nvml and (
            g.get("pstate") is None and g.get("memory_temp_c") is None and g.get("bar1_total_mib") is None
        ):
            nv_over = probe_nvml_device_telemetry(idx)
        merged: dict[str, Any] = dict(g)
        if idx in smi_extra:
            for k, v in smi_extra[idx].items():
                if v is not None and merged.get(k) is None:
                    merged[k] = v
        if smi_power and idx in smi_power:
            for k, v in smi_power[idx].items():
                if v is not None and merged.get(k) is None:
                    merged[k] = v
        if nv_over:
            for k, v in nv_over.items():
                if v is not None:
                    merged[k] = v

        gname = str(merged.get("name") or f"NVIDIA GPU {idx}")
        pfx = f"nvidia_gpu{idx}"
        tag = f"GPU{idx} ({gname})"

        # 1. P2 memory clock clamp under load (or active clocks.mem < clocks.max.mem)
        ps = _to_int(merged.get("pstate"))
        ps_lbl = str(merged.get("pstate_label") or (f"P{ps}" if ps is not None else ""))
        mem_clk = _to_float(merged.get("mem_clock_mhz"))
        max_mem_clk = _to_float(merged.get("max_mem_clock_mhz"))
        clk_note = (
            f", mem_clk={mem_clk:.0f}/{max_mem_clk:.0f} MHz"
            if (mem_clk is not None and max_mem_clk is not None and max_mem_clk > 0)
            else ""
        )
        clocks_valid = mem_clk is not None and max_mem_clk is not None and max_mem_clk > 0.0
        clamped_sub_max = clocks_valid and (mem_clk < 0.99 * max_mem_clk)
        if ps is None:
            if clocks_valid and mem_clk < 0.99 * max_mem_clk and mem_clk >= 0.75 * max_mem_clk:
                clk_delta, lost_gbps = _format_p2_bw_loss(merged, mem_clk, max_mem_clk, p0_label=True)
                bw_note = f" (est. ~-{lost_gbps:.0f} GB/s lost)" if lost_gbps is not None else ""
                checks.append(
                    _make_check(
                        f"{pfx}_p2_clamp",
                        status="WARN",
                        category="nvidia_gpu",
                        title=f"{tag} P2 memory clock clamp",
                        measured=f"P-state n/a{clk_note}{clk_delta}",
                        detail=(
                            f"Memory clock is clamped below maximum (clocks.current.memory < clocks.max.memory), "
                            f"cutting bandwidth-bound decode t/s{bw_note}. Safe user-space tip: restore P0 memory clock via NVML or record clock-adjusted A/B telemetry."
                        ),
                        fix_cmd=_nvml_mem_clock_restore_guidance(idx, mem_clk, max_mem_clk),
                    )
                )
            elif clocks_valid and mem_clk >= 0.99 * max_mem_clk:
                checks.append(
                    _make_check(
                        f"{pfx}_p2_clamp",
                        status="PASS",
                        category="nvidia_gpu",
                        title=f"{tag} P2 memory clock clamp",
                        measured=f"full clock{clk_note}",
                        detail="Memory clock matches P0 maximum (no CUDA Force P2 memory clock clamp).",
                    )
                )
            else:
                checks.append(
                    _make_check(
                        f"{pfx}_p2_clamp",
                        status="UNKNOWN",
                        category="nvidia_gpu",
                        title=f"{tag} P2 memory clock clamp",
                        measured="P-state unavailable",
                        detail="NVML performance state could not be read.",
                        fix_cmd=f"nvidia-smi -i {idx} --query-gpu=pstate,clocks.current.memory,clocks.max.memory --format=csv",
                    )
                )
        elif ps == 2 or ps_lbl.upper() == "P2":
            clk_delta, lost_gbps = _format_p2_bw_loss(merged, mem_clk, max_mem_clk, p0_label=False)
            bw_note = f" (est. ~-{lost_gbps:.0f} GB/s lost)" if lost_gbps is not None else ""
            checks.append(
                _make_check(
                    f"{pfx}_p2_clamp",
                    status="WARN",
                    category="nvidia_gpu",
                    title=f"{tag} P2 memory clock clamp",
                    measured=f"P2{clk_note}{clk_delta}",
                    detail=(
                        f"CUDA Force P2 State clamps GDDR6/GDDR6X memory clock (clocks.mem < clocks.max.mem), "
                        f"cutting bandwidth-bound decode t/s{bw_note}. Safe user-space tip: verify P0 vs P2 under active "
                        "compute load and record clock-adjusted A/B telemetry; rootless users cannot unlock Force P2 without CAP_SYS_ADMIN."
                    ),
                    fix_cmd=_nvml_mem_clock_restore_guidance(idx, mem_clk, max_mem_clk),
                )
            )
        elif ps in (0, 1):
            if clamped_sub_max:
                clk_delta, lost_gbps = _format_p2_bw_loss(merged, mem_clk, max_mem_clk, p0_label=True)
                bw_note = f" (~-{lost_gbps:.0f} GB/s lost)" if lost_gbps is not None else ""
                checks.append(
                    _make_check(
                        f"{pfx}_p2_clamp",
                        status="WARN",
                        category="nvidia_gpu",
                        title=f"{tag} P2 memory clock clamp",
                        measured=f"{ps_lbl}{clk_note}{clk_delta}",
                        detail=(
                            f"Memory clock is below P0 maximum (clocks.mem < clocks.max.mem) in active state, "
                            f"cutting effective VRAM bandwidth{bw_note}. Safe user-space tip: restore P0 memory clock via NVML or use clock-adjusted A/B stats."
                        ),
                        fix_cmd=_nvml_mem_clock_restore_guidance(idx, mem_clk, max_mem_clk),
                    )
                )
            else:
                gpu_util = _to_float(merged.get("gpu_util_pct"))
                vram_used = _to_float(merged.get("vram_used_mib"))
                idle_p0_snapshot = (
                    gpu_util is not None
                    and gpu_util < 5.0
                    and (vram_used is None or vram_used < 256.0)
                )
                if idle_p0_snapshot:
                    checks.append(
                        _make_check(
                            f"{pfx}_p2_clamp",
                            status="WARN",
                            category="nvidia_gpu",
                            title=f"{tag} P2 memory clock clamp",
                            measured=f"{ps_lbl} (idle snapshot util={gpu_util:.0f}%, unverified){clk_note}",
                            detail=(
                                "GPU was sampled in P0 while idle (utilization < 5%); NVIDIA Force-P2 "
                                "memory clock clamping activates only under CUDA compute load. Re-verify "
                                "P-state and clocks.current.memory during an active inference workload."
                            ),
                            fix_cmd=(
                                f"nvidia-smi -i {idx} --query-gpu=pstate,clocks.current.memory,clocks.max.memory "
                                "--format=csv -l 1  # verify P0 vs P2 under active CUDA load"
                            ),
                        )
                    )
                else:
                    checks.append(
                        _make_check(
                            f"{pfx}_p2_clamp",
                            status="PASS",
                            category="nvidia_gpu",
                            title=f"{tag} P2 memory clock clamp",
                            measured=f"{ps_lbl}{clk_note}",
                            detail="Peak performance P-state active without P2 memory clock clamp.",
                        )
                    )
        else:
            checks.append(
                _make_check(
                    f"{pfx}_p2_clamp",
                    status="UNKNOWN",
                    category="nvidia_gpu",
                    title=f"{tag} P2 memory clock clamp",
                    measured=f"{ps_lbl} (idle/low-power, unverified){clk_note}",
                    detail=(
                        "GPU was sampled idle in a low-power P-state; P0 vs P2 memory clock clamp "
                        "cannot be certified without active CUDA load."
                    ),
                    fix_cmd=(
                        f"nvidia-smi -i {idx} --query-gpu=pstate,clocks.current.memory,clocks.max.memory "
                        "--format=csv -l 1  # verify P0 vs P2 under active CUDA load"
                    ),
                )
            )

        # 1b. Sub-TDP power limit check (power.limit < power.default_limit)
        power_lim = _to_float(merged.get("power_limit_w"))
        default_tdp = _to_float(merged.get("default_power_limit_w") or merged.get("power_default_limit_w"))
        if power_lim is not None and default_tdp is not None and default_tdp > 0.0:
            if power_lim < 0.97 * default_tdp:
                drop_w = default_tdp - power_lim
                drop_pct = 100.0 * drop_w / default_tdp
                checks.append(
                    _make_check(
                        f"{pfx}_power_limit",
                        status="WARN",
                        category="nvidia_gpu",
                        title=f"{tag} sub-TDP power limit",
                        measured=f"{power_lim:.0f} W / {default_tdp:.0f} W default TDP (-{drop_w:.0f} W, -{drop_pct:.1f}%)",
                        detail=(
                            f"Active GPU power limit ({power_lim:.0f} W) is capped below default board TDP ({default_tdp:.0f} W), "
                            "risking SW_POWER_CAP clock sag during sustained decode and prefill."
                        ),
                        fix_cmd=_nvml_power_limit_restore_guidance(idx, default_tdp),
                    )
                )
            else:
                checks.append(
                    _make_check(
                        f"{pfx}_power_limit",
                        status="PASS",
                        category="nvidia_gpu",
                        title=f"{tag} power limit vs default TDP",
                        measured=f"{power_lim:.0f} W / {default_tdp:.0f} W default TDP",
                        detail="GPU power management limit is at or above default board TDP.",
                    )
                )
        else:
            checks.append(
                _make_check(
                    f"{pfx}_power_limit",
                    status="UNKNOWN",
                    category="nvidia_gpu",
                    title=f"{tag} power limit vs default TDP",
                    measured="power.limit / default_limit unavailable",
                    detail="Active and default board TDP limits could not both be read.",
                )
            )

        # 2. GDDR6X memory junction temperature (NVML_FI_DEV_MEMORY_TEMP Field 82)
        mem_temp = _to_float(merged.get("memory_temp_c"))
        if mem_temp is None:
            if _gpu_likely_has_vram_temp_sensor(merged):
                temp_meas = "unavailable (NVML Field 82 probe failed or blocked by driver/permissions)"
                temp_detail = (
                    f"{gname} architecture/memory class supports NVML_FI_DEV_MEMORY_TEMP "
                    f"(Field {NVML_FI_DEV_MEMORY_TEMP}); check libnvidia-ml access, container permissions, "
                    "or driver version. On bare-metal Linux GDDR6X hosts where NVML Field 82 is unavailable, "
                    "the userspace `gddr6` BAR0 tool (with kernel `iomem=relaxed`) can read junction temp directly."
                )
            else:
                temp_meas = "unavailable (not exposed on pre-Ampere/non-GDDR6X sensors)"
                temp_detail = (
                    f"NVML_FI_DEV_MEMORY_TEMP (Field {NVML_FI_DEV_MEMORY_TEMP}) is supported on "
                    "Ampere+ GDDR6X/GDDR7/HBM GPUs such as RTX 3090."
                )
            checks.append(
                _make_check(
                    f"{pfx}_memory_temp",
                    status="UNKNOWN",
                    category="nvidia_gpu",
                    title=f"{tag} GDDR6X/VRAM temp (NVML Field {NVML_FI_DEV_MEMORY_TEMP})",
                    measured=temp_meas,
                    detail=temp_detail,
                )
            )
        elif mem_temp >= 105.0:
            checks.append(
                _make_check(
                    f"{pfx}_memory_temp",
                    status="FAIL",
                    category="nvidia_gpu",
                    title=f"{tag} GDDR6X/VRAM temp (NVML Field {NVML_FI_DEV_MEMORY_TEMP})",
                    measured=f"{mem_temp:.1f} C (>= 105 C critical)",
                    detail="GDDR6X junction temperature reached thermal throttle/damage ceiling (>= 105 C).",
                    fix_cmd="Raise GPU fan curve, improve chassis airflow, or repad VRAM before running sustained inference.",
                )
            )
        elif mem_temp >= 95.0:
            checks.append(
                _make_check(
                    f"{pfx}_memory_temp",
                    status="WARN",
                    category="nvidia_gpu",
                    title=f"{tag} GDDR6X/VRAM temp (NVML Field {NVML_FI_DEV_MEMORY_TEMP})",
                    measured=f"{mem_temp:.1f} C (>= 95 C hot)",
                    detail="GDDR6X junction temperature is >= 95 C and approaching thermal throttle.",
                    fix_cmd="Increase fan speed / case airflow to keep NVML Field 82 memory temp < 95 C under load.",
                )
            )
        else:
            checks.append(
                _make_check(
                    f"{pfx}_memory_temp",
                    status="PASS",
                    category="nvidia_gpu",
                    title=f"{tag} GDDR6X/VRAM temp (NVML Field {NVML_FI_DEV_MEMORY_TEMP})",
                    measured=f"{mem_temp:.1f} C",
                    detail="Memory junction temperature is comfortably below 95 C warning threshold.",
                )
            )

        # 3. PCIe link gen / width downtraining
        p_gen = _to_int(merged.get("pcie_gen"))
        p_width = _to_int(merged.get("pcie_width"))
        p_gen_max = _to_int(merged.get("pcie_gen_max"))
        p_width_max = _to_int(merged.get("pcie_width_max"))
        if p_gen is not None and p_width is not None:
            max_s = (
                f" (max Gen{p_gen_max} x{p_width_max})"
                if (p_gen_max is not None and p_width_max is not None)
                else ""
            )
            measured = f"PCIe Gen{p_gen} x{p_width}{max_s}"
            width_down = p_width_max is not None and p_width < p_width_max
            gen_down = p_gen_max is not None and p_gen < p_gen_max
            abs_low = (p_width_max is None and p_width < 8) or (p_gen_max is None and p_gen <= 1)
            if width_down or (p_width_max is None and p_width < 8):
                checks.append(
                    _make_check(
                        f"{pfx}_pcie_link",
                        status="WARN",
                        category="pcie_bus",
                        title=f"{tag} PCIe link gen/width",
                        measured=measured,
                        detail="PCIe lane width is downtrained, cutting H2D/D2H bandwidth for hybrid CPU-GPU offload.",
                        fix_cmd="Check primary x16 slot seating, bifurcation, and riser cable; verify nvidia-smi -q -d PCIE.",
                    )
                )
            elif gen_down or abs_low:
                checks.append(
                    _make_check(
                        f"{pfx}_pcie_link",
                        status="WARN",
                        category="pcie_bus",
                        title=f"{tag} PCIe link gen/width",
                        measured=measured,
                        detail="PCIe link generation is below max (may be idle ASPM downclock or BIOS Gen limit).",
                        fix_cmd="Re-check link gen under active GPU load or set PCIe Link Speed in BIOS (disable ASPM for server).",
                    )
                )
            else:
                checks.append(
                    _make_check(
                        f"{pfx}_pcie_link",
                        status="PASS",
                        category="pcie_bus",
                        title=f"{tag} PCIe link gen/width",
                        measured=measured,
                        detail="PCIe link negotiated at expected generation and lane width.",
                    )
                )

            # 3b. Logits D2H tax relative to TPOT on current PCIe lane width/gen
            from .roofline_probe import estimate_pcie_unidir_gbps

            bw_h2d = estimate_pcie_unidir_gbps(p_gen, p_width, pcie_gen_max=p_gen_max, pstate=ps, fallback=13.0)
            bw_d2h = _to_float(merged.get("pcie_d2h_gbps")) or round(bw_h2d * 0.95, 2)
            vocab_n = _to_int(merged.get("vocab_size")) or 262144
            ref_tpot_us = _to_float(merged.get("pred_tpot_us")) or 5000.0
            vocab_d2h_us = (float(vocab_n) * 4.0) / (max(0.2, float(bw_d2h)) * 1000.0)
            pct_tpot = 100.0 * vocab_d2h_us / max(1.0, float(ref_tpot_us))
            d2h_measured = f"~{vocab_d2h_us:.1f} us ({pct_tpot:.1f}% of {ref_tpot_us:.0f} us TPOT @ {vocab_n} vocab, {bw_d2h:.2f} GB/s)"
            has_explicit_vocab = merged.get("vocab_size") is not None
            if (width_down or gen_down or abs_low or has_explicit_vocab) and pct_tpot > 3.0:
                checks.append(
                    _make_check(
                        f"{pfx}_vocab_d2h",
                        status="WARN",
                        category="pcie_bus",
                        title=f"{tag} logits D2H tax (vocab={vocab_n})",
                        measured=d2h_measured,
                        detail="FP32 logits D2H exceeds 3% of decode TPOT due to PCIe bandwidth/downgrade; CPU sampling stalls every token.",
                        fix_cmd="Pass --backend-sampling (-bs) with GPU-Argmax or run `rooflab fit` to inspect model-level D2H impact.",
                    )
                )
            else:
                checks.append(
                    _make_check(
                        f"{pfx}_vocab_d2h",
                        status="PASS",
                        category="pcie_bus",
                        title=f"{tag} logits D2H tax (vocab={vocab_n})",
                        measured=d2h_measured,
                        detail="FP32 logits D2H transfer stays <= 3% of decode TPOT or link runs at full lane width.",
                    )
                )
        else:
            checks.append(
                _make_check(
                    f"{pfx}_pcie_link",
                    status="UNKNOWN",
                    category="pcie_bus",
                    title=f"{tag} PCIe link gen/width",
                    measured="PCIe telemetry unavailable",
                    detail="Could not determine current PCIe generation and width.",
                )
            )

        # 4. ReBAR / BAR1 aperture (< VRAM)
        bar1_tot = _to_float(merged.get("bar1_total_mib"))
        if bar1_tot is None and allow_smi_fallback:
            if smi_bar1_cache is None:
                smi_bar1_cache = _query_nvidia_smi_bar1_mib(cmd_runner)
            bar1_tot = _to_float(smi_bar1_cache.get(idx))
            if bar1_tot is not None:
                merged["bar1_total_mib"] = bar1_tot
        rebar = merged.get("rebar_enabled")
        vram_tot = _to_float(merged.get("vram_total_mib"))
        cc_maj = _to_int(merged.get("cc_major"))
        if bar1_tot is not None:
            vram_s = f" vs {vram_tot:.0f} MiB VRAM" if vram_tot is not None else ""
            measured = f"BAR1={bar1_tot:.0f} MiB{vram_s}"
            rebar_short = (vram_tot is not None and bar1_tot < 0.90 * vram_tot) or (rebar is False)
            if rebar_short:
                if cc_maj is not None and 0 < cc_maj < 7:
                    checks.append(
                        _make_check(
                            f"{pfx}_rebar_bar1",
                            status="PASS",
                            category="nvidia_gpu",
                            title=f"{tag} ReBAR / BAR1 aperture",
                            measured=f"{measured} (pre-Turing fixed BAR1)",
                            detail="Pre-Turing GPU generation lacks native Resizable BAR; 256 MiB BAR1 is expected.",
                        )
                    )
                else:
                    checks.append(
                        _make_check(
                            f"{pfx}_rebar_bar1",
                            status="WARN",
                            category="nvidia_gpu",
                            title=f"{tag} ReBAR / BAR1 aperture",
                            measured=measured,
                            detail="BAR1 aperture < VRAM indicates Resizable BAR is disabled (256 MiB legacy window slows host transfers).",
                            fix_cmd="Enable Above 4G Decoding + Resizable BAR in BIOS/UEFI.",
                        )
                    )
            else:
                checks.append(
                    _make_check(
                        f"{pfx}_rebar_bar1",
                        status="PASS",
                        category="nvidia_gpu",
                        title=f"{tag} ReBAR / BAR1 aperture",
                        measured=measured,
                        detail="Resizable BAR exposes full VRAM aperture.",
                    )
                )
        elif rebar is False:
            checks.append(
                _make_check(
                    f"{pfx}_rebar_bar1",
                    status="WARN",
                    category="nvidia_gpu",
                    title=f"{tag} ReBAR / BAR1 aperture",
                    measured="rebar_enabled=False",
                    detail="Resizable BAR disabled.",
                    fix_cmd="Enable Above 4G Decoding + Resizable BAR in BIOS/UEFI.",
                )
            )
        elif rebar is True:
            checks.append(
                _make_check(
                    f"{pfx}_rebar_bar1",
                    status="PASS",
                    category="nvidia_gpu",
                    title=f"{tag} ReBAR / BAR1 aperture",
                    measured="rebar_enabled=True",
                    detail="Resizable BAR enabled.",
                )
            )
        else:
            checks.append(
                _make_check(
                    f"{pfx}_rebar_bar1",
                    status="UNKNOWN",
                    category="nvidia_gpu",
                    title=f"{tag} ReBAR / BAR1 aperture",
                    measured="BAR1 aperture unreadable",
                    detail="NVML BAR1 info unavailable.",
                )
            )

        # 5. Display-attached baseline VRAM usage
        vram_used = _to_float(merged.get("vram_used_mib"))
        disp_active = merged.get("display_active")
        if vram_used is not None and vram_tot is not None and vram_tot > 0:
            used_pct = 100.0 * vram_used / vram_tot
            disp_tag = " [display active]" if disp_active else ""
            measured = f"{vram_used:.0f} / {vram_tot:.0f} MiB ({used_pct:.1f}%){disp_tag}"
            high_baseline = (
                used_pct >= 15.0
                or vram_used >= 1024.0
                or (vram_tot <= 8192.0 and vram_used >= 250.0)
            )
            if high_baseline:
                checks.append(
                    _make_check(
                        f"{pfx}_display_vram",
                        status="WARN",
                        category="nvidia_gpu",
                        title=f"{tag} baseline display/desktop VRAM usage",
                        measured=measured,
                        detail="Significant baseline VRAM is occupied before inference (reduces KV headroom and graph margin).",
                        fix_cmd="Check `nvidia-smi`; close desktop/browser GPU apps or set compute headroom accordingly.",
                    )
                )
            else:
                checks.append(
                    _make_check(
                        f"{pfx}_display_vram",
                        status="PASS",
                        category="nvidia_gpu",
                        title=f"{tag} baseline display/desktop VRAM usage",
                        measured=measured,
                        detail="Baseline VRAM consumption is low.",
                    )
                )
        else:
            checks.append(
                _make_check(
                    f"{pfx}_display_vram",
                    status="UNKNOWN",
                    category="nvidia_gpu",
                    title=f"{tag} baseline display/desktop VRAM usage",
                    measured="VRAM usage unreadable",
                    detail="Could not query GPU memory usage.",
                )
            )
    return checks


def _check_apple_uma(
    host: Mapping[str, Any],
    *,
    cmd_runner: Callable[..., Any] | None,
    allow_sysctl_probe: bool,
) -> list[dict[str, str]]:
    checks: list[dict[str, str]] = []
    ram_total_mib = _to_int(host.get("ram_total_mib")) or 0
    wired_rec = int(ram_total_mib * 0.80) if ram_total_mib > 0 else 0
    wired_val = _to_int(host.get("iogpu_wired_limit_mb"))
    if wired_val is None and allow_sysctl_probe:
        rc, out = _invoke_cmd(["sysctl", "-n", "iogpu.wired_limit_mb"], cmd_runner=cmd_runner)
        if rc == 0 and out.strip():
            wired_val = _to_int(out.strip())

    rec_cmd = f"sudo sysctl iogpu.wired_limit_mb={wired_rec}" if wired_rec > 0 else "sysctl iogpu.wired_limit_mb"
    if wired_val is None:
        checks.append(
            _make_check(
                "apple_wired_limit",
                status="UNKNOWN",
                category="apple_uma",
                title="Apple Metal iogpu.wired_limit_mb",
                measured="unreadable",
                detail="Optional macOS Metal wired memory cap (never auto-applied).",
                fix_cmd=f"sysctl iogpu.wired_limit_mb  # optional advisory: {rec_cmd}",
            )
        )
    elif wired_val == 0 or (ram_total_mib > 0 and wired_val < int(ram_total_mib * 0.70)):
        checks.append(
            _make_check(
                "apple_wired_limit",
                status="WARN",
                category="apple_uma",
                title="Apple Metal iogpu.wired_limit_mb",
                measured=f"{wired_val} MiB ({'macOS default' if wired_val == 0 else 'below 70% RAM'})",
                detail="Default Metal wired ceiling (~66-75% RAM) can block very large unified models.",
                fix_cmd=f"{rec_cmd}  # advisory only, resets on reboot",
            )
        )
    else:
        checks.append(
            _make_check(
                "apple_wired_limit",
                status="PASS",
                category="apple_uma",
                title="Apple Metal iogpu.wired_limit_mb",
                measured=f"{wired_val} MiB (RAM {ram_total_mib} MiB)",
                detail="Metal wired limit allows >= 70% of unified RAM.",
            )
        )

    checks.append(
        _make_check(
            "apple_mlx_vs_metal",
            status="PASS",
            category="apple_uma",
            title="Apple Silicon engine guidance (MLX vs llama.cpp Metal)",
            measured=f"Unified Memory ({ram_total_mib} MiB)" if ram_total_mib > 0 else "Apple Silicon UMA",
            detail="Use MLX (mlx_lm.server) for native Safetensors/4-bit batching; use llama.cpp Metal (--no-mmap) for GGUF.",
            fix_cmd="rooflab autopilot --engine mlx --model <repo_or_path>",
        )
    )
    return checks


def _check_general_host(
    host: Mapping[str, Any],
    *,
    sys_name: str,
    sys_base: Path,
    read_sysfs: bool,
) -> list[dict[str, str]]:
    checks: list[dict[str, str]] = []
    ram_tot = _to_int(host.get("ram_total_mib")) or 0
    ram_avail = _to_int(host.get("ram_available_mib"))
    swap_used = _to_int(host.get("swap_used_mib"))
    vm_swap_kb = _to_int(host.get("vm_swap_kb"))

    # 1. SwapUsed / VmSwap
    if (vm_swap_kb is not None and vm_swap_kb > 0) or (swap_used is not None and swap_used > 256):
        measured = (
            f"VmSwap={vm_swap_kb} kB, SwapUsed={swap_used or 0} MiB"
            if vm_swap_kb is not None and vm_swap_kb > 0
            else f"SwapUsed={swap_used} MiB"
        )
        checks.append(
            _make_check(
                "host_swap_used",
                status="FAIL",
                category="memory",
                title="Active SwapUsed / VmSwap",
                measured=measured,
                detail="Active swap pages violate zero-swap determinism and cause tail-latency spikes.",
                fix_cmd="sudo swapoff -a && sudo swapon -a  # flush swap before benchmarking (never auto-applied)",
            )
        )
    elif swap_used is not None and swap_used > 0:
        checks.append(
            _make_check(
                "host_swap_used",
                status="WARN",
                category="memory",
                title="Active SwapUsed / VmSwap",
                measured=f"SwapUsed={swap_used} MiB",
                detail="Non-zero OS swap detected; flush swap before running statistical A/B gates.",
                fix_cmd="sudo swapoff -a && sudo swapon -a",
            )
        )
    elif swap_used is not None:
        checks.append(
            _make_check(
                "host_swap_used",
                status="PASS",
                category="memory",
                title="Active SwapUsed / VmSwap",
                measured="0 MiB swap used",
                detail="Zero active swap; clean timing floor.",
            )
        )
    else:
        checks.append(
            _make_check(
                "host_swap_used",
                status="UNKNOWN",
                category="memory",
                title="Active SwapUsed / VmSwap",
                measured="swap metrics unavailable",
                detail="Could not inspect host swap telemetry.",
            )
        )

    # 2. CPU scaling governor (Linux)
    if sys_name != "darwin":
        gov = str(host.get("scaling_governor") or "").strip().lower() or None
        if gov is None and read_sysfs:
            gov = _read_scaling_governor(sys_base)
        if gov is None:
            checks.append(
                _make_check(
                    "cpu_scaling_governor",
                    status="UNKNOWN",
                    category="cpu",
                    title="CPU cpufreq scaling_governor",
                    measured="unavailable (VM/container or cpufreq absent)",
                    detail="/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor not exposed.",
                )
            )
        elif gov in ("powersave", "conservative", "ondemand"):
            checks.append(
                _make_check(
                    "cpu_scaling_governor",
                    status="WARN",
                    category="cpu",
                    title="CPU cpufreq scaling_governor",
                    measured=gov,
                    detail=f"Governor={gov!r} introduces frequency ramp lag on hybrid CPU MoE and launch threads.",
                    fix_cmd="echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor",
                )
            )
        else:
            note = (
                "Dynamic boost governor active (or set performance for lowest jitter)."
                if gov == "schedutil"
                else "CPU frequency governor locked for peak boost responsiveness."
            )
            checks.append(
                _make_check(
                    "cpu_scaling_governor",
                    status="PASS",
                    category="cpu",
                    title="CPU cpufreq scaling_governor",
                    measured=gov,
                    detail=note,
                )
            )

    # 3. ulimit -c core-dump guard
    core_soft: int | None = None
    if "rlimit_core" in host and host["rlimit_core"] is not None:
        rc_val = host["rlimit_core"]
        if isinstance(rc_val, (list, tuple)) and len(rc_val) >= 1:
            core_soft = _to_int(rc_val[0])
        else:
            core_soft = _to_int(rc_val)
    elif resource is not None:
        try:
            soft, _hard = resource.getrlimit(resource.RLIMIT_CORE)
            core_soft = int(soft)
        except Exception:
            core_soft = None

    if core_soft is None:
        checks.append(
            _make_check(
                "ulimit_core",
                status="UNKNOWN",
                category="host",
                title="Core-dump guard (ulimit -c)",
                measured="unavailable",
                detail="RLIMIT_CORE could not be queried.",
                fix_cmd="ulimit -c 0",
            )
        )
    elif core_soft == 0:
        checks.append(
            _make_check(
                "ulimit_core",
                status="PASS",
                category="host",
                title="Core-dump guard (ulimit -c)",
                measured="0 bytes (disabled)",
                detail="Prevents multi-GiB crash dumps from filling disk on OOM.",
            )
        )
    else:
        lbl = "unlimited" if core_soft < 0 else f"{core_soft} bytes"
        checks.append(
            _make_check(
                "ulimit_core",
                status="WARN",
                category="host",
                title="Core-dump guard (ulimit -c)",
                measured=lbl,
                detail="Non-zero core dump limit can dump multi-GiB model memory onto disk on crash.",
                fix_cmd="ulimit -c 0",
            )
        )

    # 4. MemAvailable headroom
    if ram_tot > 0 and ram_avail is not None:
        avail_pct = 100.0 * float(ram_avail) / float(ram_tot)
        measured = f"{ram_avail} / {ram_tot} MiB ({avail_pct:.1f}% available)"
        if ram_avail < 2048 or avail_pct < 15.0:
            checks.append(
                _make_check(
                    "host_mem_available",
                    status="FAIL",
                    category="memory",
                    title="Host MemAvailable headroom",
                    measured=measured,
                    detail="Critically low MemAvailable risks page-cache thrashing, OOM kills, or swap.",
                    fix_cmd="Close memory-heavy processes or drop clean caches only if safe; keep >= 20% RAM free.",
                )
            )
        elif ram_avail < 4096 or avail_pct < 30.0:
            checks.append(
                _make_check(
                    "host_mem_available",
                    status="WARN",
                    category="memory",
                    title="Host MemAvailable headroom",
                    measured=measured,
                    detail="Moderate MemAvailable headroom; large GGUF loads may evict page cache.",
                    fix_cmd="Close idle browser/IDE tabs before loading large models.",
                )
            )
        else:
            checks.append(
                _make_check(
                    "host_mem_available",
                    status="PASS",
                    category="memory",
                    title="Host MemAvailable headroom",
                    measured=measured,
                    detail="Healthy free host RAM headroom for weights, KV, and OS page cache.",
                )
            )
    else:
        checks.append(
            _make_check(
                "host_mem_available",
                status="UNKNOWN",
                category="memory",
                title="Host MemAvailable headroom",
                measured="RAM telemetry unavailable",
                detail="Could not determine MemAvailable / MemTotal.",
            )
        )
    return checks


def _check_toolchain_path_shadowing(
    host: Mapping[str, Any],
    *,
    sys_name: str,
    host_injected: bool,
) -> list[dict[str, str]]:
    """Detect non-system `as` binaries earlier in PATH that shadow `/usr/bin/as` and break gcc/nvcc."""
    if sys_name != "linux":
        return []
    raw_entries = host.get("path_as_entries")
    candidates: list[str] = []
    if isinstance(raw_entries, Sequence) and not isinstance(raw_entries, (str, bytes)):
        candidates = [str(p).strip() for p in raw_entries if str(p).strip()]
    elif not host_injected:
        for d in os.environ.get("PATH", "").split(os.pathsep):
            if not d:
                continue
            cand = Path(d) / "as"
            if cand.is_file() and os.access(cand, os.X_OK):
                candidates.append(str(cand))
    if not candidates:
        return []
    first = candidates[0]
    norm_first = str(Path(first))
    std_prefixes = ("/usr/bin/as", "/bin/as", "/usr/local/bin/as")
    if norm_first in std_prefixes:
        return []
    return [
        _make_check(
            "host_toolchain_as_shadow",
            status="WARN",
            category="host",
            title="Linux assembler PATH shadowing (/usr/bin/as)",
            measured=f"first `as` in PATH is {norm_first} (shadows /usr/bin/as)",
            detail=(
                "A non-system `as` executable appears ahead of `/usr/bin/as` in PATH, which can break "
                "`gcc` / `nvcc` kernel compilation unless `-B/usr/bin` or standard PATH ordering is restored."
            ),
            fix_cmd="export PATH=/usr/bin:/bin:$PATH",
        )
    ]


def _check_pcie_aer_counters(
    host: Mapping[str, Any],
    nvidia_gpus: Sequence[Mapping[str, Any]],
    *,
    sys_base: Path,
    read_sysfs: bool,
) -> list[dict[str, str]]:
    """Inspect Linux PCIe AER error counters (`aer_dev_correctable/nonfatal/fatal`) when readable."""
    if not nvidia_gpus:
        return []
    aer_map = host.get("pcie_aer") if isinstance(host.get("pcie_aer"), Mapping) else None
    checks: list[dict[str, str]] = []
    for idx, gpu in enumerate(nvidia_gpus):
        bus_id = str(gpu.get("pci_bus_id") or "").strip().lower()
        if len(bus_id) == 16 and bus_id.startswith("00000000:"):
            bus_id = bus_id[4:]
        corr: int | None = None
        nonfatal: int | None = None
        fatal: int | None = None
        if isinstance(aer_map, Mapping):
            entry = aer_map.get(str(idx)) or aer_map.get(bus_id) or aer_map
            if isinstance(entry, Mapping):
                corr = _to_int(entry.get("correctable"))
                nonfatal = _to_int(entry.get("nonfatal"))
                fatal = _to_int(entry.get("fatal"))
        elif read_sysfs and bus_id:
            dev_dir = sys_base / "bus" / "pci" / "devices" / bus_id
            for fname, target in (
                ("aer_dev_correctable", "c"),
                ("aer_dev_nonfatal", "n"),
                ("aer_dev_fatal", "f"),
            ):
                p = dev_dir / fname
                if p.is_file():
                    try:
                        total = 0
                        for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
                            parts = ln.strip().split()
                            if len(parts) >= 2 and parts[0].upper().startswith("TOTAL_ERR"):
                                v = _to_int(parts[1])
                                if v is not None:
                                    total = v
                        if target == "c":
                            corr = total
                        elif target == "n":
                            nonfatal = total
                        else:
                            fatal = total
                    except OSError:
                        pass
        if corr is None and nonfatal is None and fatal is None:
            continue
        c_val = int(corr or 0)
        n_val = int(nonfatal or 0)
        f_val = int(fatal or 0)
        pfx = f"nvidia_gpu{idx}"
        tag = f"GPU {idx}"
        measured = f"correctable={c_val}, nonfatal={n_val}, fatal={f_val}"
        if f_val > 0 or n_val > 0:
            checks.append(
                _make_check(
                    f"{pfx}_pcie_aer",
                    status="FAIL",
                    category="nvidia_gpu",
                    title=f"{tag} PCIe AER link error counters",
                    measured=measured,
                    detail="Non-zero PCIe nonfatal/fatal AER errors indicate link instability or Thunderbolt/riser faults.",
                    fix_cmd="Inspect `dmesg | grep -i aer` and reseat PCIe riser / Thunderbolt cable.",
                )
            )
        elif c_val > 0:
            checks.append(
                _make_check(
                    f"{pfx}_pcie_aer",
                    status="WARN",
                    category="nvidia_gpu",
                    title=f"{tag} PCIe AER link error counters",
                    measured=measured,
                    detail="PCIe correctable AER retries detected; link replays can inflate H2D/D2H tail latency.",
                    fix_cmd="Monitor PCIe replay counter under active load (`rooflab doctor --json`).",
                )
            )
        else:
            checks.append(
                _make_check(
                    f"{pfx}_pcie_aer",
                    status="PASS",
                    category="nvidia_gpu",
                    title=f"{tag} PCIe AER link error counters",
                    measured=measured,
                    detail="Zero PCIe AER correctable/nonfatal/fatal link errors.",
                )
            )
    return checks


def run_doctor(
    *,
    host_info: dict[str, Any] | None = None,
    nvml_info: dict[str, Any] | list[dict[str, Any]] | None = None,
    proc_root: str | Path | None = None,
    sys_root: str | Path | None = None,
    nvidia_params_path: str | Path | None = None,
    cmd_runner: Callable[..., Any] | None = None,
    out_path: str | Path | None = None,
    check_flags: Sequence[str] | None = None,
    kv_dtype: str | None = None,
    proposal_text: str | None = None,
    calibration_ledger: str | Path | None = None,
    falsification_registry_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run zero-root system pitfall checks across AMD UMA, NVIDIA, Apple UMA, and Linux host.

    Never writes or applies privileged kernel/BIOS/sysctl changes; returns structured
    checks and copy-paste advisory `fix_cmd` strings only.
    """
    sys_base = Path(sys_root) if sys_root is not None else Path("/sys")
    proc_base = Path(proc_root) if proc_root is not None else Path("/proc")
    host_injected = host_info is not None

    if host_info is None:
        drm_arg = (sys_base / "class" / "drm") if sys_root is not None else None
        ttm_arg = (sys_base / "module" / "ttm" / "parameters") if sys_root is not None else None
        nv_cb = (lambda idx: _resolve_nvml_for_index(nvml_info, idx) or {}) if nvml_info is not None else None
        host = dict(
            detect_host_hardware(
                bench_mem=False,
                drm_root=drm_arg,
                ttm_root=ttm_arg,
                proc_root=proc_root,
                cmd_runner=cmd_runner,
                nvml_probe_fn=nv_cb,
            )
        )
    else:
        host = dict(host_info)

    if proc_root is not None:
        mem_ov = _parse_meminfo(proc_base)
        for k, v in mem_ov.items():
            if host.get(k) is None or not host_injected:
                host[k] = v

    sys_name = str(host.get("system") or platform.system()).strip().lower()
    read_sysfs = (not host_injected) or (sys_root is not None)

    gpus = [dict(g) for g in (host.get("gpus") or []) if isinstance(g, Mapping)]
    if not gpus and isinstance(nvml_info, Mapping) and nvml_info.get("available"):
        gpus.append(
            {
                "vendor": "NVIDIA",
                "name": str(nvml_info.get("name") or "NVIDIA GPU"),
                "is_uma": False,
            }
        )

    amd_gpus = [
        g for g in gpus
        if str(g.get("vendor") or "").lower() == "amd"
        or "gfx" in str(g.get("arch") or "").lower()
        or "radeon" in str(g.get("name") or "").lower()
        or "strix" in str(g.get("name") or "").lower()
    ]
    nvidia_gpus = [g for g in gpus if str(g.get("vendor") or "").lower() == "nvidia"]
    apple_gpus = [
        g for g in gpus
        if str(g.get("vendor") or "").lower() == "apple"
        or "apple" in str(g.get("arch") or "").lower()
        or "metal" in str(g.get("arch") or "").lower()
    ]

    checks: list[dict[str, str]] = []

    has_amd_uma = bool(amd_gpus)
    if has_amd_uma:
        checks.extend(_check_amd_uma(host, amd_gpus, sys_base=sys_base, read_sysfs=read_sysfs))

    if nvidia_gpus:
        allow_smi = (not host_injected) or (cmd_runner is not None)
        smi_extra: dict[int, dict[str, Any]] = {}
        smi_power: dict[int, dict[str, Any]] = {}
        if allow_smi:
            smi_extra = _query_nvidia_smi_extra(cmd_runner)
            smi_power = _query_nvidia_smi_power_limits(cmd_runner)
        checks.extend(
            _check_nvidia_gpus(
                nvidia_gpus,
                nvml_info=nvml_info,
                use_host_nvml=(not host_injected and cmd_runner is None),
                smi_extra=smi_extra,
                smi_power=smi_power,
                cmd_runner=cmd_runner,
                allow_smi_fallback=allow_smi,
            )
        )
        checks.extend(
            _check_nvidia_multi_gpu_p2p(
                nvidia_gpus,
                host,
                cmd_runner=cmd_runner,
                allow_smi=allow_smi,
            )
        )

    checks.extend(
        _check_nvidia_profiling_counters(
            host,
            nvidia_gpus,
            proc_base=proc_base,
            host_injected=host_injected,
            proc_root=proc_root,
            nvidia_params_path=nvidia_params_path,
        )
    )

    if nvidia_gpus:
        checks.extend(
            _check_pcie_aer_counters(
                host,
                nvidia_gpus,
                sys_base=sys_base,
                read_sysfs=read_sysfs,
            )
        )

    if sys_name == "darwin" or apple_gpus:
        checks.extend(
            _check_apple_uma(
                host,
                cmd_runner=cmd_runner,
                allow_sysctl_probe=(sys_name == "darwin" and (not host_injected or cmd_runner is not None)),
            )
        )

    checks.extend(_check_general_host(host, sys_name=sys_name, sys_base=sys_base, read_sysfs=read_sysfs))
    checks.extend(
        _check_toolchain_path_shadowing(
            host,
            sys_name=sys_name,
            host_injected=host_injected,
        )
    )

    fals_guard = check_known_falsifications(
        flags=check_flags,
        kv_dtype=kv_dtype,
        proposal_text=proposal_text,
        registry_path=falsification_registry_path,
    )
    if fals_guard["flagged_count"] > 0:
        matched_ids = ", ".join(str(m["id"]) for m in fals_guard["matches"])
        first_alt = str(fals_guard["matches"][0].get("recommended_alternative") or "")
        checks.append(
            _make_check(
                "falsification_guard",
                status="WARN",
                category="advisor",
                title=f"Disproven path(s) flagged: {matched_ids}",
                measured=f"{fals_guard['flagged_count']} / {fals_guard['registry_count']} disproven rules matched",
                detail="Empirically disproven flags or settings avoid known losses / quality regressions.",
                fix_cmd=first_alt,
            )
        )
    else:
        checks.append(
            _make_check(
                "falsification_guard",
                status="PASS",
                category="advisor",
                title="Known falsification registry screen",
                measured=f"0 / {fals_guard['registry_count']} disproven rules triggered",
                detail="Screening candidate configs against disproven optimization history prevents regressions.",
            )
        )

    cal_summary: dict[str, Any] | None = None
    if calibration_ledger is not None:
        cal_summary = summarize_calibration_ledger(calibration_ledger)
        n_cal = int(cal_summary.get("n_entries") or 0)
        mape = cal_summary.get("mape_pct")
        cal_status = "WARN" if (mape is not None and float(mape) > 15.0) else "PASS"
        cal_meas = (
            f"n={n_cal}, MAPE={mape}%, scale={cal_summary.get('calibration_scale_factor')}"
            if n_cal > 0
            else "n=0 entries"
        )
        checks.append(
            _make_check(
                "roofline_calibration",
                status=cal_status,
                category="advisor",
                title="Roofline prediction calibration MAPE",
                measured=cal_meas,
                detail="Tracks predicted_us vs measured_us MAPE across hardware profiles.",
                fix_cmd="Run rooflines with --calibration-ledger calibration.jsonl to update scale factors."
                if cal_status == "WARN"
                else "",
            )
        )

    counts = {"PASS": 0, "WARN": 0, "FAIL": 0, "UNKNOWN": 0}
    for chk in checks:
        counts[chk["status"]] = counts.get(chk["status"], 0) + 1

    worst_rank = max((_STATUS_RANK.get(c["status"], 0) for c in checks), default=0)
    overall = next((st for st, r in _STATUS_RANK.items() if r == worst_rank), "UNKNOWN")

    recommendations = [
        {
            "id": c["id"],
            "status": c["status"],
            "title": c["title"],
            "fix_cmd": c["fix_cmd"],
        }
        for c in checks
        if c["status"] in ("WARN", "FAIL") and c["fix_cmd"]
    ]

    sanitized_gpus = [
        {k: v for k, v in g.items() if str(k).lower() != "uuid"}
        for g in gpus
        if isinstance(g, Mapping)
    ]

    report = {
        "schema_version": DOCTOR_SCHEMA_VERSION,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "read_only": True,
        "overall_status": overall,
        "summary": {
            "total": len(checks),
            "pass": counts["PASS"],
            "warn": counts["WARN"],
            "fail": counts["FAIL"],
            "unknown": counts["UNKNOWN"],
        },
        "host": {
            "system": sys_name,
            "cpu_model": _ascii_clean(host.get("cpu_model") or "unknown"),
            "physical_cores": _to_int(host.get("physical_cores")) or 0,
            "ram_total_mib": _to_int(host.get("ram_total_mib")) or 0,
            "ram_available_mib": _to_int(host.get("ram_available_mib")),
            "swap_used_mib": _to_int(host.get("swap_used_mib")),
            "gpus": sanitized_gpus,
        },
        "checks": checks,
        "recommendations": recommendations,
        "falsification_guard": fals_guard,
        "calibration_summary": cal_summary,
    }
    if out_path is not None:
        write_doctor_json(report, out_path)
    return report


def _wrap_text(text: str, width: int) -> list[str]:
    w_lim = max(1, int(width))
    clean = _ascii_clean(text)
    if len(clean) <= w_lim:
        return [clean]
    words = clean.split(" ")
    lines: list[str] = []
    cur = ""
    for w in words:
        if len(w) > w_lim:
            if cur:
                lines.append(cur)
                cur = ""
            for start in range(0, len(w) - w_lim, w_lim):
                lines.append(w[start : start + w_lim])
            rem = len(w) % w_lim
            cur = w[-(rem or w_lim) :]
        elif not cur:
            cur = w
        elif len(cur) + 1 + len(w) <= w_lim:
            cur = f"{cur} {w}"
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines or [""]


def render_doctor_ascii(report: Mapping[str, Any], *, max_width: int = 78) -> str:
    """Render a crisp pure-ASCII Glass-Box diagnostic table (<= 78 cols, zero em/en-dashes)."""
    w = max(64, min(78, int(max_width)))
    inner = w - 4
    bar = "+" + "-" * (w - 2) + "+"

    def _row(text: str) -> str:
        c = _ascii_clean(text)
        if len(c) > inner:
            c = c[: inner - 3] + "..."
        return f"| {c:<{inner}} |"

    def _wrapped_rows(prefix: str, text: str) -> list[str]:
        indent = " " * len(prefix)
        out_rows: list[str] = []
        avail = max(16, inner - len(prefix))
        for idx, chunk in enumerate(_wrap_text(text, avail)):
            head = prefix if idx == 0 else indent
            out_rows.append(_row(f"{head}{chunk}"))
        return out_rows

    host = report.get("host") or {}
    summary = report.get("summary") or {}
    gpus = host.get("gpus") or []
    gpu_str = ", ".join(str(g.get("name") or g.get("vendor") or "GPU") for g in gpus) if gpus else "None (CPU-only)"
    ram_tot = host.get("ram_total_mib") or 0
    ram_av = host.get("ram_available_mib")
    ram_s = f"{ram_av}/{ram_tot} MiB avail" if ram_av is not None else f"{ram_tot} MiB total"

    lines: list[str] = [
        bar,
        _row(f"ROOFLAB DOCTOR | Overall: {report.get('overall_status', 'UNKNOWN')} (zero-root scan)"),
        _row(f"Host: {host.get('system', '?')} | CPU: {host.get('cpu_model', 'unknown')}"),
        _row(f"RAM : {ram_s} | GPU: {gpu_str}"),
        _row(
            f"Summary: PASS={summary.get('pass', 0)} WARN={summary.get('warn', 0)} "
            f"FAIL={summary.get('fail', 0)} UNKNOWN={summary.get('unknown', 0)}"
        ),
        bar,
    ]

    badge_map = {"PASS": "[PASS]", "WARN": "[WARN]", "FAIL": "[FAIL]", "UNKNOWN": "[????]"}
    for chk in report.get("checks") or []:
        st = str(chk.get("status") or "UNKNOWN").upper()
        badge = badge_map.get(st, "[????]")
        cat = str(chk.get("category") or "host")
        lines.extend(_wrapped_rows(f"{badge} ", f"[{cat}] {chk.get('title', chk.get('id', ''))}"))
        lines.extend(_wrapped_rows("       ", f"Measured: {chk.get('measured', 'n/a')}"))
        if st in ("WARN", "FAIL") and chk.get("fix_cmd"):
            lines.extend(_wrapped_rows("       ", f"Fix: {chk['fix_cmd']}"))
        elif st == "PASS" and chk.get("fix_cmd"):
            lines.extend(_wrapped_rows("       ", f"Tip: {chk['fix_cmd']}"))

    lines.append(bar)
    return "\n".join(lines) + "\n"


def _assert_finite(obj: Any) -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float in doctor report: {obj}")
    elif isinstance(obj, Mapping):
        for v in obj.values():
            _assert_finite(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _assert_finite(v)


def _atomic_write_text(path: str | Path, text: str) -> Path:
    """Write text atomically via a sibling temp file, refusing symlinks."""
    target = Path(path)
    if target.is_symlink():
        raise OSError(f"Refusing to write through symlink: {target}")
    for parent in target.parents:
        if parent.is_symlink() and not parent.is_dir():
            raise OSError(f"Refusing to write through symlinked parent: {parent}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        raise OSError(f"Refusing to overwrite symlink: {target}")
    if target.exists() and target.is_dir():
        raise IsADirectoryError(f"Output path is a directory: {target}")
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def doctor_to_json(report: Mapping[str, Any]) -> str:
    """Serialize doctor report to strict finite JSON (`allow_nan=False`)."""
    _assert_finite(report)
    return json.dumps(report, indent=2, allow_nan=False) + "\n"


def write_doctor_json(report: Mapping[str, Any], out_path: str | Path) -> Path:
    """Serialize and atomically write a doctor report JSON file (refusing symlinks)."""
    return _atomic_write_text(out_path, doctor_to_json(report))
