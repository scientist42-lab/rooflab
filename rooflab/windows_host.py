"""Zero-dependency Windows host hardware detection and doctor guidance helpers.

Pure Python >= 3.10 standard library (ctypes, winreg, subprocess, struct).
Never modifies system settings or runs privileged commands; all probes are read-only
and all doctor remediation hints are copy-paste advisory strings for Windows terminals.
"""

from __future__ import annotations

import ctypes
import os
import platform
import re
import struct
import subprocess
import sys
from collections.abc import Callable, Mapping
from typing import Any

__all__ = [
    "check_windows_amd_uma",
    "check_windows_general_host",
    "collect_windows_host_info",
    "detect_windows_cpu",
    "detect_windows_cpu_isa",
    "detect_windows_display_adapters",
    "detect_windows_memory",
    "detect_windows_physical_cores",
    "detect_windows_power_plan",
    "is_windows_system",
    "parse_powercfg_output",
    "parse_windows_display_adapter",
    "windows_nvml_mem_clock_restore_guidance",
    "windows_nvml_power_limit_restore_guidance",
    "windows_swap_fix_guidance",
]

def _win_guid(d1: int, d2: int, d3: int, d4: int, d5: int) -> str:
    """Format a canonical Win32 DEFINE_GUID(Data1..Data4) tuple as a lowercase GUID string."""
    return f"{d1:08x}-{d2:04x}-{d3:04x}-{d4:04x}-{d5:012x}"


# Standard Microsoft Win32 GUID_DEVCLASS_DISPLAY (devguid.h)
_DISPLAY_CLASS_GUID = _win_guid(0x4D36E968, 0xE325, 0x11CE, 0xBFC1, 0x08002BE10318)
_DISPLAY_CLASS_SUBKEY = rf"SYSTEM\CurrentControlSet\Control\Class\{{{_DISPLAY_CLASS_GUID}}}"
_CPU0_SUBKEY = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"

# Win32 IsProcessorFeaturePresent feature IDs (stable Windows 10/11 ABI)
_PF_ARM_NEON_INSTRUCTIONS_AVAILABLE = 19
_PF_ARM_V8_INSTRUCTIONS_AVAILABLE = 29
_PF_AVX2_INSTRUCTIONS_AVAILABLE = 40
_PF_AVX512F_INSTRUCTIONS_AVAILABLE = 41
_PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE = 43

# Standard Microsoft Windows power scheme GUIDs (powrprof.h, language-independent)
_GUID_HIGH_PERFORMANCE = _win_guid(0x8C5E7FDA, 0xE8BF, 0x4A96, 0x9A85, 0xA6E23A8C635C)
_GUID_ULTIMATE_PERFORMANCE = _win_guid(0xE9A42B02, 0xD5DF, 0x448D, 0xAA00, 0x03F14749EB61)
_GUID_BALANCED = _win_guid(0x381B4222, 0xF694, 0x41F0, 0x9685, 0xFF5BB260DF2E)
_GUID_POWER_SAVER = _win_guid(0xA1841308, 0x3541, 0x4FAB, 0xBC81, 0xF71556F20B4A)

_POWER_PLAN_GUIDS: dict[str, str] = {
    _GUID_HIGH_PERFORMANCE: "high_performance",
    _GUID_ULTIMATE_PERFORMANCE: "ultimate_performance",
    _GUID_BALANCED: "balanced",
    _GUID_POWER_SAVER: "power_saver",
}

_VIRTUAL_ADAPTER_TOKENS: tuple[str, ...] = (
    "microsoft basic display",
    "microsoft remote display",
    "hyper-v video",
    "vmware svga",
    "virtualbox graphics",
    "parsec virtual",
    "indirect display",
    "citrix indirect",
    "rdpdd",
    "qemu",
)

_PCI_VEN_RE = re.compile(r"VEN_([0-9A-Fa-f]{4})", re.IGNORECASE)
_PCI_DEV_RE = re.compile(r"DEV_([0-9A-Fa-f]{4})", re.IGNORECASE)
_POWERCFG_RE = re.compile(
    r"([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})(?:\s*\(([^)]+)\))?"
)


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def is_windows_system(sys_name: str | None = None) -> bool:
    """Return True when sys_name (or current platform) denotes Windows."""
    name = (sys_name if sys_name is not None else platform.system()).strip().lower()
    return name.startswith("win")


def _load_kernel32(kernel32: Any = None) -> Any:
    if kernel32 is not None:
        return kernel32
    if sys.platform != "win32":
        return None
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return None
    return getattr(windll, "kernel32", None)


def _load_winreg(winreg_mod: Any = None) -> Any:
    if winreg_mod is not None:
        return winreg_mod
    if sys.platform != "win32":
        return None
    try:
        import winreg
    except ImportError:
        return None
    return winreg


def _to_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return round(float(val))
    except (TypeError, ValueError):
        return None


def _decode_reg_byte_size(raw: Any) -> int | None:
    """Decode Windows registry VRAM size (REG_QWORD, REG_DWORD, or little-endian REG_BINARY)."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        if raw <= 0:
            return None
        return raw
    if isinstance(raw, (bytes, bytearray)):
        if len(raw) >= 8:
            val = struct.unpack_from("<Q", raw, 0)[0]
            return int(val) if val > 0 else None
        if len(raw) >= 4:
            val = struct.unpack_from("<I", raw, 0)[0]
            return int(val) if val > 0 else None
    return None


def detect_windows_memory(*, kernel32: Any = None) -> dict[str, int | None]:
    """Query physical RAM and Windows commit/pagefile headroom via GlobalMemoryStatusEx."""
    empty: dict[str, int | None] = {
        "ram_total_mib": 0,
        "ram_available_mib": 0,
        "commit_limit_mib": None,
        "commit_used_mib": None,
        "swap_used_mib": None,
    }
    k32 = _load_kernel32(kernel32)
    if k32 is None:
        return empty
    fn = getattr(k32, "GlobalMemoryStatusEx", None)
    if fn is None:
        return empty

    mem = _MemoryStatusEx()
    mem.dwLength = ctypes.sizeof(_MemoryStatusEx)
    try:
        ok = fn(ctypes.byref(mem))
    except (OSError, ValueError, TypeError, AttributeError):
        return empty
    if not ok or int(mem.ullTotalPhys) <= 0:
        return empty

    mib = 1024 * 1024
    ram_total_mib = int(mem.ullTotalPhys) // mib
    ram_avail_mib = max(0, min(ram_total_mib, int(mem.ullAvailPhys) // mib))
    commit_limit_mib = int(mem.ullTotalPageFile) // mib if int(mem.ullTotalPageFile) > 0 else None
    commit_avail_mib = int(mem.ullAvailPageFile) // mib if int(mem.ullTotalPageFile) > 0 else None
    commit_used_mib: int | None = None
    swap_overflow_mib: int | None = None
    if commit_limit_mib is not None and commit_avail_mib is not None:
        commit_used_mib = max(0, commit_limit_mib - commit_avail_mib)
        # In Win32 GlobalMemoryStatusEx, ullTotalPageFile is the commit limit (RAM + pagefile).
        # Committed memory above physical RAM is the strict lower bound on forced pagefile spill.
        swap_overflow_mib = max(0, commit_used_mib - ram_total_mib)

    return {
        "ram_total_mib": ram_total_mib,
        "ram_available_mib": ram_avail_mib,
        "commit_limit_mib": commit_limit_mib,
        "commit_used_mib": commit_used_mib,
        "swap_used_mib": swap_overflow_mib,
    }


def detect_windows_physical_cores(*, kernel32: Any = None) -> int:
    """Count physical CPU cores via Win32 GetLogicalProcessorInformationEx(RelationProcessorCore)."""
    k32 = _load_kernel32(kernel32)
    if k32 is None:
        return 0
    fn = getattr(k32, "GetLogicalProcessorInformationEx", None)
    if fn is None:
        return 0

    buf_len = ctypes.c_uint32(0)
    try:
        fn(ctypes.c_int(0), None, ctypes.byref(buf_len))
        if int(buf_len.value) < 8 or int(buf_len.value) > 16 * 1024 * 1024:
            return 0
        buf = (ctypes.c_ubyte * int(buf_len.value))()
        ok = fn(ctypes.c_int(0), ctypes.byref(buf), ctypes.byref(buf_len))
    except (OSError, ValueError, TypeError, AttributeError):
        return 0
    if not ok:
        return 0

    raw = bytes(buf)[: int(buf_len.value)]
    cores = 0
    offset = 0
    limit = len(raw)
    while offset + 8 <= limit:
        rel, rec_size = struct.unpack_from("<II", raw, offset)
        if rec_size < 8 or offset + rec_size > limit:
            break
        if rel == 0:
            cores += 1
        offset += rec_size
    return cores


def detect_windows_cpu_isa(*, kernel32: Any = None) -> list[str]:
    """Detect active CPU vector ISA flags via Win32 IsProcessorFeaturePresent."""
    k32 = _load_kernel32(kernel32)
    if k32 is None:
        return []
    fn = getattr(k32, "IsProcessorFeaturePresent", None)
    if fn is None:
        return []

    isa: list[str] = []
    checks = (
        (_PF_AVX2_INSTRUCTIONS_AVAILABLE, "AVX2"),
        (_PF_AVX512F_INSTRUCTIONS_AVAILABLE, "AVX512F"),
        (_PF_ARM_NEON_INSTRUCTIONS_AVAILABLE, "NEON"),
        (_PF_ARM_V8_INSTRUCTIONS_AVAILABLE, "NEON"),
        (_PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE, "DOTPROD"),
    )
    for feat_id, label in checks:
        if label in isa:
            continue
        try:
            if fn(ctypes.c_uint32(feat_id)):
                isa.append(label)
        except (OSError, ValueError, TypeError, AttributeError):
            break
    return isa


def detect_windows_cpu(
    *,
    winreg_mod: Any = None,
    kernel32: Any = None,
    processor_fallback: str | None = None,
) -> dict[str, Any]:
    """Detect Windows CPU marketing name, physical core count, logical CPUs, and ISA flags."""
    cpu_model = "unknown"
    wr = _load_winreg(winreg_mod)
    if wr is not None:
        try:
            with wr.OpenKey(wr.HKEY_LOCAL_MACHINE, _CPU0_SUBKEY) as key:
                raw_name, _rtype = wr.QueryValueEx(key, "ProcessorNameString")
                cleaned = " ".join(str(raw_name or "").split())
                if cleaned:
                    cpu_model = cleaned
        except (OSError, ValueError, TypeError, AttributeError):
            cpu_model = "unknown"

    if cpu_model == "unknown":
        proc_s = (
            processor_fallback
            if processor_fallback is not None
            else platform.processor()
        ).strip()
        if proc_s:
            cpu_model = proc_s

    logical = os.cpu_count() or 1
    phys = detect_windows_physical_cores(kernel32=kernel32)
    isa = detect_windows_cpu_isa(kernel32=kernel32)
    return {
        "cpu_model": cpu_model,
        "logical_cpus": logical,
        "physical_cores": phys,
        "cpu_isa": isa,
    }


def parse_powercfg_output(output: str) -> dict[str, str | None]:
    """Parse `powercfg /getactivescheme` output across localized Windows installs."""
    text = str(output or "").strip()
    if not text:
        return {"guid": None, "name": None, "normalized": None}
    m = _POWERCFG_RE.search(text)
    if not m:
        return {"guid": None, "name": None, "normalized": None}
    guid = m.group(1).lower()
    raw_name = (m.group(2) or "").strip() or None
    norm = _POWER_PLAN_GUIDS.get(guid)
    if norm is None and raw_name:
        low = raw_name.lower()
        if "ultimate" in low or "ultimativ" in low:
            norm = "ultimate_performance"
        elif "high performance" in low or "hochleistung" in low or "hochstleistung" in low or "performance" in low:
            norm = "high_performance"
        elif "power saver" in low or "energiespar" in low or "battery saver" in low:
            norm = "power_saver"
        elif "balanced" in low or "ausbalanciert" in low:
            norm = "balanced"
        else:
            norm = re.sub(r"[^a-z0-9]+", "_", low).strip("_") or None
    return {"guid": guid, "name": raw_name, "normalized": norm}


def detect_windows_power_plan(
    *,
    cmd_runner: Callable[..., Any] | None = None,
    allow_live: bool = True,
) -> dict[str, str | None]:
    """Read active Windows power scheme via `powercfg /getactivescheme` (read-only)."""
    empty: dict[str, str | None] = {"guid": None, "name": None, "normalized": None}
    cmd = ["powercfg", "/getactivescheme"]
    if cmd_runner is not None:
        try:
            res = cmd_runner(cmd, capture_output=True, text=True, timeout=3.0)
        except TypeError:
            try:
                res = cmd_runner(cmd)
            except (OSError, ValueError, RuntimeError):
                return empty
        except (OSError, ValueError, RuntimeError):
            return empty
        if isinstance(res, tuple) and len(res) >= 2:
            rc, out = int(res[0]), str(res[1] or "")
        else:
            rc = int(getattr(res, "returncode", 1))
            out = str(getattr(res, "stdout", "") or "")
        return parse_powercfg_output(out) if rc == 0 else empty

    if not allow_live or sys.platform != "win32":
        return empty
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return empty
    if proc.returncode != 0:
        return empty
    return parse_powercfg_output(proc.stdout)


def parse_windows_display_adapter(values: Mapping[str, Any]) -> dict[str, Any] | None:
    """Normalize one Windows display-adapter registry key into a rooflab GPU entry."""
    name = " ".join(str(values.get("DriverDesc") or "").split())
    if not name:
        return None
    name_low = name.lower()
    if any(tok in name_low for tok in _VIRTUAL_ADAPTER_TOKENS):
        return None

    provider = str(values.get("ProviderName") or "").strip().lower()
    match_id = str(values.get("MatchingDeviceId") or "").strip()
    ven_m = _PCI_VEN_RE.search(match_id)
    dev_m = _PCI_DEV_RE.search(match_id)
    ven_hex = ven_m.group(1).lower() if ven_m else ""
    dev_hex = f"0x{dev_m.group(1).lower()}" if dev_m else ""

    if ven_hex == "10de" or "nvidia" in provider or any(k in name_low for k in ("nvidia", "geforce", "quadro", "rtx", "gtx", "tesla")):
        vendor = "NVIDIA"
    elif ven_hex == "1002" or "amd" in provider or "advanced micro devices" in provider or any(k in name_low for k in ("radeon", "amd", "firepro", "instinct")):
        vendor = "AMD"
    elif ven_hex == "8086" or "intel" in provider or "intel" in name_low or "arc" in name_low:
        vendor = "Intel"
    else:
        return None

    raw_bytes = _decode_reg_byte_size(values.get("HardwareInformation.qwMemorySize"))
    if raw_bytes is None:
        raw_bytes = _decode_reg_byte_size(values.get("HardwareInformation.MemorySize"))
    vram_mib = int(raw_bytes // (1024 * 1024)) if raw_bytes is not None else None
    if vram_mib is not None and vram_mib <= 0:
        vram_mib = None

    arch = ""
    is_uma = False
    if vendor == "AMD":
        if dev_hex == "0x1586" or any(tok in name_low for tok in ("8060s", "8050s", "strix halo")):
            arch = "gfx1151"
            is_uma = True
        elif any(tok in name_low for tok in ("680m",)):
            arch = "gfx1035"
            is_uma = True
        elif any(tok in name_low for tok in ("780m", "880m", "890m", "radeon(tm) graphics", "radeon graphics")):
            is_uma = True
    elif vendor == "Intel":
        is_discrete_arc = bool(re.search(r"\barc\b.*?\b[ab]\d{3}\b", name_low)) or (
            vram_mib is not None and vram_mib >= 4096 and "arc" in name_low
        )
        if not is_discrete_arc and any(tok in name_low for tok in ("uhd", "iris", "integrated", "graphics")):
            is_uma = True

    entry: dict[str, Any] = {
        "vendor": vendor,
        "name": name,
        "arch": arch,
        "is_uma": is_uma,
        "vram_total_mib": vram_mib,
        "vram_used_mib": None,
        "vram_free_mib": None,
        "source": "windows_registry",
    }
    if dev_hex:
        entry["pci_device_id"] = dev_hex
    return entry


def detect_windows_display_adapters(*, winreg_mod: Any = None) -> list[dict[str, Any]]:
    """Enumerate installed physical display adapters from the Windows registry (zero subprocesses)."""
    wr = _load_winreg(winreg_mod)
    if wr is None:
        return []

    adapters: list[dict[str, Any]] = []
    seen_names: set[tuple[str, str]] = set()
    try:
        root_key = wr.OpenKey(wr.HKEY_LOCAL_MACHINE, _DISPLAY_CLASS_SUBKEY)
    except (OSError, ValueError, TypeError, AttributeError):
        return []

    with root_key:
        idx = 0
        while idx < 64:
            try:
                sub_name = wr.EnumKey(root_key, idx)
            except OSError:
                break
            idx += 1
            if not re.fullmatch(r"\d{4}", str(sub_name)):
                continue
            vals: dict[str, Any] = {}
            try:
                with wr.OpenKey(root_key, sub_name) as sub_key:
                    for field in (
                        "DriverDesc",
                        "ProviderName",
                        "MatchingDeviceId",
                        "HardwareInformation.qwMemorySize",
                        "HardwareInformation.MemorySize",
                    ):
                        try:
                            val, _rtype = wr.QueryValueEx(sub_key, field)
                            vals[field] = val
                        except OSError:
                            continue
            except OSError:
                continue
            parsed = parse_windows_display_adapter(vals)
            if parsed is None:
                continue
            dedup_key = (str(parsed["vendor"]).lower(), str(parsed["name"]).lower())
            if dedup_key in seen_names:
                continue
            seen_names.add(dedup_key)
            adapters.append(parsed)
    return adapters


def collect_windows_host_info(
    *,
    cmd_runner: Callable[..., Any] | None = None,
    allow_live: bool = True,
    kernel32: Any = None,
    winreg_mod: Any = None,
) -> dict[str, Any]:
    """Collect Windows CPU, memory, power plan, and registry display adapters via stdlib only."""
    use_native = allow_live or (kernel32 is not None) or (winreg_mod is not None)
    cpu = (
        detect_windows_cpu(winreg_mod=winreg_mod, kernel32=kernel32)
        if use_native
        else {
            "cpu_model": "unknown",
            "logical_cpus": os.cpu_count() or 1,
            "physical_cores": 0,
            "cpu_isa": [],
        }
    )
    mem = (
        detect_windows_memory(kernel32=kernel32)
        if use_native
        else {
            "ram_total_mib": 0,
            "ram_available_mib": 0,
            "commit_limit_mib": None,
            "commit_used_mib": None,
            "swap_used_mib": None,
        }
    )
    power = detect_windows_power_plan(cmd_runner=cmd_runner, allow_live=allow_live)
    gpus = detect_windows_display_adapters(winreg_mod=winreg_mod) if use_native else []
    return {
        **cpu,
        **mem,
        "power_plan": power.get("normalized"),
        "power_plan_name": power.get("name"),
        "power_plan_guid": power.get("guid"),
        "display_adapters": gpus,
    }


def windows_nvml_mem_clock_restore_guidance(
    idx: int,
    mem_clk: float | None,
    max_mem_clk: float | None,
) -> str:
    """Return zero-dependency Windows ctypes nvml.dll memory clock restore & reset guidance."""
    target_mhz = round(max_mem_clk) if (max_mem_clk is not None and max_mem_clk > 0) else 0
    delta_mhz = (
        round(max_mem_clk - mem_clk)
        if (mem_clk is not None and max_mem_clk is not None and max_mem_clk > mem_clk)
        else 0
    )
    offset_hint = delta_mhz * 2 if delta_mhz > 0 else 500
    lock_call = (
        f"nv.nvmlDeviceSetMemoryLockedClocks(h,{target_mhz},{target_mhz})"
        if target_mhz > 0
        else "nv.nvmlDeviceSetMemoryLockedClocks(h,MAX_MEM_MHZ,MAX_MEM_MHZ)"
    )
    return (
        f"Windows ctypes nvml.dll restore/reset (run in Administrator PowerShell/cmd if driver-locked): "
        f'python -c "import ctypes as c; nv=c.CDLL(\'nvml.dll\'); nv.nvmlInit_v2(); '
        f"h=c.c_void_p(); nv.nvmlDeviceGetHandleByIndex_v2({idx},c.byref(h)); "
        f'{lock_call}; nv.nvmlDeviceSetMemClkVfOffset(h,{offset_hint}); nv.nvmlShutdown()" '
        f"| reset: nvmlDeviceResetMemoryLockedClocks(h), nvmlDeviceSetMemClkVfOffset(h,0), or nvidia-smi -i {idx} -rmc"
    )


def windows_nvml_power_limit_restore_guidance(idx: int, default_tdp_w: float) -> str:
    """Return zero-dependency Windows ctypes nvml.dll power-limit restore & reset guidance."""
    target_w = round(default_tdp_w)
    target_mw = target_w * 1000
    return (
        f"Windows ctypes nvml.dll restore/reset (run in Administrator PowerShell/cmd): "
        f'python -c "import ctypes as c; nv=c.CDLL(\'nvml.dll\'); nv.nvmlInit_v2(); '
        f"h=c.c_void_p(); nv.nvmlDeviceGetHandleByIndex_v2({idx},c.byref(h)); "
        f'nv.nvmlDeviceSetPowerManagementLimit(h,{target_mw}); nv.nvmlShutdown()" '
        f"| or: nvidia-smi -i {idx} -pl {target_w} (default TDP via nvmlDeviceGetPowerManagementDefaultLimit)"
    )


def windows_swap_fix_guidance() -> str:
    """Return Windows-native remediation guidance for pagefile/commit pressure."""
    return (
        "Close memory-heavy apps or reduce model offload so Committed memory stays below physical RAM "
        "(check Task Manager -> Performance -> Memory -> Committed)."
    )


def _make_check(
    check_id: str,
    *,
    status: str,
    category: str,
    title: str,
    measured: str,
    detail: str,
    fix_cmd: str = "",
) -> dict[str, str]:
    return {
        "id": check_id,
        "status": status.upper(),
        "category": category,
        "title": title,
        "measured": measured,
        "detail": detail,
        "fix_cmd": fix_cmd,
    }


def check_windows_amd_uma(
    host: Mapping[str, Any],
    amd_gpus: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Return Windows-native AMD GPU / UMA checks without Linux GRUB/sysfs hints."""
    checks: list[dict[str, str]] = []
    ram_total_mib = _to_int(host.get("ram_total_mib")) or 0

    for idx, g in enumerate(amd_gpus):
        suffix = f"_{idx}" if len(amd_gpus) > 1 else ""
        gname = str(g.get("name") or "AMD Radeon GPU")
        vram_tot = _to_int(g.get("vram_total_mib"))
        is_uma = bool(g.get("is_uma")) or ("gfx1151" in str(g.get("arch") or "").lower())
        if is_uma:
            wddm_shared_mib = int(ram_total_mib * 0.50) if ram_total_mib > 0 else None
            parts = []
            if vram_tot is not None:
                parts.append(f"BIOS/Dedicated VRAM={vram_tot} MiB")
            if wddm_shared_mib is not None:
                parts.append(f"WDDM default shared pool ~{wddm_shared_mib} MiB (50% of {ram_total_mib} MiB RAM)")
            measured = ", ".join(parts) if parts else f"{gname} (Windows UMA)"
            if ram_total_mib >= 32768 and vram_tot is not None and vram_tot <= 8192:
                checks.append(
                    _make_check(
                        f"amd_windows_uma_allocation{suffix}",
                        status="WARN",
                        category="amd_uma",
                        title="Windows AMD UMA Variable Graphics Memory / BIOS carve-out",
                        measured=measured,
                        detail=(
                            "Windows WDDM caps shared GPU memory at ~50% RAM; large unified models (> 50% RAM) "
                            "need higher dedicated allocation via AMD Software: Adrenalin (Variable Graphics Memory) or BIOS UMA."
                        ),
                        fix_cmd=(
                            "AMD Software: Adrenalin -> Performance -> Tuning -> Variable Graphics Memory "
                            "(or BIOS UMA Frame Buffer Size) for models exceeding 50% RAM."
                        ),
                    )
                )
            else:
                checks.append(
                    _make_check(
                        f"amd_windows_uma_allocation{suffix}",
                        status="PASS",
                        category="amd_uma",
                        title="Windows AMD UMA Variable Graphics Memory / BIOS carve-out",
                        measured=measured,
                        detail="Windows AMD UMA memory topology detected; tune Variable Graphics Memory if loading > 50% RAM.",
                    )
                )
        else:
            measured = f"{gname}, VRAM={vram_tot} MiB" if vram_tot is not None else gname
            checks.append(
                _make_check(
                    f"amd_windows_vram{suffix}",
                    status="PASS" if vram_tot is not None else "UNKNOWN",
                    category="amd_gpu",
                    title="Windows AMD discrete GPU VRAM",
                    measured=measured,
                    detail="Benchmark Vulkan vs ROCm HIP on Windows for your model quantization.",
                )
            )

    if any(bool(g.get("is_uma")) or "gfx1151" in str(g.get("arch") or "").lower() for g in amd_gpus):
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
                    detail="Avoids OS file-cache and GPU allocation double-buffering.",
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
                    detail="On AMD UMA, mmap can double-buffer weights across Windows file cache and GPU memory.",
                    fix_cmd="Pass --no-mmap (llama-server) or -lm none (llama-bench); verify with rooflab probe --engine --model <gguf>",
                )
            )
    return checks


def check_windows_general_host(
    host: Mapping[str, Any],
    *,
    cmd_runner: Callable[..., Any] | None = None,
    allow_powercfg: bool = False,
) -> list[dict[str, str]]:
    """Run Windows-native host memory, commit/pagefile, and power-plan doctor checks."""
    checks: list[dict[str, str]] = []
    ram_tot = _to_int(host.get("ram_total_mib")) or 0
    ram_avail = _to_int(host.get("ram_available_mib"))
    swap_used = _to_int(host.get("swap_used_mib"))
    commit_used = _to_int(host.get("commit_used_mib"))
    commit_limit = _to_int(host.get("commit_limit_mib"))

    # 1. Windows pagefile / commit overflow check (never suggests Linux swapoff)
    commit_note = (
        f" (Committed {commit_used}/{commit_limit} MiB vs {ram_tot} MiB RAM)"
        if (commit_used is not None and commit_limit is not None and ram_tot > 0)
        else ""
    )
    if swap_used is not None and swap_used > 256:
        checks.append(
            _make_check(
                "host_swap_used",
                status="FAIL",
                category="memory",
                title="Windows pagefile / commit overflow",
                measured=f"CommitOverflow={swap_used} MiB{commit_note}",
                detail="Committed virtual memory exceeds physical RAM, forcing Windows pagefile I/O and tail-latency spikes.",
                fix_cmd=windows_swap_fix_guidance(),
            )
        )
    elif swap_used is not None and swap_used > 0:
        checks.append(
            _make_check(
                "host_swap_used",
                status="WARN",
                category="memory",
                title="Windows pagefile / commit overflow",
                measured=f"CommitOverflow={swap_used} MiB{commit_note}",
                detail="Committed memory slightly exceeds physical RAM; close background apps before A/B benchmarking.",
                fix_cmd=windows_swap_fix_guidance(),
            )
        )
    elif swap_used is not None:
        checks.append(
            _make_check(
                "host_swap_used",
                status="PASS",
                category="memory",
                title="Windows pagefile / commit overflow",
                measured=f"0 MiB commit overflow{commit_note}",
                detail="Committed memory fits inside physical RAM (no forced pagefile spill).",
            )
        )
    else:
        checks.append(
            _make_check(
                "host_swap_used",
                status="UNKNOWN",
                category="memory",
                title="Windows pagefile / commit overflow",
                measured="GlobalMemoryStatusEx telemetry unavailable",
                detail="Could not inspect Windows physical RAM and commit limits.",
            )
        )

    # 2. Windows Power Plan (powercfg /getactivescheme)
    plan_norm = str(host.get("power_plan") or "").strip().lower() or None
    plan_name = str(host.get("power_plan_name") or "").strip() or None
    if plan_norm is None and allow_powercfg:
        parsed_plan = detect_windows_power_plan(cmd_runner=cmd_runner, allow_live=(cmd_runner is None))
        plan_norm = parsed_plan.get("normalized")
        plan_name = parsed_plan.get("name")

    if plan_norm is None:
        checks.append(
            _make_check(
                "windows_power_plan",
                status="UNKNOWN",
                category="cpu",
                title="Windows Power Plan (powercfg)",
                measured="unavailable (powercfg output unreadable)",
                detail="Could not query active Windows power scheme via powercfg /getactivescheme.",
                fix_cmd="powercfg /getactivescheme",
            )
        )
    elif plan_norm == "power_saver":
        disp = f"{plan_name} ({plan_norm})" if plan_name else plan_norm
        checks.append(
            _make_check(
                "windows_power_plan",
                status="WARN",
                category="cpu",
                title="Windows Power Plan (powercfg)",
                measured=disp,
                detail="Power Saver throttles CPU boost clocks and introduces ramp lag on hybrid CPU MoE and launch threads.",
                fix_cmd="powercfg /setactive SCHEME_MIN",
            )
        )
    elif plan_norm == "balanced":
        disp = f"{plan_name} ({plan_norm})" if plan_name else plan_norm
        checks.append(
            _make_check(
                "windows_power_plan",
                status="PASS",
                category="cpu",
                title="Windows Power Plan (powercfg)",
                measured=disp,
                detail="Balanced power plan active (for lowest benchmark jitter, switch to High Performance).",
                fix_cmd="powercfg /setactive SCHEME_MIN",
            )
        )
    else:
        disp = f"{plan_name} ({plan_norm})" if plan_name else plan_norm
        checks.append(
            _make_check(
                "windows_power_plan",
                status="PASS",
                category="cpu",
                title="Windows Power Plan (powercfg)",
                measured=disp,
                detail="High-performance Windows power scheme active for low-jitter boost responsiveness.",
            )
        )

    # 3. Physical RAM headroom (GlobalMemoryStatusEx)
    if ram_tot > 0 and ram_avail is not None:
        avail_pct = 100.0 * float(ram_avail) / float(ram_tot)
        measured = f"{ram_avail} / {ram_tot} MiB ({avail_pct:.1f}% available)"
        if ram_avail < 2048 or avail_pct < 15.0:
            checks.append(
                _make_check(
                    "host_mem_available",
                    status="FAIL",
                    category="memory",
                    title="Host available RAM headroom",
                    measured=measured,
                    detail="Critically low available RAM risks pagefile thrashing or allocation failures.",
                    fix_cmd="Close memory-heavy apps before loading large models; keep >= 20% physical RAM free.",
                )
            )
        elif ram_avail < 4096 or avail_pct < 30.0:
            checks.append(
                _make_check(
                    "host_mem_available",
                    status="WARN",
                    category="memory",
                    title="Host available RAM headroom",
                    measured=measured,
                    detail="Moderate available RAM headroom; large GGUF loads may trigger Windows paging.",
                    fix_cmd="Close idle browser/IDE tabs before loading large models.",
                )
            )
        else:
            checks.append(
                _make_check(
                    "host_mem_available",
                    status="PASS",
                    category="memory",
                    title="Host available RAM headroom",
                    measured=measured,
                    detail="Healthy free physical RAM headroom for weights, KV cache, and OS working set.",
                )
            )
    else:
        checks.append(
            _make_check(
                "host_mem_available",
                status="UNKNOWN",
                category="memory",
                title="Host available RAM headroom",
                measured="RAM telemetry unavailable",
                detail="Could not determine physical RAM total and available MiB.",
            )
        )
    return checks
