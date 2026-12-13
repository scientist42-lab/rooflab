"""Zero-dependency full-sensor telemetry and time-resolved conservation forensics.

Pure Python >= 3.10 standard library (zero external dependencies, cross-OS safe
across Linux, macOS, and Windows, zero em/en-dashes).

Implements the Three Conservation Laws:
  1. Time/Bandwidth Conservation (GB/s(t)):
     Enforces |unexplained_residual_us| / wall_us < 1.0% on every profiled step,
     computes Bandwidth-Valley Duty Cycle (% < 75% STREAM, % < 10% dead+host),
     recoverable us/tok at target utilization (default 92% STREAM), Tail-Wave
     SM quantization efficiency, and ITL p50/p95/p99.
  2. Energy/Clock/Bus Conservation:
     Reads NVML hardware energy accumulator (nvmlDeviceGetTotalEnergyConsumption
     in mJ), PCIe throughput (TX/RX), PCIe replay counter, utilization rates,
     clock event/throttle bits, and P2 memory-clock clamp status via ctypes,
     paired with Linux PCIe AER counters, /proc/<pid>/{schedstat,status,stat},
     and read-only host sensor capability checks (Intel RAPL, RmProfilingAdminOnly,
     perf_event_paranoid).
  3. Numeric/Memory Conservation:
     Quantitative logit-level parity (max_abs_logprob_diff, KL divergence,
     top1_match_rate, NaN guard) classifying BIT_EXACT vs TIE_BREAK_SAFE vs
     QUANT_OR_KERNEL_DRIFT.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import re
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

# NVML enum constants (matching NVIDIA nvml.h)
NVML_CLOCK_GRAPHICS = 0
NVML_CLOCK_SM = 1
NVML_CLOCK_MEM = 2
NVML_TEMPERATURE_GPU = 0
NVML_PCIE_UTIL_TX_BYTES = 0
NVML_PCIE_UTIL_RX_BYTES = 1

# NVML clock event / throttle reason bitmasks
NVML_REASON_GPU_IDLE = 0x001
NVML_REASON_APP_CLOCKS = 0x002
NVML_REASON_SW_POWER_CAP = 0x004
NVML_REASON_HW_SLOWDOWN = 0x008
NVML_REASON_SYNC_BOOST = 0x010
NVML_REASON_SW_THERMAL = 0x020
NVML_REASON_HW_THERMAL = 0x040
NVML_REASON_HW_POWER_BRAKE = 0x080
NVML_REASON_DISPLAY_CLOCK = 0x100

_NVML_REASON_BITS: tuple[tuple[int, str], ...] = (
    (NVML_REASON_GPU_IDLE, "GPU_IDLE"),
    (NVML_REASON_APP_CLOCKS, "APP_CLOCKS"),
    (NVML_REASON_SW_POWER_CAP, "SW_POWER_CAP"),
    (NVML_REASON_HW_SLOWDOWN, "HW_SLOWDOWN"),
    (NVML_REASON_SYNC_BOOST, "SYNC_BOOST"),
    (NVML_REASON_SW_THERMAL, "SW_THERMAL"),
    (NVML_REASON_HW_THERMAL, "HW_THERMAL"),
    (NVML_REASON_HW_POWER_BRAKE, "HW_POWER_BRAKE"),
    (NVML_REASON_DISPLAY_CLOCK, "DISPLAY_CLOCK"),
)

_NVML_THERMAL_MASK = (
    NVML_REASON_HW_SLOWDOWN
    | NVML_REASON_SW_THERMAL
    | NVML_REASON_HW_THERMAL
    | NVML_REASON_HW_POWER_BRAKE
)

_PCI_BUS_RE = re.compile(r"^(?:([0-9a-fA-F]{4,8}):)?([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-7])$")
_UUID_RE = re.compile(r"GPU-[0-9a-fA-F-]{16,}")


def _clean_ascii(text: Any) -> str:
    s = str(text if text is not None else "").replace("\u2014", "-").replace("\u2013", "-")
    s = _UUID_RE.sub("GPU-REDACTED", s)
    return s.encode("ascii", errors="replace").decode("ascii")


def _sanitize_finite(obj: Any) -> Any:
    """Recursively ensure all floats are finite before JSON serialization."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_finite(v) for v in obj]
    return obj


def _finite_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return float(default)
    try:
        f = float(val)
    except (TypeError, ValueError):
        return float(default)
    return f if math.isfinite(f) else float(default)


def _percentile(values: Sequence[float], pct: float) -> float | None:
    clean = sorted(float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)))
    if not clean:
        return None
    if len(clean) == 1:
        return round(clean[0], 4)
    p = max(0.0, min(100.0, float(pct))) / 100.0
    rank = p * (len(clean) - 1)
    lo = int(math.floor(rank))
    hi = min(len(clean) - 1, lo + 1)
    frac = rank - lo
    return round(clean[lo] + (clean[hi] - clean[lo]) * frac, 4)


def _normalize_pci_bus_id(raw: str | None) -> str | None:
    """Normalize a PCI bus ID (e.g. '00000000:01:00.0') to Linux sysfs '0000:01:00.0'."""
    if not raw or not isinstance(raw, str):
        return None
    m = _PCI_BUS_RE.match(raw.strip())
    if not m:
        return None
    dom_raw, bus, dev, func = m.groups()
    dom = (dom_raw[-4:] if dom_raw else "0000").lower().zfill(4)
    return f"{dom}:{bus.lower()}:{dev.lower()}.{func}"


def decode_throttle_reasons(mask: int) -> dict[str, Any]:
    """Decode an NVML clock event/throttle bitmask into structured flags."""
    m = max(0, int(mask))
    reasons: list[str] = [label for bit, label in _NVML_REASON_BITS if (m & bit)]
    unknown_bits = m & ~sum(bit for bit, _ in _NVML_REASON_BITS)
    if unknown_bits:
        reasons.append(f"OTHER_0x{unknown_bits:x}")
    active_non_idle = [r for r in reasons if r != "GPU_IDLE"]
    return {
        "mask": m,
        "hex": hex(m),
        "active_reasons": reasons,
        "summary": ", ".join(active_non_idle) if active_non_idle else "None",
        "sw_power_cap": bool(m & NVML_REASON_SW_POWER_CAP),
        "hw_slowdown": bool(m & NVML_REASON_HW_SLOWDOWN),
        "thermal_throttled": bool(m & _NVML_THERMAL_MASK),
    }


# ---------------------------------------------------------------------------
# 1. NVML Hardware Sensor (ctypes, zero-fork, cross-OS safe)
# ---------------------------------------------------------------------------


class _NvmlUtilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _NvmlPciInfo(ctypes.Structure):
    _fields_ = [
        ("busIdLegacy", ctypes.c_char * 16),
        ("domain", ctypes.c_uint),
        ("bus", ctypes.c_uint),
        ("device", ctypes.c_uint),
        ("pciDeviceId", ctypes.c_uint),
        ("pciSubSystemId", ctypes.c_uint),
        ("busId", ctypes.c_char * 32),
    ]


class NvmlHardwareSensor:
    """Direct ctypes NVML hardware sensor for energy (mJ), PCIe, clocks, and throttle bits.

    Loads libnvidia-ml.so.1 on Linux or nvml.dll on Windows. Degrades cleanly to
    available=False on macOS or GPU-less hosts with zero exceptions.
    """

    def __init__(
        self,
        device_index: int = 0,
        *,
        cuda_selector: str | None = None,
        lib_loader: Callable[[str], Any] | None = None,
        platform_name: str | None = None,
        monotonic_fn: Callable[[], float] | None = None,
    ) -> None:
        self.device_index = max(0, int(device_index))
        env_sel = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
        self.cuda_selector = cuda_selector if cuda_selector is not None else (env_sel or None)
        self._custom_loader = lib_loader is not None
        self._lib_loader = lib_loader or ctypes.CDLL
        self._platform = (platform_name or sys.platform).lower()
        self._monotonic = monotonic_fn or time.monotonic

        self._lib: Any = None
        self._handle: Any = None
        self._initialized = False
        self.available = False
        self.energy_supported = False
        self.energy_rc = -1
        self._window_start_mj: int | None = None
        self._window_start_ts: float | None = None

    def __enter__(self) -> NvmlHardwareSensor:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        _ = (exc_type, exc, tb)
        self.close()

    def _library_candidates(self) -> tuple[str, ...]:
        if self._platform.startswith("win"):
            sys_root = os.environ.get("SystemRoot", r"C:\Windows")
            return ("nvml.dll", os.path.join(sys_root, "System32", "nvml.dll"))
        if self._platform == "darwin" and not self._custom_loader:
            return ()
        return ("libnvidia-ml.so.1", "libnvidia-ml.so")

    def open(self) -> bool:
        """Initialize NVML and resolve the target GPU handle."""
        self.close()
        candidates = self._library_candidates()
        if not candidates:
            return False

        lib: Any = None
        for cand in candidates:
            try:
                lib = self._lib_loader(cand)
                if lib is not None:
                    break
            except (OSError, RuntimeError):
                lib = None
        if lib is None:
            return False

        try:
            init_fn = getattr(lib, "nvmlInit_v2", None) or getattr(lib, "nvmlInit", None)
            if init_fn is None or int(init_fn()) != 0:
                return False
            self._lib = lib
            self._initialized = True

            handle = ctypes.c_void_p()
            got_handle = False
            sel = str(self.cuda_selector or "").strip()
            if sel.startswith("GPU-"):
                get_uuid = getattr(lib, "nvmlDeviceGetHandleByUUID", None)
                if get_uuid is not None:
                    if int(get_uuid(sel.encode("ascii", errors="ignore"), ctypes.byref(handle))) == 0:
                        got_handle = True
            if not got_handle:
                idx = int(sel) if sel.isdigit() else self.device_index
                get_h = getattr(lib, "nvmlDeviceGetHandleByIndex_v2", None) or getattr(
                    lib, "nvmlDeviceGetHandleByIndex", None
                )
                if get_h is None or int(get_h(ctypes.c_uint(max(0, idx)), ctypes.byref(handle))) != 0:
                    self.close()
                    return False

            self._handle = handle
            self.available = True

            en_fn = getattr(lib, "nvmlDeviceGetTotalEnergyConsumption", None)
            if en_fn is not None:
                val = ctypes.c_ulonglong(0)
                rc = int(en_fn(self._handle, ctypes.byref(val)))
                self.energy_rc = rc
                self.energy_supported = (rc == 0)
            return True
        except (OSError, AttributeError, ValueError, TypeError, ctypes.ArgumentError):
            self.close()
            return False

    def close(self) -> None:
        """Shut down NVML cleanly if initialized."""
        if self._initialized and self._lib is not None:
            shut = getattr(self._lib, "nvmlShutdown", None)
            if shut is not None:
                try:
                    shut()
                except (OSError, AttributeError, ValueError, TypeError, ctypes.ArgumentError) as exc:
                    _ = exc
        self._initialized = False
        self.available = False
        self.energy_supported = False
        self.energy_rc = -1
        self._handle = None
        self._lib = None

    def read_energy_mj(self) -> int | None:
        """Read cumulative GPU hardware energy counter in millijoules (mJ)."""
        if not (self.available and self.energy_supported and self._lib is not None and self._handle is not None):
            return None
        en_fn = getattr(self._lib, "nvmlDeviceGetTotalEnergyConsumption", None)
        if en_fn is None:
            return None
        try:
            val = ctypes.c_ulonglong(0)
            rc = int(en_fn(self._handle, ctypes.byref(val)))
            return int(val.value) if rc == 0 else None
        except (OSError, AttributeError, ValueError, TypeError, ctypes.ArgumentError):
            return None

    @staticmethod
    def compute_energy_per_token(
        start_mj: int | None,
        end_mj: int | None,
        tokens: int,
        duration_s: float | None = None,
    ) -> dict[str, Any]:
        """Compute exact delta mJ, Joules, J/tok, and average Watts from two mJ readings."""
        tok_n = int(tokens)
        if start_mj is None or end_mj is None:
            return {
                "valid": False,
                "tokens": tok_n,
                "delta_mj": None,
                "joules": None,
                "j_per_tok": None,
                "avg_watts": None,
                "duration_s": round(float(duration_s), 6) if (duration_s is not None and duration_s > 0) else None,
            }
        delta_mj = int(end_mj) - int(start_mj)
        if delta_mj < 0:
            return {
                "valid": False,
                "tokens": tok_n,
                "delta_mj": delta_mj,
                "joules": None,
                "j_per_tok": None,
                "avg_watts": None,
                "duration_s": round(float(duration_s), 6) if (duration_s is not None and duration_s > 0) else None,
            }
        joules = float(delta_mj) / 1000.0
        j_per_tok = (joules / float(tok_n)) if tok_n > 0 else None
        avg_w = (joules / float(duration_s)) if (duration_s is not None and duration_s > 0.0) else None
        return _sanitize_finite({
            "valid": True,
            "tokens": tok_n,
            "delta_mj": delta_mj,
            "joules": round(joules, 6),
            "j_per_tok": round(j_per_tok, 6) if j_per_tok is not None else None,
            "avg_watts": round(avg_w, 3) if avg_w is not None else None,
            "duration_s": round(float(duration_s), 6) if (duration_s is not None and duration_s > 0.0) else None,
        })

    def begin_energy_window(self) -> dict[str, Any]:
        """Record start timestamp and hardware mJ energy reading."""
        self._window_start_ts = self._monotonic()
        self._window_start_mj = self.read_energy_mj()
        return {
            "energy_supported": self.energy_supported,
            "start_mj": self._window_start_mj,
        }

    def end_energy_window(self, tokens: int) -> dict[str, Any]:
        """Close the energy window and return exact delta mJ and J/tok."""
        end_mj = self.read_energy_mj()
        end_ts = self._monotonic()
        dt_s = max(1e-6, end_ts - self._window_start_ts) if self._window_start_ts is not None else None
        res = self.compute_energy_per_token(self._window_start_mj, end_mj, tokens, duration_s=dt_s)
        res["energy_supported"] = self.energy_supported
        return res

    def read_snapshot(self) -> dict[str, Any]:
        """Capture a complete zero-fork NVML hardware telemetry snapshot."""
        snap: dict[str, Any] = {
            "available": self.available,
            "device_index": self.device_index,
            "name": "",
            "pci_bus_id": None,
            "energy_supported": self.energy_supported,
            "energy_rc": self.energy_rc,
            "energy_mj": None,
            "power_w": None,
            "power_limit_w": None,
            "temp_c": None,
            "gpu_util_pct": None,
            "mem_ctrl_util_pct": None,
            "sm_mhz": None,
            "mem_mhz": None,
            "mem_max_mhz": None,
            "mem_clock_deficit_mhz": None,
            "pstate": None,
            "p2_mem_clamped": False,
            "pcie_gen": None,
            "pcie_gen_max": None,
            "pcie_width": None,
            "pcie_width_max": None,
            "pcie_downgraded": False,
            "pcie_tx_kbps": None,
            "pcie_rx_kbps": None,
            "pcie_total_gbps": None,
            "pcie_replay_counter": None,
            "throttle_reasons_mask": 0,
            "throttle_reasons": [],
            "throttle_summary": "None",
            "sw_power_cap": False,
            "hw_slowdown": False,
            "thermal_throttled": False,
        }
        if not (self.available and self._lib is not None and self._handle is not None):
            return snap

        lib = self._lib
        h = self._handle
        try:
            name_fn = getattr(lib, "nvmlDeviceGetName", None)
            if name_fn is not None:
                buf = ctypes.create_string_buffer(96)
                if int(name_fn(h, buf, ctypes.c_uint(96))) == 0:
                    snap["name"] = _clean_ascii(buf.value.decode("utf-8", errors="replace").strip())

            pci_fn = getattr(lib, "nvmlDeviceGetPciInfo_v3", None) or getattr(lib, "nvmlDeviceGetPciInfo", None)
            if pci_fn is not None:
                pinfo = _NvmlPciInfo()
                if int(pci_fn(h, ctypes.byref(pinfo))) == 0:
                    raw_bus = (
                        pinfo.busId.decode("ascii", errors="ignore").strip()
                        or pinfo.busIdLegacy.decode("ascii", errors="ignore").strip()
                    )
                    snap["pci_bus_id"] = _normalize_pci_bus_id(raw_bus)

            snap["energy_mj"] = self.read_energy_mj()

            u = ctypes.c_uint(0)
            pwr_fn = getattr(lib, "nvmlDeviceGetPowerUsage", None)
            if pwr_fn is not None and int(pwr_fn(h, ctypes.byref(u))) == 0 and int(u.value) > 0:
                snap["power_w"] = round(float(u.value) / 1000.0, 2)

            plim_fn = getattr(lib, "nvmlDeviceGetPowerManagementLimit", None)
            if plim_fn is not None and int(plim_fn(h, ctypes.byref(u))) == 0 and int(u.value) > 0:
                snap["power_limit_w"] = round(float(u.value) / 1000.0, 2)

            tmp_fn = getattr(lib, "nvmlDeviceGetTemperature", None)
            if tmp_fn is not None and int(tmp_fn(h, ctypes.c_int(NVML_TEMPERATURE_GPU), ctypes.byref(u))) == 0:
                snap["temp_c"] = float(u.value)

            util_fn = getattr(lib, "nvmlDeviceGetUtilizationRates", None)
            if util_fn is not None:
                ut = _NvmlUtilization()
                if int(util_fn(h, ctypes.byref(ut))) == 0:
                    snap["gpu_util_pct"] = max(0.0, min(100.0, float(ut.gpu)))
                    snap["mem_ctrl_util_pct"] = max(0.0, min(100.0, float(ut.memory)))

            clk_fn = getattr(lib, "nvmlDeviceGetClockInfo", None)
            if clk_fn is not None:
                if int(clk_fn(h, ctypes.c_int(NVML_CLOCK_SM), ctypes.byref(u))) == 0:
                    snap["sm_mhz"] = float(u.value)
                elif int(clk_fn(h, ctypes.c_int(NVML_CLOCK_GRAPHICS), ctypes.byref(u))) == 0:
                    snap["sm_mhz"] = float(u.value)
                if int(clk_fn(h, ctypes.c_int(NVML_CLOCK_MEM), ctypes.byref(u))) == 0:
                    snap["mem_mhz"] = float(u.value)

            max_clk_fn = getattr(lib, "nvmlDeviceGetMaxClockInfo", None)
            if max_clk_fn is not None and int(max_clk_fn(h, ctypes.c_int(NVML_CLOCK_MEM), ctypes.byref(u))) == 0:
                snap["mem_max_mhz"] = float(u.value)

            ps_fn = getattr(lib, "nvmlDeviceGetPerformanceState", None)
            if ps_fn is not None:
                ps = ctypes.c_int(0)
                if int(ps_fn(h, ctypes.byref(ps))) == 0:
                    snap["pstate"] = int(ps.value)

            if snap["mem_mhz"] is not None and snap["mem_max_mhz"] is not None:
                deficit = round(float(snap["mem_max_mhz"]) - float(snap["mem_mhz"]), 1)
                snap["mem_clock_deficit_mhz"] = max(0.0, deficit)
                if snap["pstate"] is not None:
                    snap["p2_mem_clamped"] = (int(snap["pstate"]) == 2 and float(snap["mem_mhz"]) < float(snap["mem_max_mhz"]))

            gen_fn = getattr(lib, "nvmlDeviceGetCurrPcieLinkGeneration", None)
            if gen_fn is not None and int(gen_fn(h, ctypes.byref(u))) == 0:
                snap["pcie_gen"] = int(u.value)
            max_gen_fn = getattr(lib, "nvmlDeviceGetMaxPcieLinkGeneration", None)
            if max_gen_fn is not None and int(max_gen_fn(h, ctypes.byref(u))) == 0:
                snap["pcie_gen_max"] = int(u.value)
            w_fn = getattr(lib, "nvmlDeviceGetCurrPcieLinkWidth", None)
            if w_fn is not None and int(w_fn(h, ctypes.byref(u))) == 0:
                snap["pcie_width"] = int(u.value)
            max_w_fn = getattr(lib, "nvmlDeviceGetMaxPcieLinkWidth", None)
            if max_w_fn is not None and int(max_w_fn(h, ctypes.byref(u))) == 0:
                snap["pcie_width_max"] = int(u.value)

            if snap["pcie_width"] is not None and snap["pcie_width_max"] is not None:
                snap["pcie_downgraded"] = int(snap["pcie_width"]) < int(snap["pcie_width_max"])

            pcie_fn = getattr(lib, "nvmlDeviceGetPcieThroughput", None)
            if pcie_fn is not None:
                tx_v = ctypes.c_uint(0)
                rx_v = ctypes.c_uint(0)
                got_tx = int(pcie_fn(h, ctypes.c_int(NVML_PCIE_UTIL_TX_BYTES), ctypes.byref(tx_v))) == 0
                got_rx = int(pcie_fn(h, ctypes.c_int(NVML_PCIE_UTIL_RX_BYTES), ctypes.byref(rx_v))) == 0
                if got_tx:
                    snap["pcie_tx_kbps"] = int(tx_v.value)
                if got_rx:
                    snap["pcie_rx_kbps"] = int(rx_v.value)
                if got_tx or got_rx:
                    tot_kbps = float(snap["pcie_tx_kbps"] or 0) + float(snap["pcie_rx_kbps"] or 0)
                    snap["pcie_total_gbps"] = round(tot_kbps * 1024.0 / 1e9, 4)

            rep_fn = getattr(lib, "nvmlDeviceGetPcieReplayCounter", None)
            if rep_fn is not None and int(rep_fn(h, ctypes.byref(u))) == 0:
                snap["pcie_replay_counter"] = int(u.value)

            rsn_fn = getattr(lib, "nvmlDeviceGetCurrentClocksEventReasons", None) or getattr(
                lib, "nvmlDeviceGetCurrentClocksThrottleReasons", None
            )
            if rsn_fn is not None:
                ull = ctypes.c_ulonglong(0)
                if int(rsn_fn(h, ctypes.byref(ull))) == 0:
                    dec = decode_throttle_reasons(int(ull.value))
                    snap["throttle_reasons_mask"] = dec["mask"]
                    snap["throttle_reasons"] = dec["active_reasons"]
                    snap["throttle_summary"] = dec["summary"]
                    snap["sw_power_cap"] = dec["sw_power_cap"]
                    snap["hw_slowdown"] = dec["hw_slowdown"]
                    snap["thermal_throttled"] = dec["thermal_throttled"]
        except (OSError, AttributeError, ValueError, TypeError, ctypes.ArgumentError) as exc:
            _ = exc
        return _sanitize_finite(snap)


# ---------------------------------------------------------------------------
# 2. Host Bus, PCIe AER, Scheduler, Memory Hygiene & Capability Sensor
# ---------------------------------------------------------------------------


def _parse_aer_file_text(text: str) -> tuple[dict[str, int], int]:
    """Parse Linux sysfs aer_dev_* text into (counter_dict, total_count)."""
    counters: dict[str, int] = {}
    explicit_total: int | None = None
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        key = parts[0]
        try:
            val = int(parts[1])
        except ValueError:
            continue
        counters[key] = val
        if key.startswith("TOTAL_ERR_"):
            explicit_total = val
    if explicit_total is not None:
        return counters, explicit_total
    return counters, sum(v for k, v in counters.items() if not k.startswith("TOTAL_"))


def _parse_proc_stat_faults(stat_text: str) -> dict[str, Any] | None:
    """Parse /proc/<pid>/stat safely even when comm contains spaces or parentheses."""
    s = stat_text.strip()
    lpar = s.find("(")
    rpar = s.rfind(")")
    if lpar < 0 or rpar <= lpar:
        return None
    comm = _clean_ascii(s[lpar + 1 : rpar])
    after = s[rpar + 1 :].strip().split()
    # Field 3 is after[0] (state); field 10 is minflt (after[7]); field 12 is majflt (after[9]).
    if len(after) < 10:
        return None
    try:
        minflt = int(after[7])
        majflt = int(after[9])
    except ValueError:
        return None
    return {
        "comm": comm,
        "minflt": minflt,
        "majflt": majflt,
        "majflt_zero_ok": (majflt == 0),
    }


def compute_rapl_delta_uj(
    start_uj: int | None,
    end_uj: int | None,
    max_energy_range_uj: int | None = None,
) -> int | None:
    """Compute wraparound-safe Intel RAPL energy delta in microjoules (uJ).

    Handles 32-bit and 64-bit hardware counter wraparound cleanly using
    `max_energy_range_uj` from sysfs when `end_uj < start_uj`.
    """
    if start_uj is None or end_uj is None:
        return None
    s = int(start_uj)
    e = int(end_uj)
    if e >= s:
        return e - s
    if max_energy_range_uj is not None and int(max_energy_range_uj) > 0:
        max_r = int(max_energy_range_uj)
        if s <= max_r and e <= max_r:
            return (max_r - s) + e
    return None


class HostBusAndSchedSensor:
    """Cross-OS safe reader for Linux PCIe AER, Intel RAPL, /proc schedstat/VmSwap/faults, and capabilities.

    All sysfs/procfs reads are guarded by platform checks and safe OSError handling
    so macOS and Windows return structured unavailable dictionaries without crashing.
    """

    def __init__(
        self,
        *,
        sys_root: str | Path = "/sys",
        proc_root: str | Path = "/proc",
        platform_name: str | None = None,
        which_fn: Callable[[str], str | None] | None = None,
        monotonic_fn: Callable[[], float] | None = None,
    ) -> None:
        self.sys_root = Path(sys_root)
        self.proc_root = Path(proc_root)
        self._platform = (platform_name or sys.platform).lower()
        self._which = which_fn or shutil.which
        self._monotonic = monotonic_fn or time.monotonic
        self._rapl_window_start: dict[str, Any] | None = None
        self._rapl_window_ts: float | None = None

    @property
    def is_linux(self) -> bool:
        return self._platform.startswith("linux")

    def _discover_gpu_pci_bus_id(self) -> str | None:
        """Find first discrete NVIDIA/AMD PCIe device exposing AER counters under sysfs."""
        pci_dir = self.sys_root / "bus" / "pci" / "devices"
        if not pci_dir.is_dir():
            return None
        try:
            entries = sorted(pci_dir.iterdir(), key=lambda p: p.name)
        except OSError:
            return None
        for dev in entries:
            norm = _normalize_pci_bus_id(dev.name)
            if not norm:
                continue
            vendor_p = dev / "vendor"
            aer_p = dev / "aer_dev_correctable"
            if not (vendor_p.is_file() and aer_p.is_file()):
                continue
            try:
                vendor = vendor_p.read_text(encoding="utf-8", errors="replace").strip().lower()
            except OSError:
                continue
            if vendor in ("0x10de", "0x1002"):
                return norm
        return None

    def read_pcie_aer(self, pci_bus_id: str | None = None) -> dict[str, Any]:
        """Read Linux PCIe AER correctable, nonfatal, and fatal counters for a PCI device."""
        out: dict[str, Any] = {
            "available": False,
            "pci_bus_id": _normalize_pci_bus_id(pci_bus_id) if pci_bus_id else None,
            "correctable_total": None,
            "nonfatal_total": None,
            "fatal_total": None,
            "aer_errors_detected": False,
            "aer_fatal_or_nonfatal_detected": False,
            "counters": {},
            "reason": "non_linux" if not self.is_linux else "not_found",
        }
        if not self.is_linux:
            return out

        bus_id = out["pci_bus_id"] or self._discover_gpu_pci_bus_id()
        if not bus_id:
            return out
        out["pci_bus_id"] = bus_id

        dev_dir = self.sys_root / "bus" / "pci" / "devices" / bus_id
        if not dev_dir.is_dir():
            out["reason"] = "device_dir_missing"
            return out

        mapping = (
            ("correctable", "aer_dev_correctable", "correctable_total"),
            ("nonfatal", "aer_dev_nonfatal", "nonfatal_total"),
            ("fatal", "aer_dev_fatal", "fatal_total"),
        )
        found_any = False
        for bucket, fname, total_key in mapping:
            fpath = dev_dir / fname
            if not fpath.is_file():
                continue
            try:
                txt = fpath.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            parsed, total = _parse_aer_file_text(txt)
            out["counters"][bucket] = parsed
            out[total_key] = total
            found_any = True

        if found_any:
            out["available"] = True
            out["reason"] = "ok"
            cor = int(out["correctable_total"] or 0)
            nf = int(out["nonfatal_total"] or 0)
            fat = int(out["fatal_total"] or 0)
            out["aer_errors_detected"] = (cor + nf + fat) > 0
            out["aer_fatal_or_nonfatal_detected"] = (nf + fat) > 0
        else:
            out["reason"] = "aer_files_absent"
        return out

    def read_process_schedstat(self, pid: int | None = None) -> dict[str, Any]:
        """Read /proc/<pid>/schedstat (run_ns, wait_ns, timeslices, wait_ratio_pct)."""
        target_pid = int(pid) if pid is not None else os.getpid()
        out: dict[str, Any] = {
            "available": False,
            "pid": target_pid,
            "run_ns": None,
            "wait_ns": None,
            "timeslices": None,
            "wait_ratio_pct": None,
        }
        if not self.is_linux:
            return out
        spath = self.proc_root / str(target_pid) / "schedstat"
        try:
            parts = spath.read_text(encoding="utf-8", errors="replace").strip().split()
            if len(parts) < 3:
                return out
            run_ns = int(parts[0])
            wait_ns = int(parts[1])
            timeslices = int(parts[2])
        except (OSError, ValueError):
            return out

        denom = run_ns + wait_ns
        wait_pct = round(100.0 * float(wait_ns) / float(denom), 4) if denom > 0 else 0.0
        out.update(
            {
                "available": True,
                "run_ns": run_ns,
                "wait_ns": wait_ns,
                "timeslices": timeslices,
                "wait_ratio_pct": wait_pct,
            }
        )
        return out

    def read_process_memory(self, pid: int | None = None) -> dict[str, Any]:
        """Read /proc/<pid>/status VmRSS and VmSwap (checking VmSwap == 0 kB)."""
        target_pid = int(pid) if pid is not None else os.getpid()
        out: dict[str, Any] = {
            "available": False,
            "pid": target_pid,
            "vm_rss_kb": None,
            "vm_swap_kb": None,
            "vmswap_zero_ok": None,
        }
        if not self.is_linux:
            return out
        st_path = self.proc_root / str(target_pid) / "status"
        try:
            text = st_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return out

        vm_rss: int | None = None
        vm_swap: int | None = None
        for line in text.splitlines():
            if line.startswith("VmRSS:"):
                toks = line.split(":", 1)[1].strip().split()
                if toks:
                    try:
                        vm_rss = int(toks[0])
                    except ValueError:
                        vm_rss = None
            elif line.startswith("VmSwap:"):
                toks = line.split(":", 1)[1].strip().split()
                if toks:
                    try:
                        vm_swap = int(toks[0])
                    except ValueError:
                        vm_swap = None

        if vm_rss is not None or vm_swap is not None:
            out["available"] = True
            out["vm_rss_kb"] = vm_rss
            out["vm_swap_kb"] = vm_swap
            out["vmswap_zero_ok"] = (vm_swap == 0) if vm_swap is not None else None
        return out

    def read_process_faults(self, pid: int | None = None) -> dict[str, Any]:
        """Read /proc/<pid>/stat minflt and majflt (checking majflt == 0)."""
        target_pid = int(pid) if pid is not None else os.getpid()
        out: dict[str, Any] = {
            "available": False,
            "pid": target_pid,
            "comm": None,
            "minflt": None,
            "majflt": None,
            "majflt_zero_ok": None,
        }
        if not self.is_linux:
            return out
        stat_p = self.proc_root / str(target_pid) / "stat"
        try:
            txt = stat_p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return out
        parsed = _parse_proc_stat_faults(txt)
        if parsed is None:
            return out
        out["available"] = True
        out.update(parsed)
        return out

    def read_rapl_energy(self) -> dict[str, Any]:
        """Read all Intel RAPL energy domains (package-0, core, uncore, dram) in uJ.

        Prefers primary MSR domains (`intel-rapl:*`) over duplicate MMIO aliases
        (`intel-rapl-mmio:*`) to avoid double-counting, falling back to MMIO only
        when no primary `intel-rapl:*` entries exist. Captures `max_energy_range_uj`
        per domain for exact 32/64-bit wraparound delta arithmetic.
        """
        out: dict[str, Any] = {
            "available": False,
            "present": False,
            "status": "non_linux" if not self.is_linux else "not_present",
            "source": "none",
            "package_uj": None,
            "core_uj": None,
            "uncore_uj": None,
            "dram_uj": None,
            "domains": [],
            "by_name": {},
        }
        if not self.is_linux:
            return out

        powercap_dir = self.sys_root / "class" / "powercap"
        if not powercap_dir.is_dir():
            return out

        primary = sorted(
            (p for p in powercap_dir.glob("intel-rapl:*") if p.is_dir()),
            key=lambda p: p.name,
        )
        mmio = sorted(
            (p for p in powercap_dir.glob("intel-rapl-mmio:*") if p.is_dir()),
            key=lambda p: p.name,
        )
        if primary:
            rapl_dirs = primary
            out["source"] = "intel-rapl"
        elif mmio:
            rapl_dirs = mmio
            out["source"] = "intel-rapl-mmio"
        else:
            return out

        saw_perm_denied = False
        pkg_sum = 0
        saw_pkg = False
        core_sum = 0
        saw_core = False
        uncore_sum = 0
        saw_uncore = False
        dram_sum = 0
        saw_dram = False

        for rdir in rapl_dirs:
            en_path = rdir / "energy_uj"
            if not en_path.exists():
                continue
            out["present"] = True

            dom_name = rdir.name
            name_p = rdir / "name"
            if name_p.is_file():
                try:
                    dom_name = _clean_ascii(name_p.read_text(encoding="utf-8", errors="replace").strip()) or rdir.name
                except OSError:
                    dom_name = rdir.name

            max_range_uj: int | None = None
            max_p = rdir / "max_energy_range_uj"
            if max_p.is_file():
                try:
                    max_range_uj = int(max_p.read_text(encoding="utf-8", errors="replace").strip())
                except (OSError, ValueError):
                    max_range_uj = None

            try:
                raw_uj = int(en_path.read_text(encoding="utf-8", errors="replace").strip())
                out["available"] = True
                entry = {
                    "id": rdir.name,
                    "name": dom_name,
                    "readable": True,
                    "energy_uj": raw_uj,
                    "max_energy_range_uj": max_range_uj,
                }
                out["domains"].append(entry)
                out["by_name"][dom_name] = {
                    "id": rdir.name,
                    "energy_uj": raw_uj,
                    "max_energy_range_uj": max_range_uj,
                }
                low = dom_name.lower()
                if low.startswith("package"):
                    pkg_sum += raw_uj
                    saw_pkg = True
                elif low == "core" or low.startswith("core"):
                    core_sum += raw_uj
                    saw_core = True
                elif low == "uncore" or low.startswith("uncore"):
                    uncore_sum += raw_uj
                    saw_uncore = True
                elif low == "dram" or low.startswith("dram"):
                    dram_sum += raw_uj
                    saw_dram = True
            except PermissionError:
                saw_perm_denied = True
                out["domains"].append(
                    {
                        "id": rdir.name,
                        "name": dom_name,
                        "readable": False,
                        "energy_uj": None,
                        "max_energy_range_uj": max_range_uj,
                        "reason": "permission_denied",
                    }
                )
            except (OSError, ValueError):
                out["domains"].append(
                    {
                        "id": rdir.name,
                        "name": dom_name,
                        "readable": False,
                        "energy_uj": None,
                        "max_energy_range_uj": max_range_uj,
                        "reason": "read_error",
                    }
                )

        if saw_pkg:
            out["package_uj"] = pkg_sum
        if saw_core:
            out["core_uj"] = core_sum
        if saw_uncore:
            out["uncore_uj"] = uncore_sum
        if saw_dram:
            out["dram_uj"] = dram_sum

        if out["available"]:
            out["status"] = "readable"
        elif saw_perm_denied:
            out["status"] = "permission_denied"
        elif out["present"]:
            out["status"] = "unreadable"
        return out

    @staticmethod
    def compute_rapl_energy_delta(
        start_snap: Mapping[str, Any],
        end_snap: Mapping[str, Any],
        *,
        tokens: int | None = None,
        duration_s: float | None = None,
    ) -> dict[str, Any]:
        """Compute wraparound-safe delta uJ, Joules, Watts, and J/tok across RAPL domains."""
        s_map = start_snap.get("by_name") or {}
        e_map = end_snap.get("by_name") or {}
        deltas: dict[str, dict[str, Any]] = {}
        pkg_j: float | None = None
        dram_j: float | None = None

        for dom_name, s_info in s_map.items():
            if dom_name not in e_map:
                continue
            e_info = e_map[dom_name]
            max_r = e_info.get("max_energy_range_uj") or s_info.get("max_energy_range_uj")
            d_uj = compute_rapl_delta_uj(s_info.get("energy_uj"), e_info.get("energy_uj"), max_r)
            if d_uj is None:
                continue
            d_j = float(d_uj) / 1e6
            avg_w = (d_j / float(duration_s)) if (duration_s is not None and duration_s > 0.0) else None
            j_tok = (d_j / float(tokens)) if (tokens is not None and tokens > 0) else None
            deltas[dom_name] = {
                "delta_uj": d_uj,
                "joules": round(d_j, 6),
                "avg_watts": round(avg_w, 3) if avg_w is not None else None,
                "j_per_tok": round(j_tok, 6) if j_tok is not None else None,
            }
            low = dom_name.lower()
            if low.startswith("package"):
                pkg_j = (pkg_j or 0.0) + d_j
            elif low.startswith("dram"):
                dram_j = (dram_j or 0.0) + d_j

        host_total_j: float | None = None
        if pkg_j is not None or dram_j is not None:
            host_total_j = round((pkg_j or 0.0) + (dram_j or 0.0), 6)
        host_j_tok = (
            round(host_total_j / float(tokens), 6)
            if (host_total_j is not None and tokens is not None and tokens > 0)
            else None
        )
        return _sanitize_finite(
            {
                "valid": len(deltas) > 0,
                "tokens": int(tokens) if tokens is not None else None,
                "duration_s": round(float(duration_s), 6) if (duration_s is not None and duration_s > 0.0) else None,
                "domains": deltas,
                "cpu_pkg_joules": round(pkg_j, 6) if pkg_j is not None else None,
                "dram_joules": round(dram_j, 6) if dram_j is not None else None,
                "host_pkg_plus_dram_joules": host_total_j,
                "host_pkg_plus_dram_j_per_tok": host_j_tok,
            }
        )

    def begin_energy_window(self) -> dict[str, Any]:
        """Record start timestamp and live Intel RAPL readings across all readable domains."""
        self._rapl_window_ts = self._monotonic()
        self._rapl_window_start = self.read_rapl_energy()
        return self._rapl_window_start

    def end_energy_window(self, tokens: int | None = None) -> dict[str, Any]:
        """Close the RAPL window and compute wraparound-safe per-domain energy deltas."""
        end_snap = self.read_rapl_energy()
        end_ts = self._monotonic()
        dt_s = max(1e-6, end_ts - self._rapl_window_ts) if self._rapl_window_ts is not None else None
        if self._rapl_window_start is None:
            return {"valid": False, "domains": {}, "cpu_pkg_joules": None, "dram_joules": None}
        return self.compute_rapl_energy_delta(
            self._rapl_window_start,
            end_snap,
            tokens=tokens,
            duration_s=dt_s,
        )

    def probe_capabilities(self, *, _rapl_snap: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Read-only capability report for Intel RAPL, RmProfilingAdminOnly, perf, and CUDA tools."""
        rapl = dict(_rapl_snap) if _rapl_snap is not None else self.read_rapl_energy()
        caps: dict[str, Any] = {
            "platform": self._platform,
            "rapl_present": rapl["present"],
            "rapl_readable": rapl["available"],
            "rapl_status": rapl["status"],
            "rapl_source": rapl["source"],
            "rapl_domains": rapl["domains"],
            "rm_profiling_admin_only": None,
            "ncu_nonroot_allowed": None,
            "perf_event_paranoid": None,
            "perf_uncore_allowed": None,
            "ncu_available": bool(self._which("ncu")),
            "compute_sanitizer_available": bool(self._which("compute-sanitizer")),
            "nvidia_smi_available": bool(self._which("nvidia-smi")),
        }
        if not self.is_linux:
            return caps

        # 2. NVIDIA RmProfilingAdminOnly check
        nv_params = self.proc_root / "driver" / "nvidia" / "params"
        if nv_params.is_file():
            try:
                ptxt = nv_params.read_text(encoding="utf-8", errors="replace")
                for line in ptxt.splitlines():
                    if line.startswith("RmProfilingAdminOnly:"):
                        val_s = line.split(":", 1)[1].strip()
                        val_i = int(val_s)
                        caps["rm_profiling_admin_only"] = val_i
                        caps["ncu_nonroot_allowed"] = (val_i == 0)
                        break
            except (OSError, ValueError):
                caps["rm_profiling_admin_only"] = None

        # 3. Linux kernel.perf_event_paranoid check
        paranoid_p = self.proc_root / "sys" / "kernel" / "perf_event_paranoid"
        if paranoid_p.is_file():
            try:
                pval = int(paranoid_p.read_text(encoding="utf-8", errors="replace").strip())
                caps["perf_event_paranoid"] = pval
                caps["perf_uncore_allowed"] = (pval <= 0)
            except (OSError, ValueError):
                caps["perf_event_paranoid"] = None

        return caps

    def snapshot(self, *, pid: int | None = None, pci_bus_id: str | None = None) -> dict[str, Any]:
        """Collect PCIe AER, Intel RAPL, process schedstat/VmSwap/faults, and host capabilities."""
        rapl = self.read_rapl_energy()
        caps = self.probe_capabilities(_rapl_snap=rapl)
        return _sanitize_finite({
            "platform": self._platform,
            "rapl": rapl,
            "pcie_aer": self.read_pcie_aer(pci_bus_id=pci_bus_id),
            "schedstat": self.read_process_schedstat(pid=pid),
            "memory_hygiene": self.read_process_memory(pid=pid),
            "page_faults": self.read_process_faults(pid=pid),
            "capabilities": caps,
        })


# ---------------------------------------------------------------------------
# 3. Time-Resolved Bandwidth Valleys, Tail-Wave & <1.0% Conservation Engine
# ---------------------------------------------------------------------------


def compute_tail_wave_efficiency(
    blocks: int | str,
    sm_count: int | str,
    *args: Any,
    blocks_per_sm: int = 1,
    cliff_waste_pct: float = 15.0,
    **kwargs: Any,
) -> Any:
    """Evaluate SM wave quantization efficiency, reconciled with instruction_roofline."""
    if isinstance(blocks, str):
        from .instruction_roofline import compute_tail_wave_efficiency as _ir_tail_wave

        return _ir_tail_wave(blocks, str(sm_count), *args, **kwargs)

    blk = int(blocks)
    sms = int(sm_count)
    bpsm = max(1, int(blocks_per_sm))
    if blk <= 0 or sms <= 0:
        return {
            "blocks": blk,
            "sm_count": sms,
            "blocks_per_sm": bpsm,
            "waves": 0,
            "wave_efficiency": 0.0,
            "tail_waste_pct": 0.0,
            "tail_wave_cliff": False,
        }
    cap_per_wave = sms * bpsm
    waves = int(math.ceil(float(blk) / float(cap_per_wave)))
    if waves == 1:
        # Single partial wave (<= sm_count * blocks_per_sm): no multi-wave tail straggler
        active_slots_per_sm = int(math.ceil(float(blk) / float(sms)))
        full_cap = sms * active_slots_per_sm
        eff = float(blk) / float(full_cap)
        waste_pct = (1.0 - eff) * 100.0
        tail_wave_cliff = False
    else:
        full_cap = waves * cap_per_wave
        eff = float(blk) / float(full_cap)
        waste_pct = (1.0 - eff) * 100.0
        is_partial = (blk % cap_per_wave) != 0
        tail_wave_cliff = bool(is_partial and waste_pct >= float(cliff_waste_pct))
    return {
        "blocks": blk,
        "sm_count": sms,
        "blocks_per_sm": bpsm,
        "waves": waves,
        "full_wave_capacity": full_cap,
        "wave_efficiency": round(eff, 4),
        "tail_waste_pct": round(waste_pct, 2),
        "tail_wave_cliff": tail_wave_cliff,
    }


def _extract_op_metrics(op: Mapping[str, Any], index: int) -> dict[str, Any]:
    """Normalize a profiled op/kernel entry into standard duration, bytes, and grid fields."""
    name = _clean_ascii(
        op.get("name")
        or op.get("site")
        or op.get("op_name")
        or op.get("op_type")
        or f"op_{index}"
    )
    op_type = _clean_ascii(op.get("op_type") or op.get("kind") or name)

    # Duration in microseconds
    us_val: float | None = None
    for key in ("us", "us_per_tok", "duration_us"):
        if op.get(key) is not None:
            us_val = _finite_float(op.get(key), 0.0)
            break
    if us_val is None:
        if op.get("gpu_start_us") is not None and op.get("gpu_end_us") is not None:
            us_val = max(0.0, _finite_float(op.get("gpu_end_us")) - _finite_float(op.get("gpu_start_us")))
        elif op.get("ms") is not None:
            us_val = _finite_float(op.get("ms")) * 1000.0
        else:
            us_val = 0.0
    us_val = max(0.0, us_val)

    # Traffic in bytes
    nbytes: float | None = None
    for key in ("bytes", "bytes_per_tok", "total_bytes"):
        if op.get(key) is not None:
            nbytes = max(0.0, _finite_float(op.get(key), 0.0))
            break
    if nbytes is None:
        if op.get("bytes_read") is not None or op.get("bytes_written") is not None:
            nbytes = max(0.0, _finite_float(op.get("bytes_read"), 0.0)) + max(
                0.0, _finite_float(op.get("bytes_written"), 0.0)
            )
        elif op.get("mb_per_tok") is not None:
            nbytes = max(0.0, _finite_float(op.get("mb_per_tok"), 0.0)) * 1e6
        elif op.get("mb") is not None:
            nbytes = max(0.0, _finite_float(op.get("mb"), 0.0)) * 1e6
        else:
            nbytes = 0.0

    # Grid blocks (for tail-wave quantization check)
    blocks: int | None = None
    for key in ("blocks", "grid_blocks"):
        if op.get(key) is not None:
            try:
                blocks = int(op[key])
            except (TypeError, ValueError):
                blocks = None
            break
    if blocks is None and op.get("grid_x") is not None:
        try:
            gx = max(1, int(op["grid_x"]))
            gy = max(1, int(op.get("grid_y", 1)))
            gz = max(1, int(op.get("grid_z", 1)))
            blocks = gx * gy * gz
        except (TypeError, ValueError):
            blocks = None

    op_sm_count: int | None = None
    if op.get("sm_count") is not None:
        try:
            op_sm_count = int(op["sm_count"])
        except (TypeError, ValueError):
            op_sm_count = None

    blocks_per_sm = 1
    if op.get("blocks_per_sm") is not None:
        try:
            blocks_per_sm = max(1, int(op["blocks_per_sm"]))
        except (TypeError, ValueError):
            blocks_per_sm = 1

    return {
        "name": name,
        "op_type": op_type,
        "us": us_val,
        "bytes": nbytes,
        "blocks": blocks,
        "sm_count": op_sm_count,
        "blocks_per_sm": blocks_per_sm,
    }


def _extract_five_bar(decomposition_us: Mapping[str, Any]) -> dict[str, float]:
    """Extract the 5 canonical time-conservation buckets in microseconds."""
    def _pick(*keys: str) -> float:
        for k in keys:
            if k in decomposition_us and decomposition_us[k] is not None:
                return _finite_float(decomposition_us[k], 0.0)
        return 0.0

    t_w = _pick("T_weights_roof", "T_weights_roof_us", "t_weights_roof", "t_weights_roof_us")
    t_kv = _pick("T_kv_state_roof", "T_kv_state_roof_us", "t_kv_state_roof", "t_kv_state_roof_us")
    t_gap = _pick("T_kernel_bw_gap", "T_kernel_bw_gap_us", "t_kernel_bw_gap", "t_kernel_bw_gap_us")
    t_graph = _pick("T_graph_launch_tax", "T_graph_launch_tax_us", "t_graph_launch_tax", "t_graph_launch_tax_us")
    t_host = _pick("T_host_sync_d2h", "T_host_sync_d2h_us", "t_host_sync_d2h", "t_host_sync_d2h_us")
    return {
        "T_weights_roof_us": round(t_w, 4),
        "T_kv_state_roof_us": round(t_kv, 4),
        "T_kernel_bw_gap_us": round(t_gap, 4),
        "T_graph_launch_tax_us": round(t_graph, 4),
        "T_host_sync_d2h_us": round(t_host, 4),
    }


def compute_bandwidth_valleys(
    ops: Sequence[Mapping[str, Any]],
    wall_us: float,
    stream_gbps: float,
    target_util: float = 0.92,
    residual_warn_pct: float = 1.0,
    *,
    sm_count: int | None = None,
    decomposition_us: Mapping[str, Any] | None = None,
    itl_samples_ms: Sequence[float] | None = None,
    host_sync_us: float | None = None,
) -> dict[str, Any]:
    """Enforce <1.0% microsecond conservation and compute time-resolved Bandwidth-Valley Duty Cycle.

    Args:
        ops: Sequence of per-op dicts with duration (`us` / `us_per_tok` / `duration_us` or
            `gpu_start_us`..`gpu_end_us`), traffic (`bytes` / `bytes_read`+`bytes_written` /
            `mb_per_tok`), and optional `blocks` / `sm_count` for tail-wave auditing.
        wall_us: Measured end-to-end step wall time in microseconds.
        stream_gbps: Measured GPU/bus STREAM bandwidth ceiling in GB/s.
        target_util: Target sustained STREAM utilization fraction for recoverable headroom
            calculation (default 0.92 = 92% STREAM).
        residual_warn_pct: Maximum allowed |unexplained_residual_us| / wall_us percent
            before flagging conservation_violation=True (default 1.0%).
        sm_count: Optional device SM count for tail-wave quantization check.
        decomposition_us: Optional 5-bar dict (T_weights_roof, T_kv_state_roof,
            T_kernel_bw_gap, T_graph_launch_tax, T_host_sync_d2h).
        itl_samples_ms: Optional inter-token latency samples in ms for ITL p50/p95/p99.
        host_sync_us: Optional explicit host-sync/D2H dead time in us (when decomposition_us
            is not supplied).
    """
    wall = _finite_float(wall_us, 0.0)
    stream = _finite_float(stream_gbps, 0.0)
    tgt_u = max(0.05, min(1.0, _finite_float(target_util, 0.92)))
    warn_pct = max(0.0, _finite_float(residual_warn_pct, 1.0))

    if wall <= 0.0:
        raise ValueError(f"wall_us must be > 0, got {wall_us!r}")
    if stream <= 0.0:
        raise ValueError(f"stream_gbps must be > 0, got {stream_gbps!r}")

    target_bw_gbps = tgt_u * stream
    bw_75_thr = 0.75 * stream
    bw_10_thr = 0.10 * stream

    five_bar: dict[str, float] | None = None
    resolved_host_sync_us = max(0.0, _finite_float(host_sync_us, 0.0)) if host_sync_us is not None else 0.0
    if decomposition_us is not None:
        five_bar = _extract_five_bar(decomposition_us)
        if host_sync_us is None:
            resolved_host_sync_us = max(0.0, five_bar["T_host_sync_d2h_us"])

    op_sum_us = 0.0
    total_bytes = 0.0
    op_dead_us = 0.0
    op_mid_us = 0.0
    op_sat_us = 0.0
    recov_dead_us = 0.0
    recov_mid_us = 0.0
    recov_sat_us = 0.0

    annotated_ops: list[dict[str, Any]] = []
    tail_wave_ops: list[dict[str, Any]] = []

    for idx, raw_op in enumerate(ops):
        item = _extract_op_metrics(raw_op, idx)
        us = item["us"]
        nb = item["bytes"]
        op_sum_us += us
        total_bytes += nb

        eff_gbps = (nb / (us * 1e3)) if us > 0.0 else 0.0
        stream_pct = 100.0 * eff_gbps / stream
        ideal_us_target = nb / (target_bw_gbps * 1e3)
        recov_us = max(0.0, us - ideal_us_target)

        if eff_gbps < bw_10_thr:
            band = "DEAD_VALLEY_LT10"
            op_dead_us += us
            recov_dead_us += recov_us
        elif eff_gbps < bw_75_thr:
            band = "MID_VALLEY_10_75"
            op_mid_us += us
            recov_mid_us += recov_us
        else:
            band = "SATURATED_GE75"
            op_sat_us += us
            recov_sat_us += recov_us

        eff_sm = item["sm_count"] if item["sm_count"] is not None else sm_count
        tw_info: dict[str, Any] | None = None
        if item["blocks"] is not None and eff_sm is not None and eff_sm > 0:
            tw_info = compute_tail_wave_efficiency(
                item["blocks"],
                eff_sm,
                blocks_per_sm=item["blocks_per_sm"],
            )
            tail_wave_ops.append({"name": item["name"], **tw_info})

        annotated_ops.append(
            {
                "name": item["name"],
                "op_type": item["op_type"],
                "us": round(us, 3),
                "pct_wall_time": round(100.0 * us / wall, 2),
                "bytes": int(round(nb)),
                "mb": round(nb / 1e6, 4),
                "eff_gbps": round(eff_gbps, 2),
                "stream_util_pct": round(stream_pct, 2),
                "valley_band": band,
                "recoverable_us_at_target": round(recov_us, 3),
                "tail_wave": tw_info,
            }
        )

    # Conservation Law 1: |unexplained_residual_us| / wall_us < residual_warn_pct
    if five_bar is not None:
        accounted_us = sum(five_bar.values())
        conservation_mode = "five_bar"
    else:
        accounted_us = op_sum_us + resolved_host_sync_us
        conservation_mode = "op_sum"

    unexplained_residual_us = wall - accounted_us
    unexplained_residual_pct = abs(unexplained_residual_us) / wall * 100.0
    conservation_violation = unexplained_residual_pct > warn_pct

    # Bandwidth-Valley Duty Cycle anchored to wall_us (host_sync_us is 0 GB/s dead GPU time)
    dead_valley_us = op_dead_us + resolved_host_sync_us
    mid_valley_us = op_mid_us
    saturated_us = op_sat_us
    below_75_us = dead_valley_us + mid_valley_us
    dead_incl_unexplained_us = dead_valley_us + max(0.0, unexplained_residual_us)

    pct_below_75 = 100.0 * below_75_us / wall
    pct_dead_10 = 100.0 * dead_valley_us / wall
    pct_dead_10_incl_unexp = 100.0 * dead_incl_unexplained_us / wall
    pct_mid_10_75 = 100.0 * mid_valley_us / wall
    pct_sat_75 = 100.0 * saturated_us / wall

    recov_valleys_ops_us = recov_dead_us + recov_mid_us
    recov_total_ops_us = recov_valleys_ops_us + recov_sat_us
    recov_valleys_incl_host_us = recov_valleys_ops_us + resolved_host_sync_us

    agg_eff_gbps = total_bytes / (wall * 1e3)
    agg_stream_pct = 100.0 * agg_eff_gbps / stream

    valleys_ranked = sorted(
        [o for o in annotated_ops if o["valley_band"] != "SATURATED_GE75"],
        key=lambda x: (-x["recoverable_us_at_target"], -x["us"]),
    )

    cliffs = [t for t in tail_wave_ops if t["tail_wave_cliff"]]
    worst_tw = max(tail_wave_ops, key=lambda x: x["tail_waste_pct"]) if tail_wave_ops else None

    itl_summary: dict[str, Any] | None = None
    if itl_samples_ms:
        clean_itl = [float(x) for x in itl_samples_ms if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))]
        if clean_itl:
            itl_summary = {
                "n_samples": len(clean_itl),
                "p50_ms": _percentile(clean_itl, 50.0),
                "p95_ms": _percentile(clean_itl, 95.0),
                "p99_ms": _percentile(clean_itl, 99.0),
            }

    # Anti-false-saturation verdict
    if conservation_violation:
        verdict = "CONSERVATION_VIOLATION"
        saturation_claim_allowed = False
    elif pct_below_75 > 25.0 or pct_dead_10 > 10.0:
        verdict = "VALLEY_DOMINATED"
        saturation_claim_allowed = False
    elif agg_stream_pct >= 85.0 and pct_below_75 <= 25.0:
        verdict = "TIME_RESOLVED_SATURATED"
        saturation_claim_allowed = True
    else:
        verdict = "HEADROOM_AVAILABLE"
        saturation_claim_allowed = False

    return _sanitize_finite(
        {
            "schema": "rooflab_bandwidth_valleys_v1",
            "wall_us": round(wall, 3),
            "stream_gbps": round(stream, 2),
            "target_util": round(tgt_u, 4),
            "target_bw_gbps": round(target_bw_gbps, 2),
            "threshold_75pct_gbps": round(bw_75_thr, 2),
            "threshold_10pct_gbps": round(bw_10_thr, 2),
            "conservation_mode": conservation_mode,
            "op_sum_us": round(op_sum_us, 3),
            "host_sync_us": round(resolved_host_sync_us, 3),
            "accounted_us": round(accounted_us, 3),
            "unexplained_residual_us": round(unexplained_residual_us, 3),
            "unexplained_residual_pct": round(unexplained_residual_pct, 4),
            "residual_warn_pct": round(warn_pct, 4),
            "conservation_violation": conservation_violation,
            "conservation_status": "VIOLATION" if conservation_violation else "PASS",
            "five_bar_decomposition_us": five_bar,
            "aggregate_bytes": int(round(total_bytes)),
            "aggregate_eff_gbps": round(agg_eff_gbps, 2),
            "aggregate_stream_util_pct": round(agg_stream_pct, 2),
            "dead_valley_lt10_us": round(dead_valley_us, 3),
            "mid_valley_10_to_75_us": round(mid_valley_us, 3),
            "saturated_ge75_us": round(saturated_us, 3),
            "pct_time_below_75_stream": round(pct_below_75, 2),
            "pct_time_dead_below_10_stream": round(pct_dead_10, 2),
            "pct_time_dead_below_10_stream_incl_unexplained": round(pct_dead_10_incl_unexp, 2),
            "pct_time_mid_10_to_75_stream": round(pct_mid_10_75, 2),
            "pct_time_saturated_ge_75_stream": round(pct_sat_75, 2),
            "recoverable_us_dead_lt10": round(recov_dead_us, 3),
            "recoverable_us_mid_10_75": round(recov_mid_us, 3),
            "recoverable_us_valleys": round(recov_valleys_ops_us, 3),
            "recoverable_us_valleys_incl_host": round(recov_valleys_incl_host_us, 3),
            "recoverable_us_total": round(recov_total_ops_us, 3),
            "tail_wave_summary": {
                "ops_evaluated": len(tail_wave_ops),
                "cliff_count": len(cliffs),
                "has_tail_wave_cliff": len(cliffs) > 0,
                "worst_op": worst_tw,
                "cliffs": cliffs,
            },
            "itl_ms": itl_summary,
            "verdict": verdict,
            "saturation_claim_allowed": saturation_claim_allowed,
            "n_ops": len(annotated_ops),
            "top_valley_offenders": valleys_ranked[:10],
            "ops": annotated_ops,
        }
    )


# ---------------------------------------------------------------------------
# 4. Logit-Level Parity Classifier (Conservation Law 3)
# ---------------------------------------------------------------------------


def _normalize_step_logprobs(step: Any) -> tuple[list[tuple[Any, float]], bool]:
    """Normalize a single token step into sorted [(token_key, logprob), ...] and nan_found flag."""
    pairs: list[tuple[Any, float]] = []
    nan_found = False

    if isinstance(step, Mapping):
        if "top_logprobs" in step and isinstance(step["top_logprobs"], Sequence):
            for entry in step["top_logprobs"]:
                if not isinstance(entry, Mapping) or "logprob" not in entry:
                    continue
                key = entry.get("id", entry.get("token"))
                if key is None:
                    continue
                try:
                    lp = float(entry["logprob"])
                except (TypeError, ValueError):
                    nan_found = True
                    continue
                if not math.isfinite(lp):
                    nan_found = True
                    continue
                pairs.append((key, lp))
        else:
            for key, raw_lp in step.items():
                try:
                    lp = float(raw_lp)
                except (TypeError, ValueError):
                    nan_found = True
                    continue
                if not math.isfinite(lp):
                    nan_found = True
                    continue
                pairs.append((key, lp))
    elif isinstance(step, Sequence) and not isinstance(step, (str, bytes)):
        for idx, raw_lp in enumerate(step):
            try:
                lp = float(raw_lp)
            except (TypeError, ValueError):
                nan_found = True
                continue
            if not math.isfinite(lp):
                nan_found = True
                continue
            pairs.append((idx, lp))

    pairs.sort(key=lambda kv: (-kv[1], str(kv[0])))
    return pairs, nan_found


def _logsumexp(vals: Sequence[float]) -> float:
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals))


def compute_logit_parity(
    ref_logprobs: Sequence[Any],
    cand_logprobs: Sequence[Any],
    *,
    bit_exact_eps: float = 1e-6,
    tie_break_kl_max: float = 1e-4,
    tie_break_lp_max: float = 1e-2,
    top1_safe_min: float = 0.95,
) -> dict[str, Any]:
    """Compute quantitative logit-level parity replacing blind text SHA-256 checks.

    Accepts step sequences in any of three formats:
      - llama-server /completion `completion_probabilities` dicts (`{"top_logprobs": [{"id", "logprob"}]}`)
      - dicts mapping `{token_id_or_str: logprob}`
      - raw float sequences of logprobs `[lp_0, lp_1, ...]`

    Classifies results into:
      - BIT_EXACT: 100% top-1 agreement, max_abs_logprob_diff <= bit_exact_eps, KL <= 1e-9
      - TIE_BREAK_SAFE: small logprob/KL drift within tolerances (benign near-tie flips)
      - QUANT_OR_KERNEL_DRIFT: non-finite values, high KL, large logprob delta, or non-tie divergence
    """
    n = min(len(ref_logprobs), len(cand_logprobs))
    if n == 0:
        return {
            "n_tokens": 0,
            "prefix_tokens_scored": 0,
            "top1_match_rate": 0.0,
            "top1_agreement": 0.0,
            "first_div_token_idx": -1,
            "first_div_top1_top2_margin": None,
            "max_abs_logprob_diff": 0.0,
            "kl_div": 0.0,
            "mean_kl_div": 0.0,
            "max_kl_div": 0.0,
            "nan_detected": False,
            "classification": "QUANT_OR_KERNEL_DRIFT",
            "passed": False,
        }

    agree = 0
    max_abs_lp = 0.0
    kls: list[float] = []
    first_div_idx = -1
    first_div_margin: float | None = None
    nan_detected = False

    for i in range(n):
        r_pairs, r_nan = _normalize_step_logprobs(ref_logprobs[i])
        c_pairs, c_nan = _normalize_step_logprobs(cand_logprobs[i])
        if r_nan or c_nan:
            nan_detected = True
        if not r_pairs or not c_pairs:
            if first_div_idx < 0:
                first_div_idx = i
            continue

        r_top1 = r_pairs[0][0]
        c_top1 = c_pairs[0][0]
        if r_top1 == c_top1:
            agree += 1
        elif first_div_idx < 0:
            first_div_idx = i
            if len(r_pairs) >= 2:
                first_div_margin = round(abs(r_pairs[0][1] - r_pairs[1][1]), 6)

        # Evaluate logprob diff & KL on teacher-forced prefix up to first divergence
        if first_div_idx < 0 or i == first_div_idx:
            r_map = {k: v for k, v in r_pairs}
            c_map = {k: v for k, v in c_pairs}
            common = set(r_map.keys()) & set(c_map.keys())
            for tid in common:
                d = abs(r_map[tid] - c_map[tid])
                if d > max_abs_lp:
                    max_abs_lp = d

            # Normalized KL(P_ref || P_cand) over union support (guaranteed >= 0 by Gibbs' inequality).
            # Use a symmetric tail floor derived from both distributions rather than an asymmetric -30.0 cliff
            # so benign top-20 tail dropouts do not inject artificial KL spikes.
            union_keys = list(dict.fromkeys(list(r_map.keys()) + list(c_map.keys())))
            shared_floor = max(-20.0, min(min(r_map.values()), min(c_map.values())) - 2.0)
            r_vec = [r_map.get(k, shared_floor) for k in union_keys]
            c_vec = [c_map.get(k, shared_floor) for k in union_keys]
            r_lse = _logsumexp(r_vec)
            c_lse = _logsumexp(c_vec)
            kl = 0.0
            for rv, cv in zip(r_vec, c_vec):
                log_p = rv - r_lse
                log_q = cv - c_lse
                p = math.exp(max(-60.0, log_p))
                kl += p * (log_p - log_q)
            kls.append(max(0.0, kl))

    top1_rate = agree / float(n)
    prefix_scored = len(kls)
    prefix_agree = first_div_idx if first_div_idx >= 0 else prefix_scored
    prefix_top1_rate = (prefix_agree / float(prefix_scored)) if prefix_scored > 0 else 0.0
    early_div_distorts_top1 = bool(first_div_idx >= 0 and n >= 4 and first_div_idx < max(1, n // 4))
    max_kl = max(kls) if kls else 0.0
    mean_kl = statistics.mean(kls) if kls else 0.0

    if nan_detected:
        classification = "QUANT_OR_KERNEL_DRIFT"
    elif top1_rate == 1.0 and max_abs_lp <= bit_exact_eps and max_kl <= 1e-9:
        classification = "BIT_EXACT"
    elif (
        max_kl <= tie_break_kl_max
        and max_abs_lp <= tie_break_lp_max
        and (
            top1_rate >= top1_safe_min
            or (first_div_margin is not None and first_div_margin <= tie_break_lp_max * 2.0)
        )
    ):
        classification = "TIE_BREAK_SAFE"
    else:
        classification = "QUANT_OR_KERNEL_DRIFT"

    return _sanitize_finite(
        {
            "n_tokens": n,
            "prefix_tokens_scored": prefix_scored,
            "top1_match_rate": round(top1_rate, 6),
            "top1_agreement": round(top1_rate, 6),
            "prefix_top1_agreement": round(prefix_top1_rate, 6),
            "early_divergence_distorts_top1": early_div_distorts_top1,
            "first_div_token_idx": first_div_idx,
            "first_div_top1_top2_margin": first_div_margin,
            "max_abs_logprob_diff": round(max_abs_lp, 8),
            "kl_div": round(max_kl, 10),
            "mean_kl_div": round(mean_kl, 10),
            "max_kl_div": round(max_kl, 10),
            "nan_detected": nan_detected,
            "classification": classification,
            "passed": classification in ("BIT_EXACT", "TIE_BREAK_SAFE"),
        }
    )


# ---------------------------------------------------------------------------
# 5. Unified Probe, Profile Loader, and Pure-ASCII Renderers
# ---------------------------------------------------------------------------


def probe_all_sensors(
    *,
    device_index: int = 0,
    pid: int | None = None,
    pci_bus_id: str | None = None,
    cuda_selector: str | None = None,
    nvml_loader: Callable[[str], Any] | None = None,
    sys_root: str | Path = "/sys",
    proc_root: str | Path = "/proc",
    platform_name: str | None = None,
    which_fn: Callable[[str], str | None] | None = None,
) -> dict[str, Any]:
    """Run a unified zero-compute read-only hardware, bus, scheduler, and capability probe."""
    with NvmlHardwareSensor(
        device_index=device_index,
        cuda_selector=cuda_selector,
        lib_loader=nvml_loader,
        platform_name=platform_name,
    ) as nvml:
        nvml_snap = nvml.read_snapshot()

    resolved_bus = pci_bus_id or nvml_snap.get("pci_bus_id")
    host_sensor = HostBusAndSchedSensor(
        sys_root=sys_root,
        proc_root=proc_root,
        platform_name=platform_name,
        which_fn=which_fn,
    )
    host_snap = host_sensor.snapshot(pid=pid, pci_bus_id=resolved_bus)

    alerts: list[str] = []
    if nvml_snap.get("p2_mem_clamped"):
        alerts.append(
            f"P2_MEM_CLAMP: P{nvml_snap['pstate']} mem={nvml_snap['mem_mhz']} MHz < max {nvml_snap['mem_max_mhz']} MHz"
        )
    if nvml_snap.get("pcie_downgraded"):
        alerts.append(
            f"PCIE_DOWNGRADED: x{nvml_snap['pcie_width']} < max x{nvml_snap['pcie_width_max']}"
        )
    if nvml_snap.get("sw_power_cap"):
        alerts.append("SW_POWER_CAP: GPU hitting software power limit")
    if nvml_snap.get("thermal_throttled"):
        alerts.append(f"THERMAL_THROTTLE: {nvml_snap['throttle_summary']}")
    if (nvml_snap.get("pcie_replay_counter") or 0) > 0:
        alerts.append(f"PCIE_REPLAYS: {nvml_snap['pcie_replay_counter']} link replays")
    if host_snap["pcie_aer"].get("aer_errors_detected"):
        alerts.append(
            f"PCIE_AER_ERRORS: cor={host_snap['pcie_aer']['correctable_total']} "
            f"nf={host_snap['pcie_aer']['nonfatal_total']} fat={host_snap['pcie_aer']['fatal_total']}"
        )
    if host_snap["memory_hygiene"].get("vmswap_zero_ok") is False:
        alerts.append(f"VMSWAP_NONZERO: {host_snap['memory_hygiene']['vm_swap_kb']} kB")
    if host_snap["page_faults"].get("majflt_zero_ok") is False:
        alerts.append(f"MAJFLT_NONZERO: {host_snap['page_faults']['majflt']} major faults")

    rapl = host_snap.get("rapl") or {}
    combined_energy = {
        "gpu_nvml_supported": bool(nvml_snap.get("energy_supported")),
        "gpu_nvml_mj": nvml_snap.get("energy_mj"),
        "rapl_available": bool(rapl.get("available")),
        "rapl_source": rapl.get("source", "none"),
        "cpu_package_uj": rapl.get("package_uj"),
        "cpu_core_uj": rapl.get("core_uj"),
        "cpu_uncore_uj": rapl.get("uncore_uj"),
        "dram_uj": rapl.get("dram_uj"),
        "full_system_hw_energy_ready": bool(
            nvml_snap.get("energy_supported") and rapl.get("package_uj") is not None
        ),
    }

    return _sanitize_finite(
        {
            "schema": "rooflab_sensors_probe_v1",
            "nvml": nvml_snap,
            "host": host_snap,
            "combined_energy": combined_energy,
            "alerts": alerts,
            "healthy": len(alerts) == 0,
        }
    )


def load_valley_profile(
    profile_path: str | Path,
    *,
    stream_gbps_override: float | None = None,
    wall_us_override: float | None = None,
    sm_count_override: int | None = None,
) -> dict[str, Any]:
    """Load a JSON or JSONL profile into inputs ready for compute_bandwidth_valleys()."""
    p = Path(profile_path)
    raw_text = p.read_text(encoding="utf-8").strip()
    if not raw_text:
        raise ValueError(f"Profile file is empty: {p}")

    # Try single JSON document first; fallback to JSONL trace records.
    data: Any = None
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError:
        records = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
        data = {"ops": records}

    if isinstance(data, list):
        data = {"ops": data}
    if not isinstance(data, dict):
        raise ValueError("Profile must be a JSON object, JSON array of ops, or JSONL trace")

    ops: list[Mapping[str, Any]] = []
    if isinstance(data.get("ops"), list):
        ops = [x for x in data["ops"] if isinstance(x, Mapping)]
    elif isinstance(data.get("top_10_ops"), list):
        ops = [x for x in data["top_10_ops"] if isinstance(x, Mapping)]
    elif isinstance(data.get("profiling_raw"), Mapping) and isinstance(data["profiling_raw"].get("top_10_ops"), list):
        ops = [x for x in data["profiling_raw"]["top_10_ops"] if isinstance(x, Mapping)]

    # Filter out JSONL meta records if present
    ops = [o for o in ops if o.get("record_type") != "meta"]

    decomp = data.get("decomposition_us") or data.get("five_bar_decomposition_us")
    if not isinstance(decomp, Mapping):
        decomp = None

    wall_us = wall_us_override
    if wall_us is None:
        for k in ("wall_us", "T_wall_us", "T_total_us", "us_per_tok", "us_per_step"):
            if data.get(k) is not None:
                wall_us = _finite_float(data[k], 0.0)
                break
    if wall_us is None and decomp is not None:
        for k in ("T_total_us", "T_wall_us", "wall_us"):
            if decomp.get(k) is not None:
                wall_us = _finite_float(decomp[k], 0.0)
                break
    if wall_us is None:
        wall_us = sum(_extract_op_metrics(o, i)["us"] for i, o in enumerate(ops))

    stream_gbps = stream_gbps_override
    if stream_gbps is None:
        for k in ("stream_gbps", "stream_gbps_ref", "stream_gbps_used", "vram_stream_gbps"):
            if data.get(k) is not None:
                stream_gbps = _finite_float(data[k], 0.0)
                break
    if stream_gbps is None and isinstance(data.get("bandwidth_valley_duty_cycle"), Mapping):
        val = data["bandwidth_valley_duty_cycle"].get("stream_gbps_ref")
        if val is not None:
            stream_gbps = _finite_float(val, 0.0)
    if stream_gbps is None or stream_gbps <= 0.0:
        raise ValueError("Missing positive stream_gbps in profile; pass --stream-gbps explicitly")

    sm_count = sm_count_override
    if sm_count is None and data.get("sm_count") is not None:
        try:
            sm_count = int(data["sm_count"])
        except (TypeError, ValueError):
            sm_count = None

    host_sync_us = data.get("host_sync_us")
    if host_sync_us is not None:
        host_sync_us = _finite_float(host_sync_us, 0.0)

    itl = data.get("itl_samples_ms") if isinstance(data.get("itl_samples_ms"), list) else None

    return {
        "ops": ops,
        "wall_us": wall_us,
        "stream_gbps": stream_gbps,
        "sm_count": sm_count,
        "decomposition_us": decomp,
        "host_sync_us": host_sync_us,
        "itl_samples_ms": itl,
    }


def _box_lines(title: str, rows: Sequence[str], *, max_width: int = 78) -> str:
    w = max(64, min(78, int(max_width)))
    inner = w - 4
    bar = "+" + "-" * (w - 2) + "+"

    def _fmt(txt: str) -> str:
        c = _clean_ascii(txt).replace("\n", " ")
        if len(c) > inner:
            c = c[: inner - 3] + "..."
        return f"| {c:<{inner}} |"

    lines = [bar, _fmt(title), bar]
    for r in rows:
        if r == "---":
            lines.append(bar)
        else:
            lines.append(_fmt(r))
    lines.append(bar)
    return "\n".join(lines) + "\n"


def render_sensors_ascii(report: Mapping[str, Any], *, max_width: int = 78) -> str:
    """Render a <= 78-col pure-ASCII summary of probe_all_sensors()."""
    nv = report.get("nvml") or {}
    host = report.get("host") or {}
    rapl = host.get("rapl") or {}
    aer = host.get("pcie_aer") or {}
    sched = host.get("schedstat") or {}
    mem = host.get("memory_hygiene") or {}
    flt = host.get("page_faults") or {}
    caps = host.get("capabilities") or {}
    alerts = report.get("alerts") or []

    rows: list[str] = []
    if nv.get("available"):
        rows.append(f"GPU NVML  : {nv.get('name') or 'NVIDIA GPU'} (idx={nv.get('device_index')}, bus={nv.get('pci_bus_id') or '-'})")
        en_txt = f"{nv['energy_mj']} mJ (rc=0)" if nv.get("energy_supported") else f"UNSUPPORTED (rc={nv.get('energy_rc')})"
        rows.append(f"GPU Energy: {en_txt} | Power: {nv.get('power_w')} W / {nv.get('power_limit_w')} W")
        rows.append(
            f"Clocks/PS : SM={nv.get('sm_mhz')} MHz | MEM={nv.get('mem_mhz')}/{nv.get('mem_max_mhz')} MHz "
            f"| P{nv.get('pstate')} clamp={nv.get('p2_mem_clamped')}"
        )
        rows.append(
            f"PCIe Link : Gen{nv.get('pcie_gen')}x{nv.get('pcie_width')} (max x{nv.get('pcie_width_max')}) "
            f"| TX={nv.get('pcie_tx_kbps')} RX={nv.get('pcie_rx_kbps')} KB/s | Replays={nv.get('pcie_replay_counter')}"
        )
        rows.append(
            f"Util/Thrt : GPU={nv.get('gpu_util_pct')}% MEM={nv.get('mem_ctrl_util_pct')}% "
            f"| Throttle={nv.get('throttle_summary')}"
        )
    else:
        rows.append("GPU NVML  : UNAVAILABLE (no libnvidia-ml / nvml.dll or GPU absent)")

    rows.append("---")
    if rapl.get("available"):
        rows.append(
            f"RAPL CPU  : pkg={rapl.get('package_uj')} uJ | core={rapl.get('core_uj')} uJ"
        )
        rows.append(
            f"RAPL MEM  : uncore={rapl.get('uncore_uj')} uJ | dram={rapl.get('dram_uj')} uJ"
        )
    else:
        rows.append(f"RAPL uJ   : UNAVAILABLE ({rapl.get('status', caps.get('rapl_status', 'n/a'))})")

    if aer.get("available"):
        rows.append(
            f"PCIe AER  : bus={aer.get('pci_bus_id')} cor={aer.get('correctable_total')} "
            f"nf={aer.get('nonfatal_total')} fat={aer.get('fatal_total')}"
        )
    else:
        rows.append(f"PCIe AER  : UNAVAILABLE ({aer.get('reason', 'n/a')})")

    rows.append(
        f"Proc/Mem  : VmSwap={mem.get('vm_swap_kb')} kB (ok={mem.get('vmswap_zero_ok')}) "
        f"| majflt={flt.get('majflt')} minflt={flt.get('minflt')}"
    )
    rows.append(
        f"Schedstat : run_ns={sched.get('run_ns')} wait_ns={sched.get('wait_ns')} "
        f"wait_pct={sched.get('wait_ratio_pct')}"
    )
    rows.append("---")
    rows.append(
        f"Caps      : RAPL={caps.get('rapl_status')} | RmProfAdmin={caps.get('rm_profiling_admin_only')} "
        f"| perf_paranoid={caps.get('perf_event_paranoid')}"
    )
    rows.append(
        f"Tools     : ncu={caps.get('ncu_available')} | compute-sanitizer={caps.get('compute_sanitizer_available')} "
        f"| nvidia-smi={caps.get('nvidia_smi_available')}"
    )
    rows.append("---")
    if alerts:
        for a in alerts[:6]:
            rows.append(f"ALERT     : {a}")
    else:
        rows.append("STATUS    : HEALTHY (0 sensor or bus hygiene alerts)")

    return _box_lines("ROOFLAB FULL-SENSOR & CAPABILITY PROBE", rows, max_width=max_width)


def render_valleys_ascii(report: Mapping[str, Any], *, max_width: int = 78) -> str:
    """Render a <= 78-col pure-ASCII summary of compute_bandwidth_valleys()."""
    tw = report.get("tail_wave_summary") or {}
    itl = report.get("itl_ms")
    rows: list[str] = [
        f"Verdict   : {report.get('verdict')} (saturation_claim_allowed={report.get('saturation_claim_allowed')})",
        f"Step/Roof : wall={report.get('wall_us')} us | STREAM={report.get('stream_gbps')} GB/s "
        f"| agg={report.get('aggregate_eff_gbps')} GB/s ({report.get('aggregate_stream_util_pct')}%)",
        f"Law 1 Con : {report.get('conservation_status')} ({report.get('conservation_mode')}) "
        f"| residual={report.get('unexplained_residual_us')} us ({report.get('unexplained_residual_pct')}% vs <{report.get('residual_warn_pct')}%)",
        "---",
        f"Valleys   : <75%={report.get('pct_time_below_75_stream')}% | <10% dead+host={report.get('pct_time_dead_below_10_stream')}% "
        f"| >=75%={report.get('pct_time_saturated_ge_75_stream')}%",
        f"Recov@{int(round(float(report.get('target_util', 0.92)) * 100))}% : "
        f"valleys={report.get('recoverable_us_valleys')} us (incl_host={report.get('recoverable_us_valleys_incl_host')} us) "
        f"| total={report.get('recoverable_us_total')} us",
        f"Tail-Wave : evaluated={tw.get('ops_evaluated', 0)} | cliffs={tw.get('cliff_count', 0)}",
    ]
    if itl:
        rows.append(
            f"ITL (ms)  : p50={itl.get('p50_ms')} | p95={itl.get('p95_ms')} | p99={itl.get('p99_ms')} (n={itl.get('n_samples')})"
        )

    offenders = report.get("top_valley_offenders") or []
    if offenders:
        rows.append("---")
        rows.append(f"{'Top Valley Op':<28} {'Band':<16} {'us':>8} {'GB/s':>7} {'Recov':>8}")
        for op in offenders[:5]:
            nm = _clean_ascii(op.get("name", ""))[:28]
            bd = _clean_ascii(op.get("valley_band", ""))[:16]
            rows.append(
                f"{nm:<28} {bd:<16} {float(op.get('us', 0.0)):>8.1f} "
                f"{float(op.get('eff_gbps', 0.0)):>7.1f} {float(op.get('recoverable_us_at_target', 0.0)):>8.1f}"
            )

    return _box_lines("ROOFLAB TIME-RESOLVED BANDWIDTH VALLEYS & CONSERVATION", rows, max_width=max_width)
