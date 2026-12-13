"""CPU Hardware-Counter, VMStat, RAPL/PL1-PL2 Clock, and Context-Ladder Telemetry Gate.

Supports two execution modes automatically:
  1. Native `perf stat -x ,` hardware counters (cycles:u, instructions:u,
     cache-references:u, cache-misses:u, branches:u, branch-misses:u) whenever
     `perf` is installed and permitted.
  2. Zero-dependency unprivileged fallback using POSIX `rusage` + lightweight
     sysfs CPU/GPU clock, `/proc/vmstat`, and Intel RAPL power-limit sampling
     (works out-of-the-box on any Linux host without sudo or extra packages).

Flags physical bottlenecks directly for optimization agents:
  - LOW_IPC_MEM_BOUND (IPC < 1.0)
  - HIGH_CACHE_MISS_OR_FALSE_SHARING (cache miss rate > 12%)
  - HIGH_BRANCH_MISS (branch miss rate > 5%)
  - PL1_CPU_THERMAL_THROTTLING (min/max CPU clock < 0.90)
  - PL1_POWER_DECAY (PL1 sustained / PL2 burst clock ratio < 0.88)
  - RAPL_PL1_CLAMPED (measured RAPL package watts >= 95% of PL1 limit)
  - OS_CONTENTION_CTX_SW (high involuntary context switches per second)
  - HOST_SWAP_ACTIVITY (`/proc/vmstat` pswpin or pswpout delta > 0)
  - MAJOR_PAGE_FAULTS (`/proc/vmstat` pgmajfault delta > 50)
  - THP_ALLOC_PRESSURE (`/proc/vmstat` thp_fault_alloc delta > 100)
"""

from __future__ import annotations

import ctypes
import math
import os
import platform
import shutil
import statistics
import struct
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

resource: Any = None
try:
    import resource as _resource

    resource = _resource
except ImportError:
    resource = None

from .stats_gate import build_balanced_ab_schedule, sample_telemetry

DEFAULT_PERF_EVENTS = (
    "cycles:u",
    "instructions:u",
    "cache-references:u",
    "cache-misses:u",
    "branches:u",
    "branch-misses:u",
    "context-switches",
)

# Full user+kernel PMU event set (exposes kernel mmap page faults, driver ioctl, and futex stalls
# when kernel.perf_event_paranoid <= 0).
FULL_PERF_EVENTS = (
    "cycles",
    "instructions",
    "cache-references",
    "cache-misses",
    "branches",
    "branch-misses",
    "context-switches",
)

VMSTAT_KEYS = (
    "pgfault",
    "pgmajfault",
    "pswpin",
    "pswpout",
    "thp_fault_alloc",
    "pgsteal_kswapd",
    "pgsteal_direct",
    "compact_stall",
)

DEFAULT_CONTEXT_LADDER: tuple[int, ...] = (1024, 16384, 65536)
FULL_CONTEXT_LADDER_POINTS: tuple[int, ...] = (
    512,
    1024,
    2048,
    4096,
    8192,
    16384,
    32768,
    65536,
    131072,
    262144,
)
DEFAULT_PREFILL_SWEEP: tuple[int, ...] = (64, 128, 512, 2048, 8192)
MIN_WARMUP_TOKENS_T2_FLOOR: int = 128
DEFAULT_VRAM_POLL_INTERVAL_MS: int = 500
MIN_SAFE_VRAM_POLL_INTERVAL_MS: int = 250

_SYS_PERF_EVENT_OPEN_X86_64: int = 298
_PERF_TYPE_HARDWARE: int = 0
_PERF_FLAG_FD_CLOEXEC: int = 8
_PERF_HW_EVENTS: tuple[tuple[int, str], ...] = (
    (0, "cycles:u"),
    (1, "instructions:u"),
    (2, "cache-references:u"),
    (3, "cache-misses:u"),
    (4, "branches:u"),
    (5, "branch-misses:u"),
)


def _sanitize_finite(obj: Any) -> Any:
    """Replace any non-finite float with None for strict JSON safety."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_finite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_finite(v) for v in obj]
    return obj


def _to_finite_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


@dataclass
class QuiescenceReport:
    quiescent: bool
    verdict: str  # QUIESCENT | VOID_NOISE
    other_cpu_busy_pct: float | None = None
    gpu_util_pct: float | None = None
    waited_s: float = 0.0
    attempts: int = 1
    reason: str = ""


@dataclass
class PerfGateReport:
    command: list[str]
    backend: str  # perf_stat, perf_event_open, or rusage_fallback
    returncode: int
    wall_time_s: float
    user_time_s: float | None
    sys_time_s: float | None
    peak_rss_mib: float | None
    voluntary_ctx_sw: int | None
    involuntary_ctx_sw: int | None
    counters: dict[str, float] = field(default_factory=dict)
    ipc: float | None = None
    cache_miss_rate_pct: float | None = None
    branch_miss_rate_pct: float | None = None
    cpu_freq_start_mhz: float | None = None
    cpu_freq_min_mhz: float | None = None
    cpu_freq_max_mhz: float | None = None
    gpu_clock_min_mhz: float | None = None
    gpu_clock_max_mhz: float | None = None
    max_gpu_temp_c: float | None = None
    max_cpu_temp_c: float | None = None
    diagnostics: list[str] = field(default_factory=list)
    vmstat_delta: dict[str, int] = field(default_factory=dict)
    rapl_status: str = "unavailable"
    rapl_avg_watts: float | None = None
    rapl_pl1_limit_w: float | None = None
    rapl_pl2_limit_w: float | None = None
    cpu_pl2_burst_mhz: float | None = None
    cpu_pl1_sustained_mhz: float | None = None
    cpu_pl1_retention_ratio: float | None = None
    cpu_power_phase: str | None = None
    vram_poll_interval_ms: int = 500
    observer_safe_polling: bool = True
    peak_vram_mib: float | None = None
    child_majflt_delta: int = 0
    proc_majflt_last: int | None = None
    page_cache_headroom: dict[str, Any] | None = None
    ddr4_read_gbps: float | None = None
    ddr4_write_gbps: float | None = None
    ddr4_total_gbps: float | None = None
    rapl_dram_watts: float | None = None
    quiescence: dict[str, Any] | None = None


@dataclass
class ContextLadderPoint:
    target_ctx_tokens: int
    effective_prompt_tokens: int
    clamped_from: int | None = None
    skipped_reason: str | None = None
    pp_tps: float | None = None
    tg_tps: float | None = None
    ms_per_eval: float | None = None
    peak_vram_mib: float | None = None
    vm_swap_kb: int = 0
    vmstat_delta: dict[str, int] = field(default_factory=dict)
    pl1_retention_ratio: float | None = None
    passed_hard_gates: bool = True
    violations: list[str] = field(default_factory=list)
    majflt_delta: int = 0
    parity_exact: bool | None = None


@dataclass
class ContextLadderReport:
    preset: str
    preset_ctx_limit: int
    vram_cap_mib: float
    points: list[ContextLadderPoint]
    tg_decay_pct_per_16k: float | None = None
    all_hard_gates_passed: bool = True


def read_proc_vmstat(path: str | Path = "/proc/vmstat") -> dict[str, int]:
    """Read key paging/swap/THP counters from /proc/vmstat without elevated privileges."""
    p = Path(path)
    out: dict[str, int] = {}
    wanted = set(VMSTAT_KEYS)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError:
        return out
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        key = parts[0]
        if key not in wanted:
            continue
        try:
            out[key] = int(parts[1])
        except ValueError:
            continue
    return out


def diff_vmstat(before: dict[str, int], after: dict[str, int]) -> dict[str, int]:
    """Compute non-negative deltas across two /proc/vmstat snapshots."""
    if not before or not after:
        return {}
    deltas: dict[str, int] = {}
    for key in VMSTAT_KEYS:
        if key in before or key in after:
            deltas[f"{key}_delta"] = max(0, int(after.get(key, 0)) - int(before.get(key, 0)))
    if "pgsteal_kswapd_delta" in deltas or "pgsteal_direct_delta" in deltas:
        deltas["pgsteal_delta"] = deltas.get("pgsteal_kswapd_delta", 0) + deltas.get("pgsteal_direct_delta", 0)
    return deltas


def _read_sysfs_int(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def read_rapl_snapshot(base_dir: str | Path = "/sys/class/powercap/intel-rapl:0") -> dict[str, Any]:
    """Read Intel RAPL energy counter and PL1/PL2 limits gracefully without root.

    On modern Linux kernels (CVE-2020-8694), energy_uj is typically 0400 root:root
    while constraint_0/1 power limits remain world-readable. Never raises PermissionError.
    """
    d = Path(base_dir)
    if not d.exists():
        return {
            "status": "unavailable",
            "energy_uj": None,
            "max_energy_range_uj": None,
            "pl1_limit_w": None,
            "pl2_limit_w": None,
        }

    pl1_uw = _read_sysfs_int(d / "constraint_0_power_limit_uw")
    pl2_uw = _read_sysfs_int(d / "constraint_1_power_limit_uw")
    max_range_uj = _read_sysfs_int(d / "max_energy_range_uj")

    energy_uj: int | None = None
    status = "unavailable"
    energy_path = d / "energy_uj"
    try:
        energy_uj = int(energy_path.read_text(encoding="utf-8").strip())
        status = "ok"
    except PermissionError:
        status = "permission_denied"
    except (OSError, ValueError):
        status = "unavailable"

    return {
        "status": status,
        "energy_uj": energy_uj,
        "max_energy_range_uj": max_range_uj,
        "pl1_limit_w": round(pl1_uw / 1e6, 2) if (pl1_uw is not None and pl1_uw > 0) else None,
        "pl2_limit_w": round(pl2_uw / 1e6, 2) if (pl2_uw is not None and pl2_uw > 0) else None,
    }


def compute_rapl_watts(
    before: dict[str, Any],
    after: dict[str, Any],
    wall_s: float,
) -> float | None:
    """Compute average package power in Watts across two RAPL snapshots, handling counter wrap."""
    if not math.isfinite(wall_s) or wall_s <= 0.0:
        return None
    if before.get("status") != "ok" or after.get("status") != "ok":
        return None
    e0 = before.get("energy_uj")
    e1 = after.get("energy_uj")
    if not isinstance(e0, int) or not isinstance(e1, int):
        return None
    if e1 >= e0:
        delta_uj = e1 - e0
    else:
        max_range = after.get("max_energy_range_uj") or before.get("max_energy_range_uj")
        if not isinstance(max_range, int) or max_range <= 0 or e0 > max_range:
            return None
        delta_uj = (max_range - e0) + e1
    watts = (delta_uj * 1e-6) / wall_s
    return round(watts, 2) if math.isfinite(watts) else None


def read_rapl_time_window_s(
    powercap_root: str | Path = "/sys/class/powercap",
    *,
    default_tau_s: float = 28.0,
) -> float:
    """Read dynamic CPU package PL1 tau (seconds) from Linux RAPL sysfs, falling back to default_tau_s."""
    p = Path(powercap_root) / "intel-rapl:0" / "constraint_0_time_window_us"
    try:
        raw = p.read_text(encoding="utf-8").strip()
        val_s = float(raw) / 1e6
        if math.isfinite(val_s) and 1.0 <= val_s <= 600.0:
            return round(val_s, 3)
    except (OSError, ValueError):
        pass
    return float(default_tau_s)


def classify_pl1_pl2_phase(
    freq_series: list[tuple[float, float]],
    *,
    pl1_limit_w: float | None = None,
    rapl_avg_watts: float | None = None,
    retention_threshold: float = 0.88,
    pl1_tau_s: float | None = None,
) -> dict[str, Any]:
    """Classify CPU clock trace into PL2 burst vs PL1 sustained phase.

    Works even when Intel RAPL energy_uj is permission-denied by comparing early
    burst clocks (t <= min(10s, tau/2)) against sustained clocks (t >= tau), where
    tau is read from RAPL `constraint_0_time_window_us` when available (default 28.0s).
    """
    tau_s = float(pl1_tau_s) if (pl1_tau_s is not None and math.isfinite(float(pl1_tau_s)) and float(pl1_tau_s) > 0.0) else 28.0
    clean = sorted(
        ((float(t), float(f)) for t, f in freq_series if math.isfinite(t) and math.isfinite(f) and f > 0.0),
        key=lambda x: x[0],
    )
    if not clean:
        return {
            "pl2_burst_mhz": None,
            "pl1_sustained_mhz": None,
            "pl1_retention_ratio": None,
            "pl1_tau_s": tau_s,
            "power_phase": "UNKNOWN",
        }
    if len(clean) == 1:
        f0 = round(clean[0][1], 1)
        return {
            "pl2_burst_mhz": f0,
            "pl1_sustained_mhz": f0,
            "pl1_retention_ratio": 1.0,
            "pl1_tau_s": tau_s,
            "power_phase": "SHORT_RUN",
        }

    t0 = clean[0][0]
    span_s = clean[-1][0] - t0
    early_cut_s = min(10.0, max(2.0, 0.4 * tau_s))
    if span_s >= max(15.0, early_cut_s + 5.0):
        early = [f for t, f in clean if (t - t0) <= early_cut_s]
        if not early:
            early = [f for _, f in clean[: max(1, len(clean) // 3)]]
    else:
        early = [f for _, f in clean[: max(1, len(clean) // 3)]]

    if span_s >= tau_s + 7.0:
        late = [f for t, f in clean if (t - t0) >= tau_s]
        if not late:
            late = [f for _, f in clean[-max(1, (len(clean) * 2 + 4) // 5) :]]
    else:
        late = [f for _, f in clean[-max(1, (len(clean) * 2 + 4) // 5) :]]

    pl2_mhz = round(float(statistics.median(early)), 1)
    pl1_mhz = round(float(statistics.median(late)), 1)
    ratio = round(pl1_mhz / pl2_mhz, 3) if pl2_mhz > 0.0 else None

    if ratio is not None and ratio < retention_threshold:
        phase = "PL1_DECAY"
    elif (
        rapl_avg_watts is not None
        and pl1_limit_w is not None
        and pl1_limit_w > 0.0
        and rapl_avg_watts >= 0.95 * pl1_limit_w
    ):
        phase = "PL1_CLAMPED_RAPL"
    elif ratio is not None and ratio >= 0.95:
        phase = "STEADY_BOOST"
    else:
        phase = "MODERATE_DROOP"

    return {
        "pl2_burst_mhz": pl2_mhz,
        "pl1_sustained_mhz": pl1_mhz,
        "pl1_retention_ratio": ratio,
        "pl1_tau_s": tau_s,
        "power_phase": phase,
    }


def parse_perf_stat_csv(stderr_text: str) -> dict[str, float]:
    """Parse `perf stat -x ,` CSV lines into a clean counter dictionary."""
    counters: dict[str, float] = {}
    for line in stderr_text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(",")
        if len(parts) < 3:
            continue
        val_str = parts[0].strip()
        event = parts[2].strip()
        if not event or val_str in ("<not supported>", "<not counted>", ""):
            continue
        try:
            counters[event] = float(val_str.replace(" ", ""))
        except ValueError:
            continue
    return counters


def diagnose_counters(
    counters: dict[str, float],
    wall_time_s: float,
    involuntary_ctx_sw: int | None,
    cpu_min_mhz: float | None,
    cpu_max_mhz: float | None,
    gpu_min_mhz: float | None,
    gpu_max_mhz: float | None,
    *,
    vmstat_delta: dict[str, int] | None = None,
    rapl_avg_watts: float | None = None,
    rapl_pl1_limit_w: float | None = None,
    pl1_retention_ratio: float | None = None,
    child_majflt_delta: int | None = None,
    vram_poll_interval_ms: int | None = None,
    page_cache_headroom: dict[str, Any] | None = None,
) -> tuple[float | None, float | None, float | None, list[str]]:
    """Derive IPC, cache/branch miss rates, and physical bottleneck diagnostics."""
    def _find(prefix: str) -> float | None:
        for k, v in counters.items():
            if k == prefix or k.startswith(prefix + ":"):
                return v
        return None

    cycles = _find("cycles")
    insns = _find("instructions")
    cref = _find("cache-references")
    cmiss = _find("cache-misses")
    br = _find("branches")
    bmiss = _find("branch-misses")

    ipc = round(insns / cycles, 3) if (cycles and cycles > 0 and insns is not None) else None
    cmiss_pct = round((cmiss / cref) * 100.0, 2) if (cref and cref > 0 and cmiss is not None) else None
    bmiss_pct = round((bmiss / br) * 100.0, 2) if (br and br > 0 and bmiss is not None) else None

    diags: list[str] = []
    if ipc is not None:
        if ipc < 1.0:
            diags.append(f"LOW_IPC_MEM_BOUND: IPC={ipc:.2f} (<1.0) indicates memory-bandwidth or cache-miss stalls.")
        elif ipc >= 2.5:
            diags.append(f"COMPUTE_BOUND_HIGH_IPC: IPC={ipc:.2f} (>=2.5) indicates ALU/FMA saturation.")

    if cmiss_pct is not None and cmiss_pct > 12.0:
        diags.append(
            f"HIGH_CACHE_MISS_OR_FALSE_SHARING: cache-miss rate={cmiss_pct:.2f}% (>12%); "
            "check tiling, prefetch, or 64B cache-line false sharing."
        )

    if bmiss_pct is not None and bmiss_pct > 5.0:
        diags.append(f"HIGH_BRANCH_MISS: branch-miss rate={bmiss_pct:.2f}% (>5%); consider branchless masking.")

    if cpu_min_mhz and cpu_max_mhz and cpu_max_mhz > 0 and (cpu_min_mhz / cpu_max_mhz) < 0.90:
        diags.append(
            f"PL1_CPU_THERMAL_THROTTLING: CPU clock swung {cpu_min_mhz:.0f}..{cpu_max_mhz:.0f} MHz "
            f"(ratio {cpu_min_mhz / cpu_max_mhz:.2f} < 0.90)."
        )

    if pl1_retention_ratio is not None and pl1_retention_ratio < 0.88:
        diags.append(
            f"PL1_POWER_DECAY: sustained/burst CPU clock ratio={pl1_retention_ratio:.3f} (<0.88); "
            "increase cooldown or account for PL2-to-PL1 power droop in A/B pairs."
        )

    if (
        rapl_avg_watts is not None
        and rapl_pl1_limit_w is not None
        and rapl_pl1_limit_w > 0.0
        and rapl_avg_watts >= 0.95 * rapl_pl1_limit_w
    ):
        diags.append(
            f"RAPL_PL1_CLAMPED: average package power={rapl_avg_watts:.1f}W >= 95% of PL1 ({rapl_pl1_limit_w:.1f}W)."
        )

    if gpu_min_mhz and gpu_max_mhz and gpu_max_mhz > 0 and (gpu_min_mhz / gpu_max_mhz) < 0.90:
        diags.append(
            f"GPU_CLOCK_THROTTLING: GPU SM clock swung {gpu_min_mhz:.0f}..{gpu_max_mhz:.0f} MHz "
            f"(ratio {gpu_min_mhz / gpu_max_mhz:.2f} < 0.90)."
        )

    if wall_time_s > 0.1 and involuntary_ctx_sw is not None and (involuntary_ctx_sw / wall_time_s) > 200.0:
        diags.append(
            f"OS_CONTENTION_CTX_SW: {involuntary_ctx_sw / wall_time_s:.0f} involuntary ctx-sw/s; "
            "verify background load and thread count."
        )

    if vmstat_delta:
        pswpin = int(vmstat_delta.get("pswpin_delta", 0))
        pswpout = int(vmstat_delta.get("pswpout_delta", 0))
        pgmaj = int(vmstat_delta.get("pgmajfault_delta", 0))
        thp = int(vmstat_delta.get("thp_fault_alloc_delta", 0))
        if pswpin > 0 or pswpout > 0:
            diags.append(
                f"HOST_SWAP_ACTIVITY: /proc/vmstat recorded pswpin={pswpin}, pswpout={pswpout}; "
                "invalidates bandwidth/latency benchmark."
            )
        if pgmaj > 50:
            diags.append(
                f"MAJOR_PAGE_FAULTS: /proc/vmstat pgmajfault_delta={pgmaj} (>50); "
                "cold mmap reads or page-cache thrashing detected."
            )
        if thp > 100:
            diags.append(
                f"THP_ALLOC_PRESSURE: /proc/vmstat thp_fault_alloc_delta={thp} (>100); "
                "transparent huge-page allocation latency may perturb measurements."
            )

    if child_majflt_delta is not None and int(child_majflt_delta) > 0:
        diags.append(
            f"CHILD_MAJOR_PAGE_FAULTS: process majflt_delta={int(child_majflt_delta)} (>0); "
            "cold mmap disk reads or page-cache eviction detected."
        )

    if vram_poll_interval_ms is not None and int(vram_poll_interval_ms) < MIN_SAFE_VRAM_POLL_INTERVAL_MS:
        diags.append(
            f"OBSERVER_POLL_TOO_FAST: vram_poll_interval_ms={int(vram_poll_interval_ms)} "
            f"(<{MIN_SAFE_VRAM_POLL_INTERVAL_MS} ms); prefer {DEFAULT_VRAM_POLL_INTERVAL_MS} ms observer-safe polling."
        )

    if page_cache_headroom and page_cache_headroom.get("thrash_risk"):
        diags.append(
            f"PAGE_CACHE_THRASH_RISK: deficit={page_cache_headroom.get('deficit_gib')} GiB, "
            f"recommended_cache_ram_gib={page_cache_headroom.get('recommended_cache_ram_gib')}."
        )

    return ipc, cmiss_pct, bmiss_pct, diags


def _read_proc_stat_cpu(proc_stat_path: str | Path = "/proc/stat") -> tuple[int, int] | None:
    """Read aggregate CPU (total_ticks, idle_ticks) from /proc/stat."""
    try:
        text = Path(proc_stat_path).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    for line in text.splitlines():
        if not line.startswith("cpu "):
            continue
        parts = line.split()[1:]
        if len(parts) < 4:
            return None
        try:
            vals = [int(p) for p in parts[:8]]
        except ValueError:
            return None
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        total = sum(vals)
        return total, idle
    return None


def _read_pid_cpu_ticks(pid: int | None, proc_root: str | Path = "/proc") -> int | None:
    """Read cumulative utime + stime ticks for target PID from /proc/<pid>/stat."""
    if pid is None or int(pid) <= 0:
        return None
    p = Path(proc_root) / str(int(pid)) / "stat"
    try:
        raw = p.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return None
    rparen = raw.rfind(")")
    if rparen < 0:
        return None
    fields = raw[rparen + 1 :].strip().split()
    if len(fields) <= 12:
        return None
    try:
        return max(0, int(fields[11]) + int(fields[12]))
    except ValueError:
        return None


def _probe_live_gpu_util_pct() -> float | None:
    """Best-effort zero-sudo GPU utilization % via NVML sidecar or nvidia-smi."""
    try:
        from .hw_probe_v2 import NvmlSidecar

        nv = NvmlSidecar(0)
        if nv.open():
            try:
                snap = nv.sample()
                val = _to_finite_float(snap.get("gpu_util_pct"))
                if val is not None:
                    return val
            finally:
                nv.close()
    except Exception:
        pass

    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            res = subprocess.run(
                [smi, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                vals = []
                for line in res.stdout.strip().splitlines():
                    v = _to_finite_float(line.strip())
                    if v is not None:
                        vals.append(v)
                if vals:
                    return max(vals)
        except Exception:
            pass
    return None


def check_host_quiescence(
    *,
    sample_s: float = 0.25,
    max_other_cpu_pct: float = 10.0,
    max_gpu_util_pct: float = 5.0,
    target_pid: int | None = None,
    proc_stat_path: str | Path = "/proc/stat",
    proc_root: str | Path = "/proc",
    gpu_util_fn: Callable[[], float | None] | None = None,
    sleep_fn: Callable[[float], Any] | None = None,
) -> QuiescenceReport:
    """Measure background CPU busy % (excluding optional target PID) and GPU util %."""
    sleeper = sleep_fn or time.sleep
    win = max(0.0, float(sample_s))
    cpu0 = _read_proc_stat_cpu(proc_stat_path)
    pid0 = _read_pid_cpu_ticks(target_pid, proc_root=proc_root) if cpu0 is not None else None
    if cpu0 is not None and win > 0.0:
        sleeper(win)
    cpu1 = _read_proc_stat_cpu(proc_stat_path) if cpu0 is not None else None
    pid1 = _read_pid_cpu_ticks(target_pid, proc_root=proc_root) if cpu1 is not None else None

    other_cpu_busy_pct: float | None = None
    if cpu0 is not None and cpu1 is not None:
        d_total = max(0, cpu1[0] - cpu0[0])
        d_idle = max(0, cpu1[1] - cpu0[1])
        d_busy = max(0, d_total - d_idle)
        d_pid = max(0, pid1 - pid0) if (pid0 is not None and pid1 is not None) else 0
        d_other = max(0, d_busy - d_pid)
        other_cpu_busy_pct = round((100.0 * d_other / d_total) if d_total > 0 else 0.0, 2)

    gpu_util_pct: float | None = None
    try:
        raw_gpu = gpu_util_fn() if gpu_util_fn is not None else _probe_live_gpu_util_pct()
        gpu_util_pct = _to_finite_float(raw_gpu)
        if gpu_util_pct is not None:
            gpu_util_pct = round(max(0.0, gpu_util_pct), 2)
    except Exception:
        gpu_util_pct = None

    if other_cpu_busy_pct is None and gpu_util_pct is None:
        return QuiescenceReport(
            quiescent=True,
            verdict="QUIESCENT",
            other_cpu_busy_pct=None,
            gpu_util_pct=None,
            waited_s=0.0,
            attempts=1,
            reason="sensors_unavailable",
        )

    violations: list[str] = []
    if other_cpu_busy_pct is not None and other_cpu_busy_pct > float(max_other_cpu_pct):
        violations.append(f"other_cpu_busy_pct={other_cpu_busy_pct:.2f}%>{float(max_other_cpu_pct):.1f}%")
    if gpu_util_pct is not None and gpu_util_pct > float(max_gpu_util_pct):
        violations.append(f"gpu_util_pct={gpu_util_pct:.2f}%>{float(max_gpu_util_pct):.1f}%")

    if violations:
        return QuiescenceReport(
            quiescent=False,
            verdict="VOID_NOISE",
            other_cpu_busy_pct=other_cpu_busy_pct,
            gpu_util_pct=gpu_util_pct,
            waited_s=0.0,
            attempts=1,
            reason="; ".join(violations),
        )
    return QuiescenceReport(
        quiescent=True,
        verdict="QUIESCENT",
        other_cpu_busy_pct=other_cpu_busy_pct,
        gpu_util_pct=gpu_util_pct,
        waited_s=0.0,
        attempts=1,
        reason="host_quiescent",
    )


def wait_for_host_quiescence(
    *,
    max_other_cpu_pct: float = 10.0,
    max_gpu_util_pct: float = 5.0,
    max_wait_s: float = 30.0,
    poll_interval_s: float = 1.0,
    sample_s: float = 0.25,
    target_pid: int | None = None,
    proc_stat_path: str | Path = "/proc/stat",
    proc_root: str | Path = "/proc",
    gpu_util_fn: Callable[[], float | None] | None = None,
    sleep_fn: Callable[[float], Any] | None = None,
    monotonic_fn: Callable[[], float] | None = None,
) -> QuiescenceReport:
    """Poll host quiescence until CPU/GPU noise settles or max_wait_s expires."""
    sleeper = sleep_fn or time.sleep
    mono = monotonic_fn or time.monotonic
    t_start = float(mono())
    budget = max(0.0, float(max_wait_s))
    poll_step = max(0.0, float(poll_interval_s))
    attempts = 0

    while True:
        attempts += 1
        rep = check_host_quiescence(
            sample_s=sample_s,
            max_other_cpu_pct=max_other_cpu_pct,
            max_gpu_util_pct=max_gpu_util_pct,
            target_pid=target_pid,
            proc_stat_path=proc_stat_path,
            proc_root=proc_root,
            gpu_util_fn=gpu_util_fn,
            sleep_fn=sleeper,
        )
        elapsed = max(0.0, float(mono()) - t_start)
        if rep.quiescent or elapsed >= budget:
            return QuiescenceReport(
                quiescent=rep.quiescent,
                verdict=rep.verdict,
                other_cpu_busy_pct=rep.other_cpu_busy_pct,
                gpu_util_pct=rep.gpu_util_pct,
                waited_s=round(elapsed, 3),
                attempts=attempts,
                reason=rep.reason,
            )
        step = min(poll_step, max(0.0, budget - elapsed))
        if step <= 0.0:
            return QuiescenceReport(
                quiescent=rep.quiescent,
                verdict=rep.verdict,
                other_cpu_busy_pct=rep.other_cpu_busy_pct,
                gpu_util_pct=rep.gpu_util_pct,
                waited_s=round(elapsed, 3),
                attempts=attempts,
                reason=rep.reason,
            )
        sleeper(step)


def evaluate_observer_overhead(
    tps_without_observer: Sequence[float],
    tps_with_observer: Sequence[float],
    *,
    budget_pct: float = 0.3,
) -> dict[str, Any]:
    """Compare paired A/A throughput without vs with telemetry observer under budget_pct."""
    b_pct = float(budget_pct)
    if not math.isfinite(b_pct) or b_pct < 0.0:
        raise ValueError(f"budget_pct must be finite and >= 0, got {budget_pct!r}")
    without_vals = [float(x) for x in tps_without_observer]
    with_vals = [float(x) for x in tps_with_observer]
    if not without_vals or len(without_vals) != len(with_vals):
        raise ValueError("tps_without_observer and tps_with_observer must be non-empty paired sequences of equal length")
    for v in (*without_vals, *with_vals):
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError(f"All throughput samples must be finite positive numbers, got {v!r}")

    mean_wo = statistics.fmean(without_vals)
    mean_w = statistics.fmean(with_vals)
    med_wo = statistics.median(without_vals)
    med_w = statistics.median(with_vals)
    mean_delta_pct = ((mean_w - mean_wo) / mean_wo) * 100.0
    med_delta_pct = ((med_w - med_wo) / med_wo) * 100.0
    passed = bool(abs(mean_delta_pct) <= b_pct)
    return {
        "passed": passed,
        "delta_pct": round(mean_delta_pct, 4),
        "mean_delta_pct": round(mean_delta_pct, 4),
        "median_delta_pct": round(med_delta_pct, 4),
        "budget_pct": b_pct,
        "verdict": "OBSERVER_SAFE" if passed else "OBSERVER_OVERHEAD_EXCEEDED",
        "n_pairs": len(without_vals),
        "mean_without_tps": round(mean_wo, 4),
        "mean_with_tps": round(mean_w, 4),
        "median_without_tps": round(med_wo, 4),
        "median_with_tps": round(med_w, 4),
    }


class _PerfEventAttr(ctypes.Structure):
    """ABI-compatible Linux struct perf_event_attr (128 bytes)."""

    _fields_ = [
        ("type", ctypes.c_uint32),
        ("size", ctypes.c_uint32),
        ("config", ctypes.c_uint64),
        ("sample_period", ctypes.c_uint64),
        ("sample_type", ctypes.c_uint64),
        ("read_format", ctypes.c_uint64),
        ("flags", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64 * 10),
    ]


@dataclass
class _PerfEventHandle:
    kind: str  # "hw", "imc_read", "imc_write", "rapl_pkg", "rapl_ram"
    name: str
    fd: int
    scale: float
    unit: str
    start_raw: int


def _parse_pmu_cpumask(raw: str) -> list[int]:
    cpus: list[int] = []
    for tok in raw.strip().split(","):
        part = tok.strip()
        if not part:
            continue
        if "-" in part:
            bounds = part.split("-", 1)
            try:
                lo, hi = int(bounds[0]), int(bounds[1])
            except ValueError:
                continue
            for cpu_id in range(lo, min(hi, lo + 255) + 1):
                cpus.append(cpu_id)
        else:
            try:
                cpus.append(int(part))
            except ValueError:
                continue
    return cpus or [0]


def _parse_pmu_format_bits(pmu_dir: Path) -> dict[str, tuple[int, int]]:
    fmt_dir = pmu_dir / "format"
    mapping: dict[str, tuple[int, int]] = {}
    if not fmt_dir.is_dir():
        return {"event": (0, 7)}
    for item in sorted(fmt_dir.iterdir()):
        try:
            txt = item.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if not txt.startswith("config:"):
            continue
        spec = txt.split(":", 1)[1].strip()
        if "-" in spec:
            lo_s, hi_s = spec.split("-", 1)
            try:
                mapping[item.name] = (int(lo_s), int(hi_s))
            except ValueError:
                continue
        else:
            try:
                bit = int(spec)
                mapping[item.name] = (bit, bit)
            except ValueError:
                continue
    return mapping or {"event": (0, 7)}


def _parse_pmu_event_config(pmu_dir: Path, event_name: str) -> tuple[int, float, str] | None:
    evt_path = pmu_dir / "events" / event_name
    if not evt_path.is_file():
        return None
    try:
        raw_evt = evt_path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    fmt = _parse_pmu_format_bits(pmu_dir)
    config = 0
    for term in raw_evt.split(","):
        t = term.strip()
        if "=" not in t:
            continue
        k, v = t.split("=", 1)
        try:
            val = int(v.strip(), 0)
        except ValueError:
            continue
        lo, hi = fmt.get(k.strip(), (0, 7))
        width = max(1, hi - lo + 1)
        mask = (1 << width) - 1
        config |= (val & mask) << lo

    scale = 1.0
    scale_path = pmu_dir / "events" / f"{event_name}.scale"
    if scale_path.is_file():
        try:
            parsed_scale = float(scale_path.read_text(encoding="utf-8", errors="replace").strip())
            if math.isfinite(parsed_scale) and parsed_scale > 0.0:
                scale = parsed_scale
        except (OSError, ValueError):
            scale = 1.0

    unit = ""
    unit_path = pmu_dir / "events" / f"{event_name}.unit"
    if unit_path.is_file():
        try:
            unit = unit_path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            unit = ""
    return config, scale, unit


def _bytes_multiplier_for_unit(unit: str) -> float:
    u = unit.strip().lower()
    if u == "mib":
        return 1024.0 * 1024.0
    if u == "kib":
        return 1024.0
    if u == "gib":
        return 1024.0 * 1024.0 * 1024.0
    if u == "mb":
        return 1_000_000.0
    if u == "kb":
        return 1_000.0
    if u == "gb":
        return 1_000_000_000.0
    return 1.0


def _joules_multiplier_for_unit(unit: str) -> float:
    u = unit.strip().lower()
    if u == "mj":
        return 1e-3
    if u == "uj":
        return 1e-6
    if u == "nj":
        return 1e-9
    return 1.0


class PerfEventOpenCollector:
    """Zero-sudo ctypes perf_event_open(2) collector for HW IPC, uncore IMC, and RAPL power PMUs."""

    def __init__(
        self,
        *,
        pid: int | None = 0,
        include_hw: bool = True,
        include_uncore_imc: bool = True,
        include_power_pmu: bool = True,
        sys_pmu_root: str | Path = "/sys/bus/event_source/devices",
        syscall_fn: Callable[..., int] | None = None,
        read_fd_fn: Callable[[int, int], bytes] | None = None,
        close_fd_fn: Callable[[int], None] | None = None,
        monotonic_fn: Callable[[], float] | None = None,
        online_cpus: Sequence[int] | None = None,
    ) -> None:
        self.pid = 0 if pid is None else int(pid)
        self.include_hw = bool(include_hw)
        self.include_uncore_imc = bool(include_uncore_imc)
        self.include_power_pmu = bool(include_power_pmu)
        self.sys_pmu_root = Path(sys_pmu_root)
        self._custom_io = syscall_fn is not None
        self._syscall_fn = syscall_fn
        self._read_fd = read_fd_fn or os.read
        self._close_fd = close_fd_fn or os.close
        self._monotonic = monotonic_fn or time.monotonic
        self._online_cpus = [int(c) for c in online_cpus] if online_cpus is not None else None
        self._handles: list[_PerfEventHandle] = []
        self._start_ts: float | None = None
        self.hw_available = False
        self.imc_available = False
        self.rapl_available = False
        self.opened_fd_count = 0
        self.closed_fd_count = 0

    @property
    def active_fd_count(self) -> int:
        return len(self._handles)

    def __enter__(self) -> PerfEventOpenCollector:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        _ = (exc_type, exc, tb)
        self.close()

    def _platform_supported(self) -> bool:
        if self._custom_io:
            return True
        if sys.platform != "linux":
            return False
        return platform.machine().lower() in ("x86_64", "amd64")

    def _get_syscall(self) -> Callable[..., int] | None:
        if self._syscall_fn is not None:
            return self._syscall_fn
        if not self._platform_supported():
            return None
        try:
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            sc = libc.syscall
            sc.restype = ctypes.c_long
            return sc
        except OSError:
            return None

    def _open_perf_fd(
        self,
        *,
        pmu_type: int,
        config: int,
        pid: int,
        cpu: int,
        flags_bits: int,
    ) -> int | None:
        sc = self._get_syscall()
        if sc is None:
            return None
        attr = _PerfEventAttr()
        attr.type = int(pmu_type)
        attr.size = ctypes.sizeof(_PerfEventAttr)
        attr.config = int(config)
        attr.flags = int(flags_bits)
        try:
            fd = int(
                sc(
                    ctypes.c_long(_SYS_PERF_EVENT_OPEN_X86_64),
                    ctypes.byref(attr),
                    ctypes.c_int(int(pid)),
                    ctypes.c_int(int(cpu)),
                    ctypes.c_int(-1),
                    ctypes.c_ulong(_PERF_FLAG_FD_CLOEXEC),
                )
            )
        except (OSError, TypeError, ValueError, ctypes.ArgumentError):
            return None
        if fd < 0:
            return None
        self.opened_fd_count += 1
        return fd

    def _safe_close_fd(self, fd: int) -> None:
        try:
            self._close_fd(fd)
        except OSError:
            pass
        finally:
            self.closed_fd_count += 1

    def _read_u64(self, fd: int) -> int | None:
        try:
            raw = self._read_fd(fd, 8)
            if len(raw) != 8:
                return None
            return int(struct.unpack("Q", raw)[0])
        except (OSError, struct.error, ValueError):
            return None

    def _resolve_online_cpus(self) -> list[int]:
        if self._online_cpus is not None:
            return self._online_cpus or [0]
        online_p = Path("/sys/devices/system/cpu/online")
        if online_p.is_file():
            try:
                return _parse_pmu_cpumask(online_p.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                pass
        cnt = max(1, min(256, int(os.cpu_count() or 1)))
        return list(range(cnt))

    def _open_pmu_event(self, pmu_dir: Path, event_names: Sequence[str], kind: str, name: str) -> bool:
        type_path = pmu_dir / "type"
        if not type_path.is_file():
            return False
        try:
            pmu_type = int(type_path.read_text(encoding="utf-8", errors="replace").strip())
        except (OSError, ValueError):
            return False

        parsed = None
        for ename in event_names:
            parsed = _parse_pmu_event_config(pmu_dir, ename)
            if parsed is not None:
                break
        if parsed is None:
            return False
        config, scale, unit = parsed

        cpumask_path = pmu_dir / "cpumask"
        cpus = [0]
        if cpumask_path.is_file():
            try:
                cpus = _parse_pmu_cpumask(cpumask_path.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                cpus = [0]

        opened_any = False
        for cpu in cpus:
            fd = self._open_perf_fd(pmu_type=pmu_type, config=config, pid=-1, cpu=cpu, flags_bits=0)
            if fd is None:
                continue
            val = self._read_u64(fd)
            if val is None:
                self._safe_close_fd(fd)
                continue
            self._handles.append(
                _PerfEventHandle(kind=kind, name=name, fd=fd, scale=scale, unit=unit, start_raw=val)
            )
            opened_any = True
        return opened_any

    def open_system_pmus(self) -> bool:
        """Open system-wide uncore_imc and RAPL power PMU counters."""
        if not self._platform_supported() or not self.sys_pmu_root.is_dir():
            return False
        if self._start_ts is None:
            self._start_ts = self._monotonic()

        if self.include_uncore_imc:
            imc_dirs: list[Path] = []
            single_imc = self.sys_pmu_root / "uncore_imc"
            if single_imc.is_dir():
                imc_dirs.append(single_imc)
            else:
                imc_dirs.extend(p for p in sorted(self.sys_pmu_root.glob("uncore_imc_*")) if p.is_dir())
            for imc_dir in imc_dirs:
                r_ok = self._open_pmu_event(imc_dir, ("data_reads", "cas_count_read"), "imc_read", "data_reads")
                w_ok = self._open_pmu_event(imc_dir, ("data_writes", "cas_count_write"), "imc_write", "data_writes")
                self.imc_available = self.imc_available or r_ok or w_ok

        if self.include_power_pmu:
            rapl_dir = self.sys_pmu_root / "power"
            if rapl_dir.is_dir():
                pkg_ok = self._open_pmu_event(rapl_dir, ("energy-pkg",), "rapl_pkg", "energy-pkg")
                ram_ok = self._open_pmu_event(rapl_dir, ("energy-ram",), "rapl_ram", "energy-ram")
                self.rapl_available = self.rapl_available or pkg_ok or ram_ok
            core_pwr_dir = self.sys_pmu_root / "power_core"
            if core_pwr_dir.is_dir():
                core_ok = self._open_pmu_event(core_pwr_dir, ("energy-core",), "rapl_core", "energy-core")
                self.rapl_available = self.rapl_available or core_ok

        return self.imc_available or self.rapl_available

    def attach_pid(self, pid: int | None = None) -> bool:
        """Open generic PERF_TYPE_HARDWARE counters for pid (or -1 for system-wide)."""
        if not self.include_hw or not self._platform_supported():
            return False
        if self._start_ts is None:
            self._start_ts = self._monotonic()

        target_pid = self.pid if pid is None else int(pid)
        if target_pid >= 0:
            cpus = [-1]
            # inherit (bit 1) for child processes + exclude_kernel (bit 5) + exclude_hv (bit 6)
            flags = ((1 << 1) if target_pid > 0 else 0) | (1 << 5) | (1 << 6)
        else:
            cpus = self._resolve_online_cpus()
            flags = (1 << 5) | (1 << 6)

        opened_any = False
        for cfg, cname in _PERF_HW_EVENTS:
            for cpu in cpus:
                fd = self._open_perf_fd(
                    pmu_type=_PERF_TYPE_HARDWARE,
                    config=cfg,
                    pid=target_pid,
                    cpu=cpu,
                    flags_bits=flags,
                )
                if fd is None:
                    continue
                val = self._read_u64(fd)
                if val is None:
                    self._safe_close_fd(fd)
                    continue
                self._handles.append(
                    _PerfEventHandle(kind="hw", name=cname, fd=fd, scale=1.0, unit="", start_raw=val)
                )
                opened_any = True
        self.hw_available = self.hw_available or opened_any
        return opened_any

    def open(self, pid: int | None = None) -> bool:
        """Open configured HW, uncore_imc, and power PMU counters without sudo."""
        self.close()
        if pid is not None:
            self.pid = int(pid)
        self._start_ts = self._monotonic()
        pmu_ok = self.open_system_pmus()
        hw_ok = self.attach_pid(self.pid) if self.include_hw else False
        return bool(pmu_ok or hw_ok)

    def read_summary(self, wall_s: float | None = None) -> dict[str, Any]:
        """Read deltas from opened counters and return IPC, miss rates, DDR4 GB/s, and RAPL Watts."""
        now_ts = self._monotonic()
        dt_s = (
            float(wall_s)
            if (wall_s is not None and math.isfinite(float(wall_s)) and float(wall_s) > 0.0)
            else max(1e-6, (now_ts - self._start_ts) if self._start_ts is not None else 1e-6)
        )

        counters: dict[str, float] = {}
        imc_read_bytes = 0.0
        imc_write_bytes = 0.0
        saw_imc_read = False
        saw_imc_write = False
        rapl_pkg_j = 0.0
        rapl_ram_j = 0.0
        rapl_core_j = 0.0
        saw_pkg = False
        saw_ram = False
        saw_core = False

        for h in self._handles:
            cur = self._read_u64(h.fd)
            if cur is None:
                continue
            delta = max(0, cur - h.start_raw)
            if h.kind == "hw":
                counters[h.name] = counters.get(h.name, 0.0) + float(delta)
            elif h.kind == "imc_read":
                imc_read_bytes += float(delta) * h.scale * _bytes_multiplier_for_unit(h.unit)
                saw_imc_read = True
            elif h.kind == "imc_write":
                imc_write_bytes += float(delta) * h.scale * _bytes_multiplier_for_unit(h.unit)
                saw_imc_write = True
            elif h.kind == "rapl_pkg":
                rapl_pkg_j += float(delta) * h.scale * _joules_multiplier_for_unit(h.unit)
                saw_pkg = True
            elif h.kind == "rapl_ram":
                rapl_ram_j += float(delta) * h.scale * _joules_multiplier_for_unit(h.unit)
                saw_ram = True
            elif h.kind == "rapl_core":
                rapl_core_j += float(delta) * h.scale * _joules_multiplier_for_unit(h.unit)
                saw_core = True

        cycles = counters.get("cycles:u")
        insns = counters.get("instructions:u")
        cref = counters.get("cache-references:u")
        cmiss = counters.get("cache-misses:u")
        br = counters.get("branches:u")
        bmiss = counters.get("branch-misses:u")

        ipc = round(insns / cycles, 3) if (cycles and cycles > 0 and insns is not None) else None
        cmiss_pct = round((cmiss / cref) * 100.0, 2) if (cref and cref > 0 and cmiss is not None) else None
        bmiss_pct = round((bmiss / br) * 100.0, 2) if (br and br > 0 and bmiss is not None) else None

        ddr4_r = round((imc_read_bytes / 1e9) / dt_s, 3) if saw_imc_read else None
        ddr4_w = round((imc_write_bytes / 1e9) / dt_s, 3) if saw_imc_write else None
        ddr4_tot = (
            round(((imc_read_bytes + imc_write_bytes) / 1e9) / dt_s, 3)
            if (saw_imc_read or saw_imc_write)
            else None
        )
        pkg_w = round(rapl_pkg_j / dt_s, 2) if saw_pkg else None
        ram_w = round(rapl_ram_j / dt_s, 2) if saw_ram else None
        core_w = round(rapl_core_j / dt_s, 2) if saw_core else None

        return {
            "available": bool(self._handles),
            "hw_available": self.hw_available,
            "imc_available": self.imc_available,
            "rapl_available": self.rapl_available,
            "wall_s": round(dt_s, 6),
            "counters": counters,
            "ipc": ipc,
            "cache_miss_rate_pct": cmiss_pct,
            "branch_miss_rate_pct": bmiss_pct,
            "ddr4_read_gbps": ddr4_r,
            "ddr4_write_gbps": ddr4_w,
            "ddr4_total_gbps": ddr4_tot,
            "rapl_avg_watts": pkg_w,
            "rapl_dram_watts": ram_w,
            "rapl_core_watts": core_w,
            "pkg_w": pkg_w,
            "ram_w": ram_w,
            "core_w": core_w,
        }

    def close(self) -> None:
        for h in self._handles:
            self._safe_close_fd(h.fd)
        self._handles.clear()
        self._start_ts = None
        self.hw_available = False
        self.imc_available = False
        self.rapl_available = False


def _read_proc_memavailable_gib(meminfo_path: str | Path = "/proc/meminfo") -> float | None:
    """Read MemAvailable in GiB from /proc/meminfo without elevated privileges."""
    p = Path(meminfo_path)
    try:
        text = p.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return round(int(parts[1]) / (1024.0 * 1024.0), 3)
    return None


def run_perf_gate(
    command: list[str],
    *,
    prefer_perf: bool = True,
    sample_interval_s: float = DEFAULT_VRAM_POLL_INTERVAL_MS / 1000.0,
    timeout_s: float | None = None,
    vmstat_path: str | Path = "/proc/vmstat",
    rapl_dir: str | Path = "/sys/class/powercap/intel-rapl:0",
    model_gib: float | None = None,
    cache_ram_gib: float = 0.0,
    avail_ram_gib: float | None = None,
    check_quiescence: bool = False,
    max_other_cpu_pct: float = 10.0,
    max_gpu_util_pct: float = 5.0,
    quiescence_wait_s: float = 0.0,
    quiescence_sample_s: float = 0.25,
    use_perf_event_open: bool | None = None,
    sys_pmu_root: str | Path = "/sys/bus/event_source/devices",
    peo_collector: PerfEventOpenCollector | None = None,
) -> PerfGateReport:
    """Execute command under perf stat / perf_event_open or rusage + vmstat/RAPL/clock/majflt sampling."""
    if use_perf_event_open is True:
        use_perf = False
        enable_peo = True
    elif use_perf_event_open is False:
        use_perf = bool(prefer_perf and shutil.which("perf"))
        enable_peo = False
    else:
        use_perf = bool(prefer_perf and shutil.which("perf"))
        enable_peo = bool(prefer_perf and not use_perf)

    backend = "perf_stat" if use_perf else "rusage_fallback"
    poll_s = max(0.01, float(sample_interval_s))
    poll_ms = max(1, int(round(poll_s * 1000.0)))
    observer_safe = bool(poll_ms >= MIN_SAFE_VRAM_POLL_INTERVAL_MS)

    quiescence_dict: dict[str, Any] | None = None
    if check_quiescence:
        q_rep = (
            wait_for_host_quiescence(
                max_other_cpu_pct=max_other_cpu_pct,
                max_gpu_util_pct=max_gpu_util_pct,
                max_wait_s=quiescence_wait_s,
                sample_s=quiescence_sample_s,
            )
            if quiescence_wait_s > 0.0
            else check_host_quiescence(
                sample_s=quiescence_sample_s,
                max_other_cpu_pct=max_other_cpu_pct,
                max_gpu_util_pct=max_gpu_util_pct,
            )
        )
        quiescence_dict = asdict(q_rep)

    pc_headroom: dict[str, Any] | None = None
    if model_gib is not None:
        eff_avail = avail_ram_gib if avail_ram_gib is not None else _read_proc_memavailable_gib()
        if eff_avail is not None:
            pc_headroom = check_page_cache_headroom(
                model_gib=float(model_gib),
                cache_ram_gib=float(cache_ram_gib),
                avail_ram_gib=float(eff_avail),
            )

    run_cmd = (
        ["perf", "stat", "-x", ",", "-e", ",".join(DEFAULT_PERF_EVENTS), "--", *command]
        if use_perf
        else list(command)
    )

    vmstat_before = read_proc_vmstat(vmstat_path)
    rapl_before = read_rapl_snapshot(rapl_dir)

    t0 = time.perf_counter()
    timed_samples: list[tuple[float, dict[str, Any]]] = [(0.0, sample_telemetry())]
    proc_majflt_samples: list[int] = []
    stop_evt = threading.Event()
    child_pid_box: list[int | None] = [None]

    def _poll() -> None:
        while not stop_evt.wait(poll_s):
            timed_samples.append((time.perf_counter() - t0, sample_telemetry()))
            cpid = child_pid_box[0]
            if cpid is not None:
                mf = read_proc_majflt(cpid)
                if mf is not None:
                    proc_majflt_samples.append(mf)

    peo: PerfEventOpenCollector | None = None
    pmu_summary: dict[str, Any] | None = None
    if enable_peo:
        peo = (
            peo_collector
            if peo_collector is not None
            else PerfEventOpenCollector(sys_pmu_root=sys_pmu_root)
        )

    t_poller = threading.Thread(target=_poll, daemon=True)
    ru_before = resource.getrusage(resource.RUSAGE_CHILDREN) if resource is not None else None
    stderr_txt = ""
    try:
        if peo is not None:
            peo.open_system_pmus()
        t_run_start = time.perf_counter()
        proc = subprocess.Popen(
            run_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        child_pid_box[0] = proc.pid
        if peo is not None:
            peo.attach_pid(proc.pid)
        t_poller.start()
        try:
            _, stderr_txt = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise
        wall_s = time.perf_counter() - t_run_start
        if peo is not None:
            pmu_summary = peo.read_summary(wall_s=wall_s)
    finally:
        stop_evt.set()
        if t_poller.is_alive():
            t_poller.join(timeout=1.0)
        if peo is not None:
            peo.close()

    ru_after = resource.getrusage(resource.RUSAGE_CHILDREN) if resource is not None else None
    timed_samples.append((time.perf_counter() - t0, sample_telemetry()))

    vmstat_after = read_proc_vmstat(vmstat_path)
    rapl_after = read_rapl_snapshot(rapl_dir)
    vmstat_delta = diff_vmstat(vmstat_before, vmstat_after)
    rapl_avg_w = compute_rapl_watts(rapl_before, rapl_after, wall_s)
    pl1_limit_w = rapl_after.get("pl1_limit_w") or rapl_before.get("pl1_limit_w")
    pl2_limit_w = rapl_after.get("pl2_limit_w") or rapl_before.get("pl2_limit_w")

    if ru_before is not None and ru_after is not None:
        user_s: float | None = max(0.0, ru_after.ru_utime - ru_before.ru_utime)
        sys_s: float | None = max(0.0, ru_after.ru_stime - ru_before.ru_stime)
        peak_rss_mib: float | None = round(ru_after.ru_maxrss / 1024.0, 2)
        vol_cs: int | None = max(0, int(ru_after.ru_nvcsw - ru_before.ru_nvcsw))
        invol_cs: int | None = max(0, int(ru_after.ru_nivcsw - ru_before.ru_nivcsw))
        ru_majflt_delta = max(0, int(ru_after.ru_majflt - ru_before.ru_majflt))
    else:
        user_s = None
        sys_s = None
        peak_rss_mib = None
        vol_cs = None
        invol_cs = None
        ru_majflt_delta = 0
    proc_majflt_last = proc_majflt_samples[-1] if proc_majflt_samples else None
    child_majflt_delta = max(ru_majflt_delta, proc_majflt_last or 0)

    rapl_status_val = str(rapl_after.get("status", "unavailable"))
    counters = parse_perf_stat_csv(stderr_txt or "") if use_perf else {}
    ddr4_read_gbps: float | None = None
    ddr4_write_gbps: float | None = None
    ddr4_total_gbps: float | None = None
    rapl_dram_watts: float | None = None
    if pmu_summary and pmu_summary.get("available"):
        backend = "perf_event_open"
        counters = {
            str(k): float(v)
            for k, v in (pmu_summary.get("counters") or {}).items()
            if isinstance(v, (int, float)) and math.isfinite(float(v))
        }
        ddr4_read_gbps = _to_finite_float(pmu_summary.get("ddr4_read_gbps"))
        ddr4_write_gbps = _to_finite_float(pmu_summary.get("ddr4_write_gbps"))
        ddr4_total_gbps = _to_finite_float(pmu_summary.get("ddr4_total_gbps"))
        rapl_dram_watts = _to_finite_float(pmu_summary.get("rapl_dram_watts"))
        pmu_pkg_w = _to_finite_float(pmu_summary.get("rapl_avg_watts"))
        if rapl_avg_w is None and pmu_pkg_w is not None:
            rapl_avg_w = pmu_pkg_w
            rapl_status_val = "perf_event_open"

    samples = [s for _, s in timed_samples]
    freq_series = [
        (ts, float(s["cpu_freq_avg_mhz"]))
        for ts, s in timed_samples
        if s.get("cpu_freq_avg_mhz") is not None
    ]
    cpu_freqs = [f for _, f in freq_series]
    gpu_clks = [s["gpu_clock_sm_mhz"] for s in samples if s.get("gpu_clock_sm_mhz") is not None]
    cpu_temps = [s["cpu_temp_c"] for s in samples if s.get("cpu_temp_c") is not None]
    gpu_temps = [s["gpu_temp_c"] for s in samples if s.get("gpu_temp_c") is not None]
    gpu_vrams = [float(s["gpu_vram_used_mib"]) for s in samples if s.get("gpu_vram_used_mib") is not None]

    cpu_min = min(cpu_freqs) if cpu_freqs else None
    cpu_max = max(cpu_freqs) if cpu_freqs else None
    gpu_min = min(gpu_clks) if gpu_clks else None
    gpu_max = max(gpu_clks) if gpu_clks else None
    peak_vram = round(max(gpu_vrams), 2) if gpu_vrams else None

    pl_phase = classify_pl1_pl2_phase(
        freq_series,
        pl1_limit_w=pl1_limit_w,
        rapl_avg_watts=rapl_avg_w,
        pl1_tau_s=read_rapl_time_window_s(),
    )

    ipc, cmiss_pct, bmiss_pct, diags = diagnose_counters(
        counters,
        wall_s,
        invol_cs,
        cpu_min,
        cpu_max,
        gpu_min,
        gpu_max,
        vmstat_delta=vmstat_delta,
        rapl_avg_watts=rapl_avg_w,
        rapl_pl1_limit_w=pl1_limit_w,
        pl1_retention_ratio=pl_phase["pl1_retention_ratio"],
        child_majflt_delta=child_majflt_delta,
        vram_poll_interval_ms=poll_ms,
        page_cache_headroom=pc_headroom,
    )
    if quiescence_dict is not None and not quiescence_dict.get("quiescent", True):
        diags.append(
            f"VOID_NOISE: host not quiescent (reason={quiescence_dict.get('reason')}, "
            f"other_cpu_busy_pct={quiescence_dict.get('other_cpu_busy_pct')}, "
            f"gpu_util_pct={quiescence_dict.get('gpu_util_pct')})."
        )

    return PerfGateReport(
        command=list(command),
        backend=backend,
        returncode=int(proc.returncode if proc.returncode is not None else -1),
        wall_time_s=round(wall_s, 4),
        user_time_s=round(user_s, 4) if user_s is not None else None,
        sys_time_s=round(sys_s, 4) if sys_s is not None else None,
        peak_rss_mib=peak_rss_mib,
        voluntary_ctx_sw=vol_cs,
        involuntary_ctx_sw=invol_cs,
        counters=counters,
        ipc=ipc,
        cache_miss_rate_pct=cmiss_pct,
        branch_miss_rate_pct=bmiss_pct,
        cpu_freq_start_mhz=cpu_freqs[0] if cpu_freqs else None,
        cpu_freq_min_mhz=cpu_min,
        cpu_freq_max_mhz=cpu_max,
        gpu_clock_min_mhz=gpu_min,
        gpu_clock_max_mhz=gpu_max,
        max_gpu_temp_c=max(gpu_temps) if gpu_temps else None,
        max_cpu_temp_c=max(cpu_temps) if cpu_temps else None,
        diagnostics=diags,
        vmstat_delta=vmstat_delta,
        rapl_status=rapl_status_val,
        rapl_avg_watts=rapl_avg_w,
        rapl_pl1_limit_w=pl1_limit_w,
        rapl_pl2_limit_w=pl2_limit_w,
        cpu_pl2_burst_mhz=pl_phase["pl2_burst_mhz"],
        cpu_pl1_sustained_mhz=pl_phase["pl1_sustained_mhz"],
        cpu_pl1_retention_ratio=pl_phase["pl1_retention_ratio"],
        cpu_power_phase=pl_phase["power_phase"],
        vram_poll_interval_ms=poll_ms,
        observer_safe_polling=observer_safe,
        peak_vram_mib=peak_vram,
        child_majflt_delta=child_majflt_delta,
        proc_majflt_last=proc_majflt_last,
        page_cache_headroom=pc_headroom,
        ddr4_read_gbps=ddr4_read_gbps,
        ddr4_write_gbps=ddr4_write_gbps,
        ddr4_total_gbps=ddr4_total_gbps,
        rapl_dram_watts=rapl_dram_watts,
        quiescence=quiescence_dict,
    )


def build_context_ladder_plan(
    preset_ctx_limit: int,
    *,
    max_gen_tokens: int = 128,
    ladder: tuple[int, ...] = DEFAULT_CONTEXT_LADDER,
    margin_tokens: int = 64,
    min_clamped_tokens: int = 2048,
    full_ladder: bool = False,
) -> list[dict[str, Any]]:
    """Build a 1k/16k/64k (or full logarithmic + 95% edge) context-scaling evaluation plan."""
    if preset_ctx_limit <= 0:
        raise ValueError("preset_ctx_limit must be positive")
    if full_ladder:
        eff_ladder = tuple(build_context_ladder(preset_ctx_limit, include_edge_95pct=True))
    else:
        eff_ladder = ladder
    usable = max(0, int(preset_ctx_limit) - int(max_gen_tokens) - int(margin_tokens))
    plan: list[dict[str, Any]] = []
    max_scheduled = 0
    clamped_once = False

    for target in sorted(int(t) for t in eff_ladder):
        if target <= usable:
            plan.append({
                "target_ctx_tokens": target,
                "effective_prompt_tokens": target,
                "clamped_from": None,
                "skipped_reason": None,
            })
            max_scheduled = max(max_scheduled, target)
        elif not clamped_once and usable >= min_clamped_tokens and usable > max_scheduled:
            plan.append({
                "target_ctx_tokens": target,
                "effective_prompt_tokens": usable,
                "clamped_from": target,
                "skipped_reason": None,
            })
            max_scheduled = usable
            clamped_once = True
        else:
            plan.append({
                "target_ctx_tokens": target,
                "effective_prompt_tokens": 0,
                "clamped_from": None,
                "skipped_reason": "exceeds_preset_ctx_limit",
            })
    return plan


def run_context_ladder(
    preset: str,
    preset_ctx_limit: int,
    eval_fn: Callable[[int], dict[str, Any]],
    *,
    max_gen_tokens: int = 128,
    ladder: tuple[int, ...] = DEFAULT_CONTEXT_LADDER,
    margin_tokens: int = 64,
    vram_cap_mib: float = 3900.0,
    vmstat_path: str | Path = "/proc/vmstat",
    full_ladder: bool = False,
) -> ContextLadderReport:
    """Evaluate a 3-point or full logarithmic context ladder with VRAM, swap, parity, and majflt gates."""
    plan = build_context_ladder_plan(
        preset_ctx_limit,
        max_gen_tokens=max_gen_tokens,
        ladder=ladder,
        margin_tokens=margin_tokens,
        full_ladder=full_ladder,
    )
    points: list[ContextLadderPoint] = []
    executed_tg: list[tuple[int, float]] = []

    for item in plan:
        if item["skipped_reason"] is not None:
            points.append(
                ContextLadderPoint(
                    target_ctx_tokens=item["target_ctx_tokens"],
                    effective_prompt_tokens=0,
                    clamped_from=item["clamped_from"],
                    skipped_reason=item["skipped_reason"],
                    passed_hard_gates=True,
                )
            )
            continue

        prompt_tokens = int(item["effective_prompt_tokens"])
        vm_before = read_proc_vmstat(vmstat_path)
        res = eval_fn(prompt_tokens) or {}
        vm_after = read_proc_vmstat(vmstat_path)

        raw_delta = res.get("vmstat_delta")
        vm_delta = (
            {str(k): int(v) for k, v in raw_delta.items()}
            if isinstance(raw_delta, dict)
            else diff_vmstat(vm_before, vm_after)
        )

        pp_tps = _to_finite_float(res.get("pp_tps"))
        tg_tps = _to_finite_float(res.get("tg_tps"))
        ms_per_eval = _to_finite_float(res.get("ms_per_eval"))
        peak_vram = _to_finite_float(res.get("peak_vram_mib"))
        vm_swap_kb = max(0, int(res.get("vm_swap_kb") or 0))
        pl1_ratio = _to_finite_float(res.get("pl1_retention_ratio"))
        majflt_d = max(0, int(res.get("majflt_delta", vm_delta.get("pgmajfault_delta", 0)) or 0))
        parity_ex = res.get("parity_exact")
        if parity_ex is not None:
            parity_ex = bool(parity_ex)

        violations: list[str] = []
        if peak_vram is not None and peak_vram >= vram_cap_mib:
            violations.append(f"VRAM_CAP_EXCEEDED: {peak_vram:.1f} >= {vram_cap_mib:.1f} MiB")
        if vm_swap_kb > 0:
            violations.append(f"PROCESS_VMSWAP_VIOLATION: vm_swap_kb={vm_swap_kb} > 0")
        pswpin = int(vm_delta.get("pswpin_delta", 0))
        pswpout = int(vm_delta.get("pswpout_delta", 0))
        if pswpin > 0 or pswpout > 0:
            violations.append(f"HOST_SWAP_ACTIVITY: pswpin={pswpin} pswpout={pswpout}")
        if parity_ex is False:
            violations.append("PARITY_MISMATCH")

        if tg_tps is not None and tg_tps > 0.0:
            executed_tg.append((prompt_tokens, tg_tps))

        points.append(
            ContextLadderPoint(
                target_ctx_tokens=int(item["target_ctx_tokens"]),
                effective_prompt_tokens=prompt_tokens,
                clamped_from=item["clamped_from"],
                skipped_reason=None,
                pp_tps=round(pp_tps, 3) if pp_tps is not None else None,
                tg_tps=round(tg_tps, 3) if tg_tps is not None else None,
                ms_per_eval=round(ms_per_eval, 3) if ms_per_eval is not None else None,
                peak_vram_mib=round(peak_vram, 2) if peak_vram is not None else None,
                vm_swap_kb=vm_swap_kb,
                vmstat_delta=vm_delta,
                pl1_retention_ratio=round(pl1_ratio, 3) if pl1_ratio is not None else None,
                passed_hard_gates=(len(violations) == 0),
                violations=violations,
                majflt_delta=majflt_d,
                parity_exact=parity_ex,
            )
        )

    decay_pct_per_16k: float | None = None
    if len(executed_tg) >= 2:
        tok_lo, tg_lo = executed_tg[0]
        tok_hi, tg_hi = executed_tg[-1]
        if tok_hi > tok_lo and tg_lo > 0.0:
            span_16k = (tok_hi - tok_lo) / 16384.0
            decay = (100.0 * (tg_lo - tg_hi) / tg_lo) / span_16k
            if math.isfinite(decay):
                decay_pct_per_16k = round(decay, 2)

    return ContextLadderReport(
        preset=preset,
        preset_ctx_limit=int(preset_ctx_limit),
        vram_cap_mib=float(vram_cap_mib),
        points=points,
        tg_decay_pct_per_16k=decay_pct_per_16k,
        all_hard_gates_passed=all(p.passed_hard_gates for p in points),
    )


def perf_report_to_dict(rep: PerfGateReport) -> dict[str, Any]:
    return _sanitize_finite(asdict(rep))


def context_ladder_to_dict(rep: ContextLadderReport) -> dict[str, Any]:
    return _sanitize_finite(asdict(rep))


# ---------------------------------------------------------------------------
# Tier-1 / Tier-2 Measurement Funnel, Context Ladder, Prefill Sweep & Page Cache
# ---------------------------------------------------------------------------


def build_context_ladder(
    ctx_size: int,
    *,
    include_edge_95pct: bool = True,
    min_edge_gap_tokens: int = 64,
) -> list[int]:
    """Generate logarithmic context ladder points capped at ctx_size plus the 95% ctx edge.

    Covers [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144].
    When include_edge_95pct=True (default), caps points at int(0.95 * ctx_size) and appends
    the 95% context edge so every prompt leaves 5% generation headroom inside ctx_size.
    """
    c = int(ctx_size)
    if c <= 0:
        raise ValueError("ctx_size must be positive")
    if include_edge_95pct:
        edge_95 = max(1, int(math.floor(0.95 * float(c))))
        pts = [p for p in FULL_CONTEXT_LADDER_POINTS if p <= edge_95]
        if not pts or (edge_95 - pts[-1]) >= max(1, int(min_edge_gap_tokens)):
            if edge_95 not in pts:
                pts.append(edge_95)
        return pts
    return [p for p in FULL_CONTEXT_LADDER_POINTS if p <= c]


def build_prefill_sweep(
    max_prompt_tokens: int | None = None,
    *,
    sweep: Sequence[int] = DEFAULT_PREFILL_SWEEP,
) -> list[int]:
    """Build standard prefill batch/length sweep [64, 128, 512, 2048, 8192], optionally capped."""
    pts = sorted({int(x) for x in sweep if int(x) > 0})
    if max_prompt_tokens is not None:
        cap = int(max_prompt_tokens)
        if cap <= 0:
            raise ValueError("max_prompt_tokens must be positive")
        pts = [p for p in pts if p <= cap]
        if not pts:
            pts = [cap]
    return pts


def read_proc_majflt(
    pid: int | None = None,
    *,
    stat_path: str | Path | None = None,
) -> int | None:
    """Read per-process cumulative major page faults (field 12, majflt) from /proc/<pid>/stat.

    Handles spaces and parentheses inside the comm field safely by splitting after the final ')'.
    Returns None cleanly if the process exited or /proc is unavailable.
    """
    if stat_path is not None:
        p = Path(stat_path)
    else:
        target_pid = os.getpid() if pid is None else int(pid)
        if target_pid <= 0:
            return None
        p = Path(f"/proc/{target_pid}/stat")
    try:
        raw = p.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    rparen = raw.rfind(")")
    if rparen < 0:
        return None
    fields = raw[rparen + 1 :].strip().split()
    # Field 3 (state) is fields[0]; Field 12 (majflt) is fields[9] per Linux proc(5).
    if len(fields) <= 9:
        return None
    try:
        val = int(fields[9])
    except ValueError:
        return None
    return max(0, val)


def check_page_cache_headroom(
    model_gib: float,
    cache_ram_gib: float,
    avail_ram_gib: float,
    *,
    os_overhead_gib: float = 1.0,
    safe_margin_gib: float = 2.0,
) -> dict[str, Any]:
    """Assess host page-cache residency headroom for mmap model weights + prompt cache RAM.

    Flags THRASH_RISK whenever model_gib + cache_ram_gib + os_overhead_gib > avail_ram_gib
    so cold mmap page eviction / majflt stalls are caught before running A/B benchmarks.
    """
    m = max(0.0, float(model_gib))
    c = max(0.0, float(cache_ram_gib))
    a = max(0.0, float(avail_ram_gib))
    ov = max(0.0, float(os_overhead_gib))
    margin = max(0.0, float(safe_margin_gib))

    required = m + c + ov
    headroom = a - required
    deficit = max(0.0, -headroom)
    res_frac = 1.0 if m <= 1e-9 else max(0.0, min(1.0, (a - c - ov) / m))

    if headroom < 0.0:
        status = "THRASH_RISK"
    elif headroom < margin:
        status = "TIGHT"
    else:
        status = "OK"

    rec_cache = max(0.0, min(c, a - m - ov - margin))
    return {
        "model_gib": round(m, 3),
        "cache_ram_gib": round(c, 3),
        "avail_ram_gib": round(a, 3),
        "os_overhead_gib": round(ov, 3),
        "required_gib": round(required, 3),
        "headroom_gib": round(headroom, 3),
        "deficit_gib": round(deficit, 3),
        "estimated_resident_fraction": round(res_frac, 4),
        "status": status,
        "thrash_risk": bool(status == "THRASH_RISK"),
        "recommended_cache_ram_gib": round(rec_cache, 2),
    }


def build_measurement_funnel_config(
    tier: str = "tier1",
    *,
    ctx_size: int = 32768,
    n_pairs: int | None = None,
    warmup_tokens: int = MIN_WARMUP_TOKENS_T2_FLOOR,
    vram_poll_interval_ms: int = DEFAULT_VRAM_POLL_INTERVAL_MS,
    temp_vendor_probe: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build standardized Tier-1 (fast A/B gate) or Tier-2 (deep scaling) funnel configuration."""
    t_norm = str(tier).strip().lower()
    if t_norm in ("tier1", "tier_1", "1", "fast", "gate"):
        tier_key = "tier1_fast_gate"
        default_pairs = 4
        ctx_pts = [p for p in (512, 4096) if p <= max(1, int(0.95 * ctx_size))] or [max(1, int(0.95 * ctx_size))]
        prefill_pts = build_prefill_sweep(max_prompt_tokens=min(512, max(64, int(0.95 * ctx_size))))
        default_vendor_probe = {
            "enabled": True,
            "pairs": 2,
            "schedule": build_balanced_ab_schedule(2)["schedule_str"],
            "temperature": 0.1,
            "top_k": 50,
            "seed": 42,
            "preserve_gguf_repeat_penalty": True,
            "purpose": "Exercise non-greedy vendor temp>0 & penalty/softmax hot paths",
        }
    elif t_norm in ("tier2", "tier_2", "2", "deep", "characterization"):
        tier_key = "tier2_deep_characterization"
        default_pairs = 4
        ctx_pts = build_context_ladder(ctx_size, include_edge_95pct=True)
        prefill_pts = build_prefill_sweep(max_prompt_tokens=max(64, int(0.95 * ctx_size)))
        default_vendor_probe = {
            "enabled": True,
            "pairs": 4,
            "schedule": build_balanced_ab_schedule(4)["schedule_str"],
            "temperature": 0.7,
            "top_k": 40,
            "seed": 42,
            "preserve_gguf_repeat_penalty": True,
            "purpose": "Full non-greedy vendor sampling + long-context KV + majflt characterization",
        }
    else:
        raise ValueError(f"Unsupported funnel tier: {tier!r} (expected 'tier1' or 'tier2')")

    pairs_eff = int(default_pairs if n_pairs is None else n_pairs)
    sched = build_balanced_ab_schedule(pairs_eff)
    req_warmup = int(warmup_tokens)
    eff_warmup = max(MIN_WARMUP_TOKENS_T2_FLOOR, req_warmup)
    poll_ms = int(vram_poll_interval_ms)
    if poll_ms <= 0:
        raise ValueError("vram_poll_interval_ms must be positive")

    vp = dict(default_vendor_probe)
    if temp_vendor_probe:
        vp.update(temp_vendor_probe)

    return {
        "tier": tier_key,
        "ctx_size": int(ctx_size),
        "ab_schedule": sched,
        "context_ladder": ctx_pts,
        "prefill_sweep": prefill_pts,
        "warmup_tokens": eff_warmup,
        "warmup_t2_floor_tokens": MIN_WARMUP_TOKENS_T2_FLOOR,
        "warmup_clamped_to_t2_floor": bool(req_warmup < MIN_WARMUP_TOKENS_T2_FLOOR),
        "vram_poll_interval_ms": poll_ms,
        "observer_safe_polling": bool(poll_ms >= MIN_SAFE_VRAM_POLL_INTERVAL_MS),
        "collect_proc_majflt": True,
        "check_page_cache_headroom": True,
        "temp_vendor_probe": vp,
    }


def calibrate_gtimer_3point(
    t_full_us: float,
    t_stride4_us: float,
    t_endpoints_us: float,
    *,
    n_ops: int,
    same_process: bool = True,
    nvml_active: Mapping[str, Any] | None = None,
    min_op_ticks: float | None = None,
    timer_tick_us: float = 1.024,
) -> dict[str, Any]:
    """Empirical 3-point in-graph %%globaltimer stamp-bias calibrator (Fable 5.2 Law).

    Solves `t_total(S) = T_true + stamp_bias_us * S` across `S = (2*n_ops, 2*ceil(n_ops/4), 2)`
    measured in the SAME process to prevent cross-process P2/boost-clock bias.
    """
    void_reasons: list[str] = []
    if not same_process:
        void_reasons.append("CROSS_PROCESS_VOID: 3-point timer calibration must run in the same process")
    if isinstance(nvml_active, Mapping):
        if nvml_active.get("active_load_verified") is False:
            void_reasons.append("CONFOUNDED_VOID: active-load NVML telemetry missing or idle-only (P8)")
        if int(nvml_active.get("throttled_sample_count") or 0) > 0:
            void_reasons.append("CONFOUNDED_VOID: GPU clock throttling detected during calibration")

    n_ops_i = max(1, int(n_ops))
    s_full = float(2 * n_ops_i)
    s_str4 = float(2 * max(1, math.ceil(n_ops_i / 4.0)))
    s_end = 2.0
    xs = (s_full, s_str4, s_end)
    ys = (float(t_full_us), float(t_stride4_us), float(t_endpoints_us))
    x_bar = sum(xs) / 3.0
    y_bar = sum(ys) / 3.0
    denom = sum((x - x_bar) ** 2 for x in xs)
    slope = sum((x - x_bar) * (y - y_bar) for x, y in zip(xs, ys)) / denom if denom > 1e-12 else 0.0
    intercept = y_bar - slope * x_bar
    preds = [intercept + slope * x for x in xs]
    ss_res = sum((y - p) ** 2 for y, p in zip(ys, preds))
    ss_tot = sum((y - y_bar) ** 2 for y in ys)
    r2 = (1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 1.0

    timer_floor_dominated = bool(min_op_ticks is not None and float(min_op_ticks) <= 4.0)
    return {
        "void": bool(void_reasons),
        "void_reasons": void_reasons,
        "same_process": bool(same_process),
        "n_ops": n_ops_i,
        "stamp_counts": [int(s_full), int(s_str4), int(s_end)],
        "measured_us": [round(y, 3) for y in ys],
        "stamp_bias_us": round(slope, 4),
        "estimated_true_graph_us": round(max(0.0, intercept), 3),
        "ols_r2": round(r2, 5),
        "timer_tick_us": round(float(timer_tick_us), 4),
        "timer_floor_dominated": timer_floor_dominated,
        "warnings": (
            [f"TIMER_FLOOR_DOMINATED: min_op_ticks={min_op_ticks} <= 4 ({4.0 * timer_tick_us:.2f} us floor)"]
            if timer_floor_dominated
            else []
        ),
    }


def build_runpod_ncu_nsys_plan(
    binary_path: str,
    model_path: str,
    *,
    gguf_sha256: str | None = None,
    output_dir: str = "/tmp/rooflab_ncu_out",
    ctx_len: int = 512,
    n_gen: int = 8,
) -> dict[str, Any]:
    """Generate official-manual-compliant `nsys` & `ncu` CUDA-Graph hardware-counter profiling commands.

    Enforces NVIDIA Nsight Compute Kernel Profiling Guide rules:
    - `--clock-control none` (avoids silent base-clock clamp vs boost wall-clock runs)
    - Dual NCU modes:
      1. Warm full-graph mode (`--graph-profiling graph --replay-mode kernel --cache-control none`)
         preserves real inter-kernel L2 cache locality across CUDA Graph nodes (NVIDIA Nsight Compute
         requires kernel replay for graph-based profiling; application replay aborts with an error).
      2. Cold per-node mode (`--graph-profiling node --cache-control all`)
         isolates per-kernel sector amplification, SMEM bank conflicts, and warp stall taxonomy.
    """
    metrics = [
        "dram__bytes_read.sum",
        "dram__bytes_write.sum",
        "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
        "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
        "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
        "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
        "lts__t_sectors_op_read.sum",
        "lts__gcomp_input_sectors.sum",
        "sm__warps_active.avg.pct_of_peak_sustained_active",
        "smsp__pcsamp_warps_issue_stalled_long_scoreboard",
        "smsp__pcsamp_warps_issue_stalled_short_scoreboard",
        "smsp__pcsamp_warps_issue_stalled_barrier",
        "smsp__pcsamp_warps_issue_stalled_lg_throttle",
        "smsp__pcsamp_warps_issue_stalled_mio_throttle",
        "smsp__pcsamp_warps_issue_stalled_no_instruction",
        "smsp__pcsamp_warps_issue_stalled_not_selected",
    ]
    nsys_cmd = (
        f"nsys profile --trace=cuda,nvtx --cuda-graph-trace=node "
        f"--output={output_dir}/graph_timeline --force-overwrite=true "
        f"{binary_path} -m {model_path} -p {int(ctx_len)} -n {int(n_gen)} -r 1 -fa 1"
    )
    ncu_node_cmd = (
        f"ncu --graph-profiling node --clock-control none --cache-control all --csv --target-processes all "
        f"--metrics {','.join(metrics)} "
        f"--section WarpStateStats --section MemoryWorkloadAnalysis "
        f"--launch-skip 200 --launch-count 150 "
        f"{binary_path} -m {model_path} -p 0 -n {int(n_gen)} -r 1 -fa 1 "
        f"> {output_dir}/ncu_node_cold.csv"
    )
    ncu_warm_graph_cmd = (
        f"ncu --graph-profiling graph --replay-mode kernel --clock-control none --cache-control none --csv --target-processes all "
        f"--metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sectors_op_read.sum,lts__gcomp_input_sectors.sum "
        f"{binary_path} -m {model_path} -p 0 -n {int(n_gen)} -r 1 -fa 1 "
        f"> {output_dir}/ncu_graph_warm.csv"
    )
    return {
        "schema_version": "1.1.0",
        "output_dir": output_dir,
        "gguf_sha256": gguf_sha256,
        "clock_control": "none",
        "metrics": metrics,
        "nsys_command": nsys_cmd,
        "ncu_command": ncu_node_cmd,
        "ncu_warm_graph_command": ncu_warm_graph_cmd,
        "sha256_verify_cmd": f"sha256sum {model_path}",
    }


def parse_ncu_graph_csv(
    csv_text: str,
    *,
    expected_active_bytes: float | None = None,
) -> dict[str, Any]:
    """Parse `ncu --graph-profiling node --csv` output to measure DRAM sector amplification & stalls."""
    import csv
    import io

    lines = [ln for ln in csv_text.splitlines() if ln.strip() and not ln.startswith("==")]
    if not lines:
        return {"parsed_rows": 0, "dram_bytes_read": 0.0, "dram_bytes_write": 0.0, "kernels": {}}

    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    dram_read_total = 0.0
    dram_write_total = 0.0
    kernels: dict[str, dict[str, float]] = {}
    parsed = 0

    for row in reader:
        if not isinstance(row, dict):
            continue
        mname = str(row.get("Metric Name") or "").strip()
        kname = str(row.get("Kernel Name") or "unknown").strip()
        raw_val = str(row.get("Metric Value") or "").replace(",", "").strip()
        unit = str(row.get("Metric Unit") or "").strip().lower()
        if not mname or not raw_val:
            continue
        try:
            val = float(raw_val)
        except ValueError:
            continue
        parsed += 1
        # Scale byte units if ncu emitted Kbyte/Mbyte/Gbyte
        if "gbyte" in unit:
            val_b = val * 1e9
        elif "mbyte" in unit:
            val_b = val * 1e6
        elif "kbyte" in unit:
            val_b = val * 1e3
        else:
            val_b = val

        kentry = kernels.setdefault(kname, {})
        if mname == "dram__bytes_read.sum":
            dram_read_total += val_b
            kentry["dram_bytes_read"] = kentry.get("dram_bytes_read", 0.0) + val_b
        elif mname == "dram__bytes_write.sum":
            dram_write_total += val_b
            kentry["dram_bytes_write"] = kentry.get("dram_bytes_write", 0.0) + val_b
        else:
            kentry[mname] = val

    amp_ratio: float | None = None
    if expected_active_bytes is not None and float(expected_active_bytes) > 0.0 and dram_read_total > 0.0:
        amp_ratio = round(dram_read_total / float(expected_active_bytes), 4)

    return {
        "parsed_rows": parsed,
        "dram_bytes_read": round(dram_read_total, 2),
        "dram_bytes_write": round(dram_write_total, 2),
        "expected_active_bytes": round(float(expected_active_bytes), 2) if expected_active_bytes else None,
        "sector_amplification_ratio": amp_ratio,
        "kernel_count": len(kernels),
        "kernels": kernels,
    }
