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

import math
import os
import resource
import shutil
import statistics
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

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
class PerfGateReport:
    command: list[str]
    backend: str  # perf_stat or rusage_fallback
    returncode: int
    wall_time_s: float
    user_time_s: float
    sys_time_s: float
    peak_rss_mib: float
    voluntary_ctx_sw: int
    involuntary_ctx_sw: int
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


def classify_pl1_pl2_phase(
    freq_series: list[tuple[float, float]],
    *,
    pl1_limit_w: float | None = None,
    rapl_avg_watts: float | None = None,
    retention_threshold: float = 0.88,
) -> dict[str, Any]:
    """Classify CPU clock trace into PL2 burst vs PL1 sustained phase.

    Works even when Intel RAPL energy_uj is permission-denied by comparing early
    burst clocks (t <= 10s) against sustained clocks (t >= 28s, Coffee Lake tau).
    """
    clean = sorted(
        ((float(t), float(f)) for t, f in freq_series if math.isfinite(t) and math.isfinite(f) and f > 0.0),
        key=lambda x: x[0],
    )
    if not clean:
        return {
            "pl2_burst_mhz": None,
            "pl1_sustained_mhz": None,
            "pl1_retention_ratio": None,
            "power_phase": "UNKNOWN",
        }
    if len(clean) == 1:
        f0 = round(clean[0][1], 1)
        return {
            "pl2_burst_mhz": f0,
            "pl1_sustained_mhz": f0,
            "pl1_retention_ratio": 1.0,
            "power_phase": "SHORT_RUN",
        }

    t0 = clean[0][0]
    span_s = clean[-1][0] - t0
    if span_s >= 15.0:
        early = [f for t, f in clean if (t - t0) <= 10.0]
        if not early:
            early = [f for _, f in clean[: max(1, len(clean) // 3)]]
    else:
        early = [f for _, f in clean[: max(1, len(clean) // 3)]]

    if span_s >= 35.0:
        late = [f for t, f in clean if (t - t0) >= 28.0]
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
    involuntary_ctx_sw: int,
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

    if wall_time_s > 0.1 and (involuntary_ctx_sw / wall_time_s) > 200.0:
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
) -> PerfGateReport:
    """Execute command under perf stat (if available) or rusage + vmstat/RAPL/clock/majflt sampling."""
    use_perf = bool(prefer_perf and shutil.which("perf"))
    backend = "perf_stat" if use_perf else "rusage_fallback"
    poll_s = max(0.01, float(sample_interval_s))
    poll_ms = max(1, int(round(poll_s * 1000.0)))
    observer_safe = bool(poll_ms >= MIN_SAFE_VRAM_POLL_INTERVAL_MS)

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

    t_poller = threading.Thread(target=_poll, daemon=True)
    ru_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    t_run_start = time.perf_counter()
    proc = subprocess.Popen(
        run_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    child_pid_box[0] = proc.pid
    t_poller.start()
    try:
        try:
            _, stderr_txt = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise
    finally:
        stop_evt.set()
        t_poller.join(timeout=1.0)
    wall_s = time.perf_counter() - t_run_start
    ru_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    timed_samples.append((time.perf_counter() - t0, sample_telemetry()))

    vmstat_after = read_proc_vmstat(vmstat_path)
    rapl_after = read_rapl_snapshot(rapl_dir)
    vmstat_delta = diff_vmstat(vmstat_before, vmstat_after)
    rapl_avg_w = compute_rapl_watts(rapl_before, rapl_after, wall_s)
    pl1_limit_w = rapl_after.get("pl1_limit_w") or rapl_before.get("pl1_limit_w")
    pl2_limit_w = rapl_after.get("pl2_limit_w") or rapl_before.get("pl2_limit_w")

    user_s = max(0.0, ru_after.ru_utime - ru_before.ru_utime)
    sys_s = max(0.0, ru_after.ru_stime - ru_before.ru_stime)
    peak_rss_mib = round(ru_after.ru_maxrss / 1024.0, 2)
    vol_cs = max(0, int(ru_after.ru_nvcsw - ru_before.ru_nvcsw))
    invol_cs = max(0, int(ru_after.ru_nivcsw - ru_before.ru_nivcsw))
    ru_majflt_delta = max(0, int(ru_after.ru_majflt - ru_before.ru_majflt))
    proc_majflt_last = proc_majflt_samples[-1] if proc_majflt_samples else None
    child_majflt_delta = max(ru_majflt_delta, proc_majflt_last or 0)

    counters = parse_perf_stat_csv(stderr_txt or "") if use_perf else {}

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

    return PerfGateReport(
        command=list(command),
        backend=backend,
        returncode=int(proc.returncode if proc.returncode is not None else -1),
        wall_time_s=round(wall_s, 4),
        user_time_s=round(user_s, 4),
        sys_time_s=round(sys_s, 4),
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
        rapl_status=str(rapl_after.get("status", "unavailable")),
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
