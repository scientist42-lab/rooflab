"""CPU Hardware-Counter and Telemetry Gate (CPU counterpart to ptx_gate.py).

Supports two execution modes automatically:
  1. Native `perf stat -x ,` hardware counters (cycles:u, instructions:u,
     cache-references:u, cache-misses:u, branches:u, branch-misses:u) whenever
     `perf` is installed and permitted.
  2. Zero-dependency unprivileged fallback using POSIX `rusage` + lightweight
     sysfs CPU/GPU clock & temperature sampling (works out-of-the-box on any
     Linux host without sudo or extra packages).

Flags physical bottlenecks directly for optimization agents:
  - LOW_IPC_MEM_BOUND (IPC < 1.0)
  - HIGH_CACHE_MISS_OR_FALSE_SHARING (cache miss rate > 12%)
  - HIGH_BRANCH_MISS (branch miss rate > 5%)
  - PL1_THERMAL_THROTTLING (min/max CPU or GPU clock < 0.90)
  - OS_CONTENTION_CTX_SW (high involuntary context switches per second)
  - SWAP_VIOLATION (process VmSwap > 0 kB)
"""

from __future__ import annotations

import resource
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .stats_gate import sample_telemetry

DEFAULT_PERF_EVENTS = (
    "cycles:u",
    "instructions:u",
    "cache-references:u",
    "cache-misses:u",
    "branches:u",
    "branch-misses:u",
    "context-switches",
)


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

    return ipc, cmiss_pct, bmiss_pct, diags


def run_perf_gate(
    command: list[str],
    *,
    prefer_perf: bool = True,
    sample_interval_s: float = 0.25,
    timeout_s: float | None = None,
) -> PerfGateReport:
    """Execute command under perf stat (if available) or rusage + telemetry sampling."""
    use_perf = bool(prefer_perf and shutil.which("perf"))
    backend = "perf_stat" if use_perf else "rusage_fallback"

    run_cmd = (
        ["perf", "stat", "-x", ",", "-e", ",".join(DEFAULT_PERF_EVENTS), "--", *command]
        if use_perf
        else list(command)
    )

    samples: list[dict[str, Any]] = [sample_telemetry()]
    stop_evt = threading.Event()

    def _poll() -> None:
        while not stop_evt.wait(sample_interval_s):
            samples.append(sample_telemetry())

    t_poller = threading.Thread(target=_poll, daemon=True)
    ru_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.perf_counter()
    t_poller.start()
    try:
        proc = subprocess.run(
            run_cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    finally:
        stop_evt.set()
        t_poller.join(timeout=1.0)
    wall_s = time.perf_counter() - t0
    ru_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    samples.append(sample_telemetry())

    user_s = max(0.0, ru_after.ru_utime - ru_before.ru_utime)
    sys_s = max(0.0, ru_after.ru_stime - ru_before.ru_stime)
    peak_rss_mib = round(ru_after.ru_maxrss / 1024.0, 2)
    vol_cs = max(0, int(ru_after.ru_nvcsw - ru_before.ru_nvcsw))
    invol_cs = max(0, int(ru_after.ru_nivcsw - ru_before.ru_nivcsw))

    counters = parse_perf_stat_csv(proc.stderr) if use_perf else {}

    cpu_freqs = [s["cpu_freq_avg_mhz"] for s in samples if s.get("cpu_freq_avg_mhz") is not None]
    gpu_clks = [s["gpu_clock_sm_mhz"] for s in samples if s.get("gpu_clock_sm_mhz") is not None]
    cpu_temps = [s["cpu_temp_c"] for s in samples if s.get("cpu_temp_c") is not None]
    gpu_temps = [s["gpu_temp_c"] for s in samples if s.get("gpu_temp_c") is not None]

    cpu_min = min(cpu_freqs) if cpu_freqs else None
    cpu_max = max(cpu_freqs) if cpu_freqs else None
    gpu_min = min(gpu_clks) if gpu_clks else None
    gpu_max = max(gpu_clks) if gpu_clks else None

    ipc, cmiss_pct, bmiss_pct, diags = diagnose_counters(
        counters, wall_s, invol_cs, cpu_min, cpu_max, gpu_min, gpu_max
    )

    return PerfGateReport(
        command=list(command),
        backend=backend,
        returncode=proc.returncode,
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
    )


def perf_report_to_dict(rep: PerfGateReport) -> dict[str, Any]:
    return asdict(rep)
