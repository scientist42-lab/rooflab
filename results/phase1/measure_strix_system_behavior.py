"""Comprehensive live Strix Halo system behavior & Curve Optimizer benchmark.

Measures:
1. Per-core 1T sweep across all 16 physical Zen 5 cores (2.0s pure FPU/ALU burn each):
   - amd_pstate_prefcore_ranking, L3/CCD mapping, scaling_cur_freq
   - True MSR effective frequency (`(d_aperf / d_mperf) * tsc_mhz`) vs SMU `core_freq_mhz[i]`
   - Per-core power via SMU (`core_power_mw[i]`) and RAPL (`power_core/energy-core`)
   - Completed work rate (`gflops`) to directly expose clock stretching vs boost efficiency (MHz/W, GFLOP/s per W)
   - Per-window SMU throttle residency deltas
2. Seven workload regimes (5s steady state each, 10 Hz `AmdGpuMetricsSampler` polling):
   - Idle, 1T CPU, 16T All-Core CPU, 32T SMT CPU, GPU Memory (STREAM), GPU Compute (FMA),
     and Simultaneous 16T CPU + GPU Memory (UMA contention)
3. 30s Sustained GPU Load Soak + 20s Cooldown Curve:
   - Tracks STAPM/SPPT/FPPT/thermal power decay, GFXCLK, unwrapped DRAM BW, and cooldown tau_s.
"""

from __future__ import annotations

import ctypes
import json
import os
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from rooflab.amd_gpu_metrics import (
    AmdGpuMetricsSampler,
    diff_throttle_residency,
    read_amd_dpm_and_uma,
    read_amd_gpu_metrics,
)
from rooflab.hw_probe_v2 import fit_cooldown_single_exp

BURN_BIN = Path("/tmp/strix_burn")
OUT_JSON = REPO_ROOT / "results" / "phase1" / "strix_halo_system_behavior.json"
RAPL_SCALE_J = 2.3283064365386962890625e-10
_SYS_PERF_EVENT_OPEN = 298
_PERF_FLAG_FD_CLOEXEC = 8

_LIBC = ctypes.CDLL(None, use_errno=True)


class _PerfEventAttr(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_uint32),
        ("size", ctypes.c_uint32),
        ("config", ctypes.c_uint64),
        ("sample_period", ctypes.c_uint64),
        ("sample_type", ctypes.c_uint64),
        ("read_format", ctypes.c_uint64),
        ("flags", ctypes.c_uint64),
        ("wakeup_events", ctypes.c_uint32),
        ("bp_type", ctypes.c_uint32),
        ("config1", ctypes.c_uint64),
        ("config2", ctypes.c_uint64),
        ("branch_sample_type", ctypes.c_uint64),
        ("sample_regs_user", ctypes.c_uint64),
        ("sample_stack_user", ctypes.c_uint32),
        ("clockid", ctypes.c_int32),
        ("sample_regs_intr", ctypes.c_uint64),
        ("aux_watermark", ctypes.c_uint32),
        ("sample_max_stack", ctypes.c_uint16),
        ("__reserved_2", ctypes.c_uint16),
    ]


def _open_pmu(ptype: int, config: int, cpu: int) -> int:
    attr = _PerfEventAttr()
    attr.type = ptype
    attr.size = ctypes.sizeof(_PerfEventAttr)
    attr.config = config
    attr.read_format = 3  # TIME_ENABLED | TIME_RUNNING
    fd = int(_LIBC.syscall(_SYS_PERF_EVENT_OPEN, ctypes.byref(attr), -1, cpu, -1, _PERF_FLAG_FD_CLOEXEC))
    if fd < 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    return fd


def _read_pmu(fd: int) -> tuple[int, int, int]:
    val, en, run = struct.unpack("3Q", os.read(fd, 24))
    if en > run > 0:
        val = int(val * (en / run))
    return val, en, run


def _read_int(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _read_str(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _find_hwmon_by_name(name: str) -> Path | None:
    for p in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
        if _read_str(p / "name") == name:
            return p
    return None


def _read_vm_swap_kb() -> int:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("SwapTotal:"):
                tot = int(line.split()[1])
            elif line.startswith("SwapFree:"):
                free = int(line.split()[1])
                return max(0, tot - free)
    except Exception:
        pass
    return 0


def _median_or_none(vals: list[float | int | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None]
    return round(statistics.median(clean), 3) if clean else None


def _mean_or_none(vals: list[float | int | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None]
    return round(statistics.mean(clean), 3) if clean else None


def _max_or_none(vals: list[float | int | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None]
    return round(max(clean), 3) if clean else None


def measure_per_core_sweep(hw_amd: Path | None, hw_k10: Path | None) -> list[dict[str, Any]]:
    """Measure all 16 physical Zen 5 cores sequentially with 2.0s FPU/ALU burn per core."""
    results: list[dict[str, Any]] = []
    sampler = AmdGpuMetricsSampler()

    for core in range(16):
        cpu_base = Path(f"/sys/devices/system/cpu/cpu{core}")
        prefcore = _read_int(cpu_base / "cpufreq" / "amd_pstate_prefcore_ranking")
        max_khz = _read_int(cpu_base / "cpufreq" / "cpuinfo_max_freq")
        highest_perf = _read_int(cpu_base / "cpufreq" / "amd_pstate_highest_perf")
        l3_group = _read_str(cpu_base / "cache" / "index3" / "shared_cpu_list")
        ccd = 0 if core < 8 else 1

        fd_tsc = _open_pmu(13, 0x00, core)
        fd_aperf = _open_pmu(13, 0x01, core)
        fd_mperf = _open_pmu(13, 0x02, core)
        fd_pkg = _open_pmu(14, 0x02, 0)
        fd_core = _open_pmu(15, 0x01, core)

        sampler.reset_unwrap()
        before_gm = read_amd_gpu_metrics()

        proc = subprocess.Popen(
            [str(BURN_BIN), "cpu", str(core), "2.0"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        # Wait 0.4s to skip ramp-up, then measure MSR/RAPL + sample SMU over ~1.4s
        time.sleep(0.4)
        t0 = time.monotonic()
        tsc0, _, _ = _read_pmu(fd_tsc)
        ap0, _, _ = _read_pmu(fd_aperf)
        mp0, _, _ = _read_pmu(fd_mperf)
        pkg0, _, _ = _read_pmu(fd_pkg)
        ce0, _, _ = _read_pmu(fd_core)

        samples: list[dict[str, Any]] = []
        scaling_mhz_list: list[float] = []
        tctl_list: list[float] = []
        while proc.poll() is None and (time.monotonic() - t0) < 1.35:
            samples.append(sampler.sample())
            sc = _read_int(cpu_base / "cpufreq" / "scaling_cur_freq")
            if sc is not None:
                scaling_mhz_list.append(sc / 1000.0)
            if hw_k10 is not None:
                tc = _read_int(hw_k10 / "temp1_input")
                if tc is not None:
                    tctl_list.append(tc / 1000.0)
            time.sleep(0.1)

        t1 = time.monotonic()
        tsc1, _, _ = _read_pmu(fd_tsc)
        ap1, _, _ = _read_pmu(fd_aperf)
        mp1, _, _ = _read_pmu(fd_mperf)
        pkg1, _, _ = _read_pmu(fd_pkg)
        ce1, _, _ = _read_pmu(fd_core)

        for fd in (fd_tsc, fd_aperf, fd_mperf, fd_pkg, fd_core):
            os.close(fd)

        out, _ = proc.communicate(timeout=10)
        after_gm = read_amd_gpu_metrics()
        burn_stats = json.loads(out.strip().splitlines()[-1]) if out.strip() else {}

        dt = max(1e-6, t1 - t0)
        d_tsc = max(1, tsc1 - tsc0)
        d_ap = max(0, ap1 - ap0)
        d_mp = max(1, mp1 - mp0)
        tsc_mhz = (d_tsc / dt) / 1e6
        eff_mhz = (d_ap / d_mp) * tsc_mhz
        rapl_pkg_w = ((pkg1 - pkg0) * RAPL_SCALE_J) / dt
        rapl_core_w = ((ce1 - ce0) * RAPL_SCALE_J) / dt

        # Steady-state SMU tail (last half of samples, because SMU EMA has 1.0s tau)
        tail = samples[len(samples) // 2 :] if len(samples) >= 4 else samples
        smu_core_freqs = [s["core_freq_mhz"][core] for s in tail if s.get("core_freq_mhz")]
        smu_core_pwrs = [s["core_power_mw"][core] for s in tail if s.get("core_power_mw")]
        smu_core_c0s = [s["core_c0_pct"][core] for s in tail if s.get("core_c0_pct")]
        smu_core_temps = [s["temperature_core_c"][core] for s in tail if s.get("temperature_core_c")]
        smu_sock_pwrs = [s.get("socket_power_w") for s in tail]

        smu_core_w = (_max_or_none(smu_core_pwrs) or 0.0) / 1000.0
        smu_core_w_mean = (_mean_or_none(smu_core_pwrs) or 0.0) / 1000.0
        # Compare SMU core freq vs true APERF/MPERF effective clock -> stretch ratio
        smu_freq_med = _median_or_none(smu_core_freqs)
        max_mhz = (max_khz / 1000.0) if max_khz else 5187.5
        stretch_vs_max = round(eff_mhz / max_mhz, 4)
        stretch_vs_req = round(eff_mhz / smu_freq_med, 4) if smu_freq_med and smu_freq_med > 0 else None

        th_diff = diff_throttle_residency(before_gm, after_gm)
        row = {
            "core": core,
            "ccd": ccd,
            "l3_shared_cpus": l3_group,
            "prefcore_ranking": prefcore,
            "highest_perf": highest_perf,
            "cpuinfo_max_mhz": round(max_mhz, 1),
            "tsc_base_mhz": round(tsc_mhz, 2),
            "aperf_mperf_effective_mhz": round(eff_mhz, 1),
            "smu_core_freq_mhz_median": smu_freq_med,
            "smu_core_freq_mhz_max": _max_or_none(smu_core_freqs),
            "scaling_cur_freq_mhz_median": _median_or_none(scaling_mhz_list),
            "eff_vs_max_ratio": stretch_vs_max,
            "eff_vs_smu_req_ratio": stretch_vs_req,
            "burn_gflops": burn_stats.get("gflops"),
            "gflops_per_ghz": round(burn_stats["gflops"] / (eff_mhz / 1000.0), 3) if burn_stats.get("gflops") else None,
            "smu_core_c0_pct_max": _max_or_none(smu_core_c0s),
            "smu_core_power_w_tail_mean": round(smu_core_w_mean, 3),
            "smu_core_power_w_peak": round(smu_core_w, 3),
            "rapl_core_w": round(rapl_core_w, 3),
            "rapl_pkg_w": round(rapl_pkg_w, 3),
            "smu_socket_power_w_tail_mean": _mean_or_none(smu_sock_pwrs),
            "mhz_per_watt_rapl_core": round(eff_mhz / rapl_core_w, 1) if rapl_core_w > 0.1 else None,
            "smu_core_temp_c_max": _max_or_none(smu_core_temps),
            "k10temp_tctl_c_max": _max_or_none(tctl_list),
            "throttle_deltas": th_diff["deltas"],
            "throttle_active_reasons": th_diff["active_reasons"],
        }
        results.append(row)
        print(
            f"Core {core:2d} (CCD{ccd} rank={prefcore}): eff={row['aperf_mperf_effective_mhz']:6.1f} MHz, "
            f"SMU={smu_freq_med} MHz, burn={row['burn_gflops']:.3f} GF/s, "
            f"RAPL_core={row['rapl_core_w']:.2f}W (SMU={row['smu_core_power_w_peak']:.2f}W), "
            f"th={th_diff['active_reasons'] or 'None'}",
            flush=True,
        )
        time.sleep(0.5)
    return results


def _run_regime(
    name: str,
    procs_spec: list[list[str]],
    dur_s: float,
    hw_amd: Path | None,
    hw_k10: Path | None,
) -> dict[str, Any]:
    """Run one workload regime with 10 Hz SMU sampling + RAPL + hwmon."""
    sampler = AmdGpuMetricsSampler()
    fd_pkg = _open_pmu(14, 0x02, 0)
    fd_cores = [_open_pmu(15, 0x01, c) for c in range(16)]

    before_gm = read_amd_gpu_metrics()
    procs = [subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for cmd in procs_spec]

    t0 = time.monotonic()
    pkg0, _, _ = _read_pmu(fd_pkg)
    ce0 = [_read_pmu(fd)[0] for fd in fd_cores]

    samples: list[dict[str, Any]] = []
    hw_ppt_w: list[float] = []
    tctl_c: list[float] = []

    deadline = t0 + dur_s
    while time.monotonic() < deadline:
        s = sampler.sample()
        samples.append(s)
        if hw_amd is not None:
            pw = _read_int(hw_amd / "power1_average") or _read_int(hw_amd / "power1_input")
            if pw is not None:
                hw_ppt_w.append(pw / 1_000_000.0)
        if hw_k10 is not None:
            tc = _read_int(hw_k10 / "temp1_input")
            if tc is not None:
                tctl_c.append(tc / 1000.0)
        if procs and all(p.poll() is not None for p in procs):
            break
        time.sleep(0.1)

    t1 = time.monotonic()
    pkg1, _, _ = _read_pmu(fd_pkg)
    ce1 = [_read_pmu(fd)[0] for fd in fd_cores]
    os.close(fd_pkg)
    for fd in fd_cores:
        os.close(fd)

    worker_outputs = []
    for p in procs:
        out, _ = p.communicate(timeout=15)
        if out.strip():
            try:
                worker_outputs.append(json.loads(out.strip().splitlines()[-1]))
            except Exception:
                pass
    after_gm = read_amd_gpu_metrics()
    th_diff = diff_throttle_residency(before_gm, after_gm)

    dt = max(1e-6, t1 - t0)
    rapl_pkg_w = ((pkg1 - pkg0) * RAPL_SCALE_J) / dt
    rapl_cores_sum_w = sum(((ce1[c] - ce0[c]) * RAPL_SCALE_J) / dt for c in range(16))

    # Steady-state second half (let 1.0s SMU EMA settle)
    tail = samples[len(samples) // 2 :] if len(samples) >= 8 else samples
    mean_core_freqs = [
        statistics.mean(s["core_freq_mhz"]) for s in tail if s.get("core_freq_mhz") and all(x is not None for x in s["core_freq_mhz"])
    ]
    summary = {
        "regime": name,
        "duration_s": round(dt, 3),
        "samples": len(samples),
        "workers": worker_outputs,
        "socket_power_w_tail_med": _median_or_none([s.get("socket_power_w") for s in tail]),
        "socket_power_w_max": _max_or_none([s.get("socket_power_w") for s in samples]),
        "apu_power_w_tail_med": _median_or_none([s.get("apu_power_w") for s in tail]),
        "gfx_power_w_tail_med": _median_or_none([s.get("gfx_power_w") for s in tail]),
        "all_core_power_w_tail_med": _median_or_none([s.get("all_core_power_w") for s in tail]),
        "hwmon_ppt_w_tail_med": _median_or_none(hw_ppt_w[len(hw_ppt_w) // 2 :] if hw_ppt_w else []),
        "hwmon_ppt_w_max": _max_or_none(hw_ppt_w),
        "rapl_pkg_w": round(rapl_pkg_w, 3),
        "rapl_cores_sum_w": round(rapl_cores_sum_w, 3),
        "dram_read_gbps_tail_med": _median_or_none([s.get("dram_read_gbps") for s in tail]),
        "dram_read_gbps_max": _max_or_none([s.get("dram_read_gbps") for s in samples]),
        "dram_write_gbps_tail_med": _median_or_none([s.get("dram_write_gbps") for s in tail]),
        "dram_total_gbps_tail_med": _median_or_none([s.get("dram_total_gbps") for s in tail]),
        "gfxclk_mhz_tail_med": _median_or_none([s.get("gfxclk_mhz") for s in tail]),
        "fclk_mhz_tail_med": _median_or_none([s.get("fclk_mhz") for s in tail]),
        "uclk_mhz_tail_med": _median_or_none([s.get("uclk_mhz") for s in tail]),
        "socclk_mhz_tail_med": _median_or_none([s.get("socclk_mhz") for s in tail]),
        "mean_core_freq_mhz_tail_med": _median_or_none(mean_core_freqs),
        "gfx_activity_pct_tail_med": _median_or_none([s.get("gfx_activity_pct") for s in tail]),
        "temp_gfx_c_max": _max_or_none([s.get("temperature_gfx_c") for s in samples]),
        "temp_soc_c_max": _max_or_none([s.get("temperature_soc_c") for s in samples]),
        "temp_tctl_c_max": _max_or_none(tctl_c),
        "throttle_deltas": th_diff["deltas"],
        "throttle_active_reasons": th_diff["active_reasons"],
        "vm_swap_kb": _read_vm_swap_kb(),
    }
    print(
        f"Regime {name:18s}: sock={summary['socket_power_w_tail_med']}W (max {summary['socket_power_w_max']}W) | "
        f"gfx={summary['gfx_power_w_tail_med']}W | cores={summary['all_core_power_w_tail_med']}W "
        f"(RAPL_cores={summary['rapl_cores_sum_w']}W, pkg={summary['rapl_pkg_w']}W) | "
        f"DRAM={summary['dram_read_gbps_tail_med']}R+{summary['dram_write_gbps_tail_med']}W GB/s | "
        f"gfxclk={summary['gfxclk_mhz_tail_med']} uclk={summary['uclk_mhz_tail_med']} fclk={summary['fclk_mhz_tail_med']} | "
        f"Tmax={summary['temp_gfx_c_max']}/{summary['temp_tctl_c_max']}C | th={th_diff['deltas']}",
        flush=True,
    )
    return summary


def measure_soak_and_cooldown(hw_amd: Path | None, hw_k10: Path | None) -> dict[str, Any]:
    """Run 30s sustained heavy GPU mix load followed by 20s cooldown."""
    sampler = AmdGpuMetricsSampler()
    before_gm = read_amd_gpu_metrics()

    proc = subprocess.Popen(
        [str(BURN_BIN), "gpu_mix", "30.0"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    t_start = time.monotonic()
    soak_trace: list[dict[str, Any]] = []
    while time.monotonic() - t_start < 30.2:
        if proc.poll() is not None:
            break
        s = sampler.sample()
        t_s = round(time.monotonic() - t_start, 2)
        tc = (_read_int(hw_k10 / "temp1_input") / 1000.0) if hw_k10 else None
        ppt = ((_read_int(hw_amd / "power1_average") or 0) / 1_000_000.0) if hw_amd else None
        soak_trace.append(
            {
                "t_s": t_s,
                "socket_power_w": s.get("socket_power_w"),
                "gfx_power_w": s.get("gfx_power_w"),
                "hwmon_ppt_w": round(ppt, 3) if ppt else None,
                "dram_read_gbps": s.get("dram_read_gbps"),
                "gfxclk_mhz": s.get("gfxclk_mhz"),
                "fclk_mhz": s.get("fclk_mhz"),
                "uclk_mhz": s.get("uclk_mhz"),
                "temp_gfx_c": s.get("temperature_gfx_c"),
                "temp_soc_c": s.get("temperature_soc_c"),
                "temp_tctl_c": tc,
                "stapm_limit_w": s.get("stapm_power_limit_w"),
                "cur_stapm_limit_w": s.get("current_stapm_power_limit_w"),
                "throttle_residency": s.get("throttle_residency"),
            }
        )
        time.sleep(0.1)

    out, _ = proc.communicate(timeout=15)
    after_soak_gm = read_amd_gpu_metrics()
    soak_stats = json.loads(out.strip().splitlines()[-1]) if out.strip() else {}

    # 20s Cooldown trace
    cooldown_trace: list[dict[str, Any]] = []
    cool_t0 = time.monotonic()
    while time.monotonic() - cool_t0 < 20.0:
        s = sampler.sample()
        t_s = round(time.monotonic() - cool_t0, 2)
        tc = (_read_int(hw_k10 / "temp1_input") / 1000.0) if hw_k10 else None
        cooldown_trace.append(
            {
                "t_s": t_s,
                "temp_gfx_c": s.get("temperature_gfx_c"),
                "temp_soc_c": s.get("temperature_soc_c"),
                "temp_tctl_c": tc,
                "socket_power_w": s.get("socket_power_w"),
            }
        )
        time.sleep(0.25)

    # Fit cooldown curve on gfx temp
    cool_ts = [p["t_s"] for p in cooldown_trace if p["temp_gfx_c"] is not None]
    cool_temps = [p["temp_gfx_c"] for p in cooldown_trace if p["temp_gfx_c"] is not None]
    cooldown_fit = fit_cooldown_single_exp(cool_ts, cool_temps) if len(cool_ts) >= 5 else {}

    soak_th_diff = diff_throttle_residency(before_gm, after_soak_gm)
    print(
        f"SOAK 30s complete: worker={soak_stats}, peak_sockW={_max_or_none([x['socket_power_w'] for x in soak_trace])}, "
        f"end_sockW={soak_trace[-1]['socket_power_w'] if soak_trace else None}, "
        f"peak_gfxC={_max_or_none([x['temp_gfx_c'] for x in soak_trace])}, "
        f"th_delta={soak_th_diff['deltas']}, cooldown_tau={cooldown_fit.get('tau_s')}",
        flush=True,
    )
    return {
        "soak_worker": soak_stats,
        "soak_throttle_diff": soak_th_diff,
        "soak_trace_subsampled_1s": [soak_trace[i] for i in range(0, len(soak_trace), 10)],
        "soak_summary": {
            "socket_power_w_peak": _max_or_none([x["socket_power_w"] for x in soak_trace]),
            "socket_power_w_early_5s": _mean_or_none([x["socket_power_w"] for x in soak_trace[15:50]]),
            "socket_power_w_late_5s": _mean_or_none([x["socket_power_w"] for x in soak_trace[-50:]]),
            "gfx_power_w_peak": _max_or_none([x["gfx_power_w"] for x in soak_trace]),
            "gfxclk_mhz_early": _median_or_none([x["gfxclk_mhz"] for x in soak_trace[15:50]]),
            "gfxclk_mhz_late": _median_or_none([x["gfxclk_mhz"] for x in soak_trace[-50:]]),
            "temp_gfx_c_start": soak_trace[0]["temp_gfx_c"] if soak_trace else None,
            "temp_gfx_c_peak": _max_or_none([x["temp_gfx_c"] for x in soak_trace]),
            "temp_soc_c_peak": _max_or_none([x["temp_soc_c"] for x in soak_trace]),
            "temp_tctl_c_peak": _max_or_none([x["temp_tctl_c"] for x in soak_trace]),
        },
        "cooldown_fit": cooldown_fit,
        "cooldown_trace": cooldown_trace[::2],
    }


def main() -> int:
    hw_amd = _find_hwmon_by_name("amdgpu")
    hw_k10 = _find_hwmon_by_name("k10temp")
    dpm = read_amd_dpm_and_uma()

    print("=== 1/3: Per-Core 1T Sweep (16 Physical Cores) ===", flush=True)
    core_sweep = measure_per_core_sweep(hw_amd, hw_k10)

    print("=== 2/3: 7 Workload Regimes ===", flush=True)
    cpus_16 = ",".join(str(i) for i in range(16))
    cpus_32 = ",".join(str(i) for i in range(32))
    regimes = [
        _run_regime("idle", [], 3.0, hw_amd, hw_k10),
        _run_regime("cpu_1t_core5", [[str(BURN_BIN), "cpu", "5", "5.0"]], 5.0, hw_amd, hw_k10),
        _run_regime("cpu_16t_phys", [[str(BURN_BIN), "cpu", cpus_16, "5.0"]], 5.0, hw_amd, hw_k10),
        _run_regime("cpu_32t_smt", [[str(BURN_BIN), "cpu", cpus_32, "5.0"]], 5.0, hw_amd, hw_k10),
        _run_regime("gpu_mem_stream", [[str(BURN_BIN), "gpu_mem", "5.0"]], 5.0, hw_amd, hw_k10),
        _run_regime("gpu_compute_fma", [[str(BURN_BIN), "gpu_compute", "5.0"]], 5.0, hw_amd, hw_k10),
        _run_regime(
            "uma_cpu16_plus_gpumem",
            [[str(BURN_BIN), "cpu", cpus_16, "5.0"], [str(BURN_BIN), "gpu_mem", "5.0"]],
            5.0,
            hw_amd,
            hw_k10,
        ),
    ]

    print("=== 3/3: 30s Sustained GPU Load Soak + 20s Cooldown ===", flush=True)
    soak = measure_soak_and_cooldown(hw_amd, hw_k10)

    payload = {
        "schema_version": "1.0.0",
        "timestamp_unix": round(time.time(), 2),
        "dpm_and_uma": dpm,
        "per_core_1t_sweep": core_sweep,
        "workload_regimes": regimes,
        "soak_and_cooldown": soak,
        "vm_swap_kb_end": _read_vm_swap_kb(),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
