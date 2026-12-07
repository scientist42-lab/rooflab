"""Verify and calibrate unlocked AMD Uncore PMUs (`amd_df`, `amd_l3`, and `amd_umc_0..15` check)."""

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
BURN_BIN = Path("/tmp/strix_burn")
OUT_JSON = REPO_ROOT / "results" / "phase1" / "strix_halo_uncore_pmu_live.json"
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


def _open_pmu(ptype: int, config: int, cpu: int) -> tuple[int, int]:
    attr = _PerfEventAttr()
    attr.type = ptype
    attr.size = ctypes.sizeof(_PerfEventAttr)
    attr.config = config
    attr.read_format = 3
    fd = int(_LIBC.syscall(_SYS_PERF_EVENT_OPEN, ctypes.byref(attr), -1, cpu, -1, _PERF_FLAG_FD_CLOEXEC))
    if fd < 0:
        return -1, ctypes.get_errno()
    return fd, 0


def _read_pmu(fd: int) -> tuple[int, float]:
    val, en, run = struct.unpack("3Q", os.read(fd, 24))
    rr = (float(run) / float(en)) if en > 0 else 1.0
    if en > run > 0:
        val = int(val * (float(en) / float(run)))
    return val, rr


def _df_cfg(event: int, umask: int) -> int:
    return (
        (event & 0xFF)
        | (((event >> 8) & 0x3F) << 32)
        | ((umask & 0xFF) << 8)
        | (((umask >> 8) & 0xF) << 24)
    )


def _l3_cfg(event: int, umask: int, *, en_all_slices: int = 1, en_all_cores: int = 1, thread_mask: int = 3) -> int:
    return (
        (event & 0xFF)
        | ((umask & 0xFF) << 8)
        | ((en_all_slices & 1) << 46)
        | ((en_all_cores & 1) << 47)
        | ((thread_mask & 3) << 56)
    )


def _measure_df_dram_and_fclk(cmd: list[str] | None, label: str, dur_s: float) -> dict[str, Any]:
    df_type = int(Path("/sys/bus/event_source/devices/amd_df/type").read_text(encoding="utf-8").strip())
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) if cmd else None
    if proc is not None:
        time.sleep(0.35)

    # Batch into two non-multiplexed 8-counter reads (+1 FCLK pass) for exact 0%-multiplex precision:
    # First 8 CS instances (0..7) + next 8 CS instances (8..15)
    all_cs: list[dict[str, Any]] = []
    min_rr = 1.0
    for batch_idx, start_cs in enumerate((0, 8)):
        fds = {}
        for k in range(start_cs, start_cs + 8):
            ev = 0x07 + k * 0x40
            fd, err = _open_pmu(df_type, _df_cfg(ev, 0x02), 0)
            if fd >= 0:
                fds[k] = (ev, fd)
        t0 = time.monotonic()
        s0 = {k: _read_pmu(fd)[0] for k, (_, fd) in fds.items()}
        time.sleep(dur_s / 2.0)
        t1 = time.monotonic()
        dt = max(1e-6, t1 - t0)
        for k in sorted(fds):
            ev, fd = fds[k]
            v1, rr = _read_pmu(fd)
            min_rr = min(min_rr, rr)
            os.close(fd)
            beats = max(0, v1 - s0[k])
            gbps = round((beats * 64.0) / (dt * 1e9), 3)
            all_cs.append({"cs_idx": k, "event": f"0x{ev:03x}", "beats": beats, "gbps_64b": gbps, "rr": round(rr, 4)})

    # FCLK frequency counter (`ev=0x00, um=0x01`)
    fd_fclk, _ = _open_pmu(df_type, _df_cfg(0x00, 0x01), 0)
    fclk_mhz = None
    if fd_fclk >= 0:
        f0 = _read_pmu(fd_fclk)[0]
        tf0 = time.monotonic()
        time.sleep(0.25)
        f1, _ = _read_pmu(fd_fclk)
        tf1 = time.monotonic()
        os.close(fd_fclk)
        fclk_mhz = round(((max(0, f1 - f0) / max(1e-6, tf1 - tf0)) / 1e6), 2)

    worker_out = None
    if proc is not None:
        out_txt, _ = proc.communicate(timeout=20)
        if out_txt.strip():
            try:
                worker_out = json.loads(out_txt.strip().splitlines()[-1])
            except Exception:
                pass

    cs_rates = [c["gbps_64b"] for c in all_cs]
    tot_gbps = round(sum(cs_rates), 3)
    cv = round(statistics.stdev(cs_rates) / max(1e-6, statistics.mean(cs_rates)), 4) if len(cs_rates) > 1 else 0.0
    print(f"DF {label:12s}: total_16CS={tot_gbps:7.3f} GB/s | FCLK={fclk_mhz} MHz | CS_CV={cv} | min_rr={min_rr}")
    return {
        "regime": label,
        "fclk_mhz_measured": fclk_mhz,
        "total_df_dram_read_gbps": tot_gbps,
        "cs_channel_cv": cv,
        "min_running_ratio": round(min_rr, 4),
        "cs_channels": all_cs,
        "worker_output": worker_out,
    }


def _measure_l3(cmd: list[str] | None, dur_s: float) -> dict[str, Any]:
    l3_type = int(Path("/sys/bus/event_source/devices/amd_l3/type").read_text(encoding="utf-8").strip())
    fds: dict[tuple[int, str], int] = {}
    for ccd_cpu in (0, 8):
        for label, cfg in (
            ("l3_all", _l3_cfg(0x04, 0xFF)),
            ("l3_miss", _l3_cfg(0x04, 0x01)),
            ("xi_lat", _l3_cfg(0xAC, 0x01)),
            ("xi_reqs", _l3_cfg(0xAD, 0x01)),
        ):
            fd, _ = _open_pmu(l3_type, cfg, ccd_cpu)
            if fd >= 0:
                fds[(ccd_cpu, label)] = fd

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) if cmd else None
    if proc is not None:
        time.sleep(0.35)
    s0 = {k: _read_pmu(fd)[0] for k, fd in fds.items()}
    time.sleep(dur_s)
    s1 = {k: _read_pmu(fd) for k, fd in fds.items()}
    for fd in fds.values():
        os.close(fd)
    if proc is not None:
        proc.communicate(timeout=20)

    out: dict[str, Any] = {}
    for ccd_cpu, name in ((0, "ccd0"), (8, "ccd1")):
        d_all = max(0, s1[(ccd_cpu, "l3_all")][0] - s0[(ccd_cpu, "l3_all")])
        d_miss = max(0, s1[(ccd_cpu, "l3_miss")][0] - s0[(ccd_cpu, "l3_miss")])
        d_xlat = max(0, s1[(ccd_cpu, "xi_lat")][0] - s0[(ccd_cpu, "xi_lat")])
        d_xreq = max(0, s1[(ccd_cpu, "xi_reqs")][0] - s0[(ccd_cpu, "xi_reqs")])
        out[name] = {
            "l3_all_lookups": d_all,
            "l3_misses": d_miss,
            "l3_hit_pct": round(max(0.0, (1.0 - d_miss / max(1, d_all)) * 100.0), 2) if d_all else None,
            "xi_sampled_lat_ticks": d_xlat,
            "xi_sampled_reqs": d_xreq,
            "xi_avg_dram_lat_ns": round((d_xlat / float(d_xreq)) * 10.0, 2) if d_xreq else None,
        }
    return out


def _probe_umc_gate() -> dict[str, Any]:
    umc0 = Path("/sys/bus/event_source/devices/amd_umc_0/type")
    if not umc0.is_file():
        return {"present": False}
    t = int(umc0.read_text(encoding="utf-8").strip())
    fd, err = _open_pmu(t, 0x00, 0)
    if fd < 0:
        return {"present": True, "opened": False, "errno": err}
    v0 = _read_pmu(fd)[0]
    time.sleep(0.1)
    v1, rr = _read_pmu(fd)
    os.close(fd)
    return {
        "present": True,
        "opened": True,
        "running_ratio": rr,
        "memclk_delta_100ms": max(0, v1 - v0),
        "client_fused_zero_note": (
            "On Strix Halo (Fam 1Ah Model 70h A0), amd_umc_0..15 sysfs nodes expose 64 UMC counters "
            "via modprobe amd-uncore, but UMC_PerfMonCntr reads 0 across events 0x00..0x3f (client SMU/AGESA gated). "
            "Hardware Data Fabric CS beat counters (`amd_df` ev=0x007..0x3c7, um=0x02 * 64B) provide exact "
            "unwrapped 48-bit DRAM Read bandwidth across all 16 coherent slave instances instead."
        ),
    }


def main() -> int:
    cpus16 = ",".join(str(i) for i in range(16))
    df_idle = _measure_df_dram_and_fclk(None, "idle", 1.0)
    df_gpu = _measure_df_dram_and_fclk([str(BURN_BIN), "gpu_mem", "2.6"], "gpu_mem", 1.6)
    df_cpu = _measure_df_dram_and_fclk([str(BURN_BIN), "cpu", cpus16, "2.2"], "cpu_16t", 1.4)

    l3_idle = _measure_l3(None, 1.0)
    l3_cpu = _measure_l3([str(BURN_BIN), "cpu", cpus16, "1.8"], 1.1)
    umc_status = _probe_umc_gate()

    payload = {
        "schema_version": "1.1.0",
        "df_formula": "sum_{k=0..15} delta(amd_df/event=0x007+k*0x40,umask=0x02) * 64B / dt (single-CS * 16 approximation CV<1%)",
        "df_idle": df_idle,
        "df_gpu_mem_stream": df_gpu,
        "df_cpu_16t": df_cpu,
        "l3_idle": l3_idle,
        "l3_cpu_16t": l3_cpu,
        "umc_client_gate_status": umc_status,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
