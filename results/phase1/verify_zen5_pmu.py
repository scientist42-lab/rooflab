#!/usr/bin/env python3
"""Live-silicon PMU verifier for AMD Strix Halo (Zen 5 Family 0x1A Model 0x70 + gfx1151).

Tests:
1) Core PMU generic + Zen 5 Family 1Ah raw events via perf_event_open(2) (pid=0, exclude_kernel=1)
   across 4 working-set tiers: L1D (16 KiB), L2 (512 KiB), L3 (16 MiB), DRAM (128 MiB)
   using a fixed-step pointer chase (same iteration count across all tiers!) so L1/L2/L3/DRAM
   scaling is immediately falsifiable.
2) Sysfs uncore / power / MSR / IOMMU / IBS PMU probes (pid=-1 and pid=0 for IBS) with live
   50 ms DRAM burst deltas, scale/unit parsing, and cpumask aggregation.
3) Power sensor cross-check: power/energy-pkg vs power_core/energy-core (16 cores) vs hwmon3 PPT.
4) ROCm GPU PMU inventory and live kernel dispatch measurement via rocprofv3 on gfx1151.
"""

from __future__ import annotations

import csv
import ctypes
import ctypes.util
import json
import mmap
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rooflab.perf_gate import PerfEventOpenCollector  # noqa: E402

SYS_PERF_EVENT_OPEN = 298  # x86_64 __NR_perf_event_open
PERF_TYPE_HARDWARE = 0
PERF_TYPE_RAW = 4
PERF_FLAG_FD_CLOEXEC = 1 << 3

PERF_COUNT_HW_CPU_CYCLES = 0
PERF_COUNT_HW_INSTRUCTIONS = 1
PERF_COUNT_HW_CACHE_REFERENCES = 2
PERF_COUNT_HW_CACHE_MISSES = 3
PERF_COUNT_HW_BRANCH_INSTRUCTIONS = 4
PERF_COUNT_HW_BRANCH_MISSES = 5

PERF_FORMAT_TOTAL_TIME_ENABLED = 1 << 0
PERF_FORMAT_TOTAL_TIME_RUNNING = 1 << 1


class PerfEventAttr(ctypes.Structure):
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
        ("aux_sample_size", ctypes.c_uint32),
        ("__reserved_3", ctypes.c_uint32),
        ("sig_data", ctypes.c_uint64),
    ]


class PerfEventMmapPage(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint32),
        ("compat_version", ctypes.c_uint32),
        ("lock", ctypes.c_uint32),
        ("index", ctypes.c_uint32),
        ("offset", ctypes.c_int64),
        ("time_enabled", ctypes.c_uint64),
        ("time_running", ctypes.c_uint64),
        ("capabilities", ctypes.c_uint64),
    ]


LIBC = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)


def perf_event_open(attr: PerfEventAttr, pid: int, cpu: int, group_fd: int, flags: int) -> tuple[int, int]:
    ctypes.set_errno(0)
    fd = LIBC.syscall(
        ctypes.c_long(SYS_PERF_EVENT_OPEN),
        ctypes.byref(attr),
        ctypes.c_int(pid),
        ctypes.c_int(cpu),
        ctypes.c_int(group_fd),
        ctypes.c_ulong(flags),
    )
    err = ctypes.get_errno()
    return int(fd), int(err)


def make_core_attr(ev_type: int, config: int, disabled: bool = True) -> PerfEventAttr:
    attr = PerfEventAttr()
    attr.type = ev_type
    attr.size = ctypes.sizeof(PerfEventAttr)
    attr.config = config
    attr.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING
    # bits: 0=disabled, 5=exclude_kernel, 6=exclude_hv
    attr.flags = (1 if disabled else 0) | (1 << 5) | (1 << 6)
    return attr


def compile_canary_lib(c_path: Path, so_path: Path) -> None:
    code = r"""
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>

void build_chase(uint32_t * buf, size_t n_nodes, size_t stride_u32) {
    uint32_t * perm = (uint32_t *)malloc(n_nodes * sizeof(uint32_t));
    for (size_t i = 0; i < n_nodes; ++i) perm[i] = (uint32_t)i;
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    for (size_t i = n_nodes - 1; i > 0; --i) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        size_t j = (size_t)((s >> 32) % i);
        uint32_t tmp = perm[i];
        perm[i] = perm[j];
        perm[j] = tmp;
    }
    for (size_t i = 0; i + 1 < n_nodes; ++i) {
        buf[perm[i] * stride_u32] = perm[i + 1] * (uint32_t)stride_u32;
    }
    buf[perm[n_nodes - 1] * stride_u32] = perm[0] * (uint32_t)stride_u32;
    free(perm);
}

uint64_t run_chase(const uint32_t * buf, uint64_t steps) {
    uint32_t idx = 0;
    uint64_t sum = 0;
    for (uint64_t i = 0; i < steps; ++i) {
        idx = buf[idx];
        sum += idx;
    }
    return sum;
}

uint64_t run_dram_burst(const uint64_t * buf, size_t n_u64, uint64_t passes) {
    uint64_t sum = 0;
    for (uint64_t p = 0; p < passes; ++p) {
        for (size_t i = 0; i < n_u64; i += 8) {
            sum += buf[i];
        }
    }
    return sum;
}
"""
    c_path.write_text(code)
    subprocess.run(["gcc", "-O3", "-shared", "-fPIC", str(c_path), "-o", str(so_path)], check=True)


def amd_raw_config(event: int, umask: int, unit_mask_hi: int = 0) -> int:
    ev_lo = event & 0xFF
    ev_hi = (event >> 8) & 0xF
    return ev_lo | ((umask & 0xFF) << 8) | (ev_hi << 32)


def measure_group_on_tier(
    lib: ctypes.CDLL,
    buf_ptr: ctypes.c_void_p,
    steps: int,
    events: list[tuple[str, int, int]],
) -> list[dict[str, Any]]:
    fds: list[int] = []
    errs: list[int] = []
    cap_rdpmc_list: list[bool] = []
    for _, etype, cfg in events:
        attr = make_core_attr(etype, cfg, disabled=False)
        fd, err = perf_event_open(attr, 0, -1, -1, PERF_FLAG_FD_CLOEXEC)
        cap_rdpmc = False
        if fd >= 0:
            try:
                mm = mmap.mmap(fd, os.sysconf("SC_PAGESIZE"), prot=mmap.PROT_READ, flags=mmap.MAP_SHARED)
                hdr = PerfEventMmapPage.from_buffer_copy(mm[: ctypes.sizeof(PerfEventMmapPage)])
                cap_rdpmc = bool(hdr.capabilities & (1 << 1))
                mm.close()
            except Exception:
                cap_rdpmc = False
        fds.append(fd)
        errs.append(err)
        cap_rdpmc_list.append(cap_rdpmc)

    before_vals: list[tuple[int, int, int] | None] = []
    for fd in fds:
        if fd >= 0:
            raw0 = os.read(fd, 24)
            before_vals.append((
                int.from_bytes(raw0[0:8], "little"),
                int.from_bytes(raw0[8:16], "little"),
                int.from_bytes(raw0[16:24], "little"),
            ))
        else:
            before_vals.append(None)

    t0 = time.perf_counter()
    sink = lib.run_chase(buf_ptr, ctypes.c_uint64(steps))
    dt = time.perf_counter() - t0
    _ = sink

    out: list[dict[str, Any]] = []
    for (name, etype, cfg), fd, err, rdpmc, b0 in zip(events, fds, errs, cap_rdpmc_list, before_vals):
        rec: dict[str, Any] = {
            "name": name,
            "type": etype,
            "config_hex": hex(cfg),
            "opened": fd >= 0,
            "errno": err,
            "cap_user_rdpmc": rdpmc,
            "val": None,
            "enabled_ns": None,
            "running_ns": None,
            "running_ratio": None,
            "dt_s": round(dt, 4),
        }
        if fd >= 0:
            raw = os.read(fd, 24)
            os.close(fd)
            if len(raw) == 24 and b0 is not None:
                v1, en1, rn1 = (
                    int.from_bytes(raw[0:8], "little"),
                    int.from_bytes(raw[8:16], "little"),
                    int.from_bytes(raw[16:24], "little"),
                )
                v0, en0, rn0 = b0
                en = max(0, en1 - en0)
                rn = max(0, rn1 - rn0)
                rec["val"] = max(0, v1 - v0)
                rec["enabled_ns"] = en
                rec["running_ns"] = rn
                rec["running_ratio"] = round(rn / en, 4) if en > 0 else 0.0
        out.append(rec)
    return out


def parse_cpumask(text: str) -> list[int]:
    cpus: list[int] = []
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            cpus.extend(range(int(lo_s), int(hi_s) + 1))
        else:
            cpus.append(int(part))
    return cpus


def parse_sysfs_event_spec(spec: str) -> int:
    cfg = 0
    for tok in spec.split(","):
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        k = k.strip()
        v_s = v.strip()
        v_int = int(v_s, 16) if v_s.startswith("0x") else int(v_s)
        if k == "event":
            cfg |= (v_int & 0xFF) | (((v_int >> 8) & 0xF) << 32)
        elif k == "csource":
            cfg |= v_int & 0xFF
        elif k == "umask":
            cfg |= (v_int & 0xFF) << 8
    return cfg


def probe_sysfs_pmus(lib: ctypes.CDLL, dram_buf_ptr: ctypes.c_void_p, dram_bytes: int) -> list[dict[str, Any]]:
    root = Path("/sys/bus/event_source/devices")
    results: list[dict[str, Any]] = []
    preferred_iommu = [
        "mem_trans_total",
        "mem_iommu_tlb_pte_hit",
        "mem_iommu_tlb_pte_mis",
        "mem_iommu_tlb_pde_hit",
        "mem_iommu_tlb_pde_mis",
        "page_tbl_read_tot",
        "cmd_processed",
        "tlb_inv",
    ]
    n_u64 = dram_bytes // 8

    for pmu_dir in sorted(root.iterdir()):
        if not pmu_dir.is_dir():
            continue
        name = pmu_dir.name
        if name in ("software", "tracepoint", "kprobe", "uprobe", "breakpoint"):
            continue
        type_p = pmu_dir / "type"
        if not type_p.exists():
            continue
        pmu_type = int(type_p.read_text().strip())
        cpumask_p = pmu_dir / "cpumask"
        if cpumask_p.exists() and cpumask_p.read_text().strip():
            cpumask_raw = cpumask_p.read_text().strip()
            cpus = parse_cpumask(cpumask_raw)
        else:
            cpumask_raw = "(none)"
            cpus = [0]

        events_dir = pmu_dir / "events"
        ev_names = sorted(
            p.name for p in events_dir.iterdir() if not p.name.endswith((".scale", ".unit"))
        ) if events_dir.exists() else []
        probes: list[dict[str, Any]] = []

        if ev_names:
            if name == "amd_iommu_0":
                selected = [e for e in preferred_iommu if e in ev_names]
                for e in ev_names:
                    if len(selected) >= 10:
                        break
                    if e not in selected:
                        selected.append(e)
            else:
                selected = ev_names[:10]

            for ename in selected:
                spec = (events_dir / ename).read_text().strip()
                cfg = parse_sysfs_event_spec(spec)
                scale_p = events_dir / f"{ename}.scale"
                unit_p = events_dir / f"{ename}.unit"
                scale = float(scale_p.read_text().strip()) if scale_p.exists() else 1.0
                unit = unit_p.read_text().strip() if unit_p.exists() else ""

                fds: list[int] = []
                v0s: list[int] = []
                last_err = 0
                for cpu in cpus:
                    attr = PerfEventAttr()
                    attr.type = pmu_type
                    attr.size = ctypes.sizeof(PerfEventAttr)
                    attr.config = cfg
                    fd, err = perf_event_open(attr, -1, cpu, -1, PERF_FLAG_FD_CLOEXEC)
                    if fd >= 0:
                        raw0 = os.read(fd, 8)
                        if len(raw0) == 8:
                            fds.append(fd)
                            v0s.append(int.from_bytes(raw0, "little"))
                        else:
                            os.close(fd)
                    else:
                        last_err = err

                opened = len(fds) > 0
                delta: int | None = None
                dt_s: float | None = None
                scaled_val: float | None = None
                watts: float | None = None

                if opened:
                    t0 = time.perf_counter()
                    # Run at least 50 ms of active DRAM + CPU work so power/msr/iommu counters tick cleanly
                    acc = 0
                    while (time.perf_counter() - t0) < 0.055:
                        acc += int(lib.run_dram_burst(dram_buf_ptr, ctypes.c_size_t(n_u64), ctypes.c_uint64(1)))
                    dt_s = time.perf_counter() - t0
                    _ = acc
                    total_delta = 0
                    for fd, v0 in zip(fds, v0s):
                        raw1 = os.read(fd, 8)
                        os.close(fd)
                        if len(raw1) == 8:
                            v1 = int.from_bytes(raw1, "little")
                            if v1 >= v0:
                                total_delta += v1 - v0
                    delta = total_delta
                    scaled_val = total_delta * scale
                    if unit == "Joules" and dt_s > 0.0:
                        watts = round(scaled_val / dt_s, 3)

                probes.append({
                    "event": ename,
                    "spec": spec,
                    "config_hex": hex(cfg),
                    "opened_pid_neg1": opened,
                    "errno": 0 if opened else last_err,
                    "cpus_opened": len(fds),
                    "cpumask_total": len(cpus),
                    "delta": delta,
                    "dt_s": round(dt_s, 4) if dt_s is not None else None,
                    "scale": scale,
                    "unit": unit,
                    "scaled_value": round(scaled_val, 6) if scaled_val is not None else None,
                    "watts": watts,
                })

        elif name.startswith("ibs_"):
            ibs_configs = (
                [("ibs_fetch_rand", "rand_en=1 (bit 57)", 1 << 57)]
                if name == "ibs_fetch"
                else [
                    ("ibs_op_cycles", "cnt_ctl=0 (cycles)", 0),
                    ("ibs_op_uops", "cnt_ctl=1 (uops, bit 19)", 1 << 19),
                ]
            )
            for label, spec_desc, cfg in ibs_configs:
                for mode_name, pid_arg, cpu_arg in [("pid_neg1_cpu0", -1, 0), ("pid0_cpu_neg1", 0, -1)]:
                    attr = PerfEventAttr()
                    attr.type = pmu_type
                    attr.size = ctypes.sizeof(PerfEventAttr)
                    attr.config = cfg
                    attr.sample_period = 50000
                    # For per-process mode, exclude_kernel/hv optional, keep clean
                    if pid_arg == 0:
                        attr.flags = (1 << 5) | (1 << 6)
                    fd, err = perf_event_open(attr, pid_arg, cpu_arg, -1, PERF_FLAG_FD_CLOEXEC)
                    opened = fd >= 0
                    if fd >= 0:
                        os.close(fd)
                    probes.append({
                        "event": f"{label}_{mode_name}",
                        "spec": f"{spec_desc}, sample_period=50000",
                        "config_hex": hex(cfg),
                        "mode": mode_name,
                        "opened": opened,
                        "errno": err,
                    })

        results.append({
            "pmu": name,
            "type": pmu_type,
            "cpumask": cpumask_raw,
            "events_count": len(ev_names),
            "probes": probes,
        })
    return results


def read_hwmon_ppt_w() -> float | None:
    p = Path("/sys/class/drm/card1/device/hwmon/hwmon3/power1_average")
    try:
        uw = int(p.read_text().strip())
        return round(uw / 1e6, 2)
    except (OSError, ValueError):
        return None


def probe_power_cross_check(lib: ctypes.CDLL, dram_buf_ptr: ctypes.c_void_p, dram_bytes: int) -> dict[str, Any]:
    n_u64 = dram_bytes // 8
    col = PerfEventOpenCollector(include_hw=False, include_uncore_imc=False, include_power_pmu=True)
    ok = col.open()
    ppt_samples: list[float] = []
    t0 = time.perf_counter()
    acc = 0
    try:
        while (time.perf_counter() - t0) < 0.25:
            acc += int(lib.run_dram_burst(dram_buf_ptr, ctypes.c_size_t(n_u64), ctypes.c_uint64(1)))
            ppt = read_hwmon_ppt_w()
            if ppt is not None:
                ppt_samples.append(ppt)
        dt = time.perf_counter() - t0
        summary = col.read_summary(wall_s=dt)
    finally:
        col.close()
    _ = acc
    return {
        "collector_opened": ok,
        "wall_s": round(dt, 4),
        "rapl_pkg_w": summary.get("rapl_avg_watts"),
        "rapl_core_sum_w": summary.get("rapl_core_watts"),
        "hwmon3_ppt_mean_w": round(statistics.fmean(ppt_samples), 2) if ppt_samples else None,
        "hwmon3_ppt_samples": len(ppt_samples),
        "caveat": "hwmon3 power1_average (PPT) measures full APU socket package power (CPU + GPU + SoC), comparable to power/energy-pkg; power_core/energy-core sums all 16 physical Zen 5 cores.",
    }


def probe_gpu_pmus() -> dict[str, Any]:
    rocprof = shutil.which("rocprofv3")
    if not rocprof:
        return {"available": False, "error": "rocprofv3_not_found"}

    list_res = subprocess.run([rocprof, "--list-avail"], capture_output=True, text=True, timeout=15, check=False)
    lines = list_res.stdout.splitlines() + list_res.stderr.splitlines()

    total_entries = 0
    non_constant_counters: list[dict[str, str]] = []
    blocks: dict[str, int] = {}
    cur: dict[str, str] = {}

    def _flush() -> None:
        nonlocal total_entries
        if "Counter_Name" not in cur:
            return
        total_entries += 1
        desc = cur.get("Description", "")
        if "Constant value" not in desc:
            blk = cur.get("Block", "") or ("DERIVED" if "Expression" in cur else "HW")
            blocks[blk] = blocks.get(blk, 0) + 1
            non_constant_counters.append({
                "name": cur["Counter_Name"],
                "block": blk,
                "description": desc,
                "expression": cur.get("Expression", ""),
            })

    for line in lines:
        if ":" in line:
            k, v = line.split(":", 1)
            k_s = k.strip()
            v_s = v.strip()
            if k_s == "Counter_Name":
                _flush()
                cur = {"Counter_Name": v_s}
            elif k_s in ("Block", "Description", "Expression"):
                cur[k_s] = v_s
    _flush()

    hip_src = Path("/tmp/hip_pmu_probe.cpp")
    hip_bin = Path("/tmp/hip_pmu_probe")
    hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
    out_dir = Path("/tmp/rocprof_pmu_verify")
    shutil.rmtree(out_dir, ignore_errors=True)
    live_probe: dict[str, Any] = {"ran": False, "passes": []}

    hip_code = r"""#include <hip/hip_runtime.h>
#include <cstdio>

__global__ void sum_read_kernel(const float * buf, float * out, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && (idx & 63U) == 0U) {
        atomicAdd(out, buf[idx]);
    }
}

int main() {
    const size_t n = 4ULL * 1024 * 1024; // 16 MiB
    float * d_buf = nullptr;
    float * d_out = nullptr;
    if (hipMalloc(&d_buf, n * sizeof(float)) != hipSuccess) return 2;
    if (hipMalloc(&d_out, sizeof(float)) != hipSuccess) return 2;
    if (hipMemset(d_buf, 0, n * sizeof(float)) != hipSuccess) return 3;
    if (hipMemset(d_out, 0, sizeof(float)) != hipSuccess) return 3;
    hipLaunchKernelGGL(sum_read_kernel, dim3((n + 255) / 256), dim3(256), 0, 0, d_buf, d_out, n);
    if (hipDeviceSynchronize() != hipSuccess) return 4;
    float h_out = 0.0f;
    if (hipMemcpy(&h_out, d_out, sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) return 5;
    std::printf("OK out=%.1f\n", h_out);
    (void)hipFree(d_buf);
    (void)hipFree(d_out);
    return 0;
}
"""
    if Path(hipcc).exists():
        hip_src.write_text(hip_code)
        comp = subprocess.run(
            [hipcc, "-O2", "--offload-arch=gfx1151", str(hip_src), "-o", str(hip_bin)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if comp.returncode == 0 and hip_bin.exists():
            pmc_passes = [
                ("pass_sq_gl2c", ["SQ_WAVES", "SQ_INSTS_VALU", "GL2C_HIT", "GL2C_MISS"]),
                ("pass_fetch_size", ["FETCH_SIZE"]),
                ("pass_write_grbm", ["WRITE_SIZE", "GRBM_COUNT", "GRBM_GUI_ACTIVE"]),
            ]
            merged_kernels: dict[str, dict[str, float]] = {}
            all_csvs: list[str] = []
            total_rows = 0
            for pass_name, pmcs in pmc_passes:
                pass_dir = out_dir / pass_name
                pass_dir.mkdir(parents=True, exist_ok=True)
                cmd = [
                    rocprof,
                    "--pmc",
                    *pmcs,
                    "--output-format",
                    "csv",
                    "--output-directory",
                    str(pass_dir),
                    "--",
                    str(hip_bin),
                ]
                try:
                    run_res = subprocess.run(cmd, capture_output=True, text=True, timeout=12, check=False)
                    rc = run_res.returncode
                    err_tail = run_res.stderr.splitlines()[-8:] if rc != 0 else []
                except subprocess.TimeoutExpired:
                    rc = 124
                    err_tail = ["timeout_12s"]
                csv_files = sorted(pass_dir.rglob("*counter*.csv"))
                pass_rows = 0
                pass_vals: dict[str, dict[str, list[float]]] = {}
                for cf in csv_files:
                    all_csvs.append(cf.name)
                    with cf.open("r", encoding="utf-8", errors="ignore") as f:
                        reader = csv.DictReader(f)
                        for row in reader:
                            pass_rows += 1
                            total_rows += 1
                            kname = (row.get("Kernel_Name") or row.get("KernelName") or "unknown").strip()
                            cname = (row.get("Counter_Name") or "").strip()
                            cval = row.get("Counter_Value")
                            if cname and cval is not None:
                                try:
                                    val = float(cval)
                                except ValueError:
                                    continue
                                pass_vals.setdefault(kname, {}).setdefault(cname, []).append(val)
                for kname, cmap in pass_vals.items():
                    dst = merged_kernels.setdefault(kname, {})
                    for cname, vals in cmap.items():
                        if vals:
                            dst[cname] = round(float(statistics.median(vals)), 3)
                live_probe["passes"].append({
                    "pass": pass_name,
                    "pmcs": pmcs,
                    "returncode": rc,
                    "rows": pass_rows,
                    "stderr_tail": err_tail,
                })
            kernel_summary = [
                {"kernel_name": kname, "counters": dict(sorted(cdict.items()))}
                for kname, cdict in sorted(merged_kernels.items(), key=lambda kv: kv[1].get("SQ_WAVES", 0.0), reverse=True)
            ]
            live_probe.update({
                "ran": True,
                "target": "hip_pmu_probe (gfx1151 1-dispatch 16 MiB kernel)",
                "returncode": max((p["returncode"] for p in live_probe["passes"]), default=0),
                "raw_counter_rows": total_rows,
                "csv_files": all_csvs,
                "kernels": kernel_summary,
                "multi_pass_note": "gfx1151 GL2C has 4 hardware PMCs per pass; FETCH_SIZE expands to 4 GL2C counters alone, so simultaneous collection with extra GL2C counters returns rocprofiler error 38 and must be split into passes.",
            })
        else:
            live_probe = {"ran": False, "error": f"hipcc_failed rc={comp.returncode}", "stderr_tail": comp.stderr.splitlines()[-8:]}

    shutil.rmtree(out_dir, ignore_errors=True)
    hip_src.unlink(missing_ok=True)
    hip_bin.unlink(missing_ok=True)

    return {
        "available": True,
        "tool": rocprof,
        "total_list_avail_entries": total_entries,
        "non_constant_counter_count": len(non_constant_counters),
        "non_constant_blocks": blocks,
        "non_constant_counter_names": [c["name"] for c in non_constant_counters],
        "live_probe": live_probe,
    }


def main() -> None:
    tmp_c = Path("/tmp/zen5_chase.c")
    tmp_so = Path("/tmp/zen5_chase.so")
    compile_canary_lib(tmp_c, tmp_so)
    lib = ctypes.CDLL(str(tmp_so))
    lib.build_chase.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
    lib.run_chase.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.run_chase.restype = ctypes.c_uint64
    lib.run_dram_burst.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint64]
    lib.run_dram_burst.restype = ctypes.c_uint64

    tiers = [
        ("L1D_16KiB", 16 * 1024),
        ("L2_512KiB", 512 * 1024),
        ("L3_16MiB", 16 * 1024 * 1024),
        ("DRAM_128MiB", 128 * 1024 * 1024),
    ]
    steps = 2_000_000

    groups = {
        "grp_generic_a": [
            ("CPU_CYCLES", PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES),
            ("INSTRUCTIONS", PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS),
            ("CACHE_REFERENCES", PERF_TYPE_HARDWARE, PERF_COUNT_HW_CACHE_REFERENCES),
            ("CACHE_MISSES", PERF_TYPE_HARDWARE, PERF_COUNT_HW_CACHE_MISSES),
            ("BRANCH_MISSES", PERF_TYPE_HARDWARE, PERF_COUNT_HW_BRANCH_MISSES),
        ],
        "grp_zen5_a_tlb_l2": [
            ("CPU_CYCLES", PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES),
            ("LS_DMND_FILLS_ANY", PERF_TYPE_RAW, amd_raw_config(0x043, 0xFF)),
            ("LS_L1_DTLB_MISS_ALL", PERF_TYPE_RAW, amd_raw_config(0x045, 0xFF)),
            ("LS_L1_DTLB_MISS_L2_MISS", PERF_TYPE_RAW, amd_raw_config(0x045, 0xF0)),
            ("L2_CACHE_REQ_IC_DC_MISS", PERF_TYPE_RAW, amd_raw_config(0x064, 0x09)),
        ],
        "grp_zen5_b_fills": [
            ("CPU_CYCLES", PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES),
            ("LS_ANY_FILLS_L2", PERF_TYPE_RAW, amd_raw_config(0x044, 0x01)),
            ("LS_ANY_FILLS_L3_CCX", PERF_TYPE_RAW, amd_raw_config(0x044, 0x02)),
            ("LS_ANY_FILLS_DRAM_NEAR", PERF_TYPE_RAW, amd_raw_config(0x044, 0x08)),
            ("LS_ANY_FILLS_DRAM_ALL", PERF_TYPE_RAW, amd_raw_config(0x044, 0x48)),
        ],
        "grp_zen5_c_exec_dispatch": [
            ("CPU_CYCLES", PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES),
            ("EX_RET_OPS", PERF_TYPE_RAW, amd_raw_config(0x0C1, 0x00)),
            ("STALLED_FE_SYSFS", PERF_TYPE_RAW, amd_raw_config(0x0A9, 0x00)),
            ("DE_NO_DISPATCH_BACKEND", PERF_TYPE_RAW, amd_raw_config(0x1A0, 0x1E)),
            ("L2_CACHE_REQ_DC_HIT", PERF_TYPE_RAW, amd_raw_config(0x064, 0x70)),
        ],
        "grp_zen5_d_extra": [
            ("LS_DISPATCH_LD_ST", PERF_TYPE_RAW, amd_raw_config(0x029, 0x07)),
            ("LS_RETIRED_LOADS", PERF_TYPE_RAW, amd_raw_config(0x029, 0x01)),
            ("L2_PF_HIT_L2", PERF_TYPE_RAW, amd_raw_config(0x070, 0xFF)),
            ("L2_PF_HIT_L3", PERF_TYPE_RAW, amd_raw_config(0x071, 0xFF)),
            ("L2_PF_MISS_L2_L3", PERF_TYPE_RAW, amd_raw_config(0x072, 0xFF)),
        ],
    }

    tier_results: dict[str, Any] = {}
    dram_buf_ref: Any = None
    dram_buf_ptr = ctypes.c_void_p(0)
    dram_bytes = 128 * 1024 * 1024

    for tname, tbytes in tiers:
        stride_u32 = 16  # 64B cacheline stride
        n_nodes = tbytes // 64
        buf = (ctypes.c_uint32 * (tbytes // 4))()
        buf_ptr = ctypes.cast(buf, ctypes.c_void_p)
        lib.build_chase(buf_ptr, ctypes.c_size_t(n_nodes), ctypes.c_size_t(stride_u32))
        _ = lib.run_chase(buf_ptr, ctypes.c_uint64(min(steps, n_nodes * 4)))
        g_res: dict[str, Any] = {}
        for gname, evs in groups.items():
            g_res[gname] = measure_group_on_tier(lib, buf_ptr, steps, evs)
        tier_results[tname] = g_res
        if tname == "DRAM_128MiB":
            dram_buf_ref = buf
            dram_buf_ptr = buf_ptr

    print("=== CORE PMU VERIFICATION ACROSS 2M POINTER-CHASE STEPS ===", flush=True)
    for gname in groups:
        print(f"\n[{gname}]")
        evs = groups[gname]
        for idx, (ename, _, _) in enumerate(evs):
            row_vals = []
            for tname, _ in tiers:
                r = tier_results[tname][gname][idx]
                row_vals.append(f"{tname}={r['val']} (rr={r['running_ratio']}, rdpmc={r['cap_user_rdpmc']}, err={r['errno']})")
            print(f"  {ename:24s}: " + " | ".join(row_vals))

    sysfs_pmus = probe_sysfs_pmus(lib, dram_buf_ptr, dram_bytes)
    print("\n=== SYSFS UNCORE / POWER / MSR / IOMMU / IBS PMUS ===", flush=True)
    for item in sysfs_pmus:
        print(f"  {item['pmu']:14s} (type={item['type']}, cpumask={item['cpumask']}, events={item['events_count']})")
        for p in item["probes"]:
            print(f"    {p}")

    pwr_check = probe_power_cross_check(lib, dram_buf_ptr, dram_bytes)
    print("\n=== POWER SENSOR CROSS-CHECK ===", flush=True)
    print(" ", pwr_check)
    _ = dram_buf_ref

    gpu_pmu = probe_gpu_pmus()
    print("\n=== GPU PMU (gfx1151 via rocprofv3) ===", flush=True)
    print(f"  available={gpu_pmu.get('available')}, non_const={gpu_pmu.get('non_constant_counter_count')}, blocks={gpu_pmu.get('non_constant_blocks')}")
    lp = gpu_pmu.get("live_probe", {})
    print(f"  live_probe rc={lp.get('returncode')}, rows={lp.get('raw_counter_rows')}, kernels={len(lp.get('kernels', []))}")

    rocm_tools = {t: shutil.which(t) for t in ("rocprofv3", "rocprof", "rocprof-sys", "rocprof-compute", "amd-smi", "rocm-smi")}
    paranoid = int(Path("/proc/sys/kernel/perf_event_paranoid").read_text().strip())
    out_payload = {
        "cpu": "AMD RYZEN AI MAX+ 395 (Family 0x1A, Model 0x70, Zen 5)",
        "gpu": "AMD Radeon 8060S Graphics (gfx1151, RDNA 3.5)",
        "perf_event_paranoid": paranoid,
        "steps_per_tier": steps,
        "tiers": tier_results,
        "sysfs_pmus": sysfs_pmus,
        "absent_uncore_pmus": ["amd_df", "amd_l3", "amd_umc"],
        "power_cross_check": pwr_check,
        "gpu_pmu_tools": rocm_tools,
        "gpu_pmu_rocprofv3": gpu_pmu,
    }
    out_path = Path(__file__).resolve().parent / "strix_halo_pmu_table.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_payload, indent=2))
    print(f"\nSaved {out_path}", flush=True)
    tmp_c.unlink(missing_ok=True)
    tmp_so.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
