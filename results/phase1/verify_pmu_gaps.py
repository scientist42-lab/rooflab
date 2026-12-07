#!/usr/bin/env python3
"""Verify the 5 remaining PMU gaps on AMD Strix Halo (gfx1151 + Zen 5 Family 0x1A Model 0x70).

Gaps covered:
1) amd_iommu_0 counters under real GPU GTT DMA traffic (iommu=pt verification).
2) ibs_fetch & ibs_op live mmap ring-buffer PERF_RECORD_SAMPLE delivery check.
3) Controlled dTLB 4 KiB (MADV_NOHUGEPAGE) vs 2 MiB (MADV_HUGEPAGE) chase with AnonHugePages check.
4) Heavy GPU load (~100-140 W): power/energy-pkg vs hwmon3 PPT vs power_core/energy-core.
5) Expanded gfx1151 rocprofv3 LLM counters (with auto-split fallback) + Vulkan RADV PMU extension check.
"""

from __future__ import annotations

import csv
import ctypes
import ctypes.util
import fcntl
import json
import mmap
import os
import shutil
import statistics
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rooflab.perf_gate import PerfEventOpenCollector  # noqa: E402

PHASE1_DIR = REPO_ROOT / "results" / "phase1"
SYS_PERF_EVENT_OPEN = 298
PERF_TYPE_HARDWARE = 0
PERF_TYPE_RAW = 4
PERF_FLAG_FD_CLOEXEC = 1 << 3
PERF_SAMPLE_IP = 1 << 0
PERF_SAMPLE_RAW = 1 << 10
PERF_RECORD_SAMPLE = 9
PERF_FORMAT_TOTAL_TIME_ENABLED = 1 << 0
PERF_FORMAT_TOTAL_TIME_RUNNING = 1 << 1
PERF_EVENT_IOC_ENABLE = 0x2400
PERF_EVENT_IOC_DISABLE = 0x2401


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
    return int(fd), int(ctypes.get_errno())


def read_hwmon_ppt_w() -> float | None:
    try:
        return round(int(Path("/sys/class/drm/card1/device/hwmon/hwmon3/power1_average").read_text().strip()) / 1e6, 2)
    except (OSError, ValueError):
        return None


def read_gpu_busy_pct() -> int | None:
    try:
        return int(Path("/sys/class/drm/card1/device/gpu_busy_percent").read_text().strip())
    except (OSError, ValueError):
        return None


def probe_gap1_iommu_gpu_dma() -> dict[str, Any]:
    iommu_dir = Path("/sys/bus/event_source/devices/amd_iommu_0")
    pmu_type = int((iommu_dir / "type").read_text().strip())
    events = [
        ("mem_pass_untrans", 0x01),
        ("mem_pass_pretrans", 0x02),
        ("mem_pass_excl", 0x03),
        ("mem_trans_total", 0x05),
        ("mem_iommu_tlb_pte_hit", 0x06),
        ("mem_iommu_tlb_pte_mis", 0x07),
        ("page_tbl_read_tot", 0x0C),
        ("tlb_inv", 0x13),
    ]
    hip_src = Path("/tmp/hip_gtt_dma.cpp")
    hip_bin = Path("/tmp/hip_gtt_dma")
    hip_code = r"""#include <hip/hip_runtime.h>
#include <cstdio>

__global__ void rw_kernel(const float * src, float * dst, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = src[idx] + 1.0f;
}

int main() {
    const size_t n = 64ULL * 1024 * 1024; // 256 MiB
    float * h_pin = nullptr;
    float * d_dev = nullptr;
    if (hipHostMalloc(&h_pin, n * sizeof(float)) != hipSuccess) return 2;
    if (hipMalloc(&d_dev, n * sizeof(float)) != hipSuccess) return 2;
    for (size_t i = 0; i < n; i += 1024) h_pin[i] = 1.0f;
    for (int iter = 0; iter < 4; ++iter) {
        if (hipMemcpy(d_dev, h_pin, n * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) return 3;
        hipLaunchKernelGGL(rw_kernel, dim3((n + 255) / 256), dim3(256), 0, 0, h_pin, d_dev, n);
        if (hipMemcpy(h_pin, d_dev, n * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) return 4;
    }
    if (hipDeviceSynchronize() != hipSuccess) return 5;
    std::printf("GTT_DMA_OK %.1f\n", h_pin[0]);
    (void)hipFree(d_dev);
    (void)hipHostFree(h_pin);
    return 0;
}
"""
    hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
    hip_src.write_text(hip_code)
    comp = subprocess.run([hipcc, "-O2", "--offload-arch=gfx1151", str(hip_src), "-o", str(hip_bin)], capture_output=True, text=True, timeout=30, check=False)
    if comp.returncode != 0:
        hip_src.unlink(missing_ok=True)
        return {"ok": False, "error": f"hipcc failed rc={comp.returncode}: {comp.stderr[-300:]}"}

    fds: list[tuple[str, int, int, int, int]] = []
    for name, csrc in events:
        attr = PerfEventAttr()
        attr.type = pmu_type
        attr.size = ctypes.sizeof(PerfEventAttr)
        attr.config = csrc
        fd, err = perf_event_open(attr, -1, 0, -1, PERF_FLAG_FD_CLOEXEC)
        v0 = int.from_bytes(os.read(fd, 8), "little") if fd >= 0 else 0
        fds.append((name, csrc, fd, err, v0))

    run_res = subprocess.run([str(hip_bin)], capture_output=True, text=True, timeout=30, check=False)
    out_events = []
    for name, csrc, fd, err, v0 in fds:
        delta = None
        if fd >= 0:
            v1 = int.from_bytes(os.read(fd, 8), "little")
            os.close(fd)
            delta = max(0, v1 - v0)
        out_events.append({
            "event": name,
            "csource": hex(csrc),
            "opened": fd >= 0,
            "errno": err,
            "delta": delta,
        })

    hip_src.unlink(missing_ok=True)
    hip_bin.unlink(missing_ok=True)
    return {
        "ok": run_res.returncode == 0,
        "dma_stdout": run_res.stdout.strip(),
        "kernel_cmdline": Path("/proc/cmdline").read_text().strip(),
        "events": out_events,
    }


def probe_gap2_ibs_samples() -> dict[str, Any]:
    page_sz = os.sysconf("SC_PAGESIZE")
    ring_pages = 16
    mmap_len = (1 + ring_pages) * page_sz
    prev_aff = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {0})

    ibs_targets = [
        ("ibs_fetch", int(Path("/sys/bus/event_source/devices/ibs_fetch/type").read_text().strip()), 1 << 57, "rand_en=1"),
        ("ibs_op", int(Path("/sys/bus/event_source/devices/ibs_op/type").read_text().strip()), 0, "cnt_ctl=0 (cycles)"),
    ]
    results = []
    try:
        for name, pmu_type, cfg, desc in ibs_targets:
            attr = PerfEventAttr()
            attr.type = pmu_type
            attr.size = ctypes.sizeof(PerfEventAttr)
            attr.config = cfg
            attr.sample_period = 50000
            attr.sample_type = PERF_SAMPLE_IP | PERF_SAMPLE_RAW
            attr.flags = 1  # disabled=1
            fd, err = perf_event_open(attr, -1, 0, -1, PERF_FLAG_FD_CLOEXEC)
            if fd < 0:
                results.append({"pmu": name, "spec": desc, "opened": False, "errno": err})
                continue

            mm = mmap.mmap(fd, mmap_len, prot=mmap.PROT_READ | mmap.PROT_WRITE, flags=mmap.MAP_SHARED)
            try:
                fcntl.ioctl(fd, PERF_EVENT_IOC_ENABLE, 0)
                t0 = time.perf_counter()
                x = 1
                while (time.perf_counter() - t0) < 0.12:
                    for j in range(1000):
                        x = (x * 1664525 + 1013904223 + j) & 0xFFFFFFFF
                fcntl.ioctl(fd, PERF_EVENT_IOC_DISABLE, 0)
                _ = x

                data_head = struct.unpack_from("<Q", mm, 1024)[0]
                data_offset = struct.unpack_from("<Q", mm, 1040)[0] or page_sz
                data_size = struct.unpack_from("<Q", mm, 1048)[0] or (ring_pages * page_sz)
                pos = 0
                n_records = 0
                n_samples = 0
                sample_raw_sizes: list[int] = []
                limit = min(data_head, data_size)
                while pos + 8 <= limit:
                    rec_type, rec_misc, rec_size = struct.unpack_from("<IHH", mm, data_offset + (pos % data_size))
                    if rec_size < 8 or pos + rec_size > limit:
                        break
                    n_records += 1
                    if rec_type == PERF_RECORD_SAMPLE:
                        n_samples += 1
                        if rec_size >= 20:
                            # layout: 8B header + 8B IP + 4B raw_size
                            raw_sz = struct.unpack_from("<I", mm, data_offset + ((pos + 16) % data_size))[0]
                            sample_raw_sizes.append(raw_sz)
                    pos += rec_size

                results.append({
                    "pmu": name,
                    "spec": desc,
                    "opened": True,
                    "errno": 0,
                    "data_head_bytes": data_head,
                    "records_parsed": n_records,
                    "perf_record_sample_count": n_samples,
                    "sample_raw_sizes": sorted(set(sample_raw_sizes)),
                    "delivery_verified": n_samples > 0,
                })
            finally:
                mm.close()
                os.close(fd)
    finally:
        os.sched_setaffinity(0, prev_aff)

    return {"cpu_pinned": 0, "results": results}


def read_vma_anon_hugepages_kb(addr: int) -> int | None:
    try:
        lines = Path("/proc/self/smaps").read_text(errors="ignore").splitlines()
    except OSError:
        return None
    in_vma = False
    for line in lines:
        if "-" in line and not line[0].isupper() and ":" not in line:
            parts = line.split()[0].split("-")
            if len(parts) == 2:
                lo = int(parts[0], 16)
                hi = int(parts[1], 16)
                in_vma = (lo <= addr < hi)
        elif in_vma and line.startswith("AnonHugePages:"):
            return int(line.split()[1])
    return None


def probe_gap3_dtlb_4k_vs_2m() -> dict[str, Any]:
    c_path = Path("/tmp/dtlb_test.c")
    so_path = Path("/tmp/dtlb_test.so")
    c_code = r"""
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <sys/mman.h>

void * alloc_chased_mmap(size_t bytes, int madv_flag) {
    void * p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return NULL;
    madvise(p, bytes, madv_flag);
    uint32_t * buf = (uint32_t *)p;
    size_t n_nodes = bytes / 64;
    size_t stride_u32 = 16;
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
    return p;
}

void free_chased_mmap(void * p, size_t bytes) {
    if (p) munmap(p, bytes);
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
"""
    c_path.write_text(c_code)
    subprocess.run(["gcc", "-O3", "-shared", "-fPIC", str(c_path), "-o", str(so_path)], check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.alloc_chased_mmap.argtypes = [ctypes.c_size_t, ctypes.c_int]
    lib.alloc_chased_mmap.restype = ctypes.c_void_p
    lib.free_chased_mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.run_chase.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.run_chase.restype = ctypes.c_uint64

    buf_bytes = 128 * 1024 * 1024
    steps = 2_000_000
    evs = [
        ("CPU_CYCLES", PERF_TYPE_HARDWARE, 0),
        ("LS_L1_DTLB_MISS_ALL", PERF_TYPE_RAW, 0xFF45),
        ("LS_L1_DTLB_MISS_L2_MISS", PERF_TYPE_RAW, 0xF045),
        ("LS_ANY_FILLS_DRAM_ALL", PERF_TYPE_RAW, 0x4844),
    ]
    out_cases = {}
    for label, madv_flag in [("pages_4k_NOHUGEPAGE", 15), ("pages_2m_HUGEPAGE", 14)]:
        ptr = lib.alloc_chased_mmap(buf_bytes, madv_flag)
        assert ptr
        anon_huge_kb = read_vma_anon_hugepages_kb(int(ptr))
        _ = lib.run_chase(ptr, ctypes.c_uint64(100_000))
        fds = []
        b0s = []
        for ename, etype, cfg in evs:
            attr = PerfEventAttr()
            attr.type = etype
            attr.size = ctypes.sizeof(PerfEventAttr)
            attr.config = cfg
            attr.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING
            attr.flags = (1 << 5) | (1 << 6)
            fd, err = perf_event_open(attr, 0, -1, -1, PERF_FLAG_FD_CLOEXEC)
            raw0 = os.read(fd, 24) if fd >= 0 else b""
            fds.append((ename, fd, err))
            b0s.append(struct.unpack("<QQQ", raw0) if len(raw0) == 24 else None)
        t0 = time.perf_counter()
        _ = lib.run_chase(ptr, ctypes.c_uint64(steps))
        dt = time.perf_counter() - t0
        metrics = {}
        for (ename, fd, err), b0 in zip(fds, b0s):
            if fd >= 0:
                v1, en1, rn1 = struct.unpack("<QQQ", os.read(fd, 24))
                os.close(fd)
                v0, en0, rn0 = b0
                en = max(1, en1 - en0)
                rn = max(0, rn1 - rn0)
                metrics[ename] = {"val": max(0, v1 - v0), "rr": round(rn / en, 4), "errno": err}
            else:
                metrics[ename] = {"val": None, "rr": None, "errno": err}
        lib.free_chased_mmap(ptr, buf_bytes)
        out_cases[label] = {
            "anon_hugepages_kb": anon_huge_kb,
            "dt_s": round(dt, 4),
            "metrics": metrics,
        }

    c_path.unlink(missing_ok=True)
    so_path.unlink(missing_ok=True)
    return {"buffer_mib": 128, "steps": steps, "cases": out_cases}


def probe_gap4_heavy_gpu_power() -> dict[str, Any]:
    test_bin = os.path.join(os.environ.get("LLAMA_CPP_ROOT", "/path/to/llama.cpp"), "build-rocm/bin/test-backend-ops")
    cmd = [test_bin, "perf", "-b", "ROCm0", "-o", "MUL_MAT", "-p", r"type_a=q4_K,type_b=f32,m=4096,n=1,k=14336,bs=\[1,1\]"]
    col = PerfEventOpenCollector(include_hw=False, include_uncore_imc=False, include_power_pmu=True)
    col.open()
    active_ppt: list[float] = []
    all_ppt: list[float] = []
    stop_ev = threading.Event()

    def _poll() -> None:
        while not stop_ev.is_set():
            ppt = read_hwmon_ppt_w()
            busy = read_gpu_busy_pct()
            if ppt is not None:
                all_ppt.append(ppt)
                if busy is not None and busy >= 50:
                    active_ppt.append(ppt)
            time.sleep(0.05)

    t = threading.Thread(target=_poll, daemon=True)
    t.start()
    t0 = time.monotonic()
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
    dt = time.monotonic() - t0
    stop_ev.set()
    t.join(timeout=2.0)
    pwr = col.read_summary(wall_s=dt)
    col.close()

    return {
        "workload": "test-backend-ops MUL_MAT q4_K (4096x14336x1, ROCm0)",
        "returncode": res.returncode,
        "wall_s": round(dt, 3),
        "rapl_pkg_w": pwr.get("rapl_avg_watts"),
        "rapl_core_sum_w": pwr.get("rapl_core_watts"),
        "hwmon3_ppt_all_mean_w": round(statistics.fmean(all_ppt), 2) if all_ppt else None,
        "hwmon3_ppt_active_mean_w": round(statistics.fmean(active_ppt), 2) if active_ppt else None,
        "hwmon3_ppt_max_w": max(all_ppt) if all_ppt else None,
        "active_samples": len(active_ppt),
    }


def probe_gap5_gpu_counters_and_vulkan() -> dict[str, Any]:
    rocprof = shutil.which("rocprofv3") or "/opt/rocm/bin/rocprofv3"
    hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
    hip_src = Path("/tmp/hip_lds_pmu.cpp")
    hip_bin = Path("/tmp/hip_lds_pmu")
    out_dir = Path("/tmp/rp_gaps_gpu")
    shutil.rmtree(out_dir, ignore_errors=True)

    hip_code = r"""#include <hip/hip_runtime.h>
#include <cstdio>

__global__ void lds_read_kernel(const float * buf, float * out, size_t n) {
    __shared__ float tile[256];
    size_t tid = threadIdx.x;
    size_t idx = blockIdx.x * blockDim.x + tid;
    float v = (idx < n) ? buf[idx] : 0.0f;
    tile[(tid * 3) & 255] = v;
    __syncthreads();
    float s = tile[tid] + tile[(tid + 1) & 255];
    if ((tid == 0) && (blockIdx.x % 256 == 0)) atomicAdd(out, s);
}

int main() {
    const size_t n = 4ULL * 1024 * 1024; // 16 MiB
    float * d_buf = nullptr;
    float * d_out = nullptr;
    if (hipMalloc(&d_buf, n * sizeof(float)) != hipSuccess) return 2;
    if (hipMalloc(&d_out, sizeof(float)) != hipSuccess) return 2;
    if (hipMemset(d_buf, 0, n * sizeof(float)) != hipSuccess) return 3;
    if (hipMemset(d_out, 0, sizeof(float)) != hipSuccess) return 3;
    hipLaunchKernelGGL(lds_read_kernel, dim3((n + 255) / 256), dim3(256), 0, 0, d_buf, d_out, n);
    if (hipDeviceSynchronize() != hipSuccess) return 4;
    float h_out = 0.0f;
    if (hipMemcpy(&h_out, d_out, sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) return 5;
    std::printf("LDS_OK %.1f\n", h_out);
    (void)hipFree(d_buf);
    (void)hipFree(d_out);
    return 0;
}
"""
    hip_src.write_text(hip_code)
    comp = subprocess.run([hipcc, "-O2", "--offload-arch=gfx1151", str(hip_src), "-o", str(hip_bin)], capture_output=True, text=True, timeout=30, check=False)

    candidate_passes = [
        ("pass4_l2_wave", ["L2CacheHit", "SQ_WAVE32_INSTS", "SQ_WAVE64_INSTS"]),
        ("pass5_occ_mem", ["OccupancyPercent", "MeanOccupancyPerActiveCU", "MemUnitBusy", "WriteUnitStalled"]),
        ("pass6_lds_salu", ["SQ_INSTS_LDS", "SQ_INSTS_SMEM", "SQ_INSTS_SALU", "LDSBankConflict"]),
        ("pass7_ta_busy", ["TA_TA_BUSY", "GPUBusy"]),
    ]

    pass_logs: list[dict[str, Any]] = []
    kernel_counters: dict[str, dict[str, float]] = {}

    def _run_one_pass(pname: str, pmcs: list[str]) -> tuple[int, int, dict[str, dict[str, list[float]]], list[str]]:
        pdir = out_dir / pname
        pdir.mkdir(parents=True, exist_ok=True)
        cmd = [rocprof, "--pmc", *pmcs, "--output-format", "csv", "--output-directory", str(pdir), "--", str(hip_bin)]
        try:
            rr = subprocess.run(cmd, capture_output=True, text=True, timeout=12, check=False)
            rc = rr.returncode
            et = rr.stderr.splitlines()[-5:] if rc != 0 else []
        except subprocess.TimeoutExpired:
            rc = 124
            et = ["timeout_12s"]
        vals: dict[str, dict[str, list[float]]] = {}
        rows = 0
        for cf in sorted(pdir.rglob("*counter*.csv")):
            with cf.open("r", encoding="utf-8", errors="ignore") as f:
                for row in csv.DictReader(f):
                    rows += 1
                    kn = (row.get("Kernel_Name") or row.get("KernelName") or "unknown").strip()
                    cn = (row.get("Counter_Name") or "").strip()
                    cv = row.get("Counter_Value")
                    if cn and cv is not None:
                        try:
                            vals.setdefault(kn, {}).setdefault(cn, []).append(float(cv))
                        except ValueError:
                            pass
        return rc, rows, vals, et

    if comp.returncode == 0 and hip_bin.exists():
        for pname, pmcs in candidate_passes:
            rc, rows, vals, et = _run_one_pass(pname, pmcs)
            if rc != 0 and len(pmcs) > 1:
                pass_logs.append({"pass": pname, "pmcs": pmcs, "returncode": rc, "split_triggered": True, "stderr_tail": et})
                for sub_i, c_name in enumerate(pmcs):
                    s_rc, s_rows, s_vals, s_et = _run_one_pass(f"{pname}_{c_name}", [c_name])
                    pass_logs.append({"pass": f"{pname}_{c_name}", "pmcs": [c_name], "returncode": s_rc, "rows": s_rows, "stderr_tail": s_et})
                    for kn, cmap in s_vals.items():
                        for cn, vl in cmap.items():
                            if vl:
                                kernel_counters.setdefault(kn, {})[cn] = round(float(statistics.median(vl)), 3)
            else:
                pass_logs.append({"pass": pname, "pmcs": pmcs, "returncode": rc, "rows": rows, "stderr_tail": et})
                for kn, cmap in vals.items():
                    for cn, vl in cmap.items():
                        if vl:
                            kernel_counters.setdefault(kn, {})[cn] = round(float(statistics.median(vl)), 3)

    shutil.rmtree(out_dir, ignore_errors=True)
    hip_src.unlink(missing_ok=True)
    hip_bin.unlink(missing_ok=True)

    vk_env = os.environ.copy()
    vk_env.pop("DISPLAY", None)
    vk_env.pop("WAYLAND_DISPLAY", None)
    vk_env["VK_ICD_FILENAMES"] = "/usr/share/vulkan/icd.d/radeon_icd.json"
    vk_res = subprocess.run(["vulkaninfo"], env=vk_env, capture_output=True, text=True, timeout=10, check=False)
    vk_exts = {}
    for ext in ("VK_KHR_performance_query", "VK_KHR_pipeline_executable_properties", "VK_AMD_shader_info", "VK_KHR_cooperative_matrix"):
        vk_exts[ext] = (ext in vk_res.stdout)

    tools_avail = {t: shutil.which(t) for t in ("amdgpu_top", "radeontop", "umr", "vulkaninfo")}
    return {
        "rocprofv3_extra_passes": pass_logs,
        "lds_kernel_counters": kernel_counters,
        "vulkan_radv_pmu_extensions": vk_exts,
        "system_gpu_tools": tools_avail,
    }


def main() -> None:
    print("[Gap 1] Testing amd_iommu_0 under GPU GTT DMA ...", flush=True)
    g1 = probe_gap1_iommu_gpu_dma()
    print(" ", g1["events"], flush=True)

    print("[Gap 2] Testing ibs_fetch & ibs_op live mmap sample delivery ...", flush=True)
    g2 = probe_gap2_ibs_samples()
    print(" ", g2["results"], flush=True)

    print("[Gap 3] Testing dTLB 4 KiB vs 2 MiB THP ...", flush=True)
    g3 = probe_gap3_dtlb_4k_vs_2m()
    print(" ", g3, flush=True)

    print("[Gap 4] Testing power/energy-pkg vs hwmon3 PPT under heavy GPU load ...", flush=True)
    g4 = probe_gap4_heavy_gpu_power()
    print(" ", g4, flush=True)

    print("[Gap 5] Testing extended gfx1151 rocprofv3 LLM counters + Vulkan RADV PMU ...", flush=True)
    g5 = probe_gap5_gpu_counters_and_vulkan()
    print("  vulkan_exts=", g5["vulkan_radv_pmu_extensions"], "tools=", g5["system_gpu_tools"], flush=True)
    print("  lds_kernel=", {k: v for k, v in g5["lds_kernel_counters"].items() if "lds_read_kernel" in k}, flush=True)

    payload = {
        "gap1_iommu_gpu_dma": g1,
        "gap2_ibs_sample_delivery": g2,
        "gap3_dtlb_4k_vs_2m": g3,
        "gap4_heavy_gpu_power": g4,
        "gap5_gpu_llm_counters_and_vulkan": g5,
    }
    gaps_path = PHASE1_DIR / "strix_halo_pmu_gaps.json"
    gaps_path.write_text(json.dumps(payload, indent=2))

    pmu_table_path = PHASE1_DIR / "strix_halo_pmu_table.json"
    if pmu_table_path.exists():
        tbl = json.loads(pmu_table_path.read_text())
        tbl["pmu_gaps_verified"] = payload
        pmu_table_path.write_text(json.dumps(tbl, indent=2))
    print(f"\nSaved {gaps_path}", flush=True)


if __name__ == "__main__":
    main()
