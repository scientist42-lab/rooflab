"""NVBench-inspired L2-flushing CUDA microbenchmark generator and multi-arch PTX occupancy analyzer."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ArchLimits:
    arch: str
    max_threads_per_sm: int
    max_warps_per_sm: int
    max_blocks_per_sm: int
    regs_per_sm: int
    reg_alloc_gran: int
    smem_per_sm: int
    smem_alloc_gran: int
    sustained_bw_gbs: float


ARCH_LIMITS: dict[str, ArchLimits] = {
    "sm_61": ArchLimits(
        arch="sm_61",
        max_threads_per_sm=2048,
        max_warps_per_sm=64,
        max_blocks_per_sm=32,
        regs_per_sm=65536,
        reg_alloc_gran=256,
        smem_per_sm=49152,
        smem_alloc_gran=256,
        sustained_bw_gbs=82.39,
    ),
    "sm_86": ArchLimits(
        arch="sm_86",
        max_threads_per_sm=1536,
        max_warps_per_sm=48,
        max_blocks_per_sm=16,
        regs_per_sm=65536,
        reg_alloc_gran=256,
        smem_per_sm=102400,
        smem_alloc_gran=128,
        sustained_bw_gbs=820.0,
    ),
}


def compute_occupancy(
    regs_per_thread: int,
    smem_bytes: int,
    threads_per_block: int,
    arch: str = "sm_61",
) -> dict[str, Any]:
    """Compute exact theoretical SM occupancy and primary limiter for sm_61 or sm_86."""
    lim = ARCH_LIMITS.get(arch, ARCH_LIMITS["sm_61"])
    warps_per_block = max(1, (threads_per_block + 31) // 32)
    regs_per_warp = math.ceil((max(1, regs_per_thread) * 32) / lim.reg_alloc_gran) * lim.reg_alloc_gran
    max_warps_by_regs = lim.regs_per_sm // max(1, regs_per_warp)
    blocks_by_regs = max_warps_by_regs // warps_per_block
    blocks_by_threads = lim.max_threads_per_sm // max(32, warps_per_block * 32)
    if smem_bytes > 0:
        smem_alloc = math.ceil(smem_bytes / lim.smem_alloc_gran) * lim.smem_alloc_gran
        blocks_by_smem = lim.smem_per_sm // smem_alloc
    else:
        blocks_by_smem = lim.max_blocks_per_sm

    active_blocks = max(0, min(lim.max_blocks_per_sm, blocks_by_regs, blocks_by_threads, blocks_by_smem))
    active_warps = min(lim.max_warps_per_sm, active_blocks * warps_per_block)
    occ_pct = round(100.0 * active_warps / lim.max_warps_per_sm, 1)

    limiter = "regs"
    if smem_bytes > 0 and active_blocks == blocks_by_smem and blocks_by_smem < blocks_by_regs:
        limiter = "smem"
    elif active_blocks == blocks_by_threads and blocks_by_threads <= blocks_by_regs:
        limiter = "threads"

    return {
        "arch": lim.arch,
        "active_blocks_per_sm": active_blocks,
        "active_warps_per_sm": active_warps,
        "occupancy_pct": occ_pct,
        "limiter": limiter,
    }


def parse_ptxas_output(text: str, threads_per_block: int = 128, arch: str = "sm_61") -> list[dict[str, Any]]:
    """Parse `nvcc -Xptxas=-v` compiler output into structured kernel resource records."""
    by_fn: dict[str, dict[str, Any]] = {}
    cur_fn: str | None = None
    for line in text.splitlines():
        m_fn = re.search(r"Compiling entry function '([^']+)'", line)
        if m_fn:
            cur_fn = m_fn.group(1)
            by_fn.setdefault(
                cur_fn,
                {
                    "name": cur_fn,
                    "regs": 0,
                    "smem": 0,
                    "stack": 0,
                    "spill_stores": 0,
                    "spill_loads": 0,
                },
            )
            continue
        if not cur_fn:
            continue
        m_sp = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m_sp:
            by_fn[cur_fn]["stack"] = int(m_sp.group(1))
            by_fn[cur_fn]["spill_stores"] = int(m_sp.group(2))
            by_fn[cur_fn]["spill_loads"] = int(m_sp.group(3))
        m_reg = re.search(r"Used (\d+) registers(?:.*?(\d+) bytes smem)?", line)
        if m_reg:
            by_fn[cur_fn]["regs"] = int(m_reg.group(1))
            by_fn[cur_fn]["smem"] = int(m_reg.group(2)) if m_reg.group(2) else 0

    out: list[dict[str, Any]] = []
    for rec in by_fn.values():
        rec.update(compute_occupancy(rec["regs"], rec["smem"], threads_per_block, arch=arch))
        rec["spill_total"] = rec["spill_stores"] + rec["spill_loads"]
        out.append(rec)
    return out


NVBENCH_LITE_CUH = r'''// orion_nvbench_lite.cuh - Zero-dependency NVBench-style L2-flushing CUDA microbenchmark header.
// Prevents fake warm-L2 speedups by flushing 2x device L2 cache before every timed iteration,
// applies adaptive stopping on relative standard error (stdrel <= target_stdrel), and emits JSON.
#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace orion_bench {

struct BenchConfig {
    int    warmup_iters    = 6;
    int    min_samples     = 16;
    int    max_samples     = 256;
    double target_stdrel   = 0.005; // 0.5% relative standard error (NVBench default)
    double min_total_ms    = 250.0;
    bool   flush_l2        = true;
    double peak_bw_gbs     = 82.39; // Override: 82.39 (sm_61 P1000) or 820.0 (sm_86 RTX 3090)
};

struct BenchResult {
    int    samples         = 0;
    double mean_us         = 0.0;
    double median_us       = 0.0;
    double std_us          = 0.0;
    double stdrel          = 0.0;
    double eff_bw_gbs      = 0.0;
    double bus_util_pct    = 0.0;
};

class L2Flusher {
public:
    explicit L2Flusher(int device = 0) {
        int l2_bytes = 0;
        cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, device);
        if (l2_bytes <= 0) {
            l2_bytes = 4 * 1024 * 1024;
        }
        flush_bytes_ = static_cast<size_t>(l2_bytes) * 2u;
        if (cudaMalloc(&buf_, flush_bytes_) != cudaSuccess) {
            buf_ = nullptr;
            flush_bytes_ = 0;
        }
    }

    ~L2Flusher() {
        if (buf_) {
            cudaFree(buf_);
        }
    }

    void flush(cudaStream_t stream = 0) const {
        if (buf_ && flush_bytes_ > 0) {
            cudaMemsetAsync(buf_, 0, flush_bytes_, stream);
        }
    }

    size_t bytes() const { return flush_bytes_; }

private:
    void * buf_ = nullptr;
    size_t flush_bytes_ = 0;
};

template <typename LaunchFn>
inline BenchResult run_cold_kernel(
    const char * name,
    size_t bytes_moved,
    LaunchFn && launch_fn,
    const BenchConfig & cfg = BenchConfig(),
    cudaStream_t stream = 0
) {
    L2Flusher flusher;
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    cudaEventCreate(&ev_start);
    cudaEventCreate(&ev_stop);

    for (int w = 0; w < cfg.warmup_iters; ++w) {
        if (cfg.flush_l2) {
            flusher.flush(stream);
        }
        launch_fn(stream);
    }
    cudaStreamSynchronize(stream);

    std::vector<double> times_us;
    times_us.reserve(cfg.max_samples);
    double total_ms = 0.0;

    for (int i = 0; i < cfg.max_samples; ++i) {
        if (cfg.flush_l2) {
            flusher.flush(stream);
        }
        cudaEventRecord(ev_start, stream);
        launch_fn(stream);
        cudaEventRecord(ev_stop, stream);
        cudaEventSynchronize(ev_stop);

        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev_start, ev_stop);
        total_ms += static_cast<double>(ms);
        times_us.push_back(static_cast<double>(ms) * 1000.0);

        if (i + 1 >= cfg.min_samples && total_ms >= cfg.min_total_ms) {
            double sum = 0.0;
            for (double v : times_us) sum += v;
            double mean = sum / times_us.size();
            double var = 0.0;
            for (double v : times_us) var += (v - mean) * (v - mean);
            double sd = std::sqrt(var / (times_us.size() - 1));
            double sem = sd / std::sqrt(static_cast<double>(times_us.size()));
            if (mean > 0.0 && (sem / mean) <= cfg.target_stdrel) {
                break;
            }
        }
    }

    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);

    BenchResult res;
    res.samples = static_cast<int>(times_us.size());
    double sum = 0.0;
    for (double v : times_us) sum += v;
    res.mean_us = sum / std::max(1, res.samples);
    double var = 0.0;
    for (double v : times_us) var += (v - res.mean_us) * (v - res.mean_us);
    res.std_us = res.samples > 1 ? std::sqrt(var / (res.samples - 1)) : 0.0;
    res.stdrel = res.mean_us > 0.0 ? (res.std_us / std::sqrt(static_cast<double>(res.samples))) / res.mean_us : 0.0;

    std::vector<double> sorted = times_us;
    std::sort(sorted.begin(), sorted.end());
    res.median_us = sorted[sorted.size() / 2];

    if (res.median_us > 0.0 && bytes_moved > 0) {
        res.eff_bw_gbs = (static_cast<double>(bytes_moved) / (res.median_us * 1e-6)) / 1e9;
        res.bus_util_pct = cfg.peak_bw_gbs > 0.0 ? (100.0 * res.eff_bw_gbs / cfg.peak_bw_gbs) : 0.0;
    }

    std::printf(
        "{\"kernel\": \"%s\", \"samples\": %d, \"mean_us\": %.3f, \"median_us\": %.3f, "
        "\"std_us\": %.3f, \"stdrel_pct\": %.3f, \"eff_bw_gbs\": %.2f, \"bus_util_pct\": %.1f, "
        "\"l2_flush_bytes\": %zu}\n",
        name, res.samples, res.mean_us, res.median_us, res.std_us,
        res.stdrel * 100.0, res.eff_bw_gbs, res.bus_util_pct,
        cfg.flush_l2 ? flusher.bytes() : static_cast<size_t>(0)
    );
    return res;
}

} // namespace orion_bench
'''


def export_nvbench_lite_header(dst: str | Path) -> Path:
    out = Path(dst)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(NVBENCH_LITE_CUH, encoding="utf-8")
    return out


def arch_limits_dict(arch: str = "sm_61") -> dict[str, Any]:
    return asdict(ARCH_LIMITS.get(arch, ARCH_LIMITS["sm_61"]))
