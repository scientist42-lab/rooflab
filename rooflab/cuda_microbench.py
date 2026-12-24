"""NVBench-inspired L2-flushing & Graph-Chain CUDA microbenchmark generator and multi-arch PTX occupancy analyzer."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import stat
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .hw_probe_v2 import fit_eta_q_anchors, fit_small_op_floor_us
from .live_monitor import TelemetrySampler, correlate_telemetry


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
    "sm_75": ArchLimits(
        arch="sm_75",
        max_threads_per_sm=1024,
        max_warps_per_sm=32,
        max_blocks_per_sm=16,
        regs_per_sm=65536,
        reg_alloc_gran=256,
        smem_per_sm=65536,
        smem_alloc_gran=256,
        sustained_bw_gbs=243.5,
    ),
    "sm_80": ArchLimits(
        arch="sm_80",
        max_threads_per_sm=2048,
        max_warps_per_sm=64,
        max_blocks_per_sm=32,
        regs_per_sm=65536,
        reg_alloc_gran=256,
        smem_per_sm=167936,
        smem_alloc_gran=128,
        sustained_bw_gbs=1663.9,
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
        sustained_bw_gbs=865.2,
    ),
    "sm_89": ArchLimits(
        arch="sm_89",
        max_threads_per_sm=1536,
        max_warps_per_sm=48,
        max_blocks_per_sm=24,
        regs_per_sm=65536,
        reg_alloc_gran=256,
        smem_per_sm=102400,
        smem_alloc_gran=128,
        sustained_bw_gbs=940.0,
    ),
    "sm_90": ArchLimits(
        arch="sm_90",
        max_threads_per_sm=2048,
        max_warps_per_sm=64,
        max_blocks_per_sm=32,
        regs_per_sm=65536,
        reg_alloc_gran=256,
        smem_per_sm=233472,
        smem_alloc_gran=128,
        sustained_bw_gbs=3100.0,
    ),
    "sm_103": ArchLimits(
        arch="sm_103",
        max_threads_per_sm=2048,
        max_warps_per_sm=64,
        max_blocks_per_sm=32,
        regs_per_sm=65536,
        reg_alloc_gran=256,
        smem_per_sm=233472,
        smem_alloc_gran=128,
        sustained_bw_gbs=5664.2,
    ),
    "sm_120": ArchLimits(
        arch="sm_120",
        max_threads_per_sm=1536,
        max_warps_per_sm=48,
        max_blocks_per_sm=24,
        regs_per_sm=65536,
        reg_alloc_gran=256,
        smem_per_sm=102400,
        smem_alloc_gran=128,
        sustained_bw_gbs=1554.0,
    ),
}


def compute_occupancy(
    regs_per_thread: int,
    smem_bytes: int,
    threads_per_block: int,
    arch: str = "sm_61",
) -> dict[str, Any]:
    """Compute exact theoretical SM occupancy and primary limiter across sm_61..sm_120."""
    if arch not in ARCH_LIMITS:
        raise ValueError(
            f"Unsupported CUDA architecture {arch!r}; supported: {sorted(ARCH_LIMITS)}"
        )
    lim = ARCH_LIMITS[arch]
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
    if (
        smem_bytes > 0
        and active_blocks == blocks_by_smem
        and blocks_by_smem < blocks_by_regs
        and blocks_by_smem < lim.max_blocks_per_sm
    ):
        limiter = "smem"
    elif (
        active_blocks == lim.max_blocks_per_sm
        and lim.max_blocks_per_sm < blocks_by_threads
        and lim.max_blocks_per_sm <= blocks_by_regs
        and (smem_bytes == 0 or lim.max_blocks_per_sm <= blocks_by_smem)
    ):
        limiter = "blocks_per_sm"
    elif smem_bytes > 0 and active_blocks == blocks_by_smem and blocks_by_smem < blocks_by_regs:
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


def verify_ptxas_zero_spill(
    ptxas_text: str,
    *,
    threads_per_block: int = 128,
    arch: str = "sm_61",
    max_allowed_spill_bytes: int = 0,
) -> dict[str, Any]:
    """Verify `--ptxas-options=-v` compiler output reports zero register spills."""
    kernels = parse_ptxas_output(ptxas_text, threads_per_block=threads_per_block, arch=arch)
    max_spill = max((int(k["spill_total"]) for k in kernels), default=0)
    max_regs = max((int(k["regs"]) for k in kernels), default=0)
    spilling = [k["name"] for k in kernels if int(k["spill_total"]) > int(max_allowed_spill_bytes)]
    return {
        "ok": bool(kernels) and len(spilling) == 0,
        "zero_spill_ok": bool(kernels) and (max_spill == 0),
        "n_kernels": len(kernels),
        "max_regs": max_regs,
        "max_spill_bytes": max_spill,
        "spilling_kernels": spilling,
        "kernels": kernels,
    }


NVBENCH_LITE_CUH = r'''// orion_nvbench_lite.cuh - Zero-dependency NVBench-style L2-flushing & Graph-Chain CUDA microbenchmark header.
// Inspired by NVIDIA/nvbench l2flush.cuh (Apache-2.0).
// Prevents both fake warm-L2 speedups (via 2x L2 cache flush before every timed iteration) AND
// isolated cold-L2 vs full-graph inversions (via Quant->GEMM->Norm CUDA Graph chain replay where
// weights stream cold from DRAM/GDDR while producer activations stay warm in L2).
#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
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

struct ChainBenchResult {
    BenchResult cold_l2_gemm;       // Isolated: 2x L2 flush -> GEMM (weights + activations cold)
    BenchResult warm_l2_chain_str;  // Stream: 2x L2 flush -> [Quant -> GEMM -> Norm] (weights cold, act warm)
    BenchResult warm_l2_chain_grp;  // CUDA Graph: 2x L2 flush -> cudaGraphLaunch([Quant -> GEMM -> Norm])
    double cold_to_warm_ratio = 0.0;
    double graph_saved_us     = 0.0;
    size_t l2_flush_bytes     = 0;
    bool   graph_captured     = false;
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

namespace detail {

template <typename BodyFn>
inline BenchResult measure_loop(
    const L2Flusher & flusher,
    size_t bytes_moved,
    BodyFn && body_fn,
    const BenchConfig & cfg,
    cudaStream_t stream
) {
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    cudaEventCreate(&ev_start);
    cudaEventCreate(&ev_stop);

    for (int w = 0; w < cfg.warmup_iters; ++w) {
        if (cfg.flush_l2) {
            flusher.flush(stream);
        }
        body_fn(stream);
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
        body_fn(stream);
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
    return res;
}

} // namespace detail

#ifdef __CUDACC__
namespace builtin_probes {

// Lightweight F32 -> Q8_1 producer probe that warms y_q8_1 (3..11 KiB) inside device L2.
__global__ inline void quant_f32_to_q8_1_probe(
    const float * __restrict__ x,
    int8_t * __restrict__ q,
    float * __restrict__ d_scales,
    int K,
    int B
) {
    const int qblock = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int col = qblock * 32 + tid;
    if (row >= B || col >= K) {
        return;
    }
    const float v = x[row * K + col];
    float amax = fabsf(v);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    }
    const float d = amax / 127.0f;
    const float inv_d = d > 0.0f ? (127.0f / amax) : 0.0f;
    q[row * K + col] = static_cast<int8_t>(__float2int_rn(v * inv_d));
    if (tid == 0) {
        d_scales[row * (K / 32) + qblock] = d;
    }
}

// Lightweight RMS_NORM consumer probe that drains GEMM output from L2.
__global__ inline void rms_norm_f32_probe(
    const float * __restrict__ y,
    const float * __restrict__ w,
    float * __restrict__ out,
    int M,
    int B,
    float eps
) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (row >= B) {
        return;
    }
    __shared__ float s_sum[128];
    const float * yr = y + row * M;
    float * orow = out + row * M;
    float partial = 0.0f;
    for (int i = tid; i < M; i += static_cast<int>(blockDim.x)) {
        const float v = yr[i];
        partial += v * v;
    }
    s_sum[tid] = partial;
    __syncthreads();
    for (int stride = static_cast<int>(blockDim.x) >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
        }
        __syncthreads();
    }
    const float inv_rms = rsqrtf(s_sum[0] / static_cast<float>(M) + eps);
    for (int i = tid; i < M; i += static_cast<int>(blockDim.x)) {
        orow[i] = yr[i] * inv_rms * w[i];
    }
}

inline void launch_quant_probe(
    const float * x,
    int8_t * q,
    float * d_scales,
    int K,
    int B,
    cudaStream_t stream = 0
) {
    const dim3 grid(static_cast<unsigned int>((K + 31) / 32), static_cast<unsigned int>(B));
    const dim3 block(32u);
    quant_f32_to_q8_1_probe<<<grid, block, 0, stream>>>(x, q, d_scales, K, B);
}

inline void launch_rms_norm_probe(
    const float * y,
    const float * w,
    float * out,
    int M,
    int B,
    float eps = 1e-5f,
    cudaStream_t stream = 0
) {
    const dim3 grid(static_cast<unsigned int>(B));
    const dim3 block(128u);
    rms_norm_f32_probe<<<grid, block, 0, stream>>>(y, w, out, M, B, eps);
}

} // namespace builtin_probes
#endif // __CUDACC__

template <typename LaunchFn>
inline BenchResult run_cold_kernel(
    const char * name,
    size_t bytes_moved,
    LaunchFn && launch_fn,
    const BenchConfig & cfg = BenchConfig(),
    cudaStream_t stream = 0
) {
    L2Flusher flusher;
    BenchResult res = detail::measure_loop(flusher, bytes_moved, launch_fn, cfg, stream);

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

template <typename QuantFn, typename GemmFn, typename NormFn>
inline ChainBenchResult run_quant_gemm_norm_chain(
    const char * name,
    size_t bytes_gemm,
    size_t bytes_chain,
    QuantFn && quant_fn,
    GemmFn && gemm_fn,
    NormFn && norm_fn,
    const BenchConfig & cfg = BenchConfig(),
    cudaStream_t stream = 0
) {
    L2Flusher flusher;
    ChainBenchResult out;
    out.l2_flush_bytes = cfg.flush_l2 ? flusher.bytes() : static_cast<size_t>(0);

    // Phase 1: Legacy isolated Cold-L2 GEMM (weights + activations flushed cold)
    out.cold_l2_gemm = detail::measure_loop(flusher, bytes_gemm, gemm_fn, cfg, stream);

    // Phase 2: Stream Warm-L2 chain (L2 flush -> Quant -> GEMM -> Norm: weights cold, act warm)
    auto chain_body = [&](cudaStream_t st) {
        quant_fn(st);
        gemm_fn(st);
        norm_fn(st);
    };
    out.warm_l2_chain_str = detail::measure_loop(flusher, bytes_chain, chain_body, cfg, stream);

    // Phase 3: CUDA Graph Warm-L2 chain (L2 flush outside graph -> cudaGraphLaunch([Quant->GEMM->Norm]))
    cudaStream_t cap_stream = stream;
    bool owns_cap_stream = false;
    if (cap_stream == nullptr) {
        if (cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking) == cudaSuccess) {
            owns_cap_stream = true;
        }
    }

    if (cap_stream != nullptr) {
        chain_body(cap_stream);
        cudaStreamSynchronize(cap_stream);

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;
        cudaError_t cap_err = cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal);
        if (cap_err == cudaSuccess) {
            chain_body(cap_stream);
            cap_err = cudaStreamEndCapture(cap_stream, &graph);
        }
        cudaError_t inst_err = cudaErrorUnknown;
        if (cap_err == cudaSuccess && graph != nullptr) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
            inst_err = cudaGraphInstantiate(&graph_exec, graph, 0);
#else
            inst_err = cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0);
#endif
        }
        if (inst_err == cudaSuccess && graph_exec != nullptr) {
            out.graph_captured = true;
            auto graph_body = [&](cudaStream_t st) {
                cudaGraphLaunch(graph_exec, st);
            };
            out.warm_l2_chain_grp = detail::measure_loop(flusher, bytes_chain, graph_body, cfg, cap_stream);
        } else {
            out.graph_captured = false;
            out.warm_l2_chain_grp = out.warm_l2_chain_str;
        }
        if (graph_exec != nullptr) {
            cudaGraphExecDestroy(graph_exec);
        }
        if (graph != nullptr) {
            cudaGraphDestroy(graph);
        }
        if (owns_cap_stream) {
            cudaStreamDestroy(cap_stream);
        }
    } else {
        out.graph_captured = false;
        out.warm_l2_chain_grp = out.warm_l2_chain_str;
    }

    out.graph_saved_us = out.warm_l2_chain_str.median_us - out.warm_l2_chain_grp.median_us;
    out.cold_to_warm_ratio = out.warm_l2_chain_grp.median_us > 0.0
        ? (out.cold_l2_gemm.median_us / out.warm_l2_chain_grp.median_us)
        : 0.0;

    std::printf(
        "{\"mode\": \"quant_gemm_norm_chain\", \"kernel\": \"%s\", "
        "\"cold_gemm_median_us\": %.3f, \"cold_gemm_bw_gbs\": %.2f, "
        "\"warm_chain_stream_us\": %.3f, \"warm_chain_graph_us\": %.3f, "
        "\"warm_chain_graph_bw_gbs\": %.2f, \"warm_chain_graph_bus_util_pct\": %.1f, "
        "\"graph_saved_us\": %.3f, \"cold_to_warm_ratio\": %.3f, \"graph_captured\": %s, "
        "\"samples_cold\": %d, \"samples_stream\": %d, \"samples_graph\": %d, "
        "\"l2_flush_bytes\": %zu}\n",
        name,
        out.cold_l2_gemm.median_us,
        out.cold_l2_gemm.eff_bw_gbs,
        out.warm_l2_chain_str.median_us,
        out.warm_l2_chain_grp.median_us,
        out.warm_l2_chain_grp.eff_bw_gbs,
        out.warm_l2_chain_grp.bus_util_pct,
        out.graph_saved_us,
        out.cold_to_warm_ratio,
        out.graph_captured ? "true" : "false",
        out.cold_l2_gemm.samples,
        out.warm_l2_chain_str.samples,
        out.warm_l2_chain_grp.samples,
        out.l2_flush_bytes
    );
    return out;
}

} // namespace orion_bench
'''


def parse_chain_bench_json(stdout_text: str) -> list[dict[str, Any]]:
    """Parse Quant->GEMM->Norm Graph-Chain JSON lines emitted by orion_nvbench_lite.cuh."""
    records: list[dict[str, Any]] = []
    required = ("cold_gemm_median_us", "warm_chain_stream_us", "warm_chain_graph_us")
    for line in stdout_text.splitlines():
        s = line.strip()
        if not s or not s.startswith("{"):
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict) or obj.get("mode") != "quant_gemm_norm_chain":
            continue
        if not all(
            k in obj and isinstance(obj[k], (int, float)) and math.isfinite(float(obj[k]))
            for k in required
        ):
            continue
        records.append(obj)
    return records


def _require_pos_latency(rec: dict[str, Any], key: str, label: str) -> float:
    val = rec.get(key)
    if not isinstance(val, (int, float)):
        raise ValueError(f"{label} missing numeric field '{key}'")
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{label} field '{key}' must be finite and > 0 (got {val!r})")
    return f


def evaluate_chain_ab(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    min_graph_gain_pct: float = 3.0,
    inversion_cold_threshold_pct: float = 2.0,
    require_graph_captured: bool = True,
) -> dict[str, Any]:
    """Gate a CUDA GEMM candidate on Warm-L2 Quant->GEMM->Norm CUDA Graph replay.

    Explicitly flags cold-vs-warm microbench inversions (e.g. Wave-4 W4-1 mmvq.cu,
    which won isolated Cold-L2 by +11..+74% yet regressed live full-graph replay).
    """
    b_cold = _require_pos_latency(baseline, "cold_gemm_median_us", "baseline")
    c_cold = _require_pos_latency(candidate, "cold_gemm_median_us", "candidate")
    b_str = _require_pos_latency(baseline, "warm_chain_stream_us", "baseline")
    c_str = _require_pos_latency(candidate, "warm_chain_stream_us", "candidate")
    b_grp = _require_pos_latency(baseline, "warm_chain_graph_us", "baseline")
    c_grp = _require_pos_latency(candidate, "warm_chain_graph_us", "candidate")

    cold_gain_pct = round(100.0 * (b_cold - c_cold) / b_cold, 3)
    warm_stream_gain_pct = round(100.0 * (b_str - c_str) / b_str, 3)
    warm_graph_gain_pct = round(100.0 * (b_grp - c_grp) / b_grp, 3)

    cold_speedup_x = round(b_cold / c_cold, 4)
    warm_stream_speedup_x = round(b_str / c_str, 4)
    warm_graph_speedup_x = round(b_grp / c_grp, 4)

    cold_vs_graph_inversion = (cold_gain_pct >= inversion_cold_threshold_pct) and (warm_graph_gain_pct < 0.0)
    stream_vs_graph_inversion = (warm_stream_gain_pct >= inversion_cold_threshold_pct) and (warm_graph_gain_pct < 0.0)
    inversion_detected = cold_vs_graph_inversion or stream_vs_graph_inversion
    graph_captured = bool(candidate.get("graph_captured", True))
    graph_capture_failed = require_graph_captured and not graph_captured

    if graph_capture_failed:
        verdict = "REJECT_GRAPH_CAPTURE_FAILED"
        reason = "Candidate failed CUDA Graph capture (graph_captured=False)."
    elif inversion_detected:
        verdict = "REJECT_INVERSION"
        reason = (
            f"Microbench inversion detected: cold_l2={cold_gain_pct:+.2f}%, "
            f"warm_stream={warm_stream_gain_pct:+.2f}%, but warm_graph={warm_graph_gain_pct:+.2f}%."
        )
    elif warm_graph_gain_pct < 0.0:
        verdict = "REJECT_REGRESSION"
        reason = f"Warm-L2 CUDA Graph chain regressed ({warm_graph_gain_pct:+.2f}%)."
    elif warm_graph_gain_pct >= min_graph_gain_pct:
        verdict = "PASS_CHAIN_GATE"
        reason = (
            f"Warm-L2 CUDA Graph chain improved by {warm_graph_gain_pct:+.2f}% "
            f"(>= {min_graph_gain_pct:.2f}% gate, cold_l2={cold_gain_pct:+.2f}%)."
        )
    else:
        verdict = "REJECT_BELOW_THRESHOLD"
        reason = (
            f"Warm-L2 CUDA Graph gain {warm_graph_gain_pct:+.2f}% "
            f"below {min_graph_gain_pct:.2f}% promotion gate."
        )

    return {
        "baseline_kernel": str(baseline.get("kernel", "baseline")),
        "candidate_kernel": str(candidate.get("kernel", "candidate")),
        "cold_gain_pct": cold_gain_pct,
        "cold_speedup_x": cold_speedup_x,
        "warm_stream_gain_pct": warm_stream_gain_pct,
        "warm_stream_speedup_x": warm_stream_speedup_x,
        "warm_graph_gain_pct": warm_graph_gain_pct,
        "warm_graph_speedup_x": warm_graph_speedup_x,
        "inversion_detected": inversion_detected,
        "cold_vs_graph_inversion": cold_vs_graph_inversion,
        "stream_vs_graph_inversion": stream_vs_graph_inversion,
        "graph_captured": graph_captured,
        "min_graph_gain_pct": round(float(min_graph_gain_pct), 3),
        "verdict": verdict,
        "passed": verdict == "PASS_CHAIN_GATE",
        "reason": reason,
    }


def export_nvbench_lite_header(dst: str | Path) -> Path:
    out = Path(dst)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(NVBENCH_LITE_CUH, encoding="utf-8")
    return out


def arch_limits_dict(arch: str = "sm_61") -> dict[str, Any]:
    if arch not in ARCH_LIMITS:
        raise ValueError(
            f"Unsupported CUDA architecture {arch!r}; supported: {sorted(ARCH_LIMITS)}"
        )
    return asdict(ARCH_LIMITS[arch])


# ---------------------------------------------------------------------------
# System Model v3.4 Layer-0 CUDA Micro-Probe Generators & Parsers (Slice M2)
# ---------------------------------------------------------------------------


def generate_small_op_floor_probe_cu(
    *,
    ops_per_chain: int = 64,
    hidden_dim: int = 2048,
    samples: int = 21,
    warmup: int = 5,
) -> str:
    """Generate a self-contained CUDA C++ micro-probe measuring non-GEMM small_op_floor_us.

    Captures an `ops_per_chain`-node sequence of L2-resident RMSNorm / RoPE / SiLU-mul
    micro-kernels inside a single CUDA Graph so bytes/BW is negligible and the measured
    per-node latency directly yields the Layer-0 execution floor `T_nOL` (`small_op_floor_us`).
    """
    n_ops = max(8, int(ops_per_chain))
    h_dim = max(256, int(hidden_dim))
    n_samp = max(5, int(samples))
    n_warm = max(1, int(warmup))
    return f'''// rooflab Layer-0 v3.4 Micro-Probe 2: Non-GEMM Small-Op Execution Floor (small_op_floor_us)
// Build: nvcc -O3 -std=c++17 small_op_floor_probe.cu -o small_op_floor_probe
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>

__global__ void rmsnorm_tiny_kernel(const float* __restrict__ x, float* __restrict__ y, int n) {{
    __shared__ float s_sum;
    int tid = threadIdx.x;
    float acc = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {{
        float v = x[i];
        acc += v * v;
    }}
    if (tid == 0) s_sum = 0.0f;
    __syncthreads();
    atomicAdd(&s_sum, acc);
    __syncthreads();
    float inv = rsqrtf(s_sum / (float)n + 1e-6f);
    for (int i = tid; i < n; i += blockDim.x) {{
        y[i] = x[i] * inv;
    }}
}}

__global__ void rope_tiny_kernel(float* __restrict__ y, int n) {{
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i + 1 < n) {{
        float a = y[i];
        float b = y[i + 1];
        y[i] = a * 0.8660254f - b * 0.5f;
        y[i + 1] = a * 0.5f + b * 0.8660254f;
    }}
}}

__global__ void silu_mul_tiny_kernel(const float* __restrict__ x, float* __restrict__ y, int n) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {{
        float g = y[i];
        float s = g / (1.0f + expf(-g));
        y[i] = s * x[i];
    }}
}}

__global__ void empty_anchor_kernel() {{}}

int main() {{
    const int n_ops = {n_ops};
    const int hidden_dim = {h_dim};
    const int n_samples = {n_samp};
    const int n_warmup = {n_warm};

    float* d_x = nullptr;
    float* d_y = nullptr;
    cudaMalloc(&d_x, (size_t)hidden_dim * sizeof(float));
    cudaMalloc(&d_y, (size_t)hidden_dim * sizeof(float));
    cudaMemset(d_x, 0, (size_t)hidden_dim * sizeof(float));
    cudaMemset(d_y, 0, (size_t)hidden_dim * sizeof(float));

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);
    cudaEvent_t ev_s = nullptr, ev_e = nullptr;
    cudaEventCreate(&ev_s);
    cudaEventCreate(&ev_e);

    // 1. Measure single-node CUDA Graph launch overhead baseline
    cudaGraph_t g_empty = nullptr;
    cudaGraphExec_t ge_empty = nullptr;
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    empty_anchor_kernel<<<1, 1, 0, stream>>>();
    cudaStreamEndCapture(stream, &g_empty);
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    cudaGraphInstantiate(&ge_empty, g_empty, 0);
#else
    cudaGraphInstantiate(&ge_empty, g_empty, nullptr, nullptr, 0);
#endif
    for (int w = 0; w < n_warmup; ++w) cudaGraphLaunch(ge_empty, stream);
    cudaStreamSynchronize(stream);
    float empty_ms = 0.0f;
    cudaEventRecord(ev_s, stream);
    cudaGraphLaunch(ge_empty, stream);
    cudaEventRecord(ev_e, stream);
    cudaEventSynchronize(ev_e);
    cudaEventElapsedTime(&empty_ms, ev_s, ev_e);
    double graph_ovh_us = (double)empty_ms * 1000.0;

    // 2. Capture ops_per_chain mixed RMSNorm -> RoPE -> SiLU-mul sequence in CUDA Graph
    cudaGraph_t g_chain = nullptr;
    cudaGraphExec_t ge_chain = nullptr;
    int grid_rope = ((hidden_dim / 2) + 255) / 256;
    int grid_silu = (hidden_dim + 255) / 256;
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    for (int i = 0; i < n_ops; ++i) {{
        int m = i % 3;
        if (m == 0) {{
            rmsnorm_tiny_kernel<<<1, 256, 0, stream>>>(d_x, d_y, hidden_dim);
        }} else if (m == 1) {{
            rope_tiny_kernel<<<grid_rope, 256, 0, stream>>>(d_y, hidden_dim);
        }} else {{
            silu_mul_tiny_kernel<<<grid_silu, 256, 0, stream>>>(d_x, d_y, hidden_dim);
        }}
    }}
    cudaStreamEndCapture(stream, &g_chain);
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    cudaGraphInstantiate(&ge_chain, g_chain, 0);
#else
    cudaGraphInstantiate(&ge_chain, g_chain, nullptr, nullptr, 0);
#endif
    for (int w = 0; w < n_warmup; ++w) cudaGraphLaunch(ge_chain, stream);
    cudaStreamSynchronize(stream);

    std::vector<double> samples_us;
    samples_us.reserve((size_t)n_samples);
    for (int s = 0; s < n_samples; ++s) {{
        float ms = 0.0f;
        cudaEventRecord(ev_s, stream);
        cudaGraphLaunch(ge_chain, stream);
        cudaEventRecord(ev_e, stream);
        cudaEventSynchronize(ev_e);
        cudaEventElapsedTime(&ms, ev_s, ev_e);
        samples_us.push_back((double)ms * 1000.0);
    }}

    std::printf(
        "{{\\"mode\\": \\"small_op_floor_probe\\", \\"op_mix\\": \\"rmsnorm_rope_silu\\", "
        "\\"ops_per_chain\\": %d, \\"hidden_dim\\": %d, \\"graph_captured\\": true, "
        "\\"graph_launch_overhead_us\\": %.4f, \\"chain_samples_us\\": [",
        n_ops, hidden_dim, graph_ovh_us
    );
    for (size_t i = 0; i < samples_us.size(); ++i) {{
        std::printf("%s%.4f", (i > 0 ? ", " : ""), samples_us[i]);
    }}
    std::printf("]}}\\n");

    cudaGraphExecDestroy(ge_chain);
    cudaGraphDestroy(g_chain);
    cudaGraphExecDestroy(ge_empty);
    cudaGraphDestroy(g_empty);
    cudaEventDestroy(ev_s);
    cudaEventDestroy(ev_e);
    cudaStreamDestroy(stream);
    cudaFree(d_x);
    cudaFree(d_y);
    return 0;
}}
'''


def parse_small_op_floor_probe(stdout_text: str) -> dict[str, Any]:
    """Parse JSON stdout emitted by generate_small_op_floor_probe_cu()."""
    for line in stdout_text.splitlines():
        s = line.strip()
        if not s or not s.startswith("{"):
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict) or obj.get("mode") != "small_op_floor_probe":
            continue
        n_ops = max(1, int(obj.get("ops_per_chain", 64) or 64))
        ovh = max(0.0, float(obj.get("graph_launch_overhead_us", 0.0) or 0.0))
        op_mix = str(obj.get("op_mix", "rmsnorm_rope_silu"))
        samples = obj.get("chain_samples_us")
        if isinstance(samples, list) and samples:
            fit = fit_small_op_floor_us(
                samples,
                ops_per_chain=n_ops,
                graph_launch_overhead_us=ovh,
                op_mix=op_mix,
            )
            fit["graph_captured"] = bool(obj.get("graph_captured", True))
            return fit
        if obj.get("per_op_floor_us") is not None:
            v = float(obj["per_op_floor_us"])
            if math.isfinite(v) and v > 0.0:
                return {
                    "ok": True,
                    "small_op_floor_us": round(v, 4),
                    "p10_us": round(v, 4),
                    "iqr_us": 0.0,
                    "median_ci_lo": round(v, 4),
                    "median_ci_hi": round(v, 4),
                    "median_ci_level": 0.0,
                    "n_samples": 1,
                    "ops_per_chain": n_ops,
                    "graph_launch_overhead_us": round(ovh, 4),
                    "op_mix": op_mix,
                    "graph_captured": bool(obj.get("graph_captured", True)),
                }
    out = fit_small_op_floor_us([], ops_per_chain=64, graph_launch_overhead_us=0.0)
    out["graph_captured"] = False
    return out


_QUANT_BLOCK_SPEC_CU: dict[str, tuple[int, int]] = {
    "Q4_K": (256, 144),
    "Q4_0": (32, 18),
    "Q6_K": (256, 210),
    "Q8_0": (32, 34),
    "FP32": (1, 4),
}


def generate_eta_q_anchor_probe_cu(
    *,
    quants: Sequence[str] = ("Q4_K", "Q4_0", "Q6_K", "Q8_0"),
    batch_sizes: Sequence[int] = (1, 4, 8),
    rows_m: int = 4096,
    cols_k: int = 4096,
    l2_flush_mib: int = 64,
    samples: int = 15,
) -> str:
    """Generate a SASS-representative Cold-L2 CUDA probe for quantized MMVQ (B=1) and MMQ (B=4,8).

    Exercises real llama.cpp ISA & memory-controller paths:
      - Pre-quantized block_q8_1 (36B: half2 ds + int32_t qs[8]) activations
      - __dp4a integer dot products (sm_61+)
      - Q4_0 (18B, QI4_0=4, unaligned 16-bit get_int_b2)
      - Q8_0 (34B, QI8_0=8, unaligned 16-bit get_int_b2)
      - Q4_K (144B, QI4_K=32, aligned int32 loads + branchless 6-bit scale+min unpack)
      - Q6_K (210B, QI6_K=32, unaligned 16-bit get_int_b2 + ql/qh 6-bit reassembly)
      - B=1: 128-thread (4-warp) MMVQ kernels; B>=2: 256-thread (8-warp) SMEM-staged MMQ tiles
      - Dynamic >= 2x L2 cache flush before every timed iteration; build with --ptxas-options=-v
        and validate zero register spill via verify_ptxas_zero_spill().
    """
    m_rows = max(256, int(rows_m))
    k_cols = max(256, ((int(cols_k) + 255) // 256) * 256)
    flush_mb = max(8, int(l2_flush_mib))
    n_samp = max(5, int(samples))
    clean_quants = [str(q).strip().upper() for q in quants if str(q).strip()]
    if not clean_quants:
        clean_quants = ["Q4_K", "Q8_0"]
    clean_batches = sorted({max(1, int(b)) for b in batch_sizes})
    if not clean_batches:
        clean_batches = [1, 4, 8]

    q_id_map = {"Q4_0": 0, "Q8_0": 1, "Q4_K": 2, "Q6_K": 3, "FP32": 4}
    q_entries: list[str] = []
    for q in clean_quants:
        bw, bb = _QUANT_BLOCK_SPEC_CU.get(q, (256, 144))
        qid = q_id_map.get(q, 2)
        q_entries.append(f'    {{"{q}", {qid}, {bw}, {bb}}}')
    q_init = ",\n".join(q_entries)
    b_init = ", ".join(str(b) for b in clean_batches)

    return f'''// rooflab Layer-0 v3.4 Micro-Probe 3: SASS-Representative Cold-L2 Quantized MMVQ/MMQ eta_q(B) Probe
// Build (verify 0 B spill):
//   nvcc -O3 -std=c++17 -arch=sm_61 --ptxas-options=-v eta_q_anchor_probe.cu -o eta_q_anchor_probe
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

// Exact llama.cpp ggml-common.h block layouts
struct block_q8_1 {{
    half2 ds;      // d (scale), s (sum)
    int32_t qs[8]; // 32 x int8 quantized activations
}};
static_assert(sizeof(block_q8_1) == 36, "block_q8_1 must be 36 bytes");

struct block_q4_0 {{
    uint16_t d;
    uint8_t qs[16];
}};
static_assert(sizeof(block_q4_0) == 18, "block_q4_0 must be 18 bytes");

struct block_q8_0 {{
    uint16_t d;
    int8_t qs[32];
}};
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 must be 34 bytes");

struct block_q4_K {{
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
}};
static_assert(sizeof(block_q4_K) == 144, "block_q4_K must be 144 bytes");

struct block_q6_K {{
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
}};
static_assert(sizeof(block_q6_K) == 210, "block_q6_K must be 210 bytes");

static constexpr int QI4_0 = 4;
static constexpr int QI8_0 = 8;
static constexpr int QI4_K = 32;
static constexpr int QI6_K = 32;

struct QuantSpec {{
    const char* name;
    int quant_id;
    int block_weights;
    int block_bytes;
}};

__device__ __forceinline__ int orion_dp4a(int a, int b, int c) {{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    int sum = c;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {{
        int8_t va = (int8_t)((a >> (8 * i)) & 0xFF);
        int8_t vb = (int8_t)((b >> (8 * i)) & 0xFF);
        sum += (int)va * (int)vb;
    }}
    return sum;
#endif
}}

// Exact llama.cpp 16-bit unaligned loader (get_int_b2) for 18B Q4_0, 34B Q8_0, and 210B Q6_K
__device__ __forceinline__ int32_t get_int_b2(const void* x, int i32) {{
    const uint16_t* x16 = (const uint16_t*)x;
    uint32_t lo = (uint32_t)x16[2 * i32 + 0];
    uint32_t hi = (uint32_t)x16[2 * i32 + 1];
    return (int32_t)(lo | (hi << 16));
}}

__device__ __forceinline__ float half_bits_to_float(uint16_t h) {{
    __half hv = __ushort_as_half(h);
    return __half2float(hv);
}}

// Exact branchless 6-bit scale/min unpack for Q4_K (vecdotq.cuh get_scale_min_k4)
__device__ __forceinline__ void unpack_q4_k_scale_min(
    const uint8_t* scales, int is, uint8_t& sc, uint8_t& m
) {{
    if (is < 4) {{
        sc = scales[is] & 63u;
        m  = scales[is + 4] & 63u;
    }} else {{
        sc = (scales[is + 4] & 0x0Fu) | ((scales[is - 4] >> 6) << 4);
        m  = (scales[is + 4] >> 4)    | ((scales[is]     >> 6) << 4);
    }}
}}

__global__ void l2_flush_kernel(uint32_t* __restrict__ buf, size_t n, uint32_t seed) {{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {{
        buf[i] = (uint32_t)(i + seed);
    }}
}}

// B=1 MMVQ Q4_0: 128 threads (4 warps/block), QI4_0=4, unaligned get_int_b2 + __dp4a + block_q8_1
__global__ void mmvq_q4_0_dp4a_kernel(
    const block_q4_0* __restrict__ w,
    const block_q8_1* __restrict__ x,
    float* __restrict__ y,
    int rows_m,
    int n_blocks_k
) {{
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= rows_m) return;
    const block_q4_0* w_row = w + (size_t)row * (size_t)n_blocks_k;
    float acc = 0.0f;
    for (int ib = lane; ib < n_blocks_k; ib += 32) {{
        const block_q4_0* wb = w_row + ib;
        const block_q8_1* xb = x + ib;
        int sumi = 0;
        #pragma unroll
        for (int i = 0; i < QI4_0; ++i) {{
            int32_t v = get_int_b2(wb->qs, i);
            int32_t lo = (v & 0x0F0F0F0F);
            int32_t hi = ((v >> 4) & 0x0F0F0F0F);
            sumi = orion_dp4a(lo, xb->qs[i], sumi);
            sumi = orion_dp4a(hi, xb->qs[i + 4], sumi);
        }}
        float2 ds = __half22float2(xb->ds);
        float d_w = half_bits_to_float(wb->d);
        acc += d_w * (ds.x * (float)sumi - 8.0f * ds.y);
    }}
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }}
    if (lane == 0) y[row] = acc;
}}

// B=1 MMVQ Q8_0: 128 threads (4 warps/block), QI8_0=8, unaligned get_int_b2 + __dp4a + block_q8_1
__global__ void mmvq_q8_0_dp4a_kernel(
    const block_q8_0* __restrict__ w,
    const block_q8_1* __restrict__ x,
    float* __restrict__ y,
    int rows_m,
    int n_blocks_k
) {{
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= rows_m) return;
    const block_q8_0* w_row = w + (size_t)row * (size_t)n_blocks_k;
    float acc = 0.0f;
    for (int ib = lane; ib < n_blocks_k; ib += 32) {{
        const block_q8_0* wb = w_row + ib;
        const block_q8_1* xb = x + ib;
        int sumi = 0;
        #pragma unroll
        for (int i = 0; i < QI8_0; ++i) {{
            int32_t v = get_int_b2(wb->qs, i);
            sumi = orion_dp4a(v, xb->qs[i], sumi);
        }}
        float2 ds = __half22float2(xb->ds);
        acc += half_bits_to_float(wb->d) * ds.x * (float)sumi;
    }}
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }}
    if (lane == 0) y[row] = acc;
}}

// B=1 MMVQ Q4_K: 128 threads (4 warps/block), aligned int32 loads + 6-bit scale/min unpack + __dp4a
__global__ void mmvq_q4_k_dp4a_kernel(
    const block_q4_K* __restrict__ w,
    const block_q8_1* __restrict__ x,
    float* __restrict__ y,
    int rows_m,
    int n_superblocks_k
) {{
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= rows_m) return;
    const block_q4_K* w_row = w + (size_t)row * (size_t)n_superblocks_k;
    float acc = 0.0f;
    for (int sb = 0; sb < n_superblocks_k; ++sb) {{
        const block_q4_K* wb = w_row + sb;
        const int pair = lane >> 2;      // 0..7 sub-block (32 weights each)
        const int sub_lane = lane & 3;   // 0..3 int32 chunk inside sub-block
        const int32_t* q32 = (const int32_t*)wb->qs;
        int32_t v0 = q32[(pair >> 1) * 8 + sub_lane];
        int32_t v1 = q32[(pair >> 1) * 8 + sub_lane + 4];
        int32_t q_nib0 = (pair & 1) ? ((v0 >> 4) & 0x0F0F0F0F) : (v0 & 0x0F0F0F0F);
        int32_t q_nib1 = (pair & 1) ? ((v1 >> 4) & 0x0F0F0F0F) : (v1 & 0x0F0F0F0F);
        const block_q8_1* xb = x + sb * 8 + pair;
        int sumi = orion_dp4a(q_nib0, xb->qs[sub_lane], 0);
        sumi = orion_dp4a(q_nib1, xb->qs[sub_lane + 4], sumi);
        uint8_t sc = 0, m = 0;
        unpack_q4_k_scale_min(wb->scales, pair, sc, m);
        float2 ds = __half22float2(xb->ds);
        float d = half_bits_to_float(wb->d);
        float dmin = half_bits_to_float(wb->dmin);
        acc += d * (float)sc * ds.x * (float)sumi - dmin * (float)m * ds.y * 0.25f;
    }}
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }}
    if (lane == 0) y[row] = acc;
}}

// B=1 MMVQ Q6_K: 128 threads (4 warps/block), unaligned get_int_b2 + 6-bit ql/qh reassembly + __dp4a
__global__ void mmvq_q6_k_dp4a_kernel(
    const block_q6_K* __restrict__ w,
    const block_q8_1* __restrict__ x,
    float* __restrict__ y,
    int rows_m,
    int n_superblocks_k
) {{
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= rows_m) return;
    const block_q6_K* w_row = w + (size_t)row * (size_t)n_superblocks_k;
    float acc = 0.0f;
    for (int sb = 0; sb < n_superblocks_k; ++sb) {{
        const block_q6_K* wb = w_row + sb;
        int32_t ql_v = get_int_b2(wb->ql, lane);
        int32_t qh_v = get_int_b2(wb->qh, lane & 15);
        int shift_h = ((lane >> 4) & 1) * 4;
        int32_t q6_lo = (ql_v & 0x0F0F0F0F) | (((qh_v >> shift_h) & 0x03030303) << 4);
        int32_t q6_hi = ((ql_v >> 4) & 0x0F0F0F0F) | (((qh_v >> (shift_h + 2)) & 0x03030303) << 4);
        int32_t q6_lo_s = q6_lo - 0x20202020;
        int32_t q6_hi_s = q6_hi - 0x20202020;
        const block_q8_1* xb = x + sb * 8 + (lane >> 2);
        int qidx = (lane & 3) * 2;
        int sumi = orion_dp4a(q6_lo_s, xb->qs[qidx], 0);
        sumi = orion_dp4a(q6_hi_s, xb->qs[qidx + 1], sumi);
        float2 ds = __half22float2(xb->ds);
        float sc = (float)wb->scales[lane >> 1];
        acc += half_bits_to_float(wb->d) * sc * ds.x * (float)sumi;
    }}
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }}
    if (lane == 0) y[row] = acc;
}}

// B=4,8 SMEM-staged MMQ tile kernel: 256 threads (8 warps/block), unaligned vs aligned global->SMEM
// staging + multi-column B-batch __dp4a accumulation from shared memory (mmq-config-pascal-dp4a.cuh)
__global__ void mmq_smem_dp4a_kernel(
    const uint8_t* __restrict__ w_bytes,
    const block_q8_1* __restrict__ x_batch,
    float* __restrict__ y_out,
    int rows_m,
    int cols_k,
    int row_stride_bytes,
    int quant_id,
    int batch_size
) {{
    // 32 rows x 32 int32 weight tile + 8 cols x 32 int32 q8_1 activation tile in SMEM
    __shared__ int32_t tile_w[32 * 32];
    __shared__ int32_t tile_x[8 * 32];
    __shared__ float tile_d[32];

    const int tid = threadIdx.x; // 0..255 (8 warps)
    const int row_base = blockIdx.x * 32;
    const int b_eff = batch_size < 8 ? batch_size : 8;
    const int n_q8_k = cols_k / 32;

    // Each thread computes 1 output row across B columns (8 threads per row accumulate across K/8)
    const int local_r = tid & 31;
    const int k_group = tid >> 5; // 0..7
    const int global_r = row_base + local_r;
    float acc[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};

    const int k_tiles = cols_k / 128; // 128 weights = 4 x q8_1 blocks = 32 int32 per row
    for (int kt = 0; kt < k_tiles; ++kt) {{
        // Stage 1: Global -> SMEM weight tile (exercising get_int_b2 for Q4_0/Q8_0/Q6_K vs aligned Q4_K)
        #pragma unroll
        for (int idx = tid; idx < 32 * 32; idx += 256) {{
            int r = idx >> 5;
            int c = idx & 31;
            int gr = row_base + r;
            int32_t word = 0;
            if (gr < rows_m) {{
                const uint8_t* rp = w_bytes + (size_t)gr * (size_t)row_stride_bytes;
                if (quant_id == 0) {{ // Q4_0 (18B, unaligned get_int_b2)
                    int blk = kt * 4 + (c >> 3);
                    const block_q4_0* wb = ((const block_q4_0*)rp) + blk;
                    int32_t raw = get_int_b2(wb->qs, (c & 7) >> 1);
                    word = (c & 1) ? ((raw >> 4) & 0x0F0F0F0F) : (raw & 0x0F0F0F0F);
                    if (c == 0) tile_d[r] = half_bits_to_float(wb->d);
                }} else if (quant_id == 1) {{ // Q8_0 (34B, unaligned get_int_b2)
                    int blk = kt * 4 + (c >> 3);
                    const block_q8_0* wb = ((const block_q8_0*)rp) + blk;
                    word = get_int_b2(wb->qs, c & 7);
                    if (c == 0) tile_d[r] = half_bits_to_float(wb->d);
                }} else if (quant_id == 2) {{ // Q4_K (144B, aligned 32-bit + scale unpack)
                    const block_q4_K* wb = ((const block_q4_K*)rp) + (kt >> 1);
                    int sub = (kt & 1) * 16 + (c >> 1);
                    const int32_t* q32 = (const int32_t*)wb->qs;
                    int32_t raw = q32[sub & 31];
                    word = (c & 1) ? ((raw >> 4) & 0x0F0F0F0F) : (raw & 0x0F0F0F0F);
                    if (c == 0) {{
                        uint8_t sc = 0, mv = 0;
                        unpack_q4_k_scale_min(wb->scales, kt & 7, sc, mv);
                        tile_d[r] = half_bits_to_float(wb->d) * (float)(sc + 1);
                    }}
                }} else {{ // Q6_K (210B, unaligned get_int_b2 + ql/qh reassembly)
                    const block_q6_K* wb = ((const block_q6_K*)rp) + (kt >> 1);
                    int32_t ql_v = get_int_b2(wb->ql, c);
                    int32_t qh_v = get_int_b2(wb->qh, c & 15);
                    word = ((ql_v & 0x0F0F0F0F) | ((qh_v & 0x03030303) << 4)) - 0x20202020;
                    if (c == 0) tile_d[r] = half_bits_to_float(wb->d) * (float)wb->scales[kt & 15];
                }}
            }}
            tile_w[idx] = word;
        }}
        // Stage 2: Global -> SMEM block_q8_1 activation tile for B columns
        if (tid < b_eff * 32) {{
            int col = tid >> 5;
            int c = tid & 31;
            const block_q8_1* xb = x_batch + (size_t)col * (size_t)n_q8_k + (size_t)(kt * 4 + (c >> 3));
            tile_x[tid] = xb->qs[c & 7];
        }}
        __syncthreads();

        // Stage 3: SMEM -> __dp4a multi-column dot loop
        if (global_r < rows_m) {{
            float d_r = tile_d[local_r];
            #pragma unroll
            for (int b = 0; b < 8; ++b) {{
                if (b < b_eff) {{
                    int sumi = 0;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {{
                        int c = k_group * 4 + j;
                        sumi = orion_dp4a(tile_w[local_r * 32 + c], tile_x[b * 32 + c], sumi);
                    }}
                    acc[b] += d_r * (float)sumi;
                }}
            }}
        }}
        __syncthreads();
    }}

    // Reduce partial sums across 8 k_groups in SMEM (keep __syncthreads uniform across block)
    for (int b = 0; b < b_eff; ++b) {{
        tile_w[k_group * 32 + local_r] = __float_as_int(acc[b]);
        __syncthreads();
        if (k_group == 0 && global_r < rows_m) {{
            float s = 0.0f;
            #pragma unroll
            for (int g = 0; g < 8; ++g) s += __int_as_float(tile_w[g * 32 + local_r]);
            y_out[(size_t)b * (size_t)rows_m + (size_t)global_r] = s;
        }}
        __syncthreads();
    }}
}}

__global__ void fp32_gemv_anchor_kernel(
    const float4* __restrict__ w,
    const float4* __restrict__ x,
    float* __restrict__ y,
    int rows_m,
    int cols_k4,
    int batch_size
) {{
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= rows_m) return;
    const float4* w_row = w + (size_t)row * (size_t)cols_k4;
    const int b_eff = batch_size < 8 ? batch_size : 8;
    float acc[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
    for (int j = lane; j < cols_k4; j += 32) {{
        float4 wv = w_row[j];
        #pragma unroll
        for (int b = 0; b < 8; ++b) {{
            if (b < b_eff) {{
                float4 xv = x[(size_t)b * (size_t)cols_k4 + (size_t)j];
                acc[b] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            }}
        }}
    }}
    for (int b = 0; b < b_eff; ++b) {{
        float v = acc[b];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) y[(size_t)b * (size_t)rows_m + (size_t)row] = v;
    }}
}}

int main() {{
    const int rows_m = {m_rows};
    const int cols_k = {k_cols};
    const int n_samples = {n_samp};
    int dev_l2 = 0;
    cudaDeviceGetAttribute(&dev_l2, cudaDevAttrL2CacheSize, 0);
    size_t min_flush = (size_t){flush_mb} * 1024ULL * 1024ULL;
    size_t l2_2x = (dev_l2 > 0) ? ((size_t)dev_l2 * 2ULL) : min_flush;
    const size_t l2_flush_bytes = (l2_2x > min_flush) ? l2_2x : min_flush;

    const QuantSpec quants[] = {{
{q_init}
    }};
    const int batches[] = {{ {b_init} }};

    uint32_t* d_flush = nullptr;
    block_q8_1* d_x_q8 = nullptr;
    float* d_x_f32 = nullptr;
    float* d_y = nullptr;
    const int n_q8_k = cols_k / 32;
    cudaMalloc(&d_flush, l2_flush_bytes);
    cudaMalloc(&d_x_q8, (size_t)8 * (size_t)n_q8_k * sizeof(block_q8_1));
    cudaMalloc(&d_x_f32, (size_t)8 * (size_t)cols_k * sizeof(float));
    cudaMalloc(&d_y, (size_t)8 * (size_t)rows_m * sizeof(float));
    cudaMemset(d_x_q8, 0x11, (size_t)8 * (size_t)n_q8_k * sizeof(block_q8_1));
    cudaMemset(d_x_f32, 0, (size_t)8 * (size_t)cols_k * sizeof(float));

    cudaEvent_t ev_s = nullptr, ev_e = nullptr;
    cudaEventCreate(&ev_s);
    cudaEventCreate(&ev_e);

    for (const auto& qs : quants) {{
        int blocks_per_row = (cols_k + qs.block_weights - 1) / qs.block_weights;
        size_t row_bytes = (size_t)blocks_per_row * (size_t)qs.block_bytes;
        size_t total_w_bytes = (size_t)rows_m * row_bytes;
        uint8_t* d_w = nullptr;
        cudaMalloc(&d_w, total_w_bytes);
        cudaMemset(d_w, 0x55, total_w_bytes);

        for (int b : batches) {{
            const char* regime = (qs.quant_id == 4) ? "fp32_gemv" : ((b == 1) ? "mmvq_dp4a" : "mmq_smem_dp4a");
            std::vector<double> samples_us;
            samples_us.reserve((size_t)n_samples);
            for (int s = 0; s < n_samples; ++s) {{
                l2_flush_kernel<<<256, 256>>>(d_flush, l2_flush_bytes / 4ULL, (uint32_t)(s + b * 17));
                float ms = 0.0f;
                cudaEventRecord(ev_s);
                if (qs.quant_id == 4) {{
                    fp32_gemv_anchor_kernel<<<(rows_m + 3) / 4, 128>>>(
                        (const float4*)d_w, (const float4*)d_x_f32, d_y, rows_m, cols_k / 4, b
                    );
                }} else if (b == 1) {{
                    int g_mmvq = (rows_m + 3) / 4;
                    if (qs.quant_id == 0) {{
                        mmvq_q4_0_dp4a_kernel<<<g_mmvq, 128>>>((const block_q4_0*)d_w, d_x_q8, d_y, rows_m, cols_k / 32);
                    }} else if (qs.quant_id == 1) {{
                        mmvq_q8_0_dp4a_kernel<<<g_mmvq, 128>>>((const block_q8_0*)d_w, d_x_q8, d_y, rows_m, cols_k / 32);
                    }} else if (qs.quant_id == 2) {{
                        mmvq_q4_k_dp4a_kernel<<<g_mmvq, 128>>>((const block_q4_K*)d_w, d_x_q8, d_y, rows_m, cols_k / 256);
                    }} else {{
                        mmvq_q6_k_dp4a_kernel<<<g_mmvq, 128>>>((const block_q6_K*)d_w, d_x_q8, d_y, rows_m, cols_k / 256);
                    }}
                }} else {{
                    int g_mmq = (rows_m + 31) / 32;
                    mmq_smem_dp4a_kernel<<<g_mmq, 256>>>(
                        d_w, d_x_q8, d_y, rows_m, cols_k, (int)row_bytes, qs.quant_id, b
                    );
                }}
                cudaEventRecord(ev_e);
                cudaEventSynchronize(ev_e);
                cudaEventElapsedTime(&ms, ev_s, ev_e);
                samples_us.push_back((double)ms * 1000.0);
            }}
            std::vector<double> sorted = samples_us;
            std::sort(sorted.begin(), sorted.end());
            double med_us = sorted[sorted.size() / 2];
            double bw_gbps = (med_us > 1e-6) ? (((double)total_w_bytes / 1e9) / (med_us * 1e-6)) : 0.0;
            std::printf(
                "{{\\"mode\\": \\"eta_q_anchor_probe\\", \\"quant\\": \\"%s\\", \\"batch_size\\": %d, "
                "\\"kernel_regime\\": \\"%s\\", \\"rows_m\\": %d, \\"cols_k\\": %d, "
                "\\"bytes_read\\": %zu, \\"median_us\\": %.4f, \\"achieved_bw_gbps\\": %.3f, "
                "\\"l2_flush_bytes\\": %zu}}\\n",
                qs.name, b, regime, rows_m, cols_k, total_w_bytes, med_us, bw_gbps, l2_flush_bytes
            );
        }}
        cudaFree(d_w);
    }}

    cudaEventDestroy(ev_s);
    cudaEventDestroy(ev_e);
    cudaFree(d_flush);
    cudaFree(d_x_q8);
    cudaFree(d_x_f32);
    cudaFree(d_y);
    return 0;
}}
'''


def parse_eta_q_anchor_probe(
    stdout_text: str,
    *,
    peak_vram_bw_gbps: float,
) -> dict[str, Any]:
    """Parse Cold-L2 eta_q_anchor_probe JSON lines and fit B={1, 4, 8} attainment anchors."""
    records: list[dict[str, Any]] = []
    for line in stdout_text.splitlines():
        s = line.strip()
        if not s or not s.startswith("{"):
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("mode") == "eta_q_anchor_probe":
            records.append(obj)
    return fit_eta_q_anchors(records, peak_vram_bw_gbps=peak_vram_bw_gbps)


# ---------------------------------------------------------------------------
# Automated Hot-Window GPU Assembly Auditor (NVIDIA SASS + AMDGCN)
# ---------------------------------------------------------------------------

_RES_ARCH_RE = re.compile(r"^\s*arch\s*=\s*(sm_\d+)\b")
_RES_FUNC_RE = re.compile(r"^\s*Function\s+([^\s:]+)\s*:")
_RES_LINE_RE = re.compile(
    r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)"
)
_SASS_FUNC_RE = re.compile(r"^\s*Function\s*:\s*([^\s]+)")
_SASS_INSN_RE = re.compile(r"/\*([0-9a-fA-F]+)\*/\s*(?:@!?U?P(?:\d+|T)\s+)?([A-Z][A-Z0-9_.]*)\b")
_SASS_MICRO_OUTLINE_FORBIDDEN_OPS: tuple[str, ...] = (
    "STL",
    "LDL",
    "LDG",
    "STG",
    "LDS",
    "STS",
    "LDSM",
    "STSM",
    "ATOM",
    "ATOMS",
    "ATOMG",
    "RED",
    "BAR",
    "CALL",
    "EXIT",
)


def discover_cuobjdump(explicit_path: str | Path | None = None) -> str | None:
    """Locate cuobjdump executable across explicit path, env, PATH, and standard tool dirs."""
    if explicit_path:
        p = Path(explicit_path)
        if p.is_file():
            return str(p)
        found = shutil.which(str(explicit_path))
        if found:
            return found
    env_p = os.environ.get("ORION_CUOBJDUMP", "").strip()
    if env_p and Path(env_p).is_file():
        return env_p
    in_path = shutil.which("cuobjdump")
    if in_path:
        return in_path
    for cand in (
        "/usr/local/cuda/bin/cuobjdump",
        "/opt/cuda/bin/cuobjdump",
    ):
        if Path(cand).is_file():
            return cand
    return None


def parse_cuobjdump_resource_usage(text: str) -> dict[str, dict[str, Any]]:
    """Parse `cuobjdump --dump-resource-usage` output into per-kernel resource dicts."""
    out: dict[str, dict[str, Any]] = {}
    cur_arch = "sm_86"
    cur_fn: str | None = None
    for line in text.splitlines():
        ma = _RES_ARCH_RE.match(line)
        if ma:
            cur_arch = ma.group(1)
            continue
        mf = _RES_FUNC_RE.match(line)
        if mf:
            cur_fn = mf.group(1)
            out.setdefault(
                cur_fn,
                {
                    "name": cur_fn,
                    "arch": cur_arch,
                    "regs": 0,
                    "stack_bytes": 0,
                    "smem_bytes": 0,
                    "local_bytes": 0,
                },
            )
            continue
        if cur_fn:
            mr = _RES_LINE_RE.search(line)
            if mr:
                rec = out[cur_fn]
                rec["arch"] = cur_arch
                rec["regs"] = int(mr.group(1))
                rec["stack_bytes"] = int(mr.group(2))
                rec["smem_bytes"] = int(mr.group(3))
                rec["local_bytes"] = int(mr.group(4))
    return out


def _is_ptxas_micro_outline_stub(
    insns: Sequence[tuple[int, str, str]],
    addr_to_idx: Mapping[int, int],
    caller_pc: int,
    op: str,
    operands: str,
) -> bool:
    """Detect ptxas 12.8 register-only CALL.REL.NOINC warp-shuffle micro-outlining stubs.

    Large cooperative kernels often contain intra-function `CALL.REL.NOINC` jumps to tiny
    `WARPSYNC + SHFL.* + RET.REL.NODEC` stubs (<= 12 insns, zero ABI stack/memory/barrier ops).
    Real external/ABI calls (`CALL.ABS.*` or targets with stack/memory/barrier ops) return False.
    """
    if not (op == "CALL.REL.NOINC" or op.startswith("CALL.REL.NOINC.")):
        return False
    hex_targets = re.findall(r"0x([0-9a-fA-F]+)", operands)
    if not hex_targets:
        return False
    raw_off = int(hex_targets[-1], 16)
    t_idx: int | None = None
    for cand_pc in (raw_off, caller_pc + raw_off, caller_pc + 16 + raw_off):
        if cand_pc in addr_to_idx:
            t_idx = addr_to_idx[cand_pc]
            break
    if t_idx is None:
        return False

    saw_warp_sync_or_shfl = False
    for _, stub_op, _ in insns[t_idx : t_idx + 12]:
        if stub_op == "RET.REL.NODEC" or stub_op.startswith("RET.REL"):
            return saw_warp_sync_or_shfl
        base = stub_op.split(".", 1)[0]
        if base in _SASS_MICRO_OUTLINE_FORBIDDEN_OPS:
            return False
        if base in ("WARPSYNC", "SHFL"):
            saw_warp_sync_or_shfl = True
    return False


def parse_cuobjdump_sass(text: str) -> dict[str, dict[str, Any]]:
    """Parse `cuobjdump --dump-sass` disassembly into per-kernel opcode counters."""
    out: dict[str, dict[str, Any]] = {}
    func_insns: dict[str, list[tuple[int, str, str]]] = {}
    cur: dict[str, Any] | None = None
    cur_insns: list[tuple[int, str, str]] | None = None

    for line in text.splitlines():
        mf = _SASS_FUNC_RE.match(line)
        if mf:
            fn = mf.group(1)
            cur = out.setdefault(
                fn,
                {
                    "name": fn,
                    "isa": "nvidia_sass",
                    "total_insns": 0,
                    "bar_count": 0,
                    "depbar_count": 0,
                    "stl_count": 0,
                    "ldl_count": 0,
                    "spill_ops": 0,
                    "ldg_u16_count": 0,
                    "ldg_u8_count": 0,
                    "ldg_wide_count": 0,
                    "ldg_total_count": 0,
                    "stg_count": 0,
                    "lds_count": 0,
                    "sts_count": 0,
                    "idp_ops": 0,
                    "hmma_ops": 0,
                    "ffma_ops": 0,
                    "imad_compute_ops": 0,
                    "compute_ops": 0,
                    "fma_ops": 0,
                    "unfused_add_ops": 0,
                    "unfused_mul_ops": 0,
                    "data_move_overhead_ops": 0,
                    "shfl_ops": 0,
                    "call_ops": 0,
                    "micro_outline_call_ops": 0,
                },
            )
            cur_insns = func_insns.setdefault(fn, [])
            continue
        if cur is None or cur_insns is None:
            continue
        mi = _SASS_INSN_RE.search(line)
        if not mi:
            continue
        pc = int(mi.group(1), 16)
        op = mi.group(2)
        operands = line[mi.end() :].split(";", 1)[0]
        cur_insns.append((pc, op, operands))
        cur["total_insns"] += 1

        if op == "BAR" or op.startswith("BAR."):
            cur["bar_count"] += 1
        elif op.startswith("DEPBAR"):
            cur["depbar_count"] += 1
        elif op == "STL" or op.startswith("STL."):
            cur["stl_count"] += 1
            cur["spill_ops"] += 1
        elif op == "LDL" or op.startswith("LDL."):
            cur["ldl_count"] += 1
            cur["spill_ops"] += 1
        elif op == "LDG" or op.startswith("LDG."):
            cur["ldg_total_count"] += 1
            parts = set(op.split("."))
            if "U16" in parts or "S16" in parts or "16" in parts:
                cur["ldg_u16_count"] += 1
            elif "U8" in parts or "S8" in parts or "8" in parts:
                cur["ldg_u8_count"] += 1
            else:
                cur["ldg_wide_count"] += 1
        elif op == "STG" or op.startswith("STG."):
            cur["stg_count"] += 1
        elif op == "LDS" or op.startswith("LDS."):
            cur["lds_count"] += 1
        elif op == "STS" or op.startswith("STS."):
            cur["sts_count"] += 1
        elif op.startswith("IDP"):
            cur["idp_ops"] += 1
            cur["compute_ops"] += 1
        elif op.startswith(("HMMA", "IMMA", "DMMA", "BMMA", "QMMA", "GMMA")):
            cur["hmma_ops"] += 1
            cur["compute_ops"] += 1
        elif op.startswith(("FFMA", "HFMA", "DFMA", "FMA")):
            cur["ffma_ops"] += 1
            cur["compute_ops"] += 1
        elif op.startswith(("FMUL", "FADD", "HMUL", "HADD")):
            cur["compute_ops"] += 1
        elif op.startswith("IMAD") and ".MOV" not in op and ".WIDE" not in op and ".IADD" not in op:
            cur["imad_compute_ops"] += 1
            cur["compute_ops"] += 1

        if op.startswith(("FFMA", "DFMA", "HFMA2", "HFMA", "FMA", "IDP.4A", "IDP4A", "HMMA", "IMMA")) or op == "IDP":
            cur["fma_ops"] += 1
        elif op.startswith(("FADD", "DADD", "HADD", "IADD")):
            cur["unfused_add_ops"] += 1
        elif op.startswith(("FMUL", "DMUL", "HMUL", "IMUL")):
            cur["unfused_mul_ops"] += 1
        elif op.startswith("SHFL"):
            cur["shfl_ops"] += 1
            cur["data_move_overhead_ops"] += 1
        elif op.startswith(("PRMT", "LOP3", "MOV")):
            cur["data_move_overhead_ops"] += 1

    for fn, rec in out.items():
        insns = func_insns.get(fn, ())
        addr_to_idx = {pc: idx for idx, (pc, _, _) in enumerate(insns)}
        for pc, op, operands in insns:
            if op == "CALL" or op.startswith("CALL."):
                if _is_ptxas_micro_outline_stub(insns, addr_to_idx, pc, op, operands):
                    rec["micro_outline_call_ops"] += 1
                else:
                    rec["call_ops"] += 1

        comp = max(1, int(rec["compute_ops"]))
        rec["ldg_per_compute"] = round(float(rec["ldg_total_count"]) / float(comp), 3)
        rec["ldg_per_idp"] = round(float(rec["ldg_total_count"]) / float(rec["idp_ops"]), 3) if rec["idp_ops"] > 0 else None
        fma_tot = int(rec["fma_ops"]) + int(rec["unfused_add_ops"]) + int(rec["unfused_mul_ops"])
        rec["fma_efficiency_ratio"] = round(float(rec["fma_ops"]) / float(max(1, fma_tot)), 4)
        rec["compute_to_shuffle_ratio"] = round(float(rec["compute_ops"]) / float(max(1, int(rec["shfl_ops"]))), 4)
    return out


def parse_amdgcn_disasm(text: str) -> dict[str, dict[str, Any]]:
    """Parse AMDGCN disassembly (`llvm-objdump` / `.amdhsa_kernel`) into per-kernel diagnostics."""
    out: dict[str, dict[str, Any]] = {}
    cur: dict[str, Any] | None = None
    lbl_re = re.compile(r"^(?:[0-9a-fA-F]+\s+<([^>]+)>:|\.amdhsa_kernel\s+([^\s]+))")
    vgpr_meta_re = re.compile(r"\.amdhsa_next_free_vgpr\s+(\d+)")
    sgpr_meta_re = re.compile(r"\.amdhsa_next_free_sgpr\s+(\d+)")
    lds_meta_re = re.compile(r"\.amdhsa_group_segment_fixed_size\s+(\d+)")
    vreg_use_re = re.compile(r"\bv(\d+)\b|\bv\[(\d+):(\d+)\]")
    sreg_use_re = re.compile(r"\bs(\d+)\b|\bs\[(\d+):(\d+)\]")
    insn_re = re.compile(r"^\s*(?:[0-9a-fA-F]+:\s+)?([a-z][a-z0-9_]+)\b")

    for line in text.splitlines():
        ml = lbl_re.match(line.strip())
        if ml:
            fn = ml.group(1) or ml.group(2)
            cur = out.setdefault(
                fn,
                {
                    "name": fn,
                    "isa": "amdgcn",
                    "arch": "gfx_amdgcn",
                    "regs": 0,
                    "sgprs": 0,
                    "stack_bytes": 0,
                    "smem_bytes": 0,
                    "local_bytes": 0,
                    "total_insns": 0,
                    "bar_count": 0,
                    "s_waitcnt_count": 0,
                    "spill_ops": 0,
                    "ldg_u16_count": 0,
                    "ldg_wide_count": 0,
                    "ldg_total_count": 0,
                    "compute_ops": 0,
                    "call_ops": 0,
                },
            )
            continue
        if cur is None:
            continue
        mv = vgpr_meta_re.search(line)
        if mv:
            cur["regs"] = max(int(cur["regs"]), int(mv.group(1)))
            continue
        ms = sgpr_meta_re.search(line)
        if ms:
            cur["sgprs"] = max(int(cur["sgprs"]), int(ms.group(1)))
            continue
        md = lds_meta_re.search(line)
        if md:
            cur["smem_bytes"] = max(int(cur["smem_bytes"]), int(md.group(1)))
            continue

        mi = insn_re.match(line)
        if not mi:
            continue
        op = mi.group(1)
        if op.startswith("."):
            continue
        cur["total_insns"] += 1
        for vr in vreg_use_re.finditer(line):
            idx = int(vr.group(1) if vr.group(1) is not None else vr.group(3))
            cur["regs"] = max(int(cur["regs"]), idx + 1)
        for sr in sreg_use_re.finditer(line):
            idx = int(sr.group(1) if sr.group(1) is not None else sr.group(3))
            cur["sgprs"] = max(int(cur["sgprs"]), idx + 1)

        if op == "s_barrier":
            cur["bar_count"] += 1
        elif op == "s_waitcnt" or op.startswith("s_waitcnt_"):
            cur["s_waitcnt_count"] += 1
        elif op.startswith(("scratch_load", "scratch_store")):
            cur["spill_ops"] += 1
        elif op.startswith(("buffer_load", "global_load", "flat_load")):
            cur["ldg_total_count"] += 1
            if "ushort" in op or "sshort" in op or "d16" in op:
                cur["ldg_u16_count"] += 1
            else:
                cur["ldg_wide_count"] += 1
        elif op.startswith(("v_fma", "v_dot", "v_mfma", "v_wmma", "v_mac", "v_mad", "v_fmac")):
            cur["compute_ops"] += 1
        elif op == "s_swappc_b64":
            cur["call_ops"] += 1

    for rec in out.values():
        comp = max(1, int(rec["compute_ops"]))
        rec["ldg_per_compute"] = round(float(rec["ldg_total_count"]) / float(comp), 3)
        rec["ldg_per_idp"] = None
    return out


def analyze_sass_hot_windows(
    kernels: Sequence[Mapping[str, Any]],
    *,
    arch: str = "sm_86",
    threads_per_block: int = 128,
    top_k: int = 10,
) -> dict[str, Any]:
    """Score and rank per-kernel GPU assembly hot windows for spills, narrow LDG.U16, reload ratio, BAR/SMEM, and occ."""
    scored: list[dict[str, Any]] = []
    flag_totals: dict[str, int] = {}

    for raw in kernels:
        rec = dict(raw)
        isa = str(rec.get("isa") or "nvidia_sass")
        k_arch = str(rec.get("arch") or arch)
        regs = int(rec.get("regs", 0) or 0)
        smem = int(rec.get("smem_bytes", 0) or 0)
        stack = int(rec.get("stack_bytes", 0) or 0)
        local_b = int(rec.get("local_bytes", 0) or 0)
        bar = int(rec.get("bar_count", 0) or 0)
        spill = int(rec.get("spill_ops", 0) or 0)
        ldg_u16 = int(rec.get("ldg_u16_count", 0) or 0)
        ldg_wide = int(rec.get("ldg_wide_count", 0) or 0)
        ldg_tot = int(rec.get("ldg_total_count", ldg_u16 + ldg_wide) or 0)
        comp = int(rec.get("compute_ops", 0) or 0)
        idp = int(rec.get("idp_ops", 0) or 0)
        fma_ops = int(rec.get("fma_ops", 0) or 0)
        unfused_add_ops = int(rec.get("unfused_add_ops", 0) or 0)
        unfused_mul_ops = int(rec.get("unfused_mul_ops", 0) or 0)
        data_move_overhead_ops = int(rec.get("data_move_overhead_ops", 0) or 0)
        shfl_ops = int(rec.get("shfl_ops", 0) or 0)
        fma_eff_ratio = float(
            rec.get(
                "fma_efficiency_ratio",
                round(float(fma_ops) / float(max(1, fma_ops + unfused_add_ops + unfused_mul_ops)), 4),
            )
        )
        comp_to_shfl_ratio = float(
            rec.get(
                "compute_to_shuffle_ratio",
                round(float(comp) / float(max(1, shfl_ops)), 4),
            )
        )
        calls = int(rec.get("call_ops", 0) or 0)
        micro_calls = int(rec.get("micro_outline_call_ops", 0) or 0)
        tot_insns = int(rec.get("total_insns", 0) or 0)
        waitcnt = int(rec.get("s_waitcnt_count", 0) or 0)
        ldg_ratio = float(rec.get("ldg_per_compute", round(ldg_tot / float(max(1, comp)), 3)))
        ldg_idp_ratio = (ldg_tot / float(idp)) if idp > 0 else None

        if isa == "amdgcn":
            # Approximate RDNA/CDNA occupancy from 256-VGPR SIMD file (wave32/64)
            waves_by_vgpr = max(1, min(16, 256 // max(1, ((regs + 7) // 8) * 8))) if regs > 0 else 16
            occ_info = {
                "arch": k_arch,
                "active_blocks_per_sm": max(1, waves_by_vgpr // 2),
                "active_warps_per_sm": waves_by_vgpr,
                "occupancy_pct": round(100.0 * waves_by_vgpr / 16.0, 1),
                "limiter": "vgprs" if regs > 64 else "waves",
            }
        else:
            occ_info = compute_occupancy(max(1, regs), smem, threads_per_block, arch=k_arch if k_arch in ARCH_LIMITS else arch)

        flags: list[str] = []
        recs: list[str] = []
        score = 0.0

        if spill > 0 or stack > 0 or local_b > 0:
            flags.append("REGISTER_SPILL")
            recs.append(f"Eliminate local memory spill (STL/LDL={spill}, STACK={stack}B, LOCAL={local_b}B).")
            score += 45.0 + min(30.0, spill * 1.5 + (stack + local_b) / 16.0)

        if ldg_u16 >= 4 and (ldg_u16 / float(max(1, ldg_tot))) >= 0.20:
            flags.append("NARROW_LDG_U16")
            recs.append(f"Replace {ldg_u16} narrow 16-bit LDG.U16 loads with aligned 32/64/128-bit vector loads.")
            score += 22.0 + min(25.0, ldg_u16 * 0.75)

        if (idp >= 4 and ldg_idp_ratio is not None and ldg_idp_ratio > 1.5) or (comp >= 8 and ldg_tot >= 8 and ldg_ratio > 1.5):
            flags.append("WEIGHT_RELOAD_BUG")
            shown_r = ldg_idp_ratio if (idp >= 4 and ldg_idp_ratio is not None) else ldg_ratio
            recs.append(f"High load/compute ratio ({shown_r:.2f} > 1.50): fuse/reuse weights across batch rows in registers.")
            score += 25.0 + min(25.0, (shown_r - 1.5) * 12.0)

        if bar >= 1 and (smem >= 256 or bar >= 2):
            flags.append("BARRIER_SMEM_OVERHEAD")
            recs.append(f"Eliminate BAR.SYNC ({bar}) + SMEM ({smem}B) via warp-shuffle reduction or warp-per-row tile.")
            score += 14.0 + min(18.0, bar * 4.0 + smem / 512.0)

        if regs > 64 or float(occ_info["occupancy_pct"]) < 50.0:
            flags.append("LOW_OCCUPANCY_REG")
            recs.append(f"Reduce register pressure (REG={regs}, occ={occ_info['occupancy_pct']}%) to <= 64 regs.")
            score += 18.0 + min(22.0, max(0, regs - 64) * 0.45)

        if calls > 0:
            flags.append("UNINLINED_CALL")
            recs.append(f"Force-inline {calls} device CALL instruction(s) in hot path.")
            score += 10.0 + min(10.0, calls * 3.0)

        if isa == "amdgcn" and tot_insns >= 16 and (waitcnt / float(tot_insns)) > 0.12:
            flags.append("EXCESSIVE_WAITCNT")
            recs.append(f"Hoist loads and coalesce s_waitcnt ({waitcnt}/{tot_insns} insns).")
            score += 15.0

        for fl in flags:
            flag_totals[fl] = flag_totals.get(fl, 0) + 1

        scored.append({
            "name": str(rec.get("name", "unknown")),
            "isa": isa,
            "arch": occ_info["arch"],
            "regs": regs,
            "stack_bytes": stack,
            "smem_bytes": smem,
            "local_bytes": local_b,
            "occupancy_pct": occ_info["occupancy_pct"],
            "active_warps_per_sm": occ_info["active_warps_per_sm"],
            "limiter": occ_info["limiter"],
            "total_insns": tot_insns,
            "bar_count": bar,
            "spill_ops": spill,
            "ldg_u16_count": ldg_u16,
            "ldg_wide_count": ldg_wide,
            "ldg_total_count": ldg_tot,
            "compute_ops": comp,
            "idp_ops": idp,
            "hmma_ops": int(rec.get("hmma_ops", 0) or 0),
            "ffma_ops": int(rec.get("ffma_ops", 0) or 0),
            "fma_ops": fma_ops,
            "unfused_add_ops": unfused_add_ops,
            "unfused_mul_ops": unfused_mul_ops,
            "data_move_overhead_ops": data_move_overhead_ops,
            "shfl_ops": shfl_ops,
            "fma_efficiency_ratio": round(fma_eff_ratio, 4),
            "compute_to_shuffle_ratio": round(comp_to_shfl_ratio, 4),
            "call_ops": calls,
            "micro_outline_call_ops": micro_calls,
            "s_waitcnt_count": waitcnt,
            "ldg_per_compute": round(ldg_ratio, 3),
            "ldg_per_idp": round(ldg_idp_ratio, 3) if ldg_idp_ratio is not None else None,
            "hot_score": round(score, 2),
            "flags": flags,
            "recommendations": recs,
        })

    scored.sort(key=lambda x: (-x["hot_score"], -x["regs"], x["name"]))
    return {
        "schema_version": "1.0.0",
        "arch": arch,
        "threads_per_block": int(threads_per_block),
        "n_kernels_audited": len(scored),
        "n_kernels_flagged": sum(1 for k in scored if k["flags"]),
        "flag_summary": dict(sorted(flag_totals.items())),
        "top_hot_windows": scored[: max(1, int(top_k))],
        "all_kernels": scored,
    }


def audit_binary_sass(
    binary_path: str | Path,
    *,
    arch: str = "sm_86",
    filter_regex: str | None = None,
    threads_per_block: int = 128,
    top_k: int = 10,
    max_kernels: int = 64,
    cuobjdump_bin: str | Path | None = None,
) -> dict[str, Any]:
    """Run `cuobjdump --dump-resource-usage` + `--dump-sass` on a CUDA binary/shared library (read-only CPU)."""
    bin_p = Path(binary_path)
    if not bin_p.is_file():
        raise FileNotFoundError(f"CUDA binary not found: {bin_p}")
    tool = discover_cuobjdump(cuobjdump_bin)
    if not tool:
        raise FileNotFoundError("cuobjdump executable not found; pass --cuobjdump or offline --sass-log/--resource-log")

    res_cp = subprocess.run(
        [tool, "--dump-resource-usage", str(bin_p)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
        check=False,
    )
    if res_cp.returncode != 0:
        raise RuntimeError(f"cuobjdump --dump-resource-usage failed (rc={res_cp.returncode}): {res_cp.stderr.strip()[:240]}")

    res_map = parse_cuobjdump_resource_usage(res_cp.stdout)
    pat = re.compile(filter_regex, re.IGNORECASE) if filter_regex else None
    matched_names = [fn for fn in sorted(res_map.keys()) if (pat is None or pat.search(fn))]

    # Prioritize highest resource pressure (spills/stack/regs/smem) when capping disassembly budget
    matched_names.sort(
        key=lambda fn: (
            -(res_map[fn]["stack_bytes"] + res_map[fn]["local_bytes"]),
            -res_map[fn]["regs"],
            -res_map[fn]["smem_bytes"],
            fn,
        )
    )
    selected = matched_names[: max(1, int(max_kernels))]

    sass_map: dict[str, dict[str, Any]] = {}
    if selected:
        # Batch up to 16 functions per cuobjdump invocation to keep command lines fast & compact
        batch_sz = 16
        for i in range(0, len(selected), batch_sz):
            chunk = selected[i : i + batch_sz]
            sass_cp = subprocess.run(
                [tool, "--dump-sass", "-fun", ",".join(chunk), str(bin_p)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=240,
                check=False,
            )
            if sass_cp.returncode == 0 and sass_cp.stdout:
                sass_map.update(parse_cuobjdump_sass(sass_cp.stdout))

    merged: list[dict[str, Any]] = []
    for fn in selected:
        item = dict(res_map[fn])
        if fn in sass_map:
            item.update(sass_map[fn])
        merged.append(item)

    rep = analyze_sass_hot_windows(
        merged,
        arch=arch,
        threads_per_block=threads_per_block,
        top_k=top_k,
    )
    rep["binary_name"] = bin_p.name
    rep["total_functions_in_binary"] = len(res_map)
    rep["matched_functions"] = len(matched_names)
    rep["filter_regex"] = filter_regex
    return rep


LAYER_PROBE_SCHEMA_VERSION = "1.0.0"

_LAYER_PROBE_CU_SRC = r'''// Auto-generated by rooflab.cuda_microbench (layer-probe)
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#define LP_CHECK(call) do {                                                \
    cudaError_t _e = (call);                                               \
    if (_e != cudaSuccess) {                                               \
        std::fprintf(stderr, "CUDA_ERR %s:%d %s\n", __FILE__, __LINE__,    \
                     cudaGetErrorString(_e));                              \
        return 2;                                                          \
    }                                                                      \
} while (0)

__global__ void probe_noop_write_kernel(float* out, int idx) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        out[idx & 1023] += 1.0f;
    }
}

__global__ void probe_clock_cal_kernel(int iters, unsigned long long* out_cyc) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        unsigned long long x = 1ULL;
        unsigned long long t0 = clock64();
        #pragma unroll 1
        for (int i = 0; i < iters; ++i) {
            x = (x * 1664525ULL + 1013904223ULL) ^ (x >> 13);
        }
        unsigned long long t1 = clock64();
        out_cyc[0] = (t1 >= t0) ? (t1 - t0) : 0ULL;
        out_cyc[1] = x;
    }
}

__global__ void probe_fma_mix_kernel(int outer_iters, float* out, unsigned long long* cyc) {
    float a0 = 1.001f + 0.001f * threadIdx.x, a1 = 1.002f, a2 = 1.003f, a3 = 1.004f;
    float a4 = 1.005f, a5 = 1.006f, a6 = 1.007f, a7 = 1.008f;
    float c = 0.9999f;
    __syncthreads();
    unsigned long long t0 = clock64();
    #pragma unroll 1
    for (int i = 0; i < outer_iters; ++i) {
        a0 = fmaf(a0, c, 0.0001f); a1 = fmaf(a1, c, 0.0002f);
        a2 = fmaf(a2, c, 0.0003f); a3 = fmaf(a3, c, 0.0004f);
        a4 = fmaf(a4, c, 0.0005f); a5 = fmaf(a5, c, 0.0006f);
        a6 = fmaf(a6, c, 0.0007f); a7 = fmaf(a7, c, 0.0008f);
    }
    unsigned long long t1 = clock64();
    float s = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
    if (threadIdx.x == 0) {
        out[blockIdx.x] = s;
        cyc[blockIdx.x] = (t1 >= t0) ? (t1 - t0) : 0ULL;
    }
}

__global__ void probe_add_shfl_mix_kernel(int outer_iters, float* out, unsigned long long* cyc) {
    float a0 = 1.001f + 0.001f * threadIdx.x, a1 = 1.002f, a2 = 1.003f, a3 = 1.004f;
    float a4 = 1.005f, a5 = 1.006f, a6 = 1.007f, a7 = 1.008f;
    float c = 0.9999f;
    __syncthreads();
    unsigned long long t0 = clock64();
    #pragma unroll 1
    for (int i = 0; i < outer_iters; ++i) {
        a0 = __fadd_rn(__fmul_rn(a0, c), 0.0001f);
        a1 = __fadd_rn(__fmul_rn(a1, c), 0.0002f);
        a2 = __fadd_rn(__fmul_rn(a2, c), 0.0003f);
        a3 = __fadd_rn(__fmul_rn(a3, c), 0.0004f);
        a4 = __fadd_rn(__fmul_rn(a4, c), 0.0005f);
        a5 = __fadd_rn(__fmul_rn(a5, c), 0.0006f);
        a6 = __fadd_rn(__fmul_rn(a6, c), 0.0007f);
        a7 = __fadd_rn(__fmul_rn(a7, c), 0.0008f);
        a0 = __fadd_rn(a0, __fmul_rn(__shfl_xor_sync(0xffffffffu, a1, 1), 1e-6f));
        a2 = __fadd_rn(a2, __fmul_rn(__shfl_xor_sync(0xffffffffu, a3, 2), 1e-6f));
        a4 = __fadd_rn(a4, __fmul_rn(__shfl_xor_sync(0xffffffffu, a5, 4), 1e-6f));
        a6 = __fadd_rn(a6, __fmul_rn(__shfl_xor_sync(0xffffffffu, a7, 8), 1e-6f));
    }
    unsigned long long t1 = clock64();
    float s = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
    if (threadIdx.x == 0) {
        out[blockIdx.x] = s;
        cyc[blockIdx.x] = (t1 >= t0) ? (t1 - t0) : 0ULL;
    }
}

__global__ void probe_occ_lowreg_kernel(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] * 1.001f + 0.5f;
}

__global__ void probe_occ_medreg_kernel(const float* in, float* out, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float r[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) r[k] = in[(tid + k * 7) % n];
    #pragma unroll
    for (int k = 0; k < 16; ++k) r[k] = fmaf(r[k], 1.001f, r[(k + 5) & 15]);
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) acc += r[k];
    if (tid < n) out[tid] = acc;
}

__global__ void probe_occ_hireg_kernel(const float* in, float* out, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float r[44];
    #pragma unroll
    for (int k = 0; k < 44; ++k) r[k] = in[(tid + k * 13) % n];
    #pragma unroll
    for (int k = 0; k < 44; ++k) r[k] = fmaf(r[k], 1.0003f, r[(k + 17) % 44]);
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 44; ++k) acc += r[k];
    if (tid < n) out[tid] = acc;
}

template <int CacheMode>
__global__ void probe_uint4_ws_read_kernel(const uint4* __restrict__ buf, size_t n_u4, int passes, uint32_t* out) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    #pragma unroll 1
    for (int p = 0; p < passes; ++p) {
        for (size_t idx = tid; idx < n_u4; idx += stride) {
            uint4 v;
            if constexpr (CacheMode == 0) {
                // L1 + L2 cached read-only path (__ldg -> ld.global.nc)
                v = __ldg(&buf[idx]);
            } else if constexpr (CacheMode == 1) {
                // L2-only bypass-L1 path (__ldcg -> ld.global.cg)
                v = __ldcg(&buf[idx]);
            } else {
                // Streaming evict-first DRAM path (__ldcs -> ld.global.cs)
                v = __ldcs(&buf[idx]);
            }
            acc ^= (v.x + v.y) ^ (v.z + v.w);
        }
    }
    if ((threadIdx.x & 31) == 0 && (acc == 0xdeadbeefu)) {
        out[blockIdx.x] = acc;
    }
}

__global__ void probe_threadfence_kernel(int iters, int do_fence, volatile uint32_t* gbuf, unsigned long long* out_cyc) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        unsigned long long t0 = clock64();
        #pragma unroll 1
        for (int i = 0; i < iters; ++i) {
            gbuf[i & 15] = (uint32_t)i;
            if (do_fence) __threadfence();
        }
        unsigned long long t1 = clock64();
        out_cyc[0] = (t1 >= t0) ? (t1 - t0) : 0ULL;
    }
}

__global__ void probe_atomic_barrier_kernel(
    int n_bars,
    volatile int* counter,
    volatile int* sense,
    unsigned long long max_spin_cycles,
    int* timeout_flag
) {
    int local_sense = 0;
    int gsize = gridDim.x;
    #pragma unroll 1
    for (int b = 0; b < n_bars; ++b) {
        __syncthreads();
        if (threadIdx.x == 0) {
            local_sense = 1 - local_sense;
            __threadfence();
            int arrived = atomicAdd((int*)counter, 1);
            if (arrived == gsize - 1) {
                *counter = 0;
                __threadfence();
                *sense = local_sense;
            } else {
                unsigned long long t_start = clock64();
                while (*sense != local_sense) {
                    if ((clock64() - t_start) > max_spin_cycles) {
                        atomicExch(timeout_flag, 1);
                        break;
                    }
                }
            }
        }
        __syncthreads();
    }
}

static double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int main(int argc, char** argv) {
    const bool warmup_only = (argc > 1 && std::strcmp(argv[1], "--warmup-only") == 0);
    const auto t_proc0 = std::chrono::steady_clock::now();
    auto elapsed_ms_since_start = [&]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_proc0).count();
    };
    int dev = 0;
    LP_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    LP_CHECK(cudaGetDeviceProperties(&prop, dev));

    int sm_count = prop.multiProcessorCount;
    int l2_bytes = 0, smem_per_sm = 0, smem_optin = 0, clock_khz = 0;
    cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev);
    cudaDeviceGetAttribute(&smem_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev);
    cudaDeviceGetAttribute(&smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, dev);

    size_t free_b = 0, total_b = 0;
    LP_CHECK(cudaMemGetInfo(&free_b, &total_b));

    cudaStream_t stream = nullptr;
    LP_CHECK(cudaStreamCreate(&stream));
    cudaEvent_t ev_s = nullptr, ev_e = nullptr;
    LP_CHECK(cudaEventCreate(&ev_s));
    LP_CHECK(cudaEventCreate(&ev_e));

    // Allocate up to 256 MiB uint4 buffer (clamped to 25% of free VRAM for small GPUs)
    size_t cap_mb = (free_b / (4ULL * 1024ULL * 1024ULL));
    size_t buf_mb = std::min<size_t>(256ULL, std::max<size_t>(32ULL, cap_mb));
    size_t buf_bytes = buf_mb * 1024ULL * 1024ULL;
    size_t buf_u4 = buf_bytes / sizeof(uint4);

    uint4* d_big = nullptr;
    uint32_t* d_sink = nullptr;
    float* d_out = nullptr;
    unsigned long long* d_cyc = nullptr;
    LP_CHECK(cudaMalloc(&d_big, buf_bytes));
    LP_CHECK(cudaMemsetAsync(d_big, 0x3c, buf_bytes, stream));
    LP_CHECK(cudaMalloc(&d_sink, 4096 * sizeof(uint32_t)));
    LP_CHECK(cudaMemsetAsync(d_sink, 0, 4096 * sizeof(uint32_t), stream));
    LP_CHECK(cudaMalloc(&d_out, 4096 * sizeof(float)));
    LP_CHECK(cudaMalloc(&d_cyc, 4096 * sizeof(unsigned long long)));
    LP_CHECK(cudaStreamSynchronize(stream));

    if (warmup_only) {
        int grid_warm = std::min(sm_count * 4, 1024);
        size_t warm_u4 = std::min<size_t>(buf_u4, (64ULL * 1024ULL * 1024ULL) / sizeof(uint4));
        probe_uint4_ws_read_kernel<1><<<grid_warm, 256, 0, stream>>>(d_big, warm_u4, 6, d_sink);
        probe_fma_mix_kernel<<<grid_warm, 128, 0, stream>>>(4000, d_out, d_cyc);
        LP_CHECK(cudaStreamSynchronize(stream));
        std::printf("{\"mode\":\"layer_probe_warmup\",\"ok\":true}\n");
        cudaEventDestroy(ev_s);
        cudaEventDestroy(ev_e);
        cudaStreamDestroy(stream);
        cudaFree(d_big);
        cudaFree(d_sink);
        cudaFree(d_out);
        cudaFree(d_cyc);
        return 0;
    }

    // 1. Empirical boost clock calibration via two iteration counts
    double nominal_ghz = (clock_khz > 0) ? ((double)clock_khz / 1e6) : 1.5;
    double measured_sm_ghz = nominal_ghz;
    {
        unsigned long long h_c1[2]{}, h_c2[2]{};
        float ms1 = 0.0f, ms2 = 0.0f;
        probe_clock_cal_kernel<<<1, 1, 0, stream>>>(100000, d_cyc);
        cudaStreamSynchronize(stream);
        cudaEventRecord(ev_s, stream);
        probe_clock_cal_kernel<<<1, 1, 0, stream>>>(200000, d_cyc);
        cudaEventRecord(ev_e, stream);
        cudaEventSynchronize(ev_e);
        cudaEventElapsedTime(&ms1, ev_s, ev_e);
        cudaMemcpy(h_c1, d_cyc, sizeof(h_c1), cudaMemcpyDeviceToHost);

        cudaEventRecord(ev_s, stream);
        probe_clock_cal_kernel<<<1, 1, 0, stream>>>(1200000, d_cyc);
        cudaEventRecord(ev_e, stream);
        cudaEventSynchronize(ev_e);
        cudaEventElapsedTime(&ms2, ev_s, ev_e);
        cudaMemcpy(h_c2, d_cyc, sizeof(h_c2), cudaMemcpyDeviceToHost);

        double d_ms = (double)ms2 - (double)ms1;
        if (d_ms > 0.05 && h_c2[0] > h_c1[0]) {
            double ghz = (double)(h_c2[0] - h_c1[0]) / (d_ms * 1e6);
            if (ghz > 0.3 && ghz < 4.5) measured_sm_ghz = ghz;
        }
    }

    // 2. alpha_fma_vs_add_shfl (cycles per op ratio)
    double alpha_fma_vs_add_shfl = 1.0;
    double cycles_fma_op = 0.0, cycles_add_shfl_op = 0.0;
    {
        int nblk = std::min(sm_count * 2, 256);
        int inner_iters = 2048;
        std::vector<unsigned long long> h_cyc((size_t)nblk);
        probe_fma_mix_kernel<<<nblk, 256, 0, stream>>>(256, d_out, d_cyc);
        probe_add_shfl_mix_kernel<<<nblk, 256, 0, stream>>>(256, d_out, d_cyc);
        cudaStreamSynchronize(stream);

        probe_fma_mix_kernel<<<nblk, 256, 0, stream>>>(inner_iters, d_out, d_cyc);
        cudaStreamSynchronize(stream);
        cudaMemcpy(h_cyc.data(), d_cyc, (size_t)nblk * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
        std::vector<double> f_samples;
        for (auto v : h_cyc) if (v > 0) f_samples.push_back((double)v / (double)(inner_iters * 8));
        cycles_fma_op = median_of(f_samples);

        probe_add_shfl_mix_kernel<<<nblk, 256, 0, stream>>>(inner_iters, d_out, d_cyc);
        cudaStreamSynchronize(stream);
        cudaMemcpy(h_cyc.data(), d_cyc, (size_t)nblk * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
        std::vector<double> a_samples;
        for (auto v : h_cyc) if (v > 0) a_samples.push_back((double)v / (double)(inner_iters * 8));
        cycles_add_shfl_op = median_of(a_samples);

        if (cycles_fma_op > 0.0 && cycles_add_shfl_op > 0.0) {
            alpha_fma_vs_add_shfl = cycles_add_shfl_op / cycles_fma_op;
        }
    }

    // 3. max_co_resident_blocks(regs, smem) matrix
    struct OccEntry { const char* tag; int regs; int local_b; int smem; int b128; int b256; };
    std::vector<OccEntry> occ_table;
    int max_co_res_default = 0;
    {
        const void* fns[3] = {
            (const void*)probe_occ_lowreg_kernel,
            (const void*)probe_occ_medreg_kernel,
            (const void*)probe_occ_hireg_kernel,
        };
        const char* tags[3] = {"low_reg", "med_reg", "high_reg"};
        const int smems[5] = {0, 16384, 32768, 49152, 65536};
        for (int i = 0; i < 3; ++i) {
            cudaFuncAttributes attr{};
            cudaFuncGetAttributes(&attr, fns[i]);
            if (smem_optin >= 65536) {
                cudaFuncSetAttribute(fns[i], cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
            }
            for (int si = 0; si < 5; ++si) {
                int sm = smems[si];
                int b128 = 0, b256 = 0;
                if (sm <= std::max(49152, smem_optin)) {
                    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b128, fns[i], 128, (size_t)sm);
                    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b256, fns[i], 256, (size_t)sm);
                }
                if (i == 0 && si == 0) max_co_res_default = b128 * sm_count;
                occ_table.push_back({tags[i], attr.numRegs, (int)attr.localSizeBytes, sm, b128, b256});
            }
        }
    }

    // 4. Dedicated L2-cold streaming bandwidth across 3 cache paths (__ldcg, __ldg, __ldcs)
    double vram_stream_gbps = 0.0;       // __ldcg (L2-only bypass L1) baseline streaming VRAM
    double vram_stream_ldg_gbps = 0.0;   // __ldg (L1+L2 cached path)
    double vram_stream_ldcs_gbps = 0.0;  // __ldcs (streaming evict-first DRAM path)
    double ldcs_2mb_gbps = 0.0;          // __ldcs at 2 MiB L2-sized working set
    struct WsPoint { double mb; double gbps; int passes; double kernel_us; double t_start_ms; double t_end_ms; };
    auto measure_stream_mode = [&](int cache_mode, size_t n_u4, int passes, int reps) -> double {
        int grid_full = std::min(sm_count * 8, 2048);
        size_t n_bytes = n_u4 * sizeof(uint4);
        for (int w = 0; w < 2; ++w) {
            if (cache_mode == 0) probe_uint4_ws_read_kernel<0><<<grid_full, 256, 0, stream>>>(d_big, n_u4, 1, d_sink);
            else if (cache_mode == 1) probe_uint4_ws_read_kernel<1><<<grid_full, 256, 0, stream>>>(d_big, n_u4, 1, d_sink);
            else probe_uint4_ws_read_kernel<2><<<grid_full, 256, 0, stream>>>(d_big, n_u4, 1, d_sink);
        }
        cudaStreamSynchronize(stream);
        std::vector<double> gbps_samples;
        for (int it = 0; it < reps; ++it) {
            float ms = 0.0f;
            cudaEventRecord(ev_s, stream);
            if (cache_mode == 0) probe_uint4_ws_read_kernel<0><<<grid_full, 256, 0, stream>>>(d_big, n_u4, passes, d_sink);
            else if (cache_mode == 1) probe_uint4_ws_read_kernel<1><<<grid_full, 256, 0, stream>>>(d_big, n_u4, passes, d_sink);
            else probe_uint4_ws_read_kernel<2><<<grid_full, 256, 0, stream>>>(d_big, n_u4, passes, d_sink);
            cudaEventRecord(ev_e, stream);
            cudaEventSynchronize(ev_e);
            cudaEventElapsedTime(&ms, ev_s, ev_e);
            if (ms > 0.0f) gbps_samples.push_back(((double)n_bytes * (double)passes) / ((double)ms * 1e6));
        }
        return median_of(gbps_samples);
    };
    {
        vram_stream_gbps = measure_stream_mode(1, buf_u4, 1, 8);
        vram_stream_ldg_gbps = measure_stream_mode(0, buf_u4, 1, 5);
        vram_stream_ldcs_gbps = measure_stream_mode(2, buf_u4, 1, 6);
        size_t u4_2mb = std::min<size_t>(buf_u4, (2ULL * 1024ULL * 1024ULL) / sizeof(uint4));
        ldcs_2mb_gbps = measure_stream_mode(2, u4_2mb, 128, 5);
    }

    // 4b. L1+L2 Working-Set Sweep (__ldg, CacheMode=0) -> L1_bw_gbps & L1_cliff_mb
    const double l1_mbs[] = {0.03125, 0.0625, 0.125, 0.25, 0.5, 1.0, 4.0, 16.0};
    std::vector<WsPoint> l1_ldg_curve;
    double l1_bw_gbps = vram_stream_ldg_gbps;
    double l1_cliff_mb = 0.125;
    {
        int grid_ws = std::min(sm_count * 4, 1024);
        size_t target_bytes = 512ULL * 1024ULL * 1024ULL;
        for (double w_mb : l1_mbs) {
            if (w_mb > (double)buf_mb + 0.01) continue;
            size_t w_bytes = (size_t)(w_mb * 1024.0 * 1024.0);
            size_t w_u4 = std::max<size_t>(512ULL, w_bytes / sizeof(uint4));
            w_bytes = w_u4 * sizeof(uint4);
            int passes = (int)std::max<size_t>(1ULL, std::min<size_t>(4096ULL, target_bytes / w_bytes));
            probe_uint4_ws_read_kernel<0><<<grid_ws, 256, 0, stream>>>(d_big, w_u4, 2, d_sink);
            cudaStreamSynchronize(stream);
            double ts_ms = elapsed_ms_since_start();
            std::vector<double> pts;
            for (int r = 0; r < 5; ++r) {
                float ms = 0.0f;
                cudaEventRecord(ev_s, stream);
                probe_uint4_ws_read_kernel<0><<<grid_ws, 256, 0, stream>>>(d_big, w_u4, passes, d_sink);
                cudaEventRecord(ev_e, stream);
                cudaEventSynchronize(ev_e);
                cudaEventElapsedTime(&ms, ev_s, ev_e);
                if (ms > 0.0f) pts.push_back(((double)w_bytes * (double)passes) / ((double)ms * 1e6));
            }
            double te_ms = elapsed_ms_since_start();
            double g = median_of(pts);
            double kernel_us = (g > 0.0) ? (((double)w_bytes * (double)passes) / (g * 1000.0)) : 0.0;
            l1_ldg_curve.push_back({w_mb, g, passes, kernel_us, ts_ms, te_ms});
        }
        double peak_l1 = 0.0;
        for (const auto& pt : l1_ldg_curve) {
            if (pt.mb <= 0.13 && pt.gbps > peak_l1) peak_l1 = pt.gbps;
        }
        if (peak_l1 > 0.0) l1_bw_gbps = peak_l1;
    }

    // 5. L2-only Working-Set Sweep (__ldcg, CacheMode=1) -> L2_bw_gbps & L2_cliff_mb
    const double ws_mbs[] = {0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 128.0, 256.0};
    std::vector<WsPoint> ws_curve;
    double l2_hw_mb = (double)l2_bytes / (1024.0 * 1024.0);
    double l2_bw_gbps = vram_stream_gbps;
    double l2_cliff_mb = l2_hw_mb;
    {
        int grid_ws = std::min(sm_count * 4, 1024);
        // Active-clock warmup before L2 sweep so SM/memory clocks exit P8 idle before sampling.
        size_t warm_u4 = std::min<size_t>(buf_u4, (64ULL * 1024ULL * 1024ULL) / sizeof(uint4));
        probe_uint4_ws_read_kernel<1><<<grid_ws, 256, 0, stream>>>(d_big, warm_u4, 4, d_sink);
        cudaStreamSynchronize(stream);
        size_t target_bytes = 1024ULL * 1024ULL * 1024ULL;
        for (double w_mb : ws_mbs) {
            if (w_mb > (double)buf_mb + 0.01) continue;
            size_t w_bytes = (size_t)(w_mb * 1024.0 * 1024.0);
            size_t w_u4 = std::max<size_t>(1024ULL, w_bytes / sizeof(uint4));
            w_bytes = w_u4 * sizeof(uint4);
            int passes = (int)std::max<size_t>(1ULL, std::min<size_t>(2048ULL, target_bytes / w_bytes));
            probe_uint4_ws_read_kernel<1><<<grid_ws, 256, 0, stream>>>(d_big, w_u4, 2, d_sink);
            cudaStreamSynchronize(stream);
            double ts_ms = elapsed_ms_since_start();
            std::vector<double> pts;
            for (int r = 0; r < 5; ++r) {
                float ms = 0.0f;
                cudaEventRecord(ev_s, stream);
                probe_uint4_ws_read_kernel<1><<<grid_ws, 256, 0, stream>>>(d_big, w_u4, passes, d_sink);
                cudaEventRecord(ev_e, stream);
                cudaEventSynchronize(ev_e);
                cudaEventElapsedTime(&ms, ev_s, ev_e);
                if (ms > 0.0f) {
                    pts.push_back(((double)w_bytes * (double)passes) / ((double)ms * 1e6));
                }
            }
            double te_ms = elapsed_ms_since_start();
            double g = median_of(pts);
            double kernel_us = (g > 0.0) ? (((double)w_bytes * (double)passes) / (g * 1000.0)) : 0.0;
            ws_curve.push_back({w_mb, g, passes, kernel_us, ts_ms, te_ms});
        }
        double peak_l2 = 0.0;
        for (const auto& pt : ws_curve) {
            if (pt.mb <= std::max(0.5, l2_hw_mb * 0.85) && pt.gbps > peak_l2) {
                peak_l2 = pt.gbps;
            }
        }
        if (peak_l2 > 0.0) l2_bw_gbps = peak_l2;
        double half_bw = 0.5 * (l2_bw_gbps + vram_stream_gbps);
        for (size_t i = 1; i < ws_curve.size(); ++i) {
            if (ws_curve[i].gbps <= half_bw && ws_curve[i - 1].gbps > half_bw) {
                double span = ws_curve[i - 1].gbps - ws_curve[i].gbps;
                double frac = (span > 1e-6) ? ((ws_curve[i - 1].gbps - half_bw) / span) : 0.5;
                l2_cliff_mb = ws_curve[i - 1].mb + frac * (ws_curve[i].mb - ws_curve[i - 1].mb);
                break;
            }
        }
        double half_l1_bw = 0.5 * (l1_bw_gbps + l2_bw_gbps);
        for (size_t i = 1; i < l1_ldg_curve.size(); ++i) {
            if (l1_ldg_curve[i].gbps <= half_l1_bw && l1_ldg_curve[i - 1].gbps > half_l1_bw) {
                double span = l1_ldg_curve[i - 1].gbps - l1_ldg_curve[i].gbps;
                double frac = (span > 1e-6) ? ((l1_ldg_curve[i - 1].gbps - half_l1_bw) / span) : 0.5;
                l1_cliff_mb = l1_ldg_curve[i - 1].mb + frac * (l1_ldg_curve[i].mb - l1_ldg_curve[i - 1].mb);
                break;
            }
        }
    }

    // 6. cuda_graph_us_per_node (100-node vs 1-node)
    double cuda_graph_launch_overhead_us = 0.0;
    double cuda_graph_us_per_node = 0.0;
    {
        auto measure_n_graph = [&](int n_nodes) -> double {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ge = nullptr;
            cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
            for (int i = 0; i < n_nodes; ++i) {
                probe_noop_write_kernel<<<1, 1, 0, stream>>>(d_out, i);
            }
            cudaStreamEndCapture(stream, &g);
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
            cudaGraphInstantiate(&ge, g, 0);
#else
            cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0);
#endif
            for (int w = 0; w < 10; ++w) cudaGraphLaunch(ge, stream);
            cudaStreamSynchronize(stream);
            std::vector<double> us;
            for (int r = 0; r < 10; ++r) {
                float ms = 0.0f;
                cudaEventRecord(ev_s, stream);
                for (int k = 0; k < 20; ++k) cudaGraphLaunch(ge, stream);
                cudaEventRecord(ev_e, stream);
                cudaEventSynchronize(ev_e);
                cudaEventElapsedTime(&ms, ev_s, ev_e);
                us.push_back((double)ms * 1000.0 / 20.0);
            }
            cudaGraphExecDestroy(ge);
            cudaGraphDestroy(g);
            return median_of(us);
        };
        double t1 = measure_n_graph(1);
        double t100 = measure_n_graph(100);
        cuda_graph_launch_overhead_us = t1;
        cuda_graph_us_per_node = std::max(0.0, (t100 - t1) / 99.0);
    }

    // 7. threadfence_us
    double threadfence_us = 0.0;
    {
        uint32_t* d_tf = d_sink;
        unsigned long long c_un = 0, c_fn = 0;
        probe_threadfence_kernel<<<1, 1, 0, stream>>>(50, 0, (volatile uint32_t*)d_tf, d_cyc);
        probe_threadfence_kernel<<<1, 1, 0, stream>>>(50, 1, (volatile uint32_t*)d_tf, d_cyc);
        cudaStreamSynchronize(stream);

        std::vector<double> tf_samples;
        for (int r = 0; r < 5; ++r) {
            probe_threadfence_kernel<<<1, 1, 0, stream>>>(400, 0, (volatile uint32_t*)d_tf, d_cyc);
            cudaStreamSynchronize(stream);
            cudaMemcpy(&c_un, d_cyc, sizeof(unsigned long long), cudaMemcpyDeviceToHost);

            probe_threadfence_kernel<<<1, 1, 0, stream>>>(400, 1, (volatile uint32_t*)d_tf, d_cyc);
            cudaStreamSynchronize(stream);
            cudaMemcpy(&c_fn, d_cyc, sizeof(unsigned long long), cudaMemcpyDeviceToHost);

            if (c_fn > c_un) {
                tf_samples.push_back((double)(c_fn - c_un) / (400.0 * measured_sm_ghz * 1000.0));
            }
        }
        threadfence_us = median_of(tf_samples);
    }

    // 8. atomic_grid_barrier_us (strictly occupancy-checked gridDim.x <= max_b * sm_count)
    double atomic_grid_barrier_us = 0.0;
    int barrier_safe_grid = 0;
    int barrier_max_blocks_per_sm = 0;
    int barrier_timed_out = 0;
    {
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&barrier_max_blocks_per_sm, probe_atomic_barrier_kernel, 128, 0);
        int hard_cap = barrier_max_blocks_per_sm * sm_count;
        barrier_safe_grid = (barrier_max_blocks_per_sm > 0) ? std::min(sm_count, hard_cap) : 0;
        if (barrier_safe_grid > 0 && barrier_safe_grid <= hard_cap) {
            int* d_ctr = nullptr;
            int* d_sen = nullptr;
            int* d_to = nullptr;
            LP_CHECK(cudaMalloc(&d_ctr, sizeof(int)));
            LP_CHECK(cudaMalloc(&d_sen, sizeof(int)));
            LP_CHECK(cudaMalloc(&d_to, sizeof(int)));
            LP_CHECK(cudaMemsetAsync(d_ctr, 0, sizeof(int), stream));
            LP_CHECK(cudaMemsetAsync(d_sen, 0, sizeof(int), stream));
            LP_CHECK(cudaMemsetAsync(d_to, 0, sizeof(int), stream));
            unsigned long long spin_cap = (unsigned long long)(measured_sm_ghz * 1e9 * 0.25);

            // 1 warmup pass (1 barrier)
            probe_atomic_barrier_kernel<<<barrier_safe_grid, 128, 0, stream>>>(1, d_ctr, d_sen, spin_cap, d_to);
            cudaStreamSynchronize(stream);

            std::vector<double> b_samples;
            for (int r = 0; r < 5; ++r) {
                float ms0 = 0.0f, ms100 = 0.0f;
                LP_CHECK(cudaMemsetAsync(d_ctr, 0, sizeof(int), stream));
                LP_CHECK(cudaMemsetAsync(d_sen, 0, sizeof(int), stream));
                cudaEventRecord(ev_s, stream);
                probe_atomic_barrier_kernel<<<barrier_safe_grid, 128, 0, stream>>>(0, d_ctr, d_sen, spin_cap, d_to);
                cudaEventRecord(ev_e, stream);
                cudaEventSynchronize(ev_e);
                cudaEventElapsedTime(&ms0, ev_s, ev_e);

                LP_CHECK(cudaMemsetAsync(d_ctr, 0, sizeof(int), stream));
                LP_CHECK(cudaMemsetAsync(d_sen, 0, sizeof(int), stream));
                cudaEventRecord(ev_s, stream);
                probe_atomic_barrier_kernel<<<barrier_safe_grid, 128, 0, stream>>>(100, d_ctr, d_sen, spin_cap, d_to);
                cudaEventRecord(ev_e, stream);
                cudaEventSynchronize(ev_e);
                cudaEventElapsedTime(&ms100, ev_s, ev_e);

                cudaMemcpy(&barrier_timed_out, d_to, sizeof(int), cudaMemcpyDeviceToHost);
                if (barrier_timed_out) break;
                b_samples.push_back(std::max(0.0, ((double)ms100 - (double)ms0) * 1000.0 / 100.0));
            }
            if (!barrier_timed_out && !b_samples.empty()) {
                atomic_grid_barrier_us = median_of(b_samples);
            }
            cudaFree(d_ctr);
            cudaFree(d_sen);
            cudaFree(d_to);
        }
    }

    // 9. Pinned PCIe D2H / H2D & 1 MiB (262144*4 B) logits D2H latency
    double pcie_d2h_gbps = 0.0, pcie_h2d_gbps = 0.0, pcie_logits_1mb_d2h_us = 0.0;
    {
        size_t pcie_bytes = 16ULL * 1024ULL * 1024ULL;
        size_t logits_bytes = 262144ULL * 4ULL;  // 1,048,576 B (exact 262k vocab FP32 logits)
        void* h_pinned = nullptr;
        LP_CHECK(cudaHostAlloc(&h_pinned, pcie_bytes, cudaHostAllocDefault));
        std::memset(h_pinned, 0x5a, pcie_bytes);

        for (int w = 0; w < 3; ++w) {
            cudaMemcpyAsync(h_pinned, d_big, pcie_bytes, cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(d_big, h_pinned, pcie_bytes, cudaMemcpyHostToDevice, stream);
        }
        cudaStreamSynchronize(stream);

        std::vector<double> d2h_samples, h2d_samples, log_samples;
        for (int r = 0; r < 8; ++r) {
            float ms_d = 0.0f, ms_h = 0.0f, ms_l = 0.0f;
            cudaEventRecord(ev_s, stream);
            cudaMemcpyAsync(h_pinned, d_big, pcie_bytes, cudaMemcpyDeviceToHost, stream);
            cudaEventRecord(ev_e, stream);
            cudaEventSynchronize(ev_e);
            cudaEventElapsedTime(&ms_d, ev_s, ev_e);
            if (ms_d > 0.0f) d2h_samples.push_back((double)pcie_bytes / ((double)ms_d * 1e6));

            cudaEventRecord(ev_s, stream);
            cudaMemcpyAsync(d_big, h_pinned, pcie_bytes, cudaMemcpyHostToDevice, stream);
            cudaEventRecord(ev_e, stream);
            cudaEventSynchronize(ev_e);
            cudaEventElapsedTime(&ms_h, ev_s, ev_e);
            if (ms_h > 0.0f) h2d_samples.push_back((double)pcie_bytes / ((double)ms_h * 1e6));

            cudaEventRecord(ev_s, stream);
            cudaMemcpyAsync(h_pinned, d_big, logits_bytes, cudaMemcpyDeviceToHost, stream);
            cudaEventRecord(ev_e, stream);
            cudaEventSynchronize(ev_e);
            cudaEventElapsedTime(&ms_l, ev_s, ev_e);
            if (ms_l > 0.0f) log_samples.push_back((double)ms_l * 1000.0);
        }
        pcie_d2h_gbps = median_of(d2h_samples);
        pcie_h2d_gbps = median_of(h2d_samples);
        pcie_logits_1mb_d2h_us = median_of(log_samples);
        cudaFreeHost(h_pinned);
    }

    // Emit single clean JSON record
    std::printf("{\"mode\":\"layer_probe\",\"gpu_name\":\"%s\",\"cc_major\":%d,\"cc_minor\":%d,"
                "\"sm_count\":%d,\"l2_hw_mb\":%.3f,\"smem_per_sm_bytes\":%d,\"smem_optin_bytes\":%d,"
                "\"vram_total_mib\":%.1f,\"vram_free_mib\":%.1f,"
                "\"nominal_sm_ghz\":%.4f,\"measured_sm_ghz\":%.4f,"
                "\"cycles_fma_per_op\":%.4f,\"cycles_add_shfl_per_op\":%.4f,"
                "\"alpha_fma_vs_add_shfl\":%.4f,"
                "\"max_co_resident_blocks\":%d,"
                "\"L1_bw_gbps\":%.2f,\"L1_cliff_mb\":%.4f,"
                "\"L2_cliff_mb\":%.3f,\"L2_bw_gbps\":%.2f,"
                "\"vram_stream_gbps\":%.2f,\"vram_stream_ldg_gbps\":%.2f,\"vram_stream_ldcs_gbps\":%.2f,"
                "\"cache_paths\":{\"ldg_l1_l2\":{\"peak_gbps\":%.2f,\"cliff_mb\":%.4f,\"stream_gbps\":%.2f},"
                "\"ldcg_l2_only\":{\"peak_gbps\":%.2f,\"cliff_mb\":%.3f,\"stream_gbps\":%.2f},"
                "\"ldcs_streaming\":{\"stream_gbps\":%.2f,\"ws_2mb_gbps\":%.2f}},"
                "\"cuda_graph_launch_overhead_us\":%.3f,\"cuda_graph_us_per_node\":%.4f,"
                "\"atomic_grid_barrier_us\":%.4f,\"barrier_safe_grid\":%d,\"barrier_max_blocks_per_sm\":%d,"
                "\"barrier_timed_out\":%s,\"threadfence_us\":%.5f,"
                "\"pcie_d2h_gbps\":%.2f,\"pcie_h2d_gbps\":%.2f,\"pcie_logits_1mb_d2h_us\":%.2f,",
                prop.name, prop.major, prop.minor, sm_count, l2_hw_mb, smem_per_sm, smem_optin,
                (double)total_b / (1024.0 * 1024.0), (double)free_b / (1024.0 * 1024.0),
                nominal_ghz, measured_sm_ghz,
                cycles_fma_op, cycles_add_shfl_op, alpha_fma_vs_add_shfl,
                max_co_res_default,
                l1_bw_gbps, l1_cliff_mb,
                l2_cliff_mb, l2_bw_gbps,
                vram_stream_gbps, vram_stream_ldg_gbps, vram_stream_ldcs_gbps,
                l1_bw_gbps, l1_cliff_mb, vram_stream_ldg_gbps,
                l2_bw_gbps, l2_cliff_mb, vram_stream_gbps,
                vram_stream_ldcs_gbps, ldcs_2mb_gbps,
                cuda_graph_launch_overhead_us, cuda_graph_us_per_node,
                atomic_grid_barrier_us, barrier_safe_grid, barrier_max_blocks_per_sm,
                (barrier_timed_out ? "true" : "false"), threadfence_us,
                pcie_d2h_gbps, pcie_h2d_gbps, pcie_logits_1mb_d2h_us);

    std::printf("\"occupancy_matrix\":[");
    for (size_t i = 0; i < occ_table.size(); ++i) {
        const auto& e = occ_table[i];
        std::printf("%s{\"profile\":\"%s\",\"regs\":%d,\"local_bytes\":%d,\"smem_bytes\":%d,"
                    "\"blocks_per_sm_128\":%d,\"blocks_per_sm_256\":%d,"
                    "\"grid_blocks_128\":%d,\"grid_blocks_256\":%d}",
                    (i > 0 ? "," : ""), e.tag, e.regs, e.local_b, e.smem,
                    e.b128, e.b256, e.b128 * sm_count, e.b256 * sm_count);
    }
    std::printf("],\"l1_l2_ldg_curve\":[");
    for (size_t i = 0; i < l1_ldg_curve.size(); ++i) {
        std::printf("%s{\"ws_mb\":%.5f,\"gbps\":%.2f,\"passes\":%d,\"kernel_us\":%.2f,"
                    "\"t_start_ms\":%.1f,\"t_end_ms\":%.1f}",
                    (i > 0 ? "," : ""), l1_ldg_curve[i].mb, l1_ldg_curve[i].gbps,
                    l1_ldg_curve[i].passes, l1_ldg_curve[i].kernel_us,
                    l1_ldg_curve[i].t_start_ms, l1_ldg_curve[i].t_end_ms);
    }
    std::printf("],\"l2_sweep_curve\":[");
    for (size_t i = 0; i < ws_curve.size(); ++i) {
        std::printf("%s{\"ws_mb\":%.2f,\"gbps\":%.2f,\"passes\":%d,\"kernel_us\":%.2f,"
                    "\"t_start_ms\":%.1f,\"t_end_ms\":%.1f}",
                    (i > 0 ? "," : ""), ws_curve[i].mb, ws_curve[i].gbps,
                    ws_curve[i].passes, ws_curve[i].kernel_us,
                    ws_curve[i].t_start_ms, ws_curve[i].t_end_ms);
    }
    std::printf("]}\n");

    cudaEventDestroy(ev_s);
    cudaEventDestroy(ev_e);
    cudaStreamDestroy(stream);
    cudaFree(d_big);
    cudaFree(d_sink);
    cudaFree(d_out);
    cudaFree(d_cyc);
    return 0;
}
'''


def generate_layer_probe_cu() -> str:
    """Return C++17/CUDA source for fast Inside-Out empirical layer micro-probe (`layer-probe`)."""
    return _LAYER_PROBE_CU_SRC


def _finite_float(val: Any, default: float = 0.0) -> float:
    try:
        v = float(val)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def compute_cross_layer_couplings(probe: Mapping[str, Any]) -> dict[str, Any]:
    """Compute structured Cross-Layer Coupling diagnostics from Layer 0..3 empirical probe metrics."""
    sm_count = max(1, int(probe.get("sm_count") or 1))
    alpha_mix = _finite_float(probe.get("alpha_fma_vs_add_shfl"), 1.0)
    vram_bw = max(1.0, _finite_float(probe.get("vram_stream_gbps"), 100.0))
    l1_bw = _finite_float(probe.get("L1_bw_gbps"), 0.0)
    l1_cliff_mb = _finite_float(probe.get("L1_cliff_mb"), 0.0)
    l2_bw = max(vram_bw, _finite_float(probe.get("L2_bw_gbps"), vram_bw))
    vram_ldcs = _finite_float(probe.get("vram_stream_ldcs_gbps"), 0.0)
    l2_cliff_mb = _finite_float(probe.get("L2_cliff_mb"), 0.0)
    l2_hw_mb = _finite_float(probe.get("l2_hw_mb"), 0.0)
    smem_per_sm = max(1, int(probe.get("smem_per_sm_bytes") or 65536))
    graph_ovh_us = _finite_float(probe.get("cuda_graph_launch_overhead_us"), 0.0)
    graph_node_us = _finite_float(probe.get("cuda_graph_us_per_node"), 0.0)
    barrier_us = _finite_float(probe.get("atomic_grid_barrier_us"), 0.0)
    threadfence_us = _finite_float(probe.get("threadfence_us"), 0.0)
    pcie_d2h = max(0.2, _finite_float(probe.get("pcie_d2h_gbps"), 3.0))
    pcie_h2d = max(0.2, _finite_float(probe.get("pcie_h2d_gbps"), pcie_d2h))
    logits_1mb_us = _finite_float(
        probe.get("pcie_logits_1mb_d2h_us"),
        round((1048576.0 / (pcie_d2h * 1000.0)), 2),
    )

    occ_matrix = list(probe.get("occupancy_matrix") or [])
    low0 = next((r for r in occ_matrix if r.get("profile") == "low_reg" and int(r.get("smem_bytes", -1)) == 0), None)
    med0 = next((r for r in occ_matrix if r.get("profile") == "med_reg" and int(r.get("smem_bytes", -1)) == 0), None)
    high0 = next((r for r in occ_matrix if r.get("profile") == "high_reg" and int(r.get("smem_bytes", -1)) == 0), None)
    low_blks_128 = int(low0["blocks_per_sm_128"]) if low0 else max(1, int(probe.get("max_co_resident_blocks") or 1) // sm_count)
    med_blks_128 = int(med0["blocks_per_sm_128"]) if med0 else max(1, low_blks_128 // 2)
    high_blks_128 = int(high0["blocks_per_sm_128"]) if high0 else max(1, low_blks_128 // 3)
    occ_drop_ratio = round(float(high_blks_128) / float(max(1, low_blks_128)), 3)
    spill_rows = [r for r in occ_matrix if int(r.get("local_bytes", 0) or 0) > 0]

    # SMEM co-residency cliff across dynamic shared-memory sweep (0 vs 32 KiB vs 48 KiB vs 64 KiB)
    low_smem_rows = [r for r in occ_matrix if r.get("profile") == "low_reg"]
    smem_cliff_bytes = smem_per_sm
    for row in sorted(low_smem_rows, key=lambda x: int(x.get("smem_bytes", 0))):
        if int(row.get("blocks_per_sm_128", 0) or 0) <= 1 and int(row.get("smem_bytes", 0) or 0) > 0:
            smem_cliff_bytes = int(row["smem_bytes"])
            break

    # Batch B coupling (B=1 vs B=4, 8, 16 on 262144-vocab FP32 logits & MoE MMVQ->MMQ shift)
    vocab_bytes_1 = 262144.0 * 4.0
    batch_sweep: list[dict[str, Any]] = []
    for b in (1, 4, 8, 16):
        d2h_b_us = round(logits_1mb_us + max(0, b - 1) * ((vocab_bytes_1 / 1000.0) / pcie_d2h), 2)
        kernel_regime = "MMVQ_bandwidth_bound" if b == 1 else ("MMQ_few_hybrid" if b <= 8 else "MMQ_TensorCore_compute")
        batch_sweep.append({
            "batch_size": b,
            "vocab_262k_d2h_bytes": int(b * vocab_bytes_1),
            "est_pcie_d2h_us": d2h_b_us,
            "recommended_kernel_regime": kernel_regime,
        })

    # Control / Graph Cap vs Persistent Grid Barrier trade-off (e.g. 529-op Gemma-4 decode vs 150-barrier megakernel)
    est_529_graph_us = round(graph_ovh_us + 529.0 * graph_node_us, 2)
    est_150_bar_us = round(graph_ovh_us + 150.0 * barrier_us, 2)
    est_non_graph_starvation_us = round(529.0 * 2.5, 1)  # ~2.5 us/launch CPU dispatch gap when graph cap tripped

    return {
        "schema_version": LAYER_PROBE_SCHEMA_VERSION,
        "layers": {
            "layer0_registers_exec": {
                "alpha_fma_vs_add_shfl": round(alpha_mix, 4),
                "cycles_fma_per_op": round(_finite_float(probe.get("cycles_fma_per_op")), 4),
                "cycles_add_shfl_per_op": round(_finite_float(probe.get("cycles_add_shfl_per_op")), 4),
                "measured_sm_ghz": round(_finite_float(probe.get("measured_sm_ghz")), 4),
                "max_co_resident_blocks": int(probe.get("max_co_resident_blocks") or (low_blks_128 * sm_count)),
            },
            "layer1_smem_l1_l2": {
                "l1_bw_gbps": round(l1_bw, 2),
                "l1_cliff_mb": round(l1_cliff_mb, 4),
                "l2_hw_mb": round(l2_hw_mb, 3),
                "l2_cliff_mb": round(l2_cliff_mb, 3),
                "l2_bw_gbps": round(l2_bw, 2),
                "vram_stream_ldcs_gbps": round(vram_ldcs, 2),
                "smem_per_sm_bytes": smem_per_sm,
                "smem_single_block_cliff_bytes": smem_cliff_bytes,
            },
            "layer2_vram_graph_sync": {
                "vram_stream_gbps": round(vram_bw, 2),
                "cuda_graph_launch_overhead_us": round(graph_ovh_us, 3),
                "cuda_graph_us_per_node": round(graph_node_us, 4),
                "atomic_grid_barrier_us": round(barrier_us, 4),
                "threadfence_us": round(threadfence_us, 5),
            },
            "layer3_pcie_host": {
                "pcie_d2h_gbps": round(pcie_d2h, 2),
                "pcie_h2d_gbps": round(pcie_h2d, 2),
                "pcie_logits_1mb_d2h_us": round(logits_1mb_us, 2),
            },
        },
        "couplings": {
            "regs_to_occupancy_to_vram_bw": {
                "low_reg_blocks_per_sm_128": low_blks_128,
                "med_reg_blocks_per_sm_128": med_blks_128,
                "high_reg_blocks_per_sm_128": high_blks_128,
                "high_vs_low_occupancy_ratio": occ_drop_ratio,
                "vram_stream_gbps": round(vram_bw, 2),
                "finding": (
                    f"High register pressure drops co-residency from {low_blks_128} to {high_blks_128} blks/SM "
                    f"({occ_drop_ratio * 100.0:.0f}% retention); target <= 64 regs/thread to keep memory-level parallelism saturating {vram_bw:.1f} GB/s."
                ),
            },
            "smem_to_co_residency_and_spills": {
                "smem_per_sm_bytes": smem_per_sm,
                "single_block_cliff_bytes": smem_cliff_bytes,
                "spilled_probe_kernels": len(spill_rows),
                "finding": (
                    f"Shared memory >= {smem_cliff_bytes // 1024} KiB drops SM residency to <= 1 block/SM "
                    f"(smem_per_sm={smem_per_sm // 1024} KiB); keep persistent/MMQ tiles <= 48 KiB and enforce 0 B local spills."
                ),
            },
            "batch_b_to_moe_mmvq_mmq_and_pcie_d2h": {
                "pcie_d2h_gbps": round(pcie_d2h, 2),
                "logits_1mb_d2h_us": round(logits_1mb_us, 2),
                "alpha_fma_vs_add_shfl": round(alpha_mix, 4),
                "batch_sweep": batch_sweep,
                "finding": (
                    f"B=1 logits D2H costs ~{logits_1mb_us:.1f} us ({pcie_d2h:.2f} GB/s) and scales to "
                    f"~{batch_sweep[2]['est_pcie_d2h_us']:.1f} us at B=8 verify; GPU-Argmax (-bs) removes D2H while B>=2 shifts MoE GEMV to mmq-few."
                ),
            },
            "graph_cap_to_gpu_starvation": {
                "graph_529op_overhead_us": est_529_graph_us,
                "persistent_150bar_overhead_us": est_150_bar_us,
                "non_graph_starvation_floor_us": est_non_graph_starvation_us,
                "barrier_safe_grid": int(probe.get("barrier_safe_grid") or 0),
                "finding": (
                    f"CUDA Graph (529 ops * {graph_node_us:.3f} us/node + {graph_ovh_us:.1f} us) vs "
                    f"150 persistent barriers ({barrier_us:.2f} us/bar = {est_150_bar_us:.1f} us); "
                    f"graph VRAM cap triggers +{est_non_graph_starvation_us:.0f} us CPU launch starvation."
                ),
            },
        },
    }


def parse_layer_probe_stdout(stdout_text: str) -> dict[str, Any]:
    """Parse JSON line from layer-probe binary and attach structured cross-layer couplings."""
    for line in stdout_text.splitlines():
        s = line.strip()
        if not s or not s.startswith("{"):
            continue
        try:
            raw = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(raw, dict) and raw.get("mode") == "layer_probe":
            couplings = compute_cross_layer_couplings(raw)
            return {
                "schema_version": LAYER_PROBE_SCHEMA_VERSION,
                "ok": True,
                "probe_vector": {
                    "gpu_name": str(raw.get("gpu_name") or "unknown"),
                    "cc_major": int(raw.get("cc_major") or 0),
                    "cc_minor": int(raw.get("cc_minor") or 0),
                    "sm_count": int(raw.get("sm_count") or 0),
                    "alpha_fma_vs_add_shfl": round(_finite_float(raw.get("alpha_fma_vs_add_shfl"), 1.0), 4),
                    "max_co_resident_blocks": int(raw.get("max_co_resident_blocks") or 0),
                    "L1_bw_gbps": round(_finite_float(raw.get("L1_bw_gbps"), 0.0), 2),
                    "L1_cliff_mb": round(_finite_float(raw.get("L1_cliff_mb"), 0.0), 4),
                    "L2_cliff_mb": round(_finite_float(raw.get("L2_cliff_mb"), 0.0), 3),
                    "L2_bw_gbps": round(_finite_float(raw.get("L2_bw_gbps"), 0.0), 2),
                    "cuda_graph_us_per_node": round(_finite_float(raw.get("cuda_graph_us_per_node"), 0.0), 4),
                    "cuda_graph_launch_overhead_us": round(_finite_float(raw.get("cuda_graph_launch_overhead_us"), 0.0), 3),
                    "atomic_grid_barrier_us": round(_finite_float(raw.get("atomic_grid_barrier_us"), 0.0), 4),
                    "threadfence_us": round(_finite_float(raw.get("threadfence_us"), 0.0), 5),
                    "vram_stream_gbps": round(_finite_float(raw.get("vram_stream_gbps"), 0.0), 2),
                    "vram_stream_ldg_gbps": round(_finite_float(raw.get("vram_stream_ldg_gbps"), 0.0), 2),
                    "vram_stream_ldcs_gbps": round(_finite_float(raw.get("vram_stream_ldcs_gbps"), 0.0), 2),
                    "pcie_d2h_gbps": round(_finite_float(raw.get("pcie_d2h_gbps"), 0.0), 2),
                    "pcie_h2d_gbps": round(_finite_float(raw.get("pcie_h2d_gbps"), 0.0), 2),
                    "pcie_logits_1mb_d2h_us": round(_finite_float(raw.get("pcie_logits_1mb_d2h_us"), 0.0), 2),
                    "measured_sm_ghz": round(_finite_float(raw.get("measured_sm_ghz"), 0.0), 4),
                    "l2_hw_mb": round(_finite_float(raw.get("l2_hw_mb"), 0.0), 3),
                    "barrier_safe_grid": int(raw.get("barrier_safe_grid") or 0),
                    "barrier_max_blocks_per_sm": int(raw.get("barrier_max_blocks_per_sm") or 0),
                    "barrier_timed_out": bool(raw.get("barrier_timed_out", False)),
                },
                "cache_paths": dict(raw.get("cache_paths") or {}),
                "occupancy_matrix": list(raw.get("occupancy_matrix") or []),
                "l1_l2_ldg_curve": list(raw.get("l1_l2_ldg_curve") or []),
                "l2_sweep_curve": list(raw.get("l2_sweep_curve") or []),
                "cross_layer_couplings": couplings,
            }
    raise ValueError("No valid mode='layer_probe' JSON record found in layer-probe stdout")


def _ensure_secure_cache_dir(cdir: Path) -> Path:
    if cdir.is_symlink():
        raise PermissionError(f"Refusing to use symlinked cache directory: {cdir}")
    for anc in cdir.parents:
        if anc.is_symlink() and not (os.name == "posix" and str(anc) in ("/tmp", "/var", "/etc")):
            raise PermissionError(f"Refusing to traverse symlinked cache ancestor: {anc}")
    existed = cdir.exists()
    cdir.mkdir(mode=0o700, parents=True, exist_ok=True)
    st = cdir.lstat()
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise PermissionError(f"Cache path is not a regular directory: {cdir}")
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        raise PermissionError(f"Cache directory {cdir} is not owned by uid={os.getuid()}")
    if os.name != "nt" and (st.st_mode & 0o022) != 0:
        raise PermissionError(f"Cache directory {cdir} has insecure group/world write permissions: {oct(st.st_mode)}")
    if not existed:
        try:
            os.chmod(cdir, 0o700)
        except OSError:
            pass
    return cdir


def run_layer_probe(
    *,
    arch: str | None = None,
    cache_dir: str | Path | None = None,
    timeout_s: float = 20.0,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Compile (cached) and execute the fast Inside-Out GPU layer-probe (< 10s)."""
    import hashlib
    import time

    from .hw_probe import detect_cuda_arch, find_nvcc, normalize_cuda_arch

    nvcc_bin = find_nvcc()
    if not nvcc_bin:
        raise RuntimeError("nvcc not found; pass --parse-log for offline analysis or set ROOFLAB_NVCC")
    target_arch = normalize_cuda_arch(arch) or detect_cuda_arch() or "sm_86"

    src_text = generate_layer_probe_cu()
    src_hash = hashlib.sha256(src_text.encode("utf-8")).hexdigest()
    if cache_dir is not None:
        raw_cdir = Path(cache_dir)
    else:
        xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
        base_cache = Path(xdg) if xdg else (Path.home() / ".cache")
        raw_cdir = base_cache / "rooflab" / "cuda_cache"
    cdir = _ensure_secure_cache_dir(raw_cdir)
    sig = hashlib.sha256(f"{src_hash}|{nvcc_bin}|{target_arch}".encode("utf-8")).hexdigest()[:16]
    src_path = cdir / f"orion_layer_probe_{sig}.cu"
    bin_path = cdir / f"orion_layer_probe_{target_arch}_{sig}"
    if src_path.is_symlink() or bin_path.is_symlink():
        raise PermissionError(f"Refusing to read or replace symlinked cache artifact under {cdir}")

    compile_s = 0.0
    ptxas_records: list[dict[str, Any]] = []
    if force_rebuild or not (bin_path.is_file() and os.access(bin_path, os.X_OK)):
        src_fd, tmp_src_s = tempfile.mkstemp(dir=str(cdir), prefix=f".{src_path.name}.tmp.", suffix=".cu")
        tmp_src = Path(tmp_src_s)
        try:
            with os.fdopen(src_fd, "w", encoding="utf-8") as fh:
                fh.write(src_text)
            os.replace(str(tmp_src), str(src_path))
        except Exception:
            tmp_src.unlink(missing_ok=True)
            raise

        bin_fd, tmp_bin_s = tempfile.mkstemp(dir=str(cdir), prefix=f".{bin_path.name}.tmp.")
        os.close(bin_fd)
        tmp_bin = Path(tmp_bin_s)
        nvcc_dir = Path(nvcc_bin).parent
        conda_cxx = nvcc_dir / "x86_64-conda-linux-gnu-c++"
        cmd = [
            nvcc_bin,
            "-std=c++17",
            "-O3",
            f"-arch={target_arch}",
            "-Xptxas=-v",
            "-cudart",
            "static",
        ]
        if conda_cxx.is_file():
            cmd.extend(["-ccbin", str(conda_cxx)])
        elif Path("/usr/bin/g++").is_file():
            cmd.extend(["-allow-unsupported-compiler", "-ccbin", "/usr/bin/g++"])
        cmd.extend([str(src_path), "-o", str(tmp_bin)])

        env = dict(os.environ)
        if Path("/usr/bin/as").is_file():
            env["PATH"] = "/usr/bin:/bin:" + env.get("PATH", "")
        t0 = time.monotonic()
        try:
            cp = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                errors="replace",
                env=env,
                timeout=120,
                check=False,
            )
            compile_s = round(time.monotonic() - t0, 3)
            if cp.returncode != 0:
                raise RuntimeError(f"nvcc layer-probe compile failed (rc={cp.returncode}): {(cp.stderr or cp.stdout)[-400:]}")
            os.chmod(tmp_bin, 0o755)
            os.replace(str(tmp_bin), str(bin_path))
        except Exception:
            tmp_bin.unlink(missing_ok=True)
            raise
        ptxas_records = parse_ptxas_output((cp.stderr or "") + "\n" + (cp.stdout or ""), threads_per_block=128, arch=target_arch)

    t1 = time.monotonic()
    run_env = dict(os.environ)
    cuda_lib = Path(nvcc_bin).parent.parent / "lib"
    if cuda_lib.is_dir():
        prev_ld = run_env.get("LD_LIBRARY_PATH", "")
        run_env["LD_LIBRARY_PATH"] = f"{cuda_lib}:{prev_ld}" if prev_ld else str(cuda_lib)
    # Mandatory GPU boost warmup BEFORE starting TelemetrySampler so 210->1980 MHz ramp stays outside sensor window.
    warmup_cp = subprocess.run(
        [str(bin_path), "--warmup-only"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        errors="replace",
        env=run_env,
        timeout=min(10.0, max(5.0, float(timeout_s))),
        check=False,
    )
    warmup_performed = bool(warmup_cp.returncode == 0)
    with TelemetrySampler(interval_ms=25.0) as t_sampler:
        run_cp = subprocess.run(
            [str(bin_path)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            env=run_env,
            timeout=max(5.0, float(timeout_s)),
            check=False,
        )
    run_s = round(time.monotonic() - t1, 3)
    if run_cp.returncode != 0:
        raise RuntimeError(f"layer-probe execution failed (rc={run_cp.returncode}): {(run_cp.stderr or run_cp.stdout)[-300:]}")

    report = parse_layer_probe_stdout(run_cp.stdout)
    report["arch"] = target_arch
    report["binary"] = str(bin_path)
    report["compile_s"] = compile_s
    report["run_s"] = run_s
    report["warmup_performed"] = warmup_performed
    if ptxas_records:
        report["ptxas_zero_spills"] = all(int(k.get("stack", 0)) == 0 and int(k.get("spill_stores", 0)) == 0 and int(k.get("spill_loads", 0)) == 0 for k in ptxas_records)
        report["ptxas_kernels"] = len(ptxas_records)

    tel_samples = list(t_sampler.samples)
    pv = report.get("probe_vector") or {}
    sweep_pts = list(report.get("l2_sweep_curve") or [])
    if sweep_pts:
        iter_lats: list[float | dict[str, Any]] = []
        sweep_t0: float | None = None
        for pt in sweep_pts:
            lat_us = max(
                1.0,
                float(pt["kernel_us"])
                if float(pt.get("kernel_us") or 0.0) > 0.0
                else (
                    (float(pt["ws_mb"]) * max(1.0, float(pt.get("passes") or 1.0)) * 1048576.0)
                    / (max(1.0, float(pt["gbps"])) * 1000.0)
                ),
            )
            ts = pt.get("t_start_ms")
            te = pt.get("t_end_ms")
            if ts is not None and te is not None:
                ts_f = float(ts)
                sweep_t0 = ts_f if sweep_t0 is None else min(sweep_t0, ts_f)
                iter_lats.append({"latency_us": lat_us, "t_start_ms": ts_f, "t_end_ms": float(te)})
            else:
                iter_lats.append(lat_us)
        if sweep_t0 is not None and tel_samples:
            post_warmup = [s for s in tel_samples if float(s.get("t_ms") or 0.0) >= max(0.0, sweep_t0 - 30.0)]
            if post_warmup:
                tel_samples = post_warmup
    else:
        iter_lats = [max(1.0, float(pv.get("pcie_logits_1mb_d2h_us") or 100.0))]
    max_ws = max((float(pt["ws_mb"]) for pt in sweep_pts), default=None)
    tel_corr = correlate_telemetry(
        iter_lats,
        tel_samples,
        higher_is_better=False,
        l2_cliff_mb=float(pv["L2_cliff_mb"]) if pv.get("L2_cliff_mb") else None,
        working_set_mb=max_ws,
        parametric_sweep=bool(sweep_pts),
    )
    report["telemetry_correlation"] = tel_corr
    report["telemetry_summary"] = tel_corr.get("sensor_summary") or {}
    report["telemetry_recommendations"] = tel_corr.get("recommendations") or []
    return report


def render_layer_probe_ascii(report: Mapping[str, Any], *, max_width: int = 78) -> str:
    """Render concise pure-ASCII Inside-Out Layer-Probe & Cross-Layer Coupling summary."""
    w = max(64, min(78, int(max_width)))
    inner = w - 4
    bar = "+" + "-" * (w - 2) + "+"

    def _row(txt: str) -> str:
        s = re.sub(r"[\x00-\x1f\x7f]+", " ", txt.replace("\u2014", "-").replace("\u2013", "-"))
        s = s.encode("ascii", errors="replace").decode("ascii")
        if len(s) > inner:
            s = s[: inner - 3] + "..."
        return f"| {s:<{inner}} |"

    pv = report.get("probe_vector") or {}
    cc = report.get("cross_layer_couplings") or {}
    couplings = cc.get("couplings") or {}
    lines = [
        bar,
        _row(f"ROOFLAB LAYER-PROBE | {pv.get('gpu_name', 'GPU')} (SMs={pv.get('sm_count', 0)}, {pv.get('measured_sm_ghz', 0):.2f} GHz)"),
        bar,
        _row(f"L0 Exec : alpha_fma_vs_add_shfl={pv.get('alpha_fma_vs_add_shfl', 0):.3f} | max_co_res_blks={pv.get('max_co_resident_blocks', 0)}"),
        _row(
            f"L1/L2   : L1(ldg)={pv.get('L1_bw_gbps', 0):.0f} | L2(ldcg)={pv.get('L2_bw_gbps', 0):.1f} GB/s cliff={pv.get('L2_cliff_mb', 0):.2f}MB"
            if float(pv.get("L1_bw_gbps") or 0.0) > 0.0
            else f"L1 Cache: L2_bw={pv.get('L2_bw_gbps', 0):.1f} GB/s | L2_cliff={pv.get('L2_cliff_mb', 0):.2f} MB (hw={pv.get('l2_hw_mb', 0):.1f} MB)"
        ),
        _row(
            f"L2 VRAM : ldcg={pv.get('vram_stream_gbps', 0):.1f} ldcs={pv.get('vram_stream_ldcs_gbps', 0):.1f} GB/s | graph={pv.get('cuda_graph_us_per_node', 0):.3f}us"
            if float(pv.get("vram_stream_ldcs_gbps") or 0.0) > 0.0
            else f"L2 VRAM : stream={pv.get('vram_stream_gbps', 0):.1f} GB/s | graph_node={pv.get('cuda_graph_us_per_node', 0):.3f} us"
        ),
        _row(f"L2 Sync : grid_bar={pv.get('atomic_grid_barrier_us', 0):.3f} us | fence={pv.get('threadfence_us', 0):.4f} us"),
        _row(f"L3 PCIe : D2H={pv.get('pcie_d2h_gbps', 0):.2f} GB/s | H2D={pv.get('pcie_h2d_gbps', 0):.2f} | 1MB_D2H={pv.get('pcie_logits_1mb_d2h_us', 0):.1f} us"),
        bar,
    ]
    for key in ("regs_to_occupancy_to_vram_bw", "smem_to_co_residency_and_spills", "batch_b_to_moe_mmvq_mmq_and_pcie_d2h", "graph_cap_to_gpu_starvation"):
        item = couplings.get(key) or {}
        if item.get("finding"):
            lines.append(_row(f"{key[:18]}: {item['finding']}"))
    tsum = report.get("telemetry_summary") or {}
    if tsum:
        lines.append(bar)
        lines.append(
            _row(
                f"Sensors : T={tsum.get('temp_min_c')}..{tsum.get('temp_max_c')}C "
                f"Pmax={tsum.get('power_max_w')}W SM={tsum.get('clk_sm_min_mhz')}..{tsum.get('clk_sm_max_mhz')}MHz "
                f"Swap={tsum.get('max_vm_swap_kb', 0)}kB"
            )
        )
    trecs = list(report.get("telemetry_recommendations") or [])
    for rec in trecs[:3]:
        lines.append(_row(f"REC [{rec.get('code', '')}]: {rec.get('action', '')}"))
    lines.append(bar)
    return "\n".join(lines) + "\n"


DEFAULT_ATLAS_PLUGIN_ARCHS: tuple[str, ...] = ("sm_80", "sm_120")

_SENSITIVE_ATLAS_PATH_RE = re.compile(r"/(?:home|root|tmp|Users)/")
_SM_ARCH_RE = re.compile(r"^sm_(\d+)$")


def _parse_sm_arch_cc(arch: str) -> tuple[int, int]:
    """Parse canonical CUDA SM string such as sm_75, sm_90, or sm_120 into (major, minor)."""
    m = _SM_ARCH_RE.fullmatch(str(arch).strip().lower())
    if m is None or len(m.group(1)) < 2:
        raise ValueError(f"Invalid CUDA SM arch identifier: {arch!r}")
    digits = m.group(1)
    return int(digits[:-1]), int(digits[-1])


def _sanitize_atlas_value(value: Any, *, field: str = "root") -> Any:
    """Recursively validate finiteness and strip typography/host-path leaks for atlas storage."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite numeric value at {field}: {value!r}")
        return value
    if isinstance(value, str):
        cleaned = value.replace("\u2014", "-").replace("\u2013", "-")
        if _SENSITIVE_ATLAS_PATH_RE.search(cleaned):
            raise ValueError(f"Sensitive local filesystem path found in atlas field {field!r}")
        return cleaned
    if isinstance(value, Mapping):
        return {
            _sanitize_atlas_value(str(k), field=f"{field}.key"): _sanitize_atlas_value(v, field=f"{field}.{k}")
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_sanitize_atlas_value(item, field=f"{field}[{idx}]") for idx, item in enumerate(value)]
    return _sanitize_atlas_value(str(value), field=field)


def sanitize_layer_probe_report(report: Mapping[str, Any]) -> dict[str, Any]:
    """Sanitize a layer-probe report into a portable, strict-finite, PII-free atlas entry."""
    if not isinstance(report, Mapping):
        raise ValueError("Layer-probe report must be a mapping")
    if report.get("ok") is not True:
        raise ValueError("Cannot ingest failed layer-probe report (ok != true)")
    pv = report.get("probe_vector")
    if not isinstance(pv, Mapping):
        raise ValueError("Layer-probe report missing probe_vector mapping")

    raw_arch = str(report.get("arch") or "").strip().lower()
    if not raw_arch:
        if "cc_major" not in pv or "cc_minor" not in pv:
            raise ValueError("Layer-probe report missing both arch and cc_major/cc_minor")
        raw_arch = f"sm_{int(pv['cc_major'])}{int(pv['cc_minor'])}"
    _parse_sm_arch_cc(raw_arch)

    out: dict[str, Any] = {}
    for key in (
        "schema_version",
        "ok",
        "probe_vector",
        "cache_paths",
        "occupancy_matrix",
        "l1_l2_ldg_curve",
        "l2_sweep_curve",
        "cross_layer_couplings",
    ):
        if key in report and report[key] is not None:
            out[key] = _sanitize_atlas_value(report[key], field=key)

    out["arch"] = raw_arch
    raw_bin = str(report.get("binary") or f"orion_layer_probe_{raw_arch}").strip()
    bin_name = Path(raw_bin.replace("\\", "/")).name or f"orion_layer_probe_{raw_arch}"
    out["binary"] = _sanitize_atlas_value(bin_name, field="binary")

    for key in ("compile_s", "run_s", "warmup_performed", "atlas_source_wrapper"):
        if key in report and report[key] is not None:
            out[key] = _sanitize_atlas_value(report[key], field=key)

    for opt_key in ("ptxas_zero_spills", "ptxas_kernels"):
        if opt_key in report and report[opt_key] is not None:
            out[opt_key] = _sanitize_atlas_value(report[opt_key], field=opt_key)

    for tel_key in ("telemetry_correlation", "telemetry_summary", "telemetry_recommendations"):
        if tel_key in report and report[tel_key] is not None:
            out[tel_key] = _sanitize_atlas_value(report[tel_key], field=tel_key)
    return out


def summarize_layer_probe_entry(report: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build normalized gpu.devices and summary entries from a sanitized layer-probe report."""
    san = sanitize_layer_probe_report(report)
    arch = san["arch"]
    cc_major, cc_minor = _parse_sm_arch_cc(arch)
    pv = san["probe_vector"]
    cp = san.get("cache_paths") or {}
    ldcs = cp.get("ldcs_streaming") or {}
    tsum = san.get("telemetry_summary") or {}

    device_meta: dict[str, Any] = {
        "name": pv.get("gpu_name"),
        "arch": arch,
        "cc_major": int(pv.get("cc_major", cc_major)),
        "cc_minor": int(pv.get("cc_minor", cc_minor)),
        "sm_count": int(pv["sm_count"]),
        "l2_hw_mb": pv.get("l2_hw_mb"),
        "vram_stream_gbps": pv.get("vram_stream_gbps"),
        "measured_sm_ghz": pv.get("measured_sm_ghz"),
    }
    summary_meta: dict[str, Any] = {
        "gpu_name": pv.get("gpu_name"),
        "cc": f"{device_meta['cc_major']}.{device_meta['cc_minor']}",
        "sm_count": device_meta["sm_count"],
        "measured_sm_ghz": pv.get("measured_sm_ghz"),
        "alpha_fma_vs_add_shfl": pv.get("alpha_fma_vs_add_shfl"),
        "max_co_resident_blocks": pv.get("max_co_resident_blocks"),
        "barrier_max_blocks_per_sm": pv.get("barrier_max_blocks_per_sm"),
        "l1_bw_gbps": pv.get("L1_bw_gbps"),
        "l1_cliff_mb": pv.get("L1_cliff_mb"),
        "l2_bw_gbps": pv.get("L2_bw_gbps"),
        "l2_cliff_mb": pv.get("L2_cliff_mb"),
        "l2_hw_mb": pv.get("l2_hw_mb"),
        "ldcs_ws_2mb_gbps": ldcs.get("ws_2mb_gbps"),
        "vram_stream_ldcg_gbps": pv.get("vram_stream_gbps"),
        "vram_stream_ldg_gbps": pv.get("vram_stream_ldg_gbps"),
        "vram_stream_ldcs_gbps": pv.get("vram_stream_ldcs_gbps"),
        "cuda_graph_us_per_node": pv.get("cuda_graph_us_per_node"),
        "cuda_graph_launch_overhead_us": pv.get("cuda_graph_launch_overhead_us"),
        "atomic_grid_barrier_us": pv.get("atomic_grid_barrier_us"),
        "threadfence_us": pv.get("threadfence_us"),
        "pcie_d2h_gbps": pv.get("pcie_d2h_gbps"),
        "pcie_h2d_gbps": pv.get("pcie_h2d_gbps"),
        "pcie_logits_1mb_d2h_us": pv.get("pcie_logits_1mb_d2h_us"),
        "pcie_link_width": tsum.get("pcie_link_width"),
        "pcie_link_width_max": tsum.get("pcie_link_width_max"),
        "power_max_w": tsum.get("power_max_w"),
        "clk_mem_min_mhz": tsum.get("clk_mem_min_mhz"),
        "clk_mem_max_mhz": tsum.get("clk_mem_max_mhz"),
        "throttled_sample_count": tsum.get("throttled_sample_count"),
        "max_process_vm_swap_kb": tsum.get("max_process_vm_swap_kb"),
    }
    if "ptxas_zero_spills" in san:
        summary_meta["ptxas_zero_spills"] = san["ptxas_zero_spills"]
    if "ptxas_kernels" in san:
        summary_meta["ptxas_kernels"] = san["ptxas_kernels"]
    return device_meta, summary_meta


def ingest_layer_probe_atlas(
    reports: Sequence[Mapping[str, Any]],
    *,
    existing_atlas: Mapping[str, Any] | None = None,
    plugin_archs: Sequence[str] = DEFAULT_ATLAS_PLUGIN_ARCHS,
    reference_arch: str = "sm_86",
) -> dict[str, Any]:
    """Merge one or more sanitized layer-probe reports into a multi-gen hardware atlas with plug-in slots."""
    merged_profiles: dict[str, dict[str, Any]] = {}
    if existing_atlas is not None:
        raw_existing = existing_atlas.get("profiles")
        if isinstance(raw_existing, Mapping):
            for k, v in raw_existing.items():
                san = sanitize_layer_probe_report(v)
                merged_profiles[san["arch"] if not k else str(k).strip().lower()] = san

    for rep in reports:
        san = sanitize_layer_probe_report(rep)
        merged_profiles[san["arch"]] = san

    if not merged_profiles:
        raise ValueError("No valid layer-probe reports provided for atlas ingestion")

    ordered_archs = sorted(merged_profiles.keys(), key=lambda a: (*_parse_sm_arch_cc(a), a))
    devices: dict[str, dict[str, Any]] = {}
    summary: dict[str, dict[str, Any]] = {}
    ordered_profiles: dict[str, dict[str, Any]] = {}
    for arch in ordered_archs:
        prof = merged_profiles[arch]
        dev_meta, sum_meta = summarize_layer_probe_entry(prof)
        devices[arch] = dev_meta
        summary[arch] = sum_meta
        ordered_profiles[arch] = prof

    tracked_slots: list[str] = []
    seen_slots: set[str] = set()
    raw_slots: list[str] = list(plugin_archs)
    if existing_atlas and isinstance(existing_atlas.get("plugin_slots"), Mapping):
        raw_slots.extend(str(k) for k in existing_atlas["plugin_slots"].keys())
    for arch in raw_slots:
        norm = str(arch).strip().lower()
        if not norm or norm in seen_slots:
            continue
        _parse_sm_arch_cc(norm)
        seen_slots.add(norm)
        tracked_slots.append(norm)
    tracked_slots.sort(key=lambda a: (*_parse_sm_arch_cc(a), a))

    plugin_slots: dict[str, dict[str, Any]] = {}
    for arch in tracked_slots:
        cc_major, cc_minor = _parse_sm_arch_cc(arch)
        if arch in ordered_profiles:
            pv = ordered_profiles[arch]["probe_vector"]
            plugin_slots[arch] = {
                "arch": arch,
                "cc_major": cc_major,
                "cc_minor": cc_minor,
                "status": "INGESTED",
                "gpu_name": pv.get("gpu_name"),
                "sm_count": int(pv["sm_count"]),
                "vram_stream_gbps": pv.get("vram_stream_gbps"),
                "l2_cliff_mb": pv.get("L2_cliff_mb"),
            }
        else:
            plugin_slots[arch] = {
                "arch": arch,
                "cc_major": cc_major,
                "cc_minor": cc_minor,
                "status": "PENDING_INGESTION",
                "ingest_command": (
                    "rooflab cuda-bench atlas-ingest --atlas profiles/layer_probe_atlas_v3.json "
                    f"--in <layer_probe_{arch}.json> --out profiles/layer_probe_atlas_v3.json"
                ),
            }

    ref_arch = str(reference_arch).strip().lower()
    if ref_arch not in devices:
        ref_arch = ordered_archs[0]
    labels = ", ".join(f"{devices[a]['name']} ({a})" for a in ordered_archs)
    pending_list = [a for a, slot in plugin_slots.items() if slot.get("status") != "INGESTED"]
    pending_note = f"; plug-in hooks reserved for {', '.join(pending_list)}" if pending_list else ""

    return {
        "schema_version": "3.1.0",
        "atlas_type": "cuda_layer_probe_v3_atlas",
        "description": (
            f"Measured {len(ordered_archs)}-path CUDA layer-probe v3 atlas across {labels}{pending_note}."
        ),
        "gpu": {
            "reference_arch": ref_arch,
            "reference_gpu": devices[ref_arch]["name"],
            "architectures": ordered_archs,
            "devices": devices,
        },
        "plugin_slots": plugin_slots,
        "summary": summary,
        "profiles": ordered_profiles,
    }


# ---------------------------------------------------------------------------
# Ozaki-II INT8 Tensor Core FP64 Emulation Probe (`rooflab cuda-bench ozaki-fp64`)
# Complementary compute-side probe to arXiv:2609.37693 (Mazumder et al., 2026).
# ---------------------------------------------------------------------------

OZAKI_FP64_SCHEMA_VERSION = "1.0.0"

# Pairwise-coprime signed int8-compatible moduli (|r| <= 63, product > 2^111.5)
OZAKI_FP64_MODULI_BANK: tuple[int, ...] = (
    127, 125, 121, 119, 113, 109, 107, 103, 101, 97, 89, 83, 79, 73, 71, 67, 64
)


def _ozaki_crt_params(n_moduli: int, k_dim: int) -> tuple[tuple[int, ...], tuple[int, ...], int, int, float]:
    r_count = max(8, min(len(OZAKI_FP64_MODULI_BANK), int(n_moduli)))
    mods = OZAKI_FP64_MODULI_BANK[:r_count]
    m_prod = 1
    for m in mods:
        m_prod *= m
    invs = tuple(pow(m_prod // m, -1, m) for m in mods)
    range_bits = math.log2(float(m_prod))
    k_bits = math.log2(max(2.0, float(k_dim)))
    b_bits = max(16, int((range_bits - 1.0 - k_bits) / 2.0))
    return mods, invs, m_prod, b_bits, round(range_bits, 2)


def verify_ozaki_fp64_crt_reference(
    *,
    k_dim: int = 64,
    n_moduli: int = 15,
    n_trials: int = 24,
    seed: int = 42,
) -> dict[str, Any]:
    """Pure-stdlib Ozaki-II CRT FP64-via-INT8 reference simulator & accuracy check."""
    import random

    def _two_sum(a: float, b: float) -> tuple[float, float]:
        s = a + b
        v = s - a
        e = (a - (s - v)) + (b - v)
        return s, e

    mods, invs, m_prod, b_bits, range_bits = _ozaki_crt_params(n_moduli, max(4, int(k_dim)))
    rng = random.Random(int(seed))
    max_rel_err = 0.0
    m_hi = float(m_prod)
    m_lo = float(m_prod - int(m_hi))

    for _ in range(max(1, int(n_trials))):
        a_vec = [rng.uniform(-1.0, 1.0) for _ in range(int(k_dim))]
        b_vec = [rng.uniform(-1.0, 1.0) for _ in range(int(k_dim))]
        e_a = math.frexp(max(1e-30, max(abs(x) for x in a_vec)))[1]
        e_b = math.frexp(max(1e-30, max(abs(y) for y in b_vec)))[1]
        u = [round(math.ldexp(x, b_bits - e_a)) for x in a_vec]
        v = [round(math.ldexp(y, b_bits - e_b)) for y in b_vec]
        ref = math.fsum(x * y for x, y in zip(a_vec, b_vec))

        hi = 0.0
        lo = 0.0
        for m, inv in zip(mods, invs):
            half_m = m // 2
            s_mod = 0
            for ui, vi in zip(u, v):
                ru = ui % m
                if ru > half_m:
                    ru -= m
                rv = vi % m
                if rv > half_m:
                    rv -= m
                s_mod += ru * rv
            cm = s_mod % m
            d = (cm * inv) % m
            if d > half_m:
                d -= m
            t_hi = d / float(m)
            t_lo = (d - t_hi * m) / float(m)
            hi, lo = _two_sum(hi, t_hi)
            lo += t_lo
            hi, lo = _two_sum(hi, lo)

        frac = (hi - round(hi)) + lo
        approx = math.ldexp(m_hi * frac + m_lo * frac, e_a + e_b - 2 * b_bits)
        rel = abs(approx - ref) / max(abs(ref), 1e-12)
        if rel > max_rel_err:
            max_rel_err = rel

    return {
        "schema_version": OZAKI_FP64_SCHEMA_VERSION,
        "mode": "ozaki_fp64_cpu_crt_reference",
        "ok": bool(max_rel_err <= 1e-10),
        "k_dim": int(k_dim),
        "n_moduli": len(mods),
        "moduli": list(mods),
        "dynamic_range_bits": range_bits,
        "operand_scale_bits": b_bits,
        "trials": int(n_trials),
        "max_rel_error": float(f"{max_rel_err:.3e}"),
        "llm_decode_verdict": "NO-GO (HARD_PHYSICS)",
    }


def generate_ozaki_fp64_probe_cu() -> str:
    """Return standalone CUDA + cuBLAS Ozaki-II INT8 Tensor Core FP64 probe source."""
    return r"""
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_CUDA(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        return 1; \
    } \
} while (0)

#define CHECK_CUBLAS(call) do { \
    cublasStatus_t st = (call); \
    if (st != CUBLAS_STATUS_SUCCESS) { \
        std::fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__, (int)st); \
        return 1; \
    } \
} while (0)

__device__ __forceinline__ int8_t center_mod_i64(long long u, int m) {
    int r = (int)(u % (long long)m);
    int half_m = m / 2;
    if (r > half_m) r -= m;
    if (r < -half_m) r += m;
    return (int8_t)r;
}

__global__ void ozaki_split_colmajor_a(
    const double* __restrict__ A, int M, int K, int R, int b_bits, int exp_a,
    const int* __restrict__ moduli, int8_t* __restrict__ A_slices)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)M * (size_t)K;
    if (idx >= total) return;
    long long u = llrint(scalbn(A[idx], b_bits - exp_a));
    for (int r = 0; r < R; ++r) {
        A_slices[(size_t)r * total + idx] = center_mod_i64(u, moduli[r]);
    }
}

__global__ void ozaki_split_colmajor_b(
    const double* __restrict__ B, int K, int N, int R, int b_bits, int exp_b,
    const int* __restrict__ moduli, int8_t* __restrict__ B_slices)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)K * (size_t)N;
    if (idx >= total) return;
    long long v = llrint(scalbn(B[idx], b_bits - exp_b));
    for (int r = 0; r < R; ++r) {
        B_slices[(size_t)r * total + idx] = center_mod_i64(v, moduli[r]);
    }
}

__device__ __forceinline__ void two_sum_f64(double a, double b, double& s, double& e) {
    s = a + b;
    double v = s - a;
    e = (a - (s - v)) + (b - v);
}

__global__ void ozaki_reconstruct_crt_f64(
    const int32_t* __restrict__ C_slices, int M, int N, int R,
    const int* __restrict__ moduli, const int* __restrict__ invs,
    double m_prod_hi, double m_prod_lo, int out_shift, double* __restrict__ C_out)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)M * (size_t)N;
    if (idx >= total) return;
    double hi = 0.0;
    double lo = 0.0;
    for (int r = 0; r < R; ++r) {
        int m = moduli[r];
        int half_m = m / 2;
        long long cval = (long long)C_slices[(size_t)r * total + idx];
        int cm = (int)(cval % (long long)m);
        if (cm < 0) cm += m;
        int d = (int)(((long long)cm * (long long)invs[r]) % (long long)m);
        if (d > half_m) d -= m;
        double dm = (double)m;
        double t_hi = (double)d / dm;
        double t_lo = fma(-t_hi, dm, (double)d) / dm;
        double ns, ne;
        two_sum_f64(hi, t_hi, ns, ne);
        double nlo = lo + t_lo + ne;
        two_sum_f64(ns, nlo, hi, lo);
    }
    double frac = (hi - nearbyint(hi)) + lo;
    double val = fma(m_prod_hi, frac, m_prod_lo * frac);
    C_out[idx] = scalbn(val, out_shift);
}

int main(int argc, char** argv) {
    bool warmup_only = false;
    int M = 2048, N = 2048, K = 2048, R = 14, iters = 6;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--warmup-only") == 0) {
            warmup_only = true;
        } else if (std::strcmp(argv[i], "--m") == 0 && i + 1 < argc) {
            M = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--n") == 0 && i + 1 < argc) {
            N = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--k") == 0 && i + 1 < argc) {
            K = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--moduli") == 0 && i + 1 < argc) {
            R = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--crt-params") == 0 && i + 5 < argc) {
            // parsed downstream
            i += 5;
        }
    }
    M = ((M + 15) / 16) * 16;
    N = ((N + 15) / 16) * 16;
    K = ((K + 15) / 16) * 16;
    if (R < 8) R = 8;
    if (R > 16) R = 16;

    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    cublasHandle_t handle{};
    CHECK_CUBLAS(cublasCreate(&handle));

    if (warmup_only) {
        double *da = nullptr, *db = nullptr, *dc = nullptr;
        CHECK_CUDA(cudaMalloc(&da, 256ULL * 256 * sizeof(double)));
        CHECK_CUDA(cudaMalloc(&db, 256ULL * 256 * sizeof(double)));
        CHECK_CUDA(cudaMalloc(&dc, 256ULL * 256 * sizeof(double)));
        double al = 1.0, be = 0.0;
        CHECK_CUBLAS(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, 256, 256, 256, &al, da, 256, db, 256, &be, dc, 256));
        CHECK_CUDA(cudaDeviceSynchronize());
        cudaFree(da); cudaFree(db); cudaFree(dc);
        cublasDestroy(handle);
        return 0;
    }

    static const int kModBank[16] = {127, 125, 121, 119, 113, 109, 107, 103, 101, 97, 89, 83, 79, 73, 71, 67};
    std::vector<int> h_mods(R), h_invs(R);
    __int128 m_prod = 1;
    double log2_prod = 0.0;
    for (int r = 0; r < R; ++r) {
        h_mods[r] = kModBank[r];
        m_prod *= ( __int128 )kModBank[r];
        log2_prod += std::log2((double)kModBank[r]);
    }
    for (int r = 0; r < R; ++r) {
        __int128 mr = m_prod / ( __int128 )h_mods[r];
        int rem = (int)(mr % ( __int128 )h_mods[r]);
        int inv = 1;
        for (int t = 1; t < h_mods[r]; ++t) {
            if ((rem * t) % h_mods[r] == 1) { inv = t; break; }
        }
        h_invs[r] = inv;
    }
    int b_bits = (int)std::floor((log2_prod - 1.0 - std::log2((double)K)) / 2.0);
    if (b_bits > 48) b_bits = 48;
    double m_hi = (double)m_prod;
    long double m_ld = (long double)m_prod - (long double)m_hi;
    double m_lo = (double)m_ld;

    size_t szA = (size_t)M * K;
    size_t szB = (size_t)K * N;
    size_t szC = (size_t)M * N;
    std::vector<double> hA(szA), hB(szB), hC_ref(szC), hC_oz(szC);
    uint32_t rng = 1337u;
    auto next_u = [&rng]() -> double {
        rng = rng * 1664525u + 1013904223u;
        return ((double)(rng >> 8) / (double)(1u << 24)) * 2.0 - 1.0;
    };
    for (size_t i = 0; i < szA; ++i) hA[i] = next_u();
    for (size_t i = 0; i < szB; ++i) hB[i] = next_u();

    double *dA = nullptr, *dB = nullptr, *dC_ref = nullptr, *dC_oz = nullptr;
    int8_t *dA_sl = nullptr, *dB_sl = nullptr;
    int32_t *dC_sl = nullptr;
    int *d_mods = nullptr, *d_invs = nullptr;
    CHECK_CUDA(cudaMalloc(&dA, szA * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&dB, szB * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&dC_ref, szC * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&dC_oz, szC * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&dA_sl, (size_t)R * szA));
    CHECK_CUDA(cudaMalloc(&dB_sl, (size_t)R * szB));
    CHECK_CUDA(cudaMalloc(&dC_sl, (size_t)R * szC * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_mods, R * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_invs, R * sizeof(int)));

    CHECK_CUDA(cudaMemcpy(dA, hA.data(), szA * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dB, hB.data(), szB * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_mods, h_mods.data(), R * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_invs, h_invs.data(), R * sizeof(int), cudaMemcpyHostToDevice));

    double alpha_d = 1.0, beta_d = 0.0;
    int32_t alpha_i = 1, beta_i = 0;
    CHECK_CUBLAS(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &alpha_d, dA, M, dB, K, &beta_d, dC_ref, M));
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    CHECK_CUDA(cudaEventRecord(ev0));
    for (int it = 0; it < iters; ++it) {
        CHECK_CUBLAS(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &alpha_d, dA, M, dB, K, &beta_d, dC_ref, M));
    }
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms_nat = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_nat, ev0, ev1));
    double nat_avg_ms = (double)ms_nat / (double)iters;

    // Split + INT8 Tensor Core batched GEMMs + CRT Reconstruct
    auto run_ozaki_pass = [&]() -> int {
        int thr = 256;
        ozaki_split_colmajor_a<<<(int)((szA + thr - 1) / thr), thr>>>(dA, M, K, R, b_bits, 0, d_mods, dA_sl);
        ozaki_split_colmajor_b<<<(int)((szB + thr - 1) / thr), thr>>>(dB, K, N, R, b_bits, 0, d_mods, dB_sl);
        for (int r = 0; r < R; ++r) {
            CHECK_CUBLAS(cublasGemmEx(
                handle, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K,
                &alpha_i,
                dA_sl + (size_t)r * szA, CUDA_R_8I, M,
                dB_sl + (size_t)r * szB, CUDA_R_8I, K,
                &beta_i,
                dC_sl + (size_t)r * szC, CUDA_R_32I, M,
                CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        ozaki_reconstruct_crt_f64<<<(int)((szC + thr - 1) / thr), thr>>>(
            dC_sl, M, N, R, d_mods, d_invs, m_hi, m_lo, -2 * b_bits, dC_oz);
        return 0;
    };

    if (run_ozaki_pass() != 0) return 1;
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaEventRecord(ev0));
    for (int it = 0; it < iters; ++it) {
        if (run_ozaki_pass() != 0) return 1;
    }
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms_oz = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_oz, ev0, ev1));
    double oz_avg_ms = (double)ms_oz / (double)iters;

    CHECK_CUDA(cudaMemcpy(hC_ref.data(), dC_ref, szC * sizeof(double), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hC_oz.data(), dC_oz, szC * sizeof(double), cudaMemcpyDeviceToHost));
    double max_rel = 0.0;
    for (size_t i = 0; i < szC; ++i) {
        double denom = std::fabs(hC_ref[i]) > 1e-12 ? std::fabs(hC_ref[i]) : 1e-12;
        double rel = std::fabs(hC_oz[i] - hC_ref[i]) / denom;
        if (rel > max_rel) max_rel = rel;
    }

    double gflops = 2.0 * (double)M * (double)N * (double)K;
    double nat_tflops = gflops / (nat_avg_ms * 1e9);
    double oz_tflops = gflops / (oz_avg_ms * 1e9);
    std::printf(
        "{\"mode\":\"ozaki_fp64\",\"gpu_name\":\"%s\",\"cc_major\":%d,\"cc_minor\":%d,"
        "\"sm_count\":%d,\"m\":%d,\"n\":%d,\"k\":%d,\"n_moduli\":%d,\"dynamic_range_bits\":%.2f,"
        "\"native_fp64_ms\":%.4f,\"ozaki_int8_ms\":%.4f,\"native_fp64_tflops\":%.4f,"
        "\"ozaki_fp64_tflops\":%.4f,\"speedup_vs_native\":%.4f,\"max_rel_error\":%.3e}\n",
        prop.name, prop.major, prop.minor, prop.multiProcessorCount, M, N, K, R, log2_prod,
        nat_avg_ms, oz_avg_ms, nat_tflops, oz_tflops, oz_tflops / (nat_tflops > 1e-9 ? nat_tflops : 1e-9),
        max_rel);

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(dA); cudaFree(dB); cudaFree(dC_ref); cudaFree(dC_oz);
    cudaFree(dA_sl); cudaFree(dB_sl); cudaFree(dC_sl);
    cudaFree(d_mods); cudaFree(d_invs);
    cublasDestroy(handle);
    return 0;
}
"""


def parse_ozaki_fp64_stdout(stdout_text: str) -> dict[str, Any]:
    """Parse stdout JSON emitted by the Ozaki-II FP64 CUDA/cuBLAS probe."""
    for line in stdout_text.splitlines():
        s = line.strip()
        if not s or not s.startswith("{"):
            continue
        try:
            raw = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(raw, dict) and raw.get("mode") == "ozaki_fp64":
            nat_tf = _finite_float(raw.get("native_fp64_tflops"), 0.0)
            oz_tf = _finite_float(raw.get("ozaki_fp64_tflops"), 0.0)
            rel_err = _finite_float(raw.get("max_rel_error"), 1.0)
            spd = _finite_float(
                raw.get("speedup_vs_native"),
                oz_tf / max(1e-9, nat_tf) if nat_tf > 0.0 else 0.0,
            )
            accurate = rel_err <= 1e-9
            hpc_go = accurate and spd >= 1.5
            return {
                "schema_version": OZAKI_FP64_SCHEMA_VERSION,
                "ok": True,
                "mode": "ozaki_fp64",
                "gpu_name": str(raw.get("gpu_name") or "unknown"),
                "cc_major": int(raw.get("cc_major") or 0),
                "cc_minor": int(raw.get("cc_minor") or 0),
                "sm_count": int(raw.get("sm_count") or 0),
                "m": int(raw.get("m") or 0),
                "n": int(raw.get("n") or 0),
                "k": int(raw.get("k") or 0),
                "n_moduli": int(raw.get("n_moduli") or 0),
                "dynamic_range_bits": round(_finite_float(raw.get("dynamic_range_bits"), 0.0), 2),
                "native_fp64_ms": round(_finite_float(raw.get("native_fp64_ms"), 0.0), 4),
                "ozaki_int8_ms": round(_finite_float(raw.get("ozaki_int8_ms"), 0.0), 4),
                "native_fp64_tflops": round(nat_tf, 4),
                "ozaki_fp64_tflops": round(oz_tf, 4),
                "speedup_vs_native": round(spd, 4),
                "max_rel_error": float(f"{rel_err:.3e}"),
                "accurate_fp64": bool(accurate),
                "hpc_fp64_verdict": "GO_HPC_FP64_EMULATION" if hpc_go else "NO-GO",
                "llm_decode_verdict": "NO-GO (HARD_PHYSICS)",
                "llm_decode_reason": (
                    "Autoregressive LLM decode is VRAM-bandwidth bound (I~2 op/B); FP64 CRT slicing inflates "
                    "traffic vs Q4/Q8. Use Ozaki-II strictly for compute-bound scientific FP64 HPC GEMMs."
                ),
            }
    raise ValueError("No valid mode='ozaki_fp64' JSON record found in stdout")


def run_ozaki_fp64_probe(
    *,
    m: int = 2048,
    n: int = 2048,
    k: int = 2048,
    n_moduli: int = 14,
    iters: int = 6,
    arch: str | None = None,
    cache_dir: str | Path | None = None,
    timeout_s: float = 20.0,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Compile (cached) and execute the Ozaki-II INT8 CRT FP64 probe linking -lcublas."""
    import hashlib
    import time

    from .hw_probe import detect_cuda_arch, find_nvcc, normalize_cuda_arch

    nvcc_bin = find_nvcc()
    if not nvcc_bin:
        raise RuntimeError("nvcc not found; pass --parse-log or --self-test for offline analysis")
    target_arch = normalize_cuda_arch(arch) or detect_cuda_arch() or "sm_86"

    src_text = generate_ozaki_fp64_probe_cu()
    src_hash = hashlib.sha256(src_text.encode("utf-8")).hexdigest()
    if cache_dir is not None:
        raw_cdir = Path(cache_dir)
    else:
        xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
        base_cache = Path(xdg) if xdg else (Path.home() / ".cache")
        raw_cdir = base_cache / "rooflab" / "cuda_cache"
    cdir = _ensure_secure_cache_dir(raw_cdir)
    sig = hashlib.sha256(f"{src_hash}|{nvcc_bin}|{target_arch}|cublas".encode("utf-8")).hexdigest()[:16]
    src_path = cdir / f"orion_ozaki_fp64_{sig}.cu"
    bin_path = cdir / f"orion_ozaki_fp64_{target_arch}_{sig}"
    if src_path.is_symlink() or bin_path.is_symlink():
        raise PermissionError(f"Refusing symlinked cache artifact under {cdir}")

    compile_s = 0.0
    ptxas_records: list[dict[str, Any]] = []
    if force_rebuild or not (bin_path.is_file() and os.access(bin_path, os.X_OK)):
        src_fd, tmp_src_s = tempfile.mkstemp(dir=str(cdir), prefix=f".{src_path.name}.tmp.", suffix=".cu")
        tmp_src = Path(tmp_src_s)
        try:
            with os.fdopen(src_fd, "w", encoding="utf-8") as fh:
                fh.write(src_text)
            os.replace(str(tmp_src), str(src_path))
        except Exception:
            tmp_src.unlink(missing_ok=True)
            raise

        bin_fd, tmp_bin_s = tempfile.mkstemp(dir=str(cdir), prefix=f".{bin_path.name}.tmp.")
        os.close(bin_fd)
        tmp_bin = Path(tmp_bin_s)
        nvcc_dir = Path(nvcc_bin).parent
        conda_cxx = nvcc_dir / "x86_64-conda-linux-gnu-c++"
        cmd = [
            nvcc_bin,
            "-std=c++17",
            "-O3",
            f"-arch={target_arch}",
            "-Xptxas=-v",
        ]
        if conda_cxx.is_file():
            cmd.extend(["-ccbin", str(conda_cxx)])
        elif Path("/usr/bin/g++").is_file():
            cmd.extend(["-allow-unsupported-compiler", "-ccbin", "/usr/bin/g++"])
        cmd.extend([str(src_path), "-lcublas", "-o", str(tmp_bin)])

        env = dict(os.environ)
        if Path("/usr/bin/as").is_file():
            env["PATH"] = "/usr/bin:/bin:" + env.get("PATH", "")
        t0 = time.monotonic()
        try:
            cp = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                errors="replace",
                env=env,
                timeout=120,
                check=False,
            )
            compile_s = round(time.monotonic() - t0, 3)
            if cp.returncode != 0:
                raise RuntimeError(f"nvcc ozaki-fp64 compile failed (rc={cp.returncode}): {(cp.stderr or cp.stdout)[-400:]}")
            os.chmod(tmp_bin, 0o755)
            os.replace(str(tmp_bin), str(bin_path))
        except Exception:
            tmp_bin.unlink(missing_ok=True)
            raise
        ptxas_records = parse_ptxas_output((cp.stderr or "") + "\n" + (cp.stdout or ""), threads_per_block=256, arch=target_arch)

    run_env = dict(os.environ)
    cuda_lib = Path(nvcc_bin).parent.parent / "lib"
    if cuda_lib.is_dir():
        prev_ld = run_env.get("LD_LIBRARY_PATH", "")
        run_env["LD_LIBRARY_PATH"] = f"{cuda_lib}:{prev_ld}" if prev_ld else str(cuda_lib)

    t1 = time.monotonic()
    subprocess.run(
        [str(bin_path), "--warmup-only"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        errors="replace",
        env=run_env,
        timeout=min(10.0, max(5.0, float(timeout_s))),
        check=False,
    )
    with TelemetrySampler(interval_ms=25.0) as t_sampler:
        run_cp = subprocess.run(
            [
                str(bin_path),
                "--m", str(int(m)),
                "--n", str(int(n)),
                "--k", str(int(k)),
                "--moduli", str(int(n_moduli)),
                "--iters", str(int(iters)),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            env=run_env,
            timeout=max(5.0, float(timeout_s)),
            check=False,
        )
    run_s = round(time.monotonic() - t1, 3)
    if run_cp.returncode != 0:
        raise RuntimeError(f"ozaki-fp64 execution failed (rc={run_cp.returncode}): {(run_cp.stderr or run_cp.stdout)[-300:]}")

    report = parse_ozaki_fp64_stdout(run_cp.stdout)
    report["arch"] = target_arch
    report["binary"] = str(bin_path)
    report["compile_s"] = compile_s
    report["run_s"] = run_s
    if ptxas_records:
        report["ptxas_zero_spills"] = all(
            int(rec.get("stack", 0)) == 0 and int(rec.get("spill_stores", 0)) == 0 and int(rec.get("spill_loads", 0)) == 0
            for rec in ptxas_records
        )
        report["ptxas_kernels"] = len(ptxas_records)
    tel_samples = list(t_sampler.samples)
    if tel_samples:
        report["telemetry_sample_count"] = len(tel_samples)
    return report


def render_ozaki_fp64_ascii(report: Mapping[str, Any], *, max_width: int = 78) -> str:
    """Render concise <=78-col pure-ASCII terminal summary of Ozaki-II FP64 CRT benchmark."""
    w = max(64, min(78, int(max_width)))
    inner = w - 4
    bar = "+" + "-" * (w - 2) + "+"
    lines = [
        bar,
        f"| {'ROOFLAB CUDA-BENCH // OZAKI-II INT8 CRT FP64 PROBE':<{inner}} |",
        bar,
    ]
    if report.get("mode") == "ozaki_fp64_cpu_crt_reference":
        cpu_rows = (
            f"Mode     : CPU Reference (k={report.get('k_dim')}, R={report.get('n_moduli')} coprime moduli)",
            f"Range    : {report.get('dynamic_range_bits')} bits (scale={report.get('operand_scale_bits')}b)",
            f"Accuracy : max_rel_error={report.get('max_rel_error')} (ok={report.get('ok')})",
            f"LLM Path : {report.get('llm_decode_verdict')}",
        )
        for row in cpu_rows:
            lines.append(f"| {row[:inner]:<{inner}} |")
        lines.append(bar)
        return "\n".join(lines) + "\n"

    gpu_line = f"GPU      : {report.get('gpu_name')} ({report.get('arch', 'sm_86')}, {report.get('m')}x{report.get('n')}x{report.get('k')})"
    perf_line = f"Native   : {report.get('native_fp64_tflops')} TFLOPS ({report.get('native_fp64_ms')} ms)"
    oz_line = f"Ozaki-II : {report.get('ozaki_fp64_tflops')} TFLOPS ({report.get('ozaki_int8_ms')} ms, R={report.get('n_moduli')}) = {report.get('speedup_vs_native')}x"
    err_line = f"Accuracy : max_rel_error={report.get('max_rel_error')} (accurate={report.get('accurate_fp64')})"
    verd_line = f"Verdict  : HPC={report.get('hpc_fp64_verdict')} | LLM_Decode={report.get('llm_decode_verdict')}"
    for ln in (gpu_line, perf_line, oz_line, err_line, verd_line):
        lines.append(f"| {str(ln)[:inner]:<{inner}} |")
    lines.append(bar)
    return "\n".join(lines) + "\n"


