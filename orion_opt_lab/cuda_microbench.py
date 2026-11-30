"""NVBench-inspired L2-flushing & Graph-Chain CUDA microbenchmark generator and multi-arch PTX occupancy analyzer."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .hw_probe_v2 import fit_eta_q_anchors, fit_small_op_floor_us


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
    return asdict(ARCH_LIMITS.get(arch, ARCH_LIMITS["sm_61"]))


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
    return f'''// Orion Layer-0 v3.4 Micro-Probe 2: Non-GEMM Small-Op Execution Floor (small_op_floor_us)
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

    return f'''// Orion Layer-0 v3.4 Micro-Probe 3: SASS-Representative Cold-L2 Quantized MMVQ/MMQ eta_q(B) Probe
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
_SASS_INSN_RE = re.compile(r"/\*[0-9a-fA-F]+\*/\s*(?:@!?U?P\d+\s+)?([A-Z][A-Z0-9_.]*)\b")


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


def parse_cuobjdump_sass(text: str) -> dict[str, dict[str, Any]]:
    """Parse `cuobjdump --dump-sass` disassembly into per-kernel opcode counters."""
    out: dict[str, dict[str, Any]] = {}
    cur: dict[str, Any] | None = None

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
                    "call_ops": 0,
                },
            )
            continue
        if cur is None:
            continue
        mi = _SASS_INSN_RE.search(line)
        if not mi:
            continue
        op = mi.group(1)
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
        elif op.startswith(("FFMA", "HFMA", "DFMA", "FMA", "FMUL", "FADD", "HMUL", "HADD")):
            cur["ffma_ops"] += 1
            cur["compute_ops"] += 1
        elif op.startswith("IMAD") and ".MOV" not in op and ".WIDE" not in op and ".IADD" not in op:
            cur["imad_compute_ops"] += 1
            cur["compute_ops"] += 1
        elif op == "CALL" or op.startswith("CALL."):
            cur["call_ops"] += 1

    for rec in out.values():
        comp = max(1, int(rec["compute_ops"]))
        rec["ldg_per_compute"] = round(float(rec["ldg_total_count"]) / float(comp), 3)
        rec["ldg_per_idp"] = round(float(rec["ldg_total_count"]) / float(rec["idp_ops"]), 3) if rec["idp_ops"] > 0 else None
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
        calls = int(rec.get("call_ops", 0) or 0)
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
            "call_ops": calls,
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
