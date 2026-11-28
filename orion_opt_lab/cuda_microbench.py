"""NVBench-inspired L2-flushing & Graph-Chain CUDA microbenchmark generator and multi-arch PTX occupancy analyzer."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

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
    """Generate a self-contained CUDA C++ Cold-L2 quantized GEMV/MMQ probe for B={1, 4, 8}."""
    m_rows = max(256, int(rows_m))
    k_cols = max(256, int(cols_k))
    flush_mb = max(8, int(l2_flush_mib))
    n_samp = max(5, int(samples))
    clean_quants = [str(q).strip().upper() for q in quants if str(q).strip()]
    if not clean_quants:
        clean_quants = ["Q4_K", "Q8_0"]
    clean_batches = sorted({max(1, int(b)) for b in batch_sizes})
    if not clean_batches:
        clean_batches = [1, 4, 8]

    q_entries: list[str] = []
    for q in clean_quants:
        bw, bb = _QUANT_BLOCK_SPEC_CU.get(q, (256, 144))
        q_entries.append(f'    {{"{q}", {bw}, {bb}}}')
    q_init = ",\n".join(q_entries)
    b_init = ", ".join(str(b) for b in clean_batches)

    return f'''// Orion Layer-0 v3.4 Micro-Probe 3: Cold-L2 Quantized GEMV/MMQ eta_q(B) Anchors
// Build: nvcc -O3 -std=c++17 eta_q_anchor_probe.cu -o eta_q_anchor_probe
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

struct QuantSpec {{
    const char* name;
    int block_weights;
    int block_bytes;
}};

__global__ void l2_flush_kernel(uint32_t* __restrict__ buf, size_t n, uint32_t seed) {{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {{
        buf[i] = (uint32_t)(i + seed);
    }}
}}

// Cold-L2 quantized block-streaming kernel exercising unpack + B-column FMA accumulation
__global__ void quant_gemv_anchor_kernel(
    const uint32_t* __restrict__ w_packed,
    const float* __restrict__ x_act,
    float* __restrict__ y_out,
    int rows_m,
    int words_per_row,
    int batch_size
) {{
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows_m) return;
    const uint32_t* w_row = w_packed + (size_t)row * (size_t)words_per_row;
    float acc[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
    int b_eff = batch_size < 8 ? batch_size : 8;
    for (int j = threadIdx.x; j < words_per_row; j += blockDim.x) {{
        uint32_t packed = w_row[j];
        float w0 = (float)((packed & 0xFFu) - 128) * 0.015625f;
        float w1 = (float)(((packed >> 8) & 0xFFu) - 128) * 0.015625f;
        float w2 = (float)(((packed >> 16) & 0xFFu) - 128) * 0.015625f;
        float w3 = (float)(((packed >> 24) & 0xFFu) - 128) * 0.015625f;
        float wsum = w0 + w1 + w2 + w3;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {{
            if (b < b_eff) {{
                acc[b] = fmaf(wsum, x_act[b * 256 + (j & 255)], acc[b]);
            }}
        }}
    }}
    for (int b = 0; b < b_eff; ++b) {{
        float v = acc[b];
        for (int off = 16; off > 0; off >>= 1) {{
            v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        }}
        if (threadIdx.x == 0) {{
            y_out[b * rows_m + row] = v;
        }}
    }}
}}

int main() {{
    const int rows_m = {m_rows};
    const int cols_k = {k_cols};
    const int n_samples = {n_samp};
    const size_t l2_flush_bytes = (size_t){flush_mb} * 1024ULL * 1024ULL;
    const QuantSpec quants[] = {{
{q_init}
    }};
    const int batches[] = {{ {b_init} }};

    uint32_t* d_flush = nullptr;
    float* d_x = nullptr;
    float* d_y = nullptr;
    cudaMalloc(&d_flush, l2_flush_bytes);
    cudaMalloc(&d_x, 8 * 256 * sizeof(float));
    cudaMalloc(&d_y, (size_t)8 * (size_t)rows_m * sizeof(float));
    cudaMemset(d_x, 0, 8 * 256 * sizeof(float));

    cudaEvent_t ev_s = nullptr, ev_e = nullptr;
    cudaEventCreate(&ev_s);
    cudaEventCreate(&ev_e);

    for (const auto& qs : quants) {{
        int blocks_per_row = (cols_k + qs.block_weights - 1) / qs.block_weights;
        size_t row_bytes = (size_t)blocks_per_row * (size_t)qs.block_bytes;
        int words_per_row = (int)((row_bytes + 3ULL) / 4ULL);
        size_t total_w_bytes = (size_t)rows_m * (size_t)words_per_row * 4ULL;
        uint32_t* d_w = nullptr;
        cudaMalloc(&d_w, total_w_bytes);
        cudaMemset(d_w, 0x55, total_w_bytes);

        dim3 block(32, 4);
        dim3 grid((rows_m + 3) / 4);

        for (int b : batches) {{
            std::vector<double> samples_us;
            samples_us.reserve((size_t)n_samples);
            for (int s = 0; s < n_samples; ++s) {{
                l2_flush_kernel<<<256, 256>>>(d_flush, l2_flush_bytes / 4ULL, (uint32_t)(s + b * 17));
                float ms = 0.0f;
                cudaEventRecord(ev_s);
                quant_gemv_anchor_kernel<<<grid, block>>>(d_w, d_x, d_y, rows_m, words_per_row, b);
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
                "\\"rows_m\\": %d, \\"cols_k\\": %d, \\"bytes_read\\": %zu, "
                "\\"median_us\\": %.4f, \\"achieved_bw_gbps\\": %.3f, \\"l2_flush_bytes\\": %zu}}\\n",
                qs.name, b, rows_m, cols_k, total_w_bytes, med_us, bw_gbps, l2_flush_bytes
            );
        }}
        cudaFree(d_w);
    }}

    cudaEventDestroy(ev_s);
    cudaEventDestroy(ev_e);
    cudaFree(d_flush);
    cudaFree(d_x);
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
