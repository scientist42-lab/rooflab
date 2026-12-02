// orion_nvbench_lite.cuh - Zero-dependency NVBench-style L2-flushing & Graph-Chain CUDA microbenchmark header.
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
