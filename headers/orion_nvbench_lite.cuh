// orion_nvbench_lite.cuh - Zero-dependency NVBench-style L2-flushing CUDA microbenchmark header.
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
