#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

__global__ void empty_k() {}

__global__ void cache_sweep_cached_kernel(
    const float4 * __restrict__ src,
    size_t n4,
    int passes,
    float * __restrict__ out
) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int p = 0; p < passes; ++p) {
        for (size_t i = tid; i < n4; i += stride) {
            float4 v = src[i];
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
    }
    if (tid == 0) out[0] = acc.x + acc.y + acc.z + acc.w;
    else if ((acc.x + acc.y) > 1e30f) out[tid & 255] = acc.x;
}

typedef float nt_v4f __attribute__((ext_vector_type(4)));

__global__ void cache_sweep_nt_kernel(
    const nt_v4f * __restrict__ src,
    size_t n4,
    int passes,
    float * __restrict__ out
) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    nt_v4f acc = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int p = 0; p < passes; ++p) {
        for (size_t i = tid; i < n4; i += stride) {
            nt_v4f v = __builtin_nontemporal_load(src + i);
            acc += v;
        }
    }
    if (tid == 0) out[0] = acc[0] + acc[1] + acc[2] + acc[3];
    else if ((acc[0] + acc[1]) > 1e30f) out[tid & 255] = acc[0];
}

__global__ void l2_mall_flush_k(uint32_t * __restrict__ buf, size_t n, uint32_t seed) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n; i += stride) buf[i] = static_cast<uint32_t>(i ^ seed);
}

__global__ void fma_throughput_k(float * __restrict__ out, int iters) {
    float a = 1.0001f + static_cast<float>(threadIdx.x & 15) * 1e-4f;
    float b = 0.9999f, c = 1.0002f, d = 0.9998f;
    for (int i = 0; i < iters; ++i) {
        a = fmaf(a, b, 1e-6f);
        b = fmaf(b, c, 1e-6f);
        c = fmaf(c, d, 1e-6f);
        d = fmaf(d, a, 1e-6f);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) out[0] = a + b + c + d;
}

__global__ void add_shfl_throughput_k(float * __restrict__ out, int iters) {
    float a = 1.0001f + static_cast<float>(threadIdx.x & 31) * 1e-4f;
    float b = 0.5001f;
    for (int i = 0; i < iters; ++i) {
        a = a + __shfl_xor(a, 1);
        b = b + __shfl_xor(b, 2);
        a = a + __shfl_xor(a, 4);
        b = b + __shfl_xor(b, 8);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) out[0] = a + b;
}

__global__ void threadfence_bench_k(int * __restrict__ g_mem, int iters, int sys_scope) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        for (int i = 0; i < iters; ++i) {
            g_mem[i & 31] = i;
            if (sys_scope) __threadfence_system();
            else __threadfence();
        }
    }
}

__global__ void atomic_grid_barrier_k(
    uint32_t * __restrict__ arrived,
    uint32_t * __restrict__ sense_g,
    int iters,
    uint64_t timeout_wall_ticks,
    uint32_t * __restrict__ timed_out_flag
) {
    int sense = 0;
    const uint32_t nblocks = gridDim.x;
    uint64_t w_start = static_cast<uint64_t>(wall_clock64());
    for (int it = 0; it < iters; ++it) {
        if (threadIdx.x == 0) {
            sense = 1 - sense;
            uint32_t prev = atomicAdd(arrived, 1U);
            if (prev + 1U == nblocks) {
                atomicExch(arrived, 0U);
                __threadfence();
                __hip_atomic_store(sense_g, static_cast<uint32_t>(sense), __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            } else {
                while (__hip_atomic_load(sense_g, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != static_cast<uint32_t>(sense)) {
                    if ((static_cast<uint64_t>(wall_clock64()) - w_start) > timeout_wall_ticks) {
                        *timed_out_flag = 1U;
                        return;
                    }
                }
            }
        }
        __syncthreads();
    }
}

static long read_proc_vm_swap_kb() {
    std::ifstream ifs("/proc/self/status");
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.rfind("VmSwap:", 0) == 0) {
            return std::atol(line.c_str() + 7);
        }
    }
    return 0;
}

static double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main() {
    hipDeviceProp_t prop;
    if (hipSetDevice(0) != hipSuccess || hipGetDeviceProperties(&prop, 0) != hipSuccess) return 2;
    int clock_khz = 0, wc_khz = 100000, l2_b = 0;
    (void)hipDeviceGetAttribute(&clock_khz, hipDeviceAttributeClockRate, 0);
    (void)hipDeviceGetAttribute(&wc_khz, hipDeviceAttributeWallClockRate, 0);
    (void)hipDeviceGetAttribute(&l2_b, hipDeviceAttributeL2CacheSize, 0);

    const size_t max_ws = 128ULL << 20;
    const size_t flush_bytes = 96ULL << 20;
    float4 * d_src = nullptr;
    uint32_t * d_flush = nullptr;
    float * d_out = nullptr;
    int * d_fence = nullptr;
    uint32_t * d_bar = nullptr;
    hipEvent_t e0 = nullptr, e1 = nullptr;
    hipStream_t st = nullptr;

    if (hipMalloc(&d_src, max_ws) != hipSuccess ||
        hipMalloc(&d_flush, flush_bytes) != hipSuccess ||
        hipMalloc(&d_out, 1024 * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_fence, 64 * sizeof(int)) != hipSuccess ||
        hipMalloc(&d_bar, 16 * sizeof(uint32_t)) != hipSuccess ||
        hipStreamCreateWithFlags(&st, hipStreamNonBlocking) != hipSuccess ||
        hipEventCreate(&e0) != hipSuccess ||
        hipEventCreate(&e1) != hipSuccess) {
        return 3;
    }
    (void)hipMemset(d_src, 0x3F, max_ws);
    (void)hipMemset(d_flush, 0x11, flush_bytes);
    (void)hipDeviceSynchronize();

    const std::vector<size_t> ws_list = {
        16ULL << 10, 32ULL << 10, 64ULL << 10, 128ULL << 10, 256ULL << 10, 512ULL << 10,
        1ULL << 20, 1536ULL << 10, 2ULL << 20, 3ULL << 20, 4ULL << 20, 8ULL << 20,
        16ULL << 20, 24ULL << 20, 32ULL << 20, 40ULL << 20, 48ULL << 20, 64ULL << 20,
        96ULL << 20, 128ULL << 20
    };

    struct SweepPt { size_t ws; int passes; double gbps; double us; };
    auto run_cache_path = [&](bool streaming_nt) -> std::vector<SweepPt> {
        std::vector<SweepPt> pts;
        const int blocks = 160;
        const int threads = 256;
        for (size_t ws : ws_list) {
            size_t n4 = ws / sizeof(float4);
            // Aim for >= 256 MiB total read traffic per trial (or cap passes cleanly for small WS)
            int passes = static_cast<int>(std::max<size_t>(4ULL, std::min<size_t>(4096ULL, (512ULL << 20) / ws)));
            auto run_one = [&](bool flush_cache) -> double {
                if (flush_cache && ws > (4ULL << 20)) {
                    l2_mall_flush_k<<<256, 256, 0, st>>>(d_flush, flush_bytes / 4, 7u);
                } else {
                    if (streaming_nt) cache_sweep_nt_kernel<<<blocks, threads, 0, st>>>(reinterpret_cast<const nt_v4f *>(d_src), n4, 2, d_out);
                    else cache_sweep_cached_kernel<<<blocks, threads, 0, st>>>(d_src, n4, 2, d_out);
                }
                (void)hipEventRecord(e0, st);
                if (streaming_nt) cache_sweep_nt_kernel<<<blocks, threads, 0, st>>>(reinterpret_cast<const nt_v4f *>(d_src), n4, passes, d_out);
                else cache_sweep_cached_kernel<<<blocks, threads, 0, st>>>(d_src, n4, passes, d_out);
                (void)hipEventRecord(e1, st);
                (void)hipEventSynchronize(e1);
                float ms = 0.0f;
                (void)hipEventElapsedTime(&ms, e0, e1);
                return static_cast<double>(ms) * 1000.0;
            };
            (void)run_one(true);
            std::vector<double> us_v;
            for (int t = 0; t < 7; ++t) us_v.push_back(run_one(ws > (4ULL << 20)));
            double med_us = median_of(us_v);
            double tot_gb = (static_cast<double>(ws) * static_cast<double>(passes)) / 1e9;
            double gbps = (med_us > 1e-3) ? (tot_gb / (med_us * 1e-6)) : 0.0;
            pts.push_back({ws, passes, gbps, med_us});
        }
        return pts;
    };

    auto cached_pts = run_cache_path(false);
    auto nt_pts = run_cache_path(true);

    // 2. HIP Graph launch overhead + per-node us (1 vs 32 vs 128)
    auto measure_graph_k = [&](int k_nodes) -> double {
        hipGraph_t g = nullptr;
        hipGraphExec_t ge = nullptr;
        (void)hipStreamBeginCapture(st, hipStreamCaptureModeGlobal);
        for (int k = 0; k < k_nodes; ++k) empty_k<<<1, 1, 0, st>>>();
        (void)hipStreamEndCapture(st, &g);
        (void)hipGraphInstantiate(&ge, g, nullptr, nullptr, 0);
        for (int w = 0; w < 5; ++w) (void)hipGraphLaunch(ge, st);
        (void)hipStreamSynchronize(st);
        std::vector<double> vals;
        for (int t = 0; t < 11; ++t) {
            auto t0 = Clock::now();
            for (int r = 0; r < 20; ++r) {
                (void)hipGraphLaunch(ge, st);
                (void)hipStreamSynchronize(st);
            }
            double us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / 20.0;
            vals.push_back(us);
        }
        (void)hipGraphExecDestroy(ge);
        (void)hipGraphDestroy(g);
        return median_of(vals);
    };
    double g1_us = measure_graph_k(1);
    double g32_us = measure_graph_k(32);
    double g128_us = measure_graph_k(128);
    double graph_us_per_node = std::max(0.0, (g128_us - g1_us) / 127.0);

    // 3. FMA vs add+shfl_xor ratio
    auto bench_alu = [&](bool is_fma) -> double {
        const int blocks = 160, threads = 256, iters = 80000;
        for (int w = 0; w < 3; ++w) {
            if (is_fma) fma_throughput_k<<<blocks, threads, 0, st>>>(d_out, iters);
            else add_shfl_throughput_k<<<blocks, threads, 0, st>>>(d_out, iters);
        }
        (void)hipStreamSynchronize(st);
        std::vector<double> v;
        for (int t = 0; t < 9; ++t) {
            (void)hipEventRecord(e0, st);
            if (is_fma) fma_throughput_k<<<blocks, threads, 0, st>>>(d_out, iters);
            else add_shfl_throughput_k<<<blocks, threads, 0, st>>>(d_out, iters);
            (void)hipEventRecord(e1, st);
            (void)hipEventSynchronize(e1);
            float ms = 0.0f;
            (void)hipEventElapsedTime(&ms, e0, e1);
            v.push_back(static_cast<double>(ms) * 1000.0);
        }
        return median_of(v);
    };
    double fma_us = bench_alu(true);
    double shfl_us = bench_alu(false);
    // 4 FMA ops/iter vs 4 add+shfl ops/iter
    double alpha_fma_vs_add_shfl = (fma_us > 1e-3) ? (shfl_us / fma_us) : 0.0;

    // 4. Threadfence device vs system
    auto bench_fence = [&](int sys_scope) -> double {
        const int iters = 2000;
        threadfence_bench_k<<<1, 1, 0, st>>>(d_fence, 100, sys_scope);
        (void)hipStreamSynchronize(st);
        std::vector<double> v;
        for (int t = 0; t < 9; ++t) {
            (void)hipEventRecord(e0, st);
            threadfence_bench_k<<<1, 1, 0, st>>>(d_fence, iters, sys_scope);
            (void)hipEventRecord(e1, st);
            (void)hipEventSynchronize(e1);
            float ms = 0.0f;
            (void)hipEventElapsedTime(&ms, e0, e1);
            v.push_back((static_cast<double>(ms) * 1000.0) / static_cast<double>(iters));
        }
        return median_of(v);
    };
    double fence_dev_us = bench_fence(0);
    double fence_sys_us = bench_fence(1);

    // 5. Atomic grid barrier across 20 blocks (1 per WGP)
    double barrier_us = 0.0;
    bool barrier_timed_out = false;
    {
        const int bar_blocks = std::max(1, prop.multiProcessorCount); // 20 WGPs on gfx1151
        const int bar_iters = 500;
        const uint64_t timeout_ticks = static_cast<uint64_t>(wc_khz) * 500ULL; // 500 ms watchdog
        (void)hipMemset(d_bar, 0, 16 * sizeof(uint32_t));
        atomic_grid_barrier_k<<<bar_blocks, 64, 0, st>>>(d_bar, d_bar + 4, 20, timeout_ticks, d_bar + 8);
        (void)hipStreamSynchronize(st);
        std::vector<double> bv;
        for (int t = 0; t < 7; ++t) {
            (void)hipMemsetAsync(d_bar, 0, 16 * sizeof(uint32_t), st);
            (void)hipEventRecord(e0, st);
            atomic_grid_barrier_k<<<bar_blocks, 64, 0, st>>>(d_bar, d_bar + 4, bar_iters, timeout_ticks, d_bar + 8);
            (void)hipEventRecord(e1, st);
            (void)hipEventSynchronize(e1);
            uint32_t to = 0;
            (void)hipMemcpy(&to, d_bar + 8, sizeof(uint32_t), hipMemcpyDeviceToHost);
            if (to != 0U) { barrier_timed_out = true; break; }
            float ms = 0.0f;
            (void)hipEventElapsedTime(&ms, e0, e1);
            bv.push_back((static_cast<double>(ms) * 1000.0) / static_cast<double>(bar_iters));
        }
        if (!bv.empty() && !barrier_timed_out) barrier_us = median_of(bv);
    }

    // Derived L1 / GL2 / MALL / DRAM plateaus
    auto bw_at = [&](const std::vector<SweepPt> & pts, size_t ws) -> double {
        for (const auto & p : pts) if (p.ws == ws) return p.gbps;
        return 0.0;
    };
    double l1_bw = 0.0, gl2_bw = 0.0, mall_bw = 0.0, dram_bw = 0.0;
    for (const auto & p : cached_pts) {
        if (p.ws <= (256ULL << 10)) l1_bw = std::max(l1_bw, p.gbps);
        else if (p.ws <= (2ULL << 20)) gl2_bw = std::max(gl2_bw, p.gbps);
        else if (p.ws <= (32ULL << 20)) mall_bw = std::max(mall_bw, p.gbps);
        else if (p.ws >= (96ULL << 20)) dram_bw = std::max(dram_bw, p.gbps);
    }
    double dram_nt_bw = bw_at(nt_pts, 128ULL << 20);
    double mall_nt_bw = bw_at(nt_pts, 16ULL << 20);
    long vm_swap_kb = read_proc_vm_swap_kb();

    printf("{\n");
    printf("  \"schema_version\": \"1.0.0\",\n");
    printf("  \"gpu_name\": \"%s\",\n", prop.name);
    printf("  \"arch\": \"gfx1151\",\n");
    printf("  \"wgp_count\": %d,\n", prop.multiProcessorCount);
    printf("  \"clock_ghz\": %.4f,\n", static_cast<double>(clock_khz) / 1e6);
    printf("  \"l2_attr_mb\": %.2f,\n", static_cast<double>(l2_b) / (1024.0 * 1024.0));
    printf("  \"mall_hw_mb\": 32.0,\n");
    printf("  \"vm_swap_kb\": %ld,\n", vm_swap_kb);
    printf("  \"probe_vector\": {\n");
    printf("    \"L0_L1_peak_gbps\": %.2f,\n", l1_bw);
    printf("    \"GL2_2MB_peak_gbps\": %.2f,\n", gl2_bw);
    printf("    \"MALL_32MB_peak_gbps\": %.2f,\n", mall_bw);
    printf("    \"MALL_16MB_streaming_nt_gbps\": %.2f,\n", mall_nt_bw);
    printf("    \"dram_stream_cached_gbps\": %.2f,\n", dram_bw);
    printf("    \"dram_stream_nt_gbps\": %.2f,\n", dram_nt_bw);
    printf("    \"hip_graph_1node_us\": %.3f,\n", g1_us);
    printf("    \"hip_graph_32node_us\": %.3f,\n", g32_us);
    printf("    \"hip_graph_128node_us\": %.3f,\n", g128_us);
    printf("    \"hip_graph_us_per_node\": %.4f,\n", graph_us_per_node);
    printf("    \"atomic_grid_barrier_us\": %.4f,\n", barrier_us);
    printf("    \"barrier_timed_out\": %s,\n", barrier_timed_out ? "true" : "false");
    printf("    \"threadfence_device_us\": %.5f,\n", fence_dev_us);
    printf("    \"threadfence_system_us\": %.5f,\n", fence_sys_us);
    printf("    \"alpha_fma_vs_add_shfl\": %.4f\n", alpha_fma_vs_add_shfl);
    printf("  },\n");
    printf("  \"sweep_cached\": [\n");
    for (size_t i = 0; i < cached_pts.size(); ++i) {
        const auto & p = cached_pts[i];
        printf("    {\"ws_kb\": %.2f, \"ws_mb\": %.4f, \"passes\": %d, \"gbps\": %.2f, \"kernel_us\": %.2f}%s\n",
            static_cast<double>(p.ws) / 1024.0, static_cast<double>(p.ws) / (1024.0 * 1024.0),
            p.passes, p.gbps, p.us, (i + 1 < cached_pts.size()) ? "," : "");
    }
    printf("  ],\n");
    printf("  \"sweep_streaming_nt\": [\n");
    for (size_t i = 0; i < nt_pts.size(); ++i) {
        const auto & p = nt_pts[i];
        printf("    {\"ws_kb\": %.2f, \"ws_mb\": %.4f, \"passes\": %d, \"gbps\": %.2f, \"kernel_us\": %.2f}%s\n",
            static_cast<double>(p.ws) / 1024.0, static_cast<double>(p.ws) / (1024.0 * 1024.0),
            p.passes, p.gbps, p.us, (i + 1 < nt_pts.size()) ? "," : "");
    }
    printf("  ]\n");
    printf("}\n");

    (void)hipEventDestroy(e0);
    (void)hipEventDestroy(e1);
    (void)hipStreamDestroy(st);
    (void)hipFree(d_bar);
    (void)hipFree(d_fence);
    (void)hipFree(d_out);
    (void)hipFree(d_flush);
    (void)hipFree(d_src);
    return 0;
}
