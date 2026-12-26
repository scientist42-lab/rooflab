// Fair Wave32 vs Wave64 RMSNorm microbenchmark on RDNA 3.5 (gfx1151).
// Compile the EXACT same source twice:
//   Wave32: hipcc -O3 --offload-arch=gfx1151 wave32_vs_wave64_rmsnorm.hip.cpp -o rmsnorm_w32
//   Wave64: hipcc -O3 --offload-arch=gfx1151 -mwavefrontsize64 wave32_vs_wave64_rmsnorm.hip.cpp -o rmsnorm_w64
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

template <int BLOCK_SIZE>
__global__ void rmsnorm_f32_vec4_kernel(
    const float4 * __restrict__ x,
    const float4 * __restrict__ w,
    float4 * __restrict__ y,
    int dim4,
    float inv_dim,
    float eps
) {
    constexpr int MAX_WAVES = BLOCK_SIZE / 32;
    __shared__ float s_wave[MAX_WAVES];
    __shared__ float s_inv_rms;

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (warpSize - 1);
    const int wid = tid / warpSize;
    const int nwaves = BLOCK_SIZE / warpSize;

    const float4 * x_row = x + static_cast<size_t>(row) * static_cast<size_t>(dim4);
    float4 * y_row = y + static_cast<size_t>(row) * static_cast<size_t>(dim4);

    float ss = 0.0f;
    for (int i = tid; i < dim4; i += BLOCK_SIZE) {
        float4 v = x_row[i];
        ss = fmaf(v.x, v.x, ss);
        ss = fmaf(v.y, v.y, ss);
        ss = fmaf(v.z, v.z, ss);
        ss = fmaf(v.w, v.w, ss);
    }

    #pragma unroll
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        ss += __shfl_xor(ss, off);
    }
    if (lane == 0) {
        s_wave[wid] = ss;
    }
    __syncthreads();

    if (wid == 0) {
        float total = (lane < nwaves) ? s_wave[lane] : 0.0f;
        #pragma unroll
        for (int off = MAX_WAVES >> 1; off > 0; off >>= 1) {
            total += __shfl_xor(total, off);
        }
        if (lane == 0) {
            s_inv_rms = rsqrtf(total * inv_dim + eps);
        }
    }
    __syncthreads();

    const float scale = s_inv_rms;
    for (int i = tid; i < dim4; i += BLOCK_SIZE) {
        float4 xv = x_row[i];
        float4 wv = w[i];
        y_row[i] = make_float4(xv.x * wv.x * scale, xv.y * wv.y * scale,
                               xv.z * wv.z * scale, xv.w * wv.w * scale);
    }
}

__global__ void probe_wavesize_k(int * out_ws) {
    if (threadIdx.x == 0 && blockIdx.x == 0) out_ws[0] = warpSize;
}

static double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main() {
    if (hipSetDevice(0) != hipSuccess) return 2;
    hipStream_t st = nullptr;
    hipEvent_t e0 = nullptr, e1 = nullptr;
    int * d_ws = nullptr;
    if (hipStreamCreateWithFlags(&st, hipStreamNonBlocking) != hipSuccess ||
        hipEventCreate(&e0) != hipSuccess ||
        hipEventCreate(&e1) != hipSuccess ||
        hipMalloc(&d_ws, sizeof(int)) != hipSuccess) {
        return 3;
    }

    probe_wavesize_k<<<1, 64, 0, st>>>(d_ws);
    int compiled_ws = 0;
    (void)hipMemcpyAsync(&compiled_ws, d_ws, sizeof(int), hipMemcpyDeviceToHost, st);
    (void)hipStreamSynchronize(st);

    const int max_rows = 4096;
    const int max_dim = 5120;
    const size_t buf_bytes = static_cast<size_t>(max_rows) * static_cast<size_t>(max_dim) * sizeof(float);
    float * d_x = nullptr, * d_w = nullptr, * d_y = nullptr;
    if (hipMalloc(&d_x, buf_bytes) != hipSuccess ||
        hipMalloc(&d_w, static_cast<size_t>(max_dim) * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_y, buf_bytes) != hipSuccess) {
        return 4;
    }

    std::vector<float> h_init(static_cast<size_t>(max_dim), 0.5f);
    (void)hipMemcpy(d_w, h_init.data(), h_init.size() * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemset(d_x, 0x3F, buf_bytes);
    (void)hipMemset(d_y, 0x00, buf_bytes);
    (void)hipDeviceSynchronize();

    // Warm up GFXCLK to 2900 MHz before timing
    for (int w = 0; w < 20; ++w) {
        rmsnorm_f32_vec4_kernel<256><<<max_rows, 256, 0, st>>>(
            reinterpret_cast<const float4 *>(d_x),
            reinterpret_cast<const float4 *>(d_w),
            reinterpret_cast<float4 *>(d_y),
            max_dim / 4, 1.0f / static_cast<float>(max_dim), 1e-6f
        );
    }
    (void)hipStreamSynchronize(st);

    const int dims[] = {2048, 4096, 5120};
    printf("{\n");
    printf("  \"compiled_wavefront_size\": %d,\n", compiled_ws);
    printf("  \"block_size\": 256,\n");
    printf("  \"batched_rows\": %d,\n", max_rows);
    printf("  \"results\": {\n");
    for (int di = 0; di < 3; ++di) {
        const int dim = dims[di];
        const int dim4 = dim / 4;
        const float inv_dim = 1.0f / static_cast<float>(dim);

        // (A) Batched 4096-row throughput (pure compute/BW execution, saturates all 40 CUs)
        const int batch_reps = 10;
        std::vector<double> batch_us;
        for (int t = 0; t < 11; ++t) {
            (void)hipEventRecord(e0, st);
            for (int r = 0; r < batch_reps; ++r) {
                rmsnorm_f32_vec4_kernel<256><<<max_rows, 256, 0, st>>>(
                    reinterpret_cast<const float4 *>(d_x),
                    reinterpret_cast<const float4 *>(d_w),
                    reinterpret_cast<float4 *>(d_y),
                    dim4, inv_dim, 1e-6f
                );
            }
            (void)hipEventRecord(e1, st);
            (void)hipEventSynchronize(e1);
            float ms = 0.0f;
            (void)hipEventElapsedTime(&ms, e0, e1);
            batch_us.push_back((static_cast<double>(ms) * 1000.0) / static_cast<double>(batch_reps));
        }
        double med_batch_us = median_of(batch_us);
        // 2x row bytes (read x + write y) + negligible shared w
        double batch_gbps = ((2.0 * static_cast<double>(max_rows) * static_cast<double>(dim) * sizeof(float)) / 1e9)
                          / (med_batch_us * 1e-6);

        // (B) Single-row (B=1 decode) per-op latency amortized over 200 back-to-back launches
        const int b1_reps = 200;
        std::vector<double> b1_us;
        for (int t = 0; t < 11; ++t) {
            (void)hipEventRecord(e0, st);
            for (int r = 0; r < b1_reps; ++r) {
                rmsnorm_f32_vec4_kernel<256><<<1, 256, 0, st>>>(
                    reinterpret_cast<const float4 *>(d_x),
                    reinterpret_cast<const float4 *>(d_w),
                    reinterpret_cast<float4 *>(d_y),
                    dim4, inv_dim, 1e-6f
                );
            }
            (void)hipEventRecord(e1, st);
            (void)hipEventSynchronize(e1);
            float ms = 0.0f;
            (void)hipEventElapsedTime(&ms, e0, e1);
            b1_us.push_back((static_cast<double>(ms) * 1000.0) / static_cast<double>(b1_reps));
        }
        double med_b1_us = median_of(b1_us);

        printf("    \"%d\": {\"batched_4096_us\": %.3f, \"batched_4096_gbps\": %.2f, \"single_row_us\": %.3f}%s\n",
            dim, med_batch_us, batch_gbps, med_b1_us, (di < 2) ? "," : "");
    }
    printf("  }\n");
    printf("}\n");

    (void)hipFree(d_y);
    (void)hipFree(d_w);
    (void)hipFree(d_x);
    (void)hipFree(d_ws);
    (void)hipEventDestroy(e1);
    (void)hipEventDestroy(e0);
    (void)hipStreamDestroy(st);
    return 0;
}
