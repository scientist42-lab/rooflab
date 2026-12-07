# Strix Halo Day-1 X-Ray Scorecard: Qwen3.6-35B

- Hardware: `AMD Strix Halo (gfx1151, 128 GiB LPDDR5X UMA)`
- Schedule: `N=6` alternating `AB/BA/BA/AB/AB/BA` (`first-arm balanced`)
- Verdict (`ROCm_HIP` vs `Vulkan_RADV`): **`STAT_REGRESSION`** (winner: `Vulkan_RADV`, delta `-14.62%`, 95% t-CI `[-15.11%, -14.12%]`, p=`0.0312`)

| Backend | Decode (tok/s) | CV% | Mean Power (W) | Energy (J/tok) | Efficiency (tok/J) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vulkan_RADV | 58.55 | 0.36% | 80.35 | 1.3724 | 0.729 |
| ROCm_HIP | 49.99 | 0.53% | 77.44 | 1.5491 | 0.646 |

## Speculative Verify Latency Curve `c(B=1..8)`

| Batch B | Vulkan_RADV (ms) | ROCm_HIP (ms) | Vulkan_RADV c(B)/c(1) | ROCm_HIP c(B)/c(1) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 17.529 | 23.136 | 1.000x | 1.000x |
| 2 | 21.784 | 27.340 | 1.243x | 1.182x |
| 3 | 24.328 | 30.126 | 1.388x | 1.302x |
| 4 | 26.097 | 31.877 | 1.489x | 1.378x |
| 5 | 27.916 | 37.840 | 1.593x | 1.636x |
| 6 | 30.902 | 38.762 | 1.763x | 1.675x |
| 7 | 32.752 | 42.115 | 1.868x | 1.820x |
| 8 | 34.539 | 43.513 | 1.970x | 1.881x |

## AMDGCN Kernel Register & Spill Audit

- `libggml-hip.so` (`SKIPPED`): kernels=`0`, max_vgprs=`0`, max_sgprs=`0`, scratch_spill_ops=`0`

Reproduced with `rooflab/kits/strix_halo` (https://github.com/scientist42-lab/rooflab).
