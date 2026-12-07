# Strix Halo Day-1 X-Ray Scorecard: Gemma-4-26B

- Hardware: `AMD Strix Halo (gfx1151, 128 GiB LPDDR5X UMA)`
- Schedule: `N=6` alternating `AB/BA/BA/AB/AB/BA` (`first-arm balanced`)
- Verdict (`ROCm_HIP` vs `Vulkan_RADV`): **`STAT_REGRESSION`** (winner: `Vulkan_RADV`, delta `-12.07%`, 95% t-CI `[-13.75%, -10.39%]`, p=`0.0312`)

| Backend | Decode (tok/s) | CV% | Mean Power (W) | Energy (J/tok) | Efficiency (tok/J) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vulkan_RADV | 75.28 | 0.28% | 75.14 | 0.9982 | 1.002 |
| ROCm_HIP | 66.19 | 1.26% | 76.02 | 1.1485 | 0.871 |

## Speculative Verify Latency Curve `c(B=1..8)`

| Batch B | Vulkan_RADV (ms) | ROCm_HIP (ms) | Vulkan_RADV c(B)/c(1) | ROCm_HIP c(B)/c(1) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 13.225 | 17.892 | 1.000x | 1.000x |
| 2 | 16.835 | 21.488 | 1.273x | 1.201x |
| 3 | 19.013 | 24.120 | 1.438x | 1.348x |
| 4 | 22.007 | 26.011 | 1.664x | 1.454x |
| 5 | 24.111 | 28.346 | 1.823x | 1.584x |
| 6 | 26.649 | 30.662 | 2.015x | 1.714x |
| 7 | 27.480 | 31.789 | 2.078x | 1.777x |
| 8 | 30.209 | 34.232 | 2.284x | 1.913x |

## AMDGCN Kernel Register & Spill Audit

- `libggml-hip.so` (`SKIPPED`): kernels=`0`, max_vgprs=`0`, max_sgprs=`0`, scratch_spill_ops=`0`

Reproduced with `rooflab/kits/strix_halo` (https://github.com/scientist42-lab/rooflab).
