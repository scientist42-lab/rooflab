# Strix Halo Day-1 X-Ray Scorecard: Qwen3.8-27B

- Hardware: `AMD Strix Halo (gfx1151, 128 GiB LPDDR5X UMA)`
- Schedule: `N=6` alternating `AB/BA/BA/AB/AB/BA` (`first-arm balanced`)
- Verdict (`ROCm_HIP` vs `Vulkan_RADV`): **`STAT_REGRESSION`** (winner: `Vulkan_RADV`, delta `-1.50%`, 95% t-CI `[-2.40%, -0.61%]`, p=`0.0312`)

| Backend | Decode (tok/s) | CV% | Mean Power (W) | Energy (J/tok) | Efficiency (tok/J) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vulkan_RADV | 12.24 | 0.13% | 96.24 | 7.8642 | 0.127 |
| ROCm_HIP | 12.05 | 0.86% | 110.94 | 9.2038 | 0.109 |

## Speculative Verify Latency Curve `c(B=1..8)`

| Batch B | Vulkan_RADV (ms) | ROCm_HIP (ms) | Vulkan_RADV c(B)/c(1) | ROCm_HIP c(B)/c(1) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 81.468 | 88.036 | 1.000x | 1.000x |
| 2 | 82.390 | 91.181 | 1.011x | 1.036x |
| 3 | 83.334 | 92.183 | 1.023x | 1.047x |
| 4 | 83.836 | 92.790 | 1.029x | 1.054x |
| 5 | 88.322 | 97.321 | 1.084x | 1.105x |
| 6 | 90.949 | 102.250 | 1.116x | 1.161x |
| 7 | 93.302 | 112.904 | 1.145x | 1.282x |
| 8 | 97.942 | 123.193 | 1.202x | 1.399x |

## AMDGCN Kernel Register & Spill Audit

- `libggml-hip.so` (`SKIPPED`): kernels=`0`, max_vgprs=`0`, max_sgprs=`0`, scratch_spill_ops=`0`

Reproduced with `rooflab/kits/strix_halo` (https://github.com/scientist42-lab/rooflab).
