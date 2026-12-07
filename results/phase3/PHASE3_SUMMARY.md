# Phase 3 Report: Kernel Time Budgets, Vulkan P1a Fix & ROCm RDNA3.5 MMVQ Patch (Strix Halo gfx1151)

- **Hardware / Firmware:** AMD Ryzen AI Max+ 395 (`Ryzen AI Max+ 395`, `Family 1Ah Model 70h A0`), Radeon 8060S (`gfx1151`, 20 WGP / 40 CU, `2 MiB GL2`, `32 MiB MALL`), 128 GiB Unified LPDDR5X-8000 (`256-bit`, `256.0 GB/s` theoretical, `237.31 GB/s` HIP STREAM), BeyondMax `AXB35-02` BIOS `1.07`
- **Patches Exported (Strictly Local on `feat/strix-halo-bench`):**
  - Vulkan P1a: [`0001-vulkan-env-bool-parsing.patch`](patches/0001-vulkan-env-bool-parsing.patch) (`ggml/src/ggml-vulkan/ggml-vulkan.cpp`)
  - ROCm HIP P2d: [`0002-hip-mmvq-rdna3_5-parameters.patch`](patches/0002-hip-mmvq-rdna3_5-parameters.patch) (`ggml/src/ggml-cuda/mmvq.cu`)
- **Verification Artifacts:** [`time_budgets.json`](time_budgets.json), [`phase3_2_vulkan_p1_screen.json`](phase3_2_vulkan_p1_screen.json), [`phase3_2_vulkan_p1c_only_screen.json`](phase3_2_vulkan_p1c_only_screen.json), [`phase3_2_rocm_baseline.json`](phase3_2_rocm_baseline.json), [`phase3_2_rocm_p2d_screen.json`](phase3_2_rocm_p2d_screen.json), [`phase3_2_rocm_p3_screen.json`](phase3_2_rocm_p3_screen.json), [`phase3_3_ab_verified.json`](phase3_3_ab_verified.json)

---

## 3.1 Root-Cause Discovery & Kernel Time Budgets

### Bug Found in `ggml-vulkan.cpp`: `GGML_VK_DISABLE_COOPMAT=0` Still Disabled `KHR_coopmat`
Upstream `ggml-vulkan.cpp` checked `!getenv("GGML_VK_DISABLE_COOPMAT")` (pointer presence rather than boolean truthiness), so setting `GGML_VK_DISABLE_COOPMAT=0` disabled `VK_KHR_cooperative_matrix`, `VK_NV_cooperative_matrix2`, and `VK_KHR_shader_integer_dot_product`. With `COOPMAT` genuinely enabled (`unset` / `P1a ggml_vk_env_bool`), `pp512` beats ROCm across all three models:

| Model | Vulkan True-COOPMAT `pp512` (`t/s`) | ROCm HIP `pp512` (`t/s`) | Vulkan vs ROCm |
|---|---|---|---|
| `Gemma-4-26B` (`UD-Q4_K_XL`) | `2073.62` | `1678.75` | `+23.52%` |
| `Qwen3.8-27B` (`UD-Q4_K_XL`) | `436.80` | `404.45` | `+8.00%` |
| `Qwen3.6-35B` (`UD-Q5_K_XL`) | `1596.40` | `1544.00` | `+3.39%` |

### `B=1` Decode Time Budgets (`rooflab/results/phase3/time_budgets.json`)
- **`Gemma-4-26B` (`exact_active_mib = 2088.3`):** `d=0` `75.53 t/s` (`13.241 ms`), STREAM floor `9.227 ms` (`108.37 t/s`). Weight reads = `10.50 ms` (`79.29%`), KV/state = `0.65 ms` (`4.88%`), non-weight = `2.53 ms` (`19.13%`), reclaimable gap = `4.01 ms`.
- **`Qwen3.6-35B` (`exact_active_mib = 2749.2`):** `d=0` `58.20 t/s` (`17.182 ms`), STREAM floor `12.271 ms` (`81.49 t/s`). Weight reads = `10.52 ms` (`61.21%`), KV/state = `2.27 ms` (`13.19%`), non-weight = `2.48 ms` (`14.43%`), host launch tax = `1.92 ms` (`11.17%`), reclaimable gap = `4.91 ms`.

---

## 3.2 Hypothesis-Driven Kernel Screens (`N=2` AB/BA, `VmSwap = 0 kB`)

### 1. Vulkan RADV Prototypes (`P1a`, `P1b`, `P1c`)
- **`P1a` (`ggml_vk_env_bool()`):** Verified `--list-devices` shows `matrix cores: KHR_coopmat` for `GGML_VK_DISABLE_COOPMAT=0` and `matrix cores: none` for `GGML_VK_DISABLE_COOPMAT=1`. Kept.
- **`P1b` (`ALLOW_GRAPHICS_QUEUE=1` default on RADV RDNA3/4):** Improved decode mildly (`+0.65%..+2.46%` over pass-1-cold stock), but regressed `pp512` across all three models (`-1.47%` Gemma-4-26B, `-2.34%` Qwen3.8-27B, `-2.05%` Qwen3.6-35B). Reverted default to `false`.
- **`P1c` (`RDNA3_WAVE32_MODE=1..3`):** Isolated ablation without `p1b_gfxq` (`p1c_mode1_only`) proved flat on all three models (`d0: -0.03%..+0.10%`, `d4k: -0.30%..+0.35%`, `pp512: -0.72%..+0.58%`), while modes `2` and `3` regressed `pp512` (`-1.20%..-3.90%`). Reverted cleanly to `P1a`-only.

### 2. ROCm HIP Prototypes (`P2a`..`P2d` in `mmvq.cu`, `P3` in `vecdotq.cuh`)
Upstream `mmvq.cu` routed `RDNA3_5` (`gfx1151`) to `MMVQ_PARAMETERS_RDNA2` (`nwarps=1`, `rows_per_block=1` for every quant and batch size `ncols_dst=1..8`). Sweeping `MMVQ_PARAMETERS_RDNA3_5` isolated the exact hardware sweet spots:

| Prototype | Design | Key `test-backend-ops` (`MUL_MAT`) | `Qwen3.8-27B` `llama-bench` | `Qwen3.6-35B` `llama-bench` | Kept? |
|---|---|---|---|---|---|
| `P2a` | `nwarps=4` all (`n=1`); `4/2+rpb=2` (`n=2..8`) | `Q4_0 n=8 +29.5%`, `Q8_0/Q5_K/Q6_K n=1 +2.7..+5.1%`, `MUL_MAT_ID n=1 -19%..-70%` | not run | not run | Superseded |
| `P2b` | `nwarps=8` all (`n=1`); `4/2+rpb=2` (`n=2..8`) | `Q4_0 n=8 +33.2%`, `n=1 -11%..-53%`, `MUL_MAT_ID n=1 -53%..-119%` | not run | not run | Rejected |
| `P2c` | `Q8_0/Q5_K/Q6_K -> nwarps=4` unconditionally (`n=1`) + `4/2+rpb=2` (`n=2..8`) | `MUL_MAT n=4..8 +6..+29%`; `MUL_MAT_ID(Q8_0/Q6_K, n=1) -18..-29%` | `d0 +1.14%`, `d4k +1.16%` | `d0 -4.51%`, `d4k -5.53%` (MoE regression) | Superseded |
| **`P2d`** | **`!has_ids && k_blocks >= 4*iter` guard (`halve_iters`) for `nwarps=4` (`Q8_0/Q5_K/Q6_K` at `n=1`), `nwarps=4/2+rpb=2` (`n=2..8`), `nwarps=1` for MoE `has_ids`** | **`MUL_MAT n=4..8: Q4_0 +25.3/+28.6%, Q4_K +13.8/+17.4%, Q5_K +9.6/+16.3%, Q6_K +6.6/+21.8%, IQ4_XS +8.2/+25.3%`; `MUL_MAT_ID n=1` flat (`-1.1..+0.4%`)** | **`d0 +1.52%`, `d4k +0.76%`** | **`d0 +0.42%`, `d4k +0.24%`, `pp512 +1.62%`** | **YES** |
| `P3` | `__builtin_nontemporal_load` weight loads in `vecdotq.cuh` + P2d | `Q5_K m=4096 k=14336 n=1 +49.4%`; `Q4_K n=1 -29.9%`, `MUL_MAT_ID(Q4_K, n=4) -80.6%` | `d0 -0.58%`, `d4k -0.97%` | `d0 -1.51%`, `d4k -1.49%` | Reverted |

---

## 3.3 Rigorous Verification (`N=6` Counterbalanced `AB/BA` + Correctness + Parity Audit)

### Kernel Correctness Gate (`test-backend-ops test`)
- **Vulkan `P1a` (`Vulkan0`):** `MUL_MAT,RMS_NORM` PASS (`0` failures).
- **ROCm `P2d` (`ROCm0`):** `MUL_MAT,MUL_MAT_ID,RMS_NORM` **3869/3869 tests passed**, OK.

### `N=6 AB/BA` `llama-bench` Verification (Stock ROCm vs P2d ROCm, `max_vm_swap_kb = 0`)

| Model | Workload | Stock (`t/s`) | P2d (`t/s`) | Delta | Wins (`6`) / Exact `p` | 95% Student-t CI | Verdict |
|---|---|---|---|---|---|---|---|
| `Qwen3.8-27B` | `tg128_d0` | `12.098` | **`12.226`** | **`+1.06%`** | `6/6`, `p=0.0312` | `[+0.91%, +1.22%]` | **`STAT_WIN`** |
| `Qwen3.8-27B` | `pp4` | `44.133` | **`44.331`** | **`+0.45%`** | `6/6`, `p=0.0312` | `[+0.08%, +0.82%]` | **`STAT_WIN`** |
| `Qwen3.8-27B` | `pp8` | `65.122` | **`70.829`** | **`+8.76%`** | `6/6`, `p=0.0312` | `[+6.83%, +10.75%]` | **`STAT_WIN`** |
| `Qwen3.8-27B` | `pp512` | `414.081` | `413.798` | `-0.07%` | `4/6`, `p=0.9375` | `[-1.09%, +0.96%]` | `NEUTRAL_OR_UNDERPOWERED` |
| `Gemma-4-26B` | `tg128_d0` | `66.832` | `66.797` | `-0.05%` | `1/6`, `p=0.7188` | `[-0.35%, +0.24%]` | `NEUTRAL_OR_UNDERPOWERED` |
| `Gemma-4-26B` | `pp4` | `162.081` | `159.465` | `-1.61%` | `1/6`, `p=0.0625` | `[-3.33%, +0.14%]` | `NEUTRAL_OR_UNDERPOWERED` |
| `Gemma-4-26B` | `pp8` | `248.464` | `249.113` | `+0.26%` | `4/6`, `p=0.4375` | `[-0.48%, +1.01%]` | `NEUTRAL_OR_UNDERPOWERED` |
| `Gemma-4-26B` | `pp512` | `1707.414` | `1711.692` | `+0.25%` | `4/6`, `p=0.5938` | `[-0.89%, +1.41%]` | `NEUTRAL_OR_UNDERPOWERED` |
| `Qwen3.6-35B` | `tg128_d0` | `50.918` | **`51.263`** | **`+0.68%`** | `5/6`, `p=0.0625` | `[+0.00%, +1.36%]` | **`STAT_WIN`** |
| `Qwen3.6-35B` | `pp4` | `116.322` | `127.666` | `+9.75%` | `4/6`, `p=0.2500` | `[-12.88%, +36.30%]` | `DRIFT_CONTAMINATED` |
| `Qwen3.6-35B` | `pp8` | `201.720` | `201.796` | `+0.04%` | `2/6`, `p=0.9688` | `[-0.80%, +0.88%]` | `NEUTRAL_OR_UNDERPOWERED` |
| `Qwen3.6-35B` | `pp512` | `1609.253` | `1559.842` | `-3.07%` | `2/6`, `p=0.1875` | `[-8.07%, +1.93%]` | `NEUTRAL_OR_UNDERPOWERED` |

### Real E2E Speculative Decoding on ROCm `llama-server` (`Qwen3.8-27B + DFlash2 K=6`, `N=6 AB/BA`)
- **Throughput:** **`29.265 -> 31.662 t/s (+8.19%)`**, **`6/6` wins**, `p = 0.0312`, `95% CI = [+6.43%, +10.00%]`, **`STAT_WIN`**.
- **Hardware 48-bit `amd_df` DRAM Read BW:** **`141.99 -> 154.02 GB/s (+8.47%)`** (verified 1:1 scaling via 8 DF CS counters).
- **APU Socket Power & Energy (`SMU gpu_metrics_v3_0`):** `140.27 -> 140.74 W`, energy **`4.7932 -> 4.4451 J/tok (-7.26%)`**. `max_vm_swap_kb = 0 kB`.
- **Exact Greedy Parity Audit (`temperature=0.0, top_k=1, seed=42`, `n_predict=192`, `cache_reuse=0`):**
  - `DFlash2 K=6` (`stock` vs `p2d`): **`EXACT_MATCH` on 3/3 prompts (`code_refactor`, `technical_de_prose`, `structured_json`, `sha256_match = True`)**.
  - Plain `B=1` (`stock` vs `p2d`): **`EXACT_MATCH`** on `technical_de_prose` and `structured_json`; `code_refactor` diverged at `t_diff=23` on a `0.007929` logit near-tie (`FP_REDUCTION_TIE_BREAK`, rank 2 in top-5, matching the exact `DFlash2` `sha256` output `2b8e040bb153c5a1`).
