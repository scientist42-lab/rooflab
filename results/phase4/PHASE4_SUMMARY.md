# Phase 4 Report: Vulkan RADV Kernel Optimization (`rm_int_n=2` for `B=5..8` & AMD MMVQ Dispatch Policy)

- **Hardware / Driver:** AMD Ryzen AI Max+ 395 (`gfx1151`, 20 WGP / 40 CU, `2 MiB GL2`, `32 MiB MALL`, 128 GiB LPDDR5X-8000 `256 GB/s` theor.), Mesa RADV `26.2.2`, Linux `7.1.13-2-MANJARO`
- **Kept Patch (Local Commit `0ca7385` on `feat/strix-halo-bench`):** [`0003-vulkan-tune-RDNA3-4-B-5.8-rows-and-AMD-Q8_0-MUL_MAT_.patch`](patches/0003-vulkan-tune-RDNA3-4-B-5.8-rows-and-AMD-Q8_0-MUL_MAT_.patch) (`+11/-3` lines in `ggml/src/ggml-vulkan/ggml-vulkan.cpp`)
- **Verification Artifacts:** [`screen_env.json`](screen_env.json), [`screen_vk_cpp_candidates.py`](screen_vk_cpp_candidates.py), [`screen_cpp_candidates_part2.json`](screen_cpp_candidates_part2.json), [`screen_p4a_loop.json`](screen_p4a_loop.json), [`ablation_loop_vs_rm2.json`](ablation_loop_vs_rm2.json), [`phase4_ab_verified.json`](phase4_ab_verified.json)

---

## 4.1 Zero-Compile Diagnostics & Root-Cause Attribution

1. **`Qwen3.8-27B` `B=4 -> B=7` Cliff (`+11.5 ms` total in `GGML_VK_PERF_LOGGER=1`):**
   - `perf_logger_q38_pp4.txt` (`85.41 ms` warm pass) vs `perf_logger_q38_pp7.txt` (`96.92 ms` warm pass) confirmed `ggml_vk_mul_mat_vec_max_cols` returns `8` on RDNA3 (`B=5..8` stays in `mul_mat_vecq.comp` rather than falling back to `mul_mm`).
   - Disabling MMVQ (`GGML_VK_DISABLE_MMVQ=1`) regressed `Qwen3.8-27B pp7` by `-30.36%` (`93.07 -> 133.67 ms`), proving integer-dot `MMVQ` is essential, while `rm_int_n` jumping from `1` (`B=1..4`) to `4` (`B=5..8`) at `ggml-vulkan.cpp:3237` created heavy VGPR pressure (`temp[7][4] = 28` accumulators) and 4x fewer workgroups across 40 CUs.
2. **`GGML_VK_DISABLE_MMVQ=1` MoE Asymmetric Opportunity (`Qwen3.6-35B` & `Gemma-4-26B`):**
   - `GGML_VK_DISABLE_MMVQ=1` sped up `Qwen3.6-35B` across all workloads (`tg128 +2.22%`, `pp3 +3.65%`, `pp512 +1.51%`) and sped up `Gemma-4-26B tg128` (`+1.26%`), while regressing `Gemma-4-26B pp4` (`-4.07%`).
   - Root cause in `ggml-vulkan.cpp`: (a) `ggml_vk_should_use_mmvq` returned `true` unconditionally for `n > 1`, overriding AMD non-GCN's `Q8_0 -> FP16 DMMV` rule; (b) `ggml_vk_mul_mat_vec_id_q_f16` invoked `to_q8_1` + barrier sync (`quantize_y`) for single-token (`ne12 == 1`) and `Q5_K`/`Q8_0` MoE dispatches where FP16 DMMV is faster on RDNA3.5.
3. **ROCm HIP Graph Audit:**
   - Code inspection of `ggml_cuda_mul_mat_id_needs_sync` and `get_mmvq_mmid_max_batch_rdna3` (`mmvq.cu:242-258`) confirmed HIP Graphs are already active for `Gemma-4-26B` and `Qwen3.6-35B` decode (`B <= 4`). Wait-time was therefore focused cleanly on the fastest backend (`Vulkan RADV`).

---

## 4.2 Screening & Ablations (`r=3` Screens + `N=4 AB/BA` Shader Ablation)

| Candidate | Scope / Mechanism | Measured Effect (`r=3` vs Stock unless noted) | Decision |
|---|---|---|---|
| **`p4a_rm2`** | `rm_int_n = 2` (was `4`) for `i >= 4` (`B=5..8`) on `AMD_RDNA3/4` | `Qwen3.8-27B`: **`pp7 +5.32%`**, **`pp8 +6.65%`**, `tg128 +0.89%`, `pp512 +0.59%` | **KEPT** (beat `p4a_rm1`: `+4.47%` `pp7`, `+4.18%` `pp8`) |
| **`p4c_q8_amd`** | Return `false` for `GGML_TYPE_Q8_0` in `ggml_vk_should_use_mmvq` on AMD non-GCN even when `n > 1` | `Qwen3.6-35B`: `tg128 +0.68%`, `pp3 +0.60%`; `Qwen3.8-27B`: `pp7 +0.84%`, `pp512 +0.98%` | **KEPT** |
| **`p4c_mmid_rdna`** | Skip `Q8_1` `MMVQ` in `ggml_vk_mul_mat_vec_id_q_f16` on AMD non-GCN when `ne12 == 1` or `Q5_K`/`Q8_0` | Preserves `Gemma-4 pp4` (`Q4_0`) while boosting `Gemma-4 tg128` (`+1.61%` on `n1`), `Qwen3.6 tg128` (`+1.35%`) & `pp3` (`127.23 t/s` combined) | **KEPT** |
| `P4a_loop` shader | Outer `n`, inner `j` loop in `mul_mat_vecq.comp` + `mul_mat_vecq_funcs.glsl` (`2600/2600` `MUL_MAT` PASS) | Direct `N=4 AB/BA` ablation vs `rm2_only`: `Qwen3.8 pp4 -0.26%`, **`pp7 +0.09%`**, `pp8 +0.63%`, `Gemma-4 pp4 -0.30%` | **DROPPED** (99% of win came from `rm2`; zero shader bloat needed) |
| `p4b_submit` | Raise `max_nodes_per_submit=1000` & `min_split_flops=20G` on AMD non-GCN | `Qwen3.6 tg128 -5.61%`, `Gemma-4 tg128 -7.32%` (loses CPU/GPU overlap) | **REJECTED** |
| `p4c_dmmv_lg_dense` | Enable `DMMV_WG_SIZE_LARGE` (256 threads) for dense AMD matvecs | `Gemma-4 pp4 -7.37%`, `Qwen3.8 pp7 -5.85%` | **REJECTED** |
| `p4c_dmmv_lg_id` | Enable `DMMV_WG_SIZE_LARGE` for MoE `MUL_MAT_ID_VEC` | `Qwen3.6 pp3 -0.85%`, `tg128 -0.36%` | **REJECTED** |
| `p4d_mmid_thr1/2` | Lower `ggml_vk_use_mul_mat_vec_id` threshold from `8` to `2` or `1` | `Qwen3.6 pp3 -31.42%` (`thr2`) / `-30.82%` (`thr1`), `Gemma-4 pp4 -16.21%` / `-17.52%` | **REJECTED** |
| `p4d_gdn16/32` | `GATED_DELTA_NET` `lanes_per_column` `16` or `32` (was `8`) | Flat on `tg128` (`+0.02..+0.40%`), `gdn32` regressed `pp512 -5.08%` / `-4.34%` | **REJECTED** |

---

## 4.4 Final Verification (`Vulkan0` Correctness, `N=6 AB/BA`, & Greedy Parity)

### Correctness Gate (`test-backend-ops test -b Vulkan0`)
- **`MUL_MAT`:** **2600/2600 tests passed** (`0` failures)
- **`MUL_MAT_ID`:** **1180/1180 tests passed** (`0` failures)
- **Combined:** **3780/3780 passed**, `OK`

### `llama-bench` `N=6 AB/BA` Verification (Stock `/tmp/vk_stock_bin` vs Patched `build-vk`, `VmSwap = 0 kB`)

| Model | Workload | Stock (`t/s`) | Patched (`t/s`) | Delta | Wins (`6`) / Exact `p` | 95% Student-t CI | Verdict |
|---|---|---|---|---|---|---|---|
| `Qwen3.8-27B` | `tg128_d0` | `12.273` | `12.289` | `+0.13%` | `4/6`, `p=0.1875` | `[-0.07%, +0.34%]` | `NEUTRAL_OR_UNDERPOWERED` |
| `Qwen3.8-27B` | `pp4` | `47.853` | `47.882` | `+0.06%` | `3/6`, `p=0.7188` | `[-0.37%, +0.49%]` | `NEUTRAL_OR_UNDERPOWERED` |
| **`Qwen3.8-27B`** | **`pp7` (`DFlash2 K=6`)** | `74.309` | **`78.104`** | **`+5.11%`** | **`6/6`, `p=0.0312`** | **`[+4.86%, +5.35%]`** | **`STAT_WIN`** |
| **`Qwen3.8-27B`** | **`pp8`** | `82.087` | **`87.332`** | **`+6.39%`** | **`6/6`, `p=0.0312`** | **`[+5.95%, +6.83%]`** | **`STAT_WIN`** |
| `Qwen3.8-27B` | `pp512` | `443.247` | `444.902` | `+0.37%` | `5/6`, `p=0.2812` | `[-0.39%, +1.15%]` | `NEUTRAL_OR_UNDERPOWERED` |
| **`Gemma-4-26B`** | **`tg128_d0`** | `75.384` | **`76.271`** | **`+1.18%`** | **`6/6`, `p=0.0312`** | **`[+0.30%, +2.06%]`** | **`STAT_WIN`** |
| `Gemma-4-26B` | `pp4` | `183.799` | `184.343` | `+0.30%` | `4/6`, `p=0.4375` | `[-0.67%, +1.26%]` | `NEUTRAL_OR_UNDERPOWERED` |
| `Gemma-4-26B` | `pp512` | `2100.965` | `2094.375` | `-0.31%` | `2/6`, `p=0.3750` | `[-1.12%, +0.49%]` | `NEUTRAL_OR_UNDERPOWERED` |
| **`Qwen3.6-35B`** | **`tg128_d0`** | `58.361` | **`58.903`** | **`+0.93%`** | **`6/6`, `p=0.0312`** | **`[+0.76%, +1.10%]`** | **`STAT_WIN`** |
| **`Qwen3.6-35B`** | **`pp3` (`MTP K=2`)** | `125.146` | **`126.963`** | **`+1.45%`** | **`5/6`, `p=0.0625`** | **`[+0.53%, +2.38%]`** | **`STAT_WIN`** |
| `Qwen3.6-35B` | `pp512` | `1592.465` | `1582.119` | `-0.65%` | `1/6`, `p=0.0938` | `[-1.50%, +0.20%]` | `NEUTRAL_OR_UNDERPOWERED` |

### Real E2E Speculative `llama-server :18099` (`N=6 AB/BA`, 100% Symmetric `with_probs=False`, `VmSwap = 0 kB`)

Note on parity & acceptance: parity was measured separately (`temperature=0.0, top_k=1, seed=42, n_predict=128, cache_prompt=False`). Zero prompts diverged (`0` `DIVERGED`). Minor `FP_REDUCTION_TIE_BREAK` differences slightly shifted speculative acceptance on two models (`Qwen3.8` `0.4854 -> 0.4974`; `Qwen3.6` `0.8007 -> 0.8380`), contributing alongside the kernel speedups above.

| Model + Draft | Stock E2E (`t/s`) | Patched E2E (`t/s`) | Delta | Wins / `p` | 95% t-CI | Energy (`J/tok`) | Parity (3 Prompts) | Verdict |
|---|---|---|---|---|---|---|---|---|
| **`Qwen3.8-27B + DFlash2 K=6`** | `30.779` | **`32.521`** | **`+5.66%`** | `6/6`, `p=0.0312` | `[+5.35%, +5.97%]` | `4.184 -> 4.169` (`128.8 -> 135.6 W`) | `2/3 EXACT_MATCH`; `1/3 FP_REDUCTION_TIE_BREAK` (`t_diff=98`, gap `0.1093`, rank 2) | **`STAT_WIN`** |
| `Gemma-4-26B + MTP K=3` | `96.625` | `96.742` | `+0.12%` | `2/6`, `p=0.8125` | `[-0.60%, +0.85%]` | `1.104 -> 1.098` (`106.7 -> 106.2 W`) | **`3/3 EXACT_MATCH`** (`sha256_match=True`) | `NEUTRAL_OR_UNDERPOWERED` |
| **`Qwen3.6-35B + MTP K=2`** | `81.811` | **`84.773`** | **`+3.62%`** | `6/6`, `p=0.0312` | `[+3.08%, +4.17%]` | `1.238 -> 1.311` (`101.3 -> 111.1 W`) | `1/3 EXACT_MATCH`; `2/3 FP_REDUCTION_TIE_BREAK` (`t_diff=89`, gap `0.0780`; `t_diff=2`, gap `0.0786`, rank 2) | **`STAT_WIN`** |
