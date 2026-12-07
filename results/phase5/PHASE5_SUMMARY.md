# Phase 5 Report: First-Principles Conservation Audit & Bottleneck Elimination (A1 + B1)

- **Hardware / Driver:** AMD Ryzen AI Max+ 395 (`gfx1151`, 20 WGP / 40 CU, `2 MiB GL2`, `32 MiB MALL`, 128 GiB LPDDR5X-8000 `256 GB/s` theor.), Mesa RADV `26.2.2`, Linux `7.1.13-2-MANJARO`
- **B1 Kept Patch (Local Commit `8b55ed2` on `feat/strix-halo-bench`):** [`0004-vulkan-elide-GATED_DELTA_NET-snapshot-copy-via-direc.patch`](patches/0004-vulkan-elide-GATED_DELTA_NET-snapshot-copy-via-direc.patch) (`+226/-11` lines across `ggml-vulkan-push-constants.h`, `ggml-vulkan-types.h`, `ggml-vulkan.cpp`, `gated_delta_net.comp`)
- **A1 Kept Quantized Draft:** `<models_dir>/coder-candidates/gemma4-26b-a4b-qat/MTP/gemma-4-26B-A4B-it-Q4_0-MTP.gguf` (`241M` / `251,937,728 B`, original `Q8_0-MTP.gguf` `441M` / `461,784,000 B` preserved untouched)
- **Raw Verification Artifacts:** [`screen_a1_gemma4_mtp.json`](screen_a1_gemma4_mtp.json), [`a1_gemma4_mtp_ab.json`](a1_gemma4_mtp_ab.json), [`b1_gdn_zero_copy_ab.json`](b1_gdn_zero_copy_ab.json)

---

## 5.1 First-Principles Decomposition (`GGML_VK_PERF_LOGGER=1` on Real Speculative Cycles)

Instead of tuning individual matmul dispatches (`+1%..+5.7%`), full target+draft speculative cycle profiling isolated three self-inflicted DRAM-traffic taxes totaling `~26%` of speculative E2E runtime:

1. **A1 (`Gemma-4-26B + MTP K=3`, `25.9%` in Draft):** The `441 MiB Q8_0-MTP` draft consumed `6.51 ms` GPU (`7.59 ms` wall) per cycle across 3 sequential draft steps, dominated by `3.58 ms` reading its tied `272 MiB Q8_0` `token_embd.weight` LM-head (`262144 x 1024`). Because rejection sampling verifies strictly against unmodified `Q4_K_XL` target weights, quantizing the draft to `Q4_0` (explicitly passing `--token-embedding-type q4_0`, since default `llama-quantize` retains `q6_K`) preserves exact greedy output parity.
2. **B1 (`Qwen3.8-27B + DFlash2 K=6` & `Qwen3.6-35B + MTP K=2`, `2.02 GiB` Snapshot Traffic):** With `48` GDN layers (`H_v=48, S_v=128, F32 = 3.0 MiB/layer/slot`), `n_written = 7` slots equals `1.008 GiB` per verify step. `ggml_gated_delta_net` wrote all snapshots into a temporary `gdn_out` buffer tail and `delta-net-base.cpp:149` immediately copied `1.008 GiB` via `GGML_OP_CPY` into `ssm_states_all` (`2.02 GiB` DRAM R+W + `32 MiB MALL` cache eviction). Notice in Vulkan `cgraph`, `z-0 MUL_MAT` and `VIEW` nodes sit between `GATED_DELTA_NET` (`+0`) and `CPY` (`+5`), so `ggml_vk_find_elidable_gdn_cpy` matches non-consecutively up to `+24` nodes, proves zero intermediate/external hazards and exact read-before-write safety on `src[5]` (`s`), binds `dst_view` directly as binding `7` (`StateDstBuf`) in `gated_delta_net.comp`, and elides the redundant `CPY` (`elided_nodes[cpy_idx] = 1`).
3. **A2 (Identified Next Target, Not Yet Modified):** Draft LM-head tax on `Qwen3.6-35B` native MTP (`83.7%` of draft = `4.64 ms / cycle` in `540 MiB Q8_0` LM-head) and `Qwen3.8-27B + DFlash2` (`5.67 ms` in `1.04 GiB Q6_K` shared LM-head across `n=7`).

---

## 5.2 A1 Screening (`Gemma-4-26B` Draft Quantization & `K` Sweep)

| Candidate | `K` | Speed (`t/s`) | Delta vs `Q8_0 K=3` | Accept Rate (`acc/gen`) | Greedy Parity | Decision |
|---|---:|---:|---:|---:|---|---|
| `q8_0_k3_base` (`441M`) | `3` | `96.78` | `+0.00%` | `61.10%` (`245/401`) | `3/3` | Baseline |
| **`q4_0_all_k3` (`241M`)** | **`3`** | **`108.18`** | **`+11.78%`** | **`61.81%` (`246/398`)** | **`3/3`** | **WINNER (Promoted to `N=6`)** |
| `q4_k_m_q40embd_k3` (`245M`) | `3` | `107.95` | `+11.55%` | `61.75%` (`247/400`) | `1/3` | Rejected (`q4_0` cleaner) |
| `q4_k_m_q4kembd_k3` (`245M`) | `3` | `100.29` | `+3.63%` | `55.50%` (`237/427`) | `0/3` | Rejected (`Q4_K` slower MMVQ) |
| `q4_0_all_k4` / `k5` (`241M`) | `4`/`5` | `94.51` / `94.14` | `-2.35%` / `-2.73%` | `47.15%` / `44.77%` | `0/3` / `1/3` | Rejected (4th MTP head untrained) |

---

## 5.3 B1 Vulkan Kernel Correctness & Profiler Impact

- **`test-backend-ops test -b Vulkan0 -o GATED_DELTA_NET`:** **43/43 PASS** (`0` failures)
- **`test-backend-ops test -b Vulkan0 -o CPY`:** **258/258 PASS** (`0` failures)
- **`GGML_VK_PERF_LOGGER=1` (`Qwen3.8-27B + DFlash2 K=6` verify graph, warm `n=7`):**
  - `GATED_DELTA_NET_CPY` triggered on **48/48** GDN layers (`48 x 37.009 us = 1,776.47 us` vs `48 x 43.074 us = 2,067.59 us`).
  - `CPY` dropped from `96 x 79.35 us = 7,617.67 us` to `48 x 3.641 us = 174.785 us` (**`-97.7%`**, only tiny `conv_state` copies remain).
  - Total verify-graph GPU time dropped from **`109,710 us` -> `99,097..100,252 us`** (**`-9.5` to `-10.6 ms` per step**).

---

## 5.4 Verified `N=6 AB/BA` Results (`with_probs=False` Symmetric, `VmSwap = 0 kB`)

### Speculative E2E `llama-server :18099`

| Optimization | Model + Draft | Phase 4 (`t/s`) | Phase 5 (`t/s`) | Phase 5 Delta | Cumul. vs Phase 3 Stock | Wins / `p` / 95% t-CI | Energy (`J/tok`) | Parity (3 Prompts) | Verdict |
|---|---|---:|---:|---:|---:|---|---|---|---|
| **A1** (`Q4_0` Draft) | **`Gemma-4-26B + MTP K=3`** | `96.743` | **`107.928`** | **`+11.56%`** | **`+11.70%`** (`96.625`) | `6/6`, `p=0.0312`, `[+11.24%, +11.88%]` | `1.1387 -> 1.0244` | **`3/3 EXACT_MATCH`** | **`STAT_WIN`** |
| **B1** (`GDN Zero-Copy`) | **`Qwen3.8-27B + DFlash2 K=6`** | `32.428` | **`35.115`** | **`+8.29%`** | **`+14.09%`** (`30.779`) | `6/6`, `p=0.0312`, `[+7.90%, +8.68%]` | `4.2877 -> 4.0376` | **`3/3 EXACT_MATCH`** | **`STAT_WIN`** |
| **B1** (`GDN Zero-Copy`) | **`Qwen3.6-35B + MTP K=2`** | `84.857` | **`88.675`** | **`+4.50%`** | **`+8.39%`** (`81.811`) | `6/6`, `p=0.0312`, `[+3.83%, +5.17%]` | `1.3335 -> 1.3119` | **`3/3 EXACT_MATCH`** | **`STAT_WIN`** |

### `llama-bench` Regression & `K=1` Check (Phase 4 `/tmp/vk_p4_bin` vs Phase 5 B1 `build-vk`, `r=5`)

| Model | Workload | Phase 4 (`t/s`) | Phase 5 B1 (`t/s`) | Delta |
|---|---|---:|---:|---:|
| `Qwen3.8-27B` | `tg128_d0` | `12.29` | **`12.46`** | **`+1.33%`** |
| `Qwen3.8-27B` | `pp7` | `78.64` | **`79.07`** | **`+0.54%`** |
| `Qwen3.8-27B` | `pp8` | `87.04` | **`87.62`** | **`+0.66%`** |
| `Qwen3.6-35B` | `tg128_d0` | `58.91` | **`60.19`** | **`+2.18%`** |
| `Qwen3.6-35B` | `pp3` | `128.23` | **`130.24`** | **`+1.57%`** |
