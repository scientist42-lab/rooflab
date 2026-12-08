# AMD Strix Halo (`gfx1151`) Deep System & LLM Inference Audit Report (Phases 0-7A)

- **System:** Bosgame M5 (`Sixunited AXB35-02` board, AMI BIOS `1.07`), **AMD Ryzen AI Max+ 395** (`Family 1Ah Model 70h A0`, `CPUID 0x00B70F00`, 16 Zen 5 cores / 32 threads, `2x 32 MiB L3`), **Radeon 8060S** (`gfx1151`, 20 WGP / 40 CU, `2900 MHz`, `2 MiB GL2`, `32 MiB MALL`), **128 GiB Unified LPDDR5X-8000** (`256-bit`, `256.0 GB/s` theor.)
- **Software Stack:** Linux `7.1.13-2-MANJARO`, ROCm `7.2.4` / HIP, Mesa RADV `26.2.2`, `amd-uncore` loaded (`amd_df`, `amd_l3`, `amd_umc_0..15`), local `llama.cpp` worktree `feat/strix-halo-bench`, local `rooflab` branch `feat/strix-halo`
- **APU Architecture Diagram:** [fig_strix_halo_apu_architecture.png](assets/figures/fig_strix_halo_apu_architecture.png) ([SVG](assets/figures/fig_strix_halo_apu_architecture.svg))
- **Quality Contract:** Strictly `0%` quality loss on unmodified base GGUF weights (`temperature=0.0, top_k=1, seed=42, --cache-reuse 0, --no-context-shift`), all verified `N=6` benchmarks ran with `VmSwap = 0 kB`.

5. **Verified Kernel Fixes (`Phase 4`, Vulkan RADV, `N=6 AB/BA`, `VmSwap=0 kB`):**
   - **Vulkan RDNA3/4 `B=5..8` Row Tuning & AMD `Q8_0`/`MUL_MAT_ID` MMVQ Dispatch ([`0003-vulkan-tune-RDNA3-4-B-5.8-rows-and-AMD-Q8_0-MUL_MAT_.patch`](results/phase4/patches/0003-vulkan-tune-RDNA3-4-B-5.8-rows-and-AMD-Q8_0-MUL_MAT_.patch)):** `+11/-3` lines in `ggml-vulkan.cpp`, `3780/3780` `Vulkan0` (`MUL_MAT` + `MUL_MAT_ID`) ops PASS:
     - `llama-bench` pure kernel speedups (`p<=0.0625`, `STAT_WIN`, `VmSwap=0 kB`): `Qwen3.8-27B` `pp7` **`+5.11%`** (`74.31 -> 78.10 t/s`) & `pp8` **`+6.39%`** (`82.09 -> 87.33 t/s`); `Gemma-4-26B` `tg128_d0` **`+1.18%`** (`75.38 -> 76.27 t/s`); `Qwen3.6-35B` `tg128_d0` **`+0.93%`** (`58.36 -> 58.90 t/s`) & `pp3` **`+1.45%`** (`125.15 -> 126.96 t/s`).
     - Real E2E speculative `llama-server :18099` (`N=6 AB/BA`, symmetric `with_probs=False`, `VmSwap=0 kB`): `Qwen3.8-27B + DFlash2 K=6` **`30.78 -> 32.52 t/s (+5.66%)`** (`p=0.0312`, `STAT_WIN`), `Qwen3.6-35B + MTP K=2` **`81.81 -> 84.77 t/s (+3.62%)`** (`p=0.0312`, `STAT_WIN`), `Gemma-4-26B + MTP K=3` **`96.62 -> 96.74 t/s (+0.12%)`** (`3/3 EXACT_MATCH` greedy parity).

6. **Verified First-Principles Fixes (`Phase 5`, `A1 + B1`, `N=6 AB/BA`, `VmSwap=0 kB`):**
   - **A1 `Gemma-4-26B` Draft Quantization (`Q8_0 -> Q4_0` incl. `--token-embedding-type q4_0`, `441 -> 241 MiB`):** `Gemma-4-26B + MTP K=3` **`96.74 -> 107.93 t/s (+11.56%)`** (`p=0.0312`, `95% CI [+11.24%, +11.88%]`, `STAT_WIN`, **`+11.70%` vs Phase 3 Stock**), energy **`1.1387 -> 1.0244 J/tok`**, **`3/3 EXACT_MATCH`** greedy parity, `gemma-4-26B-A4B-it-Q4_0-MTP.gguf` persisted alongside untouched `Q8_0-MTP.gguf`.
   - **B1 Vulkan RADV Zero-Copy `GATED_DELTA_NET_CPY` Elision ([`0004-vulkan-elide-GATED_DELTA_NET-snapshot-copy-via-direc.patch`](results/phase5/patches/0004-vulkan-elide-GATED_DELTA_NET-snapshot-copy-via-direc.patch), commit `8b55ed2`):** `43/43` `GATED_DELTA_NET` + `258/258` `CPY` ops PASS; eliminates `2.02 GiB` snapshot copy traffic per `Qwen3.8` verify step (`CPY 7,618 -> 175 us`, total verify step `109.7 -> 99.1..100.3 ms`):
     - `Qwen3.8-27B + DFlash2 K=6`: **`32.43 -> 35.12 t/s (+8.29%)`** (`p=0.0312`, `STAT_WIN`, **`+14.09%` vs Phase 3 Stock**), energy **`4.2877 -> 4.0376 J/tok`**, **`3/3 EXACT_MATCH`**.
     - `Qwen3.6-35B + MTP K=2`: **`84.86 -> 88.68 t/s (+4.50%)`** (`p=0.0312`, `STAT_WIN`, **`+8.39%` vs Phase 3 Stock**), energy **`1.3335 -> 1.3119 J/tok`**, **`3/3 EXACT_MATCH`**.
     - `llama-bench` (`K=1` + verify): `Qwen3.8` `tg128 +1.33%`, `pp7 +0.54%`, `pp8 +0.66%`; `Qwen3.6` `tg128 +2.18%`, `pp3 +1.57%`.

7. **Verified Draft LM-Head Fixes (`Phase 6`, `A2`, `N=6 AB/BA`, `VmSwap=0 kB`):**
   - **A2a Draft-Only Shadow LM Head (`LLAMA_DRAFT_LM_HEAD_TYPE=iq3_xxs`) & A2b `DFlash2` Pos-0 Skip ([`0005-spec-add-draft-only-shadow-LM-head-and-skip-DFlash2-.patch`](results/phase6/patches/0005-spec-add-draft-only-shadow-LM-head-and-skip-DFlash2-.patch), commit `c7665f8`):** Target `model.output` stays untouched; only MTP & DFlash2 draft steps use `output_draft.weight`:
     - `Qwen3.6-35B + MTP K=2` (`iq3_xxs` vs `off`): **`88.13 -> 97.11 t/s (+10.19%)`** (`p=0.0312`, `STAT_WIN`, `J/tok 1.354 -> 1.310`, **`3/3 EXACT_MATCH`**).
     - `Qwen3.6-35B + MTP K=3` (`iq3_xxs` vs `K=2 off`): **`89.45 -> 99.73 t/s (+11.49%)`** (`p=0.0312`, `95% CI [+9.99%, +13.00%]`, `STAT_WIN`, **`+21.90%` vs Phase 3 Stock**, `J/tok 1.286 -> 1.274`, **`3/3 EXACT_MATCH`**).
     - `Qwen3.8-27B + DFlash2 K=6` (`A2b + iq3_xxs` vs `off`): **`35.06 -> 35.52 t/s (+1.30%)`** (`p=0.0625`, `STAT_WIN`, **`+15.39%` vs Phase 3 Stock**, `J/tok 4.044 -> 4.024`, **`3/3 EXACT_MATCH`**).

---

## Executive Summary of Headline Findings & Verified Gains

1. **Physical LPDDR5X Hardware vs Firmware Limit:** SMBIOS Type 17 (`sudo dmidecode -t memory`) shows **8x Micron `MT62F4G32D8DV-023 WT`** (`16 GiB`, `Rank: 2`, `Speed: 8532 MT/s` / `-023` 8533-MT/s bin) running at **`Configured Memory Speed: 8000 MT/s` (`0.5 V`)**. AMD PPR `57930` (p. 35) also specifies `Family 1Ah Model 70h A0` for `8533 MT/s`. `AXB35-02` BIOS `1.07` trains at `8000 MT/s` (`256.0 GB/s` theor., `+6.67%` gap vs `8533 MT/s`) with open power limits (`STAPM=120 W, Slow PPT=140 W, Fast PPT=160 W, Tctl=98 C` via `ryzenadj --info`).
2. **Full Layer-0 Silicon & RTX-3090 Telemetry Parity:** Added native zero-sudo AMD SMU `gpu_metrics_v3_0` (`264 B`, exact `kgd_pp_interface.h` ABI) + 48-bit `amd_df` DRAM Read BW samplers ([`rooflab/amd_gpu_metrics.py`](rooflab/amd_gpu_metrics.py)) and full HIP support to [`orion_hw_probe.cu`](rooflab/csrc/orion_hw_probe.cu) (`strix_halo_v2.json`: zero `null` keys, `vram_aliased_flag=False`). Measured `GL2 (2 MiB) = 8,442 GB/s`, `MALL (32 MiB) = 653-985 GB/s` with a **`3.04x` cliff at `40 MiB` (`214.8 GB/s`)**, DRAM Read peak **`237.46 GB/s` (`92.8%` of `256 GB/s`)** via `__builtin_nontemporal_load`, and strict GPU QoS priority in the DF arbiter (`k_gpu_cpu=1.0136`, `k_cpu_gpu=0.0593`).
3. **100% Lossless Speculative Decoding (`Vulkan RADV`, `N=6 AB/BA`, `p=0.0312` `STAT_WIN`):**
   - **`Qwen3.8-27B` + `DFlash2 (K=6)`:** `12.152 -> 32.301 t/s` (**`+165.81%` / `2.658x`**), energy **`8.56 -> 3.82 J/tok (-55.4%)`**
   - **`Gemma-4-26B` + `Q8_0-MTP (K=3)`:** `73.837 -> 94.494 t/s` (**`+27.98%` / `1.280x`**), energy **`1.275 -> 1.068 J/tok (-16.2%)`**
   - **`Qwen3.6-35B` + `native MTP (K=2)`:** `57.929 -> 80.715 t/s` (**`+39.34%` / `1.393x`**), energy **`1.682 -> 1.224 J/tok (-27.2%)`**
4. **Verified Kernel Fixes (`Phase 3`, `N=6 AB/BA`, `VmSwap=0 kB`):**
   - **Vulkan `P1a` (`ggml_vk_env_bool`):** Fixed `GGML_VK_DISABLE_COOPMAT=0` truthiness bug (restoring `+23.5%` on `Gemma-4-26B` `pp512` over accidental no-coopmat).
   - **ROCm HIP `P2d` (`MMVQ_PARAMETERS_RDNA3_5` in `mmvq.cu`):** Gave `gfx1151` its own `mmvq` parameter table with `!has_ids` `halve_iters` protection (`3869/3869` ops PASS):
     - `Qwen3.8-27B + DFlash2 (K=6)` on ROCm `llama-server`: **`29.265 -> 31.662 t/s (+8.19%)`** (`p=0.0312`, `95% CI=[+6.43%, +10.00%]`, `STAT_WIN`), `amd_df` **`141.99 -> 154.02 GB/s`**, **`4.793 -> 4.445 J/tok (-7.26%)`**, **`3/3 EXACT_MATCH` greedy SHA-256 parity**.
     - `Qwen3.8-27B` `llama-bench`: `tg128_d0` **`+1.06%`** (`p=0.0312`), `pp8` **`+8.76%`** (`65.12 -> 70.83 t/s`, `p=0.0312`); `Qwen3.6-35B` `tg128_d0` **`+0.68%`** (`p=0.0625`).

5. **Verified Kernel Fixes (`Phase 4`, Vulkan RADV, `N=6 AB/BA`, `VmSwap=0 kB`):**
   - **Vulkan RDNA3/4 `B=5..8` Row Tuning & AMD `Q8_0`/`MUL_MAT_ID` MMVQ Dispatch ([`0003-vulkan-tune-RDNA3-4-B-5.8-rows-and-AMD-Q8_0-MUL_MAT_.patch`](results/phase4/patches/0003-vulkan-tune-RDNA3-4-B-5.8-rows-and-AMD-Q8_0-MUL_MAT_.patch)):** `+11/-3` lines in `ggml-vulkan.cpp`, `3780/3780` `Vulkan0` (`MUL_MAT` + `MUL_MAT_ID`) ops PASS:
     - `llama-bench` pure kernel speedups (`p<=0.0625`, `STAT_WIN`, `VmSwap=0 kB`): `Qwen3.8-27B` `pp7` **`+5.11%`** (`74.31 -> 78.10 t/s`) & `pp8` **`+6.39%`** (`82.09 -> 87.33 t/s`); `Gemma-4-26B` `tg128_d0` **`+1.18%`** (`75.38 -> 76.27 t/s`); `Qwen3.6-35B` `tg128_d0` **`+0.93%`** (`58.36 -> 58.90 t/s`) & `pp3` **`+1.45%`** (`125.15 -> 126.96 t/s`).
     - Real E2E speculative `llama-server :18099` (`N=6 AB/BA`, symmetric `with_probs=False`, `VmSwap=0 kB`): `Qwen3.8-27B + DFlash2 K=6` **`30.78 -> 32.52 t/s (+5.66%)`** (`p=0.0312`, `STAT_WIN`), `Qwen3.6-35B + MTP K=2` **`81.81 -> 84.77 t/s (+3.62%)`** (`p=0.0312`, `STAT_WIN`), `Gemma-4-26B + MTP K=3` **`96.62 -> 96.74 t/s (+0.12%)`** (`3/3 EXACT_MATCH` greedy parity).

6. **Verified First-Principles Fixes (`Phase 5`, `A1 + B1`, `N=6 AB/BA`, `VmSwap=0 kB`):**
   - **A1 `Gemma-4-26B` Draft Quantization (`Q8_0 -> Q4_0` incl. `--token-embedding-type q4_0`, `441 -> 241 MiB`):** `Gemma-4-26B + MTP K=3` **`96.74 -> 107.93 t/s (+11.56%)`** (`p=0.0312`, `95% CI [+11.24%, +11.88%]`, `STAT_WIN`, **`+11.70%` vs Phase 3 Stock**), energy **`1.1387 -> 1.0244 J/tok`**, **`3/3 EXACT_MATCH`** greedy parity, `gemma-4-26B-A4B-it-Q4_0-MTP.gguf` persisted alongside untouched `Q8_0-MTP.gguf`.
   - **B1 Vulkan RADV Zero-Copy `GATED_DELTA_NET_CPY` Elision ([`0004-vulkan-elide-GATED_DELTA_NET-snapshot-copy-via-direc.patch`](results/phase5/patches/0004-vulkan-elide-GATED_DELTA_NET-snapshot-copy-via-direc.patch), commit `8b55ed2`):** `43/43` `GATED_DELTA_NET` + `258/258` `CPY` ops PASS; eliminates `2.02 GiB` snapshot copy traffic per `Qwen3.8` verify step (`CPY 7,618 -> 175 us`, total verify step `109.7 -> 99.1..100.3 ms`):
     - `Qwen3.8-27B + DFlash2 K=6`: **`32.43 -> 35.12 t/s (+8.29%)`** (`p=0.0312`, `STAT_WIN`, **`+14.09%` vs Phase 3 Stock**), energy **`4.2877 -> 4.0376 J/tok`**, **`3/3 EXACT_MATCH`**.
     - `Qwen3.6-35B + MTP K=2`: **`84.86 -> 88.68 t/s (+4.50%)`** (`p=0.0312`, `STAT_WIN`, **`+8.39%` vs Phase 3 Stock**), energy **`1.3335 -> 1.3119 J/tok`**, **`3/3 EXACT_MATCH`**.
     - `llama-bench` (`K=1` + verify): `Qwen3.8` `tg128 +1.33%`, `pp7 +0.54%`, `pp8 +0.66%`; `Qwen3.6` `tg128 +2.18%`, `pp3 +1.57%`.

7. **Verified Draft LM-Head Fixes (`Phase 6`, `A2`, `N=6 AB/BA`, `VmSwap=0 kB`):**
   - **A2a Draft-Only Shadow LM Head (`LLAMA_DRAFT_LM_HEAD_TYPE=iq3_xxs`) & A2b `DFlash2` Pos-0 Skip ([`0005-spec-add-draft-only-shadow-LM-head-and-skip-DFlash2-.patch`](results/phase6/patches/0005-spec-add-draft-only-shadow-LM-head-and-skip-DFlash2-.patch), commit `c7665f8`):** Target `model.output` stays untouched; only MTP & DFlash2 draft steps use `output_draft.weight`:
     - `Qwen3.6-35B + MTP K=2` (`iq3_xxs` vs `off`): **`88.13 -> 97.11 t/s (+10.19%)`** (`p=0.0312`, `STAT_WIN`, `J/tok 1.354 -> 1.310`, **`3/3 EXACT_MATCH`**).
     - `Qwen3.6-35B + MTP K=3` (`iq3_xxs` vs `K=2 off`): **`89.45 -> 99.73 t/s (+11.49%)`** (`p=0.0312`, `95% CI [+9.99%, +13.00%]`, `STAT_WIN`, **`+21.90%` vs Phase 3 Stock**, `J/tok 1.286 -> 1.274`, **`3/3 EXACT_MATCH`**).
     - `Qwen3.8-27B + DFlash2 K=6` (`A2b + iq3_xxs` vs `off`): **`35.06 -> 35.52 t/s (+1.30%)`** (`p=0.0625`, `STAT_WIN`, **`+15.39%` vs Phase 3 Stock**, `J/tok 4.044 -> 4.024`, **`3/3 EXACT_MATCH`**).

---

## Phase 0 & 1: Platform Telemetry, Curve Optimizer & Layer-0 Silicon Profile

- **Saved Profiles:** [`profiles/strix_halo_v2.json`](profiles/strix_halo_v2.json), [`results/phase1/strix_halo_gpu_atlas.json`](results/phase1/strix_halo_gpu_atlas.json)
- **Full System Telemetry & PMU Reference:** [`STRIX_HALO_SYSTEM_TELEMETRY.md`](results/phase1/STRIX_HALO_SYSTEM_TELEMETRY.md), [`STRIX_HALO_PMU_TABLE.md`](results/phase1/STRIX_HALO_PMU_TABLE.md)

Key measured physical characteristics on `gfx1151`:
- **Memory & Cache Ladder (`Probe 5` + `Atlas`):** `L0/L1 = 2,061.79 GB/s`, `GL2 (2 MiB) = 8,441.63 GB/s` (`1 MiB`), `MALL (32 MiB) = 653.5-985 GB/s` (`3.04x` drop at `40 MiB -> 214.8 GB/s`), off-chip DRAM STREAM = `225.05 GB/s` (`Probe 5`) / `237.46 GB/s` (streaming `__builtin_nontemporal_load`).
- **Coherent UMA & Synchronization:** `H2D=69.9 GB/s`, `D2H=70.2 GB/s`, `clock_align RTT min = 460 ns` (`230 ns` bound), `__threadfence_system() = 0.368 us` (`+4 ns` vs device fence `0.363 us`), `20-WGP atomic_grid_barrier = 2.805 us`.
- **16-Core Curve Optimizer & Thermals:** 14/16 Zen 5 cores hold `eff/SMU >= 0.996` (CCD0 `5073-5139 MHz`, `13.17-13.32 GF/s`; CCD1 `5035-5052 MHz`, `4.82-5.37 W`); only Core 14 (`4938.6` vs `5010 MHz`, `-3.3%` throughput) mildly droops. GPU STREAM (`230 GB/s`) uses `80.8 W` socket (`24.8 W` GFX + `11.5 W` cores + `~44 W` SoC/DF/PHYs), steady `2900 MHz` over a 30s soak with zero thermal or PPT throttling.
- **Uncore PMUs:** `amd_df` (16 CS channels, 48-bit beat counters) matches HIP STREAM within `0.4%` (`237.75` vs `236.89 GB/s`, channel CV `0.0043`). `amd_l3` reports `141.18 ns` (CCD0) and `148.95 ns` (CCD1) sampled DRAM latency. `amd_umc_0..15` client counters are firmware-gated to `0`.

---

## Phase 2: `B=1..8` Verify Curves, Lossless Speculative Decoding & Server Tax

Full details in [`PHASE2_SUMMARY.md`](results/phase2/PHASE2_SUMMARY.md):
- **Monotone `B=1..8` Curves (`Vulkan RADV` `d=4096`):** Dense `Qwen3.8-27B` incurs only `+2.8%` step time at `B=4` (`85.99 -> 88.35 ms`, `S_max = 3.89x`) and `+22.5%` at `B=8` (`S_max = 6.53x`), explaining why `DFlash2 K=6` delivers `2.658x`. Sparse MoEs (`Gemma-4-26B` 128E/8A, `Qwen3.6-35B` 256E/8A) scale smoothly with expert union (`B=4` ratio `1.67x` and `1.39x`), favoring tight `K=2..3` MTP drafting.
- **Parity Proof (`temperature=0.0, top_k=1`):** Across all audited prompt/KV combinations (`6/6`), greedy divergence from Plain `B=1` occurred strictly at floating-point near-ties (logit gap `0.054..0.199 nats`), with `0` speculative rejection bugs.
- **HTTP Server Concurrency (`bench-api` on `:18099`):** `c=1` server overhead vs `llama-bench` is `-0.82%` to `-2.32%`, while `c=4` continuous batching reaches `37.44 t/s` (`3.165x` aggregate on `Qwen3.8-27B`), `154.24 t/s` (`2.210x` on `Gemma-4-26B`), and `113.53 t/s` (`2.111x` on `Qwen3.6-35B`).

---

## Phase 3: Kernel Patches, `N=6 AB/BA` Verification & Takeaways

Full details in [`PHASE3_SUMMARY.md`](results/phase3/PHASE3_SUMMARY.md):
- **Kept Patches:** [`0001-vulkan-env-bool-parsing.patch`](results/phase3/patches/0001-vulkan-env-bool-parsing.patch) (`Vulkan P1a` env truthiness) and [`0002-hip-mmvq-rdna3_5-parameters.patch`](results/phase3/patches/0002-hip-mmvq-rdna3_5-parameters.patch) (`ROCm HIP P2d MMVQ_PARAMETERS_RDNA3_5` with `!has_ids` `halve_iters` guard).
- **Empirically Rejected & Reverted Hypotheses:** Vulkan `ALLOW_GRAPHICS_QUEUE=1` default (hurt `pp512` `-1.5..-2.3%`), Vulkan `RDNA3_WAVE32_MODE` (flat/negative on `pp512`), ROCm unconditional `nwarps=4/8` on MoE (`MUL_MAT_ID n=1` `-19%..-119%`, `Qwen3.6-35B` `-4.5%`), and global nontemporal weight loads (`Q5_K n=1` jumped `+49.4%`, but `Q4_K` and MoE lost `-1.5%.. -80.6%` overall).
- **Production Deployment Recommendation for Strix Halo:**
  1. Use **`Vulkan RADV`** (with `P1a` / unset `GGML_VK_DISABLE_COOPMAT`, `-fa on -ctk q8_0 -ctv q8_0 --no-mmap`) + speculative decoding (`DFlash2 K=6` for `Qwen3.8-27B` `32.3 t/s`, `MTP K=3` for `Gemma-4-26B` `94.5 t/s`, `native MTP K=2` for `Qwen3.6-35B` `80.7 t/s`) for maximum single-stream E2E speed.
  2. When running **ROCm HIP**, apply **`0002-hip-mmvq-rdna3_5-parameters.patch`** (`P2d`) for `+8.19%` (`p=0.0312`) on `Qwen3.8-27B + DFlash2`, `+8.76%` (`p=0.0312`) on `pp8`, and `+1.06%` / `+0.68%` on `B=1` decode with `0` MoE regressions and `3869/3869` ops passing.

---

## Phase 4: Vulkan RADV `B=5..8` Cliff Fix & AMD MMVQ Dispatch Policy

Full details in [`PHASE4_SUMMARY.md`](results/phase4/PHASE4_SUMMARY.md) and [`phase4_ab_verified.json`](results/phase4/phase4_ab_verified.json):
- **Kept Patch (`0ca7385` on `feat/strix-halo-bench`):** [`0003-vulkan-tune-RDNA3-4-B-5.8-rows-and-AMD-Q8_0-MUL_MAT_.patch`](results/phase4/patches/0003-vulkan-tune-RDNA3-4-B-5.8-rows-and-AMD-Q8_0-MUL_MAT_.patch) (`+11/-3` lines in `ggml/src/ggml-vulkan/ggml-vulkan.cpp`):
  1. Lower `rm_int_n` from `4` to `2` for `B=5..8` (`i >= 4`) on `AMD_RDNA3/4`, relieving VGPR occupancy on `DFlash2 K=6` (`B=7` verify).
  2. Disable `Q8_0` `Q8_1`-MMVQ on AMD non-GCN even for `n > 1` (`ggml_vk_should_use_mmvq`), avoiding batched `Q8_0` quantize/sync overhead.
  3. Skip `Q8_1`-MMVQ in `ggml_vk_mul_mat_vec_id_q_f16` on AMD non-GCN for `ne12 == 1` single-token MoE dispatches and `Q5_K`/`Q8_0` MoE experts while keeping `Q4_0` MMVQ enabled for batched `Gemma-4-26B` `pp4`.
- **Empirically Rejected & Dropped Prototypes:**
  - `P4a_loop` (`mul_mat_vecq.comp` / `mul_mat_vecq_funcs.glsl` loop inversion): passed `2600/2600` `MUL_MAT` ops, but `N=4 AB/BA` ablation vs `p4a_rm2` alone proved neutral (`+0.09%` `Qwen3.8 pp7`, `-0.30%` `Gemma-4 pp4`), so shader changes were dropped cleanly.
  - `p4b_submit` (`20G` no-split on AMD non-GCN): regressed `Qwen3.6` `-5.61%` and `Gemma-4` `-7.32%`.
  - `p4c_dmmv_lg_dense/id`: regressed `Gemma-4 pp4` (`-7.37%`) and `Qwen3.8 pp7` (`-5.85%`).
  - `p4d_mmid_thr1/2`: regressed `Qwen3.6 pp3` (`-30.8..-31.4%`) and `Gemma-4 pp4` (`-16.2..-17.5%`).
  - `p4d_gdn16/32`: flat on `tg128`, regressed `pp512` (`-4.3..-5.1%`).

---

## Phase 5: First-Principles Conservation Audit & Bottleneck Elimination (`A1 + B1`)

Full details in [`PHASE5_SUMMARY.md`](results/phase5/PHASE5_SUMMARY.md), [`a1_gemma4_mtp_ab.json`](results/phase5/a1_gemma4_mtp_ab.json), and [`b1_gdn_zero_copy_ab.json`](results/phase5/b1_gdn_zero_copy_ab.json):
- **A1 (`Gemma-4-26B` `Q4_0` Draft):** `--allow-requantize --token-embedding-type q4_0 Q4_0` cut draft footprint `441 -> 241 MiB`, delivering `96.743 -> 107.928 t/s (+11.56%, p=0.0312)` at `3/3 EXACT_MATCH` greedy parity (`K=4/5` rejected: acceptance fell from `61.81%` to `47.15%/44.77%`).
- **B1 (`GATED_DELTA_NET_CPY` Zero-Copy Elision, `8b55ed2`):** Non-consecutive forward-window elision (`<= +24` nodes, hazard-verified) writes GDN recurrent state/snapshots directly into `ssm_states_all` via binding 7 (`StateDstBuf`), cutting `Qwen3.8 + DFlash2 K=6` verify time `109.7 -> 99.1..100.3 ms`, boosting E2E `Qwen3.8-27B + DFlash2 K=6` **`+8.29%` (`32.428 -> 35.115 t/s`)** and `Qwen3.6-35B + MTP K=2` **`+4.50%` (`84.857 -> 88.675 t/s`)**, with `3/3 EXACT_MATCH` greedy parity and `+1.33%/+2.18%` `tg128` speedups.

---

## Phase 6: A2 Draft-Only Shadow LM Head (`output_draft`) & `DFlash2` Anchor Skip

Full details in [`PHASE6_SUMMARY.md`](results/phase6/PHASE6_SUMMARY.md) and [`a2_draft_lm_head_ab.json`](results/phase6/a2_draft_lm_head_ab.json):
- **A2a (`LLAMA_DRAFT_LM_HEAD_TYPE=iq3_xxs`, commit `c7665f8`):** Requantizes `model.output` on load into a separate `output_draft.weight` tensor used exclusively by MTP (`qwen35.cpp`, `qwen35moe.cpp`) and DFlash (`dflash.cpp`), leaving target `model.output` (`Q8_0` / `Q6_K`) completely untouched (`-63.3%` draft LM-head time on `Qwen3.6-35B`: `2,320 -> 850..855 us`, unlocking `K=3` for **`99.73 t/s` (`+11.49%` vs Phase 5, `+21.90%` vs Phase 3 Stock)** at `3/3 EXACT_MATCH`).
- **A2b (`DFlash2` Anchor Pos-0 Skip, commit `c7665f8`):** Drops unused block pos `0` before `build_logits` and `dflash2` selector (`n=7 -> n=6`), trimming `Qwen3.8-27B + DFlash2 K=6` draft step `12.24 -> 9.90..9.92 ms` alongside `iq3_xxs` (**`+1.30%`, `35.06 -> 35.52 t/s`**, `p=0.0625`, `STAT_WIN`, **`+15.39%` vs Phase 3 Stock**, **`3/3 EXACT_MATCH`**).

---

## Phase 7A: Calibrated `d2t` Draft-Vocab Sidecars, Gemma-4 Draft Shadow Head & PR1/PR2

Full details in [`PHASE7A_SUMMARY.md`](results/phase7/PHASE7A_SUMMARY.md) and [`phase7a_d2t_ab.json`](results/phase7/phase7a_d2t_ab.json) ([`0006-spec-add-d2t-draft-vocab-sidecar-and-pr1-pr2.patch`](results/phase7/patches/0006-spec-add-d2t-draft-vocab-sidecar-and-pr1-pr2.patch), commit `56053f4`):
- **`Qwen3.6-35B + MTP K=3` (`cal 40K d2t + iq3_xxs` MALL-cached vs Phase 6 `K=3 iq3_xxs`):** **`98.58 -> 104.36 t/s (+5.86%, p=0.0312, 95% CI [+4.90%, +6.83%], STAT_WIN)`**, **`+27.56%` cumulative vs Phase 3 Stock**, energy **`1.2766 -> 1.1534 J/tok (-9.65%)`**, `70.68%` accept rate (`2/3 EXACT_MATCH`, `1/3 FP_REDUCTION_TIE_BREAK gap=0.0095`, `VmSwap=0 kB`). Profiler confirms draft LM-head (`32K iq3_xxs`) at `117-122 us` (`1,151 GFLOPS/s`) + `FILL/SET_ROWS` at `~12 us` while target `Q8_0` LM-head stays untouched (`2,612-2,629 us`).
- **`Gemma-4-26B + Q4_0-MTP K=3` (`LLAMA_DRAFT_LM_HEAD_TYPE=iq3_xxs` in `gemma4-assistant` vs Phase 6 `off`):** **`106.43 -> 108.95 t/s (+2.37%, p=0.0312, 95% CI [+1.97%, +2.77%], STAT_WIN)`**, **`+12.76%` cumulative vs Phase 3 Stock**, `61.19%` accept rate (`1.0868 -> 1.1750 J/tok`, `2/3 FP_TIE`, `1/3` Top-5 rank-3 near-tie at `t=36 gap=0.144`).
- **Honest Rejections:** Naive `--vocab-prior` collapsed Gemma-4 (`67.14% -> 15.55%-25.47%`), and `Qwen3.8-27B + DFlash2 K=6` `d2t` stayed neutral (`65K iq3_xxs +0.69%` in screen, not promoted).

---

## Phase 7B: Lookup-Augmented Block Drafting (LABD) with Strix-Halo Span Defaults

Full details in [`PHASE7B_SUMMARY.md`](results/phase7/PHASE7B_SUMMARY.md) and [`phase7b_labd_ab.json`](results/phase7/phase7b_labd_ab.json) ([`0007-spec-add-labd-lookup-fusion.patch`](results/phase7/patches/0007-spec-add-labd-lookup-fusion.patch), commit `151c833`):
- **Code-Edit / Refactor (`N=6 AB/BA`, `n_predict=192`, `VmSwap=0 kB`):**
  - **`Gemma-4-26B + Q4_0-MTP K=3` (`iq3_xxs`):** **`140.29 -> 196.16 t/s (+39.83%, wins 6/6, p=0.0312, 95% CI [+39.27%, +40.39%], STAT_WIN)`**, energy **`0.8629 -> 0.6340 J/tok (-26.5%)`**, `GGML_VK_DISABLE_MMVQ=1` parity **`1/3 EXACT_MATCH, 2/3 FP_REDUCTION_TIE_BREAK (gap=0.1269, 0.1453, rank=2)`** (confirming default `de_spec_edit` `0.7335` diff came strictly from Vulkan `Q8_1 MMVQ -> FP16 CoopMat` at `B=16`).
  - **`Qwen3.6-35B + MTP K=3` (`cal 40K d2t + iq3_xxs`):** **`123.52 -> 132.54 t/s (+7.30%, wins 6/6, p=0.0312, 95% CI [+6.67%, +7.93%], STAT_WIN)`**, energy **`0.9695 -> 0.9065 J/tok (-6.5%)`**, **`3/3 EXACT_MATCH`**.
  - **`Qwen3.8-27B + DFlash2 K=6` (`iq3_xxs`):** **`54.25 -> 55.99 t/s (+3.22%, wins 6/6, p=0.0312, 95% CI [+3.04%, +3.39%], STAT_WIN)`**, energy **`2.6094 -> 2.5215 J/tok (-3.4%)`**, **`3/3 EXACT_MATCH`**.
- **Standard Cold Suite (`N=6 AB/BA`, `n_predict=128`, Zero-Regression Guard):** With `!prev_missed && st.last_drafted_k > 0` chain-entry hysteresis and Strix-Halo span defaults (`nmin=16, nmax=32, nstrong=16, nmin_tail=12, long_min=16, chain_minmatch=20, k_long=15`), all three models hold **`3/3 EXACT_MATCH`** and neutral Cold speed (`Gemma-4` `110.61 -> 110.39 t/s -0.20% p=0.2812`, `Qwen3.6` `103.24 -> 103.47 t/s +0.23% p=0.5312`, `Qwen3.8` `36.08 -> 36.06 t/s -0.05% p=0.4688`, `VmSwap=0 kB`).
- **Honest Ablation Pruning:** `bundle_f_02` host-gap overlap proved neutral/slightly negative on single-stream Vulkan (`-0.35%` Gemma-4, `-0.42%` Qwen3.6, `+0.66%` Qwen3.8) and was cleanly reverted rather than shipped.
