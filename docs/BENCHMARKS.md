# Verified Benchmarks & Multi-Architecture Evidence

All RTX 3090 cumulative numbers below are counterbalanced `AB/BA` (`p_perm <= 0.03125`, `VmSwap = 0 kB`, `0` NaNs, `0` register spills across `sm_80/86/89/90/120`, `0%` quality loss) from the `v0.6.0` cumulative kernel stack shipped in `v0.6.2` (`patches/ 00..26`, `43` landed patches, honest negative proofs `19A` & `21` cleanly reverted).

![4-GPU Transfer: RTX 5090, 4090, 3090, L4](../assets/figures/02_multi_gpu_4cards_v062.png)

![GPU Energy Cut & Long-Context Scaling](../assets/figures/03_energy_and_long_context_v062.png)

---

## RTX 3090 (`sm_86`) 15-Suite Cumulative Matrix & 4-GPU Summary

| Model & Provenance | Quant / Mode | Stock `t/s` | `rooflab` `t/s` | Speedup | Energy (`J/tok`) | `% STREAM` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`LFM2.5-24B-A2B`** (`OFFICIAL`) | `Q4_0` Plain `B=1` | `274.96` | **`391.69`** | **`1.425x`** | `-34.8%` (`0.937 -> 0.611`) | `65.0%` |
| **`Gemma-4-E2B-IT`** (`OFFICIAL`) | `UD-Q4_K_XL` Plain `B=1` | `228.41` | **`398.07`** | **`1.743x`** | `-42.9%` (`1.135 -> 0.649`) | `57.8%` |
| **`empero-ai/Qwen3.8-35B-A3B-Distill`** (`COMMUNITY DISTILL`) | `IQ3_M` Plain / `MTP K=3` `d2t` | `151.67` / `161.27` | **`286.12`** / **`335.68`** | **`1.886x`** / **`2.082x`** | `-50.9%` / `-56.4%` | `55.0%` |
| **`Gemma-4-26B-A4B-IT`** (`OFFICIAL`) | `UD-Q4_K_XL` Plain / `MTP K=6` | `158.57` / `150.89` | **`279.26`** / **`384.19`** | **`1.761x`** / **`2.546x`** | `-46.0%` / `-61.9%` | `69.2%` |
| **`empero-ai/Qwen3.8-4B-Distill`** (`COMMUNITY DISTILL`) | `Q4_K_M` Plain `B=1` | `171.08` | **`239.04`** | **`1.397x`** | `-30.9%` | `75.0%` |
| **`Gemma-4-E4B-IT`** (`OFFICIAL`) | `UD-Q4_K_XL` Plain `B=1` | `151.26` | **`231.54`** | **`1.531x`** | `-36.3%` | `68.5%` |
| **`Qwen/Qwen3.6-35B-A3B`** (`OFFICIAL`) | `UD-IQ4_XS` Plain / `DFlash2` | `142.50` / `168.30` | **`219.75`** / **`273.42`** | **`1.542x`** / **`1.625x`** | `-36.8%` / `-41.1%` | `61.9%` |
| **`Inkling-2-Mini-48L`** (`OFFICIAL`) | `UD-IQ4_XS` Plain `B=1` | `60.09` | **`133.56`** | **`2.223x`** | `-54.5%` (`4.422 -> 2.011`) | `56.9%` |
| **`Qwen/Qwen3.8-27B`** (`OFFICIAL`) | `UD-Q4_K_XL` Plain / `MTP K=6` `d2t` | `41.35` / `73.81` | **`46.31`** / **`100.50`** | **`1.120x`** / **`1.362x`** | `-11.1%` / `-26.7%` | `88.2%` |
| **RTX 3090 13-Model Geo Mean** (`15/15` `p_perm <= 0.0312`) | Plain (`1.5974x`) / Spec (`1.8504x`) | -- | **`1.6713x` Geo** | **`+67.1%`** | **`-40.80%` mean `J/tok`** | `55.0..88.2%` |
| **4-GPU Live Matrix (`22/22` runs)** | `RTX 5090 / 4090 / 3090 / L4` | -- | **`1.536x` Geo** | **`+53.6%`** | **`-36.38%` mean `J/tok`** | `7.47%` fit MAPE |

![RTX 3090 rooflab v0.6.0 Speedup vs Stock Baseline](../assets/figures/rtx3090_vs_stock_baseline_table.png)

![RTX 3090 rooflab v0.6.0 9-Model Throughput & STREAM Comparison](../assets/figures/rtx3090_model_comparison_table.png)

![4-GPU Multi-Architecture Roofline and Calibration Matrix](../assets/figures/multiarch_5gpu_roofline_table.png)

### Extended Per-Model & 4-GPU Notes

- **Source Artifact:** [data/v060_final_rtx3090_cumulative_report.json](../data/v060_final_rtx3090_cumulative_report.json) (`15/15` `p_perm <= 0.0312`, `15/15` `VmSwap = 0 kB`, `0` NaNs; Plain `B=1` Geo `1.5974x` / `-38.24% J/tok`, Spec Geo `1.8504x` / `-46.54% J/tok`, Overall 13-Model Geo `1.6713x` / `-40.80% J/tok`; `55.0%..88.2%` STREAM leaving `12%..45%` gap to 100% STREAM).
- **Per-Model Highlights (`patches/ 00..26`, `43` Landed Patches):**
  - `LFM2.5-24B-A2B`: `v0.5.0` F16 `397.52 t/s` (`pp512 8,747`). Honest negative proof: Patch `21` cleanly reverted (`-1.23%` Q8 / `+0.53%` F16 noise inside 38L CUDA Graph).
  - `Gemma-4-E2B-IT`: Patch `24` `+4.78%` `6/6` bit-exact (`398.07 t/s`); `Gemma-4-E4B-IT`: Patch `24` `+2.96%` `6/6` bit-exact (`231.54 t/s`).
  - `empero-ai/Qwen3.8-35B-A3B-Distill`: `MTP K=3` (`22b+25a+25b` `d2t`) warm `400.05 t/s`; OpenAI Chat `T=0.7 k=0` (`-bs`, Patch `26`) `111.43 -> 184.58 t/s` (`+65.65%`); `128K = 82.00`, `c=8 = 386.24`.
  - `Gemma-4-26B-A4B-IT`: `MTP K=6` (`25a+25c`) `150.89 -> 384.19 t/s` (`1.784 -> 0.680 J/tok`, cold peak `395.08` / hot `450.20`, warm SAM code edits up to `719.09 t/s`); OpenAI Chat `T=0.7 k=0` (`-bs`, Patch `26`) `102.38 -> 162.80 t/s` (`+59.01%`); live `c=8` agg `630.83 t/s`, `64K = 158.6 t/s`, `128K = 120.37 t/s` (`16.1 GiB` VRAM at 350 W TDP).
  - `empero-ai/Qwen3.8-4B-Distill`: Patch `15b` `pp7 +43.3%`, Patch `22` `+0.82%`.
  - `Inkling-2-Mini-48L`: Patch `23` `F16 138.76 t/s`, `0` NaNs.
  - `Qwen/Qwen3.8-27B`: opt-in `-cts f16` `46.52 t/s` (`-72 MiB` VRAM); `MTP K=6` (`25a+25b` `d2t` `40K`) cold peak `106.92` / code-edit `137.70 t/s`.
  - `Chandra-OCR-2` (`Q8_0`): `pp1024 6,730 -> 7,927.55 t/s` (`+17.8%`, `832/832` bit-exact). Honest negative proofs: Patches `19A` ([data/wave5_19a_live_sanity.json](../data/wave5_19a_live_sanity.json)) and `21` ([patches/MANIFEST.md](../patches/MANIFEST.md)) cleanly reverted.
- **Live 4-GPU Cross-Architecture Telemetry & `rooflab fit` Calibration (`RTX 5090 sm_120`, `RTX 4090 sm_89`, `RTX 3090 sm_86`, `NVIDIA L4 sm_89`):** Across `22` live counterbalanced `AB/BA` runs (`v0.6.0` on RTX 3090 + `v0.5.0` on Runpod/Colab; `22/22` `p_perm <= 0.03125`, `22/22` `VmSwap = 0 kB`, `0` spills across all 5 architectures `sm_80/86/89/90/120`, `J/tok` verified within `<= 3%` of `W / tok_s`), `rooflab` achieves `1.536x` geometric mean speedup and `-36.38%` mean energy reduction (`RTX 5090`: `G4-26B 453.89 t/s` `1.685x` `-57.0% J/tok`, `G4-E2B 619.84 t/s` `1.812x` `-55.8% J/tok`, `Qwen3.8-27B 82.16 t/s` `84.7%` STREAM; `RTX 4090`: `G4-26B 317.02` `1.623x`, `G4-E2B 453.07` `1.583x`, `Qwen3.8-27B 51.79` `92.7%` STREAM; `L4`: `G4-26B 101.10` `1.263x`, `G4-E2B 161.56` `1.309x`, `Qwen3.8-27B 14.36` `93.9%` STREAM), while cross-arch physical calibration cuts `rooflab fit` error from `21.10%` raw MAPE down to `7.47%` per-arch calibrated MAPE (`8.4%` global pooled, `10.5%` LOGO-CV; `RTX 5090 5.7%`, `RTX 4090 5.7%`, `L4 3.4%`).

### Energy Measurement Methodology

- **GPU board power only (NVML):** Every `W` and `J/tok` figure uses `nvmlDeviceGetPowerUsage` (GPU core + VRAM + board VRMs) and excludes `+40-80 W` host CPU/RAM/PSU wall-socket draw.
- **Request-integral vs. steady-state:** Split-screen live demo figures (`2.08` vs `0.72 J/tok`, `2.90x` lower energy/tok) integrate `100 ms` NVML samples over the full request using the exact same method on both arms (including idle ramp-up; steady-state optimized draw is `~280 W / 354 tok/s ~= 0.79 J/tok`).
- **Power-limit transparency:** The `v0.6.0` RTX 3090 matrix and split-screen demo were measured at a `300 W` board power cap (`350 W` stock TDP trades slightly higher boost clocks and verify throughput for slightly higher plain `B=1` `J/tok`).

### Model Provenance & Upstream Lineage (GGUF Header Verified)

- `Qwen3.8-27B-UD-Q4_K_XL` (`Qwen/Qwen3.8-27B`, `qwen35`, Unsloth) and `Qwen3.6-35B-A3B` (`Qwen/Qwen3.6-35B-A3B`, `qwen35moe`, Unsloth `UD-IQ4_XS`/`UD-Q4_K_S`) are official Alibaba Qwen releases.
- `Qwen3.8-35B-A3B-IQ3_M` (`empero-ai/Qwen3.8-35B-A3B-Distill`, community SFT/distillation by `empero-ai` on the `Qwen/Qwen3.6-35B-A3B` `qwen35moe` base, `256` experts) and `Qwen3.8-4B-Q4_K_M` (`empero-ai/Qwen3.8-4B-Distill`, community full-parameter distillation by `empero-ai` into the `Qwen3.5-4B` `qwen35` architecture) are community post-trained distillations, NOT official Alibaba Qwen releases.

---

## 11-GPU / 7-Generation Hardware Atlas & Ozaki-II FP64 Contrast

Measured across 11 GPUs / 7 NVIDIA generations ([BUNDLES_E_F_AND_ATLAS_V3.md](BUNDLES_E_F_AND_ATLAS_V3.md), [profiles/layer_probe_atlas_v3.json](../profiles/layer_probe_atlas_v3.json)):
- **Datacenter & Workstation Silicon:** `sm_75` (`T4`), `sm_80` (`A100` `1,663.9 GB/s`), `sm_86` (`RTX 3090` `879.69..885.62 GB/s` P0), `sm_89` (`L4` + `RTX 4090` `946.4 GB/s`), `sm_90` (`H100` `2,952.7 GB/s` + `H200 SXM` `3,998.56 GB/s` HBM3e, `53.48 MB` L2 cliff, `63.35 TF` native FP64 in [profiles/hbm_datacenter_atlas_v3.json](../profiles/hbm_datacenter_atlas_v3.json)), `sm_103` (`B300` `5,664.2 GB/s`, `1,807 TF` BF16 / `3,469 TF` FP8), and `sm_120` (`RTX PRO 6000 Server` `1,491.8 GB/s` + `RTX PRO 6000 Workstation` `1,610.11 GB/s`, `192.88 MB` L2 @ `8,579.5 GB/s`, `0.594 us/node` in [profiles/blackwell_workstation_atlas_v3.json](../profiles/blackwell_workstation_atlas_v3.json) + `RTX 5090` `1,671.2 GB/s`, `1,380.9 TF` NVFP4).
- **7-GPU Ozaki-II FP64 Emulation Contrast ([ADR-007](decisions/ADR-007-ozaki-ii-fp64-emulation-scope.md)):** Wins `3.74x..6.76x` (`err ~ 1e-16`) on reduced-FP64 silicon (`RTX PRO 6000 WS/Server`, `B300`, `RTX 4090/5090`), loses cleanly on native-FP64 datacenter silicon (`H200 SXM 0.044x-0.146x NO-GO`, `A100 0.300x NO-GO`), and stays `NO-GO (HARD_PHYSICS)` for LLM decode.

---

## 3-Way Engine Comparison (`rooflab` vs Stock vs `vLLM FP8`), Full TBO & Parity Proofs

- **3-Way Engine Comparison (`RTX 6000 Ada 48 GB`, [data/engine_compare_orion_vs_vllm.json](../data/engine_compare_orion_vs_vllm.json)):** On `google/gemma-4-26B-A4B-it` (`c=1,2,4,8`, `VmSwap=0`, `100 ms` NVML telemetry; `rooflab`/Stock run `Q4_K_XL` `13.27 GiB` `4/4` bit-exact `CER=0.0` while `vLLM 0.34.0` runs `FP8-dynamic` `26.67 GiB` direct-answer): `rooflab` (`00..15`) hits `247.82` (`c=1`, `+62.4%` Stock, `1.83x` vLLM; `334.53` agg / `431.92` stream w/ `MTP K=6`), `307.08` (`c=2`, `1.44x`), `426.75` (`c=4`, `1.63x`), `627.82 agg t/s` (`c=8`, `0.3393 J/tok`, `+55.4%` Stock `403.91`, `1.32x` vLLM `475.59`). Where `vLLM` wins: lower `TTFT p50` at `c=1/2/8` (`54.2/78.9/516.1` vs `78.4/228.3/609.0 ms`), stronger `c=1->8` batch scaling (`3.51x` vs `2.53x`), and at `c=8` `vLLM FP8` beats `Stock Q4_K_XL` by `+17.75%` (`475.59` vs `403.91 t/s`).
- **Independent Runpod `A40` QA & `7/7` Complete `564`-Prompt Parity Proofs:** Runpod `A40` ([data/a40_w5_master.json](../data/a40_w5_master.json): `0` spills, `Patch 14` `+11.25%/+11.19%`, `Patch 15` `3,896/3,896` ops & `pp6..8 +2.2%..+3.2%`, full-vocab KLD `3.28x` below Stock floor) and all `7/7` `564`-prompt parity proofs are complete, including official `Qwen/Qwen3.8-27B` on `A40` ([data/qwen38_27b_564_parity.json](../data/qwen38_27b_564_parity.json): `402/564` vs `402/564` `+0.00pp`, `98.94%` verdict match, `200/200` MMLU exact, `-7.9%` wall, `0/0` NaNs), `LFM2.5-24B` ([data/lfm25_24b_564_parity.json](../data/lfm25_24b_564_parity.json): `117 -> 121/564 +0.71pp`, `-26.9%` wall), and `Inkling-2-Mini 48L` ([data/inkling_48l_564_parity.json](../data/inkling_48l_564_parity.json): `170 -> 168/564 -0.35pp`, `91.13%` verdict match, `-21.4%` wall, live numeric `0` NaNs).
- **RTX 4090 (`sm_89`) & RTX 5090 (`sm_120`) Cross-Gen Transfer, `21,097`-Op Full TBO & Speculative Policy ([data/rtx4090_trilogy_bench.json](../data/rtx4090_trilogy_bench.json), [data/rtx5090_trilogy_bench.json](../data/rtx5090_trilogy_bench.json), [data/wave5_full_tbo_21097.json](../data/wave5_full_tbo_21097.json), [data/ncu_wave5_warp_stall_audit.json](../data/ncu_wave5_warp_stall_audit.json), [data/rtx4090_spec_sweep_winners.json](../data/rtx4090_spec_sweep_winners.json)):** `rooflab v0.5.0` (`00..20`) RTX 4090 Track A Gate passed `21,095/21,097` across `156` unique ops (`0 / 21,097` patchset regressions; the 2 failures are upstream `GATED_DELTA_NET K=5` prefill cases fixed in upstream PR `#33749`). Speculative policy ([ADR-006](decisions/ADR-006-lossless-speculative-decoding-and-dynk-policy.md)): `mtp_w5_k6_nodynk` leads `G4-26B` (`428.8` cold / `653.5` hot / `739.6` warm SAM / `520.0` `T=0.6` on RTX 4090; `394.63` cold / `450.20` hot / `719.09` warm SAM on RTX 3090); `LFM2.5-24B DSpark` stays `stock_retained` ([data/lfm25_dspark_report.json](../data/lfm25_dspark_report.json)).

---

## AMD Strix Halo (`gfx1151`, 128 GiB LPDDR5X-8000 UMA) Verified Matrix

Measured on Bosgame M5 (`Sixunited AXB35-02` / `BeyondMax AXB35-02`, BIOS `1.07`, Ryzen AI Max+ 395 / Radeon 8060S, `237.46 GB/s` peak DRAM read via HIP STREAM over `64-128 MiB`, `32 MiB MALL`, `VmSwap = 0 kB`, counterbalanced `N=6 AB/BA`, unmodified target GGUFs with greedy parity up to FP near-ties). Full Layer-0 telemetry, `amd_df` / SMU `gpu_metrics_v3_0` probes, and Phase 0-7B patches live in [STRIX_HALO_AUDIT_REPORT.md](../STRIX_HALO_AUDIT_REPORT.md) and [profiles/strix_halo_v2.json](../profiles/strix_halo_v2.json).

![AMD Strix Halo APU Architecture](../assets/figures/fig_strix_halo_apu_architecture.png)

| Model (Official Weights) | Plain `B=1` (P2, `n=192`) | Speculative Mode (`n=128`) | Stock Arm (P4, `t/s`) | `rooflab` Spec (`t/s`) | Cross-Session vs P4 Stock | `J/tok` (P4 Stock -> Final Socket) | Last-Step Gate |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| **`Gemma-4-26B-A4B-IT-QAT`** (`UD-Q4_K_XL`) | `73.84` (`1.275 J/tok`) | `Q4_0-MTP K=3` (`iq3_xxs` head) | `96.63` | **`108.95`** | `+12.76%` | `1.104 -> 1.175` (`+6.4%`) | `6/6`, `p=0.0312` |
| **`Qwen/Qwen3.6-35B-A3B`** (`UD-Q5_K_XL`) | `57.93` (`1.682 J/tok`) | `MTP K=3` (`cal 40K d2t + iq3_xxs`) | `81.81` | **`104.36`** | `+27.56%` | `1.238 -> 1.153` (`-6.8%`) | `6/6`, `p=0.0312` |
| **`Qwen/Qwen3.8-27B`** (`UD-Q4_K_XL`) | `12.15` (`8.562 J/tok`) | `DFlash2 K=6` (`B1 + A2b + iq3_xxs`) | `30.78` | **`35.52`** | `+15.39%` | `4.184 -> 4.024` (`-3.8%`) | `5/6`, `p=0.0625` |

- **ROCm HIP `P2d` (`MMVQ_PARAMETERS_RDNA3_5`, [0002-hip-mmvq-rdna3_5-parameters.patch](../results/phase3/patches/0002-hip-mmvq-rdna3_5-parameters.patch)):** `3,869/3,869` ops pass; `Qwen3.8-27B + DFlash2 K=6` improves `29.26 -> 31.66 t/s` (`+8.19%`, `p=0.0312`, `amd_df` `141.99 -> 154.02 GB/s`, `4.79 -> 4.45 J/tok`).
- **Vulkan RADV Phase 4-6 (`0003`..`0005` in `results/phase4..6/patches/`):** `rm_int_n=2` for `B=5..8`, zero-copy `GATED_DELTA_NET_CPY` elision (`2,016 MiB` / `1.97 GiB` snapshot copy removed per `Qwen3.8` verify step, `CPY 7,618 -> 175 us` in local profiling), and draft-only `output_draft.weight` (`iq3_xxs`) + `DFlash2` pos-0 skip.
- **Phase 7A ([`0006-spec-add-d2t-draft-vocab-sidecar-and-pr1-pr2.patch`](../results/phase7/patches/0006-spec-add-d2t-draft-vocab-sidecar-and-pr1-pr2.patch), [PHASE7A_SUMMARY.md](../results/phase7/PHASE7A_SUMMARY.md)):** Calibrated `40K d2t + iq3_xxs` (`~30.6 MiB` draft LM head; profiled on `32K d2t` at `~24.5 MiB` `117-122 us` + `12 us` `FILL/SET_ROWS`), `gemma4-assistant` `iq3_xxs` shadow head, plus `upstream_pr1` (`O(unique)` penalty fast path) and `upstream_pr2` (skip sampler clone on non-checkpointed `RS` rollbacks). Note: `Gemma-4-26B` P7A uses `0/3 EXACT_MATCH` (`2/3 FP_TIE`, `1/3 DIVERGED gap=0.1442 rank=3`) and `+8.1%` in-step socket `J/tok` (`1.087 -> 1.175`).
- **Phase 7B LABD ([`0007-spec-add-labd-lookup-fusion.patch`](../results/phase7/patches/0007-spec-add-labd-lookup-fusion.patch), [PHASE7B_SUMMARY.md](../results/phase7/PHASE7B_SUMMARY.md)):** Lookup-Augmented Block Drafting with Strix-Halo span defaults (`nmin=16, nstrong=16, chain_minmatch=20, k_long=15`) + `!prev_missed` chain hysteresis: Code-Edit/Refactor (`N=6 AB/BA`, `n_predict=192`, `p=0.0312 STAT_WIN`) hits **`140.29 -> 196.16 t/s (+39.83%, 0.634 J/tok)`** on `Gemma-4-26B` (default parity `1/3 EXACT, 1/3 FP_TIE 0.1631, 1/3 DIVERGED 0.7335`; `GGML_VK_DISABLE_MMVQ=1` cross-check `1/3 EXACT, 2/3 FP_TIE <=0.146`), **`123.52 -> 132.54 t/s (+7.30%, 3/3 EXACT)`** on `Qwen3.6-35B`, and **`54.25 -> 55.99 t/s (+3.22%, 3/3 EXACT)`** on `Qwen3.8-27B`, with no significant Cold change (`3/3 EXACT_MATCH`, `-0.20%` / `+0.23%` / `-0.05%`).

---

## ThinkPad P52 Case Study, RTX 3090 Slice R1 & `Chandra-OCR-2` Pareto

![Figure 1: Running 35B AI Models on a 2018 4 GiB Laptop](../assets/figures/fig1_architecture_and_throughput.png)

- **ThinkPad P52 (`4 GiB` Quadro P1000 + `32 GiB` DDR4):** Full narrative and 6 publication figures live in [THINKPAD_P52_CASE_STUDY.md](THINKPAD_P52_CASE_STUDY.md).
- **RTX 3090 FE Early `Slice R1` (`sm_86` `B=4` Dispatch Cliff Fix):** See [configs/rtx-3090/models.ini.template](../configs/rtx-3090/models.ini.template) and [vector SVG](assets/rtx3090_slice_r1_cliff_fix.svg).

![Slice R1 on RTX 3090 (sm_86): Eliminating the B=4 Dispatch Cliff](assets/rtx3090_slice_r1_cliff_fix.png)

- **Live RTX 3090 `Chandra-OCR-2` Pareto & Regime Crossover (`vLLM`, frozen `datalab-to/chandra-ocr-2` `BF16`, `0.00%` CER; see [OCR_PIPELINE.md](OCR_PIPELINE.md)):**

| Regime / Role | Winning Stack | `C` | Median Latency | Throughput | Energy (`J/pg`) | Key Physics Finding |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Interactive Latency Optimum** | `W8A16 + MMFlash v3 (B=16)` | `1..4` | **`7.13-7.94 s/pg`** | `9.20 -> 22.47 ppm` (**`440.0 t/s`**) | `1,945.8 -> 793.9 J` | `B=16` block diffusion minimizes TTFT+step time (`BF16`: `7.15-7.99 s/pg`) |
| **Batch Throughput & Energy Optimum** | `MTP v2 (0 B VRAM) + Radix*` | `8..16` | `10.19 -> 15.10 s/pg` | **`38.19 -> 54.61 ppm`** (**`1,063.4 t/s`**) | **`466.2 -> 327.0 J`** | **`7.34x`** lower energy/page than `MTP v2 C=1` (`2,399.4 J/pg`); Time Opt != Energy Opt |

*\*Transparency note: Pareto sweep cycles `6` distinct pages modulo `6`; at `C=8..16`, `MTP v2` with `--enable-prefix-caching` reuses shared vision/KV hashes across repeated pages (`54.61 ppm` / `1,063.4 t/s`), whereas strictly unique pages at `C=16` are estimated at `~46-50 pages/min` (`MMFlash v3` batch runs receive 0 prefix-cache reuse). See [rtx3090_chandra2_pareto.png](assets/rtx3090_chandra2_pareto.png) and [rtx3090_chandra2_pareto.svg](assets/rtx3090_chandra2_pareto.svg).*

- **Hash-Chained Experiment Ledger:** `92` hash-chained ledger entries (`#0..#91`, pinned in [ledger/HEAD](../ledger/HEAD)) documented in [ledger/LEDGER.md](../ledger/LEDGER.md).
