# RTX 3090 (`sm_86`, 24 GiB GDDR6X) 1-Command `llama-server` Presets

Copy-pasteable, hardware-verified `llama-server` profiles for single RTX 3090 FE (`24 GiB` GDDR6X, `82` SMs, `P0 = 9751 MHz` -> `885.62 GB/s` sustained `rooflab` STREAM re-anchor, `VmSwap = 0 kB`). Presets below reflect the complete **`rooflab v0.6.0` CUDA, Speculative & GPU Sampler patchset (`00..26`, `43` patches total + `patches/build_d2t_sidecar.py`, `0` spills across all 5 arches `sm_80/86/89/90/120` in [data/wave5_5arch_0spill_audit.json](../data/wave5_5arch_0spill_audit.json) & [data/v060_final_rtx3090_cumulative_report.json](../data/v060_final_rtx3090_cumulative_report.json), `21,095/21,097` full TBO with `0 / 21,097` patchset regressions in [data/wave5_full_tbo_21097.json](../data/wave5_full_tbo_21097.json))** (`patches/`), verified with zero quality loss (`Patches 19A` and `21` honestly reverted and excluded).

---

## Pre-Flight Workstation Hygiene (`rooflab doctor`)

Before launching benchmarks or production serving on Linux, verify P0 memory clocks (`9751 MHz` vs CUDA Force P2 `9501 MHz`), board TDP, `VmSwap = 0 kB`, and PCIe link bandwidth (`-bs` required whenever PCIe `<= x4` or `1.05 MB` D2H exceeds `3%` TPOT):

```bash
rooflab doctor
ulimit -c 0
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
export ORION_DISABLE_R2_SM86=1
```

> **Note:** If `rooflab doctor` reports a P2 memory clock clamp (`9501 < 9751 MHz`) or sub-TDP limit, it prints the exact zero-dependency `ctypes` `libnvidia-ml.so.1` restoration and reset commands (`nvmlDeviceSetMemoryLockedClocks`, `nvmlDeviceSetMemClkVfOffset`, `nvmlDeviceSetPowerManagementLimit`, and `nvidia-smi -i 0 -rmc` / `-pl`).

---

## 1. Gemma-4-26B-A4B (`gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf`, 2.1897 GB active/tok)

### 1A. Plain Decode (`F16` KV Cache, Patches `06b` + `07`)

```bash
ORION_DISABLE_R2_SM86=1 ./build-sm86/bin/llama-server \
  -m /path/to/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf \
  -ngl 99 -fa 1 -c 8192 -b 1024 -ub 1024 -t 6 \
  --cache-type-k f16 --cache-type-v f16 \
  --backend-sampling -bs 1 --host 127.0.0.1 --port 8080
```

- **Key Stack Active:** `-bs` GPU-Argmax + Patch `06b` (zero-unpack `SoA-128` `MMQ`/`mmq-few` + Stage-1 `V12` `30/30` `P0`/`P4` absorption) + Patch `07` (`<256>` fused `QKV_PREP` + short-ctx `F16` FlashAttention, `1,523/1,523` `0.00e+00` bit-exact) + `server` Lazy-Wake overlap.
- **Verified RTX 3090 `t/s` (`VmSwap = 0`):** Stock `199.34` -> Early Stack `250.96` -> **Patches `06b + 07` `274.7 t/s` (`+37.8%` vs Stock, `pp512 6,500..6,560 t/s`)** -> **`rooflab v0.5.0` `277.71 t/s`**; `MTP + Spec v2` live server `387.9 t/s` (`P2 425.37 t/s`, warm `693 t/s`, `contract-smoke 7/7 + 7/7` PASS).

### 1B. Plain & Speculative Decode (`Q8_0` KV Cache, Patch `08` - Matches/Beats `F16`)

Patch `08` (`wave4b_08_q8_fa_short_chandra_fix.patch`) closes 100% of the `626 us/tok` `Q8_0` KV gap (`399 -> 159` graph ops) via 8-warp block FWHT `QKV_PREP_Q8` + `FA_SHORT_Q8` fused inverse V-FWHT, making `Q8_0` KV both faster and half the KV VRAM of `F16`:

```bash
ORION_DISABLE_R2_SM86=1 ./build-sm86/bin/llama-server \
  -m /path/to/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf \
  -ngl 99 -fa 1 -c 16384 -b 1024 -ub 1024 -t 6 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --backend-sampling -bs 1 --host 127.0.0.1 --port 8080
```

- **Verified Patch `08` `N=6 AB/BA STAT_WIN` (`data/wave4b_08_gate_summary.json`, `p_perm = 0.0312`, `VmSwap = 0`):**
  - `tg128 @ d=0`: **`178.7` (Stock) / `230.07` (prior) -> `269.21 t/s`** (`+17.01%`, `-632.0 us/tok`; **live cool-start `273.98 t/s`, `+53.3%` vs Stock**, rising to **`277.24 t/s`** in `rooflab v0.5.0`).
  - `tg128 @ d=512/1024/4096`: **`255.82` (`+22.01%`) / `248.05` (`+19.83%`) / `237.60 t/s` (`+18.81%`)**; `pp4` `506.66 -> 557.03` (`+9.94%`); `pp512` `6,283.95 -> 6,339.68` (`+0.89%`).
  - Live `MTP+Spec2 Q8_0` (`-c 8192 -np 4`, `N=6 AB/BA`): 4-prompt mean **`317.42 -> 336.38 t/s` (`+5.97%`, `6/6`)**, `P1` Python DP **`347.76 -> 396.17 t/s` (`+13.92%`)**, `P2` JSON **`346.58 -> 378.55 t/s` (`+9.22%`)**; `contract-smoke 7/7 + 7/7` PASS.

### 1C. Lossless Speculative Decode: Broad-Science `DFlash v4` / `v2` (`K=15`) + `ngram-suffix`

Uses promoted **`dflash-gemma-4-26B-A4B-it-dpace-v4-Q8_0.gguf`** (`472.4 MB`, `data/dflash_v4_train_summary.json`, **`10/10` unseen science OOD domains strictly positive vs BOTH `v2` & `v1`**: single-anchor `K=15` `2.4100 -> 3.3800` `+0.9700`, `600`-sample multi-anchor **`2.5417 -> 3.5850` `+1.0433`**, `Tree-Top4 4.1967 -> 5.1767`, `step0_diff = 0.0`) or `dpace-v2-Q8_0.gguf` (`472.4 MB`, `10/10` positive vs `v1`):

```bash
ORION_DISABLE_R2_SM86=1 ORION_SPEC_CONF_DYNK=0 ./build-sm86/bin/llama-server \
  -m /path/to/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf \
  -md /path/to/dflash-gemma-4-26B-A4B-it-dpace-v4-Q8_0.gguf \
  -ngl 99 -ngld 99 -fa 1 -c 32768 -b 1024 -ub 1024 -t 6 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --spec-type ngram-suffix,draft-dflash2 --draft-max 15 \
  --no-spec-draft-conf-dynk --spec-tree-nodes 0 \
  --backend-sampling -bs 1 --host 127.0.0.1 --port 8080
```

- **Verified Live `RTX 3090` & `RTX 4090` Speculative Policy (`data/rtx4090_spec_sweep_winners.json`, [ADR-006](decisions/ADR-006-lossless-speculative-decoding-and-dynk-policy.md)):** Keep **`ORION_SPEC_CONF_DYNK=0` / `--no-spec-draft-conf-dynk`** on discrete GPUs (`conf_dynk=ON` forces full-vocab `top_k_softmax` + D2H copy instead of 4-byte GPU argmax, costing `11%..75.5%` across 3/3 models). Keep `--spec-tree-nodes 0` for DFlash unless Patch `13` BFS canonicalization is active. On RTX 4090, `mtp_w5_k6_nodynk` led overall (`428.76` cold / `653.54` hot / `739.59` warm SAM / `519.98` `T=0.6`), ahead of tied `DFlash v3` (`407.58` mean) and `DFlash v4` (`400.65` mean / `379.39` harm / `605.0` hot) > `v2` (`380.87`) > `v1` (`358.77`). On RTX 3090, Patch `02` grouped verify lifted warmed server `DFlash F16` to **`318.05 t/s`** (`+89.3%` over Stock).

### 1D. Long-Context `32K - 128K` Preset (`Q8_0` KV + SWA `FA_SHORT_Q8` + `D=512` FA)

Composes Patch `08`'s `QKV_PREP_Q8` + `FA_SHORT_Q8` across all 25 SWA layers (`n_kv = 1024`) with `flash_attn_ext_vec_d512_q80_evolved` on the 5 Full-Attention layers (`n_kv >= 4096`):

```bash
ORION_DISABLE_R2_SM86=1 ./build-sm86/bin/llama-server \
  -m /path/to/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf \
  -ngl 99 -fa 1 -c 131072 -b 1024 -ub 1024 -t 6 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --backend-sampling -bs 1 --host 127.0.0.1 --port 8080
```

- **Verified Long-Context `Q8_0` (`VmSwap = 0`, `0` OOM):** `32K` **`115.08` (Stock) -> `192.67 t/s` (Patch `08`: `+67.4%` vs Stock)**; `64K` `95.27 -> 158.56 t/s`; `128K` **`69.64 -> 120.37 t/s` (`+72.8%`, `16,142 MiB`)** (`data/w5_context_ladder.json`).

---

## 2. Qwen3.8-35B-A3B (`empero-ai` Distill), Qwen3.6-35B-A3B & Qwen3.8-27B (Patches `05` + `11` + `18`)

> **Model Provenance & Upstream Lineage (GGUF Header Verified):**
> - **Official Alibaba Qwen releases:** `Qwen3.6-35B-A3B-UD-IQ4_XS` (`Qwen/Qwen3.6-35B-A3B`, `qwen35moe`, Unsloth Dynamic Quant) and `Qwen3.8-27B-UD-Q4_K_XL` (`Qwen/Qwen3.8-27B`, `qwen35`, Unsloth Dynamic Quant).
> - **Community post-trained distillations (NOT official Alibaba Qwen releases):** `Qwen3.8-35B-A3B-IQ3_M` is **`empero-ai/Qwen3.8-35B-A3B-Distill`** (community SFT/distillation by `empero-ai` based on `Qwen/Qwen3.6-35B-A3B`, `qwen35moe`, `256` experts), and `Qwen3.8-4B-Q4_K_M` is **`empero-ai/Qwen3.8-4B-Distill`** (community full-parameter distillation by `empero-ai` into the `Qwen3.5-4B` `qwen35` architecture).

### 2A. Qwen3.8-35B-A3B (`empero-ai/Qwen3.8-35B-A3B-Distill` `IQ3_M`, Patches `05` + `11` + `18` + Broad-Science MTP)

Combines Patch `05` (`wave3_05_qwen38_35b_iq3m_gdn.patch`: `SoA-32` GEMV+MMQ + `GDN_DIRECT` with Layer-38 `ggml_gallocr` fix, `192/192` SASS `0` spills, full-vocab KLD below stock floor) with Patches `11` + `18` and our promoted Broad-Science `1L-MTP` LoRA (`data/qwen38_35b_science_report.json`: `10/10` OOD PASS at `K=4`/`K=6`, `K=8 = 3.3005`):

```bash
ORION_DISABLE_R2_SM86=1 ORION_SPEC_CONF_DYNK=0 ./build-sm86/bin/llama-server \
  -m /path/to/Qwen3.8-35B-A3B-IQ3_M.gguf \
  -ngl 99 -fa 1 -c 32768 -b 1024 -ub 1024 -t 6 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --spec-type ngram-suffix,draft-mtp --spec-draft-n-max 6 --spec-draft-p-min 0 \
  --no-spec-draft-conf-dynk \
  --backend-sampling -bs 1 --host 127.0.0.1 --port 8080
```

- **Note on `qwen38-35b-mtp-science-r32.lora.gguf`:** On live RTX 4090 sweeps (`data/rtx4090_spec_sweep_winners.json`), `ORION_SPEC_CONF_DYNK=0` beat `conf_dynk=ON` by `+53.9%` (`+142 t/s`), with stock `mtp_stock_k6_nodynk` reaching `405.78 t/s` cold (`1.30x`) / `713.92` warm SAM (`2.29x`) / `334.99` `T=0.6`. Adding runtime `--lora-draft qwen38-35b-mtp-science-r32.lora.gguf` lifts acceptance `+4.0pp` (`79.2%` vs `75.2%`) and warm SAM to `778.56 t/s` (`2.50x`), but pays a `~21 t/s` runtime LoRA matmul tax cold (`384.44 t/s`) until statically merged into NextN weights.
- **Verified Stacked RTX 3090 Results (`data/wave3_05_stage2_summary.json`, `data/wave4d_11_qwen_gdn_superfusion_report.json`, `data/rooflab_wave5_final_9model_audit.json`, `VmSwap = 0`):**
  - `Qwen3.8-35B-A3B-IQ3_M`: `tg128` **`158.7` (Stock) -> `250.40` (`05`) -> `278.67` (`11`) -> `283.95 t/s` (`18`, `+78.9%` vs Stock, `~950 -> 337` ops `-64.5%`)**, `pp7 662.11`, `pp512 4,856`; full-248K-vocab KLD `0.004292` / `0.003511` (`3.1x-3.8x` below Stock floor) & RTX 4090 `564`-prompt `431 -> 434/564` (`+0.53pp`).
  - `Qwen3.6-35B-A3B-UD-IQ4_XS`: `tg128` **`147.5` (Stock) -> `192.83` (`05`) -> `216.70 t/s` (`+46.9%` vs Stock)**, `pp512 5,087`.
- **Verified `LFM2.5-24B-A2B` (`Q4_0`, Patches `09` + `20`, `VmSwap = 0`):** `F16` `tg128` **`327.98 -> 397.52 t/s` (`pp512 8,747`)**, `Q8_0` `tg128` **`325.33 -> 396.04 t/s`** (`104` ops).

### 2B. Qwen3.8-27B (`UD-Q4_K_XL`, Patches `05` + `11` + `15` + Inline `1L-MTP` `nodynk`)

```bash
ORION_DISABLE_R2_SM86=1 ORION_SPEC_CONF_DYNK=0 ./build-sm86/bin/llama-server \
  -m /path/to/Qwen3.8-27B-UD-Q4_K_XL.gguf \
  -ngl 99 -fa 1 -c 32768 -b 1024 -ub 1024 -t 6 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --spec-type ngram-suffix,draft-mtp --spec-draft-n-max 6 --spec-draft-p-min 0 \
  --no-spec-draft-conf-dynk \
  --backend-sampling -bs 1 --host 127.0.0.1 --port 8080
```

- **Verified Plain `tg128`:** **`41.70` (Stock) -> `44.99` (`05`) -> `46.38 t/s` (`88.2%` STREAM)**; `pp512 1,524 t/s`. On live RTX 4090 sweeps (`data/rtx4090_spec_sweep_winners.json`), `mtp_stock_k6_nodynk` reached `107.55 t/s` cold (`2.12x`) / `153.27` hot (`3.03x`), beating `conf_dynk=ON` by `+75.5%` and crushing external NVIDIA `0.8B` draft (`69.73 t/s`, `1.38x`) by `+54.2%` with `-400 MiB` VRAM; runtime `--lora-draft qwen38-27b-mtp-v3-r32.lora.gguf` raised acceptance `+5.0pp` (`54.0%` vs `49.0%`) at `101.50 t/s` (`~6 t/s` runtime LoRA tax until statically merged).

---

## 3. Gemma-4-E2B, Gemma-4-E4B & Chandra-OCR-2 (Patches `07` + `08` + `12` + `20`)

### 3A. Gemma-4-E2B & Gemma-4-E4B (`UD-Q4_K_XL`, `Q8_0` KV)

```bash
ORION_DISABLE_R2_SM86=1 ./build-sm86/bin/llama-server \
  -m /path/to/gemma-4-E4B-it-UD-Q4_K_XL.gguf \
  -ngl 99 -fa 1 -c 32768 -b 1024 -ub 1024 -t 6 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --backend-sampling -bs 1 --host 127.0.0.1 --port 8080
```

- **Verified RTX 3090 `t/s` (`VmSwap = 0`):**
  - `Gemma-4-E4B`: `F16 tg128` `166.61 -> 228.17 t/s` (`+36.9%` vs Stock, `pp512 9,534 t/s`); **`Q8_0 tg128` `178.92 -> 226.24 t/s`**.
  - `Gemma-4-E2B`: `F16 tg128` `254.30 -> 370.58 t/s` (`+45.7%` vs Stock, `pp512 17,832 t/s`); **`Q8_0` `233.73 -> 380.78 t/s` (`+62.9%` vs Stock)**.

### 3B. Chandra-OCR-2 (`Q8_0`, Patch `08` Constant-Topology Multi-Ubatch Fix)

```bash
ORION_DISABLE_R2_SM86=1 ./build-sm86/bin/llama-server \
  -m /path/to/chandra-ocr-2-Q8_0.gguf \
  -ngl 99 -fa 1 -c 16384 -b 1024 -ub 512 -t 6 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --backend-sampling -bs 1 --host 127.0.0.1 --port 8080
```

- **Verified Patch `08` (`data/wave4b_08_gate_summary.json`, `832/832` bit-exact `max_lp_diff = 0.00e+00`, `0/0` graph reallocs):** Live `pp1024` **`6,730` (Stock) -> `7,927.55 t/s` (`+17.8%` vs Stock; `N=6 AB/BA 7,704.10 -> 7,850.78 t/s +1.90%`)**, `pp2048 7,473.42 -> 7,720.36 t/s` (`+3.30%`), `tg128 152.81 t/s` (`+13.0%` vs Stock `135.2`).

---

## 4. Inkling-2-Mini (`inkling2_loop` 48L = 24 Blocks x 2 Passes, Patches `04` + `10` + `17`)

Reads `3,766 MB/tok` across 48 logical layers (`236.5 t/s` `100%` STREAM floor at `885.6 GB/s`). Patches `10` + `17` (`wave4c_10_inkling_superfusion.patch`, `wave5_17_inkling_w5_superfusion.patch`) build atop Patch `04`, cutting `1,918 -> 605` GPU ops/tok (`-68.5%`) with `0` spills across 5 arches and `0/0` NaNs. Retain stock `dspark-Inkling-2-Mini-Q8_0.gguf` (`data/inkling_dspark_v1_report.json` confirmed stock `tau = 4.970` beat LoRA v1 `4.765`):

```bash
ORION_DISABLE_R2_SM86=1 ./build-sm86/bin/llama-server \
  -m /path/to/Inkling-2-Mini-UD-IQ4_XS.gguf \
  -ngl 99 -fa 1 -c 32768 -b 1024 -ub 1024 -t 6 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --backend-sampling -bs 1 --host 127.0.0.1 --port 8080
```

- **Verified Stage-1 `ABBA` & Live Sanity (`VmSwap = 0`, `0` NaNs, `8/8` exact determinism):**
  - `F16` KV: `tg128` **`101.34 -> 136.25 t/s` (`+34.4%` vs prior baseline)**, `pp512 2,602`.
  - `Q8_0` KV: `tg128` **`88.82 -> 134.09 t/s` (`+51.0%` vs prior baseline)**.
  - **Speculative `DSpark` Trade-off (RTX 4090 sweep, `data/rtx4090_spec_sweep_winners.json`):** `dspark_spec2_k6_psurv055` (`ORION_DSPARK_ADAPT=1 ORION_DSPARK_PSURV=0.55`) lifted cold greedy `+8.8%` (`110.96 -> 120.75 t/s`), hot edit to `143.72` (`dspark_pure_k6 160.76`, `1.45x`), and warm SAM PLD+ to `223.88` (`2.02x`), with an honest **`-3.6%` (`0.964x`: `107.36` vs `111.42 t/s`) trade-off at `T=0.6`**. Similarly for `LFM2.5-24B`, retain stock `LFM2.5-24B-A2B-DSpark` (`data/lfm25_dspark_report.json`: Stock `K=9 4.7267` beat trained `4.6471`, `recommended_export = stock_retained`).

---

## 5. `rooflab v0.6.0` (`00..26`, `43` Patches) RTX 3090 15-Suite Counterbalanced `N=6 AB/BA` Audit & Live Serving Summary

Verified end-to-end on RTX 3090 (`CUDA0`-only `GGML_VK_VISIBLE_DEVICES="" -dev CUDA0 -sm none -devd CUDA0`, `ORION_DISABLE_R2_SM86=1`, `TelemetrySampler` 100 ms NVML cadence, `0` spills across all 5 arches `sm_80/86/89/90/120`, `15/15` `p_perm <= 0.0312`, `15/15` `VmSwap = 0 kB`, `0` NaNs; Plain `B=1` Geo **`1.5974x` / `-38.24% J/tok`**, Spec Geo **`1.8504x` / `-46.54% J/tok`**, Overall 13-Model Geo **`1.6713x` / `-40.80% J/tok`**). **Open Headroom Note:** Current plain utilization spans **`55.0%..88.2%` of measured STREAM**, leaving **`12%..45%` physical bandwidth headroom** across models for continued optimization:

| Model (RTX 3090 `sm_86`, `rooflab v0.6.0`) | Provenance | `Stock -> v0.6.0` (`Q8_0` `tg128`) | Speedup | `J/tok` (`Delta`) | `% STREAM` | Live Spec (`22b/25a/25b/25c`) & OpenAI Chat (`26`) Peak |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`LFM2.5-24B-A2B`** (`Q4_0`) | `OFFICIAL` | `274.96 ->` **`391.69`** | **`1.425x`** | `0.611` (`-34.8%`) | `65.0%` | Chat `T=0.7` Patch `26` `+8.49%`; Patch `21` honestly reverted (`-1.23%`) |
| **`Gemma-4-E2B-IT`** (`UD-Q4_K_XL`) | `OFFICIAL` | `228.41 ->` **`398.07`** | **`1.743x`** | `0.649` (`-42.9%`) | `57.8%` | Patch `24` `+4.78%` (`6/6` bit-exact); `pp512 17,832` |
| **`empero-ai/Qwen3.8-35B-A3B-Distill`** (`IQ3_M`) | `COMMUNITY DISTILL` | `151.67 ->` **`286.12`** | **`1.886x`** | `0.890` (`-50.9%`) | `55.0%` | **`MTP K=3 d2t`: `335.68` (`2.082x`, warm `400.05`)**; **Chat `T=0.7`: `184.58` (`+65.65%`)** |
| **`Gemma-4-26B-A4B-IT`** (`UD-Q4_K_XL`) | `OFFICIAL` | `158.57 ->` **`279.26`** | **`1.761x`** | `0.946` (`-46.0%`) | `69.2%` | **`MTP K=6`: `384.19` (`2.546x`, `-61.9% J/tok`)**; **Chat `T=0.7`: `162.80` (`+59.01%`)**; `c=8 630.83` |
| **`empero-ai/Qwen3.8-4B-Distill`** (`Q4_K_M`) | `COMMUNITY DISTILL` | `171.08 ->` **`239.04`** | **`1.397x`** | `1.113` (`-30.9%`) | `75.0%` | Patch `15b` `pp7 +43.3%`; Patch `22` `+0.82%` |
| **`Gemma-4-E4B-IT`** (`UD-Q4_K_XL`) | `OFFICIAL` | `151.26 ->` **`231.54`** | **`1.531x`** | `1.178` (`-36.3%`) | `68.5%` | Patch `24` `+2.96%` (`6/6` bit-exact); `564/564` bit-exact (`T4`) |
| **`Qwen/Qwen3.6-35B-A3B`** (`UD-IQ4_XS`) | `OFFICIAL` | `142.50 ->` **`219.75`** | **`1.542x`** | `1.234` (`-36.8%`) | `61.9%` | **`DFlash2`: `273.42` (`1.625x`, `-41.1% J/tok`)**; Patch `22` `+0.85%` |
| **`Inkling-2-Mini-48L`** (`UD-IQ4_XS`) | `OFFICIAL` | `60.09 ->` **`133.56`** | **`2.223x`** | `2.011` (`-54.5%`) | `56.9%` | Patch `23` `F16 138.76 t/s`, `d=2048 +3.83%`, `0/0` NaNs |
| **`Qwen/Qwen3.8-27B`** (`UD-Q4_K_XL`) | `OFFICIAL` | `41.35 ->` **`46.31`** | **`1.120x`** | `6.263` (`-11.1%`) | **`88.2%`** | **`MTP K=6 d2t`: `100.50` (`1.362x`, cold `106.92`, edit `137.70`)**; `-cts f16` `46.52` (`-72 MiB`) |

> **Opt-In Lossless `d2t` Draft-Vocab Sidecar (Patch `25b`):** Build a `40K` byte-exact draft `lm_head` sidecar (`6.06x` smaller head, `0%` target quality loss) via `python3 patches/build_d2t_sidecar.py --src-gguf /path/to/model.gguf --out-gguf /path/to/d2t_40k.gguf --draft-vocab 40960 --counts-json /path/to/counts.json` and pass `ORION_MTP_DRAFT_VOCAB_GGUF=/path/to/d2t_40k.gguf` at `llama-server` launch.

![RTX 3090 rooflab v0.6.0 9-Model Throughput & STREAM Table](../assets/figures/rtx3090_model_comparison_table.png)

![RTX 3090 rooflab v0.6.0 Speedup vs Stock Baseline](../assets/figures/rtx3090_vs_stock_baseline_table.png)

- **Reports:** [v060_final_rtx3090_cumulative_report.json](../data/v060_final_rtx3090_cumulative_report.json) (`v0.6.0` `15/15` counterbalanced `AB/BA` + `J/tok`), [rooflab_wave5_final_9model_audit.json](../data/rooflab_wave5_final_9model_audit.json), [w5_context_ladder.json](../data/w5_context_ladder.json), [w5_live_concurrency.json](../data/w5_live_concurrency.json), [w5_final_spec_showdown.json](../data/w5_final_spec_showdown.json), [qwen38_35b_spec_round_anatomy.json](../data/qwen38_35b_spec_round_anatomy.json).
- **Track A Full TBO & `ncu`/SASS QA (`rooflab v0.5.0` `00..20`):** [wave5_full_tbo_21097.json](../data/wave5_full_tbo_21097.json) (`21,095/21,097` PASS across `156` unique ops + `test-spec-k-controller` & `test-spec-v2-tree` PASS; only 2 upstream `GATED_DELTA_NET K=5` failures matching Stock `82/84` -> **`0 / 21,097` patchset regressions**) and [ncu_wave5_warp_stall_audit.json](../data/ncu_wave5_warp_stall_audit.json) (`ERR_NVGPUCTRPERM` under containerized host `NVreg_RestrictProfilingToAdminUsers=1`, automatically captured with `sm_89` `rooflab cuda-bench sass-audit` fallback across all `17` custom TUs / `654` kernels).

---

## Runtime Kill-Switches (Zero Rebuild A/B Bisection)

Every kernel and host-loop optimization above can be toggled at launch time via the compiled C++ `ORION_*` runtime environment flags:

- `ORION_DISABLE_QK_SUBWARP16=1` / `ORION_DISABLE_D512_Q80_FATTN=1`: Disable `subwarp16` MMVQ or `D=512` `Q8_0` `128K` FlashAttention-Vec.
- `ORION_DISABLE_BUNDLE_F=1` (or `F1_NORM_Q8`, `F2_POSTNORM_JOIN`, `F3_OCC_TUNE`): Disable Bundle F Prong 1 graph fusions.
- `ORION_DISABLE_G4_MEGA=1` / `ORION_DISABLE_G4_STAGE1_GRAPH=1` / `ORION_DISABLE_G4_S2_SOA128=1` / `ORION_DISABLE_G4_V12=1` / `ORION_G4_MEGA_FORCE=1`: Control Gemma-4 Stage-1/Stage-2 megakernel paths.
- `ORION_DISABLE_LFM25_MEGA=1` / `ORION_DISABLE_LFM25_MOE_COOP=1` / `ORION_DISABLE_LFM25_DENSE_FFN=1`: Bisect Patch `09` `LFM2.5-24B` cooperative MoE and fused ShortConv/FFN kernels.
- `ORION_DISABLE_SERVER_HOST_GAP=1`: Revert `llama-server` Lazy-Wake overlap and single-token fast paths.
- `ORION_DISABLE_SOA128=1` / `ORION_SOA128_FULL=1`: Control `Q4_0` `SoA-128` in-place repacked layout + zero-unpack `MMQ`/`mmq-few`.
- `ORION_DISABLE_MOE_REDUCE8=1`: Disable Patch `02` grouped MoE `B>=2` verification reduction.
- `ORION_DISABLE_SAM_PLD=1` / `ORION_SPEC_CONF_DYNK`: Toggle Patch `03` SAM prompt lookup and confidence-gated dynamic K.
- `ORION_DISABLE_INKLING_W4C=1` (master Patch `10` switch) + `ORION_DISABLE_INKLING_{NVFP4_SOA,LOOP_SWA,QKV_PREP,WO_SUPER,MOE_SUPER,NORM_ROUTER,SUPER_QGRKV,RES_MIX_FUSE,DIRECT_GR,FA_FAST,...}=1` + Patch `04` `ORION_DISABLE_INKLING_{OPT,MOE,CTRL,UGEMV,RELSUB,NORM_GEMV,BF16_MM}=1`: Bisect `Inkling-2-Mini` 48L kernels.
- `ORION_DISABLE_QWEN35_W4D=1` / `ORION_DISABLE_QWEN35_FUSE=1` / `ORION_DISABLE_QWEN35_SOA32=1` / `ORION_DISABLE_IQ3S_SM86=1`: Bisect Patches `05` & `11` Qwen3.x `SoA-32` + `GDN` super-fusion.
- `ORION_DISABLE_WAVE4E=1`: Disable Patch `12` `Gemma-4-E2B`/`E4B` zero-barrier modular PLE + 64-thr `SoA-128` GLU kernels.
- `ORION_DISABLE_QKV_PREP=1` / `ORION_DISABLE_FA_SHORT=1`: Disable Patch `07` `F16` `QKV_PREP` and short-ctx `F16` FlashAttention.
- `ORION_DISABLE_QKV_PREP_Q8=1` / `ORION_DISABLE_FA_SHORT_Q8=1` / `ORION_DISABLE_FA_SHORT_Q8_FWHT=1` / `ORION_DISABLE_PURE_ARGMAX_TOPO_FIX=1`: Bisect Patch `08` `Q8_0` FWHT `QKV_PREP`, `FA_SHORT_Q8`, and `Chandra-OCR-2` multi-ubatch topology fix.
- `ORION_DISABLE_QWEN4B_W5=1` / `ORION_DISABLE_SOA32_VERIFY_W5=1` / `ORION_DISABLE_G4_W5=1` / `ORION_DISABLE_INKLING_W5=1` / `ORION_DISABLE_QWEN_W5_P18=1` / `ORION_DISABLE_SOA128_VERIFY_W5=1` / `ORION_DISABLE_W5_P20=1`: Bisect Patches `14..20` individually (see [ROLLBACK_AND_RELEASE_RUNBOOK.md](ROLLBACK_AND_RELEASE_RUNBOOK.md)).
- `ORION_DISABLE_GDN_W6=1` / `ORION_GDN_STATE_F16=1` / `ORION_DISABLE_SOA32_W6=1` / `ORION_DISABLE_INKLING_W6=1` / `ORION_DISABLE_G4_PLE_W6=1` / `ORION_DISABLE_W6_LABD=1` / `ORION_DISABLE_DFLASH2_TREE=1` / `ORION_MTP_DRAFT_VOCAB_GGUF=<path>` / `ORION_DISABLE_MTP_DRAFT_VOCAB=1` / `ORION_DISABLE_Q8_MQ_FATTN=1` / `ORION_DISABLE_W6_GPU_SAMPLER=1`: Control or bisect all `8` `v0.6.0` patches (`22..26`) at zero rebuild cost.
- `ORION_DISABLE_R2_SM86=1`: Recommended `sm_86` workaround flag kept on RTX 3090 runs.
