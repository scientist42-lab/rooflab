# `rooflab` Rollback, Kill-Switch & Release Verification Runbook

> **Scope & Operational Contract:** Implements the pre-launch and post-launch release discipline for **rooflab** and its `llama.cpp` CUDA/speculative patchset (`patches/ 00..26`, `rooflab v0.6.0`), aligned with [CONSTRAINTS.md](../CONSTRAINTS.md), [ADR-001](decisions/ADR-001-zero-quality-loss-invariant.md), [ADR-006](decisions/ADR-006-lossless-speculative-decoding-and-dynk-policy.md), and [ADR-008](decisions/ADR-008-kill-switches-and-counterbalanced-gating.md). Every optimization ships with a zero-recompile compiled C++ runtime `ORION_DISABLE_*` kill-switch (`< 60 s` mitigation; the `ORION_*` prefix is the compiled C++ environment-variable namespace in the CUDA patchset) and a clean reverse-patch path (`< 5 min` `git apply -R`).

> **Model Provenance Notice:** Throughout this runbook, `Qwen/Qwen3.8-27B` (`Qwen3.8-27B-UD-Q4_K_XL`) and `Qwen/Qwen3.6-35B-A3B` (`Qwen3.6-35B-A3B-UD-IQ4_XS`) are official Alibaba Qwen releases, whereas `empero-ai/Qwen3.8-35B-A3B-Distill` (`Qwen3.8-35B-A3B-IQ3_M`, community SFT/distillation on `Qwen/Qwen3.6-35B-A3B`) and `empero-ai/Qwen3.8-4B-Distill` (`Qwen3.8-4B-Q4_K_M`, community distillation into `Qwen3.5-4B`) are community post-trained distillations, NOT official Alibaba Qwen releases.

---

## 1. Complete Feature-Flag Kill-Switch Matrix (`00..26`)

All compiled C++ `ORION_DISABLE_*` flags default to **`0` (optimization enabled)** unless explicitly marked otherwise below. Setting any flag to `1` immediately bypasses that optimization path at process start with **zero recompilation** (`< 60 s` rollback).

### 1.1 Base Patch Buckets, Bundle E & Bundle F (`01..06`, `bundle_e`, `bundle_f`)

| Patch / Subsystem | Kill-Switch(es) | Default | Affected Models / Backends | `< 1 min` Rollback Env |
| :--- | :--- | :---: | :--- | :--- |
| `01_cuda_kernels.patch` (RTX 3090 `R1..R8`, P52 `M6/M6b/M6c/M7/M9`, `W3/W5`) | `ORION_DISABLE_R1_SM86`, `ORION_DISABLE_R2_SM86`, `ORION_DISABLE_R3_SM86`, `ORION_DISABLE_R5_SM86`, `ORION_DISABLE_R6_SM86`, `ORION_DISABLE_R7_SM86`, `ORION_DISABLE_R8_SM86`, `ORION_DISABLE_M6_Q40_MMVQ`, `ORION_DISABLE_M6B_Q80_MMVQ`, `ORION_DISABLE_M6C_QK_MMVQ`, `ORION_DISABLE_M7_TOPK_NORM_EPS`, `ORION_DISABLE_M9_TAILWAVE`, `ORION_DISABLE_W3_FATTN_VEC_D512`, `ORION_DISABLE_V1_CUDA_GRAPH` | `0` *(Note: set `ORION_DISABLE_R2_SM86=1` on RTX 3090 production launches)* | All CUDA `sm_61` / `sm_80+` models | `ORION_DISABLE_R1_SM86=1 ORION_DISABLE_R2_SM86=1 ORION_DISABLE_M6_Q40_MMVQ=1` |
| `02_cpu_avx2_kernels.patch` (AVX2 / Zen CPU kernels) | `ORION_DISABLE_Q1_AVX2`, `ORION_DISABLE_S2_GATE_UP_FUSE`, `ORION_DISABLE_CPU_MOE_FUSE`, `ORION_DISABLE_CPU_FA_Q8`, `ORION_DISABLE_CPU_FA_Q8_D256`, `ORION_DISABLE_CPU_FA_CONTIG`, `ORION_DISABLE_K3_FA`, `ORION_DISABLE_M7_EXPERT_FUSE`, `ORION_DISABLE_M7_OMP_BARRIER`, `ORION_DISABLE_M12_DDR4`, `ORION_DISABLE_NVFP4_4ROW`, `ORION_DISABLE_NVFP4_LOHI`, `ORION_DISABLE_R1_Q40_OPT`, `ORION_DISABLE_V6_CPU_FUSE`, `ORION_DISABLE_W5_LONGCTX_SPLITKV` | `0` | Hybrid CPU/GPU & CPU-only inference | `ORION_DISABLE_Q1_AVX2=1 ORION_DISABLE_CPU_MOE_FUSE=1 ORION_DISABLE_CPU_FA_Q8=1` |
| `03_speculative_and_models.patch` & `04_memory_moe_context.patch` | `ORION_DISABLE_W1_NGRAM_RS_ROLLBACK`, `ORION_DISABLE_W1_REPLAYSSM`, `ORION_DISABLE_W3_DYNAMIC_K`, `ORION_DISABLE_W3_DFLY`, `ORION_DISABLE_W3_ROUTER_F32`, `ORION_DISABLE_W4_MOE_ADMISSION_GUARD`, `ORION_DISABLE_W4_HOST_GAP_OPT`, `ORION_DISABLE_W5_PENALTY_OPT`, `ORION_DISABLE_W8_ASYNC_PIPESPEC`, `ORION_DISABLE_W14_LORA_DRAFT`, `ORION_DISABLE_NGRAM_SUFFIX`, `ORION_DISABLE_DEFERRED_MOE_UPLOAD`, `ORION_DISABLE_SHARED_EXPERT_OVERLAP` | `0` *(Tip: set `ORION_DISABLE_W3_DYNAMIC_K=1` for fixed `K=6` DFlash/DSpark sweeps)* | All speculative & hybrid MoE models | `ORION_DISABLE_W3_DYNAMIC_K=1 ORION_DISABLE_W4_MOE_ADMISSION_GUARD=1 ORION_DISABLE_W8_ASYNC_PIPESPEC=1` |
| `bundle_e_q4k_d512.patch` (`subwarp16` MMVQ + `D=512` `Q8_0` FA) | `ORION_DISABLE_QK_SUBWARP16`, `ORION_DISABLE_D512_Q80_FATTN` | `0` | `Q4_K`/`Q5_K`/`IQ4_XS` models; `Gemma-4-26B` `D=512` `Q8_0` (`n_kv >= 4096`) | `ORION_DISABLE_QK_SUBWARP16=1 ORION_DISABLE_D512_Q80_FATTN=1` |
| `bundle_f_01..03` (Fused Norm+Q8_1, Server Host-Gap, Stage-1 V9) | `ORION_DISABLE_BUNDLE_F`, `ORION_DISABLE_F1_NORM_Q8`, `ORION_DISABLE_F2_POSTNORM_JOIN`, `ORION_DISABLE_F3_OCC_TUNE`, `ORION_DISABLE_SERVER_HOST_GAP`, `ORION_DISABLE_G4_STAGE1_GRAPH`, `ORION_DISABLE_G4_MEGA` | `0` | All `sm_80+` models, `llama-server`, `Gemma-4-26B` | `ORION_DISABLE_BUNDLE_F=1 ORION_DISABLE_SERVER_HOST_GAP=1 ORION_DISABLE_G4_MEGA=1` |

### 1.2 Core CUDA Patchset Increments (`00..12`)

| Patch ID & File | Kill-Switch(es) | Default | Affected Models | `< 1 min` Rollback Env |
| :--- | :--- | :---: | :--- | :--- |
| `00` (`bundle_g_00_f2_alias_guard.patch`) | Guarded under `ORION_DISABLE_F2_POSTNORM_JOIN` / `ORION_DISABLE_BUNDLE_F` | `0` (guard always active) | All `sm_80..sm_120` models (`F2` aliasing safety) | `ORION_DISABLE_F2_POSTNORM_JOIN=1` |
| `01` (`bundle_g_01_stage2_persistent_wq_mega.patch`) | `ORION_DISABLE_G4_MEGA`, `ORION_G4_STAGE1_MODE` | `0` | `Gemma-4-26B-A4B`, `lm_head` monotonic argmax | `ORION_DISABLE_G4_MEGA=1` |
| `02` (`bundle_g_02_moe_verify_grouped_b4_12.patch`) | Guarded under `ORION_DISABLE_BUNDLE_F` / MoE grouped path | `0` | Sparse MoE verify (`B >= 2`) | `ORION_DISABLE_BUNDLE_F=1` |
| `03` (`bundle_g_03_spec_v2_suffix_dynk_tree.patch`) | `ORION_DISABLE_SAM_PLD`, `ORION_DISABLE_NGRAM_SUFFIX`, `ORION_DISABLE_GPU_SAMPLING`, `ORION_SPEC_CONF_DYNK` | `ORION_DISABLE_*=0`; `ORION_SPEC_CONF_DYNK=0` *(since Patch 13)* | All speculative presets (`SAM`, `MTP`, `DFlash`, `Tree8/12`) | `ORION_DISABLE_SAM_PLD=1 ORION_SPEC_CONF_DYNK=0` |
| `04` (`bundle_g_04_inkling_48l_opt.patch`) | `ORION_DISABLE_INKLING_OPT` (master), `ORION_DISABLE_INKLING_{MOE,CTRL,BF16_MM,NORM_GEMV,RELSUB,UGEMV}`, `ORION_DISABLE_F1_SIDE_MIXED` | `0` | `Inkling-2-Mini` (48L looped MoE) | `ORION_DISABLE_INKLING_OPT=1` |
| `05` (`wave3_05_qwen38_35b_iq3m_gdn.patch`) | `ORION_DISABLE_QWEN35_SOA32`, `ORION_DISABLE_QWEN35_FUSE`, `ORION_DISABLE_IQ3S_SM86` | `0` | `empero-ai/Qwen3.8-35B-A3B-Distill`, `Qwen/Qwen3.6-35B-A3B`, `Qwen/Qwen3.8-27B` | `ORION_DISABLE_QWEN35_SOA32=1 ORION_DISABLE_QWEN35_FUSE=1 ORION_DISABLE_IQ3S_SM86=1` |
| `06` + `06b` (`bundle_h_06` + `bundle_h_06b`) | `ORION_DISABLE_SOA128`, `ORION_DISABLE_G4_S2_SOA128` | `0` | `Q4_0` `SoA-128` models (`Gemma-4-26B`, `Gemma-4-E2B/E4B`, `LFM2.5-24B`) | `ORION_DISABLE_SOA128=1 ORION_DISABLE_G4_S2_SOA128=1` |
| `07` (`wave2_07_qkv_prep_fa_short_f16.patch`) | `ORION_DISABLE_QKV_PREP`, `ORION_DISABLE_FA_SHORT` | `0` | `Gemma-4-26B`, `Gemma-4-E2B/E4B`, `F16` KV (`n_kv <= 256`) | `ORION_DISABLE_QKV_PREP=1 ORION_DISABLE_FA_SHORT=1` |
| `08` (`wave4b_08_q8_fa_short_chandra_fix.patch`) | `ORION_DISABLE_QKV_PREP_Q8`, `ORION_DISABLE_FA_SHORT_Q8`, `ORION_DISABLE_FA_SHORT_Q8_FWHT`, `ORION_DISABLE_PURE_ARGMAX_TOPO_FIX` | `0` | `Gemma-4-26B`/`E4B` `Q8_0` KV (`n_kv < 4096`), `Chandra-OCR-2` | `ORION_DISABLE_QKV_PREP_Q8=1 ORION_DISABLE_FA_SHORT_Q8=1 ORION_DISABLE_PURE_ARGMAX_TOPO_FIX=1` |
| `09` (`wave4a_09_lfm25_g4_megakernel.patch`) | `ORION_DISABLE_LFM25_MEGA`, `ORION_DISABLE_LFM25_MOE_COOP`, `ORION_DISABLE_LFM25_DENSE_FFN`, `ORION_DISABLE_G4_V12`, `ORION_DISABLE_MMQ_FEW_Q40` | `0` | `LFM2.5-24B-A2B`, `Gemma-4-26B` Stage-1 V12 | `ORION_DISABLE_LFM25_MEGA=1 ORION_DISABLE_G4_V12=1` |
| `10` (`wave4c_10_inkling_superfusion.patch`) | `ORION_DISABLE_INKLING_W4C` (master) + `ORION_DISABLE_INKLING_{CTRL4,DIRECT_GR,FA_FAST,FA_SINGLE,LOOP_SWA,MOE_SUPER,NORM_ROUTER,NVFP4_SOA,QKV_PREP,RES_MIX_FUSE,SINKS_REL,SUPER_QGRKV,WO_SUPER}` | `0` | `Inkling-2-Mini` (48L looped MoE) | `ORION_DISABLE_INKLING_W4C=1` |
| `11` (`wave4d_11_qwen_gdn_superfusion.patch`) | `ORION_DISABLE_QWEN35_W4D` | `0` | `empero-ai/Qwen3.8-35B-A3B-Distill`, `Qwen/Qwen3.6-35B-A3B`, `Qwen/Qwen3.8-27B` | `ORION_DISABLE_QWEN35_W4D=1` |
| `12` (`wave4e_12_e2b_e4b_soa128.patch`) | `ORION_DISABLE_WAVE4E` | `0` | `Gemma-4-E2B`, `Gemma-4-E4B` | `ORION_DISABLE_WAVE4E=1` |

### 1.3 `rooflab v0.5.0` Feature Flags (`13..20`)

| Patch ID & File | Kill-Switch(es) | Default | Affected Models | `< 1 min` Rollback Env |
| :--- | :--- | :---: | :--- | :--- |
| `13` (`wave5_13_spec_zero_d2h_dflash_tree.patch`) | `ORION_SPEC_CONF_DYNK` (default `0` = OFF per `ADR-006`), `ORION_SPEC_CONF_K_EXPAND` | `ORION_SPEC_CONF_DYNK=0` | All speculative presets; `DFlash+Tree8/12` BFS canonicalization | `ORION_SPEC_CONF_DYNK=0` *(or `--spec-tree-nodes 0` to bypass tree verify)* |
| `14` (`wave5_14_qwen38_4b_soa32.patch`) | `ORION_DISABLE_QWEN4B_W5` | `0` | `empero-ai/Qwen3.8-4B-Distill` (`Q4_K_M`, scoped `0` touch on other 8 models) | `ORION_DISABLE_QWEN4B_W5=1` |
| `15` + `15b` (`wave5_15_cpasync_lop3_verify_soa32.patch` + `15b_wave5_soa32_verify_sblks2.patch`) | `ORION_DISABLE_SOA32_VERIFY_W5` | `0` | `Qwen/Qwen3.8-27B`, `empero-ai/Qwen3.8-35B-A3B-Distill`, `empero-ai/Qwen3.8-4B-Distill` (`B=4..12` verify) | `ORION_DISABLE_SOA32_VERIFY_W5=1` |
| `16` (`16_wave5_g4_26b_sm120_fix.patch`) | `ORION_DISABLE_G4_W5` | `0` | `Gemma-4-26B` (`sm_120` `J=32` `pp512` fix + `nsm >= 120` wide-GPU decode; `sm_86` `k_mega_full_30L` spill fix) | `ORION_DISABLE_G4_W5=1` |
| `17` (`17_wave5_inkling_w5_superfusion.patch`) | `ORION_DISABLE_INKLING_W5` (master), `ORION_DISABLE_INKLING_{Q8_SOA,NVFP4_V4,ROUTER_W5}` | `0` | `Inkling-2-Mini` 48L (`Q8_0` SoA gated strictly on `has_any_nvfp4`) | `ORION_DISABLE_INKLING_W5=1` |
| `18` (`18_wave5_qwen_router_qkv_fusion.patch`) | `ORION_DISABLE_QWEN_W5_P18` | `0` | `empero-ai/Qwen3.8-35B-A3B-Distill`, `Qwen/Qwen3.6-35B-A3B`, `Qwen/Qwen3.8-27B`, `empero-ai/Qwen3.8-4B-Distill` | `ORION_DISABLE_QWEN_W5_P18=1` |
| `19a` (`19a_wave5_spec_gpu_mtp_loop.patch`, **REVERTED - Honest Negative Proof**) | `ORION_DISABLE_MTP_GPU_LOOP`, `ORION_DISABLE_SAM_TREE` | **Not landed (`git apply -R` reverted)** | Live RTX 3090 verification caught a `step >= 1` draft acceptance drop (`Qwen/Qwen3.8-27B` `mlen 4.70 -> 2.17`, `119.73 -> 56.58 t/s`; `Gemma-4-26B` `mlen 2.48 -> 1.72`, `256.06 -> 229.77 t/s`); cleanly reverted before atomic `18+20+16+17` landing | Already reverted (`0` active footprint); if tested experimentally, `ORION_DISABLE_MTP_GPU_LOOP=1 ORION_DISABLE_SAM_TREE=1` |
| `19b` (`19b_wave5_cpasync_lop3_soa128_q40_verify.patch`) | `ORION_DISABLE_SOA128_VERIFY_W5` | `0` | `Q4_0` `SoA-128` verify (`Gemma-4-26B`, `LFM2.5-24B`, `Gemma-4-E2B/E4B`) | `ORION_DISABLE_SOA128_VERIFY_W5=1` |
| `20` (`20_wave5_lfm25_q8_e2b_e4b_occupancy.patch`) | `ORION_DISABLE_W5_P20` | `0` | `LFM2.5-24B` `Q8_0`, `Gemma-4-E2B`, `Gemma-4-E4B` occupancy & RoPE/FA fusion | `ORION_DISABLE_W5_P20=1` |

### 1.3b `rooflab v0.6.0` Feature Flags (`22..26` + Reverted `21`)

| Patch ID & File | Kill-Switch(es) | Default | Affected Models | `< 1 min` Rollback Env |
| :--- | :--- | :---: | :--- | :--- |
| `21` (`21_lfm25_400plus_megakernel`, **REVERTED - Honest Negative Proof**) | None shipped | **Not landed (`git apply -R` reverted)** | Passed `5`-arch `0`-spill `ptxas` and `6/6` exact parity, yet regressed `-1.23%` on `LFM2.5-24B` `Q8_0` KV inside the 38-layer CUDA Graph (`391.04 -> 386.23 t/s`, `5/6` slower); cleanly reverted and excluded from `patches/` | Already reverted (`0` active footprint) |
| `22` (`22_qwen_gdn_sublayer_f16state.patch`) | `ORION_DISABLE_GDN_W6`, `ORION_GDN_STATE_F16`, `ORION_DISABLE_GDN_STATE_F16` | `ORION_DISABLE_GDN_W6=0`; `ORION_GDN_STATE_F16=0` (lossless `F32` state default) | `Qwen/Qwen3.8-27B`, `Qwen/Qwen3.6-35B-A3B`, `empero-ai/Qwen3.8-35B-A3B-Distill`, `empero-ai/Qwen3.8-4B-Distill` | `ORION_DISABLE_GDN_W6=1 ORION_DISABLE_GDN_STATE_F16=1` |
| `22b` (`22b_soa32_qwen_triple_and_grouped_verify.patch`) | `ORION_DISABLE_SOA32_W6` | `0` | `IQ4_XS` / `Q6_K` `SoA-32` + grouped `MUL_MAT_ID` verify (`Qwen/Qwen3.6-35B-A3B`, `empero-ai/Qwen3.8-35B-A3B-Distill`) | `ORION_DISABLE_SOA32_W6=1` |
| `23` (`23_inkling_loop_megakernel.patch`) | `ORION_DISABLE_INKLING_W6` (master), `ORION_DISABLE_INKLING_W6_{CTRL_SOA,FA_WO,ROUTER_TOPK,FUSIONS}` | `0` | `Inkling-2-Mini` 48L looped MoE | `ORION_DISABLE_INKLING_W6=1` |
| `24` (`24_gemma4_e2b_e4b_persistent_mega.patch`) | `ORION_DISABLE_G4_PLE_W6` | `0` | `Gemma-4-E2B`, `Gemma-4-E4B`, `Gemma-4-26B` (`Q8_0` KV) | `ORION_DISABLE_G4_PLE_W6=1` |
| `25a` (`25a_spec_labd_lookup_fusion.patch`) | `ORION_DISABLE_W6_LABD`, `ORION_DISABLE_DFLASH2_TREE` | `0` | Speculative presets (`LABD` lookup+draft fusion, `DFlash2` tree verify) | `ORION_DISABLE_W6_LABD=1 ORION_DISABLE_DFLASH2_TREE=1` |
| `25b` (`25b_mtp_draft_vocab_d2t.patch`) | `ORION_DISABLE_MTP_DRAFT_VOCAB`, `ORION_MTP_DRAFT_VOCAB_GGUF` | Opt-in via `ORION_MTP_DRAFT_VOCAB_GGUF`; kill-switch `0` | `MTP` draft-vocab `d2t` sidecar (`Qwen/Qwen3.8-27B`, `empero-ai/Qwen3.8-35B-A3B-Distill`) | `ORION_DISABLE_MTP_DRAFT_VOCAB=1` |
| `25c` (`25c_direct_q8_mq_fattn_verify.patch`) | `ORION_DISABLE_Q8_MQ_FATTN` | `0` | Direct `Q8_0` KV multi-query FlashAttention verify (`B=4..16`, `Gemma-4-26B`, `Qwen/Qwen3.8-27B`) | `ORION_DISABLE_Q8_MQ_FATTN=1` |
| `26` (`26_gpu_stochastic_sampler_1warp.patch`) | `ORION_DISABLE_W6_GPU_SAMPLER` | `0` | 1-warp GPU-resident stochastic sampler (`temp`, `top_k`, `top_p`, `min_p`, all `-bs` models) | `ORION_DISABLE_W6_GPU_SAMPLER=1` |

### 1.4 One-Shot `< 60 s` Emergency Stock-Equivalence Rollback Command

To bypass ALL custom CUDA, SoA, super-fusion, speculative, and GPU-sampler paths immediately without rebuilding `llama-server`:

```bash
env \
  ORION_DISABLE_R1_SM86=1 ORION_DISABLE_R2_SM86=1 ORION_DISABLE_BUNDLE_F=1 \
  ORION_DISABLE_QK_SUBWARP16=1 ORION_DISABLE_D512_Q80_FATTN=1 \
  ORION_DISABLE_SERVER_HOST_GAP=1 ORION_DISABLE_G4_MEGA=1 ORION_DISABLE_G4_V12=1 \
  ORION_DISABLE_SOA128=1 ORION_DISABLE_G4_S2_SOA128=1 \
  ORION_DISABLE_QKV_PREP=1 ORION_DISABLE_FA_SHORT=1 \
  ORION_DISABLE_QKV_PREP_Q8=1 ORION_DISABLE_FA_SHORT_Q8=1 ORION_DISABLE_PURE_ARGMAX_TOPO_FIX=1 \
  ORION_DISABLE_QWEN35_SOA32=1 ORION_DISABLE_QWEN35_FUSE=1 ORION_DISABLE_IQ3S_SM86=1 ORION_DISABLE_QWEN35_W4D=1 \
  ORION_DISABLE_LFM25_MEGA=1 ORION_DISABLE_INKLING_OPT=1 ORION_DISABLE_INKLING_W4C=1 \
  ORION_DISABLE_WAVE4E=1 ORION_SPEC_CONF_DYNK=0 \
  ORION_DISABLE_QWEN4B_W5=1 ORION_DISABLE_SOA32_VERIFY_W5=1 ORION_DISABLE_G4_W5=1 \
  ORION_DISABLE_INKLING_W5=1 ORION_DISABLE_QWEN_W5_P18=1 \
  ORION_DISABLE_MTP_GPU_LOOP=1 ORION_DISABLE_SAM_TREE=1 \
  ORION_DISABLE_SOA128_VERIFY_W5=1 ORION_DISABLE_W5_P20=1 \
  ORION_DISABLE_GDN_W6=1 ORION_DISABLE_GDN_STATE_F16=1 ORION_DISABLE_SOA32_W6=1 \
  ORION_DISABLE_INKLING_W6=1 ORION_DISABLE_G4_PLE_W6=1 \
  ORION_DISABLE_W6_LABD=1 ORION_DISABLE_DFLASH2_TREE=1 \
  ORION_DISABLE_MTP_DRAFT_VOCAB=1 ORION_DISABLE_Q8_MQ_FATTN=1 ORION_DISABLE_W6_GPU_SAMPLER=1 \
  GGML_VK_VISIBLE_DEVICES="" \
  ./build-sm86/bin/llama-server -dev CUDA0 -sm none -devd CUDA0 -m <model.gguf> --no-backend-sampling
```

---

## 2. Staged Rollout, Error Budget Release Gates & `< 5 min` Patch Revert

### 2.1 Hard Blocking Release Gate Thresholds (GO / NO-GO)

| Gate Domain | Blocking Threshold | Verification Tool | Action on Breach |
| :--- | :--- | :--- | :--- |
| **Memory & Swap Hygiene** | `VmSwap == 0 kB`, `max_host_swap_delta_kb == 0`, VRAM within budget (`<= 23,500 MiB` on 24 GiB RTX 3090) | `rooflab doctor`, `TelemetrySampler`, `bench-api` | Hard **`VOID`**; abort release & enforce `GGML_VK_VISIBLE_DEVICES="" -dev CUDA0 -sm none -devd CUDA0` |
| **Zero-Loss Numerical Parity (`ADR-001`)** | `0` NaN/Inf logits (`0/0` NaNs across `7/7` `564`-prompt suites); greedy `BIT_EXACT` or MoE near-tie `|Delta PPL| <= 0.005` / full-vocab `KLD <=` Stock `-ub` floor; OCR `CER == 0.00%` | `rooflab parity-gate`, `rooflab ocr-bench --max-cer-pct 0.0`, `564`-prompt parity harness | **NO-GO / Rollback immediately** via `ORION_DISABLE_*=1` or `git apply -R` |
| **Unit Op Correctness** | `0` patchset regressions across `test-backend-ops -b CUDA0` (`21,095/21,097` full; only 2 known upstream `GATED_DELTA_NET v_repeat=3 K=5` cases match baseline `e300919`) | `rooflab test-shard` / `test-backend-ops` | Block landing; isolate offending TU & patch |
| **Compiler & SASS Hygiene** | `0 B` stack frame, `0` spill stores/loads across target arches (`sm_80/86/89/90/120`); `0` real `UNINLINED_CALL` ABI stubs | `rooflab cuda-bench sass-audit` (excludes `ptxas 12.8` `CALL.REL.NOINC` warp-shuffle stubs) | Block landing; refactor live ranges / `#pragma unroll 1` cold loops |
| **Statistical & Telemetry Gate** | Counterbalanced `N >= 6 AB/BA`, `p_perm <= 0.03125`, `position_bias_warning = False`, `drift_warning = False`, `confound_warning = False`; `trace_bytes_underreport_warning = False` on profiler checks | `rooflab stats ab`, `correlate_telemetry`, `rooflab bubble-trace --fit-active-bytes` | Reject synthetic wins; re-run thermally stabilized under `flock` |
| **Serving Error Budget (`P95` & `5xx`)** | **`0.00%` HTTP 5xx** across `contract-smoke` & `bench-api` (`c=1,2,4,8`); **`P95` ITL regression `<= +3.0%`** vs stock baseline on any supported model | `rooflab contract-smoke --require-probs`, `rooflab bench-api --cache-mode cold` | Trigger instant `< 60 s` `ORION_DISABLE_*=1` rollback |
| **Repo, Privacy & Ledger Integrity** | `0` integrity findings, `0` privacy/PII/UUID/path findings, `0` em/en-dashes, `rooflab ledger verify ok == true` (`>= 92` entries), `100%` `unittest discover` PASS (`431+` tests, stdlib zero-`numpy` verified) | `scripts/repo_integrity_check.py .`, `scripts/privacy_audit.py .`, `rooflab ledger verify`, `python3 -m unittest discover` | Block git tag / release squash until 0 findings |

### 2.2 Staged Rollout Sequence

1. **Stage 0 (Microbench & Falsification Pre-Flight, `< 5 s`):** Screen hypothesis with `rooflab falsifications check --proposal "..." --strict` (`13` disproven paths) and validate standalone `.cu` microbench (L2-cold, `0` spills, `gridDim.x <= max_blks * n_SMs` for any `grid.sync()`).
2. **Stage 1 (Single-GPU Canary, RTX 3090 `sm_86`):** Apply patch under serial `WRITE LOCK`, incremental build (`--target llama-server llama-bench test-backend-ops`, `25-45 s`), verify `0` spills across `sm_80/86/89/90/120` (`3,885/3,885` verified in [data/wave5_5arch_0spill_audit.json](../data/wave5_5arch_0spill_audit.json)), run targeted `test-backend-ops`, `N=2` quick bench, and `3`-prompt greedy `/v1/chat/completions` exact check (`CUDA0`-only, `VmSwap = 0 kB`).
3. **Stage 2 (Full Gate & Cross-Arch Verification):** Run `N >= 6` counterbalanced `AB/BA` + `100 ms` `TelemetrySampler`, full-vocab KLD / `564`-prompt parity (`7/7` models complete), Track B 9-model Peak Gate ([data/rooflab_wave5_final_9model_audit.json](../data/rooflab_wave5_final_9model_audit.json)), cross-gen validation (`sm_80/86/89/90/120`), and `rooflab bench-api` (`c=1,2,4,8`, [data/w5_live_concurrency.json](../data/w5_live_concurrency.json)).
4. **Stage 3 (Pre-Launch Shipping Audit, Track A Full TBO & Release Squash):** Full 3-auditor Shipping & Launch P0/P1 audit landed (`431/431` PASS, clean wheel smoke PASS, `0` privacy/integrity findings) alongside Track A's full `21,095/21,097` TBO (`0 / 21,097` patchset regressions, [data/wave5_full_tbo_21097.json](../data/wave5_full_tbo_21097.json)) and `17`-TU `sm_89` SASS fallback audit ([data/ncu_wave5_warp_stall_audit.json](../data/ncu_wave5_warp_stall_audit.json); containerized `ncu` hit host `ERR_NVGPUCTRPERM`). All release gates green for squash push.

### 2.3 `< 5 min` Deterministic Source-Level Patch Revert (`git apply -R`)

When a kill-switch isolates a regression to a specific patch, revert cleanly in strict reverse stack order without resetting unrelated landed work:

```bash
# 1. Dry-run reverse check first (zero workspace mutation; exit 0 required)
git -C /path/to/llama.cpp apply -R --check --whitespace=error patches/<target_patch>.patch

# 2. Apply reverse patch (for multi-patch rollback, pop top-down: 26 -> 25c -> 25b -> 25a -> 24 -> 23 -> 22b -> 22 -> 20 -> 19b -> 18 -> 17 -> 16 -> 15b -> 15 -> 14 -> 13)
git -C /path/to/llama.cpp apply -R patches/<target_patch>.patch

# 3. Fast incremental rebuild (~25-45 s via ccache + mold + NVCC --threads 0)
NVCC_PREPEND_FLAGS="--threads 0" cmake --build /path/to/llama.cpp/build-sm86 -j --target llama-server llama-bench

# 4. Re-verify contract-smoke & greedy parity before re-admitting traffic
rooflab contract-smoke --url http://127.0.0.1:8081/v1 --require-probs --json
```

---

## 3. 6-Step Post-Launch Verification Runbook

Run these 6 commands sequentially after every build promotion or configuration rollout. Every step MUST exit `0` (`void == false`, `ok == true`).

### Step 1: Host & Silicon Pre-Flight (`rooflab doctor`)
```bash
rooflab doctor --check-flag ORION_SPEC_CONF_DYNK=0 --kv-dtype q8_0 --json --out post_doctor.json
```
- **Pass Criteria:** `SwapUsed == 0`, no NVIDIA `P2` memory clock clamp (`clk_mem == clk_max_mem`), GDDR6X junction temp `< 95 C` (Field `82`), `falsification_guard == PASS`.

### Step 2: Repository, Privacy & Hash-Chained Ledger Integrity
```bash
rooflab ledger verify ledger/orion_runs.chained.jsonl --min-entries 92 --expect-head "$(tr -d ' \t\r\n' < ledger/HEAD)"
python3 scripts/repo_integrity_check.py .
python3 scripts/privacy_audit.py .
```
- **Pass Criteria:** `ok == true` (`92+` entries matching `ledger/HEAD`), `0` integrity findings, `0` privacy/PII/UUID/path findings.

### Step 3: 5-Second Serving Contract Smoke (`rooflab contract-smoke`)
```bash
rooflab contract-smoke --url http://127.0.0.1:8081/v1 --require-probs --max-total-s 5.0 --json --out post_contract.json
```
- **Pass Criteria:** `all_passed == true` across all `7` covering cases (`ignore_eos`, `n_probs in {0, 1, 20}`, `top_k`, `temperature`, `np=1` & `np=4`), `0` HTTP 500s, `within_time_budget == true`.

### Step 4: Cold-Cache Concurrency & Roofline Sanity (`rooflab bench-api`)
```bash
rooflab bench-api --url http://127.0.0.1:8081/v1 --concurrency 1,2,4,8 --max-tokens 128 --cache-mode cold --json --out post_bench_api.json
```
- **Pass Criteria:** `void == false`, `PREFIX_CACHE_CONTAMINATED` absent, `VmSwap == 0 kB`, `ITL p95` within error budget (`<= +3.0%` vs reference baseline), `0` failed SSE streams.

### Step 5: Telemetry Covariate & Profiler Trace Integrity (`TelemetrySampler` + `bubble-trace`)
```bash
rooflab bubble-trace cuda_profile.jsonl --fit-active-bytes <FIT_ACTIVE_BYTES> --json --out post_bubble.json
rooflab discover --atlas profiles/layer_probe_atlas_v3.json --bubble-trace post_bubble.json --fit-active-bytes <FIT_ACTIVE_BYTES> --json --out post_discover.json
```
- **Pass Criteria:** `TelemetrySampler` (`100 ms` NVML cadence) shows `throttled_sample_count == 0`, `max_vm_swap_kb == 0`, `confound_warning == false`; `bubble-trace` / `discover` reports `trace_bytes_underreport_warning == false` (`trace_to_fit_bytes_ratio >= 0.95`) or flags profiler accounting updates explicitly.

### Step 6: `< 60 s` Kill-Switch Rollback Dry-Run
```bash
# Restart canary server with target patch kill-switch = 1 (example: Patch 19B)
ORION_DISABLE_SOA128_VERIFY_W5=1 ORION_DISABLE_R2_SM86=1 GGML_VK_VISIBLE_DEVICES="" \
  ./build-sm86/bin/llama-server -dev CUDA0 -sm none -devd CUDA0 -m <model.gguf> -bs --port 8081 &

# Confirm clean rollback behavior (< 5 s), then restore default (kill-switch = 0)
rooflab contract-smoke --url http://127.0.0.1:8081/v1 --json
```
- **Pass Criteria:** Server boots cleanly with `VmSwap == 0 kB`, `contract-smoke` passes `7/7`, greedy outputs remain `0` NaNs and bit-identical to reference baseline, and default `ON` mode restores cleanly when the kill-switch is unset.
