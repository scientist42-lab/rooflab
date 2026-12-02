# ADR-005: Short-Context Wide-CTA and Long-Context FlashAttention Dispatch

- **Status:** Accepted
- **Date:** 2026-12-02
- **Related:** [BUNDLES_E_F_AND_ATLAS_V3.md](../BUNDLES_E_F_AND_ATLAS_V3.md), [RTX3090_PRESETS.md](../RTX3090_PRESETS.md), [ADR-001](ADR-001-zero-quality-loss-invariant.md)

## Context

`ORION_CUDA_PROFILE=2` autopsies exposed a severe regime split in `llama.cpp`'s upstream `FLASH_ATTN_EXT` dispatch on Ampere through Blackwell GPUs (`82..188` SMs):
1. **Short-Context CTA Starvation (`n_kv <= 256` F16, `n_kv < 4096` Q8_0):** Upstream `fattn.cu:753` routes `F16` KV on Ampere to `fattn_mma_f16`, launching only `8` SWA CTAs or `2` Global CTAs across `82` SMs (`603.65 us`, `96.51 GB/s`), while `Q8_0` KV with Hadamard rotation (`FWHT`) incurred a `626 us/tok` gap vs `F16` (`399` vs `159` graph ops per token).
2. **Long-Context Scratch Overhead (`n_kv >= 4096`, `D=512`, `Q8_0`):** Above `4096` tokens (exceeding RTX 3090 `6 MiB` L2), `fattn_mma_f16` dequantizes `Q8_0` KV to FP16 scratch (`92.160 us` vs `66.560 us` direct `Q8_0` read).
3. **1-ULP MoE Router Sensitivity in `QKV_PREP`:** During Slice `07` (`wave2_07_qkv_prep_fa_short_f16.patch`) parity testing, an initial `<128>` `float4`-reduction `QKV_PREP` prototype matched single-op reference within `3.8e-6..4.9e-4`, yet induced `0.14..2.79` downstream logprob divergence on long `Gemma-4-26B` generations because `1-ULP` boundary shifts flipped discrete 128-expert Top-8 router decisions.

## Decision

1. **Three-Regime FlashAttention Dispatch:**
   - **Short-Context `F16` KV (`wave2_07_qkv_prep_fa_short_f16.patch`):** Dispatch `n_kv <= 256`, `n_tok <= 4`, `D in {256, 512}` to wide-CTA `k_orion_fa_short_1pass` (`n_kv <= 128 || n_tok >= 2`) and `GQA=1` split-K `k_orion_fa_short_sk_p1` + `combine` (`128 < n_kv <= 256 && n_tok == 1`, `~80` CTAs across 82 SMs), yielding cleanly to `fattn_mma_f16` above `n_kv = 256`.
   - **Short-Context `Q8_0` KV + Fused Inverse V-FWHT (`wave4b_08_q8_fa_short_chandra_fix.patch`):** Dispatch `D in {256, 512}`, `n_kv < 4096`, `B <= (n_kv > 128 ? 4 : 8)` to `fattn-short-q8.cuh` (`1pass <= 64`, GQA-grouped split-K `64 < n_kv < 4096`) with fused inverse V-Hadamard epilogue and 8-warp padded-SMEM (`16 x 33`) block FWHT inside `QKV_PREP_Q8` (`0 ULP` vs `fwht.cu`, `30/30` layers via race-free `8 KiB` alias snapshot).
   - **Long-Context `Q8_0` KV (`patches/bundle_e_q4k_d512.patch`):** Strictly preserve `flash_attn_ext_vec_d512_q80_evolved` at `B == 1 && K->ne[1] >= 4096` (`1.3846x` over `MMA_F16`). At `32K` on `Gemma-4-26B`, both compose seamlessly: 25 SWA layers (`n_kv = 1024`) run `FA_SHORT_Q8` while 5 Full layers run Bundle E's `D=512` `Q8_0` kernel, lifting `32K` to `192.67 t/s` (`+67.4%` vs Stock on RTX 3090; `312.49 t/s` `+41.4%` and `128K 216.62 t/s` `+84.0%` on RTX 5090).
2. **Match Upstream `<256>` Reduction Trees for Bit-Exact MoE Parity:** Standardize `k_orion_qkv_prep_f32<256>` and `k_orion_qkv_prep_q8_fwht<256>` on identical `<256>` scalar `block_reduce<SUM, 256>` (Q/K) and 4-warp `block_reduce_policy` (V) trees matching upstream `norm.cu`, eliminating MoE router boundary flips (`max_lp_diff = 0.00e+00` across `1,523/1,523` `F16` tokens and `384/384` `Q8_0` tokens).

## Alternatives Considered

### Alternative 1: Single Unified `fattn-vec` Kernel Across All `n_kv` and `B`
- **Pros:** Simpler dispatch table with one code path.
- **Cons:** At `B >= 5` and `n_kv > 128` (MTP verify), scalar/subwarp `fattn-vec` loses to Tensor Core `fattn_mma_f16`; conversely, using `fattn_mma_f16` at `B=1, n_kv <= 256` starves SMs (`2-8` CTAs) and at `B=1, n_kv >= 4096` wastes memory traffic on FP16 scratch.
- **Rejected:** Empirically measured crossovers require regime-gated dispatch (`n_kv`, `B`, `D`, `kv_type`).

### Alternative 2: `<128>` `float4` Reduction in `QKV_PREP`
- **Pros:** Fewer threads per CTA (`128` vs `256`).
- **Cons:** Changed 1-ULP FP32 sum order relative to upstream `norm.cu`, flipping Top-8 MoE router choices (`max_lp_diff` up to `2.79`).
- **Rejected:** Replaced by `<256>` upstream-matched reduction (`0.00e+00` parity, `39-40` regs, `0` spills).

### Alternative 3: Single-Warp `N=256/512` Hadamard Transform Inside `QKV_PREP_Q8`
- **Pros:** Zero SMEM bank-conflict padding needed.
- **Cons:** Leaves 7 of 8 warps idle inside each 256-thread CTA during `Q`/`K`/`V` rotation.
- **Rejected:** Replaced by 8-warp padded-SMEM (`16 x 33`) parallel block FWHT (`0 ULP` with `fwht.cu`).

## Consequences

- **Positive:** Eliminates `100%` of the `626 us/tok` `Q8_0` vs `F16` decode penalty on `Gemma-4-26B` (`273.98 t/s` live `Q8_0` on RTX 3090, `440.71 t/s` on RTX 5090), cutting KV VRAM in half while matching or beating `F16` speed.
- **Positive:** Transfers directly to sibling models (`Gemma-4-E4B Q8_0 +10.61%` on RTX 3090, `+26.89%` on RTX 5090) with `5,864/5,864` `test-backend-ops` PASS and `0` spills across `sm_80/86/89/90/120`.
- **Negative / Trade-off:** Dispatch thresholds (`ORION_FA_SHORT_MAX_KV`, `ORION_FA_SHORT_Q8_MAX_B_SHORT/LONG`) add tunable knobs; all remain runtime-overridable and disableable via `ORION_DISABLE_FA_SHORT*` / `ORION_DISABLE_QKV_PREP*`.
