# ADR-007: Ozaki-II FP64 Emulation Scope and Roofline Boundary

- **Status:** Accepted
- **Date:** 2026-12-02
- **Related:** [BUNDLES_E_F_AND_ATLAS_V3.md](../BUNDLES_E_F_AND_ATLAS_V3.md), [data/ozaki_fp64_sm_80_sweep.json](../../data/ozaki_fp64_sm_80_sweep.json), [data/ozaki_fp64_sm_89_rtx4090_sweep.json](../../data/ozaki_fp64_sm_89_rtx4090_sweep.json), [data/ozaki_fp64_sm_90_h200_sxm.json](../../data/ozaki_fp64_sm_90_h200_sxm.json), [data/ozaki_fp64_sm_100_b300_sweep.json](../../data/ozaki_fp64_sm_100_b300_sweep.json), [data/ozaki_fp64_sm_120_rtx5090_sweep.json](../../data/ozaki_fp64_sm_120_rtx5090_sweep.json), [data/ozaki_fp64_sm_120_sweep.json](../../data/ozaki_fp64_sm_120_sweep.json)

## Context

Ozaki-II Chinese Remainder Theorem (CRT) emulation decomposes IEEE-754 `FP64` matrix multiplication into `R` pairwise-coprime `INT8` (`IMMA`) Tensor Core slices (`R in {12, 14, 16}`), reconstructing full `FP64` accuracy (`max_rel_error ~ 1.195e-16..3.08e-15`). Because modern consumer and AI-focused Blackwell GPUs ship with `1:64` native FP64 ratios while datacenter Ampere (`A100`) and Hopper (`H200`) ship with full-rate native FP64 Tensor Cores, teams often ask two questions: (1) On which GPUs does Ozaki-II accelerate scientific FP64 GEMMs? (2) Can Ozaki-II help quantized LLM decode?

## Decision

We implement `rooflab cuda-bench ozaki-fp64` as a first-class compute-side diagnostic probe and enforce a strict three-way roofline boundary verified across `6` GPUs (`12`-point sweep `N in {1024, 2048, 4096, 8192} x R in {12, 14, 16}`, `0` spills):

1. **`GO_HPC_FP64_EMULATION` on Reduced-FP64 (`1:64`) Blackwell & Consumer GPUs (`N >= 2048`):**
   - `RTX PRO 6000 Blackwell (sm_120)`: `1.5099 -> 10.2098 TFLOPS` (**`6.7618x`** at `N=8192, R=12`).
   - `RTX 5090 Blackwell (sm_120)`: `1.7574 -> 11.2884 TFLOPS` (**`6.4232x`**, highest absolute emulated FP64).
   - `RTX 4090 Ada (sm_89)`: `1.2223 -> 6.9867 TFLOPS` (**`5.7159x`**).
   - `B300 SXM6 288GB (sm_103)`: `1.0524 -> 4.4029 TFLOPS` (**`4.1837x`**, `max_rel_error = 1.195e-16` even at `N=8192`).
2. **`NO-GO` for HPC FP64 on Full-Rate Native-FP64 Datacenter Silicon (`2/2` confirmed):**
   - `H200 SXM 141GB HBM3e (sm_90)`: `48.59..63.35 TFLOPS` native FP64 (`62.65..63.35 TF` @ `N=8192`) vs `2.13..9.16 TFLOPS` Ozaki (**`0.0439x..0.1462x`** across all 12 points; `max_rel_error = 1.195e-16..3.08e-15`). Native Hopper FP64 Tensor Cores beat INT8 CRT slicing by `6.8x-22.8x`.
   - `A100 SXM4 80GB (sm_80)`: `17.8915 -> 5.3753 TFLOPS` (**`0.3004x`** at `N=8192, R=12`; `0.0887x..0.3004x` across all 12 points). Native `DMMA` FP64 Tensor Cores beat INT8 CRT slicing by `3.3x`.
3. **`NO-GO (HARD_PHYSICS)` for Autoregressive LLM Decode on ALL Architectures:**
   - Single- and small-batch (`B=1..8`) quantized LLM decode operates at arithmetic intensity `I ~ 2 op/byte` and is strictly VRAM-bandwidth bound (`beta_VRAM * Bytes_Bus`). CRT slicing inflates memory traffic and register footprint relative to native `Q4`/`Q8` weight streaming, making Ozaki-II physically counterproductive for LLM decode on every GPU.

## Alternatives Considered

### Alternative 1: Apply Ozaki-II Slicing to Sensitive LLM Attention or Router Layers
- **Pros:** Guarantees ultra-high `FP64` accumulation accuracy on MoE routers or long-context attention.
- **Cons:** Violates memory-bandwidth physics (`12-16x` slice expansion) where standard `FP32` accumulation (`norm.cu`, `router_f32`, `FA_SHORT_Q8`) already achieves bit-exact or `< 1e-6` parity without `FP64` overhead.
- **Rejected:** Permanently gated as `NO-GO (HARD_PHYSICS)` inside `rooflab cuda-bench ozaki-fp64` JSON outputs and `rooflab discover`.

### Alternative 2: Recommend Ozaki-II Universally for All Scientific FP64 Workloads
- **Pros:** Simple rule of thumb.
- **Cons:** Causes a `3.3x` slowdown (`0.30x`) on native-FP64 datacenter GPUs like `A100` (`sm_80`) and slows down small `N <= 1024` matrices where kernel launch and CRT conversion overhead dominate (`0.78x..1.28x`).
- **Rejected:** Probe output explicitly reports per-point `hpc_fp64_verdict` (`GO_HPC_FP64_EMULATION` vs `NO-GO`).

## Consequences

- **Positive:** Provides an empirical, cross-generation decision boundary between compute-side Tensor Core emulation (`4.18x..6.76x` on reduced-FP64 silicon) and memory-bandwidth-bound LLM inference (`rooflab` core scope).
- **Positive:** Prevents misapplying scientific HPC FP64 techniques to LLM decode while giving RTX 4090 / 5090 / PRO 6000 / B300 scientific users a verified multi-TFLOPS FP64 path.
- **Negative / Trade-off:** `R=12` (`80.89` dynamic range bits) hits `3.08e-15` relative error at `N=8192` on `sm_80/89/120` (still IEEE-FP64 accurate); ill-conditioned HPC matrices should step up to `R=14` (`93.39` bits) or `R=16` (`105.6` bits) at modest throughput cost.
