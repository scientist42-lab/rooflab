# ADR-004: Lock-Free SM-Wave Loops, Chain Fusion, and Disproven Silicon Traps

- **Status:** Accepted
- **Date:** 2026-12-02
- **Related:** [BUNDLES_E_F_AND_ATLAS_V3.md](../BUNDLES_E_F_AND_ATLAS_V3.md), [LAYER_MODEL.md](../LAYER_MODEL.md), [rooflab/known_falsifications.json](../../rooflab/known_falsifications.json)

## Context

On RTX 3090 (`sm_86`, `82` SMs, `6.0 MiB` L2), `ORION_CUDA_PROFILE=2` autopsies revealed two structural causes of sub-90% STREAM efficiency across sparse-MoE and looped models:
1. **Launch-Overhead Domination:** Per-token graphs issue `200` (`Gemma-4-26B`), `~950` (`Qwen3.8-35B`), or `1,918` (`Inkling-2-Mini 48L`) tiny GPU nodes, costing `0.895-1.02 us` per CUDA Graph node.
2. **SM Tail-Wave Cliffs:** Grids of `88 = 82 + 6` (`Wo`) or `256 = 246 + 10` (`QKV`) spill a handful of blocks into an extra scheduling wave across `82` SMs.

Multiple standard GPU folklore heuristics (`ld.global.cg`, `MaxL1` shared-memory carveouts, Ampere L2 persistence pinning, `__nanosleep` grid barriers, and single-launch persistent megakernels) were benchmarked directly on `sm_86` silicon during Phase 7 (`#1231`, `#1266`, Bundle H.2) and proved harmful.

## Decision

1. **Prefer Lock-Free `k * n_SMs` Persistent Row-Strided Loops Over Atomic Split-K:** Balance wave-cliff grids cleanly to exact multiples of `sm_count` (`328 = 4 * 82` CTAs for `QKV` on RTX 3090, `0` atomics, `0` spills) rather than adding atomic split-K reductions that increase L2 write traffic and variance.
2. **Prefer Whole-Chain Block Fusion Over Single-Op Tweaks or 1-Launch Full-Layer Megakernels:** Collapse sequential small ops (`RMS_NORM + MUL + Q8_1`, `QKV_PREP`, `GDN_DIRECT` + `CONV_DIRECT`, `Inkling` `NVFP4`/ctrl chains, and Stage-1 `V12` `5`-kernel `<= 40`-reg `100%`-occ `P0..P4` with full `30/30` absorption) inside CUDA Graphs rather than forcing a single global-barrier persistent kernel per layer.
3. **Hard-Ban Empirically Disproven `sm_86` Silicon Traps (Registered in `rooflab` Falsification Ledger):**
   - **NO `ld.global.cg ::: memory` on `sm_86`:** Halves RTX 3090 bandwidth (`774 -> 387 GB/s`, `1,005.57` vs `502.78 us` = `2.00x` slowdown).
   - **NO `MaxL1` Carveout on Occupancy-Sensitive GEMV/Mega Kernels:** Drops occupancy `6 -> 4` blocks/SM (`1,779.71 -> 2,000.90 us`, `-11.1%`).
   - **NO Ampere `3.5 MB` L2 Persistence Pinning (`cudaAccessPropertyPersisting`) on `6 MiB` L2:** Regresses `+14.3 us` because `< 500 KB` scratch is already L2-resident (contrast: `L2_l2_persisting_pinning` remains `REGIME_BOUND` and flips to `GO` only on large-L2 GPUs such as `sm_120` `128-193 MB`).
   - **NO `__nanosleep(32/64)` Inside Persistent Grid Barriers:** Minimum Ampere sleep granularity (`~1-2 us`/barrier) regresses Stage-2 by `-34 t/s` and Stage-1 persist by `-5.6 t/s`.
   - **NO 1-CTA Non-Cooperative Norms or 1-Launch Persistent Stage-1:** Single-SM serialization loses `-6.5..-11.8 t/s` vs `11`-CTA cooperative `P0`/`P4`, and 3 global barriers with `249` spinning CTAs lose `+12.5 us/layer` (`227.37` vs `261.68 t/s`) vs 5-launch `100%`-occupancy CUDA Graph replay.
4. **Strict Allocator Lifetime Pinning on Graph-Skip Fusions:** Whenever a fusion skips an intermediate copy (such as `GDN_DIRECT` skipping `GET_ROWS(cache_s_l38, rs_s_copy)`), it MUST verify non-overlapping buffer ranges across intermediate nodes AND register explicit `add_alloc_dep(root_tensor(ids), nd)` in `ggml_backend_cuda_graph_optimize` so `ggml_gallocr` cannot recycle index/state buffers early.

## Alternatives Considered

### Alternative 1: Single-Launch Persistent Megakernel (`k_g4_s1v12_persist_soa128`)
- **Pros:** Eliminates 4 inter-kernel graph launches per layer.
- **Cons:** Measured `227.37 t/s` vs `261.68 t/s` for 5-launch Stage-1 `V12` (`-34.3 t/s`, `+12.5 us/layer`) due to 3 global grid barriers, `249` spinning CTAs during `P0`, and `ld.cg` L1 bypass across intermediates.
- **Rejected:** Reverted before staging; 5-launch `<= 40`-reg `100%`-occ Stage-1 `V12` inside CUDA Graph is strictly faster and composable with Slice `07`/`08`.

### Alternative 2: 352-CTA 4-Warp Split-K `Wo` (`k_soa128_wo_t8_splitk`)
- **Pros:** Increases CTA count on `Wo` (`88 -> 352` CTAs).
- **Cons:** Added L2 `X_q8` replication and SMEM reduction overhead with zero net speedup (`262.03` vs `262.20 t/s` F16; `232.66` vs `233.34 t/s` Q8_0).
- **Rejected:** Reverted to clean `k_soa128_mmvq_t8`.

### Alternative 3: Stage-2 Zero-Barrier `QKV_PREP + FA_SHORT_Q8` Super-Fusion (`B == 1`)
- **Pros:** Cuts graph ops further (`159 -> 129`) with `0.00e+00` parity and `0` spills.
- **Cons:** Measured slower at every depth (`269.07` vs `273.62 t/s` @ `d=0`, `255.01` vs `259.97` @ `d=512`, `3,550.2` vs `3,493.9 us`) due to redundant `Q` prep across `nsplits` CTAs and `72-112` register occupancy pressure.
- **Rejected:** Reverted before staging Patch `08`.

## Consequences

- **Positive:** Every silicon trap is machine-checked by `rooflab discover` and `rooflab falsification_ledger`, preventing repeat regressions across human and AI sessions.
- **Positive:** Explicit `ggml_gallocr` `add_alloc_dep` discipline resolved the subtle Layer-38 state-index aliasing bug cleanly across all Qwen3.x hybrid GDN models.
- **Negative / Trade-off:** Optimal fusion boundaries are hardware-regime dependent (tagged `REGIME_BOUND`, never hardcoded universally) and must be re-checked when moving across major L2/SM transitions (`sm_86 -> sm_120`).
