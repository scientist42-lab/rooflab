# ADR-002: Empirical Four-Layer Probing and Telemetry Covariate Control

- **Status:** Accepted
- **Date:** 2026-12-02
- **Related:** [LAYER_MODEL.md](../LAYER_MODEL.md), [BUNDLES_E_F_AND_ATLAS_V3.md](../BUNDLES_E_F_AND_ATLAS_V3.md), [profiles/layer_probe_atlas_v3.json](../../profiles/layer_probe_atlas_v3.json), [profiles/rtx_trilogy_atlas_v3.json](../../profiles/rtx_trilogy_atlas_v3.json)

## Context

Datasheet specifications routinely mislead local LLM kernel engineering. A GPU marketed at `936.2 GB/s` GDDR6X peak (`RTX 3090`) delivers `879.69 GB/s` sustained STREAM at P0 `9751 MHz`, drops to `862.32 GB/s` under Linux CUDA Force-P2 clamping (`9501 MHz`), suffers a `2.88 GB/s` PCIe 3.0 x4 bottleneck (`375.73 us` for `1 MB` logits D2H vs `20.35 us` on RTX 5090 Gen5 x16), and exhibits an L2 bandwidth cliff at `9.754 MB` rather than `6.0 MiB` nominal. Likewise, comparing uncalibrated runs across thermal ramp or GPU boost-clock sag can fabricate `+3%..+8%` synthetic speedups or hide real regressions.

## Decision

1. **Inside-Out 4-Layer Hardware Probing (`rooflab cuda-bench layer-probe`):** Measure target silicon directly across Layers 0 through 3 in `< 5s` (`0` ptxas spills, runtime occupancy-asserted grid barrier `gridDim.x <= max_blks * n_SMs`):
   - **L0 Execution:** `measured_sm_ghz`, `alpha_fma_vs_add_shfl`, `max_co_resident_blocks(regs, smem)`.
   - **L1/L2 Cache Hierarchy:** Three separate load paths (`ldg` L1+L2, `ldcg` L2-only cliff sweep, `ldcs` streaming + 2 MB WS).
   - **L2 VRAM & Synchronization:** Sustained `vram_stream_{ldcg,ldg,ldcs}_gbps`, `cuda_graph_us_per_node`, `atomic_grid_barrier_us`, `threadfence_us`.
   - **L3 Interconnect & Host:** `pcie_d2h_gbps`, `pcie_h2d_gbps`, `pcie_logits_1mb_d2h_us`, link width `current/max`, and `VmSwap`.
2. **Sanitized Multi-Generation Hardware Atlases:** Maintain both the canonical 7-generation datacenter/workstation atlas ([profiles/layer_probe_atlas_v3.json](../../profiles/layer_probe_atlas_v3.json): `sm_75` T4, `sm_80` A100, `sm_86` RTX 3090, `sm_89` L4, `sm_90` H100, `sm_103` B300, `sm_120` RTX PRO 6000) and the companion 3-generation Consumer Flagship RTX Trilogy atlas ([profiles/rtx_trilogy_atlas_v3.json](../../profiles/rtx_trilogy_atlas_v3.json): `RTX 3090 -> RTX 4090 -> RTX 5090`), automatically re-anchoring `rooflab discover` and `rooflab autopilot` ceilings from live measured STREAM rather than datasheet numbers.
3. **Zero-Tax Telemetry & OLS Covariate Control:** Pair hardware probes and `AB/BA` gates with `TelemetrySampler` (`50-100 ms` NVML/sysfs cadence) and `correlate_telemetry` pooled within-arm OLS regression on `(clk_sm_mhz, temp_c)` to flag `confound_warning` whenever boost sag or `SW_POWER_CAP` throttling contaminates raw speedup (`|r| >= 0.65`).

## Alternatives Considered

### Alternative 1: Static Datasheet Roofline Tables Only
- **Pros:** Zero probe time, works without `nvcc` or GPU access.
- **Cons:** Misses PCIe x4 link downgrades, CUDA Force-P2 memory clamps, true L2 bandwidth cliffs (`9.75 MB` vs `95.8 MB` vs `193.6 MB`), and looped multi-pass weight traffic (`Inkling-2-Mini` `48L = 24x2` passes = `3,718.94 MB/tok`).
- **Rejected:** Retained only as a fallback prior (`PRIOR` tag) when a live probe or atlas entry is absent.

### Alternative 2: Heavyweight Nsight Compute (`ncu`) Profiling in Every Gate
- **Pros:** Hardware PMU counters per instruction.
- **Cons:** Slows execution `50x-200x`, requires elevated kernel profiling permissions on many Linux hosts, and perturbs thermal/power state during end-to-end serving gates.
- **Rejected:** Reserved for targeted microkernel investigations; routine gating uses lightweight NVML `TelemetrySampler` + offline `cuobjdump` `sass-audit`.

## Consequences

- **Positive:** Automatically catches P2 clamps (`rooflab doctor`), PCIe x4 D2H walls (`-bs` recommendation), and `SW_POWER_CAP` confounds (as observed on `Tesla T4` and `RTX 3090`).
- **Positive:** Reveals cross-generation architectural shifts quantitatively (`RTX 4090` fastest `0.696 us` grid barrier; `RTX 5090` fastest `0.630 us/node` graph drain and `2,226 GB/s` L1; `B300` `5,664 GB/s` HBM3e and `11,980 GB/s` L2).
- **Negative / Trade-off:** Adding new SKUs sharing an existing `sm_XX` compute capability (for example, `RTX 4090` vs `L4` on `sm_89`, `RTX 5090` vs `RTX PRO 6000` on `sm_120`) requires separate companion atlases or explicit SKU profiles (`profiles/rtx_trilogy_atlas_v3.json`, `rooflab fit --profile rtx4090|rtx5090`) so arch-keyed entries do not overwrite each other.
