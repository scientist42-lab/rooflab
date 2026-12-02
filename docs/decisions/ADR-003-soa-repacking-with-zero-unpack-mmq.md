# ADR-003: SoA Weight Repacking Paired with Zero-Unpack MMQ/MMQ-FEW

- **Status:** Accepted
- **Date:** 2026-12-02
- **Related:** [MANIFEST.md](../../patches/MANIFEST.md), [BUNDLES_E_F_AND_ATLAS_V3.md](../BUNDLES_E_F_AND_ATLAS_V3.md), [ADR-001](ADR-001-zero-quality-loss-invariant.md)

## Context

Stock `ggml` quantized formats store weights in Array-of-Structures (AoS) blocks (`block_q4_0` = 18 bytes, `block_iq3_s`, `block_iq4_xs`, `block_q4_k`). On Ampere and newer GPUs, 18-byte `Q4_0` strides misalign modulo 16 bytes on non-512 hidden widths (`K=704`, `K=2112`), forcing narrow loads, scalar peels, and poor warp memory coalescing during `B=1` decode.

In Bundle H (`bundle_h_06_soa128_repack_monotonic_lmhead.patch`), in-place load-time `Q4_0` `SoA-128` repacking lifted `Gemma-4-26B` `F16` decode to `261.9 t/s` (`lm_head` up to `99.14%` of STREAM in isolation). However, falling back to a runtime `unpack_to_aos` conversion buffer for batched `MMQ` prefill and `B=4..12` speculative verification regressed `pp512` by `-27.46%` (`6,156 -> 4,466 t/s`), regressed `pp8` verify (`861 -> 681 t/s`), and dropped live `MTP` chat from `418 -> 298 t/s`.

## Decision

1. **Mandatory Zero-Unpack Pairing:** Every load-time Structure-of-Arrays weight layout (`SoA-128` for `Q4_0` in `bundle_h_06b_soa128_h2_fast_pp_b12_and_300plus.patch`, and `SoA-32` for `IQ3_S`/`IQ4_XS`/`Q4_K`/`Q5_K`/`Q6_K` in `wave3_05_qwen38_35b_iq3m_gdn.patch`) MUST be paired with native zero-unpack tile loaders in BOTH `MMQ` (`mmq-load-tiles.cuh`, `mmq.cu`) and `MMQ-FEW` (`mmq-few.cu`) so prefill (`pp512`/`pp2048`) and speculative verification (`B=2..12`) read SoA tiles directly into shared memory and INT8 IMMA Tensor Core fragments with zero runtime AoS unpacking and zero extra VRAM allocation.
2. **In-Place Zero-Extra-VRAM Load-Time Repack:** Repacking happens once at model load (`~38 ms` for `Gemma-4-26B`), adding `+0 MiB` steady-state VRAM and preserving 100% rollback via `ORION_DISABLE_SOA128=1` and `ORION_DISABLE_QWEN35_SOA32=1`.
3. **Cross-Architecture Transparency:** Track prefill transfer honestly across generations: on RTX 3090 (`sm_86`), Patch `06b` turned `Gemma-4-26B pp512` from `-27.5%` into `+4.34%` (`6,446.21 t/s`, `pp8 +7.42%`, `72/72` tensor parity `max_abs_err = 0.000e+00`), and Patch `05` lifted `Qwen3.8-35B` (`empero-ai/Qwen3.8-35B-A3B-Distill`, community distill on `Qwen/Qwen3.6-35B-A3B`) to `250.40 t/s` (`+57.8%` vs Stock) + `pp7 +12.13%` + `pp512 +5.97%`; on Blackwell RTX 5090 (`sm_120`), the same stack delivers `+46.66%` `Q8_0` decode and `+83.99%` `128K`, while showing a disclosed `-11.2%/-12.3%` `G4-26B pp512` dip subsequently cured by Patch `16` (`sm_120` tile tuning).

## Alternatives Considered

### Alternative 1: Decode-Only SoA with Runtime `unpack_to_aos` Fallback (Bundle H `06`)
- **Pros:** Faster initial prototyping since upstream `MMQ` and `mmq-few` remain untouched.
- **Cons:** Copies hundreds of megabytes per forward pass through temporary buffers (`+32.5 ms` on `pp512`), severely hurting prefill (`-27.5%`) and speculative verification (`-20%..-29%`) and risking giant >256 MB temporaries on `lm_head`.
- **Rejected:** Replaced by Bundle H.2 (`06b`) direct zero-unpack `MMQ` + `mmq-few`.

### Alternative 2: Dual-Copy Weights (Keep Both AoS and SoA in VRAM)
- **Pros:** Zero runtime unpack cost and no `MMQ` modifications required.
- **Cons:** Doubles model weight VRAM (`13.6 GiB -> 27.2 GiB` on `Gemma-4-26B`), immediately overflowing `24 GiB` GPUs (`RTX 3090` / `RTX 4090`).
- **Rejected:** Violates VRAM budget and `VmSwap == 0` constraints.

### Alternative 3: Keep Upstream AoS Layout and Tune Only Warp/Subwarp Schedules
- **Pros:** Zero load-time repack logic and simpler codebase.
- **Cons:** Leaves 18-byte `Q4_0` misalignment and `IQ3_S` decode bottlenecks intact, capping `Qwen3.8-35B-IQ3_M` near `171 t/s` instead of `250.4 t/s` and leaving `lm_head` below `90%` STREAM.
- **Rejected:** Leaves 30-45% lossless throughput on the table.

## Consequences

- **Positive:** Unlocks `82-99%` STREAM utilization on decode while accelerating both `pp512` prefill and `B=4..12` speculative verification at `+0 MiB` VRAM.
- **Positive:** Bit-for-bit `0.000e+00` tensor parity verified across `72/72` `MMQ`/`mmq-few` shapes (`4,124/4,124` `test-backend-ops` PASS).
- **Negative / Trade-off:** Increases CUDA template instantiation surface (`SOA128_KIND` in `mmq-load-tiles.cuh`, `soa32-mmq.cu`), requiring careful `J`-tile pruning to keep compile time fast and maintain `0` spills across `sm_80/86/89/90` (with minor `sm_120`-only spills tracked explicitly).
