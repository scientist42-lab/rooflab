# ADR-006: Lossless Speculative Decoding, OOD Gating, and DynK Policy

- **Status:** Accepted
- **Date:** 2026-12-02
- **Related:** [DRAFTERS.md](../DRAFTERS.md), [RTX3090_PRESETS.md](../RTX3090_PRESETS.md), [BUNDLES_E_F_AND_ATLAS_V3.md](../BUNDLES_E_F_AND_ATLAS_V3.md), [ADR-001](ADR-001-zero-quality-loss-invariant.md)

## Context

Single-stream quantized LLM decode is bounded by memory bandwidth (`~402 t/s` ceiling on `Gemma-4-26B` RTX 3090; `~48.7 t/s` on dense `Qwen3.8-27B`). Lossless speculative decoding breaks the 1-token-per-weight-read wall by verifying `K+1` tokens per target forward pass under exact rejection sampling (`0.00%` target distribution change). However, live 4-model RTX 4090 sweeps ([data/rtx4090_spec_sweep_winners.json](../../data/rtx4090_spec_sweep_winners.json)) and 10-domain unseen OOD drafter gates across 6 model families revealed four sharp engineering trade-offs: confidence-gated `DynK` GPU-to-CPU overhead, runtime `--lora-draft` matmul tax versus static weight merging, `DFlash` vs `MTP` live ranking plus a `DFlash+Tree` HTTP 500 bug, and first-party `DSpark` saturation.

## Decision

1. **Match Drafter Architecture to Workload and VRAM Envelope (Verified in [data/rtx4090_spec_sweep_winners.json](../../data/rtx4090_spec_sweep_winners.json)):**
   - **Native Inline `1L-MTP` + `ngram-suffix` (`SAM PLD+`):** Zero or minimal extra VRAM (`~0 B` stock or `2.3-7.6 MiB` LoRA adapter) and the fastest overall live throughput on both `Gemma-4-26B` (`mtp_w5_k6_nodynk`: **`428.76 t/s`** cold greedy `1.34x`, **`653.54 t/s`** hot edit `2.11x`, **`739.59 t/s`** warm SAM PLD+ `2.32x`, **`519.98 t/s`** at `T=0.6` `1.64x` with `78.4%` acc, **`502.72 t/s`** on `F16` KV) and dense `Qwen3.8-27B` (`mtp_stock_k6_nodynk`: **`107.55 t/s`** cold `2.12x`, **`153.27 t/s`** hot `3.03x`, crushing external NVIDIA `0.8B` draft `69.73 t/s` `1.38x` by `+54.2%` with `~400 MiB` less VRAM) plus `Qwen3.8-35B-A3B` (`mtp_stock_k6_nodynk`: **`405.78 t/s`** cold `1.30x`, `440.85` hot `1.45x`, **`713.92`** warm SAM `2.29x`, `334.99` at `T=0.6`).
   - **`DFlash` Block Diffusion (`K=15`, `nodynk`):** On `Gemma-4-26B` live RTX 4090 sweeps, **`DFlash v3`** (`407.58` mean / `378.12` harm, `47.1%` acc) and promoted **`DFlash v4`** (`400.65` mean / `379.39` harm, `47.6%` acc, `605.0` hot) tie at the top of the DFlash family and cleanly beat `DFlash v2` (`380.87`, `42.9%` acc) and Stock `v1` (`358.77`, `42.8%` acc), while still sitting behind `MTP K=6 nodynk` (`428.76 t/s`) in overall cold throughput. Pre-Patch-13 builds hit `HTTP 500` on `5/5` `DFlash + Tree-Verify` (`--spec-tree-nodes 8|12`) configs; **Patch 13 Addendum** resolved the `DFlash+Tree` BFS `HTTP 500` root cause and validated `DFlash v4 Q4_0` (`--spec-draft-n-max 6` / `Tree8/12`) locally (`data/w5_local_spec_dflash_q40_ab.json`, `64/64` exact parity), while keeping `--spec-tree-nodes 0` as the safe fallback for unpatched builds.
   - **External `DSpark` (`Inkling-2-Mini`, `LFM2.5-24B`):** Use when a model lacks native inline MTP layers. On `Inkling-2-Mini` (pre-Patch-10 RTX 4090 build, plain `110.96 t/s`), `dspark_spec2_k6_psurv055` achieved `120.75 t/s` cold (`+8.8%`), `143.72` hot (`dspark_pure_k6 160.76` `1.45x`), and `223.88 t/s` warm SAM (`2.02x`), with the honest caveat of **`-3.6%` (`0.964x`: `107.36` vs `111.42 t/s`) at `T=0.6` stochastic sampling**.
2. **Enforce Strict 10-Domain Unseen OOD Promotion Gates & Honest `stock_retained` Negative Proofs:**
   - Every trained drafter must pass `step0 == 0.0` startup parity, `merge_max_abs_diff < 1e-3`, contamination firewall (`6`-gram + regex blocking GPQA, SciBench, GSM8K, HumanEval, MMLU), and unseen 10-domain OOD acceptance improvement before promotion.
   - **Promoted:** `Gemma-4-26B DFlash v4` ([data/dflash_v4_train_summary.json](../../data/dflash_v4_train_summary.json): `10/10` unseen OOD strictly positive vs BOTH `v2` & `v1`, `600`-sample multi-anchor `K=15 2.5417 -> 3.5850` `+1.0433`, `min +0.3333`), `Qwen3.8-35B` (`empero-ai/Qwen3.8-35B-A3B-Distill`, community SFT/distill on `Qwen/Qwen3.6-35B-A3B`, NOT official Alibaba Qwen) Science `1L-MTP` (`10/10` up at `K=4/6`, `K=8 3.3005`), and `Qwen3.8-27B` (official `Qwen/Qwen3.8-27B`) `MTP v3` (`K=8 3.2717`).
   - **Honest `stock_retained` Negative Proofs (`gate_pass=false`, zero unpromoted GGUFs shipped):**
     - `Gemma-4-31B v3` ([data/g4_31b_drafter_v3_summary.json](../../data/g4_31b_drafter_v3_summary.json)): `K=12 5.2548 -> 5.0114` (`-0.2434`).
     - `Inkling-2-Mini DSpark v1` ([data/inkling_dspark_v1_report.json](../../data/inkling_dspark_v1_report.json)): Stock `4.970` beat trained `4.765` (`-0.205`, `8/10` domains regressed).
     - `LFM2.5-24B-A2B DSpark` ([data/lfm25_dspark_report.json](../../data/lfm25_dspark_report.json)): First-party LiquidAI Stock `DSpark` (`K=9 4.7267`, `78.75%` slot-0 top-1, `0.8737` AUROC) beat trained `r=32` (`4.6471`, `-0.0796`, `1/10` domains up; `step0=0.0`, `1,499` H100 shards; `long_ctx_rag +0.2386` could not offset `-0.057..-0.231` dips on `9/10` domains).
3. **Default to Fixed-Horizon Verification (`ORION_SPEC_CONF_DYNK=0` / `--no-spec-draft-conf-dynk`) on Discrete GPUs:**
   - Across **`3/3` MTP and DFlash models** on RTX 4090, `ORION_SPEC_CONF_DYNK=0` decisively beat `conf_dynk=ON`: **`Gemma-4-26B` MTP `+11.1%` / DFlash v3 `+5.2%` / DFlash v4 `+10.9%`**, **`Qwen3.8-27B +75.5%`** (`107.55` vs `61.3..88.7 t/s`), and **`Qwen3.8-35B +53.9%`** (`+142 t/s`).
   - **Root Cause:** Enabling `conf_dynk` forces **full-vocab `top_k_softmax` + host D2H probability copy instead of the 4-byte GPU argmax fast path**, and on dense `27B` expands `K` without MoE early-exit savings. Keep `--spec-draft-conf-dynk` strictly opt-in for narrow-bandwidth or high-verify-slope regimes (e.g., hybrid CPU/GPU offload) rather than defaulting it ON for discrete GPUs.
4. **Statically Merge Promoted LoRAs Into Drafter Weights Instead of Serving Via Runtime `--lora-draft`:**
   - On live RTX 4090 sweeps under `nodynk`, trained NextN LoRA adapters improved real acceptance over stock inline MTP (**`Qwen3.8-27B` `mtp_v3`: `+5.0pp` `54.0%` vs `49.0%`**; **`Qwen3.8-35B` `mtp_sci`: `+4.0pp` `79.2%` vs `75.2%`** and `+16.7..+32.9 t/s` faster at every `conf_dynk` setting, plus `778.56 t/s` warm SAM `2.50x`), **yet stock inline MTP beat live `--lora-draft` under `nodynk`** (`107.55` vs `101.50` `-6 t/s` on `27B`; `405.78` vs `384.44` `-21 t/s` on `35B`; `-14%..-18%` earlier on `Gemma-4-26B` `w5_dpace_r16`).
   - **Root Cause & Policy:** Runtime `--lora-draft` adds per-step LoRA matmul launches and graph overhead that exceed a `+4..5pp` acceptance gain when `nodynk` strips away the softmax/D2H bottleneck. Use `--lora-draft` for modular distribution and A/B testing, and statically merge promoted NextN LoRA weights offline into standalone GGUFs for maximum serving speed.

## Alternatives Considered

### Alternative 1: Enable `ORION_SPEC_CONF_DYNK` Universally by Default on All GPUs
- **Pros:** Trims average drafted tokens (`K=8 -> 2.54` at `conf=0.45`) and raises per-draft acceptance ratio (`0.725`).
- **Cons:** Forces full-vocab `top_k_softmax` + D2H copy instead of 4-byte GPU argmax, slashing live discrete-GPU throughput by `11%..75.5%` across all 3 tested models (`Gemma-4-26B`, `Qwen3.8-27B`, `Qwen3.8-35B`).
- **Rejected:** Renewal-Reward wall-clock throughput (`E[tau] / (t_draft(K) + t_verify(K+1))`) with 4-byte GPU argmax (`ORION_SPEC_CONF_DYNK=0`) governs discrete-GPU defaults, not raw accept/draft ratio.

### Alternative 2: Always Serve Fine-Tuned Drafters as Runtime `--lora-draft` Adapters
- **Pros:** Small `2.3-7.6 MiB` download and instant adapter hot-swapping.
- **Cons:** Runtime LoRA projection tax (`~6 t/s` on `Qwen3.8-27B`, `~21 t/s` on `Qwen3.8-35B`, `-14%..-18%` on `Gemma-4-26B`) lets stock inline MTP outrun higher-acceptance LoRA drafters under `nodynk`.
- **Rejected as Sole Deployment Mode:** Retain `--lora-draft` for modular testing alongside offline static weight merging into NextN/DFlash GGUFs for production throughput.

### Alternative 3: Enable Tree Verification (`--spec-tree-nodes 8|12`) Across Both `MTP` and `DFlash`
- **Pros:** Higher theoretical acceptance on branching token distributions (`MTP+Tree12` verified `412.2` greedy / `476.9` `T=0.6`).
- **Cons:** Pre-Patch-13 builds hit `HTTP 500 Internal Server Error` on all `5/5` `DFlash + Tree-Verify` configs due to missing BFS child-node scheduling; Patch 13 fixed `DFlash+Tree8/12` BFS handling (`0` HTTP 500s, `64/64` exact parity), though `K=6` flat/tree overhead remains bandwidth-bound on RTX 3090 vs `MTP K=6 nodynk`.
- **Policy:** Require Patch 13 for `--spec-tree-nodes 8|12` with `DFlash`, and default to `--spec-tree-nodes 0` on unpatched builds or when plain `MTP K=6 nodynk` wins end-to-end throughput.

## Consequences

- **Positive:** Preserves `0.00%` target output divergence across every speculative preset while delivering `1.3x-3.0x` real serving speedups on code, JSON, math, and interactive chat.
- **Positive:** Eliminates silent discrete-GPU slowdowns (`conf_dynk` D2H tax, runtime `--lora-draft` tax, `DFlash+Tree` HTTP 500) and avoids shipping overfitted drafters (`3/3` honest `stock_retained` proofs: `Gemma-4-31B v3`, `Inkling DSpark v1`, `LFM2.5-24B DSpark`).
- **Negative / Trade-off:** Speculative gains remain inherently domain- and sampling-dependent (`hot edit / JSON / math` >> `high-entropy prose`, and `Inkling DSpark T=0.6` measured `-3.6%`), so every report discloses plain `B=1`, greedy cold/hot, warm SAM, and `T=0.6` numbers side by side.
