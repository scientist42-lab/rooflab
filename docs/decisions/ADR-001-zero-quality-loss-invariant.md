# ADR-001: Zero Quality Loss Invariant and Honest Negative Proofs

- **Status:** Accepted
- **Date:** 2026-12-02
- **Related:** [CONSTRAINTS.md](../../CONSTRAINTS.md), [BUNDLES_E_F_AND_ATLAS_V3.md](../BUNDLES_E_F_AND_ATLAS_V3.md), [DRAFTERS.md](../DRAFTERS.md)

## Context

Quantized LLM optimization frequently trades model fidelity for headline tokens per second by dropping bit precision (for example, re-quantizing an active target from `Q4_K_XL` to `IQ3_M` or `Q3_K`), accepting relaxed speculative sampling, or pruning `lm_head` logits heuristically. On sensitive reasoning, code, math, and medical/OCR tasks, even minor distribution shifts silently corrupt outputs while making cross-stack latency comparisons invalid.

In parallel, multi-pass training campaigns for speculative drafters inevitably encounter architectures or corpora where fine-tuning does not outperform a strong upstream stock drafter across unseen domains (for example, `Gemma-4-31B` 4L assistant v2/v3 and `Inkling-2-Mini` DSpark v1).

## Decision

1. **Strict 0% Target Quality Loss Contract:** Every promoted kernel, graph fusion, memory-layout transformation, and speculative decoding stack MUST preserve the exact target model distribution:
   - **Deterministic / Exact Paths:** Bit-exact token/logprob parity (`max_lp_diff == 0.00e+00`) wherever reduction order can match upstream (for example, `wave2_07_qkv_prep_fa_short_f16` `1,523/1,523` tokens at `0.00e+00`; `wave4b_08_q8_fa_short_chandra_fix` `Chandra-OCR-2` `832/832` tokens at `0.00e+00`).
   - **MoE / Q8_1 Associative Paths:** Where 1-ULP FP32 accumulation order across 128-256 experts triggers occasional discrete router tie flips, full-vocabulary KLD (`llama-perplexity --kl-divergence` over all `248,320` logits) MUST remain strictly below the unmodified stock engine's own `-ub 256` vs `-ub 1` reduction-order floor (for example, `wave3_05_qwen38_35b_iq3m_gdn` `KLD = 0.003849 < 0.004193` stock floor, with `0.000000` KLD under 3-switch rollback), supplemented by 564-prompt downstream exact-parity evaluations (GSM8K, HumanEval, MMLU, SciBench) and `0.0%` CER OCR parity gates.
2. **No Target-Model Re-Quantization Shortcuts:** Re-quantizing target weights downward (such as Science-`imatrix` `IQ3_M`/`Q3_K` replacements for `Q4_K_XL` baselines) is rejected as an optimization lever because it changes target perplexity rather than hardware efficiency.
3. **Honest `stock_retained` Negative Proofs:** Speculative drafter checkpoints are promoted only when they pass strict multi-domain unseen OOD acceptance gates (`10` domains) without catastrophic domain regression. Failed or regressed drafters (`Gemma-4-31B v2/v3`, `Inkling-2-Mini DSpark v1`, and unpromoted candidate `DFlash v3` pending live verification due to `json_agent -0.60`) MUST be logged explicitly as `stock_retained` or unpromoted candidates rather than silently dropped or cherry-picked.

## Alternatives Considered

### Alternative 1: Lossy Re-Quantization (`IQ3_M` / `Q3_K` / `imatrix` Down-Quantization)
- **Pros:** Immediately reduces weight bytes per token by 20-35%, raising theoretical bandwidth ceiling on tight VRAM GPUs.
- **Cons:** Permanently degrades target model perplexity and tail reasoning accuracy; conflates model compression with kernel/system speedup.
- **Rejected:** Violates the zero quality loss invariant and invalidates apples-to-apples speed comparisons.

### Alternative 2: Approximate `lm_head` Block Pruning / Top-K Logit Skipping
- **Pros:** Attempts to skip reading portions of the `415.2 MB` `262,144 x 2,816` `lm_head` matrix.
- **Cons:** Empirical audit ([data/lm_head_exact_pruning_audit.json](../../data/lm_head_exact_pruning_audit.json)) proved `Gemma-4-26B` embedding rows sit on a tight hypersphere (`L2 in [0.9608, 0.9884]`) with top-32 centered SVD capturing only `7.66%` variance, yielding `0.00%` exact block-skip rate at realistic cosine thresholds (`< 15%` cutoff even at extreme collapse `cos=0.85`).
- **Rejected:** Classified as `NO-GO (HARD_PHYSICS)`. Any skip rate large enough to matter requires lossy approximation.

### Alternative 3: Domain-Averaged Drafter Promotion Ignoring Worst-Domain Regressions
- **Pros:** Allows promoting checkpoints with higher overall mean `E[tau]` (such as `DFlash v3` at `K=15: 3.595` vs v2 `3.240`).
- **Cons:** Can degrade production workloads on specific domains (`json_agent -0.60` in `DFlash v3`) or mask train/serve mismatches (`W14 Run A1`: offline `+E[tau]` vs `-4.55%..-12.79%` live).
- **Rejected:** Strict per-domain OOD gates plus live end-to-end verification remain mandatory before promotion.

## Consequences

- **Positive:** Users can enable every shipped optimization on production reasoning, coding, and OCR workloads with zero accuracy penalty and full reproducibility.
- **Positive:** Disclosing `stock_retained` and `NO-GO` results prevents wasted compute on dead ends and increases scientific credibility.
- **Negative / Trade-off:** Achieving bit-exactness on MoE routers occasionally requires extra care in reduction tree width (see [ADR-005](ADR-005-short-ctx-wide-cta-and-long-ctx-fattn-dispatch.md)), and some fine-tuning runs produce negative proofs instead of deployable weights.
