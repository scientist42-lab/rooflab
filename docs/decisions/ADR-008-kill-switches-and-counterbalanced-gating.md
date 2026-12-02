# ADR-008: Runtime Kill-Switches, Counterbalanced Gating, and VOID Vetoes

- **Status:** Accepted
- **Date:** 2026-12-02
- **Related:** [CONSTRAINTS.md](../../CONSTRAINTS.md), [MANIFEST.md](../../patches/MANIFEST.md), [ADR-001](ADR-001-zero-quality-loss-invariant.md), [ADR-002](ADR-002-empirical-four-layer-probing-and-telemetry.md)

## Context

Complex multi-layer CUDA and C++ optimization stacks (`35` patches touching `mmvq`, `mmq`, `mmq-few`, `fattn`, `rope`, `gemma4-mega`, `soa128`, `soa32`, `gated_delta_net`, and `llama-server`) can exhibit subtle cross-model regressions, thermal drift bias during sequential A/B runs, silent register spills on specific compute capabilities, or host swap thrashing (`VmSwap > 0`) that invalidates latency measurements. Without zero-rebuild bisection and automated statistical vetoes, diagnosing regressions across 10 models and 11 GPUs becomes intractable.

## Decision

1. **Mandatory Runtime Kill-Switch on Every Shipped Optimization:** Every landed C++/CUDA optimization slice MUST be gated behind an explicit `ORION_DISABLE_*=1` environment variable (currently `160+` switches indexed in [patches/MANIFEST.md](../../patches/MANIFEST.md)). Enabling all switches on a slice MUST cleanly restore baseline behavior (`wave3_05` verified `KLD = 0.000000`, `100.000%` top-1 agreement under 3-switch rollback).
2. **Two-Stage Gating with Counterbalanced `AB/BA` Permutation Statistics:**
   - **Stage 1 (Fast Candidate Screen):** Standalone `< 5s` microbenchmark + `ptxas -v` `0 B` stack / `0` spills check across target archs (`sm_80/86/89/90`, with explicit cross-gen `sm_120` disclosure) + targeted `test-backend-ops` + 2-prompt parity + `N=2` quick A/B.
   - **Stage 2 (Bundle Promotion Gate):** Offline `rooflab cuda-bench sass-audit` (`0` spills, `eta_FMA`, `compute_to_shuffle_ratio`), `6/6` (`768/768`) parity or full-vocab KLD gate, `rooflab contract-smoke` (`7/7` chat + `7/7` completions), and counterbalanced `rooflab stats ab` (`N >= 6` `AB/BA/BA/AB/AB/BA`, Student-t 95% CI, exact permutation `p_perm <= 0.0312`, `position_bias_warning == False`, `drift_warning == False`, OLS telemetry adjustment).
3. **Hard `VOID` Safety Vetoes (`CONSTRAINTS.md`):** Any benchmark run exhibiting host swap activity (`VmSwap > 0 kB`, `SWAP_THRASH_VOID`), non-finite logits (`NaN`/`Inf`), host noise contamination (`VOID_NOISE`), or broken SHA-256 ledger chain (`rooflab ledger verify`) is automatically invalidated and cannot promote a patch.
4. **Generic Architecture Guards + Runtime Occupancy Assertions:** Kernel dispatches use generic guards (`GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE && cc < GGML_CUDA_CC_RUBIN`) rather than single-card `sm_86` locks, and any cooperative/persistent grid barrier MUST verify `gridDim.x <= max_blks * n_SMs` via `cudaOccupancyMaxActiveBlocksPerMultiprocessor` before launch.

## Alternatives Considered

### Alternative 1: Compile-Time `#ifdef` Feature Flags Only
- **Pros:** Zero runtime branch checks on dispatch.
- **Cons:** Forces 30-60s rebuilds for every single A/B arm, prevents paired `AB/BA` interleaving on the exact same binary, and breaks live zero-rebuild production bisection (`Stock OFF` vs `rooflab ON` on RTX 5090 ran using identical binaries toggled solely via compiled C++ `ORION_DISABLE_*=1` flags).
- **Rejected:** Cached static `const bool` environment reads cost ~0 ns on the hot path while enabling instant A/B interleaving and safe production rollback.

### Alternative 2: Sequential Back-to-Back Benchmarking (`AAA` then `BBB`)
- **Pros:** Slightly simpler shell scripts.
- **Cons:** Severely confounded by GPU thermal ramp, boost-clock sag, and OS page-cache warming (`position_bias` and `drift_warning`).
- **Rejected:** Replaced by counterbalanced `AB/BA` schedules with exact permutation testing and `TelemetrySampler` OLS covariate control.

## Consequences

- **Positive:** Any user or CI job can bisect a regression across 22 patches in seconds without recompiling, and every published speedup is backed by balanced `AB/BA` confidence intervals and zero-swap proofs.
- **Positive:** Generic arch guards enabled immediate cross-generation transfer from RTX 3090 (`sm_86`) to H100 (`sm_90`), L4 (`sm_89`), RTX 4090 (`sm_89`), and RTX 5090 (`sm_120`, `+46.7%` `Q8_0` and `+84.0%` `128K`).
- **Negative / Trade-off:** Maintaining `160+` kill-switches requires disciplined manifest tracking (`patches/MANIFEST.md` checked bidirectionally by `scripts/repo_integrity_check.py`).
