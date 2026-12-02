# Upstream `ggml-org/llama.cpp` Engineering Notes & Readiness Audit

- **Purpose:** Private engineering notes, verified upstream base checks, and pre-submission requirements for candidate patches extracted from this repository. **No external PRs have been opened.**
- **Upstream Base Audited:** `ggml-org/llama.cpp` `master` commit `e300919` (`b12631`).
- **Mandatory Upstream Policy (`AGENTS.md` and `CONTRIBUTING.md`):**
  1. **No AI-written PR text or commit messages:** `ggml-org/llama.cpp` strictly prohibits AI-written PR descriptions, commit messages, or reviewer responses (grounds for immediate PR closure). This document intentionally stores factual engineering notes only, never paste-ready PR prose.
  2. **Mandatory PR template:** When submitting any PR, the human author must write a brief description in their own words using `.github/pull_request_template.md` verbatim, keeping the `## Requirements` section intact and filling in `- AI usage disclosure: YES - <how AI was used>`.
  3. **Real Git identity and trailers:** Commit locally under the human contributor's real Git identity (never placeholder names or noreply pseudonyms; DCO `Signed-off-by:` is not required by `llama.cpp`). If an AI tool assisted with code/tests, use the official `Assisted-by: <assistant>` commit trailer per `AGENTS.md`.
  4. **Stock-`master` measurements only:** Do not submit fork-only numbers, combined multi-patch gains, or unmeasured cross-hardware projections. Every PR must carry reproducible measurements on clean upstream `master` vs clean `master + PR`.

---

## Readiness Summary Table (Audited Against Upstream `e300919`)

| # | Candidate | Upstream Readiness | Upstream Files | Est. LOC | Key Requirement Before Opening PR |
|---|---|---|---|---:|---|
| **1** | Direct-indexed `llama_sampler_penalties_apply()` (`ref #18556`) | **Verified Ready** (`patches/upstream_pr1_penalty_opt.patch`) | `src/llama-sampler.cpp`, `tests/test-sampling.cpp` | `+26` net (`+92` test/bench) | Author writes human PR text using `.github/pull_request_template.md` (stock `e300919` E2E verified: `+9.46%` combined at `V=262K`, `100%` bit-exact) |
| **2** | Gate speculative `common_sampler_clone()` on `use_ckpt_tgt` (Commit 1 only) | **Code Ready** (`patches/upstream_pr2_ckpt_hoist.patch`) | `tools/server/server-context.cpp` | `+6/-6` (`0` net) | Verify speculative `llama-server` tests (`use_ckpt_tgt = false` and `true`) + clean-`master` timing + human PR text |
| **3** | Pascal `sm_61` DP4A MMQ `occ=3/4` (`0 B` spill) | **Hold (Evidence Required)** | `mmq-config-pascal-dp4a.cuh`, `mmq-vec-dot.cuh`, `mmq.cuh`, `mmq.cu` | `~140` | Clean-`master` `llama-bench` sweeps (`-ub 1..512`, all 5 quants), multi-SKU Pascal testing (or narrowed scope), and `sm_75+`/HIP SASS invariance proof |
| **4** | Wave-aware deterministic split-K in `mmvq.cu` (`sm_75+`, `N_SM >= 32`) | **RFC / Issue Track** | `ggml/src/ggml-cuda/mmvq.cu` | `~140` | Open upstream RFC/issue first (author-written) with silicon measurements before implementation |
| **5** | Long-context CPU `Q8_0` FlashAttention split-KV (`neq1 <= 8`) | **Fork-Only (Blocked Upstream)** | `ggml/src/ggml-cpu/ggml-cpu.c`, `ops.cpp` | `+4` in fork | Depends on fork-only CPU `Q8_0` AVX2 FA kernel; upstream `e300919` split-KV is `neq1 == 1`, `F32/F16` only |
| **6** | ~~CUDA `DKQ=512` `F16` long-context `fattn-tile` dispatch~~ | **Dropped (No-Op Upstream)** | *(none)* | `0` | Upstream `e300919` has no `D=512` vector kernel (`can_use_vector_kernel` requires `Q->ne[0] <= 256`); Pascal already routes `DKQ=512` to `BEST_FATTN_KERNEL_TILE` |

---

## PR #1 (Priority 1 - Verified Ready): Direct-Indexed Penalties Fast Path

- **Standalone Clean Upstream Diff:** `patches/upstream_pr1_penalty_opt.patch` (pure `git diff` format, zero placeholder author/trailer headers, zero fork flags, `git apply --check --whitespace=error` PASS on pristine `e300919`, `0` warnings under `g++ -Wall -Wextra -Wpedantic -Wcast-qual -Wmissing-declarations`).
- **Upstream Issue Reference:** **`ggml-org/llama.cpp#18556`** (*"Misc. bug: `llama_sampler_penalties_apply` is very inefficient"*):
  - **Verified Live GitHub Status:** Opened `2026-01-02`; auto-closed as "not planned" (stale after 14 days of inactivity) on `2026-02-16` with **no fix landed**. Reference `#18556` when opening the PR so maintainers see the prior report and confirmed unfixed status.
- **Scope Caveats (state accurately in human PR text):**
  - Penalties are **disabled by default** (`penalty_repeat = 1.0f`); the speedup applies only when penalties are enabled via CLI/request parameters or GGUF `general.sampling.*` metadata, and on the CPU sampling path (not `--backend-sampling`, which already has a GPU-side penalty path).
  - Relies on unique token IDs in `cur_p` (same invariant already used by `llama_sampler_logit_bias_apply()` in `src/llama-sampler.cpp`).

### Technical Implementation (`patches/upstream_pr1_penalty_opt.patch`)

1. **O(1) empty-history exit:** If `ctx->token_count.empty()`, set `cur_p->sorted = false` (preserving exact upstream `sorted` state semantics even when input was pre-sorted) and return immediately.
2. **Single shared `apply_penalty` lambda:** Deduplicates the repeat/frequency/presence arithmetic and `assert(count > 0 && count <= ctx->penalty_last_n)` across fast path and fallback while preserving the original negative-logit explanatory comment.
3. **Two-pass direct-index fast path (`!cur_p->sorted && ctx->token_count.size() <= cur_p->size`):**
   - Pass 1 (zero mutations): verify every `(tok, count)` in `ctx->token_count` satisfies `tok >= 0 && (size_t) tok < cur_p->size && cur_p->data[tok].id == tok`.
   - Pass 2: apply `apply_penalty(cur_p->data[kv.first], kv.second)` directly in `O(|token_count|)`, set `cur_p->sorted = false`, and return.
   - Any sorted, permuted, negative-ID, or out-of-range array falls back cleanly to the original `O(cur_p->size)` loop with zero partial mutation.
4. **Tests & Reproducible In-Tree Benchmark (`tests/test-sampling.cpp`):**
   - Compact order-independent `test_penalties_direct_index()` covering empty history (unsorted and pre-sorted), `cur_p->size == 0` with `data == nullptr` (empty and non-empty), ring eviction (`> penalty_last_n`), `+0.0f`/`-0.0f`/`NaN`/`-INF`/`+INF`, sorted fallback, single-swap permuted fallback (`std::swap(perm[42], perm[43])`), prefix-identity fast path, and out-of-range + negative (`-1`) token fallback.
   - Dedicated `llama_sampler_init_penalties(64, 1.1f, 0, 0)` benchmark block inside `test_perf()` (separate from `bench()`, which calls `llama_sampler_reset()` and would otherwise clear penalty history on every iteration).

### Standalone Clean-Room Verification (Exact `e300919` Loop vs PR #1 Patch)

Measured on Intel Core i7-8850H (`g++`, random logits, Zipf/strided history, standalone exact copies of `e300919` loop and PR #1 `apply_penalty` implementation):

| Scenario | `V` | `last_n` | `\|token_count\|` | `cur_p->size` | Stock `e300919` (`us`) | PR #1 (`us`) | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Default chain, identity (`-O2`) | `131,072` | `64` | `64` | `131,072` | `1,144` | `0.42` | `2,724x` |
| Default chain, identity (`-O2`) | `262,144` | `64` | `64` | `262,144` | `2,275` | `0.42` | `5,417x` |
| Large window, identity (`-O2`) | `131,072` | `32,768` | `23,849` | `131,072` | `2,665` | `484` | `5.5x` |
| Large window, identity (`-O2`) | `262,144` | `131,072` | `86,614` | `262,144` | `5,086` | `2,073` | `2.5x` |
| Empty history, `sorted=true` (`-O2`) | `131,072` | `64` | `0` | `131,072` | `219` | `0.03` | O(1) exit |
| Truncated unsorted, huge map (`-O2`) | `131,072` | `32,768` | `23,849` | `40` | `0.49` | `0.48` | `1.0x` |
| Worst-case permuted, huge map (`-O2`) | `262,144` | `131,072` | `86,614` | `262,144` | `5,036` | `5,740` | `0.88x` |
| In-tree `test_perf()` loop (compiled `e300919`, incl. 1.5 MiB copy, `-O2`) | `131,072` | `64` | `64` | `131,072` | `1,204` | `45.9` | `26.2x` |

- **Floating-Point Parity:** Bit-exact (`memcmp == 0`, `0 ULP`) across all scenarios at `-O2`, `-O3`, `-O2 -march=native`, and `-O3 -march=native -ffp-contract=off`. Under `-O3 -march=native` with GCC default `-ffp-contract=fast`, GCC may contract `(logit * pr) - (count * pf + pp)` into `vfmsub` on negative logits when `pf != 0 || pp != 0` (`<= 1 ULP`); `test_penalties_direct_index()` asserts exact `memcmp` for `pf == 0 && pp == 0` and exact signbit/NaN/Inf parity while remaining FMA-safe for `pf/pp != 0`.

### Standalone Stock-`e300919` End-to-End Verification (`llama-server`, `V = 262,144`)

Measured on Intel Core i7-8850H + NVIDIA Quadro P1000 (`sm_61`, CUDA `12.8`, `Release`), comparing pristine stock `e300919` `llama-server` vs pristine `e300919` + only `patches/upstream_pr1_penalty_opt.patch` (zero fork patches) on `gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf` (`V = 262,144`, `-ngl 99 -fa on -c 4096`, `repeat_last_n = 64`, `N = 6` alternating `AB/BA/BA/AB/AB/BA` pairs, `256` tokens/prompt):

| Sampling Configuration | Stock `e300919` (`t/s`) | PR #1 (`t/s`) | Delta | 95% Paired t-CI | Pair Wins | Latency Delta |
|---|---:|---:|---:|---|---:|---:|
| `repeat_penalty=1.1, temp=0.1, top_k=0, top_p=0.95` | `29.74` | `32.56` | **`+9.52%`** | `[+8.60%, +10.44%]` | `6/6` | `-2.92 ms/tok` |
| `presence_penalty=1.5, temp=1.0, top_k=0, top_p=0.95` | `29.54` | `32.45` | **`+9.85%`** | `[+8.72%, +10.99%]` | `6/6` | `-3.02 ms/tok` |
| `repeat_penalty=1.1, temp=0.0` (greedy) | `31.88` | `34.73` | **`+8.93%`** | `[+8.67%, +9.20%]` | `6/6` | `-2.56 ms/tok` |
| Combined 4-prompt (`1,024` tok/arm) | `30.25` | `33.11` | **`+9.46%`** | `[+8.75%, +10.17%]` | `6/6` | `-2.86 ms/tok` |

- **Output Parity & Resource Invariants:** `100%` SHA-256 bit-exact output parity (`4/4` prompts x `6/6` pairs identical OFF == ON and repeat-deterministic), Peak VRAM `1,604 MiB`, `VmSwap = 0 kB`, `0` runtime errors.
- **Remaining Step Before Opening PR #1:** Human author writes a concise PR description in their own words using `.github/pull_request_template.md` (referencing `#18556` and citing the verified stock-`e300919` measurements above) and commits under their real Git identity.

---

## PR #2 (Priority 2 - Commit 1 Code Ready): Skip Unused Speculative Sampler Clone

- **Standalone Clean Upstream Diff:** `patches/upstream_pr2_ckpt_hoist.patch` (pure `git diff` format, `+6/-6` / `0` net LOC, zero placeholder author/trailer headers, zero fork flags, `git apply --check --whitespace=error` PASS on pristine `e300919`, full Release `llama-server` build PASS with `0` warnings on `tools/server/server-context.cpp`).
- **Scope Change After Upstream Base Audit:** Split strictly to **Commit 1 only (`+6/-6`, `0` net LOC)**.
  - **Commit 2 (greedy AVX2/SSE2 argmax fast path) is excluded from this PR:** Hand-written SIMD intrinsics in `common/` or `tools/server/` violate `llama.cpp` layering (`ggml` owns SIMD), and a negative sampler-parameter whitelist is fragile as new samplers are added upstream. If pursued later, discuss a portable scalar fast path inside `common/sampling.cpp` in an upstream issue first.
- **Exact Rebase Against Upstream `e300919` (`tools/server/server-context.cpp`):**
  - Fork-only variables `use_ckpt_replay` and `can_reval_dft_only` do not exist upstream.
  - In upstream `e300919`, `smpl_save` is cloned unconditionally inside the speculative verification block (`common_sampler_ptr smpl_save(common_sampler_clone(slot.smpl.get()));`), while its only reader is inside `if (n_rollback > 0) { if (use_ckpt_tgt) { common_sampler_copy(smpl_save.get(), ...); } }`.
  - Both inputs to `use_ckpt_tgt` (`ctx_tgt_seq_rm_type` and `n_draft`) are already known before the clone. `patches/upstream_pr2_ckpt_hoist.patch` hoists `use_ckpt_tgt` above `smpl_save` to gate the clone cleanly:

```cpp
// Hoist existing upstream use_ckpt_tgt computation above smpl_save:
const bool use_ckpt_tgt =
    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
    (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_draft > llama_n_rs_seq(ctx_tgt));

common_sampler_ptr smpl_save(use_ckpt_tgt ? common_sampler_clone(slot.smpl.get()) : nullptr);
```

- **Why It Helps:** Eliminates allocating and copying the full `n_vocab` candidate buffer (`~3.15 MiB` at `V = 262,144`, measured `~207 - 381 us/eval` on i7-8850H) on every speculative round for standard Transformer/GQA/SWA/ring-state models where `use_ckpt_tgt == false`, across all temperatures and sampling modes.
- **Required Before Opening PR #2:** Run speculative `llama-server` verification on clean `master` + `patches/upstream_pr2_ckpt_hoist.patch` covering both `use_ckpt_tgt = false` and `use_ckpt_tgt = true` paths, record a clean-`master` timing comparison, and write human PR prose using `.github/pull_request_template.md`.

---

## PR #3 (Hold Pending Stock-`master` Evidence): Pascal `sm_61` DP4A MMQ Occupancy

- **Upstream Applicability:** Targets real upstream code (`ggml/src/ggml-cuda/mmq-config-pascal-dp4a.cuh`, `mmq-vec-dot.cuh`, `mmq.cuh`, `mmq.cu`). Stock upstream `ggml_cuda_mmq_get_config_pascal_dp4a()` uses `occ = 2` (`16` warps/SM, up to `104 - 121` regs/thread) across `J = 8..32`; budgeting to `64 - 80` regs (`occ = 3/4`, `24 - 32` warps/SM, `0 B` spill under `ptxas -v -arch=sm_61`) improved fork `llama-server` speculative decode on Quadro P1000 (`sm_61`) for `Q8_0`, `Q4_K`/`Q6_K`, and `Q4_0` batches (`B = 2..8`) with `3,896/3,896` passing `MUL_MAT` / `MUL_MAT_ID` CUDA op tests.
- **Negative Result Retained (Excluded from Diff):** A `Q8_0` SMEM stride (`65 -> 68`) `LDS.128` + `#pragma unroll 1` variant reduced SASS `LDS` count by `-53.9%` at `64r / 0 B` spill, but regressed live `pp8` (`-6.38%`) and `pp16` (`-5.58%`) because GP107's 32x4 B SMEM crossbar still serializes `LDS.128` beats while losing `k01` unrolling. Excluded permanently.
- **Mandatory Evidence Required Before Opening PR #3:**
  1. **Clean-`master` `llama-bench` sweeps:** Run `scripts/compare-llama-bench.py` on pristine `master` vs `master + PR #3` over `-ub 1..512` (`pp` and `tg`) across all 5 touched quant types (`Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`, `IQ4_XS`), without fork-only speculative servers or MoE caches. Explain or resolve any `pp` variance with clean data.
  2. **Multi-SKU Pascal coverage (or narrow claim):** Current measurements come from a single 4-SM mobile Quadro P1000 (GP107). Test on at least one desktop GP104/GP102 card (`GTX 1060 - 1080 Ti`) before claiming broad Pascal gains, or explicitly narrow scope to tested cards.
  3. **Zero non-Pascal codegen delta proof:** Verify every `#pragma unroll` edit in shared `mmq-vec-dot.cuh` is strictly guarded by `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 610` and attach `cuobjdump` / SASS invariance proof for `sm_75+` and HIP.

---

## PR #4 (RFC / Issue Track): Wave-Aware Deterministic Split-K in `mmvq.cu` (`sm_75+`)

- **Track:** Open an upstream RFC / design issue first (human-written, referencing empirical measurements below) before implementing a PR.
- **Problem Statement:** `mul_mat_vec_q` in `ggml/src/ggml-cuda/mmvq.cu` launches `nblocks = ceil(M / rpb)` blocks with no `split-K` / `Stream-K` parallelism (unlike `mmq.cuh` for `B >= 9`). At `B = 5..8`, `MMVQ_PARAMETERS_GENERIC` / `TURING` halves both block count (`rpb = 2`) and warps/block (`nwarps = 2`), causing multi-SM tail-wave starvation on high-SM GPUs (`N_SM >= 32`) for small-`M` projections (`ffn_down`, `attn_o`, `ssm_out`, shared experts, `22% - 32%` of active decode weights).
- **Live Silicon & Monotonic Tail-Wave Evidence (`wave_eff_LT`, zero fitted parameters):**
  - **NVIDIA L4 (`sm_89`, 58 SMs, `gemma-4-E2B` `Q4_0`, `B=1`):** Monotonic worst-SM `wave_eff_LT = 0.9750` (accounting for `~2.5 pp` of the measured `-6.72%` gap at `B=1`, with tail-wave penalty rising at `B=4..8`).
  - **NVIDIA A100-SXM4-80GB (`sm_80`, 108 SMs, `profiles/colab_a100_sm80.json`):** Measured HBM2e Read `1,717.10 GB/s`, Copy `1,655.65 GB/s`, cold-L2 GEMV attainment `eta_q(FP32 / Q8_0 / Q4_0) = 0.9849 / 0.7688 / 0.5334` (`Q4_0` at `53.3%` HBM attainment).
  - **NVIDIA Quadro P1000 (`sm_61`, 4 SMs):** `wave_eff_LT = 0.9993` (`+0.0%` ceiling) -> confirms `split-K` must remain disabled for `N_SM < 32`.
- **Analytical Matmul Speedup Ceiling (5 Real GGUF Models x 5 GPUs, `wave_eff_LT < 0.88 && K >= 2048`):**

| Model (`Active Decode Weights`) | Batch `B` | `P1000 (4 SM)` | `T4 (40 SM)` | `L4 (58 SM)` | `A100 (108 SM)` | `Blackwell (188 SM)` |
|---|---:|---:|---:|---:|---:|---:|
| `gemma-4-E2B` (`1,278.2 MB`) | `B=1 / 4 / 8` | `+0.0%` | `+0.0 / +4.3 / +12.4%` | `+0.0 / +5.9 / +0.0%` | `+15.1 / +11.8 / +40.8%` | `+0.0 / +26.4 / +57.1%` |
| `LFM3-1.7B` (`1,592.4 MB`) | `B=1 / 4 / 8` | `+0.0%` | `+0.2 / +5.6 / +4.7%` | `+0.2 / +0.4 / +1.5%` | `+6.6 / +7.8 / +50.1%` | `+2.3 / +22.4 / +64.2%` |
| `Qwen3.8-4B` (`empero-ai/Qwen3.8-4B-Distill`, `2,404.9 MB`) | `B=1 / 4 / 8` | `+0.0%` | `+0.0 / +0.0 / +0.3%` | `+0.0 / +0.0 / +6.8%` | `+5.2 / +18.9 / +19.2%` | `+9.7 / +12.8 / +45.6%` |
| `gemma-4-26B` (`2,105.8 MB`) | `B=1 / 4 / 8` | `+0.0%` | `+0.0 / +1.1 / +3.1%` | `+0.0 / +1.1 / +2.5%` | `+4.1 / +7.1 / +16.1%` | `+4.4 / +6.8 / +32.1%` |
| `Qwen3.6-35B` (`2,024.7 MB`) | `B=1 / 4 / 8` | `+0.0%` | `+0.0 / +3.0 / +7.7%` | `+0.0 / +0.0 / +4.8%` | `+8.6 / +9.2 / +28.6%` | `+5.7 / +17.4 / +46.7%` |

- **Proposed Architecture Notes:** Trigger strictly on `sm_count >= 32 && ncols_x >= 2048 && wave_eff_LT < 0.88`; allocate a small `<= 44 KiB` L2-resident FP32 partial buffer via `ctx.pool()` and reduce in deterministic ascending order (no `atomicAdd`, CUDA Graph safe, mirroring `mul_mat_q_stream_k_fixup`).

---

## PR #5 (Fork-Only / Not Upstreamable As Written): CPU `Q8_0` FlashAttention Split-KV (`neq1 <= 8`)

- **Upstream Status:** **FORK-ONLY.** Direct audit against pristine upstream `e300919` confirmed that the `+4 net LOC` split-KV widening (`patches/02_cpu_avx2_kernels.patch`) depends entirely on fork-only symbols (`use_q8_avx2`, `call_gqa_q8`, `is_cand2_path`, `is_pre_cand2_avx2`, `split_max_q`, `nq_split`, and the 5-argument `ggml_flash_attn_ext_reduce_partials`).
- **Upstream Gap:** In `e300919`, `ggml/src/ggml-cpu/ops.cpp` only enables split-KV for `neq1 == 1 && neq3 == 1` on `F32`/`F16` KV (`use_split_kv_path`), has no CPU `Q8_0` AVX2 GQA FlashAttention split path, and `ggml-cpu.c` has no `nq_split` work-buffer multiplier.
- **Path If Ever Proposed Upstream:** Either (a) open an upstream RFC for the full CPU `Q8_0` AVX2 GQA FlashAttention subsystem first, or (b) redesign independently to extend upstream's existing `F16`/`F32` split-KV path from `neq1 == 1` to small batches `neq1 <= 8`, with new `test-backend-ops` coverage. Do not submit the fork diff as-is.

---

## Archived / Dropped Candidates

- **Former PR #6 (CUDA `DKQ=512` `F16` long-context `fattn-tile` dispatch) - DROPPED:** Direct audit of upstream `e300919` (`ggml/src/ggml-cuda/fattn.cu`) confirmed that upstream `can_use_vector_kernel` requires `Q->ne[0] <= 256` and has no `D=512` vector kernel (`w3_d512_ok` and `flash_attn_ext_vec_d512` are fork-only). On upstream `master`, Pascal already dispatches `DKQ=512` to `BEST_FATTN_KERNEL_TILE` for all sequence lengths and batch sizes, so this patch is a no-op upstream (it belongs only as a dispatch guard inside any future PR proposing a `D=512` vector kernel).

---

## Pre-Submission Checklist for Human Author

Before opening any PR on `ggml-org/llama.cpp`:
1. Create a fresh branch from latest upstream `ggml-org/llama.cpp` `master` and apply only the target standalone patch (zero fork flags).
2. Run upstream tests (`test-sampling`, `test-backend-ops`) and a standalone stock-`master` E2E or `llama-bench` measurement; verify clean compilation under `-Wall -Wextra -Wpedantic`.
3. Commit with real Git identity (no placeholder author/email) and include `Assisted-by: <assistant>` if an AI tool assisted with code or tests.
4. Write a concise PR description personally using `.github/pull_request_template.md` verbatim (keep `## Requirements` and fill in `AI usage disclosure: YES - ...`), referencing any related upstream issue (e.g. `#18556` for PR #1).

See also: [SYSTEM_MODEL_V3_2.md](SYSTEM_MODEL_V3_2.md) and [STAGE2A_FALSIFICATION_REPORT.md](STAGE2A_FALSIFICATION_REPORT.md).
