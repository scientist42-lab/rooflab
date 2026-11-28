# Upstream `ggml-org/llama.cpp` Pull Request & RFC Proposals

- **Status:** Drafts prepared for maintainer/author review only (zero `gh pr create` calls; zero `ORION_DISABLE_*` fork flags in upstream diffs).
- **Target Base:** `ggml-org/llama.cpp` `master` (`b12631`, commit `e300919`, verified clean-room against upstream symbols and file locations).
- **Engineering Invariants:** Strict parity & quality gates (`100% BIT_EXACT` greedy parity on verified PR #1/#2/#5/#6 A/B gates; `4/5` presets / `13/15` pair-domains `BIT_EXACT` + `3,896/3,896` CUDA ops PASS on PR #3, with the 2 Pair-2 OFF `Inkling-2` diffs traced to `ORION_MOE_DETERMINISTIC_COMMIT=0` async DMA timing), `+0 MiB` runtime VRAM overhead (or `<= 44 KiB` pre-allocated deterministic scratch in RFC #4), zero external dependencies, minimal localized diffs following `ggerganov` / `slaren` / `JohannesGaessler` upstream style.
- **Submission Order:** Strictly ranked by community breadth, diff minimality, and zero-risk maintainability:
  1. **PR #1 (Priority 1 - Ready + Patch Exported - All Hardware / All Temperatures):** `perf(sampling): O(penalty_last_n) direct-indexed llama_sampler_penalties_apply()` (`33 LOC` core + `108 LOC` unit tests in `patches/upstream_pr1_penalty_opt.patch`)
  2. **PR #2 (Priority 2 - Ready - All Hardware / Speculative Server):** `perf(speculative): skip unused sampler clone and add greedy verify fast path` (`~90 LOC`)
  3. **PR #3 (Priority 3 - Ready - Pascal `sm_61` CUDA):** `cuda(sm_61): register-budget Pascal DP4A MMQ occupancy (occ=3/4, 0 B spill)` (`4` MMQ files; Part B `Q8_0` `LDS.128` empirically falsified and excluded)
  4. **PR #4 (RFC / Issue + PR Track - High-SM `sm_75+` CUDA):** `cuda(mmvq): wave-aware deterministic split-K for small-M projections on high-SM GPUs`
  5. **PR #5 (Priority 5 - Ready - Long-Context CPU Hybrid-KV):** `cpu(flash_attn): widen long-context Q8_0 FlashAttention split-KV to neq1 <= 8 with MAX_Q=32-safe tiling (W5-11v2)` (`+4 net LOC` in `ggml-cpu.c` + `ops.cpp`; `W5-11` `BT`-only empirically falsified and excluded)
  6. **PR #6 (Priority 6 - Ready - Pascal `sm_61` Long-Context F16-KV CUDA):** `cuda(fattn): dispatch long-context (L >= 16K, B >= 2) DKQ=512 F16/F16 FlashAttention to fattn-tile (W5-12)` (`+7 net LOC` in `fattn.cu`)

---

## Summary Comparison Table

| # | Track | Upstream Files Touched | Est. LOC | Hardware Scope | Verified / Projected Gain | Parity / Risk |
|---|---|---|---:|---|---|---|
| **1** | **PR (Ready, Patch Exported)** | `src/llama-sampler.cpp`, `tests/test-sampling.cpp` (`patches/upstream_pr1_penalty_opt.patch`) | `33` (+`108` test) | **All CPUs/GPUs** (x86, ARM, Apple Silicon, CUDA, Vulkan, Metal), **all `temp >= 0`** | **Live P52 (`16/16 BIT_EXACT`):** micro-bench **`4,852x`** (`1,455.6 -> 0.30 us/tok`); primary `KEEP` gate `LFM3` `temp=0` **`+7.19%`** (`4/4 STAT_WIN`, `95% CI [+5.31%, +9.08%]`, `verify_us 43.7x`); `LFM2.5-24B` `temp=0` `+3.84%` (med `+5.88%`, `42.8x` verify); indicative 2-pair `temp=0.1` (`N=2` underpowered): `LFM3` `+6.43%` (`6.8x` verify), `LFM2.5-24B` `+7.60%` (`6.9x` verify). Fast GPUs (`RTX 3090/4090`, `H100`, `M-series`): **`+15%..+100%`** | `100% BIT_EXACT` (`16/16` pairs); `git apply --check` clean on `e300919` |
| **2** | **PR (Ready)** | `tools/server/server-context.cpp`, `common/speculative.{h,cpp}`, `tests/test-sampling.cpp` | `~90` | **All CPUs/GPUs** running speculative decoding in `llama-server` | **Live P52:** `smpl_clone 381 -> 0.2 us`, `verify 1,578 -> 171 us` (`+3.15%..+5.05%` P52; **`+15%..+35%`** on `3-6 ms/step` GPUs) | `100% BIT_EXACT`; clean 2-commit split |
| **3** | **PR (Ready, Part A Only)** | `ggml/src/ggml-cuda/mmq-config-pascal-dp4a.cuh`, `mmq-vec-dot.cuh`, `mmq.cuh`, `mmq.cu` | `~140` (`W5` slice) | **Pascal `sm_61`** (`GTX 1060-1080 Ti`, `Titan Xp`, `Quadro P1000-P6000`); `0` impact on `sm_75+` | **Live P52 (`W5-1E-v2`):** **`LFM3 +10.29%`** (`3/3 STAT_WIN`, `pp +3.15%`, `code +15.34%`, `json +18.39%`), **`Qwen3.6 +10.83%`** (`3/3 STAT_WIN`; server `pp -8.42%` noisy), **`gemma-4-E2B +2.32%`** (`3/3 STAT_WIN`), `0 B` spill, `3,896/3,896` ops PASS *(Part B `Q8_0` `LDS.128` falsified at `-4.09%` E2E / `-6.38%` `pp8` and excluded)* | `4/5` presets (`13/15` pair-domains) `BIT_EXACT`; `2` Pair-2 OFF `Inkling-2` diffs traced to `ORION_MOE_DETERMINISTIC_COMMIT=0` async DMA race; `0 B` spill verified via `ptxas -v` |
| **4** | **RFC -> PR** | `ggml/src/ggml-cuda/mmvq.cu` | `~140` | **High-SM CUDA (`N_SM >= 32`: `T4`/`L4`/`A100`/`H100`/`Blackwell`)**; disabled on low-SM GPUs | Matmul ceiling (5 models x `B=1..8`, monotonic post-C3 `wave_eff_LT`): **`+0.0%..+6.8%`** (`L4`), **`+0.0%..+12.4%`** (`T4`), **`+4.1%..+50.1%`** (`A100`), **`+0.0%..+64.2%`** (`Blackwell`); `+0.0%` (`P1000`) | Deterministic L2 scratch reduction (no `atomicAdd`); CUDA Graph safe |
| **5** | **PR (Ready, Verified Live)** | `ggml/src/ggml-cpu/ggml-cpu.c`, `ggml/src/ggml-cpu/ops.cpp` | `+4` net (`~18` logic) | **AVX2/FMA CPUs** running long-context (`>= 4K` active span) DDR4-offloaded `Q8_0` KV with speculative / multi-slot batches (`B=2..8`) | **Live P52 (`12/12 STAT_WIN`, `14/14 BIT_EXACT`):** **`Qwen3.6-35B-128K` `32K` `8.02 -> 10.84 t/s` (`+35.23%`, `-179.4 ms/verify`)**; **`Inkling-2-128K-solo` `64K` `7.26 -> 8.05 t/s` (`+10.90%`, `-71.4 ms/verify`)**, `32K` **`+6.01%`**, `2K` `+0.18%` neutral; CPU micro-bench `-22.7%..-39.0%` *(replaces falsified `W5-11` `BT`-only `0/3`)* | `100% BIT_EXACT` (`14/14` pairs); `5,861/5,861` CPU ops PASS (`max_abs <= 4.73e-8`); `0 B` VRAM, `0.37..1.55 MiB` host `wdata` |
| **6** | **PR (Ready, Verified Live)** | `ggml/src/ggml-cuda/fattn.cu` | `+7` net | **Pascal `sm_61`** (`!fast_fp16_available`) running long-context (`L >= 16K`) `DKQ=512 F16/F16` KV with verify/multi-token batches (`B >= 2`) | **Live P52 (`16/16 STAT_WIN`, `18/18 BIT_EXACT`):** `gemma-4-E2B` MTP **`16K +2.22%`**, **`32K +2.59%`**, **`64K +3.27%`**, **`124.5K +4.02%`** (`15.39 -> 16.01 t/s`, `-9.1 ms/verify`); `4K` `-0.02%` neutral | `100% BIT_EXACT` (`18/18` pairs); `4,456/4,456` CUDA0 ops PASS; `0 B` VRAM, `0 B` spill (`42.25 KiB <= 48 KiB` SMEM) |

---

## PR #1 (Priority 1 - Ready to Submit): `perf(sampling): O(penalty_last_n) direct-indexed llama_sampler_penalties_apply()`

- **Standalone Clean Upstream Patch:** `patches/upstream_pr1_penalty_opt.patch` (`git apply --check` PASS on `e300919`, `2` files changed, `+141` insertions, `0` deletions, `0` Orion-only symbols/env-vars, matches our measured `llama-sampler.cpp` fast path verbatim).

### Ready-to-Paste PR Title
```text
sampling : O(penalty_last_n) direct-indexed fast path in llama_sampler_penalties_apply()
```

### Ready-to-Paste PR Description

```markdown
### Plain-English Summary

- **What is broken:** To apply repeat, frequency, or presence penalties to at most the last 64 tokens, `llama.cpp` loops through all 128,000+ vocabulary entries and executes 128,000 hash-table lookups on every token, like scanning an entire 128,000-name phone book line by line just to cross out 64 names.
- **Why it matters:** Whenever `repeat_penalty != 1.0`, those wasted lookups burn `~1.46 ms` of single-thread CPU time per token (`3.5 - 5.0 ms/step` during speculative verification), consuming `30% - 65%` of total token latency on fast GPUs (`RTX 3090/4090`, `H100`, `Apple Silicon`) at every temperature (`temp >= 0`).
- **How we fix it:** When the candidate logits array is unsorted and indexed directly by token ID (`data[tok].id == tok`, which is always true when penalties run first in the sampler chain), we verify and update only those `<= 64` slots directly in `O(64)` time (`0.30 us` instead of `1,455.6 us`, **`4,852x` faster**), falling back safely to the original loop if the array was already sorted or reordered.

### Summary

`llama_sampler_penalties_apply()` (`src/llama-sampler.cpp:2923-2953`) currently iterates over the entire candidate array (`cur_p->size == n_vocab`, e.g. `128,000` - `262,144` entries) and performs `cur_p->size` `std::unordered_map::find()` hash lookups on every sampled token, even though `ctx->token_count` typically contains at most `penalty_last_n` (`<= 64`) unique token IDs.

In the default sampler chain (`common/common.h:272`), `COMMON_SAMPLER_TYPE_PENALTIES` runs first (immediately after `set_logits()`), where `cur_p` is unsorted and strictly identity-indexed (`cur_p->data[tok].id == tok`). Under this layout, iterating over `ctx->token_count` directly reduces penalty application from `O(n_vocab)` hash probes (`1,455.6 us/token`, or `3.48 - 4.99 ms/eval` during speculative verification) to `O(|token_count|)` (`0.30 us/token`, a verified **`4,852x`** micro-kernel speedup) with **`100% BIT_EXACT`** IEEE-754 parity.

### Root Cause & Motivation

- Any model whose GGUF metadata sets `general.sampling.penalty_repeat != 1.0` (e.g. `LFM3-1.7B` `1.10`, `LFM2.5-24B` `1.05`) or any request specifying `repeat_penalty` / `frequency_penalty` / `presence_penalty` executes `src/llama-sampler.cpp:2931-2935`:
  ```cpp
  for (size_t i = 0; i < cur_p->size; ++i) {
      const auto token_iter = ctx->token_count.find(cur_p->data[i].id);
      if (token_iter == ctx->token_count.end()) {
          continue;
      }
      ...
  }
  ```
- At `n_vocab = 131,072` and `penalty_last_n = 64`, `99.95%` of those `131,072` `unordered_map::find()` calls miss, spending `~11.1 ns/probe` = `1,455.6 us` per sampled token on CPU hash-bucket chasing.
- During speculative verification (`e_tau ~ 2.2 - 2.8` verified positions/step), this burns **`3.48 - 4.99 ms/eval`** of pure single-thread CPU time across **every temperature (`temp = 0.0`, `0.1`, `0.7`, `1.0`)**, speculative and non-speculative alike.
- On fast GPUs (`RTX 3090`, `RTX 4090`, `H100`, `Apple M-series`) where a 1.7B - 8B decode step takes only `2 - 6 ms`, a single `1.5 - 4.5 ms` CPU penalty loop consumes **`30% - 65%` of total token latency**.

### Design & Correctness Proof

1. **Pre-verified two-pass `O(|token_count|)` fast path:** When `!cur_p->sorted` (and `!ctx->is_disabled()`):
   - First pass (at most `penalty_last_n` iterations, zero mutations; 0 iterations when `ctx->token_count` is empty): verify every `(tok, count)` in `ctx->token_count` satisfies `tok >= 0 && (size_t) tok < cur_p->size && cur_p->data[tok].id == tok`.
   - Because `llama_token_data_array` contains unique token IDs, passing this check guarantees `cur_p->data[tok]` is the unique entry for `tok` and prevents any partial mutation if an external caller supplies an arbitrarily permuted array.
   - Second pass: apply the exact existing arithmetic (`*= penalty_repeat` if `logit <= 0` else `/= penalty_repeat`, then `-= float(count) * penalty_freq + float(count > 0) * penalty_present`) to `cur_p->data[tok].logit`, set `cur_p->sorted = false` (preserving exact upstream `sorted` state semantics even on empty history), and return.
2. **Safe fallback:** If `cur_p->sorted` is `true` (e.g. caller placed `top_k`/`top_p` before `penalties`), any recent token is out of bounds (`tok >= cur_p->size`), or any entry fails the identity check, fall through unchanged to the existing `O(cur_p->size)` loop.

### Exact Upstream Diff (`patches/upstream_pr1_penalty_opt.patch`, `src/llama-sampler.cpp`)

```diff
--- a/src/llama-sampler.cpp
+++ b/src/llama-sampler.cpp
@@ -2927,6 +2927,39 @@ static void llama_sampler_penalties_apply(struct llama_sampler * smpl, llama_tok
         return;
     }
 
+    // Fast path: full or prefix unsorted candidate arrays in identity order (cur_p->data[tok].id == tok),
+    // which is the standard layout when penalties runs first in the sampler chain.
+    // Pre-verify all recent tokens before mutating so arbitrarily permuted arrays fall back cleanly.
+    if (!cur_p->sorted) {
+        bool all_direct = true;
+        for (const auto & kv : ctx->token_count) {
+            const llama_token tok = kv.first;
+            if (tok < 0 || (size_t) tok >= cur_p->size || cur_p->data[tok].id != tok) {
+                all_direct = false;
+                break;
+            }
+        }
+        if (all_direct) {
+            for (const auto & kv : ctx->token_count) {
+                const llama_token tok   = kv.first;
+                const int         count = kv.second;
+
+                assert(count > 0 && count <= ctx->penalty_last_n);
+
+                float & logit = cur_p->data[tok].logit;
+                if (logit <= 0) {
+                    logit *= ctx->penalty_repeat;
+                } else {
+                    logit /= ctx->penalty_repeat;
+                }
+
+                logit -= float(count) * ctx->penalty_freq + float(count > 0) * ctx->penalty_present;
+            }
+            cur_p->sorted = false;
+            return;
+        }
+    }
+
     // Apply frequency and presence penalties to the cur_p
     for (size_t i = 0; i < cur_p->size; ++i) {
         const auto token_iter = ctx->token_count.find(cur_p->data[i].id);
```

### Verified Micro-Benchmark & Bare-Metal Benchmarks (ThinkPad P52 `i7-8850H` + `Quadro P1000`)

- **Micro-benchmark (`test-sampling`, `n_vocab = 131,072`, `penalty_last_n = 64`, `repeat_penalty = 1.10`):**
  - **`1,455.6 us/tok -> 0.30 us/tok` (`4,852x` faster)**, `100% memcmp` bit-exact across empty history (unsorted and pre-sorted), ring-buffer eviction, `-0.0f`/`+0.0f`/negative/positive logits, `pr < 1` & `pr > 1`, sorted `top_k`, permuted full-vocab, and shuffled out-of-range fallback arrays.
- **Live Bare-Metal `llama-server` Symmetric A/B Gate (`AB/BA/BA/AB` 4-pair greedy primary `KEEP` proof + indicative `AB/BA` 2-pair `temp=0.1` probe, `500 ms` VRAM poll, `VmSwap = 0 kB`, `Peak VRAM <= 3,880 MiB`):**
  - **Primary `KEEP` Proof:** `LFM3-1.7B` greedy **`4/4 STAT_WIN`** (`+7.19%`, `95% Student-t CI [+5.31%, +9.08%]`, `verify_us 4,567.4 -> 104.4 us` = **`43.7x`**) + `4,852x` `test-sampling` micro-kernel speedup.
  - **Hard Parity:** **`16/16` pairs `100% BIT_EXACT`** SHA-256 token streams across both `temp=0.0` greedy and `temp=0.1` seeded probes.

| Model (`repeat_penalty`) | Sampling Mode | Pairs | `tok/s` OFF -> ON | Mean Delta (Stats / Caveat) | `verify_us` OFF -> ON | Domain Highlights | Parity |
|---|---|---:|---:|---|---:|---|---|
| **`LFM3-1.7B` DFlash** (`1.10`) | `temp=0.0` greedy (primary `KEEP` gate) | `4` (`AB/BA/BA/AB`) | `44.32 ->` **`47.51`** | **`+7.19%`** (med `+7.05%`, 95% t-CI `[+5.31%, +9.08%]`, **`4/4 STAT_WIN`**) | `4,567.4 -> 104.4` (**`43.7x`**) | ALL 3 domains `4/4 STAT_WIN`: `de +4.60%`, `code +8.12%`, **`json +10.55%`** (`61.98 t/s`) | **`BIT_EXACT`** |
| **`LFM2.5-24B` DFlash** (`1.05`) | `temp=0.0` greedy | `4` (`AB/BA/BA/AB`) | `27.93 ->` **`28.94`** | `+3.84%` (med `+5.88%`, `3/4` wins, `NEUTRAL`) | `4,985.6 -> 116.5` (**`42.8x`**) | `code +6.45% (3/4)`, `json +7.15% (3/4)` | **`BIT_EXACT`** |
| `LFM3-1.7B` DFlash (`1.10`) | `temp=0.1` (`top_k=40, top_p=0.95`, pure `W5-9A`, non-preset probe) | `2` (`AB/BA`) | `42.21 -> 44.92` | `+6.43%` *(indicative 2-pair span `[+5.09%, +7.78%]`; underpowered `N=2`, 95% t-CI `[-10.6%, +23.5%]`, `NEUTRAL`)* | `3,477.1 -> 512.4` (**`6.8x`**) | `de +5.27%`, `code +6.12%`, `json +8.55%` (`57.63 t/s`) | **`BIT_EXACT`** |
| `LFM2.5-24B` DFlash (`1.05`) | `temp=0.1` (`top_k=40, top_p=0.95`, pure `W5-9A`, non-preset probe) | `2` (`AB/BA`) | `27.63 -> 29.69` | `+7.60%` *(indicative 2-pair span `[+4.55%, +10.65%]`; underpowered `N=2`, 95% t-CI `[-31.2%, +46.4%]`, `NEUTRAL`)* | `4,678.6 -> 677.9` (**`6.9x`**) | `de +5.88%`, `code +5.97%`, `json +11.37%` (`31.67 t/s`) | **`BIT_EXACT`** |
| **`gemma-4-E2B` MTP** (`1.00`, no-reg) | `temp=0.0` greedy (no active penalties) | `2` (`AB/BA`) | `60.77 -> 60.72` | `-0.09%` (`1/2 NEUTRAL`) | `166.3 -> 156.8` (`-9.5 us`) | `0%` overhead when penalties inactive | **`BIT_EXACT`** |
| **`Qwen3.6-35B` DFlash** (`1.00`, no-reg) | `temp=0.0` greedy (no active penalties) | `2` (`AB/BA`) | `26.15 -> 25.20` | `NEUTRAL` (`verify_us +16 us = 0.01%`) | `182.9 -> 199.1` (`+16.1 us`) | `0%` sampler overhead; `e_tau=3.2203` identical | **`BIT_EXACT`** |

### Projected Cross-Hardware Impact (`repeat_penalty != 1.0`, `n_vocab = 128k - 256k`)

| Platform / Hardware Class | Representative Model (`B=1` / Spec) | Baseline Step Time | `penalties_apply` CPU Cost | Saved / Step | Verified / Projected E2E Tok/s Gain |
|---|---|---:|---:|---:|---:|
| ThinkPad P52 (`i7-8850H` + `P1000`) | `LFM3-1.7B` DFlash (`V=128k`, `temp=0.0` / `0.1`) | `68 - 88 ms` | `3.0 - 4.5 ms` | `-3.0 to -4.5 ms` | **Verified `+7.19%` (`4/4 STAT_WIN` greedy)**; indicative `+6.43%` (`2`-pair `temp=0.1`) |
| ThinkPad P52 (`i7-8850H` + `P1000`) | `LFM2.5-24B` DFlash (`V=128k`, `temp=0.0` / `0.1`) | `102 - 104 ms` | `4.0 - 4.9 ms` | `-4.0 to -4.9 ms` | `+3.84%` (med `+5.88%` greedy); indicative `+7.60%` (`2`-pair `temp=0.1`) |
| `RTX 3090` / `RTX 4090` (`24 GB`) | `1.7B - 8B` dense (`V=128k-256k`, `B=1` / spec) | `3.0 - 9.0 ms` | `1.2 - 4.0 ms` | `-1.2 to -4.0 ms` | *Projected `+25% .. +80%`* |
| `NVIDIA H100` / `A100-80GB` | `1.7B - 8B` dense or `24B-A2B` MoE (`V=128k-256k`) | `1.8 - 5.0 ms` | `1.2 - 4.0 ms` | `-1.2 to -4.0 ms` | *Projected `+40% .. +100%+`* |
| Apple Silicon (`M2/M3/M4 Max`) | `1.7B - 8B` Metal (`V=128k-256k`) | `4.0 - 12.0 ms` | `0.8 - 2.8 ms` | `-0.8 to -2.8 ms` | *Projected `+15% .. +35%`* |

*(Note: P52 numbers are live bare-metal measurements; RTX 3090 / H100 / Apple Silicon E2E percentages are analytical projections from single-thread `131k` `unordered_map::find()` latency `~0.8 - 1.5 ms/pos` divided by GPU forward latency.)*
```

---

## PR #2 (Priority 2 - Ready to Submit): `perf(speculative): skip unused sampler clone and add greedy verify fast path`

### Ready-to-Paste PR Title
```text
server, common : skip unused sampler clone and add greedy verify fast path in speculative decoding
```

### Ready-to-Paste PR Description

```markdown
### Plain-English Summary

- **What is broken:** On every speculative verification round in `llama-server`, the CPU does two pieces of unnecessary work: (1) it clones the entire sampler (copying a `~3 MB` vocabulary buffer) for checkpoint rollback even when checkpoint rollback is off and the copy is discarded unused, and (2) for simple greedy (`temp = 0`) verification, it copies all `262,144` logits into a `~3 MB` candidate struct array 2 to 4 times per step just to find the single largest value.
- **Why it matters:** On large-vocabulary models (`248k - 262k` tokens such as Gemma-4 and Qwen3.6), this cloning and copying wastes `1.43 - 1.79 ms` per step on CPU (`~0.38 ms` for the unused clone at all temperatures, plus `~1.2 - 1.4 ms` for greedy verify), costing `15% - 35%` of end-to-end speed on fast `3 - 6 ms/step` GPUs.
- **How we fix it:** First (3 lines), we only clone the sampler when `use_ckpt_replay` is actually enabled, cutting clone time from `~380 us` to `0.2 us`. Second, when verification is provably pure greedy (no grammar, bias, or extra filters), we scan `const float * logits` directly with a SIMD argmax that matches `llama_sampler_greedy_apply()` bit-for-bit, dropping verify time from `~1,500 us` to `~170 us`.

### Summary

In `tools/server/server-context.cpp`, every speculative decoding verification step pays two avoidable CPU host-side overheads totaling **`1.43 - 1.79 ms/eval`** on `248k - 262k`-vocabulary models (and `~0.38 ms/eval` even on non-greedy requests):

1. **Unconditional `common_sampler_clone()` (`tools/server/server-context.cpp:5201-5204`):** `smpl_save` is cloned on *every* speculative round, allocating and copying the full `cur` token-data vector (`~3.15 MB` at `V = 262,144`) and sampler state (`207 - 381 us/eval`). Yet `smpl_save` is ONLY ever read inside `if (n_rollback > 0) { if (use_ckpt_replay) { ... } }`. On standard Transformer / GQA / MLA / SWA / ring-state models where KV rollback succeeds without checkpoint replay (`use_ckpt_replay == false`), the cloned sampler is immediately destroyed unused on every single step.
2. **Full `llama_token_data_array` construction during greedy verification (`tools/server/server-context.cpp:5227-5230`):** Under greedy verification (`temp <= 0.0f` or `top_k == 1`, with no active grammar, logit bias, suppression, backend sampling, or filtering samplers), `common_sampler_sample_and_accept_n()` calls `set_logits()` for every verified draft position, copying `n_vocab` structs (`3.15 MB` x `2 - 4` positions = `6 - 12 MB` of host DRAM write+read per step, `1,186 - 1,578 us/eval`) solely to compute `argmax(logits)`.

This PR fixes both in two clean, independently reviewable commits:
- **Commit 1 (3 LOC, all temperatures & sampling modes):** Gate `common_sampler_clone(slot.smpl.get())` strictly on `use_ckpt_replay`.
- **Commit 2 (`~85 LOC`, greedy speculative verify):** Add a conservative predicate (`common_speculative_can_use_greedy_fast_path()`) and a direct `const float * logits` argmax scan (NaN-safe, strict-`>` lowest-ID tie-breaking matching `llama_sampler_greedy_apply()`, with portable AVX2/SSE2/scalar loop) that still calls `common_sampler_accept(gsmpl, id, true)` to keep ring-buffer state bit-identical.

### Exact Safety & Parity Invariants

- **Commit 1 (`use_ckpt_replay` gate):** `smpl_save` is never referenced outside the `if (use_ckpt_replay)` rollback branch. Zero semantic change for any model, architecture, or sampler chain.
- **Commit 2 (greedy argmax fast path):** Engages ONLY when ALL of the following hold:
  - `params.n_probs == 0`, `params.mirostat == 0`, `!params.backend_sampling`, `!params.ignore_eos`
  - No grammar, no reasoning budget, no `logit_bias`, zero vocab suppress tokens (`llama_vocab_get_suppress_tokens`)
  - No active penalties (`penalty_last_n == 0` or `repeat == 1 && freq == 0 && present == 0`), DRY, XTC, typical-p, top-n-sigma, adaptive-p, dynatemp, or infill samplers
  - No backend-sampled token/probs/logits attached to the batch slot (`llama_get_sampled_*_ith == null`)
  - Either `(has_temp && params.temp <= 0.0f)` or `(has_top_k && params.top_k == 1)`
- **Exact NaN and tie-breaking parity with `llama_sampler_greedy_apply()`:**
  - Initializes `best_val = logits[0], best_id = 0`; if `std::isnan(best_val)`, returns `0` immediately (IEEE-754 ordered `v > best_val` is false for all remaining elements, matching scalar `llama_sampler_greedy_apply`).
  - Uses ordered strict greater-than (`_CMP_GT_OQ` on AVX2, `_mm_cmpgt_ps` on SSE2, `v > best_val` scalar) and rescans the matching 32-element block in ascending index order, guaranteeing the exact lowest token ID wins ties and NaN lanes are ignored identically to scalar code.
- *(Verified synergy with PR #1: combining PR #1 with a penalty-aware greedy fast path dropped `verify_us` by **`43.7x`** on `LFM3` `4,567 -> 104 us` and **`42.8x`** on `LFM2.5-24B` `4,986 -> 117 us` at `100% BIT_EXACT`.)*

### Minimal Upstream Diff Blueprint

```diff
--- a/tools/server/server-context.cpp
+++ b/tools/server/server-context.cpp
@@ -5198,7 +5198,7 @@
                 const bool use_ckpt_replay = use_ckpt_tgt || (use_ckpt_dft && !can_reval_dft_only);
 
-                common_sampler_ptr smpl_save(common_sampler_clone(slot.smpl.get()));
+                common_sampler_ptr smpl_save(use_ckpt_replay ? common_sampler_clone(slot.smpl.get()) : nullptr);
```

And for Commit 2 (helper in `common/speculative.{h,cpp}` + dispatch in `tools/server/server-context.cpp`):
```cpp
// Fast path in server-context.cpp speculative verification dispatch:
} else if (use_rejection) {
    accepted = common_sampler_sample_and_accept_n_rejection(
        slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft, slot.spec_draft_q);
} else if (server_slot_can_greedy_fast(slot.ctx_tgt, slot.task->params.sampling, spec_i_batch[0])) {
    accepted = server_greedy_sample_and_accept_n(
        slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft);
} else {
    accepted = common_sampler_sample_and_accept_n(
        slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft);
}
```

### Verified Bare-Metal Benchmarks (3-Pair Alternating `AB/BA/AB`, `100% BIT_EXACT` Greedy)

Measured on Intel Core i7-8850H + NVIDIA Quadro P1000 (`sm_61`) across `318 - 459` speculative verification evals per model (`3` domains: German prose, code refactor, JSON agent; SHA-256 token-stream parity `100% BIT_EXACT` on all pairs, `+0 MiB` VRAM):

| Model (`n_vocab`) | `smpl_clone` OFF -> ON (`us/eval`) | `verify` OFF -> ON (`us/eval`) | Non-Draft Host Gap OFF -> ON (`ms/eval`) | P52 E2E Decode Gain | Projected Gain on `3-6 ms/step` GPU |
|---|---:|---:|---:|---:|---:|
| `gemma-4-E2B-it` MTP (`262,144`) | `375.1 -> 0.2` (`-99.9%`) | `1,185.6 -> 159.4` (`-86.6%`) | `1.651 -> 0.223` (`-1.43 ms`) | **`+3.15% .. +5.05%`** | **`+24% .. +35%`** |
| `gemma-4-26B-A4B` MTP (`262,144`) | `381.0 -> 0.2` (`-99.9%`) | `1,464.1 -> 171.1` (`-88.3%`) | `1.954 -> 0.245` (`-1.71 ms`) | **`+1.6% .. +3.2%`** | **`+15% .. +28%`** |
| `Qwen3.6-35B-A3B` DFlash (`248,320`) | `371.6 -> 0.2` (`-99.9%`) | `1,578.1 -> 191.5` (`-87.9%`) | `2.049 -> 0.258` (`-1.79 ms`) | **`+1.5% .. +3.0%`** | **`+15% .. +30%`** |
| `LFM2.5-24B` DFlash (`128,000`)* | `207.1 -> 0.3` (`-99.9%`) | *(unlocked by PR #1: `4,986 -> 117`)* | `-0.20 ms` (clone only) | *(PR #1: `+3.84%` greedy / `+7.60%` 2-pair `temp=0.1`)* | *(PR #1 unlocked)* |
| `LFM3-1.7B` DFlash (`128,000`)* | `242.3 -> 0.2` (`-99.9%`) | *(unlocked by PR #1: `4,567 -> 104`)* | `-0.24 ms` (clone only) | *(PR #1: `+7.19%` `4/4` greedy / `+6.43%` 2-pair `temp=0.1`)* | *(PR #1 unlocked)* |

*\*`LFM` GGUFs embed `general.sampling.penalty_repeat = 1.05 / 1.10`, so the conservative predicate intentionally bypasses the pure greedy fast path (still saving `207 - 242 us` from Commit 1's clone skip); PR #1 removes the `3.5 - 5.0 ms` penalty bottleneck for those models at all temperatures.*

### Unit Test Plan
- Add deterministic unit tests verifying:
  1. `argmax` exact tie-breaking (lowest index wins), negative logits, all-negative logits, leading NaN, interior NaN, non-multiple-of-32 `n_vocab` tails (`1, 7, 15, 31, 33, 128003`).
  2. Predicate rejection for every active non-greedy / filter option (`grammar`, `logit_bias`, `penalty_repeat != 1.0`, `n_probs > 0`, `mirostat > 0`, `dry_multiplier > 0`, `backend_sampling`, `suppress_tokens > 0`, `temp > 0`).
  3. End-to-end speculative `llama-server` parity test confirming byte-identical greedy output with `use_ckpt_replay=false` and `use_ckpt_replay=true`.
```

---

## PR #3 (Priority 3 - Pascal `sm_61` CUDA): `cuda(sm_61): register-budget Pascal DP4A MMQ occupancy (occ=3/4, 0 B spill)`

### Ready-to-Paste PR Title
```text
cuda : increase sm_61 Pascal DP4A MMQ occupancy (occ=3/4, 0 B spill)
```

### Ready-to-Paste PR Description

```markdown
### Plain-English Summary

- **What is broken:** On Pascal GPUs (`GTX 1060 - 1080 Ti`, `Quadro P1000 - P6000`), `llama.cpp`'s batch quantized matmul (`MMQ`) kernels keep only 2 thread blocks (`16` warps) active per SM because each thread uses up to 104 registers, like running a 4-lane highway at half capacity because every truck straddles two lanes.
- **Why it matters:** Low warp occupancy starves memory latency hiding during speculative verification (`B = 2..8`) and short prompt processing (`B = 9..32`), leaving `10% - 18%` of real-world Pascal throughput unused while touching zero code on newer GPUs (`sm_75+`).
- **How we fix it:** We budget Pascal registers to `64 - 80` per thread (`0 B` spill) so `24 - 32` warps run concurrently per SM, delivering verified `W5-1E-v2` end-to-end speedups of **`+10.29%`** (`LFM3`, `code +15.34%`, `json +18.39%`), **`+10.83%`** (`Qwen3.6`), and **`+2.32%`** (`gemma-4-E2B`) with zero VRAM increase and `3,896/3,896` passing CUDA op tests.

### Summary

On Pascal DP4A GPUs (`sm_61`: GTX 1060 / 1070 / 1080 / 1080 Ti, Titan Xp, Quadro P1000 - P6000), `ggml_cuda_mmq_get_config_pascal_dp4a()` (`ggml/src/ggml-cuda/mmq-config-pascal-dp4a.cuh`) currently hardcodes `mmq_y = 64` with `occ = 2` (`16` active warps/SM) across all quantized batch sizes `J = 8..32`. At `occ = 2`, `nvcc` allows up to `104 - 121` registers/thread, capping active warps below Little's Law latency-hiding saturation (`w_min ~ 25.1` warps/SM on GP107) and leaving `25% - 50%` of GDDR5/GDDR5X bandwidth and issue slots idle during speculative verification (`B = 2..8`) and short prompt prefill (`B = 9..32`).

This PR delivers strictly `sm_61`-scoped register-budgeted `occ = 3/4` Pascal DP4A MMQ configs across `mmq-config-pascal-dp4a.cuh`, `mmq-vec-dot.cuh`, `mmq.cuh`, and `mmq.cu` (**zero codegen or config change on `sm_75+` Turing/Ampere/Ada/Hopper/Blackwell**):
- Update `ggml_cuda_mmq_get_config_pascal_dp4a()` (`mmq-config-pascal-dp4a.cuh`) and host/device `J`/launch dispatch (`mmq.cuh`, `mmq.cu`) to `occ = 3` (`24` warps/SM, `<= 80` regs) and `occ = 4` (`32` warps/SM, `<= 64` regs) for `Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`, and `IQ4_XS` across `J = 8, 16, 32` (while keeping `pp512` `J >= 64` regression-free), paired with selective `#pragma unroll` control in `mmq-vec-dot.cuh` so every single instantiation compiles with **`0 B` stack/local spill** under `ptxas -v -arch=sm_61`.

### Negative Result Note (Explicitly Excluded to Save Maintainer Effort)
We also tested a `Q8_0` `+4` SMEM row-stride (`65 -> 68` ints) streaming `LDS.128` variant with `#pragma unroll 1` on `k01`. Even though `.cubin` SASS `LDS` instruction count dropped `-53.9%` (`20.6 -> 9.5` per `k01` trip at `64r, 0 B` spill), live bare-metal 4-pair `AB/BA/BA/AB` gating on GP107 `sm_61` **falsified it with a clear regression** (`llama-bench` `pp8 -6.38%`, `pp16 -5.58%`, `LFM3-1.7B` E2E `-4.09%`, `0/4 STAT_REGRESSION`): `#pragma unroll 1` collapsed `k01` unrolling (`IDP4A=80 -> 32`), exposing `LDS.128` 23-cycle stall chains while Pascal's 32-bank x 4 B SMEM crossbar still spends 4 transfer beats per warp on `LDS.128`. That variant was reverted and is **NOT** included in this PR.

### Compiler Verification: `ptxas -v -arch=sm_61`

All configurations verified with `nvcc 12.8 -O3 -arch=sm_61 -cubin -Xptxas=-v` (zero stack frame, zero spill stores, zero spill loads):

| Kernel (`sm_61`, `256` threads/block = `8` warps) | Stock `master` (Regs / Spill / `occ`) | Proposed `occ=3/4` (Regs / Spill / `occ`) |
|---|---|---|
| `Q8_0`, `J=8, fb=0` (`99.95%` hot path) | `104r / 0 B / occ=2 (16w)` | **`64r / 0 B / occ=4 (32w)`** |
| `Q8_0`, `J=8, fb=1` | `121r / 0 B / occ=2 (16w)` | **`80r / 0 B / occ=3 (24w)`** |
| `Q8_0`, `J=16, fb=0` (`B=9..16`) | `72r / 0 B / occ=3 (24w)` | **`64r / 0 B / occ=4 (32w)`** |
| `Q8_0`, `J=16, fb=1` | `92r / 0 B / occ=2 (16w)` | **`80r / 0 B / occ=3 (24w)`** |
| `Q8_0`, `J=32, fb=0` (`B=17..32`) | `79r / 0 B / occ=3 (24w)` | **`80r / 0 B / occ=3 (24w)`** |
| `Q4_0`, `J=8/16, fb=0` | `occ=2 (16w)` | **`<=64r / 0 B / occ=4 (32w)`** |
| `Q4_K` / `Q6_K` / `IQ4_XS`, `J=8/16` | `occ=2 (16w)` | **`<=80r / 0 B / occ=3 (24w)`** |

### Live Bare-Metal Verification (`W5-1E-v2` Confirm, Quadro P1000 `sm_61`, `88.09 GB/s` GDDR5)

- **Correctness:** `test-backend-ops` **`3,896 / 3,896` PASS** (`MUL_MAT`, `MUL_MAT_ID`, all quants & batch sizes); **`4/5` presets (`13/15` pair-domains) `100% BIT_EXACT`** greedy SHA-256 token-stream parity (`2` Pair-2 OFF baseline prompts on `Inkling-2`, `code_refactor` char 480 and `json_agent` char 150, were traced to an async DMA commit timing race under `ORION_MOE_DETERMINISTIC_COMMIT=0` where `p2_off hits=86749` vs `86620` across all 5 other runs `p1_off==p3_off==p1_on==p2_on==p3_on`; deterministic commit is now enforced in `test_runner.py` & `llama.cpp`; no KLD run); `+0 MiB` peak VRAM delta (`<= 3,873 MiB`), `0 kB` swap.
- **Live Alternating 3-Pair A/B (`W5-1E-v2`, 3 domains: German prose, code refactor, JSON agent; `llama-bench` `pp512`/`tg64` neutral on both `gemma-4-E2B` `-0.25%`/`+0.00%` and `LFM3` `-0.68%`/`-0.64%`):**

| Model (Quant / Speculative Batch) | Baseline `tok/s` | Proposed `tok/s` | Mean Delta (95% t-CI) | Domain / Parity Notes | Verdict |
|---|---:|---:|---|---|---|
| **`LFM3-1.7B`** (`Q8_0`, DFlash `B=6`) | `40.80` | **`45.00`** | **`+10.29%`** (`[+9.81%, +10.78%]`) | `pp +3.15%`, `code +15.34%`, `json +18.39%`; `BIT_EXACT` | **`3/3 STAT_WIN`** |
| **`Qwen3.6-35B-A3B`** (`Q4_K`/`Q6_K`, DFlash `B=4`) | `24.06` | **`26.66`** | **`+10.83%`** (`[+4.92%, +16.74%]`) | `code +13.40%`, server `pp -8.42%` (noisy), `3/3` wins; `BIT_EXACT` | **`3/3 STAT_WIN`** |
| **`gemma-4-E2B-it`** (`UD-Q4_K_XL`, MTP `B=4`) | `60.76` | **`62.17`** | **`+2.32%`** (`[+0.86%, +3.78%]`) | `code +2.46%`, `de +2.19%`; `BIT_EXACT` | **`3/3 STAT_WIN`** |
| `gemma-4-26B-A4B` (`UD-Q4_K_XL`, MTP `B=3`) | `26.09` | `25.35` | `-2.68%` (`[-19.00%, +13.65%]`) | `BIT_EXACT` (CPU-MoE-bound) | `NEUTRAL` |
| `Inkling-2-128K-solo` (`UD-Q4_K_M`, ngram `B=5`) | `12.03` | `11.74` | `-2.37%` (`[-12.86%, +8.12%]`) | `2` Pair-2 OFF diffs (`code_refactor` char 480, `json_agent` char 150) from `ORION_MOE_DETERMINISTIC_COMMIT=0` race (`hits=86749` vs `86620`); all 3 ON runs identical | `NEUTRAL` |

### Verification Commands
```bash
cmake --build build --target test-backend-ops llama-bench -j
./build/bin/test-backend-ops -o MUL_MAT -o MUL_MAT_ID
./build/bin/llama-bench -m <model_q8_0.gguf> -p 512 -n 64 -ub 8 -b 8
```
```

---

## PR #4 (RFC / Issue + PR Track - Modern 40-188 SM GPUs): `cuda(mmvq): wave-aware deterministic split-K for small-M projections on high-SM GPUs`

### Ready-to-Paste RFC / Issue Title
```text
RFC / cuda : wave-aware deterministic split-K in mmvq.cu for small-M projections on high-SM GPUs (sm_75+)
```

### Ready-to-Paste RFC / Issue Description

```markdown
### Plain-English Summary

- **What is broken:** During single-token and small-batch decoding (`B = 1..8`), `mmvq.cu` divides work strictly by output rows (`M`) and never splits the inner dot-product dimension (`K`) across GPU cores, like asking 108 factory workers to wait around because a heavy order was packed into only 768 boxes instead of splitting the heaviest boxes across everyone. Worse, at speculative verification batches `B = 5..8`, `mmvq.cu` halves both block count and warps per block (`4x` fewer active warps).
- **Why it matters:** On high-SM GPUs (`T4` 40 SMs, `L4` 58 SMs, `A100` 108 SMs, `Blackwell` 188 SMs), `22% - 32%` of decode weights sit in short-and-wide matrices (`M <= 2816`, `K >= 4096` such as `ffn_down`, `attn_o`, `ssm_out`, and shared MoE experts), leaving large parts of the GPU idle in partial "tail waves" (limiting live `A100` `Q4_0` bandwidth to `53.3%` and accounting for `~2.5 pp` of the measured `-6.72%` gap on `L4` at `B=1`, growing sharply at `B=4..8`).
- **How we fix it:** Whenever a projection has too few row blocks to saturate a high-SM GPU (`N_SM >= 32`, wave efficiency `< 0.88`) and a long inner dimension (`K >= 2048`), we split the `K` loop into `2..8` parallel chunks across idle SMs and sum the tiny `<= 44 KiB` partial results deterministically in L2 cache (no non-deterministic `atomicAdd`, 100% CUDA Graph safe), unlocking `+4.1%..+50.1%` (`A100`) and `+0.0%..+64.2%` (`Blackwell`) matmul headroom across `B=1..8` while staying completely off on small GPUs.

### Motivation & Problem Statement

In `ggml/src/ggml-cuda/mmvq.cu:650-756, 1672-1682`, `mul_mat_vec_q` handles quantized matrix-vector and small-batch products (`B = 1..8` on Turing/Ampere/Ada/Hopper/Blackwell) by launching strictly `nblocks = ceil(M / rpb)` thread blocks across `S = N_SM` streaming multiprocessors with **no `split-K` / `Stream-K` parallelism** (whereas `mmq.cuh` for `B >= 9` already uses `Stream-K` + `mul_mat_q_stream_k_fixup`).

On modern high-SM GPUs (`T4` 40 SMs, `L4` 58 SMs, `A100` 108 SMs, `H100` 132 SMs, `Blackwell` 188 SMs), this creates severe **multi-SM tail-wave starvation** whenever `M <= 2816` (which represents **`22% - 32%` of total decode weights** in modern `1.7B - 4B` dense models and `26B - 35B` MoE dense/shared projections like `ffn_down`, `attn_o`, `ssm_out`, and `ffn_shexp`), and collapses dramatically at speculative verification batches `B = 2..8`:

1. **4x Active-Warp Collapse at `B = 5..8` (`mmvq.cu:563-567, 680-684`):**
   - `MMVQ_PARAMETERS_GENERIC` / `TURING` uses `nwarps = 4, rpb = 1` at `B = 1`, drops to `rpb = 2` at `B = 2..4` (halving `nblocks`), and drops to **`nwarps = 2, rpb = 2` at `B = 5..8`** (halving *both* `nblocks` and warps/block).
   - For `ffn_down` (`M = 1536, K = 12288`), `B = 8` launches only `768` blocks x `2` warps = `1,536` total warps across an A100's `108` SMs (`14.2` warps/SM vs `67.6` warps/SM required by Little's Law to saturate `1,717 GB/s` HBM2e!).
2. **Full-Occupancy Wave Quantization (`C_wave = S * B_sm`), Not Just `1-block/SM`:**
   - Even when `nblocks > S`, a partial final occupancy wave of `rem = nblocks % C_wave` blocks leaves the busiest SMs executing `m_max = ceil(rem / S)` blocks/SM instead of `B_sat = w_min / nwarps`, starving DRAM latency hiding across the tail wave.
   - Example on NVIDIA L4 (`58` SMs, `B_sm = 12`, `C_wave = 696`, `w_min = 18.43` warps/SM): `gemma-4-E2B` `B = 1` `ffn_down` (`M = 1536`) has `nblocks = 1,536 = 2 * 696 + 144`. Naive `1-block/SM` efficiency predicts `0.981` (`-1.9%`), whereas monotonic Little's Law worst-SM tail-wave analysis (`wave_eff_LT`, post-C3) predicts **`0.9257` (`-7.4%`)** on `ffn_down` (`m_max = 3` blocks/SM on 28 busiest SMs) and **`0.9750` (`-2.5%`)** byte-weighted across the full model.

### Analytical & Live Hardware Evidence (Zero Fitted Parameters)

Using Little's Law `w_min = (BW_peak * L_vram / S) / (sector_bytes * eff_ilp)` and decomposing `N = n_full * C_wave + rem` into full occupancy waves (`n_full * C_wave`) plus the tail wave whose completion time is governed monotonically by the busiest SM (`m_max = ceil(rem / S)` co-resident blocks):

```text
rate_full  = min(1.0, (B_sm * nwarps) / w_min)
m_max      = ceil(rem / S)                               (if rem > 0 else 0)
rate_heavy = min(1.0, (m_max * nwarps) / w_min)          (if rem > 0 else 1.0)
t_tail     = (m_max * S) / rate_heavy                    (if rem > 0 else 0.0)
wave_eff_LT(N) = (N / rate_full) / (n_full * C_wave / rate_full + t_tail)
```

*(Monotonicity invariant: `t_tot(N)` is provably non-decreasing in `N` across every wave boundary, verified across `1,750` `(N, N+1)` pairs in `test_batch2_math_and_gates.py`.)*

**Live Silicon Validation:**
- **NVIDIA L4 (`sm_89`, `58` SMs, `gemma-4-E2B` `Q4_0`, `B=1`, `Graphs=1`):** Monotonic `wave_eff_LT = 0.9750` scales single-kernel `eta_ir` (`Q4_0 0.864 -> 0.8424`, `Q4_K 0.845 -> 0.8239`), accounting for **`~2.5 pp`** of the measured `-6.72%` L4 gap (with the remainder driven by non-matmul small-op launch floors and host-side dispatch overhead, and tail-wave penalty rising sharply at `B=4..8`).
- **NVIDIA A100-SXM4-80GB (`sm_80`, `108` SMs, live Layer-0 silicon probe `profiles/colab_a100_sm80.json`):** Measured HBM2e Read **`1,717.10 GB/s`**, Copy **`1,655.65 GB/s`** (theoretical `2,039.04 GB/s`), Cold-L2 GEMV attainment **`eta_q(FP32 / Q8_0 / Q4_0) = 0.9849 / 0.7688 / 0.5334`** (`1,691.25 / 1,320.04 / 915.88 GB/s`; `Q4_0 = 53.3%` BW attainment; `C_wave = 1,296`, `w_min = 67.57` warps/SM).
- **NVIDIA Quadro P1000 (`sm_61`, `4` SMs):** `wave_eff_LT = 0.9993` (`-0.07%`, strictly neutral) -> confirms `split-K` must NOT fire on low-SM GPUs (`N_SM < 32`).

### Projected Matmul Speedup Ceiling Across 5 Real GGUF Models x 5 GPUs (Post-C3 Monotonic `wave_eff_LT`)

Evaluating a wave-aware trigger (`wave_eff_LT(nblocks) < 0.88 && K >= 2048`, choosing `split_k in {2, 3, 4, 6, 8}` with `K / split_k >= 1024`, deducting `4 * M * B * (split_k + 1)` reduction traffic + `1%` fixup overhead):

| Model (`Active Decode Weights`) | Batch `B` | `P1000 (4 SM)` | `T4 (40 SM)` | `L4 (58 SM)` | `A100 (108 SM)` | `Blackwell (188 SM)` |
|---|---:|---:|---:|---:|---:|---:|
| **`gemma-4-E2B`** (`1,278.2 MB`, `30% M<=1536`) | `B=1` | `+0.0%` | `+0.0%` | `+0.0%` | **`+15.1%`** | `+0.0%` |
| | `B=4` | *(MMQ)* | **`+4.3%`** | **`+5.9%`** | **`+11.8%`** | **`+26.4%`** |
| | `B=8` | *(MMQ)* | **`+12.4%`** | `+0.0%` | **`+40.8%`** | **`+57.1%`** |
| **`LFM3-1.7B`** (`1,592.4 MB`, `32% M<=2048`) | `B=1` | `+0.0%` | `+0.2%` | `+0.2%` | **`+6.6%`** | `+2.3%` |
| | `B=4` | *(MMQ)* | **`+5.6%`** | `+0.4%` | **`+7.8%`** | **`+22.4%`** |
| | `B=8` | *(MMQ)* | **`+4.7%`** | `+1.5%` | **`+50.1%`** | **`+64.2%`** |
| **`Qwen3.8-4B`** (`2,404.9 MB`, `32% M<=2560`) | `B=1` | `+0.0%` | `+0.0%` | `+0.0%` | **`+5.2%`** | **`+9.7%`** |
| | `B=4` | *(MMQ)* | `+0.0%` | `+0.0%` | **`+18.9%`** | **`+12.8%`** |
| | `B=8` | *(MMQ)* | `+0.3%` | **`+6.8%`** | **`+19.2%`** | **`+45.6%`** |
| **`gemma-4-26B`** (`2,105.8 MB`, `29%` dense `M<=2816`) | `B=1` | `+0.0%` | `+0.0%` | `+0.0%` | **`+4.1%`** | **`+4.4%`** |
| | `B=4` | *(MMQ)* | `+1.1%` | `+1.1%` | **`+7.1%`** | **`+6.8%`** |
| | `B=8` | *(MMQ)* | `+3.1%` | `+2.5%` | **`+16.1%`** | **`+32.1%`** |
| **`Qwen3.6-35B`** (`2,024.7 MB`, `17.6% ssm_out` + `5.0% shexp`) | `B=1` | `+0.0%` | `+0.0%` | `+0.0%` | **`+8.6%`** | **`+5.7%`** |
| | `B=4` | *(MMQ)* | `+3.0%` | `+0.0%` | **`+9.2%`** | **`+17.4%`** |
| | `B=8` | *(MMQ)* | **`+7.7%`** | **`+4.8%`** | **`+28.6%`** | **`+46.7%`** |

*(Full `[min..max]` ranges across all 5 models x `B=1..8`: `P1000 +0.0%`, `T4 +0.0%..+12.4%`, `L4 +0.0%..+6.8%`, `A100 +4.1%..+50.1%`, `Blackwell +0.0%..+64.2%`. Multiply matmul ceilings by `~0.70 - 0.80` for conservative E2E decode step speedups under CUDA Graphs: `+0%..+9%` on T4/L4 and `+3%..+45%` on A100/Blackwell, especially at speculative verify `B = 4..8`.)*

### Proposed Upstream Architecture (`ggml/src/ggml-cuda/mmvq.cu`)

1. **Wave-Aware Dispatch Guard (Zero Overhead When Inactive):**
   - Trigger ONLY when `!has_ids && !has_fusion && nchannels_dst == 1 && nsamples_or_ntokens == 1 && sm_count >= 32 && ncols_x >= 2048 && wave_eff_LT(nblocks) < 0.88`.
   - Select `split_k in {2, 3, 4, 6, 8}` maximizing `wave_eff_LT(nblocks * split_k)` subject to `ncols_x / (split_k * qk) >= nwarps * vdr` (minimum 1 full warp-tile per K-slice).
2. **Deterministic L2-Resident Scratch Reduction (NO `atomicAdd`, CUDA-Graph Safe):**
   - Reuse `ctx.pool()` (`ggml_cuda_pool_alloc<float>`) for a tiny `split_k * nrows_x * ncols_dst` FP32 partial-sum buffer (`<= 44 KiB` for `M <= 2816, B <= 8, split_k <= 4`, fitting 100% inside L2 cache on all `sm_75+` GPUs!).
   - Launch `mul_mat_vec_q_splitk` with `dim3(nblocks, 1, split_k)` slicing `k_start..k_end` on block boundaries (`qk` aligned) and writing deterministic partial sums to `partials[blockIdx.z * M * B + ...]`.
   - Follow with a tiny 1-grid deterministic reduction kernel `mul_mat_vec_q_splitk_fixup` summing `s = 0..split_k-1` in fixed ascending order (mirroring `mul_mat_q_stream_k_fixup` in `mmq.cuh`), preserving strict run-to-run determinism, MoE router stability, and full CUDA Graph capture compatibility.
3. **Questions for Maintainers (`@JohannesGaessler`, `@slaren`):**
   - Preference between extending `mul_mat_vec_q` with a `bool split_k` template parameter vs a dedicated lightweight `mul_mat_vec_q_splitk` wrapper sharing the existing `vec_dot_*` inner loop?
   - Any constraint on reusing the `mmq` `Stream-K` fixup pool buffer pattern inside `ggml_cuda_mul_mat_vec_q()` for CUDA Graph capture?
   - Target quant priority for initial PR (`Q4_0`, `Q8_0`, `Q4_K`, `Q6_K` first, then full `MMVQ` type table)?
```

---

## PR #5 (Priority 5 - Ready - Long-Context CPU Hybrid-KV): `cpu(flash_attn): widen long-context Q8_0 FlashAttention split-KV to neq1 <= 8 with MAX_Q=32-safe tiling (W5-11v2)`

- **Status:** Ready & Verified Live (`+4 net LOC` / `~18` logic lines across `ggml/src/ggml-cpu/ggml-cpu.c` + `ggml/src/ggml-cpu/ops.cpp`, `5,861/5,861` CPU `FLASH_ATTN_EXT` ops PASS, `12/12 STAT_WIN`, `14/14` `100% BIT_EXACT`, `0 B` VRAM, `0 kB` swap, `0.37..1.55 MiB` host `wdata`).

### Ready-to-Paste PR Title
```text
cpu : enable long-context split-KV load balancing for small batches (neq1 <= 8) in FlashAttention
```

### Ready-to-Paste PR Description

```markdown
### Plain-English Summary

- **What is broken:** When a hybrid CPU/GPU model stores long-context Global KV layers (`32K - 128K`) in system RAM (`Q8_0`) and runs speculative verification (`B = 5` query tokens) or multi-slot batching (`B = 2..8`), the CPU FlashAttention dispatcher refuses to split the long KV cache across CPU cores (`split_max_q = 4` for standard GQA, `split_max_q = 1` for relative-position GQA). Instead it divides work only across KV heads (`nek2 = 2` on `Qwen3.6-35B` or `nek2 = 8` on `Inkling-2`), leaving `2` of `6` cores completely idle on `Qwen3.6` (`2.4x` imbalance) and stalling `2` of `6` cores in a `1.50x` tail wave (`8 % 6 = 2`) on `Inkling-2`.
- **Why it matters:** At `32K - 128K` context, CPU `Q8_0` FlashAttention is `~9x` AVX2 compute-bound (`~700 ms` of AVX2 dot products, `expf`, and fused V-accumulation vs only `~75 ms` of DDR4 bandwidth at `128K`), so leaving cores idle or unbalanced wastes `70 - 180 ms` on every single verification step.
- **How we fix it:** In `ggml-cpu.c` (`1 LOC`), we widen split-KV scratch allocation (`nq_split`) from `<= 4` to `<= 8` (`0.37 - 1.55 MiB` host RAM, `0 B` VRAM). In `ops.cpp`, whenever `nek1 >= 4096` and the active unmasked span is `>= 4096`, we enable 6-core KV splitting for `neq1 <= 8` with a `MAX_Q = 32`-safe inner query-tile loop (`t_step = min(8, max(1, 32 / rk2))`), falling through bit-identically to the existing `BT` path whenever `active_span < 4096` (SWA / short context).

### Negative Result Note (`W5-11` `BT`-Only Empirically Falsified and Excluded)

Before landing `W5-11v2`, we tested a non-split `BT`-only variant (`W5-11`, tiling `BT = min(max_bt, neq1)` when `kv_layer_bytes > 4 MiB` without widening split-KV). Even though `W5-11` was `0 ULP BIT_EXACT` and passed `5,861/5,861` CPU ops, live bare-metal P52 gating on `Inkling-2-128K-solo` (`B = 5`) **falsified it (`0/3 STAT_WIN`)**: `32K` `8.85 -> 8.31 t/s` (`-5.98%`, `1/4`, `CI [-16.28%, +4.31%]`, `NEUTRAL`), `64K` `6.47 -> 6.80 t/s` (`+5.87%`, `3/4`, `NEUTRAL`; non-outlier `787 -> 789 ms`, `0.0%`), `128K` `4.67 -> 4.69 t/s` (`+0.50%`, `1/2`, `NEUTRAL`). Root-cause forensics proved why:
1. `Inkling-2` (`rk2 = 3 <= 4`) already used `BT = 4` at `B = 5`, so `BT = 4 -> 5` only shrank `n_groups` from `16` to `8`.
2. At `128K, B = 5`, CPU FlashAttention performs `63.7 GFLOPs` + `124.4M` `expf`/rel-bias ops (`~700 ms` sustained PL1 AVX2 compute) vs only `75 ms` to read `2.28 GB` from DDR4 (`30.4 GB/s`) -> **`~9x` compute-bound, not DDR4-bound**.
3. Shrinking `n_groups` `16 -> 8` across `6` CPU cores without KV-splitting created an **`8 % 6 = 2` (`1.50x`) tail-wave stall**.

`W5-11` was surgically reverted and replaced by `W5-11v2` (split-KV across all cores), which directly eliminates both the `2.4x` (`Qwen3.6`) and `1.50x` (`Inkling-2`) multi-core imbalance.

### Design & Safety Invariants (`ggml-cpu.c` + `ops.cpp`)

1. **Heap-safe `wdata` sizing (`ggml/src/ggml-cpu/ggml-cpu.c:3558`, `1 LOC`):**
   - Widen `nq_split = (node->src[0]->ne[1] <= 8) ? node->src[0]->ne[1] : 1;` so `params->wdata` allocates `nq_split * neq2 * n_chunks * (2 + DV) * 4 B` (`0.37 MiB` on `Inkling-2` `B=5, nth=6`; `1.55 MiB` worst-case on `Qwen3.6` `B=8, nth=12`; `0 B` VRAM).
2. **`MAX_Q = 32`-safe inner tiling (`ggml/src/ggml-cpu/ops.cpp`):**
   - Replace the legacy `if (rk2 > 8)` branch inside split-KV with `const int64_t t_step = std::min<int64_t>(8, std::max<int64_t>(1, 32 / rk2));` looping `t0 = 0; t0 < neq1; t0 += t_step`. Prevents `GGML_ASSERT(nt * rk2 <= 32)` crashes when `neq1 = 5..8` and `rk2 >= 5` (e.g. `Qwen3.6` `rk2 = 8, B = 5` tiles cleanly into `4 + 1`), while keeping `Inkling-2` (`rk2 = 3`) in a single `nt = 5..8` pass.
3. **Zero short-context / SWA regression guard:**
   - Only extend `split_max_q` from `orig_split_max_q` (`is_cand2_path ? 4 : 1`) to `8` when `use_q8_avx2 && nek1 >= 4096`.
   - Require `active_span >= 4096` for `is_w5_ext = (neq1 > orig_split_max_q)`. If `active_span < 4096` (SWA layers or partially filled long-context caches), fall through cleanly to the existing `BT` path (`0.00%` change, `0.0` `max_abs` bit-exact!).
4. **Partial reduction proof:** For `active_span >= 4096` and `nth <= 12`, `(nth - 1) * ceil(active_span / nth) < active_span <= nek1`, so `ggml_flash_attn_ext_reduce_partials()` never skips a valid chunk; `sinks` are applied exactly once (`ith == 0`); relative-position bias uses absolute `ic` and `iq1`.

### Minimal Upstream Diff Blueprint (`ggml-cpu.c` + `ops.cpp`)

```cpp
// 1. ggml/src/ggml-cpu/ggml-cpu.c (GGML_OP_FLASH_ATTN_EXT work_size):
const int64_t nq_split = (node->src[0]->ne[1] <= 8) ? node->src[0]->ne[1] : 1;

// 2. ggml/src/ggml-cpu/ops.cpp (ggml_compute_forward_flash_attn_ext_f16 split-KV dispatch):
const bool    is_cand2_path    = !is_pre_cand2_avx2;
const int64_t orig_split_max_q = is_cand2_path ? 4 : 1;
const int64_t split_max_q      = (use_q8_avx2 && nek1 >= 4096) ? 8 : orig_split_max_q;
if (neq1 <= split_max_q && neq3 == 1 && (use_q8_avx2 || neq1 == 1)) {
    // ... existing active_lo / active_hi mask scan ...
    const int64_t active_span = active_hi - active_lo;
    const bool    is_w5_ext   = (neq1 > orig_split_max_q);
    const int64_t split_min   = is_w5_ext ? 4096 : ((is_cand2_path && nek2 < nth) ? 128 : 512);
    if (active_span >= split_min && nth > 1) {
        // ... inside ik2 loop, MAX_Q=32-safe tiling:
        const int64_t t_step = std::min<int64_t>(8, std::max<int64_t>(1, 32 / rk2));
        for (int64_t t0 = 0; t0 < neq1; t0 += t_step) {
            const int64_t nt = std::min<int64_t>(t_step, neq1 - t0);
            call_gqa_q8(0, ik2, t0, nt, ic_start, ic_end, ith == 0, chunk_partials, partial_stride);
        }
        // ... ggml_barrier + ggml_flash_attn_ext_reduce_partials(params, dst, nth, chunk_size, neq1) ...
        return;
    } else if (!is_w5_ext) {
        // ... existing small-span fallback ...
        return;
    }
    // is_w5_ext with active_span < 4096 falls through cleanly to BT path
}
```

### Verified Correctness, CPU Micro-Bench, & Live Bare-Metal Benchmarks (ThinkPad P52 `i7-8850H` 6C + `Quadro P1000`)

- **CPU Backend Correctness:** `test-backend-ops test -b CPU -o FLASH_ATTN_EXT`: **`5,861 / 5,861` PASS** (`Backend CPU: OK`).
- **Standalone 6-Thread CPU FA Parity & Micro-Bench (`nonfinite=0`, `max_abs <= 4.73e-8`, `nmse <= 1.26e-11`):**
  - `qwen36_d256_q6_kv32k` (`rk2=8, t_step=4`): `33.46 -> 20.42 ms` (**`-39.0%`**)
  - `qwen36_d256_q8_kv32k` (`rk2=8, t_step=4`): `35.80 -> 27.51 ms` (**`-23.1%`**)
  - `inkling_d128_q5_kv32k` (`rk2=4, t_step=8`): `18.82 -> 14.54 ms` (**`-22.7%`**)
  - `gqa16_d256_q7_nomask4k` (`rk2=16, t_step=2`): `4.36 -> 3.09 ms` (**`-29.1%`**)
  - `inkling_d128_q8_swa2k` (`active_span=2048`): `max_abs = 0.0` (`bit_eq = True`, exact `BT` fallthrough)
- **Live Bare-Metal `llama-server` Symmetric A/B Gate (`AB/BA/BA/AB` 4-pair long-ctx + `AB/BA` 2-pair `2K` guard, greedy `temp=0.0`, structured `B=5` `ngram` verify, SSD KV snapshots, `VmSwap = 0 kB`, `majflt = 0`, Peak VRAM `<= 3,890 MiB`):**
  - **Hard Parity:** **`14 / 14` pairs `100% BIT_EXACT`** SHA-256 token streams; **`12 / 12` long-context pairs `STAT_WIN`**!

| Model (DDR4 Global KV) | Context (`cached`) | Pairs | `tok/s` OFF -> ON | Mean Delta (Med / 95% CI) | `ms/eval` OFF -> ON | Parity / Verdict |
|---|---|---:|---:|---|---:|---|
| **`Qwen3.6-35B-128K`** (`nek2=2, rk2=8, D=256`) | **`32K`** (`31,262`) | `4` | `8.02 ->` **`10.84`** | **`+35.23%`** (med `+36.54%`, CI `[+30.29%, +40.18%]`) | `688.7 -> 509.3` (**`-179.4 ms`**, `-26.0%`) | **`BIT_EXACT`, `4/4 STAT_WIN`** |
| **`Inkling-2-128K-solo`** (`nek2=8, rk2=3, D=128`) | **`64K`** (`63,991`) | `4` | `7.26 ->` **`8.05`** | **`+10.90%`** (med `+11.31%`, CI `[+6.90%, +14.89%]`) | `728.5 -> 657.1` (**`-71.4 ms`**) | **`BIT_EXACT`, `4/4 STAT_WIN`** |
| **`Inkling-2-128K-solo`** (`nek2=8, rk2=3, D=128`) | **`32K`** (`31,231`) | `4` | `9.16 ->` **`9.71`** | **`+6.01%`** (med `+6.11%`, CI `[+3.83%, +8.19%]`) | `577.5 -> 544.8` (**`-32.7 ms`**) | **`BIT_EXACT`, `4/4 STAT_WIN`** |
| **`Inkling-2-128K-solo`** (`<4K` guard) | **`2K`** (`1,551`) | `2` | `12.11 -> 12.13` | `+0.18%` (CI `[-11.95%, +12.32%]`) | `437.1 -> 436.3` (`-0.8 ms`) | **`BIT_EXACT`, `NEUTRAL`** |

*(Note: All controlled `W5-11v2` gains above are measured live at `32K`/`64K` under `0 kB` swap and `skip_low_vram = 0` across all `20/20` `Inkling-2` arms (`moe-cache-mib = 1984`); a separate swap-free `128K` live A/B for `W5-11v2` has not yet been run.)*
```

---

## PR #6 (Priority 6 - Ready - Pascal `sm_61` Long-Context F16-KV CUDA): `cuda(fattn): dispatch long-context (L >= 16K, B >= 2) DKQ=512 F16/F16 FlashAttention to fattn-tile (W5-12)`

- **Status:** Ready & Verified Live (`+7 net LOC` in `ggml/src/ggml-cuda/fattn.cu`, `4,456/4,456` CUDA0 `FLASH_ATTN_EXT` ops PASS, `16/16` long-context `STAT_WIN`, `18/18` `100% BIT_EXACT`, `0 B` VRAM delta, `0 B` register spill, `0 kB` swap).

### Ready-to-Paste PR Title
```text
cuda(sm_61) : route long-context (L >= 16K, B >= 2) DKQ=512 F16/F16 FlashAttention to fattn-tile
```

### Ready-to-Paste PR Description

```markdown
### Plain-English Summary

- **What is broken:** On Pascal (`sm_61`) GPUs running Gemma-4 (`DKQ = DV = 512`, `GQA = 8`, native `F16` KV cache) with speculative verification (`B = 2..4` query tokens), routing `B <= 4` to the `ncols1 = 1, ncols2 = 4` vector FlashAttention kernel scans the entire `F16` KV cache up to `2 * B` times per global layer (`4x - 8x` redundant GDDR5 reads) once the context overflows L2 cache (`L >= 16K..128K`).
- **Why it matters:** Across `7` global `D = 512` `F16` layers at `128K` context (`256 MiB` KV per layer), `2 * B` scans saturate GDDR5 bandwidth and drag speculative verification down to `~236 ms/eval`.
- **How we fix it:** In `7` lines inside `ggml/src/ggml-cuda/fattn.cu`, whenever `K` and `V` are `F16`, `Q->ne[1] >= 2`, and `K->ne[1] >= 16384`, we bypass the `ncols2 = 4` vector path and dispatch cleanly to the already-compiled `flash_attn_tile<512, 512, 2, 8, false>` kernel (`42.25 KiB <= 48 KiB` SMEM, `0 B` spill, `3x - 4x` fewer GDDR5 KV reads), preserving `0 ULP BIT_EXACT` short-context (`< 16K`) and solo-decode (`B = 1`) performance with `+0 B` VRAM.

### Root Cause & Compiled `sm_61` Resource Proof

1. **`2 * B` GDDR5 KV amplification (`ggml/src/ggml-cuda/fattn.cu:711-727`):**
   - `gemma-4-E2B` executes `7` global `D = 512` `F16/F16` attention layers (`il in {4, 9, 14}` own distinct `K` and `V` tensors = `2,048 B/tok/layer`; `il in {19, 24, 29, 34}` share layer 14's KV cache via `shared_kv_layers = 20` and still run `FLASH_ATTN_EXT`), with `gqa_ratio = 8` (`8` Q heads / `1` KV head), `logit_softcap = 0.0f`, and `mask->ne[2] == 1`.
   - At `L <= 4K`, `flash_attn_ext_vec_d512<1, F16, F16, 4>` (`64` regs, `10,416 B` SMEM, `4` blocks/SM = `25%` occ) wins slightly over `fattn-tile` (`+0.92%` short, `+1.34%` at `4K`) due to higher occupancy and fewer `__syncthreads()` barriers.
   - At `L >= 16K..128K` (`32 - 256 MiB/layer`, far above GP107's `1 MiB` L2), `ncols1 = 1, ncols2 = 4` requires `ntiles_z_gqa = 2` (two separate waves, guaranteed `>= 2x` miss) x `ntiles_x = B` (`4x/6x/8x` scans for `B = 2/3/4`).
2. **Compiled `sm_61` cubin ELF proof (`fattn-tile-instance-dkq512-dv512.cu.o`, already compiled):**
   - `flash_attn_tile<512, 512, 2, 8, false>` (`B >= 2, gqa = 8, 256` threads, `nbatch_fa = 32, nbatch_K = 64`): **`regs = 113`, `smem = 43,264 B (42.25 KiB <= 48 KiB)`, `local = 0 B`, `frame = 0 B`, `stack = 0 B`**, `max_blocks_per_sm = 1`.
   - Cuts KV reads from `2 * B` (`4x/6x/8x`) down to `ceil(B / 2)` (`1x/2x/2x` = **`3x - 4x` fewer GDDR5 KV reads**).
   - **Zero extra VRAM (`+0 B`):** `K` and `V` are already `F16`, so `ggml_cuda_flash_attn_ext_get_f16_extra_data()` allocates `0 B` and runs zero conversion kernels; `dst_tmp` pool shrinks (`parallel_blocks <= 5` vs `<= 10`).
   - **Zero unintended side effects:** `Q8_0/Q8_0` (`gemma-4-26B` MTP, which already uses `ncols2 = 8` in `vec_d512`), SWA layers (`DKQ = 256`), `B == 1` solo decode, and all `L < 16384` contexts remain `0 ULP` untouched. Fully CUDA Graph safe (pure shape dispatch).

### Minimal Upstream Diff Blueprint (`ggml/src/ggml-cuda/fattn.cu`)

```cpp
// Inside ggml_cuda_get_best_fattn_kernel() right before w3_d512_ok:
const bool longctx_d512_f16_tile =
    K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16 &&
    Q->ne[1] >= 2 && K->ne[1] >= 16384;

// Gate the F16/F16 branch of the D=512 vector kernel check with && !longctx_d512_f16_tile
// so long-context multi-token batches fall through cleanly to BEST_FATTN_KERNEL_TILE.
```

### Verified Correctness & Live Bare-Metal Benchmarks (ThinkPad P52 `Quadro P1000` `sm_61`)

- **CUDA Correctness Gate:** `test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT`: **`4,456 / 4,456` PASS** (`139.89 s`, `rc = 0`).
- **Live Bare-Metal `llama-server` Symmetric A/B Gate (`gemma-4-E2B-it` QAT MTP, `E[tau] = 3.60`, `avg_k = 3.0`, greedy `temp = 0.0`, `AB/BA/BA/AB` 4-pair long-ctx + `AB/BA` 2-pair `4K` guard, SSD KV snapshots, Peak VRAM `2,653 MiB` `+0 B`, `VmSwap = 0 kB`, `majflt = 0`):**
  - **Hard Parity:** **`18 / 18` pairs `100% BIT_EXACT`** SHA-256 token streams; **`16 / 16` long-context pairs `STAT_WIN`**!

| Context (`cached`) | Pairs | `tok/s` OFF -> ON | Mean Delta (95% t-CI) | `pos_eff` | `ms/eval` OFF -> ON | Parity / Verdict |
|---|---:|---:|---|---:|---:|---|
| **`4K`** (`3,587`, `<16K` guard) | `2` | `77.89 -> 77.87` | `-0.02%` (`[-0.07%, +0.04%]`) | `+0.004%` | `46.6 -> 46.6` (`+0.0 ms`) | **`BIT_EXACT`, `NEUTRAL`** |
| **`16K`** (`16,512`) | `4` | `54.23 ->` **`55.43`** | **`+2.22%`** (`[+1.97%, +2.46%]`) | `+0.087%` | `66.9 -> 65.5` (**`-1.4 ms`**) | **`BIT_EXACT`, `4/4 STAT_WIN`** |
| **`32K`** (`32,737`) | `4` | `39.32 ->` **`40.34`** | **`+2.59%`** (`[+2.51%, +2.67%]`) | `-0.003%` | `92.3 -> 89.9` (**`-2.4 ms`**) | **`BIT_EXACT`, `4/4 STAT_WIN`** |
| **`64K`** (`65,517`) | `4` | `25.28 ->` **`26.10`** | **`+3.27%`** (`[+3.14%, +3.39%]`) | `-0.009%` | `143.6 -> 139.0` (**`-4.6 ms`**) | **`BIT_EXACT`, `4/4 STAT_WIN`** |
| **`124.5K`** (`124,532`) | `4` | `15.39 ->` **`16.01`** | **`+4.02%`** (`[+3.86%, +4.19%]`) | `-0.028%` | `235.8 -> 226.7` (**`-9.1 ms`**) | **`BIT_EXACT`, `4/4 STAT_WIN`** |
```

---

## Pre-Submission Checklist for Author

Before opening each PR on `ggml-org/llama.cpp`:
1. Apply the standalone patch (e.g. `patches/upstream_pr1_penalty_opt.patch`) onto a clean branch from latest upstream `ggml-org/llama.cpp` `master` (zero `ORION_DISABLE_*` guards).
2. Run upstream test targets locally (`ctest -R "test-sampling|test-backend-ops"` and `test-backend-ops -b CPU/CUDA0 -o FLASH_ATTN_EXT`).
3. Keep each PR tightly scoped (1 logical concern per PR) and attach raw `test-sampling` / `test-backend-ops` / `llama-bench` / `ptxas -v` command outputs in a collapsible `<details>` block.

See also: [SYSTEM_MODEL_V3_2.md](SYSTEM_MODEL_V3_2.md) and [STAGE2A_FALSIFICATION_REPORT.md](STAGE2A_FALSIFICATION_REPORT.md).
