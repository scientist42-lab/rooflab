---
name: rooflab-ab-gate
description: >-
  Executes the mandatory rooflab build, unit-test, 3-pair alternating interleaved A/B
  benchmark, bit-exact parity gate, and live router VRAM/Swap verification workflow
  for llama.cpp changes. Use whenever building, testing, or landing any change in
  ./llama.cpp.
---

# `rooflab` Build, A/B & Live Router Gate

Use this skill for every code or preset change in `./llama.cpp`.

## Hard Invariants (Never Violate)

1. **0% Quality Loss:** `q8_0/q8_0` KV on tight-VRAM presets; native `f16/f16` KV exclusively on `gemma4-e2b` / `gemma4-e2b-spec`; zero hidden PPL/KLD degradation.
2. **Peak VRAM `< 3,900 MiB`** and **`Delta-Swap <= 0 MiB`** (`worker_vmswap = 0 kB`) on EVERY preset (measured solo, no heavy background jobs).
3. **Disk Headroom:** `df ./ai-stack >= 5 GiB`.
4. **Core Dumps Off:** Prefix every `llama-*` / `test-*` command with `ulimit -c 0`.
5. **No `sudo`:** Never run privileged commands directly.
6. **Untouched References:** Never modify `./llama.cpp-baseline` or `./tests/e2e/`.
7. **Port `11434` Closed:** Zero Ollama processes.
8. **Router Binary Protection:** NEVER run `llm-ctl.sh restart` (it prefers `llama.cpp-opt`). Always hot-reload `models.ini` via `curl -sf "http://127.0.0.1:8081/models?reload=1"` and unload via `POST http://127.0.0.1:8081/models/unload`.
9. **Zero Em/En-Dashes:** Never emit `\u2014` or `\u2013` in any code, comment, log, artifact, doc, or reply.

## Step 1: Build

Always reset `PATH` so `.orchestra/bin/as` and `~/.local/bin/as` do not shadow GNU `as`.
Static `ccache 4.14.3` and `mold 3.0.0` are installed cleanly (without `as`) in `$HOME/.local/opt/build-tools/bin`:

```bash
export PATH=$HOME/.local/opt/build-tools/bin:/usr/bin:/bin:/opt/cuda/bin
export NVCC_PREPEND_FLAGS="--threads 0"
cmake --build ./llama.cpp/build \
  --target llama-cli llama-server llama-bench test-backend-ops -j6
```

*(Note: `NVCC_PREPEND_FLAGS="--threads 0"` parallelizes `nvcc` internal CUDA codegen per `.cu` translation unit, speeding up heavy CUDA template slices like `mmq.cu` and `fattn-vec.cuh` by `2..4x` alongside `ccache` + `mold`.)*

To enable `ccache` (10 GiB compressed cache) + `mold` on a clean candidate boundary:
```bash
PATH=$HOME/.local/opt/build-tools/bin:/usr/bin:/bin:/opt/cuda/bin \
cmake -B ./llama.cpp/build \
  -DCMAKE_C_COMPILER_LAUNCHER=$HOME/.local/opt/build-tools/bin/ccache \
  -DCMAKE_CXX_COMPILER_LAUNCHER=$HOME/.local/opt/build-tools/bin/ccache \
  -DCMAKE_CUDA_COMPILER_LAUNCHER=$HOME/.local/opt/build-tools/bin/ccache \
  -DCMAKE_EXE_LINKER_FLAGS="-fuse-ld=mold" \
  -DCMAKE_SHARED_LINKER_FLAGS="-fuse-ld=mold"
```

(If running sandboxed and Ninja reports read-only `.ninja_lock`, retry the exact command with `BypassSandbox: true`.)

## Step 2: Diff-Aware Audit Matrix & Unit Tests (2x-Turbo Protocol)

Note: `test-backend-ops -o` matches full op names like `MUL_MAT(...)`, so never anchor with `^(...)$`.
- **Diff-Aware Audit Matrix (0% Safety Loss, cuts ~10..12 min/slice):**
  - **Config / Python / GGUF-Only Slices (`0` changes in `ggml/` or `src/`):** Do NOT re-run `45,831` `ggml` backend tests. Verify `13/13` binary SHA-256 unchanged, GGUF SHA-256 & schema, config dry-run (`diff=0`), `0` em/en-dashes, A/B + parity/KLD, VRAM `< 3,900 MiB`, `VmSwap = 0 kB`, and router hot-reload.
  - **CUDA-Only Kernel Slices (`0` changes in `ggml-cpu/`):** Run `ptx_gate` (`0 B` spill), targeted op ON/OFF, and full `CUDA0` (`20,883`); skip redundant `CPU 24,948`.
  - **Host / C++ / Speculation Slices (`0` changes in `ggml-cpu/` or `ggml-cuda/`):** Run targeted op tests + `test-llama-mmap` + `test-speculative-rejection-sampling` + `test-arg-parser` + full runtime parity/KLD per slice.
  - **Mandatory Campaign Final Gate:** Run ONE full unfiltered cumulative audit (`CPU 24,948/24,948` via `test-shard --workers 6` + `CUDA0 20,883/20,883` + aux tests) after the final slice lands.
- During active worker iteration, run ONLY the targeted modified op regex (seconds instead of minutes) and record binary SHA-256 via `rooflab stats bin-hash <binary>`.
- **4..5x Faster Full CPU Audit (`-j 6` native + optional `--mode shard` crash isolation):** Use `rooflab test-shard` (defaults to native `-j 6` on CPU so 100% of ops AND composite graph tests like `MOE_REDUCE` run in parallel in `~3.8 min` instead of `~15 min`; pass `--mode shard` for multi-process crash isolation if diagnosing a `SIGABRT`; GPU `CUDA0` stays safely single-worker):

```bash
ulimit -c 0
BIN=./llama.cpp/build/bin
# Fast parallel crash-isolated full CPU audit (~3 min instead of ~15 min):
PYTHONPATH=. \
  python3 -m rooflab test-shard "$BIN/test-backend-ops" --backend CPU --workers 6
# Safe single-worker CUDA0 full audit:
PYTHONPATH=. \
  python3 -m rooflab test-shard "$BIN/test-backend-ops" --backend CUDA0
# Targeted worker inner-loop (<15 s):
$BIN/test-backend-ops test -b CUDA0 -o 'MUL_MAT$|MUL_MAT_ID|SSM_CONV|RMS_NORM|SOFT_MAX|SUB|CPY|CONCAT|FLASH_ATTN_EXT|SWIGLU|GLU'
$BIN/test-backend-ops test -b CPU -o 'MUL_MAT$|MUL_MAT_ID|FLASH_ATTN_EXT|GLU|ADD$|MUL$'
$BIN/test-quantize-fns
$BIN/test-llama-mmap
```

*(For single-command end-to-end verification combining `bin-hash`, targeted pre-test, `wait-cool`, alternating `OFF/ON` pairs via `--kill-switch`, bit-exact parity, VRAM/Swap cap, and `Student-t 95% CI`, use `python3 -m rooflab gate --binary ... --kill-switch ... --cmd "..." --check-parity --adaptive-max 5 --md`.)*

## Step 2b: Thermal Cooldown + Fast-Path Micro-Bench Gate (< 5 s before Slow E2E A/B)

After any `cmake --build`, wait for CPU temps to settle before starting latency-sensitive benchmarks (prevents `DRIFT_CONTAMINATED` Pair-1 artifacts from 100 C build heat):
```bash
PYTHONPATH=. \
  python3 -m rooflab stats wait-cool --max-temp 80 --max-wait 30
```
Before spending 15-20 minutes on E2E server A/B benchmarks, verify isolated kernel wins first:
- **CUDA kernels:** Run `rooflab cuda-bench sass-audit` (`0 B` `.local` spill, target occupancy/regs) + isolated micro-benchmark via `rooflab cuda-bench` (`t_ci95_low > 0` above noise).
- **CPU kernels:** Run `PYTHONPATH=. python3 -m rooflab perf run -- <microbench>` to catch low IPC, cache-miss/false-sharing spikes, or 45 W PL1 throttling early.

## Step 3: Statistical Uncertainty & Adaptive Alternating A/B + Parity Gate

Every optimization MUST carry a runtime kill-switch env var during verification, pass `rooflab gate` (or alternating server suite), AND pipe all paired OFF/ON arrays through `rooflab` uncertainty analysis:

```bash
ulimit -c 0
python3 -m rooflab gate \
  --binary ./llama.cpp/build/bin/llama-bench \
  --kill-switch "<KILL_SWITCH>=1" \
  --cmd "./llama.cpp/build/bin/llama-bench -m <model.gguf> -n 128" \
  --pairs 3 --check-parity --md

PYTHONPATH=. \
  python3 -m rooflab stats ab --off "<v1,v2,v3>" --on "<v1,v2,v3>" --md
```

- **Adaptive Pair-Count Rule (2x-Turbo Early-Stop & Lean Reviewer):**
  - Always discard 1 pre-warm run to prevent cold-`mmap` Pair-1 drift.
  - **Worker:** Start with `N = 3`. If `3/3` wins AND `t_ci95_low_pct > +0.8%` (clearly above `tg CV 0.53%` noise floor, no `DRIFT_CONTAMINATED`), trigger **`EARLY_STOP STAT_WIN` at `N = 3`**! Only expand to `N = 5..7` warmed pairs for borderline effects (`+0.2%..+0.8%` or `2/3`).
  - **Reviewer:** Run lean independent confirmation with `N = 3` on the primary target preset(s) + full `BIT-EXACT`/KLD parity + VRAM/Swap check instead of duplicating the full 4-model `N = 7` worker matrix.
  - **Single-Load Multi-Prompt A/B:** On `13..20 GiB` MoE models, run all prompt suites (`en_tech`, `de_uml`, `code`, `pp512`) inside ONE model load per `OFF`/`ON` half-pair to eliminate cold-`mmap` reloads.
  - `DRIFT_CONTAMINATED`: discard run, warm hardware longer, and repeat (log CPU/GPU clocks via `rooflab stats telemetry`).
  - Calibrate host noise floor via `rooflab stats aa --values "<6..8 identical runs>"` before campaigns and pass `--noise-floor`.
- **Mandatory Multilingual Prompt Coverage:** Any speculative/vocab/drafter/routing change MUST be verified across English (`en_tech`), German umlauts (`de_uml`), and Code (`code_cpp` / `code_refactor`) to catch OOV regressions (e.g. Cand 1).
- **Mandatory Autoregressive KLD Check (`-ub 16`):** Any Attention/KV/Loop/Quant change that can alter logits MUST run autoregressive `llama-perplexity --kl-divergence -ub 16` (NOT single-batch `-ub 512`, which masked `V4a` `+10.63%` PPL!).
- **KEEP criteria:** `STAT_WIN` across target suite with zero regression on other suites, `100% BIT-EXACT` greedy parity (or proven `< 1e-5` FP32 equivalence / `KLD <= 0.001`), `100%` unit tests PASS, `Peak VRAM < 3,900 MiB`, `VmSwap = 0 kB`.
- **REVERT criteria:** `NEUTRAL_OR_UNDERPOWERED` after `N=5..7`, regression on any prompt class (`en_tech`/`de_uml`/`code`), or unexpected parity/KLD drift. Revert cleanly immediately and record exact CI numbers in the ledger.

## Step 4: Live Router Verification & Clean Idle

1. Hot-reload: `curl -sf "http://127.0.0.1:8081/models?reload=1"`
2. Verify all presets (`sot`, `96k`, `128k` + `8K`/`16K`, `256k` solo) against `Peak VRAM < 3,900 MiB` and `Delta-Swap <= 0 MiB`.
3. Verify `ROUTER_HTTP=200`, `OPENWEBUI_HTTP=200`, `PORT_11434_CLOSED=True`, and unload all models so GPU returns to clean idle (`~153..266 MiB`).
4. Sync `./autotune/sync-presets.py` whenever `models.ini` changes.
