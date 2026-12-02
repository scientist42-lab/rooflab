---
name: rooflab-kernel-evolve
description: >-
  Runs an autonomous single-slice Measure-Hypothesize-Implement-Gate-Keep/Revert
  optimization loop (inspired by karpathy/autoresearch and OpenEvolve) for llama.cpp
  on target host hardware. Use for systematic overnight or multi-slice performance
  engineering sessions targeting physical hardware limits.
---

# `rooflab` Kernel Evolve Loop

Use this skill together with `rooflab-roofline-audit` and `rooflab-ab-gate` when executing
multi-slice optimization campaigns on `./llama.cpp`.

## Autonomous Single-Slice Protocol

Read `./inference/CONSTRAINTS.md` and `./orion_opt/program.md` first.
Then repeat strictly ONE hypothesis per cycle:

1. **PRE-AUDIT & NOISE FLOOR:** Before a multi-slice campaign, run `rooflab inspect <model.gguf>` (Weight-Space-READ: entropy, outliers, MoE fan-out, pitfalls) and `rooflab stats aa` (6..8 identical warmed runs) to calibrate the exact host noise floor (`sigma_AA`, `MDE_95%`).
2. **MEASURE:** Collect `ORION_SPLIT_PROFILE=1`, `ORION_SPLIT_PROFILE=2` (MoE copy), `ORION_CPU_PROFILE=1`, and `rooflab stats telemetry` on the target regime (`128K` 1s, `128K` 8s, `19.2K` long-ctx, or `pp128`).
3. **ROOFLINE FILTER:** Apply `rooflab-roofline-audit`. Reject any idea whose target op already exceeds `85%` of its physical bus ceiling unless it reduces bytes moved, improves cache hit rate, or breaks the `B=1` wall via speculation/batching.
4. **COOLDOWN + FAST-PATH L2-COLD MICRO-BENCH (< 5 s):** Run `rooflab stats wait-cool --max-temp 80 --max-wait 30` after builds so Pair 1 does not start at 100 C PL1 heat. Validate isolated kernel gain via `ptx_gate.py` / `rooflab cuda-bench` (`0 B` spill, `orion_nvbench_lite.cuh` 2x-L2 cold flush to block fake warm-L2 wins) or `rooflab perf run` (CPU) before spending 20 minutes on E2E server A/B. Track multi-variant kernel exploration via `rooflab evolve` (MAP-Elites archive + 5-stage anti-cheat gate). For flag/preset tuning, use `rooflab doe morris` / `taguchi` (`L4/L8/L9/L16`) instead of brute-force grid sweeps. While a long E2E benchmark runs on Slice `N`, pre-explore Slice `N+1` strictly read-only (`0%` GPU, no edits/builds).
5. **IMPLEMENT WITH KILL-SWITCH:** Make the minimal isolated edit gated by an env kill-switch (`ORION_DISABLE_<SLICE>=1`) so ON and OFF share the exact same binary. Always set `export NVCC_PREPEND_FLAGS="--threads 0"` alongside `ccache` + `mold` for 2..4x faster CUDA `.cu` template rebuilds.
6. **GATE WITH UNCERTAINTY:** Run `rooflab-ab-gate` (`rooflab test-shard` for 4..5x faster CPU full tests + `rooflab gate` one-shot alternating AB/BA with 95% Student-`t` CI, `MDE_95%`, thermal drift check, adaptive `N=5..7` in the `0.3..2.0%` grey zone, mandatory `en_tech`/`de_uml`/`code` prompts, plus autoregressive `llama-perplexity --kl-divergence -ub 16` when logits/KV/loops change).
7. **DECIDE & LOG:**
   - If it passes all gates (`STAT_WIN`, zero regressions, parity PASS, `< 3,900 MiB` VRAM, `0 kB` swap): **KEEP**, append to the SHA-256 hash-chained ledger (`ledger/orion_runs.chained.jsonl`), update `docs/BUNDLES_E_F_AND_ATLAS_V3.md` / `docs/RTX3090_PRESETS.md` / `docs/ROLLBACK_AND_RELEASE_RUNBOOK.md`, and move to the next highest-ROI bottleneck.
   - Otherwise: **REVERT** cleanly immediately and log the exact measured CI and root cause so the loop never retries the same dead end.

## Tooling & Reference Codebases

- Portable multi-hardware suite: `./` (`wsp_inspect.py`, `roofline_probe.py`, `stats_gate.py`, `perf_gate.py`, `doe_tuner.py`, `domain_bench.py`, `ledger.py`).
- Shallow clones in `./references/` (if present):
  - `ik_llama.cpp`: x86 AVX2 weight repacking (`-rtr`), row-interleaved GEMV/GEMM.
  - `fiddler`: CPU-GPU MoE activation orchestration.
  - `MoE-Infinity`: activation-aware expert prefetching.
  - `autoresearch` / `openevolve`: evolutionary loop and `program.md` harness patterns.
