# orion-opt-lab

**100% Lossless Roofline-Driven Local LLM Optimization Toolkit, Weight-Space GGUF Inspector, Statistical Uncertainty Gate, and Research Playbook.**

Built during a systematic, strictly lossless (`0%` quality loss, `0 kB` swap) optimization campaign squeezing modern 24B-35B sparse MoE models and 128K-256K contexts onto a 2018 Lenovo ThinkPad P52 (`i7-8850H` 6C AVX2 @ `36.71 GB/s` DDR4 + NVIDIA Quadro P1000 Mobile `4 GiB` `sm_61` @ `82.39 GB/s` GDDR5), and engineered to transfer cleanly to **RTX 3090 (`24 GiB` `sm_86`)** and **AMD Strix Halo (`128 GiB` `gfx1151` UMA)**.

![Workstation Orion 100% Lossless Optimization Roadmap](assets/orion-optimization-journey.png)

## Multi-Hardware Roofline Scaling (Orion -> RTX 3090 -> AMD Strix Halo 128 GB)

![Multi-Hardware Local LLM Roofline & Scaling Projection](assets/orion-multi-hardware-roofline.png)

## Highlights (Measured on 2018 4 GiB Mobile GPU + 32 GiB DDR4)

| Model Family | Baseline (`tg` / `pp`) | Current Live (`tg` / `pp`) | Total Gain | Context & Peak VRAM |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen3.6-35B-A3B** (`19.5 GiB`, 256 Exp) | `11.1 t/s` / `~36 t/s` | Plain `19.0 t/s` / `191 t/s`<br>DFlash2 **`26.8 t/s`** (`+142%`) + Cand 3 (`3C-1` `de_uml +20.8%`, `3C-2` `code_refactor +12.6%`)<br>128K (`10K` ctx): `11.9 t/s` / `94 t/s` (`+95.8%` pp)<br>128K-DFlash Tech: **`17.3 t/s`** (`+9.6%` `3C-2`) | Decode **`2.42x+`**<br>Prefill **`5.3x`** | `128K`, `< 3,875 MiB`, `0 kB` Swap |
| **LFM2.5-24B-A2B** (`QAD-Q4_0`, 64 Exp) | `19.7 t/s` / `34 t/s` | Plain **`29.0 t/s`** / **`274 t/s`** | Decode **`+51%`**<br>Prefill **`8.1x`** | `48K`, `3,779 MiB`, `0 kB` Swap |
| **Gemma-4-26B-A4B** (`QAT`, 128 Exp) | `18.7 t/s` / `43 t/s` | Plain `23.7 t/s` (`91%` B=1 bus)<br>MTP **`27.3 t/s`** / `184 t/s` + `3C-2` `code_refactor +5.6%` | Decode **`+42%`**<br>Prefill **`4.2x`** | `32K`, `3,855 MiB`, `0 kB` Swap |
| **Inkling-2-Mini** (`15.5 GiB`, 3-Loop 48L) | `8.5 t/s` / `27 t/s` | Solo **`12.1 t/s`** / `74 t/s`<br>8-Slot **`18.3 t/s`** | Solo **`+42%`**<br>Prefill **`2.7x`** | **`256K`**, `3,818 MiB`, `0 kB` Swap |
| **Gemma-4-E2B** (`2.4 GiB`, 100% GPU) | `35.0 t/s` / `668 t/s` | Native `f16/f16` KV **`42.1 t/s`** / **`1,440 t/s`**<br>Edits (`ngram`): **`55+ t/s`** | Decode **`+20..57%`**<br>Prefill **`2.15x`** | `128K`, `2,416 MiB`, `0 kB` Swap |
| **LFM3-1.7B** (`Q8_0`, 100% GPU) | `25.8 t/s` / `640 t/s` | Plain **`37.3 t/s`** (`98%` GDDR5 kernel!)<br>DFlash `3C-1`: `de_uml +61.2%`, `en_tech +6.3%`, `code_cpp +4.1%` | Decode **`+45%+`** | `160K`, `3,476 MiB`, `0 kB` Swap |

## What Is Inside This Repository

### 1. `orion_opt_lab` Python Toolkit (Zero Heavy Dependencies: stdlib + NumPy)
- **`orion_opt_lab/wsp_inspect.py`** (Weight-Space-READ GGUF v2/v3 Forensic Inspector):
  - Read-only `mmap` inspection (`0` VRAM): byte Shannon entropy, `zlib`, `F16`/`BF16` exponent-mantissa split bounds (`DFloat11`/`ZipNN` estimator), `Q4_0`/`Q8_0`/`Q4_K` block entropy, outlier/kurtosis sensitivity, sampled SVD effective rank (`r95`), MoE router norm skew & cosine similarity, and automatic kernel pitfall flags (`DKQ=512`, `FINAL_ONLY_SOFTCAP`, `MOE_SPECULATIVE_FANOUT`, `REL_BIAS_LOGICAL_POS`, `HYBRID_SSM_ROLLBACK`).
- **`orion_opt_lab/roofline_probe.py`** (Portable Multi-Hardware Roofline & Predictor):
  - Zero-load `--detect-only` host probe + optional idle-only `--bench-mem`, plus calibrated profiles for **Orion P52 (`sm_61`)**, **RTX 3090 (`sm_86`)**, **AMD Strix Halo 128 GB (`gfx1151` UMA)**, and **Ryzen 6800U (`gfx1035`)**.
  - Predicts `B=1` decode ceilings, placement strategies, and MoE speculative break-even thresholds (`tau_min`) side-by-side.
- **`orion_opt_lab/stats_gate.py`** (Anti-Noise Statistical Gate, Cooldown & Telemetry):
  - Exact two-tailed **Student-`t` 95% CI** (`df = N - 1`), deterministic bootstrap 95% CI, exact paired sign-flip randomization p-value, **Minimal Detectable Effect (`MDE_95%`)**, required pair-count (`N_needed`), and **thermal drift detection (`DRIFT_CONTAMINATED`)**.
  - Includes A/A null-calibration (`stats aa`), zero-load CPU/GPU clock & temperature snapshots (`stats telemetry`), clock normalization (`clock_normalize`), NVBench-inspired adaptive stopping (`stats adapt`), post-build thermal cooldown (`stats wait-cool`), and binary SHA-256 deduplication (`stats bin-hash`).
- **`orion_opt_lab/perf_gate.py`** (CPU Hardware-Counter & Telemetry Gate):
  - Uses native `perf stat -x ,` when installed or unprivileged POSIX `rusage` + live clock/temp sampling; flags low IPC, cache-miss/false-sharing, branch misses, and PL1 throttling.
- **`orion_opt_lab/doe_tuner.py`** (Morris Screening + Taguchi Orthogonal Array DoE):
  - Replaces slow brute-force grid sweeps with Stage 1 Morris Elementary Effects screening (`mu*`, `mu`, `sigma`) and Stage 2 Taguchi Orthogonal Arrays (`L4`, `L8`, `L9`, `L16`; e.g., `9` runs instead of `81` for `L9`).
- **`orion_opt_lab/domain_bench.py`** (Application-Adaptive Suites & On-Policy Self-Distillation):
  - Domain prompt suites (`code_edit`, `german_prose`, `json_agent`, `long_rag`), deterministic request classifier, and on-policy `p_target` JSONL collector for training ~10 MiB domain drafter LoRAs (`0%` base-model change).
- **`orion_opt_lab/test_runner.py`** (Parallel `test-backend-ops` Sharder + One-Shot Slice Gate):
  - `test-shard`: runs `test-backend-ops -j 6` on CPU (`4..5x` faster full audit including composite graph tests like `MOE_REDUCE`) + optional `--mode shard` multi-process crash isolation; enforces serial GPU safety.
  - `gate`: single-command `bin-hash`, pre-test, thermal `wait-cool`, alternating `OFF/ON` pairs via `--kill-switch`, `100%` bit-exact parity hash, VRAM/Swap cap, and adaptive Student-`t` 95% CI.
- **`orion_opt_lab/cuda_microbench.py`** (NVBench-Lite L2-Flushing CUDA Harness & Multi-Arch PTX Gate):
  - Exports zero-dependency `orion_nvbench_lite.cuh` with automatic `2x L2` cold-cache flushing + `stdrel <= 0.5%` adaptive stopping, plus exact `sm_61` & `sm_86` occupancy/ptxas parsers.
- **`orion_opt_lab/evolve.py`** (OpenEvolve / AutoKernel MAP-Elites Kernel Evolution Engine):
  - Quality-diversity MAP-Elites archive bucketed by `(arch, reg_bucket, occ_bucket, shape_regime)` gated by a strict 5-stage anti-cheat harness (`ptx_gate`, `smoke`, `edge_sweep`, `parity_kld`, `l2_cold_bench`).
- **`orion_opt_lab/patch_exporter.py`** (Sanitized `llama.cpp` Patch & Kill-Switch Manifest Exporter):
  - Splits diffs into clean PII-free buckets (`01_cuda_kernels.patch` .. `05_tests.patch`) + `MANIFEST.md`.
- **`configs/rtx-3090/` & `configs/strix-halo-128g/`** (Ready-to-Run Hardware Deployment Kits):
  - Build scripts (`sm_86` CUDA + `NVCC_PREPEND_FLAGS="--threads 0"` vs. Strix Halo Vulkan RADV + ROCm HIP), Linux GRUB `112 GiB` UMA params, and `models.ini` templates with `--no-mmap` enforced.
- **`orion_opt_lab/ledger.py`** (SHA-256 Hash-Chained Anti-Cheat Experiment Ledger):
  - Cryptographically chained experiment log ([ledger/LEDGER.md](ledger/LEDGER.md)) enforcing hard invariants (`3/3` wins, `VmSwap == 0`, VRAM cap, parity, zero bad dashes).

### 2. Engineering Playbooks, Research & Methodology
- **[docs/ORION_LOCAL_AI_MASTER_GUIDE_DE.md](docs/ORION_LOCAL_AI_MASTER_GUIDE_DE.md)** *(German, ~795 lines)*: Complete engineering handbook covering roofline physics, the two walls (`B=1` vs. MoE speculative fan-out), Shannon entropy vs. semantic compression, RTX 3090 + Strix Halo + Direct-NVMe/SSG deep dives, full KEPT & Disproven ledgers, and live experiment log.
- **[docs/PAPER_RESEARCH_2026_EN.md](docs/PAPER_RESEARCH_2026_EN.md)** *(English, 414 lines)*: Live-verified 2024-2026 academic & inference-engine literature survey yielding 13 strictly `0%` lossless backlog slices (`W1..W13`) plus opt-in near-lossless methods.
- **[waves/wave2_w_phase.json](waves/wave2_w_phase.json)**: Machine-readable queue for Wave 2 (`W1`, `W3`, `W4`, `W7`, `W8`, `W14`).
- **[skills/](skills/)**: Portable agent playbooks (`ab-gate.md`, `kernel-evolve.md`, `roofline-audit.md`).
- **[scripts/privacy_audit.py](scripts/privacy_audit.py)**: Automated pre-push PII, secret, local-path, and UUID scanner.

## Quick Start

```bash
# Optional editable install
pip install -e .

# 1. Run all unit tests + privacy audit (synthetic GGUFs, <0.5s, 0 GPU load)
python3 -m unittest discover -s tests -v
python3 scripts/privacy_audit.py .

# 2. Zero-load hardware probe
python3 -m orion_opt_lab probe --detect-only

# 3. Inspect any local GGUF model (read-only mmap, 0 VRAM)
python3 -m orion_opt_lab inspect /path/to/model.gguf --json /tmp/model.json --md /tmp/model.md

# 4. Predict decode ceilings across Orion, RTX 3090, and Strix Halo side-by-side
python3 -m orion_opt_lab predict --inspect /tmp/model.json --profiles orion-p52,rtx-3090,strix-halo-128g

# 5. Evaluate paired alternating A/B results with exact Student-t 95% CI & drift check
python3 -m orion_opt_lab stats ab --off "10.80,10.85,10.84" --on "12.40,12.50,12.48" --md

# 6. Calibrate host noise floor from >=6 identical A/A runs
python3 -m orion_opt_lab stats aa --values "24.10,24.02,24.18,24.08,24.15,24.05"

# 7. Generate a Taguchi L9 flag-tuning plan (9 runs instead of 81)
python3 -m orion_opt_lab doe taguchi --preset strix-halo-uma

# 8. Verify SHA-256 experiment ledger integrity
python3 -m orion_opt_lab ledger verify ledger/orion_runs.chained.jsonl
```

## License

MIT License. See [LICENSE](LICENSE).
