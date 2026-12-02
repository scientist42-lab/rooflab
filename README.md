# rooflab *(formerly `orion-opt-lab`)*

[![rooflab CI](https://github.com/scientist42-lab/rooflab/actions/workflows/ci.yml/badge.svg)](https://github.com/scientist42-lab/rooflab/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/scientist42-lab/rooflab?style=flat-square)](https://github.com/scientist42-lab/rooflab/releases/latest)
![Python >=3.10](https://img.shields.io/badge/Python-%3E%3D3.10-blue?style=flat-square)
![Zero-Dep Stdlib Core](https://img.shields.io/badge/Core-Zero--Dep%20Stdlib-009E73?style=flat-square)
![License: MIT](https://img.shields.io/badge/License-MIT-slate?style=flat-square)
![Hardware](https://img.shields.io/badge/Hardware-NVIDIA%20%7C%20AMD%20UMA%20%7C%20Apple%20Metal%20%7C%20CPU-56B4E9?style=flat-square)
![Multi-Engine](https://img.shields.io/badge/Engines-llama.cpp%20%7C%20vLLM%20%7C%20SGLang%20%7C%20Ollama%20%7C%20MLX%20%7C%20OpenAI--HTTP-E69F00?style=flat-square)

**rooflab** *(formerly `orion-opt-lab`)* is a physics-grounded, cross-hardware local LLM optimization and statistical benchmarking lab spanning `llama.cpp`, `vLLM`, `SGLang`, `Ollama`, `MLX`, and any `openai-http` endpoint. It pairs a zero-dependency hardware/model roofline solver and engine-native auto-calibrator with counterbalanced `AB/BA` statistical gating, hard `VOID` safety vetoes, and pure-SVG scorecards.

---

## 3-Command Instant Demo (Zero GPU, Zero Dependencies)

Install editable (`rooflab` + `orion-opt-lab` entry points) or run directly from source in pure Python `>= 3.10` stdlib (`python3 -m rooflab ...`):

```bash
pip install -e .        # zero required pip dependencies (optional extras: .[forensics])
```

```bash
# 1. Size models against your machine (auto-detected silicon, catalog, or remote hf:// URIs)
rooflab fit --profile auto

# 2. Live 6-Stage physical limits monitor (zero-sudo IMC/RAPL/NVML; or add --web for 127.0.0.1 SSE)
rooflab live --demo --once

# 3. Decompose any model across the 6-Stage Physical Stack (Stage 1/6 -> Stage 6/6) or benchmark OCR
rooflab explain --demo
rooflab ocr-bench --demo
```

### Live `Stage 1..6` Physical Monitor Output (`rooflab live --demo --once`)

Every metric separates hard **Hardware Roofs** (`Stage 1`), **Memory Layout** (`Stage 2`), **Block Workload `MB/tok` -> Ideal vs. Real ms** (`Stage 3`), **Kernel Reality** (`Stage 4`), **Spec & Batching** (`Stage 5`), and **Measured Reality + Residual** (`Stage 6`) with an actionable next win:

```text
╭──────────────────────────────────────────────────────────────────────╮
│ ROOFLAB LIVE [DEMO] | llamacpp | gemma4-26b-a4b-q4km-mtp | t=0s      │
├──────────────────────────────────────────────────────────────────────┤
│ [Stage 1] Hardware Roofs | 71C 29.2W [RAPL] [OK]                     │
│  VRAM [█████░░░]   62% | PCIe [█░░░░░░░]   18% 2.35G [NVML]          │
│  DDR4 [███████░]   89% [IMC] 32.7/36.7G | GPU: 74% CPU: 82%          │
│ [Stage 2] Memory Layout                                              │
│  VRAM 3680/4031M (91%) | KV 34% | MoE Hit 87.0% | Swap: 0kB OK       │
│ [Stage 3] Block Workload (MB/tok & Ideal -> Real ms)                 │
│  3a MoE CPU [████░░░]   658MB/t | 17.9->20.1ms (58%) [MODELED]       │
│  3b Attn+KV [█░░░░░░]   372MB/t |  4.5-> 7.3ms (21%) [MODELED]       │
│ [Stage 4] Kernel Reality (Efficiency & Launch/Idle Tax)              │
│  eta 71% | Tax +9.9ms | Idle 1.4ms | Wait 1.4% [MODELED]             │
│ [Stage 5] Spec & Batching                                            │
│  Reqs N=1 | E_uniq 4.60 | Draft/Vfy 2.43ms (7%) | Spec 1.35x         │
│ [Stage 6] Measured Reality & Residual                                │
│  28.8/33.4 t/s (86.2%) | PP 148 | ITL 34.7/37.1/38.6ms | 1.01J/t     │
│  Curve:▇ (pk 28.8) | Fit 95.0% | Delta 1.74ms (5%)                   │
├──────────────────────────────────────────────────────────────────────┤
│ BOTTLENECK [DDR4_MOE_LIMIT]: Host DDR4 bandwidth near limit (89.0%   │
│                              util, 28.8/33.4 t/s)                    │
│ Next Win: [Fixes Stage 2/3] Tune W4 MoE cache or quantize CPU-routed │
│           experts (Q4_0) to bridge 28.8 -> 33.4 t/s physical roof.   │
╰──────────────────────────────────────────────────────────────────────╯
```

<details>
<summary>Full CLI Command Tour & Glass-Box <code>rooflab autopilot</code> Output (<code>fit --hf</code>, <code>doctor</code>, <code>probe</code>, <code>autopilot</code>, <code>bench-api</code>, <code>ocr-bench</code>, <code>compare</code>, <code>card</code>, <code>xray</code>)</summary>

```bash
# Remote hf:// sizing (HTTP-Range < 2 MiB, zero weights downloaded) & 5s hardware pitfall scanner
rooflab fit --hf hf://Qwen/Qwen3-32B --hf hf://datalab-to/chandra-ocr-2 --profile rtx3090 --engine vllm
rooflab doctor

# Inspect available engines or run Tier-B engine-native bandwidth/quant calibration
rooflab probe --list-engines
rooflab probe --engine llamacpp --model /path/to/model.gguf --out silicon_profile_v4.json

# Generate a physics-optimized plan + launch script for any engine (add --sweep --run-ab to verify live)
rooflab autopilot --model /path/to/model.gguf --profile auto --engine llamacpp --out-dir ./rooflab_out

# Benchmark any live OpenAI-compatible server, compare runs, and render a pure-SVG scorecard
rooflab bench-api --url http://127.0.0.1:8081/v1 --concurrency 1,2,4 --cache-mode cold --out api_run.json
rooflab compare run_a.json run_b.json --label-a "Vulkan RADV" --label-b "ROCm HIP"
rooflab card api_run.json --out scorecard.svg

# Offline single-file 127.0.0.1 SSE monitor, dark HTML+SVG X-Ray, and live OCR pipeline benchmark
rooflab live --web --demo --port 8765
rooflab xray --demo --measured-tps 28.8 --html xray.html
rooflab ocr-bench --url http://127.0.0.1:8000/v1 --concurrency 1,2,4 --prefetch 4 --out ocr_run.json
```

```text
+----------------------------------------------------------------------------+
| ROOFLAB AUTOPILOT // STAGE 1: PHYSICS PLAN & PARETO MATRIX                 |
+----------------------------------------------------------------------------+
| Model   : Qwen3.6-35B-A3B-UD-Q4_K_S (19927 MiB, Q4_K, L=40)                |
+----------------------------------------------------------------------------+
| Top-K Pareto Frontier (Coupled Von-Neumann Solver):                        |
|   Tier        Placement          Ctx    Slots  KV    VRAM    Pred t/s      |
|   speed       full_gpu           24576  1      q8_0  20404M  186.88        |
|   long_ctx    full_gpu           49152  1      q8_0  20659M  186.88        |
|   multi_slot  full_gpu           24576  2      q8_0  20659M  186.88        |
+----------------------------------------------------------------------------+
| Von-Neumann Bottleneck Breakdown (54.0% of 346.2 t/s ceiling):             |
|   MEM BW        [#############...]  80.5%  (dom: MEMORY_BW)                |
|   ALU Compute   [................]   0.0%                                  |
|   PCIe / UMA    [................]   0.3%                                  |
|   Launch/Barr   [###.............]  19.2%                                  |
|   Graph Cliff   [................]   0.0%                                  |
+----------------------------------------------------------------------------+
| Chosen Flags (1-Line Physics 'Why'):                                       |
|   -ngl 99: All 40 layers + KV fit inside 23000 MiB VRAM; zero PCIe weight  |
|   traffic.                                                                 |
|   -ctk q8_0 -ctv q8_0: Lossless Q8_0 KV halves KV VRAM/bandwidth vs F16.   |
|   -ub 2048: Large prefill micro-batch saturates Tensor Core GEMM tiles.    |
+----------------------------------------------------------------------------+
```

</details>

---

## Why `rooflab`?

| Capability | `rooflab` | `llmfit` | `rigtune` | `GuideLLM` |
| :--- | :--- | :--- | :--- | :--- |
| **Zero-Dep Core + Remote `hf://` Sizing** | Pure stdlib `fit` (`GGUF` HTTP-Range `< 2 MiB` + `safetensors` + DeepSeek MLA + VLM `mmproj`) | Static VRAM/RAM calculator + TUI | No catalog sizing matrix | Serving client only |
| **Hardware Pitfall Scanner (`doctor`)** | AMD `ttm.pages_limit`, NVML `P2` + GDDR6X Field `82` + `BAR1` ReBAR, Apple `iogpu.wired_limit_mb`, swap/governor | Basic hardware detection | Hardware detection | None |
| **Physics Bottleneck & 6-Stage X-Ray (`explain` / `xray`)** | Coupled **6-Stage Physical Stack** (`Stage 1/6 -> Stage 6/6`), `MB/tok` & Ideal-vs-Real kernel tax, `KV` crossover, `ORION_LAYER_PROFILE=1` residual attribution & HTML+SVG export ([LAYER_MODEL.md](docs/LAYER_MODEL.md)) | Heuristic fit score | Black-box sweeps | None |
| **Realtime Physical Monitor (`live` / `--web`)** | Zero-dep 72-col ANSI TUI & `127.0.0.1` SSE dashboard reading zero-sudo `perf_event_open(2)` `uncore_imc` DDR4 BW, Intel RAPL W/J, NVML PCIe & `VmSwap` alarm | None | Static snapshots | None |
| **Engine-Native Auto-Calibration** | Tier-B `test-backend-ops` (`CPY`, `MUL_MAT`, `FLASH_ATTN_EXT`) + `llama-bench` `-mmp 0` vs `mmap` (`MEAS`/`PRIOR` tagged) | None | None | None |
| **Multi-Engine Honest Launchers** | `llamacpp`, `vLLM`, `SGLang`, `Ollama`, `MLX`, `openai-http` (explicitly rejects unsupported knobs) | Advisory only | Multi-engine | Any OpenAI HTTP |
| **Cold/Warm `bench-api` & Quiescence Gate** | Keep-Alive + `TCP_NODELAY`, `--cache-mode cold\|warm` prefix contamination check, burst ITL `p50/p95/p99`, `AB/BA/BA/AB`, Host Quiescence (`VOID_NOISE`), native `perf_event_open(2)`, 20 Hz `VOID` veto | None | Quality guard + sweep | Aggregate HTTP stats |
| **Lossless Multimodal/OCR Pipeline (`ocr-bench`)** | Async PDF/image `PrefetchPageQueue`, conservative margin trim + `28px` patch grid, live repeat-loop guard, strict `0.0%` CER/WER/Table/LaTeX parity gate, 6-state bottleneck classifier ([OCR_PIPELINE.md](docs/OCR_PIPELINE.md)) | None | None | Text prompts only |
| **Zero-Dep SVG Scorecard & Ledger** | `rooflab card` (`880x440` SVG) + `compare` + SHA-256 hash-chained `ledger` | None | Reports | Reports |

---

## Live Bare-Metal Benchmarks: 2018 4 GiB ThinkPad P52 & NVIDIA RTX 3090 FE

Before generalizing across Strix Halo `128 GiB`, RTX 3090 `24 GiB`, and Apple Metal, we pressure-tested the physics engine on a 2018 `4 GiB` Lenovo ThinkPad P52 (`i7-8850H` + `Quadro P1000 sm_61` + `32 GiB` DDR4) squeezing 24B-35B sparse MoEs and 128K contexts under strict parity (`BIT_EXACT` or `KLD <= 0.0061`) and `VmSwap == 0 kB`:

![Figure 1: Running 35B AI Models on a 2018 4 GiB Laptop](assets/figures/fig1_orion_architecture_and_throughput.png)

- **1.36x to 2.74x Faster Live Decode (`1.12x to 7.95x` Prefill) on ThinkPad P52 (`Slice M6..M9`):** `Gemma-4-E2B` climbs `35.0 -> 62.2 t/s` (`2.04x` Wave 5), `70.12 t/s` (`+7.26%`, `Slice M6`), and **`67.92 -> 83.16 t/s` (`+22.44%`, 3-domain `6/6 STAT_WIN`, `21,043/21,043` `CUDA0` PASS, `0 kB` swap, `2,779 MiB` VRAM; `69.19 -> 81.33 t/s` `+17.56%` 5-domain) in `Slice M9` PROMOTED**; `Qwen3.6-35B-A3B` climbs `11.1 -> 26.7 t/s` (`2.40x` / `30.4 t/s` code-rich) + `+35.23%` at `32K` (`W5-11v2`); `LFM2.5-24B` hits `28.9 t/s` (`1.47x` + `+3.50%` `M6`); `Gemma-4-26B` hits `25.4..29.9 t/s` (`+2.63%` `M6` + `+4.18%` `6/6` `M7 v2`); `LFM3-1.7B` hits `59.30 t/s` (`+6.87%` `6/6` `M6b`); `Inkling-2-Mini` hits `12.7 t/s` solo (`+0.98%` `M7 v2`, `+10.90%` at `64K`).
- **Live NVIDIA RTX 3090 FE (`24 GiB` GDDR6X, `sm_86`) `rooflab` X-Ray & Tuning Highlights ([`configs/rtx-3090/models.ini.template`](configs/rtx-3090/models.ini.template)):**
  - **Measured Silicon Roofs:** **`865.2 GB/s`** sustained GDDR6X Read (`92.4%` of `936.1 GB/s` peak) and **`4 -> 8 MiB` L2 cache latency cliff (`134.8 -> 272.6 ns`, `2.02x`)**.
  - **Caught `mmq-few` Dispatch Cliff (`Qwen3.6-35B`):** `B=5` (**`11.47 ms`** raw `rtx3090` / `10.61 ms` verifier) beats `B=4` (`13.20 ms` / `11.14 ms`) because `mmq-few.cu` cuts off `Q8_0` at `min_ncols=5`, dumping `36.5%` of verify compute into un-reused stock `Q8_0` `MMVQ` (`125.7 GB/s` = `14.5%` GDDR6X).
  - **Measured `llama.cpp` FE Profiles (`n=3`, `ub=1024`, no `FORCE_MMQ`):** `LFM2.5-24B` **`297.9 t/s`** `B=1` / **`418.7 t/s`** `--parallel 4`; `Gemma-4-26B` **`232.1 t/s`** / **`273.9 t/s`**; `Qwen3.6-35B` **`175.9 t/s`** / **`232.2 t/s`**; `Gemma-4-E2B` **`247.0 t/s`**.
  - **`Slice R1` (`sm_86` Ampere `MMVQ` + `MMVF`, `ORION_DISABLE_R1_SM86=1`) PROMOTED:** Independent verifier `N=6` `AB/BA/BA/AB/AB/BA` gate (`3,896/3,896 CUDA0` ON & OFF PASS, `0 B` spill, `6,030x` higher router F32 precision vs. TF32, `0 kB` swap, `0` `sm_61` change; see [vector SVG](docs/assets/rtx3090_slice_r1_cliff_fix.svg)):
    - **Eliminated `B=4` Cliff & Tail-Wave Latency (`c(B=1..8)` median):** `Qwen3.6-35B` `B=4` drops **`11.14 -> 8.81 ms` (`-20.89%`)**; `Gemma-4-26B` `B=8` drops **`17.19 -> 13.59 ms` (`-20.97%`)**; `LFM2.5-24B` `B=8` drops **`11.07 -> 9.13 ms` (`-17.55%`)**.
    - **Live E2E Decode & Energy (`J/tok`):** `Qwen3.6-35B (DFlash2 n=3)` **`178.23 -> 206.51 t/s` (`+15.89%`, `6/6 STAT_WIN`, `-14.59% J/tok`, `code_refactor +18.44% BIT_EXACT`)**; `Gemma-4-26B (MTP n=3)` **`187.12 -> 197.90 t/s` (`+5.80%`, `5/6 STAT_WIN`, `-7.72% J/tok`)**; `LFM2.5-24B (Plain B=1)` **`273.61 -> 278.96 t/s` (`+1.97%`, `6/6 STAT_WIN`, `-2.95% J/tok`)**; `LFM2.5-24B (N-Gram)` **`268.45 -> 276.33 t/s` (`+2.97%`, `6/6`, `-4.77% J/tok`)**.
    - **Multi-Slot (`--parallel 4`, `300 W`):** `LFM2.5-24B` `418.7 ->` **`492.73 t/s` (`+17.7%`, `0.60 J/tok`)**; `Gemma-4-26B` `273.9 ->` **`328.83 t/s` (`+20.0%`, `0.90 J/tok`)**; `Qwen3.6-35B` `232.2 ->` **`296.53 t/s` (`+27.7%`, `1.00 J/tok`)**.

![Slice R1 on RTX 3090 (sm_86): Eliminating the B=4 Dispatch Cliff](docs/assets/rtx3090_slice_r1_cliff_fix.png)
- **Live RTX 3090 `Chandra-OCR-2` Pareto & Regime Crossover (`vLLM`, frozen `datalab-to/chandra-ocr-2` `BF16`, `0.00%` CER; see [docs/OCR_PIPELINE.md](docs/OCR_PIPELINE.md)):**

| Regime / Role | Winning Stack | `C` | Median Latency | Throughput | Energy (`J/pg`) | Key Physics Finding |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Interactive Latency Optimum** | `W8A16 + MMFlash v3 (B=16)` | `1..4` | **`7.13-7.94 s/pg`** | `9.20 -> 22.47 ppm` (**`440.0 t/s`**) | `1,945.8 -> 793.9 J` | `B=16` block diffusion minimizes TTFT+step time (`BF16`: `7.15-7.99 s/pg`) |
| **Batch Throughput & Energy Optimum** | `MTP v2 (0 B VRAM) + Radix*` | `8..16` | `10.19 -> 15.10 s/pg` | **`38.19 -> 54.61 ppm`** (**`1,063.4 t/s`**) | **`466.2 -> 327.0 J`** | **`7.34x`** lower energy/page than `MTP v2 C=1` (`2,399.4 J/pg`); Time Opt != Energy Opt |

  *\*Transparency note: Pareto sweep cycles `6` distinct pages modulo `6`; at `C=8..16`, `MTP v2` with `--enable-prefix-caching` reuses shared vision/KV hashes across repeated pages (`54.61 ppm` / `1,063.4 t/s`), whereas strictly unique pages at `C=16` are estimated at **`~46-50 pages/min`** (`MMFlash v3` batch runs receive 0 prefix-cache reuse). See [docs/assets/rtx3090_chandra2_pareto.svg](docs/assets/rtx3090_chandra2_pareto.svg).*
- **Audited Honest Science:** **`92` hash-chained ledger entries (`#0..#91`, head `ab38987970`)** (`60 KEPT / 20 REVERTED / 12 DISPROVEN` across Waves `0..6B` + Slices `M6`, `M7 v2`, `M6b`, `M8` + Colab `Session D`; plus `Slice M9` & `Slice R1` PROMOTED), `6` `300 DPI` P52 figures (`0..4` + Post-Wave-6B `Figure 9` gap analysis) plus Okabe-Ito RTX 3090 figures ([rtx3090_chandra2_pareto.png](docs/assets/rtx3090_chandra2_pareto.png), [rtx3090_slice_r1_cliff_fix.png](docs/assets/rtx3090_slice_r1_cliff_fix.png)), and `6` sanitized `llama.cpp` patch buckets verified clean against upstream `e300919`.

Read the full P52 narrative, all `6` P52 figures, terminal scorecards, and Wave `0..6B` + Slice `M6` tables in **[docs/ORION_P52_CASE_STUDY.md](docs/ORION_P52_CASE_STUDY.md)**, and the full RTX 3090 `Chandra-OCR-2` Pareto matrix in **[docs/OCR_PIPELINE.md](docs/OCR_PIPELINE.md)** (`--pixel-lossless` geometry preservation + `--baseline` maxstack-JSON support).

---

## Documentation & Playbooks

| Document | Description |
| :--- | :--- |
| **[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)** | 2-minute explanation of the Logistics + Timing + Workbench physics model and end-to-end `rooflab` pipeline |
| **[docs/LAYER_MODEL.md](docs/LAYER_MODEL.md)** | 6-Stage Physical System Stack (`Stage 1/6 -> Stage 6/6`), `MB/tok` & Ideal-vs-Real kernel tax, `KV` crossover, `ORION_LAYER_PROFILE=1` residual attribution, and P52 kernel case studies |
| **[docs/HARDWARE_GUIDES.md](docs/HARDWARE_GUIDES.md)** | Copy-paste field playbooks for **AMD Strix Halo (`gfx1151`)**, **NVIDIA RTX 3090 (`sm_86`)**, **Apple Silicon (`M1..M4`)**, and **4-8 GiB hybrid laptops** |
| **[docs/CLI_REFERENCE.md](docs/CLI_REFERENCE.md)** | Complete command and flag reference (`fit`, `doctor`, `probe`, `autopilot`, `bench-api`, `ocr-bench`, `compare`, `card`, `live`, `explain`, `xray`, `diagnose`, `optimize`, `inspect`, `stats`, `ledger`, `hw-probe`, `vn-plan`, `export-patches`) |
| **[docs/OCR_PIPELINE.md](docs/OCR_PIPELINE.md)** | End-to-end multimodal/OCR pipeline optimization guide (`Chandra-OCR-2`, `Qwen-VL`, `olmOCR`, `Gemma-4 Vision`, `DeepSeek-OCR`): async prefetch, `28px` patch alignment, loop guard, `0.0%` CER parity gate |
| **[docs/ORION_P52_CASE_STUDY.md](docs/ORION_P52_CASE_STUDY.md)** | Complete ThinkPad P52 Wave `0..6B` + Slice `M6` evidence, `6` publication figures (`0..4` + Post-Wave-6B `Figure 9` gap analysis), terminal scorecards, and ledger highlights |
| **[configs/rtx-3090/](configs/rtx-3090/) & [configs/strix-halo-128g/](configs/strix-halo-128g/)** | Ready-to-run build scripts and `models.ini` templates for RTX 3090 and AMD Strix Halo |
| **[docs/DRAFTERS.md](docs/DRAFTERS.md)** & **[kits/chandra2_rtx3090/](kits/chandra2_rtx3090/)** | Lossless speculative drafters on Hugging Face ([`chandra-ocr-2-mtp-dpace-v3`](https://huggingface.co/Scientist42/chandra-ocr-2-mtp-dpace-v3) `0 B` VRAM drop-in, [`chandra-ocr-2-mmflash-dpace-v3`](https://huggingface.co/Scientist42/chandra-ocr-2-mmflash-dpace-v3) `E[tau]=5.43` on-policy `2.40x` over v1, [`chandra-ocr-2-mtp-dpace-v2`](https://huggingface.co/Scientist42/chandra-ocr-2-mtp-dpace-v2), [`gemma-4-26B-A4B-it-mtp-dpace-Q4_0-GGUF`](https://huggingface.co/Scientist42/gemma-4-26B-A4B-it-mtp-dpace-Q4_0-GGUF)) + RTX 3090 Maximum-Stack scripts |
| **[kits/training/](kits/training/)** | Reproducible Colab L4/A100/RTX 3090 scripts for `Chandra-OCR-2` `MMFlash` (`v1`/`v2`) & Stock-`MTP` `v2`, `Gemma-4` QAT-MTP GKD+D-PACE (`--apply-lora-npz`), and 9-pillar BF16 `imatrix` + KLD gating |
| **[patches/MANIFEST.md](patches/MANIFEST.md)** | Standalone sanitized `llama.cpp` patch buckets (`01..06` + upstream PRs) with SHA-256 digests and `ORION_*` kill-switches |
| **[ledger/LEDGER.md](ledger/LEDGER.md)** | Tamper-evident SHA-256 hash-chained experiment ledger (`#0..#91`, pinned [ledger/HEAD](ledger/HEAD)) |
| **[CHANGELOG.md](CHANGELOG.md)** | Release history (`v0.1.0` -> `v0.4.1`) following Keep a Changelog |
| **[CONTRIBUTING.md](CONTRIBUTING.md)** & **[SECURITY.md](SECURITY.md)** | Zero-`numpy` contribution rules, required CI verification gates, and private vulnerability disclosure + threat model |

<details>
<summary>Deep Research Reports & Formal Specifications (<code>docs/</code>)</summary>

- [docs/SYSTEM_MODEL_V3.md](docs/SYSTEM_MODEL_V3.md) & [docs/SYSTEM_MODEL_V3_2.md](docs/SYSTEM_MODEL_V3_2.md) -- First-principles 6-layer model & instruction roofline
- [docs/STAGE2A_FALSIFICATION_REPORT.md](docs/STAGE2A_FALSIFICATION_REPORT.md) -- 3-GPU (`sm_61` / `sm_75` / `sm_89`) empirical falsification (`1.19M` MoE tokens)
- [docs/MODEL_PROBLEMS_AND_IMPROVEMENTS.md](docs/MODEL_PROBLEMS_AND_IMPROVEMENTS.md) -- Per-model bottleneck triage across 6 production models
- [docs/HARDWARE_TUNING_METHODOLOGY.md](docs/HARDWARE_TUNING_METHODOLOGY.md) -- Linux `I2C SPD`, `NVML`, `MSR 0x194`, iGPU offload, and `dTLB` PMU playbook
- [docs/UNIVERSAL_V4_BLUEPRINT.md](docs/UNIVERSAL_V4_BLUEPRINT.md), [docs/HYDROGEN_V4_BLUEPRINT.md](docs/HYDROGEN_V4_BLUEPRINT.md), & [docs/OPUS55_VS_HYDROGEN_DELTA.md](docs/OPUS55_VS_HYDROGEN_DELTA.md) -- Universal v4.0 engineering blueprints
- [docs/UPSTREAM_PR_PROPOSALS.md](docs/UPSTREAM_PR_PROPOSALS.md) -- Clean-room upstream `ggml-org/llama.cpp` PR proposals
- [docs/PAPER_RESEARCH_2026_EN.md](docs/PAPER_RESEARCH_2026_EN.md) & [docs/ORION_LOCAL_AI_MASTER_GUIDE_DE.md](docs/ORION_LOCAL_AI_MASTER_GUIDE_DE.md) -- 2024-2026 literature survey and living German handbook

</details>

---

## Verification & Audits

```bash
# Full suite (install .[forensics] for numpy tests; stdlib core tests run without numpy in CI)
python3 -B -m unittest discover -s tests -q     # 336+ unit & Prove-It tests (0 GPU required)
python3 -B scripts/repo_integrity_check.py .    # AST, relative links/figures, JSON/JSONL, patches
python3 -B scripts/privacy_audit.py .           # PII, secrets, local paths, PNG metadata, dashes
EXPECT_HEAD="$(tr -d ' \t\r\n' < ledger/HEAD)"
python3 -B -m rooflab ledger verify ledger/orion_runs.chained.jsonl --min-entries 92 --expect-head "$EXPECT_HEAD"
```

---

## Community, Hardware Testing, Security & License

- Report bugs via [Bug Report](.github/ISSUE_TEMPLATE/bug_report.yml) or share measured hardware profiles via [Hardware Profile Request](.github/ISSUE_TEMPLATE/hardware_profile.yml).
- **What's next & collaboration:** Ongoing work on RTX 3090 and NVIDIA GPUs, lossless speculative drafters, and refining `rooflab` into a clean cross-hardware toolkit (an AMD Strix Halo `gfx1151` Day-1 X-Ray kit is also ready in [kits/strix_halo/](kits/strix_halo/)). New ideas, PRs, optimization wishes, and measured hardware profiles are always welcome.
- **Testing new GPUs:** Always curious to see what other GPUs, APUs, NPUs, or runtimes can actually do on real local workloads. If you'd like honest, reproducible roofline, latency, and energy (`J/tok`) measurements on your hardware (loaner unit or remote access), reach out via [X (`@scientist42lab`)](https://x.com/scientist42lab) or the contact listed on [github.com/scientist42-lab](https://github.com/scientist42-lab).
- Contribution guidelines live in [CONTRIBUTING.md](CONTRIBUTING.md); release notes in [CHANGELOG.md](CHANGELOG.md); responsible security disclosure & threat model in [SECURITY.md](SECURITY.md).
- **Support Open Compute:** If `rooflab` or our lossless drafters save you GPU hours, you can support open-source research and compute on [Ko-fi (ko-fi.com/scientist42)](https://ko-fi.com/scientist42).
- **License:** MIT License. See [LICENSE](LICENSE).
