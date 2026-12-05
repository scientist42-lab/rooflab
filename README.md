<p align="left">
  <img src="assets/brand/rooflab_logo.svg" alt="rooflab logo" width="64" />
</p>

# rooflab

[![rooflab CI](https://github.com/scientist42-lab/rooflab/actions/workflows/ci.yml/badge.svg)](https://github.com/scientist42-lab/rooflab/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/scientist42-lab/rooflab?style=flat-square)](https://github.com/scientist42-lab/rooflab/releases/latest)
![Python >=3.10](https://img.shields.io/badge/Python-%3E%3D3.10-blue?style=flat-square)
![Zero-Dep Stdlib Core](https://img.shields.io/badge/Core-Zero--Dep%20Stdlib-009E73?style=flat-square)
![License: MIT](https://img.shields.io/badge/License-MIT-slate?style=flat-square)
![Hardware](https://img.shields.io/badge/Hardware-NVIDIA%20%7C%20AMD%20UMA%20%7C%20Apple%20Metal%20%7C%20CPU-56B4E9?style=flat-square)
![Multi-Engine](https://img.shields.io/badge/Engines-llama.cpp%20%7C%20vLLM%20%7C%20SGLang%20%7C%20Ollama%20%7C%20MLX%20%7C%20OpenAI--HTTP-E69F00?style=flat-square)

**rooflab** ships drop-in, `0`-spill CUDA kernels for `llama.cpp` (`sm_80`/`86`/`89`/`90`/`120`) that deliver **1.12x to 2.55x faster decode** and **up to -61.9% lower GPU energy per token** on identical GGUF files with **0% quality loss**. It pairs those kernels with a zero-dependency pure-stdlib Python CLI (`rooflab cmd` / `run` / `fit` / `doctor` / `live`) that inspects GGUFs in `< 0.1s` (`0 MiB` VRAM), computes exact roofline ceilings, and gates benchmarks across `llama.cpp`, `vLLM`, `SGLang`, `Ollama`, `MLX`, and `openai-http`.

![RTX 3090 rooflab v0.6.0 Speedup vs Stock Baseline](assets/figures/rtx3090_vs_stock_baseline_table.png)

> **Energy & Model Transparency (Full Disclosure):**
> - **NVML board power & caps:** All `W` and `J/tok` figures read `nvmlDeviceGetPowerUsage` (GPU board only, excluding `+40-80 W` host CPU/RAM/PSU draw), measured at a `300 W` board power cap on RTX 3090 (`350 W` stock TDP trades slightly higher boost/verify throughput for slightly higher plain `B=1` `J/tok`); split-screen live demo figures (`2.08` vs `0.72 J/tok`, `2.90x` lower) integrate `100 ms` NVML samples identically over the full request on both arms (steady-state optimized draw `~280 W / 354 tok/s ~= 0.79 J/tok`).
> - **Model provenance (GGUF header verified):** `Qwen/Qwen3.8-27B` and `Qwen/Qwen3.6-35B-A3B` are official Alibaba Qwen releases, whereas `empero-ai/Qwen3.8-35B-A3B-Distill` (on `Qwen/Qwen3.6-35B-A3B` base) and `empero-ai/Qwen3.8-4B-Distill` (into `Qwen3.5-4B`) are **community post-trained distillations by `empero-ai`, NOT official Alibaba Qwen releases**.

---

## Run in 30 Seconds (Prebuilt Linux CUDA Binary)

Download the prebuilt multi-arch `sm_80..120` Linux CUDA `llama-server` bundle (`v0.6.2` release, `v0.6.0` verified 0-spill kernel baseline) and launch any GGUF with auto-tuned flags:

```bash
curl -fsSL -O https://github.com/scientist42-lab/rooflab/releases/download/v0.6.2/rooflab-llamacpp-v0.6.2-linux-x86_64-cuda-sm80-120.tar.gz
tar -xzf rooflab-llamacpp-v0.6.2-linux-x86_64-cuda-sm80-120.tar.gz && cd rooflab-llamacpp-v0.6.2-linux-x86_64-cuda-sm80-120
rooflab run /path/to/model.gguf --bin ./llama-server --exec
```

*(No Python installed? Launch directly: `ORION_DISABLE_R2_SM86=1 ./llama-server -m /path/to/model.gguf -ngl 99 -fa on -c 16384 -ctk q8_0 -ctv q8_0 --backend-sampling --host 127.0.0.1 --port 8080`.)*

---

## Build from Source (4 Commands)

Apply and compile the verified `rooflab v0.6.0` CUDA, speculative decoding, and 1-warp GPU sampler patchset (`0` register spills across `sm_80/86/89/90/120`) onto upstream `ggml-org/llama.cpp`:

```bash
# 1. Clone upstream llama.cpp at the exact tested base commit (tag b12631)
git clone https://github.com/ggml-org/llama.cpp && git -C llama.cpp checkout e300919cc704ddde3a8a8346a8714f57eeeee71b

# 2. Apply the verified v0.6.0 cumulative patchset (strict --whitespace=error check)
bash scripts/apply_patches.sh ./llama.cpp

# 3. Build llama-server, llama-cli, and llama-bench (auto-detects GPU arch via nvidia-smi, or set CUDA_ARCH=86)
bash scripts/build_cuda.sh ./llama.cpp

# 4. Launch llama-server (replace build-sm86 with your detected build-sm<arch> directory)
ORION_DISABLE_R2_SM86=1 ./llama.cpp/build-sm86/bin/llama-server \
  -m /path/to/model.gguf -ngl 99 -fa on -c 16384 -b 1024 -ub 1024 \
  --cache-type-k q8_0 --cache-type-v q8_0 --backend-sampling \
  --host 127.0.0.1 --port 8080
```

- **Per-Model Presets & Clean Rollback:** Ready-made `llama-server` presets live in [docs/RTX3090_PRESETS.md](docs/RTX3090_PRESETS.md) ([configs/rtx-3090/build_rtx3090.sh](configs/rtx-3090/build_rtx3090.sh)); runtime `ORION_DISABLE_*` kill-switches and `< 60 s` stock rollback (`bash scripts/apply_patches.sh --reverse ./llama.cpp`) are documented in [patches/MANIFEST.md](patches/MANIFEST.md) and [docs/ROLLBACK_AND_RELEASE_RUNBOOK.md](docs/ROLLBACK_AND_RELEASE_RUNBOOK.md).

---

## Python CLI Quickstart (Zero GPU, Zero Dependencies)

Install editable (`rooflab` entry point) or run directly from source in pure Python `>= 3.10` stdlib (`python3 -m rooflab ...`):

```bash
pip install -e .        # zero required pip dependencies (optional extras: .[forensics])

# 1. Inspect any local GGUF (<0.1s, 0 MiB VRAM) and emit copy-paste llama-server flags + rationales
rooflab cmd /path/to/model.gguf

# 2. Size models against your machine (auto-detected silicon, catalog, or remote hf:// URIs)
rooflab fit --profile auto

# 3. Scan for hardware/OS traps (NVIDIA P2 clock clamp, GDDR6X temp, BAR1 ReBAR, AMD TTM, swap)
rooflab doctor

# 4. Live 6-Stage physical limits monitor (zero-sudo IMC/RAPL/NVML; or add --web for 127.0.0.1 SSE)
rooflab live --demo --once
```

<details>
<summary>Live <code>Stage 1..6</code> Physical Monitor Output (<code>rooflab live --demo --once</code>) &amp; Full CLI Command Tour</summary>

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

```bash
# Turnkey dry-run launcher (checks Lazy-PLE, 1L-MTP, sm_86, VRAM overflow, P2 clock clamp)
rooflab run /path/to/model.gguf --ctx 16384 --port 8080 --dry-run

# Remote hf:// sizing (HTTP-Range < 2 MiB, zero weights downloaded) & 6-Stage X-Ray / OCR demo
rooflab fit --hf hf://Qwen/Qwen3-32B --hf hf://datalab-to/chandra-ocr-2 --profile rtx3090 --engine vllm
rooflab explain --demo
rooflab ocr-bench --demo

# Automated Inside-Out 5-Layer scanner + post-checkpoint NO-GO feedback recheck (0 GPU required)
rooflab discover --atlas profiles/layer_probe_atlas_v3.json --md
rooflab discover --atlas profiles/layer_probe_atlas_v3.json --arch sm_86 --workload Gemma-4-26B-A4B --md
rooflab report --profile auto --atlas profiles/layer_probe_atlas_v3.json --md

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
| **Turnkey Launcher + Zero-Dep `hf://` Sizing** | `cmd`/`run` (`<0.1s` GGUF header, Lazy-PLE, 1L-MTP, `sm_86`, P2/VRAM checks) + stdlib `fit` (`< 2 MiB` Range + MLA + `mmproj`) | Static VRAM/RAM calculator + TUI | No catalog sizing matrix | Serving client only |
| **Hardware Pitfall Scanner (`doctor`)** | AMD `ttm.pages_limit`, NVML `P2` + GDDR6X Field `82` + `BAR1` ReBAR, Apple `iogpu.wired_limit_mb`, swap/governor | Basic hardware detection | Hardware detection | None |
| **Physics Bottleneck & 6-Stage X-Ray (`explain` / `xray`)** | Coupled **6-Stage Physical Stack** (`Stage 1/6 -> Stage 6/6`), `MB/tok` & Ideal-vs-Real kernel tax, `KV` crossover, `ORION_LAYER_PROFILE=1` residual attribution & HTML+SVG export ([LAYER_MODEL.md](docs/LAYER_MODEL.md)) | Heuristic fit score | Black-box sweeps | None |
| **Realtime Physical Monitor (`live` / `--web`)** | Zero-dep 72-col ANSI TUI & `127.0.0.1` SSE dashboard reading zero-sudo `perf_event_open(2)` `uncore_imc` DDR4 BW, Intel RAPL W/J, NVML PCIe & `VmSwap` alarm | None | Static snapshots | None |
| **Engine-Native Auto-Calibration** | Tier-B `test-backend-ops` (`CPY`, `MUL_MAT`, `FLASH_ATTN_EXT`) + `llama-bench` `-mmp 0` vs `mmap` (`MEAS`/`PRIOR` tagged) | None | None | None |
| **Multi-Engine Honest Launchers** | `llamacpp`, `vLLM`, `SGLang`, `Ollama`, `MLX`, `openai-http` (explicitly rejects unsupported knobs) | Advisory only | Multi-engine | Any OpenAI HTTP |
| **Cold/Warm `bench-api` & Quiescence Gate** | Keep-Alive + `TCP_NODELAY`, `--cache-mode cold\|warm` prefix contamination check, burst ITL `p50/p95/p99`, `AB/BA/BA/AB`, Host Quiescence (`VOID_NOISE`), native `perf_event_open(2)`, 20 Hz `VOID` veto | None | Quality guard + sweep | Aggregate HTTP stats |
| **Lossless Multimodal/OCR Pipeline (`ocr-bench`)** | Async PDF/image `PrefetchPageQueue`, conservative margin trim + `28px` patch grid, live repeat-loop guard, strict `0.0%` CER/WER/Table/LaTeX parity gate, 6-state bottleneck classifier ([OCR_PIPELINE.md](docs/OCR_PIPELINE.md)) | None | None | Text prompts only |
| **Zero-Dep SVG Scorecard & Ledger** | `rooflab card` (`880x440` SVG) + `compare` + SHA-256 hash-chained `ledger` | None | Reports | Reports |

---

## Verified Benchmarks & Multi-Architecture Evidence

All numbers below are counterbalanced `AB/BA` (`p_perm <= 0.03125`, `VmSwap = 0 kB`, `0` NaNs, `0` register spills across `sm_80/86/89/90/120`, `0%` quality loss) from the `v0.6.0` cumulative kernel stack (`patches/ 00..26`, `43` landed patches, honest negative proofs `19A` & `21` cleanly reverted).

### RTX 3090 (`sm_86`) 15-Suite Cumulative Matrix & 4-GPU Cross-Arch Summary

| Model & Provenance | Quant / Mode | Stock `t/s` | `rooflab` `t/s` | Speedup | Energy (`J/tok`) | `% STREAM` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`LFM2.5-24B-A2B`** (`OFFICIAL`) | `Q4_0` Plain `B=1` | `274.96` | **`391.69`** | **`1.425x`** | `-34.8%` (`0.937 -> 0.611`) | `65.0%` |
| **`Gemma-4-E2B-IT`** (`OFFICIAL`) | `UD-Q4_K_XL` Plain `B=1` | `228.41` | **`398.07`** | **`1.743x`** | `-42.9%` (`1.135 -> 0.649`) | `57.8%` |
| **`empero-ai/Qwen3.8-35B-A3B-Distill`** (`COMMUNITY DISTILL`) | `IQ3_M` Plain / `MTP K=3` `d2t` | `151.67` / `161.27` | **`286.12`** / **`335.68`** | **`1.886x`** / **`2.082x`** | `-50.9%` / `-56.4%` | `55.0%` |
| **`Gemma-4-26B-A4B-IT`** (`OFFICIAL`) | `UD-Q4_K_XL` Plain / `MTP K=6` | `158.57` / `150.89` | **`279.26`** / **`384.19`** | **`1.761x`** / **`2.546x`** | `-46.0%` / `-61.9%` | `69.2%` |
| **`empero-ai/Qwen3.8-4B-Distill`** (`COMMUNITY DISTILL`) | `Q4_K_M` Plain `B=1` | `171.08` | **`239.04`** | **`1.397x`** | `-30.9%` | `75.0%` |
| **`Gemma-4-E4B-IT`** (`OFFICIAL`) | `UD-Q4_K_XL` Plain `B=1` | `151.26` | **`231.54`** | **`1.531x`** | `-36.3%` | `68.5%` |
| **`Qwen/Qwen3.6-35B-A3B`** (`OFFICIAL`) | `UD-IQ4_XS` Plain / `DFlash2` | `142.50` / `168.30` | **`219.75`** / **`273.42`** | **`1.542x`** / **`1.625x`** | `-36.8%` / `-41.1%` | `61.9%` |
| **`Inkling-2-Mini-48L`** (`OFFICIAL`) | `UD-IQ4_XS` Plain `B=1` | `60.09` | **`133.56`** | **`2.223x`** | `-54.5%` (`4.422 -> 2.011`) | `56.9%` |
| **`Qwen/Qwen3.8-27B`** (`OFFICIAL`) | `UD-Q4_K_XL` Plain / `MTP K=6` `d2t` | `41.35` / `73.81` | **`46.31`** / **`100.50`** | **`1.120x`** / **`1.362x`** | `-11.1%` / `-26.7%` | `88.2%` |
| **RTX 3090 13-Model Geo Mean** (`15/15` `p_perm <= 0.0312`) | Plain (`1.5974x`) / Spec (`1.8504x`) | -- | **`1.6713x` Geo** | **`+67.1%`** | **`-40.80%` mean `J/tok`** | `55.0..88.2%` |
| **4-GPU Live Matrix (`22/22` runs)** | `RTX 5090 / 4090 / 3090 / L4` | -- | **`1.536x` Geo** | **`+53.6%`** | **`-36.38%` mean `J/tok`** | `7.47%` fit MAPE |

<details>
<summary>Full RTX 3090 15-Suite Details, OpenAI Chat <code>-bs</code> Proofs, 4-GPU Roofline Charts &amp; Energy Methodology</summary>

![RTX 3090 rooflab v0.6.0 9-Model Throughput & STREAM Comparison](assets/figures/rtx3090_model_comparison_table.png)

![4-GPU Multi-Architecture Roofline and Calibration Matrix](assets/figures/multiarch_5gpu_roofline_table.png)

- **Source Artifact:** [data/v060_final_rtx3090_cumulative_report.json](data/v060_final_rtx3090_cumulative_report.json) (`15/15` `p_perm <= 0.0312`, `15/15` `VmSwap = 0 kB`, `0` NaNs; Plain `B=1` Geo `1.5974x` / `-38.24% J/tok`, Spec Geo `1.8504x` / `-46.54% J/tok`, Overall 13-Model Geo `1.6713x` / `-40.80% J/tok`; `55.0%..88.2%` STREAM leaving `12%..45%` measured physical headroom).
- **Extended Per-Model Highlights (`patches/ 00..26`, `43` Landed Patches):**
  - `LFM2.5-24B-A2B`: `v0.5.0` F16 `397.52 t/s` (`pp512 8,747`). Honest negative proof: Patch `21` cleanly reverted (`-1.23%` Q8 / `+0.53%` F16 noise inside 38L CUDA Graph).
  - `Gemma-4-E2B-IT`: Patch `24` `+4.78%` `6/6` bit-exact (`398.07 t/s`); `Gemma-4-E4B-IT`: Patch `24` `+2.96%` `6/6` bit-exact (`231.54 t/s`).
  - `empero-ai/Qwen3.8-35B-A3B-Distill`: `MTP K=3` (`22b+25a+25b` `d2t`) warm `400.05 t/s`; **OpenAI Chat `T=0.7 k=0` (`-bs`, Patch `26`) `111.43 -> 184.58 t/s` (`+65.65%`)**; `128K = 82.00`, `c=8 = 386.24`.
  - `Gemma-4-26B-A4B-IT`: `MTP K=6` (`25a+25c`) `150.89 -> 384.19 t/s` (`1.784 -> 0.680 J/tok`, cold peak `395.08` / hot `450.20`); **OpenAI Chat `T=0.7 k=0` (`-bs`, Patch `26`) `102.38 -> 162.80 t/s` (`+59.01%`)**; live `c=8` agg `630.83 t/s`, `128K = 120.37 t/s`.
  - `empero-ai/Qwen3.8-4B-Distill`: Patch `15b` `pp7 +43.3%`, Patch `22` `+0.82%`.
  - `Inkling-2-Mini-48L`: Patch `23` `F16 138.76 t/s`, `0` NaNs.
  - `Qwen/Qwen3.8-27B`: opt-in `-cts f16` `46.52 t/s` (`-72 MiB` VRAM); `MTP K=6` (`25a+25b` `d2t` `40K`) cold peak `106.92` / code-edit `137.70 t/s`.
  - `Chandra-OCR-2` (`Q8_0`): `pp1024 6,730 -> 7,927.55 t/s` (`+17.8%`, `832/832` bit-exact). Honest negative proofs: Patches `19A` ([data/wave5_19a_live_sanity.json](data/wave5_19a_live_sanity.json)) and `21` ([patches/MANIFEST.md](patches/MANIFEST.md)) cleanly reverted.
- **Live 4-GPU Cross-Architecture Telemetry & `rooflab fit` Calibration (`RTX 5090 sm_120`, `RTX 4090 sm_89`, `RTX 3090 sm_86`, `NVIDIA L4 sm_89`):** Across **`22` live counterbalanced `AB/BA` runs** (`v0.6.0` on RTX 3090 + `v0.5.0` on Runpod/Colab; `22/22` `p_perm <= 0.03125`, `22/22` `VmSwap = 0 kB`, `0` spills across all 5 architectures `sm_80/86/89/90/120`, `J/tok` verified within `<= 3%` of `W / tok_s`), `rooflab` achieves **`1.536x`** geometric mean speedup and **`-36.38%`** mean energy reduction (`RTX 5090`: `G4-26B 453.89 t/s` `1.685x` `-57.0% J/tok`, `G4-E2B 619.84 t/s` `1.812x` `-55.8% J/tok`, `Qwen3.8-27B 82.16 t/s` `84.7%` STREAM; `RTX 4090`: `G4-26B 317.02` `1.623x`, `G4-E2B 453.07` `1.583x`, `Qwen3.8-27B 51.79` `92.7%` STREAM; `L4`: `G4-26B 101.10` `1.263x`, `G4-E2B 161.56` `1.309x`, `Qwen3.8-27B 14.36` `93.9%` STREAM), while cross-arch physical calibration cuts `rooflab fit` error from **`21.10%` raw MAPE down to `7.47%` per-arch calibrated MAPE** (`8.4%` global pooled, `10.5%` LOGO-CV; `RTX 5090 5.7%`, `RTX 4090 5.7%`, `L4 3.4%`).

#### Energy Measurement Methodology (Full Transparency)
- **GPU board power only (NVML):** Every `W` and `J/tok` figure uses `nvmlDeviceGetPowerUsage` (GPU core + VRAM + board VRMs) and excludes `+40-80 W` host CPU/RAM/PSU wall-socket draw.
- **Request-integral vs. steady-state:** Split-screen live demo figures (`2.08` vs `0.72 J/tok`, `2.90x` lower energy/tok) integrate `100 ms` NVML samples over the full request using the exact same method on both arms (including idle ramp-up; steady-state optimized draw is `~280 W / 354 tok/s ~= 0.79 J/tok`).
- **Power-limit transparency:** The `v0.6.0` RTX 3090 matrix and split-screen demo were measured at a `300 W` board power cap (`350 W` stock TDP trades slightly higher boost clocks and verify throughput for slightly higher plain `B=1` `J/tok`).

#### Model Provenance & Upstream Lineage (GGUF Header Verified)
- `Qwen3.8-27B-UD-Q4_K_XL` (`Qwen/Qwen3.8-27B`, `qwen35`, Unsloth) and `Qwen3.6-35B-A3B` (`Qwen/Qwen3.6-35B-A3B`, `qwen35moe`, Unsloth `UD-IQ4_XS`/`UD-Q4_K_S`) are official Alibaba Qwen releases.
- By contrast, **`Qwen3.8-35B-A3B-IQ3_M`** (`empero-ai/Qwen3.8-35B-A3B-Distill`, community SFT/distillation by `empero-ai` on the `Qwen/Qwen3.6-35B-A3B` `qwen35moe` base, `256` experts) and **`Qwen3.8-4B-Q4_K_M`** (`empero-ai/Qwen3.8-4B-Distill`, community full-parameter distillation by `empero-ai` into the `Qwen3.5-4B` `qwen35` architecture) are **community post-trained distillations, NOT official Alibaba Qwen releases**.

</details>

<details>
<summary>11-GPU / 7-Generation Hardware Atlas &amp; 7-GPU Ozaki-II FP64 Emulation Contrast</summary>

Measured across 11 GPUs / 7 NVIDIA generations ([docs/BUNDLES_E_F_AND_ATLAS_V3.md](docs/BUNDLES_E_F_AND_ATLAS_V3.md), [profiles/layer_probe_atlas_v3.json](profiles/layer_probe_atlas_v3.json)):
- **Datacenter & Workstation Silicon:** `sm_75` (`T4`), `sm_80` (`A100` `1,663.9 GB/s`), `sm_86` (`RTX 3090` `879.69..885.62 GB/s` P0), `sm_89` (`L4` + `RTX 4090` `946.4 GB/s`), `sm_90` (`H100` `2,952.7 GB/s` + **`H200 SXM` `3,998.56 GB/s` HBM3e, `53.48 MB` L2 cliff, `63.35 TF` native FP64** in [profiles/hbm_datacenter_atlas_v3.json](profiles/hbm_datacenter_atlas_v3.json)), `sm_103` (`B300` `5,664.2 GB/s`, `1,807 TF` BF16 / `3,469 TF` FP8), and `sm_120` (`RTX PRO 6000 Server` `1,491.8 GB/s` + **`RTX PRO 6000 Workstation` `1,610.11 GB/s`, `192.88 MB` L2 @ `8,579.5 GB/s`, `0.594 us/node`** in [profiles/blackwell_workstation_atlas_v3.json](profiles/blackwell_workstation_atlas_v3.json) + `RTX 5090` `1,671.2 GB/s`, **`1,380.9 TF` NVFP4**).
- **7-GPU Ozaki-II FP64 Emulation Contrast ([ADR-007](docs/decisions/ADR-007-ozaki-ii-fp64-emulation-scope.md)):** Wins `3.74x..6.76x` (`err ~ 1e-16`) on reduced-FP64 silicon (`RTX PRO 6000 WS/Server`, `B300`, `RTX 4090/5090`), loses cleanly on native-FP64 datacenter silicon (**`H200 SXM 0.044x-0.146x NO-GO`**, `A100 0.300x NO-GO`), and stays `NO-GO (HARD_PHYSICS)` for LLM decode.

</details>

<details>
<summary>3-Way Engine Comparison (<code>rooflab</code> vs Stock vs <code>vLLM FP8</code>), RTX 4090/5090 Trilogy, <code>21,097</code>-Op TBO, <code>7/7</code> <code>564</code>-Prompt Parity &amp; Speculative Policy</summary>

- **3-Way Engine Comparison (`RTX 6000 Ada 48 GB`, [data/engine_compare_orion_vs_vllm.json](data/engine_compare_orion_vs_vllm.json)):** On `google/gemma-4-26B-A4B-it` (`c=1,2,4,8`, `VmSwap=0`, `100 ms` NVML telemetry; transparent quant/template disclosure: `rooflab`/Stock run `Q4_K_XL` `13.27 GiB` `4/4` bit-exact `CER=0.0` while `vLLM 0.34.0` runs `FP8-dynamic` `26.67 GiB` direct-answer): **`rooflab`** (`00..15`) hits **`247.82` (`c=1`, `+62.4%` Stock, `1.83x` vLLM; `334.53` agg / `431.92` stream w/ `MTP K=6`), `307.08` (`c=2`, `1.44x`), `426.75` (`c=4`, `1.63x`), `627.82 agg t/s` (`c=8`, `0.3393 J/tok`, `+55.4%` Stock `403.91`, `1.32x` vLLM `475.59`)**. **Honest where `vLLM` wins:** lower `TTFT p50` at `c=1/2/8` (`54.2/78.9/516.1` vs `78.4/228.3/609.0 ms`), stronger `c=1->8` batch scaling (`3.51x` vs `2.53x`), and at `c=8` `vLLM FP8` beats `Stock Q4_K_XL` by `+17.75%` (`475.59` vs `403.91 t/s`) proving the `rooflab` kernel stack is what keeps `llama.cpp` ahead at high concurrency.
- **Independent Runpod `A40` QA & `7/7` Complete `564`-Prompt Parity Proofs:** Runpod `A40` ([data/a40_w5_master.json](data/a40_w5_master.json): `0` spills, `Patch 14` `+11.25%/+11.19%`, `Patch 15` `3,896/3,896` ops & `pp6..8 +2.2%..+3.2%`, full-vocab KLD `3.28x` below Stock floor) and all **`7/7` `564`-prompt parity proofs** are complete, closing with official `Qwen/Qwen3.8-27B` on `A40` ([data/qwen38_27b_564_parity.json](data/qwen38_27b_564_parity.json): **`402/564` vs `402/564` `+0.00pp`, `98.94%` verdict match, `200/200` MMLU exact**, `-7.9%` wall, `0/0` NaNs), `LFM2.5-24B` ([data/lfm25_24b_564_parity.json](data/lfm25_24b_564_parity.json): `117 -> 121/564 +0.71pp`, `-26.9%` wall), and `Inkling-2-Mini 48L` ([data/inkling_48l_564_parity.json](data/inkling_48l_564_parity.json): `170 -> 168/564 -0.35pp`, `91.13%` verdict match, `-21.4%` wall, live numeric `0` NaNs).
- **RTX 4090 (`sm_89`) & RTX 5090 (`sm_120`) Cross-Gen Transfer, `21,097`-Op Full TBO & Speculative Policy ([data/rtx4090_trilogy_bench.json](data/rtx4090_trilogy_bench.json), [data/rtx5090_trilogy_bench.json](data/rtx5090_trilogy_bench.json), [data/wave5_full_tbo_21097.json](data/wave5_full_tbo_21097.json), [data/ncu_wave5_warp_stall_audit.json](data/ncu_wave5_warp_stall_audit.json), [data/rtx4090_spec_sweep_winners.json](data/rtx4090_spec_sweep_winners.json)):** **`rooflab v0.5.0` (`00..20`) RTX 4090 Track A Gate:** **`21,095/21,097` PASS** across `156` unique ops + `test-spec-k-controller` & `test-spec-v2-tree` PASS (`VmSwap = 0`); the ONLY 2 failures are `GATED_DELTA_NET K=5` (`n_seq_tokens=300,2048`) which fail identically on Stock (`stock_crosscheck: 82/84`), proving **`0 / 21,097` patchset regressions** (`gate_pass_effective=true`); Runpod `SECURE` `ncu` hit host `NVreg_RestrictProfilingToAdminUsers=1` (`ERR_NVGPUCTRPERM`) and automatically captured the full `sm_89` `rooflab cuda-bench sass-audit` fallback across all `17` custom TUs (`654` kernels, `0` spill ops across all custom megakernels). **RTX 4090 Cross-Gen A/B:** **`20/21` `6/6 p=0.0156` STAT_WIN, `0` regressions** (`G4-26B Q8_0 278.40 +48.03%`, `F16 281.29 +32.69%`, `G4-E4B Q8_0 203.36 +17.36%`, `Qwen3.8-35B 276.84 +29.11%` / `pp512 +96.28%`, `LFM2.5-24B Q8_0 339.56 +5.69%`). **RTX 5090:** `11,872/11,874` ops PASS, `G4-26B Q8_0` **`440.71 t/s` (`+46.66%`)**, **`128K 216.62 t/s` (`+83.99%`)**, `G4-E4B Q8_0 326.00` (`+26.89%`), `Qwen3.8-35B 338.20` (`+19.96%`); Patch `16` ([data/16_wave5_g4_26b_sm120_fix_report.json](data/16_wave5_g4_26b_sm120_fix_report.json)) cured all `7` `sm_120` spills (`377/377` `0` spills) and lifted Blackwell `G4-26B pp512 +14.98% F16 / +13.11% Q8_0` (`+14.71%` over Stock). **Speculative Policy ([ADR-006](docs/decisions/ADR-006-lossless-speculative-decoding-and-dynk-policy.md)):** `ORION_SPEC_CONF_DYNK=0` beats `conf_dynk=ON` across `3/3` models (`+11.1%..+75.5%`; Patch `13` sets default `false` and fixes `DFlash+Tree8/12` BFS `HTTP 500 -> 0`), `mtp_w5_k6_nodynk` leads `G4-26B` (`428.8` cold / `653.5` hot / `520.0` `T=0.6` on RTX 4090; `394.63 cold / 450.20 hot` on RTX 3090) ahead of tied `DFlash v3/v4` (`10/10` OOD `v4` `+1.0433`, `Q4_0 K=6 299.89 t/s` `-192 MiB`), runtime `--lora-draft` pays `-6..-21 t/s` until statically merged, `Inkling T=0.6 -3.6%` disclosed, and `LFM2.5-24B DSpark` joins `G4-31B v3`/`Inkling DSpark v1` as honest `stock_retained` ([data/lfm25_dspark_report.json](data/lfm25_dspark_report.json)).

</details>

<details>
<summary>2018 4 GiB ThinkPad P52 Case Study (<code>Slice M6..M9</code>), RTX 3090 <code>Slice R1</code> Cliff Fix, <code>Chandra-OCR-2</code> Pareto &amp; Ledger Audit</summary>

Before generalizing across Strix Halo `128 GiB`, RTX 3090 `24 GiB`, and Apple Metal, we pressure-tested the physics engine on a 2018 `4 GiB` Lenovo ThinkPad P52 (`i7-8850H` + `Quadro P1000 sm_61` + `32 GiB` DDR4) squeezing 24B-35B sparse MoEs and 128K contexts under strict parity (`BIT_EXACT` or `KLD <= 0.0061`) and `VmSwap == 0 kB`:

![Figure 1: Running 35B AI Models on a 2018 4 GiB Laptop](assets/figures/fig1_architecture_and_throughput.png)

- **1.36x to 2.74x Faster Live Decode (`1.12x to 7.95x` Prefill) on ThinkPad P52 (`Slice M6..M9`):** `Gemma-4-E2B` climbs `35.0 -> 62.2 t/s` (`2.04x`), `70.12 t/s` (`+7.26%`, `Slice M6`), and **`67.92 -> 83.16 t/s` (`+22.44%`, 3-domain `6/6 STAT_WIN`, `21,043/21,043` `CUDA0` PASS, `0 kB` swap, `2,779 MiB` VRAM; `69.19 -> 81.33 t/s` `+17.56%` 5-domain) in `Slice M9` PROMOTED**; `Qwen3.6-35B-A3B` climbs `11.1 -> 26.7 t/s` (`2.40x` / `30.4 t/s` code-rich) + `+35.23%` at `32K` (`Split-KV FA`); `LFM2.5-24B` hits `28.9 t/s` (`1.47x` + `+3.50%` `M6`); `Gemma-4-26B` hits `25.4..29.9 t/s` (`+2.63%` `M6` + `+4.18%` `6/6` `M7 v2`); `LFM3-1.7B` hits `59.30 t/s` (`+6.87%` `6/6` `M6b`); `Inkling-2-Mini` hits `12.7 t/s` solo (`+0.98%` `M7 v2`, `+10.90%` at `64K`).
- **RTX 3090 FE Early `Slice R1` (`sm_86` Ampere `MMVQ` + `MMVF`, `ORION_DISABLE_R1_SM86=1`, [`configs/rtx-3090/models.ini.template`](configs/rtx-3090/models.ini.template)):** Measured `865.2 GB/s` sustained GDDR6X (`92.4%` of `936.1 GB/s`) and `4 -> 8 MiB` L2 latency cliff (`134.8 -> 272.6 ns`, `2.02x`); eliminated the `mmq-few` `B=4` cutoff cliff (`Qwen3.6-35B` `11.14 -> 8.81 ms -20.89%`, `Gemma-4-26B B=8` `17.19 -> 13.59 ms -20.97%`, `LFM2.5-24B B=8` `11.07 -> 9.13 ms -17.55%`), lifting live `Qwen3.6-35B (DFlash2 n=3)` `178.23 -> 206.51 t/s` (`+15.89%`, `-14.59% J/tok`), `Gemma-4-26B (MTP n=3)` `187.12 -> 197.90 t/s` (`+5.80%`), and `LFM2.5-24B` `273.61 -> 278.96 t/s` (`3,896/3,896 CUDA0` PASS, `0 B` spill, `6,030x` higher router F32 precision vs. TF32; see [vector SVG](docs/assets/rtx3090_slice_r1_cliff_fix.svg)).

![Slice R1 on RTX 3090 (sm_86): Eliminating the B=4 Dispatch Cliff](docs/assets/rtx3090_slice_r1_cliff_fix.png)

- **Live RTX 3090 `Chandra-OCR-2` Pareto & Regime Crossover (`vLLM`, frozen `datalab-to/chandra-ocr-2` `BF16`, `0.00%` CER; see [docs/OCR_PIPELINE.md](docs/OCR_PIPELINE.md)):**

| Regime / Role | Winning Stack | `C` | Median Latency | Throughput | Energy (`J/pg`) | Key Physics Finding |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Interactive Latency Optimum** | `W8A16 + MMFlash v3 (B=16)` | `1..4` | **`7.13-7.94 s/pg`** | `9.20 -> 22.47 ppm` (**`440.0 t/s`**) | `1,945.8 -> 793.9 J` | `B=16` block diffusion minimizes TTFT+step time (`BF16`: `7.15-7.99 s/pg`) |
| **Batch Throughput & Energy Optimum** | `MTP v2 (0 B VRAM) + Radix*` | `8..16` | `10.19 -> 15.10 s/pg` | **`38.19 -> 54.61 ppm`** (**`1,063.4 t/s`**) | **`466.2 -> 327.0 J`** | **`7.34x`** lower energy/page than `MTP v2 C=1` (`2,399.4 J/pg`); Time Opt != Energy Opt |

*\*Transparency note: Pareto sweep cycles `6` distinct pages modulo `6`; at `C=8..16`, `MTP v2` with `--enable-prefix-caching` reuses shared vision/KV hashes across repeated pages (`54.61 ppm` / `1,063.4 t/s`), whereas strictly unique pages at `C=16` are estimated at **`~46-50 pages/min`** (`MMFlash v3` batch runs receive 0 prefix-cache reuse). See [rtx3090_chandra2_pareto.png](docs/assets/rtx3090_chandra2_pareto.png) and [rtx3090_chandra2_pareto.svg](docs/assets/rtx3090_chandra2_pareto.svg).*

- **Audited Honest Science:** **`92` hash-chained ledger entries (`#0..#91`, head `d10456075a`)** (`60 KEPT / 20 REVERTED / 12 DISPROVEN` across ThinkPad P52 phases + Slices `M6`, `M7 v2`, `M6b`, `M8` + Colab `Session D`; plus `Slice M9` & `Slice R1` PROMOTED), `6` `300 DPI` P52 figures (`0..4` + `Figure 9` gap analysis), and `43` sanitized `llama.cpp` patches verified clean against upstream `e300919`. Read the full P52 narrative in **[ThinkPad P52 Case Study](docs/THINKPAD_P52_CASE_STUDY.md)** and the OCR Pareto matrix in **[docs/OCR_PIPELINE.md](docs/OCR_PIPELINE.md)**.

</details>

---

## Documentation & Playbooks

> Start with **[docs/INDEX.md](docs/INDEX.md)** for a role-based map of all guides, **[docs/decisions/README.md](docs/decisions/README.md)** for Architecture Decision Records (`ADR-001..008`), and **[docs/PYTHON_API.md](docs/PYTHON_API.md)** for the verified Python API reference.

| Document | Description |
| :--- | :--- |
| **[docs/INDEX.md](docs/INDEX.md)** | Role-based documentation hub (Quickstart, Operators, Kernel Authors, Contributors/Agents, Architecture) |
| **[docs/decisions/README.md](docs/decisions/README.md)** | Architecture Decision Records (`ADR-001` through `ADR-008`): quality invariants, 4-layer probing, SoA repacking, lock-free grids, FA dispatch, DynK, Ozaki-II scope, and gating |
| **[docs/PYTHON_API.md](docs/PYTHON_API.md)** | Verified Python API reference for public exports in `rooflab/__init__.py` with runnable stdlib examples |
| **[AGENTS.md](AGENTS.md)** | Contributor and AI-agent quickstart: repo layout, zero-dependency stdlib contract, silicon/privacy gotchas, and mandatory verification commands |
| **[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)** | 2-minute explanation of the Logistics + Timing + Workbench physics model and end-to-end `rooflab` pipeline |
| **[docs/LAYER_MODEL.md](docs/LAYER_MODEL.md)** | 6-Stage Physical System Stack (`Stage 1/6 -> Stage 6/6`), `MB/tok` & Ideal-vs-Real kernel tax, `KV` crossover, `ORION_LAYER_PROFILE=1` residual attribution, and P52 kernel case studies |
| **[docs/HARDWARE_GUIDES.md](docs/HARDWARE_GUIDES.md)** | Copy-paste field playbooks for **AMD Strix Halo (`gfx1151`)**, **NVIDIA RTX 3090 (`sm_86`)**, **Apple Silicon (`M1..M4`)**, and **4-8 GiB hybrid laptops** |
| **[docs/CLI_REFERENCE.md](docs/CLI_REFERENCE.md)** | Complete command and flag reference (`cmd`, `run`, `discover`, `report`, `fit`, `doctor`, `probe`, `autopilot`, `bench-api`, `ocr-bench`, `compare`, `card`, `live`, `explain`, `xray`, `diagnose`, `optimize`, `inspect`, `stats`, `ledger`, `hw-probe`, `vn-plan`, `export-patches`) |
| **[docs/OCR_PIPELINE.md](docs/OCR_PIPELINE.md)** | End-to-end multimodal/OCR pipeline optimization guide (`Chandra-OCR-2`, `Qwen-VL`, `olmOCR`, `Gemma-4 Vision`, `DeepSeek-OCR`): async prefetch, `28px` patch alignment, loop guard, `0.0%` CER parity gate |
| **[ThinkPad P52 Case Study](docs/THINKPAD_P52_CASE_STUDY.md)** | Complete ThinkPad P52 (`4 GiB` Quadro P1000) + Slice `M6..M9` evidence, `6` publication figures (`0..4` + `Figure 9` gap analysis), terminal scorecards, and ledger highlights |
| **[configs/rtx-3090/](configs/rtx-3090/) & [configs/strix-halo-128g/](configs/strix-halo-128g/)** | Ready-to-run build scripts and `models.ini` templates for RTX 3090 and AMD Strix Halo |
| **[docs/RTX3090_PRESETS.md](docs/RTX3090_PRESETS.md)** | Club-3090 1-command `llama-server` presets (`Gemma-4-26B F16/Q8_0`, `Qwen3.8-35B/27B MTP`, `Gemma-4-E2B/E4B`, `Chandra-OCR-2`, `Inkling-2-Mini`, `128K` long context) & pre-flight P0/TDP checks |
| **[docs/ROLLBACK_AND_RELEASE_RUNBOOK.md](docs/ROLLBACK_AND_RELEASE_RUNBOOK.md)** | Complete `ORION_DISABLE_*` (`00..26`) C++ runtime kill-switch table, `< 60 s` stock rollback, error budget release gates, `< 5 min` `git apply -R` revert, and 6-step post-launch runbook |
| **[docs/CPU_AND_LAUNCH_GUIDE.md](docs/CPU_AND_LAUNCH_GUIDE.md)** | Verified `AVX2` / AMD `Zen` CPU kernel stack (`02_cpu_avx2_kernels.patch`), `ulmBLAS` CPU audit, and pre-launch readiness checklist |
| **[scripts/benchmark_your_gpu.sh](scripts/benchmark_your_gpu.sh)** | Zero-PII 1-command `doctor` + `layer-probe` + `atlas-ingest` + default `discover` community GPU Hardware Atlas contribution script |
| **[docs/DRAFTERS.md](docs/DRAFTERS.md)** & **[kits/chandra2_rtx3090/](kits/chandra2_rtx3090/)** | Lossless speculative drafters on Hugging Face ([`chandra-ocr-2-mmflash-dpace-v3`](https://huggingface.co/Scientist42/chandra-ocr-2-mmflash-dpace-v3) `E[tau]=5.43` on-policy `2.40x` over v1, [`chandra-ocr-2-mtp-dpace-v2`](https://huggingface.co/Scientist42/chandra-ocr-2-mtp-dpace-v2) `0 B` VRAM drop-in, [`gemma-4-26B-A4B-it-mtp-dpace-Q4_0-GGUF`](https://huggingface.co/Scientist42/gemma-4-26B-A4B-it-mtp-dpace-Q4_0-GGUF)) + RTX 3090 Maximum-Stack scripts |
| **[kits/training/](kits/training/)** | Reproducible Colab L4/A100/RTX 3090 scripts for `Chandra-OCR-2` `MMFlash` (`v1`/`v2`) & Stock-`MTP` `v2`, `Gemma-4` QAT-MTP GKD+D-PACE (`--apply-lora-npz`), and 9-pillar BF16 `imatrix` + KLD gating |
| **[docs/BUNDLES_E_F_AND_ATLAS_V3.md](docs/BUNDLES_E_F_AND_ATLAS_V3.md)** | `rooflab v0.5.0` CUDA patchset architecture, 7-GPU Ozaki-II FP64 contrast, and **11-GPU / 7-generation empirical hardware atlas** (`sm_75`/`sm_80`/`sm_86`/`sm_89`/`sm_90`/`sm_103`/`sm_120` + Consumer RTX Trilogy `3090/4090/5090` + `H200` + `RTX PRO 6000 WS`) |
| **[patches/MANIFEST.md](patches/MANIFEST.md)** | All `43` standalone sanitized `llama.cpp` patches (`01..06`, `bundle_e`, `bundle_f_01..03`, `bundle_g_00..04`, `05..20`, `22..26` excl. reverted `19A`/`21`, + `build_d2t_sidecar.py` + upstream PRs) with SHA-256 digests and `180+` compiled `ORION_*` C++ kill-switches |
| **[ledger/LEDGER.md](ledger/LEDGER.md)** | Tamper-evident SHA-256 hash-chained experiment ledger (`#0..#91`, pinned [ledger/HEAD](ledger/HEAD)) |
| **[CHANGELOG.md](CHANGELOG.md)** | Release history (`v0.1.0` -> `v0.6.2`) following Keep a Changelog |
| **[CONTRIBUTING.md](CONTRIBUTING.md)** & **[SECURITY.md](SECURITY.md)** | Zero-`numpy` contribution rules, required CI verification gates, and private vulnerability disclosure + threat model |

<details>
<summary>Deep Research Reports &amp; Formal Specifications (<code>docs/</code>)</summary>

- [docs/SYSTEM_MODEL_V3.md](docs/SYSTEM_MODEL_V3.md) & [docs/SYSTEM_MODEL_V3_2.md](docs/SYSTEM_MODEL_V3_2.md) -- First-principles 6-layer model & instruction roofline
- [docs/STAGE2A_FALSIFICATION_REPORT.md](docs/STAGE2A_FALSIFICATION_REPORT.md) -- 3-GPU (`sm_61` / `sm_75` / `sm_89`) empirical falsification (`1.19M` MoE tokens)
- [docs/MODEL_PROBLEMS_AND_IMPROVEMENTS.md](docs/MODEL_PROBLEMS_AND_IMPROVEMENTS.md) -- Per-model bottleneck triage across 6 production models
- [docs/HARDWARE_TUNING_METHODOLOGY.md](docs/HARDWARE_TUNING_METHODOLOGY.md) -- Linux `I2C SPD`, `NVML`, `MSR 0x194`, iGPU offload, and `dTLB` PMU playbook
- [docs/UNIVERSAL_V4_BLUEPRINT.md](docs/UNIVERSAL_V4_BLUEPRINT.md), [docs/HYDROGEN_V4_BLUEPRINT.md](docs/HYDROGEN_V4_BLUEPRINT.md), & [docs/OPUS55_VS_HYDROGEN_DELTA.md](docs/OPUS55_VS_HYDROGEN_DELTA.md) -- Universal v4.0 engineering blueprints
- [docs/UPSTREAM_PR_PROPOSALS.md](docs/UPSTREAM_PR_PROPOSALS.md) -- Clean-room upstream `ggml-org/llama.cpp` PR proposals
- [docs/PAPER_RESEARCH_2026_EN.md](docs/PAPER_RESEARCH_2026_EN.md) & [docs/ROLLBACK_AND_RELEASE_RUNBOOK.md](docs/ROLLBACK_AND_RELEASE_RUNBOOK.md) -- 2024-2026 literature survey and operational rollback & release runbook

</details>

---

## Verification & Audits

```bash
python3 -B -m unittest discover -s tests -q     # 440+ unit & Prove-It tests (0 GPU required)
python3 -B scripts/repo_integrity_check.py .    # AST, relative links/figures, JSON/JSONL, patches
python3 -B scripts/privacy_audit.py .           # PII, secrets, local paths, PNG metadata, dashes
EXPECT_HEAD="$(tr -d ' \t\r\n' < ledger/HEAD)"
python3 -B -m rooflab ledger verify ledger/orion_runs.chained.jsonl --min-entries 92 --expect-head "$EXPECT_HEAD"
```

---

## Hardware & Compute Partners

All multi-architecture probes and `0`-spill kernel gates so far (`RTX 3090`, `RTX 4090`, `RTX 5090`, `L4`, `A40`, `H100`, `H200`, `B300`, `RTX PRO 6000`) have been self-funded. If you operate GPU cloud or hardware infrastructure (`H100`, `H200`, `B200`, `RTX 5090`, `RTX PRO 6000`) and want reproducible, `0%`-quality-loss open-source `llama.cpp` kernels, roofline profiles, and `J/tok` benchmarks on your silicon (with partner attribution in tables and release notes), open a [Hardware Profile Request](.github/ISSUE_TEMPLATE/hardware_profile.yml), DM [@scientist42lab on X](https://x.com/scientist42lab), or support via [Ko-fi (ko-fi.com/scientist42)](https://ko-fi.com/scientist42).

---

## Community, Security & License

- Report bugs via [Bug Report](.github/ISSUE_TEMPLATE/bug_report.yml) or share measured hardware profiles via [Hardware Profile Request](.github/ISSUE_TEMPLATE/hardware_profile.yml).
- Contribution guidelines live in [CONTRIBUTING.md](CONTRIBUTING.md); release notes in [CHANGELOG.md](CHANGELOG.md); responsible security disclosure & threat model in [SECURITY.md](SECURITY.md).
- **Support Open Compute:** If `rooflab` or our lossless drafters save you GPU hours, you can support open-source research and compute on [Ko-fi (ko-fi.com/scientist42)](https://ko-fi.com/scientist42).
- **License:** MIT License. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
