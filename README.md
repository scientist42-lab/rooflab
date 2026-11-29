# rooflab *(formerly `orion-opt-lab`)*

![Python >=3.10](https://img.shields.io/badge/Python-%3E%3D3.10-blue?style=flat-square)
![Zero-Dep Stdlib Core](https://img.shields.io/badge/Core-Zero--Dep%20Stdlib-009E73?style=flat-square)
![License: MIT](https://img.shields.io/badge/License-MIT-slate?style=flat-square)
![Hardware](https://img.shields.io/badge/Hardware-NVIDIA%20%7C%20AMD%20UMA%20%7C%20Apple%20Metal%20%7C%20CPU-56B4E9?style=flat-square)
![Multi-Engine](https://img.shields.io/badge/Engines-llama.cpp%20%7C%20vLLM%20%7C%20SGLang%20%7C%20Ollama%20%7C%20MLX%20%7C%20OpenAI--HTTP-E69F00?style=flat-square)

**rooflab** *(formerly `orion-opt-lab`)* is a physics-grounded, cross-hardware local LLM optimization and statistical benchmarking lab spanning `llama.cpp`, `vLLM`, `SGLang`, `Ollama`, `MLX`, and any `openai-http` endpoint. It pairs a zero-dependency hardware/model roofline solver and engine-native auto-calibrator with counterbalanced `AB/BA` statistical gating, hard `VOID` safety vetoes, and pure-SVG scorecards.

---

## 30-Second Quick Start

Install editable (`rooflab` + `orion-opt-lab` entry points) or run directly from source with zero external dependencies (`python3 -m rooflab ...`):

```bash
pip install -e .        # zero required pip dependencies (optional extras: .[forensics])
```

```bash
# 1. Size models against your machine (local GGUFs, built-in catalog, or remote hf:// URIs)
rooflab fit --profile auto
rooflab fit --hf hf://Qwen/Qwen3-32B --hf hf://datalab-to/chandra-ocr-2 --profile rtx3090 --engine vllm

# 2. Scan for hardware/OS pitfalls in 5s (TTM pool, NVML P2/Field 82 temp, ReBAR, swap)
rooflab doctor

# 3. Inspect available engines or run Tier-B engine-native bandwidth/quant calibration
rooflab probe --list-engines
rooflab probe --engine llamacpp --model /path/to/model.gguf --out silicon_profile_v4.json

# 4. Generate a physics-optimized plan + launch script for any engine (add --sweep --run-ab to verify live)
rooflab autopilot --model /path/to/model.gguf --profile auto --engine llamacpp --out-dir ./rooflab_out

# 5. Benchmark any live OpenAI-compatible server, compare runs, and render a pure-SVG scorecard
rooflab bench-api --url http://127.0.0.1:8081/v1 --concurrency 1,2,4 --cache-mode cold --out api_run.json
rooflab compare run_a.json run_b.json --label-a "Vulkan RADV" --label-b "ROCm HIP"
rooflab card api_run.json --out scorecard.svg

# 6. Realtime physical limits monitor (ANSI TUI or --web offline SSE dashboard; zero-sudo uncore_imc/RAPL/NVML)
rooflab live --demo --once
rooflab live --web --demo --port 8765

# 7. Decompose any model across the 5-Layer Physical Model (L1->L5) + export dark HTML/SVG X-Ray
rooflab explain --demo
rooflab xray --demo --measured-tps 28.8 --html xray.html

# 8. Universal lossless Multimodal/OCR pipeline benchmark & zero-CER parity gate
rooflab ocr-bench --demo
rooflab ocr-bench --url http://127.0.0.1:8000/v1 --concurrency 1,2,4 --prefetch 4 --out ocr_run.json
```

### Real Glass-Box Output (`rooflab autopilot`)

Every prediction, bottleneck percentage, and chosen flag includes a plain-English physical rationale (zero black-box magic):

```text
+----------------------------------------------------------------------------+
| ORION AUTOPILOT // STAGE 1: PHYSICS PLAN & PARETO MATRIX                   |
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

---

## Why `rooflab`?

| Capability | `rooflab` | `llmfit` | `rigtune` | `GuideLLM` |
| :--- | :--- | :--- | :--- | :--- |
| **Zero-Dep Core + Remote `hf://` Sizing** | Pure stdlib `fit` (`GGUF` HTTP-Range `< 2 MiB` + `safetensors` + DeepSeek MLA + VLM `mmproj`) | Static VRAM/RAM calculator + TUI | No catalog sizing matrix | Serving client only |
| **Hardware Pitfall Scanner (`doctor`)** | AMD `ttm.pages_limit`, NVML `P2` + GDDR6X Field `82` + `BAR1` ReBAR, Apple `iogpu.wired_limit_mb`, swap/governor | Basic hardware detection | Hardware detection | None |
| **Physics Bottleneck & 5-Layer X-Ray (`explain` / `xray`)** | Coupled `L1 -> L5` Logistics + DAG + Instruction Roofline, `KV` crossover, `ORION_LAYER_PROFILE=1` residual attribution & HTML+SVG export ([LAYER_MODEL.md](docs/LAYER_MODEL.md)) | Heuristic fit score | Black-box sweeps | None |
| **Realtime Physical Monitor (`live` / `--web`)** | Zero-dep 72-col ANSI TUI & `127.0.0.1` SSE dashboard reading zero-sudo `perf_event_open(2)` `uncore_imc` DDR4 BW, Intel RAPL W/J, NVML PCIe & `VmSwap` alarm | None | Static snapshots | None |
| **Engine-Native Auto-Calibration** | Tier-B `test-backend-ops` (`CPY`, `MUL_MAT`, `FLASH_ATTN_EXT`) + `llama-bench` `-mmp 0` vs `mmap` (`MEAS`/`PRIOR` tagged) | None | None | None |
| **Multi-Engine Honest Launchers** | `llamacpp`, `vLLM`, `SGLang`, `Ollama`, `MLX`, `openai-http` (explicitly rejects unsupported knobs) | Advisory only | Multi-engine | Any OpenAI HTTP |
| **Cold/Warm `bench-api` & Quiescence Gate** | Keep-Alive + `TCP_NODELAY`, `--cache-mode cold\|warm` prefix contamination check, burst ITL `p50/p95/p99`, `AB/BA/BA/AB`, Host Quiescence (`VOID_NOISE`), native `perf_event_open(2)`, 20 Hz `VOID` veto | None | Quality guard + sweep | Aggregate HTTP stats |
| **Lossless Multimodal/OCR Pipeline (`ocr-bench`)** | Async PDF/image `PrefetchPageQueue`, conservative margin trim + `28px` patch grid, live repeat-loop guard, strict `0.0%` CER/WER/Table/LaTeX parity gate, 6-state bottleneck classifier ([OCR_PIPELINE.md](docs/OCR_PIPELINE.md)) | None | None | Text prompts only |
| **Zero-Dep SVG Scorecard & Ledger** | `rooflab card` (`880x440` SVG) + `compare` + SHA-256 hash-chained `ledger` | None | Reports | Reports |

---

## Proven in the Extreme: 2018 4 GiB ThinkPad P52 Case Study

Before generalizing across Strix Halo `128 GiB`, RTX 3090 `24 GiB`, and Apple Metal, we pressure-tested the physics engine on a 2018 `4 GiB` Lenovo ThinkPad P52 (`i7-8850H` + `Quadro P1000 sm_61` + `32 GiB` DDR4) squeezing 24B-35B sparse MoEs and 128K contexts under strict parity (`BIT_EXACT` or `KLD <= 0.0061`) and `VmSwap == 0 kB`:

![Figure 1: Running 35B AI Models on a 2018 4 GiB Laptop](assets/figures/fig1_orion_architecture_and_throughput.png)

- **1.36x to 2.74x Faster Live Decode (`1.12x to 7.95x` Prefill):** `Qwen3.6-35B-A3B` climbs `11.1 -> 26.7 t/s` (`2.40x` greedy / `30.4 t/s` `2.74x` code-rich) + `+35.23%` at `32K` (`W5-11v2`); `Gemma-4-E2B` climbs `35.0 -> 62.2 t/s` (`2.04x` 7-prompt peak) and **`70.12 t/s` 5-domain (`+7.26%`, `code_refactor +13.34%`)** in Slice `M6`; `LFM2.5-24B` hits `28.9 t/s` (`1.47x` + `+3.50%` Slice `M6`); `Gemma-4-26B` hits `25.4..29.9 t/s` (`+2.63%` Slice `M6` + **`+4.18%` `6/6` Slice `M7 v2`**); `LFM3-1.7B` jumps **`55.49 -> 59.30 t/s` (`+6.87%` `6/6` Slice `M6b`, `stem_science +10.43%`)**; `Inkling-2-Mini` hits `12.7 t/s` solo (`+0.98%` `-8 MiB` Slice `M7 v2`, `+10.90%` at `64K`).
- **Audited Honest Science:** **`92` hash-chained ledger entries (`#0..#91`, head `ab38987970`)** (`60 KEPT / 20 REVERTED / 12 DISPROVEN` across Waves `0..6B` + Slices `M6`, `M7 v2`, `M6b`, `M8` + Colab `Session D`), `6` `300 DPI` publication figures (`0..4` + Post-Wave-6B `Figure 9` gap analysis), and `6` sanitized `llama.cpp` patch buckets verified clean against upstream `e300919`.

Read the full narrative, all `6` publication figures, terminal scorecards, and Wave `0..6B` + Slice `M6` tables in **[docs/ORION_P52_CASE_STUDY.md](docs/ORION_P52_CASE_STUDY.md)**.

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
| **[docs/DRAFTERS.md](docs/DRAFTERS.md)** & **[kits/chandra2_rtx3090/](kits/chandra2_rtx3090/)** | Lossless speculative drafters on Hugging Face ([`Scientist42/chandra-ocr-2-mmflash-dpace`](https://huggingface.co/Scientist42/chandra-ocr-2-mmflash-dpace), `E[tau]=5.00`) + RTX 3090 `vLLM`/`SGLang` launch scripts |
| **[kits/training/](kits/training/)** | Reproducible Colab L4/A100/RTX 3090 scripts for `Chandra-OCR-2` MMFlash D-PACE, `Gemma-4` QAT-MTP GKD+D-PACE (`--apply-lora-npz`), and 9-pillar BF16 `imatrix` + KLD gating |
| **[patches/MANIFEST.md](patches/MANIFEST.md)** | Standalone sanitized `llama.cpp` patch buckets (`01..06` + upstream PRs) with SHA-256 digests and `ORION_*` kill-switches |
| **[ledger/LEDGER.md](ledger/LEDGER.md)** | Tamper-evident SHA-256 hash-chained experiment ledger (`#0..#91`, pinned [ledger/HEAD](ledger/HEAD)) |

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
python3 -B -m unittest discover -s tests -q     # 264+ unit & Prove-It tests (0 GPU required)
python3 -B scripts/repo_integrity_check.py .    # AST, relative links/figures, JSON/JSONL, patches
python3 -B scripts/privacy_audit.py .           # PII, secrets, local paths, PNG metadata, dashes
python3 -B -m rooflab ledger verify ledger/orion_runs.chained.jsonl --min-entries 92 --expect-head ab38987970
```

## License

MIT License. See [LICENSE](LICENSE).
