# Documentation Hub (`docs/INDEX.md`)

Role-based navigation across all **rooflab** guides, architecture decision records, hardware playbooks, verified API references, and empirical research reports.

---

## Reading Paths by Role

### 1. New Users (2-Minute Quickstart)
1. [README.md](../README.md) -- Quickstart, core benchmark table, and honest caveats.
2. [DOCKER.md](DOCKER.md) -- 1-command GHCR CUDA container (`ghcr.io/scientist42-lab/rooflab-llamacpp:cuda`), Compose, and local SHA-256 build.
3. [models/README.md](models/README.md) -- Per-model launch recipes across `16 / 24 / 32 / 128 GB` (`Qwen4-35B`, `Gemma-4-26B`, `Qwen3.6-35B`, `Qwen3.8-27B`, `Inkling-2-Mini`, `LFM2.5-24B`, `Chandra-OCR-2`).
4. [BENCHMARKS.md](BENCHMARKS.md) -- Full 9-model, 4-GPU, 11-GPU atlas, `vLLM` comparison, parity proofs, and methodology.
5. [HARDWARE_MATRIX.md](HARDWARE_MATRIX.md) -- Verified community & silicon roofline matrix across 13 measured GPUs/APUs + 1-command submission (`uvx rooflab probe --detect-only --submit-url`).
6. [HOW_IT_WORKS.md](HOW_IT_WORKS.md) -- 2-minute overview of the Logistics + Timing + Workbench physics engine.
6. [CLI_REFERENCE.md](CLI_REFERENCE.md) -- Complete CLI subcommand and flag reference (`cmd`, `run`, `fit`, `doctor`, `discover`, `probe`, `autopilot`, `bench-api`, `ocr-bench`, `live`, `explain`, `xray`, `compare`, `card`, `stats`, `ledger`).
7. [PYTHON_API.md](PYTHON_API.md) -- Verified public Python API reference for all `96` lazy exports (plus `__version__`) in `rooflab/__init__.py` with runnable stdlib examples.

### 2. Hardware Operators (RTX 3090 / 4090 / 5090, Strix Halo, Apple Metal, Laptops)
1. [RTX3090_PRESETS.md](RTX3090_PRESETS.md) -- Copy-pasteable `llama-server` commands for RTX 3090 (`Gemma-4-26B F16/Q8_0/128K`, `Qwen3.8-35B/27B MTP`, `Gemma-4-E2B/E4B`, `Chandra-OCR-2`, `Inkling-2-Mini`) + P0/TDP hygiene + runtime kill-switches.
2. [ROLLBACK_AND_RELEASE_RUNBOOK.md](ROLLBACK_AND_RELEASE_RUNBOOK.md) -- Complete `ORION_DISABLE_*` (`00..20`) C++ runtime kill-switch table, `< 60 s` emergency stock rollback, error budget release gates, `< 5 min` `git apply -R` revert, and 6-step post-launch verification runbook.
3. [HARDWARE_GUIDES.md](HARDWARE_GUIDES.md) -- Field playbooks for AMD Strix Halo (`gfx1151`), NVIDIA RTX 3090 (`sm_86`), Apple Silicon (`M1..M4`), and 4-8 GiB hybrid laptops.
4. [../STRIX_HALO_AUDIT_REPORT.md](../STRIX_HALO_AUDIT_REPORT.md) -- AMD Strix Halo (`gfx1151`, 128 GiB UMA) Layer-0 telemetry, Vulkan RADV vs ROCm HIP audit, and Phase 0-7B verified speculative benchmarks.
5. [HARDWARE_TUNING_METHODOLOGY.md](HARDWARE_TUNING_METHODOLOGY.md) -- Linux `I2C SPD`, `NVML`, `MSR 0x194`, iGPU offload, and `dTLB` PMU methodology.
6. [CPU_AND_LAUNCH_GUIDE.md](CPU_AND_LAUNCH_GUIDE.md) -- Verified `AVX2` / AMD `Zen` CPU kernel stack (`02_cpu_avx2_kernels.patch`), `ulmBLAS` CPU audit, and pre-launch checklist.
7. [OCR_PIPELINE.md](OCR_PIPELINE.md) -- Multimodal/OCR serving optimization (`Chandra-OCR-2`, `Qwen-VL`, `olmOCR`, `Gemma-4 Vision`, `DeepSeek-OCR`) with `0.0%` CER parity gating.
8. [BUNDLES_E_F_AND_ATLAS_V3.md](BUNDLES_E_F_AND_ATLAS_V3.md) -- Complete English engineering guide to the `rooflab v0.5.0` CUDA patchset, 11-GPU / 7-Gen Hardware Atlas, and cross-arch gates.

### 3. CUDA & CPU Kernel Engineers
1. [decisions/README.md](decisions/README.md) -- Architecture Decision Records (`ADR-001` through `ADR-008`: zero-loss invariant, 4-layer probing, zero-unpack SoA, silicon traps, FA dispatch, speculative policy, Ozaki-II scope, kill-switches).
2. [BUNDLES_E_F_AND_ATLAS_V3.md](BUNDLES_E_F_AND_ATLAS_V3.md) -- `rooflab v0.5.0` CUDA patchset architecture, **11-GPU / 7-Gen Hardware Atlas** (`layer_probe_atlas_v3`, `rtx_trilogy_atlas_v3`, `hbm_datacenter_atlas_v3`, `blackwell_workstation_atlas_v3`), **7-GPU Ozaki-II FP64 contrast**, `7/7` `564`-prompt parity proofs, and cross-gen gates.
3. [../patches/MANIFEST.md](../patches/MANIFEST.md) -- Complete index of sanitized `llama.cpp` patches with SHA-256 digests and `160+` `ORION_*` kill-switches.
4. [LAYER_MODEL.md](LAYER_MODEL.md) -- 6-Stage Physical System Stack (`Stage 1/6 -> Stage 6/6`), `MB/tok` accounting, `KV` crossover solver, and `ORION_LAYER_PROFILE=1` attribution.
5. [MODEL_PROBLEMS_AND_IMPROVEMENTS.md](MODEL_PROBLEMS_AND_IMPROVEMENTS.md) -- Per-model bottleneck triage across production sparse-MoE and dense architectures.
6. [UPSTREAM_PR_PROPOSALS.md](UPSTREAM_PR_PROPOSALS.md) -- Clean-room upstream `ggml-org/llama.cpp` PR designs.

### 4. Speculative Decoding & Systems Researchers
1. [DRAFTERS.md](DRAFTERS.md) -- Lossless speculative drafter catalog (`Chandra-OCR-2 MMFlash/MTP`, `Gemma-4-26B MTP/DFlash`, `Qwen3.8-27B/35B MTP`) and contamination-free training methodology.
2. [decisions/ADR-006-lossless-speculative-decoding-and-dynk-policy.md](decisions/ADR-006-lossless-speculative-decoding-and-dynk-policy.md) -- Empirical `ORION_SPEC_CONF_DYNK=0` vs adaptive DynK findings, static LoRA merge advantage, and 10-domain OOD gate discipline.
3. [SYSTEM_MODEL_V3.md](SYSTEM_MODEL_V3.md) & [SYSTEM_MODEL_V3_2.md](SYSTEM_MODEL_V3_2.md) -- First-principles analytical roofline, instruction roofline, and coupled Von-Neumann equations.
4. [STAGE2A_FALSIFICATION_REPORT.md](STAGE2A_FALSIFICATION_REPORT.md) -- Cross-GPU (`sm_61`, `sm_75`, `sm_89`) empirical falsification over `1.19M` MoE tokens.
5. [ThinkPad P52 Case Study](THINKPAD_P52_CASE_STUDY.md) -- Complete ThinkPad P52 (`4 GiB` Quadro P1000) + Slice `M6..M9` case study and `300 DPI` figures.
6. [PAPER_RESEARCH_2026_EN.md](PAPER_RESEARCH_2026_EN.md) -- 2024-2026 inference systems literature survey.

### 5. Repository Contributors
1. [../CONTRIBUTING.md](../CONTRIBUTING.md) -- Zero-`numpy` contribution rules and CI verification checklist.
2. [../SECURITY.md](../SECURITY.md) -- SSRF/header/GGUF parser threat model and vulnerability disclosure policy.
3. [../CHANGELOG.md](../CHANGELOG.md) -- Keep-a-Changelog release history.
4. [../ledger/LEDGER.md](../ledger/LEDGER.md) -- Tamper-evident SHA-256 hash-chained experiment ledger (`#0..#91`, pinned [../ledger/HEAD](../ledger/HEAD)).

---

## Complete Document Directory (`docs/`)

| Document | Category | Summary |
| :--- | :--- | :--- |
| [INDEX.md](INDEX.md) | Hub | Role-based documentation map (this file) |
| [DOCKER.md](DOCKER.md) | Quickstart | 1-command GHCR CUDA container (`sm_80..120`) and Compose setup |
| [models/README.md](models/README.md) | Recipes | Per-model launch guides (`16 / 24 / 32 / 128 GB`) and `.ini` configs |
| [BENCHMARKS.md](BENCHMARKS.md) | Benchmarks | Full 9-model, 4-GPU, 11-GPU atlas, `vLLM` comparison, and parity proofs |
| [HARDWARE_MATRIX.md](HARDWARE_MATRIX.md) | Benchmarks | Verified measured silicon roofline matrix (`profiles/*.json`) + 1-click community submission |
| [../STRIX_HALO_AUDIT_REPORT.md](../STRIX_HALO_AUDIT_REPORT.md) | Benchmark / Audit | AMD Strix Halo (`gfx1151`, 128 GiB UMA) Layer-0 telemetry, Vulkan vs ROCm, and Phase 0-7B verified benchmarks |
| [PYTHON_API.md](PYTHON_API.md) | Reference | Verified signatures, invariants, and runnable examples for all `96` lazy `rooflab` exports |
| [CLI_REFERENCE.md](CLI_REFERENCE.md) | Reference | Complete CLI command and flag reference |
| [decisions/README.md](decisions/README.md) | Architecture | Index of `ADR-001` through `ADR-008` and ADR lifecycle rules |
| [HOW_IT_WORKS.md](HOW_IT_WORKS.md) | Guide | 2-minute explanation of the `rooflab` physics and gating pipeline |
| [LAYER_MODEL.md](LAYER_MODEL.md) | Architecture | 6-Stage Physical System Stack (`Stage 1/6 -> Stage 6/6`) and X-Ray telemetry |
| [BUNDLES_E_F_AND_ATLAS_V3.md](BUNDLES_E_F_AND_ATLAS_V3.md) | Engineering | `rooflab v0.5.0` CUDA patchset, 11-GPU Atlas, 7-GPU Ozaki-II, 7/7 `564`-prompt proofs |
| [ROLLBACK_AND_RELEASE_RUNBOOK.md](ROLLBACK_AND_RELEASE_RUNBOOK.md) | Operations | `ORION_DISABLE_*` (`00..20`) C++ runtime kill-switch table, error budget gates, `< 5 min` revert, 6-step post-launch check |
| [RTX3090_PRESETS.md](RTX3090_PRESETS.md) | Playbook | Verified RTX 3090 `llama-server` launch commands and kill-switches |
| [HARDWARE_GUIDES.md](HARDWARE_GUIDES.md) | Playbook | Multi-hardware guides (Strix Halo, RTX 3090, Apple Silicon, 4-8 GiB laptops) |
| [HARDWARE_TUNING_METHODOLOGY.md](HARDWARE_TUNING_METHODOLOGY.md) | Methodology | Low-level Linux/NVML/MSR/PMU tuning and measurement procedures |
| [CPU_AND_LAUNCH_GUIDE.md](CPU_AND_LAUNCH_GUIDE.md) | Playbook | AVX2/Zen CPU kernels (`02_cpu_avx2_kernels.patch`) and launch readiness |
| [OCR_PIPELINE.md](OCR_PIPELINE.md) | Playbook | Multimodal/OCR serving optimization and `0.0%` CER parity gating |
| [DRAFTERS.md](DRAFTERS.md) | Research | Lossless speculative drafters, OOD gates, and training kits |
| [ThinkPad P52 Case Study](THINKPAD_P52_CASE_STUDY.md) | Case Study | 2018 4 GiB ThinkPad P52 + Slice `M6..M9` full evidence |
| [MODEL_PROBLEMS_AND_IMPROVEMENTS.md](MODEL_PROBLEMS_AND_IMPROVEMENTS.md) | Analysis | Per-model bottleneck diagnostics across 6 production models |
| [STAGE2A_FALSIFICATION_REPORT.md](STAGE2A_FALSIFICATION_REPORT.md) | Research | 3-GPU empirical falsification across `1.19M` MoE tokens |
| [SYSTEM_MODEL_V3.md](SYSTEM_MODEL_V3.md) | Specification | First-principles v3.0 system performance model |
| [SYSTEM_MODEL_V3_2.md](SYSTEM_MODEL_V3_2.md) | Specification | v3.2 instruction roofline and coupled latency extensions |
| [UPSTREAM_PR_PROPOSALS.md](UPSTREAM_PR_PROPOSALS.md) | Engineering | Clean-room upstream `llama.cpp` PR specifications |
| [PAPER_RESEARCH_2026_EN.md](PAPER_RESEARCH_2026_EN.md) | Literature | 2024-2026 local LLM inference literature review |
