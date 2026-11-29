# Changelog

All notable changes to **rooflab** *(formerly `orion-opt-lab`)* are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.4.1] - 2026-11-29

### Added
- **Universal Multimodal & OCR Benchmark (`rooflab ocr-bench`):** Pure-stdlib async `PrefetchPageQueue` feeder, conservative whitespace margin trimming + `28px`/`32px` patch alignment, live repeat-loop guard, `0.0%` CER/WER/Exact/Table/LaTeX parity gate, 6-state bottleneck classifier (`CPU_PREFETCH_STARVED`, `VISION_ENCODER_BOUND`, `MEMORY_BW_BOUND`, etc.), zero-GPU `--demo` mode, and [docs/OCR_PIPELINE.md](docs/OCR_PIPELINE.md).
- **Chandra-OCR-2 v2 Training Kits (`kits/training/`):**
  - [kits/training/train_chandra2_mmflash_v2.py](kits/training/train_chandra2_mmflash_v2.py): Dual block-size (`B in {8, 16}`) curriculum warm-starting from `Scientist42/chandra-ocr-2-mmflash-dpace` with visual-dependence KL weighting (`KL(p_vis || p_blind)`), frozen v1 KL anchor, and dual-block OOD gating.
  - [kits/training/train_chandra2_mtp_dpace_v2.py](kits/training/train_chandra2_mtp_dpace_v2.py): Drop-in Stock Qwen3.5 MTP upgrade (`15` canonical `mtp.*` tensors, `0 B` extra VRAM) with Zero-Init Residual LoRA, visual-dependence KL weighting, EAGLE-3 step weights, hidden-state feature alignment, and O(1)-VRAM `_TiledWeightedKLAnchorFn`.
- **Open-Source Community & Packaging Polish:** Added [CHANGELOG.md](CHANGELOG.md), [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), GitHub YAML issue templates (`.github/ISSUE_TEMPLATE/`), PyPI `keywords`/`classifiers`/`[project.urls]` in [pyproject.toml](pyproject.toml), and first-screen CI/release badges plus `Stage 1..6` live demo preview in [README.md](README.md).

### Fixed
- **3-OS GitHub Actions CI Compatibility (`ubuntu-latest`, `macos-latest`, `windows-latest`):** Pure-ASCII TUI box/bar/sparkline fallback on Windows `cp1252` consoles in `rooflab live`, headless no-GPU CI tolerance in `rooflab doctor` / CI smoke gates, unified `0.4.1` version reporting, and `ROOFLAB OCR BENCH` branding consistency.

---

## [0.4.0] - 2026-11-29

### Added
- **Collision-Free 6-Stage Physical System Stack (`Stage 1/6 -> Stage 6/6`):** Implemented `orion_opt_lab/layer_model.py`, `rooflab explain`, `rooflab xray` (standalone dark HTML+SVG export), and [docs/LAYER_MODEL.md](docs/LAYER_MODEL.md) with `MB/tok` bus traffic breakdown, Ideal-vs-Real kernel tax, `kv_crossover_ctx` phase transition solver, and live `ORION_LAYER_PROFILE=1` CUDA-event residual attribution.
- **Realtime Physical Limits Monitor (`rooflab live` / `--web`):** Zero-dependency 72-column ANSI TUI and single-file `127.0.0.1` SSE web dashboard reading unprivileged Linux `ctypes` `perf_event_open(2)` (`uncore_imc`), Intel `RAPL` W/J, `NVML` VRAM/PCIe/throttling, and `VmSwap` alarms (`--demo` works offline with zero GPUs).
- **Lossless Speculative Drafter Catalog & Training Kits:** Added [docs/DRAFTERS.md](docs/DRAFTERS.md) (`Scientist42/chandra-ocr-2-mmflash-dpace` `E[tau]=5.0041`, `Scientist42/gemma-4-26B-A4B-it-mtp-dpace-Q4_0-GGUF` `E[tau]=2.8455`), sanitized training scripts in [kits/training/](kits/training/), and Post-Wave-6B 6-model gap analysis figure (`fig9_orion_6model_gap_analysis`).
- **Wave 6 / Slice M6..M8 & Ledger `#87..#91`:** Added Slices `M6`, `M6b`, `M7 v2`, and `M8` to standalone `patches/01..06`, bringing the SHA-256 hash-chained ledger in [ledger/LEDGER.md](ledger/LEDGER.md) to **`92` entries (`#0..#91`, head `ab38987970`)**.

---

## [0.3.0] - 2026-11-28

### Added
- **Security, SSRF & Ledger Hardening:**
  - Private/loopback/link-local IP blocking (including IPv4-mapped IPv6), redirect caps (`MAX_REMOTE_REDIRECTS = 5`), and shard/size limits on `rooflab fit --hf`.
  - Cleartext non-loopback `api_key` transmission refusal and HTTP header control-character guards in `api_bench.py`.
  - Bounded GGUF v2/v3 header/array parsing caps (`MAX_KV_COUNT`, `MAX_TENSOR_COUNT`, `MAX_ARRAY_DEPTH`) in `wsp_inspect.py` and `model_fit.py`.
  - Symlink-safe atomic file writes (`_atomic_write_text`), strict `allow_nan=False` JSON outputs, and MemoryWatch `VOID` swap safety vetoes (`tests/test_security_and_ledger_gates.py`).
- **System Model `v3.4` & Cross-GPU Statistical Hardening:** Added `sm_86` RTX 3090 architecture registration, instruction-level roofline (`instruction_roofline.py`), NVML C-API probes, CUSUM drift detection, Lan-DeMets O'Brien-Fleming sequential alpha spending, Newey-West HAC SE adjustment, and Ljung-Box autocorrelation checks (`tests/test_p0_v34_hardening.py`).
- **RTX 3090 Speculative Benchmark Kit:** Added [kits/chandra2_rtx3090/](kits/chandra2_rtx3090/) for reproducible `Chandra-OCR-2` `MMFlash` vs. native `MTP` benchmarking under `vLLM` and `SGLang`.

---

## [0.2.0] - 2026-11-27

### Added
- **Brand & Zero-Dependency CLI (`rooflab`):** Introduced the `rooflab` namespace alongside the backwards-compatible `orion-opt-lab` alias.
- **Cross-Hardware Optimization & Multi-Engine Layer:** Added `rooflab fit` (with remote `hf://` GGUF/`safetensors`/MLA/VLM sizing), `rooflab doctor`, `rooflab probe` (`--list-engines` + Tier-B engine-native bandwidth/quant probe), `rooflab autopilot` across `llamacpp`, `vLLM`, `SGLang`, `Ollama`, `MLX`, and `openai-http`, `rooflab bench-api` (`--cache-mode cold|warm`), `rooflab compare`, and pure-SVG `rooflab card` (`880x440`).
- **Cross-Hardware Playbooks & Case Study Documentation:** Published [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md), [docs/HARDWARE_GUIDES.md](docs/HARDWARE_GUIDES.md), [docs/CLI_REFERENCE.md](docs/CLI_REFERENCE.md), and [docs/ORION_P52_CASE_STUDY.md](docs/ORION_P52_CASE_STUDY.md), plus [configs/rtx-3090/](configs/rtx-3090/) and [configs/strix-halo-128g/](configs/strix-halo-128g/).

---

## [0.1.0] - 2026-11-25

### Added
- Initial public release of `orion-opt-lab`: Workstation Orion ThinkPad P52 (`sm_61` 4 GiB) bare-metal optimization framework, `v3.0..v3.3` physical performance models, `fig0..fig4` `300 DPI` Rougier publication figures, standalone `llama.cpp` patch buckets, and SHA-256 hash-chained experiment ledger (`#0..#71`).
