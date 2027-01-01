# Changelog

All notable changes to **rooflab** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

---

## [0.7.1] - 2027-01-01

### Added
- **Standardized Measurement Bundle Schema & CLI (`rooflab/bundle.py`, `rooflab/bundle_cli.py`, `schema/rooflab_bundle_v1.schema.json`, `docs/BUNDLE_SCHEMA.md`):**
  - Added the zero-dependency `rooflab_bundle_v1` three-layer JSON schema (formal Draft 2020-12 JSON Schema, privacy-scrubbed provenance, typed `invariant`/`board_dependent`/`diagnostic` metrics, explicit positive/negative controls, and SHA-256 `raw_ref` bindings).
  - Added `rooflab bundle collect|pack|validate|compare` with `--with-tier-b`, `--by-metric`, native extractors (`bench-api`, `step-audit`, `shootout`, `drafter-audit`, `parity-gate`, Tier-B `silicon_profile_v4`), `atlas_bundle_v1` cross-repo compatibility, checked-in reference bundles (`bundles/rtx3090_gemma4_26b_v070.json`, `bundles/strix_halo_gfx1151_v070.json`), and automatic `Hardware Matrix` integration (`rooflab/submit.py`).
- **Self-Hosted README Badges (`assets/badges/*.svg`):**
  - Replaced external dynamic badge fetches with crisp self-hosted SVGs (`pypi.svg`, `release.svg`, `license.svg`) to eliminate GitHub Camo rendering breakage.

### Fixed
- **macOS Native OpenMP/pthread Barrier Probe Resilience (`rooflab/hw_probe_v2.py`):**
  - Raised default native barrier probe timeouts (`compile_timeout_s = 120.0`, `run_timeout_s = 60.0`) and isolated `-fopenmp -pthread` vs `-pthread` compilation attempts so slow cold Apple Clang invocations clean up temporary artifacts and fall back to native `atomic_spin_barrier` instead of dropping to `python_threading_barrier`.
- **Boundary Validation & CI Hardening (`rooflab/doe_tuner.py`, `rooflab/stats_gate.py`, `tests/test_fit_and_api_bench.py`, `.github/workflows/macos-ci.yml`):**
  - Hardened Plackett-Burman design schema validation (`TypeError` on non-dict inputs, balanced `+1/-1` columns) and finite `alpha in (0, 1)` bounds across `spec-decompose` and `non-inferiority`.
  - Stabilized three mock SSE timing budgets on virtualized `macos-15-intel` runners without weakening assertions, and cleaned minor internal audit wording across scripts and tests.

---

## [0.7.0] - 2026-12-27

### Added
- **Measurement Rigor v2 Statistical & Experimental-Design Suite (`rooflab/gate_policy.py`, `rooflab/stats_gate.py`, `rooflab/doe_tuner.py`, `rooflab/cli.py`, `docs/MEASUREMENT_RIGOR_V2.md`):**
  - `RELEASE_GATE_POLICY` and `rooflab stats ab --release-policy`: requires a calibrated `--noise-floor` from `rooflab stats aa`, returning `NEEDS_AA_CALIBRATION` (exit code `2`) instead of `STAT_WIN` when absent.
  - `rooflab stats spec-decompose` (`decompose_spec_throughput`, `validate_spec_decomposition`): separates low-variance hardware step time (`t_step_ms`) from high-variance prompt acceptance (`tau`) with per-domain 95% CIs and `--measured-tps --strict` validation.
  - `rooflab stats non-inferiority` (`paired_non_inferiority_test`): paired question-level non-inferiority test (Miller 2024 discordant-pair SE, 95% CI vs pre-specified `-margin_pp`, and required prompt count sizing) replacing unqualified `"0% quality loss"` claims.
  - `summarize_decode_energy_window`: isolates decode-only `J/token` after dropping warmup runs, annotates `+/-5%` NVML absolute calibration bounds (Yang et al. 2023), and suppresses sub-`1%` energy deltas.
  - `rooflab doe pb` (`generate_plackett_burman_design`, `analyze_plackett_burman`): exact Paley Type I folded Plackett-Burman screening (`PB12/20/24/48`) for up to 47 binary patch switches in additive `us/token` with foldover even-order interaction RMS and `all-on / all-off` additivity cross-check (`--strict`).
- **4-Phase Quiet-Host RTX 3090 (`330 W`) v0.7 Release Gate Audit (`docs/V07_RELEASE_GATE_REPORT_RTX3090.md`, `results/v07_release_gate_gemma4_26b_rtx3090_330w.json`):**
  - Audited `Gemma-4-26B-A4B` (`Q4_K_XL`, `Q8_0` KV, `VmSwap = 0 KB`) against unmodified upstream `llama.cpp b12631` (`e300919cc`): fixed-text full-sequence KLD (`0.0814` inside Stock-vs-Stock `-ub 256` noise floor `0.0804`), Kalibera-Jones `3x3x3` AA floor (`0.582%`, `process_start = 53.73%`), same-session three-arm `N=6 AB/BA` (`Plain 163.03 -> 323.10 t/s` `1.982x`; `MTP vs Best-Stock 206.28 -> 435.08 t/s` `2.109x`, `-58.1%` decode `J/tok`), 48-prompt 4-domain spec decomposition (`< 3.0%` rel err), and confirmatory `N = 400` paired non-inferiority audit (`4/4 PASS` at `1.0 pp` margin; `Patched-ON MTP vs Stock-MTP` `+0.25 pp [-0.60, +1.10]` pp, `76.75%` exact text vs `74.25%` Stock-vs-Stock `-ub 16`).

### Fixed
- **Power-Cap & Physically Bounded Clock Covariate Adjustment (`rooflab/live_monitor.py`):**
  - Distinguished intentional balanced `SW_POWER_CAP` (gated by `>= 15 pp` per-arm residency imbalance) from hard thermal/HW throttling (`SW_THERMAL`, `HW_THERMAL`, `HW_SLOWDOWN`, `HW_POWER_BRAKE`).
  - Clamped SM clock covariate elasticity to physical log-bounds `e in [0, 1]` and separated conservative utilization-driven power-cap boost sag (where a faster arm wins despite lower SM clocks) from clock-inflated confounds.
- **Idle P8 PCIe ASPM Power-Save False Warning (`rooflab/doctor.py`):**
  - Reports `PASS (idle P8 ASPM power-save)` for full-width `x16` PCIe Gen1 downclocking in idle P-states (`>= P5`) while preserving `WARN` on active-load Gen1 clamps and real `x4` lane-width downtraining.
- **Hybrid AMD APU + NVIDIA dGPU & Cross-OS Probe Fixes (`rooflab/roofline_probe.py`, `rooflab/stats_gate.py`):**
  - Skipped Linux `/sys/class/drm` probing when `detect_host_hardware` runs in Windows mode so Linux AMD sysfs never overrides Windows WDDM adapter detection.
  - Preserved AMD APU `gpu_metrics` socket/throttle telemetry in `sample_telemetry()` on hybrid AMD APU + NVIDIA dGPU hosts without overwriting primary NVIDIA `gpu_*` fields.

---

## [0.6.6] - 2026-12-27

### Added
- **Cross-Engine Fair Referee (`rooflab shootout`, zero-NumPy stdlib):** Counterbalanced `AB/BA` multi-context benchmark (`--arm name=url`, `--contexts 1024,16384,65536`, `--pairs 6`) across any OpenAI-compatible servers (`llama-server`, `ninfer-all`, `Strata`, `Gufo`, `vLLM`, `SGLang`, `Ollama`) recording `tok/s`, paired `p_perm`, `TTFT p50`, `J/tok`, `Peak VRAM`, `VmSwap`, and greedy output parity (`EXACT` / `CER`), disqualifying lossy or swapping arms and writing JSON receipt + Markdown table + zero-dependency SVG chart.
- **Pre-Upload GGUF Drafter Gate (`rooflab drafter-audit`, zero-NumPy stdlib, `0 MiB` VRAM):** Validates `draft.context_length >= target.context_length` (plus optional HF `config.json`), standalone vs sidecar `d2t` row alignment (`65536` vs `65024 + 512`), tokenizer/vocab parity, SHA-256, and README release hygiene before Hugging Face uploads.
- **Silent FlashAttention Fallback & AMD UMA Sysctl Diagnostics (`rooflab doctor --check-cmd`):** Screens `llama-server`/`llama-bench` commands for missing `-fa on` with quantized KV, mixed `-ctk != -ctv`, sparse/QSA `q8_0` KV dense-fallback traps on ROCm/UMA, and buffered `-lm none` on large AMD UMA hosts; adds `-lm dio` Direct I/O recognition and Linux `amd_uma_vm_sysctl` (`vm.swappiness`, `vm.watermark_boost_factor`) freeze-prevention checks.

### Fixed
- **Pure-Python Release CI Hygiene (`.github/workflows/docker-cuda.yml`):** Gracefully skips the GHCR CUDA image build with a workflow notice when a GitHub Release tag carries no portable CUDA tarball asset.
- **Strix Halo (`gfx1151`) Layer-0 Probe & Architecture Artifacts:** Fixed 5 Layer-0 probe/diagram artifacts and re-measured live on `gfx1151`; updated `docs/DRAFTERS.md` and `README.md` with verified `Gemma-4-26B bal65k`, `Qwen4-35B full256`, and `Chandra-OCR-2 v4` Hugging Face drafters.

## [0.6.5] - 2026-12-26

### Added
- **Zero-Dependency Windows Host Detection & Doctor Support (`rooflab/windows_host.py`, `tests/test_windows_host_and_doctor.py`):**
  - Added pure-stdlib Win32 host hardware probes using `ctypes.windll.kernel32` (`GlobalMemoryStatusEx` physical RAM & commit/pagefile headroom, `GetLogicalProcessorInformationEx` physical core count, `IsProcessorFeaturePresent` AVX2/AVX512F/NEON/DOTPROD flags), `winreg` (`ProcessorNameString` CPU model and Display Adapter registry discovery for AMD/Intel/NVIDIA GPUs without `wmic.exe`), and read-only `powercfg /getactivescheme` GUID parsing across localized Windows installs.
  - Added Windows-native `rooflab doctor` and `tier_b_probe` checks and copy-paste guidance: `nvml.dll` restore commands (replacing Linux `libnvidia-ml.so.1` hints), Windows commit/pagefile overflow guidance (replacing `sudo swapoff -a`), Windows Power Plan checks, Windows AMD UMA Variable Graphics Memory / BIOS carve-out guidance (replacing Linux `GRUB_CMDLINE_LINUX` / sysfs hints), and POSIX-only `ulimit -c` suppression on Windows.
  - Added Windows WDDM unified pool accounting (`BIOS VRAM + 50% RAM`) and Intel Arc / integrated GPU profile handling in `_profile_from_detected_host` so `rooflab fit --profile auto` uses real Windows RAM and GPU memory instead of falling back to `32768 MiB` or misclassifying Intel GPUs.

### Fixed
- **Multi-GPU Primary Selection in `rooflab fit --profile auto` (`653d5e9`):**
  - Updated `_select_primary_gpu` in `rooflab/roofline_probe.py` to prefer the largest discrete VRAM GPU when `CUDA_VISIBLE_DEVICES` is unpinned (matching `rooflab/submit.py`), avoiding selecting secondary low-VRAM display cards on multi-GPU hosts.
- **Strix Halo Architecture Diagram Parity (`8c7537d`):**
  - Synced `assets/figures/fig_strix_halo_apu_architecture.{svg,png}` and `scripts/generate_strix_halo_architecture_diagram.py` with verified Phase 2-7B findings, exact cache working-set labels, BIOS `1.07` `8000` vs `8533 MT/s` clarification, and dynamic HIP pinned H2D/D2H bandwidth reads.

---

## [0.6.4] - 2026-12-25

### Added
- **Shareable Markdown Proof Cards (`rooflab card --md`, `rooflab/card_md.py`):**
  - Added pure-stdlib `render_markdown_card` and `write_markdown_card` (`rooflab card <report.json> --md [--command ...] [--image-url ...] [--out ...]`) producing copy-paste-ready GitHub, Hugging Face Model Card, and forum proof blocks with strict `VOID` delta suppression, pipe/URL sanitization, and deterministic SHA-256 fingerprints.
- **Privacy-Scrubbed 1-Click Hardware Submissions & Verified Hardware Matrix (`rooflab probe --submit-url`, `rooflab/submit.py`, `docs/HARDWARE_MATRIX.md`):**
  - Added `sanitize_probe_receipt`, `build_hardware_submission_url`, and `render_hardware_matrix_markdown` plus `rooflab probe --submit-url [--open-browser]` to generate prefilled GitHub Hardware Profile URLs with GPU UUIDs, hostnames, usernames, local paths, and private IPs automatically redacted.
  - Added generated [docs/HARDWARE_MATRIX.md](docs/HARDWARE_MATRIX.md) covering 13 measured GPUs/APUs from checked-in `profiles/*.json`.
- **PyPI Distribution & Quality Floor Guardrails (`.github/workflows/publish-pypi.yml`, `scripts/floor_guard.py`, `CONSTRAINTS.md`):**
  - Published `rooflab` on PyPI with zero third-party dependencies (`pip install rooflab`, `uvx rooflab doctor`), migrated `pyproject.toml` to PEP 639 (`license = "MIT"`, `license-files = ["LICENSE"]`), hardened `publish-pypi.yml` with tag-version checks and `dry_run` mode, and added diff-scoped `floor_guard.py` + `ruff` CI gates.
- **Physics Guards, Pure-Stdlib Step Audit/Render & Event Store (`35b1059`, `38fe1b2`):**
  - Merged Phase 1+2 consolidation adding unified gate policies (`rooflab/gate_policy.py`), pure-stdlib `step_render`/`step_audit`/`step_diff`, tamper-evident `event_store`, Weave routing-skew diagnostics, and two-sided permutation p-values in `evolve`.
- **`bench-api` & `compare` Benchmarking Upgrades (`f154d5c`, `87ad020`):**
  - Added `--prompts-file`, `--prompt-queue` full-list passes, mirrored concurrency schedules (e.g. `1,2,4,8,8,4,2,1`), `--cache-mode cold-frozen` + `--cold-salt`, per-request output SHA-256 parity (`--record-outputs`), and `> 300 t/s` burst-aware ITL detection.
- **Task-Grouped CLI Help & Complete 50-Command Sync (`94fab20`):**
  - Grouped `rooflab --help` into Core, Telemetry/Gates, and Kernel Dev/Research sections and synced all 50 commands/aliases in `docs/CLI_REFERENCE.md`.
- **Automated Version, Python API & CLI Documentation Drift Gates (`scripts/repo_integrity_check.py`, `docs/PYTHON_API.md`):**
  - Documented all lazy exports (plus `__version__`) in `docs/PYTHON_API.md`, aligned `docs/INDEX.md`, and extended `scripts/repo_integrity_check.py` (enforced in CI) with automated version-sync (`pyproject.toml` / `__init__.py` / `CITATION.cff` / `CHANGELOG.md`), `__all__` API-doc coverage, and CLI-reference coverage checks.

### Fixed
- **Live `fit` JSON Field Parity in Scorecards (`rooflab/card.py`, `rooflab/card_md.py`):**
  - Added fallbacks for `est_primary_mem_mib` and `pred_pp512_tps` emitted by `rooflab fit --json` so both SVG and Markdown scorecards render real VRAM and prefill metrics instead of `n/a`.
- **Default RTX 3090 Host Profile & 3-OS CI Stability (`7b701fc`, `a65485c`, `bcc0120`, `6a634aa`, `c8a4f7f`):**
  - Corrected default RTX 3090 host profile specs and provenance, hardened macOS VM timing tests, migrated macOS CI to `macos-latest` with path-scoped triggers, and restored full 3-OS Python 3.10+ stdlib `unittest` compatibility.

---

## [0.6.3] - 2026-12-10

### Added
- **1-Command Turnkey CUDA Docker Image (`docker/Dockerfile.cuda`, `docker/entrypoint.sh`, `docker/compose.yaml`, `.github/workflows/docker-cuda.yml`, `docs/DOCKER.md`):**
  - Packages the SHA-256-verified portable `0`-spill `llama.cpp` CUDA binary bundle (`sm_80..120`, bundled CUDA `12.8.93` runtime + cuBLAS, `$ORIGIN` RPATH) alongside the zero-dependency `rooflab` CLI and built-in `/etc/rooflab/configs` on minimal Ubuntu `24.04` (`1.11 GB` compressed).
  - Supports 1-command GGUF auto-launch (`docker run ... /models/model.gguf`), recipe/config serving, direct `llama-server`/`llama-bench`/`rooflab` execution, automatic `ORION_DISABLE_R2_SM86=1` guard on `sm_86`, and automated GHCR publishing (`ghcr.io/scientist42-lab/rooflab-llamacpp:cuda`).
- **Per-Model Recipes, `.ini` Configs & `rooflab cmd/run` Upgrades (`rooflab/data/model_recipes.json`, `configs/models/*.ini`, `docs/models/`):**
  - Added 18 verified recipes across `16 / 24 / 32 / 128 GB` memory tiers (`NVIDIA CUDA` + `AMD Strix Halo UMA`) and sober per-model guides for `Qwen4-35B-A3B`, `Gemma-4-26B-A4B`, `Qwen3.6-35B-A3B`, `Qwen3.8-27B`, `Inkling-2-Mini`, `LFM2.5-24B-A2B`, and `Chandra-OCR-2`.
  - Extended `rooflab cmd` and `rooflab run` with `--recipe`, `--list-recipes`, `--config`, `--section`, `--draft`, `--ple` (higher-precision `Q8_0`/`BF16` engram table override at `0` extra GPU VRAM), and automatic `--no-mmap` on AMD Strix Halo UMA.
- **`v0.7.0` Qwen4-35B Gate & PLE Precision Audit (`docs/QWEN4_V070_GATE.md`, `scripts/bench_qwen4_v070_gate.py`):**
  - Added pure-stdlib counterbalanced `N=6 AB/BA` Stock-vs-Candidate + `--ple` precision (`IQ4_NL` vs `Q8_0` vs `BF16`) benchmark gate script with NVML energy, `VmSwap == 0 kB`, and `majflt` tracking.
- **PyPI Packaging & Trusted Publishing (`.github/workflows/publish-pypi.yml`):**
  - Added automated GitHub Actions OIDC Trusted Publishing workflow (`python -m build`, `twine check --strict`, zero-dependency isolated wheel smoke test, `pypa/gh-action-pypi-publish`) so `pip install rooflab` installs cleanly on Python 3.10+ with zero third-party dependencies.
- **AMD Strix Halo (`gfx1151`) Zero-Sudo Silicon Telemetry & Phases 0-7B Audit (`rooflab/amd_gpu_metrics.py`, `rooflab/csrc/orion_hw_probe.cu`, `STRIX_HALO_AUDIT_REPORT.md`):**
  - Added native zero-sudo AMD SMU `gpu_metrics_v3_0` + 48-bit `amd_df` DRAM bandwidth telemetry, full HIP probe support, and audited 7 Vulkan/ROCm/spec patches + `Q4_0` Gemma draft across Phases 0-7B (`237.5 GB/s` DRAM Stream-NT, `3.04x` `32 MiB` MALL cliff, Qwen3.6 Cold `81.8 -> 104.4 t/s`, Gemma-4 LABD Edit `140.3 -> 196.2 t/s`).

### Fixed
- **Pure-Stdlib CI Parity (`tests/test_arc_upgrades.py`, `rooflab/falsification_ledger.py`):**
  - Converted `tests/test_arc_upgrades.py` from `pytest` to pure stdlib `unittest` and synced the 3 cross-hardware Arc/Orion falsification entries into `_BUILTIN_FALLBACK_ENTRIES` (`16/16` parity with `known_falsifications.json`).
- **Audit-3 `doctor`, `discover`, and `xray` Hardening (`tests/test_audit3_roof_and_doctor_fixes.py`):**
  - Idle NVIDIA P8 states return `UNKNOWN` / `PROBE_REQUIRED` instead of vacuous `PASS` or false `NO-GO`, multi-GPU discovery selects the target/highest-VRAM GPU, Field 82 unavailability distinguishes Ampere+/GDDR6X/HBM vs Pascal, `xray --model` preserves exact GGUF `lm_head` / `tied_embeddings` / `n_ssm_layers` / `loop_count`, and macOS CI timing tests are hardened against runner jitter.

---

## [0.6.2] - 2026-12-04

### Added
- **Turnkey Zero-Alloc GGUF Launch CLI (`rooflab cmd` & `rooflab run`, Pure Stdlib, Stock & Patched `llama.cpp` Compatible):**
  - Added [rooflab/turnkey.py](rooflab/turnkey.py) and wired `rooflab cmd <model.gguf>` and `rooflab run <model.gguf>` into [rooflab/cli.py](rooflab/cli.py) and [rooflab/__init__.py](rooflab/__init__.py) with `--ctx`, `--port`, `--host`, `--bin`, `--profile`, `--kv-dtype`, `--dry-run`, `--exec`, and `--json`.
  - Reads local GGUF v2/v3 headers in `< 0.1s` (`0 MiB` VRAM, pure stdlib `struct`), reuses `rooflab.roofline_probe` and `rooflab.model_fit` hardware detection, detects Lazy-PLE tensors (`per_layer_token_embd.weight` -> `--lazy-mode auto`) and inline 1L-MTP models (`blk.40.*` / `qwen4exp` / `nextn_predict_layers` -> `--spec-draft-n-max 1`), emits `ORION_DISABLE_R2_SM86=1` specifically on `sm_86`, warns on NVIDIA P2 memory clock clamp or VRAM overflow (partial offload / hybrid MoE `-ot`), and prints a 1-line rationale per flag.
  - `rooflab run` safely defaults to dry-run and verifies `--bin` existence before launching `subprocess` when `--exec` is passed.
  - Added zero-GPU, zero-`numpy` unit test coverage in [tests/test_turnkey_cmd_run.py](tests/test_turnkey_cmd_run.py) and updated [docs/CLI_REFERENCE.md](docs/CLI_REFERENCE.md).
- **Turnkey `README.md` Redesign & PyPI Packaging Audit (Same Verified `v0.6.0` 0-Spill Kernel Baseline):**
  - Redesigned [README.md](README.md) above the fold with the immediate RTX 3090 speedup chart, preserved NVML energy and official-vs-`empero-ai` model provenance disclosures, 30-second prebuilt Linux CUDA (`sm_80..120`) binary quickstart, 4-command build-from-source block, and Python CLI quickstart while organizing deep case studies and atlas prose into compact tables and collapsible `<details>` sections.
  - Completed PEP 621 PyPI metadata audit in [pyproject.toml](pyproject.toml) (`version = "0.6.2"`, `authors`, `classifiers`, zero core `dependencies`, offline wheel/sdist build verification) and aligned [rooflab/__init__.py](rooflab/__init__.py) and [CITATION.cff](CITATION.cff).

### Fixed
- **Exact Per-Layer KV Cache Layout in `rooflab fit` & `rooflab cmd`/`run` ([rooflab/model_fit.py](rooflab/model_fit.py), [tests/test_kv_layout_exact.py](tests/test_kv_layout_exact.py)):**
  - Parses per-layer `attention.head_count_kv` arrays, sliding-window head dimensions (`attention.key_length_swa` / `value_length_swa`), `attention.sliding_window_pattern`, `attention.shared_kv_layers`, and `llama.cpp`'s `embedding_length / head_count` head-dim fallback when `attention.key_length` is absent.
  - Eliminates multi-fold KV VRAM over-counting on hybrid SWA / shared-KV / shortconv GGUFs (`Gemma-4-26B-A4B` & `MedGemma-2-26B-A4B` 32K `q8_0`: `1,572.50 -> 446.25 MiB`, `LFM2.5-24B`: `680.00 -> 340.00 MiB`, `Gemma-4-E2B`: `219.41 -> 105.19 MiB`, `Gemma-4-E4B` & `MedGemma-2-E4B`: `513.19 -> 282.62 MiB`), accounts for shared-KV re-read bandwidth in `evaluate_model_fit`, and keeps standard Llama / Qwen estimates bit-identical.

---

## [0.6.1] - 2026-12-04

### Added
- **4-Command Copy-Paste `llama.cpp` CUDA Quickstart & Reproducible Patch/Build Tooling (No New Kernel Features Beyond `v0.6.0`):**
  - Added [patches/rooflab_v060_cumulative.patch](patches/rooflab_v060_cumulative.patch) (`149` files, `5,669,877` B) pinned to exact upstream `ggml-org/llama.cpp` base commit `e300919cc704ddde3a8a8346a8714f57eeeee71b` (`b12631`), verified clean under `git apply --check --whitespace=error` and `git apply -R --check` while preserving all `43` archival slice patches in `patches/` for per-slice auditing and surgical `git apply -R` bisection.
  - Added [scripts/apply_patches.sh](scripts/apply_patches.sh) supporting idempotent forward apply, `--check` dry-run verification, and `--reverse` (`-R`) clean rollback to stock `llama.cpp`.
  - Added [scripts/build_cuda.sh](scripts/build_cuda.sh) multi-architecture Ninja CUDA builder with `CUDA_ARCH` CLI/env support and automatic `nvidia-smi` compute-capability detection (`8.0->80`, `8.6->86`, `8.9->89`, `9.0->90`, `12.0->120`), optional `sccache`/`ccache` and `mold` detection via `command -v`, and `-DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DGGML_CUDA_GRAPHS=ON` (keeping [configs/rtx-3090/build_rtx3090.sh](configs/rtx-3090/build_rtx3090.sh) intact and compatible).
  - Added top-of-[README.md](README.md) **"Quickstart: Build the Patched `llama.cpp` CUDA Kernels"** 4-command guide and updated [patches/MANIFEST.md](patches/MANIFEST.md) with the exact 40-char upstream base SHA, cumulative patch SHA-256, and archival slice order.

---

## [0.6.0] - 2026-12-03

### Added
- **`rooflab v0.6.0` CUDA, Speculative Decoding & 1-Warp GPU Stochastic Sampler Stack (`patches/ 22..26` + `patches/build_d2t_sidecar.py`, `43` Total Landed Patches, `0` Spills Across 5 Arches `sm_80/86/89/90/120`):**
  - Exported all `8` counterbalanced-gated `v0.6.0` patches plus the standalone zero-dependency `patches/build_d2t_sidecar.py` builder (`--self-test` PASS), verified with **`0` register spills across `sm_80/86/89/90/120`**, `0` NaNs, `VmSwap = 0 kB`, and `test-spec-k-controller` + `test-spec-v2-tree` PASS ([patches/MANIFEST.md](patches/MANIFEST.md), [data/v060_final_rtx3090_cumulative_report.json](data/v060_final_rtx3090_cumulative_report.json)):
    - **Patch `22` (`22_qwen_gdn_sublayer_f16state.patch`):** Qwen3.x GDN sublayer fusion (`F32` default lossless `p=0.0312` `6/6` wins on `Qwen/Qwen3.8-27B +0.71%`, `Qwen/Qwen3.6-35B +0.85%`, `empero-ai/Qwen3.8-4B-Distill +0.82%`, `empero-ai/Qwen3.8-35B-A3B-Distill +1.09%`; `80/80` 5-arch `0` spills) plus opt-in `-cts f16` / `ORION_GDN_STATE_F16=1` (`27B +0.75%` `-72 MiB` VRAM, `35B` up to `291.0 t/s` `-30 MiB` VRAM).
    - **Patch `22b` (`22b_soa32_qwen_triple_and_grouped_verify.patch`):** `IQ4XS` register-only `PRMT` LUT + carry-free half-`IDP4A` `Q6K` + CUDA-Graph-safe parallel chunk-4 grouped `MUL_MAT_ID` verify (`65/65` 5-arch & `213/213` live `sm_86` `0` spills; `empero-ai/Qwen3.8-35B-A3B-Distill MTP K=6 +11.39%` `254.47 -> 283.46 t/s`, `MTP K=3` warm `393.11 -> 400.05 t/s`).
    - **Patch `23` (`23_inkling_loop_megakernel.patch`):** `Inkling-2-Mini 48L` coalesced `SoA` + loop super-fusion (`895/895` + `10/10` 5-arch `0` spills; `N=6 AB/BA p=0.0312` `Q8_0 d=0 +2.04%`, `d=2048 +3.83%`, `F16 d=0 138.76 t/s +2.07%`, cumulative `133.56 t/s` `2.223x` vs Stock, `0` NaNs).
    - **Patch `24` (`24_gemma4_e2b_e4b_persistent_mega.patch`):** `Gemma-4-E2B`/`E4B` persistent PLE megakernel + direct `Q8_1` `fattn-short-q8` (`1,010/1,010` 5-arch `0` spills, `18/18` bit-exact parity: `G4-E2B Q8_0 +4.78%` -> cum. `398.07 t/s`, `G4-E4B Q8_0 +2.96%` -> cum. `231.54 t/s`, `G4-26B +1.24%` -> cum. `279.26 t/s`).
    - **Patch `25a` (`25a_spec_labd_lookup_fusion.patch`):** Lossless LABD lookup+draft fusion + `DFlash2` `dp.result_tree` (`G4-26B MTP K=6` `366.32 -> 395.08 t/s +7.85%`, `p=0.0312`, `-9.61% J/tok`, `6/6` exact).
    - **Patch `25b` (`25b_mtp_draft_vocab_d2t.patch` + `patches/build_d2t_sidecar.py`):** 100% opt-in lossless runtime `d2t` draft-vocabulary `lm_head` sidecar (`6.06x` smaller draft head; `Qwen/Qwen3.8-27B MTP K=6` `93.20 -> 106.92 t/s +14.72%` cold / `113.55 -> 137.70 +21.27%` code edit; `empero-ai/Qwen3.8-35B-A3B-Distill MTP K=3` `275.00 -> 295.57 +7.48%` cold / `348.37 -> 372.73 +6.99%` warm; `6/6` exact).
    - **Patch `25c` (`25c_direct_q8_mq_fattn_verify.patch`):** Direct `Q8_0` KV multi-query FlashAttention verify (`40/40` 5-arch `0` spills, `6/6` bit-exact on `G4-26B` & `Qwen3.8-27B`, `+0.65%` short / `+0.24%` `12.7K` ctx on `Qwen3.8-27B MTP K=6`).
    - **Patch `26` (`26_gpu_stochastic_sampler_1warp.patch`):** 1-warp GPU-resident stochastic sampler (`temp`, `top_k`, `top_p`, `min_p`) eliminating full-vocab logit PCIe D2H on real chat (`40/40` 5-arch `0` spills; OpenAI `-bs` `T=0.7 top_p=0.9 top_k=0` `p=0.0312`: `G4-26B 102.38 -> 162.80 t/s` **`+59.01%` vs Stock**, `empero-ai/Qwen3.8-35B-A3B-Distill 111.43 -> 184.58 t/s` **`+65.65%` vs Stock**, `LFM2.5-24B +8.49%` vs v0.5, `6/6` greedy `T=0` exact).
  - **Honest Negative Proof (`REVERTED` Patch `21`):** `21_lfm25_400plus_megakernel.patch` passed 5-arch `0`-spill checks and `6/6` exact parity, yet regressed `-1.23%` end-to-end on `LFM2.5-24B Q8_0` KV (`391.04 -> 386.23 t/s`) and `+0.53%` noise (`4/6` steady-state slower) on `F16` KV inside the 38-layer CUDA Graph -> cleanly reverted via `git apply -R` and not shipped.
- **Full 15-Suite Counterbalanced `N=6 AB/BA` RTX 3090 `v0.6.0` Cumulative Matrix & 4-GPU Cross-Arch `rooflab fit` Calibration ([data/v060_final_rtx3090_cumulative_report.json](data/v060_final_rtx3090_cumulative_report.json)):**
  - **RTX 3090 Cumulative (`15/15` `p_perm <= 0.0312`, `15/15` `VmSwap = 0 kB`, `0` NaNs):** `9` Plain `B=1` models geometric mean **`1.5974x`** (`-38.24%` mean `J/tok`: `LFM2.5-24B 391.69` `1.425x`, `G4-E2B 398.07` `1.743x`, `empero-ai/Qwen3.8-35B 286.12` `1.886x`, `G4-26B 279.26` `1.761x`, `empero-ai/Qwen3.8-4B 239.04` `1.397x`, `G4-E4B 231.54` `1.531x`, `Qwen/Qwen3.6-35B 219.75` `1.542x`, `Inkling-48L 133.56` `2.223x`, `Qwen/Qwen3.8-27B 46.31` `1.120x` `88.2%` STREAM); `4` Speculative suites geometric mean **`1.8504x`** (`-46.54%` mean `J/tok`: `G4-26B MTP K=6 384.19` `2.546x` `-61.9% J/tok`, `Qwen/Qwen3.8-27B MTP K=6 d2t 100.50` `1.362x`, `empero-ai/Qwen3.8-35B MTP K=3 d2t 335.68` `2.082x` `-56.4% J/tok`, `Qwen/Qwen3.6-35B DFlash2 273.42` `1.625x`); all `13` schema benchmarks geometric mean **`1.6713x`** (`-40.80%` mean `J/tok`), plus `2` OpenAI `T=0.7` chat proofs (`+59.01%` / `+65.65%`).
  - **Live 4-GPU Cross-Architecture Telemetry & `rooflab fit` Calibration (`RTX 5090 sm_120`, `RTX 4090 sm_89`, `RTX 3090 sm_86`, `NVIDIA L4 sm_89`):** Aggregated **`22` live counterbalanced `AB/BA` runs** (`v0.6.0` on RTX 3090 + `v0.5.0` on Runpod/Colab; `22/22` `p_perm <= 0.03125`, `22/22` `VmSwap = 0 kB`, `0` spills across all 5 architectures `sm_80/86/89/90/120`, `J/tok` verified within `<= 3%` of `W / tok_s`, geo **`1.536x`**, mean **`-36.38% J/tok`**), cutting `rooflab fit` cross-arch prediction error from `21.10%` raw MAPE down to **`7.47%` per-arch calibrated MAPE** (`8.4%` pooled, `10.5%` LOGO-CV; `RTX 5090 5.7%`, `RTX 4090 5.7%`, `L4 3.4%`).

---

## [0.5.0] - 2026-12-02

### Added
- **11-GPU / 7-Generation Empirical Hardware Atlas, HBM Datacenter Atlas (`H200 SXM`), Blackwell Workstation Atlas (`RTX PRO 6000 WS`), & Consumer RTX Trilogy (`profiles/`, `data/`, `rooflab/model_fit.py`):**
  - Completed all **7 NVIDIA generations** (`sm_75` T4, `sm_80` A100 SXM4 `1,663.9 GB/s`, `sm_86` RTX 3090 `879.69..885.62 GB/s`, `sm_89` L4, `sm_90` H100 `2,952.7 GB/s`, `sm_103` B300 SXM6 288GB `5,664.2 GB/s` / `1,807.2 TF` BF16 / `3,468.9 TF` FP8, `sm_120` RTX PRO 6000 Server `193.6 MB` L2 cliff) in [profiles/layer_probe_atlas_v3.json](profiles/layer_probe_atlas_v3.json).
  - Ingested **`NVIDIA H200 SXM` (`sm_90`, `141 GiB` HBM3e)** via `rooflab cuda-bench atlas-ingest` into companion **HBM Datacenter Atlas** ([profiles/hbm_datacenter_atlas_v3.json](profiles/hbm_datacenter_atlas_v3.json): `A100 SXM4 -> H200 SXM -> B300 SXM6`) + sanitized [data/layer_probe_sm_90_h200_sxm.json](data/layer_probe_sm_90_h200_sxm.json) (`3,998.56 GB/s` `__ldcg`, `60.0 MiB` HW L2 / `53.483 MB` cliff @ `8,083.04 GB/s`, `0.8222 us/node`, `1.2419 us` barrier, `54.42 GB/s` PCIe, `12/12` `0` spills).
  - Ingested **11th GPU `NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`sm_120`, `188` SMs)** via `rooflab cuda-bench atlas-ingest` into companion **Blackwell Workstation Atlas** ([profiles/blackwell_workstation_atlas_v3.json](profiles/blackwell_workstation_atlas_v3.json): `RTX 3090 -> RTX 4090 -> RTX PRO 6000 WS`) + [data/layer_probe_sm_120_rtx_pro_6000_ws.json](data/layer_probe_sm_120_rtx_pro_6000_ws.json) (`1,610.11 GB/s` `__ldcg`, `2.8947 GHz` SM, `192.878 MB` L2 cliff @ `8,579.5 GB/s`, `0.594 us/node`, `0.855 us` barrier, `12/12` `0` spills).
  - Added companion **Consumer Flagship RTX Trilogy Atlas** ([profiles/rtx_trilogy_atlas_v3.json](profiles/rtx_trilogy_atlas_v3.json): `RTX 3090 -> RTX 4090 -> RTX 5090`) and built-in `rooflab fit --profile rtx4090|rtx5090` envelopes (`RTX 4090` `946.4 GB/s`, `95.8 MB` L2 cliff, `0.696 us` barrier; `RTX 5090` `1,671.2 GB/s`, `105.9 MB` L2 cliff, `0.630 us/node`, `243.0 TF` BF16 / `470.7 TF` FP8 / `1,380.9 TF` NVFP4).
- **7-GPU Ozaki-II FP64 Emulation Contrast (`data/ozaki_fp64_*.json`, [ADR-007](docs/decisions/ADR-007-ozaki-ii-fp64-emulation-scope.md)):**
  - Empirically mapped the compute-side crossover across 7 GPUs: native-FP64 datacenter `NO-GO` anchors **`H200 SXM sm_90` `0.0439x..0.1462x` (`NO-GO` vs `63.35 TF` native FP64)** and `A100 sm_80` `0.3004x` (`NO-GO` vs `18.3 TF` native FP64) vs reduced-FP64 `GO` winners **`RTX PRO 6000 WS sm_120` `3.7432x` (`7.04 TF` @ `4096^3 R=14`, `1.698e-16`)**, `B300 sm_103` `4.1837x` (`1.195e-16`), `RTX 4090 sm_89` `5.7159x` (`6.99 TF`), `RTX 5090 sm_120` `6.4232x` (`11.29 TF`), and `RTX PRO 6000 Server sm_120` `6.7618x` (`10.21 TF`), with autoregressive LLM decode enforced `NO-GO (HARD_PHYSICS)` across all 7 GPUs.
- **`rooflab v0.5.0` CUDA Patchset (`13..20`), Prior Frozen `00..12` 9-Model Native Audit, & Colab L4 `Gemma-4-26B` `564`-Prompt Proof (`patches/`, `data/`):**
  - **Prior Frozen (`00..12`) 9-Model Native `rooflab` Audit ([data/rooflab_wave4_frozen_9model_audit.json](data/rooflab_wave4_frozen_9model_audit.json)):** Audited all 9 local RTX 3090 models end-to-end (`STREAM = 885.62 GB/s`, `calibration MAPE = 21.23%`, `VmSwap = 0`) + Patch `12` live RTX 3090 landing ([data/wave4e_12_live_sanity.json](data/wave4e_12_live_sanity.json): `4,379/4,379` targeted ops PASS, `E2B F16 329.49 -> 352.79 +7.07%` / `Q8_0 350.33`, `E4B F16 201.98 -> 216.34 +7.11%` / `Q8_0 200.84 -> 213.17 +6.14%`).
  - **Patch 13 (`wave5_13_spec_zero_d2h_dflash_tree.patch`, [data/wave5_13_live_sanity.json](data/wave5_13_live_sanity.json)):** Flips `conf_dynk = false` by default (opt-in MoE-only + `{0,2,4,6}` K-bucketing) and adds `orion_tree_canonicalize_bfs()` eliminating `DFlash+Tree8/12` `HTTP 500 -> 0` (`3/3` greedy exact, `T=0.6 394.97/399.69 t/s`; official `Qwen/Qwen3.8-27B` Stock-MTP default `109.0 t/s` `2.36x` vs Plain `46.2`, `3/3` exact, `VmSwap = 0`).
  - **Patch 14 (`wave5_14_qwen38_4b_soa32.patch`, [data/wave5_14_live_sanity.json](data/wave5_14_live_sanity.json)):** Scoped `SoA-32 Q4_K/Q6_K` + fused `ffn_gate+up+SwiGLU` `side_q8` + 4-way GDN + 3-way QKV for `empero-ai/Qwen3.8-4B-Distill` (`Q4_K_M`, community distill into `Qwen3.5-4B`): `393 -> 232` ops (`-41.0%`), `tg128 F16 211.32 -> 247.98 t/s` (`+17.35%`) / `Q8_0 211.37 -> 245.66` (`+16.22%`), `696/696` 4-arch `0` spills (`pp7/pp12` `s_blks==2` resolved in `15b`).
  - **Patch 15 (`wave5_15_cpasync_lop3_verify_soa32.patch`, [data/wave5_15_live_sanity.json](data/wave5_15_live_sanity.json)):** `cp.async.cg.shared.global.L2::128B` double-buffered DMA + `lop3.b32` 1-cycle unpack + INT8 MMA (`B=4..7`) / DP4A (`B=8..12`) directly on `SoA-32` (`0` extra repack, `0` spills across 4 arches, `MUL_MAT 2,819/2,819` PASS): official `Qwen/Qwen3.8-27B` `pp7/pp8/pp12 +14.46%/+20.11%/+13.14%` (live `MTP K=6 69.08 -> 71.34 t/s` `3/3` exact) and `empero-ai/Qwen3.8-35B-A3B-Distill` `pp8 +8.42%` / `pp12 +6.56%` (`3/3` exact, `0` `B=1` reg).
  - **`rooflab v0.5.0` Checkpoint (`00..20`, Ongoing Optimization) Landed Patches (`15b, 16, 17, 18, 19b, 20`), 5-Arch `3,885/3,885` `0`-Spill Audit, Track B RTX 3090 9-Model Audit & 300-DPI Tables (`patches/`, `data/`, `assets/figures/`):**
    - Landed all `6` follow-up patches (`wave5_15b_soa32_verify_sblks2`, `wave5_16_g4_26b_sm120_fix`, `wave5_17_inkling_w5_superfusion`, `wave5_18_qwen_router_qkv_fusion`, `wave5_19b_cpasync_lop3_soa128_q40_verify`, `wave5_20_lfm25_q8_e2b_e4b_occupancy`; `35` total patches in [patches/MANIFEST.md](patches/MANIFEST.md)) plus honest `REVERTED` disclosure of Patch `19A` ([data/wave5_19a_live_sanity.json](data/wave5_19a_live_sanity.json)).
    - Verified **`3,885/3,885` custom kernels `0` spills across all 5 NVIDIA arches (`sm_80/86/89/90/120`, `17` TUs x `5` arches = `85/85`, `0` compile errors, `155` `ORION_DISABLE_*` switches, `VmSwap = 0`)** in [data/wave5_5arch_0spill_audit.json](data/wave5_5arch_0spill_audit.json) and `884/884` `sm_86` `0` spills + `4,053/4,053` targeted ops PASS in [data/wave5_atomic4_live_sanity.json](data/wave5_atomic4_live_sanity.json).
    - Ingested `rooflab v0.5.0` (`00..20`, ongoing optimization; `54.5%..88.2%` STREAM leaving `12%..45%` measured physical headroom) Track B RTX 3090 Audit ([data/rooflab_wave5_final_9model_audit.json](data/rooflab_wave5_final_9model_audit.json), `STREAM = 885.62 GB/s`), Context Ladder ([data/w5_context_ladder.json](data/w5_context_ladder.json)), Live `c=1..8` Concurrency ([data/w5_live_concurrency.json](data/w5_live_concurrency.json)), 9-Arm Speculative Showdown ([data/w5_final_spec_showdown.json](data/w5_final_spec_showdown.json)), `spec_round_anatomy` ([data/qwen38_35b_spec_round_anatomy.json](data/qwen38_35b_spec_round_anatomy.json): `72.58%` verify / `27.21%` draft / `0.19%` host+D2H / `0.02%` rollback), and BOTH calm matte Nord 3-stripe 100%-English 300-DPI tables ([assets/figures/rtx3090_model_comparison_table.png](assets/figures/rtx3090_model_comparison_table.png), [assets/figures/rtx3090_vs_stock_baseline_table.png](assets/figures/rtx3090_vs_stock_baseline_table.png)):
      - `LFM2.5-24B-A2B`: **`397.52 F16 / 396.04 Q8_0 t/s`** (`104` ops, `65.6%` STREAM); `Gemma-4-E2B`: **`380.78 Q8_0 / 370.58 F16 t/s`** (`pp512 17,832`); `empero-ai/Qwen3.8-35B-A3B-Distill`: **`283.95 Q8_0 t/s`** (`+78.9%` vs Stock, `128K 82.00`, `c=8 386.24`); `Gemma-4-26B-A4B`: **`277.71 F16 / 277.24 Q8_0 t/s`** (`MTP K=6 394.63 cold / 450.20 hot`, `c=8 630.83 agg t/s`, `128K 120.37 t/s`, `pp2048 5,769`); `empero-ai/Qwen3.8-4B-Distill`: **`248.21 F16 / 241.60 Q8_0 t/s`**; `Gemma-4-E4B`: **`228.17 F16 / 226.24 Q8_0 t/s`**; `Qwen/Qwen3.6-35B-A3B`: **`216.70 Q8_0 t/s`** (`+46.9%` vs Stock); `Inkling-2-Mini-48L`: **`136.25 F16 / 134.09 Q8_0 t/s`**; `Qwen/Qwen3.8-27B`: **`46.38 Q8_0 t/s`** (`88.2%` STREAM, `MTP K=6 107.45 cold`).
    - Added [docs/ROLLBACK_AND_RELEASE_RUNBOOK.md](docs/ROLLBACK_AND_RELEASE_RUNBOOK.md) (`00..20` C++ kill-switches, `< 60 s` stock rollback, error budget release gates, `< 5 min` `git apply -R`, 6-step post-launch runbook) and landed all `18` pre-launch shipping-audit P0/P1 fixes (`report --profile auto`, `discover` real `models`/`host.gpus`/kB `VmSwap`, wheel packaging via `rooflab/data/*.json` + `MANIFEST.in`, 7-gen `ARCH_LIMITS`, UUID/path stripping, `_NoRedirectHandler` + Bearer guard, hardened `privacy_audit.py`, `bench-api` `void` + `stats ab` `VOID_CONFOUND` + `--strict` exit `2` + top-level CLI error handler, zero-`numpy` `moe_cache_benchmark.py` & `431/431` stdlib-verified tests).
    - Completed `rooflab v0.5.0` (`00..20`) Track A Runpod `SECURE` RTX 4090 full QA ([data/wave5_full_tbo_21097.json](data/wave5_full_tbo_21097.json), [data/ncu_wave5_warp_stall_audit.json](data/ncu_wave5_warp_stall_audit.json), `VmSwap = 0 kB`): **`21,095/21,097` `test-backend-ops` PASS** across `156` unique ops + `test-spec-k-controller` & `test-spec-v2-tree` PASS; the ONLY 2 failures are `GATED_DELTA_NET K=5` (`n_seq_tokens=300,2048`) reproduced identically on Stock (`stock_crosscheck: 82/84`), proving **`0 / 21,097` patchset regressions** (`gate_pass_effective=true`). Host `NVreg_RestrictProfilingToAdminUsers=1` returned `ERR_NVGPUCTRPERM` for containerized `ncu`, automatically captured with full `sm_89` `rooflab cuda-bench sass-audit` fallback across all `17` custom TUs (`654` kernels audited, `0` spill ops across all custom megakernels).
  - **Colab L4 `Gemma-4-26B-A4B` `564`-Prompt Parity ([data/gemma4_26b_564_parity_h100.json](data/gemma4_26b_564_parity_h100.json)):** `NVIDIA L4 sm_89`, `F16` KV, `VmSwap = 0`: Stock `413/564 (73.23%)` vs `rooflab` **`419/564 (74.29%, +1.06pp)`**, `MMLU 198/200 (99.0%)` exact, `+20.5%` faster.
  - **3-Way `RTX 6000 Ada` Engine Comparison (`rooflab patchset` vs `Stock` vs `vLLM 0.34.0 FP8`, [data/engine_compare_orion_vs_vllm.json](data/engine_compare_orion_vs_vllm.json)):** `google/gemma-4-26B-A4B-it` (`c=1,2,4,8`, `VmSwap = 0`, `100 ms` NVML telemetry; transparent quant/template disclosure: `rooflab`/Stock `Q4_K_XL` `13.27 GiB` `4/4` bit-exact `CER=0.0` vs `vLLM` `FP8-dynamic` `26.67 GiB` direct-answer): `rooflab` (`00..15`) achieves `247.82` (`c=1`, `+62.4%` Stock, `1.83x` vLLM; `334.53` agg / `431.92` stream w/ `MTP K=6`), `307.08` (`c=2`, `1.44x`), `426.75` (`c=4`, `1.63x`), `627.82 agg t/s` (`c=8`, `0.3393 J/tok`, `+55.4%` Stock `403.91`, `1.32x` vLLM `475.59`), with honest disclosure where `vLLM` wins (`TTFT p50` at `c=1/2/8`, `c=1->8` scaling `3.51x`, and `vLLM FP8` beating `Stock Q4_K_XL` `+17.75%` at `c=8`).
  - **Independent Runpod `A40` QA ([data/a40_w5_master.json](data/a40_w5_master.json)), `7/7` Complete `564`-Prompt Parity Proofs ([data/qwen38_27b_564_parity.json](data/qwen38_27b_564_parity.json), [data/lfm25_24b_564_parity.json](data/lfm25_24b_564_parity.json), [data/inkling_48l_564_parity.json](data/inkling_48l_564_parity.json)), & `568`-Kernel `sm_86` SASS Anatomy ([data/w5_top_kernels_sass_anatomy.json](data/w5_top_kernels_sass_anatomy.json)):** A40 (`600.41 GB/s`, `0` spills `sm_80/86/89/90`) confirmed Patch `13` (`3/3` exact), Patch `14` (`empero-ai/Qwen3.8-4B-Distill` `N=4 AB/BA` `+11.25% F16 / +11.19% Q8_0`, full-vocab KLD `0.000581`/`0.000596`), and Patch `15` (`3,896/3,896` ops PASS, `empero-ai/Qwen3.8-35B-A3B-Distill` `pp6..8 +2.21%..+3.19%`, KLD `0.002912` `3.28x` below Stock floor). Closed all **`7/7` `564`-prompt parity proofs** (`VmSwap = 0`) with official `Qwen/Qwen3.8-27B` on `A40` (`Q8_0` KV, `0/0` NaNs: **`402/564` vs `402/564` `+0.00pp`, `98.94%` verdict match, `200/200` MMLU exact**, `-7.9%` wall), alongside `L40S` `LFM2.5-24B` (`117 -> 121/564` `+0.71pp`, `-26.9%` wall) and `Inkling-2-Mini 48L` (`170 -> 168/564` `-0.35pp`, `91.13%` verdict match, `-21.4%` wall; forensic audit confirmed `1/3` `nan_count` was a text-regex `\binf\b` false positive on `float('inf')`, live RTX 3090 `B=1`/`B=8` numeric gate = `0` NaNs). Ingested full `568`-kernel `sm_86` SASS anatomy across all 8 custom `.cu.o` families (`566/568` `0` spills, `2` real spills isolated).
- **Landed CUDA Patchset Increments `00..12` (`patches/`, [patches/MANIFEST.md](patches/MANIFEST.md)):**
  - Staged all `14` verified patches (`bundle_g_00..04`, `wave3_05_qwen38_35b_iq3m_gdn`, `bundle_h_06/06b`, `wave2_07_qkv_prep_fa_short_f16`, `wave4b_08_q8_fa_short_chandra_fix`, `wave4a_09_lfm25_g4_megakernel`, `wave4c_10_inkling_superfusion`, `wave4d_11_qwen_gdn_superfusion`, `wave4e_12_e2b_e4b_soa128`):
    - **Patches `06b` + `07` (`SoA-128` + `F16` Short FA):** Zero-unpack `SoA-128` `MMQ`/`mmq-few` + `<256>` `QKV_PREP` + short-ctx `F16` FA (`Gemma-4-26B F16 274.7 t/s`, `pp512 6,500..6,560`, `1,523/1,523` `0.00e+00` bit-exact).
    - **Patch `05` (`SoA-32` + `GDN_DIRECT`):** `SoA-32` (`IQ3_S`/`IQ4_XS`/`Q4_K`/`Q5_K`/`Q6_K`) GEMV+MMQ + `GDN_DIRECT` + Layer-38 `ggml_gallocr` lifetime fix (`Qwen3.8-35B 158.7 -> 250.40 t/s` `+57.8%`, `Qwen3.6-35B 192.83`, `Qwen3.8-27B 44.99` `92.4%` BW ceiling, full-vocab KLD below stock floor).
    - **Patch `08` (`Q8_0` FWHT FA + Chandra Fix):** 8-warp block FWHT `QKV_PREP_Q8` + `FA_SHORT_Q8` + `Chandra-OCR-2` multi-ubatch constant-topology fix (`Gemma-4-26B Q8_0 178.7 -> 273.98 t/s` `+53.3%`, `32K 192.67` `+67.4%`, `Chandra pp1024 7,927.55` `+17.8%`, `0/0` reallocs, `832/832` bit-exact).
    - **Patch `09` (`LFM2.5` + `Gemma-4` Megakernel):** `LFM2.5-24B` `SoA-128` + fused ShortConv/DenseFFN/QKV + 1-launch cooperative persistent MoE (`__ldcg`) + `Gemma-4-26B` lock-free `3*nsm` Wo K-split & Stage-1 V12 (`LFM2.5 F16 327.98 -> 396.67 t/s +20.94%` ABBA, live `398.21` / `d256 408.38` / `pp512 8,891.02`; `Q8_0 371.53 +14.20%`; `G4-26B Q8_0 275.72`; 4-arch `0` spills, `11,674/11,676` RTX 4090 ops `0` regressions).
    - **Patch `10` (`Inkling-2-Mini` 48L Super-Fusion):** `1,918 -> 604` GPU ops/tok (`-68.5%`, `F16 101.34 -> 127.26 t/s +25.58%`, `Q8_0 88.82 -> 123.35 +38.88%`, `11,674/11,676` RTX 4090 ops `0` regressions, 4-arch `0` spills, master switch `ORION_DISABLE_INKLING_W4C=1`).
    - **Patch `11` (`Qwen3.x` `GDN` Super-Fusion):** Merged `QKVZ+AB` + direct-`Q8` MoE + QKV IMRoPE + mixed `27B` FFN (`~950 -> ~334` ops/tok `-64.8%`; `Qwen3.8-35B` live **`278.67 t/s` `+75.6%` vs Stock**, `Qwen3.6-35B 216.10`, `Qwen3.8-27B 46.41` `88.7%` STREAM, `G4-26B 276.63` `0` regression, 4-arch `664/664` `0` spills, `11,174/11,176` RTX 4090 ops `0` regressions).
    - **Patch `12` (`Gemma-4-E2B`/`E4B` Modular PLE):** Zero-barrier modular PLE + 64-thr `k_soa128_up_gate_geglu_t8` (A40 `sm_86` `N=4 AB/BA`: `E2B +9.96%/+9.91%`, `E4B +9.17%/+9.17%`, full-vocab prefill KLD `0.000000`, decode KLD `0.001179`/`0.002166`, 4-arch `501/501` `0` spills, `MUL_MAT 2,819/2,819` PASS).
  - **Cross-Arch QA & `564`-Prompt Bit-Exact / Exact-Parity Proofs (Strict Build Provenance):**
    - **Base `e300919` (`applied_staged_patches=[]`) on Tesla T4 (`sm_75`) & offline `sm_89`:** [data/gemma4_e4b_564_quality_proof_t4.json](data/gemma4_e4b_564_quality_proof_t4.json) (**`564/564` 100.00% bit-exact**), [data/wave4_sm_75_ops_gate.json](data/wave4_sm_75_ops_gate.json), and [data/wave4_sm89_ptxas_audit.json](data/wave4_sm89_ptxas_audit.json).
    - **Mid-Stack (`05 + 08 + 10`) on Colab L4 (`sm_89`):** [data/qwen38_4b_564_parity_h100.json](data/qwen38_4b_564_parity_h100.json) (`Qwen3.8-4B-Q4_K_M`: Stock `378/564 67.02%` vs `rooflab` **`381/564 67.55% +0.53pp`**, `424/564 75.18%` exact, `MMLU 198/200`, `+9.5%..+9.9%` faster, `VmSwap = 0`).
    - **Full `00..11` Stack on RTX 4090 (`sm_89`):** [data/rtx4090_offload_qa_master.json](data/rtx4090_offload_qa_master.json), [data/patch_gate_09_wave4a_lfm25_g4_megakernel.json](data/patch_gate_09_wave4a_lfm25_g4_megakernel.json), [data/patch_gate_10_wave4c_inkling_superfusion.json](data/patch_gate_10_wave4c_inkling_superfusion.json), [data/patch_gate_11_wave4d_qwen_gdn_superfusion.json](data/patch_gate_11_wave4d_qwen_gdn_superfusion.json), [data/model_eval_qwen38_35b.json](data/model_eval_qwen38_35b.json) (`431 -> 434/564 +0.53pp`, KLD `3.1x-3.8x` below Stock floor), and [data/model_eval_gemma4_26b.json](data/model_eval_gemma4_26b.json) (`412 -> 416/564 +0.71pp`, `F16` KLD below Stock floor) -- `0` spills across all 4 arches (`sm_80/86/89/90`) and `0` patchset regressions!
  - **RTX 4090 (`sm_89`) Live 4-Model Cross-Gen Verification ([data/rtx4090_trilogy_bench.json](data/rtx4090_trilogy_bench.json)):** `21,095/21,097` full ops PASS, `0` custom spills (`9,887` entries), `20/21` `6/6 p=0.0156` STAT_WIN, `0` regressions (`G4-26B Q8_0 278.40 +48.03%`, `F16 281.29 +32.69%`, `G4-E4B Q8_0 203.36 +17.36%`, `Qwen3.8-35B 276.84 +29.11%` / `pp512 +96.28%`, `LFM2.5-24B Q8_0 339.56 +5.69%`).
  - **RTX 5090 (`sm_120`) Live 4-Model Cross-Gen Verification ([data/rtx5090_trilogy_bench.json](data/rtx5090_trilogy_bench.json)):** `11,872/11,874` `test-backend-ops` PASS, `Gemma-4-26B Q8_0 440.71 t/s` (`+46.66%`), `128K 216.62 t/s` (`+83.99%`), `Gemma-4-E4B Q8_0 326.00 t/s` (`+26.89%`), `Qwen3.8-35B 338.20 t/s` (`+19.96%`), with honest `sm_120` disclosures (`G4-26B pp512 -11.2%/-12.3%` and `7` minor `sm_120`-only spills, later resolved by Patch `16`).
- **Runpod Drafter Gates (`DFlash v4`, `MTP`, `DSpark`) & Live RTX 4090 4-Model Speculative Sweep (`data/`):**
  - Promoted `Gemma-4-26B` Broad-Science `DFlash v4` ([data/dflash_v4_train_summary.json](data/dflash_v4_train_summary.json)): **`10/10` unseen OOD domains strictly positive vs BOTH `v2` & `v1`** (`K=15 2.41 -> 3.38 +0.9700`, `600`-sample multi-anchor **`2.5417 -> 3.5850 +1.0433`**, `Tree-Top4 4.1967 -> 5.1767`, `step0_diff=0.0`), resolving `v3`'s `de_prose`/`json_agent` dips.
  - Promoted `Qwen3.8-35B-A3B` Broad-Science `1L-MTP` (`r=32`, `10/10` OOD PASS at `K=4`/`K=6`, `K=8 = 3.3005`) and `Qwen3.8-27B` `MTP v3` (`K=8 = 3.2717`).
  - Logged `3/3` honest `stock_retained` negative proofs: `Gemma-4-31B v3` (`K=12 5.2548 -> 5.0114`), `Inkling-2-Mini DSpark v1` (`tau 4.970 -> 4.765`), and **`LFM2.5-24B-A2B DSpark`** ([data/lfm25_dspark_report.json](data/lfm25_dspark_report.json): Stock `K=9 4.7267` beat trained `4.6471`, `-0.0796`, `1/10` domains up).
  - Ingested live **RTX 4090 4-Model Speculative Sweep** ([data/rtx4090_spec_sweep_winners.json](data/rtx4090_spec_sweep_winners.json), codified in [ADR-006](docs/decisions/ADR-006-lossless-speculative-decoding-and-dynk-policy.md)): `ORION_SPEC_CONF_DYNK=0` beats `conf_dynk=ON` across `3/3` models (`+11.1%..+75.5%`; `conf_dynk=ON` forces full-vocab `top_k_softmax` + D2H copy vs 4-byte GPU argmax); `mtp_w5_k6_nodynk` leads `G4-26B` (`428.8` cold / `653.5` hot / `520.0` `T=0.6`) ahead of tied `DFlash v3/v4` (`407.6`/`400.7`); runtime `--lora-draft` matmul tax (`-6..-21 t/s`) lets stock beat higher-acc LoRAs until statically merged; `5/5` `DFlash+Tree8/12` `HTTP 500` and `Inkling DSpark T=0.6 -3.6%` honestly disclosed.
- **Qwen Model Provenance & Upstream Lineage Disclosure (GGUF Header Verified):**
  - Explicitly documented upstream lineage across `README.md`, `docs/`, `patches/MANIFEST.md`, `CHANGELOG.md`, and local staging model cards: `Qwen3.8-27B-UD-Q4_K_XL` (`Qwen/Qwen3.8-27B`, `qwen35`, Unsloth) and `Qwen3.6-35B-A3B-UD-IQ4_XS` (`Qwen/Qwen3.6-35B-A3B`, `qwen35moe`, Unsloth) are official Alibaba Qwen releases, whereas **`Qwen3.8-35B-A3B-IQ3_M`** (`empero-ai/Qwen3.8-35B-A3B-Distill`, community SFT/distillation by `empero-ai` on `Qwen/Qwen3.6-35B-A3B`) and **`Qwen3.8-4B-Q4_K_M`** (`empero-ai/Qwen3.8-4B-Distill`, community full-parameter distillation into `Qwen3.5-4B` `qwen35`) are **community post-trained distillations, NOT official Alibaba Qwen releases**.
- **Trace-Bytes vs. Static-Fit Integrity Guard (`rooflab/bubble_trace.py`, `rooflab/discover.py`, `rooflab/cli.py`):**
  - Added `check_trace_bytes_integrity(trace_bytes_read, fit_active_bytes, min_ratio=0.95)` and wired it into `analyze_trace`, `compute_measured_ceiling_target`, `run_discover`, `rooflab bubble-trace` (`--fit-active-bytes` / `--fit-active-mib` / `--trace-bytes-read`), and `rooflab discover` (`--bubble-trace` / `--trace-bytes-read` / `--fit-active-bytes`): whenever `trace_bytes_read < 0.95 * fit_active_bytes`, emits `trace_bytes_underreport_warning = True` + `trace_to_fit_bytes_ratio` (automatically catching super-fusion profiler under-counting such as `1.56 vs 1.70 GB` while filtering sparse `GET_ROWS`/`SET_ROWS` table ops).
- **Falsifications Registry Expansion (`rooflab/known_falsifications.json`, `rooflab/falsification_ledger.py`):**
  - Registered `7` empirically proven disproofs (`6 -> 13` total entries, plus `match_all_keywords` support for compound cache-op/context rules): `FALS-SPEC-CONF-DYNK-FULLGPU` (`ORION_SPEC_CONF_DYNK=1` `-10%/-35%/-43%` on Full-GPU Dense/MoE), `FALS-SM86-LDCG-SOA128` (uncoalesced stride-36B `ld.global.cg` / `__ldcg` cache-bypass `-45 t/s` on `sm_86` `Q4_0` `SoA-128`; warp-coalesced linear loads restored `398.2 t/s`), `FALS-LFM25-DSPARK-LORA` (`LFM2.5-24B` `DSpark` LoRA `4.6471` vs Stock `4.7267` `stock_retained`), `FALS-ENTROPY-ZIPSERV-3BIT4BIT` (`ZipServ`/`DFloat11` `0.0%..3.5%` realistic saving on 4-bit/3-bit GGUFs vs `>= 15%` threshold; viable only on unquantized `BF16`/`F16`), `FALS-LMHEAD-CAUCHY-SCHWARZ-EXACT` (exact `T=0` Cauchy-Schwarz/SVD `lm_head` pruning `NO-GO` on real hidden states: `empero-ai/Qwen3.8-35B-A3B-Distill` `0.0..0.3%` skip / `-8.1%` net DRAM and `Gemma-4-26B` `64/64` real hidden `0.00..1.56%` skip / `-0.13%` best net DRAM because `output_norm` `901x` gamma acts as an inverse equalizer `corr(log|h_norm|, log|gamma|)=-0.5940`, top-4 outlier channels carry `64.4%` energy on smallest gamma), `FALS-RMSNORM-PER-CTA-PROLOGUE` (`26.37 -> 35.26 us` `+8.9 us` slower on RTX 3090 `sm_86` CUDA-Graph L2-cold microbench from redundant per-CTA `RMS_NORM->Q8_1` replication inside GEMV prologues), and `FALS-IQ3S-SWIGLU-SMEM-LUT` (`12.77 -> 13.54..17.38 us` slower for SMEM-LUT/joint/L1/4-warp `IQ3_S SwiGLU` because baseline already saturates `635 GB/s`).
- **Architecture Decision Records & Developer Docs:**
  - Created `8` Architecture Decision Records in [docs/decisions/](docs/decisions/README.md) (`ADR-001` through `ADR-008`), role-based [docs/INDEX.md](docs/INDEX.md), and verified `60`-function [docs/PYTHON_API.md](docs/PYTHON_API.md).
  - Completed all Track A + Track B deliverables with zero remaining pending markers across the repository.

### Fixed
- **SASS Auditor `ptxas 12.8` Micro-Outline Separation & `compute_occupancy` `blocks_per_sm` Limiter (`rooflab/cuda_microbench.py`):**
  - Updated `parse_cuobjdump_sass` & `analyze_sass_hot_windows` to inspect intra-function `CALL.REL.NOINC` targets and classify register-only `WARPSYNC + SHFL.* + RET.REL.NODEC` (`<= 12` insns, `0` memory/stack/barrier ops) stubs under `micro_outline_call_ops` instead of false-positive `UNINLINED_CALL` flags while preserving `UNINLINED_CALL` on real ABI/heavy calls.
  - Updated `compute_occupancy` to emit `limiter = "blocks_per_sm"` whenever `active_blocks_per_sm` saturates the hardware `max_blocks_per_sm` ceiling on small CTAs (e.g. `sm_86` `tpb=64` capped at `16 blocks/SM = 66.7%` occ) instead of mislabeling it as `"regs"`.
- **Covariate OLS Zero-DoF False `VOID_CONFOUND` Fix (`rooflab/live_monitor.py`):** Fixed `_ols_fit_covariates` so multi-arm comparisons never fall back to un-demeaned global OLS when an arm has `< 2` samples (which gave `n=2`, `0` DoF, `R^2 = 1.0`, `clock_adjusted_gain_pct = 0.0`, and false `VOID_CONFOUND` on benign `0.35%` clock wiggles in `aggregate_engine_reports`), requiring `within_arm=True` (`>= 2` samples/arm) for multi-arm OLS or `n >= 4` for single-arm OLS (`eff_dof >= 2`/`3` for 1/2 predictors; regression test added in `tests/test_live_monitor.py`).
- **Looped-Transformer Per-Token Active-Byte Accounting (`rooflab/model_fit.py`):** Parsed GGUF loop metadata (`<arch>.loop.start`/`end`/`count` for `inkling2_loop` and `<arch>.num_loops` for full-model loops) so `active_weight_mib`, `n_logical_layers`, `n_kv_layers`, `silicon_ceiling_tg_tps`, and `evaluate_model_fit` accurately multiply per-token looped block reads (`Inkling-2-Mini`: `24` phys -> `48` logical passes, `1,975 -> 3,591.7 MiB` = `3.77 GB` matching live `3.71-3.75 GB` `ORION_CUDA_PROFILE=2` trace, `233.6 t/s` ceiling on RTX 3090 P0) while keeping physical VRAM residency (`total_weight_mib`, `shared_weight_mib`, `expert_weight_mib`) and all non-looped models `100%` unchanged.
- **`rooflab discover --atlas <single_layer_probe.json>` Parsing (`rooflab/discover.py`):** Fixed single `layer-probe` JSON ingestion so `_extract_atlas_metrics` reads `probe_vector` (`gpu_name`, `sm_count`, `cc_major`/`cc_minor`, `vram_stream_gbps`, `L2_cliff_mb`, etc.), `cross_layer_couplings`, `cache_paths`, and `telemetry_summary` directly instead of falling through to `"Pending Atlas Slot (sm_86)"` (`tests/test_discover.py` regression test added).
- **`analyze_gguf_entropy` Quantized-Weight Sampling (`rooflab/model_fit.py`):** Fixed tensor sampling to prioritize quantized weight tensors sorted by byte size descending with byte-mass histogram weighting (separating quantized weights from `F32`/`BF16` norms/auxiliary tensors), eliminating the false-positive `20.09% GO` reading caused by small `F32` header tensors on `Inkling-2-Mini` (`NVFP4`: now `82.67%` weight coverage, `H=7.9302`, `0.87%` ideal / `0.00%` realistic -> `NO-GO`; `Gemma-4-26B` `Q4_0`: `3.50%` realistic `NO-GO`; `Qwen3.8-35B` `IQ3_S`: `0.00%` realistic `NO-GO`).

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
- **Collision-Free 6-Stage Physical System Stack (`Stage 1/6 -> Stage 6/6`):** Implemented `rooflab/layer_model.py`, `rooflab explain`, `rooflab xray` (standalone dark HTML+SVG export), and [docs/LAYER_MODEL.md](docs/LAYER_MODEL.md) with `MB/tok` bus traffic breakdown, Ideal-vs-Real kernel tax, `kv_crossover_ctx` phase transition solver, and live `ORION_LAYER_PROFILE=1` CUDA-event residual attribution.
- **Realtime Physical Limits Monitor (`rooflab live` / `--web`):** Zero-dependency 72-column ANSI TUI and single-file `127.0.0.1` SSE web dashboard reading unprivileged Linux `ctypes` `perf_event_open(2)` (`uncore_imc`), Intel `RAPL` W/J, `NVML` VRAM/PCIe/throttling, and `VmSwap` alarms (`--demo` works offline with zero GPUs).
- **Lossless Speculative Drafter Catalog & Training Kits:** Added [docs/DRAFTERS.md](docs/DRAFTERS.md) (`Scientist42/chandra-ocr-2-mmflash-dpace` `E[tau]=5.0041`, `Scientist42/gemma-4-26B-A4B-it-mtp-dpace-Q4_0-GGUF` `E[tau]=2.8455`), sanitized training scripts in [kits/training/](kits/training/), and 6-model gap analysis figure (`fig9_p52_6model_gap_analysis`).
- **ThinkPad P52 Slices `M6..M8` & Ledger `#87..#91`:** Added Slices `M6`, `M6b`, `M7 v2`, and `M8` to standalone `patches/01..06`, bringing the SHA-256 hash-chained ledger in [ledger/LEDGER.md](ledger/LEDGER.md) to **`92` entries (`#0..#91`, head `d10456075a`)**.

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
- **Brand & Zero-Dependency CLI (`rooflab`):** Introduced the standalone zero-dependency `rooflab` CLI and Python package.
- **Cross-Hardware Optimization & Multi-Engine Layer:** Added `rooflab fit` (with remote `hf://` GGUF/`safetensors`/MLA/VLM sizing), `rooflab doctor`, `rooflab probe` (`--list-engines` + Tier-B engine-native bandwidth/quant probe), `rooflab autopilot` across `llamacpp`, `vLLM`, `SGLang`, `Ollama`, `MLX`, and `openai-http`, `rooflab bench-api` (`--cache-mode cold|warm`), `rooflab compare`, and pure-SVG `rooflab card` (`880x440`).
- **Cross-Hardware Playbooks & Case Study Documentation:** Published [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md), [docs/HARDWARE_GUIDES.md](docs/HARDWARE_GUIDES.md), [docs/CLI_REFERENCE.md](docs/CLI_REFERENCE.md), and [docs/THINKPAD_P52_CASE_STUDY.md](docs/THINKPAD_P52_CASE_STUDY.md), plus [configs/rtx-3090/](configs/rtx-3090/) and [configs/strix-halo-128g/](configs/strix-halo-128g/).

---

## [0.1.0] - 2026-11-25

### Added
- Initial public release of `rooflab`: ThinkPad P52 (`sm_61` 4 GiB) bare-metal optimization framework, `v3.0..v3.3` physical performance models, `fig0..fig4` `300 DPI` Rougier publication figures, standalone `llama.cpp` patch buckets, and SHA-256 hash-chained experiment ledger (`#0..#71`).
