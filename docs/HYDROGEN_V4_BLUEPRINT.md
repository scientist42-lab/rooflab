# Hydrogen Chief Architect Blueprint: Universal `orion-opt-lab v4.0`

**Synthesis Scope:** Clean-room Chief Architect unification of Hydrogen Stage-1 Tracks 1 (Cross-Hardware Auto-Probing), 2 (Ecosystem, Auto-Tuning, Serving, Verification & UX), and 3 (v4.0 Architecture & Productization) against commit `908f6ec` (`30` Python modules / `28,491` LOC, `csrc/orion_hw_probe.cu` `5,028` LOC, `27` test files / `228` tests).

---

## 1. Immediate `908f6ec` Bugfix Triage (Before Strix Halo / RTX 3090 Field Testing)

An empirical line-by-line audit uncovered concrete bugs in `908f6ec` that pass unit tests due to synthetic fixtures and mocked runners, yet fail silently or corrupt plans on real RTX 3090 (`sm_86`), AMD Strix Halo (`gfx1151`), Apple Silicon, or CPU-only hosts. Fix these in strict priority order before field runs.

| Priority | Module & Exact Location | Verified Defect in `908f6ec` | Failure Impact on Strix Halo / RTX 3090 / Field Hosts | Exact Fix Required |
|---|---|---|---|---|
| **P0-1** | `orion_opt_lab/model_fit.py:L638-L657` (`resolve_fit_hardware`) | Reads `gdev.get("total_vram_bytes")` / `vram_mib` and `raw.get("host_memory")` / `memory`, whereas `hw_probe.py` v2 profiles (`profiles/colab_a100_sm80.json:L29`, `profiles/orion_p52_v2.json`) emit `gpu_device.total_vram_mib` and `host_meta` / `probe1_cpu_imc.total_ram_mib`. | Direct `run_fit_matrix("profiles/colab_a100_sm80.json")` resolves `total_vram_mib = 0.0` and silently falls back via `L595-L670` to `host_mib = 31836.0` (P52 RAM) and `vram_cap` from `rtx3090` (`23000.0 MiB`) or `p52` (`3900.0 MiB`). | Parse `total_vram_mib` and `host_meta` / `probe1_cpu_imc.total_ram_mib` first; ban silent `p52`/`rtx3090` fallback; add integration test loading `profiles/*.json`. |
| **P0-2** | `orion_opt_lab/autopilot.py:L640-L660,L1182-L1226` & `orion_opt_lab/cli.py:L1089-L1116` | (1) `cmd_autopilot` never passes `sweep_runner` or `ab_runner` to `run_autopilot()`, forcing `autopilot --sweep` (`L529-L688`) into fake `physics_proxy` multipliers (`L644-L660`). (2) Even when computed, Stage 1.5 `recommended_params` are never wired into `opt_flags`, Stage 2, or Stage 3 `.ini`/`.sh`. (3) Stage 2 passes `llama-server -m ...` into `run_oneshot_gate` (`test_runner.py:L174-L179`), which regex-parses CLI `tokens per second` stdout rather than polling HTTP. | `--sweep --run-ab` runs synthetic guesses, discards Stage 1.5 winners, and breaks Stage 2 verification on real `llama-server` binaries. | Wire `EngineAdapter` `bench_command` / ephemeral `bench-api` runner as default `sweep_runner`; propagate Stage 1.5 winners into Stage 2/3; replace `llama-server -m` AB invocation with `llama-bench` or HTTP SSE gate. |
| **P0-3** | `orion_opt_lab/autopilot.py:L257-L265,L1094-L1101,L1115-L1141` | (1) `hybrid_layer_split` hardcodes `ngl_val = max(1, int(wl.n_layers) // 2)` instead of VRAM capacity watermarks. (2) `L1098` fabricates a `420 MiB Q8_0` drafter when `--drafter` path is absent. (3) `L1129` silently replaces failed `long_ctx`/`multi_slot` solves with `(base_ctx, 1)` duplicates. | Suboptimal layer splits on RTX 3090 (`24 GiB`) hybrid MoE runs, phantom drafter OOMs, and silent misreporting of long-context capability. | Solve cumulative layer byte watermarks from GGUF/artifact metadata; fail loudly or drop spec mode cleanly when drafter path is missing; surface `INFEASIBLE` explicitly on failed slots. |
| **P0-4** | `orion_opt_lab/roofline_probe.py:L673-L855,L858-L1059` | (1) `synthesize_silicon_profile_json` fabricates `latency_ladder` (`L899-L904`), `uma_pool_alpha = 0.18` (`L965`), `k_cpu_dma` (`L998`), and `launch_bubble_us` (`L1002`), marking `"loaded_latency": {"ok": True}` (`L931`) and `"loggp": {"ok": True}` (`L1046`) with zero real probes. (2) `_profile_from_detected_host` maps any AMD UMA with `ram_mib >= 49152` to `strix-halo-128g` (`215 GB/s`), any unknown NVIDIA >=12 GiB to `rtx-3090` (`L723-L732`), guesses Apple BW from RAM size (`400/200/120 GB/s`), and drops multi-GPU (`gpus[0]`). | 64 GiB Ryzen 8845HS (`~80 GB/s`) impersonates 215 GB/s Strix Halo; RTX 4070 / A100 / M4 Max / M5 inherit wrong bandwidth/VRAM models; solvers trust synthetic probes as measured truth. | Retire `synthesize_silicon_profile_json`; tag all Tier-0 guesses as `INFERRED_PRIOR` and unmeasured probes `ok: False`; parse `ioreg -r -n AGXAccelerator -a` (`plistlib`), `hw.perflevel*`, and `iogpu.wired_limit_mb` on macOS; read Linux KFD + DRM + `ttm.pages_limit`. |
| **P0-5** | `orion_opt_lab/ledger.py:L142-L147` & `orion_opt_lab/cli.py:L1279` | `check_invariants()` rejects `KEPT` entries whenever `vram_cap_mib <= 0` (`L144`), while `cli.py:L1279` defaults `--vram-cap` to `3900` (P52). | Pure CPU-only or non-VRAM runs cannot legally append `KEPT` entries with `vram_cap_mib = 0`. | Allow `vram_cap_mib == 0` when `peak_vram_mib == 0` (`cpu_only`); remove hardcoded `3900` CLI default. |
| **P0-6** | `orion_opt_lab/hw_probe_v2.py:L960-L973` & `orion_opt_lab/hw_probe.py:L725-L730,L1362-L1397` | `NvmlSidecar` never queries `NVML_FI_DEV_MEMORY_TEMP` (field ID `82`), `nvmlDeviceGetPerformanceState` (`P0` vs `P2` mem clock clamping), or `nvmlDeviceGetBAR1MemoryInfo` (ReBAR). `hw_probe.py:L1362-L1397` omits `cc_major == 12` (Blackwell) and guesses `340/650 MiB` overhead and `2.0x` DDR multiplier. | RTX 3090 P2 clamping (`-5%..-12%` mem clock) and GDDR6X `110 C` junction throttling go unseen while core GPU temp looks normal (`70 C`); Blackwell `sm_120` NVFP4 misclassified. | Query `NVML_FI_DEV_MEMORY_TEMP`, `nvmlDeviceGetPerformanceState`, and BAR1 ReBAR in `NvmlSidecar`; measure CUDA context+cuBLAS+Graph overhead directly via `nvmlDeviceGetMemoryInfo_v2`. |
| **P0-7** | `orion_opt_lab/cli.py:L20-L154,L1511` & `orion_opt_lab/evolve.py:L59-L64` | `cli.py` eagerly imports all `24` modules on startup, failing if `numpy` is absent (only `5/30` modules import `numpy`). `evolve record` (`cli.py:L1511`) defaults `--stages-passed` to all 5 passing stages, blindly marking uncompiled/unverified entries `all_stages_passed=True`. | Blocks zero-dep CLI startup; allows reward-hacked/uncompiled evolution candidates into the archive. | Switch `cli.py` to lazy `importlib` command loading; require signed execution receipts from an executable harness before `evolve` marks `all_stages_passed=True`. |
| **P1-1** | `orion_opt_lab/model_fit.py:L60-L91,L673-L847` & `orion_opt_lab/optimize.py:L212` | `model_fit.py` duplicates GGUF parsing, stops at GGML type `30` (missing `34` `TQ1_0`, `35` `TQ2_0`, `39` `MXFP4`, `40` `NVFP4`), and skips `-00002-of-` shards. `optimize.py:L212` skips `clip.`/`vision.`/`mmproj.`/`audio.` KV keys. | Multi-shard models undercount weights; modern 1.58-bit/FP4 quants fail; VLM projectors (`mmproj`) trigger surprise VRAM OOMs. | Unify GGUF parsing in `core/artifact.py` with types `0..40`, multi-shard tensor summation, `vision_projector_mib`, and DeepSeek MLA + FA activation accounting. |
| **P1-2** | `orion_opt_lab/stats_gate.py:L437,L763-L801,L1256,L1746` & `orion_opt_lab/test_runner.py:L515` | `clock_normalize` assumes strict 1:1 clock proportionality; `compare_nonparametric_ab` drops pairing (unpaired Mann-Whitney); arithmetic `%` deltas break symmetry on thermal outliers; `run_oneshot_gate` never attaches per-run `sample_telemetry()` clock/temp covariates; OBF locks `max_pairs` upfront. | Bandwidth-bound RTX 3090 / Strix Halo decode runs suffer injected clock-normalization error; outliers skew CIs; dynamic run extension violates OBF alpha-spending. | Replace `clock_normalize` with A/A-calibrated Telemetry-CUPED; add paired Wilcoxon + Walsh HL; adopt geometric/log-ratio CIs + anytime-valid `mSPRT` option; attach per-arm telemetry. |
| **P1-3** | `orion_opt_lab/dag_solver.py:L40-L58,L796-L854`, `instruction_roofline.py:L163-L430`, `cuda_microbench.py:L28-L61`, `auto_plan.py:L41-L150`, `vn_framework.py:L72-L166` | Six duplicated hardware representations with conflicting SKU constants (`p52` L2 `512 KiB` vs `1 MiB`; SMEM `49152` vs `98304`; `apple-metal` `400` vs `360 GB/s`); `SiliconModel` defaults to literal P52 floats; `ARCH_LIMITS` covers only `sm_61`/`sm_86`; `_resolve_roofline_arch` maps `cc >= 12` to `sm_120` (ignoring `sm_100`). | Any missing JSON key or unknown SKU silently receives 2018 P52 or RTX 3090 physics constants. | Delete all numeric defaults from `SiliconModel`/`HardwareIR`; split `MicroarchFamilySpec` from `SkuMeasuredSpec`; route all solvers through one `core/ir.py` + `core/physics/roofline.py`. |
| **P1-4** | `orion_opt_lab/api_bench.py:L420,L633` | `threading.Barrier(conc)` creates coordinated omission (masks open-loop queuing); `len(chunk_times)` aliases multi-token SSE chunks when `usage` is absent. | Open-loop serving TTFT `p95`/`p99` cliffs remain invisible; ITL histograms distort under coalesced SSE frames. | Add `--mode poisson|gamma|sweep|multiturn|trace` credit-gated Timing Manager + `--slo` goodput knee finder while labeling `--mode closed` explicitly. |

---

## 2. Resolved Cross-Track Tensions & Unified `v4.0` Architecture

### 2.1 Chief Architect Resolutions of Stage-1 Cross-Track Tensions

1. **Core Dependency Policy (`stdlib` vs `numpy`):** Track 2 assumed keeping `numpy>=1.24` mandatory; Track 3 proved only `5` of `30` modules import `numpy` (`doe_tuner.py`, `moe_cache_benchmark.py`, `roofline_probe.py`, `stats_gate.py`, `wsp_inspect.py`), while all Taguchi, Morris, Student-`t`, sign-flip, HAC, Mann-Whitney, Wilcoxon/Walsh HL, CUPED, `mSPRT`, and `PriorBand`/`ASHA` calculations run in `< 5 ms` using pure Python `>= 3.10` stdlib (`math`, `statistics`, `random`). **Resolution:** Core `orion-opt-lab` has `dependencies = []` (zero mandatory external dependencies). Move `numpy>=1.24` to `[project.optional-dependencies] forensics` (`wsp_forensics`, vectorized `moe_replay`), keep `[tuning]` optional (`BoTorch`/`SMAC3` accelerators beyond built-in stdlib `PriorBand`/`piBO`), and keep `[ui]` optional (`rich`/`textual`).
2. **Discovery Ladder (`3` Tiers vs `4` Tiers):** Unify Track 1's 4-tier conceptual pipeline with Track 3's `ProbeProvider` contract:
   - **Tier 0 (`TIER0_META`, `< 150 ms`, 0 GPU alloc):** Zero-load OS/bus/driver/sysfs/KFD/DRM/`xe`/`sysctl`/`ioreg`/NVML/WMI topology discovery + local cache lookup.
   - **Tier 1 (`TIER1_QUICK`, `5-15 s`, auto on cache miss):** Portable CPU/NUMA + GPU bandwidth/cache-knee/dispatch + Overlap Tensor (`E_mem`, `S_ret` topological classification) + engine-native micro-probing (`test-backend-ops` + `llama-bench` + `vkpeak`/`clpeak` fallback).
   - **Tier 2 (`TIER2_DEEP`, `30-45 s`, explicit `probe --deep` or `diagnose` escalation):** Full Layer-0 Probes 1..6 (`loaded_latency`, split Stream/Graph LogGP, Cold-L2 `eta_q(B)`, Probe 6 thermal coupling).
   - **Tier 3 (`TIER3_RUNTIME_DRIFT`, continuous online loop):** `TelemetryProvider` polling + residual `(T_obs - T_pred) / T_pred` canary -> updates `sustained` overlay on P2/thermal derating (`clock_retention < 0.92`) or damped EWMA (`alpha = 0.25`) on `eta_q`/`small_op_floor_us` when stationary across `>= 3` clean runs.
3. **CLI Journey (`6` Primary Verbs + Utilities + `expert`):** Unify Track 2 (`replay` in top 6) and Track 3 (`kernel-evolve` in top 6) cleanly: the **6 primary workflow verbs** represent the causal optimization loop (`fit -> probe -> autopilot -> bench-api -> diagnose -> kernel-evolve`), supported by **3 utility verbs** (`replay`, `inspect`, `ledger`) and an `expert` namespace holding all 16+ low-level research tools (with deprecated top-level aliases until `v5.0`).
4. **Statistical Engine (`OBF` vs `mSPRT` & `Taguchi` vs `PriorBand`/`piBO`):** Retain Lan-DeMets OBF (`alpha_spending="obf"`) as default for fixed small-cap (`max_pairs <= 7`) gates where pre-committed horizons are tightest, and add `alpha_spending="anytime_cs"` (`mSPRT` / Waudby-Smith betting CS) whenever operators need unbounded sequential peeking or dynamic extension. Replace Taguchi-only sweeps with a **4-rung Physics-Prior Multi-Fidelity Tuner (PMFT)** where `PriorBand` + `piBO` (centered on `optimize.py` optimum, with optional Taguchi L9/L16 screening mode) runs real live short trials and promotes via ASHA (`eta = 3`).

---

### 2.2 Provenance-Tagged IR & Multi-Format Model Inspection

All physical and model state flows through four strict stdlib dataclasses in `orion_opt_lab/core/ir.py`:

```text
ProvenanceLevel: MEASURED_PROBE | MEASURED_PMU | ONLINE_EWMA_CALIBRATED | SYSFS_METADATA
               | DATASHEET_EXACT | ENGINE_MICROBENCH | COMMUNITY_PRIOR | DERIVED_PHYSICS
               | INFERRED_PRIOR | UNKNOWN
```

1. **`HardwareIR` (Zero Numeric Defaults):** Every dynamic parameter (`bw_cpu_gbps`, `bw_gpu_gbps`, `beta_h2d_gbps`, `alpha_us`, `k_cpu_dma`, `k_dma_cpu`, `uma_pool_alpha`, `t_launch_us`, `small_op_floor_us`, `eta_q_anchors`) is a `ProvenanceValue(value, unit, provenance, source, ci_lo, ci_hi, uncertainty_pct, timestamp_utc)` defaulting to `UNKNOWN` (`None`). Uncalibrated fields widen solver prediction intervals (`[pred_lo, pred_hi]`) and trigger explicit `[ESTIMATED / UNCALIBRATED]` warnings instead of inheriting 2018 ThinkPad P52 constants (`36.71` / `82.39` / `0.702`).
2. **Split `MicroarchFamilySpec` vs `SkuMeasuredSpec`:** Separate ISA invariants (`warp_size` / `wave_size`, `warp_schedulers_per_sm`, `regs_per_sm`, `alloc_granularity`, `has_dp4a` / `fp8` / `nvfp4` / `simdgroup_matrix` / `wmma`) from per-device measured geometry (`sm_or_cu_count`, `clock_ghz`, `l2_or_mall_bytes`, `smem_per_sm_bytes`, `vram_total_mib`, `bw_peak_gbps`, `rebar_enabled`). Never map `sm_86` blindly to an 82-SM RTX 3090 or `cc >= 12` blindly to consumer `sm_120` GDDR7 instead of `sm_100` HBM3e.
3. **Unified `ModelArtifactIR` & `WorkloadIR` (`core/artifact.py`):**
   - **Pure-stdlib inspectors:**
     - `GgufInspector`: Merges `wsp_inspect` + `optimize` + `model_fit` into one reader supporting GGML types `0..40` (`TQ1_0`, `TQ2_0`, `MXFP4`, `NVFP4`), automatic multi-shard summation (`-00001-of-0000N.gguf`), and **HTTP-Range remote GGUF inspection** (`Accept-Encoding: identity`, `< 2 MiB` read for `hf://` / URLs, inspired by `gpustack/gguf-parser-go`).
     - `SafetensorsInspector`: Parses 8-byte LE header + `config.json` + `model.safetensors.index.json` + `quantize_config.json` (`GPTQ`/`AWQ`/`FP8`/`EXL3`/`MLX`) with zero `torch`/`safetensors` dependency.
     - `OpenVinoIrInspector`: Parses `openvino_model.xml` + `.bin` footprints via stdlib `xml.etree.ElementTree`.
   - **Exact 4-Layer Memory Equation (`llm-vram-calc` + Layer-0 physics):**
     - Accounts for `embedding_mib + shared_dense_mib + shared_expert_mib + routed_expert_mib + vision_projector_mib` (`clip.`/`mmproj.`).
     - **KV Cache Modes:** Standard GQA/MQA, hybrid GDN/SSM/Mamba recurrent layers + SWA/ISWA (inferred from tensor metadata, not `"qwen35"` string matching), and **DeepSeek MLA** (`ctx * slots * n_layers * (kv_lora_rank + qk_rope_head_dim) * bpe`, e.g. `68.6 KiB/tok` instead of >10x GQA overestimation).
     - **Peak FlashAttention Activation Scratch + Floors:** `O(ubatch * d_model * bpe_act)` FA tile scratch (vs quadratic warning when `--fa off`), verify-batch scratch, drafter KV, and the `144 MiB` CUDA-Graph skip cliff.
   - **Exact Layer/Tensor Knapsack Solver:** Replaces `n_layers // 2` with cumulative per-layer byte placement + `-ot` MoE regex offload overrides + dynamic **Quantization Ladder** (`Q8_0 -> ... -> IQ3_M` / `EXL3` / `MLX-4bit`) + **Upgrade Planner** (`fit --plan-upgrade`).

---

### 2.3 Cross-Vendor 4-Tier Self-Calibration & Hardware Discovery (`ProbeProvider`)

```text
+-----------------------------------------------------------------------------+
| TIER 0 (<150 ms, 0 GPU Alloc): OS / Bus / Driver Discovery + Cache Check    |
|  - NVIDIA: NVML zero-fork (0..N-1), PCIe link, BAR1 ReBAR, P-state, ID 0x52 |
|  - AMD: /sys/class/kfd/kfd/topology/nodes + DRM vram/gtt + ttm.pages_limit  |
|  - Intel: DRM 0x8086 xe (tile*/gt*/freq0) & i915 + sycl-ls + OpenVINO       |
|  - Apple: sysctl hw.perflevel0/1 + iogpu.wired_limit_mb + ioreg plist       |
|  - CPU/NUMA/C2C: x86 AVX/AMX, ARM64 Features/SME/KleidiAI, Linux NUMA dist  |
+--------------------------------------+--------------------------------------+
                                       | Cache hit (~/.cache/orion-opt-lab/profiles/<hw_hash>.json)?
                                       | No -> emit SYSFS_METADATA + UNKNOWN dynamic IR
                                       v
+-----------------------------------------------------------------------------+
| TIER 1 (5-15 s, Auto on Cache Miss): Portable + Engine-Native Micro-Probe   |
|  - Portable CPU/NUMA: cntvct_el0 (ARM64) / rdtscp (x86), mbind NUMA, P vs E |
|  - Portable GPU: CUDA/HIP/Vulkan (vkpeak SPIR-V)/Metal/OpenCL (clpeak)      |
|    cache-knee sweep (64 KiB..512 MiB for L2 / 32 MiB MALL / SLC) + LogGP    |
|  - Overlap Tensor (Probe 3b): E_mem & S_ret -> empirical UMA vs Discrete    |
|    vs COHERENT_NUMA_C2C classification + measured uma_pool_alpha            |
|  - Engine-Native: `test-backend-ops perf --output csv` (actual eta_q(B) &   |
|    B_ridge) + `llama-bench -o json` (--no-mmap delta & backend A/B winner)  |
+--------------------------------------+--------------------------------------+
                                       | Persisted by (pci_id, driver_ver, kernel, ttm/wired, rebar)
                                       v
+-----------------------------------------------------------------------------+
| TIER 2 (30-45 s, `probe --deep` or `diagnose` Escalation): Deep Layer-0    |
|  - Full Probes 1..6: loaded L(Z), split Stream/Graph LogGP, Cold-L2 eta_q,  |
|    multi-GPU P2P cudaMemcpyPeerAsync matrix, Probe 6 power/thermal coupling |
+--------------------------------------+--------------------------------------+
                                       v
+-----------------------------------------------------------------------------+
| TIER 3 (Continuous Online Loop): Runtime Telemetry + Canary Drift EWMA      |
|  - TelemetryProvider: NVML (P2 state, Mem Temp 82), amdsmi/hwmon PPT, xe,   |
|    macmon (non-root IOReport), /proc/vmstat (pgsteal_direct, pgmajfault)    |
|  - Residual (T_obs - T_pred)/T_pred: P2/thermal -> sustained overlay;       |
|    stationary |r|>10% across >=3 runs -> damped EWMA (alpha=0.25) on eta_q  |
+-----------------------------------------------------------------------------+
```

**Key Vendor & Topology Catches Baked Into `probes/`:**
- **AMD Strix Halo (`gfx1151`) & UMA:** Reads `/sys/module/ttm/parameters/{pages_limit,page_pool_size}`, `mem_info_vram_total + mem_info_gtt_total`, KFD `nodes/*/caches` (`32 MiB` MALL knee via 64 KiB..512 MiB Vulkan/HIP sweep), detects `--no-mmap` double-residency via `/proc/vmstat` + `mem_info_gtt_used`, records Mesa RADV vs ROCm 7.x (`-DGGML_HIP_ROCWMMA_FATTN=ON`, `ROCBLAS_USE_HIPBLASLT=1`, `HSA_ENABLE_SDMA=0`) and lets `llama-bench` arbitrate `pp512`/`tg32` winners per backend.
- **NVIDIA Discrete (`sm_61`..`sm_120`) & Multi-GPU:** Fixes `P2` power-state memory clock clamping (`mem_clock_retention_ratio`), GDDR6X/GDDR7 `110 C` memory junction throttling (`NVML_FI_DEV_MEMORY_TEMP = 82`), ReBAR `BAR1` size check, measured context+graph VRAM overhead (`nvmlDeviceGetMemoryInfo_v2`), `0..N-1` multi-GPU P2P/NVLink matrix, and `sm_120` NVFP4/MXFP4 vs `sm_100` HBM3e discrimination.
- **Apple Silicon (`M1..M5`):** Zero-root `sysctl` (`hw.perflevel0/1`, `iogpu.wired_limit_mb`) + `ioreg -r -n AGXAccelerator -a` (`plistlib`, exact binned vs full `gpu-core-count`) + non-root `macmon` (`IOReport`/SMC) + Metal vs MLX backend arbitration + M5 GPU Neural Accelerators.
- **Intel (`xe`/`i915` Arc B580 & Lunar Lake), Grace Hopper (`COHERENT_NUMA_C2C`), ARM/Qualcomm (`KleidiAI`/`SME`/OpenCL/HTP):** Detects `xe` `tile*/gt*/freq0`, `sycl-ls` vs Vulkan ANV vs OpenVINO NPU/iGPU; classifies `COHERENT_NUMA_C2C` via `pageable_uses_host_page_tables == 1 && !integrated && gpu_numa_node`; isolates per-NUMA-node STREAM and P-core vs E-core pinning.

---

### 2.4 `EngineAdapter` Contracts (9 Engines) & `core/` Package Topology

Refactor the `30` monolithic modules into clean stdlib-core layers:
- `core/` (`ir.py`, `provenance.py`, `artifact.py`, `registry.py`, `physics/{roofline,dag,instruction,moe_cache,speculation}.py`) - **100% Python `>=3.10` stdlib**.
- `probes/` (`base.py`, `host_os.py`, `nvidia_probe.py`, `amd_probe.py`, `apple_probe.py`, `intel_probe.py`, `portable_gpu_probe.py`) - registered via `orion_opt_lab.probes` entry points, sharing one `TelemetryPoller`.
- `engines/` (`base.py`, `llamacpp.py`, `vllm.py`, `sglang.py`, `mlx_lm.py`, `ollama.py`, `openvino.py`, `trt_llm.py`, `exllamav3.py`) - registered via `orion_opt_lab.engines` entry points, covering all **9 engines** (`llama.cpp` mainline, `llama.cpp` Orion fork, `ik_llama.cpp`, `vLLM`, `SGLang`, `MLX-LM`, `Ollama`, `OpenVINO GenAI`, `TensorRT-LLM`, `ExLlamaV3`/TabbyAPI).
- `workflows/` (`fit.py`, `autopilot.py`, `bench_api.py`, `diagnose.py`, `kernel_evolve.py`), `stats/` (`gate.py`, `doe.py`, `ledger.py` - all **stdlib**), `forensics/` (`[forensics]` extra with `numpy`), and `cli.py` (lazy imports).

**Strict `compile_plan` Honesty Rule:** `EngineAdapter.compile_plan(plan, artifact, hw) -> EngineLaunchSpec` declares exact `EngineCapabilities` (`supports_tensor_overrides`, `supports_moe_cache`, `supports_kv_quant`, `supports_speculative`, `supports_no_mmap`, `supports_tp_pp`, `mode` = CLI vs two-step `trtllm-build` vs HTTP `options`). When an engine lacks a canonical plan feature (e.g. `--moe-cache-mib` on mainline `llama.cpp` or `Ollama`, or `-rtr` conflict on `ik_llama.cpp` hybrid K-quant CUDA offload), the adapter translates to the closest valid native setting (`--cpu-moe` / `num_gpu`), populates `unsupported_plan_features`, and feeds degraded capability back into the solver's predicted `t/s`.

---

### 2.5 Unified 6-Verb CLI Journey, PMFT Auto-Tuner, Serving Benchmark, Verification & Evolution

```text
  [1. fit]          Stdlib multi-format sizing (local/HTTP-Range GGUF, HF Safetensors,
       |            MLA, vision, layer knapsack, quant ladder, upgrade planner)
       v
  [2. probe]        Tier-0 (<150ms) -> cache check -> Tier-1 portable+engine probe
       |            (or Tier-2 deep / COMMUNITY_PRIOR fallback) -> HardwareIR cache
       v
  [3. autopilot]    4-Rung Physics-Prior Multi-Fidelity Tuner (PMFT) + Paired Gate:
       |            Rung 0: F0 physics/occupancy/KLD prune (0s)
       |            Rung 1: PriorBand + piBO (optimize.py prior) / Taguchi L9 live short runs
       |            Rung 2: domain_bench + KLD/rigtune reasoning guard + 50ms VRAM poll
       |            Rung 3: Balanced AB/BA/BA/AB gate (CUPED + Wilcoxon + OBF/mSPRT)
       |            Outputs: orion_plan.json + EngineLaunchSpec + llama-swap YAML + Card
       v
  [4. bench-api]    OpenAI SSE + /metrics + OTel gen_ai.* (closed|poisson|gamma|sweep|
       |            multiturn|trace + --slo goodput knee + prefix-cache isolation)
       |            If |T_obs - T_hat|/T_obs <= 5% & NIS <= chi2_99 -> VERIFIED
       v            Else auto-emit ESCALATE_DIAGNOSE bundle
  [5. diagnose]     Top-Down L4 -> L3 -> L2 -> L1 -> L0 MECE Triage (EvalRecord + prof2)
       |            L4/L3/L2/L0 > 25% -> config/env levers -> loop to [3. autopilot]
       v            L1 clean upper gates -> emit KernelEvolutionTarget -> [6. kernel-evolve]
  [6. kernel-evolve] Executable `evolve run` worktree ratchet + 6-stage anti-cheat
                    (Amdahl ROI gate -> AST/stream-sync -> ptx_gate -> determinism ->
                     edge sweep -> test-backend-ops/KLD -> Cold-L2 + Warm-L2 Graph + AB/BA)
```

Supporting utility verbs: `replay` (`verify-offline`, `re-run`, `what-if`), `inspect` (tensor/forensics), `ledger` (`verify`, `append`, `export-md`), and `expert` (16 legacy primitives).

**Three Core Algorithmic & UX Engines Inside the Loop:**
1. **Statistical Gate (`stats/gate.py`):**
   - **Telemetry-CUPED (`theta_AA`):** Attach per-run pre/post `TelemetryProvider` covariates (clocks, temps, power, 1 s reference probe) to every arm; calibrate `theta` via leave-one-pair-out cross-fitting or pre-campaign `analyze_aa_null` (`theta_AA`), eliminating `clock_normalize`'s bandwidth-bound overcorrection without bias at `N=3..4`.
   - **Paired Nonparametric + Anytime-Valid Stopping:** Pairwise Walsh-average Hodges-Lehmann + exact `2^N` Wilcoxon Signed-Rank alongside geometric log-ratio CIs; support both fixed-cap OBF (`N <= 7`) and unbounded-peeking `mSPRT` / betting CS (`alpha_spending="anytime_cs"`); run `bencher`-style `evaluate_delta_iqr_drift` automatically on every `ledger` append.
2. **Executable `kernel-evolve` Anti-Cheat Ratchet (`workflows/kernel_evolve.py`):**
   - Enforces `diagnose` Amdahl ROI gate (`!l1_suppressed`, `max_e2e_gain_pct`) before starting.
   - Executes inside disposable `git worktree` sandboxes driven by `program.md` + `openevolve`-style `# ORION-EVOLVE-BLOCK` `SEARCH`/`REPLACE` diffs + 4-island MAP-Elites migration.
   - **6-Stage Cascade Harness (never trusts `--stages-passed`):** (0) Static AST/diff check rejecting unauthorized `cudaStreamCreate`/`sleep`/no-op stubs; (1) `ptxas`/`hipcc` zero-spill + multi-arch occupancy (`sm_75..sm_120`, `gfx1151` derived dynamically); (2) bitwise determinism; (3) randomized inputs + odd dimensions (`N=1,7,13,33,4099`) + `cudaDeviceSynchronize()` stream-sync verification (`KernelBench`/`Sakana` defense); (4) `test-backend-ops` + `KLD <= 0.001`; (5) Cold-L2 NVBench-Lite + Warm-L2 CUDA-Graph chain replay + `KernelBench` `fast_p` scorecard + E2E `AB/BA` gate before `git commit` + SHA-256 `ledger` append.
3. **Glass-Box UX & Reproducible Cards (`--events`, `--explain`, `--replay`, `cards.py`):**
   - Zero-dep `EventBus` emitting schema-versioned NDJSON (`--events`) plus compact `<=78`-col TTY live status (and optional `[ui]` `rich`/`textual` TUI).
   - `--explain` renders counterfactual proofs from `optimize.py` (`why -ub 8 beat 16`, `why moe-cache-mib=672 beat 768` with exact `144 MiB` graph cliff numbers and provenance tags).
   - Zero-dep stdlib SVG/Markdown/JSON generator emits PII-free `orion_card.svg`, `orion_card.md`, `orion_card.json` (plus `llama-swap` YAML export) reproducible via one command: `orion-opt-lab replay orion_card.json`.

---

### 2.6 Privacy-Preserving Community Hardware Registry (`core/registry.py`)

- **Cache Key (`hw_signature`):** Strictly non-identifying tuple `(cpu_family_slug, physical_cores_bucket, gpu_pci_vendor_id, gpu_pci_device_id, gpu_arch, vram_mib_rounded, ram_mib_rounded, driver_major, os_family)`. Zero hostnames, MACs, UUIDs, usernames, PCI BDFs, or paths.
- **Sanitized Export (`probe --export-community`):** Runs `scripts/privacy_audit.py` scrubbing, requires median + IQR across `>= 11` non-throttled trials (verified by Probe 6 / `NVML` / `amdsmi`), optional Laplace LDP / OHTTP relay, and static signed index (`registry/v4_hardware_priors.json`).
- **Honest Consumption:** Loaded priors enter `HardwareIR` tagged `COMMUNITY_PRIOR` (`uncertainty_pct = 15%`) with explicit UI notice until overwritten by local Tier-1/Tier-2 probes.

---

## 3. Top-12 Impact-Prioritized Build Matrix & Explicit Anti-Goals

### 3.1 Top-12 Build Matrix

| Phase | # | Deliverable | Exact Scope & Target Modules | Exit Criterion |
|---|---|---|---|---|
| **Fix Today** *(Pre-Field)* | **1** | Fix `model_fit.py` JSON Schema + Multi-Shard GGUF + MLA/Vision | Fix `total_vram_mib`/`host_meta` parsing (`model_fit.py:L638-L657`), deduplicate GGUF `0..40` + `-0000N` shards + `mmproj` + DeepSeek MLA + FA scratch (`core/artifact.py`). | `run_fit_matrix("profiles/colab_a100_sm80.json")` passes exact VRAM/host bounds; multi-shard + MLA tests pass. |
| **Fix Today** | **2** | Close `autopilot.py` Sweep -> AB Wiring + Exact Layer Split | Pass real `sweep_runner` from `cli.py`, forward Stage 1.5 winners into Stage 2/3, replace `llama-server -m` AB cmd, replace `n_layers // 2` with layer-byte knapsack, remove fake `420 MiB` drafter. | E2E `autopilot --sweep --run-ab` test verifies Stage 1.5 alters Stage 2 flags & `.ini` artifacts. |
| **Fix Today** | **3** | Retire `synthesize_silicon_profile_json` + Fix `ledger.py` & `NvmlSidecar` | Tag Tier-0 estimates `INFERRED_PRIOR`, ban silent P52/3090 aliases, allow `vram_cap_mib == 0` in `ledger.py:L144`, add `NVML_FI_DEV_MEMORY_TEMP` (`82`), `P0`/`P2` clock retention, ReBAR check, and macOS `ioreg`/`sysctl` parsing. | Zero `ok: True` fake probes; CPU-only `KEPT` ledger passes; NVML P2/mem-temp & Apple plist tests green. |
| **Fix Today** | **4** | Lazy CLI Imports & Stdlib-Core `pyproject.toml` | Lazy-load handlers in `cli.py`, rewrite `stats_gate.py`/`doe_tuner.py` helpers in stdlib, set `dependencies = []` + `[forensics]` (`numpy`). | Clean Python 3.10 venv with zero pip packages passes `fit`, `probe`, `autopilot --plan-only`, `stats`, `ledger`. |
| **v4.0 Core** | **5** | Unified Provenance IR (`core/ir.py`) & Split Microarch/SKU Specs | Delete P52 numeric defaults in `dag_solver.SiliconModel`; unify `roofline_probe`, `vn_framework`, `auto_plan`, `optimize`, `model_fit`; split `MicroarchFamilySpec` vs `SkuMeasuredSpec`. | Synthetic unknown-GPU CI test asserts `UNKNOWN` provenance + widened uncertainty, zero `36.71`/`82.39` leaks. |
| **v4.0 Core** | **6** | Multi-Vendor `ProbeProvider` + 4-Tier Self-Calibration + Overlap Inversion | Implement `nvidia_probe`, `amd_probe` (KFD/DRM/TTM/RADV vs ROCm), `apple_probe` (`ioreg`/`macmon`), `intel_probe` (`xe`/`sycl`/OpenVINO), `cpu_numa` (`ARM64` SME/KleidiAI, `C2C`), `portable_gpu_probe` (`vkpeak`/`clpeak` + `test-backend-ops` + `llama-bench`), and Overlap Tensor classifier. | Virtual sysfs/plist/ioctl CI fixtures pass across 6 architectures; real Strix Halo + RTX 3090 Tier-1 probes auto-calibrate `eta_q` & `uma_pool_alpha`. |
| **v4.0 Core** | **7** | `EngineAdapter` Plugin Layer (9 Engines) + Capability Honesty | Implement `EngineAdapter` registry (`llama.cpp` mainline/Orion/`ik_llama.cpp`, `vLLM`, `SGLang`, `MLX-LM`, `Ollama`, `OpenVINO`, `TensorRT-LLM`, `ExLlamaV3`) with `unsupported_plan_features`. | Contract test suite verifies all 9 engines against 5 canonical plans with zero fork-flag leakage. |
| **v4.0 Core** | **8** | Physics-Prior Multi-Fidelity Tuner (`PriorBand` + `piBO` + `rigtune` Guard) | Upgrade `autopilot` / `doe_tuner` to 4-rung ASHA + `piBO` prior centered on `optimize.py` + `rigtune` accuracy/reasoning-budget check. | Tuned search finds verified optimal config in `<= 1/3` trial wall-time vs blind TPE on mocked/live runs. |
| **v4.0 Core** | **9** | Telemetry-CUPED, Paired Wilcoxon/Walsh HL & Anytime `mSPRT` | Attach pre/post telemetry to `test_runner`; replace `clock_normalize` with A/A-calibrated CUPED; add paired Wilcoxon + `mSPRT` + `ledger` `delta_iqr` CI drift. | A/A + injected clock-drift synthetic tests show `< 1%` false positive rate and zero bandwidth overcorrection. |
| **v4.0 Core** | **10** | Executable `kernel-evolve` Ratchet & 6-Stage Anti-Cheat | Build `evolve run` worktree driver, `diagnose` Amdahl ROI gate, 4-island MAP-Elites, `# ORION-EVOLVE-BLOCK` diffing, stream-sync & shape anti-cheat, Warm-L2 replay, and multi-arch occupancy. | Adversarial test suite blocks async-stream timer cheats, register spills, and shape overfitting automatically. |
| **v4.1 Ecosystem** | **11** | Open-Loop `bench-api` (Poisson/Gamma/Sweep/Multi-Turn) + OTel + `llama-swap` | Add `AIPerf` credit timing, `GuideLLM` RPS/SLO goodput sweep, prefix-cache isolation/multi-turn, OTel `gen_ai.*` + `/metrics` auto-escalation to `diagnose`, and `llama-swap` YAML export. | Local HTTP SSE + `/metrics` CI harness verifies open-loop SLO knees and `bench-api -> diagnose` auto-escalation. |
| **v4.1 Ecosystem** | **12** | Glass-Box `--events`, `--explain`, `--replay`, `orion_card.svg` & Community Registry | Build NDJSON `EventBus`, `--explain` counterfactual trace, `replay` (`verify-offline`/`re-run`/`what-if`), pure-stdlib `orion_card.{svg,md,json}`, `fit --quant-ladder`/`--plan-upgrade`, and signed `COMMUNITY_PRIOR` registry. | Zero-PII `privacy_audit.py` clean on all cards & registry exports; `replay --mode verify-offline` bit-exact. |

### 3.2 Explicit Anti-Goals ("Never Build")

1. **Never require `numpy`, `torch`, `optuna`, `botorch`, `ray`, `rich`, or `nvcc` in the core install.** Keep `core/` and `stats/` 100% Python `>=3.10` stdlib; expose heavier ML surrogates, forensics (`numpy`), and TUIs strictly as optional extras.
2. **Never ship silent vendor lookup tables impersonating measurements.** Ban P52/RTX 3090 fallbacks and `ok: True` fabricated probes; honest `UNKNOWN` / `INFERRED_PRIOR` bounds beat confident wrong numbers.
3. **Never replace Layer-0 physics priors with blind black-box HPO.** Always prune OOM/cliff states in `<10 ms` and anchor `PriorBand`/`piBO` on `optimize.py`.
4. **Never build a custom tensor inference engine, daemon router, web/Electron UI, or multi-node cluster scheduler.** `orion-opt-lab` is a single-node control plane, microscope, and statistical gate driving external engines.
5. **Never trust self-reported kernel pass flags or unsynchronized CUDA timers, and never conflate closed-loop concurrency with open-loop serving RPS SLOs.**
6. **Never auto-upload telemetry or unverified community hardware entries.** Keep community calibration strictly opt-in, offline-scrubbed, multi-trial throttle-gated, and tagged `COMMUNITY_PRIOR`.

---

## 4. Top External Repos & Papers to Adopt/Adapt

| Repo / Paper | Exact Mechanism to Steal | Target `orion_opt_lab` Module(s) |
|---|---|---|
| `ggml-org/llama.cpp` (`test-backend-ops`, `llama-bench`, `llama_params_fit`) | `test-backend-ops perf --output csv` for unknown-silicon `eta_q(B)` & correctness; `llama-bench -o json` backend/`--no-mmap` probing; `-DGGML_CPU_KLEIDIAI=ON`; `sm_120` NVFP4 | `probes/portable_gpu_probe.py`, `engines/llamacpp.py`, `workflows/fit.py` |
| `ikawrakow/ik_llama.cpp` | `-fmoe`, `-amb`, `-ot` hybrid regex, warning against `-rtr` on hybrid K-quant CUDA offload | `engines/llamacpp.py` (`ik_llamacpp` dialect) |
| `kyuz0/amd-strix-halo-toolboxes`, `halo-box/strix-llama.cpp`, `lemonade-sdk/llamacpp-rocm`, `ROCm/amdsmi`, `Umio-Yasuno/amdgpu_top` | `ttm.pages_limit`/`page_pool_size` checks, `--no-mmap` double-residency watch, `ROCBLAS_USE_HIPBLASLT=1` + `HSA_ENABLE_SDMA=0` + `rocWMMA` vs Mesa RADV arbitration, non-fork `amdsmi`/hwmon telemetry | `probes/amd_probe.py`, `probes/host_os.py`, `engines/llamacpp.py` |
| `vladkens/macmon` & `ml-explore/mlx-lm` | Non-root Apple `IOReport`/SMC CPU/GPU/ANE power & thermal pressure; `ioreg` + `iogpu.wired_limit_mb` + MLX zero-copy UMA adapter | `probes/apple_probe.py`, `engines/mlx_lm.py` |
| `nihui/vkpeak` & `krrishnarraj/clpeak` | Zero-SDK cross-vendor SPIR-V Vulkan & OpenCL compute/memory-bandwidth + cache-knee (`64 KiB..512 MiB` MALL/L2/SLC) microprobes | `probes/portable_gpu_probe.py` |
| `gpustack/gguf-parser-go` & `JangYS0/llm-vram-calc` | Pure-stdlib HTTP-Range remote GGUF inspection (`< 2 MiB` read) + multi-shard summation; DeepSeek MLA `(kv_lora_rank + qk_rope_head_dim)` KV + FA activation scratch + `mmproj` accounting | `core/artifact.py`, `core/physics/roofline.py`, `workflows/fit.py` |
| `AlexsJones/llmfit` | Dynamic quantization ladder (`Q8_0 -> IQ3_M`), 4-axis Fit Score, interactive Upgrade Planner (`--plan-upgrade`), optional TUI | `workflows/fit.py`, `cli.py` |
| `PriorBand` (NeurIPS 2023), `piBO` (ICLR 2022), `DyHPO`, `luinardi/hypermapper`, `Aagam-Bothara/rigtune` | `piBO` annealing prior centered on `optimize.py`; 3-way `PriorBand` + 4-rung ASHA; residual Gray-Box GP; feasibility constraint masking; reasoning-budget/accuracy parity guard | `workflows/autopilot.py`, `stats/doe.py` |
| `vllm-project/guidellm`, `ai-dynamo/aiperf`, OTel GenAI Semantic Conventions | Credit-gated open-loop Poisson/Gamma Timing Manager, auto `RPS_min..RPS_max` SLO goodput sweep, multi-turn prefix-cache stress, trace replay, `gen_ai.*` attributes | `workflows/bench_api.py`, `workflows/diagnose.py` |
| `karpathy/autoresearch`, `algorithmicsuperintelligence/openevolve`, `RightNow-AI/autokernel`, `ScalingIntelligence/KernelBench` / `SakanaAI/AI-CUDA-Engineer` | `program.md` git-worktree ratchet, `# ORION-EVOLVE-BLOCK` `SEARCH`/`REPLACE` diffs, multi-island MAP-Elites, Amdahl ROI stop rule, 6-stage harness, `cudaDeviceSynchronize()` stream-sync & shape-overfit anti-cheat (`fast_p`) | `workflows/kernel_evolve.py`, `cuda_microbench.py` |
| `CUPED` (Deng et al. 2013), `mSPRT` / Betting CS (Johari 2022; Waudby-Smith & Ramdas 2024), `bencherdev/bencher` | A/A-calibrated Telemetry-CUPED (`theta_AA`), anytime-valid unbounded sequential `mSPRT`, paired Wilcoxon + Walsh HL, longitudinal `delta_iqr` CI drift on `ledger` | `stats/gate.py`, `stats/ledger.py`, `test_runner.py` |
| `mostlygeek/llama-swap` & `fiveoutofnine/whatcanirun` | Verified `llama-swap` `config.yaml` export; shareable zero-dep SVG/MD hardware+benchmark cards with cryptographic replay command | `workflows/autopilot.py`, `core/cards.py`, `workflows/replay.py` |
