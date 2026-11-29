# `rooflab` CLI Reference

Run via either `rooflab <command>` (after `pip install -e .`) or zero-install `python3 -m rooflab <command>` (or `python3 -m orion_opt_lab <command>`). All core sizing, planning, fitting, probing, statistics, and ledger commands run in pure Python `>= 3.10` standard library with **zero `numpy` requirement**.

> Return to [README.md](../README.md) | [How `rooflab` Works](HOW_IT_WORKS.md) | [OCR Pipeline Guide](OCR_PIPELINE.md) | [Hardware Playbooks](HARDWARE_GUIDES.md) | [Orion P52 Case Study](ORION_P52_CASE_STUDY.md)

---

## Primary Cross-Hardware Workflow Commands

### `fit` -- Physics-Powered Model Fit Matrix (Local GGUFs, Remote `hf://`, or Catalog)
Evaluates placement (`FULL_GPU`, `FULL_UMA`, `HYBRID_MOE_CACHE`, `CPU_ONLY`, `OOM`), max safe context, predicted `pp512` and `tg` t/s, `% of Silicon Ceiling`, and recommended engine launch hints.

```bash
rooflab fit --profile auto
rooflab fit --models-dir /path/to/ggufs --profile strix-halo --engine llamacpp
rooflab fit --hf hf://Qwen/Qwen3-32B --hf hf://datalab-to/chandra-ocr-2 --profile rtx3090 --engine vllm
```

- `--models-dir DIR`: Scan a directory of local `.gguf` files (supports multi-shard `-00001-of-0000N.gguf` and `mmproj` projectors).
- `--hf URI`: Remote `hf://org/repo/file.gguf` (`< 2 MiB` HTTP `Range` read) or `hf://org/repo` (reads `config.json` + `model.safetensors.index.json` for vLLM/SGLang/MLX/VLM models); repeatable or comma-separated.
- `--engine {auto,llamacpp,vllm,sglang,ollama,mlx,openai-http}`: Emit launch hints for the target engine (default: `auto`).
- `--profile PROFILE`: Target profile (`auto`, `p52`, `rtx3090`, `strix-halo`, `apple`, `cpu`; default: `auto`).
- `--silicon-json PATH`: Override hardware discovery with a Layer-0 or Tier-B JSON profile.
- `--kv-dtype {q8_0,f16,q4_0}`: KV cache dtype (default: `q8_0`).
- `--json`, `--out PATH`: Print or save strict finite JSON (`allow_nan=False`).

---

### `doctor` -- Zero-Root System Pitfall Scanner
5-second read-only audit for hardware, kernel, and OS bottlenecks (`PASS` / `WARN` / `FAIL` / `UNKNOWN`). Never mutates privileged OS settings; prints copy-paste advisory fix commands only.

```bash
rooflab doctor
rooflab doctor --json --out doctor_report.json
```

- `--json`: Print strict finite JSON report (`allow_nan=False`) to stdout.
- `--out PATH`: Write doctor JSON report to `PATH`.

Checks include:
- **AMD UMA / Strix Halo:** `/sys/module/ttm/parameters/{pages_limit,page_pool_size}` (`< 50%` RAM cap check), DRM VRAM/GTT split (`card[0-9]*`), ACPI `platform_profile`, `--no-mmap` advisory.
- **NVIDIA Discrete (RTX 3090 / P52):** NVML `P2` memory clock clamp, GDDR6X junction temperature via `NVML_FI_DEV_MEMORY_TEMP` (Field `82`: `>= 95 C` WARN, `>= 105 C` FAIL), PCIe link gen/width, `BAR1` ReBAR aperture, baseline display VRAM.
- **Apple Silicon UMA:** `sysctl iogpu.wired_limit_mb` advisory and Metal vs. MLX guidance.
- **Host Linux Hygiene:** Active `SwapUsed` / `VmSwap`, CPU `scaling_governor`, `ulimit -c`, and `MemAvailable` headroom.

---

### `probe` -- Tier-A Discovery, Engine Listing & Tier-B Engine Auto-Calibrator
Discovers host hardware (`--detect-only`), lists available engines (`--list-engines`), or calibrates true attained bandwidth and per-quant efficiency via engine-native binaries (`--engine`).

```bash
rooflab probe --detect-only
rooflab probe --list-engines
rooflab probe --engine llamacpp --model /path/to/model.gguf --out silicon_profile_v4.json
```

- `--profile NAME`: Inspect a built-in reference profile (`orion-p52`, `rtx-3090`, `strix-halo-128g`, `yoga7-6800u`, `apple-silicon-uma`, `cpu-only`).
- `--detect-only`: Zero-load OS/sysfs/NVML/Metal discovery (safe while inference is running).
- `--bench-mem`: Idle-only host memory bandwidth microbenchmark.
- `--list-engines`: Detect all 6 adapters (`llamacpp`, `vllm`, `sglang`, `ollama`, `mlx`, `openai-http`) and capabilities.
- `--engine [NAME]`: Run Tier-B engine-native microprobes (`test-backend-ops perf -o CPY/MUL_MAT/FLASH_ATTN_EXT` + `llama-bench -o json`) and emit provenance-tagged `silicon_profile_v4.json` (`MEAS`/`B`). Defaults to `llamacpp`.
- `--test-backend-ops PATH`: Path to `test-backend-ops` binary or build directory.
- `--llama-bench PATH` / `--compare-llama-bench PATH`: Path to `llama-bench` binary or build directory (repeatable for Vulkan vs. ROCm A/B comparison).
- `--model PATH`: Optional `.gguf` model for `-lm none` vs. `mmap` comparison and `A/A` self-determinism check.
- `--backend LIST`: Explicit backend device(s) (e.g., `CUDA0,Vulkan0,CPU`).
- `--json [PATH]`, `--out PATH`: Print JSON or write to file.

---

### `autopilot` -- 1-Command Cross-Hardware Autonomous Optimizer
Runs Stage 0 discovery -> Stage 1 coupled physics plan (Top-K Pareto + bottleneck breakdown + 1-line "Why" per flag) -> optional Stage 1.5 physics-pruned Taguchi `L9` `--sweep` -> optional Stage 2 alternating `AB/BA` `--run-ab` gate with 20 Hz `MemoryWatch` + `VOID` breach protection -> Stage 3 artifacts (`autopilot_preset.ini`, `run_optimized.sh`, `engine_launch_<engine>.sh`, `autopilot_report.md`, `autopilot_summary.json`).

```bash
rooflab autopilot --model /path/to/model.gguf --profile auto --engine llamacpp --out-dir ./out
rooflab autopilot --hf hf://Qwen/Qwen3-32B --profile rtx3090 --engine vllm --out-dir ./out
rooflab autopilot --workload qwen36-35b-a3b --profile rtx3090 --engine vllm --plan-only --out-dir ./out
rooflab autopilot --model /path/to/model.gguf --drafter /path/to/draft.gguf \
  --llama-server /path/to/llama-server --sweep --run-ab --pairs 4 --out-dir ./out
```

- `--model PATH` / `--hf URI` / `--workload PRESET`: Target local `.gguf` file, remote `hf://` URI, or built-in preset (`qwen36-35b-a3b`, `gemma4-26b-a4b`, `lfm24b-a2b`, `inkling2-mini`, `gemma4-e2b`, `lfm3-1.7b`).
- `--drafter PATH`: Optional speculative drafter `.gguf`.
- `--llama-server PATH`: Path to `llama-server` (Stage 2 locates sibling `llama-bench` automatically for CLI A/B gates).
- `--orion-fork`: Emit Orion `llama.cpp` fork flags (`--moe-cache-mib`, `--spec-type`, `--spec-draft-n-max`); stock `llama-server` omits fork flags and uses `--draft-max` (default: off).
- `--profile NAME`: `auto`, `p52`, `rtx3090`, `strix-halo`, `apple`, or `cpu` (default: `auto`).
- `--silicon-json PATH`: Layer-0 / Tier-B JSON profile override.
- `--ctx N`, `--slots N`: Override context window and parallel serving slots (default: `1` slot).
- `--vram-cap MIB`, `--allow-swap`: Safety gate bounds; breaching VRAM, GTT, or swap triggers `VOID` and suppresses deltas.
- `--plan-only` (default) vs. `--run-ab`: Skip live GPU runs or execute alternating `AB/BA` gate (`--pairs N`, default `3`).
- `--sweep`: Enable physics-pruned Taguchi `L9` sweep (`doe_tuner`) centered on the Von-Neumann optimum.
- `--engine {auto,llamacpp,vllm,sglang,ollama,mlx,openai-http}`: Emit launch script and config snippet for target engine (rejects unsupported knobs honestly).
- `--out-dir DIR`, `--json`, `--quiet`: Output control.

---

### `bench-api` -- Universal OpenAI SSE Concurrency & Roofline Benchmark
Sweeps concurrency levels against any OpenAI-compatible HTTP endpoint (`llama-server`, `vLLM`, `SGLang`, `Ollama`, `MLX`, `TabbyAPI`) using persistent HTTP Keep-Alive + `TCP_NODELAY`, streams SSE chunks for burst-aware step-cycle `ITL p50/p95/p99`, `TTFT p50/p95`, per-stream and aggregate `t/s`, enforces cold vs. warm prompt cache hygiene (`--cache-mode`), polls live VRAM/GTT memory, and classifies the roofline bottleneck (`MEMORY_BW_BOUND`, `COMPUTE_BOUND`, `KV_OR_GRAPH_CLIFF`, `DISPATCH_OR_HOST_BOUND`).

```bash
rooflab bench-api --url http://127.0.0.1:8081/v1 --concurrency 1,2,4 --max-tokens 128 --cache-mode cold --out api_run.json
```

- `--url URL`: OpenAI-compatible base URL (default: `http://127.0.0.1:8081/v1`).
- `--model ID`: Optional model ID override (auto-detected via `GET /models` if omitted).
- `--concurrency LIST`: Comma-separated concurrency levels (default: `1,2,4`).
- `--max-tokens N`: Output tokens per request (default: `128`).
- `--rounds N`, `--warmup N`: Timed rounds per level and pre-sweep warmup count (default: `1`).
- `--cache-mode {cold,warm}`: `cold` prepends unique per-run salt across warmup/rounds and flags `PREFIX_CACHE_CONTAMINATED` if `TTFT p50` collapses across rounds; `warm` reuses exact prompts (default: `cold`).
- `--no-mem-poll`: Disable background NVML / AMD sysfs memory polling.
- `--json`, `--out PATH`: Print or save strict finite JSON report.

---

### `ocr-bench` -- Universal Lossless Multimodal/OCR Pipeline Benchmark & Quality Gate
Benchmarks OpenAI-compatible VLM/OCR servers (`vLLM`, `SGLang`, `llama.cpp`, `Ollama`, `MLX`) stage-by-stage (`render_ms`, `preprocess_ms`, `queue_wait_ms`, `gpu_idle_gap_ms`, `ttft_ms`, `decode_tps`, `step_cycle_ms`, `pages_per_min`), enforces live streaming repeat-loop abortion (`detect_repeat_loop`) and zero-loss parity gating (`compute_ocr_parity`: exact CER, WER, Exact Match, HTML/Markdown Table Match, LaTeX Math Block Match), and classifies runs into `MEMORY_BW_BOUND`, `VISION_PREFILL_BOUND`, `CPU_PREFETCH_STARVED`, `KV_OR_GRAPH_CLIFF`, `PARITY_FAIL`, or `SWAP_THRASH_VOID`. See [OCR_PIPELINE.md](OCR_PIPELINE.md).

```bash
rooflab ocr-bench --demo
rooflab ocr-bench --url http://127.0.0.1:8000/v1 --concurrency 1,2,4 --prefetch 4 --out base.json
rooflab ocr-bench --url http://127.0.0.1:8000/v1 --input ./scans --baseline-json base.json --max-cer-pct 0.0 --out cand.json
```

- `--url URL` (alias `--endpoint`): OpenAI-compatible base URL (default: `http://127.0.0.1:8081/v1`).
- `--model ID`: Optional model ID override (auto-detected via `GET /models` if omitted).
- `--input PATH`, `-i PATH`: PDF (uses `pypdfium2` if installed), image file, or image directory (`.png`/`.jpg`/`.webp`); omits to generate deterministic pure-stdlib synthetic PNG document pages.
- `--pages N`, `--width PX`, `--height PX`, `--dpi N`: Synthetic page count or max input pages (`4`), synthetic page size (`1024 x 1408`), and PDF render DPI (`144`).
- `--prompt-preset {chandra,markdown,html,latex}`, `--prompt TEXT`: Preset OCR prompt mode (default: `chandra`) or custom prompt override.
- `--concurrency LIST`, `--rounds N`, `--warmup N`: Concurrency levels (default: `1,2,4`), timed rounds (`1`), and pre-sweep warmup count (`0`).
- `--max-tokens N`, `--temperature F`, `--seed N`, `--timeout SEC`: Generation budget (`2048`), sampling temperature (`0.0`), base seed (`42`), and request timeout (`120.0`).
- `--prefetch N`: Bounded background `PrefetchPageQueue` worker pool size (`0` disables prefetch; default: `4`).
- `--trim-margins`, `--min-keep-margin-px N`, `--max-trim-ratio F`: Conservative lossless whitespace border crop when `PIL` is installed (`16` px kept, max `0.35` trim per axis).
- `--patch-align N`, `--pad-to-patch`: Vision patch tile size (`28` px) for `vision_tokens_est`, plus optional white-border padding to exact grid multiples.
- `--cache-mode {cold,warm}`: `cold` busts KV prefix cache per page and flags `PREFIX_CACHE_CONTAMINATED` if TTFT drops across rounds; `warm` reuses exact prompts (default: `cold`).
- `--no-loop-guard`, `--retry-on-loop`: Disable early repeat-loop abort guard, or retry once at `temperature=0.05` on loop abort.
- `--baseline PATH` (alias `--baseline-json`), `--max-cer-pct F`: Baseline JSON path for parity check and max allowed CER `%` (`0.0` default; exceeding emits `PARITY_FAIL` + `void=True` + exit code `2`).
- `--pid PID`, `--no-mem-poll`: Target server PID for `/proc/<pid>/status` `VmSwap` monitoring (`SWAP_THRASH_VOID`), or disable NVML/AMD sysfs polling.
- `--api-key KEY`, `--allow-insecure-http`: Optional Bearer token and non-loopback `http://` override (loopback allowed cleanly).
- `--demo`: Run deterministic RTX 3090 `chandra-ocr-2` Stock `C=1` vs. `MMFlash + Prefetch + C=4` simulation (`0.00%` CER).
- `--json`, `--out PATH`: Print strict finite JSON (`allow_nan=False`) or write atomically to `PATH`. Exits `2` whenever `void` is `true`.

---

### `compare` -- Schema-Aware Run Comparator & `VOID` Propagator
Auto-detects `bench-api`, `tier_b_probe`, `autopilot`, or paired `ab_gate` JSON reports, computes exact KPI deltas (`tg`, `pp`, `TTFT`, `TPOT`, `ITL p95`, `Peak VRAM`, `VmSwap`, `% of Silicon Ceiling`), computes Student-`t` and Hodges-Lehmann / Mann-Whitney U stats when sample arrays are present, and propagates **`VOID`** (returning exit code **`2`**) if either arm breached safety gates.

```bash
rooflab compare run_a.json run_b.json --label-a "Vulkan RADV" --label-b "ROCm HIP"
rooflab compare run_a.json run_b.json --md --out compare.md
```

- `run_a.json`, `run_b.json`: Paths to two `rooflab` / `orion-opt-lab` JSON reports.
- `--label-a TEXT`, `--label-b TEXT`: Optional display labels for Arm A and Arm B.
- `--md`: Render GitHub-flavored Markdown comparison table instead of ASCII box.
- `--json`: Print strict finite JSON report (`allow_nan=False`).
- `--out PATH`: Write report output to `PATH`. Exits `2` whenever `void` is `true`, `0` otherwise.

---

### `card` -- Zero-Dependency Pure-SVG Benchmark Scorecard
Generates a clean, publication-grade `880 x 440 px` colorblind-safe SVG scorecard (zero `matplotlib` or `numpy`) directly from any `bench-api`, `compare`, `autopilot`, `fit`, or `tier_b_probe` JSON report (displaying `MEAS/B` / `MEAS/A` / `EST` / `PRIOR` / `VOID` provenance badges).

```bash
rooflab card api_run.json --out scorecard.svg --theme light
rooflab card compare.json --out scorecard_dark.svg --title "Vulkan vs ROCm" --theme dark
```

- `report.json`: Path to a `bench-api`, `compare`, `autopilot`, `fit`, `tier_b_probe`, or `ab_gate` JSON file.
- `--out PATH`: Optional destination `.svg` file path (prints SVG XML to stdout if omitted).
- `--title TEXT`: Optional custom card header title.
- `--theme {light,dark}`: Scorecard color palette theme (default: `light`).

---

### `live` -- Realtime Physical Limits Visualizer (TUI & Offline Web Dashboard)
Displays real-time bus utilization (`VRAM BW`, `DDR4/RAM BW`, `PCIe`), latency decomposition (`L3 MoE CPU`, `L3 Attn+KV`, `L4 Kernel/Launch`, `L5 Spec`), swap alarms (`SWAP_THRASH_ALARM`), and rolling decode sparkline against your silicon roof using pure stdlib + zero-sudo `perf_event_open(2)` (`uncore_imc` + Intel `RAPL`), `NVML` PCIe/`nvidia-smi`, `/proc`, and engine `/metrics`.

```bash
rooflab live --demo --once
rooflab live --url http://127.0.0.1:8081 --profile silicon_profile_v4.json
rooflab live --web --demo --port 8765
```

- `--url URL` (alias `--endpoint`): Engine HTTP/HTTPS base URL (default: `http://127.0.0.1:8081`).
- `--web`: Launch offline single-file HTML5/Canvas SSE dashboard (bound strictly to `127.0.0.1` by default).
- `--host HOST`, `--port PORT`: Web bind host (`127.0.0.1`) and port (`8765`).
- `--interval SEC`: Sampling interval in seconds (default: `0.5`).
- `--profile PATH|NAME`: Optional `silicon_profile_v4.json` path or profile name for DDR4/roof normalization.
- `--demo`: Run deterministic Orion P52 `gemma4-26b-mtp` simulator (zero GPU/server required).
- `--once`, `--json-stream` (alias `--json`), `--no-color`, `--width N`: Print single frame, emit NDJSON `LiveFrame` stream, disable ANSI colors, or set TUI width (`72`).
- `--pid PID`, `--roof TPS`, `--open`: Target server PID for `/proc/<pid>/status` tracking, manual tok/s roof override, or browser launch.

---

### `explain` & `xray` -- 5-Layer Physical System Model & Residual X-Ray
Decomposes `L1` (Silicon & Bus Roofs) through `L5` (Speculation, 2D-Prefill & `KV` Crossover) and attributes measured-vs-modeled gaps across E2E `tok/s`, `ORION_LAYER_PROFILE=1` per-op JSONs, and live IMC/RAPL/NVML sensors. See [LAYER_MODEL.md](LAYER_MODEL.md).

```bash
rooflab explain --demo
rooflab xray --demo --measured-tps 28.8 --html xray_report.html
rooflab xray --model /path/to/model.gguf --profile profiles/orion_p52_v2.json --context-len 32768 --json
```

- `--demo`, `--preset NAME`: Built-in physical scenarios (`gemma4-26b-mtp`, `gemma4-e2b-mtp`, `lfm3-1.7b-dflash`, `rtx3090-llama3-8b`, `m4max-qwen-32b`).
- `--model PATH|URI`: Local `.gguf` model or remote `hf://` URI (inspected via `model_fit`).
- `--profile PATH|NAME`: `silicon_profile_v4.json` path or hardware profile name (`auto`, `p52`, `rtx3090`, `strix-halo`, `apple`, `m4max`).
- `--context-len N`, `--n-slots N`, `--prompt-len N`: Context length, concurrent slots, and 2D prefill prompt length (default: `512`).
- `--ngl N`, `--moe-cache-mib MIB`, `--no-cuda-graph`: Layer offload, MoE cache override, and CUDA-Graph flag.
- `--measured-tps F`, `--measured-ops-json JSON|PATH`: Observed decode `tok/s` and per-op bucket timings for residual decomposition.
- `--measured-ddr4-gbps F`, `--measured-pcie-gbps F`, `--measured-gpu-idle-ms F`, `--measured-moe-hit-rate F`, `--measured-j-per-tok F`: Direct hardware sensor overrides (`uncore_imc`, NVML PCIe, launch idle, MoE hit ratio, RAPL energy).
- `--html PATH`, `--json`, `--width N`: Atomic standalone dark-mode HTML+SVG report export, strict finite JSON (`allow_nan=False`), or terminal width (`74`).

---

## Deep Forensics, Physics Solvers & Gate Tools

### `diagnose` -- Top-Down L4 -> L0 MECE Triage & Residual Anomaly Detector
Consumes a Layer-0 silicon profile (`--silicon`) + `ORION_CUDA_PROFILE=2` trace (`--trace`), attributes every microsecond across `L4 -> L0` (MECE conservation `< 1e-3 us`), flags `MODEL_VALIDATED` vs. `CODE_FIX_BEATS_FLAGS` / `UNMODELED_FAULT` via NIS residual tests, and ranks ROI levers.

```bash
rooflab diagnose --silicon profiles/orion_p52_v2.json --trace cuda_profile.jsonl
```

Key flags: `--metrics`, `--moe-log`, `--mct1`, `--health-json`, `--live-health`, `--skip-warmup-evals`, `--eval-kind {auto,decode,prefill,all}`, `--quant-type`, `--instruction-roofline`, `--layer-dims`, `--apply-tail-wave`, `--free-vram-mib`, `--graph-vram-floor-mib`, `--strict-nis`, `--json`, `--out`.

---

### `optimize` -- Coupled 5-Layer Config & Online `K*(H_sem)` Optimizer
Jointly solves KV dtype, GPU MoE cache budget (calibrated on empirical `w4_s3fifo` MRC curves), CPU/GPU overlap, CUDA-Graph cliff avoidance, instruction roofline, and dynamic `K*(H_sem)` policy subject to VRAM/swap/KLD constraints.

```bash
rooflab optimize --silicon profiles/orion_p52_v2.json --workload qwen36-35b-a3b
rooflab optimize --silicon profiles/orion_p52_v2.json --model /path/to/model.gguf --ctx 32768 --out plan.json
```

Key flags: `--silicon` (required), `--model`, `--workload`, `--mrc`, `--trace`, `--alpha-curve`, `--alpha`, `--kld-audit`, `--vram-budget-mib`, `--ctx`, `--parallel`, `--horizon-sec`, `--draft-kind`, `--shared-expert`, `--quant-type`, `--no-instruction-roofline`, `--layer-dims`, `--no-tail-wave`, `--desktop-vram-mib`, `--graph-vram-floor-mib`, `--no-avoid-graph-cliff`, `--json`, `--out`.

---

### `inspect` -- Read-Only Weight-Space Forensic GGUF Inspector
Zero-VRAM `mmap` inspection of `.gguf` v2/v3 headers and tensors: entropy, `DFloat11`/`ZipNN` compression bounds, outlier kurtosis, sampled SVD `r95`, MoE router skew, and kernel pitfall flags.

```bash
rooflab inspect /path/to/model.gguf --json model_inspect.json --md model_inspect.md
```

Flags: `--max-tensors N` (default `16`), `--sample-bytes N` (default `262144`), `--quiet`.

---

### `stats` -- Statistical Gate, Balanced Schedules & Noise Calibration
- `rooflab stats ab --off "10.80,10.85,10.84" --on "12.40,12.50,12.48" [--orders AB,BA,AB] [--lower-is-better] [--noise-floor F] [--md]`
- `rooflab stats schedule --pairs 4 --start-with AB`
- `rooflab stats position-bias --deltas "..." --orders "AB,BA,BA,AB"`
- `rooflab stats aa --values "24.10,24.02,24.18,24.08,24.15,24.05"`
- `rooflab stats adapt --off "..." --on "..." --target-stdrel 0.5 --min-pairs 3 --max-pairs 10`
- `rooflab stats telemetry` (zero-load CPU/GPU clock & temp snapshot)
- `rooflab stats wait-cool --max-temp 80 --max-gpu-temp 72 --max-wait 45`
- `rooflab stats bin-hash /path/to/binary`

---

### `ledger` -- SHA-256 Hash-Chained Experiment Ledger
- `rooflab ledger verify ledger/orion_runs.chained.jsonl --min-entries 87 --expect-head 26c737cd8fc7d88f3d5830adabd4a20f5a3931ce1f1dc08d15f994f1f5382c40`
- `rooflab ledger export-md ledger/orion_runs.chained.jsonl --out ledger/LEDGER.md`
- `rooflab ledger append ledger/orion_runs.chained.jsonl --slice-id ... --model ... --hypothesis ... --kill-switch ... --verdict KEPT --ab-won 6 --ab-total 6 --parity BIT_EXACT`
- `rooflab ledger import-legacy SRC DST [--force]`

---

### `hw-probe` -- Layer-0 CUDA + CPU Silicon System Identification
Compiles and runs `csrc/orion_hw_probe.cu` (or `--cpu-only`) to measure IMC scaling, PCIe `alpha + size/beta`, contention (`k_cpu_dma`, `k_dma_cpu`), CUDA-Graph vs. stream LogGP bubbles, L2-vs-VRAM bandwidth, and Probe 6 shared-TDP thermal coupling, or inspects an existing profile JSON.

```bash
rooflab hw-probe --from-json profiles/orion_p52_v2.json
rooflab hw-probe --out my_host_v2.json --emit-vn-profile
```

---

### `vn-plan` (alias `framework-plan`) -- Universal Von-Neumann Placement Planner
Analytic memory-tier placement and regime planner across discrete and unified memory profiles.

```bash
rooflab vn-plan --workload qwen36-35b-a3b --profile all
rooflab vn-plan --model /path/to/model.gguf --profile strix-halo-128g --ctx 65536
```

---

### `export-patches` -- PII-Free `llama.cpp` Patch & Kill-Switch Exporter
Exports tracked diffs and untracked new files grouped by subsystem (`01_cuda_kernels.patch`..`06_misc.patch`) with SHA-256 checksums and detected `ORION_*` kill-switches without mutating the target git index.

```bash
rooflab export-patches --repo /path/to/llama.cpp --out ./patches --base e300919
```

---

### Specialized Research Primitives (`predict`, `auto-plan`, `gate`, `test-shard`, `perf`, `doe`, `domain`, `cuda-bench`, `evolve`, `bubble-trace`, `dag-solve`, `cache-replay`, `spec-control`, `wave`)

| Command | Purpose | Example |
|---|---|---|
| `predict` | Compare `B=1` roofline ceilings across built-in profiles from `inspect` JSON | `rooflab predict --inspect model.json --profiles orion-p52,rtx-3090,strix-halo-128g` |
| `auto-plan` | Generate per-model `.orionplan.json` sidecar and `models.ini` stanza | `rooflab auto-plan model.gguf --profile auto --ini` |
| `gate` | End-to-end binary hash, host quiescence (`VOID_NOISE`), native zero-sudo `perf_event_open(2)`, observer-overhead check, `AB/BA/BA/AB`, parity, `majflt`, and stats gate | `rooflab gate --label M6 --kill-switch ORION_DISABLE_M6_Q40_MMVQ --cmd "..." --check-parity` |
| `test-shard` | Parallel crash-isolated `test-backend-ops` runner (`CPU` sharded, `GPU` serial) | `rooflab test-shard ./build/bin/test-backend-ops --backend CPU --workers 6` |
| `perf` | `perf stat` / native `PerfEventOpenCollector` (`uncore_imc`, `power` RAPL) / host quiescence, funnel config, `context-ladder`, `prefill-sweep`, `page-cache`, `majflt` | `rooflab perf page-cache --model-gib 19.5 --strict` |
| `doe` | Morris OAT screening and Taguchi `L4/L8/L9/L16` plans | `rooflab doe taguchi --preset strix-halo-uma` |
| `domain` | Domain prompt suites (`code_edit`, `german_prose`, `json_agent`, `long_rag`) & self-distillation | `rooflab domain list` |
| `cuda-bench` | Export `orion_nvbench_lite.cuh`, compute `sm_61`/`sm_86` occupancy, parse `ptxas -v` | `rooflab cuda-bench occ --regs 64 --threads 128 --arch sm_61` |
| `evolve` | MAP-Elites kernel evolution archive (`init`, `record`, `select`, `status`) | `rooflab evolve status archive.json` |
| `bubble-trace` | Law 1 parser turning `ORION_CUDA_PROFILE=2` JSONL into 7 critical-path bubble classes | `rooflab bubble-trace cuda_profile.jsonl` |
| `dag-solve` | Laws 2-3 coupled Max-Plus hybrid step + KV scan solver | `rooflab dag-solve --silicon profiles/orion_p52_v2.json --gpu-mib 1800 --cpu-mib 900` |
| `cache-replay` | Law 4 `R_min^eff` break-even calculator and `(layer_id, expert_id)` MoE cache replay | `rooflab cache-replay --silicon profiles/orion_p52_v2.json --slots 64` |
| `spec-control` | Law 5 exact Renewal-Reward optimal draft depth `K*` | `rooflab spec-control --alpha 0.85 --t-verify-base 12.0 --t-draft-step 2.0` |
| `wave` | Inspect queued optimization wave manifests | `rooflab wave show waves/wave2_w_phase.json` |
