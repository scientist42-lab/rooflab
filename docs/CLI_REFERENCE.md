# `rooflab` CLI Reference

Run via either `rooflab <command>` (after `pip install -e .`) or zero-install `python3 -m rooflab <command>`. All core sizing, planning, fitting, probing, statistics, and ledger commands run in pure Python `>= 3.10` standard library with **zero `numpy` requirement**.

> Return to [README.md](../README.md) | [How `rooflab` Works](HOW_IT_WORKS.md) | [OCR Pipeline Guide](OCR_PIPELINE.md) | [Hardware Playbooks](HARDWARE_GUIDES.md) | [ThinkPad P52 Case Study](THINKPAD_P52_CASE_STUDY.md)

---

## Primary Cross-Hardware Workflow Commands

### `cmd` & `run` -- Turnkey GGUF Launch Generator & Safe Runner (Stock & Patched `llama.cpp`)
Reads any local GGUF v2/v3 header in `< 0.1s` (`0 MiB` VRAM, pure stdlib `struct`), detects host GPU/VRAM/architecture, detects Lazy-PLE (`per_layer_token_embd.weight`) and 1L-MTP (`blk.40.*` / `qwen4exp` / `nextn_predict_layers`) models, warns on NVIDIA P2 memory clock clamp or VRAM overflow, and emits an immediately copy-pasteable `llama-server` command with a 1-line rationale per flag.

```bash
rooflab cmd /path/to/model.gguf
rooflab run --list-recipes
rooflab run --recipe qwen4-35b-24gb /path/to/model.gguf --ple /path/to/engram-Q8_0.gguf_file --dry-run
rooflab run --config configs/models/gemma-4-26b-a4b.ini --section gemma4-26b-24gb-mtp /path/to/model.gguf --draft /path/to/drafter.gguf --bin ./llama-server --exec
```

- `model`: Path to local `.gguf` file (auto-discovers multi-shard `-00001-of-0000N.gguf` siblings; optional with `--list-recipes` or `--config` carrying `model = ...`).
- `--recipe ID`: Apply a built-in verified model/VRAM recipe across `16 / 24 / 32 / 128 GB` (`qwen4-35b-24gb`, `gemma4-26b-24gb-mtp`, `qwen36-35b-128gb-uma`, etc.).
- `--list-recipes`: Print all built-in recipes (text table or `--json`) and exit.
- `--config PATH`, `--section NAME`: Load launch settings from a standard `llama-server` `.ini` config file (`configs/models/*.ini`).
- `--draft PATH`: Attach an optional lossless external speculative drafter GGUF (`-md`, `-ngld 99`).
- `--ple PATH`: Attach an optional higher-precision `Q8_0` or `BF16` per-layer embedding/engram shard (`--ple`) in host RAM (`0` extra GPU VRAM).
- `--bin PATH`: Path to `llama-server` binary (checked before execution when `--exec` is set).
- `--ctx N`: Override context window length (default: recipe or auto-selected within VRAM and native context limits).
- `--host HOST`, `--port PORT`: Server bind host and port (defaults: `127.0.0.1`, `8080`).
- `--profile PROFILE`: Target hardware profile (`auto`, `rtx3090`, `rtx4090`, `rtx5090`, `sm_90`, `p52`, `strix-halo`, `apple`, `cpu`, or silicon JSON path; default: `auto`).
- `--kv-dtype {q8_0,f16,q4_0}`: KV cache dtype (default: recipe or `q8_0`).
- `--dry-run`: Print command and rationale without executing (safe default on both `cmd` and `run`).
- `--exec`: Execute `llama-server` via `subprocess` after verifying `--bin` exists.
- `--json`: Print strict finite JSON launch plan (`allow_nan=False`).

---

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
- `--profile PROFILE`: Target profile (`auto`, `p52`, `rtx3090`, `rtx4090`, `rtx5090`, `strix-halo`, `apple`, `cpu`; default: `auto`).
- `--silicon-json PATH`: Override hardware discovery with a Layer-0 or Tier-B JSON profile.
- `--kv-dtype {q8_0,f16,q4_0}`: KV cache dtype (default: `q8_0`).
- `--deep`: Include ~2s byte-weighted quantized-tensor GGUF Shannon-entropy Go/No-Go, MMVQ->MMQ crossover, and `B=1/8/16` PCIe D2H table.
- `--json`, `--out PATH`: Print or save strict finite JSON (`allow_nan=False`).

---

### `doctor` -- Zero-Root System Pitfall Scanner
5-second read-only audit for hardware, kernel, and OS bottlenecks (`PASS` / `WARN` / `FAIL` / `UNKNOWN`). Never mutates privileged OS settings; prints copy-paste advisory fix commands only.

```bash
rooflab doctor
rooflab doctor --check-flag ORION_SPEC_CONF_DYNK=1 --kv-dtype q4_0 --calibration-ledger cal.jsonl --json --out doctor_report.json
```

- `--check-flag FLAG`: Screen a proposed inference CLI flag/env setting against the `33`-entry disproven optimization registry (repeatable).
- `--kv-dtype DTYPE`: Screen a proposed KV cache dtype against the falsification registry.
- `--proposal TEXT`: Screen a free-text optimization hypothesis against the falsification registry.
- `--calibration-ledger PATH`: Include roofline prediction calibration MAPE health check from a JSONL calibration ledger.
- `--json`: Print strict finite JSON report (`allow_nan=False`) to stdout.
- `--out PATH`: Write doctor JSON report to `PATH`.

Checks include:
- **AMD UMA / Strix Halo:** `/sys/module/ttm/parameters/{pages_limit,page_pool_size}` (`< 50%` RAM cap check), DRM VRAM/GTT split (`card[0-9]*`), ACPI `platform_profile`, `--no-mmap` advisory.
- **NVIDIA Discrete (RTX 3090 / P52):** NVML `P2` memory clock clamp, GDDR6X junction temperature via `NVML_FI_DEV_MEMORY_TEMP` (Field `82`: `>= 95 C` WARN, `>= 105 C` FAIL), PCIe link gen/width, `BAR1` ReBAR aperture, baseline display VRAM.
- **Apple Silicon UMA:** `sysctl iogpu.wired_limit_mb` advisory and Metal vs. MLX guidance.
- **Host Linux Hygiene:** Active `SwapUsed` / `VmSwap`, CPU `scaling_governor`, `ulimit -c`, and `MemAvailable` headroom.

---

### `probe` -- Tier-A Discovery, Engine Listing, Tier-B Engine Auto-Calibrator & Community Submission
Discovers host hardware (`--detect-only`), lists available engines (`--list-engines`), calibrates true attained bandwidth and per-quant efficiency via engine-native binaries (`--engine`), or generates a privacy-scrubbed 1-click GitHub Hardware Profile submission URL (`--submit-url`).

```bash
rooflab probe --detect-only
rooflab probe --detect-only --submit-url
rooflab probe --list-engines
rooflab probe --engine llamacpp --model /path/to/model.gguf --out silicon_profile_v4.json
```

- `--submit-url`: Generate a privacy-scrubbed receipt (redacting GPU UUIDs, usernames, local paths, and private IPs) and a prefilled 1-click GitHub Hardware Profile issue URL without making network requests.
- `--open-browser`: Optional flag with `--submit-url` to open the generated submission URL in the default browser.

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
- `--orion-fork`: Emit `rooflab` `llama.cpp` patchset flags (`--moe-cache-mib`, `--spec-type`, `--spec-draft-n-max`); stock `llama-server` omits patchset flags and uses `--draft-max` (default: off).
- `--profile NAME`: `auto`, `p52`, `rtx3090`, `strix-halo`, `apple`, or `cpu` (default: `auto`).
- `--silicon-json PATH`: Layer-0 / Tier-B JSON profile override.
- `--layer-probe PATH`, `--atlas PATH`: Re-anchor GPU STREAM ceiling and targets from live `layer-probe` or multi-arch Hardware Atlas JSON (`stream_100pct_tps`, `target_95pct_tps`, `measured_stream_pct`, `gap_to_95pct_us`, `headroom_status`).
- `--ctx N`, `--slots N`: Override context window and parallel serving slots (default: `1` slot).
- `--vram-cap MIB`, `--allow-swap`: Safety gate bounds; breaching VRAM, GTT, or swap triggers `VOID` and suppresses deltas.
- `--plan-only` (default) vs. `--run-ab`: Skip live GPU runs or execute alternating `AB/BA` gate (`--pairs N`, default `3`).
- `--sweep`: Enable physics-pruned Taguchi `L9` sweep (`doe_tuner`) centered on the Von-Neumann optimum.
- `--engine {auto,llamacpp,vllm,sglang,ollama,mlx,openai-http}`: Emit launch script and config snippet for target engine (rejects unsupported knobs honestly).
- `--out-dir DIR`, `--json`, `--quiet`: Output control.

---

### `bench-api` -- Universal OpenAI SSE Concurrency & Roofline Benchmark
Sweeps concurrency levels against any OpenAI-compatible HTTP endpoint (`llama-server`, `vLLM`, `SGLang`, `Ollama`, `MLX`, `TabbyAPI`) using persistent HTTP Keep-Alive + `TCP_NODELAY`, streams SSE chunks for burst-aware step-cycle `ITL p50/p95/p99`, `TTFT p50/p95`, per-stream and aggregate `t/s`, enforces cold vs. warm prompt cache hygiene (`--cache-mode`, `--cold-salt`), records per-request prompt/output SHA-256 parity digests for `rooflab compare`, polls live VRAM/GTT memory, and classifies the roofline bottleneck (`MEMORY_BW_BOUND`, `COMPUTE_BOUND`, `KV_OR_GRAPH_CLIFF`, `DISPATCH_OR_HOST_BOUND`).

```bash
rooflab bench-api --url http://127.0.0.1:8081/v1 --concurrency 1,2,4 --max-tokens 128 --cache-mode cold --out api_run.json
rooflab bench-api --url http://127.0.0.1:30000/v1 --prompts-file prompts.jsonl --prompt-queue --concurrency 1,2,4,8,8,4,2,1 --rounds 1 --cache-mode cold-frozen --record-outputs --out sglang_arm.json
```

- `--url URL`: OpenAI-compatible base URL (default: `http://127.0.0.1:8081/v1`).
- `--model ID`: Optional model ID override (auto-detected via `GET /models` if omitted).
- `--concurrency LIST`: Comma-separated concurrency schedule executed in exact order (supports mirrored sweeps like `1,2,4,8,8,4,2,1`, pooling repeated passes per `C` in `levels` while keeping every ordered pass in `sweep_passes`; default: `1,2,4`).
- `--max-tokens N`: Output tokens per request (default: `128`).
- `--rounds N`, `--warmup N`: Timed rounds per concurrency step and pre-sweep warmup count (default: `1`).
- `--prompts-file PATH`: Load frozen benchmark prompts from `.json` (list or `{"prompts": [...]}`), `.jsonl`, or `.txt` (one prompt per line).
- `--prompt-queue`: Run the entire prompt list per pass under client concurrency cap `C` (instead of `rounds * C` requests) so every concurrency level evaluates the exact same prompt set.
- `--temperature F`, `--seed N`: Sampling temperature (default: `0.0`) and base request seed (default: `42`).
- `--cache-mode {cold,cold-frozen,warm}`: `cold` prepends a per-run salt (random unless `--cold-salt` is set) and runs the `PREFIX_CACHE_CONTAMINATED` TTFT collapse guard; `cold-frozen` sends unmodified frozen prompts (for servers with prefix/radix caching disabled, e.g. SGLang `--disable-radix-cache`) while keeping `PREFIX_CACHE_CONTAMINATED` active; `warm` reuses exact prompts intentionally (default: `cold`).
- `--cold-salt TEXT`: Explicit deterministic salt (`1..64` chars `[A-Za-z0-9._:-]`) for `--cache-mode cold` so two A/B lanes receive bit-identical salted prompts while still busting active prefix/radix caches.
- `--record-outputs`: Include generated output text (up to `16 KiB` per request) alongside default per-request `prompt_sha256` / `output_sha256` digests so `rooflab compare` can report `first_diff_char` and diff snippets on mismatches.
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

- `run_a.json`, `run_b.json`: Paths to two `rooflab` JSON reports.
- `--label-a TEXT`, `--label-b TEXT`: Optional display labels for Arm A and Arm B.
- `--md`: Render GitHub-flavored Markdown comparison table instead of ASCII box.
- `--json`: Print strict finite JSON report (`allow_nan=False`).
- `--out PATH`: Write report output to `PATH`. Exits `2` whenever `void` is `true`, `0` otherwise.

---

### `card` -- Zero-Dependency Pure-SVG & Shareable Markdown Benchmark Scorecard
Generates either a publication-grade `880 x 440 px` colorblind-safe SVG scorecard (zero `matplotlib` or `numpy`) or a copy-paste-ready Markdown proof card (`--md`, for Hugging Face Model Cards, GitHub READMEs, or benchmark posts) directly from any `bench-api`, `compare`, `autopilot`, `fit`, or `tier_b_probe` JSON report (displaying `MEAS/B` / `MEAS/A` / `EST` / `PRIOR` / `VOID` provenance badges).

```bash
rooflab card api_run.json --out scorecard.svg --theme light
rooflab card compare.json --out scorecard_dark.svg --title "Vulkan vs ROCm" --theme dark
rooflab card compare.json --md --out scorecard.md --command "uvx rooflab compare a.json b.json"
```

- `report.json`: Path to a `bench-api`, `compare`, `autopilot`, `fit`, `tier_b_probe`, or `ab_gate` JSON file.
- `--out PATH`: Optional destination `.svg` (or `.md` with `--md`) file path (prints to stdout if omitted).
- `--title TEXT`: Optional custom card header title.
- `--theme {light,dark}`: SVG scorecard color palette theme (default: `light`).
- `--md`: Render a shareable GitHub/Hugging Face Markdown proof card instead of SVG.
- `--command TEXT`: Optional reproduce CLI string included in the `--md` footer.
- `--image-url URL`: Optional SVG/PNG URL or relative image path embedded at the top of the `--md` output.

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
- `--demo`: Run deterministic ThinkPad P52 `gemma4-26b-mtp` simulator (zero GPU/server required).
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

### `stats` -- Statistical Gate, Balanced Schedules, Spec Decomposition, Non-Inferiority & Noise Calibration
- `rooflab stats ab --off "10.80,10.85,10.84" --on "12.40,12.50,12.48" [--orders AB,BA,AB] [--lower-is-better] [--noise-floor F] [--release-policy] [--md]`
- `rooflab stats spec-decompose --step-ms "10.0,10.05" --accepted "3.5,3.4,1.8,1.9" [--domains code,code,prose,prose] [--measured-tps 345.0 --validate-domain code --strict]`
- `rooflab stats non-inferiority --n-total 400 --n-stock-only 1 --n-cand-only 2 --margin-pp 1.0 [--strict]` (or `--stock-correct 1,1,0,... --cand-correct 1,1,1,...`)
- `rooflab stats schedule --pairs 4 --start-with AB`
- `rooflab stats position-bias --deltas "..." --orders "AB,BA,BA,AB"`
- `rooflab stats aa --values "24.10,24.02,24.18,24.08,24.15,24.05"`
- `rooflab stats adapt --off "..." --on "..." --target-stdrel 0.5 --min-pairs 3 --max-pairs 10`
- `rooflab stats telemetry` (zero-load CPU/GPU clock & temp snapshot)
- `rooflab stats wait-cool --max-temp 80 --max-gpu-temp 72 --max-wait 45`
- `rooflab stats bin-hash /path/to/binary`

---

### `ledger` -- SHA-256 Hash-Chained Experiment Ledger
- `rooflab ledger verify ledger/orion_runs.chained.jsonl --min-entries 92 --expect-head d10456075aa49e339146e8bf33c6277d3ed190fcdabf4293df8231ef9c6fd6dc`
- `rooflab ledger export-md ledger/orion_runs.chained.jsonl --out ledger/LEDGER.md`
- `rooflab ledger append ledger/orion_runs.chained.jsonl --slice-id ... --model ... --hypothesis ... --kill-switch ... --verdict KEPT --ab-won 6 --ab-total 6 --parity BIT_EXACT`
- `rooflab ledger import-legacy SRC DST [--force]`

---

### `discover` -- Inside-Out 5-Layer Opportunity Scanner & NO-GO Feedback Loop
Audits Layer 0 (registers/SASS), Layer 1 (L1/SMEM carveout & K-tail), Layer 2 (L2 pinning & fusion), Layer 3 (VRAM/18B Q4_0 SoA-128, Shannon entropy, `lm_head` pruning, P2 clock/TDP), and Layer 4 (PCIe D2H GPU sampling & speculative `K*`/tree-verify ROI) cleanly on CPU, ranking `GO` / `PROBE_REQUIRED` / `NO-GO` opportunities by `us/tok` savings with falsifiable stop thresholds and a structured `nogo_feedback_loop` (`HARD_PHYSICS`, `REGIME_BOUND`, `DEPENDENCY_BLOCKED`, `IMPLEMENTATION_BUG`).

```bash
rooflab discover --atlas profiles/layer_probe_atlas_v3.json --arch sm_86 --workload Gemma-4-26B-A4B
rooflab discover --atlas profiles/layer_probe_atlas_v3.json --fit fit.json --doctor doctor.json --bubble-trace trace_report.json --md --out discover.json
rooflab discover --recheck-nogos prev_discover.json --baseline-us 3200 --resolved-blockers aos_18b_q40,k_tail
```

- `--atlas PATH`: Multi-arch Hardware Atlas (`profiles/layer_probe_atlas_v3.json`, `profiles/rtx_trilogy_atlas_v3.json`, `profiles/hbm_datacenter_atlas_v3.json`, `profiles/blackwell_workstation_atlas_v3.json`) or single `layer-probe` JSON (`probe_vector` auto-parsed).
- `--fit PATH`, `--doctor PATH`, `--gguf PATH`, `--lm-head-audit PATH`: Optional fit/doctor JSONs, read-only `.gguf`, or `lm_head` CPU block-skip audit JSON.
- `--bubble-trace PATH`, `--trace-bytes-read BYTES`, `--fit-active-bytes BYTES`: Run the `trace_bytes_read >= 0.95 * fit_active_bytes` profiler integrity guard (`report["trace_integrity"]` & `report["measured_ceiling"]`), emitting `trace_bytes_underreport_warning = true` + `trace_to_fit_bytes_ratio` whenever super-fusion profiler logs under-count active weights (auto-deriving `fit_active_bytes` from `--fit`/`--gguf`/`--workload` `active_weight_mib` when omitted).
- `--measured-tps F`, `--measured-us F`, `--stream-gbps F`, `--speculative`: Anchor `stream_100pct_tps`, `target_95pct_tps`, `measured_stream_pct`, `gap_to_95pct_us`, and `headroom_status` (`AT_SILICON_WALL` / `PUSH_FURTHER` / `MASSIVE_HEADROOM`) against live STREAM bandwidth and `fit` active bytes.
- `--recheck-nogos [PREV_JSON]`, `--prev-t-tok-us F`, `--resolved-blockers LIST`: Re-evaluate logged `NO-GO`s after an optimization iteration and promote unlocked `RECHECK_PROMOTED` items.
- `--md`, `--json`, `--out PATH`: Print Markdown table, print strict JSON, or write JSON atomically.

---

### `falsifications` -- Machine-Readable Disproven Optimization Guard (`33` Paths)
Lists and screens proposed CLI flags, KV dtypes, CUDA cache ops, entropy savings, or optimization hypotheses against the empirically disproven optimization registry (`rooflab/known_falsifications.json`, currently **`33` disproven paths** including `ORION_SPEC_CONF_DYNK=1`, uncoalesced `ld.global.cg` on `sm_86 Q4_0 SoA-128`, `ZipServ`/`DFloat11` on 3/4-bit GGUFs, exact Cauchy-Schwarz/SVD `lm_head` pruning, per-CTA `RMSNorm->Q8_1` GEMV prologues, and `IQ3_S SwiGLU` SMEM-LUT staging).

```bash
rooflab falsifications list
rooflab falsifications list --category cuda_kernel --json
rooflab falsifications check --flag ORION_SPEC_CONF_DYNK=1 --strict
rooflab falsifications check --cache-op __ldcg --proposal "sm_86 Q4_0 SoA-128 kernel" --strict
rooflab falsifications check --proposal "Replicate RMS_NORM->Q8_1 in per-CTA GEMV prologue" --json
```

- `list`: `--category NAME`, `--registry PATH`, `--json` (renders `<= 78`-col pure ASCII by default).
- `check`: `--flag FLAG` (repeatable), `--kv-dtype DTYPE`, `--cache-op OP`, `--proposal TEXT`, `--realistic-saving PCT`, `--category NAME`, `--registry PATH`, `--strict` (exits `2` on any disproven match), `--json`.

---

### `calibration` -- Roofline Prediction vs. Measurement MAPE Ledger
Tracks `predicted_us vs measured_us` pairs in an append-only JSONL ledger and reports global, per-hardware, and per-operation MAPE, median APE, signed bias, and empirical calibration scale factors.

```bash
rooflab calibration add cal.jsonl --model gemma4-26b --predicted-us 3610 --measured-us 3648 --quant Q4_0 --hardware rtx3090 --op decode_step --batch 1
rooflab calibration report cal.jsonl
rooflab calibration report cal.jsonl --json --out cal_summary.json
```

- `add PATH`: `--model NAME`, `--predicted-us F`, `--measured-us F` (required), plus optional `--quant`, `--hardware`, `--op`, `--batch N`, `--notes TEXT`.
- `report PATH`: `--json`, `--out PATH` (renders `<= 78`-col pure ASCII by default).

---

### `bubble-trace` -- Law 1 Zero-Sync Trace Parser & Trace-Bytes Integrity Guard
Parses `ORION_CUDA_PROFILE=2` async event JSONL traces into exact resource-domain conservation, 7-class critical-path bubbles (`B_sync`, `B_launch`, `B_bus_cont`, `B_thermal`, `B_mem_hyst`, `B_mispredict`, `B_unattr`), and optional `trace_bytes_read >= 0.95 * fit_active_bytes` super-fusion byte-accounting checks (filtering sparse `GET_ROWS`/`SET_ROWS` table ops so phantom lookups cannot mask fused under-counts).

```bash
rooflab bubble-trace cuda_profile.jsonl
rooflab bubble-trace cuda_profile.jsonl --fit-active-bytes 1700000000 --json --out trace_report.json
rooflab bubble-trace cuda_profile.jsonl --fit-active-mib 1621.25 --trace-bytes-read 1560000000 --json
```

- `trace`: Path to `ORION_CUDA_PROFILE=2` JSONL trace file.
- `--top-k N`: Number of top critical-path ops to report (default: `5`).
- `--fit-active-bytes BYTES` / `--fit-active-mib MIB`: Static per-token active weight bytes (or MiB) from `rooflab fit`; flags `trace_bytes_underreport_warning = true` + `trace_to_fit_bytes_ratio` whenever `trace_bytes_read < 0.95 * fit_active_bytes`.
- `--trace-bytes-read BYTES`: Optional explicit observed per-token trace bytes override.
- `--json`, `--out PATH`: Print strict JSON or write to file (`<= 74`-col ASCII box by default).

---

### `report` -- Unified Hardware Doctor + Model Fit + Inside-Out 5-Layer Discover Report
Runs `doctor`, `fit`, and `discover` (enabled by default; pass `--no-discover` to opt out) in one command.

```bash
rooflab report --profile auto --md
rooflab report --atlas profiles/layer_probe_atlas_v3.json --json --out full_report.json
```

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

### Telemetry, Conservation & Audit Gates (`sensors`, `valleys`, `step-audit`, `hw-model`, `trace-audit`, `audit-fleet`, `parity-gate`, `engine-compare`, `shootout`, `drafter-audit`, `contract-smoke`, `negctl`)

| Command | Purpose | Example |
|---|---|---|
| `sensors` | Read-only NVML energy/clock/PCIe + Linux AER/RAPL/`schedstat`/`VmSwap`/`majflt` hardware probe | `rooflab sensors --json` |
| `valleys` | Time-resolved bandwidth valley, `<1.0%` conservation, and tail-wave utilization audit | `rooflab valleys step_profile.json --strict` |
| `step-audit` | Live in-graph `%%globaltimer` per-step bandwidth conservation audit & `--diff` fusion/BW cliff detector | `rooflab step-audit trace.json --out-md report.md` |
| `hw-model` | Inspect, validate, and audit the 6-layer multi-silicon Hardware Information Model (`list`, `show`, `roofs`, `gaps`, `validate`, `export-md`) | `rooflab hw-model validate` |
| `trace-audit` | Audit profiler JSONL traces against STREAM bandwidth ceilings and `<1.0%` time conservation | `rooflab trace-audit trace.jsonl --stream-gbps 883.4 --strict` |
| `audit-fleet` | Multi-model fleet release gate checking utilization, residual, KL/top-1 parity, A/B stats, and bus hygiene | `rooflab audit-fleet fleet.json --require-all-gates --strict` |
| `parity-gate` | 3-stage MoE-aware parity gate (op NMSE, Step-0 KL, near-tie router flip -> Delta PPL) | `rooflab parity-gate --input parity.json --json` |
| `engine-compare` | Cross-engine benchmark & parity aggregator across `llama.cpp`, `vLLM`, `SGLang`, `Ollama`, and `MLX` JSONs | `rooflab engine-compare --input a.json --input b.json --json` |
| `shootout` | Counterbalanced AB/BA multi-context OpenAI cross-engine referee (`tok/s`, `TTFT`, `J/tok`, `VRAM`, `VmSwap`, CER/exact parity, JSON + MD + zero-dep SVG) | `rooflab shootout --arm llama=http://127.0.0.1:8080/v1 --arm alt=http://127.0.0.1:8081/v1 --contexts 1024,16384 --pairs 6 --out-dir ./out` |
| `drafter-audit` | Pre-upload 0-VRAM GGUF drafter gate checking `context_length >= target`, `d2t` standalone/sidecar alignment, tokenizer parity, SHA-256, and README hygiene | `rooflab drafter-audit ./draft.gguf --target ./target.gguf --readme ./README.md` |
| `contract-smoke` | Fast 5-second OpenAI server contract smoke suite (`ignore_eos`, streaming, stop tokens, logprobs) | `rooflab contract-smoke --url http://127.0.0.1:8080/v1 --json` |
| `bundle` | Collect, pack, validate, and compare standardized, forward-extensible `rooflab_bundle_v1` / `atlas_bundle_v1` JSON bundles (`collect`, `pack`, `validate`, `compare`, `--format md\|csv\|jsonl`, `--submit-url`; see [docs/BUNDLE_SCHEMA.md](BUNDLE_SCHEMA.md)) | `rooflab bundle collect --out my_host.json && rooflab bundle compare bundles/strix_halo_gfx1151_v070.json my_host.json --format csv` |
| `negctl` | Planted-bug negative-control verifier (`run`) and strict `ORION_*`/`ROOFLAB_*` env-flag typo auditor (`audit-env`) | `rooflab negctl audit-env --json` |

---

### Specialized Research Primitives (`predict`, `auto-plan`, `gate`, `test-shard`, `perf`, `doe`, `domain`, `cuda-bench`, `evolve`, `bubble-trace`, `dag-solve`, `cache-replay`, `spec-control`, `wave`)

| Command | Purpose | Example |
|---|---|---|
| `predict` | Compare `B=1` roofline ceilings across built-in profiles from `inspect` JSON | `rooflab predict --inspect model.json --profiles orion-p52,rtx-3090,strix-halo-128g` |
| `auto-plan` | Generate per-model `.orionplan.json` sidecar and `models.ini` stanza | `rooflab auto-plan model.gguf --profile auto --ini` |
| `gate` | End-to-end binary hash, host quiescence (`VOID_NOISE`), native zero-sudo `perf_event_open(2)`, observer-overhead check, `AB/BA/BA/AB`, parity, `majflt`, and stats gate | `rooflab gate --label M6 --kill-switch ORION_DISABLE_M6_Q40_MMVQ --cmd "..." --check-parity` |
| `test-shard` | Parallel crash-isolated `test-backend-ops` runner (`CPU` sharded, `GPU` serial) | `rooflab test-shard ./build/bin/test-backend-ops --backend CPU --workers 6` |
| `perf` | `perf stat` / native `PerfEventOpenCollector` (`uncore_imc`, `power` RAPL) / host quiescence, funnel config, `context-ladder`, `prefill-sweep`, `page-cache`, `majflt` | `rooflab perf page-cache --model-gib 19.5 --strict` |
| `doe` | Morris OAT screening, Taguchi `L4/L8/L9/L16`, and folded Plackett-Burman (`pb`) binary patch screening (`PB12/20/24/48`) | `rooflab doe pb --factors p0,p1,p2` |
| `domain` | Domain prompt suites (`code_edit`, `german_prose`, `json_agent`, `long_rag`) & self-distillation | `rooflab domain list` |
| `cuda-bench` | Export `orion_nvbench_lite.cuh`, compute occupancy (`blocks_per_sm`/`regs`/`smem`/`threads` limiters across `sm_61..sm_120`), parse `ptxas`, audit SASS (`ptxas 12.8` `CALL.REL.NOINC` micro-outline vs real ABI call separation), run `layer-probe`, ingest atlas, or benchmark `ozaki-fp64` CRT vs native FP64 | `rooflab cuda-bench sass-audit ./libggml-cuda.so --arch sm_86` |
| `evolve` | MAP-Elites kernel evolution archive (`init`, `record`, `select`, `status`) | `rooflab evolve status archive.json` |
| `bubble-trace` | Law 1 parser turning `ORION_CUDA_PROFILE=2` JSONL into 7 critical-path bubble classes + `<0.95x` `fit_active_bytes` under-report guard | `rooflab bubble-trace cuda_profile.jsonl --fit-active-bytes 1700000000 --json` |
| `dag-solve` | Laws 2-3 coupled Max-Plus hybrid step + KV scan solver | `rooflab dag-solve --silicon profiles/orion_p52_v2.json --gpu-mib 1800 --cpu-mib 900` |
| `cache-replay` | Law 4 `R_min^eff` break-even calculator and `(layer_id, expert_id)` MoE cache replay | `rooflab cache-replay --silicon profiles/orion_p52_v2.json --slots 64` |
| `spec-control` | Law 5 exact Renewal-Reward optimal draft depth `K*` | `rooflab spec-control --alpha 0.85 --t-verify-base 12.0 --t-draft-step 2.0` |
| `wave` | Inspect queued optimization phase manifests | `rooflab wave show waves/wave2_w_phase.json` |
