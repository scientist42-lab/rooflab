# Public Python API Reference (`docs/PYTHON_API.md`)

Verified reference for all **`102` lazy-exported symbols** (plus `__version__`, `103` entries in `__all__`) in [`rooflab/__init__.py`](../rooflab/__init__.py). Every symbol loads on demand via module-level `__getattr__` with **zero required third-party dependencies** (pure Python `>= 3.10` stdlib).

## Global Package Contracts & Invariants

- **Lazy Import Hygiene:** Importing `rooflab` does not import heavy optional tools (`matplotlib`) or execute GPU probes. Accessing an unknown attribute raises `AttributeError`.
- **Strict Finite JSON (`allow_nan=False`):** All `*_to_json(...)` helpers reject `NaN` and `Infinity` (`ValueError`) so benchmark artifacts cannot silently pass corrupt metrics.
- **ASCII & Zero-Dash Rendering:** Terminal ASCII and Markdown renderers emit pure ASCII within their `max_width` column budget (`72..78` cols) and zero em/en-dashes (`\u2014`, `\u2013`).
- **Security & Network Guards:** Remote `hf://` inspection enforces SSRF IP blocking (private/loopback/link-local/IPv4-mapped IPv6), redirect caps (`MAX_REMOTE_REDIRECTS = 5`), and bounded header reads (`<= 2 MiB`). HTTP bench/smoke APIs refuse cleartext `api_key` transmission to non-loopback hosts unless `allow_insecure_http=True`.
- **VOID Safety Propagation:** `compare_runs` and `aggregate_engine_reports` propagate `VmSwap > 0` (`SWAP_THRASH_VOID`), host noise (`VOID_NOISE`), or parity failure vetoes unless explicitly overridden (`allow_swap=True`).

---

## 1. Model Sizing & Remote Inspection (`rooflab.model_fit`)

### Signatures
- `run_fit_matrix(hardware: FitHardwareEnvelope | SiliconModel | str | Path = 'p52', *, models_dir: str | Path | None = None, catalog: Sequence[FitModelSpec] | None = None, hf_uris: Sequence[str] | str | None = None, range_fetcher: Callable[..., Any] | None = None, http_fetcher: Callable[..., Any] | None = None, head_fetcher: Callable[[str], int | None] | None = None, kv_dtype: str = 'q8_0', vram_usable_mib: float | None = None, host_ram_usable_mib: float | None = None, graph_vram_floor_mib: float | None = None, runtime_overhead_mib: float | None = None, recursive: bool = True, deep: bool = False) -> dict[str, Any]`
  - Evaluates local GGUF directories, remote `hf://` URIs, or the built-in reference catalog against target hardware (`'p52'`, `'rtx3090'`, `'rtx4090'`, `'rtx5090'`, `'strix-halo'`, `'apple-metal'`, `'cpu-only'`, `'auto'`, or a profile JSON path). Raises `ValueError` on unknown hardware profile or `FileNotFoundError` on missing path.
- `render_fit_table(report: dict[str, Any], *, max_width: int = 78) -> str`
  - Renders a pure-ASCII Glass-Box Model Fit table strictly within `max_width` columns.
- `inspect_remote_hf_model(hf_uri: str, *, range_fetcher: Callable[..., Any] | None = None, http_fetcher: Callable[..., Any] | None = None, head_fetcher: Callable[[str], int | None] | None = None) -> FitModelSpec`
  - Dispatches remote `hf://` or HTTPS model URIs to GGUF or safetensors metadata inspectors without downloading weights.
- `inspect_remote_hf_gguf(hf_uri: str, *, range_fetcher: Callable[..., Any] | None = None, head_fetcher: Callable[[str], int | None] | None = None) -> FitModelSpec`
  - Reads `<= 2 MiB` GGUF v2/v3 headers via HTTP Range requests with bounded KV/tensor/array-depth caps (`ValueError` on unsafe URLs or malformed headers).
- `inspect_remote_hf_safetensors(hf_uri: str, *, http_fetcher: Callable[..., Any] | None = None) -> FitModelSpec`
  - Inspects `config.json` and optional `model.safetensors.index.json` for vLLM/SGLang/MLX repos (supports DeepSeek MLA and VLM `mmproj`).
- `analyze_gguf_entropy(paths: Sequence[str | Path] | str | Path, *, max_tensors: int = 40, max_bytes_per_tensor: int = 65536, time_budget_s: float = 1.8) -> dict[str, Any]`
  - Runs a `<= 2s` pure-stdlib Shannon entropy audit across GGUF weight blocks and returns a lossless compression Go/No-Go gate.

### Verified Stdlib Example
```python
import rooflab

report = rooflab.run_fit_matrix("rtx5090")
print(rooflab.render_fit_table(report, max_width=78))
```

---

## 2. Hardware Doctor, Tier-B Probe & Engine Adapters

### Hardware Doctor (`rooflab.doctor`)
- `run_doctor(*, host_info: dict[str, Any] | None = None, nvml_info: dict[str, Any] | list[dict[str, Any]] | None = None, proc_root: str | Path | None = None, sys_root: str | Path | None = None, nvidia_params_path: str | Path | None = None, cmd_runner: Callable[..., Any] | None = None, out_path: str | Path | None = None, check_flags: Sequence[str] | None = None, kv_dtype: str | None = None, proposal_text: str | None = None, calibration_ledger: str | Path | None = None, falsification_registry_path: str | Path | None = None) -> dict[str, Any]`
  - Runs zero-root system pitfall checks across NVIDIA (P2 clamp, sub-TDP cap, BAR1/ReBAR, GDDR6X temp), AMD UMA (`ttm.pages_limit`), Apple UMA (`iogpu.wired_limit_mb`), and Linux host swap/governor.
- `doctor_to_json(report: Mapping[str, Any]) -> str`
  - Serializes doctor report to strict finite JSON (`allow_nan=False`).
- `render_doctor_ascii(report: Mapping[str, Any], *, max_width: int = 78) -> str`
  - Renders a pure-ASCII pitfall summary table (`<= max_width` cols).

### Tier-B Engine-Native Probe (`rooflab.tier_b_probe`)
- `run_tier_b_probe(*, test_backend_ops_bin: str | Path | None = None, llama_bench_bin: str | Path | Sequence[str | Path] | None = None, compare_llama_bench_bin: str | Path | None = None, build_dirs: Sequence[str | Path] | None = None, model_path: str | Path | None = None, backend: str | Sequence[str] | None = None, out_path: str | Path | None = None, min_cpy_working_set_mib: float = 64.0, compare_mmap: bool = True, aa_repeats: int = 2, timeout_s: float = 120.0, cmd_runner: Callable[..., Any] | None = None, which_fn: Callable[[str], str | None] | None = None, host_info: dict[str, Any] | None = None, drm_root: str | Path | None = None, ttm_root: str | Path | None = None, proc_root: str | Path | None = None, system_name: str | None = None, nvml_probe_fn: Callable[[int], dict[str, Any]] | None = None) -> dict[str, Any]`
  - Combines Tier-A host facts with Tier-B `test-backend-ops` / `llama-bench` measurements into a `silicon_profile_v4.json` dict (`MEAS` vs `PRIOR` tagged).
- `render_tier_b_ascii(report: Mapping[str, Any], *, max_width: int = 78) -> str`
  - Renders a pure-ASCII summary of `silicon_profile_v4`.

### Multi-Engine Adapters (`rooflab.engine_adapters`)
- `list_engine_adapters() -> list[str]` -- Returns canonical registered adapter names (`llamacpp`, `vllm`, `sglang`, `ollama`, `mlx`, `openai-http`, `decodrs`, `llamampere`).
- `get_engine_adapter(name: str, *, orion_fork: bool | None = None) -> EngineAdapter` -- Resolves canonical name or alias; raises `ValueError` on unknown engine.
- `detect_available_engines(*, which_fn: Callable[[str], str | None] | None = None, cmd_runner: Callable[..., Any] | None = None, env: Mapping[str, str] | None = None, system_name: str | None = None) -> list[EngineInfo]` -- Probes host PATH/environment for all 6 supported engines.
- `recommend_engine_for_model(model: str | Path | Mapping[str, Any] | Any, *, preferred_engine: str = 'auto', topology_class: str | None = None, which_fn: Callable[[str], str | None] | None = None, cmd_runner: Callable[..., Any] | None = None, system_name: str | None = None, orion_fork: bool | None = None) -> tuple[EngineAdapter, EngineInfo]` -- Selects the best adapter for model format + host topology.

### Verified Stdlib Example
```python
import rooflab

adapters = rooflab.list_engine_adapters()
doc = rooflab.run_doctor()
print("Engines:", adapters)
print(rooflab.render_doctor_ascii(doc, max_width=78))
```

---

## 3. Inside-Out Opportunity Discovery & Falsification Ledger

### 5-Layer Inside-Out Scanner (`rooflab.discover`)
- `run_discover(*, atlas_path: str | Path | None = None, atlas_data: Mapping[str, Any] | None = None, fit_path: str | Path | None = None, fit_data: Mapping[str, Any] | None = None, doctor_path: str | Path | None = None, doctor_data: Mapping[str, Any] | None = None, gguf_path: str | Path | None = None, lm_head_audit_path: str | Path | None = None, lm_head_audit_data: Mapping[str, Any] | None = None, arch: str | None = None, workload_preset: str | None = None, model_name: str | None = None, batch_size: int = 1, baseline_us: float | None = None, measured_tps: float | None = None, measured_us: float | None = None, stream_gbps: float | None = None, is_speculative: bool = False, failed_variants: Sequence[str] = (), prior_discover_path: str | Path | None = None, prior_discover_data: Mapping[str, Any] | None = None, prev_t_tok_us: float | None = None, resolved_blockers: Sequence[str] = (), run_recheck: bool = False) -> dict[str, Any]`
  - Ranks L0..L4 optimization opportunities anchored to empirical atlas STREAM bandwidth (`profiles/layer_probe_atlas_v3.json` or `profiles/rtx_trilogy_atlas_v3.json`), classifying `GO`, `PROBE_REQUIRED`, and `NO-GO` (`HARD_PHYSICS`, `REGIME_BOUND`, `DEPENDENCY_BLOCKED`, `IMPLEMENTATION_BUG`).
- `recheck_nogo_items(current_report: Mapping[str, Any], prior_report: Mapping[str, Any] | None = None, *, prev_t_tok_us: float | None = None, resolved_blockers: Sequence[str] = ()) -> dict[str, Any]`
  - Re-evaluates prior `NO-GO` items after latency drops or dependency blockers resolve.
- `discover_to_json(report: Mapping[str, Any]) -> str` -- Strict finite JSON serialization.
- `write_discover_json(report: Mapping[str, Any], out_path: str | Path) -> Path` -- Symlink-safe atomic write returning output `Path`.
- `render_discover_ascii(report: Mapping[str, Any], *, max_width: int = 78) -> str` -- Pure-ASCII terminal table.
- `render_discover_markdown(report: Mapping[str, Any]) -> str` -- GitHub-flavored Markdown report with NO-GO post-mortems.

### Falsification & Calibration Ledger (`rooflab.falsification_ledger`)
- `load_falsification_registry(path: str | Path | None = None) -> dict[str, Any]` -- Loads `known_falsifications.json` (with built-in package fallback).
- `check_known_falsifications(*, flags: Sequence[str] | None = None, kv_dtype: str | None = None, cache_op: str | None = None, proposal_text: str | None = None, realistic_entropy_saving_pct: float | None = None, speedup: float | None = None, category: str | None = None, registry_path: str | Path | None = None) -> dict[str, Any]` -- Screens candidate flags/proposals against empirically disproven paths (such as `ld.global.cg` on `sm_86`, Ampere L2 pinning, or lossy entropy decompression).
- `append_calibration_entry(ledger_path: str | Path, *, model_name: str, predicted_us: float, measured_us: float, quant: str = 'Q4_0', hardware_profile: str = 'generic', operation: str = 'decode_step', batch_size: int = 1, notes: str = '') -> dict[str, Any]` -- Appends a finite predicted-vs-measured JSONL record.
- `summarize_calibration_ledger(records_or_path: str | Path | Sequence[Mapping[str, Any]]) -> dict[str, Any]` -- Computes global and grouped MAPE, median APE, signed bias, and scale correction factor.

### Verified Stdlib Example
```python
import rooflab

disc = rooflab.run_discover(
    atlas_path="profiles/rtx_trilogy_atlas_v3.json",
    arch="sm_120",
    workload_preset="Gemma-4-26B-A4B",
)
print(rooflab.render_discover_ascii(disc, max_width=78))
screen = rooflab.check_known_falsifications(cache_op="ld.global.cg")
print("Matched disproven traps:", len(screen.get("matches", [])))
```

---

## 4. 6-Stage Physical System Stack & Live Monitor

### 6-Stage Physical Layer Model (`rooflab.layer_model`)
- `load_silicon_roofs(profile_path: str | Path | Mapping[str, Any] | SiliconRoofs | None = None, *, fallback_preset: str = 'orion-p52') -> SiliconRoofs` -- Loads Stage 1 silicon ceilings from `silicon_profile_v4.json`, v2 profile, dict, or built-in preset.
- `analyze_layer_xray(model_spec: ModelSpec | Mapping[str, Any] | Any, roofs_or_path: SiliconRoofs | str | Path | Mapping[str, Any] | None = None, *, preset_id: str = 'custom', n_slots: int | None = None, overlap_efficiency: float | None = None, prompt_len: int = 512, measured_tok_s: float | None = None, measured_ops_ms: Mapping[str, float] | None = None, measured_ddr4_gbps: float | None = None, measured_pcie_gbps: float | None = None, measured_gpu_idle_ms: float | None = None, measured_moe_hit_rate: float | None = None, measured_e_unique: float | None = None, measured_joules_per_tok: float | None = None, measured_itl_p50_ms: float | None = None, measured_itl_p95_ms: float | None = None, measured_itl_p99_ms: float | None = None, kernel_efficiency: KernelEfficiency | Mapping[str, float] | None = None, contexts: Sequence[int] = (512, 2048, 4096, 8192, 16384, 32768, 65536), use_cuda_graph: bool = True) -> LayerXRayReport` -- Computes full `Stage 1/6 -> Stage 6/6` decode/prefill/KV-crossover/sensor-residual report.
- `explain_preset(preset_name: str = 'gemma4-26b-mtp', *, measured_tok_s: float | None = None, measured_ops_ms: Mapping[str, float] | None = None, context_len: int | None = None, n_slots: int | None = None) -> LayerXRayReport` -- Builds a `LayerXRayReport` for a named built-in preset.
- `render_xray_terminal(report: LayerXRayReport | Mapping[str, Any], width: int = 74) -> str` -- Width-bounded ASCII Stage 1..6 box layout.
- `render_xray_html(report: LayerXRayReport | Mapping[str, Any]) -> str` -- Standalone, offline, XSS-escaped dark HTML+SVG report.
- `xray_to_json(report: LayerXRayReport | Mapping[str, Any]) -> str` -- Strict finite JSON serialization.

### Realtime TUI Monitor (`rooflab.live_monitor`)
- `render_tui_frame(frame: LiveFrame | Mapping[str, Any], width: int = 72, *, color: bool = True, ascii_only: bool = False) -> str` -- Renders a `<= 72`-column Unicode or pure-ASCII (`cp1252`-safe) TUI frame.
- `run_live_cli(args: argparse.Namespace) -> int` -- Executes `rooflab live` (`--demo`, `--once`, or `--web` SSE server) returning exit code `0` on clean exit.

### Verified Stdlib Example
```python
import rooflab

xray = rooflab.explain_preset("gemma4-26b-mtp", measured_tok_s=28.8)
print(rooflab.render_xray_terminal(xray, width=74))
```

---

## 5. Coupled Optimization, Diagnostics & Autopilot

### Coupled Optimizer (`rooflab.optimize`)
- `solve_coupled_optimum(*, silicon_path: str | Path | dict[str, Any], model_path: str | Path | None = None, workload_preset: str | None = None, mrc_path: str | Path | None = None, trace_path: str | Path | None = None, alpha_curve_arg: str | Path | None = None, alpha_scalar: float | None = None, kld_audit_path: str | Path | dict[str, Any] | None = None, vram_budget_mib: float | None = None, ctx_override: int | None = None, parallel_slots: int = 1, horizon_sec: float = 60.0, draft_kind: str = 'auto', shared_expert: str = 'auto', desktop_vram_mib: float = 0.0, graph_vram_floor_mib: float = 144.0, avoid_graph_cliff: bool = True, quant_type: str | None = None, use_instruction_roofline: bool = True, layer_dims: Sequence[Any] | None = None, apply_tail_wave: bool = True) -> dict[str, Any]` -- Solves Stage 1 static placement, Stage 2 online speculative `K*`, and Stage 3 5% residual guard.
- `optimize_report_to_ascii(plan: dict[str, Any], max_width: int = 74) -> str` -- Renders strict `<= 74`-column ASCII report.

### Session Diagnostics (`rooflab.diagnose`)
- `diagnose_session(*, silicon_path: str | Path | dict[str, Any], trace_path: str | Path, metrics_src: str | Path | None = None, moe_log_path: str | Path | None = None, host_gap_log_path: str | Path | None = None, mct1_path: str | Path | None = None, health_json_path: str | Path | dict[str, Any] | None = None, live_health: bool = False, skip_warmup_evals: int = 2, eval_kind: str = 'auto', expert_mib: float = 4.27, moe_slots: int = 0, top_levers: int = 3, expert_count_hint: int | None = None, experts_active_hint: int | None = None, quant_type: str | None = None, use_instruction_roofline: bool = False, layer_dims: Sequence[Any] | None = None, apply_tail_wave: bool = False, free_vram_mib: float | None = None, graph_vram_floor_mib: float = 144.0, verify_batch_scratch_mib: float = 0.0) -> dict[str, Any]` -- Runs Top-Down L4 -> L0 MECE waterfall and Gray-Box NIS attribution.
- `diagnose_report_to_ascii(report: dict[str, Any], max_width: int = 74) -> str` -- Renders strict `<= 74`-column MECE waterfall.

### Cross-Hardware Autopilot (`rooflab.autopilot`)
- `run_autopilot(*, model_path: str | Path | None = None, hf_uri: str | None = None, workload_preset: str | None = None, drafter_path: str | Path | None = None, llama_server_bin: str | None = None, orion_fork: bool = False, profile: str = 'auto', silicon_json_path: str | Path | None = None, ctx_override: int | None = None, parallel_slots: int = 1, vram_cap_mib: float | None = None, gtt_cap_mib: float | None = None, allow_swap: bool = False, plan_only: bool = True, run_ab: bool = False, pairs: int = 3, sweep: bool = False, out_dir: str | Path = '.', json_mode: bool = False, quiet: bool = False, stream: TextIO | None = None, host_info: dict[str, Any] | None = None, drm_root: str | Path | None = None, ttm_root: str | Path | None = None, ab_runner: Callable[..., dict[str, Any]] | None = None, sweep_runner: Callable[[dict[str, Any]], float] | None = None, cmd_runner: Callable[..., Any] | None = None, which_fn: Callable[[str], str | None] | None = None, hf_inspect_fn: Callable[[str], Any] | None = None, system_name: str | None = None, enable_discover: bool = True, layer_probe_path: str | Path | None = None, layer_probe_data: Mapping[str, Any] | None = None, atlas_path: str | Path | None = None) -> dict[str, Any]` -- Runs the 4-stage physics planning, discovery re-anchoring, optional sweep/AB gate, and launch-script emission pipeline.

---

## 6. Live API, OCR, Contract-Smoke & Multi-Engine Benchmarking

### OpenAI-Compatible API Benchmark (`rooflab.api_bench`)
- `run_api_bench(url: str = 'http://127.0.0.1:8081/v1', *, model: str | None = None, concurrency: Sequence[int] = (1, 2, 4), rounds: int = 1, warmup: int = 1, max_tokens: int = 128, temperature: float = 0.0, seed: int = 42, timeout: float = 120.0, api_key: str | None = None, prompts: Sequence[str] = (...), poll_memory: bool = True, poll_interval_ms: int = 50, device_index: int = 0, drm_sysfs_root: str | Path = '/sys/class/drm', graph_vram_floor_mib: float = 144.0, allow_insecure_http: bool = False, cache_mode: str = 'cold') -> dict[str, Any]` -- Runs Keep-Alive + `TCP_NODELAY` SSE concurrency sweeps with `--cache-mode cold|warm` prefix tracking and 20 Hz memory/swap monitoring.
- `render_api_bench_table(report: dict[str, Any], *, max_width: int = 78) -> str` -- Pure-ASCII concurrency and ITL summary table.

### Multimodal & OCR Pipeline (`rooflab.ocr_pipeline`)
- `run_ocr_bench(url: str = 'http://127.0.0.1:8081/v1', *, model: str | None = None, input_path: str | Path | None = None, num_pages: int = 4, max_pages: int | None = None, width: int = 1024, height: int = 1408, dpi: int = 144, prompt_preset: str = 'chandra', prompt: str | None = None, concurrency: Sequence[int] = (1, 2, 4), rounds: int = 1, warmup: int = 0, max_tokens: int = 2048, temperature: float = 0.0, seed: int = 42, timeout: float = 120.0, api_key: str | None = None, prefetch: int = 4, trim_margins: bool = False, min_keep_margin_px: int = 16, max_trim_ratio: float = 0.35, patch_align: int = 28, pad_to_patch: bool = False, cache_mode: str = 'cold', loop_guard: bool = True, retry_on_loop: bool = False, loop_min_repeats: int = 12, baseline_pages: Sequence[str | Mapping[str, Any]] | Mapping[str, Any] | str | Path | None = None, max_cer_pct: float = 0.0, poll_memory: bool = True, poll_interval_ms: int = 50, device_index: int = 0, drm_sysfs_root: str | Path = '/sys/class/drm', graph_vram_floor_mib: float = 144.0, server_pid: int | None = None, allow_insecure_http: bool = False, prepare_fn: Callable[[PageSource], PreparedPage] | None = None) -> dict[str, Any]` -- End-to-end multimodal OCR concurrency sweep with async `PrefetchPageQueue`, loop guard, parity gate, and 6-state bottleneck verdict.
- `run_ocr_bench_demo() -> dict[str, Any]` -- Deterministic zero-GPU RTX 3090 `chandra-ocr-2` demo report.
- `compute_ocr_parity(candidate_pages: Sequence[str | Mapping[str, Any] | OcrPageSample] | Mapping[str, Any], baseline_pages: Sequence[str | Mapping[str, Any]] | Mapping[str, Any], *, max_cer_pct: float = 0.0) -> dict[str, Any]` -- Pure-stdlib CER, WER, Exact, Table, and LaTeX parity scorer.
- `render_ocr_bench_table(report: Mapping[str, Any], *, max_width: int = 76) -> str` -- Pure-ASCII OCR table (`<= 76` cols).

### Server Contract-Smoke (`rooflab.contract_smoke`)
- `run_contract_smoke(url: str = 'http://127.0.0.1:8081/v1', *, model: str | None = None, api_key: str | None = None, prompt: str = 'Write the next two integers after 41, 42:', max_tokens: int = 4, timeout_s: float = 5.0, max_total_s: float = 5.0, endpoint_kind: str = 'completions', full_matrix: bool = False, require_probs_field: bool = False, allow_insecure_http: bool = False, cases: Sequence[ContractCase] | None = None) -> dict[str, Any]` -- Fast `< 5s` server sampling/logprobs/finite-output contract smoke test.
- `contract_smoke_to_json(report: Mapping[str, Any]) -> str` -- Strict finite JSON serialization.
- `render_contract_smoke_ascii(report: Mapping[str, Any], *, max_width: int = 78) -> str` -- Pure-ASCII summary table.

### Multi-Engine Comparison (`rooflab.engine_compare`)
- `run_engine_compare(targets: Sequence[Mapping[str, Any]], *, baseline_engine: str = 'llamacpp', telemetry_interval_ms: float = 100.0, cer_tol: float = 0.0, require_parity: bool = True, allow_swap: bool = False, runner_fn: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None) -> dict[str, Any]` -- Benchmarks live engine endpoints wrapped by a 100 ms `TelemetrySampler`.
- `aggregate_engine_reports(reports: Sequence[Mapping[str, Any]], *, baseline_engine: str = 'llamacpp', telemetry_samples: Sequence[Mapping[str, Any]] | None = None, cer_tol: float = 0.0, require_parity: bool = True, allow_swap: bool = False) -> dict[str, Any]` -- Aggregates pre-recorded engine reports with mandatory parity and clock-adjusted telemetry.
- `engine_compare_to_json(report: Mapping[str, Any]) -> str` -- Strict finite JSON serialization.
- `render_engine_compare_ascii(report: Mapping[str, Any], *, max_width: int = 78) -> str` -- Pure-ASCII comparison table.

### Verified Stdlib Example
```python
import rooflab

demo = rooflab.run_ocr_bench_demo()
print(rooflab.render_ocr_bench_table(demo, max_width=76))
parity = rooflab.compute_ocr_parity(["E = mc^2"], ["E = mc^2"], max_cer_pct=0.0)
assert parity["parity_passed"] is True
assert parity["cer_pct"] == 0.0
```

---

## 7. 3-Stage Parity Gate, Report Comparison & SVG Scorecards

### 3-Stage MoE-Aware Parity Gate (`rooflab.parity_gate`)
- `evaluate_three_stage_parity(*, op_checks: Sequence[Mapping[str, Any]] | None = None, step0_checks: Sequence[Mapping[str, Any]] | None = None, router_events: Sequence[Mapping[str, Any]] | None = None, token_exact_match: bool | None = None, ppl_off: float | None = None, ppl_on: float | None = None, nmse_margin_factor: float = 1.05, abs_floor_nmse: float = 1e-06, kl_tol: float = 0.0001, router_tie_eps: float = 1e-05, ppl_tol: float = 0.005, top_k: int = 8) -> dict[str, Any]` -- Evaluates single-op NMSE, Step-0 logit KL/max-diff, router near-tie diagnostics, and perplexity delta into a structured pass/fail verdict.
- `parity_gate_to_json(report: Mapping[str, Any]) -> str` -- Strict finite JSON serialization.
- `render_parity_gate_ascii(report: Mapping[str, Any], *, max_width: int = 78) -> str` -- Pure-ASCII parity gate table.

### Report Comparison (`rooflab.compare`)
- `compare_runs(run_a: Mapping[str, Any], run_b: Mapping[str, Any], *, label_a: str | None = None, label_b: str | None = None, allow_swap: bool = False) -> dict[str, Any]` -- Compares two benchmark, probe, autopilot, or A/B reports with `VOID` safety propagation.
- `compare_to_json(report: Mapping[str, Any]) -> str` -- Strict finite JSON serialization.
- `render_compare_ascii(report: Mapping[str, Any], *, max_width: int = 78) -> str` -- Pure-ASCII comparison table.
- `render_compare_markdown(report: Mapping[str, Any]) -> str` -- GitHub-flavored Markdown comparison table.

### Pure-SVG & Shareable Markdown Scorecards (`rooflab.card`, `rooflab.card_md`)
- `render_svg_card(report: Mapping[str, Any], *, title: str | None = None, theme: str = 'light') -> str` -- Renders an `880 x 440 px` pure-SVG scorecard (`theme` in `{'light', 'dark'}`).
- `write_svg_card(report: Mapping[str, Any], out_path: str | Path, *, title: str | None = None, theme: str = 'light') -> Path` -- Atomically writes the SVG scorecard to `out_path` and returns its `Path`.
- `render_markdown_card(report: Mapping[str, Any], *, title: str | None = None, command: str | None = None, image_url: str | None = None) -> str` -- Renders a copy-paste-ready Markdown proof card for model cards, issues, or posts with strict `VOID` propagation.
- `write_markdown_card(report: Mapping[str, Any], out_path: str | Path, *, title: str | None = None, command: str | None = None, image_url: str | None = None) -> Path` -- Atomically writes the Markdown proof card to `out_path` and returns its `Path`.

### Privacy-Scrubbed Hardware Submissions & Matrix (`rooflab.submit`)
- `sanitize_probe_receipt(payload: Mapping[str, Any]) -> dict[str, Any]` -- Deeply redacts GPU UUIDs, hostnames, usernames, local paths, and private IPs and attaches a SHA-256 `receipt_fingerprint`.
- `build_hardware_submission_url(payload: Mapping[str, Any], *, repo: str = 'scientist42-lab/rooflab', max_url_len: int = 7500) -> dict[str, Any]` -- Builds a 1-click prefilled GitHub Hardware Profile issue URL with URL-length protection.
- `render_hardware_matrix_markdown(profiles_dir: str | Path) -> str` -- Generates a verified Markdown Hardware Roofline Matrix directly from checked-in `profiles/*.json` files.

### Verified Stdlib Example
```python
import rooflab

pg = rooflab.evaluate_three_stage_parity(
    op_checks=[{"name": "MUL_MAT", "ref_fp32": [1.0, 2.0, -0.5, 4.0], "cand": [1.0, 2.0, -0.5, 4.0]}],
    step0_checks=[{"prompt_id": "p0", "logits_off": [3.2, -1.1, 0.5], "logits_on": [3.2, -1.1, 0.5]}],
    token_exact_match=True,
    ppl_off=4.284,
    ppl_on=4.284,
)
print(rooflab.render_parity_gate_ascii(pg, max_width=78))
svg = rooflab.render_svg_card(rooflab.run_ocr_bench_demo(), title="OCR Demo", theme="dark")
assert "<svg" in svg
```

---

## 8. Turnkey GGUF Launch Planner (`rooflab.turnkey`)

- `inspect_gguf_turnkey(model_path: str | Path) -> tuple[FitModelSpec, TurnkeyGgufFeatures]` -- Reads a local GGUF v2/v3 header in `< 0.1s` (`0 MiB` VRAM, pure stdlib `struct`) and extracts model geometry plus Lazy-PLE / inline-MTP features.
- `build_turnkey_plan(model_path: str | Path, *, bin_path: str | None = None, ctx: int | None = None, port: int = 8080, host: str = '127.0.0.1', profile: str | Path | FitHardwareEnvelope = 'auto', kv_dtype: str = 'q8_0', kv_dtype_explicit: bool = False, recipe: str | None = None, config_path: str | Path | None = None, config_section: str | None = None, draft_path: str | None = None, ple_path: str | None = None, cmd_runner: Callable[..., Any] | None = None, which_fn: Callable[[str], str | None] | None = None, nvml_probe_fn: Callable[[int], Mapping[str, Any] | None] | None = None, system_name: str | None = None) -> TurnkeyPlan` -- Combines GGUF inspection, target hardware detection, and optional recipes/configs into a verified `llama-server` launch plan with per-flag rationales.
- `execute_turnkey_plan(plan: TurnkeyPlan, *, exec_cmd: bool = False, runner: Callable[..., Any] | None = None, base_env: Mapping[str, str] | None = None) -> int` -- Executes a `TurnkeyPlan` only when `exec_cmd=True` after checking binary existence; defaults safely to dry-run (`0`).
- `render_turnkey_plan(plan: TurnkeyPlan, *, is_run: bool = False, will_exec: bool = False, version: str = '') -> str` -- Renders a pure-ASCII summary with copy-pasteable `llama-server` command and 1-line flag rationales.
- `turnkey_plan_to_json(plan: TurnkeyPlan) -> str` -- Serializes a `TurnkeyPlan` to strict finite JSON (`allow_nan=False`).

---

## 9. Sensor Forensics, Bandwidth Valleys & Trace Audit

### Zero-Compute Sensors & Bandwidth Valleys (`rooflab.sensor_forensics`)
- `NvmlHardwareSensor(device_index: int = 0, *, cuda_selector: str | None = None, lib_loader: Callable[[str], Any] | None = None, platform_name: str | None = None, monotonic_fn: Callable[[], float] | None = None)` -- Direct `ctypes` NVML hardware sensor for cumulative energy (`mJ`), PCIe throughput/replays, clocks, and throttle reason bits.
- `HostBusAndSchedSensor(*, sys_root: str | Path = '/sys', proc_root: str | Path = '/proc', platform_name: str | None = None, which_fn: Callable[[str], str | None] | None = None, monotonic_fn: Callable[[], float] | None = None)` -- Cross-OS safe reader for Linux PCIe AER counters, Intel RAPL (`uJ`), `/proc/<pid>/schedstat`, `VmSwap`, and page-fault counters.
- `probe_all_sensors(*, device_index: int = 0, pid: int | None = None, pci_bus_id: str | None = None, cuda_selector: str | None = None, nvml_loader: Callable[[str], Any] | None = None, sys_root: str | Path = '/sys', proc_root: str | Path = '/proc', platform_name: str | None = None, which_fn: Callable[[str], str | None] | None = None) -> dict[str, Any]` -- Unified zero-compute read-only hardware, bus, scheduler, and capability probe.
- `compute_rapl_delta_uj(start_uj: int | None, end_uj: int | None, max_energy_range_uj: int | None = None) -> int | None` -- Wraparound-safe Intel RAPL energy delta in microjoules (`uJ`).
- `compute_bandwidth_valleys(ops: Sequence[Mapping[str, Any]], wall_us: float, stream_gbps: float, target_util: float = 0.92, residual_warn_pct: float = 1.0, *, sm_count: int | None = None, decomposition_us: Mapping[str, Any] | None = None, itl_samples_ms: Sequence[float] | None = None, host_sync_us: float | None = None) -> dict[str, Any]` -- Enforces `< 1.0%` microsecond conservation and computes the time-resolved Bandwidth-Valley Duty Cycle and recoverable `us/tok`.
- `compute_tail_wave_efficiency(blocks: int | str, sm_count: int | str, *args: Any, blocks_per_sm: int = 1, cliff_waste_pct: float = 15.0, **kwargs: Any) -> Any` -- Evaluates SM tail-wave quantization efficiency (`ceil(blocks / sm_count)`).
- `compute_logit_parity(ref_logprobs: Sequence[Any], cand_logprobs: Sequence[Any], *, bit_exact_eps: float = 1e-06, tie_break_kl_max: float = 0.0001, tie_break_lp_max: float = 0.01, top1_safe_min: float = 0.95) -> dict[str, Any]` -- Computes quantitative logit-level parity (`max_abs_logprob_diff`, `KL_div`, `top1_agreement`).
- `load_valley_profile(profile_path: str | Path, *, stream_gbps_override: float | None = None, wall_us_override: float | None = None, sm_count_override: int | None = None) -> dict[str, Any]` -- Loads a JSON or JSONL profile into inputs ready for `compute_bandwidth_valleys(...)`.
- `render_sensors_ascii(report: Mapping[str, Any], *, max_width: int = 78) -> str` -- Pure-ASCII summary of `probe_all_sensors()`.
- `render_valleys_ascii(report: Mapping[str, Any], *, max_width: int = 78) -> str` -- Pure-ASCII summary of `compute_bandwidth_valleys()`.

### Dark-Microsecond Trace Audit (`rooflab.trace_audit`)
- `audit_trace_file(path: str | Path, *, stream_gbps: float | None = None, profile: str | None = None, wall_us: float | None = None, target_util: float = 0.92, residual_warn_pct: float = 1.0, warmup: int | str = 'auto', token_idx: int | None = None, top_k: int = 10, launch_gap_cap_us: float = 500.0) -> dict[str, Any]` -- Loads a JSONL profiler trace and executes `audit_trace_records(...)`.
- `audit_trace_records(records: Sequence[Mapping[str, Any]], *, stream_gbps: float | None = None, profile: str | None = None, wall_us: float | None = None, target_util: float = 0.92, residual_warn_pct: float = 1.0, warmup: int | str = 'auto', token_idx: int | None = None, top_k: int = 10, launch_gap_cap_us: float = 500.0, source_label: str = 'records') -> dict[str, Any]` -- Computes the Dark-Microsecond Conservation Budget, bandwidth valleys, and fusion opportunities from parsed JSONL trace records.
- `trace_audit_to_json(report: Mapping[str, Any]) -> str` -- Strict finite JSON serialization (`allow_nan=False`).
- `render_trace_audit_ascii(report: Mapping[str, Any], *, max_width: int = 78) -> str` -- Pure-ASCII Dark-Microsecond Conservation summary.

### Verified Stdlib Example
```python
import rooflab

valleys = rooflab.compute_bandwidth_valleys(
    ops=[{"name": "MUL_MAT_Q4", "us": 320.0, "bytes": 240_000_000}],
    wall_us=320.0,
    stream_gbps=885.0,
    sm_count=82,
)
print(rooflab.render_valleys_ascii(valleys, max_width=78))
```

---

## 10. Fleet Conservation Audit & Hypothesis Evolution

### Multi-Model Fleet Conservation Scorecard (`rooflab.fleet_audit`)
- `FleetGatePolicy(target_util: float = 0.92, residual_warn_pct: float = 1.0, max_kl_div: float = 0.0001, max_abs_logprob_diff: float = 0.01, min_top1_agreement: float = 0.95, min_ab_pairs: int = 6, max_p_perm: float = 0.03125, min_speedup_pct: float = 0.0, require_zero_spills: bool = True, require_zero_vmswap: bool = True, require_zero_majflt: bool = True, require_zero_aer_errors: bool = True, require_sanitizer_clean: bool = False, require_ab_win: bool = False, require_all_gates: bool = False, strict_bus_hygiene: bool = False)` -- Configurable thresholds for fleet conservation, numeric, and statistical pass/fail gating.
- `normalize_regime(raw: str | None) -> str` -- Normalizes regime aliases into canonical labels (`Plain B=1`, `Speculative`, `Long-Ctx`, `Concurrency`).
- `load_fleet_inputs(inputs: Sequence[str | Path | Mapping[str, Any]], *, default_regime: str | None = None) -> list[dict[str, Any]]` -- Loads fleet entries from files, directories, or in-memory mappings.
- `evaluate_fleet_entry(entry: Mapping[str, Any], *, policy: FleetGatePolicy | None = None) -> dict[str, Any]` -- Evaluates one `(model, regime)` record against all configured conservation and statistical gates.
- `audit_fleet(inputs: Sequence[str | Path | Mapping[str, Any]], *, policy: FleetGatePolicy | None = None, default_regime: str | None = None, merge_same_key: bool = True, label: str | None = None) -> dict[str, Any]` -- Synthesizes a multi-model x multi-regime conservation scorecard across an entire fleet.
- `fleet_audit_to_json(report: Mapping[str, Any]) -> str` -- Strict finite JSON serialization (`allow_nan=False`).
- `render_fleet_audit_ascii(report: Mapping[str, Any], *, max_width: int = 78) -> str` -- Pure-ASCII terminal fleet summary.
- `render_fleet_audit_markdown(report: Mapping[str, Any]) -> str` -- GitHub-Flavored Markdown fleet conservation scorecard.

### Closed-Loop Hypothesis Evolution (`rooflab.evolve`)
- `EvolutionGatePolicy(target_util: float = 0.92, residual_warn_pct: float = 1.0, min_microbench_speedup_pct: float = 0.0, max_kl_div: float = 0.0001, max_abs_logprob_diff: float = 0.01, min_top1_agreement: float = 0.95, min_ab_pairs: int = 6, max_p_perm: float = 0.03125, min_ab_speedup_pct: float = 0.0, require_zero_spills: bool = True, require_zero_vmswap: bool = True, require_zero_majflt: bool = True)` -- Physics, numeric, and statistical gate thresholds for hypothesis evolution.
- `HypothesisRecord(hyp_id: str, model: str, regime: str, target_site: str, mutation_family: str, hypothesis: str, ...)` -- Structured state record for a single optimization hypothesis across 5 verification stages.
- `HypothesisEvolutionLedger(*, ledger_name: str = 'evolution_ledger', policy: EvolutionGatePolicy | None = None, known_falsifications_path: str | Path | None = None)` -- Persistent closed-loop hypothesis archive with anti-retest falsification memory.
- `normalize_hypothesis_key(model: str, regime: str, target_site: str, mutation_family: str) -> str` -- Builds a canonical case-normalized key identifying an optimization path.
- `compute_hypothesis_signature(model: str, regime: str, target_site: str, mutation_family: str, keywords: Sequence[str] = ()) -> str` -- Computes a deterministic 24-hex SHA-256 signature for falsification deduplication.
- `rank_valley_targets(inputs: Sequence[str | Path | Mapping[str, Any]], *, ledger: HypothesisEvolutionLedger | str | Path | None = None, target_util: float = 0.92, top_n: int = 20, default_regime: str | None = None, known_falsifications_path: str | Path | None = None) -> dict[str, Any]` -- Ranks `#1..#N` recoverable microsecond valleys across models/regimes while filtering previously falsified paths.
- `evolution_report_to_json(report: Mapping[str, Any]) -> str` -- Strict finite JSON serialization (`allow_nan=False`).
- `render_evolution_ascii(report: Mapping[str, Any], *, max_width: int = 78) -> str` -- Pure-ASCII box summary of an evolution ledger or valley queue.
- `render_evolution_markdown(report: Mapping[str, Any]) -> str` -- GitHub-Flavored Markdown report for an evolution ledger or valley queue.

### Verified Stdlib Example
```python
import rooflab

key = rooflab.normalize_hypothesis_key("Gemma-4-26B", "Plain B=1", "flash_attn", "q8_split_kv")
sig = rooflab.compute_hypothesis_signature("Gemma-4-26B", "Plain B=1", "flash_attn", "q8_split_kv")
assert len(sig) == 24 and "flash_attn" in key
```

---

## 11. Standardized Measurement Bundles (`rooflab.bundle`)

Forward-extensible `rooflab_bundle_v1` schema (also natively validating and comparing `atlas_bundle_v1` bundles from `strix-halo-silicon-atlas`); see [docs/BUNDLE_SCHEMA.md](BUNDLE_SCHEMA.md).

- `build_measurement_bundle(*, bundle_id: str, provenance: Mapping[str, Any], records: Mapping[str, Mapping[str, Any]], notes: str | None = None, extensions: Mapping[str, Any] | None = None) -> dict[str, Any]` -- Builds a privacy-scrubbed `rooflab_bundle_v1` JSON object.
- `collect_host_bundle(*, bundle_id: str | None = None, include_fit: bool = False, fit_profile: str = 'auto', include_tier_b: bool = False, test_backend_ops_bin: str | Path | None = None, llama_bench_bin: str | Path | None = None, model_path: str | Path | None = None, backend: str | None = None, extra_records: Mapping[str, tuple[Mapping[str, Any], str]] | None = None, notes: str | None = None) -> dict[str, Any]` -- Collects a zero-root `doctor` + `probe` (+ optional `fit`, `tier_b_probe`, and attached receipts) bundle from the local host.
- `validate_measurement_bundle(bundle: Any, *, repo_root: str | Path | None = None, check_hashes: bool = True, strict_controls: bool = False) -> list[str]` -- Validates schema, finite numeric metrics, SHA-256 payload bindings (`raw` and `raw_ref`), and zero path/UUID/IP/dash leaks; returns an empty list on success.
- `compare_measurement_bundles(bundles: Sequence[Mapping[str, Any]], *, kind_filter: str = 'all', by_metric: bool = False) -> str` -- Renders a GFM Markdown comparison table separating hardware invariants (`MATCH`/`DIFF`) from board/workload deltas (`by_metric=True` aligns canonical metrics across different record IDs).
- `render_bundle_csv(bundles: Sequence[Mapping[str, Any]], *, kind_filter: str = 'all') -> str` -- Exports tidy long-format CSV rows across one or more bundles.
- `render_bundle_jsonl(bundles: Sequence[Mapping[str, Any]], *, kind_filter: str = 'all') -> str` -- Exports tidy JSONL rows (`allow_nan=False`) across one or more bundles.

### Verified Stdlib Example
```python
import rooflab

bundle = rooflab.collect_host_bundle(bundle_id="local_smoke")
assert rooflab.validate_measurement_bundle(bundle) == []
print(rooflab.render_bundle_csv([bundle]))
```
