# How `rooflab` Works (2-Minute Physics & Architecture Guide)

`rooflab` *(formerly `orion-opt-lab`)* replaces trial-and-error flag guessing with a deterministic, hardware-first control loop. Instead of running blind grid searches for hours, it models your hardware and model geometry from first principles in milliseconds, runs only physically viable candidates, gates every live run against strict safety and statistical rules, and renders an auditable scorecard.

```mermaid
flowchart LR
    A["Hardware Facts + Tier-B Probe"] --> B["F0 Physics Filter"]
    B --> C["Multi-Engine Autopilot"]
    C --> D["Paired AB/BA + VOID Gate"]
    D --> E["SVG Scorecard"]
```

---

## 1. The 3-Part Physical Model: Logistics, Timing, and Workbench

Almost every local LLM slowdown comes from one of three physical bottlenecks. `rooflab` models all three separately so you know *why* a model is slow before changing a single flag.

### 1.1 Logistics (Memory Hierarchy & Buses)
Generating one token at `batch = 1` reads gigabytes of model weights and KV cache for a tiny amount of math. Speed is gated by **how many active bytes must travel** divided by **the sustained bandwidth of the memory tier holding them**:

- **Discrete VRAM (`GDDR5` / `GDDR6X` / `HBM`):** Fastest tier (`88 GB/s` on a mobile Quadro P1000, `936 GB/s` on an RTX 3090, `1,717+ GB/s` on A100). Keeps dense models, hot MoE experts, and drafters off the PCIe bus.
- **Unified Memory (`UMA` -- AMD Strix Halo, Apple Silicon):** CPU and GPU share one physical memory pool (`215..400+ GB/s`). Zero PCIe copy penalty, but concurrent CPU and GPU threads contend for the same memory controller (`uma_pool_alpha`), and working sets above L2/MALL/SLC cache (`32 MiB` MALL on Strix Halo) fall straight onto LPDDR5X.
- **Hybrid Split (`VRAM` + `System RAM` over `PCIe`):** When a 24B-35B sparse MoE model does not fit in VRAM, hot shared layers and a dynamic MoE cache (`W4` S3-FIFO/W-TinyLFU + domain heatmap) sit in fast VRAM while cold routed experts stream from DDR4/DDR5 (`30..90 GB/s`) or upload over PCIe (`alpha + bytes/beta`).
- **4-Layer Memory Equation:** `rooflab` accounts for `embeddings + shared dense + routed experts + vision projectors (clip/mmproj)` + `KV cache` (handling standard GQA, hybrid recurrent GDN/SSM, sliding-window ISWA, and DeepSeek MLA `(kv_lora_rank + qk_rope_head_dim)`) + `FlashAttention scratch` + `graph headroom floor` (such as the `144 MiB` CUDA-Graph skip cliff, tunable to `ORION_W3_GRAPH_MIN_FREE_MIB=72` on 4 GiB GPUs).

### 1.2 Timing (DAG Overlap, Graphs & Speculation)
Moving bytes is only half of step time. The other half is **waiting** along the Max-Plus critical path (`orion_opt_lab/dag_solver.py` and `bubble_trace.py`):

- **CPU/GPU Serialization & Barriers:** If CPU threads and GPU kernels wait on each other instead of overlapping (`copy_inp`, `copy_wgt`, or OpenMP thread barriers), wall time equals the sum rather than the max.
- **Launch & Graph Cliffs:** Thousands of tiny GPU ops pay host dispatch latency (`t_launch_us`) unless captured in CUDA/HIP Graphs. If free VRAM dips below the graph guard floor, graphs silently stop replaying (`skip_low_vram > 0`) and latency jumps overnight.
- **Speculative Verification Math (Law 5):** A fast drafter proposes `K` tokens with acceptance probability `alpha`, yielding `E[tau]` accepted tokens per verify step. Deeper `K` helps only until `B = K + 1` verification triggers a memory-bandwidth, MoE coupon-collector miss, or compute knee. Online `K*(H_sem)` adjusts `K` from semantic entropy so low-acceptance prose does not pay wasted verification cost.

### 1.3 Workbench (Compute, LSU & Tensor Cores)
As soon as batch size `B` grows -- during prompt prefill (`pp512`), multi-user concurrency, or `K=4..8` speculative verify -- execution hits the **instruction roofline** (`orion_opt_lab/instruction_roofline.py`):

- **Arithmetic & Tensor Core Ridge (`B_ridge`):** Large prefill batches (`B >= 16..256`) become compute-bound rather than bandwidth-bound.
- **Load/Store (`LSU`) Pipe & Tail-Wave Quantization:** On GPUs with narrow LSU pipes or small SM counts (such as 4-SM Pascal `sm_61`), unaligned bit-unpack instructions or awkward matrix widths `N` leave whole SMs idle on the final wave (`wave_eff`), explaining why `35..45%` of peak memory bandwidth vanishes on narrow shapes (`Slice M6`).

---

## 2. The 5-Stage `rooflab` Pipeline

### Stage 1: Hardware Facts + Tier-B Engine Probe
1. **Tier-A Zero-Load Discovery (`probe --detect-only` / `doctor`):** Reads OS sysfs/procfs (`drm` VRAM/GTT, `/sys/module/ttm/parameters`, CPU ISA), `sysctl`/`ioreg` on macOS, or zero-fork NVML C-API (`pstate`, `BAR1` ReBAR, and `NVML_FI_DEV_MEMORY_TEMP` Field 82) in milliseconds with zero GPU allocation.
2. **Tier-B Engine-Native Auto-Calibration (`probe --engine`):** Runs the engine's own cross-vendor binaries (`test-backend-ops perf` for large-set `CPY` bandwidth, per-quant `MUL_MAT` `eta_q(B)`, `FLASH_ATTN_EXT`, plus `llama-bench -o json` for `-lm none` vs `mmap` and `A/A` self-determinism).
3. **Strict Provenance Tagging:** Every hardware number is tagged `MEAS` (Tier `A`, `B`, or `C`), `PRIOR` (reference profile), or `UNKNOWN`. A synthetic prior is never disguised as measured silicon truth.

### Stage 2: `F0` Physics Filter (`fit` & `vn-plan`)
- Reads model geometry directly from local `.gguf` files (pure Python stdlib, `0` VRAM, multi-shard `-00001-of-0000N.gguf` aware, GGML types `0..43` incl. `TQ1_0`, `TQ2_0`, `MXFP4`, `NVFP4`) or remotely over HTTP `Range` requests via `--hf hf://org/repo/model.gguf` (`< 2 MiB` read) and HuggingFace `config.json` + `model.safetensors.index.json` for `vLLM` / `SGLang` / `MLX` / VLM models.
- Classifies every model (`FULL_GPU`, `FULL_UMA`, `HYBRID_MOE_CACHE`, `CPU_ONLY`, `OOM`), computes max safe context without hitting graph or swap cliffs, and predicts `pp512`, `tg` t/s, and `% of Silicon Ceiling`.

### Stage 3: Multi-Engine Autopilot (`autopilot`)
- Solves the Top-K Pareto frontier (`speed`, `long_ctx`, `multi_slot`), prints a Glass-Box bottleneck breakdown and 1-line "Why" per flag, and optionally runs a physics-pruned Taguchi `L9` `--sweep` (dropping OOM and cliff configurations *before* running a single GPU benchmark).
- Compiles the winning plan through an honest **`EngineAdapter`** (`llamacpp`, `vllm`, `sglang`, `ollama`, `mlx`, `openai-http`). Each adapter declares exact `EngineCapabilities` and validates every knob: fork-only `ORION_*` env vars or `--moe-cache-mib` are explicitly rejected on stock `llama.cpp`, `vLLM`, `SGLang`, `Ollama`, or `MLX` instead of silently failing.

### Stage 4: Paired `AB/BA` + Hard `VOID` Gate (`autopilot --run-ab` / `gate` / `bench-api`)
- Runs counterbalanced `AB/BA/BA/AB` schedules with thermal cooldowns, binary SHA-256 verification, and 20 Hz (`50 ms`) `MemoryWatch` polling across NVML VRAM, AMD sysfs `mem_info_vram_used`/`mem_info_gtt_used`, and `/proc/<pid>/status` `VmSwap`.
- Checks **`A/A` self-determinism** before allowing bit-exact parity claims (`BIT_EXACT_ELIGIBLE` vs `STATISTICAL_KLD_REQUIRED`), then computes Student-`t` 95% CIs, bootstrap CIs, exact paired permutation `p`-values, and `MDE95`.
- **Hard `VOID` Semantics:** If *either* arm exceeds `--vram-cap`, GTT cap, or triggers non-zero `VmSwap` (unless `--allow-swap`), `evaluate_safety_void` marks the run **`VOID`** and withholds all performance deltas and winner rankings.
- For HTTP servers (`llama-server`, `vLLM`, `SGLang`, `Ollama`), `bench-api` sweeps OpenAI SSE concurrency (`1, 2, 4...`) and classifies the bottleneck (`MEMORY_BW_BOUND`, `COMPUTE_BOUND`, `KV_OR_GRAPH_CLIFF`, `DISPATCH_OR_HOST_BOUND`).

### Stage 5: SVG Scorecard, Comparison & Tamper-Evident Ledger (`card`, `compare`, `ledger`)
- **`rooflab compare`** diffs any two `bench-api`, `tier_b_probe`, `autopilot`, or `ab_gate` JSONs, propagates `VOID` breaches across runs, and tracks `% of Silicon Ceiling` changes.
- **`rooflab card`** writes a zero-dependency, pure-SVG (`880 x 440 px`) colorblind-safe benchmark scorecard directly from verified JSON artifacts.
- **`rooflab ledger`** maintains a SHA-256 hash-chained audit trail ([ledger/LEDGER.md](../ledger/LEDGER.md)) enforcing parity, VRAM, and `VmSwap == 0` invariants on every `KEPT` entry.

---

## 3. Core Architecture Map (Zero-Dep Stdlib + Optional `[forensics]`)

| Layer | Key Modules (`orion_opt_lab/`) | Role |
|---|---|---|
| **Discovery & Health** | `roofline_probe.py`, `doctor.py`, `tier_b_probe.py`, `hw_probe.py`, `hw_probe_v2.py` | Tier-A zero-load OS/NVML/DRM/Apple discovery, 5s `doctor` scan, Tier-B engine probe, Layer-0 CUDA probe (`csrc/orion_hw_probe.cu`) |
| **Model Geometry & Fit** | `model_fit.py`, `wsp_inspect.py`, `vn_framework.py` | Local + remote `hf://` GGUF (`< 2 MiB` Range) & `safetensors` inspection, DeepSeek MLA/VLM `mmproj` accounting, `fit` matrix |
| **5-Law Physics Solver** | `bubble_trace.py`, `dag_solver.py`, `instruction_roofline.py`, `hysteresis_cache.py`, `spec_control.py`, `optimize.py`, `diagnose.py` | Law 1 critical-path bubbles, Laws 2-3 Max-Plus DAG, Instruction Roofline `eta_q(B)`, Law 4 MoE cache replay, Law 5 `K*(H_sem)`, `L4->L0` MECE triage |
| **Multi-Engine & Autopilot** | `engine_adapters.py`, `autopilot.py`, `auto_plan.py`, `doe_tuner.py` | 6 engine adapters (`llamacpp`, `vllm`, `sglang`, `ollama`, `mlx`, `openai-http`), Taguchi `L9` `--sweep`, Pareto planning & `.ini`/`.sh` generation |
| **Verification & Reporting** | `api_bench.py`, `stats_gate.py`, `test_runner.py`, `compare.py`, `card.py`, `ledger.py` | OpenAI SSE sweep, 20 Hz `MemoryWatch` + hard `VOID` gate, `A/A` self-determinism, Student-`t` + Hodges-Lehmann, SVG cards, SHA-256 ledger |

---

## Further Reading

- [Case Study: 2018 4 GiB ThinkPad P52 Campaign](ORION_P52_CASE_STUDY.md) -- Full Waves `0..6B` + Slice `M6` empirical proof (`87` ledger runs, `6` production models, `5` publication figures).
- [Hardware Field Guides](HARDWARE_GUIDES.md) -- Copy-paste playbooks for AMD Strix Halo, NVIDIA RTX 3090, Apple Silicon, and 4-8 GiB hybrid laptops.
- [CLI Reference](CLI_REFERENCE.md) -- Every command and flag in `rooflab`.
- [System Model v3](SYSTEM_MODEL_V3.md) & [v3.2 Instruction Roofline](SYSTEM_MODEL_V3_2.md) -- Formal equations and hold-out validation.
