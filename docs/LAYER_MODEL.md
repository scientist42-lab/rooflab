# The 6-Stage Physical System Model & X-Ray (`rooflab v0.4`)

> Return to [How `rooflab` Works](HOW_IT_WORKS.md) | View [System Model v3.2](SYSTEM_MODEL_V3_2.md) | Read [Orion P52 Case Study](ORION_P52_CASE_STUDY.md) | Explore [Hardware Field Guides](HARDWARE_GUIDES.md)

A single `tokens/s` benchmark number is a black box. Two configurations can both print `28.8 tok/s` while sitting on completely different physical walls: one bottlenecked by DDR4 routed-expert traffic on CPU, another stalled on an uncoalesced `MMQ` GPU tile or 192 unfused router kernels, and a third silently losing half its speed to an overflowing KV cache or CUDA-Graph skip cliff.

`orion_opt_lab/layer_model.py` (`rooflab xray` / `rooflab explain`) replaces black-box guesswork with a **collision-free 6-Stage Physical X-Ray** (`Stage 1..6`) implemented in pure Python `>= 3.10` standard library (`0` third-party dependencies, `0` curve-fitting).

---

## 1. Collision-Free Naming & Legacy Mapping (`Layer-0..5` -> `Stage 1..6`)

To eliminate naming collisions across hardware, neural networks, and performance modeling, `rooflab v0.4` enforces strict vocabulary separation everywhere:

| Domain | Canonical Term in `rooflab v0.4` | Never Confused With |
|---|---|---|
| **Hardware Memory Caches** | **`L1 / L2 / L3 Cache`** (`GPU L2 Cache`, `CPU L3 Cache`) | Model pipeline stages or neural blocks |
| **Neural Network Layers** | **`Block 0..N-1`** (`Transformer / SSM blocks`) | Analytical pipeline stages or CPU caches |
| **Physical System Model** | **`Stage 1 .. Stage 6`** (sequential `1..6`) | Hardware caches or neural network layers |

**Compatibility Note (Legacy `SYSTEM_MODEL_V3.md` -> `Stage 1..6`):**

| Legacy Term (`SYSTEM_MODEL_V3.md`) | `rooflab v0.4` Stage | Guiding Question |
|---|---|---|
| `Layer-0` Hardware Ceilings | **Stage 1: Hardware Roofs** | *What is the hard speed of light?* |
| `Layer-2 / Layer-3` Placement & MoE Cache | **Stage 2: Memory Layout** | *Where does every byte live?* |
| `Layer-0/1` Traffic & Prefill Demand | **Stage 3: Block Workload** | *How much traffic does 1 token move?* |
| `Layer-1` Roofline `eta` & `Layer-2` DAG Overlap | **Stage 4: Kernel Reality** | *How much roof does our code waste?* |
| `Layer-4` Draft, Sampler & Concurrency | **Stage 5: Spec & Batching** | *How many tokens per bus pass?* |
| `Layer-5` Statistical & Residual Gate | **Stage 6: Measured Reality** | *Where does real silicon diverge from theory?* |

```text
  [Stage 1/6] Hardware Roofs    --> Speed of light (VRAM/DDR/PCIe GB/s, TFLOPS, L2/L3 Cache, Launch Floor)
         |
         v
  [Stage 2/6] Memory Layout     --> Block 0..N-1 placement (GPU/UMA/CPU), KV Cache, MoE Hit%, VmSwap
         |
         v
  [Stage 3/6] Block Workload    --> Traffic moved (MB/tok per bus) -> 100% Roof Ideal ms & 2D Prefill
         |
         v
  [Stage 4/6] Kernel Reality    --> Realized eta, ALU tax, L2/L3 Cache spill, Launch Floor, DAG Overlap
         |
         v
  [Stage 5/6] Spec & Batching   --> Draft + Verify B=n_slots*(1+k), 1+E[a], E_unique(B), Net Speedup
         |
         v
  [Stage 6/6] Measured Reality  --> Pred vs Meas ms, Residual Delta, [IMC]/[RAPL]/[NVML]/[CUDA-EV], Levers
```

---

## 2. Why Black-Box `tok/s` Hides Real Bottlenecks

Consider three common failure modes invisible to a raw `tokens/s` timer:

1. **Masking Kernel Inefficiency Behind "Expected" Speed:** When `LFM3-1.7B` or `Gemma-4-E2B` runs speculative verification (`B = 4..7`), `MMQ J=8` pads an 8-column shared-memory tile with 4 barriers (`BAR.SYNC`) and leaves SMs idle on narrow widths (`tail-wave`), realizing only `~49%..63%` of GDDR5 bandwidth while `tok/s` looks "normal". Comparing Stage 3 **Ideal ms** (`100%` bus roof) against Stage 4 **Real ms** exposes the exact `+ms` **Kernel Tax**.
2. **Misattributing Host Dispatch & Router Launches:** In `Inkling-2-Mini` (`48` looped blocks), 192 tiny unfused TopK scaling/normalization kernels per eval added over `1 ms` of pure GPU launch/execution overhead (`20.7%` of `gpu_launch`) with almost zero bytes moved.
3. **Silent Context & Multi-Slot Phase Transitions:** A model that is `MEMORY_BOUND_VRAM` at `ctx = 2048` crosses its `kv_crossover_ctx` and turns `KV_CACHE_BOUND` at `32K` or under `n_slots = 4` concurrent slots, or trips the CUDA-Graph free-VRAM floor (`skip_low_vram > 0`) and drops `20%` overnight.

---

## 3. Exact Equations Across `Stage 1` .. `Stage 6`

### Stage 1: Hardware Roofs (`SiliconRoofs`)

`Stage 1` captures the physical ceilings of the host machine via `load_silicon_roofs(profile_path)` (supporting `silicon_profile_v4.json`, `profiles/*.json`, flat dicts, or safe synthetic `PRIOR` fallback with `measured=False`):

| Parameter | Physical Meaning | Discrete Example (P52) | UMA Example (M4 Max) |
|---|---|---:|---:|
| `vram_gbps` | Sustained GPU memory read BW | `82.41 GB/s` (`GDDR5`) | `546.0 GB/s` (shared) |
| `ram_gbps` | Sustained host DRAM read BW | `34.50 GB/s` (`DDR4`) | `546.0 GB/s` (shared) |
| `pcie_h2d_gbps` / `pcie_d2h_gbps` | Pinned PCIe transfer BW | `12.83 / 13.08 GB/s` | `0.0 / 0.0 GB/s` (zero copy) |
| `launch_floor_us` | Host kernel launch / small-op floor | `3.07 us` | `3.50 us` |
| `gpu_tflops_fp16` / `cpu_gflops_avx2` | Compute FLOPS ceilings (2D prefill) | `3.10 TF / 320 GF` | `54.0 TF / 520 GF` |
| `gpu_l2_mib` / `cpu_l3_mib` | Hardware `L2 Cache` / `L3 Cache` sizes | `1.0 / 9.0 MiB` | `24.0 / 48.0 MiB` |
| `is_unified_memory` | Zero-PCIe UMA pool flag + `uma_pool_alpha` | `False` (`0.0`) | `True` (`0.14`) |

When `is_unified_memory=True` and both CPU and GPU execute concurrently, shared memory-controller contention scales effective bus bandwidth by:

```text
BW_eff = BW_solo / (1 + uma_pool_alpha)
```

---

### Stage 2: Memory Layout (`LayerPlacement`, `MemoryMap`)

`Stage 2` accepts any model geometry (`ModelSpec`, `model_fit.FitModelSpec`, or standalone dict) and assigns every neural block `Block 0..N-1` to `"GPU"`, `"UMA"`, `"HYBRID_GPU_SHARED_CPU_MOE"`, or `"CPU"`:

1. **KV-Cache Sizing Across 4 Attention Modes (`n_slots >= 1`):**
   - **Standard GQA/MQA:** `KV_block = 2 * n_head_kv * head_dim * kv_quant_bytes * context_len * n_slots`
   - **Sliding-Window Attention (SWA):** replaces `context_len` with `min(context_len, sliding_window)`
   - **DeepSeek MLA (`is_mla=True`):** compresses K+V into `(kv_lora_rank + qk_rope_head_dim) * kv_quant_bytes * context_len * n_slots` (typically `~10x..50x` smaller than standard GQA)
   - **Hybrid SSM / DeltaNet / Mamba (`n_ssm_layers`):** `KV_block = 0` (fixed recurrent state only, zero context growth)
2. **MoE Hot-Cache Hit Rate via Empirical MRC & Multi-Slot Dilution:**
   For hybrid MoE (`shared + attention + KV` in VRAM, routed experts in DDR4 + hot cache of size `moe_cache_mib` in VRAM), cache fraction `f_c = min(1, moe_cache_mib / routed_experts_total_mib)` predicts hit rate via the Stage-2A calibrated Miss Rate Curve, diluted across `n_slots` concurrent requests (or overridden directly via `measured_moe_hit_rate`):

   ```text
   hit_rate = (f_c ^ mrc_gamma) / (1 + 0.18 * (n_slots - 1))
   ```

3. **Swap & Graph-Cliff Safety:** Checks `total_vram_used_mib <= vram_budget_mib`, `total_ram_used_mib <= ram_budget_mib`, and discrete `free_vram_mib >= graph_vram_floor_mib` (`swap_risk` in `NONE | LOW | HIGH | OOM`).

---

### Stage 3: Block Workload (`TokenLatencyBreakdown`, `PrefillBreakdown`)

Stage 3 answers *"How much traffic does 1 token move?"* by measuring decimal **MB/tok** (`10^6` bytes per emitted token) across every physical bus and computing the **100% speed-of-light Ideal Roofline latency**:

```text
Ideal_ms(bytes_moved, BW_bus) = (bytes_moved / 1e9) / BW_bus * 1000 = MB_per_tok / GB_per_s
```

- `attn_kv_gpu_mb_per_tok` / `attn_kv_gpu_ms`: GPU attention Q/K/V/O projections + KV-cache scan at `context_len * n_slots`
- `ssm_state_mb_per_tok` / `ssm_state_ms`: SSM/DeltaNet/Mamba projection + fixed state read (`0` KV scan)
- `dense_ffn_gpu_mb_per_tok` / `dense_ffn_gpu_ms`: dense FFN (`gate + up + down`) or MoE shared expert on GPU
- `moe_gpu_mb_per_tok` / `moe_gpu_ms`: routed experts hitting VRAM cache (or full-resident MoE on GPU/UMA)
- `moe_cpu_mb_per_tok` / `moe_cpu_read_ms`: routed expert cache misses streamed from host DDR4/DDR5
- `cpu_dense_mb_per_tok` / `cpu_dense_ms`: CPU-resident dense/attention blocks when `ngl < n_layers` or `CPU_ONLY`
- `pcie_mb_per_tok` / `pcie_staging_ms`: PCIe D2H + H2D activation handoff + `2 * pcie_alpha_us` latency across split boundaries (**strictly `0.0` when `is_unified_memory=True`**)
- `embed_lm_head_mb_per_tok` / `embed_lm_head_ms`: output `lm_head` vocabulary projection scan

#### 2D-Roofline Prefill (`compute_prefill_breakdown`)

For prompt length `L` and `n_slots`, prefill evaluates both **bytes moved** (weights read once + `KV_write(L)`) and **FLOPs executed**, explicitly separating **quadratic `O(L^2)` non-SSM attention** from **linear `O(L)` SSM blocks**:

```text
FLOPs_linear = 2 * L * n_slots * active_params
FLOPs_attn   = sum_{global} 2 * d_model * L^2 * n_slots + sum_{swa} 2 * d_model * L * min(L, W) * n_slots
FLOPs_ssm    = n_ssm * 12 * d_model * 64 * L * n_slots

AI           = (FLOPs_linear + FLOPs_attn + FLOPs_ssm) / total_bytes
Ridge        = Peak_FLOPS_eff / Peak_BW_eff
TTFT_ms      = (T_mem^4 + T_comp^4)^(1/4) + T_launch + T_pcie
```

---

### Stage 4: Kernel Reality (`KernelEfficiency`, DAG Overlap & Cache Tax)

Real kernels never hit 100% of Stage 1 roofs. Stage 4 quantifies **Kernel Tax = Real ms - Ideal ms**:

- **Op-Class Attainments (`eta`):** `gpu_dense_eta`, `gpu_kv_eta`, `cpu_moe_eta`, `pcie_eta`, `gpu_moe_eta`, `ssm_eta`
- **Dequantization ALU Tax (`quant_alu_eta`):** captures bit-unpack instruction pressure on low-ALU devices (`Q8_0 ~ 0.97`, `Q4_0 ~ 0.95`, `Q4_K_M ~ 0.84`, `IQ3_XS ~ 0.72`, `IQ2_XXS ~ 0.65`)
- **Hardware `L2 Cache` / `L3 Cache` Spill Factor (`cache_l2_eta`, `cache_l3_eta`):** models bandwidth degradation when multi-token/multi-slot intermediate buffers spill past `gpu_l2_mib` or `cpu_l3_mib`:

```text
cache_eta = 1 / (1 + alpha_spill * ln(1 + max(0, working_set_mib / cache_mib - 1)))
```

- **Launch Floor & Critical-Path DAG Overlap:** When CPU MoE and GPU shared/cache operations overlap asynchronously between hard sync barriers (`overlap_efficiency in [0, 1]`):

```text
kernel_tax_ms    = bandwidth_lost_ms + launch_overhead_ms
serial_sum_ms    = ideal_roofline_ms + kernel_tax_ms + spec_overhead_ms
overlap_saved_ms = overlap_efficiency * min(T_gpu_ovl + T_pcie, T_cpu_ovl)
critical_path_ms = serial_sum_ms - overlap_saved_ms
```

---

### Stage 5: Spec & Batching (`E_unique(B)`, Multi-Slot & Draft Amortization)

With draft depth `k` (`draft_k`) and per-token acceptance `alpha` (`draft_alpha`), verify batch size per slot is `B_slot = 1 + k` and total verify batch across concurrent slots is `B_tot = n_slots * (1 + k)`:

```text
E[a]            = alpha * (1 - alpha^k) / (1 - alpha)
tokens_per_step = n_slots * (1 + E[a])
```

- **Dense Weights & Shared Blocks:** read **1x** across all `B_tot` tokens (`weight_ms / tokens_per_step`).
- **KV Cache:** read **`n_slots * KV(context_len)`** per step (`1x` per active slot).
- **MoE Routed Experts (`E_unique(B_tot)`):** distinct experts activated across `B_tot` tokens follow Zipf-weighted XShare coupon-collector expectation (bounded in `[k_active, min(E, B_tot * k_active)]`, or overridden directly by `measured_e_unique`):

```text
E_unique(B_tot) = sum_{i=1..E} [ 1 - (1 - p_i)^B_tot ],   p_i ~ i^(-zipf_alpha), sum(p_i) = k_active
```

Net speculative speedup is reported as `spec_effective_multiplier = T_b1 / critical_path_ms`. When `E_unique(B)` explodes faster than `1 + E[a]`, `spec_effective_multiplier < 1.0` triggers `SPEC_VERIFY_BOUND`.

---

### Stage 6: Measured Reality & Context-Length Crossover (`diagnose_residual`, `compute_context_sweep`)

`diagnose_residual(...)` compares Stage 1..5 predictions against real hardware telemetry (`measured_tok_s`, `ORION_LAYER_PROFILE=1` per-op buckets, and direct sensors):

```text
measured_ms   = 1000 / measured_tok_s
residual_ms   = measured_ms - predicted_ms
explained_pct = max(0, 100 * (1 - |residual_ms| / max(measured_ms, predicted_ms)))
```

It classifies the primary physical wall into one of 7 deterministic classes (`MEMORY_BOUND_VRAM`, `MEMORY_BOUND_DDR4`, `PCIE_BOUND`, `KV_CACHE_BOUND`, `LAUNCH_BOUND`, `SPEC_VERIFY_BOUND`, `UNEXPLAINED_OVERHEAD`) and outputs ranked **Actionable Levers** tagging exactly which `Stage 1..6` each fix optimizes.

`compute_context_sweep` evaluates `context_len` across `[512, 2048, 4096, 8192, 16384, 32768, 65536]` and analytically solves the exact context length `kv_crossover_ctx` where KV-cache read time overtakes model weight read time:

```text
kv_crossover_ctx = (T_weights - T_kv_swa_cap) / slope_kv_global_ms_per_tok
```

---

## 4. Real Orion P52 Kernel Bugs Pinpointed by Residual Attribution

1. **Slice M6 (`MMQ J=8` Tail-Wave & Register Stall -> `+7.26%` / `+13.34%` code):**
   The Stage 4/6 residual on `Gemma-4-E2B-MTP` (`B=4` verify) and `LFM3-1.7B` exposed GPU `dense_gpu` running far below `82.4 GB/s` GDDR5 (`eta = 0.489` vs `0.815`). Replacing `MMQ J=8` (`4 BAR.SYNC`, idle SMs on narrow `N=512` tail waves) with weight-reusing multi-column `Q4_0 MMVQ` (`0 B` SMEM, `0` barriers, `<= 64` regs) delivered `+7.26%` 5-domain (`+13.34%` code, `6/6 BIT_EXACT`) on `Gemma-4-E2B` and `+3.50%` on `LFM2.5-24B`.
2. **Slice M7b (192 Unfused TopK Router Kernels -> `-20.7%` Launch Time):**
   On `Inkling-2-Mini`, per-op profiling exposed anomalous Stage 4 launch overhead (`5.07 ms/eval` across tiny router ops). Extending `ggml_cuda_topk_moe_fusion` to fuse `GGML_OP_SCALE(scale=1.0, bias>0)` alongside `GGML_OP_CLAMP` eliminated **192 unfused router kernels per eval** and cut `gpu_launch` by `20.7%` (`5.07 -> 4.02 ms/eval`). Coupled with `M7a` OpenMP barrier collapse (`gemma4-26b` CPU barriers `-92.6%`, `113.0 -> 8.4 ms`), Scoped Slice M7 achieved `+4.18%` (`6/6 BIT_EXACT`) on `Gemma-4-26B`.
3. **Wave-5 Profiler Flush Bug (`Inkling-2` `-10.9%` Residual):**
   As documented in [System Model v3.2](SYSTEM_MODEL_V3_2.md), a `+20 ms` gap between modeled and measured step time traced directly to a synchronization flush bug inside the profiler path.

---

## 5. Worked Examples Across 3 Hardware Tiers

All 5 built-in presets run purely from first principles via `explain_preset(name)` or `rooflab explain --demo` (zero live GPU required):

| Preset | Hardware Tier | Traffic (`MB/tok`) | Stage 3 Ideal | Stage 4 Tax | Pred (`t/s`) | Meas (`t/s`) | Explained | Primary Limit | KV Crossover |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| `gemma4-e2b-mtp` | P52 `sm_61` 4 GiB | `848.5` | `10.30 ms` | `+2.91 ms` | `70.36` | `70.12` | `99.7%` | `MEMORY_BOUND_VRAM` | `~1,082,711` |
| `lfm3-1.7b-dflash` | P52 `sm_61` 4 GiB | `773.6` | `9.39 ms` | `+5.69 ms` | `56.34` | `52.13` | `92.5%` | `MEMORY_BOUND_VRAM` | `~269,749` |
| `gemma4-26b-mtp` | P52 `sm_61` 4 GiB | `1748.4` | `29.56 ms` | `+16.64 ms` | `24.01` | `28.84` | `83.3%` | `MEMORY_BOUND_VRAM` | `~306,518` |
| `rtx3090-llama3-8b` | RTX 3090 `24 GiB` | `6023.0` | `7.00 ms` | `+1.63 ms` | `115.87` | `126.00` | `92.0%` | `MEMORY_BOUND_VRAM` | `~31,250` |
| `m4max-qwen-32b` | M4 Max `64 GiB` UMA | `22542.3` | `41.29 ms` | `+7.96 ms` | `20.31` | `21.40` | `94.9%` | `MEMORY_BOUND_VRAM` | `~66,944` |

Notice on `m4max-qwen-32b` (`is_unified_memory=True`), `pcie_staging_ms == 0.0` strictly, and `rtx3090-llama3-8b` drops from `142.8 t/s` (`ctx=512`) to `41.3 t/s` (`ctx=65536`) after crossing its `31,250`-token KV crossover (`KV_CACHE_BOUND`).

---

## 6. Integrating `ORION_LAYER_PROFILE=1` & Live Hardware Sensors

When `ORION_LAYER_PROFILE=1` is enabled on `llama-server`, `/metrics` exports real EWMA per-op timings:

```prometheus
orion_layer_profile_enabled 1
orion_layer_op_ms{op="attn_kv"} 5.42
orion_layer_op_ms{op="ssm"} 0.00
orion_layer_op_ms{op="dense_gpu"} 1.15
orion_layer_op_ms{op="moe_cpu"} 19.80
orion_layer_op_ms{op="moe_gpu"} 3.90
orion_layer_op_ms{op="pcie_copy"} 0.45
orion_layer_op_ms{op="topk"} 2.85
orion_layer_op_ms{op="draft_verify"} 1.20
orion_layer_op_ms{op="other"} 0.40
```

Passing those Prometheus buckets plus optional zero-root Linux hardware sensor metrics (`[IMC]` DDR4 GB/s, `[RAPL]` `joules_per_tok`, `[NVML]` `measured_pcie_gbps`, `[CUDA-EV]` `gpu_idle_ms`, `orion_moe_cache_hit_ratio`, and `[ITL]` `p50/p95/p99`) into `diagnose_residual(...)` feeds directly into `rooflab xray` and `rooflab live`:

```python
from orion_opt_lab.layer_model import explain_preset, diagnose_residual, render_xray_terminal

report = explain_preset("gemma4-26b-mtp")
diag = diagnose_residual(
    report,
    measured_tok_s=28.84,
    measured_ops_ms={"attn_kv": 9.8, "moe_cpu": 16.4, "moe_gpu": 5.2, "topk": 2.1, "other": 1.17},
    measured_ddr4_gbps=29.8,
    measured_joules_per_tok=1.42,
    measured_itl_p50_ms=33.8,
    measured_itl_p99_ms=41.2,
)
print(render_xray_terminal(report))
```

See [layer_model.py](../orion_opt_lab/layer_model.py) and [test_layer_model.py](../tests/test_layer_model.py) for the complete pure-stdlib implementation and verification suite.
