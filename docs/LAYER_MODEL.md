# The 5-Layer Physical System Model & X-Ray (`rooflab v0.4`)

> Return to [How `rooflab` Works](HOW_IT_WORKS.md) | View [System Model v3.2](SYSTEM_MODEL_V3_2.md) | Read [Orion P52 Case Study](ORION_P52_CASE_STUDY.md) | Explore [Hardware Field Guides](HARDWARE_GUIDES.md)

A single `tokens/s` benchmark number is a black box. Two configurations can both print `28.8 tok/s` while sitting on completely different physical walls: one bottlenecked by DDR4 routed-expert traffic on CPU, another stalled on an uncoalesced `MMQ` GPU tile or 192 unfused router kernels, and a third silently losing half its speed to an overflowing KV cache or CUDA-Graph skip cliff.

`orion_opt_lab/layer_model.py` (`rooflab xray` / `rooflab explain`) replaces black-box guesswork with an analytical **5-Layer Physical X-Ray** (`L1 -> L5`) implemented in pure Python `>= 3.10` standard library (`0` third-party dependencies, `0` curve-fitting). It decomposes every millisecond per token into physical bus transfers, kernel efficiency losses, cache-spill penalties, DAG sync bubbles, and speculative verify math, then compares the modeled stack against live measurements (`E2E tok/s`, `ORION_LAYER_PROFILE=1` per-op telemetry, and hardware IMC/RAPL/NVML sensors).

```text
  L1. Silicon & Bus Roofs   (VRAM GB/s, RAM GB/s, PCIe H2D/D2H, TFLOPS, L2/L3, Launch Floor)
           |
           v
  L2. Placement & Memory    (L0..L_{N-1} GPU/UMA/CPU, MoE MRC Hit%, GQA/MLA/SWA/SSM KV, n_slots, Swap)
           |
           v
  L3. Per-Layer Cost Stack  (Attn+KV, SSM, Dense FFN, MoE GPU/CPU, PCIe, LM Head, DAG Critical Path)
           |
           v
  L4. Kernel Efficiency     (Realized eta per op, quant_alu_eta, L2/L3 cache thrash, Launch Overhead)
           |
           v
  L5. Speculation & Prefill (Draft + Verify B=1+k vs 1+E[a], E_unique(B), 2D-Roofline TTFT)
           |
           v
  Measured vs. Modeled Residual  --->  Exact Bottleneck Class + Ranked +tok/s Next Wins
```

---

## 1. Why Black-Box `tok/s` Hides Real Bottlenecks

Consider three common failure modes invisible to a raw `tokens/s` timer:

1. **Masking Kernel Inefficiency Behind "Expected" Speed:** When `LFM3-1.7B` or `Gemma-4-E2B` runs speculative verification (`B = 4..7`), `MMQ J=8` pads an 8-column shared-memory tile with 4 barriers (`BAR.SYNC`) and leaves SMs idle on narrow widths (`tail-wave`), realizing only `~49%..63%` of GDDR5 bandwidth while `tok/s` looks "normal". Only comparing observed latency against the `L1` bus ceiling and `L4` kernel efficiency (`eta`) exposes the missing `10..20 ms`.
2. **Misattributing Host Dispatch & Router Launches:** In `Inkling-2-Mini` (`48` looped layers), 192 tiny unfused TopK scaling/normalization kernels per eval added over `1 ms` of pure GPU launch/execution overhead (`20.7%` of `gpu_launch`) with almost zero bytes moved.
3. **Silent Context & Multi-Slot Phase Transitions:** A model that is `MEMORY_BOUND_VRAM` at `ctx = 2048` crosses its `kv_crossover_ctx` and turns `KV_CACHE_BOUND` at `32K` or under `n_slots = 4` concurrent slots, or trips the CUDA-Graph free-VRAM floor (`skip_low_vram > 0`) and drops `20%` overnight.

By modeling what the hardware *should* achieve from first principles, any discrepancy between `predicted_ms` and `measured_ms` points directly to a concrete software, kernel, placement, or thermal defect.

---

## 2. The 5-Layer Physical Model & Exact Equations

### Layer 1: Silicon & Bus Roofs (`SiliconRoofs`)

`L1` captures the physical ceilings of the host machine via `load_silicon_roofs(profile_path)` (supporting `silicon_profile_v4.json`, `profiles/*.json`, flat dicts, or safe synthetic `PRIOR` fallback with `measured=False`):

| Parameter | Physical Meaning | Discrete Example (P52) | UMA Example (M4 Max) |
|---|---|---:|---:|
| `vram_gbps` | Sustained GPU memory read BW | `82.41 GB/s` (`GDDR5`) | `546.0 GB/s` (shared) |
| `ram_gbps` | Sustained host DRAM read BW | `34.50 GB/s` (`DDR4`) | `546.0 GB/s` (shared) |
| `pcie_h2d_gbps` / `pcie_d2h_gbps` | Pinned PCIe transfer BW | `12.83 / 13.08 GB/s` | `0.0 / 0.0 GB/s` (zero copy) |
| `launch_floor_us` | Host kernel launch / small-op floor | `3.07 us` | `3.50 us` |
| `gpu_tflops_fp16` / `cpu_gflops_avx2` | Compute FLOPS ceilings (2D prefill) | `3.10 TF / 320 GF` | `54.0 TF / 520 GF` |
| `gpu_l2_mib` / `cpu_l3_mib` | On-die cache capacities | `1.0 / 9.0 MiB` | `24.0 / 48.0 MiB` |
| `is_unified_memory` | Zero-PCIe UMA pool flag + `uma_pool_alpha` | `False` (`0.0`) | `True` (`0.14`) |

When `is_unified_memory=True` and both CPU and GPU execute concurrently, shared memory-controller contention scales effective bus bandwidth by:

```text
BW_eff = BW_solo / (1 + uma_pool_alpha)
```

---

### Layer 2: Placement & Memory Map (`LayerPlacement`, `MemoryMap`)

`L2` accepts any model geometry (`ModelSpec` or `model_fit.FitModelSpec` or standalone dict) and assigns every layer `L0..L_{N-1}` to `"GPU"`, `"UMA"`, `"HYBRID_GPU_SHARED_CPU_MOE"`, or `"CPU"`:

1. **KV-Cache Sizing Across 4 Attention Modes (`n_slots >= 1`):**
   - **Standard GQA/MQA:** `KV_layer = 2 * n_head_kv * head_dim * kv_quant_bytes * context_len * n_slots`
   - **Sliding-Window Attention (SWA):** replaces `context_len` with `min(context_len, sliding_window)`
   - **DeepSeek MLA (`is_mla=True`):** compresses K+V into `(kv_lora_rank + qk_rope_head_dim) * kv_quant_bytes * context_len * n_slots` (typically `~10x..50x` smaller than standard GQA)
   - **Hybrid SSM / DeltaNet / Mamba (`n_ssm_layers`):** `KV_layer = 0` (fixed recurrent state only, zero context growth)
2. **MoE Hot-Cache Hit Rate via Empirical MRC & Multi-Slot Dilution:**
   For hybrid MoE (`shared + attention + KV` in VRAM, routed experts in DDR4 + hot cache of size `moe_cache_mib` in VRAM), cache fraction `f_c = min(1, moe_cache_mib / routed_experts_total_mib)` predicts hit rate via the Stage-2A calibrated Miss Rate Curve, diluted across `n_slots` concurrent requests (or overridden directly via `measured_moe_hit_rate`):

   ```text
   hit_rate = (f_c ^ mrc_gamma) / (1 + 0.18 * (n_slots - 1))
   ```

3. **Swap & Graph-Cliff Safety:** Checks `total_vram_used_mib <= vram_budget_mib`, `total_ram_used_mib <= ram_budget_mib`, and discrete `free_vram_mib >= graph_vram_floor_mib` (`swap_risk` in `NONE | LOW | HIGH | OOM`).

---

### Layer 3: Per-Layer Cost Breakdown, Critical-Path DAG Overlap & 2D Prefill

For each layer `L_i` and output token, `TokenLatencyBreakdown` separates cost (in `ms/tok`) into additive physical buckets:

```text
T_read_ms(bytes, BW_bus, eta) = (bytes / 1e9) / (BW_bus * eta) * 1000
```

- `attn_kv_gpu_ms`: GPU attention Q/K/V/O projections + KV-cache scan at `context_len * n_slots`
- `ssm_state_ms`: SSM/DeltaNet/Mamba projection + fixed state read (`0` KV scan)
- `dense_ffn_gpu_ms`: dense FFN (`gate + up + down`) or MoE shared expert on GPU
- `moe_gpu_ms`: routed experts hitting VRAM cache (or full-resident MoE on GPU/UMA)
- `moe_cpu_read_ms`: routed expert cache misses streamed from host DDR4/DDR5
- `cpu_dense_ms`: CPU-resident dense/attention layers when `ngl < n_layers` or `CPU_ONLY`
- `pcie_staging_ms`: PCIe D2H + H2D activation handoff + `2 * pcie_alpha_us` latency across split boundaries (**strictly `0.0` when `is_unified_memory=True`**)
- `embed_lm_head_ms`: output `lm_head` vocabulary projection scan
- `launch_overhead_ms`: L4 kernel dispatch / small-op floor (`eff_launch_us * ops_per_layer`)
- `spec_overhead_ms`: L5 amortized speculative draft cost

#### Critical-Path DAG Overlap vs. Hard Sync Barriers

When CPU MoE and GPU shared/cache operations overlap asynchronously between hard sync barriers (`overlap_efficiency in [0, 1]`), wall latency follows the DAG critical path rather than the naive serial sum:

```text
serial_sum_ms    = sum(all L3 + L4 + L5 components)
overlap_saved_ms = overlap_efficiency * min(T_gpu_ovl + T_pcie, T_cpu_ovl)
critical_path_ms = serial_sum_ms - overlap_saved_ms
```

#### 2D-Roofline Prefill (`compute_prefill_breakdown`)

For prompt length `L` and `n_slots`, prefill evaluates both **bytes moved** (weights read once + `KV_write(L)`) and **FLOPs executed**, explicitly separating **quadratic `O(L^2)` non-SSM attention** from **linear `O(L)` SSM layers**:

```text
FLOPs_linear = 2 * L * n_slots * active_params
FLOPs_attn   = sum_{global} 2 * d_model * L^2 * n_slots + sum_{swa} 2 * d_model * L * min(L, W) * n_slots
FLOPs_ssm    = n_ssm * 12 * d_model * 64 * L * n_slots

AI           = (FLOPs_linear + FLOPs_attn + FLOPs_ssm) / total_bytes
Ridge        = Peak_FLOPS_eff / Peak_BW_eff
TTFT_ms      = (T_mem^4 + T_comp^4)^(1/4) + T_launch + T_pcie
```

---

### Layer 4: Kernel Efficiency (`KernelEfficiency`) & Cache Hierarchy

Real kernels never achieve `100%` of copy bandwidth. `L4` decomposes realized efficiency `eta` into:

- **Op-Class Attainments:** `gpu_dense_eta`, `gpu_kv_eta`, `cpu_moe_eta`, `pcie_eta`, `gpu_moe_eta`, `ssm_eta`
- **Dequantization ALU Tax (`quant_alu_eta`):** captures bit-unpack instruction pressure on low-ALU devices (`Q8_0 ~ 0.97`, `Q4_0 ~ 0.95`, `Q4_K_M ~ 0.84`, `IQ3_XS ~ 0.72`, `IQ2_XXS ~ 0.65`)
- **L2 / L3 Cache Hierarchy Penalty (`cache_l2_eta`, `cache_l3_eta`):** models bandwidth degradation when multi-token/multi-slot intermediate activation buffers spill past `gpu_l2_mib` or `cpu_l3_mib`:

```text
cache_eta = 1 / (1 + alpha_spill * ln(1 + max(0, working_set_mib / cache_mib - 1)))
```

Total bandwidth lost to kernel inefficiency is reported directly as `bandwidth_lost_ms`, showing users immediately whether replacing `MMQ J=8` (`eta = 0.489`) with `MMVQ Q4_0` (`eta = 0.785`) yields meaningful headroom.

---

### Layer 5: Speculative Decoding, `E_unique(B)` & Multi-Slot Concurrency

With draft depth `k` (`draft_k`) and per-token acceptance `alpha` (`draft_alpha`), verify batch size per slot is `B_slot = 1 + k` and total verify batch across concurrent slots is `B_tot = n_slots * (1 + k)`:

```text
E[a]            = alpha * (1 - alpha^k) / (1 - alpha)
tokens_per_step = n_slots * (1 + E[a])
```

- **Dense Weights & Shared Layers:** read **1x** across all `B_tot` tokens (`weight_ms / tokens_per_step`).
- **KV Cache:** read **`n_slots * KV(context_len)`** per step (`1x` per active slot).
- **MoE Routed Experts (`E_unique(B_tot)`):** distinct experts activated across `B_tot` tokens follow Zipf-weighted XShare coupon-collector expectation (bounded in `[k_active, min(E, B_tot * k_active)]`, or overridden directly by `measured_e_unique`):

```text
E_unique(B_tot) = sum_{i=1..E} [ 1 - (1 - p_i)^B_tot ],   p_i ~ i^(-zipf_alpha), sum(p_i) = k_active
```

Net speculative speedup is reported as `spec_effective_multiplier = T_b1 / critical_path_ms`. When `E_unique(B)` explodes faster than `1 + E[a]`, `spec_effective_multiplier < 1.0` triggers `SPEC_VERIFY_BOUND`.

---

### Context-Length Sweep & `kv_crossover_ctx`

`compute_context_sweep` evaluates `context_len` across `[512, 2048, 4096, 8192, 16384, 32768, 65536]` and analytically solves the exact context length `kv_crossover_ctx` where KV-cache read time overtakes model weight read time (`T_kv(ctx) == T_weights`):

```text
kv_crossover_ctx = (T_weights - T_kv_swa_cap) / slope_kv_global_ms_per_tok
```

Models with **DeepSeek MLA** (`kv_lora_rank`) or **hybrid SSM-Attention** push `kv_crossover_ctx` `5x..15x` higher than standard GQA transformers.

---

## 3. Measured vs. Modeled Residual & Real Orion P52 Kernel Discoveries

`diagnose_residual(breakdown, measured_tok_s, measured_ops_ms=..., ...)` computes:

```text
measured_ms = 1000 / measured_tok_s
residual_ms = measured_ms - predicted_ms
explained_pct = max(0, 100 * (1 - |residual_ms| / max(measured_ms, predicted_ms)))
```

It classifies the primary physical wall into one of 7 deterministic classes (`MEMORY_BOUND_VRAM`, `MEMORY_BOUND_DDR4`, `PCIE_BOUND`, `KV_CACHE_BOUND`, `LAUNCH_BOUND`, `SPEC_VERIFY_BOUND`, `UNEXPLAINED_OVERHEAD`) and ranks concrete next wins with estimated `+tok/s` gain.

### Real Kernel Bugs Exposed by Residual Attribution on ThinkPad P52

1. **Slice M6 (`MMQ J=8` Tail-Wave & Register Stall -> `+7.26%` / `+13.34%` code):**
   The residual on `Gemma-4-E2B-MTP` (`B=4` verify) and `LFM3-1.7B` showed GPU `dense_gpu` running far below `82.4 GB/s` GDDR5 (`eta = 0.489` vs `0.815`). Replacing `MMQ J=8` (`4 BAR.SYNC`, idle SMs on narrow `N=512` tail waves) with weight-reusing multi-column `Q4_0 MMVQ` (`0 B` SMEM, `0` barriers, `<= 64` regs) delivered `+7.26%` 5-domain (`+13.34%` code, `6/6 BIT_EXACT`) on `Gemma-4-E2B` and `+3.50%` on `LFM2.5-24B`.
2. **Slice M7b (192 Unfused TopK Router Kernels -> `-20.7%` Launch Time):**
   On `Inkling-2-Mini`, per-op profiling exposed anomalous GPU launch latency (`5.07 ms/eval` across tiny router ops). Extending `ggml_cuda_topk_moe_fusion` to fuse `GGML_OP_SCALE(scale=1.0, bias>0)` alongside `GGML_OP_CLAMP` eliminated **192 unfused router kernels per eval** and cut `gpu_launch` by `20.7%` (`5.07 -> 4.02 ms/eval`). Coupled with `M7a` OpenMP barrier collapse (`gemma4-26b` CPU barriers `-92.6%`, `113.0 -> 8.4 ms`), Scoped Slice M7 achieved `+4.18%` (`6/6 BIT_EXACT`) on `Gemma-4-26B`.
3. **Wave-5 Profiler Flush Bug (`Inkling-2` `-10.9%` Residual):**
   As documented in [System Model v3.2](SYSTEM_MODEL_V3_2.md), a `+20 ms` gap between modeled and measured step time traced directly to a synchronization flush bug inside the profiler path.

---

## 4. Worked Examples Across 3 Hardware Tiers

All 5 built-in presets run purely from first principles via `explain_preset(name)` (zero live GPU required):

| Preset | Tier & Topology | Placement & VRAM | Modeled (`t/s`) | Measured (`t/s`) | Explained | Primary Limit | KV Crossover |
|---|---|---|---:|---:|---:|---|---:|
| `gemma4-e2b-mtp` | P52 `sm_61` 4 GiB | `FULL_GPU` (`2,789 MiB`) | `70.36` | `70.12` | `99.7%` | `MEMORY_BOUND_VRAM` | `~1,082,711` (SWA+PLE) |
| `lfm3-1.7b-dflash` | P52 `sm_61` 4 GiB | `FULL_GPU` (`2,528 MiB`) | `56.34` | `52.13` | `92.5%` | `MEMORY_BOUND_VRAM` | `~269,749` (18 SSM) |
| `gemma4-26b-mtp` | P52 `sm_61` 4 GiB | `HYBRID_MOE_CACHE` (`3,242 MiB`) | `24.01` | `28.84` | `83.3%` | `MEMORY_BOUND_VRAM` / `DDR4` | `~306,518` (SWA) |
| `rtx3090-llama3-8b` | RTX 3090 `24 GiB` | `FULL_GPU` (`6,594 MiB`) | `115.87` | `126.00` | `92.0%` | `MEMORY_BOUND_VRAM` | `~31,250` |
| `m4max-qwen-32b` | M4 Max `64 GiB` UMA | `FULL_UMA` (`22,498 MiB`) | `20.31` | `21.40` | `94.9%` | `MEMORY_BOUND_VRAM` | `~66,944` |

Notice on `m4max-qwen-32b` (`is_unified_memory=True`), `pcie_staging_ms == 0.0` strictly, and `rtx3090-llama3-8b` drops from `142.8 t/s` (`ctx=512`) to `41.3 t/s` (`ctx=65536`) after crossing its `31,250`-token KV crossover (`KV_CACHE_BOUND`).

---

## 5. Integrating `ORION_LAYER_PROFILE=1` & Live Hardware Sensors

When `ORION_LAYER_PROFILE=1` is enabled on `llama-server`, the `/metrics` endpoint exports real EWMA per-op timings:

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

Passing those Prometheus buckets plus optional zero-root Linux hardware sensor metrics (`uncore_imc` DDR4 GB/s, RAPL `joules_per_tok`, NVML `measured_pcie_gbps`, `gpu_idle_ms`, `orion_moe_cache_hit_ratio`, and live `ITL` `p50/p95/p99`) into `diagnose_residual(...)` enables `rooflab xray` and `rooflab live` to pinpoint exact per-operator regressions in real time:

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
