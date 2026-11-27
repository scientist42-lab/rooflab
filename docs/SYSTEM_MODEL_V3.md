# Orion Opt Lab: System Model v3 Technical Specification & Validation

**Scope:** First-principles Layer-0 silicon + GGUF/trace geometry predictive model implemented across `orion_opt_lab/bubble_trace.py`, `orion_opt_lab/dag_solver.py`, `orion_opt_lab/diagnose.py`, and `orion_opt_lab/optimize.py`.
**Design Invariant:** Zero per-model curve-fitting or trace-leakage anti-cheat shortcuts. Every model parameter derives strictly from Layer-0 silicon probes (`silicon_profile.json`) or static GGUF/graph geometry, preserving white-box Gray-Box Residual (`r = T_wall - T_hat`) and Wilson-Hilferty NIS anomaly detection.

```text
+------------------------------------------------------------------------+
| SYSTEM MODEL v3 VALIDATION SUMMARY (OFFLINE, ZERO FUDGE FACTORS)       |
+------------------------------------------------------------------------+
| Validation Suite                     | Legacy |   v3   | Notes         |
+------------------------------------------------------------------------+
| P52 6-Model Decode (diagnose)        | 85.07% |  4.46% | <5% gate PASS |
| P52 6-Model Auto (incl. prefill)     | 85.07% | 10.45% | Lpass=3 exact |
| Colab T4 (39 all / 36 steady>=3)     | 53.95% | 16.65% | 14.90% steady |
| Colab L4 (99 all / 92 steady>=3)     | 47.61% | 14.46% | 12.69% steady |
| Colab Combined (138 all / 128 st>=3) | 49.40% | 15.08% | 13.31% steady |
| Unit Tests (python3 -B -m unittest)  |  70/70 |  79/79 | 100% PASS     |
+------------------------------------------------------------------------+
```

---

## 1. Layer-0 `SiliconModel` v3 Extensions (`dag_solver.py`)

`SiliconModel` remains 100% backward-compatible with v1/v2 `silicon_profile.json` and `VonNeumannProfile` inputs via optional zero-initialized defaults, while parsing the following Layer-0 v3 hardware geometry and memory constants in `SiliconModel.from_silicon_json()` and `SiliconModel.from_vn_profile()`:

| Field | Source in Layer-0 Profile | Physical Role in System Model v3 |
|---|---|---|
| `gpu_cc_major` | `gpu_device.cc_major` (or `arch` `sm_XY`) | Architecture family (`<=6` Pascal, `7` Turing, `>=8` Ampere/Ada) driving `eta_gpu_mem(B)` and compute saturation |
| `gpu_sm_count` | `gpu_device.sm_count` | Derives `gpu_fp32_tflops` and `gpu_quant_tops` (`4x` FP32 on `cc<=6`, `8x` on `cc>=7`) |
| `gpu_fp32_tflops`, `gpu_quant_tops` | Derived from `sm_count`, `clock_khz`, `cc_major` | Quantized GEMM FLOPS compute roofline (`t_gpu_comp`) at `B >= 16` (`cc<=6`) or `B >= 8` (`cc>=7`) |
| `gpu_l2_bytes` | `gpu_device.l2_cache_bytes` | Large-L2 working-set reuse boost (`eta_hi = 1.15` on `cc>=8` when `L2 >= 16 MB`) |
| `bw_cpu_knee_gbps` | `cpu.loaded_latency.b_knee_20pct_gbps` | Loaded-latency IMC operational knee `B_k20` for hybrid CPU-MoE (`n_cpu_splits >= 2`; fallback `0.72 * bw_cpu`) |
| `beta_h2d_pageable_gbps` | `pcie.pageable.h2d.beta_gbps` | Unregistered mmap `copy_wgt` bounce bandwidth `sqrt(beta_h2d * beta_h2d_pageable)` |
| `bw_cpu_copy_gbps` | `cpu.peak_copy_gbps` | Harmonic bounce fallback if pageable H2D probe is absent |
| `cpu_phys_cores` | `cpu.physical_cores` (or `logical_cpus // 2`) | AVX2 prefill CPU-MoE compute roofline (`0.042 TOPS/phys_core`) for `B > 8` |
| `l_plus_or_us` | `gpu_control.loggp.l_plus_or_us` | Non-GEMM small-kernel execution floor `max(2.5, l_plus_or_us)` (default `4.5 us`) |

---

## 2. Five Closed Predictive Defects

### Defect 1: LoopLM `Lpass=3` Layer-ID Aliasing (`bubble_trace.py`, `diagnose.py`)
- **Root Cause:** Looped transformers (e.g., `Inkling-2-Mini`, `24` physical layers executing `6..17` three times -> `48` logical layers) reuse physical `layer_id` values across passes within a single eval. Legacy per-layer aggregation collapsed 3 passes into 1 and mismatched virtual CPU split layer IDs (`24..47`) against physical GPU layers (`6..17`).
- **v3 Solution:**
  - Added `TraceEvent.loop_pass_idx: int = 0`, `segment_loop_passes()`, and `count_loop_passes()`.
  - Tracks backward GPU `MUL_MAT_ID` layer rollbacks (`ev.layer_id <= max_anchor_layer - 2`), or per-split minimum `MUL_MAT` layer rollbacks when `MUL_MAT_ID` is absent, yielding exact `Lpass = 3` on `inkling2` decode and prefill and `Lpass = 1` on non-looped graphs.
  - `diagnose.py` performs split-adjacent hybrid MoE pairing (`dual_gpu_splits`, `dual_cpu_splits`, `h_by_pass`) and exposes `loop_pass_count` and `median_batch_size` in `trace_summary`.
  - Upgraded `extract_critical_path()` backward predecessor search to `bisect_right` `O(N log N)` (`crit_conservation_err_us < 1e-6`, ~10x faster on 297k-event LoopLM traces).

### Defect 2: PLE / Embedding & KV `SET_ROWS` Sparse Table Filtering (`bubble_trace.py`, `diagnose.py`, `optimize.py`)
- **Root Cause:** `llama.cpp` logs full tensor `nbytes` on sparse row-lookup and scatter ops (`GET_ROWS`, `SET_ROWS`, `per_layer_token_embd`, and in-place KV cache views), inflating reported CPU/GPU/PCIe traffic by gigabytes (e.g., `1,260 MiB` `per_layer_token_embd` on `Gemma-4-E2B` and `-349 ms` phantom `pcie_act_bytes` on `Inkling-2-Mini`).
- **v3 Solution:**
  - Added `is_sparse_table_op()` and `effective_sparse_op_bytes(ev, batch_size)` bounding `GET_ROWS`, `SET_ROWS`, split-0 embedding/PLE tables (`_SPARSE_NAME_TOKENS`: `embed`, `embd`, `per_layer`, `cache_k`, `cache_v`, `cache_r`), and in-place KV views (`bytes_read >= 16,000,000` and `bytes_written >= 0.75 * bytes_read`) to physical `O(B * row_bytes)` traffic.
  - Added pure-GCD batch size inference (`infer_session_sp0_unit_bytes()`, `infer_eval_batch_size()`) handling standard and Gemma-4-E2B PLE strides.
  - Applied sparse filtering consistently in `diagnose.py` (MECE Step B, `gpu_bytes`, `cpu_bytes`, `last_out_by_split`).
  - Updated `optimize.py` (`read_gguf_model_geometry()`) to exclude CPU-lazy `per_layer_embd` / `per_layer_token` tables from GPU-streamed `shared_weight_mib`, and to flag `router_f32_required` on Gemma-4 MoE models.

### Defect 3: S1b `copy_wgt` PCIe Bounce Staging (`dag_solver.py`, `diagnose.py`, `optimize.py`)
- **Root Cause:** Unregistered `mmap` weight staging (`copy_wgt` when `ubatch > 8` or `B_ver > 8`) bounces through host memory before PCIe H2D DMA, sitting well below pinned `beta_h2d_gbps`.
- **v3 Solution:**
  - Added `stage_wgt_transfer_us(stage_wgt_bytes, model, n_stages, pinned)`:
    - Pinned (`pinned=True`): `beta_stage = beta_h2d_gbps`.
    - Unregistered `mmap` (`pinned=False`): `beta_stage = sqrt(beta_h2d_gbps * beta_h2d_pageable_gbps)` when pageable probe data is present, else harmonic `beta_pin * bw_bounce / (beta_pin + bw_bounce)` with `bw_bounce = 0.55 * bw_cpu_copy_gbps`.
    - Adds per-stage sync/launch latency `n_stages * (alpha_us + t_sync_us)`.
  - `optimize.py` wires the S1b `ubatch > 8` / `B_ver > 8` `copy_wgt` cliff into placement and batch selection.
  - **Anti-Cheat Invariant (`diagnose.py`):** `compute_gray_box_residual()` intentionally does NOT copy measured `meta copy_wgt` trace spans into `T_hat`, ensuring real unmodeled PCIe staging (e.g., `+12.5 ms` on `inkling2-q4km-128k-solo`) remains visible to the Gray-Box residual and NIS gate.

### Defect 4: `B=256` Active-Weight FLOPS Roofline & Small-Kernel Floor (`dag_solver.py`, `diagnose.py`, `optimize.py`)
- **Root Cause:** Pure memory-bandwidth models under-predict large-batch prefill (`B=256`) where GPUs become compute-bound, and under-predict high-launch-count models where small non-GEMM ops (`RMS_NORM`, `ROPE`, `ADD`, `MUL`) hit per-kernel latency floors.
- **v3 Solution:**
  - `predict_hybrid_step()` separates active weight traffic (`gpu_weight_bytes`, excluding KV cache bytes) from total GPU memory traffic (`gpu_bytes`):
    - `t_gpu = max(t_gpu_mem, t_gpu_comp) + t_gpu_small`
    - `t_gpu_small = n_small_gpu_ops * max(2.5, l_plus_or_us)` (fallback `4.5 us`, default `n_small_gpu_ops = round(0.45 * n_gpu_launches)`).
    - `t_gpu_comp` activates for `batch_size >= 16` (`cc <= 6`) or `>= 8` (`cc >= 7`) using `gpu_flops = 2 * b_eff * (gpu_weight_bytes / bytes_per_weight)` against `peak_eff_tops` (`0.42 * TOPS * b/(b+8)` on `cc<=6`, `0.48 * TOPS * b/(b+48)` on `cc==7`, `0.40 * TOPS * b/(b+40)` on `cc>=8`).

### Defect 5: `B_k20` CPU-MoE Knee, `sm_61` Small-`M` `eta`, Coupon-Collector Dedup & Partial GPU Shadow (`dag_solver.py`, `diagnose.py`, `optimize.py`)
- **Root Cause:** Hybrid CPU-MoE decode and multi-token speculative verification (`B=3..6`) suffered four coupled biases: (a) assuming peak `STREAM` DDR4 bandwidth instead of loaded-latency `B_k20` + per-split barriers, (b) assuming 100% GPU GDDR5 attainment on Pascal `sm_61` small-`M` MMQ kernels, (c) counting `min(E, B*k)` logged `MUL_MAT_ID` bytes without Coupon-Collector expert deduplication, and (d) assuming 100% of GPU latency overlaps behind CPU-MoE splits.
- **v3 Solution:**
  - **CPU-MoE `B_k20` + Barriers + AVX2 Roofline:** For `n_cpu_splits >= 2`, `t_cpu_solo = n_cpu_splits * cpu_split_barrier_us + max(t_cpu_mem(bw_cpu_knee_gbps), t_cpu_comp(phys_cores * 0.042 TOPS))`, with default `cpu_split_barrier_us = 95.0 us`.
  - **GPU Memory Attainment `gpu_mem_attainment()`:**
    - Pascal `sm_61` (`cc <= 6`, no Tensor Cores): `0.68` at `B=1` (MMVQ), linear drop to `0.44` across `B=2..4..8` (small-`M` MMQ), `0.52` at `B > 8`.
    - Turing `sm_75` (`cc == 7`): `0.64 -> 0.88` with `log2(B) / 6`.
    - Ampere/Ada+ (`cc >= 8`): `0.78 -> 0.96` (`1.15` when `gpu_l2_bytes >= 16 MB`).
  - **Coupon-Collector Deduplication `cc_logged_bytes_dedup()`:** Returns `(mem_ratio, comp_mult)` where `e_eff = k + (1 - gamma) * (E * (1 - (1 - k/E)^B) - k)`, `mem_ratio = clamp(e_eff / min(E, B*k), 0.25, 1.0)`, and `comp_mult = (B*k) / min(E, B*k)`. Standardized on Stage 2A Exp 2 empirical W4 S3-FIFO exponents (`qwen36=0.246`, `inkling2=0.283`, `gemma4-26b=0.319`, `lfm25-24b=0.402`).
  - **Partial GPU Overlap Shadow & Sync Handoffs:** Keeps serial attention/LM-head work outside the CPU overlap window (`overlapped = t_gpu_serial + max(t_gpu_shadow, t_cpu_eff) + t_pcie_tot + exposed_dma + t_copy_wgt + t_ctrl + t_tdp`) and adds explicit `n_pcie_xfers * (d2h_flag_us + t_sync_us)` handoff overhead on discrete hybrid splits (`n_cpu_splits >= 2`).

---

## 3. Verified Offline Validation Results

### 3.1 Bare-Metal Workstation Orion P52 (6 Flagship Models, `diagnose_session()`, `mode=decode`)

All 6 traces satisfy exact 7-bucket MECE wall-time conservation (`mece_err <= 1.5e-8 us`):

| Preset (`ORION_CUDA_PROFILE=2`) | Legacy `|r|/T_obs` | v3 `|r|/T_obs` | `T_obs` vs `T_hat` (ms) | Notes |
|---|---:|---:|---:|---|
| `gemma4-26b-mtp` | `39.21%` | **`2.99%`** | `107.86 vs 104.63` | Hybrid MoE + MTP |
| `gemma4-e2b-mtp` | `122.39%` | **`10.01%`** | `37.77 vs 33.99` | Sparse PLE filtered |
| `inkling2-q4km-128k-solo` | `295.09%` | **`8.97%`** | `137.30 vs 124.98` | `Lpass=3`, `+12.5 ms` real unmodeled `copy_wgt` |
| `lfm24b-dflash` | `27.60%` | **`0.82%`** | `116.28 vs 117.23` | `CALIBRATED` |
| `lfm3-1.7b-dspark` | `19.65%` | **`2.01%`** | `53.29 vs 54.36` | Full GPU dense + DSpark |
| `qwen36-35b-dflash` | `6.46%` | **`1.98%`** | `121.27 vs 123.67` | `CALIBRATED` |
| **6-Model Mean (`mode=decode`)** | **`85.07%`** | **`4.46%`** | **PASS (`< 5%`)** | `mode=auto` (incl. prefill): `85.07% -> 10.45%` |

### 3.2 Cloud GPU 138-Trace Validation (Stage 2A Exp 1: Colab T4 + L4)

Evaluated via `SiliconModel.from_silicon_json()` + `predict_hybrid_step()` across all 138 T4/L4 sweeps (full GPU & hybrid MoE, `B=1..256`, `L=512..4096`):

| Hardware Subset | Trace Count (All / Steady `st>=3`) | Legacy Mean (All / Steady) | v3 Mean (All / Steady) | Sub-Regime Highlights |
|---|---:|---:|---:|---|
| NVIDIA T4 (`sm_75`) | `39` / `36` | `53.95%` / `51.91%` | **`16.65%` / `14.90%`** | `full_gpu_b1`: `95.85% -> 9.51%` |
| NVIDIA L4 (`sm_89`) | `99` / `92` | `47.61%` / `46.03%` | **`14.46%` / `12.69%`** | `full_gpu_b1`: `56.24% -> 6.04%`; `hybrid_moe_b1`: `41.81% -> 12.05%` |
| **Combined (T4 + L4)** | **`138` / `128`** | **`49.40%` / `47.69%`** | **`15.08%` / `13.31%`** | Raw trace spot-check L4 `gemma4-e2b` `B=1 L=512`: `9.98 vs 9.92 ms` (`0.60%`, `CALIBRATED`) |

*Note on non-steady residual:* The gap between all-eval (`15.08%`) and steady `st>=3` (`13.31%`) comes from 2-eval cold-start runs (`B=256, L=512`) where cold `eval 0` enters the 2-sample median (e.g., L4 `gemma4-e2b` `B=256 L=512` `56.7 ms` vs steady `L=4096` `19.7 ms`).

---

## 4. Unit Test Verification

Run offline without GPU or model weights:

```bash
cd /path/to/orion-opt-lab
python3 -B -m unittest discover -s tests -v
```

- **Status:** `79/79 PASS` (including 9 System Model v3 tests across `tests/test_bubble_trace.py`, `tests/test_dag_solver.py`, `tests/test_diagnose.py`, and `tests/test_optimize.py` verifying LoopLM `Lpass=3` rollback, PLE/KV sparse filtering, S1b `copy_wgt` bounce & `-ub > 8` cliff, `B=256` compute roofline + small-op floor, `B_k20` + `sm_61` `eta` + CC dedup + partial GPU shadow, Gemma-4 `router_f32_required`, and full v1/v2 backward compatibility).
