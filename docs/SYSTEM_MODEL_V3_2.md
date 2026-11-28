# Orion Opt Lab: System Model v3.2 Technical Specification & Validation

**Scope:** Literature-grounded, falsifiable upgrades over [System Model v3](SYSTEM_MODEL_V3.md) across `orion_opt_lab/instruction_roofline.py`, `orion_opt_lab/dag_solver.py`, `orion_opt_lab/moe_cache_benchmark.py`, `orion_opt_lab/stats_gate.py`, and `orion_opt_lab/holdout_eval.py`.
**Design Invariant:** Zero per-model curve fitting, zero trace-leakage shortcuts, 100% opt-in backward compatibility with v3.1 (`quant_type=None` remains bit-identical to v3.1), and cryptographic SHA-256 hold-out locking. Every model parameter derives strictly from Layer-0 silicon probes (`profiles/*.json`), static GGUF/graph geometry, or pre-registered empirical routing traces.

![Figure 2: Six-Layer Performance Model: Hardware Ceilings to Statistical Verification & 4-GPU Scaling](../assets/figures/fig2_system_model_v33_physics_and_validation.png)

*Figure 2.* **Takeaway / How to read this figure:** Instead of guessing optimizations by trial and error, a 6-layer first-principles measurement and prediction model (`L0` hardware ceilings through `L5` statistical gating) predicts real laptop speed within `2.27%` error on the 5 non-flush models (`3.7%` across all 6 including Inkling-2's `-10.9%` post-fix residual) with zero curve-fitting. **(a)** End-to-end 6-layer stack (`L0 Hardware Ceilings -> L1 Kernel Roofline -> L2 CPU||GPU Schedule -> L3 MoE Cache Model -> L4 Draft & Sampler -> L5 Statistical Gate`). **(b)** GPU roofline chart (`L1`) showing memory bandwidth (`88.1 GB/s`), math units, and the `4x` narrower Load/Store pipe that caps 8-bit batch=6 below the MEM/ALU roof until our occupancy fix delivered `+10.3%` live speed (marking the reverted `-4.1%` stride trick honestly). **(c)** Predicted vs. measured step latency across all 6 models (`v3.3` post-flush-fix validation; `5` non-flush: `2.27%` avg. error, `+0.55%` bias; all `6` incl. Inkling-2 `-10.9%` post-fix after exposing the `+20 ms` profiler flush bug: `3.7%` avg. error). **(d)** Measured VRAM utilization across 4 NVIDIA GPU generations (`P1000 -> T4 -> L4 -> A100-80GB` at `1,717.1 GB/s`: `98.5% / 76.9% / 53.3%`) alongside `L3` skewed expert routing (`62% -> 5.0%` error) and monotonic post-`C3` multi-SM tail-wave efficiency (`L4 B=1` `0.975`; `A100` `+4.1%..+50.1%` and `Blackwell` `+0.0%..+64.2%` split-K headroom across `B=1..8`).

![Figure 3: Sparse-MoE GPU Caching, Drafter Adaptation & Strict Quality Gate (KL <= 0.01)](../assets/figures/fig3_moe_cache_and_speculation_economics.png)

*Figure 3.* **Takeaway / How to read this figure:** Smart GPU expert caching cuts slow PCIe traffic by `68.5-79.3%` at tight `10%` VRAM, tiny `5-10 MiB` drafter adapters boost speculation without touching base weights, and a strict quality gate rejects any change exceeding `0.01` KL divergence. **(a)** Post-`C4` 6-policy GPU expert cache showdown at `10%` VRAM across 4 MoE models: Least-Stale fails (`12.1%`), SIEVE collapses `-22.8 pp` vs. plain LRU in decode loops (`26.9%` vs. `49.7%`), and Orion Cache achieves the highest `10%`-VRAM decode hit rate (`53.7%` vs. fixed S3-FIFO `53.1%`) with `68.5-79.3%` less PCIe upload traffic vs. S3-FIFO (`71.8%` theoretical oracle ceiling). **(b)** Measured miss-rate curves across `1.19M` routing tokens proving the old textbook formula is off by `13-23 pp`. **(c)** 18 trained drafter LoRAs showing `r=8` (`5-10 MiB`) captures `~70%` of max accuracy gain at `25%` VRAM, paired with the `34 MiB` zero-KV drafter learning curve (`1.00 -> 1.39`, `1.66` on code). **(d)** Strict `KL <= 0.01` quality gate separating shipped passes (teal) from rejected quality-drifting experiments (vermilion).

```text
+-----------------------------------------------------------------------------+
| SYSTEM MODEL v3.2/v3.3 UPGRADE & VALIDATION SUMMARY (ZERO PER-MODEL REFIT)  |
+-----------------------------------------------------------------------------+
| Pillar / Validation Suite            |   v3.1   | v3.2/v3.3| Gate / Impact  |
+-----------------------------------------------------------------------------+
| sm_61 FP32 B=1 Roofline Pred vs Obs  | 0.68 pri | 82.38 vs | 0.01% err      |
|                                      |          | 82.39GBs | MEMORY_BW_BND  |
| sm_61 Q4_K B=1 Dequant Bottleneck    | 0.68 pri | 59.20GBs | 35.9% unpack   |
| Live P52 W5-1E-v2 (104r->64r, occ3/4)| baseline | +10.3% / | LFM3 / Qwen3.6 |
|                                      |          | +10.8%   | 3/3 STAT_WIN   |
| P52 Q4_K/Q4_0 5-Model v3.2 dag_solver|  -3.99%  |  -1.22%  | MAPE 4.95->3.0 |
| P52 Fig 2c v3.3 5 non-flush / All-6  |  85.1%v2 | 2.27% /  | +0.55% bias /  |
|                                      |          | 3.7% all | -10.9% ink2    |
| XShare Skewed Occupancy (4 MoE, B=8) |  19.37%  |   4.98%  | -14.39pp MAPE  |
|   Wilson-Hilferty z_WH (4 MoE, B=8)  |  +5.32   |  -0.06   | PASS (|z|<1.96)|
| L3 MoE Cache (12 .mct1, post-C4)     | unverified | W4 10% | -69..-79% PCIe |
| L5 Primary Metric & Hold-Out Lock    | MAPE only| LogRatio | SHA-256 + LB-Q |
| Offline Unit Tests (exports & tools) |  104/104 | 180/180  | 100% PASS      |
+-----------------------------------------------------------------------------+
```

---

## 1. Summary of v3.1 -> v3.2 Architectural Upgrades

System Model v3.1 hardened S1b serial-harmonic `copy_wgt` transfer modeling (`-12.73 pp` `copy_wgt` MAPE), exact multiplicative TDP overlap (`multiplicative_tdp_overlap_us`), and nonparametric A/B gating (`mann_whitney_u_test`, `hodges_lehmann_shift_ci`). System Model v3.2 closes five structural gaps identified in a systematic literature audit across Layers L0-L5:

1. **L0/L1 First-Principles GPU Instruction Roofline (`instruction_roofline.py`, `dag_solver.py`):** Replaces empirical Pascal/Turing/Ada `eta_gpu_mem(B)` lookup priors with Ding & Williams (PMBS@SC19) warp-instruction roofline ceilings and Little's Law occupancy.
2. **L2 XShare Skewed Occupancy & Multiplicative `gamma` Factorization (`dag_solver.py`, `moe_cache_benchmark.py`):** Generalizes uniform coupon-collector occupancy (XShare, Vankov et al., 2026) to heavy-tailed routing `{p_i}` and factorizes static skew from temporal correlation via `(1 - gamma_total) = (1 - gamma_skew)(1 - gamma_temporal)`.
3. **L3 6-Policy MoE Expert Cache Empirical Ladder (`moe_cache_benchmark.py`):** Replays `LRU`, `SpecMD Least-Stale`, `SIEVE`, `S3-FIFO`, `Orion ClassLRU+W4`, and `Belady MIN` (with optimal bypass) across 12 real `.mct1` traces from 4 MoE architectures before modifying C++ eviction code.
4. **L5 Log-Accuracy Ratio, Ljung-Box Whiteness & Bartlett `N_eff` (`stats_gate.py`):** Adopts Tofallis (2015) `ln(pred/actual)` and Hoefler & Belli (SC15) geometric-mean ratios as primary metrics to eliminate MAPE underprediction bias, coupled with Ljung & Box (1978) residual autocorrelation gating and Bartlett effective sample size `N_eff`.
5. **L5 Cryptographic SHA-256 Frozen Hold-Out Protocol (`holdout_eval.py`):** Prevents garden-of-forking-paths overfitting (Gelman & Loken 2014), benchmarking bias (Mytkowicz et al. 2009; van der Kouwe et al. 2019), and NIS noise double-dipping (Chen et al. FUSION 2018) via order-invariant SHA-256 split digests and explicit `model_iteration_count` tracking.

---

## 2. First-Principles GPU Instruction Roofline (L0/L1)

### 2.1 Formulation (`orion_opt_lab/instruction_roofline.py`)

Motivated by Ding & Williams (PMBS@SC19) and Chen (2026, arXiv:2605.30571, showing slower bandwidth-bound GPUs sit near their memory floor so quantized dequantization and effective bandwidth dominate over kernel launch overhead), `predict_instruction_roofline(arch, quant, batch_size)` derives memory-bandwidth attainment `eta_q(B)` from silicon geometry without curve fitting:

- **Warp-Instruction Ceiling & Ridge Point:**
  - `WIPS_eff = N_SM * warp_rate_per_cycle * f_clk * issue_eff`
  - `I_ridge = WIPS_eff / BW_peak` (warp-instructions per weight byte; on `sm_61` Quadro P1000: `18.951 GWIPS / 88.086 GB/s = 0.2151 warp-inst/B`).
- **Quantized Instruction Intensity `I_inst(q, B)`:** Modeled directly from `llama.cpp` `vecdotq.cuh` (`MMVQ`, `B=1`) and `mmq.cuh` (`MMQ`, `B >= 2`) as load/address + bit-unpack (shift/mask/scale/F2F) + `__dp4a`/FMA warp-instructions per weight byte.
- **Latency-Hiding Occupancy (`W_active / W_min`):** Computes exact register- and SMEM-limited active warps/SM (`compute_active_warps_per_sm`) against Little's Law bandwidth-delay product `W_min = (BW_peak * L_vram / N_SM) / (sector_bytes * eff_ilp)`.
- **Minkowski Pipeline Contention (`p = 4`):** Combines `eta_mem = dram_eff * eta_coalesce * eta_occ` and instruction headroom `r_inst = I_ridge / I_inst` smoothly via `eta_pred = (eta_mem^(-p) + r_inst^(-p))^(-1/p)`.

### 2.2 `sm_61` Quadro P1000 Analytical Predictions & Live `W5-1E` Validation

| Kernel (`sm_61`, `BW_peak = 88.09 GB/s`) | `I_inst` (`w-inst/B`) | Unpack Share | Active Warps/SM | Pred BW (`GB/s`) | `eta_pred` | Primary Limiter |
|---|---:|---:|---:|---:|---:|---|
| `FP32` `B=1` (`GEMV`) | `0.0312` | `0.0%` | `64w` | **`82.38`** (obs `82.39`) | `0.935` | `MEMORY_BW_BOUND` |
| `Q8_0` `B=1` (`MMVQ`) | `0.0809` | `9.1%` | `48w` | `74.78` | `0.849` | `MEMORY_COALESCING_BOUND` |
| `Q4_0` `B=1` (`MMVQ`) | `0.1181` | `29.4%` | `48w` | `71.77` | `0.815` | `MEMORY_COALESCING_BOUND` |
| `Q6_K` `B=1` (`MMVQ`) | `0.2286` | `39.6%` | `32w` | `61.14` | `0.694` | `MEMORY_COALESCING_BOUND` |
| **`Q4_K` `B=1` (`MMVQ`)** | **`0.2708`** | **`35.9%`** | `40w` | **`59.20`** | **`0.672`** | **`DEQUANT_INSTRUCTION_BOUND`** |
| `Q4_0` `B=4` (`MMQ`) | `0.3542` | `17.4%` | `16w` | `43.04` | `0.489` | `OCCUPANCY_LATENCY_BOUND` |
| `Q4_K` `B=4` (`MMQ`) | `0.4470` | `21.8%` | `16w` | `37.71` | `0.428` | `INSTRUCTION_BOUND` |
| `Q8_0` `B=8` (`MMQ`, pre-W5-1E `104r`) | `0.3110` | `11.5%` | `16w` (`occ=2` cap) | `55.95` (at `24w`) | `0.635` | `INSTRUCTION_BOUND` / `104r occ=2` |

**Direct Live Bare-Metal Validation (`Slice W5-1E-v2` on Quadro P1000 `sm_61`):**
Guided directly by this roofline diagnosis, `Slice W5-1E-v2` (`ORION_DISABLE_W5_MMQ=1`) raised `sm_61` `MMQ` `J=8..32` tile occupancy from `occ=2` (`16w`) to `occ=3/4` (`24w..32w`, cutting `Q8_0 J=8` from `104r` to `64r` with `0 B` PTX spill) plus selective `#pragma unroll` and a large-batch prefill fallback guard. Controlled 3-pair alternating A/B gating (`AB/BA/AB`, `3,896/3,896` `test-backend-ops` PASS, `4/5` presets / `13/15` pair-domains `100% BIT_EXACT`, `VRAM <= 3,873 MiB`, `VmSwap = 0 kB`, `llama-bench` `pp512` neutral; the `2` Pair-2 OFF `inkling2` prompt diffs on `code_refactor` char 480 and `json_agent` char 150 were traced to an async DMA commit timing race under `ORION_MOE_DETERMINISTIC_COMMIT=0` where `p2_off hits=86749` vs `86620` across all 5 other runs `p1_off==p3_off==p1_on==p2_on==p3_on`, now guarded in `test_runner.py` & `llama.cpp`) confirmed:
- **`lfm3-dflash` (`Q8_0`, `J=8` `104r -> 64r`):** **`40.80 -> 45.00 t/s` (`+10.29%`, CI `[+9.81%, +10.78%]`, `3/3 STAT_WIN`, `BIT_EXACT`)**.
- **`qwen36-35b-dflash` (`Q4_K` + `Q6_K`, `J=8..32` `occ=3/4`):** **`24.06 -> 26.66 t/s` (`+10.83%`, CI `[+4.92%, +16.74%]`, `3/3 STAT_WIN`, `BIT_EXACT`; server `pp -8.42%` noisy)**.
- **`gemma4-e2b-mtp` (`UD-Q4_K_XL`):** **`60.76 -> 62.17 t/s` (`+2.32%`, CI `[+0.86%, +3.78%]`, `3/3 STAT_WIN`, `BIT_EXACT`)**.
- *(Non-target neutral arms logged honestly: `gemma4-26b-mtp` `-2.68%` `1/3 NEUTRAL BIT_EXACT`, `inkling2-q4km-128k-solo` `-2.37%` `1/3 NEUTRAL`; superseded `v1` had `-14.5% / -20.5%` `pp512` regressions fixed by the `v2` batch-threshold guard.)*

### 2.3 Opt-In `dag_solver.py` Integration & Honest Falsification Diagnostics

Passing `quant_type=...` or `use_instruction_roofline=True` to `gpu_mem_attainment()` / `predict_hybrid_step()` activates v3.2 while leaving `quant_type=None` 100% bit-identical to v3.1:
- **Closes `Q4_K` Underprediction on P52 (v3.2 5-Model `Q4_K`/`Q4_0` Subset):** Across the 5 `Q4_K`/`Q4_0` P52 models (`gemma4-e2b` `-10.01% -> +1.89%`, `gemma4-26b` `-2.99% -> +0.33%`, `lfm24b` `+0.82% -> -1.41%`, `qwen36` `+1.98% -> +2.61%`, `inkling2` `-8.97% -> -8.70%` with intentional unmodeled `+12.5 ms` `copy_wgt`), signed bias drops from **`-3.99% -> -1.22%`** and MAPE drops from **`4.95% -> 2.99%`**. *(Note: Figure 2c reports the separate full 6-model v3.3 unified calibration including `LFM3-1.7B` post-`W5-1E` `104r -> 64r`, giving `MAPE 3.24%`.)*
- **Honest Falsification #1 (`Q8_0` Pre-W5-1E `get_int_b2` + `104r`):** Before `W5-1E`, `lfm3-1.7b-dspark` (`Q8_0`, `B=6`) shifted `+2.01% -> -14.49%` because unaligned 34 B `Q8_0` staging (`get_int_b2`) and `104r` register pressure were under-penalized (`coalesce=0.97`, `stage_inst=0.055`), directly predicting the `+10.0%` hardware gain unlocked by `W5-1E` `104r -> 64r`.
- **Honest Falsification #2 (Multi-SM Tail-Wave Quantization on T4/L4):** On 58-SM L4 (`gemma4-e2b`, `B=1`, `d=1536`), single-kernel `eta_ir = 0.845` vs v3.1 `0.780` underpredicts end-to-end latency (`-0.60% -> -6.72%`). Under the monotonic Little's Law tail-wave model (`wave_eff_LT`, post-C3 worst-SM tail formulation), `ffn_down` drops to `0.9257` (`-7.4%`) and the byte-weighted model `wave_eff_LT = 0.9750` explains **`~2.5 pp`** of that `-6.72%` gap, with the remaining gap attributable to small-op launch floors and host-side dispatch overhead (matching Chen 2026 & Siavashi et al. 2026). Keeping v3.2 strictly opt-in preserves zero v3.1 regression.

---

## 3. XShare Skewed Occupancy & Multiplicative `gamma` Factorization (L2)

XShare (Vankov et al., AWS, 2026, arXiv:2602.07265) gives uniform distinct-expert occupancy `E_unif(B) = E * (1 - (1 - k/E)^B)` and notes qualitatively that consecutive speculative tokens overlap `2-3x` more. System Model v3.2 generalizes this to empirical heavy-tailed routing probabilities `{p_i}` (`sum_i p_i = k`, Mitzenmacher & Upfal 2017, Ch. 5 & Ch. 16) in `xshare_skewed_occupancy()` (`dag_solver.py`) and `analyze_xshare_occupancy()` (`moe_cache_benchmark.py`):

```text
E_skew(B)     = sum_{i=1..E} [ 1 - (1 - p_i)^B ]
gamma_skew    = (E_unif(B) - E_skew(B)) / (E_unif(B) - k)
gamma_temp    = (E_skew(B) - E_emp(B))  / (E_skew(B) - k)
(1 - gamma_total) = (1 - gamma_skew) * (1 - gamma_temp)   [EXACT IDENTITY]
```

### Real 4-Model MoE Validation (`mixed_general` `.mct1` Traces, `B=8`, `gamma_temp = 0.28`)

| Model (`E, k`) | Uniform XShare (`gamma=0`) | v3.1 Classical (`gamma=0.31`) | **v3.2 Skewed (`E_skew` + `0.28`)** | **Empirical `E_emp`** | `gamma_skew` | `gamma_temp` | `gamma_total` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gemma4-26b` (`128, 8`) | `51.6` (`+61.6%`) | `38.1` (`+18.7%`) | **`31.3`** (`-2.5%`) | **`32.1`** | `0.258` | `0.257` | `0.449` |
| `qwen36` (`256, 8`) | `57.4` (`+74.7%`) | `42.1` (`+26.0%`) | **`35.5`** (`+6.3%`) | **`33.4`** | `0.226` | `0.340` | `0.486` |
| `lfm24b` (`64, 4`) | `25.8` (`+49.6%`) | `19.0` (`+8.0%`) | **`17.2`** (`-2.3%`) | **`17.6`** | `0.157` | `0.264` | `0.374` |
| `inkling2` (`128, 8`) | `51.6` (`+73.0%`) | `38.1` (`+24.5%`) | **`33.3`** (`+8.8%`) | **`30.6`** | `0.193` | `0.363` | `0.482` |
| **4-Model Aggregate (`B=8`)** | **`MAPE 62.02%`, `z_WH +15.13`** | **`MAPE 19.37%`, `z_WH +5.32`** | **`MAPE 4.98%`, `z_WH -0.06` (`PASS`)** | **`geomean = 1.0259`** | **`bias = +2.59%`** | | |

Analytical `E_skew(B)` matches randomly shuffled i.i.d. batches `E_shuf(B)` to within `<= 0.3` experts across all 4 models and `B in {4, 8, 32}`, proving that the multiplicative factorization cleanly separates static Zipfian skew from sequential token-to-token temporal correlation.

---

## 4. 6-Policy L3 MoE Expert Cache Showdown (12 Real `.mct1` Traces)

To settle the contradiction between Bacon et al. (NeurIPS 2026: `2.1x` LRU-to-Oracle transfer gap) and SpecMD (Hoang et al., 2026: questioning temporal locality via `Least-Stale`), and to evaluate `S3-FIFO` (SOSP 2023) and `SIEVE` (NSDI 2024) on MoE expert caches before modifying C++ L3 code, `moe_cache_benchmark.py` replayed 6 policies across 4 real models (`gemma4-26b`, `qwen36`, `lfm24b`, `inkling2`) x 3 workloads (`mixed_general`, `code_cpp_py`, `decode_sanity`) x 4 cache capacities (`10%`, `25%`, `40%`, `60%`):

### 4-Model Mean & Representative Highlights at Tight VRAM (`10%` Capacity, Post-C4 Exact Replay)

| Policy | `mixed_general` 4-Model Mean (`gemma4` / `qwen36` / `lfm24b` / `inkling2`) | `code_cpp_py` 4-Model Mean (`gemma4` / `qwen36` / `lfm24b` / `inkling2`) | `decode_sanity` 4-Model Mean (`gemma4` / `qwen36` / `lfm24b` / `inkling2`) | PCIe Upload Volume vs S3-FIFO (`10%`) | Engineering Verdict |
|---|---:|---:|---:|---:|---|
| **SpecMD `Least-Stale` (MRU)** | **`10.7%`** (`10.7 / 11.1 / 10.9 / 10.4`) | **`11.0%`** (`11.0 / 11.6 / 10.9 / 10.3`) | **`12.1%`** (`11.1 / 15.0 / 10.9 / 11.6`) | High churn | **REFUTED** (`-24..-52 pp` vs LRU; ignores Zipfian skew) |
| **`SIEVE` (NSDI 2024)** | `56.2%` (`53.2 / 64.5 / 46.5 / 60.6`) | `56.2%` (`54.2 / 63.2 / 47.1 / 60.1`) | **`26.9%`** (`26.3 / 36.1 / 18.0 / 27.1`) | High churn | **HARD NO-GO** (**`-22.8 pp` mean / up to `-33.9 pp` vs LRU cyclic collapse**) |
| **Plain `LRU`** | `46.0%` (`33.7 / 60.8 / 30.9 / 58.8`) | `45.2%` (`33.7 / 58.5 / 30.2 / 58.6`) | `49.7%` (`47.7 / 61.7 / 28.5 / 61.0`) | `1.0x` baseline | Baseline (`1.86x..2.39x` behind Belady MIN) |
| **`S3-FIFO` (SOSP 2023, fixed)** | **`56.2%`** (`51.3 / 64.5 / 46.7 / 62.4`) | **`56.0%`** (`52.3 / 63.0 / 46.9 / 61.8`) | `53.1%` (`54.4 / 63.8 / 32.2 / 62.1`) | `1.0x` (admits every cold miss) | Leads cold-start & `25%-60%` decode, **3.2x-4.8x more PCIe DMA** at `10%` |
| **`Orion ClassLRU+W4`** | `51.7%` (`47.6 / 60.2 / 40.6 / 58.3`) | `54.0%` (`51.3 / 62.1 / 43.3 / 59.3`) | **`53.7%`** (`58.1 / 62.8 / 33.6 / 60.5`) | **`-68.5% to -79.3%`** (`0.21x..0.32x`) | **PARETO WINNER ON PCIe** (best `10%` decode + `3.2x-4.8x` less PCIe DMA!) |
| **`Belady MIN` (Oracle + Bypass)** | `72.1%` (`69.3 / 79.0 / 64.2 / 76.0`) | `71.7%` (`69.6 / 77.5 / 64.0 / 75.6`) | `71.8%` (`73.5 / 78.2 / 58.0 / 77.4`) | Theoretical lower bound | Confirms Bacon et al. `2.1x` (`1.86x..2.39x`) Oracle ceiling |

**Key L3 Conclusions:**
1. **PCIe-Bandwidth Pareto Dominance of `Orion ClassLRU+W4`:** Across **48/48** real `(model, workload, ratio)` cells, `ClassLRU+W4` cuts PCIe expert upload bytes by **`-6.4% to -79.3%`** (`-68.5% to -79.3%` at tight `10%` VRAM) vs fixed `S3-FIFO`. On hit rate after fixing `S3-FIFO` ghost-queue and small-queue eviction semantics (`C4`), the trade-off is genuinely Pareto: `ClassLRU+W4` wins **2/16** `decode_sanity` cells (tight `10%` VRAM on `gemma4-26b` `58.1% vs 54.4%` (`+3.7 pp`, `+40.4%` Belady gap closed) and `lfm24b` `33.6% vs 32.2%`, leading the `10%` decode mean `53.7% vs 53.1%`) and **8/12** steady `code_cpp_py` cells at `25%..60%` (**10/48** cells overall), while fixed `S3-FIFO` leads cold-start `mixed_general` (`56.2% vs 51.7%` at `10%`) and larger-capacity decode (`74.9/85.0/91.9%` vs `74.0/84.2/91.3%` at `25%/40%/60%`). On PCIe-bottlenecked 4 GiB GPUs, replacing `ClassLRU+W4` with unthrottled `S3-FIFO` (which uploads every cold miss, `3.2x-4.8x` higher PCIe traffic at `10%`) remains a **HARD NO-GO**.
2. **SIEVE Catastrophic Cyclic Failure:** Because MoE inference sweeps layers `0 -> L-1` on every token, SIEVE's single FIFO eviction hand clears 1-bit `visited` flags before the next token returns to layer `0`, collapsing hit rate by **`-13.4 to -33.9 pp`** vs plain LRU on pooled decode (`-22.8 pp` 4-model mean at `10%`: `-21.4 pp` on `gemma4-26b @ 10%`, `-33.9 pp` on `inkling2 @ 10%`).
3. **SpecMD Reactive Least-Stale Refuted:** Top `10%` of experts account for **`33.3%..49.7%`** of all activations; reactive MRU/Least-Stale evicts hot Zipfian experts immediately and loses `-24..-52 pp` everywhere.

---

## 5. Layer-5 Statistical Gating & SHA-256 Frozen Hold-Out Protocol

### 5.1 Tofallis Log-Accuracy Ratio & Hoefler-Belli GeoMean (`stats_gate.py`)

Tofallis (JORS 2015) proved that minimizing unsigned `MAPE` systematically favors models that underpredict. System Model v3.2 elevates signed log-ratio statistics (`compute_log_accuracy_metrics()`, additive keys in `compute_forecast_metrics()`) to primary evaluation metrics while keeping `MAPE` strictly for literature comparisons (LLMCompass `10.4%` operator / `4.1%` end-to-end; Vidur `<9%`):
- **Primary Reporting Vector:** `geomean_ratio = exp(mean(ln(pred/obs)))`, `median_log_acc_pct = 100 * (exp(median(|ln(pred/obs)|)) - 1)`, `p90_abs_log_ratio`, `signed_bias_pct = 100 * (geomean_ratio - 1)`, `underpredict_bias_flag` (`mean_log_ratio < -0.05`), and `mase` (Hyndman & Koehler 2006).
- **P52 Audit Result:** Exposed hidden negative bias in v3.1 (`P52 decode`: `MAPE 4.75%`, `geomean 0.9728`, `signed_bias -2.72%`; `P52 auto`: `MAPE 9.45%`, `geomean 0.9386`, `signed_bias -6.14%`).

### 5.2 Ljung-Box Whiteness Test & Bartlett `N_eff` (`stats_gate.py`)

`ljung_box_whiteness_test(residuals)` computes the portmanteau statistic `Q = n(n+2) sum_{k=1..h} r_k^2 / (n - k)`, exact regularized upper incomplete-gamma `p_value`, lag-1 autocorrelation `rho_1`, and Bartlett effective sample size `N_eff = n * (1 - rho_1) / (1 + rho_1)` to prevent inflated Wilson-Hilferty NIS confidence on thermally drifting traces:
- On bare-metal P52 decode traces, `gemma4-26b` (`p=0.974`), `gemma4-e2b` (`p=0.578`), and `inkling2` (`p=0.997`) pass whiteness cleanly, while `lfm24b-dflash` fails (`Q=15.86, p=0.0032, rho_1=+0.590`, shrinking `N=19` to `N_eff=4.9`), and `lfm3` (`rho_1=+0.404`) / `qwen36` (`rho_1=+0.287`) raise `autocorrelation_warning=True`.

### 5.3 Nonparametric A/B Gate & Cryptographic Frozen Hold-Out (`stats_gate.py`, `holdout_eval.py`)

- **Nonparametric Gate (`compare_nonparametric_ab`):** Exact/normal Mann-Whitney U test, Hodges-Lehmann shift & 95% distribution-free confidence interval, and IQR drift check (`evaluate_delta_iqr_drift`).
- **Frozen Hold-Out Lock (`holdout_eval.py`):**
  - `compute_split_digest()` computes a deterministic order-invariant SHA-256 fingerprint over `(record_id, hardware, model, quant, batch_size, observed_ms, split)` while intentionally excluding `predicted_ms`, so one pre-registered digest locks ground truth across revisions.
  - `assert_disjoint_splits()` rejects any overlapping `record_id`, physical signature, or `calibration`-labeled row inside `holdout`.
  - `evaluate_frozen_holdout()` logs `split_digest_sha256`, `prediction_digest_sha256`, `model_iteration_count`, per-SKU breakdowns, and Wilson-Hilferty `z_WH` with NIS noise variance `sigma_t` frozen strictly from Layer-0 A/A null runs (Chen et al. FUSION 2018).
  - **Pre-Registered Partition:** Calibration = P52 `sm_61` + L4 `sm_89` + `mixed_general`/`code_cpp_py` traces; Frozen Hold-Out = unseen T4 `sm_75` (39/36 traces), unseen `german_prose`/`json_agent` `.mct1` routing traces, and unseen 2-model (`qwen3-8b`, `llama31-8b`) partial `-ngl` sweeps.

---

## 6. Verified Academic References & Bibliographic Corrections

Every citation below incorporates edition and provenance corrections verified against publisher catalogs and proceedings records:

### Core Textbooks (Verified Editions)
- **Hennessy, J. L., Patterson, D. A. & Kozyrakis, C.** *Computer Architecture: A Quantitative Approach*, **7th ed.** Morgan Kaufmann, Dec. 2025. ISBN `978-0-443-15406-5`. *(Updated from 6th ed.; third author Kozyrakis added.)*
- **Hwu, W. W., Kirk, D. B. & El Hajj, I.** *Programming Massively Parallel Processors*, **5th ed.** Morgan Kaufmann, 2026. ISBN `978-0-443-43900-1`. *(Updated from 4th ed. 2022; includes LLM matmul optimizations.)*
- **Hager, G. & Wellein, G.** *Introduction to High Performance Computing for Scientists and Engineers*, **1st ed.** CRC Press, 2010. ISBN `978-1-4398-1192-4`. *(2nd ed. announced ca. 06/2028; 1st ed. remains canonical citable edition.)*
- **Jain, R.** *The Art of Computer Systems Performance Analysis*, **1st ed.** Wiley, 1991. ISBN `978-0-471-50336-1`. *(1st ed. cited; alleged 2nd ed. unconfirmed on author's publisher page.)*
- **Harchol-Balter, M.** *Performance Modeling and Design of Computer Systems: Queueing Theory in Action*. Cambridge UP, 2013. ISBN `978-1-107-02750-3` (Ch. 6 Little's Law; Ch. 23.3 Renewal-Reward Theorem).
- **Mitzenmacher, M. & Upfal, E.** *Probability and Computing*, **2nd ed.** Cambridge UP, 2017. ISBN `978-1-107-15488-9` (Ch. 5 Balls-into-Bins / Coupon Collector; Ch. 16 Power Laws).
- **Bohlin, T.** *Practical Grey-box Process Identification*. Springer, 2006. ISBN `978-1-84628-403-8`.
- **Bar-Shalom, Y., Li, X.-R. & Kirubarajan, T.** *Estimation with Applications to Tracking and Navigation*. Wiley, 2001. ISBN `978-0-471-41655-5` (NIS/NEES chi-square gating).
- **Ljung, L.** *System Identification: Theory for the User*, **2nd ed.** Prentice Hall, 1999. ISBN `978-0-13-656695-3`.
- **Hyndman, R. J. & Athanasopoulos, G.** *Forecasting: Principles and Practice*, **3rd ed.** OTexts, 2021. ISBN `978-0-9875071-3-6` (Sec. 5.8 MAPE critique & MASE).
- **Gregg, B.** *Systems Performance: Enterprise and the Cloud*, **2nd ed.** Addison-Wesley, 2020. ISBN `978-0-13-682015-4`.
- **Jacob, B., Ng, S. W. & Wang, D. T.** *Memory Systems: Cache, DRAM, Disk*. Morgan Kaufmann, 2008. ISBN `978-0-12-379751-3`.
- **Lazowska, E. D., Zahorjan, J., Graham, G. S. & Sevcik, K. C.** *Quantitative System Performance*. Prentice-Hall, 1984.
- **Sze, V., Chen, Y.-H., Yang, T.-J. & Emer, J. S.** *Efficient Processing of Deep Neural Networks*. Morgan & Claypool / Springer, 2020. eISBN `978-3-031-00638-8`.

### Peer-Reviewed Papers & Preprints by Layer
- **L0/L1 (Microbenchmarking, Roofline & ECM):** Williams, Waterman & Patterson (CACM 2009); **Ding & Williams** ("An Instruction Roofline Model for GPUs", PMBS@SC19, 2019); Yang, Kurth & Williams (CCPE 2020); Treibig & Hager (PPAM 2009); Hager et al. (CCPE 2016); Jia et al. (Turing T4, arXiv:1903.07486); Mei & Chu (IEEE TPDS 2017); Li et al. (PCIe/NVLink, IEEE TPDS 2020); Zhang, Wahib & Matsuoka (ICPP 2019 Poster); **Chen** (L4 Small-Op Floor, arXiv:2605.30571, 2026); **Siavashi et al.** (Hopper Utilization & Wave Quantization, arXiv:2609.12923, 2026); Lee, Phanishayee & Mahajan (NeuSight, ASPLOS 2025, arXiv:2407.13853).
- **L2 (Hybrid Offload & MoE Occupancy):** **Vankov et al.** (XShare, arXiv:2602.07265, 2026); **Zhu** (OSTINATO, arXiv:2611.11533, 2026); **Lv et al.** (Apex, arXiv:2610.23006, 2026); Chen et al. (KTransformers, SOSP 2025); Song et al. (PowerInfer, SOSP 2024); Kamahori et al. (Fiddler, ICLR 2025); Zhong et al. (HybriMoE, DAC 2025); Cao et al. (MoE-Lightning, ASPLOS 2025); Eliseev & Mazur (arXiv:2312.17238, 2023).
- **L3 (MoE Expert Caching):** **Yang et al.** (S3-FIFO, SOSP 2023); **Zhang et al.** (SIEVE, NSDI 2024); **Belady** (IBM Systems Journal 1966); **Bacon, Calanzone & Larouche** (NeurIPS 2026); **Hoang et al.** (SpecMD, arXiv:2602.03921, 2026); Xue et al. (MoE-Infinity, arXiv:2401.14361); Tang et al. (HOBBIT, arXiv:2411.01433). *(Citation hygiene note: avoid conflating the two distinct papers titled "ExpertFlow", arXiv:2410.17954 vs arXiv:2510.26730.)*
- **L4 (Speculative Decoding & Renewal-Reward):** Leviathan, Kalman & Matias (ICML 2023); Yin et al. (NeurIPS 2024); Sun et al. (Block Verification, ICLR 2025); **Cheng et al.** (DSpark, arXiv:2607.05147, 2026); **Chen, Liang & Liu** (DFlash, ICML 2026, PMLR 306); Huang, Guo & Wang (SpecDec++, arXiv:2405.19715); Hou et al. (BanditSpec, ICML 2025); Chen et al. (Sequoia, NeurIPS 2024); Svirschevski et al. (SpecExec, NeurIPS 2024); Li et al. (EAGLE-3, NeurIPS 2025).
- **L5 (Accuracy Metrics, Whiteness & Anti-Overfitting):** **Tofallis** (JORS 66(8):1352-1362, 2015); **Hyndman & Koehler** (IJF 2006); **Hoefler & Belli** (SC15, Art. 73); **Wilson & Hilferty** (PNAS 17(12):684-688, 1931); **Ljung & Box** (Biometrika 65(2):297-303, 1978); **Chen et al.** (FUSION 2018); **Gelman & Loken** (American Scientist 2014); **Mytkowicz et al.** (ASPLOS 2009); **van der Kouwe et al.** (EuroS&P 2019); Zhang et al. (LLMCompass, ISCA 2024); Agrawal et al. (Vidur, MLSys 2024).

---

## 7. Offline Verification Commands

```bash
cd /path/to/orion-opt-lab
python3 -B -m unittest discover -s tests -v
python3 -B scripts/privacy_audit.py .
python3 -B scripts/repo_integrity_check.py .
```

- **Status:** `180/180` unit tests PASS in both `exports/orion-opt-lab` and `tools/orion-opt-lab` (covering `test_instruction_roofline.py`, `test_dag_solver_v32.py`, `test_moe_cache_benchmark.py`, `test_log_ratio_and_ljung_box.py`, `test_nonparametric_gate.py`, `test_holdout_eval.py`, `test_v33_measurement_funnel.py`, and `test_batch2_math_and_gates.py`), `privacy_audit.py` CLEAN (`0` findings incl. PNG/SVG metadata), and `repo_integrity_check.py` CLEAN (`0` findings).
