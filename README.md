# orion-opt-lab

**100% Lossless Roofline-Driven Local LLM Optimization Toolkit, Layer-0 Silicon System Identification, 5-Law Control Plane (`diagnose` / `optimize`), Weight-Space GGUF Inspector, Statistical Uncertainty Gate, and Research Playbook.**

Built during a systematic, lossless (`0%` quality loss: bit-exact per A/B or `KLD <= 0.01` gate; `< 3,900 MiB` VRAM and `0 kB` swap on all KEPT runs) optimization campaign squeezing modern 24B-35B sparse MoE models and 128K-256K contexts onto a 2018 Lenovo ThinkPad P52 (`i7-8850H` 6C AVX2 @ `30.37 GB/s` peak / `34.5 GB/s` saturated DDR4 + NVIDIA Quadro P1000 Mobile `4 GiB` `sm_61` @ `82.41 GB/s` copy / `88.09 GB/s` read GDDR5, `hw-probe v2`, `E_mem = 0.968`), validated across **4 discrete GPU generations (`Quadro P1000 sm_61`, `Tesla T4 sm_75`, `NVIDIA L4 sm_89`, `NVIDIA A100-SXM4-80GB sm_80`)**, and engineered to transfer cleanly to **RTX 3090 (`24 GiB` `sm_86`)** and **AMD Strix Halo (`128 GiB` `gfx1151` UMA)**.

## Scientific Figures & Empirical Validation Suite

All 4 consolidated publication figures are rendered deterministically via [scripts/generate_publication_figures.py](scripts/generate_publication_figures.py) at `300 DPI` (metadata-stripped PNG + lossless vector `.svg` in `assets/figures/`) following Rougier, Droettboom & Bourne (2014) *"Ten Simple Rules for Better Figures"* (`PLOS Comput Biol 10(9): e1003833`): clean sans-serif typography (`DejaVu Sans`), pure white canvas, neutral-gray baselines with restrained Okabe-Ito focal highlights, grayscale-safe markers/hatches, plain-English labels, and honest reporting of both shipped wins and reverted experiments.

| Figure | Focus | Key Plain-English Takeaway |
|---|---|---|
| [Figure 1](#figure-1-running-35b-ai-models-on-a-2018-4-gib-laptop-system-architecture-speedups--honest-ab-evidence) | Hardware Block Diagram, Speedups & Honest A/B | `6.9 : 2.4 : 1.0` VRAM/RAM/PCIe hierarchy, `1.36x..2.40x` faster live generation (`0%` quality loss), symmetric 1-row-per-slice Wave-5 forest plot (`4` shipped vs. `6` reverted), `< 3.9 GiB` gated VRAM & `0 kB` swap on KEPT runs |
| [Figure 2](#figure-2-six-layer-performance-model-hardware-ceilings-to-statistical-verification--4-gpu-scaling) | 6-Layer Performance Model (`L0-L5`) & 4-GPU Scaling | First-principles model predicts real laptop speed within `2.27%` error on 5 non-flush models (`3.7%` across all 6 incl. Inkling-2 `-10.9%`), exposes a `+20 ms` flush bug, and tracks `P1000 -> A100 (1,717 GB/s)` scaling |
| [Figure 3](#figure-3-sparse-moe-gpu-caching-drafter-adaptation--strict-zero-quality-loss-gate) | GPU Expert Caching, Drafters & Quality Gate | Orion cache cuts slow PCIe traffic by `68-79%` (while SIEVE collapses `-23 pp`), small `5-10 MiB` LoRAs capture `~70%` of drafter gain, strict `KL <= 0.01` quality gate |
| [Figure 4](#figure-4-long-context-scaling-all-6-models--performance-across-3-hardware-tiers) | 100% Live Context Ladders (All 6 Models) & 3 Hardware Tiers | `100%` live `512..128K` decode & prompt-wait curves + separate edit-prompt bit-exact A/B wins (`+35.2%` Qwen3.6-128K `32K`, `+10.9%` Inkling-2 `64K`, `+4.0%` E2B `124.5K`), plus ThinkPad P52 vs. Strix Halo `128 GiB` vs. RTX 3090 `24 GiB` |

### Figure 1: Running 35B AI Models on a 2018 4 GiB Laptop: System Architecture, Speedups & Honest A/B Evidence

![Figure 1: Running 35B AI Models on a 2018 4 GiB Laptop: System Architecture, Speedups & Honest A/B Evidence](assets/figures/fig1_orion_architecture_and_throughput.png)

*Figure 1.* **Takeaway / How to read this figure:** Modern 24B-35B Mixture-of-Experts (MoE) AI models run `1.36x` to `2.40x` faster on a 2018 `4 GiB` laptop with `0%` quality loss (bit-exact per A/B or `KLD <= 0.01` gate) by keeping hot layers and small drafters on the fast `88.1 GB/s` GPU, streaming cold experts from `30.4 GB/s` system RAM, and balancing long-context attention across all 6 CPU cores (`+6%` to `+35%` live). **(a)** Physical hardware block diagram of the ThinkPad P52 (Intel Core i7-8850H 6-core CPU, `32 GiB` DDR4 RAM, `4 GiB` NVIDIA Quadro P1000 GPU) with arrow widths proportional to measured bandwidth (`VRAM 88.1 : RAM 30.4 : PCIe 12.8 GB/s = 6.9 : 2.4 : 1.0`) and numbered 4-step token flow. **(b)** Live bare-metal generation speed before vs. after optimization across all 6 models (per-session 3-domain anchors: E2B `62.2` / Qwen3.6 `26.7` / Gemma-26B `25.4` from `W5-1E-v2`, LFM3 `48.1` from `W5-10` OFF, LFM2.5-24B `29.7` from `W5-9` `T=0.1` asterisk, Inkling-2 `12.1` from `W5-6A` OFF; E2B reaches `71.5 tok/s` / `2.04x` on the 7-prompt suite). **(c)** Symmetric 1-row-per-slice Wave-5 A/B forest plot with `95%` Student-`t` CIs at each slice's primary ledger target preset (reconciled with [ledger/LEDGER.md](ledger/LEDGER.md) `#60..#69`): `4` shipped wins in blue (`+35.2%` Qwen3.6-128K `32K` 6-core split-KV, `+10.3%` LFM3 GPU occupancy, `+7.2%` LFM3 fast penalty sampler, `+4.0%` E2B `124.5K` GPU attention) alongside all `6` reverted Wave-5 experiments in vermilion (`+0.7%` activation quant cache, `-0.4%` low-batch unpack, `-1.0%` CPU prefetch/pin, `-2.3%` early draft stop, `-4.1%` shared-memory stride, `-6.0%` tile-only CPU attention). **(d)** Per-model step latency split (`CPU wait`, `GPU work`, `PCIe sync`, `Host/Draft`) paired with verified peak GPU VRAM (`<= 3,880 MiB` on 3-domain A/B, `<= 3,898 MiB` across `128K` ladders, `0 kB` swap on KEPT runs; 1 desktop config-sweep excursion at `3,910 MiB` fixed via `qwen36` `moe-cache-mib 710 -> 672`).

### Figure 2: Six-Layer Performance Model: Hardware Ceilings to Statistical Verification & 4-GPU Scaling

![Figure 2: Six-Layer Performance Model: Hardware Ceilings to Statistical Verification & 4-GPU Scaling](assets/figures/fig2_system_model_v33_physics_and_validation.png)

*Figure 2.* **Takeaway / How to read this figure:** Instead of guessing optimizations by trial and error, a 6-layer first-principles measurement and prediction model (`L0` hardware ceilings through `L5` statistical gating) predicts real laptop speed within `2.27%` error on the 5 non-flush models (`3.7%` across all 6 including Inkling-2's `-10.9%` post-fix residual) with zero curve-fitting. **(a)** End-to-end 6-layer stack (`L0 Hardware Ceilings -> L1 Kernel Roofline -> L2 CPU||GPU Schedule -> L3 MoE Cache Model -> L4 Draft & Sampler -> L5 Statistical Gate`) showing how real hardware probes drive every prediction and expose real software bugs without refitting silicon numbers. **(b)** GPU roofline chart (`L1`) for the Quadro P1000 showing memory bandwidth (`88.1 GB/s` peak), math units, and the `4x` narrower Load/Store pipe that caps 8-bit batch=6 below the MEM/ALU roof until our occupancy fix delivered `+10.3%` live speed (honestly marking the reverted `-4.1%` shared-memory stride experiment). **(c)** Predicted vs. measured step latency across all 6 bare-metal models (`5` non-flush models: `2.27%` avg. error, `+0.55%` bias; all `6` including Inkling-2's `-10.9%` post-fix residual after fixing the `+20 ms` profiler flush bug: `3.7%` avg. error). **(d)** Measured VRAM bandwidth utilization across 4 NVIDIA GPU generations (`P1000`, `T4`, `L4`, `A100-80GB` at `1,717 GB/s`: `98.5% / 76.9% / 53.3%`), where 4-bit utilization drops to `53.3%` on A100 as fixed `2-4 ms` CPU/host overheads expand from `~3%` to over `50%`, alongside `L3` skewed expert routing (`62% -> 5.0%` error across 4 MoEs) and multi-SM wave efficiency (`98.4%` L4 closure).

### Figure 3: Sparse-MoE GPU Caching, Drafter Adaptation & Strict Zero-Quality-Loss Gate

![Figure 3: Sparse-MoE GPU Caching, Drafter Adaptation & Strict Zero-Quality-Loss Gate](assets/figures/fig3_moe_cache_and_speculation_economics.png)

*Figure 3.* **Takeaway / How to read this figure:** Smart GPU expert caching cuts slow PCIe traffic by up to `79%`, tiny `5-10 MiB` drafter adapters boost speculation without touching base weights, and a strict quality gate rejects any change exceeding `0.01` KL divergence. **(a)** Head-to-head comparison of 6 GPU expert cache policies at a tight `10%` VRAM budget across 4 MoE models: Least-Stale fails (`12%`), SIEVE collapses by `23` percentage points during layer-by-layer decode loops, and our Orion cache delivers the highest decode hit rate (`53.8%`) while cutting PCIe uploads by `68%` to `79%` vs. S3-FIFO (`71.8%` theoretical oracle ceiling). **(b)** Measured miss-rate curves across `1.19 million` routing tokens proving the old textbook formula overpredicts misses by `13-23 pp` and showing Qwen3.6-35B has the strongest hot-expert reuse. **(c)** Left: Training 18 domain drafter LoRAs shows rank-8 adapters (`5-10 MiB`) capture `~70%` of max accuracy gain at `25%` VRAM cost with `0%` base quality change. Right: A `34 MiB` zero-KV drafter climbs steadily from `1.00` to `1.39` accepted tokens/step (`1.66` on code) toward the `2.67` prototype ceiling. **(d)** Strict quality gate on a log scale against the `0.01` KL-divergence limit: shipped changes pass in teal, zero-speed loop self-drafting is dropped in gray, and quality-drifting experiments (Gemma-4-26B Float32 router test, skipping the last loop) are rejected in vermilion.

### Figure 4: Long-Context Scaling (All 6 Models) & Performance Across 3 Hardware Tiers

![Figure 4: Long-Context Scaling (All 6 Models) & Performance Across 3 Hardware Tiers](assets/figures/fig4_long_context_and_hardware_tradeoffs.png)

*Figure 4.* **Takeaway / How to read this figure:** Across `100%` live bare-metal ThinkPad P52 context ladders (`512` to `128K` tokens, `0 kB` swap, `<= 3,898 MiB` VRAM), long-context decoding slows once KV caches spill out of CPU/GPU caches and prompt processing hits quadratic attention walls at `128K` (`20.7 min` on Gemma-4-E2B, `106 min` on Inkling-2 when cold), while targeted 6-core split-KV and `128K` GPU attention fixes recover `+4%` to `+35%` speed bit-identically and moving the same software stack to unified memory (Strix Halo) or a `24 GiB` GPU (RTX 3090) unlocks `3x-8x` faster decoding and `9x-26x` faster `16K` prefill. **(a)** `100%` live bare-metal decode speed (`tokens/s`) from `512` to `128K` across all 6 models sharing one top legend with panel b, paired with a self-contained callout summarizing our separate edit-prompt bit-exact controlled A/B wins: Qwen3.6-128K `32K` `8.0 -> 10.8 tok/s` (`+35.2%`, `4/4`), Inkling-2 `64K` `7.3 -> 8.1 tok/s` (`+10.9%`, `4/4`), and Gemma-4-E2B `124.5K` `15.4 -> 16.0 tok/s` (`+4.0%`, `4/4`). **(b)** `100%` live bare-metal prompt-processing speed (prefill `tokens/s`, log scale) with `10 s`, `1 min`, `10 min`, and `1 hr` wait-time contours showing exact cold `128K` prompt wait times (`0 s` when prefix cache is warm). **(c)** Decode speed comparing measured live ThinkPad P52 (solid blue) against projected ranges for AMD Strix Halo `128 GiB` and NVIDIA RTX 3090 `24 GiB` (neutral hatched gray). **(d)** Log-scale prompt prefill speed (`512-1K` tokens) and live `16K` prompt wait times across the 3 hardware tiers, alongside our live fast penalty sampler rescue (`43.7x` faster verify, `+7.2%` greedy LFM3 `4/4`) and Qwen3.6 batch-thread tuning (`+11%..+23%` short prefill; desktop sweep `3,910 MiB` excursion fixed via `qwen36` `moe-cache-mib 710 -> 672`).

## Campaign Status: Cand 1..9 + Waves 2..5 COMPLETE

- **SHA-256 Experiment Ledger ([ledger/LEDGER.md](ledger/LEDGER.md)):** **`70` hash-chained runs** (`#0..69`, `ok: true`), enforcing `0%` quality loss (`BIT_EXACT` or `KLD <= 0.01`), `< 3,900 MiB` VRAM, and `0 kB` swap on all KEPT runs (swap excursions on reverted `W5-8`/`W5-11` and `3,910 MiB` desktop config-sweep excursion logged transparently and fixed).
- **Verification Gates:** Wave-3 full baseline **`45,961/45,961`** unfiltered `test-backend-ops` PASS (`25,013` CPU + `20,948` CUDA0) + Wave-5 targeted op suites (`3,896/3,896` CUDA MMQ, `4,456/4,456` CUDA `FLASH_ATTN_EXT`, `5,861/5,861` CPU `FLASH_ATTN_EXT`), `6/6` C++ unit test targets PASS (`test-dfly-spec`, `test-spec-k-controller`, `test-moe-cache-w4` `9/9`, `test-llama-mmap` `489/489`, `test-quantize-fns`, `test-arg-parser`, plus `test-sampling`), and **`163/163`** `orion-opt-lab` unit & security/ledger Prove-It tests PASS (`154/154` in `tools/orion-opt-lab`).
- **Wave 5 Strictly Lossless Kernel & Long-Context Campaign (`#60..69`: `4 KEPT` vs. `6 REVERTED` + `W5-13 NO_GO_FALSIFIED`):**

| Ledger | Slice | Primary Target Preset | Verdict | A/B Wins | `tg` Delta (95% `t`-CI) | Key Finding |
|---:|---|---|---|---:|---:|---|
| `#69` | `W5-11v2` 6-Core Split-KV CPU FA | `qwen36-35b-128k` (`32K`) | **KEPT** | `4/4` | **`+35.23%`** (`[+30.29, +40.18]`) | `12/12 STAT_WIN` (`inkling2` `64K` `+10.90%`, `32K` `+6.01%`), `14/14 BIT_EXACT`, `0 kB` swap |
| `#61` | `W5-1E-v2` `sm_61` MMQ Occupancy | `lfm3-dflash` | **KEPT** | `3/3` | **`+10.29%`** (`[+9.81, +10.78]`) | `qwen36` `+10.83%` (`3/3`), `e2b` `+2.32%` (`3/3`); `4/5` presets `BIT_EXACT` (`1` late ink2 diff); `pp512` neutral |
| `#65` | `W5-9` `O(k)` Sparse Penalty Sampler | `lfm3-dflash` (greedy) | **KEPT** | `4/4` | **`+7.19%`** (`[+5.31, +9.08]`) | `43.7x` faster verify (`4.57 -> 0.10 ms`), `100% BIT_EXACT`; indicative 2-pair `T=0.1` `lfm24b` `+7.6%` NEUTRAL |
| `#68` | `W5-12` `DKQ=512 F16` `fattn-tile` | `gemma4-e2b-mtp` (`124.5K`) | **KEPT** | `4/4` | **`+4.02%`** (`[+3.86, +4.19]`) | `16/16 STAT_WIN` (`16K..124.5K` `+2.22%..+4.02%`), `4K -0.02%` neutral, `18/18 BIT_EXACT`, `2,653 MiB` |
| `#63` | `W5-7A` `Q8_1` Activation Cache | `lfm3-dflash` | **REVERTED** | `2/3` | `+0.70%` (`[-1.19, +2.58]`) | `0/6 STAT_WIN` across 4 presets + `llama-bench` (`BIT_EXACT`) |
| `#64` | `W5-8` Low-Batch `vecdotq` Micro-Tune | `inkling2-q4km-128k-solo` | **REVERTED** | `1/3` | `-0.43%` (`[-12.83, +11.97]`) | `0/5 STAT_WIN`, parity `FAIL`, `514,328 kB` swap excursion |
| `#62` | `W5-6A` CPU MoE Prefetch + Pinning | `qwen36-35b-dflash` | **REVERTED** | `1/3` | `-0.95%` (`[-8.70, +6.80]`) | `0/6 STAT_WIN` across 4 MoEs + 2 affinity arms (`BIT_EXACT`) |
| `#60` | `W5-2` MDP Early Draft Stop | `gemma4-26b-mtp` | **REVERTED** | `1/3` | `-2.28%` (`[-13.38, +8.83]`) | Parity `FAIL` on MTP presets (`BIT_EXACT` required) |
| `#66` | `W5-10` `Q8_0` `LDS.128` Stride | `lfm3-dflash` | **REVERTED** | `0/4` | `-4.09%` (`[-4.33, -3.86]`) | Confirmed `STAT_REGRESSION` (`pp8 -6.38%`, `pp16 -5.58%`) due to `sm_61` 4-bank LSU conflicts |
| `#67` | `W5-11` CPU FA `BT`-Only Tiling | `inkling2-q4km-128k-solo` (`32K`) | **REVERTED** | `1/4` | `-5.98%` (`[-16.28, +4.31]`) | `0/3 STAT_WIN` (`193,492 kB` `/tmp` tmpfs swap); exposed `9x` AVX2 compute bound -> motivated `W5-11v2` |
| *0-LOC* | `W5-13` Hot-`T2` Crossover Probe | `lfm24b-dflash` (`L=88`) | **FALSIFIED** | `n/a` | `NO_GO` | `38.3s` heat-soak (`96 C`) stayed `1,164-1,168 ms` (`< 1,600 ms`); SMT stragglers fixed by `threads-batch 12 -> 10` (`+12.1%` `L=64`) |

- **Wave 4 Summary (`#51..59`):** `W4-2A/2B/3A/3B` + `W4_COMBINED_P52` (`+5.84% tg / +24.42% pp`, `3,879 MiB`, `0 kB` swap), Colab L4 `W4-C2` generalist `r=16` merged Qwen3.5-0.8B drafter (`+6.28%`, `54/54 BIT_EXACT`, `-26.6 MiB` VRAM), `W4-C2A` QAT `Q4_0` MTP provenance discovery (`+6.88%` E2B, `120/120 BIT_EXACT`), and System Model v3.1 (`#59`); `W4-1` (`-6.10%`) cleanly reverted.
- **Wave 3 Strictly 0% Lossless Slices (`#41..50`):**
  - **Bare-Metal P52 Stage-B Combined Gate (`w3_combined`, 3-Pair Alternating AB/BA, 95% Student-`t` CI, `0` fatal, `0 kB` swap):**

| Preset | Wave-2 Baseline (`tg` / `pp`) | Wave-3 Final (`tg` / `pp`) | `tg` Delta (95% CI, Wins) | `pp` Delta | Peak VRAM / Swap |
|---|---:|---:|---:|---:|---|
| `lfm24b-dflash` | `26.25` / `75.81 t/s` | **`27.57`** / `69.29 t/s` | **`+5.07%`** (`[-3.48, +13.63]`, `3/3`; code `+9.14%`) | `-8.64%` | `3,881 MiB` / `0 kB` |
| `gemma4-26b-mtp` | `25.26` / `56.09 t/s` | **`26.33`** / **`58.89 t/s`** | **`+4.28%`** (`[-2.02, +10.58]`, `3/3`; json `+8.45%`) | **`+5.23%`** | `3,871 MiB` / `0 kB` |
| `lfm3-dflash` | `39.78` / `491.67 t/s` | **`41.39`** / **`492.06 t/s`** | **`+4.05% STAT_WIN`** (`[+2.35, +5.75]`, `3/3`; code `+6.05%`) | `+0.08%` | `2,872 MiB` / `0 kB` |
| `inkling2-q4km-128k-solo` | `11.27` / `25.90 t/s` | **`11.38`** / **`30.88 t/s`** | **`+1.01%`** (`[-4.65, +6.68]`, `2/3`; solo smoke `+10.43%`) | **`+20.00%`** | `3,885 MiB` / `0 kB` |
| `qwen36-35b-dflash` (`510 MiB` legacy) | `22.49` / `55.89 t/s` | `21.41` / `48.86 t/s` | `-4.76%` (`[-18.90, +9.37]`, `0/3`; see `W3-6B` below) | `-3.65%` | `3,675 MiB` / `0 kB` |

  - **KEPT Wave-3 Slices:**
    - **`W3-1` Hybrid Multi-Shape CUDA Graphs + Async Copy (`ORION_DISABLE_W3_HYBRID_GRAPHS`, `ORION_DISABLE_W3_ASYNC_COPY`):** Fixed quantized-KV Hadamard (`cache_*_rot`) and DFlash `ctx_mix` false `skip_prefill`; raised multi-shape caps (`8` single / `4` multi, live `cudaMemGetInfo` guard, `evict_same = 0`). Verified `4/4 BIT_EXACT` on P52 smoke (`lfm24b +2.83% tg / +10.50% pp`, `qwen36 9,552` replays) and `BIT_EXACT` on Colab L4 `gemma4-26b` (`+2.0%` full-GPU `pp512`).
    - **`W3-2` Law-5 Online Dynamic `K*(H_sem)` Controller (`ORION_DISABLE_W3_DYNAMIC_K`):** Real-time semantic-entropy draft depth controller with SSE2/AVX2 vectorized `262k`-vocab entropy (`6.3x..16x` faster, `<= 1e-6` nats error, `0` per-step heap allocs). P52 isolated smoke: `qwen36 +7.44%`, `lfm3 +5.40%`, `gemma4-26b +1.75%`; `test-spec-k-controller` ALL PASS.
    - **`W3-5` `orion-opt-lab` System Model v3 ([docs/SYSTEM_MODEL_V3.md](docs/SYSTEM_MODEL_V3.md)):** Closed all 5 first-principles predictive defects (LoopLM `Lpass=3`, PLE/KV sparse table filter, S1b `copy_wgt` PCIe bounce, `B=256` active-weight FLOPS roofline + small-kernel floor, `B_k20` CPU-MoE knee + `sm_61` `eta` + CC dedup). **P52 6-model decode MAPE `85.07% -> 4.46%`**, **Colab 138-trace MAPE `49.40% -> 15.08%` (`13.31%` steady)**, **`80/80` unit tests PASS**.
    - **`W3-6A` Auto-Scoped Loop-Weighted & Multi-Group Lagrange MoE-Cache Policy (`ORION_DISABLE_W3_LOOP_MOE_POLICY`, `+0 B` VRAM):** Auto-activates on looped/mixed-quant MoEs (`Inkling-2-Mini`: P52 smoke **`inkling2-q4km +10.43% tg / +42.0% pp`**, Stage-B `inkling2-128k-solo` **`+20.00% pp / +1.01% tg`**), while keeping single-group warm-start MoEs bit-for-bit on Wave-2 W4 (`test-moe-cache-w4` `9/9 PASS`).
    - **`W3-6B` Bare-Metal VRAM Re-Budgeting Audit:** Verified **`qwen36-35b-dflash` `moe-cache-mib 510 -> 710 MiB` GO** (`tg 18.26 -> 19.34 t/s` **`+5.91%`**, `pp 32.38 -> 38.33 t/s` **`+18.36%`**, hit rate `12.29% -> 16.03%` **`+3.74 pp`**, uploads `-61.52 MiB`, `~3,825 MiB < 3,900 MiB`). Disproved `Gemma-4-E2B` PLE offload (`already CPU TENSOR_READ_LAZY`) and static whole-layer MoE pinning (dynamic `W4/W3-6A` beats static by `2.36x..9.68x` hits/MiB).
    - **`W3-7` `VARIANT_DFLY` (AngelSpec Read-Only Target-KV-Sharing Parallel Drafter, `ORION_DISABLE_W3_DFLY`):** Full `llama.cpp` runtime with strict W8 race-free `max_shared_tgt_il < max_tap_il` + vocab-free `d2t` sidecar (`test-dfly-spec` ALL PASS). Colab L4 PoC (`Qwen3.5-0.8B-DFly-PoC-Q4_0.gguf`, `13.74 MiB`, `0.0 MiB` draft KV, `46.5s` train): holdout KL `11.24 -> 3.22`, **`E[tau] 1.000 -> 2.667`**.
    - **`#296` Dual-Recurrent Rollback Fix + `CT-4A` Merged-LoRA Gate (`NVIDIA L4`):** Fixed `post_decode()` 3-pass rollback when both target (`Qwen3.6-35B` GDN `RS`) and drafter (`Qwen3.5-0.8B` GDN `FULL`) are recurrent/hybrid (`0` target replay). Live L4 3-way gate: **`54/54 BIT_EXACT`**, merged `r=8` `Q4_K_M` drafters boosted acceptance on `de_prose` (`+3.29 pp`, `tg 33.76 -> 35.52 t/s` **`+5.20%`**), `code_refactor` (`+5.06 pp`, `E[tau] 3.52 -> 3.72`), and `json_agent` (`+8.04 pp`, `E[tau] 4.36 -> 4.68`, unmerged warm `tg` **`+5.25%`**).
  - **HONEST REVERTS & FALSIFICATIONS (`#43..44`):**
    - **`W3-4` CPU-MoE (`ggml-cpu.c` / `ops.cpp`) REVERTED:** P52 smoke regressed `-1.58%` to `-4.36%` across all 3 hybrid MoEs (`-563` lines cleanly reverted; synchronous `llama_moe_cache` teardown `log_stats()` fix kept).
    - **`Gemma-4-26B` F32 Router KLD Hypothesis DISPROVEN (L4):** 16-chunk KLD matrix showed `0.0774..0.0928` (OFF) vs `0.0823..0.0864` (ON), proving the `~0.08` KLD floor comes from `Q4_K_XL` weight quantization across 30 discrete top-8/128 MoE layers rather than router precision drift (`q8_0` KV delta `~0.004`).
- **Wave 2 Strictly 0% Lossless Slices (`#34..40`):**
  - **KEPT (`6/7`):** **`W1`** (`need_n_rs_seq` + ReplaySSM rollback, `+2.48% tg` / `+2.71% pp`), **`W3`** (native `sm_61 DKQ=512` `fattn-vec` + `fattn-vec-rel` unroll cap, `+6.01% tg`, `-16 MiB` VRAM), **`W4`** (S3-FIFO/W-TinyLFU admission guard + 20-preset domain heatmap preload, `+4..10.61% tg`, `-27.9%` PCIe uploads on Inkling-2, `+0 MiB` VRAM), **`G2+L2`** (Fix 1A/1B/1C + Q2 CPU MoE reduce + Q3 shared-expert overlap, `+19.41% pp128` / `+1.33% tg`, `16/16 BIT_EXACT`), **`W8`** (Async GPU-Drafter / CPU-MoE PipeSpec, `+4.51%` 3/3 wins on `qwen36-35b-dflash`, `50/50` `GGML_CUDA_GRAPH_DEBUG=1` turns PASS, `0` resets), and **`W14`** (`--lora-draft` + `GET/POST /lora-adapters-draft` hot-swap preserving `ctx_tgt` KV, `100% BIT_EXACT` + `18/18` real Colab L4 F16 GGUF v3 LoRAs).
  - **DISPROVEN (`1/7`):** **`W7`** (LoopSpec/LoopCache/LoopFill 3-loop self-speculation on Inkling-2-Mini: shallow loop acceptance too low vs. full-loop verify cost, `0` net speedup; logged transparently in the ledger).
- **Stage 2A Cross-Architecture Falsification (`P1000 sm_61` / `T4 sm_75` / `L4 sm_89`):**
  - Audited **`1.19M` MoE tokens** across all 4 sparse MoE families: falsified legacy `cap_frac**0.55` MRC (`12.5..23.2 pp` MAE -> calibrated `w4_s3fifo` exponents `0.246..0.402`), falsified naive `W4+CUSUM` resets (`15..1,118` false triggers vs. static `W4 S3-FIFO` `-27.9%` uploads), verified `10/10` L4 CUDA-Graph replay wins (`+11.3%..+32.4%` wall-time cut), verified `5/5` causal dynamic `K*(H_sem)` wins (`R^2 = 0.82..0.94`), and established the **`W14` `r=8` 4 GiB VRAM Pareto law** (`67.8%..74.4%` of `r=32` acceptance gain at `25%` VRAM, `5.11..9.65 MiB`). See **[docs/STAGE2A_FALSIFICATION_REPORT.md](docs/STAGE2A_FALSIFICATION_REPORT.md)** and **[docs/MODEL_PROBLEMS_AND_IMPROVEMENTS.md](docs/MODEL_PROBLEMS_AND_IMPROVEMENTS.md)**.

## Highlights (Measured & Audited CLEAN on 2018 4 GiB Mobile GPU + 32 GiB DDR4)

| Model Family | Baseline (`tg` / `pp`) | Audited Live (`tg` / `pp`) | Total Gain | Context & Peak VRAM |
| :--- | :--- | :--- | :--- | :--- |
| **Gemma-4-E2B** (`2.4 GiB`, 100% GPU) | `35.0 t/s` / `668 t/s` | Wave-5 3-domain suite **`62.2 t/s`** (`1.78x`, Fig 1b) / 7-prompt peak **`71.5 t/s`** (`2.04x`, `Mean KLD 0.000000`) + **W5-12** `124.5K` `+4.02%` (`16/16 BIT_EXACT`) | Decode **`1.78x..2.04x`**<br>Prefill **`2.15x`** | `128K`, `2,653..2,759 MiB`, `0 kB` Swap |
| **Qwen3.6-35B-A3B** (`19.5 GiB`, 256 Exp) | `11.1 t/s` / `~36 t/s` | Wave-5 3-domain suite **`26.7 t/s`** (`2.40x`, Fig 1b, `W5-1E-v2 +10.83%`) / code-rich peak **`30.4 t/s`** (`2.74x`)<br>128K-ctx: **`10.8 t/s`** at `32K` (**W5-11v2** `+35.23%`, `4/4 BIT_EXACT`) | Decode **`2.40x..2.74x`**<br>Prefill **`5.3x..5.8x`** | `128K`, `<= 3,892 MiB`, `0 kB` Swap |
| **Gemma-4-26B-A4B** (`QAT`, 128 Exp) | `18.7 t/s` / `43 t/s` | Wave-5 3-domain suite **`25.4 t/s`** (`1.36x`, Fig 1b) / MTP peak **`29.6 t/s`** (`+58%`, `W3` native `sm_61 DKQ=512 +6.01%`, `-16 MiB` VRAM, `W4` heatmap) | Decode **`1.36x..1.58x`**<br>Prefill **`4.1x..4.2x`** | `32K`, `<= 3,894 MiB`, `0 kB` Swap |
| **LFM2.5-24B-A2B** (`QAD-Q4_0`, 64 Exp) | `19.7 t/s` / `34 t/s` | Wave-5 live chat (`T=0.1`) **`29.7 t/s`** (`1.51x`, Fig 1b) / greedy `28.9 t/s` (`256..288 t/s` `pp`, **W5-13** `threads-batch 12->10` `+12.1%` `L=64`) | Decode **`1.51x`**<br>Prefill **`7.5x..8.1x`** | `48K`, `<= 3,898 MiB`, `0 kB` Swap |
| **LFM3-1.7B** (`Q8_0`, 100% GPU) | `25.8 t/s` / `640 t/s` | Wave-5 3-domain suite **`48.1 t/s`** (`1.87x`, Fig 1b; **W5-1E-v2** `+10.29%` + **W5-9** `+7.19%` `4/4 BIT_EXACT`, `43.7x` verify; Wave-3 pre-W5 baseline `41.5 t/s`) | Decode **`1.87x`** | `160K`, `2,889..3,472 MiB`, `0 kB` Swap |
| **Inkling-2-Mini** (`15.5 GiB`, 3-Loop 48L) | `8.5 t/s` / `27 t/s` | Solo 3-domain **`12.1 t/s`** (`1.42x`, Fig 1b; **W5-11v2** `64K` `7.3 -> 8.1 t/s` `+10.90%`, `32K +6.01%`, `BIT_EXACT`)<br>8-Slot **`18.3 t/s`** (`W7` LoopSpec **DISPROVEN**) | Solo **`1.42x`**<br>8-Slot **`2.15x`**<br>Prefill **`2.7x..3.0x`** | **`256K`**, `3,822..3,890 MiB`, `0 kB` Swap |

### Standalone Sanitized `llama.cpp` Patches (`patches/`)
Clean, PII-free, kill-switch-gated patch buckets exported directly against upstream `llama.cpp` `b12631` (`e300919`) covering all audited **Phase U + V + Cand 1..9 + Waves 2..5 (`W1`, `W3`, `W4`, `G2+L2`, `W8`, `W14`, `W3-1`, `W3-2`, `W3-6A`, `W3-7` `VARIANT_DFLY`, `#296`, `W5-1E-v2`, `W5-9`, `W5-11v2`, `W5-12`)** kernels, schedulers, speculative engines, headers, and tests (**`104` files** including `6` untracked headers/tests, **`106` runtime kill-switches**, Wave-3 full `45,961/45,961` baseline + Wave-5 targeted op suites `3,896 + 4,456 + 5,861` PASS). See **[patches/MANIFEST.md](patches/MANIFEST.md)** for exact file counts and runtime `ORION_*` kill-switches.

## What Is Inside This Repository

### 1. Layer-0 Silicon Probe & 5-Law Control Plane (`orion_opt_lab`, stdlib + NumPy)
- **`orion_opt_lab/hw_probe.py` + `hw_probe_v2.py` + `csrc/orion_hw_probe.cu`** (Layer-0 Portable Silicon System Identification):
  - Self-contained C++17/CUDA micro-probe measuring real CPU IMC scaling & TLB/row-miss knees, PCIe `alpha + size/beta`, coupled IMC+PCIe-DMA contention (`k_cpu_dma`, `k_dma_cpu`), GPU launch/CUDA-Graph/sync bubbles, L2-vs-VRAM off-chip bandwidth, and sustained shared-TDP thermal coupling.
  - Ships calibrated Layer-0 JSON profiles in **`profiles/`**: **[profiles/orion_p52_v2.json](profiles/orion_p52_v2.json)** (`Quadro P1000 sm_61`), **[profiles/colab_t4_v2.json](profiles/colab_t4_v2.json)** (`Tesla T4 sm_75`), **[profiles/colab_l4_v2.json](profiles/colab_l4_v2.json)** (`NVIDIA L4 sm_89`), and **[profiles/colab_a100_sm80.json](profiles/colab_a100_sm80.json)** (`NVIDIA A100-SXM4-80GB sm_80`).
- **`orion_opt_lab/diagnose.py`** (Top-Down L4 -> L0 MECE Triage & Gray-Box Residual/NIS Anomaly Detector):
  - Consumes Layer-0 silicon JSON + `ORION_CUDA_PROFILE=2` trace + optional Prometheus/MoE logs/MCT1 traces (`3.3%` step error on live `qwen36-35b-dflash`), producing ranked ROI engineering levers and strict RFC 8259 JSON + `<= 74`-col ASCII box reports.
- **`orion_opt_lab/optimize.py`** (Coupled 5-Layer Offline Config + Online `K*(H_sem)` Policy Optimizer):
  - Jointly optimizes KV dtype, MoE cache allocation (calibrated on empirical Stage 2A `w4_s3fifo` MRC curves & exponents), overlap mode, and entropy-adaptive draft depth `K*(H_sem)` subject to strict VRAM, swap, and KLD fidelity gates.
- **Lean 5-Law Core (`bubble_trace.py`, `dag_solver.py`, `hysteresis_cache.py`, `spec_control.py`, `vn_framework.py`, `auto_plan.py`):**
  - **`bubble_trace.py`** (Law 1): exact `0.000000 us` wall-time conservation & 7-class critical-path bubble attribution.
  - **`dag_solver.py`** (Laws 2-3): Layer-0 coupled IMC/PCIe/TDP Max-Plus & finite-DAG hybrid step solver.
  - **`hysteresis_cache.py`** (Law 4): `R_min^eff` break-even calculator, domain heatmap builder, and MoE cache trace replayer.
  - **`spec_control.py`** (Law 5): online EWMA acceptance estimator + Theorem 3 exact Renewal-Reward dynamic `K*(t)` controller.
  - **`vn_framework.py` & `auto_plan.py`**: universal Von-Neumann/UMA roofline planner and self-adapting GGUF sidecar / `models.ini` generator.

### 2. Core GGUF Inspection, Statistical Gate, DoE & Verification Tools
- **`orion_opt_lab/wsp_inspect.py`** (Weight-Space-READ GGUF v2/v3 Forensic Inspector): read-only `mmap` (`0` VRAM) entropy, `DFloat11`/`ZipNN` bounds, outlier kurtosis, sampled SVD `r95`, MoE router skew, and kernel pitfall flags.
- **`orion_opt_lab/roofline_probe.py`** (Portable Multi-Hardware Roofline & Predictor): zero-load `--detect-only` host probe + calibrated profiles for Orion P52, RTX 3090, Strix Halo 128 GB, and Ryzen 6800U.
- **`orion_opt_lab/stats_gate.py`** (Anti-Noise Statistical Gate, Cooldown & Telemetry): Student-`t` 95% CI, bootstrap CI, exact paired sign-flip p-value, `MDE_95%`, thermal drift guard, A/A null calibration, clock normalization, NVBench-inspired adaptive stopping, and binary SHA-256 deduplication.
- **`orion_opt_lab/perf_gate.py`** (CPU Hardware-Counter & Telemetry Gate): native `perf stat` or unprivileged `rusage` + clock/temp telemetry.
- **`orion_opt_lab/doe_tuner.py`** (Morris Screening + Taguchi Orthogonal Array DoE): Stage 1 Morris screening + Stage 2 Taguchi `L4`/`L8`/`L9`/`L16`.
- **`orion_opt_lab/domain_bench.py`** (Application-Adaptive Suites & On-Policy Self-Distillation): domain prompt suites (`code_edit`, `german_prose`, `json_agent`, `long_rag`) and on-policy `p_target` dataset builder for `W14` drafter LoRAs.
- **`orion_opt_lab/test_runner.py`** (`test-shard` + One-Shot Slice Gate): parallel CPU `test-backend-ops` sharding + single-command alternating `OFF/ON` A/B & parity gate.
- **`orion_opt_lab/cuda_microbench.py` & `orion_opt_lab/evolve.py`**: NVBench-Lite `2x L2` cold-cache header (`headers/orion_nvbench_lite.cuh`), multi-arch PTX occupancy gate, and MAP-Elites 5-stage anti-cheat kernel evolution archive.
- **`orion_opt_lab/patch_exporter.py`**: PII-free grouped `llama.cpp` patch + kill-switch manifest exporter supporting both tracked diffs and untracked new files without mutating git index.
- **`orion_opt_lab/ledger.py`**: SHA-256 hash-chained experiment ledger ([ledger/LEDGER.md](ledger/LEDGER.md)).
- **`configs/rtx-3090/` & `configs/strix-halo-128g/`**: ready-to-run deployment kits (`sm_86` CUDA vs. Strix Halo Vulkan RADV / ROCm HIP + `models.ini` templates).

### 3. Engineering Playbooks, Falsification Reports & Methodology
- **[docs/SYSTEM_MODEL_V3.md](docs/SYSTEM_MODEL_V3.md)** *(English)*: Wave-3 first-principles System Model v3 specification closing all 5 predictive defects (P52 6-model decode MAPE `85.07% -> 4.46%`, Colab 138-trace MAPE `49.40% -> 15.08%`).
- **[docs/STAGE2A_FALSIFICATION_REPORT.md](docs/STAGE2A_FALSIFICATION_REPORT.md)** *(English)*: Complete 3-GPU (`P1000 sm_61`, `T4 sm_75`, `L4 sm_89`) empirical falsification report covering Law 1-5 traces, `1.19M`-token MoE MRC/policy replay, `10/10` L4 CUDA-Graph replay, `5/5` causal `K*(H_sem)`, `W8` PipeSpec P52 A/B & 50-turn stress, `18/18` real L4 `W14` LoRA rank scaling, and KLD fidelity gates.
- **[docs/MODEL_PROBLEMS_AND_IMPROVEMENTS.md](docs/MODEL_PROBLEMS_AND_IMPROVEMENTS.md)** *(English)*: Per-model bottleneck diagnosis across all 6 production models, priority engineering roadmap, and Wave-3/4 evaluation (incl. DFly/DFly2 `AngelSpec` analysis).
- **[docs/ORION_LOCAL_AI_MASTER_GUIDE_DE.md](docs/ORION_LOCAL_AI_MASTER_GUIDE_DE.md)** *(German)*: Complete living engineering handbook covering roofline physics, the two walls (`B=1` vs. MoE fan-out), Shannon entropy vs. semantic compression, RTX 3090 + Strix Halo + Direct-NVMe/SSG deep dives, and the full KEPT & Disproven campaign log.
- **[docs/PAPER_RESEARCH_2026_EN.md](docs/PAPER_RESEARCH_2026_EN.md)** *(English, 414 lines)*: Live-verified 2024-2026 inference-engine literature survey driving Wave 2 (`W1..W14`).
- **[waves/wave2_w_phase.json](waves/wave2_w_phase.json)**: Machine-readable Wave 2 manifest (`COMPLETED_P52_VERIFIED`).
- **[skills/](skills/)**: Portable agent playbooks (`ab-gate.md`, `kernel-evolve.md`, `roofline-audit.md`).
- **[scripts/privacy_audit.py](scripts/privacy_audit.py)**: Automated pre-push PII, secret, local-path, UUID, PNG chunk, CUDA source, and dash auditor.

## Quick Start

```bash
# Optional editable install (includes csrc/orion_hw_probe.cu package data)
pip install -e .

# 1. Run all 163 unit tests, repo integrity & privacy audit (synthetic GGUFs, ~6s, 0 GPU load)
python3 -B scripts/repo_integrity_check.py .
python3 -B -m unittest discover -s tests -v
python3 -B scripts/privacy_audit.py .

# 2. Zero-load hardware probe
python3 -B -m orion_opt_lab probe --detect-only

# 3. Inspect any local GGUF model (read-only mmap, 0 VRAM)
python3 -B -m orion_opt_lab inspect /path/to/model.gguf --json /tmp/model.json --md /tmp/model.md

# 4. Predict decode ceilings across Orion, RTX 3090, and Strix Halo side-by-side
python3 -B -m orion_opt_lab predict --inspect /tmp/model.json --profiles orion-p52,rtx-3090,strix-halo-128g

# 5. Evaluate paired alternating A/B results with exact Student-t 95% CI & drift check
python3 -B -m orion_opt_lab stats ab --off "10.80,10.85,10.84" --on "12.40,12.50,12.48" --md

# 6. Calibrate host noise floor from >=6 identical A/A runs
python3 -B -m orion_opt_lab stats aa --values "24.10,24.02,24.18,24.08,24.15,24.05"

# 7. Generate a Taguchi L9 flag-tuning plan (9 runs instead of 81)
python3 -B -m orion_opt_lab doe taguchi --preset strix-halo-uma

# 8. Verify SHA-256 experiment ledger integrity (70 chained entries)
python3 -B -m orion_opt_lab ledger verify ledger/orion_runs.chained.jsonl

# 9. Inspect calibrated Layer-0 silicon profile (Orion P52 v2, T4, L4, or A100)
python3 -B -m orion_opt_lab hw-probe --from-json profiles/orion_p52_v2.json

# 10. Run Top-Down L4 -> L0 MECE session diagnosis
python3 -B -m orion_opt_lab diagnose --silicon profiles/orion_p52_v2.json --trace /path/to/cuda_profile.jsonl

# 11. Compute coupled 5-Layer optimal config & online K*(H_sem) policy
python3 -B -m orion_opt_lab optimize --silicon profiles/orion_p52_v2.json --workload qwen36-35b-a3b
```

## License

MIT License. See [LICENSE](LICENSE).
