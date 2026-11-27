# orion-opt-lab

**100% Lossless Roofline-Driven Local LLM Optimization Toolkit, Layer-0 Silicon System Identification, 5-Law Control Plane (`diagnose` / `optimize`), Weight-Space GGUF Inspector, Statistical Uncertainty Gate, and Research Playbook.**

Built during a systematic, strictly lossless (`0%` quality loss, `0 kB` swap) optimization campaign squeezing modern 24B-35B sparse MoE models and 128K-256K contexts onto a 2018 Lenovo ThinkPad P52 (`i7-8850H` 6C AVX2 @ `30.37 GB/s` peak / `34.5 GB/s` saturated DDR4 + NVIDIA Quadro P1000 Mobile `4 GiB` `sm_61` @ `82.41 GB/s` copy / `88.09 GB/s` read GDDR5, `hw-probe v2`, `E_mem = 0.968`), validated across **3 discrete PCIe GPU generations (`Quadro P1000 sm_61`, `Tesla T4 sm_75`, `NVIDIA L4 sm_89`)**, and engineered to transfer cleanly to **RTX 3090 (`24 GiB` `sm_86`)** and **AMD Strix Halo (`128 GiB` `gfx1151` UMA)**.

## Scientific Figures & Empirical Validation Suite

All 4 consolidated publication figures are rendered deterministically via [scripts/generate_publication_figures.py](scripts/generate_publication_figures.py) at `300 DPI` (metadata-stripped PNG + lossless vector `.svg` in `assets/figures/`) following Rougier, Droettboom & Bourne (2014) *"Ten Simple Rules for Better Figures"* and a minimalist LaTeX/TikZ vector grammar (serif + STIX math, colorblind- and grayscale-safe encodings, real `95%` Student-`t` confidence intervals, and honest reporting of KEPT wins alongside REVERTED/DISPROVEN nulls).

| Figure | Focus | Key Evidence |
|---|---|---|
| [Figure 1](#figure-1-hardware-topology-5-wave-speedup-controlled-ab-evidence--safety-invariants) | Hardware Topology, Wave-5 Speedup & Controlled A/B | Von-Neumann P52 bus + MECE split, `1.36x..2.40x` live decode (`100% BIT_EXACT`), balanced A/B forest plot (5 KEPT vs. 5 REVERTED), Peak VRAM `< 3,900 MiB`, `0 kB` swap |
| [Figure 2](#figure-2-system-model-v33-3-pipe-roofline-physics-zero-refit-validation--4-gen-silicon-scaling) | System Model v3.3 Physics & 4-GPU Scaling | Live 3-pipe `sm_61` MEM+ALU+LSU roofline (`I_ridge_LSU=0.0538`), zero-refit P52 `MAPE = 2.27%` (`+0.55%` bias), `P1000 -> A100` Cold-L2 `eta_q`, XShare `MAPE 4.98%` + `wave_eff_LT` |
| [Figure 3](#figure-3-sparse-moe-caching-miss-rate-scaling-lossless-speculation--kld-falsification) | L3 MoE Caching, Speculation & KLD Gate | 6-policy showdown (12 `.mct1`: `ClassLRU+W4` Pareto `-68%..-79%` PCIe DMA, SIEVE `-22.8 pp` collapse), `1.19M`-tok MRC, `W14 r=8` Pareto + `0-KV DFly`, `KLD <= 0.01` gate |
| [Figure 4](#figure-4-multi-context-scaling-all-6-models--cross-hardware-performance-tradeoffs) | Multi-Context Ladders (All 6 Models) & Cross-Hardware | `512 -> 128K` decode & prefill/TTFT ladders (`L3 ~4K` cliff, `W5-11` CPU FA `BT` tiling), `P52` vs. `Strix Halo 128 GiB` vs. `RTX 3090`, live `W5-9` `43.7x` verify rescue |

### Figure 1: Hardware Topology, 5-Wave Speedup, Controlled A/B Evidence & Safety Invariants

![Figure 1: Workstation Orion Hardware Topology, 5-Wave Speedup, Controlled A/B Evidence, and Safety Invariants](assets/figures/fig1_orion_architecture_and_throughput.png)

*Figure 1.* **Workstation Orion hardware topology, 5-wave throughput progression, controlled A/B evidence, and hard memory invariants.** **(a)** Measured Layer-0 Von-Neumann bus topology of the ThinkPad P52 (Intel Core i7-8850H 6C/12T AVX2, 32 GiB DDR4-2666 at `30.37 GB/s` peak / `20.32 GB/s` loaded knee, PCIe 3.0 x16 at `12.83 GB/s` pinned / `6.91 us` latency, NVIDIA Quadro P1000 `sm_61` 4 SMs / 4 GiB GDDR5 at `88.09 GB/s`) paired with Wave-5 MECE per-eval latency splits across all 6 production presets. **(b)** Verified bare-metal decode throughput gains from initial P52 baselines to the locked Wave-5 stack (`W5-1E-v2 + W5-9`, `100% BIT_EXACT` greedy parity): `1.36x` to `2.40x` on the 3-domain suite (up to `71.5 tok/s` / `2.04x` on the 7-prompt Gemma-4-E2B benchmark). **(c)** Controlled alternating A/B forest plot reporting `95%` Student-`t` confidence intervals (asterisk denotes 2-pair `AB/BA` span for live-chat `T=0.1` `W5-9`) with zero cherry-picking: 5 KEPT statistically significant wins (top, teal) alongside 5 honestly REVERTED/DISPROVEN Wave-5 slices (bottom, brick vermilion), including `W5-10` `Q8_0` `LDS.128` (`-4.09%`, `0/4` regression). **(d)** Hard resource safety invariants verified at `500 ms` telemetry cadence across all 6 presets: Peak VRAM strictly below the `3,900 MiB` safety wall (`2,677` to `3,880 MiB` vs. `4,031 MiB` physical), `VmSwap = 0 kB`, and `0` fatal errors.

### Figure 2: System Model v3.3 3-Pipe Roofline Physics, Zero-Refit Validation & 4-Gen Silicon Scaling

![Figure 2: System Model v3.3 3-Pipe Instruction Roofline, Zero-Refit Validation, and 4-Generation Silicon Scaling](assets/figures/fig2_system_model_v33_physics_and_validation.png)

*Figure 2.* **System Model v3.3 first-principles 3-pipe roofline physics, zero-refit validation, and 4-generation silicon scaling.** **(a)** Live-computed `sm_61` 3-pipe `MEM + ALU + LSU` instruction roofline (`orion_opt_lab.instruction_roofline`, Minkowski `p=4`) contrasting the 4:1 ALU-to-LSU ridge split (`I_ridge_LSU = 0.0538` vs. `I_ridge_ALU = 0.215 warp-inst/B`), live Cold-L2 FP32 agreement (`82.37` predicted vs. `82.39 GB/s` observed, `0.01%` error), `Q4_K B=1` bit-unpack ceiling (`35.9%` unpack), the `W5-1E-v2` `Q8_0 B=6` occupancy jump (`104r/16w -> 64r/32w`, `+10.3%` E2E), and the honestly falsified `W5-10` `LDS.128` prediction. **(b)** Zero-refit predicted vs. measured step latency on bare-metal P52 `prof2` traces: `2.27%` MAPE and `+0.55%` signed log-ratio bias across the 5 non-flush models (down from `85.07%` in v2, MECE conservation error `< 2e-8 us`), while transparently exposing the `+20.05 ms` `MAX_EVENTS=4096` profiler flush artifact on Inkling-2 (closed by raising `MAX_EVENTS` to `16384`). **(c)** Live Cold-L2 GEMV bandwidth attainment `eta_q` across 4 NVIDIA generations (Quadro P1000 `sm_61`, Tesla T4 `sm_75`, L4 `sm_89`, A100-SXM4-80GB `sm_80` at `1,702.2 GB/s`), showing `Q4_0` attainment dropping to `53.5%` on 108-SM A100 as fixed `1.5-4.3 ms` host/tail overheads expand from `1-5%` to `25-65%` of total step time. **(d)** XShare skewed distinct-expert occupancy at `B=8` across 4 real sparse MoE models, cutting MAPE from `62.0%` (Uniform, `z_WH = +15.13`) and `19.4%` (v3.1) to `4.98%` (v3.3 `E_skew`, `z_WH = -0.06` PASS), alongside zero-parameter multi-SM tail-wave efficiency `wave_eff_LT` (`0.998` neutral on P1000; `0.916` on 58-SM L4 closing `98.4%` of the `-6.72%` gap; `+21%..+91%` `split-K` matmul headroom on A100/Blackwell).

### Figure 3: Sparse-MoE Caching, Miss-Rate Scaling, Lossless Speculation & KLD Falsification

![Figure 3: Sparse-MoE Caching, Calibrated Miss-Rate Scaling, Lossless Speculation, and KLD Falsification](assets/figures/fig3_moe_cache_and_speculation_economics.png)

*Figure 3.* **Sparse-MoE expert caching, 1.19M-token miss-rate scaling, lossless speculative adaptation, and KLD falsification gating.** **(a)** 6-policy L3 MoE expert cache showdown at tight `10%` VRAM (4-model mean across 12 real `.mct1` traces): SpecMD Least-Stale is refuted (`11.1%` / `12.1%`), SIEVE suffers catastrophic `-22.8 pp` cyclic collapse under layer-sweep decode (`55.6% -> 26.9%`), and Orion `ClassLRU+W4` achieves Pareto optimality (`53.8%` decode hit rate while cutting PCIe expert uploads by `68%` to `79%` vs. S3-FIFO across `48/48` cells). **(b)** Empirical miss-rate curves across `1.19M` routing tokens falsifying the legacy `cap_frac^0.55` stub (`12.6-23.2 pp` MAE) and establishing calibrated `w4_s3fifo` power-law exponents `gamma in [0.246, 0.402]`. **(c)** Left: `W14` on-policy drafter LoRA rank scaling across 18 real L4 F16 GGUF v3 adapters proving `r=8` (`5.1-9.7 MiB`) captures `68-74%` of `r=32` acceptance gains at `25%` VRAM (`CT-4A` `54/54 BIT_EXACT`). Right: `34 MiB 0-KV` `VARIANT_DFLY` Qwen3.6 v3 training trajectory (monotonic OOD AR `E[tau]` `1.000 -> 1.391`, code `1.656`) vs. the `13.7 MiB` L4 PoC ceiling (`E[tau] = 2.67`, `h1 = 65.6%`). **(d)** Log-scale empirical KLD falsification gate against the `KLD <= 0.01` lossless boundary: Gemma-4-E2B MTP (`0.0000`), W4 Qwen3.6 (`0.0062`), and W4 LFM2.5-24B (`0.0087`) pass, W7 LoopSpec passes KLD (`0.0036`) but is killed at `0x` net speed, while Gemma-4-26B F32-router forcing (`0.077 -> 0.082` / `0.084 -> 0.086`) and V4 last-loop skipping (`0.138`) are empirically falsified and reverted.

### Figure 4: Multi-Context Scaling (All 6 Models) & Cross-Hardware Performance Tradeoffs

![Figure 4: Multi-Context Scaling Across All 6 Production Models and Cross-Hardware Performance Tradeoffs](assets/figures/fig4_long_context_and_hardware_tradeoffs.png)

*Figure 4.* **Multi-context scaling across all 6 production models and cross-hardware performance tradeoffs (ThinkPad P52 vs. Strix Halo vs. RTX 3090).** **(a)** Logarithmic multi-context decode throughput (`512` to `128K` tokens) for all 6 production presets sharing a single top legend with panel b; filled markers show verified bare-metal P52 live measurements (`512`-token anchors across all 6 presets plus the `10K` Qwen3.6 anchor), while dashed curves with open markers show analytical System Model v3.3 KV-bandwidth projections (automatically replaced by solid live curves when `--data-dir` supplies `opus_audit_context_ladder.json`). The vertical dotted line marks the `9 MiB` i7-8850H L3 cache boundary (`~4K` global KV on Inkling-2), beyond which `W5-11` CPU FlashAttention `BT` query tiling collapses speculative verify DDR4 KV re-reads from `3x` to `1x` (`-41` to `-228 ms/eval`). **(b)** Logarithmic multi-context prefill throughput (`pp`, `tok/s`) with iso-TTFT reference contours (`10 s`, `1 min`, `10 min`) exposing the `O(L^2)` compute wall for cold `128K` prompts and motivating persistent KV prefix caching. **(c)** Cross-hardware decode throughput comparing live bare-metal ThinkPad P52 (solid blue) against analytical roofline projections for AMD Strix Halo `128 GiB` UMA (hatched ochre ranges) and NVIDIA RTX 3090 `24 GiB` GDDR6X (hatched teal ranges). **(d)** Log-scale cross-hardware prefill (`pp512`) and `16K` TTFT illustrating the `10x` to `60x` MoE prefill jump when moving from 45 W AVX2 CPU-MoE to full-GPU tensor compute, alongside the live bare-metal `W5-9` `O(k)` penalty sampler rescue (`43.7x` faster `verify_us` on LFM3 greedy and `+7.60%` live-chat `T=0.1` throughput to `29.69 tok/s` on LFM2.5-24B, `100% BIT_EXACT`).

<details>
<summary><b>Supplementary Diagrams: Architecture Stack, Hardware Limits & Multi-Hardware Scaling (RTX 3090 / Strix Halo)</b></summary>

#### Wave 3 Optimization Architecture & Remaining Hardware Limits
![Workstation Orion Wave 3 Optimization Architecture & Hardware Limits](assets/orion-wave3-architecture-diagram.png)

#### Multi-Hardware Roofline Scaling (Orion -> RTX 3090 -> Strix Halo 128 GB)
![Multi-Hardware Local LLM Roofline & Scaling Projection](assets/orion-multi-hardware-roofline.png)

#### Per-Model Stage Curves & Live CLI Scorecard
![Workstation Orion 6-Model Decode Growth Curves](assets/orion-decode-growth-curves.png)
![Workstation Orion Live Audited Terminal Summary (Cand 1..9 + Wave 2 + Wave 3 COMPLETE)](assets/orion-reddit-terminal.png)

</details>

## Campaign Status: Cand 1..9 + Wave 2 + Wave 3 COMPLETE

- **SHA-256 Experiment Ledger ([ledger/LEDGER.md](ledger/LEDGER.md)):** **`51` hash-chained runs** (`#0..50`, `ok: true`, head `4125dbf334`), enforcing `0%` quality loss, `< 3,900 MiB` VRAM, and `0 kB` swap.
- **Verification Gates:** **`45,961/45,961`** unfiltered `test-backend-ops` PASS (`25,013` CPU + `20,948` CUDA0), `6/6` C++ unit test targets PASS (`test-dfly-spec`, `test-spec-k-controller`, `test-moe-cache-w4` `9/9`, `test-llama-mmap` `489/489`, `test-quantize-fns`, `test-arg-parser`), and **`87/87`** `orion-opt-lab` unit & security/ledger Prove-It tests PASS.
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
| **Gemma-4-E2B** (`2.4 GiB`, 100% GPU) | `35.0 t/s` / `668 t/s` | Native `f16/f16` KV `42.1 t/s` / `1,440 t/s`<br>**Cand 8 (`77M` MTP `Q4_0` + `ngram-suffix`, `0 MiB` draft KV):** **`71.5 t/s`** 7-prompt avg (`+70.8%` vs solo; `Mean KLD 0.000000`, `100.0%` top-p) + **Cand 9** SoT `CACHE_PROMPT` (`+34.5%` wall / `+90.9%` `pp`) + **W14** `--lora-draft` `BIT_EXACT` | Decode **`2.04x`**<br>Prefill **`2.15x`** | `128K`, `2,685..2,759 MiB`, `0 kB` Swap |
| **Qwen3.6-35B-A3B** (`19.5 GiB`, 256 Exp) | `11.1 t/s` / `~36 t/s` | Plain `19.0 t/s` / `191+ t/s` (+ **Cand 4/5** + **G2+L2** `pp128 +19.4%` + **W1** ReplaySSM + **W4** S3-FIFO/heatmap)<br>DFlash2 **`30.4 t/s`** (`+142%` + `3C-1/2` + **Cand 6A** + **W8** Async PipeSpec `+4.51%` `3/3` wins, `50/50` graph stress)<br>128K-DFlash Tech: **`17.3 t/s`** (`10K` ctx `pp +95.8%`) | Decode **`2.74x`**<br>Prefill **`5.8x`** | `128K`, `< 3,875 MiB`, `0 kB` Swap |
| **Gemma-4-26B-A4B** (`QAT`, 128 Exp) | `18.7 t/s` / `43 t/s` | Plain `23.7 t/s` (`91%` B=1 bus)<br>MTP **`29.6 t/s`** / `184 t/s` (`3C-2 +5.6%`, **Cand 5 V7** `+2.31%`, **Cand 6A** `+0.63%`, **W3** native `sm_61 DKQ=512` **`+6.01%`**, `-16 MiB` VRAM, **W4** heatmap, **W8** safe auto-bypass) | Decode **`+58%`**<br>Prefill **`4.2x`** | `32K`, `3,733..3,863 MiB`, `0 kB` Swap |
| **LFM2.5-24B-A2B** (`QAD-Q4_0`, 64 Exp) | `19.7 t/s` / `34 t/s` | Plain **`29.7 t/s`** / **`274 t/s`** (+ **Cand 7A+7B** ShortConv `6->1` + DSpark cleanup `tg +1.5..2.9%`, `pp +1.67%`, `-4 MiB` VRAM + **W1** ReplaySSM + **W4** heatmap + **W14** `18/18` L4 LoRAs `+8.19..12.08 pp` TF Top-1) | Decode **`+51%`**<br>Prefill **`8.1x`** | `48K`, `3,711..3,843 MiB`, `0 kB` Swap |
| **LFM3-1.7B** (`Q8_0`, 100% GPU) | `25.8 t/s` / `640 t/s` | Plain `37.3 t/s` (`98%` GDDR5 kernel)<br>DFlash **`41.5 t/s`** (`3C-1 de_uml +61.2%` + **Cand 6A** + **Cand 7A+7B** **`+1.96..+2.42%` `7/7` `p=0.0156`**, `-4 MiB` VRAM + **W1** ReplaySSM) | Decode **`+61%`** | `160K`, `3,472 MiB`, `0 kB` Swap |
| **Inkling-2-Mini** (`15.5 GiB`, 3-Loop 48L) | `8.5 t/s` / `27 t/s` | Solo **`12.1 t/s`** / `74 t/s` (**Cand 9** CoT fix + **W4** S3-FIFO `-27.9%` uploads + **G2+L2** `+1.0%` tg, `100% BIT-EXACT`)<br>8-Slot **`18.3 t/s`** (`W7` LoopSpec **DISPROVEN**) | Solo **`+42%`**<br>8-Slot **`2.15x`**<br>Prefill **`2.7x`** | **`256K`**, `3,682 MiB`, `0 kB` Swap |

### Standalone Sanitized `llama.cpp` Patches (`patches/`)
Clean, PII-free, kill-switch-gated patch buckets exported directly against upstream `llama.cpp` `b12631` (`e300919`) covering all audited **Phase U + V + Cand 1..9 + Wave 2 (`W1`, `W3`, `W4`, `G2+L2`, `W8`, `W14`) + Wave 3 (`W3-1`, `W3-2`, `W3-6A`, `W3-7` `VARIANT_DFLY`, `#296`)** kernels, schedulers, speculative engines, headers, and tests (**`98` files** including `5` new untracked headers/tests, **`96` runtime kill-switches**, `45,961/45,961` `test-backend-ops` PASS). See **[patches/MANIFEST.md](patches/MANIFEST.md)** for exact file counts and runtime `ORION_*` kill-switches.

## What Is Inside This Repository

### 1. Layer-0 Silicon Probe & 5-Law Control Plane (`orion_opt_lab`, stdlib + NumPy)
- **`orion_opt_lab/hw_probe.py` + `hw_probe_v2.py` + `csrc/orion_hw_probe.cu`** (Layer-0 Portable Silicon System Identification):
  - Self-contained C++17/CUDA micro-probe measuring real CPU IMC scaling & TLB/row-miss knees, PCIe `alpha + size/beta`, coupled IMC+PCIe-DMA contention (`k_cpu_dma`, `k_dma_cpu`), GPU launch/CUDA-Graph/sync bubbles, L2-vs-VRAM off-chip bandwidth, and sustained shared-TDP thermal coupling.
  - Ships calibrated Layer-0 JSON profiles in **`profiles/`**: **[profiles/orion_p52_v2.json](profiles/orion_p52_v2.json)** (`Quadro P1000 sm_61`), **[profiles/colab_t4_v2.json](profiles/colab_t4_v2.json)** (`Tesla T4 sm_75`), and **[profiles/colab_l4_v2.json](profiles/colab_l4_v2.json)** (`NVIDIA L4 sm_89`).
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

# 1. Run all 87 unit tests, repo integrity & privacy audit (synthetic GGUFs, <4s, 0 GPU load)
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

# 8. Verify SHA-256 experiment ledger integrity (51 chained entries)
python3 -B -m orion_opt_lab ledger verify ledger/orion_runs.chained.jsonl

# 9. Inspect calibrated Layer-0 silicon profile (Orion P52 v2, T4, or L4)
python3 -B -m orion_opt_lab hw-probe --from-json profiles/orion_p52_v2.json

# 10. Run Top-Down L4 -> L0 MECE session diagnosis
python3 -B -m orion_opt_lab diagnose --silicon profiles/orion_p52_v2.json --trace /path/to/cuda_profile.jsonl

# 11. Compute coupled 5-Layer optimal config & online K*(H_sem) policy
python3 -B -m orion_opt_lab optimize --silicon profiles/orion_p52_v2.json --workload qwen36-35b-a3b
```

## License

MIT License. See [LICENSE](LICENSE).
