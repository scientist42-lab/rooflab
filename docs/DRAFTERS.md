# Lossless Speculative Drafters

This page catalogs verified **100% lossless** speculative decoding drafters trained and audited with `rooflab`. All teacher weights stay completely frozen (`0.00%` target drift), and exact rejection sampling preserves the target model's output distribution mathematically.

## 1. Chandra-OCR-2 MMFlash D-PACE v3 (Recommended, On-Policy `2.40x` over v1, `vLLM` & `SGLang`)

- **Hugging Face Repo:** [`Scientist42/chandra-ocr-2-mmflash-dpace-v3`](https://huggingface.co/Scientist42/chandra-ocr-2-mmflash-dpace-v3) *(v1 baseline preserved at [`Scientist42/chandra-ocr-2-mmflash-dpace`](https://huggingface.co/Scientist42/chandra-ocr-2-mmflash-dpace))*
- **Frozen Teacher:** [`datalab-to/chandra-ocr-2`](https://huggingface.co/datalab-to/chandra-ocr-2) (`BF16`, untouched; `0.00%` target drift)
- **Architecture:** Zero-Init Residual LoRA (`r=32`, `alpha=32`, `B=0`) over v1 merged back in IEEE FP32 (`allow_tf32=False`, `max_abs_diff = 2.766e-05 << 1e-4`) into exact `58` canonical `DFlashDraftModel` tensors (`block_size=16`, `target_layer_ids=[1, 8, 15, 22, 29]`, **`0 B` extra VRAM vs. v1**)
- **Objective:** Dual-block (`75%` `B=16` + `25%` `B=8`) on-policy teacher distillation (`800` batched shards, `2,400` optimizer steps) + MMFlash visual-dependence KL weighting (`beta=2.0`, `cap=4.0`) + AngelSpec D-PACE (`rho=0.5`) + Step-0 v1 KL anchor (`0.05`)
- **Training Data:** `1,200/1,200` (`100.0%`) real public OCR images (`0` synthetic fallback: `fhswf/german_handwriting`, `naver-clova-ix/cord-v2`, `HuggingFaceM4/DocumentVQA`, `naver-clova-ix/synthdog-en`, `HuggingFaceM4/the_cauldron`, `lukbl/LaTeX-OCR-dataset`; `OmniDocBench` / `olmOCR-bench` strictly excluded).
- **Weights SHA-256 (`model.safetensors`, `1,074,860,792` bytes):**
  `cf38db2bed6653aee1562019bc34196707f98e297dff9350e29c48a01302eafc`

### Held-Out 5-Domain On-Policy OOD Acceptance Length (`E[tau]`, Real `chandra-ocr-2` Rollouts)

| Unseen OCR Domain (On-Policy) | v1 (`B=16`) | **`v3` (`B=16`)** | **`B=16` Gain** | v1 (`B=8`) | **`v3` (`B=8`)** | **`B=8` Gain** | Gate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `en_papers` | `2.3889` | **`6.2083`** | `+3.8194` (`2.60x`) | `2.3158` | **`4.8618`** | `+2.5460` (`2.10x`) | `PASS` |
| `tables_html` | `2.7083` | **`6.1667`** | `+3.4584` (`2.28x`) | `2.3750` | **`5.0000`** | `+2.6250` (`2.11x`) | `PASS` |
| `math_latex` | `2.0972` | **`5.9583`** | `+3.8611` (`2.84x`) | `2.5263` | **`4.8289`** | `+2.3026` (`1.91x`) | `PASS` |
| `handwriting_forms` | `2.1667` | **`4.7639`** | `+2.5972` (`2.20x`) | `1.8026` | **`4.0132`** | `+2.2106` (`2.23x`) | `PASS` |
| `de_docs` | `1.9583` | **`4.0278`** | `+2.0695` (`2.06x`) | `1.7368` | **`3.8092`** | `+2.0724` (`2.19x`) | `PASS` |
| **Mean (5 Domains)** | **`2.2639`** | **`5.4250`** | **`+3.1611` (`2.40x`)** | **`2.1513`** | **`4.5026`** | **`+2.3513` (`2.09x`)** | **`PASS_EXPORT_APPROVED`** |

### Launch with vLLM (RTX 3090 / 4090 / A100 / H100)

```bash
vllm serve datalab-to/chandra-ocr-2 \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --attention-backend FLASH_ATTN \
  --speculative-config '{"method": "dflash", "model": "Scientist42/chandra-ocr-2-mmflash-dpace-v3", "num_speculative_tokens": 15}'
```

### Launch with SGLang (RTX 3090 `sm_86` and newer)

```bash
SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1 python3 -m sglang.launch_server \
  --model-path datalab-to/chandra-ocr-2 \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path Scientist42/chandra-ocr-2-mmflash-dpace-v3 \
  --speculative-dflash-block-size 16 \
  --dtype bfloat16 \
  --attention-backend flashinfer \
  --mm-attention-backend sdpa \
  --disable-radix-cache \
  --trust-remote-code
```

### Measure End-to-End Gain with `rooflab`

```bash
rooflab ocr-bench --url http://127.0.0.1:8000/v1 --concurrency 1,2,4 --prefetch 4 --trim-margins --patch-align 28 --max-cer-pct 0.0
rooflab live --web --url http://127.0.0.1:8000
```

*(Earlier v1 ground-truth baseline checkpoint: [`Scientist42/chandra-ocr-2-mmflash-dpace`](https://huggingface.co/Scientist42/chandra-ocr-2-mmflash-dpace), `model.safetensors` `sha256: 7397f7f8f497912e9ea8aaefbd99958097e853ad51c1c72f49aeb9a079440953`, ground-truth OOD `1.6090 -> 5.0041`.)*

## 2. Chandra-OCR-2 Drop-In Native-MTP D-PACE v3 (`vLLM`, `SGLang`, `llama.cpp`, `0 B` Extra VRAM)

- **Hugging Face Repo:** [`Scientist42/chandra-ocr-2-mtp-dpace-v3`](https://huggingface.co/Scientist42/chandra-ocr-2-mtp-dpace-v3) *(earlier v2 baseline preserved at [`Scientist42/chandra-ocr-2-mtp-dpace-v2`](https://huggingface.co/Scientist42/chandra-ocr-2-mtp-dpace-v2))*
- **Frozen Teacher:** [`datalab-to/chandra-ocr-2`](https://huggingface.co/datalab-to/chandra-ocr-2) (`BF16`, untouched; `0.00%` target drift)
- **Architecture:** Zero-Init Residual LoRA (`r=32`, `alpha=32`, `B=0`) merged back in IEEE FP32 (`allow_tf32=False`, `max_abs_diff = 1.717e-05 << 1e-4`) into the exact `15` canonical stock `mtp.*` tensors (`241,200,904` bytes, **`0 B` extra VRAM** vs. stock `chandra-ocr-2`)
- **Objective:** On-policy `K=5` D-PACE self-distillation (`rho=0.5`, `topk=64`) + scheduled sampling (`p_ss = 0.30 -> 0.80`) + MMFlash visual-dependence KL weighting (`beta=2.0`, `cap=4.0`) + hidden-state alignment (`lambda_feat=0.5`) + Step-0 stock KL anchor (`0.05`) (`kits/training/train_chandra2_mtp_dpace_v3.py`)
- **Training Data:** `1,200/1,200` (`100.0%`) real public OCR images (`0` synthetic fallback: `fhswf/german_handwriting`, `lukbl/LaTeX-OCR-dataset`, `HuggingFaceM4/DocumentVQA`, `naver-clova-ix/cord-v2`, `naver-clova-ix/synthdog-en`, `HuggingFaceM4/the_cauldron`; `OmniDocBench` / `olmOCR-bench` strictly excluded).
- **Weights SHA-256 (`model-mtp-dpace-v3.safetensors`, `241,200,904` bytes):**
  `d024fa0f23132afe4fda4d278868d66f606c7bb0b6f73b46393921a00a59a6e2`

### Held-Out 5-Domain On-Policy OOD Acceptance Length (`E[tau]` at `K=4` & `K=5`)

Nearly **`10x`** the acceptance gain of `v2` (`+0.9499` vs. `+0.0965` at `K=4`), winning all `5/5` unseen OCR domains with zero regressions:

| Unseen OCR Domain | Stock `mtp.*` (`K=4`) | **`MTP v3` (`K=4`)** | Delta (`K=4`) | **`MTP v3` (`K=5`)** | Gate |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `de_docs` | `2.7140` | **`3.5902`** | `+0.8762` | `3.8784` | `PASS` |
| `en_papers` | `2.9104` | **`3.9331`** | `+1.0227` | `4.3041` | `PASS` |
| `handwriting_forms` | `2.8082` | **`3.6764`** | `+0.8682` | `3.9812` | `PASS` |
| `math_latex` | `2.9257` | **`4.0070`** | `+1.0813` | `4.4241` | `PASS` |
| `tables_html` | `3.3191` | **`4.2203`** | `+0.9012` | `4.7021` | `PASS` |
| **Mean (5 Domains)** | **`2.9355`** | **`3.8854`** | **`+0.9499`** | **`4.2580`** | **`PASS_EXPORT_APPROVED`** |

- **Live RTX 3090 FE (`vLLM 0.34.0`, `300 W` cap, `C=16`, `--enable-prefix-caching`):** **`55.09 pages/min`** | **`1,075.6 tok/s`** aggregate decode | **`322.2 J/page`** (`7.45x` lower GPU board energy/page than `C=1`; live acceptance `3.72-3.98`).

### Repack & Serve (`vLLM`, `SGLang`, or `llama.cpp` GGUF)

```bash
hf download datalab-to/chandra-ocr-2 --local-dir ./chandra-ocr-2
hf download Scientist42/chandra-ocr-2-mtp-dpace-v3 --local-dir ./chandra2-mtp-v3

python3 ./chandra2-mtp-v3/repack_chandra2_mtp_v3.py \
  --base-hf-dir ./chandra-ocr-2 \
  --mtp-safetensors ./chandra2-mtp-v3/model-mtp-dpace-v3.safetensors \
  --out-dir ./chandra-ocr-2-mtp-v3-repacked

vllm serve ./chandra-ocr-2-mtp-v3-repacked \
  --dtype bfloat16 --max-model-len 16384 --gpu-memory-utilization 0.88 \
  --enable-prefix-caching --speculative-config '{"method":"mtp","num_speculative_tokens":4}'
```

*(Earlier v2 baseline checkpoint: [`Scientist42/chandra-ocr-2-mtp-dpace-v2`](https://huggingface.co/Scientist42/chandra-ocr-2-mtp-dpace-v2), `model-mtp-dpace-v2.safetensors` `sha256: 46a7234c6eb14887ceed3c9b2fd11ce5d6ff98a09c47cf498fc64dab365df76d`, 5-domain OOD `2.8984 -> 2.9949` at `K=4`.)*

## 3. Gemma-4-26B-A4B-it MTP D-PACE (`llama.cpp`, `Q4_0` GGUF)

- **Hugging Face Repo:** [`Scientist42/gemma-4-26B-A4B-it-mtp-dpace-Q4_0-GGUF`](https://huggingface.co/Scientist42/gemma-4-26B-A4B-it-mtp-dpace-Q4_0-GGUF)
- **Frozen Target:** `google/gemma-4-26B-A4B-it` (`0.00%` target drift; bit-identical greedy output under rejection sampling)
- **Drafter:** `mtp-gemma-4-26B-A4B-it-w5-dpace-Q4_0.gguf` (`241 MiB`, `Q4_0`, `4` MTP layers)
- **Weights SHA-256:** `f7a16ed5a0de3c914e4dcb67c85a5b8c8b1055d24a0916d1fca1c1a14489883b`
- **Held-Out 5-Domain OOD Gate (`PASS_EXPORT_APPROVED`):** Mean `E[tau]` **`2.5191 -> 2.8455`** (`+0.3263`, `5/5` unseen domains improved: `long_ctx_rag +0.57`, `code_refactor +0.38`, `json_agent +0.36`, `de_prose +0.19`, `stem_science +0.13`).

```bash
hf download Scientist42/gemma-4-26B-A4B-it-mtp-dpace-Q4_0-GGUF \
  mtp-gemma-4-26B-A4B-it-w5-dpace-Q4_0.gguf --local-dir ./drafters

llama-server \
  -m ./gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf \
  -md ./drafters/mtp-gemma-4-26B-A4B-it-w5-dpace-Q4_0.gguf \
  --draft-max 3 -fa on
```

> **Scientific Honesty Note (Unpublished Candidates):** Two early ThinkPad P52 D-PACE drafter candidates (`W5_F_GEMMA4_E2B_DPACE` `#85` and `W5_C_QWEN36_DFLASH2_DPACE` `#86`) passed offline Colab OOD gates but were **DISPROVEN** on bare-metal ThinkPad P52 end-to-end A/B gates (`-3.67%` and `-1.66%` vs. stock drafters), and `Session E1 v2` (`MMFlash v2` experimental run) aborted honestly (`ABORTED_OOD_REGRESSION` on `handwriting_forms@B16` after an upstream `olmOCR-mix` streaming timeout fell back to synthetic pages) to protect the published `Scientist42/chandra-ocr-2-mmflash-dpace` v1 checkpoint (`E[tau]=5.00`). Per our strict `rooflab` publishing standard, disproven or regressed weights are intentionally withheld and logged transparently in [ledger/LEDGER.md](../ledger/LEDGER.md).

---

## 4. Discrete-GPU Speculative Policy, `DFlash v4`, Broad-Science MTPs & Patch 19A

Empirical discrete-GPU sweeps on RTX 4090 (`sm_89`, [data/rtx4090_spec_sweep_winners.json](../data/rtx4090_spec_sweep_winners.json)) and RTX 3090 (`sm_86`, [data/wave5_13_live_sanity.json](../data/wave5_13_live_sanity.json)) established four production speculative-decoding rules codified in [ADR-006](decisions/ADR-006-lossless-speculative-decoding-and-dynk-policy.md):

### 4.1 `ORION_SPEC_CONF_DYNK=0` Default (Patch 13, `FALS-SPEC-CONF-DYNK-FULLGPU`)
- Disabling confidence-gated dynamic K (`conf_dynk = false` by default in Patch 13 `wave5_13_spec_zero_d2h_dflash_tree.patch`; opt-in MoE-only + `{0,2,4,6}` K-bucketing) outperformed `ORION_SPEC_CONF_DYNK=1` across **`3/3` Full-GPU Dense/MoE models** (`+11.1%` Gemma-4-26B MTP, `+5.2%..+10.9%` DFlash v3/v4, **`+75.5%` official `Qwen/Qwen3.8-27B`**, **`+53.9%` `empero-ai/Qwen3.8-35B-A3B-Distill`**).
- **Root Cause:** `conf_dynk=ON` forces full-vocab `top_k_softmax(8)` + uncoalesced D2H copy + 11-shape CUDA Graph thrashing instead of the 4-byte GPU argmax fast path (`-bs 1`).
- **Live RTX 3090 Proof (Patch 13):** Official `Qwen/Qwen3.8-27B` Stock-MTP default jumped to **`109.0 t/s` (`2.36x` vs Plain `46.2`, `3/3` greedy exact, `VmSwap = 0`)**. On RTX 4090, `mtp_w5_k6_nodynk` leads `Gemma-4-26B` (`428.76` cold / `653.54` hot / `519.98` `T=0.6`, `739.59` warm SAM).

### 4.2 `Gemma-4-26B` Broad-Science `DFlash v4` (`10/10` OOD) + `Tree8/12` BFS Fix + `Q4_0` (`-192 MiB`)
- **OOD Gate ([data/dflash_v4_train_summary.json](../data/dflash_v4_train_summary.json)):** **PROMOTED (`gate_pass = true`, `step0_diff = 0.0`, `10/10` unseen OOD domains strictly positive vs BOTH `v2` AND `v1`):**
  - Single-anchor 200-OOD `K=15`: `v1 2.3650 -> v2 2.4100 ->` **`v4 3.3800`** (`+0.9700` vs `v2`, `min_domain_delta = +0.1000`, resolving `v3`'s `de_prose`/`json_agent` dips).
  - 600-sample multi-anchor OOD `K=15`: `v1 2.3700 -> v2 2.5417 ->` **`v4 3.5850`** (`+1.0433` vs `v2`, `10/10` positive); **`Tree-Top4 K=15` `4.1967 -> 5.1767`** (`+0.9800`).
- **Patch 13 `Tree8/12` BFS Fix ([data/wave5_13_live_sanity.json](../data/wave5_13_live_sanity.json)):** `orion_tree_canonicalize_bfs()` + DFlash tree logits row trimming eliminated **`5/5` `DFlash+Tree8/12` `HTTP 500 -> 0`** on live RTX 3090 (`3/3` greedy bit-exact, `T=0.6 394.97 / 399.69 t/s`).
- **`DFlash v4 Q4_0` Sweet-Spot & `Q4_0` vs `Q8_0` Live RTX 3090 Proof ([data/w5_local_spec_dflash_q40_ab.json](../data/w5_local_spec_dflash_q40_ab.json), `39` arms, `CUDA0`-only, `VmSwap = 0 kB`, `0` NaNs):**
  - Quantizing `DFlash v4` (`58` tensors, `22/22` F32 norms verbatim) from `Q8_0` (`472.4 MB`) to `Q4_0` (`257.6 MB`) saves **`204.88 MiB` disk / `182-204 MiB` live VRAM**.
  - **Discovered `B_verify <= 7` (`K <= 6`) Sweet Spot:** Crossing `K >= 7` (`B_verify >= 8`) on 128-expert Top-8 `Gemma-4-26B` hits an MoE verify cliff (`299.89 t/s` at `K=6` -> `247.19` at `K=7` -> `215.74` at `K=8`, while default `ORION_DISABLE_W3_DYNAMIC_K=0` clamped `K=15` to `~1.8` tok/step). Setting `ORION_DISABLE_W3_DYNAMIC_K=1` at optimal `K=6` unlocks:
    - **`DFlash v4 Q4_0 K=6` AB/BA:** **`299.89 t/s` (`1.110x` vs Plain `270.08`, `4/4` same-binary exact)**, **`T=0.6 266.73 t/s`**, `15,342 MiB` VRAM -- beating `DFlash v4 Q8_0 K=6` (`282.17 t/s`, `T=0.6 242.22`, `15,524 MiB`) by **`+6.28%` greedy AND `+10.12%` at `T=0.6`** while saving `182 MiB` VRAM!
    - **`DFlash v4 Q4_0 K=6 + SAM`:** **`304.53 t/s` (`1.128x`)** greedy, **`298.52 t/s` `T=0.6` (`+11.9%` over Plain `T=0.6`)**, **`693.16 t/s` warm** (`Tree12 Q4_0 238.49` vs `Q8_0 224.52` `+6.22%`, `+SAM 912.31 t/s` warm; `Lin15 + SAM 1,018.27 t/s` warm).
    - **`MTP w5 K=6` AB/BA:** **`335.57 t/s` (`1.256x` vs Plain `267.23`, `+SAM 719.09 t/s` warm, `T=0.6 299.99 t/s`, `14,644 MiB`)**.
    - **`LFM2.5-24B` Stock `DSpark Q4_0 K=6`:** **`352.60 t/s` (`1.188x` vs Plain `296.78`)** (`14,270 MiB`, `-148 MiB` vs `Q8_0 351.71 t/s`).
    - **`empero-ai/Qwen3.8-35B-A3B-Distill` (`IQ3_M`, `Plain 281.52 t/s`):** Stock inline MTP (`K=3` `273.35`, `K=4` `251.14`, `K=6` `225.68 t/s`) remains below the `281.5 t/s` `rooflab` Plain speed, honestly confirming high-speed 256-expert `IQ3_M` requires lower per-step draft/verify tax to beat Plain.
- **`rooflab v0.5.0` (`00..20`) 9-Arm Live RTX 3090 Speculative Showdown & `spec_round_anatomy` ([data/w5_final_spec_showdown.json](../data/w5_final_spec_showdown.json), [data/qwen38_35b_spec_round_anatomy.json](../data/qwen38_35b_spec_round_anatomy.json), `VmSwap = 0 kB` across all 9 arms):**
  - **`Gemma-4-26B`:** Plain `271.81` vs **`MTP K=6 394.63 cold / 450.20 hot`** (`1.45x / 1.66x`, `acc = 0.630`, `2/2` exact) vs `DFlash Q4_0 K=6 + SAM 265.88 / 262.97` (`2/2` exact).
  - **Official `Qwen/Qwen3.8-27B`:** Plain `46.30` vs **`Stock-MTP K=6 107.45 cold / 85.03 hot`** (`2.32x`, `acc = 0.477`).
  - **`LFM2.5-24B`:** Plain `342.29` vs **`Stock DSpark Q4_0 K=6 317.58 cold / 406.06 hot`** (`acc = 0.458`).
  - **`empero-ai/Qwen3.8-35B-A3B-Distill` `spec_round_anatomy` (`111` rounds, `mean_acc = 3.604`, `err = 0.0 us`):** **`t_verify_gpu = 11,256.6 us (72.58%)`**, `t_draft_gpu = 4,220.7 us (27.21%)`, `t_host_sync_d2h = 29.4 us (0.19%)`, `t_rollback = 2.6 us (0.02%)` -- proving host/D2H + rollback tax is now `< 0.25%` and verify-side MoE bandwidth governs speculative crossover.

### 4.3 Broad-Science MTP Promotions & Offline LoRA Merge Rule (`FALS-RUNTIME-LORA-DRAFT`)
- **`empero-ai/Qwen3.8-35B-A3B-Distill` (community post-trained distill on `Qwen/Qwen3.6-35B-A3B`, NOT official Alibaba Qwen) Broad-Science `1L-MTP` (`r=32`, [data/qwen38_35b_science_report.json](../data/qwen38_35b_science_report.json)):** `10/10` OOD PASS at `K=4` (`3.0818`) & `K=6` (`3.2633`), **`K=8 = 3.3005`** (`+0.0645`, `merge_max_abs_diff = 9.537e-6`).
- **Official `Qwen/Qwen3.8-27B` Native `1L-MTP v3` (`r=32`, [data/qwen38_mtp_v3_report.json](../data/qwen38_mtp_v3_report.json)):** `beats_v2_gate_passed = true` (`2,389` prompts), **`K=8 = 3.2717`** (`+0.1289` vs Stock / `+0.1515` vs v2).
- **Mandatory Offline Merge:** On RTX 4090, both LoRAs raised real acceptance (`+4.0pp..+5.0pp`) yet runtime `--lora-draft` paid a `-6..-21 t/s` dispatch/matmul tax versus stock until merged offline (`llama-export-lora`, `0.000 ms` runtime tax; codified in `FALS-RUNTIME-LORA-DRAFT`).

### 4.4 Honest `stock_retained` Negative Proofs (`3/3`)
| Candidate Drafter | Report | Primary Metric vs. Stock | Verdict |
| :--- | :--- | :--- | :--- |
| **`LFM2.5-24B-A2B` Broad-Science `DSpark` (`r=32`)** | [lfm25_dspark_report.json](../data/lfm25_dspark_report.json) | `K=9: 4.6471` vs Stock LiquidAI **`4.7267`** (`-0.0796`, `1/10` OOD domains up, `0.00000` HF->GGUF parity) | **`stock_retained`** (`FALS-LFM25-DSPARK-LORA`) |
| **`Gemma-4-31B` `4L` Assistant v3** | [g4_31b_drafter_v3_summary.json](../data/g4_31b_drafter_v3_summary.json) | `K=12: 5.0114` vs Stock **`5.2548`** (`-0.2434`) | **`stock_retained`** |
| **`Inkling-2-Mini` Broad-Science `DSpark v1`** | [inkling_dspark_v1_report.json](../data/inkling_dspark_v1_report.json) | `tau = 4.765` vs Stock Unsloth **`4.970`** (`-0.205`, `8/10` domains regressed) | **`stock_retained`** |

### 4.5 Patch 19A: 1-Launch GPU-Resident MTP Loop + Hybrid `SAM+Tree8/12` (Honest Negative Proof -- Reverted, [data/wave5_19a_live_sanity.json](../data/wave5_19a_live_sanity.json))
Despite passing CPU shadow unit tests (`test-spec-v2-tree` `8/8`, `test-spec-k-controller` PASS), live RTX 3090 verification caught a genuine `step >= 1` draft acceptance drop inside the unrolled in-graph MTP loop across both architectures:
- **Official `Qwen/Qwen3.8-27B` Stock-MTP `K=6` (`Q8_0` KV, AB/BA):** `OFF 119.73 t/s` (`mean acc len 4.70`, `pos=[0.932, 0.773, 0.659, 0.523, 0.455, 0.364]`, `11.97 ms/round`) vs `ON 56.58 t/s` (`mean acc len 2.17`, `pos=[0.932, 0.200, 0.042]`, `10.85 ms/round` `-9.4%` raw draft time, `VmSwap = 0`, `0` NaNs).
- **`Gemma-4-26B` MTP `K=6` (shared read-only KV):** `OFF 256.06 t/s` (`mean acc len 2.48`) vs `ON 229.77 t/s` (`mean acc len 1.72`), isolating root cause to shared `step >= 1` in-graph argmax/state handoff or live server batch interaction; Hybrid `SAM+Tree12` single-shot warm check also dipped `267.97 -> 238.37 t/s`.
- **Disposition:** Cleanly reverted via `git apply -R` (byte-identical restoration verified) with zero regressions so the verified `rooflab v0.5.0` kernel stack (`13..18`, `19b`, `20`) lands cleanly.

## License & Attribution

- Upstream target model [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) and Gemma-4 derivatives are governed by the **Gemma Terms of Use** (`https://ai.google.dev/gemma/terms`) and Gemma Prohibited Use Policy; downstream redistributions of Gemma-derived drafters must retain the Gemma notice and comply with those terms.
- Upstream teacher [`datalab-to/chandra-ocr-2`](https://huggingface.co/datalab-to/chandra-ocr-2) is governed by Datalab's **AI Pubs Open RAIL-M (Modified)** license.
- Warm-start drafter [`FSCCS/Qwen3.5-4B-MMFlash`](https://huggingface.co/FSCCS/Qwen3.5-4B-MMFlash) is licensed under **Apache 2.0**.
- See [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) and verify compliance with all upstream license and model-use terms before redistribution or commercial deployment.
