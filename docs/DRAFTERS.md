# Lossless Speculative Drafters

This page catalogs verified **100% lossless** speculative decoding drafters trained and audited with `rooflab` (`orion-opt-lab`). All teacher weights stay completely frozen (`0.00%` target drift), and exact rejection sampling preserves the target model's output distribution mathematically.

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
rooflab ocr-bench --url http://127.0.0.1:8000/v1 --concurrency 1,2,4 --prefetch 4 --trim-margins --patch-align 28 --loop-guard --max-cer-pct 0.0
rooflab live --web --url http://127.0.0.1:8000
```

*(Earlier v1 ground-truth baseline checkpoint: [`Scientist42/chandra-ocr-2-mmflash-dpace`](https://huggingface.co/Scientist42/chandra-ocr-2-mmflash-dpace), `model.safetensors` `sha256: 7397f7f8f497912e9ea8aaefbd99958097e853ad51c1c72f49aeb9a079440953`, ground-truth OOD `1.6090 -> 5.0041`.)*

## 2. Chandra-OCR-2 Drop-In Stock-MTP v2 (`vLLM`, `SGLang`, `llama.cpp`, `0 B` Extra VRAM)

- **Hugging Face Repo:** [`Scientist42/chandra-ocr-2-mtp-dpace-v2`](https://huggingface.co/Scientist42/chandra-ocr-2-mtp-dpace-v2)
- **Frozen Teacher:** [`datalab-to/chandra-ocr-2`](https://huggingface.co/datalab-to/chandra-ocr-2) (`BF16`, untouched; `0.00%` target drift)
- **Architecture:** Zero-Init Residual LoRA (`r=16`, `B=0`) merged back in IEEE FP32 (`max_abs_diff = 1.526e-05 << 1e-4`) into the exact `15` canonical stock `mtp.*` tensors (`241,200,904` bytes, **`0 B` extra VRAM** vs. stock `chandra-ocr-2`)
- **Objective:** Visual-Dependence Token Weighting (`KL(p_vis || p_blind)`, `beta=2.0`) + EAGLE-3 step-weighted `K=1..5` rollout (`85%` gradient on `K=2..5`) + Hidden-State Feature-Alignment Loss (`SmoothL1 + Cosine`) + Step-0 Stock KL Anchor (`lr=3e-5`, `5` epochs)
- **Training Data:** Public OCR datasets only (`fhswf/german_handwriting`, `naver-clova-ix/cord-v2`, `HuggingFaceM4/DocumentVQA`, `lukbl/LaTeX-OCR-dataset`, plus synthetic OCR templates; `OmniDocBench` / `olmOCR-bench` strictly excluded).
- **Weights SHA-256 (`model-mtp-dpace-v2.safetensors`, `241,200,904` bytes):**
  `46a7234c6eb14887ceed3c9b2fd11ce5d6ff98a09c47cf498fc64dab365df76d`

### Held-Out 5-Domain Unseen OOD Acceptance Length (`E[tau]` at `K=4`)

All 5 unseen OCR domains improved monotonically across 5 epochs (`+0.0123 -> +0.0528 -> +0.0775 -> +0.0918 -> +0.0965`) with zero regressions:

| Unseen OCR Domain | Stock `chandra-ocr-2` (`K=4`) | Tuned `MTP v2` (`K=4`) | Delta | Gate |
| :--- | ---: | ---: | ---: | :--- |
| `handwriting_forms` | `2.7761` | **`2.9158`** | `+0.1397` | `PASS` |
| `en_papers` | `2.8690` | **`2.9993`** | `+0.1303` | `PASS` |
| `de_docs` | `2.7126` | **`2.8021`** | `+0.0895` | `PASS` |
| `math_latex` | `2.9853` | **`3.0695`** | `+0.0842` | `PASS` |
| `tables_html` | `3.1491` | **`3.1878`** | `+0.0387` | `PASS` |
| **Mean (5 Domains)** | **`2.8984`** | **`2.9949`** | **`+0.0965`** | **`PASS_EXPORT_APPROVED`** |

### Repack & Serve (`vLLM`, `SGLang`, or `llama.cpp` GGUF)

```bash
hf download Scientist42/chandra-ocr-2-mtp-dpace-v2 --local-dir ./chandra2-mtp-v2
python3 ./chandra2-mtp-v2/repack_chandra2_mtp_v2.py \
  --base-model datalab-to/chandra-ocr-2 \
  --mtp-safetensors ./chandra2-mtp-v2/model-mtp-dpace-v2.safetensors \
  --out-dir ./chandra-ocr-2-mtp-v2-repacked
```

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

> **Scientific Honesty Note (Unpublished Candidates):** Two Wave-5 D-PACE drafter candidates (`W5_F_GEMMA4_E2B_DPACE` `#85` and `W5_C_QWEN36_DFLASH2_DPACE` `#86`) passed offline Colab OOD gates but were **DISPROVEN** on bare-metal ThinkPad P52 end-to-end A/B gates (`-3.67%` and `-1.66%` vs. stock drafters), and `Session E1 v2` (`MMFlash v2` experimental run) aborted honestly (`ABORTED_OOD_REGRESSION` on `handwriting_forms@B16` after an upstream `olmOCR-mix` streaming timeout fell back to synthetic pages) to protect the published `Scientist42/chandra-ocr-2-mmflash-dpace` v1 checkpoint (`E[tau]=5.00`). Per our strict `rooflab` publishing standard, disproven or regressed weights are intentionally withheld and logged transparently in [ledger/LEDGER.md](../ledger/LEDGER.md).

## License & Attribution

- Upstream teacher [`datalab-to/chandra-ocr-2`](https://huggingface.co/datalab-to/chandra-ocr-2) is governed by Datalab's **AI Pubs Open RAIL-M (Modified)** license.
- Warm-start drafter [`FSCCS/Qwen3.5-4B-MMFlash`](https://huggingface.co/FSCCS/Qwen3.5-4B-MMFlash) is licensed under **Apache 2.0**.
- Verify compliance with upstream license terms before commercial deployment.
