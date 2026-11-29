# Lossless Speculative Drafters

This page catalogs verified **100% lossless** speculative decoding drafters trained and audited with `rooflab` (`orion-opt-lab`). All teacher weights stay completely frozen (`0.00%` target drift), and exact rejection sampling preserves the target model's output distribution mathematically.

## 1. Chandra-OCR-2 MMFlash D-PACE (`vLLM` & `SGLang`)

- **Hugging Face Repo:** [`Scientist42/chandra-ocr-2-mmflash-dpace`](https://huggingface.co/Scientist42/chandra-ocr-2-mmflash-dpace)
- **Frozen Teacher:** [`datalab-to/chandra-ocr-2`](https://huggingface.co/datalab-to/chandra-ocr-2) (`BF16`, untouched)
- **Warm-Start Drafter:** [`FSCCS/Qwen3.5-4B-MMFlash`](https://huggingface.co/FSCCS/Qwen3.5-4B-MMFlash) (`DFlashDraftModel`, `5` layers, `block_size=16`, `target_layer_ids=[1, 8, 15, 22, 29]`)
- **Objective:** MMFlash visual-grounding-weighted forward-KL + AngelSpec D-PACE (`rho=0.5`)
- **Training Data:** Public OCR datasets only (`naver-clova-ix/cord-v2`, `linxy/LaTeX_OCR`, `HuggingFaceM4/DocumentVQA`) plus synthetic programmatic document templates.
- **Weights SHA-256 (`model.safetensors`, `1,074,860,616` bytes):**
  `7397f7f8f497912e9ea8aaefbd99958097e853ad51c1c72f49aeb9a079440953`

### Held-Out OOD Acceptance Length (`E[tau]` at `block_size=16`)

| Unseen OCR Domain | Base `MMFlash` `E[tau]` | Tuned `D-PACE` `E[tau]` | Delta | Gate |
| :--- | ---: | ---: | ---: | :--- |
| `tables_html` | `2.1339` | **`8.0410`** | `+5.9071` | `PASS` |
| `handwriting_forms` | `1.9200` | **`5.9200`** | `+4.0000` | `PASS` |
| `en_papers` | `1.5000` | **`5.1778`** | `+3.6778` | `PASS` |
| `de_docs` | `1.4727` | **`3.5727`** | `+2.1000` | `PASS` |
| `math_latex` | `1.0182` | **`2.3091`** | `+1.2909` | `PASS` |
| **Mean (5 Domains)** | **`1.6090`** | **`5.0041`** | **`+3.3952`** | **`PASS_EXPORT_APPROVED`** |

### Launch with vLLM (RTX 3090 / 4090 / A100 / H100)

```bash
vllm serve datalab-to/chandra-ocr-2 \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --attention-backend FLASH_ATTN \
  --speculative-config '{"method": "dflash", "model": "Scientist42/chandra-ocr-2-mmflash-dpace", "num_speculative_tokens": 15}'
```

### Launch with SGLang (RTX 3090 `sm_86` and newer)

```bash
SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1 python3 -m sglang.launch_server \
  --model-path datalab-to/chandra-ocr-2 \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path Scientist42/chandra-ocr-2-mmflash-dpace \
  --speculative-dflash-block-size 16 \
  --dtype bfloat16 \
  --attention-backend flashinfer \
  --mm-attention-backend sdpa \
  --disable-radix-cache \
  --trust-remote-code
```

### Measure End-to-End Gain with `rooflab`

```bash
rooflab bench-api --url http://127.0.0.1:8000/v1 --cache-mode cold --concurrency 1,2,4
rooflab live --web --url http://127.0.0.1:8000
```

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
