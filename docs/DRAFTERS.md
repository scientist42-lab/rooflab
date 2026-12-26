# Lossless Speculative Drafters

This page catalogs verified **100% lossless** speculative decoding drafters trained and audited with `rooflab`. All target model weights stay completely frozen (`0.00%` target drift), and exact rejection sampling guarantees zero total variation distance (`TVD = 0`).

## Live Published Drafters on Hugging Face (`huggingface.co/Scientist42`)

| Drafter Repo | Target Model | Format & Size | Headline Verified Result (`1x RTX 3090`, `VmSwap = 0 kB`) | Best For |
| :--- | :--- | :--- | :--- | :--- |
| [`gemma-4-26B-A4B-it-mtp-dpace-v3-bal65k-Q4_0-GGUF`](https://huggingface.co/Scientist42/gemma-4-26B-A4B-it-mtp-dpace-v3-bal65k-Q4_0-GGUF) | `gemma-4-26B-A4B-it-qat` | `Q4_0` GGUF (`277 MiB`, embedded `65K d2t`) | German OOV `15.23% -> 2.73%` (`+0 MiB` VRAM); `+10.12%` DE greedy (`318.9 -> 351.2 t/s`), flat `503.6 t/s` EN/code (`+4.1%` vs `262K`), flat `3.05-3.28` tok/round to `57.3K` | Drop-in `llama.cpp` multilingual & English/code MTP |
| [`Qwen4-35B-A3B-mtp-full256-opd-Q4_0-GGUF`](https://huggingface.co/Scientist42/Qwen4-35B-A3B-mtp-full256-opd-Q4_0-GGUF) | `Qwen4-35B-A3B` | `Q4_0-outQ8` (`1.3 GiB`) / `Q4_0-outQ6K` (`1.2 GiB`) | `-32%` smaller than `1.9 GiB` stock `Q8_0` (`+384 MiB` free VRAM @ `112K`); draft step `1.41 -> 1.19 ms` (`-15.6%`); `+13.45%` short-ctx (`359.1 t/s`), `+4.76%` raw / `+6.9%` steady @ `64K` (`84.3%` acc) | Drop-in `llama.cpp` 24 GB VRAM & long-context Qwen4 MTP |
| [`chandra-ocr-2-mmflash-dpace-v4`](https://huggingface.co/Scientist42/chandra-ocr-2-mmflash-dpace-v4) | `datalab-to/chandra-ocr-2` | `BF16` (`1.03 GiB`) + `Q4_0` (`299 MiB`) / `Q8_0` (`556 MiB`) | `6.19` tok/round across `5` unseen OCR domains (`8.60` HTML tables, `6.49` LaTeX, `+0.35` DE & handwriting vs v3); `784.75 t/s` 16-page burst | German docs, handwriting, forms & multi-page OCR bursts |
| [`chandra-ocr-2-mmflash-dpace-v3`](https://huggingface.co/Scientist42/chandra-ocr-2-mmflash-dpace-v3) | `datalab-to/chandra-ocr-2` | `BF16` (`1.00 GiB`) | `5.43` -> `5.98` tok/round (`2.40x` over v1); `645.07 t/s` single-page (`-np 1`) & `915.81 t/s` 32-client queue | Single-stream English HTML tables & math OCR (`vLLM` / `SGLang` / `llama.cpp`) |
| [`chandra-ocr-2-mtp-dpace-v3`](https://huggingface.co/Scientist42/chandra-ocr-2-mtp-dpace-v3) | `datalab-to/chandra-ocr-2` | Native `mtp.*` (`241 MiB`, `0 B` extra VRAM) | `K=4` OOD `2.94 -> 3.89` (`+0.95`, `K=5: 4.26`); `55.09 pg/min` / `1,075.6 t/s` live `vLLM` (`C=16`) | Drop-in stock `vLLM` / `SGLang` / `llama.cpp` native MTP (`0 B` extra VRAM) |

*(Note on throughput scope: live RTX 3090 `llama.cpp` `tok/s` rows for the Gemma-4 `bal65k`, Qwen4 `full256`, and Chandra `v4` GGUFs were measured on our CUDA-optimized `llama.cpp` build; the exact same GGUF artifacts run drop-in on stock upstream `llama.cpp` with identical lossless `TVD = 0` acceptance, at lower absolute `tok/s`.)*

---

## 1. Gemma-4-26B-A4B-it Balanced `65K` Multilingual MTP (`llama.cpp`, `277 MiB Q4_0`)

- **Hugging Face Repo:** [`Scientist42/gemma-4-26B-A4B-it-mtp-dpace-v3-bal65k-Q4_0-GGUF`](https://huggingface.co/Scientist42/gemma-4-26B-A4B-it-mtp-dpace-v3-bal65k-Q4_0-GGUF) *(earlier v1 checkpoint preserved at [`Scientist42/gemma-4-26B-A4B-it-mtp-dpace-Q4_0-GGUF`](https://huggingface.co/Scientist42/gemma-4-26B-A4B-it-mtp-dpace-Q4_0-GGUF))*
- **Frozen Target:** `google/gemma-4-26B-A4B-it` / `unsloth/gemma-4-26B-A4B-it-qat-GGUF` (`0.00%` target drift, `TVD = 0`)
- **Why It Matters:** `Gemma-4-26B` has a `262,144`-token vocabulary (`396 MiB` `Q4_0` head per step). Default `65,536`-row auto-slicing in `llama.cpp` (when no `d2t` map is embedded) keeps only ascending low token IDs (`token_id <= 94,298`), causing **`15.23%` out-of-vocabulary (OOV) draft misses on German**. Re-indexing the exact same `65,536 x 2,816` matrix with a balanced multilingual `d2t` table (English, German, code, math, JSON, STEM) cuts German OOV to **`2.73%`** at **`+0 MiB` extra VRAM** and **`0` extra FLOPs**.
- **Files & SHA-256:**
  - `mtp-gemma-4-26B-dpace-v3-d2t-bal65k-Q4_0.gguf` (`277 MiB`): `2e312a518ab21b09d3336223e61805f02474caaabb091588eaf13d8e693b6abf`
  - `g4_26b_dpace_v3_d2t_bal65k_sidecar.gguf` (`37 MiB`): `2bb3303021899926f9fd0d6cdbb686e305efc0167d3f4e1c306bbaf8b47625f2`

### Counterbalanced 6-Pair AB/BA Gate (`1x RTX 3090`, `Q8_0` KV, `VmSwap = 0 kB`, CUDA-Optimized Build)

| Prompt Suite | Sampling Mode | Ascending `65K` | **Balanced `65K`** | Full `262K` | Speedup vs. Ascending `65K` |
| :--- | :--- | ---: | ---: | ---: | :--- |
| German Prose (`DE_PURE`) | Greedy (`temp=0`) | `318.90 tok/s` | **`351.17 tok/s`** | `339.22 tok/s` | **`+10.12%` (`6/6`, `p=0.0312`)** |
| German/English Mixed (`DE_MIX`) | Greedy (`temp=0`) | `344.20 tok/s` | **`364.83 tok/s`** | `352.36 tok/s` | **`+5.99%` (`6/6`, `p=0.0312`)** |
| English & Code (`EN_CODE`) | Greedy (`temp=0`) | `504.08 tok/s` | **`503.61 tok/s`** | `483.79 tok/s` | `-0.09%` (flat; **`+4.10%` vs. `262K`**) |
| German Prose (`DE_PURE`) | Default (`T=1.0, k=64, p=0.95`) | `351.19 tok/s` | **`380.02 tok/s`** | n/a | **`+8.22%` (`6/6`, `p=0.0312`)** |
| German/English Mixed (`DE_MIX`) | Default (`T=1.0, k=64, p=0.95`) | `323.53 tok/s` | **`340.34 tok/s`** | n/a | **`+5.20%` (`6/6`, `p=0.0312`)** |
| English & Code (`EN_CODE`) | Default (`T=1.0, k=64, p=0.95`) | `460.86 tok/s` | **`461.18 tok/s`** | n/a | `+0.08%` (flat) |

- **Long Context (`128 -> 57.3K`, `K=3`, Greedy):** Flat acceptance across the full range (`3.20 / 3.28 / 3.05 / 3.28` tok/round), **`487.17 t/s` (`1.49x`) @ `128`** -> **`380.77 t/s` (`1.37x`) @ `16.4K`** -> **`322.61 t/s` (`1.26x`) @ `32.8K`** -> **`284.83 t/s` (`1.25x`) @ `57.3K`** (exact greedy SHA-256 parity).
- **Honest Limits:** Vocabulary balance targets English, German, code, math, and JSON (CJK/Cyrillic OOV not evaluated); runtimes without draft-only KV windowing should cap `K=3` above `~28K` context because shared KV reads scale with `K`.

```bash
llama-server \
  -m ./gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf \
  -md ./mtp-gemma-4-26B-dpace-v3-d2t-bal65k-Q4_0.gguf \
  --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0 \
  -ngl 99 -ngld 99 -fa on -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 \
  -c 32768 --jinja --port 8080
```

---

## 2. Qwen4-35B-A3B Full-256-Expert On-Policy MTP (`llama.cpp`, `1.3 GiB Q4_0-outQ8`)

- **Hugging Face Repo:** [`Scientist42/Qwen4-35B-A3B-mtp-full256-opd-Q4_0-GGUF`](https://huggingface.co/Scientist42/Qwen4-35B-A3B-mtp-full256-opd-Q4_0-GGUF)
- **Frozen Target:** `Qwen/Qwen4-35B-A3B` / `unsloth/Qwen4-35B-A3B-GGUF` (`0.00%` target drift, `TVD = 0`)
- **Why It Matters:** `Qwen4-35B-A3B` (`UD-IQ4_XS`) consumes `19.06 GiB` VRAM before KV/drafter on a `24 GiB` card, leaving only `217 MiB` free at `112K` context with the `1.9 GiB` stock `Q8_0` MTP drafter. Keeping all `256` draft experts in `Q4_0` with a `Q8_0` (or `Q6_K`) output head after on-policy distillation cuts drafter size by **`32%` (`1.3 GiB`)**, recovers **`+384 MiB` VRAM at `112K`** (`601 MiB` free), cuts draft step time **`1.41 -> 1.19 ms` (`-15.6%`)**, and beats the `1.9 GiB` stock `Q8_0` drafter at both short and `64K` context.
- **Files & SHA-256:**
  - `mtp-Qwen4-35B-A3B-full256-opd-Q4_0-outQ8.gguf` (`1.3 GiB`): `fd294e37c27ac985aef569a595d9f8cc1bb88550fb47507c46ecc0a3cac7f717`
  - `mtp-Qwen4-35B-A3B-full256-opd-Q4_0-outQ6K.gguf` (`1.2 GiB`): `53bc3bce1c8a1591cd1c10703989d721ababb85eb2b25d080fd39c9b7b3de311`

### Verification Results (`1x RTX 3090 24 GB`, `Q8_0` KV, `VmSwap = 0 kB`, CUDA-Optimized Build)

- **Short-Context 6-Pair AB/BA (`8` Domains x `128` Tokens, Full-GPU):** Plain `203.50 tok/s` | Stock `1.9 GiB Q8_0` (`K=3`) `316.53 tok/s` (`1.56x`) | **`1.3 GiB Q4_0-outQ8` (`2`-threshold): `359.10 tok/s` (`1.76x` Plain, `+13.45%` vs. Stock, `1,024/1,024` bit-exact)**. Hybrid `ncmoe=20` fallback: `84.07 tok/s` (`+13.53%` over static `K=3`, `+35.6%` over plain).
- **Long-Context Ladder (`128 -> 112K`, Fixed `K=3`, `--spec-draft-n-ubatch 32`):**
  - `128`: **`334.27 t/s`** (`dft 1.19 ms`, `1.56x` Plain `214.17`) vs. Stock `Q8_0` `336.25 t/s` (`dft 1.41 ms`)
  - `16.4K`: **`337.28 t/s`** (`1.67x` Plain `202.10`, `E[tau]=3.34`, `100%` bit-exact SHA)
  - `32.8K`: **`331.28 t/s`** (`1.69x` Plain `195.61`, `E[tau]=3.26`, flat vs. `128`)
  - `65.5K`: **`207.82` raw / `298.4` steady t/s** (`+4.76%` raw / `+6.9%` steady vs. Stock `Q8_0` `198.37` / `279.1`, identical `E[tau]=3.53` / `84.3%` acceptance)
  - `112K` VRAM fit: **`23,509 MiB` (`601 MiB` free)** vs. Stock `Q8_0` `23,893 MiB` (`217 MiB` free)
- **Honest Limits:** Use fixed `K=3` (`--spec-draft-p-min 0`) up to `64K` to avoid a pre-existing `Qwen4` CUDA-graph hang on variable-`B` multi-round or `>= 64K` plain prefill (identical on Plain and Stock `Q8_0`). Companion `1.2 GiB Q4_0-outQ6K` shares identical expert weights but was not separately swept at `64K`.

```bash
llama-server \
  -m ./Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  -md ./mtp-Qwen4-35B-A3B-full256-opd-Q4_0-outQ8.gguf \
  --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0 --spec-draft-n-ubatch 32 \
  -ngl 99 -ngld 99 -fa on -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 \
  -c 65536 --jinja --port 8080
```

---

## 3. Chandra-OCR-2 MMFlash D-PACE v4 (`BF16` + `299 MiB Q4_0` / `556 MiB Q8_0`) & v3

- **Hugging Face Repo (`v4`, German/Handwriting/Multi-Page Bursts):** [`Scientist42/chandra-ocr-2-mmflash-dpace-v4`](https://huggingface.co/Scientist42/chandra-ocr-2-mmflash-dpace-v4)
- **Companion Repo (`v3`, Single-Stream EN HTML/Math & Verified `vLLM`/`SGLang`):** [`Scientist42/chandra-ocr-2-mmflash-dpace-v3`](https://huggingface.co/Scientist42/chandra-ocr-2-mmflash-dpace-v3) *(v1 baseline preserved at [`Scientist42/chandra-ocr-2-mmflash-dpace`](https://huggingface.co/Scientist42/chandra-ocr-2-mmflash-dpace))*
- **Frozen Teacher:** [`datalab-to/chandra-ocr-2`](https://huggingface.co/datalab-to/chandra-ocr-2) (`BF16`, untouched; `0.00%` target drift, `TVD = 0`)
- **Architecture:** 5-layer parallel multimodal block-diffusion drafter (`58` canonical `DFlashDraftModel` tensors, predicts `15` masked tokens in one single forward pass instead of `15` serial VRAM reads, `0 B` extra VRAM vs. v1/v3). Trained on **`2,400` real public OCR rollouts** (`0` synthetic; `OmniDocBench` and `olmOCR-bench` strictly excluded) with Zero-Init Residual LoRA (`r=32`, `B=0`) statically merged in IEEE FP32.
- **`v4` Files & SHA-256:**
  - `model.safetensors` (`BF16`, `~1.03 GiB`): `d6bc3ab9e965ba70e153b287608b88e491099a309d717772546c73e26f9bcd03`
  - `chandra-ocr-2-mmflash-dpace-v4-Q4_0.gguf` (`299 MiB`): `64b909d90d8cec4b6ad1476e2620820514ea4e8f486ba57c1d16f918fc861095`
  - `chandra-ocr-2-mmflash-dpace-v4-Q8_0.gguf` (`556 MiB`): `07fb90df2c74224e5e8a3f2129fdf1b8541aeb261dedb574d33a62e7bf185cd6`

### Held-Out 5-Domain Unseen OCR Evaluation (`v4` vs. `v3`, `5/5` Domains Improved at `B = 16`)

| Unseen OCR Domain | `v3` (`B = 16`) | **`v4` (`B = 16`)** | `B = 16` Delta | `v3` (`B = 8`) | **`v4` (`B = 8`)** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| German Documents (`de_docs`) | `3.7833` | **`4.1333`** | **`+0.3500`** | `3.9194` | `3.9113` |
| Handwriting & Forms (`handwriting_forms`) | `4.7478` | **`5.0957`** | **`+0.3479`** | `4.4034` | **`4.6429`** |
| HTML Tables (`tables_html`) | `8.4250` | **`8.6000`** | **`+0.1750`** | `6.0403` | **`6.1210`** |
| LaTeX Math (`math_latex`) | `6.3750` | **`6.4875`** | **`+0.1125`** | `4.9441` | **`5.0994`** |
| English Papers (`en_papers`) | `6.5769` | **`6.6442`** | **`+0.0673`** | `5.0865` | **`5.1442`** |
| **Macro Mean (5 Domains)** | `5.9816` | **`6.1921`** | **`+0.2105`** | `4.8787` | **`4.9838` (`+0.1050`)** |

### Live Single RTX 3090 GGUF Tradeoff (`v4` vs. `v3`, True EOS up to `8,192` Tokens/Page, `VmSwap = 0 kB`)

| OCR Workload (`1x RTX 3090 24 GB`, CUDA-Optimized Build) | `v3-Q4_0` | **`v4-Q4_0`** | **`v4-Q8_0`** | Takeaway |
| :--- | ---: | ---: | ---: | :--- |
| Single-page (`-np 1`), `5` pages up to `8K` (`5/5` bit-exact SHA) | **`645.07 tok/s`** | `626.28 tok/s` (`-2.9%`) | `631.50 tok/s` (`-2.1%`) | Choose **`v3`** for clean single-stream EN HTML/math |
| `16`-page concurrent burst (`-np 16`, total batch `96`) | `769.21 tok/s` (`39.49%` acc) | **`784.75 tok/s`** (`39.20%` acc) | **`777.50 tok/s`** (**`39.92%` acc**) | Choose **`v4`** for multi-page bursts & DE/handwriting |
| `32`-client continuous queue (`-np 16 -c 196608 --kv-unified`) | **`915.81 tok/s`** (`16.47 pg/min`) | `861.04 tok/s` (`16.50 pg/min`) | n/a | `0` KV purges; page rate tied (`16.50` vs. `16.47 pg/min`) |

- **Honest Limits (`v4`):** `model.safetensors` ships in canonical HF format for `vLLM`/`SGLang`, but live `vLLM`/`SGLang` throughput was not separately measured on `v4`; vision-conditioned `llama.cpp` DFlash requires 1D M-RoPE multimodal hidden-state injection; single pages above `16K` tokens benefit from draft-only KV windowing.

### Launch with `llama-server` (`v4` GGUF)

```bash
llama-server \
  -m ./chandra-ocr-2-Q8_0.gguf \
  --mmproj ./mmproj-chandra-ocr-2-f16.gguf \
  -md ./chandra-ocr-2-mmflash-dpace-v4-Q4_0.gguf \
  --spec-type draft-dflash --spec-draft-n-max 15 \
  -ngl 99 -ngld 99 -fa on -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 \
  -c 32768 --jinja --port 8080
```

### Launch with `vLLM` / `SGLang` (`v3` Verified BF16, `v4` Drop-In Compatible)

```bash
vllm serve datalab-to/chandra-ocr-2 \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --attention-backend FLASH_ATTN \
  --speculative-config '{"method": "dflash", "model": "Scientist42/chandra-ocr-2-mmflash-dpace-v3", "num_speculative_tokens": 15}'
```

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

*(Earlier `v3` `model.safetensors` `sha256: cf38db2bed6653aee1562019bc34196707f98e297dff9350e29c48a01302eafc`, `1,074,860,792` bytes, `2.40x` on-policy OOD gain over `v1` `2.2639 -> 5.4250`; `v1` `sha256: 7397f7f8f497912e9ea8aaefbd99958097e853ad51c1c72f49aeb9a079440953`.)*

---

## 4. Chandra-OCR-2 Drop-In Native-MTP D-PACE v3 (`vLLM`, `SGLang`, `llama.cpp`, `0 B` Extra VRAM)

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

## 5. Earlier Gemma-4-26B-A4B-it MTP D-PACE v1 Baseline (`llama.cpp`, `241 MiB Q4_0`)

*(Superseded for most workloads by Section 1 [`gemma-4-26B-A4B-it-mtp-dpace-v3-bal65k-Q4_0-GGUF`](https://huggingface.co/Scientist42/gemma-4-26B-A4B-it-mtp-dpace-v3-bal65k-Q4_0-GGUF); preserved for historical reproducibility.)*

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

## 6. Discrete-GPU Speculative Policy, `DFlash v4`, Broad-Science MTPs & Patch 19A

Empirical discrete-GPU sweeps on RTX 4090 (`sm_89`, [data/rtx4090_spec_sweep_winners.json](../data/rtx4090_spec_sweep_winners.json)) and RTX 3090 (`sm_86`, [data/wave5_13_live_sanity.json](../data/wave5_13_live_sanity.json)) established four production speculative-decoding rules codified in [ADR-006](decisions/ADR-006-lossless-speculative-decoding-and-dynk-policy.md):

### 6.1 `ORION_SPEC_CONF_DYNK=0` Default (Patch 13, `FALS-SPEC-CONF-DYNK-FULLGPU`)
- Disabling confidence-gated dynamic K (`conf_dynk = false` by default in Patch 13 `wave5_13_spec_zero_d2h_dflash_tree.patch`; opt-in MoE-only + `{0,2,4,6}` K-bucketing) outperformed `ORION_SPEC_CONF_DYNK=1` across **`3/3` Full-GPU Dense/MoE models** (`+11.1%` Gemma-4-26B MTP, `+5.2%..+10.9%` DFlash v3/v4, **`+75.5%` official `Qwen/Qwen3.8-27B`**, **`+53.9%` `empero-ai/Qwen3.8-35B-A3B-Distill`**).
- **Root Cause:** `conf_dynk=ON` forces full-vocab `top_k_softmax(8)` + uncoalesced D2H copy + 11-shape CUDA Graph thrashing instead of the 4-byte GPU argmax fast path (`-bs 1`).
- **Live RTX 3090 Proof (Patch 13):** Official `Qwen/Qwen3.8-27B` Stock-MTP default jumped to **`109.0 t/s` (`2.36x` vs Plain `46.2`, `3/3` greedy exact, `VmSwap = 0`)**. On RTX 4090, `mtp_w5_k6_nodynk` leads `Gemma-4-26B` (`428.76` cold / `653.54` hot / `519.98` `T=0.6`, `739.59` warm SAM).

### 6.2 `Gemma-4-26B` Broad-Science `DFlash v4` (`10/10` OOD) + `Tree8/12` BFS Fix + `Q4_0` (`-192 MiB`)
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

### 6.3 Broad-Science MTP Promotions & Offline LoRA Merge Rule (`FALS-RUNTIME-LORA-DRAFT`)
- **`empero-ai/Qwen3.8-35B-A3B-Distill` (community post-trained distill on `Qwen/Qwen3.6-35B-A3B`, NOT official Alibaba Qwen) Broad-Science `1L-MTP` (`r=32`, [data/qwen38_35b_science_report.json](../data/qwen38_35b_science_report.json)):** `10/10` OOD PASS at `K=4` (`3.0818`) & `K=6` (`3.2633`), **`K=8 = 3.3005`** (`+0.0645`, `merge_max_abs_diff = 9.537e-6`).
- **Official `Qwen/Qwen3.8-27B` Native `1L-MTP v3` (`r=32`, [data/qwen38_mtp_v3_report.json](../data/qwen38_mtp_v3_report.json)):** `beats_v2_gate_passed = true` (`2,389` prompts), **`K=8 = 3.2717`** (`+0.1289` vs Stock / `+0.1515` vs v2).
- **Mandatory Offline Merge:** On RTX 4090, both LoRAs raised real acceptance (`+4.0pp..+5.0pp`) yet runtime `--lora-draft` paid a `-6..-21 t/s` dispatch/matmul tax versus stock until merged offline (`llama-export-lora`, `0.000 ms` runtime tax; codified in `FALS-RUNTIME-LORA-DRAFT`).

### 6.4 Honest `stock_retained` Negative Proofs (`3/3`)
| Candidate Drafter | Report | Primary Metric vs. Stock | Verdict |
| :--- | :--- | :--- | :--- |
| **`LFM2.5-24B-A2B` Broad-Science `DSpark` (`r=32`)** | [lfm25_dspark_report.json](../data/lfm25_dspark_report.json) | `K=9: 4.6471` vs Stock LiquidAI **`4.7267`** (`-0.0796`, `1/10` OOD domains up, `0.00000` HF->GGUF parity) | **`stock_retained`** (`FALS-LFM25-DSPARK-LORA`) |
| **`Gemma-4-31B` `4L` Assistant v3** | [g4_31b_drafter_v3_summary.json](../data/g4_31b_drafter_v3_summary.json) | `K=12: 5.0114` vs Stock **`5.2548`** (`-0.2434`) | **`stock_retained`** |
| **`Inkling-2-Mini` Broad-Science `DSpark v1`** | [inkling_dspark_v1_report.json](../data/inkling_dspark_v1_report.json) | `tau = 4.765` vs Stock Unsloth **`4.970`** (`-0.205`, `8/10` domains regressed) | **`stock_retained`** |

### 6.5 Patch 19A: 1-Launch GPU-Resident MTP Loop + Hybrid `SAM+Tree8/12` (Honest Negative Proof -- Reverted, [data/wave5_19a_live_sanity.json](../data/wave5_19a_live_sanity.json))
Despite passing CPU shadow unit tests (`test-spec-v2-tree` `8/8`, `test-spec-k-controller` PASS), live RTX 3090 verification caught a genuine `step >= 1` draft acceptance drop inside the unrolled in-graph MTP loop across both architectures:
- **Official `Qwen/Qwen3.8-27B` Stock-MTP `K=6` (`Q8_0` KV, AB/BA):** `OFF 119.73 t/s` (`mean acc len 4.70`, `pos=[0.932, 0.773, 0.659, 0.523, 0.455, 0.364]`, `11.97 ms/round`) vs `ON 56.58 t/s` (`mean acc len 2.17`, `pos=[0.932, 0.200, 0.042]`, `10.85 ms/round` `-9.4%` raw draft time, `VmSwap = 0`, `0` NaNs).
- **`Gemma-4-26B` MTP `K=6` (shared read-only KV):** `OFF 256.06 t/s` (`mean acc len 2.48`) vs `ON 229.77 t/s` (`mean acc len 1.72`), isolating root cause to shared `step >= 1` in-graph argmax/state handoff or live server batch interaction; Hybrid `SAM+Tree12` single-shot warm check also dipped `267.97 -> 238.37 t/s`.
- **Disposition:** Cleanly reverted via `git apply -R` (byte-identical restoration verified) with zero regressions so the verified `rooflab v0.5.0` kernel stack (`13..18`, `19b`, `20`) lands cleanly.

## License & Attribution

- Upstream target model [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) and Gemma 4 drafter derivatives are governed by Google's Gemma 4 release terms (`https://ai.google.dev/gemma/docs/gemma_4_license`, Apache 2.0) and applicable Gemma terms (`https://ai.google.dev/gemma/terms`).
- Upstream target model [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) and Qwen4 drafter derivatives are licensed under **Apache 2.0**.
- Upstream teacher [`datalab-to/chandra-ocr-2`](https://huggingface.co/datalab-to/chandra-ocr-2) is governed by Datalab's **AI Pubs Open RAIL-M (Modified)** license.
- Warm-start drafter [`FSCCS/Qwen3.5-4B-MMFlash`](https://huggingface.co/FSCCS/Qwen3.5-4B-MMFlash) is licensed under **Apache 2.0**.
- See [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) and verify compliance with all upstream license and model-use terms before redistribution or commercial deployment.
