# Lossless Speculative Drafter & 9-Pillar BF16 imatrix Training Kits

Reproducible training, calibration, and statistical gating scripts extracted from **rooflab** (`orion-opt-lab`) Wave 5. All scripts run offline CPU self-tests (`--self-test`) with zero GPU or network access, enforce `RLIMIT_CORE=0` and `allow_nan=False` strict JSON, and gate every export on held-out out-of-distribution (OOD) acceptance length (`E[tau]`) or held-out KL-Divergence (`KLD`).

For already-trained weights and ready-to-run `vLLM` / `SGLang` / `llama-server` deployment commands, see **[docs/DRAFTERS.md](../../docs/DRAFTERS.md)** and **[kits/chandra2_rtx3090/](../chandra2_rtx3090/)**.

---

## Contents

| Script | Purpose | Key Reproduced Artifact / Output |
| :--- | :--- | :--- |
| **[train_chandra2_mmflash_dpace_a100.py](train_chandra2_mmflash_dpace_a100.py)** | Multimodal Block-Diffusion (`DFlash`) drafter v1 training with Visual-Grounding Forward-KL + AngelSpec D-PACE (`rho=0.5`) | [`Scientist42/chandra-ocr-2-mmflash-dpace`](https://huggingface.co/Scientist42/chandra-ocr-2-mmflash-dpace) (`5`-domain mean `E[tau]`: `1.6090 -> 5.0041`) |
| **[train_chandra2_mmflash_v2.py](train_chandra2_mmflash_v2.py)** | MMFlash v2 dual-block (`B in {8, 16}`) drafter warm-started from `Scientist42/chandra-ocr-2-mmflash-dpace` with MMFlash (Nov 2026) Visual-Dependence KL weighting (`KL(p_vis \|\| p_blind)`), frozen v1 KL-anchor (`lambda=0.15`), AngelSpec D-PACE, and 10x 4-dataset public streaming mix | Merged BF16 `chandra2-mmflash-v2` + `vLLM`/`SGLang` RTX 3090 (`BF16`) & RTX 4090/H100 (`--quantization fp8`) scripts (dual `B=8`/`B=16` OOD gate) |
| **[train_chandra2_mmflash_v3.py](train_chandra2_mmflash_v3.py)** | MMFlash v3b Zero-Init Residual LoRA (`r=32, B=0`, 36 linear projections) warm-started from `Scientist42/chandra-ocr-2-mmflash-dpace` (`58` canonical tensors) with left-padded batched on-policy Chandra-2 extraction (`extract_bs=8`, OOM halving `8->4->2->1`), 100% real public OCR mix, Visual-Dependence KL weighting, Step-0 v1 KL-anchor (`0.05`) + Frobenius LoRA anchor (`1e-5`), and 75/25 `B=16/B=8` schedule | [`Scientist42/chandra-ocr-2-mmflash-dpace-v3`](https://huggingface.co/Scientist42/chandra-ocr-2-mmflash-dpace-v3) (`5/5` unseen on-policy domains: `B=16` `2.2639 -> 5.4250` `2.40x`, `B=8` `2.1513 -> 4.5026` `2.09x`) |
| **[train_chandra2_mmflash_v4.py](train_chandra2_mmflash_v4.py)** | MMFlash v4 2-stage anti-forgetting trainer warm-started from `Scientist42/chandra-ocr-2-mmflash-dpace-v3` (`2,400` real OCR mix, batched `256`-tok on-policy extraction, Stage-1 LoRA `r=64` IEEE FP32 merge -> Stage-2 full-weight cosine `1.2e-5` + frozen v3 KL-anchor `0.08` + EMA `0.995`) | Clean 58-tensor BF16 `chandra2-mmflash-v4` + RTX 3090 (`BF16`) & RTX 4090/H100 (`--quantization fp8`) scripts (dual-block gate `delta_b16 >= +0.20`, `drop_b16 <= 0.02`, `drop_b8 <= 0.03`) |
| **[train_chandra2_mtp_dpace_v2.py](train_chandra2_mtp_dpace_v2.py)** | Drop-in stock Qwen3.5 MTP v2 upgrade (`15` canonical `mtp.*` tensors, `0 B` extra VRAM) with Zero-Init Residual LoRA (`r=16`, `B=0`), MMFlash Visual-Dependence KL weighting, EAGLE-3 step weights (`85%` on `K=2..5`), hidden-state feature alignment, and Step-0 KL anchor | Drop-in merged `model-mtp-dpace-v2.safetensors` (`5/5` unseen OCR domains WIN: `2.8984 -> 2.9949`, `+0.0965`) + `vLLM`/`SGLang`/`llama.cpp --mtp` scripts |
| **[train_chandra2_mtp_dpace_v3.py](train_chandra2_mtp_dpace_v3.py)** | Drop-in stock Qwen3.5 MTP v3 (`15` canonical `mtp.*` tensors, `0 B` extra VRAM) scaling to `1,200` real OCR docs + batched `224`-tok on-policy extraction (`1,000` shards), Zero-Init LoRA `r=32`, `lr=1.5e-4`, `grad_accum=2`, `6` epochs, EAGLE-3 `K=1..5`, Visual-Dependence KL, and Step-0 KL anchor (`0.05`) | Drop-in merged `model-mtp-dpace-v3.safetensors` (`repack_chandra2_mtp_v3.py` + `vLLM`/`SGLang`/`llama.cpp --mtp`, gated on `K=4` `delta >= +0.15`, `drop <= 0.015`) |
| **[train_gemma4_qat_mtp_dpace_a100.py](train_gemma4_qat_mtp_dpace_a100.py)** | QAT-only Gemma-4 Multi-Token Prediction (MTP) LoRA distillation with on-policy GKD + D-PACE (`rho=0.5`), SHA-256 provenance guard, and offline `--apply-lora-npz` GGUF merger | [`Scientist42/gemma-4-26B-A4B-it-mtp-dpace-Q4_0-GGUF`](https://huggingface.co/Scientist42/gemma-4-26B-A4B-it-mtp-dpace-Q4_0-GGUF) (`5`-domain mean `E[tau]`: `2.5191 -> 2.8455`) |
| **[job_w5_universal_bf16_imatrix.py](job_w5_universal_bf16_imatrix.py)** | Universal BF16/F16 (or `Q8_0 > 85 GiB`) 9-pillar importance matrix builder & two-stage reference-logit `llama-perplexity --kl-divergence` `SHIP_PASS` gate | Portable `< 40 MiB` `.imatrix.gguf` + `imatrix_kld_report.json` + `corpus_manifest.json` |

All eight scripts auto-detect Colab (`/content`) vs. local Linux/workstation (`./`), and respect `ORION_WORK_ROOT` to override the root working directory.

---

## 0. Fast Offline Verification (CPU-Only, 0 GPU)

Run the built-in self-tests before spending any GPU compute:

```bash
python3 -W error kits/training/train_chandra2_mmflash_dpace_a100.py --self-test
python3 -W error kits/training/train_chandra2_mmflash_v2.py --self-test
python3 -W error kits/training/train_chandra2_mmflash_v3.py --self-test
python3 -W error kits/training/train_chandra2_mmflash_v4.py --self-test
python3 -W error kits/training/train_chandra2_mtp_dpace_v2.py --self-test
python3 -W error kits/training/train_chandra2_mtp_dpace_v3.py --self-test
python3 -W error kits/training/train_gemma4_qat_mtp_dpace_a100.py --self-test
python3 -W error kits/training/job_w5_universal_bf16_imatrix.py --self-test
```

Expected checks: `7/7`, `10/10`, `10/10`, `10/10`, `10/10`, `10/10`, `8/8`, and `10/10` PASS respectively (`np` required; PyTorch tensor parity checks activate automatically when `torch` is installed).

---

## 1. `train_chandra2_mmflash_dpace_a100.py` (Chandra-OCR-2 MMFlash D-PACE)

Distills a vision-free block-diffusion drafter warm-started from `FSCCS/Qwen3.5-4B-MMFlash` (`DFlashDraftModel`, `block_size=16`, `target_layer_ids=[1, 8, 15, 22, 29]`, ~537M params) against a 100% frozen `datalab-to/chandra-ocr-2` BF16 teacher (`0.00%` target drift), weighting tokens by visual-grounding KL (`p_img` vs. `p_noimg`) combined with D-PACE prefix weights (`rho=0.5`) over tiled `V=248,320` logsumexp.

Exports drop-in Hugging Face Safetensors plus `sglang_launch_rtx3090.sh` / `vllm_launch_rtx3090.sh` ONLY when all 5 unseen OOD OCR domains (`de_docs`, `math_latex`, `tables_html`, `handwriting_forms`, `en_papers`) pass `PASS_EXPORT_APPROVED`.

### GPU Profiles & Commands

`probe_gpu_profile` automatically adapts batch size, gradient accumulation, gradient checkpointing, and vocab tile size to your GPU VRAM:

- **Colab A100-80GB / 40GB:** `batch_size=4, grad_accum=4` (`80 GB`) or `batch_size=2, grad_accum=8` (`40 GB`), `vocab_chunk=8192`.
- **Colab L4-24GB or Local RTX 3090 (24 GiB `sm_86`):** `grad_ckpt=True, batch_size=1, grad_accum=16, vocab_chunk=4096`. Ensure BF16/Flash deps fit cleanly in 24 GiB; reduce `--max-seq-len` or `--max-image-pixels` if sharing VRAM with a display server.

```bash
# Dependencies
pip install -U torch transformers huggingface_hub safetensors datasets pillow

# Local RTX 3090 or Colab A100/L4 run (set HF_TOKEN if pulling gated assets)
python3 kits/training/train_chandra2_mmflash_dpace_a100.py \
  --out-dir ./out_chandra2_mmflash \
  --out-tar ./out_w5_chandra2_mmflash.tar.gz \
  --epochs 3 \
  --max-seq-len 2048 \
  --max-image-pixels 262144
```

Key environment/CLI knobs: `--teacher-repo` / `ORION_CHANDRA2_TEACHER`, `--mmflash-repo` / `ORION_CHANDRA2_MMFLASH`, `--n-per-domain` (`40`), `--blocks-per-doc` (`6`), `--dpace-rho` (`0.5`), `--vis-beta` (`1.5`), `--max-wall-min` (`45.0`), `--cu-cap` (`25.0`).

---

## 1b. `train_chandra2_mmflash_v2.py` (Chandra-OCR-2 MMFlash v2 Dual-Block Drafter)

Warm-starts directly from [`Scientist42/chandra-ocr-2-mmflash-dpace`](https://huggingface.co/Scientist42/chandra-ocr-2-mmflash-dpace) (`E[tau]=5.00`, fallback `FSCCS/Qwen3.5-4B-MMFlash`), adding real MMFlash (Nov 2026) Visual-Dependence Token Weighting (`KL(p_vis || p_blind)`, mean-1.0 normalized per shard), dual block-size alternating training (`B in {8, 16}` so one checkpoint excels at both interactive `C=1` latency and high-concurrency `C=4..8` PDF batch throughput), frozen v1 KL-anchor (`lambda_v1_anchor=0.15`), O(1)-activation custom autograd tiled KL, and the 10x 4-dataset public streaming mix (`1200` shards on A100/G4, `600` on L4, cosine `lr=1.5e-5`, ~350-450 opt steps).

Exports merged `BF16` `chandra2-mmflash-v2` + `vLLM`/`SGLang` RTX 3090 (`BF16`) and RTX 4090/H100 (`--quantization fp8`) launch scripts ONLY when the strict dual-block 5-domain OOD gate passes (`E[tau]@B16 > 5.00`, `mean_delta@B16 >= +0.20`, `max_domain_drop <= 0.05` across BOTH `B=16` and `B=8`, `mean_delta@B8 >= 0.0`).

```bash
# Colab A100/G4 (auto 1200 shards, ~2.5-4.5 CU) or L4 (auto 600 shards)
python3 kits/training/train_chandra2_mmflash_v2.py \
  --out-dir ./out_chandra2_mmflash_v2 \
  --out-tar ./out_w5_chandra2_mmflash_v2.tar.gz \
  --epochs 3
```

Key environment/CLI knobs: `--mmflash-sources`, `--train-block-sizes` (`8,16`), `--lr` (`1.5e-5`), `--visual-dep-beta` (`2.0`), `--visual-dep-cap` (`4.0`), `--lambda-v1-anchor` (`0.15`), `--dpace-rho` (`0.5`), `--n-train-shards` (`0` = auto `1200` A100/G4, `600` L4), `--eval-omnidocbench` (strictly eval-only).

---

## 1c. `train_chandra2_mmflash_v3.py` (Chandra-OCR-2 MMFlash v3b Batched On-Policy Zero-Init LoRA)

Combines the proven Zero-Init Residual LoRA (`r=32`, `alpha=32`, `B=0` init) + IEEE FP32 merge recipe from Session E2 v2 with left-padded batched on-policy teacher generation (`--extract-batch-size 8` on A100/G4, `4` on L4, OOM auto-halving `8->4->2->1`, `--on-policy-tokens 160`) over 100% fast-streaming real public OCR datasets (`25%` `fhswf/german_handwriting` / `IAM-line`, `30%` `cord-v2` + `DocumentVQA` + `synthdog-en`, `25%` `HuggingFaceM4/the_cauldron` OCR configs + `pubtabnet_html`, `20%` `LaTeX-OCR-dataset` / `latex-formulas`). Warm-starts from [`Scientist42/chandra-ocr-2-mmflash-dpace`](https://huggingface.co/Scientist42/chandra-ocr-2-mmflash-dpace) (`58` canonical tensors), trains with MMFlash Visual-Dependence KL weighting (`beta=2.0`, `cap=4.0`, mean=1.0), AngelSpec D-PACE (`rho=0.5`), Step-0 v1 KL-anchor (`0.05`, `0 B` extra VRAM via `use_lora=False`), Frobenius L2 LoRA anchor (`1e-5`), and a `75%` `B=16` + `25%` `B=8` block schedule (`6` epochs, `grad_accum=2`, cosine `lr=2e-4`).

Exports merged `58`-tensor `BF16` `chandra2-mmflash-v3` (verified `< 1e-4` in exact IEEE FP32 with `allow_tf32=False`) ONLY when the relative on-policy 5-domain OOD gate passes (`mean_delta_b16 >= +0.25`, `max_domain_drop_b16 <= 0.02`, and `max_domain_drop_b8 <= 0.03`).

```bash
# Colab A100/G4 (auto extract_bs=8, up to 800 on-policy shards) or L4 (auto extract_bs=4)
python3 kits/training/train_chandra2_mmflash_v3.py \
  --out-dir ./out_chandra2_mmflash_v3 \
  --out-tar ./out_w5_chandra2_mmflash_v3.tar.gz \
  --epochs 6
```

Key environment/CLI knobs: `--extract-batch-size` (`0` = auto `8` A100/G4, `4` L4), `--max-extract-shards` (`800`), `--on-policy-tokens` (`160`), `--lora-rank` (`32`), `--lora-alpha` (`32`), `--lr` (`2e-4`), `--grad-accum` (`2`), `--epochs` (`6`), `--block-size-schedule` (`16,16,16,8`), `--visual-dep-beta` (`2.0`), `--visual-dep-cap` (`4.0`), `--lambda-v1-anchor` (`0.05`), `--lambda-anchor` (`1e-5`).

---

## 1d. `train_chandra2_mtp_dpace_v2.py` (Chandra-OCR-2 Drop-In Stock-MTP Upgrade)

Upgrades the native 15-tensor `mtp.*` head of `datalab-to/chandra-ocr-2` (`0 B` extra serving VRAM, 100% drop-in compatible with `vLLM --speculative-config method=mtp`, `SGLang`, and `llama.cpp convert_hf_to_gguf.py --mtp`) using Zero-Init Residual LoRA (`r=16`, `alpha=16`, `B=0` init -> exact step-0 stock identity), MMFlash (Nov 2026) Visual-Dependence Token Weighting (`KL(p_vis || p_blind)`, `--visual-dep-beta 2.0`, `--visual-dep-cap 4.0`, mean-1.0 normalized per shard), conservative cosine LR (`3e-5`, 10% warmup), fast Frobenius L2 + Step-0 KL stock anchors, EAGLE-3 step weights (`[0.15, 0.25, 0.25, 0.20, 0.15]`, `85%` on `K=2..5`), visually-weighted hidden-state feature alignment (`SmoothL1 + 0.5 * (1 - cos)`), and an on-policy 4-dataset public streaming mix (`45%` `olmOCR-mix`, `25%` `fhswf/german_handwriting`, `15%` `cord-v2` + `DocumentVQA`, `15%` LaTeX OCR; strictly excluding `OmniDocBench` / `olmOCR-bench` from training).

```bash
# Colab L4 (auto 600 shards, ~1.0-1.5 CU), A100 (auto 1200 shards), or RTX 3090
python3 kits/training/train_chandra2_mtp_dpace_v2.py \
  --out-dir ./out_chandra2_mtp_v2 \
  --out-tar ./out_w5_chandra2_mtp_v2.tar.gz \
  --on-policy-tokens 192 \
  --epochs 5
```

Key environment/CLI knobs: `--lora-rank` (`16`), `--lora-alpha` (`16`), `--lr` (`3e-5`), `--visual-dep-beta` (`2.0`), `--visual-dep-cap` (`4.0`), `--step-weights` (`0.15,0.25,0.25,0.20,0.15`), `--lambda-feat` (`0.5`), `--lambda-k0-anchor` (`0.25`), `--lambda-anchor` (`1e-4`), `--p-ss-start` (`0.30`), `--p-ss-end` (`0.80`), `--n-train-shards` (`0` = auto `600` L4 / `1200` A100), `--eval-omnidocbench` (strictly eval-only).

---

## 2. `train_gemma4_qat_mtp_dpace_a100.py` (Gemma-4 QAT-MTP GKD + D-PACE)

Trains a lightweight FP32 LoRA adapter (`r=16, alpha=32` by default) on Quantization-Aware-Trained (QAT) `Q4_0` Gemma-4 MTP checkpoints (`gemma4-26b` or `gemma4-e2b`), enforcing strict mmap F32 norm/bias provenance (`check_drafter_provenance`, `cos >= 0.995`, `rel_l2 <= 0.05`) so QAT `Q4_0` and non-QAT `Q8_0`/`BF16` weights are never mixed, and preserving frozen `token_embd.weight` bytes verbatim.

After Stage-1 training and hard unseen-domain autoregressive rollout gating (`de_prose`, `code_refactor`, `json_agent`, plus `stem_science` & `long_ctx_rag` when `>= 10` shards are present), the script exports a compact SHA-256-bound `.npz` LoRA delta (`< 40 MiB`) and provides an offline CPU merger (`--apply-lora-npz`) to write a zero-overhead `Q4_0` GGUF v3 for `llama.cpp`.

### Hardware Requirements & Commands

- **Colab A100-80GB / H100:** Loads `unsloth/gemma-4-26B-A4B-it` teacher directly in BF16 (`bf16_vram_min_mib = 70000`), `batch_size=8, grad_accum=2, logit_chunk=512`.
- **Colab A100-40GB:** Auto-enables 4-bit NF4 `bitsandbytes` teacher loading for `gemma4-26b`, `batch_size=4, grad_accum=4, logit_chunk=256`.
- **Colab L4-24GB or Local RTX 3090 (24 GiB `sm_86`):** Auto-enables 4-bit NF4 `bitsandbytes` teacher loading for `gemma4-26b` (BF16 for `gemma4-e2b`), `batch_size=2, grad_accum=8, logit_chunk=128`. Install `bitsandbytes` when running `gemma4-26b` under `70 GB` VRAM.

```bash
# Dependencies (include bitsandbytes on 24-40 GB GPUs for gemma4-26b)
pip install -U torch transformers huggingface_hub safetensors datasets bitsandbytes

# Step 1: Train QAT-MTP LoRA delta on Colab L4/A100 or RTX 3090
ORION_WORK_ROOT=./w5_gemma4_mtp \
ORION_W5_MTP_TARGET=gemma4-26b \
ORION_W5_MTP_EXTRA_SEQS=4000 \
  python3 kits/training/train_gemma4_qat_mtp_dpace_a100.py

# Step 2: Merge verified F32 LoRA .npz into base QAT GGUF on CPU (zero GPU required)
python3 kits/training/train_gemma4_qat_mtp_dpace_a100.py --apply-lora-npz \
  --base-gguf ./w5_gemma4_mtp/w5_qat_mtp_models/mtp-gemma-4-26B-A4B-it.gguf \
  --lora-npz ./w5_gemma4_mtp/w5_qat_mtp_out/gemma4-26b/mtp-gemma-4-26B-A4B-it-qat-dpace.lora.npz \
  --out-gguf ./mtp-gemma-4-26B-A4B-it-w5-dpace-Q4_0.gguf
```

Key environment knobs: `ORION_W5_MTP_TARGET` (`gemma4-26b` | `gemma4-e2b`), `ORION_W5_MTP_BASE_GGUF`, `ORION_W5_MTP_TEACHER_HF`, `ORION_W5_MTP_EXTRA_SEQS` (`4000`), `ORION_W5_MTP_GKD_FRAC` (`0.20`), `ORION_W5_MTP_RANK` (`16`), `ORION_W5_MTP_DPACE_RHO` (`0.5`), `ORION_OUT_TAR`.

> **Scientific Honesty Note:** `gemma4-26b` (`W5_A_GEMMA4_26B_DPACE`) shipped as [`Scientist42/gemma-4-26B-A4B-it-mtp-dpace-Q4_0-GGUF`](https://huggingface.co/Scientist42/gemma-4-26B-A4B-it-mtp-dpace-Q4_0-GGUF). The `gemma4-e2b` candidate (`W5_F_GEMMA4_E2B_DPACE`, ledger `#85`) passed offline Colab OOD gates but was **DISPROVEN** on live bare-metal ThinkPad P52 end-to-end A/B (`-3.67%` vs. stock `Q4_0` MTP), so its weights are intentionally not distributed.

---

## 3. `job_w5_universal_bf16_imatrix.py` (9-Pillar BF16 imatrix & KLD Gate)

Computes hardware-independent GGUF v3 importance matrices (`.imatrix.gguf`) across the locked 9-pillar 100% calibration mix (`cs_code 17%`, `de_prose 14%`, `de_legal_fin 8%`, `physics_math 12%`, `biology_life 11%`, `chem_eng 10%`, `long_ctx_rag 9%`, `json_agent 10%`, `en_science 9%`), enforces zero 8-word shingle overlap against all benchmark eval prompts, and verifies that the resulting quant beats baseline on `llama-perplexity --kl-divergence` before packaging `< 40 MiB` `.tar.gz` artifacts.

Supported `ORION_IMATRIX_MODEL` presets: `lfm3` (`~3.4 GiB` BF16), `gemma4-e2b` (`~9.2 GiB` BF16), `gemma4-26b` (`~52.0 GiB` BF16), `inkling2` (`~62.0 GiB` BF16, `requires_orion_patches=True`), and `qwen36-35b` (`~70.0 GiB` BF16).

### Hardware Precision Selection & Commands

`select_reference_precision` automatically uses `BF16` when `est_bf16_gib <= 85.0` and `vram_gib >= est_bf16_gib + 4.0`, and automatically falls back to `Q8_0` when GPU VRAM is smaller (or override with `ORION_IMATRIX_REF_PATH`):

- **24 GiB GPU (Colab L4 or Local RTX 3090):** Direct `BF16` for `lfm3` and `gemma4-e2b`; automatic `Q8_0` fallback (or CPU/hybrid offload via `llama.cpp` if providing a local GGUF) for `26B-35B` models.
- **80 GB Colab A100 / H100 or 96 GB Blackwell:** Direct `BF16` across all 5 presets (`lfm3`, `gemma4-e2b`, `gemma4-26b`, `inkling2`, `qwen36-35b`).

```bash
# Built-in native CUDA binary discovery/build from llama.cpp @ e300919 (+ optional ORION_PATCH_TAR)
ORION_WORK_ROOT=./w5_imatrix \
ORION_IMATRIX_MODEL=gemma4-e2b \
ORION_IMATRIX_QUANTS=Q4_K_M,Q4_0 \
ORION_IMATRIX_CALIB_CHUNKS=120 \
ORION_IMATRIX_KLD_CHUNKS=12 \
ORION_OUT_TAR=./out_w5_imatrix_gemma4-e2b.tar.gz \
  python3 kits/training/job_w5_universal_bf16_imatrix.py
```

Key environment knobs: `ORION_IMATRIX_MODEL`, `ORION_IMATRIX_QUANTS`, `ORION_IMATRIX_CALIB_CHUNKS`, `ORION_IMATRIX_KLD_CHUNKS`, `ORION_IMATRIX_CTX` (`512`), `ORION_IMATRIX_REF_PATH`, `ORION_IMATRIX_BASELINE_IMATRIX`, `ORION_BIN_CACHE_TAR`, `ORION_PATCH_TAR`, `ORION_OUT_TAR`, `HF_TOKEN`.

---

## Upstream Licenses & Attribution

Code in this directory is part of `rooflab` (MIT License, see [LICENSE](../../LICENSE)), whereas upstream teacher models, warm-start drafters, and public datasets referenced by these scripts remain governed by their own upstream licenses:

- **Chandra-OCR-2 (`datalab-to/chandra-ocr-2`):** Datalab's **AI Pubs Open RAIL-M (Modified)** license (see [docs/DRAFTERS.md](../../docs/DRAFTERS.md#license--attribution)).
- **Qwen3.5-4B-MMFlash (`FSCCS/Qwen3.5-4B-MMFlash`):** **Apache 2.0**.
- **Gemma-4 (`google/gemma-4-E2B-it`, `google/gemma-4-26B-A4B-it` & derived Unsloth/ggml-org checkpoints), Qwen3.6 (`Qwen/Qwen3.6-35B-A3B`), LiquidAI (`LiquidAI/LFM3-1.7B`), Inkling-2 (`unsloth/Inkling-2-Mini`), and Hugging Face calibration datasets (`cord-v2`, `LaTeX_OCR`, `DocumentVQA`, `Magicoder-Evol-Instruct-110K`, `CodeFeedback-Filtered-Instruction`, `alpaca-gpt4-deutsch`, `oasst_de`, `germanrag`, `sciq`, `MetaMathQA`, `PubMedQA`, `squad_v2`, `ultrachat_200k`, `SlimOrca-Dedup`, etc.):** Review and comply with each repository's Hugging Face model/dataset license card (including Google Gemma Terms of Use / redistribution clauses and dataset licenses) prior to running or redistributing derived artifacts.
