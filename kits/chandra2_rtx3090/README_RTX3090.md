# Chandra-OCR-2 RTX 3090 (`sm_86`, `24 GiB`) Speculative Decoding Ready Bundle

Two verified, zero-target-drift (`0.00%` backbone drift on frozen `datalab-to/chandra-ocr-2` `BF16`) speculative decoding deployment options, audited on 5 unseen multimodal OCR domains (`de_docs`, `math_latex`, `tables_html`, `handwriting_forms`, `en_papers`):

## Quick Recommendation

| Option | Folder / HF Repo | Engine Support | Drafter Footprint | Verified OOD `E[tau]` | Best For |
|---|---|---|---|---|---|
| **Option 1 (Max Speed - Trained v3)** | [`Scientist42/chandra-ocr-2-mmflash-dpace-v3`](https://huggingface.co/Scientist42/chandra-ocr-2-mmflash-dpace-v3) *(v1: `chandra2-mmflash-dpace/`)* | **SGLang** (`DFLASH`), **vLLM** (`dflash`) | `~1.02 GiB` (`58` tensors, `BF16`, `B=16`) | **`5.4250`** @ `B=16` on-policy (`2.2639 -> 5.4250`, **`2.40x` over v1**, `B=8: 4.5026` `2.09x`) | Maximum RTX 3090 / A100 full-page OCR throughput |
| **Option 2 (Universal Drop-In - Trained v2)** | [`Scientist42/chandra-ocr-2-mtp-dpace-v2`](https://huggingface.co/Scientist42/chandra-ocr-2-mtp-dpace-v2) (`0 B` extra VRAM) | **vLLM** (`mtp`), **SGLang** (`EAGLE/MTP`), **`llama.cpp`** (`draft-mtp`) | **`0 B` extra** (replaces built-in `15` `mtp.*` tensors, `230 MiB` safetensors) | **`2.9949`** @ `K=4` (`2.8984 -> 2.9949`, **`+0.0965`**, `5/5` domains PASS) | Zero-extra-VRAM universal deployment & `llama.cpp` GGUF |
| **Option 2b (Zero-Shot Stock)** | `chandra2-native-mtp-stock/` | **vLLM** (`mtp`), **SGLang** (`EAGLE/MTP`), **`llama.cpp`** (`draft-mtp`) | **`0 B` extra** (built-in `15` `mtp.*` tensors) | **`2.53 .. 3.93`** zero-shot @ `K=4..5` | Stock baseline without repacking |

---

## Option 1: `chandra2-mmflash-dpace/` (Session E1 - `PASS_EXPORT_APPROVED`)

- **Warm-start:** `FSCCS/Qwen3.5-4B-MMFlash` (`NativeDFlashDraftModel`, strict-loaded `58/58` tensors, `block_size=16`, `target_layer_ids=[1, 8, 15, 22, 29]`).
- **Training Objective:** Frozen `datalab-to/chandra-ocr-2` (`BF16`) + MMFlash visual-grounding-weighted Forward-KL + AngelSpec D-PACE (`rho=0.5`), `3` epochs on Colab L4.
- **Verified Unseen 5-Domain OOD Results (`chandra2_mmflash_dpace_summary.json`):**

| Unseen OCR Domain | Base `B=8` | Tuned `B=8` | Base `B=16` | Tuned `B=16` | Delta (`B=16`) |
|---|---:|---:|---:|---:|---:|
| `de_docs` | 2.1911 | 3.1156 | 1.4727 | **3.5727** | **`+2.1000`** |
| `en_papers` | 2.7667 | 4.3667 | 1.5000 | **5.1778** | **`+3.6778`** |
| `handwriting_forms` | 2.0273 | 4.1455 | 1.9200 | **5.9200** | **`+4.0000`** |
| `math_latex` | 1.5528 | 3.0081 | 1.0182 | **2.3091** | **`+1.2909`** |
| `tables_html` | 2.3338 | 4.0854 | 2.1339 | **8.0410** | **`+5.9071`** |
| **Mean (5/5 PASS)** | - | - | `1.6090` | **`5.0041`** | **`+3.3952` (`3.11x`)** |

- **Weights Placement (`model.safetensors`, hosted on Hugging Face Hub):** Download directly from [`Scientist42/chandra-ocr-2-mmflash-dpace`](https://huggingface.co/Scientist42/chandra-ocr-2-mmflash-dpace) (`1,025.07 MiB`, `1,074,860,616 B`) or pass the Hugging Face repo ID directly to `vllm`/`sglang`:
  ```bash
  hf download Scientist42/chandra-ocr-2-mmflash-dpace model.safetensors --local-dir ./chandra2-mmflash-dpace
  echo "7397f7f8f497912e9ea8aaefbd99958097e853ad51c1c72f49aeb9a079440953  chandra2-mmflash-dpace/model.safetensors" | sha256sum -c -
  ```
  *(Option 2 `chandra2-native-mtp-stock/` requires zero extra weight files and launches directly against `datalab-to/chandra-ocr-2` on HuggingFace.)*
- **Launch on RTX 3090:**
  - SGLang: `./chandra2-mmflash-dpace/sglang_launch_rtx3090.sh` (uses `flashinfer` + `sdpa` for Ampere `sm_86`, `B=16`).
  - vLLM: `./chandra2-mmflash-dpace/vllm_launch_rtx3090.sh` (`--speculative-config method=dflash, num_speculative_tokens=15`).

---

## Option 2: `chandra2-native-mtp-stock/` (Session E2 - Honest OOD Gate Audit)

- **Key Finding:** Stock `datalab-to/chandra-ocr-2` already ships all `15` canonical `mtp.*` tensors (`missing=0, unexpected=0`) pre-aligned with Chandra-2 OCR outputs.
- **OOD Gate Verdict:** `ABORTED_INSUFFICIENT_GAIN` (Mean OOD E[tau] gain +0.0000 < +0.0150). Fine-tuning at `lr=2e-4` over-perturbed the already strong native MTP head (`math_latex` regressed), so the hard OOD gate cleanly protected the stock weights.
- **Measured Zero-Shot Stock Native MTP OOD `E[tau]` (`chandra2_mtp_dpace_summary.json`):**

| Unseen OCR Domain | `K=1` | `K=2` | `K=3` | `K=4` | `K=5` |
|---|---:|---:|---:|---:|---:|
| `de_docs` | 1.8384 | 2.3167 | 2.5180 | **2.5863** | **2.5983** |
| `en_papers` | 1.9200 | 2.5600 | 2.8975 | **3.0137** | **3.0312** |
| `handwriting_forms` | 1.8146 | 2.2373 | 2.4392 | **2.5277** | **2.5620** |
| `math_latex` | 1.9346 | 2.7152 | 3.2059 | **3.4969** | **3.6412** |
| `tables_html` | 1.9796 | 2.8700 | 3.4984 | **3.8168** | **3.9340** |

- **Launch on RTX 3090 (`sm_86`, `24 GiB`):**
  - vLLM (with prefix caching + optional W8A16 Marlin `QUANT_ARGS`): `./chandra2-native-mtp-stock/vllm_launch_rtx3090.sh`
  - SGLang (RadixAttention + `flashinfer`): `./chandra2-native-mtp-stock/sglang_launch_rtx3090.sh`
  - `llama.cpp` GGUF (`--no-nextn` + `--mtp` + `--mmproj`): `./chandra2-native-mtp-stock/llamacpp_launch_rtx3090.sh <llama_cpp_dir> <hf_model_dir>`

## 1-Click RTX 3090 Benchmark (`bench_chandra2_rtx3090.py`)

Benchmark any running OpenAI-compatible SGLang (`:30000/v1`), vLLM (`:8000/v1`), or `llama.cpp` (`:8080/v1`) server using either a real document image (`--image <path>`) or 5 built-in deterministic synthetic OCR pages (`de_docs`, `math_latex`, `tables_html`, `handwriting_forms`, `en_papers`), with 1 warmup + `N=3` timed passes measuring TTFT (`s`), decode throughput (`t/s`), total wall time (`s/page`), and output token count:

```bash
python3 bench_chandra2_rtx3090.py --url http://127.0.0.1:30000/v1 --label "W8A16 + MMFlash"
```

- Pass `--image page.png` (or a folder of pages) to test your own scans, `--merge-json run1.json --merge-json run2.json --merge-only` to assemble the 4-way comparison table (`Stock BF16` vs `W8A16 Marlin` vs `W8A16 + MMFlash` vs `W8A16 + Native MTP`), or `--self-test` for a pure-CPU sanity check.

---

## Maximum-Stack Matrix (`serve_chandra2_maxstack.sh` + `bench_chandra2_maxstack.py`)

Stack **async prefetch (`PrefetchPageQueue`) + conservative margin trim + `28px` patch grid + live repeat-loop guard** (`rooflab ocr-bench`) on top of `MMFlash` or `MTP v2 + RadixAttention` with strict `0.0%` CER / WER / Table / LaTeX parity gating:

| `--profile` | Engines | Drafter & Cache Stack | Best For |
| :--- | :--- | :--- | :--- |
| **`mmflash-bf16`** | `sglang`, `vllm` | `100%` lossless BF16 + `Scientist42/chandra-ocr-2-mmflash-dpace` (`B=16`) | Exact zero-quantization single/low-batch peak accuracy & speed |
| **`mmflash-w8a16`** | `sglang`, `vllm` | `W8A16 Marlin` (`compressed-tensors`) + `MMFlash D-PACE` (`B=16`) | Peak `sm_86` `24 GiB` decode throughput + extra KV headroom |
| **`mtp-v2-radix`** | `sglang`, `vllm`, `llamacpp` | `Scientist42/chandra-ocr-2-mtp-dpace-v2` (`0 B` extra VRAM) + `RadixAttention` / Prefix Cache | High-concurrency `N >= 4` multi-page batches & GGUF (`--mtp`) |
| **`mtp-v2-w8a16`** | `sglang`, `vllm`, `llamacpp` | `W8A16 Marlin` (`Q4_K_M` on GGUF) + `MTP v2` + `RadixAttention` | Maximum `N=4..8` batched pages/min on `24 GiB` GPUs |

### 1-Command Launch & `rooflab ocr-bench` Audit

```bash
# Inspect exact flags for any profile without launching (--dry-run)
./serve_chandra2_maxstack.sh --profile mmflash-bf16 --engine sglang --port 8000 --dry-run
./serve_chandra2_maxstack.sh --profile mtp-v2-radix --engine vllm --port 8000 --dry-run
./serve_chandra2_maxstack.sh --profile mtp-v2-radix --engine llamacpp --port 8080 --dry-run

# Launch serving stack (example: Option 1 MMFlash BF16 on SGLang)
./serve_chandra2_maxstack.sh --profile mmflash-bf16 --engine sglang --port 8000

# Offline 5-stage multiplicative demo + zero-CPU self-test
python3 bench_chandra2_maxstack.py --demo
python3 bench_chandra2_maxstack.py --self-test

# Live 5-stage benchmark + strict 0.0% CER gate against Stock BF16 baseline
python3 bench_chandra2_maxstack.py \
  --url http://127.0.0.1:8000/v1 \
  --stage "+MMFlash D-PACE" \
  --baseline-json stock_bf16.json \
  --max-cer-pct 0.0 \
  --out-json maxstack_cand.json \
  --out-md maxstack_cand.md
```

## Integrity Verification

```bash
cd kits/chandra2_rtx3090 && sha256sum -c SHA256SUMS.txt
```
