# Lossless Multimodal & OCR Pipeline Guide (`rooflab ocr-bench`)

`rooflab ocr-bench` is a universal, zero-dependency Python `>= 3.10` pipeline benchmark, asynchronous page feeder, repeat-loop guard, and strict lossless quality gate for Vision-Language and OCR serving stacks. It works out of the box across **Chandra-OCR-2**, **Qwen-VL** (`Qwen2.5-VL` / `Qwen3-VL` / `Qwen3.5-VL`), **olmOCR**, **Gemma-4 Vision**, and **DeepSeek-OCR** over any OpenAI-compatible `/v1/chat/completions` endpoint (**vLLM**, **SGLang**, **llama.cpp**, **Ollama**, and **MLX**).

> Return to [README.md](../README.md) | [CLI Reference](CLI_REFERENCE.md) | [Lossless Drafters](DRAFTERS.md) | [Chandra-OCR-2 RTX 3090 Kit](../kits/chandra2_rtx3090/README_RTX3090.md) | [Training Kits](../kits/training/README.md)

---

## Quick Offline Demo (0 GPU, 0 Optional Packages)

Run the deterministic RTX 3090 `chandra-ocr-2` Stock `C=1` vs. `MMFlash + Prefetch + C=4` simulation anywhere in pure Python stdlib:

```bash
rooflab ocr-bench --demo
```

Built-in synthetic PNG generation (`generate_synthetic_ocr_png`, `1024 x 1408` px, `1887` patches at `28px` tile grid) also lets you stress-test any live VLM server with zero local PDFs or optional image libraries.

Optional extras (auto-used only if installed):
- **`pypdfium2`**: Multi-page PDF rasterization (`--input doc.pdf --dpi 144`).
- **`Pillow` (`PIL`)**: Conservative lossless whitespace margin trimming (`--trim-margins`) and image format normalization.

---

## The 5 Multiplicative Lossless Pipeline Levers

End-to-end OCR throughput (`pages/min`) drops whenever CPU PDF rendering stalls the GPU, oversized white margins inflate vision prefill tokens, single-stream decode is memory-bandwidth-bound, or generation gets stuck repeating empty table cells. `rooflab ocr-bench` isolates and measures all five multiplicative levers cleanly:

### 1. Bounded Async CPU Prefetch (`PrefetchPageQueue`, `--prefetch 4`)
Instead of blocking the GPU between pages while Python decodes a PDF, crops borders, and base64-encodes PNG payloads, `PrefetchPageQueue` runs a bounded producer-consumer worker pool ahead of inference.
- Measures `render_ms`, `preprocess_ms`, `queue_wait_ms`, and `gpu_idle_gap_ms` (gap between merged active GPU intervals).
- Immediately exposes `CPU_PREFETCH_STARVED` when `gpu_idle_gap_p50_ms` dominates.

### 2. Conservative Margin Trimming + `28px`/`32px` Patch Alignment (`--trim-margins`, `--patch-align`)
Vision encoders slice pages into fixed spatial tiles (for example `28px` on Qwen-VL / Chandra-OCR-2 or `32px` on other VLM encoders):
$$\text{vision\_tokens\_est} = \left\lceil \frac{H}{\text{patch\_align}} \right\rceil \times \left\lceil \frac{W}{\text{patch\_align}} \right\rceil$$
- With `--trim-margins` (when `PIL` is installed), pure-white outer scan borders (`>= 250` luma) are cropped conservatively using `--min-keep-margin-px 16` and `--max-trim-ratio 0.35` so content is never clipped.
- Optional `--pad-to-patch` pads right/bottom edges with white to an exact multiple of `--patch-align`.

### 3. Prefix Caching (`--cache-mode warm|cold`) & Continuous Batching (`--concurrency 1,2,4,8`)
Single-stream autoregressive VLM decode is strictly VRAM memory-bandwidth-bound (`MEMORY_BW_BOUND`). Sweeping `--concurrency 1,2,4` (or `1,2,4,8`) over persistent HTTP Keep-Alive + `TCP_NODELAY` connections amortizes weight reads across concurrent document pages.
- `--cache-mode cold`: Prepends a unique per-run/per-page salt to bust KV prefix caches and flags `PREFIX_CACHE_CONTAMINATED` if `TTFT p50` collapses across rounds.
- `--cache-mode warm`: Reuses exact OCR system/preset prompts (`chandra`, `markdown`, `html`, `latex`) to benchmark shared prefix caching.

### 4. Lossless Speculative Decoding (`MMFlash` / Drop-In `MTP v2`)
Speculative decoding (`Scientist42/chandra-ocr-2-mmflash-dpace` or native `mtp.*` heads) keeps the target VLM weights completely frozen and verifies multi-token drafts in parallel, cutting per-page decode time `2x-3x` without altering greedy output (`0.00%` CER).
- `ocr-bench` uses `coalesce_step_cycles_ms` from `api_bench.py` to separate `< 2 ms` speculative token bursts (`step_cycle_p50_ms` / `step_cycle_p95_ms`, `speculative_burst_detected=True`) from true target-verify cycles, preventing false jitter alarms.

### 5. Live Repeat-Loop Guard + Zero-Loss OCR Parity Gate (`detect_repeat_loop`, `compute_ocr_parity`)
- **Live Repeat-Loop Guard (enabled by default; disable with `--no-loop-guard`):** Monitors SSE chunks in real time for pathological OCR loops (e.g., `<td></td>` or `\hline ` repeating `>= 12` consecutive times while ignoring normal Markdown `|---|---|` and HTML tables). Aborts stalled streams early (`loop_aborts`), optionally retrying once at `temperature=0.05` (`--retry-on-loop`).
- **Zero-Loss Parity Gate (`--baseline-json` / `--baseline` + `--max-cer-pct`):** Computes pure-stdlib exact **Character Error Rate (`cer_pct`)**, **Word Error Rate (`wer_pct`)**, **Exact-Match ratio**, **HTML/Markdown Table Structure Match**, and **LaTeX Math Block Match** (`$$...$$` / `$...$`). If `mean_cer_pct > max_cer_pct` (default `0.0%`), `ocr-bench` emits `verdict="PARITY_FAIL"` and `void=True` (exit code `2`).

---

## Stage-by-Stage Metrics & 6-State Bottleneck Classifier

Every level and summary report exports strict finite JSON (`schema_version="1.0.0"`, `allow_nan=False`) with exact stage timings:

| Metric | Stage | Meaning |
| :--- | :--- | :--- |
| `render_ms_p50` | CPU Stage 1 | PDF rasterization / file decode / synthetic PNG synthesis |
| `preprocess_ms_p50` | CPU Stage 2 | Optional margin crop + patch grid calculation + Base64 encode |
| `queue_wait_ms_p50` | Queue Handoff | Time inference consumer waited on `PrefetchPageQueue.get()` |
| `gpu_idle_gap_p50_ms` | GPU Utilization | Measured idle gap between merged consecutive active GPU spans |
| `ttft_p50_ms` / `ttft_p95_ms` | Vision Prefill | Time to first streamed text token (ViT + image-token prefill) |
| `decode_tps` / `aggregate_tps` | Token Decode | Mean per-stream decode rate and total level throughput (`t/s`) |
| `step_cycle_p50_ms` / `p95_ms` | Verify Cadence | Coalesced speculative verify-step cycle latency (`*` when burst detected) |
| `pages_per_min` / `sec_per_page_p50` | End-to-End KPI | Full-page throughput (`pages/min`) and median page latency (`s`) |
| `vision_tokens_mean` | Visual Budget | Mean patch-aligned vision tokens per page |
| `loop_aborts` | Reliability | Streams aborted early by `detect_repeat_loop` |
| `peak_vram_mib` / `vm_swap_kb` | Hardware Safety | Live NVML/AMD GTT VRAM peak and `/proc/<pid>/status` `VmSwap` |

### Bottleneck Verdicts & Remediations

| Verdict | `void` | Trigger Condition | Primary Remediation |
| :--- | :--- | :--- | :--- |
| **`SWAP_THRASH_VOID`** | `true` | `vm_swap_kb > 0` kB | Lower `--concurrency` / context window or quantize KV (`q8_0`) until `VmSwap == 0`. |
| **`PARITY_FAIL`** | `true` | `mean_cer_pct > max_cer_pct` | Reject non-lossless change; inspect per-page CER/table/LaTeX diffs; relax only for margin-trim tests if verified. |
| **`KV_OR_GRAPH_CLIFF`** | `false` | Free VRAM `< 144 MiB`, `0` ok streams, or `C_hi` scaling collapse (`< 0.85x`) | Reduce max concurrency slots or KV budget to preserve CUDA-Graph / paged-KV headroom. |
| **`CPU_PREFETCH_STARVED`** | `false` | `gpu_idle_gap_p50_ms > 5 ms` and `>= 20%` of page latency | Increase `--prefetch` (`4` to `8`), pre-render PDFs, or reduce unnecessary image bloat. |
| **`VISION_PREFILL_BOUND`** | `false` | `ttft_p50_ms >= 50%` of page latency without concurrency scaling | Enable `--trim-margins` + `--patch-align` resolution bounds to cut `vision_tokens_est`. |
| **`MEMORY_BW_BOUND`** | `false` | Decode dominates page time or scales `>= 1.25x` with concurrency | Enable `MMFlash` / `MTP` speculative decoding and raise `--concurrency` (`2..4+`). |

---

## End-to-End Lossless A/B Workflow (`ocr-bench` -> `compare` -> `card`)

Because `ocr-bench` emits a `rooflab compare`-compatible `1.0.0` schema, you can certify any optimization (speculative drafter, async prefetch, continuous batching, margin trim) against a strict `0.0%` CER quality gate and generate a shareable SVG scorecard:

```bash
# 1. Capture Stock baseline (C=1, no prefetch)
rooflab ocr-bench \
  --url http://127.0.0.1:8000/v1 \
  --input ./sample_scans \
  --concurrency 1 \
  --prefetch 0 \
  --cache-mode cold \
  --out base.json

# 2. Benchmark optimized pipeline (MMFlash/MTP + prefetch=4 + C=1,2,4) with 0.00% CER gate
rooflab ocr-bench \
  --url http://127.0.0.1:8000/v1 \
  --input ./sample_scans \
  --concurrency 1,2,4 \
  --prefetch 4 \
  --cache-mode cold \
  --baseline-json base.json \
  --max-cer-pct 0.0 \
  --out cand.json

# 3. Statistical comparison (propagates VOID automatically if PARITY_FAIL or VmSwap > 0)
rooflab compare base.json cand.json --label-a "Stock C=1" --label-b "MMFlash+Prefetch"

# 4. Render 880x440 pure-SVG scorecard
rooflab card cand.json --title "Chandra-OCR-2 RTX 3090" --out ocr_scorecard.svg
```

---

## Copy-Paste Quick Start: `Chandra-OCR-2` (`vLLM`, `SGLang`, `llama.cpp`)

### Option A: `Scientist42/chandra-ocr-2-mmflash-dpace` on `vLLM` (RTX 3090 / 4090 / A100 / H100)

```bash
vllm serve datalab-to/chandra-ocr-2 \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --attention-backend FLASH_ATTN \
  --speculative-config '{"method": "dflash", "model": "Scientist42/chandra-ocr-2-mmflash-dpace", "num_speculative_tokens": 15}'

# Benchmark with async prefetch + loop guard + 28px patch accounting
rooflab ocr-bench --url http://127.0.0.1:8000/v1 --prompt-preset chandra --concurrency 1,2,4 --prefetch 4
```

### Option B: `Scientist42/chandra-ocr-2-mmflash-dpace` on `SGLang`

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

rooflab ocr-bench --url http://127.0.0.1:30000/v1 --prompt-preset chandra --concurrency 1,2,4 --prefetch 4
```

### Option C: Drop-In Native `MTP` (`llama.cpp` GGUF, `0 B` Extra Drafter Footprint)

Convert the frozen target, `mmproj` vision projector, and native `mtp.*` drafter (or `model-mtp-dpace-v2.safetensors` produced by [kits/training/train_chandra2_mtp_dpace_v2.py](../kits/training/train_chandra2_mtp_dpace_v2.py)), then launch `llama-server` and benchmark:

```bash
# See kits/chandra2_rtx3090/chandra2-native-mtp-stock/llamacpp_launch_rtx3090.sh for full conversion
llama-server \
  -m ./chandra2_gguf/chandra-ocr-2-Q8_0.gguf \
  --mmproj ./chandra2_gguf/mmproj-chandra-ocr-2-f16.gguf \
  -md ./chandra2_gguf/mtp-chandra-ocr-2-Q8_0.gguf \
  --spec-type draft-mtp --spec-draft-n-max 4 \
  -ngl 99 -ngld 99 -fa on -ctk q8_0 -ctv q8_0 -c 32768 --port 8080

rooflab ocr-bench --url http://127.0.0.1:8080/v1 --prompt-preset chandra --concurrency 1,2 --prefetch 4
```

### Other VLM Engines (`Qwen-VL`, `olmOCR`, `Gemma-4 Vision`, `DeepSeek-OCR`, `Ollama`, `MLX`)

Point `--url` at any OpenAI-compatible vision server (`Ollama` on `:11434/v1`, `mlx_vlm.server`, `llama-server`, `vLLM`, `SGLang`) and select the matching `--prompt-preset` (`chandra`, `markdown`, `html`, `latex`) and `--patch-align` (`28` or `32`):

```bash
rooflab ocr-bench --url http://127.0.0.1:11434/v1 --model qwen2.5vl:7b --prompt-preset markdown --patch-align 28 --concurrency 1,2
```

---

## Measured Live: NVIDIA RTX 3090 FE `Chandra-OCR-2` Pareto & Regime Crossover

To test whether one speculative decoding regime dominates both latency and throughput, we benchmarked frozen `datalab-to/chandra-ocr-2` (`BF16`, `vLLM`) live on an **NVIDIA RTX 3090 FE (`24 GiB` GDDR6X, `sm_86`, `~296-298 W`)** across concurrency `C = 1..16`, measuring median page latency (`s/page`), throughput (`pages/min`, aggregate `t/s`), and NVML GPU energy per page (`J/page`).

![Chandra-OCR-2 on RTX 3090 FE: Latency vs. Throughput vs. Energy Pareto](assets/rtx3090_chandra2_pareto.png)

*Lossless vector figure:* [`docs/assets/rtx3090_chandra2_pareto.svg`](assets/rtx3090_chandra2_pareto.svg)

| Profile | `C` | Pages/min | Agg `t/s` | Dec `t/s` | TTFT p50 | ITL p50 | Page Lat p50 | Power | Energy (`J/pg`) | VRAM | Temp |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `W8A16 + MMFlash v3 (B=16)` | 1 | 9.20 | 180.07 | 200.47 | 660.3 ms | 5.02 ms | **7.13 s** | 298.2 W | 1,945.8 J | 20,876 MiB | 60 C |
| `W8A16 + MMFlash v3 (B=16)` | 4 | **22.47** | **440.01** | 155.53 | 232.7 ms | 6.35 ms | **7.94 s** | 297.3 W | 793.9 J | 20,880 MiB | 62 C |
| `W8A16 + MMFlash v3 (B=16)` | 8 | 27.53 | 518.24 | 106.53 | 404.3 ms | 9.90 ms | 14.10 s | 297.6 W | 648.6 J | 20,880 MiB | 63 C |
| `W8A16 + MMFlash v3 (B=16)` | 12 | 27.95 | 546.47 | 110.35 | 2,951.0 ms | 9.15 ms | 15.16 s | 297.5 W | 638.7 J | 20,880 MiB | 65 C |
| `BF16 + MMFlash v3 (B=16)` | 1 | 9.05 | 177.14 | 200.51 | 766.6 ms | 5.01 ms | **7.15 s** | 295.6 W | 1,960.7 J | 20,907 MiB | 55 C |
| `BF16 + MMFlash v3 (B=16)` | 2 | 15.79 | 308.62 | 181.27 | 171.8 ms | 5.52 ms | **7.20 s** | 296.6 W | 1,127.4 J | 20,909 MiB | 57 C |
| `BF16 + MMFlash v3 (B=16)` | 4 | 22.20 | 435.12 | 154.09 | 294.9 ms | 6.48 ms | **7.99 s** | 295.5 W | 798.4 J | 20,911 MiB | 59 C |
| `BF16 + MMFlash v3 (B=16)` | 8 | 27.95 | 526.61 | 111.14 | 471.7 ms | 9.63 ms | 12.89 s | 295.9 W | 635.2 J | 20,911 MiB | 60 C |
| `BF16 + MMFlash v3 (B=16)` | 12 | 27.81 | 543.98 | 109.30 | 3,155.6 ms | 9.39 ms | 17.22 s | 296.0 W | 638.6 J | 20,911 MiB | 62 C |
| `BF16 + MMFlash v3 (B=8)` | 1 | 8.32 | 162.86 | 183.36 | 762.3 ms | 5.40 ms | 7.91 s | 295.6 W | 2,132.2 J | 20,885 MiB | 58 C |
| `BF16 + MMFlash v3 (B=8)` | 4 | 22.18 | 434.63 | 153.62 | 390.1 ms | 6.50 ms | 8.04 s | 296.1 W | 801.1 J | 20,887 MiB | 59 C |
| `MTP v2 (0 B) + Radix*` | 1 | 7.46 | 146.12 | 159.52 | 694.9 ms | 6.38 ms | 8.38 s | 298.4 W | 2,399.4 J | 20,876 MiB | 58 C |
| `MTP v2 (0 B) + Radix*` | 4 | 20.43 | 399.54 | 139.82 | 216.6 ms | 7.23 ms | 8.77 s | 298.4 W | 876.3 J | 20,880 MiB | 59 C |
| `MTP v2 (0 B) + Radix*` | 8 | **38.19** | **719.03** | 123.72 | 391.1 ms | 8.06 ms | 10.19 s | 296.7 W | **466.2 J** | 20,880 MiB | 61 C |
| `MTP v2 (0 B) + Radix*` | 12 | **51.83** | **1,013.48** | 109.52 | 370.8 ms | 9.38 ms | 11.77 s | 297.1 W | **344.0 J** | 20,880 MiB | 62 C |
| `MTP v2 (0 B) + Radix*` | 16 | **54.61** | **1,063.40** | 84.24 | 658.1 ms | 12.21 ms | 15.10 s | 297.6 W | **327.0 J** | 20,880 MiB | 63 C |

**Key Takeaways (Time Optimum != Energy Optimum):**
1. **Interactive Latency Winner (`C=1..4`):** **`MMFlash v3 B=16`** (`W8A16` or `BF16`) delivers the fastest single-page and interactive response (`7.13-7.94 s/pg`, reaching **`22.47 ppm` / `440.0 t/s`** at `C=4` while staying under `8.0 s` latency).
2. **Batch Throughput & Energy Winner (`C=8..16`):** **`MTP v2` (`0 B` extra drafter VRAM + `--enable-prefix-caching`)** crosses over cleanly past `C >= 6..8`, hitting **`54.61 pages/min` (`1,063.4 t/s`)** and **`327.0 J/pg`** at `C=16` (**`7.34x` more energy-efficient** than `MTP v2` at `C=1` `2,399.4 J/pg`, and `~6.0x` lower energy/page than `C=1` `MMFlash v3`).
3. **`*`Honest Prefix-Cache Disclosure:** The Pareto sweep cycles `6` distinct pages (`n_pages = 6` at `C=1..4`, wrapping modulo `6` at `C=8, 12, 16`). Because `mtp_v2_radix` enables vLLM `--enable-prefix-caching`, `C=8..16` benefits from shared vision/KV prefix cache hits across repeated pages; estimated `MTP v2` throughput on strictly unique unseen pages at `C=16` is **`~46-50 pages/min`**, while `MMFlash v3` batch profiles receive zero prefix-cache speedup.

---

## Chandra-OCR-2 Maximum-Stack Kit (`kits/chandra2_rtx3090/`)

For turnkey RTX 3090 (`24 GiB`, `sm_86`) / 4090 / A100 / H100 / `llama.cpp` deployments, [kits/chandra2_rtx3090/](../kits/chandra2_rtx3090/README_RTX3090.md) packages a unified launcher and `ocr-bench`-integrated 5-stage comparator:

- **[`serve_chandra2_maxstack.sh`](../kits/chandra2_rtx3090/serve_chandra2_maxstack.sh):** Single launcher covering all 4 verified stackable profiles (`mmflash-bf16`, `mmflash-w8a16`, `mtp-v2-radix`, `mtp-v2-w8a16`) across `sglang`, `vllm`, and `llamacpp`, with `--dry-run` flag inspection.
- **[`bench_chandra2_maxstack.py`](../kits/chandra2_rtx3090/bench_chandra2_maxstack.py):** Calls `rooflab ocr-bench` directly to benchmark and compare the 5 multiplicative stages (`Stock BF16` -> `+rooflab Pipeline` -> `+MTP v2 (0B + Radix)` -> `+MMFlash D-PACE` -> `+W8A16 Marlin + MMFlash`) under a strict `0.0%` CER / WER / Table / LaTeX parity gate (`--demo`, `--self-test`, `--pixel-lossless` to preserve exact `data-bbox` coordinates without margin-trim/padding, `--baseline` maxstack-JSON unwrapping, and live `--url` / `--merge-json`).

```bash
# Inspect exact flags for any serving profile
./kits/chandra2_rtx3090/serve_chandra2_maxstack.sh --profile mtp-v2-radix --engine vllm --dry-run

# Run offline 5-stage multiplicative demo + zero-CPU self-test
python3 kits/chandra2_rtx3090/bench_chandra2_maxstack.py --demo
python3 kits/chandra2_rtx3090/bench_chandra2_maxstack.py --self-test

# Preserve exact data-bbox geometry & compare against a Stock BF16 maxstack JSON baseline
python3 kits/chandra2_rtx3090/bench_chandra2_maxstack.py \
  --url http://127.0.0.1:8000/v1 --stage "+MMFlash D-PACE" \
  --pixel-lossless --baseline stock_maxstack.json --out-json mmflash_eval.json
```
