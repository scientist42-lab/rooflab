# Chandra-OCR-2 (Document & VLM OCR)

Official weights: `datalab-to/chandra-ocr-2` (`BF16` for `vLLM`/`SGLang`, or `Q8_0` GGUF for `llama.cpp`).

- **Config file (`llama.cpp`):** [configs/models/chandra-ocr-2.ini](../../configs/models/chandra-ocr-2.ini)
- **Built-in recipe:** `chandra-ocr-2-24gb`
- **Published Lossless HF Drafters (`0.00%` target drift, `0.00%` CER):**
  - Interactive latency optimum (`B=16` block diffusion): [`Scientist42/chandra-ocr-2-mmflash-dpace-v3`](https://huggingface.co/Scientist42/chandra-ocr-2-mmflash-dpace-v3) (`5/5` OOD domains positive, mean `E[tau] = 5.425`)
  - High-concurrency batch throughput (`0 B` extra VRAM): [`Scientist42/chandra-ocr-2-mtp-dpace-v3`](https://huggingface.co/Scientist42/chandra-ocr-2-mtp-dpace-v3) (`5/5` OOD domains positive, mean `E[tau] = 3.885` at `K=4` / `4.258` at `K=5`, `55.1 ppm` / `1,075.6 t/s` at `C=16`; earlier `v2` preserved at [`Scientist42/chandra-ocr-2-mtp-dpace-v2`](https://huggingface.co/Scientist42/chandra-ocr-2-mtp-dpace-v2))

---

## Verified RTX 3090 Benchmarks (`0.00%` CER / `832/832` Bit-Exact)

| Engine / Regime | Mode | Concurrency | Throughput | Energy | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`llama.cpp` (`rooflab v0.6.2`)** | `Q8_0` GGUF (`-ub 512`) | `1` | `pp1024` **`7,927.6 t/s`** (`+17.8%`), `tg128` **`152.8 t/s`** | -- | `832/832` bit-exact, `0/0` graph reallocs |
| **`vLLM` (Interactive Optimum)** | `W8A16 + MMFlash v3 (B=16)` | `1..4` | `9.2 -> 22.5 ppm` (**`440.0 t/s`**, `7.13-7.94 s/pg`) | `1,946 -> 794 J/pg` | Lowest single-page latency |
| **`vLLM` (Batch & Energy Optimum)** | `MTP v3 (0 B VRAM) + Radix` | `8..16` | `38.2 -> 55.1 ppm` (**`1,075.6 t/s`**) | **`464 -> 322 J/pg`** | `7.45x` lower `J/pg` than `C=1` |

---

## Launch Commands

### `llama.cpp` via Docker (`Q8_0` GGUF)

```bash
docker run --rm --gpus all -p 8080:8080 --ulimit memlock=-1 \
  -v "$PWD/models:/models:ro" \
  ghcr.io/scientist42-lab/rooflab-llamacpp:cuda \
  serve --recipe chandra-ocr-2-24gb /models/chandra-ocr-2-Q8_0.gguf
```

### `vLLM` with Lossless `MMFlash v3` Drafter (Interactive Peak)

```bash
vllm serve datalab-to/chandra-ocr-2 \
  --dtype bfloat16 --max-model-len 32768 --attention-backend FLASH_ATTN \
  --speculative-config '{"method": "dflash", "model": "Scientist42/chandra-ocr-2-mmflash-dpace-v3", "num_speculative_tokens": 15}'
```

Full OCR pipeline & benchmarking commands: [docs/OCR_PIPELINE.md](../OCR_PIPELINE.md) and [docs/DRAFTERS.md](../DRAFTERS.md).
