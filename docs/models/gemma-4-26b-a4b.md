# Gemma-4-26B-A4B-it (`gemma4`)

Official weights: `google/gemma-4-26B-A4B-it` (`UD-Q4_K_XL` QAT GGUF, `13.3 GiB`, `2.19 GB` active weights/token).

- **Architecture:** Hybrid Sliding-Window Attention (25 SWA layers, `n_kv = 1024`) + 5 Full-Attention layers (`DKQ = 512`) + sparse MoE + shared KV layers. Exact per-layer KV footprint is only **`446 MiB` at 32K `Q8_0`** (and `128K` context fits in **`16.1 GiB` VRAM**).
- **Config file:** [configs/models/gemma-4-26b-a4b.ini](../../configs/models/gemma-4-26b-a4b.ini)
- **Built-in recipes:** `gemma4-26b-16gb`, `gemma4-26b-24gb`, `gemma4-26b-24gb-mtp`, `gemma4-26b-32gb`, `gemma4-26b-128gb-uma`
- **Lossless HF Drafter:** [`Scientist42/gemma-4-26B-A4B-it-mtp-dpace-Q4_0-GGUF`](https://huggingface.co/Scientist42/gemma-4-26B-A4B-it-mtp-dpace-Q4_0-GGUF) (`241 MiB`, `5/5` OOD domains positive, `0.00%` target drift)

---

## Memory Tiers & Verified Throughput (`UD-Q4_K_XL`, `Q8_0` KV)

| Hardware / Tier | Mode | Stock `llama.cpp` | `rooflab` (`v0.6.2`) | Gain | Energy (`J/tok`) | Recipe ID |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **16 GB NVIDIA** (`RTX 4080 / 5070 Ti`) | Plain `8K` | -- | Full GPU residency (`~14.2 GiB`) | -- | -- | `gemma4-26b-16gb` |
| **24 GB RTX 3090** (`sm_86`, 300 W) | Plain `B=1` | `158.6 t/s` | **`279.3 t/s`** | **`1.76x`** | `-46.0%` | `gemma4-26b-24gb` |
| **24 GB RTX 3090** (`sm_86`, 300 W) | Lossless `MTP K=6` | `150.9 t/s` | **`384.2 t/s`** (`719` warm SAM) | **`2.55x`** | **`-61.9%`** | `gemma4-26b-24gb-mtp` |
| **24 GB RTX 3090** (`sm_86`, 350 W) | Long-Context `64K` / `128K` | `95.3` / `69.6 t/s` | **`158.6`** / **`120.4 t/s`** | **`1.73x`** @ 128K | `16.1 GiB` VRAM | `gemma4-26b-24gb` |
| **24 GB RTX 4090** (`sm_89`) | Plain / `MTP K=6` | `195.3` / -- | **`317.0`** / **`428.8` cold (`653.5` hot)** | **`1.62x`** plain | -- | `gemma4-26b-24gb-mtp` |
| **24 GB NVIDIA L4** (`sm_89`) | Plain `B=1` | `80.1 t/s` | **`101.1 t/s`** | **`1.26x`** | -- | `gemma4-26b-24gb` |
| **32 GB RTX 5090** (`sm_120`) | Plain `B=1` | `269.4 t/s` | **`453.9 t/s`** | **`1.69x`** | `-57.0%` | `gemma4-26b-32gb` |
| **128 GB AMD Strix Halo** (`gfx1151`) | Plain / `Q4_0-MTP K=3` / `LABD` | `96.6` (P4 spec) | `73.8` / **`109.0`** / **`196.2 t/s`** | **`+12.8%..+39.8%`** | `0.634 J/tok` (LABD) | `gemma4-26b-128gb-uma` |

---

## Honest Caveats

- **Long-context speculative crossover (`~28K`):** Past `~28K` context on RTX 3090, MTP drops below plain decode because drafter KV reads outweigh acceptance. Switch to plain decode (`gemma4-26b-24gb`) for `32K - 128K` sessions.
- **Discrete GPU speculative policy:** Always keep `ORION_SPEC_CONF_DYNK=0` (`--no-spec-draft-conf-dynk`) on discrete GPUs (`conf_dynk=ON` forces full-vocab `top_k_softmax` + PCIe D2H, losing `-11.1%`).
- **Batch size:** Keep `-ub 1024` on `sm_86` (`-ub 2048` triggers a `-13%` cliff on Gemma-4-26B).

---

## Launch Commands

### 1-Command Docker (Plain `279 - 454 t/s`)

```bash
docker run --rm --gpus all -p 8080:8080 --ulimit memlock=-1 \
  -v "$PWD/models:/models:ro" \
  ghcr.io/scientist42-lab/rooflab-llamacpp:cuda \
  /models/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf
```

### Lossless `MTP K=6` (`384 t/s` RTX 3090 / `429 t/s` RTX 4090)

```bash
hf download Scientist42/gemma-4-26B-A4B-it-mtp-dpace-Q4_0-GGUF \
  mtp-gemma-4-26B-A4B-it-w5-dpace-Q4_0.gguf --local-dir ./models

docker run --rm --gpus all -p 8080:8080 --ulimit memlock=-1 \
  -v "$PWD/models:/models:ro" \
  ghcr.io/scientist42-lab/rooflab-llamacpp:cuda \
  serve --recipe gemma4-26b-24gb-mtp \
    /models/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf \
    --draft /models/mtp-gemma-4-26B-A4B-it-w5-dpace-Q4_0.gguf
```
