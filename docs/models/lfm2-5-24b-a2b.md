# LFM2.5-24B-A2B (`lfm2moe`)

Official weights: `LiquidAI/LFM2.5-24B-A2B` (`QAD-Q4_0`, `12.8 GiB`).

- **Architecture:** Hybrid ShortConv + Full Attention + sparse MoE (`2` active experts/token). Exact per-layer KV footprint is only **`340 MiB` at 32K `Q8_0`**, fitting comfortably on `16 GB` GPUs as well as `24 GB` GPUs.
- **Config file:** [configs/models/lfm2-5-24b-a2b.ini](../../configs/models/lfm2-5-24b-a2b.ini)
- **Built-in recipes:** `lfm25-24b-16gb`, `lfm25-24b-24gb`

---

## Verified RTX 3090 Benchmarks (`QAD-Q4_0`, `VmSwap = 0 kB`, `0%` Quality Loss)

| Mode | Stock `llama.cpp` | `rooflab` (`v0.6.2`) | Gain | Energy (`J/tok` NVML) | Parity Proof |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Plain `B=1` (`Q8_0` KV) | `275.0 t/s` | **`391.7 t/s`** (`65.0%` STREAM) | **`1.425x`** | **`-34.8%`** (`0.937 -> 0.611`) | `564`-prompt `117 -> 121/564` (`+0.71pp`) |
| Plain `B=1` (`F16` KV) | `328.0 t/s` | **`397.5 t/s`** (`pp512 8,747`) | -- | -- | `104` graph ops |
| Multi-slot `-np 4` (`32K`) | -- | **`418.7 t/s` agg** (`14.3 GiB` VRAM) | -- | -- | `0` swap |

---

## Launch Commands

```bash
# 1-command Docker (16 GB or 24 GB GPU, includes zero-VRAM N-Gram speculation)
docker run --rm --gpus all -p 8080:8080 --ulimit memlock=-1 \
  -v "$PWD/models:/models:ro" \
  ghcr.io/scientist42-lab/rooflab-llamacpp:cuda \
  serve --recipe lfm25-24b-24gb /models/LFM2.5-24B-A2B-QAD-Q4_0.gguf
```
