# Qwen3.8-27B (`qwen35` Dense)

Official weights: `Qwen/Qwen3.8-27B` (Alibaba Qwen, Unsloth `UD-Q4_K_XL`, `16.7 GiB` active weights/token + built-in inline 1L-MTP).

- **Architecture:** Dense Gated DeltaNet + Full Attention hybrid (`qwen35`). Because dense 27B weights saturate `85-94%` of raw GPU STREAM bandwidth at `B=1`, **lossless inline MTP (`K=6`) or `DFlash2` is the primary lever** (`2.1x - 2.9x` over plain decode).
- **Config file:** [configs/models/qwen3-8-27b.ini](../../configs/models/qwen3-8-27b.ini)
- **Built-in recipes:** `qwen38-27b-24gb`, `qwen38-27b-128gb-uma`

---

## Verified Benchmarks (`UD-Q4_K_XL`, `Q8_0` KV, `564`-Prompt Parity `402/564 vs 402/564` `+0.00pp`)

| Hardware / Tier | Mode | Stock `llama.cpp` | `rooflab` (`v0.6.2`) | Gain | `% STREAM` / Energy | Recipe ID |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **24 GB RTX 3090** (`sm_86`, 300 W) | Plain `B=1` | `41.4 t/s` | **`46.3 t/s`** (`46.5` `-cts f16`) | `1.120x` | `88.2%` STREAM (`-11.1% J/tok`) | `qwen38-27b-24gb` |
| **24 GB RTX 3090** (`sm_86`, 300 W) | Inline `MTP K=6` (`d2t`) | `73.8 t/s` | **`100.5 t/s`** (`137.7` edit) | **`1.362x`** (`2.43x` vs plain) | `-26.7% J/tok` | `qwen38-27b-24gb` |
| **24 GB RTX 4090** (`sm_89`) | Plain / Inline `MTP K=6` | -- | **`51.8`** / **`107.6` cold (`153.3` hot)** | `92.7%` STREAM | Beats `0.8B` external draft by `+54.2%` | `qwen38-27b-24gb` |
| **24 GB NVIDIA L4** (`sm_89`) | Plain `B=1` | -- | **`14.4 t/s`** | `93.9%` STREAM | -- | `qwen38-27b-24gb` |
| **32 GB RTX 5090** (`sm_120`) | Plain `B=1` | -- | **`82.2 t/s`** | `84.7%` STREAM | -- | `qwen38-27b-32gb` (`.ini`) |
| **128 GB AMD Strix Halo** (`gfx1151`) | Plain / `DFlash2 K=6` / `LABD` | `30.8` (P4 spec) | `12.2` / **`35.5`** / **`56.0 t/s`** | **`+15.4%`** Cold | `-3.8%` socket (`4.024 J/tok`) | `qwen38-27b-128gb-uma` |

---

## Critical Discrete-GPU Rule

Always set **`ORION_SPEC_CONF_DYNK=0`** (built into `rooflab v0.6.2` default and `qwen38-27b-24gb` recipe). Enabling confidence-gated dynamic K on full-GPU `Qwen3.8-27B` triggers a `+75.5%` slowdown via full-vocab `top_k_softmax` + PCIe D2H.

```bash
# 1-command Docker (100.5 t/s RTX 3090 / 107.6 t/s RTX 4090 with built-in 1L-MTP)
docker run --rm --gpus all -p 8080:8080 --ulimit memlock=-1 \
  -v "$PWD/models:/models:ro" \
  ghcr.io/scientist42-lab/rooflab-llamacpp:cuda \
  serve --recipe qwen38-27b-24gb /models/Qwen3.8-27B-UD-Q4_K_XL.gguf
```
