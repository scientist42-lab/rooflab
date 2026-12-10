# Qwen3.6-35B-A3B (`qwen35moe`)

Official weights: `Qwen/Qwen3.6-35B-A3B` (Alibaba Qwen, Unsloth `UD-IQ4_XS` / `UD-Q4_K_S` / `UD-Q5_K_XL`).

- **Architecture:** Hybrid Gated DeltaNet + Full Attention + 256 routed experts (8 active).
- **Config file:** [configs/models/qwen3-6-35b-a3b.ini](../../configs/models/qwen3-6-35b-a3b.ini)
- **Built-in recipes:** `qwen36-35b-24gb`, `qwen36-35b-24gb-dflash`, `qwen36-35b-128gb-uma`

---

## Verified Benchmarks (`Q8_0` KV, `VmSwap = 0 kB`, `0%` Quality Loss)

| Hardware / Tier | Quant / Mode | Stock `llama.cpp` | `rooflab` (`v0.6.2`) | Gain | Energy (`J/tok`) | Recipe ID |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **24 GB RTX 3090** (`sm_86`, 300 W) | `UD-IQ4_XS` Plain `B=1` | `142.5 t/s` | **`219.8 t/s`** | **`1.542x`** | `-36.8%` | `qwen36-35b-24gb` |
| **24 GB RTX 3090** (`sm_86`, 300 W) | `UD-IQ4_XS` + `DFlash2` | `168.3 t/s` | **`273.4 t/s`** | **`1.625x`** | `-41.1%` | `qwen36-35b-24gb-dflash` |
| **32 GB RTX 5090** (`sm_120`) | `UD-Q5_K_XL` Plain `64K` | -- | Full GPU residency | -- | -- | `qwen36-35b-32gb` (`.ini`) |
| **128 GB AMD Strix Halo** (`gfx1151`) | `UD-Q5_K_XL` Plain / `MTP K=3` / `LABD` | `81.8` (P4 spec) | `57.9` / **`104.4`** / **`132.5 t/s`** | **`+27.6%`** Cold (`6/6`) | `-6.8%` socket (`1.153 J/tok`) | `qwen36-35b-128gb-uma` |

---

## Key Rules & Launch Commands

- Keep `-ub 1024` (`-ub 2048` loses `-13%` on `sm_86` sparse MoE).
- Keep `--spec-draft-n-max 3` on sparse MoE (`K=5..9` inflates unique experts `E_unique(B)` per verify step).
- On AMD Strix Halo (`128 GB UMA`), `--no-mmap` is mandatory.

```bash
# 1-command Docker (Plain 219.8 t/s on RTX 3090)
docker run --rm --gpus all -p 8080:8080 --ulimit memlock=-1 \
  -v "$PWD/models:/models:ro" \
  ghcr.io/scientist42-lab/rooflab-llamacpp:cuda \
  serve --recipe qwen36-35b-24gb /models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf

# With DFlash2 lossless drafter (273.4 t/s on RTX 3090)
docker run --rm --gpus all -p 8080:8080 --ulimit memlock=-1 \
  -v "$PWD/models:/models:ro" \
  ghcr.io/scientist42-lab/rooflab-llamacpp:cuda \
  serve --recipe qwen36-35b-24gb-dflash \
    /models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf \
    --draft /models/Qwen3.6-35B-A3B-DFlash2-Q4_K_M.gguf
```
