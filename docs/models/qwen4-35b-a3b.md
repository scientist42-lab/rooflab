# Qwen4-35B-A3B (`qwen4exp`)

Official weights: `Qwen/Qwen4-35B-A3B` (Apache-2.0), GGUF conversions by `unsloth/Qwen4-35B-A3B-GGUF`.

- **Architecture:** 40 layers (30 Gated DeltaNet + 10 Qwen Sparse Attention), 4-stream hyper-connection residual, 256 routed experts (8 active) + shared expert, hashed per-layer n-gram embedding table (`per_layer_token_embd.weight`, `128 x 160,003,584`), and built-in inline 1-layer MTP (`blk.40.*`).
- **Config file:** [configs/models/qwen4-35b-a3b.ini](../../configs/models/qwen4-35b-a3b.ini)
- **Built-in recipes:** `qwen4-35b-16gb`, `qwen4-35b-24gb`, `qwen4-35b-32gb`, `qwen4-35b-128gb-uma`

---

## Memory Tiers & Quant Selection

| Memory Tier | Recommended Quant | Active VRAM (w/ `--lazy-mode auto`) | Host RAM for PLE Shard | Safe Context (`Q8_0` KV) | Recipe ID |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **16 GB VRAM** (`RTX 4080 / 5070 Ti`) | `UD-IQ3_S` / `UD-IQ3_XXS` | `~14.2 - 15.1 GiB` | `10.7 GiB` (`IQ4_NL`) | `16K` | `qwen4-35b-16gb` |
| **24 GB VRAM** (`RTX 3090 / 4090 / L4`) | **`UD-IQ4_XS`** | **`18.8 - 19.6 GiB`** (`0 kB` swap) | `10.7 GiB` (`IQ4_NL`) or `20.3 GiB` (`Q8_0`) | `16K - 32K` | `qwen4-35b-24gb` |
| **32 GB VRAM** (`RTX 5090`) | `UD-Q4_K_XL` / `UD-Q5_K_XL` | `~22 - 26 GiB` | `20.3 GiB` (`Q8_0`) or `38.2 GiB` (`BF16`) | `64K` | `qwen4-35b-32gb` |
| **128 GB UMA** (`AMD Strix Halo`) | `UD-Q6_K_XL` / `UD-Q8_K_XL` | Unified (`--no-mmap` required) | `38.2 GiB` (`BF16`, lossless) | `128K` | `qwen4-35b-128gb-uma` |

---

## Two High-Impact Findings (Zero Quality Loss)

### 1. Avoid the Default `--spec-draft-n-max 3` Inline MTP Trap
`llama-server` defaults to `--spec-draft-n-max 3`. On `Qwen4-35B-A3B`'s single inline MTP layer (`blk.40.*`), chaining to `K=3` triggers GDN + PLE rollback overhead that cancels the entire speculative gain (`127.8 t/s` vs `128.3 t/s` plain on stock `llama.cpp`). Setting **`--spec-draft-n-max 1`** on stock `llama.cpp` immediately jumps throughput to **`147.1 t/s` (`+14.7%`, `-11.6%` GPU `J/tok`, `82.1%` draft acceptance)**. With `v0.7.0` `SoA-MMA` MoE verify kernels, `K=2` lifts inline MTP further.

### 2. Optional Higher-Precision Engram / PLE Table (`--ple`, `0` Extra VRAM)
Shard 2 (`per_layer_token_embd.weight`) is a pure row-lookup table streamed from host RAM (`~4 KB` per token). Swapping the bundled `IQ4_NL` shard (`11.52 GB`, relative RMSE `0.0758`) for Unsloth's standalone `engram` shard improves KLD with zero extra GPU VRAM:

| Engram Shard (`unsloth/Qwen4-35B-A3B-GGUF/engram/`) | Precision | Disk / RAM Size | Relative RMSE vs BF16 | Unsloth Mean KLD (`UD-Q4_K_XL`) | Host RAM Guidance |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` | `IQ4_NL` | `11.52 GB` | `0.0758` | `0.0375` | `>= 24 GB` host RAM (default bundled) |
| `Qwen4-35B-A3B-engram-Q8_0.gguf_file` | **`Q8_0`** | `21.76 GB` | `0.0053` | **`0.0352`** *(matches BF16)* | **`>= 32 GB` host RAM (best 32 GB sweet spot)** |
| `Qwen4-35B-A3B-engram-BF16.gguf_file` | **`BF16`** | `40.96 GB` | `0.0000` | **`0.0352`** *(exact checkpoint)* | `>= 64 GB` host RAM (or `128 GB` UMA) |

---

## Verified RTX 3090 Benchmarks (`UD-IQ4_XS`, `VmSwap = 0 kB`, `Q8_0` KV)

| Stack / Regime | Mode | Throughput | Delta vs Stock Plain | VRAM | Energy (`mJ/tok` NVML) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Stock `llama.cpp` (`b12631`, 350 W) | Plain `B=1` | `128.25 t/s` | `1.00x` | `19.3 GiB` | `2,506.9` |
| Stock `llama.cpp` (`b12631`, 350 W) | Inline MTP `K=3` *(default trap)* | `127.84 t/s` | `-0.3%` | `20.1 GiB` | `2,404.5` |
| Stock `llama.cpp` (`b12631`, 350 W) | Inline MTP `K=1` (`rooflab` CLI fix) | **`147.07 t/s`** | **`+14.7%`** | `20.1 GiB` | `2,214.9` (`-11.6%`) |
| `rooflab` `v0.7.0` Research Stack (local `orion/wave95-stream-push`, live gate in [QWEN4_V070_GATE.md](../QWEN4_V070_GATE.md)) | Plain `B=1` / `MTP` / `DFlash2` | See live same-harness `N=6 AB/BA` gate | See gate report | `~19.3 - 20.5 GiB` | Verified `0` swap, `0` spills |

*(Note: `v0.6.2` prebuilt CUDA binaries ship the `v0.6.0` kernel stack; full `Qwen4-35B` CUDA hyper-connection / `SoA-MMA` / GDN super-fusion kernels target the `v0.7.0` release once the full 5-arch `sm_80..120` `ptxas` + TBO audit finishes.)*

---

## Launch Commands

### 1-Command Docker (24 GB GPU)

```bash
docker run --rm --gpus all -p 8080:8080 --ulimit memlock=-1 \
  -v "$PWD/models:/models:ro" \
  ghcr.io/scientist42-lab/rooflab-llamacpp:cuda \
  serve --recipe qwen4-35b-24gb /models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
```

### Native `rooflab run` (With Optional `Q8_0` PLE Override)

```bash
rooflab run --recipe qwen4-35b-24gb \
  /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ple /path/to/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  --bin ./llama-server --exec
```

### Direct Stock or Patched `llama-server`

```bash
ORION_DISABLE_R2_SM86=1 ./llama-server \
  -m /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  -ngl 99 -fa on -c 16384 -b 1024 -ub 1024 \
  -ctk q8_0 -ctv q8_0 --lazy-mode auto --backend-sampling \
  --spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-n-min 1 \
  --host 127.0.0.1 --port 8080
```
