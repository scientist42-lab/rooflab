# Model Recipes & Hardware Playbooks (Standard GGUF)

Sober, measurement-backed launch guides for standard `.gguf` models across `16 GB`, `24 GB`, `32 GB`, and `128 GB UMA` systems (`NVIDIA CUDA sm_80..120`, `AMD Strix Halo gfx1151`, and `Apple Silicon`). Unlike proprietary engine formats, every recipe below runs directly on upstream GGUFs with zero re-quantization and `0%` quality loss.

List all built-in recipes directly from the CLI:

```bash
rooflab run --list-recipes
```

---

## Model Index

| Model | Architecture | Primary Quant (24 GB) | RTX 3090 Plain / Spec (`t/s`) | Strix Halo 128 GB (`t/s`) | Config File | Guide |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| **`Qwen4-35B-A3B`** | `qwen4exp` (30 GDN + 10 QSA + PLE + 1L-MTP) | `UD-IQ4_XS` (`19.3 GiB` VRAM w/ lazy PLE) | `128.3 -> 147.1` *(stock K=1)* / `v0.7.0` in progress | `Q8_K_XL` + `BF16` PLE | [qwen4-35b-a3b.ini](../../configs/models/qwen4-35b-a3b.ini) | [qwen4-35b-a3b.md](qwen4-35b-a3b.md) |
| **`Gemma-4-26B-A4B`** | `gemma4` MoE (SWA + shared KV) | `UD-Q4_K_XL` (`13.3 GiB`) | **`279.3`** / **`384.2`** (`MTP K=6`) | `73.8` / **`109.0`** (`196.2` LABD) | [gemma-4-26b-a4b.ini](../../configs/models/gemma-4-26b-a4b.ini) | [gemma-4-26b-a4b.md](gemma-4-26b-a4b.md) |
| **`Qwen3.6-35B-A3B`** | `qwen35moe` (GDN + 256E/8A) | `UD-IQ4_XS` (`16.9 GiB`) | **`219.8`** / **`273.4`** (`DFlash2`) | `57.9` / **`104.4`** (`132.5` LABD) | [qwen3-6-35b-a3b.ini](../../configs/models/qwen3-6-35b-a3b.ini) | [qwen3-6-35b-a3b.md](qwen3-6-35b-a3b.md) |
| **`Qwen3.8-27B`** | `qwen35` Dense GDN + 1L-MTP | `UD-Q4_K_XL` (`16.7 GiB`) | **`46.3`** / **`100.5`** (`MTP K=6`) | `12.2` / **`35.5`** (`56.0` LABD) | [qwen3-8-27b.ini](../../configs/models/qwen3-8-27b.ini) | [qwen3-8-27b.md](qwen3-8-27b.md) |
| **`Inkling-2-Mini-48L`** | `inkling2_loop` (24B x 2 passes) | `UD-IQ4_XS` (`14.9 GiB`) | **`133.6`** (`138.8` F16 KV) | `Q8_K_XL` 128K | [inkling-2-mini.ini](../../configs/models/inkling-2-mini.ini) | [inkling-2-mini.md](inkling-2-mini.md) |
| **`LFM2.5-24B-A2B`** | `lfm2moe` (ShortConv + MoE) | `QAD-Q4_0` (`12.8 GiB`) | **`391.7`** (`397.5` F16 KV) | `QAD-Q4_0` 64K | [lfm2-5-24b-a2b.ini](../../configs/models/lfm2-5-24b-a2b.ini) | [lfm2-5-24b-a2b.md](lfm2-5-24b-a2b.md) |
| **`Chandra-OCR-2`** | VLM OCR (`llama.cpp` + `vLLM`/`SGLang`) | `Q8_0` GGUF / `BF16`+`MMFlash v3` | `7,927.6 pp1024` / **`440 t/s`** (`vLLM`) | -- | [chandra-ocr-2.ini](../../configs/models/chandra-ocr-2.ini) | [chandra-ocr-2.md](chandra-ocr-2.md) |

---

## Universal Quickstart Patterns

1. **Docker (NVIDIA CUDA `sm_80..120`, zero compiling):** See [docs/DOCKER.md](../DOCKER.md).
2. **CLI Auto-Planner (any backend, `<0.1s` header inspection):**
   ```bash
   rooflab cmd /path/to/model.gguf
   rooflab run --recipe gemma4-26b-24gb /path/to/model.gguf --exec
   ```
3. **Config File Mode (`llama.cpp` `.ini` compatible):**
   ```bash
   rooflab cmd --config configs/models/qwen4-35b-a3b.ini --section qwen4-35b-24gb /path/to/model.gguf
   ```
4. **Full Multi-GPU & Strix Halo Audit Tables:** [docs/BENCHMARKS.md](../BENCHMARKS.md) and [STRIX_HALO_AUDIT_REPORT.md](../../STRIX_HALO_AUDIT_REPORT.md).
