# Turnkey CUDA Docker Image (`ghcr.io/scientist42-lab/rooflab-llamacpp`)

Run `rooflab`'s verified `0`-spill `llama.cpp` CUDA stack (`sm_80` to `sm_120`: RTX 3090, RTX 4090, RTX 5090, L4, A100, H100, H200, RTX PRO 6000) in **one command** on standard `.gguf` files -- no compiling, no CUDA Toolkit installation inside the host, and no proprietary model conversion format.

- **Image:** `ghcr.io/scientist42-lab/rooflab-llamacpp:cuda` (pinned release tags: `:cuda-v0.6.2`, `:v0.6.2`, `:latest`)
- **What is inside:**
  - Prebuilt portable `llama-server` (with embedded WebUI), `llama-cli`, and `llama-bench` (`sm_80/86/89/90/120`, `0` register spills, `x86-64-v3`, `$ORIGIN` RPATH, bundled CUDA `12.8.93` runtime + cuBLAS)
  - Zero-dependency `rooflab` Python CLI (`rooflab run`, `cmd`, `fit`, `doctor`, `live`, `stats`, `bench-api`)
  - Built-in hardware & model launch configs mounted at `/etc/rooflab/configs`
- **Host requirement:** Linux x86_64 with an NVIDIA driver supporting CUDA 12.8+ and NVIDIA Container Toolkit (`--gpus all`).

---

## 1-Command Quickstart (Standard GGUF)

Download any standard GGUF (for example `Gemma-4-26B-A4B`, `Qwen4-35B-A3B`, `Qwen3.6-35B-A3B`, `Qwen3.8-27B`, `LFM2.5-24B-A2B`, or `Inkling-2-Mini`) into `./models`, then start an OpenAI-compatible server on `http://localhost:8080/v1` + WebUI on `http://localhost:8080`:

```bash
docker run --rm --gpus all -p 8080:8080 --ulimit memlock=-1 \
  -v "$PWD/models:/models:ro" -v rooflab-cache:/cache \
  ghcr.io/scientist42-lab/rooflab-llamacpp:cuda \
  /models/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf
```

Passing a `.gguf` path (or `serve /models/...`) runs `rooflab run --host 0.0.0.0 --port 8080 --exec`:
1. Inspects the GGUF header in `< 0.1s` (`0 MiB` VRAM).
2. Detects the container GPU architecture and usable VRAM.
3. Automatically enables `-fa on`, `-ctk q8_0 -ctv q8_0`, `--backend-sampling`, `--lazy-mode auto` (for PLE models like `Qwen4-35B-A3B`), `--spec-draft-n-max 1` (for inline 1L-MTP models), and `ORION_DISABLE_R2_SM86=1` (on `sm_86`).

> **Security Note (`0.0.0.0:8080` without auth):** `llama-server` does not enable API authentication by default. For local workstation use, bind the published port strictly to localhost (`-p 127.0.0.1:8080:8080`) or pass `--host 127.0.0.1`. If exposing beyond localhost, pass `--api-key <secret>` or terminate TLS + auth behind a reverse proxy.

Test the running OpenAI-compatible endpoint:

```bash
curl -s http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local",
    "messages": [{"role": "user", "content": "Explain GPU memory bandwidth roofline in two sentences."}]
  }'
```

---

## Common Invocation Modes

### 1. Turnkey `serve` with Recipe or Custom Context / PLE Shard

```bash
# Override context length or pass a recipe
docker run --rm --gpus all -p 8080:8080 --ulimit memlock=-1 \
  -v "$PWD/models:/models:ro" \
  ghcr.io/scientist42-lab/rooflab-llamacpp:cuda \
  serve /models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ctx 32768

# Optional higher-precision Q8_0 or BF16 n-gram/PLE table shard (0 extra VRAM)
docker run --rm --gpus all -p 8080:8080 --ulimit memlock=-1 \
  -v "$PWD/models:/models:ro" \
  ghcr.io/scientist42-lab/rooflab-llamacpp:cuda \
  serve /models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ple /models/Qwen4-35B-A3B-engram-Q8_0.gguf_file --ctx 32768
```

### 2. Direct `llama-server` with Built-In `--models-preset` or Custom Flags

```bash
docker run --rm --gpus all -p 8080:8080 --ulimit memlock=-1 \
  -v "$PWD/models:/models:ro" \
  ghcr.io/scientist42-lab/rooflab-llamacpp:cuda \
  llama-server \
    -m /models/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf \
    -md /models/mtp-gemma-4-26B-A4B-it-w5-dpace-Q4_0.gguf \
    -ngl 99 -ngld 99 -fa on -c 32768 -ctk q8_0 -ctv q8_0 \
    --spec-type ngram-suffix,draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0 \
    --backend-sampling --host 0.0.0.0 --port 8080
```

### 3. Single-GPU Pinning on Multi-GPU Hosts

```bash
# Pin to GPU index 1 (matches nvidia-smi PCI_BUS_ID ordering)
docker run --rm --gpus '"device=1"' -p 8080:8080 --ulimit memlock=-1 \
  -v "$PWD/models:/models:ro" \
  ghcr.io/scientist42-lab/rooflab-llamacpp:cuda \
  /models/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf
```

### 4. Benchmark or Diagnostics Inside the Container

```bash
# Hardware doctor and GGUF fit (0 MiB VRAM)
docker run --rm --gpus all -v "$PWD/models:/models:ro" \
  ghcr.io/scientist42-lab/rooflab-llamacpp:cuda \
  rooflab fit /models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf

# Raw llama-bench (automatic sm_86 R2 guard applied)
docker run --rm --gpus all -v "$PWD/models:/models:ro" \
  ghcr.io/scientist42-lab/rooflab-llamacpp:cuda \
  llama-bench -m /models/gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf -fa 1 -ctk q8_0 -ctv q8_0 -p 128 -n 128
```

### 5. Docker Compose

```bash
MODEL_FILE=gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf MODELS_DIR="$PWD/models" \
  docker compose -f docker/compose.yaml up
```

---

## Building Locally & Verifying SHA-256

The Dockerfile downloads the signed GitHub Release tarball and verifies its SHA-256 digest before extracting:

```bash
docker build -f docker/Dockerfile.cuda -t rooflab-llamacpp:cuda .
```

To build against a newer release tag (for example `v0.7.0`):

```bash
docker build -f docker/Dockerfile.cuda \
  --build-arg ROOFLAB_RELEASE_TAG=v0.7.0 \
  --build-arg ROOFLAB_TARBALL_URL=https://github.com/scientist42-lab/rooflab/releases/download/v0.7.0/rooflab-llamacpp-v0.7.0-linux-x86_64-cuda-sm80-120.tar.gz \
  --build-arg ROOFLAB_TARBALL_SHA256=<64-hex-sha256> \
  -t rooflab-llamacpp:v0.7.0 .
```

---

## Multi-Vendor Note (AMD Strix Halo & Apple Silicon)

This container targets NVIDIA CUDA (`sm_80..sm_120`). For **AMD Strix Halo (`gfx1151`, 128 GiB UMA)** use the native Vulkan RADV / ROCm HIP recipes in [docs/models/](models/README.md) and [STRIX_HALO_AUDIT_REPORT.md](../STRIX_HALO_AUDIT_REPORT.md) (remembering `--no-mmap` on Linux UMA). For **Apple Silicon (Metal / MLX)** see [docs/HARDWARE_GUIDES.md](HARDWARE_GUIDES.md).
