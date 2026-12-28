<p align="left">
  <img src="https://raw.githubusercontent.com/scientist42-lab/rooflab/main/assets/brand/rooflab_logo.svg" alt="rooflab logo" width="56" />
</p>

# rooflab

[![PyPI: v0.7.0](assets/badges/pypi.svg)](https://pypi.org/project/rooflab/)
[![CI](https://github.com/scientist42-lab/rooflab/actions/workflows/ci.yml/badge.svg)](https://github.com/scientist42-lab/rooflab/actions/workflows/ci.yml)
[![Release: v0.7.0](assets/badges/release.svg)](https://github.com/scientist42-lab/rooflab/releases/latest)
[![License: MIT](assets/badges/license.svg)](LICENSE)

Find out in 5 seconds if your GPU is leaving 20-50% of its local LLM inference speed on the table (NVIDIA P2 clock clamps, PCIe downgrades, host swap, AMD TTM caps, Apple wired memory limits), and measure exact hardware rooflines, `J/tok` energy, and counterbalanced A/B speedups with zero third-party dependencies.

```bash
# Try immediately with zero install (Python 3.10+, Linux / macOS / Windows)
uvx rooflab doctor
uvx rooflab fit --profile auto

# Or install permanently from PyPI (0 dependencies)
pip install rooflab
```

Works across `llama.cpp`, `vLLM`, `SGLang`, `Ollama`, `MLX`, and any OpenAI-compatible HTTP server on NVIDIA CUDA, AMD ROCm / Vulkan (including Strix Halo UMA), Apple Silicon (Metal / MLX), and x86/ARM CPUs, paired with an optional 0-spill CUDA kernel patchset for `llama.cpp`. The core tooling (`doctor`, `probe`, `cuda-bench layer-probe`, `sass-audit`, `stats ab`, `card`, `ledger`) also works for general GPU/CPU performance workloads and keeps disproven ideas documented next to the wins.

> **Work in progress & collaborators welcome:** `rooflab` is under active development, and I rely on help, ideas, corrections, feedback, and real-world hardware measurements or tests from others. Collaborators and PRs are very welcome: run `uvx rooflab probe --detect-only --submit-url` to add your GPU/APU/Mac to the [Verified Hardware Matrix](docs/HARDWARE_MATRIX.md) in 10 seconds, join the [status & ideas thread (#5)](https://github.com/scientist42-lab/rooflab/discussions/5), open an [issue](https://github.com/scientist42-lab/rooflab/issues), or check [CONTRIBUTING.md](CONTRIBUTING.md).

![RTX 3090 Stock llama.cpp vs rooflab + Measured Physical Decode Limits](https://raw.githubusercontent.com/scientist42-lab/rooflab/main/assets/figures/01_rtx3090_speedups_v063.png)

---

## Quickstart

### 1. Engine-agnostic Python CLI (zero dependencies, Python 3.10+)

Works across `llama.cpp`, `vLLM`, `SGLang`, `Ollama`, `MLX`, and any OpenAI-compatible endpoint (`pip install rooflab` installs zero third-party packages).

```bash
pip install rooflab
# or run without installing: uvx rooflab doctor

# 1. Any GPU/CPU workload: scan OS/hardware traps (P2, PCIe, ReBAR, TTM, swap)
rooflab doctor

# 2. Probe host silicon and run counterbalanced A/B statistics
rooflab probe --detect-only
rooflab stats ab \
  --off 100.1,99.8,100.4,100.0,99.9,100.2 \
  --on 114.2,113.8,114.5,114.1,113.9,114.3 \
  --orders AB,BA,AB,BA,AB,BA --md

# 3. Any engine (llama.cpp, vLLM, SGLang, Ollama, MLX): fit, bench & proof card
rooflab fit --profile auto
rooflab fit --hf hf://Qwen/Qwen3-32B --profile rtx3090 --engine vllm
rooflab bench-api --url http://127.0.0.1:8000/v1 \
  --concurrency 1,2,4 --cache-mode cold --out api_run.json
rooflab card api_run.json --md --out scorecard.md

# 4. Local GGUF inspection (<0.1s, 0 MiB VRAM) & realtime limits (--web UI)
rooflab cmd /path/to/model.gguf
rooflab live --demo --once
```

Example terminal output (`rooflab live --demo --once --no-color`):

```text
╭──────────────────────────────────────────────────────────────────────╮
│ ROOFLAB LIVE [DEMO] | llamacpp | gemma4-26b-a4b-q4km-mtp | t=0s      │
├──────────────────────────────────────────────────────────────────────┤
│ [Stage 1] Hardware Roofs | 71C 29.2W [RAPL] [OK]                     │
│  VRAM [█████░░░]   62% | PCIe [█░░░░░░░]   18% 2.35G [NVML]          │
│  DDR4 [███████░]   89% [IMC] 32.7/36.7G | GPU: 74% CPU: 82%          │
│ [Stage 2] Memory Layout                                              │
│  VRAM 3680/4031M (91%) | KV 34% | MoE Hit 87.0% | Swap: 0kB OK       │
│ [Stage 3] Block Workload (MB/tok & Ideal -> Real ms)                 │
│  3a MoE CPU [████░░░]   658MB/t | 17.9->20.1ms (58%) [MODELED]       │
│  3b Attn+KV [█░░░░░░]   372MB/t |  4.5-> 7.3ms (21%) [MODELED]       │
│ [Stage 6] Measured Reality & Residual                                │
│  28.8/33.4 t/s (86.2%) | PP 148 | ITL 34.7/37.1/38.6ms | 1.01J/t     │
├──────────────────────────────────────────────────────────────────────┤
│ BOTTLENECK [DDR4_MOE_LIMIT]: Host DDR4 bandwidth near limit (89.0%   │
│                              util, 28.8/33.4 t/s)                    │
╰──────────────────────────────────────────────────────────────────────╯
```

### 2. Optional `llama.cpp` CUDA kernel stack (Docker or Linux binary, `sm_80` to `sm_120`)

On top of the engine-agnostic CLI, `rooflab` ships verified 0-spill CUDA kernels for RTX 3000/4000/5000, L4, A100, and H100 as a **1-command Docker image**, a prebuilt Linux tarball, or a 4-command source build. Same standard `.gguf` files, no proprietary format conversion, audited with fixed-text logit KLD and paired non-inferiority testing (e.g. `Gemma-4-26B` RTX 3090 `Q8_0` KV: no measurable accuracy loss on 400 prompts, paired 95% CI `[-0.60, +1.10]` pp; see [docs/MEASUREMENT_RIGOR_V2.md](docs/MEASUREMENT_RIGOR_V2.md) and [docs/V07_RELEASE_GATE_REPORT_RTX3090.md](docs/V07_RELEASE_GATE_REPORT_RTX3090.md)).

**Option A -- 1-Command Docker (GHCR, zero compiling):**

```bash
docker run --rm --gpus all -p 8080:8080 --ulimit memlock=-1 \
  -v "$PWD/models:/models:ro" -v rooflab-cache:/cache \
  ghcr.io/scientist42-lab/rooflab-llamacpp:cuda \
  /models/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf
```

*(See [docs/DOCKER.md](docs/DOCKER.md) for recipes, `--ple` engram overrides, multi-GPU pinning, and Docker Compose.)*

**Option B -- Prebuilt Linux Binary Tarball:**

```bash
TARBALL="rooflab-llamacpp-v0.6.2-linux-x86_64-cuda-sm80-120.tar.gz"
curl -fsSL -O \
  "https://github.com/scientist42-lab/rooflab/releases/download/v0.6.2/$TARBALL"
tar -xzf "$TARBALL" && cd "${TARBALL%.tar.gz}"
rooflab run --recipe gemma4-26b-24gb /path/to/model.gguf --bin ./llama-server --exec
```

Build from source instead:

```bash
git clone https://github.com/ggml-org/llama.cpp
git -C llama.cpp checkout e300919cc704ddde3a8a8346a8714f57eeeee71b
bash scripts/apply_patches.sh ./llama.cpp
bash scripts/build_cuda.sh ./llama.cpp
```

See [docs/models/README.md](docs/models/README.md) (`16 / 24 / 32 / 128 GB` model recipes & `configs/models/`), [docs/RTX3090_PRESETS.md](docs/RTX3090_PRESETS.md), and [docs/ROLLBACK_AND_RELEASE_RUNBOOK.md](docs/ROLLBACK_AND_RELEASE_RUNBOOK.md) for runtime kill-switches and rollback.

---

## Hardware & Backend Support

| Hardware / Backend | What Works Today | Custom Kernels |
| :--- | :--- | :--- |
| **NVIDIA (CUDA)** | Full CLI (`doctor`, `fit`, `probe`, `bench-api`, `live`, `ocr-bench`) across `sm_61` to `sm_120` | Shipped (`0`-spill `llama.cpp` kernels + prebuilt Linux binary `sm_80..120`) |
| **AMD (ROCm HIP & Vulkan RADV)** | Full CLI + AMD SMU/DF telemetry + `ttm.pages_limit`/`--no-mmap` checks + [Strix Halo Day-1 X-Ray Kit](kits/strix_halo/README.md) (paired Vulkan vs ROCm `AB/BA`, `hwmon` `J/tok`, AMDGCN `VGPR`/`SGPR` spill audit) | [Strix Halo `gfx1151` Audit](STRIX_HALO_AUDIT_REPORT.md) (`7` verified Vulkan/ROCm/spec patches in `results/phase3..7/patches/`, `+12.8%..+27.6%` Cold vs P4 stock arm, `+3.2%..+39.8%` LABD Code-Edit) |
| **Apple Silicon (Metal / MLX)** | Full CLI (`iogpu.wired_limit_mb` checks, `fit`, `bench-api` across `MLX`, `llama.cpp`, `Ollama`; [docs/HARDWARE_GUIDES.md](docs/HARDWARE_GUIDES.md)) | Uses stock `MLX` / `llama.cpp` Metal |
| **x86 AVX2 / AMD Zen CPU + Hybrid** | Full CLI (`perf_event_open` DDR4 BW + RAPL `live` monitor, hybrid offload `fit`) | Shipped (`02_cpu_avx2_kernels.patch`, [docs/CPU_AND_LAUNCH_GUIDE.md](docs/CPU_AND_LAUNCH_GUIDE.md)) |

---

## Reference Benchmarks (1x RTX 3090, 300 W cap)

Same native GGUFs, `Q8_0` KV cache, flash attention on, 0 swap, counterbalanced `N=6 AB/BA` (`p <= 0.0312`), 0 register spills across `sm_80/86/89/90/120`. The `Graph+Host Cap / P2 DRAM` column reports both updated RTX 3090 single-token decode limits measured under compute `P2` clock clamping (`9501 MHz`, `861.5 GB/s` RO-STREAM, including `2x` R+W GDN recurrent state and excluding unused inline MTP blocks): `P2 DRAM` is the `0K`-context DRAM+state ceiling, while `Graph+Host Cap` adds measured CUDA Graph launch + host sync overhead for the current graph node count (reducible with further fusion or native PCIe x16). Green `v0.7.0 dev` diamonds in the hero chart are **work in progress** (`350 W` TDP, greedy single-suite peaks currently in testing; full `N=6 AB/BA` and public release pending, not yet shipped in the `v0.6.2` tarball/Docker image).

| Model (Official Weights) | Mode | Stock `llama.cpp` | `rooflab` (`v0.6.2`) | Gain | Graph+Host Cap / P2 DRAM | GPU Energy (`J/tok`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `Gemma-4-E2B` | Plain `UD-Q4_K_XL` | `228.4` | **`398.1`** | `1.74x` | `475` / `675` (`84%` cap) | `-42.9%` |
| `LFM2.5-24B-A2B` | Plain `Q4_0` | `275.0` | **`391.7`** | `1.42x` | `521` / `587` (`75%` cap) | `-34.8%` |
| `Gemma-4-26B-A4B` | Plain `UD-Q4_K_XL` | `158.6` | **`279.3`** | `1.76x` | `365` / `393` (`77%` cap) | `-46.0%` |
| `Gemma-4-26B-A4B` | Lossless `MTP K=6` | `150.9` *(plain `158.6`)* | **`384.2`** | `2.42x` vs best stock (`2.55x` vs Stock-MTP) | *(1.05x plain cap)* | `-61.9%` |
| `Qwen3.6-35B-A3B` | Plain / `DFlash2` | `142.5` / `168.3` | **`219.8`** / **`273.4`** | `1.54x` / `1.62x` | `275` / `329` (`80%` cap) | `-36.8%` / `-41.1%` |
| `Inkling-2-Mini-48L` | Plain `UD-IQ4_XS` | `60.1` | **`133.6`** | `2.22x` | `199` / `229` (`67%` cap) | `-54.5%` |
| `Qwen3.8-27B` | Plain / `MTP K=6` | `41.4` / `73.8` | **`46.3`** / **`100.5`** | `1.12x` / `1.36x` | `50.0` / `51.3` (`93%` sat.) | `-11.1%` / `-26.7%` |
| `Qwen4-35B-A3B` *(stock + CLI)* | `v0.6.2` CLI `K=1` (`350 W`) | `128.3` | **`147.1`** | `1.15x` | `262` / `310` (`K=1` CLI) | `-11.6%` |

Across 4 NVIDIA GPUs (plain `Gemma-4-26B` `UD-Q4_K_XL`): RTX 5090 `269 -> 454 tok/s`, RTX 4090 `195 -> 317 tok/s`, RTX 3090 `159 -> 279 tok/s`, NVIDIA L4 `80 -> 101 tok/s`. Full 9-model, 4-GPU, 11-GPU atlas, `vLLM` vs `llama.cpp` 3-way comparison, and `vLLM` OCR Pareto sweeps live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

**`v0.7.0` Quiet-Host RTX 3090 (`330 W`, `Q8_0` KV, `VmSwap = 0 KB`) 4-Phase Release Gate (`Gemma-4-26B-A4B` vs unmodified upstream `llama.cpp b12631`, calibrated `stats aa` floor `0.582%`, `N=6 AB/BA`, `p = 0.03125`):**
- **Plain:** `163.03 -> 323.10 tok/s` (`1.982x`, `-53.31%` decode `J/tok`, `STAT_WIN`)
- **Best-Stock MTP:** `206.28 -> 435.08 tok/s` (`2.109x` vs Stock-MTP / `2.673x` vs Stock-Plain `161.83 -> 432.62`, `-58.10% / -68.07%` decode `J/tok`, `STAT_WIN`)
- **3-Arm Kill-Switch Audit:** Disabling all 496 runtime switches (`Patched-OFF`) ran `-11.21%` below unmodified Stock (`144.52` vs `162.77 tok/s`, `11` extra graph reallocs), proving Arm 0 unmodified Stock is mandatory.
- **Quality & Logit Audit:** Fixed-text KLD (`0.0814`, `91.28%` top-1) sits inside unmodified Stock's `-ub 256` tiling noise floor (`0.0804`, `90.78%`); confirmatory `N = 400` paired non-inferiority (`margin = 1.0 pp`, `--strict`) passes `4/4` (`Patched-ON MTP vs Stock-MTP`: no measurable accuracy loss on 400 prompts, paired 95% CI `[-0.60, +1.10]` pp, `76.75%` exact text vs `74.25%` Stock-vs-Stock `-ub 16`). Full audit: [docs/V07_RELEASE_GATE_REPORT_RTX3090.md](docs/V07_RELEASE_GATE_REPORT_RTX3090.md) & [docs/MEASUREMENT_RIGOR_V2.md](docs/MEASUREMENT_RIGOR_V2.md).

**AMD Strix Halo (`gfx1151`, 128 GiB LPDDR5X-8000 UMA):** Measured `237.5 GB/s` DRAM read peak (`222.6-237.5 GB/s` over `64-128 MiB`, `92.8%` of `256 GB/s` theor.) via native AMD SMU/DF telemetry and HIP Layer-0 probes; `7` verified Vulkan/ROCm/speculative patches plus `Q4_0` MTP draft quantization reach Cold `Qwen3.6-35B` (`MTP K=3` + calibrated `40K d2t` + `iq3_xxs`) `104.4 tok/s` (`+27.6%`, `-6.8%` socket `J/tok` vs P4 stock arm `1.238 -> 1.153`), `Qwen3.8-27B` (`DFlash2 K=6`) `35.5 tok/s` (`+15.4%`, `-3.8% J/tok`), and `Gemma-4-26B` (`Q4_0-MTP K=3` + `iq3_xxs`) `109.0 tok/s` (`+12.8%`, `+6.4%` socket `J/tok`), plus Phase 7B LABD Code-Edit/Refactor (`n=192`) hits **`196.2 tok/s`** (`+39.8%`, `0.634 J/tok`) on `Gemma-4-26B`, **`132.5 tok/s`** (`+7.3%`) on `Qwen3.6-35B`, and **`56.0 tok/s`** (`+3.2%`) on `Qwen3.8-27B` with no significant Cold change (`3/3 EXACT_MATCH`). See [STRIX_HALO_AUDIT_REPORT.md](STRIX_HALO_AUDIT_REPORT.md) and the [APU Architecture Diagram](assets/figures/fig_strix_halo_apu_architecture.png).

---

## Honest Caveats & What Did Not Work

- **Ceilings evolve with better measurements, but physical limits are real:** `rooflab`'s rooflines and cost models are continuously refined as we measure more deeply and learn more about each GPU and model architecture (for example, separating read-only vs read+write bandwidth, active P2 clock clamping, looped passes, and KV/launch floors). Revising an estimated limit when measurements reveal missing terms does not mean hardware has no limits: every device still has hard physical bandwidth, clock, and latency ceilings for plain single-token decode.
- **Power numbers above are NVIDIA GPU board only (NVML):** They cover GPU + VRAM + VRMs and exclude roughly 40 to 80 W of host CPU, RAM, and PSU wall power. Main RTX 3090 runs used a 300 W cap; long-context runs (`158.6 tok/s` at 64K / `120.4 tok/s` at 128K on Gemma-4-26B in `16.1 GiB` VRAM) used 350 W stock TDP. Strix Halo `J/tok` figures measure total APU socket power (`~106-143 W`) and should not be compared directly against discrete NVML GPU-board `J/tok`.
- **Long-context speculative crossover:** Past roughly 28K context on Gemma-4-26B, speculative MTP drops below plain decode because the drafter reads too much KV cache (even though acceptance stays at `3.20` at 55.8K). Use plain decode for long context right now.
- **Failed experiments stay on record:** See [patches/MANIFEST.md](patches/MANIFEST.md) and `rooflab falsifications` for reverted paths (for example, a monolithic LFM2.5 megakernel that regressed `-1.23%` inside CUDA Graph, and exact Cauchy-Schwarz `lm_head` pruning that skipped `< 1.6%` of rows on real Gemma-4 hidden states).
- **Model provenance:** Official weights (`Google`, `Alibaba Qwen`, `LiquidAI`) are kept separate from community distills (`empero-ai`) in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

---

## Documentation

- [docs/DOCKER.md](docs/DOCKER.md) - 1-command GHCR CUDA container (`ghcr.io/scientist42-lab/rooflab-llamacpp:cuda`), Compose, and local SHA-256 build
- [docs/models/README.md](docs/models/README.md) - Per-model recipes (`16 / 24 / 32 / 128 GB`) and `.ini` configs (`configs/models/`) for `Qwen4-35B`, `Gemma-4-26B`, `Qwen3.6-35B`, `Qwen3.8-27B`, `Inkling-2-Mini`, `LFM2.5-24B`, and `Chandra-OCR-2`
- [STRIX_HALO_AUDIT_REPORT.md](STRIX_HALO_AUDIT_REPORT.md) - AMD Strix Halo (`gfx1151`, 128 GiB UMA) Layer-0 telemetry, Vulkan vs ROCm audit, and Phase 0-7B verified benchmarks
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) - Full 9-model, 4-GPU, 11-GPU atlas, `vLLM` comparison, parity proofs, and methodology
- [docs/MEASUREMENT_RIGOR_V2.md](docs/MEASUREMENT_RIGOR_V2.md) - `v0.7.0` fair-comparison and experimental-design specification (`#1..#17`)
- [docs/V07_RELEASE_GATE_REPORT_RTX3090.md](docs/V07_RELEASE_GATE_REPORT_RTX3090.md) - 4-phase quiet-host RTX 3090 (`330 W`) release gate (`3`-arm AB/BA, fixed-text KLD, `N=400` paired non-inferiority)
- [docs/HARDWARE_MATRIX.md](docs/HARDWARE_MATRIX.md) - Verified measured GPU/APU roofline matrix + 1-command community submission (`rooflab probe --detect-only --submit-url`)
- [docs/BUNDLE_SCHEMA.md](docs/BUNDLE_SCHEMA.md) - Standardized, forward-extensible `rooflab_bundle_v1` measurement bundle format (`rooflab bundle collect --out my_host.json`, `validate`, `compare`, tidy CSV/JSONL export, and `atlas_bundle_v1` interop)
- [docs/CLI_REFERENCE.md](docs/CLI_REFERENCE.md) - Full CLI reference (`cmd`, `run`, `fit`, `doctor`, `probe`, `bundle`, `live`, `xray`, `stats ab`, `bench-api`)
- [docs/RTX3090_PRESETS.md](docs/RTX3090_PRESETS.md) - Ready-to-run `llama-server` presets & pre-flight checks
- [docs/HARDWARE_GUIDES.md](docs/HARDWARE_GUIDES.md) - Playbooks for RTX 3090, AMD Strix Halo, Apple Silicon, and 4-8 GiB hybrid laptops
- [docs/DRAFTERS.md](docs/DRAFTERS.md) - Lossless speculative drafters on Hugging Face (`Gemma-4-26B` balanced 65K, `Qwen4-35B` full-256 `1.3 GiB`, `Chandra-OCR-2` MMFlash v4/v3 & native MTP)
- [patches/MANIFEST.md](patches/MANIFEST.md) - All 43 standalone `llama.cpp` patches with SHA-256 digests and kill-switches
- [docs/INDEX.md](docs/INDEX.md) - Complete documentation map, ADRs (`docs/decisions/`), and Python API ([docs/PYTHON_API.md](docs/PYTHON_API.md))
- [CHANGELOG.md](CHANGELOG.md) - Release history (`v0.1.0` to `v0.7.0`)

---

## Local Verification

```bash
python3 -B -m unittest discover -s tests -q
python3 -B scripts/repo_integrity_check.py .
python3 -B scripts/privacy_audit.py .
```

## Feedback, Contributing & License

- **Feedback & Feature Requests:** Feedback, corrections, real hardware measurements, and improvement ideas are always welcome. Feel free to open an [issue](https://github.com/scientist42-lab/rooflab/issues), start a [discussion](https://github.com/scientist42-lab/rooflab/discussions), or reach out via [@scientist42lab](https://x.com/scientist42lab) if a roofline looks off or you want support for another GPU, engine, or workload.
- **Contributing & Security:** See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), or open a [Bug Report](.github/ISSUE_TEMPLATE/bug_report.yml) / [Hardware Profile Request](.github/ISSUE_TEMPLATE/hardware_profile.yml).
- **License:** MIT License. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **Support Open Compute:** [ko-fi.com/scientist42](https://ko-fi.com/scientist42).
