# AMD Strix Halo (gfx1151, 128 GiB UMA) Day-1 X-Ray Kit

Zero-bloat Day-1 hardware check, paired `N=6` `AB/BA` backend benchmark (Vulkan RADV vs ROCm HIP), power efficiency (`W`, `J/tok`, `tok/J`), speculative verify cost curve `c(B=1..8)`, AMDGCN register/spill audit, and 3-hardware publication comparison plotter for **AMD Strix Halo (`gfx1151`, 128 GiB LPDDR5X UMA)**.

Built for reproducible hardware telemetry in [`rooflab`](https://github.com/scientist42-lab/rooflab).

---

## Quick 3-Step Day-1 Flow

You can run the 1-click shell runner [`run_strix_halo_day1.sh`](run_strix_halo_day1.sh) or invoke [`strix_halo_xray.py`](strix_halo_xray.py) directly.

### Step 1: Doctor (Read-Only Hardware & Kernel Check)

Verifies `/proc/cmdline` (`amdgpu.gttsize`, `ttm.pages_limit`, `amd_iommu`), `/sys/class/drm/card*/device/` VRAM/GTT split and `hwmon` / RAPL power sensors, Vulkan RADV (`vulkaninfo`), ROCm (`rocminfo` / `rocm-smi`), `llama-bench`, and `rocobjdump`/`llvm-objdump`:

```bash
python3 -B kits/strix_halo/strix_halo_xray.py --doctor
```

> **Note (read-only):** `--doctor` never runs `sudo` and never modifies OS files. On 128 GiB Strix Halo Linux hosts still capped at the default 50% TTM limit (~64 GiB), it prints advisory GRUB kernel boot flags and reminds you to pass `--no-mmap` (`-mmp 0`) to prevent double page-cache + GTT residency.

To build Strix Halo Vulkan and ROCm backends side-by-side first, see [`configs/strix-halo-128g/build_strix_halo.sh`](../../configs/strix-halo-128g/build_strix_halo.sh).

### Step 2: Bench (`N=6` `AB/BA` + Power + `c(B=1..8)` + AMDGCN Audit)

Compares two `llama-bench` builds (default: Vulkan RADV vs ROCm HIP) on an alternating `N=6` `AB/BA/BA/AB/AB/BA` paired schedule (`stats_gate.analyze_paired_ab`), samples `hwmon` `power1_average` (with energy / RAPL fallback) during decode, sweeps speculative verify latency `c(B=1..8)` (`-p 1..8 -n 1`), and audits ROCm/AMDGCN binaries for `VGPR`, `SGPR`, and scratch spill pressure:

```bash
python3 -B kits/strix_halo/strix_halo_xray.py --bench \
  --model /path/to/Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf \
  --model-name Qwen3.6-35B \
  --bin-a ./build-strix-vk/bin/llama-bench \
  --bin-b ./build-strix-rocm/bin/llama-bench \
  --out-json ./strix_halo_day1_out/strix_halo_xray.json \
  --out-md ./strix_halo_day1_out/strix_halo_xray.md
```

Or run the entire pipeline in one command:

```bash
./kits/strix_halo/run_strix_halo_day1.sh \
  --model /path/to/Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf \
  --model-name Qwen3.6-35B \
  --bin-a ./build-strix-vk/bin/llama-bench \
  --bin-b ./build-strix-rocm/bin/llama-bench
```

### Step 3: Compare Chart (3-Hardware Okabe-Ito Showdown PNG + SVG)

Generates a 300 DPI metadata-free PNG and clean SVG (`Panel A`: Decode `tok/s` across models; `Panel B1/B2`: Energy `J/tok` and speculative verify curve `c(B=1..8)`):

```bash
python3 -B kits/strix_halo/strix_halo_xray.py \
  --compare-chart ./strix_halo_day1_out/strix_halo_xray.json \
  --out-prefix ./strix_halo_day1_out/strix_halo_comparison
```

(`matplotlib` is only required for `--compare-chart`; `--doctor`, `--bench`, and `--self-test` core telemetry have zero external dependencies beyond Python's standard library.)

---

## Verified Reference Baselines (`rooflab`)

| System | Hardware | `Gemma-4-E2B` | `Gemma-4-26B` | `LFM2.5-24B` | `Qwen3.6-35B` | `Qwen3.8-27B` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ThinkPad P52 (2018) | `sm_61` + DDR4 | `83.2` tok/s | `35.1` tok/s | `32.6` tok/s | `31.6` tok/s | - |
| RTX 3090 FE (`Slice R1`) | `sm_86` (300W), `B=1` | - | `197.9` tok/s (`MTP`) | `279.0` tok/s (`Plain`) | `206.5` tok/s (`DFlash2`) | - |
| RTX 3090 FE (`Slice R1`) | `sm_86` (300W), `-np 4` | - | `328.8` tok/s | `492.7` tok/s | `296.5` tok/s | - |
| **AMD Strix Halo** (`Vulkan RADV`, `N=6`) | `gfx1151` (128 GiB UMA), Cold (`n=128/192`) / Edit (`n=192`) | - | `73.8` Plain / **`109.0`** `MTP K=3` (**`196.2`** Edit) | - | `57.9` Plain / **`104.4`** `MTP K=3` (**`132.5`** Edit) | `12.2` Plain / **`35.5`** `DFlash2 K=6` (**`56.0`** Edit) |

See [`STRIX_HALO_AUDIT_REPORT.md`](../../STRIX_HALO_AUDIT_REPORT.md) for the complete Phase 0-7B Strix Halo hardware audit and verified patchset (`results/phase3..7/patches/`).

---

## Offline Verification

Run the fast pure-CPU self-test (<5s, zero GPU hardware required):

```bash
python3 -B -W error kits/strix_halo/strix_halo_xray.py --self-test
```

## Links

- Repository: https://github.com/scientist42-lab/rooflab
- Support independent open hardware benchmarking: https://ko-fi.com/scientist42
