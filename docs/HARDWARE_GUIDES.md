# Hardware Field Guides & Playbooks

Copy-paste-ready diagnostics, kernel/driver checklists, and engine tuning commands for the four primary hardware classes supported by `rooflab`.

> **Safety Policy:** `rooflab` probes and `rooflab doctor` run read-only with zero root privileges and **never** modify OS/kernel parameters (`TTM`, `iogpu.wired_limit_mb`, clocks, or power caps). When a system fix is needed, `rooflab` prints the exact command for you to review and run explicitly.

---

## 1. AMD Strix Halo (`gfx1151`, 128 GiB LPDDR5X-8000 UMA)

Strix Halo (`Ryzen AI Max+ 395`, `Radeon 8060S`, `40` RDNA 3.5 CUs, `32 MiB` MALL cache, `256.0 GB/s` theoretical / `237.46 GB/s` peak HIP STREAM read) runs `26B..35B` models verified below (and larger MoEs up to 112 GiB GTT) entirely in unified memory -- provided Linux TTM limits and mmap behavior are configured properly.

### Step 1: Run `rooflab doctor` and Fit Check
```bash
rooflab doctor
rooflab fit --profile strix-halo
```
`doctor` inspects `/sys/class/drm/card*/device/mem_info_{vram,gtt}_{total,used}` (supporting `card10+`), `/sys/module/ttm/parameters/pages_limit`, `/sys/module/ttm/parameters/page_pool_size`, `rocminfo`, and `vulkaninfo --summary`.

### Step 2: Fix Linux TTM/GTT Pool Limits (112 GiB GPU Pool)
If `ttm.pages_limit` is below 50% of RAM (`~64 GiB` default), large models will fail allocation even with 128 GiB installed. Set BIOS UMA Frame Buffer Size small (`512 MiB` to `4 GiB`) so CPU/OS aren't starved, unlock `/sys/firmware/acpi/platform_profile` to `performance`, and set **`ttm.pages_limit`** + **`ttm.page_pool_size`** in `/etc/default/grub` (`GRUB_CMDLINE_LINUX_DEFAULT`) to allocate ~112 GiB while leaving ~16 GiB for Linux OS + page cache:

```text
# Linux >= 6.12 (recommended: ttm.pages_limit + ttm.page_pool_size in 4 KiB pages)
ttm.pages_limit=29360128 ttm.page_pool_size=29360128

# Note: amdgpu.gttsize=114688 is LEGACY (only needed on older kernels where TTM ignores pages_limit)
```
Then regenerate GRUB (`sudo update-grub` or distro equivalent) and reboot.

### Step 3: Build & A/B Compare Vulkan RADV vs. ROCm HIP (and `-lm none` vs `mmap`)
Use the ready-to-run build script [configs/strix-halo-128g/build_strix_halo.sh](../configs/strix-halo-128g/build_strix_halo.sh) and let Tier-B probing arbitrate Vulkan vs. HIP and `-lm none` (`--no-mmap`) vs. `mmap` on your exact kernel and driver stack:

```bash
# Build both Vulkan RADV and ROCm HIP (see script for optional rocm-wmma build)
bash configs/strix-halo-128g/build_strix_halo.sh ./llama.cpp both

# Run Tier-B engine probe comparing backends and -lm none vs mmap
rooflab probe --engine \
  --llama-bench ./llama.cpp/build-strix-vk/bin/llama-bench \
  --compare-llama-bench ./llama.cpp/build-strix-rocm/bin/llama-bench \
  --model /path/to/Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf \
  --out strix_halo_tier_b.json
```

### Key Strix Halo Physics Traps
- **Always Test `-lm none` (`--no-mmap`):** On unified memory, `mmap` can trigger double residency (CPU page cache + GPU GTT bounce) and severe ROCm/Vulkan load or throughput cliffs. Both [configs/strix-halo-128g/models.ini.template](../configs/strix-halo-128g/models.ini.template) and `rooflab autopilot --profile strix-halo` default to `--no-mmap` (`no-mmap = true`).
- **32 MiB MALL Cache Knee:** Any microbenchmark with working set `< 32 MiB` measures MALL SRAM speed rather than true LPDDR5X-8000 bandwidth. `rooflab probe --engine` forces `test-backend-ops perf -o CPY` working sets `> 64 MiB` so `MEAS/B` reflects true `~215 GB/s` sustained memory bandwidth.
- **`uma_pool_alpha` Shared-Bus Contention:** Because CPU cores and the 40-CU GPU share one 256-bit memory controller, splitting a model across CPU and GPU slows *both* sides down (`uma_pool_alpha` contention factor). Keep `-ngl 99` (`FULL_UMA`) whenever the model fits inside GTT/TTM limits.

### Verified Strix Halo Audit & Patches
- Full Layer-0 telemetry (`237.46 GB/s` HIP STREAM read peak via `__builtin_nontemporal_load`, `3.04x` `32 MiB MALL` cliff at `40 MiB`, native SMU `gpu_metrics_v3_0` + `amd_df` uncore BW), Vulkan RADV vs. ROCm HIP backend audits, and Phase 0-7B `N=6 AB/BA` speculative benchmarks (`Gemma-4-26B + Q4_0-MTP K=3 iq3_xxs`: `108.95 t/s` `+12.76%` Cold / **`196.16 t/s` `+39.83%`** LABD Code-Edit; `Qwen3.6-35B + MTP K=3 cal 40K d2t + iq3_xxs`: `104.36 t/s` `+27.56%` Cold / **`132.54 t/s` `+7.30%`** LABD Code-Edit; `Qwen3.8-27B + DFlash2 K=6`: `35.52 t/s` `+15.39%` Cold / **`55.99 t/s` `+3.22%`** LABD Code-Edit on Vulkan, `31.66 t/s` `+8.19%` with `ROCm HIP P2d`) live in [STRIX_HALO_AUDIT_REPORT.md](../STRIX_HALO_AUDIT_REPORT.md), [profiles/strix_halo_v2.json](../profiles/strix_halo_v2.json), and `results/phase3..7/patches/`.

---

## 2. NVIDIA RTX 3090 (`sm_86`, 24 GiB GDDR6X)

The RTX 3090 (`82` SMs, `936.2 GB/s` peak / `~820 GB/s` sustained GDDR6X, FP16/BF16 Tensor Cores, native `__dp4a`) holds 24B-35B Q4 models completely in VRAM (`120..280+ tok/s` with speculation) and scales to `70B-122B` via hybrid MoE caching.

### Step 1: Run `rooflab doctor` (P2 Clamp, Field 82 Temp, PCIe, ReBAR)
```bash
rooflab doctor
rooflab fit --profile rtx3090
```
`rooflab doctor` queries zero-fork NVML C-API (`probe_nvml_device_telemetry`) and checks four classic RTX 3090 traps:
1. **`P2` Memory Clock Clamp (`nvmlDeviceGetPerformanceState`):** NVIDIA compute workloads often drop from `P0` to `P2`, clamping GDDR6X memory clock by `-5%` to `-12%` and directly cutting memory-bound `tg` throughput.
2. **GDDR6X Junction Temperature (`NVML_FI_DEV_MEMORY_TEMP`, Field `82`):** Backside GDDR6X modules on 3090s routinely hit `105-110 C` thermal throttling while core GPU temp reads a healthy `68-72 C`. `doctor` flags `WARN >= 95 C` and `FAIL >= 105 C`.
3. **PCIe Link Speed Under Load:** Check `pcie.link.gen.current` and `pcie.link.width.current` during active transfers (`nvidia-smi -q -d PCIE`). Idle Gen1/x4 links are normal, but a link stuck below Gen3/Gen4 x16 under load throttles hybrid `70B-122B` expert swaps.
4. **ReBAR / `BAR1` (`nvmlDeviceGetBAR1MemoryInfo`):** A `256 MiB` `BAR1` window means Resizable BAR is disabled in BIOS (enable `Above 4G Decoding` + `Resizable BAR` in BIOS/UEFI); `> 512 MiB` (`BAR1 >= 90% VRAM`) confirms ReBAR is active.

### Step 2: Choose the Right Engine on RTX 3090

| Engine | Best Workload on RTX 3090 (`24 GiB`) | Command / Kit |
|---|---|---|
| **`vLLM`** | Multi-user PagedAttention, **`Marlin` W4A16/W8A16** kernels, **`Chandra-OCR-2`** (`mtp` / `dflash`) | `rooflab autopilot --hf hf://datalab-to/chandra-ocr-2 --profile rtx3090 --engine vllm` or [kits/chandra2_rtx3090/](../kits/chandra2_rtx3090/) |
| **`SGLang`** | High prefix-reuse batches via **`RadixAttention`**, `flashinfer` + `DFLASH` (`Chandra-OCR-2` reached `E[tau] = 5.0041` `3.11x`) | `rooflab autopilot --hf hf://datalab-to/chandra-ocr-2 --profile rtx3090 --engine sglang` |
| **`ExLlamaV3` (`EXL3` / `TabbyAPI`)** | Single-stream ultra-dense 4-6 bpw VRAM fits (`70B` / `122B` in `24 GiB`) | `rooflab autopilot --model <id> --profile rtx3090 --engine openai-http` + `rooflab bench-api --url http://127.0.0.1:5000/v1` |
| **`llama.cpp`** | GGUF flexibility, native `DFlash2`/`MTP` (`K=5..8`), `122B` hybrid MoE cache (`17 GiB` hot cache) | `bash configs/rtx-3090/build_rtx3090.sh ./llama.cpp` + `rooflab autopilot --model model.gguf --profile rtx3090 --engine llamacpp` |

> **RTX 3090 Chandra-OCR-2 Ready Kit:** See [kits/chandra2_rtx3090/README_RTX3090.md](../kits/chandra2_rtx3090/README_RTX3090.md) and [configs/rtx-3090/models.ini.template](../configs/rtx-3090/models.ini.template) for ready-to-launch scripts (`Stock BF16`, `W8A16 Marlin`, `W8A16 + MMFlash`, `W8A16 + Native MTP`) and the 1-click OCR benchmark.

---

## 3. Apple Silicon (`M1..M4` Metal / MLX UMA)

Apple Silicon combines high-bandwidth unified LPDDR5/LPDDR5X (`100..546+ GB/s` across base/Pro/Max/Ultra tiers) with Metal `simdgroup_matrix` units.

### Step 1: Check Unified Wired Memory Limits
```bash
rooflab doctor
rooflab fit --profile apple
```
By default macOS caps GPU wired allocations (`iogpu.wired_limit_mb`) around `~66-75%` of physical RAM. On `64 GiB..192 GiB` machines running huge `70B-122B+` models, `rooflab doctor` reports the current limit and prints an advisory command (never auto-executed):
```bash
# Advisory example (check your RAM before raising; leaves >= 8-12 GiB for macOS):
sysctl iogpu.wired_limit_mb
# sudo sysctl iogpu.wired_limit_mb=57344
```

### Step 2: `mlx_lm.server` vs. `llama.cpp` Metal
- **Use `mlx` (`mlx_lm.server`)** when running MLX-quantized (`4-bit`/`8-bit`) or HuggingFace `safetensors` models with native zero-copy unified memory and `--kv-bits 8` / `--kv-bits 4`:
  ```bash
  rooflab autopilot --hf hf://Qwen/Qwen3-32B --profile apple --engine mlx --out-dir ./apple_plan
  ```
- **Use `llamacpp` (Metal)** when running cross-platform `.gguf` files or hybrid speculative setups (`-ngl 99 -fa on -ctk q8_0 -ctv q8_0`).
- **Architecture Note (`dp4a_native=False`):** Unlike NVIDIA (`sm_61+`) and RDNA 3.5 GPUs, Apple Metal GPUs do **not** implement NVIDIA `__dp4a` packed INT8 dot4 (`GPU_ARCH_SPECS["apple_metal_uma"].dp4a_native = False`). `rooflab` switches roofline projections to `simdgroup_matrix` / FP16 ALU and unified memory bandwidth automatically.

---

## 4. Low-VRAM Hybrid Laptops (`4-8 GiB`, e.g. ThinkPad P52)

Running 24B-35B sparse MoEs (`15-20 GiB`) and 128K contexts on a `4 GiB` `Quadro P1000` (`sm_61`) or `6-8 GiB` mobile GPU without OOM or swap thrashing relies on four verified rules from the [ThinkPad P52 Case Study](THINKPAD_P52_CASE_STUDY.md):

1. **Tune `--moe-cache-mib` to Stay Below Desktop Graph Cliffs:** Keep shared layers, attention, KV cache, and drafter weights on GPU, offload routed MoE experts (`-ot \.ffn_.*_exps=CPU`), and budget `--moe-cache-mib` dynamically with active desktop reserve (e.g. `672 MiB` for `Qwen3.6-35B-16K`, `912 MiB` for `Qwen3.6-128K` with `MIN_FREE=72`, `1,008 MiB` for `Gemma-4-26B`, `1,720 MiB` for `LFM2.5-24B`, `1,856 MiB` for `Inkling-2-Mini`). Always verify with `rooflab autopilot --profile p52`.
2. **Set `ORION_W3_GRAPH_MIN_FREE_MIB=72`:** Upstream/default `144 MiB` free-VRAM graph guards disable CUDA Graph replay on 4 GiB GPUs as soon as desktop compositors or long contexts consume ~70-120 MiB. Setting `ORION_W3_GRAPH_MIN_FREE_MIB=72` reclaims `~64 MiB` of usable MoE cache while keeping `skip_low_vram == 0`.
3. **Enforce `VmSwap == 0 kB` (Keep `mmap`, Cap `--cache-ram`):**
   - Never use `--load-mode none` on 32 GiB hybrid CUDA laptops: Coffee Lake hardware PMU profiling (`Lever 1`, `#71`) proved `dTLB` walks take `< 1%` of cycles while `--load-mode none` forces `cudaHostAlloc` pinned driver pages, causing `9.68x` slower cold loads and `-18.44%` slower decode (`0/4` wins). Keep `mmap` + `POSIX_FADV_DONTNEED`.
   - On `32 GiB` RAM hosts loading `19.5 GiB` `mmap` models, cap `--cache-ram 512` (instead of `4096 MiB`) to eliminate page-cache reclaim stalls (`majflt 1677.8 -> 0.0`, `VmSwap = 0 kB`).
   - Run `ulimit -c 0` and verify `rooflab doctor` reports `0` swap before long A/B gates.
4. **Enable Law-5 Dynamic `K*(H_sem)` & Multi-Column `Q4_0 MMVQ` (`Slice M6`):**
   - Dynamic semantic-entropy draft depth (`W3-2` `K*(H_sem)`) drafts deep on predictable JSON/code (`K=4..6`) and scales back on high-entropy prose to avoid hitting MoE verification knees.
   - Combined with `Slice M6` (`sm_61` weight-reusing `Q4_0 MMVQ`, `ORION_DISABLE_M6_Q40_MMVQ=0`), 4 GiB Pascal GPUs eliminate `MMQ J=8` tail-wave stalls during speculative verify (`+7.26%` 5-domain / `+13.34%` code on `Gemma-4-E2B`, `+3.50%` on `LFM2.5-24B`, `+2.63%` on `Gemma-4-26B`).
   - Always pass `ORION_MOE_DETERMINISTIC_COMMIT=1` during bit-exact A/B parity gates (`rooflab gate --deterministic-moe-commit`) so async PCIe DMA commit timing never shifts MoE routing across arms.
