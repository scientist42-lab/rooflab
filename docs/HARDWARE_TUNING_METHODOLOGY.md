# Portable Hardware & OS Tuning Methodology for Constrained-VRAM LLM Inference

This document records the hardware-level diagnostic methodology, verified physical-vs-firmware boundaries, and OS/kernel tuning levers established on Workstation Orion (`ThinkPad P52`, `Intel Core i7-8850H` 6C/12T AVX2, `32 GiB` DDR4-2666, `NVIDIA Quadro P1000` `4 GiB` `sm_61`). Every probe and decision rule below is written to transfer directly to other Linux laptops, workstations, and edge servers (Intel/AMD x86, Pascal/Turing/Ampere/Ada/Blackwell dGPUs, hybrid iGPU+dGPU hosts).

> **Core Principle (Measure First, Never Trust Assumptions):** Separate hard silicon/PCB physics from vendor firmware locks and OS defaults by probing live hardware registers (`I2C SPD`, `NVML`, `MSR`, `RAPL`, `DRM`, hardware `PMU`) before writing optimization code or buying hardware upgrades.

---

## 1. Layer-0 Physics vs. Firmware Boundary Audit

Before optimizing kernels or purchasing RAM/cooling upgrades, run four read-only probes to classify every bottleneck as **Silicon/PCB (fixed)**, **Firmware/BIOS (configurable or locked)**, or **OS/Runtime (fully tunable)**.

### 1.1 Memory Topology & Raw SPD EEPROM Verification

Physical DIMM slot count does **not** equal memory channel count. On mobile workstations (e.g., ThinkPad P52), 4 physical SO-DIMM slots are wired as **2 channels x 2 DIMMs per channel (`2DPC`)** to a 2-channel CPU memory controller (`2 x 64-bit = 128-bit`). Adding 2 more DIMMs increases capacity (and allows keeping multiple models warm in page cache or running `CPU_REPACK` alongside `mmap`), but does **not** double DDR4 bandwidth; on some 2DPC configurations, BIOS downclocks `DDR4-2666 -> DDR4-2400` (`-10%` bandwidth).

Read the raw JEDEC DDR4 SPD EEPROM directly over Linux I2C (no `sudo` required when `ee1004`/`at24` exposes `/sys/bus/i2c/devices/*/eeprom`):

```python
import glob, struct

for path in sorted(glob.glob("/sys/bus/i2c/devices/*/eeprom")):
    data = open(path, "rb").read()
    if len(data) < 350 or data[2] != 0x0C:  # 0x0C = DDR4 SDRAM
        continue
    ranks = ((data[12] >> 3) & 0x07) + 1
    dev_w = 4 << (data[12] & 0x07)
    tck_ps = data[18] * 125 + struct.unpack("b", bytes([data[125]]))[0]
    taa_ps = data[24] * 125 + struct.unpack("b", bytes([data[123]]))[0]
    mt_s = int(round(2_000_000 / tck_ps))
    cl = int((taa_ps + tck_ps - 1) // tck_ps)
    die_mb = (256 << (data[4] & 0x0F)) // 8
    bus_w = 8 << (data[13] & 0x07)
    cap_gib = (die_mb * (bus_w // dev_w) * ranks) // 1024
    part = data[329:349].decode("ascii", "replace").strip()
    print(f"{path}: {cap_gib} GiB {ranks}Rx{dev_w} DDR4-{mt_s} CL{cl} Part={part}")
```

**Orion P52 Verification:** Both populated DIMMs (`i2c 8-0050` Channel A, `8-0052` Channel B) are identical `16 GiB 2Rx8` (Dual-Rank) `DDR4-2667 CL19` (`tCK = 750 ps`) modules. Dual-Rank (`2Rx8`) maximizes DRAM bank-level parallelism vs. `1Rx8`/`1Rx16`, and the sticks already run at 100% of their SPD rating and the CPU IMC's JEDEC ceiling (`30.4 - 34.5 GB/s` sustained).

### 1.2 GPU Clock Offsets, VBIOS Locks & Open-Driver Reality

Never guess whether a mobile GPU supports NVML clock offsets or power-limit tuning; query `libnvidia-ml.so.1` across all P-states:

```python
import ctypes

lib = ctypes.CDLL("libnvidia-ml.so.1")
assert lib.nvmlInit_v2() == 0
h = ctypes.c_void_p()
assert lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h)) == 0

class ClockOffsetV1(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint), ("type", ctypes.c_uint), ("pstate", ctypes.c_uint),
        ("clockOffsetMHz", ctypes.c_int), ("minClockOffsetMHz", ctypes.c_int), ("maxClockOffsetMHz", ctypes.c_int),
    ]

for ctype, name in [(0, "GFX"), (2, "MEM")]:
    for ps in [0, 2, 5, 8]:
        info = ClockOffsetV1(version=ctypes.sizeof(ClockOffsetV1) | (1 << 24), type=ctype, pstate=ps)
        if lib.nvmlDeviceGetClockOffsets(h, ctypes.byref(info)) == 0:
            print(f"{name} P{ps}: cur={info.clockOffsetMHz} min={info.minClockOffsetMHz} max={info.maxClockOffsetMHz} MHz")
lib.nvmlShutdown()
```

**Orion P52 Verification & Architecture Boundary:**
- `Quadro P1000 Mobile` (`GP107GLM`, `sm_61`) reports `min=0, max=0 MHz` on both `GFX` and `MEM` across all P-states (`P0..P8`), with `SupportedMemClocks = [3004, 2505, 810, 405] MHz` and `MaxBoost = 1518 MHz`. Enabling persistence mode (`nvidia-smi -pm 1`) removes idle `P8 -> P0` wakeup latency on short bursts.
- **Driver Reality on Pascal (`sm_61`) vs. Turing+ (`sm_75+`):** NVIDIA's `nvidia-open` module requires a GSP processor (`sm_75+`). On Maxwell/Pascal (`GP107`), the on-chip Falcon PMU validates cryptographic signatures (hardware-fused keys) before reclocking out of `P8` (`405 MHz`), so unsigned open-source drivers (`nouveau`/`NVK`) cannot reclock Pascal to `P0` and lose all CUDA `sm_61` kernels. On Turing+ GPUs, `nvidia-open` and `NVK` receive official signed GSP firmware.

### 1.3 CPU Power Limits (`RAPL`), Cooling & Undervolt Lock (`MSR 0x194`)

Do **not** assume from a BIOS date alone that Intel Plundervolt (`CVE-2019-11157`) locked voltage control. Probe `MSR 0x194` bit 20 (`OC_LOCK`) directly:

```bash
sudo python3 -c 'import os,struct; fd=os.open("/dev/cpu/0/msr",os.O_RDONLY); v=struct.unpack("<Q",os.pread(fd,8,0x194))[0]; os.close(fd); print(f"MSR 0x194 = {v:#018x} | OC_LOCK(bit20) = {(v>>20)&1}")'
```

**Orion P52 Verification:**
- Despite BIOS `N2CET72W (1.55, 2024-07-24)`, live probing confirmed **`OC_LOCK(bit20) = 0`** (unlocked!) with an active undervolt (`CPU Core -99.61 mV`, `CPU Cache -75.20 mV`, `iGPU -75.20 mV`, `System Agent 0.00 mV`).
- **AVX2-FMA Safety Rule for LLM Workloads:** On Coffee Lake-H (`i7-8850H`), the L3/ring cache typically hits instability around `-100` to `-125 mV`, while CPU core logic can often run `-20` to `-40 mV` deeper (asymmetric `-125..-150 mV` core / `-100..-125 mV` cache). Heavy AVX2-FMA prefill (`llama.cpp` MoE) hits a sharper voltage wall than gaming/Cinebench: always validate any step change (`-10 mV` increments) under 15+ min AVX2 load with zero `dmesg` MCE errors and keep `+15 mV` safety margin. **Never undervolt System Agent / Uncore** (powers the DDR4 memory controller; instability causes silent RAM bitflips).
- **Thermal & RAPL Headroom:** Both `intel-rapl:0` (MSR) and `intel-rapl-mmio:0` (MMIO) must be raised in lockstep (`35W/45W` stock -> `48W/52W` AC boost, up to `55W/65W` with active fan control). Ensure fan controllers (`thinkfan`) monitor the fast-reacting CPU package die sensor (`x86_pkg_temp` / `coretemp`) rather than only a slow chassis sensor, so the fan ramps before die temperature hits `98 C` thermal throttling.

---

## 2. Hybrid iGPU Desktop Offload (Reclaiming `+200 MiB` dGPU VRAM)

On hybrid-graphics laptops (`Intel iGPU` + `4 GiB` NVIDIA dGPU), even when the built-in panel (`card0-eDP-1`) is wired to the iGPU, GNOME Wayland (`mutter`) and EGL/Vulkan desktop apps (`10_nvidia.json` sorting ahead of `50_mesa.json`) still allocate **`~200 - 235 MiB`** on the dGPU (`5% - 6%` of a `4 GiB` card).

### Why iGPU Desktop Offload Beats iGPU LLM Compute
- **Offloading 2D desktop compositing to the iGPU** consumes `< 0.3 GB/s` of DDR4 scanout bandwidth (negligible vs. `30.4 GB/s`) while reclaiming **`~205 MiB` of `88.1 GB/s` GDDR5** for MoE hot-expert caches (`+30%` cache capacity on `qwen36-35b-dflash`) or drafter headroom.
- **Running LLM compute on an iGPU** shares the exact same `30.4 GB/s` DDR4 bus with CPU MoE threads, starving CPU bandwidth rather than adding throughput.

### Reproducible Configuration (GNOME Wayland + Mesa iGPU + Full CUDA on dGPU)

1. User-level EGL/Vulkan pinning (`~/.config/environment.d/10-igpu-desktop.conf`, no `sudo` required):
   ```ini
   __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
   VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json
   ```
2. Compositor DRM isolation (`/etc/udev/rules.d/99-mutter-ignore-nvidia.rules`, CUDA continues working via `/dev/nvidia*`):
   ```udev
   SUBSYSTEM=="drm", DRIVERS=="nvidia", TAG+="mutter-device-ignore"
   ```
   *(Apply with `sudo udevadm control --reload-rules && sudo udevadm trigger` and re-login.)*

> **Hardware Caveat (External Displays):** On many mobile workstations (including ThinkPad P52), physical HDMI / Mini-DP / Thunderbolt video outputs are wired directly to the discrete NVIDIA GPU (`card1`). While `mutter-device-ignore` is active, external monitors attached to those ports will remain blank (only the internal iGPU panel `eDP-1` displays). Remove the udev rule and re-login whenever external dGPU monitors are needed.

---

## 3. OS Memory, TLB Hugepages & Measurement Hygiene (Linux 6.12)

### 3.1 File-Backed `mmap` vs. 2 MiB Hugepages (`AnonHugePages`)

For `14 - 21 GiB` sparse MoE models streaming random expert blocks across DDR4, a 4 KiB page size restricts a Skylake/Coffee-Lake L2 STLB (`1,536` entries) to only **`6 MiB`** of reach (`512x` smaller than `3 GiB` with 2 MiB hugepages).

- **Kernel Reality Verified on Linux 6.12 (`ext4`):**
  - `ggml_aligned_malloc` (`ggml/src/ggml.c`) aligns allocations `>= 2 MiB` and invokes `madvise(..., MADV_HUGEPAGE)` -> anonymous buffers (`--load-mode none`, CPU KV caches) receive true 2 MiB `AnonHugePages` under `THP=madvise`.
  - File-backed `mmap(PROT_READ, MAP_SHARED)` (`src/llama-mmap.cpp`) on non-executable `.gguf` files yields **`FilePmdMapped: 0 kB`** on `ext4` even when explicitly passed `MADV_HUGEPAGE` or `MADV_COLLAPSE` (`ENOMEM`).
- **Direct Hardware PMU Measurement:** With `kernel.perf_event_paranoid = -1`, benchmark harnesses can read exact CPU hardware counters via `perf_event_open` (`cycles`, `instructions`, `dTLB-load-misses`, and Skylake/Coffee-Lake raw event `0x1008` `dtlb_load_misses.walk_active`) to measure the exact percentage of decode/prefill cycles spent in page-table walks before deciding between `mmap` (zero-swap instant unload) and `--load-mode none` (2 MiB `AnonHugePages`).
- **Live Orion P52 PMU Falsification (4-Pair `AB/BA/BA/AB`, `orion-ai-boost on`, `100% BIT_EXACT`):**
  - `lfm24b-dflash` (`14 GiB`): `mmap` `dtlb_load_misses.walk_active = 0.96%` of cycles (`0.19 MPKI`, `IPC = 1.001`), `tg = 26.09 t/s`, `pp512 = 251.7 t/s`, `load = 5.77 s`, `VmSwap = 0 kB`. Switching to `--load-mode none` **regressed** `tg -18.44%` (`21.29 t/s`, `0/4` wins, `95% CI [-30.5%, -6.3%]`), `pp512 -15.59%`, doubled load time (`11.75 s`), and obtained `0 MiB` weight THP.
  - `inkling2-q4km-128k-solo` (`16 GiB`, `moe-cache-mib=1856`): `mmap` `dtlb_load_misses.walk_active = 0.77%` of cycles (`0.20 MPKI`), `tg = 12.45 t/s`, `load = 11.66 s`, `VmSwap = 0 kB` (Pairs 2-4), `3,826 MiB` peak VRAM (`0` low-VRAM skips, `1,551.5 MiB` `AnonHugePages` on 256K DDR4 KV). Switching to `--load-mode none` **regressed** `tg -4.92%` (`11.82 t/s`), exploded cold load **`9.7x` (`112.83 s`)**, and starved KV THP (`1,551.5 -> 27.0 MiB`).
  - **Root Cause & Conclusion:** First, linear AVX2 streaming spends `< 1.0%` of cycles in dTLB walks (even an ideal infinite TLB cannot exceed `+0.96%`). Second, with CUDA enabled, `--load-mode none` routes CPU weights through `ggml_backend_cuda_host_buffer_type` (`cudaHostAlloc` pinned driver pages, NOT `ggml_aligned_malloc` anonymous THP), pinning `12.7 - 15.4 GiB` and triggering millions of `pgsteal`/compaction stalls. On `32 GiB` hybrid CUDA hosts, `mmap` + `POSIX_FADV_DONTNEED` strictly dominates `--load-mode none`.

### 3.2 Background-Load Contamination Controls

Empirical A/B testing on active workstations revealed three recurring contamination sources that must be logged per arm before trusting any `< 3%` delta:
1. **Desktop VRAM Drift:** Idle desktop VRAM shifted `+52` to `+71 MiB` (`162 -> 233 MiB`) between overnight and daytime sessions, triggering VRAM-cap excursions and low-VRAM fallback skips.
2. **Mid-Run Power-State Flips:** Toggling `RAPL` / `EPP` (`35W -> 48W`) mid-pair creates artificial pair-1 drift (`DRIFT_CONTAMINATED`).
3. **Host CPU Contention:** Concurrent background shells/agents inflate run-to-run CV from `~0.5%` to `~2.5%`, hiding genuine `1-2%` micro-wins while leaving `> 5%` wins unaffected.

**Transferable Rule:** Record `/proc/loadavg`, idle GPU VRAM, `RAPL PL1/PL2`, `EPP`, and CPU/GPU temperature immediately before every `A` and `B` arm, keep kernel A/B runs isolated from host background work, and verify VRAM ceilings under realistic active-desktop load.

### 3.3 OS Scheduler & IRQ Isolation
- Steer noisy device IRQs (`iwlwifi`, `xhci_hcd`, `i915`) onto SMT sibling threads (`6-11`), leaving physical cores (`0-5`) dedicated to AVX2 worker threads.
- Keep `MGLRU min_ttl_ms = 0` and `POSIX_FADV_DONTNEED` on model unload to guarantee `VmSwap == 0 kB` across repeated `15 - 21 GiB` model switches.
- Optional: Linux 6.12 `sched_ext` eBPF schedulers (`scx_lavd --performance`) allow custom latency/affinity tuning without kernel patches.

---

## 4. Algorithmic & Microkernel Frontiers Mapped to Hardware Roofs

| Approach / Literature (2025-2026) | Hardware Reality on Constrained x86 + `sm_61` | Verdict |
| :--- | :--- | :--- |
| **Classical fast MatMul (Strassen / Winograd / `F_2`,`F_3` short-product schemes)** | Requires large square matrices or Toeplitz/finite-field structure; LLM decode is tall-skinny (`M=1..6`), MoE prefill sees `M_eff ~ 32/expert`, and `FMA` fuses `mul+add` in 1 cycle. | **Not applicable to dense `Q4_K` LLM GEMV/GEMM** *(excels in PQC/NTRU, structured 1D/2D convs, and flip-graph research)* |
| **Offline weight interleaving + `lop3`/`prmt` (`FLUTE` / `Marlin` principle)** | Directly attacks the measured `35.9%` bit-unpack instruction wall on Pascal `sm_61` `Q4_K` `B=1` (`59.2` vs `82.4 GB/s` roof). | **High-ROI GPU microkernel frontier (`+6%..+15%`)** |
| **Raw-`mmap` AVX2 `4x4` register-blocking + `Gate+Up+SiLU` fusion** | Avoids duplicating `14-21 GiB` RAM (unlike `CPU_REPACK`) while filling all 16 `YMM` registers during compute-bound MoE prefill and `B=4..6` verify. | **High-ROI CPU prefill frontier (`+10%..+25%`)** |
| **Training-free `~3-bit` KV compression (`TurboQuant`, ICLR 2026: Haar rotation + `PolarQuant` + 1-bit `QJL`)** | Cuts KV VRAM `~2.6x` vs `Q8_0` (`+400..900 MiB` freed on `4 GiB` GPUs for larger MoE caches or GPU-resident 128K KV). | **High-ROI VRAM frontier (must pass strict `KLD <= 0.01` gate)** |
| **Hardware-independent Speculative Drafters (`DFlash`/`MTP`/`0-KV DFly`)** | Multiplies effective DDR4 reuse per byte by `E[tau]` above the `30.4 GB/s` physical wall with `0%` base-model drift. | **Highest-ROI decode multiplier (`+15%..+60%`)** |
