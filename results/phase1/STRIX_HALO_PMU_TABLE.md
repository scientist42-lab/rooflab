# AMD Strix Halo Live-Silicon PMU Reference Table

- **CPU:** AMD RYZEN AI MAX+ 395 (`AuthenticAMD`, Zen 5 Family `0x1A` Model `0x70`, 16C/32T, 32 MiB L3)
- **GPU:** AMD Radeon 8060S Graphics (`gfx1151`, RDNA 3.5, 40 CUs, wave32 native, ROCm 7.2.4 / HSA 1.18.0, Mesa RADV `26.2.2`)
- **Kernel & PMU State:** Linux `7.1.13-2-MANJARO` (`iommu=pt amdgpu.gttsize=126976 ttm.pages_limit=32505856 amdgpu.cwsr_enable=0`), `kernel.perf_event_paranoid = -1`, `nmi_watchdog = 1`
- **Zen 5 Core PMU Architecture Rule:** 6 Core GP PMCs total (`nmi_watchdog=1` reserves 1 PMC). Use at most `4` GP PMCs alongside `CPU_CYCLES` per run (`<= 5` events total) with `standalone_only` (`group_fd = -1`, `pinned = 0`, matching `rooflab/csrc/orion_hw_probe.cu`), which achieves `running_ratio = 1.0` and `cap_user_rdpmc = true` with zero multiplexing.
- **Verification Artifacts:** [`strix_halo_pmu_table.json`](strix_halo_pmu_table.json), [`strix_halo_pmu_gaps.json`](strix_halo_pmu_gaps.json), [`strix_halo_hw_probe_cpu.json`](strix_halo_hw_probe_cpu.json), [`verify_zen5_pmu.py`](verify_zen5_pmu.py), [`verify_pmu_gaps.py`](verify_pmu_gaps.py)

---

## Table 1: Zen 5 Core PMU Events (2,000,000 Fixed-Step Pointer-Chase Reads per Tier)

All 25 probes opened cleanly (`errno = 0`), ran unmultiplexed (`running_ratio = 1.0`), and exposed lockless `rdpmc` (`cap_user_rdpmc = true`).

| Group | Event Name | `type` / `config_hex` | `L1D (16 KiB)` | `L2 (512 KiB)` | `L3 (16 MiB)` | `DRAM (128 MiB)` | `rr` / `rdpmc` | Silicon Verdict & Notes |
|---|---|---|---|---|---|---|---|---|
| `grp_generic_a` | `CPU_CYCLES` | HW `0x0` | 10,151,354 | 33,859,251 | 102,267,759 | 1,463,707,531 | `1.0` / `True` | Core clocks scale cleanly (~5 -> ~17 -> ~51 -> ~732 cyc/load) |
| `grp_generic_a` | `INSTRUCTIONS` | HW `0x1` | 10,074,602 | 10,061,570 | 10,060,333 | 10,060,564 | `1.0` / `True` | Constant ~5 insn/step across all 4 tiers |
| `grp_generic_a` | `CACHE_REFERENCES` | HW `0x2` | 13,107 | 3,963,421 | 3,911,729 | 3,967,825 | `1.0` / `True` | Maps to L1D misses (`0xff60`, ~2x 2M steps w/ L2 PF) |
| `grp_generic_a` | `CACHE_MISSES` | HW `0x3` | 2,136 | 8,804 | 1,931,502 | 2,000,101 | `1.0` / `True` | Maps to `0x964` (`L2_CACHE_REQ_IC_DC_MISS`: hits 2.0M in L3/DRAM) |
| `grp_generic_a` | `BRANCH_MISSES` | HW `0x5` | 1,162 | 350 | 581 | 1,935 | `1.0` / `True` | Deterministic loop branch stays near zero |
| `grp_zen5_a` | `CPU_CYCLES` | HW `0x0` | 10,034,468 | 33,753,262 | 103,745,259 | 1,467,562,857 | `1.0` / `True` | Group A baseline clock |
| `grp_zen5_a` | `LS_DMND_FILLS_ANY` | RAW `0xff43` | 944 | 2,000,675 | 2,001,057 | 2,001,682 | `1.0` / `True` | Exact 1.00 fill/step once working set > L1D |
| `grp_zen5_a` | `LS_L1_DTLB_MISS_ALL` | RAW `0xff45` | 385 | 510,397 | 212,938 | 55,300 | `1.0` / `True` | L1 dTLB misses (default THP active; see Table 1B for 4K vs 2M) |
| `grp_zen5_a` | `LS_L1_DTLB_MISS_L2_MISS` | RAW `0xf045` | 4 | 1 | 620 | 617 | `1.0` / `True` | Page-table walks stay < 0.04% with THP 2 MiB |
| `grp_zen5_a` | `L2_CACHE_REQ_IC_DC_MISS` | RAW `0x964` | 415 | 5,277 | 1,933,360 | 1,999,490 | `1.0` / `True` | Matches generic `CACHE_MISSES` (`L2` -> `L3/DRAM`) |
| `grp_zen5_b` | `CPU_CYCLES` | HW `0x0` | 10,094,719 | 33,802,731 | 102,737,030 | 1,461,027,398 | `1.0` / `True` | Group B baseline clock |
| `grp_zen5_b` | `LS_ANY_FILLS_L2` | RAW `0x144` | 805 | 1,995,104 | 71,157 | 7,379 | `1.0` / `True` | Peaks cleanly at L2 tier (99.8% of 2M steps) |
| `grp_zen5_b` | `LS_ANY_FILLS_L3_CCX` | RAW `0x244` | 993 | 5,694 | 1,929,752 | 142,546 | `1.0` / `True` | Peaks cleanly at 16 MiB L3 tier (96.5% of 2M steps) |
| `grp_zen5_b` | `LS_ANY_FILLS_DRAM_NEAR` | RAW `0x844` | 48 | 32 | 371 | 1,853,975 | `1.0` / `True` | Peaks cleanly at 128 MiB DRAM tier (92.7% of 2M steps) |
| `grp_zen5_b` | `LS_ANY_FILLS_DRAM_ALL` | RAW `0x4844` | 53 | 39 | 372 | 1,853,991 | `1.0` / `True` | Matches `DRAM_NEAR` on single-CCX/single-socket APU |
| `grp_zen5_c` | `CPU_CYCLES` | HW `0x0` | 10,045,955 | 33,919,853 | 102,490,784 | 1,454,761,117 | `1.0` / `True` | Group C baseline clock |
| `grp_zen5_c` | `EX_RET_OPS` | RAW `0xc1` | 8,058,228 | 8,061,949 | 8,077,975 | 8,248,029 | `1.0` / `True` | Constant ~4.03 retired ops/step |
| `grp_zen5_c` | `STALLED_FE_SYSFS` | RAW `0xa9` | 32,423 | 36,831 | 115,214 | 932,712 | `1.0` / `True` | Sysfs `stalled-cycles-frontend` (`< 0.1%` of DRAM cycles) |
| `grp_zen5_c` | `DE_NO_DISPATCH_BACKEND` | RAW `0x100001ea0` | 71,009,537 | 260,375,967 | 785,879,516 | 11,612,974,584 | `1.0` / `True` | Dispatch-slot backend stall (~8 slots * CPU cycles in chase) |
| `grp_zen5_c` | `L2_CACHE_REQ_DC_HIT` | RAW `0x7064` | 804 | 1,992,923 | 70,419 | 5,542 | `1.0` / `True` | Complementary L2 data hit counter (99.6% at 512 KiB) |
| `grp_zen5_d` | `LS_DISPATCH_LD_ST` | RAW `0x729` | 2,025,785 | 2,026,713 | 2,045,244 | 2,137,235 | `1.0` / `True` | `umask=0x07` (LD+ST+OpSt); `0x0029` (`umask=0`) counts 0 |
| `grp_zen5_d` | `LS_RETIRED_LOADS` | RAW `0x129` | 2,021,179 | 2,021,550 | 2,037,913 | 2,091,347 | `1.0` / `True` | Exact ~2.02M load dispatches |
| `grp_zen5_d` | `L2_PF_HIT_L2` | RAW `0xff70` | 367 | 1,962,504 | 51,817 | 9,200 | `1.0` / `True` | L2 hardware prefetcher hits in L2 |
| `grp_zen5_d` | `L2_PF_HIT_L3` | RAW `0xff71` | 310 | 3,215 | 1,853,767 | 120,711 | `1.0` / `True` | L2 hardware prefetcher hits in L3 |
| `grp_zen5_d` | `L2_PF_MISS_L2_L3` | RAW `0xff72` | 43 | 31 | 199 | 1,827,408 | `1.0` / `True` | L2 hardware prefetcher DRAM misses |

*Note:* `orion_hw_probe` (`results/phase1/strix_halo_hw_probe_cpu.json`) verified all 13 integrated Zen 5 core events (`usable = true`, `running_ratio = 1.0`, `used_rdpmc = true`) at `perf_event_paranoid = -1`.

### Table 1B: Controlled dTLB Page-Size Verification (`128 MiB` Buffer, 2,000,000 Steps, `rr = 1.0`)

| Allocation Mode (`madvise`) | `CPU_CYCLES` | `LS_L1_DTLB_MISS_ALL` (`0xff45`) | `LS_L1_DTLB_MISS_L2_MISS` (`0xf045`) | `LS_ANY_FILLS_DRAM_ALL` (`0x4844`) | Wall Time | Finding |
|---|---|---|---|---|---|---|
| `4 KiB` (`MADV_NOHUGEPAGE`) | 1,519,548,138 | 1,996,392 (`99.8%`) | 1,759,428 (`88.0%`) | 1,841,000 | `0.2987 s` | Every step misses L1 dTLB and 88% trigger L2 page-table walks |
| `2 MiB` (`MADV_HUGEPAGE`) | 1,420,031,659 | 22,108 (`1.1%`) | 107 (`0.005%`) | 1,808,042 | `0.2767 s` | `-7.4%` latency, `16,443x` fewer page walks |

---

## Table 2: System, Power, MSR, IOMMU, and IBS PMUs (`sysfs` + `perf_event_open`)

Under `perf_event_paranoid = 2` (Arch/Manjaro default), all `pid = -1` system PMUs returned `errno = 13` (`EACCES`). After `sysctl -w kernel.perf_event_paranoid=-1`, all exposed sysfs PMUs open, count, and deliver live samples. Absent kernel PMUs on this client APU: `amd_df`, `amd_l3`, `amd_umc`.

| PMU | `type` | `cpumask` | Sampled Event / Mode | Config / Spec | `paranoid=2` | `paranoid=-1` | Live Measurement / Sample Verification |
|---|---|---|---|---|---|---|---|
| `power` | `14` | `0` | `energy-pkg` | `event=0x02` (`0x2`) | `EACCES (13)` | `OK (errno=0)` | `6,238,568,448` * `2.328e-10` = `1.453 J` (`25.67 W` over `0.0566s`) |
| `power_core` | `15` | `0-15` | `energy-core` (all 16 cores) | `event=0x01` (`0x1`) | `EACCES (13)` | `OK (errno=0, 16/16)` | `1,300,299,776` * `2.328e-10` = `0.303 J` (`5.37 W` over `0.0564s`) |
| `msr` | `13` | `(none)` | `aperf` / `mperf` / `tsc` / `irperf` | `event=0x01,0x02,0x00,0x06` | `EACCES (13)` | `OK (errno=0)` | `2,260,360` / `2,373,660` / `170,906,910` / `2,084,263` (`0.056s`) |
| `amd_iommu_0` | `12` | `0` | GPU GTT DMA (`256 MiB` `hipHostMalloc` + `hipMalloc`) | `csource=0x01..0x13` (24 events) | `EACCES (13)` | `OK (errno=0)` | `mem_trans_total = 2,332,684`, `mem_iommu_tlb_pte_hit = 695,900`, `mem_iommu_tlb_pte_mis = 55,271`, `mem_pass_untrans = 14,132` (`pretrans/excl/pt_read/tlb_inv = 0`) |
| `ibs_fetch` | `10` | `(none)` | Ringbuffer mmap sampling (`pid=-1, cpu=0`, `period=50000`) | `rand_en=1` (`0x200000000000000`) | `EACCES (13)` | `OK (errno=0)` | **1,150 live `PERF_RECORD_SAMPLE` records** (`raw_size=36 B`, `data_head=65520 B` in `0.12s`); `pid=0, cpu=-1` -> `EINVAL (22)` |
| `ibs_op` | `11` | `(none)` | Ringbuffer mmap sampling (`pid=-1, cpu=0`, `period=50000`) | `cnt_ctl=0` (`0x0`) / `cnt_ctl=1` (`0x80000`) | `EACCES (13)` | `OK (errno=0)` | **736 live `PERF_RECORD_SAMPLE` records** (`raw_size=68 B`, `data_head=65528 B` in `0.12s`); `pid=0, cpu=-1` -> `EINVAL (22)` |
| `cpu` (sysfs) | `4` | `(none)` | All 8 sysfs aliases (`branch-*`, `cache-*`, `cycles`, `insns`, `ref-cycles`, `stalled-fe`) | `event=..` (`ref-cycles=0x100000120`) | `EACCES` (`pid=-1`) | `OK (errno=0)` | All 8 sysfs aliases count live (`5.00M insns`, `7.26M cyc`, `1.76M ref-cycles`) |
| `amd_df` (`modprobe amd-uncore`) | `16` | `0` | 16x DF CS beats (`ev=0x007..0x3c7, um=0x02`) + FCLK (`ev=0x00, um=0x01`) | `event/umask` (8 PMCs/pass) | `EACCES` | `OK (errno=0, rr=1.0)` | **Idle `0.176 GB/s` (`FCLK 132 MHz`) / GPU STREAM `237.75 GB/s` (`FCLK 1995 MHz`, CV `0.0043`)** |
| `amd_l3` (`modprobe amd-uncore`) | `17` | `0,8` | `L3LookupState` (`0x04`) + `XiSampledLatency` (`0xAC`/`0xAD`) | `umask/enallcores/enallslices` | `EACCES` | `OK (errno=0, rr=1.0)` | **16T CPU: CCD0 `65.0%` hit / `141.18 ns`; CCD1 `46.7%` hit / `148.95 ns`** |
| `amd_umc_0..15` (`modprobe amd-uncore`) | `18..33` | `0` | 16x LPDDR5X UMC channels (4 PMCs each) | `event:0-7, rdwrmask:8-9` | `EACCES` | Opens (`rr=1.0`), reads `0` | Client APU/BIOS gates `UMC_PerfMonCntr` to `0` (`0x00..0x3f`); use `amd_df` instead |
| `gpu_metrics_v3_0` (SMU sysfs) | sysfs | N/A | `/sys/class/drm/card1/device/gpu_metrics` (264 B binary) | Exact `kgd_pp_interface.h` offsets | Readable | `OK` (zero sudo) | GFX/Core[16] mW & MHz, `dram_reads` (u16 wraps @ 65.5 GB/s -> unwrap @ 10 Hz), 7 throttle counters |

*Note on `amd_iommu_0` under `iommu=pt`:* Host PCIe uses passthrough (`mem_pass_untrans = 14,132`), while KFD/SVM GPU DMA still generates active IOMMU page-table translations (`2.33M` `mem_trans_total`, `695.9k` PTE hits, `55.3k` PTE misses).

---

## Table 3: APU Socket Power Sensor Cross-Check (Low CPU Load vs. Heavy GPU Load)

| Workload | `power/energy-pkg` (`RAPL`) | `hwmon3/power1_average` (`PPT`) | `power_core/energy-core` (`16` Zen 5 Cores) | Physical Finding |
|---|---|---|---|---|
| CPU DRAM Burst (`0.253s`) | `26.22 W` | `25.66 W` (mean, `n=79`) | `6.09 W` | Baseline low-power CPU + SoC agreement |
| `test-backend-ops MUL_MAT q4_K ROCm0` (`2.794s`) | `138.63 W` | `124.35 W` active mean (`143.11 W` max, `96.11 W` all-mean) | `26.18 W` | **`power/energy-pkg` includes GPU GFX rail** (socket total ~`139 W`, cores only `26 W`, GPU+SoC ~`112 W`) |
| Vulkan `llama-server Bench-API` (`Gemma-4 / Qwen3.8 / Qwen3.6`) | `118.71 / 123.25 / 106.90 W` | `117.10 / 123.21 / 106.50 W` | `5.96 / 5.87 / 6.90 W` | `< 1.4%` agreement between RAPL `energy-pkg` and `hwmon3 PPT` during steady inference (~`94%` GPU+SoC) |

---

## Table 4: GPU PMUs on Radeon 8060S (`gfx1151`): ROCm `rocprofv3` & Vulkan RADV

### 4A: `rocprofv3` Live Multi-Pass Counter Verification (ROCm 7.2.4 / HSA 1.18.0)

- **Inventory (`rocprofv3 --list-avail`):** `123` total entries (`64` non-constant hardware/derived counters: `DERIVED=33`, `SQ=18`, `GL2C=10`, `GRBM=2`, `TA=1`).
- **Live Hardware Collection Constraint:** `gfx1151` exposes `4` hardware PMCs per `GL2C` block per pass. Because derived `FETCH_SIZE` expands to all `4` `GL2C_EA_RDREQ_{32,64,96,128}B_sum` counters, requesting extra `GL2C_*` counters in the same `--pmc` invocation fails with `rocprofiler_create_counter_config` error code `38` (`Request exceeds the capabilities of the hardware to collect`). All 7 split passes below succeeded (`returncode = 0`) with zero multiplexing.

| Pass | PMCs Collected | Target Kernel Reading | Notes |
|---|---|---|---|
| `pass1_sq_gl2c` | `SQ_WAVES`, `SQ_INSTS_VALU`, `GL2C_HIT`, `GL2C_MISS` | `sum_read_kernel`: `131,072` / `1,310,720` / `65,561` / `32,772` | Clean single-pass SQ + GL2C hit/miss |
| `pass2_fetch_size` | `FETCH_SIZE` (KiB) | `sum_read_kernel`: `4096.375` | Exact 4.00 MiB GL2C->EA read |
| `pass3_write_grbm` | `WRITE_SIZE` (KiB), `GRBM_COUNT`, `GRBM_GUI_ACTIVE` | `fillBuffer`: `3712.250` KiB / `73,336` / `73,336` | GPU write BW + GUI active cycles |
| `pass4_l2_wave` | `L2CacheHit`, `SQ_WAVE32_INSTS`, `SQ_WAVE64_INSTS` | `lds_read_kernel`: `0.184%` / `4,589,824` / `0` | Confirms native RDNA 3.5 wave32 execution |
| `pass5_occ_mem` | `OccupancyPercent`, `MeanOccupancyPerActiveCU`, `MemUnitBusy`, `WriteUnitStalled` | `lds_read_kernel`: `76.023%` / `57.26` / `69.898%` / `0.0%` | Memory-unit busy & CU occupancy |
| `pass6_lds_salu` | `SQ_INSTS_LDS`, `SQ_INSTS_SMEM`, `SQ_INSTS_SALU`, `LDSBankConflict` | `lds_read_kernel`: `131,200` / `393,280` / `656,128` / `0.0%` | LDS traffic & zero bank conflicts |
| `pass7_ta_busy` | `TA_TA_BUSY`, `GPUBusy` | `lds_read_kernel`: `2,907,712` / `100.0%` | Texture addressing busy cycles |

### 4B: Vulkan RADV (`Mesa 26.2.2`) & CLI Tool Availability

| Interface / Tool | Status on Strix Halo Host | Notes |
|---|---|---|
| `VK_KHR_performance_query` (RADV) | `True` (supported) | Vulkan-side HW query extension exposed on `radeon_icd.json` |
| `VK_KHR_pipeline_executable_properties` (RADV) | `True` (supported) | Shader IR/ISA/VGPR/SGPR stats accessible in-driver |
| `VK_KHR_cooperative_matrix` (RADV) | `True` (supported) | Native RDNA 3.5 WMMA support |
| `VK_AMD_shader_info` (RADV) | `False` (AMDVLK/proprietary only) | Not exposed by Mesa RADV |
| `amdgpu_top` / `radeontop` / `umr` | Not installed (`None`) | `rocprofv3`, `perf_event_open`, `hwmon3`, DRM sysfs, `vulkaninfo` all active |
