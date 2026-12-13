# Methodology, Physical Laws & Authoritative Literature References

Every measurement rule, hardware probe, roofline tier, and `VOID` gate in `rooflab` is grounded in peer-reviewed systems literature and official vendor architecture manuals. No heuristic or magic constant stands without an empirical silicon probe or an authoritative specification.

---

## 1. Outside-In / Top-Down Hierarchical Decomposition (`pipeline-viz`, `xray`)

| Layer | Methodology & Invariant | Authoritative Source |
| :--- | :--- | :--- |
| **Layer 0 (Macro)** | Conservation law `T_wall = T_ops + T_dark_gap + T_host_pcie` with `\|residual\| < 1.0%`; USE Method (Utilization, Saturation, Errors) | **Ahmad Yasin (ISPASS 2014)**, *A Top-Down Method for Performance Analysis and Counters Architecture* (TMA); **Brendan Gregg (2020, 2nd Ed.)**, *Systems Performance: Enterprise and the Cloud* |
| **Layer 1 (Sequential Phases)** | Per-phase physical limit `T_limit(ctx, B) = sum_i max(DRAM_i, L2_i, ALU_i, Barrier_i, PCIe_i)`; parallel roads via `max(Road_A, Road_B)` | **Samuel Williams, Andrew Waterman, David Patterson (CACM 2009)**, *Roofline: An Insightful Visual Performance Model*; **C. Yang et al. (NVIDIA, 2020)**, *Hierarchical Roofline Analysis for GPUs* |
| **Layer 2 (Hardware-Internal Weight Dataflow)** | Exact byte path from DRAM controller to FP32 register: Little's Law MLP floor (`Bytes_in_flight = BW * L_dram`), 32B sector coalescing, DRAM partition camping, 32-bank SMEM conflicts, warp stall taxonomy | **John L. Hennessy & David A. Patterson (6th Ed.)**, *Computer Architecture: A Quantitative Approach*; **Vasily Volkov (UC Berkeley EECS-2016-143)**, *Understanding Latency Hiding on GPUs*; **Wen-mei Hwu, David Kirk, Izzat El Hajj (4th Ed.)**, *Programming Massively Parallel Processors (PMPP)* |
| **Layer 3 (Multi-Timescale & Statistical Gating)** | Same-context `Limit(ctx)` comparison (`ctx = 0, 4k, 16k, 32k`), batch concurrency scaling (`B = 1..8`), ITL `p50/p95/p99`, counterbalanced `AB/BA` permutation tests, non-parametric CIs, thermal steady-state preconditioning, pinned GGUF `sha256` | **Torsten Hoefler & Roberto Belli (SC'15)**, *Scientific Benchmarking of Parallel Computing Systems: Twelve Ways to Tell the Masses When Reporting Performance Results* |

---

## 2. Official GPU Architecture & Profiling Manuals (`hw-arch-probe`, `perf_gate`, `doctor`)

1. **NVIDIA Ampere GA102 GPU Architecture Whitepaper:**
   - 82 SMs, 4 warp schedulers/SM, 12x32-bit GDDR6X memory controllers (384-bit bus), 6 MiB unified L2 cache, 128 KB unified L1/SMEM per SM, GPU MMU/TLB hierarchy.
2. **NVIDIA Ampere Architecture Tuning Guide (`sm_86` vs `sm_80`):**
   - `sm_86` max configurable SMEM carveout is **99-100 KB/SM** (vs 164 KB on A100 `sm_80`), 2x FP32 throughput/SM vs `sm_80`, `cudaFuncAttributePreferredSharedMemoryCarveout`, L2 persistence controls (`cudaLimitPersistingL2CacheSize`, `cudaStreamAttributeAccessPolicyWindow`), and `cp.async` global-to-shared pipelines.
3. **NVIDIA PTX ISA 8.x:**
   - Explicit cache operators (`ld.global.ca/.cg/.cs`), L2 hardware prefetch modifiers (`ld.global.L2::128B`, `ld.global.L2::256B`, `cp.async.cg.shared.global.L2::128B`), eviction priority (`L1::no_allocate`, `L2::evict_first`, `createpolicy.fractional`), and `%%globaltimer` tick quantization (`32 ns` on Ampere GA102 `sm_86`, `1.024 us` on Pascal `sm_61`).
4. **NVIDIA Nsight Compute (`ncu`) Kernel Profiling Guide:**
   - Mandatory `--clock-control none` (prevents silent base-clock clamping vs boost wall-clock runs).
   - Dual-mode CUDA Graph profiling:
     - **Warm Full-Graph:** `--graph-profiling graph --replay-mode kernel --clock-control none --cache-control none` (preserves real inter-kernel L2 locality across graph nodes; NVIDIA `ncu` rejects `--replay-mode application` with graph profiling).
     - **Cold Per-Node:** `--graph-profiling node --clock-control none --cache-control all` (isolates uncoalesced `l1tex__t_sectors / l1tex__t_requests`, SMEM bank conflicts `l1tex__data_bank_conflicts`, L2 ZBC compression `lts__gcomp_input_sectors`, and 7-way `WarpStateStats` stalls).
5. **NVIDIA CUDA C++ Programming Guide:**
   - CUDA Graph instantiation vs replay launch overhead, non-preemptive stream priorities (`cudaStreamCreateWithPriority`), stream-ordered memory pools, pinned (`cudaHostAlloc`) vs pageable host DMA, and `cudaDeviceScheduleSpin` vs `cudaDeviceScheduleBlockingSync`.
6. **JEDEC JESD250C / Micron GDDR6X Specifications:**
   - PAM4 signaling, bank-group read-to-write/write-to-read turnaround (`tRTW`/`tWTR`, empirically explaining the `-6.4%` drop from pure Read-Only `883.6 GB/s` to 50/50 STREAM R+W `828.7 GB/s`), DRAM refresh (`tREFI`), and GDDR6X memory junction thermal behavior (`NVML Field 82`).

---

## 3. Hard Measurement `VOID` Invariants Enforced Automatically

- **`IDLE_UNVERIFIED` (`doctor`):** Never report `PASS` on P2 memory clock clamp when sampled idle in `P8/P12`.
- **`TELEMETRY_MISSED_LOAD_IDLE_ONLY` / `CONFOUNDED_VOID` (`hw_arch_probe`, `perf_gate`):** Active NVML telemetry (`pstate <= P2`, `throttled == 0`, `VmSwap == 0 kB`) is mandatory during every benchmark and calibration.
- **Two-Sided Byte Integrity (`bubble_trace`, `pipeline_analyzer`):** Trace-logged physical read bytes must stay within `[0.95, 1.08]` of static GGUF `fit` active bytes (catches both `SET_ROWS`/`GET_ROWS` table over-counting and fused/GDN skip-node under-counting).
- **`CROSS_PROCESS_VOID` & `TIMER_FLOOR_DOMINATED` (`perf_gate`):** `%%globaltimer` stamp bias must be solved via same-process 3-point OLS (`every-1 / every-4 / start-end`), never subtracted across separate processes; ops `<= 4` ticks (`4.10 us`) are flagged as timer-quantization dominated.
- **`GGUF_SHA256_MISMATCH` (`compare`):** Cross-host or local-vs-cloud comparisons (`local` vs `Runpod`) are automatically marked `VOID` if pinned GGUF `sha256` digests differ (prevents QAT vs non-QAT mismatches).
