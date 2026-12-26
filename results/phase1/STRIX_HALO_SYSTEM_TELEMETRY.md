# AMD Strix Halo Complete System Telemetry & Silicon Audit (RTX-3090 Parity)

- **Host / SoC:** AMD Ryzen AI Max+ 395 (`Family 1Ah Model 70h A0`, `CPUID 0x00B70F00`, 16 Zen 5 cores / 32 threads, 2x 32 MiB L3), Board `BeyondMax AXB35-02` BIOS `1.07`
- **GPU / Memory:** AMD Radeon 8060S (`gfx1151`, 20 WGP / 40 CU, `2 MiB GL2`, `32 MiB MALL`, 128 GiB Unified LPDDR5X-8000 `256-bit`, `256.0 GB/s` theoretical peak, DPM=`high`)
- **OS / Stack:** Linux `7.1.13-2-MANJARO`, ROCm `7.2.4` / HIP, Mesa RADV `26.2.2`, `amd-uncore` kernel module loaded (`amd_df`, `amd_l3`, `amd_umc_0..15`), zero sudo telemetry via `gpu_metrics_v3_0` + `perf_event_open`

---

## 1. RTX 3090 (`sm_86`) vs. AMD Strix Halo (`gfx1151`) Layer-0 Parity Table

| Dimension | NVIDIA RTX 3090 (`sm_86` Atlas) | AMD Strix Halo (`gfx1151` Full Probe + Atlas) | Notes / Hardware Meaning |
|---|---|---|---|
| Architecture / CUs | `sm_86` / 82 SMs (`1.695 GHz`) | `gfx1151` / 20 WGP (40 CU, `2.900 GHz`) | RDNA 3.5 integrated BigAPU |
| Memory / Theor. Peak | Discrete 24 GiB GDDR6X (`936.2 GB/s`) | Unified 128 GiB LPDDR5X-8000 (`256.0 GB/s`)* | Board runs 8000 MT/s (`PPR` IMC rated to `8533 MT/s` = `273.1 GB/s`) |
| DRAM STREAM Read (off-LLC) | `862.32 GB/s` | `240.52 GB/s` (Probe 5) / `239.85 GB/s` (NT 128M) | `93.7%` wire efficiency via `__builtin_nontemporal_load` (`+9.2%` vs cached `219.6 GB/s`) |
| L0 / SA-L1 / GL2 Peak BW | `L1=1372.48 GB/s`, `L2(6M)=2231.79 GB/s` | `L0(32K/CU)=7569.4 GB/s` (priv `7417.2`), `SA-L1(256K)=5971.7 GB/s`, `GL2(2M)=3423.6 GB/s` | Separate per-CU L0 (`40x32 KiB = 1.25 MiB`), per-SA L1 (`4x256 KiB`), and shared `2 MiB` GL2 (`1-2M: 3424->2998 GB/s`) |
| MALL / Last-Level Cliff | `L2 cliff = 9.754 MiB` | `GL2 cliff = 2.0 MiB` (`2998 -> 939 GB/s`), **`MALL cliff = 32.0 MiB` (`839.5 -> 225.6 GB/s`)** | **`3.72x` drop past `32 MiB`**; streaming NT bypasses MALL (`32M NT = 243.4 GB/s` vs `839.5 GB/s` cached) |
| H2D / D2H Transfer (`Probe 2`) | PCIe (`H2D=2.38 / D2H=2.88 GB/s` in atlas) | UMA Pinned `H2D=92.1 / D2H=93.4 / Dup=92.8 GB/s` | Coherent UMA (`alpha=6.44 us`), no discrete PCIe bottleneck |
| CPU + GPU Contention (`Probe 3b`, 1 GiB CPU) | Discrete independent (`e_mem ~ 1.0`) | **`domain_is_uma=True`, `k_gpu_cpu=0.9489`, `k_cpu_gpu=0.0774`** | Hardware DF QoS strictly prioritizes GPU (`209.7 -> 199.0 GB/s`) while throttling 1 GiB off-L3 CPU read (`118.5 -> 9.2 GB/s`) |
| Graph / Kernel Launch (`Probe 4`) | `graph_node=1.0199 us`, `ovh=1.894 us` | `single_sync=7.34 us`, `stream_submit=0.96 us`, `warm_graph128_node=1.79 us` | Cold-sync ROCm Graph `o_s_graph=4.52 us` > Stream until batched (`>=20` nodes) |
| Barrier & Fence (`Atlas`) | `grid_bar=0.9626 us`, `fence=0.17954 us` | `grid_bar(20WGP)=0.537 us`, `fence_dev=0.108 us`, **`fence_sys=0.115 us`** | Coherent UMA `__threadfence_system()` adds minimal penalty (`+7 ns` vs device fence) |
| Mapped-Memory Clock Align | CUPTI / mapped ping-pong | **`clock_align_ok=True`, `rtt_min=510 ns`, `bound=255 ns`** | Zero-privilege coherent CPU-GPU handshake |
| Cold-DRAM MMVQ `eta_q` (`Probe 5b`, clean RO flush, 38-71M) | Anchored on `sm_86` | **`B=1: Q4_0=0.9112, Q4_K=0.8595, Q6_K=0.9332, Q8_0=0.9174`** (BW `206.7-224.4 GB/s`) | Coalesced `VDR/int4` `__builtin_amdgcn_sudot4` micro-anchors matching real `llama.cpp` `Q8_0` (`220.6` vs `221.6 GB/s`) |
| Telemetry & Throttling | NVML bitmask `0xEC` + `nvidia-smi` | **`gpu_metrics_v3_0` (264 B) + `amd_df` (16 CS) + `amd_l3` + `power/power_core`** | Complete power-rail split + per-reason SMU throttle residency + wrap-free 48-bit DRAM BW |

## 2. Curve Optimizer & Zen 5 16-Core 1T Sweep Verdict

| Core | CCD | PrefCore Rank | `APERF/MPERF` Eff MHz | SMU Freq MHz | Burn GF/s | `GF/s / GHz` | RAPL Core W | SMU Core W (Peak) | MHz / W | Stretch Ratio (`eff/SMU`) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | CCD0 | 216 | **5132.1** | 5150.0 | 13.318 | 2.595 | 5.35 | 6.77 | 958.5 | 0.9965 |
| 1 | CCD0 | 226 | **5138.9** | 5150.0 | 13.296 | 2.587 | 5.19 | 5.36 | 990.9 | 0.9978 |
| 2 | CCD0 | 206 | **5137.7** | 5150.0 | 13.322 | 2.593 | 5.39 | 5.53 | 953.1 | 0.9976 |
| 3 | CCD0 | 221 | **5135.6** | 5150.0 | 13.317 | 2.593 | 5.36 | 5.46 | 959.1 | 0.9972 |
| 4 | CCD0 | 231 | **5137.8** | 5150.0 | 13.321 | 2.593 | 5.38 | 10.20 | 954.8 | 0.9976 |
| 5 | CCD0 | 236 | **5136.2** | 5150.0 | 13.313 | 2.592 | 5.27 | 8.19 | 974.5 | 0.9973 |
| 6 | CCD0 | 211 | **5073.3** | 5080.0 | 13.165 | 2.595 | 5.55 | 5.63 | 913.3 | 0.9987 |
| 7 | CCD0 | 236 | **5086.5** | 5105.0 | 13.198 | 2.595 | 5.50 | 5.49 | 924.8 | 0.9964 |
| 8 | CCD1 | 181 | **5034.6** | 5050.0 | 12.934 | 2.569 | 5.37 | 5.62 | 937.5 | 0.9970 |
| 9 | CCD1 | 166 | **5051.9** | 5050.0 | 13.088 | 2.591 | 5.03 | 4.96 | 1004.4 | 1.0004 |
| 10 | CCD1 | 196 | **5003.5** | 5050.0 | 12.842 | 2.567 | 5.41 | 5.62 | 925.3 | 0.9908 |
| 11 | CCD1 | 191 | **5045.5** | 5050.0 | 13.089 | 2.594 | 4.82 | 4.86 | 1045.9 | 0.9991 |
| 12 | CCD1 | 201 | **5048.2** | 5050.0 | 13.010 | 2.577 | 5.22 | 5.25 | 966.1 | 0.9996 |
| 13 | CCD1 | 171 | **5050.6** | 5050.0 | 13.104 | 2.595 | 4.89 | 4.92 | 1033.3 | 1.0001 |
| 14 | CCD1 | 186 | **4938.6** | 5010.0 | 12.674 | 2.566 | 5.42 | 5.56 | 912.0 | 0.9857 |
| 15 | CCD1 | 176 | **5050.9** | 5050.0 | 13.104 | 2.594 | 4.92 | 4.90 | 1025.7 | 1.0002 |

- **Curve Optimizer Bewertung:** Sehr sauber und ohne kritisches Clock-Stretching auf 14 von 16 Kernen (`eff / SMU = 0.996 .. 1.000`).
- **CCD0 (`C0..C7`, PrefCore 206-236):** `C0..C5` halten stabil `5132-5139 MHz` bei `13.30-13.32 GF/s` und `5.19-5.39 W`. `C6` (`5073 MHz`) und `C7` (`5087 MHz`) boosten knapp ~60 MHz niedriger, aber mit passendem Durchsatz (`13.17-13.20 GF/s`, kein Fake-Takt).
- **CCD1 (`C8..C15`, PrefCore 166-201):** laeuft planmaessig bei `~5050 MHz` mit geringerem Leistungsbedarf (`4.82-5.22 W`).
- **Einziger leichter Ausreisser (`C14`):** `eff = 4938.6 MHz` vs `SMU = 5010 MHz` (`eff/SMU = 0.9858`), Durchsatz `-3.3%` (`12.674` vs `13.104 GF/s` auf C13/C15) bei etwas hoeherer Kernleistung (`5.42 W` vs `4.9 W`) - ein leicht konservativeres CO-Offset oder thermischer/V/F-Punkt auf Core 14 (und minimal C10 `5003.5/5050`), kein Instabilitaets-Stretch.

## 3. Power, Thermik & Throttling Across 7 Regimes + 30s GPU Soak

| Regime (5s Steady) | Socket W (SMU Med / Max) | RAPL Pkg W | GFX W | All-Core W (SMU / RAPL) | Unwrapped DRAM BW (GB/s) | GFXCLK / UCLK / FCLK | Max Temp GFX / Tctl | SMU Throttle Delta |
|---|---|---|---|---|---|---|---|---|
| `idle` | 19.827 / 24.098 | 18.254 | 2.879 | 4.077 / 3.087 | 1.315R + 0.331W | 2900.0 / 1000.0 / 2000.0 | 48.62 / 63.375 C | `None` |
| `cpu_1t_core5` | 25.975 / 27.317 | 26.516 | 4.212 | 7.958 / 8.645 | 0.973R + 0.261W | 2900.0 / 1000.0 / 2000.0 | 48.12 / 66.125 C | `None` |
| `cpu_16t_phys` | 94.776 / 95.545 | 95.355 | 7.472 | 77.502 / 78.149 | 1.115R + 0.37W | 2898.0 / 1000.0 / 2000.0 | 51.12 / 91.75 C | `thm_core=291` |
| `cpu_32t_smt` | 103.61 / 103.853 | 103.391 | 5.479 | 84.564 / 84.311 | 0.953R + 0.37W | 2899.0 / 1000.0 / 2000.0 | 53.12 / 98.125 C | `thm_core=4987` |
| `gpu_mem_stream` | 80.774 / 99.747 | 78.702 | 24.802 | 11.531 / 9.499 | 230.223R + 0.463W | 2900.0 / 1000.0 / 2000.0 | 61.5 / 97.625 C | `None` |
| `gpu_compute_fma` | 81.053 / 83.624 | 81.188 | 27.651 | 8.871 / 9.424 | 6.484R + 0.53W | 2899.0 / 1000.0 / 2000.0 | 69.5 / 75.0 C | `fppt=2` |
| `uma_cpu16_plus_gpumem` | 140.15 / 140.464 | 140.635 | 25.236 | 68.998 / 70.28 | 231.011R + 0.41W | 2900.0 / 1000.0 / 2000.0 | 64.0 / 97.75 C | `fppt=10, thm_core=4818` |

- **30s GPU-Soak (`gpu_mix`, `232.1 GB/s`):** Peak `134.891 W`, fruehe 5s `84.613 W` -> spaete 5s `80.307 W`, GFXCLK stabil auf **`2900 MHz`** (frueh & spaet!), GFX Max `65.0 C`, Tctl Max `97.25 C`, SMU Throttles: `{'prochot': 0, 'spl': 0, 'fppt': 0, 'sppt': 0, 'thm_core': 66, 'thm_gfx': 0, 'thm_soc': 0}` (**0 SPL, 0 FPPT, 0 SPPT, 0 THM_GFX**).
- **Power-Architektur-Befund:** Unter GPU-Volllast (`230 GB/s`) zieht die iGPU selbst nur `~24.8-29.2 W` (`GFX`), waehrend SoC + Data Fabric + 16x LPDDR5X-PHYs ca. `44 W` benoetigen (`80.8 W` Socket total) -> ausreichend Thermik-Headroom unter 140 W PPT. Erst CPU-32T (`98.1 C`, `thm_core=4987`) bzw. CPU-16T + GPU gleichzeitig (`140.15 W`, `fppt=10`, `thm_core=4818`) trifft CPU-Thermik/PPT.

## 4. Neu freigeschaltete Uncore-PMUs (`amd_df`, `amd_l3`, `amd_umc`) & `wave32 vs wave64`

- **`amd_df` (Data Fabric, 16 CS-Instanzen, `modprobe amd-uncore`):** Misst ueberlauffrei **48-bit DRAM Read BW**: Idle **`0.176 GB/s`** (`FCLK=131.88 MHz`), HIP STREAM **`237.751 GB/s`** (gegen `236.89 GB/s` Kernel-Wahrheit, Kanal-CV `0.0043`, `FCLK=1995.18 MHz`), `min_rr=1.0`.
- **`amd_l3` (`0xAC`/`0xAD` `XiSampledLatency`):** Hardware-gemessene CPU-DRAM-Latenz bei 16T-Last: CCD0 **`141.18 ns`** (`L3 Hit 65.0%`), CCD1 **`148.95 ns`** (`L3 Hit 46.66%`).
- **`amd_umc_0..15`:** Sysfs-Nodes (`types 18..33`) nach `modprobe amd-uncore` vorhanden, `UMC_PerfMonCntr` wird auf dieser Client-APU/BIOS-Firmware jedoch auf `0` gegatet -> `amd_df` ist der exakte, kalibrierte Hardware-Ersatz.
- **`wave32 vs wave64` RMSNorm-Reduktion (`results/phase1/wave32_vs_wave64_rmsnorm.hip.cpp`, AB/BA-interleaved, identischer `float4` 256T-Kernel):** Auf RDNA 3.5 (`gfx1151`, native SIMD32) schlaegt **`wave32` `wave64` sauber** bei allen `B=1`-Decode-Dimensionen (`dim=2048: 2.73 vs 2.93 us [+7.4%]`, `dim=4096: 3.15 vs 3.40 us [+7.6%]`, `dim=5120: 3.37 vs 3.65 us [+8.2%]`) sowie im Batched-Throughput (`4096` Zeilen: `dim=2048 +6.7%`, `dim=4096 +1.8%`; `dim=5120` DRAM-R+W-limitiert bei `207 GB/s` gleichauf). Der fruehere nicht-monotone Ad-hoc-Wert (`22.7 vs 47.3 us`) war ein Mess-/Kernel-Artefakt und wurde entfernt.

