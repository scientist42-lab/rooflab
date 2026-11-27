# Workstation Orion & Multi-Hardware Local AI Master Guide

**Typ:** Lebendes Architektur-Handbuch, Engineering-Playbook & Live-Experiment-Protokoll  
**Stand:** 27.11.2026 (Wave 2 COMPLETE `#34..#40`, Stage 2A Cross-Architecture Falsification & Wave-3 "Silicon Floor" Roadmap)  
**Primärsystem (Workstation Orion):** Lenovo ThinkPad P52 | Intel Core i7-8850H (`6C/12T`, AVX2/FMA3/F16C) | `31.836 MiB` DDR4-2666 Dual-Channel | NVIDIA Quadro P1000 Mobile (`GP107GLM`, `sm_61` Pascal, `4 SMs`, `4.031 MiB` GDDR5) | Intel UHD Graphics 630 (`Vulkan0`) | Samsung 980 PRO `1 TB` NVMe (`PCIe Gen3 x4`)  
**Sekundär- & Zielplattformen:** NVIDIA RTX 3090 (`24 GB`), AMD Strix Halo (`128 GB`), Lenovo Yoga 7 14ARB7 (`6800U` / `16 GB`), EPYC + MI50 Server-Build, Direct-NVMe / P2PDMA / Radeon Pro SSG  
**Quellen & Referenzdateien:**
- `skills/roofline-audit.md`
- `skills/ab-gate.md`
- `skills/kernel-evolve.md`
- `./inference/CONSTRAINTS.md`
- `./inference/models.ini`
- `legacy/orion_cuda_lab/runs.jsonl`
- `./docs/model-overview.html`
- `./docs/orion-systemtuning-und-werkzeuge.md`
- `docs/ORION_LOCAL_AI_MASTER_GUIDE_DE.md`
- `./artifacts/orion-system-analysis-von-neumann.md`
- `docs/PAPER_RESEARCH_2026_EN.md`

---

## Inhaltsverzeichnis

1. [System-Philosophie & Methodik (Orion Engineering Playbook)](#1-system-philosophie--methodik-orion-engineering-playbook)
   - [1.1 Hardware-Roofline-First (Gemessene Decken auf Orion)](#11-hardware-roofline-first-gemessene-decken-auf-orion)
   - [1.2 Single-Slice Measure-Hypothesize-Implement-Gate-Keep/Revert Loop](#12-single-slice-measure-hypothesize-implement-gate-keeprevert-loop)
   - [1.3 Hard Invariants & Reproduzierbare Gate-Kommandos](#13-hard-invariants--reproduzierbare-gate-kommandos)
2. [Workstation Orion (ThinkPad P52): Komplette Modell- & Slice-Bilanz](#2-workstation-orion-thinkpad-p52-komplette-modell---slice-bilanz)
   - [2.1 Vorher-Nachher-Bilanz aller 6 Modellfamilien](#21-vorher-nachher-bilanz-aller-6-modellfamilien)
   - [2.2 Chronologische Tabelle aller KEPT Slices (Start bis heute)](#22-chronologische-tabelle-aller-kept-slices-start-bis-heute)
   - [2.3 Vollständiges Disproven- & Reverted-Ledger](#23-vollständiges-disproven---reverted-ledger)
3. [Physik der zwei Mauern: B=1 Speichermauer vs. Spekulative Mauer](#3-physik-der-zwei-mauern-b1-speichermauer-vs-spekulative-mauer)
   - [3.1 Fundamentale Gleichung spekulativer Dekodierung](#31-fundamentale-gleichung-spekulativer-dekodierung)
   - [3.2 Dense-Modelle vs. Sparse-MoEs (Experten-Fan-Out)](#32-dense-modelle-vs-sparse-moes-experten-fan-out)
   - [3.3 Vier verlustfreie Wege über die Spekulative Mauer](#33-vier-verlustfreie-wege-über-die-spekulative-mauer)
4. [Shannon-Entropie vs. Semantische/Strukturelle Kompression](#4-shannon-entropie-vs-semantischestrukturelle-kompression)
   - [4.1 Echte Shannon-Entropie-Messungen direkt auf Orion-GGUFs](#41-echte-shannon-entropie-messungen-direkt-auf-orion-ggufs)
   - [4.2 Die 4 objektiven Metriken für semantische & strukturelle Information](#42-die-4-objektiven-metriken-für-semantische--strukturelle-information)
   - [4.3 Forschungs-Schnittstelle: 2024..2026er Paper-Audit (Abgeschlossen)](#43-forschungs-schnittstelle-20242026er-paper-audit-abgeschlossen)
5. [Multi-Hardware-Playbook: RTX 3090, AMD Strix Halo, Lenovo Yoga 7 & Server-Builds](#5-multi-hardware-playbook-rtx-3090-amd-strix-halo-lenovo-yoga-7--server-builds)
   - [5.1 Hardware-Gesamtvergleich](#51-hardware-gesamtvergleich)
   - [5.2 NVIDIA RTX 3090 (24 GB GDDR6X @ 936 GB/s, sm_86)](#52-nvidia-rtx-3090-24-gb-gddr6x--936-gbs-sm_86)
   - [5.3 AMD Strix Halo (Ryzen AI Max+ 395, 128 GB LPDDR5X-8000, gfx1151)](#53-amd-strix-halo-ryzen-ai-max-395-128-gb-lpddr5x-8000-gfx1151)
   - [5.4 Kombi-Architektur RTX 3090 + Strix Halo in Open WebUI](#54-kombi-architektur-rtx-3090--strix-halo-in-open-webui)
   - [5.5 Lenovo Yoga 7 14ARB7 (82QF, Ryzen 7 6800U / 16 GB)](#55-lenovo-yoga-7-14arb7-82qf-ryzen-7-6800u--16-gb)
   - [5.6 Günstige Alternativen für 100B..671B Riesenmodelle (Build A / B / C)](#56-günstige-alternativen-für-100b671b-riesenmodelle-build-a--b--c)
6. [Direct-NVMe / P2PDMA / Radeon Pro SSG Deep Dive](#6-direct-nvme--p2pdma--radeon-pro-ssg-deep-dive)
   - [6.1 Verifizierte Specs der 2017er AMD Radeon Pro SSG & Quellenabgleich](#61-verifizierte-specs-der-2017er-amd-radeon-pro-ssg--quellenabgleich)
   - [6.2 Layer-Split vs. 4-Way Expert-Striping über PCIe Gen3/Gen4/Gen5](#62-layer-split-vs-4-way-expert-striping-über-pcie-gen3gen4gen5)
   - [6.3 Die 6-Ebenen-Direct-NVMe-Engine & GitHub-Referenzen](#63-die-6-ebenen-direct-nvme-engine--github-referenzen)
   - [6.4 Community-Stack für Legacy-AMD-GPUs (MI50 32 GB, gfx906)](#64-community-stack-für-legacy-amd-gpus-mi50-32-gb-gfx906)
7. [W-Phase Backlog (W1..W13, strikt 0 % verlustfrei) & Semantische Opt-In-Kategorie (Section 4)](#7-w-phase-backlog-w1w13-strikt-0--verlustfrei--semantische-opt-in-kategorie-section-4)
   - [7.1 Quellcode-Korrekturen & Deduplizierung gegen b12631 / Phase V8](#71-quellcode-korrekturen--deduplizierung-gegen-b12631--phase-v8)
   - [7.2 Gerankter W-Phase Backlog (W1..W13, 100 % verlustfrei)](#72-gerankter-w-phase-backlog-w1w13-100--verlustfrei)
   - [7.3 Semantische Opt-In-Kategorie (Section 4, strikt Gated Only)](#73-semantische-opt-in-kategorie-section-4-strikt-gated-only)
   - [7.4 Zwingende Architektur-Regeln (Inkling-2 Rel-Bias kq_b & Ausschluss-Katalog)](#74-zwingende-architektur-regeln-inkling-2-rel-bias-kq_b--ausschluss-katalog)
   - [7.5 Phase 2 nach der Kernel-Ausoptimierung: Agent-Harnessing mit Google Research Harness^2](#75-phase-2-nach-der-kernel-ausoptimierung-agent-harnessing-mit-google-research-harness2)
   - [7.6 Stage 2A Cross-Architecture Falsification (P1000 sm_61, T4 sm_75, L4 sm_89)](#76-stage-2a-cross-architecture-falsification-p1000-sm_61-t4-sm_75-l4-sm_89)
   - [7.7 6-Modell-Engpassaudit, Systemmodell-v3-Defekte & Wave-3 Silicon-Floor Roadmap](#77-6-modell-engpassaudit-systemmodell-v3-defekte--wave-3-silicon-floor-roadmap)
8. [Live-Protokoll-Log (Laufend aktualisiert)](#8-live-protokoll-log-laufend-aktualisiert)

---

## 1. System-Philosophie & Methodik (Orion Engineering Playbook)

Das lokale KI-Engineering auf Workstation Orion folgt einem streng physikalisch fundierten Prinzip: **Erst messen, gegen die harte Hardware-Roofline rechnen, dann exakt einen isolierten Slice bauen und gegen ein gnadenloses A/B-, Bit-Exakt- und Qualitäts-Gate prüfen.** Vermutungen, Einzelmessungen ohne Gegenprobe und ungetestete Konfigurationsmythen werden nicht akzeptiert.

### 1.1 Hardware-Roofline-First (Gemessene Decken auf Orion)

Jede Optimierungsidee wird vor der ersten Codezeile gegen die live auf dem ThinkPad P52 gemessenen physikalischen Grenzen geprüft (`orion-roofline-audit`):

| Hardware-Subsystem | Exakte Konfiguration auf Orion | Gemessene physikalische Decke | Wichtige Architektur-Eigenheiten |
| :--- | :--- | :--- | :--- |
| **GPU-VRAM (GDDR5)** | `4.031 MiB` GDDR5 128-bit @ `3004 MHz`, `512 KiB` L2 | **`82,39 GB/s`** D2D (`2,24x` DDR4) | VBIOS-Takte fest `[0, 0]`; harter Produktionsdeckel `< 3.900 MiB` Peak VRAM |
| **dGPU-Rechenwerk** | NVIDIA Quadro P1000 Mobile (`GP107GLM`, `sm_61` Pascal) | `~1,55 TFLOPS` FP32 / `~6,2 TOPS` INT8 | **`4 SMs`** (`512` Cores @ `1518 MHz`), **`65.536` Register/SM**, keine Tensor Cores, **`1/64` FP16-Rate**, **`1/4` `F2F.F32.F16`-Rate**, natives **`__dp4a`** |
| **Hauptspeicher (DDR4)** | `31.836 MiB` DDR4-2666 Dual-Channel | **`36,12..36,71 GB/s`** 6T Read (`21,69 GB/s` Copy) | `NVFP4` erreicht `~30,3 GB/s` (`82,5 %`), `Q5_K` `29,0 GB/s` (`79,0 %`), `Q8_0` `32,5 GB/s` (`88,5 %`) |
| **CPU-Rechenwerk & Caches** | Intel Core i7-8850H (`6C/12T`, `AVX2/FMA3/F16C`, `-99,61 mV` Core / `-75,20 mV` Cache) | **`744,2 GFLOPS`** FP32 Peak; L3 Read **`190,78 GB/s`** | `192 KiB` L1d, `192 KiB` L1i, `1,5 MiB` L2, `9 MiB` L3 Shared; `45 W` PL1 Default (`48 W` + IRQ-Steering via `orion-ai-boost on`) |
| **PCIe-Systembus** | PCIe Gen3 x16 zur Quadro P1000 | **`12,95 GB/s`** H2D pinned / **`13,03 GB/s`** D2H pinned (`6,89 GB/s` pageable) | `NVreg_EnableStreamMemOPs=1` + `NVreg_EnablePCIERelaxedOrderingMode=1` aktiv |
| **CPU->GPU Staging (NT-Copy)** | `1T AVX2 _mm256_stream_si256` über `2 x 4 MiB` Pinned-Ring | **`10,86 GB/s`** (`3 x 10,86 = 32,6 GB/s` = `89 %` DDR4-Bus) | Schlägt NVIDIA Pageable (`10,51 GB/s`), `1T memcpy` (`9,43 GB/s`), `2T..6T` NT-Stream (`10,06..9,10 GB/s`) und `cudaHostRegister` (`6,93 GB/s`) |
| **NVMe-Speicher** | Samsung 980 PRO `1 TB` (PCIe Gen3 x4) | **`3,0 GB/s`** `O_DIRECT` Read | Zero-Copy `mmap` für `12..20 GiB` MoE-GGUFs |
| **Integrierte GPU (iGPU)** | Intel UHD Graphics 630 (`Vulkan0`, 24 EUs @ `1150 MHz`, UMA `23,8 GiB`) | `~880 GFLOPS` FP16 (`int dot: 0`, keine Matrix-Cores) | Für LLMs `10x..28x` langsamer als `CUDA0`; reserviert für `gnome-shell` / `tern` / Sidecars |

#### Layer 0 Portable Silicon System Identification (`orion-opt-lab hw-probe v2`, `schema_version: 2.0.0`, Bare-Metal P52 `39,2 s`)

Die cross-model-auditierte Layer-0-Charakterisierung `orion-opt-lab hw-probe v2` (`schema_version: 2.0.0`, auditiert durch Neon Workflow + Claude Sonnet 5.5 High, live vermessen auf Bare-Metal ThinkPad P52 `i7-8850H` 6C/12T + `Quadro P1000 sm_61` in `39,2 s` sowie Colab T4) liefert die vollständige Silicon-Ground-Truth:

- **Unprivilegierte Hardware-Zähler:** `perf_event_open(2)` + lockless `rdpmc` Seqlock aktiv (`supported: true`, `used_rdpmc: true`, `running_ratio: 1.0`).
- **CPU-Speicher, Loaded Latency & DRAMA:** STREAM Read **`35,3 GB/s`** (v1: `35,24 GB/s`, DRAM Chase `70,1 ns`, TLB `4K->2M +11,44 ns`), Loaded Latency **`B_sat = 34,5 GB/s`**, **`B_k20 = 20,3 GB/s`**, **`N_eff = 69,2` Lines**; DRAMA Row-Conflict **`hit = 136,6 ns / conf = 148,2 ns (+11,6 ns)`**.
- **Aktives PCIe Gen3 x16 & gekoppelte IMC+DMA Contention:** **`H2D = 12,83 / D2H = 13,08 / Dup = 21,91 GB/s`** (**`81,4 %`** TLP Wire Efficiency, `Pin/Pag = 1,24x`; v1 Hockney `alpha = 6,76 us / beta = 12,64 GB/s / s_half = 83,4 KiB`); Coupled IMC **`H2D k_cpu_dma = 0,852 / k_dma_cpu = 0,988` (`sum = 33,32 GB/s`)**, **`D2H k_cpu_d2h = 0,763 / k_d2h_cpu = 1,001`** (v1 Stress-Cap `34,51 GB/s`, `k_cpu_dma = 0,702`).
- **Hardware-getriebener Probe-3 Overlap-Tensor:** **`E_mem = 0,968`** (`k_gpu_cpu = 0,9998`, `memory_pools_independent = True`, `h2d_d2h = 0,857`, `gpu_mem_h2d = 0,912`).
- **Split LogGP, Mapping & Power:** Stream **`o_s = 1,08 us / g = 1,30 us`** vs. CUDA Graph **`o_gl = 0,68 us / g = 0,58 us`** (**`R^2 = 0,99993`**; v1: Launch `6,62 us`, Event-Sync `9,67 us`, D2H-4B `6,45 us`, GDDR5 Read `88,03 GB/s`); Single-Write Mapped-Memory **`align <= 629 ns`**; NVML Sidecar + RAPL **`PL1 = 48 W / PL2 = 52 W`**, **`Shared-TDP = NO`**.

#### Pflicht-Roofline-Prüfung vor jedem Patch

1. **Exakte bewegte Bytes zählen:** Immer mit der *realen* schichtgruppenspezifischen Cache-Trefferrate rechnen. Beispiel `Inkling-2-Mini` (`128K, mc=1580`): `blk.0..19` (`NVFP4`) erzielt `~50 %` GPU-Cache-Treffer, während `blk.20..23` (`Q5_K`/`Q8_0`) bei nur `28` Slots auf `512` Experten lediglich `~5,5 %` Treffer erreicht (`~7,5` CPU-Experten/Call = `~194 MB/tok`).
2. **Sättigungsregel (`achieved_GB_s = actual_bytes / measured_time_s`):**
   - Läuft ein GPU-Kernel bereits bei `>= 70 GB/s` (`>= 85 %` von `82,39 GB/s`) oder ein CPU-`mmap`-MoE-Kernel bei `>= 29..32 GB/s` (`>= 80..88 %` von `36,71 GB/s`), bringt reines Mikro-Unrolling unter `< 0,2 ms/eval`. Echte Sprünge erfordern dann **weniger bewegte Bytes**, **Kernel-/Graph-Fusion**, **besseres Überlappen (Async Copy Engine / Shared-Expert-Overlap)** oder ein **anderes Datenlayout**.
3. **Kritische Pfad-Attribution:** Vor jeder Änderung Profile ziehen mit `ORION_SPLIT_PROFILE=1`, `ORION_SPLIT_PROFILE=2` (MoE-Copy-Aufschlüsselung) und `ORION_CPU_PROFILE=1` (Op-Zeit + OpenMP-Barrieren-Wartezeit).
   - `copy_wgt`: `ggml_backend_synchronize(CUDA0)` wartend auf GPU-Dense + `lru.plan` (`pcie_upload = 0,0 ms` im Steady-State unter deferred Copy Engine).
   - `copy_inp`: `ggml_backend_synchronize(CUDA0)` vor CPU-Attention-Splits (`~7,8 ms` nach Slice L1; reine PCIe-Drahtzeit bei `B=1` nur `~0,29 ms`, aber `24 MiB/Step` bei `B=8` und `384 MiB/ubatch` bei `ub=128`).
   - `gpu_launch`: `2,7..2,8 ms` über `104` Splits auf Inkling-2 bestehen zu `~95 %` aus NVIDIA-Treiber-`cudaGraphLaunch`-`ioctl`-Overhead (bewiesen durch Slice L2).

### 1.2 Single-Slice Measure-Hypothesize-Implement-Gate-Keep/Revert Loop

Der Orion-Optimierungsprozess adaptiert das evolutionäre Single-Slice-Muster (`karpathy/autoresearch` / `OpenEvolve`, kodifiziert in `orion-kernel-evolve/SKILL.md` und `orion-ab-gate/SKILL.md`):

```text
[1. MEASURE]       ORION_SPLIT_PROFILE=1/2 + ORION_CPU_PROFILE=1 auf Zielregime
       |
       v
[2. HYPOTHESIZE]   Exakte Byte-/FLOP-/Register-Rechnung gegen Hardware-Roofline
                   + Pruefung gegen Disproven-Ledger (keine toten Pfade wiederholen)
       |
       v
[3. IMPLEMENT]     Genau EIN minimaler, isolierter Slice + Runtime Kill-Switch
                   (ORION_DISABLE_<SLICE>=1 -> ON & OFF testen exakt dasselbe Binary)
       |
       v
[4. GATE]          a) Unit-Tests: test-backend-ops (CUDA0 + CPU), test-quantize-fns, test-llama-mmap
                   b) 3-Pair alternating interleaved A/B (ON/OFF, OFF/ON, ON/OFF) via ab_gate.py
                   c) Bit-Exakt-Paritaet + (bei Nicht-Identitaet) autoregressives
                      llama-perplexity --kl-divergence -ub 16 + logit_regression_gate.py
                   d) Live-Router Check: Peak VRAM < 3.900 MiB, 0 kB Worker-VmSwap
                   e) Independent Review / Adversarial Audit
       |
       v
[5. KEEP / REVERT] 3/3 Siege (oder sauberer Regime-Gewinn bei 0 Regressionen) + Parity PASS -> KEEP
                   Sonst (< 3/3, Rauschen, Drift, OOM, KLD-Regression) -> SOFORT REVERT + LOG
```

**Entscheidende Qualitätslehre aus Slice V4:** Ein Single-Batch-Prefill-KLD-Check (`-ub 512`) prüft nur die Vorwärtsrechnung ohne autoregressives KV-Feedback. Erst **`llama-perplexity --kl-divergence -ub 16`** deckt strukturelle KV- oder Loop-Degradationen zuverlässig auf (wie `+10,63 %` PPL / `KLD = 0,1378` bei Inkling-2 `last_loop`).

**Portables Multi-Hardware-Tooling (`orion-opt-lab`):** Unter `./tools/orion-opt-lab/` (komplett außerhalb von `llama.cpp`, `0` GPU-/Build-Konflikt, **`71/71` Unit-Tests PASS**) liegen die eigenständigen Analyse-, Statistik-, Domänen- und Governance-Werkzeuge für Orion und alle Zielplattformen:
- `wsp_inspect.py`: GGUF v2/v3 Weight-Space-Forensik inkl. Entropie-Bounds, Outlier/Kurtosis, SVD `r95`, Router-Metriken und automatischer Pitfall-Flags.
- `roofline_probe.py`: `B=1`-Ceiling-Rechner für `orion-p52`, `rtx-3090`, `strix-halo-128g` und `yoga7-6800u` inkl. `--detect-only`.
- `hw-probe v2` (`schema_version: 2.0.0`, Layer 0 Portable Silicon System Identification, Cross-Model Audited durch Neon Workflow + Claude Sonnet 5.5 High): misst direkt auf Bare-Metal (`39,2 s` auf P52; ebenso auf Colab T4 & L4) via unprivilegiertem `perf_event_open(2)` + lockless `rdpmc` Seqlock (`running_ratio: 1.0`) STREAM, Loaded Latency, DRAMA Row-Conflict, aktives PCIe Full-Duplex, Probe-3 Overlap-Tensor (`E_mem=0,968`), Coupled IMC (`H2D`/`D2H`), Split LogGP Stream vs. Graph (`R^2=0,99993`), Mapped-Memory-Align (`<= 629 ns`) und NVML/RAPL (`PL1=48 W / PL2=52 W`, `Shared-TDP=NO`).
- **5-Law Control Plane (`orion-opt-lab`, `71/71` Unit-Tests PASS, `vn_framework.py` von `2.428 -> 451 LOC` verschlankt):**
  - Module: `bubble-trace`, `dag-solve`, `cache-replay`, `spec-control`, `diagnose` (Top-Down `L4 -> L0` MECE `< 1e-6 us` Erhaltung + Gray-Box Residual/NIS + L1-Suppression) und `optimize` (gekoppelter per-Model Offline+Online `T_tok(theta; H_sem)` Solver mit pure-stdlib Full-Table GGUF Shared-Expert Auto-Detection und empirisch kalibrierten 4-MoE `w4_s3fifo` Zipf-Exponenten `0,246 / 0,283 / 0,319 / 0,402`).
  - **Live Zero-Shot-Validierung (`qwen36`):** `cand_prof2.jsonl` `T_obs = 167,25 ms` vs. `T_hat = 160,55 ms` (`r = +6,70 ms = 4,0 %`) sowie Extension `#2` Live-Audit `T_obs = 163,425 ms` vs. `T_hat = 158,010 ms` (**`3,31 %`**, `MODEL_VALIDATED`), `Primary Verdict: L4_CONTROL_BOUND`, **`100,00 %` MECE conserved**.
- `stats_gate.py`: Unsicherheits-, Telemetrie- & Rauschboden-Gate (`python3 -m orion_opt_lab stats ab` / `stats aa`, ab sofort Pflichtrichtlinie für alle A/B-Gates): exakte zweiseitige Student-t 95-%-CI (`df = N - 1`), deterministisches Bootstrap-CI, gepaarter Sign-Flip-Randomisierungs-p-Wert, `MDE_95%`, `N_needed`, `DRIFT_CONTAMINATED`, A/A-Null-Kalibrierung, `sample_telemetry()`, `clock_normalize()` (unterdrückt 45-W-PL1-Taktjitter), `NVIDIA/nvbench`-inspiriertes `adaptive_stop_decision()` (`STOP_WIN`, `STOP_REGRESSION`, `STOP_DRIFT_REWARM`, `CONTINUE_NEXT_PAIR`) sowie **`wait_for_cooldown()`** (`orion_opt_lab stats wait-cool --max-temp 80 --max-wait 30`, verhindert `DRIFT_CONTAMINATED` durch `99..100 C` Build-Restwärme) und **`binary_sha256()`** (`orion_opt_lab stats bin-hash <binary>`, verhindert doppelte 11K-Testläufe derselben Binary).
- `perf_gate.py`: CPU-Gegenstück zu `ptx_gate.py` (`perf stat -x ,` oder privilegienfreies `rusage` + Takt-/Temp-Sampling mit automatischer Diagnose für `LOW_IPC_MEM_BOUND`, `HIGH_CACHE_MISS_OR_FALSE_SHARING`, `HIGH_BRANCH_MISS`, `PL1_CPU_THERMAL_THROTTLING`, `OS_CONTENTION_CTX_SW`).
- `doe_tuner.py`: 2-stufiges Design of Experiments nach `bigattichouse/llama-optimize` (Morris Elementary Effects `mu*`/`mu`/`sigma` + Taguchi Orthogonal Arrays `L4/L8/L9/L16`, z. B. `L9` = `9` statt `81` Grid-Läufe = `9x` weniger Benchmarks; Presets `orion-moe-spec`, `rtx3090-gpu`, `strix-halo-uma`).
- `domain_bench.py`: Anwendungs-adaptives Spekulieren & On-Policy Self-Distillation (`domain list|export|classify|distill`): 4 feste Anwendungs-Suiten (`code_edit`, `german_prose`, `json_agent`, `long_rag`), deterministischer Request-Klassifikator und On-Policy Self-Distillation Collector (erzeugt ChatML-JSONL aus der exakten Zielverteilung `p_target` eines OpenAI-Endpunkts für 10-MiB Domain-Drafter-LoRAs auf RTX 3090 / Strix Halo bei `0 %` Basismodell-Änderung).
- **Erweiterte Verifikations-, Evolutions- & Export-Module (`orion-opt-lab`):**
  - `test-shard` & `gate`: geshardete Unit-Test-Ausführung und automatisierte Gate-Orchestrierung.
  - `cuda-bench` / `orion_nvbench_lite.cuh`: leichtgewichtiges CUDA-Mikrobenchmark-Harness mit **2x-L2-Cache-Flush** für saubere, reproduzierbare Kernel-Messungen.
  - `evolve`: **MAP-Elites** Evolutions-Loop mit **5-Stufen-Anti-Cheat-Verifikation** für deterministische Kernel- und Konfigurationssuche.
  - `export-patches` + GitHub Privacy-CI: sauberer Patch-Export ohne lokale Pfade/Secrets sowie **Ready-to-Run Kits** unter `configs/rtx-3090/` und `configs/strix-halo-128g/`.
  - **Build-Beschleuniger:** `ccache 4.14.3` + `mold 3.0.0` (verifiziert ab Cand 4: inkrementeller Rebuild + Relink von `quants.c` in **`3,89 s`**, `515/515` cacheable calls) + `NVCC_PREPEND_FLAGS="--threads 0"` (parallele PTX-/CUDA-Kompilierung).
  - **Empirisch kalibrierter A/A-Rauschboden auf Orion (`stats aa`):** `qwen36-35b-dflash tg`: **`CV = 0,525 %`**, `paired_diff_std = 0,648 %`; `Qwen3.6-35B pp128`: **`CV = 2,310 %`**, `paired_diff_std = 1,975 %`.
- `ledger.py` + `ledger/orion_runs.chained.jsonl`: SHA-256 Hash-Chained Anti-Cheat-Ledger (**`41` verifizierte Einträge**, Wave 2 `#34..#40` vollständig abgeschlossen, Head **`aa86e78970`**, laufend fortgeschrieben in Kapitel 8).
- **Aktualisierte Globale Skills & Agent-Standards:** `orion-ab-gate/SKILL.md`, `orion-kernel-evolve/SKILL.md` und `inference/antigravity-agent.md` wurden auf den neuen Standard gehoben (`stats ab/aa`, `wait-cool`, `bin-hash`, `< 5 s` Fast-Path, Pflicht-`de_uml`, autoregressiver KLD `-ub 16`, Pipelined Read-Only Pre-Exploration, Rollenzuordnung `claude-opus-5-5` + `gemini-4-hydrogen`).
- **Verifizierte Methodik- & Profiling-Referenz-Repos:** `NVIDIA/nvbench`, `golang/perf` (`benchstat`), `RightNow-AI/autokernel`, `RRZE-HPC/likwid`, `ROCm/rocprofiler-compute`, `SakanaAI/ShinkaEvolve`, `flashinfer-ai/flashinfer-bench`, `ScalingIntelligence/KernelBench`.

### 1.3 Hard Invariants & Reproduzierbare Gate-Kommandos

Folgende Invarianten gelten ausnahmslos für alle Arbeiten im Orion-Stack (`./inference/CONSTRAINTS.md`):

1. **0 % Qualitätsverlust als Default:** Verlustfreie Quantisierung (`UD-Q4_K_M`, `UD-Q4_K_S`, `QAD-Q4_0`, `QAT UD-Q4_K_XL`, `Q8_0`), `Top-8` Routing, `q8_0/q8_0` KV (bzw. strikt präziseres natives `f16/f16` KV auf `gemma4-e2b`), volle Loop-Tiefe (`3` Pässe bei Inkling-2). Verlustbehaftete Fast-Modi sind strikt opt-in.
2. **Speichergrenzen:** **`Peak VRAM < 3.900 MiB`** und **`Worker VmSwap = 0 KiB`** (`Delta-Swap <= 0 MiB`) auf jedem einzelnen Live-Preset.
3. **Kein `sudo` durch Agenten:** System-Tuning (`sudo /usr/local/sbin/orion-ai-boost on`, `scx_lavd`) führt ausschließlich der Nutzer manuell aus.
4. **Kein `llm-ctl.sh restart`:** `llm-ctl.sh` bevorzugt das Referenz-Binary `llama.cpp-opt`. Änderungen an `models.ini` werden immer per Hot-Reload aktiviert (`GET http://127.0.0.1:8081/models?reload=1`) und über `sync-presets.py` synchronisiert.
5. **Sauberer `PATH` beim Bauen:** Immer `export PATH=/usr/bin:/bin:/opt/cuda/bin` setzen, damit `~/.local/bin/as` (bzw. `.orchestra/bin/as`) den GNU-Assembler `as` nicht überschattet.
6. **Core-Dump- & Disk-Schutz:** Jeden `llama-*`- und `test-*`-Aufruf mit **`ulimit -c 0`** starten; mindestens `>= 5 GiB` freier Platz unter `<workspace>`.
7. **Unantastbare Referenzen:** `./llama.cpp-opt` und `./tests/inkling_e2e/` niemals editieren.
8. **Netzwerk & Dienste:** **Port `11434` strikt geschlossen** (`0` Ollama-Prozesse), Bindung ausschließlich `127.0.0.1`.
9. **Sauberer GPU-Leerlauf:** Nach jedem Lauf alle Modelle entladen (`POST http://127.0.0.1:8081/models/unload`), sodass die Quadro P1000 in den sauberen Idle zurückkehrt (**`~132..136 MiB`** reiner Treiber-Idle; mit Vulkan-Desktop-Client wie `tern` `~153..266 MiB`, per `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json` auf Intel UHD 630 auslagerbar).

#### Reproduzierbare Gate-Kommandos (Referenz)

```bash
# 1. Build (PATH gegen ~/.local/bin/as bzw. .orchestra/bin/as absichern)
export PATH=/usr/bin:/bin:/opt/cuda/bin
cmake --build ./llama.cpp/build \
  --target llama-cli llama-server llama-bench test-backend-ops -j6

# 2. Unit-Tests (ohne ^(...)$-Regex-Anker bei test-backend-ops -o!)
ulimit -c 0
BIN=./llama.cpp/build/bin
$BIN/test-backend-ops test -b CUDA0 -o 'MUL_MAT$|MUL_MAT_ID|SSM_CONV|RMS_NORM|SOFT_MAX|SUB|CPY|CONCAT|FLASH_ATTN_EXT|SWIGLU|GLU'
$BIN/test-backend-ops test -b CPU -o 'MUL_MAT$|MUL_MAT_ID|FLASH_ATTN_EXT|GLU|ADD$|MUL$'
$BIN/test-quantize-fns
$BIN/test-llama-mmap

# 3. 3-Pair Alternating Interleaved A/B + Bit-Exakt-Paritaet
ulimit -c 0
python3 ./inference/autotune/orion_opt/ab_gate.py \
  --name "<Slice-Name>" \
  --off-env "ORION_DISABLE_<SLICE>=1" \
  --pairs 3 --tokens 128

# 4. Autoregressives KLD-Qualitaets-Gate (immer -ub 16, nicht nur ub=512!)
ulimit -c 0
$BIN/llama-perplexity -m <MODEL.gguf> -f <WIKITEXT_SAMPLE.txt> \
  --kl-divergence -ub 16 --kl-divergence-base <BASE_LOGITS.kld>

# 5. Live-Router Hot-Reload & Clean-Idle Unload
curl -sf "http://127.0.0.1:8081/models?reload=1"
curl -sf -X POST "http://127.0.0.1:8081/models/unload" -H "Content-Type: application/json" -d '{}'
```

---

## 2. Workstation Orion (ThinkPad P52): Komplette Modell- & Slice-Bilanz

### 2.1 Vorher-Nachher-Bilanz aller 6 Modellfamilien

Alle Werte wurden live auf Workstation Orion (ThinkPad P52, `llama.cpp b12631 + Orion Slices`, `Peak VRAM < 3.900 MiB`, `0 KiB` Worker-`VmSwap`, `100 %` verlustfrei) verifiziert:

| Modellfamilie & GGUF | Start-Baseline (Decode / Prefill) | Aktueller Live-Endstand (Wave 2 COMPLETE) | Gesamtgewinn vs. Start | Peak VRAM | Besonderheiten / Aktiver Stand |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Qwen3.6-35B-A3B**<br>`UD-Q4_K_S` (`19,46 GiB`, `117x Q4_K + 3x Q6_K`, 256 Exp) | Plain (`IQ4_XS`, `mc=300`):<br>`tg 11,07 t/s`<br>`pp ~36 t/s` | **Plain (`24K`):** `tg 19,26 -> 20,38 t/s` (`+5,8 %` mit `W1`, `STAT_WIN +2,48 % +/- 1,55 %`; `iso_replay_35b` `mc=900`: **`-212 MiB` VRAM**, `tg 20,52`, `pp 78,52` / Peak `190,7 t/s`)<br>**DFlash2 (`16K`, `mc=510`, `n_max=3`, `acc=85,0 %`):** `tg 26,83 t/s` / `pp 173,9+ t/s`; Cand 3C-1 `de_uml +20,77 %` / `en_tech +2,83 %`; Cand 3C-2 `code_refactor +12,58 %`; **`W1`: `-156 MiB` VRAM**; **`W4` (`#36`):** `agg_tg +4,56 %` & `json_agent +9,19 %`; **Goal `#2`/L2 (`#37`):** `prefill_128_pp +19,41 %`, `agg_pp +10,06 %`; **`W8` Async PipeSpec:** **`24,34 -> 25,43 t/s` (`+4,51 %`, `3/3`, `BIT_EXACT`, `3.639 MiB`)**, 50-Turn Stress `50/50 PASS` (`0` Resets, `3.693 MiB`)<br>**128K (`mc=1550`, DDR4-KV):** `10K` Ctx `pp 93,75 t/s` (`+95,8 %`) / `tg 11,86 t/s` (`+46,7 %`); **128K-DFlash:** Tech-Prompt **`17,33 t/s`** | Plain: **`+84 %`** tg / **`5,3x`** pp<br>DFlash2: **`+142 %` (`2,42x`)** tg + **`W4` `+4,56..+9,19 %`** + **Goal `#2` `+19,41 %` pp** + **`W8` `+4,51 %`**<br>VRAM (`W1`): **`-156..-212 MiB`** | `3.596 MiB` Plain (`mc=900`, `W1`)<br>`3.639..3.693 MiB` DFlash (`W8` / 50-Turn)<br>`3.850 MiB` 128K<br>`3.755..3.778 MiB` 128K-DFlash | **Wave 2 COMPLETE (`#34..#40`):** `W1` `ReplaySSM`, `W4` `S3-FIFO` + Heatmap (live in `models.ini`), Goal `#2`/L2, **`W8` PipeSpec** & `W14` `qwen3-0.6b` LoRA (`r=8` `9,65 MiB`: `+5,11..+6,87 pp`, `code_refactor 94,12 %`), `0 kB` Swap |
| **LFM2.5-24B-A2B**<br>Offizielles LiquidAI `QAD-Q4_0` (`12,65 GiB`, `114x Q4_0`, 64 Exp) | Plain (`Q4_K_M`, `3.816 MiB`):<br>`tg 19,7 t/s`<br>`pp 34,0 t/s` | **Plain (`48K`, `mc=2250`):** `tg 27,2..29,8 t/s` (A/B `28,26`) / `pp 263,9..274,3 t/s`<br>**DSpark-Q4_0 (`40K`, `mc=1820`, `-otd markov_w1` CPU, `n_max=3` Optimum):** `tg 25,7..26,7 t/s` (`acc=59,6 %`) / `pp 255,1+ t/s`; **`W4` (`#36`):** **`cold_de +9,52 % +/- 6,90 %`** (`3/3 STAT_WIN`); **Goal `#2`/L2 (`#37`):** **`agg_tg +1,33 %`** / **`agg_pp +7,34 %`**; **`W8`:** `-1,03 %` NEUTRAL (`BIT_EXACT`, `3.843 MiB`)<br>**4,2K-Ctx (V8):** DSpark **`+14,50 %`** (`18,35 -> 21,01 t/s`) | Plain: **`+51 %`** tg / **`8,1x`** pp<br>DSpark (`W4` Cold): **`+9,52 %`**; Goal `#2`: **`+1,33 %` tg / `+7,34 %` pp** | `3.779 MiB` Plain<br>`3.837..3.851 MiB` DSpark (`W4`/Goal `#2`/`W8`) | `QAD-Q4_0` + `W4` Heatmap live in `models.ini` + Goal `#2`/L2 + `W14` `lfm2-350m` LoRA (`r=8` `5,11 MiB`: `+8,19..+12,08 pp`, `json_agent 90,60 %`), `0 kB` Swap |
| **Gemma-4-26B-A4B-it-qat**<br>`QAT UD-Q4_K_XL` (`13,27 GiB`, `60x Q4_0`, 128 Exp) | Plain (`mc=650`, `ub=1024`):<br>`tg 18,2..19,2 t/s`<br>`pp 43,4 t/s` | **Plain (`32K`, `q8_0/q8_0` KV, `mc=1520`, `ub=512`):** `tg 23,0..23,7 t/s` / `pp 158,3..184,3 t/s`<br>**MTP (`32K`, `mc=1100`, `n_max=2` Optimum, `acc=78,6 %`):** `tg 26,4..27,3 t/s` / `pp 164,0+ t/s`; Cand 3C-2 `code_refactor +5,63 %`; **`W4` (`#36`):** **`agg_tg +4,18 %`**, **`cold_de +10,61..+11,07 %`** (`3/3`); **Goal `#2`/L2 (`#37`):** `4/4 BIT_EXACT`; **`W8`:** `shares_memory()` Auto-Bypass verifiziert (`+2,15 %`, `BIT_EXACT`, `3.837 MiB`)<br>**4K-Ctx (`V8` + `W3`):** V8 `+3,97 %`; **`W3` (`D=512`):** **`long_4k_tg +6,01 %`** (`18,35 -> 19,64 t/s`, **`-16 MiB` VRAM**) | Plain: **`+25 %`** tg / **`4,2x`** pp<br>MTP: **`+42 %`** tg + **`W4` `+4,18..+11,07 %`**<br>4K (`W3`): **`+6,01 %`** tg / **`-16 MiB`** | `3.817 MiB` Plain<br>`3.829..3.863 MiB` MTP (`3.837 MiB` `W8`-Bypass) | `W3` (`D=512` `2,96x..3,00x`), `W4` Heatmap live in `models.ini`, Goal `#2`/L2 & `W8` Auto-Bypass aktiv (`0 kB` Swap); Exp 4A deckt `14x` Router-Tile-Sensitivität auf (Wave-3 `F32`-Pinning) |
| **Inkling-2-Mini**<br>`UD-Q4_K_M` (`15,47 GiB`, `40x NVFP4`, 3-Loop 48L, 128 Exp) | Solo (`Q4_K_M` / `IQ4_XS`):<br>`tg 8,52 / 8,58 t/s`<br>`pp 26,9..31,5 t/s` | **Solo 256K (`inkling2-q4km-128k-solo`, `mc=2050`, `ub=512`):** `tg 12,07 t/s` / `pp 73,7 t/s`; **`W4` (`#36`):** `W4B` **`+3,18 %` cold / `+22,1 %` pp** (`-27,9 %` PCIe-Uploads in Exp 2); **Goal `#2`/L2 (`#37`):** **`agg_tg +0,97 %`**, **`agg_pp +7,14 %`**, **`prefill_128_pp +4,72 %`** (`3/3`, `4/4 BIT_EXACT`)<br>**8-Slot 128K/256K (`mc=1560`, `sps=0.5`, `ub=256`):** `tg 16,7..17,0 t/s` (Aggregat bis `18,34 t/s`) / `pp 64,4 t/s` | Solo: **`+42 %`** tg / **`2,7x` (`+174 %`)** pp (`W4B` `+22,1 %` pp; Goal `#2` **`+7,14 %` pp / `+0,97 %` tg**) | `3.795..3.867 MiB` (`W4`/Goal `#2`) | Hybrid-ISWA (40 SWA GPU + 8 Global DDR4), `0 KiB` Swap bei `256K`; `W4` Heatmap live in `models.ini`; `W7` auf Colab L4 falsifiziert; Wave-3 Fokus: Hybrid CUDA Graphs (`3,15 ms/ev`) & `copy_inp/copy_wgt` |
| **Gemma-4-E2B-it-qat**<br>`QAT UD-Q4_K_XL` (`2,44 GiB`, 100 % GPU + CPU-PLE) | `64K` Baseline:<br>`tg ~35,0 t/s`<br>`pp 668 t/s` | **Plain (`128K`, natives `f16/f16` KV):** `tg 40,95..42,10 t/s` / `pp 1.220..1.440 t/s`<br>**3,5K-Ctx (V5c):** **`+21,82 %`** (`30,32 -> 36,93 t/s`)<br>**MTP (`gemma4-e2b-mtp`, Cand 8 + Wave 2 `W3`):** 7-Prompt `domain_bench` **`41,85 -> 71,50 t/s` (`+70,8 %`)** (`en_tech` `48,58..56,76`, `de_uml` `49,88..51,89`, `code_cpp_refactor` bis **`69,17 t/s`**); **`W3` (`D=512 fattn-vec`)**: `short_tg` **`+0,92 % +/- 0,35 %`** (`3/3 STAT_WIN`), `long_4k_tg` **`+1,34 %`** (`3/3`, `BIT_EXACT`) | Plain: **`+20 %`** tg / **`+115 %`** pp<br>MTP: **`+70,8 %` (`2,04x` vs. Start)**<br>`W3`: **`+0,92..+1,34 %`** + **`1,78x`** höhere FP32-Präzision | `2.416 MiB` Plain<br>**`2.650..2.759 MiB`** MTP (`2.514 MiB` App mit `W3`) | Natives `f16/f16` KV (`0 MiB` Draft-KV über Target-Layer `33/34`, `Mean KLD = -0.000000`, `4/4` Logit-Gate PASS); **`W3`** `1,78x` näher an exakter `-fa off` FP32-Referenz als Upstream `fattn-tile` (PPL-Delta `+0,0784` vs. `+0,1395`), `> 1,1 GiB` VRAM-Reserve |
| **LFM3-1.7B-Q8_0**<br>`Q8_0` (`1,72 GiB`, 100 % GPU, `160K`) | Baseline:<br>`tg 25,78 t/s`<br>`pp 639,83 t/s` | **Plain (`160K`, `ub=512` + `ngram`):** `tg 35,0..37,3 t/s` (A/B `37,27`) / `pp 711..798 t/s`<br>**DSpark (`32K`, `ub=512`, `n_max=5` Optimum, `V5d` + Cand 3C-1):** `de_uml` **`+61,17 %`**, `en_tech` **`+6,32 %`**, `code_cpp` **`+4,10 %`** (alle `STAT_WIN`) | Plain: **`+45 %`** tg<br>DSpark `de_uml`: **`+61,17 %`** (3C-1) | `3.476 MiB` Plain<br>`2.828..2.883 MiB` DSpark | **98 % GDDR5-Sättigung (`80,7 GB/s` von `82,39 GB/s`)** durch Slice U1; Cand 3C-1 (`AUDITED CLEAN`) + `3B` bestätigt `n_max=5` |

### 2.2 Chronologische Tabelle aller KEPT Slices (Start bis heute)

Alle aufgeführten Produktiv-Slices sind `100 %` verlustfrei (Ausnahme: explizit markierter Opt-in-Modus `O1` mit Default `OFF`), unit-getestet und per 3-Pair alternating A/B verifiziert:

| Slice / Phase | Ziel-Dateien & Kill-Switch | Technischer Mechanismus | Verifizierter Effekt auf Orion (P52) |
| :--- | :--- | :--- | :--- |
| **Slices 1..10** (inkl. `B..K`, `H4/H6a`, `I1..I3b`, `J1`, `K2b`, `K3a`, `K4a/K4b`) | `mmvq.cu`, `ggml-cpu`, `ops.cpp`, `llama-moe-cache.cpp`, `ssm-conv.cu`, `fattn-common.cuh` | `sm_61` `NVFP4`, `Q8_0` `LDG.32` (`72,7 GB/s`), AVX2 Lo/Hi-`NVFP4` (`32,5 GB/s`), fusionierte CPU-MoE-Pipeline (`900 -> 318` Barrieren), Async Copy-Engine MoE-Cache (`0,0 ms` Steady-State-Stall), `192/192` `ShortConv` fused, AVX2 `Q8_0` FA (`4,61x`) | `Inkling-2-Mini`: Decode `8,52 -> 11,7 t/s` (`+37 %`), `19,2K` Deep-Decode `6,1 -> 8,3..8,48 t/s` (`+36 %`), `pp128` `39,25 t/s` (`2,6x`), 8-Slot bis `17,0..18,3 t/s` |
| **Slice E1 / E2** | `fattn-vec-rel.cuh`, `llama-kv-cache.cpp` | Fused Rel-Bias SWA FlashAttention + Hybrid-ISWA (`40` SWA-Layer GPU + `8` Global-Layer DDR4) | Schaltet **`128K` & `256K` Kontext** auf 4-GiB-GPU frei bei `0 KiB` Swap und schlägt `8K..32K` 100 %-GPU-Layouts durch größeren MoE-Cache |
| **Slice L1** | `ggml-cuda.cu`, `ggml-backend.cpp` | Zero-Sync Async Pinned `2 MiB` H2D Staging (eliminiert alle `57` blockierenden CPU->GPU-Syncs) | `copy_inp` **`13,88 -> 7,81 ms`** (`-6,07 ms`!), `-0,69 ms/ev` netto (`3/3`, bit-exakt), `16K` Deep-Decode `8,09 -> 8,48 t/s` |
| **Slice O1** *(Opt-in)* | `ORION_MOE_TOP_P` / `--moe-top-p` + `--moe-min-k` (Default `1.0` = OFF) | Dynamisches Wahrscheinlichkeits-Top-p MoE-Routing für explizite Turbo-Läufe | Standard `OFF` (`100 %` bit-exakt); Opt-in Turbo: `Inkling-2` `12,10 -> 14,70 t/s` (`top_p=0.65, min_k=3`), `LFM2.5` `22,2 -> 25,5 t/s` (`top_p=0.80, min_k=2`) |
| **Slice P1** | `llama-graph.cpp`, `gemma4.cpp`, `qwen35moe.cpp`<br>`ORION_DISABLE_SHARED_EXPERT_OVERLAP=1` | GPU Shared-Expert (`cur_mlp` / `ffn_shexp`) im asynchronen GPU-MoE-Split direkt vor CPU-MoE-Misses ausführen | `3/3`, `100 %` bit-exakt: `Gemma-4-26B` **`19,23 -> 21,17 t/s` (`+10,1 %`)**, `Qwen3.6-35B` **`14,70 -> 15,30 t/s` (`+4,1 %`)** |
| **Slice Q1** | `arch/x86/quants.c`, `ggml-cpu.c`<br>`ORION_DISABLE_Q1_AVX2=1` | Multi-Row AVX2 GEMV + 4-Token GEMM für `Q4_0`, `Q4_K`, `Q6_K` (`1270/1270` CPU `MUL_MAT_ID` Tests PASS) | `Gemma-4-26B` pp `+9,0..9,7 %`, `cpu_exec -6,0..-8,3 %`; `LFM2.5` pp `+5,9..6,0 %`, `100 %` bit-exakt |
| **Slice R1** | `arch/x86/quants.c`, `ggml-cpu.c`<br>`ORION_DISABLE_R1_Q40_OPT=1` | `Q4_0` 2-Row x 4-Token Register-Tiled AVX2 GEMM + `chunk_size=64` (`Q4_0`) / `32` (`Q4_K/Q6_K/NVFP4`) bei `nr1 > 1` | `3/3`, `100 %` bit-exakt, `0,0 %` tg-Regression: CPU-Prefill `Gemma-4-26B` **`+25,3..27,2 %`** (`55,8 -> 71,1 t/s`), `LFM2.5-QAD-Q4_0` **`+33,8 %`** (`64,9 -> 86,8 t/s`) |
| **Slice R2** | `ggml-cuda.cu` | Capped GPU `op-offload` (`MIN_BATCH=64`, `MAX_TENSOR_MIB=180` auf `<= 4,5 GiB` GPUs) | Schaltet GPU-MMQ-Prefill ohne 4-GiB-OOM frei: `LFM2.5` pp **`57 -> 187,5 t/s` (`3,3x`)**, `Qwen3.6` pp **`88,8 -> 136,5 t/s` (`+53,7 %`)** |
| **Slice R5a** | `llama-context.cpp`<br>`ORION_DISABLE_R5_TB_THRESH=1` | Schaltet erst ab `ubatch.n_tokens > 8` (statt `> 1`) auf `n_threads_batch` um | Erlaubt `threads-batch = 12` für Prefill, ohne `B=2..5` Speculative-Verify oder `B=8` SoT-Decode durch SMT-Thrashing zu bremsen |
| **Slice S1a + S1b** | `ggml-backend.cpp`, `ggml-cuda.cu`, `llama-moe-cache.cpp`<br>`ORION_DISABLE_S1_BORROW_SCRATCH=1`, `ORION_DISABLE_S1B_ASYNC_PREFETCH=1` | Zero-VRAM MoE-Cache-Borrowing (`>= 1 MiB` strikt vor `borrow_limit_node`) + Multi-Split Looped Op-Offload + Async Double-Buffered Copy-Engine Prefetch (`cudaStreamNonBlocking`, `2 x 4 MiB` Ring, `pf_compute_has[0..1]` bleibt chunk-übergreifend aktiv) | `0 MiB` Extra-VRAM, `100 %` multi-chunk bit-exakt: `Gemma-4-26B` pp **`70,2 -> 184,3 t/s` (`2,6x`)**, `LFM2.5` pp **`187,5 -> 274,3 t/s` (`+46 %`)**, `Qwen3.6` pp **`+22 %`**, `Inkling-2` pp **`+59 %`** |
| **Slice S2** | `ggml-cpu.c`<br>`ORION_DISABLE_S2_GATE_UP_FUSE=1` | CPU Single-Pass Fusion `MUL_MAT_ID(gate) + MUL_MAT_ID(up) + GLU(SWIGLU)` | OpenMP-Barrieren **`-40 %`** (`24.454 -> 14.724` LFM2.5, `25.734 -> 15.492` Qwen3.6), CPU-Zeit **`-6,5 %`**, `231/231` Tests PASS |
| **Slice T1** | `fattn-vec-rel.cuh`, `fattn.cu`<br>`ORION_DISABLE_T1_TILE_REL=1` | Tiled GQA FlashAttention (`DKQ=DV=128, ncols=32`) mit fused Inkling-2 `rel_bias` (`<= 32 MiB` F16-KV-Cap für 64K/96K-Sicherheit) | `FLASH_ATTN_EXT` **`25,2x`** schneller (`23.335 -> 926 ms` auf `1.079` Tok): `Inkling-2` pp **`28,67 -> 67,41 t/s` (`+135,2 %`, Live `73,7 t/s`)**, `0 MiB` Extra-VRAM |
| **Slice T2** | `ggml-cuda.cu`, `llama-moe-cache.cpp`<br>`ORION_DISABLE_T2_ADAPTIVE_MIN_BATCH=1` | Adaptive MoE `op_offload_min_batch` (`160` Qwen3.6, `136` Inkling-2, `104` LFM2.5, `88` Gemma-4-26B) | Vermeidet PCIe-Upload-Boden bei mittleren Batches und schont den warmen MoE-Cache: `~95`-Tok-Chat `Qwen3.6` pp **`+51,8 %`** / tg `+2,6 %`, `Inkling-2` pp **`+40,0 %`** / tg `+5,0 %`, `LFM2.5` pp `+5,5 %` / tg **`+10,6 %`** |
| **Slice T3** | `ggml-backend.cpp`, `ggml-cuda.cu`<br>`ORION_DISABLE_T3_NT_COPY=1` | `1T AVX2 _mm256_stream_si256` Non-Temporal Copy (`ggml_orion_nt_memcpy`) für S1b-Staging | Staging **`9,43 -> 10,86 GB/s` (`+15,2 %`)**: `Qwen3.6` pp **`+11,0 %`** (`171,81 -> 190,65 t/s`), `LFM2.5` pp **`+13,3 %`** (`174,30 -> 197,41 t/s`) |
| **Slice T4** | `mmvq.cu`<br>`ORION_DISABLE_T4_Q6K_WR=1` | `Q6_K` `lm_head` `warp_rows` auf `sm_61` (`71/71` CUDA `Q6_K` Tests PASS) | `Qwen3.6` `lm_head` `8,74 -> 7,73 ms`: tg **`+2,67 %`** (`17,50 -> 17,97 t/s`); `LFM2.5` tg **`+1,65 %`** (`26,32 -> 26,76 t/s`) |
| **Slice U1** | `mmvq.cu`<br>`ORION_DISABLE_U1_MMVQ=1` | `sm_61` MMVQ: `Q4_0 ldg32 + warp_rows`, `Q8_0` 2x-Unroll (**`80,7 GB/s = 98 % GDDR5`**) + `warp_rows >= 256`, `Q4_K warp_rows >= 256` (`40..48` Regs, `0` Spill) | **`15/15` A/B-Siege** über alle 5 Modelle: `gemma4-e2b +8,69 %`, `gemma4-26b +6,44 %`, `lfm24b +5,37 %`, `lfm3 +5,36 %`, `qwen36-35b +3,16 %` |
| **Slice U2** | `gated_delta_net.cu`<br>`ORION_DISABLE_U2_GDN=1` | `sm_61` Pascal Gated Delta Net: `vec4_1cpw` (`T <= 8`, `48` Regs, `62,5 %` Occ) + `2cpw_smem` (`T > 8`, `B_TOK=4`, `64` Regs, `4.128 B` SMEM, `0 B` Spill) | `84/84` Tests, `100 %` bit-exakt, kumulativ auf U1 (`Qwen3.6`): pp **`+4,23 %`** (`173,61 -> 180,95 t/s`), tg **`+3,36 %`** (`17,85 -> 18,45 t/s`) |
| **Slice U4a + U4b** | `mmvq.cu`, `mmq.cuh`<br>`ORION_DISABLE_U4A_MOE_Q40=1`, `ORION_DISABLE_U4B_MMQ_J8=1` | `U4a`: `mul_mat_vec_q_moe` `Q4_0 ldg32` (`40` Regs, `75 %` Occ, `+12,1 %` isoliert); `U4b`: DP4A `MMQ J=8` Idle-Warp-Skip (`+18..37 %` bei `n=2, 4`, `0 %` Reg. bei `n=8`) | **`12/12` Drafter-Siege**, `100 %` bit-exakt: `qwen36-35b-dflash` **`+9,12 %`** (`21,53 -> 23,50`), `gemma4-26b-mtp` **`+8,20 %`** (`23,37 -> 25,28`), `lfm24b-dflash` **`+4,68 %`**, `lfm3-dflash` **`+2,07 %`** |
| **Slice V1 + Tight-VRAM-Guard** | `ggml-cuda.cu`, `common.cuh`, `llama-context.h/cpp`<br>`ORION_DISABLE_V1_CUDA_GRAPH=1` | Begrenzter Multi-Shape CUDA-Graph-Cache `(first_node_ptr, shape_sig)` (`K=4` single / `K=2` multi) + 3. `gf_res_prev`-Arena + Tight-VRAM-Guard (`cap=1` bei `distinct_ptrs > 4` & `free < 288 MiB`, globale Eviction `< 192 MiB`, OOM-Retry) | Eliminiert `82 -> 0` `inject/draft` Warmup-Resets: `qwen36-35b-dflash` Live **`23,04 -> 26,83 t/s`**, `inkling2-q4km-128k-solo` Live **`11,56 -> 12,07 t/s`** |
| **Slice V5a / V5c / V5d** | `models.ini`, `sync-presets.py` | `V5a`: `DSpark-Q4_0` (`191,5` vs. `625,1 MiB` F16) + `-otd markov_w1.weight=CPU` + `mc 1650 -> 1820`; `V5c`: natives `f16/f16` KV auf `gemma4-e2b`; `V5d`: `lfm3-dflash ub=512` | `V5a`: `lfm24b-dflash` **`+4,25 %`** (`25,60 -> 26,69 t/s`); `V5c`: `gemma4-e2b` **`+7,20 %`** kurz (`42,10 t/s`) / **`+21,82 %`** bei `3,5K` Ctx (`36,93 t/s`, `2.416 MiB`); `V5d`: **`-112 MiB`** VRAM |
| **Slice V6** | `ggml-cpu.c`<br>`ORION_DISABLE_V6_CPU_FUSE=1` | CPU MoE Merged `ffn_gate_up_exps` + `GeGLU` & `B <= 512` CPU-Prefill-Fusion (`1.270/1.270 + 36/36` Tests) | `qwen36-35b` `B=128` CPU-Prefill **`+13,27 %`** (`83,1 -> 94,1 t/s`), `gemma4-26b-mtp` **`+0,51 %`** (`27,19 -> 27,33 t/s`), `100 %` bit-exakt |
| **Slice V8** | `fattn-common.cuh`, `fattn-vec.cuh`, `fattn.cu`<br>`ORION_DISABLE_V8_FATTN_GQA=1` | Nativer Pascal `sm_61` GQA-Grouped FlashAttention Decode (`ncols <= 4` spill-frei, gehoistete `Q8_0`/`F16` Multi-Query K-Loads; `7.815/7.815` CUDA0 Tests, Kernel bis `2,29x`) | `4,2K`-Ctx E2E (`100 %` bit-exakt, `0 MiB` Extra-VRAM): `qwen36-35b` **`+17,18 %`**, `lfm24b-dflash` **`+14,50 %`**, `qwen36-35b-dflash` **`+9,66 %`**, `gemma4-26b-mtp` **`+3,97 %`**, `0 %` Regression |
| **Cand 2 + `--kv-offload-draft`** *(KEPT, AUDITED CLEAN)* | `ggml-cpu/ops.cpp`, `ggml-cpu.c`, `models.ini` | Generalisierte AVX2 `Q8_0` All-Heads GQA-FA für Non-RelBias `DK=DV=256` (`W9`, `qwen36-35b-128k`) + Draft-KV-Offload (Target CPU KV `1.360 MiB`, Drafter CUDA0 SWA KV `28,69 MiB`) für neues Preset **`[qwen36-35b-128k-dflash]`** (`mc=850`) | **Unabhängig verifiziert (`auditor_cand2_1` CLEAN):** `10K` Ctx `qwen36-35b-128k` pp **`+95,8 %`** (`47,87 -> 93,75 t/s`), tg **`+46,7 %`** (`8,08 -> 11,86 t/s`, `3.850 MiB`); `qwen36-35b-128k-dflash` pp **`+93,7 %`** (`3/3`), tg **`+54,1 %`** (`3/3`, `3.778 MiB`, Tech-Prompt **`17,33 t/s`**, `da/dn=175/238=0,735`); `~5K` Ctx `+60,2 %`/`+15,1 %` (`128k`) & `+59,2 %`/`+13,4 %` (`128k-dflash`), CPU-FA `2,99x..3,11x`, `7.327/7.327` CPU-Tests ON/OFF, Inkling-2 `3/3` `100 %` bit-exakt, `0 kB` Swap |
| **Cand 3 (`3C-1` + `3C-2` + `3B`)** *(KEPT, FINAL AUDITED CLEAN)* | `common/common.h`, `common/speculative.cpp`, `models.ini`<br>`ORION_SPEC_ADAPT` | **3C-1:** Adaptive Draft-Length Controller (`orion_top1_prob` + `orion_spec_adapt_ctrl` mit Hysterese für `dspark`/`dflash2`/`mtp`); **3C-2:** `ngram-suffix` Hybrid-Speculation (`k_min=8`) auf 3 `STAT_WIN`-Presets; **3B:** `spec-draft-n-max` Optima verifiziert (`gemma4-26b-mtp=2`, `lfm24b-dflash=3`, `lfm3-dflash=5`) | **Unabhängig verifiziert (`reviewer_cand3_1 APPROVE` + `auditor_cand3_1 CLEAN`, `stats ab` 95-%-t-CI + `wait-cool`):** **3C-1:** `lfm3-dflash` `de_uml` **`+61,17 %`**, `en_tech` **`+6,32 %`**, `code_cpp` **`+4,10 %`** (`2.883 MiB`); `qwen36-35b-dflash` `de_uml` **`+20,77 %`**, `en_tech` **`+2,83 %`** (`3.867 MiB`); Inkling-2 `100 %` bit-exakt (`89,87` vs. `89,71 ms/ev`). **3C-2:** `code_refactor` `qwen36-35b-dflash` **`+12,58 %`** (`3.871 MiB`), `qwen36-35b-128k-dflash` **`+9,61 %`** (`3.755 MiB`), `gemma4-26b-mtp` **`+5,63 %`** (`3.855 MiB`), alle `EXACT`, `0 kB` Swap; SHA-256 Voll-Suite `11.158/11.158` CPU + `10.113/10.113` CUDA0 PASS |
| **Cand 4** *(KEPT, FINAL AUDITED CLEAN)* | `arch/x86/quants.c`, `ggml-cpu.c:3951`<br>`ORION_DISABLE_CAND4_Q4K_Q6K_GEMM=1` | Zero-Spill `2-Row x 4-Token` AVX2 `Q4_K`/`Q6_K`-GEMM (`0` YMM-Register-Spills per `objdump`) + Fix vorbestehender `SITU` `F16`/`BF16` & `Fusion B` `MOE_REDUCE 6/6` via `ggml_can_fuse_subgraph_ext` (`idxs[40]`) + Build-Turbo (`ccache 4.14.3` + `mold 3.0.0`: `3,89 s`) + A/A-Null-Kalibrierung | **Unabhängiges Voll-Audit (`auditor_cand4_remed_2` CLEAN, alle 16 `build/bin` SHA-256 identisch):** Ungefilterte Voll-Suite **`45.831/45.831` PASS** (`24.948` CPU + `20.883` CUDA0, `MUL_MAT_ID OFF` `1.270/1.270`); gekühlte `Suite A1` (`Qwen3.6-35B` CPU-Prefill `pp128`) **`STAT_WIN` über alle 3 Instanzen** (Worker `N=5`: **`+12,26 %`**, Reviewer `N=3`: **`+8,58 %`**, Auditor `N=3`: **`+4,96 % +/- 3,94 %`**); `qwen36-35b-dflash` & `Inkling-2-Mini` **`100 % BIT-EXACT`**, Peak VRAM `3.856 MiB` total (`3.691 MiB` App-VRAM), `0 kB` Swap |
| **Cand 5 (Slice V7: Pascal `sm_61` MMQ-Tuning)** *(KEPT, FINAL AUDITED CLEAN)* | `mmq-config-pascal-dp4a.cuh`, `mmq-vec-dot.cuh`, `mmq.cuh`, `mmq.cu`<br>`ORION_DISABLE_V7_MMQ=1` | `% I`-Fallback-Auflösung (`Q4_0/Q4_K/Q5_K/Q6_K/Q8_0`, schaltet u. a. `J=24/40/48` auf Gemma-4 `ff=2112`/`ff_exp=704` frei) + `Q4_K occ=3` (`J=8 fb=true/false`, `J=16 fb=false`, `66..76` Regs, `0/0 B` Spill); vorgeprüft via `NVBench-Lite` (2x-L2-Flush) + `MAP-Elites` (`v7_mmq_evolve.jsonl`: `10 -> 7` Eliten) | **Unabhängig verifiziert (`reviewer_cand5_1 APPROVE` + `auditor_cand5_1 CLEAN`, `12/12` Binary-SHA-256 identisch):** `gemma4-26b-mtp tg128` **`+1,33 %`** (Worker `3/3`) / **`+2,31 % +/- 0,82 %`** (Reviewer `3/3`, `95 % t-CI [+1,49 %, +3,14 %]`, `STAT_WIN`); `qwen36-35b-dflash pp512` **`+1,70 %`** (Worker `7/7`, `p=0,016`) / **`+1,41 % +/- 1,32 %`** (Reviewer `6/7`, `p=0,0469`, `STAT_WIN`); `gemma4-e2b`/`lfm3`/`lfm24b-dflash` `0 %` Reg.; Voll-Suite via `test-shard` (`~5 Min`): `20.883` CUDA0 + `24.948` CPU + `3.832` OFF CUDA0 PASS, **`100 % BIT-EXACT`**, PID-VRAM `<= 3.749 MiB` (`+0 MiB`), `0 kB` Swap |
| **Cand 6A (Warp-vektorisiertes `SET_ROWS Q8_0`)** *(KEPT, FINAL AUDITED CLEAN)* | `ggml/src/ggml-cuda/set-rows.cuh`, `set-rows.cu`<br>`ORION_DISABLE_CAND6_SET_ROWS_WARP=1` | Hybrid-Kernel `k_set_rows_quant_q8_0_warp<src_t, idx_t, sub_w>` (`sub_w=32` für `ne_total <= 64` auf allen 4 Pascal-SMs, `sub_w=4` für `ne_total > 64`); `ptx_gate.py`: `32` Kernels, `24..28` Regs, `0 B` Spill/Stack, `100,0 %` `sm_61`-Occupancy | **Unabhängiges Voll-Audit (`auditor_cand6a_1` `0778b668` CLEAN, `12/12` SHA-256 identisch):** `NVBench-Lite` L2-cold `32/32` `memcmp`-bit-exact & `32/32` Wins (**`+25 %..+303,64 %`**, `1,50x..4,04x`, bis `47,20 GB/s`); E2E `N=7` (`stats ab`, `0` Reg.): `gemma4-26b-mtp` pp **`+0,55 %`/`+0,59 %`** (`7/7`, `p=0,0156`), tg `+0,81 %`/`+0,63 %`; `lfm3` pp **`+0,44 %`/`+0,47 %`** (`7/7`, `p=0,0156`), tg **`+0,18 %`/`+0,17 %`** (`7/7`, `p=0,0156`); `qwen36-35b-dflash` tg `+0,47 %`/`+0,20 %` (`6/7`); Volltests (`test-shard`): CPU `24.948/24.948` + CUDA0 `20.883/20.883` + OFF `SET_ROWS` `191/191` PASS, **`9/9 BIT-EXACT`**, PID VRAM `<= 3.733 MiB` (`+0 MiB`), `0 kB` Swap |
| **Cand 7A (`LFM` ShortConv `6->1` Fusion)** *(KEPT, FINAL AUDITED CLEAN)* | `lfm-base.cpp`, `ssm-conv.cu`<br>`ORION_DISABLE_C7_LFM_SHORTCONV=1` | State-Store-Reorder + `lfm_shortconv_single_f32`/`multi_f32` (`21/21` PTX-Gate PASS, `26..40` Regs, `0/0` Spill, `75..100 %` Occupancy; `0` unfused `SSM_CONV` mit `ORION_CUDA_PROFILE=1`) | L2-cold Microbench **`4,44x..9,54x`** (`memcmp==0`); E2E `stats ab`: `lfm3` (`N=3`) **`+1,53 % tg / +1,70 % pp`** (`3/3`), `lfm3-dflash` isoliert **`+1,33..+1,68 %`**, `lfm24b` (`N=7`) **`+1,59..+1,97 % tg`**, `lfm24b-dflash` **`+1,43 % tg`** (`7/7`) |
| **Cand 7B (`DSpark` `O(K^2)`-Concat & `32K`-Loop Cleanup)** *(KEPT, FINAL AUDITED CLEAN)* | `dspark.cpp`, `dflash.cpp`, `models.h`, `llama-model.h/cpp`<br>`ORION_DISABLE_C7_DSPARK_CLEANUP=1` | `n_blocks==1` Transpose-Skip (`ggml_reshape_2d`), balanciertes `concat_list` + In-Place `ggml_add_inplace` auf `MUL_MAT` `base`, `32K`-Raum Markov-Loop auf `LFM3-DSpark` mit strikt sortiertem `d2t_i32` Weight-Tensor + einmaligem `128K`-Scatter | **Voll-Audit `7A+7B` (`auditor_cand7_1` `0a9e898d` CLEAN, `13/13` SHA-256 identisch):** `lfm3-dflash` (`N=7`) **`STAT_WIN +1,96..+2,42 %`** (`7/7`, `p=0,0156`, isoliert `7B` `+0,72..+0,84 %` `7/7`, **`-4 MiB` VRAM**); `lfm24b-dflash` `+1,54 % en_tg` (Reviewer `5/5`, Worker `+2,91 % en_tg` / `+1,67 % pp`, **`-4 MiB` VRAM**); `inkling2-iq4xs-dflash` Parity PASS (`3.682 MiB`); `test-shard` CPU `24.948/24.948` + CUDA0 `20.883/20.883` + OFF `SSM_CONV\|CONCAT` `416/416` PASS, **`9/9 BIT-EXACT`**, `VRAM <= 3.711 MiB`, `0 kB` Swap |
| **Cand 8 (`gemma4-e2b-mtp`: `77M Q4_0` MTP + `ngram-suffix,draft-mtp`)** *(KEPT, FINAL AUDITED CLEAN)* | `sync-presets.py`, `models.ini` (`25` Presets), `profiles/gemma4-e2b-mtp.conf`, `runs.jsonl` (`run_id 27`) | `mtp-gemma-4-E2B-it-Q4_0.gguf` (`56,49 MiB`, `SHA-256 718d3a44...`, `Q4_0` schlägt `Q8_0`), `spec-type = ngram-suffix,draft-mtp`, `n_max=3`, `p_min=0.50`, `cache-type-k/v-draft = f16` (`0 MiB` Draft-KV über Target-Layer `33/34`, `prune_shared=true`) | **2x-Turbo Diff-Audit (`auditor_cand8_1` `744290f9` CLEAN, `13/13` Binary-SHA-256 unverändert):** 7-Prompt `domain_bench` **`41,85 -> 71,50 t/s` (`+70,8 %`)**; gekühlte `stats ab` (`N=3`, `3/3 STAT_WIN` auf allen 4 Suiten): `en_tech` **`+16,02 %` / `+37,93 %`**, `de_uml` **`+19,61 %` / `+26,10 %`**, `code`/`code_cpp_refactor` **`+51,24 %..+67,60 %`** (bis `69,17 t/s`), `pp512/1024` `1.233..1.329 t/s` (`+0,12..+0,22 %`); **`Mean KLD = -0.000000`** (`Same top p = 100.000 %`, `ub=1` vs. `ub=4`), `logit_regression_gate 4/4 PASS`, Peak VRAM **`2.685..2.759 MiB`**, `0 kB` Swap |
| **Cand 9 (Zero-VRAM Config-Fixes, SoT-Pipe `v2.4.0` & HTML)** *(KEPT, FINAL AUDITED CLEAN)* | `sync-presets.py`, `models.ini` (`26` Presets), `12x profiles/inkling2-*.conf`, `openwebui-sot-pipe.py v2.4.0`, `orion-modell-uebersicht.html`, `runs.jsonl` (`run_id 28`) | `reasoning-budget = 8` restlos entfernt (`0` Treffer, CoT ungekürzt), neues Preset **`gemma4-e2b-sot`** (3-Slot `32K` `f16/f16` KV, `1.661..1.784 MiB`), `CACHE_PROMPT: bool = Field(default=True)` + erweitertes `THINK_RE` (`8/8 PASS`) + `Aufgabe:` im `system`-Prompt (`7/7` SoT-Presets), HTML auf `26` Presets & `0` Em-/En-Dashes über alle `20` Dateien | **2x-Turbo Diff-Audit (`auditor_cand9_1` `cecf6c34` CLEAN, `13/13` Binary-SHA-256 identisch zu `Cand 7/8`):** `cache_prompt` auf `gemma4-e2b-mtp` (`N=3 STAT_WIN`): **`+24,07..+34,46 %` Wall-Clock** & **`+75,54..+90,88 %` PromptEval**; `inkling2-q4km-128k-solo` `reasoning_effort="high"` ungekürzt (`68..142` Wörter, `3.659..3.697 MiB` PID VRAM); deterministischer Preset-Sync (`diff == 0`), `0 kB` Swap |
| **Wave 2 Slice `W1` (`W1a` + `W1b`: `need_n_rs_seq()` + `ReplaySSM`)** *(KEPT, 100 % AUDITED CLEAN, `#34`, `run_id 29`)* | `common/common.h/.cpp`, `llama-memory-recurrent.h/.cpp`, `llama-context.cpp`, `llama-graph.cpp`, `delta-net-base.cpp`, `gated_delta_net.cu`, `ggml-cpu/ops.cpp`, `ggml-vulkan.cpp`<br>`ORION_DISABLE_W1_NGRAM_RS_ROLLBACK=1`, `ORION_DISABLE_W1_REPLAYSSM=1` | **`W1a`:** `need_n_rs_seq()` aktiviert GPU-Recurrent-Rollback für N-Gram-Speculation (ausgeschaltet unter `--no-kv-offload`); **`W1b`:** ersetzt `n_rs_seq`-Kopien von 30x GDN-`s_l`-Matrix-States (`+212..251 MiB` VRAM) durch 2-Bank Ping-Pong Input-Ringbuffer (`ring_l`, `< 100 KiB`) + fusionierten CUDA/CPU GDN-Replay-Kernel (`d_tau` Replay + `same_state_buf` Cache-Fusion + `0` CUDA-Graph-Recapture), gehärtet durch Review `bbe39bbb` + Swarm `verifier` | **`ptx_gate` (`sm_61`):** `26/26` PASS (`0 B` Spill/Stack); `test-backend-ops` `GATED_DELTA_NET_REPLAY` `13/13` CUDA0 + `13/13` CPU, `GATED_DELTA_NET,SSM_CONV` `159/159` CUDA0 + `163/163` CPU; `test-llama-context` `replay_ssm_single`/`multi` OK (`nmse <= 1e-6f`); **`qwen36-35b-dflash` `-156 MiB` VRAM** (`3.872 -> 3.716 MiB` tot, `4/4 BIT_EXACT`, `tg 24,79 -> 24,93`, `pp 77,45 -> 79,55`); **`qwen36-35b` (`iso_replay_35b`, `mc=900`) `-212 MiB` VRAM** (`3.808 -> 3.596 MiB` tot, `4/4 BIT_EXACT`, `tg 19,88 -> 20,52`, `pp 69,75 -> 78,52`; full `W1` `STAT_WIN +2,48 % +/- 1,55 %`, Post-Rebuild `19,26 -> 20,38 t/s` `+5,8 %`); `128k` & LFM-Suite `0 %` Reg. (`lfm24b edit +2,29 %` `3/3`), `0 kB` Swap |
| **Wave 2 Slice `W3` (`sm_61` natives `D=512` `flash_attn_ext_vec_d512` + `fattn-vec-rel.cuh` Unroll-Cap)** *(KEPT CLEAN, `#35`, `run_id 30`)* | `ggml/src/ggml-cuda/fattn-vec.cuh`, `fattn.cu`, `fattn-vec-rel.cuh`, `template-instances/fattn-vec-instance-{q8_0-q8_0,f16-f16}.cu`, `generate_cu_files.py`, `tests/test-backend-ops.cpp`<br>`ORION_DISABLE_W3_FATTN_VEC_D512=1` | Nativer Pascal-`sm_61` `D=512` FlashAttention-Vektorkernel mit Q-in-SMEM (`FP32 Q_smem + FP32 VKQ`) & warp-partitioniertem V + `fattn-vec-rel.cuh` Unroll-Cap: **`Q8_0/Q8_0`** (`ncols1=1, ncols2=8, 256T, 9.184 B SMEM, 50 % occ`) & **`F16/F16`** (`ncols1=1, ncols2=4, 128T, 10.416 B SMEM, 25 % occ`) kompilieren mit **exakt `64` Regs, `0 B` Spill, `0 B` Stack** | **Microbench (P1000):** Gemma-4-26B `Q8_0` **`2,96x`** (`4K`) & **`3,00x`** (`16K`, `4.487 -> 1.496 us`, `nmse=1.25e-7`, PASS); **Unit-Tests:** `CUDA0 FLASH_ATTN_EXT` **`4.456/4.456` ON & `4.456/4.456` OFF** PASS (`D=512` `Q8_0/F16`, `kv=256..4096`, `nb=1..8`, `sinks=0,1`); **3-Pair A/B:** `gemma4-26b-mtp` **`long_4k_tg +6,01 % +/- 5,49 %`** (`3/3 STAT_WIN`, `18,35 -> 19,64 t/s`, `BIT_EXACT`, `de_uml BIT_EXACT`, **`-16 MiB` VRAM**: `3.743 -> 3.727 MiB` App / `3.879 -> 3.863 MiB` tot); `gemma4-e2b-mtp` **`short_tg +0,92 % +/- 0,35 %`** (`3/3 STAT_WIN`), `long_4k_tg +1,34 %` (`3/3`, `BIT_EXACT`, `2.514 / 2.650 MiB`); **FP32-Präzisionsaudit vs. `-fa off` (`gemma-4-E2B`, `-ub 1`, `-ctk f16`):** PPL-Delta **`+0,0784`** vs. Upstream `fattn-tile` `+0,1395` (**`1,78x`** näher an FP32) & `Max Delta-p 6,10 %` vs. `10,45 %` (**`1,71x`** kleiner); `inkling2-q4km-128k-solo` `3/3 BIT_EXACT`, `0 %` Reg. (`3.741 / 3.879 MiB`), `0 kB` Swap |
| **Wave 2 Slice `W4` (`S3-FIFO/W-TinyLFU` Admission Guard + `--moe-cache-profile` JSON-v1 Domain-Heatmap Preload)** *(KEPT CLEAN, `#36`, LIVE auf `20/20` MoE-Presets)* | `src/llama-moe-cache-policy.h`, `src/llama-moe-cache.cpp`, `src/llama-moe-cache.h`, `common/arg.cpp`, `tests/test-moe-cache-w4.cpp`, `models.ini`, `sync-presets.py` (`20` JSON-v1 Heatmaps)<br>`ORION_DISABLE_W4_MOE_ADMISSION_GUARD=1` | `S3-FIFO/W-TinyLFU` Admission Guard mit universellen DoE-Defaults (`admit_margin=1.0`, `ghost_margin=0.5`, `reset_mult=8`, inkl. `has_cpu==false` Zero-Drop-Fix) + `--moe-cache-profile` JSON-v1 Domain-Heatmap Preload auf allen `20` MoE-Presets in `models.ini` & `sync-presets.py` (`:8081` Router `26/26` Presets verifiziert, `+0 MiB` VRAM, `0 kB` Swap) | **`6/6` C++ Unit-Tests PASS** (`test-moe-cache-w4`); **3-Pair A/B auf P52 (Fan Level 7, `0 kB` Swap):** `qwen36-35b-dflash` `agg_tg +4,42..+4,56 %` / `cold_de +6,52 %` / **`json_agent +9,19 %`** (`3/3 STAT_WIN`, `3.539 / 3.675 MiB`); `gemma4-26b-mtp` `agg_tg +4,18 %` / **`cold_de +10,61..+11,07 %`** (`3/3`, `3.697 / 3.833 MiB`); `lfm24b-dflash` **`cold_de +9,52 %`** (`3/3 STAT_WIN`, `3.711 / 3.847 MiB`); `inkling2-q4km-128k-solo` `+3,18 %` cold / **`+22,1 %` pp** (`-27,9 %` PCIe-Uploads in Exp 2, `3.725 / 3.861 MiB`) |
| **Goal `#2` + Layer-2 (`ORION_CUDA_PROFILE=2` + 2-State Post-Merge DMA + `GGML_GLU_OP_SITU` Zero-Skip + L1 `512 KiB` + `L2_CPU_MOE_REDUCE` + `L2_SHARED_OVERLAP`)** *(KEPT CLEAN, `#37`)* | `orion_sched_split_can_zero_skip`, `ORION_CUDA_PROFILE=2`<br>`ORION_DISABLE_MOE_INTRA_OVERLAP=1`, `ORION_DISABLE_L2_CPU_MOE_REDUCE=1`, `ORION_DISABLE_L2_SHARED_OVERLAP=1` | Forensische Root-Cause-Behebung: eliminiert P1000 Single-H2D-Engine Head-of-Line-Blocking (`130..850 us/Layer` durch `moe_dma_upload` auf Stream 1 gegen `S_merge` `32 KiB` `cpu_out` H2D auf Stream 0) via 2-State Post-Merge DMA + `GGML_GLU_OP_SITU` in `orion_sched_split_can_zero_skip` + Slice L1 `512 KiB` (statt `1024 KiB` scalar memcpy); löst für `B > 8` CPU-MoE-Prefill `8x` redundantes unreduziertes H2D (`L2_CPU_MOE_REDUCE`) & `0 %` Shared-Expert-Overlap (`L2_SHARED_OVERLAP`) | **Bare-Metal P52 3-Pair A/B (`ab_goal2_l2_results.json`, `16/16 BIT_EXACT` SHA-256 Parity, `+0 MiB` VRAM, `0 kB` Swap):** `qwen36-35b-dflash` **`prefill_128_pp +19,41 %`** (`3/3`, `107..111 t/s`), **`agg_pp +10,06 %`**, `tg` neutral (`-0,85 %`, `3.679 MiB`); `lfm24b-dflash` dreht **`-3,35 % -> +1,33 % agg_tg`** (`de_tech +1,92 %` `3/3`, `code_cpp +2,53 %` `3/3`), **`agg_pp +7,34 %`** (`3.851 MiB`); `inkling2-q4km-128k-solo` dreht **`-3,09 % -> +0,97 % agg_tg`** (`3/3`), **`agg_pp +7,14 %`** (`3/3`), **`prefill_128_pp +4,72 %`** (`3/3`, `3.867 MiB`); `gemma4-26b-mtp` `4/4 BIT_EXACT`, `3.847 MiB` (`p1/p2 agg_pp +8,9 %/+0,1 %`, `prefill_128 +20,3 %/+0,2 %`) |
| **Wave 2 Slice `W8` (Async PipeSpec Target-Draft Overlap + `shares_memory()` Auto-Bypass)** *(KEPT CLEAN, Wave 2 `#34..#40`)* | `tools/server/server-context.cpp`, `common/speculative.cpp`<br>`ORION_DISABLE_W8_ASYNC_PIPESPEC=1`, `ORION_W8_PREDRAFT=0` | Asynchroner Target-Draft-Overlap für hybride CPU-MoE-Drafter (`draft-dflash2`/`draft-dspark`, `cpu_moe_tail=2L/5L`, `dft_threads=1`) mit automatischem **`shares_memory()` Auto-Bypass** für MTP/Shared-KV (`is_mem_shared=1`) und 100-%-GPU-Dense-Modelle | **Bare-Metal P52 3-Pair A/B (`ab_w8_results.json`, `902,17 s`, `all_passed=True`, `100 % BIT_EXACT`, `0 kB` Swap):** `qwen36-35b-dflash` **`24,34 -> 25,43 t/s` (`+4,51 %`, `3/3` Siege, `3.639 MiB`)**; `lfm24b-dflash` `25,48 -> 25,18 t/s` (`-1,03 %` NEUTRAL, `3.843 MiB`); `gemma4-26b-mtp` Auto-Bypass verifiziert (`26,69 -> 27,24 t/s`, `+2,15 %`, `3.837 MiB`). **50-Turn `GGML_CUDA_GRAPH_DEBUG=1` Stresstest (`qwen36-35b-dflash`):** **`50/50 PASS`**, `fatal=0`, `graph_resets=0`, `max_multiturn_cache_n=1215`, `acc=86,92 %` (`1.568/1.804` Tok), Canary `BIT_EXACT`, **`3.693 MiB`**, `0 kB` Swap |
| **Wave 2 Slice `W14` (`--lora-draft` Hot-Swap + Colab `Job 3b v2` Rank Scaling `r=8/16/32`)** *(VERIFIED PASS, Wave 2 `#34..#40`)* | `common/speculative.cpp`, `server-context.cpp`, `domain_bench.py`, `out_w14_lora_scale.tar.gz` (`36,04 MiB`) | `--lora-draft` Hot-Swap für Domänen-Drafter-LoRAs auf `ctx_dft` + **`18/18` echte F16 GGUF v3 LoRAs** (`r=8/16/32`, `alpha=2*r`, `3` Epochen, `15 %` Holdout, `0` Fehler, `935,44 s` auf NVIDIA L4; `137.995` LFM2.5-24B On-Policy Teacher-Tokens bei `136,6..152,5 t/s`) | **4-GiB-VRAM Pareto-Gesetz (`r=8` dominiert auf Orion):** `qwen3-0.6b` Mean Top-1 **`+5,11 / +6,04 / +6,87 pp`** (`code_refactor` bis **`94,12 %` (`+12,02 pp`)**, `E[tau_tf@5] 3,049 -> 3,463..3,586`); `lfm2-350m` Mean Top-1 **`+8,19 / +10,36 / +12,08 pp`** (`json_agent` bis **`90,60 %` (`+14,55 pp`)**, `E[tau_tf@5] 2,142 -> 2,623..2,911`). **`r=8`** (`5,11..9,65 MiB`) liefert **`67,8 %..74,4 %`** des `r=32`-Gewinns bei nur **`25 %`** VRAM (`2,7x..3,0x` höhere `pp/MiB`-Effizienz) |

> **Finales Kumulatives Wave-2-Audit (`Wave 2 COMPLETE`, `#34..#40`, `41` SHA-256 Ledger-Einträge, Head `aa86e78970`):** **`45.961 / 45.961` `test-backend-ops` PASS** (`25.013` CPU + `20.948` CUDA0) + **`test-moe-cache-w4 6/6`** + **`test-llama-mmap 489/489`** + **`orion-opt-lab 71/71` PASS** + **`:8081` Router `26/26` Presets live verifiziert** (`20/20` MoE-Presets mit `W4` Domain-Heatmaps, `+0 MiB` VRAM, `0 kB` Swap).

#### Empirisch ermittelte `sm_61` Pascal FlashAttention-Registergrenzen (Slice V8 + Wave 2 `W3`, niemals verletzen)
- `ncols <= 4` ist das harte spill-freie Register-Limit für Standard-`fattn-vec` auf Pascal `sm_61` (`ncols = 8` spillt `-15 %..-38 %` auf `D=64 Q8_0` und `D=128 F16`).
- `D=256 F16` spillt bereits bei `ncols = 4`; hier gewinnt `ncols = 2` (`+55 %..+129 %`).
- `D=512` sprengte im generischen Upstream-`fattn-vec` die Registergrenze (`fattn-tile` war `15..42 %` schneller). **Durchbrochen durch Wave 2 Slice `W3` (`flash_attn_ext_vec_d512` mit Q-in-SMEM + warp-partitioniertem V):** exakt **`64` Regs, `0 B` Spill, `0 B` Stack** (`Q8_0/Q8_0` `256T`/`50 % occ`, `F16/F16` `128T`/`25 % occ`), schlägt `fattn-tile` um **`2,96x..3,00x`** bei **`1,78x`** höherer FP32-Präzision.
- `D=256 Q8_0` (`gqa=2, B=1`) benötigt `K->ne[1] >= 2048`, um auf `1024`-SWA keine SM-Wave-Occupancy zu verlieren.

### 2.3 Vollständiges Disproven- & Reverted-Ledger

Jeder dieser Pfade wurde unter kontrollierten Bedingungen auf Orion gemessen, wissenschaftlich widerlegt und sauber zurückgerollt. **Niemals ohne fundamental neuen Mechanismus wiederholen:**

| Verworfen / Slice | Getesteter Ansatz | Gemessenes Ergebnis | Physikalische Root-Cause |
| :--- | :--- | :--- | :--- |
| **`U3`** | `fattn-tile.cuh` `half2` SMEM für `DKQ=256/512` | **`-11,76 %`** (`pp1024`: `1200 -> 1059 t/s`), **`-14,02 %`** (`pp2048`), `588 -> 338 GFLOPS` | `F2F.F32.F16` läuft auf Pascal `sm_61` nur mit **`1/4`-Rate** |
| **`U4-fused`** | Pascal Dense `MMVQ` `gate+up+GLU` Fusion (`ggml-cuda.cu`) | **`-1,21 %`** (`gemma4-e2b`), **`-4,33 %`** (`lfm3`), `0/3` | Occupancy fällt `75 % -> 62,5 %` + 2-Stream GDDR5 Row-Buffer-Thrashing |
| **`U5`** | `mmq-load-tiles.cuh` `Q4_0`/`Q8_0` `ldg32` + Warp-Shuffle | **`0,87x`** (`Q4_0`, `39 -> 64` Regs), **`0,89x`** (`Q8_0`, `52 -> 105` Regs) | Warp-Shuffle + Branch zerstören 8-Row `#pragma unroll` ILP (nie committed) |
| **`V2` (`V2a/V2b`)** | AVX2 `Q8_K` Quant + `mid/row` Split | `V2b`: **`-6,29 %`** pp / **`-1,26 %`** tg; `V2a`: Rauschen (`+0,27 %`, `2/3`) | `292 B` `Q8_K`-Blöcke erzeugen Cache-Line False Sharing über 6 Kerne |
| **`V3a`** | `DFlash2` Dead-Anchor Row-0 Skip im `lm_head` | **`-0,88 %`** (`24,05 -> 23,83 t/s`, `1/3`) | `Q6_K lm_head MMQ J=8` ist GDDR5-Weight-Bandwidth-bound (`B=3` kostet gleich wie `B=4`); View-Offset addiert Overhead |
| **`V4` (`V4a/V4b`)** | `Inkling-2-Mini` `last_loop` Shared KV (`#51161`) + `LoopCD-Hidden` (`arXiv:2610.02185`) | `last_loop`: **`+10,63 %` PPL** (`3,3591 -> 3,7163`, `KLD=0,1378`, Top-1 `89,4 %`) bei `-ub 16` (`pp -2,84 %`); `LoopCD-Hidden`: **`+0,53..+1,46 %` PPL**, `0 %` Speedup | `Inkling-2-Mini` wurde mit `per_loop`-KV trainiert (`last_loop` nur nativ auf `varloop`); Single-Batch `ub=512` maskierte den Fehler (`0,000001` KLD) |
| **`V5b`** | `qwen36-35b-dflash` `-otd selector_(predecessor\|successor).weight=CPU` | **`-2,17 %`** (`24,39 -> 23,86 t/s`, `0/3`) | Zusätzlicher CPU-Split zerbricht den `DFlash2` CUDA-Graph |
| **`Cand 1`** | Naives ID-Prefix FR-Spec / VocabTrim auf `lm_head` | **`-5 %..-14,3 %`** Regression | OOV-Strafe auf deutschen Umlauten und BPE-Subword-Tokens mit höheren Token-IDs (nur korpus-kalibriertes Frequenz-FR-Spec zulässig!) |
| **`Cand 3A`** | `DFlash2-Conv-Fusion` (`216 -> 24` CUDA-Ops in `ssm-conv.cuh/cu` + `ggml-cuda.cu`) | **REVERTED (`CLEAN` auditiert):** Neutral im Steady-State (`en_tech -0,19 %` `1/3`, `de_uml -0,18 %` `1/3`, `code_cpp +0,49 %` `3/3`, `0 MiB` VRAM-Delta) | PTX/Parity makellos (`18/32` Regs, `0 B` Spill, `100 %` Occ, `100 %` bit-exakt, `7.104` Launches/Run eingespart), aber der Multi-Shape CUDA-Graph aus Slice `V1` versteckt den Launch-Overhead bereits weitgehend |
| **`Cand 3C-2` (ausgeschlossene Presets) & `3B` (höheres `n_max`)** | `ngram-suffix` (`k_min=8`) auf `lfm3-dflash`, `lfm24b-dflash`, `qwen36-35b-128k`; `spec-draft-n-max` über bestehenden Optima | `lfm3-dflash`: **`-2,15 %`** (`N=5 STAT_REGRESSION`); `lfm24b-dflash`: **`-6,46 %`**; `qwen36-35b-128k`: **`0/3`** nach `DRIFT_CONTAMINATED`-Recheck; alle höheren `n_max` = **`STAT_REGRESSION`** | Durch `orion_opt_lab stats ab` + Drift-Erkennung sauber abgefangen: `ngram-suffix` lohnt nur auf den 3 verifizierten `STAT_WIN`-Presets (`qwen36-35b-dflash`, `qwen36-35b-128k-dflash`, `gemma4-26b-mtp`); bestehende `n_max`-Werte (`gemma4-26b-mtp=2`, `lfm24b-dflash=3`, `lfm3-dflash=5`) sind empirisch optimal |
| **`Cand 6B` (`6B-1` + `6B-2`, `Run #26`)** | `6B-1` `ROPE -> VIEW -> SET_ROWS(Q8_0)` + `6B-2` `RMS_NORM -> MUL -> ROPE -> VIEW -> SET_ROWS(Q8_0)` (`rope.cu`, `ggml-cuda.cu`) | **REVERTED (`NEUTRAL_WITHIN_NOISE`):** L2-cold Microbench `28/28 BIT-EXACT` (`+4,62 %..+154,87 %`), aber E2E (`N=5..7`): `lfm3 < 0,2 %` Restanteil; `gemma4-26b-mtp` `pp -0,11 %` / `tg -0,72 %`; `lfm24b-dflash` `pp -2,44 %` (`2/7`) / `tg +0,61 %` (`4/7`, `p=0,188`); `qwen36-35b-dflash` `pp +0,23 %` / `tg -0,02 %` | Auf Basis von **Cand `6A` + Slice-`V1` CUDA-Graphs** ist der verbleibende `ROPE -> SET_ROWS`-Anteil unter `< 0,2 %` geschrumpft; nach Rücknahme von 6B sind `12/12` Binary-SHA-256 byte-identisch zum auditierten Cand-6A-Stand |
| **`Wave 2 Slice W7` (`Inkling-2-Mini` `LoopSpec` / `FlashLoop` / `KV_RESID`, Ledger `#37`)** | `W7-A` LoopSpec Self-Speculation, `W7-D` FlashLoop Early-Exit (`tau = 0,005..0,200`), `W7-B/C` `KV_RESID` `Q4_0` Loop-1/2 KV (Colab L4 `24 GiB`, `< 1,0 CU`, `Inkling-2-Mini-UD-Q4_K_M`, 32-Chunk `-ub 16` KLD-Sweep, Baseline `PPL = 6,4775`, Gate `Mean KLD <= 0,001`) | **REJECTED / EMPIRISCH FALSIFIZIERT (`0` Zeilen `llama.cpp` verschmutzt):** **`W7-A`**: `loop_agree` `pass0 = 16,02 %`, `pass1 = 17,19 %`, `pass2 = 31,25 %` (netto langsamer); **`W7-D`**: **`0/196.620`** Token-Layer geskippt (`0,00 %` Skip-Rate); **`W7-B/C`**: `kv_resid_1_q4_0` `Mean KLD = 0,005605` (`Max KLD = 0,2094`, `Same top-p = 96,62 %`), `kv_resid_2_delta_q4_0` `Mean KLD = 0,003580` (`Max KLD = 0,1575`) = **`3,6x..5,6x`** über der `0,001`-Schranke | Pass 1 und Pass 2 führen keine redundante Verfeinerung aus (`rel_l2(p1,p0) p10=0,331 / p50=0,389`, `kv_rel_l2 = 0,45..0,64`), sondern Pass 2 vollzieht eine starke orthogonale Transformation (`cos_sim(p2,p1) = 0,1307`, `rel_l2 = 1,3461`) |
| **Stage 2A `Exp 2` (`1.193.547` MoE-Tokens, L4 + T4): Legacy `cap_frac**0.55` & naives `W4+CUSUM`** | Hit-Rate-Heuristik `cap_frac**0.55` + naiver `W4+CUSUM` Drift-Reset (`epoch=16, slack=0,08, thresh=0,45`) über alle 4 MoEs (`qwen36`, `inkling2`, `gemma4-26b`, `lfm25-24b`) | **FALSIFIZIERT:** `cap_frac**0.55` weist **`12,50..23,16 pp` MAE / `13,51..24,94 pp` RMSE** auf; naives `W4+CUSUM` ist auf **`12/12` Shift-Trajektorien schlechter** (`-0,1..-0,9 pp`, `90..898x` Shift-Trigger, **`15..1118` stationäre Fehlalarme**) als statisches `W4 S3-FIFO` (spart bis **`-27,9 %`** PCIe-Uploads) | Wahre empirische `w4_s3fifo` Zipf-Exponenten (`qwen36: 0,246`, `inkling2: 0,283`, `gemma4-26b: 0,319`, `lfm25-24b: 0,402`) senken RMSE `2,0x..3,5x`; statisches `W4 S3-FIFO/W-TinyLFU` adaptiert natürlich in `2,0..12,8` Tokens ohne CUSUM-Thrashing |
| **Stage 2A `Exp 4A/4B` (T4 + L4): Cross-Backend KLD-Vergleich & `gemma4-26b` Router-Invarianz** | Autoregressiver KLD-Sweep (`-ub 1..512`, `-fa off/on`, `q8_0` KV) + `pure_cpu_vs_base_hybrid` (`-ub 8`, 32 Chunks) | **FALSIFIZIERT:** `gemma4-26b` ist **`14x` router-sensitiver** als `qwen36` (`0,090456` KLD bei `-ub 512 -> 1`, `89,522 %` SameTop, `max_kld 10,26`; `75x` vs. `gemma4-e2b` `0,0012`); `pure_cpu_vs_base_hybrid` erzeugt **`0,00566..0,09269` KLD** (`FAIL_CORRUPTION` auf allen 3 MoEs) | ULP-Reduktionsänderungen kippen Top-8-Router-Gates in 30x 128E-Layern von `gemma4-26b` -> KLD-Gates (`<= 1e-4`) müssen strikt same-backend / same-`-ub` laufen; Wave-3 `F32` Router-Pinning (`ffn_gate_inp`) empfohlen |
| **`R4`** | `sm_61` DP4A MMQ `Q4_K`/`Q6_K` `I=128` bei `J=64` | **`-4,8 %`** (`168,7 -> 160,6 t/s` auf `LFM2.5-Q4_K_M`) | Registerdruck überschreitet `65.536` Regs/SM -> Occupancy-Drop (`I=64` optimal) |
| **Intel UHD 630 (`Vulkan0`)** | LLM-Inferenz auf CoffeeLake-H iGPU (24 EUs, `int dot: 0`) | **`10x..28x` langsamer** als `CUDA0`, **`3x..11x` langsamer** als 6C CPU (`LFM2.5` `7,11` tg16; `Gemma-4-26B` `4,72` tg16; `Qwen3.6` `3,12` tg16) | Kein INT8-Dot-Product, teilt `36,71 GB/s` DDR4-Bus und `48 W` Package-TDP mit der CPU |
| **`H6b`** | `c_rows=4` `Q8_0` MMVQ auf `sm_61` | **`+62 ms`** pro Eval | Überschreitet `65.536` Regs/SM -> massiver `.local`-Memory-Spill |
| **`K1` / `K2a` / `K3b`** | `blk.20..23` Whole-Row-Quant / Hit-Shedding / Global-Table-CPU | `K1`: `+11 ms` Barrier-Imbalance; `K2a`: neutral unter `45 W` PL1; `K3b`: `+1,01 ms` + 1-ULP Drift | `blk.20..23` liefen bereits bei `29..32,5 GB/s` (`80..88 %` DDR4) |
| **`L2` / `L3` / `M1` / Pinning** | Graph-`memcmp`-Bypass / `cudaSetDeviceFlags` / `GGML_OPENMP=OFF` / `-C 0x3f --cpu-strict 1` | `L2`: `+0,17 ms`; `L3 block`: `+5,0 ms`; `M1 --poll 50`: `+9,6 ms` (`--poll 2`: `+0,43 ms`); Pinning: `+0,46 ms` | `gpu_launch` (`2,76 ms`) ist Treiber-`ioctl`; `libgomp` (`GOMP_SPINCOUNT=300000`) trifft den `45 W` PL1 Sweet-Spot besser als Threadpool/Busy-Spin (`OMP_WAIT_POLICY=ACTIVE` `+0,8 ms`) |
| **`N0` / `N1` / `N2`** | `MADV_COLLAPSE` THP / Predictive Prefetch `cpu_share < 0,98` / Offline-SoA `_r4` | `N0`: `-0,11 ms` (`2/3`) bei `+4 s` Load; `N1`: `84,98 -> 86,01..88,10 ms`; `N2`: `< 0,4 t/s` Decke | Ein `4,27 MiB` Experten-Upload kostet `~0,45 ms` (`>= 6,5` Hits nötig zum Break-Even); `_r4` bricht direkten `mmap`-GPU-MoE-Cache-Upload |
| **`Q1-IQ4_XS` / `R2-Stage` / `R3`** | `IQ4_XS` Repack / `2x4 MiB` Sync-Stage / MoE Reduction-Pinning | `IQ4_XS`: `-2,5 %` + 1-ULP; `R2-Stage`: `-2,7..-7,4 %`; `R3`: `-1,0 %` tg (`0/3`) | `80/120` Tensoren in `Qwen3.6-UD-IQ4_XS` waren `IQ3_S`; Host-`memcpy`-Stall langsamer als direkter CUDA-DMA |
| **Config-Mythen (Phase A)** | `gemma4-e2b` GPU-PLE (`ub=1024`) / `lfm3 ub=1024` / `gemma4-26b q4_0` KV | `gemma4-e2b`: `+1.483 MiB` VRAM & langsamer; `lfm3`: `+198 MiB` & langsamer; `gemma4-26b q4_0`: `21,0` vs. `21,7 t/s` (`q8_0`) | CPU-PLE + `ub=512` + `q8_0/q8_0` KV (`f16/f16` auf `gemma4-e2b`) dominieren in Tempo, VRAM und Präzision gleichzeitig |

---

## 3. Physik der zwei Mauern: B=1 Speichermauer vs. Spekulative Mauer

Wer lokale Inferenz bis an das physikalische Limit optimiert, trifft nacheinander auf **zwei grundverschiedene Mauern**: zuerst die klassische **Von-Neumann-Speichermauer bei Batchgröße `B = 1`**, danach die **Spekulative Mauer bei Sparse-MoE-Modellen**.

### 3.1 Fundamentale Gleichung spekulativer Dekodierung

Der effektive Durchsatz jeder spekulativen Dekodierung (N-Gram, SuffixDecoding, MTP, DSpark, DFlash2) folgt exakt dieser Gleichung:

$$\text{tok/s} = \frac{1 + E[\text{accepted}]}{T_{\text{draft}}(K) + T_{\text{verify}}(K + 1)}$$

Dabei bedeuten:
- `K`: Anzahl der vorgeschlagenen Draft-Tokens pro Runde.
- `tau(K) = 1 + E[accepted]`: Erwartete Anzahl gültiger Tokens pro Verifikationsschritt (mindestens `1` Bonus-/Korrekturtoken vom Zielmodell).
- `T_draft(K)`: Zeit für die Erstellung der `K` Entwurfstokens (`~0,05 ms` bei N-Gram/Suffix, `~10..25 ms` bei kleinen neuralen Draftern inkl. Graph-Overhead).
- `T_verify(K + 1)`: Zeit des Zielmodells, um alle `K + 1` Tokens parallel in einem Vorwärtspass zu prüfen.

### 3.2 Dense-Modelle vs. Sparse-MoEs (Experten-Fan-Out)

| Dimension | Dense-Modelle (`Gemma-4-E2B`, `LFM3-1.7B`) | Sparse-MoE-Modelle (`Qwen3.6` 256-Exp, `Gemma-4-26B` 128-Exp, `Inkling-2` 128-Exp) |
| :--- | :--- | :--- |
| **Mauer 1 (`B=1` Speichermauer)** | Jedes Gewicht wird für `1` Token aus GDDR5 geladen (`LFM3` bereits bei `80,7 / 82,39 GB/s = 98 %`). Ohne Spekulation physikalisch kaum mehr steigerbar. | Pro Token werden `~1,7..2,5 GB` kalte Experten aus DDR4 (`36,71 GB/s`) + Dense/Hot-Cache aus GDDR5 (`82,39 GB/s`) gelesen. |
| **Verhalten bei `Verify(B = K+1)`** | **Gewichte werden genau 1x geladen** und in Registern/SMEM auf alle `K+1` Tokens angewendet, bis das Pascal INT8 **`__dp4a`-Compute-Limit** greift (`T_verify(K+1) ≈ T_verify(1)`). | **Experten-Fan-Out (Coupon-Collector-Effekt):** Jedes der `B` Tokens wählt eigene Top-`k` Experten. Bei **`B = 4`** aktiviert der Router typischerweise **`~20..24` eindeutige Experten** statt `8` -> **`~2,7x` mehr DDR4-Bytes**! |
| **Reale Messwerte auf Orion** | `Gemma-4-E2B`: Plain `42,1 t/s` -> mit Zero-VRAM N-Gram/MTP **`55..75 t/s` (`1,5x..3x` über `B=1`-Mauer)**. | `Inkling-2-Mini` (`128` Exp, `Top-8`): `B=1` = `84,7 ms` (`11,8 t/s`), `Verify(B=2)` = `166,6 ms`, `Verify(B=3)` = `198,8 ms`, `Verify(B=4)` = `243,7 ms` -> selbst `87,3 %` Pos-1-Akzeptanz (`n_max=1`: `10,34 t/s`) verliert gegen Plain! |
| **Wann gewinnt ein neuraler Drafter?** | Fast immer (solange `E[accepted] > 0,5` und `T_draft` klein bleibt). | Nur bei **sehr hoher Akzeptanz** (`Qwen3.6-DFlash2` `85,0 %` -> **`26,83 t/s`** vs. `19,0 t/s` Plain; `Gemma-4-26B-MTP` `78,6 %` -> **`27,3 t/s`** vs. `23,7 t/s`) **plus** U4b `MMQ J=8` Idle-Warp-Skip & V1 Multi-Shape CUDA Graph! |

**Wichtiger Hardware-Kontrast:** Sobald ein Sparse-MoE **vollständig in schnellem VRAM liegt** (z. B. RTX 3090 `936 GB/s` oder Strix Halo `256 GB/s` ohne `4 GiB`-Cache-Verdrängung), kostet der Fan-Out deutlich weniger Zeit und der Drafter verdrängt keinen MoE-Cache -> die Spekulative Mauer verschiebt sich drastisch nach oben (`n_max = 5..8`).

### 3.3 Vier verlustfreie Wege über die Spekulative Mauer

Um auch bei Hybrid-MoEs den Nenner `T_draft(K) + T_verify(K+1)` zu drücken und den Zähler `1 + E[accepted]` zu maximieren, greifen vier komplementäre Mechanismen:

1. **Draft-while-Verify Pipelining:** Die leichte GPU-Berechnung des Drafters wird asynchron gegen den CPU-MoE-Tail bzw. I/O-Wartezeiten überlappt, sodass `T_draft(K)` aus dem kritischen Pfad verschwindet.
2. **Adaptive Draft-Länge (`P_surv` / `AdaptiveSD` / `p_min`):** Statt fixer Draft-Länge `K` bricht der Controller den Entwurf dynamisch ab, sobald die kumulierte Überlebenswahrscheinlichkeit `P_surv = prod(p_i)` unter die reale MoE-Fan-Out-Grenzkostenkurve `dT_verify/dK` fällt. Ergebnis: kurzes `K=1..2` in kreativer Prosa (minimiert DDR4-Fan-Out), langes `K=4..8` in strukturiertem Code/JSON.
3. **SuffixDecoding & Multi-Stage N-Gram-Kaskade:** Vorschalten einer Zero-VRAM-Kaskade (`ngram-map-k,ngram-mod,ngram-cache` bzw. Suffix-Automaton, `~0,05 ms` Draft-Latenz, `0 MiB` VRAM-Verlust für den MoE-Cache). Bei Code-Refactoring, Tool-Outputs und Agent-Loops erreicht diese Stufe bis zu `100 %` Akzeptanz ohne einen einzigen Byte VRAM-Verdrängung.
4. **Hot-Shared-Expert Batch-Routing & mehrsprachig-sicheres Frequenz-FR-Spec:**
   - Im Verify-Batch den GPU-Shared-Expert (Slice P1) und den Hot-MoE-Cache über alle `B` Tokens dedupliziert bedienen, damit heiße Experten nur einmal geladen werden.
   - Für den `lm_head`-Engpass bei großen Vokabularen (`150K..256K` Tokens) ein **mehrsprachig-sicheres Frequenz-FR-Spec** auf Basis realer Korpus-Frequenzen (Deutsch + Englisch + Code inkl. Umlaute/Subwords), statt naiver Token-ID-Präfix-Abschneidung (vgl. widerlegtes Cand 1).

---

## 4. Shannon-Entropie vs. Semantische/Strukturelle Kompression

Eine der wichtigsten Grundfragen lokaler KI lautet: *Lassen sich quantisierte Modellgewichte im Speicher oder auf der NVMe verlustfrei weiter komprimieren?* Die Antwort liefert nicht Bauchgefühl, sondern die direkte Shannon-Entropie-Messung auf unseren eigenen Orion-GGUFs.

### 4.1 Echte Shannon-Entropie-Messungen direkt auf Orion-GGUFs

Direkt auf den produktiven Modell-Dateien unter `./models/` gemessen:

| Format & gemessene Orion-Datei | Byte-Entropie `byte_H` | % von 8 Bit | `zlib` Ratio | Block-/Substruktur-Entropie | Ideales ANS-Limit | Max. verlustfreie Ersparnis | Ingenieur-Fazit |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :--- |
| **`F16`**<br>`LFM2.5-DSpark-F16` | `6,07 / 8 b` | `75,9 %` | `77,1 %` | `hi = 5,50 b`, `lo = 5,01 b` | **`65,6 %`** | **`-34,4 %`** | **DFloat11 / ZipNN lohnt massiv!** (FP16/BF16-Exponenten tragen enorme Redundanz) |
| **`Q4_0`**<br>`LFM2.5-24B-QAD-Q4_0` | `7,55 / 8 b` | `94,3 %` | `95,2 %` | `sc_H = 5,18 b`, `qs_nib_H = 3,77 / 4,0 b` | **`90,9 %`** | **`-9,1 %` max.** | Moderates Potenzial; nur über langsame Links (NVMe/PCIe) via leichtgewichtiges `tANS` prüfenswert |
| **`Q8_0`**<br>`LFM3-1.7B-Q8_0` | `7,63 / 8 b` | `95,4 %` | `96,1 %` | `sc_H = 5,75 b`, `qs_H = 7,64 / 8,0 b` | **`94,1 %`** | **`-5,9 %` max.** | Dekompressions-Aufwand lohnt im DDR4/GDDR5-Hotpath nicht |
| **`Q4_K`**<br>`Qwen3.6-35B-UD-Q4_K_S` | `7,79 / 8 b` | `97,4 %` | `98,0 %` | `qs_nib_H = 3,86 / 4,0 b` (`96,6 %`) | **`~96..97 %`** | **`-3..4 %` max.** | **Praktisch unkomprimierbar** (K-Quant-Superblocks schöpfen die Bit-Entropie fast voll aus) |
| **`Q6_K`**<br>`Qwen3.6 output.weight` | `7,94 / 8 b` | `99,2 %` | `99,2 %` | Nahe Gleichverteilung | **`> 99 %`** | **`< 1 %`** | **Reines statistisches Rauschen** (Shannon-Bit-Decke erreicht) |

**Kernerkenntnis:** Verlustfreie Entropie-Codierung (`DFloat11`, `ZipNN`, `ANS`) ist ein gewaltiger Hebel für **16-Bit-Gewichte (`BF16`/`F16`: `-30..-34,4 %`)**, prallt aber bei modernen **4-Bit- und 6-Bit-K-Quants (`Q4_K`/`Q6_K`)** hart an der Shannon-Grenze (`97,4..99,2 %`) ab. Wer bei `Q4_K`/`Q4_0`-MoEs trotzdem deutlich weniger Bytes bewegen will, muss **strukturelle und semantische Redundanz** jenseits der Byte-Ebene nutzen.

### 4.2 Die 4 objektiven Metriken für semantische & strukturelle Information

Um strukturelle Verfahren sauber zu bewerten, ohne in blinde Qualitätsverluste zu laufen, nutzt das Orion-Playbook genau 4 objektive Metriken:

1. **Activation-Aware SVD Rang `r_99` auf MoE-Differenzen (`W_i - W_base`):**
   - Zerlegt die Experten eines Layers in eine gemeinsame Basis `W_base` plus niedrig-rangige Experten-Deltas `Delta_i = W_i - W_base ≈ U_i V_i^T` im kalibrierten Aktivierungsraum (`X * Delta_i`).
   - Der minimale Rang `r_99`, der `99 %` der Aktivierungs-Varianz abdeckt, misst exakt das strukturelle Kompressionspotenzial von **Shared-Basis + Low-Rank-Delta**-Architekturen (wie `D2-MoE` / `Sub-MoE`).
2. **Effektive Router-Entropie `k_eff = exp(H(p))`:**
   - Berechnet aus der normierten Router-Verteilung `p = (p_1, ..., p_k)` der Top-`k`-Experten via `H(p) = -sum_i p_i * ln(p_i)`.
   - `k_eff = 1,0` bedeutet volle Konzentration auf einen einzigen Experten; `k_eff = k` bedeutet gleichmäßige Verteilung über alle `k` Experten. Dient als objektives Maß für die reale Routing-Redundanz und steuert opt-in dynamisches Top-p-Routing (Slice O1).
3. **Bedingte Output-Entropie `H(Y_t | Kontext) = log2(PPL)`, `KL(P_target || P_draft)` & Akzeptanz `tau(K)`:**
   - Misst den tatsächlichen Informationsgehalt pro generiertem Token. Niedriges `H(Y_t | Kontext)` (Code, Strukturdaten, Boilerplate) und kleine Divergenz `KL(P_target || P_draft)` treiben `tau(K) = 1 + E[accepted]` nach oben und bestimmen das theoretische Deckenpotenzial spekulativer Verfahren.
4. **Qualitäts-Schutzschild via autoregressiver KLD + deterministischer Code-/Mathe-Checks:**
   - Pflicht-Messung: **`llama-perplexity --kl-divergence -ub 16`** gegen die unveränderte Baseline.
   - Verbindliche Qualitätskorridore:
     - **`KLD = 0,0000`:** Bit-exakt (Standard für alle verlustfreien Orion-Presets).
     - **`KLD < 0,005`:** Zulässiger Korridor für explizit gekennzeichnete Opt-in-Fast-Modi.
     - **`KLD > 0,05`:** **Defekt / zwingend verworfen** (vgl. Slice V4 `Inkling-2 last_loop` mit `Mean KLD = 0,1378` und `+10,63 %` PPL).
   - Flankiert durch deterministische Code- und Mathe-Verifikationen (`pytest`, SymPy, feste Greedy-Suiten in `logit_regression_gate.py`).
   - **Forensik-Regel bei Hybrid-MoE-Parität (Lehre aus Cand 3C-1):** Unterschiedliche Belegung des GPU-MoE-Caches (z. B. `510 MiB` auf `qwen36-35b-dflash` je nach vorheriger Prompt-Reihenfolge) kann bei exakt punktgleichen Top-1-Logits einen 1-ULP-Tie-Break zwischen GPU-MMQ und CPU-AVX2 auslösen (beobachtetes initiales `diff@183` nach `de_uml`). Pflicht-Gegentest bei solchem Verdacht: Re-Run mit **`--moe-cache-mib 0`** sowie isolierter frischer Prompt-Reihenfolge (`en_tech` vor `de_uml`) -> bestätigte bei Cand 3C-1 zweifelsfrei **`100 %` exakte Parität**.

### 4.3 Forschungs-Schnittstelle: 2024..2026er Paper-Audit (Abgeschlossen)

> **Status (`2026-11-25 13:37`, `VICTORY CONFIRMED`):** Der vollständige, live-verifizierte `414`-Zeilen-Forschungsbericht des Orion Paper Research Teams (`1414f7e1`) liegt unter `docs/PAPER_RESEARCH_2026_EN.md` vor (`85.420` Bytes, `0` Em-/En-Dashes). Er trennt alle 2024..2026er Verfahren streng in **13 zu 100 % verlustfreie W-Phase-Backlog-Slices (`W1..W13`)**, eine strikt isolierte **Semantische Opt-In-Kategorie (Section 4)** sowie einen **Ausschluss-Katalog** (u. a. warum `D2-MoE`/`Sub-MoE` nicht auf bereits quantisierte `Q4_0`/`Q4_K`-GGUFs anwendbar sind und `EntroLLM` unsere Shannon-Messungen aus 4.1 theoretisch bestätigt). Die vollständige Synthese ist in **Kapitel 7** dokumentiert.

---

## 5. Multi-Hardware-Playbook: RTX 3090, AMD Strix Halo, Lenovo Yoga 7 & Server-Builds

Die auf Orion gewonnenen Architektur-Prinzipien (Roofline-First, MoE-Cache-Dimensionierung, `q8_0/q8_0` vs. `f16/f16` KV, Speculative Verify, getrennte Endpunkte statt LAN-RPC) skalieren direkt auf stärkere Desktop-, Mobil- und Server-Hardware.

### 5.1 Hardware-Gesamtvergleich

| Plattform | GPU / Compute | Speicher & reale Bandbreite | Typisches Ziel-Modell-Spektrum | Realistische Decode-Performance |
| :--- | :--- | :--- | :--- | :--- |
| **Workstation Orion** (ThinkPad P52) | Quadro P1000 (`sm_61`, `4 SMs`) + i7-8850H (`6C/12T`) | `4 GiB` GDDR5 (`82,39 GB/s`) + `32 GiB` DDR4 (`36,71 GB/s`) | `2B..35B` (Dense 100 % GPU; MoE Hybrid-Cache) | `2B`: `37..55+ t/s`; `24B..35B` MoE: `19..29,8 t/s` (`26,8` DFlash2) |
| **Lenovo Yoga 7 14ARB7** (`82QF`) | Radeon 680M (`RDNA2`, 12 CUs) + Ryzen 7 6800U (`8C/16T`) | `16 GB` LPDDR5-6400 fest verlötet (`~70..78 GB/s`; Win11 WDDM `~8..9,5 GB` GPU) | `2B..9B` lokal (100 % Vulkan-GPU) + Remote-Client für `24B..235B` | `Gemma-4-E2B + MTP`: **`55..75 t/s`**; `8B`: flüssiger Alltag |
| **NVIDIA RTX 3090** | Ampere `sm_86` (Tensor Cores, FP16/BF16/INT8) | **`24 GB` GDDR6X @ `936 GB/s`** | Alle `24B..35B` MoEs 100 % VRAM; `70B..122B` im Orion-Hybrid-Modus | `24B..35B` MoE + Drafter (`n_max=5..8`): **`120..280+ t/s`** |
| **AMD Strix Halo** (Ryzen AI Max+ 395) | Radeon 8060S (`gfx1151`, RDNA3.5, 40 CUs) | **`128 GB` Unified LPDDR5X-8000 @ `256 GB/s`** (`~112 GB` GPU-Budget) | `35B` @ `128K..256K` (`f16` KV), `122B`, `235B` 100 % Unified GPU | `Qwen3.6-35B` DFlash2: **`140..200+ t/s`**; `122B`: **`30..50+ t/s`**; `235B`: **`15..25 t/s`** |
| **Build A: Budget-Server** (`~800..1.300 EUR`) | 1x MI50 `32 GB` (`gfx906`) oder RTX 3090 + EPYC 7002/7003 | `32 GB` HBM2 (`1.024 GB/s`) + **`256..512 GB` 8-Ch DDR4 ECC (`~180 GB/s`)** | **`235B..671B`** Riesen-MoEs (Dense/KV/Hot-Cache in HBM2, Cold-MoE 8-Ch DDR4) | `235B..671B` MoE: **`10..30+ t/s`** |

### 5.2 NVIDIA RTX 3090 (24 GB GDDR6X @ 936 GB/s, `sm_86`)

#### Exakte CMake-Build-Flags

```bash
cmake -B build -G Ninja \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DGGML_CUDA_FA_ALL_QUANTS=ON \
  -DGGML_NATIVE=ON
cmake --build build --target llama-server llama-cli llama-bench test-backend-ops -j$(nproc)
```

#### Runtime-Strategie
- **Alle 24B..35B MoEs zu 100 % im VRAM:** `LFM2.5-24B` (`12,65 GiB`), `Gemma-4-26B` (`13,27 GiB`), `Inkling-2-Mini` (`15,47 GiB`) und `Qwen3.6-35B-UD-Q4_K_S` (`19,46 GiB`) passen vollständig in `24 GB` GDDR6X. Ohne DDR4-Flaschenhals skaliert die spekulative Draft-Länge auf **`spec-draft-n-max = 5..8`** und liefert **`120..280+ t/s`**!
- **70B..122B Modelle (Orion-Hybrid-Stack hochskaliert):** Dasselbe Orion-Hybrid-Konzept (`override-tensor = \.ffn_.*_exps=CPU` + MoE-Cache + S1b/T3-Prefetch), aber mit **`moe-cache-mib = 16000..18000`** im 936-GB/s-GDDR6X.

### 5.3 AMD Strix Halo (Ryzen AI Max+ 395, 128 GB LPDDR5X-8000, `gfx1151`)

#### Linux-Kernel (`>= 6.12 / 6.14`) GRUB-Parameter für `~112 GB` Unified VRAM

Standardmäßig begrenzt der Linux-`amdgpu`/`ttm`-Treiber das GTT-/VRAM-Budget deutlich unterhalb der 128 GB System-RAM. Für ca. `112 GiB` (`114.688 MiB`) Unified GPU-Budget in `/etc/default/grub` ergänzen:

```bash
# /etc/default/grub -> in GRUB_CMDLINE_LINUX_DEFAULT eintragen:
amdgpu.gttsize=114688 ttm.pages_limit=29360128

# Danach GRUB aktualisieren und neu starten:
# Debian/Ubuntu: sudo update-grub
# Arch/Manjaro:  sudo grub-mkconfig -o /boot/grub/grub.cfg
```

*(Hinweis: `29360128 * 4 KiB = 114.688 MiB = 112 GiB`; lässt `~16 GiB` Reserve für Linux-Kernel, Desktop und OS-Caches.)*

#### Vulkan vs. ROCm (`gfx1151`) CMake-Flags & Verifizierte Strix-Halo-Fallen

```bash
# Variante A: Vulkan RADV (VK_KHR_cooperative_matrix, sehr stabil, oft top auf gfx1151)
cmake -B build-vk -G Ninja \
  -DGGML_VULKAN=ON \
  -DGGML_NATIVE=ON
cmake --build build-vk --target llama-server llama-cli llama-bench -j$(nproc)

# Variante B1: ROCm / HIP Standard (OHNE ROCWMMA_FATTN als Pflicht-Baseline!)
cmake -B build-rocm -G Ninja \
  -DGGML_HIP=ON \
  -DAMDGPU_TARGETS=gfx1151 \
  -DGGML_NATIVE=ON
cmake --build build-rocm --target llama-server llama-cli llama-bench -j$(nproc)

# Variante B2: ROCm / HIP mit ROCWMMA_FATTN (NUR nach eigenem Long-Context-Prefill-A/B!)
cmake -B build-rocm-wmma -G Ninja \
  -DGGML_HIP=ON \
  -DAMDGPU_TARGETS=gfx1151 \
  -DGGML_HIP_ROCWMMA_FATTN=ON \
  -DGGML_NATIVE=ON
cmake --build build-rocm-wmma --target llama-server llama-cli llama-bench -j$(nproc)
```

> **Zwei verifizierte Strix-Halo-Fallen (unbedingt beachten):**
> 1. **`--no-mmap` ist Pflicht:** Auf Strix Halo beim Start von `llama-server` / `llama-cli` unbedingt **`--no-mmap`** setzen (sonst drohen starke Performance-Klippen unter ROCm und extrem langsames Modell-Laden unter Vulkan).
> 2. **`-DGGML_HIP_ROCWMMA_FATTN=ON` Long-Context-Falle:** Dieses Flag kann Long-Context-Prefill auf `gfx1151` drastisch ausbremsen. Daher **immer** im direkten A/B gegen ROCm **ohne** `ROCWMMA_FATTN` sowie gegen **Vulkan RADV (`VK_KHR_cooperative_matrix`)** gegentesten!
>
> **Verifizierte Strix-Halo Community-Repos:** `kyuz0/amd-strix-halo-toolboxes` (ROCm-/Vulkan-Container & Tuning-Skripte) und `halo-box/strix-llama.cpp`.

#### Ziel-Presets auf Strix Halo (`256 GB/s` Unified Memory)
- **`Qwen3.6-35B-A3B` (`128K..256K` Kontext):** Mit nativem **`f16/f16` KV-Cache** (kein KV-Quantisierungs-Overhead nötig) + `DFlash2` -> **`140..200+ t/s`**.
- **`Qwen3.5-122B` (Sparse-MoE):** Passt komplett in die `112 GiB` Unified VRAM -> **`30..50+ t/s`**.
- **`Qwen3-235B` (Sparse-MoE):** Passt bei `Q3/Q4`-Quantisierung komplett in Unified VRAM -> **`15..25 t/s`**.

### 5.4 Kombi-Architektur RTX 3090 + Strix Halo in Open WebUI

- **Empfohlene Topologie: Getrennte `llama-server`-Endpunkte** statt LAN-RPC!
  - **Endpunkt 1 (RTX 3090, `936 GB/s`):** Alle extrem reaktionsschnellen `2B..35B`-Modelle (`120..280+ t/s`), Vision/Multimodal-Encode, schnelle Coding-Agent-Schleifen und Best-of-N-Samplings.
  - **Endpunkt 2 (Strix Halo, `112 GiB` Unified):** Ultra-Long-Context (`128K..256K` `f16` KV) sowie `122B..235B` Deep-Reasoning-Modelle (`15..50+ t/s`).
  - Beide Endpunkte werden in Open WebUI parallel als separate OpenAI-API-Verbindungen registriert (`http://<3090>:8081/v1` und `http://<strix-halo>:8081/v1`).
- **Warum kein LAN-RPC-Split:** Über `1..2,5 GbE` (`~125..300 MB/s`) ist das Netzwerk `850x..3.000x` langsamer als LPDDR5X/GDDR6X. Layer-Splitting über LAN-RPC zwingt jeden einzelnen Forward-Pass in Netzwerk-Roundtrips und degradiert beide Maschinen gleichzeitig.

### 5.5 Lenovo Yoga 7 14ARB7 (82QF, Ryzen 7 6800U / 16 GB)

- **Hardware-Realität:** AMD Ryzen 7 6800U (`8C/16T` Zen 3+) + integrierte **Radeon 680M** (`RDNA2`, 12 CUs) + **`16 GB` LPDDR5-6400 fest verlötet** (**kein SO-DIMM-Slot, kein RAM-Upgrade möglich**).
- **Windows 11 WDDM 50-%-Shared-Limit:** Unter Windows 11 begrenzt WDDM den gemeinsam genutzten GPU-Speicher standardmäßig auf ca. `50 %` des System-RAM -> praktisch nutzbares Vulkan-GPU-Budget **`~8..9,5 GB`** bei voller Unified-Speicherbandbreite von **`~70..78 GB/s`** (nahezu das Niveau der Quadro P1000 GDDR5, aber mit doppelt so viel nutzbarem VRAM!).
- **Optimale lokale Modelle (`2B..9B`, `llama.cpp` Vulkan-Backend):**
  - `LFM3-1.7B-Q8_0` (ultraschnell, winziger Footprint)
  - `Gemma-4-E2B` + MTP (**`55..75 t/s`**)
  - `Gemma-4-E4B`
  - `Qwen3-8B` (passt sauber in `~8..9,5 GB` inkl. Kontext)
- **Workflow für `24B..35B+`:** Das Yoga 7 arbeitet mobil autark auf `2B..9B` und greift für `24B..35B+` (oder `122B..235B`) per WireGuard/Tailscale/LAN direkt auf Orion, RTX 3090 oder Strix Halo zu.

### 5.6 Günstige Alternativen für 100B..671B Riesenmodelle (Build A / B / C)

| Build | Hardware-Kern | Kostenrahmen (ca.) | Modellklasse & erwartetes Tempo | Stärken / Grenzen |
| :--- | :--- | :---: | :--- | :--- |
| **Build A (EPYC + HBM2/3090)** | Gebrauchter **8-Channel AMD EPYC 7002/7003** (`~180 GB/s` real) + **`256..512 GB` DDR4 ECC** + **1x AMD MI50 `32 GB` HBM2 (`1.024 GB/s`)** oder **RTX 3090** | **`~800..1.300 EUR`** | **`235B..671B`** Sparse-MoEs: **`10..30+ t/s`**! | Unschlagbares EUR-pro-GB-Verhältnis für Riesen-MoEs; erfordert Server-/Workstation-Gehäuse & Netzteil |
| **Build B (Strix Halo 128 GB)** | AMD Ryzen AI Max+ 395 + `128 GB` LPDDR5X-8000 (`256 GB/s`) | Kompakt-Workstation / Mini-PC | `35B` (`140..200+ t/s`), `122B` (`30..50+ t/s`), `235B` (`15..25 t/s`) | Leise, kompakt, niedriger Idle-Verbrauch, 100 % Unified GPU; hartes Limit bei `~112 GiB` GPU-Budget |
| **Build C (Direct-NVMe Streaming)** | GPU mit PCIe Gen4/Gen5 x16 + `4x` NVMe RAID/Striping + P2PDMA-Engine (Kapitel 6) | Variabel (nutzt günstigen Flash statt teurem RAM) | Modelle **`> 500 GB`** bzw. jenseits physischer RAM-Kapazität | Bandbreite begrenzt durch GPU-PCIe-Link (`Gen4 ~28 GB/s`, `Gen5 ~56 GB/s`); nur mit Hot-Expert-Cache & Batch-Dedup flüssig |

---

## 6. Direct-NVMe / P2PDMA / Radeon Pro SSG Deep Dive

Wenn Modelle größer werden als VRAM und System-RAM zusammen, stellt sich die Frage nach **direktem Streaming von NVMe-Flash in den GPU-Speicher ohne Umweg über CPU und DDR4**. Historischer Vorläufer dieser Idee ist die AMD Radeon Pro SSG (2017); die moderne Umsetzung kombiniert P2PDMA, 4-Way Expert-Striping und Zipf-Caching.

### 6.1 Verifizierte Specs der 2017er AMD Radeon Pro SSG & Quellenabgleich

| Merkmal | Verifizierte Spezifikation (AMD Radeon Pro SSG, 2017) |
| :--- | :--- |
| **GPU-Architektur** | Vega 10 (`gfx900`), `64 CUs` (`4.096` Shader) |
| **Rechenleistung** | `12,3 TFLOPS` FP32 / `24,6 TFLOPS` FP16 (Rapid Packed Math), **kein `dot4` (`s_dot4_i32_i8`)** |
| **VRAM** | **`16 GB` HBM2 ECC @ `483,84 GB/s`** |
| **On-Board-SSG-Flash** | **`2 TB` NVMe Flash im RAID-0** |
| **Interner PCIe-Switch** | **PLX PEX8747** (`48`-Lane PCIe-3.0-Switch auf dem Board) |
| **AMD-Bandbreitenangabe** | bis **`8 GB/s` Lesen** / **`6 GB/s` Schreiben** |
| **Leistungsaufnahme** | **`< 260 W`** Board-Power |

**Ehrlicher Quellenabgleich (Hardware-Bestückung vs. PCIe-3.0-Drahtphysik):**
- In zeitgenössischen Datenblättern, Reviews und Teardowns finden sich teils Angaben über **2x 1 TB M.2** (entspricht 2x PCIe 3.0 x4 = `8` Lanes -> physikalische Drahtgrenze **`~7 GB/s`** effektiv) und teils **4x 512 GB M.2** (entspricht 4x PCIe 3.0 x4 = `16` Lanes -> theoretische PCIe-3.0-x16-Drahtphysik **`~13 GB/s`**, real durch Switch-/Controller-Overhead nahe der AMD-Angabe von `~8 GB/s`).
- Für LLM-Inferenz hat die 2017er SSG zudem zwei harte Hürden: `gfx900` besitzt kein INT8-`dot4` und wird von aktuellen ROCm-Releases nicht mehr offiziell gepflegt. Als **Architektur-Blaupause** (GPU + lokaler PCIe-Switch + parallele NVMes) ist das Prinzip jedoch aktueller denn je.

### 6.2 Layer-Split vs. 4-Way Expert-Striping über PCIe Gen3/Gen4/Gen5

- **Warum klassischer Layer-Split bei MoEs bremst:** Verteilt man komplette Layer nacheinander über mehrere SSDs, liest im kritischen Pfad immer nur *eine* SSD gleichzeitig (`~3..7 GB/s`), während die anderen Laufwerke warten.
- **Warum 4-Way Expert-Striping parallel skaliert:** Jeder einzelne MoE-Experte wird über **4 unabhängige NVMe-SSDs** gestript (z. B. `4 x 128 KiB` Stripes). Sobald der Router die aktiven Top-`k`-Experten ermittelt, feuern alle 4 NVMes gleichzeitig parallele DMA-Reads.
- **Harte physikalische Decke = PCIe-Link der GPU:**

| PCIe-Generation (GPU x16) | Effektive reale DMA-Decke | Vergleich mit RAM / Praxis-Einordnung |
| :--- | :---: | :--- |
| **PCIe Gen3 x16** | **`~13 GB/s`** | `~35 %` von Orion-DDR4 (`36,7 GB/s`); nur mit starkem HBM2/VRAM-Hot-Cache nutzbar |
| **PCIe Gen4 x16** | **`~28 GB/s`** | Bereits **`76 %` von Dual-Channel DDR4**; auf RTX 3090 / EPYC Rome+Milan praxistauglich |
| **PCIe Gen5 x16** | **`~56 GB/s`** | **Schneller als Dual-Channel DDR4 (`1,5x`)**; mit `4x` Gen5 NVMe echte Hochgeschwindigkeits-Flash-Inferenz |

### 6.3 Die 6-Ebenen-Direct-NVMe-Engine & GitHub-Referenzen

Eine praxistaugliche Direct-NVMe-Inferenz-Engine für große Sparse-MoEs kombiniert sechs ineinandergreifende Ebenen:

```text
+-----------------------------------------------------------------------------+
| Ebene 6: 1-Layer-Lookahead-Expert-Prefetch (Overlap Compute L mit I/O L+1) |
+-----------------------------------------------------------------------------+
| Ebene 5: HBM2/VRAM-Drafter + dedupliziertes LBA-Batch-Verify (K+1 Tokens)  |
+-----------------------------------------------------------------------------+
| Ebene 4: Verlustfreie On-GPU-Dekompression (DFloat11 BF16/F16; opt. tANS)  |
+-----------------------------------------------------------------------------+
| Ebene 3: Zipf-Hot-Expert-Cache im HBM2/VRAM (faengt 50..80% der Aufrufe)   |
+-----------------------------------------------------------------------------+
| Ebene 2: Zero-CPU P2PDMA / GPU-initiated NVMe I/O (kein DDR4-Umweg)        |
+-----------------------------------------------------------------------------+
| Ebene 1: Raw-NVMe MoE-Direct Format + 4-Way Expert-Striping (ohne FS)      |
+-----------------------------------------------------------------------------+
```

1. **Ebene 1 (Raw-NVMe MoE-Direct Format + 4-Way Expert-Striping):** Verzicht auf Dateisystem und Linux-Page-Cache; Experten liegen als ausgerichtete, zusammenhängende LBA-Extents über 4 NVMes gestript, adressiert über eine winzige LBA-Lookup-Tabelle im RAM.
2. **Ebene 2 (Zero-CPU P2PDMA / GPU-initiated NVMe I/O):** Daten fließen per PCIe Peer-to-Peer DMA (oder GPUDirect Storage / GPU-gesteuerter NVMe-Submission-Queue) direkt aus dem NVMe-Controller in den GPU-BAR-Adressraum, ohne den Host-DDR4-Bus zu belasten.
   - **Verifizierte GitHub-Referenzen:**
     - `xaskasdf/gpu-nvme-direct` (direkte GPU-NVMe P2PDMA-Anbindung)
     - `xaskasdf/ntransformer` (NVMe-gestützte Transformer-Inferenz)
     - `rscunha13/gdsllm` (NVIDIA GPUDirect Storage für LLMs)
     - `kibbyd/llm_upper` (Direct-Storage- & P2P-LLM-Prototypen)
3. **Ebene 3 (Zipf-Hot-Expert-Cache im HBM2/VRAM):** Da Experten-Aktivierungen stark Zipf-verteilt sind, fängt ein `16..32 GB` Hot-Cache im HBM2/VRAM den Großteil der Zugriffe ab (dasselbe Grundprinzip wie der Orion-MoE-Cache) und multipliziert die effektive NVMe-Bandbreite um `2x..4x`.
4. **Ebene 4 (Verlustfreie On-GPU-Dekompression):** Direkte Umsetzung der Shannon-Messungen aus Kapitel 4:
   - **`DFloat11`** für `BF16`/`F16`-Gewichte spart `~30..34 %` PCIe/NVMe-Volumen und dekomprimiert verlustfrei auf der GPU.
   - **`tANS`** optional für `Q4_0` (max. `-9,1 %`, nur bei hartem I/O-Engpass); bei `Q4_K`/`Q6_K` weglassen (`97,4..99,2 %` Entropie).
5. **Ebene 5 (HBM2-Drafter + dedupliziertes LBA-Batch-Verify):** Ein kompakter Drafter (`150..600 MiB`) läuft permanent im HBM2/VRAM. Beim Verifizieren von `B = K + 1` Tokens werden alle benötigten Cold-Experten-LBAs über den gesamten Batch **dedupliziert**, sodass jeder Cold-Experte genau 1x von der NVMe geladen und sofort für mehrere Tokens verrechnet wird.
6. **Ebene 6 (1-Layer-Lookahead-Expert-Prefetch):** Ein leichter Early-Router-Prädiktor (oder der frühe Hidden-State-Abschluss) startet die P2PDMA-Reads für Layer `L+1`, während die GPU noch Dense-/Hot-Cache-Arbeit auf Layer `L` ausführt.

### 6.4 Community-Stack für Legacy-AMD-GPUs (`MI50 32 GB`, `gfx906`)

Für praxisnahe Budget-Server (Build A) ist die gebrauchte **AMD Instinct MI50 (`32 GB` HBM2 @ `1.024 GB/s`, `gfx906`)** der 2017er Radeon Pro SSG (`gfx900`) deutlich überlegen:
- `gfx906` verfügt im Gegensatz zu `gfx900` über natives **`s_dot4_i32_i8`** (Hardware-INT8-Dot-Product) sowie doppelt so viel und doppelt so schnelles HBM2 (`32 GB` @ `1.024 GB/s` vs. `16 GB` @ `483,84 GB/s`).
- Über den aktiven Community-Stack (**`llama.cpp-gfx906`** und gepatchte **ROCm 7.x**-Community-Toolchains) laufen moderne `Q4_0`/`Q4_K`/`Q8_0` MMQ- und FlashAttention-Kernel zuverlässig auf `gfx906`, womit eine einzelne MI50 im Verbund mit einem 8-Channel-EPYC `235B..671B`-MoEs lokal bei `10..30+ t/s` antreiben kann.

---

## 7. W-Phase Backlog (W1..W13, strikt 0 % verlustfrei) & Semantische Opt-In-Kategorie (Section 4)

Dieses Kapitel fasst die live-verifizierte 5-Track-Forschungssynthese (`2024..2026`, `414` Zeilen, `85.420` Bytes) des Orion Paper Research Teams (`1414f7e1`, Quelle: `docs/PAPER_RESEARCH_2026_EN.md`) zusammen, vollständig abgeglichen gegen `./llama.cpp` (`b12631` / `e300919`), die Orion-Roofline und alle bereits gelandeten Phase-V-Slices.

### 7.1 Quellcode-Korrekturen & Deduplizierung gegen `b12631` / Phase V8

Die direkte Primärquellen- und Quellcode-Prüfung hat zwei kritische Fehlannahmen korrigiert und umfangreiche Duplikate eliminiert:

1. **Korrektur `NVFP4` auf Orion:** `NVFP4` verwendet **keinen** generischen Dequantisierungs-Fallback. Native `sm_61` `__dp4a` + `__byte_perm` Kernel (`mmvq.cu:415..420, 1852..1856`, `vecdotq.cuh:335..391`, `mmq.cu:427..464` `I=64`) sowie CPU-`I2` Lo/Hi AVX2 (`quants.c:1616..1984`) sind bereits aktiv.
2. **Korrektur `Gemma-4` (`attn_soft_cap == false` & `kv_shared`):** `src/models/gemma4.cpp:27, 504..507` setzt ausschließlich `f_final_logit_softcapping = 30.0` (post-`lm_head`), **nicht** `attn_soft_cap` (`false` in `FLASH_ATTN_EXT`). Die `DKQ=512` Global-Layer auf `Gemma-4-26B` und `Gemma-4-E2B` umgehen Slice `V8` (`fattn-vec`) **ausschließlich**, weil `fattn.cu:709` `fattn-vec` bei `Q->ne[0] <= 256` kappt und dadurch `fattn-tile` + `F16`-Scratch erzwingt. Zudem bricht `gemma4` `kv_shared` (`map_layer_ids`) `cache_prompt` **nicht** (Prefix-Reuse hängt nur von SWA via `--ctx-checkpoints` / `--swa-full` ab).
3. **Bereits in `b12631` gemergt (nicht erneut vorschlagen):**
   - **`PR #21038` Online FWHT / Hadamard KV-Rotation** (`llama-kv-cache.cpp:295..417`, `fwht.cu:10..240`, aktiv bei `q8_0/q8_0` KV).
   - Upstream-PRs **`#32217`** (`b12406`, Inkling-2), **`#32342`** (`b12588`, Gemma-4 multi-seq PP), **`#32694`** (`b12600`, Inkling-2 Load), **`#32704`** (`b12611`, Inkling-2 NVFP4 Scale-Sharing-Fix) sowie **`#31356`** (vor `b12406`).
   - `d2t` + `ggml_set_rows`, Composite `--spec-type`, `ORION_DSPARK_ADAPT` (nur Markov-DSpark), `--no-kv-offload-base` ISWA, `fattn-vec` `parallel_blocks` Split-KV, `ClassLRU` `3x` `layer_weight`, `ggml_cuda_try_gdn_cache_fusion`, `SSM_CONV+Bias+SiLU` und `K4a` Inkling-2 Channels-Major ShortConv.
4. **Korrigierte Zitate & bereinigte Labels:** Unverifiziertes Label `Ghost-CRF` -> ersetzt durch **`S3-FIFO` / `W-TinyLFU` / `ARC`**; `HF PR #51161` -> **`HF PR #50099` (`modeling_dory.py`)**; `Qrita` -> **`arXiv:2602.01518`**; `AdaCode` -> **`https://aclanthology.org/2026.emnlp-main.269/`**.

### 7.2 Gerankter W-Phase Backlog (`W1..W13`, 100 % verlustfrei)

Jeder der 13 Kandidaten ist **trainingsfrei**, **strikt `0 %` verlustfrei** (bit-exakt oder exakte Ziel-Sampling-Verteilung) und direkt gegen die Orion-Roofline (`82,39 GB/s` GDDR5, `36,71 GB/s` DDR4, `13,03 GB/s` PCIe, `< 3.900 MiB` VRAM, `0 kB` Swap) validiert:

| Slice | Kernmechanismus & Live-Verifizierte Quellen | Ziel-Modelle & Dateien | Erwarteter Effekt & Orion-Roofline-Begründung |
| :---: | :--- | :--- | :--- |
| **`W1`** | **`need_n_rs_seq()` für N-Gram-Drafter (`W1a`) + `ReplaySSM` 2-Bank Ping-Pong Ringbuffer (`W1b`)** *(**100 % AUDITED & KEPT (CLEAN)**, `#34`, `run_id 29`!)*; Quellen: `ReplaySSM` (`arXiv:2610.13778`), `SpecLA`, `LumoTree`, `EvSpark`, `PR #26623` | `Qwen3.6` (`30x` GDN), `LFM3`, `LFM2.5`, `Inkling-2`<br>`common/common.h/.cpp`, `llama-memory-recurrent.h/.cpp`, `llama-context.cpp`, `llama-graph.cpp`, `delta-net-base.cpp`, `gated_delta_net.cu`, `ggml-cpu/ops.cpp`, `ggml-vulkan.cpp` | **LIVE VERIFIZIERT:** **`-156 MiB` VRAM** (`qwen36-35b-dflash` `3.872 -> 3.716 MiB`) & **`-212 MiB` VRAM** (`qwen36-35b` `3.808 -> 3.596 MiB`), `4/4 BIT_EXACT`, `tg 19,26 -> 20,38 t/s` (`+5,8 %`, `STAT_WIN +2,48 % +/- 1,55 %`), `26/26` `ptx_gate` (`0 B` Spill), `128k`/LFM `0 %` Reg., `0 kB` Swap |
| **`W2`** | **MoE-Routing-Aware Verification Gating & Truncation:** **`Cascade`** (`arXiv:2506.20675`) + **`EVICT`** (`arXiv:2605.00342`, EMNLP 2026) + **`S2-MoE`** (`arXiv:2608.15018`) + Generalisierung von `AdaptiveSD`/`P_surv` auf `DFlash2`, `MTP` & `N-Gram` *(Teil-Umsetzung **`Cand 3C-1` KEPT, AUDITED CLEAN**: Adaptive Draft-Length Controller auf `lfm3-dflash` `de_uml +61,17 %` & `qwen36-35b-dflash` `de_uml +20,77 %`!)* | `LFM2.5-DSpark`, `Gemma-4-26B-MTP`, `Qwen3.6-DFlash2`, `Inkling-2`, N-Gram<br>`common/speculative.cpp` | Beseitigt Experten-Fan-Out-Regressionen (`K=4`: `3,64x..3,82x` DDR4-Bytes) auf schwerer Prosa/Long-Ctx: `Cand 3C-1` bereits live mit `+20,77..+61,17 %` `de_uml`; MoE-Cost-Table (`EVICT`/`S2-MoE`) bleibt als nächster Ausbauschritt offen (`0 MiB` VRAM, `< 5 us`) |
| **`W3`** | **Natives `sm_61` `D=512` `flash_attn_ext_vec_d512` (Q-in-SMEM + warp-partitioniertes V, `64` Regs, `0 B` Spill/Stack) + `fattn-vec-rel.cuh` Unroll-Cap** *(**KEPT CLEAN**, `#35`, `run_id 30`!)* | `Gemma-4-26B` (5 Global `D=512`), `Gemma-4-E2B` (7 Global `D=512`), `Inkling-2`<br>`fattn-vec.cuh`, `fattn.cu`, `fattn-vec-rel.cuh`, `template-instances/fattn-vec-instance-{q8_0-q8_0,f16-f16}.cu`, `generate_cu_files.py`, `tests/test-backend-ops.cpp` | **LIVE VERIFIZIERT:** P1000 Microbench **`2,96x`** (`4K`) / **`3,00x`** (`16K`, `4.487 -> 1.496 us`, `nmse=1.25e-7`); `CUDA0 FLASH_ATTN_EXT` **`4.456/4.456` ON/OFF** PASS; `gemma4-26b-mtp` **`long_4k_tg +6,01 % +/- 5,49 %`** (`3/3 STAT_WIN`, `18,35 -> 19,64 t/s`, `BIT_EXACT`, **`-16 MiB` VRAM**); `gemma4-e2b-mtp` **`short_tg +0,92 %`** (`3/3 STAT_WIN`), `long_4k_tg +1,34 %` (`3/3 BIT_EXACT`), **`1,78x`** näher an `-fa off` FP32-PPL (`+0,0784` vs. `+0,1395`); `inkling2` `3/3 BIT_EXACT`, `0 %` Reg., `0 kB` Swap |
| **`W4`** | **`S3-FIFO`** (ACM SOSP 2023, `DOI:10.1145/3600006.3613147`) / **`W-TinyLFU`** (`arXiv:1512.00727`) MoE-Cache Admission Guard auf `ClassLRU` (`arXiv:2608.12103`, `Belady-MoE` `2608.07911`, `MoEpic` `2509.08342`; gestützt durch `Bevy` `2611.04794`) + **`--moe-cache-profile` JSON-v1 Domänen-Heatmap-Preload** *(**KEPT CLEAN & LIVE auf `20/20` MoE-Presets**, `#36`!)* | Alle 4 MoEs (`20/20` MoE-Presets in `models.ini` & `sync-presets.py`, `20` Heatmaps)<br>`src/llama-moe-cache-policy.h`, `src/llama-moe-cache.cpp/.h`, `common/arg.cpp`, `tests/test-moe-cache-w4.cpp` | **LIVE VERIFIZIERT (`:8081` Router `26/26` Presets, `6/6` Tests, `+0 MiB` VRAM, `0 kB` Swap):** `qwen36-35b-dflash` `agg_tg +4,42..+4,56 %` / `cold_de +6,52 %` / **`json_agent +9,19 %`** (`STAT_WIN`); `gemma4-26b-mtp` `agg_tg +4,18 %` / **`cold_de +10,61..+11,07 %`**; `lfm24b-dflash` **`cold_de +9,52 %`**; `inkling2` **`+22,1 %` pp / `-27,9 %` PCIe-Uploads** |
| **`W5`** | **BPE-Closure + 256-UTF-8-Byte-Fallback DE/EN/Code `d2t` Draft-Shortlist** (`16K..24K`, `FR-Spec` `2502.14856`, `2605.30580`) + exaktes Target-Sampling **`FlashSampling`** (`arXiv:2603.15854`) + **`Qrita`** (`arXiv:2602.01518`) + **`BADC`** (`2611.04042`) Check | `Gemma-4-E2B` / `26B` (`262K` Vocab), `Qwen3.6` (`151K`), `LFM` (`65K`)<br>Offline-`d2t`-Skript, `ggml-cuda`, `llama-sampling.cpp` | Senkt Draft-`lm_head`-Traffic **`~10x..16x`** ohne Cand-1-Umlaut-OOV-Falle; spart `[B, 262144]` Logit-Alloc & Full-Sort: **`+1,5 %..+5 %`** (`0 %` DE-Verlust) |
| **`W6`** | **Multi-Stage Model-Free -> Neural Cascade:** **`SAM-Decoding`** (`arXiv:2411.10666`) / **`SuffixDecoding`** (`2411.04975`) / **`Token Recycling`** (`2408.08696`) / `Carryover Drafting` (`2609.14717`) vor `DSpark`/`DFlash2`/`MTP` *(Teil-Umsetzung **`Cand 3C-2` KEPT, AUDITED CLEAN**: `ngram-suffix` `k_min=8` auf 3 `STAT_WIN`-Presets!)* | Alle 6 Modellfamilien (Composite `--spec-type`)<br>`common/speculative.cpp` | `Cand 3C-2` bereits live mit `+5,63..+12,58 %` `code_refactor` (`EXACT`, `0 %` Verlust bei 0 Hits); voller `SAM` Suffix-Automaton (`< 10 MiB` DDR4, `< 50 us`) als Ausbaustufe offen |
| **`W7`** | **Trainingsfreie 3-Loop Self-Speculation / FlashLoop / `KV_RESID` für `Inkling-2-Mini`:** **`LoopSpec`** (`arXiv:2609.17184`) + **`LoopCache`** (`2611.24301`) + **`LoopFill`** (`2611.19649`) *(**REJECTED / EMPIRISCH FALSIFIZIERT AUF COLAB L4**, `0` Zeilen `llama.cpp` verschmutzt!)* | `Inkling-2-Mini-UD-Q4_K_M` (`15,47 GiB`, Colab L4 `24 GiB`, `< 1,0 CU`, Baseline `PPL=6,4775`, Gate `Mean KLD <= 0,001`) | **EMPIRISCH FALSIFIZIERT:** `W7-A` `loop_agree` nur `16,02 %` (`p0`) / `17,19 %` (`p1`) / `31,25 %` (`p2`); `W7-D` FlashLoop `0/196.620` Skips (`0,00 %`, da `cos_sim(p2,p1)=0,1307`, `rel_l2=1,3461`); `W7-B/C` `KV_RESID Q4_0` `Mean KLD 0,003580..0,005605` (**`3,6x..5,6x`** über `0,001`-Gate) |
| **`W8`** | **Async GPU-Draft / CPU-Verify Pipeline:** **`PipeSpec`** (`arXiv:2505.01572`) + **`SSD / Saguaro`** (`arXiv:2603.03251`, ICLR 2026) + `shares_memory()` Auto-Bypass *(**KEPT CLEAN**, Wave 2 `#34..#40`!)* | `Qwen3.6-DFlash2`, `LFM2.5-DSpark`, `Gemma-4-26B-MTP` (Auto-Bypass)<br>`tools/server/server-context.cpp`, `common/speculative.cpp` | **LIVE VERIFIZIERT (Bare-Metal P52 `ab_w8_results.json`, `0 kB` Swap):** `qwen36-35b-dflash` **`24,34 -> 25,43 t/s` (`+4,51 %`, `3/3`, `BIT_EXACT`, `3.639 MiB`)**; `lfm24b-dflash` `-1,03 %` NEUTRAL (`3.843 MiB`); `gemma4-26b-mtp` Auto-Bypass (`+2,15 %`, `3.837 MiB`); **50-Turn `GGML_CUDA_GRAPH_DEBUG=1` Stress `50/50 PASS`** (`fatal=0`, `graph_resets=0`, `3.693 MiB`) |
| **`W9`** | **Generalisierte AVX2 `Q8_0` `D=256` All-Heads Split-KV & Tiled Prefill FA** *(**KEPT (AUDITED CLEAN)** als Kernel-Team **Cand 2**!)* | `Qwen3.6-35B-A3B` `128K` (`qwen36-35b-128k` + `128k-dflash`)<br>`ggml-cpu/ops.cpp`, `ggml-cpu.c` | Bis `8x` weniger DDR4-KV-Reads (`8:1` GQA); `10K` Ctx verifiziert **`+95,8 %` pp / `+46,7 %` tg** (`128k`) bzw. **`+93,7 %` pp / `+54,1 %` tg** (`128k-dflash`, `17,33 t/s` Tech-Prompt), `0 MiB` Extra-VRAM |
| **`W10`** | **`sm_61` FP32 WY Chunked `fused_gdn_ch`** (`C=16/32`, `arXiv:2412.06464`, `18,86 FLOP/B`, kein `1/64` FP16) + **`LFM` `6->1` Channels-Major ShortConv** *(**KEPT & CLEAN** als **Cand 7A**!)* + **`DSpark` `O(K^2)`-Concat & `32K`-Loop Cleanup** *(**KEPT & CLEAN** als **Cand 7B**!)* & `DFlash2` pre-`lm_head` Pruning | `Qwen3.6` (`30x` GDN), `LFM3` (`13x`), `LFM2.5` (`30x`), `DFlash2`/`DSpark`<br>`gated_delta_net.cu:398`, `lfm-base.cpp`, `ssm-conv.cu`, `dflash.cpp`, `dspark.cpp` | `Cand 7A+7B` live (`auditor_cand7_1` CLEAN: `lfm3-dflash +1,96..+2,42 %`, `lfm24b +1,59..+1,97 %`, **`-4 MiB` VRAM**, Microbench `4,44x..9,54x`); GDN-WY-Prefill (`+15 %..+35 %`) folgt separat |
| **`W11`** | **Unprivilegiertes `MADV_HUGEPAGE`** (`llama-mmap.cpp`, zero stall vs. `N0` `MADV_COLLAPSE` & `sudo` `MAP_HUGETLB`) + **`_MM_HINT_NTA` / `_MM_HINT_T0` Prefetch** (`Q4_K`/`Q6_K`/`R1` in `quants.c`) + **Grouped AVX2 `mul_mat_id`** (`KTransformers`/`MLX gather_qmm` für `cne1=2..7`) + **`SiTU`/FFN-Fusion** | Alle 4 MoE-Modelle (`Qwen3.6`, `Gemma-4-26B`, `LFM2.5`, `Inkling-2`)<br>`llama-mmap.cpp`, `quants.c`, `ggml-cpu.c` | Schützt Orions `9 MiB` L3 vor Cold-Expert-Pollution, senkt TLB-Misses: **`+3 %..+12 %`** CPU-MoE-Prefill/Verify (`0 MiB` VRAM, kein `sudo`) |
| **`W12`** | **Verlustfreier F16/AVX2 Exponent-Codec** (**`GAAC`** `2610.38210`, **`ZipFusion`** `2610.33719`, **`AdaCode`** `2026.emnlp-main.269`, **`SplitZip`** `2605.01708`) + **`Marconi`** (`arXiv:2411.19379`, MLSys 2025) Reuse-Aware Hybrid Prefix Checkpointing | `Gemma-4-E2B` (`128K` `f16` KV), `Inkling-2` (`256K` DDR4 `kv_base`), `Qwen3.6` GDN, `LFM`<br>`llama-memory-hybrid-iswa.cpp`, `server-slot-sched.cpp` | **`~1,15x..1,22x`** bit-exakte F16-KV-Bandbreiten-/-Kapazitätsersparnis (nur nach realer KV-Dump-Entropieprüfung); `Marconi` eliminiert Multi-Turn-TTFT auf GDN/ShortConv |
| **`W13`** | **Roadmap Quick-Wins *(KOMPLETT ABGESCHLOSSEN)*:** (1) **`models.ini` CoT-Bugfix, SoT-Pipe `v2.4.0` & `26` Presets** *(**KEPT & CLEAN** als **Cand 9**!)*; (2) **`77M` `gemma-4-E2B-it-assistant` MTP** *(**KEPT & CLEAN** als **Cand 8**: `mtp-gemma-4-E2B-it-Q4_0.gguf` + `ngram-suffix,draft-mtp`!)*; (3) **`SET_ROWS(Q8_0)` Warp-Vektorisierung** *(**KEPT & CLEAN** als **Cand 6A**!)* + `RoPE -> SET_ROWS` *(**Cand 6B REVERTED**, `Run #26`)* & **`sm_61` `MMQ` Cliffs** *(**KEPT & CLEAN** als **Cand 5 / Slice V7**!)* | `Inkling-2`, `Gemma-4-E2B`, `LFM3`, `LFM2.5`, `Gemma-4-26B`<br>`models.ini`, `sync-presets.py`, `openwebui-sot-pipe.py`, `set-rows.cu`, `mmq-config-pascal-dp4a.cuh` | **Alle `W13`-Blöcke abgeschlossen (`Cand 5`, `6A`, `8`, `9` KEPT & CLEAN; `Cand 6B` sauber verworfen):** `gemma4-e2b-mtp` **`71,50 t/s`**, SoT `cache_prompt` **`+24,07..+34,46 %` Wall-Clock** / **`+75,54..+90,88 %` PromptEval**, Inkling-2 CoT ungekürzt |
| **`W14`** *(neu)* | **`--lora-draft` Hot-Swap Domain Drafter LoRA auf `ctx_dft`** + On-Policy Self-Distillation aus exakter Zielverteilung `p_target` *(**Colab `Job 3b v2` VERIFIED PASS: `18/18` echte F16 GGUF v3 LoRAs `r=8/16/32` auf NVIDIA L4**!)* | `qwen3-0.6b` (`qwen36-35b`), `lfm2-350m` (`lfm25-24b`), alle neuralen Drafter<br>`common/speculative.cpp`, `server-context.cpp`, `domain_bench.py` | **VERIFIZIERT:** `qwen3-0.6b` **`+5,11..+6,87 pp`** Top-1 (`code_refactor` bis **`94,12 %` (`+12,02 pp`)**); `lfm2-350m` **`+8,19..+12,08 pp`** (`json_agent` bis **`90,60 %` (`+14,55 pp`)**); **4-GiB-VRAM Pareto-Gesetz:** `r=8` (`5,11..9,65 MiB`) bringt **`67,8 %..74,4 %`** des `r=32`-Gewinns bei nur **`25 %`** VRAM (`0 %` Basismodell-Änderung) |

> **Wave 2 COMPLETE (`#34..#40`, `41` SHA-256 Ledger-Einträge, Head `aa86e78970`):** Alle geplanten Wave-2-Slices sind sauber abgeschlossen und auditiert (`W1`, `W3`, `W4` live auf `20/20` MoE-Presets, Goal `#2`/L2, `W8` Async PipeSpec + 50-Turn Stress, `W14` `--lora-draft` + `18/18` LoRAs; `W7` auf Colab L4 sauber vorab falsifiziert). **Finales Kumulatives Audit:** **`45.961 / 45.961`** `test-backend-ops` PASS (`25.013` CPU + `20.948` CUDA0) + `test-moe-cache-w4 6/6` + `test-llama-mmap 489/489` + `orion-opt-lab 71/71` PASS + `:8081` Router `26/26` Presets live (`0 kB` Swap, `< 3.900 MiB` VRAM). Die vollständige Cross-Architecture-Falsifikation und die daraus abgeleitete **Wave-3 "Silicon Floor" Roadmap** stehen in Kapitel **7.6** und **7.7**.

### 7.3 Semantische Opt-In-Kategorie (Section 4, strikt Gated Only)

Alle folgenden Verfahren verändern Attention-Ausgaben, KV-Präzision jenseits `q8_0`/FWHT, Experten-Routing oder Target-`lm_head`-Kandidaten (`delta > 0`). **Keines davon darf jemals auf einem Orion-Standard-Preset aktiv sein.** Aktivierung erfolgt ausschließlich per explizitem Opt-In-Flag/Preset mit PPL-, KLD- (`-ub 16`), NIAH-, RULER- und DE/Code-Gate:

| Unterkategorie | Geprüfte 2024..2026er Verfahren & Quellen | Mechanismus & Orion-Einsatzkorridor (Opt-In) |
| :--- | :--- | :--- |
| **Opt-In KV-Quantisierung** *(trainingsfrei)* | **`TurboQuant`** (`arXiv:2504.19874`, ICLR 2026; `#20977`/`#20979`/`#23032`), **`PolarQuant`** (`2502.02617`/`2502.00527`), **`KIVI`** (`2402.02750`), **`KVQuant`** (`2401.18079`), **`JoLT`** (`2607.12550`) | `TurboQuant` (WHT + Skalar-Quant + 1-Bit QJL): qualitätsneutral bei `~3,5` Bit, `100 %` NIAH bei 3 Bit (`2,0 GiB` `128K` KV -> **`~380 MiB`**). Auf `sm_61` lohnt der höhere ALU-Aufwand nur, wenn dadurch DDR4-KV-Spill vermieden wird. |
| **Opt-In Sparse Attention & CPU-GPU Sparse Recall** | **`ShadowKV`** (`arXiv:2410.21465`, ICML 2025), **`ArkVale`** (`arXiv:2603.08727`, NeurIPS 2024), **`MagicPIG`** (`arXiv:2410.16179`, ICLR 2025), **`Quest`** (`2406.10774`), **`Twilight`** (`2502.02770`) / **`CriticalKV`** (`2502.03805`), **`MInference`**/`FlexPrefill`/`POEM` | **`ShadowKV`** auf `Qwen3.6` `128K`: `1,34 GiB` DDR4-Scan (`36,5 ms/tok`) -> `2.048` Sparse-Tokens (`10,5..21 MiB`) = **`0,8..1,6 ms` PCIe (`> 10x`)**; **`MagicPIG`**: `< 2 %` Delta in DDR4 (`~1,5..3 ms/tok`, `0` PCIe); **`ArkVale`**: `1,7x..2,2x`. |
| **Opt-In Cross-Loop KV (Inkling-2)** | **`LLA`** (`arXiv:2607.15456`, SVD+Codec bis `32x`), **`LoopVQ`** (`arXiv:2611.05304`, `0,25..0,5` bpw Cross-Loop VQ) | **Korrekter Ersatz für verworfenes `V4a` `last_loop` (`+10,63 %` PPL).** Dekompression auf `sm_61` zwingend in FP32/`__dp4a` (niemals `1/64` FP16). |
| **Opt-In MoE-Verify-Pruning, LM-Head & Hybrid State** | **`MoE-Spec`** (`2602.16052`) / **`AcceptMoE`** (`2608.02989`) / `ik_llama.cpp -ser` (`PR #239`); **`FlashHead`** (`2603.14591`, `1,75x..2,0x` `262K` LM-Head); **`SuffixReplay`** (`2609.33477`) / **`Tail-Replay`** (`2608.30310`) / **`SinkState`** (`2611.14246`) | `+10..30 %` Verify-Durchsatz (verändert Target-Logits -> nur Opt-In); `FlashHead` für `262K` Target nur Opt-In (Standard nutzt verlustfreies `Qrita`/`FlashSampling`); `SinkState` CPU-SVD birgt 6-Kern-Contention auf i7-8850H. |

### 7.4 Zwingende Architektur-Regeln (`Inkling-2` `Rel-Bias` `kq_b` & Ausschluss-Katalog)

#### Pflicht-Constraints für Sparse-Attention-Prototypen auf Orion
1. **`Inkling-2-Mini` `Rel-Bias` (`kq_b`) Regel (UNVERLETZLICH):** Der relative Attention-Bias `B[q_pos - k_pos]` hängt von der exakten logischen Distanz `i - j` ab. Jede Sparse-/Eviction-Methode (`ShadowKV`, `ArkVale`, `MagicPIG`, `Quest`, `Twilight`, `CriticalKV`) **MUSS**:
   - **(a)** die originalen logischen Token-Positionen je nicht-kontiguierlicher Page mitführen, damit `kq_b` stets den echten Abstand `q_pos - k_pos` indiziert;
   - **(b)** **`max_{j in page} B[q_pos - j]`** zur Page-Obergrenze addieren, da eine Schranke über `Q * K^T` allein **`Q * K^T + kq_b`** mathematisch **nicht** begrenzt;
   - **(c)** **ausschließlich** auf die `8` Global-Softmax-Layer (`kv_base`) angewendet werden (niemals auf die `40` SWA-Layer `kv_swa`, ShortConv oder GDN).
2. **`Gemma-4-26B` `DKQ=512` Regel:** `ShadowKV` Low-Rank-Pre-RoPE-K benötigt bei `D=512` einen höheren Rang `r`, wodurch die GPU-K-Einsparung kleiner ausfällt als bei `D=128/256`.

#### Kompakter Ausschluss-Katalog für Workstation Orion (Section 7 des Reports)
- **Trainings-/Kalibrierungspflichtige Verfahren ausgeschlossen für installierte Orion-GGUFs:** `D2-MoE`, `Sub-MoE`, `MoE-SVD`, `MoBE`, `MergeMoE`, `SpinQuant`, `QuIP#`, `QTIP`, `AQLM`, `LayerSkip`, `LoopAhead`, `DuoAttention`, `SeerAttention`, `NSA`, `Palu`, `CLLA`, `CECAR`, `HOBBIT`, `BuddyMoE`. SVD auf bereits quantisierten `Q4_0`/`Q4_K`-GGUFs kumuliert Fehler, passt dennoch nicht in `3.900 MiB` VRAM und belastet Orions `9 MiB` L3. *(Nur bei künftiger Re-Quantisierung aus Upstream-BF16 relevant.)*
- **Inkompatible Hardware (`sm_75+` Tensor Cores / AMX / AVX-512 / AMD NPU):** `Unweight`, `ZipServ`, `FLUTE`, `BitBLAS`, `SageAttention`, `KTransformers` AMX/AVX-512, `ROCm/FastFlowLM`.
- **Entropie-Kollaps & Layout-Bruch auf 4-Bit-GGUFs:** `DFloat11`, `ZipNN`, `NeuZip`, `EntroLLM` auf Block-32 `Q4_0`/`Q4_K`/`Q8_0` (bestätigt unsere Messungen aus Kapitel 4.1!), `T-MAC`/`BitNet TL2` (1..2 Bit vs. natives 4-Bit `vpshufb`/`__dp4a`), `ik_llama.cpp -rtr` / `N2` `_r4`.
- **I/O- & Prefetch-Ausschluss spezifisch auf Orion:** Direct-NVMe/P2PDMA/GDS (`BaM`, `gpu-nvme-direct`, `nvidia-fs`, `FlashMoE`, `LLM in a Flash`) und `B=1..4` PCIe-Prefetch (`ProMoE`, `Fate`, `ExpertFlow`) sind **speziell auf dem ThinkPad P52** ausgeschlossen (alle 4 MoEs liegen bereits mit `0 kB` Swap in `32 GiB` DDR4 @ `36,71 GB/s >> 3,0 GB/s` NVMe; `sudo` verboten; `nvidia-open` droppt `sm_61`; `Bevy` `2611.04794` bestätigt unser `N1`-Ergebnis). Auf ram-begrenzten Multi-Hardware-/Server-Plattformen behalten Direct-NVMe & `DFloat11` für `BF16` hingegen ihren vollen Stellenwert (siehe Kapitel 5 & 6).

### 7.5 Phase 2 nach der Kernel-Ausoptimierung: Agent-Harnessing mit Google Research Harness^2

Sobald die verlustfreie Inferenz-Geschwindigkeit (`tok/s`, Prefill, Long-Context-KV) nahe an der physischen Hardware-Roofline liegt, verschiebt sich der größte Hebel lokaler KI von den Modellgewichten auf das **Agenten-Harness** um das gefrorene Basismodell herum.

- **Verifizierte Primärquelle:** **`google-research/harness2`** (*"Harness^2: Recursive Agent Harnessing for an Open World"*, **`arXiv:2610.14224`**, Google Cloud AI Research + Northwestern University, Oktober 2026, Apache 2.0).
- **Kernprinzip:** Statt Modellgewichte zu verändern, optimiert `Harness^2` rekursiv die **8 modularen Harness-Bausteine** (`System Prompt`, `Guardrails`, `Memory`, `Tool Guidance`, `Subagents`, `Skills`, `Scripts`, `Plugins`) über einen **`Propose -> Probe -> Compose`**-Zyklus (kontrastive Auswertung ohne Ground-Truth-Key) kombiniert mit einer persistenten **Improvement-Library**.
- **Klare Abgrenzung & Einsatz auf Orion / RTX 3090 / Strix Halo:**
  - **NICHT für deterministische `llama.cpp`-CUDA-/AVX2-Kernel-Optimierung:** Für Kernel-Engineering sind exakte deterministische Gates (`test-backend-ops`, `ptx_gate`, `orion_nvbench_lite.cuh`, `stats ab` und `orion_opt_lab evolve`) deutlich präziser, schneller und ressourcenschonender.
  - **Großer Multiplikator für Phase 2 (lokale Agent-Intelligenz):** Nach Abschluss der verlustfreien Speed-Ausoptimierung (`tok/s`) lassen sich über `harness2` (OpenCode-/Codex-kompatibel) maßgeschneiderte Harnesses für gefrorene lokale Modelle (**`Qwen3.6-35B`**, **`Gemma-4-26B`**, **`LFM2.5-24B`**, **`Gemma-4-E2B`**) herausoptimieren. Das optimierte Harness-Artefakt ist rein deklarativ/skriptbasiert und kostet zur Laufzeit praktisch **`0` Extra-Latenz** auf Orion, RTX 3090 oder Strix Halo.

### 7.6 Stage 2A Cross-Architecture Falsification (P1000 sm_61, T4 sm_75, L4 sm_89)

Die Stage-2A-Falsifikationskampagne prüfte alle 5 physikalischen Gesetze und analytischen Näherungen von `orion-opt-lab` über **3 diskrete PCIe-GPU-Architekturen** (`Quadro P1000 sm_61`, `Tesla T4 sm_75`, `NVIDIA L4 sm_89`; A100-Colab-Pool durch `HTTP 503` nicht verfügbar) und alle 6 Produktionsmodellfamilien:

#### Cross-Architecture Layer-0 Silicon-Profile (`orion-opt-lab hw-probe`)

| Plattform | GPU / Arch | VRAM (MiB) | CPUs | GPU Read (GB/s) | CPU Read (GB/s) | PCIe `alpha` (us) | PCIe `beta` (GB/s) | `k_cpu_dma` | `k_dma_cpu` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Workstation Orion (P52 v2)** | `Quadro P1000` (`sm_61`) | 4.031 | `6C/12T` | `88,09` (`Copy 82,41`, 10s sust. `80,34..81,82`) | `30,37` (Knee `20,32`, STREAM `35,3`) | `6,9106` | `12,8256` H2D (`13,0762` D2H) | `0,8516` | `0,9882` |
| **Colab T4 (`Exp 1/2/3A/4/5A`)** | `Tesla T4` (`sm_75`) | 15.360 | `8` | `279,919` (`L2 660,978`) | `48,179` | `7,5273` | `12,1222` | `0,9261` | `1,0084` |
| **Colab L4 (`Exp 1/2/3A/4/W14`)** | `NVIDIA L4` (`sm_89`) | 23.034 | `12` | `258,27` (`L2 1.560,381`) | `65,508` | `6,7182` | `12,1264` | `0,9646` | `0,9983` |

#### Synthese der 6 verifizierten Stage-2A-Experimente

1. **`Exp 1` (L4 `99` Traces + `10` CUDA-Graph-Checks & T4 `39` Traces, Law-1-Fehler exakt `0,000000 us`):**
   - **3 strukturelle v2->v3 Systemmodell-Defekte auf L4 (`MAPE(T_step) 47,608 %` Pipe / `46,505 %` Raw; Bubble `68,389 %` / `50,815 %`) und T4 (`53,954 %` / `53,138 %`) repliziert:** (a) PLE-/`token_embd`-`GET_ROWS`-Lookups als volle dichte Streaming-Bytes gezählt (`gemma4-e2b` L4 `10,51` vs. `24,05 ms`, T4 `14,47` vs. `32,64 ms`), (b) synchrones **`S1b copy_wgt` PCIe-Staging (`1,26..2,38 s`) bei `B >= 64`** (`lfm25-24b` L4 `1,30..1,88 s`, `gemma4-26b` `1,41..1,93 s`, `qwen36` `1,40..2,38 s`), (c) fehlendes **`B = 256` Compute-/FLOPS-Dach** (`lfm25-24b` T4 `248,1` vs. `64,1 ms`, L4 `139,3` vs. `69,3 ms`).
   - **Theorem 1 bestätigt:** Auf reinem MoE ohne Shared Expert (`lfm25-24b`) regrediert Intra-Layer-Overlap bei `f_cpu=0,50` auf T4 durchgängig (`-0,90 %..-16,04 %`) -> Auto-Gating auf `serial` (`ORION_DISABLE_MOE_INTRA_OVERLAP=1`) physikalisch gerechtfertigt.
   - **CUDA-Graph Replay (`ORION_CUDA_PROFILE_GRAPHS=1` vs. `0`) als Top-Hebel bewiesen:** **`+11,34 %..+32,43 %` Wall-Time-Reduktion auf `10/10` L4-Punkten** (und `+20,04 %..+24,24 %` auf `4/4` T4-Punkten), darunter **`+32,43 %`** auf `gemma4-e2b` (`10,51 -> 7,10 ms`, `72,85 -> 120,14 t/s`), **`+30,96 %`** auf **Hybrid-`gemma4-26b`** (`f=0,98`: `34,70 -> 23,95 ms`, `15,86 -> 19,50 t/s`), **`+28,05 %`** auf **Hybrid-`lfm25-24b`** (`f=0,98`: `35,12 -> 25,27 ms`, `17,08 -> 20,72 t/s`) und `+11,34 %..+29,86 %` auf `qwen36`.
2. **`Exp 2` (`1.193.547` echte MoE-Tokens über 4 MoEs: `qwen36` `297.808`, `inkling2` `301.575`, `gemma4-26b` `296.553`, `lfm25-24b` `297.611`):**
   - **Kalibrierte `w4_s3fifo` Zipf-Exponenten (jetzt aktiv in `orion_opt_lab/optimize.py`):** **`qwen36: 0,246`** (`Miss@0,20 = 27,0 %`), **`inkling2: 0,283`** (`32,3 %`), **`gemma4-26b: 0,319`** (`33,5 %`), **`lfm25-24b: 0,402`** (`43,7 %`). Ersetzt das falsifizierte Legacy-`cap_frac**0.55` (`13,51..24,94 pp` RMSE -> `5,88..8,51 pp`, `2,0x..3,5x` genauer).
   - **`W4+CUSUM` falsifiziert (`12/12` schlechter):** Übertriggert `90..898x` bei Topic-Shifts und **`15..1118x`** stationär. Statisches **`W4 S3-FIFO/W-TinyLFU`** gewinnt `11/12` Shift-Trajektorien gegen Baseline ClassLRU und senkt PCIe-Uploads um `+0,4 %..+2,7 %` (`qwen36`/`gemma4-26b`/`lfm25-24b`) bzw. **`-26,5 %..-27,9 %`** (`inkling2`).
3. **`Exp 3A` (`5/5` Paare, `320` Trials / `640` Chunks je Paar, Law 5 `alpha(H_sem, domain, T)`):**
   - Starke universelle Korrelation `r(H_sem, alpha) in [-0,839, -0,727]`, `R^2 in [0,816, 0,942]` (`MAE = 0,026..0,037`).
   - Kausales **`K*(H_sem)` schlägt bestes statisches `K` auf `5/5` Paaren (`+0,16 %..+8,54 %`):** `lfm3-1.7b` (T4) **`+8,54 %`** (`80,1 -> 86,9 t/s`), `gemma4-e2b` (T4) **`+6,74 %`** (`83,3 -> 88,9 t/s`), `qwen36` (L4) **`+1,41 %`** (`71,8 -> 72,8 t/s`), `gemma4-26b` (L4) `+0,75 %` (`85,3 -> 86,0 t/s`), `lfm25-24b` (L4) `+0,16 %` (`96,5 -> 96,6 t/s`).
4. **`Exp 4A/4B` (Autoregressiver KLD-Sweep `-ub 1..512` & Cross-Backend Audit):**
   - **`q8_0` KV praktisch verlustfrei:** Auf `gemma4-e2b`, `qwen36` und `lfm25-24b` addiert `q8_0` KV nur **`+0,0001..+0,0035` KLD** über `f16_fa_on`.
   - **`gemma4-26b` Router-Sensitivität (`14x` vs. `qwen36`, `75x` vs. `gemma4-e2b`):** Jede `-ub`- oder `-fa`-Änderung (`-ub 512 -> 1`) erzeugt **`0,090456` KLD** (`89,522 %` SameTop, `max_kld 10,26`); Cross-Backend `pure_cpu_vs_base_hybrid` erzeugt `0,00566..0,09269` KLD (`FAIL_CORRUPTION`). Same-Backend `W4` KLD-Gate folgt nach W4-Rebuild auf Colab.
5. **`Exp 5A` (T4 Ridge-Point, Coupon-Collector & Prefix Reuse):**
   - MoE Coupon-Collector bestätigt: Bei `lfm25-24b` (`B=32`) steigen die aktiven Experten auf `u(32) = 55,89` (`u(32)/k = 13,97x`), `Step Ratio = 15,93x`, sodass `Decode B_ridge` von **`17,29`** (Dense `gemma4-e2b`) auf **`2,97`** (MoE) kollabiert.
   - Prefix-Reuse `rho = 0,9` bei `L = 4096`: TTFT-Speedup **`6,95x`** (`gemma4-e2b`, `531,1 -> 76,4 ms`) und **`6,19x`** (`lfm25-24b`, `22.066,7 -> 3.562,5 ms`).
6. **`W14` Rank-Scaling (`Job 3b v2`, L4, `18/18` F16 GGUF v3 LoRAs, `935,44 s`, `0` Fehler):**

| Drafter (Teacher) | Rang | Größe (MiB) | Mean PPL | Mean Top-1 (%) | Top-1 Gain (pp) | `E[tau_tf@5]` | Beste Domäne (`r=32`) | Effizienz (`pp/MiB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| `qwen3-0.6b` (`qwen36-35b`) | `r=0` | `0,00` | `4,669` | `78,24` | `+0,00` | `3,049` | `code_refactor` `82,10 %` | - |
| `qwen3-0.6b` (`qwen36-35b`) | **`r=8`** | **`9,65`** | `3,257` | **`83,35`** | **`+5,11`** | **`3,463`** | `code_refactor` `91,43 %` (`+9,33 pp`) | **`+0,529`** (`74,4 %` Gewinn / `25 %` VRAM) |
| `qwen3-0.6b` (`qwen36-35b`) | `r=16 / r=32` | `19,28 / 38,53` | `3,058 / 2,892` | `84,28 / 85,11` | `+6,04 / +6,87` | `3,537 / 3,586` | `code_refactor` **`94,12 %` (`+12,02 pp`)** | `+0,313 / +0,178` |
| `lfm2-350m` (`lfm25-24b`) | `r=0` | `0,00` | `6,084` | `65,45` | `+0,00` | `2,142` | `json_agent` `76,06 %` | - |
| `lfm2-350m` (`lfm25-24b`) | **`r=8`** | **`5,11`** | `3,653` | **`73,64`** | **`+8,19`** | **`2,623`** | `json_agent` `87,15 %` (`+11,09 pp`) | **`+1,604`** (`67,8 %` Gewinn / `25 %` VRAM) |
| `lfm2-350m` (`lfm25-24b`) | `r=16 / r=32` | `10,20 / 20,39` | `3,282 / 2,964` | `75,81 / 77,53` | `+10,36 / +12,08` | `2,790 / 2,911` | `json_agent` **`90,60 %` (`+14,55 pp`)** | `+1,016 / +0,593` |

### 7.7 6-Modell-Engpassaudit, Systemmodell-v3-Defekte & Wave-3 Silicon-Floor Roadmap

Die Live-Extension `#2` (`orion-opt-lab diagnose` + `optimize` + `512..16k` Long-Context-Sweep auf Workstation Orion P52) prüfte alle 6 Kernmodelle gegen sämtliche Sicherheits- und Telemetrie-Gates (**`Peak VRAM 2.584..3.865 MiB < 3.900 MiB`**, **`VmSwap = 0 kB`**, `NVML OK(0x0)`, `MECE Error <= 5,6e-9 us`). Bei allen 6 Modellen wurde `L1`-Mikrokernel-Arbeit unterdrückt (`l1_suppressed = True`), weil `L4 + L3 + L2` zusammen **`26,1 %..43,4 %`** der Schrittzeit ausmachen:

| Modell (P52 Live) | `T_obs` (ms) | `T_hat` (ms) | `\|r\|/T` (%) | Stage-3 Guard | MECE `L4 / L3 / L2 / L1 / L0` (%) | Long-Ctx `512 -> 16k` (`tg` / `pp`) | Peak VRAM |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| `qwen36-35b-dflash` | `163,43` | `158,01` | **`3,31 %`** | `MODEL_VALIDATED` | `18,2 / 22,4 / 2,2 / 25,1 / 31,9` | **`-34,2 %`** (`19,96 -> 13,14`) / `-12,7 %` | `3.625..3.711` |
| `gemma4-26b-mtp` | `170,80` | `145,93` | `14,56 %` | `CODE_FIX_BEATS_FLAGS` | `9,2 / 31,5 / 2,8 / 29,8 / 26,8` | **`-26,6 %`** (`22,83 -> 16,76`) / `-16,4 %` | `3.803..3.865` |
| `lfm24b-dflash` | `190,00` | `111,73` | `41,19 %` | `CODE_FIX_BEATS_FLAGS` | `11,9 / 28,1 / 2,3 / 39,8 / 17,8` | **`-34,9 %`** (`27,12 -> 17,66`) / `+0,3 %` | `3.819..3.847` |
| `inkling2-q4km-128k-solo` | `197,96` | `782,12` | `295,09 %` | `CODE_FIX_BEATS_FLAGS` | `2,6 / 20,3 / 8,1 / 30,4 / 31,7` *(+`6,9 %` unattr.)* | `256K` Solo (`0 kB` Swap) | `3.773` |
| `gemma4-e2b-mtp` | `37,77` | `84,00` | `122,39 %` | `CODE_FIX_BEATS_FLAGS` | `22,4 / 0,2 / 3,6 / 45,7 / 28,2` | **`-40,5 %`** (`71,88 -> 42,74`) / **`-60,1 %`** | `2.584..2.636` |
| `lfm3-1.7b-dspark` | `53,29` | `42,43` | `20,38 %` | `CODE_FIX_BEATS_FLAGS` | `26,3 / 0,1 / 1,5 / 42,0 / 30,1` | Dense `32K/160K` | `2.842` |

#### Die 6 exponierten v2 -> v3 Systemmodell-Defekte (`orion-opt-lab`)

1. **LoopLM 3x `layer_id` Aliasing:** `inkling2` (`T_hat = 782,1` vs. `T_obs = 198,0 ms`, `295,1 %`) -> `(layer_id, loop_pass_idx)` via monotoner Split-Segmentierung in `bubble_trace.py` tracken.
2. **PLE / `token_embd` Sparse-`GET_ROWS`-Bytes:** `gemma4-e2b` (`648,6 MiB` PLE als Full-Table-Read berechnet: `122,4 %` P52 / `95,9 %` T4) -> `GET_ROWS` als `O(B * row_bytes)` modellieren.
3. **`S1b copy_wgt` PCIe-Staging bei `B >= 64`:** `1,26..2,38 s` sync PCIe-Stall in `Exp 1` + `7,67..7,98 ms/ev` `copy_wgt` auf P52 -> stückweises `T_copy_wgt(B, f_cpu, E_sat)` in `dag_solver.py`.
4. **`B = 256` Compute-/FLOPS-Dach:** `lfm25-24b` (`3,87x` T4) und `gemma4-e2b` (`2,83x` T4) kreuzen `B_ridge` -> volle Roofline `max(bytes / (bw * eta(B)), flops(B) / peak_tops_eff)`.
5. **`B_k20` CPU-MoE-Tax & `sm_61` Small-`M`-GEMV-Eta:** `lfm24b` `cpu_split_64/66/70` fallen auf `2,85..5,18 GB/s` (`9,4..17,1 %` Eta vs. `30,37 GB/s` Peak / `20,32 GB/s` Knee); `gemma4-e2b`/`lfm3` GPU-GEMVs laufen bei `38,2..41,8 %` -> `t_barrier_us + bytes / bw_cpu_eff` + `eta_sm61(M)` einbauen.
6. **`gemma4-26b` Router-Tile-Sensitivität:** `0,082..0,100` KLD bei jeder `-ub`/`-fa`-Änderung -> `ffn_gate_inp` auf `F32` pinnen, KLD-Gates strikt same-backend/same-`-ub` erzwingen.

#### Priorisierte Wave-3 "Silicon Floor" Roadmap (Top-Down `L4 -> L3 -> L2 -> L1`)

| Rang | Wave-3 Arbeitspaket | Ziel-Modelle & Schicht | Verifizierter Hebel / Begründung | VRAM / Risiko |
| :---: | :--- | :--- | :--- | :---: |
| **1** | **Hybrid CUDA Graphs (Full + Hybrid-MoE Replay)** | Alle 6 Modelle (`inkling2`, `gemma4-26b`, `lfm24b`, `qwen36`) / `L2` | `Exp 1` L4: **`+11,3 %..+32,4 %`** Wall-Time-Reduktion auf `10/10` Punkten (inkl. **`+31,0 %`** Hybrid-`gemma4-26b`, **`+28,1 %`** Hybrid-`lfm25-24b`); `inkling2` `delta_graph = 3,15 ms/ev` | `0 MiB` (Multi-Shape LRU `K=2..4`) |
| **2** | **Online `K*(H_sem)` Controller in `llama-server` (Law 5)** | Alle 5 neuralen Spec-Modelle (`lfm3`, `gemma4-e2b`, `lfm24b`, `qwen36`, `gemma4-26b`) / `L4` | `Exp 3A` (`R^2 = 0,82..0,94`): **`+6,74 %..+8,54 %`** Dense; behebt `lfm24b` Over-Drafting (`k_obs=2,98 > optimal_k=1`) & `gemma4-e2b` Under-Drafting (`k_obs=2,80 < K*=8`, `spec_loss=12,68 %`) | `0 MiB` (`0 %` Verlust) |
| **3** | **CPU-MoE `B_k20 -> B_sat` Barrier-Abbau & `gemma4-26b` `F32`-Router-Pinning** | `lfm24b`, `qwen36`, `gemma4-26b` / `L1` + Fidelity | Hebt `lfm24b` CPU-MoE-Splits aus dem `2,85..5,18 GB/s` (`9,4..17,1 %`) Barrier-Loch Richtung `20..30 GB/s`; `F32`-Pinning auf `ffn_gate_inp` stoppt `0,09` KLD Router-Drift | `< 16 MiB` (`< 3.900 MiB` Guard) |
| **4** | **Async `S1b copy_wgt` DMA + `copy_inp` Split-Wait-Abbau** | `inkling2`, `lfm24b`, `qwen36`, `gemma4-26b` / `L3 + L2` | Eliminiert `1,26..2,38 s` sync PCIe-Staging bei `B >= 64` und senkt `6,7..19,8 ms/ev` Decode-Sync-Tax (`inkling2` `12,16 ms copy_inp + 7,67 ms copy_wgt`, `lfm24b` `7,98 + 4,25 ms`) | `<= 32 MiB` |
| **5** | **Systemmodell v3 Fixes (`orion-opt-lab`)** | Alle 6 Modelle + T4/L4 / Tooling | Schließt alle 6 exponierten Defekte -> senkt `dag_solver` MAPE von `47..54 %` (L4/T4) & `15..295 %` (P52) auf **`< 5,0 %`** für automatisierte Offline-Konfigurationssuche | `0 MiB` (Python-only) |
| **6** | **P52 Autoregressives `W14` `--lora-draft` (`r=8` Pareto) + Same-Backend `Exp 4B` `W4` KLD-Gate** | `qwen36`, `lfm24b`, `lfm3`, `gemma4-26b` / `L4 + Gate` | Validiert die `18/18` trainierten F16 GGUF v3 LoRAs (`r=8` `5,11..9,65 MiB`) live via `verify_w14_trained_lora_p52.py` + schließt den letzten offenen Same-Backend-`W4`-KLD-Gate (`<= 1e-4`) | `5,1..9,7 MiB` (`r=8`) |

---

## 8. Live-Protokoll-Log (Laufend aktualisiert)

Dieser Abschnitt protokolliert chronologisch alle laufenden und abgeschlossenen Kernel-, Preset- und Forschungs-Ergebnisse. Neue Einträge werden unten im identischen Format angehängt, ohne die vorherigen Kapitel umzuschreiben.

### Eintrag 2026-11-25-01 | Orion Gesamt-Meilenstein (Phase 1..V8 abgeschlossen)
- **Team / Bereich:** Orion Core Engine & CUDA/CPU Kernel Lab
- **Status:** `ABGESCHLOSSEN & LIVE`
- **Scope:** Vollständige Ausrollung von `Slices 1..10`, `E1/E2`, `L1`, `P1`, `Q1`, `R1`, `R2`, `R5a`, `S1a/S1b`, `S2`, `T1..T4`, `U1`, `U2`, `U4a/U4b`, `V1 (+ Tight-VRAM-Guard)`, `V5a/c/d`, `V6`, `V8` über alle `23` aktiven Open-WebUI-Presets.
- **Verifizierte Kennwerte:**
  - `Qwen3.6-35B-A3B`: Plain `19,01 t/s` (`+72 %`), DFlash2 **`26,83 t/s` (`2,42x`)**, `4,2K`-Ctx `+17,18 %` (V8), `128K` `15,03 t/s`.
  - `LFM2.5-24B-A2B (QAD-Q4_0)`: Plain `27,2..29,8 t/s`, pp `263,9..274,3 t/s` (`8,1x`), DSpark-Q4_0 `26,69 t/s` (`4,2K`-Ctx `+14,50 %`).
  - `Gemma-4-26B-A4B`: Plain `23,0..23,7 t/s`, MTP **`26,4..27,3 t/s`**, pp `158,3..184,3 t/s`.
  - `Inkling-2-Mini`: Solo `256K` `12,07 t/s` / pp `73,7 t/s` (`2,7x`), 8-Slot `16,7..17,0 t/s` (`0 KiB` Swap).
  - `Gemma-4-E2B`: natives `f16/f16` KV `40,95..42,10 t/s` (`+21,82 %` bei `3,5K`), pp `1.220..1.440 t/s`, `2.416 MiB` VRAM.
  - `LFM3-1.7B-Q8_0`: `35,0..37,3 t/s` (`80,7 GB/s = 98 % GDDR5`).
- **Invarianten:** Alle Presets `< 3.900 MiB` Peak VRAM, `0 KiB` Worker-`VmSwap`, `100 %` bit-exakt, Port `11434` geschlossen.

### Eintrag 2026-11-25-02 | Kernel-Team (`f882ce0f`) | Cand 1: Naives ID-Prefix FR-Spec / VocabTrim
- **Team / Agent:** Kernel-Team (`f882ce0f`)
- **Status:** `REVERTED` *(Clean nach Forensic Audit, geloggt in `DEAD_ENDS.md`)*
- **Hypothese:** Beschleunigung des `lm_head` durch naives Abschneiden der Vokabular-Zeilen nach Token-ID-Präfix (FR-Spec / VocabTrim).
- **Verifizierte Messung:** **`-5,0 %` bis `-14,3 %` Regression** auf deutschen Umlaut-Prompts und Code.
- **Root-Cause & Lehre:** Deutsche Umlaute und häufige BPE-Subword-Tokens liegen auf hohen Token-IDs und fallen aus dem naiven ID-Präfix (OOV-Effekt). Künftige Umsetzung erfolgt ausschließlich nach **Slice `W5`** (256-UTF-8-Byte-Fallback + DE/EN/Code BPE-Closure `d2t` + `Qrita`/`FlashSampling`).

### Eintrag 2026-11-25-03 | Kernel-Team (`f882ce0f`) | Cand 2 (Worker-Abschluss): AVX2 `Q8_0` All-Heads GQA-FA (`DK=DV=256`) + `--kv-offload-draft` + `[qwen36-35b-128k-dflash]`
- **Team / Agent:** Kernel-Team (`f882ce0f`)
- **Status:** `UEBERGEGANGEN IN EINTRAG 2026-11-25-06 (KEPT & CLEAN)`
- **Scope:** Generalisierung der AVX2 `Q8_0` All-Heads GQA-FlashAttention auf Non-RelBias `DK=DV=256` (`W9`) + `--kv-offload-draft` + neues Preset **`[qwen36-35b-128k-dflash]`** (`moe-cache-mib = 850`).
- **Verifizierte Worker-Messergebnisse (3-Pair A/B, `~5K ctx`):**
  - **`qwen36-35b-128k`:** pp **`+60,2 %`** (`73,55 -> 117,81 t/s`, `3/3`), tg **`+15,1 %`** (`10,83 -> 12,46 t/s`, `3/3`), isolierter CPU-FA-Kernel **`2,99x..3,11x`** schneller (`-64,7 %` CPU-Zeit), Peak VRAM **`3.854 MiB`**, `0 kB` Swap.
  - **`qwen36-35b-128k-dflash` (`mc=850`):** pp **`+59,2 %`** (`72,47 -> 115,39 t/s`, `3/3`), tg **`+13,4 %`** (`10,93 -> 12,40 t/s`, `3/3`), `3/3` **`100 % BIT-EXACT`**, Peak VRAM **`3.822..3.826 MiB`**, `0 kB` Swap.

### Eintrag 2026-11-25-04 | Paper-Research-Team (`1414f7e1`) | Start 2024..2026 Paper-Audit (`orion-semantic-paper-research-2026.md`)
- **Team / Agent:** Paper-Research-Team (`1414f7e1`)
- **Status:** `UEBERGEGANGEN IN EINTRAG 2026-11-25-05`
- **Scope:** 5-Track-Literatur- und Engine-Synthese gegen die Orion-Hardware-Roofline und `llama.cpp b12631`.

### Eintrag 2026-11-25-05 | Paper-Research-Team (`1414f7e1`) | 2024..2026 Paper- & Engine-Audit abgeschlossen (`VICTORY CONFIRMED`)
- **Zeitstempel:** `2026-11-25 13:37`
- **Team / Agent:** Paper-Research-Team (`1414f7e1`)
- **Status:** `VICTORY CONFIRMED & IN KAPITEL 7 INTEGRIERT`
- **Artefakt:** `docs/PAPER_RESEARCH_2026_EN.md` (`414` Zeilen, `85.420` Bytes, `0` Em-/En-Dashes, alle Primärquellen und `llama.cpp b12631` `git log` / Quellcode-Zeilen live verifiziert).
- **Wichtigste Ergebnisse:**
  - **2 kritische Quellcode-Korrekturen:** `NVFP4` läuft bereits nativ auf `sm_61` `__dp4a` + CPU `I2`; `Gemma-4` setzt `attn_soft_cap == false` (`DKQ=512` verpasst `V8` nur wegen `fattn.cu:709` Cap `Q->ne[0] <= 256`); `PR #21038` FWHT KV-Rotation ist bereits in `b12631` gemergt.
  - **13 strikt `0 %` verlustfreie W-Phase-Slices (`W1..W13`)** gerankt und dokumentiert (`ReplaySSM`/`EvSpark` + `need_n_rs_seq()`, `Cascade`/`EVICT`/`S2-MoE`, `DKQ=512` `fattn-vec`, `S3-FIFO`/`W-TinyLFU`, DE/EN/Code BPE-Closure `d2t` + `FlashSampling`/`Qrita`, `SAM-Decoding`/`SuffixDecoding`, `LoopSpec`/`LoopCache`/`LoopFill`, `PipeSpec`/`SSD`, `D=256` AVX2 Split-KV, `sm_61` FP32 WY GDN + `LFM 6->1` ShortConv, `MADV_HUGEPAGE` + `_MM_HINT_NTA`/`T0` + `SiTU`, `GAAC`/`SplitZip` + `Marconi`, `models.ini` `reasoning-budget=8` Fix + `77M` MTP).
  - **Strikte Isolation von Section 4 (Opt-In Near-Lossless)** (`TurboQuant`, `ShadowKV`, `ArkVale`, `MagicPIG`, `LLA`, `LoopVQ`, `MoE-Spec`, `FlashHead`) inkl. verbindlicher **`Inkling-2` `Rel-Bias` `kq_b` Regel** und vollständigem Ausschluss-Katalog.

### Eintrag 2026-11-25-06 | Kernel-Team (`f882ce0f`) | Cand 2 final `KEPT & CLEAN` + Start Cand 3 (Iteration 4/32)
- **Zeitstempel:** `2026-11-25 14:48`
- **Team / Agent:** Kernel-Team (`f882ce0f`), Forensic Audit (`auditor_cand2_1`), Explorer (`teamwork_explorer_cand3_1`)
- **Status:** Cand 2 **`KEPT (AUDITED CLEAN)`** | Cand 3 **`GESTARTET (Iteration 4/32)`**
- **Cand 2 Finales Audit- & 10K-Kontext-Ergebnis (`auditor_cand2_1` = CLEAN):**
  - **`qwen36-35b-128k` (`10K` Kontext):** pp **`+95,8 %`** (`47,87 -> 93,75 t/s`), tg **`+46,7 %`** (`8,08 -> 11,86 t/s`), Peak VRAM **`3.850 MiB`**, **`0 kB` Swap**.
  - **`qwen36-35b-128k-dflash` (`mc=850`, `10K` Kontext):** pp **`+93,7 %`** (`3/3`), tg **`+54,1 %`** (`3/3`), Peak VRAM **`3.778 MiB`**, **`0 kB` Swap**; Tech-Prompt DFlash2 **`17,33 t/s`** (`da/dn = 175/238 = 0,735`).
  - **Verifizierter KV-Split (`--kv-offload-draft`):** Target CPU KV **`1.360 MiB`**, Drafter CUDA0 SWA KV **`28,69 MiB`**.
  - **Forensic Audit Gate (`auditor_cand2_1` CLEAN):** Build Exit `0`, CPU `test-backend-ops` ON/OFF **`7.327/7.327` PASS**, `Inkling-2-Mini` No-Op-Gate **`3/3` `100 % BIT-EXACT`**, `0` Em-/En-Dashes, Port `11434` geschlossen, GPU Idle **`136 MiB`**.
- **Kandidat 3 gestartet (Iteration 4/32, `teamwork_explorer_cand3_1` aktiv):**
  - **Scope:** DFlash2-Conv-Fusion (`216 -> 24` CUDA-Ops in `dflash2.cpp`) + `spec-draft-n-max`-Re-Sweep + Adaptive Draft-Length & Multi-Stage N-Gram/Suffix-Kaskade.
  - **Nächster Schritt:** Exploration & Roofline-Filter durch `teamwork_explorer_cand3_1`, danach Single-Slice Implementierung & 3-Pair A/B-Gate.

### Eintrag 2026-11-25-07 | Multi-Hardware Tooling (`orion-opt-lab`), Wave 2 Queue & Zwischenstand Cand 3A (`f882ce0f`)
- **Zeitstempel:** `2026-11-25 15:14`
- **Team / Bereich:** Orion Tooling (`orion-opt-lab`) & Kernel-Team (`f882ce0f` / `worker_cand3a`)
- **Status:** `orion-opt-lab` **`VERIFIZIERT (4/4 PASS)`** | Wave 2 **`QUEUED_WAITING_FOR_LOCK`** | Cand 3A **`IM A/B-GATE (LAUFEND)`**
- **1. Neues portables Multi-Hardware Tooling (`./tools/orion-opt-lab/`):**
  - Komplett außerhalb von `llama.cpp` angesiedelt (`0` GPU-/Benchmark-Konflikt mit laufendem `f882ce0f`).
  - **`orion_opt_lab/wsp_inspect.py`:** Weight-Space-READ GGUF v2/v3 Forensik-Analyzer (Shannon-/zlib-/F16-/BF16-/Q4_0/Q8_0/Q4_K Entropie-Bounds, Outlier-Ratio/>6-Sigma/Kurtosis, SVD Effective Rank `r95`, MoE-Router-Norm-CV & Cosine-Similarity, automatische Architektur-Pitfall-Flags `DKQ=512`, `FINAL_ONLY_SOFTCAP`, `MOE_SPECULATIVE_FANOUT`, `REL_BIAS_LOGICAL_POS`, `HYBRID_SSM_ROLLBACK`).
  - **`orion_opt_lab/roofline_probe.py`:** Portabler Multi-Hardware Roofline-Profiler & `B=1`-Ceiling-Rechner für `orion-p52` (`sm_61`), `rtx-3090` (`sm_86`), `strix-halo-128g` (`gfx1151` UMA) und `yoga7-6800u` (`gfx1035`) mit sicherem `--detect-only` Modus.
  - **`orion_opt_lab/ledger.py` + `ledger/orion_runs.chained.jsonl`:** SHA-256 Hash-Chained Anti-Cheat Experiment-Ledger (`WeightBench` + `LoopedWSP`/`orion_cuda_lab` Prinzip), befüllt und verifiziert mit allen **`23` Einträgen** (`U1..V8` + `Cand 1 REVERTED` + `Cand 2 KEPT`, `ok: true`, `head_hash: 2cdecc3695...`).
  - **Verifikation:** Unit-Tests **`4/4 PASS`** (`0,05 s`, synthetische GGUFs), `0` Em-/En-Dashes im gesamten Repo.
- **2. Wave 2 W-Phase Queue fest eingeplant (`QUEUED_WAITING_FOR_LOCK`):**
  - **Manifest:** `./tools/orion-opt-lab/waves/wave2_w_phase.json`.
  - **Sequenz nach Abschluss von `f882ce0f` (Kandidaten `3..10`):** `W1` (`need_n_rs_seq()` + `ReplaySSM`) -> `W3` (`Gemma-4 DKQ=512 fattn-vec`) -> `W4` (`S3-FIFO/W-TinyLFU` MoE-Cache Admission) -> `W7` (`LoopSpec` 3-Loop Self-Speculation auf `Inkling-2`) -> `W8` (`PipeSpec/Saguaro` Async GPU-Draft/CPU-Verify).
- **3. Laufender Zwischenstand Kandidat 3A (`f882ce0f` / `worker_cand3a`):**
  - Kernel **`dflash2_conv_f32`** gebaut und lokal geprüft: **`18/32` Register**, **`0 B` Spill**, **`100 %` Occupancy**, **`100 % BIT-EXACT`**, spart **`7.104` CUDA-Launches/Run**.
  - **Aktuelle Phase:** Gewärmtes 3-Pair A/B-Gate auf `qwen36-35b-dflash` läuft (Abschluss siehe Eintrag `2026-11-25-08`).

### Eintrag 2026-11-25-08 | Kernel-Team (`f882ce0f`) | Cand 3A (`DFlash2-Conv-Fusion`) `REVERTED` + Wechsel auf Sub-Slice 3B
- **Zeitstempel:** `2026-11-25 15:24`
- **Team / Agent:** Kernel-Team (`f882ce0f` / `worker_cand3a`)
- **Status:** Cand 3A **`REVERTED` (neutral im Steady-State)** | Sub-Slice 3B **`GESTARTET`**
- **Scope:** `DFlash2-Conv-Fusion` (`216 -> 24` CUDA-Ops in `ssm-conv.cuh`, `ssm-conv.cu`, `ggml-cuda.cu`).
- **Verifizierte Messwerte (stabilisiertes 3-Pair A/B auf `qwen36-35b-dflash`, `64`-Tok Warmup + `192`-Tok Suite):**
  - **PTX & Parität (makellos):** `18/32` Register, `0 B` Spill, `100 %` Occupancy, **`100 % BIT-EXACT`**, **`7.104` Launches/Run eingespart**; `Inkling-2-Mini` No-Op **`+0,25 %` (`100 % BIT-EXACT`)**.
  - **Steady-State A/B:** `en_tech` **`-0,19 %` (`1/3`)**, `de_uml` **`-0,18 %` (`1/3`)**, `code_cpp` **`+0,49 %` (`3/3`)**, `0 MiB` VRAM-Delta -> netto neutral im thermischen Rauschen.
- **Root-Cause & Konsequenz:** Der Multi-Shape CUDA-Graph aus **Slice `V1`** versteckt den Launch-Overhead der `216` kleinen Conv-Ops im Steady-State bereits weitgehend. Alle Edits in `ssm-conv.cuh`, `ssm-conv.cu` und `ggml-cuda.cu` wurden sauber zurückgerollt und in Kapitel 2.3 (Disproven/Reverted-Ledger) dokumentiert.
- **Nächster Schritt:** Team wechselt auf **Sub-Slice 3B** (`spec-draft-n-max`-Sweep & Adaptive Draft-Length / N-Gram-Cascade).

### Eintrag 2026-11-25-09 | Unsicherheits- & Rauschboden-Modul (`stats_gate.py`) + Stand Cand 3C-1 (`f882ce0f`)
- **Zeitstempel:** `2026-11-25 15:40`
- **Team / Bereich:** Orion Tooling (`orion-opt-lab`) & Kernel-Team (`f882ce0f` / `worker_cand3c1`)
- **Status:** `stats_gate.py` **`VERIFIZIERT (5/5 PASS)`** | Cand 3C-1 **`IM 4-MODELL-DIAGNOSE-A/B (LAUFEND)`**
- **1. Neues Unsicherheits- & Rauschboden-Modul (`./tools/orion-opt-lab/orion_opt_lab/stats_gate.py`):**
  - **CLI & Tests:** `python3 -m orion_opt_lab stats ab` und `python3 -m orion_opt_lab stats aa`; **`5/5` Unit-Tests PASS** in `0,07 s`, `0` Em-/En-Dashes.
  - **Statistische Metriken (`stats ab`):** Exakte zweiseitige **Student-t 95-%-Konfidenzintervalle** (`df = N - 1`, z. B. `t = 4,303` bei `N = 3` vs. `t = 2,776` bei `N = 5`), deterministisches Bootstrap-95-%-CI, exakter gepaarter Sign-Flip-Randomisierungs-p-Wert, **Minimal Detectable Effect (`MDE_95%`)**, benötigte Paarzahl `N_needed` für `0,5 %` / `1,0 %` Effekte sowie **Thermischer-Drift-Detektor** (`DRIFT_CONTAMINATED`, sobald die lineare Drift das Signal übersteigt).
  - **A/A-Null-Kalibrierung (`stats aa`):** Misst den realen Hardware-/`45 W`-PL1-Rauschboden (`CV %`, `IQR %`, `sigma_AA`, `MDE_95%`-Tabelle für `N = 3, 5, 7, 10` Paare) vor Optimierungswellen; bereits im Wave-2-Manifest (`waves/wave2_w_phase.json`) fest verankert.
- **2. Laufender Stand Kernel-Team (`f882ce0f`, Kandidat 3C-1 Adaptive Draft-Length):**
  - `worker_cand3c1` hat **`orion_top1_prob`** + **`orion_spec_adapt_ctrl`** mit Hysterese für **`dspark`**, **`dflash2`** und **`mtp`** in `common/speculative.cpp` implementiert und erfolgreich gebaut.
  - **Aktuelle Phase:** 4-Modell-Diagnose-A/B (`ORION_SPEC_ADAPT=1` vs. `0`) läuft (Nachjustierung siehe Eintrag `2026-11-25-10`).

### Eintrag 2026-11-25-10 | `orion-opt-lab` Ausbau (`7/7 PASS`), Strix-Halo-Fallen & Cand 3C-1 Nachjustierung
- **Zeitstempel:** `2026-11-25 15:49`
- **Team / Bereich:** Orion Tooling (`orion-opt-lab`), Multi-Hardware-Recherche & Kernel-Team (`f882ce0f` / `worker_cand3c1`)
- **Status:** `orion-opt-lab` **`VERIFIZIERT (7/7 PASS in 0,265 s)`** | Cand 3C-1 **`ERNEUTER 4-MODELL-DIAGNOSETEST LAUFEND`**
- **1. Drei neue verifizierte Bausteine in `./tools/orion-opt-lab/` (`0` Em-/En-Dashes im gesamten Repo):**
  - **`stats_gate.py` erweitert:** `sample_telemetry()` (CPU-Freq/Temp, optional RAPL, GPU SM/Mem-Takt/Temp/VRAM), `clock_normalize()` (unterdrückt 45-W-PL1-/Boost-Taktjitter) und `NVIDIA/nvbench`-inspiriertes `adaptive_stop_decision()` (`STOP_WIN`, `STOP_REGRESSION`, `STOP_DRIFT_REWARM`, `CONTINUE_NEXT_PAIR`).
    - **Live-Telemetrie-Beleg auf Orion während `worker_cand3c1`:** Quadro P1000 stabil bei **`1.518 MHz / 65 C`**, während der i7-8850H bei **`99 C` unter `45 W` PL1** zwischen **`2.364` und `3.674 MHz`** schwankt (**`avg 3.177 MHz`**) -> erklärt die Notwendigkeit von Takt-Normalisierung und A/A-Rauschboden-Kalibrierung!
  - **`perf_gate.py` (CPU-Gegenstück zu `ptx_gate.py`):** Nutzt `perf stat -x ,` (falls installiert), sonst privilegienfreies `rusage` + Takt-/Temp-Sampling; automatische Root-Cause-Diagnose für `LOW_IPC_MEM_BOUND`, `HIGH_CACHE_MISS_OR_FALSE_SHARING`, `HIGH_BRANCH_MISS`, `PL1_CPU_THERMAL_THROTTLING` und `OS_CONTENTION_CTX_SW`.
  - **`doe_tuner.py` (2-stufiges Design of Experiments nach `bigattichouse/llama-optimize`):** Morris Elementary Effects Screening (`mu*`/`mu`/`sigma`) + Taguchi Orthogonal Arrays (`L4/L8/L9/L16`, z. B. `L9` = `9` statt `81` Grid-Läufe = **`9x` weniger Benchmarks**); fertige Presets für `orion-moe-spec`, `rtx3090-gpu` und `strix-halo-uma`.
- **2. Verifizierte Referenz-Repos & Strix-Halo-Fallen dokumentiert:**
  - **Strix Halo (`gfx1151`, Kapitel 5.3 aktualisiert):** `--no-mmap` Pflicht; `-DGGML_HIP_ROCWMMA_FATTN=ON` Long-Context-Prefill-Falle immer gegen ROCm ohne `ROCWMMA_FATTN` und Vulkan RADV (`VK_KHR_cooperative_matrix`) gegentesten; Community-Repos `kyuz0/amd-strix-halo-toolboxes` und `halo-box/strix-llama.cpp`.
  - **Benchmark-/Profiling-Referenzen (Kapitel 1.2):** `NVIDIA/nvbench`, `golang/perf` (`benchstat`), `RightNow-AI/autokernel`, `RRZE-HPC/likwid`, `ROCm/rocprofiler-compute`, `SakanaAI/ShinkaEvolve`, `flashinfer-ai/flashinfer-bench`, `ScalingIntelligence/KernelBench`.
- **3. Zwischenstand Kernel-Team (`f882ce0f` / `worker_cand3c1`):**
  - EMA/Hysterese in `common/speculative.cpp` nachjustiert (**`0,75/0,25`**, `hyst_min_rounds=5`, `low_streak>=4`, `enter_rate=0,40`); erneuter 4-Modell-Diagnosetest läuft (Abschluss siehe Eintrag `2026-11-25-11`).
  - **Neue Gate-Pflichtrichtlinie:** Alle A/B-Gates nutzen ab sofort verpflichtend `python3 -m orion_opt_lab stats ab`.

### Eintrag 2026-11-25-11 | Kernel-Team (`f882ce0f`) | Cand 3C-1 Worker abgeschlossen + Start Cand 3C-2 & 3B (Iteration 6/32)
- **Zeitstempel:** `2026-11-25 16:40`
- **Team / Agent:** Kernel-Team (`f882ce0f`: `worker_cand3c1` abgeschlossen, `worker_cand3c2_3b` aktiv)
- **Status:** Cand 3C-1 **`WORKER ABGESCHLOSSEN (WARTET AUF GEMEINSAMES CAND-3 REVIEW & AUDIT)`** | Cand 3C-2 & 3B **`GESTARTET (Iteration 6/32)`**
- **1. Kandidat 3C-1 (`Adaptive Draft-Length Controller` in `common/speculative.cpp`) verifizierte Worker-Messergebnisse:**
  - **`qwen36-35b-dflash`:** `de_uml` **`+14,90 %`** (`16,18 -> 18,59 t/s`, `3/3`), `code_cpp` **`+0,91 %`** (`exact=True`), `en_tech` **`-0,03 %`** (`exact=True`), Peak VRAM **`3.864 MiB`**, **`0 kB` Swap**.
  - **`lfm3-dflash`:** `en_tech` **`+6,37 %`** (`3/3`), `de_uml` **`+64,36 %`** (`3/3`), `code_cpp` **`+19,76 %`** (`3/3`), Peak VRAM **`2.876 MiB`**, **`0 kB` Swap**.
  - **Null-Regressions- & Korrektheits-Gate:** `gemma4-26b-mtp` & `lfm24b-dflash` überall `exact=True` ohne Regression; `Inkling-2-Mini` & `inkling2-iq4xs-dflash` **`100 % BIT-EXACT`**; `test-backend-ops` **`11.158/11.158`** CUDA0+CPU PASS; GPU Idle **`132 MiB`**.
- **2. Kandidat 3C-2 (`ngram-suffix` Kaskade) & 3B (`spec-draft-n-max` Re-Sweep) gestartet (`Iteration 6/32`, `worker_cand3c2_3b`):**
  - Läuft erstmals vollständig unter der neuen **`orion_opt_lab stats ab`** 95-%-CI-Pflichtrichtlinie; nach Abschluss erfolgt das gemeinsame Kandidat-3 Review & Forensic Audit (Live-Fortschritt siehe Eintrag `2026-11-25-12`).

### Eintrag 2026-11-25-12 | Anwendungs-adaptives Spekulieren (`domain_bench.py`), Slice `W14`, Handoff Cand 10 & Stand Cand 3C-2
- **Zeitstempel:** `2026-11-25 16:50`
- **Team / Bereich:** Orion Tooling (`orion-opt-lab`) & Kernel-Team (`f882ce0f` / `worker_cand3c2_3b`)
- **Status:** `domain_bench.py` **`VERIFIZIERT (8/8 PASS in 0,318 s)`** | Handoff Cand 10 **`UEBERGEBEN`** | Cand 3C-2 **`DIAGNOSE LAUFEND`**
- **1. Anwendungs-adaptives Spekulieren & On-Policy Self-Distillation (`./tools/orion-opt-lab/orion_opt_lab/domain_bench.py`):**
  - **CLI & Verifikation:** `python3 -m orion_opt_lab domain list|export|classify|distill`; **`8/8` Unit-Tests PASS in `0,318 s`**, `0` Em-/En-Dashes.
  - **Funktionsumfang:** 4 feste Anwendungs-Suiten (`code_edit`, `german_prose`, `json_agent`, `long_rag`), deterministischer Request-Klassifikator und On-Policy Self-Distillation Collector (erzeugt ChatML-JSONL direkt aus der exakten Zielverteilung `p_target` eines OpenAI-Endpunkts für `~10 MiB` Domain-Drafter-LoRAs auf RTX 3090 / Strix Halo bei **`0 %` Basismodell-Änderung**).
  - **Wave-2-Manifest erweitert (`waves/wave2_w_phase.json`):** Ergänzt um **`--moe-cache-profile`** Domänen-Heatmap-Preload in `W4` sowie neuen Slice **`W14`** (`--lora-draft` Hot-Swap Domain Drafter LoRA auf `ctx_dft`, siehe Kapitel 7.2).
- **2. Direkter Handoff an laufendes Kernel-Team (`f882ce0f`, Kandidat 10):**
  - Priorisierte Limit-Brecher-Sequenz unmittelbar nach Abschluss von Kandidat `3..9` übergeben: **`W1`** (`need_n_rs_seq()` + `ReplaySSM`) -> **`W3`** (`Gemma-4 DKQ=512`) -> **`W4`** (`S3-FIFO` + Heatmap) -> **`W7`** (`LoopSpec` auf `Inkling-2`) -> **`W8`** (`PipeSpec` Async GPU-Draft/CPU-Verify) -> **`W14`** (`--lora-draft`).
- **3. Live-Stand Kandidat 3C-2 (`f882ce0f` / `worker_cand3c2_3b`):**
  - **`COMMON_SPECULATIVE_TYPE_NGRAM_SUFFIX`** in `common/common.h` + `common/speculative.cpp` gebaut (`test-arg-parser` PASS); Diagnose auf `qwen36-35b-dflash` (`k_min=4`) läuft, gefolgt vom `n_max`-Sweep (3B) unter `orion_opt_lab stats ab` (Zwischenstand siehe Eintrag `2026-11-25-13`).

### Eintrag 2026-11-25-13 | Prozess-Beschleuniger & Skill-Upgrades, Zwischenstand `Cand 3C-2` (`stats ab`) & Roadmap-Infografik
- **Zeitstempel:** `2026-11-25 18:22`
- **Team / Bereich:** Orion Tooling & Governance (`orion-opt-lab` + Globale Skills) & Kernel-Team (`f882ce0f` / `worker_cand3c2_3b`)
- **Status:** Skill-Upgrades **`ABGESCHLOSSEN (8/8 PASS)`** | Cand 3C-2 **`GEFILTERT (3 STAT_WIN / 3 AUSGESCHLOSSEN)`** | Sub-Slice 3B **`LAUFEND`**
- **1. Prozess-Beschleuniger & Skill-Upgrades (`8/8 PASS` in `orion-opt-lab`, `0` Em-/En-Dashes):**
  - **`stats_gate.py` erweitert:** `wait_for_cooldown()` (`orion_opt_lab stats wait-cool --max-temp 80 --max-wait 30`, verhindert `DRIFT_CONTAMINATED` durch `99..100 C` Build-Restwärme) und `binary_sha256()` (`orion_opt_lab stats bin-hash <binary>`, verhindert doppelte 11K-Testläufe derselben Binary).
  - **Globale Skills & Agent-Policy aktualisiert:** `orion-ab-gate/SKILL.md`, `orion-kernel-evolve/SKILL.md` und `inference/antigravity-agent.md` auf den neuen Standard gehoben (`stats ab/aa`, `wait-cool`, `bin-hash`, `< 5 s` Fast-Path, Pflicht-`de_uml`, autoregressiver KLD `-ub 16`, Pipelined Read-Only Pre-Exploration, `claude-opus-5-5` + `gemini-4-hydrogen` Rollenzuordnung) und live an `f882ce0f` übergeben.
- **2. Zwischenstand `Cand 3C-2` (`ngram-suffix`, `k_min=8`, final gefiltert per `orion_opt_lab stats ab`):**
  - **Behalten für 3 `STAT_WIN`-Presets (`exact=True`):**
    - `qwen36-35b-dflash`: **`+17,63 %`** (`code_refactor`)
    - `qwen36-35b-128k-dflash`: **`+11,57 %`**
    - `gemma4-26b-mtp`: **`+10,39 %`**
  - **Sauber ausgeschlossen durch Statistik-/Drift-Gate:**
    - `lfm3-dflash`: `N=5: -2,15 %` (`STAT_REGRESSION` auf `code_cpp`)
    - `lfm24b-dflash`: `-6,46 %` (`0/3`)
    - `qwen36-35b-128k`: `0/3` im Drift-Recheck
  - **Nächster Schritt:** Sub-Slice **`3B`** (`spec-draft-n-max`-Re-Sweep) läuft; danach gemeinsames Review & Audit für Kandidat 3 sowie A/A-Null-Kalibrierung vor Kandidat 4 (Abschluss siehe Eintrag `2026-11-25-14`).
- **3. Visualisierung gerendert:** Hochauflösende Roadmap-Infografik (**`orion-optimization-journey.png` / `.svg`**) mit Schritt-für-Schritt-Meilenstein-Tracks aller 6 Modelle gegen die physikalischen `B=1`-Busgrenzen erstellt.

### Eintrag 2026-11-25-14 | Kernel-Team (`f882ce0f`) | Kandidat 3 (`3C-1` + `3C-2` + `3B` KEPT, `3A` REVERTED) `FINAL AUDITED CLEAN` + Start Cand 4 & Pre-Exploration Cand 5
- **Zeitstempel:** `2026-11-25 19:48`
- **Team / Agent:** Kernel-Team (`f882ce0f`), Unabhängiger Reviewer (`reviewer_cand3_1` = **`APPROVE`**), Forensik-Auditor (`auditor_cand3_1` = **`CLEAN`**), `worker_cand4_1` & `explorer_cand5_1`
- **Status:** Kandidat 3 **`FINAL AUDITED CLEAN (KEPT: 3C-1, 3C-2, 3B | REVERTED: 3A)`** | Cand 4 & Cand 5 Pre-Exploration **`GESTARTET`**
- **1. Einmalige Voll-Test-Suite auf SHA-256-verifizierter Binary (`orion_opt_lab stats bin-hash`):**
  - `test-backend-ops`: **`11.158/11.158` CPU PASS**, **`10.113/10.113` CUDA0 PASS**
  - `test-quantize-fns` **PASS**, `test-llama-mmap` **`6/6` PASS**
  - **Systeminvarianten grün:** GPU Idle **`152 MiB`**, `worker_vmswap = 0 kB`, Port `11434` geschlossen, `0` Em-/En-Dashes.
- **2. Unabhängig verifizierte Review-Ergebnisse (`orion_opt_lab stats ab`, 95-%-t-CI, `wait-cool`):**
  - **`3A` (`DFlash2-Conv-Fusion`):** **`REVERTED`** (`CLEAN` im Source verifiziert). Neutral im Steady-State, da der Slice-`V1` Multi-Shape CUDA-Graph den Launch-Overhead bereits versteckt.
  - **`3C-1` (Adaptive Draft-Length Controller):** **`KEPT`** (`100 % BIT-EXACT` bei `Inkling-2-Mini` Stage A: `ON = 89,87` vs. `OFF = 89,71 ms/ev`):
    - `lfm3-dflash`: `de_uml` **`+61,17 % STAT_WIN`**, `en_tech` **`+6,32 % STAT_WIN EXACT`**, `code_cpp` **`+4,10 % STAT_WIN`** (`2.883 MiB` VRAM, `0 kB` Swap).
    - `qwen36-35b-dflash`: `de_uml` **`+20,77 % STAT_WIN EXACT`**, `en_tech` **`+2,83 % STAT_WIN EXACT`** (`3.867 MiB` VRAM, `0 kB` Swap).
    - **Forensik-Erkenntnis:** Initiales `diff@183` auf `qwen36-35b-dflash` nach `de_uml` wurde als GPU-MMQ- vs. CPU-AVX2-Tie-Break durch unterschiedliche 510-MiB-MoE-Cache-Belegung identifiziert; Gegentest mit `--moe-cache-mib 0` bestätigte `100 %` exakte Parität und sauberer Re-Run (`en_tech` vor `de_uml`) war vollständig `EXACT`.
  - **`3C-2` (`ngram-suffix` Hybrid-Speculation, `k_min=8`):** **`KEPT`** (gezielt auf 3 statistisch verifizierte Presets, `0 %` Verlust bei `0` Suffix-Hits):
    - `qwen36-35b-dflash`: `code_refactor` **`+12,58 % STAT_WIN EXACT`** (`3.871 MiB` VRAM, `0 kB` Swap; `de_uml` & `en_tech` `100 %` Parität).
    - `qwen36-35b-128k-dflash`: `code_refactor` **`+9,61 % STAT_WIN EXACT`** (`3.755 MiB` VRAM, `0 kB` Swap).
    - `gemma4-26b-mtp`: `code_refactor` **`+5,63 % STAT_WIN EXACT`** (`3.855 MiB` VRAM, `0 kB` Swap; `de_uml` `100 %` Parität).
    - **Sauber ausgeschlossen durch `stats ab` + Drift-Erkennung:** `lfm3-dflash` (`N=5: -2,15 % STAT_REGRESSION`), `lfm24b-dflash` (`-6,46 %`), `qwen36-35b-128k` (`0/3` nach `DRIFT_CONTAMINATED`-Recheck).
  - **`3B` (`spec-draft-n-max` Re-Sweep):** Bestehende Werte verifiziert optimal (`gemma4-26b-mtp = 2`, `lfm24b-dflash = 3`, `lfm3-dflash = 5`; alle höheren Werte waren `STAT_REGRESSION`).
- **3. Nächste aktive Schritte im Hintergrund (`f882ce0f`):**
  - **`worker_cand4_1`:** Aktiviert Build-Turbo (**`ccache 4.14.3`** + **`mold 3.0.0`**), führt einmalig die **`stats aa`** Null-Kalibrierung (`6..8` Läufe) durch und implementiert **Kandidat 4** (Zero-Spill `2-Row x 4-Token` AVX2 `Q4_K`/`Q6_K`-GEMM in `quants.c`).
  - **`explorer_cand5_1` (parallel, strikt read-only, `0 %` GPU-/Build-Last):** Entwirft **Kandidat 5** (Slice `V7` Pascal `sm_61` MMQ-Tuning).

### Eintrag 2026-11-25-15 | Kernel-Team (`f882ce0f`) | Kandidat 4 (`2x4` AVX2 `Q4_K`/`Q6_K` GEMM + `SITU`/Fusion-B Fixes + Build-Turbo + A/A-Kalibrierung) `FINAL AUDITED CLEAN`
- **Zeitstempel:** `2026-11-25 23:54`
- **Team / Agent:** Kernel-Team (`f882ce0f`), Unabhängiges Voll-Audit (`auditor_cand4_remed_2` = **`CLEAN`**), Succession an `orchestrator_1_gen2`
- **Status:** Kandidat 4 **`FINAL AUDITED CLEAN (KEPT)`** | Succession an `orchestrator_1_gen2` (**Kandidat 5..10**) **`AKTIV`**
- **Kill-Switch:** `ORION_DISABLE_CAND4_Q4K_Q6K_GEMM=1` (`0` YMM-Register-Spills per `objdump` verifiziert)
- **1. Ungefilterte Voll-Test-Suite (`45.831/45.831` PASS, alle `16` `build/bin` SHA-256-Hashes identisch verifiziert):**
  - `test-backend-ops CPU`: **`24.948/24.948` PASS** (inkl. behobenem vorbestehendem `SITU` `F16`/`BF16` & `Fusion B` `MOE_REDUCE 6/6` via `ggml_can_fuse_subgraph_ext` mit `idxs[40]` in `ggml-cpu.c:3951`!).
  - `test-backend-ops CUDA0`: **`20.883/20.883` PASS**.
  - `MUL_MAT_ID OFF`: **`1.270/1.270` PASS**, `test-quantize-fns` **PASS**, `test-llama-mmap` **`6/6` PASS**.
- **2. Unabhängig verifizierte Leistungs- & Paritäts-Messwerte:**
  - Gekühlte **`Suite A1`** (`Qwen3.6-35B` CPU-Prefill `pp128`): **`STAT_WIN`** über alle 3 unabhängigen Instanzen (Worker `N=5`: **`+12,26 %`**, Reviewer `N=3`: **`+8,58 %`**, Auditor `N=3`: **`+4,96 % +/- 3,94 %`**).
  - **`qwen36-35b-dflash` (`en_tech`) & `Inkling-2-Mini`:** **`100 % BIT-EXACT`**, Peak VRAM **`3.856 MiB` total** (**`3.691 MiB` App-VRAM**), `VmSwap = 0 kB`, GPU Idle sauber, Port `11434` geschlossen.
- **3. Dauerhafte Infrastruktur-Meilensteine (ab Cand 4 dauerhaft aktiv):**
  - **Build-Turbo (`ccache 4.14.3` + `mold 3.0.0`):** Inkrementeller Rebuild + Relink von `quants.c` auf **`3,89 s`** beschleunigt (`515/515` cacheable calls).
  - **Empirische A/A-Null-Kalibrierung auf Orion:** `qwen36-35b-dflash tg`: **`CV = 0,525 %`**, `paired_diff_std = 0,648 %`; `Qwen3.6-35B pp128`: **`CV = 2,310 %`**, `paired_diff_std = 1,975 %`.
- **4. Nächster Schritt:** Planmäßige Succession-Übergabe an **`orchestrator_1_gen2`** für **Kandidat 5 (`V7` Pascal `sm_61` MMQ-Tuning)** bis **Kandidat 10 (`Wave 2: W1, W3, W4, W7, W8, W14`)** unter aktivem `/goal`-Über-Nacht-Durchlauf.

### Eintrag 2026-11-25-16 | `orion-opt-lab` Vollausbau (Evo/L2-Bench/Kits/Privacy-CI) & Phase-2 Strategie (`Harness^2`)
- **Zeitstempel:** `2026-11-25 23:54`
- **Team / Bereich:** Orion Tooling (`orion-opt-lab`) & Architektur-Roadmap (Phase 2)
- **Status:** `DOKUMENTIERT & VERIFIZIERT` (`0` GPU-/Build-Last)
- **1. Neue verifizierte `orion-opt-lab`-Module & Multi-Hardware-Kits (Kapitel 1.2 aktualisiert):**
  - `test-shard` & `gate` (geshardete Test- und Gate-Orchestrierung), `cuda-bench` / `orion_nvbench_lite.cuh` (2x-L2-Flush CUDA-Mikrobenchmark-Harness), `evolve` (MAP-Elites + 5-Stufen-Anti-Cheat), `export-patches` + GitHub Privacy-CI, Ready-to-Run Kits unter `configs/rtx-3090/` & `configs/strix-halo-128g/` sowie Build-Turbo `NVCC_PREPEND_FLAGS="--threads 0"`.
- **2. Phase-2 Agent-Harnessing (`google-research/harness2`, `arXiv:2610.14224`, Kapitel 7.5 ergänzt):**
  - Rekursive Optimierung der 8 Harness-Bausteine (`System Prompt`, `Guardrails`, `Memory`, `Tool Guidance`, `Subagents`, `Skills`, `Scripts`, `Plugins`) per `Propose -> Probe -> Compose` + Improvement-Library als Phase-2-Multiplikator für gefrorene lokale Modelle (`Qwen3.6-35B`, `Gemma-4-26B`, `LFM2.5-24B`, `Gemma-4-E2B`, OpenCode-/Codex-kompatibel, praktisch `0` Extra-Latenz zur Laufzeit), sauber abgegrenzt gegen das deterministische `llama.cpp`-Kernel-Tooling.

### Eintrag 2026-11-26-01 | `orchestrator_1_gen2` | Kandidat 5 (Slice `V7`: Pascal `sm_61` MMQ-Tuning) `FINAL AUDITED CLEAN` + Start Cand 6A
- **Zeitstempel:** `2026-11-26 02:23`
- **Team / Agent:** `orchestrator_1_gen2`, `worker_cand5_1`, `reviewer_cand5_1` (**`APPROVE`**), `auditor_cand5_1` (**`CLEAN`**, `12/12` Binary-SHA-256-Hashes identisch verifiziert)
- **Status:** Kandidat 5 (Slice `V7`) **`KEPT & FINAL AUDITED CLEAN`** | Kandidat 6A **`GESTARTET`**
- **Kill-Switch & Dateien:** `ORION_DISABLE_V7_MMQ=1` in `mmq-config-pascal-dp4a.cuh`, `mmq-vec-dot.cuh`, `mmq.cuh`, `mmq.cu`
- **1. Mechanismus & Vor-Selektion (`NVBench-Lite` + `MAP-Elites`):**
  - `% I`-Fallback-Auflösung für `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0` (schaltet u. a. `J=24/40/48` auf Gemma-4 `ff=2112`/`ff_exp=704` frei) sowie `Q4_K occ=3` (`J=8 fb=true/false`, `J=16 fb=false` mit `66..76` Regs und `0/0 B` Spill).
  - Vor E2E per `NVBench-Lite` (2x-L2-Cold-Flush) + `MAP-Elites`-Archiv (`v7_mmq_evolve.jsonl`, `10` Varianten -> `7` Eliten) gescreent; spillende bzw. neutrale Varianten (`Q4_K J=24/32 occ=3`, `Q4_0 occ=3`, `Q4_0/Q8_0 J=64 I=128`) sauber verworfen.
- **2. Unabhängig verifizierte E2E-Ergebnisse (`orion_opt_lab stats ab`, `0` Regressionen):**
  - **`gemma4-26b-mtp tg128`:** **`+1,33 %`** (Worker `3/3`) bzw. **`+2,31 % +/- 0,82 %`** (Reviewer `3/3`, `95 % t-CI [+1,49 %, +3,14 %]`, **`STAT_WIN`**).
  - **`qwen36-35b-dflash pp512`:** **`+1,70 %`** (Worker `7/7`, `p=0,016`) bzw. **`+1,41 % +/- 1,32 %`** (Reviewer `6/7`, `p=0,0469`, **`STAT_WIN`**).
  - **`gemma4-e2b`, `lfm3`, `lfm24b-dflash`:** neutral (`0 %` Regression).
- **3. Voll-Test-Suite & Invarianten (erstmals via `orion_opt_lab test-shard` in `~5 Min` statt `~15 Min`!):**
  - `CUDA0`: **`20.883/20.883` PASS**, `CPU (-j 6)`: **`24.948/24.948` PASS**, OFF-Mode CUDA0 **`3.832/3.832` PASS**, `test-quantize-fns`, `test-llama-mmap` **`6/6`**, `test-arg-parser` PASS.
  - **`100 % BIT-EXACT`** Parität, PID-VRAM **`<= 3.749 MiB`** (`+0 MiB` Delta), `VmSwap = 0 kB`, GPU Idle **`160 MiB`**, `0` Em-/En-Dashes.
- **4. Nächster Schritt:** `orchestrator_1_gen2` startet direkt **Kandidat 6A** (`set-rows.cu` warp-vektorisiertes `k_set_rows_quant` `Q8_0`), danach **`6B`** (`ROPE -> SET_ROWS`) als separaten Slice (Abschluss `6A` siehe Eintrag `2026-11-26-02`).

### Eintrag 2026-11-26-02 | `orchestrator_1_gen2` | Kandidat 6A (Slice `6A`: `set-rows.cu` warp-vektorisiertes `k_set_rows_quant_q8_0_warp`) `FINAL AUDITED CLEAN` + Start Cand 6B
- **Zeitstempel:** `2026-11-26 03:42`
- **Team / Agent:** `orchestrator_1_gen2`, Forensik-Auditor (`auditor_cand6a_1`, `0778b668` = **`CLEAN`**)
- **Status:** Kandidat 6A (Slice `6A`) **`KEPT & FINAL AUDITED CLEAN`** | Kandidat 6B **`GESTARTET`**
- **Kill-Switch & Dateien:** `ORION_DISABLE_CAND6_SET_ROWS_WARP=1` (Default: aktiv) in `ggml/src/ggml-cuda/set-rows.cuh` und `ggml/src/ggml-cuda/set-rows.cu`
- **1. Implementierung, PTX-Gate & L2-Cold Microbenchmark (`NVBench-Lite`):**
  - Hybrid-Kernel **`k_set_rows_quant_q8_0_warp<src_t, idx_t, sub_w>`** (`sub_w=32` für `ne_total <= 64` auf allen 4 Pascal-SMs, `sub_w=4` für `ne_total > 64`).
  - **`ptx_gate.py`:** `32` Kernels geprüft, **`24..28` Register**, **`0 B` Spill/Stack**, **`100,0 %` `sm_61`-Occupancy** auf den Warp-Kernels.
  - **`NVBench-Lite` L2-cold:** **`32/32` `memcmp`-bit-exact**, **`32/32` Wins**: **`+25 %` bis `+303,64 %`** (**`1,50x` bis `4,04x`**, bis **`47,20 GB/s`**).
- **2. Unabhängig verifizierte E2E `N=7` A/B-Ergebnisse (`orion_opt_lab stats ab`, `0` Regressionen):**
  - **`gemma4-26b-mtp`:** `pp` **`+0,55 %`** (Worker `7/7`) / **`+0,59 %`** (Reviewer `7/7`, `p=0,0156`), `tg128` **`+0,81 %`** (Worker) / **`+0,63 %`** (Reviewer).
  - **`lfm3`:** `pp` **`+0,44 %`** (Worker `7/7`) / **`+0,47 %`** (Reviewer `7/7`, `p=0,0156`), `tg128` **`+0,18 %`** (Worker `7/7`) / **`+0,17 %`** (Reviewer `7/7`, `p=0,0156`).
  - **`qwen36-35b-dflash`:** `tg128` **`+0,47 %`** (Worker `6/7`, `p=0,0312`) / **`+0,20 %`** (Reviewer `6/7`).
- **3. Voll-Audit & Integrität (`auditor_cand6a_1`, `0778b668`):**
  - **`12/12` Binary-SHA-256-Hashes identisch** (`libggml-cuda.so.1.0.0` `8cc6e382...`, `test-backend-ops` `fe0f947e...`).
  - **Ungefilterte Volltests via `orion_opt_lab test-shard`:** **CPU `24.948/24.948` PASS** (`235,6 s` mit `--workers 6`) & **CUDA0 `20.883/20.883` PASS** (`--workers 1`) + OFF-Mode (`ORION_DISABLE_CAND6_SET_ROWS_WARP=1`) `SET_ROWS` **`191/191` PASS** + `test-quantize-fns` PASS + `test-llama-mmap` (`489` Assertions, `0` Fehler) + `test-arg-parser` PASS.
  - **Runtime-Parität & Ressourcengrenzen:** **`9/9` `BIT-EXACT`** (OFF vs. ON auf `gemma4-26b-mtp`, `qwen36-35b-dflash`, `lfm3`); PID VRAM **`<= 3.733 MiB`** (`+0 MiB` Delta, `< 3.900 MiB` Limit), `VmSwap = 0 kB`, Port `11434` geschlossen, GPU Idle **`160 MiB`**, `0` Em-/En-Dashes.
- **4. Nächster Schritt:** **Kandidat 6B** (`ROPE (+ QK-Norm) -> VIEW -> SET_ROWS(Q8_0)`) gestartet (Abschluss siehe Eintrag `2026-11-26-03`).

### Eintrag 2026-11-26-03 | `orchestrator_1_gen2` | Kandidat 6B (`ROPE/RMS_NORM -> SET_ROWS`) `REVERTED` (`NEUTRAL_WITHIN_NOISE`, `Run #26`) + Start Cand 7
- **Zeitstempel:** `2026-11-26 04:32`
- **Team / Agent:** `orchestrator_1_gen2` (`Run #26`)
- **Status:** Kandidat 6B (`6B-1` + `6B-2`) **`REVERTED (NEUTRAL_WITHIN_NOISE)`** | **`6A` voll erhalten** | Kandidat 7 (`7A` + `7B`) **`GESTARTET`**
- **Scope:** `6B-1` (`ROPE -> VIEW -> SET_ROWS(Q8_0)`) + `6B-2` (`RMS_NORM -> MUL -> ROPE -> VIEW -> SET_ROWS(Q8_0)`) in `rope.cu`, `ggml-cuda.cu`, `test-backend-ops.cpp`.
- **1. Microbenchmark vs. E2E-Realität (`N=5..7` gepaartes A/B auf Basis von Cand `6A` + Slice-`V1` CUDA-Graphs):**
  - **L2-cold Microbench:** **`28/28` `BIT-EXACT`** (`+4,62 %` bis `+154,87 %`).
  - **E2E-A/B über alle 4 Modelle (`NEUTRAL_WITHIN_NOISE`):**
    - `lfm3`: **`< 0,2 %`** Restanteil.
    - `gemma4-26b-mtp`: `pp` **`-0,11 %`**, `tg` **`-0,72 %`**.
    - `lfm24b-dflash`: `pp` **`-2,44 %`** (`2/7`), `tg` **`+0,61 %`** (`4/7`, `p=0,188`).
    - `qwen36-35b-dflash` (Steady-State): `pp` **`+0,23 %`**, `tg` **`-0,02 %`**.
- **2. Sauberer Revert & Byte-Identitäts-Beweis:**
  - Ausschließlich 6B-Hunks (`rope.cu`, `ggml-cuda.cu`, `test-backend-ops.cpp`) zurückgerollt und alle `11` Targets neu gebaut.
  - **Alle `12/12` Binary-SHA-256-Hashes sind exakt byte-identisch zum auditierten Cand-6A-Stand** (`libggml-cuda.so.1.0.0`: `8cc6e3828a10a3a0811fb610b5a094ff297d919e798d9bd7f8676794700501dd`); **`1.857/1.857`** `SET_ROWS|ROPE|RMS_NORM` PASS; GPU Idle **`160 MiB`**.
- **3. Nächster Schritt:** `orchestrator_1_gen2` hat direkt **Kandidat 7** gestartet: **`7A`** (`LFM` ShortConv `6->1` Kernel-Fusion) + **`7B`** (`DSpark` `O(K^2)`-Concat & `32K`-Loop Cleanup) (Abschluss siehe Eintrag `2026-11-26-04`).

### Eintrag 2026-11-26-04 | `orchestrator_1_gen2` | Kandidat 7 (`7A` LFM ShortConv `6->1` + `7B` DSpark Cleanup) `FINAL AUDITED CLEAN` + Start Cand 8
- **Zeitstempel:** `2026-11-26 07:00`
- **Team / Agent:** `orchestrator_1_gen2` (`5e866b24`), Forensik-Auditor (`auditor_cand7_1`, `0a9e898d` = **`CLEAN`**)
- **Status:** Kandidat 7 (`7A` + `7B`) **`KEPT & FINAL AUDITED CLEAN`** | Kandidat 8 **`GESTARTET`**
- **Kill-Switches (Default: beide aktiv):**
  - **`7A`:** `ORION_DISABLE_C7_LFM_SHORTCONV=1` (`lfm-base.cpp`, `ssm-conv.cu`)
  - **`7B`:** `ORION_DISABLE_C7_DSPARK_CLEANUP=1` (`dspark.cpp`, `dflash.cpp`, `models.h`, `llama-model.h/cpp`)
- **1. Umsetzung, PTX-Gate & Microbenchmark:**
  - **`7A`:** `lfm-base.cpp` State-Store-Reorder + `ssm-conv.cu` `lfm_shortconv_single_f32`/`multi_f32` (**`21/21` PTX-Gate PASS**, `26..40` Register, `0/0` Spill, `75..100 %` Occupancy; L2-cold Microbench **`4,44x..9,54x`**, `memcmp==0`; **`0` unfused `SSM_CONV`** mit `ORION_CUDA_PROFILE=1`).
  - **`7B`:** `n_blocks==1` Transpose-Skip (`ggml_reshape_2d`), balanciertes `concat_list` + In-Place `ggml_add_inplace` auf `MUL_MAT` `base` sowie `32K`-Raum Markov-Loop auf `LFM3-DSpark` mit strikt sortiertem `d2t_i32` Weight-Tensor + einmaligem `128K`-Scatter.
- **2. Verifizierte E2E `orion_opt_lab stats ab` Gewinne (`100 % BIT-EXACT` inkl. `inkling2-iq4xs-dflash`):**
  - **`lfm3-dflash` (`7A+7B`, `N=7`):** **`STAT_WIN +1,96 %..+2,42 %`** (`7/7`, `p=0,0156`, **`-4 MiB` VRAM**, `0 kB` Swap); isoliert `7A` **`+1,33 %..+1,68 %`**, isoliert `7B` **`+0,72 %..+0,84 %`** (`7/7`).
  - **`lfm3` (`7A`, `N=3`):** **`+1,53 % tg` / `+1,70 % pp`** (`3/3`).
  - **`lfm24b` (`7A`, `N=7`):** **`+1,59 %..+1,97 % tg`**.
  - **`lfm24b-dflash`:** **`+1,43 % tg`** (`7A` `7/7`), **`+1,54 % en_tg`** (`7A+7B` Reviewer `5/5`, Worker `+2,91 % en_tg` / `+1,67 % pp`, **`-4 MiB` VRAM**).
  - **`inkling2-iq4xs-dflash`:** Greedy-Parity PASS (`3.682 MiB` VRAM, `0 kB` Swap).
- **3. Voll-Audit & Integrität (`auditor_cand7_1`, `0a9e898d`):**
  - **`13/13` Binary-/Lib-SHA-256-Hashes identisch** (`libggml-cuda.so.1.0.0` `3d8bb275...`, `libllama.so.1.0.0` `66b9d876...`).
  - **Ungefiltertes `test-shard` Voll-Audit:** **CPU `24.948/24.948` PASS** (`227,0 s`) & **CUDA0 `20.883/20.883` PASS** + OFF `SSM_CONV|CONCAT` **`416/416` PASS** + `test-quantize-fns`, `test-llama-mmap` (`6/6`, `489` Assertions), `test-arg-parser` alle PASS.
  - **Parität & Ressourcen:** **`9/9` `BIT-EXACT`** Parity; `VRAM <= 3.711 MiB` (**`-4 MiB` Delta**), `VmSwap = 0 kB`, Port `11434` geschlossen, GPU Idle **`160 MiB`**, `0` Em-/En-Dashes.
- **4. Nächster Schritt:** `orchestrator_1_gen2` (`5e866b24`) hat direkt **Kandidat 8** gestartet: **`gemma-4-E2B-it-assistant` `77M` MTP-Drafter** in `Q8_0` mit explizitem `spec-type = draft-mtp` und `f16/f16` Draft-KV (Abschluss siehe Eintrag `2026-11-26-05`, final `Q4_0` als schneller verifiziert!).

### Eintrag 2026-11-26-05 | `orchestrator_1_gen2` | Kandidat 8 (`gemma4-e2b-mtp` `77M Q4_0` MTP + `ngram-suffix,draft-mtp`) `FINAL AUDITED CLEAN` + Start Cand 9
- **Zeitstempel:** `2026-11-26 08:03`
- **Team / Agent:** `orchestrator_1_gen2` (`5e866b24`), Forensik-Auditor (`auditor_cand8_1`, `744290f9` = **`CLEAN`** per 2x-Turbo-Gate Diff-Audit-Matrix)
- **Status:** Kandidat 8 (`gemma4-e2b-mtp`) **`KEPT & FINAL AUDITED CLEAN`** | Kandidat 9 **`GESTARTET`**
- **1. Modell & Konfiguration (`Q4_0` schlägt `Q8_0`):**
  - Drafter: **`mtp-gemma-4-E2B-it-Q4_0.gguf`** (`56,49 MiB`, `ggml-org/gemma-4-E2B-it-GGUF`, `SHA-256 718d3a44...`).
  - Parameter: `spec-type = ngram-suffix,draft-mtp`, `spec-draft-n-max = 3`, `spec-draft-p-min = 0.50`, `cache-type-k/v-draft = f16` (**`0 MiB` Draft-KV** über Target-Layer `33/34`, `prune_shared = true`).
  - Verdrahtet in `sync-presets.py`, `models.ini` (`25` Presets, Solo & `-spec` intakt), `profiles/gemma4-e2b-mtp.conf`, `runs.jsonl` (`run_id 27`).
- **2. Verifizierte E2E-Speedups (`0 %` Qualitätsverlust):**
  - **7-Prompt `domain_bench` Schnitt:** **`41,85 -> 71,50 t/s` (`+70,8 %`)**!
  - **Gekühltes `orion_opt_lab stats ab` (`N=3`, `3/3 STAT_WIN` auf allen 4 Suiten):**
    - `en_tech`: `41,87 -> 48,58 t/s` (**`+16,02 %`** Worker) / `41,15 -> 56,76 t/s` (**`+37,93 %`** Reviewer).
    - `de_uml`: `41,70 -> 49,88 t/s` (**`+19,61 %`** Worker) / `41,15 -> 51,89 t/s` (**`+26,10 %`** Reviewer).
    - `code` / `code_cpp_refactor`: `41,58 -> 62,88 t/s` (**`+51,24 %`**) bis **`69,17 t/s` (`+67,60 %`)**.
    - `pp512` / `pp1024`: `1.233..1.329 t/s` (`+0,12 %..+0,22 %`, keine Regression).
- **3. Integrität, KLD & Grenzen (`auditor_cand8_1`, `744290f9`):**
  - **`13/13` `llama.cpp`-Binary-/Lib-SHA-256 unverändert** (2x-Turbo Diff-Audit-Matrix für reine Config-/GGUF-Slices).
  - **`llama-perplexity --kl-divergence` (`ub=1` vs. `ub=4`):** **`Mean KLD = -0.000000`** (**`Same top p = 100.000 %`**).
  - **`logit_regression_gate.py --max-tokens 1024`:** **`4/4 PASS`**.
  - **Ressourcen & Hygiene:** Peak VRAM **`2.685..2.759 MiB`** (`< 3.900 MiB`), `VmSwap = 0 kB`, Port `11434` geschlossen, GPU Idle **`158 MiB`**, `0` Cand-8 Em-/En-Dashes.
  - **Betriebshinweis:** Host `:8081` läuft noch auf einem älteren `Nov23`-Daemon vor Cand 2; Preset-Router auf dem aktuellen `19f71e0c`-Binary voll verifiziert; Legacy-En-Dash in `sync-presets.py:1369` wird in Cand 9 bereinigt.
- **4. Nächster Schritt:** `orchestrator_1_gen2` (`5e866b24`) hat direkt **Kandidat 9** (Zero-VRAM Config-Fixes) gestartet (Abschluss siehe Eintrag `2026-11-26-06`).

### Eintrag 2026-11-26-06 | `orchestrator_1_gen2` | Kandidat 9 (Zero-VRAM Config-Fixes, SoT-Pipe `v2.4.0` & HTML) `FINAL AUDITED CLEAN` + Pre-Work-Pause vor Wave 2
- **Zeitstempel:** `2026-11-26 08:36 CET`
- **Team / Agent:** `orchestrator_1_gen2`, Forensik-Auditor (`auditor_cand9_1`, `cecf6c34` = **`CLEAN`** per 2x-Turbo-Gate Diff-Audit-Matrix, `run_id 28`)
- **Status:** Kandidat 9 **`KEPT & FINAL AUDITED CLEAN`** | Kampagne `Cand 1..9` **`KOMPLETT ABGESCHLOSSEN`** | **`PAUSIERT VOR WAVE 2 (08:36 CET)`**
- **1. Presets, CoT-Bugfix & neues SoT-Preset (`26` Presets synchronisiert):**
  - `sync-presets.py`, `models.ini` und alle `12` `profiles/inkling2-*.conf` deterministisch (`diff == 0`) auf **`26` Presets** synchronisiert.
  - **`reasoning-budget = 8` restlos entfernt (`0` Treffer):** `inkling2-q4km-128k-solo` generiert bei `reasoning_effort="high"` ungekürzte CoT-Ketten (`68..142` Wörter, `3.659..3.697 MiB` PID VRAM).
  - **Neues Preset `gemma4-e2b-sot`:** 3-Slot `32K` natives `f16/f16` KV bei nur **`1.661..1.784 MiB` VRAM**.
- **2. SoT-Pipe (`openwebui-sot-pipe.py v2.4.0`) & verifizierter `cache_prompt`-Speedup:**
  - `CACHE_PROMPT: bool = Field(default=True)` Valve, erweitertes `THINK_RE` (Gemma-4 & Inkling-2, **`8/8 PASS`**) und `Aufgabe:` im `system`-Prompt (`7/7` SoT-Presets gültig).
  - **Gekühlter `stats ab` Gewinn (`N=3 STAT_WIN` auf `gemma4-e2b-mtp`):** `cache_prompt` liefert **`+24,07 %..+34,46 %` Wall-Clock** und **`+75,54 %..+90,88 %` PromptEval**!
- **3. HTML & Dash-Hygiene:**
  - `orion-modell-uebersicht.html` auf **`26` Presets** (`Cand 2..9`, `gemma4-e2b-mtp`, `gemma4-e2b-sot`, `qwen36-35b-128k-dflash`) aktualisiert.
  - **`0` Em-/En-Dashes** über alle **`20` geprüften Dateien** (inkl. bereinigtem Legacy-En-Dash in `sync-presets.py`).
- **4. Integrität & sauberer Pausen-Checkpunkt vor Wave 2 (`08:36 CET`):**
  - **`13/13` `llama.cpp`-Binary-/Lib-SHA-256 identisch zu `Cand 7/8 CLEAN`**, `0` offene Experiment-Edits, `VmSwap = 0 kB`, Port `11434` geschlossen, GPU Idle **`158 MiB` (`0 %`, `52 C`)**.
  - **Nahtlose Fortsetzung nach Pause:** **Wave 2 (`W1 -> W3 -> W4 -> W7 [inkl. W7-A/B/C/D + #32846] -> W8 -> W14`)** (Start & Abschluss `W1` siehe Eintrag `2026-11-26-07`).

### Eintrag 2026-11-26-07 | Wave 2 Slice `W1` (`W1a` `need_n_rs_seq()` + `W1b` `ReplaySSM` 2-Bank Ring-Buffer GDN Recovery) `100 % AUDITED & KEPT (CLEAN)`
- **Zeitstempel:** `2026-11-26 17:36 CET`
- **Ledger-IDs:** SHA-256 Ledger **`#34`**, CUDA-Lab Ledger **`run_id: 29`**
- **Review & Audit:** Unabhängiges Code-Review (`bbe39bbb`) + Swarm `verifier` (**`100 % AUDITED & KEPT (CLEAN)`**)
- **Kill-Switches (Default: beide aktiv):**
  - **`W1a`:** `ORION_DISABLE_W1_NGRAM_RS_ROLLBACK=1` (`common/common.h`, `common/common.cpp`)
  - **`W1b`:** `ORION_DISABLE_W1_REPLAYSSM=1` (`src/llama-memory-recurrent.h/.cpp`, `src/llama-context.cpp`, `src/llama-graph.cpp`, `src/models/delta-net-base.cpp`, `ggml/src/ggml-cuda/gated_delta_net.cu`, `ggml/src/ggml-cpu/ops.cpp`, `ggml/src/ggml-vulkan/ggml-vulkan.cpp`)
- **1. Architektur & Review-Hardening:**
  - **`W1a`:** `need_n_rs_seq()` aktiviert GPU-Recurrent-Rollback für N-Gram-Speculative-Decode (gezielt deaktiviert unter `--no-kv-offload`, sodass `128K` DDR4-KV-Presets unberührt bleiben).
  - **`W1b`:** Ersetzt die `n_rs_seq`-geweiteten Kopien von `30x` GDN-`s_l`-Matrix-States (`+212..251 MiB` VRAM!) durch einen winzigen 2-Bank Ping-Pong Input-Ringbuffer (`ring_l`, `< 100 KiB`) + fusionierten CUDA/CPU GDN-Replay-Kernel (`d_tau` Replay + `same_state_buf` Cache-Fusion + `0` CUDA-Graph-Recapture).
  - **Gehärtete Invarianten (`bbe39bbb` + `verifier`):** exaktes `ring_h_k` pro Architektur (`QWEN35/MOE/QWEN4EXP/CLOVER_MOE` vs. `QWEN3NEXT`), zyklus-sichere Multi-Seq Bystander-`ring_l`-Relokation (`build_rs_ring_extra`), `seq_cp`/`seq_keep` `rs_idx`-Sync, CPU/CUDA Backend-Gating + Vulkan `supports_op`-Reject, nicht-mutierendes `state_get_size`/`state_seq_get_size` sowie CUDA/CPU `d_tau`/`K_ring`/`vec4`-Guards.
- **2. Verifizierte Unit- & Compiler-Gates:**
  - **`ptx_gate` (`gated_delta_net.cu`, `sm_61`):** **`26/26` PASS**, **`0 B` Spill**, **`0 B` Stack**.
  - **`test-backend-ops`:** `GATED_DELTA_NET_REPLAY` **`13/13` CUDA0 OK + `13/13` CPU OK**; `GATED_DELTA_NET,SSM_CONV` **`159/159` CUDA0 OK + `163/163` CPU OK**.
  - **`test-llama-context` (`Qwen3.6-35B`):** `replay_ssm_single` **OK**, `replay_ssm_multi` **OK** (ON vs. OFF `nmse <= 1e-6f` bei Ping-Pong, Full Reject, Partial Accept, `state_get_size`, `seq_cp`, `seq_keep` und Multi-Seq Bystander-Swap).
  - **`test-llama-mmap`:** **`6/6` PASS (`489` Assertions)**; **`test-arg-parser`:** **OK**.
- **3. Verifizierte E2E-Ergebnisse auf ThinkPad P52 (`VmSwap = 0 kB` überall):**
  - **`qwen36-35b-dflash`:** **`4/4 BIT_EXACT`**, **`-156 MiB` VRAM gespart** (`vram_app 3.701 -> 3.545 MiB`, `vram_tot 3.872 -> 3.716 MiB`), `tg 24,79 -> 24,93 t/s`, `pp 77,45 -> 79,55 t/s`.
  - **`qwen36-35b` (`iso_replay_35b`, `W1b`-Isolation bei `--moe-cache-mib 900`):** **`4/4 BIT_EXACT`**, **`-212 MiB` VRAM gespart** (`vram_app 3.637 -> 3.425 MiB`, `vram_tot 3.808 -> 3.596 MiB`), `tg 19,88 -> 20,52 t/s`, `pp 69,75 -> 78,52 t/s`.
  - **`qwen36-35b` (`W1` full ON vs. OFF):** `N=3` **`STAT_WIN +2,48 % +/- 1,55 %`** (Post-Rebuild **`19,26 -> 20,38 t/s`**, **`+5,8 %`**).
  - **`qwen36-35b-128k` (`--no-kv-offload`):** **`4/4 BIT_EXACT`**, `0 %` Regression (`14,45 -> 14,42 t/s`).
  - **LFM Zero-Regression-Suite (`lfm3`, `lfm24b`, `lfm24b-dflash`, `N=3`):** `0 %` Regression (`lfm3 -0,15 %`, `lfm24b +0,20 %` / `edit +2,29 %` `3/3`, `lfm24b-dflash -0,13 %`), `lfm3` & `lfm24b-dflash` **`4/4 BIT_EXACT`**.
- **4. Post-Hardening Binary-/Lib-SHA-256-Hashes:** `libllama.so 70d3126d4026...`, `libggml-cuda.so 7559932ba1cd...`, `libllama-common.so 6901e4d84134...`, `llama-server 19f71e0cf7d3...`.
- **5. Nächster Schritt in Wave 2:** **`W3`** (`Gemma-4 DKQ=512 fattn-vec` + `fattn-vec-rel.cuh` Unroll-Cap).

### Eintrag 2026-11-26-08 | Wave 2 Slice `W3` (`sm_61` natives `D=512` `flash_attn_ext_vec_d512` + `fattn-vec-rel.cuh` Unroll-Cap) `KEPT CLEAN` + `orion-von-neumann-framework.md` & Start `W4` / Colab Jobs `1..3`
- **Zeitstempel:** `2026-11-26 19:10 CET`
- **Ledger-IDs:** SHA-256 Ledger **`#35`**, CUDA-Lab Ledger **`run_id: 30`**
- **Status:** **`KEPT CLEAN`**
- **Kill-Switch (Default aktiv):** `ORION_DISABLE_W3_FATTN_VEC_D512=1`
- **Modifizierte Dateien:** `ggml/src/ggml-cuda/fattn-vec.cuh`, `ggml/src/ggml-cuda/fattn.cu`, `ggml/src/ggml-cuda/fattn-vec-rel.cuh`, `ggml/src/ggml-cuda/template-instances/fattn-vec-instance-{q8_0-q8_0,f16-f16}.cu`, `ggml/src/ggml-cuda/template-instances/generate_cu_files.py`, `tests/test-backend-ops.cpp`
- **1. Architektur & PTX-/Register-Audit (`sm_61`):**
  - Nativer Pascal-`sm_61` `D=512` FlashAttention-Vektorkernel `flash_attn_ext_vec_d512` mit Q-in-SMEM (`FP32 Q_smem + FP32 VKQ`) und warp-partitioniertem V sowie Unroll-Cap in `fattn-vec-rel.cuh`.
  - **`Q8_0/Q8_0`:** `ncols1=1, ncols2=8, 256T, 9.184 B SMEM, 50 % occ` -> **`64` Regs, `0 B` Spill, `0 B` Stack**.
  - **`F16/F16`:** `ncols1=1, ncols2=4, 128T, 10.416 B SMEM, 25 % occ` -> **`64` Regs, `0 B` Spill, `0 B` Stack**.
- **2. Standalone-Microbenchmark & Unit-Tests:**
  - **Quadro P1000 Microbenchmark (Gemma-4-26B `Q8_0`):** **`2,96x`** Speedup bei `4K` und **`3,00x`** Speedup bei `16K` (**`4.487 -> 1.496 us`**, `nmse=1.25e-7`, PASS).
  - **`test-backend-ops CUDA0 FLASH_ATTN_EXT`:** **`4.456/4.456` PASS ON** und **`4.456/4.456` PASS OFF** (deckt explizit `D=512` `Q8_0/Q8_0` & `F16/F16`, `kv=256..4096`, `nb=1..8`, `sinks=0,1`, `{0,2,1,3}` und `{0,1,2,3}` ab).
- **3. 3-Pair Alternating Interleaved A/B + Parity + FP32-Präzisionsaudit (`VmSwap = 0 kB` überall):**
  - **`gemma4-26b-mtp`:** **`long_4k_tg +6,01 % +/- 5,49 %`** (**`3/3 STAT_WIN`**, **`18,35 -> 19,64 t/s`**, **`BIT_EXACT`**), **`-16 MiB` VRAM gespart** (`3.743 -> 3.727 MiB` App, `3.879 -> 3.863 MiB` Total, `0 kB` Swap), `de_uml` **`BIT_EXACT`**.
  - **`gemma4-e2b-mtp`:** **`short_tg +0,92 % +/- 0,35 %`** (**`3/3 STAT_WIN`**), `long_4k_tg` **`+1,34 %`** (`3/3` Siege, **`BIT_EXACT`**), `2.514 / 2.650 MiB` VRAM, `0 kB` Swap.
  - **FP32-Präzisionsaudit gegen exakte `-fa off` FP32-Referenz (`gemma-4-E2B`, `-ub 1`, `-ctk f16`):** Upstream `fattn-tile` lag bei PPL-Delta `+0,1395` / `Max Delta-p = 10,45 %`; Orion `W3` (`FP32 Q_smem + FP32 VKQ`) erreicht PPL-Delta **`+0,0784`** (**`1,78x`** näher an FP32) / `Max Delta-p = 6,10 %` (**`1,71x`** kleinerer Maximalfehler).
  - **`inkling2-q4km-128k-solo` Regressionsprüfung:** **`3/3 BIT_EXACT`**, **`0 %` Regression**, `3.741 / 3.879 MiB` VRAM, `0 kB` Swap.
- **4. Verifizierte SHA-256-Hashes (`#35`):**
  - `libggml-cuda.so`: `32efc41a20fd72d5202f8b4824ac53df8e18fc9d799baa01ae0b4799ce0209b0`
  - `llama-server`: `19f71e0cf7d3a1834d31d4ee3bc5744f942daaa1fc0f698ac936ac36474a8a1b`
- **5. Parallele Meilensteine & Nächste Schritte:**
  - **`orion-von-neumann-framework.md`** (universelles Von-Neumann- & Unified-Memory-Optimierungs-Framework) ist vollständig abgeschlossen und verifiziert.
  - **Gestartet:** Wave 2 Slice **`W4`**-Implementierung (`S3-FIFO/W-TinyLFU` + `--moe-cache-profile` Domänen-Heatmap) sowie **Colab Jobs `1..3`** (Job 1: `W4` Traces/Heatmaps, Job 2: `W7` KLD/Probes, Job 3: `W14` On-Policy Distill & LoRA).

### Eintrag 2026-11-26-09 | Wave 2 `W4` `KEPT CLEAN` (`#36`) + `W7` `REJECTED` auf Colab L4 (`#37`) + Layer 0 `orion-opt-lab hw-probe`
- **Zeitstempel:** `2026-11-26 21:33 CET`
- **Ledger-IDs:** **`#36`** (`W4` `KEPT CLEAN`), **`#37`** (`W7` `REJECTED / EMPIRISCH FALSIFIZIERT AUF COLAB L4`)
- **1. Wave 2 Slice `W4` (`S3-FIFO/W-TinyLFU Admission Guard` + `--moe-cache-profile` JSON-v1 Domain-Heatmap Preload) -> `KEPT CLEAN` (`#36`):**
  - **Implementierung & Unit-Tests:** `src/llama-moe-cache-policy.h`, `src/llama-moe-cache.cpp`, `src/llama-moe-cache.h`, `common/arg.cpp`, `tests/test-moe-cache-w4.cpp` (**`6/6` C++ Unit-Tests PASS**, inkl. `has_cpu==false` Zero-Drop-Fix).
  - **Kill-Switch & Defaults:** `ORION_DISABLE_W4_MOE_ADMISSION_GUARD=1`; universelle Guard-Defaults aus Colab-L4-DoE: `admit_margin=1.0`, `ghost_margin=0.5`, `reset_mult=8`.
  - **Colab L4 Vorarbeit:** Reale `MCT1`-Traces + 27-Punkt-DoE + **20 JSON-v1 Domain-Heatmaps** (4 MoEs x 5 Domänen unter `./cache/moe_profiles/`) ergaben **`+3,83..+10,62 pp`** First-100 Hit-Rate-Gewinn.
  - **Störungsfreier 3-Pair-A/B-Gate lokal auf Workstation Orion P52 (Fan Level 7, `0` parallele Builds, `0 kB` Swap überall):**
    - **`qwen36-35b-dflash`:** `W4B_PROFILE` **`agg_tg +4,42 % +/- 3,83 %`** (**`3/3 STAT_WIN`**), **`cold_de +6,52 % +/- 3,60 %`** (**`3/3 STAT_WIN`**); `W4AB_TUNED` **`agg_tg +4,56 %`** (`3/3`), **`json_agent +9,19 % +/- 6,41 %`** (**`3/3 STAT_WIN`**), VRAM **`3.539 / 3.675 MiB`**, `0 kB` Swap.
    - **`gemma4-26b-mtp`:** `W4B_PROFILE` **`cold_de +11,07 %`** (`3/3`), `agg_tg +3,31 %`; `W4AB_TUNED` **`agg_tg +4,18 %`** (`3/3`), **`cold_de +10,61 %`** (`3/3`), VRAM **`3.697 / 3.833 MiB`**, `0 kB` Swap.
    - **`lfm24b-dflash`:** `W4AB_TUNED` **`cold_de +9,52 % +/- 6,90 %`** (**`3/3 STAT_WIN`**), `agg_tg +0,88 %`, VRAM **`3.711 / 3.847 MiB`**, `0 kB` Swap.
    - **`inkling2-q4km-128k-solo`:** `W4B` **`+3,18 %` cold / `+22,1 %` pp**, `W4AB` `-1,26 %` neutral, VRAM **`3.725 / 3.861 MiB`**, `0 kB` Swap.
- **2. Wave 2 Slice `W7` (`Inkling-2-Mini` `LoopSpec` / `FlashLoop` / `KV_RESID`) -> `REJECTED / EMPIRISCH FALSIFIZIERT AUF COLAB L4` (`#37`):**
  - **Testaufbau:** NVIDIA L4 (`24 GiB` VRAM, `< 1,0 CU`) mit `Inkling-2-Mini-UD-Q4_K_M.gguf` (`15,47 GiB`), Step-0-Probes + 32-Chunk `-ub 16` autoregressivem KLD-Sweep (`Gate: Mean KLD <= 0,001`, Baseline `PPL = 6,4775`).
  - **`W7-A` (`LoopSpec` Self-Speculation):** **FALSIFIZIERT** (`loop_agree`: `pass0 = 16,02 %`, `pass1 = 17,19 %`, `pass2 = 31,25 %` -> netto langsamer).
  - **`W7-D` (`FlashLoop` Early-Exit, `tau = 0,005..0,200`):** **FALSIFIZIERT** (**`0/196.620`** Token-Layer geskippt, `0,00 %` Skip-Rate, da `rel_l2(p1,p0)` bei `p10 = 0,331` / `p50 = 0,389` liegt und Pass 2 eine starke orthogonale Transformation mit `cos_sim(p2,p1) = 0,1307`, `rel_l2 = 1,3461` ausführt).
  - **`W7-B/C` (`KV_RESID` `Q4_0` Loop-1/2 KV):** **FALSIFIZIERT** (`kv_resid_1_q4_0`: `Mean KLD = 0,005605`, `Max KLD = 0,2094`, `Same top-p = 96,62 %`; `kv_resid_2_delta_q4_0`: `Mean KLD = 0,003580`, `Max KLD = 0,1575` -> **`3,6x..5,6x`** über der `0,001`-Schranke; `kv_rel_l2 = 0,45..0,64`).
  - **Ergebnis:** **`0` Zeilen `llama.cpp` verschmutzt**; wissenschaftlich sauber abgeschlossen vor jeder Engine-Änderung.
- **3. Layer 0 `orion-opt-lab hw-probe` (Portable Silicon System Identification) -> LIVE GEMESSEN (P52 + Colab T4):**
  - **Workstation Orion P52 (`i7-8850H` 6C/12T + `Quadro P1000 sm_61`):** CPU STREAM Read **`35,24 GB/s`**, DRAM Chase **`70,1 ns`**, TLB `4K->2M` **`+11,44 ns`**, PCIe H2D **`alpha = 6,76 us / beta = 12,64 GB/s / s_half = 83,4 KiB`**, **gekoppelte IMC+PCIe-DMA Contention `k_cpu_dma = 0,702`, `k_dma_cpu = 0,781`, gemeinsames Cap `34,51 GB/s`** (beweist physikalisch, warum unnötige Cold-Expert-Uploads `~30 %` CPU-Bandbreite stehlen!), GPU Launch **`6,62 us`** / Burst **`1,30 us`** / CUDA Graph **`0,65 us`** (`2,0x`), Event-Sync **`9,67 us`**, D2H-4B **`6,45 us`**, GDDR5 Read **`88,03 GB/s`**.
- **4. Nächste Schritte:** Direkt weiter zu **Goal `#2` (`ORION_CUDA_PROFILE=2` + Intra-Layer MoE-Overlap)**, **`W14`** (`--lora-draft` + On-Policy Distill) und **`W8`** (`PipeSpec/Saguaro`).

### Eintrag 2026-11-26-10 | Goal `#2` + Layer-2 `KEPT CLEAN` (`#37`) + `hw-probe v2` + 5-Law Control Plane + Colab Stage 2A Shards
- **Zeitstempel:** `2026-11-26 23:47 CET`
- **Ledger-ID:** **`#37`** (Goal `#2` + Layer-2 `KEPT CLEAN`)
- **1. Goal `#2` + Layer-2 (`ORION_CUDA_PROFILE=2` + 2-State Post-Merge DMA + `GGML_GLU_OP_SITU` Zero-Skip + Slice L1 `512 KiB` + `L2_CPU_MOE_REDUCE` + `L2_SHARED_OVERLAP`) -> `KEPT CLEAN` (`#37`):**
  - **Forensische Diagnose:** Klärte die Regression von rohem Deferred-DMA auf reinen MoE-Modellen (`lfm24b -3,35 %`, `inkling2 -3,09 %`): P1000 Single-H2D-Engine Head-of-Line-Blocking (`130..850 us/Layer`, wenn `moe_dma_upload` auf Stream 1 den `32 KiB` `cpu_out` H2D von `S_merge` auf Stream 0 verdrängte), fehlendes `GGML_GLU_OP_SITU` in `orion_sched_split_can_zero_skip` sowie Slice-L1-`1024 KiB`-Scalar-`memcpy`-Verlangsamung. Zudem bewies `cand_prof2.jsonl`, dass `copy_wgt` (`11,84 ms`) zu **`98,4 %`** Host-Wait auf GPU-Attn+Router war und `B <= 8` Shared-Expert bereits `100 %` überlappte, während `B > 8` CPU-MoE-Prefill unter `8x` redundantem unreduziertem H2D und `0 %` Shared-Expert-Overlap litt.
  - **Kill-Switches:** `ORION_DISABLE_MOE_INTRA_OVERLAP=1`, `ORION_DISABLE_L2_CPU_MOE_REDUCE=1`, `ORION_DISABLE_L2_SHARED_OVERLAP=1`.
  - **Bare-Metal P52 3-Pair Alternating A/B (`ab_goal2_l2_results.json`, `16/16 BIT_EXACT` SHA-256 Parity über 4 Modelle x 4 Prompts, `+0 MiB` VRAM, `0 kB` Swap):**
    - **`qwen36-35b-dflash`:** **`prefill_128_pp +19,41 %`** (`3/3`, `107..111 t/s`), **`agg_pp +10,06 %`**, `tg` neutral (`-0,85 %`), `3.679 MiB` VRAM.
    - **`lfm24b-dflash`:** dreht **`-3,35 % -> +1,33 % agg_tg`** (`de_tech +1,92 %` `3/3`, `code_cpp +2,53 %` `3/3`), **`agg_pp +7,34 %`**, `3.851 MiB` VRAM.
    - **`inkling2-q4km-128k-solo`:** dreht **`-3,09 % -> +0,97 % agg_tg`** (`3/3`), **`agg_pp +7,14 %`** (`3/3`), **`prefill_128_pp +4,72 %`** (`3/3`), `3.867 MiB` VRAM.
    - **`gemma4-26b-mtp`:** **`4/4 BIT_EXACT`**, `3.847 MiB` VRAM (`p1/p2 agg_pp +8,9 %/+0,1 %`, `prefill_128 +20,3 %/+0,2 %`).
- **2. Layer-0 `orion-opt-lab hw-probe v2` (`schema_version: 2.0.0`, Cross-Model Audited durch Neon Workflow + Claude Sonnet 5.5 High) -> LIVE VERIFIZIERT AUF BARE-METAL P52 (`39,2 s`):**
  - Unprivilegiertes `perf_event_open(2)` + lockless `rdpmc` Seqlock aktiv (`supported: true`, `used_rdpmc: true`, `running_ratio: 1.0`).
  - **P52 Silicon Ground Truth (`i7-8850H` 6C/12T + `Quadro P1000 sm_61`):** STREAM **`R = 35,3 GB/s`**, Loaded Latency **`B_sat = 34,5 GB/s`**, **`B_k20 = 20,3 GB/s`**, **`N_eff = 69,2` Lines**, DRAMA Row-Conflict **`hit = 136,6 ns / conf = 148,2 ns (+11,6 ns)`**, Active PCIe Gen3 x16 **`H2D = 12,83 / D2H = 13,08 / Dup = 21,91 GB/s`** (**`81,4 %`** TLP Wire Eff., `Pin/Pag = 1,24x`), Hardware-driven Probe-3 Overlap Tensor **`E_mem = 0,968`** (`k_gpu_cpu = 0,9998`, `memory_pools_independent = True`, `h2d_d2h = 0,857`, `gpu_mem_h2d = 0,912`), Coupled IMC **`H2D k_cpu_dma = 0,852 / k_dma_cpu = 0,988` (`sum = 33,32 GB/s`)**, **`D2H k_cpu_d2h = 0,763 / k_d2h_cpu = 1,001`**, Split LogGP Stream **`o_s = 1,08 us / g = 1,30 us`** vs. Graph **`o_gl = 0,68 us / g = 0,58 us`** (**`R^2 = 0,99993`**), Single-Write Mapped-Memory **`align <= 629 ns`**, NVML Sidecar + RAPL **`PL1 = 48 W / PL2 = 52 W`**, **`Shared-TDP = NO`**.
- **3. 5-Law Control Plane (`orion-opt-lab`, `68/68` Unit-Tests PASS, `vn_framework.py` verschlankt `2.428 -> 451 LOC`):**
  - Neue Module: `bubble-trace`, `dag-solve`, `cache-replay`, `spec-control`, `diagnose` (Top-Down `L4 -> L0` MECE `< 1e-6 us` Erhaltung + Gray-Box Residual/NIS + L1-Suppression) und `optimize` (gekoppelter per-Model Offline+Online `T_tok(theta; H_sem)` Solver mit pure-stdlib Full-Table GGUF Shared-Expert Auto-Detection).
  - **Live Zero-Shot-Validierung (`qwen36` `cand_prof2.jsonl`):** **`T_obs = 167,25 ms` vs. `T_hat = 160,55 ms`** (`r = +6,70 ms = 4,0 %`), `Primary Verdict: L4_CONTROL_BOUND`, **`100,00 %` MECE conserved**.
- **4. Colab Stage 2A Early Falsification Results (abgeschlossene Shards):**
  - **`Exp 3A` Dense (Tesla T4):** Law 4 `alpha(H_sem)` bestätigt (**`R^2 = 0,942`, `r = -0,727`** auf `LFM3-1.7B`; **`R^2 = 0,869`, `r = -0,839`** auf `Gemma4-E2B`); kausales `K*(t)` schlägt bestes statisches `K` um **`+8,54 %`** (`80,1 -> 86,9 t/s`) bzw. **`+6,74 %`** (`83,3 -> 88,9 t/s`).
  - **`Exp 5A` T4 (Ridge-Point & Prefix Reuse):** MoE Coupon-Collector bestätigt (`lfm25-24b` `B=32` `Step Ratio = 15,93x` vs. `Coupon u(32)/k = 13,97x`, lässt `Decode B_ridge` von **`17,29`** Dense auf **`2,97`** MoE kollabieren); `rho = 0,9` Prefix-Reuse TTFT-Speedup **`6,95x`** (`gemma4-e2b`) und **`6,19x`** (`lfm25-24b`) bei `L = 4096`.
  - **`Exp 2 P1` L4 (`594k` Expert-Tokens, `gemma4-26b` & `qwen36`):** Falsifiziert Legacy-`cap_frac**0.55` (`18,9..24,9 pp` Fehler -> wahre Zipf-Exponenten **`gamma = 0,320`** für `gemma4-26b`, **`gamma = 0,247`** für `qwen36`); falsifiziert naives `W4+CUSUM` (übertriggerte **`371..898x`** vs. reines `W4 S3-FIFO` mit **`6/6`** Siegen auf Shift-Trajektorien).

### Eintrag 2026-11-27-01 | Wave 2 COMPLETE (`#34..#40`, `41` Ledger-Einträge, Head `aa86e78970`) + Stage 2A Cross-Arch Falsification + Wave-3 Silicon-Floor Roadmap
- **Zeitstempel:** `2026-11-27 08:58 CET`
- **Status:** **`WAVE 2 COMPLETE & AUDITED CLEAN`** (`41` SHA-256 Ledger-Einträge `#34..#40`, Head `aa86e78970`)
- **1. Wave 2 Abschluss-Meilensteine (`W4` Rollout, `W8` Async PipeSpec, `W14` Rank Scaling & Finales Audit):**
  - **`W4 S3-FIFO` + `20` Domain-Heatmaps Live-Rollout:** In `models.ini` (alle `20/20` MoE-Presets) und `sync-presets.py` ausgerollt (`+0 MiB` VRAM, `0 kB` Swap); **`:8081` Router `26/26` Presets live verifiziert**.
  - **`W8` Async PipeSpec `KEPT CLEAN` (`ab_w8_results.json`, `902,17 s`, `all_passed=True`, `100 % BIT_EXACT`, `0 kB` Swap):**
    - `qwen36-35b-dflash` (`2L` CPU-MoE Tail): **`24,34 -> 25,43 t/s` (`+4,51 %`, `3/3` Siege, `BIT_EXACT`, `3.639 MiB`)**.
    - `lfm24b-dflash`: `25,48 -> 25,18 t/s` (`-1,03 %` NEUTRAL, `BIT_EXACT`, `3.843 MiB`).
    - `gemma4-26b-mtp`: `shares_memory()` Auto-Bypass verifiziert (`26,69 -> 27,24 t/s`, `+2,15 %`, `BIT_EXACT`, `3.837 MiB`).
    - **50-Turn `GGML_CUDA_GRAPH_DEBUG=1` Stresstest (`qwen36-35b-dflash`):** **`50/50 PASS`**, `fatal=0`, `graph_resets=0`, `max_multiturn_cache_n=1215`, `acceptance_rate=86,92 %` (`1.568/1.804` Tokens), Final-Turn Canary `BIT_EXACT` (`sha256:bf9e0f64d79c3b30...`), **`3.693 MiB` VRAM**, **`0 kB` Swap**.
  - **`W14` `--lora-draft` + Colab `Job 3b v2` (`NVIDIA L4`, `18/18` echte F16 GGUF v3 LoRAs `r=8/16/32`, `0` Fehler, `935,44 s`):**
    - `qwen3-0.6b` (`qwen36-35b`): Mean Top-1 **`+5,11 / +6,04 / +6,87 pp`** (`E[tau_tf@5] 3,049 -> 3,463..3,586`), `code_refactor` bis **`94,12 %` (`+12,02 pp`)**.
    - `lfm2-350m` (`lfm25-24b`, `137.995` Teacher-Tokens bei `136,6..152,5 t/s`): Mean Top-1 **`+8,19 / +10,36 / +12,08 pp`** (`E[tau_tf@5] 2,142 -> 2,623..2,911`), `json_agent` bis **`90,60 %` (`+14,55 pp`)**.
    - **4-GiB-VRAM Pareto-Gesetz:** **`r=8`** liefert **`67,8 %..74,4 %`** des `r=32`-Gewinns bei nur **`25 %`** VRAM (`5,11..9,65 MiB`).
  - **Finales Kumulatives Audit:** **`45.961 / 45.961`** `test-backend-ops` PASS (`25.013` CPU + `20.948` CUDA0) + **`test-moe-cache-w4 6/6`** + **`test-llama-mmap 489/489`** + **`orion-opt-lab 71/71` PASS**.
- **2. Stage 2A Cross-Architecture Falsification (P1000 `sm_61`, T4 `sm_75`, L4 `sm_89`; A100 Pool `503`):**
  - **`Exp 1` L4 (`99` Traces, `0,000000 us` Law-1 Error, `CPU 65,508 / GPU 258,27 / L2 1.560,381 GB/s`, `PCIe 6,7182 us / 12,1264 GB/s`):** repliziert alle 3 v2->v3 Systemmodell-Defekte (PLE-Bytes, `S1b copy_wgt` `1,26..2,38 s` sync PCIe-Staging bei `B >= 64`, fehlendes `B=256` Compute-Dach) UND beweist **CUDA-Graph Replay (`+11,34 %..+32,43 %` Wall-Time-Reduktion auf `10/10` L4-Punkten, inkl. `+30,96 %` Hybrid-`gemma4-26b` & `+28,05 %` Hybrid-`lfm25-24b`)**.
  - **`Exp 2` (`1.193.547` MoE-Tokens):** alle 4 `w4_s3fifo` Zipf-Exponenten (`qwen36: 0,246`, `inkling2: 0,283`, `gemma4-26b: 0,319`, `lfm25-24b: 0,402`), `W4+CUSUM` falsifiziert (`12/12` schlechter, `15..1118` stationäre Fehlalarme), `W4 S3-FIFO` senkt PCIe-Uploads bis **`-27,9 %`**.
  - **`Exp 3A` (`5/5` Paare):** `K*(H_sem)` schlägt bestes statisches `K` (`+0,16 %..+8,54 %`, `R^2 = 0,816..0,942`).
  - **`Exp 4A/4B`:** `q8_0` KV praktisch verlustfrei (`+0,0001..+0,0035` KLD), `gemma4-26b` `14x` router-sensitiver (`0,090456` KLD bei `-ub 512 -> 1`, `89,522 %` SameTop), Cross-Backend KLD `0,00566..0,09269` (`FAIL_CORRUPTION`).
  - **Extension `#2` (6-Modell `diagnose`/`optimize` + Long-Context `512..16k` Audit):** `Peak VRAM 2.584..3.865 MiB`, `VmSwap = 0 kB`, Long-Context Decode-Decay `-26,6 %..-40,5 %` (`gemma4-e2b` pp `-60,1 %`), `6` v2->v3 Systemmodell-Defekte isoliert.
- **3. Übergang in Wave 3 ("Silicon Floor" Roadmap, siehe Kapitel 7.6 & 7.7):** Hybrid CUDA Graphs -> Online `K*(H_sem)` in `llama-server` -> CPU-MoE `B_k20 -> B_sat` Barrier-Abbau & `gemma4-26b` `F32`-Router-Pinning -> Async `S1b copy_wgt` DMA -> Systemmodell v3 Fixes -> P52 `--lora-draft` + Same-Backend `Exp 4B` `W4` KLD-Gate.

---

<!--
APPEND-VORLAGE FUER KUENFTIGE PROTOKOLLEINTRAEGE (strikt ohne Geviert-/Halbgeviertstriche!):

### Eintrag YYYY-MM-DD-NN | <Team / Agent> | <Slice / Thema>
- **Zeitstempel:** `YYYY-MM-DD HH:MM`
- **Team / Agent:** <ID / Name>
- **Status:** `IM A/B-GATE` | `IN REVIEW` | `KEPT & LIVE` | `REVERTED` | `VICTORY CONFIRMED`
- **Kill-Switch / Preset:** `<ENV_VAR>` / `<preset-name>`
- **Verifizierte Messwerte:** <exakte Zahlen: pp, tg, Kernel-Speedup, Peak VRAM, Worker VmSwap, KLD / Parity>
- **Erkenntnis / Naechster Schritt:** <kurze technische Begruendung>
-->
