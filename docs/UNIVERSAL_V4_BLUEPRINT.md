# Chief Architect Blueprint: orion-opt-lab v4.0 (Universal Edition)

Inputs: 3-track cross-hardware probing, ecosystem/auto-tuning UX, and v4.0 architecture synthesis,
grounded in the shipped lab's internal QA audit.
Evidence policy: claims about competitors are README-level unless marked otherwise. Claims about
this tree cite measured artifacts or explicit code inspection.

---

## 1. Executive Verdict

**v4.0 does not exist yet.** What exists is a single-host research lab (P52, one llama.cpp fork) with
three assets worth turning into a product (Track 3):

1. The paired, alternating, drift-checked statistical gate. This is the moat. Nobody else in the
   surveyed ecosystem ships anything like it (Track 2).
2. The read-only GGUF inspector.
3. A physics prior (Layer-0 profile + System Model).

The rest (about 17k of 23.8k LOC by Track 3's count) needs NVIDIA, the fork, a P52 constant, or llama.cpp-only
flags.

**The strongest argument for v4 is our own audit.** In the final QA pass on the shipped lab we found:
- A patch bucket that did not apply to upstream (since fixed; verified `6/6` clean).
- A preset recommendation (tb=8) taken from a run that broke the VRAM gate (3,910 > 3,900 MiB) and the swap gate.
- "100% bit-exact" claims contradicted by our own JSONs (3 of 6 models are not even self-deterministic run to run).
- 2-pair NEUTRAL results drawn as wins.

A careful human-plus-agent team still produced these, because:
- provenance was optional,
- gates recorded violations instead of voiding the trial,
- and figures hardcoded numbers instead of reading tagged facts.

v4 must make those failures **structurally impossible**, not just discouraged. That is the product thesis:
*every number carries provenance, every gate is hard, every claim is replayable.*

### Competitive Gap Matrix

Legend: `++` strong, `+` present, `o` partial/unclear, `-` absent. Competitor cells are README-level.
"v4 (target)" is the design below, not something that exists today. The "Today" column is honest.

| Capability | orion-opt-lab today | v4 (target) | rigtune | llmfit | llama-optimize | llama-optimus | vllm-benchmark-suite | GuideLLM | strix-llama.cpp | karpathy/autoresearch |
|---|---|---|---|---|---|---|---|---|---|---|
| Hardware discovery (any vendor) | o (NVIDIA+AMD sysfs only) | ++ (Tier A/B/C) | o | ++ | - | o (safe -ngl bound) | o (GPU monitor) | - | n/a | - |
| Measured silicon ceilings | ++ (CUDA/CPU only) | ++ (engine-native + optional Vulkan) | - | - | - | - | - | - | n/a | - |
| Physics model guiding search | + (not wired to search) | ++ (F0 filter + prior) | - | o (static sizing) | - | - | - | - | - | - |
| Search algorithm | o (enumeration, Morris/Taguchi) | + (successive halving, later gray-box BO) | + (sweep) | - | + (Morris+Taguchi) | + (Optuna TPE) | o (sweep) | - | - | + (agent loop) |
| Statistical rigor (CI, A/A, drift, sequential) | ++ | ++ (+CUPED, drift sentinel) | o (undocumented) | - | o (S/N) | o (--repeat) | o | + (many requests) | - | - (single run) |
| Quality/parity gate | + (but overclaimed, see audit) | ++ (A/A determinism first, then bit-exact or KLD) | + (quality bound) | o (quant tier) | - | - | - | - | - | + (val metric) |
| Multi-engine | - (llama.cpp fork) | + (llama.cpp, openai-http; vLLM/Ollama next) | ++ (llama.cpp/vLLM/SGLang) | n/a | - | - | o (vLLM) | ++ (any OpenAI) | - | n/a |
| Serving workloads (Poisson, goodput) | - | + (later phase) | o | - | - | - | + | ++ | - | - |
| Glass-box UX (why per flag) | o (ASCII reports) | ++ (event stream, --explain, --replay) | o | ++ (TUI) | - | + (prints commands) | + (live charts) | + | - | o |
| Code-agent escalation | o (evolve.py archive) | + (headroom ticket) | - | - | - | - | - | - | n/a (is the kernels) | ++ (is the loop) |
| Zero-friction install | - (nvcc compile, fork) | + (stdlib core, extras) | + | ++ | + | + | o | ++ | o (fork build) | o |
| Users / maturity | - (one machine) | - | ? | ? | ? | ? | ? | + (vLLM project) | ? | + (pattern) |

**Honest reading:**
- **Where we really lead:** statistical discipline, and physics-informed feasibility filtering.
- **Where competitors already beat us:**
  - install friction and day-one hardware coverage (`llmfit`),
  - multi-engine reach (`rigtune`, `GuideLLM`),
  - serving workload realism (`GuideLLM`),
  - adoption (all of them).
- `strix-llama.cpp` is not a competitor. It is evidence that **per-silicon kernel variants dominate**, so
  v4 must treat "which engine build/backend" as a knob (Track 1 S3).
- `autoresearch` is a pattern we adopt behind a statistical gate, not a rival.
- Our physics prior is weaker off-P52 than our docs imply:
  - The 2.27% figure leaves out Inkling-2, which is still -10.9% off after the fix.
  - Stock `dag_solver` underpredicts the A100 by -31.5% until sm_80 is wired in (A100 holdout JSON).
  - So on unknown silicon the prior must start as `PRIOR` with wide uncertainty, never as truth.

---

## 2. Unified v4.0 Core Architecture

### 2.1 Tensions between the tracks, resolved

| # | Tension | Track positions | Decision |
|---|---|---|---|
| T1 | Provenance vocabulary | T1: `measured/derived/prior/unknown` + tier A/B/C; T3: `measured/engine/vendor/assumed`; brief: `MEAS/PRED/PRIOR` | One enum: `prov in {MEAS, PRED, PRIOR, UNKNOWN}`. `MEAS` also carries `tier in {A, B, C}`. Engine-measured = `MEAS/B`. Vendor table = `PRIOR`. Model output = `PRED`. `UNKNOWN` propagates; it never falls back to a table row. |
| T2 | Measurement plane | T3: OpenAI-HTTP is the universal plane; T1: engine-native kernels (`test-backend-ops`, `llama-bench`) are Tier B | **Two planes, separate jobs.** The kernel plane (Tier B, optional per engine) feeds ceilings, `eta_q(B)` and floors only. The serving plane (OpenAI-HTTP streaming with client-side timestamps) is the **only** plane allowed to make tuning decisions at F2-F4. Native server timings are optional covariates. |
| T3 | Tier C (Vulkan probe, ~1,200 LOC) | T1: build step 4; T3: no compiler by default | Deferred and optional. Build it only when Tier B shows a gap that the existing CUDA/CPU probes cannot explain. Never on the default path. |
| T4 | Search sophistication | T2: gray-box GP + piBO is idea #1; T2 also: noise is the binding constraint (MoE MDE 7.7-17%) | **Noise first.** v4.0 ships F0 physics filter + successive halving + existing OBF gate + CUPED. The GP is gated on a falsifiable entry criterion: A/A MoE pair sd <= 1.5% on the reference host. Until then, a GP fits noise. |
| T5 | TUI stack | T3: `rich/textual` extra; T2: zero-dep ASCII core, Rich optional | Zero-dependency ASCII renderer in core. Rich `Live` as the `[tui]` extra. No Textual. |
| T6 | Parity semantics | Lab claims "100% BIT_EXACT"; audit shows 3/6 models are not self-deterministic | **Determinism is measured, not assumed.** Every quality gate starts with a same-binary A/A run. If it is self-deterministic, require BIT_EXACT. If not, use a statistical gate (KLD <= threshold on a fixed eval set, plus token-agreement CI). The A/A result is a `MEAS` fact per (host, engine build, model, sampler). |
| T7 | Safety | Lab: 3,900 MiB as project law; audit C2: gate breaches were recorded but did not void the trial | Per-host `safety.toml`. A gate breach **voids the trial**: no delta, ranking or claim may be derived from it, and the event stream marks it `VOID`. The VRAM watcher polls at >= 2 Hz and records transient peaks (prefill bursts). |
| T8 | Registry | T2: community registry + warm start; T3: phase 2, opt-in | Local profile cache in v4.0. Community registry only after a written privacy design, opt-in, signed, no names/paths/serials. Never a default upload. |
| T9 | Repo shape | T3: split tool vs campaign | Agreed. `orion-opt-lab` (tool, stdlib core) and `orion-campaign` (figures, patches, ledger, kits). The campaign repo keeps the integrity gates (patch apply-check, figure-reads-JSON). |

### 2.2 Layering (one diagram, one rule)

```text
CLI:  doctor | probe | plan | tune | compare | report | ledger | lab ...
        |
      core  (stdlib only; imports nothing from engines/ or probes/)
        |-- facts:      HardwareFacts, ModelFacts, Workload            (provenance-tagged)
        |-- knobs:      Knob, Config, eligibility table (fidelity x knob)
        |-- measure:    Measurement, MemoryWatch, StateProtocol (warm-up, cooldown, page-cache, drift sentinel)
        |-- stats:      paired gate, A/A null, OBF sequential, CUPED, HL shift
        |-- plan/tune:  F0 analytic filter -> successive halving F1..F4 -> Pareto/knee
        |-- events:     versioned JSONL stream (single source of truth)
        |-- render:     ASCII (core) | Rich (extra)  -- views of the event stream only
        |-- ledger:     hash-chained, append-only (tamper evidence only)
        |-- ticket:     headroom_ticket.json emitter
      adapters (entry_points: orion_opt_lab.engines / orion_opt_lab.probes)
        engines: llamacpp (stock) | llamacpp_orion (fork extras, [lab]) | openai-http (template) | vllm | sglang | mlx | ollama
        probes:  tierA_facts | tierB_engine | cpu (existing) | nvidia (NVML) | amd (sysfs/ttm) | apple (sysctl/Metal) | tierC_vulkan (optional)
```

### 2.3 HardwareFacts schema (replaces the four hardware models)

```python
@dataclass(frozen=True)
class Fact:
    value: float | str | None
    unit: str
    prov: Literal["MEAS", "PRED", "PRIOR", "UNKNOWN"]
    tier: Literal["A", "B", "C"] | None = None     # only for MEAS
    ci95: tuple[float, float] | None = None
    n: int | None = None
    method: str = ""                               # e.g. "test-backend-ops perf CPY >= 4x LLC"
    t_utc: str = ""

@dataclass(frozen=True)
class HardwareFacts:
    fingerprint: str              # sha256(cpu model, microcode, cores, mem, gpu pci ids/registry id,
                                  #        driver, kernel, engine commit+backend, power profile, ac_power)
    compute: tuple[ComputeUnit, ...]    # cpu, gpu0, igpu0, accel0 (feature bits, not arch names)
    memory: tuple[MemoryTier, ...]      # vram/dram/uma/gtt: capacity, bw_read_sustained, bw_burst, latency
    links: tuple[Link, ...]             # pcie/uma/nvlink: alpha_us, beta_gbs, measured under load
    contention: Fact | None             # k_cpu_dma (discrete) == uma_pool_alpha (UMA): same physics
    small_op_floor_us: Fact
    eta_q: dict[str, dict[int, Fact]]   # quant -> batch -> efficiency, from Tier B on real GGUF shapes
    power: PowerEnvelope | None         # burst vs sustained, throttle reasons
    determinism: dict[str, Fact]        # (engine build, model, sampler) -> A/A self-determinism result
```

Rules:
- Roofline, `dag_solver`, planner and renderer read only `HardwareFacts`.
- Vendor tables survive only as `PRIOR` overlays to **explain** gaps (Ding-Williams), never as required inputs.
- Known wrong priors are fixed or deleted: Apple `dp4a_native=True` (already fixed to `False`, while hardcoded `sm_count=40 / bw=400` Metal priors remain to be replaced by live sysctl/Tier B measurements), and `peak_bw_gbs = 82.39` in `cuda_microbench.py:178`.

### 2.4 Three-tier probing

| Tier | Cost / privilege | Measures | Prediction role |
|---|---|---|---|
| A Facts | < 2 s, 0 compile, 0 privilege, safe during inference | OS/sysfs/sysctl/NVML/Metal identity, capacities, GTT/TTM limits, link gen/width (under load), BAR, power profile, ISA flags incl. ARM | Capacity limits, cliffs, fingerprint |
| B Engine | 1-5 min, 0 extra compile | `test-backend-ops perf` (CPY/ADD/MUL_MAT/FLASH_ATTN_EXT at 4K/32K/128K), `llama-bench -o jsonl` per backend, allocation ladder, burst vs sustained | **Primary truth** for attainable BW, `eta_q(B)`, floors, long-context cliffs |
| C Silicon | one small C++ build (optional) | existing CPU/CUDA probes; later Vulkan + OpenMP: pointer chase, loaded latency, contention grid, cache knees | Ceilings and `% of silicon` headroom |

- **Canary:** 1 Tier B op (~3 s). If `|delta| > max(3%, 3 x A/A CV)`, mark the profile stale and re-probe only the
  drifted tier.
- **Pitfalls engine:** Track 1 section 5 (S1-S8, R1-R9, A1-A8, Intel) shipped as **data rules**, not code.
- **Privileged knobs** (TTM limits, wired limit, clocks, power caps) are printed for the user and **never applied**.

### 2.5 EngineAdapter protocol (Track 3 contract, one amendment)

```python
class EngineAdapter(Protocol):
    name: str
    def detect(self) -> EngineInfo | None
    def capabilities(self, info) -> set[Capability]      # SPEC_DECODE, MOE_OFFLOAD, KV_QUANT, FLASH_ATTN, ...
    def knob_space(self, model, hw) -> list[Knob]        # knob.fidelity in {lossless, bounded_loss, lossy}
    def launch(self, cfg, *, port) -> ContextManager[Endpoint]   # owns process group, readiness, teardown
    def native_telemetry(self, ep) -> dict[str, Fact]    # optional covariates only
    def kernel_probe(self) -> KernelProbe | None         # AMENDMENT: Tier B hook (llama.cpp yes; others may be None)
    def render(self, cfg) -> list[Artifact]              # CLI line, models.ini, vllm yaml, Modelfile, mlx args
```

- The `openai-http` generic adapter (launch template + knob file) gives day-one support for any engine.
- A knob that does nothing on the detected build (for example `ORION_*` env on stock llama.cpp) must be
  rejected at `knob_space`, not silently "tuned" (Track 3 C4).

### 2.6 Gray-box search, fidelity ladder, stats gate

```text
F0 analytic    HardwareFacts + ModelFacts -> feasible set (VRAM/RAM/KV under safety.toml), ceilings, ranked priors
F1 micro       llama-bench-style pp/tg, 1 rep          (only knobs eligible at F1: threads, ubatch, FA, KV dtype)
F2 server      3 prompts x 64 tok + 1-prompt parity smoke (spec, host gap, MoE cache, threads-batch become visible)
F3 domain      3-pair x 3 domains x 128 tok
F4 gate        4-pair AB/BA/BA/AB + full parity + hard gates + OBF extension to 7 pairs
```

- **Successive halving, eta = 3** (Track 2 estimate: ~80 min on P52 vs ~9 h grid). Each rung is promoted by
  Hodges-Lehmann shift CI, not means (prefill is bimodal).
- **Fidelity validation:** a rung is used for a knob class only if the Spearman correlation with the next rung is
  >= 0.7 on a calibration set. That correlation is logged.
- **Noise stack (P0):**
  - state protocol (warm-up past the offload threshold, cooldown band, page-cache residency, majflt delta),
  - balanced schedule,
  - per-host A/A null,
  - CUPED (start temperature, MHz, majflt, prefill path, e_tau when the knob does not touch the drafter),
  - drift sentinel (re-measure the incumbent every K = 5 trials; past 2 sigma, mark `STATE_SHIFT`).
- **Gray-box BO (P1, gated by T4):** `ln T_obs = ln T_hat + r(x)` with a numpy GP, heteroscedastic noise, a
  piBO prior that decays with n, and ParEGO for multiple objectives. Optuna/SMAC/BoTorch only as `[search]`
  extras behind one `Searcher` interface.
- **Output:** a Pareto set (TPOT median, TTFT p90, VRAM headroom) under hard constraints, a knee point, and named
  profiles. The `report --include-rejected` view keeps the falsification culture visible.

### 2.7 Glass-box event stream and TUI

- **The versioned JSONL stream is the only source of truth.** Kinds: `plan`, `trial_start`, `telemetry`,
  `sample`, `decision`, `warning`, `void`, `result`. The `void` kind enforces T7 hard-gate voiding.
- Every number has `prov`; every decision has `rule` + alternatives + margins.
- The ASCII renderer is about 300-400 LOC (cursor-home redraw at 2-4 Hz only on a TTY, otherwise plain lines),
  pure ASCII, `NO_COLOR`, <= 100 columns.
- `--explain <knob>` prints the decision record. `--replay run.jsonl` re-renders any run and doubles as golden
  snapshot tests.
- **Figures and README tables in the campaign repo must be generated from the event/ledger stream**, never from
  hardcoded literals.

### 2.8 Code-agent escalation: `headroom_ticket.json`

Emit the ticket only when **all three** hold (Track 3):
- (a) the tuned config is below 90% of the silicon ceiling for its bottleneck class,
- (b) the gate shows that with a stable CI,
- (c) no knob within the safety budget moves it past the noise floor (`CODE_FIX_BEATS_FLAGS`).

The ticket carries:
- fingerprint, engine build, model, workload, measured value + CI, ceiling + bound, dominant bottleneck + evidence;
- repro commands, required gates, and allowed files;
- a fixed per-experiment budget, a git ratchet, and MAP-Elites niches by (bottleneck class x model class).

**Required gates, from audit lessons:**
- `A/A determinism` before any parity claim;
- `paired_ab >= 4` (MoE presets need more);
- `bit_exact_or_kld`;
- `no_vram_or_swap_breach` (VOID on breach);
- `patch applies to clean upstream` (`git apply --check` + byte compare).

---

## 3. Top-10 Impact-Prioritized Build Matrix

ROI = (user-visible value x number of hosts it unlocks) / effort. Effort in focused engineer-days.

| Rank | Item | Bucket | Effort | Why this rank |
|---:|---|---|---:|---|
| 1 | **Universal `MemoryWatch` + hard-gate VOID semantics** (VmSwap from `/proc`, amdgpu `mem_info_vram_used/gtt_used`, NVML; 2 Hz with transient peaks; breach voids the trial) | **Ship now** | 0.5 | Without it, Strix Halo and the 3090 run with no safety gate at all. Audit shows recording without voiding is not enough. |
| 2 | **Tier A `facts` capture + `doctor`** (`card[0-9]*` + basic GTT/TTM landed; add NVML P-state/link/BAR/display, ROCm/Vulkan/driver versions, ARM ISA, dump raw JSON for golden tests) | **Ship now** | 1 | Captures target hosts as golden fixtures. Every later step needs it. |
| 3 | **A/A self-determinism check** before any parity claim | **Ship now** | 0.5 | Existing harness, new ordering. Prevents false bit-exact claims on new hardware where determinism is unknown. |
| 4 | **Tier B runner**: drive `llama-bench -o jsonl` + `test-backend-ops perf` per backend (Vulkan vs HIP; CUDA) incl. FA at 4K/32K/128K and burst vs sustained, all results tagged `MEAS/B` | **Ship now** (thin wrapper) / v4 core (full) | 1 / 3 | Highest-value measurement on unknown silicon, using the engine's own kernels. |
| 5 | **`HardwareFacts` schema + migration of the 4 hardware models**; vendor tables become `PRIOR` overlays; delete known-wrong priors | v4 core | 4 | Main source of drift. Unlocks everything below. |
| 6 | **EngineAdapter + stock `llamacpp` + generic `openai-http`**; fork extras move to `llamacpp_orion` (`[lab]`) | v4 core | 5 | Turns a one-fork lab into a tool. The generic adapter gives day-one coverage for vLLM/SGLang/MLX/Ollama. |
| 7 | **Fidelity ladder F0-F4 + successive halving + knob eligibility table + Spearman validation**, decided by the existing gate | v4 core | 4 | Turns the gate into the search loop. |
| 8 | **JSONL event stream + ASCII renderer + `--explain` / `--replay`** | v4 core | 3 | Glass-box UX and testability, and makes figures read data, not literals. |
| 9 | **Noise stack: CUPED + drift sentinel + heteroscedastic noise store** | v4 core | 2 | Required before any surrogate; falsifiable target is MoE sd 3.1% -> <= 1.5%. |
| 10 | **CI integration job** (stock upstream llama.cpp CPU-only + tiny GGUF: `doctor -> plan -> tune --budget 60s -> compare`) + `headroom_ticket.json` | v4 core | 2 | The first test that actually exercises universality; the ticket closes the loop to kernel evolution. |

Next after the top 10: gray-box GP + piBO (gated on T4), Tier C Vulkan probe (gated on T3), vLLM/Ollama
first-class adapters, serving workloads (GuideLLM-style sweeps, DistServe goodput), community registry (gated on T8).

### Never Build

- Hardcoded GPU/CPU tables as truth, or any prediction path that requires a table row.
- `ORION_*` / fork-only knobs or telemetry in core, or as a requirement for any core command.
- Runtime CUDA compilation as the default probe path.
- Optuna, SMAC3, BoTorch or Textual in the core install.
- Pure TPE/random search on raw flags without the F0 feasibility filter.
- Single-run keep/revert (autoresearch style) on high-noise presets.
- Taguchi S/N as the final selector (our knobs interact strongly).
- Any automatic write of privileged system knobs (TTM, `iogpu.wired_limit_mb`, clocks, power limits).
- A CLI verb per research law. Hash-chain features beyond tamper evidence.
- Campaign figures inside the tool package.
- Any figure, README table or ledger headline whose numbers are typed by hand instead of rendered from tagged facts.

---

## 4. Validation Checklist: AMD Strix Halo (`gfx1151`) + NVIDIA RTX 3090 (`sm_86`)

### 4.0 Pre-flight checks

1. **Verify patch export before carrying it.** Re-run `git apply --check` on any target machine before building:
   `git archive <upstream> | tar -x -C /tmp/up && cd /tmp/up && for p in .../0*.patch; do git apply --check "$p" || echo FAIL "$p"; done`
   Note: `orion-opt-lab autopilot --plan-only`, `fit`, and `bench-api` serve as zero-load pre-flight wrappers; treat all `autopilot` numbers derived from `gfx1151` / `sm_86` tables as `PRIOR` until Tier B confirms them.
2. Write a per-host `safety.toml` for each machine. **Do not reuse 3,900 MiB.** Starting points:
   - 3090: VRAM budget = total - measured CUDA context overhead - 512 MiB.
   - Strix Halo: GPU-addressable = carve-out + GTT, minus model + KV + 10%.
   - Both: `allow_swap = false`.
3. Expect most Orion kernels to be **inert** on these hosts. Do not credit them for speed:
   - W5-1E and V7 are Pascal-only.
   - W5-12 needs `!fast_fp16`.
   - W5-11v2 only fires with Q8_0 KV on CPU.
   - W5-9 (sampler) is universal.

   So A/B stock upstream vs fork per preset, with a same-binary A/A first.

### 4.1 Common protocol on both hosts (record every output to JSON)

```bash
# A/A self-determinism (same binary, same seed, temp 0): run twice, compare token SHA-256 before any parity claim
# Telemetry during every run: 2 Hz VRAM + VmSwap + temps; any breach => VOID the trial
grep VmSwap /proc/$(pgrep -f llama-server)/status
llama-cli --list-devices                                     # backend-neutral device list, free/total
llama-bench -m MODEL.gguf -ngl 99 -fa 1 -p 512 -n 128 -r 5 -o jsonl > bench_<backend>.jsonl
llama-bench -m MODEL.gguf -ngl 99 -fa 1 -n 128 -d 4096,32768 -r 3 -o jsonl > bench_depth_<backend>.jsonl   # long-ctx cliff
test-backend-ops perf -b <DEV> -o MUL_MAT                    # eta_q(B); add -o FLASH_ATTN_EXT for attention
```

- Use `AB/BA/BA/AB` for every backend or flag comparison.
- Plan pair counts from the measured noise: dense full-GPU presets need ~1-2 pairs per 1% MDE, hybrid CPU-MoE
  presets ~39.
- Report burst (first 2 s) and sustained (60-120 s) separately.

### 4.2 AMD Strix Halo (`gfx1151`, 256-bit LPDDR5X UMA)

| # | Pitfall | What to check | Command(s) |
|---:|---|---|---|
| S1 | GPU memory capped by GTT/TTM defaults | carve-out + GTT vs model + KV + 10% | `cat /sys/class/drm/card*/device/mem_info_vram_total /sys/class/drm/card*/device/mem_info_gtt_total; cat /sys/module/ttm/parameters/pages_limit; cat /proc/cmdline` |
| S2 | Backend reports less free memory than sysfs GTT (OOM with GTT free) | compare `--list-devices` free/total with sysfs; >10% gap => trust sysfs + allocation ladder | `llama-cli --list-devices` vs the S1 output |
| S3 | Vulkan (RADV) vs HIP; HIP prefill depends on hipBLASLt / rocWMMA FA (community) | build both, A/B per phase (pp vs tg) | `cmake -B build-vk -DGGML_VULKAN=ON && cmake --build build-vk -j`; `HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" cmake -B build-hip -DGGML_HIP=ON -DGPU_TARGETS=gfx1151 && cmake --build build-hip -j` (`AMDGPU_TARGETS` is still accepted; add a rocWMMA FA option only if your tree has one: `grep -rn ROCWMMA ggml/`); HIP env A/B `ROCBLAS_USE_HIPBLASLT=1` |
| S4 | ROCm regressions, `HSA_OVERRIDE_GFX_VERSION` hacks | put ROCm version + env in the fingerprint | `cat /opt/rocm/.info/version; rocminfo \| grep -i gfx; env \| grep -i HSA_` |
| S5 | Shared bus: CPU load steals GPU bandwidth; CPU-side BW well below GPU's (~212-215 GB/s community) | `uma_pool_alpha`: tg alone vs with a CPU stream at 25/50/100% threads | `llama-bench ... -n 128` alone, then with a background CPU memory stress (e.g. `stress-ng --stream N --timeout 90s` if installed) |
| S6 | Double residency (page cache + GPU copy) | `RSS + Cached + gtt_used` during load; A/B mmap | `llama-bench ... -lm none` vs `-lm mmap` (current tree; older trees: `-mmp 0/1`); `grep -E 'Cached\|MemAvailable' /proc/meminfo` |
| S7 | 32 MiB MALL inflates small-working-set BW | use only data well above the knee for decode BW | `test-backend-ops perf -b Vulkan0 -o CPY` (large shapes) and the `-d` depth sweep |
| S8 | OEM power modes / IOMMU | fingerprint the profile; burst vs sustained | `cat /sys/firmware/acpi/platform_profile; cat /sys/class/drm/card*/device/gpu_metrics \| wc -c` (presence) |

- Do **not** apply TTM or BIOS changes during the test. Print the recommendation and leave the decision to the user.
- **Expected outcome to falsify:** on UMA, MoE "expert offload" knobs flip meaning (no PCIe), so P52-tuned
  `moe-cache-mib` / `cpu-moe` presets are probably wrong there. Re-derive them from F0, do not copy them.

### 4.3 NVIDIA RTX 3090 (`sm_86`, GDDR6X 384-bit, PCIe Gen4)

| # | Pitfall | What to check | Command(s) |
|---:|---|---|---|
| R1 | Compute runs in P2 with reduced memory clock | P-state + mem clock ratio **during** load | `nvidia-smi --query-gpu=pstate,clocks.mem,clocks.max.mem,clocks_event_reasons.active --format=csv -lms 500` |
| R2 | GDDR6X junction temperature not exposed; memory throttles | 120 s sustained decode; BW decay with flat core temperature => suspected memory throttle | same query + `temperature.gpu,power.draw`; compare burst vs sustained `llama-bench -n 512 -r 5` |
| R3 | Power limit | enforced limit + `SW_POWER_CAP` | `nvidia-smi -q -d POWER,PERFORMANCE` |
| R4 | PCIe link downtrained (risers, x8/x4, ASPM idle) | gen/width **under load** vs max | `nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max --format=csv` (run during a load) |
| R5 | Resizable BAR / BAR1 | BAR1 total vs VRAM | `nvidia-smi -q \| grep -A3 -i bar1` |
| R6 | Display-attached GPU (compositor preemption, baseline VRAM) | subtract baseline; prefer headless | `nvidia-smi --query-gpu=display_active,memory.used --format=csv` before launch |
| R7 | Multi-GPU topology (if any) | NVLink vs PCIe P2P | `nvidia-smi topo -m` |
| R9 | CUDA context overhead shrinks usable VRAM | free before vs after context creation; deduct from budget | `nvidia-smi --query-gpu=memory.used --format=csv` before and after `llama-server` readiness |

- Build: `cmake -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 && cmake --build build-cuda -j`.
- **Expected outcome to falsify:** with 24 GiB most of the 6 models fit fully on the GPU, so P52 winners tied to
  CPU-MoE offload (W8 PipeSpec, MoE cache policy, CPU split-KV) should be neutral. Gains should come from spec
  decoding, the sampler fix and batch/ubatch. If a P52-only slice shows a "win" here, suspect noise or a
  position effect before believing it.

### 4.4 What to bring back (so field runs feed v4 directly)

- Raw Tier A dumps (sysfs/NVML/sysctl), redacted of hostnames and serials, for golden-file tests (build item #2).
- Tier B JSONL per backend, A/A determinism results, and the MemoryWatch traces including any `VOID`s.
- A short list of facts we **could not** measure without privilege. These become `UNKNOWN`, not table values.
