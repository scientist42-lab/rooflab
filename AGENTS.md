# Agent Instructions (`AGENTS.md`)

Read [CONSTRAINTS.md](CONSTRAINTS.md) and [docs/decisions/README.md](docs/decisions/README.md) before modifying code, profiles, patches, or documentation. Never weaken constraints, privacy checks, or unit tests to make a change pass.

---

## 1. Repository Layout

| Path | Ownership & Purpose |
| :--- | :--- |
| `rooflab/` | Zero-dependency Python `>= 3.10` stdlib core (`__init__.py` exports `60` lazy API functions; CLI in `cli.py`; physics/roofline solvers, `discover`, `doctor`, `cuda_microbench`, `stats_gate`, `parity_gate`, `ocr_pipeline`, `ledger`). |
| `profiles/` | Sanitized empirical hardware atlases and silicon profiles (`layer_probe_atlas_v3.json` 7-Gen Atlas, `rtx_trilogy_atlas_v3.json` RTX 3090/4090/5090 Atlas, `colab_*`, `orion_p52_v2.json`). Every `profiles/*.json` must contain a top-level `gpu` or `gpu_device` key. |
| `data/` | Sanitized machine-readable empirical reports (7-GPU Ozaki-II sweeps, 11-GPU hardware probes, RTX 4090/5090 benches, B300/5090/PRO 6000 tensor checks, CUDA patchset gate summaries, 7/7 564-prompt parity proofs, drafter OOD reports, `lm_head` pruning audit). |
| `patches/` | `35` sanitized `llama.cpp` patches (`01..06`, `upstream_pr1..2`, `bundle_e`, `bundle_f_01..03`, `bundle_g_00..04`, `05..20`, excl. reverted `19A`) indexed bidirectionally by [patches/MANIFEST.md](patches/MANIFEST.md). |
| `docs/` | Role-based [docs/INDEX.md](docs/INDEX.md), Architecture Decision Records in [docs/decisions/](docs/decisions/README.md) (`ADR-001`..`ADR-008`), verified [docs/PYTHON_API.md](docs/PYTHON_API.md), [docs/CLI_REFERENCE.md](docs/CLI_REFERENCE.md), hardware playbooks, and research reports. |
| `ledger/` | Tamper-evident SHA-256 hash-chained experiment ledger (`orion_runs.chained.jsonl`, pinned [ledger/HEAD](ledger/HEAD), rendered [ledger/LEDGER.md](ledger/LEDGER.md)). |
| `scripts/` | CI & local audit gates (`repo_integrity_check.py`, `privacy_audit.py`, `benchmark_your_gpu.sh`, `generate_publication_figures.py`). |
| `tests/` | `408+` zero-GPU stdlib `unittest` tests (`test_*.py`). |
| `configs/`, `kits/` | Reproducible hardware launch templates (`rtx-3090/`, `strix-halo-128g/`) and sanitized drafter/imatrix training kits. |

---

## 2. Hard Contracts (Always Enforced)

1. **Zero-Dependency Stdlib Core:** Core `rooflab/` modules and all unit tests MUST run cleanly with pure Python `>= 3.10` stdlib (`numpy` and `matplotlib` are strictly optional extras).
2. **Zero Quality Loss & Honest Negative Results ([ADR-001](docs/decisions/ADR-001-zero-quality-loss-invariant.md)):** Never claim speedups from lossy target re-quantization; always document failed/regressed drafters (`stock_retained`) and cross-arch caveats transparently.
3. **Architecture Decision Records ([docs/decisions/README.md](docs/decisions/README.md)):** Before changing kernel layout rules (`ADR-003`), SM-wave/fusion heuristics (`ADR-004`), FlashAttention dispatch (`ADR-005`), speculative DynK defaults (`ADR-006`), Ozaki-II scope (`ADR-007`), or kill-switch/gating policy (`ADR-008`), read the corresponding ADR.
4. **Sanitization & Typography Hygiene (`scripts/privacy_audit.py`):**
   - ZERO em-dashes (`\u2014`) or en-dashes (`\u2013`) in any text/doc/JSON/script or added `+` line of `.patch` files.
   - ZERO local user home paths, root/system runtime directories, internal agent scratch paths, UUIDs (`8-4-4-4-12`), emails (except `@users.noreply.github.com`), private LAN/Tailscale IPs, API keys, or PNG metadata leaks (enforced by `scripts/privacy_audit.py`).
   - Always spell `Runpod` with lowercase `p`.
5. **Strict Bidirectional Patch Manifest & Link Integrity (`scripts/repo_integrity_check.py`):**
   - Every backticked `` `*.patch` `` in `patches/MANIFEST.md` MUST exist in `patches/`, and every `.patch` file on disk in `patches/` MUST be listed in `patches/MANIFEST.md`.
   - Every relative Markdown link in `*.md` MUST resolve inside the repository root and exist on disk.
   - Every JSON/JSONL file MUST parse cleanly with zero `NaN`/`Infinity` constants (`allow_nan=False`).

---

## 3. Known Silicon & Codebase Gotchas

- **Multi-SKU Same-Arch Atlases (`sm_89`, `sm_120`):** `profiles/layer_probe_atlas_v3.json` is keyed by compute capability (`sm_89 = NVIDIA L4`, `sm_120 = RTX PRO 6000`). Consumer flagships sharing those compute capabilities (`RTX 4090 sm_89`, `RTX 5090 sm_120`) live in companion [profiles/rtx_trilogy_atlas_v3.json](profiles/rtx_trilogy_atlas_v3.json) and `rooflab/model_fit.py` (`rtx4090`, `rtx5090`) so arch-keyed tests and datacenter entries are not overwritten.
- **Disproven `sm_86` Silicon Traps ([ADR-004](docs/decisions/ADR-004-lock-free-sm-wave-loops-and-silicon-traps.md)):** Do NOT re-introduce `ld.global.cg ::: memory` (2x BW drop), `MaxL1` carveout (`-11.1%` occupancy drop), Ampere `3.5 MB` L2 pinning (`+14.3 us`), or `__nanosleep` inside persistent grid barriers (`-34 t/s`).
- **`BUILTIN_PROFILES` Coupling:** `tests/test_vn_framework.py` resolves every key in `rooflab.roofline_probe.BUILTIN_PROFILES` through `resolve_vn_profile()`. Add new `fit`-only hardware envelopes in `rooflab.model_fit.FIT_HARDWARE_PROFILES` unless also adding a full `VonNeumannProfile`.
- **Headless Matplotlib Cache:** When running full `unittest discover` in sandboxed environments, set `MPLCONFIGDIR=/tmp/mpl_cache` so optional figure tests never warn on read-only `~/.config/matplotlib`.

---

## 4. Mandatory Verification Commands

```bash
# Fast static & privacy gates (<= 3s, run after every edit)
python3 -B scripts/repo_integrity_check.py .
python3 -B scripts/privacy_audit.py .

# Ledger hash-chain verification (<= 1s)
EXPECT_HEAD="$(tr -d ' \t\r\n' < ledger/HEAD)"
python3 -B -m rooflab ledger verify ledger/orion_runs.chained.jsonl --min-entries 92 --expect-head "$EXPECT_HEAD"

# Full zero-GPU stdlib test suite (408+ tests)
MPLCONFIGDIR=/tmp/mpl_cache python3 -B -m unittest discover -s tests -q
```
