# Constraints

Last reviewed: 2026-11-27 by @MarvelousMaveric

> **Core Philosophy (Anti-Local-Optimum Design):**
> Safety, quality (`0%` loss / `BIT_EXACT`), privacy, and ledger integrity are **hard blocking constraints** that never bend. Performance, throughput, and model-accuracy metrics are **measured and ledger-tracked** (not rigid per-commit ratchets) so multi-step architectural pivots can cross temporary valleys to escape local optima before the final A/B gate decides `KEPT` vs. `REVERTED`.

## Floor (always enforced, blocks merge and task completion)

- No new suppression comments silencing checks (`# noqa`, `# type: ignore`, `gitleaks:allow`, `nosemgrep`) without an entry in `Exceptions`
- No unimplemented stubs (`raise NotImplementedError`, empty `except: pass` swallowing gate errors)
- No skipped, weakened, or deleted tests to force green CI
- No secrets, PII, local usernames/hostnames, session UUIDs, PNG metadata chunks, or em/en-dashes in exported files
- `CONSTRAINTS.md` must never be weakened in the same commit as a failing change

## Enforced With Numbers (Hard Block)

| Dimension | Rule | Checked by | Runs at |
| :--- | :--- | :--- | :--- |
| Static Integrity | 0 Python AST errors, 0 broken relative links/figures, 0 non-finite JSON/JSONL, 100% patch manifest parity | `python3 -B scripts/repo_integrity_check.py .` | every edit (`< 2s`), task end, CI |
| Privacy & Secrets | 0 PII, 0 secrets, 0 local paths, 0 PNG `tEXt` leaks, 0 em/en-dashes | `python3 -B scripts/privacy_audit.py .` | every edit (`< 2s`), task end, CI |
| Unit, Model & Prove-It Suite | 100% PASS (0 failures, 0 unexpected skips) | `python3 -B -m unittest discover -s tests -v` | task end (`< 10s`), CI |
| Experiment Ledger Integrity | Valid SHA-256 hash chain (`ok: true`, 0 tampered entries) | `python3 -B -m orion_opt_lab ledger verify ledger/orion_runs.chained.jsonl` | task end (`< 1s`), CI |
| External CI Gate | GitHub Actions clean-runner (`ubuntu-latest`, Python 3.12) `conclusion == success` | `.github/workflows/ci.yml` (external host, independent of local machine state) | every push / PR |
| Hardware Safety (P52) | Peak VRAM `< 3,900 MiB` (`<= 3,830 MiB` target), `VmSwap == 0 kB`, `ulimit -c 0`, Port `11434` closed | `orion-ab-gate` / `ab_wave4_p52.py` + `nvidia-smi` + `/proc/<pid>/status` | before any production deploy |
| Lossless Quality Contract | `0%` target quality loss (`100%` greedy SHA-256 `BIT_EXACT` or KLD `<= 0.01` on verified non-spec vs spec) | `orion-ab-gate` / `test-backend-ops` (`46,151/46,151` CPU+CUDA0) | before landing any `llama.cpp` slice |
| Cloud Cost Hygiene | `0` leaked Colab endpoints (`0.00 CU/hr`) on task exit | `colab_multi_run.py` `finally:` teardown + `endpoint_verified_gone == True` | end of every Colab job |
| Local Gate Time Budget | Fast edit check `<= 5s`; full local task-end check `<= 90s` (CI unlimited) | Local runner / CI timing | every edit, task end |

## Measured, Tracked Without Rigid Ratchets (Exploration-Safe)

These metrics are recorded in `ledger/orion_runs.chained.jsonl` and reported transparently, but are intentionally **not** hard per-commit ratchets so engineering experiments can make structural detours to escape local optima:

| Metric | Current Reference (Wave 4) | Tracking Rule |
| :--- | :--- | :--- |
| P52 6-Model Decode Throughput | `qwen36` 23.4, `gemma26b` 25.3, `e2b` 59.4, `lfm3` 40.9, `lfm24b` 25.9, `inkling2` 11.5 t/s | Alternating 3-pair (or adaptive 5-7 pair) A/B before production promotion |
| System Model v3 P52 In-Sample (N=6) | Mean APE `4.46%`, Median `2.50%`, Max `10.01%` | Report Mean, Median, Max APE, MAE (ms) & MASE together |
| System Model v3 Colab Hold-Out (N=138) | `13.31%` steady (128 = 92 L4 + 36 T4), `15.08%` all (+10 cold) | True cross-GPU hold-out + Leave-One-Model-Out check |
| `llama.cpp` Runtime Kill-Switches | Every shipped C++ slice gated behind `ORION_DISABLE_*=1` | Checked by `patch_exporter.py` manifest |

## Exceptions

| ID | Rule | Path | Reason | Owner | Expires |
| :--- | :--- | :--- | :--- | :--- | :--- |
| none | - | - | No active exceptions | @MarvelousMaveric | - |
