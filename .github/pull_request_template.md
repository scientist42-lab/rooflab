## What changed and why

<!-- Briefly describe the problem, the concrete change, and how you verified it. -->

## Verification checklist

- [ ] `python3 -B scripts/floor_guard.py --base origin/main` exits `0`
- [ ] `python3 -B -m unittest discover -s tests -q` passes (zero `numpy` required in core)
- [ ] `python3 -B scripts/repo_integrity_check.py .` reports `0` findings
- [ ] `python3 -B scripts/privacy_audit.py .` reports `0` findings
- [ ] `ruff check` reports `0` errors on all changed `.py` files

## Repository invariants

- [ ] No new required third-party dependencies in `rooflab/` core
- [ ] No weakening of `CONSTRAINTS.md` thresholds, floor rules, or tests
- [ ] No secrets, private local paths, personal emails, or em/en dashes added
- [ ] Updated `docs/CLI_REFERENCE.md` / `docs/PYTHON_API.md` if public CLI or exports changed
