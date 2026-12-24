# Constraints

Last reviewed: 2026-12-24 by @scientist42-lab

## Floor (always enforced, no setup required)

- No new suppression comments: `# noqa`, `# type: ignore`, `gitleaks:allow`, `nosemgrep`, `pragma: no cover`
- No unimplemented stubs: `raise NotImplementedError`, bare `except: pass` or `except Exception: pass`, `# TODO`, `pass  # stub`
- No tests made easier: no added `@unittest.skip`, `@pytest.mark.skip`, or `skipTest(`, no deleted test files, and no net assertion removal in surviving test files
- No secrets, private local user paths, or deprecated private workstation codenames in source or docs
- No em-dashes or en-dashes in repo code, docs, or comments (outside upstream diff context lines in `patches/*.patch`)
- This file does not get weakened to make a change pass

## Enforced with numbers

| Dimension | Rule | Checked by | Runs at |
| :--- | :--- | :--- | :--- |
| Quality floor | Zero floor violations (`exit 0`, tightening silent, loosening blocks) | `python3 -B scripts/floor_guard.py --base origin/main` | every PR, push, task end |
| Lint (changed Python) | Zero new `ruff` errors on modified `.py` files | `ruff check -- <changed .py files>` (CI `quality-floor` job) | every PR, push |
| Unit & security tests | 100% passing stdlib suite with zero `numpy` in core | `python3 -B -m unittest discover -s tests -q` | task end, CI (Linux, Windows, macOS) |
| Repo integrity | Zero AST, broken-link, non-finite JSON/JSONL, manifest, or API/CLI doc drift errors | `python3 -B scripts/repo_integrity_check.py .` | task end, CI |
| Privacy & secrets | Zero leaked paths, tokens, UUIDs, PNG metadata leaks, or em/en dashes | `python3 -B scripts/privacy_audit.py .` | task end, CI |
| Hash-chained ledger | Valid SHA-256 chain (`>= 92` entries) matching `ledger/HEAD` and invariant tests | `python3 -B -m rooflab ledger verify ledger/orion_runs.chained.jsonl --min-entries 92 --expect-head "$(tr -d ' \t\r\n' < ledger/HEAD)"` and `python3 -B -m unittest tests.test_security_and_ledger_gates -q` | task end, CI |

Every row names the exact command that produces the verdict. A dimension with a number and no runnable command is an aspiration, not a constraint.

## Measured, not yet enforced

| Metric | Today | Direction |
| :--- | :--- | :--- |
| Legacy suppression comments (all `.py` files) | 91 | must not grow |
| Legacy suppression comments (`rooflab/`, `scripts/`, `tests/`) | 59 | must not grow |
| Python files over 1,000 lines (`rooflab/` + `scripts/`) | 31 | must not grow |
| Largest Python module (`rooflab/live_monitor.py`) | 5,047 lines | must not grow |

Do not add new feature logic to existing `> 1,000`-line files without decomposing new helpers into focused modules.

## Exceptions

| ID | Rule | Path | Reason | Owner | Expires |
| :--- | :--- | :--- | :--- | :--- | :--- |
