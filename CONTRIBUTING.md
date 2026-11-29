# Contributing to rooflab

Thank you for helping improve **rooflab**! Every contribution must preserve three core invariants: **zero required runtime dependencies**, **reproducible physics/statistical honesty**, and **strict repository privacy/hygiene**.

---

## Development Setup

```bash
git clone https://github.com/MarvelousMaveric/rooflab.git
cd rooflab

# Editable install with zero external dependencies (pure stdlib >= 3.10)
pip install -e .

# Optional extras for offline numpy matrix/SVD weight forensics
pip install -e ".[forensics]"
```

---

## Core Engineering Rules

1. **Zero-`numpy` Core Contract (`orion_opt_lab/` & `rooflab/`):**
   - Every core CLI command (`fit`, `doctor`, `probe`, `autopilot`, `bench-api`, `ocr-bench`, `compare`, `card`, `live`, `explain`, `xray`, `stats`, `ledger`) MUST run in pure Python `>= 3.10` standard library when `numpy` is not installed.
   - Any optional `numpy` acceleration must guard imports cleanly (`try: import numpy as np ... except ImportError:`) with an explicit fallback or clear extra error message on forensics-only paths.
2. **Cross-Platform Terminal Safety (`Linux`, `macOS`, `Windows`):**
   - Check output stream encodings before emitting Unicode box/sparkline glyphs so Windows `cp1252` consoles automatically fall back to clean pure-ASCII rendering.
   - Keep `scripts/privacy_audit.py` clean: **never** use em-dashes (`\u2014`) or en-dashes (`\u2013`) in code, docs, SVGs, or comments (outside preserved upstream diff context lines inside `patches/*.patch`).
3. **Strict Numeric & File Safety:**
   - Serialize JSON with `allow_nan=False` so `NaN`/`Infinity` never leak into reports or ledger entries.
   - Use `_atomic_write_text` (sibling temp file + `os.fchmod` + `os.replace` with symlink checks) when writing artifacts from CLI/library helpers.
   - Never fabricate or silently downgrade parity/swap gates (`VOID` vetoes and `REVERTED`/`DISPROVEN` outcomes must be reported verbatim).

---

## Required Verification Gates Before Opening a PR

Run both **zero-`numpy` stdlib tests** and **full repository audits**:

```bash
# 1. Full unit + Prove-It security & ledger suite (0 GPU required)
python3 -B -m unittest discover -s tests -q

# 2. Integrity gate (AST parse, relative Markdown links/figures, strict JSON/JSONL, patches manifest)
python3 -B scripts/repo_integrity_check.py .

# 3. Privacy, secret, local-path, PNG-metadata & forbidden-dash audit (must report 0 findings)
python3 -B scripts/privacy_audit.py .

# 4. Verify SHA-256 hash-chained experiment ledger against dynamic ledger/HEAD
EXPECT_HEAD="$(tr -d ' \t\r\n' < ledger/HEAD)"
python3 -B -m rooflab ledger verify ledger/orion_runs.chained.jsonl --min-entries 92 --expect-head "$EXPECT_HEAD"
```

To simulate CI's strict zero-`numpy` job locally, run the core CLI smoke suite inside a virtualenv with only `rooflab` installed (`pip install --no-deps .`):

```bash
rooflab doctor --json
rooflab fit --profile strix-halo --json
rooflab live --demo --once
rooflab explain --demo
rooflab ocr-bench --demo
```

---

## Pull Requests & Issue Reports

- Keep PRs focused, include unit tests under [tests/](tests/) for behavioral changes, and avoid mixing unrelated files.
- Report bugs with our [Bug Report template](.github/ISSUE_TEMPLATE/bug_report.yml) (attach `rooflab doctor --json` when applicable) or contribute measured hardware data via the [Hardware Profile template](.github/ISSUE_TEMPLATE/hardware_profile.yml).
- **Security bugs:** Do **not** open a public issue. Follow [SECURITY.md](SECURITY.md) instead.
