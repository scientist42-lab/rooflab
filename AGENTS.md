# Agent Instructions (orion-opt-lab)

Read [CONSTRAINTS.md](CONSTRAINTS.md) before writing code or modifying benchmarks. Do not weaken constraints or tests to make a change pass.

## Fast Local Verification Loop (`<= 10s`)
```bash
python3 -B scripts/repo_integrity_check.py .
python3 -B scripts/privacy_audit.py .
python3 -B -m unittest discover -s tests -v
python3 -B -m orion_opt_lab ledger verify ledger/orion_runs.chained.jsonl
```
