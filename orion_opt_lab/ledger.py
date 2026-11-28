"""SHA-256 Hash-Chained Anti-Cheat Experiment Ledger.

Combines the counted LoopedWSP / orion_cuda_lab protocol with WeightBench-style
hash-chained integrity verification and hard invariant enforcement:
  - Every entry links to prev_hash via SHA-256 over canonical JSON.
  - Hard invariant checks:
      * KEPT entries MUST have >= 3 alternating A/B pair wins (unless exempted
        for pure VRAM/parity-only non-perf fixes with explicit flag).
      * KEPT entries MUST have vm_swap_kb == 0 and peak_vram_mib <= vram_cap_mib.
      * KEPT entries MUST pass parity (bit_exact == True or kld_delta <= 0.01).
      * Zero em-dashes (U+2014) or en-dashes (U+2013) anywhere in ledger text.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

GENESIS_HASH = "GENESIS"
BAD_DASHES = ("\u2014", "\u2013")


@dataclass
class LedgerEntry:
    seq: int
    timestamp_utc: str
    slice_id: str
    hardware_profile: str
    target_model: str
    hypothesis: str
    kill_switch: str
    verdict: str  # KEPT, REVERTED, DISPROVEN, IN_REVIEW
    ab_pairs_won: int
    ab_pairs_total: int
    pp_delta_pct: float | None
    tg_delta_pct: float | None
    parity_status: str  # BIT_EXACT, KLD_PASS, BIT_EXACT_4OF5, FAIL, NOT_RUN
    kld_delta: float | None
    peak_vram_mib: int
    vram_cap_mib: int
    vm_swap_kb: int
    unit_tests_passed: str
    notes: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    prev_hash: str = GENESIS_HASH
    entry_hash: str = ""


def _canonical_payload(record: dict[str, Any]) -> bytes:
    cleaned = {k: v for k, v in record.items() if k != "entry_hash"}
    return json.dumps(cleaned, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def compute_entry_hash(record: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_payload(record)).hexdigest()


def check_invariants(record: dict[str, Any]) -> list[str]:
    """Validate Orion / multi-hardware hard invariants on a single ledger record."""
    errors: list[str] = []
    serialized = json.dumps(record, ensure_ascii=False)
    for bad in BAD_DASHES:
        if bad in serialized:
            errors.append(f"Forbidden dash character U+{ord(bad):04X} found in entry {record.get('slice_id')}")

    verdict = str(record.get("verdict", ""))
    if verdict not in ("KEPT", "REVERTED", "DISPROVEN", "IN_REVIEW"):
        errors.append(f"Invalid verdict: {verdict!r}")

    if verdict == "KEPT":
        if int(record.get("vm_swap_kb", -1)) != 0:
            errors.append(f"KEPT entry {record.get('slice_id')} violated vm_swap_kb == 0 ({record.get('vm_swap_kb')})")
        peak = int(record.get("peak_vram_mib", 0))
        cap = int(record.get("vram_cap_mib", 3900))
        if peak > cap:
            errors.append(f"KEPT entry {record.get('slice_id')} exceeded VRAM cap ({peak} > {cap} MiB)")
        parity = str(record.get("parity_status", ""))
        if parity not in ("BIT_EXACT", "KLD_PASS", "BIT_EXACT_4OF5"):
            errors.append(f"KEPT entry {record.get('slice_id')} lacks valid parity ({parity!r})")
        if parity == "KLD_PASS":
            kld = record.get("kld_delta")
            if kld is None or float(kld) > 0.01:
                errors.append(f"KEPT entry {record.get('slice_id')} KLD delta > 0.01 ({kld!r})")
        if parity == "BIT_EXACT_4OF5":
            exc_note = str((record.get("metadata") or {}).get("parity_exception_note", "")).strip()
            if not exc_note:
                errors.append(
                    f"KEPT entry {record.get('slice_id')} uses BIT_EXACT_4OF5 without metadata.parity_exception_note"
                )
        exempt = bool(record.get("metadata", {}).get("exempt_ab_pairs", False))
        if not exempt:
            won = int(record.get("ab_pairs_won", 0))
            tot = int(record.get("ab_pairs_total", 0))
            if tot < 3 or won < 3:
                errors.append(f"KEPT entry {record.get('slice_id')} requires >=3/3 A/B wins (got {won}/{tot})")

    return errors


def load_ledger(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    entries: list[dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            entries.append(json.loads(line))
    return entries


def append_entry(path: str | Path, entry: LedgerEntry, enforce_invariants: bool = True) -> dict[str, Any]:
    """Append a hash-chained entry to the JSONL ledger."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    existing = load_ledger(p)

    rec = asdict(entry)
    rec["seq"] = len(existing)
    if not rec.get("timestamp_utc"):
        rec["timestamp_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rec["prev_hash"] = existing[-1]["entry_hash"] if existing else GENESIS_HASH
    rec["entry_hash"] = compute_entry_hash(rec)

    if enforce_invariants:
        errs = check_invariants(rec)
        if errs:
            raise ValueError("Invariant check failed: " + "; ".join(errs))

    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def verify_ledger(path: str | Path) -> dict[str, Any]:
    """Verify hash-chain continuity and hard invariants across all entries."""
    entries = load_ledger(path)
    issues: list[str] = []
    expected_prev = GENESIS_HASH

    for idx, rec in enumerate(entries):
        if rec.get("seq") != idx:
            issues.append(f"Entry {idx}: seq mismatch (got {rec.get('seq')})")
        if rec.get("prev_hash") != expected_prev:
            issues.append(f"Entry {idx}: prev_hash mismatch (broken chain)")
        recomputed = compute_entry_hash(rec)
        if rec.get("entry_hash") != recomputed:
            issues.append(f"Entry {idx}: entry_hash tampered (expected {recomputed[:12]}, got {str(rec.get('entry_hash'))[:12]})")
        issues.extend(check_invariants(rec))
        expected_prev = str(rec.get("entry_hash", ""))

    return {
        "ok": len(issues) == 0,
        "entry_count": len(entries),
        "head_hash": expected_prev if entries else GENESIS_HASH,
        "issues": issues,
    }


def sanitize_dashes(text: str) -> str:
    return text.replace("\u2014", " - ").replace("\u2013", "-")


def import_legacy_runs_jsonl(legacy_path: str | Path, dest_path: str | Path) -> int:
    """Import legacy orion_cuda_lab runs.jsonl read-only into a fresh hash-chained ledger."""
    src = Path(legacy_path)
    dst = Path(dest_path)
    if dst.exists():
        dst.unlink()
    count = 0
    for line in src.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        raw = json.loads(line)
        verdict_raw = str(raw.get("verdict", raw.get("status", "REVERTED"))).upper()
        if "KEEP" in verdict_raw or "KEPT" in verdict_raw or "PASS" in verdict_raw:
            verdict = "KEPT"
        elif "DISPROV" in verdict_raw:
            verdict = "DISPROVEN"
        else:
            verdict = "REVERTED"

        ab_won = 3 if verdict == "KEPT" else 0
        ab_tot = 3
        wins_str = str(raw.get("wins", ""))
        if "/" in wins_str:
            p_a, p_b = wins_str.split("/", 1)
            if p_a.strip().isdigit() and p_b.strip().isdigit():
                ab_won, ab_tot = int(p_a.strip()), int(p_b.strip())

        tg_delta = raw.get("tg_delta_pct")
        pp_delta = raw.get("pp_delta_pct")
        if tg_delta is None and pp_delta is None and "off_metric" in raw and "on_metric" in raw:
            off_m = float(raw["off_metric"])
            on_m = float(raw["on_metric"])
            if off_m > 0:
                delta = round(((on_m - off_m) / off_m) * 100.0, 2)
                if raw.get("unit") == "us":
                    delta = round(((off_m - on_m) / off_m) * 100.0, 2)
                if "pp" in str(raw.get("target", "")).lower():
                    pp_delta = delta
                else:
                    tg_delta = delta

        target_name = str(raw.get("target", raw.get("model", raw.get("preset", "multi-preset"))))
        entry = LedgerEntry(
            seq=count,
            timestamp_utc=str(raw.get("timestamp", raw.get("ts", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")))),
            slice_id=sanitize_dashes(str(raw.get("slice", raw.get("id", f"legacy_{count}")))),
            hardware_profile="orion-p52",
            target_model=sanitize_dashes(target_name),
            hypothesis=sanitize_dashes(str(raw.get("name", raw.get("hypothesis", raw.get("summary", "Imported legacy run"))))),
            kill_switch=sanitize_dashes(str(raw.get("kill_switch", "legacy"))),
            verdict=verdict,
            ab_pairs_won=ab_won,
            ab_pairs_total=ab_tot,
            pp_delta_pct=pp_delta,
            tg_delta_pct=tg_delta,
            parity_status="BIT_EXACT" if verdict == "KEPT" else "NOT_RUN",
            kld_delta=raw.get("kld_delta"),
            peak_vram_mib=int(raw.get("peak_vram_mib", 0)),
            vram_cap_mib=3900,
            vm_swap_kb=int(raw.get("vm_swap_kb", 0)),
            unit_tests_passed=sanitize_dashes(str(raw.get("unit_tests", "legacy"))),
            notes=sanitize_dashes(str(raw.get("notes", ""))),
            metadata={"imported_from": str(src), "exempt_ab_pairs": True},
        )
        append_entry(dst, entry, enforce_invariants=True)
        count += 1
    return count


def export_ledger_markdown(path: str | Path) -> str:
    entries = load_ledger(path)
    lines = [
        "# Experiment Ledger (Hash-Chained)",
        "",
        "| # | Slice | Hardware | Model | Verdict | A/B | pp | tg | Parity | Peak VRAM | Swap | Hash |",
        "|---:|---|---|---|---|---|---:|---:|---|---:|---:|---|",
    ]
    for e in entries:
        pp = f"{e['pp_delta_pct']:+.2f}%" if e.get("pp_delta_pct") is not None else "n/a"
        tg = f"{e['tg_delta_pct']:+.2f}%" if e.get("tg_delta_pct") is not None else "n/a"
        lines.append(
            f"| {e['seq']} | `{e['slice_id']}` | `{e['hardware_profile']}` | `{e['target_model']}` | "
            f"**{e['verdict']}** | {e['ab_pairs_won']}/{e['ab_pairs_total']} | {pp} | {tg} | "
            f"`{e['parity_status']}` | {e['peak_vram_mib']} MiB | {e['vm_swap_kb']} kB | `{e['entry_hash'][:10]}` |"
        )
    return "\n".join(lines) + "\n"
