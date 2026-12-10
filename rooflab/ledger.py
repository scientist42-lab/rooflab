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

import errno
import hashlib
import json
import math
import os
import re
import tempfile
import warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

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
    verdict: str  # KEPT, VALLEY_STAGED, REVERTED, DISPROVEN, IN_REVIEW
    ab_pairs_won: int
    ab_pairs_total: int
    pp_delta_pct: float | None
    tg_delta_pct: float | None
    parity_status: str  # BIT_EXACT, KLD_PASS, BIT_EXACT_4OF5, FAIL, NOT_RUN
    kld_delta: float | None
    peak_vram_mib: int | None
    vram_cap_mib: int
    vm_swap_kb: int
    unit_tests_passed: str
    notes: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    prev_hash: str = GENESIS_HASH
    entry_hash: str = ""


def _safe_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return int(val) if math.isfinite(val) and val.is_integer() else None
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            return int(s)
        except ValueError:
            return None
    return None


def _safe_finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _canonical_payload(record: dict[str, Any]) -> bytes:
    cleaned = {k: v for k, v in record.items() if k != "entry_hash"}
    return json.dumps(
        cleaned, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def compute_entry_hash(record: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_payload(record)).hexdigest()


def check_invariants(
    record: dict[str, Any],
    *,
    require_exempt_reason: bool = False,
    require_measured_vram: bool = False,
) -> list[str]:
    """Validate rooflab multi-hardware hard invariants on a single ledger record."""
    if not isinstance(record, dict):
        return [f"Ledger entry must be a JSON object (got {type(record).__name__})"]

    errors: list[str] = []
    slice_id = record.get("slice_id")
    try:
        serialized = json.dumps(record, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        errors.append(f"Non-finite float or unserializable value in entry {slice_id}: {exc}")
        serialized = str(record)

    for bad in BAD_DASHES:
        if bad in serialized:
            errors.append(f"Forbidden dash character U+{ord(bad):04X} found in entry {slice_id}")

    verdict = str(record.get("verdict", ""))
    if verdict not in ("KEPT", "VALLEY_STAGED", "REVERTED", "DISPROVEN", "IN_REVIEW"):
        errors.append(f"Invalid verdict: {verdict!r}")

    raw_meta = record.get("metadata")
    if raw_meta is None:
        meta: dict[str, Any] = {}
    elif isinstance(raw_meta, dict):
        meta = raw_meta
    else:
        errors.append(f"Entry {slice_id}: metadata must be an object (got {type(raw_meta).__name__})")
        meta = {}

    won = _safe_int(record.get("ab_pairs_won"))
    tot = _safe_int(record.get("ab_pairs_total"))
    if won is None or tot is None or won < 0 or tot < 0 or won > tot:
        errors.append(
            f"Entry {slice_id}: invalid A/B pair counts won={record.get('ab_pairs_won')!r}, "
            f"total={record.get('ab_pairs_total')!r} (require 0 <= won <= total)"
        )

    if verdict in ("KEPT", "VALLEY_STAGED"):
        swap_kb = _safe_int(record.get("vm_swap_kb"))
        if swap_kb is None or swap_kb != 0:
            errors.append(f"{verdict} entry {slice_id} violated vm_swap_kb == 0 ({record.get('vm_swap_kb')!r})")
        hw_prof_l = str(record.get("hardware_profile") or "").strip().lower()
        is_cpu_only = ("cpu" in hw_prof_l) or bool(meta.get("cpu_only", False))
        raw_peak = record.get("peak_vram_mib")
        peak = _safe_int(raw_peak)
        cap = _safe_int(record.get("vram_cap_mib"))
        if is_cpu_only:
            if cap is None or cap < 0:
                errors.append(
                    f"{verdict} entry {slice_id} exceeded or corrupted VRAM cap ({raw_peak!r} > {record.get('vram_cap_mib')!r} MiB)"
                )
            elif raw_peak is not None:
                if peak is None or peak < 0 or peak > cap:
                    errors.append(
                        f"{verdict} entry {slice_id} exceeded or corrupted VRAM cap ({raw_peak!r} > {record.get('vram_cap_mib')!r} MiB)"
                    )
        else:
            if peak is None or cap is None or peak < 0 or cap <= 0 or peak > cap:
                errors.append(
                    f"{verdict} entry {slice_id} exceeded or corrupted VRAM cap ({raw_peak!r} > {record.get('vram_cap_mib')!r} MiB)"
                )
            elif require_measured_vram and peak == 0:
                errors.append(
                    f"{verdict} entry {slice_id} has peak_vram_mib=0 (unmeasured VRAM disallowed in strict mode)"
                )
        parity = str(record.get("parity_status", ""))
        if parity not in ("BIT_EXACT", "KLD_PASS", "BIT_EXACT_4OF5"):
            errors.append(f"{verdict} entry {slice_id} lacks valid parity ({parity!r})")
        if parity == "KLD_PASS":
            kld = _safe_finite_float(record.get("kld_delta"))
            if kld is None or kld < 0.0 or kld > 0.01:
                errors.append(
                    f"{verdict} entry {slice_id} KLD delta must be finite in [0.0, 0.01] (got {record.get('kld_delta')!r})"
                )
        if parity == "BIT_EXACT_4OF5":
            exc_note = str(meta.get("parity_exception_note", "") or "").strip()
            if not exc_note:
                errors.append(
                    f"{verdict} entry {slice_id} uses BIT_EXACT_4OF5 without metadata.parity_exception_note"
                )
        if verdict == "VALLEY_STAGED":
            enabler = str(meta.get("enabler_invariant", "") or "").strip()
            if not enabler:
                errors.append(
                    f"VALLEY_STAGED entry {slice_id} requires non-empty metadata.enabler_invariant"
                )
            budget = _safe_int(meta.get("followup_budget_slices"))
            if budget is None or budget < 1 or budget > 4:
                errors.append(
                    f"VALLEY_STAGED entry {slice_id} requires metadata.followup_budget_slices int in [1, 4] "
                    f"(got {meta.get('followup_budget_slices')!r})"
                )
        else:
            exempt = bool(meta.get("exempt_ab_pairs", False))
            if exempt:
                exempt_reason = str(meta.get("exempt_reason", "") or "").strip()
                if require_exempt_reason:
                    if not exempt_reason:
                        errors.append(
                            f"KEPT entry {slice_id} sets metadata.exempt_ab_pairs=True without metadata.exempt_reason"
                        )
                else:
                    legacy_just = str(meta.get("imported_from", "") or "").strip() or str(record.get("notes", "") or "").strip()
                    if not exempt_reason and not legacy_just:
                        errors.append(
                            f"KEPT entry {slice_id} sets metadata.exempt_ab_pairs=True without metadata.exempt_reason"
                        )
            else:
                if won is None or tot is None or tot < 3 or won < 3:
                    errors.append(f"KEPT entry {slice_id} requires >=3/3 A/B wins (got {won}/{tot})")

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
    """Append a hash-chained entry to the JSONL ledger under an exclusive file lock."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.is_symlink():
        raise OSError(errno.ELOOP, "Refusing to append ledger through symlink", str(p))

    rec_preview = asdict(entry)
    if rec_preview.get("metadata") is None:
        rec_preview["metadata"] = {}
    else:
        rec_preview["metadata"] = dict(rec_preview["metadata"])
    if not rec_preview.get("timestamp_utc"):
        rec_preview["timestamp_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    hw_prof_l = str(rec_preview.get("hardware_profile") or "").strip().lower()
    is_cpu_only = ("cpu" in hw_prof_l) or bool(rec_preview["metadata"].get("cpu_only", False))
    peak_i = _safe_int(rec_preview.get("peak_vram_mib"))
    if rec_preview.get("verdict") in ("KEPT", "VALLEY_STAGED") and not is_cpu_only and (peak_i is None or peak_i <= 0):
        rec_preview["metadata"]["peak_vram_unmeasured"] = True
        warnings.warn(
            f"Ledger {rec_preview.get('verdict')} entry {rec_preview.get('slice_id')} has unmeasured "
            f"peak_vram_mib={rec_preview.get('peak_vram_mib')!r}; marked metadata.peak_vram_unmeasured=True.",
            stacklevel=2,
        )
    if enforce_invariants:
        errs = check_invariants(rec_preview, require_exempt_reason=True)
        if errs:
            raise ValueError("Invariant check failed: " + "; ".join(errs))

    base_flags = os.O_RDWR | os.O_CREAT | os.O_APPEND
    if hasattr(os, "O_NOFOLLOW"):
        base_flags |= os.O_NOFOLLOW

    created_here = False
    try:
        fd = os.open(str(p), base_flags | os.O_EXCL, 0o644)
        created_here = True
    except FileExistsError:
        fd = os.open(str(p), base_flags, 0o644)

    try:
        f = os.fdopen(fd, "a+", encoding="utf-8")
    except Exception:
        os.close(fd)
        if created_here:
            try:
                p.unlink()
            except OSError:
                pass
        raise

    unlink_after_close = False
    try:
        with f:
            if fcntl is not None:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                f.seek(0)
                raw_text = f.read()
                existing: list[dict[str, Any]] = []
                for lineno, line in enumerate(raw_text.splitlines(), start=1):
                    s = line.strip()
                    if not s:
                        continue
                    obj = json.loads(s)
                    if not isinstance(obj, dict) or "entry_hash" not in obj:
                        raise ValueError(
                            f"Corrupt ledger line {lineno}: expected JSON object with 'entry_hash'"
                        )
                    existing.append(obj)

                rec = dict(rec_preview)
                rec["seq"] = len(existing)
                if existing:
                    last = existing[-1]
                    if not isinstance(last, dict) or "entry_hash" not in last:
                        raise ValueError("Corrupt ledger tail entry: missing 'entry_hash'")
                    rec["prev_hash"] = last["entry_hash"]
                else:
                    rec["prev_hash"] = GENESIS_HASH
                if not enforce_invariants:
                    rec["metadata"]["enforcement_bypassed"] = True

                if enforce_invariants:
                    errs = check_invariants(rec, require_exempt_reason=True)
                    if errs:
                        raise ValueError("Invariant check failed: " + "; ".join(errs))

                rec["entry_hash"] = compute_entry_hash(rec)
                payload = json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n"
                if raw_text and not raw_text.endswith("\n"):
                    payload = "\n" + payload
                f.seek(0, os.SEEK_END)
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
                return rec
            except Exception:
                if created_here:
                    try:
                        fd_stat = os.fstat(f.fileno())
                        p_stat = os.lstat(str(p))
                        if fd_stat.st_size == 0 and p_stat.st_ino == fd_stat.st_ino and p_stat.st_dev == fd_stat.st_dev:
                            unlink_after_close = True
                    except OSError:
                        pass
                raise
            finally:
                if fcntl is not None:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    finally:
        if unlink_after_close:
            try:
                if p.exists() and not p.is_symlink() and p.lstat().st_size == 0:
                    p.unlink()
            except OSError:
                pass


def verify_ledger(
    path: str | Path,
    *,
    must_exist: bool = True,
    min_entries: int = 1,
    expect_head: str | None = None,
) -> dict[str, Any]:
    """Verify existence, entry count, head anchor, hash-chain continuity, and invariants."""
    p = Path(path)
    issues: list[str] = []
    if not p.exists():
        if must_exist or int(min_entries) > 0 or expect_head is not None:
            issues.append(f"Ledger file not found: {p}")
        return {
            "ok": len(issues) == 0,
            "entry_count": 0,
            "head_hash": GENESIS_HASH,
            "issues": issues,
        }

    try:
        raw_lines = p.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        return {
            "ok": False,
            "entry_count": 0,
            "head_hash": GENESIS_HASH,
            "issues": [f"Failed to read ledger {p}: {exc}"],
        }

    entries: list[dict[str, Any]] = []
    for lineno, raw_line in enumerate(raw_lines, start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            issues.append(f"Line {lineno}: malformed JSON ({exc})")
            continue
        if not isinstance(obj, dict):
            issues.append(f"Line {lineno}: expected JSON object (got {type(obj).__name__})")
            continue
        entries.append(obj)

    expected_prev = GENESIS_HASH
    ledger_warnings: list[str] = []
    for idx, rec in enumerate(entries):
        if rec.get("seq") != idx:
            issues.append(f"Entry {idx}: seq mismatch (got {rec.get('seq')!r})")
        if rec.get("prev_hash") != expected_prev:
            issues.append(f"Entry {idx}: prev_hash mismatch (broken chain)")
        try:
            recomputed = compute_entry_hash(rec)
        except (TypeError, ValueError) as exc:
            issues.append(f"Entry {idx}: canonical hash failed ({exc})")
            recomputed = ""
        if recomputed and rec.get("entry_hash") != recomputed:
            issues.append(
                f"Entry {idx}: entry_hash tampered (expected {recomputed[:12]}, got {str(rec.get('entry_hash'))[:12]})"
            )
        issues.extend(check_invariants(rec))
        verdict_u = str(rec.get("verdict", ""))
        hw_prof_l = str(rec.get("hardware_profile") or "").strip().lower()
        meta_r = rec.get("metadata") if isinstance(rec.get("metadata"), dict) else {}
        is_cpu = ("cpu" in hw_prof_l) or bool(meta_r.get("cpu_only", False))
        p_vram = _safe_int(rec.get("peak_vram_mib"))
        if verdict_u in ("KEPT", "VALLEY_STAGED") and not is_cpu and (p_vram is None or p_vram <= 0):
            ledger_warnings.append(
                f"Entry {idx} ({rec.get('slice_id')}): peak_vram_mib={rec.get('peak_vram_mib')!r} unmeasured"
            )
        expected_prev = str(rec.get("entry_hash", ""))

    if len(entries) < int(min_entries):
        issues.append(f"Ledger has {len(entries)} entries, fewer than required min_entries={int(min_entries)}")

    head_hash = expected_prev if entries else GENESIS_HASH
    if expect_head is not None:
        exp = str(expect_head).strip().lower()
        got = head_hash.lower()
        if not exp or (got != exp and not (len(exp) >= 10 and got.startswith(exp))):
            issues.append(f"Head hash mismatch: expected {expect_head!r}, got {head_hash!r}")

    unresolved_valleys = check_valley_expiry(entries)
    return {
        "ok": len(issues) == 0,
        "entry_count": len(entries),
        "head_hash": head_hash,
        "issues": issues,
        "warnings": ledger_warnings,
        "unresolved_valleys": unresolved_valleys,
    }


def check_valley_expiry(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Detect VALLEY_STAGED entries that have not been crossed (KEPT) or reverted within followup_budget_slices."""
    unresolved: list[dict[str, Any]] = []
    for idx, rec in enumerate(entries):
        if str(rec.get("verdict", "")) != "VALLEY_STAGED":
            continue
        sid = str(rec.get("slice_id", ""))
        meta = rec.get("metadata") if isinstance(rec.get("metadata"), dict) else {}
        budget = _safe_int(meta.get("followup_budget_slices")) or 2
        resolved = False
        subsequent = 0
        for later in entries[idx + 1 :]:
            later_meta = later.get("metadata") if isinstance(later.get("metadata"), dict) else {}
            later_verdict = str(later.get("verdict", ""))
            resolves = str(later_meta.get("resolves_valley_slice", "") or "").strip()
            same_model = str(later.get("target_model", "")) == str(rec.get("target_model", ""))
            if resolves == sid and later_verdict in ("KEPT", "REVERTED"):
                resolved = True
                break
            if same_model and later_verdict in ("KEPT", "REVERTED"):
                subsequent += 1
                if later_verdict == "KEPT" and not resolves:
                    resolved = True
                    break
        if not resolved:
            unresolved.append({
                "seq": idx,
                "slice_id": sid,
                "target_model": str(rec.get("target_model", "")),
                "enabler_invariant": str(meta.get("enabler_invariant", "")),
                "followup_budget_slices": budget,
                "subsequent_slices": subsequent,
                "expired": subsequent >= budget,
            })
    return unresolved


def sanitize_dashes(text: str) -> str:
    return text.replace("\u2014", " - ").replace("\u2013", "-")


def import_legacy_runs_jsonl(
    legacy_path: str | Path,
    dest_path: str | Path,
    *,
    force: bool = False,
) -> int:
    """Import legacy orion_cuda_lab runs.jsonl read-only into a fresh hash-chained ledger."""
    src = Path(legacy_path)
    dst = Path(dest_path)
    if dst.is_symlink():
        raise OSError(errno.ELOOP, "Refusing to write ledger through symlink", str(dst))
    if dst.exists() and not force:
        raise FileExistsError(f"Destination ledger already exists (pass force=True to overwrite): {dst}")
    if not src.is_file():
        raise FileNotFoundError(f"Legacy runs file not found: {src}")
    if src.resolve() == dst.resolve():
        raise ValueError(f"Source and destination ledger paths must differ: {src}")

    raw_text = src.read_text(encoding="utf-8")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.tmp.", dir=str(dst.parent))
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)

    count = 0
    try:
        for line in raw_text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            raw = json.loads(line)
            if not isinstance(raw, dict):
                raise ValueError(f"Legacy run line must be a JSON object (got {type(raw).__name__})")
            verdict_raw = str(raw.get("verdict", raw.get("status", "REVERTED"))).upper()
            is_negated = any(
                tok in verdict_raw
                for tok in ("FAIL", "REVERT", "REJECT", "NOT_PASS", "UNPASS", "NO_KEEP", "NOT_KEPT")
            )
            if not is_negated and re.search(r"\b(?:KEEP|KEPT|PASS|PASSED)\b", verdict_raw):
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
                    if ab_won > ab_tot:
                        ab_tot = ab_won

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
                metadata={
                    "imported_from": str(src),
                    "exempt_ab_pairs": True,
                    "exempt_reason": "legacy_import",
                },
            )
            append_entry(tmp_path, entry, enforce_invariants=True)
            count += 1

        ver = verify_ledger(tmp_path, must_exist=True, min_entries=count)
        if not ver["ok"]:
            raise ValueError("Imported ledger failed verification: " + "; ".join(ver["issues"]))
        if dst.is_symlink():
            raise OSError(errno.ELOOP, "Refusing to write ledger through symlink", str(dst))
        os.replace(tmp_path, dst)
        return count
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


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
        vram_raw = e.get("peak_vram_mib")
        vram_s = f"{vram_raw} MiB" if (isinstance(vram_raw, (int, float)) and vram_raw > 0) else "n/a"
        lines.append(
            f"| {e['seq']} | `{e['slice_id']}` | `{e['hardware_profile']}` | `{e['target_model']}` | "
            f"**{e['verdict']}** | {e['ab_pairs_won']}/{e['ab_pairs_total']} | {pp} | {tg} | "
            f"`{e['parity_status']}` | {vram_s} | {e['vm_swap_kb']} kB | `{e['entry_hash'][:10]}` |"
        )
    return "\n".join(lines) + "\n"
