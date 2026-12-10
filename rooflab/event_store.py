"""Single Canonical Hash-Chained Event Store & Projection Exporters (`rooflab v0.8`).

Pure Python >= 3.10 standard library (zero external dependencies, zero em/en-dashes).
Replaces fragmented hand-edited stores with one append-only SHA-256 chained log
(`ledger/events.chained.jsonl`) and deterministic projections:
  - `project_backlog(events) -> dict` (`waves/orion_backlog.json` schema)
  - `project_falsifications(events) -> dict` (`known_falsifications.json` schema)
  - `project_perf_ledger_md(events) -> str` (clean Markdown ledger, 0 em/en-dashes)

Also provides `import_legacy_stores(...)` to seed cleanly from existing v1 ledger,
backlog, and falsification files, plus `record_gate_report_to_events(...)` to record
any `run_oneshot_gate` output without ever forging `peak_vram_mib = 0`.
"""

from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import tempfile
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

from .gate_policy import DEFAULT_GATE_POLICY, evaluate_gate_verdict

__all__ = [
    "DEFAULT_SILICON_LAWS",
    "EVENT_SCHEMA_VERSION",
    "GENESIS_HASH",
    "VALID_EVENT_TYPES",
    "append_event",
    "compute_event_hash",
    "import_legacy_stores",
    "load_events",
    "project_backlog",
    "project_falsifications",
    "project_perf_ledger_md",
    "record_gate_report_to_events",
    "verify_event_store",
]

EVENT_SCHEMA_VERSION = "2.0.0"
GENESIS_HASH = "GENESIS"
BAD_DASHES = ("\u2014", "\u2013")

VALID_EVENT_TYPES: tuple[str, ...] = (
    "backlog.meta",
    "slice.queued",
    "slice.updated",
    "gate.recorded",
    "falsification.added",
    "law.added",
)

DEFAULT_SILICON_LAWS: tuple[dict[str, str], ...] = (
    {
        "law_id": "LAW-SM86-LAST-CTA-ATOMIC",
        "title": "Last-CTA Atomic Epilogue Anti-Pattern (sm_86)",
        "evidence": "7x reverted across Gemma-4, LFM2.5, Inkling-2, Qwen4 (-0.56 to -17.97 t/s).",
        "implication": "Never write cross-CTA last-arrival __threadfence/atomicAdd epilogues inside sm_86 GEMV kernels.",
    },
    {
        "law_id": "LAW-SM86-TAIL-WAVE-CLIFF",
        "title": "4-Block/SM Tail-Wave Cliff (sm_86)",
        "evidence": "1088x128 (808.8 GB/s) vs 544/656/1312x128 (833..890 GB/s) on 82 SMs.",
        "implication": "Keep grid CTAs >= 328 (4 blks/SM) and avoid small remainder tails modulo 328.",
    },
    {
        "law_id": "LAW-HOST-CPU-QUIESCENCE",
        "title": "CPU Contention and cudaDeviceScheduleSpin",
        "evidence": "Load 15..19 + Spin dropped 27B -9.4%; quiet CPU Spin saved -14.63 us/tok.",
        "implication": "Benchmark only on quiescent CPU (load < 1.5, zero parallel builds); skip Spin with CPU offload.",
    },
    {
        "law_id": "LAW-SM86-LOCAL-FUSION",
        "title": "Zero-Barrier Single-CTA Local Fusions Win",
        "evidence": "Q27 P1.1..P1.4 (+1.29..+1.89 t/s), Inkling F32_CTRL (+19.86 t/s), Qwen4 Item 4 (+0.94 t/s).",
        "implication": "Fuse work inside the same CTA/warp with zero global fences or cross-CTA atomics.",
    },
    {
        "law_id": "LAW-SM86-L2-DICT-RELOAD",
        "title": "Per-CTA L2 Dict Reload Tax on Small MoE Slices (sm_86)",
        "evidence": "ScaleDict won +2.74..3.95% on 54 MiB microbench yet regressed -4.51..-5.60% E2E (553 MB/tok reloads).",
        "implication": "Never extrapolate single-matrix dictionary microbenches to multi-layer MoE megakernels.",
    },
    {
        "law_id": "LAW-SM86-SCATTERED-EXPERT-TLB",
        "title": "Scattered-Expert MoE Row-Buffer / TLB Law (sm_86)",
        "evidence": "Sequential expert microbenches hid -0.14..-0.29% E2E regression on 128..256 scattered experts.",
        "implication": "Always benchmark MoE kernels with randomized scattered expert IDs across >= 200 MB weights.",
    },
)


def _sanitize_ascii_dashes(text: str) -> str:
    return text.replace("\u2014", " - ").replace("\u2013", "-")


def _sanitize_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return _sanitize_ascii_dashes(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_obj(v) for v in obj]
    return obj


def _find_bad_dashes(obj: Any) -> list[str]:
    text = json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False)
    hits: list[str] = []
    for ch in BAD_DASHES:
        if ch in text:
            hits.append(f"U+{ord(ch):04X}")
    return hits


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


def _safe_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _canonical_event_payload(record: Mapping[str, Any]) -> str:
    body = {k: v for k, v in record.items() if k != "entry_hash"}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def compute_event_hash(record: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_event_payload(record).encode("utf-8")).hexdigest()


def _is_cpu_only(hardware_profile: Any, metadata: Mapping[str, Any] | None = None) -> bool:
    hp = str(hardware_profile or "").strip().lower()
    meta = metadata if isinstance(metadata, Mapping) else {}
    return ("cpu" in hp) or bool(meta.get("cpu_only", False))


def _check_event_invariants(record: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warns: list[str] = []

    ev_type = str(record.get("event_type") or "")
    ent_id = str(record.get("entity_id") or "").strip()
    if ev_type not in VALID_EVENT_TYPES:
        errors.append(f"Unsupported event_type={ev_type!r}")
    if not ent_id:
        errors.append(f"Empty entity_id for event_type={ev_type!r}")
    dash_hits = _find_bad_dashes(record)
    if dash_hits:
        errors.append(f"Forbidden Unicode dashes {dash_hits} in {ent_id}")

    payload = record.get("payload")
    if not isinstance(payload, Mapping):
        errors.append(f"Event {ent_id}: payload must be a dict")
        return errors, warns

    if ev_type == "gate.recorded":
        verdict = str(payload.get("verdict") or "").strip()
        if verdict not in ("KEPT", "VALLEY_STAGED", "REVERTED", "DISPROVEN", "IN_REVIEW", "VOID"):
            errors.append(f"Gate {ent_id}: invalid verdict={verdict!r}")
        ab_won = _safe_int(payload.get("ab_won"))
        ab_tot = _safe_int(payload.get("ab_total"))
        if ab_won is None or ab_tot is None or ab_won < 0 or ab_tot < 0 or ab_won > ab_tot:
            errors.append(f"Gate {ent_id}: invalid ab_won={ab_won!r}, ab_total={ab_tot!r}")
        if verdict in ("KEPT", "VALLEY_STAGED"):
            swap_kb = _safe_int(payload.get("vm_swap_kb"))
            if swap_kb is None or swap_kb != 0:
                errors.append(f"Gate {ent_id}: {verdict} requires vm_swap_kb == 0 (got {payload.get('vm_swap_kb')!r})")
            meta = payload.get("metadata") if isinstance(payload.get("metadata"), Mapping) else {}
            cpu_only = _is_cpu_only(payload.get("hardware_profile"), meta)
            vram = _safe_float(payload.get("peak_vram_mib"))
            unmeasured = bool(payload.get("peak_vram_unmeasured", False))
            if not cpu_only and (unmeasured or vram is None or vram <= 0.0):
                warns.append(f"Gate {ent_id} ({verdict}): peak_vram_unmeasured=True (peak_vram_mib={vram!r})")

    return errors, warns


def load_events(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            out.append(json.loads(s))
    return out


def append_event(
    path: str | Path,
    *,
    event_type: str,
    entity_id: str,
    payload: Mapping[str, Any],
    ts_utc: str = "",
    enforce_invariants: bool = True,
) -> dict[str, Any]:
    """Append one hash-chained event to `events.chained.jsonl` under exclusive flock."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.is_symlink():
        raise OSError(errno.ELOOP, "Refusing to append event store through symlink", str(p))

    clean_payload = _sanitize_obj(dict(payload))
    if event_type == "gate.recorded":
        meta = clean_payload.get("metadata") if isinstance(clean_payload.get("metadata"), Mapping) else {}
        cpu_only = _is_cpu_only(clean_payload.get("hardware_profile"), meta)
        vram = _safe_float(clean_payload.get("peak_vram_mib"))
        if vram is None or (not cpu_only and vram <= 0.0):
            if vram == 0.0 and not cpu_only:
                clean_payload["peak_vram_mib"] = None
            clean_payload["peak_vram_unmeasured"] = True
            if str(clean_payload.get("verdict") or "") in ("KEPT", "VALLEY_STAGED") and not cpu_only:
                warnings.warn(
                    f"Gate event {entity_id} recorded without measured peak VRAM (peak_vram_unmeasured=True).",
                    stacklevel=2,
                )
        else:
            clean_payload["peak_vram_unmeasured"] = bool(clean_payload.get("peak_vram_unmeasured", False))

    rec_preview: dict[str, Any] = {
        "schema_version": EVENT_SCHEMA_VERSION,
        "seq": 0,
        "ts_utc": str(ts_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
        "event_type": str(event_type),
        "entity_id": _sanitize_ascii_dashes(str(entity_id).strip()),
        "payload": clean_payload,
        "prev_hash": GENESIS_HASH,
    }
    if enforce_invariants:
        errs, _warns = _check_event_invariants(rec_preview)
        if errs:
            raise ValueError("Event invariant check failed: " + "; ".join(errs))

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

    unlink_after = False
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
                        raise ValueError(f"Corrupt event line {lineno}: missing 'entry_hash'")
                    existing.append(obj)

                rec = dict(rec_preview)
                rec["seq"] = len(existing)
                rec["prev_hash"] = str(existing[-1]["entry_hash"]) if existing else GENESIS_HASH
                if not enforce_invariants:
                    rec["payload"] = {**dict(rec["payload"]), "enforcement_bypassed": True}
                rec["entry_hash"] = compute_event_hash(rec)

                out_line = json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n"
                if raw_text and not raw_text.endswith("\n"):
                    out_line = "\n" + out_line
                f.seek(0, os.SEEK_END)
                f.write(out_line)
                f.flush()
                os.fsync(f.fileno())
                return rec
            except Exception:
                if created_here:
                    try:
                        st_fd = os.fstat(f.fileno())
                        st_p = os.lstat(str(p))
                        if st_fd.st_size == 0 and st_p.st_ino == st_fd.st_ino and st_p.st_dev == st_fd.st_dev:
                            unlink_after = True
                    except OSError:
                        pass
                raise
            finally:
                if fcntl is not None:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    finally:
        if unlink_after:
            try:
                if p.exists() and not p.is_symlink() and p.lstat().st_size == 0:
                    p.unlink()
            except OSError:
                pass


def verify_event_store(
    path: str | Path,
    *,
    must_exist: bool = True,
    min_events: int = 1,
    expect_head: str | None = None,
) -> dict[str, Any]:
    """Verify hash chain continuity, monotonic seq, invariants, and unmeasured VRAM warnings."""
    p = Path(path)
    issues: list[str] = []
    warns: list[str] = []
    counts: dict[str, int] = {}

    if not p.exists():
        if must_exist or int(min_events) > 0 or expect_head is not None:
            issues.append(f"Event store not found: {p}")
        return {
            "ok": len(issues) == 0,
            "event_count": 0,
            "head_hash": GENESIS_HASH,
            "issues": issues,
            "warnings": warns,
            "counts": counts,
        }

    try:
        raw_lines = p.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        return {
            "ok": False,
            "event_count": 0,
            "head_hash": GENESIS_HASH,
            "issues": [f"Failed reading event store {p}: {exc}"],
            "warnings": warns,
            "counts": counts,
        }

    events: list[dict[str, Any]] = []
    for lineno, raw_line in enumerate(raw_lines, start=1):
        s = raw_line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError as exc:
            issues.append(f"Line {lineno}: malformed JSON ({exc})")
            continue
        if not isinstance(obj, dict):
            issues.append(f"Line {lineno}: expected JSON object")
            continue
        events.append(obj)

    expected_prev = GENESIS_HASH
    for idx, rec in enumerate(events):
        if rec.get("seq") != idx:
            issues.append(f"Event {idx}: seq mismatch (got {rec.get('seq')!r})")
        if rec.get("prev_hash") != expected_prev:
            issues.append(f"Event {idx}: prev_hash mismatch (broken chain)")
        try:
            recomputed = compute_event_hash(rec)
        except (TypeError, ValueError) as exc:
            issues.append(f"Event {idx}: canonical hash failed ({exc})")
            recomputed = ""
        if recomputed and rec.get("entry_hash") != recomputed:
            issues.append(
                f"Event {idx}: entry_hash tampered (expected {recomputed[:12]}, got {str(rec.get('entry_hash'))[:12]})"
            )
        ev_errs, ev_warns = _check_event_invariants(rec)
        issues.extend(ev_errs)
        warns.extend(ev_warns)
        et = str(rec.get("event_type") or "unknown")
        counts[et] = counts.get(et, 0) + 1
        expected_prev = str(rec.get("entry_hash", ""))

    if len(events) < int(min_events):
        issues.append(f"Event store has {len(events)} events < min_events={int(min_events)}")

    head_hash = expected_prev if events else GENESIS_HASH
    if expect_head is not None:
        exp = str(expect_head).strip().lower()
        got = head_hash.lower()
        if not exp or (got != exp and not (len(exp) >= 10 and got.startswith(exp))):
            issues.append(f"Head hash mismatch: expected {expect_head!r}, got {head_hash!r}")

    return {
        "ok": len(issues) == 0,
        "event_count": len(events),
        "head_hash": head_hash,
        "issues": issues,
        "warnings": warns,
        "counts": counts,
    }


def _make_event_record(
    seq: int,
    prev_hash: str,
    *,
    ts_utc: str,
    event_type: str,
    entity_id: str,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "schema_version": EVENT_SCHEMA_VERSION,
        "seq": seq,
        "ts_utc": ts_utc,
        "event_type": event_type,
        "entity_id": _sanitize_ascii_dashes(entity_id),
        "payload": _sanitize_obj(dict(payload)),
        "prev_hash": prev_hash,
    }
    rec["entry_hash"] = compute_event_hash(rec)
    return rec


def import_legacy_stores(
    ledger_path: str | Path,
    backlog_path: str | Path,
    falsifications_path: str | Path,
    out_events_path: str | Path,
    *,
    laws: Sequence[Mapping[str, Any]] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Seed `events.chained.jsonl` deterministically from v1 ledger, backlog, and falsifications."""
    lp = Path(ledger_path)
    bp = Path(backlog_path)
    fp = Path(falsifications_path)
    out = Path(out_events_path)
    if out.exists() and not force:
        raise FileExistsError(f"Destination {out} exists; pass force=True to overwrite.")
    if out.is_symlink():
        raise OSError(errno.ELOOP, "Refusing to write event store through symlink", str(out))

    out.parent.mkdir(parents=True, exist_ok=True)
    events: list[dict[str, Any]] = []
    prev_hash = GENESIS_HASH
    seq = 0

    def _push(ev_type: str, entity_id: str, payload: Mapping[str, Any], ts_utc: str) -> None:
        nonlocal seq, prev_hash
        rec = _make_event_record(
            seq,
            prev_hash,
            ts_utc=ts_utc,
            event_type=ev_type,
            entity_id=entity_id,
            payload=payload,
        )
        events.append(rec)
        prev_hash = rec["entry_hash"]
        seq += 1

    seed_ts = "2026-12-10T00:00:00Z"

    # 1. Backlog metadata + slices
    n_slices = 0
    if bp.exists():
        bdata = json.loads(bp.read_text(encoding="utf-8"))
        meta_payload = {k: v for k, v in bdata.items() if k != "slices"}
        _push("backlog.meta", "orion_backlog", meta_payload, seed_ts)
        for sl in bdata.get("slices") or ():
            sid = str(sl.get("slice_id") or f"SLICE_{n_slices}")
            _push("slice.queued", sid, sl, seed_ts)
            n_slices += 1

    # 2. Falsifications registry
    n_fals = 0
    if fp.exists():
        fdata = json.loads(fp.read_text(encoding="utf-8"))
        schema_ver = str(fdata.get("schema_version") or "1.0.0")
        for ent in fdata.get("entries") or ():
            fid = str(ent.get("id") or f"FALS_{n_fals}")
            payload = {**dict(ent), "registry_schema_version": schema_ver}
            _push("falsification.added", fid, payload, seed_ts)
            n_fals += 1

    # 3. Universal Silicon Laws
    law_list = list(laws) if laws is not None else [dict(x) for x in DEFAULT_SILICON_LAWS]
    n_laws = 0
    for lw in law_list:
        lid = str(lw.get("law_id") or f"LAW_{n_laws}")
        _push("law.added", lid, lw, seed_ts)
        n_laws += 1

    # 4. Chained v1 ledger entries -> gate.recorded
    n_gates = 0
    if lp.exists():
        for raw_line in lp.read_text(encoding="utf-8").splitlines():
            s = raw_line.strip()
            if not s:
                continue
            row = json.loads(s)
            sid = str(row.get("slice_id") or f"GATE_{n_gates}")
            meta = dict(row.get("metadata") or {})
            cpu_only = _is_cpu_only(row.get("hardware_profile"), meta)
            raw_vram = _safe_float(row.get("peak_vram_mib"))
            unmeasured = (
                bool(meta.get("peak_vram_unmeasured", False))
                or (not cpu_only and (raw_vram is None or raw_vram <= 0.0))
            )
            eff_vram = None if (unmeasured and (raw_vram is None or raw_vram <= 0.0)) else raw_vram
            gate_payload = {
                "legacy_seq": row.get("seq"),
                "slice_id": sid,
                "hardware_profile": row.get("hardware_profile"),
                "target_model": row.get("target_model"),
                "hypothesis": row.get("hypothesis"),
                "kill_switch": row.get("kill_switch"),
                "verdict": row.get("verdict"),
                "ab_won": int(row.get("ab_pairs_won") or 0),
                "ab_total": int(row.get("ab_pairs_total") or 0),
                "p_perm": meta.get("p_perm"),
                "pp_delta": row.get("pp_delta_pct"),
                "tg_delta": row.get("tg_delta_pct"),
                "parity": row.get("parity_status"),
                "kld_delta": row.get("kld_delta"),
                "peak_vram_mib": eff_vram,
                "peak_vram_unmeasured": unmeasured,
                "vram_cap_mib": row.get("vram_cap_mib"),
                "vm_swap_kb": int(row.get("vm_swap_kb") or 0),
                "unit_tests_passed": row.get("unit_tests_passed"),
                "notes": row.get("notes", ""),
                "artifact_sha256": row.get("entry_hash"),
                "metadata": meta,
            }
            _push(
                "gate.recorded",
                sid,
                gate_payload,
                str(row.get("timestamp_utc") or seed_ts),
            )
            n_gates += 1

    fd, tmp_str = tempfile.mkstemp(prefix=".events_import_", suffix=".jsonl", dir=str(out.parent))
    tmp_path = Path(tmp_str)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for rec in events:
                fh.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        ver = verify_event_store(tmp_path, must_exist=True, min_events=len(events))
        if not ver["ok"]:
            raise ValueError("Imported event store failed verification: " + "; ".join(ver["issues"]))
        os.replace(tmp_path, out)
        return {
            "ok": True,
            "event_count": ver["event_count"],
            "head_hash": ver["head_hash"],
            "warnings": ver["warnings"],
            "imported": {
                "gates": n_gates,
                "slices": n_slices,
                "falsifications": n_fals,
                "laws": n_laws,
            },
        }
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def project_backlog(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Project `rooflab wave show`-compatible backlog JSON deterministically from events."""
    meta: dict[str, Any] = {
        "wave_name": "Orion Wave Backlog",
        "created_at": "",
        "updated_at": "",
        "status": "ACTIVE",
        "blocked_by": "none",
        "goal2_l2_summary": "",
        "target_repo": "",
        "source_research_report": "",
        "global_invariants": [],
    }
    slices_by_id: dict[str, dict[str, Any]] = {}
    for ev in events:
        et = str(ev.get("event_type") or "")
        ent_id = str(ev.get("entity_id") or "")
        pl = ev.get("payload") if isinstance(ev.get("payload"), Mapping) else {}
        if et == "backlog.meta":
            meta.update(dict(pl))
        elif et == "slice.queued":
            sid = str(pl.get("slice_id") or ent_id)
            slices_by_id[sid] = dict(pl)
            slices_by_id[sid]["slice_id"] = sid
        elif et == "slice.updated":
            sid = str(pl.get("slice_id") or ent_id)
            cur = slices_by_id.setdefault(sid, {"slice_id": sid})
            cur.update(dict(pl))
            cur["slice_id"] = sid

    ordered = sorted(
        slices_by_id.values(),
        key=lambda s: (int(s.get("order") or 999999), str(s.get("slice_id") or "")),
    )
    return {**meta, "slices": ordered}


def project_falsifications(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Project `known_falsifications.json`-compatible registry deterministically from events."""
    schema_ver = "1.0.0"
    by_id: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for ev in events:
        if str(ev.get("event_type") or "") != "falsification.added":
            continue
        pl = dict(ev.get("payload") or {})
        if "registry_schema_version" in pl:
            schema_ver = str(pl.pop("registry_schema_version") or schema_ver)
        fid = str(pl.get("id") or ev.get("entity_id") or "")
        pl["id"] = fid
        if fid not in by_id:
            order.append(fid)
        by_id[fid] = pl

    return {
        "schema_version": schema_ver,
        "entries": [by_id[fid] for fid in order],
    }


def project_perf_ledger_md(events: Sequence[Mapping[str, Any]]) -> str:
    """Render deterministic Markdown performance ledger (strictly zero em/en-dashes)."""
    laws: list[dict[str, Any]] = []
    gates: list[dict[str, Any]] = []
    falsifications: list[dict[str, Any]] = []
    head_hash = GENESIS_HASH

    for ev in events:
        head_hash = str(ev.get("entry_hash") or head_hash)
        et = str(ev.get("event_type") or "")
        pl = dict(ev.get("payload") or {})
        if et == "law.added":
            laws.append(pl)
        elif et == "gate.recorded":
            gates.append({"seq": ev.get("seq"), "ts_utc": ev.get("ts_utc"), "hash": str(ev.get("entry_hash") or "")[:10], **pl})
        elif et == "falsification.added":
            falsifications.append(pl)

    kept = [g for g in gates if str(g.get("verdict") or "") in ("KEPT", "VALLEY_STAGED")]
    rejected = [g for g in gates if str(g.get("verdict") or "") in ("REVERTED", "DISPROVEN")]
    backlog = project_backlog(events)

    lines: list[str] = [
        "<!-- GENERATED by rooflab.event_store; DO NOT EDIT -->",
        "# Performance & Silicon Ledger (Generated from Canonical Event Store)",
        "",
        f"- **Event Count:** `{len(events)}` | **Head Hash:** `{head_hash}`",
        "",
        "## 1. Universal Silicon Laws",
        "",
        "| ID | Law | Measured Evidence | Implication |",
        "|---|---|---|---|",
    ]
    for lw in laws:
        lines.append(
            f"| `{lw.get('law_id', '')}` | {lw.get('title', '')} | {lw.get('evidence', '')} | {lw.get('implication', '')} |"
        )

    lines.extend([
        "",
        "## 2. KEPT & VALLEY_STAGED Gates",
        "",
        "| # | Slice | Hardware | Model | Verdict | A/B | pp | tg | Parity | Peak VRAM | Swap | Kill-Switch | Hash |",
        "|---:|---|---|---|---|---|---:|---:|---|---:|---:|---|---|",
    ])
    for g in kept:
        pp_s = f"{float(g['pp_delta']):+.2f}%" if g.get("pp_delta") is not None else "n/a"
        tg_s = f"{float(g['tg_delta']):+.2f}%" if g.get("tg_delta") is not None else "n/a"
        if g.get("peak_vram_unmeasured") or g.get("peak_vram_mib") is None:
            vram_s = "unmeasured"
        else:
            vram_s = f"{float(g['peak_vram_mib']):.0f} MiB"
        lines.append(
            f"| {g.get('seq')} | `{g.get('slice_id', '')}` | `{g.get('hardware_profile', '')}` | "
            f"`{g.get('target_model', '')}` | **{g.get('verdict', '')}** | "
            f"{g.get('ab_won', 0)}/{g.get('ab_total', 0)} | {pp_s} | {tg_s} | "
            f"`{g.get('parity', '')}` | {vram_s} | {g.get('vm_swap_kb', 0)} kB | "
            f"`{g.get('kill_switch', '')}` | `{g.get('hash', '')}` |"
        )

    lines.extend([
        "",
        "## 3. REVERTED & DISPROVEN Gates (Do Not Re-Attempt)",
        "",
        "| # | Slice | Hardware | Model | Verdict | A/B | tg | Notes | Hash |",
        "|---:|---|---|---|---|---|---:|---|---|",
    ])
    for g in rejected:
        tg_s = f"{float(g['tg_delta']):+.2f}%" if g.get("tg_delta") is not None else "n/a"
        notes = str(g.get("notes") or g.get("hypothesis") or "").replace("|", "/").replace("\n", " ")[:180]
        lines.append(
            f"| {g.get('seq')} | `{g.get('slice_id', '')}` | `{g.get('hardware_profile', '')}` | "
            f"`{g.get('target_model', '')}` | **{g.get('verdict', '')}** | "
            f"{g.get('ab_won', 0)}/{g.get('ab_total', 0)} | {tg_s} | {notes} | `{g.get('hash', '')}` |"
        )

    lines.extend([
        "",
        f"## 4. Known Falsifications Registry ({len(falsifications)} Entries)",
        "",
        "| ID | Category | Title | Recommended Alternative |",
        "|---|---|---|---|",
    ])
    for f in falsifications:
        lines.append(
            f"| `{f.get('id', '')}` | `{f.get('category', '')}` | {f.get('title', '')} | {f.get('recommended_alternative', '')} |"
        )

    slices = backlog.get("slices") or []
    lines.extend([
        "",
        f"## 5. Backlog Queue ({backlog.get('wave_name', 'Active')}, {len(slices)} Slices)",
        "",
        "| Order | Slice | Target Models | Kill-Switch | Expected Gain | Status |",
        "|---:|---|---|---|---|---|",
    ])
    for sl in slices:
        tmods = ", ".join(sl.get("target_models") or [])
        lines.append(
            f"| {sl.get('order', '')} | `{sl.get('slice_id', '')}` | {tmods} | "
            f"`{sl.get('kill_switch', '')}` | {sl.get('expected_gain', '')} | `{sl.get('status', '')}` |"
        )

    lines.extend([
        "",
        f"Footer: `events={len(events)}` `gates={len(gates)}` `falsifications={len(falsifications)}` `laws={len(laws)}` `head={head_hash}`",
        "",
    ])
    out_md = _sanitize_ascii_dashes("\n".join(lines))
    return out_md


def record_gate_report_to_events(
    events_path: str | Path,
    gate_report: Mapping[str, Any],
    *,
    slice_id: str,
    model: str,
    hypothesis: str,
    kill_switch: str,
    hardware_profile: str = "auto",
    artifact_sha256: str | None = None,
    pp_delta_pct: float | None = None,
    kld_delta: float | None = None,
    unit_tests_passed: str = "",
    notes: str = "",
    metadata: Mapping[str, Any] | None = None,
    noise_floor_pct: float | None = None,
    min_delta_override_pct: float | None = None,
) -> dict[str, Any]:
    """Record a `run_oneshot_gate` report directly into `events.chained.jsonl` without forging VRAM."""
    stats = gate_report.get("stats") if isinstance(gate_report.get("stats"), Mapping) else {}
    n_pairs = int(gate_report.get("pairs_executed") or stats.get("n_pairs") or 0)
    wins = int(stats.get("wins") or 0)
    p_perm = _safe_float(stats.get("perm_p_two_sided"))
    tg_delta = _safe_float(stats.get("mean_delta_pct"))
    ci_lo = _safe_float(stats.get("t_ci95_low_pct"))
    ci_hi = _safe_float(stats.get("t_ci95_high_pct"))
    parity_status = str(gate_report.get("parity_status") or "NOT_RUN")
    parity_checked = bool(gate_report.get("parity_checked", False))
    parity_ok = bool(gate_report.get("parity_exact", False)) if parity_checked else True
    swap_kb = int(gate_report.get("max_swap_delta_kb") or 0)
    majflt_delta = int(gate_report.get("max_majflt_delta") or 0)
    vram_cap_mib = _safe_float(gate_report.get("vram_cap_mib"))

    warm_info = gate_report.get("warmup") if isinstance(gate_report.get("warmup"), Mapping) else {}
    warmup_executed = bool(warm_info.get("executed", False))
    eff_noise_floor = noise_floor_pct if noise_floor_pct is not None else _safe_float(gate_report.get("noise_floor_pct"))

    meta_dict = dict(metadata or {})
    cpu_only = _is_cpu_only(hardware_profile, meta_dict)

    # Never fabricate peak_vram_mib = 0 when telemetry was not captured.
    saw_vram = bool(gate_report.get("vram_telemetry_seen", False))
    raw_vram = _safe_float(gate_report.get("peak_vram_mib"))
    if not saw_vram or raw_vram is None or (not cpu_only and raw_vram <= 0.0):
        peak_vram_mib: float | None = None
        peak_vram_unmeasured = True
    else:
        peak_vram_mib = round(raw_vram, 1)
        peak_vram_unmeasured = False

    stat_verdict = str(stats.get("stat_verdict") or "")
    pos_bias = gate_report.get("position_bias") if isinstance(gate_report.get("position_bias"), Mapping) else {}
    pos_contam = bool(pos_bias.get("schedule_imbalance_contaminated", False))
    drift_warn = bool(stats.get("drift_warning", False))
    tel_corr = stats.get("telemetry_correlation") if isinstance(stats.get("telemetry_correlation"), Mapping) else {}
    confound_warn = bool(tel_corr.get("confound_warning", False)) or (stat_verdict == "VOID_CONFOUND")

    ev_res = evaluate_gate_verdict(
        n_pairs=n_pairs,
        mean_delta_pct=tg_delta,
        p_perm=p_perm,
        ci_low_pct=ci_lo,
        ci_high_pct=ci_hi,
        noise_floor_pct=eff_noise_floor,
        confound_warning=confound_warn,
        drift_warning=drift_warn,
        position_bias_contaminated=pos_contam,
        parity_ok=parity_ok,
        kld_delta=kld_delta,
        vmswap_kb=swap_kb,
        majflt_delta=majflt_delta,
        warmup_executed=warmup_executed,
        policy=DEFAULT_GATE_POLICY,
        min_delta_override_pct=min_delta_override_pct,
    )

    gate_passed = bool(gate_report.get("gate_passed", False))
    if gate_passed and ev_res.passed and not gate_report.get("failure_reasons"):
        verdict = "KEPT"
    elif ev_res.verdict in ("VOID_CONFOUND", "DRIFT_CONTAMINATED"):
        verdict = "VOID"
    elif ev_res.verdict in ("STAT_REGRESSION", "PARITY_FAIL"):
        verdict = "DISPROVEN"
    elif ev_res.falsifiable:
        verdict = "DISPROVEN"
    else:
        verdict = "REVERTED"

    art_sha = artifact_sha256
    if not art_sha:
        canon = json.dumps(_sanitize_obj(dict(gate_report)), sort_keys=True, separators=(",", ":"), allow_nan=False)
        art_sha = hashlib.sha256(canon.encode("utf-8")).hexdigest()

    if peak_vram_unmeasured and verdict == "KEPT" and not cpu_only:
        warnings.warn(
            f"record_gate_report_to_events({slice_id}): VRAM telemetry missing; recorded peak_vram_mib=None, peak_vram_unmeasured=True.",
            stacklevel=2,
        )

    payload: dict[str, Any] = {
        "slice_id": slice_id,
        "hardware_profile": hardware_profile,
        "target_model": model,
        "hypothesis": hypothesis,
        "kill_switch": kill_switch,
        "verdict": verdict,
        "ab_won": wins,
        "ab_total": n_pairs,
        "p_perm": p_perm,
        "pp_delta": pp_delta_pct,
        "tg_delta": tg_delta,
        "parity": parity_status,
        "kld_delta": kld_delta,
        "peak_vram_mib": peak_vram_mib,
        "peak_vram_unmeasured": peak_vram_unmeasured,
        "vram_cap_mib": vram_cap_mib,
        "vm_swap_kb": swap_kb,
        "unit_tests_passed": unit_tests_passed,
        "notes": notes or "; ".join(gate_report.get("failure_reasons") or ()) or str(stats.get("summary_line") or ""),
        "artifact_sha256": art_sha,
        "policy_verdict": ev_res.to_dict(),
        "metadata": meta_dict,
    }
    return append_event(
        events_path,
        event_type="gate.recorded",
        entity_id=slice_id,
        payload=payload,
        enforce_invariants=True,
    )
