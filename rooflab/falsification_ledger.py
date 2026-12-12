"""Falsification Registry Advisor & Roofline Calibration MAPE Ledger.

Provides:
  1. Machine-readable registry of empirically disproven inference paths
     (`known_falsifications.json`) with deterministic pre-flight guard checks.
  2. JSONL Prediction Calibration Ledger recording `predicted_us vs measured_us`
     pairs with MAPE / median APE / bias statistics for self-calibrating
     roofline accuracy across hardware profiles and operations.

Pure Python >= 3.10 standard library (zero external dependencies, zero PII).
"""

from __future__ import annotations

import importlib.resources
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

FALSIFICATION_SCHEMA_VERSION = "1.0.0"
CALIBRATION_SCHEMA_VERSION = "1.0.0"

_DEFAULT_JSON_PATH = Path(__file__).with_name("known_falsifications.json")


def _read_packaged_falsification_payload() -> tuple[dict[str, Any], str]:
    """Load the single canonical packaged known_falsifications.json (zero hardcoded drift)."""
    if _DEFAULT_JSON_PATH.is_file():
        return json.loads(_DEFAULT_JSON_PATH.read_text(encoding="utf-8")), str(_DEFAULT_JSON_PATH.name)
    try:
        res = importlib.resources.files("rooflab").joinpath("known_falsifications.json")
        if res.is_file():
            return json.loads(res.read_text(encoding="utf-8")), "known_falsifications.json"
    except Exception:
        pass
    raise FileNotFoundError(
        "Canonical packaged rooflab/known_falsifications.json is missing; "
        "verify package data installation."
    )


# Backwards-compatible read-only view backed directly by known_falsifications.json (zero drift).
_BUILTIN_FALLBACK_ENTRIES: tuple[dict[str, Any], ...] = tuple(
    dict(e) for e in (_read_packaged_falsification_payload()[0].get("entries") or ())
)


def _clean_ascii(text: Any) -> str:
    s = str(text).replace("\u2014", "-").replace("\u2013", "-")
    s = re.sub(r"[\x00-\x1f\x7f]+", " ", s)
    return s.encode("ascii", errors="replace").decode("ascii").strip()


def load_falsification_registry(path: str | Path | None = None) -> dict[str, Any]:
    """Load machine-readable falsification registry from canonical packaged JSON or explicit path."""
    if path is not None:
        target = Path(path)
        if not target.is_file():
            raise FileNotFoundError(f"Falsification registry not found: {target}")
        data = json.loads(target.read_text(encoding="utf-8"))
        src = str(target.name)
    else:
        data, src = _read_packaged_falsification_payload()
    entries = [dict(e) for e in (data.get("entries") or ())]
    schema = str(data.get("schema_version") or FALSIFICATION_SCHEMA_VERSION)
    return {
        "schema_version": schema,
        "source": src,
        "count": len(entries),
        "entries": entries,
    }


def check_known_falsifications(
    *,
    flags: Sequence[str] | None = None,
    kv_dtype: str | None = None,
    cache_op: str | None = None,
    proposal_text: str | None = None,
    realistic_entropy_saving_pct: float | None = None,
    speedup: float | None = None,
    category: str | None = None,
    registry_path: str | Path | None = None,
) -> dict[str, Any]:
    """Screen proposed flags/config/hypothesis against known disproven optimizations."""
    reg = load_falsification_registry(registry_path)
    entries = list(reg["entries"])
    if category:
        entries = [e for e in entries if str(e.get("category") or "").lower() == category.lower()]

    flag_tokens = [str(f).strip().lower() for f in (flags or ()) if str(f).strip()]
    flag_blob = " ".join(flag_tokens)
    prop_low = str(proposal_text or "").lower()
    kv_low = str(kv_dtype or "").strip().lower()
    op_low = str(cache_op or "").strip().lower()

    combined_blob = " ".join(part for part in (prop_low, flag_blob, op_low) if part)
    matched: list[dict[str, Any]] = []
    for entry in entries:
        reasons: list[str] = []
        for mflag in entry.get("match_flags") or ():
            mf = str(mflag).lower()
            if mf in flag_tokens or mf in flag_blob or (mf and mf in prop_low):
                reasons.append(f"flag={mflag}")
        for mkv in entry.get("match_kv_dtypes") or ():
            if kv_low and kv_low == str(mkv).lower():
                reasons.append(f"kv_dtype={mkv}")
        for mkw in entry.get("match_keywords") or ():
            kw = str(mkw).lower()
            if kw and (kw in prop_low or kw in flag_blob or (op_low and kw in op_low)):
                reasons.append(f"keyword={mkw}")
        for kw_group in entry.get("match_all_keywords") or ():
            terms = [str(t).strip().lower() for t in kw_group if str(t).strip()]
            if terms and combined_blob and all(t in combined_blob for t in terms):
                reasons.append("keywords=" + "+".join(terms))
        rules = entry.get("trigger_rules") if isinstance(entry.get("trigger_rules"), Mapping) else {}
        if "max_realistic_saving_pct" in rules and realistic_entropy_saving_pct is not None:
            thresh = float(rules["max_realistic_saving_pct"])
            sav = float(realistic_entropy_saving_pct)
            if math.isfinite(sav) and math.isfinite(thresh) and sav < thresh:
                reasons.append(f"realistic_entropy_saving_pct={sav:.2f}%<{thresh:.1f}%")
        if "speedup_lt" in rules and speedup is not None:
            sp_thresh = float(rules["speedup_lt"])
            sp_val = float(speedup)
            if math.isfinite(sp_val) and math.isfinite(sp_thresh) and sp_val < sp_thresh:
                reasons.append(f"speedup={sp_val:.3f}<{sp_thresh:.2f}")

        if reasons:
            matched.append(
                {
                    "id": entry["id"],
                    "category": entry.get("category"),
                    "title": entry.get("title"),
                    "trigger_reasons": sorted(set(reasons)),
                    "measured_evidence": entry.get("measured_evidence"),
                    "recommended_alternative": entry.get("recommended_alternative"),
                }
            )

    return {
        "schema_version": FALSIFICATION_SCHEMA_VERSION,
        "registry_count": reg["count"],
        "verdict": "DISPROVEN_WARNING" if matched else "CLEAR",
        "flagged_count": len(matched),
        "matches": matched,
    }


def append_calibration_entry(
    ledger_path: str | Path,
    *,
    model_name: str,
    predicted_us: float,
    measured_us: float,
    quant: str = "Q4_0",
    hardware_profile: str = "generic",
    operation: str = "decode_step",
    batch_size: int = 1,
    notes: str = "",
) -> dict[str, Any]:
    """Append a single predicted_us vs measured_us roofline calibration record as JSONL."""
    pred = float(predicted_us)
    meas = float(measured_us)
    if not (math.isfinite(pred) and math.isfinite(meas)) or pred <= 0.0 or meas <= 0.0:
        raise ValueError("predicted_us and measured_us must be finite positive numbers")

    abs_err_us = abs(pred - meas)
    ape_pct = (abs_err_us / meas) * 100.0
    signed_err_pct = ((pred - meas) / meas) * 100.0

    rec = {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_name": _clean_ascii(model_name),
        "quant": _clean_ascii(quant),
        "hardware_profile": _clean_ascii(hardware_profile),
        "operation": _clean_ascii(operation),
        "batch_size": max(1, int(batch_size)),
        "predicted_us": round(pred, 4),
        "measured_us": round(meas, 4),
        "abs_error_us": round(abs_err_us, 4),
        "ape_pct": round(ape_pct, 4),
        "signed_error_pct": round(signed_err_pct, 4),
        "notes": _clean_ascii(notes),
    }

    p = Path(ledger_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(rec, allow_nan=False) + "\n"
    with p.open("a", encoding="utf-8") as fh:
        fh.write(line)
    return rec


def load_calibration_entries(ledger_path: str | Path) -> list[dict[str, Any]]:
    """Load all finite records from a JSONL roofline calibration ledger."""
    p = Path(ledger_path)
    if not p.is_file():
        return []
    out: list[dict[str, Any]] = []
    for lineno, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        s = raw.strip()
        if not s:
            continue
        obj = json.loads(s)
        if not isinstance(obj, dict):
            raise ValueError(f"Line {lineno} in calibration ledger is not a JSON object")
        pred = float(obj["predicted_us"])
        meas = float(obj["measured_us"])
        if not (math.isfinite(pred) and math.isfinite(meas)) or pred <= 0.0 or meas <= 0.0:
            raise ValueError(f"Line {lineno} has non-finite or non-positive us value")
        out.append(obj)
    return out


def summarize_calibration_ledger(records_or_path: str | Path | Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute global & grouped MAPE, median APE, signed bias, and scale correction factor."""
    if isinstance(records_or_path, (str, Path)):
        rows = load_calibration_entries(records_or_path)
    else:
        rows = [dict(r) for r in records_or_path]

    if not rows:
        return {
            "schema_version": CALIBRATION_SCHEMA_VERSION,
            "n_entries": 0,
            "mape_pct": None,
            "median_ape_pct": None,
            "max_ape_pct": None,
            "signed_bias_pct": None,
            "calibration_scale_factor": 1.0,
            "by_hardware": {},
            "by_operation": {},
        }

    def _agg(sub: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        apes: list[float] = []
        signed: list[float] = []
        sum_pred = 0.0
        sum_meas = 0.0
        for idx, r in enumerate(sub):
            if isinstance(r.get("predicted_us"), bool) or isinstance(r.get("measured_us"), bool):
                raise ValueError(f"Calibration entry {idx} timings must be numeric, not bool")
            pred = float(r["predicted_us"])
            meas = float(r["measured_us"])
            if not (math.isfinite(pred) and math.isfinite(meas)) or pred <= 0.0 or meas <= 0.0:
                raise ValueError(
                    f"Calibration entry {idx} predicted_us ({pred!r}) and measured_us ({meas!r}) must be finite and > 0"
                )
            apes.append(abs(pred - meas) / meas * 100.0)
            signed.append((pred - meas) / meas * 100.0)
            sum_pred += pred
            sum_meas += meas
        apes_sorted = sorted(apes)
        n = len(apes_sorted)
        med = apes_sorted[n // 2] if (n % 2 == 1) else 0.5 * (apes_sorted[n // 2 - 1] + apes_sorted[n // 2])
        return {
            "n_entries": n,
            "mape_pct": round(sum(apes) / float(n), 3),
            "median_ape_pct": round(med, 3),
            "max_ape_pct": round(max(apes), 3),
            "signed_bias_pct": round(sum(signed) / float(n), 3),
            "calibration_scale_factor": round(sum_meas / max(1e-9, sum_pred), 5),
        }

    by_hw: dict[str, list[dict[str, Any]]] = {}
    by_op: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        hw = str(r.get("hardware_profile") or "generic")
        op = str(r.get("operation") or "decode_step")
        by_hw.setdefault(hw, []).append(r)
        by_op.setdefault(op, []).append(r)

    top = _agg(rows)
    return {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        **top,
        "by_hardware": {k: _agg(v) for k, v in sorted(by_hw.items())},
        "by_operation": {k: _agg(v) for k, v in sorted(by_op.items())},
    }


def render_falsifications_ascii(
    report: Mapping[str, Any],
    *,
    registry_entries: Sequence[Mapping[str, Any]] | None = None,
    max_width: int = 78,
) -> str:
    """Render concise pure-ASCII Falsification Registry or Check table (<= 78 cols)."""
    w = max(64, min(78, int(max_width)))
    inner = w - 4
    bar = "+" + "-" * (w - 2) + "+"

    def _row(txt: str) -> str:
        c = _clean_ascii(txt)
        if len(c) > inner:
            c = c[: inner - 3] + "..."
        return f"| {c:<{inner}} |"

    lines = [bar]
    if registry_entries is not None:
        lines.append(_row(f"ROOFLAB FALSIFICATION REGISTRY ({len(registry_entries)} disproven paths)"))
        lines.append(bar)
        for ent in registry_entries:
            lines.append(_row(f"[{ent.get('id')}] ({ent.get('category')}) {ent.get('title')}"))
            lines.append(_row(f"  Alt: {ent.get('recommended_alternative')}"))
    else:
        verdict = report.get("verdict", "CLEAR")
        lines.append(
            _row(
                f"ROOFLAB FALSIFICATION GUARD | {verdict} "
                f"({report.get('flagged_count', 0)} match(es) / {report.get('registry_count', 0)} rules)"
            )
        )
        lines.append(bar)
        for m in report.get("matches") or ():
            lines.append(_row(f"[DISPROVEN] {m.get('id')}: {m.get('title')}"))
            lines.append(_row(f"  Trigger: {', '.join(m.get('trigger_reasons') or ())}"))
            lines.append(_row(f"  Alt: {m.get('recommended_alternative')}"))
        if not (report.get("matches") or ()):
            lines.append(_row("No disproven optimizations triggered by proposed settings."))
    lines.append(bar)
    return "\n".join(lines) + "\n"


def render_calibration_ascii(summary: Mapping[str, Any], *, max_width: int = 78) -> str:
    """Render concise pure-ASCII Calibration Ledger MAPE summary (<= 78 cols)."""
    w = max(64, min(78, int(max_width)))
    inner = w - 4
    bar = "+" + "-" * (w - 2) + "+"

    def _row(txt: str) -> str:
        c = _clean_ascii(txt)
        if len(c) > inner:
            c = c[: inner - 3] + "..."
        return f"| {c:<{inner}} |"

    n = int(summary.get("n_entries") or 0)
    lines = [
        bar,
        _row(f"ROOFLAB ROOFLINE CALIBRATION LEDGER | n={n}"),
        bar,
    ]
    if n == 0:
        lines.append(_row("No calibration entries recorded yet."))
    else:
        lines.append(
            _row(
                f"MAPE={summary.get('mape_pct')}% | MedianAPE={summary.get('median_ape_pct')}% "
                f"| Bias={summary.get('signed_bias_pct')}% | Scale={summary.get('calibration_scale_factor')}"
            )
        )
        by_hw = summary.get("by_hardware") or {}
        if by_hw:
            lines.append(bar)
            for hw, st in by_hw.items():
                lines.append(
                    _row(
                        f"HW {hw[:18]:<18} n={st['n_entries']:<3} "
                        f"MAPE={st['mape_pct']:>6.2f}% bias={st['signed_bias_pct']:>+6.2f}% "
                        f"scale={st['calibration_scale_factor']:.4f}"
                    )
                )
    lines.append(bar)
    return "\n".join(lines) + "\n"
