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

import json
import math
import re
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

FALSIFICATION_SCHEMA_VERSION = "1.0.0"
CALIBRATION_SCHEMA_VERSION = "1.0.0"

_DEFAULT_JSON_PATH = Path(__file__).with_name("known_falsifications.json")

_BUILTIN_FALLBACK_ENTRIES: tuple[dict[str, Any], ...] = (
    {
        "id": "FALS-ENTROPY-GGUF-Q4Q5",
        "category": "weight_compression",
        "status": "DISPROVEN",
        "title": "Lossless GPU entropy compression of Q4/Q5 GGUF weights",
        "match_keywords": ["weight_entropy", "huffman_q4", "ans_q4", "zstd_weights"],
        "trigger_rules": {"max_realistic_saving_pct": 20.0},
        "measured_evidence": "<4% realistic GPU saving on Q4/Q5 GGUFs vs >=20% threshold.",
        "recommended_alternative": "Use Speculative Decoding (MTP/DFlash/N-gram) or Megakernel fusion.",
    },
    {
        "id": "FALS-DENSE-LAYERSKIP-SPEC",
        "category": "speculative_decoding",
        "status": "DISPROVEN",
        "title": "Training-free Dense layer-skip or LoopSpec self-speculation",
        "match_keywords": ["layer_skip", "early_exit_spec", "loopspec", "w7_loopspec"],
        "measured_evidence": "Pretrained Dense layer-skip and LoopSpec yield <1.0x decode.",
        "recommended_alternative": "Use MTP/DFlash/N-gram or offline-merged domain LoRA drafters.",
    },
    {
        "id": "FALS-RUNTIME-LORA-DRAFT",
        "category": "speculative_decoding",
        "status": "DISPROVEN",
        "title": "Runtime --lora-draft evaluation on latency-sensitive decode",
        "match_flags": ["--lora-draft"],
        "match_keywords": ["lora_draft", "runtime_lora_draft"],
        "measured_evidence": "Adds -14% to -18% decode tax vs offline merge.",
        "recommended_alternative": "Merge LoRA weights offline via llama-export-lora (0.000 ms tax).",
    },
    {
        "id": "FALS-KV-Q4_0-QUALITY",
        "category": "kv_cache",
        "status": "DISPROVEN",
        "title": "Unqualified q4_0 KV cache quantization for zero-loss serving",
        "match_kv_dtypes": ["q4_0", "q4_1"],
        "match_keywords": ["kv_q4_0", "cache_type_q4_0"],
        "measured_evidence": "q4_0 KV degrades NoLiMa accuracy by -4.2 pp.",
        "recommended_alternative": "Use f16 or benchmarked q8_0 KV cache.",
    },
    {
        "id": "FALS-L2-PROBE-LDG-POISON",
        "category": "cuda_microbench",
        "status": "DISPROVEN",
        "title": "Measuring L2 cache bandwidth using __ldg() read-only loads",
        "match_keywords": ["l2_probe_ldg", "__ldg"],
        "measured_evidence": "__ldg() hits L1 cache (~7.7 TB/s) and masks true L2 bandwidth.",
        "recommended_alternative": "Measure __ldg (L1+L2), __ldcg (L2-only), and __ldcs (VRAM) separately.",
    },
    {
        "id": "FALS-MOE-1ULP-PARITY-FAIL",
        "category": "verification",
        "status": "DISPROVEN",
        "title": "Strict token-only parity rejection on benign 1-ULP MoE near-tie flips",
        "match_keywords": ["strict_token_only_moe_parity", "ignore_neartie_router_flip"],
        "measured_evidence": "Near-tie (<1e-5) router flips can show |Delta PPL| <= 0.005.",
        "recommended_alternative": "Use 3-stage MoE-aware parity-gate routing near-ties to |Delta PPL|.",
    },
)


def _clean_ascii(text: Any) -> str:
    s = str(text).replace("\u2014", "-").replace("\u2013", "-")
    s = re.sub(r"[\x00-\x1f\x7f]+", " ", s)
    return s.encode("ascii", errors="replace").decode("ascii").strip()


def load_falsification_registry(path: str | Path | None = None) -> dict[str, Any]:
    """Load machine-readable falsification registry (with package fallback if absent)."""
    target = Path(path) if path is not None else _DEFAULT_JSON_PATH
    if target.is_file():
        data = json.loads(target.read_text(encoding="utf-8"))
        entries = list(data.get("entries") or ())
        schema = str(data.get("schema_version") or FALSIFICATION_SCHEMA_VERSION)
        src = str(target.name)
    else:
        entries = [dict(e) for e in _BUILTIN_FALLBACK_ENTRIES]
        schema = FALSIFICATION_SCHEMA_VERSION
        src = "builtin_fallback"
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
        if entry.get("id") == "FALS-ENTROPY-GGUF-Q4Q5" and realistic_entropy_saving_pct is not None:
            sav = float(realistic_entropy_saving_pct)
            if math.isfinite(sav) and sav < 20.0:
                reasons.append(f"realistic_entropy_saving_pct={sav:.2f}%<20%")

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
        for r in sub:
            pred = float(r["predicted_us"])
            meas = float(r["measured_us"])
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
        lines.append(_row(f"ORION FALSIFICATION REGISTRY ({len(registry_entries)} disproven paths)"))
        lines.append(bar)
        for ent in registry_entries:
            lines.append(_row(f"[{ent.get('id')}] ({ent.get('category')}) {ent.get('title')}"))
            lines.append(_row(f"  Alt: {ent.get('recommended_alternative')}"))
    else:
        verdict = report.get("verdict", "CLEAR")
        lines.append(
            _row(
                f"ORION FALSIFICATION GUARD | {verdict} "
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
        _row(f"ORION ROOFLINE CALIBRATION LEDGER | n={n}"),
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
