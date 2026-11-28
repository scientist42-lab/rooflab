"""Frozen Hold-Out Evaluation Harness with Cryptographic Split Locking.

Prevents garden-of-forking-paths leakage (Gelman & Loken 2014), benchmarking crimes
(van der Kouwe et al., EuroS&P 2019), and NIS double-dipping (Chen et al., FUSION 2018):
  - Locks ground-truth hold-out datasets via deterministic order-invariant SHA-256 digests
    (`compute_split_digest`) that exclude model predictions so the same lock verifies
    across model revisions while catching any dropped, altered, or mixed calibration rows.
  - Enforces strict calibration-vs-holdout disjointness (`assert_disjoint_splits`).
  - Evaluates Tofallis (2015) Log-Accuracy Ratio + Hoefler & Belli (SC15) GeoMean,
    Hyndman & Koehler (2006) MAPE / Median APE / Max APE / sMAPE / MASE, and
    Bar-Shalom NIS with Wilson-Hilferty (1931) cube-root z_WH consistency gating.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from .stats_gate import _chi2_sf


@dataclass(frozen=True)
class HoldoutRecord:
    record_id: str
    hardware: str
    model: str
    quant: str
    batch_size: int
    observed_ms: float
    predicted_ms: float
    pred_std_ms: float | None = None
    split: str = "holdout"
    metadata: dict[str, Any] = field(default_factory=dict)


def _normalize_record(rec: HoldoutRecord | Mapping[str, Any]) -> HoldoutRecord:
    if isinstance(rec, HoldoutRecord):
        out = rec
    elif isinstance(rec, Mapping):
        out = HoldoutRecord(
            record_id=str(rec["record_id"]),
            hardware=str(rec["hardware"]),
            model=str(rec["model"]),
            quant=str(rec["quant"]),
            batch_size=int(rec["batch_size"]),
            observed_ms=float(rec["observed_ms"]),
            predicted_ms=float(rec["predicted_ms"]),
            pred_std_ms=(float(rec["pred_std_ms"]) if rec.get("pred_std_ms") is not None else None),
            split=str(rec.get("split", "holdout")),
            metadata=dict(rec.get("metadata") or {}),
        )
    else:
        raise TypeError(f"Unsupported record type: {type(rec).__name__}")

    if not math.isfinite(out.observed_ms) or out.observed_ms <= 0.0:
        raise ValueError(f"Record {out.record_id!r} observed_ms must be finite and > 0")
    if not math.isfinite(out.predicted_ms) or out.predicted_ms <= 0.0:
        raise ValueError(f"Record {out.record_id!r} predicted_ms must be finite and > 0")
    if out.pred_std_ms is not None and (not math.isfinite(out.pred_std_ms) or out.pred_std_ms <= 0.0):
        raise ValueError(f"Record {out.record_id!r} pred_std_ms must be finite and > 0 when set")
    return out


def _canonical_key(r: HoldoutRecord) -> tuple[str, str, str, str, int]:
    return (r.record_id, r.hardware, r.model, r.quant, int(r.batch_size))


def _physical_signature(r: HoldoutRecord) -> tuple[str, str, str, int, float]:
    return (r.hardware, r.model, r.quant, int(r.batch_size), round(r.observed_ms, 6))


def _check_unique_ids(recs: Sequence[HoldoutRecord], context: str) -> None:
    seen: set[str] = set()
    dups: list[str] = []
    for r in recs:
        if r.record_id in seen:
            dups.append(r.record_id)
        seen.add(r.record_id)
    if dups:
        raise ValueError(f"Duplicate record_id(s) in {context}: {sorted(set(dups))}")


def compute_split_digest(
    records: Sequence[HoldoutRecord | Mapping[str, Any]],
    *,
    split_name: str | None = "holdout",
) -> str:
    """Compute a deterministic, order-invariant SHA-256 fingerprint of frozen ground-truth records.

    Hashes immutable sample identity and observed_ms (deliberately excluding predicted_ms)
    so the same frozen lock verifies across candidate model iterations.
    """
    norm = sorted((_normalize_record(r) for r in records), key=_canonical_key)
    if not norm:
        raise ValueError("Cannot compute split digest on empty record sequence")
    _check_unique_ids(norm, "compute_split_digest")
    rows = []
    for r in norm:
        if split_name is not None and r.split != split_name:
            raise ValueError(f"Split mismatch for {r.record_id!r}: expected {split_name!r}, got {r.split!r}")
        rows.append({
            "record_id": r.record_id,
            "hardware": r.hardware,
            "model": r.model,
            "quant": r.quant,
            "batch_size": r.batch_size,
            "observed_ms": round(r.observed_ms, 6),
            "split": r.split,
        })
    payload = json.dumps({"split_name": split_name or "any", "records": rows}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_prediction_digest(records: Sequence[HoldoutRecord | Mapping[str, Any]]) -> str:
    """Compute a SHA-256 digest over model predictions for provenance auditing."""
    norm = sorted((_normalize_record(r) for r in records), key=_canonical_key)
    if not norm:
        raise ValueError("Cannot compute prediction digest on empty record sequence")
    _check_unique_ids(norm, "compute_prediction_digest")
    rows = [
        {
            "record_id": r.record_id,
            "predicted_ms": round(r.predicted_ms, 6),
            "pred_std_ms": round(r.pred_std_ms, 6) if r.pred_std_ms is not None else None,
        }
        for r in norm
    ]
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verify_frozen_lock(
    records: Sequence[HoldoutRecord | Mapping[str, Any]],
    expected_digest: str,
    *,
    split_name: str | None = "holdout",
    strict: bool = True,
) -> dict[str, Any]:
    """Verify records match a previously frozen SHA-256 split digest."""
    actual = compute_split_digest(records, split_name=split_name)
    locked = actual == str(expected_digest).strip().lower()
    if strict and not locked:
        raise ValueError(
            f"HOLDOUT_DIGEST_MISMATCH: expected {expected_digest!r}, got {actual!r} for split {split_name!r}"
        )
    return {
        "locked": locked,
        "split_name": split_name,
        "expected_digest": str(expected_digest).strip().lower(),
        "actual_digest": actual,
    }


def assert_disjoint_splits(
    calibration_records: Sequence[HoldoutRecord | Mapping[str, Any]],
    holdout_records: Sequence[HoldoutRecord | Mapping[str, Any]],
) -> dict[str, Any]:
    """Enforce zero record_id, physical-sample, or split-label leakage between calibration and hold-out."""
    cal = [_normalize_record(r) for r in calibration_records]
    hold = [_normalize_record(r) for r in holdout_records]
    _check_unique_ids(cal, "calibration_records")
    _check_unique_ids(hold, "holdout_records")

    cal_ids = {r.record_id for r in cal}
    hold_ids = {r.record_id for r in hold}
    id_overlap = sorted(cal_ids & hold_ids)
    if id_overlap:
        raise ValueError(f"HOLDOUT_CONTAMINATION: overlapping record_ids={id_overlap}")

    cal_sigs = {_physical_signature(r) for r in cal}
    hold_sigs = {_physical_signature(r) for r in hold}
    sig_overlap = sorted(cal_sigs & hold_sigs)
    if sig_overlap:
        raise ValueError(f"HOLDOUT_CONTAMINATION: overlapping physical samples={sig_overlap[:5]}")

    bad_hold_labels = [r.record_id for r in hold if r.split in ("calibration", "train")]
    if bad_hold_labels:
        raise ValueError(f"HOLDOUT_CONTAMINATION: calibration/train-labeled rows inside holdout={bad_hold_labels}")
    bad_cal_labels = [r.record_id for r in cal if r.split == "holdout"]
    if bad_cal_labels:
        raise ValueError(f"HOLDOUT_CONTAMINATION: holdout-labeled rows inside calibration={bad_cal_labels}")

    return {
        "disjoint": True,
        "n_calibration": len(cal),
        "n_holdout": len(hold),
        "overlap_count": 0,
    }


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _wilson_hilferty_z(nis: float, df: int) -> float:
    if df <= 0:
        return 0.0
    k = float(df)
    ratio = max(0.0, nis / k)
    mean_c = 1.0 - 2.0 / (9.0 * k)
    sd_c = math.sqrt(2.0 / (9.0 * k))
    return ((ratio ** (1.0 / 3.0)) - mean_c) / sd_c


def _summarize_slice(
    recs: list[HoldoutRecord],
    *,
    naive_scale_ms: float | None,
    rel_sigma_default: float,
) -> dict[str, Any]:
    n = len(recs)
    obs = [r.observed_ms for r in recs]
    pred = [r.predicted_ms for r in recs]

    log_ratios = [math.log(p / o) for p, o in zip(pred, obs)]
    abs_log_ratios = sorted(abs(lr) for lr in log_ratios)
    mean_lr = sum(log_ratios) / n
    geomean_ratio = math.exp(mean_lr)
    signed_bias_pct = 100.0 * (geomean_ratio - 1.0)
    median_abs_lr = float(statistics.median(abs_log_ratios))
    p90_abs_lr = _percentile(abs_log_ratios, 0.90)
    rms_lr = math.sqrt(sum(lr * lr for lr in log_ratios) / n)
    median_log_acc_pct = 100.0 * (math.exp(median_abs_lr) - 1.0)

    abs_errs = [abs(p - o) for p, o in zip(pred, obs)]
    apes = [100.0 * abs(p - o) / o for p, o in zip(pred, obs)]
    smapes = [200.0 * abs(p - o) / (o + p) for p, o in zip(pred, obs)]
    mae_ms = sum(abs_errs) / n
    mape_pct = sum(apes) / n
    median_ape_pct = float(statistics.median(apes))
    max_ape_pct = max(apes)
    smape_pct = sum(smapes) / n

    scale = naive_scale_ms
    if scale is None and n >= 2:
        med = float(statistics.median(obs))
        mad = sum(abs(x - med) for x in obs) / float(n)
        scale = mad if mad > 0.0 else None
    mase = round(mae_ms / scale, 4) if (scale is not None and scale > 0.0) else None

    nis_terms: list[float] = []
    used_default_sigma = False
    for r in recs:
        if r.pred_std_ms is not None:
            sig = r.pred_std_ms
        else:
            sig = max(1e-6, rel_sigma_default * r.observed_ms)
            used_default_sigma = True
        nis_terms.append(((r.predicted_ms - r.observed_ms) / sig) ** 2)
    nis = sum(nis_terms)
    z_wh = _wilson_hilferty_z(nis, n)
    p_nis_upper = _chi2_sf(nis, n)
    nis_95_pass = bool(0.025 <= p_nis_upper <= 0.975)

    return {
        "n_records": n,
        "mean_log_ratio": round(mean_lr, 6),
        "geomean_ratio": round(geomean_ratio, 6),
        "signed_bias_pct": round(signed_bias_pct, 3),
        "median_abs_log_ratio": round(median_abs_lr, 6),
        "p90_abs_log_ratio": round(p90_abs_lr, 6),
        "rms_log_ratio": round(rms_lr, 6),
        "median_log_acc_pct": round(median_log_acc_pct, 3),
        "underpredict_bias_flag": bool(mean_lr < -0.05),
        "mae_ms": round(mae_ms, 4),
        "mape_pct": round(mape_pct, 3),
        "median_ape_pct": round(median_ape_pct, 3),
        "max_ape_pct": round(max_ape_pct, 3),
        "smape_pct": round(smape_pct, 3),
        "mase": mase,
        "nis": round(nis, 4),
        "nis_df": n,
        "mean_nis": round(nis / n, 4),
        "z_wh": round(z_wh, 4),
        "nis_p_upper": round(p_nis_upper, 6),
        "nis_95_pass": nis_95_pass,
        "sigma_source": "default_rel_sigma" if used_default_sigma else "per_record",
    }


def evaluate_frozen_holdout(
    records: Sequence[HoldoutRecord | Mapping[str, Any]],
    split_name: str = "holdout",
    *,
    expected_split_digest: str | None = None,
    calibration_records: Sequence[HoldoutRecord | Mapping[str, Any]] | None = None,
    model_iteration_count: int = 1,
    naive_scale_ms: float | None = None,
    rel_sigma_default: float = 0.025,
) -> dict[str, Any]:
    """Evaluate predictions on a frozen hold-out split with anti-leakage and consistency gates."""
    if model_iteration_count < 1:
        raise ValueError("model_iteration_count must be >= 1")
    norm = sorted((_normalize_record(r) for r in records), key=_canonical_key)
    if not norm:
        raise ValueError("evaluate_frozen_holdout requires at least one record")

    split_digest = compute_split_digest(norm, split_name=split_name)
    pred_digest = compute_prediction_digest(norm)

    digest_verified = False
    if expected_split_digest is not None:
        verify_frozen_lock(norm, expected_split_digest, split_name=split_name, strict=True)
        digest_verified = True

    disjoint_verified = False
    if calibration_records is not None:
        assert_disjoint_splits(calibration_records, norm)
        disjoint_verified = True

    overall = _summarize_slice(norm, naive_scale_ms=naive_scale_ms, rel_sigma_default=rel_sigma_default)

    by_hw: dict[str, list[HoldoutRecord]] = {}
    for r in norm:
        by_hw.setdefault(r.hardware, []).append(r)
    per_hw = {
        hw: _summarize_slice(hw_recs, naive_scale_ms=naive_scale_ms, rel_sigma_default=rel_sigma_default)
        for hw, hw_recs in sorted(by_hw.items())
    }

    return {
        "split_name": split_name,
        "split_digest_sha256": split_digest,
        "prediction_digest_sha256": pred_digest,
        "digest_verified": digest_verified,
        "disjoint_verified": disjoint_verified,
        "model_iteration_count": int(model_iteration_count),
        "hardware_skus": sorted(by_hw.keys()),
        **overall,
        "per_hardware_summary": per_hw,
    }
