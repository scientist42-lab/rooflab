#!/usr/bin/env python3
"""Mandatory benchmark, rollback-hygiene, cold-start, and real-GGUF export contracts.

Pure Python >= 3.10 standard library (zero external runtime dependencies).
Prevents false-green benchmark and quantization gates:
  - Zero-token completions (HTTP 200 with output_tokens == 0 or complete_pages < n_pages)
  - Silent speculative rollback / multimodal re-prefill failures ([SPEC_RB_RECOVER])
  - Unchecked VmSwap > 0 kB or missing required parity metrics
  - Unflagged cold-start / first-rep outliers and high-CV benchmark instability
  - Promoting/exporting drafters from BF16 fake-quant proxies without real GGUF + BIV=1 parity
"""

from __future__ import annotations

import math
import statistics
import struct
from pathlib import Path
from typing import Any, Mapping, Sequence

DEFAULT_ERROR_PATTERNS: tuple[str, ...] = (
    "[SPEC_RB_RECOVER]",
    "cannot re-prefill multimodal/embedding slot",
    "GGML_ASSERT",
    "cudaError",
    "Abort(",
)

DEFAULT_FORBIDDEN_QUANTIZED_BY: tuple[str, ...] = (
    "",
    "unknown",
    "unsloth",
)


def _clean_ascii(text: Any) -> str:
    return str(text).replace("\u2014", "-").replace("\u2013", "-").strip()


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _read_gguf_general_metadata(path: Path) -> dict[str, Any]:
    """Read general.* string/uint32 KV pairs from a GGUF v2/v3 header using stdlib only."""
    meta: dict[str, Any] = {}
    with path.open("rb") as fh:
        magic = fh.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file (magic={magic!r}): {path}")
        ver, _n_tensors, n_kv = struct.unpack("<IQQ", fh.read(20))
        if ver < 2 or ver > 3:
            raise ValueError(f"Unsupported GGUF version {ver}: {path}")

        def _read_str() -> str:
            (slen,) = struct.unpack("<Q", fh.read(8))
            if slen > 1_048_576:
                raise ValueError(f"Unreasonable GGUF string length {slen}")
            return fh.read(slen).decode("utf-8", errors="replace")

        def _skip_scalar(vtype: int) -> Any:
            if vtype in (0, 1, 7):
                raw = fh.read(1)
                return struct.unpack("<B" if vtype != 1 else "<b", raw)[0] if vtype != 7 else bool(raw[0])
            if vtype in (2, 3):
                return struct.unpack("<H" if vtype == 2 else "<h", fh.read(2))[0]
            if vtype in (4, 5, 6):
                fmt = "<I" if vtype == 4 else ("<i" if vtype == 5 else "<f")
                return struct.unpack(fmt, fh.read(4))[0]
            if vtype == 8:
                return _read_str()
            if vtype in (10, 11, 12):
                fmt = "<Q" if vtype == 10 else ("<q" if vtype == 11 else "<d")
                return struct.unpack(fmt, fh.read(8))[0]
            raise ValueError(f"Unsupported GGUF scalar type {vtype}")

        for _ in range(min(n_kv, 4096)):
            key = _read_str()
            (vtype,) = struct.unpack("<I", fh.read(4))
            if vtype == 9:
                elem_type, count = struct.unpack("<IQ", fh.read(12))
                # Fast-skip large tokenizer/merges string arrays once general.* keys are read
                if key.startswith("tokenizer.") and "general.quantized_by" in meta:
                    break
                for _i in range(count):
                    _skip_scalar(elem_type)
            else:
                val = _skip_scalar(vtype)
                if key.startswith("general."):
                    meta[key] = val
                    if (
                        "general.quantized_by" in meta
                        and "general.architecture" in meta
                        and "general.name" in meta
                    ):
                        break
    return meta


def has_concrete_parity_metrics(parity: Mapping[str, Any] | None) -> bool:
    """Return True only if parity mapping contains real numeric/ref parity measurements."""
    if not isinstance(parity, Mapping) or not parity:
        return False
    if parity.get("ref_logprobs") is not None and parity.get("cand_logprobs") is not None:
        return True
    numeric_keys = (
        "max_abs_logprob_diff",
        "kl_div",
        "KL_div",
        "max_kl_div",
        "top1_agreement",
        "top1_match_rate",
    )
    if any(_finite_float(parity.get(k)) is not None for k in numeric_keys):
        return True
    for matched_k, total_k in (("sha_matched", "sha_total"), ("bit_exact_matched", "bit_exact_total")):
        m = parity.get(matched_k)
        t = parity.get(total_k)
        if isinstance(m, int) and isinstance(t, int) and not isinstance(m, bool) and t > 0:
            return True
    return False


def detect_cold_start_and_cv(
    values: Sequence[float | int],
    *,
    higher_is_better: bool = False,
    cv_warn_pct: float = 10.0,
    cold_rep_ratio: float = 1.5,
) -> dict[str, Any]:
    """Detect cold first-rep outliers and high relative dispersion across repetitions."""
    clean = [float(x) for x in values if _finite_float(x) is not None and float(x) > 0.0]
    if len(clean) < 2:
        return {
            "n_reps": len(clean),
            "cv_pct": None,
            "cold_first_rep_ratio": None,
            "cold_start_warning": False,
            "reason": None,
        }

    mean_v = statistics.mean(clean)
    stdev_v = statistics.stdev(clean)
    cv_pct = (100.0 * stdev_v / mean_v) if mean_v > 0.0 else 0.0

    steady_med = statistics.median(clean[1:])
    if higher_is_better:
        ratio = steady_med / max(1e-9, clean[0])
    else:
        ratio = clean[0] / max(1e-9, steady_med)

    reasons: list[str] = []
    if ratio >= float(cold_rep_ratio):
        reasons.append(f"rep0 outlier ratio={ratio:.2f}x vs steady median ({clean[0]:.3f} vs {steady_med:.3f})")
    if cv_pct > float(cv_warn_pct):
        reasons.append(f"high CV={cv_pct:.2f}% > {float(cv_warn_pct):.1f}%")

    return {
        "n_reps": len(clean),
        "cv_pct": round(cv_pct, 3),
        "cold_first_rep_ratio": round(ratio, 3),
        "cold_start_warning": bool(reasons),
        "reason": "; ".join(reasons) if reasons else None,
    }


def validate_bench_contract(
    *,
    samples: Sequence[Mapping[str, Any]] | None = None,
    n_pages: int | None = None,
    complete_pages: int | None = None,
    output_tokens: int | None = None,
    vmswap_kb: int | None = None,
    log_text: str | None = None,
    log_paths: Sequence[str | Path] | None = None,
    parity: Mapping[str, Any] | None = None,
    require_parity: bool = False,
    rep_timings_ms: Sequence[float | int] | None = None,
    rep_tps: Sequence[float | int] | None = None,
    cv_warn_pct: float = 10.0,
    cold_rep_ratio: float = 1.5,
    strict_cold_start: bool = False,
    error_patterns: Sequence[str] = DEFAULT_ERROR_PATTERNS,
) -> dict[str, Any]:
    """Enforce output non-zero, rollback-error, VmSwap, parity, and cold-start contracts."""
    blocking: list[str] = []
    warnings: list[str] = []

    resolved_total = 0
    resolved_complete = 0
    zero_tok_count = 0
    failed_samples = 0
    total_tokens = 0

    if samples is not None:
        resolved_total = len(samples)
        for idx, s in enumerate(samples):
            ok_flag = s.get("ok")
            tok_raw = s.get("output_tokens")
            if tok_raw is None:
                tok_raw = s.get("srv_predicted_n")
            if tok_raw is None:
                tok_raw = s.get("predicted_n")
            tok_i = int(tok_raw) if (tok_raw is not None and not isinstance(tok_raw, bool)) else 0
            total_tokens += max(0, tok_i)

            err = s.get("error")
            if err:
                failed_samples += 1
                blocking.append(f"SAMPLE_{idx}_ERROR: {_clean_ascii(err)[:160]}")
            if ok_flag is False:
                failed_samples += 1
                if not err:
                    blocking.append(f"SAMPLE_{idx}_NOT_OK")
            if tok_i <= 0:
                zero_tok_count += 1
            elif ok_flag is not False and not err:
                resolved_complete += 1
        if zero_tok_count > 0:
            blocking.append(f"ZERO_OUTPUT_TOKENS: {zero_tok_count}/{resolved_total} sample(s) produced <= 0 tokens")

    if n_pages is not None:
        resolved_total = int(n_pages)
    if complete_pages is not None:
        resolved_complete = int(complete_pages)
    if (n_pages is not None or complete_pages is not None) and resolved_complete < resolved_total:
        blocking.append(f"INCOMPLETE_PAGES: complete_pages={resolved_complete} < n_pages={resolved_total}")

    if output_tokens is not None:
        if int(output_tokens) <= 0:
            blocking.append(f"ZERO_OUTPUT_TOKENS: output_tokens={int(output_tokens)} <= 0")
        total_tokens = max(total_tokens, int(output_tokens))

    if vmswap_kb is not None and int(vmswap_kb) > 0:
        blocking.append(f"VMSWAP_NONZERO: {int(vmswap_kb)} kB > 0")

    combined_logs = [str(log_text)] if log_text else []
    for lp in log_paths or ():
        p = Path(lp)
        if p.is_file():
            combined_logs.append(p.read_text(encoding="utf-8", errors="replace"))
    blob = "\n".join(combined_logs)
    matched_patterns = [pat for pat in error_patterns if pat and pat in blob]
    if matched_patterns:
        blocking.append(f"LOG_ERROR_PATTERN: {', '.join(matched_patterns)}")

    if parity is not None:
        if not has_concrete_parity_metrics(parity):
            blocking.append("EMPTY_OR_UNMEASURED_PARITY_METRICS")
        elif parity.get("passed") is False:
            blocking.append("PARITY_FAILED")
    elif require_parity:
        blocking.append("MISSING_REQUIRED_PARITY")

    cold_info: dict[str, Any] = {
        "n_reps": 0,
        "cv_pct": None,
        "cold_first_rep_ratio": None,
        "cold_start_warning": False,
        "reason": None,
    }
    if rep_timings_ms is not None:
        cold_info = detect_cold_start_and_cv(
            rep_timings_ms, higher_is_better=False, cv_warn_pct=cv_warn_pct, cold_rep_ratio=cold_rep_ratio
        )
    elif rep_tps is not None:
        cold_info = detect_cold_start_and_cv(
            rep_tps, higher_is_better=True, cv_warn_pct=cv_warn_pct, cold_rep_ratio=cold_rep_ratio
        )

    if cold_info["cold_start_warning"]:
        msg = f"COLD_START_WARNING: {cold_info['reason']}"
        if strict_cold_start:
            blocking.append(msg)
        else:
            warnings.append(msg)

    status = "FAIL" if blocking else ("WARN" if warnings else "PASS")
    return {
        "passed": len(blocking) == 0,
        "status": status,
        "blocking_failures": blocking,
        "warnings": warnings,
        "n_pages": resolved_total,
        "complete_pages": resolved_complete,
        "zero_tok_pages": zero_tok_count,
        "failed_samples": failed_samples,
        "total_output_tokens": total_tokens,
        "cold_start_warning": bool(cold_info["cold_start_warning"]),
        "cv_pct": cold_info["cv_pct"],
        "cold_first_rep_ratio": cold_info["cold_first_rep_ratio"],
        "matched_log_patterns": matched_patterns,
    }


def validate_real_gguf_export(
    *,
    gguf_path: str | Path | None = None,
    is_bf16_proxy: bool = False,
    quantized_eval_passed: bool | None = None,
    biv_parity_passed: bool | None = None,
    biv_parity_matched: int | None = None,
    biv_parity_total: int | None = None,
    metadata: Mapping[str, Any] | None = None,
    expected_quantized_by: str | None = None,
    forbidden_quantized_by: Sequence[str] = DEFAULT_FORBIDDEN_QUANTIZED_BY,
) -> dict[str, Any]:
    """Enforce real quantized GGUF + BIV=1 parity + provenance hygiene before export/staging."""
    blocking: list[str] = []
    warnings: list[str] = []

    if is_bf16_proxy:
        blocking.append("BF16_PROXY_REJECTED: cannot promote or stage export from BF16 fake-quant proxy alone")

    if quantized_eval_passed is not True:
        blocking.append("MISSING_REAL_QUANTIZED_EVAL: real llama-quantize GGUF evaluation must pass")

    biv_ok = biv_parity_passed is True or (
        biv_parity_matched is not None
        and biv_parity_total is not None
        and int(biv_parity_total) > 0
        and int(biv_parity_matched) == int(biv_parity_total)
    )
    if not biv_ok:
        blocking.append("MISSING_OR_FAILED_BIV_PARITY: ORION_BATCH_INVARIANT_VERIFY=1 greedy parity required")

    resolved_meta: dict[str, Any] = dict(metadata or {})
    if gguf_path is not None:
        gp = Path(gguf_path)
        if not gp.is_file():
            blocking.append(f"GGUF_NOT_FOUND: {gp}")
        elif not resolved_meta:
            try:
                resolved_meta = _read_gguf_general_metadata(gp)
            except Exception as exc:
                blocking.append(f"GGUF_HEADER_INVALID: {_clean_ascii(exc)}")

    q_by_raw = resolved_meta.get("general.quantized_by")
    q_by = _clean_ascii(q_by_raw) if q_by_raw is not None else ""
    forbidden_lc = {x.strip().lower() for x in forbidden_quantized_by}
    if not q_by or q_by.lower() in forbidden_lc:
        blocking.append(
            f"INVALID_GENERAL_QUANTIZED_BY: got {q_by!r}, must set explicit provenance (not inherited/empty)"
        )
    elif expected_quantized_by and q_by != str(expected_quantized_by).strip():
        blocking.append(
            f"MISMATCHED_GENERAL_QUANTIZED_BY: expected {expected_quantized_by!r}, got {q_by!r}"
        )

    return {
        "passed": len(blocking) == 0,
        "status": "PASS" if len(blocking) == 0 else "FAIL",
        "blocking_failures": blocking,
        "warnings": warnings,
        "general_quantized_by": q_by or None,
        "metadata_checked": resolved_meta,
    }
