"""Apples-to-Apples Multi-Engine Comparator (`rooflab engine-compare`).

Unified runner and aggregator comparing inference engines (`llama.cpp`, `vLLM`,
`SGLang`) across throughput (`tok/s`), document throughput (`ppm`), peak VRAM,
energy efficiency (`J/tok`), mandatory CER / token parity gating, and 100 ms
TelemetrySampler OLS clock/thermal adjustment.
"""

from __future__ import annotations

import json
import math
import re
import time
from typing import Any, Callable, Mapping, Sequence

from .api_bench import run_api_bench
from .live_monitor import TelemetrySampler, correlate_telemetry
from .ocr_pipeline import _levenshtein

ENGINE_COMPARE_SCHEMA_VERSION = "1.0.0"

_ENGINE_ALIASES: dict[str, str] = {
    "llama.cpp": "llamacpp",
    "llama-server": "llamacpp",
    "llamacpp": "llamacpp",
    "vllm": "vllm",
    "sglang": "sglang",
}


def _clean_ascii(text: Any) -> str:
    s = str(text).replace("\u2014", "-").replace("\u2013", "-")
    s = re.sub(r"[\x00-\x1f\x7f]+", " ", s)
    return s.encode("ascii", errors="replace").decode("ascii").strip()


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        v = float(val)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def normalize_engine_name(raw: str) -> str:
    low = str(raw or "").strip().lower()
    return _ENGINE_ALIASES.get(low, _clean_ascii(low or "unknown"))


def _compute_char_error_rate(ref_texts: Sequence[str], cand_texts: Sequence[str]) -> float:
    if len(ref_texts) != len(cand_texts):
        raise ValueError(f"Output text count mismatch: {len(cand_texts)} vs baseline {len(ref_texts)}")
    tot_chars = 0
    tot_errs = 0
    for r, c in zip(ref_texts, cand_texts):
        r_s = str(r)
        c_s = str(c)
        tot_chars += max(1, len(r_s))
        tot_errs += _levenshtein(list(r_s), list(c_s))
    return float(tot_errs) / float(max(1, tot_chars))


def _first_finite(*vals: Any) -> float | None:
    for v in vals:
        fv = _to_float(v)
        if fv is not None:
            return fv
    return None


def _extract_engine_metrics(raw: Mapping[str, Any]) -> dict[str, Any]:
    eng_raw = str(raw.get("engine") or raw.get("backend") or raw.get("label") or "unknown")
    engine = normalize_engine_name(eng_raw)
    label = _clean_ascii(str(raw.get("label") or eng_raw or engine))

    tps = _first_finite(
        raw.get("tps"),
        raw.get("tg_tps"),
        raw.get("decode_tps"),
        raw.get("tok_per_s"),
        raw.get("mean_tps"),
    )
    # Also unpack nested api_bench ("levels") / legacy ("sweeps") / ocr_bench ("summary") cleanly
    if tps is None and isinstance(raw.get("summary"), Mapping):
        sm = raw["summary"]
        tps = _first_finite(sm.get("peak_decode_tps"), sm.get("decode_tps"), sm.get("tps"))
    if tps is None and isinstance(raw.get("levels"), Sequence) and raw["levels"]:
        lv0 = raw["levels"][0]
        if isinstance(lv0, Mapping):
            tps = _first_finite(lv0.get("aggregate_tps"), lv0.get("per_stream_decode_tps"))
    if tps is None and isinstance(raw.get("sweeps"), Sequence) and raw["sweeps"]:
        s0 = raw["sweeps"][0]
        if isinstance(s0, Mapping):
            tps = _first_finite(s0.get("agg_decode_tps"), s0.get("decode_tps_mean"))

    ppm = _first_finite(raw.get("ppm"), raw.get("pages_per_min"))
    if ppm is None and isinstance(raw.get("summary"), Mapping):
        ppm = _first_finite(raw["summary"].get("pages_per_min"), raw["summary"].get("ppm"))
    if ppm is None and tps is not None:
        tpp = _to_float(raw.get("tokens_per_page"))
        if tpp is not None and tpp > 0.0:
            ppm = round((tps * 60.0) / tpp, 3)

    peak_vram = _first_finite(
        raw.get("peak_vram_mib"),
        raw.get("vram_mib"),
        raw.get("max_vram_mib"),
    )
    if peak_vram is None and isinstance(raw.get("memory"), Mapping):
        peak_vram = _to_float(raw["memory"].get("peak_vram_mib"))

    j_per_tok = _first_finite(raw.get("j_per_tok"), raw.get("joules_per_token"))
    power_w = _first_finite(raw.get("avg_power_w"), raw.get("power_w"))
    if j_per_tok is None and power_w is not None and tps is not None and tps > 0.0:
        j_per_tok = round(power_w / tps, 4)

    vm_swap_f = _first_finite(raw.get("vm_swap_kb"), raw.get("max_vm_swap_kb"))
    vm_swap = int(vm_swap_f) if vm_swap_f is not None else 0
    ttft_ms = _to_float(raw.get("ttft_ms"))
    if ttft_ms is None and isinstance(raw.get("levels"), Sequence) and raw["levels"]:
        lv0 = raw["levels"][0]
        if isinstance(lv0, Mapping):
            ttft_ms = _to_float(lv0.get("ttft_p50_ms"))
    if ttft_ms is None and isinstance(raw.get("summary"), Mapping):
        ttft_ms = _to_float(raw["summary"].get("ttft_p50_ms"))

    return {
        "engine": engine,
        "label": label,
        "tps": round(tps, 3) if tps is not None else None,
        "ppm": round(ppm, 3) if ppm is not None else None,
        "peak_vram_mib": round(peak_vram, 1) if peak_vram is not None else None,
        "j_per_tok": round(j_per_tok, 4) if j_per_tok is not None else None,
        "avg_power_w": round(power_w, 2) if power_w is not None else None,
        "vm_swap_kb": vm_swap,
        "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
        "t_start_ms": _to_float(raw.get("t_start_ms")),
        "t_end_ms": _to_float(raw.get("t_end_ms")),
        "iter_tps": [_to_float(x) for x in (raw.get("iter_tps") or ()) if _to_float(x) is not None],
        "tokens": list(raw["tokens"]) if isinstance(raw.get("tokens"), Sequence) and not isinstance(raw.get("tokens"), (str, bytes)) else None,
        "outputs": [str(x) for x in raw["outputs"]] if isinstance(raw.get("outputs"), Sequence) and not isinstance(raw.get("outputs"), (str, bytes)) else None,
        "cer": _to_float(raw.get("cer")),
        "token_mismatch_count": int(raw["token_mismatch_count"]) if raw.get("token_mismatch_count") is not None else None,
        "parity_passed": raw.get("parity_passed"),
    }


def _evaluate_parity_against_baseline(
    cand: dict[str, Any],
    base: dict[str, Any],
    *,
    is_baseline: bool,
    cer_tol: float,
    require_parity: bool,
) -> dict[str, Any]:
    if is_baseline:
        return {
            "status": "BASELINE",
            "passed": True,
            "cer": 0.0,
            "token_mismatch_count": 0,
            "method": "baseline_reference",
        }

    # 1. Token-exact comparison if both sides recorded generated token IDs
    if cand["tokens"] is not None and base["tokens"] is not None:
        bt = base["tokens"]
        ct = cand["tokens"]
        n_cmp = min(len(bt), len(ct))
        mismatches = sum(1 for i in range(n_cmp) if bt[i] != ct[i]) + abs(len(bt) - len(ct))
        ok = (mismatches == 0) and len(bt) > 0
        return {
            "status": "PASS" if ok else "FAIL",
            "passed": bool(ok),
            "cer": 0.0 if ok else 1.0,
            "token_mismatch_count": int(mismatches),
            "method": "exact_token_ids",
        }

    # 2. Text / OCR CER comparison if both sides supplied output strings
    if cand["outputs"] is not None and base["outputs"] is not None:
        if len(cand["outputs"]) == 0 or len(base["outputs"]) == 0:
            return {
                "status": "FAIL",
                "passed": False,
                "cer": 1.0,
                "token_mismatch_count": None,
                "method": "empty_outputs",
            }
        try:
            cer = _compute_char_error_rate(base["outputs"], cand["outputs"])
            ok = cer <= float(cer_tol)
            return {
                "status": "PASS" if ok else "FAIL",
                "passed": bool(ok),
                "cer": round(cer, 6),
                "token_mismatch_count": None,
                "method": "cer_levenshtein",
            }
        except ValueError as exc:
            return {
                "status": "FAIL",
                "passed": False,
                "cer": 1.0,
                "token_mismatch_count": None,
                "method": f"cer_error: {exc}",
            }

    # 3. Pre-measured CER / parity fields in report payload
    if cand["cer"] is not None or cand["parity_passed"] is not None or cand["token_mismatch_count"] is not None:
        cer_val = float(cand["cer"]) if cand["cer"] is not None else 0.0
        mm_val = int(cand["token_mismatch_count"]) if cand["token_mismatch_count"] is not None else 0
        explicit_ok = True if cand["parity_passed"] is None else bool(cand["parity_passed"])
        ok = explicit_ok and (cer_val <= float(cer_tol)) and (mm_val == 0)
        return {
            "status": "PASS" if ok else "FAIL",
            "passed": bool(ok),
            "cer": round(cer_val, 6),
            "token_mismatch_count": mm_val,
            "method": "reported_parity",
        }

    if require_parity:
        return {
            "status": "UNVERIFIED_FAIL",
            "passed": False,
            "cer": None,
            "token_mismatch_count": None,
            "method": "missing_parity_evidence",
        }
    return {
        "status": "SKIPPED",
        "passed": True,
        "cer": None,
        "token_mismatch_count": None,
        "method": "parity_not_required",
    }


def _slice_telemetry_window(
    samples: Sequence[Mapping[str, Any]],
    t_start_ms: float | None,
    t_end_ms: float | None,
) -> list[dict[str, Any]]:
    if not samples:
        return []
    if t_start_ms is None or t_end_ms is None:
        return [dict(s) for s in samples]
    window = [
        dict(s)
        for s in samples
        if (s.get("t_ms") is not None)
        and float(t_start_ms) - 100.0 <= float(s["t_ms"]) <= float(t_end_ms) + 100.0
    ]
    return window


def aggregate_engine_reports(
    reports: Sequence[Mapping[str, Any]],
    *,
    baseline_engine: str = "llamacpp",
    telemetry_samples: Sequence[Mapping[str, Any]] | None = None,
    cer_tol: float = 0.0,
    require_parity: bool = True,
    allow_swap: bool = False,
) -> dict[str, Any]:
    """Aggregate engine benchmark reports with mandatory parity and clock-adjusted telemetry."""
    if len(reports) < 2:
        raise ValueError("engine-compare requires at least 2 engine reports")

    rows = [_extract_engine_metrics(r) for r in reports]
    base_key = normalize_engine_name(baseline_engine)
    base_row = next((r for r in rows if r["engine"] == base_key or r["label"].lower() == base_key), rows[0])

    t_samples = [dict(s) for s in (telemetry_samples or ())]
    enriched: list[dict[str, Any]] = []
    void_reasons: list[str] = []

    for row in rows:
        is_base = row is base_row
        win_samples = _slice_telemetry_window(t_samples, row["t_start_ms"], row["t_end_ms"])
        avg_power_win = row["avg_power_w"]
        clk_sm_mean = None
        if win_samples:
            pw_vals = [float(s["power_w"]) for s in win_samples if s.get("power_w") is not None]
            clk_vals = [float(s["clk_sm_mhz"]) for s in win_samples if s.get("clk_sm_mhz") is not None]
            if pw_vals and avg_power_win is None:
                avg_power_win = sum(pw_vals) / float(len(pw_vals))
            if clk_vals:
                clk_sm_mean = round(sum(clk_vals) / float(len(clk_vals)), 1)
            sw_vals = [int(s["vm_swap_kb"]) for s in win_samples if s.get("vm_swap_kb") is not None]
            if sw_vals:
                row["vm_swap_kb"] = max(row["vm_swap_kb"], max(sw_vals))

        j_tok = row["j_per_tok"]
        if j_tok is None and avg_power_win is not None and row["tps"] is not None and row["tps"] > 0.0:
            j_tok = round(avg_power_win / float(row["tps"]), 4)

        parity_res = _evaluate_parity_against_baseline(
            row,
            base_row,
            is_baseline=is_base,
            cer_tol=cer_tol,
            require_parity=require_parity,
        )

        # Pairwise clock-adjusted speedup vs baseline via correlate_telemetry() when iter/window telemetry exists
        clock_adj_gain_pct: float | None = None
        raw_speedup_pct: float | None = None
        tel_confound = False
        if row["tps"] is not None and row["tps"] > 0.0 and base_row["tps"] is not None and base_row["tps"] > 0.0:
            raw_speedup_pct = round(((row["tps"] - base_row["tps"]) / base_row["tps"]) * 100.0, 2)
            clock_adj_gain_pct = raw_speedup_pct

        if not is_base and t_samples:
            base_series = base_row["iter_tps"] or ([base_row["tps"]] if (base_row["tps"] is not None and base_row["tps"] > 0.0) else [])
            cand_series = row["iter_tps"] or ([row["tps"]] if (row["tps"] is not None and row["tps"] > 0.0) else [])
            base_series = [v for v in base_series if v is not None and v > 0.0]
            cand_series = [v for v in cand_series if v is not None and v > 0.0]
            if base_series and cand_series:
                base_win = _slice_telemetry_window(t_samples, base_row["t_start_ms"], base_row["t_end_ms"])
                cand_win = win_samples
                corr_samples: list[dict[str, Any]] = []
                tagged_lats: list[dict[str, Any]] = []
                labels: list[str] = []

                def _emit_arm(
                    vals: Sequence[float],
                    win: Sequence[dict[str, Any]],
                    arm_name: str,
                    t_off: float,
                ) -> float:
                    if win:
                        t0 = min(float(s["t_ms"]) for s in win if s.get("t_ms") is not None)
                        t1 = max(float(s["t_ms"]) for s in win if s.get("t_ms") is not None)
                        for s in win:
                            sc = dict(s)
                            if sc.get("t_ms") is not None:
                                sc["t_ms"] = (float(sc["t_ms"]) - t0) + t_off
                            corr_samples.append(sc)
                        span = max(100.0, t1 - t0)
                    else:
                        span = 100.0 * max(1, len(vals))
                    dt = span / float(max(1, len(vals)))
                    for i, v in enumerate(vals):
                        tagged_lats.append(
                            {
                                "value": float(v),
                                "t_start_ms": t_off + i * dt,
                                "t_end_ms": t_off + (i + 1) * dt,
                            }
                        )
                        labels.append(arm_name)
                    return t_off + span + 200.0

                nxt = _emit_arm(base_series, base_win, "OFF", 0.0)
                _emit_arm(cand_series, cand_win, "ON", nxt)
                if len(tagged_lats) >= 2 and corr_samples:
                    tc = correlate_telemetry(
                        tagged_lats,
                        corr_samples,
                        arm_labels=labels,
                        higher_is_better=True,
                    )
                    if tc.get("clock_adjusted_gain_pct") is not None:
                        clock_adj_gain_pct = round(float(tc["clock_adjusted_gain_pct"]), 2)
                    tel_confound = bool(tc.get("confound_warning"))

        arm_void: list[str] = []
        if row["tps"] is None or row["tps"] <= 0.0:
            arm_void.append("tps_invalid(<=0 or missing)")
        if row["vm_swap_kb"] > 0 and not allow_swap:
            arm_void.append(f"VmSwap={row['vm_swap_kb']}kB>0")
        if not parity_res["passed"]:
            arm_void.append(f"parity={parity_res['status']}")
        if tel_confound:
            arm_void.append("telemetry_confound")
        if arm_void:
            void_reasons.extend(f"[{row['engine']}] {r}" for r in arm_void)

        enriched.append(
            {
                "engine": row["engine"],
                "label": row["label"],
                "is_baseline": is_base,
                "tps": row["tps"],
                "ppm": row["ppm"],
                "peak_vram_mib": row["peak_vram_mib"],
                "j_per_tok": j_tok,
                "avg_power_w": round(avg_power_win, 2) if avg_power_win is not None else None,
                "clk_sm_mean_mhz": clk_sm_mean,
                "vm_swap_kb": row["vm_swap_kb"],
                "ttft_ms": row["ttft_ms"],
                "raw_gain_pct": raw_speedup_pct,
                "clock_adjusted_gain_pct": clock_adj_gain_pct,
                "telemetry_confound": tel_confound,
                "parity": parity_res,
                "eligible": len(arm_void) == 0 and row["tps"] is not None and row["tps"] > 0.0,
                "void_reasons": arm_void,
            }
        )

    any_confound = any(bool(e["telemetry_confound"]) for e in enriched)
    eligible = [e for e in enriched if e["eligible"]]
    winner_row = max(eligible, key=lambda e: float(e["tps"])) if eligible else None
    verdict = (
        "VOID_CONFOUND"
        if any_confound
        else ("PASS_WITH_VOID_ARMS" if void_reasons else ("PASS" if winner_row else "NO_ELIGIBLE_WINNER"))
    )

    return {
        "schema_version": ENGINE_COMPARE_SCHEMA_VERSION,
        "baseline_engine": base_row["engine"],
        "cer_tol": float(cer_tol),
        "require_parity": bool(require_parity),
        "telemetry_sample_count": len(t_samples),
        "confound_warning": any_confound,
        "verdict": verdict,
        "void": bool(len(void_reasons) > 0),
        "void_reasons": void_reasons,
        "winner": winner_row["engine"] if winner_row else None,
        "engines": enriched,
    }


def run_engine_compare(
    targets: Sequence[Mapping[str, Any]],
    *,
    baseline_engine: str = "llamacpp",
    telemetry_interval_ms: float = 100.0,
    cer_tol: float = 0.0,
    require_parity: bool = True,
    allow_swap: bool = False,
    runner_fn: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run live comparison across engine endpoints wrapped by a 100 ms TelemetrySampler."""
    if len(targets) < 2:
        raise ValueError("run_engine_compare requires at least 2 target specifications")

    collected_reports: list[dict[str, Any]] = []
    t0_wall = time.monotonic()
    with TelemetrySampler(interval_ms=float(telemetry_interval_ms)) as sampler:
        for spec in targets:
            t_start_ms = (time.monotonic() - t0_wall) * 1000.0
            if runner_fn is not None:
                res = dict(runner_fn(spec))
            else:
                bench = run_api_bench(
                    url=str(spec["url"]),
                    model=spec.get("model"),
                    api_key=spec.get("api_key"),
                    allow_insecure_http=bool(spec.get("allow_insecure_http", False)),
                    concurrency=[int(spec.get("concurrency", 1))],
                    rounds=int(spec.get("rounds", 2)),
                    warmup=int(spec.get("warmup", 1)),
                    max_tokens=int(spec.get("max_tokens", 64)),
                    poll_memory=True,
                )
                levels = bench.get("levels")
                s0 = levels[0] if isinstance(levels, Sequence) and levels else {}
                tps_val = (
                    s0.get("aggregate_tps")
                    if s0.get("aggregate_tps") is not None
                    else s0.get("per_stream_decode_tps")
                )
                res = {
                    "engine": spec.get("engine") or "unknown",
                    "label": spec.get("label") or spec.get("engine") or "unknown",
                    "tps": tps_val,
                    "ttft_ms": s0.get("ttft_p50_ms"),
                    "peak_vram_mib": (bench.get("memory") or {}).get("peak_vram_mib"),
                    "outputs": spec.get("outputs"),
                    "cer": spec.get("cer"),
                    "parity_passed": spec.get("parity_passed"),
                }
            t_end_ms = (time.monotonic() - t0_wall) * 1000.0
            res.setdefault("engine", spec.get("engine") or "unknown")
            res.setdefault("label", spec.get("label") or spec.get("engine") or "unknown")
            res.setdefault("t_start_ms", round(t_start_ms, 2))
            res.setdefault("t_end_ms", round(t_end_ms, 2))
            collected_reports.append(res)

    return aggregate_engine_reports(
        collected_reports,
        baseline_engine=baseline_engine,
        telemetry_samples=sampler.samples,
        cer_tol=cer_tol,
        require_parity=require_parity,
        allow_swap=allow_swap,
    )


def engine_compare_to_json(report: Mapping[str, Any]) -> str:
    """Serialize multi-engine comparison to strict finite JSON (allow_nan=False)."""
    return json.dumps(report, indent=2, allow_nan=False) + "\n"


def render_engine_compare_ascii(report: Mapping[str, Any], *, max_width: int = 78) -> str:
    """Render concise pure-ASCII multi-engine comparison table (<= 78 cols)."""
    w = max(68, min(78, int(max_width)))
    inner = w - 4
    bar = "+" + "-" * (w - 2) + "+"

    def _row(txt: str) -> str:
        c = _clean_ascii(txt)
        if len(c) > inner:
            c = c[: inner - 3] + "..."
        return f"| {c:<{inner}} |"

    lines = [
        bar,
        _row(
            f"ROOFLAB ENGINE COMPARE | Base={report.get('baseline_engine')} | "
            f"Winner={report.get('winner') or 'NONE'}"
        ),
        bar,
        _row(f"{'Engine':<12} {'tok/s':>8} {'ppm':>7} {'VRAM':>7} {'J/tok':>7} {'AdjGain':>8} {'Parity':<10}"),
        bar,
    ]
    for e in report.get("engines") or []:
        tps_s = f"{e['tps']:.1f}" if e.get("tps") is not None else "-"
        ppm_s = f"{e['ppm']:.1f}" if e.get("ppm") is not None else "-"
        vram_s = f"{e['peak_vram_mib']:.0f}M" if e.get("peak_vram_mib") is not None else "-"
        j_s = f"{e['j_per_tok']:.3f}" if e.get("j_per_tok") is not None else "-"
        adj = e.get("clock_adjusted_gain_pct")
        adj_s = "BASE" if e.get("is_baseline") else (f"{adj:+.1f}%" if adj is not None else "-")
        par_s = str((e.get("parity") or {}).get("status") or "?")[:10]
        lines.append(
            _row(f"{e['engine'][:12]:<12} {tps_s:>8} {ppm_s:>7} {vram_s:>7} {j_s:>7} {adj_s:>8} {par_s:<10}")
        )
    if report.get("void"):
        lines.append(bar)
        for vr in (report.get("void_reasons") or [])[:3]:
            lines.append(_row(f"VOID: {vr}"))
    lines.append(bar)
    return "\n".join(lines) + "\n"
