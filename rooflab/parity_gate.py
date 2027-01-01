"""3-Stage MoE-Aware Parity Gate for Zero-Quality-Loss Kernel Verification.

Pure Python >= 3.10 standard library implementation (zero external dependencies).
Distinguishes benign 1-ULP IEEE FP associativity near-tie MoE router flips
from genuine kernel bugs across three progressive stages:

  Stage 1: Single-op NMSE vs CPU FP32 reference (<= upstream tolerance).
  Stage 2: Teacher-forced Step-0 logits cosine / max-diff + KL(P_off || P_on).
  Stage 3: Automatic Top-K MoE near-tie router-flip detection
           (|logit_k - logit_{k+1}| < 1e-5) that cleanly routes to
           |Delta PPL| <= 0.005 zero-quality-loss verification instead of
           false-failing on benign associative rounding differences.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

PARITY_GATE_SCHEMA_VERSION = "1.0.0"


def _clean_ascii(text: Any) -> str:
    s = str(text).replace("\u2014", "-").replace("\u2013", "-")
    s = re.sub(r"[\x00-\x1f\x7f]+", " ", s)
    return s.encode("ascii", errors="replace").decode("ascii").strip()


def _to_float_seq(vals: Sequence[Any], label: str) -> list[float]:
    out: list[float] = []
    for i, x in enumerate(vals):
        v = float(x)
        if not math.isfinite(v):
            raise ValueError(f"Non-finite value in {label}[{i}]: {x!r}")
        out.append(v)
    return out


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return math.fsum(x * y for x, y in zip(a, b))


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    na = math.sqrt(math.fsum(x * x for x in a))
    nb = math.sqrt(math.fsum(y * y for y in b))
    if na <= 0.0 and nb <= 0.0:
        return 1.0
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    cos = _dot(a, b) / (na * nb)
    return max(-1.0, min(1.0, cos))


def _log_softmax(logits: Sequence[float]) -> list[float]:
    if not logits:
        raise ValueError("Logits vector must be non-empty")
    m = max(logits)
    shifted = [x - m for x in logits]
    lse = math.log(math.fsum(math.exp(v) for v in shifted))
    return [v - lse for v in shifted]


def _validate_nonneg_finite(val: Any, label: str, *, min_val: float = 0.0) -> float:
    if isinstance(val, bool):
        raise ValueError(f"{label} must be numeric, got bool")
    fv = float(val)
    if not math.isfinite(fv) or fv < min_val:
        raise ValueError(f"{label} must be finite and >= {min_val}, got {val!r}")
    return fv


def compute_op_nmse(
    ref_fp32: Sequence[float],
    cand: Sequence[float],
    *,
    name: str = "op",
    upstream: Sequence[float] | None = None,
    upstream_nmse: float | None = None,
    margin_factor: float = 1.05,
    abs_floor_nmse: float = 1e-6,
) -> dict[str, Any]:
    """Check Stage-1 single-op NMSE against CPU FP32 reference and upstream kernel."""
    margin_v = _validate_nonneg_finite(margin_factor, f"{name}.margin_factor", min_val=1.0)
    floor_v = _validate_nonneg_finite(abs_floor_nmse, f"{name}.abs_floor_nmse", min_val=0.0)
    ref = _to_float_seq(ref_fp32, f"{name}.ref_fp32")
    got = _to_float_seq(cand, f"{name}.cand")
    if not ref or len(ref) != len(got):
        raise ValueError(f"{name}: ref_fp32 and cand must have equal non-zero lengths")

    ref_sq = math.fsum(r * r for r in ref)
    diffs = [g - r for r, g in zip(ref, got)]
    err_sq = math.fsum(d * d for d in diffs)
    denom = ref_sq if ref_sq > 1e-30 else 1.0
    nmse = err_sq / denom
    max_abs = max(abs(d) for d in diffs)
    cos = _cosine_similarity(ref, got)

    up_nmse: float | None = _validate_nonneg_finite(upstream_nmse, f"{name}.upstream_nmse", min_val=0.0) if upstream_nmse is not None else None
    if upstream is not None:
        up = _to_float_seq(upstream, f"{name}.upstream")
        if len(up) != len(ref):
            raise ValueError(f"{name}: upstream length {len(up)} != ref length {len(ref)}")
        up_err = math.fsum((u - r) ** 2 for r, u in zip(ref, up))
        up_nmse = up_err / denom

    tol = max(floor_v, (up_nmse * margin_v) if up_nmse is not None else floor_v)
    passed = bool(nmse <= tol)

    return {
        "name": _clean_ascii(name),
        "n_elems": len(ref),
        "nmse": float(nmse),
        "upstream_nmse": float(up_nmse) if up_nmse is not None else None,
        "threshold_nmse": float(tol),
        "max_abs_diff": float(max_abs),
        "cosine_similarity": round(cos, 8),
        "passed": passed,
    }


def compute_step0_logits_kl(
    logits_off: Sequence[float],
    logits_on: Sequence[float],
    *,
    prompt_id: str = "prompt_0",
    kl_tol: float = 1e-4,
    max_diff_tol: float | None = None,
) -> dict[str, Any]:
    """Compute Stage-2 teacher-forced Step-0 logits parity & bidirectional KL(P_off || P_on)."""
    kl_tol_v = _validate_nonneg_finite(kl_tol, f"{prompt_id}.kl_tol", min_val=0.0)
    max_diff_v = _validate_nonneg_finite(max_diff_tol, f"{prompt_id}.max_diff_tol", min_val=0.0) if max_diff_tol is not None else None
    v_off = _to_float_seq(logits_off, f"{prompt_id}.logits_off")
    v_on = _to_float_seq(logits_on, f"{prompt_id}.logits_on")
    if not v_off or len(v_off) != len(v_on):
        raise ValueError(f"{prompt_id}: logits_off and logits_on must have equal non-zero lengths")

    log_p = _log_softmax(v_off)
    log_q = _log_softmax(v_on)
    kl_pq = max(0.0, math.fsum(math.exp(lp) * (lp - lq) for lp, lq in zip(log_p, log_q)))
    kl_qp = max(0.0, math.fsum(math.exp(lq) * (lq - lp) for lp, lq in zip(log_p, log_q)))
    sym_kl = max(kl_pq, kl_qp)

    top1_off = max(range(len(v_off)), key=lambda idx: v_off[idx])
    top1_on = max(range(len(v_on)), key=lambda idx: v_on[idx])
    top2_margin_off = compute_top2_margin(v_off)
    eff_margin = max(top2_margin_off, 1e-6)
    mw_kl_risk = float(sym_kl) / (eff_margin * eff_margin)
    max_abs = max(abs(a - b) for a, b in zip(v_off, v_on))
    cos = _cosine_similarity(v_off, v_on)

    kl_ok = bool(sym_kl <= kl_tol_v)
    diff_ok = True if max_diff_v is None else bool(max_abs <= max_diff_v)
    return {
        "prompt_id": _clean_ascii(prompt_id),
        "vocab_n": len(v_off),
        "kl_off_to_on": float(kl_pq),
        "kl_on_to_off": float(kl_qp),
        "sym_kl_max": float(sym_kl),
        "kl_tol": float(kl_tol_v),
        "max_abs_logit_diff": float(max_abs),
        "cosine_similarity": round(cos, 8),
        "top1_off": int(top1_off),
        "top1_on": int(top1_on),
        "top1_match": bool(top1_off == top1_on),
        "top2_margin_off": float(top2_margin_off),
        "margin_weighted_kl_risk": float(mw_kl_risk),
        "passed": bool(kl_ok and diff_ok),
    }


def compute_top2_margin(logits: Sequence[float]) -> float:
    """Return exact Top-2 logit decision margin m = z_(1) - z_(2) >= 0."""
    vals = _to_float_seq(logits, "logits")
    if len(vals) < 2:
        return 0.0
    top1 = -math.inf
    top2 = -math.inf
    for v in vals:
        if v >= top1:
            top2 = top1
            top1 = v
        elif v > top2:
            top2 = v
    return max(0.0, top1 - top2)


def compute_margin_weighted_kl_risk(
    steps: Sequence[tuple[float, float]],
) -> dict[str, float]:
    """Compute unweighted KL mean, margin-weighted risk sum(d_t / m_t^2), and sandwich ratio.

    Pure-stdlib implementation of Theorem 18a (Apache-2.0, nagisanzenin/nagi-quant-theory).
    Detects when scalar mean KL improves while critical low-margin decision tokens regress.
    """
    if not steps:
        raise ValueError("steps must be non-empty")
    total_d = 0.0
    mw_risk = 0.0
    m_min = math.inf
    m_max = -math.inf
    for idx, (d_t, m_t) in enumerate(steps):
        d_f = _validate_nonneg_finite(d_t, f"steps[{idx}].kl", min_val=0.0)
        m_f = _validate_nonneg_finite(m_t, f"steps[{idx}].margin", min_val=0.0)
        if m_f <= 0.0:
            raise ValueError(f"steps[{idx}].margin must be strictly positive, got {m_t!r}")
        total_d += d_f
        mw_risk += d_f / (m_f * m_f)
        if m_f < m_min:
            m_min = m_f
        if m_f > m_max:
            m_max = m_f
    mean_unw = total_d / float(len(steps))
    envelope_ratio = (m_max * m_max) / (m_min * m_min)
    return {
        "n_steps": float(len(steps)),
        "mean_kl": float(mean_unw),
        "margin_weighted_risk": float(mw_risk),
        "min_margin": float(m_min),
        "max_margin": float(m_max),
        "envelope_ratio": float(envelope_ratio),
    }


def compute_goodhart_inversion_window(
    wc: float,
    woff: float,
    alpha: float,
    beta: float,
    delta_c: float,
) -> dict[str, Any]:
    """Compute multi-channel Goodhart proxy inversion cone and proportionality collapse (T18b).

    Pure-stdlib implementation (Apache-2.0, nagisanzenin/nagi-quant-theory).
    Flags when a proxy S = alpha*L_c + beta*L_off can strictly improve while true risk
    R = wc*L_c + woff*L_off degrades. Exact proportionality (alpha*woff == beta*wc)
    collapses the inversion cone to zero.
    """
    for lbl, val in (("wc", wc), ("woff", woff), ("alpha", alpha), ("beta", beta)):
        fv = _validate_nonneg_finite(val, lbl, min_val=0.0)
        if fv <= 0.0:
            raise ValueError(f"{lbl} must be strictly positive, got {val!r}")
    dc = _validate_nonneg_finite(delta_c, "delta_c", min_val=0.0)
    lb = (float(wc) / float(woff)) * dc
    ub = (float(alpha) / float(beta)) * dc
    is_prop = math.isclose(float(alpha) * float(woff), float(beta) * float(wc), rel_tol=1e-12, abs_tol=1e-15)
    nonempty = (dc > 0.0) and (ub > lb) and (not is_prop)
    return {
        "lower_bound": float(lb),
        "upper_bound": float(ub),
        "cone_width": float(ub - lb) if nonempty else 0.0,
        "is_proportional": bool(is_prop),
        "zero_inversion_guaranteed": bool(is_prop),
        "inversion_cone_nonempty": bool(nonempty),
    }


def detect_moe_router_nearties(
    router_events: Sequence[Mapping[str, Any]],
    *,
    default_top_k: int = 8,
    eps: float = 1e-5,
) -> dict[str, Any]:
    """Detect Top-K MoE boundary near-ties (|logit_k - logit_{k+1}| < eps) across layers/tokens."""
    tol = _validate_nonneg_finite(eps, "router_tie_eps", min_val=0.0)
    if int(default_top_k) < 1:
        raise ValueError(f"default_top_k must be >= 1, got {default_top_k!r}")
    analyzed: list[dict[str, Any]] = []
    near_tie_count = 0
    router_flip_count = 0
    explained_flips = 0
    unexplained_flips = 0
    min_margin: float | None = None

    for idx, ev in enumerate(router_events):
        layer = int(ev.get("layer", idx))
        token_pos = int(ev.get("token_pos", 0))
        top_k = int(ev.get("top_k", default_top_k))
        if top_k < 1:
            raise ValueError(f"router_events[{idx}] top_k must be >= 1, got {top_k!r}")
        raw_logits = ev.get("logits_off", ev.get("logits"))
        if raw_logits is None:
            raise ValueError(f"router_events[{idx}] missing 'logits' / 'logits_off'")
        logits_off = _to_float_seq(raw_logits, f"router_events[{idx}].logits_off")
        if len(logits_off) <= top_k:
            raise ValueError(f"router_events[{idx}] has {len(logits_off)} experts <= top_k={top_k}")

        ranked_off = sorted(enumerate(logits_off), key=lambda pair: (-pair[1], pair[0]))
        kth_val = ranked_off[top_k - 1][1]
        k1_val = ranked_off[top_k][1]
        margin = abs(kth_val - k1_val)
        is_near_tie = bool(margin < tol)
        if min_margin is None or margin < min_margin:
            min_margin = margin

        ids_off_raw = ev.get("selected_off", ev.get("ids_off"))
        ids_off = [int(x) for x in ids_off_raw] if ids_off_raw is not None else [p[0] for p in ranked_off[:top_k]]
        if len(ids_off) != top_k or len(set(ids_off)) != top_k:
            raise ValueError(f"router_events[{idx}] ids_off must contain {top_k} unique expert IDs, got {ids_off!r}")

        ids_on_raw = ev.get("selected_on", ev.get("ids_on"))
        if ids_on_raw is not None:
            ids_on = [int(x) for x in ids_on_raw]
        elif ev.get("logits_on") is not None:
            logits_on = _to_float_seq(ev["logits_on"], f"router_events[{idx}].logits_on")
            if len(logits_on) != len(logits_off):
                raise ValueError(
                    f"router_events[{idx}] logits_on length {len(logits_on)} != logits_off length {len(logits_off)}"
                )
            ranked_on = sorted(enumerate(logits_on), key=lambda pair: (-pair[1], pair[0]))
            ids_on = [p[0] for p in ranked_on[:top_k]]
        else:
            ids_on = list(ids_off)
        if len(ids_on) != top_k or len(set(ids_on)) != top_k:
            raise ValueError(f"router_events[{idx}] ids_on must contain {top_k} unique expert IDs, got {ids_on!r}")

        flipped = bool((set(ids_off) != set(ids_on)) or bool(ev.get("router_flipped", False)))
        if is_near_tie:
            near_tie_count += 1
        if flipped:
            router_flip_count += 1
            if is_near_tie:
                explained_flips += 1
            else:
                unexplained_flips += 1

        analyzed.append(
            {
                "layer": layer,
                "token_pos": token_pos,
                "top_k": top_k,
                "kth_expert_id": int(ranked_off[top_k - 1][0]),
                "k1_expert_id": int(ranked_off[top_k][0]),
                "boundary_margin": float(margin),
                "near_tie": is_near_tie,
                "ids_off": ids_off,
                "ids_on": ids_on,
                "router_flipped": flipped,
            }
        )

    return {
        "n_events": len(analyzed),
        "eps": tol,
        "near_tie_detected": bool(near_tie_count > 0),
        "near_tie_count": near_tie_count,
        "router_flip_count": router_flip_count,
        "explained_flips": explained_flips,
        "unexplained_flips": unexplained_flips,
        "min_boundary_margin": float(min_margin) if min_margin is not None else None,
        "affected_layers": sorted({int(e["layer"]) for e in analyzed if e["near_tie"]}),
        "events": analyzed,
    }


def evaluate_three_stage_parity(
    *,
    op_checks: Sequence[Mapping[str, Any]] | None = None,
    step0_checks: Sequence[Mapping[str, Any]] | None = None,
    router_events: Sequence[Mapping[str, Any]] | None = None,
    token_exact_match: bool | None = None,
    ppl_off: float | None = None,
    ppl_on: float | None = None,
    nmse_margin_factor: float = 1.05,
    abs_floor_nmse: float = 1e-6,
    kl_tol: float = 1e-4,
    router_tie_eps: float = 1e-5,
    ppl_tol: float = 0.005,
    top_k: int = 8,
) -> dict[str, Any]:
    """Run unified 3-stage MoE-aware parity evaluation and return structured verdict."""
    nmse_margin_v = _validate_nonneg_finite(nmse_margin_factor, "nmse_margin_factor", min_val=1.0)
    abs_floor_v = _validate_nonneg_finite(abs_floor_nmse, "abs_floor_nmse", min_val=0.0)
    kl_tol_v = _validate_nonneg_finite(kl_tol, "kl_tol", min_val=0.0)
    tie_eps_v = _validate_nonneg_finite(router_tie_eps, "router_tie_eps", min_val=0.0)
    ppl_tol_v = _validate_nonneg_finite(ppl_tol, "ppl_tol", min_val=0.0)
    if int(top_k) < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k!r}")

    stage1_results: list[dict[str, Any]] = []
    for idx, item in enumerate(op_checks or ()):
        stage1_results.append(
            compute_op_nmse(
                item["ref_fp32"],
                item["cand"],
                name=str(item.get("name", f"op_{idx}")),
                upstream=item.get("upstream"),
                upstream_nmse=item.get("upstream_nmse"),
                margin_factor=float(item.get("margin_factor", nmse_margin_v)),
                abs_floor_nmse=float(item.get("abs_floor_nmse", abs_floor_v)),
            )
        )
    stage1_pass = all(r["passed"] for r in stage1_results)

    stage2_results: list[dict[str, Any]] = []
    for idx, item in enumerate(step0_checks or ()):
        stage2_results.append(
            compute_step0_logits_kl(
                item["logits_off"],
                item["logits_on"],
                prompt_id=str(item.get("prompt_id", f"prompt_{idx}")),
                kl_tol=float(item.get("kl_tol", kl_tol_v)),
                max_diff_tol=item.get("max_diff_tol"),
            )
        )
    stage2_kl_pass = all(r["passed"] for r in stage2_results)
    stage2_top1_all_match = all(r["top1_match"] for r in stage2_results)

    stage3_router = detect_moe_router_nearties(
        router_events or (),
        default_top_k=int(top_k),
        eps=tie_eps_v,
    )

    ppl_delta: float | None = None
    ppl_pass: bool | None = None
    if ppl_off is not None and ppl_on is not None:
        po = float(ppl_off)
        pn = float(ppl_on)
        if not (math.isfinite(po) and math.isfinite(pn)):
            raise ValueError("ppl_off and ppl_on must be finite numbers")
        ppl_delta = round(pn - po, 6)
        ppl_pass = bool(abs(pn - po) <= ppl_tol_v)

    has_evidence = bool(
        stage1_results
        or stage2_results
        or (stage3_router["n_events"] > 0)
        or (token_exact_match is not None)
        or (ppl_pass is not None)
    )

    has_mismatch = (
        (token_exact_match is False)
        or (not stage2_top1_all_match)
        or (stage3_router["router_flip_count"] > 0)
    )
    explained_near_tie = bool(
        stage3_router["near_tie_detected"]
        and stage3_router["router_flip_count"] > 0
        and stage3_router["unexplained_flips"] == 0
    )

    routed_to_ppl = False
    stage_failed: str | None = None
    if not has_evidence:
        verdict = "INCONCLUSIVE"
        passed = False
        stage_failed = "no_evidence"
        summary = "No parity checks provided; cannot certify PASS_EXACT without evidence."
    elif not stage1_pass:
        verdict = "FAIL_OP_NMSE"
        passed = False
        stage_failed = "stage1_op_nmse"
        summary = "Stage-1 single-op NMSE vs CPU FP32 exceeded upstream tolerance."
    elif stage3_router["unexplained_flips"] > 0:
        verdict = "FAIL_UNEXPLAINED_ROUTER_FLIP"
        passed = False
        stage_failed = "stage3_moe_router"
        summary = (
            f"Detected {stage3_router['unexplained_flips']} MoE router flip(s) with margin "
            f">= {tie_eps_v:.1e} (not attributable to near-tie rounding)."
        )
    elif not stage2_kl_pass:
        verdict = "FAIL_STEP0_LOGITS"
        passed = False
        stage_failed = "stage2_step0_logits"
        summary = f"Stage-2 Step-0 symmetric KL exceeded kl_tol={kl_tol_v:.1e}."
    elif has_mismatch and explained_near_tie:
        routed_to_ppl = True
        if ppl_pass is True:
            verdict = "ROUTED_TO_PPL_PASS"
            passed = True
            summary = (
                f"MoE Top-K near-tie (<{tie_eps_v:.1e} at layer(s) "
                f"{stage3_router['affected_layers']}) triggered router flip; "
                f"|Delta PPL|={abs(ppl_delta):.5f} <= {ppl_tol_v:.3f} verified ZERO quality loss."
            )
        elif ppl_pass is False:
            verdict = "FAIL_PPL_DRIFT"
            passed = False
            stage_failed = "stage3_ppl_gate"
            summary = (
                f"Near-tie router flip escalated to PPL gate and FAILED: "
                f"|Delta PPL|={abs(ppl_delta):.5f} > {ppl_tol_v:.3f}."
            )
        else:
            verdict = "NEEDS_PPL_VERIFICATION"
            passed = False
            stage_failed = "stage3_ppl_required"
            summary = (
                f"MoE Top-K near-tie (<{tie_eps_v:.1e}) detected; run "
                f"|Delta PPL| <= {ppl_tol_v:.3f} verification to certify zero quality loss."
            )
    elif has_mismatch:
        verdict = "FAIL_TOKEN_MISMATCH"
        passed = False
        stage_failed = "stage2_step0_logits"
        summary = "Token or Top-1 mismatch without an explained near-tie router boundary."
    elif ppl_pass is False:
        verdict = "FAIL_PPL_DRIFT"
        passed = False
        stage_failed = "stage3_ppl_gate"
        summary = f"|Delta PPL|={abs(ppl_delta):.5f} > {ppl_tol_v:.3f}."
    else:
        verdict = "PASS_EXACT"
        passed = True
        summary = "All parity stages passed cleanly with zero unexplained divergence."

    max_nmse = max((r["nmse"] for r in stage1_results), default=0.0)
    max_kl = max((r["sym_kl_max"] for r in stage2_results), default=0.0)
    mw_summary: dict[str, float] | None = None
    if stage2_results:
        mw_steps = [
            (float(r["sym_kl_max"]), max(float(r.get("top2_margin_off", 0.0)), 1e-6))
            for r in stage2_results
        ]
        mw_summary = compute_margin_weighted_kl_risk(mw_steps)

    return {
        "schema_version": PARITY_GATE_SCHEMA_VERSION,
        "verdict": verdict,
        "passed": passed,
        "routed_to_ppl": routed_to_ppl,
        "stage_failed": stage_failed,
        "summary": summary,
        "thresholds": {
            "nmse_margin_factor": float(nmse_margin_factor),
            "abs_floor_nmse": float(abs_floor_nmse),
            "kl_tol": float(kl_tol),
            "router_tie_eps": float(router_tie_eps),
            "ppl_tol": float(ppl_tol),
            "top_k": int(top_k),
        },
        "stage1_op_nmse": {
            "n_ops": len(stage1_results),
            "passed": stage1_pass,
            "max_nmse": float(max_nmse),
            "ops": stage1_results,
        },
        "stage2_step0_logits": {
            "n_prompts": len(stage2_results),
            "kl_passed": stage2_kl_pass,
            "top1_all_match": stage2_top1_all_match,
            "token_exact_match": token_exact_match,
            "max_kl": float(max_kl),
            "margin_weighted_risk": mw_summary,
            "prompts": stage2_results,
        },
        "stage3_moe_router_and_ppl": {
            **stage3_router,
            "ppl_off": float(ppl_off) if ppl_off is not None else None,
            "ppl_on": float(ppl_on) if ppl_on is not None else None,
            "delta_ppl": ppl_delta,
            "abs_delta_ppl": round(abs(ppl_delta), 6) if ppl_delta is not None else None,
            "ppl_passed": ppl_pass,
        },
    }


def evaluate_parity_from_payload(payload: Mapping[str, Any], **overrides: Any) -> dict[str, Any]:
    """Convenience adapter accepting a JSON payload dict with optional CLI threshold overrides."""
    kwargs: dict[str, Any] = {
        "op_checks": payload.get("op_checks") or payload.get("ops") or (),
        "step0_checks": payload.get("step0_checks") or payload.get("step0_logits") or (),
        "router_events": payload.get("router_events") or payload.get("moe_router_events") or (),
        "token_exact_match": payload.get("token_exact_match"),
        "ppl_off": payload.get("ppl_off"),
        "ppl_on": payload.get("ppl_on"),
    }
    for key in ("nmse_margin_factor", "abs_floor_nmse", "kl_tol", "router_tie_eps", "ppl_tol", "top_k"):
        if overrides.get(key) is not None:
            kwargs[key] = overrides[key]
        elif payload.get(key) is not None:
            kwargs[key] = payload[key]
    return evaluate_three_stage_parity(**kwargs)


def parity_gate_to_json(report: Mapping[str, Any]) -> str:
    """Serialize 3-stage parity report as strict finite JSON (allow_nan=False)."""
    return json.dumps(report, indent=2, allow_nan=False) + "\n"


def render_parity_gate_ascii(report: Mapping[str, Any], *, max_width: int = 78) -> str:
    """Render concise pure-ASCII 3-Stage MoE-Aware Parity Gate table (<= 78 cols)."""
    w = max(64, min(78, int(max_width)))
    inner = w - 4
    bar = "+" + "-" * (w - 2) + "+"

    def _row(txt: str) -> str:
        c = _clean_ascii(txt)
        if len(c) > inner:
            c = c[: inner - 3] + "..."
        return f"| {c:<{inner}} |"

    s1 = report.get("stage1_op_nmse") or {}
    s2 = report.get("stage2_step0_logits") or {}
    s3 = report.get("stage3_moe_router_and_ppl") or {}
    status = "PASS" if report.get("passed") else "FAIL"
    lines = [
        bar,
        _row(f"ROOFLAB 3-STAGE MOE PARITY GATE | {status}: {report.get('verdict', 'UNKNOWN')}"),
        bar,
        _row(
            f"Stage 1 (Op NMSE) : ops={s1.get('n_ops', 0)} pass={s1.get('passed')} "
            f"max_nmse={float(s1.get('max_nmse') or 0.0):.2e}"
        ),
        _row(
            f"Stage 2 (Step-0)  : prompts={s2.get('n_prompts', 0)} kl_pass={s2.get('kl_passed')} "
            f"max_KL={float(s2.get('max_kl') or 0.0):.2e}"
        ),
        _row(
            f"Stage 3 (MoE Tie) : events={s3.get('n_events', 0)} ties={s3.get('near_tie_count', 0)} "
            f"flips={s3.get('router_flip_count', 0)} unexp={s3.get('unexplained_flips', 0)}"
        ),
    ]
    if s3.get("delta_ppl") is not None:
        lines.append(
            _row(
                f"PPL Verification  : off={s3.get('ppl_off')} on={s3.get('ppl_on')} "
                f"delta={float(s3.get('delta_ppl')):+.5f} pass={s3.get('ppl_passed')}"
            )
        )
    lines.append(_row(f"Note: {report.get('summary', '')}"))
    lines.append(bar)
    return "\n".join(lines) + "\n"
