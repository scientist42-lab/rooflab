"""Canonical GatePolicy & Unified Statistical/Hygiene Verdict Helper (`rooflab v0.8`).

Pure Python >= 3.10 standard library (zero external dependencies, zero em/en-dashes).
Unifies the statistical, parity, and memory-hygiene gate contract across:
  - `rooflab.stats_gate` (`analyze_paired_ab`)
  - `rooflab.test_runner` (`run_oneshot_gate`)
  - `rooflab.evolve` (`EvolutionGatePolicy` / `_evaluate_stage_gate`)
  - `rooflab.ledger` (`check_invariants`)

Eliminates the `p_perm = 0.0312` vs `2/64 = 0.03125` knife-edge bug by encoding
`max_p_perm = 1.0 / 32.0` (`0.03125` exact) with floating-point tolerance.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

__all__ = [
    "DEFAULT_GATE_POLICY",
    "GatePolicy",
    "GateVerdictResult",
    "evaluate_gate_verdict",
    "p_perm_passes",
]

P_PERM_FLOAT_TOL: float = 1e-12


@dataclass(frozen=True)
class GatePolicy:
    """Single canonical acceptance policy for performance and parity gates."""

    min_pairs: int = 6
    max_p_perm: float = 1.0 / 32.0  # 2 / 64 = 0.03125 exact for N=6 two-sided sign-flip
    min_delta_pct: float = 1.5
    max_kld: float = 1e-4
    max_abs_logprob_diff: float = 1e-2
    min_top1_agreement: float = 0.95
    require_zero_vmswap: bool = True
    require_zero_majflt: bool = True
    require_real_warmup: bool = True
    min_warmup_tokens: int = 128

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_GATE_POLICY = GatePolicy()


@dataclass(frozen=True)
class GateVerdictResult:
    """Structured outcome from unified GatePolicy evaluation."""

    passed: bool
    verdict: str  # STAT_WIN, STAT_REGRESSION, VOID_CONFOUND, DRIFT_CONTAMINATED, PARITY_FAIL, HYGIENE_FAIL, NEUTRAL_OR_UNDERPOWERED
    reasons: tuple[str, ...]
    falsifiable: bool
    p_perm_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "verdict": self.verdict,
            "reasons": list(self.reasons),
            "falsifiable": self.falsifiable,
            "p_perm_ok": self.p_perm_ok,
        }


def p_perm_passes(
    p_perm: float | None,
    *,
    max_p_perm: float = DEFAULT_GATE_POLICY.max_p_perm,
    tol: float = P_PERM_FLOAT_TOL,
) -> bool:
    """Return True iff p_perm is finite and <= max_p_perm within float tolerance."""
    if p_perm is None or isinstance(p_perm, bool):
        return False
    val = float(p_perm)
    if not math.isfinite(val):
        return False
    return val <= (float(max_p_perm) + float(tol))


def evaluate_gate_verdict(
    *,
    n_pairs: int,
    mean_delta_pct: float | None,
    p_perm: float | None,
    ci_low_pct: float | None = None,
    ci_high_pct: float | None = None,
    noise_floor_pct: float | None = None,
    confound_warning: bool = False,
    drift_warning: bool = False,
    position_bias_contaminated: bool = False,
    parity_ok: bool = True,
    kld_delta: float | None = None,
    vmswap_kb: int | None = 0,
    majflt_delta: int | None = 0,
    warmup_executed: bool = True,
    policy: GatePolicy = DEFAULT_GATE_POLICY,
    min_delta_override_pct: float | None = None,
) -> GateVerdictResult:
    """Evaluate unified GatePolicy rules across statistical, parity, and hygiene dimensions."""
    reasons: list[str] = []
    min_delta = (
        float(min_delta_override_pct)
        if min_delta_override_pct is not None
        else float(policy.min_delta_pct)
    )

    if policy.require_zero_vmswap and (vmswap_kb is None or int(vmswap_kb) > 0):
        reasons.append(f"SWAP_DELTA_NONZERO ({vmswap_kb})")
    if policy.require_zero_majflt and majflt_delta is not None and int(majflt_delta) > 0:
        reasons.append(f"MAJFLT_DELTA_EXCEEDED ({majflt_delta})")
    if policy.require_real_warmup and not warmup_executed:
        reasons.append("WARMUP_NOT_EXECUTED")
    if not parity_ok:
        reasons.append("PARITY_MISMATCH")
    if kld_delta is not None and math.isfinite(float(kld_delta)) and float(kld_delta) > policy.max_kld:
        reasons.append(f"KLD_EXCEEDED ({float(kld_delta):.6f} > {policy.max_kld:.6f})")

    if confound_warning:
        reasons.append("VOID_CONFOUND")
        return GateVerdictResult(False, "VOID_CONFOUND", tuple(reasons), False, False)
    if drift_warning:
        reasons.append("DRIFT_CONTAMINATED")
        return GateVerdictResult(False, "DRIFT_CONTAMINATED", tuple(reasons), False, False)
    if position_bias_contaminated:
        reasons.append("POSITION_BIAS_CONTAMINATED")
        return GateVerdictResult(False, "VOID_CONFOUND", tuple(reasons), False, False)

    if int(n_pairs) < int(policy.min_pairs):
        reasons.append(f"INSUFFICIENT_PAIRS ({n_pairs} < {policy.min_pairs})")

    if mean_delta_pct is None or not math.isfinite(float(mean_delta_pct)):
        reasons.append("MISSING_DELTA")
        return GateVerdictResult(False, "NEUTRAL_OR_UNDERPOWERED", tuple(reasons), False, False)

    mean_d = float(mean_delta_pct)
    p_ok = p_perm_passes(p_perm, max_p_perm=policy.max_p_perm)
    if not p_ok:
        reasons.append(f"P_PERM_EXCEEDED ({p_perm} > {policy.max_p_perm})")

    ci_pos = ci_low_pct is None or float(ci_low_pct) > 0.0
    if not ci_pos:
        reasons.append(f"CI_INCLUDES_ZERO (ci_low={ci_low_pct})")

    floor_ok = noise_floor_pct is None or mean_d > float(noise_floor_pct)
    if not floor_ok:
        reasons.append(f"BELOW_NOISE_FLOOR ({mean_d:.3f}% <= {noise_floor_pct}%)")

    min_delta_ok = mean_d >= min_delta
    if not min_delta_ok:
        reasons.append(f"BELOW_MIN_DELTA ({mean_d:.3f}% < {min_delta:.3f}%)")

    if ci_high_pct is not None and float(ci_high_pct) < 0.0 and (
        noise_floor_pct is None or abs(mean_d) > float(noise_floor_pct)
    ):
        reasons.append(f"STAT_REGRESSION (delta={mean_d:+.3f}%)")
        return GateVerdictResult(False, "STAT_REGRESSION", tuple(reasons), True, p_ok)

    if not reasons:
        return GateVerdictResult(True, "STAT_WIN", (), False, True)

    if not parity_ok or any(r.startswith("KLD_EXCEEDED") for r in reasons):
        return GateVerdictResult(False, "PARITY_FAIL", tuple(reasons), True, p_ok)
    if any(r.startswith(("SWAP_", "MAJFLT_", "WARMUP_")) for r in reasons):
        return GateVerdictResult(False, "HYGIENE_FAIL", tuple(reasons), False, p_ok)

    falsifiable = (int(n_pairs) >= int(policy.min_pairs)) and (mean_d < min_delta or not p_ok)
    return GateVerdictResult(False, "NEUTRAL_OR_UNDERPOWERED", tuple(reasons), falsifiable, p_ok)
