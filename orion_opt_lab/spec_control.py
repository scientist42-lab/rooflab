"""Law 5: Online EWMA Speculative Acceptance & Renewal-Reward Dynamic K*(t) Control.

Replaces hardcoded static domain acceptance priors with:
  1. Online EWMA per-position acceptance estimator computing empirical survival
     curve pi_j = prod_{i=1..j} alpha_i(t) and E[tau(K)] = 1 + sum_{j=1..K} pi_j.
  2. Exact Theorem 3 Renewal-Reward TPOT(K) solver supporting dense models, MoE
     Coupon-Collector verify scaling, W8 PipeSpec overlap theta_ovl(K), and rollback.
  3. Two-threshold hysteresis dynamic K*(t) controller preventing oscillation and
     truncating immediately on low-acceptance OOV cliffs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Sequence


def expected_unique_experts_cc(n_experts: int, k_active: int, batch_b: int, gamma: float = 0.31) -> float:
    """Coupon-Collector MoE active expert fan-out U_eff(B) with routing correlation gamma in [0, 1].

    Uses the exact same correlation convention as dag_solver.cc_logged_bytes_dedup:
      - gamma = 0.0 -> independent uniform routing (U_unif)
      - gamma = 1.0 -> fully correlated identical routing (k_active)
      - U_eff(B) = k_active + (1 - gamma) * (U_unif - k_active).
    """
    if n_experts <= 1 or k_active <= 0:
        return 1.0
    p_miss = max(0.0, 1.0 - float(k_active) / float(n_experts))
    u_unif = float(n_experts) * (1.0 - (p_miss ** max(1, int(batch_b))))
    g_corr = max(0.0, min(1.0, float(gamma)))
    return float(k_active) + (1.0 - g_corr) * max(0.0, u_unif - float(k_active))


class EwmaAcceptanceEstimator:
    """Online EWMA estimator of per-position draft acceptance alpha_i(t)."""

    def __init__(self, *, k_max: int = 8, ewma_eta: float = 0.15, initial_alpha: float | None = None) -> None:
        self.k_max = max(1, int(k_max))
        self.ewma_eta = max(0.01, min(1.0, float(ewma_eta)))
        self.n_updates = 0
        self._has_prior = initial_alpha is not None
        self._calibrated = self._has_prior
        seed = max(0.0, min(0.999, float(initial_alpha))) if initial_alpha is not None else 0.0
        self._ewma_acc = seed if self._has_prior else 0.0
        self._ewma_tested = 1.0 if self._has_prior else 0.0
        self.alpha_scalar = seed
        self.alpha_pos = [seed] * self.k_max
        self.pos_counts = [0] * self.k_max

    @property
    def is_calibrated(self) -> bool:
        return self._calibrated

    def update(self, drafted_k: int, accepted_count: int) -> None:
        k = max(0, min(self.k_max, int(drafted_k)))
        if k == 0:
            return
        acc = max(0, min(k, int(accepted_count)))
        # Only positions 0..min(k, acc+1)-1 were reached/tested; tail beyond first rejection is unreached.
        n_tested = min(k, acc + 1)
        if not self._calibrated:
            self._ewma_acc = float(acc)
            self._ewma_tested = float(n_tested)
            self._calibrated = True
        else:
            self._ewma_acc = (1.0 - self.ewma_eta) * self._ewma_acc + self.ewma_eta * float(acc)
            self._ewma_tested = (1.0 - self.ewma_eta) * self._ewma_tested + self.ewma_eta * float(n_tested)
        self.alpha_scalar = max(0.0, min(0.9999, self._ewma_acc / max(1e-9, self._ewma_tested)))
        for i in range(n_tested):
            hit = 1.0 if i < acc else 0.0
            if self.pos_counts[i] == 0 and not self._has_prior:
                self.alpha_pos[i] = hit
            else:
                self.alpha_pos[i] = (1.0 - self.ewma_eta) * self.alpha_pos[i] + self.ewma_eta * hit
            self.pos_counts[i] += 1
        self.n_updates += 1

    def survival_curve(self, k: int) -> list[float]:
        out, prod = [], 1.0
        for i in range(max(0, int(k))):
            a_i = self.alpha_pos[i] if (i < len(self.alpha_pos) and self.pos_counts[i] > 0) else self.alpha_scalar
            prod *= max(0.0, min(0.9999, a_i))
            out.append(prod)
        return out

    def expected_accepted(self, k: int) -> float:
        return 1.0 + sum(self.survival_curve(k))


@dataclass(frozen=True)
class SpecControlResult:
    optimal_k: int
    tpot_plain_ms: float
    tpot_optimal_ms: float
    expected_speedup: float
    expected_accepted_tokens: float
    beats_plain_decode: bool
    alpha_effective: float
    calibrated: bool
    curve: tuple[dict[str, float], ...]


def make_moe_verify_cost_fn(
    *, t_verify_base_ms: float, expert_count: int = 0, experts_active: int = 0,
    expert_time_share: float = 0.0, gamma: float = 0.31, per_token_overhead_frac: float = 0.02,
) -> Callable[[int], float]:
    base = max(1e-6, float(t_verify_base_ms))
    share = max(0.0, min(1.0, float(expert_time_share)))
    is_moe = expert_count > 1 and experts_active > 0 and share > 0.0

    def _cost(batch_b: int) -> float:
        b = max(1, int(batch_b))
        if b == 1:
            return base
        ovh = 1.0 + max(0.0, per_token_overhead_frac) * (b - 1)
        if not is_moe:
            return base * ovh
        u_eff = expected_unique_experts_cc(expert_count, experts_active, b, gamma=gamma)
        return base * ((1.0 - share) + share * (u_eff / float(experts_active))) * ovh

    return _cost


def expected_tpot(
    k: int, *, t_verify_fn: Callable[[int], float], t_draft_step_ms: float,
    survival_probs: Sequence[float], overlap_frac: float = 0.0, rollback_ms: float = 0.0,
) -> dict[str, float]:
    kk = max(0, int(k))
    t_plain = max(1e-6, float(t_verify_fn(1)))
    if kk == 0:
        return {"k": 0.0, "step_ms": round(t_plain, 4), "expected_tokens": 1.0, "tpot_ms": round(t_plain, 4), "speedup": 1.0}
    pis = list(survival_probs[:kk])
    e_tau = 1.0 + sum(pis)
    p_rej = max(0.0, min(1.0, 1.0 - (pis[-1] if pis else 0.0)))
    step_ms = (1.0 - max(0.0, min(1.0, float(overlap_frac)))) * (kk * max(0.0, float(t_draft_step_ms))) + max(1e-6, float(t_verify_fn(kk + 1))) + p_rej * max(0.0, float(rollback_ms))
    tpot = step_ms / max(1.0, e_tau)
    return {"k": float(kk), "step_ms": round(step_ms, 4), "expected_tokens": round(e_tau, 4), "tpot_ms": round(tpot, 4), "speedup": round(t_plain / max(1e-9, tpot), 4)}


def solve_optimal_k(
    *, t_verify_base_ms: float, t_draft_step_ms: float, k_max: int = 8,
    alpha: float | None = None, estimator: EwmaAcceptanceEstimator | None = None,
    t_verify_fn: Callable[[int], float] | None = None, overlap_frac: float = 0.0, rollback_ms: float = 0.0,
) -> SpecControlResult:
    km = max(0, int(k_max))
    v_fn = t_verify_fn or (lambda b: max(1e-6, float(t_verify_base_ms)) * (1.0 + 0.02 * (b - 1)))
    t_plain = max(1e-6, float(v_fn(1)))
    if estimator is not None:
        cal = estimator.is_calibrated
        pis = estimator.survival_curve(km) if cal else [0.0] * km
        eff_a = estimator.alpha_scalar if cal else 0.0
    elif alpha is not None:
        cal = True
        eff_a = max(0.0, min(0.9999, float(alpha)))
        pis = [eff_a ** j for j in range(1, km + 1)]
    else:
        cal, pis, eff_a = False, [0.0] * km, 0.0

    best = expected_tpot(0, t_verify_fn=v_fn, t_draft_step_ms=t_draft_step_ms, survival_probs=pis)
    rows = [best]
    if cal:
        for kk in range(1, km + 1):
            cand = expected_tpot(kk, t_verify_fn=v_fn, t_draft_step_ms=t_draft_step_ms, survival_probs=pis, overlap_frac=overlap_frac, rollback_ms=rollback_ms)
            rows.append(cand)
            if cand["tpot_ms"] < best["tpot_ms"] - 1e-6:
                best = cand
    opt_k = int(best["k"])
    return SpecControlResult(opt_k, round(t_plain, 4), best["tpot_ms"], best["speedup"], best["expected_tokens"], opt_k > 0 and best["speedup"] > 1.0001, round(eff_a, 4), cal, tuple(rows))


class SpeculativeKController:
    """Online dynamic K*(t) controller with hysteresis deadband against oscillation."""

    def __init__(
        self, *, t_verify_base_ms: float, t_draft_step_ms: float, k_max: int = 8, initial_k: int = 3,
        ewma_eta: float = 0.20, hysteresis_margin_pct: float = 2.0, min_dwell_steps: int = 2,
        t_verify_fn: Callable[[int], float] | None = None, overlap_frac: float = 0.0, rollback_ms: float = 0.0,
    ) -> None:
        self.k_max = max(1, int(k_max))
        self.current_k = max(0, min(self.k_max, int(initial_k)))
        self.t_verify_base_ms, self.t_draft_step_ms = float(t_verify_base_ms), float(t_draft_step_ms)
        self.hysteresis_margin_pct, self.min_dwell_steps = max(0.0, float(hysteresis_margin_pct)), max(1, int(min_dwell_steps))
        self.t_verify_fn, self.overlap_frac, self.rollback_ms = t_verify_fn, float(overlap_frac), float(rollback_ms)
        self.estimator = EwmaAcceptanceEstimator(k_max=self.k_max, ewma_eta=ewma_eta)
        self._steps_at_k = 0

    def step(self, drafted_k: int, accepted_count: int) -> dict[str, Any]:
        self.estimator.update(drafted_k, accepted_count)
        self._steps_at_k += 1
        sol = solve_optimal_k(
            t_verify_base_ms=self.t_verify_base_ms, t_draft_step_ms=self.t_draft_step_ms, k_max=self.k_max,
            estimator=self.estimator, t_verify_fn=self.t_verify_fn, overlap_frac=self.overlap_frac, rollback_ms=self.rollback_ms,
        )
        cur_row = next((r for r in sol.curve if int(r["k"]) == self.current_k), sol.curve[0])
        gain_pct = 100.0 * (cur_row["tpot_ms"] - sol.tpot_optimal_ms) / max(1e-9, cur_row["tpot_ms"])
        changed = False
        if sol.optimal_k != self.current_k and self._steps_at_k >= self.min_dwell_steps:
            if (sol.optimal_k < self.current_k and cur_row["tpot_ms"] > sol.tpot_plain_ms) or gain_pct >= self.hysteresis_margin_pct:
                self.current_k, self._steps_at_k, changed = sol.optimal_k, 0, True
        return {
            "current_k": self.current_k, "recommended_k": sol.optimal_k, "changed": changed,
            "alpha_ewma": sol.alpha_effective, "tpot_ms": sol.tpot_optimal_ms if changed else cur_row["tpot_ms"],
            "expected_speedup": sol.expected_speedup,
        }


def spec_result_to_dict(res: SpecControlResult) -> dict[str, Any]:
    return asdict(res)


def make_silicon_verify_cost_fn(
    model: Any,
    *,
    t_verify_base_ms: float,
    n_gpu_launches: int = 0,
    use_cuda_graph: bool = True,
    expert_count: int = 0,
    experts_active: int = 0,
    expert_time_share: float = 0.0,
    gamma: float = 0.31,
    per_token_overhead_frac: float = 0.02,
) -> Callable[[int], float]:
    """Build MoE/dense verify cost function incorporating Layer-0 v2 split LogGP launch overhead."""
    from .dag_solver import loggp_control_us

    ctrl_ms = loggp_control_us(n_gpu_launches, model, use_cuda_graph=use_cuda_graph) / 1000.0
    base_fn = make_moe_verify_cost_fn(
        t_verify_base_ms=max(1e-6, float(t_verify_base_ms)),
        expert_count=expert_count,
        experts_active=experts_active,
        expert_time_share=expert_time_share,
        gamma=gamma,
        per_token_overhead_frac=per_token_overhead_frac,
    )

    def _cost(batch_b: int) -> float:
        return base_fn(batch_b) + ctrl_ms

    return _cost
