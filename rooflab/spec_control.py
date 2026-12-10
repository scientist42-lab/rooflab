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
import math
from typing import Any, Callable, Sequence


def pav_monotone_nondecreasing(
    values: Sequence[float],
    weights: Sequence[float] | None = None,
) -> list[float]:
    """Exact O(n) Pool Adjacent Violators (PAV) isotonic regression (non-decreasing).

    Matches llama.cpp orion_spec_pav_monotone(): guarantees V(1) <= V(2) <= ... <= V(B_max)
    under measurement noise while faithfully preserving sharp upward cliffs (e.g. 144 MiB
    skip_low_vram or S1b B>8 verify step jumps).
    """
    n = len(values)
    if n == 0:
        return []
    ws = [1.0] * n if weights is None else [max(1e-6, float(w)) for w in weights]
    if len(ws) != n:
        raise ValueError("weights must have the same length as values")

    # Stack of (start_idx, end_idx_exclusive, weighted_sum, weight_sum)
    blocks: list[list[float]] = []
    for i in range(n):
        v = float(values[i])
        w = ws[i]
        blocks.append([float(i), float(i + 1), v * w, w])
        while len(blocks) >= 2:
            prev_mean = blocks[-2][2] / blocks[-2][3]
            cur_mean = blocks[-1][2] / blocks[-1][3]
            if prev_mean > cur_mean:
                top = blocks.pop()
                blocks[-1][1] = top[1]
                blocks[-1][2] += top[2]
                blocks[-1][3] += top[3]
            else:
                break

    out = [0.0] * n
    for s_f, e_f, wsum, wt in blocks:
        mean_val = wsum / wt
        for j in range(int(s_f), int(e_f)):
            out[j] = mean_val
    return out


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


def _zipf_expert_inclusion_probs(n_experts: int, k_active: int, zipf_s: float) -> list[float]:
    """E1: Water-filled per-token inclusion probabilities q_e = min(1, lam * p_e) summing to k_active."""
    e_cnt = max(0, int(n_experts))
    k_act = max(0, min(e_cnt, int(k_active)))
    if e_cnt <= 0 or k_act <= 0:
        return []
    if k_act >= e_cnt:
        return [1.0] * e_cnt
    s_val = max(0.0, float(zipf_s))
    raw = [(e + 1.0) ** (-s_val) for e in range(e_cnt)]
    z = sum(raw)
    p = [r / z for r in raw]
    if float(k_act) * p[0] <= 1.0 + 1e-15:
        return [min(1.0, float(k_act) * pe) for pe in p]

    q = [0.0] * e_cnt
    rem = float(k_act)
    active = list(range(e_cnt))
    while active:
        w = sum(p[i] for i in active)
        if w <= 0.0:
            break
        lam = rem / w
        capped = [i for i in active if lam * p[i] >= 1.0 - 1e-15]
        if not capped:
            for i in active:
                q[i] = min(1.0, lam * p[i])
            break
        for i in capped:
            q[i] = 1.0
        rem -= float(len(capped))
        capped_set = set(capped)
        active = [i for i in active if i not in capped_set]
    return q


def _validate_empirical_counts(
    empirical_counts: Sequence[int | float],
    expert_count: int,
    experts_active: int,
    batch_obs: int,
) -> list[float]:
    """Validate empirical per-expert counts per Contract 3.2: len==E, 0<=c_e<=B_obs, sum==B_obs*k."""
    counts = [float(x) for x in empirical_counts]
    if len(counts) != expert_count:
        raise ValueError(f"empirical_counts length {len(counts)} != expert_count {expert_count}")
    if batch_obs <= 0:
        raise ValueError(f"batch_obs must be > 0, got {batch_obs}")
    for idx, c in enumerate(counts):
        if not math.isfinite(c) or c < -1e-9 or c > float(batch_obs) + 1e-9:
            raise ValueError(f"empirical_counts[{idx}]={c} outside [0, {batch_obs}]")
    expected_sum = float(batch_obs * experts_active)
    actual_sum = sum(counts)
    if abs(actual_sum - expected_sum) > 1e-6 * max(1.0, expected_sum):
        raise ValueError(
            f"empirical_counts sum {actual_sum} != batch_obs*experts_active {expected_sum}"
        )
    return [max(0.0, min(1.0, c / float(batch_obs))) for c in counts]


def _binomial_tail_table(batch_b: int, q: float) -> list[float]:
    """E2: Exact Binomial tail S(m) = P(X >= m) for m = 1..B via pmf recurrence."""
    b = max(1, int(batch_b))
    if q <= 0.0:
        return [0.0] * b
    if q >= 1.0:
        return [1.0] * b
    f = [0.0] * (b + 1)
    if b <= 256 or q < 0.999999:
        pmf = (1.0 - q) ** b
        if pmf > 0.0:
            ratio = q / (1.0 - q)
            for j in range(b + 1):
                f[j] = pmf
                if j < b:
                    pmf *= ((b - j) / (j + 1)) * ratio
        else:
            log_q = math.log(q)
            log_1mq = math.log1p(-q)
            lg_b1 = math.lgamma(b + 1)
            for j in range(b + 1):
                log_p = lg_b1 - math.lgamma(j + 1) - math.lgamma(b - j + 1) + j * log_q + (b - j) * log_1mq
                f[j] = math.exp(log_p) if log_p > -745.0 else 0.0
    s_vec = [0.0] * b
    run = 0.0
    for m in range(b, 0, -1):
        run += f[m]
        s_vec[m - 1] = min(1.0, max(0.0, run))
    return s_vec


def _eval_e1_to_e5(
    batch_b: int,
    expert_count: int,
    experts_active: int,
    q_probs: Sequence[float],
    *,
    sm_count: int,
    ctas_per_expert: int,
    tile_tokens: int | None,
    blocks_per_sm: int,
    kappa_tail: float,
    beta_col: float,
    static_partition: bool,
    chunk_inner: int,
) -> dict[str, Any]:
    """Evaluate exact Weave E2-E5 metrics for a batch B and inclusion vector q_probs."""
    b = max(1, int(batch_b))
    e_cnt = max(1, int(expert_count))
    k_act = max(1, min(e_cnt, int(experts_active)))
    sms = max(1, int(sm_count))
    g_x = max(1, int(ctas_per_expert))
    bps = max(1, int(blocks_per_sm))
    c_width = None if (tile_tokens is None or int(tile_tokens) >= b) else max(1, int(tile_tokens))

    tail_tables = [_binomial_tail_table(b, q) for q in q_probs]
    u_indep = sum(s_vec[0] for s_vec in tail_tables)
    if c_width is None:
        n_pairs = u_indep
    else:
        n_chunks = int(math.ceil(float(b) / float(c_width)))
        n_pairs = sum(s_vec[r * c_width] for s_vec in tail_tables for r in range(n_chunks))
    d_dup = max(0.0, n_pairs - u_indep)
    pair_mult = n_pairs / max(1e-12, u_indep)

    l_lo = sum(1.0 - math.prod(max(0.0, 1.0 - s_vec[m]) for s_vec in tail_tables) for m in range(b))
    l_hi = sum(min(1.0, sum(s_vec[m] for s_vec in tail_tables)) for m in range(b))
    l_lo_floor = float(max(1, int(math.ceil(float(b * k_act) / float(e_cnt)))))
    l_lo = max(l_lo_floor, min(float(b), l_lo))
    l_hi = max(l_lo, min(float(b), l_hi))

    ctas = float(g_x) * n_pairs
    w_cap = float(sms * bps)
    n_w = max(1, int(math.ceil(ctas / max(1.0, w_cap))))
    if c_width is None:
        n_w += max(0, int(math.ceil(l_lo / float(max(1, int(chunk_inner))))) - 1)
    wave_eff = min(1.0, ctas / max(1e-12, float(n_w) * w_cap))
    wave_mult = 1.0 + max(0.0, float(kappa_tail)) * (1.0 / max(1e-12, wave_eff) - 1.0)

    b_col = max(0.0, float(beta_col))
    cbar = float(b * k_act) / max(1e-12, n_pairs)
    c_hot = min(l_lo, float(c_width)) if c_width is not None else l_lo
    w_weight = 1.0 if static_partition else (1.0 / float(n_w))
    strag_mult = 1.0 + max(0.0, (1.0 + b_col * c_hot) / (1.0 + b_col * cbar) - 1.0) * w_weight
    raw_p = pair_mult * strag_mult * wave_mult
    return {
        "u_indep": u_indep,
        "n_pairs": n_pairs,
        "d_dup": d_dup,
        "pair_mult": pair_mult,
        "l_lo": l_lo,
        "l_hi": l_hi,
        "n_w": n_w,
        "wave_eff": wave_eff,
        "wave_mult": wave_mult,
        "cbar": cbar,
        "c_hot": c_hot,
        "strag_mult": strag_mult,
        "raw_p": raw_p,
    }


def expected_max_expert_load(
    batch_b: int,
    expert_count: int,
    experts_active: int,
    zipf_s: float = 0.0,
    *,
    empirical_counts: Sequence[int | float] | None = None,
    empirical_batch_b: int | None = None,
) -> float:
    """E4 lower-bound expected maximum tokens routed to any single MoE expert across B tokens."""
    b = max(1, int(batch_b))
    e_cnt = max(1, int(expert_count))
    k_act = max(0, min(e_cnt, int(experts_active)))
    if empirical_counts is not None:
        b_obs = int(empirical_batch_b) if empirical_batch_b is not None else b
        q_probs = _validate_empirical_counts(empirical_counts, e_cnt, max(1, k_act), b_obs)
        if b_obs == b:
            return max(float(x) for x in empirical_counts)
    elif k_act <= 0:
        return 0.0
    else:
        if b <= 1:
            return 1.0
        if e_cnt <= 1:
            return float(b)
        q_probs = _zipf_expert_inclusion_probs(e_cnt, k_act, zipf_s)

    if k_act <= 0:
        return 0.0
    if b <= 1:
        return 1.0
    tail_tables = [_binomial_tail_table(b, q) for q in q_probs]
    l_lo = sum(1.0 - math.prod(max(0.0, 1.0 - s_vec[m]) for s_vec in tail_tables) for m in range(b))
    l_floor = float(max(1, int(math.ceil(float(b * k_act) / float(e_cnt)))))
    return max(l_floor, min(float(b), l_lo))


def compute_moe_skew_tail_factor(
    batch_b: int,
    expert_count: int,
    experts_active: int,
    sm_count: int = 82,
    ctas_per_expert: int = 16,
    *,
    zipf_s: float = 0.0,
    empirical_counts: Sequence[int | float] | None = None,
    empirical_batch_b: int | None = None,
    gamma: float = 0.31,
    tile_tokens: int | None = 8,
    blocks_per_sm: int = 2,
    kappa_tail: float = 0.0,
    beta_col: float = 0.025,
    static_partition: bool = False,
    chunk_inner: int = 8,
) -> dict[str, Any]:
    """Weave E1-E5 MoE routing-skew, pair-duplication, and straggler model (continuous at s=0)."""
    from .dag_solver import xshare_skewed_occupancy

    b = max(1, int(batch_b))
    e_cnt = max(1, int(expert_count))
    k_act = max(1, min(e_cnt, int(experts_active)))
    sms = max(1, int(sm_count))
    ctas = max(1, int(ctas_per_expert))
    s_val = max(0.0, float(zipf_s))

    used_emp = empirical_counts is not None
    if used_emp:
        b_obs = int(empirical_batch_b) if empirical_batch_b is not None else b
        q_probs = _validate_empirical_counts(empirical_counts, e_cnt, k_act, b_obs)  # type: ignore[arg-type]
    else:
        q_probs = _zipf_expert_inclusion_probs(e_cnt, k_act, s_val)

    e_kw = dict(
        sm_count=sms,
        ctas_per_expert=ctas,
        tile_tokens=tile_tokens,
        blocks_per_sm=blocks_per_sm,
        kappa_tail=kappa_tail,
        beta_col=beta_col,
        static_partition=static_partition,
        chunk_inner=chunk_inner,
    )
    ev_b = _eval_e1_to_e5(b, e_cnt, k_act, q_probs, **e_kw)
    ev_1 = _eval_e1_to_e5(1, e_cnt, k_act, q_probs, **e_kw)
    p_rel = float(ev_b["raw_p"]) / max(1e-12, float(ev_1["raw_p"]))

    if used_emp:
        u_eff = float(sum(1 for c in empirical_counts if float(c) > 0.0)) if int(empirical_batch_b or b) == b else float(ev_b["u_indep"])  # type: ignore[arg-type]
        u_xshare = u_eff
        tail_factor = p_rel
        p_rel_unif = 1.0
    else:
        u_eff = expected_unique_experts_cc(e_cnt, k_act, b, gamma=gamma)
        xsh = xshare_skewed_occupancy(
            b,
            expert_count=e_cnt,
            experts_active=k_act,
            expert_probs=q_probs,
            gamma_temporal=gamma,
        )
        u_xshare = float(xsh["e_eff"])
        q_unif = _zipf_expert_inclusion_probs(e_cnt, k_act, 0.0)
        ev_b0 = _eval_e1_to_e5(b, e_cnt, k_act, q_unif, **e_kw)
        ev_10 = _eval_e1_to_e5(1, e_cnt, k_act, q_unif, **e_kw)
        p_rel_unif = float(ev_b0["raw_p"]) / max(1e-12, float(ev_10["raw_p"]))
        tail_factor = max(1.0, p_rel / max(1e-12, p_rel_unif))

    penalty_pct = max(0.0, (tail_factor - 1.0) * 100.0)
    raw_penalty_pct = max(0.0, (p_rel - 1.0) * 100.0)
    rec_sched = "dynamic_tile_stealing" if penalty_pct >= 1.5 else "static_cta"
    net_xshare_ratio = (u_xshare / max(1e-12, u_eff)) * p_rel

    return {
        "batch_size": b,
        "expert_count": e_cnt,
        "experts_active": k_act,
        "zipf_s": round(s_val, 6),
        "sm_count": sms,
        "ctas_per_expert": ctas,
        "tile_tokens": tile_tokens,
        "u_eff": round(u_eff, 4),
        "u_eff_skewed": round(float(ev_b["u_indep"]), 4),
        "u_eff_xshare": round(u_xshare, 4),
        "n_pairs": round(float(ev_b["n_pairs"]), 6),
        "d_dup": round(float(ev_b["d_dup"]), 6),
        "pair_mult": round(float(ev_b["pair_mult"]), 6),
        "l_lo": round(float(ev_b["l_lo"]), 4),
        "l_hi": round(float(ev_b["l_hi"]), 4),
        "mean_expert_tokens": round(float(ev_b["cbar"]), 4),
        "max_expert_tokens": round(float(ev_b["l_lo"]), 4),
        "sm_waves_static": int(ev_b["n_w"]),
        "wave_quantization_eff": round(float(ev_b["wave_eff"]), 4),
        "strag_mult": round(float(ev_b["strag_mult"]), 6),
        "wave_mult": round(float(ev_b["wave_mult"]), 6),
        "p_rel": round(p_rel, 6),
        "p_rel_unif": round(p_rel_unif, 6),
        "tail_factor": round(tail_factor, 6),
        "straggler_wave_penalty_pct": round(penalty_pct, 4),
        "raw_straggler_penalty_pct": round(raw_penalty_pct, 4),
        "net_xshare_cost_ratio": round(net_xshare_ratio, 6),
        "recommended_schedule": rec_sched,
        "used_empirical_counts": used_emp,
    }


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
    skew_zipf_s: float = 0.0, sm_count: int = 82, ctas_per_expert: int = 16,
    tile_tokens: int | None = 8, empirical_counts: Sequence[int | float] | None = None,
    empirical_batch_b: int | None = None, blocks_per_sm: int = 2,
    kappa_tail: float = 0.0, beta_col: float = 0.025, static_partition: bool = False,
    apply_xshare_dedup: bool = False,
) -> Callable[[int], float]:
    base = max(1e-6, float(t_verify_base_ms))
    share = max(0.0, min(1.0, float(expert_time_share)))
    is_moe = expert_count > 1 and experts_active > 0 and share > 0.0
    skew_s = max(0.0, float(skew_zipf_s))
    b_obs_eff = empirical_batch_b
    if is_moe and empirical_counts is not None:
        if b_obs_eff is None:
            tot_c = sum(float(x) for x in empirical_counts)
            b_obs_eff = max(1, int(round(tot_c / float(experts_active))))
        _validate_empirical_counts(empirical_counts, expert_count, experts_active, int(b_obs_eff))

    def _cost(batch_b: int) -> float:
        b = max(1, int(batch_b))
        if b == 1:
            return base
        ovh = 1.0 + max(0.0, per_token_overhead_frac) * (b - 1)
        if not is_moe:
            return base * ovh
        sk = compute_moe_skew_tail_factor(
            b,
            expert_count,
            experts_active,
            sm_count=sm_count,
            ctas_per_expert=ctas_per_expert,
            zipf_s=skew_s,
            empirical_counts=empirical_counts,
            empirical_batch_b=b_obs_eff,
            gamma=gamma,
            tile_tokens=tile_tokens,
            blocks_per_sm=blocks_per_sm,
            kappa_tail=kappa_tail,
            beta_col=beta_col,
            static_partition=static_partition,
        )
        u_eff = float(sk["u_eff_xshare"]) if apply_xshare_dedup else expected_unique_experts_cc(
            expert_count, experts_active, b, gamma=gamma
        )
        tail_mult = float(sk["tail_factor"])
        return base * ((1.0 - share) + share * (u_eff / float(experts_active)) * tail_mult) * ovh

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
    """Online closed-loop dynamic K*(t) controller with EWMA + monotone PAV cost tracking.

    Supports both open-loop operation (`step(drafted_k, accepted_count)` using static/prior
    `t_verify_fn`) and closed-loop operation (`observe_latency(batch_size, t_verify_ms, t_draft_ms)`
    or passing `t_verify_ms`/`t_draft_ms` into `step()`), updating per-batch verify cost buckets
    via Huber-clamped EWMA + exact PAV isotonic projection so real T_verify(B) cliffs (e.g. 144 MiB
    skip_low_vram or S1b B>8) automatically reshape K*(t).
    """

    def __init__(
        self,
        *,
        t_verify_base_ms: float,
        t_draft_step_ms: float,
        k_max: int = 8,
        initial_k: int = 3,
        ewma_eta: float = 0.20,
        hysteresis_margin_pct: float = 2.0,
        min_dwell_steps: int = 2,
        t_verify_fn: Callable[[int], float] | None = None,
        overlap_frac: float = 0.0,
        rollback_ms: float = 0.0,
        latency_ewma_eta: float = 0.25,
        huber_clip_frac: float = 0.40,
        shift_unclamp_streak: int = 3,
        pre_captured_ks: Sequence[int] | None = None,
        graph_switch_penalty_ms: float = 0.0,
    ) -> None:
        self.k_max = max(1, int(k_max))
        self.pre_captured_ks: tuple[int, ...] | None = (
            tuple(sorted({max(0, min(self.k_max, int(k))) for k in pre_captured_ks}))
            if pre_captured_ks is not None
            else None
        )
        self.graph_switch_penalty_ms = max(0.0, float(graph_switch_penalty_ms))
        self.current_k = max(0, min(self.k_max, int(initial_k)))
        if self.pre_captured_ks and self.current_k not in self.pre_captured_ks:
            self.current_k = min(self.pre_captured_ks, key=lambda k: abs(k - self.current_k))
        self.t_verify_base_ms = max(1e-6, float(t_verify_base_ms))
        self.t_draft_step_ms = max(0.0, float(t_draft_step_ms))
        self.hysteresis_margin_pct = max(0.0, float(hysteresis_margin_pct))
        self.min_dwell_steps = max(1, int(min_dwell_steps))
        self.t_verify_fn = t_verify_fn
        self.overlap_frac = float(overlap_frac)
        self.rollback_ms = float(rollback_ms)
        self.estimator = EwmaAcceptanceEstimator(k_max=self.k_max, ewma_eta=ewma_eta)
        self._steps_at_k = 0

        # Closed-loop Wave-6 M1 latency tracker (EWMA + Huber outlier guard + PAV monotone table)
        self.latency_ewma_eta = max(0.02, min(1.0, float(latency_ewma_eta)))
        self.huber_clip_frac = max(0.05, float(huber_clip_frac))
        self.shift_unclamp_streak = max(1, int(shift_unclamp_streak))
        max_b = self.k_max + 1
        self._verify_ewma: dict[int, float] = {}
        self._verify_counts: dict[int, int] = {}
        self._verify_shift_streak: dict[int, int] = {}
        self._verify_shift_dir: dict[int, int] = {}
        self._draft_step_ewma_ms: float | None = None
        self._draft_obs_count: int = 0
        self._pav_verify_table: list[float] = [self._prior_verify_ms(b) for b in range(1, max_b + 1)]
        self._closed_loop_active = False

    def _prior_verify_ms(self, batch_b: int) -> float:
        b = max(1, int(batch_b))
        if self.t_verify_fn is not None:
            return max(1e-6, float(self.t_verify_fn(b)))
        return self.t_verify_base_ms * (1.0 + 0.02 * float(b - 1))

    def _rebuild_pav_verify_table(self) -> list[float]:
        max_b = self.k_max + 1
        priors = [self._prior_verify_ms(b) for b in range(1, max_b + 1)]
        if not self._verify_ewma:
            self._pav_verify_table = priors
            return list(self._pav_verify_table)

        # Anchor scale from B=1 (or smallest observed batch) for unvisited buckets
        if 1 in self._verify_ewma:
            scale = self._verify_ewma[1] / max(1e-6, priors[0])
        else:
            b0 = min(self._verify_ewma.keys())
            scale = self._verify_ewma[b0] / max(1e-6, priors[b0 - 1])
        scale = max(0.2, min(5.0, scale))

        raw_vals: list[float] = []
        weights: list[float] = []
        obs_bs = sorted(self._verify_ewma.keys())
        for b in range(1, max_b + 1):
            if b in self._verify_ewma:
                raw_vals.append(self._verify_ewma[b])
                weights.append(float(max(1, self._verify_counts.get(b, 1))))
            else:
                # Interpolate between surrounding observed buckets if bracketed, else scaled prior
                lo_bs = [x for x in obs_bs if x < b]
                hi_bs = [x for x in obs_bs if x > b]
                if lo_bs and hi_bs:
                    b_lo, b_hi = lo_bs[-1], hi_bs[0]
                    frac = float(b - b_lo) / float(b_hi - b_lo)
                    est = self._verify_ewma[b_lo] + frac * (self._verify_ewma[b_hi] - self._verify_ewma[b_lo])
                else:
                    est = priors[b - 1] * scale
                raw_vals.append(max(1e-6, est))
                weights.append(0.25)

        self._pav_verify_table = pav_monotone_nondecreasing(raw_vals, weights)
        return list(self._pav_verify_table)

    def observe_latency(
        self,
        batch_size: int,
        t_verify_ms: float,
        t_draft_ms: float | None = None,
        *,
        drafted_k: int | None = None,
    ) -> dict[str, Any]:
        """Ingest live verify/draft latency measurement and refresh PAV-monotone cost table."""
        b = max(1, min(self.k_max + 1, int(batch_size)))
        tv = float(t_verify_ms)
        if not math.isfinite(tv) or tv <= 0.0:
            raise ValueError("t_verify_ms must be finite and strictly positive")

        if b not in self._verify_ewma:
            self._verify_ewma[b] = tv
            self._verify_counts[b] = 1
            self._verify_shift_streak[b] = 0
            self._verify_shift_dir[b] = 0
        else:
            prev = self._verify_ewma[b]
            delta = tv - prev
            clip_lim = self.huber_clip_frac * max(1e-6, prev)
            if abs(delta) > clip_lim:
                sdir = 1 if delta > 0.0 else -1
                if self._verify_shift_dir.get(b, 0) == sdir:
                    self._verify_shift_streak[b] = self._verify_shift_streak.get(b, 0) + 1
                else:
                    self._verify_shift_dir[b] = sdir
                    self._verify_shift_streak[b] = 1
                if self._verify_shift_streak[b] >= self.shift_unclamp_streak:
                    # Persistent regime cliff (e.g. 144 MiB graph skip or S1b B>8): unclamp!
                    eff_obs = tv
                    eta_use = max(0.50, self.latency_ewma_eta)
                else:
                    eff_obs = prev + math.copysign(clip_lim, delta)
                    eta_use = self.latency_ewma_eta
            else:
                self._verify_shift_streak[b] = 0
                self._verify_shift_dir[b] = 0
                eff_obs = tv
                eta_use = self.latency_ewma_eta
            self._verify_ewma[b] = max(1e-6, (1.0 - eta_use) * prev + eta_use * eff_obs)
            self._verify_counts[b] = self._verify_counts.get(b, 0) + 1

        if t_draft_ms is not None:
            td = float(t_draft_ms)
            if not math.isfinite(td) or td < 0.0:
                raise ValueError("t_draft_ms must be finite and non-negative")
            eff_k = int(drafted_k) if (drafted_k is not None and int(drafted_k) > 0) else max(1, b - 1)
            per_tok = td / float(eff_k) if (b > 1 or (drafted_k is not None and int(drafted_k) > 0)) else td
            if self._draft_step_ewma_ms is None:
                self._draft_step_ewma_ms = per_tok
            else:
                prev_d = self._draft_step_ewma_ms
                clip_d = self.huber_clip_frac * max(0.1, prev_d)
                eff_d = prev_d + max(-clip_d, min(clip_d, per_tok - prev_d))
                self._draft_step_ewma_ms = max(0.0, (1.0 - self.latency_ewma_eta) * prev_d + self.latency_ewma_eta * eff_d)
            self._draft_obs_count += 1

        self._closed_loop_active = True
        table = self._rebuild_pav_verify_table()
        return {
            "batch_size": b,
            "verify_ewma_ms": round(self._verify_ewma[b], 4),
            "verify_pav_ms": round(table[b - 1], 4),
            "verify_obs_count": self._verify_counts[b],
            "draft_step_ewma_ms": (
                round(self._draft_step_ewma_ms, 4) if self._draft_step_ewma_ms is not None else round(self.t_draft_step_ms, 4)
            ),
            "pav_verify_table_ms": [round(x, 4) for x in table],
        }

    def live_verify_cost_table(self) -> list[float]:
        """Return current PAV-monotone verify latency table V(1..k_max+1) in ms."""
        return [round(x, 4) for x in self._pav_verify_table]

    def _effective_verify_fn(self) -> Callable[[int], float] | None:
        if not self._closed_loop_active:
            return self.t_verify_fn
        table = self._pav_verify_table

        def _live_v(batch_b: int) -> float:
            b = max(1, int(batch_b))
            if b <= len(table):
                return max(1e-6, table[b - 1])
            slope = (table[-1] - table[-2]) if len(table) >= 2 else 0.0
            return max(1e-6, table[-1] + max(0.0, slope) * float(b - len(table)))

        return _live_v

    def step(
        self,
        drafted_k: int,
        accepted_count: int,
        *,
        t_verify_ms: float | None = None,
        t_draft_ms: float | None = None,
    ) -> dict[str, Any]:
        if t_verify_ms is not None:
            self.observe_latency(
                max(1, int(drafted_k) + 1),
                t_verify_ms,
                t_draft_ms,
                drafted_k=max(1, int(drafted_k)) if int(drafted_k) > 0 else None,
            )
        self.estimator.update(drafted_k, accepted_count)
        self._steps_at_k += 1
        eff_v_fn = self._effective_verify_fn()
        eff_base_ms = self._pav_verify_table[0] if self._closed_loop_active else self.t_verify_base_ms
        eff_draft_ms = self._draft_step_ewma_ms if self._draft_step_ewma_ms is not None else self.t_draft_step_ms
        sol = solve_optimal_k(
            t_verify_base_ms=eff_base_ms,
            t_draft_step_ms=eff_draft_ms,
            k_max=self.k_max,
            estimator=self.estimator,
            t_verify_fn=eff_v_fn,
            overlap_frac=self.overlap_frac,
            rollback_ms=self.rollback_ms,
        )
        cur_row = next((r for r in sol.curve if int(r["k"]) == self.current_k), sol.curve[0])
        allowed_rows = (
            [r for r in sol.curve if int(r["k"]) in self.pre_captured_ks]
            if self.pre_captured_ks
            else list(sol.curve)
        )
        best_row = min(allowed_rows, key=lambda r: r["tpot_ms"]) if allowed_rows else cur_row
        cand_k = int(best_row["k"])
        # Amortize CUDA-graph reallocation / switch penalty across min_dwell_steps rounds
        dwell_tokens = max(1.0, float(self.min_dwell_steps) * max(1.0, best_row["expected_tokens"]))
        switch_pen_per_tok = (self.graph_switch_penalty_ms / dwell_tokens) if cand_k != self.current_k else 0.0
        eff_cand_tpot = best_row["tpot_ms"] + switch_pen_per_tok
        gain_pct = 100.0 * (cur_row["tpot_ms"] - eff_cand_tpot) / max(1e-9, cur_row["tpot_ms"])
        changed = False
        if cand_k != self.current_k and self._steps_at_k >= self.min_dwell_steps:
            if (cand_k < self.current_k and cur_row["tpot_ms"] > sol.tpot_plain_ms and eff_cand_tpot < cur_row["tpot_ms"]) or gain_pct >= self.hysteresis_margin_pct:
                self.current_k, self._steps_at_k, changed = cand_k, 0, True
        return {
            "current_k": self.current_k,
            "recommended_k": cand_k,
            "changed": changed,
            "alpha_ewma": sol.alpha_effective,
            "tpot_ms": best_row["tpot_ms"] if changed else cur_row["tpot_ms"],
            "expected_speedup": sol.expected_speedup,
            "closed_loop_active": self._closed_loop_active,
            "live_t_verify_ms": round(eff_base_ms, 4),
            "live_t_draft_step_ms": round(eff_draft_ms, 4),
            "pav_verify_table_ms": self.live_verify_cost_table(),
            "graph_switch_penalty_ms": self.graph_switch_penalty_ms,
        }


def should_draft_at_batch(
    spec_step_ms: float,
    plain_step_ms: float,
    expected_tokens_per_row: float,
    *,
    safety_margin_pct: float = 2.0,
) -> dict[str, Any]:
    """Measured wall-clock DraftPolicy check: enable drafting iff spec_ms * (1 + margin) <= E[tau] * plain_ms."""
    s_ms = max(1e-9, float(spec_step_ms))
    p_ms = max(1e-9, float(plain_step_ms))
    etau = max(1.0, float(expected_tokens_per_row))
    margin = max(0.0, float(safety_margin_pct)) / 100.0
    tpot_spec = s_ms / etau
    speedup = p_ms / tpot_spec
    enable = (s_ms * (1.0 + margin)) <= (etau * p_ms)
    return {
        "enable_draft": bool(enable),
        "tpot_plain_ms": round(p_ms, 4),
        "tpot_spec_ms": round(tpot_spec, 4),
        "expected_speedup": round(speedup, 4),
        "safety_margin_pct": round(float(safety_margin_pct), 2),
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
    skew_zipf_s: float = 0.0,
    sm_count: int | None = None,
    ctas_per_expert: int = 16,
    tile_tokens: int | None = 8,
    empirical_counts: Sequence[int | float] | None = None,
    empirical_batch_b: int | None = None,
    blocks_per_sm: int = 2,
    kappa_tail: float = 0.0,
    beta_col: float = 0.025,
    static_partition: bool = False,
    apply_xshare_dedup: bool = False,
) -> Callable[[int], float]:
    """Build MoE/dense verify cost function incorporating Layer-0 v2 split LogGP launch overhead."""
    from .dag_solver import loggp_control_us

    ctrl_ms = loggp_control_us(n_gpu_launches, model, use_cuda_graph=use_cuda_graph) / 1000.0
    eff_sms = int(sm_count) if (sm_count is not None and int(sm_count) > 0) else (
        int(getattr(model, "gpu_sm_count", 0) or 0) or 82
    )
    base_fn = make_moe_verify_cost_fn(
        t_verify_base_ms=max(1e-6, float(t_verify_base_ms)),
        expert_count=expert_count,
        experts_active=experts_active,
        expert_time_share=expert_time_share,
        gamma=gamma,
        per_token_overhead_frac=per_token_overhead_frac,
        skew_zipf_s=skew_zipf_s,
        sm_count=eff_sms,
        ctas_per_expert=ctas_per_expert,
        tile_tokens=tile_tokens,
        empirical_counts=empirical_counts,
        empirical_batch_b=empirical_batch_b,
        blocks_per_sm=blocks_per_sm,
        kappa_tail=kappa_tail,
        beta_col=beta_col,
        static_partition=static_partition,
        apply_xshare_dedup=apply_xshare_dedup,
    )

    def _cost(batch_b: int) -> float:
        return base_fn(batch_b) + ctrl_ms

    return _cost
