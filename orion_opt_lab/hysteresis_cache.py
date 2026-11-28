"""Law 4: Asymmetric Working-Set MRC & Hysteresis Cache Admission Control.

Replaces uncalibrated power-law stubs with:
  1. Exact R_min^eff threshold incorporating Layer-0 IMC+DMA contention (1/k_cpu_dma)
     and async copy-engine hiding (resolving the W4 sync vs Slice-J1 paradox).
  2. Empirical MRC curve interface (monotone piecewise-linear interpolation).
  3. Online Ghost-Hit CUSUM / Page-Hinkley phase-shift detector relaxing admission
     margin and decay half-life on domain/topic shifts (e.g. EN -> DE).
  4. Domain heatmap preloader and offline trace replay evaluator.
"""

from __future__ import annotations

import json
import math
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


@dataclass(frozen=True)
class RMinResult:
    delta_t_hit_us: float
    t_up_sync_us: float
    c_up_eff_us: float
    imc_contention_tax_us: float
    r_min_sync: float
    r_min_eff: float
    recommended_min_hits: int


def compute_r_min(
    *,
    expert_mib: float,
    bw_cpu_gbps: float,
    bw_gpu_gbps: float,
    alpha_us: float = 8.2,
    beta_h2d_gbps: float = 12.95,
    k_cpu_dma: float = 0.702,
    k_dma_cpu: float = 0.865,
    async_hide_frac: float = 0.0,
    cpu_concurrent_us: float = 0.0,
    bw_cpu_knee_gbps: float | None = None,
    use_knee_bw: bool = False,
) -> RMinResult:
    """Compute Law 4 sync and async-effective break-even hit count R_min^eff."""
    s_gb = (max(0.0, expert_mib) * 1024.0 * 1024.0) / 1e9
    eff_cpu_bw = min(bw_cpu_gbps, bw_cpu_knee_gbps) if (use_knee_bw and bw_cpu_knee_gbps is not None and bw_cpu_knee_gbps > 0.1) else bw_cpu_gbps
    delta_t_hit = max(0.0, s_gb * (1.0 / max(0.1, eff_cpu_bw) - 1.0 / max(0.1, bw_gpu_gbps)) * 1e6)
    beta = max(0.1, float(beta_h2d_gbps))
    t_up_sync = max(0.0, alpha_us) + (s_gb / beta) * 1e6
    hide = max(0.0, min(1.0, float(async_hide_frac)))
    k_cd = max(0.1, min(1.0, float(k_cpu_dma)))
    k_dc = max(0.1, min(1.0, float(k_dma_cpu)))

    if hide > 0.0:
        t_up_async = max(0.0, alpha_us) + (s_gb / max(0.1, beta * k_dc)) * 1e6
        hidden_win = hide * t_up_async
        imc_tax = (
            min(hidden_win * (1.0 - k_cd), cpu_concurrent_us * ((1.0 / k_cd) - 1.0))
            if cpu_concurrent_us > 0.0
            else hidden_win * (1.0 - k_cd)
        )
        c_up_eff = (1.0 - hide) * t_up_async + imc_tax
    else:
        imc_tax, c_up_eff = 0.0, t_up_sync

    if delta_t_hit <= 1e-9:
        r_sync, r_eff, rec = 999999.0, 999999.0, 999999
    else:
        r_sync, r_eff = t_up_sync / delta_t_hit, c_up_eff / delta_t_hit
        rec = max(1, int(math.ceil(r_eff)))
    return RMinResult(round(delta_t_hit, 3), round(t_up_sync, 3), round(c_up_eff, 3), round(imc_tax, 3), round(r_sync, 3), round(r_eff, 3), rec)


def compute_r_zc_vs_copy(
    *,
    tensor_mib: float,
    alpha_copy_us: float,
    beta_copy_gbps: float,
    beta_zc_gbps: float,
    bw_vram_gbps: float,
) -> dict[str, Any]:
    """Exact reuse crossover R* where explicit copy + VRAM reuse beats zero-copy reads.

    R* = (alpha_c * B_copy / S + 1) / (B_copy * (1/B_zc - 1/B_vram)), infinite if B_zc >= B_vram.
    """
    if beta_zc_gbps >= bw_vram_gbps or beta_zc_gbps <= 1e-6 or beta_copy_gbps <= 1e-6:
        return {"r_star": None, "recommended_min_reuse": None, "zero_copy_always_wins": True}
    s_gb = max(1e-9, (max(0.0, tensor_mib) * 1024.0 * 1024.0) / 1e9)
    num = (max(0.0, alpha_copy_us) * 1e-6 * beta_copy_gbps / s_gb) + 1.0
    den = beta_copy_gbps * (1.0 / beta_zc_gbps - 1.0 / bw_vram_gbps)
    if den <= 1e-12:
        return {"r_star": None, "recommended_min_reuse": None, "zero_copy_always_wins": True}
    r_star = num / den
    return {
        "r_star": round(r_star, 4),
        "recommended_min_reuse": max(2, int(math.ceil(r_star))) if beta_zc_gbps >= beta_copy_gbps else max(1, int(math.ceil(r_star))),
        "zero_copy_always_wins": False,
    }


@dataclass(frozen=True)
class EmpiricalMRC:
    """Monotone empirical Miss-Rate / Hit-Rate Curve over cache fraction [0, 1]."""

    points: tuple[tuple[float, float], ...]
    label: str = "empirical"

    @classmethod
    def from_points(cls, pts: Sequence[tuple[float, float]], label: str = "empirical") -> "EmpiricalMRC":
        cleaned = sorted((max(0.0, min(1.0, float(f))), max(0.0, min(1.0, float(h)))) for f, h in pts)
        if not cleaned or cleaned[0][0] > 0.0:
            cleaned.insert(0, (0.0, 0.0))
        if cleaned[-1][0] < 1.0:
            cleaned.append((1.0, 1.0))
        mono: list[tuple[float, float]] = []
        best_h = 0.0
        for f, h in cleaned:
            best_h = max(best_h, h)
            if mono and abs(mono[-1][0] - f) < 1e-9:
                mono[-1] = (f, best_h)
            else:
                mono.append((f, best_h))
        return cls(points=tuple(mono), label=label)

    @classmethod
    def from_trace(
        cls, trace: Sequence[tuple[int, int]], total_distinct_keys: int,
        sample_fracs: Sequence[float] = (0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0), label: str = "trace_mrc",
    ) -> "EmpiricalMRC":
        if not trace or total_distinct_keys <= 0:
            return cls.from_points([(0.0, 0.0), (1.0, 1.0)], label=label)
        pts = [(0.0, 0.0)] + [(f, replay_moe_trace(trace, capacity_slots=max(1, int(round(total_distinct_keys * f))), policy="lru")["hit_rate"]) for f in sample_fracs]
        return cls.from_points(pts, label=label)

    def predict_hit_rate(self, cache_fraction: float) -> float:
        f = max(0.0, min(1.0, float(cache_fraction)))
        for i in range(1, len(self.points)):
            f0, h0 = self.points[i - 1]
            f1, h1 = self.points[i]
            if f <= f1:
                return h1 if f1 <= f0 + 1e-12 else round(h0 + ((f - f0) / (f1 - f0)) * (h1 - h0), 4)
        return self.points[-1][1]


def estimate_hit_rate(cache_mib: float, expert_weight_mib: float, *, mrc: EmpiricalMRC | None = None) -> tuple[float, bool]:
    """Return (hit_rate, is_calibrated). Uses empirical MRC if supplied, else linear capacity floor."""
    if expert_weight_mib <= 0.0 or cache_mib <= 0.0:
        return (0.0, mrc is not None)
    frac = max(0.0, min(1.0, float(cache_mib) / float(expert_weight_mib)))
    return (mrc.predict_hit_rate(frac), True) if mrc is not None else (round(frac, 4), False)


class GhostHitCusum:
    """Variance-normalized Page-Hinkley / z-standardized CUSUM on ghost-hit rate.

    Tracks an adaptive Huber-clamped EWMA baseline rate p_hat and empirical overdispersion
    factor phi_hat so stationary traces (at any base ghost rate or bursty dispersion) do
    not suffer false resets, while genuine domain/phase shifts trigger immediate relaxation.
    """

    def __init__(
        self,
        *,
        baseline_rate: float = 0.08,
        drift_delta: float = 0.04,
        threshold_h: float = 0.35,
        base_margin: float = 1.25,
        base_half_life: int = 128,
        relaxed_half_life: int = 16,
        relax_steps: int = 64,
        normalize_variance: bool = True,
        k_sigma: float = 1.0,
        h_sigma: float = 6.5,
        ewma_eta: float = 0.08,
        sigma_floor: float = 0.025,
        warmup_windows: int = 3,
        immediate_jump_z: float = 8.0,
    ) -> None:
        self.baseline_rate = max(0.001, min(0.99, float(baseline_rate)))
        self.drift_delta = float(drift_delta)
        self.threshold_h = float(threshold_h)
        self.base_margin = float(base_margin)
        self.base_half_life = max(4, int(base_half_life))
        self.relaxed_half_life = max(2, int(relaxed_half_life))
        self.relax_steps = max(4, int(relax_steps))
        self.normalize_variance = bool(normalize_variance)
        self.k_sigma = max(0.1, float(k_sigma))
        self.h_sigma = max(1.0, float(h_sigma))
        self.ewma_eta = max(0.01, min(0.5, float(ewma_eta)))
        self.sigma_floor = max(1e-4, float(sigma_floor))
        self.warmup_windows = max(0, int(warmup_windows))
        self.immediate_jump_z = max(self.h_sigma, float(immediate_jump_z))

        self.baseline_ewma = self.baseline_rate
        self._var_ewma = max(self.sigma_floor * self.sigma_floor, self.baseline_rate * (1.0 - self.baseline_rate) / 32.0)
        self.dispersion_phi = 1.0
        self.last_z_score = 0.0
        self.n_windows = 0
        self.cusum_stat = 0.0
        self.relax_remaining = 0
        self.shifts_detected = 0

    @property
    def admit_margin(self) -> float:
        return 1.0 if self.relax_remaining > 0 else self.base_margin

    @property
    def half_life(self) -> int:
        return self.relaxed_half_life if self.relax_remaining > 0 else self.base_half_life

    def update(self, ghost_hits: int, misses: int) -> bool:
        m = max(1, int(misses))
        rate = max(0.0, min(1.0, float(ghost_hits) / float(m)))
        self.n_windows += 1

        if not self.normalize_variance:
            self.cusum_stat = max(0.0, self.cusum_stat + (rate - self.baseline_rate - self.drift_delta))
            if self.cusum_stat >= self.threshold_h:
                self.shifts_detected += 1
                self.cusum_stat, self.relax_remaining = 0.0, self.relax_steps
                return True
            if self.relax_remaining > 0:
                self.relax_remaining -= 1
            return False

        p_hat = max(0.005, min(0.95, self.baseline_ewma))
        v_binom = max(1e-6, p_hat * (1.0 - p_hat) / float(m))
        phi = max(1.0, min(16.0, self._var_ewma / v_binom))
        self.dispersion_phi = round(phi, 4)
        sigma_t = math.sqrt(phi * v_binom + self.sigma_floor * self.sigma_floor)

        resid = rate - p_hat
        z_t = resid / max(1e-9, sigma_t)
        self.last_z_score = round(z_t, 4)

        triggered = False
        if self.n_windows > self.warmup_windows:
            self.cusum_stat = max(0.0, self.cusum_stat + (z_t - self.k_sigma))
            if self.cusum_stat >= self.h_sigma:
                triggered = True
        elif z_t >= self.immediate_jump_z:
            # Extreme single-window spike (>= 8 sigma) fires even before warmup finishes
            triggered = True

        if triggered:
            self.shifts_detected += 1
            self.cusum_stat = 0.0
            self.relax_remaining = self.relax_steps
            # Re-anchor baseline slowly after a confirmed shift so post-shift steady state stabilizes
            self.baseline_ewma = max(0.005, min(0.95, 0.5 * p_hat + 0.5 * rate))
            return True

        # Huber-clamped online baseline & dispersion update (prevents shift leakage into baseline)
        if self.relax_remaining > 0:
            self.relax_remaining -= 1
            eta_p = 0.5 * self.ewma_eta
        else:
            eta_p = 0.35 if self.n_windows <= self.warmup_windows else self.ewma_eta
        clamped = max(-2.5 * sigma_t, min(2.5 * sigma_t, resid))
        self.baseline_ewma = max(0.005, min(0.95, self.baseline_ewma + eta_p * clamped))
        self._var_ewma = (1.0 - self.ewma_eta) * self._var_ewma + self.ewma_eta * (clamped * clamped)
        return False


def build_domain_heatmap(trace: Sequence[tuple[int, int]], *, top_k: int | None = None) -> list[dict[str, Any]]:
    counts = Counter((int(l), int(e)) for l, e in trace)
    total = max(1, sum(counts.values()))
    return [{"layer_id": l, "expert_id": e, "count": c, "share": round(c / float(total), 6)} for (l, e), c in counts.most_common(top_k)]


def replay_moe_trace(
    trace: Sequence[tuple[int, int]], *, capacity_slots: int, policy: str = "cusum_guard",
    preload: Sequence[tuple[int, int]] = (), base_margin: float = 1.25, base_half_life: int = 128,
    r_min_result: RMinResult | None = None, cusum_window: int = 32,
) -> dict[str, Any]:
    """Replay (layer_id, expert_id) trace under `lru`, `static_guard`, or `cusum_guard`."""
    cap = max(1, int(capacity_slots))
    cache: OrderedDict[tuple[int, int], None] = OrderedDict()
    freq: dict[tuple[int, int], float] = {}
    ghost: deque[tuple[int, int]] = deque(maxlen=max(32, cap * 2))
    ghost_set: set[tuple[int, int]] = set()
    for l_id, e_id in preload:
        if len(cache) >= cap:
            break
        k = (int(l_id), int(e_id))
        cache[k], freq[k] = None, 2.0

    cusum = GhostHitCusum(base_margin=base_margin, base_half_life=base_half_life)
    hits = misses = uploads = win_m = win_g = 0

    def _add_ghost(k: tuple[int, int]) -> None:
        if k in ghost_set:
            return
        if len(ghost) == ghost.maxlen:
            ghost_set.discard(ghost.popleft())
        ghost.append(k)
        ghost_set.add(k)

    for step, (l_id, e_id) in enumerate(trace, start=1):
        key = (int(l_id), int(e_id))
        hl = cusum.half_life if policy == "cusum_guard" else base_half_life
        stride = max(4, hl // 4)
        if step % stride == 0:
            fac = 0.5 ** (stride / max(1.0, float(hl)))
            freq = {fk: nv for fk, fv in freq.items() if (nv := fv * fac) >= 1e-4}
        freq[key] = freq.get(key, 0.0) + 1.0
        if key in cache:
            hits += 1
            cache.move_to_end(key)
            continue
        misses += 1
        win_m += 1
        in_ghost = key in ghost_set
        if in_ghost:
            win_g += 1
        if policy == "cusum_guard" and win_m >= max(4, cusum_window):
            cusum.update(win_g, win_m)
            win_m = win_g = 0
        if len(cache) < cap:
            cache[key] = None
            uploads += 1
            continue
        victim = next(iter(cache))
        admit = True
        if policy in ("static_guard", "cusum_guard"):
            margin = cusum.admit_margin if policy == "cusum_guard" else base_margin
            admit = True if (policy == "cusum_guard" and cusum.relax_remaining > 0 and in_ghost) else (freq.get(key, 0.0) >= margin * freq.get(victim, 0.0))
        if admit:
            cache.popitem(last=False)
            _add_ghost(victim)
            cache[key] = None
            uploads += 1
        else:
            _add_ghost(key)

    net_ms = ((hits * r_min_result.delta_t_hit_us - uploads * r_min_result.c_up_eff_us) / 1000.0) if r_min_result else 0.0
    return {
        "policy": policy, "capacity_slots": cap, "total_accesses": hits + misses, "hits": hits, "misses": misses,
        "hit_rate": round(hits / float(max(1, hits + misses)), 4), "uploads": uploads,
        "phase_shifts_detected": cusum.shifts_detected if policy == "cusum_guard" else 0, "net_saved_ms": round(net_ms, 3),
    }


def load_expert_trace_jsonl(path: str | Path) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s and not s.startswith("#"):
                rec = json.loads(s)
                if isinstance(rec, dict) and "layer_id" in rec and "expert_id" in rec:
                    out.append((int(rec["layer_id"]), int(rec["expert_id"])))
    return out
