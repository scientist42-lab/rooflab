"""Statistical Uncertainty, Paired A/B Confidence Intervals, and A/A Noise-Floor Calibration.

Zero external dependencies (100% pure Python >= 3.10 standard library, zero numpy).
Designed for rigorous small-N hardware benchmarking (e.g. N=3..10 alternating AB/BA pairs)
under thermal throttling (ThinkPad P52 45 W PL1), OS jitter, and GPU boost variance.

Provides:
  - Exact two-tailed Student-t 95% CI for paired relative deltas (df = N - 1).
  - Deterministic percentile bootstrap 95% CI.
  - Exact paired sign-flip randomization p-value (for N <= 14; Monte Carlo above).
  - Nonparametric Mann-Whitney U test (exact DP for small N + tie-corrected normal)
    and Hodges-Lehmann median shift with distribution-free Moses CI (benchstat style).
  - Longitudinal delta_iqr Tukey-fence + Theil-Sen drift guard (bencher style).
  - Tofallis (2015) log-accuracy ratio + Hoefler & Belli (SC15) geomean ratio.
  - Ljung-Box (1978) residual whiteness test with pure-stdlib chi-squared p-value
    and Bartlett effective degrees of freedom (N_eff).
  - Minimal Detectable Effect (MDE_95%) and required pair-count estimator.
  - Thermal drift detector (linear slope across sequential pair indices).
  - A/A Null-Calibration analyzer to measure the true hardware noise floor before tuning.
"""

from __future__ import annotations

import hashlib
import math
import numbers
import random
import shutil
import statistics
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .amd_gpu_metrics import read_amd_gpu_metrics
from .gate_policy import DEFAULT_GATE_POLICY, GatePolicy, p_perm_passes
from .live_monitor import TelemetrySampler, correlate_telemetry


def _is_scalar_num(val: Any) -> bool:
    if isinstance(val, (bool, str, bytes, list, tuple, dict, set)):
        return False
    if getattr(val, "ndim", 0) not in (0, None):
        return False
    if isinstance(val, numbers.Real):
        return True
    mod = type(val).__module__
    return bool(mod.startswith("numpy") and hasattr(val, "item"))


def _as_finite_float_list(
    seq: Any,
    name: str,
    *,
    min_len: int = 1,
    strictly_positive: bool = False,
    len_msg: str | None = None,
    finite_msg: str | None = None,
    pos_msg: str | None = None,
) -> list[float]:
    if isinstance(seq, (str, bytes)) or _is_scalar_num(seq) or getattr(seq, "ndim", 1) != 1:
        raise ValueError(len_msg or f"{name} must be a 1D sequence")
    try:
        raw_items = list(seq)
    except TypeError as exc:
        raise ValueError(len_msg or f"{name} must be a 1D sequence") from exc
    out: list[float] = []
    for item in raw_items:
        if not _is_scalar_num(item):
            raise ValueError(len_msg or f"{name} must be a 1D sequence")
        f = float(item)
        if not math.isfinite(f):
            raise ValueError(finite_msg or f"{name} must contain only finite numbers")
        out.append(f)
    if len(out) < min_len:
        raise ValueError(len_msg or f"{name} must have length >= {min_len}")
    if strictly_positive and any(v <= 0.0 for v in out):
        raise ValueError(pos_msg or f"All {name} must be strictly positive")
    return out


def _mean(vals: Sequence[float]) -> float:
    return float(sum(vals)) / float(len(vals))


def _std(vals: Sequence[float], ddof: int = 1) -> float:
    n = len(vals)
    if n <= ddof:
        return 0.0
    m = _mean(vals)
    var = sum((x - m) ** 2 for x in vals) / float(n - ddof)
    return math.sqrt(max(0.0, var))


def _median(vals: Sequence[float]) -> float:
    return float(statistics.median(vals))


def _quantile(vals: Sequence[float], q_pct: float) -> float:
    """Linear-interpolated percentile matching numpy.percentile(..., method='linear')."""
    s = sorted(float(v) for v in vals)
    if not s:
        raise ValueError("Cannot compute quantile of empty sequence")
    if len(s) == 1:
        return s[0]
    q = max(0.0, min(100.0, float(q_pct))) / 100.0
    pos = q * float(len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    frac = pos - float(lo)
    return s[lo] + frac * (s[hi] - s[lo])

# Exact two-tailed Student-t critical values for alpha = 0.05 (95% CI), df = 1..30
_T_CRIT_95: dict[int, float] = {
    1: 12.7062,
    2: 4.3027,
    3: 3.1824,
    4: 2.7764,
    5: 2.5706,
    6: 2.4469,
    7: 2.3646,
    8: 2.3060,
    9: 2.2622,
    10: 2.2281,
    11: 2.2010,
    12: 2.1788,
    13: 2.1604,
    14: 2.1448,
    15: 2.1314,
    16: 2.1199,
    17: 2.1098,
    18: 2.1009,
    19: 2.0930,
    20: 2.0860,
    21: 2.0796,
    22: 2.0739,
    23: 2.0687,
    24: 2.0639,
    25: 2.0595,
    26: 2.0555,
    27: 2.0518,
    28: 2.0484,
    29: 2.0452,
    30: 2.0423,
}


def t_critical_95(df: int) -> float:
    """Two-tailed Student-t critical value at 95% confidence for degrees of freedom df."""
    if df <= 0:
        return float("inf")
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    # Cornish-Fisher approximation for df > 30 (accurate to <1e-4)
    z = 1.95996398454
    return z + (z ** 3 + z) / (4.0 * df) + (5.0 * z ** 5 + 16.0 * z ** 3 + 3.0 * z) / (96.0 * df * df)


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for incomplete beta I_x(a, b)."""
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 500):
        m2 = 2 * m
        aa = float(m) * (b - float(m)) * x / ((qam + float(m2)) * (a + float(m2)))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + float(m)) * (qab + float(m)) * x / ((a + float(m2)) * (qap + float(m2)))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= 1e-14:
            break
    return h


def _betainc_reg(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) (pure stdlib, <1e-12 accuracy)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return max(0.0, min(1.0, bt * _betacf(a, b, x) / a))
    return max(0.0, min(1.0, 1.0 - bt * _betacf(b, a, 1.0 - x) / b))


def student_t_sf_two_sided(t_abs: float, df: int) -> float:
    """Exact two-sided Student-t tail probability P(|T_df| >= |t_abs|)."""
    if df <= 0:
        raise ValueError("df must be >= 1")
    t_val = abs(float(t_abs))
    if not math.isfinite(t_val):
        return 0.0
    if t_val <= 0.0:
        return 1.0
    x = float(df) / (float(df) + t_val * t_val)
    return max(0.0, min(1.0, _betainc_reg(0.5 * float(df), 0.5, x)))


def t_critical(df: int, alpha: float = 0.05) -> float:
    """Exact two-tailed Student-t critical value for arbitrary df >= 1 and alpha in (0, 1)."""
    if df <= 0:
        return float("inf")
    a = float(alpha)
    if not math.isfinite(a) or not (0.0 < a < 1.0):
        raise ValueError("alpha must lie strictly in (0, 1)")
    if abs(a - 0.05) <= 1e-12:
        return t_critical_95(df)
    lo = 0.0
    hi = max(2.0, _norm_ppf(1.0 - 0.5 * a))
    while student_t_sf_two_sided(hi, df) > a and hi < 1e9:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if student_t_sf_two_sided(mid, df) > a:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-12 * max(1.0, hi):
            break
    return 0.5 * (lo + hi)


def obrien_fleming_alpha_spend(info_frac: float, alpha: float = 0.05) -> float:
    """Lan-DeMets (1983) O'Brien-Fleming cumulative two-sided alpha-spending function."""
    a = float(alpha)
    if not math.isfinite(a) or not (0.0 < a < 1.0):
        raise ValueError("alpha must lie strictly in (0, 1)")
    t = float(info_frac)
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return a
    z_a = _norm_ppf(1.0 - 0.5 * a)
    return min(a, max(0.0, float(math.erfc(z_a / math.sqrt(2.0 * t)))))


def obrien_fleming_step_alpha(
    n_pairs: int,
    max_pairs: int,
    prev_look_pairs: int = 0,
    *,
    alpha: float = 0.05,
) -> float:
    """Incremental Lan-DeMets O'Brien-Fleming alpha allocated to the interim look at n_pairs."""
    a = float(alpha)
    if not math.isfinite(a) or not (0.0 < a < 1.0):
        raise ValueError("alpha must lie strictly in (0, 1)")
    cap = max(1, int(max_pairs))
    cur = max(1, min(cap, int(n_pairs)))
    prev = max(0, min(cur - 1, int(prev_look_pairs)))
    t_cur = float(cur) / float(cap)
    t_prev = float(prev) / float(cap)
    a_cur = obrien_fleming_alpha_spend(t_cur, alpha=a)
    a_prev = obrien_fleming_alpha_spend(t_prev, alpha=a) if prev > 0 else 0.0
    return max(1e-12, min(a, a_cur - a_prev))


def newey_west_hac_sem(deltas: Sequence[float]) -> dict[str, Any]:
    """Ljung-Box whiteness audit + Newey-West/Bartlett HAC SE inflation when lag-1 rho_1 > 0.

    Preserves the exact i.i.d. SEM whenever n < 3 or rho_1 <= 0.0 (avoiding unnecessary
    deflation on alternating AB/BA pairs with negative lag-1 correlation), and widens the
    standard error when positive serial autocorrelation (e.g. thermal/throttling drift)
    is present using the Bartlett-kernel Newey-West long-run variance with an AR(1)
    Bartlett small-N floor.
    """
    arr = _as_finite_float_list(
        deltas,
        "deltas",
        min_len=2,
        len_msg="deltas must be a 1D sequence of length >= 2",
    )
    n = len(arr)
    std_iid = _std(arr, ddof=1)
    sem_iid = std_iid / math.sqrt(float(n))
    if n < 3:
        return {
            "ljung_box": None,
            "rho_1": 0.0,
            "bartlett_n_eff": float(n),
            "sem_iid_pct": sem_iid,
            "sem_hac_pct": sem_iid,
            "sem_eff_pct": sem_iid,
            "hac_lag": 0,
            "hac_inflation_factor": 1.0,
            "hac_applied": False,
        }

    lb = ljung_box_whiteness_test(arr)
    rho_1 = float(lb["rho_1"])
    if rho_1 <= 0.0 or std_iid <= 1e-15:
        return {
            "ljung_box": lb,
            "rho_1": round(rho_1, 6),
            "bartlett_n_eff": float(lb["bartlett_n_eff"]),
            "sem_iid_pct": sem_iid,
            "sem_hac_pct": sem_iid,
            "sem_eff_pct": sem_iid,
            "hac_lag": 0,
            "hac_inflation_factor": 1.0,
            "hac_applied": False,
        }

    mean_a = _mean(arr)
    centered = [v - mean_a for v in arr]
    denom_df = float(n - 1)
    g0 = sum(c * c for c in centered) / denom_df
    max_lag = max(1, min(n - 2, int(math.floor(float(n) ** (1.0 / 3.0)))))
    lrv_nw = g0
    for k in range(1, max_lag + 1):
        w_k = 1.0 - float(k) / float(max_lag + 1)
        g_k = sum(centered[i] * centered[i - k] for i in range(k, n)) / denom_df
        lrv_nw += 2.0 * w_k * g_k
    rho_cap = min(0.90, rho_1)
    lrv_bartlett = g0 * (1.0 + rho_cap) / max(0.05, 1.0 - rho_cap)
    lrv_eff = max(g0, lrv_nw, lrv_bartlett)
    sem_hac = math.sqrt(lrv_eff / float(n))
    hac_applied = bool(sem_hac > sem_iid * (1.0 + 1e-9))
    sem_eff = sem_hac if hac_applied else sem_iid
    infl = sem_eff / max(1e-12, sem_iid)
    return {
        "ljung_box": lb,
        "rho_1": round(rho_1, 6),
        "bartlett_n_eff": float(lb["bartlett_n_eff"]),
        "sem_iid_pct": sem_iid,
        "sem_hac_pct": sem_hac,
        "sem_eff_pct": sem_eff,
        "hac_lag": max_lag if hac_applied else 0,
        "hac_inflation_factor": round(infl, 4),
        "hac_applied": hac_applied,
    }


def required_pairs_for_mde(
    sigma_pct: float,
    target_mde_pct: float,
    max_n: int = 200,
    *,
    power: float = 0.80,
) -> int | None:
    """Compute minimum number of AB/BA pairs N so 95% CI MDE at given power <= target.

    With power > 0.5 (default 0.80), requires (t_{0.975, N-1} + z_power) * sigma / sqrt(N) <= target.
    Pass power=0.5 for the half-width-only bound t_{0.975, N-1} * sigma / sqrt(N) <= target.
    Returns None if target_mde_pct is not reachable within max_n pairs.
    """
    if not math.isfinite(sigma_pct) or sigma_pct < 0.0:
        raise ValueError("sigma_pct must be finite and non-negative")
    if not math.isfinite(target_mde_pct) or target_mde_pct <= 0.0:
        raise ValueError("target_mde_pct must be finite and strictly positive")
    if not math.isfinite(power) or not (0.0 < power < 1.0):
        raise ValueError("power must lie strictly in (0, 1)")
    if max_n < 3:
        raise ValueError("max_n must be >= 3")
    if sigma_pct <= 1e-9:
        return 3
    z_beta = _norm_ppf(power) if power > 0.5 else 0.0
    for n in range(3, max_n + 1):
        mde = (t_critical_95(n - 1) + z_beta) * sigma_pct / math.sqrt(n)
        if mde <= target_mde_pct:
            return n
    return None


def _exact_or_mc_signflip_p(deltas: Sequence[float], seed: int = 42, mc_iters: int = 20000) -> float:
    """Two-sided paired sign-flip randomization p-value (exact for N <= 14)."""
    vals = [float(d) for d in deltas]
    n = len(vals)
    if n == 0:
        return 1.0
    obs = abs(_mean(vals))
    if obs <= 1e-12:
        return 1.0
    if n <= 14:
        # Enumerate all 2^n sign assignments
        total = 1 << n
        ge = 0
        for mask in range(total):
            s = 0.0
            for i in range(n):
                s += vals[i] if ((mask >> i) & 1) else -vals[i]
            if abs(s / n) >= obs - 1e-12:
                ge += 1
        return ge / float(total)
    rng = random.Random(seed)
    ge = 0
    threshold = (obs - 1e-12) * float(n)
    for _ in range(mc_iters):
        s = 0.0
        for d in vals:
            s += d if rng.getrandbits(1) else -d
        if abs(s) >= threshold:
            ge += 1
    return float(ge + 1) / float(mc_iters + 1)


def _linear_drift_pct_per_step(values: Sequence[float]) -> float:
    """Compute linear OLS trend slope across index as % of mean per step."""
    vals = [float(v) for v in values]
    n = len(vals)
    mean_v = _mean(vals) if n > 0 else 0.0
    if n < 3 or abs(mean_v) <= 1e-12:
        return 0.0
    mean_x = 0.5 * float(n - 1)
    denom = float(n * (n * n - 1)) / 12.0
    if denom <= 1e-12:
        return 0.0
    slope = sum((float(i) - mean_x) * (v - mean_v) for i, v in enumerate(vals)) / denom
    return (slope / mean_v) * 100.0


@dataclass
class PairedABStats:
    n_pairs: int
    higher_is_better: bool
    mean_off: float
    mean_on: float
    std_off: float
    std_on: float
    cv_off_pct: float
    cv_on_pct: float
    pair_deltas_pct: list[float]
    wins: int
    mean_delta_pct: float
    median_delta_pct: float
    std_delta_pct: float
    sem_delta_pct: float
    t_crit_95: float
    t_ci95_low_pct: float
    t_ci95_high_pct: float
    boot_ci95_low_pct: float
    boot_ci95_high_pct: float
    perm_p_two_sided: float
    observed_mde95_pct: float
    calibrated_noise_floor_pct: float | None
    thermal_drift_off_pct_per_pair: float
    drift_warning: bool
    required_pairs_for_0p5_pct: int | None
    required_pairs_for_1p0_pct: int | None
    required_pairs_for_observed_effect: int | None
    stat_verdict: str  # STAT_WIN, STAT_REGRESSION, NEUTRAL_OR_UNDERPOWERED, DRIFT_CONTAMINATED
    summary_line: str
    pair_orders: list[str] = field(default_factory=list)
    first_arm_balanced: bool | None = None
    first_arm_imbalance_warning: bool = False
    position_bias: dict[str, Any] = field(default_factory=dict)
    autocorrelation: dict[str, Any] = field(default_factory=dict)
    telemetry_correlation: dict[str, Any] | None = None


@dataclass
class AANullCalibration:
    n_runs: int
    n_pairs: int
    mean: float
    std: float
    cv_pct: float
    iqr_pct: float
    paired_diff_std_pct: float
    p95_abs_pair_diff_pct: float
    thermal_drift_pct_per_run: float
    drift_warning: bool
    mde95_by_pairs: dict[str, float] = field(default_factory=dict)


def analyze_paired_ab(
    off_values: Sequence[float],
    on_values: Sequence[float],
    *,
    higher_is_better: bool = True,
    noise_floor_pct: float | None = None,
    n_boot: int = 5000,
    seed: int = 42,
    pair_orders: Sequence[str] | None = None,
    position_bias_warn_pct: float = 1.0,
    telemetry_samples: Sequence[Mapping[str, Any]] | None = None,
    iter_windows_ms: Sequence[tuple[float, float]] | None = None,
    policy: GatePolicy | None = None,
    max_p_perm: float | None = None,
) -> PairedABStats:
    """Compute rigorous uncertainty bounds and verdict for paired alternating AB/BA runs."""
    off = _as_finite_float_list(
        off_values,
        "off_values",
        min_len=2,
        strictly_positive=True,
        len_msg="off_values and on_values must have equal length >= 2",
        finite_msg="off_values and on_values must contain only finite numbers",
        pos_msg="All off_values and on_values must be strictly positive",
    )
    on = _as_finite_float_list(
        on_values,
        "on_values",
        min_len=2,
        strictly_positive=True,
        len_msg="off_values and on_values must have equal length >= 2",
        finite_msg="off_values and on_values must contain only finite numbers",
        pos_msg="All off_values and on_values must be strictly positive",
    )
    if len(off) != len(on):
        raise ValueError("off_values and on_values must have equal length >= 2")

    n = len(off)
    if pair_orders is None:
        eff_orders = list(build_balanced_ab_schedule(n)["orders"])
        orders_inferred = True
    else:
        if len(pair_orders) != n:
            raise ValueError("pair_orders must have the same length as off_values and on_values")
        eff_orders = [_normalize_pair_order(o) for o in pair_orders]
        orders_inferred = False
    if higher_is_better:
        deltas = [((b - a) / a) * 100.0 for a, b in zip(off, on)]
    else:
        # Lower is better (e.g., ms/ev or us): positive delta means speedup (reduction)
        deltas = [((a - b) / a) * 100.0 for a, b in zip(off, on)]

    wins = sum(1 for d in deltas if d > 0.0)
    mean_off = _mean(off)
    mean_on = _mean(on)
    std_off = _std(off, ddof=1)
    std_on = _std(on, ddof=1)
    cv_off = (std_off / mean_off) * 100.0
    cv_on = (std_on / mean_on) * 100.0 if mean_on > 0 else 0.0

    mean_d = _mean(deltas)
    median_d = _median(deltas)
    std_d = _std(deltas, ddof=1)
    ac_info = newey_west_hac_sem(deltas)
    sem_d = float(ac_info["sem_eff_pct"])
    t_crit = t_critical_95(n - 1)
    half_width = t_crit * sem_d
    t_lo = mean_d - half_width
    t_hi = mean_d + half_width

    # Deterministic paired bootstrap CI (pure stdlib PRNG)
    rng = random.Random(seed)
    boot_count = max(1, int(n_boot))
    boot_means = [
        sum(deltas[rng.randrange(n)] for _ in range(n)) / float(n)
        for _ in range(boot_count)
    ]
    boot_lo = _quantile(boot_means, 2.5)
    boot_hi = _quantile(boot_means, 97.5)

    perm_p = _exact_or_mc_signflip_p(deltas, seed=seed)

    # Thermal drift across pair index on OFF baseline
    drift_per_pair = _linear_drift_pct_per_step(off)
    total_drift = abs(drift_per_pair) * (n - 1)
    drift_warning = bool(n >= 3 and total_drift >= 1.5 and total_drift > max(1.0, abs(mean_d)))

    effective_mde = max(half_width, float(noise_floor_pct or 0.0))
    std_eff_power = std_d * float(ac_info["hac_inflation_factor"])
    sigma_for_power = max(std_eff_power, (float(noise_floor_pct) * math.sqrt(n) / t_crit) if noise_floor_pct else 0.0)
    req_0p5 = required_pairs_for_mde(sigma_for_power, 0.5)
    req_1p0 = required_pairs_for_mde(sigma_for_power, 1.0)
    req_obs = required_pairs_for_mde(sigma_for_power, max(0.1, abs(mean_d)))

    tel_corr: dict[str, Any] | None = None
    if telemetry_samples is not None:
        from .live_monitor import correlate_telemetry

        seq_vals: list[float] = []
        seq_arms: list[str] = []
        for idx, ord_tok in enumerate(eff_orders):
            if ord_tok == "AB":
                seq_vals.extend((off[idx], on[idx]))
                seq_arms.extend(("off", "on"))
            else:
                seq_vals.extend((on[idx], off[idx]))
                seq_arms.extend(("on", "off"))

        if iter_windows_ms is not None:
            if len(iter_windows_ms) != len(seq_vals):
                raise ValueError(
                    f"iter_windows_ms length ({len(iter_windows_ms)}) must match 2 * n_pairs ({len(seq_vals)})"
                )
            windows_seq = [(float(w[0]), float(w[1])) for w in iter_windows_ms]
        else:
            ts_list = [
                float(s["t_ms"])
                for s in telemetry_samples
                if s.get("t_ms") is not None and math.isfinite(float(s["t_ms"]))
            ]
            t_min = min(ts_list) if ts_list else 0.0
            t_max = max(ts_list) if ts_list else float(len(seq_vals)) * 100.0
            if t_max <= t_min:
                t_max = t_min + float(len(seq_vals)) * 100.0
            total_span = t_max - t_min
            weights = [
                (1.0 / max(1e-9, float(v))) if higher_is_better else max(1e-9, float(v))
                for v in seq_vals
            ]
            w_sum = sum(weights)
            windows_seq = []
            cur_t = t_min
            for wi, w in enumerate(weights):
                nxt_t = t_max if wi == len(weights) - 1 else (cur_t + total_span * (w / w_sum))
                windows_seq.append((round(cur_t, 4), round(nxt_t, 4)))
                cur_t = nxt_t

        seq_items = [
            {
                "value": float(val),
                "arm": arm,
                "t_start_ms": float(win[0]),
                "t_end_ms": float(win[1]),
            }
            for val, arm, win in zip(seq_vals, seq_arms, windows_seq)
        ]
        tel_corr = correlate_telemetry(
            seq_items,
            telemetry_samples,
            arm_labels=seq_arms,
            higher_is_better=higher_is_better,
        )

    confound_warning = bool(tel_corr and tel_corr.get("confound_warning"))

    # Decision classification (telemetry confound, drift, and p_perm all guard STAT_WIN)
    if max_p_perm is not None:
        eff_max_p_perm = float(max_p_perm)
    elif policy is not None:
        eff_max_p_perm = float(policy.max_p_perm)
    elif n >= DEFAULT_GATE_POLICY.min_pairs:
        eff_max_p_perm = float(DEFAULT_GATE_POLICY.max_p_perm)
    else:
        # For small exploratory pair counts (n=2..5), still forbid losses inside STAT_WIN
        eff_max_p_perm = 2.0 / float(1 << n)

    if confound_warning:
        verdict = "VOID_CONFOUND"
    elif drift_warning:
        verdict = "DRIFT_CONTAMINATED"
    elif (
        t_lo > 0.0
        and (noise_floor_pct is None or mean_d > noise_floor_pct)
        and p_perm_passes(perm_p, max_p_perm=eff_max_p_perm)
    ):
        verdict = "STAT_WIN"
    elif t_hi < 0.0 and (noise_floor_pct is None or abs(mean_d) > noise_floor_pct):
        verdict = "STAT_REGRESSION"
    else:
        verdict = "NEUTRAL_OR_UNDERPOWERED"

    pos_bias = check_first_arm_position_bias(
        deltas,
        eff_orders,
        bias_warn_threshold_pct=position_bias_warn_pct,
    )
    pos_bias["orders_inferred"] = orders_inferred
    if orders_inferred:
        pos_bias["first_arm_balanced"] = None
        pos_bias["note"] = (
            "Pair orders were inferred from the default schedule (not recorded); "
            "pass explicit pair_orders to certify first-arm balance."
        )
        first_arm_balanced: bool | None = None
        first_arm_imbalance_warning = False
    else:
        first_arm_balanced = bool(pos_bias["first_arm_balanced"])
        first_arm_imbalance_warning = not first_arm_balanced

    ac_report = {
        "ljung_box": ac_info["ljung_box"],
        "rho_1": ac_info["rho_1"],
        "bartlett_n_eff": ac_info["bartlett_n_eff"],
        "sem_iid_pct": round(float(ac_info["sem_iid_pct"]), 4),
        "sem_hac_pct": round(float(ac_info["sem_hac_pct"]), 4),
        "hac_lag": int(ac_info["hac_lag"]),
        "hac_inflation_factor": float(ac_info["hac_inflation_factor"]),
        "hac_applied": bool(ac_info["hac_applied"]),
    }

    confound_tag = ""
    if confound_warning and tel_corr is not None:
        reasons_raw = tel_corr.get("confound_reasons")
        if isinstance(reasons_raw, list) and reasons_raw:
            c_reason = "; ".join(str(r) for r in reasons_raw[:2])
        else:
            c_reason = str(tel_corr.get("confound_reason") or "telemetry confound detected")
        confound_tag = f" [CONFOUND_VETO: {c_reason}]"
    summary = (
        f"{mean_d:+.2f}% +/- {half_width:.2f}% (95% t-CI [{t_lo:+.2f}%, {t_hi:+.2f}%], "
        f"wins {wins}/{n}, MDE95={effective_mde:.2f}%, p_perm={perm_p:.3f}) -> {verdict}{confound_tag}"
    )

    return PairedABStats(
        n_pairs=n,
        higher_is_better=higher_is_better,
        mean_off=round(mean_off, 4),
        mean_on=round(mean_on, 4),
        std_off=round(std_off, 4),
        std_on=round(std_on, 4),
        cv_off_pct=round(cv_off, 3),
        cv_on_pct=round(cv_on, 3),
        pair_deltas_pct=[round(float(x), 3) for x in deltas],
        wins=wins,
        mean_delta_pct=round(mean_d, 3),
        median_delta_pct=round(median_d, 3),
        std_delta_pct=round(std_d, 3),
        sem_delta_pct=round(sem_d, 3),
        t_crit_95=round(t_crit, 4),
        t_ci95_low_pct=round(t_lo, 3),
        t_ci95_high_pct=round(t_hi, 3),
        boot_ci95_low_pct=round(boot_lo, 3),
        boot_ci95_high_pct=round(boot_hi, 3),
        perm_p_two_sided=round(perm_p, 6),
        observed_mde95_pct=round(effective_mde, 3),
        calibrated_noise_floor_pct=round(noise_floor_pct, 3) if noise_floor_pct is not None else None,
        thermal_drift_off_pct_per_pair=round(drift_per_pair, 3),
        drift_warning=drift_warning,
        required_pairs_for_0p5_pct=req_0p5,
        required_pairs_for_1p0_pct=req_1p0,
        required_pairs_for_observed_effect=req_obs,
        stat_verdict=verdict,
        summary_line=summary,
        pair_orders=eff_orders,
        first_arm_balanced=first_arm_balanced,
        first_arm_imbalance_warning=first_arm_imbalance_warning,
        position_bias=pos_bias,
        autocorrelation=ac_report,
        telemetry_correlation=tel_corr,
    )


def _cochran_c4_df(df: int) -> float:
    """Exact unbiasing factor E[sqrt(chi2(df)/df)] for Gaussian RMS / std estimation."""
    if df <= 0:
        return 1.0
    return math.sqrt(2.0 / float(df)) * math.exp(
        math.lgamma(0.5 * float(df + 1)) - math.lgamma(0.5 * float(df))
    )


def analyze_aa_null(values: Sequence[float]) -> AANullCalibration:
    """Calibrate true hardware noise floor from >=4 consecutive identical (A/A) runs."""
    arr = _as_finite_float_list(
        values,
        "values",
        min_len=4,
        strictly_positive=True,
        len_msg="A/A null calibration requires at least 4 consecutive identical runs",
        finite_msg="All measured values must be finite numbers",
        pos_msg="All measured values must be strictly positive",
    )

    mean_v = _mean(arr)
    std_v = _std(arr, ddof=1)
    cv_pct = (std_v / mean_v) * 100.0
    q25 = _quantile(arr, 25.0)
    q75 = _quantile(arr, 75.0)
    iqr_pct = ((q75 - q25) / mean_v) * 100.0

    # Pair adjacent runs with alternating AB/BA sign cancellation: (1-0), (2-3), (5-4), ...
    n_pairs = len(arr) // 2
    pair_diffs: list[float] = []
    for k in range(n_pairs):
        a = arr[2 * k]
        b = arr[2 * k + 1]
        if k % 2 == 0:
            pair_diffs.append(((b - a) / a) * 100.0)
        else:
            pair_diffs.append(((a - b) / b) * 100.0)
    # Zero-mean null RMS with Cochran c4(df=n_pairs) unbiasing (uses all n_pairs df cleanly)
    rms_pd = math.sqrt(sum(x * x for x in pair_diffs) / float(len(pair_diffs)))
    paired_std = rms_pd / _cochran_c4_df(n_pairs)
    p95_abs = _quantile([abs(x) for x in pair_diffs], 95.0)

    drift = _linear_drift_pct_per_step(arr)
    total_drift = abs(drift) * (len(arr) - 1)
    drift_warning = bool(total_drift >= 1.5)

    mde_table: dict[str, float] = {}
    for k_pairs in (3, 4, 5, 7, 10):
        mde_table[f"N={k_pairs}_pairs"] = round(t_critical_95(k_pairs - 1) * paired_std / math.sqrt(k_pairs), 3)

    return AANullCalibration(
        n_runs=len(arr),
        n_pairs=n_pairs,
        mean=round(mean_v, 4),
        std=round(std_v, 4),
        cv_pct=round(cv_pct, 3),
        iqr_pct=round(iqr_pct, 3),
        paired_diff_std_pct=round(paired_std, 3),
        p95_abs_pair_diff_pct=round(p95_abs, 3),
        thermal_drift_pct_per_run=round(drift, 3),
        drift_warning=drift_warning,
        mde95_by_pairs=mde_table,
    )


def ab_stats_to_dict(st: PairedABStats) -> dict[str, Any]:
    return asdict(st)


def aa_calibration_to_dict(cal: AANullCalibration) -> dict[str, Any]:
    return asdict(cal)


def ab_stats_to_markdown(st: PairedABStats, label: str = "A/B Gate") -> str:
    sched_str = "/".join(st.pair_orders) if st.pair_orders else "n/a"
    req_1p0_s = str(st.required_pairs_for_1p0_pct) if st.required_pairs_for_1p0_pct is not None else ">200"
    req_0p5_s = str(st.required_pairs_for_0p5_pct) if st.required_pairs_for_0p5_pct is not None else ">200"
    lines = [
        f"## Uncertainty Report: {label}",
        "",
        f"- **Summary:** `{st.summary_line}`",
        f"- **Schedule:** `{sched_str}` (`first_arm_balanced={st.first_arm_balanced}`, `imbalance_warning={st.first_arm_imbalance_warning}`)",
        f"- **Baseline (OFF):** `{st.mean_off:.4f}` +/- `{st.std_off:.4f}` (`CV = {st.cv_off_pct:.2f}%`)",
        f"- **Candidate (ON):** `{st.mean_on:.4f}` +/- `{st.std_on:.4f}` (`CV = {st.cv_on_pct:.2f}%`)",
        f"- **Per-Pair Deltas:** `{st.pair_deltas_pct}` (wins `{st.wins}/{st.n_pairs}`)",
        f"- **Student-t 95% CI (df={st.n_pairs - 1}, t={st.t_crit_95:.3f}):** `[{st.t_ci95_low_pct:+.2f}%, {st.t_ci95_high_pct:+.2f}%]`",
        f"- **Bootstrap 95% CI:** `[{st.boot_ci95_low_pct:+.2f}%, {st.boot_ci95_high_pct:+.2f}%]`",
        f"- **Exact Sign-Flip p-value:** `{st.perm_p_two_sided:.4f}`",
        f"- **Thermal Drift (OFF):** `{st.thermal_drift_off_pct_per_pair:+.3f}% / pair` (`drift_warning={st.drift_warning}`)",
        f"- **Power / Sample Size Guide:** MDE95 = `{st.observed_mde95_pct:.2f}%`; need `N={req_1p0_s}` pairs to resolve `1.0%`, `N={req_0p5_s}` pairs to resolve `0.5%`.",
    ]
    pb = st.position_bias
    if pb:
        eff = pb.get("within_pair_position_effect_pct")
        deb = pb.get("debiased_mean_delta_pct")
        ind = pb.get("induced_schedule_bias_pct")
        eff_s = f"{float(eff):+.2f}%" if eff is not None else "n/a"
        deb_s = f"{float(deb):+.2f}%" if deb is not None else "n/a"
        ind_s = f"{float(ind):+.2f}%" if ind is not None else "n/a"
        lines.append(
            f"- **First-Arm Position Bias:** effect=`{eff_s}`, debiased=`{deb_s}`, "
            f"induced_bias=`{ind_s}` (`warning={pb.get('position_bias_warning')}`, "
            f"`contaminated={pb.get('schedule_imbalance_contaminated')}`)"
        )
    ac = st.autocorrelation
    if ac and ac.get("hac_applied"):
        lines.append(
            f"- **Autocorrelation (Newey-West HAC):** `rho_1={ac.get('rho_1')}`, "
            f"`N_eff={ac.get('bartlett_n_eff')}`, SEM inflated `{ac.get('sem_iid_pct')}% -> "
            f"{ac.get('sem_hac_pct')}%` (`x{ac.get('hac_inflation_factor')}`)"
        )
    tc = st.telemetry_correlation
    if tc:
        cw = bool(tc.get("confound_warning"))
        adj = tc.get("clock_adjusted_gain_pct")
        adj_s = f"{float(adj):+.2f}%" if adj is not None else "n/a"
        reasons_raw = tc.get("confound_reasons")
        if isinstance(reasons_raw, list) and reasons_raw:
            reason = "; ".join(str(r) for r in reasons_raw[:2])
        else:
            reason = str(tc.get("confound_reason") or "none")
        lines.append(
            f"- **Telemetry Covariate Control:** `confound_warning={cw}`, "
            f"`clock_adjusted_gain={adj_s}`, `reason={reason}`"
        )
    return "\n".join(lines) + "\n"


def sample_telemetry() -> dict[str, Any]:
    """Zero-load instantaneous snapshot of CPU freq, temperatures, optional RAPL, and GPU clocks/power."""
    snap: dict[str, Any] = {
        "cpu_freq_avg_mhz": None,
        "cpu_freq_min_mhz": None,
        "cpu_freq_max_mhz": None,
        "cpu_temp_c": None,
        "rapl_energy_uj": None,
        "gpu_clock_sm_mhz": None,
        "gpu_clock_mem_mhz": None,
        "gpu_temp_c": None,
        "gpu_power_w": None,
        "gpu_vram_used_mib": None,
    }

    freqs: list[float] = []
    cpu_dir = Path("/sys/devices/system/cpu")
    if cpu_dir.exists():
        for fp in sorted(cpu_dir.glob("cpu[0-9]*/cpufreq/scaling_cur_freq")):
            try:
                khz = int(fp.read_text(encoding="utf-8").strip())
                freqs.append(khz / 1000.0)
            except Exception:
                pass
    if freqs:
        snap["cpu_freq_avg_mhz"] = round(sum(freqs) / float(len(freqs)), 1)
        snap["cpu_freq_min_mhz"] = round(min(freqs), 1)
        snap["cpu_freq_max_mhz"] = round(max(freqs), 1)

    # CPU package temp via thermal_zone / hwmon (best-effort, unprivileged)
    tz_root = Path("/sys/class/thermal")
    if tz_root.exists():
        for tz in sorted(tz_root.glob("thermal_zone*")):
            try:
                tname = (tz / "type").read_text(encoding="utf-8").strip().lower()
                if any(k in tname for k in ("x86_pkg_temp", "coretemp", "k10temp", "tctl", "acpitz")):
                    mc = int((tz / "temp").read_text(encoding="utf-8").strip())
                    snap["cpu_temp_c"] = round(mc / 1000.0, 1)
                    if "pkg" in tname or "k10" in tname or "tctl" in tname:
                        break
            except Exception:
                pass

    # Optional Intel/AMD RAPL energy counter (often root-only due to CVE-2020-8694)
    rapl = Path("/sys/class/powercap/intel-rapl:0/energy_uj")
    if rapl.exists():
        try:
            snap["rapl_energy_uj"] = int(rapl.read_text(encoding="utf-8").strip())
        except PermissionError:
            snap["rapl_energy_uj"] = None
        except Exception:
            pass

    # NVIDIA GPU telemetry (metadata only, zero CUDA context allocation)
    if shutil.which("nvidia-smi"):
        try:
            res = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                cols = [c.strip() for c in res.stdout.strip().splitlines()[0].split(",")]
                if len(cols) >= 5:
                    def _f(s: str) -> float | None:
                        try:
                            return round(float(s), 2)
                        except ValueError:
                            return None

                    snap["gpu_clock_sm_mhz"] = _f(cols[0])
                    snap["gpu_clock_mem_mhz"] = _f(cols[1])
                    snap["gpu_temp_c"] = _f(cols[2])
                    snap["gpu_power_w"] = _f(cols[3])
                    snap["gpu_vram_used_mib"] = _f(cols[4])
        except Exception:
            pass
    need_primary_amd = snap["gpu_power_w"] is None and snap["gpu_clock_sm_mhz"] is None
    if Path("/sys/class/drm").exists():
        # Unprivileged AMD DRM/hwmon & gpu_metrics_v3_0 sampler (works standalone and on dual-GPU APU+eGPU hosts)
        for card_dir in sorted(Path("/sys/class/drm").glob("card[0-9]*")):
            if "-" in card_dir.name:
                continue
            dev_dir = card_dir / "device"
            try:
                vendor = (dev_dir / "vendor").read_text(encoding="utf-8").strip().lower()
            except Exception:
                continue
            if vendor != "0x1002":
                continue
            if need_primary_amd:
                try:
                    vram_b = int((dev_dir / "mem_info_vram_used").read_text(encoding="utf-8").strip())
                    snap["gpu_vram_used_mib"] = round(vram_b / (1024.0 * 1024.0), 2)
                except Exception:
                    pass
                try:
                    gtt_b = int((dev_dir / "mem_info_gtt_used").read_text(encoding="utf-8").strip())
                    snap["gpu_gtt_used_mib"] = round(gtt_b / (1024.0 * 1024.0), 2)
                except Exception:
                    pass
                try:
                    snap["gpu_busy_percent"] = int((dev_dir / "gpu_busy_percent").read_text(encoding="utf-8").strip())
                except Exception:
                    pass
                try:
                    for line in (dev_dir / "pp_dpm_mclk").read_text(encoding="utf-8").splitlines():
                        if "*" in line and "Mhz" in line:
                            m_tok = line.split(":", 1)[-1].split("Mhz")[0].strip()
                            snap["gpu_clock_mem_mhz"] = round(float(m_tok), 2)
                            break
                except Exception:
                    pass
                hwmon_dir = dev_dir / "hwmon"
                if hwmon_dir.exists():
                    for mon in sorted(hwmon_dir.glob("hwmon*")):
                        try:
                            fq = int((mon / "freq1_input").read_text(encoding="utf-8").strip())
                            snap["gpu_clock_sm_mhz"] = round(fq / 1_000_000.0, 2)
                        except Exception:
                            pass
                        try:
                            tp = int((mon / "temp1_input").read_text(encoding="utf-8").strip())
                            snap["gpu_temp_c"] = round(tp / 1000.0, 1)
                        except Exception:
                            pass
                        for pfile in ("power1_average", "power1_input"):
                            try:
                                pw = int((mon / pfile).read_text(encoding="utf-8").strip())
                                snap["gpu_power_w"] = round(pw / 1_000_000.0, 2)
                                break
                            except Exception:
                                pass
                        break
            gm = read_amd_gpu_metrics(dev_dir / "gpu_metrics")
            if gm is not None:
                snap["amd_gpu_metrics_version"] = gm.get("metrics_version")
                snap["gpu_temp_gfx_c"] = gm.get("temperature_gfx_c")
                snap["gpu_temp_soc_c"] = gm.get("temperature_soc_c")
                if snap["gpu_temp_c"] is None:
                    snap["gpu_temp_c"] = gm.get("temperature_gfx_c") or gm.get("temperature_soc_c")
                if snap["cpu_temp_c"] is None:
                    snap["cpu_temp_c"] = gm.get("temperature_soc_c")
                if need_primary_amd and gm.get("gfxclk_mhz") is not None:
                    snap["gpu_clock_sm_mhz"] = gm.get("gfxclk_mhz")
                if need_primary_amd and gm.get("uclk_mhz") is not None:
                    snap["gpu_clock_mem_mhz"] = gm.get("uclk_mhz")
                if snap["gpu_power_w"] is None and gm.get("socket_power_w") is not None:
                    snap["gpu_power_w"] = gm.get("socket_power_w")
                snap["socket_power_w"] = gm.get("socket_power_w")
                snap["apu_power_w"] = gm.get("apu_power_w")
                snap["gfx_power_w"] = gm.get("gfx_power_w")
                snap["all_core_power_w"] = gm.get("all_core_power_w")
                snap["core_power_mw"] = gm.get("core_power_mw")
                snap["core_freq_mhz"] = gm.get("core_freq_mhz")
                snap["core_c0_pct"] = gm.get("core_c0_pct")
                snap["gfx_activity_pct"] = gm.get("gfx_activity_pct")
                snap["fclk_mhz"] = gm.get("fclk_mhz")
                snap["uclk_mhz"] = gm.get("uclk_mhz")
                snap["socclk_mhz"] = gm.get("socclk_mhz")
                snap["dram_reads_mbs_raw_u16"] = gm.get("dram_reads_mbs")
                snap["dram_writes_mbs_raw_u16"] = gm.get("dram_writes_mbs")
                snap["dram_reads_u16_wraps_at_65536_mbs"] = True
                snap["throttle_residency"] = gm.get("throttle_residency")
            break

    return snap


def clock_normalize(
    values: list[float],
    clocks_mhz: list[float],
    *,
    higher_is_better: bool = True,
    ref_clock_mhz: float | None = None,
) -> dict[str, Any]:
    """Normalize throughput or latency by observed hardware clock to suppress PL1/boost jitter."""
    v = _as_finite_float_list(
        values,
        "values",
        min_len=2,
        len_msg="values and clocks_mhz must have equal length >= 2",
        finite_msg="All values and clocks_mhz must be finite numbers",
    )
    c = _as_finite_float_list(
        clocks_mhz,
        "clocks_mhz",
        min_len=2,
        len_msg="values and clocks_mhz must have equal length >= 2",
        finite_msg="All values and clocks_mhz must be finite numbers",
    )
    if len(v) != len(c):
        raise ValueError("values and clocks_mhz must have equal length >= 2")
    if any(x <= 0.0 for x in v) or any(x <= 0.0 for x in c):
        raise ValueError("All values and clocks_mhz must be strictly positive")

    ref = float(ref_clock_mhz) if ref_clock_mhz is not None else _mean(c)
    if higher_is_better:
        # Throughput scales ~linearly with clock: normalize up/down to reference clock
        norm = [vi * (ref / ci) for vi, ci in zip(v, c)]
    else:
        # Latency scales inversely with clock: higher clock -> lower ms -> scale by (c / ref)
        norm = [vi * (ci / ref) for vi, ci in zip(v, c)]

    raw_cv = (_std(v, ddof=1) / _mean(v)) * 100.0
    norm_cv = (_std(norm, ddof=1) / _mean(norm)) * 100.0
    reduction = round(raw_cv / norm_cv, 2) if norm_cv > 1e-9 else float("inf")
    clock_ratio = min(c) / max(c)

    return {
        "ref_clock_mhz": round(ref, 2),
        "raw_cv_pct": round(raw_cv, 3),
        "normalized_cv_pct": round(norm_cv, 3),
        "cv_reduction_factor": reduction,
        "clock_stability_min_over_max": round(clock_ratio, 4),
        "throttling_detected": clock_ratio < 0.92,
        "normalized_values": [round(float(x), 4) for x in norm],
    }


def adaptive_stop_decision(
    off_values: list[float],
    on_values: list[float],
    *,
    higher_is_better: bool = True,
    target_stdrel_pct: float = 0.5,
    min_pairs: int = 3,
    max_pairs: int = 10,
    noise_floor_pct: float | None = None,
    pair_orders: Sequence[str] | None = None,
    alpha: float = 0.05,
    alpha_spending: str = "obf",
    prev_look_pairs: int | None = None,
) -> dict[str, Any]:
    """Group-sequential adaptive stopping rule with Lan-DeMets O'Brien-Fleming alpha spending."""
    spend_mode = str(alpha_spending).strip().lower()
    if spend_mode not in ("obf", "none"):
        raise ValueError(f"Unsupported alpha_spending mode: {alpha_spending!r} (expected 'obf' or 'none')")
    st = analyze_paired_ab(
        off_values,
        on_values,
        higher_is_better=higher_is_better,
        noise_floor_pct=noise_floor_pct,
        pair_orders=pair_orders,
    )
    n = st.n_pairs
    stdrel_sem = st.sem_delta_pct

    eff_prev = 0
    if spend_mode == "obf" and max_pairs > min_pairs and n >= min_pairs:
        if prev_look_pairs is not None:
            eff_prev = max(0, min(n - 1, int(prev_look_pairs)))
        else:
            eff_prev = 0 if n <= min_pairs else (n - 1)
        look_alpha = obrien_fleming_step_alpha(n, max_pairs, eff_prev, alpha=alpha)
    else:
        look_alpha = float(alpha)
    t_crit_look = t_critical(n - 1, look_alpha)
    seq_hw = t_crit_look * stdrel_sem
    seq_lo = st.mean_delta_pct - seq_hw
    seq_hi = st.mean_delta_pct + seq_hw
    seq_win = bool(
        st.stat_verdict != "DRIFT_CONTAMINATED"
        and seq_lo > 0.0
        and (noise_floor_pct is None or st.mean_delta_pct > noise_floor_pct)
    )
    seq_reg = bool(
        st.stat_verdict != "DRIFT_CONTAMINATED"
        and seq_hi < 0.0
        and (noise_floor_pct is None or abs(st.mean_delta_pct) > noise_floor_pct)
    )

    if st.stat_verdict == "DRIFT_CONTAMINATED":
        action = "STOP_DRIFT_REWARM"
        reason = "Thermal drift exceeds signal; discard series, re-warm hardware, and restart."
    elif n < min_pairs:
        action = "CONTINUE_NEXT_PAIR"
        reason = f"Below min_pairs ({n} < {min_pairs})."
    elif seq_win and (stdrel_sem <= target_stdrel_pct or seq_lo >= 1.5 or st.t_ci95_low_pct >= 1.5):
        action = "STOP_WIN"
        reason = (
            f"OBF-resolved win at N={n}/{max_pairs} (alpha_look={look_alpha:.5f}, "
            f"seq CI [{seq_lo:+.2f}%, {seq_hi:+.2f}%])."
        )
    elif seq_reg and (stdrel_sem <= target_stdrel_pct or seq_hi <= -1.0 or st.t_ci95_high_pct <= -1.0):
        action = "STOP_REGRESSION"
        reason = (
            f"OBF-resolved regression at N={n}/{max_pairs} (alpha_look={look_alpha:.5f}, "
            f"seq CI [{seq_lo:+.2f}%, {seq_hi:+.2f}%])."
        )
    elif n >= max_pairs:
        if seq_win:
            action = "STOP_WIN"
            reason = (
                f"Reached max_pairs={max_pairs} with OBF-resolved win "
                f"(seq CI [{seq_lo:+.2f}%, {seq_hi:+.2f}%])."
            )
        elif seq_reg:
            action = "STOP_REGRESSION"
            reason = (
                f"Reached max_pairs={max_pairs} with OBF-resolved regression "
                f"(seq CI [{seq_lo:+.2f}%, {seq_hi:+.2f}%])."
            )
        else:
            action = "STOP_NEUTRAL_MAX_PAIRS"
            reason = (
                f"Reached max_pairs={max_pairs} with sequential CI still straddling 0 "
                f"([{seq_lo:+.2f}%, {seq_hi:+.2f}%])."
            )
    elif stdrel_sem <= target_stdrel_pct and abs(st.mean_delta_pct) <= max(0.3, float(noise_floor_pct or 0.0)):
        action = "STOP_NEUTRAL_CONVERGED"
        reason = f"SEM ({stdrel_sem:.2f}%) <= target ({target_stdrel_pct:.2f}%) and effect is within noise."
    else:
        req_obs = st.required_pairs_for_observed_effect
        est_total = max_pairs if req_obs is None else min(max_pairs, max(n + 1, req_obs))
        action = "CONTINUE_NEXT_PAIR"
        reason = (
            f"Underpowered at N={n}/{max_pairs} (SEM={stdrel_sem:.2f}%, "
            f"OBF CI [{seq_lo:+.2f}%, {seq_hi:+.2f}%]); collect up to N={est_total} pairs."
        )

    return {
        "action": action,
        "reason": reason,
        "n_pairs": n,
        "sem_delta_pct": round(stdrel_sem, 3),
        "target_stdrel_pct": target_stdrel_pct,
        "alpha_spending": spend_mode,
        "nominal_alpha": round(float(alpha), 6),
        "look_alpha": round(float(look_alpha), 6),
        "prev_look_pairs": int(eff_prev),
        "t_crit_look": round(float(t_crit_look), 4),
        "seq_ci_low_pct": round(float(seq_lo), 3),
        "seq_ci_high_pct": round(float(seq_hi), 3),
        "stats": ab_stats_to_dict(st),
    }


def wait_for_cooldown(
    *,
    max_cpu_temp_c: float = 80.0,
    max_gpu_temp_c: float = 72.0,
    max_wait_s: float = 45.0,
    poll_interval_s: float = 2.0,
    telemetry_fn: Callable[[], dict[str, Any]] = sample_telemetry,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Wait after a build until CPU/GPU temperatures settle to prevent DRIFT_CONTAMINATED runs."""
    snap = telemetry_fn()
    start_cpu = snap.get("cpu_temp_c")
    start_gpu = snap.get("gpu_temp_c")
    waited = 0.0
    polls = 0

    def _is_cool(s: dict[str, Any]) -> bool:
        ct = s.get("cpu_temp_c")
        gt = s.get("gpu_temp_c")
        cpu_ok = (ct is None) or (float(ct) <= max_cpu_temp_c)
        gpu_ok = (gt is None) or (float(gt) <= max_gpu_temp_c)
        return cpu_ok and gpu_ok

    while not _is_cool(snap) and waited < max_wait_s:
        step = min(poll_interval_s, max_wait_s - waited)
        if step <= 0:
            break
        sleep_fn(step)
        waited += step
        polls += 1
        snap = telemetry_fn()

    return {
        "cooled": _is_cool(snap),
        "waited_s": round(waited, 2),
        "polls": polls,
        "max_cpu_temp_c": max_cpu_temp_c,
        "max_gpu_temp_c": max_gpu_temp_c,
        "start_cpu_temp_c": start_cpu,
        "end_cpu_temp_c": snap.get("cpu_temp_c"),
        "start_gpu_temp_c": start_gpu,
        "end_gpu_temp_c": snap.get("gpu_temp_c"),
        "end_cpu_freq_avg_mhz": snap.get("cpu_freq_avg_mhz"),
        "end_gpu_clock_sm_mhz": snap.get("gpu_clock_sm_mhz"),
    }


def binary_sha256(path: str | Path) -> dict[str, Any]:
    """Compute streaming SHA-256 of a compiled binary to prevent redundant full test passes."""
    p = Path(path)
    h = hashlib.sha256()
    size = 0
    with p.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
    return {"path": str(p), "size_bytes": size, "sha256": h.hexdigest()}


def compute_log_accuracy_metrics(
    pred: Sequence[float],
    obs: Sequence[float],
    *,
    underpredict_threshold: float = -0.02,
) -> dict[str, Any]:
    """Compute Tofallis (2015) Log-Accuracy Ratio & Hoefler-Belli (SC15) GeoMean metrics.

    Uses ln(pred / obs), which is scale-symmetric across multiplicative over- and under-prediction
    and avoids MAPE's systematic bias toward underpredicting models.
    """
    y_pred = _as_finite_float_list(
        pred,
        "pred",
        min_len=1,
        len_msg="pred and obs must be 1D sequences of equal length >= 1",
        finite_msg="pred and obs must contain only finite numbers",
    )
    y_obs = _as_finite_float_list(
        obs,
        "obs",
        min_len=1,
        len_msg="pred and obs must be 1D sequences of equal length >= 1",
        finite_msg="pred and obs must contain only finite numbers",
    )
    if len(y_obs) != len(y_pred):
        raise ValueError("pred and obs must be 1D sequences of equal length >= 1")
    if any(v <= 0.0 for v in y_pred) or any(v <= 0.0 for v in y_obs):
        raise ValueError("pred and obs must be strictly positive for log-accuracy ratios")

    n = len(y_obs)
    log_r = [math.log(p / o) for p, o in zip(y_pred, y_obs)]
    abs_log_r = [abs(x) for x in log_r]

    mean_lr = _mean(log_r)
    geomean_r = math.exp(mean_lr)
    med_abs_lr = _median(abs_log_r)
    p90_abs_lr = _quantile(abs_log_r, 90.0)
    rms_lr = math.sqrt(_mean([x * x for x in log_r]))
    med_log_acc_pct = (math.exp(med_abs_lr) - 1.0) * 100.0
    signed_bias_pct = (geomean_r - 1.0) * 100.0
    frac_under = float(sum(1 for x in log_r if x < 0.0)) / float(n)
    under_flag = bool((mean_lr < float(underpredict_threshold)) and (frac_under >= 0.5))

    return {
        "n": n,
        "mean_log_ratio": round(mean_lr, 6),
        "geomean_ratio": round(geomean_r, 6),
        "median_abs_log_ratio": round(med_abs_lr, 6),
        "p90_abs_log_ratio": round(p90_abs_lr, 6),
        "rms_log_ratio": round(rms_lr, 6),
        "median_log_acc_pct": round(med_log_acc_pct, 4),
        "signed_bias_pct": round(signed_bias_pct, 4),
        "frac_underpredict": round(frac_under, 4),
        "underpredict_bias_flag": under_flag,
    }


def _gammaincc(a: float, x: float) -> float:
    """Upper regularized incomplete gamma Q(a, x) = Gamma(a, x) / Gamma(a) (exact to <1e-13)."""
    if a <= 0.0:
        raise ValueError("shape parameter a must be > 0")
    if x <= 0.0:
        return 1.0
    lg_a = math.lgamma(a)
    if x < a + 1.0:
        # Series expansion for lower regularized P(a, x)
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(500):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) <= abs(total) * 1e-15:
                break
        p_val = total * math.exp(-x + a * math.log(x) - lg_a)
        return max(0.0, min(1.0, 1.0 - p_val))
    # Modified Lentz continued fraction for upper regularized Q(a, x)
    fpmin = 1e-300
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / (b if abs(b) > fpmin else fpmin)
    h = d
    for i in range(1, 500):
        an = -float(i) * (float(i) - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= 1e-15:
            break
    q_val = math.exp(-x + a * math.log(x) - lg_a) * h
    return max(0.0, min(1.0, q_val))


def _chi2_sf(q_stat: float, df: int) -> float:
    """Exact upper-tail survival probability P(chi^2_df >= q_stat) via regularized incomplete gamma."""
    if df <= 0:
        raise ValueError("df must be >= 1")
    if q_stat <= 0.0:
        return 1.0
    return _gammaincc(0.5 * float(df), 0.5 * float(q_stat))


def ljung_box_whiteness_test(
    residuals: Sequence[float],
    max_lag: int | None = None,
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Ljung-Box (1978) portmanteau whiteness test + Bartlett effective sample size N_eff.

    Uses pure-stdlib upper regularized incomplete gamma for exact chi-squared p-values.
    """
    arr = _as_finite_float_list(
        residuals,
        "residuals",
        min_len=3,
        len_msg="residuals must be a 1D sequence of length >= 3",
        finite_msg="residuals must contain only finite numbers",
    )
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError("alpha must lie strictly in (0, 1)")

    n = len(arr)
    h = min(10, max(1, n // 5)) if max_lag is None else int(max_lag)
    if h < 1 or h >= n:
        raise ValueError(f"max_lag must satisfy 1 <= max_lag < len(residuals) (got {h} for n={n})")

    m = _mean(arr)
    centered = [x - m for x in arr]
    denom = sum(x * x for x in centered)
    if denom <= 1e-15:
        return {
            "n": n,
            "q_stat": 0.0,
            "df": h,
            "p_value": 1.0,
            "alpha": round(float(alpha), 6),
            "rho_1": 0.0,
            "autocorrelations": [0.0] * h,
            "bartlett_n_eff": float(n),
            "white_noise_pass": True,
            "autocorrelation_warning": False,
        }

    rhos: list[float] = []
    q_sum = 0.0
    for k in range(1, h + 1):
        num = sum(a * b for a, b in zip(centered[k:], centered[:-k]))
        rk = num / denom
        rhos.append(rk)
        q_sum += (rk * rk) / float(n - k)

    q_stat = float(n * (n + 2)) * q_sum
    p_val = _chi2_sf(q_stat, h)
    rho_1 = rhos[0]
    rho_pos = max(0.0, min(0.999, rho_1))
    n_eff = max(1.0, float(n) * (1.0 - rho_pos) / (1.0 + rho_pos))
    white_pass = bool(p_val >= float(alpha))
    ac_warn = bool((not white_pass) or (rho_1 > 0.25 and n_eff < 0.70 * float(n)))

    return {
        "n": n,
        "q_stat": round(q_stat, 6),
        "df": h,
        "p_value": round(p_val, 6),
        "alpha": round(float(alpha), 6),
        "rho_1": round(rho_1, 6),
        "autocorrelations": [round(r, 6) for r in rhos],
        "bartlett_n_eff": round(n_eff, 4),
        "white_noise_pass": white_pass,
        "autocorrelation_warning": ac_warn,
    }


def compute_forecast_metrics(
    obs: Sequence[float],
    pred: Sequence[float],
    naive_scale: float | None = None,
) -> dict[str, Any]:
    """Compute Hyndman & Athanasopoulos forecast accuracy metrics + Tofallis log-accuracy keys.

    Companion metrics to MAPE guard against small-denominator inflation (e.g. fast dense models
    dominating cross-model MAPE) and underprediction bias (Tofallis 2015; Hoefler & Belli SC15).
    """
    y_obs = _as_finite_float_list(
        obs,
        "obs",
        min_len=1,
        len_msg="obs and pred must be 1D sequences of equal length >= 1",
        finite_msg="obs and pred must contain only finite numbers",
    )
    y_pred = _as_finite_float_list(
        pred,
        "pred",
        min_len=1,
        len_msg="obs and pred must be 1D sequences of equal length >= 1",
        finite_msg="obs and pred must contain only finite numbers",
    )
    if len(y_obs) != len(y_pred):
        raise ValueError("obs and pred must be 1D sequences of equal length >= 1")

    n = len(y_obs)
    abs_err = [abs(o - p) for o, p in zip(y_obs, y_pred)]
    mae = _mean(abs_err)

    # APE metrics on non-zero denominators (plus exact 0/0 -> 0.0)
    ape_vals: list[float] = []
    for o, e in zip(y_obs, abs_err):
        ao = abs(o)
        if ao > 1e-12:
            ape_vals.append((e / ao) * 100.0)
        elif e <= 1e-12:
            ape_vals.append(0.0)

    if ape_vals:
        mape_pct: float | None = _mean(ape_vals)
        median_ape_pct: float | None = _median(ape_vals)
        max_ape_pct: float | None = max(ape_vals)
    else:
        mape_pct = None
        median_ape_pct = None
        max_ape_pct = None

    # Symmetric MAPE (Hyndman & Athanasopoulos 0..200% scale)
    smape_terms = [
        (200.0 * e) / (abs(o) + abs(p)) if (abs(o) + abs(p)) > 1e-12 else 0.0
        for o, p, e in zip(y_obs, y_pred, abs_err)
    ]
    smape_pct = _mean(smape_terms)

    # Mean Absolute Scaled Error (Hyndman & Athanasopoulos 2006)
    scale_used: float | None = None
    mase: float | None = None
    if naive_scale is not None:
        if not math.isfinite(float(naive_scale)) or float(naive_scale) <= 0.0:
            raise ValueError("naive_scale must be finite and strictly positive")
        scale_used = float(naive_scale)
        mase = mae / scale_used
    elif n >= 2:
        rw_scale = _mean([abs(y_obs[i] - y_obs[i - 1]) for i in range(1, n)])
        if rw_scale > 1e-12:
            scale_used = rw_scale
            mase = mae / scale_used
        elif mae <= 1e-12:
            scale_used = 0.0
            mase = 0.0
    elif mae <= 1e-12:
        mase = 0.0

    # Additive Tofallis (2015) log-accuracy & Hoefler-Belli (SC15) geomean summary keys
    if all(o > 0.0 for o in y_obs) and all(p > 0.0 for p in y_pred):
        log_m = compute_log_accuracy_metrics(y_pred, y_obs)
        log_keys: dict[str, Any] = {
            "mean_log_ratio": log_m["mean_log_ratio"],
            "geomean_ratio": log_m["geomean_ratio"],
            "median_abs_log_ratio": log_m["median_abs_log_ratio"],
            "p90_abs_log_ratio": log_m["p90_abs_log_ratio"],
            "rms_log_ratio": log_m["rms_log_ratio"],
            "median_log_acc_pct": log_m["median_log_acc_pct"],
            "signed_bias_pct": log_m["signed_bias_pct"],
            "underpredict_bias_flag": log_m["underpredict_bias_flag"],
        }
    else:
        log_keys = {
            "mean_log_ratio": None,
            "geomean_ratio": None,
            "median_abs_log_ratio": None,
            "p90_abs_log_ratio": None,
            "rms_log_ratio": None,
            "median_log_acc_pct": None,
            "signed_bias_pct": None,
            "underpredict_bias_flag": False,
        }

    return {
        "n": n,
        "mae": round(mae, 6),
        "mape_pct": round(mape_pct, 6) if mape_pct is not None else None,
        "median_ape_pct": round(median_ape_pct, 6) if median_ape_pct is not None else None,
        "max_ape_pct": round(max_ape_pct, 6) if max_ape_pct is not None else None,
        "smape_pct": round(smape_pct, 6),
        "mase": round(mase, 6) if mase is not None else None,
        "naive_scale": round(scale_used, 6) if scale_used is not None else None,
        **log_keys,
    }


def adaptive_ab_decision(
    pair_deltas: Sequence[float],
    max_pairs: int = 7,
    *,
    min_pairs: int = 3,
    noise_floor_pct: float = 0.0,
    min_effect_pct: float = 0.5,
    alpha: float = 0.05,
    alpha_spending: str = "obf",
    prev_look_pairs: int | None = None,
) -> dict[str, Any]:
    """Group-sequential paired A/B gate recommending STOP_WIN, STOP_LOSS, EXTEND_TO_5, EXTEND_TO_7, or STOP_NEUTRAL.

    Takes paired relative percentage deltas (positive = improvement, negative = regression) and
    applies Lan-DeMets O'Brien-Fleming alpha-spent Student-t boundaries across staged pair
    escalation (3 -> 5 -> 7) plus Newey-West HAC SE inflation when lag-1 rho_1 > 0, keeping
    family-wise Type-I error controlled at <= nominal alpha (default 0.05).
    """
    arr = _as_finite_float_list(
        pair_deltas,
        "pair_deltas",
        min_len=1,
        len_msg="pair_deltas must be a non-empty 1D sequence",
        finite_msg="pair_deltas must contain only finite numbers",
    )
    if max_pairs < 1 or min_pairs < 1:
        raise ValueError("max_pairs and min_pairs must be >= 1")
    spend_mode = str(alpha_spending).strip().lower()
    if spend_mode not in ("obf", "none"):
        raise ValueError(f"Unsupported alpha_spending mode: {alpha_spending!r} (expected 'obf' or 'none')")

    n = len(arr)
    wins = sum(1 for x in arr if x > 0.0)
    losses = sum(1 for x in arr if x < 0.0)
    mean_d = _mean(arr)
    median_d = _median(arr)
    floor = max(0.0, float(noise_floor_pct))
    equiv_band = max(float(min_effect_pct), floor)

    def _extend_choice(cur_n: int, cap_n: int) -> tuple[str, int]:
        if cur_n >= cap_n:
            return "STOP_NEUTRAL", cur_n
        if cur_n < 5 and cap_n >= 5:
            return "EXTEND_TO_5", 5
        if cur_n < 7 and cap_n >= 7:
            return "EXTEND_TO_7", 7
        if cur_n < 5:
            return "EXTEND_TO_5", cap_n
        return "EXTEND_TO_7", cap_n

    if n < 2:
        decision, rec_n = _extend_choice(n, max_pairs)
        return {
            "decision": decision,
            "reason": f"Only N={n} pair collected (below min_pairs={min_pairs}); collect more pairs.",
            "n_pairs": n,
            "max_pairs": int(max_pairs),
            "recommended_total_pairs": int(rec_n),
            "wins": wins,
            "losses": losses,
            "mean_delta_pct": round(mean_d, 4),
            "median_delta_pct": round(median_d, 4),
            "std_delta_pct": 0.0,
            "sem_delta_pct": 0.0,
            "t_ci95_low_pct": None,
            "t_ci95_high_pct": None,
            "t_ci_nominal_low_pct": None,
            "t_ci_nominal_high_pct": None,
            "half_width_pct": None,
            "perm_p_two_sided": 1.0,
            "noise_floor_pct": round(floor, 4),
            "min_effect_pct": round(float(min_effect_pct), 4),
            "alpha_spending": spend_mode,
            "nominal_alpha": round(float(alpha), 6),
            "look_alpha": None,
            "prev_look_pairs": 0,
            "t_crit_look": None,
            "autocorrelation": {},
        }

    std_d = _std(arr, ddof=1)
    ac_info = newey_west_hac_sem(arr)
    sem_d = float(ac_info["sem_eff_pct"])

    eff_prev = 0
    if spend_mode == "obf" and max_pairs > min_pairs and n >= min_pairs:
        if prev_look_pairs is not None:
            eff_prev = max(0, min(n - 1, int(prev_look_pairs)))
        elif n <= min_pairs:
            eff_prev = 0
        elif n <= 5:
            eff_prev = min_pairs
        elif n <= 7:
            eff_prev = max(min_pairs, 5)
        else:
            eff_prev = max(min_pairs, 7)
        look_alpha = obrien_fleming_step_alpha(n, max_pairs, eff_prev, alpha=alpha)
    else:
        look_alpha = float(alpha)

    t_crit_seq = t_critical(n - 1, look_alpha)
    hw = t_crit_seq * sem_d
    ci_lo = mean_d - hw
    ci_hi = mean_d + hw

    t_crit_nom = t_critical(n - 1, float(alpha))
    hw_nom = t_crit_nom * sem_d
    ci_nom_lo = mean_d - hw_nom
    ci_nom_hi = mean_d + hw_nom

    perm_p = _exact_or_mc_signflip_p(arr)

    if n < min_pairs:
        decision, rec_n = _extend_choice(n, max_pairs)
        reason = f"Below min_pairs ({n} < {min_pairs}); extend to N={rec_n} pairs before deciding."
    elif ci_lo > 0.0 and mean_d > floor:
        decision = "STOP_WIN"
        rec_n = n
        reason = (
            f"Resolved win at N={n}/{max_pairs} (alpha_look={look_alpha:.5f}, "
            f"seq t-CI [{ci_lo:+.2f}%, {ci_hi:+.2f}%], mean={mean_d:+.2f}%)."
        )
    elif ci_hi < 0.0 and abs(mean_d) > floor:
        decision = "STOP_LOSS"
        rec_n = n
        reason = (
            f"Resolved regression at N={n}/{max_pairs} (alpha_look={look_alpha:.5f}, "
            f"seq t-CI [{ci_lo:+.2f}%, {ci_hi:+.2f}%], mean={mean_d:+.2f}%)."
        )
    elif n >= max_pairs:
        decision = "STOP_NEUTRAL"
        rec_n = n
        reason = f"Reached max_pairs={max_pairs} with sequential t-CI [{ci_lo:+.2f}%, {ci_hi:+.2f}%] unresolved."
    elif max(abs(ci_nom_lo), abs(ci_nom_hi)) < equiv_band:
        decision = "STOP_NEUTRAL"
        rec_n = n
        reason = (
            f"Bounded within equivalence band +/-{equiv_band:.2f}% at N={n} "
            f"(nominal 95% t-CI [{ci_nom_lo:+.2f}%, {ci_nom_hi:+.2f}%])."
        )
    else:
        decision, rec_n = _extend_choice(n, max_pairs)
        reason = (
            f"Ambiguous at N={n}/{max_pairs} (seq t-CI [{ci_lo:+.2f}%, {ci_hi:+.2f}%], "
            f"half_width={hw:.2f}%); escalate to N={rec_n} pairs."
        )

    ac_report = {
        "ljung_box": ac_info["ljung_box"],
        "rho_1": ac_info["rho_1"],
        "bartlett_n_eff": ac_info["bartlett_n_eff"],
        "sem_iid_pct": round(float(ac_info["sem_iid_pct"]), 4),
        "sem_hac_pct": round(float(ac_info["sem_hac_pct"]), 4),
        "hac_lag": int(ac_info["hac_lag"]),
        "hac_inflation_factor": float(ac_info["hac_inflation_factor"]),
        "hac_applied": bool(ac_info["hac_applied"]),
    }

    return {
        "decision": decision,
        "reason": reason,
        "n_pairs": n,
        "max_pairs": int(max_pairs),
        "recommended_total_pairs": int(rec_n),
        "wins": wins,
        "losses": losses,
        "mean_delta_pct": round(mean_d, 4),
        "median_delta_pct": round(median_d, 4),
        "std_delta_pct": round(std_d, 4),
        "sem_delta_pct": round(sem_d, 4),
        "t_ci95_low_pct": round(ci_lo, 4),
        "t_ci95_high_pct": round(ci_hi, 4),
        "t_ci_nominal_low_pct": round(ci_nom_lo, 4),
        "t_ci_nominal_high_pct": round(ci_nom_hi, 4),
        "half_width_pct": round(hw, 4),
        "perm_p_two_sided": round(perm_p, 4),
        "noise_floor_pct": round(floor, 4),
        "min_effect_pct": round(float(min_effect_pct), 4),
        "alpha_spending": spend_mode,
        "nominal_alpha": round(float(alpha), 6),
        "look_alpha": round(float(look_alpha), 6),
        "prev_look_pairs": int(eff_prev),
        "t_crit_look": round(float(t_crit_seq), 4),
        "autocorrelation": ac_report,
    }


def _norm_ppf(p: float) -> float:
    """Acklam rational approximation of standard normal inverse CDF (<1.15e-9 max error)."""
    if not (0.0 < p < 1.0):
        raise ValueError("p must lie strictly in (0, 1)")
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= p_high:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def _mw_exact_counts(n1: int, n2: int) -> list[int]:
    """Exact integer counts of Mann-Whitney U = 0..n1*n2 via Gaussian binomial q-polynomial."""
    max_u = n1 * n2
    dp = [1] + [0] * max_u
    for k in range(1, n1 + 1):
        shift = n2 + k
        for u in range(max_u, shift - 1, -1):
            dp[u] -= dp[u - shift]
        for u in range(k, max_u + 1):
            dp[u] += dp[u - k]
    return dp


def _mw_exact_tied_p(doubled_ranks: list[int], n1: int, r1_doubled_obs: int) -> float:
    """Exact two-sided permutation p-value for Mann-Whitney U with arbitrary ties."""
    n_tot = len(doubled_ranks)
    total_ways = math.comb(n_tot, n1)
    layers: list[dict[int, int]] = [{} for _ in range(n1 + 1)]
    layers[0][0] = 1
    for idx, dr in enumerate(doubled_ranks):
        k_hi = min(n1, idx + 1)
        k_lo = max(1, n1 - (n_tot - 1 - idx))
        for k in range(k_hi, k_lo - 1, -1):
            prev = layers[k - 1]
            cur = layers[k]
            for s, cnt in prev.items():
                ns = s + dr
                cur[ns] = cur.get(ns, 0) + cnt
    mean_doubled = n1 * (n_tot + 1)
    obs_dev = abs(r1_doubled_obs - mean_doubled)
    extreme_ways = sum(
        cnt for s, cnt in layers[n1].items() if abs(s - mean_doubled) >= obs_dev
    )
    return min(1.0, float(extreme_ways) / float(total_ways))


def mann_whitney_u_test(
    sample_a: Sequence[float],
    sample_b: Sequence[float],
    *,
    alpha: float = 0.05,
    exact_max_n: int = 20,
    continuity_correction: bool = True,
) -> dict[str, Any]:
    """Two-sided Mann-Whitney U test (exact DP for small untied or tied samples, tie-corrected normal otherwise).

    Direction convention: sample_a = baseline (OFF), sample_b = candidate (ON).
    rank_biserial > 0 and cles > 0.5 indicate sample_b tends to be larger than sample_a.
    """
    a = _as_finite_float_list(
        sample_a,
        "sample_a",
        min_len=1,
        len_msg="sample_a and sample_b must be non-empty 1D sequences",
        finite_msg="sample_a and sample_b must contain only finite numbers",
    )
    b = _as_finite_float_list(
        sample_b,
        "sample_b",
        min_len=1,
        len_msg="sample_a and sample_b must be non-empty 1D sequences",
        finite_msg="sample_a and sample_b must contain only finite numbers",
    )
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError("alpha must lie strictly in (0, 1)")

    n1 = len(a)
    n2 = len(b)
    n_tot = n1 + n2

    # Compute pooled midranks and exact tie-correction sum T = sum(t_k^3 - t_k)
    pooled = [(float(v), 0) for v in a] + [(float(v), 1) for v in b]
    pooled.sort(key=lambda item: item[0])

    r1 = 0.0
    r2 = 0.0
    doubled_ranks: list[int] = []
    r1_doubled_obs = 0
    tie_sum = 0.0
    has_ties = False
    i = 0
    while i < n_tot:
        j = i + 1
        while j < n_tot and pooled[j][0] == pooled[i][0]:
            j += 1
        t_k = j - i
        if t_k > 1:
            has_ties = True
            tie_sum += float(t_k * t_k * t_k - t_k)
        # 1-based positions [i+1 .. j] -> midrank = (i + 1 + j) / 2.0
        doubled_midrank = i + 1 + j
        midrank = 0.5 * float(doubled_midrank)
        for k in range(i, j):
            doubled_ranks.append(doubled_midrank)
            if pooled[k][1] == 0:
                r1 += midrank
                r1_doubled_obs += doubled_midrank
            else:
                r2 += midrank
        i = j

    u_a = r1 - 0.5 * float(n1 * (n1 + 1))
    u_b = r2 - 0.5 * float(n2 * (n2 + 1))
    prod = float(n1 * n2)
    u_stat = min(u_a, u_b)
    cles = u_b / prod
    rank_biserial = 2.0 * cles - 1.0

    mu_u = 0.5 * prod
    denom_tie = float(n_tot * (n_tot - 1)) if n_tot > 1 else 1.0
    var_u = (prod / 12.0) * (float(n_tot + 1) - (tie_sum / denom_tie))
    if var_u <= 1e-12:
        z_stat = 0.0
        p_asym = 1.0
    else:
        sd_u = math.sqrt(var_u)
        diff = u_b - mu_u
        corr = 0.5 if continuity_correction else 0.0
        z_abs = max(0.0, abs(diff) - corr) / sd_u
        z_stat = math.copysign(z_abs, diff) if z_abs > 0.0 else 0.0
        p_asym = float(math.erfc(z_abs / math.sqrt(2.0)))

    use_exact_untied = (not has_ties) and (n1 <= exact_max_n) and (n2 <= exact_max_n) and (n1 * n2 <= 400)
    use_exact_tied = (
        has_ties
        and (n1 <= exact_max_n)
        and (n2 <= exact_max_n)
        and (math.comb(n_tot, n1) <= 20000)
    )
    if use_exact_untied:
        counts = _mw_exact_counts(n1, n2)
        total_ways = sum(counts)
        u_int = int(round(u_stat))
        tail_ways = sum(counts[: u_int + 1])
        p_val = min(1.0, 2.0 * (float(tail_ways) / float(total_ways)))
        method = "exact"
    elif use_exact_tied:
        p_val = _mw_exact_tied_p(doubled_ranks, n1, r1_doubled_obs)
        method = "exact_tied"
    else:
        p_val = p_asym
        method = "asymptotic"

    return {
        "n_a": n1,
        "n_b": n2,
        "u_a": round(u_a, 4),
        "u_b": round(u_b, 4),
        "u_stat": round(u_stat, 4),
        "z_stat": round(z_stat, 6),
        "p_value": round(p_val, 6),
        "p_asymptotic": round(p_asym, 6),
        "alpha": round(float(alpha), 6),
        "significant": bool(p_val < float(alpha)),
        "method": method,
        "has_ties": has_ties,
        "rank_biserial": round(rank_biserial, 6),
        "cles": round(cles, 6),
    }


def hodges_lehmann_shift_ci(
    sample_a: Sequence[float],
    sample_b: Sequence[float],
    *,
    higher_is_better: bool = True,
    alpha: float = 0.05,
    exact_max_n: int = 20,
) -> dict[str, Any]:
    """Hodges-Lehmann median pairwise shift and distribution-free Moses CI (benchstat style).

    Positive shift always means candidate (sample_b) improved over baseline (sample_a):
      - higher_is_better=True: pairwise differences b_j - a_i (e.g. tok/s)
      - higher_is_better=False: pairwise differences a_i - b_j (e.g. ms latency)
    Also computes pairwise relative percentage shift and CI when all values are strictly positive.
    """
    a = _as_finite_float_list(
        sample_a,
        "sample_a",
        min_len=1,
        len_msg="sample_a and sample_b must be non-empty 1D sequences",
        finite_msg="sample_a and sample_b must contain only finite numbers",
    )
    b = _as_finite_float_list(
        sample_b,
        "sample_b",
        min_len=1,
        len_msg="sample_a and sample_b must be non-empty 1D sequences",
        finite_msg="sample_a and sample_b must contain only finite numbers",
    )
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError("alpha must lie strictly in (0, 1)")

    n1 = len(a)
    n2 = len(b)
    m = n1 * n2

    diffs = sorted((bj - ai) if higher_is_better else (ai - bj) for ai in a for bj in b)
    shift = _median(diffs)

    all_pos = all(ai > 0.0 for ai in a) and all(bj > 0.0 for bj in b)
    if all_pos:
        if higher_is_better:
            rel_pct = sorted(((bj - ai) / ai) * 100.0 for ai in a for bj in b)
        else:
            rel_pct = sorted(((ai - bj) / ai) * 100.0 for ai in a for bj in b)
        shift_pct: float | None = _median(rel_pct)
    else:
        rel_pct = []
        shift_pct = None

    use_exact = (n1 <= exact_max_n) and (n2 <= exact_max_n) and (m <= 400)
    if use_exact:
        counts = _mw_exact_counts(n1, n2)
        total_ways = float(sum(counts))
        half_alpha = 0.5 * float(alpha)
        cum = 0
        c_alpha = 1
        achieved_tail = counts[0] / total_ways
        for u in range(0, m // 2):
            cum += counts[u]
            tail_p = float(cum) / total_ways
            if tail_p <= half_alpha + 1e-12:
                c_alpha = u + 1
                achieved_tail = tail_p
            else:
                break
        lo_idx = max(0, min(m - 1, c_alpha - 1))
        hi_idx = max(lo_idx, min(m - 1, m - c_alpha))
        achieved_conf = max(0.0, min(1.0, 1.0 - 2.0 * achieved_tail))
        ci_method = "exact"
    else:
        z_crit = _norm_ppf(1.0 - 0.5 * float(alpha))
        sd_u = math.sqrt(float(n1 * n2 * (n1 + n2 + 1)) / 12.0)
        c_alpha = int(round(0.5 * float(m) - z_crit * sd_u))
        c_alpha = max(1, min(max(1, m // 2), c_alpha))
        lo_idx = c_alpha - 1
        hi_idx = m - c_alpha
        achieved_conf = 1.0 - float(alpha)
        ci_method = "asymptotic"

    ci_low = float(diffs[lo_idx])
    ci_high = float(diffs[hi_idx])
    ci_low_pct: float | None = float(rel_pct[lo_idx]) if all_pos else None
    ci_high_pct: float | None = float(rel_pct[hi_idx]) if all_pos else None

    return {
        "n_a": n1,
        "n_b": n2,
        "higher_is_better": bool(higher_is_better),
        "shift": round(shift, 6),
        "ci_low": round(ci_low, 6),
        "ci_high": round(ci_high, 6),
        "shift_pct": round(shift_pct, 4) if shift_pct is not None else None,
        "ci_low_pct": round(ci_low_pct, 4) if ci_low_pct is not None else None,
        "ci_high_pct": round(ci_high_pct, 4) if ci_high_pct is not None else None,
        "alpha": round(float(alpha), 6),
        "achieved_confidence": round(achieved_conf, 6),
        "ci_method": ci_method,
        "order_lo_idx": int(lo_idx),
        "order_hi_idx": int(hi_idx),
    }


def compare_nonparametric_ab(
    sample_a: Sequence[float],
    sample_b: Sequence[float],
    *,
    higher_is_better: bool = True,
    alpha: float = 0.05,
    noise_floor_pct: float | None = None,
    exact_max_n: int = 20,
) -> dict[str, Any]:
    """Unified benchstat-style nonparametric A/B gate combining Mann-Whitney U and Hodges-Lehmann CI."""
    mw = mann_whitney_u_test(sample_a, sample_b, alpha=alpha, exact_max_n=exact_max_n)
    hl = hodges_lehmann_shift_ci(
        sample_a, sample_b, higher_is_better=higher_is_better, alpha=alpha, exact_max_n=exact_max_n,
    )
    floor = float(noise_floor_pct) if noise_floor_pct is not None else None
    above_floor = (
        True
        if (floor is None or hl["shift_pct"] is None)
        else (abs(float(hl["shift_pct"])) > max(0.0, floor))
    )

    if mw["significant"] and hl["shift"] > 0.0 and above_floor:
        verdict = "STAT_WIN"
    elif mw["significant"] and hl["shift"] < 0.0 and above_floor:
        verdict = "STAT_REGRESSION"
    else:
        verdict = "NEUTRAL_OR_UNDERPOWERED"

    if hl["shift_pct"] is not None:
        summary = (
            f"HL {hl['shift_pct']:+.2f}% ({hl['achieved_confidence']*100:.1f}% CI "
            f"[{hl['ci_low_pct']:+.2f}%, {hl['ci_high_pct']:+.2f}%], "
            f"MW p={mw['p_value']:.4f} [{mw['method']}], r_rb={mw['rank_biserial']:+.3f}) -> {verdict}"
        )
    else:
        summary = (
            f"HL {hl['shift']:+.4f} ({hl['achieved_confidence']*100:.1f}% CI "
            f"[{hl['ci_low']:+.4f}, {hl['ci_high']:+.4f}], "
            f"MW p={mw['p_value']:.4f} [{mw['method']}]) -> {verdict}"
        )

    return {
        "stat_verdict": verdict,
        "summary_line": summary,
        "higher_is_better": bool(higher_is_better),
        "noise_floor_pct": round(floor, 4) if floor is not None else None,
        "mann_whitney": mw,
        "hodges_lehmann": hl,
    }


def evaluate_delta_iqr_drift(
    history: Sequence[float],
    candidate: float | Sequence[float],
    *,
    higher_is_better: bool = True,
    k_fence: float = 1.5,
    min_rel_floor_pct: float = 0.25,
    min_effect_pct: float = 0.5,
    trend_threshold_iqr: float = 1.5,
) -> dict[str, Any]:
    """Longitudinal delta_iqr Tukey-fence + Theil-Sen drift guard (inspired by bencher MIT).

    Evaluates whether a new candidate measurement (or median of a batch) drifts beyond
    [Q25 - k_fence * IQR_eff, Q75 + k_fence * IQR_eff] relative to historical runs, and
    checks the historical series itself for monotonic boiling-frog drift via Theil-Sen slope.
    """
    hist = _as_finite_float_list(
        history,
        "history",
        min_len=4,
        len_msg="history must be a 1D sequence with at least 4 observations",
        finite_msg="history must contain only finite numbers",
    )
    if _is_scalar_num(candidate):
        cand_f = float(candidate)
        if not math.isfinite(cand_f):
            raise ValueError("candidate must be a finite scalar or non-empty 1D sequence")
        cand_arr = [cand_f]
    else:
        cand_arr = _as_finite_float_list(
            candidate,
            "candidate",
            min_len=1,
            len_msg="candidate must be a finite scalar or non-empty 1D sequence",
            finite_msg="candidate must be a finite scalar or non-empty 1D sequence",
        )

    cand_val = _median(cand_arr)
    q25 = _quantile(hist, 25.0)
    q50 = _quantile(hist, 50.0)
    q75 = _quantile(hist, 75.0)
    iqr = max(0.0, q75 - q25)
    iqr_eff = max(iqr, abs(q50) * (max(0.0, float(min_rel_floor_pct)) / 100.0), 1e-12)

    lower_fence = q25 - float(k_fence) * iqr_eff
    upper_fence = q75 + float(k_fence) * iqr_eff

    signed_delta = (cand_val - q50) if higher_is_better else (q50 - cand_val)
    delta_pct = (signed_delta / abs(q50)) * 100.0 if abs(q50) > 1e-12 else 0.0
    delta_iqr = signed_delta / iqr_eff

    reg_breach = (cand_val < lower_fence) if higher_is_better else (cand_val > upper_fence)
    imp_breach = (cand_val > upper_fence) if higher_is_better else (cand_val < lower_fence)
    if abs(delta_pct) < max(0.0, float(min_effect_pct)):
        status = "STABLE"
    elif reg_breach:
        status = "REGRESSION_DRIFT"
    elif imp_breach:
        status = "IMPROVEMENT_SHIFT"
    else:
        status = "STABLE"

    # Nonparametric Theil-Sen median pairwise slope over history
    n = len(hist)
    slopes = [
        (float(hist[j]) - float(hist[i])) / float(j - i)
        for i in range(n)
        for j in range(i + 1, n)
    ]
    ts_raw = _median(slopes) if slopes else 0.0
    ts_dir = ts_raw if higher_is_better else -ts_raw
    ts_pct_step = (ts_dir / abs(q50)) * 100.0 if abs(q50) > 1e-12 else 0.0
    cum_trend_iqr = (ts_dir * float(n - 1)) / iqr_eff
    long_warn = bool(
        n >= 5
        and cum_trend_iqr <= -abs(float(trend_threshold_iqr))
        and abs(ts_pct_step) * float(n - 1) >= max(1.0, float(min_effect_pct))
    )

    return {
        "n_history": n,
        "higher_is_better": bool(higher_is_better),
        "history_q25": round(q25, 6),
        "history_median": round(q50, 6),
        "history_q75": round(q75, 6),
        "iqr": round(iqr, 6),
        "iqr_eff": round(iqr_eff, 6),
        "lower_fence": round(lower_fence, 6),
        "upper_fence": round(upper_fence, 6),
        "candidate_median": round(cand_val, 6),
        "signed_delta": round(signed_delta, 6),
        "delta_pct": round(delta_pct, 4),
        "delta_iqr": round(delta_iqr, 4),
        "status": status,
        "regression_detected": bool(status == "REGRESSION_DRIFT"),
        "theil_sen_slope_pct_per_step": round(ts_pct_step, 4),
        "cumulative_trend_iqr": round(cum_trend_iqr, 4),
        "longitudinal_drift_warning": long_warn,
    }


def _normalize_pair_order(order: str) -> str:
    tok = str(order).strip().upper().replace(" ", "")
    if tok in ("AB", "OFF->ON", "OFF_ON", "OFF/ON", "OFFON"):
        return "AB"
    if tok in ("BA", "ON->OFF", "ON_OFF", "ON/OFF", "ONOFF"):
        return "BA"
    raise ValueError(f"Unsupported pair order label: {order!r} (expected AB/BA or OFF->ON/ON->OFF)")


def build_balanced_ab_schedule(
    n_pairs: int = 4,
    *,
    start_with: str = "AB",
) -> dict[str, Any]:
    """Generate a symmetric counterbalanced A/B execution schedule (e.g. AB/BA/BA/AB).

    For even n_pairs, tiles the 4-pair palindrome [AB, BA, BA, AB] (or its mirror),
    guaranteeing exact 50/50 first-arm balance and zero linear trend bias for multiples of 4.
    For odd n_pairs (e.g. 3-pair AB/BA/AB), flags first_arm_imbalance_warning=True so callers
    see the residual first-arm exposure before running benchmarks.
    """
    n = int(n_pairs)
    if n < 1:
        raise ValueError("n_pairs must be >= 1")
    first = _normalize_pair_order(start_with)
    second = "BA" if first == "AB" else "AB"

    if n % 2 == 0:
        cycle = (first, second, second, first)
        orders = [cycle[i % 4] for i in range(n)]
    else:
        orders = [first if (i % 2 == 0) else second for i in range(n)]

    arm_pairs = [("OFF", "ON") if o == "AB" else ("ON", "OFF") for o in orders]
    n_ab = sum(1 for o in orders if o == "AB")
    n_ba = n - n_ab
    balanced = bool(n_ab == n_ba)
    max_cnt = max(n_ab, n_ba)
    bal_ratio = float(min(n_ab, n_ba)) / float(max_cnt) if max_cnt > 0 else 1.0

    # Linear trend orthogonality score: sum_k s_k * (k - (n-1)/2) where s_k = +1 (AB) / -1 (BA).
    # Equals 0.0 exactly on symmetric palindromes like AB/BA/BA/AB (n % 4 == 0).
    mid = 0.5 * float(n - 1)
    linear_score = sum((1.0 if o == "AB" else -1.0) * (float(i) - mid) for i, o in enumerate(orders))

    warning_msg: str | None = None
    if not balanced:
        dominant = "OFF" if n_ab > n_ba else "ON"
        warning_msg = (
            f"Odd n_pairs={n} creates first-arm imbalance ({n_ab} AB vs {n_ba} BA; "
            f"{dominant} runs first {max_cnt}/{n} times). Prefer even n_pairs=4 (AB/BA/BA/AB)."
        )

    return {
        "n_pairs": n,
        "orders": orders,
        "arm_pairs": arm_pairs,
        "schedule_str": "/".join(orders),
        "n_ab_first": n_ab,
        "n_ba_first": n_ba,
        "first_arm_balance_ratio": round(bal_ratio, 4),
        "first_arm_balanced": balanced,
        "first_arm_imbalance_warning": not balanced,
        "linear_trend_balance_score": round(linear_score, 4),
        "warning": warning_msg,
    }


def build_min_reload_schedule(
    n_pairs: int = 6,
    *,
    start_with: str = "AB",
) -> dict[str, Any]:
    """Generate a 100% counterbalanced alternating schedule that groups adjacent identical arms.

    Strict alternating pairs AB/BA/AB/BA/AB/BA execute as A|BB|AA|BB|AA|BB|A:
      - N=6 requires 7 model loads instead of 12 (41.7% fewer reloads on TB3/PCIe-x4).
      - Exact 50/50 first-arm balance when n_pairs is even (n_ab == n_ba).
      - Every grouped load carries explicit (pair_idx, side) visit descriptors so callers
        still flush L2, reset KV/GDN state, and warm up cleanly between visits.
    """
    n = int(n_pairs)
    if n < 1:
        raise ValueError("n_pairs must be >= 1")
    first = _normalize_pair_order(start_with)
    second = "BA" if first == "AB" else "AB"
    orders = [first if (i % 2 == 0) else second for i in range(n)]
    arm_pairs = [("OFF", "ON") if o == "AB" else ("ON", "OFF") for o in orders]

    flat_visits: list[dict[str, Any]] = []
    for p_idx, (ord_tok, pair_sides) in enumerate(zip(orders, arm_pairs)):
        for slot_idx, side in enumerate(pair_sides):
            flat_visits.append({
                "pair": p_idx,
                "order": ord_tok,
                "slot": "first" if slot_idx == 0 else "second",
                "side": side,
                "arm_letter": "A" if side == "OFF" else "B",
            })

    grouped_runs: list[dict[str, Any]] = []
    for visit in flat_visits:
        if grouped_runs and grouped_runs[-1]["side"] == visit["side"]:
            grouped_runs[-1]["visits"].append(visit)
            grouped_runs[-1]["arm_letters"] += visit["arm_letter"]
        else:
            grouped_runs.append({
                "load_idx": len(grouped_runs),
                "side": visit["side"],
                "arm_letters": visit["arm_letter"],
                "visits": [visit],
            })

    n_ab = sum(1 for o in orders if o == "AB")
    n_ba = n - n_ab
    balanced = bool(n_ab == n_ba)
    naive_loads = 2 * n
    n_loads = len(grouped_runs)
    loads_saved = naive_loads - n_loads
    reduction_pct = round((float(loads_saved) / float(naive_loads)) * 100.0, 2) if naive_loads > 0 else 0.0
    mid = 0.5 * float(n - 1)
    linear_score = sum((1.0 if o == "AB" else -1.0) * (float(i) - mid) for i, o in enumerate(orders))

    warning_msg: str | None = None
    if not balanced:
        dominant = "OFF" if n_ab > n_ba else "ON"
        max_cnt = max(n_ab, n_ba)
        warning_msg = (
            f"Odd n_pairs={n} creates first-arm imbalance ({n_ab} AB vs {n_ba} BA; "
            f"{dominant} runs first {max_cnt}/{n} times). Prefer even n_pairs=6."
        )

    return {
        "n_pairs": n,
        "min_reload": True,
        "orders": orders,
        "arm_pairs": arm_pairs,
        "schedule_str": "/".join(orders),
        "load_sequence": [g["arm_letters"] for g in grouped_runs],
        "load_sequence_str": "|".join(g["arm_letters"] for g in grouped_runs),
        "grouped_runs": grouped_runs,
        "n_loads": n_loads,
        "naive_loads": naive_loads,
        "loads_saved": loads_saved,
        "reload_reduction_pct": reduction_pct,
        "n_ab_first": n_ab,
        "n_ba_first": n_ba,
        "first_arm_balance_ratio": round(float(min(n_ab, n_ba)) / float(max(1, max(n_ab, n_ba))), 4),
        "first_arm_balanced": balanced,
        "first_arm_imbalance_warning": not balanced,
        "linear_trend_balance_score": round(linear_score, 4),
        "warning": warning_msg,
    }


def check_first_arm_position_bias(
    pair_deltas_pct: Sequence[float],
    pair_orders: Sequence[str],
    *,
    bias_warn_threshold_pct: float = 1.0,
) -> dict[str, Any]:
    """Quantify within-pair first-arm position bias by contrasting AB vs BA pair deltas.

    If running first inside a pair incurs a systematic penalty p% (cold page cache, thermal
    step, or frequency ramp), AB pairs (OFF first) shift by +p% while BA pairs (ON first)
    shift by -p%. Thus (mean_AB - mean_BA) / 2 estimates the within-pair position effect,
    and 0.5 * (mean_AB + mean_BA) gives the order-debiased effect estimate.
    """
    deltas = [float(d) for d in pair_deltas_pct]
    if len(deltas) < 2 or len(pair_orders) != len(deltas):
        raise ValueError("pair_deltas_pct and pair_orders must have equal length >= 2")
    if not all(math.isfinite(d) for d in deltas):
        raise ValueError("pair_deltas_pct must contain only finite numbers")

    norm_orders = [_normalize_pair_order(o) for o in pair_orders]
    ab_vals = [float(d) for d, o in zip(deltas, norm_orders) if o == "AB"]
    ba_vals = [float(d) for d, o in zip(deltas, norm_orders) if o == "BA"]

    n_ab = len(ab_vals)
    n_ba = len(ba_vals)
    raw_mean = sum(deltas) / float(len(deltas))
    first_arm_balanced = bool(n_ab == n_ba)

    if n_ab == 0 or n_ba == 0:
        return {
            "n_pairs": len(deltas),
            "n_ab": n_ab,
            "n_ba": n_ba,
            "first_arm_balanced": False,
            "mean_ab_delta_pct": round(sum(ab_vals) / float(n_ab), 4) if n_ab > 0 else None,
            "mean_ba_delta_pct": round(sum(ba_vals) / float(n_ba), 4) if n_ba > 0 else None,
            "ab_minus_ba_gap_pct": None,
            "within_pair_position_effect_pct": None,
            "raw_mean_delta_pct": round(raw_mean, 4),
            "debiased_mean_delta_pct": None,
            "induced_schedule_bias_pct": None,
            "position_bias_warning": True,
            "schedule_imbalance_contaminated": True,
            "note": "Single-order schedule (all AB or all BA) cannot separate position bias from treatment effect.",
        }

    mean_ab = sum(ab_vals) / float(n_ab)
    mean_ba = sum(ba_vals) / float(n_ba)
    gap = mean_ab - mean_ba
    pos_eff = 0.5 * gap
    debiased = 0.5 * (mean_ab + mean_ba)
    induced_bias = raw_mean - debiased
    bias_warn = bool(abs(pos_eff) >= max(0.0, float(bias_warn_threshold_pct)))
    imbalance_contam = bool(bias_warn and not first_arm_balanced)

    return {
        "n_pairs": len(deltas),
        "n_ab": n_ab,
        "n_ba": n_ba,
        "first_arm_balanced": first_arm_balanced,
        "mean_ab_delta_pct": round(mean_ab, 4),
        "mean_ba_delta_pct": round(mean_ba, 4),
        "ab_minus_ba_gap_pct": round(gap, 4),
        "within_pair_position_effect_pct": round(pos_eff, 4),
        "raw_mean_delta_pct": round(raw_mean, 4),
        "debiased_mean_delta_pct": round(debiased, 4),
        "induced_schedule_bias_pct": round(induced_bias, 4),
        "position_bias_warning": bias_warn,
        "schedule_imbalance_contaminated": imbalance_contam,
        "note": (
            "Significant first-arm position bias detected under imbalanced schedule; re-run with AB/BA/BA/AB."
            if imbalance_contam
            else ("Position effect detected but cancelled by balanced 50/50 schedule." if bias_warn else "Position effect within threshold.")
        ),
    }


def holm_bonferroni_adjust(p_values: Sequence[float], *, alpha: float = 0.05) -> dict[str, Any]:
    """Step-down Holm-Bonferroni family-wise error control across multiple levers or workloads."""
    m = len(p_values)
    if m == 0:
        return {"m": 0, "alpha": float(alpha), "adjusted_p": [], "rejected": []}
    vals = [float(p) for p in p_values]
    for p in vals:
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise ValueError(f"p-value must be finite in [0, 1], got {p}")
    order = sorted(range(m), key=lambda i: vals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        scaled = min(1.0, vals[idx] * float(m - rank))
        running_max = max(running_max, scaled)
        adj[idx] = round(running_max, 6)
    rejected = [bool(p <= float(alpha)) for p in adj]
    return {"m": m, "alpha": float(alpha), "adjusted_p": adj, "rejected": rejected}


def cliffs_delta(
    off_values: Sequence[float],
    on_values: Sequence[float],
    *,
    higher_is_better: bool = True,
) -> dict[str, Any]:
    """Non-parametric Cliff's delta effect size in [-1, 1] with Romano (2006) magnitude bucket."""
    off = [float(x) for x in off_values]
    on = [float(x) for x in on_values]
    if not off or not on:
        raise ValueError("off_values and on_values must be non-empty")
    gt = 0
    lt = 0
    for b in on:
        for a in off:
            if b > a:
                gt += 1
            elif b < a:
                lt += 1
    raw = (gt - lt) / float(len(off) * len(on))
    delta = raw if higher_is_better else -raw
    ad = abs(delta)
    if ad < 0.147:
        mag = "negligible"
    elif ad < 0.33:
        mag = "small"
    elif ad < 0.474:
        mag = "medium"
    else:
        mag = "large"
    return {"delta": round(delta, 4), "magnitude": mag, "n_off": len(off), "n_on": len(on)}


def summarize_op_bw_distribution(
    ops: Sequence[Mapping[str, Any]],
    *,
    stream_gbps: float,
) -> dict[str, Any]:
    """Compute time-weighted op-bandwidth quantiles (p10/p25/p50/p75/p90) and valley duty cycles.

    Replaces misleading single-number aggregate '% of STREAM' summaries. Each op dict provides
    time ('cal_us' or 'us' or 'dur_us') and bytes ('bytes_phys' or 'bytes_rw' or 'bytes_rw_mb').
    """
    bw_roof = float(stream_gbps)
    if not math.isfinite(bw_roof) or bw_roof <= 0.0:
        raise ValueError(f"stream_gbps must be finite and > 0, got {stream_gbps}")

    items: list[tuple[float, float]] = []  # (eff_bw_gbps, time_us)
    tot_us = 0.0
    tot_bytes = 0.0
    for op in ops:
        t_us = op.get("cal_us")
        if t_us is None:
            t_us = op.get("us")
        if t_us is None:
            t_us = op.get("dur_us")
        if t_us is None:
            continue
        t_val = float(t_us)
        if not math.isfinite(t_val) or t_val <= 0.0:
            continue
        if op.get("bytes_phys") is not None:
            b_val = float(op["bytes_phys"])
        elif op.get("bytes_rw") is not None:
            b_val = float(op["bytes_rw"])
        elif op.get("bytes_rw_mb") is not None:
            b_val = float(op["bytes_rw_mb"]) * 1e6
        else:
            b_val = 0.0
        eff_bw = (b_val / (t_val * 1e-6)) / 1e9
        items.append((eff_bw, t_val))
        tot_us += t_val
        tot_bytes += b_val

    if not items or tot_us <= 0.0:
        return {
            "n_ops": 0,
            "stream_gbps": round(bw_roof, 2),
            "total_us": 0.0,
            "aggregate_stream_pct": None,
            "bw_quantiles_gbps": {},
            "valley_time_pct": {"dead_lt10": 0.0, "low_10_50": 0.0, "mid_50_75": 0.0, "high_ge75": 0.0},
        }

    items.sort(key=lambda x: x[0])

    def _wquant(q: float) -> float:
        target = q * tot_us
        acc = 0.0
        for bw, t in items:
            acc += t
            if acc >= target:
                return round(bw, 2)
        return round(items[-1][0], 2)

    dead = sum(t for bw, t in items if bw < 0.10 * bw_roof)
    low = sum(t for bw, t in items if 0.10 * bw_roof <= bw < 0.50 * bw_roof)
    mid = sum(t for bw, t in items if 0.50 * bw_roof <= bw < 0.75 * bw_roof)
    high = sum(t for bw, t in items if bw >= 0.75 * bw_roof)
    agg_bw = (tot_bytes / (tot_us * 1e-6)) / 1e9

    return {
        "n_ops": len(items),
        "stream_gbps": round(bw_roof, 2),
        "total_us": round(tot_us, 2),
        "aggregate_bw_gbps": round(agg_bw, 2),
        "aggregate_stream_pct": round(100.0 * agg_bw / bw_roof, 2),
        "bw_quantiles_gbps": {
            "p10": _wquant(0.10),
            "p25": _wquant(0.25),
            "p50": _wquant(0.50),
            "p75": _wquant(0.75),
            "p90": _wquant(0.90),
        },
        "valley_time_pct": {
            "dead_lt10": round(100.0 * dead / tot_us, 2),
            "low_10_50": round(100.0 * low / tot_us, 2),
            "mid_50_75": round(100.0 * mid / tot_us, 2),
            "high_ge75": round(100.0 * high / tot_us, 2),
        },
    }


def sample_nvml_energy_mj(device_index: int = 0) -> int | None:
    """Read hardware total GPU energy accumulator (mJ) via NVML C-API without CUDA init."""
    from .roofline_probe import probe_nvml_device_telemetry

    tel = probe_nvml_device_telemetry(device_index=device_index)
    val = tel.get("total_energy_mj")
    return int(val) if isinstance(val, int) and val > 0 else None


from .parity_gate import (  # noqa: E402,F401
    compute_op_nmse,
    compute_step0_logits_kl,
    detect_moe_router_nearties,
    evaluate_parity_from_payload,
    evaluate_three_stage_parity,
    parity_gate_to_json,
    render_parity_gate_ascii,
)
