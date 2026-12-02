"""Statistical Design of Experiments (DoE) Tuner: Morris Screening + Taguchi Orthogonal Arrays.

Inspired by `bigattichouse/llama-optimize`, replacing slow brute-force grid sweeps
over llama.cpp flags (-ub, -t, --moe-cache-mib, --draft-max, --cache-type-k/v, etc.)
with two sample-efficient statistical stages:

  Stage 1 (Morris Elementary Effects Screening):
    Tests `r * (D + 1)` points across `D` parameters to compute:
      - mu_star: mean absolute elementary effect (overall importance)
      - mu: signed mean elementary effect (direction)
      - sigma: standard deviation of elementary effects (non-linear interactions)
    Drops negligible parameters early before spending benchmark budget.

  Stage 2 (Taguchi Orthogonal Arrays: L4, L8, L9, L16):
    Evaluates balanced orthogonal subsets (e.g. 4 parameters x 3 levels in only
    9 runs instead of 3^4 = 81 runs -> 9x fewer benchmarks!) using Taguchi
    Signal-to-Noise (S/N) ratios to predict the optimal configuration.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional dependency
    np = None  # type: ignore[assignment]


def _require_numpy() -> Any:
    if np is None:
        raise ImportError("numpy is required for Morris DoE screening; install numpy")
    return np


@dataclass
class Factor:
    name: str
    levels: list[Any]  # Ordered discrete values, e.g. [256, 512, 1024]


# Exact Taguchi Orthogonal Arrays (0-based level indices)
TAGUCHI_L4: list[list[int]] = [
    [0, 0, 0],
    [0, 1, 1],
    [1, 0, 1],
    [1, 1, 0],
]

TAGUCHI_L8: list[list[int]] = [
    [0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 1, 1, 1],
    [0, 1, 1, 0, 0, 1, 1],
    [0, 1, 1, 1, 1, 0, 0],
    [1, 0, 1, 0, 1, 0, 1],
    [1, 0, 1, 1, 0, 1, 0],
    [1, 1, 0, 0, 1, 1, 0],
    [1, 1, 0, 1, 0, 0, 1],
]

TAGUCHI_L9: list[list[int]] = [
    [0, 0, 0, 0],
    [0, 1, 1, 1],
    [0, 2, 2, 2],
    [1, 0, 1, 2],
    [1, 1, 2, 0],
    [1, 2, 0, 1],
    [2, 0, 2, 1],
    [2, 1, 0, 2],
    [2, 2, 1, 0],
]

TAGUCHI_L16: list[list[int]] = [
    [0, 0, 0, 0, 0],
    [0, 1, 1, 1, 1],
    [0, 2, 2, 2, 2],
    [0, 3, 3, 3, 3],
    [1, 0, 1, 2, 3],
    [1, 1, 0, 3, 2],
    [1, 2, 3, 0, 1],
    [1, 3, 2, 1, 0],
    [2, 0, 2, 3, 1],
    [2, 1, 3, 2, 0],
    [2, 2, 0, 1, 3],
    [2, 3, 1, 0, 2],
    [3, 0, 3, 1, 2],
    [3, 1, 2, 0, 3],
    [3, 2, 1, 3, 0],
    [3, 3, 0, 2, 1],
]


PRESET_FACTOR_SPACES: dict[str, list[Factor]] = {
    "orion-moe-spec": [
        Factor("spec_draft_n_max", [2, 3, 4]),
        Factor("ubatch_size", [256, 512, 1024]),
        Factor("threads", [5, 6, 8]),
        Factor("cpu_share", [0.95, 0.98, 1.0]),
    ],
    "rtx3090-gpu": [
        Factor("ubatch_size", [512, 1024, 2048]),
        Factor("spec_draft_n_max", [3, 5, 8]),
        Factor("kv_type", ["q8_0", "f16"]),
    ],
    "strix-halo-uma": [
        Factor("backend", ["vulkan-radv", "rocm-hip"]),
        Factor("ubatch_size", [512, 1024, 2048]),
        Factor("threads", [8, 12, 16]),
        Factor("mmap_mode", ["no-mmap", "mmap"]),
    ],
}


def generate_morris_design(
    factors: list[Factor],
    *,
    n_trajectories: int = 4,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Generate randomized Morris OAT trajectories over discrete ordered factor levels."""
    if not factors:
        raise ValueError("factors must be non-empty")
    for f in factors:
        if len(f.levels) < 2:
            raise ValueError(f"Factor {f.name!r} must have at least 2 levels")

    rng = _require_numpy().random.default_rng(seed)
    d = len(factors)
    runs: list[dict[str, Any]] = []
    run_idx = 0

    for traj in range(n_trajectories):
        # Pick random starting level index for each factor
        cur = [int(rng.integers(0, len(f.levels))) for f in factors]
        runs.append(
            {
                "run_id": run_idx,
                "trajectory": traj,
                "step_in_trajectory": 0,
                "changed_factor": None,
                "step_delta_norm": 0.0,
                "level_indices": list(cur),
                "params": {f.name: f.levels[idx] for f, idx in zip(factors, cur)},
            }
        )
        run_idx += 1

        # Perturb each factor once in random order
        order = rng.permutation(d).tolist()
        for step_k, fi in enumerate(order, start=1):
            n_lv = len(factors[fi].levels)
            step_size = max(1, n_lv // 2)
            # Move up or down staying within [0, n_lv - 1]
            if cur[fi] + step_size < n_lv and cur[fi] - step_size >= 0:
                direction = int(rng.choice([-1, 1]))
            elif cur[fi] + step_size < n_lv:
                direction = 1
            elif cur[fi] - step_size >= 0:
                direction = -1
            else:
                direction = 1 if cur[fi] == 0 else -1
                step_size = 1

            prev_idx = cur[fi]
            cur[fi] = prev_idx + direction * step_size
            delta_norm = (cur[fi] - prev_idx) / float(n_lv - 1)

            runs.append(
                {
                    "run_id": run_idx,
                    "trajectory": traj,
                    "step_in_trajectory": step_k,
                    "changed_factor": factors[fi].name,
                    "step_delta_norm": round(delta_norm, 6),
                    "level_indices": list(cur),
                    "params": {f.name: f.levels[idx] for f, idx in zip(factors, cur)},
                }
            )
            run_idx += 1

    return runs


def analyze_morris(
    factors: list[Factor],
    design: list[dict[str, Any]],
    responses: list[float],
) -> dict[str, Any]:
    """Compute Morris mu_star, mu, sigma per factor and rank importance."""
    if len(design) != len(responses):
        raise ValueError("design and responses must have identical length")

    effects: dict[str, list[float]] = {f.name: [] for f in factors}
    for i in range(1, len(design)):
        row = design[i]
        prev = design[i - 1]
        if row["trajectory"] != prev["trajectory"] or row["changed_factor"] is None:
            continue
        delta = float(row["step_delta_norm"])
        if abs(delta) <= 1e-12:
            continue
        ee = (float(responses[i]) - float(responses[i - 1])) / delta
        effects[row["changed_factor"]].append(ee)

    np_mod = _require_numpy()
    ranked: list[dict[str, Any]] = []
    max_mu_star = 0.0
    for f in factors:
        ees = np_mod.asarray(effects[f.name], dtype=np_mod.float64)
        if ees.size == 0:
            mu, mu_star, sigma = 0.0, 0.0, 0.0
        else:
            mu = float(np_mod.mean(ees))
            mu_star = float(np_mod.mean(np_mod.abs(ees)))
            sigma = float(np_mod.std(ees, ddof=1)) if ees.size >= 2 else 0.0
        max_mu_star = max(max_mu_star, mu_star)
        ranked.append(
            {
                "factor": f.name,
                "n_effects": int(ees.size),
                "mu_star": round(mu_star, 4),
                "mu": round(mu, 4),
                "sigma": round(sigma, 4),
            }
        )

    for item in ranked:
        rel = (item["mu_star"] / max_mu_star) if max_mu_star > 1e-12 else 0.0
        if rel < 0.15 and item["sigma"] < 0.2 * max_mu_star:
            item["classification"] = "NEGLIGIBLE_DROP"
        elif item["sigma"] > 0.5 * item["mu_star"] and item["sigma"] > 1e-6:
            item["classification"] = "HIGH_INTERACTION"
        else:
            item["classification"] = "HIGH_IMPACT_MAIN"

    ranked.sort(key=lambda x: x["mu_star"], reverse=True)
    return {
        "n_runs": len(design),
        "ranked_factors": ranked,
        "keep_for_taguchi": [r["factor"] for r in ranked if r["classification"] != "NEGLIGIBLE_DROP"],
        "drop_negligible": [r["factor"] for r in ranked if r["classification"] == "NEGLIGIBLE_DROP"],
    }


def select_taguchi_array(factors: list[Factor]) -> tuple[str, list[list[int]]]:
    """Select the smallest exact Taguchi Orthogonal Array covering the given factors."""
    if not factors:
        raise ValueError("factors must be non-empty")
    max_levels = max(len(f.levels) for f in factors)
    n_f = len(factors)
    if max_levels <= 2:
        if n_f <= 3:
            return "L4", TAGUCHI_L4
        if n_f <= 7:
            return "L8", TAGUCHI_L8
    if max_levels <= 3 and n_f <= 4:
        return "L9", TAGUCHI_L9
    if max_levels <= 4 and n_f <= 5:
        return "L16", TAGUCHI_L16
    raise ValueError(
        f"No built-in Taguchi array for {n_f} factors with up to {max_levels} levels "
        "(supported: <=7x2-level L8, <=4x3-level L9, <=5x4-level L16; run Morris screening first!)."
    )


def generate_taguchi_design(factors: list[Factor]) -> dict[str, Any]:
    """Generate a Taguchi orthogonal design table mapping array levels to actual factor values."""
    arr_name, table = select_taguchi_array(factors)
    runs: list[dict[str, Any]] = []
    full_grid = 1
    for f in factors:
        full_grid *= len(f.levels)

    for run_id, row in enumerate(table):
        params: dict[str, Any] = {}
        lvl_indices: list[int] = []
        for col_i, f in enumerate(factors):
            # Dummy-level folding when a factor has fewer levels than the OA columns
            idx = row[col_i] % len(f.levels)
            lvl_indices.append(idx)
            params[f.name] = f.levels[idx]
        runs.append({"run_id": run_id, "level_indices": lvl_indices, "params": params})

    return {
        "array": arr_name,
        "n_runs": len(runs),
        "full_grid_runs": full_grid,
        "speedup_vs_grid": round(full_grid / float(len(runs)), 2),
        "factors": [asdict(f) for f in factors],
        "runs": runs,
    }


def analyze_taguchi(
    design: dict[str, Any],
    responses: list[float],
    *,
    higher_is_better: bool = True,
) -> dict[str, Any]:
    """Compute Taguchi S/N ratios, factor delta ranks, and predicted optimal settings."""
    runs = design["runs"]
    factors = [Factor(**f) for f in design["factors"]]
    if len(runs) != len(responses):
        raise ValueError("runs and responses must have identical length")
    y = [float(v) for v in responses]
    if not y or any((not math.isfinite(v)) or v <= 0.0 for v in y):
        raise ValueError("All responses must be strictly positive")

    grand_mean = sum(y) / float(len(y))
    # Per-run S/N ratio (dB)
    if higher_is_better:
        sn_runs = [-10.0 * math.log10(1.0 / (v * v)) for v in y]
    else:
        sn_runs = [-10.0 * math.log10(v * v) for v in y]

    factor_effects: list[dict[str, Any]] = []
    best_params: dict[str, Any] = {}
    predicted_additive = grand_mean

    for fi, f in enumerate(factors):
        level_means: dict[str, float] = {}
        level_sn: dict[str, float] = {}
        best_lvl = f.levels[0]
        best_val = -float("inf") if higher_is_better else float("inf")
        best_mean_for_add = grand_mean

        for li, lv in enumerate(f.levels):
            idxs = [idx for idx, r in enumerate(runs) if r["level_indices"][fi] == li]
            if not idxs:
                continue
            m_y = sum(y[idx] for idx in idxs) / float(len(idxs))
            m_sn = sum(sn_runs[idx] for idx in idxs) / float(len(idxs))
            level_means[str(lv)] = round(m_y, 4)
            level_sn[str(lv)] = round(m_sn, 3)
            if (higher_is_better and m_y > best_val) or (not higher_is_better and m_y < best_val):
                best_val = m_y
                best_lvl = lv
                best_mean_for_add = m_y

        vals = list(level_means.values())
        delta = (max(vals) - min(vals)) if len(vals) >= 2 else 0.0
        best_params[f.name] = best_lvl
        predicted_additive += best_mean_for_add - grand_mean
        factor_effects.append(
            {
                "factor": f.name,
                "best_level": best_lvl,
                "response_delta": round(delta, 4),
                "level_means": level_means,
                "level_sn_db": level_sn,
            }
        )

    factor_effects.sort(key=lambda x: x["response_delta"], reverse=True)
    best_obs_idx = max(range(len(y)), key=lambda i: y[i]) if higher_is_better else min(range(len(y)), key=lambda i: y[i])

    return {
        "array": design["array"],
        "n_runs": len(runs),
        "higher_is_better": higher_is_better,
        "grand_mean": round(grand_mean, 4),
        "best_observed_run": {"run_id": best_obs_idx, "response": round(float(y[best_obs_idx]), 4), "params": runs[best_obs_idx]["params"]},
        "recommended_optimal_params": best_params,
        "predicted_optimal_response": round(predicted_additive, 4),
        "factor_ranks": factor_effects,
    }
