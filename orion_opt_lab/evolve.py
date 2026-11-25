"""OpenEvolve & AutoKernel inspired MAP-Elites kernel evolution archive with 5-stage anti-cheat gate."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

REQUIRED_ANTI_CHEAT_STAGES = (
    "ptx_gate",      # Stage 1: 0 B spill, reg/smem/occ cap
    "smoke",         # Stage 2: deterministic reference shape
    "edge_sweep",    # Stage 3: odd N, non-power-of-2 tails, B=1..8
    "parity_kld",    # Stage 4: bit-exact or max_abs_diff < 1e-5 / KLD <= 0.001
    "l2_cold_bench", # Stage 5: L2-flushed cold bandwidth + Student-t 95 pct CI STAT_WIN
)


def _reg_bucket(regs: int) -> str:
    if regs <= 32:
        return "r<=32"
    if regs <= 48:
        return "r33..48"
    if regs <= 64:
        return "r49..64"
    return "r>64"


def _occ_bucket(occ_pct: float) -> str:
    if occ_pct >= 75.0:
        return "occ>=75"
    if occ_pct >= 50.0:
        return "occ50..74"
    if occ_pct >= 25.0:
        return "occ25..49"
    return "occ<25"


@dataclass
class EvolutionCandidate:
    cand_id: str
    slice_id: str
    parent_id: str
    timestamp_utc: str
    arch: str
    shape_regime: str
    mutation_summary: str
    regs_per_thread: int
    spill_bytes: int
    occupancy_pct: float
    eff_bw_gbs: float
    speedup_pct: float
    stages_passed: dict[str, bool] = field(default_factory=dict)
    all_stages_passed: bool = False
    cell_key: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        self.all_stages_passed = (
            self.spill_bytes == 0
            and all(bool(self.stages_passed.get(st, False)) for st in REQUIRED_ANTI_CHEAT_STAGES)
        )
        self.cell_key = f"{self.arch}|{_reg_bucket(self.regs_per_thread)}|{_occ_bucket(self.occupancy_pct)}|{self.shape_regime}"


def init_archive(path: str | Path, slice_id: str, arch: str = "sm_61", baseline_bw_gbs: float = 0.0) -> dict[str, Any]:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "type": "archive_header",
        "slice_id": slice_id,
        "arch": arch,
        "baseline_bw_gbs": baseline_bw_gbs,
        "required_stages": list(REQUIRED_ANTI_CHEAT_STAGES),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    p.write_text(json.dumps(meta) + "\n", encoding="utf-8")
    return meta


def load_archive(path: str | Path) -> tuple[dict[str, Any], list[EvolutionCandidate]]:
    p = Path(path)
    header: dict[str, Any] = {}
    cands: list[EvolutionCandidate] = []
    if not p.exists():
        return header, cands
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        obj = json.loads(line)
        if obj.get("type") == "archive_header":
            header = obj
            continue
        obj.pop("type", None)
        cands.append(EvolutionCandidate(**obj))
    return header, cands


def record_candidate(path: str | Path, cand: EvolutionCandidate) -> dict[str, Any]:
    """Append candidate and evaluate whether it enters or replaces a MAP-Elites archive cell."""
    p = Path(path)
    header, existing = load_archive(p)
    elites = build_map_elites(existing)
    prev = elites.get(cand.cell_key)
    promoted = False
    reason = "REJECTED_ANTI_CHEAT"

    if cand.all_stages_passed:
        if prev is None:
            promoted = True
            reason = "NEW_ELITE_CELL"
        elif cand.speedup_pct > prev.speedup_pct or (
            cand.speedup_pct == prev.speedup_pct and cand.eff_bw_gbs > prev.eff_bw_gbs
        ):
            promoted = True
            reason = f"REPLACED_ELITE ({prev.cand_id}: {prev.speedup_pct:+.2f}% -> {cand.speedup_pct:+.2f}%)"
        else:
            reason = f"DOMINATED_IN_CELL ({prev.cand_id}: {prev.speedup_pct:+.2f}% >= {cand.speedup_pct:+.2f}%)"

    rec = {"type": "candidate", **asdict(cand)}
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")

    return {
        "cand_id": cand.cand_id,
        "cell_key": cand.cell_key,
        "all_stages_passed": cand.all_stages_passed,
        "promoted_to_elite": promoted,
        "reason": reason,
        "archive_header": header,
    }


def build_map_elites(cands: list[EvolutionCandidate]) -> dict[str, EvolutionCandidate]:
    """Keep strictly the best verified (5-stage anti-cheat PASS) candidate in each MAP-Elites cell."""
    elites: dict[str, EvolutionCandidate] = {}
    for c in cands:
        if not c.all_stages_passed:
            continue
        cur = elites.get(c.cell_key)
        if cur is None or (c.speedup_pct, c.eff_bw_gbs) > (cur.speedup_pct, cur.eff_bw_gbs):
            elites[c.cell_key] = c
    return elites


def select_diverse_parents(path: str | Path, k: int = 3) -> list[dict[str, Any]]:
    """Select top-k diverse parents across distinct MAP-Elites cells for next mutation cycle."""
    _, cands = load_archive(path)
    elites = list(build_map_elites(cands).values())
    elites.sort(key=lambda c: (-c.speedup_pct, -c.eff_bw_gbs, c.regs_per_thread))
    return [asdict(c) for c in elites[: max(1, k)]]


def archive_summary(path: str | Path) -> dict[str, Any]:
    header, cands = load_archive(path)
    elites = build_map_elites(cands)
    ranked = sorted(elites.values(), key=lambda c: (-c.speedup_pct, -c.eff_bw_gbs))
    return {
        "slice_id": header.get("slice_id", "unknown"),
        "arch": header.get("arch", "sm_61"),
        "total_evaluated": len(cands),
        "verified_passed": sum(1 for c in cands if c.all_stages_passed),
        "rejected_anti_cheat": sum(1 for c in cands if not c.all_stages_passed),
        "elite_cells": len(elites),
        "best_overall": asdict(ranked[0]) if ranked else None,
        "elites": [asdict(c) for c in ranked],
    }
