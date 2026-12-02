"""OpenEvolve, AutoKernel, and AsmEvo (arXiv:2608.20711) kernel evolution archive.

Combines:
  - MAP-Elites diversity archive with 5-stage anti-cheat gate.
  - AsmEvo Eq. 1 Differential Equivalence Gate + strict G0->G1->G2->G3->G4 ordering
    (correctness strictly precedes timing).
  - AsmEvo Eq. 2 Variance-Aware Commit Gate:
      commit_margin(best_speedup, cv, eps=0.002, k=0.85, s_floor=1.0)
        = max((1 + max(eps, k * cv)) * best_speedup, s_floor)
  - Tree-Structured Verified Lineage with edit-hash deduplication, failure-signature
    memory (asm_invalid, abi_invalid, divergent, insufficient_speedup), verified
    two-parent composition, and anti-stall redirect/backtrack supervision.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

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


# ---------------------------------------------------------------------------
# AsmEvo (arXiv:2608.20711): GatedEval, Variance-Aware Commit, Verified
# Lineage Tree, Verified Composition & Anti-Stall Supervisor
# ---------------------------------------------------------------------------

FAILURE_SIGNATURES: tuple[str, ...] = (
    "asm_invalid",
    "abi_invalid",
    "divergent",
    "insufficient_speedup",
)


def commit_margin(
    best_speedup: float,
    cv: float,
    *,
    eps: float = 0.002,
    k: float = 0.85,
    s_floor: float = 1.0,
) -> float:
    """AsmEvo Eq. 2 variance-aware commit threshold rejecting timing noise.

    Returns max((1 + max(eps, k * max(0, cv))) * best_speedup, s_floor).
    """
    b = float(best_speedup)
    c = max(0.0, float(cv))
    e = max(0.0, float(eps))
    kk = max(0.0, float(k))
    sf = float(s_floor)
    if not (math.isfinite(b) and math.isfinite(c) and math.isfinite(e) and math.isfinite(kk) and math.isfinite(sf)):
        raise ValueError("commit_margin inputs must be finite")
    margin_factor = 1.0 + max(e, kk * c)
    return max(margin_factor * b, sf)


def evaluate_commit_gate(
    cand_speedup: float,
    best_speedup: float,
    cv: float,
    *,
    eps: float = 0.002,
    k: float = 0.85,
    s_floor: float = 1.0,
) -> dict[str, Any]:
    """Evaluate AsmEvo Eq. 2 commit gate for a candidate speedup against best_speedup and CV."""
    req = commit_margin(best_speedup, cv, eps=eps, k=k, s_floor=s_floor)
    cand_s = float(cand_speedup)
    if not math.isfinite(cand_s):
        raise ValueError("cand_speedup must be finite")
    accepted = cand_s > req
    return {
        "commit": accepted,
        "cand_speedup": round(cand_s, 6),
        "best_speedup": round(float(best_speedup), 6),
        "cv": round(max(0.0, float(cv)), 6),
        "margin_factor": round(1.0 + max(max(0.0, float(eps)), max(0.0, float(k)) * max(0.0, float(cv))), 6),
        "required_speedup": round(req, 6),
        "headroom": round(cand_s - req, 6),
        "failure_signature": None if accepted else "insufficient_speedup",
    }


def check_differential_equivalence(
    cand_fp: Sequence[float] | None,
    ref_fp: Sequence[float] | None,
    *,
    cos_min: float = 0.9999,
    linf_max: float = 1e-3,
    int_exact: bool = True,
    cand_int: Sequence[int] | None = None,
    ref_int: Sequence[int] | None = None,
    canary_intact: bool = True,
) -> dict[str, Any]:
    """AsmEvo Eq. 1 differential equivalence gate across FP outputs, INT outputs, and ABI canaries."""
    if not canary_intact:
        return {
            "passed": False,
            "failure_signature": "abi_invalid",
            "reason": "memory_canary_corrupted",
            "cosine_similarity": None,
            "linf_error": None,
            "int_exact_ok": False,
            "canary_intact": False,
        }

    if cand_fp is None and ref_fp is None and cand_int is None and ref_int is None:
        return {
            "passed": False,
            "failure_signature": "no_evidence",
            "reason": "empty_comparison_inputs",
            "cosine_similarity": None,
            "linf_error": None,
            "int_exact_ok": False,
            "canary_intact": True,
        }

    cos_sim: float | None = None
    linf_err: float | None = None
    fp_ok = True
    reasons: list[str] = []

    if cand_fp is not None or ref_fp is not None:
        if cand_fp is None or ref_fp is None or len(cand_fp) != len(ref_fp):
            return {
                "passed": False,
                "failure_signature": "divergent",
                "reason": "fp_length_mismatch",
                "cosine_similarity": None,
                "linf_error": None,
                "int_exact_ok": True,
                "canary_intact": True,
            }
        if len(cand_fp) == 0 or len(ref_fp) == 0:
            return {
                "passed": False,
                "failure_signature": "divergent",
                "reason": "empty_fp_arrays",
                "cosine_similarity": None,
                "linf_error": None,
                "int_exact_ok": True,
                "canary_intact": True,
            }
        dot = 0.0
        na = 0.0
        nb = 0.0
        max_abs = 0.0
        for a_raw, b_raw in zip(cand_fp, ref_fp):
            a = float(a_raw)
            b = float(b_raw)
            if not (math.isfinite(a) and math.isfinite(b)):
                return {
                    "passed": False,
                    "failure_signature": "divergent",
                    "reason": "non_finite_fp_output",
                    "cosine_similarity": None,
                    "linf_error": None,
                    "int_exact_ok": True,
                    "canary_intact": True,
                }
            dot += a * b
            na += a * a
            nb += b * b
            diff = abs(a - b)
            if diff > max_abs:
                max_abs = diff

        linf_err = max_abs
        denom = math.sqrt(na) * math.sqrt(nb)
        if denom > 0.0:
            cos_sim = max(-1.0, min(1.0, dot / denom))
        else:
            cos_sim = 1.0 if max_abs == 0.0 else 0.0

        if cos_sim < float(cos_min):
            fp_ok = False
            reasons.append(f"cos={cos_sim:.6f}<{cos_min:.6f}")
        if linf_err > float(linf_max):
            fp_ok = False
            reasons.append(f"linf={linf_err:.3e}>{linf_max:.3e}")

    int_ok = True
    if cand_int is not None or ref_int is not None:
        if cand_int is None or ref_int is None or len(cand_int) != len(ref_int):
            int_ok = False
            reasons.append("int_length_mismatch")
        elif len(cand_int) == 0 or len(ref_int) == 0:
            int_ok = False
            reasons.append("empty_int_arrays")
        elif int_exact:
            mismatches = sum(1 for a, b in zip(cand_int, ref_int) if int(a) != int(b))
            if mismatches > 0:
                int_ok = False
                reasons.append(f"int_mismatches={mismatches}")

    passed = bool(fp_ok and int_ok and canary_intact)
    return {
        "passed": passed,
        "failure_signature": None if passed else "divergent",
        "reason": "ok" if passed else "; ".join(reasons),
        "cosine_similarity": round(cos_sim, 8) if cos_sim is not None else None,
        "linf_error": round(linf_err, 10) if linf_err is not None else None,
        "int_exact_ok": int_ok,
        "canary_intact": True,
    }


def run_gated_eval(
    *,
    build_ok: bool,
    abi_ok: bool,
    resource_ok: bool = True,
    equiv_result: Mapping[str, Any] | None = None,
    timing_speedup: float | None = None,
    best_speedup: float = 1.0,
    timing_cv: float = 0.0,
    eps: float = 0.002,
    k: float = 0.85,
    s_floor: float = 1.0,
    timing_fn: Callable[[], tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Strict AsmEvo G0(build)->G1(abi/resource)->G2(equiv)->G3(timing)->G4(commit) pipeline.

    Guarantees correctness gates G0..G2 strictly precede timing G3: if `timing_fn`
    is supplied, it is never invoked unless G0, G1, and G2 all pass.
    """
    stages: dict[str, bool] = {
        "G0_build": False,
        "G1_abi_resource": False,
        "G2_equiv": False,
        "G3_timing": False,
        "G4_commit": False,
    }

    if not build_ok:
        return {
            "commit_accepted": False,
            "highest_stage_passed": "NONE",
            "failure_signature": "asm_invalid",
            "timing_executed": False,
            "stages": stages,
            "commit_gate": None,
        }
    stages["G0_build"] = True

    if not (abi_ok and resource_ok):
        return {
            "commit_accepted": False,
            "highest_stage_passed": "G0_build",
            "failure_signature": "abi_invalid",
            "timing_executed": False,
            "stages": stages,
            "commit_gate": None,
        }
    stages["G1_abi_resource"] = True

    if equiv_result is None or not bool(equiv_result.get("passed", False)):
        sig = str((equiv_result or {}).get("failure_signature") or "divergent")
        if sig not in FAILURE_SIGNATURES:
            sig = "divergent"
        return {
            "commit_accepted": False,
            "highest_stage_passed": "G1_abi_resource",
            "failure_signature": sig,
            "timing_executed": False,
            "stages": stages,
            "commit_gate": None,
        }
    stages["G2_equiv"] = True

    # G3: Timing only runs AFTER G0, G1, G2 have passed!
    if timing_fn is not None:
        measured_speedup, measured_cv = timing_fn()
    else:
        if timing_speedup is None:
            return {
                "commit_accepted": False,
                "highest_stage_passed": "G2_equiv",
                "failure_signature": "insufficient_speedup",
                "timing_executed": False,
                "stages": stages,
                "commit_gate": None,
            }
        measured_speedup = float(timing_speedup)
        measured_cv = float(timing_cv)

    if not (math.isfinite(measured_speedup) and math.isfinite(measured_cv)) or measured_speedup <= 0.0:
        return {
            "commit_accepted": False,
            "highest_stage_passed": "G2_equiv",
            "failure_signature": "insufficient_speedup",
            "timing_executed": True,
            "stages": stages,
            "commit_gate": None,
        }
    stages["G3_timing"] = True

    # G4: Variance-aware commit gate (AsmEvo Eq. 2)
    gate = evaluate_commit_gate(
        measured_speedup,
        best_speedup,
        measured_cv,
        eps=eps,
        k=k,
        s_floor=s_floor,
    )
    stages["G4_commit"] = bool(gate["commit"])
    return {
        "commit_accepted": bool(gate["commit"]),
        "highest_stage_passed": "G4_commit" if gate["commit"] else "G3_timing",
        "failure_signature": gate["failure_signature"],
        "timing_executed": True,
        "stages": stages,
        "commit_gate": gate,
    }


def compute_edit_hash(patch_text: str, hot_windows: Sequence[str] = ()) -> str:
    """Canonical SHA-256 hash of a normalized patch + hot-window set for edit deduplication."""
    norm_lines = [ln.strip() for ln in str(patch_text or "").splitlines() if ln.strip()]
    wins = sorted({str(w).strip() for w in hot_windows if str(w).strip()})
    payload = json.dumps({"windows": wins, "lines": norm_lines}, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


@dataclass
class LineageNode:
    node_id: str
    parent_ids: tuple[str, ...]
    edit_hash: str
    hot_windows: tuple[str, ...]
    speedup: float
    cv: float = 0.0
    verified: bool = False
    failure_signature: str | None = None
    highest_stage_passed: str = "NONE"
    is_composition: bool = False
    timestamp_utc: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.timestamp_utc:
            self.timestamp_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.parent_ids = tuple(str(p) for p in self.parent_ids)
        self.hot_windows = tuple(str(w) for w in self.hot_windows)


class VerifiedLineageTree:
    """Tree-structured verified kernel lineage with deduplication, failure memory, composition, and anti-stall."""

    def __init__(self, *, root_id: str = "root", baseline_speedup: float = 1.0) -> None:
        self.root_id = str(root_id)
        self.nodes: dict[str, LineageNode] = {}
        self.attempt_order: list[str] = []
        self._seen_edit_hashes: dict[str, str] = {}
        self.failure_counts: dict[str, int] = {sig: 0 for sig in FAILURE_SIGNATURES}
        self.window_failures: dict[str, dict[str, int]] = {}
        root = LineageNode(
            node_id=self.root_id,
            parent_ids=(),
            edit_hash="root_baseline",
            hot_windows=(),
            speedup=float(baseline_speedup),
            cv=0.0,
            verified=True,
            failure_signature=None,
            highest_stage_passed="G4_commit",
            notes="baseline",
        )
        self.nodes[self.root_id] = root

    def is_duplicate_edit(self, edit_hash: str) -> bool:
        return str(edit_hash) in self._seen_edit_hashes

    def best_verified_node(self) -> LineageNode:
        verified = [n for n in self.nodes.values() if n.verified]
        verified.sort(key=lambda n: (-n.speedup, len(n.parent_ids), n.node_id))
        return verified[0]

    def record_attempt(
        self,
        *,
        node_id: str,
        parent_ids: Sequence[str],
        patch_text: str,
        hot_windows: Sequence[str],
        eval_result: Mapping[str, Any],
        is_composition: bool = False,
        notes: str = "",
    ) -> dict[str, Any]:
        """Record a gated evaluation attempt into the lineage tree with edit-hash deduplication."""
        ehash = compute_edit_hash(patch_text, hot_windows)
        if self.is_duplicate_edit(ehash):
            return {
                "recorded": False,
                "duplicate_of": self._seen_edit_hashes[ehash],
                "edit_hash": ehash,
                "committed": False,
                "failure_signature": "duplicate_edit",
            }
        for pid in parent_ids:
            if pid not in self.nodes:
                raise KeyError(f"Unknown parent node_id: {pid!r}")

        committed = bool(eval_result.get("commit_accepted", False))
        sig = eval_result.get("failure_signature")
        cg = eval_result.get("commit_gate") or {}
        spd = float(cg.get("cand_speedup", 0.0) or 0.0)
        cv_val = float(cg.get("cv", 0.0) or 0.0)

        node = LineageNode(
            node_id=str(node_id),
            parent_ids=tuple(parent_ids),
            edit_hash=ehash,
            hot_windows=tuple(hot_windows),
            speedup=spd if committed else 0.0,
            cv=cv_val,
            verified=committed,
            failure_signature=None if committed else (str(sig) if sig else "insufficient_speedup"),
            highest_stage_passed=str(eval_result.get("highest_stage_passed") or "NONE"),
            is_composition=bool(is_composition),
            notes=str(notes),
        )
        self.nodes[node.node_id] = node
        self.attempt_order.append(node.node_id)
        self._seen_edit_hashes[ehash] = node.node_id

        if not committed and node.failure_signature:
            self.failure_counts[node.failure_signature] = self.failure_counts.get(node.failure_signature, 0) + 1
            for w in node.hot_windows:
                wm = self.window_failures.setdefault(w, {s: 0 for s in FAILURE_SIGNATURES})
                wm[node.failure_signature] = wm.get(node.failure_signature, 0) + 1

        return {
            "recorded": True,
            "duplicate_of": None,
            "edit_hash": ehash,
            "committed": committed,
            "node_id": node.node_id,
            "failure_signature": node.failure_signature,
            "best_verified_id": self.best_verified_node().node_id,
            "best_verified_speedup": self.best_verified_node().speedup,
        }

    def compose_verified_nodes(
        self,
        *,
        node_id: str,
        parent_a_id: str,
        parent_b_id: str,
        composed_patch_text: str,
        build_ok: bool,
        abi_ok: bool,
        resource_ok: bool = True,
        equiv_result: Mapping[str, Any] | None = None,
        timing_speedup: float | None = None,
        timing_cv: float = 0.0,
        eps: float = 0.002,
        k: float = 0.85,
        timing_fn: Callable[[], tuple[float, float]] | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        """AsmEvo verified composition: re-run full G0..G4 requiring composed_speedup > max(parent_a, parent_b)."""
        if parent_a_id not in self.nodes or parent_b_id not in self.nodes:
            raise KeyError(f"Unknown composition parents: {parent_a_id!r}, {parent_b_id!r}")
        pa = self.nodes[parent_a_id]
        pb = self.nodes[parent_b_id]
        if not (pa.verified and pb.verified):
            raise ValueError("Verified composition requires both parent_a and parent_b to be verified lineage nodes")

        parent_best = max(pa.speedup, pb.speedup)
        merged_windows = tuple(sorted(set(pa.hot_windows) | set(pb.hot_windows)))
        ev = run_gated_eval(
            build_ok=build_ok,
            abi_ok=abi_ok,
            resource_ok=resource_ok,
            equiv_result=equiv_result,
            timing_speedup=timing_speedup,
            best_speedup=parent_best,
            timing_cv=timing_cv,
            eps=eps,
            k=k,
            s_floor=parent_best,
            timing_fn=timing_fn,
        )
        # Strictly enforce composed_speedup > max(parent_a, parent_b) even if eps=0
        cg = ev.get("commit_gate") or {}
        if ev["commit_accepted"] and float(cg.get("cand_speedup", 0.0)) <= parent_best:
            ev["commit_accepted"] = False
            ev["stages"]["G4_commit"] = False
            ev["failure_signature"] = "insufficient_speedup"

        rec = self.record_attempt(
            node_id=node_id,
            parent_ids=(parent_a_id, parent_b_id),
            patch_text=composed_patch_text,
            hot_windows=merged_windows,
            eval_result=ev,
            is_composition=True,
            notes=notes or f"composed({parent_a_id}+{parent_b_id})",
        )
        rec["parent_max_speedup"] = round(parent_best, 6)
        rec["eval_result"] = ev
        return rec

    def failure_memory_summary(self) -> dict[str, Any]:
        return {
            "total_attempts": len(self.attempt_order),
            "verified_nodes": sum(1 for n in self.nodes.values() if n.verified) - 1,
            "failure_counts": dict(self.failure_counts),
            "window_failures": {w: dict(m) for w, m in sorted(self.window_failures.items())},
        }

    def diagnose_stall_and_advise(
        self,
        *,
        stall_threshold: int = 4,
        candidate_windows: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Anti-stall supervisor detecting stalled frontiers and advising continue, redirect, or backtrack."""
        consecutive_fails = 0
        recent_sigs: list[str] = []
        recent_windows: list[str] = []
        for nid in reversed(self.attempt_order):
            nd = self.nodes[nid]
            if nd.verified:
                break
            consecutive_fails += 1
            if nd.failure_signature:
                recent_sigs.append(nd.failure_signature)
            recent_windows.extend(nd.hot_windows)

        stalled = consecutive_fails >= max(1, int(stall_threshold))
        best = self.best_verified_node()

        if not stalled:
            return {
                "stalled": False,
                "consecutive_failures": consecutive_fails,
                "action": "continue",
                "target_node_id": best.node_id,
                "recommended_window": None,
                "dominant_failure_signature": recent_sigs[0] if recent_sigs else None,
                "reason": "frontier_healthy",
            }

        # Identify dominant failure mode on stalled frontier
        sig_counts: dict[str, int] = {}
        for s in recent_sigs:
            sig_counts[s] = sig_counts.get(s, 0) + 1
        dom_sig = max(sig_counts.items(), key=lambda kv: kv[1])[0] if sig_counts else "insufficient_speedup"

        # Check if an unexplored or lower-failure hot-window exists for redirect
        recent_win_set = set(recent_windows)
        untried = [w for w in candidate_windows if w not in recent_win_set]
        if untried and dom_sig in ("insufficient_speedup", "asm_invalid"):
            pick_w = min(untried, key=lambda w: sum(self.window_failures.get(w, {}).values()))
            return {
                "stalled": True,
                "consecutive_failures": consecutive_fails,
                "action": "redirect",
                "target_node_id": best.node_id,
                "recommended_window": pick_w,
                "dominant_failure_signature": dom_sig,
                "reason": f"{consecutive_fails} consecutive failures ({dom_sig}); redirect to lower-failure hot-window {pick_w}",
            }

        # Otherwise backtrack to an earlier verified ancestor (preferring parent of current best if available)
        verified_nodes = [n for n in self.nodes.values() if n.verified]
        backtrack_target = self.root_id
        if best.parent_ids and best.parent_ids[0] in self.nodes and self.nodes[best.parent_ids[0]].verified:
            backtrack_target = best.parent_ids[0]
        else:
            older = [n for n in verified_nodes if n.node_id != best.node_id]
            if older:
                older.sort(key=lambda n: (-n.speedup, n.node_id))
                backtrack_target = older[0].node_id

        return {
            "stalled": True,
            "consecutive_failures": consecutive_fails,
            "action": "backtrack",
            "target_node_id": backtrack_target,
            "recommended_window": untried[0] if untried else None,
            "dominant_failure_signature": dom_sig,
            "reason": f"{consecutive_fails} consecutive failures ({dom_sig}); backtrack from {best.node_id} to verified ancestor {backtrack_target}",
        }

    def save_jsonl(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps({"type": "lineage_header", "root_id": self.root_id, "attempt_order": self.attempt_order})]
        for nid in sorted(self.nodes.keys()):
            lines.append(json.dumps({"type": "lineage_node", **asdict(self.nodes[nid])}))
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return p

    @classmethod
    def load_jsonl(cls, path: str | Path) -> "VerifiedLineageTree":
        p = Path(path)
        tree = cls()
        tree.nodes.clear()
        tree.attempt_order.clear()
        tree._seen_edit_hashes.clear()
        tree.failure_counts = {sig: 0 for sig in FAILURE_SIGNATURES}
        tree.window_failures = {}
        attempt_order: list[str] = []
        for raw in p.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if not s:
                continue
            obj = json.loads(s)
            tp = obj.pop("type", "")
            if tp == "lineage_header":
                tree.root_id = str(obj.get("root_id", "root"))
                attempt_order = [str(x) for x in (obj.get("attempt_order") or [])]
            elif tp == "lineage_node":
                nd = LineageNode(**obj)
                tree.nodes[nd.node_id] = nd
                if nd.node_id != tree.root_id:
                    tree._seen_edit_hashes[nd.edit_hash] = nd.node_id
                if not nd.verified and nd.failure_signature:
                    tree.failure_counts[nd.failure_signature] = tree.failure_counts.get(nd.failure_signature, 0) + 1
                    for w in nd.hot_windows:
                        wm = tree.window_failures.setdefault(w, {k: 0 for k in FAILURE_SIGNATURES})
                        wm[nd.failure_signature] = wm.get(nd.failure_signature, 0) + 1
        tree.attempt_order = attempt_order
        return tree
