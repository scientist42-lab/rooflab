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

from .gate_policy import DEFAULT_GATE_POLICY, p_perm_passes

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


# ---------------------------------------------------------------------------
# Closed-Loop Physics-Grounded Hypothesis-Evolution Ledger & Valley Ranker
# (Autoresearch / OpenEvolve + Three Conservation Laws)
# ---------------------------------------------------------------------------

EVOLUTION_LEDGER_SCHEMA = "rooflab_evolution_ledger_v1"
VALLEY_QUEUE_SCHEMA = "rooflab_valley_target_queue_v1"

EVOLUTION_STAGES: tuple[str, ...] = (
    "microbench",
    "spill",
    "sanitizer",
    "kld",
    "ab_ba",
)

HYPOTHESIS_STATUSES: tuple[str, ...] = (
    "PROPOSED",
    "IN_PROGRESS",
    "KEPT",
    "REVERTED",
    "FALSIFIED",
    "BLOCKED_FALSIFIED",
)


@dataclass(frozen=True)
class EvolutionGatePolicy:
    """Physics, numeric, and statistical gate thresholds for closed-loop hypothesis evolution."""

    target_util: float = 0.92
    residual_warn_pct: float = 1.0
    min_microbench_speedup_pct: float = 0.0
    max_kl_div: float = 1e-4
    max_abs_logprob_diff: float = 1e-2
    min_top1_agreement: float = 0.95
    min_ab_pairs: int = DEFAULT_GATE_POLICY.min_pairs
    max_p_perm: float = DEFAULT_GATE_POLICY.max_p_perm  # 1/32 = 0.03125 exact
    min_ab_speedup_pct: float = 0.0
    require_zero_spills: bool = True
    require_zero_vmswap: bool = True
    require_zero_majflt: bool = True


def _ev_clean(text: Any) -> str:
    s = str(text if text is not None else "").replace("\u2014", "-").replace("\u2013", "-")
    return s.encode("ascii", errors="replace").decode("ascii").strip()


def _ev_sanitize_finite(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _ev_sanitize_finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_ev_sanitize_finite(v) for v in obj]
    return obj


def _ev_opt_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _ev_opt_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def normalize_hypothesis_key(
    model: str,
    regime: str,
    target_site: str,
    mutation_family: str,
) -> str:
    """Build a canonical, case-normalized key identifying an optimization path."""
    from .fleet_audit import normalize_regime

    m = _ev_clean(model).lower()
    r = normalize_regime(regime).lower() if _ev_clean(regime) != "*" else "*"
    t = _ev_clean(target_site).lower()
    f = _ev_clean(mutation_family).lower()
    return f"{m}|{r}|{t}|{f}"


def compute_hypothesis_signature(
    model: str,
    regime: str,
    target_site: str,
    mutation_family: str,
    keywords: Sequence[str] = (),
) -> str:
    """Compute deterministic 24-hex SHA-256 signature for falsification deduplication."""
    key = normalize_hypothesis_key(model, regime, target_site, mutation_family)
    kws = sorted({_ev_clean(k).lower() for k in keywords if _ev_clean(k)})
    payload = json.dumps({"key": key, "keywords": kws}, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _suggest_mutation_family(target_site: str, op_type: str, valley_band: str, tail_cliff: bool) -> str:
    low_site = _ev_clean(target_site).lower()
    low_op = _ev_clean(op_type).lower()
    if "host_sync" in low_site or "d2h" in low_site or "host_sync" in low_op:
        return "host_sync_zero_d2h"
    if "graph_launch" in low_site or "launch" in low_op:
        return "graph_launch_collapse"
    if tail_cliff:
        return "tail_wave_split_k"
    if "flash_attn" in low_op or "fattn" in low_site:
        return "flash_attn_kv_fusion"
    if "norm" in low_op or "norm" in low_site:
        return "norm_quant_side_fusion"
    if "moe" in low_site or "mul_mat_id" in low_op:
        return "moe_soa_fusion"
    if valley_band == "DEAD_VALLEY_LT10":
        return "dead_valley_kernel_fusion"
    return "mid_valley_bw_opt"


@dataclass
class StageTransition:
    stage: str
    passed: bool
    timestamp_utc: str
    metrics: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    notes: str = ""


@dataclass
class HypothesisRecord:
    hyp_id: str
    model: str
    regime: str
    target_site: str
    mutation_family: str
    hypothesis: str
    hypothesis_key: str = ""
    signature_hash: str = ""
    recoverable_us_est: float = 0.0
    wall_us_baseline: float = 0.0
    keywords: tuple[str, ...] = ()
    status: str = "PROPOSED"
    current_stage: str = "proposed"
    stages_passed: dict[str, bool] = field(default_factory=dict)
    transitions: list[dict[str, Any]] = field(default_factory=list)
    falsified_reason: str | None = None
    falsified_evidence: str | None = None
    created_utc: str = ""
    updated_utc: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        from .fleet_audit import normalize_regime

        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.hyp_id = _ev_clean(self.hyp_id)
        self.model = _ev_clean(self.model) or "unknown"
        self.regime = "*" if _ev_clean(self.regime) == "*" else normalize_regime(self.regime)
        self.target_site = _ev_clean(self.target_site) or "unknown"
        self.mutation_family = _ev_clean(self.mutation_family) or "generic"
        self.hypothesis = _ev_clean(self.hypothesis)
        self.keywords = tuple(sorted({_ev_clean(k).lower() for k in self.keywords if _ev_clean(k)}))
        if not self.hypothesis_key:
            self.hypothesis_key = normalize_hypothesis_key(
                self.model, self.regime, self.target_site, self.mutation_family
            )
        if not self.signature_hash:
            self.signature_hash = compute_hypothesis_signature(
                self.model, self.regime, self.target_site, self.mutation_family, self.keywords
            )
        self.recoverable_us_est = round(max(0.0, float(self.recoverable_us_est)), 3)
        self.wall_us_baseline = round(max(0.0, float(self.wall_us_baseline)), 3)
        if not self.created_utc:
            self.created_utc = now
        if not self.updated_utc:
            self.updated_utc = self.created_utc
        self.notes = _ev_clean(self.notes)


def _evaluate_stage_gate(
    stage: str,
    metrics: Mapping[str, Any],
    policy: EvolutionGatePolicy,
) -> tuple[bool, str, dict[str, Any], bool]:
    """Evaluate a single evolution stage gate.

    Returns (passed, reason, normalized_metrics, falsifies_on_fail).
    """
    m = dict(metrics)
    st = stage.lower().strip()
    if st not in EVOLUTION_STAGES:
        raise ValueError(f"Unknown evolution stage {stage!r}; expected one of {EVOLUTION_STAGES}")

    if st == "microbench":
        explicit_pass = m.get("passed")
        spd_pct = _ev_opt_float(m.get("speedup_pct"))
        delta_us = _ev_opt_float(m.get("delta_us"))
        base_us = _ev_opt_float(m.get("baseline_us"))
        cand_us = _ev_opt_float(m.get("candidate_us"))
        if delta_us is None and base_us is not None and cand_us is not None:
            delta_us = cand_us - base_us
        if spd_pct is None and base_us is not None and cand_us is not None and cand_us > 0.0:
            spd_pct = (base_us / cand_us - 1.0) * 100.0
        eff_bw = _ev_opt_float(m.get("eff_bw_gbps") or m.get("eff_bw_gbs"))
        l2_cold = bool(m.get("l2_cold", True))
        norm = _ev_sanitize_finite(
            {
                "baseline_us": round(base_us, 3) if base_us is not None else None,
                "candidate_us": round(cand_us, 3) if cand_us is not None else None,
                "delta_us": round(delta_us, 3) if delta_us is not None else None,
                "speedup_pct": round(spd_pct, 4) if spd_pct is not None else None,
                "eff_bw_gbps": round(eff_bw, 2) if eff_bw is not None else None,
                "l2_cold": l2_cold,
            }
        )
        if explicit_pass is False:
            return False, _ev_clean(m.get("reason") or "microbench_explicit_fail"), norm, True
        if spd_pct is not None:
            ok = spd_pct > policy.min_microbench_speedup_pct
            reason = "ok" if ok else f"microbench_speedup={spd_pct:.3f}%<={policy.min_microbench_speedup_pct:.3f}%"
            return ok, reason, norm, True
        if delta_us is not None:
            ok = delta_us < 0.0
            reason = "ok" if ok else f"microbench_delta_us={delta_us:+.3f}>=0"
            return ok, reason, norm, True
        if explicit_pass is True:
            return True, "ok", norm, True
        return False, "missing_microbench_evidence", norm, False

    if st == "spill":
        spill_bytes = _ev_opt_int(m.get("spill_bytes"))
        if spill_bytes is None:
            ss = _ev_opt_int(m.get("spill_store_bytes"))
            sl = _ev_opt_int(m.get("spill_load_bytes"))
            if ss is not None or sl is not None:
                spill_bytes = (ss or 0) + (sl or 0)
        stack_bytes = _ev_opt_int(m.get("stack_bytes")) or 0
        nonzero_spills = _ev_opt_int(
            m.get("total_nonzero_spills") if m.get("total_nonzero_spills") is not None else m.get("nonzero_spills")
        )
        max_regs = _ev_opt_int(m.get("regs_per_thread") or m.get("max_regs"))
        arches: list[str] = []
        for k, v in m.items():
            if isinstance(v, Mapping) and str(k).startswith("sm_"):
                arches.append(str(k))
                a_nz = _ev_opt_int(v.get("nonzero_spills") or v.get("spilling_entries")) or 0
                nonzero_spills = (nonzero_spills or 0) + a_nz
                a_sb = _ev_opt_int(v.get("spill_bytes"))
                if a_sb is None:
                    a_sb = (_ev_opt_int(v.get("spill_store_bytes")) or 0) + (_ev_opt_int(v.get("spill_load_bytes")) or 0)
                spill_bytes = (spill_bytes or 0) + a_sb
                stack_bytes += _ev_opt_int(v.get("stack_bytes")) or 0
                a_rg = _ev_opt_int(v.get("max_regs") or v.get("regs_per_thread"))
                if a_rg is not None:
                    max_regs = a_rg if max_regs is None else max(max_regs, a_rg)
        if spill_bytes is None:
            spill_bytes = 0 if (nonzero_spills == 0 or m.get("all_zero_spills") is True or m.get("passed") is True) else -1
        if nonzero_spills is None:
            nonzero_spills = 1 if spill_bytes > 0 else 0
        norm = _ev_sanitize_finite(
            {
                "spill_bytes": spill_bytes if spill_bytes >= 0 else None,
                "stack_bytes": stack_bytes,
                "nonzero_spills": nonzero_spills,
                "max_regs": max_regs,
                "arches": sorted(set(arches)),
            }
        )
        if spill_bytes < 0:
            return False, "missing_ptxas_spill_evidence", norm, False
        ok = (
            (not policy.require_zero_spills or (spill_bytes == 0 and nonzero_spills == 0 and stack_bytes == 0))
            and m.get("passed") is not False
            and m.get("all_zero_spills") is not False
        )
        reason = "ok" if ok else f"ptxas_spill_detected(spill={spill_bytes}B,stack={stack_bytes}B,nonzero={nonzero_spills})"
        return ok, reason, norm, True

    if st == "sanitizer":
        mem_e = _ev_opt_int(m.get("memcheck_errors"))
        race_e = _ev_opt_int(m.get("racecheck_errors"))
        sync_e = _ev_opt_int(m.get("synccheck_errors"))
        tot_e = _ev_opt_int(m.get("total_errors"))
        if tot_e is None and any(x is not None for x in (mem_e, race_e, sync_e)):
            tot_e = (mem_e or 0) + (race_e or 0) + (sync_e or 0)
        norm = _ev_sanitize_finite(
            {
                "memcheck_errors": mem_e,
                "racecheck_errors": race_e,
                "synccheck_errors": sync_e,
                "total_errors": tot_e,
            }
        )
        if m.get("passed") is False or (tot_e is not None and tot_e > 0):
            return False, f"sanitizer_errors={tot_e if tot_e is not None else 'failed'}", norm, True
        if m.get("passed") is True or (tot_e is not None and tot_e == 0):
            return True, "ok", norm, True
        return False, "missing_sanitizer_evidence", norm, False

    if st == "kld":
        from .sensor_forensics import compute_logit_parity

        if m.get("ref_logprobs") is not None and m.get("cand_logprobs") is not None:
            lp = compute_logit_parity(
                m["ref_logprobs"],
                m["cand_logprobs"],
                tie_break_kl_max=policy.max_kl_div,
                tie_break_lp_max=policy.max_abs_logprob_diff,
                top1_safe_min=policy.min_top1_agreement,
            )
            ok = bool(lp["passed"])
            reason = "ok" if ok else f"logit_parity_{lp['classification']}(kl={lp['kl_div']},max_lp={lp['max_abs_logprob_diff']},nan={lp['nan_detected']})"
            return ok, reason, lp, True

        max_lp = _ev_opt_float(m.get("max_abs_logprob_diff"))
        kl_div = _ev_opt_float(
            m.get("kl_div") if m.get("kl_div") is not None else (m.get("KL_div") if m.get("KL_div") is not None else m.get("max_kl_div"))
        )
        top1 = _ev_opt_float(
            m.get("top1_agreement") if m.get("top1_agreement") is not None else m.get("top1_match_rate")
        )
        nan_det = bool(m.get("nan_detected", False)) or ((_ev_opt_int(m.get("nan_count")) or 0) > 0)
        cls = _ev_clean(m.get("classification") or "")
        norm = _ev_sanitize_finite(
            {
                "max_abs_logprob_diff": round(max_lp, 8) if max_lp is not None else None,
                "kl_div": round(kl_div, 10) if kl_div is not None else None,
                "top1_agreement": round(top1, 6) if top1 is not None else None,
                "nan_detected": nan_det,
                "classification": cls or None,
            }
        )
        if nan_det or cls == "QUANT_OR_KERNEL_DRIFT" or m.get("passed") is False:
            return False, f"kld_parity_fail(kl={kl_div},max_lp={max_lp},top1={top1},nan={nan_det})", norm, True
        if all(x is None for x in (max_lp, kl_div, top1)) and m.get("passed") is not True:
            return False, "missing_kld_parity_evidence", norm, False
        lp_ok = (max_lp is None) or (max_lp <= policy.max_abs_logprob_diff)
        kl_ok = (kl_div is None) or (kl_div <= policy.max_kl_div)
        t1_ok = (top1 is None) or (top1 >= policy.min_top1_agreement)
        ok = lp_ok and kl_ok and t1_ok
        reason = "ok" if ok else f"kld_tolerance_exceeded(kl={kl_div},max_lp={max_lp},top1={top1})"
        return ok, reason, norm, True

    # Stage 5: ab_ba (Conservation Law 1 + Law 2 + counterbalanced AB/BA stats)
    from .stats_gate import analyze_paired_ab

    base_arr = m.get("baseline_samples") or m.get("off_samples")
    cand_arr = m.get("candidate_samples") or m.get("on_samples")
    if isinstance(base_arr, list) and isinstance(cand_arr, list) and len(base_arr) >= 2 and len(base_arr) == len(cand_arr):
        orders = m.get("pair_orders") if isinstance(m.get("pair_orders"), list) else None
        rep = analyze_paired_ab(
            base_arr,
            cand_arr,
            pair_orders=orders,
            higher_is_better=bool(m.get("higher_is_better", True)),
        )
        n_pairs = int(rep.n_pairs)
        delta_pct = float(rep.mean_delta_pct)
        p_perm = float(rep.perm_p_two_sided)
        ci_lo = float(rep.t_ci95_low_pct)
        ci_hi = float(rep.t_ci95_high_pct)
        pos_bias = bool((rep.position_bias or {}).get("position_bias_warning", False))
        drift_warn = bool(rep.drift_warning)
        confound_warn = bool((rep.telemetry_correlation or {}).get("confound_warning", False)) or bool(m.get("confound_warning", False))
    else:
        n_pairs = _ev_opt_int(m.get("n_pairs")) or 0
        delta_pct = _ev_opt_float(m.get("mean_delta_pct") if m.get("mean_delta_pct") is not None else m.get("delta_pct"))
        p_perm = _ev_opt_float(
            m.get("p_perm")
            if m.get("p_perm") is not None
            else (m.get("perm_p_two_sided") if m.get("perm_p_two_sided") is not None else m.get("p_perm_one_sided"))
        )
        ci_lo = _ev_opt_float(m.get("ci95_low_pct") if m.get("ci95_low_pct") is not None else m.get("t_ci95_low_pct"))
        ci_hi = _ev_opt_float(m.get("ci95_high_pct") if m.get("ci95_high_pct") is not None else m.get("t_ci95_high_pct"))
        pos_bias = bool(m.get("position_bias_warning", False))
        drift_warn = bool(m.get("drift_warning", False))
        confound_warn = bool(m.get("confound_warning", False))

    resid_pct = _ev_opt_float(m.get("unexplained_residual_pct"))
    vmswap_kb = _ev_opt_int(m.get("vmswap_kb") if m.get("vmswap_kb") is not None else m.get("max_vmswap_kb"))
    majflt = _ev_opt_int(m.get("majflt"))
    gpu_j_tok = _ev_opt_float(m.get("gpu_j_per_tok"))
    host_j_tok = _ev_opt_float(m.get("host_j_per_tok"))

    norm = _ev_sanitize_finite(
        {
            "n_pairs": n_pairs,
            "mean_delta_pct": round(delta_pct, 4) if delta_pct is not None else None,
            "p_perm": round(p_perm, 6) if p_perm is not None else None,
            "ci95_low_pct": round(ci_lo, 4) if ci_lo is not None else None,
            "ci95_high_pct": round(ci_hi, 4) if ci_hi is not None else None,
            "position_bias_warning": pos_bias,
            "drift_warning": drift_warn,
            "confound_warning": confound_warn,
            "unexplained_residual_pct": round(resid_pct, 4) if resid_pct is not None else None,
            "vmswap_kb": vmswap_kb,
            "majflt": majflt,
            "gpu_j_per_tok": round(gpu_j_tok, 6) if gpu_j_tok is not None else None,
            "host_j_per_tok": round(host_j_tok, 6) if host_j_tok is not None else None,
        }
    )

    if resid_pct is not None and resid_pct > policy.residual_warn_pct:
        return False, f"conservation_violation(residual={resid_pct:.3f}%>{policy.residual_warn_pct:.3f}%)", norm, False
    if vmswap_kb is not None and vmswap_kb > 0 and policy.require_zero_vmswap:
        return False, f"vmswap_nonzero({vmswap_kb}kB)", norm, False
    if majflt is not None and majflt > 0 and policy.require_zero_majflt:
        return False, f"majflt_nonzero({majflt})", norm, False
    if pos_bias or drift_warn or confound_warn:
        return False, f"ab_confounded(pos_bias={pos_bias},drift={drift_warn},confound={confound_warn})", norm, False
    if n_pairs < policy.min_ab_pairs:
        return False, f"ab_insufficient_pairs(n_pairs={n_pairs}<{policy.min_ab_pairs})", norm, False
    if delta_pct is None or p_perm is None:
        return False, "missing_ab_ba_metrics", norm, False

    if (
        delta_pct > policy.min_ab_speedup_pct
        and p_perm_passes(p_perm, max_p_perm=policy.max_p_perm)
        and (ci_lo is None or ci_lo > 0.0)
    ):
        return True, "STAT_WIN", norm, False
    if delta_pct < 0.0:
        return False, f"ab_regression(delta={delta_pct:+.3f}%,p_perm={p_perm:.4f})", norm, True
    return False, f"ab_neutral_or_non_significant(delta={delta_pct:+.3f}%,p_perm={p_perm:.4f})", norm, True


class HypothesisEvolutionLedger:
    """Persistent closed-loop hypothesis evolution ledger with anti-retest falsification memory."""

    def __init__(
        self,
        *,
        ledger_name: str = "evolution_ledger",
        policy: EvolutionGatePolicy | None = None,
        known_falsifications_path: str | Path | None = None,
    ) -> None:
        self.ledger_name = _ev_clean(ledger_name) or "evolution_ledger"
        self.policy = policy or EvolutionGatePolicy()
        self.known_falsifications_path = Path(known_falsifications_path) if known_falsifications_path else None
        self.created_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.hypotheses: dict[str, HypothesisRecord] = {}
        self.order: list[str] = []
        self.blocked_retests: list[dict[str, Any]] = []

    def check_falsified(
        self,
        *,
        model: str,
        regime: str,
        target_site: str,
        mutation_family: str,
        hypothesis: str = "",
        keywords: Sequence[str] = (),
        flags: Sequence[str] = (),
        kv_dtype: str | None = None,
    ) -> dict[str, Any]:
        """Check whether an optimization path is already falsified locally or in known_falsifications.json."""
        from .falsification_ledger import check_known_falsifications

        key = normalize_hypothesis_key(model, regime, target_site, mutation_family)
        sig = compute_hypothesis_signature(model, regime, target_site, mutation_family, keywords)
        m_low = _ev_clean(model).lower()
        r_low = key.split("|", 3)[1]
        t_low = _ev_clean(target_site).lower()
        f_low = _ev_clean(mutation_family).lower()

        local_matches: list[dict[str, Any]] = []
        for hid in self.order:
            rec = self.hypotheses[hid]
            if rec.status != "FALSIFIED":
                continue
            rm, rr, rt, rf = rec.hypothesis_key.split("|", 3)
            exact = (rec.hypothesis_key == key) or (rec.signature_hash == sig)
            wildcard = (
                (rm in ("*", m_low))
                and (rr in ("*", r_low))
                and (rt in ("*", t_low))
                and (rf in ("*", f_low))
            )
            if exact or wildcard:
                local_matches.append(
                    {
                        "source": "evolution_ledger",
                        "ref_id": rec.hyp_id,
                        "hypothesis_key": rec.hypothesis_key,
                        "reason": rec.falsified_reason or "previously_falsified",
                        "evidence": rec.falsified_evidence or "",
                    }
                )

        search_text = " ".join(
            p for p in (_ev_clean(target_site), _ev_clean(mutation_family), _ev_clean(hypothesis), " ".join(_ev_clean(k) for k in keywords)) if p
        )
        reg_check = check_known_falsifications(
            proposal_text=search_text,
            flags=list(flags),
            kv_dtype=kv_dtype,
            registry_path=self.known_falsifications_path,
        )
        registry_matches: list[dict[str, Any]] = []
        for hit in reg_check.get("matches") or []:
            registry_matches.append(
                {
                    "source": "known_falsifications",
                    "ref_id": hit.get("id"),
                    "title": hit.get("title"),
                    "reason": hit.get("measured_evidence"),
                    "recommended_alternative": hit.get("recommended_alternative"),
                }
            )

        all_matches = local_matches + registry_matches
        return _ev_sanitize_finite(
            {
                "blocked": len(all_matches) > 0,
                "hypothesis_key": key,
                "signature_hash": sig,
                "source": all_matches[0]["source"] if all_matches else None,
                "matches": all_matches,
            }
        )

    def propose(
        self,
        *,
        hyp_id: str,
        model: str,
        regime: str,
        target_site: str,
        mutation_family: str,
        hypothesis: str,
        recoverable_us_est: float = 0.0,
        wall_us_baseline: float = 0.0,
        keywords: Sequence[str] = (),
        flags: Sequence[str] = (),
        kv_dtype: str | None = None,
        allow_retest: bool = False,
        notes: str = "",
    ) -> dict[str, Any]:
        """Register a new optimization hypothesis after enforcing anti-retest falsification checks."""
        clean_id = _ev_clean(hyp_id)
        if not clean_id:
            raise ValueError("hyp_id must be non-empty")
        if clean_id in self.hypotheses:
            raise ValueError(f"Duplicate hyp_id already in ledger: {clean_id!r}")

        chk = self.check_falsified(
            model=model,
            regime=regime,
            target_site=target_site,
            mutation_family=mutation_family,
            hypothesis=hypothesis,
            keywords=keywords,
            flags=flags,
            kv_dtype=kv_dtype,
        )
        if chk["blocked"] and not allow_retest:
            attempt = {
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "hyp_id": clean_id,
                "hypothesis_key": chk["hypothesis_key"],
                "source": chk["source"],
                "matches": chk["matches"],
            }
            self.blocked_retests.append(attempt)
            return _ev_sanitize_finite(
                {
                    "accepted": False,
                    "hyp_id": clean_id,
                    "status": "BLOCKED_FALSIFIED",
                    "falsification_check": chk,
                }
            )

        rec = HypothesisRecord(
            hyp_id=clean_id,
            model=model,
            regime=regime,
            target_site=target_site,
            mutation_family=mutation_family,
            hypothesis=hypothesis,
            recoverable_us_est=recoverable_us_est,
            wall_us_baseline=wall_us_baseline,
            keywords=tuple(keywords),
            status="PROPOSED",
            current_stage="proposed",
            stages_passed={s: False for s in EVOLUTION_STAGES},
            notes=notes,
        )
        self.hypotheses[rec.hyp_id] = rec
        self.order.append(rec.hyp_id)
        return _ev_sanitize_finite(
            {
                "accepted": True,
                "hyp_id": rec.hyp_id,
                "status": rec.status,
                "hypothesis_key": rec.hypothesis_key,
                "signature_hash": rec.signature_hash,
                "falsification_check": chk,
            }
        )

    def advance(
        self,
        hyp_id: str,
        stage: str,
        metrics: Mapping[str, Any],
        *,
        notes: str = "",
        strict_order: bool = True,
        policy: EvolutionGatePolicy | None = None,
    ) -> dict[str, Any]:
        """Advance a hypothesis through microbench -> spill -> sanitizer -> kld -> ab_ba."""
        clean_id = _ev_clean(hyp_id)
        if clean_id not in self.hypotheses:
            raise KeyError(f"Unknown hyp_id: {clean_id!r}")
        rec = self.hypotheses[clean_id]
        if rec.status in ("KEPT", "FALSIFIED", "REVERTED"):
            raise ValueError(f"Hypothesis {clean_id!r} is already terminal ({rec.status})")

        st = stage.lower().strip()
        if st not in EVOLUTION_STAGES:
            raise ValueError(f"Unknown evolution stage {stage!r}; expected one of {EVOLUTION_STAGES}")

        idx = EVOLUTION_STAGES.index(st)
        if strict_order and idx > 0:
            missing_prev = [prev for prev in EVOLUTION_STAGES[:idx] if not rec.stages_passed.get(prev, False)]
            if missing_prev:
                raise ValueError(
                    f"Cannot advance {clean_id!r} to stage {st!r} before prerequisite stage(s) pass: {missing_prev}"
                )

        pol = policy or self.policy
        passed, reason, norm_metrics, falsifies = _evaluate_stage_gate(st, metrics, pol)
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        tr = StageTransition(
            stage=st,
            passed=passed,
            timestamp_utc=now,
            metrics=norm_metrics,
            reason=reason,
            notes=_ev_clean(notes),
        )
        rec.transitions.append(asdict(tr))
        rec.current_stage = st
        rec.updated_utc = now

        rerun_required = False
        if passed:
            rec.stages_passed[st] = True
            if st == "ab_ba":
                rec.status = "KEPT"
            else:
                rec.status = "IN_PROGRESS"
        else:
            rec.stages_passed[st] = False
            if falsifies:
                rec.status = "FALSIFIED"
                rec.falsified_reason = f"{st}: {reason}"
                rec.falsified_evidence = json.dumps(norm_metrics, separators=(",", ":"), ensure_ascii=True)
            else:
                rec.status = "IN_PROGRESS"
                rerun_required = True

        next_stage = None
        if rec.status == "IN_PROGRESS":
            for cand_st in EVOLUTION_STAGES:
                if not rec.stages_passed.get(cand_st, False):
                    next_stage = cand_st
                    break

        return _ev_sanitize_finite(
            {
                "hyp_id": rec.hyp_id,
                "stage": st,
                "stage_passed": passed,
                "reason": reason,
                "status": rec.status,
                "rerun_required": rerun_required,
                "next_stage": next_stage,
                "stages_passed": dict(rec.stages_passed),
                "metrics": norm_metrics,
            }
        )

    def mark_falsified(
        self,
        hyp_id: str,
        *,
        reason: str,
        evidence: str = "",
        model: str | None = None,
        regime: str | None = None,
        target_site: str | None = None,
        mutation_family: str | None = None,
        hypothesis: str | None = None,
        keywords: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Explicitly mark a hypothesis or optimization path as FALSIFIED to prevent re-testing."""
        clean_id = _ev_clean(hyp_id)
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if clean_id in self.hypotheses:
            rec = self.hypotheses[clean_id]
        else:
            if not (model and target_site and mutation_family):
                raise KeyError(
                    f"Unknown hyp_id {clean_id!r}; pass model, target_site, and mutation_family to register a new falsification"
                )
            rec = HypothesisRecord(
                hyp_id=clean_id,
                model=model,
                regime=regime or "Plain B=1",
                target_site=target_site,
                mutation_family=mutation_family,
                hypothesis=hypothesis or reason,
                keywords=tuple(keywords),
                stages_passed={s: False for s in EVOLUTION_STAGES},
            )
            self.hypotheses[clean_id] = rec
            self.order.append(clean_id)

        rec.status = "FALSIFIED"
        rec.falsified_reason = _ev_clean(reason) or "falsified"
        rec.falsified_evidence = _ev_clean(evidence)
        rec.updated_utc = now
        return _ev_sanitize_finite(
            {
                "hyp_id": rec.hyp_id,
                "status": rec.status,
                "hypothesis_key": rec.hypothesis_key,
                "signature_hash": rec.signature_hash,
                "falsified_reason": rec.falsified_reason,
                "falsified_evidence": rec.falsified_evidence,
            }
        )

    def save_jsonl(self, path: str | Path) -> Path:
        """Persist ledger atomically to JSONL (strict finite JSON, cross-OS safe)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = [
            json.dumps(
                _ev_sanitize_finite(
                    {
                        "type": "evolution_ledger_header",
                        "schema": EVOLUTION_LEDGER_SCHEMA,
                        "ledger_name": self.ledger_name,
                        "created_utc": self.created_utc,
                        "policy": asdict(self.policy),
                        "order": self.order,
                    }
                ),
                allow_nan=False,
            )
        ]
        for hid in self.order:
            rec = self.hypotheses[hid]
            lines.append(
                json.dumps(
                    _ev_sanitize_finite({"type": "hypothesis", **asdict(rec)}),
                    allow_nan=False,
                )
            )
        for blk in self.blocked_retests:
            lines.append(
                json.dumps(
                    _ev_sanitize_finite({"type": "blocked_retest", **blk}),
                    allow_nan=False,
                )
            )
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tmp.replace(p)
        return p

    @classmethod
    def load_jsonl(
        cls,
        path: str | Path,
        *,
        known_falsifications_path: str | Path | None = None,
    ) -> "HypothesisEvolutionLedger":
        """Load a persisted HypothesisEvolutionLedger from JSONL (creates empty ledger if file absent)."""
        p = Path(path)
        ledger = cls(known_falsifications_path=known_falsifications_path)
        if not p.exists():
            return ledger
        order_from_header: list[str] = []
        for raw in p.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if not s:
                continue
            obj = json.loads(s)
            tp = obj.pop("type", "")
            if tp == "evolution_ledger_header":
                ledger.ledger_name = str(obj.get("ledger_name") or ledger.ledger_name)
                ledger.created_utc = str(obj.get("created_utc") or ledger.created_utc)
                pol_raw = obj.get("policy")
                if isinstance(pol_raw, Mapping):
                    valid_fields = set(EvolutionGatePolicy.__dataclass_fields__.keys())
                    ledger.policy = EvolutionGatePolicy(**{k: v for k, v in pol_raw.items() if k in valid_fields})
                order_from_header = [str(x) for x in (obj.get("order") or [])]
            elif tp == "hypothesis":
                if isinstance(obj.get("keywords"), list):
                    obj["keywords"] = tuple(obj["keywords"])
                rec = HypothesisRecord(**obj)
                ledger.hypotheses[rec.hyp_id] = rec
                if rec.hyp_id not in ledger.order:
                    ledger.order.append(rec.hyp_id)
            elif tp == "blocked_retest":
                ledger.blocked_retests.append(obj)
        if order_from_header:
            merged_order = [hid for hid in order_from_header if hid in ledger.hypotheses]
            for hid in ledger.order:
                if hid not in merged_order:
                    merged_order.append(hid)
            ledger.order = merged_order
        return ledger

    def summary(self, *, valley_queue: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Build a full JSON-serializable summary of hypothesis evolution progress and falsification memory."""
        recs = [self.hypotheses[hid] for hid in self.order if hid in self.hypotheses]
        counts = {st: 0 for st in ("PROPOSED", "IN_PROGRESS", "KEPT", "REVERTED", "FALSIFIED")}
        for r in recs:
            if r.status in counts:
                counts[r.status] += 1

        kept = [asdict(r) for r in recs if r.status == "KEPT"]
        falsified = [
            {
                "hyp_id": r.hyp_id,
                "model": r.model,
                "regime": r.regime,
                "target_site": r.target_site,
                "mutation_family": r.mutation_family,
                "hypothesis_key": r.hypothesis_key,
                "reason": r.falsified_reason,
                "evidence": r.falsified_evidence,
            }
            for r in recs
            if r.status == "FALSIFIED"
        ]
        active = [
            {
                "hyp_id": r.hyp_id,
                "model": r.model,
                "regime": r.regime,
                "target_site": r.target_site,
                "mutation_family": r.mutation_family,
                "status": r.status,
                "current_stage": r.current_stage,
                "recoverable_us_est": r.recoverable_us_est,
                "stages_passed": dict(r.stages_passed),
            }
            for r in recs
            if r.status in ("PROPOSED", "IN_PROGRESS")
        ]

        return _ev_sanitize_finite(
            {
                "schema": EVOLUTION_LEDGER_SCHEMA,
                "ledger_name": self.ledger_name,
                "created_utc": self.created_utc,
                "policy": asdict(self.policy),
                "required_stage_order": list(EVOLUTION_STAGES),
                "total_hypotheses": len(recs),
                "counts": counts,
                "blocked_retests_prevented": len(self.blocked_retests),
                "kept_hypotheses": kept,
                "active_hypotheses": active,
                "falsified_paths": falsified,
                "blocked_retest_log": list(self.blocked_retests),
                "hypotheses": [asdict(r) for r in recs],
                "valley_queue": dict(valley_queue) if valley_queue is not None else None,
            }
        )


def rank_valley_targets(
    inputs: Sequence[str | Path | Mapping[str, Any]],
    *,
    ledger: HypothesisEvolutionLedger | str | Path | None = None,
    target_util: float = 0.92,
    top_n: int = 20,
    default_regime: str | None = None,
    known_falsifications_path: str | Path | None = None,
) -> dict[str, Any]:
    """Rank #1..#N recoverable microsecond valleys across models/regimes and filter falsified paths."""
    from .fleet_audit import FleetGatePolicy, audit_fleet

    ev_ledger: HypothesisEvolutionLedger
    if isinstance(ledger, HypothesisEvolutionLedger):
        ev_ledger = ledger
    elif ledger is not None:
        ev_ledger = HypothesisEvolutionLedger.load_jsonl(
            ledger, known_falsifications_path=known_falsifications_path
        )
    else:
        ev_ledger = HypothesisEvolutionLedger(known_falsifications_path=known_falsifications_path)

    # Allow passing an already-synthesized audit_fleet report directly
    fleet_entries: list[dict[str, Any]] = []
    raw_for_audit: list[str | Path | Mapping[str, Any]] = []
    for item in inputs:
        if isinstance(item, Mapping) and item.get("schema") == "rooflab_fleet_audit_v1":
            fleet_entries.extend(item.get("entries") or [])
        elif isinstance(item, (str, Path)) and Path(item).is_file():
            try:
                loaded = json.loads(Path(item).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                loaded = None
            if isinstance(loaded, Mapping) and loaded.get("schema") == "rooflab_fleet_audit_v1":
                fleet_entries.extend(loaded.get("entries") or [])
            else:
                raw_for_audit.append(item)
        else:
            raw_for_audit.append(item)

    if raw_for_audit:
        pol = FleetGatePolicy(target_util=target_util)
        fleet_rep = audit_fleet(raw_for_audit, policy=pol, default_regime=default_regime)
        fleet_entries.extend(fleet_rep.get("entries") or [])

    candidates: list[dict[str, Any]] = []
    for e in fleet_entries:
        model = _ev_clean(e.get("model") or "unknown")
        regime = _ev_clean(e.get("regime") or "Plain B=1")
        cv = e.get("conservation_valleys") if isinstance(e.get("conservation_valleys"), Mapping) else {}
        if not cv.get("present"):
            continue
        wall_us = _ev_opt_float(cv.get("wall_us")) or 0.0
        has_cliff = (int(cv.get("tail_wave_cliff_count") or 0) > 0)

        for op in cv.get("top_valley_offenders") or []:
            rec_us = _ev_opt_float(op.get("recoverable_us_at_target")) or 0.0
            if rec_us <= 0.0:
                continue
            site = _ev_clean(op.get("name") or op.get("op_type") or "op")
            op_type = _ev_clean(op.get("op_type") or site)
            band = _ev_clean(op.get("valley_band") or "UNKNOWN")
            op_tw = op.get("tail_wave") if isinstance(op.get("tail_wave"), Mapping) else {}
            op_cliff = bool(op_tw.get("tail_wave_cliff", False))
            fam = _suggest_mutation_family(site, op_type, band, op_cliff)
            pct_wall = (100.0 * rec_us / wall_us) if wall_us > 0.0 else 0.0
            ceil_x = (wall_us / max(1e-6, wall_us - rec_us)) if wall_us > rec_us else None
            score = rec_us * (1.05 if op_cliff else 1.0)
            candidates.append(
                {
                    "model": model,
                    "regime": regime,
                    "target_site": site,
                    "op_type": op_type,
                    "valley_band": band,
                    "suggested_family": fam,
                    "recoverable_us": round(rec_us, 3),
                    "wall_us": round(wall_us, 3) if wall_us > 0 else None,
                    "pct_wall_recoverable": round(pct_wall, 2),
                    "est_speedup_ceiling_x": round(ceil_x, 4) if ceil_x is not None else None,
                    "eff_gbps": _ev_opt_float(op.get("eff_gbps")),
                    "stream_util_pct": _ev_opt_float(op.get("stream_util_pct")),
                    "tail_wave_cliff": op_cliff,
                    "priority_score": round(score, 3),
                    "conservation_violation": bool(cv.get("conservation_violation", False)),
                }
            )

        fb = cv.get("five_bar_decomposition_us")
        if isinstance(fb, Mapping):
            t_host = _ev_opt_float(fb.get("T_host_sync_d2h_us")) or 0.0
            if t_host >= 5.0:
                pct_wall = (100.0 * t_host / wall_us) if wall_us > 0.0 else 0.0
                ceil_x = (wall_us / max(1e-6, wall_us - t_host)) if wall_us > t_host else None
                candidates.append(
                    {
                        "model": model,
                        "regime": regime,
                        "target_site": "T_host_sync_d2h",
                        "op_type": "HOST_SYNC_D2H",
                        "valley_band": "DEAD_VALLEY_LT10",
                        "suggested_family": "host_sync_zero_d2h",
                        "recoverable_us": round(t_host, 3),
                        "wall_us": round(wall_us, 3) if wall_us > 0 else None,
                        "pct_wall_recoverable": round(pct_wall, 2),
                        "est_speedup_ceiling_x": round(ceil_x, 4) if ceil_x is not None else None,
                        "eff_gbps": 0.0,
                        "stream_util_pct": 0.0,
                        "tail_wave_cliff": False,
                        "priority_score": round(t_host, 3),
                        "conservation_violation": bool(cv.get("conservation_violation", False)),
                    }
                )
            t_gr = _ev_opt_float(fb.get("T_graph_launch_tax_us")) or 0.0
            if t_gr >= 25.0:
                pct_wall = (100.0 * t_gr / wall_us) if wall_us > 0.0 else 0.0
                ceil_x = (wall_us / max(1e-6, wall_us - t_gr)) if wall_us > t_gr else None
                candidates.append(
                    {
                        "model": model,
                        "regime": regime,
                        "target_site": "T_graph_launch_tax",
                        "op_type": "GRAPH_LAUNCH_TAX",
                        "valley_band": "DEAD_VALLEY_LT10",
                        "suggested_family": "graph_launch_collapse",
                        "recoverable_us": round(t_gr, 3),
                        "wall_us": round(wall_us, 3) if wall_us > 0 else None,
                        "pct_wall_recoverable": round(pct_wall, 2),
                        "est_speedup_ceiling_x": round(ceil_x, 4) if ceil_x is not None else None,
                        "eff_gbps": 0.0,
                        "stream_util_pct": 0.0,
                        "tail_wave_cliff": has_cliff,
                        "priority_score": round(t_gr, 3),
                        "conservation_violation": bool(cv.get("conservation_violation", False)),
                    }
                )

    candidates.sort(
        key=lambda c: (-c["priority_score"], -c["recoverable_us"], c["model"], c["regime"], c["target_site"])
    )

    next_targets: list[dict[str, Any]] = []
    blocked_targets: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    for cand in candidates:
        hkey = normalize_hypothesis_key(
            cand["model"], cand["regime"], cand["target_site"], cand["suggested_family"]
        )
        if hkey in seen_keys:
            continue
        seen_keys.add(hkey)

        chk = ev_ledger.check_falsified(
            model=cand["model"],
            regime=cand["regime"],
            target_site=cand["target_site"],
            mutation_family=cand["suggested_family"],
            hypothesis=f"{cand['op_type']} {cand['target_site']} {cand['suggested_family']}",
        )
        cand["hypothesis_key"] = hkey
        cand["blocked_falsified"] = bool(chk["blocked"])
        if chk["blocked"]:
            first = chk["matches"][0]
            cand["falsified_source"] = first.get("source")
            cand["falsified_ref_id"] = first.get("ref_id")
            cand["falsified_reason"] = first.get("reason")
            blocked_targets.append(cand)
        else:
            cand["rank"] = len(next_targets) + 1
            next_targets.append(cand)

    limit = max(1, int(top_n))
    mars_block = build_mars_negative_constraints(
        ledger=ev_ledger,
        known_falsifications_path=known_falsifications_path,
        max_items=24,
    )
    return _ev_sanitize_finite(
        {
            "schema": VALLEY_QUEUE_SCHEMA,
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "target_util": round(float(target_util), 4),
            "total_candidates_evaluated": len(seen_keys),
            "actionable_count": len(next_targets),
            "blocked_falsified_count": len(blocked_targets),
            "number_one_target": next_targets[0] if next_targets else None,
            "next_targets": next_targets[:limit],
            "blocked_targets": blocked_targets[:limit],
            "mars_negative_constraints": mars_block,
        }
    )


def build_mars_negative_constraints(
    *,
    arch: str | None = None,
    category: str | None = None,
    ledger: HypothesisEvolutionLedger | str | Path | None = None,
    known_falsifications_path: str | Path | None = None,
    max_items: int = 24,
) -> dict[str, Any]:
    """Build explicit negative-constraint steering block from falsified paths (MARS, arXiv:2612.15488).

    Injecting concrete architecture-matched DO-NOT-PROPOSE constraints into autonomous
    mutation prompts breaks LLM prior bias toward previously disproven kernels and flags.
    """
    from .falsification_ledger import load_falsification_registry

    reg = load_falsification_registry(known_falsifications_path)
    arch_low = _ev_clean(arch).lower()
    cat_low = _ev_clean(category).lower()

    constraints: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for entry in reg.get("entries") or ():
        eid = _ev_clean(entry.get("id"))
        if not eid or eid in seen_ids:
            continue
        entry_arch = _ev_clean(entry.get("arch")).lower()
        if arch_low and entry_arch and entry_arch != arch_low:
            continue
        entry_cat = _ev_clean(entry.get("category")).lower()
        if cat_low and entry_cat != cat_low:
            continue
        seen_ids.add(eid)
        constraints.append(
            {
                "id": eid,
                "source": "known_falsifications",
                "arch": entry_arch or "all",
                "category": entry_cat or "general",
                "title": _ev_clean(entry.get("title")),
                "evidence": _ev_clean(entry.get("measured_evidence")),
                "alternative": _ev_clean(entry.get("recommended_alternative")),
            }
        )

    ev_ledger: HypothesisEvolutionLedger | None = None
    if isinstance(ledger, HypothesisEvolutionLedger):
        ev_ledger = ledger
    elif ledger is not None and Path(ledger).is_file():
        ev_ledger = HypothesisEvolutionLedger.load_jsonl(
            ledger, known_falsifications_path=known_falsifications_path
        )

    if ev_ledger is not None:
        for hid in sorted(ev_ledger.hypotheses):
            rec = ev_ledger.hypotheses[hid]
            if rec.status != "FALSIFIED" or hid in seen_ids:
                continue
            seen_ids.add(hid)
            constraints.append(
                {
                    "id": _ev_clean(hid),
                    "source": "evolution_ledger",
                    "arch": arch_low or "all",
                    "category": _ev_clean(rec.mutation_family) or "general",
                    "title": _ev_clean(f"{rec.model} [{rec.regime}] {rec.target_site}: {rec.hypothesis}"),
                    "evidence": _ev_clean(rec.falsified_evidence or rec.falsified_reason or "previously_falsified"),
                    "alternative": "Skip and select an un-falsified bottleneck from the valley queue.",
                }
            )

    cap = max(1, int(max_items))
    selected = constraints[:cap]
    prompt_lines = [
        "NEGATIVE CONSTRAINTS (MARS - DO NOT PROPOSE, IMPLEMENT, OR RE-TEST):",
    ]
    for c in selected:
        alt = f" Instead: {c['alternative']}" if c["alternative"] else ""
        prompt_lines.append(
            f"- [{c['id']}] DO NOT propose {c['title']} (Disproven: {c['evidence']}).{alt}"
        )

    return _ev_sanitize_finite(
        {
            "schema": "rooflab.mars_negative_constraints.v1",
            "arch_filter": arch_low or None,
            "category_filter": cat_low or None,
            "total_available": len(constraints),
            "count": len(selected),
            "excluded_ids": [c["id"] for c in selected],
            "constraints": selected,
            "prompt_block": "\n".join(prompt_lines),
        }
    )


def evolution_report_to_json(report: Mapping[str, Any]) -> str:
    """Serialize evolution ledger or valley queue report to strict finite JSON (`allow_nan=False`)."""
    return json.dumps(_ev_sanitize_finite(report), indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def render_evolution_markdown(report: Mapping[str, Any]) -> str:
    """Render clean GitHub-Flavored Markdown for either an evolution ledger or valley queue (zero em/en-dashes)."""
    lines: list[str] = []
    schema = report.get("schema")

    if schema == VALLEY_QUEUE_SCHEMA:
        lines.append("# Rooflab Evolution Next-Target Valley Queue")
        lines.append("")
        lines.append(
            f"- **Actionable Targets:** `{report.get('actionable_count', 0)}` "
            f"(blocked falsified paths: `{report.get('blocked_falsified_count', 0)}`, "
            f"target util: `{int(round(float(report.get('target_util', 0.92)) * 100))}%` STREAM)"
        )
        t1 = report.get("number_one_target")
        if isinstance(t1, Mapping):
            lines.append(
                f"- **#1 Ranked Target:** `{_ev_clean(t1.get('model'))}` [{_ev_clean(t1.get('regime'))}] "
                f"`{_ev_clean(t1.get('target_site'))}` (`{t1.get('recoverable_us')} us/tok` recoverable, "
                f"family `{_ev_clean(t1.get('suggested_family'))}`)"
            )
        lines.append("")
        lines.append("## Ranked Next-Target Queue")
        lines.append("")
        lines.append("| Rank | Model | Regime | Target Site | Family | Band | Recov (us) | Wall % | Ceil (x) |")
        lines.append("| ---: | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: |")
        for t in report.get("next_targets") or []:
            cx = f"{t['est_speedup_ceiling_x']:.3f}x" if t.get("est_speedup_ceiling_x") is not None else "-"
            lines.append(
                f"| {t.get('rank')} | `{_ev_clean(t.get('model'))}` | {_ev_clean(t.get('regime'))} | "
                f"`{_ev_clean(t.get('target_site'))}` | `{_ev_clean(t.get('suggested_family'))}` | "
                f"`{_ev_clean(t.get('valley_band'))}` | {t.get('recoverable_us', 0.0):.1f} | "
                f"{t.get('pct_wall_recoverable', 0.0):.1f}% | {cx} |"
            )
        lines.append("")
        blocked = report.get("blocked_targets") or []
        if blocked:
            lines.append("## Blocked Falsified Paths (Skipped Automatically)")
            lines.append("")
            for b in blocked:
                lines.append(
                    f"- `{_ev_clean(b.get('model'))}` [{_ev_clean(b.get('regime'))}] "
                    f"`{_ev_clean(b.get('target_site'))}` (`{_ev_clean(b.get('suggested_family'))}`): "
                    f"blocked by `{_ev_clean(b.get('falsified_source'))}` (`{_ev_clean(b.get('falsified_ref_id'))}`): "
                    f"{_ev_clean(b.get('falsified_reason'))}"
                )
            lines.append("")
        return "\n".join(lines)

    # Full Hypothesis Evolution Ledger report
    counts = report.get("counts") or {}
    lines.append(f"# Rooflab Evolution Ledger: {_ev_clean(report.get('ledger_name') or 'evolution_ledger')}")
    lines.append("")
    lines.append(
        f"- **Hypotheses:** `{report.get('total_hypotheses', 0)}` total | "
        f"`{counts.get('KEPT', 0)}` KEPT | `{counts.get('IN_PROGRESS', 0)}` IN_PROGRESS | "
        f"`{counts.get('PROPOSED', 0)}` PROPOSED | `{counts.get('FALSIFIED', 0)}` FALSIFIED | "
        f"`{report.get('blocked_retests_prevented', 0)}` re-tests blocked"
    )
    lines.append("- **Required Stage Pipeline:** `microbench -> spill -> sanitizer -> kld -> ab_ba -> KEPT`")
    lines.append("")

    hyps = report.get("hypotheses") or []
    if hyps:
        lines.append("## Hypothesis Stage Matrix")
        lines.append("")
        lines.append("| ID | Model | Regime | Target | Family | Status | Micro | Spill | San | KLD | AB/BA |")
        lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
        for h in hyps:
            sp = h.get("stages_passed") or {}
            def _mark(st_key: str) -> str:
                if sp.get(st_key):
                    return "PASS"
                for tr in reversed(h.get("transitions") or []):
                    if tr.get("stage") == st_key:
                        return "FAIL"
                return "-"
            lines.append(
                f"| `{_ev_clean(h.get('hyp_id'))}` | `{_ev_clean(h.get('model'))}` | {_ev_clean(h.get('regime'))} | "
                f"`{_ev_clean(h.get('target_site'))}` | `{_ev_clean(h.get('mutation_family'))}` | "
                f"`{_ev_clean(h.get('status'))}` | {_mark('microbench')} | {_mark('spill')} | "
                f"{_mark('sanitizer')} | {_mark('kld')} | {_mark('ab_ba')} |"
            )
        lines.append("")

    falsified = report.get("falsified_paths") or []
    if falsified:
        lines.append("## Falsified Paths (Do Not Re-Test)")
        lines.append("")
        for f in falsified:
            lines.append(
                f"- `{_ev_clean(f.get('hyp_id'))}` (`{_ev_clean(f.get('hypothesis_key'))}`): "
                f"{_ev_clean(f.get('reason'))}"
            )
        lines.append("")

    vq = report.get("valley_queue")
    if isinstance(vq, Mapping):
        lines.append(render_evolution_markdown(vq))

    return "\n".join(lines)


def render_evolution_ascii(report: Mapping[str, Any], *, max_width: int = 78) -> str:
    """Render <= 78-col pure-ASCII box summary of evolution ledger or valley queue."""
    from .sensor_forensics import _box_lines

    if report.get("schema") == VALLEY_QUEUE_SCHEMA:
        rows: list[str] = [
            f"Targets   : actionable={report.get('actionable_count', 0)} | blocked_falsified={report.get('blocked_falsified_count', 0)}",
            "---",
            f"{'#':<3} {'Model':<20} {'Regime':<11} {'Target':<20} {'Recov':>9}",
        ]
        for t in (report.get("next_targets") or [])[:10]:
            rows.append(
                f"{str(t.get('rank', '-')):<3} {_ev_clean(t.get('model', ''))[:20]:<20} "
                f"{_ev_clean(t.get('regime', ''))[:11]:<11} {_ev_clean(t.get('target_site', ''))[:20]:<20} "
                f"{float(t.get('recoverable_us', 0.0)):>7.1f}us"
            )
        return _box_lines("ROOFLAB EVOLUTION NEXT-TARGET VALLEY QUEUE", rows, max_width=max_width)

    counts = report.get("counts") or {}
    rows = [
        f"Ledger    : {_ev_clean(report.get('ledger_name') or 'evolution_ledger')}",
        f"Counts    : total={report.get('total_hypotheses', 0)} KEPT={counts.get('KEPT', 0)} "
        f"ACTIVE={counts.get('IN_PROGRESS', 0) + counts.get('PROPOSED', 0)} FALS={counts.get('FALSIFIED', 0)}",
        f"AntiRetest: blocked_retests_prevented={report.get('blocked_retests_prevented', 0)}",
        "---",
        f"{'ID':<12} {'Model':<18} {'Target':<18} {'Status':<11} {'Stage':<10}",
    ]
    for h in (report.get("hypotheses") or [])[:12]:
        rows.append(
            f"{_ev_clean(h.get('hyp_id', ''))[:12]:<12} {_ev_clean(h.get('model', ''))[:18]:<18} "
            f"{_ev_clean(h.get('target_site', ''))[:18]:<18} {_ev_clean(h.get('status', ''))[:11]:<11} "
            f"{_ev_clean(h.get('current_stage', ''))[:10]:<10}"
        )
    vq = report.get("valley_queue")
    if isinstance(vq, Mapping) and isinstance(vq.get("number_one_target"), Mapping):
        t1 = vq["number_one_target"]
        rows.append("---")
        rows.append(
            f"#1 Next   : {_ev_clean(t1.get('model'))} [{_ev_clean(t1.get('regime'))}] "
            f"{_ev_clean(t1.get('target_site'))} ({t1.get('recoverable_us')} us)"
        )
    return _box_lines("ROOFLAB CLOSED-LOOP HYPOTHESIS EVOLUTION LEDGER", rows, max_width=max_width)

