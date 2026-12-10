#!/usr/bin/env python3
"""Cross-run and cross-batch GSTEP diff detector (rooflab.step_diff).

Joins ORION_CUDA_GSTEP_PROF JSON traces on stable weight identity (`w_name`,
layer-normalized weight family, and `(w_type, shape)` fallback) so silent fusion
drop-offs (e.g. FUSED:MUL_MAT->MUL_MAT dropping to 2x unfused MUL_MAT across B=8->16),
call multiplications, bandwidth cliffs, and >=30 us regressions surface automatically.
Pure Python >= 3.10 standard library.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

_LAYER_RE = re.compile(r"^blk\.\d+\.")


def _normalize_op_name(name: str) -> str:
    if not name:
        return "-"
    if name.startswith("node_") and name[5:].isdigit():
        return "node"
    parts = name.rsplit("-", 1)
    if len(parts) == 2 and parts[1].isdigit():
        return parts[0]
    return name


def _fmt_shape(shape: Any) -> str:
    if not isinstance(shape, (list, tuple)) or not shape or int(shape[0]) == 0:
        return "-"
    if len(shape) >= 3 and int(shape[2]) > 1:
        return f"{int(shape[0])}x{int(shape[1])}x{int(shape[2])}"
    return f"{int(shape[0])}x{int(shape[1])}" if len(shape) >= 2 else str(int(shape[0]))


def _canonical_join_key(step: Mapping[str, Any], *, group_layers: bool = True) -> tuple[str, str, str, str]:
    """Build stable join key anchored on w_name (surviving fusion/node-id renames)."""
    wn = str(step.get("w_name") or "").strip()
    wt = str(step.get("w_type") or "-").strip() or "-"
    sh = _fmt_shape(step.get("w_shape", []))
    if wn and wn != "-":
        w_key = _LAYER_RE.sub("blk.*.", wn) if group_layers else wn
        return ("w_name", w_key, wt, sh)
    op_n = _normalize_op_name(str(step.get("op_name") or ""))
    op_t = str(step.get("op_type") or "")
    return ("op", f"{op_t}:{op_n}", wt, sh)


def _aggregate_gstep(raw: Mapping[str, Any], *, group_layers: bool = True) -> dict[tuple[str, str, str, str], dict[str, Any]]:
    buckets: dict[tuple[str, str, str, str], dict[str, Any]] = defaultdict(
        lambda: {
            "calls": 0,
            "cal_us": 0.0,
            "bytes_phys": 0,
            "max_n_fused": 1,
            "min_n_fused": 999,
            "op_types": set(),
        }
    )
    for st in raw.get("steps") or ():
        key = _canonical_join_key(st, group_layers=group_layers)
        b = buckets[key]
        nf = max(1, int(st.get("n_fused") or 1))
        b["calls"] += 1
        b["cal_us"] += float(st.get("cal_us") or 0.0)
        b["bytes_phys"] += int(st.get("bytes_phys") or (int(st.get("bytes_r") or 0) + int(st.get("bytes_w") or 0)))
        b["max_n_fused"] = max(b["max_n_fused"], nf)
        b["min_n_fused"] = min(b["min_n_fused"], nf)
        b["op_types"].add(str(st.get("op_type") or ""))

    out: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for k, b in buckets.items():
        cus = b["cal_us"]
        pb = b["bytes_phys"]
        bw = (pb / (cus * 1e3)) if cus > 0.05 else 0.0
        out[k] = {
            "kind": k[0],
            "identity": k[1],
            "w_type": k[2],
            "w_shape": k[3],
            "calls": b["calls"],
            "cal_us": round(cus, 3),
            "bytes_phys": pb,
            "wire_bw_gbps": round(bw, 2),
            "max_n_fused": b["max_n_fused"],
            "min_n_fused": 1 if b["min_n_fused"] == 999 else b["min_n_fused"],
            "op_types": sorted(b["op_types"]),
        }
    return out


def _load_raw_gstep(src: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(src, Mapping):
        return dict(src)
    p = Path(src)
    return json.loads(p.read_text(encoding="utf-8"))


def diff_step_audits(
    path_a: str | Path | Mapping[str, Any],
    path_b: str | Path | Mapping[str, Any],
    *,
    bw_cliff_pct: float = 15.0,
    reg_us_threshold: float = 30.0,
    min_step_pct: float = 0.5,
    group_layers: bool = True,
    label_a: str = "baseline",
    label_b: str = "candidate",
) -> dict[str, Any]:
    """Compare two GSTEP JSON captures and flag fusion drop-offs, BW cliffs, and regressions."""
    raw_a = _load_raw_gstep(path_a)
    raw_b = _load_raw_gstep(path_b)
    agg_a = _aggregate_gstep(raw_a, group_layers=group_layers)
    agg_b = _aggregate_gstep(raw_b, group_layers=group_layers)

    tot_a = sum(v["cal_us"] for v in agg_a.values())
    tot_b = sum(v["cal_us"] for v in agg_b.values())
    all_keys = sorted(set(agg_a.keys()) | set(agg_b.keys()))

    rows: list[dict[str, Any]] = []
    alerts: list[dict[str, Any]] = []
    has_fusion_dropoff = False
    has_bw_cliff = False
    has_regression = False

    for k in all_keys:
        a = agg_a.get(k)
        b = agg_b.get(k)
        cal_a = a["cal_us"] if a else 0.0
        cal_b = b["cal_us"] if b else 0.0
        delta_us = round(cal_b - cal_a, 3)
        calls_a = a["calls"] if a else 0
        calls_b = b["calls"] if b else 0
        nf_a = a["max_n_fused"] if a else 0
        nf_b = b["max_n_fused"] if b else 0
        bw_a = a["wire_bw_gbps"] if a else 0.0
        bw_b = b["wire_bw_gbps"] if b else 0.0
        bw_delta_pct = round(100.0 * (bw_b - bw_a) / bw_a, 2) if (bw_a > 0.0 and bw_b > 0.0) else 0.0
        step_impact_pct = round(100.0 * delta_us / max(1e-6, tot_a), 2) if tot_a > 0.0 else 0.0

        flags: list[str] = []
        if a and b:
            if nf_a > 1 and nf_b < nf_a:
                flags.append("FUSION_DROPOFF")
                has_fusion_dropoff = True
            if calls_a > 0 and calls_b > calls_a and (calls_b >= 2 * calls_a or (nf_a > nf_b)):
                flags.append("CALL_MULTIPLICATION")
                has_fusion_dropoff = True
            if bw_a > 0.0 and bw_delta_pct <= -abs(float(bw_cliff_pct)) and max(cal_a, cal_b) >= 10.0:
                flags.append("BW_CLIFF")
                has_bw_cliff = True
        if delta_us >= float(reg_us_threshold) and abs(step_impact_pct) >= float(min_step_pct):
            flags.append("STEP_REGRESSION")
            has_regression = True

        row = {
            "kind": k[0],
            "identity": k[1],
            "w_type": k[2],
            "w_shape": k[3],
            "calls_a": calls_a,
            "calls_b": calls_b,
            "max_n_fused_a": nf_a,
            "max_n_fused_b": nf_b,
            "cal_us_a": cal_a,
            "cal_us_b": cal_b,
            "delta_us": delta_us,
            "step_impact_pct": step_impact_pct,
            "wire_bw_gbps_a": bw_a,
            "wire_bw_gbps_b": bw_b,
            "bw_delta_pct": bw_delta_pct,
            "op_types_a": a["op_types"] if a else [],
            "op_types_b": b["op_types"] if b else [],
            "flags": flags,
        }
        rows.append(row)
        if flags:
            alerts.append(row)

    rows.sort(key=lambda r: (-abs(r["delta_us"]), r["identity"]))
    alerts.sort(key=lambda r: (-len(r["flags"]), -r["delta_us"], r["identity"]))
    tot_delta = round(tot_b - tot_a, 3)
    tot_delta_pct = round(100.0 * tot_delta / max(1e-6, tot_a), 2) if tot_a > 0.0 else 0.0

    return {
        "schema": "rooflab_step_diff_v1",
        "label_a": label_a,
        "label_b": label_b,
        "batch_a": int(raw_a.get("batch_B") or 0),
        "batch_b": int(raw_b.get("batch_B") or 0),
        "total_cal_a_us": round(tot_a, 2),
        "total_cal_b_us": round(tot_b, 2),
        "total_delta_us": tot_delta,
        "total_delta_pct": tot_delta_pct,
        "has_fusion_dropoff": has_fusion_dropoff,
        "has_bw_cliff": has_bw_cliff,
        "has_regression": has_regression,
        "passed": not (has_fusion_dropoff or has_bw_cliff or has_regression),
        "alerts": alerts,
        "rows": rows,
    }


def render_step_diff_markdown(diff: Mapping[str, Any], *, max_rows: int = 20) -> str:
    """Render concise Markdown summary with zero em/en-dashes."""
    lines = [
        f"# Step-Audit Diff: {diff['label_a']} (B={diff['batch_a']}) -> {diff['label_b']} (B={diff['batch_b']})",
        "",
        f"- Total Calibrated Time: {diff['total_cal_a_us']:.2f} us -> {diff['total_cal_b_us']:.2f} us ({diff['total_delta_us']:+.2f} us / {diff['total_delta_pct']:+.2f}%)",
        f"- Alerts: fusion_dropoff={diff['has_fusion_dropoff']}, bw_cliff={diff['has_bw_cliff']}, regression={diff['has_regression']}",
        "",
        "| Identity | Type/Shape | Calls (A->B) | Fused (A->B) | us (A->B) | Delta us | BW GB/s (A->B) | Flags |",
        "| --- | --- | --- | --- | ---: | ---: | --- | --- |",
    ]
    for r in (diff.get("alerts") or diff.get("rows") or [])[:max_rows]:
        flags_s = ",".join(r["flags"]) if r["flags"] else "-"
        lines.append(
            f"| `{r['identity']}` | `{r['w_type']} {r['w_shape']}` | {r['calls_a']}->{r['calls_b']} | "
            f"{r['max_n_fused_a']}->{r['max_n_fused_b']} | {r['cal_us_a']:.1f}->{r['cal_us_b']:.1f} | "
            f"{r['delta_us']:+.1f} | {r['wire_bw_gbps_a']:.0f}->{r['wire_bw_gbps_b']:.0f} ({r['bw_delta_pct']:+.1f}%) | {flags_s} |"
        )
    return "\n".join(lines) + "\n"
