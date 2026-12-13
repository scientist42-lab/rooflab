#!/usr/bin/env python3
"""
rooflab.hw_info_model: Canonical 6-Layer Multi-Silicon Hardware/Chip Information Model (HW-IM v1.0).

Covers CPU, discrete GPU (dGPU), Unified-Memory APU (AMD Strix Halo / Apple Silicon / NVIDIA GB10),
and NPU (AMD XDNA2 / Intel NPU / Apple ANE / Qualcomm Hexagon) with strict provenance tracking
(MEASURED_LIVE, INFERRED_MICROBENCH, VENDOR_SPEC, PRIOR, UNOBSERVABLE), asymmetric APU memory
ceilings, L2 vs MALL/SLC separation, NPU scratchpad cliffs, and observability-gap auditing.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

DEFAULT_HW_IM_PATH = Path(__file__).resolve().parent / "data" / "hw_info_model_v1.json"

VALID_PROVENANCES = {
    "MEASURED_LIVE",
    "INFERRED_MICROBENCH",
    "VENDOR_SPEC",
    "PRIOR",
    "UNOBSERVABLE",
}

VALID_STATUSES = {
    "MEASURED_LIVE",
    "PARTIAL",
    "MODELLED_ONLY",
    "MISSING_PROBE",
    "VENDOR_BLACKBOX",
}


def load_hw_im(path: Optional[str | Path] = None) -> dict[str, Any]:
    """Load and lightly validate the canonical HW-IM v1.0 JSON document."""
    p = Path(path) if path is not None else DEFAULT_HW_IM_PATH
    with open(p, "r", encoding="utf-8") as f:
        doc = json.load(f)
    if doc.get("schema_id") != "rooflab.hw_im.v1.0":
        raise ValueError(f"Unsupported HW-IM schema_id: {doc.get('schema_id')!r}")
    return doc


def list_profiles(path: Optional[str | Path] = None) -> list[dict[str, Any]]:
    """Return summary metadata for all profiles stored in HW-IM v1.0."""
    doc = load_hw_im(path)
    out = []
    for pid, prof in doc.get("profiles", {}).items():
        meta = prof.get("metadata", {})
        out.append({
            "profile_id": pid,
            "display_name": meta.get("display_name", pid),
            "host_os": meta.get("host_os", "unknown"),
            "memory_domain": meta.get("memory_domain", "unknown"),
            "silicon_classes": meta.get("silicon_classes_present", []),
            "engines": [e.get("engine_id") for e in prof.get("engines", [])],
        })
    return out


_PROFILE_ALIASES: dict[str, str] = {
    "orion_rtx3090_e5_1650v4": "rtx3090_i7_8850h_tb3",
}


def get_profile(profile_id: str, path: Optional[str | Path] = None) -> dict[str, Any]:
    """Return a single 6-layer hardware profile by profile_id."""
    doc = load_hw_im(path)
    profiles = doc.get("profiles", {})
    resolved_id = profile_id if profile_id in profiles else _PROFILE_ALIASES.get(profile_id, profile_id)
    if resolved_id not in profiles:
        avail = ", ".join(sorted(profiles.keys()))
        raise KeyError(f"Unknown HW-IM profile {profile_id!r}. Available: {avail}")
    return profiles[resolved_id]


def get_engine_roofs(
    profile_id: str,
    engine_id: str,
    *,
    rw_ratio: str = "100:0",
    path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """
    Resolve exact provenance-tagged memory, cache/scratchpad, and command-path roofs
    for a specific engine inside a HW-IM v1.0 profile.
    """
    prof = get_profile(profile_id, path)
    engine = next((e for e in prof.get("engines", []) if e.get("engine_id") == engine_id), None)
    if engine is None:
        avail = [e.get("engine_id") for e in prof.get("engines", [])]
        raise KeyError(f"Engine {engine_id!r} not in profile {profile_id!r}. Available: {avail}")

    pool_id = engine.get("attached_memory_pool_id")
    pool = next((p for p in prof.get("memory_pools", []) if p.get("pool_id") == pool_id), None)
    if pool is None:
        raise KeyError(f"Memory pool {pool_id!r} referenced by {engine_id!r} not found")

    access = next(
        (r for r in pool.get("engine_access_roofs", []) if r.get("engine_id") == engine_id),
        None,
    )
    if access is None:
        raise KeyError(f"No engine_access_roofs entry for {engine_id!r} in pool {pool_id!r}")

    rw_curve = access.get("rw_mix_curve_gbps", {})
    selected_bw = rw_curve.get(rw_ratio) or access.get("sustained_ro_gbps")

    l1 = engine.get("layer1_onchip_memory", {})
    l2 = l1.get("l2_private_or_engine", {})
    llc = l1.get("l3_or_shared_llc", {})
    sram = l1.get("scratchpad_smem_lds_sram", {})

    return {
        "profile_id": profile_id,
        "engine_id": engine_id,
        "silicon_class": engine.get("silicon_class"),
        "arch_id": engine.get("layer0_topology_isa", {}).get("arch_id"),
        "compute_unit_count": engine.get("layer0_topology_isa", {}).get("compute_unit_count"),
        "memory_pool_id": pool_id,
        "memory_technology": pool.get("technology"),
        "wire_peak_gbps": pool.get("theoretical_wire_peak_gbps"),
        "p2_clamped_wire_peak_gbps": pool.get("p2_clamped_wire_peak_gbps"),
        "rw_ratio_requested": rw_ratio,
        "selected_sustained_bw_gbps": selected_bw,
        "sustained_ro_gbps": access.get("sustained_ro_gbps"),
        "sustained_rw_copy_gbps": access.get("sustained_rw_copy_gbps") or access.get("sustained_copy_gbps"),
        "top_kernel_ro_gbps": access.get("top_kernel_ro_gbps"),
        "l2_size_mib": l2.get("size_mib"),
        "llc_kind": llc.get("kind"),
        "llc_total_mib": llc.get("total_mib"),
        "scratchpad_kind": sram.get("kind"),
        "scratchpad_aggregate_mib": sram.get("aggregate_capacity_mib"),
        "sram_spill_cliff_mib": sram.get("sram_spill_cliff_mib"),
        "command_path": engine.get("layer5_command_path", {}),
    }


def validate_profile(profile_id: str, path: Optional[str | Path] = None) -> dict[str, Any]:
    """
    Validate physical and schema invariants on a HW-IM v1.0 profile:
      1) Every MeasuredScalar has a valid provenance enum.
      2) Unified-memory APU profiles do NOT blindly duplicate iGPU BW onto CPU unless MEASURED_LIVE.
      3) APU profiles with MALL/SLC keep GPU L2 strictly smaller than MALL/SLC.
      4) Unified-memory APU links carry non-zero CPU<->iGPU handoff fence latency.
    """
    prof = get_profile(profile_id, path)
    errors: list[str] = []
    warnings: list[str] = []

    def _walk_scalars(obj: Any, loc: str) -> None:
        if isinstance(obj, dict):
            if "provenance" in obj and "value" in obj:
                prov = obj["provenance"]
                if prov not in VALID_PROVENANCES:
                    errors.append(f"{loc}: invalid provenance {prov!r}")
                elif prov == "PRIOR":
                    warnings.append(f"{loc}: uncalibrated PRIOR value ({obj.get('value')} {obj.get('unit', '')})")
            else:
                for k, v in obj.items():
                    _walk_scalars(v, f"{loc}.{k}")
        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                _walk_scalars(item, f"{loc}[{i}]")

    _walk_scalars(prof, profile_id)

    meta = prof.get("metadata", {})
    is_uma = meta.get("memory_domain") == "unified_memory"
    if is_uma:
        for pool in prof.get("memory_pools", []):
            roofs = {r["engine_id"]: r for r in pool.get("engine_access_roofs", [])}
            if "cpu0" in roofs and "igpu0" in roofs:
                c_ro = roofs["cpu0"].get("sustained_ro_gbps", {})
                g_ro = roofs["igpu0"].get("sustained_ro_gbps", {})
                if c_ro.get("value") == g_ro.get("value") and c_ro.get("provenance") != "MEASURED_LIVE":
                    errors.append(
                        f"{profile_id}: symmetric APU pool roof (cpu0 == igpu0 == {c_ro.get('value')} GB/s) "
                        f"without MEASURED_LIVE provenance"
                    )
        for eng in prof.get("engines", []):
            if eng.get("silicon_class") == "APU_IGPU":
                l1 = eng.get("layer1_onchip_memory", {})
                l2_mb = (l1.get("l2_private_or_engine") or {}).get("size_mib") or 0.0
                llc = l1.get("l3_or_shared_llc") or {}
                llc_mb = llc.get("total_mib") or 0.0
                if llc.get("kind") in ("AMD_MALL", "APPLE_SLC") and l2_mb >= llc_mb:
                    errors.append(
                        f"{profile_id}: APU GPU L2 ({l2_mb} MiB) conflated with {llc.get('kind')} ({llc_mb} MiB)"
                    )
        for lnk in prof.get("layer3_interconnects", {}).get("links", []):
            hf = (lnk.get("handoff_fence_us") or {}).get("value")
            if hf is not None and hf <= 0.0:
                errors.append(f"{profile_id}: zero-cost UMA handoff_fence_us ({hf} us) violates APU physics")

    return {
        "profile_id": profile_id,
        "valid": len(errors) == 0,
        "n_errors": len(errors),
        "n_prior_warnings": len(warnings),
        "errors": errors,
        "prior_warnings": warnings,
    }


def audit_observability_gaps(
    *,
    silicon_class: Optional[str] = None,
    status_filter: Optional[str] = None,
    path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Audit HW-IM v1.0 observability status across all 6 layers and silicon classes."""
    doc = load_hw_im(path)
    counts: dict[str, int] = {s: 0 for s in sorted(VALID_STATUSES)}
    items: list[dict[str, Any]] = []

    for layer_key, layer_obj in doc.get("layer_catalog", {}).items():
        for attr in layer_obj.get("attributes", []):
            applies = attr.get("applies_to", [])
            status = attr.get("orion_status", "MISSING_PROBE")
            if silicon_class and silicon_class not in applies:
                continue
            counts[status] = counts.get(status, 0) + 1
            if status_filter and status != status_filter:
                continue
            items.append({
                "layer": layer_key,
                "name": attr["name"],
                "unit": attr["unit"],
                "applies_to": applies,
                "orion_status": status,
                "how_to_measure_or_infer": attr["how_to_measure_or_infer"],
            })

    total = sum(counts.values())
    return {
        "schema_id": doc["schema_id"],
        "silicon_class_filter": silicon_class or "ALL",
        "status_filter": status_filter or "ALL",
        "total_attributes": total,
        "status_counts": counts,
        "items": items,
    }


def export_to_layer_model_dict(profile_id: str, path: Optional[str | Path] = None) -> dict[str, Any]:
    """
    Adapter mapping a HW-IM v1.0 profile into flat physical ceiling fields consumable
    by rooflab.layer_model, rooflab.dag_solver, and rooflab.step_audit.
    """
    prof = get_profile(profile_id, path)
    meta = prof.get("metadata", {})
    engines = {e["engine_id"]: e for e in prof.get("engines", [])}
    gpu_id = "dgpu0" if "dgpu0" in engines else ("igpu0" if "igpu0" in engines else None)

    out: dict[str, Any] = {
        "schema_id": "rooflab.hw_im.v1.0",
        "profile_id": profile_id,
        "display_name": meta.get("display_name", profile_id),
        "is_uma": meta.get("memory_domain") == "unified_memory",
    }
    if "cpu0" in engines:
        c = get_engine_roofs(profile_id, "cpu0", path=path)
        out["cpu_arch"] = c["arch_id"]
        out["cpu_cores"] = c["compute_unit_count"]
        out["cpu_ro_gbps"] = (c["sustained_ro_gbps"] or {}).get("value")
        out["cpu_ro_provenance"] = (c["sustained_ro_gbps"] or {}).get("provenance")
        out["cpu_llc_mib"] = c["llc_total_mib"]
    if gpu_id:
        g = get_engine_roofs(profile_id, gpu_id, path=path)
        out["gpu_engine_id"] = gpu_id
        out["gpu_arch"] = g["arch_id"]
        out["gpu_cu_count"] = g["compute_unit_count"]
        out["gpu_wire_peak_gbps"] = (g["wire_peak_gbps"] or {}).get("value")
        out["gpu_ro_gbps"] = (g["sustained_ro_gbps"] or {}).get("value")
        out["gpu_ro_provenance"] = (g["sustained_ro_gbps"] or {}).get("provenance")
        out["gpu_rw_copy_gbps"] = (g["sustained_rw_copy_gbps"] or {}).get("value")
        out["gpu_l2_mib"] = g["l2_size_mib"]
        out["gpu_llc_kind"] = g["llc_kind"]
        out["gpu_llc_mib"] = g["llc_total_mib"]
        out["graph_node_tax_us"] = ((g["command_path"] or {}).get("g_graph_us") or {}).get("value")
    if "npu0" in engines:
        n = get_engine_roofs(profile_id, "npu0", path=path)
        out["npu_arch"] = n["arch_id"]
        out["npu_dram_ro_gbps"] = (n["sustained_ro_gbps"] or {}).get("value")
        out["npu_sram_mib"] = n["scratchpad_aggregate_mib"]
        out["npu_sram_cliff_mib"] = (n["sram_spill_cliff_mib"] or {}).get("value")
    return out


def render_markdown_summary(profile_id: Optional[str] = None, path: Optional[str | Path] = None) -> str:
    """Render a concise Markdown report of HW-IM v1.0 profiles and observability coverage."""
    doc = load_hw_im(path)
    lines = [
        "# Rooflab Hardware/Chip Information Model (`HW-IM v1.0`)",
        "",
        f"- Schema: `{doc['schema_id']}` (v{doc['schema_version']}, {doc['created_date']})",
        f"- Canonical JSON: `{Path(path) if path else DEFAULT_HW_IM_PATH}`",
        "",
        "## 1. Registered Silicon Profiles",
        "",
        "| Profile ID | Memory Domain | Engines | Validation |",
        "|---|---|---|---|",
    ]
    for pinfo in list_profiles(path):
        v = validate_profile(pinfo["profile_id"], path)
        v_str = f"PASS ({v['n_prior_warnings']} priors)" if v["valid"] else f"FAIL ({v['n_errors']} errs)"
        lines.append(
            f"| `{pinfo['profile_id']}` | `{pinfo['memory_domain']}` | "
            f"{', '.join(pinfo['engines'])} | {v_str} |"
        )

    lines.extend(["", "## 2. Observability Coverage by Silicon Class", ""])
    lines.append("| Silicon Class | Total | MEASURED_LIVE | PARTIAL | MODELLED_ONLY | MISSING_PROBE | VENDOR_BLACKBOX |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for cls in (None, "CPU", "dGPU", "APU", "NPU"):
        rep = audit_observability_gaps(silicon_class=cls, path=path)
        c = rep["status_counts"]
        label = "ALL (6 layers)" if cls is None else cls
        lines.append(
            f"| {label} | {rep['total_attributes']} | {c.get('MEASURED_LIVE', 0)} | "
            f"{c.get('PARTIAL', 0)} | {c.get('MODELLED_ONLY', 0)} | "
            f"{c.get('MISSING_PROBE', 0)} | {c.get('VENDOR_BLACKBOX', 0)} |"
        )

    if profile_id:
        flat = export_to_layer_model_dict(profile_id, path)
        lines.extend(["", f"## 3. Flat Layer-Model Adapter Export (`{profile_id}`)", "", "```json", json.dumps(flat, indent=2), "```"])

    lines.extend(["", "## 4. Top-8 Rooflab Remediation Roadmap", ""])
    lines.append("| Rank | Upgrade | Expected Accuracy Impact |")
    lines.append("|---:|---|---|")
    for r in doc.get("remediation_roadmap", []):
        lines.append(f"| {r['rank']} | {r['title']} | {r['expected_accuracy_impact']} |")

    return "\n".join(lines) + "\n"
