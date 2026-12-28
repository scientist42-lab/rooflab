"""Standardized, forward-extensible measurement bundle schema (rooflab_bundle_v1).

Pure Python >= 3.10 standard library (zero numpy, zero third-party deps, zero sudo).

Three-layer design:
  1. Stable versioned envelope + privacy-scrubbed hardware/OS/runtime provenance.
  2. Extensible `records` map: each record carries normalized `metrics[]`
     ({name, value, unit, kind}) and `controls[]` ({name, passed}), plus either an
     embedded lossless `raw` payload or a SHA-256-bound `raw_ref` path.
  3. Forward compatibility and cross-repo interop: unknown future record kinds,
     self-describing custom metrics/controls, optional `extensions` blocks, and
     `atlas_bundle_v1` bundles from `strix-halo-silicon-atlas` are all supported
     without bumping `schema_version`.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import math
import platform
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .submit import sanitize_probe_receipt

__all__ = [
    "ATLAS_SCHEMA_VERSION",
    "BUNDLE_SCHEMA_VERSION",
    "VALID_METRIC_KINDS",
    "VALID_RECORD_STATUSES",
    "build_measurement_bundle",
    "build_record_entry",
    "canonical_raw_sha256",
    "collect_host_bundle",
    "compare_measurement_bundles",
    "extract_record_summary",
    "find_bundle_privacy_leaks",
    "flatten_bundle_rows",
    "import_atlas_bundle",
    "render_bundle_csv",
    "render_bundle_jsonl",
    "sanitize_bundle_value",
    "validate_measurement_bundle",
]

BUNDLE_SCHEMA_VERSION = "rooflab_bundle_v1"
ATLAS_SCHEMA_VERSION = "atlas_bundle_v1"
VALID_METRIC_KINDS = ("invariant", "board_dependent", "diagnostic")
VALID_RECORD_STATUSES = ("ok", "skipped", "error")
SAFE_SLUG_RE = re.compile(r"^[A-Za-z0-9._-]+$")

# Privacy patterns built without embedding literal local path or token samples.
_HOME_SEG = "/" + "home" + "/"
_USERS_SEG = "/" + "Users" + "/"
_POSIX_HOME_RE = re.compile(re.escape(_HOME_SEG) + r"[A-Za-z0-9_.-]+(?:/[^\s\"'`,;)]*)?")
_MAC_USER_RE = re.compile(re.escape(_USERS_SEG) + r"[A-Za-z0-9_.-]+(?:/[^\s\"'`,;)]*)?")
_WIN_USER_RE = re.compile(r"[A-Za-z]:\\(?:" + "Users" + r")\\[A-Za-z0-9_.-]+(?:\\[^\s\\\"'`,;)]*)?")
_GPU_UUID_RE = re.compile(r"GPU-[0-9a-fA-F-]{8,}", re.IGNORECASE)
_UUID_STD_RE = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
_PRIVATE_IP_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    r"|192\.168\.\d{1,3}\.\d{1,3}"
    r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
)
_TAILSCALE_IP_RE = re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")
_SENSITIVE_KEYS = frozenset(
    {
        "uuid",
        "gpu_uuid",
        "serial",
        "serial_number",
        "hostname",
        "host_name",
        "machine_id",
        "username",
        "user",
        "ip_address",
        "mac_address",
    }
)

UNIT_INVARIANT_TOL_ABS: dict[str, float] = {
    "pct": 3.0,
    "x": 0.15,
    "ns": 8.0,
    "count": 0.0,
    "B": 0.0,
    "MiB": 0.0,
}


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _make_metric(
    name: str,
    value: float,
    unit: str,
    kind: str,
    *,
    tol_abs: float | None = None,
) -> dict[str, Any]:
    if not _is_finite_number(value):
        raise ValueError(f"Metric {name!r} has non-finite value: {value!r}")
    if kind not in VALID_METRIC_KINDS:
        raise ValueError(f"Metric {name!r} has invalid kind: {kind!r}")
    rec: dict[str, Any] = {
        "name": name,
        "value": round(float(value), 6) if isinstance(value, float) else int(value),
        "unit": unit,
        "kind": kind,
    }
    if tol_abs is not None:
        rec["tol_abs"] = float(tol_abs)
    return rec


def _make_control(name: str, passed: bool, detail: str | None = None) -> dict[str, Any]:
    rec: dict[str, Any] = {"name": name, "passed": bool(passed)}
    if detail:
        rec["detail"] = detail
    return rec


def slugify(text: str, fallback: str = "host") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", str(text).strip().lower()).strip("-._")
    return cleaned[:56] if cleaned else fallback


def canonical_raw_sha256(raw: Any) -> str:
    encoded = json.dumps(raw, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sanitize_text(text: str) -> str:
    out = text.replace("\u2014", "-").replace("\u2013", "-")
    out = _GPU_UUID_RE.sub("<redacted-gpu-uuid>", out)
    out = _UUID_STD_RE.sub("<redacted-uuid>", out)
    out = _PRIVATE_IP_RE.sub("<private-ip>", out)
    out = _TAILSCALE_IP_RE.sub("<private-ip>", out)

    def _scrub_tail(match: re.Match[str]) -> str:
        raw_path = match.group(0).replace("\\", "/").rstrip("/")
        parts = [p for p in raw_path.split("/") if p]
        if len(parts) <= 2:
            return "<home>"
        return f"<home>/{parts[-1]}"

    out = _POSIX_HOME_RE.sub(_scrub_tail, out)
    out = _MAC_USER_RE.sub(_scrub_tail, out)
    out = _WIN_USER_RE.sub(_scrub_tail, out)
    return out


def sanitize_bundle_value(obj: Any) -> Any:
    """Recursively strip PII, local home paths, UUIDs, private IPs, and em/en dashes."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, str):
        return _sanitize_text(obj)
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for key, val in obj.items():
            ks = str(key)
            if ks.lower() in _SENSITIVE_KEYS:
                continue
            out[_sanitize_text(ks)] = sanitize_bundle_value(val)
        return out
    if isinstance(obj, (list, tuple)):
        return [sanitize_bundle_value(item) for item in obj]
    return _sanitize_text(str(obj))


def find_bundle_privacy_leaks(obj: Any, path: str = "$") -> list[str]:
    """Scan a bundle recursively for home paths, UUIDs, private IPs, or forbidden dashes."""
    leaks: list[str] = []
    if isinstance(obj, str):
        if _POSIX_HOME_RE.search(obj) or _MAC_USER_RE.search(obj) or _WIN_USER_RE.search(obj):
            leaks.append(f"{path}: contains local user path")
        if _GPU_UUID_RE.search(obj) or _UUID_STD_RE.search(obj):
            leaks.append(f"{path}: contains raw UUID")
        if _PRIVATE_IP_RE.search(obj) or _TAILSCALE_IP_RE.search(obj):
            leaks.append(f"{path}: contains private IP address")
        if "\u2014" in obj or "\u2013" in obj:
            leaks.append(f"{path}: contains em-dash or en-dash")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            leaks.extend(find_bundle_privacy_leaks(item, f"{path}[{idx}]"))
    elif isinstance(obj, Mapping):
        for key, val in obj.items():
            leaks.extend(find_bundle_privacy_leaks(str(key), f"{path}.<key:{key}>"))
            leaks.extend(find_bundle_privacy_leaks(val, f"{path}.{key}"))
    return leaks


# ---------------------------------------------------------------------------
# Record kind inference & normalized metric/control extractors
# ---------------------------------------------------------------------------

def infer_record_kind(raw: Mapping[str, Any], hint: str | None = None) -> str:
    if hint and hint != "auto":
        return hint
    if raw.get("schema_version") == ATLAS_SCHEMA_VERSION:
        return "atlas_bundle"
    if str(raw.get("atlas_type") or "").startswith("cuda_layer_probe_v3_"):
        return "layer_probe"
    if "checks" in raw and "summary" in raw and isinstance(raw.get("checks"), list):
        return "doctor"
    if "detected_host" in raw or "gpu_device" in raw or "host_meta" in raw:
        return "probe"
    if "models" in raw and isinstance(raw.get("models"), list) and "hardware" in raw:
        return "fit"
    if "paired_ab_ba_n6_plain_and_concurrent" in raw and "slices_evaluated" in raw:
        return "benchmark_suite"
    if "mean_delta_pct" in raw and "perm_p_two_sided" in raw:
        return "stats_ab"
    if "concurrency_results" in raw or ("results" in raw and "endpoint_url" in raw):
        return "bench_api"
    if "unexplained_residual_pct" in raw and "t_wall_us" in raw:
        return "step_audit"
    return "custom"


def _extract_self_describing(raw: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metrics: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    raw_metrics = raw.get("rooflab_metrics", raw.get("atlas_metrics", raw.get("metrics")))
    if isinstance(raw_metrics, list):
        for item in raw_metrics:
            if not isinstance(item, Mapping):
                continue
            name = item.get("name")
            val = item.get("value")
            unit = item.get("unit", "unitless")
            kind = item.get("kind", "board_dependent")
            if isinstance(name, str) and name and _is_finite_number(val) and kind in VALID_METRIC_KINDS:
                tol = item.get("tol_abs")
                metrics.append(
                    _make_metric(
                        name,
                        val,
                        str(unit),
                        str(kind),
                        tol_abs=float(tol) if _is_finite_number(tol) else None,
                    )
                )
    raw_controls = raw.get("rooflab_controls", raw.get("atlas_controls", raw.get("controls")))
    if isinstance(raw_controls, list):
        for item in raw_controls:
            if not isinstance(item, Mapping):
                continue
            name = item.get("name")
            passed = item.get("passed")
            if isinstance(name, str) and name and isinstance(passed, bool):
                detail = item.get("detail")
                controls.append(_make_control(name, passed, str(detail) if detail else None))
    return metrics, controls


def _extract_doctor(raw: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metrics: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    checks = [c for c in (raw.get("checks") or []) if isinstance(c, Mapping)]
    counts = {"PASS": 0, "WARN": 0, "FAIL": 0, "UNKNOWN": 0}
    for chk in checks:
        st = str(chk.get("status") or "UNKNOWN").upper()
        counts[st] = counts.get(st, 0) + 1
    metrics.append(_make_metric("doctor.checks_total", len(checks), "count", "diagnostic"))
    metrics.append(_make_metric("doctor.pass_count", counts["PASS"], "count", "diagnostic"))
    metrics.append(_make_metric("doctor.warn_count", counts["WARN"], "count", "diagnostic"))
    metrics.append(_make_metric("doctor.fail_count", counts["FAIL"], "count", "diagnostic"))
    controls.append(_make_control("doctor_zero_fail", counts["FAIL"] == 0))
    for chk in checks:
        cid = str(chk.get("id") or chk.get("check_id") or "").lower()
        if "swap" in cid:
            st = str(chk.get("status") or "").upper()
            if st in ("PASS", "WARN", "FAIL"):
                controls.append(_make_control("doctor_swap_clean", st == "PASS"))
    return metrics, controls


def _extract_probe(raw: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metrics: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    host = raw.get("detected_host") if isinstance(raw.get("detected_host"), Mapping) else {}
    gpu = raw.get("gpu_device") if isinstance(raw.get("gpu_device"), Mapping) else {}
    gpus = [g for g in (host.get("gpus") or []) if isinstance(g, Mapping)]
    if not gpu and gpus:
        gpu = max(gpus, key=lambda g: (0 if g.get("is_uma") else 1, _to_float(g.get("vram_total_mib")) or 0.0))

    ram_mib = _to_float(host.get("ram_total_mib") or (raw.get("host_meta") or {}).get("ram_total_mib"))
    if ram_mib is not None and ram_mib > 0:
        metrics.append(_make_metric("host.ram_total_mib", round(ram_mib, 2), "MiB", "board_dependent"))
    cores = host.get("physical_cores") or (raw.get("host_meta") or {}).get("physical_cores")
    if _is_finite_number(cores) and int(cores) > 0:
        metrics.append(_make_metric("host.physical_cores", int(cores), "count", "board_dependent"))

    vram_mib = _to_float(gpu.get("vram_total_mib") or gpu.get("total_vram_mib"))
    if vram_mib is not None and vram_mib > 0:
        metrics.append(_make_metric("gpu.vram_total_mib", round(vram_mib, 2), "MiB", "board_dependent"))
    gtt_mib = _to_float(gpu.get("gtt_total_mib"))
    if gtt_mib is not None and gtt_mib > 0:
        metrics.append(_make_metric("gpu.gtt_total_mib", round(gtt_mib, 2), "MiB", "board_dependent"))

    # Silicon profile v2/v4 measured bandwidths if present.
    bw_gpu = _to_float(
        (raw.get("gpu_mem_bw") or {}).get("read_gbps")
        or (raw.get("gpu_mem_bw") or {}).get("stream_gbps")
        or (raw.get("gpu_bandwidth") or {}).get("peak_gbps")
        or (raw.get("memory_roofs") or {}).get("gpu_bw_gbps")
    )
    if bw_gpu is not None and bw_gpu > 0:
        metrics.append(_make_metric("silicon.gpu_bw_gbps", bw_gpu, "GB/s", "board_dependent"))
    bw_cpu = _to_float(
        (raw.get("cpu_mem_bw") or {}).get("read_gbps")
        or (raw.get("cpu_mem_bw") or {}).get("stream_gbps")
        or (raw.get("memory_roofs") or {}).get("cpu_bw_gbps")
    )
    if bw_cpu is not None and bw_cpu > 0:
        metrics.append(_make_metric("silicon.cpu_bw_gbps", bw_cpu, "GB/s", "board_dependent"))
    pcie_d2h = _to_float(
        (raw.get("pcie_bw") or {}).get("d2h_gbps")
        or (raw.get("pcie_transfer") or {}).get("d2h_gbps")
        or (raw.get("memory_roofs") or {}).get("pcie_d2h_gbps")
    )
    if pcie_d2h is not None and pcie_d2h > 0:
        metrics.append(_make_metric("silicon.pcie_d2h_gbps", pcie_d2h, "GB/s", "board_dependent"))

    # Fallback: resolve SiliconModel directly from silicon_v2/v4 profiles.
    if bw_gpu is None and ("derived" in raw or "gpu_device" in raw):
        from .dag_solver import SiliconModel

        try:
            sm = SiliconModel.from_silicon_json(dict(raw))
        except (ValueError, KeyError, TypeError):
            sm = None
        if sm is not None:
            if sm.bw_gpu_gbps > 0:
                metrics.append(_make_metric("silicon.gpu_bw_gbps", round(float(sm.bw_gpu_gbps), 3), "GB/s", "board_dependent"))
            if sm.bw_cpu_gbps > 0:
                metrics.append(_make_metric("silicon.cpu_bw_gbps", round(float(sm.bw_cpu_gbps), 3), "GB/s", "board_dependent"))
            if sm.beta_d2h_gbps > 0:
                metrics.append(_make_metric("silicon.pcie_d2h_gbps", round(float(sm.beta_d2h_gbps), 3), "GB/s", "board_dependent"))
            if getattr(sm, "gpu_l2_bytes", 0) > 0:
                metrics.append(_make_metric("silicon.gpu_l2_mib", round(float(sm.gpu_l2_bytes) / (1024.0 * 1024.0), 3), "MiB", "invariant"))
            if getattr(sm, "sm_count", 0) > 0:
                metrics.append(_make_metric("silicon.sm_count", int(sm.sm_count), "count", "invariant"))

    controls.append(_make_control("host_detected", bool(host or gpu or raw.get("host_meta"))))
    return metrics, controls


def _extract_layer_probe(raw: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metrics: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    profs = raw.get("profiles") if isinstance(raw.get("profiles"), Mapping) else {}
    live_count = 0
    for arch_key, prof in sorted(profs.items()):
        if not isinstance(prof, Mapping):
            continue
        pv = prof.get("probe_vector") if isinstance(prof.get("probe_vector"), Mapping) else {}
        tag = slugify(str(prof.get("arch") or arch_key), "arch")
        bw = _to_float(pv.get("vram_stream_gbps"))
        if bw is not None and bw > 0:
            live_count += 1
            metrics.append(_make_metric(f"layer_probe.{tag}.vram_stream_gbps", bw, "GB/s", "board_dependent"))
        l2_bw = _to_float(pv.get("L2_bw_gbps") or pv.get("l2_bw_gbps"))
        if l2_bw is not None and l2_bw > 0:
            metrics.append(_make_metric(f"layer_probe.{tag}.l2_bw_gbps", l2_bw, "GB/s", "board_dependent"))
        l2_mb = _to_float(pv.get("l2_hw_mb") or pv.get("L2_cliff_mb"))
        if l2_mb is not None and l2_mb > 0:
            metrics.append(_make_metric(f"layer_probe.{tag}.l2_mib", l2_mb, "MiB", "invariant"))
        pcie = _to_float(pv.get("pcie_d2h_gbps"))
        if pcie is not None and pcie > 0:
            metrics.append(_make_metric(f"layer_probe.{tag}.pcie_d2h_gbps", pcie, "GB/s", "board_dependent"))
        sms = pv.get("sm_count")
        if _is_finite_number(sms) and int(sms) > 0:
            metrics.append(_make_metric(f"layer_probe.{tag}.sm_count", int(sms), "count", "invariant"))
    controls.append(_make_control("layer_probe_has_measured_stream", live_count > 0))
    return metrics, controls


def _extract_benchmark_suite(raw: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metrics: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    hw = raw.get("hardware") if isinstance(raw.get("hardware"), Mapping) else {}
    for src_k, mname, unit, kind in (
        ("measured_gddr6x_read_gbps", "silicon.gpu_read_bw", "GB/s", "board_dependent"),
        ("rooflab_fit_ceiling_tps_b1", "roofline.fit_ceiling_b1", "tok/s", "board_dependent"),
        ("sms", "silicon.sm_count", "count", "invariant"),
        ("vram_mib", "silicon.vram_mib", "MiB", "invariant"),
    ):
        val = hw.get(src_k)
        if _is_finite_number(val):
            metrics.append(_make_metric(mname, val, unit, kind))

    paired = raw.get("paired_ab_ba_n6_plain_and_concurrent")
    if isinstance(paired, Mapping):
        for key, prefix in (
            ("llama_bench_tg128_base_vs_full_r3_r8", "bench.tg128"),
            ("llama_bench_pp512_base_vs_full", "bench.pp512"),
            ("llama_server_plain_b1_base_vs_full", "server.plain_b1"),
            ("llama_server_c4_concurrent_base_vs_full", "server.c4_concurrent"),
        ):
            rec = paired.get(key)
            if not isinstance(rec, Mapping):
                continue
            for fk, suffix, unit in (
                ("off_mean", "baseline", "tok/s"),
                ("on_mean", "candidate", "tok/s"),
                ("delta_pct", "delta_pct", "pct"),
            ):
                if _is_finite_number(rec.get(fk)):
                    metrics.append(_make_metric(f"{prefix}.{suffix}", float(rec[fk]), unit, "board_dependent"))
            st = rec.get("rooflab_stats")
            if isinstance(st, Mapping):
                p_val = _to_float(st.get("perm_p_two_sided"))
                if p_val is not None:
                    controls.append(_make_control(f"{prefix}.stat_win", p_val <= 0.05))
                if isinstance(st.get("position_bias_warning"), bool):
                    controls.append(_make_control(f"{prefix}.no_position_bias", not st["position_bias_warning"]))
                if isinstance(st.get("drift_warning"), bool):
                    controls.append(_make_control(f"{prefix}.no_drift", not st["drift_warning"]))

    xray = (raw.get("profile_xray") or {}).get("plain_b1_83_evals")
    if isinstance(xray, Mapping) and _is_finite_number(xray.get("kernel_reduction_pct")):
        metrics.append(_make_metric("xray.kernel_reduction_pct", float(xray["kernel_reduction_pct"]), "pct", "invariant", tol_abs=2.0))

    slices = raw.get("slices_evaluated")
    if isinstance(slices, Mapping):
        all_zero_spills = True
        saw_ptxas = False
        for srec in slices.values():
            if not isinstance(srec, Mapping):
                continue
            for kinfo in (srec.get("ptxas_sm86") or {}).values():
                if isinstance(kinfo, Mapping) and "spills" in kinfo:
                    saw_ptxas = True
                    if int(kinfo["spills"]) != 0:
                        all_zero_spills = False
        if saw_ptxas:
            controls.append(_make_control("ptxas_zero_register_spills", all_zero_spills))
    return metrics, controls


def _extract_stats_ab(raw: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metrics: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    for src_k, mname, unit in (
        ("mean_delta_pct", "ab.mean_delta_pct", "pct"),
        ("mde95_pct", "ab.mde95_pct", "pct"),
        ("perm_p_two_sided", "ab.perm_p_two_sided", "p"),
    ):
        if _is_finite_number(raw.get(src_k)):
            metrics.append(_make_metric(mname, float(raw[src_k]), unit, "board_dependent"))
    verdict = str(raw.get("verdict") or "").upper()
    if verdict:
        controls.append(_make_control("ab_stat_win", verdict == "STAT_WIN"))
    if isinstance(raw.get("position_bias_warning"), bool):
        controls.append(_make_control("ab_no_position_bias", not raw["position_bias_warning"]))
    if isinstance(raw.get("drift_warning"), bool):
        controls.append(_make_control("ab_no_drift", not raw["drift_warning"]))
    return metrics, controls


def _extract_fit(raw: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metrics: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    models = [m for m in (raw.get("models") or []) if isinstance(m, Mapping)]
    metrics.append(_make_metric("fit.models_evaluated", len(models), "count", "diagnostic"))
    oom_cnt = sum(1 for m in models if str(m.get("placement") or "").upper() == "OOM")
    metrics.append(_make_metric("fit.models_fitting", len(models) - oom_cnt, "count", "diagnostic"))
    controls.append(_make_control("fit_evaluated_models", len(models) > 0))
    return metrics, controls


def _extract_step_audit(raw: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metrics: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    for src_k, mname, unit, kind in (
        ("t_wall_us", "step.wall_us", "us", "board_dependent"),
        ("stream_gbps", "step.stream_gbps", "GB/s", "board_dependent"),
        ("valley_lt75_pct", "step.valley_lt75_pct", "pct", "board_dependent"),
        ("unexplained_residual_pct", "step.unexplained_residual_pct", "pct", "invariant"),
    ):
        if _is_finite_number(raw.get(src_k)):
            metrics.append(_make_metric(mname, float(raw[src_k]), unit, kind))
    res_pct = _to_float(raw.get("unexplained_residual_pct"))
    if res_pct is not None:
        controls.append(_make_control("conservation_residual_lt_1pct", abs(res_pct) < 1.0))
    return metrics, controls


def extract_record_summary(kind: str, raw: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract normalized metrics and controls for built-in and self-describing records."""
    extractors = {
        "doctor": _extract_doctor,
        "probe": _extract_probe,
        "silicon_profile": _extract_probe,
        "layer_probe": _extract_layer_probe,
        "benchmark_suite": _extract_benchmark_suite,
        "stats_ab": _extract_stats_ab,
        "fit": _extract_fit,
        "step_audit": _extract_step_audit,
    }
    metrics: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []
    if kind in extractors:
        metrics, controls = extractors[kind](raw)
    extra_m, extra_c = _extract_self_describing(raw)
    seen_m = {m["name"] for m in metrics}
    seen_c = {c["name"] for c in controls}
    metrics.extend(m for m in extra_m if m["name"] not in seen_m)
    controls.extend(c for c in extra_c if c["name"] not in seen_c)
    return metrics, controls


def build_record_entry(
    *,
    record_id: str,
    raw: Mapping[str, Any] | None,
    kind: str = "auto",
    status: str = "ok",
    record_version: str = "1.0",
    raw_ref: str | None = None,
    embed_raw: bool = True,
    error_message: str | None = None,
    extensions: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if not SAFE_SLUG_RE.fullmatch(record_id):
        raise ValueError(f"Invalid record_id slug: {record_id!r}")
    if status not in VALID_RECORD_STATUSES:
        raise ValueError(f"Invalid record status: {status!r}")

    clean_raw: dict[str, Any] | None = None
    resolved_kind = kind
    raw_sha: str | None = None
    metrics: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []

    if raw is not None:
        clean_raw = sanitize_bundle_value(dict(raw))
        resolved_kind = infer_record_kind(clean_raw, hint=kind)
        raw_sha = canonical_raw_sha256(clean_raw)
        if status == "ok":
            metrics, controls = extract_record_summary(resolved_kind, clean_raw)
    elif resolved_kind == "auto":
        resolved_kind = "custom"

    entry: dict[str, Any] = {
        "kind": resolved_kind,
        "record_version": record_version,
        "status": status,
        "metrics": metrics,
        "controls": controls,
    }
    if raw_sha is not None:
        entry["raw_sha256"] = raw_sha
    if raw_ref:
        entry["raw_ref"] = raw_ref
    if embed_raw and clean_raw is not None:
        entry["raw"] = clean_raw
    if error_message:
        entry["error"] = _sanitize_text(error_message)
    if extensions:
        entry["extensions"] = sanitize_bundle_value(dict(extensions))
    return entry


def build_measurement_bundle(
    *,
    bundle_id: str,
    provenance: Mapping[str, Any],
    records: Mapping[str, Mapping[str, Any]],
    notes: str | None = None,
    extensions: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a privacy-scrubbed `rooflab_bundle_v1` JSON object."""
    from . import __version__

    if not SAFE_SLUG_RE.fullmatch(bundle_id):
        raise ValueError(f"Invalid bundle_id slug: {bundle_id!r}")
    clean_prov = sanitize_bundle_value(dict(provenance))
    clean_records = sanitize_bundle_value(dict(records))
    bundle: dict[str, Any] = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "bundle_id": bundle_id,
        "rooflab_version": __version__,
        "provenance": clean_prov,
        "hygiene": {"sanitized": True, "privacy_leaks": 0},
        "records": clean_records,
    }
    if notes:
        bundle["notes"] = _sanitize_text(notes)
    if extensions:
        bundle["extensions"] = sanitize_bundle_value(dict(extensions))
    return bundle


def import_atlas_bundle(atlas_doc: Mapping[str, Any]) -> dict[str, Any]:
    """Convert an `atlas_bundle_v1` bundle into `rooflab_bundle_v1` losslessly."""
    if atlas_doc.get("schema_version") != ATLAS_SCHEMA_VERSION:
        raise ValueError(f"Expected schema_version {ATLAS_SCHEMA_VERSION!r}, got {atlas_doc.get('schema_version')!r}")
    src_prov = atlas_doc.get("provenance") if isinstance(atlas_doc.get("provenance"), Mapping) else {}
    prov: dict[str, Any] = {
        "timestamp_utc": src_prov.get("timestamp_utc") or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "system": "linux",
        "platform": src_prov.get("kernel_release") or "linux",
        "hardware_label": src_prov.get("board_product") or "AMD Strix Halo",
        "bios_version": src_prov.get("bios_version"),
        "rocm_version": src_prov.get("rocm_version"),
        "ppt_limit_w": src_prov.get("ppt_limit_w"),
        "vmswap_kb_pre": src_prov.get("vmswap_kb_pre"),
        "vmswap_kb_post": src_prov.get("vmswap_kb_post"),
        "source_schema": ATLAS_SCHEMA_VERSION,
    }
    records: dict[str, dict[str, Any]] = {}
    for pid, pentry in (atlas_doc.get("probes") or {}).items():
        if not isinstance(pentry, Mapping):
            continue
        rec: dict[str, Any] = {
            "kind": "atlas_probe",
            "record_version": str(pentry.get("probe_version") or "1.0"),
            "status": str(pentry.get("status") or "ok"),
            "metrics": list(pentry.get("metrics") or []),
            "controls": list(pentry.get("controls") or []),
        }
        if "raw_sha256" in pentry:
            rec["raw_sha256"] = pentry["raw_sha256"]
        if "raw_ref" in pentry:
            rec["raw_ref"] = pentry["raw_ref"]
        if "raw" in pentry:
            rec["raw"] = pentry["raw"]
        if "extensions" in pentry:
            rec["extensions"] = pentry["extensions"]
        records[str(pid)] = rec

    return build_measurement_bundle(
        bundle_id=str(atlas_doc.get("bundle_id") or "imported_atlas_bundle"),
        provenance=prov,
        records=records,
        notes=str(atlas_doc["notes"]) if atlas_doc.get("notes") else None,
        extensions={"imported_from": ATLAS_SCHEMA_VERSION},
    )


def _normalize_bundle_input(bundle: Mapping[str, Any]) -> dict[str, Any]:
    if bundle.get("schema_version") == ATLAS_SCHEMA_VERSION:
        return import_atlas_bundle(bundle)
    return dict(bundle)


def _read_system_swap_kb() -> int | None:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    try:
        txt = meminfo.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    swap_total = None
    swap_free = None
    for line in txt.splitlines():
        if line.startswith("SwapTotal:"):
            swap_total = int(line.split()[1])
        elif line.startswith("SwapFree:"):
            swap_free = int(line.split()[1])
    if swap_total is None or swap_free is None:
        return None
    return max(0, swap_total - swap_free)


def collect_host_bundle(
    *,
    bundle_id: str | None = None,
    include_fit: bool = False,
    fit_profile: str = "auto",
    extra_records: Mapping[str, tuple[Mapping[str, Any], str]] | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """Collect a zero-root, privacy-scrubbed `rooflab_bundle_v1` from the local host."""
    from .doctor import run_doctor
    from .model_fit import run_fit_matrix
    from .roofline_probe import detect_host_hardware

    swap_pre = _read_system_swap_kb()
    host_info = detect_host_hardware(bench_mem=False)
    probe_receipt = sanitize_probe_receipt({"detected_host": host_info})
    doctor_report = run_doctor(host_info=host_info)

    records: dict[str, dict[str, Any]] = {
        "probe": build_record_entry(record_id="probe", raw=probe_receipt, kind="probe"),
        "doctor": build_record_entry(record_id="doctor", raw=doctor_report, kind="doctor"),
    }
    if include_fit:
        fit_report = run_fit_matrix(fit_profile)
        records["fit"] = build_record_entry(record_id="fit", raw=fit_report, kind="fit")

    if extra_records:
        for rid, (raw_doc, rkind) in extra_records.items():
            records[rid] = build_record_entry(record_id=rid, raw=raw_doc, kind=rkind)

    dh = probe_receipt.get("detected_host") if isinstance(probe_receipt.get("detected_host"), Mapping) else {}
    gpus = [g for g in (dh.get("gpus") or []) if isinstance(g, Mapping)]
    primary_gpu = (
        max(gpus, key=lambda g: (0 if g.get("is_uma") else 1, _to_float(g.get("vram_total_mib")) or 0.0))
        if gpus
        else {}
    )
    hw_label = str(primary_gpu.get("name") or dh.get("cpu_model") or platform.machine() or "host")
    day = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")
    resolved_id = bundle_id or f"{slugify(hw_label, 'host')}_{day}"
    provenance = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "system": str(dh.get("system") or platform.system().lower()),
        "platform": str(dh.get("platform") or platform.platform()),
        "hardware_label": hw_label,
        "cpu_model": dh.get("cpu_model"),
        "physical_cores": dh.get("physical_cores"),
        "ram_total_mib": dh.get("ram_total_mib"),
        "primary_gpu": primary_gpu or None,
        "vmswap_kb_pre": swap_pre,
        "vmswap_kb_post": _read_system_swap_kb(),
    }
    return build_measurement_bundle(
        bundle_id=resolved_id,
        provenance=provenance,
        records=records,
        notes=notes,
    )


def validate_measurement_bundle(
    bundle: Any,
    *,
    repo_root: str | Path | None = None,
    check_hashes: bool = True,
    strict_controls: bool = False,
) -> list[str]:
    """Validate a `rooflab_bundle_v1` (or `atlas_bundle_v1`) object. Empty list means PASS."""
    if not isinstance(bundle, Mapping):
        return ["bundle root must be a JSON object"]

    raw_schema = bundle.get("schema_version")
    if raw_schema == ATLAS_SCHEMA_VERSION:
        doc = import_atlas_bundle(bundle)
    elif raw_schema == BUNDLE_SCHEMA_VERSION:
        doc = dict(bundle)
    else:
        return [
            f"schema_version must be {BUNDLE_SCHEMA_VERSION!r} or {ATLAS_SCHEMA_VERSION!r}, got {raw_schema!r}"
        ]

    errors: list[str] = []
    bid = doc.get("bundle_id")
    if not isinstance(bid, str) or not SAFE_SLUG_RE.fullmatch(bid):
        errors.append(f"bundle_id must match {SAFE_SLUG_RE.pattern}, got {bid!r}")

    prov = doc.get("provenance")
    if not isinstance(prov, Mapping):
        errors.append("provenance must be a JSON object")
    else:
        for req in ("timestamp_utc", "platform"):
            val = prov.get(req)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"provenance.{req} must be a non-empty string")
        for swap_k in ("vmswap_kb_pre", "vmswap_kb_post"):
            val = prov.get(swap_k)
            if val is not None and (isinstance(val, bool) or not isinstance(val, int) or val < 0):
                errors.append(f"provenance.{swap_k} must be non-negative int or null, got {val!r}")

    records = doc.get("records")
    if not isinstance(records, Mapping) or not records:
        errors.append("records must be a non-empty JSON object")
    else:
        root_path = Path(repo_root).resolve() if repo_root is not None else None
        for rid, entry in records.items():
            prefix = f"records.{rid}"
            if not isinstance(rid, str) or not SAFE_SLUG_RE.fullmatch(rid):
                errors.append(f"{prefix}: invalid record_id")
            if not isinstance(entry, Mapping):
                errors.append(f"{prefix}: entry must be a JSON object")
                continue
            status = entry.get("status")
            if status not in VALID_RECORD_STATUSES:
                errors.append(f"{prefix}.status must be one of {VALID_RECORD_STATUSES}, got {status!r}")
            rkind = entry.get("kind")
            if not isinstance(rkind, str) or not SAFE_SLUG_RE.fullmatch(rkind):
                errors.append(f"{prefix}.kind must be a non-empty slug, got {rkind!r}")

            metrics = entry.get("metrics")
            if not isinstance(metrics, list):
                errors.append(f"{prefix}.metrics must be a list")
            else:
                seen_names: set[str] = set()
                for idx, m in enumerate(metrics):
                    mp = f"{prefix}.metrics[{idx}]"
                    if not isinstance(m, Mapping):
                        errors.append(f"{mp}: must be a JSON object")
                        continue
                    mname = m.get("name")
                    if not isinstance(mname, str) or not mname.strip():
                        errors.append(f"{mp}.name must be a non-empty string")
                    elif mname in seen_names:
                        errors.append(f"{mp}: duplicate metric name {mname!r}")
                    else:
                        seen_names.add(mname)
                    if not _is_finite_number(m.get("value")):
                        errors.append(f"{mp}.value must be a finite number, got {m.get('value')!r}")
                    if not isinstance(m.get("unit"), str) or not m["unit"].strip():
                        errors.append(f"{mp}.unit must be a non-empty string")
                    if m.get("kind") not in VALID_METRIC_KINDS:
                        errors.append(f"{mp}.kind must be one of {VALID_METRIC_KINDS}, got {m.get('kind')!r}")
                    if "tol_abs" in m and (not _is_finite_number(m["tol_abs"]) or float(m["tol_abs"]) < 0.0):
                        errors.append(f"{mp}.tol_abs must be a non-negative finite number")

            controls = entry.get("controls")
            if not isinstance(controls, list):
                errors.append(f"{prefix}.controls must be a list")
            else:
                for idx, c in enumerate(controls):
                    cp = f"{prefix}.controls[{idx}]"
                    if not isinstance(c, Mapping):
                        errors.append(f"{cp}: must be a JSON object")
                        continue
                    if not isinstance(c.get("name"), str) or not c["name"].strip():
                        errors.append(f"{cp}.name must be a non-empty string")
                    if not isinstance(c.get("passed"), bool):
                        errors.append(f"{cp}.passed must be boolean, got {c.get('passed')!r}")
                    elif strict_controls and not c["passed"]:
                        errors.append(f"{cp}: control {c.get('name')!r} failed")

            has_raw = "raw" in entry and entry["raw"] is not None
            has_ref = isinstance(entry.get("raw_ref"), str) and bool(entry["raw_ref"].strip())
            if status == "ok" and not (has_raw or has_ref):
                errors.append(f"{prefix}: ok record must include 'raw' or 'raw_ref'")
            if has_raw and not isinstance(entry["raw"], Mapping):
                errors.append(f"{prefix}.raw must be a JSON object")

            if check_hashes and "raw_sha256" in entry:
                expected_sha = entry["raw_sha256"]
                if not isinstance(expected_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
                    errors.append(f"{prefix}.raw_sha256 must be a 64-char lowercase hex digest")
                elif has_raw and isinstance(entry["raw"], Mapping):
                    actual = canonical_raw_sha256(entry["raw"])
                    if actual != expected_sha:
                        errors.append(f"{prefix}.raw_sha256 mismatch ({actual[:12]} != {expected_sha[:12]})")
                elif has_ref and root_path is not None:
                    ref_path = (root_path / str(entry["raw_ref"])).resolve()
                    try:
                        ref_path.relative_to(root_path)
                    except ValueError:
                        errors.append(f"{prefix}.raw_ref escapes repository root: {entry['raw_ref']!r}")
                    else:
                        if not ref_path.is_file():
                            errors.append(f"{prefix}.raw_ref file missing: {entry['raw_ref']!r}")
                        else:
                            ref_raw = json.loads(ref_path.read_text(encoding="utf-8"))
                            actual = canonical_raw_sha256(sanitize_bundle_value(ref_raw))
                            raw_direct = canonical_raw_sha256(ref_raw)
                            if expected_sha not in (actual, raw_direct):
                                errors.append(
                                    f"{prefix}.raw_sha256 disagrees with {entry['raw_ref']} "
                                    f"({actual[:12]} != {expected_sha[:12]})"
                                )

    errors.extend(find_bundle_privacy_leaks(bundle))
    return errors


# ---------------------------------------------------------------------------
# Flattening, comparison, and tidy Markdown / CSV / JSONL rendering
# ---------------------------------------------------------------------------

def flatten_bundle_rows(bundle: Mapping[str, Any], *, kind_filter: str = "all") -> list[dict[str, Any]]:
    doc = _normalize_bundle_input(bundle)
    prov = doc.get("provenance") if isinstance(doc.get("provenance"), Mapping) else {}
    rows: list[dict[str, Any]] = []
    for rid, entry in (doc.get("records") or {}).items():
        if not isinstance(entry, Mapping):
            continue
        for m in entry.get("metrics") or []:
            if kind_filter != "all" and m.get("kind") != kind_filter:
                continue
            rows.append(
                {
                    "bundle_id": doc.get("bundle_id"),
                    "hardware_label": prov.get("hardware_label") or "",
                    "platform": prov.get("platform") or "",
                    "rooflab_version": doc.get("rooflab_version") or "",
                    "record_id": rid,
                    "record_kind": entry.get("kind") or "",
                    "metric": m["name"],
                    "kind": m["kind"],
                    "unit": m["unit"],
                    "value": m["value"],
                }
            )
    return rows


def render_bundle_csv(bundles: Sequence[Mapping[str, Any]], *, kind_filter: str = "all") -> str:
    fields = [
        "bundle_id",
        "hardware_label",
        "platform",
        "rooflab_version",
        "record_id",
        "record_kind",
        "metric",
        "kind",
        "unit",
        "value",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for b in bundles:
        for row in flatten_bundle_rows(b, kind_filter=kind_filter):
            writer.writerow(row)
    return buf.getvalue()


def render_bundle_jsonl(bundles: Sequence[Mapping[str, Any]], *, kind_filter: str = "all") -> str:
    lines = [
        json.dumps(row, sort_keys=True, allow_nan=False)
        for b in bundles
        for row in flatten_bundle_rows(b, kind_filter=kind_filter)
    ]
    return "\n".join(lines) + ("\n" if lines else "")


def _fmt_num(val: float | None) -> str:
    if val is None:
        return "n/a"
    if isinstance(val, int) and not isinstance(val, bool):
        return str(val)
    return f"{float(val):.2f}"


def compare_measurement_bundles(bundles: Sequence[Mapping[str, Any]], *, kind_filter: str = "all") -> str:
    """Compare one or more `rooflab_bundle_v1` / `atlas_bundle_v1` bundles as GFM Markdown."""
    if not bundles:
        raise ValueError("At least one bundle is required")

    docs = [_normalize_bundle_input(b) for b in bundles]
    ref = docs[0]
    others = docs[1:]

    index: dict[tuple[str, str], dict[str, Any]] = {}
    ordered_keys: list[tuple[str, str]] = []
    for doc in docs:
        bid = str(doc["bundle_id"])
        for rid, entry in (doc.get("records") or {}).items():
            if not isinstance(entry, Mapping):
                continue
            for m in entry.get("metrics") or []:
                if kind_filter != "all" and m["kind"] != kind_filter:
                    continue
                key = (str(rid), str(m["name"]))
                if key not in index:
                    ordered_keys.append(key)
                    index[key] = {
                        "record_id": str(rid),
                        "metric": str(m["name"]),
                        "kind": str(m["kind"]),
                        "unit": str(m["unit"]),
                        "tol_abs": m.get("tol_abs"),
                        "values": {},
                    }
                index[key]["values"][bid] = m["value"]

    lines: list[str] = ["# rooflab Bundle Comparison", "", "## Systems", ""]
    lines.append("| Bundle ID | Hardware | Platform | Version | Records OK | Controls passed |")
    lines.append("| :--- | :--- | :--- | :--- | ---: | ---: |")
    for doc in docs:
        prov = doc.get("provenance") if isinstance(doc.get("provenance"), Mapping) else {}
        recs = doc.get("records") if isinstance(doc.get("records"), Mapping) else {}
        ok_r = sum(1 for v in recs.values() if isinstance(v, Mapping) and v.get("status") == "ok")
        all_c = [c for v in recs.values() if isinstance(v, Mapping) for c in (v.get("controls") or [])]
        ok_c = sum(1 for c in all_c if isinstance(c, Mapping) and c.get("passed"))
        lines.append(
            f"| `{doc['bundle_id']}` | {prov.get('hardware_label') or 'n/a'} | "
            f"{prov.get('platform') or 'n/a'} | {doc.get('rooflab_version') or 'n/a'} | "
            f"{ok_r}/{len(recs)} | {ok_c}/{len(all_c)} |"
        )
    lines.append("")

    for sec_kind, heading in (
        ("invariant", "Hardware Invariants"),
        ("board_dependent", "Board & Workload Measurements"),
        ("diagnostic", "Diagnostics"),
    ):
        sec_keys = [k for k in ordered_keys if index[k]["kind"] == sec_kind]
        if not sec_keys:
            continue
        lines.extend([f"## {heading}", ""])
        if not others:
            lines.append(f"| Record | Metric | Unit | `{ref['bundle_id']}` |")
            lines.append("| :--- | :--- | :--- | ---: |")
            for k in sec_keys:
                rec = index[k]
                lines.append(
                    f"| `{rec['record_id']}` | `{rec['metric']}` | {rec['unit']} | {_fmt_num(rec['values'].get(ref['bundle_id']))} |"
                )
        else:
            hdr = ["Record", "Metric", "Unit", f"`{ref['bundle_id']}`"]
            sep = [":---", ":---", ":---", "---:"]
            for o in others:
                hdr.append(f"`{o['bundle_id']}`")
                sep.append("---:")
                hdr.append("Status" if sec_kind == "invariant" else "Delta")
                sep.append(":---" if sec_kind == "invariant" else "---:")
            lines.append("| " + " | ".join(hdr) + " |")
            lines.append("| " + " | ".join(sep) + " |")
            for k in sec_keys:
                rec = index[k]
                base_v = rec["values"].get(ref["bundle_id"])
                row = [f"`{rec['record_id']}`", f"`{rec['metric']}`", rec["unit"], _fmt_num(base_v)]
                for o in others:
                    cand_v = rec["values"].get(o["bundle_id"])
                    row.append(_fmt_num(cand_v))
                    if base_v is None or cand_v is None:
                        row.append("n/a")
                    elif sec_kind == "invariant":
                        tol = rec["tol_abs"] if rec["tol_abs"] is not None else UNIT_INVARIANT_TOL_ABS.get(rec["unit"], 0.0)
                        delta = float(cand_v) - float(base_v)
                        status = "MATCH" if abs(delta) <= float(tol) else "DIFF"
                        row.append(f"{status} ({delta:+.2f})")
                    else:
                        delta = float(cand_v) - float(base_v)
                        if float(base_v) != 0.0:
                            pct = 100.0 * delta / abs(float(base_v))
                            row.append(f"{delta:+.2f} ({pct:+.1f}%)")
                        else:
                            row.append(f"{delta:+.2f}")
                lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"
