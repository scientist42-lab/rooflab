"""Tier-B Engine-Native Auto-Calibrator for rooflab (Pure Python stdlib >= 3.10).

Drives engine-native microbenchmarks (`test-backend-ops perf` and `llama-bench -o json`)
with zero extra compilation, enriches results with Tier-A zero-load OS/NVML/sysfs facts,
and emits a provenance-tagged `silicon_profile_v4.json` where every fact carries
`{"value": ..., "prov": "MEAS"|"PRIOR"|"UNKNOWN", "tier": "A"|"B"|None, ...}` while staying
backward-compatible with `model_fit.py`, `autopilot.py`, `dag_solver.py`, and
`hw_probe.validate_silicon_profile()`.

Never modifies privileged OS settings (TTM, wired memory limits, clocks, power caps);
prints advisory GRUB/sysctl commands only.
"""

from __future__ import annotations

import json
import math
import os
import platform
import re
import shlex
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .roofline_probe import detect_host_hardware, probe_nvml_device_telemetry
from .windows_host import is_windows_system, windows_swap_fix_guidance

__all__ = [
    "TIER_B_SCHEMA_VERSION",
    "discover_backend_devices",
    "make_fact",
    "parse_llama_bench_jsonl",
    "parse_test_backend_ops_perf",
    "render_tier_b_ascii",
    "run_tier_b_probe",
]

TIER_B_SCHEMA_VERSION = "4.0.0"

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")
_BACKEND_HEADER_RE = re.compile(r"^Backend\s+\d+/\d+:\s+(\S+)", re.IGNORECASE)
_BACKEND_DEVICE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")
_KNOWN_GGML_PREFIXES = (
    "CUDA",
    "ROCM",
    "HIP",
    "VULKAN",
    "METAL",
    "MTL",
    "SYCL",
    "CPU",
    "OPENCL",
    "RPC",
    "CANN",
    "MUSA",
    "BLAS",
)
_BINARY_GIB_TO_DECIMAL_GB = (1024.0 ** 3) / 1_000_000_000.0
_DEVICE_DESC_RE = re.compile(r"^Device description:\s*(.+)$", re.IGNORECASE)
_DEVICE_MEM_RE = re.compile(r"^Device memory:\s*(\d+)\s*MB\s*\((\d+)\s*MB\s*free\)", re.IGNORECASE)
_PERF_OP_RE = re.compile(
    r"^\s*([A-Z0-9_]+)\(([^)]*)\)\s*:\s*(.+)$"
)
_PERF_RUNS_TIME_RE = re.compile(
    r"(\d+)\s+runs\s*-\s*([0-9]+(?:\.[0-9]+)?)\s+(us|ms|s)/run\s*-\s*(.+)$",
    re.IGNORECASE,
)
_PERF_BW_RE = re.compile(
    r"([0-9]+(?:\.[0-9]+)?)\s*(B|kB|KiB|MB|MiB|GB|GiB|TB|TiB)/run\s*-\s*([0-9]+(?:\.[0-9]+)?)\s*"
    r"(TB/s|TiB/s|GB/s|GiB/s|MB/s|MiB/s|kB/s|KiB/s)",
    re.IGNORECASE,
)
_PERF_FLOPS_RE = re.compile(
    r"([0-9]+(?:\.[0-9]+)?)\s*(kFLOP|MFLOP|GFLOP|TFLOP)/run\s*-\s*([0-9]+(?:\.[0-9]+)?)\s*(kFLOPS|MFLOPS|GFLOPS|TFLOPS)",
    re.IGNORECASE,
)

# (block_weights, block_bytes) matching ggml upstream quantization block layouts
_GGML_TYPE_LAYOUT: dict[str, tuple[int, int]] = {
    "F32": (1, 4),
    "F16": (1, 2),
    "BF16": (1, 2),
    "I8": (1, 1),
    "I16": (1, 2),
    "I32": (1, 4),
    "Q4_0": (32, 18),
    "Q4_1": (32, 20),
    "Q5_0": (32, 22),
    "Q5_1": (32, 24),
    "Q8_0": (32, 34),
    "Q8_1": (32, 36),
    "Q2_K": (256, 84),
    "Q3_K": (256, 110),
    "Q4_K": (256, 144),
    "Q5_K": (256, 176),
    "Q6_K": (256, 210),
    "Q8_K": (256, 292),
    "IQ2_XXS": (256, 66),
    "IQ2_XS": (256, 74),
    "IQ2_S": (256, 82),
    "IQ3_XXS": (256, 98),
    "IQ3_S": (256, 110),
    "IQ1_S": (256, 50),
    "IQ1_M": (256, 56),
    "IQ4_NL": (32, 18),
    "IQ4_XS": (256, 136),
    "TQ1_0": (256, 54),
    "TQ2_0": (256, 66),
    "MXFP4": (32, 17),
    "NVFP4": (64, 36),
}


def make_fact(
    value: Any,
    *,
    unit: str = "",
    prov: str = "UNKNOWN",
    tier: str | None = None,
    method: str = "",
    source: str = "",
    device: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a canonical v4 provenance-tagged Fact dictionary."""
    fact: dict[str, Any] = {
        "value": value,
        "unit": unit,
        "prov": str(prov),
        "tier": tier,
    }
    if method:
        fact["method"] = method
    if source:
        fact["source"] = source
    if device:
        fact["device"] = device
    if extra:
        for k, v in extra.items():
            if k not in fact:
                fact[k] = v
    return fact


def _sanitize_finite(obj: Any) -> Any:
    if isinstance(obj, float):
        return round(obj, 6) if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_finite(v) for v in obj]
    return obj


def _invoke_cmd(
    cmd: Sequence[str],
    *,
    cmd_runner: Callable[..., Any] | None = None,
    timeout: float = 120.0,
) -> tuple[int, str, str]:
    runner = cmd_runner or subprocess.run
    try:
        try:
            res = runner(
                list(cmd),
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except TypeError:
            res = runner(list(cmd))
    except Exception as exc:
        return 1, "", str(exc)

    if isinstance(res, tuple):
        rc = int(res[0]) if len(res) >= 1 else 1
        out = str(res[1]) if len(res) >= 2 and res[1] is not None else ""
        err = str(res[2]) if len(res) >= 3 and res[2] is not None else ""
        return rc, out, err
    if isinstance(res, str):
        return 0, res, ""
    rc = int(getattr(res, "returncode", 1))
    out = str(getattr(res, "stdout", "") or "")
    err = str(getattr(res, "stderr", "") or "")
    return rc, out, err


def _norm_ggml_type(raw: str) -> str:
    s = str(raw or "").strip().upper().replace("-", "_")
    aliases = {
        "Q4_K_M": "Q4_K",
        "Q4_K_S": "Q4_K",
        "Q5_K_M": "Q5_K",
        "Q5_K_S": "Q5_K",
        "Q3_K_M": "Q3_K",
        "Q3_K_S": "Q3_K",
        "Q3_K_L": "Q3_K",
        "Q2_K_S": "Q2_K",
        "FP32": "F32",
        "FP16": "F16",
    }
    return aliases.get(s, s)


def _norm_solver_quant(raw: str) -> str:
    q = _norm_ggml_type(raw)
    if q in ("F32", "Q4_0", "Q4_K", "Q6_K", "Q8_0"):
        return q
    if q in ("Q5_K", "Q5_0", "Q5_1"):
        return "Q4_K"
    if q in ("F16", "BF16"):
        return "F16"
    return q


def _type_bytes(norm_type: str, n_elems: int) -> float:
    bw, bb = _GGML_TYPE_LAYOUT.get(norm_type, (1, 2))
    return (float(n_elems) / float(max(1, bw))) * float(bb)


def _parse_op_params(params_str: str) -> dict[str, Any]:
    """Parse key=value pairs from test-backend-ops op_params string (including [a,b,c,d] arrays)."""
    out: dict[str, Any] = {}
    i = 0
    n = len(params_str)
    while i < n:
        while i < n and params_str[i] in ", ":
            i += 1
        if i >= n:
            break
        eq = params_str.find("=", i)
        if eq == -1:
            break
        key = params_str[i:eq].strip()
        i = eq + 1
        if i < n and params_str[i] == "[":
            end_br = params_str.find("]", i)
            if end_br == -1:
                raw_val = params_str[i:].strip()
                i = n
            else:
                raw_val = params_str[i : end_br + 1].strip()
                i = end_br + 1
            inner = raw_val.strip("[]")
            items: list[Any] = []
            for tok in inner.split(","):
                t = tok.strip()
                if not t:
                    continue
                try:
                    items.append(int(t))
                except ValueError:
                    items.append(t)
            out[key] = items
        else:
            comma = params_str.find(",", i)
            if comma == -1:
                raw_val = params_str[i:].strip()
                i = n
            else:
                raw_val = params_str[i:comma].strip()
                i = comma + 1
            try:
                out[key] = int(raw_val)
            except ValueError:
                try:
                    out[key] = float(raw_val)
                except ValueError:
                    out[key] = raw_val
    return out


def _gflops_from_unit(val: float, unit: str) -> float:
    u = unit.upper()
    if u.startswith("TFLOP"):
        return val * 1000.0
    if u.startswith("GFLOP"):
        return val
    if u.startswith("MFLOP"):
        return val / 1000.0
    if u.startswith("KFLOP"):
        return val / 1_000_000.0
    return val


def _kb_from_unit(val: float, unit: str) -> float:
    u = unit.lower()
    if u == "b":
        return val / 1024.0
    if u in ("kb", "kib"):
        return val
    if u in ("mb", "mib"):
        return val * 1024.0
    if u in ("gb", "gib"):
        return val * 1024.0 * 1024.0
    if u in ("tb", "tib"):
        return val * 1024.0 * 1024.0 * 1024.0
    return val


def _gbps_from_unit(val: float, unit: str) -> float:
    """Convert parsed throughput to decimal GB/s (1e9 bytes/s).

    llama.cpp `test-backend-ops` computes `bytes / 1024^3` while printing `"GB/s"`,
    so both `"GB/s"` and `"GiB/s"` are scaled by `1.073741824`.
    """
    u = unit.lower()
    if u in ("gb/s", "gib/s"):
        return val * _BINARY_GIB_TO_DECIMAL_GB
    if u == "tib/s":
        return val * 1024.0 * _BINARY_GIB_TO_DECIMAL_GB
    if u == "tb/s":
        return val * 1000.0
    if u == "mb/s":
        return val / 1000.0
    if u == "mib/s":
        return val * (1024.0 ** 2) / 1_000_000_000.0
    if u == "kb/s":
        return val / 1_000_000.0
    if u == "kib/s":
        return val * 1024.0 / 1_000_000_000.0
    return val


def _time_us_from_unit(val: float, unit: str) -> float:
    u = unit.lower()
    if u == "ms":
        return val * 1000.0
    if u == "s":
        return val * 1_000_000.0
    return val


def parse_test_backend_ops_perf(
    output: str,
    *,
    backend: str | None = None,
    min_cpy_working_set_mib: float = 64.0,
    peak_bw_gbps: float | None = None,
) -> dict[str, Any]:
    """Parse `test-backend-ops perf` output into structured Tier-B measurements.

    Extracts:
      - Large working-set CPY bandwidth (`working_set_mib > min_cpy_working_set_mib`,
        default > 64 MiB to bypass 32 MiB MALL / L2 caches)
      - Per-quant `eta_q(B)` at B=1,4,8 (and all observed batches) from MUL_MAT
      - Long-context FLASH_ATTN_EXT floor latency and effective bandwidth
    """
    clean = _ANSI_ESCAPE_RE.sub("", output or "")
    target_bk_low = backend.strip().lower() if (backend and backend.strip()) else None
    current_backend = backend.strip() if (backend and backend.strip()) else "UNKNOWN"
    saw_backend_header = False
    devices_seen: dict[str, dict[str, Any]] = {}

    def _section_matches() -> bool:
        if target_bk_low is None or not saw_backend_header:
            return True
        return current_backend.strip().lower() == target_bk_low

    cpy_samples: list[dict[str, Any]] = []
    mul_mat_samples: list[dict[str, Any]] = []
    flash_attn_samples: list[dict[str, Any]] = []
    rms_norm_samples: list[float] = []
    unsupported_ops: list[dict[str, str]] = []

    for raw_line in clean.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        m_bk = _BACKEND_HEADER_RE.match(line)
        if m_bk:
            current_backend = m_bk.group(1).rstrip(":")
            saw_backend_header = True
            if _section_matches():
                devices_seen.setdefault(current_backend, {"backend": current_backend})
            continue

        if not _section_matches():
            continue

        m_desc = _DEVICE_DESC_RE.match(line)
        if m_desc:
            devices_seen.setdefault(current_backend, {"backend": current_backend})["description"] = m_desc.group(1).strip()
            continue

        m_mem = _DEVICE_MEM_RE.match(line)
        if m_mem:
            entry = devices_seen.setdefault(current_backend, {"backend": current_backend})
            entry["memory_total_mib"] = int(m_mem.group(1))
            entry["memory_free_mib"] = int(m_mem.group(2))
            continue

        m_op = _PERF_OP_RE.match(raw_line)
        if not m_op:
            continue

        op_name = m_op.group(1).upper()
        params = _parse_op_params(m_op.group(2))
        tail = m_op.group(3).strip()
        if "not supported" in tail.lower():
            unsupported_ops.append({"backend": current_backend, "op": op_name, "params": m_op.group(2)})
            continue

        m_rt = _PERF_RUNS_TIME_RE.search(tail)
        if not m_rt:
            continue
        n_runs = int(m_rt.group(1))
        time_us = _time_us_from_unit(float(m_rt.group(2)), m_rt.group(3))
        metrics_part = m_rt.group(4).strip()

        m_bw = _PERF_BW_RE.search(metrics_part)
        m_fl = _PERF_FLOPS_RE.search(metrics_part)

        if op_name == "CPY":
            type_src = _norm_ggml_type(str(params.get("type_src", "F32")))
            type_dst = _norm_ggml_type(str(params.get("type_dst", type_src)))
            ne_src = params.get("ne_src")
            if m_bw:
                mem_kb = _kb_from_unit(float(m_bw.group(1)), m_bw.group(2))
                bw_gbps = _gbps_from_unit(float(m_bw.group(3)), m_bw.group(4))
                ws_mib = mem_kb / 1024.0
            elif isinstance(ne_src, list) and ne_src:
                elems = 1
                for dim in ne_src:
                    elems *= max(1, int(dim))
                tot_bytes = _type_bytes(type_src, elems) + _type_bytes(type_dst, elems)
                ws_mib = tot_bytes / (1024.0 * 1024.0)
                bw_gbps = (tot_bytes / 1_000_000_000.0) / max(1e-9, time_us * 1e-6)
            else:
                continue

            perm_src = params.get("permute_src")
            src_trans = int(params.get("_src_transpose", 0) or 0)
            is_contiguous = (
                type_src == type_dst
                and src_trans == 0
                and (not isinstance(perm_src, list) or perm_src == [0, 0, 0, 0] or perm_src == [0, 1, 2, 3])
            )
            cpy_samples.append(
                {
                    "backend": current_backend,
                    "type_src": type_src,
                    "type_dst": type_dst,
                    "ne_src": ne_src,
                    "working_set_mib": round(ws_mib, 3),
                    "time_us": round(time_us, 3),
                    "n_runs": n_runs,
                    "bw_gbps": round(bw_gbps, 3),
                    "is_contiguous": is_contiguous,
                    "bypasses_cache": bool(ws_mib > float(min_cpy_working_set_mib)),
                }
            )

        elif op_name == "MUL_MAT":
            type_a = _norm_ggml_type(str(params.get("type_a", "Q4_K")))
            type_b = _norm_ggml_type(str(params.get("type_b", "F32")))
            m_dim = int(params.get("m", 0) or 0)
            n_dim = int(params.get("n", 1) or 1)
            k_dim = int(params.get("k", 0) or 0)
            bs_list = params.get("bs") if isinstance(params.get("bs"), list) else [1, 1]
            nr_list = params.get("nr") if isinstance(params.get("nr"), list) else [1, 1]
            batch_mult = 1
            for b_v in bs_list:
                batch_mult *= max(1, int(b_v))
            for r_v in nr_list:
                batch_mult *= max(1, int(r_v))

            gflops: float | None = None
            if m_fl:
                gflops = _gflops_from_unit(float(m_fl.group(3)), m_fl.group(4))

            if m_bw:
                ach_bw = _gbps_from_unit(float(m_bw.group(3)), m_bw.group(4))
                total_bytes = _kb_from_unit(float(m_bw.group(1)), m_bw.group(2)) * 1024.0
            elif m_dim > 0 and k_dim > 0 and time_us > 0.0:
                bytes_a = _type_bytes(type_a, m_dim * k_dim * batch_mult)
                bytes_b = _type_bytes(type_b, n_dim * k_dim * batch_mult)
                bytes_out = float(m_dim * n_dim * batch_mult) * 4.0
                total_bytes = bytes_a + bytes_b + bytes_out
                ach_bw = (total_bytes / 1_000_000_000.0) / (time_us * 1e-6)
            else:
                continue

            mul_mat_samples.append(
                {
                    "backend": current_backend,
                    "quant": _norm_solver_quant(type_a),
                    "raw_quant": type_a,
                    "type_b": type_b,
                    "m": m_dim,
                    "batch_size": n_dim,
                    "k": k_dim,
                    "total_bytes": int(round(total_bytes)),
                    "time_us": round(time_us, 3),
                    "n_runs": n_runs,
                    "gflops": round(gflops, 3) if gflops is not None else None,
                    "achieved_bw_gbps": round(ach_bw, 3),
                }
            )

        elif op_name == "FLASH_ATTN_EXT":
            hsk = int(params.get("hsk", 128) or 128)
            hsv = int(params.get("hsv", hsk) or hsk)
            nh = int(params.get("nh", 1) or 1)
            nr23 = params.get("nr23") if isinstance(params.get("nr23"), list) else [1, 1]
            nr2 = max(1, int(nr23[0])) if len(nr23) >= 1 else 1
            nr3 = max(1, int(nr23[1])) if len(nr23) >= 2 else 1
            nh_total = nh * nr2 * nr3
            kv_len = int(params.get("kv", 0) or 0)
            nb = int(params.get("nb", 1) or 1)
            type_k = _norm_ggml_type(str(params.get("type_K", "F16")))
            type_v = _norm_ggml_type(str(params.get("type_V", "F16")))
            gflops = _gflops_from_unit(float(m_fl.group(3)), m_fl.group(4)) if m_fl else None
            kv_bytes = _type_bytes(type_k, kv_len * hsk * nh) + _type_bytes(type_v, kv_len * hsv * nh)
            fa_bw = (kv_bytes / 1_000_000_000.0) / max(1e-9, time_us * 1e-6) if kv_bytes > 0 else 0.0
            flash_attn_samples.append(
                {
                    "backend": current_backend,
                    "hsk": hsk,
                    "hsv": hsv,
                    "nh_kv": nh,
                    "nh_q": nh_total,
                    "kv_len": kv_len,
                    "batch_size": nb,
                    "type_k": type_k,
                    "type_v": type_v,
                    "time_us": round(time_us, 3),
                    "n_runs": n_runs,
                    "gflops": round(gflops, 3) if gflops is not None else None,
                    "kv_bw_gbps": round(fa_bw, 3),
                }
            )

        elif op_name == "RMS_NORM":
            if math.isfinite(time_us) and time_us > 0.0:
                rms_norm_samples.append(time_us)

    # Derive CPY attainable bandwidth strictly bypassing cache (working_set_mib > min_cpy_working_set_mib)
    large_cpy = [s for s in cpy_samples if s["bypasses_cache"]]
    small_cpy = [s for s in cpy_samples if not s["bypasses_cache"]]
    cpy_warning: str | None = None
    if large_cpy:
        contig_large = [s for s in large_cpy if s["is_contiguous"]]
        chosen_cpy = contig_large if contig_large else large_cpy
        bw_vals = [float(s["bw_gbps"]) for s in chosen_cpy]
        cpy_bw_median = round(statistics.median(bw_vals), 3)
        cpy_bw_peak = round(max(bw_vals), 3)
        cpy_source = "large_working_set_cpy"
    elif cpy_samples:
        bw_vals = [float(s["bw_gbps"]) for s in cpy_samples]
        cpy_bw_median = round(statistics.median(bw_vals), 3)
        cpy_bw_peak = round(max(bw_vals), 3)
        cpy_source = "small_cpy_fallback_cache_warning"
        cpy_warning = (
            f"No CPY shape > {min_cpy_working_set_mib:.0f} MiB found; bandwidth may reflect L2/MALL cache."
        )
    else:
        cpy_bw_median = None
        cpy_bw_peak = None
        cpy_source = "none"

    eff_peak_bw = float(peak_bw_gbps) if (peak_bw_gbps is not None and peak_bw_gbps > 0.0) else cpy_bw_median

    # Derive per-quant eta_q(B) at B=1, 4, 8 (and full batch map)
    eta_grouped: dict[tuple[str, int], list[float]] = {}
    if eff_peak_bw is not None and eff_peak_bw > 0.0:
        for s in mul_mat_samples:
            eta = max(0.01, min(1.50, float(s["achieved_bw_gbps"]) / eff_peak_bw))
            s["eta_q"] = round(eta, 4)
            eta_grouped.setdefault((str(s["quant"]), int(s["batch_size"])), []).append(eta)

    eta_q_by_batch: dict[str, dict[str, float]] = {}
    eta_q_target_batches: dict[str, dict[str, float]] = {}
    eta_q_anchors: list[list[Any]] = []
    for (q_name, b_sz), vals in sorted(eta_grouped.items()):
        med_eta = round(statistics.median(vals), 4)
        eta_q_by_batch.setdefault(q_name, {})[str(b_sz)] = med_eta
        if b_sz in (1, 4, 8):
            eta_q_target_batches.setdefault(q_name, {})[str(b_sz)] = med_eta
            eta_q_anchors.append([q_name, b_sz, med_eta])

    # Long-context FLASH_ATTN_EXT summary (kv >= 4096, decode nb=1 vs prefill nb>1)
    long_ctx_fa = [s for s in flash_attn_samples if int(s["kv_len"]) >= 4096]
    fa_decode_long = [s for s in long_ctx_fa if int(s["batch_size"]) == 1]
    fa_floor_us: float | None = None
    fa_max_kv: int = 0
    if fa_decode_long:
        fa_max_kv = max(int(s["kv_len"]) for s in fa_decode_long)
        longest = [s for s in fa_decode_long if int(s["kv_len"]) == fa_max_kv]
        fa_floor_us = round(statistics.median(float(s["time_us"]) for s in longest), 3)
    elif long_ctx_fa:
        fa_max_kv = max(int(s["kv_len"]) for s in long_ctx_fa)
        longest = [s for s in long_ctx_fa if int(s["kv_len"]) == fa_max_kv]
        fa_floor_us = round(statistics.median(float(s["time_us"]) for s in longest), 3)
    elif flash_attn_samples:
        fa_max_kv = max(int(s["kv_len"]) for s in flash_attn_samples)
        longest = [s for s in flash_attn_samples if int(s["kv_len"]) == fa_max_kv]
        fa_floor_us = round(statistics.median(float(s["time_us"]) for s in longest), 3)

    small_op_floor_us = round(statistics.median(rms_norm_samples), 3) if rms_norm_samples else None

    return _sanitize_finite(
        {
            "backend": backend or (next(iter(devices_seen)) if devices_seen else current_backend),
            "devices": list(devices_seen.values()),
            "bw_mem_gbps": cpy_bw_median,
            "bw_mem_peak_gbps": cpy_bw_peak,
            "cpy_source": cpy_source,
            "cpy_warning": cpy_warning,
            "min_cpy_working_set_mib": float(min_cpy_working_set_mib),
            "cpy_samples": cpy_samples,
            "cpy_large_count": len(large_cpy),
            "cpy_cache_resident_count": len(small_cpy),
            "mul_mat_samples": mul_mat_samples,
            "eta_q": eta_q_target_batches or eta_q_by_batch,
            "eta_q_all_batches": eta_q_by_batch,
            "eta_q_anchors": eta_q_anchors,
            "flash_attn_samples": flash_attn_samples,
            "flash_attn_long_ctx_floor_us": fa_floor_us,
            "flash_attn_max_kv": fa_max_kv,
            "small_op_floor_us": small_op_floor_us,
            "unsupported_ops": unsupported_ops,
        }
    )


def _parse_bool_flag(val: Any) -> bool | None:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(int(val))
    s = str(val or "").strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    return None


def parse_llama_bench_jsonl(output: str) -> list[dict[str, Any]]:
    """Parse `llama-bench -o json` (JSON array) or `-o jsonl` (JSON lines) output."""
    text = (output or "").strip()
    if not text:
        return []

    raw_rows: list[Any] = []
    # 1. Try single JSON array/object first (`llama-bench -o json`)
    if text.startswith("[") or text.startswith("{"):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                raw_rows = parsed
            elif isinstance(parsed, dict):
                raw_rows = [parsed]
        except json.JSONDecodeError:
            raw_rows = []

    # 2. Fallback: extract JSON array slice if logs preceded it, or parse line-by-line JSONL
    if not raw_rows:
        for line in text.splitlines():
            s = line.strip()
            if not s or not s.startswith("{"):
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    raw_rows.append(obj)
            except json.JSONDecodeError:
                continue

    if not raw_rows:
        lb = text.find("[")
        rb = text.rfind("]")
        if lb != -1 and rb > lb:
            try:
                parsed = json.loads(text[lb : rb + 1])
                if isinstance(parsed, list):
                    raw_rows = parsed
            except json.JSONDecodeError:
                pass

    rows: list[dict[str, Any]] = []
    for item in raw_rows:
        if not isinstance(item, dict):
            continue
        n_prompt = int(item.get("n_prompt") or 0)
        n_gen = int(item.get("n_gen") or 0)
        n_depth = int(item.get("n_depth") or 0)
        if n_prompt > 0 and n_gen == 0:
            phase = "pp"
        elif n_gen > 0 and n_prompt == 0:
            phase = "tg"
        else:
            phase = "pp+tg"

        load_mode = str(item.get("load_mode") or "").strip().lower()
        if not load_mode and "use_mmap" in item and item.get("use_mmap") is not None:
            um = _parse_bool_flag(item.get("use_mmap"))
            if um is not None:
                load_mode = "mmap" if um else "none"
        if not load_mode and "no_mmap" in item and item.get("no_mmap") is not None:
            nm = _parse_bool_flag(item.get("no_mmap"))
            if nm is not None:
                load_mode = "none" if nm else "mmap"
        if not load_mode:
            load_mode = "auto"

        fa_raw = item.get("flash_attn")
        fa_flag = _parse_bool_flag(fa_raw)
        fa_int = int(fa_flag) if fa_flag is not None else 0

        avg_ts = float(item.get("avg_ts") or 0.0)
        stddev_ts = float(item.get("stddev_ts") or 0.0)
        cv_pct = (stddev_ts / avg_ts * 100.0) if avg_ts > 0.0 and math.isfinite(stddev_ts) else 0.0

        rows.append(
            _sanitize_finite(
                {
                    "phase": phase,
                    "backends": str(item.get("backends") or item.get("backend") or ""),
                    "devices": str(item.get("devices") or ""),
                    "gpu_info": str(item.get("gpu_info") or ""),
                    "cpu_info": str(item.get("cpu_info") or ""),
                    "model_filename": str(item.get("model_filename") or ""),
                    "model_type": str(item.get("model_type") or ""),
                    "model_size": int(item.get("model_size") or 0),
                    "n_batch": int(item.get("n_batch") or 0),
                    "n_ubatch": int(item.get("n_ubatch") or 0),
                    "n_threads": int(item.get("n_threads") or 0),
                    "n_gpu_layers": int(item.get("n_gpu_layers") or 0),
                    "flash_attn": fa_int,
                    "type_k": str(item.get("type_k") or ""),
                    "type_v": str(item.get("type_v") or ""),
                    "load_mode": load_mode,
                    "n_prompt": n_prompt,
                    "n_gen": n_gen,
                    "n_depth": n_depth,
                    "avg_ns": int(item.get("avg_ns") or 0),
                    "stddev_ns": int(item.get("stddev_ns") or 0),
                    "avg_ts": round(avg_ts, 4),
                    "stddev_ts": round(stddev_ts, 4),
                    "cv_pct": round(cv_pct, 3),
                    "samples_ts": [float(x) for x in (item.get("samples_ts") or []) if isinstance(x, (int, float))],
                }
            )
        )
    return rows


def _is_known_ggml_device(dev: str) -> bool:
    if not _BACKEND_DEVICE_RE.fullmatch(dev):
        return False
    up = dev.upper()
    return any(up.startswith(pfx) for pfx in _KNOWN_GGML_PREFIXES)


def discover_backend_devices(
    *,
    test_backend_ops_bin: str | None = None,
    llama_bench_bin: str | None = None,
    host_info: Mapping[str, Any] | None = None,
    cmd_runner: Callable[..., Any] | None = None,
    which_fn: Callable[[str], str | None] | None = None,
    system_name: str | None = None,
) -> list[str]:
    """Discover ggml backend device names (e.g. CUDA0, Vulkan0, ROCm0, MTL0, CPU)."""
    devices: list[str] = []
    which = which_fn or shutil.which

    # 1. Try `--list-devices` via llama-bench / llama-cli when available
    list_bin = llama_bench_bin or which("llama-cli")
    if list_bin and (cmd_runner is not None or Path(list_bin).is_file()):
        rc, out, err = _invoke_cmd([list_bin, "--list-devices"], cmd_runner=cmd_runner, timeout=10.0)
        in_avail_section = False
        _log_noise = {"available", "warn", "warning", "error", "info", "debug", "note", "build", "main"}
        for line in f"{out}\n{err}".splitlines():
            stripped = line.strip()
            if re.match(r"^Available devices\s*:\s*$", stripped, re.IGNORECASE):
                in_avail_section = True
                continue
            m = re.match(r"^\s*([A-Za-z0-9][A-Za-z0-9_.:-]*)\s*:\s+.+$", line)
            if not m:
                if in_avail_section and not stripped:
                    in_avail_section = False
                continue
            dev = m.group(1).strip()
            low_dev = dev.lower()
            if low_dev in _log_noise or low_dev.startswith("ggml_"):
                continue
            is_indented = line[:1].isspace()
            if _is_known_ggml_device(dev) or (in_avail_section and is_indented):
                if dev not in devices:
                    devices.append(dev)

    # 2. Try `test-backend-ops support -o CPY` if no GPU device discovered yet
    if test_backend_ops_bin and not [d for d in devices if not d.upper().startswith("CPU")]:
        if cmd_runner is not None or Path(test_backend_ops_bin).is_file():
            rc_s, out_s, err_s = _invoke_cmd(
                [test_backend_ops_bin, "support", "-o", "CPY"],
                cmd_runner=cmd_runner,
                timeout=10.0,
            )
            for line in f"{out_s}\n{err_s}".splitlines():
                m_bk = _BACKEND_HEADER_RE.match(line.strip())
                if m_bk:
                    dev = m_bk.group(1).strip().rstrip(":")
                    if _BACKEND_DEVICE_RE.fullmatch(dev) and dev not in devices:
                        devices.append(dev)
                m_err = re.search(r"devices:\s*([^)]+)\)", line, re.IGNORECASE)
                if m_err:
                    for tok in m_err.group(1).split(","):
                        dev = tok.strip()
                        if _is_known_ggml_device(dev) and dev not in devices:
                            devices.append(dev)

    # 3. Fallback: infer from Tier-A host_info
    if not devices and host_info:
        bk = host_info.get("backends_detected") or {}
        if bk.get("cuda"):
            devices.append("CUDA0")
        if bk.get("rocm"):
            devices.append("ROCm0")
        if bk.get("vulkan") or bk.get("vulkan_radv"):
            devices.append("Vulkan0")
        if bk.get("metal"):
            devices.append("MTL0")
        for g in host_info.get("gpus") or []:
            v = str(g.get("vendor") or "").lower()
            if v == "nvidia" and "CUDA0" not in devices:
                devices.append("CUDA0")
            elif v == "amd" and "Vulkan0" not in devices and "ROCm0" not in devices:
                devices.append("Vulkan0")
            elif v == "apple" and "MTL0" not in devices:
                devices.append("MTL0")

    if not devices:
        sys_name = (system_name or platform.system()).strip().lower()
        if sys_name == "darwin":
            devices.append("MTL0")

    if "CPU" not in devices:
        devices.append("CPU")
    return devices


def _resolve_binary(
    explicit: str | Path | None,
    names: Sequence[str],
    *,
    which_fn: Callable[[str], str | None],
) -> str | None:
    if explicit is not None:
        s = str(explicit).strip()
        if not s:
            return None
        p = Path(s)
        if p.is_dir():
            for nm in names:
                cand = p / nm
                if cand.is_file():
                    return str(cand)
                cand_bin = p / "bin" / nm
                if cand_bin.is_file():
                    return str(cand_bin)
            return str(p / names[0])
        return s
    for nm in names:
        hit = which_fn(nm)
        if hit:
            return hit
    return None


def _build_os_recommendations(
    host_info: Mapping[str, Any],
    system_name: str,
    nvml_telemetry: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, str]]:
    """Build read-only advisory OS/GRUB/sysctl recommendations (never auto-written)."""
    recs: list[dict[str, str]] = []
    ram_mib = int(host_info.get("ram_total_mib") or 0)
    ttm = host_info.get("ttm") or {}
    if ttm.get("below_half_ram") or ttm.get("pages_limit_default") or ttm.get("pages_limit_pages") == 0:
        rec_pages = int(ttm.get("recommended_pages_limit") or max(1, int(ram_mib * 0.85 * 256)))
        rec_gtt = int(ttm.get("recommended_gttsize_mib") or int(ram_mib * 0.85))
        recs.append(
            {
                "scope": "amd_uma_ttm",
                "action": "advisory_only",
                "command": (
                    f"GRUB_CMDLINE_LINUX=\"... ttm.pages_limit={rec_pages} ttm.page_pool_size={rec_pages}\" "
                    f"# legacy kernel: amdgpu.gttsize={rec_gtt}"
                ),
                "reason": "Linux TTM pages_limit caps AMD UMA GPU allocation (~50% RAM when 0 or <50% RAM).",
            }
        )
    sw_used = host_info.get("swap_used_mib")
    if sw_used is not None and int(sw_used) > 0:
        if is_windows_system(system_name):
            recs.append(
                {
                    "scope": "windows_pagefile_pressure",
                    "action": "advisory_only",
                    "command": windows_swap_fix_guidance(),
                    "reason": "Committed memory exceeds physical RAM, forcing Windows pagefile I/O during A/B runs.",
                }
            )
        else:
            recs.append(
                {
                    "scope": "linux_swap",
                    "action": "advisory_only",
                    "command": "sudo swapoff -a && sudo swapon -a",
                    "reason": "Non-zero host swap risks page-fault latency spikes during A/B runs.",
                }
            )
    if system_name == "darwin":
        wired_rec = int(ram_mib * 0.80) if ram_mib > 0 else 0
        if wired_rec > 0:
            recs.append(
                {
                    "scope": "apple_metal_wired_limit",
                    "action": "advisory_only",
                    "command": f"sudo sysctl iogpu.wired_limit_mb={wired_rec}",
                    "reason": "Optional Apple Silicon Metal wired memory ceiling (never auto-applied).",
                }
            )
    nv_by_idx = {int(n.get("device_index", i)): n for i, n in enumerate(nvml_telemetry)}
    for idx, gpu in enumerate(host_info.get("gpus") or []):
        if str(gpu.get("vendor") or "").lower() != "nvidia":
            continue
        merged_nv = {**gpu, **nv_by_idx.get(idx, {})}
        if merged_nv.get("pstate") is not None and int(merged_nv["pstate"]) >= 2:
            recs.append(
                {
                    "scope": f"nvidia_gpu{idx}_pstate",
                    "action": "advisory_only",
                    "command": f"nvidia-smi -i {idx} --query-gpu=pstate,clocks.mem,clocks.max.mem --format=csv",
                    "reason": f"GPU {idx} observed in {merged_nv.get('pstate_label') or 'P2+'}; check CUDA Force P2 State.",
                }
            )
        if merged_nv.get("rebar_enabled") is False:
            recs.append(
                {
                    "scope": f"nvidia_gpu{idx}_rebar",
                    "action": "advisory_only",
                    "command": "Enable Above 4G Decoding + Resizable BAR in BIOS/UEFI",
                    "reason": f"BAR1 aperture is {merged_nv.get('bar1_total_mib')} MiB (<= 512 MiB legacy window).",
                }
            )
    return recs


def _compare_mmap_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    none_rows = [r for r in rows if str(r.get("load_mode")) == "none"]
    mmap_rows = [r for r in rows if str(r.get("load_mode")) == "mmap"]
    if not none_rows or not mmap_rows:
        return None

    def _phase_med(sub: Sequence[Mapping[str, Any]], phase: str) -> float | None:
        vals = [float(r["avg_ts"]) for r in sub if r.get("phase") == phase and float(r.get("avg_ts") or 0.0) > 0.0]
        return round(statistics.median(vals), 3) if vals else None

    none_tg = _phase_med(none_rows, "tg")
    mmap_tg = _phase_med(mmap_rows, "tg")
    none_pp = _phase_med(none_rows, "pp")
    mmap_pp = _phase_med(mmap_rows, "pp")
    tg_delta_pct = (
        round((none_tg - mmap_tg) / mmap_tg * 100.0, 2)
        if (none_tg is not None and mmap_tg is not None and mmap_tg > 0.0)
        else None
    )
    pp_delta_pct = (
        round((none_pp - mmap_pp) / mmap_pp * 100.0, 2)
        if (none_pp is not None and mmap_pp is not None and mmap_pp > 0.0)
        else None
    )
    winner = "none" if (tg_delta_pct is not None and tg_delta_pct > 1.0) else ("mmap" if (tg_delta_pct is not None and tg_delta_pct < -1.0) else "tie")
    return {
        "none_tg_tps": none_tg,
        "mmap_tg_tps": mmap_tg,
        "tg_delta_pct": tg_delta_pct,
        "none_pp_tps": none_pp,
        "mmap_pp_tps": mmap_pp,
        "pp_delta_pct": pp_delta_pct,
        "recommended_load_mode": winner,
    }


def _compare_backend_binaries(
    rows_a: Sequence[Mapping[str, Any]],
    rows_b: Sequence[Mapping[str, Any]],
    label_a: str,
    label_b: str,
) -> dict[str, Any] | None:
    if not rows_a or not rows_b:
        return None

    def _med_phase(rows: Sequence[Mapping[str, Any]], phase: str) -> float | None:
        vals = [float(r["avg_ts"]) for r in rows if r.get("phase") == phase and float(r.get("avg_ts") or 0.0) > 0.0]
        return round(statistics.median(vals), 3) if vals else None

    a_tg = _med_phase(rows_a, "tg")
    b_tg = _med_phase(rows_b, "tg")
    a_pp = _med_phase(rows_a, "pp")
    b_pp = _med_phase(rows_b, "pp")

    tg_winner = label_a if (a_tg is not None and (b_tg is None or a_tg >= b_tg)) else (label_b if b_tg is not None else None)
    pp_winner = label_a if (a_pp is not None and (b_pp is None or a_pp >= b_pp)) else (label_b if b_pp is not None else None)
    return {
        "arm_a": label_a,
        "arm_b": label_b,
        f"{label_a}_tg_tps": a_tg,
        f"{label_b}_tg_tps": b_tg,
        f"{label_a}_pp_tps": a_pp,
        f"{label_b}_pp_tps": b_pp,
        "tg_winner": tg_winner,
        "pp_winner": pp_winner,
    }


def _run_aa_determinism_check(
    bench_bin: str,
    model_path: str,
    *,
    aa_repeats: int,
    cmd_runner: Callable[..., Any] | None,
    timeout_s: float,
) -> dict[str, Any] | None:
    reps = max(2, int(aa_repeats))
    cmd = [bench_bin, "-m", str(model_path), "-fa", "1", "-p", "0", "-n", "128", "-r", "3", "-o", "json"]
    run_tps: list[float] = []
    for _ in range(reps):
        rc, out, _ = _invoke_cmd(cmd, cmd_runner=cmd_runner, timeout=timeout_s)
        if rc != 0:
            continue
        parsed = parse_llama_bench_jsonl(out)
        tg_rows = [r for r in parsed if r.get("phase") == "tg" and float(r.get("avg_ts") or 0.0) > 0.0]
        if not tg_rows:
            tg_rows = [r for r in parsed if float(r.get("avg_ts") or 0.0) > 0.0]
        if tg_rows:
            run_tps.append(float(tg_rows[0]["avg_ts"]))

    if len(run_tps) < 2:
        return None
    mean_ts = sum(run_tps) / float(len(run_tps))
    spread_pct = (max(run_tps) - min(run_tps)) / max(1e-9, mean_ts) * 100.0
    stdev_ts = statistics.stdev(run_tps) if len(run_tps) >= 2 else 0.0
    cv_pct = stdev_ts / max(1e-9, mean_ts) * 100.0
    return {
        "repeats": len(run_tps),
        "values_tps": [round(v, 3) for v in run_tps],
        "mean_tps": round(mean_ts, 3),
        "aa_delta_pct": round(spread_pct, 3),
        "aa_cv_pct": round(cv_pct, 3),
        "self_consistent": bool(spread_pct <= 5.0),
    }


def run_tier_b_probe(
    *,
    test_backend_ops_bin: str | Path | None = None,
    llama_bench_bin: str | Path | Sequence[str | Path] | None = None,
    compare_llama_bench_bin: str | Path | None = None,
    build_dirs: Sequence[str | Path] | None = None,
    model_path: str | Path | None = None,
    backend: str | Sequence[str] | None = None,
    out_path: str | Path | None = None,
    min_cpy_working_set_mib: float = 64.0,
    compare_mmap: bool = True,
    aa_repeats: int = 2,
    timeout_s: float = 120.0,
    cmd_runner: Callable[..., Any] | None = None,
    which_fn: Callable[[str], str | None] | None = None,
    host_info: dict[str, Any] | None = None,
    drm_root: str | Path | None = None,
    ttm_root: str | Path | None = None,
    proc_root: str | Path | None = None,
    system_name: str | None = None,
    nvml_probe_fn: Callable[[int], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run Tier-A hardware facts + Tier-B engine-native microprobes and build silicon_profile_v4.json."""
    which = which_fn or shutil.which
    sys_name = (system_name or platform.system()).strip().lower()

    # 1. Tier-A Host Hardware + NVML read-only telemetry
    if host_info is None:
        tier_a_host = detect_host_hardware(
            bench_mem=False,
            drm_root=drm_root,
            ttm_root=ttm_root,
            proc_root=proc_root,
            cmd_runner=cmd_runner,
            which_fn=which,
            system_name=system_name,
            nvml_probe_fn=nvml_probe_fn,
        )
    else:
        tier_a_host = dict(host_info)

    nvml_telemetry: list[dict[str, Any]] = []
    gpus = list(tier_a_host.get("gpus") or [])
    for idx, gpu in enumerate(gpus):
        if str(gpu.get("vendor") or "").lower() == "nvidia":
            if nvml_probe_fn is not None:
                try:
                    nv_res = dict(nvml_probe_fn(idx) or {})
                except Exception:
                    nv_res = {"available": False, "device_index": idx}
            elif host_info is None and cmd_runner is None and which_fn is None:
                nv_res = probe_nvml_device_telemetry(idx)
            else:
                nv_res = {
                    "available": gpu.get("pstate") is not None or gpu.get("memory_temp_c") is not None or gpu.get("rebar_enabled") is not None,
                    "device_index": idx,
                    "memory_temp_c": gpu.get("memory_temp_c"),
                    "pstate": gpu.get("pstate"),
                    "pstate_label": gpu.get("pstate_label"),
                    "bar1_total_mib": gpu.get("bar1_total_mib"),
                    "rebar_enabled": gpu.get("rebar_enabled"),
                }
            nvml_telemetry.append(nv_res)

    # 2. Discover Tier-B binaries (test-backend-ops + llama-bench + optional 2nd build dir)
    primary_bench_arg: str | Path | None = None
    secondary_bench_arg: str | Path | None = compare_llama_bench_bin
    if isinstance(llama_bench_bin, (list, tuple)):
        if len(llama_bench_bin) >= 1:
            primary_bench_arg = llama_bench_bin[0]
        if len(llama_bench_bin) >= 2 and secondary_bench_arg is None:
            secondary_bench_arg = llama_bench_bin[1]
    else:
        primary_bench_arg = llama_bench_bin

    if build_dirs:
        bdirs = list(build_dirs)
        if bdirs and test_backend_ops_bin is None:
            test_backend_ops_bin = bdirs[0]
        if bdirs and primary_bench_arg is None:
            primary_bench_arg = bdirs[0]
        if len(bdirs) >= 2 and secondary_bench_arg is None:
            secondary_bench_arg = bdirs[1]

    tbo_bin = _resolve_binary(test_backend_ops_bin, ("test-backend-ops", "test-backend-ops.exe"), which_fn=which)
    lb_bin = _resolve_binary(primary_bench_arg, ("llama-bench", "llama-bench.exe"), which_fn=which)
    lb_bin_2 = _resolve_binary(secondary_bench_arg, ("llama-bench", "llama-bench.exe"), which_fn=which)

    # 3. Resolve backend devices to probe
    if backend is None or (isinstance(backend, str) and backend.strip().lower() in ("", "auto")):
        target_devices = discover_backend_devices(
            test_backend_ops_bin=tbo_bin,
            llama_bench_bin=lb_bin,
            host_info=tier_a_host,
            cmd_runner=cmd_runner,
            which_fn=which,
            system_name=sys_name,
        )
    elif isinstance(backend, str):
        target_devices = [tok.strip() for tok in backend.split(",") if tok.strip()]
        if not target_devices:
            raise ValueError(f"Invalid backend device specification: {backend!r}")
    else:
        target_devices = [str(tok).strip() for tok in backend if str(tok).strip()]
        if not target_devices:
            raise ValueError("backend device list cannot be empty")

    for dev_tok in target_devices:
        if not _BACKEND_DEVICE_RE.fullmatch(dev_tok):
            raise ValueError(
                f"Invalid backend device token {dev_tok!r}; must match ^[A-Za-z0-9][A-Za-z0-9_.:-]*$"
            )

    # 4. Execute `test-backend-ops perf` per target device
    backend_reports: dict[str, dict[str, Any]] = {}
    commands_executed: list[str] = []
    if tbo_bin:
        for dev in target_devices:
            cmd_cpy = [tbo_bin, "perf", "-b", dev, "-o", "CPY"]
            rc_cpy, out_cpy, _ = _invoke_cmd(
                cmd_cpy,
                cmd_runner=cmd_runner,
                timeout=timeout_s,
            )
            commands_executed.append(shlex.join(cmd_cpy))
            cpy_parsed = parse_test_backend_ops_perf(
                out_cpy if rc_cpy == 0 else "",
                backend=dev,
                min_cpy_working_set_mib=min_cpy_working_set_mib,
            )
            peak_bw = cpy_parsed.get("bw_mem_gbps")

            cmd_mm = [tbo_bin, "perf", "-b", dev, "-o", "MUL_MAT"]
            rc_mm, out_mm, _ = _invoke_cmd(
                cmd_mm,
                cmd_runner=cmd_runner,
                timeout=timeout_s,
            )
            commands_executed.append(shlex.join(cmd_mm))
            mm_parsed = parse_test_backend_ops_perf(
                out_mm if rc_mm == 0 else "",
                backend=dev,
                min_cpy_working_set_mib=min_cpy_working_set_mib,
                peak_bw_gbps=peak_bw,
            )

            cmd_fa = [tbo_bin, "perf", "-b", dev, "-o", "FLASH_ATTN_EXT"]
            rc_fa, out_fa, _ = _invoke_cmd(
                cmd_fa,
                cmd_runner=cmd_runner,
                timeout=timeout_s,
            )
            commands_executed.append(shlex.join(cmd_fa))
            fa_parsed = parse_test_backend_ops_perf(
                out_fa if rc_fa == 0 else "",
                backend=dev,
                min_cpy_working_set_mib=min_cpy_working_set_mib,
                peak_bw_gbps=peak_bw,
            )

            merged = {
                "backend": dev,
                "devices": cpy_parsed["devices"] or mm_parsed["devices"] or fa_parsed["devices"],
                "bw_mem_gbps": peak_bw,
                "bw_mem_peak_gbps": cpy_parsed.get("bw_mem_peak_gbps"),
                "cpy_source": cpy_parsed.get("cpy_source"),
                "cpy_warning": cpy_parsed.get("cpy_warning"),
                "cpy_large_count": cpy_parsed.get("cpy_large_count", 0),
                "cpy_cache_resident_count": cpy_parsed.get("cpy_cache_resident_count", 0),
                "eta_q": mm_parsed.get("eta_q") or {},
                "eta_q_all_batches": mm_parsed.get("eta_q_all_batches") or {},
                "eta_q_anchors": mm_parsed.get("eta_q_anchors") or [],
                "mul_mat_count": len(mm_parsed.get("mul_mat_samples") or []),
                "flash_attn_long_ctx_floor_us": fa_parsed.get("flash_attn_long_ctx_floor_us"),
                "flash_attn_max_kv": fa_parsed.get("flash_attn_max_kv", 0),
                "flash_attn_count": len(fa_parsed.get("flash_attn_samples") or []),
                "small_op_floor_us": (
                    fa_parsed.get("small_op_floor_us")
                    or mm_parsed.get("small_op_floor_us")
                    or cpy_parsed.get("small_op_floor_us")
                ),
            }
            if (
                merged["bw_mem_gbps"] is not None
                or merged["eta_q_anchors"]
                or merged["flash_attn_long_ctx_floor_us"] is not None
            ):
                backend_reports[dev] = merged

    # 5. Execute optional `llama-bench` (`-mmp 0` vs `-mmp 1` with `-fa 1`, matched A/B, A/A check)
    llama_bench_rows: list[dict[str, Any]] = []
    llama_bench_rows_b: list[dict[str, Any]] = []
    mmap_comparison: dict[str, Any] | None = None
    backend_ab_comparison: dict[str, Any] | None = None
    aa_determinism: dict[str, Any] | None = None

    if lb_bin and model_path:
        def _run_bench_arm(bin_path: str, dest_rows: list[dict[str, Any]]) -> None:
            if compare_mmap:
                for mmp_flag in ("0", "1"):
                    cmd_mmp = [
                        bin_path,
                        "-m",
                        str(model_path),
                        "-mmp",
                        mmp_flag,
                        "-fa",
                        "1",
                        "-p",
                        "512",
                        "-n",
                        "128",
                        "-r",
                        "3",
                        "-o",
                        "json",
                    ]
                    rc_lb, out_lb, _ = _invoke_cmd(cmd_mmp, cmd_runner=cmd_runner, timeout=timeout_s)
                    commands_executed.append(shlex.join(cmd_mmp))
                    if rc_lb == 0 and out_lb:
                        for row in parse_llama_bench_jsonl(out_lb):
                            if row not in dest_rows:
                                dest_rows.append(row)
            else:
                cmd_lb = [bin_path, "-m", str(model_path), "-fa", "1", "-p", "512", "-n", "128", "-r", "3", "-o", "json"]
                rc_lb, out_lb, _ = _invoke_cmd(cmd_lb, cmd_runner=cmd_runner, timeout=timeout_s)
                commands_executed.append(shlex.join(cmd_lb))
                if rc_lb == 0 and out_lb:
                    dest_rows.extend(parse_llama_bench_jsonl(out_lb))

        _run_bench_arm(lb_bin, llama_bench_rows)
        mmap_comparison = _compare_mmap_rows(llama_bench_rows)
        aa_determinism = _run_aa_determinism_check(
            lb_bin,
            str(model_path),
            aa_repeats=aa_repeats,
            cmd_runner=cmd_runner,
            timeout_s=timeout_s,
        )

        if lb_bin_2:
            _run_bench_arm(lb_bin_2, llama_bench_rows_b)

            def _infer_label(rows: Sequence[Mapping[str, Any]], bin_p: str, default_lbl: str) -> str:
                if rows and rows[0].get("backends"):
                    return str(rows[0]["backends"])
                low = bin_p.lower()
                if "vulkan" in low or "vk" in low:
                    return "Vulkan"
                if "hip" in low or "rocm" in low:
                    return "HIP"
                if "cuda" in low:
                    return "CUDA"
                return default_lbl

            lbl_a = _infer_label(llama_bench_rows, lb_bin, "build_a")
            lbl_b = _infer_label(llama_bench_rows_b, lb_bin_2, "build_b")
            if lbl_a == lbl_b:
                lbl_a = f"{lbl_a}_A"
                lbl_b = f"{lbl_b}_B"
            backend_ab_comparison = _compare_backend_binaries(llama_bench_rows, llama_bench_rows_b, lbl_a, lbl_b)

    # 6. Select primary GPU / CPU measured metrics and build provenance-tagged silicon_profile_v4.json
    gpu_devs = [d for d in backend_reports if not d.upper().startswith("CPU")]
    primary_gpu_dev = gpu_devs[0] if gpu_devs else None
    primary_gpu_rep = backend_reports.get(primary_gpu_dev) if primary_gpu_dev else None
    cpu_rep = backend_reports.get("CPU")

    gpu_bw_meas = primary_gpu_rep.get("bw_mem_gbps") if primary_gpu_rep else None
    cpu_bw_meas = cpu_rep.get("bw_mem_gbps") if cpu_rep else None
    gpu_bw_cache_only = bool(primary_gpu_rep and primary_gpu_rep.get("cpy_source") == "small_cpy_fallback_cache_warning")
    cpu_bw_cache_only = bool(cpu_rep and cpu_rep.get("cpy_source") == "small_cpy_fallback_cache_warning")
    eta_anchors_meas = (primary_gpu_rep.get("eta_q_anchors") if primary_gpu_rep else None) or (
        cpu_rep.get("eta_q_anchors") if cpu_rep else []
    )
    eta_map_meas = (primary_gpu_rep.get("eta_q") if primary_gpu_rep else None) or (
        cpu_rep.get("eta_q") if cpu_rep else {}
    )
    fa_floor_meas = (primary_gpu_rep.get("flash_attn_long_ctx_floor_us") if primary_gpu_rep else None) or (
        cpu_rep.get("flash_attn_long_ctx_floor_us") if cpu_rep else None
    )
    fa_max_kv_meas = (
        primary_gpu_rep.get("flash_attn_max_kv")
        if (primary_gpu_rep and primary_gpu_rep.get("flash_attn_long_ctx_floor_us") is not None)
        else (cpu_rep.get("flash_attn_max_kv") if cpu_rep else 0)
    )
    small_op_floor_meas = (primary_gpu_rep.get("small_op_floor_us") if primary_gpu_rep else None) or (
        cpu_rep.get("small_op_floor_us") if cpu_rep else None
    )

    has_non_cache_bw = (gpu_bw_meas is not None and not gpu_bw_cache_only) or (
        cpu_bw_meas is not None and not cpu_bw_cache_only
    )
    has_tier_b_meas = bool(
        has_non_cache_bw
        or eta_anchors_meas
        or fa_floor_meas is not None
        or small_op_floor_meas is not None
        or llama_bench_rows
    )
    has_any_tier_b_data = bool(has_tier_b_meas or gpu_bw_meas is not None or cpu_bw_meas is not None)
    tier_b_status = (
        "MEASURED"
        if has_tier_b_meas
        else ("PRIOR_CACHE_ONLY" if has_any_tier_b_data else "UNAVAILABLE_NO_BINARIES")
    )
    top_provenance = "MEASURED" if has_tier_b_meas else ("PRIOR" if has_any_tier_b_data else "UNKNOWN")

    ram_total_mib = int(tier_a_host.get("ram_total_mib") or 0)
    ram_avail_mib = int(tier_a_host.get("ram_available_mib") or 0)
    phys_cores = int(tier_a_host.get("physical_cores") or 1)
    logical_cpus = int(tier_a_host.get("logical_cpus") or phys_cores)

    primary_gpu_a = gpus[0] if gpus else {}
    has_gpu = bool(gpus) or bool(primary_gpu_dev)
    is_uma = bool(primary_gpu_a.get("is_uma", False))
    vram_total_mib = primary_gpu_a.get("vram_total_mib")
    vram_free_mib = primary_gpu_a.get("vram_free_mib")
    gtt_total_mib = primary_gpu_a.get("gtt_total_mib")
    gtt_free_mib = primary_gpu_a.get("gtt_free_mib")
    gpu_arch = str(primary_gpu_a.get("arch") or "")
    if not gpu_arch and primary_gpu_dev:
        dl = primary_gpu_dev.lower()
        if "vulkan" in dl:
            gpu_arch = "vulkan"
        elif "rocm" in dl or "hip" in dl:
            gpu_arch = "gfx"
        elif "mtl" in dl or "metal" in dl:
            gpu_arch = "apple_metal_uma"
        elif "cuda" in dl:
            gpu_arch = "cuda"

    nv0 = nvml_telemetry[0] if nvml_telemetry else {}

    # Strict provenance-tagged `facts` tree
    eta_facts: dict[str, dict[str, Any]] = {}
    for q_name, b_map in sorted(eta_map_meas.items()):
        eta_facts[q_name] = {}
        for b_key, eta_val in sorted(b_map.items(), key=lambda x: int(x[0])):
            eta_facts[q_name][b_key] = make_fact(
                eta_val,
                unit="ratio",
                prov="MEAS",
                tier="B",
                method="test-backend-ops perf MUL_MAT",
                device=primary_gpu_dev or ("CPU" if cpu_rep else None),
            )

    def _bw_prov_and_method(dev_label: str, bw_val: Any, is_cache_only: bool) -> tuple[str, str | None, str]:
        if bw_val is None:
            return "UNKNOWN", None, ""
        if is_cache_only:
            return (
                "PRIOR",
                "B",
                f"test-backend-ops perf -b {dev_label} -o CPY (<= {min_cpy_working_set_mib:.0f} MiB cache-resident fallback; downgraded from MEAS)",
            )
        return (
            "MEAS",
            "B",
            f"test-backend-ops perf -b {dev_label} -o CPY (>{min_cpy_working_set_mib:.0f} MiB)",
        )

    cpu_bw_prov, cpu_bw_tier, cpu_bw_method = _bw_prov_and_method("CPU", cpu_bw_meas, cpu_bw_cache_only)
    gpu_bw_prov, gpu_bw_tier, gpu_bw_method = _bw_prov_and_method(
        str(primary_gpu_dev or "GPU"), gpu_bw_meas, gpu_bw_cache_only
    )

    facts: dict[str, Any] = {
        "cpu_ram_total_mib": make_fact(
            ram_total_mib if ram_total_mib > 0 else None,
            unit="MiB",
            prov="MEAS" if ram_total_mib > 0 else "UNKNOWN",
            tier="A" if ram_total_mib > 0 else None,
            method="/proc/meminfo or sysctl",
        ),
        "cpu_mem_bw_gbps": make_fact(
            cpu_bw_meas,
            unit="GB/s",
            prov=cpu_bw_prov,
            tier=cpu_bw_tier,
            method=cpu_bw_method,
            device="CPU" if cpu_bw_meas is not None else None,
        ),
        "gpu_vram_total_mib": make_fact(
            vram_total_mib,
            unit="MiB",
            prov="MEAS" if vram_total_mib is not None else "UNKNOWN",
            tier="A" if vram_total_mib is not None else None,
            method="Tier-A GPU sysfs/NVML/sysctl",
        ),
        "gpu_mem_bw_gbps": make_fact(
            gpu_bw_meas,
            unit="GB/s",
            prov=gpu_bw_prov,
            tier=gpu_bw_tier,
            method=gpu_bw_method,
            device=primary_gpu_dev,
        ),
        "eta_q": eta_facts,
        "flash_attn_long_ctx_floor_us": make_fact(
            fa_floor_meas,
            unit="us",
            prov="MEAS" if fa_floor_meas is not None else "UNKNOWN",
            tier="B" if fa_floor_meas is not None else None,
            method="test-backend-ops perf -o FLASH_ATTN_EXT" if fa_floor_meas is not None else "",
            device=primary_gpu_dev or ("CPU" if cpu_rep else None),
        ),
        "llama_bench_mmap_delta": make_fact(
            mmap_comparison,
            unit="%",
            prov="MEAS" if mmap_comparison is not None else "UNKNOWN",
            tier="B" if mmap_comparison is not None else None,
            method="llama-bench -mmp 0 vs -mmp 1" if mmap_comparison is not None else "",
        ),
        "backend_ab": make_fact(
            backend_ab_comparison,
            unit="tok/s",
            prov="MEAS" if backend_ab_comparison is not None else "UNKNOWN",
            tier="B" if backend_ab_comparison is not None else None,
            method="llama-bench dual-build comparison" if backend_ab_comparison is not None else "",
        ),
        "aa_self_determinism": make_fact(
            aa_determinism,
            unit="pct",
            prov="MEAS" if aa_determinism is not None else "UNKNOWN",
            tier="B" if aa_determinism is not None else None,
            method="llama-bench repeated same-binary A/A" if aa_determinism is not None else "",
        ),
        "nvml_memory_temp_c": make_fact(
            nv0.get("memory_temp_c"),
            unit="C",
            prov="MEAS" if nv0.get("memory_temp_c") is not None else "UNKNOWN",
            tier="A" if nv0.get("memory_temp_c") is not None else None,
            method="NVML_FI_DEV_MEMORY_TEMP (82)" if nv0.get("memory_temp_c") is not None else "",
        ),
        "nvml_pstate": make_fact(
            nv0.get("pstate_label"),
            unit="",
            prov="MEAS" if nv0.get("pstate_label") is not None else "UNKNOWN",
            tier="A" if nv0.get("pstate_label") is not None else None,
            method="nvmlDeviceGetPerformanceState" if nv0.get("pstate_label") is not None else "",
        ),
        "nvml_rebar_enabled": make_fact(
            nv0.get("rebar_enabled"),
            unit="bool",
            prov="MEAS" if nv0.get("rebar_enabled") is not None else "UNKNOWN",
            tier="A" if nv0.get("rebar_enabled") is not None else None,
            method="nvmlDeviceGetBAR1MemoryInfo" if nv0.get("rebar_enabled") is not None else "",
        ),
        "backends": {
            dev_name: {
                "bw_mem_gbps": (lambda _p, _t, _m: make_fact(
                    rep.get("bw_mem_gbps"),
                    unit="GB/s",
                    prov=_p,
                    tier=_t,
                    method=_m,
                    device=dev_name,
                ))(
                    *_bw_prov_and_method(
                        dev_name,
                        rep.get("bw_mem_gbps"),
                        rep.get("cpy_source") == "small_cpy_fallback_cache_warning",
                    )
                ),
                "flash_attn_long_ctx_floor_us": make_fact(
                    rep.get("flash_attn_long_ctx_floor_us"),
                    unit="us",
                    prov="MEAS" if rep.get("flash_attn_long_ctx_floor_us") is not None else "UNKNOWN",
                    tier="B" if rep.get("flash_attn_long_ctx_floor_us") is not None else None,
                    method=f"test-backend-ops perf -b {dev_name} -o FLASH_ATTN_EXT" if rep.get("flash_attn_long_ctx_floor_us") is not None else "",
                    device=dev_name,
                ),
            }
            for dev_name, rep in backend_reports.items()
        },
    }

    recs = _build_os_recommendations(tier_a_host, sys_name, nvml_telemetry=nvml_telemetry)
    os_warnings = list(tier_a_host.get("os_warnings") or [])
    if primary_gpu_rep and primary_gpu_rep.get("cpy_warning"):
        os_warnings.append(str(primary_gpu_rep["cpy_warning"]))
    if cpu_rep and cpu_rep.get("cpy_warning"):
        c_warn = str(cpu_rep["cpy_warning"])
        if c_warn not in os_warnings:
            os_warnings.append(c_warn)

    # Compatibility fields for `model_fit.py`, `autopilot.py`, `dag_solver.py`, `validate_silicon_profile`
    eff_cpu_bw = float(cpu_bw_meas) if cpu_bw_meas is not None else None
    eff_gpu_bw = float(gpu_bw_meas) if gpu_bw_meas is not None else None
    raw_swap_mib = tier_a_host.get("swap_used_mib")
    gpu_name_str = str(
        primary_gpu_a.get("name")
        or (
            (primary_gpu_rep.get("devices") or [{}])[0].get("description")
            if primary_gpu_rep and primary_gpu_rep.get("devices")
            else ("None (CPU-only)" if not has_gpu else f"Tier-B {primary_gpu_dev}")
        )
    )

    def _strip_gpu_uuids_from_list(items: Any) -> list[Any]:
        if not isinstance(items, list):
            return []
        cleaned: list[Any] = []
        for entry in items:
            if isinstance(entry, Mapping):
                cleaned.append({k: v for k, v in entry.items() if str(k).lower() != "uuid"})
            else:
                cleaned.append(entry)
        return cleaned

    def _sanitize_host_path_token(tok: str) -> str:
        s = str(tok)
        if not s:
            return s
        if "/" in s or "\\" in s or s.startswith("~"):
            return Path(s.replace("\\", "/")).name or s
        return s

    def _sanitize_command_for_report(cmd_str: str) -> str:
        try:
            toks = shlex.split(cmd_str)
        except ValueError:
            toks = cmd_str.split()
        if not toks:
            return ""
        out_toks: list[str] = []
        expect_path_val = False
        for i, tok in enumerate(toks):
            if i == 0 or expect_path_val:
                out_toks.append(_sanitize_host_path_token(tok))
                expect_path_val = False
            elif tok in ("-m", "--model", "-o", "--out") and i + 1 < len(toks):
                out_toks.append(tok)
                expect_path_val = tok in ("-m", "--model")
            elif tok.startswith(("/", "~")) or re.match(r"^[A-Za-z]:\\", tok):
                out_toks.append(_sanitize_host_path_token(tok))
            else:
                out_toks.append(tok)
        return shlex.join(out_toks)

    sanitized_tier_a_host = dict(tier_a_host)
    if isinstance(sanitized_tier_a_host.get("gpus"), list):
        sanitized_tier_a_host["gpus"] = _strip_gpu_uuids_from_list(sanitized_tier_a_host["gpus"])
    sanitized_nvml_telemetry = _strip_gpu_uuids_from_list(nvml_telemetry)
    sanitized_commands = [_sanitize_command_for_report(c) for c in commands_executed]

    profile_v4: dict[str, Any] = {
        "schema_version": TIER_B_SCHEMA_VERSION,
        "profile_id": f"tier-b-{primary_gpu_dev or 'cpu'}".lower(),
        "source": "rooflab_tier_b_probe",
        "probe_binary": "test-backend-ops" if tbo_bin else ("llama-bench" if lb_bin else None),
        "provenance": top_provenance,
        "synthetic": False,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu_available": has_gpu,
        "host_meta": {
            "cpu_model": str(tier_a_host.get("cpu_model") or "unknown"),
            "cpu_isa": list(tier_a_host.get("cpu_isa") or []),
            "physical_cores": phys_cores,
            "logical_cpus": logical_cpus,
            "total_ram_mib": ram_total_mib,
            "available_ram_mib": ram_avail_mib,
            "swap_used_mib": int(raw_swap_mib) if raw_swap_mib is not None else None,
        },
        "probe1_cpu_imc": {
            "ok": cpu_bw_meas is not None and not cpu_bw_cache_only,
            "measured": cpu_bw_meas is not None and not cpu_bw_cache_only,
            "provenance": "PRIOR" if cpu_bw_cache_only else ("MEASURED" if cpu_bw_meas is not None else "UNKNOWN"),
            "logical_cpus": logical_cpus,
            "physical_cores": phys_cores,
            "total_ram_mib": ram_total_mib,
            "latency_ladder": [],
            "stream_scaling": (
                [{"threads": phys_cores, "read_gbps": cpu_bw_meas, "copy_gbps": cpu_bw_meas}]
                if cpu_bw_meas is not None
                else []
            ),
            "strided_access": [],
        },
        "derived": {
            "cpu": {
                "physical_cores": phys_cores,
                "logical_cpus": logical_cpus,
                "total_ram_mib": ram_total_mib,
                "avail_ram_mib": ram_avail_mib,
                "peak_copy_gbps": eff_cpu_bw,
                "peak_read_gbps": eff_cpu_bw,
                "loaded_latency": {"ok": False, "provenance": "UNKNOWN"},
            },
            "gpu_mem": (
                {
                    "peak_read_gbps": eff_gpu_bw,
                    "peak_copy_gbps": eff_gpu_bw,
                    "l2_peak_read_gbps": None,
                    "eta_q_anchors": eta_map_meas if eta_map_meas else None,
                    "provenance": (
                        "MEASURED"
                        if ((eff_gpu_bw is not None and not gpu_bw_cache_only) or eta_map_meas)
                        else ("PRIOR" if gpu_bw_cache_only else "UNKNOWN")
                    ),
                }
                if has_gpu
                else None
            ),
            "gpu_control": (
                {
                    "small_op_floor_us": small_op_floor_meas,
                    "flash_attn_long_ctx_us": fa_floor_meas,
                    "flash_attn_long_ctx_kv_len": fa_max_kv_meas if fa_floor_meas is not None else None,
                    "flash_attn_long_ctx_floor_us": fa_floor_meas,
                    "loggp": None,
                    "provenance": (
                        "MEASURED"
                        if (fa_floor_meas is not None or small_op_floor_meas is not None)
                        else "UNKNOWN"
                    ),
                }
                if has_gpu
                else None
            ),
            "pcie": None,
            "contention": None,
            "overlap_tensor": (
                {"domain_is_uma": is_uma, "memory_pools_independent": not is_uma} if has_gpu else None
            ),
            "thermal_coupling": None,
        },
        "facts": facts,
        "tier_a": {
            "host": sanitized_tier_a_host,
            "nvml_telemetry": sanitized_nvml_telemetry,
            "os_warnings": os_warnings,
        },
        "tier_b": {
            "status": tier_b_status,
            "test_backend_ops_bin": Path(tbo_bin).name if tbo_bin else None,
            "llama_bench_bin": Path(lb_bin).name if lb_bin else None,
            "compare_llama_bench_bin": Path(lb_bin_2).name if lb_bin_2 else None,
            "target_devices": target_devices,
            "commands_executed": sanitized_commands,
            "backends": backend_reports,
            "eta_q": eta_map_meas,
            "eta_q_anchors": eta_anchors_meas,
            "flash_attn_long_ctx_floor_us": fa_floor_meas,
            "llama_bench_runs": llama_bench_rows,
            "llama_bench_compare_runs": llama_bench_rows_b,
            "mmap_comparison": mmap_comparison,
            "backend_ab": backend_ab_comparison,
            "aa_determinism": aa_determinism,
        },
        "recommendations": recs,
        "os_warnings": os_warnings,
    }

    if has_gpu:
        eff_vram_tot = (
            vram_total_mib
            if vram_total_mib is not None
            else (
                (primary_gpu_rep.get("devices") or [{}])[0].get("memory_total_mib")
                if primary_gpu_rep and primary_gpu_rep.get("devices")
                else None
            )
        )
        eff_vram_free = (
            vram_free_mib
            if vram_free_mib is not None
            else (
                (primary_gpu_rep.get("devices") or [{}])[0].get("memory_free_mib")
                if primary_gpu_rep and primary_gpu_rep.get("devices")
                else None
            )
        )
        eff_usable_pool = eff_vram_free
        if is_uma and gtt_total_mib is not None and float(gtt_total_mib) > float(eff_vram_tot or 0.0):
            eff_usable_pool = float(eff_vram_free or eff_vram_tot or 0.0) + float(gtt_free_mib or gtt_total_mib)
        profile_v4["gpu_device"] = {
            "name": gpu_name_str,
            "vendor": str(primary_gpu_a.get("vendor") or "unknown").lower(),
            "arch": gpu_arch or "unknown",
            "cc_major": int(primary_gpu_a.get("cc_major") or 0),
            "cc_minor": int(primary_gpu_a.get("cc_minor") or 0),
            "total_vram_mib": eff_vram_tot,
            "vram_total_mib": eff_vram_tot,
            "free_vram_mib": eff_vram_free,
            "usable_vram_mib": eff_usable_pool,
            "gtt_total_mib": gtt_total_mib,
            "gtt_free_mib": gtt_free_mib,
            "integrated": is_uma,
            "memory_temp_c": nv0.get("memory_temp_c"),
            "pstate": nv0.get("pstate"),
            "pstate_label": nv0.get("pstate_label"),
            "bar1_total_mib": nv0.get("bar1_total_mib"),
            "rebar_enabled": nv0.get("rebar_enabled"),
        }
        profile_v4["probe2_pcie_bus"] = {"ok": False, "measured": False, "provenance": "UNKNOWN"}
        profile_v4["probe3_coupled_contention"] = {"ok": False, "measured": False, "provenance": "UNKNOWN"}
        profile_v4["probe4_gpu_control_path"] = {"ok": False, "measured": False, "provenance": "UNKNOWN"}
        profile_v4["probe5_gpu_mem_controller"] = {
            "ok": (eff_gpu_bw is not None and not gpu_bw_cache_only) or bool(eta_anchors_meas),
            "measured": (eff_gpu_bw is not None and not gpu_bw_cache_only) or bool(eta_anchors_meas),
            "provenance": (
                "MEASURED"
                if ((eff_gpu_bw is not None and not gpu_bw_cache_only) or eta_anchors_meas)
                else ("PRIOR" if gpu_bw_cache_only else "UNKNOWN")
            ),
            "peak_copy_gbps": eff_gpu_bw,
            "peak_read_gbps": eff_gpu_bw,
            "l2_peak_read_gbps": None,
            "eta_q_anchors": eta_map_meas if eta_map_meas else None,
        }

    clean_profile = _sanitize_finite(profile_v4)
    if out_path is not None:
        _atomic_write_text(out_path, json.dumps(clean_profile, indent=2, allow_nan=False) + "\n")

    return clean_profile


def _atomic_write_text(path: str | Path, text: str) -> Path:
    """Write text atomically via a sibling temp file, refusing symlinks."""
    target = Path(path)
    if target.is_symlink():
        raise OSError(f"Refusing to write through symlink: {target}")
    for parent in target.parents:
        if parent.is_symlink() and not parent.is_dir():
            raise OSError(f"Refusing to write through symlinked parent: {parent}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        raise OSError(f"Refusing to overwrite symlink: {target}")
    if target.exists() and target.is_dir():
        raise IsADirectoryError(f"Output path is a directory: {target}")
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def _ascii_clean(text: str) -> str:
    s = str(text).replace("\u2014", "-").replace("\u2013", "-").replace("\t", " ")
    s = re.sub(r"[\x00-\x1f\x7f]+", " ", s)
    return s.encode("ascii", errors="replace").decode("ascii")


def render_tier_b_ascii(report: Mapping[str, Any], *, max_width: int = 78) -> str:
    """Render a crisp pure-ASCII Glass-Box summary (<= max_width cols) of silicon_profile_v4."""
    w = max(64, min(78, int(max_width)))
    inner = w - 4
    bar = "+" + "-" * (w - 2) + "+"

    def _row(text: str) -> str:
        c = _ascii_clean(text)
        if len(c) > inner:
            c = c[: inner - 3] + "..."
        return f"| {c:<{inner}} |"

    hm = report.get("host_meta") or {}
    gdev = report.get("gpu_device") or {}
    tb = report.get("tier_b") or {}
    facts = report.get("facts") or {}

    lines = [
        bar,
        _row(f"ROOFLAB TIER-B ENGINE AUTO-CALIBRATOR (v{report.get('schema_version', '4.0.0')})"),
        _row(
            f"CPU: {hm.get('cpu_model', 'unknown')} ({hm.get('physical_cores', '?')}C) | "
            f"RAM: {hm.get('total_ram_mib', 0)} MiB"
        ),
    ]
    if report.get("gpu_available"):
        lines.append(
            _row(
                f"GPU: {gdev.get('name', 'unknown')} [{gdev.get('arch', '?')}] | "
                f"VRAM: {gdev.get('total_vram_mib') or '?'} MiB"
            )
        )
        if gdev.get("pstate_label") or gdev.get("memory_temp_c") is not None or gdev.get("rebar_enabled") is not None:
            lines.append(
                _row(
                    f"NVML[A]: P-state={gdev.get('pstate_label') or '?'} "
                    f"MemTemp={gdev.get('memory_temp_c') if gdev.get('memory_temp_c') is not None else '?'}C "
                    f"ReBAR={gdev.get('rebar_enabled')}"
                )
            )
    else:
        lines.append(_row("GPU: None (CPU-only host)"))

    lines.append(bar)
    gpu_bw_f = facts.get("gpu_mem_bw_gbps") or {}
    cpu_bw_f = facts.get("cpu_mem_bw_gbps") or {}
    fa_f = facts.get("flash_attn_long_ctx_floor_us") or {}
    gpu_bw_s = (
        f"{float(gpu_bw_f['value']):.2f} GB/s [{gpu_bw_f.get('prov')}/{gpu_bw_f.get('tier')}]"
        if gpu_bw_f.get("value") is not None
        else "UNKNOWN"
    )
    cpu_bw_s = (
        f"{float(cpu_bw_f['value']):.2f} GB/s [{cpu_bw_f.get('prov')}/{cpu_bw_f.get('tier')}]"
        if cpu_bw_f.get("value") is not None
        else "UNKNOWN"
    )
    fa_s = (
        f"{float(fa_f['value']):.1f} us [{fa_f.get('prov')}/{fa_f.get('tier')}]"
        if fa_f.get("value") is not None
        else "UNKNOWN"
    )
    lines.append(_row(f"Tier-B Status: {tb.get('status', 'UNKNOWN')} | Devices: {', '.join(tb.get('target_devices') or [])}"))
    lines.append(_row(f"Attainable GPU BW (>64MiB CPY): {gpu_bw_s}"))
    lines.append(_row(f"Attainable CPU BW (>64MiB CPY): {cpu_bw_s}"))
    lines.append(_row(f"Long-Ctx FLASH_ATTN_EXT Floor : {fa_s}"))

    eta_q = tb.get("eta_q") or {}
    if eta_q:
        lines.append(bar)
        lines.append(_row("MUL_MAT eta_q(B) [MEAS/B]:  Quant      B=1      B=4      B=8"))
        for q_name in sorted(eta_q):
            bm = eta_q[q_name]
            e1 = f"{float(bm['1']):.3f}" if "1" in bm else "-"
            e4 = f"{float(bm['4']):.3f}" if "4" in bm else "-"
            e8 = f"{float(bm['8']):.3f}" if "8" in bm else "-"
            lines.append(_row(f"                            {q_name:<8} {e1:>6}   {e4:>6}   {e8:>6}"))

    mmap_cmp = tb.get("mmap_comparison")
    if isinstance(mmap_cmp, dict):
        lines.append(bar)
        lines.append(
            _row(
                f"llama-bench -mmp 0 vs 1: none={mmap_cmp.get('none_tg_tps')} t/s "
                f"mmap={mmap_cmp.get('mmap_tg_tps')} t/s (rec={mmap_cmp.get('recommended_load_mode')})"
            )
        )

    ab_cmp = tb.get("backend_ab")
    if isinstance(ab_cmp, dict):
        lines.append(
            _row(
                f"Backend A/B ({ab_cmp.get('arm_a')} vs {ab_cmp.get('arm_b')}): "
                f"tg_win={ab_cmp.get('tg_winner')} pp_win={ab_cmp.get('pp_winner')}"
            )
        )

    aa = tb.get("aa_determinism")
    if isinstance(aa, dict):
        lines.append(
            _row(
                f"A/A Self-Check [MEAS/B]: stable={aa.get('self_consistent')} "
                f"delta={aa.get('aa_delta_pct')}% cv={aa.get('aa_cv_pct')}%"
            )
        )

    recs = report.get("recommendations") or []
    if recs:
        lines.append(bar)
        lines.append(_row("Advisory OS/GRUB/sysctl (never auto-applied):"))
        for r in recs[:3]:
            lines.append(_row(f"  [{r.get('scope')}] {r.get('command')}"))

    lines.append(bar)
    return "\n".join(lines) + "\n"
