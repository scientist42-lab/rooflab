"""Layer 0 (v2): Portable Silicon System Identification (`rooflab hw-probe`).

Compiles and executes `csrc/orion_hw_probe.cu` (CUDA or CPU-only fallback),
collects Probe 6 cross-domain power/thermal telemetry via non-root ctypes NVML
sidecar + world-readable RAPL constraints with mandatory P0 pre-warm and
inter-phase cooldown, validates nullable v2 JSON schema, fits audited physical
models (closed-loop loaded-latency & B_knee, split Stream vs Graph LogGP,
PCIe Gen3 128b/130b wire efficiency, 5-entry overlap tensor & E_mem, exact
binomial order-statistic median CIs), renders <=74-col pure ASCII reports,
and adapts `silicon_profile.json` into `vn_framework.VonNeumannProfile`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import shutil
import stat
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

resource: Any = None
try:
    import resource as _resource

    resource = _resource
except ImportError:
    resource = None

from .hw_probe_v2 import (
    OMP_BARRIER_PROBE_CPP,
    NvmlSidecar,
    binomial_median_ci,
    classify_nvml_throttle_window,
    compute_pcie_wire_efficiency,
    evaluate_overlap_tensor,
    fit_cooldown_single_exp,
    fit_eta_q_anchors,
    fit_loaded_latency_closed_loop,
    fit_loggp_split,
    fit_omp_barrier_us,
    fit_small_op_floor_us,
    measure_cpu_omp_barrier_us,
    parse_omp_barrier_probe,
    parse_proc_stat_steal_ticks,
    predict_loggp_burst_us,
    read_rapl_constraints,
    sample_host_hygiene_sysctls,
    summarize_samples_v2,
)
from .instruction_roofline import GPU_ARCH_SPECS
from .stats_gate import sample_telemetry
from .vn_framework import (
    ComputeUnitSpec,
    HardwareDomain,
    InterconnectSpec,
    ThermalEnvelope,
    TierKind,
    TierSpec,
    VonNeumannProfile,
)

SILICON_SCHEMA_VERSION = "2.0.0"
CSRC_PATH = Path(__file__).resolve().parent / "csrc" / "orion_hw_probe.cu"

__all__ = [
    "CSRC_PATH",
    "OMP_BARRIER_PROBE_CPP",
    "SILICON_SCHEMA_VERSION",
    "NvmlSidecar",
    "binomial_median_ci",
    "classify_nvml_throttle_window",
    "compile_hw_probe",
    "compute_pcie_wire_efficiency",
    "detect_amd_gpu_arch",
    "detect_cache_knees",
    "detect_cuda_arch",
    "detect_host_silicon",
    "enforce_no_core_dumps",
    "evaluate_overlap_tensor",
    "find_cxx",
    "find_hipcc",
    "find_nvcc",
    "fit_cooldown_single_exp",
    "fit_eta_q_anchors",
    "fit_loaded_latency_closed_loop",
    "fit_loggp_split",
    "fit_omp_barrier_us",
    "fit_pcie_alpha_beta",
    "fit_silicon_parameters",
    "fit_small_op_floor_us",
    "measure_cpu_omp_barrier_us",
    "normalize_cuda_arch",
    "parse_omp_barrier_probe",
    "parse_proc_stat_steal_ticks",
    "predict_loggp_burst_us",
    "profile_from_silicon_json",
    "read_rapl_constraints",
    "run_hw_probe",
    "run_probe6_thermal_coupling",
    "sample_host_hygiene_sysctls",
    "silicon_profile_to_ascii",
    "summarize_samples_v2",
    "synthesize_silicon_profile_json",
    "validate_silicon_profile",
]


# ---------------------------------------------------------------------------
# 1. Core-Dump Safety & Compiler / Architecture Discovery
# ---------------------------------------------------------------------------


def enforce_no_core_dumps() -> None:
    """Enforce RLIMIT_CORE=0 for this process and child subprocesses."""
    if resource is None:
        return
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except (ValueError, OSError):
        try:
            _, hard = resource.getrlimit(resource.RLIMIT_CORE)
            resource.setrlimit(resource.RLIMIT_CORE, (0, hard))
        except (ValueError, OSError):
            pass


def _default_cache_dir() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".cache")
    return base / "rooflab" / "hw_probe"


def find_nvcc() -> str | None:
    env_nvcc = (os.environ.get("ROOFLAB_NVCC", "") or os.environ.get("ORION_NVCC", "")).strip()
    if env_nvcc:
        if Path(env_nvcc).is_file():
            return env_nvcc
        resolved = shutil.which(env_nvcc)
        if resolved:
            return resolved
    found = shutil.which("nvcc")
    if found:
        return found
    for env_key in ("CUDA_HOME", "CUDA_PATH"):
        cuda_dir = os.environ.get(env_key, "").strip()
        if cuda_dir:
            env_cand = Path(cuda_dir) / "bin" / "nvcc"
            if env_cand.is_file():
                return str(env_cand)
    candidates = [
        "/opt/cuda/bin/nvcc",
        "/usr/local/cuda/bin/nvcc",
    ]
    for cand in candidates:
        if Path(cand).is_file():
            return cand
    return None


def normalize_cuda_arch(arch: str | None) -> str | None:
    """Normalize CUDA arch strings such as '61', '7.5', 'SM_89', 'compute_61' -> 'sm_61'."""
    if not arch:
        return None
    s = arch.strip().lower()
    if not s:
        return None
    if s.startswith("sm_"):
        suffix = s[3:].replace(".", "")
        norm = f"sm_{suffix}" if suffix else ""
    elif s.startswith("compute_"):
        suffix = s[8:].replace(".", "")
        norm = f"sm_{suffix}" if suffix else ""
    else:
        digits = s.replace(".", "")
        norm = f"sm_{digits}" if (digits and digits[0].isdigit()) else s
    if not norm or not re.fullmatch(r"sm_\d{2,3}[a-z]?", norm):
        raise ValueError(f"Invalid CUDA arch specification: {arch!r}")
    return norm


def find_cxx() -> str | None:
    for env_key in ("ROOFLAB_CXX", "ORION_CXX", "ORION_CCBIN", "CXX"):
        val = os.environ.get(env_key, "").strip()
        if val and (Path(val).is_file() or shutil.which(val)):
            return val
    for name in ("g++", "clang++", "c++"):
        found = shutil.which(name)
        if found:
            return found
    return None


def find_hipcc() -> str | None:
    env_hip = (os.environ.get("ROOFLAB_HIPCC", "") or os.environ.get("ORION_HIPCC", "")).strip()
    if env_hip:
        if Path(env_hip).is_file():
            return env_hip
        resolved = shutil.which(env_hip)
        if resolved:
            return resolved
    found = shutil.which("hipcc")
    if found:
        return found
    for cand in ("/opt/rocm/bin/hipcc", "/usr/bin/hipcc"):
        if Path(cand).is_file():
            return cand
    return None


def detect_amd_gpu_arch() -> str | None:
    """Detect local AMD ROCm GPU ISA target (e.g. 'gfx1151') from KFD topology or rocminfo."""
    kfd_nodes = Path("/sys/class/kfd/kfd/topology/nodes")
    if kfd_nodes.is_dir():
        for prop_file in sorted(kfd_nodes.glob("*/properties")):
            try:
                for line in prop_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.startswith("gfx_target_version"):
                        ver = int(line.split()[-1])
                        if ver > 0:
                            major = ver // 10000
                            minor = (ver // 100) % 100
                            stepping = ver % 100
                            return f"gfx{major}{minor:x}{stepping:x}"
            except (OSError, ValueError):
                pass
    for rocminfo_bin in (shutil.which("rocminfo"), "/opt/rocm/bin/rocminfo"):
        if rocminfo_bin and Path(rocminfo_bin).is_file():
            try:
                res = subprocess.run(
                    [rocminfo_bin],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                if res.returncode == 0:
                    m = re.search(r"\b(gfx\d+[a-z0-9]*)\b", res.stdout)
                    if m:
                        return m.group(1)
            except Exception:
                pass
    return None


def _first_visible_cuda_selector() -> str | None:
    """Return the first GPU selector from CUDA_VISIBLE_DEVICES when explicitly pinned."""
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not raw:
        return None
    first = raw.split(",")[0].strip()
    if not first or first in ("-1", "NoDevFiles", "void"):
        return None
    return first


def detect_cuda_arch() -> str | None:
    """Detect local NVIDIA GPU compute capability as 'sm_XX' via nvidia-smi."""
    if not shutil.which("nvidia-smi"):
        return None
    selector = _first_visible_cuda_selector()
    cmd = ["nvidia-smi"]
    if selector is not None:
        cmd.extend(["-i", selector])
    cmd.extend(["--query-gpu=compute_cap", "--format=csv,noheader"])
    try:
        res = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if (res.returncode != 0 or not res.stdout.strip()) and selector is not None:
            res = subprocess.run(
                ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
        if res.returncode == 0 and res.stdout.strip():
            first = res.stdout.strip().splitlines()[0].strip()
            digits = first.replace(".", "")
            if digits.isdigit() and len(digits) >= 2:
                return f"sm_{digits}"
    except Exception:
        pass
    return None


def _source_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_cache_dir(cdir: Path) -> Path:
    """Create and validate a private probe cache directory (0o700, owned by user, non-symlink)."""
    if cdir.is_symlink():
        raise OSError(f"Refusing symlinked probe cache directory: {cdir}")
    cdir.mkdir(parents=True, exist_ok=True, mode=0o700)
    if cdir.is_symlink() or not cdir.is_dir():
        raise OSError(f"Probe cache path is not a regular directory: {cdir}")
    if hasattr(os, "getuid"):
        st = os.lstat(cdir)
        if st.st_uid != os.getuid():
            raise PermissionError(
                f"Probe cache directory {cdir} is owned by uid {st.st_uid}, expected {os.getuid()}"
            )
        if stat.S_IMODE(st.st_mode) & 0o022:
            os.chmod(cdir, 0o700)
            st2 = os.lstat(cdir)
            if stat.S_IMODE(st2.st_mode) & 0o022:
                raise PermissionError(
                    f"Probe cache directory {cdir} remains group/world writable (mode={oct(stat.S_IMODE(st2.st_mode))})"
                )
    return cdir


def compile_hw_probe(
    *,
    cpu_only: bool = False,
    arch: str | None = None,
    cache_dir: str | Path | None = None,
    force_rebuild: bool = False,
    source_path: Path | None = None,
) -> dict[str, Any]:
    """Compile or retrieve cached `orion_hw_probe` binary keyed by source SHA-256."""
    enforce_no_core_dumps()
    src = Path(source_path) if source_path is not None else CSRC_PATH
    if not src.is_file():
        raise FileNotFoundError(f"Probe source not found: {src}")

    src_hash = _source_sha256(src)
    cdir = _validate_cache_dir(Path(cache_dir) if cache_dir is not None else _default_cache_dir())

    nvcc_bin = None if cpu_only else find_nvcc()
    raw_arch = (arch or "").strip()
    is_explicit_hip_arch = raw_arch.lower().startswith("gfx")
    detected_arch = (
        None
        if (cpu_only or is_explicit_hip_arch)
        else (normalize_cuda_arch(arch) or detect_cuda_arch())
    )
    use_cuda = (not cpu_only) and (not is_explicit_hip_arch) and (nvcc_bin is not None) and (detected_arch is not None)

    hipcc_bin = None if (cpu_only or use_cuda) else find_hipcc()
    detected_hip_arch = (
        None
        if (cpu_only or use_cuda)
        else (raw_arch.lower() if is_explicit_hip_arch else detect_amd_gpu_arch())
    )
    use_hip = (not cpu_only) and (not use_cuda) and (hipcc_bin is not None) and (detected_hip_arch is not None)

    ccbin = os.environ.get("ORION_CCBIN", "").strip() or None
    if use_cuda:
        compiler = str(nvcc_bin)
        mode_tag = f"cuda_{detected_arch}"
        sig_str = f"{src_hash}|{compiler}|{ccbin or ''}|{detected_arch}|cuda"
    elif use_hip:
        compiler = str(hipcc_bin)
        mode_tag = f"hip_{detected_hip_arch}"
        sig_str = f"{src_hash}|{compiler}|{detected_hip_arch}|hip"
    else:
        cxx = find_cxx()
        if not cxx:
            raise RuntimeError("No C++17 compiler found (checked ORION_CXX, ORION_CCBIN, g++, clang++)")
        compiler = cxx
        mode_tag = "cpu_only"
        sig_str = f"{src_hash}|{compiler}|cpu_only"

    bin_key = hashlib.sha256(sig_str.encode("utf-8")).hexdigest()[:16]
    exe_suf = ".exe" if os.name == "nt" else ""
    bin_path = cdir / f"orion_hw_probe_{mode_tag}_{bin_key}{exe_suf}"
    if bin_path.is_symlink():
        raise OSError(f"Refusing symlinked probe binary path: {bin_path}")

    if bin_path.is_file() and os.access(bin_path, os.X_OK) and not force_rebuild:
        return {
            "binary": str(bin_path),
            "mode": "cuda" if use_cuda else ("hip" if use_hip else "cpu_only"),
            "arch": detected_arch if use_cuda else (detected_hip_arch if use_hip else "cpu"),
            "compiler": compiler,
            "source_sha256": src_hash,
            "cache_hit": True,
            "compile_s": 0.0,
        }

    fd, tmp_name = tempfile.mkstemp(dir=str(cdir), prefix=f".{bin_path.name}.tmp.", suffix=exe_suf)
    os.close(fd)
    tmp_bin = Path(tmp_name)
    if use_cuda:
        cmd_omp = [
            compiler, "-std=c++17", "-O3", f"-arch={detected_arch}",
            "-Xcompiler", "-fopenmp,-pthread", str(src), "-o", str(tmp_bin),
        ]
        cmd_no_omp = [
            compiler, "-std=c++17", "-O3", f"-arch={detected_arch}",
            "-Xcompiler", "-pthread", str(src), "-o", str(tmp_bin),
        ]
        if ccbin:
            cmd_omp.extend(["-ccbin", ccbin])
            cmd_no_omp.extend(["-ccbin", ccbin])
    elif use_hip:
        cmd_omp = [
            compiler, "-x", "hip", f"--offload-arch={detected_hip_arch}",
            "-std=c++17", "-O3", "-fopenmp", "-pthread", str(src), "-o", str(tmp_bin),
        ]
        cmd_no_omp = [
            compiler, "-x", "hip", f"--offload-arch={detected_hip_arch}",
            "-std=c++17", "-O3", "-pthread", str(src), "-o", str(tmp_bin),
        ]
    else:
        cmd_omp = [
            compiler, "-std=c++17", "-O3", "-fopenmp", "-pthread",
            "-DORION_HW_PROBE_CPU_ONLY=1", "-x", "c++", str(src), "-o", str(tmp_bin),
        ]
        cmd_no_omp = [
            compiler, "-std=c++17", "-O3", "-pthread",
            "-DORION_HW_PROBE_CPU_ONLY=1", "-x", "c++", str(src), "-o", str(tmp_bin),
        ]

    t0 = time.monotonic()
    compile_env = dict(os.environ)
    if Path("/usr/bin/as").is_file():
        compile_env["PATH"] = "/usr/bin:/bin:" + compile_env.get("PATH", "")
    cmd = cmd_omp
    openmp_enabled = True
    try:
        res = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            env=compile_env,
            timeout=300,
            check=False,
        )
        if res.returncode != 0:
            tmp_bin.unlink(missing_ok=True)
            cmd = cmd_no_omp
            openmp_enabled = False
            res = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                errors="replace",
                env=compile_env,
                timeout=300,
                check=False,
            )
        compile_s = round(time.monotonic() - t0, 3)
        if res.returncode != 0:
            tmp_bin.unlink(missing_ok=True)
            err_out = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
            raise RuntimeError(
                f"Failed compiling {src.name} with {' '.join(cmd)} (rc={res.returncode}):\n{err_out[-3000:]}"
            )

        if bin_path.is_symlink():
            raise OSError(f"Refusing symlinked probe binary path: {bin_path}")
        os.chmod(tmp_bin, 0o700)
        tmp_bin.replace(bin_path)
    except Exception:
        tmp_bin.unlink(missing_ok=True)
        raise
    return {
        "binary": str(bin_path),
        "mode": "cuda" if use_cuda else ("hip" if use_hip else "cpu_only"),
        "arch": detected_arch if use_cuda else (detected_hip_arch if use_hip else "cpu"),
        "compiler": compiler,
        "openmp_enabled": openmp_enabled,
        "source_sha256": src_hash,
        "cache_hit": False,
        "compile_s": compile_s,
    }


# ---------------------------------------------------------------------------
# 2. Pure-Math Physical Parameter Fitting & Nullable v2 Schema Validation
# ---------------------------------------------------------------------------


def fit_pcie_alpha_beta(
    size_bytes: Sequence[float],
    time_us: Sequence[float],
) -> dict[str, float]:
    """Weighted least squares (w_i = 1/t_i^2) fit of t_us = alpha_us + (s/1000)/beta_gbps."""
    n = min(len(size_bytes), len(time_us))
    if n < 2:
        return {"alpha_us": 0.0, "beta_gbps": 0.0, "s_half_kib": 0.0, "r2_weighted": 0.0}

    sw = swx = swy = swxx = swxy = 0.0
    pts: list[tuple[float, float]] = []
    for i in range(n):
        x = float(size_bytes[i]) / 1000.0
        y = float(time_us[i])
        if y <= 1e-9 or not math.isfinite(x) or not math.isfinite(y):
            continue
        w = 1.0 / (y * y)
        sw += w
        swx += w * x
        swy += w * y
        swxx += w * x * x
        swxy += w * x * y
        pts.append((x, y))

    det = sw * swxx - swx * swx
    if len(pts) < 2 or abs(det) < 1e-18 or sw <= 0.0:
        return {"alpha_us": 0.0, "beta_gbps": 0.0, "s_half_kib": 0.0, "r2_weighted": 0.0}

    alpha = (swxx * swy - swx * swxy) / det
    slope = (sw * swxy - swx * swy) / det
    if alpha < 0.0:
        alpha = 0.0
        slope = (swxy / swxx) if swxx > 1e-18 else 0.0

    beta = (1.0 / slope) if slope > 1e-12 else 0.0
    s_half_kib = (alpha * 1000.0 * beta) / 1024.0

    y_bar = swy / sw
    ss_tot = ss_res = 0.0
    for x, y in pts:
        w = 1.0 / (y * y)
        pred = alpha + slope * x
        ss_res += w * (y - pred) * (y - pred)
        ss_tot += w * (y - y_bar) * (y - y_bar)
    r2 = max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 1e-18 else 1.0
    return {
        "alpha_us": round(alpha, 4),
        "beta_gbps": round(beta, 4),
        "s_half_kib": round(s_half_kib, 3),
        "r2_weighted": round(r2, 5),
    }


def detect_cache_knees(ladder: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Detect L1/L2/L3/DRAM latency knees from a sorted pointer-chase latency ladder."""
    pts: list[tuple[int, float]] = []
    for row in ladder:
        ws = int(row.get("working_set_bytes", 0))
        ns_obj = row.get("ns_per_access", {})
        ns = float(ns_obj.get("median", 0.0)) if isinstance(ns_obj, dict) else float(ns_obj)
        if ws > 0 and ns > 0.0 and math.isfinite(ns):
            pts.append((ws, ns))
    pts.sort(key=lambda t: t[0])

    out: dict[str, Any] = {"l1_ns": None, "dram_ns": None, "knees": []}
    if not pts:
        return out

    out["l1_ns"] = round(pts[0][1], 3)
    out["dram_ns"] = round(pts[-1][1], 3)

    knees: list[dict[str, Any]] = []
    for i in range(1, len(pts)):
        prev_ws, prev_ns = pts[i - 1]
        cur_ws, cur_ns = pts[i]
        ratio = cur_ns / max(1e-9, prev_ns)
        if ratio >= 1.35:
            knees.append(
                {
                    "prev_kib": round(prev_ws / 1024.0, 1),
                    "next_kib": round(cur_ws / 1024.0, 1),
                    "prev_ns": round(prev_ns, 3),
                    "next_ns": round(cur_ns, 3),
                    "jump_ratio": round(ratio, 3),
                }
            )
    out["knees"] = knees
    return out


def _unwrap_num(obj: Any, default: float | None = None) -> float | None:
    """Safely extract a finite float from either a scalar or a summary dict (e.g. {'median': x})."""
    if isinstance(obj, dict):
        for key in ("median", "value", "mean"):
            if obj.get(key) is not None:
                obj = obj[key]
                break
        else:
            return default
    if obj is None or isinstance(obj, bool):
        return default
    try:
        v = float(obj)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _stat_median(obj: Any, default: float = 0.0) -> float:
    v = _unwrap_num(obj, default)
    return default if v is None else v


def fit_silicon_parameters(raw: dict[str, Any]) -> dict[str, Any]:
    """Compute derived v1/v2 physical parameters from Probes 1..6 raw JSON."""
    derived: dict[str, Any] = {}

    # Probe 1: CPU IMC + Loaded Latency + DRAMA + PMU
    p1 = raw.get("probe1_cpu_imc") or {}
    knees = detect_cache_knees(p1.get("latency_ladder") or [])
    stream_rows = p1.get("stream_scaling") or []
    peak_read = peak_write = peak_copy = peak_triad = 0.0
    best_threads = 1
    for row in stream_rows:
        r = _stat_median(row.get("read_gbps"))
        w = _stat_median(row.get("write_gbps"))
        c = _stat_median(row.get("copy_gbps"))
        tr = _stat_median(row.get("triad_gbps"))
        if r > peak_read:
            peak_read = r
            best_threads = int(row.get("threads", 1))
        peak_write = max(peak_write, w)
        peak_copy = max(peak_copy, c)
        peak_triad = max(peak_triad, tr)

    strided = p1.get("strided_access") or []
    bw_64 = bw_16k = None
    for row in strided:
        sb = int(row.get("stride_bytes", 0))
        bw = _stat_median(row.get("eff_gbps"))
        if sb == 64:
            bw_64 = bw
        elif sb == 16384:
            bw_16k = bw
    row_miss_fallback = _stat_median(p1.get("row_miss_ratio"), 1.0)
    row_miss_ratio = round(bw_64 / bw_16k, 4) if (bw_64 and bw_16k and bw_16k > 1e-6) else round(row_miss_fallback, 4)

    tlb = p1.get("tlb") or {}
    tlb_4k = _stat_median(tlb.get("lat_4k_ns"))
    tlb_2m = _stat_median(tlb.get("lat_2m_ns"))

    ll_raw = p1.get("loaded_latency")
    ll_fit: dict[str, Any] | None = None
    if isinstance(ll_raw, dict) and ll_raw.get("ok") and ll_raw.get("points"):
        rfo_fac = _stat_median(p1.get("dram_write_rfo_factor"), 2.0)
        ll_fit = fit_loaded_latency_closed_loop(ll_raw["points"], dram_write_rfo_factor=rfo_fac)
        ll_fit["mode"] = ll_raw.get("mode", "physical_cores")
        ll_fit["valid_for_imc_fit"] = bool(ll_raw.get("valid_for_imc_fit", True))
        ll_fit["reason"] = ll_raw.get("reason", "")
        ll_fit["rw21_sw_gbps"] = ll_raw.get("rw21_sw_gbps")
        ll_fit["rw21_dram_rfo_gbps"] = ll_raw.get("rw21_dram_rfo_gbps")
    elif isinstance(ll_raw, dict):
        ll_fit = {
            "ok": False,
            "valid_for_imc_fit": False,
            "mode": ll_raw.get("mode", "skipped"),
            "reason": ll_raw.get("reason", "unavailable"),
            "b_knee_20pct_gbps": None,
        }

    drama_raw = p1.get("drama_row_conflict")
    drama_out: dict[str, Any] | None = None
    if isinstance(drama_raw, dict):
        if drama_raw.get("ok"):
            drama_out = {
                "ok": True,
                "pool_mib": drama_raw.get("pool_mib"),
                "thp_backed_pct": drama_raw.get("thp_backed_pct"),
                "t_row_hit_ns": drama_raw.get("t_row_hit_ns"),
                "t_row_conflict_ns": drama_raw.get("t_row_conflict_ns"),
                "row_conflict_delta_ns": drama_raw.get("row_conflict_delta_ns"),
                "conflict_fraction": drama_raw.get("conflict_fraction"),
            }
        else:
            drama_out = {"ok": False, "reason": drama_raw.get("reason", "skipped")}

    pmu_raw = raw.get("cpu_pmu") if isinstance(raw.get("cpu_pmu"), dict) else {}
    pmu_core = pmu_raw.get("core_events") or []
    pmu_usable = sum(1 for e in pmu_core if isinstance(e, dict) and e.get("usable"))

    # Optional v3.4 Probe 1b: CPU OpenMP / split barrier latency
    omp_raw = p1.get("omp_barrier") if isinstance(p1.get("omp_barrier"), dict) else raw.get("probe1b_omp_barrier")
    omp_fit: dict[str, Any] | None = None
    omp_barrier_us: float | None = None
    if isinstance(omp_raw, dict):
        if isinstance(omp_raw.get("samples_us"), list) and omp_raw["samples_us"]:
            omp_fit = fit_omp_barrier_us(
                omp_raw["samples_us"],
                threads=int(omp_raw.get("threads", 0) or 0),
                method=str(omp_raw.get("method", "probe1b_omp_barrier")),
            )
            omp_barrier_us = omp_fit.get("omp_barrier_us")
        elif omp_raw.get("omp_barrier_us") is not None:
            v = _unwrap_num(omp_raw["omp_barrier_us"])
            if v is not None and v >= 0.0:
                omp_barrier_us = round(v, 4)
                omp_fit = {"ok": True, "omp_barrier_us": omp_barrier_us, "method": str(omp_raw.get("method", "direct"))}

    log_cpus_raw = _unwrap_num(p1.get("logical_cpus"))
    log_cpus = max(1, int(round(log_cpus_raw))) if log_cpus_raw is not None else (os.cpu_count() or 1)
    phys_raw = _unwrap_num(p1.get("physical_cores")) or _unwrap_num((raw.get("env_hygiene") or {}).get("physical_cores"))
    phys_cores = max(1, int(round(phys_raw))) if phys_raw is not None else log_cpus
    tot_ram_v = int(round(_stat_median(p1.get("total_ram_mib"), 0.0)))
    av_ram_v = int(round(_stat_median(p1.get("avail_ram_mib"), 0.0)))

    derived["cpu"] = {
        "logical_cpus": log_cpus,
        "physical_cores": phys_cores,
        "total_ram_mib": tot_ram_v,
        "avail_ram_mib": av_ram_v,
        "peak_read_gbps": round(peak_read, 3),
        "peak_write_gbps": round(peak_write, 3),
        "peak_write_dram_rfo_gbps": round(peak_write * 2.0, 3),
        "peak_copy_gbps": round(peak_copy, 3),
        "peak_triad_gbps": round(peak_triad, 3),
        "dram_write_rfo_factor": _stat_median(p1.get("dram_write_rfo_factor"), 2.0),
        "best_read_threads": best_threads,
        "l1_ns": knees["l1_ns"],
        "dram_ns": knees["dram_ns"],
        "cache_knees": knees["knees"],
        "tlb_4k_ns": round(tlb_4k, 3),
        "tlb_2m_ns": round(tlb_2m, 3),
        "tlb_delta_ns": round(tlb_4k - tlb_2m, 3),
        "tlb_thp_backed_pct": tlb.get("thp_backed_pct"),
        "tlb_thp_verified": tlb.get("thp_verified"),
        "row_miss_ratio": row_miss_ratio,
        "loaded_latency": ll_fit,
        "drama_row_conflict": drama_out,
        "omp_barrier_us": omp_barrier_us,
        "omp_barrier": omp_fit,
        "pmu_supported": bool(pmu_raw.get("supported", False)),
        "pmu_cap_user_rdpmc": bool(pmu_raw.get("cap_user_rdpmc", False)),
        "pmu_usable_count": pmu_usable,
        "uncore_available": bool(pmu_raw.get("uncore_available", False)),
    }

    # Probe 2: PCIe Bus + Active-Window Wire Efficiency
    p2 = raw.get("probe2_pcie_bus")
    pin_fit: dict[str, Any] | None = None
    if isinstance(p2, dict) and p2.get("ok"):
        def _fit_mode(mode_obj: dict[str, Any]) -> dict[str, Any]:
            out_m: dict[str, Any] = {}
            for key, mult in (("h2d", 1.0), ("d2h", 1.0), ("duplex", 2.0)):
                rows = mode_obj.get(key) or []
                szs = [float(r["size_bytes"]) * mult for r in rows]
                ts = [_stat_median(r.get("time_us")) for r in rows]
                out_m[key] = fit_pcie_alpha_beta(szs, ts)
            h2d_b, d2h_b, dup_b = out_m["h2d"]["beta_gbps"], out_m["d2h"]["beta_gbps"], out_m["duplex"]["beta_gbps"]
            out_m["duplex_efficiency"] = round(dup_b / max(1e-6, h2d_b + d2h_b), 4) if dup_b > 0 else 0.0
            return out_m

        pin_fit = _fit_mode(p2.get("pinned") or {})
        pag_fit = _fit_mode(p2.get("pageable") or {})
        wire = compute_pcie_wire_efficiency(
            p2.get("pcie_link"),
            beta_h2d_gbps=pin_fit["h2d"]["beta_gbps"],
            beta_d2h_gbps=pin_fit["d2h"]["beta_gbps"],
        )
        derived["pcie"] = {
            "pinned": pin_fit,
            "pageable": pag_fit,
            "alpha_us": pin_fit["h2d"]["alpha_us"],
            "beta_gbps": pin_fit["h2d"]["beta_gbps"],
            "beta_d2h_gbps": pin_fit["d2h"]["beta_gbps"],
            "beta_duplex_gbps": pin_fit["duplex"]["beta_gbps"],
            "s_half_kib": pin_fit["h2d"]["s_half_kib"],
            "pinned_vs_pageable_h2d_x": (
                round(pin_fit["h2d"]["beta_gbps"] / pag_fit["h2d"]["beta_gbps"], 3)
                if pag_fit["h2d"]["beta_gbps"] > 1e-6
                else 0.0
            ),
            "wire_efficiency": wire,
            "line_rate_gbps": wire["line_rate_gbps"],
            "tlp_efficiency_h2d": wire["tlp_efficiency_h2d"],
            "tlp_efficiency_d2h": wire["tlp_efficiency_d2h"],
            "mps_bytes": wire["mps_bytes"],
            "mps_identifiable": wire["mps_identifiable"],
        }
    else:
        derived["pcie"] = None

    # Probe 3: Coupled IMC + Bidirectional PCIe-DMA Contention
    p3 = raw.get("probe3_coupled_contention")
    if isinstance(p3, dict) and p3.get("ok"):
        c_solo = _stat_median(p3.get("bw_cpu_solo"))
        d_solo = _stat_median(p3.get("bw_dma_solo"))
        c_comb = _stat_median(p3.get("bw_cpu_under_dma"))
        d_comb = _stat_median(p3.get("bw_dma_under_cpu"))
        k_cd = round(c_comb / c_solo, 4) if c_solo > 1e-6 else 1.0
        k_dc = round(d_comb / d_solo, 4) if d_solo > 1e-6 else 1.0

        d2h_solo = _stat_median(p3.get("bw_d2h_solo"), 0.0)
        c_u_d2h = _stat_median(p3.get("bw_cpu_under_d2h"), 0.0)
        d2h_u_c = _stat_median(p3.get("bw_d2h_under_cpu"), 0.0)
        has_d2h = d2h_solo > 1e-6 and c_u_d2h > 1e-6
        k_c_d2h = round(c_u_d2h / c_solo, 4) if (has_d2h and c_solo > 1e-6) else (_unwrap_num(p3.get("k_cpu_d2h"), 1.0) or 1.0)
        k_d2h_c = round(d2h_u_c / d2h_solo, 4) if has_d2h else (_unwrap_num(p3.get("k_d2h_cpu"), 1.0) or 1.0)

        derived["contention"] = {
            "bw_cpu_solo_gbps": round(c_solo, 3),
            "bw_dma_solo_gbps": round(d_solo, 3),
            "bw_cpu_under_dma_gbps": round(c_comb, 3),
            "bw_dma_under_cpu_gbps": round(d_comb, 3),
            "k_cpu_dma": k_cd,
            "k_dma_cpu": k_dc,
            "combined_imc_gbps": round(c_comb + d_comb, 3),
            "bw_d2h_solo_gbps": round(d2h_solo, 3) if has_d2h else None,
            "bw_cpu_under_d2h_gbps": round(c_u_d2h, 3) if has_d2h else None,
            "bw_d2h_under_cpu_gbps": round(d2h_u_c, 3) if has_d2h else None,
            "k_cpu_d2h": round(k_c_d2h, 4),
            "k_d2h_cpu": round(k_d2h_c, 4),
        }
    else:
        derived["contention"] = None

    # Probe 3b: 5-Entry Fixed-Window Overlap Tensor
    gdev = raw.get("gpu_device") or {}
    derived["overlap_tensor"] = evaluate_overlap_tensor(
        raw.get("probe3_overlap_tensor"),
        integrated=bool(gdev.get("integrated", False)),
    )

    # Probe 4: GPU Control-Path & Split LogGP + Clock-Align
    p4 = raw.get("probe4_gpu_control_path")
    if isinstance(p4, dict) and p4.get("ok"):
        single_us = _stat_median(p4.get("empty_launch_single_sync_us"))
        submit_us = _stat_median(p4.get("empty_launch_host_submit_us"))
        burst_node = _stat_median(p4.get("empty_launch_burst100_per_node_us"))
        graph_tot = _stat_median(p4.get("cuda_graph_100_total_us"))
        graph_node = _stat_median(p4.get("cuda_graph_100_per_node_us"))
        burst_tot = _stat_median(p4.get("empty_launch_burst100_total_us"))
        loggp = fit_loggp_split(p4, pcie_pinned=pin_fit)
        cal = p4.get("clock_align") if isinstance(p4.get("clock_align"), dict) else {}
        # Optional v3.4 Probe 4b: Non-GEMM small-op execution floor
        sof_raw = p4.get("small_op_floor") if isinstance(p4.get("small_op_floor"), dict) else raw.get("probe4b_small_op_floor")
        sof_fit: dict[str, Any] | None = None
        small_op_floor_us: float | None = None
        if isinstance(sof_raw, dict):
            if isinstance(sof_raw.get("chain_samples_us"), list) and sof_raw["chain_samples_us"]:
                sof_fit = fit_small_op_floor_us(
                    sof_raw["chain_samples_us"],
                    ops_per_chain=int(sof_raw.get("ops_per_chain", 64) or 64),
                    graph_launch_overhead_us=float(sof_raw.get("graph_launch_overhead_us", 0.0) or 0.0),
                    op_mix=str(sof_raw.get("op_mix", "rmsnorm_rope_silu")),
                )
                small_op_floor_us = sof_fit.get("small_op_floor_us")
            elif sof_raw.get("small_op_floor_us") is not None or sof_raw.get("per_op_floor_us") is not None:
                v = _unwrap_num(sof_raw.get("small_op_floor_us", sof_raw.get("per_op_floor_us")))
                if v is not None and v > 0.0:
                    small_op_floor_us = round(v, 4)
                    sof_fit = {"ok": True, "small_op_floor_us": small_op_floor_us}
        derived["gpu_control"] = {
            "launch_bubble_us": round(single_us, 3),
            "host_submit_us": round(submit_us, 3),
            "burst100_per_node_us": round(burst_node, 3),
            "graph100_total_us": round(graph_tot, 3),
            "graph100_per_node_us": round(graph_node, 3),
            "graph_speedup_x": round(burst_tot / graph_tot, 3) if graph_tot > 1e-6 else 0.0,
            "event_sync_us": round(_stat_median(p4.get("cross_stream_event_sync_us")), 3),
            "stream_sync_rt_us": round(_stat_median(p4.get("stream_sync_host_rt_us")), 3),
            "d2h_4b_flag_us": round(_stat_median(p4.get("pinned_4b_d2h_flag_us")), 3),
            "loggp": loggp,
            "o_s_stream_us": loggp["o_s_stream_us"],
            "g_stream_us": loggp["g_stream_us"],
            "o_s_graph_us": loggp["o_s_graph_us"],
            "g_graph_us": loggp["g_graph_us"],
            "l_plus_or_us": loggp["l_plus_or_us"],
            "small_op_floor_us": small_op_floor_us,
            "small_op_floor": sof_fit,
            "clock_align_ok": bool(cal.get("ok", False)),
            "clock_align_bound_ns": cal.get("clock_align_bound_ns") if cal.get("ok") else None,
            "clock_align_rtt_min_ns": cal.get("rtt_min_ns") if cal.get("ok") else None,
            "globaltimer_step_ns": cal.get("globaltimer_step_ns") if cal.get("ok") else None,
        }
    else:
        derived["gpu_control"] = None

    # Probe 5: GPU Memory Controller (0.5*L2 L2 peak + >=4*L2 off-chip VRAM + 2x ceiling self-check)
    p5 = raw.get("probe5_gpu_mem_controller")
    if isinstance(p5, dict) and p5.get("ok"):
        l2_bytes = max(0, int(gdev.get("l2_cache_bytes") or 0))
        cbw_rows = [r for r in (p5.get("coalesced_bw") or []) if isinstance(r, dict)]
        max_cbw_sz = max((int(r.get("size_bytes", 0)) for r in cbw_rows), default=0)
        is_apu_mall = (
            bool(gdev.get("integrated"))
            and str(gdev.get("arch") or "").startswith("gfx")
            and max_cbw_sz >= (128 << 20)
        )
        offchip_min = max(4 * l2_bytes, 128 << 20) if is_apu_mall else 4 * l2_bytes
        offchip_rows = [r for r in cbw_rows if int(r.get("size_bytes", 0)) >= offchip_min]
        if not offchip_rows and cbw_rows:
            offchip_rows = [max(cbw_rows, key=lambda r: int(r.get("size_bytes", 0)))]

        if offchip_rows:
            peak_r = max((_stat_median(x.get("read_gbps")) for x in offchip_rows), default=0.0)
            peak_w = max((_stat_median(x.get("write_gbps")) for x in offchip_rows), default=0.0)
            peak_c = max((_stat_median(x.get("copy_gbps")) for x in offchip_rows), default=0.0)
        else:
            peak_r = _stat_median(p5.get("peak_read_gbps"), 0.0)
            peak_w = _stat_median(p5.get("peak_write_gbps"), 0.0)
            peak_c = _stat_median(p5.get("peak_copy_gbps"), 0.0)

        l2_peak_r: float | None = None
        if l2_bytes > 0:
            l2_rows = [r for r in cbw_rows if 0 < int(r.get("size_bytes", 0)) <= l2_bytes]
            if l2_rows:
                l2_peak_r = round(max(_stat_median(x.get("read_gbps")) for x in l2_rows), 3)
        p5_l2 = _unwrap_num(p5.get("l2_peak_read_gbps"))
        if l2_peak_r is None and p5_l2 is not None:
            l2_peak_r = round(p5_l2, 3)

        # Fixed 2.0x DDR multiplier on cudaDevAttrMemoryClockRate
        mclk_khz = _stat_median(gdev.get("mem_clock_khz"), 0.0)
        mbus_bits = _stat_median(gdev.get("mem_bus_width_bits"), 0.0)
        theo_peak = _unwrap_num(p5.get("vram_theoretical_peak_gbps")) or _unwrap_num(gdev.get("vram_theoretical_peak_gbps")) or 0.0
        if theo_peak <= 0.0 and mclk_khz > 0.0 and mbus_bits > 0.0:
            theo_peak = (mclk_khz * 1e3 * 2.0 * (mbus_bits / 8.0)) / 1e9
        aliased = bool(theo_peak > 1.0 and peak_r > 1.05 * theo_peak)

        pen_s32 = 1.0
        for row in p5.get("strided_coalescing") or []:
            if int(row.get("stride_floats", 0)) == 32:
                pen_s32 = _stat_median(row.get("penalty_vs_s1"), 1.0)
        g_ladder = p5.get("latency_ladder") or []
        g_knees = detect_cache_knees(g_ladder)
        g_vram_cyc = _stat_median(g_ladder[-1].get("cycles_per_access")) if g_ladder else 0.0
        g_vram_cyc_ns = _stat_median(g_ladder[-1].get("cycle_derived_ns"), 0.0) if g_ladder else 0.0
        # Optional v3.4 Probe 5b: Cold-L2 B={1,4,8} quantized GEMV/MMQ attainment anchors
        eq_raw = p5.get("eta_q_anchors") if p5.get("eta_q_anchors") is not None else raw.get("probe5b_eta_q_anchors")
        eta_q_anchors_out: dict[str, Any] | None = None
        if isinstance(eq_raw, dict):
            if isinstance(eq_raw.get("records"), list):
                fit_eq = fit_eta_q_anchors(eq_raw["records"], peak_vram_bw_gbps=peak_r if peak_r > 0.1 else peak_c)
                if fit_eq.get("ok"):
                    eta_q_anchors_out = fit_eq["anchors"]
            elif isinstance(eq_raw.get("anchors"), dict):
                eta_q_anchors_out = eq_raw["anchors"]
            else:
                eta_q_anchors_out = eq_raw
        elif isinstance(eq_raw, list):
            fit_eq = fit_eta_q_anchors(eq_raw, peak_vram_bw_gbps=peak_r if peak_r > 0.1 else peak_c)
            if fit_eq.get("ok"):
                eta_q_anchors_out = fit_eq["anchors"]
        derived["gpu_mem"] = {
            "peak_read_gbps": round(peak_r, 3),
            "peak_write_gbps": round(peak_w, 3),
            "peak_copy_gbps": round(peak_c, 3),
            "l2_peak_read_gbps": l2_peak_r,
            "vram_theoretical_peak_gbps": round(theo_peak, 3) if theo_peak > 0.0 else None,
            "vram_aliased_flag": aliased,
            "coalesce_penalty_s32": round(pen_s32, 3),
            "l1_ns": g_knees["l1_ns"],
            "vram_ns": g_knees["dram_ns"],
            "vram_cycle_derived_ns": round(g_vram_cyc_ns, 3) if g_vram_cyc_ns > 0.0 else None,
            "vram_cycles": round(g_vram_cyc, 2),
            "cache_knees": g_knees["knees"],
            "eta_q_anchors": eta_q_anchors_out,
        }
    else:
        derived["gpu_mem"] = None

    # Probe 6: Cross-Domain Thermal / Power Coupling + RAPL + Non-Root NVML Sidecar
    p6 = raw.get("probe6_thermal_coupling")
    if isinstance(p6, dict) and p6.get("phases"):
        phases = p6["phases"]
        cpu_solo = phases.get("cpu_solo") or {}
        gpu_solo = phases.get("gpu_solo") or {}
        both = phases.get("both") or {}

        def _ratio(a_val: Any, b_val: Any) -> float | None:
            fa, fb = _unwrap_num(a_val), _unwrap_num(b_val)
            if fa is None or fb is None:
                return None
            return round(fa / fb, 4) if fb > 1e-6 else None

        cpu_clk_ret = _ratio(both.get("cpu_freq_mean_mhz"), cpu_solo.get("cpu_freq_mean_mhz"))
        gpu_clk_ret = _ratio(both.get("gpu_sm_clock_mean_mhz"), gpu_solo.get("gpu_sm_clock_mean_mhz"))
        cpu_bw_ret = _ratio(both.get("cpu_triad_gbps"), cpu_solo.get("cpu_triad_gbps"))
        gpu_bw_ret = _ratio(both.get("gpu_copy_fma_gbps"), gpu_solo.get("gpu_copy_fma_gbps"))
        shared_tdp = bool(
            (cpu_clk_ret is not None and cpu_clk_ret < 0.94)
            or (gpu_clk_ret is not None and gpu_clk_ret < 0.94)
        )
        phases_nvml: dict[str, Any] = {}
        any_drift = False
        for pname, pval in phases.items():
            if isinstance(pval, dict) and isinstance(pval.get("nvml_throttle"), dict):
                phases_nvml[pname] = pval["nvml_throttle"]
                if pval["nvml_throttle"].get("dvfs_drift_detected"):
                    any_drift = True

        derived["thermal_coupling"] = {
            "cpu_clock_retention_under_both": cpu_clk_ret,
            "gpu_clock_retention_under_both": gpu_clk_ret,
            "cpu_bw_retention_under_both": cpu_bw_ret,
            "gpu_bw_retention_under_both": gpu_bw_ret,
            "shared_tdp_detected": shared_tdp,
            "prewarm_sec": p6.get("prewarm_sec"),
            "cooldown_sec": p6.get("cooldown_sec"),
            "rapl_constraints": p6.get("rapl_constraints"),
            "phases_nvml": phases_nvml or None,
            "any_nvml_drift_detected": any_drift,
            "cpu_temp_peak_c": max(
                (v for ph in phases.values() if isinstance(ph, dict) for v in (_unwrap_num(ph.get("cpu_temp_max_c")),) if v is not None),
                default=None,
            ),
            "gpu_temp_peak_c": max(
                (v for ph in phases.values() if isinstance(ph, dict) for v in (_unwrap_num(ph.get("gpu_temp_max_c")),) if v is not None),
                default=None,
            ),
            "gpu_power_peak_w": max(
                (v for ph in phases.values() if isinstance(ph, dict) for v in (_unwrap_num(ph.get("gpu_power_max_w")),) if v is not None),
                default=None,
            ),
        }
    else:
        derived["thermal_coupling"] = None

    return derived


def validate_silicon_profile(data: dict[str, Any]) -> list[str]:
    """Validate v1/v2 silicon_profile JSON schema (nullable telemetry fields allowed)."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["Root JSON must be an object"]

    for key in ("schema_version", "probe1_cpu_imc", "gpu_available"):
        if key not in data:
            errors.append(f"Missing required top-level key: {key}")

    p1 = data.get("probe1_cpu_imc")
    if isinstance(p1, dict):
        for sub in ("logical_cpus", "latency_ladder", "stream_scaling", "strided_access"):
            if sub not in p1:
                errors.append(f"Missing probe1_cpu_imc.{sub}")
    else:
        errors.append("probe1_cpu_imc must be an object")

    if data.get("gpu_available"):
        for key in (
            "gpu_device",
            "probe2_pcie_bus",
            "probe3_coupled_contention",
            "probe4_gpu_control_path",
            "probe5_gpu_mem_controller",
        ):
            if not isinstance(data.get(key), dict):
                errors.append(f"gpu_available=true requires object key: {key}")

    def _walk_finite(obj: Any, path: str) -> None:
        if isinstance(obj, float):
            if not math.isfinite(obj):
                errors.append(f"Non-finite float at {path}")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                _walk_finite(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for idx, v in enumerate(obj):
                _walk_finite(v, f"{path}[{idx}]")

    _walk_finite(data, "$")
    return errors


# ---------------------------------------------------------------------------
# 3. Probe 6 Cross-Domain Power / Thermal Coupling Sampler (Non-Root NVML)
# ---------------------------------------------------------------------------


def _sample_gpu_telemetry(nvml: NvmlSidecar | None, fallback_snap: dict[str, Any]) -> dict[str, Any]:
    if nvml is not None and nvml.available:
        return nvml.sample()
    return {
        "gpu_clock_sm_mhz": fallback_snap.get("gpu_clock_sm_mhz"),
        "gpu_clock_mem_mhz": fallback_snap.get("gpu_clock_mem_mhz"),
        "gpu_temp_c": fallback_snap.get("gpu_temp_c"),
        "gpu_power_w": fallback_snap.get("gpu_power_w"),
        "gpu_energy_mj": None,
        "clocks_event_reasons": None,
        "pcie_tx_kbps": None,
        "pcie_rx_kbps": None,
        "gpu_util_pct": None,
        "mem_util_pct": None,
        "mem_used_mib": None,
        "mem_free_mib": None,
    }


def _summarize_phase_samples(
    samples: list[dict[str, Any]],
    load_json: dict[str, Any],
    elapsed_s: float,
    *,
    supported_reasons: int | None = None,
    viol_start: dict[str, int | None] | None = None,
    viol_end: dict[str, int | None] | None = None,
) -> dict[str, Any]:
    def _mean(key: str) -> float | None:
        vals = [float(s[key]) for s in samples if s.get(key) is not None]
        return round(sum(vals) / len(vals), 2) if vals else None

    def _max(key: str) -> float | None:
        vals = [float(s[key]) for s in samples if s.get(key) is not None]
        return round(max(vals), 2) if vals else None

    rapl_vals = [(float(s["t"]), int(s["rapl_energy_uj"])) for s in samples if s.get("rapl_energy_uj") is not None]
    rapl_avg_w = None
    if len(rapl_vals) >= 2:
        dt = rapl_vals[-1][0] - rapl_vals[0][0]
        de_uj = rapl_vals[-1][1] - rapl_vals[0][1]
        if dt > 0.2 and de_uj >= 0:
            rapl_avg_w = round((de_uj / 1e6) / dt, 2)

    # Energy-counter derived GPU power (Volta+ >= 500 ms window)
    gpu_en = [(float(s["t"]), int(s["gpu_energy_mj"])) for s in samples if s.get("gpu_energy_mj") is not None]
    gpu_energy_avg_w = None
    if len(gpu_en) >= 2:
        dt_g = gpu_en[-1][0] - gpu_en[0][0]
        de_mj = gpu_en[-1][1] - gpu_en[0][1]
        if dt_g >= 0.5 and de_mj >= 0:
            gpu_energy_avg_w = round((de_mj / 1000.0) / dt_g, 2)

    reasons = [int(s["clocks_event_reasons"]) for s in samples if s.get("clocks_event_reasons") is not None]
    sm_clks = [float(s["gpu_clock_sm_mhz"]) for s in samples if s.get("gpu_clock_sm_mhz") is not None]

    def _vdelta(key: str) -> int | None:
        if viol_start and viol_end and viol_start.get(key) is not None and viol_end.get(key) is not None:
            d = int(viol_end[key]) - int(viol_start[key])  # type: ignore[arg-type]
            return d if d >= 0 else None
        return None

    nvml_throttle = (
        classify_nvml_throttle_window(
            reasons,
            supported_mask=supported_reasons,
            sm_clocks_mhz=sm_clks,
            thermal_violation_ns_delta=_vdelta("thermal_violation_ns"),
            power_violation_ns_delta=_vdelta("power_violation_ns"),
        )
        if reasons or sm_clks
        else None
    )

    return {
        "duration_s": round(float(load_json.get("duration_s", elapsed_s)), 2),
        "n_samples": len(samples),
        "blocking_sync": load_json.get("blocking_sync"),
        "prewarm_s": load_json.get("prewarm_s"),
        "cpu_triad_gbps": round(float(load_json.get("cpu_triad_gbps", 0.0)), 3),
        "gpu_copy_fma_gbps": round(float(load_json.get("gpu_copy_fma_gbps", 0.0)), 3),
        "cpu_freq_mean_mhz": _mean("cpu_freq_avg_mhz"),
        "cpu_temp_max_c": _max("cpu_temp_c"),
        "cpu_rapl_avg_w": rapl_avg_w,
        "gpu_sm_clock_mean_mhz": _mean("gpu_clock_sm_mhz"),
        "gpu_mem_clock_mean_mhz": _mean("gpu_clock_mem_mhz"),
        "gpu_temp_max_c": _max("gpu_temp_c"),
        "gpu_power_mean_w": gpu_energy_avg_w if gpu_energy_avg_w is not None else _mean("gpu_power_w"),
        "gpu_power_max_w": _max("gpu_power_w"),
        "gpu_util_mean_pct": _mean("gpu_util_pct"),
        "pcie_tx_max_kbps": _max("pcie_tx_kbps"),
        "pcie_rx_max_kbps": _max("pcie_rx_kbps"),
        "nvml_throttle": nvml_throttle,
    }


def run_probe6_thermal_coupling(
    binary_path: str | Path,
    *,
    has_gpu: bool,
    duration_sec: float = 10.0,
    prewarm_sec: float = 3.0,
    cooldown_sec: float = 3.0,
    max_vram_frac: float = 0.25,
) -> dict[str, Any]:
    """Run solo CPU, solo GPU (BlockingSync + P0 pre-warm), and combined loads with NVML + RAPL."""
    rapl_info = read_rapl_constraints()
    if duration_sec <= 0.0:
        return {"skipped": True, "rapl_constraints": rapl_info, "phases": {}}

    phases_to_run = [("cpu_solo", "cpu")]
    if has_gpu:
        phases_to_run.extend([("gpu_solo", "gpu"), ("both", "both")])

    nvml = NvmlSidecar(0) if has_gpu else None
    nvml_active = bool(nvml.open()) if nvml is not None else False

    phases_out: dict[str, Any] = {}
    try:
        for idx, (label, mode) in enumerate(phases_to_run):
            if idx > 0 and cooldown_sec > 0.0:
                time.sleep(cooldown_sec)
            phase_prewarm = prewarm_sec if (has_gpu and mode in ("gpu", "both")) else 0.0
            cmd = [
                str(binary_path),
                "--load-mode", mode,
                "--load-sec", f"{duration_sec:.2f}",
                "--prewarm-sec", f"{phase_prewarm:.2f}",
                "--max-vram-frac", f"{max_vram_frac:.3f}",
            ]
            viol_pre_launch = nvml.violation_snapshot() if (nvml is not None and nvml.available) else None
            viol_start: dict[str, int | None] | None = None
            t0 = time.monotonic()
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
            )
            samples: list[dict[str, Any]] = []
            try:
                while proc.poll() is None:
                    now_rel = time.monotonic() - t0
                    cpu_snap = sample_telemetry()
                    gpu_snap = _sample_gpu_telemetry(nvml, cpu_snap) if has_gpu else {}
                    # Exclude pre-warm ramp from steady-state NVML/clock & violation statistics
                    if now_rel >= phase_prewarm:
                        if viol_start is None and nvml is not None and nvml.available:
                            viol_start = nvml.violation_snapshot()
                        samples.append(
                            {
                                "t": round(now_rel, 3),
                                "cpu_freq_avg_mhz": cpu_snap.get("cpu_freq_avg_mhz"),
                                "cpu_temp_c": cpu_snap.get("cpu_temp_c"),
                                "rapl_energy_uj": cpu_snap.get("rapl_energy_uj"),
                                **gpu_snap,
                            }
                        )
                    time.sleep(0.20)
                stdout_txt, _ = proc.communicate(timeout=30)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=5)
            elapsed = time.monotonic() - t0
            if viol_start is None:
                viol_start = viol_pre_launch
            viol_end = nvml.violation_snapshot() if (nvml is not None and nvml.available) else None
            load_json: dict[str, Any] = {}
            if proc.returncode == 0 and stdout_txt.strip():
                try:
                    load_json = json.loads(stdout_txt.strip().splitlines()[-1])
                except Exception:
                    load_json = {}
            phases_out[label] = _summarize_phase_samples(
                samples,
                load_json,
                elapsed,
                supported_reasons=nvml.supported_reasons_mask if nvml is not None else None,
                viol_start=viol_start,
                viol_end=viol_end,
            )
    finally:
        if nvml is not None:
            nvml.close()

    return {
        "skipped": False,
        "duration_per_phase_s": duration_sec,
        "prewarm_sec": prewarm_sec,
        "cooldown_sec": cooldown_sec,
        "nvml_sidecar_active": nvml_active,
        "rapl_constraints": rapl_info,
        "phases": phases_out,
    }


# ---------------------------------------------------------------------------
# 4. End-to-End Orchestrator
# ---------------------------------------------------------------------------


def _detect_cpu_model_and_isa() -> tuple[str, list[str]]:
    cpu_model = platform.processor() or "unknown"
    isa: list[str] = []
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        txt = cpuinfo.read_text(encoding="utf-8", errors="ignore")
        for line in txt.splitlines():
            if line.startswith("model name") and (cpu_model == "unknown" or not cpu_model):
                cpu_model = line.split(":", 1)[1].strip()
            if line.startswith("flags") and not isa:
                flags = set(line.split(":", 1)[1].strip().split())
                for f in ("avx2", "fma", "f16c", "avx512f", "avx512_vnni", "avx512_bf16", "amx_tile"):
                    if f in flags:
                        isa.append(f.upper())
    return cpu_model, isa


def run_hw_probe(
    *,
    cpu_only: bool = False,
    arch: str | None = None,
    warmup: int = 3,
    trials: int = 11,
    quick: bool = False,
    max_vram_frac: float = 0.25,
    thermal_sec: float = 10.0,
    prewarm_sec: float = 3.0,
    cooldown_sec: float = 3.0,
    no_pmu: bool = False,
    cache_dir: str | Path | None = None,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Compile and execute Layer 0 v2 Probes 1..6, validate schema, and fit derived model."""
    enforce_no_core_dumps()
    build_meta = compile_hw_probe(
        cpu_only=cpu_only,
        arch=arch,
        cache_dir=cache_dir,
        force_rebuild=force_rebuild,
    )
    cmd = [
        build_meta["binary"],
        "--warmup", str(warmup),
        "--trials", str(trials),
        "--max-vram-frac", f"{max_vram_frac:.3f}",
    ]
    if quick:
        cmd.append("--quick")
    if cpu_only:
        cmd.append("--cpu-only")
    if no_pmu:
        cmd.append("--no-pmu")

    res = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=600,
        check=False,
    )
    if res.returncode != 0 or not res.stdout.strip():
        raise RuntimeError(f"orion_hw_probe failed (rc={res.returncode}):\n{res.stderr[-2000:]}")
    data: dict[str, Any] = json.loads(res.stdout)

    cpu_model, cpu_isa = _detect_cpu_model_and_isa()
    data["host_meta"] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": cpu_model,
        "cpu_isa": cpu_isa,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    data["host_hygiene"] = sample_host_hygiene_sysctls()
    data["build"] = build_meta

    eff_thermal_sec = min(thermal_sec, 3.0) if quick and thermal_sec > 0.0 else thermal_sec
    eff_prewarm = min(prewarm_sec, 1.5) if quick and prewarm_sec > 0.0 else prewarm_sec
    eff_cooldown = min(cooldown_sec, 1.0) if quick and cooldown_sec > 0.0 else cooldown_sec
    data["probe6_thermal_coupling"] = run_probe6_thermal_coupling(
        build_meta["binary"],
        has_gpu=bool(data.get("gpu_available")),
        duration_sec=eff_thermal_sec,
        prewarm_sec=eff_prewarm,
        cooldown_sec=eff_cooldown,
        max_vram_frac=max_vram_frac,
    )
    data["derived"] = fit_silicon_parameters(data)

    errs = validate_silicon_profile(data)
    if errs:
        raise ValueError("Invalid silicon profile schema: " + "; ".join(errs))
    return data


# ---------------------------------------------------------------------------
# 5. Adapter: silicon_profile.json -> vn_framework.VonNeumannProfile
# ---------------------------------------------------------------------------


def _needs_derived_upgrade(raw: dict[str, Any], derived: Any) -> bool:
    if str(raw.get("schema_version", "")).startswith("4."):
        return False
    if not isinstance(derived, dict):
        return True
    if raw.get("gpu_available"):
        gmem = derived.get("gpu_mem")
        gctrl = derived.get("gpu_control")
        if isinstance(gmem, dict) and "l2_peak_read_gbps" not in gmem:
            return True
        if isinstance(gctrl, dict) and "loggp" not in gctrl:
            return True
    return False


def profile_from_silicon_json(
    source: dict[str, Any] | str | Path,
    *,
    profile_id: str | None = None,
    vram_bg_headroom_mib: float | None = None,
    nvme_bw_gbs: float = 3.5,
) -> VonNeumannProfile:
    """Convert a measured v1/v2 `silicon_profile.json` into `vn_framework.VonNeumannProfile`."""
    raw = json.loads(Path(source).read_text(encoding="utf-8")) if isinstance(source, (str, Path)) else dict(source)
    errs = validate_silicon_profile(raw)
    if errs:
        raise ValueError("Cannot adapt invalid silicon profile: " + "; ".join(errs))

    derived = raw.get("derived")
    if _needs_derived_upgrade(raw, derived):
        derived = fit_silicon_parameters(raw)
    elif not isinstance(derived, dict):
        derived = {}
    cpu_d = derived.get("cpu") or {}
    host_meta = raw.get("host_meta") or {}
    cpu_isa = tuple(host_meta.get("cpu_isa") or ["AVX2"])
    logical_cpus = max(1, int(_unwrap_num(cpu_d.get("logical_cpus"), 1) or 1))
    total_ram_mib = max(2048.0, float(_unwrap_num(cpu_d.get("total_ram_mib"), 8192.0) or 8192.0))
    host_bw = max(1.0, float(_unwrap_num(cpu_d.get("peak_read_gbps")) or _unwrap_num(cpu_d.get("peak_triad_gbps")) or 10.0))
    dram_lat_us = max(0.01, float(_unwrap_num(cpu_d.get("dram_ns"), 85.0) or 85.0) / 1000.0)
    host_bg = max(2048.0, total_ram_mib * 0.12)

    cont = derived.get("contention") or {}
    pcie = derived.get("pcie") or {}
    ctrl = derived.get("gpu_control") or {}
    gmem = derived.get("gpu_mem") or {}
    therm = derived.get("thermal_coupling") or {}
    ovl = derived.get("overlap_tensor") or {}
    ll = cpu_d.get("loaded_latency") or {}

    quirks: dict[str, Any] = {
        "measured_silicon_profile": True,
        "cpu_row_miss_ratio": cpu_d.get("row_miss_ratio", 1.0),
        "cpu_tlb_4k_vs_2m_delta_ns": cpu_d.get("tlb_delta_ns", 0.0),
        "cpu_best_read_threads": cpu_d.get("best_read_threads", logical_cpus),
        "cpu_physical_cores": cpu_d.get("physical_cores", logical_cpus),
    }
    if ll.get("b_knee_20pct_gbps") is not None:
        quirks["bw_cpu_knee_20pct_gbps"] = ll["b_knee_20pct_gbps"]
    if pcie:
        quirks["pcie_alpha_us"] = pcie.get("alpha_us", 0.0)
        quirks["pcie_s_half_kib"] = pcie.get("s_half_kib", 0.0)
        quirks["pcie_beta_duplex_gbps"] = pcie.get("beta_duplex_gbps", 0.0)
        if pcie.get("tlp_efficiency_h2d") is not None:
            quirks["pcie_tlp_efficiency_h2d"] = pcie["tlp_efficiency_h2d"]
    if cont:
        quirks["k_cpu_dma"] = cont.get("k_cpu_dma", 1.0)
        quirks["k_dma_cpu"] = cont.get("k_dma_cpu", 1.0)
        quirks["k_cpu_d2h"] = cont.get("k_cpu_d2h", 1.0)
        quirks["k_d2h_cpu"] = cont.get("k_d2h_cpu", 1.0)
        quirks["combined_imc_gbps"] = cont.get("combined_imc_gbps", host_bw)
    if ovl:
        quirks["e_mem_cpu_gpu"] = ovl.get("e_mem_cpu_gpu", 1.0)
        quirks["s_ret_cpu_gpu"] = ovl.get("s_ret_cpu_gpu", 2.0)
        quirks["k_cpu_gpu"] = ovl.get("k_cpu_gpu", 1.0)
        quirks["k_gpu_cpu"] = ovl.get("k_gpu_cpu", 1.0)
    if ctrl:
        quirks["launch_bubble_us"] = ctrl.get("launch_bubble_us", 0.0)
        quirks["graph100_per_node_us"] = ctrl.get("graph100_per_node_us", 0.0)
        quirks["d2h_4b_flag_us"] = ctrl.get("d2h_4b_flag_us", 0.0)
        quirks["o_s_stream_us"] = ctrl.get("o_s_stream_us", 0.0)
        quirks["g_stream_us"] = ctrl.get("g_stream_us", 0.0)
        quirks["o_s_graph_us"] = ctrl.get("o_s_graph_us", 0.0)
        quirks["g_graph_us"] = ctrl.get("g_graph_us", 0.0)
        quirks["l_plus_or_us"] = ctrl.get("l_plus_or_us", 0.0)
        if ctrl.get("clock_align_bound_ns") is not None:
            quirks["clock_align_bound_ns"] = ctrl["clock_align_bound_ns"]
    if gmem:
        quirks["gpu_coalesce_penalty_s32"] = gmem.get("coalesce_penalty_s32", 1.0)
        quirks["gpu_vram_latency_ns"] = gmem.get("vram_ns")
        quirks["gpu_vram_aliased_flag"] = bool(gmem.get("vram_aliased_flag", False))
        if gmem.get("l2_peak_read_gbps") is not None:
            quirks["gpu_l2_peak_read_gbps"] = gmem.get("l2_peak_read_gbps")
    if therm:
        quirks["shared_tdp_detected"] = bool(therm.get("shared_tdp_detected", False))
        quirks["cpu_clock_retention_under_both"] = therm.get("cpu_clock_retention_under_both")
        quirks["gpu_clock_retention_under_both"] = therm.get("gpu_clock_retention_under_both")
        rapl_c = therm.get("rapl_constraints") if isinstance(therm.get("rapl_constraints"), dict) else {}
        if rapl_c.get("pl1_w") is not None:
            quirks["rapl_pl1_w"] = rapl_c["pl1_w"]
        if rapl_c.get("pl2_w") is not None:
            quirks["rapl_pl2_w"] = rapl_c["pl2_w"]
        if rapl_c.get("pl1_time_window_s") is not None:
            quirks["rapl_pl1_window_s"] = rapl_c["pl1_time_window_s"]

    thermal_env = ThermalEnvelope(
        max_start_temp_c=80.0,
        clock_jitter_ratio=float(therm.get("cpu_clock_retention_under_both") or 1.0),
        tdp_cap_watts=therm.get("gpu_power_peak_w"),
    )

    if not raw.get("gpu_available"):
        pid = profile_id or f"silicon-cpu-{logical_cpus}t"
        tiers = {
            "host_ram": TierSpec("host_ram", "Measured Host RAM", TierKind.HOST_RAM, total_ram_mib, host_bw, round(dram_lat_us, 4), 4096, "host_dram", host_bg),
            "nvme": TierSpec("nvme", "NVMe Storage", TierKind.NVME, 1024.0 * 1024.0, nvme_bw_gbs, 40.0, 4096, "nvme0"),
        }
        edges = [InterconnectSpec("nvme", "host_ram", nvme_bw_gbs, zero_copy=False, pinned_supported=False)]
        compute = {
            "cpu": ComputeUnitSpec("cpu", "x86_cpu", "host_ram", cpu_isa, max(0.2, logical_cpus * 0.08), max(0.4, logical_cpus * 0.16), tdp_domain="cpu_pkg")
        }
        return VonNeumannProfile(
            profile_id=pid,
            name=f"Measured CPU ({host_meta.get('cpu_model', 'host')})",
            description="Auto-calibrated CPU-only profile from Layer 0 silicon probe",
            domain=HardwareDomain.CPU_ONLY,
            tiers=tiers,
            interconnects=edges,
            compute_units=compute,
            thermal=thermal_env,
            runtime_overhead_mib=384.0,
            cpu_cores=logical_cpus,
            backend_quirks=quirks,
            notes=[f"Measured STREAM read={host_bw:.2f} GB/s, row_miss={quirks['cpu_row_miss_ratio']:.2f}x"],
        )

    gdev = raw.get("gpu_device") or {}
    gpu_name = str(gdev.get("name", "CUDA GPU"))
    gpu_arch = str(gdev.get("arch", "sm_80"))
    arch_spec = GPU_ARCH_SPECS.get(gpu_arch)
    is_cuda_arch = gpu_arch.startswith("sm_")
    default_cc = int(gpu_arch.split("_", 1)[1][0]) if (is_cuda_arch and len(gpu_arch.split("_", 1)[1]) >= 1 and gpu_arch.split("_", 1)[1][0].isdigit()) else (8 if is_cuda_arch else 0)
    cc_major = int(_unwrap_num(gdev.get("cc_major"), float(default_cc)) or 0)
    default_sm = arch_spec.sm_count if arch_spec is not None else 16
    sm_count = max(1, int(_unwrap_num(gdev.get("sm_count"), float(default_sm)) or default_sm))
    default_clk_khz = int(round(arch_spec.clock_ghz * 1e6)) if arch_spec is not None else 1500000
    clock_ghz = max(0.5, float(_unwrap_num(gdev.get("clock_khz"), float(default_clk_khz)) or default_clk_khz) / 1e6)
    tot_v_raw = _unwrap_num(gdev.get("total_vram_mib"))
    if tot_v_raw is None:
        tot_v_raw = _unwrap_num(gdev.get("vram_total_mib"), 4096.0)
    total_vram_mib = max(256.0, float(tot_v_raw if tot_v_raw is not None else 4096.0))
    free_v_raw = _unwrap_num(gdev.get("free_vram_mib"))
    free_vram_mib = float(free_v_raw if free_v_raw is not None else total_vram_mib * 0.95)
    bg_vram = (
        float(vram_bg_headroom_mib)
        if vram_bg_headroom_mib is not None
        else max(128.0, min(total_vram_mib * 0.10, max(128.0, total_vram_mib - free_vram_mib)))
    )

    # Decide UMA domain STRICTLY via integrated flag or UMA arch spec (never alpha_p or PageableMemoryAccess!)
    is_uma = bool(gdev.get("integrated", arch_spec.is_uma if arch_spec is not None else False))
    if gdev.get("async_engine_count") is not None:
        quirks["async_engine_count"] = int(gdev["async_engine_count"])
    quirks["integrated_gpu"] = is_uma
    quirks["gpu_arch"] = gpu_arch
    quirks["gpu_sm_count"] = sm_count
    uma_a_raw = _unwrap_num(gdev.get("uma_pool_alpha"))
    quirks["uma_pool_alpha"] = float(uma_a_raw if uma_a_raw is not None else (0.18 if is_uma else 0.0))
    if arch_spec is not None:
        quirks["gpu_l2_bytes"] = int(_unwrap_num(gdev.get("l2_bytes"), float(arch_spec.l2_bytes)) or arch_spec.l2_bytes)
    elif gdev.get("l2_bytes"):
        quirks["gpu_l2_bytes"] = int(gdev["l2_bytes"])
    quirks["pageable_uses_host_page_tables"] = bool(gdev.get("pageable_uses_host_page_tables", False))

    vram_bw = max(1.0, float(_unwrap_num(gmem.get("peak_copy_gbps")) or _unwrap_num(gmem.get("peak_read_gbps")) or 50.0))
    vram_lat_us = max(0.05, float(_unwrap_num(gmem.get("vram_ns"), 250.0) or 250.0) / 1000.0)
    pcie_h2d = max(1.0, float(pcie.get("beta_gbps") or (vram_bw if is_uma else 12.0)))
    pcie_d2h = max(1.0, float(pcie.get("beta_d2h_gbps") or pcie_h2d))

    if gdev.get("fp32_tflops") is not None and float(gdev["fp32_tflops"]) > 0.0:
        fp32_tflops = round(float(gdev["fp32_tflops"]), 2)
    elif cc_major > 0:
        cores_per_sm = 128 if cc_major in (6, 8, 9) else 64
        fp32_tflops = round((sm_count * cores_per_sm * 2.0 * clock_ghz) / 1000.0, 2)
    elif arch_spec is not None:
        fp32_tflops = round((sm_count * 64 * 2.0 * clock_ghz) / 1000.0, 2)
    else:
        fp32_tflops = 10.0

    has_tc = cc_major >= 7
    if gdev.get("quant_tops") is not None and float(gdev["quant_tops"]) > 0.0:
        quant_tops = round(float(gdev["quant_tops"]), 2)
    elif cc_major > 0:
        quant_tops = round(fp32_tflops * (8.0 if has_tc else 4.0), 2)
    else:
        quant_tops = round(fp32_tflops * 2.5, 2)

    if gpu_arch.startswith("gfx"):
        gpu_isa = ("wmma", "fp16", "dp4a")
    elif "apple" in gpu_arch or "metal" in gpu_arch:
        gpu_isa = ("simdgroup_matrix", "fp16")
    else:
        gpu_isa = ("__dp4a", "tensor_core", "fp16") if has_tc else ("__dp4a",)
    quirks["gpu_fp32_tflops"] = fp32_tflops
    quirks["gpu_quant_tops"] = quant_tops
    slow_f2f = 0.25 if gpu_arch == "sm_61" else 1.0
    # Query cudaDevAttrMaxSharedMemoryPerMultiprocessor (fixes hardcoded 49152/102400 bug!)
    raw_smem = int(gdev.get("smem_per_sm_bytes") or 0)
    if raw_smem > 0:
        smem_sm = raw_smem
    elif arch_spec is not None:
        smem_sm = int(arch_spec.smem_per_sm_bytes)
    else:
        smem_sm = 98304 if gpu_arch == "sm_61" else (65536 if gpu_arch == "sm_75" else 102400)
    overhead = 340.0 if total_vram_mib <= 6144.0 else 650.0

    pid = profile_id or f"silicon-{gpu_arch}-{int(round(total_vram_mib))}m"
    prim_id = "uma" if is_uma else "vram"
    prim_kind = TierKind.UMA if is_uma else TierKind.VRAM
    pool_host = "unified_pool" if is_uma else "host_dram"
    pool_gpu = "unified_pool" if is_uma else "gpu_vram"

    tiers = {
        prim_id: TierSpec(
            prim_id, f"{gpu_name} {'UMA' if is_uma else 'VRAM'}", prim_kind,
            total_vram_mib, vram_bw, round(vram_lat_us, 4), 4096 if is_uma else 256, pool_gpu, bg_vram,
        ),
        "host_ram": TierSpec("host_ram", "Measured Host RAM", TierKind.HOST_RAM, total_ram_mib, host_bw, round(dram_lat_us, 4), 4096, pool_host, host_bg),
        "nvme": TierSpec("nvme", "NVMe Storage", TierKind.NVME, 1024.0 * 1024.0, nvme_bw_gbs, 40.0, 4096, "nvme0"),
    }
    edges = [
        InterconnectSpec("host_ram", prim_id, vram_bw if is_uma else pcie_h2d, zero_copy=is_uma, pinned_supported=True),
        InterconnectSpec(prim_id, "host_ram", vram_bw if is_uma else pcie_d2h, zero_copy=is_uma, pinned_supported=True),
        InterconnectSpec("nvme", "host_ram", nvme_bw_gbs, zero_copy=False, pinned_supported=False),
    ]
    tdp_dom = "soc" if is_uma else ("shared_chassis" if quirks.get("shared_tdp_detected") else "discrete")
    compute = {
        "gpu": ComputeUnitSpec("gpu", gpu_arch, prim_id, gpu_isa, fp32_tflops, quant_tops, regs_per_sm=65536, smem_per_sm_bytes=smem_sm, slow_f2f_ratio=slow_f2f, tdp_domain=tdp_dom),
        "cpu": ComputeUnitSpec("cpu", "x86_cpu", "host_ram", cpu_isa, max(0.2, logical_cpus * 0.08), max(0.4, logical_cpus * 0.16), tdp_domain=tdp_dom),
    }
    notes = [
        f"Measured VRAM={vram_bw:.2f} GB/s, Host={host_bw:.2f} GB/s, PCIe H2D={pcie_h2d:.2f} GB/s",
        f"PCIe alpha={pcie.get('alpha_us', 0.0):.2f} us, s_half={pcie.get('s_half_kib', 0.0):.1f} KiB",
        f"Contention k_cpu_dma={cont.get('k_cpu_dma', 1.0):.3f}, k_dma_cpu={cont.get('k_dma_cpu', 1.0):.3f}, k_cpu_d2h={cont.get('k_cpu_d2h', 1.0):.3f}",
    ]
    return VonNeumannProfile(
        profile_id=pid,
        name=f"Measured {gpu_name} ({gpu_arch})",
        description=f"Auto-calibrated {'UMA' if is_uma else 'discrete GPU'} profile from Layer 0 silicon probe",
        domain=HardwareDomain.UNIFIED_MEMORY if is_uma else HardwareDomain.DISCRETE_PCIE,
        tiers=tiers,
        interconnects=edges,
        compute_units=compute,
        thermal=thermal_env,
        runtime_overhead_mib=overhead,
        cpu_cores=logical_cpus,
        backend_quirks=quirks,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# 6. <=74-Column ASCII Summary Formatter
# ---------------------------------------------------------------------------


def _fit_line(text: str, width: int = 74) -> str:
    clean = text.replace("\u2014", "-").replace("\u2013", "-")
    return clean if len(clean) <= width else (clean[: width - 3] + "...")


def silicon_profile_to_ascii(data: dict[str, Any], max_width: int = 74) -> str:
    """Format a compact <=74-column ASCII summary of Layer 0 v1/v2 silicon probe results."""
    w = min(74, max(60, max_width))
    inner = w - 4
    border = "+" + "-" * (w - 2) + "+"

    def _row(s: str) -> str:
        clipped = _fit_line(s, inner)
        return f"| {clipped:<{inner}} |"

    derived = data.get("derived")
    if _needs_derived_upgrade(data, derived):
        derived = fit_silicon_parameters(data)
    elif not isinstance(derived, dict):
        derived = {}
    cpu = derived.get("cpu") or {}
    pcie = derived.get("pcie")
    cont = derived.get("contention")
    ovl = derived.get("overlap_tensor")
    ctrl = derived.get("gpu_control")
    gmem = derived.get("gpu_mem")
    therm = derived.get("thermal_coupling")
    gdev = data.get("gpu_device") or {}

    lines = [
        border,
        _row(f"ROOFLAB LAYER 0: SILICON SYSTEM ID (schema {data.get('schema_version', '2.0.0')})"),
        border,
    ]
    if data.get("gpu_available"):
        uma_tag = " UMA" if gdev.get("integrated") else ""
        vram_val = _unwrap_num(gdev.get("total_vram_mib"), 0.0) or 0.0
        gpu_line = f"GPU: {gdev.get('name', 'CUDA')} ({gdev.get('arch', 'sm_?')}{uma_tag}, {vram_val:.0f} MiB)"
    else:
        gpu_line = "GPU: none (CPU-only mode)"
    lines.append(_row(gpu_line))
    elapsed_v = _unwrap_num(data.get("elapsed_s"), 0.0) or 0.0
    lines.append(_row(f"CPU: {cpu.get('physical_cores', '?')}C/{cpu.get('logical_cpus', '?')}T | RAM={cpu.get('total_ram_mib', 0)} MiB | elapsed={elapsed_v:.1f}s"))
    lines.append(border)

    # Probe 1
    lines.append(_row("PROBE 1: CPU IMC, LOADED LATENCY & CACHE/TLB"))
    r_bw = _unwrap_num(cpu.get("peak_read_gbps"), 0.0) or 0.0
    w_bw = _unwrap_num(cpu.get("peak_write_gbps"), 0.0) or 0.0
    c_bw = _unwrap_num(cpu.get("peak_copy_gbps"), 0.0) or 0.0
    t_bw = _unwrap_num(cpu.get("peak_triad_gbps"), 0.0) or 0.0
    lines.append(_row(f"  STREAM ({cpu.get('best_read_threads', '?')}T): R={r_bw:.2f} W={w_bw:.2f} C={c_bw:.2f} T={t_bw:.2f} GB/s"))
    l1_s = f"{cpu['l1_ns']:.2f}" if cpu.get("l1_ns") is not None else "n/a"
    dr_s = f"{cpu['dram_ns']:.1f}" if cpu.get("dram_ns") is not None else "n/a"
    tlb_d = _unwrap_num(cpu.get("tlb_delta_ns"), 0.0) or 0.0
    row_m = _unwrap_num(cpu.get("row_miss_ratio"), 1.0) or 1.0
    lines.append(_row(f"  Chase: L1={l1_s}ns DRAM={dr_s}ns | TLB 4K-2M={tlb_d:+.2f}ns | row={row_m:.2f}x"))
    ll = cpu.get("loaded_latency") or {}
    if ll.get("ok") and ll.get("b_knee_20pct_gbps") is not None:
        lines.append(_row(f"  Loaded: B_sat={ll['b_sat_gbps']:.1f} B_k20={ll['b_knee_20pct_gbps']:.1f} GB/s | N_eff={ll['n_eff_lines']:.1f} lines"))
    dr = cpu.get("drama_row_conflict") or {}
    if dr.get("ok"):
        lines.append(_row(f"  DRAMA: hit={dr['t_row_hit_ns']:.1f}ns conf={dr['t_row_conflict_ns']:.1f}ns d={dr['row_conflict_delta_ns']:+.1f}ns"))

    # Probe 2
    if pcie:
        lines.append(border)
        lines.append(_row("PROBE 2: PCIE BUS (t = alpha + size / beta, PINNED)"))
        lines.append(_row(f"  H2D: a={pcie['alpha_us']:.2f}us b={pcie['beta_gbps']:.2f} GB/s s_half={pcie['s_half_kib']:.1f} KiB"))
        eff_s = f" | TLP={pcie['tlp_efficiency_h2d'] * 100.0:.1f}%" if pcie.get("tlp_efficiency_h2d") is not None else ""
        lines.append(_row(f"  D2H: b={pcie['beta_d2h_gbps']:.2f} | Dup={pcie['beta_duplex_gbps']:.2f} | Pin/Pag={pcie['pinned_vs_pageable_h2d_x']:.2f}x{eff_s}"))

    # Probe 3 + Overlap Tensor
    if cont:
        lines.append(border)
        lines.append(_row("PROBE 3: COUPLED IMC + PCIE-DMA CONTENTION & OVERLAP"))
        lines.append(_row(f"  H2D: k_cpu_dma={cont['k_cpu_dma']:.3f} k_dma_cpu={cont['k_dma_cpu']:.3f} sum={cont['combined_imc_gbps']:.2f} GB/s"))
        if cont.get("bw_d2h_solo_gbps") is not None:
            lines.append(_row(f"  D2H: k_cpu_d2h={cont['k_cpu_d2h']:.3f} k_d2h_cpu={cont['k_d2h_cpu']:.3f}"))
        if ovl:
            lines.append(_row(f"  Overlap: E_mem={ovl['e_mem_cpu_gpu']:.3f} S_ret={ovl['s_ret_cpu_gpu']:.3f} indep={ovl['memory_pools_independent']}"))

    # Probe 4
    if ctrl:
        lines.append(border)
        lines.append(_row("PROBE 4: SPLIT LOGGP CONTROL-PATH & CLOCK ALIGN"))
        if ctrl.get("o_s_stream_us") is not None:
            lines.append(_row(f"  Stream: o_s={ctrl['o_s_stream_us']:.2f}us g={ctrl.get('g_stream_us', 0.0):.2f}us | Graph: o_gl={ctrl.get('o_s_graph_us', 0.0):.2f}us g={ctrl.get('g_graph_us', 0.0):.2f}us"))
            cal_s = f" | align<={ctrl['clock_align_bound_ns']:.0f}ns" if ctrl.get("clock_align_bound_ns") is not None else ""
            lines.append(_row(f"  Event={ctrl.get('event_sync_us', 0.0):.2f}us | SyncRT={ctrl.get('stream_sync_rt_us', 0.0):.2f}us | D2H-4B={ctrl.get('d2h_4b_flag_us', 0.0):.2f}us{cal_s}"))
        elif ctrl.get("flash_attn_long_ctx_us") is not None:
            lines.append(_row(f"  FLASH_ATTN_EXT long-ctx: {ctrl['flash_attn_long_ctx_us']:.2f}us (kv={ctrl.get('flash_attn_long_ctx_kv_len') or '?'})"))

    # Probe 5
    if gmem:
        lines.append(border)
        lines.append(_row("PROBE 5: GPU MEMORY CONTROLLER"))
        al_s = " [ALIASED]" if gmem.get("vram_aliased_flag") else ""
        gr = _unwrap_num(gmem.get("peak_read_gbps"), 0.0) or 0.0
        gw = _unwrap_num(gmem.get("peak_write_gbps"), 0.0) or 0.0
        gc = _unwrap_num(gmem.get("peak_copy_gbps"), 0.0) or 0.0
        gs32 = _unwrap_num(gmem.get("coalesce_penalty_s32"), 1.0) or 1.0
        lines.append(_row(f"  VRAM BW: R={gr:.2f} W={gw:.2f} C={gc:.2f} GB/s | s32={gs32:.2f}x{al_s}"))
        gl1 = f"{gmem['l1_ns']:.1f}" if gmem.get("l1_ns") is not None else "n/a"
        gvr = f"{gmem['vram_ns']:.1f}" if gmem.get("vram_ns") is not None else "n/a"
        gcyc = _unwrap_num(gmem.get("vram_cycles"), 0.0) or 0.0
        l2_s = f" | L2_R={gmem['l2_peak_read_gbps']:.1f} GB/s" if gmem.get("l2_peak_read_gbps") is not None else ""
        lines.append(_row(f"  Warp chase: L1={gl1}ns VRAM={gvr}ns ({gcyc:.0f} cyc){l2_s}"))

    # Probe 6
    if therm:
        lines.append(border)
        lines.append(_row("PROBE 6: CROSS-DOMAIN POWER / THERMAL COUPLING"))
        c_ret = f"{therm['cpu_clock_retention_under_both']:.3f}" if therm["cpu_clock_retention_under_both"] is not None else "n/a"
        g_ret = f"{therm['gpu_clock_retention_under_both']:.3f}" if therm["gpu_clock_retention_under_both"] is not None else "n/a"
        tdp_s = "YES" if therm["shared_tdp_detected"] else "NO"
        lines.append(_row(f"  Clk ret (both): CPU={c_ret} GPU={g_ret} | Shared-TDP={tdp_s}"))
        ct_s = f"{therm['cpu_temp_peak_c']:.0f}C" if therm["cpu_temp_peak_c"] is not None else "n/a"
        gt_s = f"{therm['gpu_temp_peak_c']:.0f}C" if therm["gpu_temp_peak_c"] is not None else "n/a"
        pw_s = f"{therm['gpu_power_peak_w']:.1f}W" if therm["gpu_power_peak_w"] is not None else "n/a"
        lines.append(_row(f"  Peaks: CPU_T={ct_s} GPU_T={gt_s} GPU_P={pw_s}"))

    lines.append(border)
    return "\n".join(lines) + "\n"


from .roofline_probe import detect_host_silicon, synthesize_silicon_profile_json  # noqa: E402, F401
