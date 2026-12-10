"""Parallel crash-isolated test-backend-ops sharder and all-in-one slice A/B gate."""

from __future__ import annotations

import concurrent.futures
import ctypes
import hashlib
import os
import re
import shlex
import signal
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

DEFAULT_NVML_VRAM_POLL_INTERVAL_MS: int = 50
MIN_SAFE_NVML_POLL_INTERVAL_MS: int = 25
DEFAULT_AUTO_VRAM_CAP_FALLBACK_MIB: float = 24576.0


class _NvmlMemInfoV1(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class _NvmlMemInfoV2(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint),
        ("total", ctypes.c_ulonglong),
        ("reserved", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class NvmlVramPoller:
    """Zero-fork 50 ms ctypes libnvidia-ml.so.1 VRAM poller (nvmlDeviceGetMemoryInfo).

    Replaces heavy 500 ms nvidia-smi subprocess forks so transient verify-batch VRAM spikes
    (10-150 ms) that cross the 144 MiB CUDA-Graph skip_low_vram cliff are captured cleanly.
    """

    def __init__(self, device_index: int = 0) -> None:
        self.device_index = int(device_index)
        self.available = False
        self._lib: Any = None
        self._handle: Any = None
        self._initialized = False

    def open(self) -> bool:
        for lib_name in ("libnvidia-ml.so.1", "libnvidia-ml.so"):
            try:
                self._lib = ctypes.CDLL(lib_name)
                break
            except OSError:
                self._lib = None
        if self._lib is None:
            return False
        init_fn = getattr(self._lib, "nvmlInit_v2", None) or getattr(self._lib, "nvmlInit", None)
        if init_fn is None or init_fn() != 0:
            self._lib = None
            return False
        self._initialized = True
        get_h = getattr(self._lib, "nvmlDeviceGetHandleByIndex_v2", None) or getattr(
            self._lib, "nvmlDeviceGetHandleByIndex", None
        )
        if get_h is None:
            self.close()
            return False
        handle = ctypes.c_void_p()
        if get_h(ctypes.c_uint(self.device_index), ctypes.byref(handle)) != 0:
            self.close()
            return False
        self._handle = handle
        self.available = True
        return True

    def sample_vram_mib(self) -> tuple[float | None, float | None]:
        """Return (used_mib, free_mib) via direct NVML C-API ioctl (zero fork)."""
        if not self.available or self._lib is None or self._handle is None:
            return (None, None)
        mem2_fn = getattr(self._lib, "nvmlDeviceGetMemoryInfo_v2", None)
        if mem2_fn is not None:
            m2 = _NvmlMemInfoV2()
            m2.version = (2 << 24) | ctypes.sizeof(_NvmlMemInfoV2)
            if mem2_fn(self._handle, ctypes.byref(m2)) == 0:
                mib = 1024.0 * 1024.0
                return (round(float(m2.used) / mib, 2), round(float(m2.free) / mib, 2))
        mem1_fn = getattr(self._lib, "nvmlDeviceGetMemoryInfo", None)
        if mem1_fn is not None:
            m1 = _NvmlMemInfoV1()
            if mem1_fn(self._handle, ctypes.byref(m1)) == 0:
                mib = 1024.0 * 1024.0
                return (round(float(m1.used) / mib, 2), round(float(m1.free) / mib, 2))
        return (None, None)

    def close(self) -> None:
        if self._initialized and self._lib is not None:
            shut_fn = getattr(self._lib, "nvmlShutdown", None)
            if shut_fn is not None:
                try:
                    shut_fn()
                except Exception:
                    pass
        self._initialized = False
        self.available = False
        self._handle = None
        self._lib = None


def _is_mocked_callable(fn: Any) -> bool:
    mod = str(getattr(type(fn), "__module__", ""))
    return mod.startswith("unittest.mock") or hasattr(fn, "assert_called")


def _open_nvml_vram_poller(device_index: int = 0) -> NvmlVramPoller | None:
    """Open live NVML C-API poller unless unavailable or sample_telemetry is unit-test mocked."""
    if _is_mocked_callable(sample_telemetry):
        return None
    poller = NvmlVramPoller(device_index=device_index)
    if poller.open():
        return poller
    return None

try:
    import resource
except ImportError:  # pragma: no cover - Windows fallback
    resource = None  # type: ignore[assignment]

from .gate_policy import GatePolicy
from .perf_gate import (
    DEFAULT_VRAM_POLL_INTERVAL_MS,
    MIN_SAFE_VRAM_POLL_INTERVAL_MS,
    MIN_WARMUP_TOKENS_T2_FLOOR,
    _read_proc_memavailable_gib,
    check_page_cache_headroom,
    read_proc_majflt,
)
from .stats_gate import (
    ab_stats_to_dict,
    ab_stats_to_markdown,
    adaptive_stop_decision,
    analyze_paired_ab,
    binary_sha256,
    build_balanced_ab_schedule,
    build_min_reload_schedule,
    sample_telemetry,
    wait_for_cooldown,
)

HEAVY_OP_WEIGHTS: dict[str, int] = {
    "MUL_MAT": 100,
    "MUL_MAT_ID": 90,
    "FLASH_ATTN_EXT": 85,
    "FLASH_ATTN_BACK": 70,
    "CPY": 60,
    "GET_ROWS": 55,
    "SET_ROWS": 55,
    "GLU": 50,
    "SWIGLU_OAI": 45,
    "ROPE": 45,
    "SSM_CONV": 40,
    "GATED_DELTA_NET": 40,
    "CONV_2D": 40,
    "CONV_2D_DW": 35,
    "SOFT_MAX": 35,
    "RMS_NORM": 30,
    "NORM": 30,
    "ADD": 25,
    "MUL": 25,
    "MOE_REDUCE": 25,
}

PASSED_RE = re.compile(r"(\d+)\s*/\s*(\d+)\s+tests?\s+passed", re.IGNORECASE)
DEFAULT_METRIC_RE = re.compile(
    r"(?:eval time[^\n]*?(\d+(?:\.\d+)?)\s+tokens per second"
    r"|(\d+(?:\.\d+)?)\s*(?:tok/s|t/s)\b"
    r"|metric\s*=\s*(\d+(?:\.\d+)?))",
    re.IGNORECASE,
)


def _disable_core_dumps() -> None:
    if resource is None:
        return
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except Exception:
        pass


def parse_list_ops_output(text: str) -> list[str]:
    """Parse `test-backend-ops --list-ops` stdout into a clean deduplicated op list."""
    ops: list[str] = []
    seen: set[str] = set()
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.lower().startswith("ggml operations") or line.lower().startswith("usage"):
            continue
        tok = line.split()[0]
        if re.fullmatch(r"[A-Z0-9_]+", tok) and tok not in seen:
            seen.add(tok)
            ops.append(tok)
    return ops


def discover_backend_ops(binary: str | Path, timeout_s: float = 15.0) -> list[str]:
    """Query available GGML ops from `test-backend-ops --list-ops` (0% GPU load)."""
    res = subprocess.run(
        [str(binary), "--list-ops"],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        start_new_session=True,
        check=False,
    )
    return parse_list_ops_output(res.stdout + "\n" + res.stderr)


def partition_ops_balanced(ops: list[str], n_shards: int) -> list[list[str]]:
    """LPT-balanced op sharding so heavy ops (MUL_MAT, FLASH_ATTN_EXT, etc.) run in separate shards."""
    k = max(1, min(int(n_shards), max(1, len(ops))))
    shards: list[list[str]] = [[] for _ in range(k)]
    loads = [0] * k
    ranked = sorted(ops, key=lambda op: (-HEAVY_OP_WEIGHTS.get(op, 5), op))
    for op in ranked:
        idx = min(range(k), key=lambda i: (loads[i], len(shards[i]), i))
        shards[idx].append(op)
        loads[idx] += HEAVY_OP_WEIGHTS.get(op, 5)
    return [s for s in shards if s]


def parse_passed_counts(output: str) -> tuple[int, int]:
    """Sum all `X/Y tests passed` summary lines emitted by test-backend-ops."""
    passed = 0
    total = 0
    for m in PASSED_RE.finditer(output):
        passed += int(m.group(1))
        total += int(m.group(2))
    return passed, total


@dataclass
class ShardResult:
    shard_id: int
    ops: list[str]
    returncode: int
    elapsed_s: float
    tests_passed: int
    tests_total: int
    ok: bool
    error_tail: str = ""


@dataclass
class ShardedTestReport:
    binary: str
    binary_sha256: str
    backend: str
    mode: str
    workers: int
    total_ops: int
    tests_passed: int
    tests_total: int
    wall_time_s: float
    all_passed: bool
    failed_shards: list[int]
    shards: list[ShardResult] = field(default_factory=list)


def _run_one_shard(
    binary: str,
    backend: str,
    shard_id: int,
    ops: list[str],
    extra_args: list[str],
    omp_threads: int,
    timeout_s: float,
) -> ShardResult:
    cmd = [binary, "test", "-b", backend]
    if ops:
        cmd.extend(["-o", ",".join(ops)])
    cmd.extend(extra_args)

    env = dict(os.environ)
    if omp_threads > 0:
        env["OMP_NUM_THREADS"] = str(omp_threads)

    t0 = time.perf_counter()
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env=env,
            timeout=timeout_s,
            start_new_session=True,
            check=False,
        )
        elapsed = time.perf_counter() - t0
        combined = (res.stdout or "") + "\n" + (res.stderr or "")
        passed, total = parse_passed_counts(combined)
        ok = res.returncode == 0
        tail = ""
        if not ok:
            lines = [ln for ln in combined.splitlines() if ln.strip()]
            tail = "\n".join(lines[-12:])
        return ShardResult(
            shard_id=shard_id,
            ops=ops,
            returncode=res.returncode,
            elapsed_s=round(elapsed, 3),
            tests_passed=passed,
            tests_total=total,
            ok=ok,
            error_tail=tail,
        )
    except subprocess.TimeoutExpired as exc:
        elapsed = time.perf_counter() - t0
        return ShardResult(
            shard_id=shard_id,
            ops=ops,
            returncode=124,
            elapsed_s=round(elapsed, 3),
            tests_passed=0,
            tests_total=0,
            ok=False,
            error_tail=f"TIMEOUT after {timeout_s:.1f}s: {exc}",
        )


def run_sharded_backend_ops(
    binary: str | Path,
    backend: str = "CPU",
    workers: int = 6,
    ops_override: list[str] | None = None,
    mode: str = "auto",
    extra_args: list[str] | None = None,
    timeout_per_shard_s: float = 600.0,
) -> ShardedTestReport:
    """Run test-backend-ops with crash-isolated parallel CPU sharding and safe serial GPU execution."""
    bin_path = Path(binary)
    bin_info = binary_sha256(bin_path)
    extra = list(extra_args or [])
    is_gpu = backend.upper().startswith(("CUDA", "ROCM", "HIP", "VULKAN", "MTL", "SYCL"))

    # GPU backends always stay single-worker to avoid 4 GiB VRAM collisions.
    # On CPU, `auto` uses native `-j <workers>` so 100 pct of ops + composite graph tests
    # (MOE_REDUCE, TOPK_MOE, etc.) run at full parallel speed; pass mode="shard" for
    # multi-process crash isolation across --list-ops buckets.
    effective_workers = 1 if is_gpu else max(1, int(workers))
    if mode == "auto":
        effective_mode = "native"
    else:
        effective_mode = mode

    t_start = time.perf_counter()

    if effective_mode == "native":
        native_extra = list(extra)
        if not is_gpu and effective_workers > 1 and "-j" not in native_extra:
            native_extra.extend(["-j", str(effective_workers)])
        ops_list = list(ops_override or [])
        sr = _run_one_shard(
            str(bin_path),
            backend,
            shard_id=0,
            ops=ops_list,
            extra_args=native_extra,
            omp_threads=0,
            timeout_s=timeout_per_shard_s,
        )
        wall = time.perf_counter() - t_start
        return ShardedTestReport(
            binary=str(bin_path),
            binary_sha256=bin_info["sha256"],
            backend=backend,
            mode="native",
            workers=effective_workers,
            total_ops=len(ops_list),
            tests_passed=sr.tests_passed,
            tests_total=sr.tests_total,
            wall_time_s=round(wall, 3),
            all_passed=sr.ok,
            failed_shards=[] if sr.ok else [0],
            shards=[sr],
        )

    ops_list = list(ops_override) if ops_override else discover_backend_ops(bin_path)
    if not ops_list:
        # Fallback if binary does not support --list-ops
        sr = _run_one_shard(str(bin_path), backend, 0, [], extra, omp_threads=0, timeout_s=timeout_per_shard_s)
        wall = time.perf_counter() - t_start
        return ShardedTestReport(
            binary=str(bin_path),
            binary_sha256=bin_info["sha256"],
            backend=backend,
            mode="single_fallback",
            workers=1,
            total_ops=0,
            tests_passed=sr.tests_passed,
            tests_total=sr.tests_total,
            wall_time_s=round(wall, 3),
            all_passed=sr.ok,
            failed_shards=[] if sr.ok else [0],
            shards=[sr],
        )

    shards = partition_ops_balanced(ops_list, effective_workers)
    # Limit per-shard OpenMP threads so N parallel shards do not oversubscribe CPU cores
    omp_per_shard = max(1, (os.cpu_count() or 6) // max(1, len(shards)))

    results: list[ShardResult] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(shards)) as pool:
        futs = [
            pool.submit(
                _run_one_shard,
                str(bin_path),
                backend,
                sid,
                shard_ops,
                extra,
                omp_per_shard,
                timeout_per_shard_s,
            )
            for sid, shard_ops in enumerate(shards)
        ]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())

    results.sort(key=lambda r: r.shard_id)
    wall = time.perf_counter() - t_start
    total_passed = sum(r.tests_passed for r in results)
    total_tests = sum(r.tests_total for r in results)
    failed = [r.shard_id for r in results if not r.ok]

    return ShardedTestReport(
        binary=str(bin_path),
        binary_sha256=bin_info["sha256"],
        backend=backend,
        mode="shard",
        workers=len(shards),
        total_ops=len(ops_list),
        tests_passed=total_passed,
        tests_total=total_tests,
        wall_time_s=round(wall, 3),
        all_passed=(len(failed) == 0),
        failed_shards=failed,
        shards=results,
    )


def sharded_report_to_dict(rep: ShardedTestReport) -> dict[str, Any]:
    return asdict(rep)


def _extract_metric(text: str, regex: str | None = None) -> float:
    pat = re.compile(regex, re.IGNORECASE) if regex else DEFAULT_METRIC_RE
    matches = list(pat.finditer(text))
    if not matches:
        raise ValueError(f"Metric regex did not match command output: {pat.pattern}")
    last = matches[-1]
    for grp in last.groups():
        if grp is not None:
            return float(grp)
    return float(last.group(0))


def _extract_parity_hash(text: str, parity_regex: str | None = None) -> str | None:
    if parity_regex:
        m = re.search(parity_regex, text, re.DOTALL)
        if m is None:
            return None
        payload = m.group(1) if m.groups() else m.group(0)
    else:
        payload = text
    return hashlib.sha256(payload.encode("utf-8", errors="replace")).hexdigest()


def _read_system_swap_used_kb() -> int:
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return 0
    kv: dict[str, int] = {}
    for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1].isdigit():
            kv[parts[0].rstrip(":")] = int(parts[1])
    return max(0, kv.get("SwapTotal", 0) - kv.get("SwapFree", 0))


def _read_proc_vm_swap_kb(pid: int) -> int:
    """Read per-process VmSwap (kB) from /proc/<pid>/status; returns 0 if unavailable."""
    status_path = Path(f"/proc/{int(pid)}/status")
    try:
        text = status_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return 0
    m = re.search(r"^VmSwap:\s+(\d+)\s+kB", text, re.M)
    return int(m.group(1)) if m else 0


def _terminate_proc_group(proc: subprocess.Popen[str]) -> None:
    try:
        if hasattr(os, "killpg"):
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass


def _resolve_auto_vram_cap_mib(nvml_poller: NvmlVramPoller | None) -> tuple[float, str]:
    """Auto-detect GPU VRAM capacity (MiB) instead of hardcoding retired 3900 MiB caps."""
    if nvml_poller is not None and bool(getattr(nvml_poller, "available", False)):
        lib = getattr(nvml_poller, "_lib", None)
        handle = getattr(nvml_poller, "_handle", None)
        if lib is not None and handle is not None:
            mib = 1024.0 * 1024.0
            mem2_fn = getattr(lib, "nvmlDeviceGetMemoryInfo_v2", None)
            if mem2_fn is not None:
                m2 = _NvmlMemInfoV2()
                m2.version = (2 << 24) | ctypes.sizeof(_NvmlMemInfoV2)
                if mem2_fn(handle, ctypes.byref(m2)) == 0 and m2.total > 0:
                    return round(float(m2.total) / mib, 1), "auto_nvml"
            mem1_fn = getattr(lib, "nvmlDeviceGetMemoryInfo", None)
            if mem1_fn is not None:
                m1 = _NvmlMemInfoV1()
                if mem1_fn(handle, ctypes.byref(m1)) == 0 and m1.total > 0:
                    return round(float(m1.total) / mib, 1), "auto_nvml"
    try:
        from .roofline_probe import detect_host_silicon

        host = detect_host_silicon()
        v_mib = host.get("vram_usable_mib") or host.get("vram_total_mib")
        if v_mib is not None and float(v_mib) > 0.0:
            return round(float(v_mib), 1), "auto_silicon_probe"
    except Exception:
        pass
    return DEFAULT_AUTO_VRAM_CAP_FALLBACK_MIB, "auto_fallback"


def _exec_gate_cmd(
    cmd: list[str],
    extra_env: dict[str, str],
    timeout_s: float,
    *,
    vram_poll_interval_ms: int = DEFAULT_VRAM_POLL_INTERVAL_MS,
    nvml_poller: NvmlVramPoller | None = None,
    telemetry_sink: list[dict[str, Any]] | None = None,
    gate_t0_perf: float | None = None,
) -> tuple[int, str, float, float | None, int, int]:
    env = dict(os.environ)
    env.update(extra_env)
    use_nvml = nvml_poller is not None and bool(getattr(nvml_poller, "available", False))
    min_poll_s = 0.02 if use_nvml else 0.05
    poll_s = max(min_poll_s, float(vram_poll_interval_ms) / 1000.0)
    swap_before = _read_system_swap_used_kb()
    ru_before = resource.getrusage(resource.RUSAGE_CHILDREN) if resource is not None else None
    t0_ref = gate_t0_perf if gate_t0_perf is not None else time.perf_counter()

    vram_samples: list[float] = []
    proc_swap_samples: list[int] = []
    proc_majflt_samples: list[int] = []
    stop_evt = threading.Event()
    pid_box: list[int | None] = [None]

    def _sample_vram_once() -> float | None:
        now_ms = round((time.perf_counter() - t0_ref) * 1000.0, 3)
        if use_nvml and nvml_poller is not None:
            used_m, _free_m = nvml_poller.sample_vram_mib()
            if telemetry_sink is not None:
                fields_fn = getattr(nvml_poller, "sample_telemetry_fields", None)
                if callable(fields_fn):
                    extra = fields_fn()
                    if isinstance(extra, dict) and extra:
                        telemetry_sink.append({"t_ms": now_ms, **extra})
            if used_m is not None:
                return float(used_m)
            return None
        tel = sample_telemetry()
        if isinstance(tel, dict):
            v = tel.get("gpu_vram_used_mib")
            if telemetry_sink is not None:
                telemetry_sink.append({"t_ms": now_ms, **tel})
        else:
            v = getattr(tel, "gpu_vram_used_mib", None)
            if telemetry_sink is not None and tel is not None:
                telemetry_sink.append({"t_ms": now_ms, "gpu_vram_used_mib": v})
        return float(v) if v is not None else None

    def _poll() -> None:
        while not stop_evt.wait(poll_s):
            try:
                v = _sample_vram_once()
                if v is not None:
                    vram_samples.append(v)
                cpid = pid_box[0]
                if cpid is not None:
                    proc_swap_samples.append(_read_proc_vm_swap_kb(cpid))
                    mf = read_proc_majflt(cpid)
                    if mf is not None:
                        proc_majflt_samples.append(mf)
            except Exception:
                pass

    t_poller = threading.Thread(target=_poll, daemon=True)
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    pid_box[0] = proc.pid
    t_poller.start()
    try:
        try:
            stdout_txt, stderr_txt = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            _terminate_proc_group(proc)
            try:
                proc.communicate(timeout=5.0)
            except Exception:
                pass
            raise
    finally:
        stop_evt.set()
        t_poller.join(timeout=1.0)

    elapsed = time.perf_counter() - t0
    ru_after = resource.getrusage(resource.RUSAGE_CHILDREN) if resource is not None else None
    try:
        v_end = _sample_vram_once()
        if v_end is not None:
            vram_samples.append(v_end)
    except Exception:
        pass

    swap_after = _read_system_swap_used_kb()
    host_swap_delta = max(0, swap_after - swap_before)
    proc_swap_max = max(proc_swap_samples) if proc_swap_samples else 0
    swap_delta_kb = max(host_swap_delta, proc_swap_max)

    ru_majflt_delta = (
        max(0, int(ru_after.ru_majflt - ru_before.ru_majflt))
        if (ru_after is not None and ru_before is not None)
        else 0
    )
    proc_majflt_max = max(proc_majflt_samples) if proc_majflt_samples else 0
    majflt_delta = max(ru_majflt_delta, proc_majflt_max)

    combined = (stdout_txt or "") + ("\n" + stderr_txt if stderr_txt else "")
    vram_mib = max(vram_samples) if vram_samples else None
    rc = int(proc.returncode if proc.returncode is not None else -1)
    return rc, combined, elapsed, vram_mib, swap_delta_kb, majflt_delta


def run_oneshot_gate(
    label: str,
    cmd_off: list[str],
    cmd_on: list[str],
    kill_switch: str | None = None,
    binary_path: str | Path | None = None,
    pairs: int = 4,
    adaptive_max_pairs: int = 0,
    metric_regex: str | None = None,
    lower_is_better: bool = False,
    noise_floor_pct: float | None = None,
    check_parity: bool = False,
    parity_regex: str | None = None,
    vram_cap_mib: float = 0.0,
    cooldown: bool = True,
    max_cpu_temp: float = 80.0,
    max_wait_s: float = 30.0,
    test_cmd: list[str] | None = None,
    timeout_per_run_s: float = 300.0,
    *,
    start_with: str = "AB",
    vram_poll_interval_ms: int | None = None,
    warmup_tokens: int = MIN_WARMUP_TOKENS_T2_FLOOR,
    model_gib: float | None = None,
    cache_ram_gib: float = 0.0,
    avail_ram_gib: float | None = None,
    allow_no_vram: bool = False,
    max_majflt_delta: int | None = None,
    deterministic_moe_commit: bool = False,
    separate_parity_arm: bool = True,
    use_nvml_capi: bool = True,
    min_reload: bool = False,
    execute_warmup_pass: bool | None = None,
    warmup_cmd_off: list[str] | None = None,
    warmup_cmd_on: list[str] | None = None,
    policy: GatePolicy | None = None,
    persistent_group_runner: Callable[[list[str], dict[str, str], int, list[dict[str, Any]]], list[tuple[int, str, float, float | None, int, int]]] | None = None,
) -> dict[str, Any]:
    """Execute one-shot provenance + test + cooldown + separated parity lab & async prod AB/BA gate.

    Supports:
      - Auto-detected VRAM capacity when `vram_cap_mib <= 0` (replaces retired 3900 MiB default).
      - `min_reload=True`: grouped `A|BB|AA|BB|AA|BB|A` schedule (7 loads instead of 12 for N=6).
      - Real warmup pass execution (`warmup_cmd_*` or `execute_warmup_pass=True`) + env propagation.
      - Live telemetry sample + `iter_windows_ms` forwarding into `analyze_paired_ab` (`VOID_CONFOUND`).
    """
    max_pairs = max(int(pairs), int(adaptive_max_pairs)) if adaptive_max_pairs > 0 else int(pairs)
    sched = (
        build_min_reload_schedule(max_pairs, start_with=start_with)
        if min_reload
        else build_balanced_ab_schedule(max_pairs, start_with=start_with)
    )

    nvml_poller: NvmlVramPoller | None = _open_nvml_vram_poller() if use_nvml_capi else None
    using_nvml = nvml_poller is not None and bool(getattr(nvml_poller, "available", False))
    vram_backend = "nvml_capi" if using_nvml else "nvidia_smi_fallback"
    default_poll_ms = DEFAULT_NVML_VRAM_POLL_INTERVAL_MS if using_nvml else DEFAULT_VRAM_POLL_INTERVAL_MS
    safe_poll_floor_ms = MIN_SAFE_NVML_POLL_INTERVAL_MS if using_nvml else MIN_SAFE_VRAM_POLL_INTERVAL_MS
    poll_ms = int(default_poll_ms if vram_poll_interval_ms is None else vram_poll_interval_ms)
    if poll_ms <= 0:
        if nvml_poller is not None:
            nvml_poller.close()
        raise ValueError("vram_poll_interval_ms must be positive")
    req_warmup = int(warmup_tokens)
    eff_warmup = max(MIN_WARMUP_TOKENS_T2_FLOOR, req_warmup)

    if float(vram_cap_mib) <= 0.0:
        eff_vram_cap_mib, vram_cap_source = _resolve_auto_vram_cap_mib(nvml_poller)
    else:
        eff_vram_cap_mib, vram_cap_source = float(vram_cap_mib), "explicit"

    should_run_warmup_pass = (
        warmup_cmd_off is not None
        or warmup_cmd_on is not None
        or execute_warmup_pass is True
        or (execute_warmup_pass is None and (min_reload or (policy is not None and policy.require_real_warmup)))
    )

    warnings_list: list[str] = []
    if sched["first_arm_imbalance_warning"] and sched.get("warning"):
        warnings_list.append(str(sched["warning"]))
    if poll_ms < safe_poll_floor_ms:
        warnings_list.append(
            f"vram_poll_interval_ms={poll_ms} < {safe_poll_floor_ms} ms observer-safe floor "
            f"({vram_backend}); prefer {default_poll_ms} ms."
        )
    if req_warmup < MIN_WARMUP_TOKENS_T2_FLOOR:
        warnings_list.append(
            f"warmup_tokens={req_warmup} clamped up to T2 floor {MIN_WARMUP_TOKENS_T2_FLOOR}."
        )
    if not check_parity:
        warnings_list.append("check_parity=False: BIT_EXACT output parity not enforced on this run.")
    if deterministic_moe_commit:
        warnings_list.append(
            "deterministic_moe_commit=True forces ORION_MOE_DETERMINISTIC_COMMIT=1 on timed A/B runs "
            "(lab determinism mode; disables production async DMA overlap)."
        )

    pc_headroom: dict[str, Any] | None = None
    if model_gib is not None:
        eff_avail = avail_ram_gib if avail_ram_gib is not None else _read_proc_memavailable_gib()
        if eff_avail is not None:
            pc_headroom = check_page_cache_headroom(
                model_gib=float(model_gib),
                cache_ram_gib=float(cache_ram_gib),
                avail_ram_gib=float(eff_avail),
            )
            if pc_headroom["thrash_risk"]:
                warnings_list.append(
                    f"PAGE_CACHE_THRASH_RISK: deficit={pc_headroom['deficit_gib']} GiB "
                    f"(recommended_cache_ram_gib={pc_headroom['recommended_cache_ram_gib']})."
                )

    run_separate_parity = bool(check_parity and separate_parity_arm and not deterministic_moe_commit)
    perf_commit_mode = "deterministic_lab" if deterministic_moe_commit else "async_prod"

    report: dict[str, Any] = {
        "label": label,
        "kill_switch": kill_switch,
        "binary_provenance": None,
        "pre_test": None,
        "cooldown": None,
        "schedule": sched,
        "vram_poll_interval_ms": poll_ms,
        "vram_poller_backend": vram_backend,
        "observer_safe_polling": bool(poll_ms >= safe_poll_floor_ms),
        "perf_arm_moe_commit_mode": perf_commit_mode,
        "deterministic_moe_commit": bool(deterministic_moe_commit),
        "separate_parity_arm": run_separate_parity,
        "parity_arm": None,
        "warmup_tokens": eff_warmup,
        "warmup_t2_floor_tokens": MIN_WARMUP_TOKENS_T2_FLOOR,
        "warmup_clamped_to_t2_floor": bool(req_warmup < MIN_WARMUP_TOKENS_T2_FLOOR),
        "warmup": {"tokens": eff_warmup, "executed": False, "mode": "env_only", "runs": []},
        "min_reload": bool(min_reload),
        "n_loads": int(sched.get("n_loads", 2 * max_pairs)),
        "loads_saved": int(sched.get("loads_saved", 0)),
        "load_sequence": sched.get("load_sequence"),
        "page_cache_headroom": pc_headroom,
        "pairs_executed": 0,
        "off_values": [],
        "on_values": [],
        "pair_order": [],
        "parity_checked": check_parity,
        "parity_exact": True if check_parity else None,
        "parity_status": "BIT_EXACT" if check_parity else "NOT_RUN",
        "parity_mismatches": [],
        "peak_vram_mib": 0.0,
        "vram_telemetry_seen": False,
        "vram_cap_mib": round(eff_vram_cap_mib, 1),
        "vram_cap_source": vram_cap_source,
        "max_swap_delta_kb": 0,
        "max_majflt_delta": 0,
        "max_majflt_cap": max_majflt_delta,
        "total_majflt_delta": 0,
        "per_run_majflt": [],
        "position_bias": None,
        "stats": None,
        "adaptive": None,
        "warnings": warnings_list,
        "gate_passed": False,
        "failure_reasons": [],
    }

    try:
        if binary_path:
            report["binary_provenance"] = binary_sha256(binary_path)

        if test_cmd:
            try:
                rc, out, elapsed, _, _, _ = _exec_gate_cmd(
                    test_cmd, {}, timeout_s=timeout_per_run_s,
                    vram_poll_interval_ms=poll_ms, nvml_poller=nvml_poller,
                )
            except subprocess.TimeoutExpired:
                report["pre_test"] = {"cmd": test_cmd, "returncode": 124, "elapsed_s": round(float(timeout_per_run_s), 3)}
                report["failure_reasons"].append(f"PRE_TEST_TIMEOUT ({timeout_per_run_s}s)")
                return report
            report["pre_test"] = {"cmd": test_cmd, "returncode": rc, "elapsed_s": round(elapsed, 3)}
            if rc != 0:
                report["failure_reasons"].append(f"PRE_TEST_FAILED (rc={rc})")
                report["pre_test"]["tail"] = "\n".join(out.splitlines()[-10:])
                return report

        if cooldown:
            report["cooldown"] = wait_for_cooldown(max_cpu_temp_c=max_cpu_temp, max_wait_s=max_wait_s)

        off_vals: list[float] = []
        on_vals: list[float] = []
        executed_orders: list[str] = []
        peak_vram = 0.0
        saw_vram_telemetry = False
        max_swap_delta = 0
        max_majflt = 0
        total_majflt = 0
        collected_tel_samples: list[dict[str, Any]] = []
        iter_windows_ms: list[tuple[float, float]] = []
        gate_t0_perf = time.perf_counter()

        # Execute real warmup passes when requested so cold startup / graph capture stays untimed.
        if should_run_warmup_pass:
            warmup_runs_info: list[dict[str, Any]] = []
            for side in ("OFF", "ON"):
                w_cmd = (warmup_cmd_off if side == "OFF" else warmup_cmd_on) or (cmd_off if side == "OFF" else cmd_on)
                w_env: dict[str, str] = {
                    "ORION_GATE_WARMUP_TOKENS": str(eff_warmup),
                    "ROOFLAB_WARMUP_TOKENS": str(eff_warmup),
                    "ORION_GATE_WARMUP_ONLY": "1",
                }
                if "ORION_MOE_DETERMINISTIC_COMMIT" not in os.environ:
                    w_env["ORION_MOE_DETERMINISTIC_COMMIT"] = "1" if deterministic_moe_commit else "0"
                if kill_switch:
                    w_env[kill_switch] = "1" if side == "OFF" else "0"
                try:
                    w_rc, _w_out, w_el, w_vram, w_swap, _w_mf = _exec_gate_cmd(
                        w_cmd,
                        w_env,
                        timeout_s=timeout_per_run_s,
                        vram_poll_interval_ms=poll_ms,
                        nvml_poller=nvml_poller,
                    )
                except subprocess.TimeoutExpired:
                    report["failure_reasons"].append(f"WARMUP_TIMEOUT side={side} ({timeout_per_run_s}s)")
                    return report
                if w_vram is not None:
                    saw_vram_telemetry = True
                    peak_vram = max(peak_vram, float(w_vram))
                max_swap_delta = max(max_swap_delta, w_swap)
                warmup_runs_info.append({"side": side, "rc": w_rc, "elapsed_s": round(w_el, 3)})
                if w_rc != 0:
                    report["failure_reasons"].append(f"WARMUP_FAILED side={side} rc={w_rc}")
                    return report
            report["warmup"] = {
                "tokens": eff_warmup,
                "executed": True,
                "mode": "dedicated_warmup_cmd" if (warmup_cmd_off or warmup_cmd_on) else "pre_pass",
                "runs": warmup_runs_info,
            }

        # Dedicated deterministic parity lab arm (ORION_MOE_DETERMINISTIC_COMMIT=1),
        # completely separated from timed async production performance A/B runs (=0).
        if run_separate_parity:
            par_hashes: dict[str, str | None] = {}
            for side in ("OFF", "ON"):
                cmd = cmd_off if side == "OFF" else cmd_on
                env_par: dict[str, str] = {}
                if "ORION_MOE_DETERMINISTIC_COMMIT" not in os.environ:
                    env_par["ORION_MOE_DETERMINISTIC_COMMIT"] = "1"
                if kill_switch:
                    env_par[kill_switch] = "1" if side == "OFF" else "0"
                try:
                    rc, out, _, vram, swap_kb, _majflt_d = _exec_gate_cmd(
                        cmd, env_par, timeout_s=timeout_per_run_s,
                        vram_poll_interval_ms=poll_ms, nvml_poller=nvml_poller,
                    )
                except subprocess.TimeoutExpired:
                    report["failure_reasons"].append(f"PARITY_ARM_TIMEOUT side={side} ({timeout_per_run_s}s)")
                    return report
                if vram is not None:
                    saw_vram_telemetry = True
                    peak_vram = max(peak_vram, float(vram))
                max_swap_delta = max(max_swap_delta, swap_kb)
                if rc != 0:
                    report["failure_reasons"].append(f"PARITY_ARM_FAILED side={side} rc={rc}")
                    return report
                par_hashes[side] = _extract_parity_hash(out, parity_regex)
            h_off = par_hashes.get("OFF")
            h_on = par_hashes.get("ON")
            if h_off is None or h_on is None:
                report["parity_exact"] = False
                report["parity_status"] = "PARITY_UNVERIFIABLE"
                report["parity_mismatches"].append(
                    {
                        "pair": "parity_arm",
                        "off_sha256": (h_off[:12] if h_off else "NO_MATCH"),
                        "on_sha256": (h_on[:12] if h_on else "NO_MATCH"),
                        "reason": "PARITY_REGEX_NO_MATCH",
                    }
                )
            elif h_off != h_on:
                report["parity_exact"] = False
                report["parity_status"] = "FAIL"
                report["parity_mismatches"].append(
                    {"pair": "parity_arm", "off_sha256": h_off[:12], "on_sha256": h_on[:12]}
                )
            report["parity_arm"] = {
                "mode": "separate_deterministic_lab",
                "deterministic_moe_commit": True,
                "parity_exact": bool(report["parity_exact"]),
                "parity_status": report["parity_status"],
                "off_sha256": h_off[:12] if h_off else "NO_MATCH",
                "on_sha256": h_on[:12] if h_on else "NO_MATCH",
            }

        def _make_run_env(side: str, *, group_size: int = 1, visit_idx: int = 0) -> dict[str, str]:
            env_add: dict[str, str] = {
                "ORION_GATE_WARMUP_TOKENS": str(eff_warmup),
                "ROOFLAB_WARMUP_TOKENS": str(eff_warmup),
            }
            if min_reload:
                env_add["ORION_MIN_RELOAD_GROUP_SIZE"] = str(group_size)
                env_add["ORION_MIN_RELOAD_VISIT_IDX"] = str(visit_idx)
            if "ORION_MOE_DETERMINISTIC_COMMIT" not in os.environ:
                env_add["ORION_MOE_DETERMINISTIC_COMMIT"] = "1" if deterministic_moe_commit else "0"
            if kill_switch:
                env_add[kill_switch] = "1" if side == "OFF" else "0"
            return env_add

        def _exec_visit(
            p_idx: int,
            side: str,
            *,
            group_size: int = 1,
            visit_idx: int = 0,
            precomputed: tuple[int, str, float, float | None, int, int] | None = None,
        ) -> tuple[float, str | None] | None:
            nonlocal peak_vram, saw_vram_telemetry, max_swap_delta, max_majflt, total_majflt
            cmd = cmd_off if side == "OFF" else cmd_on
            env_add = _make_run_env(side, group_size=group_size, visit_idx=visit_idx)
            t_win_start = round((time.perf_counter() - gate_t0_perf) * 1000.0, 3)
            if precomputed is not None:
                rc, out, elapsed_v, vram, swap_kb, majflt_d = precomputed
                t_win_end = round(t_win_start + max(1.0, float(elapsed_v) * 1000.0), 3)
            else:
                try:
                    rc, out, elapsed_v, vram, swap_kb, majflt_d = _exec_gate_cmd(
                        cmd,
                        env_add,
                        timeout_s=timeout_per_run_s,
                        vram_poll_interval_ms=poll_ms,
                        nvml_poller=nvml_poller,
                        telemetry_sink=collected_tel_samples,
                        gate_t0_perf=gate_t0_perf,
                    )
                except subprocess.TimeoutExpired:
                    report["pairs_executed"] = len(off_vals)
                    report["off_values"] = off_vals
                    report["on_values"] = on_vals
                    report["failure_reasons"].append(
                        f"RUN_TIMEOUT pair={p_idx} side={side} ({timeout_per_run_s}s)"
                    )
                    return None
                t_win_end = round((time.perf_counter() - gate_t0_perf) * 1000.0, 3)
            if t_win_end <= t_win_start:
                t_win_end = round(t_win_start + 1.0, 3)
            iter_windows_ms.append((t_win_start, t_win_end))
            if vram is not None:
                saw_vram_telemetry = True
                peak_vram = max(peak_vram, float(vram))
            max_swap_delta = max(max_swap_delta, swap_kb)
            max_majflt = max(max_majflt, majflt_d)
            total_majflt += majflt_d
            report["per_run_majflt"].append({"pair": p_idx, "side": side, "majflt_delta": majflt_d})
            if rc != 0:
                report["failure_reasons"].append(f"RUN_FAILED pair={p_idx} side={side} rc={rc}")
                return None
            val = _extract_metric(out, metric_regex)
            h_par = _extract_parity_hash(out, parity_regex) if (check_parity and not run_separate_parity) else None
            return val, h_par

        if min_reload and "grouped_runs" in sched:
            pair_hashes_map: dict[int, dict[str, str | None]] = {}
            pair_vals_map: dict[int, dict[str, float]] = {}
            for grp in sched["grouped_runs"]:
                side = str(grp["side"])
                visits = list(grp["visits"])
                cmd = cmd_off if side == "OFF" else cmd_on
                grp_results: list[tuple[int, str, float, float | None, int, int] | None] = [None] * len(visits)
                if persistent_group_runner is not None:
                    grp_env = _make_run_env(side, group_size=len(visits), visit_idx=0)
                    raw_grp = persistent_group_runner(cmd, grp_env, len(visits), visits)
                    if len(raw_grp) != len(visits):
                        raise ValueError(
                            f"persistent_group_runner returned {len(raw_grp)} results for {len(visits)} visits"
                        )
                    grp_results = list(raw_grp)
                for v_idx, visit in enumerate(visits):
                    p_idx = int(visit["pair"])
                    res_v = _exec_visit(
                        p_idx,
                        side,
                        group_size=len(visits),
                        visit_idx=v_idx,
                        precomputed=grp_results[v_idx],
                    )
                    if res_v is None:
                        return report
                    val_v, h_par_v = res_v
                    pair_vals_map.setdefault(p_idx, {})[side] = val_v
                    if check_parity and not run_separate_parity:
                        pair_hashes_map.setdefault(p_idx, {})[side] = h_par_v
            for p_idx in range(max_pairs):
                order = sched["arm_pairs"][p_idx]
                order_code = sched["orders"][p_idx]
                report["pair_order"].append("/".join(order))
                executed_orders.append(order_code)
                off_vals.append(pair_vals_map[p_idx]["OFF"])
                on_vals.append(pair_vals_map[p_idx]["ON"])
                if check_parity and not run_separate_parity:
                    ph = pair_hashes_map.get(p_idx, {})
                    h_off = ph.get("OFF")
                    h_on = ph.get("ON")
                    if h_off is None or h_on is None:
                        report["parity_exact"] = False
                        report["parity_status"] = "PARITY_UNVERIFIABLE"
                        report["parity_mismatches"].append(
                            {
                                "pair": p_idx,
                                "off_sha256": (h_off[:12] if h_off else "NO_MATCH"),
                                "on_sha256": (h_on[:12] if h_on else "NO_MATCH"),
                                "reason": "PARITY_REGEX_NO_MATCH",
                            }
                        )
                    elif h_off != h_on:
                        report["parity_exact"] = False
                        if report["parity_status"] != "PARITY_UNVERIFIABLE":
                            report["parity_status"] = "FAIL"
                        report["parity_mismatches"].append(
                            {"pair": p_idx, "off_sha256": h_off[:12], "on_sha256": h_on[:12]}
                        )
        else:
            for p in range(max_pairs):
                order = sched["arm_pairs"][p]
                order_code = sched["orders"][p]
                report["pair_order"].append("/".join(order))
                executed_orders.append(order_code)
                pair_hashes: dict[str, str | None] = {}
                for side in order:
                    res_v = _exec_visit(p, side)
                    if res_v is None:
                        return report
                    val, h_par = res_v
                    if side == "OFF":
                        off_vals.append(val)
                    else:
                        on_vals.append(val)
                    if check_parity and not run_separate_parity:
                        pair_hashes[side] = h_par

                if check_parity and not run_separate_parity:
                    h_off = pair_hashes.get("OFF")
                    h_on = pair_hashes.get("ON")
                    if h_off is None or h_on is None:
                        report["parity_exact"] = False
                        report["parity_status"] = "PARITY_UNVERIFIABLE"
                        report["parity_mismatches"].append(
                            {
                                "pair": p,
                                "off_sha256": (h_off[:12] if h_off else "NO_MATCH"),
                                "on_sha256": (h_on[:12] if h_on else "NO_MATCH"),
                                "reason": "PARITY_REGEX_NO_MATCH",
                            }
                        )
                    elif h_off != h_on:
                        report["parity_exact"] = False
                        if report["parity_status"] != "PARITY_UNVERIFIABLE":
                            report["parity_status"] = "FAIL"
                        report["parity_mismatches"].append(
                            {"pair": p, "off_sha256": h_off[:12], "on_sha256": h_on[:12]}
                        )

                if adaptive_max_pairs > 0 and len(off_vals) >= pairs:
                    adapt = adaptive_stop_decision(
                        off_vals,
                        on_vals,
                        higher_is_better=not lower_is_better,
                        min_pairs=pairs,
                        max_pairs=adaptive_max_pairs,
                        noise_floor_pct=noise_floor_pct,
                        pair_orders=executed_orders,
                    )
                    report["adaptive"] = adapt
                    if adapt["action"] != "CONTINUE_NEXT_PAIR":
                        break

        covariate_keys = ("clk_sm_mhz", "clk_mem_mhz", "cpu_freq_avg_mhz", "temp_c", "cpu_temp_c", "power_w")
        cov_sample_count = sum(
            1 for s in collected_tel_samples if any(s.get(k) is not None for k in covariate_keys)
        )
        eff_tel_samples = collected_tel_samples if cov_sample_count >= 2 else None
        eff_windows = (
            iter_windows_ms
            if (eff_tel_samples is not None and len(iter_windows_ms) == 2 * len(off_vals))
            else None
        )

        stats = analyze_paired_ab(
            off_vals,
            on_vals,
            higher_is_better=not lower_is_better,
            noise_floor_pct=noise_floor_pct,
            pair_orders=executed_orders,
            telemetry_samples=eff_tel_samples,
            iter_windows_ms=eff_windows,
            policy=policy,
        )
        if stats.position_bias.get("schedule_imbalance_contaminated"):
            warnings_list.append(str(stats.position_bias.get("note", "Position bias contamination detected.")))
        report["pairs_executed"] = len(off_vals)
        report["off_values"] = off_vals
        report["on_values"] = on_vals
        report["peak_vram_mib"] = round(peak_vram, 1)
        report["vram_telemetry_seen"] = saw_vram_telemetry
        report["max_swap_delta_kb"] = max_swap_delta
        report["max_majflt_delta"] = max_majflt
        report["total_majflt_delta"] = total_majflt
        report["position_bias"] = stats.position_bias
        report["stats"] = ab_stats_to_dict(stats)
        report["markdown"] = ab_stats_to_markdown(stats, label=label)

        if not saw_vram_telemetry and not allow_no_vram:
            report["failure_reasons"].append("VRAM_TELEMETRY_MISSING")
        if peak_vram > eff_vram_cap_mib:
            report["failure_reasons"].append(f"VRAM_CAP_EXCEEDED ({peak_vram:.1f} > {eff_vram_cap_mib:.1f} MiB)")
        if max_swap_delta > 0:
            report["failure_reasons"].append(f"SWAP_DELTA_NONZERO ({max_swap_delta} kB)")
        if max_majflt_delta is not None and max_majflt > int(max_majflt_delta):
            report["failure_reasons"].append(f"MAJFLT_DELTA_EXCEEDED ({max_majflt} > {int(max_majflt_delta)})")
        if check_parity and not report["parity_exact"]:
            if report["parity_status"] == "PARITY_UNVERIFIABLE":
                report["failure_reasons"].append("PARITY_REGEX_NO_MATCH")
            else:
                report["failure_reasons"].append("PARITY_MISMATCH")
        if stats.stat_verdict in ("STAT_REGRESSION", "DRIFT_CONTAMINATED", "VOID_CONFOUND"):
            report["failure_reasons"].append(stats.stat_verdict)

        report["gate_passed"] = len(report["failure_reasons"]) == 0 and stats.stat_verdict == "STAT_WIN"
        return report
    finally:
        if nvml_poller is not None:
            nvml_poller.close()


def split_shell_cmd(cmd_str: str) -> list[str]:
    if os.name == "nt":
        parts = shlex.split(cmd_str, posix=False)
        return [
            p[1:-1] if len(p) >= 2 and p[0] == p[-1] and p[0] in ("'", '"') else p
            for p in parts
        ]
    return shlex.split(cmd_str)
