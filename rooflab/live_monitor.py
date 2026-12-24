"""Realtime Physical Limits Visualizer (`rooflab live` and `rooflab live --web`).

Pure Python stdlib implementation (zero numpy, zero aiohttp/flask/rich/curses,
Python 3.10+, cross-platform Linux/macOS/Windows, zero sudo, zero em/en-dashes).

Provides:
- LinuxPmuSampler: zero-sudo ctypes perf_event_open(2) reader for x86_64 Linux
  uncore_imc DDR4 bandwidth and Intel RAPL CPU+DRAM power/energy counters.
- NvmlSampler: zero-fork ctypes libnvidia-ml.so.1 telemetry + PCIe throughput
  with safe nvidia-smi CSV fallback and mobile Pascal 0 mW power sanitization.
- Linux /proc sampler: /proc/stat CPU %, /proc/meminfo RAM & swap,
  /proc/<pid>/status VmRSS/VmSwap (SWAP_THRASH_ALARM), and /proc/<pid>/schedstat
  CPU run vs OS wait-queue contention.
- Engine live samplers: Prometheus (/metrics incl. llama.cpp, orion_layer_op_ms,
  orion_moe_cache_*, vLLM, SGLang), llama.cpp /slots, and Ollama /api/ps.
- DemoTelemetrySimulator: deterministic ThinkPad P52 gemma4-26b-mtp simulator.
- Renderer 1: 72-column ANSI terminal TUI (`render_tui_frame` / `run_live_tui`).
- Renderer 2: Offline single-file HTML5/Canvas/SSE dashboard bound to 127.0.0.1.
"""

from __future__ import annotations

import argparse
import ctypes
import html
import http.server
import json
import math
import os
import platform
import re
import shutil
import socket
import socketserver
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .amd_gpu_metrics import AmdGpuMetricsSampler

DEFAULT_ENDPOINT_URL: str = "http://127.0.0.1:8081"
DEFAULT_WEB_HOST: str = "127.0.0.1"
DEFAULT_WEB_PORT: int = 8765
DEFAULT_INTERVAL_S: float = 1.0
MAX_SAMPLER_TIMEOUT_S: float = 1.0
MAX_HISTORY_POINTS: int = 60

# Reference ThinkPad P52 silicon limits used for live % normalization when profile is unknown.
DEFAULT_HOST_DDR4_ROOF_GBPS: float = 36.71
DEFAULT_GPU_VRAM_ROOF_GBPS: float = 82.39
DEFAULT_PCIE_GEN3_X16_GBPS: float = 13.03

SPARKLINE_CHARS: str = "▁▂▃▄▅▆▇█"
ASCII_SPARKLINE_CHARS: str = "_.:-=+*#"
_UNICODE_SAMPLE_GLYPHS: str = "╭╮╰╯├─┤│█░▁▂▃▄▅▆▇█"

VALID_SOURCE_MODES: frozenset[str] = frozenset({"live", "demo"})
VALID_ENGINES: frozenset[str] = frozenset({"llamacpp", "vllm", "sglang", "ollama", "unknown"})
VALID_LATENCY_SOURCES: frozenset[str] = frozenset({"measured_ops", "modeled", "estimated"})

BOTTLENECK_CODES: tuple[str, ...] = (
    "SWAP_THRASH_ALARM",
    "THERMAL_THROTTLE",
    "VRAM_PRESSURE",
    "KV_CACHE_PRESSURE",
    "DDR4_MOE_LIMIT",
    "VRAM_BW_LIMIT",
    "PCIE_LIMIT",
    "LAUNCH_OVERHEAD",
    "IDLE",
    "BALANCED",
)

# NVML clock throttle bitmask constants (matches cuda/nvml.h)
_NVML_REASON_SW_POWER_CAP = 0x04
_NVML_REASON_HW_SLOWDOWN = 0x08
_NVML_REASON_SW_THERMAL = 0x20
_NVML_REASON_HW_THERMAL = 0x40
_NVML_REASON_HW_POWER_BRAKE = 0x80
_NVML_THERMAL_MASK = (
    _NVML_REASON_HW_SLOWDOWN
    | _NVML_REASON_SW_THERMAL
    | _NVML_REASON_HW_THERMAL
    | _NVML_REASON_HW_POWER_BRAKE
)

# Linux x86_64 perf_event_open(2) syscall number and flags
_SYS_PERF_EVENT_OPEN_X86_64: int = 298
_PERF_FLAG_FD_CLOEXEC: int = 8

_PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+"
    r"([-+]?(?:[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?|nan|inf|NaN|Inf|NAN|INF))"
    r"(?:\s+[-+]?[0-9]+)?\s*$"
)
_PROM_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*"((?:\\.|[^"\\])*)"')
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")

_SECURITY_HEADERS: tuple[tuple[str, str], ...] = (
    ("X-Content-Type-Options", "nosniff"),
    (
        "Content-Security-Policy",
        "default-src 'none'; "
        "script-src 'unsafe-inline'; "
        "style-src 'unsafe-inline'; "
        "img-src 'self' data:; "
        "connect-src 'self'; "
        "base-uri 'none'; "
        "form-action 'none'; "
        "frame-ancestors 'none'",
    ),
    ("X-Frame-Options", "DENY"),
    ("Referrer-Policy", "no-referrer"),
)

# Module-level fallback CPU and schedstat tick caches keyed by resolved proc path.
_PROC_CPU_PREV: dict[str, tuple[int, int]] = {}
_PROC_SCHED_PREV: dict[str, tuple[int, int]] = {}
_PROC_STATE_LOCK = threading.Lock()


def _finite(val: Any, default: float = 0.0) -> float:
    """Convert numeric input to a finite float, replacing NaN/Inf/None with default."""
    if val is None or isinstance(val, bool):
        return float(default)
    try:
        f = float(val)
    except (TypeError, ValueError):
        return float(default)
    return f if math.isfinite(f) else float(default)


def _opt_finite(val: Any) -> float | None:
    """Convert optional numeric input to finite float or None."""
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _ascii_no_dashes(text: Any) -> str:
    """Replace em/en-dashes with plain ASCII hyphens."""
    return str(text).replace("\u2014", "-").replace("\u2013", "-")


def _sanitize_json_obj(obj: Any) -> Any:
    """Recursively ensure all floats are finite before JSON serialization."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(v) for v in obj]
    return obj


def _percentile(values: Sequence[float], pct: float) -> float | None:
    """Linear-interpolated percentile over finite numeric sequence."""
    clean = sorted(float(v) for v in values if math.isfinite(float(v)) and float(v) > 0.0)
    if not clean:
        return None
    if len(clean) == 1:
        return round(clean[0], 2)
    rank = _clamp(pct / 100.0, 0.0, 1.0) * (len(clean) - 1)
    lo = int(math.floor(rank))
    hi = min(len(clean) - 1, lo + 1)
    frac = rank - lo
    return round(clean[lo] + (clean[hi] - clean[lo]) * frac, 2)


# ---------------------------------------------------------------------------
# 1. URL & Bind Validation
# ---------------------------------------------------------------------------


def parse_endpoint_url(url: str) -> tuple[str, str, int, str]:
    """Validate an http/https endpoint URL and return (scheme, host, port, base_path)."""
    if not isinstance(url, str):
        raise ValueError("Endpoint URL must be a string")
    if _CONTROL_CHAR_RE.search(url):
        raise ValueError("Endpoint URL must not contain control characters")
    raw = url.strip()
    if not raw:
        raise ValueError("Endpoint URL must not be empty")
    if any(ch.isspace() for ch in raw):
        raise ValueError("Endpoint URL must not contain whitespace")

    parsed = urllib.parse.urlparse(raw)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(
            f"Unsupported endpoint URL scheme {parsed.scheme!r}; only http:// and https:// are allowed"
        )
    if not parsed.netloc:
        raise ValueError(f"Endpoint URL missing host: {url!r}")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("Endpoint URL must not contain embedded user credentials")
    if parsed.query or parsed.fragment:
        raise ValueError("Endpoint URL must not contain query parameters or fragments")

    host = parsed.hostname
    if not host or any(ch.isspace() for ch in host):
        raise ValueError(f"Endpoint URL requires a valid hostname: {url!r}")
    try:
        raw_port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Invalid port in endpoint URL {url!r}: {exc}") from exc

    if raw_port is not None:
        if raw_port < 1 or raw_port > 65535:
            raise ValueError(f"Endpoint port out of range [1, 65535]: {raw_port}")
        port = raw_port
    else:
        port = 443 if scheme == "https" else 80

    base_path = parsed.path.rstrip("/")
    return scheme, host, port, base_path


def validate_endpoint_url(url: str) -> str:
    """Validate and normalize an http/https endpoint URL without trailing slash."""
    scheme, host, port, base_path = parse_endpoint_url(url)
    host_fmt = f"[{host}]" if ":" in host and not host.startswith("[") else host
    is_default_port = (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
    netloc = host_fmt if is_default_port else f"{host_fmt}:{port}"
    return f"{scheme}://{netloc}{base_path}"


def _build_probe_url(base_url: str, route: str) -> str:
    """Join an endpoint base URL with a health/metrics route safely."""
    scheme, host, port, base_path = parse_endpoint_url(base_url)
    root_path = base_path
    for suffix in ("/v1/chat/completions", "/chat/completions", "/v1"):
        if root_path.endswith(suffix):
            root_path = root_path[: -len(suffix)]
            break
    host_fmt = f"[{host}]" if ":" in host and not host.startswith("[") else host
    rel = route if route.startswith("/") else f"/{route}"
    return f"{scheme}://{host_fmt}:{port}{root_path}{rel}"


def validate_bind_host(host: str) -> str:
    """Validate web bind host string (defaults strictly to 127.0.0.1)."""
    if not isinstance(host, str):
        raise ValueError("Bind host must be a string")
    cleaned = host.strip()
    if not cleaned or _CONTROL_CHAR_RE.search(cleaned) or any(ch.isspace() for ch in cleaned):
        raise ValueError(f"Invalid bind host: {host!r}")
    return cleaned


def validate_bind_port(port: int, *, allow_ephemeral: bool = True) -> int:
    """Validate TCP port number for the local web dashboard."""
    if isinstance(port, bool) or not isinstance(port, int):
        raise ValueError(f"Port must be an integer, got {port!r}")
    lo = 0 if allow_ephemeral else 1
    if port < lo or port > 65535:
        raise ValueError(f"Port out of range [{lo}, 65535]: {port}")
    return port


# ---------------------------------------------------------------------------
# 2. Telemetry Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class BusLimits:
    """Live physical memory, interconnect, thermal, power, and swap utilization."""

    vram_bw_pct: float = 0.0
    ram_bw_pct: float = 0.0
    pcie_bw_pct: float = 0.0
    vram_used_mib: float = 0.0
    vram_total_mib: float = 0.0
    ram_used_mib: float = 0.0
    ram_total_mib: float = 0.0
    swap_used_kb: int = 0
    gpu_util_pct: float = 0.0
    cpu_util_pct: float = 0.0
    temp_c: float = 0.0
    power_w: float | None = None
    power_limit_w: float | None = None
    thermal_throttled: bool = False
    throttle_reasons: str = "None"
    measured_ddr4_gbps: float | None = None
    measured_pcie_gbps: float | None = None
    cpu_pkg_w: float | None = None
    dram_w: float | None = None
    cpu_sched_wait_pct: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json_obj(asdict(self))


@dataclass
class LatencyComponent:
    """Single bucket in the collision-free Stage 3..6 decode latency decomposition."""

    label: str
    ms: float
    pct: float
    layer: str
    stage_num: int = 3
    mb_per_tok: float | None = None
    bus_roof_gbps: float | None = None
    ideal_ms: float | None = None
    eta_pct: float | None = None
    tax_ms: float | None = None
    provenance: str = "EST"

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json_obj(asdict(self))


@dataclass
class LatencyBreakdown:
    """Stage 3..6 latency attribution covering MoE CPU, Attn+KV, Kernel/Idle, Spec, Residual."""

    total_ms: float = 0.0
    source: str = "estimated"
    components: list[dict[str, Any]] = field(default_factory=list)
    explained_pct: float = 0.0
    ideal_total_ms: float = 0.0
    kernel_tax_ms: float = 0.0
    total_mb_per_tok: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json_obj(asdict(self))


@dataclass
class LiveFrame:
    """Single JSON-serializable snapshot consumed by TUI and Web SSE renderers."""

    timestamp: float
    elapsed_s: float
    source_mode: str
    endpoint_url: str
    engine_detected: str
    active_model: str
    requests_running: int
    kv_cache_pct: float
    tok_s_decode: float
    tok_s_prompt: float
    roof_tok_s: float
    roof_pct: float
    bus_limits: BusLimits
    latency_breakdown: LatencyBreakdown
    bottleneck_code: str
    bottleneck_summary: str
    next_win_hint: str
    history_tok_s: list[float] = field(default_factory=list)
    itl_p50_ms: float | None = None
    itl_p95_ms: float | None = None
    itl_p99_ms: float | None = None
    joules_per_tok: float | None = None
    tok_s_per_watt: float | None = None
    gpu_idle_ms: float | None = None
    moe_cache_hit_pct: float | None = None
    moe_unique_experts_per_step: float | None = None
    spec_speedup_x: float | None = None
    sensor_badges: dict[str, str] = field(default_factory=dict)
    stages: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["history_tok_s"] = [round(_finite(x, 0.0), 3) for x in self.history_tok_s[-MAX_HISTORY_POINTS:]]
        return _sanitize_json_obj(data)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), allow_nan=False)


# ---------------------------------------------------------------------------
# 3. Hardware Live Samplers: Linux PMU (IMC + RAPL), NVML, nvidia-smi, /proc
# ---------------------------------------------------------------------------


class _PerfEventAttr(ctypes.Structure):
    """ABI-compatible Linux struct perf_event_attr (128 bytes)."""

    _fields_ = [
        ("type", ctypes.c_uint32),
        ("size", ctypes.c_uint32),
        ("config", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64 * 14),
    ]


@dataclass
class _PmuEventHandle:
    kind: str  # "imc_read", "imc_write", "rapl_pkg", "rapl_ram"
    fd: int
    scale: float
    unit: str
    prev_raw: int | None = None


def _parse_cpumask(raw: str) -> list[int]:
    """Parse Linux sysfs cpumask list/ranges (e.g. '0', '0,1', '0-3') into CPU IDs."""
    cpus: list[int] = []
    for tok in raw.strip().split(","):
        part = tok.strip()
        if not part:
            continue
        if "-" in part:
            bounds = part.split("-", 1)
            try:
                lo, hi = int(bounds[0]), int(bounds[1])
            except ValueError:
                continue
            for cpu_id in range(lo, min(hi, lo + 64) + 1):
                cpus.append(cpu_id)
        else:
            try:
                cpus.append(int(part))
            except ValueError:
                continue
    return cpus or [0]


def _parse_pmu_format_bits(pmu_dir: Path) -> dict[str, tuple[int, int]]:
    """Read sysfs PMU format/* bitfields like 'config:0-7'."""
    fmt_dir = pmu_dir / "format"
    mapping: dict[str, tuple[int, int]] = {}
    if not fmt_dir.is_dir():
        return {"event": (0, 7)}
    for item in sorted(fmt_dir.iterdir()):
        try:
            txt = item.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if not txt.startswith("config:"):
            continue
        spec = txt.split(":", 1)[1].strip()
        if "-" in spec:
            lo_s, hi_s = spec.split("-", 1)
            try:
                mapping[item.name] = (int(lo_s), int(hi_s))
            except ValueError:
                continue
        else:
            try:
                bit = int(spec)
                mapping[item.name] = (bit, bit)
            except ValueError:
                continue
    return mapping or {"event": (0, 7)}


def _parse_pmu_event_config(pmu_dir: Path, event_name: str) -> tuple[int, float, str] | None:
    """Parse sysfs events/<event>, .scale, and .unit into (config_u64, scale, unit)."""
    evt_path = pmu_dir / "events" / event_name
    if not evt_path.is_file():
        return None
    try:
        raw_evt = evt_path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    fmt = _parse_pmu_format_bits(pmu_dir)
    config = 0
    for term in raw_evt.split(","):
        t = term.strip()
        if "=" not in t:
            continue
        k, v = t.split("=", 1)
        key = k.strip()
        try:
            val = int(v.strip(), 0)
        except ValueError:
            continue
        lo, hi = fmt.get(key, (0, 7))
        width = max(1, hi - lo + 1)
        mask = (1 << width) - 1
        config |= (val & mask) << lo

    scale = 1.0
    scale_path = pmu_dir / "events" / f"{event_name}.scale"
    if scale_path.is_file():
        try:
            parsed_scale = float(scale_path.read_text(encoding="utf-8", errors="replace").strip())
            if math.isfinite(parsed_scale) and parsed_scale > 0.0:
                scale = parsed_scale
        except (OSError, ValueError):
            scale = 1.0

    unit = ""
    unit_path = pmu_dir / "events" / f"{event_name}.unit"
    if unit_path.is_file():
        try:
            unit = unit_path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            unit = ""
    return config, scale, unit


def _bytes_multiplier_for_unit(unit: str) -> float:
    u = unit.strip().lower()
    if u == "mib":
        return 1024.0 * 1024.0
    if u == "kib":
        return 1024.0
    if u == "gib":
        return 1024.0 * 1024.0 * 1024.0
    if u == "mb":
        return 1_000_000.0
    if u == "kb":
        return 1_000.0
    if u == "gb":
        return 1_000_000_000.0
    return 1.0


def _joules_multiplier_for_unit(unit: str) -> float:
    u = unit.strip().lower()
    if u == "mj":
        return 1e-3
    if u == "uj":
        return 1e-6
    if u == "nj":
        return 1e-9
    return 1.0


class LinuxPmuSampler:
    """Zero-sudo ctypes perf_event_open(2) sampler for Linux x86_64 IMC DDR4 & RAPL."""

    def __init__(
        self,
        *,
        sys_pmu_root: str | Path = "/sys/bus/event_source/devices",
        syscall_fn: Callable[..., int] | None = None,
        read_fd_fn: Callable[[int, int], bytes] | None = None,
        close_fd_fn: Callable[[int], None] | None = None,
        monotonic_fn: Callable[[], float] | None = None,
    ) -> None:
        self.sys_pmu_root = Path(sys_pmu_root)
        self._custom_io = syscall_fn is not None
        self._syscall_fn = syscall_fn
        self._read_fd = read_fd_fn or os.read
        self._close_fd = close_fd_fn or os.close
        self._monotonic = monotonic_fn or time.monotonic
        self._handles: list[_PmuEventHandle] = []
        self._prev_ts: float | None = None
        self.imc_available = False
        self.rapl_available = False

    def __enter__(self) -> LinuxPmuSampler:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        _ = (exc_type, exc, tb)
        self.close()

    def _default_syscall(self) -> Callable[..., int] | None:
        if sys.platform != "linux":
            return None
        if platform.machine().lower() not in ("x86_64", "amd64"):
            return None
        try:
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            sc = libc.syscall
            sc.restype = ctypes.c_long
            return sc
        except OSError:
            return None

    def _open_perf_fd(self, pmu_type: int, config: int, cpu: int) -> int | None:
        sc = self._syscall_fn or self._default_syscall()
        if sc is None:
            return None
        attr = _PerfEventAttr()
        attr.type = int(pmu_type)
        attr.size = ctypes.sizeof(_PerfEventAttr)
        attr.config = int(config)
        try:
            fd = int(
                sc(
                    ctypes.c_long(_SYS_PERF_EVENT_OPEN_X86_64),
                    ctypes.byref(attr),
                    ctypes.c_int(-1),
                    ctypes.c_int(int(cpu)),
                    ctypes.c_int(-1),
                    ctypes.c_ulong(_PERF_FLAG_FD_CLOEXEC),
                )
            )
        except (OSError, TypeError, ValueError, ctypes.ArgumentError):
            return None
        if fd < 0:
            return None
        return fd

    def _read_u64(self, fd: int) -> int | None:
        try:
            raw = self._read_fd(fd, 8)
            if len(raw) != 8:
                return None
            return int(struct.unpack("Q", raw)[0])
        except (OSError, struct.error, ValueError):
            return None

    def _open_pmu_event(self, pmu_dir: Path, event_names: Sequence[str], kind: str) -> bool:
        type_path = pmu_dir / "type"
        if not type_path.is_file():
            return False
        try:
            pmu_type = int(type_path.read_text(encoding="utf-8", errors="replace").strip())
        except (OSError, ValueError):
            return False

        parsed = None
        for ename in event_names:
            parsed = _parse_pmu_event_config(pmu_dir, ename)
            if parsed is not None:
                break
        if parsed is None:
            return False
        config, scale, unit = parsed

        cpumask_path = pmu_dir / "cpumask"
        cpus = [0]
        if cpumask_path.is_file():
            try:
                cpus = _parse_cpumask(cpumask_path.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                cpus = [0]

        opened_any = False
        for cpu in cpus:
            fd = self._open_perf_fd(pmu_type, config, cpu)
            if fd is None:
                continue
            val = self._read_u64(fd)
            if val is None:
                try:
                    self._close_fd(fd)
                except OSError as exc:
                    _ = exc
                continue
            self._handles.append(
                _PmuEventHandle(
                    kind=kind,
                    fd=fd,
                    scale=scale,
                    unit=unit,
                    prev_raw=val,
                )
            )
            opened_any = True
        return opened_any

    def open(self) -> bool:
        """Open uncore_imc and RAPL power PMU file descriptors without sudo."""
        self.close()
        if not self.sys_pmu_root.is_dir():
            return False
        if not self._custom_io and (
            sys.platform != "linux" or platform.machine().lower() not in ("x86_64", "amd64")
        ):
            return False

        # 1. Discover uncore_imc or uncore_imc_0..N memory controller PMUs
        imc_dirs: list[Path] = []
        single_imc = self.sys_pmu_root / "uncore_imc"
        if single_imc.is_dir():
            imc_dirs.append(single_imc)
        else:
            for cand in sorted(self.sys_pmu_root.glob("uncore_imc_*")):
                if cand.is_dir():
                    imc_dirs.append(cand)

        imc_ok = False
        for imc_dir in imc_dirs:
            r_ok = self._open_pmu_event(imc_dir, ("data_reads", "cas_count_read"), "imc_read")
            w_ok = self._open_pmu_event(imc_dir, ("data_writes", "cas_count_write"), "imc_write")
            imc_ok = imc_ok or r_ok or w_ok

        # 2. Discover RAPL power PMU (energy-pkg + energy-ram)
        rapl_dir = self.sys_pmu_root / "power"
        rapl_ok = False
        if rapl_dir.is_dir():
            pkg_ok = self._open_pmu_event(rapl_dir, ("energy-pkg",), "rapl_pkg")
            ram_ok = self._open_pmu_event(rapl_dir, ("energy-ram",), "rapl_ram")
            rapl_ok = pkg_ok or ram_ok

        self.imc_available = imc_ok
        self.rapl_available = rapl_ok
        self._prev_ts = self._monotonic()
        return bool(self._handles)

    def sample(self) -> dict[str, Any]:
        """Read counter deltas since last call and compute GB/s and Watts."""
        out: dict[str, Any] = {
            "imc_available": self.imc_available,
            "rapl_available": self.rapl_available,
            "measured_ddr4_gbps": None,
            "measured_ddr4_read_gbps": None,
            "measured_ddr4_write_gbps": None,
            "cpu_pkg_w": None,
            "dram_w": None,
        }
        if not self._handles:
            return out

        now_ts = self._monotonic()
        dt_s = (now_ts - self._prev_ts) if self._prev_ts is not None else 0.0
        self._prev_ts = now_ts

        imc_read_bytes = 0.0
        imc_write_bytes = 0.0
        saw_imc_read = False
        saw_imc_write = False
        rapl_pkg_j = 0.0
        rapl_ram_j = 0.0
        saw_pkg = False
        saw_ram = False

        for h in self._handles:
            cur = self._read_u64(h.fd)
            if cur is None:
                continue
            prev = h.prev_raw
            h.prev_raw = cur
            if prev is None or dt_s <= 0.0 or cur < prev:
                continue
            delta_raw = float(cur - prev) * h.scale
            if h.kind == "imc_read":
                imc_read_bytes += delta_raw * _bytes_multiplier_for_unit(h.unit)
                saw_imc_read = True
            elif h.kind == "imc_write":
                imc_write_bytes += delta_raw * _bytes_multiplier_for_unit(h.unit)
                saw_imc_write = True
            elif h.kind == "rapl_pkg":
                rapl_pkg_j += delta_raw * _joules_multiplier_for_unit(h.unit)
                saw_pkg = True
            elif h.kind == "rapl_ram":
                rapl_ram_j += delta_raw * _joules_multiplier_for_unit(h.unit)
                saw_ram = True

        if dt_s <= 0.0:
            return out

        if saw_imc_read or saw_imc_write:
            r_gbps = imc_read_bytes / (1e9 * dt_s)
            w_gbps = imc_write_bytes / (1e9 * dt_s)
            out["measured_ddr4_read_gbps"] = round(r_gbps, 3) if saw_imc_read else None
            out["measured_ddr4_write_gbps"] = round(w_gbps, 3) if saw_imc_write else None
            out["measured_ddr4_gbps"] = round(r_gbps + w_gbps, 3)

        if saw_pkg:
            out["cpu_pkg_w"] = round(rapl_pkg_j / dt_s, 2)
        if saw_ram:
            out["dram_w"] = round(rapl_ram_j / dt_s, 2)
        return out

    def close(self) -> None:
        """Close all open perf_event file descriptors."""
        handles = self._handles
        self._handles = []
        self.imc_available = False
        self.rapl_available = False
        self._prev_ts = None
        for h in handles:
            try:
                self._close_fd(h.fd)
            except OSError:
                continue


def _parse_nvidia_float(token: str) -> float | None:
    s = token.strip()
    if not s or s.upper() in ("N/A", "[N/A]", "[NOT SUPPORTED]", "NOT SUPPORTED", "ERR!"):
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def parse_throttle_reasons(raw: str | int) -> tuple[bool, str]:
    """Decode nvidia-smi or NVML clock throttle reason bitmask or text."""
    if isinstance(raw, int):
        mask = raw
        if mask <= 0 or mask == 0x01:
            return False, "None"
        names: list[str] = []
        if mask & _NVML_REASON_SW_POWER_CAP:
            names.append("SW_POWER_CAP")
        if mask & _NVML_REASON_HW_SLOWDOWN:
            names.append("HW_SLOWDOWN")
        if mask & _NVML_REASON_SW_THERMAL:
            names.append("SW_THERMAL")
        if mask & _NVML_REASON_HW_THERMAL:
            names.append("HW_THERMAL")
        if mask & _NVML_REASON_HW_POWER_BRAKE:
            names.append("HW_POWER_BRAKE")
        return bool(mask & _NVML_THERMAL_MASK), (", ".join(names) if names else hex(mask))

    cleaned = _ascii_no_dashes(raw).strip()
    if not cleaned or cleaned.lower() in ("none", "not active", "[n/a]", "[not supported]", "n/a"):
        return False, "None"

    if cleaned.lower().startswith("0x"):
        try:
            mask = int(cleaned, 16)
        except ValueError:
            return False, cleaned
        return parse_throttle_reasons(mask)

    low = cleaned.lower()
    throttled = any(
        kw in low
        for kw in (
            "thermal",
            "hw_slowdown",
            "hw slowdown",
            "power_brake",
            "power brake",
            "thm_core",
            "thm_gfx",
            "thm_soc",
            "prochot",
        )
    )
    return throttled, cleaned


def parse_nvidia_smi_csv(text: str, *, gpu_index: int = 0) -> dict[str, Any]:
    """Parse CSV output from nvidia-smi --query-gpu=... --format=csv,noheader,nounits."""
    result: dict[str, Any] = {
        "available": False,
        "gpu_count": 0,
        "name": "",
        "gpu_util_pct": 0.0,
        "vram_bw_pct": 0.0,
        "vram_used_mib": 0.0,
        "vram_total_mib": 0.0,
        "temp_c": 0.0,
        "power_w": None,
        "power_limit_w": None,
        "thermal_throttled": False,
        "throttle_reasons": "None",
    }
    lines = [ln.strip() for ln in str(text).splitlines() if ln.strip()]
    if not lines:
        return result
    result["gpu_count"] = len(lines)
    idx = gpu_index if 0 <= gpu_index < len(lines) else 0
    parts = [p.strip() for p in lines[idx].split(",")]
    if len(parts) < 9:
        return result

    name = _ascii_no_dashes(parts[0])
    gpu_util = _parse_nvidia_float(parts[1])
    mem_util = _parse_nvidia_float(parts[2])
    vram_used = _parse_nvidia_float(parts[3])
    vram_total = _parse_nvidia_float(parts[4])
    temp_c = _parse_nvidia_float(parts[5])
    power_w = _parse_nvidia_float(parts[6])
    power_lim = _parse_nvidia_float(parts[7])
    reason_raw = ",".join(parts[8:]).strip()
    throttled, reason_label = parse_throttle_reasons(reason_raw)

    clean_power_w = round(power_w, 2) if (power_w is not None and power_w > 0.0) else None
    clean_power_lim = round(power_lim, 2) if (power_lim is not None and power_lim > 0.0) else None

    result.update(
        {
            "available": True,
            "name": name,
            "gpu_util_pct": _clamp(gpu_util or 0.0, 0.0, 100.0),
            "vram_bw_pct": _clamp(mem_util or 0.0, 0.0, 100.0),
            "vram_used_mib": max(0.0, vram_used or 0.0),
            "vram_total_mib": max(0.0, vram_total or 0.0),
            "temp_c": max(0.0, temp_c or 0.0),
            "power_w": clean_power_w,
            "power_limit_w": clean_power_lim,
            "thermal_throttled": throttled,
            "throttle_reasons": reason_label,
        }
    )
    return result


class _NvmlUtilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _NvmlMemoryV1(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class _NvmlMemoryV2(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint),
        ("total", ctypes.c_ulonglong),
        ("reserved", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class NvmlSampler:
    """Zero-fork ctypes libnvidia-ml.so.1 sampler with safe nvidia-smi fallback."""

    def __init__(
        self,
        device_index: int = 0,
        *,
        cuda_selector: str | None = None,
        lib_loader: Callable[[str], Any] | None = None,
        cmd_runner: Callable[..., Any] | None = None,
    ) -> None:
        self.device_index = int(device_index)
        env_sel = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
        self.cuda_selector = cuda_selector if cuda_selector is not None else (env_sel or None)
        self._lib_loader = lib_loader or ctypes.CDLL
        self._cmd_runner = cmd_runner
        self._lib: Any = None
        self._handle: Any = None
        self._initialized = False
        self.available = False

    def __enter__(self) -> NvmlSampler:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        _ = (exc_type, exc, tb)
        self.close()

    def open(self) -> bool:
        self.close()
        candidates = (
            ("nvml.dll", "libnvidia-ml.so.1", "libnvidia-ml.so")
            if sys.platform == "win32"
            else ("libnvidia-ml.so.1", "libnvidia-ml.so")
        )
        lib: Any = None
        for candidate in candidates:
            try:
                lib = self._lib_loader(candidate)
                if lib is not None:
                    break
            except (OSError, RuntimeError):
                lib = None
        if lib is None:
            return False

        try:
            init_fn = getattr(lib, "nvmlInit_v2", None) or getattr(lib, "nvmlInit", None)
            if init_fn is None or init_fn() != 0:
                return False
            self._lib = lib
            self._initialized = True
            handle = ctypes.c_void_p()
            got = False
            sel = str(self.cuda_selector or "").strip()
            if sel.startswith("GPU-"):
                get_uuid = getattr(lib, "nvmlDeviceGetHandleByUUID", None)
                if get_uuid is not None and get_uuid(sel.encode("ascii", errors="ignore"), ctypes.byref(handle)) == 0:
                    got = True
            if not got:
                idx = int(sel) if sel.isdigit() else self.device_index
                get_h = getattr(lib, "nvmlDeviceGetHandleByIndex_v2", None) or getattr(
                    lib, "nvmlDeviceGetHandleByIndex", None
                )
                if get_h is None or get_h(ctypes.c_uint(max(0, idx)), ctypes.byref(handle)) != 0:
                    self.close()
                    return False
            self._handle = handle
            self.available = True
            return True
        except (OSError, AttributeError, ValueError, TypeError, ctypes.ArgumentError):
            self.close()
            return False

    def sample(self, *, fallback_smi: bool = True, timeout: float = MAX_SAMPLER_TIMEOUT_S) -> dict[str, Any]:
        """Sample live NVML metrics including PCIe throughput and safe power sanitization."""
        out: dict[str, Any] = {
            "available": False,
            "source": "unavailable",
            "name": "",
            "gpu_util_pct": 0.0,
            "vram_bw_pct": 0.0,
            "vram_used_mib": 0.0,
            "vram_total_mib": 0.0,
            "temp_c": 0.0,
            "power_w": None,
            "power_limit_w": None,
            "thermal_throttled": False,
            "throttle_reasons": "None",
            "pcie_tx_kbps": None,
            "pcie_rx_kbps": None,
            "pcie_tx_mbps": None,
            "pcie_rx_mbps": None,
            "measured_pcie_gbps": None,
            "clk_sm_mhz": None,
            "clk_mem_mhz": None,
            "clk_mem_max_mhz": None,
            "pstate": None,
            "pcie_link_width": None,
            "pcie_link_width_max": None,
        }
        if self.available and self._lib is not None and self._handle is not None:
            out["available"] = True
            out["source"] = "nvml"
            try:
                name_fn = getattr(self._lib, "nvmlDeviceGetName", None)
                if name_fn is not None:
                    buf = ctypes.create_string_buffer(96)
                    if name_fn(self._handle, buf, ctypes.c_uint(96)) == 0:
                        out["name"] = _ascii_no_dashes(buf.value.decode("utf-8", errors="replace").strip())

                util_fn = getattr(self._lib, "nvmlDeviceGetUtilizationRates", None)
                if util_fn is not None:
                    ut = _NvmlUtilization()
                    if util_fn(self._handle, ctypes.byref(ut)) == 0:
                        out["gpu_util_pct"] = _clamp(float(ut.gpu), 0.0, 100.0)
                        out["vram_bw_pct"] = _clamp(float(ut.memory), 0.0, 100.0)

                mib = 1024.0 * 1024.0
                mem_done = False
                mem2_fn = getattr(self._lib, "nvmlDeviceGetMemoryInfo_v2", None)
                if mem2_fn is not None:
                    m2 = _NvmlMemoryV2()
                    m2.version = (2 << 24) | ctypes.sizeof(_NvmlMemoryV2)
                    if mem2_fn(self._handle, ctypes.byref(m2)) == 0:
                        out["vram_used_mib"] = round(float(m2.used) / mib, 1)
                        out["vram_total_mib"] = round(float(m2.total) / mib, 1)
                        mem_done = True
                if not mem_done:
                    mem1_fn = getattr(self._lib, "nvmlDeviceGetMemoryInfo", None)
                    if mem1_fn is not None:
                        m1 = _NvmlMemoryV1()
                        if mem1_fn(self._handle, ctypes.byref(m1)) == 0:
                            out["vram_used_mib"] = round(float(m1.used) / mib, 1)
                            out["vram_total_mib"] = round(float(m1.total) / mib, 1)

                uval = ctypes.c_uint(0)
                tmp_fn = getattr(self._lib, "nvmlDeviceGetTemperature", None)
                if tmp_fn is not None and tmp_fn(self._handle, ctypes.c_int(0), ctypes.byref(uval)) == 0:
                    out["temp_c"] = float(uval.value)

                # Mobile Pascal (e.g. Quadro P1000 Mobile) returns power_mw == 0 or non-zero rc -> None!
                pwr_fn = getattr(self._lib, "nvmlDeviceGetPowerUsage", None)
                if pwr_fn is not None:
                    pval = ctypes.c_uint(0)
                    if pwr_fn(self._handle, ctypes.byref(pval)) == 0 and int(pval.value) > 0:
                        out["power_w"] = round(float(pval.value) / 1000.0, 2)

                plim_fn = getattr(self._lib, "nvmlDeviceGetPowerManagementLimit", None)
                if plim_fn is not None:
                    lval = ctypes.c_uint(0)
                    if plim_fn(self._handle, ctypes.byref(lval)) == 0 and int(lval.value) > 0:
                        out["power_limit_w"] = round(float(lval.value) / 1000.0, 2)

                rsn_fn = getattr(self._lib, "nvmlDeviceGetCurrentClocksEventReasons", None) or getattr(
                    self._lib, "nvmlDeviceGetCurrentClocksThrottleReasons", None
                )
                if rsn_fn is not None:
                    ull = ctypes.c_ulonglong(0)
                    if rsn_fn(self._handle, ctypes.byref(ull)) == 0:
                        throttled, reason_txt = parse_throttle_reasons(int(ull.value))
                        out["thermal_throttled"] = throttled
                        out["throttle_reasons"] = reason_txt

                pcie_fn = getattr(self._lib, "nvmlDeviceGetPcieThroughput", None)
                if pcie_fn is not None:
                    tx_val = ctypes.c_uint(0)
                    rx_val = ctypes.c_uint(0)
                    got_tx = pcie_fn(self._handle, ctypes.c_int(0), ctypes.byref(tx_val)) == 0
                    got_rx = pcie_fn(self._handle, ctypes.c_int(1), ctypes.byref(rx_val)) == 0
                    if got_tx:
                        out["pcie_tx_kbps"] = int(tx_val.value)
                        out["pcie_tx_mbps"] = round(float(tx_val.value) * 8.0 / 1000.0, 3)
                    if got_rx:
                        out["pcie_rx_kbps"] = int(rx_val.value)
                        out["pcie_rx_mbps"] = round(float(rx_val.value) * 8.0 / 1000.0, 3)
                    if got_tx or got_rx:
                        tot_kbps = float(out["pcie_tx_kbps"] or 0) + float(out["pcie_rx_kbps"] or 0)
                        out["measured_pcie_gbps"] = round(tot_kbps * 1024.0 / 1e9, 4)

                clk_fn = getattr(self._lib, "nvmlDeviceGetClockInfo", None)
                if clk_fn is not None:
                    sm_c = ctypes.c_uint(0)
                    mem_c = ctypes.c_uint(0)
                    if clk_fn(self._handle, ctypes.c_int(0), ctypes.byref(sm_c)) == 0:
                        out["clk_sm_mhz"] = float(sm_c.value)
                    if clk_fn(self._handle, ctypes.c_int(2), ctypes.byref(mem_c)) == 0:
                        out["clk_mem_mhz"] = float(mem_c.value)

                max_clk_fn = getattr(self._lib, "nvmlDeviceGetMaxClockInfo", None)
                if max_clk_fn is not None:
                    mem_max_c = ctypes.c_uint(0)
                    if max_clk_fn(self._handle, ctypes.c_int(2), ctypes.byref(mem_max_c)) == 0:
                        out["clk_mem_max_mhz"] = float(mem_max_c.value)

                ps_fn = getattr(self._lib, "nvmlDeviceGetPerformanceState", None)
                if ps_fn is not None:
                    ps_v = ctypes.c_int(0)
                    if ps_fn(self._handle, ctypes.byref(ps_v)) == 0:
                        out["pstate"] = int(ps_v.value)

                lw_fn = getattr(self._lib, "nvmlDeviceGetCurrPcieLinkWidth", None)
                if lw_fn is not None:
                    lw_v = ctypes.c_uint(0)
                    if lw_fn(self._handle, ctypes.byref(lw_v)) == 0:
                        out["pcie_link_width"] = int(lw_v.value)

                mlw_fn = getattr(self._lib, "nvmlDeviceGetMaxPcieLinkWidth", None)
                if mlw_fn is not None:
                    mlw_v = ctypes.c_uint(0)
                    if mlw_fn(self._handle, ctypes.byref(mlw_v)) == 0:
                        out["pcie_link_width_max"] = int(mlw_v.value)
            except (OSError, AttributeError, ValueError, TypeError, ctypes.ArgumentError):
                return out
            return out

        if fallback_smi:
            smi = sample_nvidia_gpu(
                self.device_index,
                timeout=timeout,
                cmd_runner=self._cmd_runner,
                enable_nvml_pcie=False,
            )
            if smi.get("available"):
                smi["source"] = "nvidia-smi"
                smi.setdefault("measured_pcie_gbps", None)
                return smi
        return out

    def close(self) -> None:
        if self._initialized and self._lib is not None:
            shut_fn = getattr(self._lib, "nvmlShutdown", None)
            if shut_fn is not None:
                try:
                    shut_fn()
                except (OSError, AttributeError, ValueError, TypeError, ctypes.ArgumentError) as exc:
                    _ = exc
        self._initialized = False
        self.available = False
        self._handle = None
        self._lib = None


def sample_nvml_pcie_kbps(
    device_index: int = 0,
    *,
    lib_loader: Callable[[str], Any] | None = None,
) -> dict[str, int | None]:
    """Lightweight ctypes NVML helper returning PCIe TX/RX KB/s."""
    sampler = NvmlSampler(device_index=device_index, lib_loader=lib_loader)
    if not sampler.open():
        return {"pcie_tx_kbps": None, "pcie_rx_kbps": None}
    try:
        snap = sampler.sample(fallback_smi=False)
        return {
            "pcie_tx_kbps": snap.get("pcie_tx_kbps"),
            "pcie_rx_kbps": snap.get("pcie_rx_kbps"),
        }
    finally:
        sampler.close()


def sample_nvidia_gpu(
    gpu_index: int = 0,
    *,
    timeout: float = MAX_SAMPLER_TIMEOUT_S,
    cmd_runner: Callable[..., Any] | None = None,
    enable_nvml_pcie: bool = True,
    nvml_loader: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Query live GPU metrics via nvidia-smi (<= 1.0s) plus optional NVML PCIe throughput."""
    bounded_timeout = _clamp(_finite(timeout, MAX_SAMPLER_TIMEOUT_S), 0.1, MAX_SAMPLER_TIMEOUT_S)
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,utilization.gpu,utilization.memory,memory.used,memory.total,"
        "temperature.gpu,power.draw,power.limit,clocks_throttle_reasons.active",
        "--format=csv,noheader,nounits",
    ]
    runner = cmd_runner or subprocess.run
    parsed: dict[str, Any] = {
        "available": False,
        "gpu_count": 0,
        "name": "",
        "gpu_util_pct": 0.0,
        "vram_bw_pct": 0.0,
        "vram_used_mib": 0.0,
        "vram_total_mib": 0.0,
        "temp_c": 0.0,
        "power_w": None,
        "power_limit_w": None,
        "thermal_throttled": False,
        "throttle_reasons": "None",
        "pcie_tx_kbps": None,
        "pcie_rx_kbps": None,
        "measured_pcie_gbps": None,
    }
    try:
        proc = runner(cmd, capture_output=True, text=True, timeout=bounded_timeout, check=False)
        if getattr(proc, "returncode", 1) == 0 and getattr(proc, "stdout", ""):
            parsed.update(parse_nvidia_smi_csv(proc.stdout, gpu_index=gpu_index))
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return parsed

    if parsed["available"] and enable_nvml_pcie:
        pcie = sample_nvml_pcie_kbps(gpu_index, lib_loader=nvml_loader)
        tx = pcie.get("pcie_tx_kbps")
        rx = pcie.get("pcie_rx_kbps")
        parsed["pcie_tx_kbps"] = tx
        parsed["pcie_rx_kbps"] = rx
        if tx is not None or rx is not None:
            parsed["measured_pcie_gbps"] = round((float(tx or 0) + float(rx or 0)) * 1024.0 / 1e9, 4)
    return parsed


def _parse_proc_stat_cpu_line(stat_text: str) -> tuple[int, int] | None:
    """Return (active_ticks, total_ticks) from first aggregate `cpu ` line in /proc/stat."""
    for line in stat_text.splitlines():
        if line.startswith("cpu "):
            tokens = line.split()[1:]
            if len(tokens) < 4:
                return None
            try:
                nums = [int(tok) for tok in tokens]
            except ValueError:
                return None
            user, nice, system, idle = nums[0], nums[1], nums[2], nums[3]
            iowait = nums[4] if len(nums) > 4 else 0
            irq = nums[5] if len(nums) > 5 else 0
            softirq = nums[6] if len(nums) > 6 else 0
            steal = nums[7] if len(nums) > 7 else 0
            idle_all = idle + iowait
            non_idle = user + nice + system + irq + softirq + steal
            return non_idle, idle_all + non_idle
    return None


def _parse_proc_meminfo(meminfo_text: str) -> dict[str, int]:
    """Parse /proc/meminfo key-value pairs in kB."""
    vals: dict[str, int] = {}
    for line in meminfo_text.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        parts = rest.strip().split()
        if not parts:
            continue
        try:
            vals[key.strip()] = int(parts[0])
        except ValueError:
            continue
    return vals


def _parse_proc_pid_status(status_text: str) -> tuple[int | None, int | None]:
    """Extract (VmRSS_kb, VmSwap_kb) from /proc/<pid>/status text."""
    vm_rss: int | None = None
    vm_swap: int | None = None
    for line in status_text.splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split(":", 1)[1].strip().split()
            if parts:
                try:
                    vm_rss = int(parts[0])
                except ValueError:
                    vm_rss = None
        elif line.startswith("VmSwap:"):
            parts = line.split(":", 1)[1].strip().split()
            if parts:
                try:
                    vm_swap = int(parts[0])
                except ValueError:
                    vm_swap = None
    return vm_rss, vm_swap


def _parse_proc_schedstat(schedstat_text: str) -> tuple[int, int] | None:
    """Parse /proc/<pid>/schedstat (run_ns, wait_ns, pcount) -> (run_ns, wait_ns)."""
    parts = schedstat_text.strip().split()
    if len(parts) < 2:
        return None
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return None


def _find_target_pid_proc(proc_dir: Path) -> tuple[int | None, str]:
    """Scan /proc/[0-9]*/comm for llama-server (zero shell-out)."""
    if not proc_dir.is_dir():
        return None, ""
    best_pid: int | None = None
    best_comm = ""
    best_rss = -1
    try:
        entries = list(proc_dir.iterdir())
    except OSError:
        return None, ""
    for entry in entries:
        name = entry.name
        if not name.isdigit():
            continue
        try:
            comm = (entry / "comm").read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if comm != "llama-server":
            continue
        pid = int(name)
        rss_kb = 0
        try:
            status_txt = (entry / "status").read_text(encoding="utf-8", errors="replace")
            rss_parsed, _ = _parse_proc_pid_status(status_txt)
            rss_kb = rss_parsed or 0
        except OSError:
            rss_kb = 0
        if best_pid is None or rss_kb > best_rss:
            best_pid = pid
            best_comm = comm
            best_rss = rss_kb
    return best_pid, best_comm


def _fallback_host_memory_mib() -> tuple[float, float]:
    """Best-effort non-Linux host total/used RAM in MiB without shelling out."""
    if sys.platform == "win32":
        class _MemStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_uint32),
                ("dwMemoryLoad", ctypes.c_uint32),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64),
            ]

        try:
            st = _MemStatusEx()
            st.dwLength = ctypes.sizeof(_MemStatusEx)
            windll = getattr(ctypes, "windll", None)
            if windll is not None and windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                mib = 1024.0 * 1024.0
                tot = float(st.ullTotalPhys) / mib
                used = max(0.0, float(st.ullTotalPhys - st.ullAvailPhys) / mib)
                return round(tot, 1), round(used, 1)
        except (OSError, AttributeError, ValueError):
            return 0.0, 0.0
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_sz = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_sz > 0:
            tot_mib = float(pages * page_sz) / (1024.0 * 1024.0)
            return round(tot_mib, 1), 0.0
    except (OSError, ValueError, AttributeError):
        return 0.0, 0.0
    return 0.0, 0.0


def sample_host_linux(
    target_pid: int | None = None,
    *,
    proc_root: str | Path = "/proc",
    cpu_state: dict[str, tuple[int, int]] | None = None,
    sched_state: dict[str, tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Sample CPU % (/proc/stat), RAM/swap (/proc/meminfo), VmRSS/VmSwap, and schedstat."""
    proc_dir = Path(proc_root)
    out: dict[str, Any] = {
        "available": False,
        "cpu_util_pct": 0.0,
        "ram_used_mib": 0.0,
        "ram_total_mib": 0.0,
        "system_swap_total_kb": 0,
        "system_swap_used_kb": 0,
        "target_pid": target_pid,
        "target_comm": "",
        "vm_rss_kb": None,
        "vm_swap_kb": None,
        "swap_thrash_alarm": False,
        "cpu_sched_wait_pct": None,
    }

    if not proc_dir.is_dir():
        tot_mib, used_mib = _fallback_host_memory_mib()
        out["ram_total_mib"] = tot_mib
        out["ram_used_mib"] = used_mib
        return out

    state_key = str(proc_dir.resolve()) if proc_dir.exists() else str(proc_dir)

    stat_path = proc_dir / "stat"
    if stat_path.is_file():
        try:
            ticks = _parse_proc_stat_cpu_line(stat_path.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            ticks = None
        if ticks is not None:
            out["available"] = True
            active_now, total_now = ticks
            if cpu_state is not None:
                prev = cpu_state.get(state_key)
                cpu_state[state_key] = (active_now, total_now)
            else:
                with _PROC_STATE_LOCK:
                    prev = _PROC_CPU_PREV.get(state_key)
                    _PROC_CPU_PREV[state_key] = (active_now, total_now)
            if prev is not None:
                d_active = active_now - prev[0]
                d_total = total_now - prev[1]
                if d_total > 0 and d_active >= 0:
                    out["cpu_util_pct"] = round(_clamp(100.0 * d_active / d_total, 0.0, 100.0), 1)

    meminfo_path = proc_dir / "meminfo"
    if meminfo_path.is_file():
        try:
            minfo = _parse_proc_meminfo(meminfo_path.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            minfo = {}
        if minfo:
            out["available"] = True
            mem_tot_kb = max(0, minfo.get("MemTotal", 0))
            if "MemAvailable" in minfo:
                mem_avail_kb = max(0, minfo["MemAvailable"])
            else:
                mem_avail_kb = max(
                    0,
                    minfo.get("MemFree", 0) + minfo.get("Buffers", 0) + minfo.get("Cached", 0),
                )
            ram_used_kb = max(0, mem_tot_kb - mem_avail_kb)
            out["ram_total_mib"] = round(mem_tot_kb / 1024.0, 1)
            out["ram_used_mib"] = round(ram_used_kb / 1024.0, 1)
            sw_tot_kb = max(0, minfo.get("SwapTotal", 0))
            sw_free_kb = max(0, minfo.get("SwapFree", 0))
            out["system_swap_total_kb"] = sw_tot_kb
            out["system_swap_used_kb"] = max(0, sw_tot_kb - sw_free_kb)

    resolved_pid = target_pid
    if resolved_pid is None:
        resolved_pid, found_comm = _find_target_pid_proc(proc_dir)
        out["target_pid"] = resolved_pid
        out["target_comm"] = found_comm
    else:
        comm_path = proc_dir / str(resolved_pid) / "comm"
        if comm_path.is_file():
            try:
                out["target_comm"] = comm_path.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                out["target_comm"] = ""

    if resolved_pid is not None:
        pid_dir = proc_dir / str(resolved_pid)
        status_path = pid_dir / "status"
        if status_path.is_file():
            try:
                vm_rss, vm_swap = _parse_proc_pid_status(
                    status_path.read_text(encoding="utf-8", errors="replace")
                )
            except OSError:
                vm_rss, vm_swap = None, None
            out["vm_rss_kb"] = vm_rss
            out["vm_swap_kb"] = vm_swap
            if vm_swap is not None and vm_swap > 0:
                out["swap_thrash_alarm"] = True

        sched_path = pid_dir / "schedstat"
        if sched_path.is_file():
            try:
                sched_now = _parse_proc_schedstat(
                    sched_path.read_text(encoding="utf-8", errors="replace")
                )
            except OSError:
                sched_now = None
            if sched_now is not None:
                sched_key = f"{state_key}:{resolved_pid}"
                if sched_state is not None:
                    prev_sched = sched_state.get(sched_key)
                    sched_state[sched_key] = sched_now
                else:
                    with _PROC_STATE_LOCK:
                        prev_sched = _PROC_SCHED_PREV.get(sched_key)
                        _PROC_SCHED_PREV[sched_key] = sched_now
                if prev_sched is not None:
                    d_run = max(0, sched_now[0] - prev_sched[0])
                    d_wait = max(0, sched_now[1] - prev_sched[1])
                    d_all = d_run + d_wait
                    if d_all > 0:
                        out["cpu_sched_wait_pct"] = round(_clamp(100.0 * d_wait / d_all, 0.0, 100.0), 2)

    return out


# ---------------------------------------------------------------------------
# 4. Engine Live Samplers (strict timeout <= 1.0s)
# ---------------------------------------------------------------------------


def _parse_prom_labels(raw_labels: str) -> dict[str, str]:
    labels: dict[str, str] = {}
    if not raw_labels:
        return labels
    for m in _PROM_LABEL_RE.finditer(raw_labels):
        key = m.group(1)
        val = m.group(2).replace('\\"', '"').replace("\\\\", "\\")
        labels[key] = val
    return labels


def _normalize_pct_ratio(val: float) -> float:
    """Convert [0..1] fraction or [0..100] percent safely to [0.0, 100.0]."""
    if not math.isfinite(val) or val <= 0.0:
        return 0.0
    if val <= 1.0:
        return round(_clamp(val * 100.0, 0.0, 100.0), 2)
    return round(_clamp(val, 0.0, 100.0), 2)


def parse_prometheus_metrics(
    text: str,
    *,
    prev_counters: Mapping[str, float] | None = None,
    dt_s: float | None = None,
) -> dict[str, Any]:
    """Parse Prometheus exposition text for llama.cpp, custom hooks, vLLM, and SGLang."""
    engine_votes: dict[str, int] = {"llamacpp": 0, "vllm": 0, "sglang": 0}
    tok_s_decode: float | None = None
    tok_s_prompt: float | None = None
    kv_cache_pct: float | None = None
    requests_running: int | None = None
    active_model = ""
    op_ms: dict[str, float] = {}
    counters: dict[str, float] = {}
    moe_cache_hit_pct: float | None = None
    moe_unique_experts: float | None = None
    pcie_h2d_bytes_tok: float | None = None
    pcie_d2h_bytes_tok: float | None = None
    pcie_transfers_tok: float | None = None
    itl_p50_ms: float | None = None
    itl_p95_ms: float | None = None
    itl_p99_ms: float | None = None

    for line in str(text).splitlines():
        st = line.strip()
        if not st or st.startswith("#"):
            continue
        m = _PROM_LINE_RE.match(st)
        if not m:
            continue
        metric = m.group(1)
        raw_labels = m.group(2) or ""
        val = _finite(m.group(3), 0.0)
        labels = _parse_prom_labels(raw_labels)

        if not active_model:
            for mkey in ("model_name", "model", "served_model_name"):
                if labels.get(mkey):
                    active_model = _ascii_no_dashes(labels[mkey])
                    break

        if metric.startswith("llamacpp:"):
            engine_votes["llamacpp"] += 1
            if metric == "llamacpp:predicted_tokens_seconds":
                tok_s_decode = max(0.0, val)
            elif metric == "llamacpp:prompt_tokens_seconds":
                tok_s_prompt = max(0.0, val)
            elif metric == "llamacpp:kv_cache_usage_ratio":
                kv_cache_pct = round(_clamp(val * 100.0, 0.0, 100.0), 2)
            elif metric == "llamacpp:requests_processing":
                requests_running = max(0, int(round(val)))
            elif metric == "llamacpp:itl_p50_ms":
                itl_p50_ms = max(0.0, val)
            elif metric == "llamacpp:itl_p95_ms":
                itl_p95_ms = max(0.0, val)
            elif metric == "llamacpp:itl_p99_ms":
                itl_p99_ms = max(0.0, val)
            elif metric in (
                "llamacpp:tokens_predicted_total",
                "llamacpp:prompt_tokens_total",
                "llamacpp:tokens_predicted_seconds_total",
                "llamacpp:prompt_seconds_total",
            ):
                counters[metric] = counters.get(metric, 0.0) + max(0.0, val)
        elif metric == "orion_layer_op_ms":
            engine_votes["llamacpp"] += 1
            op_name = (labels.get("op") or "other").strip().lower()
            op_ms[op_name] = round(op_ms.get(op_name, 0.0) + max(0.0, val), 4)
        elif metric.startswith("orion_"):
            engine_votes["llamacpp"] += 1
            if metric == "orion_moe_cache_hit_ratio":
                moe_cache_hit_pct = _normalize_pct_ratio(val)
            elif metric == "orion_moe_unique_experts_per_step":
                moe_unique_experts = round(max(0.0, val), 3)
            elif metric == "orion_pcie_h2d_bytes_per_tok":
                pcie_h2d_bytes_tok = max(0.0, val)
            elif metric == "orion_pcie_d2h_bytes_per_tok":
                pcie_d2h_bytes_tok = max(0.0, val)
            elif metric == "orion_pcie_transfers_per_tok":
                pcie_transfers_tok = max(0.0, val)
            elif metric == "orion_itl_p50_ms":
                itl_p50_ms = round(max(0.0, val), 2)
            elif metric == "orion_itl_p95_ms":
                itl_p95_ms = round(max(0.0, val), 2)
            elif metric == "orion_itl_p99_ms":
                itl_p99_ms = round(max(0.0, val), 2)
        elif metric.startswith("vllm:"):
            engine_votes["vllm"] += 1
            if metric == "vllm:gpu_cache_usage_perc":
                kv_cache_pct = _normalize_pct_ratio(val)
            elif metric == "vllm:num_requests_running":
                requests_running = (requests_running or 0) + max(0, int(round(val)))
            elif metric in ("vllm:generation_tokens_total", "vllm:prompt_tokens_total"):
                counters[metric] = counters.get(metric, 0.0) + max(0.0, val)
            elif metric == "vllm:avg_generation_throughput_toks_per_s":
                tok_s_decode = max(0.0, val)
            elif metric == "vllm:avg_prompt_throughput_toks_per_s":
                tok_s_prompt = max(0.0, val)
            elif metric == "vllm:time_per_output_token_seconds":
                q = labels.get("quantile")
                if q == "0.5":
                    itl_p50_ms = round(max(0.0, val) * 1000.0, 2)
                elif q == "0.95":
                    itl_p95_ms = round(max(0.0, val) * 1000.0, 2)
                elif q == "0.99":
                    itl_p99_ms = round(max(0.0, val) * 1000.0, 2)
        elif metric.startswith("sglang:"):
            engine_votes["sglang"] += 1
            if metric == "sglang:token_usage":
                kv_cache_pct = _normalize_pct_ratio(val)
            elif metric == "sglang:num_running_reqs":
                requests_running = (requests_running or 0) + max(0, int(round(val)))
            elif metric in ("sglang:gen_throughput", "sglang:decode_throughput"):
                tok_s_decode = max(0.0, val)
            elif metric in ("sglang:generation_tokens_total", "sglang:prompt_tokens_total"):
                counters[metric] = counters.get(metric, 0.0) + max(0.0, val)

    # Rate delta fallback from cumulative token counters when instantaneous gauge is missing or zero.
    if prev_counters is not None and dt_s is not None and dt_s > 0.0:
        if tok_s_decode is None or tok_s_decode <= 0.0:
            for ckey in (
                "llamacpp:tokens_predicted_total",
                "vllm:generation_tokens_total",
                "sglang:generation_tokens_total",
            ):
                if ckey in counters and ckey in prev_counters:
                    delta = counters[ckey] - _finite(prev_counters[ckey], 0.0)
                    if delta >= 0.0:
                        tok_s_decode = round(delta / dt_s, 3)
                        break
        if tok_s_prompt is None or tok_s_prompt <= 0.0:
            for pkey in (
                "llamacpp:prompt_tokens_total",
                "vllm:prompt_tokens_total",
                "sglang:prompt_tokens_total",
            ):
                if pkey in counters and pkey in prev_counters:
                    delta = counters[pkey] - _finite(prev_counters[pkey], 0.0)
                    if delta >= 0.0:
                        tok_s_prompt = round(delta / dt_s, 3)
                        break

    engine_detected = "unknown"
    best_votes = max(engine_votes.values())
    if best_votes > 0:
        for eng in ("llamacpp", "vllm", "sglang"):
            if engine_votes[eng] == best_votes:
                engine_detected = eng
                break

    return {
        "engine_detected": engine_detected,
        "active_model": active_model,
        "tok_s_decode": round(tok_s_decode or 0.0, 3),
        "tok_s_prompt": round(tok_s_prompt or 0.0, 3),
        "kv_cache_pct": round(kv_cache_pct or 0.0, 2),
        "requests_running": int(requests_running or 0),
        "orion_layer_op_ms": op_ms,
        "counters": counters,
        "moe_cache_hit_pct": moe_cache_hit_pct,
        "moe_unique_experts_per_step": moe_unique_experts,
        "pcie_h2d_bytes_per_tok": pcie_h2d_bytes_tok,
        "pcie_d2h_bytes_per_tok": pcie_d2h_bytes_tok,
        "pcie_transfers_per_tok": pcie_transfers_tok,
        "itl_p50_ms": itl_p50_ms,
        "itl_p95_ms": itl_p95_ms,
        "itl_p99_ms": itl_p99_ms,
    }


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Disable HTTP 3xx redirects to prevent SSRF redirect pivots."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        raise urllib.error.HTTPError(
            req.full_url,
            int(code),
            "HTTP redirects are disabled for telemetry endpoints",
            headers,
            fp,
        )


def _http_get_text(url: str, *, timeout: float = MAX_SAMPLER_TIMEOUT_S) -> str | None:
    """Bounded HTTP(S) GET (redirects disabled) returning UTF-8 text or None on failure."""
    normalized = validate_endpoint_url(url)
    bounded = _clamp(_finite(timeout, MAX_SAMPLER_TIMEOUT_S), 0.1, MAX_SAMPLER_TIMEOUT_S)
    req = urllib.request.Request(normalized, headers={"Accept": "application/json, text/plain"})
    opener = urllib.request.build_opener(_NoRedirectHandler())
    try:
        with opener.open(req, timeout=bounded) as resp:
            status = getattr(resp, "status", 200)
            if int(status) >= 400:
                return None
            return resp.read(2 * 1024 * 1024).decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        try:
            exc.close()
        except Exception:
            pass
        return None
    except (urllib.error.URLError, OSError, TimeoutError, ValueError):
        return None


def sample_llamacpp_slots(
    base_url: str,
    *,
    timeout: float = MAX_SAMPLER_TIMEOUT_S,
    http_get: Callable[[str, float], str | None] | None = None,
) -> dict[str, Any]:
    """Query llama.cpp /slots JSON endpoint for active slots, n_ctx, and model name."""
    out: dict[str, Any] = {
        "available": False,
        "slots_total": 0,
        "slots_processing": 0,
        "n_ctx": 0,
        "model": "",
    }
    target = _build_probe_url(base_url, "/slots")
    getter = http_get or (lambda u, t: _http_get_text(u, timeout=t))
    bounded = _clamp(_finite(timeout, MAX_SAMPLER_TIMEOUT_S), 0.1, MAX_SAMPLER_TIMEOUT_S)
    raw = getter(target, bounded)
    if not raw:
        return out
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return out
    if not isinstance(payload, list):
        return out

    processing = 0
    max_ctx = 0
    model_name = ""
    for item in payload:
        if not isinstance(item, dict):
            continue
        is_proc = bool(item.get("is_processing")) or int(_finite(item.get("state"), 0.0)) != 0
        if is_proc:
            processing += 1
        n_ctx = int(_finite(item.get("n_ctx"), 0.0))
        if n_ctx > max_ctx:
            max_ctx = n_ctx
        if not model_name and item.get("model"):
            model_name = _ascii_no_dashes(item["model"])

    out.update(
        {
            "available": True,
            "slots_total": len(payload),
            "slots_processing": processing,
            "n_ctx": max_ctx,
            "model": model_name,
        }
    )
    return out


def sample_ollama_ps(
    base_url: str,
    *,
    timeout: float = MAX_SAMPLER_TIMEOUT_S,
    http_get: Callable[[str, float], str | None] | None = None,
) -> dict[str, Any]:
    """Query Ollama /api/ps JSON endpoint for active model and VRAM allocation."""
    out: dict[str, Any] = {
        "available": False,
        "active_model": "",
        "size_mib": 0.0,
        "size_vram_mib": 0.0,
        "models": [],
    }
    target = _build_probe_url(base_url, "/api/ps")
    getter = http_get or (lambda u, t: _http_get_text(u, timeout=t))
    bounded = _clamp(_finite(timeout, MAX_SAMPLER_TIMEOUT_S), 0.1, MAX_SAMPLER_TIMEOUT_S)
    raw = getter(target, bounded)
    if not raw:
        return out
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return out
    if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
        return out

    mib = 1024.0 * 1024.0
    models_out: list[dict[str, Any]] = []
    tot_bytes = 0.0
    vram_bytes = 0.0
    active_model = ""
    for entry in payload["models"]:
        if not isinstance(entry, dict):
            continue
        name = _ascii_no_dashes(entry.get("name") or entry.get("model") or "")
        sz = max(0.0, _finite(entry.get("size"), 0.0))
        sz_vram = max(0.0, _finite(entry.get("size_vram"), 0.0))
        tot_bytes += sz
        vram_bytes += sz_vram
        if not active_model and name:
            active_model = name
        models_out.append(
            {
                "name": name,
                "size_mib": round(sz / mib, 1),
                "size_vram_mib": round(sz_vram / mib, 1),
            }
        )

    out.update(
        {
            "available": True,
            "active_model": active_model,
            "size_mib": round(tot_bytes / mib, 1),
            "size_vram_mib": round(vram_bytes / mib, 1),
            "models": models_out,
        }
    )
    return out


# ---------------------------------------------------------------------------
# 5. Latency Decomposition & Bottleneck Classification
# ---------------------------------------------------------------------------


def build_latency_breakdown(
    *,
    tok_s_decode: float,
    orion_layer_op_ms: Mapping[str, float] | None = None,
    ram_bw_pct: float = 0.0,
    vram_bw_pct: float = 0.0,
    pcie_bw_pct: float = 0.0,
    measured_ddr4_gbps: float | None = None,
    measured_pcie_gbps: float | None = None,
    pcie_bytes_per_tok: float | None = None,
    ddr4_roof_gbps: float = DEFAULT_HOST_DDR4_ROOF_GBPS,
    vram_roof_gbps: float = DEFAULT_GPU_VRAM_ROOF_GBPS,
    pcie_roof_gbps: float = DEFAULT_PCIE_GEN3_X16_GBPS,
) -> LatencyBreakdown:
    """Construct the collision-free Stage 3..6 decode latency breakdown with MB/tok and Ideal vs Real."""
    op_map = {str(k).lower(): max(0.0, _finite(v, 0.0)) for k, v in (orion_layer_op_ms or {}).items()}
    step_ms = (1000.0 / tok_s_decode) if tok_s_decode > 0.05 else 0.0
    ddr4_roof = max(1.0, _finite(ddr4_roof_gbps, DEFAULT_HOST_DDR4_ROOF_GBPS))
    vram_roof = max(1.0, _finite(vram_roof_gbps, DEFAULT_GPU_VRAM_ROOF_GBPS))
    pcie_roof = max(1.0, _finite(pcie_roof_gbps, DEFAULT_PCIE_GEN3_X16_GBPS))

    if op_map and sum(op_map.values()) > 0.0:
        moe_cpu = op_map.get("moe_cpu", 0.0)
        attn_kv = (
            op_map.get("attn_kv", 0.0)
            + op_map.get("dense_gpu", 0.0)
            + op_map.get("ssm", 0.0)
            + op_map.get("moe_gpu", 0.0)
        )
        launch = (
            op_map.get("pcie_copy", 0.0)
            + op_map.get("topk", 0.0)
            + op_map.get("gpu_idle", 0.0)
        )
        spec = op_map.get("draft_verify", 0.0)
        known = moe_cpu + attn_kv + launch + spec
        ops_sum = known + op_map.get("other", 0.0)
        total_ms = max(step_ms, ops_sum)
        residual = max(0.0, op_map.get("other", 0.0) + max(0.0, total_ms - ops_sum))
        source = "measured_ops"
    elif step_ms > 0.0:
        total_ms = step_ms
        ram_w = max(0.05, ram_bw_pct) if ram_bw_pct > 25.0 else 0.15
        vram_w = max(0.15, vram_bw_pct)
        pcie_w = max(0.08, pcie_bw_pct * 0.5)
        w_sum = ram_w + vram_w + pcie_w
        explained_frac = 0.88
        moe_cpu = total_ms * explained_frac * (ram_w / w_sum) * 0.85
        attn_kv = total_ms * explained_frac * (vram_w / w_sum) * 0.85
        launch = total_ms * explained_frac * (pcie_w / w_sum + 0.12)
        spec = max(0.0, total_ms * explained_frac - (moe_cpu + attn_kv + launch))
        residual = max(0.0, total_ms - (moe_cpu + attn_kv + launch + spec))
        source = "estimated"
    else:
        total_ms = 0.0
        moe_cpu = attn_kv = launch = spec = residual = 0.0
        source = "estimated"

    ddr4_real_gbps = (
        max(0.0, _finite(measured_ddr4_gbps, 0.0))
        if measured_ddr4_gbps is not None
        else ddr4_roof * _clamp(ram_bw_pct / 100.0, 0.0, 1.0)
    )
    vram_real_gbps = vram_roof * _clamp(vram_bw_pct / 100.0, 0.0, 1.0)
    pcie_real_gbps = (
        max(0.0, _finite(measured_pcie_gbps, 0.0))
        if measured_pcie_gbps is not None
        else pcie_roof * _clamp(pcie_bw_pct / 100.0, 0.0, 1.0)
    )

    moe_mb = round(moe_cpu * ddr4_real_gbps, 1) if (moe_cpu > 0.0 and ddr4_real_gbps > 0.0) else 0.0
    moe_ideal = round(moe_mb / ddr4_roof, 3) if moe_mb > 0.0 else (round(moe_cpu * 0.85, 3) if moe_cpu > 0.0 else 0.0)
    moe_eta = round(_clamp(100.0 * moe_ideal / moe_cpu, 0.0, 100.0), 1) if moe_cpu > 0.0 else 0.0
    moe_tax = round(max(0.0, moe_cpu - moe_ideal), 3)

    attn_mb = round(attn_kv * vram_real_gbps, 1) if (attn_kv > 0.0 and vram_real_gbps > 0.0) else 0.0
    attn_ideal = round(attn_mb / vram_roof, 3) if attn_mb > 0.0 else (round(attn_kv * 0.75, 3) if attn_kv > 0.0 else 0.0)
    attn_eta = round(_clamp(100.0 * attn_ideal / attn_kv, 0.0, 100.0), 1) if attn_kv > 0.0 else 0.0
    attn_tax = round(max(0.0, attn_kv - attn_ideal), 3)

    if pcie_bytes_per_tok is not None and pcie_bytes_per_tok > 0.0:
        pcie_mb = round(float(pcie_bytes_per_tok) / 1e6, 2)
    elif launch > 0.0 and pcie_real_gbps > 0.0:
        pcie_mb = round(launch * pcie_real_gbps, 2)
    else:
        pcie_mb = 0.0
    launch_ideal = round(pcie_mb / pcie_roof, 3) if pcie_mb > 0.0 else 0.0
    launch_eta = round(_clamp(100.0 * launch_ideal / launch, 0.0, 100.0), 1) if (launch > 0.0 and launch_ideal > 0.0) else 0.0
    launch_tax = round(max(0.0, launch - launch_ideal), 3)

    spec_ideal = round(spec * 0.75, 3) if spec > 0.0 else 0.0
    spec_eta = round(_clamp(100.0 * spec_ideal / spec, 0.0, 100.0), 1) if spec > 0.0 else 0.0
    spec_tax = round(max(0.0, spec - spec_ideal), 3)

    moe_prov = "IMC" if measured_ddr4_gbps is not None else ("OP-HOOK" if source == "measured_ops" else "EST")
    attn_prov = "OP-HOOK" if source == "measured_ops" else ("NVML" if vram_bw_pct > 0.0 else "EST")
    launch_prov = "CUDA-EV" if "gpu_idle" in op_map else ("NVML" if measured_pcie_gbps is not None else ("OP-HOOK" if source == "measured_ops" else "EST"))
    spec_prov = "OP-HOOK" if "draft_verify" in op_map else "EST"
    res_prov = "OP-HOOK" if source == "measured_ops" else "EST"

    raw_rows = (
        ("Stage 3a: MoE CPU", moe_cpu, "Stage 3", 3, moe_mb, ddr4_roof, moe_ideal, moe_eta, moe_tax, moe_prov),
        ("Stage 3b: Attn+KV", attn_kv, "Stage 3", 3, attn_mb, vram_roof, attn_ideal, attn_eta, attn_tax, attn_prov),
        ("Stage 4: Kernel/Idle", launch, "Stage 4", 4, pcie_mb, pcie_roof, launch_ideal, launch_eta, launch_tax, launch_prov),
        ("Stage 5: Spec/Batch", spec, "Stage 5", 5, None, None, spec_ideal, spec_eta, spec_tax, spec_prov),
        ("Stage 6: Residual", residual, "Stage 6", 6, None, None, 0.0, 0.0, round(residual, 3), res_prov),
    )
    components: list[dict[str, Any]] = []
    for label, ms_val, layer, stage_num, mb_tok, roof_gbs, idl_ms, eta, tax, prov in raw_rows:
        pct = round(100.0 * ms_val / total_ms, 1) if total_ms > 0.0 else 0.0
        components.append(
            LatencyComponent(
                label=label,
                ms=round(ms_val, 3),
                pct=pct,
                layer=layer,
                stage_num=stage_num,
                mb_per_tok=mb_tok,
                bus_roof_gbps=roof_gbs,
                ideal_ms=idl_ms,
                eta_pct=eta,
                tax_ms=tax,
                provenance=prov,
            ).to_dict()
        )
    explained_ms = moe_cpu + attn_kv + launch + spec
    explained_pct = round(_clamp(100.0 * explained_ms / total_ms, 0.0, 100.0), 1) if total_ms > 0.0 else 0.0
    ideal_tot = round(moe_ideal + attn_ideal + launch_ideal + spec_ideal, 3)
    tax_tot = round(max(0.0, total_ms - ideal_tot), 3)
    tot_mb = round(moe_mb + attn_mb + pcie_mb, 1)
    return LatencyBreakdown(
        total_ms=round(total_ms, 3),
        source=source,
        components=components,
        explained_pct=explained_pct,
        ideal_total_ms=ideal_tot,
        kernel_tax_ms=tax_tot,
        total_mb_per_tok=tot_mb,
    )


def build_stages_summary(
    *,
    bus_limits: BusLimits,
    latency_breakdown: LatencyBreakdown,
    kv_cache_pct: float,
    requests_running: int,
    tok_s_decode: float,
    tok_s_prompt: float,
    roof_tok_s: float,
    roof_pct: float,
    bottleneck_code: str,
    bottleneck_summary: str,
    next_win_hint: str,
    sensor_badges: Mapping[str, str],
    moe_cache_hit_pct: float | None = None,
    moe_unique_experts_per_step: float | None = None,
    gpu_idle_ms: float | None = None,
    itl_p50_ms: float | None = None,
    itl_p95_ms: float | None = None,
    itl_p99_ms: float | None = None,
    joules_per_tok: float | None = None,
    tok_s_per_watt: float | None = None,
    spec_speedup_x: float | None = None,
    ddr4_roof_gbps: float = DEFAULT_HOST_DDR4_ROOF_GBPS,
    vram_roof_gbps: float = DEFAULT_GPU_VRAM_ROOF_GBPS,
    pcie_roof_gbps: float = DEFAULT_PCIE_GEN3_X16_GBPS,
) -> list[dict[str, Any]]:
    """Build the sequential collision-free Stage 1..6 telemetry summary stack."""
    comps = list(latency_breakdown.components or [])
    by_lbl = {str(c.get("label") or ""): c for c in comps}
    c3a = by_lbl.get("Stage 3a: MoE CPU", {})
    c3b = by_lbl.get("Stage 3b: Attn+KV", {})
    c4 = by_lbl.get("Stage 4: Kernel/Idle", {})
    c5 = by_lbl.get("Stage 5: Spec/Batch", {})
    c6 = by_lbl.get("Stage 6: Residual", {})

    ddr4_gbps = bus_limits.measured_ddr4_gbps
    pcie_gbps = bus_limits.measured_pcie_gbps
    rapl_w = (
        round((bus_limits.cpu_pkg_w or 0.0) + (bus_limits.dram_w or 0.0), 2)
        if (bus_limits.cpu_pkg_w is not None or bus_limits.dram_w is not None)
        else bus_limits.power_w
    )
    s1_metrics = {
        "vram_bw_pct": bus_limits.vram_bw_pct,
        "vram_roof_gbps": vram_roof_gbps,
        "ram_bw_pct": bus_limits.ram_bw_pct,
        "ddr4_gbps": ddr4_gbps,
        "ddr4_roof_gbps": ddr4_roof_gbps,
        "pcie_bw_pct": bus_limits.pcie_bw_pct,
        "pcie_gbps": pcie_gbps,
        "pcie_roof_gbps": pcie_roof_gbps,
        "temp_c": bus_limits.temp_c,
        "power_w": rapl_w,
        "thermal_throttled": bus_limits.thermal_throttled,
    }
    s1_prov = f"{sensor_badges.get('ddr4', 'EST')}/{sensor_badges.get('power', 'N/A')}/{sensor_badges.get('pcie', 'EST')}"

    vram_cap_pct = (
        round(100.0 * bus_limits.vram_used_mib / bus_limits.vram_total_mib, 1)
        if bus_limits.vram_total_mib > 0.0
        else 0.0
    )
    s2_metrics = {
        "vram_used_mib": bus_limits.vram_used_mib,
        "vram_total_mib": bus_limits.vram_total_mib,
        "vram_pct": vram_cap_pct,
        "kv_cache_pct": kv_cache_pct,
        "moe_cache_hit_pct": moe_cache_hit_pct,
        "swap_used_kb": bus_limits.swap_used_kb,
    }

    s3_real = round(_finite(c3a.get("ms"), 0.0) + _finite(c3b.get("ms"), 0.0), 3)
    s3_ideal = round(_finite(c3a.get("ideal_ms"), 0.0) + _finite(c3b.get("ideal_ms"), 0.0), 3)
    s3_mb = round(_finite(c3a.get("mb_per_tok"), 0.0) + _finite(c3b.get("mb_per_tok"), 0.0), 1)
    s3_eta = round(_clamp(100.0 * s3_ideal / s3_real, 0.0, 100.0), 1) if s3_real > 0.0 else 0.0
    s3_metrics = {
        "moe_cpu_mb_tok": _finite(c3a.get("mb_per_tok"), 0.0),
        "moe_cpu_ideal_ms": _finite(c3a.get("ideal_ms"), 0.0),
        "moe_cpu_real_ms": _finite(c3a.get("ms"), 0.0),
        "attn_kv_mb_tok": _finite(c3b.get("mb_per_tok"), 0.0),
        "attn_kv_ideal_ms": _finite(c3b.get("ideal_ms"), 0.0),
        "attn_kv_real_ms": _finite(c3b.get("ms"), 0.0),
        "total_mb_tok": s3_mb,
        "eta_pct": s3_eta,
    }

    s4_real = round(_finite(c4.get("ms"), 0.0), 3)
    s4_ideal = round(_finite(c4.get("ideal_ms"), 0.0), 3)
    s4_tax = round(max(0.0, latency_breakdown.kernel_tax_ms), 3)
    overall_eta = (
        round(_clamp(100.0 * latency_breakdown.ideal_total_ms / latency_breakdown.total_ms, 0.0, 100.0), 1)
        if latency_breakdown.total_ms > 0.0
        else 0.0
    )
    s4_metrics = {
        "overall_eta_pct": overall_eta,
        "kernel_tax_ms": s4_tax,
        "launch_idle_ms": s4_real,
        "gpu_idle_ms": gpu_idle_ms,
        "cpu_sched_wait_pct": bus_limits.cpu_sched_wait_pct,
        "pcie_mb_tok": _finite(c4.get("mb_per_tok"), 0.0),
    }

    s5_real = round(_finite(c5.get("ms"), 0.0), 3)
    s5_ideal = round(_finite(c5.get("ideal_ms"), 0.0), 3)
    s5_metrics = {
        "requests_running": requests_running,
        "moe_unique_experts_per_step": moe_unique_experts_per_step,
        "draft_verify_ms": s5_real,
        "spec_speedup_x": spec_speedup_x if spec_speedup_x is not None else 1.0,
    }

    s6_delta = round(_finite(c6.get("ms"), 0.0), 3)
    s6_metrics = {
        "tok_s_decode": tok_s_decode,
        "tok_s_prompt": tok_s_prompt,
        "roof_tok_s": roof_tok_s,
        "roof_pct": roof_pct,
        "total_ms": latency_breakdown.total_ms,
        "explained_pct": latency_breakdown.explained_pct,
        "residual_delta_ms": s6_delta,
        "itl_p50_ms": itl_p50_ms,
        "itl_p95_ms": itl_p95_ms,
        "itl_p99_ms": itl_p99_ms,
        "joules_per_tok": joules_per_tok,
        "tok_s_per_watt": tok_s_per_watt,
        "bottleneck_code": bottleneck_code,
    }

    return [
        {
            "stage": 1,
            "name": "Hardware Roofs",
            "question": "What is the hard speed of light?",
            "summary": (
                f"VRAM {bus_limits.vram_bw_pct:.0f}%/{vram_roof_gbps:.0f}G | "
                f"DDR4 {bus_limits.ram_bw_pct:.0f}%/{ddr4_roof_gbps:.1f}G | "
                f"PCIe {bus_limits.pcie_bw_pct:.0f}%/{pcie_roof_gbps:.1f}G"
            ),
            "metrics": s1_metrics,
            "provenance": s1_prov,
            "ideal_ms": 0.0,
            "real_ms": 0.0,
            "waste_ms": 0.0,
            "lever": "Keep clocks unthrottled and NVML/IMC/RAPL sensors active.",
        },
        {
            "stage": 2,
            "name": "Memory Layout",
            "question": "Where does every byte live?",
            "summary": (
                f"VRAM {bus_limits.vram_used_mib:.0f}/{bus_limits.vram_total_mib:.0f}M ({vram_cap_pct:.0f}%) | "
                f"KV {kv_cache_pct:.0f}% | Swap {bus_limits.swap_used_kb}kB"
            ),
            "metrics": s2_metrics,
            "provenance": "PROC/NVML",
            "ideal_ms": 0.0,
            "real_ms": 0.0,
            "waste_ms": 0.0,
            "lever": "Hold >=160 MiB VRAM headroom and VmSwap == 0 kB.",
        },
        {
            "stage": 3,
            "name": "Block Workload",
            "question": "How much traffic does 1 token move?",
            "summary": f"{s3_mb:.0f} MB/tok moved (Ideal {s3_ideal:.1f}ms -> Real {s3_real:.1f}ms, eta {s3_eta:.0f}%)",
            "metrics": s3_metrics,
            "provenance": f"{c3a.get('provenance', 'EST')}/{c3b.get('provenance', 'EST')}",
            "ideal_ms": s3_ideal,
            "real_ms": s3_real,
            "waste_ms": round(max(0.0, s3_real - s3_ideal), 3),
            "lever": "Cut DDR4 bytes/tok via VRAM MoE cache or Q4_0/IQ4_XS expert quant.",
        },
        {
            "stage": 4,
            "name": "Kernel Reality",
            "question": "How much roof does our code waste?",
            "summary": f"Overall eta {overall_eta:.0f}% | Kernel/Idle tax +{s4_tax:.2f}ms",
            "metrics": s4_metrics,
            "provenance": str(c4.get("provenance") or sensor_badges.get("ops") or "EST"),
            "ideal_ms": s4_ideal,
            "real_ms": s4_real,
            "waste_ms": s4_tax,
            "lever": "Use CUDA Graphs (ORION_W3_GRAPH=1) and fused kernels to cut launch/idle tax.",
        },
        {
            "stage": 5,
            "name": "Spec & Batching",
            "question": "How many tokens per bus pass?",
            "summary": f"N={requests_running} reqs | E_uniq={moe_unique_experts_per_step or 'N/A'} | Draft/Verify {s5_real:.2f}ms",
            "metrics": s5_metrics,
            "provenance": str(c5.get("provenance") or "EST"),
            "ideal_ms": s5_ideal,
            "real_ms": s5_real,
            "waste_ms": round(max(0.0, s5_real - s5_ideal), 3),
            "lever": "Tune adaptive spec depth k / batch union to maximize tokens per bus pass.",
        },
        {
            "stage": 6,
            "name": "Measured Reality",
            "question": "How fast is it and what do we fix next?",
            "summary": f"{tok_s_decode:.1f}/{roof_tok_s:.1f} t/s ({roof_pct:.1f}%) | Fit {latency_breakdown.explained_pct:.1f}% | {bottleneck_code}",
            "metrics": s6_metrics,
            "provenance": str(sensor_badges.get("ops") or latency_breakdown.source).upper(),
            "ideal_ms": latency_breakdown.ideal_total_ms,
            "real_ms": latency_breakdown.total_ms,
            "waste_ms": s6_delta,
            "lever": f"[{bottleneck_code}] {next_win_hint} ({bottleneck_summary})",
        },
    ]


def classify_bottleneck(
    *,
    bus_limits: BusLimits,
    latency_breakdown: LatencyBreakdown,
    kv_cache_pct: float,
    requests_running: int,
    tok_s_decode: float,
    roof_tok_s: float,
    roof_pct: float,
) -> tuple[str, str, str]:
    """Return (bottleneck_code, bottleneck_summary, next_win_hint) in strict priority order."""
    if bus_limits.swap_used_kb > 0:
        return (
            "SWAP_THRASH_ALARM",
            f"VmSwap is {bus_limits.swap_used_kb} kB (> 0 kB safety ceiling); paging stall active",
            "[Fixes Stage 2] Lower context (-c), quantize KV (-ctk q8_0), or offload fewer layers for VmSwap == 0 kB.",
        )

    if bus_limits.thermal_throttled:
        return (
            "THERMAL_THROTTLE",
            f"GPU thermal/HW throttling at {bus_limits.temp_c:.0f}C ({bus_limits.throttle_reasons})",
            "[Fixes Stage 1] Improve cooling airflow, set performance fan mode, or reduce sustained power/batch load.",
        )

    if bus_limits.vram_total_mib > 0.0:
        vram_free = bus_limits.vram_total_mib - bus_limits.vram_used_mib
        vram_pct = 100.0 * bus_limits.vram_used_mib / bus_limits.vram_total_mib
        if vram_pct >= 94.0 or vram_free < 160.0:
            return (
                "VRAM_PRESSURE",
                f"VRAM pressure critical: {bus_limits.vram_used_mib:.0f}/{bus_limits.vram_total_mib:.0f} MiB "
                f"({vram_pct:.1f}%, {max(0.0, vram_free):.0f} MiB free)",
                "[Fixes Stage 2] Keep >= 160 MiB VRAM headroom for CUDA Graph capture by lowering GPU MoE cache or -ngl.",
            )

    if kv_cache_pct >= 85.0:
        return (
            "KV_CACHE_PRESSURE",
            f"KV cache saturation at {kv_cache_pct:.1f}% (slot eviction / context stall risk)",
            "[Fixes Stage 2] Quantize KV cache (-ctk q8_0 -ctv q8_0), enable unified KV, or raise context budget.",
        )

    if requests_running == 0 and tok_s_decode < 0.2:
        return (
            "IDLE",
            "Engine idle (0 active decode requests)",
            "[Fixes Stage 6] Send a chat prompt or run `rooflab bench-api` to measure live physical roof attainment.",
        )

    if (
        bus_limits.ram_bw_pct >= 75.0
        and bus_limits.ram_bw_pct >= bus_limits.vram_bw_pct
        and bus_limits.ram_bw_pct >= bus_limits.pcie_bw_pct
    ):
        return (
            "DDR4_MOE_LIMIT",
            f"Host DDR4 bandwidth near limit ({bus_limits.ram_bw_pct:.1f}% util, "
            f"{tok_s_decode:.1f}/{roof_tok_s:.1f} t/s)",
            "[Fixes Stage 2/3] Expand VRAM MoE admission cache (ORION_W4=1) or quantize CPU-routed experts to Q4_0.",
        )

    if bus_limits.vram_bw_pct >= 75.0 and bus_limits.vram_bw_pct >= bus_limits.ram_bw_pct:
        return (
            "VRAM_BW_LIMIT",
            f"GPU VRAM memory bandwidth bound ({bus_limits.vram_bw_pct:.1f}% util, "
            f"{roof_pct:.1f}% of roof)",
            "[Fixes Stage 3/5] Enable speculative decoding (MTP / n-gram suffix) or tighter weight/KV quantization.",
        )

    if bus_limits.pcie_bw_pct >= 65.0:
        return (
            "PCIE_LIMIT",
            f"PCIe H2D/D2H interconnect saturated ({bus_limits.pcie_bw_pct:.1f}% util)",
            "[Fixes Stage 2/4] Pin frequent MoE experts in VRAM and raise W4 admission margin to stop PCIe thrash.",
        )

    launch_pct = 0.0
    for comp in latency_breakdown.components:
        if int(_finite(comp.get("stage_num"), 0.0)) == 4 or "Kernel" in str(comp.get("label") or ""):
            launch_pct = _finite(comp.get("pct"), 0.0)
            break
    if launch_pct >= 25.0 or (
        tok_s_decode > 0.0
        and roof_tok_s > 0.0
        and roof_pct < 55.0
        and bus_limits.vram_bw_pct < 50.0
        and bus_limits.ram_bw_pct < 50.0
    ):
        return (
            "LAUNCH_OVERHEAD",
            f"Host-gap / kernel launch overhead limiting throughput (Stage 4={launch_pct:.1f}%)",
            "[Fixes Stage 4] Enable CUDA Graph replay (ORION_W3_GRAPH=1) and fused attention/MoE kernels.",
        )

    return (
        "BALANCED",
        f"Balanced execution at {roof_pct:.1f}% of {roof_tok_s:.1f} t/s physical roof",
        "[Fixes Stage 5] Hardware headroom healthy; run `rooflab autopilot` to probe higher speculative k.",
    )


# ---------------------------------------------------------------------------
# 6. Demo Simulator & Live Telemetry Collector
# ---------------------------------------------------------------------------


class DemoTelemetrySimulator:
    """Deterministic time-varying simulator modeled on ThinkPad P52 gemma4-26b-mtp."""

    def __init__(
        self,
        *,
        endpoint_url: str = DEFAULT_ENDPOINT_URL,
        interval_s: float = DEFAULT_INTERVAL_S,
        base_timestamp: float | None = None,
    ) -> None:
        self.endpoint_url = validate_endpoint_url(endpoint_url)
        self.interval_s = _clamp(_finite(interval_s, DEFAULT_INTERVAL_S), 0.1, 60.0)
        self._base_ts = _finite(base_timestamp, 1732888800.0) if base_timestamp is not None else time.time()
        self._step = 0
        self._history: list[float] = []
        self._itl_history: list[float] = []

    def next_frame(self) -> LiveFrame:
        step = self._step
        self._step += 1
        elapsed_s = round(step * self.interval_s, 2)
        t = elapsed_s

        roof_tok_s = 33.4
        decode_tps = round(
            28.8 + 1.35 * math.sin(t * 0.45) + 0.55 * math.sin(t * 1.05),
            2,
        )
        prompt_tps = round(148.0 + 7.5 * math.sin(t * 0.3), 1)
        roof_pct = round(100.0 * decode_tps / roof_tok_s, 1)

        self._history.append(decode_tps)
        if len(self._history) > MAX_HISTORY_POINTS:
            self._history = self._history[-MAX_HISTORY_POINTS:]

        step_ms = round(1000.0 / decode_tps, 2)
        self._itl_history.append(step_ms)
        if len(self._itl_history) > MAX_HISTORY_POINTS:
            self._itl_history = self._itl_history[-MAX_HISTORY_POINTS:]

        ram_bw_pct = round(_clamp(89.0 + 3.2 * math.sin(t * 0.35), 40.0, 99.0), 1)
        vram_bw_pct = round(_clamp(62.0 + 3.8 * math.sin(t * 0.40), 30.0, 95.0), 1)
        pcie_bw_pct = round(_clamp(18.0 + 4.2 * math.sin(t * 0.60), 4.0, 45.0), 1)
        kv_cache_pct = round(_clamp(34.0 + 4.5 * math.sin(t * 0.25), 10.0, 80.0), 1)

        measured_ddr4_gbps = round(DEFAULT_HOST_DDR4_ROOF_GBPS * (ram_bw_pct / 100.0), 2)
        measured_pcie_gbps = round(DEFAULT_PCIE_GEN3_X16_GBPS * (pcie_bw_pct / 100.0), 2)
        cpu_pkg_w = round(26.4 + 1.8 * math.sin(t * 0.3), 2)
        dram_w = round(2.8 + 0.3 * math.sin(t * 0.35), 2)
        total_w = cpu_pkg_w + dram_w

        bus = BusLimits(
            vram_bw_pct=vram_bw_pct,
            ram_bw_pct=ram_bw_pct,
            pcie_bw_pct=pcie_bw_pct,
            vram_used_mib=round(3680.0 + 24.0 * math.sin(t * 0.2), 1),
            vram_total_mib=4031.0,
            ram_used_mib=round(18420.0 + 48.0 * math.sin(t * 0.15), 1),
            ram_total_mib=31836.0,
            swap_used_kb=0,
            gpu_util_pct=round(_clamp(74.0 + 4.0 * math.sin(t * 0.4), 30.0, 99.0), 1),
            cpu_util_pct=round(_clamp(82.0 + 3.5 * math.sin(t * 0.35), 20.0, 99.0), 1),
            temp_c=round(71.0 + 2.0 * math.sin(t * 0.18), 1),
            power_w=None,
            power_limit_w=None,
            thermal_throttled=False,
            throttle_reasons="None",
            measured_ddr4_gbps=measured_ddr4_gbps,
            measured_pcie_gbps=measured_pcie_gbps,
            cpu_pkg_w=cpu_pkg_w,
            dram_w=dram_w,
            cpu_sched_wait_pct=round(_clamp(1.4 + 0.5 * math.sin(t * 0.5), 0.1, 8.0), 2),
        )

        total_ms = round(1000.0 / decode_tps, 3)
        vram_real_gbps = DEFAULT_GPU_VRAM_ROOF_GBPS * (vram_bw_pct / 100.0)
        moe_ms = round(total_ms * 0.58, 3)
        moe_mb = round(moe_ms * measured_ddr4_gbps, 1)
        moe_idl = round(moe_mb / DEFAULT_HOST_DDR4_ROOF_GBPS, 3)
        attn_ms = round(total_ms * 0.21, 3)
        attn_mb = round(attn_ms * vram_real_gbps, 1)
        attn_idl = round(attn_mb / DEFAULT_GPU_VRAM_ROOF_GBPS, 3)
        kern_ms = round(total_ms * 0.09, 3)
        kern_mb = round(kern_ms * measured_pcie_gbps, 1)
        kern_idl = round(kern_mb / DEFAULT_PCIE_GEN3_X16_GBPS, 3)
        spec_ms = round(total_ms * 0.07, 3)
        spec_idl = round(spec_ms * 0.75, 3)
        res_ms = round(max(0.0, total_ms - (moe_ms + attn_ms + kern_ms + spec_ms)), 3)

        rows = (
            ("Stage 3a: MoE CPU", moe_ms, 58.0, "Stage 3", 3, moe_mb, DEFAULT_HOST_DDR4_ROOF_GBPS, moe_idl, ram_bw_pct, round(max(0.0, moe_ms - moe_idl), 3), "MODELED"),
            ("Stage 3b: Attn+KV", attn_ms, 21.0, "Stage 3", 3, attn_mb, DEFAULT_GPU_VRAM_ROOF_GBPS, attn_idl, vram_bw_pct, round(max(0.0, attn_ms - attn_idl), 3), "MODELED"),
            ("Stage 4: Kernel/Idle", kern_ms, 9.0, "Stage 4", 4, kern_mb, DEFAULT_PCIE_GEN3_X16_GBPS, kern_idl, pcie_bw_pct, round(max(0.0, kern_ms - kern_idl), 3), "MODELED"),
            ("Stage 5: Spec/Batch", spec_ms, 7.0, "Stage 5", 5, None, None, spec_idl, 75.0, round(max(0.0, spec_ms - spec_idl), 3), "MODELED"),
            ("Stage 6: Residual", res_ms, 5.0, "Stage 6", 6, None, None, 0.0, 0.0, res_ms, "MODELED"),
        )
        components = [
            LatencyComponent(
                label=label,
                ms=ms_v,
                pct=pct_v,
                layer=layer,
                stage_num=snum,
                mb_per_tok=mb_t,
                bus_roof_gbps=roof_gbs,
                ideal_ms=idl_v,
                eta_pct=eta_v,
                tax_ms=tax_v,
                provenance=prov,
            ).to_dict()
            for label, ms_v, pct_v, layer, snum, mb_t, roof_gbs, idl_v, eta_v, tax_v, prov in rows
        ]
        ideal_tot = round(moe_idl + attn_idl + kern_idl + spec_idl, 3)
        breakdown = LatencyBreakdown(
            total_ms=total_ms,
            source="modeled",
            components=components,
            explained_pct=95.0,
            ideal_total_ms=ideal_tot,
            kernel_tax_ms=round(max(0.0, total_ms - ideal_tot), 3),
            total_mb_per_tok=round(moe_mb + attn_mb + kern_mb, 1),
        )

        b_code, b_summary, next_hint = classify_bottleneck(
            bus_limits=bus,
            latency_breakdown=breakdown,
            kv_cache_pct=kv_cache_pct,
            requests_running=1,
            tok_s_decode=decode_tps,
            roof_tok_s=roof_tok_s,
            roof_pct=roof_pct,
        )
        if b_code == "DDR4_MOE_LIMIT":
            next_hint = (
                "[Fixes Stage 2/3] Tune W4 MoE cache or quantize CPU-routed experts (Q4_0) "
                "to bridge 28.8 -> 33.4 t/s physical roof."
            )

        itl_p50 = _percentile(self._itl_history, 50.0) or step_ms
        itl_p95 = round(max(itl_p50 * 1.07, _percentile(self._itl_history, 95.0) or step_ms), 2)
        itl_p99 = round(max(itl_p95 * 1.04, _percentile(self._itl_history, 99.0) or step_ms), 2)
        gpu_idle_ms = round(total_ms * 0.04, 2)
        moe_hit = round(_clamp(84.5 + 2.5 * math.cos(t * 0.3), 50.0, 99.0), 1)
        moe_e = round(4.6 + 0.3 * math.sin(t * 0.4), 2)
        j_tok = round(total_w / decode_tps, 3)
        ts_w = round(decode_tps / total_w, 3)
        spec_x = 1.35
        badges = {
            "ddr4": "IMC",
            "power": "RAPL",
            "pcie": "NVML",
            "ops": "MODELED",
        }
        stages = build_stages_summary(
            bus_limits=bus,
            latency_breakdown=breakdown,
            kv_cache_pct=kv_cache_pct,
            requests_running=1,
            tok_s_decode=decode_tps,
            tok_s_prompt=prompt_tps,
            roof_tok_s=roof_tok_s,
            roof_pct=roof_pct,
            bottleneck_code=b_code,
            bottleneck_summary=b_summary,
            next_win_hint=next_hint,
            sensor_badges=badges,
            moe_cache_hit_pct=moe_hit,
            moe_unique_experts_per_step=moe_e,
            gpu_idle_ms=gpu_idle_ms,
            itl_p50_ms=itl_p50,
            itl_p95_ms=itl_p95,
            itl_p99_ms=itl_p99,
            joules_per_tok=j_tok,
            tok_s_per_watt=ts_w,
            spec_speedup_x=spec_x,
        )

        return LiveFrame(
            timestamp=round(self._base_ts + elapsed_s, 3),
            elapsed_s=elapsed_s,
            source_mode="demo",
            endpoint_url=self.endpoint_url,
            engine_detected="llamacpp",
            active_model="gemma4-26b-a4b-q4km-mtp",
            requests_running=1,
            kv_cache_pct=kv_cache_pct,
            tok_s_decode=decode_tps,
            tok_s_prompt=prompt_tps,
            roof_tok_s=roof_tok_s,
            roof_pct=roof_pct,
            bus_limits=bus,
            latency_breakdown=breakdown,
            bottleneck_code=b_code,
            bottleneck_summary=b_summary,
            next_win_hint=next_hint,
            history_tok_s=list(self._history),
            itl_p50_ms=itl_p50,
            itl_p95_ms=itl_p95,
            itl_p99_ms=itl_p99,
            joules_per_tok=j_tok,
            tok_s_per_watt=ts_w,
            gpu_idle_ms=gpu_idle_ms,
            moe_cache_hit_pct=moe_hit,
            moe_unique_experts_per_step=moe_e,
            spec_speedup_x=spec_x,
            sensor_badges=badges,
            stages=stages,
        )


class LiveTelemetryCollector:
    """Delta-aware collector combining Linux PMU, NVML, /proc, and engine /metrics."""

    def __init__(
        self,
        *,
        endpoint_url: str = DEFAULT_ENDPOINT_URL,
        target_pid: int | None = None,
        roof_tok_s: float | None = None,
        ddr4_roof_gbps: float = DEFAULT_HOST_DDR4_ROOF_GBPS,
        timeout_s: float = MAX_SAMPLER_TIMEOUT_S,
        gpu_index: int = 0,
        proc_root: str | Path = "/proc",
        http_get: Callable[[str, float], str | None] | None = None,
        gpu_sampler: Callable[[], dict[str, Any]] | None = None,
        host_sampler: Callable[[int | None], dict[str, Any]] | None = None,
        pmu_sampler: LinuxPmuSampler | None = None,
        nvml_sampler: NvmlSampler | None = None,
        enable_pmu: bool = True,
    ) -> None:
        self.endpoint_url = validate_endpoint_url(endpoint_url)
        self.target_pid = target_pid
        self.roof_override = _finite(roof_tok_s, 0.0) if roof_tok_s is not None else None
        self.ddr4_roof_gbps = max(1.0, _finite(ddr4_roof_gbps, DEFAULT_HOST_DDR4_ROOF_GBPS))
        self.timeout_s = _clamp(_finite(timeout_s, MAX_SAMPLER_TIMEOUT_S), 0.1, MAX_SAMPLER_TIMEOUT_S)
        self.gpu_index = int(gpu_index)
        self.proc_root = Path(proc_root)
        self._http_get = http_get or (lambda u, t: _http_get_text(u, timeout=t))
        self._gpu_sampler = gpu_sampler
        self._host_sampler = host_sampler
        self._cpu_state: dict[str, tuple[int, int]] = {}
        self._sched_state: dict[str, tuple[int, int]] = {}
        self._prev_counters: dict[str, float] | None = None
        self._prev_mono: float | None = None
        self._start_mono = time.monotonic()
        self._history: list[float] = []
        self._itl_history: list[float] = []

        self._pmu = pmu_sampler
        self._owns_pmu = False
        if self._pmu is None and enable_pmu and gpu_sampler is None and host_sampler is None:
            cand = LinuxPmuSampler()
            if cand.open():
                self._pmu = cand
                self._owns_pmu = True

        self._nvml = nvml_sampler
        self._owns_nvml = False
        if self._nvml is None and gpu_sampler is None:
            nv = NvmlSampler(device_index=self.gpu_index)
            if nv.open():
                self._nvml = nv
                self._owns_nvml = True

        self._amd_gpu: AmdGpuMetricsSampler | None = None
        if self._nvml is None and gpu_sampler is None:
            cand_amd = AmdGpuMetricsSampler()
            if cand_amd.available:
                self._amd_gpu = cand_amd

    def close(self) -> None:
        if self._owns_pmu and self._pmu is not None:
            self._pmu.close()
            self._pmu = None
        if self._owns_nvml and self._nvml is not None:
            self._nvml.close()
            self._nvml = None

    def __enter__(self) -> LiveTelemetryCollector:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        _ = (exc_type, exc, tb)
        self.close()

    def _infer_roof_tok_s(
        self,
        *,
        gpu_name: str,
        tok_s_decode: float,
        vram_bw_pct: float,
        ram_bw_pct: float,
    ) -> float:
        if self.roof_override is not None and self.roof_override > 0.0:
            return round(self.roof_override, 2)
        if "p1000" in gpu_name.lower():
            return 33.4
        if tok_s_decode > 0.0:
            dominant_bw = max(vram_bw_pct, ram_bw_pct)
            if dominant_bw >= 15.0:
                return round(max(tok_s_decode, tok_s_decode / (dominant_bw / 100.0)), 2)
            return round(tok_s_decode * 1.25, 2)
        return 0.0

    def next_frame(self) -> LiveFrame:
        now_wall = time.time()
        now_mono = time.monotonic()
        elapsed_s = round(max(0.0, now_mono - self._start_mono), 2)
        dt_s = (now_mono - self._prev_mono) if self._prev_mono is not None else None

        # 1. Hardware probes (NVML / nvidia-smi / AMD gpu_metrics_v3_0, Linux PMU IMC+RAPL, /proc host)
        if self._gpu_sampler is not None:
            gpu = self._gpu_sampler()
        elif self._nvml is not None:
            gpu = self._nvml.sample(fallback_smi=True, timeout=self.timeout_s)
        else:
            gpu = sample_nvidia_gpu(self.gpu_index, timeout=self.timeout_s)
            if not gpu.get("available") and self._amd_gpu is not None:
                gpu = self._amd_gpu.sample()

        pmu = self._pmu.sample() if self._pmu is not None else {}

        host = (
            self._host_sampler(self.target_pid)
            if self._host_sampler is not None
            else sample_host_linux(
                self.target_pid,
                proc_root=self.proc_root,
                cpu_state=self._cpu_state,
                sched_state=self._sched_state,
            )
        )

        # 2. Engine probes (/metrics, /slots, /api/ps)
        metrics_raw = self._http_get(_build_probe_url(self.endpoint_url, "/metrics"), self.timeout_s)
        prom: dict[str, Any] = (
            parse_prometheus_metrics(metrics_raw, prev_counters=self._prev_counters, dt_s=dt_s)
            if metrics_raw
            else {
                "engine_detected": "unknown",
                "active_model": "",
                "tok_s_decode": 0.0,
                "tok_s_prompt": 0.0,
                "kv_cache_pct": 0.0,
                "requests_running": 0,
                "orion_layer_op_ms": {},
                "counters": {},
                "moe_cache_hit_pct": None,
                "moe_unique_experts_per_step": None,
                "itl_p50_ms": None,
                "itl_p95_ms": None,
                "itl_p99_ms": None,
            }
        )
        if prom.get("counters"):
            self._prev_counters = dict(prom["counters"])
        self._prev_mono = now_mono

        engine = str(prom.get("engine_detected") or "unknown")
        active_model = str(prom.get("active_model") or "")
        reqs = int(prom.get("requests_running") or 0)

        if engine in ("llamacpp", "unknown"):
            slots = sample_llamacpp_slots(
                self.endpoint_url,
                timeout=self.timeout_s,
                http_get=self._http_get,
            )
            if slots.get("available"):
                engine = "llamacpp"
                if reqs == 0:
                    reqs = int(slots.get("slots_processing") or 0)
                if not active_model and slots.get("model"):
                    active_model = str(slots["model"])

        ollama_vram_mib = 0.0
        if engine == "unknown" or not active_model:
            ops = sample_ollama_ps(
                self.endpoint_url,
                timeout=self.timeout_s,
                http_get=self._http_get,
            )
            if ops.get("available"):
                if engine == "unknown":
                    engine = "ollama"
                if not active_model and ops.get("active_model"):
                    active_model = str(ops["active_model"])
                ollama_vram_mib = _finite(ops.get("size_vram_mib"), 0.0)

        tok_s_decode = _finite(prom.get("tok_s_decode"), 0.0)
        tok_s_prompt = _finite(prom.get("tok_s_prompt"), 0.0)
        kv_cache_pct = _finite(prom.get("kv_cache_pct"), 0.0)
        op_ms = dict(prom.get("orion_layer_op_ms") or {})

        self._history.append(round(tok_s_decode, 2))
        if len(self._history) > MAX_HISTORY_POINTS:
            self._history = self._history[-MAX_HISTORY_POINTS:]

        if tok_s_decode > 0.05:
            self._itl_history.append(round(1000.0 / tok_s_decode, 2))
            if len(self._itl_history) > MAX_HISTORY_POINTS:
                self._itl_history = self._itl_history[-MAX_HISTORY_POINTS:]

        itl_p50 = _opt_finite(prom.get("itl_p50_ms")) or _percentile(self._itl_history, 50.0)
        itl_p95 = _opt_finite(prom.get("itl_p95_ms")) or _percentile(self._itl_history, 95.0)
        itl_p99 = _opt_finite(prom.get("itl_p99_ms")) or _percentile(self._itl_history, 99.0)

        # 3. Bus utilization & sensor badge synthesis
        vram_bw_pct = _clamp(_finite(gpu.get("vram_bw_pct"), 0.0), 0.0, 100.0)
        gpu_util_pct = _clamp(_finite(gpu.get("gpu_util_pct"), 0.0), 0.0, 100.0)
        cpu_util_pct = _clamp(_finite(host.get("cpu_util_pct"), 0.0), 0.0, 100.0)

        measured_pcie_gbps = _opt_finite(gpu.get("measured_pcie_gbps"))
        pcie_tx = gpu.get("pcie_tx_kbps")
        pcie_rx = gpu.get("pcie_rx_kbps")
        if measured_pcie_gbps is None and (pcie_tx is not None or pcie_rx is not None):
            tot_kbps = max(0.0, _finite(pcie_tx, 0.0)) + max(0.0, _finite(pcie_rx, 0.0))
            measured_pcie_gbps = round(tot_kbps * 1024.0 / 1e9, 4)

        pcie_badge = "EST"
        pcie_bw_pct = 0.0
        if measured_pcie_gbps is not None:
            pcie_bw_pct = round(_clamp(100.0 * measured_pcie_gbps / DEFAULT_PCIE_GEN3_X16_GBPS, 0.0, 100.0), 1)
            pcie_badge = "NVML"
        elif (
            prom.get("pcie_h2d_bytes_per_tok") is not None
            or prom.get("pcie_d2h_bytes_per_tok") is not None
        ) and tok_s_decode > 0.0:
            bytes_tok = max(0.0, _finite(prom.get("pcie_h2d_bytes_per_tok"), 0.0)) + max(
                0.0, _finite(prom.get("pcie_d2h_bytes_per_tok"), 0.0)
            )
            measured_pcie_gbps = round(bytes_tok * tok_s_decode / 1e9, 4)
            pcie_bw_pct = round(_clamp(100.0 * measured_pcie_gbps / DEFAULT_PCIE_GEN3_X16_GBPS, 0.0, 100.0), 1)
            pcie_badge = "OP-HOOK"
        elif op_ms.get("pcie_copy", 0.0) > 0.0 and tok_s_decode > 0.0:
            step_ms = 1000.0 / tok_s_decode
            pcie_bw_pct = round(_clamp(100.0 * op_ms["pcie_copy"] / max(step_ms, 0.1), 0.0, 100.0), 1)
            pcie_badge = "OP-HOOK"

        measured_ddr4_gbps = _opt_finite(pmu.get("measured_ddr4_gbps"))
        ddr4_badge = "EST"
        ram_bw_pct = 0.0
        if measured_ddr4_gbps is not None:
            ram_bw_pct = round(_clamp(100.0 * measured_ddr4_gbps / self.ddr4_roof_gbps, 0.0, 100.0), 1)
            ddr4_badge = "IMC"
        elif op_ms.get("moe_cpu", 0.0) > 0.0 and tok_s_decode > 0.0:
            step_ms = 1000.0 / tok_s_decode
            share = _clamp(op_ms["moe_cpu"] / max(step_ms, 0.1), 0.0, 1.0)
            ram_bw_pct = round(_clamp(share * max(cpu_util_pct, 60.0), 0.0, 100.0), 1)
        elif tok_s_decode > 0.0 and cpu_util_pct > 10.0:
            ram_bw_pct = round(_clamp(cpu_util_pct * 0.9, 0.0, 100.0), 1)

        cpu_pkg_w = _opt_finite(pmu.get("cpu_pkg_w"))
        dram_w = _opt_finite(pmu.get("dram_w"))
        gpu_power_w = _opt_finite(gpu.get("power_w"))
        if gpu_power_w is not None and gpu_power_w <= 0.0:
            gpu_power_w = None
        gpu_power_lim = _opt_finite(gpu.get("power_limit_w"))
        if gpu_power_lim is not None and gpu_power_lim <= 0.0:
            gpu_power_lim = None

        power_parts = [p for p in (cpu_pkg_w, dram_w, gpu_power_w) if p is not None and p > 0.0]
        total_w = sum(power_parts) if power_parts else None
        joules_per_tok = (
            round(total_w / tok_s_decode, 3)
            if (total_w is not None and total_w > 0.0 and tok_s_decode > 0.05)
            else None
        )
        tok_s_per_watt = (
            round(tok_s_decode / total_w, 3)
            if (total_w is not None and total_w > 0.0 and tok_s_decode > 0.05)
            else None
        )

        if cpu_pkg_w is not None or dram_w is not None:
            power_badge = "RAPL"
        elif gpu_power_w is not None:
            power_badge = "NVML"
        else:
            power_badge = "N/A"

        vm_swap_kb = host.get("vm_swap_kb")
        swap_used_kb = max(0, int(vm_swap_kb)) if vm_swap_kb is not None else 0

        vram_used_mib = max(0.0, _finite(gpu.get("vram_used_mib"), 0.0))
        if vram_used_mib <= 0.0 and ollama_vram_mib > 0.0:
            vram_used_mib = ollama_vram_mib

        bus = BusLimits(
            vram_bw_pct=round(vram_bw_pct, 1),
            ram_bw_pct=round(ram_bw_pct, 1),
            pcie_bw_pct=round(pcie_bw_pct, 1),
            vram_used_mib=round(vram_used_mib, 1),
            vram_total_mib=round(max(0.0, _finite(gpu.get("vram_total_mib"), 0.0)), 1),
            ram_used_mib=round(max(0.0, _finite(host.get("ram_used_mib"), 0.0)), 1),
            ram_total_mib=round(max(0.0, _finite(host.get("ram_total_mib"), 0.0)), 1),
            swap_used_kb=swap_used_kb,
            gpu_util_pct=round(gpu_util_pct, 1),
            cpu_util_pct=round(cpu_util_pct, 1),
            temp_c=round(max(0.0, _finite(gpu.get("temp_c"), 0.0)), 1),
            power_w=gpu_power_w,
            power_limit_w=gpu_power_lim,
            thermal_throttled=bool(gpu.get("thermal_throttled", False)),
            throttle_reasons=_ascii_no_dashes(gpu.get("throttle_reasons") or "None"),
            measured_ddr4_gbps=measured_ddr4_gbps,
            measured_pcie_gbps=measured_pcie_gbps,
            cpu_pkg_w=cpu_pkg_w,
            dram_w=dram_w,
            cpu_sched_wait_pct=_opt_finite(host.get("cpu_sched_wait_pct")),
        )

        roof_tok_s = self._infer_roof_tok_s(
            gpu_name=str(gpu.get("name") or ""),
            tok_s_decode=tok_s_decode,
            vram_bw_pct=bus.vram_bw_pct,
            ram_bw_pct=bus.ram_bw_pct,
        )
        roof_pct = round(100.0 * tok_s_decode / roof_tok_s, 1) if roof_tok_s > 0.0 else 0.0

        pcie_bytes_tok: float | None = None
        if prom.get("pcie_h2d_bytes_per_tok") is not None or prom.get("pcie_d2h_bytes_per_tok") is not None:
            pcie_bytes_tok = max(0.0, _finite(prom.get("pcie_h2d_bytes_per_tok"), 0.0)) + max(
                0.0, _finite(prom.get("pcie_d2h_bytes_per_tok"), 0.0)
            )

        breakdown = build_latency_breakdown(
            tok_s_decode=tok_s_decode,
            orion_layer_op_ms=op_ms,
            ram_bw_pct=bus.ram_bw_pct,
            vram_bw_pct=bus.vram_bw_pct,
            pcie_bw_pct=bus.pcie_bw_pct,
            measured_ddr4_gbps=measured_ddr4_gbps,
            measured_pcie_gbps=measured_pcie_gbps,
            pcie_bytes_per_tok=pcie_bytes_tok,
            ddr4_roof_gbps=self.ddr4_roof_gbps,
        )
        ops_badge = "CUDA-EV" if "gpu_idle" in op_ms else ("OP-HOOK" if breakdown.source == "measured_ops" else "EST")
        badges = {
            "ddr4": ddr4_badge,
            "power": power_badge,
            "pcie": pcie_badge,
            "ops": ops_badge,
        }

        b_code, b_summary, next_hint = classify_bottleneck(
            bus_limits=bus,
            latency_breakdown=breakdown,
            kv_cache_pct=kv_cache_pct,
            requests_running=reqs,
            tok_s_decode=tok_s_decode,
            roof_tok_s=roof_tok_s,
            roof_pct=roof_pct,
        )

        gpu_idle_ms = _opt_finite(op_ms.get("gpu_idle"))
        moe_hit = _opt_finite(prom.get("moe_cache_hit_pct"))
        moe_e = _opt_finite(prom.get("moe_unique_experts_per_step"))
        spec_x = round(1.0 + max(0.0, (op_ms.get("draft_verify", 0.0) > 0.0) * 0.25), 2)
        stages = build_stages_summary(
            bus_limits=bus,
            latency_breakdown=breakdown,
            kv_cache_pct=kv_cache_pct,
            requests_running=reqs,
            tok_s_decode=tok_s_decode,
            tok_s_prompt=tok_s_prompt,
            roof_tok_s=roof_tok_s,
            roof_pct=roof_pct,
            bottleneck_code=b_code,
            bottleneck_summary=b_summary,
            next_win_hint=next_hint,
            sensor_badges=badges,
            moe_cache_hit_pct=moe_hit,
            moe_unique_experts_per_step=moe_e,
            gpu_idle_ms=gpu_idle_ms,
            itl_p50_ms=itl_p50,
            itl_p95_ms=itl_p95,
            itl_p99_ms=itl_p99,
            joules_per_tok=joules_per_tok,
            tok_s_per_watt=tok_s_per_watt,
            spec_speedup_x=spec_x,
            ddr4_roof_gbps=self.ddr4_roof_gbps,
        )

        return LiveFrame(
            timestamp=round(now_wall, 3),
            elapsed_s=elapsed_s,
            source_mode="live",
            endpoint_url=self.endpoint_url,
            engine_detected=engine,
            active_model=active_model or "unknown",
            requests_running=reqs,
            kv_cache_pct=round(kv_cache_pct, 1),
            tok_s_decode=round(tok_s_decode, 2),
            tok_s_prompt=round(tok_s_prompt, 1),
            roof_tok_s=roof_tok_s,
            roof_pct=roof_pct,
            bus_limits=bus,
            latency_breakdown=breakdown,
            bottleneck_code=b_code,
            bottleneck_summary=b_summary,
            next_win_hint=next_hint,
            history_tok_s=list(self._history),
            itl_p50_ms=itl_p50,
            itl_p95_ms=itl_p95,
            itl_p99_ms=itl_p99,
            joules_per_tok=joules_per_tok,
            tok_s_per_watt=tok_s_per_watt,
            gpu_idle_ms=gpu_idle_ms,
            moe_cache_hit_pct=moe_hit,
            moe_unique_experts_per_step=moe_e,
            spec_speedup_x=spec_x,
            sensor_badges=badges,
            stages=stages,
        )


# ---------------------------------------------------------------------------
# 7. Renderer 1: Zero-Dependency ANSI Terminal TUI
# ---------------------------------------------------------------------------


def _visible_len(text: str) -> int:
    return len(_ANSI_RE.sub("", text))


def _truncate_plain(text: str, max_len: int) -> str:
    clean = _ascii_no_dashes(text)
    if max_len <= 0:
        return ""
    if len(clean) <= max_len:
        return clean
    if max_len <= 3:
        return clean[:max_len]
    return clean[: max_len - 3] + "..."


def _wrap_plain(text: str, width: int) -> list[str]:
    clean = " ".join(_ascii_no_dashes(text).split())
    if not clean or width <= 4:
        return [clean[:max(0, width)]]
    out: list[str] = []
    cur = ""
    for word in clean.split(" "):
        cand = word if not cur else f"{cur} {word}"
        if len(cand) <= width:
            cur = cand
        else:
            if cur:
                out.append(cur)
            while len(word) > width:
                out.append(word[:width])
                word = word[width:]
            cur = word
    if cur:
        out.append(cur)
    return out or [""]


def _stream_supports_unicode(stream: Any) -> bool:
    """Return True when stream.encoding can encode all box/bar/sparkline glyphs."""
    enc = getattr(stream, "encoding", None) or "utf-8"
    try:
        _UNICODE_SAMPLE_GLYPHS.encode(enc)
        return True
    except (UnicodeEncodeError, LookupError):
        return False


def _write_stream_text(stream: Any, text: str) -> None:
    """Write text cleanly, escaping unencodable characters if stream rejects one."""
    try:
        stream.write(text)
    except UnicodeEncodeError:
        enc = getattr(stream, "encoding", None) or "ascii"
        safe = text.encode(enc, errors="replace").decode(enc, errors="replace")
        try:
            stream.write(safe)
        except UnicodeEncodeError:
            stream.write(text.encode("ascii", errors="replace").decode("ascii"))
    stream.flush()


def _render_bar(pct: float, width: int = 10, *, ascii_only: bool = False) -> str:
    filled = int(round(_clamp(pct, 0.0, 100.0) * width / 100.0))
    filled = max(0, min(width, filled))
    fill_ch, empty_ch = ("#", ".") if ascii_only else ("█", "░")
    return fill_ch * filled + empty_ch * (width - filled)


def _render_sparkline(
    values: Sequence[float],
    *,
    max_points: int = 24,
    roof: float = 0.0,
    ascii_only: bool = False,
) -> str:
    if not values:
        return "-" * min(12, max_points)
    palette = ASCII_SPARKLINE_CHARS if ascii_only else SPARKLINE_CHARS
    pts = [_finite(v, 0.0) for v in values[-max_points:]]
    hi = max([roof, *pts, 1.0])
    lo = 0.0
    span = max(hi - lo, 1e-6)
    chars: list[str] = []
    for val in pts:
        idx = int(round((_clamp(val, lo, hi) - lo) / span * (len(palette) - 1)))
        chars.append(palette[max(0, min(len(palette) - 1, idx))])
    return "".join(chars)


def _ansi(text: str, code: str, *, color: bool) -> str:
    if not color or not code:
        return text
    return f"\x1b[{code}m{text}\x1b[0m"


def _frame_to_mapping(frame: LiveFrame | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(frame, LiveFrame):
        return frame.to_dict()
    return dict(frame)


def render_tui_frame(
    frame: LiveFrame | Mapping[str, Any],
    width: int = 72,
    *,
    color: bool = True,
    ascii_only: bool = False,
) -> str:
    """Render a clean <=72-column Unicode or pure-ASCII box TUI frame (zero em/en-dashes)."""
    box_w = max(60, min(74, int(width)))
    inner = box_w - 4
    data = _frame_to_mapping(frame)
    bus = dict(data.get("bus_limits") or {})
    lat = dict(data.get("latency_breakdown") or {})
    badges = dict(data.get("sensor_badges") or {})
    hist = list(data.get("history_tok_s") or [])
    v_bar = "|" if ascii_only else "│"

    def _box_line(plain_text: str, ansi_code: str = "") -> str:
        clean_src = (
            _ascii_no_dashes(plain_text).encode("ascii", errors="replace").decode("ascii")
            if ascii_only
            else plain_text
        )
        clipped = _truncate_plain(clean_src, inner)
        pad = " " * max(0, inner - len(clipped))
        styled = _ansi(clipped, ansi_code, color=color) + pad
        return f"{v_bar} {styled} {v_bar}"

    def _wrapped_box_lines(prefix: str, body_text: str, ansi_code: str = "") -> list[str]:
        clean_body = (
            _ascii_no_dashes(body_text).encode("ascii", errors="replace").decode("ascii")
            if ascii_only
            else body_text
        )
        indent = " " * len(prefix)
        avail = max(16, inner - len(prefix))
        chunks = _wrap_plain(clean_body, avail)
        return [_box_line(f"{prefix if idx == 0 else indent}{chunk}", ansi_code) for idx, chunk in enumerate(chunks)]

    def _sep(left: str | None = None, right: str | None = None) -> str:
        if ascii_only:
            l_ch = "+" if left is None else left
            r_ch = "+" if right is None else right
            h_ch = "-"
        else:
            l_ch = "├" if left is None else left
            r_ch = "┤" if right is None else right
            h_ch = "─"
        return f"{l_ch}{h_ch * (box_w - 2)}{r_ch}"

    src_mode = str(data.get("source_mode") or "live").upper()
    engine = str(data.get("engine_detected") or "unknown")
    model = str(data.get("active_model") or "unknown")
    elapsed_s = _finite(data.get("elapsed_s"), 0.0)
    decode_tps = _finite(data.get("tok_s_decode"), 0.0)
    prompt_tps = _finite(data.get("tok_s_prompt"), 0.0)
    roof_tps = _finite(data.get("roof_tok_s"), 0.0)
    roof_pct = _finite(data.get("roof_pct"), 0.0)
    reqs = int(_finite(data.get("requests_running"), 0.0))
    kv_pct = _finite(data.get("kv_cache_pct"), 0.0)

    b_code = str(data.get("bottleneck_code") or "BALANCED")
    b_summary = str(data.get("bottleneck_summary") or "")
    next_win = str(data.get("next_win_hint") or "")

    b_color = "32;1"
    if b_code in ("SWAP_THRASH_ALARM", "THERMAL_THROTTLE", "VRAM_PRESSURE"):
        b_color = "31;1"
    elif b_code not in ("BALANCED", "IDLE"):
        b_color = "33;1"

    spark = _render_sparkline(
        hist,
        max_points=min(16, max(8, inner - 48)),
        roof=roof_tps,
        ascii_only=ascii_only,
    )
    hist_max = max(hist) if hist else 0.0

    vram_bw = _finite(bus.get("vram_bw_pct"), 0.0)
    ram_bw = _finite(bus.get("ram_bw_pct"), 0.0)
    pcie_bw = _finite(bus.get("pcie_bw_pct"), 0.0)
    vram_u = _finite(bus.get("vram_used_mib"), 0.0)
    vram_t = _finite(bus.get("vram_total_mib"), 0.0)
    vram_cap_pct = (100.0 * vram_u / vram_t) if vram_t > 0.0 else 0.0
    swap_kb = int(_finite(bus.get("swap_used_kb"), 0.0))
    gpu_u = _finite(bus.get("gpu_util_pct"), 0.0)
    cpu_u = _finite(bus.get("cpu_util_pct"), 0.0)
    temp_c = _finite(bus.get("temp_c"), 0.0)
    throttled = bool(bus.get("thermal_throttled", False))

    ddr4_gbps = _opt_finite(bus.get("measured_ddr4_gbps"))
    pcie_gbps = _opt_finite(bus.get("measured_pcie_gbps"))
    cpu_pkg_w = _opt_finite(bus.get("cpu_pkg_w"))
    dram_w = _opt_finite(bus.get("dram_w"))
    gpu_pw = _opt_finite(bus.get("power_w"))
    sched_wait = _opt_finite(bus.get("cpu_sched_wait_pct"))

    ddr4_tag = f"[{badges.get('ddr4', 'EST')}]"
    pcie_tag = f"[{badges.get('pcie', 'EST')}]"
    pwr_tag = f"[{badges.get('power', 'N/A')}]"

    ddr4_gb_str = f"{ddr4_gbps:.1f}/{DEFAULT_HOST_DDR4_ROOF_GBPS:.1f}G" if ddr4_gbps is not None else "est"
    pcie_gb_str = f"{pcie_gbps:.2f}G" if pcie_gbps is not None else "est"
    swap_tag = f"{swap_kb}kB ALARM!" if swap_kb > 0 else "0kB OK"
    therm_tag = "THROTTLED" if throttled else "OK"

    if cpu_pkg_w is not None or dram_w is not None:
        pwr_str = f"{((cpu_pkg_w or 0.0) + (dram_w or 0.0)):.1f}W"
    elif gpu_pw is not None:
        pwr_str = f"{gpu_pw:.0f}W"
    else:
        pwr_str = "N/A"

    itl50 = _opt_finite(data.get("itl_p50_ms"))
    itl95 = _opt_finite(data.get("itl_p95_ms"))
    itl99 = _opt_finite(data.get("itl_p99_ms"))
    j_tok = _opt_finite(data.get("joules_per_tok"))
    moe_hit = _opt_finite(data.get("moe_cache_hit_pct"))
    moe_e = _opt_finite(data.get("moe_unique_experts_per_step"))
    gpu_idle = _opt_finite(data.get("gpu_idle_ms"))
    spec_x = _opt_finite(data.get("spec_speedup_x"))

    itl_str = (
        f"ITL {itl50:.1f}/{itl95:.1f}/{itl99:.1f}ms"
        if (itl50 is not None and itl95 is not None and itl99 is not None)
        else "ITL --"
    )
    energy_str = f"{j_tok:.2f}J/t" if j_tok is not None else "Energy N/A"

    comps = list(lat.get("components") or [])
    by_lbl = {str(c.get("label") or ""): c for c in comps}
    c3a = by_lbl.get("Stage 3a: MoE CPU", comps[0] if len(comps) > 0 else {})
    c3b = by_lbl.get("Stage 3b: Attn+KV", comps[1] if len(comps) > 1 else {})
    c4 = by_lbl.get("Stage 4: Kernel/Idle", comps[2] if len(comps) > 2 else {})
    c5 = by_lbl.get("Stage 5: Spec/Batch", comps[3] if len(comps) > 3 else {})
    c6 = by_lbl.get("Stage 6: Residual", comps[4] if len(comps) > 4 else {})

    def _stage3_row(tag: str, comp: Mapping[str, Any]) -> str:
        ms_v = _finite(comp.get("ms"), 0.0)
        pct_v = _finite(comp.get("pct"), 0.0)
        idl_v = _opt_finite(comp.get("ideal_ms"))
        mb_v = _opt_finite(comp.get("mb_per_tok"))
        prov_v = str(comp.get("provenance") or "EST")
        mb_s = f"{mb_v:5.0f}MB/t" if (mb_v is not None and mb_v > 0.0) else "   --MB/t"
        idl_s = f"{idl_v:4.1f}->{ms_v:4.1f}ms" if idl_v is not None else f"  {ms_v:6.2f}ms"
        return f" {tag:<10} [{_render_bar(pct_v, 7, ascii_only=ascii_only)}] {mb_s} | {idl_s} ({pct_v:2.0f}%) [{prov_v}]"

    lat_ms = _finite(lat.get("total_ms"), 0.0)
    fit_pct = _finite(lat.get("explained_pct"), 0.0)
    ideal_tot = _finite(lat.get("ideal_total_ms"), 0.0)
    tax_tot = _finite(lat.get("kernel_tax_ms"), 0.0)
    overall_eta = round(_clamp(100.0 * ideal_tot / lat_ms, 0.0, 100.0), 0) if lat_ms > 0.0 else 0.0

    moe_hit_s = f"{moe_hit:.1f}%" if moe_hit is not None else "N/A"
    moe_e_s = f"{moe_e:.2f}" if moe_e is not None else "N/A"
    idle_s = f"{gpu_idle:.1f}ms" if gpu_idle is not None else "--"
    wait_s = f"{sched_wait:.1f}%" if sched_wait is not None else "--"
    c4_prov = str(c4.get("provenance") or badges.get("ops") or "EST")
    c5_ms = _finite(c5.get("ms"), 0.0)
    c5_pct = _finite(c5.get("pct"), 0.0)
    c6_ms = _finite(c6.get("ms"), 0.0)
    c6_pct = _finite(c6.get("pct"), 0.0)
    spec_s = f"{spec_x:.2f}x" if spec_x is not None else "1.00x"

    lines: list[str] = [
        _sep("+", "+") if ascii_only else _sep("╭", "╮"),
        _box_line(f"ROOFLAB LIVE [{src_mode}] | {engine} | {model} | t={elapsed_s:.0f}s", "36;1"),
        _sep(),
        _box_line(f"[Stage 1] Hardware Roofs | {temp_c:.0f}C {pwr_str} {pwr_tag} [{therm_tag}]", "36"),
        _box_line(
            f" VRAM [{_render_bar(vram_bw, 8, ascii_only=ascii_only)}] {vram_bw:4.0f}% | "
            f"PCIe [{_render_bar(pcie_bw, 8, ascii_only=ascii_only)}] {pcie_bw:4.0f}% {pcie_gb_str} {pcie_tag}"
        ),
        _box_line(
            f" DDR4 [{_render_bar(ram_bw, 8, ascii_only=ascii_only)}] {ram_bw:4.0f}% {ddr4_tag} {ddr4_gb_str} | "
            f"GPU:{gpu_u:3.0f}% CPU:{cpu_u:3.0f}%"
        ),
        _box_line("[Stage 2] Memory Layout", "36"),
        _box_line(
            f" VRAM {vram_u:.0f}/{vram_t:.0f}M ({vram_cap_pct:.0f}%) | KV {kv_pct:.0f}% | "
            f"MoE Hit {moe_hit_s} | Swap: {swap_tag}",
            "31;1" if swap_kb > 0 else "",
        ),
        _box_line("[Stage 3] Block Workload (MB/tok & Ideal -> Real ms)", "36"),
        _box_line(_stage3_row("3a MoE CPU", c3a)),
        _box_line(_stage3_row("3b Attn+KV", c3b)),
        _box_line("[Stage 4] Kernel Reality (Efficiency & Launch/Idle Tax)", "36"),
        _box_line(
            f" eta {overall_eta:.0f}% | Tax +{tax_tot:.1f}ms | Idle {idle_s} | "
            f"Wait {wait_s} [{c4_prov}]"
        ),
        _box_line("[Stage 5] Spec & Batching", "36"),
        _box_line(
            f" Reqs N={reqs} | E_uniq {moe_e_s} | Draft/Vfy {c5_ms:.2f}ms ({c5_pct:.0f}%) | "
            f"Spec {spec_s}"
        ),
        _box_line("[Stage 6] Measured Reality & Residual", "36"),
        _box_line(
            f" {decode_tps:.1f}/{roof_tps:.1f} t/s ({roof_pct:.1f}%) | PP {prompt_tps:.0f} | "
            f"{itl_str} | {energy_str}",
            "1",
        ),
        _box_line(
            f" Curve:{spark} (pk {hist_max:.1f}) | Fit {fit_pct:.1f}% | Delta {c6_ms:.2f}ms ({c6_pct:.0f}%)"
        ),
        _sep(),
    ]
    lines.extend(_wrapped_box_lines(f"BOTTLENECK [{b_code}]: ", b_summary, b_color))
    lines.extend(_wrapped_box_lines("Next Win: ", next_win, "33"))
    lines.append(_sep("+", "+") if ascii_only else _sep("╰", "╯"))
    return "\n".join(lines) + "\n"


def run_live_tui(
    sampler: DemoTelemetrySimulator | LiveTelemetryCollector,
    *,
    interval_s: float = DEFAULT_INTERVAL_S,
    once: bool = False,
    json_stream: bool = False,
    no_color: bool = False,
    width: int = 72,
    max_frames: int | None = None,
    stream: Any = None,
    ascii_only: bool | None = None,
) -> int:
    """Run the terminal TUI or NDJSON loop with clean TTY cursor restore."""
    out = stream if stream is not None else sys.stdout
    use_color = (not no_color) and (not os.environ.get("NO_COLOR")) and bool(getattr(out, "isatty", lambda: False)())
    is_tty = bool(getattr(out, "isatty", lambda: False)()) and not json_stream and not once
    use_ascii = (not _stream_supports_unicode(out)) if ascii_only is None else bool(ascii_only)
    bounded_interval = _clamp(_finite(interval_s, DEFAULT_INTERVAL_S), 0.1, 60.0)

    count = 0
    if is_tty:
        _write_stream_text(out, "\x1b[?25l")
    try:
        while True:
            frame = sampler.next_frame()
            count += 1
            if json_stream:
                _write_stream_text(out, frame.to_json() + "\n")
            else:
                prefix = "" if (once or not is_tty) else "\x1b[H\x1b[J"
                rendered = render_tui_frame(frame, width=width, color=use_color, ascii_only=use_ascii)
                try:
                    out.write(prefix + rendered)
                    out.flush()
                except UnicodeEncodeError:
                    use_ascii = True
                    rendered_ascii = render_tui_frame(frame, width=width, color=use_color, ascii_only=True)
                    _write_stream_text(out, prefix + rendered_ascii)

            if once or (max_frames is not None and count >= max_frames):
                break
            time.sleep(bounded_interval)
    except KeyboardInterrupt:
        return 0
    finally:
        if is_tty:
            _write_stream_text(out, "\x1b[?25h\x1b[0m\n")
    return 0


# ---------------------------------------------------------------------------
# 8. Renderer 2: Offline Single-File HTML5/Canvas/SSE Web Dashboard
# ---------------------------------------------------------------------------


def build_web_dashboard_html(title: str = "rooflab live - Physical Limits Visualizer") -> str:
    """Return a complete self-contained offline dark-mode HTML5/CSS/JS/Canvas dashboard."""
    safe_title = html.escape(_ascii_no_dashes(title))
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{safe_title}</title>
<style>
  :root {{
    --bg: #0b1117;
    --panel: #121b24;
    --panel-alt: #16222e;
    --border: #243447;
    --text: #e6edf3;
    --muted: #8b9bb0;
    --green: #009e73;
    --amber: #e69f00;
    --red: #f85149;
    --blue: #56b4e9;
    --purple: #cc79a7;
    --teal: #39d0c0;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 18px;
    background: var(--bg);
    color: var(--text);
    font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    line-height: 1.4;
  }}
  .wrap {{ max-width: 1260px; margin: 0 auto; display: flex; flex-direction: column; gap: 14px; }}
  .topbar {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; padding: 12px 16px; background: var(--panel);
    border: 1px solid var(--border); border-radius: 10px;
  }}
  .brand {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
  .brand h1 {{ margin: 0; font-size: 18px; letter-spacing: 0.3px; }}
  .pill {{
    display: inline-flex; align-items: center; gap: 6px; padding: 3px 9px;
    border-radius: 999px; font-size: 11px; font-weight: 600;
    background: var(--panel-alt); border: 1px solid var(--border); color: var(--text);
  }}
  .pill-demo {{ border-color: var(--blue); color: var(--blue); }}
  .pill-live {{ border-color: var(--green); color: var(--green); }}
  .sensor-real {{ border-color: var(--green); color: #3fe0b0; }}
  .sensor-est {{ border-color: var(--muted); color: var(--muted); }}
  .controls {{ display: flex; align-items: center; gap: 10px; }}
  .status-dot {{
    width: 9px; height: 9px; border-radius: 50%; background: var(--amber); display: inline-block;
  }}
  .status-dot.ok {{ background: var(--green); }}
  .status-dot.err {{ background: var(--red); }}
  button {{
    background: var(--panel-alt); color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 6px 12px; font-size: 13px; font-weight: 600; cursor: pointer;
  }}
  button:hover {{ border-color: var(--blue); }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 12px;
  }}
  @media (max-width: 1080px) {{ .kpi-grid {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }} }}
  @media (max-width: 640px) {{ .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
  .card {{
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 10px; padding: 14px;
  }}
  .kpi-label {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.6px; color: var(--muted); }}
  .kpi-val {{ font-size: 24px; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }}
  .kpi-sub {{ font-size: 12px; color: var(--muted); margin-top: 3px; font-variant-numeric: tabular-nums; }}
  .badge {{
    display: inline-block; margin-top: 6px; padding: 4px 10px; border-radius: 6px;
    font-size: 12px; font-weight: 700; letter-spacing: 0.3px;
  }}
  .badge-green {{ background: rgba(0, 158, 115, 0.18); color: #3fe0b0; border: 1px solid var(--green); }}
  .badge-amber {{ background: rgba(230, 159, 0, 0.18); color: #ffc145; border: 1px solid var(--amber); }}
  .badge-red {{ background: rgba(248, 81, 73, 0.2); color: #ff7b72; border: 1px solid var(--red); }}
  .main-grid {{ display: grid; grid-template-columns: 1.55fr 1fr; gap: 14px; }}
  .stage-grid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }}
  @media (max-width: 1080px) {{ .stage-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
  @media (max-width: 960px) {{ .main-grid {{ grid-template-columns: 1fr; }} }}
  @media (max-width: 640px) {{ .stage-grid {{ grid-template-columns: 1fr; }} }}
  .section-head {{
    display: flex; align-items: center; justify-content: space-between;
    margin-bottom: 8px; gap: 8px; flex-wrap: wrap;
  }}
  .section-title {{ font-size: 14px; font-weight: 700; margin: 0; }}
  .stage-q {{ font-size: 11px; color: var(--muted); font-style: italic; margin: 0 0 10px 0; }}
  canvas {{ width: 100%; height: 215px; display: block; border-radius: 8px; background: #0d151e; }}
  .gauges {{ display: flex; flex-direction: column; gap: 9px; }}
  .gauge {{
    background: var(--panel-alt); border: 1px solid var(--border);
    border-radius: 8px; padding: 9px 10px;
  }}
  .gauge-top {{ display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 5px; gap: 6px; }}
  .gauge-name {{ font-weight: 600; display: flex; align-items: center; gap: 6px; }}
  .gauge-val {{ color: var(--muted); font-variant-numeric: tabular-nums; }}
  .track {{ height: 8px; border-radius: 999px; background: #0a1016; overflow: hidden; }}
  .fill {{
    height: 100%; width: 0%; border-radius: 999px; background: var(--blue);
    transition: width 240ms ease, background-color 240ms ease;
  }}
  .stat-row {{
    display: flex; justify-content: space-between; align-items: center;
    padding: 6px 0; border-bottom: 1px solid rgba(36, 52, 71, 0.55);
    font-size: 12px; font-variant-numeric: tabular-nums;
  }}
  .stat-row:last-child {{ border-bottom: none; }}
  .stacked-bar {{
    height: 22px; border-radius: 7px; overflow: hidden; display: flex;
    background: #0a1016; border: 1px solid var(--border); margin: 10px 0 12px 0;
  }}
  .seg {{ height: 100%; transition: width 240ms ease; }}
  .lat-list {{ display: flex; flex-direction: column; gap: 6px; }}
  .lat-row {{
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
    font-size: 12px; font-variant-numeric: tabular-nums;
  }}
  .lat-left {{ display: flex; align-items: center; gap: 7px; }}
  .swatch {{ width: 10px; height: 10px; border-radius: 2px; display: inline-block; flex-shrink: 0; }}
  .advisor {{
    display: flex; flex-direction: column; gap: 8px; height: 100%; justify-content: space-between;
  }}
  .advisor-summary {{ font-size: 13px; color: var(--text); margin: 0; }}
  .advisor-hint {{
    font-size: 13px; padding: 10px 12px; border-radius: 8px;
    background: rgba(86, 180, 233, 0.1); border: 1px solid rgba(86, 180, 233, 0.35);
    color: #b7e2fa; margin: 0;
  }}
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div class="brand">
      <h1>rooflab live</h1>
      <span id="modeBadge" class="pill pill-demo">DEMO</span>
      <span id="engineBadge" class="pill">engine: unknown</span>
      <span id="modelBadge" class="pill">model: unknown</span>
    </div>
    <div class="controls">
      <span class="pill"><span id="connDot" class="status-dot"></span><span id="connText">Connecting</span></span>
      <button id="toggleBtn" type="button">Pause</button>
    </div>
  </div>

  <div class="kpi-grid">
    <div class="card">
      <div class="kpi-label">Live Decode</div>
      <div id="kpiDecode" class="kpi-val">0.0 t/s</div>
      <div id="kpiPrompt" class="kpi-sub">Prompt: 0.0 t/s | Reqs: 0</div>
    </div>
    <div class="card">
      <div class="kpi-label">Physical Roof</div>
      <div id="kpiRoof" class="kpi-val">0.0 t/s</div>
      <div id="kpiRoofPctSub" class="kpi-sub">Attainment: 0.0% | KV: 0.0%</div>
    </div>
    <div class="card">
      <div class="kpi-label">ITL p50 / p95 / p99</div>
      <div id="kpiItl" class="kpi-val">-- ms</div>
      <div id="kpiItlSub" class="kpi-sub">Elapsed: 0.0s</div>
    </div>
    <div class="card">
      <div class="kpi-label">Energy &amp; Eff</div>
      <div id="kpiEnergy" class="kpi-val">N/A</div>
      <div id="kpiPowerBadgeRow" class="kpi-sub">RAPL / NVML</div>
    </div>
    <div class="card">
      <div class="kpi-label">Active Bottleneck</div>
      <div id="kpiBottleneckBadge" class="badge badge-green">BALANCED</div>
    </div>
    <div class="card">
      <div class="kpi-label">VmSwap Alarm</div>
      <div id="kpiSwapBadge" class="badge badge-green">0 kB OK</div>
      <div id="kpiThermSub" class="kpi-sub">Thermal: OK</div>
    </div>
  </div>

  <div class="main-grid">
    <div class="card">
      <div class="section-head">
        <h2 class="section-title">Live Decode tok/s vs Physical Roof</h2>
        <span id="chartPeakLabel" class="kpi-sub">Roof: 0.0 t/s</span>
      </div>
      <canvas id="tpsChart" width="680" height="215"></canvas>
    </div>

    <div class="card advisor">
      <div>
        <div class="section-head">
          <h2 class="section-title">Stage 6 Next-Win Lever</h2>
          <span id="advisorCode" class="pill">BALANCED</span>
        </div>
        <p id="advisorSummary" class="advisor-summary">Waiting for telemetry stream...</p>
        <p id="advisorMoe" class="kpi-sub" style="margin-top:8px;">MoE Hit: N/A | E_uniq: N/A | OS Wait: N/A</p>
      </div>
      <p id="advisorHint" class="advisor-hint">Actionable stage lever will appear once live frames arrive.</p>
    </div>
  </div>

  <div class="stage-grid">
    <div class="card" title="Stage 1 measures bus speed-of-light limits via IMC, NVML, and RAPL">
      <div class="section-head">
        <h2 class="section-title">[Stage 1] Hardware Roofs</h2>
        <span id="s1Prov" class="pill sensor-est">EST</span>
      </div>
      <p class="stage-q">What is the hard speed of light?</p>
      <div class="gauges">
        <div class="gauge">
          <div class="gauge-top"><span class="gauge-name">GDDR5 / VRAM BW</span><span id="gVramBwVal" class="gauge-val">0.0%</span></div>
          <div class="track"><div id="gVramBwBar" class="fill"></div></div>
        </div>
        <div class="gauge">
          <div class="gauge-top"><span class="gauge-name">DDR4 / RAM BW <span id="bDdr4" class="pill sensor-est">EST</span></span><span id="gRamBwVal" class="gauge-val">0.0%</span></div>
          <div class="track"><div id="gRamBwBar" class="fill"></div></div>
        </div>
        <div class="gauge">
          <div class="gauge-top"><span class="gauge-name">PCIe Link BW <span id="bPcie" class="pill sensor-est">EST</span></span><span id="gPcieBwVal" class="gauge-val">0.0%</span></div>
          <div class="track"><div id="gPcieBwBar" class="fill"></div></div>
        </div>
        <div class="gauge">
          <div class="gauge-top"><span class="gauge-name">Power / Thermal <span id="bPower" class="pill sensor-est">N/A</span></span><span id="gThermVal" class="gauge-val">0C | N/A</span></div>
          <div class="track"><div id="gThermBar" class="fill"></div></div>
        </div>
      </div>
    </div>

    <div class="card" title="Stage 2 tracks VRAM vs host RAM residency, KV cache occupancy, MoE cache hit %, and VmSwap">
      <div class="section-head">
        <h2 class="section-title">[Stage 2] Memory Layout</h2>
        <span class="pill">PROC/NVML</span>
      </div>
      <p class="stage-q">Where does every byte live?</p>
      <div class="gauges">
        <div class="gauge">
          <div class="gauge-top"><span class="gauge-name">VRAM Capacity</span><span id="gVramCapVal" class="gauge-val">0 / 0 MiB</span></div>
          <div class="track"><div id="gVramCapBar" class="fill"></div></div>
        </div>
        <div class="gauge">
          <div class="gauge-top"><span class="gauge-name">Host Swap (VmSwap)</span><span id="gSwapVal" class="gauge-val">0 kB</span></div>
          <div class="track"><div id="gSwapBar" class="fill"></div></div>
        </div>
        <div class="stat-row"><span>KV Cache Occupancy</span><span id="s2KvVal">0.0%</span></div>
        <div class="stat-row"><span>MoE Cache Hit Ratio</span><span id="s2MoeHit">N/A</span></div>
        <div class="stat-row"><span>Host RAM Used</span><span id="s2RamUsed">0 / 0 MiB</span></div>
      </div>
    </div>

    <div class="card" title="Stage 3 computes MB moved per token on each bus and speed-of-light ideal ms">
      <div class="section-head">
        <h2 class="section-title">[Stage 3] Block Workload</h2>
        <span id="s3Prov" class="pill sensor-est">EST</span>
      </div>
      <p class="stage-q">How much traffic does 1 token move?</p>
      <div class="stat-row"><span>3a MoE CPU (DDR4)</span><span id="s3MoeTxt">0 MB/tok | 0.0 ms</span></div>
      <div class="stat-row"><span>3b Attn+KV (VRAM)</span><span id="s3AttnTxt">0 MB/tok | 0.0 ms</span></div>
      <div class="stat-row"><span>Total Bus Traffic</span><span id="s3TotMb">0.0 MB/tok</span></div>
      <div class="stat-row"><span>Ideal Roofline Time</span><span id="s3IdealMs">0.00 ms</span></div>
    </div>

    <div class="card" title="Stage 4 quantifies realized bus efficiency eta %, kernel launch tax, GPU-idle bubble, and OS wait">
      <div class="section-head">
        <h2 class="section-title">[Stage 4] Kernel Reality</h2>
        <span id="s4Prov" class="pill sensor-est">EST</span>
      </div>
      <p class="stage-q">How much roof does our code waste?</p>
      <div class="stat-row"><span>Realized Efficiency (eta)</span><span id="s4Eta">0.0%</span></div>
      <div class="stat-row"><span>Kernel / Launch Tax</span><span id="s4Tax">+0.00 ms</span></div>
      <div class="stat-row"><span>GPU Idle Bubble</span><span id="s4Idle">N/A</span></div>
      <div class="stat-row"><span>OS Sched Wait Queue</span><span id="s4Wait">N/A</span></div>
    </div>

    <div class="card" title="Stage 5 models speculative drafting/verification and multi-slot batching">
      <div class="section-head">
        <h2 class="section-title">[Stage 5] Spec &amp; Batching</h2>
        <span id="s5Prov" class="pill sensor-est">EST</span>
      </div>
      <p class="stage-q">How many tokens per bus pass?</p>
      <div class="stat-row"><span>Concurrent Requests (N)</span><span id="s5Reqs">0</span></div>
      <div class="stat-row"><span>Active Unique Experts</span><span id="s5Euniq">N/A</span></div>
      <div class="stat-row"><span>Draft / Verify Cost</span><span id="s5Cost">0.00 ms</span></div>
      <div class="stat-row"><span>Spec Speedup Multiplier</span><span id="s5Speedup">1.00x</span></div>
    </div>

    <div class="card" title="Stage 6 reconciles Stage 3..5 predictions against measured reality and residual Delta">
      <div class="section-head">
        <h2 class="section-title">[Stage 6] Measured Reality</h2>
        <div>
          <span id="latSourceBadge" class="pill">MODELED</span>
          <span id="latOpsSensorBadge" class="pill sensor-est">EST</span>
          <span id="latFitBadge" class="pill">Model Fit: 0.0%</span>
        </div>
      </div>
      <p class="stage-q">How fast is it and what do we fix next?</p>
      <div id="latSummaryMs" class="kpi-sub">Total: 0.00 ms/tok</div>
      <div id="latStackedBar" class="stacked-bar"></div>
      <div id="latLegend" class="lat-list"></div>
    </div>
  </div>
</div>

<script>
(function() {{
  const LAYER_COLORS = ["#e69f00", "#56b4e9", "#cc79a7", "#009e73", "#6e7681"];
  const RED_CODES = new Set(["SWAP_THRASH_ALARM", "THERMAL_THROTTLE", "VRAM_PRESSURE"]);
  const GREEN_CODES = new Set(["BALANCED", "IDLE"]);
  const REAL_BADGES = new Set(["IMC", "RAPL", "NVML", "CUDA-EV", "OP-HOOK"]);

  let paused = false;
  let source = null;
  let lastFrame = null;

  const $ = (id) => document.getElementById(id);

  function setConn(state, text) {{
    const dot = $("connDot");
    dot.className = "status-dot" + (state === "ok" ? " ok" : state === "err" ? " err" : "");
    $("connText").textContent = text;
  }}

  function setSensorBadge(elId, tag) {{
    const el = $(elId);
    if (!el) return;
    const lbl = tag || "EST";
    el.textContent = lbl;
    const hasReal = lbl.split("/").some((tok) => REAL_BADGES.has(tok));
    el.className = "pill " + (hasReal ? "sensor-real" : "sensor-est");
  }}

  function barColor(pct, forceRed) {{
    if (forceRed || pct >= 90) return "var(--red)";
    if (pct >= 75) return "var(--amber)";
    return "var(--green)";
  }}

  function setGauge(barId, valId, pct, labelText, forceRed) {{
    const clamped = Math.max(0, Math.min(100, Number(pct) || 0));
    const bar = $(barId);
    bar.style.width = clamped.toFixed(1) + "%";
    bar.style.backgroundColor = barColor(clamped, forceRed);
    $(valId).textContent = labelText;
  }}

  function drawChart(history, roof) {{
    const canvas = $("tpsChart");
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const cssW = canvas.clientWidth || 680;
    const cssH = canvas.clientHeight || 215;
    if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {{
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssH * dpr);
    }}
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    const padL = 44, padR = 14, padT = 18, padB = 26;
    const plotW = Math.max(20, cssW - padL - padR);
    const plotH = Math.max(20, cssH - padT - padB);
    const pts = Array.isArray(history) ? history.map((v) => Number(v) || 0) : [];
    const roofVal = Math.max(0, Number(roof) || 0);
    const maxY = Math.max(roofVal * 1.12, ...pts, 10.0);

    const yFor = (val) => padT + plotH - (Math.max(0, Math.min(maxY, val)) / maxY) * plotH;

    ctx.strokeStyle = "#1e2c3b";
    ctx.lineWidth = 1;
    ctx.font = "11px ui-monospace, monospace";
    ctx.fillStyle = "#8b9bb0";
    for (let i = 0; i <= 4; i++) {{
      const frac = i / 4;
      const y = padT + frac * plotH;
      const val = maxY * (1 - frac);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();
      ctx.fillText(val.toFixed(0), 6, y + 4);
    }}

    if (roofVal > 0) {{
      const ry = yFor(roofVal);
      ctx.save();
      ctx.setLineDash([6, 5]);
      ctx.strokeStyle = "#e69f00";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(padL, ry);
      ctx.lineTo(padL + plotW, ry);
      ctx.stroke();
      ctx.restore();
      ctx.fillStyle = "#ffc145";
      ctx.fillText("Roof " + roofVal.toFixed(1) + " t/s", padL + 6, Math.max(12, ry - 5));
    }}

    if (pts.length > 0) {{
      ctx.strokeStyle = "#56b4e9";
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      pts.forEach((v, idx) => {{
        const x = pts.length === 1 ? padL + plotW : padL + (idx / (pts.length - 1)) * plotW;
        const y = yFor(v);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }});
      ctx.stroke();

      const lastX = padL + plotW;
      const lastY = yFor(pts[pts.length - 1]);
      ctx.fillStyle = "#39d0c0";
      ctx.beginPath();
      ctx.arc(lastX, lastY, 4, 0, Math.PI * 2);
      ctx.fill();
    }}
  }}

  function renderFrame(frame) {{
    if (!frame) return;
    lastFrame = frame;
    const bus = frame.bus_limits || {{}};
    const lat = frame.latency_breakdown || {{}};
    const badges = frame.sensor_badges || {{}};
    const stages = Array.isArray(frame.stages) ? frame.stages : [];
    const byStage = {{}};
    stages.forEach((s) => {{ if (s && s.stage != null) byStage[s.stage] = s; }});

    const isDemo = frame.source_mode === "demo";
    const modeBadge = $("modeBadge");
    modeBadge.textContent = isDemo ? "DEMO" : "LIVE";
    modeBadge.className = "pill " + (isDemo ? "pill-demo" : "pill-live");
    $("engineBadge").textContent = "engine: " + (frame.engine_detected || "unknown");
    $("modelBadge").textContent = "model: " + (frame.active_model || "unknown");

    $("kpiDecode").textContent = (Number(frame.tok_s_decode) || 0).toFixed(1) + " t/s";
    $("kpiPrompt").textContent =
      "Prompt: " + (Number(frame.tok_s_prompt) || 0).toFixed(1) + " t/s | Reqs: " + (frame.requests_running || 0);
    $("kpiRoof").textContent = (Number(frame.roof_tok_s) || 0).toFixed(1) + " t/s";
    $("kpiRoofPctSub").textContent =
      "Roof: " + (Number(frame.roof_pct) || 0).toFixed(1) + "% | KV: " + (Number(frame.kv_cache_pct) || 0).toFixed(1) + "%";

    if (frame.itl_p50_ms != null && frame.itl_p95_ms != null && frame.itl_p99_ms != null) {{
      $("kpiItl").textContent = Number(frame.itl_p50_ms).toFixed(1) + " ms";
      $("kpiItlSub").textContent =
        "p95: " + Number(frame.itl_p95_ms).toFixed(1) + " | p99: " + Number(frame.itl_p99_ms).toFixed(1) + " ms";
    }} else {{
      $("kpiItl").textContent = "-- ms";
      $("kpiItlSub").textContent = "Elapsed: " + (Number(frame.elapsed_s) || 0).toFixed(1) + "s";
    }}

    if (frame.joules_per_tok != null && frame.tok_s_per_watt != null) {{
      $("kpiEnergy").textContent = Number(frame.joules_per_tok).toFixed(2) + " J/tok";
      $("kpiPowerBadgeRow").textContent =
        Number(frame.tok_s_per_watt).toFixed(2) + " tok/s/W [" + (badges.power || "RAPL") + "]";
    }} else {{
      $("kpiEnergy").textContent = "N/A";
      $("kpiPowerBadgeRow").textContent = "Sensor: " + (badges.power || "N/A");
    }}

    $("chartPeakLabel").textContent = "Roof: " + (Number(frame.roof_tok_s) || 0).toFixed(1) + " t/s";

    const code = frame.bottleneck_code || "BALANCED";
    const bBadge = $("kpiBottleneckBadge");
    bBadge.textContent = code;
    bBadge.className = "badge " + (RED_CODES.has(code) ? "badge-red" : GREEN_CODES.has(code) ? "badge-green" : "badge-amber");

    const swapKb = Number(bus.swap_used_kb) || 0;
    const sBadge = $("kpiSwapBadge");
    sBadge.textContent = swapKb > 0 ? ("ALARM: " + swapKb + " kB") : "0 kB OK";
    sBadge.className = "badge " + (swapKb > 0 ? "badge-red" : "badge-green");
    $("kpiThermSub").textContent = bus.thermal_throttled ? ("THROTTLED (" + (bus.throttle_reasons || "") + ")") : "Thermal: OK";

    $("advisorCode").textContent = code;
    $("advisorSummary").textContent = frame.bottleneck_summary || "";
    const moeTxt = frame.moe_cache_hit_pct != null ? (Number(frame.moe_cache_hit_pct).toFixed(1) + "%") : "N/A";
    const eTxt = frame.moe_unique_experts_per_step != null ? Number(frame.moe_unique_experts_per_step).toFixed(2) : "N/A";
    const waitTxt = bus.cpu_sched_wait_pct != null ? (Number(bus.cpu_sched_wait_pct).toFixed(1) + "%") : "N/A";
    $("advisorMoe").textContent = "MoE Hit: " + moeTxt + " | E_uniq: " + eTxt + " | OS Wait: " + waitTxt;
    $("advisorHint").textContent = "Next Win: " + (frame.next_win_hint || "");

    setSensorBadge("bDdr4", badges.ddr4 || "EST");
    setSensorBadge("bPcie", badges.pcie || "EST");
    setSensorBadge("bPower", badges.power || "N/A");
    setSensorBadge("latOpsSensorBadge", badges.ops || "EST");
    setSensorBadge("s1Prov", (byStage[1] && byStage[1].provenance) || "EST");
    setSensorBadge("s3Prov", (byStage[3] && byStage[3].provenance) || "EST");
    setSensorBadge("s4Prov", (byStage[4] && byStage[4].provenance) || badges.ops || "EST");
    setSensorBadge("s5Prov", (byStage[5] && byStage[5].provenance) || "EST");

    const vramU = Number(bus.vram_used_mib) || 0;
    const vramT = Number(bus.vram_total_mib) || 0;
    const vramCapPct = vramT > 0 ? (100.0 * vramU / vramT) : 0;
    const tempC = Number(bus.temp_c) || 0;
    const hasRapl = bus.cpu_pkg_w != null || bus.dram_w != null;
    const raplW = (Number(bus.cpu_pkg_w) || 0) + (Number(bus.dram_w) || 0);
    const gpuW = bus.power_w != null ? Number(bus.power_w) : null;
    const pwrLim = bus.power_limit_w != null ? Number(bus.power_limit_w) : 0;
    const pwrLabel = hasRapl ? (raplW.toFixed(1) + "W RAPL") : (gpuW != null ? (gpuW.toFixed(0) + "/" + pwrLim.toFixed(0) + "W") : "N/A");
    const thermPct = pwrLim > 0 && gpuW != null ? Math.max(tempC, 100.0 * gpuW / pwrLim) : tempC;

    const ddr4Label = (Number(bus.ram_bw_pct) || 0).toFixed(1) + "%" + (bus.measured_ddr4_gbps != null ? (" (" + Number(bus.measured_ddr4_gbps).toFixed(1) + " GB/s)") : "");
    const pcieLabel = (Number(bus.pcie_bw_pct) || 0).toFixed(1) + "%" + (bus.measured_pcie_gbps != null ? (" (" + Number(bus.measured_pcie_gbps).toFixed(2) + " GB/s)") : "");

    setGauge("gVramBwBar", "gVramBwVal", bus.vram_bw_pct, (Number(bus.vram_bw_pct) || 0).toFixed(1) + "%", false);
    setGauge("gRamBwBar", "gRamBwVal", bus.ram_bw_pct, ddr4Label, false);
    setGauge("gPcieBwBar", "gPcieBwVal", bus.pcie_bw_pct, pcieLabel, false);
    setGauge("gVramCapBar", "gVramCapVal", vramCapPct, vramU.toFixed(0) + " / " + vramT.toFixed(0) + " MiB", vramCapPct >= 94);
    setGauge("gSwapBar", "gSwapVal", swapKb > 0 ? 100 : 0, swapKb + " kB", swapKb > 0);
    setGauge("gThermBar", "gThermVal", thermPct, tempC.toFixed(0) + "C | " + pwrLabel, Boolean(bus.thermal_throttled));

    $("s2KvVal").textContent = (Number(frame.kv_cache_pct) || 0).toFixed(1) + "%";
    $("s2MoeHit").textContent = moeTxt;
    $("s2RamUsed").textContent = (Number(bus.ram_used_mib) || 0).toFixed(0) + " / " + (Number(bus.ram_total_mib) || 0).toFixed(0) + " MiB";

    const s3m = (byStage[3] && byStage[3].metrics) || {{}};
    $("s3MoeTxt").textContent =
      (Number(s3m.moe_cpu_mb_tok) || 0).toFixed(0) + " MB/t | Idl " +
      (Number(s3m.moe_cpu_ideal_ms) || 0).toFixed(1) + " -> " + (Number(s3m.moe_cpu_real_ms) || 0).toFixed(1) + " ms";
    $("s3AttnTxt").textContent =
      (Number(s3m.attn_kv_mb_tok) || 0).toFixed(0) + " MB/t | Idl " +
      (Number(s3m.attn_kv_ideal_ms) || 0).toFixed(1) + " -> " + (Number(s3m.attn_kv_real_ms) || 0).toFixed(1) + " ms";
    $("s3TotMb").textContent = (Number(lat.total_mb_per_tok || s3m.total_mb_tok) || 0).toFixed(1) + " MB/tok";
    $("s3IdealMs").textContent = (Number(lat.ideal_total_ms) || 0).toFixed(2) + " ms";

    const s4m = (byStage[4] && byStage[4].metrics) || {{}};
    $("s4Eta").textContent = (Number(s4m.overall_eta_pct) || 0).toFixed(1) + "%";
    $("s4Tax").textContent = "+" + (Number(lat.kernel_tax_ms || s4m.kernel_tax_ms) || 0).toFixed(2) + " ms";
    $("s4Idle").textContent = frame.gpu_idle_ms != null ? (Number(frame.gpu_idle_ms).toFixed(2) + " ms") : "N/A";
    $("s4Wait").textContent = waitTxt;

    const s5m = (byStage[5] && byStage[5].metrics) || {{}};
    $("s5Reqs").textContent = String(frame.requests_running || 0);
    $("s5Euniq").textContent = eTxt;
    $("s5Cost").textContent = (Number(s5m.draft_verify_ms) || 0).toFixed(2) + " ms";
    $("s5Speedup").textContent = (Number(frame.spec_speedup_x || s5m.spec_speedup_x) || 1.0).toFixed(2) + "x";

    const srcMap = {{ measured_ops: "MEASURED PER-OP", modeled: "MODELED", estimated: "ESTIMATED" }};
    $("latSourceBadge").textContent = srcMap[lat.source] || String(lat.source || "MODELED").toUpperCase();
    $("latFitBadge").textContent = "Model Fit: " + (Number(lat.explained_pct) || 0).toFixed(1) + "%";
    const idleTxt = frame.gpu_idle_ms != null ? (" | GPU Idle: " + Number(frame.gpu_idle_ms).toFixed(2) + " ms") : "";
    $("latSummaryMs").textContent = "Total: " + (Number(lat.total_ms) || 0).toFixed(2) + " ms/tok" + idleTxt;

    const barEl = $("latStackedBar");
    const legEl = $("latLegend");
    barEl.replaceChildren();
    legEl.replaceChildren();
    const comps = Array.isArray(lat.components) ? lat.components : [];
    comps.forEach((comp, idx) => {{
      const cColor = LAYER_COLORS[idx % LAYER_COLORS.length];
      const pct = Math.max(0, Number(comp.pct) || 0);
      const ms = Math.max(0, Number(comp.ms) || 0);
      const idl = comp.ideal_ms != null ? Number(comp.ideal_ms) : null;
      const mbTok = comp.mb_per_tok != null && Number(comp.mb_per_tok) > 0 ? (Number(comp.mb_per_tok).toFixed(0) + "MB/t ") : "";

      const seg = document.createElement("div");
      seg.className = "seg";
      seg.style.width = pct.toFixed(1) + "%";
      seg.style.backgroundColor = cColor;
      seg.title = (comp.label || "") + ": " + mbTok + ms.toFixed(2) + " ms (" + pct.toFixed(1) + "%) [" + (comp.provenance || "EST") + "]";
      barEl.appendChild(seg);

      const row = document.createElement("div");
      row.className = "lat-row";
      const left = document.createElement("span");
      left.className = "lat-left";
      const sw = document.createElement("span");
      sw.className = "swatch";
      sw.style.backgroundColor = cColor;
      const lbl = document.createElement("span");
      lbl.textContent = comp.label || "";
      left.appendChild(sw);
      left.appendChild(lbl);

      const right = document.createElement("span");
      const idlPart = idl != null && idl > 0 ? (idl.toFixed(1) + "->") : "";
      right.textContent = mbTok + idlPart + ms.toFixed(2) + "ms (" + pct.toFixed(0) + "%) [" + (comp.provenance || "EST") + "]";
      row.appendChild(left);
      row.appendChild(right);
      legEl.appendChild(row);
    }});

    drawChart(frame.history_tok_s, frame.roof_tok_s);
  }}

  function connectStream() {{
    if (source) {{
      source.close();
      source = null;
    }}
    if (paused) {{
      setConn("idle", "Paused");
      return;
    }}
    setConn("idle", "Connecting");
    source = new EventSource("/api/stream");
    source.onopen = () => setConn("ok", "Live SSE");
    source.onmessage = (ev) => {{
      if (paused) return;
      try {{
        const parsed = JSON.parse(ev.data);
        setConn("ok", "Live SSE");
        renderFrame(parsed);
      }} catch (_err) {{
        setConn("err", "Bad frame");
      }}
    }};
    source.onerror = () => {{
      if (!paused) setConn("err", "Reconnecting");
    }};
  }}

  $("toggleBtn").addEventListener("click", () => {{
    paused = !paused;
    $("toggleBtn").textContent = paused ? "Resume" : "Pause";
    connectStream();
  }});

  window.addEventListener("resize", () => {{
    if (lastFrame) drawChart(lastFrame.history_tok_s, lastFrame.roof_tok_s);
  }});

  fetch("/api/frame")
    .then((r) => r.ok ? r.json() : null)
    .then((data) => {{ if (data) renderFrame(data); }})
    .catch(() => {{}});

  connectStream();
}})();
</script>
</body>
</html>
"""


class LiveWebServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    """Threaded HTTP server for the offline dashboard, JSON frame, and SSE stream."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        RequestHandlerClass: type[http.server.BaseHTTPRequestHandler],
        *,
        sampler: DemoTelemetrySimulator | LiveTelemetryCollector,
        interval_s: float = DEFAULT_INTERVAL_S,
        dashboard_html: str | None = None,
    ) -> None:
        if ":" in server_address[0] and server_address[0] != "0.0.0.0":
            self.address_family = socket.AF_INET6
        self.sampler = sampler
        self.interval_s = _clamp(_finite(interval_s, DEFAULT_INTERVAL_S), 0.1, 60.0)
        self.dashboard_html = dashboard_html or build_web_dashboard_html()
        self.stop_event = threading.Event()
        self._sampler_lock = threading.Lock()
        self._latest_frame: LiveFrame = sampler.next_frame()
        super().__init__(server_address, RequestHandlerClass)

    def sample_frame(self) -> LiveFrame:
        with self._sampler_lock:
            self._latest_frame = self.sampler.next_frame()
            return self._latest_frame

    def latest_frame(self) -> LiveFrame:
        with self._sampler_lock:
            return self._latest_frame

    def shutdown_live(self) -> None:
        self.stop_event.set()
        self.shutdown()
        self.server_close()


class _LiveRequestHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        _ = (format, args)

    def _send_security_headers(self) -> None:
        for hdr, val in _SECURITY_HEADERS:
            self.send_header(hdr, val)

    def _write_bytes(self, status: int, content_type: str, body: bytes, extra: Sequence[tuple[str, str]] = ()) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self._send_security_headers()
        for hdr, val in extra:
            self.send_header(hdr, val)
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def do_GET(self) -> None:
        srv = self.server
        assert isinstance(srv, LiveWebServer)
        path = urllib.parse.urlparse(self.path).path

        if path in ("/", "/index.html"):
            body = srv.dashboard_html.encode("utf-8")
            self._write_bytes(
                200,
                "text/html; charset=utf-8",
                body,
                extra=(("Cache-Control", "no-store"),),
            )
            return

        if path == "/api/frame":
            frame = srv.sample_frame()
            body = frame.to_json().encode("utf-8")
            self._write_bytes(
                200,
                "application/json; charset=utf-8",
                body,
                extra=(("Cache-Control", "no-store"),),
            )
            return

        if path == "/api/stream":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-store")
            self.send_header("Connection", "keep-alive")
            self.send_header("X-Accel-Buffering", "no")
            self._send_security_headers()
            self.end_headers()
            try:
                first = True
                while not srv.stop_event.is_set():
                    frame = srv.latest_frame() if first else srv.sample_frame()
                    first = False
                    payload = f"data: {frame.to_json()}\n\n".encode("utf-8")
                    self.wfile.write(payload)
                    self.wfile.flush()
                    if srv.stop_event.wait(srv.interval_s):
                        break
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return
            return

        err_body = json.dumps({"error": "Not found", "path": path}).encode("utf-8")
        self._write_bytes(404, "application/json; charset=utf-8", err_body)


def create_live_web_server(
    sampler: DemoTelemetrySimulator | LiveTelemetryCollector,
    *,
    host: str = DEFAULT_WEB_HOST,
    port: int = DEFAULT_WEB_PORT,
    interval_s: float = DEFAULT_INTERVAL_S,
) -> LiveWebServer:
    """Create a bound LiveWebServer (supports port=0 for ephemeral test binding)."""
    clean_host = validate_bind_host(host)
    clean_port = validate_bind_port(port, allow_ephemeral=True)
    return LiveWebServer(
        (clean_host, clean_port),
        _LiveRequestHandler,
        sampler=sampler,
        interval_s=interval_s,
    )


def run_live_web(
    sampler: DemoTelemetrySimulator | LiveTelemetryCollector,
    *,
    host: str = DEFAULT_WEB_HOST,
    port: int = DEFAULT_WEB_PORT,
    interval_s: float = DEFAULT_INTERVAL_S,
    open_browser: bool = False,
    stream: Any = None,
) -> int:
    """Start the offline dashboard HTTP/SSE server until KeyboardInterrupt."""
    out = stream if stream is not None else sys.stdout
    srv = create_live_web_server(sampler, host=host, port=port, interval_s=interval_s)
    actual_host, actual_port = srv.server_address[0], srv.server_address[1]
    url_host = f"[{actual_host}]" if ":" in str(actual_host) else str(actual_host)
    dash_url = f"http://{url_host}:{actual_port}/"
    mode_lbl = "DEMO" if isinstance(sampler, DemoTelemetrySimulator) else "LIVE"
    out.write(f"rooflab live --web [{mode_lbl}] listening on {dash_url} (Ctrl+C to stop)\n")
    out.flush()
    if open_browser:
        try:
            webbrowser.open(dash_url)
        except OSError as exc:
            _ = exc
    try:
        srv.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        _ = "stopped"
    finally:
        srv.shutdown_live()
    return 0


# ---------------------------------------------------------------------------
# 8b. Background TelemetrySampler & Closed-Loop Covariate Correlation (Upgrade 3)
# ---------------------------------------------------------------------------


def _read_swap_breakdown(
    target_pid: int | None = None,
    *,
    proc_root: str | Path = "/proc",
    baseline_sys_swap_kb: int | None = None,
) -> dict[str, int | None]:
    """Read target process VmSwap separately from host SwapUsed and baseline-adjusted delta in kB."""
    pdir = Path(proc_root)
    proc_vm_swap: int | None = None
    status_p = pdir / (str(int(target_pid)) if target_pid is not None else "self") / "status"
    if status_p.is_file():
        try:
            _, sw = _parse_proc_pid_status(status_p.read_text(encoding="utf-8", errors="replace"))
            if sw is not None:
                proc_vm_swap = max(0, int(sw))
        except OSError:
            pass

    host_used: int | None = None
    host_delta: int | None = None
    minfo_p = pdir / "meminfo"
    if minfo_p.is_file():
        try:
            minfo = _parse_proc_meminfo(minfo_p.read_text(encoding="utf-8", errors="replace"))
            tot = max(0, int(minfo.get("SwapTotal", 0)))
            free = max(0, int(minfo.get("SwapFree", 0)))
            host_used = max(0, tot - free)
            if baseline_sys_swap_kb is not None:
                host_delta = max(0, host_used - int(baseline_sys_swap_kb))
            else:
                host_delta = host_used
        except OSError:
            pass

    return {
        "process_vm_swap_kb": proc_vm_swap,
        "host_swap_used_kb": host_used,
        "host_swap_delta_kb": host_delta,
    }


def _read_vm_swap_kb(
    target_pid: int | None = None,
    *,
    proc_root: str | Path = "/proc",
    baseline_sys_swap_kb: int | None = None,
) -> int:
    """Read target process VmSwap (or delta host SwapUsed from baseline if PID omitted) in kB."""
    info = _read_swap_breakdown(
        target_pid,
        proc_root=proc_root,
        baseline_sys_swap_kb=baseline_sys_swap_kb,
    )
    if target_pid is not None and info["process_vm_swap_kb"] is not None:
        return int(info["process_vm_swap_kb"])
    if target_pid is None and baseline_sys_swap_kb is None and info["process_vm_swap_kb"] is not None:
        return int(info["process_vm_swap_kb"])
    if info["host_swap_delta_kb"] is not None:
        return int(info["host_swap_delta_kb"])
    return 0


def _query_nvidia_smi_snapshot(
    gpu_selector: str | int = 0,
    *,
    cmd_runner: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Single-shot nvidia-smi fallback capturing clocks, pstate, temp, power, PCIe width, and VRAM."""
    if cmd_runner is None and not shutil.which("nvidia-smi"):
        return {}
    cmd = ["nvidia-smi"]
    sel_s = str(gpu_selector).strip()
    if sel_s:
        cmd.extend(["-i", sel_s])
    cmd.extend([
        "--query-gpu=temperature.gpu,power.draw,clocks.current.sm,clocks.current.memory,"
        "clocks.max.memory,pstate,clocks_throttle_reasons.active,"
        "pcie.link.width.current,pcie.link.width.max,memory.used",
        "--format=csv,noheader,nounits",
    ])
    runner = cmd_runner or subprocess.run
    try:
        try:
            res = runner(cmd, capture_output=True, text=True, timeout=1.0, check=False)
        except TypeError:
            res = runner(cmd)
        if isinstance(res, tuple):
            rc = int(res[0]) if len(res) >= 1 else 1
            out = str(res[1]) if len(res) >= 2 and res[1] is not None else ""
        else:
            rc = int(getattr(res, "returncode", 1))
            out = str(getattr(res, "stdout", "") or "")
    except Exception:
        return {}
    if rc != 0 or not out.strip():
        return {}
    cols = [c.strip() for c in out.strip().splitlines()[0].split(",")]
    if len(cols) < 10:
        return {}
    ps_raw = cols[5].upper()
    ps_v: int | None = None
    if ps_raw.startswith("P") and ps_raw[1:].isdigit():
        ps_v = int(ps_raw[1:])
    elif ps_raw.isdigit():
        ps_v = int(ps_raw)
    throttled, reason_txt = parse_throttle_reasons(cols[6])
    pw = _parse_nvidia_float(cols[1])
    w_cur = _parse_nvidia_float(cols[7])
    w_max = _parse_nvidia_float(cols[8])
    return {
        "available": True,
        "temp_c": _parse_nvidia_float(cols[0]),
        "power_w": round(pw, 2) if (pw is not None and pw > 0.0) else None,
        "clk_sm_mhz": _parse_nvidia_float(cols[2]),
        "clk_mem_mhz": _parse_nvidia_float(cols[3]),
        "clk_mem_max_mhz": _parse_nvidia_float(cols[4]),
        "pstate": ps_v,
        "thermal_throttled": throttled,
        "throttle_reasons": reason_txt,
        "pcie_link_width": int(round(w_cur)) if w_cur is not None else None,
        "pcie_link_width_max": int(round(w_max)) if w_max is not None else None,
        "vram_used_mib": _parse_nvidia_float(cols[9]),
    }


class TelemetrySampler:
    """Lightweight 50-100 ms background hardware telemetry sampler (NVML with nvidia-smi fallback)."""

    def __init__(
        self,
        interval_ms: float = 50.0,
        *,
        device_index: int = 0,
        cuda_selector: str | None = None,
        target_pid: int | None = None,
        proc_root: str | Path = "/proc",
        sample_fn: Callable[[], Mapping[str, Any]] | None = None,
        clock_fn: Callable[[], float] | None = None,
        lib_loader: Callable[[str], Any] | None = None,
        cmd_runner: Callable[..., Any] | None = None,
        max_samples: int = 20000,
    ) -> None:
        self.interval_ms = _clamp(_finite(interval_ms, 50.0), 10.0, 5000.0)
        self.device_index = int(device_index)
        env_sel = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
        self.cuda_selector = cuda_selector if cuda_selector is not None else (env_sel or None)
        self.target_pid = target_pid
        self.proc_root = Path(proc_root)
        self._sample_fn = sample_fn
        self._clock_fn = clock_fn or time.monotonic
        self._lib_loader = lib_loader
        self._cmd_runner = cmd_runner
        self._max_samples = max(16, int(max_samples))
        self._nvml: NvmlSampler | None = None
        self._amd_gpu: AmdGpuMetricsSampler | None = None
        self._lock = threading.Lock()
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0: float | None = None
        self._baseline_sys_swap_kb: int | None = None
        self._samples: list[dict[str, Any]] = []

    def __enter__(self) -> TelemetrySampler:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        _ = (exc_type, exc, tb)
        self.stop()

    @property
    def samples(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(s) for s in self._samples]

    def _collect_one(self) -> dict[str, Any]:
        now = float(self._clock_fn())
        if self._t0 is None:
            self._t0 = now
        t_ms = round(max(0.0, (now - self._t0) * 1000.0), 3)

        if self._sample_fn is not None:
            raw = dict(self._sample_fn() or {})
        else:
            raw = {}
            if self._nvml is not None and self._nvml.available:
                raw = self._nvml.sample(fallback_smi=False)
            if not raw.get("available"):
                sel: str | int = self.cuda_selector if self.cuda_selector else self.device_index
                raw = _query_nvidia_smi_snapshot(sel, cmd_runner=self._cmd_runner)
                if not raw.get("available"):
                    raw = sample_nvidia_gpu(
                        self.device_index,
                        cmd_runner=self._cmd_runner,
                        enable_nvml_pcie=False,
                    )
                if not raw.get("available") and self._amd_gpu is not None and self._amd_gpu.available:
                    raw = self._amd_gpu.sample()

        proc_sw = raw.get("process_vm_swap_kb")
        host_used = raw.get("host_swap_used_kb")
        host_delta = raw.get("host_swap_delta_kb")
        vm_swap = raw.get("vm_swap_kb")
        if self._sample_fn is None and (
            proc_sw is None or host_used is None or host_delta is None or vm_swap is None
        ):
            sw_info = _read_swap_breakdown(
                self.target_pid,
                proc_root=self.proc_root,
                baseline_sys_swap_kb=self._baseline_sys_swap_kb,
            )
            if proc_sw is None:
                proc_sw = sw_info["process_vm_swap_kb"]
            if host_used is None:
                host_used = sw_info["host_swap_used_kb"]
            if host_delta is None:
                host_delta = sw_info["host_swap_delta_kb"]
            if vm_swap is None:
                vm_swap = (
                    proc_sw
                    if (self.target_pid is not None and proc_sw is not None)
                    else (host_delta if host_delta is not None else (proc_sw if proc_sw is not None else 0))
                )
        elif vm_swap is None:
            vm_swap = proc_sw if proc_sw is not None else (host_delta if host_delta is not None else 0)

        tx_mbps = raw.get("pcie_tx_mbps")
        if tx_mbps is None and raw.get("pcie_tx_kbps") is not None:
            tx_mbps = round(float(raw["pcie_tx_kbps"]) * 8.0 / 1000.0, 3)
        rx_mbps = raw.get("pcie_rx_mbps")
        if rx_mbps is None and raw.get("pcie_rx_kbps") is not None:
            rx_mbps = round(float(raw["pcie_rx_kbps"]) * 8.0 / 1000.0, 3)

        throttled = bool(raw.get("thermal_throttled", False))
        reasons = _ascii_no_dashes(str(raw.get("throttle_reasons") or "None"))
        if reasons.lower() not in ("none", "") and not throttled:
            t_flag, reasons = parse_throttle_reasons(reasons)
            throttled = t_flag

        sample: dict[str, Any] = {
            "t_ms": float(raw["t_ms"]) if raw.get("t_ms") is not None else t_ms,
            "temp_c": raw.get("temp_c"),
            "power_w": raw.get("power_w"),
            "clk_sm_mhz": raw.get("clk_sm_mhz"),
            "clk_mem_mhz": raw.get("clk_mem_mhz"),
            "clk_mem_max_mhz": raw.get("clk_mem_max_mhz"),
            "pstate": raw.get("pstate"),
            "throttle_reasons": reasons,
            "thermal_throttled": throttled,
            "pcie_link_width": raw.get("pcie_link_width"),
            "pcie_link_width_max": raw.get("pcie_link_width_max"),
            "pcie_tx_mbps": tx_mbps,
            "pcie_rx_mbps": rx_mbps,
            "vram_used_mib": raw.get("vram_used_mib"),
            "vm_swap_kb": int(vm_swap),
            "process_vm_swap_kb": int(proc_sw) if proc_sw is not None else None,
            "host_swap_used_kb": int(host_used) if host_used is not None else None,
            "host_swap_delta_kb": int(host_delta) if host_delta is not None else None,
        }
        for amd_key in (
            "socket_power_w",
            "apu_power_w",
            "gfx_power_w",
            "all_core_power_w",
            "fclk_mhz",
            "socclk_mhz",
            "dram_read_gbps",
            "dram_write_gbps",
            "dram_total_gbps",
            "gfx_activity_pct",
            "throttle_delta",
        ):
            if raw.get(amd_key) is not None:
                sample[amd_key] = raw.get(amd_key)
        return sample

    def record_once(self) -> dict[str, Any]:
        """Collect and store one telemetry sample synchronously."""
        s = self._collect_one()
        with self._lock:
            if len(self._samples) < self._max_samples:
                self._samples.append(s)
        return s

    def _worker_loop(self) -> None:
        step_s = self.interval_ms / 1000.0
        while not self._stop_ev.wait(step_s):
            self.record_once()

    def start(self) -> None:
        """Open NVML (if available) and launch lightweight background sampling thread."""
        self.stop()
        self._stop_ev.clear()
        with self._lock:
            self._samples = []
        self._t0 = float(self._clock_fn())
        if self.target_pid is None and self._sample_fn is None:
            self._baseline_sys_swap_kb = _read_vm_swap_kb(None, proc_root=self.proc_root, baseline_sys_swap_kb=0)
        else:
            self._baseline_sys_swap_kb = None
        if self._sample_fn is None:
            self._nvml = NvmlSampler(
                device_index=self.device_index,
                cuda_selector=self.cuda_selector,
                lib_loader=self._lib_loader,
                cmd_runner=self._cmd_runner,
            )
            self._nvml.open()
            if not self._nvml.available and self._cmd_runner is None and self._lib_loader is None:
                cand_amd = AmdGpuMetricsSampler()
                if cand_amd.available:
                    self._amd_gpu = cand_amd
        self.record_once()
        self._thread = threading.Thread(target=self._worker_loop, name="rooflab-telemetry", daemon=True)
        self._thread.start()

    def stop(self) -> list[dict[str, Any]]:
        """Stop background thread, capture final sample if needed, close NVML, and return samples."""
        self._stop_ev.set()
        th = self._thread
        self._thread = None
        if th is not None and th.is_alive():
            th.join(timeout=1.5)
        if self._t0 is not None and not self._samples:
            self.record_once()
        if self._nvml is not None:
            self._nvml.close()
            self._nvml = None
        return self.samples


def _pearson_r(xs: Sequence[float | None], ys: Sequence[float]) -> float | None:
    pairs = [(float(x), float(y)) for x, y in zip(xs, ys) if x is not None and math.isfinite(float(x)) and math.isfinite(float(y))]
    if len(pairs) < 3:
        return None
    n = float(len(pairs))
    mx = sum(x for x, _ in pairs) / n
    my = sum(y for _, y in pairs) / n
    sxx = sum((x - mx) ** 2 for x, _ in pairs)
    syy = sum((y - my) ** 2 for _, y in pairs)
    if sxx <= 1e-12 or syy <= 1e-12:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in pairs)
    r = sxy / math.sqrt(sxx * syy)
    return round(_clamp(r, -1.0, 1.0), 4)


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float] | None:
    """Solve small k x k linear system via Gauss-Jordan elimination (pure stdlib)."""
    k = len(b)
    if k == 0:
        return []
    aug = [list(map(float, a[i])) + [float(b[i])] for i in range(k)]
    for col in range(k):
        piv = max(range(col, k), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1e-12:
            return None
        aug[col], aug[piv] = aug[piv], aug[col]
        div = aug[col][col]
        for j in range(col, k + 1):
            aug[col][j] /= div
        for r in range(k):
            if r == col:
                continue
            factor = aug[r][col]
            if factor != 0.0:
                for j in range(col, k + 1):
                    aug[r][j] -= factor * aug[col][j]
    return [aug[i][k] for i in range(k)]


def _ols_fit_covariates(
    ys: Sequence[float],
    clk_sm: Sequence[float | None],
    temp_c: Sequence[float | None],
    *,
    arm_labels: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Fit pooled within-arm (or global) OLS of latency on (clk_sm_mhz, temp_c) & adjust."""
    n = len(ys)
    valid_clk = [c for c in clk_sm if c is not None and math.isfinite(float(c))]
    valid_tmp = [t for t in temp_c if t is not None and math.isfinite(float(t))]
    ref_clk = sum(valid_clk) / len(valid_clk) if valid_clk else None
    ref_tmp = sum(valid_tmp) / len(valid_tmp) if valid_tmp else None

    use_clk = len(valid_clk) == n and (max(valid_clk) - min(valid_clk)) > 1e-6
    use_tmp = len(valid_tmp) == n and (max(valid_tmp) - min(valid_tmp)) > 1e-6

    # Demean within each arm when >=2 distinct arms exist so true intervention gain is preserved.
    # Never fall back to un-demeaned global OLS across arms (n=2 / 1-per-arm has 0 DoF and
    # attributes 100% of true intervention speedup to any tiny clock wiggle with R^2=1.0).
    arm_groups: dict[str, list[int]] = {}
    if arm_labels is not None and len(arm_labels) == n:
        for idx, lbl in enumerate(arm_labels):
            arm_groups.setdefault(str(lbl), []).append(idx)
    multi_arm = len(arm_groups) >= 2
    within_arm = multi_arm and all(len(idxs) >= 2 for idxs in arm_groups.values())
    can_fit_ols = within_arm if multi_arm else (n >= 4)
    eff_dof = (n - len(arm_groups)) if within_arm else (n - 1)

    def _demean(arr: Sequence[float]) -> list[float]:
        if not within_arm:
            m = sum(arr) / float(n)
            return [float(v) - m for v in arr]
        out = [0.0] * n
        for idxs in arm_groups.values():
            m = sum(arr[i] for i in idxs) / float(len(idxs))
            for i in idxs:
                out[i] = float(arr[i]) - m
        return out

    dy = _demean(ys) if (can_fit_ols and n >= 2) else [0.0] * n
    d_clk = _demean([float(c) for c in clk_sm]) if (can_fit_ols and use_clk) else [0.0] * n
    d_tmp = _demean([float(t) for t in temp_c]) if (can_fit_ols and use_tmp) else [0.0] * n

    if not can_fit_ols:
        use_clk = False
        use_tmp = False
    if use_clk and sum(v * v for v in d_clk) <= 1e-9:
        use_clk = False
    if use_tmp and sum(v * v for v in d_tmp) <= 1e-9:
        use_tmp = False

    slope_clk = 0.0
    slope_tmp = 0.0
    predictors: list[str] = []
    if use_clk and use_tmp and eff_dof >= 3:
        x1, x2 = d_clk, d_tmp
        a = [
            [sum(u * u for u in x1), sum(u * v for u, v in zip(x1, x2))],
            [sum(u * v for u, v in zip(x1, x2)), sum(v * v for v in x2)],
        ]
        b = [sum(u * y for u, y in zip(x1, dy)), sum(v * y for v, y in zip(x2, dy))]
        sol = _solve_linear_system(a, b)
        if sol is not None:
            slope_clk, slope_tmp = sol[0], sol[1]
            predictors = ["clk_sm_mhz", "temp_c"]
    if not predictors and use_clk and eff_dof >= 2:
        sxx = sum(u * u for u in d_clk)
        if sxx > 1e-9:
            slope_clk = sum(u * y for u, y in zip(d_clk, dy)) / sxx
            predictors = ["clk_sm_mhz"]
    elif not predictors and use_tmp and eff_dof >= 2:
        sxx = sum(u * u for u in d_tmp)
        if sxx > 1e-9:
            slope_tmp = sum(u * y for u, y in zip(d_tmp, dy)) / sxx
            predictors = ["temp_c"]

    ss_tot = sum(y * y for y in dy)
    ss_res = sum((dy[i] - slope_clk * d_clk[i] - slope_tmp * d_tmp[i]) ** 2 for i in range(n))
    r2 = round(_clamp(1.0 - (ss_res / ss_tot), 0.0, 1.0), 4) if (predictors and ss_tot > 1e-12) else 0.0

    adjusted: list[float] = []
    for i in range(n):
        adj = float(ys[i])
        if "clk_sm_mhz" in predictors and ref_clk is not None and clk_sm[i] is not None:
            adj -= slope_clk * (float(clk_sm[i]) - ref_clk)
        if "temp_c" in predictors and ref_tmp is not None and temp_c[i] is not None:
            adj -= slope_tmp * (float(temp_c[i]) - ref_tmp)
        adjusted.append(round(max(1e-6, adj), 3))

    def _cv_pct(vals: Sequence[float]) -> float:
        if len(vals) < 2:
            return 0.0
        m = sum(vals) / float(len(vals))
        if abs(m) < 1e-12:
            return 0.0
        sd = math.sqrt(sum((v - m) ** 2 for v in vals) / float(len(vals) - 1))
        return round((sd / abs(m)) * 100.0, 3)

    return {
        "predictors": predictors,
        "within_arm_ols": bool(within_arm),
        "slope_clk_sm_us_per_mhz": round(slope_clk, 5),
        "slope_temp_us_per_c": round(slope_tmp, 5),
        "r2_explained": r2,
        "ref_clk_sm_mhz": round(ref_clk, 2) if ref_clk is not None else None,
        "ref_temp_c": round(ref_tmp, 2) if ref_tmp is not None else None,
        "raw_cv_pct": _cv_pct(ys),
        "adjusted_cv_pct": _cv_pct(adjusted),
        "clock_adjusted_latencies_us": adjusted,
    }


def correlate_telemetry(
    iter_latencies_us: Sequence[float | Mapping[str, Any]],
    telemetry_samples: Sequence[Mapping[str, Any]],
    *,
    arm_labels: Sequence[str] | None = None,
    higher_is_better: bool = False,
    l2_cliff_mb: float | None = None,
    working_set_mb: float | None = None,
    vocab_d2h_pct_tpot: float | None = None,
    parametric_sweep: bool = False,
) -> dict[str, Any]:
    """Align sensor windows to iteration latencies, adjust covariates via OLS, and emit closed-loop advice."""
    latencies: list[float] = []
    windows: list[tuple[float, float] | None] = []
    parsed_arms: list[str] = []
    for item in iter_latencies_us:
        if isinstance(item, Mapping):
            val = _finite(item.get("latency_us", item.get("value", 0.0)), 0.0)
            ts = item.get("t_start_ms")
            te = item.get("t_end_ms")
            windows.append((float(ts), float(te)) if (ts is not None and te is not None) else None)
            if "arm" in item and item["arm"] is not None:
                parsed_arms.append(str(item["arm"]))
        else:
            val = _finite(item, 0.0)
            windows.append(None)
        if val <= 0.0:
            raise ValueError(f"All iteration values must be > 0, got {item!r}")
        latencies.append(val)

    n = len(latencies)
    if n == 0:
        raise ValueError("iter_latencies_us must be non-empty")

    eff_arms: list[str] | None = None
    if arm_labels is not None:
        if len(arm_labels) != n:
            raise ValueError("arm_labels length must match iter_latencies_us")
        eff_arms = [str(a).strip().lower() for a in arm_labels]
    elif len(parsed_arms) == n:
        eff_arms = [a.strip().lower() for a in parsed_arms]

    samples = sorted((dict(s) for s in telemetry_samples), key=lambda s: float(s.get("t_ms") or 0.0))

    def _compute_gain(vals: Sequence[float]) -> float | None:
        if eff_arms is not None and "off" in eff_arms and "on" in eff_arms:
            offs = [v for v, a in zip(vals, eff_arms) if a == "off"]
            ons = [v for v, a in zip(vals, eff_arms) if a == "on"]
            if offs and ons:
                m_off = sum(offs) / float(len(offs))
                m_on = sum(ons) / float(len(ons))
                if m_off > 0.0:
                    delta = ((m_on - m_off) / m_off) * 100.0 if higher_is_better else ((m_off - m_on) / m_off) * 100.0
                    return round(delta, 3)
        return None

    raw_gain = _compute_gain(latencies)
    if not samples:
        return {
            "available": False,
            "n_iterations": n,
            "n_samples": 0,
            "correlations": {},
            "ols_adjustment": None,
            "raw_gain_pct": raw_gain,
            "clock_adjusted_gain_pct": raw_gain,
            "confound_warning": False,
            "confound_reasons": [],
            "recommendations": [],
        }

    t_min = float(samples[0].get("t_ms") or 0.0)
    t_max = float(samples[-1].get("t_ms") or t_min)
    t_span = max(1e-6, t_max - t_min)

    aligned: list[dict[str, Any]] = []
    temp_series: list[float | None] = []
    clk_sm_series: list[float | None] = []
    clk_mem_series: list[float | None] = []
    power_series: list[float | None] = []
    thr_series: list[float] = []

    def _avg_field(bucket: Sequence[Mapping[str, Any]], key: str) -> float | None:
        vals = [float(s[key]) for s in bucket if s.get(key) is not None and math.isfinite(float(s[key]))]
        return round(sum(vals) / float(len(vals)), 3) if vals else None

    for idx in range(n):
        win = windows[idx]
        if win is not None:
            ws, we = win
        else:
            ws = t_min + (float(idx) / float(n)) * t_span
            we = t_min + (float(idx + 1) / float(n)) * t_span
        bucket = [
            s for s in samples
            if (ws <= float(s.get("t_ms") or 0.0) <= we) or (idx == n - 1 and float(s.get("t_ms") or 0.0) == t_max)
        ]
        if not bucket:
            mid = 0.5 * (ws + we)
            bucket = [min(samples, key=lambda s: abs(float(s.get("t_ms") or 0.0) - mid))]

        t_avg = _avg_field(bucket, "temp_c")
        sm_avg = _avg_field(bucket, "clk_sm_mhz")
        mem_avg = _avg_field(bucket, "clk_mem_mhz")
        pwr_avg = _avg_field(bucket, "power_w")
        thr_any = any(bool(s.get("thermal_throttled")) or str(s.get("throttle_reasons") or "None").lower() not in ("none", "") for s in bucket)

        temp_series.append(t_avg)
        clk_sm_series.append(sm_avg)
        clk_mem_series.append(mem_avg)
        power_series.append(pwr_avg)
        thr_series.append(1.0 if thr_any else 0.0)
        aligned.append({
            "iter": idx,
            "latency_us": round(latencies[idx], 3),
            "arm": eff_arms[idx] if eff_arms is not None else None,
            "temp_c": t_avg,
            "clk_sm_mhz": sm_avg,
            "clk_mem_mhz": mem_avg,
            "power_w": pwr_avg,
            "throttled": thr_any,
        })

    ols = _ols_fit_covariates(latencies, clk_sm_series, temp_series, arm_labels=eff_arms)
    adj_lats = ols["clock_adjusted_latencies_us"]
    adj_gain = _compute_gain(adj_lats)

    corrs = {
        "temp_c_r": _pearson_r(temp_series, latencies),
        "clk_sm_mhz_r": _pearson_r(clk_sm_series, latencies),
        "clk_mem_mhz_r": _pearson_r(clk_mem_series, latencies),
        "power_w_r": _pearson_r(power_series, latencies),
        "throttle_r": _pearson_r(thr_series, latencies),
    }

    # Exclude pre-warmup idle P-states (>= P4, e.g. P8 210/405 MHz) when active samples exist.
    active_samples = [
        s for s in samples
        if s.get("pstate") is None or int(s["pstate"]) <= 3
    ] or samples

    def _finite_floats(seq: Sequence[Mapping[str, Any]], key: str) -> list[float]:
        res_vals: list[float] = []
        for s in seq:
            v = s.get(key)
            if v is not None and not isinstance(v, bool):
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(fv):
                    res_vals.append(fv)
        return res_vals

    all_temps = _finite_floats(active_samples, "temp_c")
    all_clks = _finite_floats(active_samples, "clk_sm_mhz")
    all_mems = _finite_floats(active_samples, "clk_mem_mhz")
    all_mem_max = _finite_floats(active_samples, "clk_mem_max_mhz")
    all_pwrs = _finite_floats(active_samples, "power_w")
    all_proc_swaps = [int(s["process_vm_swap_kb"]) for s in samples if s.get("process_vm_swap_kb") is not None]
    all_host_swaps = [int(s["host_swap_used_kb"]) for s in samples if s.get("host_swap_used_kb") is not None]
    all_host_deltas = [int(s["host_swap_delta_kb"]) for s in samples if s.get("host_swap_delta_kb") is not None]
    all_swaps = [int(s["vm_swap_kb"]) for s in samples if s.get("vm_swap_kb") is not None]
    all_widths = [int(s["pcie_link_width"]) for s in samples if s.get("pcie_link_width") is not None]
    all_wmax = [int(s["pcie_link_width_max"]) for s in samples if s.get("pcie_link_width_max") is not None]
    all_pstates = [int(s["pstate"]) for s in active_samples if s.get("pstate") is not None]
    thr_events = [
        str(s.get("throttle_reasons"))
        for s in active_samples
        if bool(s.get("thermal_throttled")) or str(s.get("throttle_reasons") or "None").lower() not in ("none", "")
    ]

    # Measure downward SM clock sag after peak boost so idle->boost ramps never trigger false throttle alerts.
    if len(all_clks) >= 2:
        peak_idx = max(range(len(all_clks)), key=lambda i: all_clks[i])
        post_peak_min = min(all_clks[peak_idx:])
        clk_drop_pct = ((all_clks[peak_idx] - post_peak_min) / max(1.0, all_clks[peak_idx])) * 100.0
    else:
        clk_drop_pct = 0.0
    temp_rise_c = (max(all_temps) - min(all_temps)) if len(all_temps) >= 2 else 0.0
    max_corr = max((abs(float(v)) for v in corrs.values() if v is not None), default=0.0)

    confound_reasons: list[str] = []
    if thr_events:
        confound_reasons.append(f"Thermal/power throttling observed ({sorted(set(thr_events))[:3]}).")
    if clk_drop_pct >= 5.0 and max_corr >= 0.65:
        confound_reasons.append(f"SM clock sagged {clk_drop_pct:.1f}% correlating strongly with latency (|r|={max_corr:.2f}).")
    if temp_rise_c >= 8.0 and corrs["temp_c_r"] is not None and abs(corrs["temp_c_r"]) >= 0.65:
        confound_reasons.append(f"GPU temp rose +{temp_rise_c:.1f} C (r={corrs['temp_c_r']:+.2f}).")
    if not parametric_sweep and raw_gain is not None and adj_gain is not None:
        if abs(raw_gain - adj_gain) >= 1.5 and (ols["r2_explained"] >= 0.35 or clk_drop_pct >= 5.0):
            confound_reasons.append(
                f"Covariate adjustment shifts gain from {raw_gain:+.2f}% to {adj_gain:+.2f}% (R2={ols['r2_explained']:.2f})."
            )
    if not parametric_sweep and eff_arms is not None and "off" in eff_arms and "on" in eff_arms:
        off_clks = [c for c, a in zip(clk_sm_series, eff_arms) if a == "off" and c is not None]
        on_clks = [c for c, a in zip(clk_sm_series, eff_arms) if a == "on" and c is not None]
        if off_clks and on_clks:
            moff_c, mon_c = sum(off_clks) / len(off_clks), sum(on_clks) / len(on_clks)
            if abs(moff_c - mon_c) / max(1.0, max(moff_c, mon_c)) >= 0.05:
                confound_reasons.append(
                    f"Arm clock mismatch between OFF ({moff_c:.0f} MHz) and ON ({mon_c:.0f} MHz)."
                )
    confound_warning = len(confound_reasons) > 0

    recs: list[dict[str, str]] = []
    pcie_w = min(all_widths) if all_widths else None
    pcie_wmax = max(all_wmax) if all_wmax else None
    if (pcie_w is not None and pcie_w <= 4) or (pcie_w is not None and pcie_wmax is not None and pcie_w < pcie_wmax) or (vocab_d2h_pct_tpot is not None and vocab_d2h_pct_tpot > 3.0):
        recs.append({
            "code": "PCIE_DOWNSIZE_ENABLE_BS_ARGMAX",
            "signal": f"pcie_width=x{pcie_w or '?'}" + (f"/x{pcie_wmax}" if pcie_wmax else ""),
            "action": "Enable -bs (backend sampling) with 1-kernel GPU-Argmax to eliminate PCIe logits D2H copy.",
        })
    if all_mems and all_mem_max and min(all_mems) < 0.99 * max(all_mem_max):
        active_or_p2 = (not all_pstates) or any(p <= 2 for p in all_pstates)
        if active_or_p2 or (2 in all_pstates):
            recs.append({
                "code": "P2_MEM_CLOCK_CLAMP",
                "signal": f"clk_mem={min(all_mems):.0f}/{max(all_mem_max):.0f} MHz",
                "action": "Memory clock below P0 peak (CUDA Force P2 State); verify P0 under load.",
            })
    elif 2 in all_pstates:
        recs.append({
            "code": "P2_MEM_CLOCK_CLAMP",
            "signal": "pstate=P2",
            "action": "GPU entered P2 state; verify clocks.mem == clocks.max.mem.",
        })
    if thr_events or (clk_drop_pct >= 5.0 and all_pwrs and max(all_pwrs) > 0.0):
        recs.append({
            "code": "POWER_OR_THERMAL_THROTTLE",
            "signal": ", ".join(sorted(set(thr_events))[:2]) or f"clk_drop={clk_drop_pct:.1f}%",
            "action": "Power/thermal throttle detected; optimize Energy/Byte (uint4 packed loads, FMA fusion) and cut register spills.",
        })
    if l2_cliff_mb is not None and working_set_mb is not None and working_set_mb > l2_cliff_mb:
        recs.append({
            "code": "L2_CLIFF_SHRINK_TILE",
            "signal": f"ws={working_set_mb:.1f} MB > L2_cliff={l2_cliff_mb:.2f} MB",
            "action": "Working set exceeds L2 cliff; shrink K/N tile working set below L2 capacity.",
        })
    max_proc_swap = max(all_proc_swaps) if all_proc_swaps else None
    max_host_swap = max(all_host_swaps) if all_host_swaps else None
    max_host_delta = max(all_host_deltas) if all_host_deltas else None
    effective_swap = (
        max(max_proc_swap or 0, max_host_delta or 0)
        if (max_proc_swap is not None or max_host_delta is not None)
        else (max(all_swaps) if all_swaps else 0)
    )
    if effective_swap > 0:
        sig_parts = []
        if max_proc_swap is not None and max_proc_swap > 0:
            sig_parts.append(f"process_vm_swap_kb={max_proc_swap} kB")
        if max_host_delta is not None and max_host_delta > 0:
            sig_parts.append(f"host_swap_delta_kb={max_host_delta} kB")
        if not sig_parts and all_swaps:
            sig_parts.append(f"vm_swap_kb={max(all_swaps)} kB")
        recs.append({
            "code": "VMSWAP_NONZERO_CONTAMINATION",
            "signal": ", ".join(sig_parts),
            "action": "Non-zero swap invalidates run; reclaim RAM and restore VmSwap = 0.",
        })

    return {
        "available": True,
        "n_iterations": n,
        "n_samples": len(samples),
        "correlations": corrs,
        "ols_adjustment": ols,
        "raw_gain_pct": raw_gain,
        "clock_adjusted_gain_pct": adj_gain,
        "confound_warning": confound_warning,
        "confound_reasons": confound_reasons,
        "sensor_summary": {
            "temp_min_c": round(min(all_temps), 1) if all_temps else None,
            "temp_max_c": round(max(all_temps), 1) if all_temps else None,
            "power_max_w": round(max(all_pwrs), 1) if all_pwrs else None,
            "clk_sm_min_mhz": round(min(all_clks), 1) if all_clks else None,
            "clk_sm_max_mhz": round(max(all_clks), 1) if all_clks else None,
            "clk_mem_min_mhz": round(min(all_mems), 1) if all_mems else None,
            "clk_mem_max_mhz": round(max(all_mem_max), 1) if all_mem_max else None,
            "pcie_link_width": pcie_w,
            "pcie_link_width_max": pcie_wmax,
            "max_vm_swap_kb": max(all_swaps) if all_swaps else 0,
            "max_process_vm_swap_kb": max_proc_swap,
            "max_host_swap_used_kb": max_host_swap,
            "max_host_swap_delta_kb": max_host_delta,
            "throttled_sample_count": len(thr_events),
        },
        "recommendations": recs,
        "aligned_iterations": aligned,
    }


# ---------------------------------------------------------------------------
# 9. CLI Integration Entrypoints (`main_live`, `run_live_cli`)
# ---------------------------------------------------------------------------


def build_live_parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    """Configure an ArgumentParser for `rooflab live`."""
    ap = parser or argparse.ArgumentParser(
        prog="rooflab live",
        description="Realtime Physical Limits Visualizer (Terminal TUI & Offline Web SSE Dashboard).",
    )
    ap.add_argument(
        "--url",
        "--endpoint",
        dest="url",
        default=DEFAULT_ENDPOINT_URL,
        help=f"Inference engine http/https base URL (default: {DEFAULT_ENDPOINT_URL})",
    )
    ap.add_argument(
        "--demo",
        action="store_true",
        help="Run deterministic ThinkPad P52 gemma4-26b-mtp telemetry simulator (no hardware/server needed)",
    )
    ap.add_argument(
        "--web",
        action="store_true",
        help="Start offline dark-mode HTML5/Canvas/SSE dashboard server",
    )
    ap.add_argument(
        "--host",
        default=DEFAULT_WEB_HOST,
        help=f"Web server bind address for --web (default: {DEFAULT_WEB_HOST})",
    )
    ap.add_argument(
        "--port",
        type=int,
        default=DEFAULT_WEB_PORT,
        help=f"Web server port for --web (default: {DEFAULT_WEB_PORT})",
    )
    ap.add_argument(
        "--interval",
        type=float,
        default=DEFAULT_INTERVAL_S,
        help=f"Telemetry sampling interval in seconds (default: {DEFAULT_INTERVAL_S})",
    )
    ap.add_argument(
        "--once",
        action="store_true",
        help="Print one frame without clearing screen and exit",
    )
    ap.add_argument(
        "--json-stream",
        "--json",
        dest="json_stream",
        action="store_true",
        help="Emit NDJSON LiveFrame stream lines instead of ANSI TUI",
    )
    ap.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI color escape sequences in terminal TUI",
    )
    ap.add_argument(
        "--pid",
        type=int,
        default=None,
        help="Optional inference server PID for /proc/<pid>/status VmRSS/VmSwap tracking",
    )
    ap.add_argument(
        "--roof",
        type=float,
        default=None,
        help="Optional physical decode roof (tok/s) override",
    )
    ap.add_argument(
        "--width",
        type=int,
        default=72,
        help="TUI width in columns (default: 72)",
    )
    ap.add_argument(
        "--open",
        dest="open_browser",
        action="store_true",
        help="Attempt to open the default web browser when running with --web",
    )
    return ap


def run_live_cli(args: argparse.Namespace) -> int:
    """Execute `rooflab live` from parsed CLI arguments."""
    try:
        endpoint = validate_endpoint_url(str(getattr(args, "url", DEFAULT_ENDPOINT_URL)))
        interval_s = float(getattr(args, "interval", DEFAULT_INTERVAL_S))
        if not math.isfinite(interval_s) or interval_s <= 0.0:
            raise ValueError(f"--interval must be > 0, got {interval_s!r}")
        host = validate_bind_host(str(getattr(args, "host", DEFAULT_WEB_HOST)))
        port = validate_bind_port(int(getattr(args, "port", DEFAULT_WEB_PORT)), allow_ephemeral=False)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    demo = bool(getattr(args, "demo", False))
    if demo:
        sampler: DemoTelemetrySimulator | LiveTelemetryCollector = DemoTelemetrySimulator(
            endpoint_url=endpoint,
            interval_s=interval_s,
        )
    else:
        sampler = LiveTelemetryCollector(
            endpoint_url=endpoint,
            target_pid=getattr(args, "pid", None),
            roof_tok_s=getattr(args, "roof", None),
        )

    try:
        if bool(getattr(args, "web", False)):
            return run_live_web(
                sampler,
                host=host,
                port=port,
                interval_s=interval_s,
                open_browser=bool(getattr(args, "open_browser", False)),
            )

        return run_live_tui(
            sampler,
            interval_s=interval_s,
            once=bool(getattr(args, "once", False)),
            json_stream=bool(getattr(args, "json_stream", False)),
            no_color=bool(getattr(args, "no_color", False)),
            width=int(getattr(args, "width", 72)),
        )
    finally:
        if isinstance(sampler, LiveTelemetryCollector):
            sampler.close()


def main_live(argv: Sequence[str] | None = None) -> int:
    """Programmatic entrypoint for `rooflab live`."""
    parser = build_live_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return run_live_cli(args)


if __name__ == "__main__":
    raise SystemExit(main_live())
