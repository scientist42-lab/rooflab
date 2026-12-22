"""Universal OpenAI SSE Concurrency & Roofline Verdict Benchmark (`rooflab bench-api`).

Pure Python stdlib (`http.client` + `concurrent.futures.ThreadPoolExecutor`,
zero external dependencies). Benchmarks any OpenAI-compatible inference server
(`llama-server`, `vLLM`, `SGLang`, `Ollama`) across configurable concurrency
levels (`1, 2, 4, ...`), streaming SSE chunks to measure exact:
  - TTFT (p50 / p95 ms)
  - Per-stream decode throughput (t/s)
  - Aggregate system throughput (t/s)
  - Inter-token latency (ITL p50 / p95 ms)
  - Live VRAM / AMD GTT memory telemetry (`NvmlVramPoller` / AMD sysfs fallback)
  - Roofline Bottleneck Verdict (`MEMORY_BW_BOUND`, `COMPUTE_BOUND`,
    `KV_OR_GRAPH_CLIFF`, `DISPATCH_OR_HOST_BOUND`)

Renders a crisp pure-ASCII Glass-Box table (<= 78 cols) and strict JSON
(`allow_nan=False`).
"""

from __future__ import annotations

from collections import Counter
import concurrent.futures
import hashlib
import http.client
import ipaddress
import json
import math
import os
import queue
import re
import socket
import statistics
import threading
import time
import urllib.parse
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .contract_guard import validate_bench_contract

API_BENCH_SCHEMA_VERSION = "1.0.0"

_MAX_JSON_READ_BYTES = 2 * 1024 * 1024
_MAX_ERR_READ_BYTES = 4096
_MAX_SSE_BYTES = 16 * 1024 * 1024
_MAX_SSE_LINE_BYTES = 65536
_MAX_CONCURRENCY = 256
_MAX_CONCURRENCY_STEPS = 64
_MAX_ROUNDS = 100
_MAX_WARMUP = 32
_MAX_TOKENS_CAP = 16384
_MAX_PROMPTS_FILE_BYTES = 4 * 1024 * 1024
_MAX_CAPTURE_CHARS = 16384
_MAX_COLD_SALT_LEN = 64
_BURST_DELTA_MS = 2.0
_CARD_DIR_RE = re.compile(r"card[0-9]+")
_COLD_SALT_RE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")

DEFAULT_BENCH_PROMPTS: tuple[str, ...] = (
    "Explain how memory bandwidth limits single-stream transformer decoding and summarize three mitigation techniques in concise bullet points.",
    "Write a clean Python function that performs binary search on a sorted list and explain its time and space complexity.",
    "Summarize the trade-offs between discrete PCIe VRAM offloading and unified memory architectures for Mixture-of-Experts language models.",
    "List five engineering checks required before deploying a quantized language model into a latency-sensitive workstation router.",
)

ROOFLINE_VERDICTS: tuple[str, ...] = (
    "MEMORY_BW_BOUND",
    "COMPUTE_BOUND",
    "KV_OR_GRAPH_CLIFF",
    "DISPATCH_OR_HOST_BOUND",
)


@dataclass
class StreamSample:
    """Single completed SSE stream measurement."""

    ok: bool
    concurrency: int
    request_idx: int
    ttft_ms: float
    wall_ms: float
    output_tokens: int
    decode_tps: float
    itl_ms_samples: list[float] = field(default_factory=list)
    token_source: str = "usage.completion_tokens"
    error: str = ""
    step_cycle_ms_samples: list[float] = field(default_factory=list)
    speculative_burst_detected: bool = False
    server_predicted_ms_per_tok: float | None = None
    passes: int = 1
    server_prompt_ms_per_tok: float | None = None
    prompt_sha256: str = ""
    output_sha256: str = ""
    output_text: str = ""


@dataclass
class ConcurrencyLevelSummary:
    """Aggregated latency and throughput metrics for one concurrency level C."""

    concurrency: int
    requests_total: int
    requests_ok: int
    requests_failed: int
    level_wall_s: float
    total_output_tokens: int
    ttft_p50_ms: float
    ttft_p95_ms: float
    itl_p50_ms: float
    itl_p95_ms: float
    per_stream_decode_tps: float
    aggregate_tps: float
    scaling_vs_c1: float | None = None
    itl_p99_ms: float = 0.0
    step_cycle_p50_ms: float = 0.0
    step_cycle_p95_ms: float = 0.0
    speculative_burst_detected: bool = False
    server_predicted_ms_per_tok: float | None = None
    passes: int = 1


def coalesce_step_cycles_ms(itl_ms: Sequence[float], burst_threshold_ms: float = _BURST_DELTA_MS) -> list[float]:
    """Coalesce consecutive <2.0 ms speculative-burst chunk deltas into verify step-cycle latencies."""
    if not itl_ms:
        return []
    cycles: list[float] = []
    acc = 0.0
    for raw_dt in itl_ms:
        dt = max(0.0, float(raw_dt))
        acc += dt
        if dt >= burst_threshold_ms:
            cycles.append(round(acc, 3))
            acc = 0.0
    if acc > 0.0:
        if cycles:
            cycles[-1] = round(cycles[-1] + acc, 3)
        else:
            cycles.append(round(acc, 3))
    return cycles


def detect_speculative_burst(
    itl_ms: Sequence[float],
    *,
    burst_threshold_ms: float = _BURST_DELTA_MS,
) -> bool:
    """Detect bimodal speculative token bursts without a hardcoded tok/s ceiling.

    Separates genuine speculative bursts (fast intra-burst SSE delivery paired
    with periodic multi-ms verify pauses, even at >300 tok/s) from uniformly
    fast plain decode streams whose ITL distribution is unimodal.
    """
    vals = [max(0.0, float(x)) for x in itl_ms]
    if len(vals) < 3:
        return False
    mean_itl = statistics.mean(vals)
    if mean_itl <= 0.0:
        return False
    fast_thr = min(float(burst_threshold_ms), 0.5 * mean_itl)
    fast_deltas = [v for v in vals if v < fast_thr]
    slow_deltas = [v for v in vals if v >= float(burst_threshold_ms) or v >= 1.5 * mean_itl]
    if not fast_deltas or not slow_deltas:
        return False
    fast_frac = float(len(fast_deltas)) / float(len(vals))
    if fast_frac < 0.25:
        return False
    fast_med = statistics.median(fast_deltas)
    slow_med = statistics.median(slow_deltas)
    return bool(
        slow_med >= max(float(burst_threshold_ms), 3.0 * max(fast_med, 0.05))
        and slow_med >= 1.2 * mean_itl
    )


def load_prompts_file(path: str | Path) -> list[str]:
    """Load frozen benchmark prompts from a .json, .jsonl, or plain-text file (pure stdlib)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Prompts file not found: {p}")
    size = p.stat().st_size
    if size > _MAX_PROMPTS_FILE_BYTES:
        raise ValueError(f"Prompts file exceeds {_MAX_PROMPTS_FILE_BYTES}B cap: {size}B")
    raw_text = p.read_text(encoding="utf-8")
    suffix = p.suffix.lower()

    def _extract_item(item: Any, idx: int) -> str:
        if isinstance(item, str):
            val = item.strip()
        elif isinstance(item, dict):
            val = ""
            for key in ("prompt", "text", "content"):
                if isinstance(item.get(key), str) and item[key].strip():
                    val = item[key].strip()
                    break
        else:
            raise ValueError(f"Unsupported prompt entry at index {idx}: expected string or object")
        if not val:
            raise ValueError(f"Empty prompt entry at index {idx}")
        return val

    prompts: list[str] = []
    if suffix == ".json":
        obj = json.loads(raw_text)
        if isinstance(obj, dict) and isinstance(obj.get("prompts"), list):
            items = obj["prompts"]
        elif isinstance(obj, list):
            items = obj
        else:
            raise ValueError("JSON prompts file must be a list of strings/objects or {'prompts': [...]}")
        prompts = [_extract_item(it, i) for i, it in enumerate(items)]
    elif suffix == ".jsonl":
        for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            prompts.append(_extract_item(json.loads(stripped), line_no))
    else:
        for raw_line in raw_text.splitlines():
            stripped = raw_line.strip()
            if stripped:
                prompts.append(stripped)

    if not prompts:
        raise ValueError(f"Prompts file contained no non-empty prompts: {p}")
    return prompts


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    xs = sorted(float(v) for v in values)
    if len(xs) == 1:
        return xs[0]
    rank = max(0.0, min(1.0, float(pct) / 100.0)) * (len(xs) - 1)
    lo = int(math.floor(rank))
    hi = min(len(xs) - 1, lo + 1)
    frac = rank - lo
    return xs[lo] + (xs[hi] - xs[lo]) * frac


def _open_nvml_poller(device_index: int = 0) -> Any | None:
    try:
        from .test_runner import NvmlVramPoller

        poller = NvmlVramPoller(device_index=device_index)
        if poller.open():
            return poller
    except Exception:
        pass
    return None


def read_amd_sysfs_memory_mib(drm_sysfs_root: str | Path = "/sys/class/drm") -> dict[str, float] | None:
    """Read Linux amdgpu sysfs VRAM and GTT usage/totals (MiB) without subprocess forks."""
    root = Path(drm_sysfs_root)
    if not root.is_dir():
        return None
    mib = 1024.0 * 1024.0
    for card in sorted(root.iterdir()):
        if not card.is_dir() or not _CARD_DIR_RE.fullmatch(card.name):
            continue
        dev = card / "device"
        v_used_p = dev / "mem_info_vram_used"
        g_used_p = dev / "mem_info_gtt_used"
        if not (v_used_p.is_file() or g_used_p.is_file()):
            continue

        def _read_mib(p: Path) -> float | None:
            if not p.is_file():
                return None
            try:
                return round(float(int(p.read_text(encoding="utf-8").strip())) / mib, 2)
            except Exception:
                return None

        v_used = _read_mib(v_used_p)
        v_tot = _read_mib(dev / "mem_info_vram_total")
        g_used = _read_mib(g_used_p)
        g_tot = _read_mib(dev / "mem_info_gtt_total")
        if v_used is None and g_used is None:
            continue
        is_unified = g_tot is not None and (v_tot or 0.0) < g_tot
        if is_unified:
            used_eff = (v_used or 0.0) + (g_used or 0.0)
            tot_eff = (v_tot or 0.0) + (g_tot or 0.0)
        else:
            used_eff = v_used if v_used is not None else (g_used or 0.0)
            tot_eff = v_tot if v_tot is not None else (g_tot or 0.0)
        free_eff = max(0.0, tot_eff - used_eff) if tot_eff > 0.0 else 0.0
        return {
            "vram_used_mib": float(v_used or 0.0),
            "vram_total_mib": float(v_tot or 0.0),
            "gtt_used_mib": float(g_used or 0.0),
            "gtt_total_mib": float(g_tot or 0.0),
            "used_mib": round(used_eff, 2),
            "free_mib": round(free_eff, 2),
        }
    return None


def _read_proc_self_vm_swap_kb() -> int:
    """Read current process VmSwap in kB from /proc/self/status (0 if unavailable)."""
    status_p = Path("/proc/self/status")
    if not status_p.is_file():
        return 0
    try:
        for line in status_p.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("VmSwap:"):
                parts = line.split()
                if len(parts) >= 2:
                    return max(0, int(parts[1]))
    except (OSError, ValueError):
        pass
    return 0


class _MemorySampler:
    """Background 50 ms NVML C-API / AMD sysfs VRAM & GTT sampler (zero fork)."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        poll_interval_ms: int = 50,
        device_index: int = 0,
        drm_sysfs_root: str | Path = "/sys/class/drm",
    ) -> None:
        self.enabled = bool(enabled)
        self.poll_interval_s = max(0.025, float(poll_interval_ms) / 1000.0)
        self.device_index = int(device_index)
        self.drm_sysfs_root = Path(drm_sysfs_root)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._nvml: Any | None = None
        self.source: str = "disabled"
        self.samples: int = 0
        self.peak_vram_mib: float | None = None
        self.min_free_vram_mib: float | None = None
        self.peak_gtt_mib: float | None = None
        self.vm_swap_kb: int = 0

    def start(self) -> None:
        self.vm_swap_kb = max(self.vm_swap_kb, _read_proc_self_vm_swap_kb())
        if not self.enabled:
            return
        self._nvml = _open_nvml_poller(self.device_index)
        if self._nvml is not None:
            self.source = "nvml_capi"
        elif read_amd_sysfs_memory_mib(self.drm_sysfs_root) is not None:
            self.source = "amd_sysfs"
        else:
            self.source = "unavailable"
            return
        self._sample_once()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _sample_once(self) -> None:
        self.vm_swap_kb = max(self.vm_swap_kb, _read_proc_self_vm_swap_kb())
        if self.source == "nvml_capi" and self._nvml is not None:
            used, free = self._nvml.sample_vram_mib()
            if used is not None:
                self.samples += 1
                self.peak_vram_mib = used if self.peak_vram_mib is None else max(self.peak_vram_mib, used)
            if free is not None:
                self.min_free_vram_mib = free if self.min_free_vram_mib is None else min(self.min_free_vram_mib, free)
        elif self.source == "amd_sysfs":
            snap = read_amd_sysfs_memory_mib(self.drm_sysfs_root)
            if snap is not None:
                self.samples += 1
                v_u = snap["vram_used_mib"]
                g_u = snap["gtt_used_mib"]
                free = snap["free_mib"]
                self.peak_vram_mib = v_u if self.peak_vram_mib is None else max(self.peak_vram_mib, v_u)
                self.peak_gtt_mib = g_u if self.peak_gtt_mib is None else max(self.peak_gtt_mib, g_u)
                if snap["vram_total_mib"] > 0.0 or snap["gtt_total_mib"] > 0.0:
                    self.min_free_vram_mib = free if self.min_free_vram_mib is None else min(self.min_free_vram_mib, free)

    def _loop(self) -> None:
        while not self._stop.wait(self.poll_interval_s):
            self._sample_once()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._nvml is not None:
            try:
                self._nvml.close()
            except Exception:
                pass
            self._nvml = None
        self.vm_swap_kb = max(self.vm_swap_kb, _read_proc_self_vm_swap_kb())
        return {
            "poller_source": self.source,
            "samples": self.samples,
            "peak_vram_mib": round(self.peak_vram_mib, 2) if self.peak_vram_mib is not None else None,
            "min_free_vram_mib": round(self.min_free_vram_mib, 2) if self.min_free_vram_mib is not None else None,
            "peak_gtt_mib": round(self.peak_gtt_mib, 2) if self.peak_gtt_mib is not None else None,
            "vm_swap_kb": int(self.vm_swap_kb),
        }


def _is_loopback_host(host: str) -> bool:
    h = host.strip().lower().rstrip(".")
    if h in ("localhost", "localhost.localdomain"):
        return True
    try:
        ip = ipaddress.ip_address(h)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return bool(ip.ipv4_mapped.is_loopback)
    return bool(ip.is_loopback)


def _parse_endpoint(url: str) -> tuple[str, str, int, str]:
    raw_input = str(url)
    if re.search(r"[\x00-\x1f\x7f]", raw_input):
        raise ValueError("Endpoint URL must not contain ASCII control characters")
    raw = raw_input.strip().rstrip("/")
    if not raw:
        raise ValueError("Endpoint URL must not be empty")
    if "://" in raw:
        scheme_part = raw.split("://", 1)[0].lower()
        if scheme_part not in ("http", "https"):
            raise ValueError(f"Unsupported endpoint URL scheme {scheme_part!r}; expected http:// or https://")
    elif re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:(?!\d+(?:/|$))", raw):
        raise ValueError(f"Unsupported endpoint URL scheme in {url!r}; expected http:// or https://")
    else:
        raw = "http://" + raw

    parsed = urllib.parse.urlparse(raw)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"Unsupported endpoint URL scheme {scheme!r}")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("Endpoint URL must not contain embedded user credentials")
    host = parsed.hostname
    if not host or not host.strip() or any(ch.isspace() for ch in host):
        raise ValueError(f"Endpoint URL requires a valid non-empty hostname: {url!r}")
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
    if base_path.endswith("/chat/completions"):
        base_path = base_path[: -len("/chat/completions")]
    return scheme, host, port, base_path


def _validate_api_key(
    scheme: str,
    host: str,
    api_key: str | None,
    *,
    allow_insecure_http: bool = False,
) -> None:
    if api_key is None:
        return
    if re.search(r"[\x00-\x1f\x7f]", api_key):
        raise ValueError("api_key must not contain ASCII control characters (CR/LF/NUL)")
    if api_key and scheme == "http" and not _is_loopback_host(host) and not allow_insecure_http:
        raise ValueError(
            f"Refusing to send api_key over cleartext http:// to non-loopback host {host!r}; "
            "use https:// or pass allow_insecure_http=True"
        )


def _make_connection(scheme: str, host: str, port: int, timeout: float) -> http.client.HTTPConnection:
    if scheme == "https":
        return http.client.HTTPSConnection(host, port, timeout=timeout)
    return http.client.HTTPConnection(host, port, timeout=timeout)


class _KeepAliveClient:
    """Single-worker persistent HTTP/HTTPS Keep-Alive connection with safe 1-retry reconnect."""

    def __init__(self, scheme: str, host: str, port: int, timeout: float) -> None:
        self.scheme = scheme
        self.host = host
        self.port = port
        self.timeout = timeout
        self._conn: http.client.HTTPConnection | None = None
        self.connect_count: int = 0
        self.request_count: int = 0

    def ensure_conn(self) -> http.client.HTTPConnection:
        if self._conn is None:
            conn = _make_connection(self.scheme, self.host, self.port, self.timeout)
            try:
                conn.connect()
            except Exception:
                try:
                    conn.close()
                except Exception:
                    pass
                raise
            if getattr(conn, "sock", None) is not None:
                try:
                    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass
            self._conn = conn
            self.connect_count += 1
        elif getattr(self._conn, "sock", None) is not None:
            try:
                self._conn.sock.settimeout(self.timeout)
            except OSError:
                pass
        return self._conn

    def request_and_getresponse(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
        req_headers = dict(headers or {})
        req_headers.setdefault("Connection", "keep-alive")
        transient = (
            http.client.RemoteDisconnected,
            http.client.BadStatusLine,
            http.client.CannotSendRequest,
            BrokenPipeError,
            ConnectionResetError,
        )
        for attempt in range(2):
            conn = self.ensure_conn()
            try:
                conn.request(method, path, body=body, headers=req_headers)
                resp = conn.getresponse()
                self.request_count += 1
                return conn, resp
            except transient:
                self.close()
                if attempt == 1:
                    raise
        raise RuntimeError("unreachable")  # pragma: no cover

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None


def _auto_detect_model(
    url: str,
    api_key: str | None,
    timeout: float = 10.0,
    *,
    allow_insecure_http: bool = False,
    client: _KeepAliveClient | None = None,
) -> str:
    scheme, host, port, base_path = _parse_endpoint(url)
    _validate_api_key(scheme, host, api_key, allow_insecure_http=allow_insecure_http)
    headers = {"Accept": "application/json", "Connection": "keep-alive"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    own_client = client is None
    ka = client if client is not None else _KeepAliveClient(scheme, host, port, timeout)
    try:
        _conn, resp = ka.request_and_getresponse("GET", f"{base_path}/models", headers=headers)
        body = resp.read(_MAX_JSON_READ_BYTES + 1)
        if len(body) > _MAX_JSON_READ_BYTES:
            ka.close()
            return "default"
        if getattr(resp, "will_close", True) or not resp.isclosed():
            ka.close()
        if resp.status == 200:
            data = json.loads(body.decode("utf-8")).get("data")
            if isinstance(data, list) and data:
                mid = data[0].get("id")
                if isinstance(mid, str) and mid.strip():
                    return mid.strip()
    except Exception:
        ka.close()
    finally:
        if own_client:
            ka.close()
    return "default"


def _run_one_sse_request(
    *,
    url: str,
    model: str,
    prompt: str,
    concurrency: int,
    request_idx: int,
    max_tokens: int,
    temperature: float,
    seed: int,
    timeout: float,
    api_key: str | None,
    include_stream_options: bool = True,
    allow_insecure_http: bool = False,
    client: _KeepAliveClient | None = None,
    record_outputs: bool = False,
) -> StreamSample:
    scheme, host, port, base_path = _parse_endpoint(url)
    _validate_api_key(scheme, host, api_key, allow_insecure_http=allow_insecure_http)
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "seed": int(seed),
        "stream": True,
    }
    if include_stream_options:
        payload["stream_options"] = {"include_usage": True}

    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream, application/json",
        "Connection": "keep-alive",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    body_bytes = json.dumps(payload).encode("utf-8")
    own_client = client is None
    ka = client if client is not None else _KeepAliveClient(scheme, host, port, timeout)

    t0 = time.perf_counter()
    deadline = t0 + max(0.05, float(timeout))
    chunk_times: list[float] = []
    prompt_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    out_hasher = hashlib.sha256()
    captured_parts: list[str] = []
    captured_chars = 0
    usage_completion_tokens: int | None = None
    timings_predicted_n: int | None = None
    server_predicted_ms_per_tok: float | None = None
    server_prompt_ms_per_tok: float | None = None

    def _record_piece(piece: str) -> None:
        nonlocal captured_chars
        out_hasher.update(piece.encode("utf-8"))
        if record_outputs and captured_chars < _MAX_CAPTURE_CHARS:
            rem = _MAX_CAPTURE_CHARS - captured_chars
            chunk = piece[:rem]
            captured_parts.append(chunk)
            captured_chars += len(chunk)

    def _capture_timings(timings_obj: Any) -> None:
        nonlocal timings_predicted_n, server_predicted_ms_per_tok, server_prompt_ms_per_tok
        if not isinstance(timings_obj, dict):
            return
        pn = timings_obj.get("predicted_n")
        if isinstance(pn, int) and not isinstance(pn, bool):
            timings_predicted_n = int(pn)
        pms = timings_obj.get("predicted_per_token_ms")
        if isinstance(pms, (int, float)) and not isinstance(pms, bool) and math.isfinite(float(pms)):
            server_predicted_ms_per_tok = float(pms)
        prms = timings_obj.get("prompt_per_token_ms")
        if isinstance(prms, (int, float)) and not isinstance(prms, bool) and math.isfinite(float(prms)):
            server_prompt_ms_per_tok = float(prms)

    try:
        conn, resp = ka.request_and_getresponse(
            "POST",
            f"{base_path}/chat/completions",
            body=body_bytes,
            headers=headers,
        )
        if resp.status == 400 and include_stream_options:
            resp.read(_MAX_ERR_READ_BYTES)
            if getattr(resp, "will_close", True) or not resp.isclosed():
                ka.close()
            rem_timeout = max(0.05, deadline - time.perf_counter())
            return _run_one_sse_request(
                url=url,
                model=model,
                prompt=prompt,
                concurrency=concurrency,
                request_idx=request_idx,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed,
                timeout=rem_timeout,
                api_key=api_key,
                include_stream_options=False,
                allow_insecure_http=allow_insecure_http,
                client=ka,
                record_outputs=record_outputs,
            )
        if resp.status != 200:
            err_msg = resp.read(_MAX_ERR_READ_BYTES).decode("utf-8", errors="replace")[:300]
            if getattr(resp, "will_close", True) or not resp.isclosed():
                ka.close()
            return StreamSample(
                ok=False,
                concurrency=concurrency,
                request_idx=request_idx,
                ttft_ms=0.0,
                wall_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                output_tokens=0,
                decode_tps=0.0,
                error=f"HTTP {resp.status}: {err_msg}",
                prompt_sha256=prompt_sha256,
            )

        ctype = (resp.getheader("Content-Type") or "").lower()
        if "application/json" in ctype and "event-stream" not in ctype:
            raw_bytes = resp.read(_MAX_JSON_READ_BYTES + 1)
            if len(raw_bytes) > _MAX_JSON_READ_BYTES:
                raise ValueError(f"JSON response exceeded {_MAX_JSON_READ_BYTES}B cap")
            raw_json = json.loads(raw_bytes.decode("utf-8"))
            t_end = time.perf_counter()
            chunk_times.append(t_end)
            j_choices = raw_json.get("choices") or []
            if j_choices and isinstance(j_choices[0], dict):
                msg_obj = j_choices[0].get("message") or {}
                if isinstance(msg_obj, dict):
                    j_piece = msg_obj.get("content")
                    if j_piece is None:
                        j_piece = msg_obj.get("reasoning_content")
                    if isinstance(j_piece, str) and j_piece:
                        _record_piece(j_piece)
            usage = raw_json.get("usage") or {}
            if isinstance(usage.get("completion_tokens"), int):
                usage_completion_tokens = int(usage["completion_tokens"])
            _capture_timings(raw_json.get("timings"))
            if getattr(resp, "will_close", True) or not resp.isclosed():
                ka.close()
        else:
            total_bytes = 0
            events_seen = 0
            max_events = max(1024, int(max_tokens) * 16)
            saw_done = False
            while True:
                remaining = deadline - time.perf_counter()
                if remaining <= 0.0:
                    raise TimeoutError(f"SSE stream exceeded overall wall-clock deadline ({timeout}s)")
                if getattr(conn, "sock", None) is not None:
                    try:
                        conn.sock.settimeout(remaining)
                    except OSError:
                        pass
                raw_line = resp.readline(_MAX_SSE_LINE_BYTES)
                if not raw_line:
                    break
                total_bytes += len(raw_line)
                if total_bytes > _MAX_SSE_BYTES:
                    raise ValueError(f"SSE stream exceeded {_MAX_SSE_BYTES}B cap")
                if len(raw_line) >= _MAX_SSE_LINE_BYTES and not raw_line.endswith(b"\n"):
                    raise ValueError(f"SSE line exceeded {_MAX_SSE_LINE_BYTES}B cap")
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    saw_done = True
                    break
                events_seen += 1
                if events_seen > max_events:
                    raise ValueError(f"SSE event count exceeded cap ({max_events})")
                try:
                    ev = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                choices = ev.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    piece = delta.get("content")
                    if piece is None:
                        piece = delta.get("reasoning_content")
                    if isinstance(piece, str) and piece:
                        chunk_times.append(time.perf_counter())
                        _record_piece(piece)

                usage = ev.get("usage")
                if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
                    usage_completion_tokens = int(usage["completion_tokens"])

                _capture_timings(ev.get("timings"))
            t_end = time.perf_counter()
            if getattr(resp, "will_close", True):
                ka.close()
            elif saw_done and not resp.isclosed():
                while not resp.isclosed():
                    rem = deadline - time.perf_counter()
                    if rem <= 0.0:
                        ka.close()
                        break
                    if getattr(conn, "sock", None) is not None:
                        try:
                            conn.sock.settimeout(min(0.25, rem))
                        except OSError:
                            pass
                    tail_chunk = resp.read(4096)
                    if not tail_chunk:
                        break
                    total_bytes += len(tail_chunk)
                    if total_bytes > _MAX_SSE_BYTES:
                        ka.close()
                        break
                if not resp.isclosed():
                    ka.close()
            elif not resp.isclosed():
                ka.close()
    except Exception as exc:
        ka.close()
        return StreamSample(
            ok=False,
            concurrency=concurrency,
            request_idx=request_idx,
            ttft_ms=0.0,
            wall_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            output_tokens=0,
            decode_tps=0.0,
            error=f"{type(exc).__name__}: {exc}",
            prompt_sha256=prompt_sha256,
        )
    finally:
        if own_client:
            ka.close()

    wall_s = max(t_end - t0, 1e-9)
    t_first = chunk_times[0] if chunk_times else t_end
    ttft_ms = max(0.0, (t_first - t0) * 1000.0)
    decode_s = max(0.0, t_end - t_first)

    if usage_completion_tokens is not None:
        out_tokens = usage_completion_tokens
        token_source = "usage.completion_tokens"
    elif timings_predicted_n is not None:
        out_tokens = timings_predicted_n
        token_source = "timings.predicted_n"
    else:
        out_tokens = len(chunk_times)
        token_source = "sse_chunks_est"

    itl_ms: list[float] = []
    if len(chunk_times) >= 2:
        for i in range(1, len(chunk_times)):
            itl_ms.append(max(0.0, (chunk_times[i] - chunk_times[i - 1]) * 1000.0))
    elif out_tokens > 1 and decode_s > 0.0:
        itl_ms.append((decode_s * 1000.0) / float(out_tokens - 1))

    if out_tokens > 1 and decode_s > 1e-6:
        decode_tps = (out_tokens - 1) / decode_s
    elif out_tokens > 0:
        decode_tps = out_tokens / wall_s
    else:
        decode_tps = 0.0

    step_cycles = coalesce_step_cycles_ms(itl_ms)
    spec_burst = detect_speculative_burst(itl_ms)
    output_sha256 = out_hasher.hexdigest()
    output_text = "".join(captured_parts) if record_outputs else ""

    contract = validate_bench_contract(output_tokens=int(out_tokens))
    if not contract["passed"]:
        return StreamSample(
            ok=False,
            concurrency=concurrency,
            request_idx=request_idx,
            ttft_ms=round(ttft_ms, 3),
            wall_ms=round(wall_s * 1000.0, 3),
            output_tokens=int(out_tokens),
            decode_tps=0.0,
            token_source=token_source,
            error="EMPTY_OUTPUT_ZERO_TOKENS",
            prompt_sha256=prompt_sha256,
            output_sha256=output_sha256,
            output_text=output_text,
        )

    return StreamSample(
        ok=True,
        concurrency=concurrency,
        request_idx=request_idx,
        ttft_ms=round(ttft_ms, 3),
        wall_ms=round(wall_s * 1000.0, 3),
        output_tokens=int(out_tokens),
        decode_tps=round(decode_tps, 3),
        itl_ms_samples=[round(x, 3) for x in itl_ms],
        token_source=token_source,
        step_cycle_ms_samples=step_cycles,
        speculative_burst_detected=spec_burst,
        server_predicted_ms_per_tok=round(server_predicted_ms_per_tok, 3)
        if server_predicted_ms_per_tok is not None
        else None,
        server_prompt_ms_per_tok=round(server_prompt_ms_per_tok, 3)
        if server_prompt_ms_per_tok is not None
        else None,
        prompt_sha256=prompt_sha256,
        output_sha256=output_sha256,
        output_text=output_text,
    )


def classify_roofline_verdict(
    levels: Sequence[ConcurrencyLevelSummary],
    memory: dict[str, Any],
    *,
    graph_vram_floor_mib: float = 144.0,
) -> dict[str, Any]:
    """Classify concurrency sweep behavior into one of the 4 Roofline Bottleneck Verdicts."""
    valid = [lv for lv in levels if lv.requests_ok > 0]
    if not valid:
        return {
            "verdict": "DISPATCH_OR_HOST_BOUND",
            "reason": "No completed SSE streams; endpoint unreachable or timed out.",
            "scaling_ratio": None,
            "itl_p95_to_p50": None,
            "ttft_ratio": None,
            "min_free_vram_mib": memory.get("min_free_vram_mib"),
        }

    ordered = sorted(valid, key=lambda x: x.concurrency)
    c_lo = ordered[0]
    c_hi = ordered[-1]

    min_free = memory.get("min_free_vram_mib")
    scaling_ratio = (
        round(c_hi.aggregate_tps / max(1e-6, c_lo.aggregate_tps), 3)
        if len(ordered) >= 2 and c_lo.aggregate_tps > 0.0
        else None
    )
    ttft_ratio = (
        round(c_hi.ttft_p95_ms / max(1e-6, c_lo.ttft_p50_ms), 3)
        if len(ordered) >= 2 and c_lo.ttft_p50_ms > 0.0
        else None
    )
    use_step_cycle = bool(c_lo.speculative_burst_detected and c_lo.step_cycle_p50_ms > 0.0)
    effective_lo_p50 = c_lo.step_cycle_p50_ms if use_step_cycle else c_lo.itl_p50_ms
    effective_lo_p95 = c_lo.step_cycle_p95_ms if use_step_cycle else c_lo.itl_p95_ms
    effective_hi_p95 = (
        c_hi.step_cycle_p95_ms
        if (c_hi.speculative_burst_detected and c_hi.step_cycle_p95_ms > 0.0)
        else c_hi.itl_p95_ms
    )
    itl_jitter = (
        round(effective_lo_p95 / max(1e-6, effective_lo_p50), 3)
        if effective_lo_p50 > 0.0
        else 1.0
    )

    # 1. KV / CUDA-Graph VRAM cliff check
    if min_free is not None and float(min_free) < float(graph_vram_floor_mib):
        return {
            "verdict": "KV_OR_GRAPH_CLIFF",
            "reason": (
                f"Free VRAM/GTT dipped to {float(min_free):.1f} MiB "
                f"(< {graph_vram_floor_mib:.0f} MiB graph safety floor); trim KV/cache budget."
            ),
            "scaling_ratio": scaling_ratio,
            "itl_p95_to_p50": itl_jitter,
            "ttft_ratio": ttft_ratio,
            "min_free_vram_mib": min_free,
        }
    if (
        len(ordered) >= 2
        and c_hi.concurrency > c_lo.concurrency
        and (
            (scaling_ratio is not None and scaling_ratio < 0.85)
            or (ttft_ratio is not None and ttft_ratio > 4.0 and effective_hi_p95 > 1.8 * max(1.0, effective_lo_p95))
        )
    ):
        return {
            "verdict": "KV_OR_GRAPH_CLIFF",
            "reason": (
                f"Concurrency C={c_hi.concurrency} collapsed throughput/latency "
                f"(agg scale={scaling_ratio}, TTFT ratio={ttft_ratio}); KV paging or graph skip cliff."
            ),
            "scaling_ratio": scaling_ratio,
            "itl_p95_to_p50": itl_jitter,
            "ttft_ratio": ttft_ratio,
            "min_free_vram_mib": min_free,
        }

    # 2. Dispatch / host-overhead bound (severe ITL tail spikes or host launch floor)
    if itl_jitter > 2.2 and (scaling_ratio is None or scaling_ratio < 1.35):
        metric_lbl = "step-cycle" if use_step_cycle else "ITL"
        return {
            "verdict": "DISPATCH_OR_HOST_BOUND",
            "reason": (
                f"High C={c_lo.concurrency} {metric_lbl} tail jitter (p95/p50={itl_jitter:.2f}x) "
                "indicates host scheduling, sampling, or kernel launch overhead."
            ),
            "scaling_ratio": scaling_ratio,
            "itl_p95_to_p50": itl_jitter,
            "ttft_ratio": ttft_ratio,
            "min_free_vram_mib": min_free,
        }

    # 3. Multi-stream concurrency scaling separates MEMORY_BW_BOUND vs COMPUTE_BOUND
    if len(ordered) >= 2 and c_hi.concurrency > c_lo.concurrency and scaling_ratio is not None:
        if scaling_ratio >= 1.25:
            return {
                "verdict": "MEMORY_BW_BOUND",
                "reason": (
                    f"Aggregate throughput scaled {scaling_ratio:.2f}x from C={c_lo.concurrency} "
                    f"to C={c_hi.concurrency}: weight reads amortize cleanly across streams."
                ),
                "scaling_ratio": scaling_ratio,
                "itl_p95_to_p50": itl_jitter,
                "ttft_ratio": ttft_ratio,
                "min_free_vram_mib": min_free,
            }
        return {
            "verdict": "COMPUTE_BOUND",
            "reason": (
                f"Aggregate throughput saturated at {scaling_ratio:.2f}x across "
                f"C={c_lo.concurrency}..{c_hi.concurrency} with steady ITL (p95/p50={itl_jitter:.2f}x): "
                "compute/slot-serialized ceiling reached."
            ),
            "scaling_ratio": scaling_ratio,
            "itl_p95_to_p50": itl_jitter,
            "ttft_ratio": ttft_ratio,
            "min_free_vram_mib": min_free,
        }

    # Single-concurrency clean steady stream defaults to MEMORY_BW_BOUND
    return {
        "verdict": "MEMORY_BW_BOUND",
        "reason": (
            f"Steady C={c_lo.concurrency} decode stream (ITL p95/p50={itl_jitter:.2f}x, "
            "no VRAM cliff); pass --concurrency 1,2,4 to confirm batch scaling."
        ),
        "scaling_ratio": scaling_ratio,
        "itl_p95_to_p50": itl_jitter,
        "ttft_ratio": ttft_ratio,
        "min_free_vram_mib": min_free,
    }


def _bound_int(name: str, val: Any, lo: int, hi: int) -> int:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}], got bool")
    try:
        iv = int(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}], got {val!r}") from exc
    if iv < lo or iv > hi:
        raise ValueError(f"{name}={iv} out of bounds [{lo}, {hi}]")
    return iv


def run_api_bench(
    url: str = "http://127.0.0.1:8081/v1",
    *,
    model: str | None = None,
    concurrency: Sequence[int] = (1, 2, 4),
    rounds: int = 1,
    warmup: int = 1,
    max_tokens: int = 128,
    temperature: float = 0.0,
    seed: int = 42,
    timeout: float = 120.0,
    api_key: str | None = None,
    prompts: Sequence[str] = DEFAULT_BENCH_PROMPTS,
    poll_memory: bool = True,
    poll_interval_ms: int = 50,
    device_index: int = 0,
    drm_sysfs_root: str | Path = "/sys/class/drm",
    graph_vram_floor_mib: float = 144.0,
    allow_insecure_http: bool = False,
    cache_mode: str = "cold",
    cold_salt: str | None = None,
    record_outputs: bool = False,
    prompt_queue: bool = False,
) -> dict[str, Any]:
    """Run an OpenAI-compatible SSE concurrency sweep with live memory polling and Roofline verdict."""
    scheme, host, port, _base_path = _parse_endpoint(url)
    _validate_api_key(scheme, host, api_key, allow_insecure_http=allow_insecure_http)

    cache_mode_norm = str(cache_mode).strip().lower()
    if cache_mode_norm not in ("cold", "cold-frozen", "warm"):
        raise ValueError(f"cache_mode must be 'cold', 'cold-frozen', or 'warm', got {cache_mode!r}")

    if cold_salt is not None:
        if cache_mode_norm != "cold":
            raise ValueError("cold_salt is only valid with cache_mode='cold'")
        salt_clean = str(cold_salt).strip()
        if not _COLD_SALT_RE.fullmatch(salt_clean):
            raise ValueError(
                f"cold_salt must be 1..{_MAX_COLD_SALT_LEN} ASCII chars matching [A-Za-z0-9._:-], got {cold_salt!r}"
            )
        run_salt: str | None = salt_clean
        cold_salt_source = "explicit"
    elif cache_mode_norm == "cold":
        run_salt = os.urandom(4).hex()
        cold_salt_source = "random"
    else:
        run_salt = None
        cold_salt_source = "none"

    rounds_i = _bound_int("rounds", rounds, 1, _MAX_ROUNDS)
    warmup_i = _bound_int("warmup", warmup, 0, _MAX_WARMUP)
    max_tokens_i = _bound_int("max_tokens", max_tokens, 1, _MAX_TOKENS_CAP)
    timeout_f = float(timeout)
    if not math.isfinite(timeout_f) or timeout_f <= 0.0:
        raise ValueError(f"timeout must be a positive finite float, got {timeout!r}")

    conc_schedule = [_bound_int("concurrency", c, 1, _MAX_CONCURRENCY) for c in concurrency]
    if not conc_schedule:
        raise ValueError("concurrency must contain at least one level in [1, 256]")
    if len(conc_schedule) > _MAX_CONCURRENCY_STEPS:
        raise ValueError(
            f"concurrency schedule length {len(conc_schedule)} exceeds cap {_MAX_CONCURRENCY_STEPS}"
        )
    conc_totals = Counter(conc_schedule)

    norm_url = url.strip().rstrip("/")
    shared_client = _KeepAliveClient(scheme, host, port, timeout_f)
    resolved_model = model or _auto_detect_model(
        norm_url,
        api_key=api_key,
        timeout=min(15.0, timeout_f),
        allow_insecure_http=allow_insecure_http,
        client=shared_client,
    )
    prompt_list = list(prompts) if prompts else list(DEFAULT_BENCH_PROMPTS)
    prompts_sha256 = hashlib.sha256(json.dumps(prompt_list, ensure_ascii=False).encode("utf-8")).hexdigest()

    def _format_prompt(base_prompt: str, tag: str) -> str:
        if cache_mode_norm == "cold" and run_salt is not None:
            return f"[bench-run={run_salt}-{tag}] {base_prompt}"
        return base_prompt

    sampler = _MemorySampler(
        enabled=poll_memory,
        poll_interval_ms=poll_interval_ms,
        device_index=device_index,
        drm_sysfs_root=drm_sysfs_root,
    )
    sampler.start()

    level_summaries: list[ConcurrencyLevelSummary] = []
    sweep_passes: list[dict[str, Any]] = []
    output_records: list[dict[str, Any]] = []
    pooled_samples: dict[int, list[StreamSample]] = {}
    pooled_wall_s: dict[int, float] = {}
    pooled_round_ttfts: dict[int, list[list[float]]] = {}
    conc_seen: Counter[int] = Counter()
    prefix_cache_contaminated = False
    diagnostics: list[str] = []
    try:
        for w in range(warmup_i):
            _ = _run_one_sse_request(
                url=norm_url,
                model=resolved_model,
                prompt=_format_prompt(prompt_list[w % len(prompt_list)], f"w{w}"),
                concurrency=1,
                request_idx=w,
                max_tokens=min(32, max_tokens_i),
                temperature=temperature,
                seed=seed + w,
                timeout=timeout_f,
                api_key=api_key,
                allow_insecure_http=allow_insecure_http,
                client=shared_client,
                record_outputs=False,
            )

        for step_idx, conc in enumerate(conc_schedule):
            pass_idx = conc_seen[conc]
            conc_seen[conc] += 1
            repeated_conc = conc_totals[conc] > 1

            samples_for_pass: list[StreamSample] = []
            pass_round_ttfts: list[list[float]] = []
            max_workers = max(1, min(conc, len(prompt_list))) if prompt_queue else conc
            slot_clients = [shared_client] + [
                _KeepAliveClient(scheme, host, port, timeout_f) for _ in range(max(0, max_workers - 1))
            ]
            t_pass_start = time.perf_counter()
            try:
                for r_idx in range(rounds_i):
                    if prompt_queue:
                        client_pool: queue.SimpleQueue[_KeepAliveClient] = queue.SimpleQueue()
                        for cl in slot_clients:
                            client_pool.put(cl)

                        def _queue_worker(p_idx: int, rnd: int = r_idx) -> StreamSample:
                            req_id = rnd * len(prompt_list) + p_idx
                            tag = (
                                f"c{conc}-p{pass_idx}-r{rnd}-i{req_id}"
                                if repeated_conc
                                else f"c{conc}-r{rnd}-i{req_id}"
                            )
                            cl = client_pool.get()
                            try:
                                return _run_one_sse_request(
                                    url=norm_url,
                                    model=resolved_model,
                                    prompt=_format_prompt(prompt_list[p_idx], tag),
                                    concurrency=conc,
                                    request_idx=req_id,
                                    max_tokens=max_tokens_i,
                                    temperature=temperature,
                                    seed=seed + req_id,
                                    timeout=timeout_f,
                                    api_key=api_key,
                                    allow_insecure_http=allow_insecure_http,
                                    client=cl,
                                    record_outputs=record_outputs,
                                )
                            finally:
                                client_pool.put(cl)

                        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
                            futs = [pool.submit(_queue_worker, p_i) for p_i in range(len(prompt_list))]
                            round_samples = [fut.result() for fut in futs]
                    else:
                        barrier = threading.Barrier(conc)

                        def _worker(slot: int, rnd: int = r_idx) -> StreamSample:
                            try:
                                barrier.wait(timeout=10.0)
                            except threading.BrokenBarrierError:
                                pass
                            req_id = rnd * conc + slot
                            tag = (
                                f"c{conc}-p{pass_idx}-r{rnd}-i{req_id}"
                                if repeated_conc
                                else f"c{conc}-r{rnd}-i{req_id}"
                            )
                            return _run_one_sse_request(
                                url=norm_url,
                                model=resolved_model,
                                prompt=_format_prompt(
                                    prompt_list[req_id % len(prompt_list)],
                                    tag,
                                ),
                                concurrency=conc,
                                request_idx=req_id,
                                max_tokens=max_tokens_i,
                                temperature=temperature,
                                seed=seed + req_id,
                                timeout=timeout_f,
                                api_key=api_key,
                                allow_insecure_http=allow_insecure_http,
                                client=slot_clients[slot],
                                record_outputs=record_outputs,
                            )

                        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
                            futs = [pool.submit(_worker, s) for s in range(conc)]
                            round_samples = [fut.result() for fut in futs]

                    samples_for_pass.extend(round_samples)
                    pass_round_ttfts.append([s.ttft_ms for s in round_samples if s.ok])
            finally:
                for extra_client in slot_clients[1:]:
                    extra_client.close()
            pass_wall_s = max(time.perf_counter() - t_pass_start, 1e-9)

            pooled_samples.setdefault(conc, []).extend(samples_for_pass)
            pooled_wall_s[conc] = pooled_wall_s.get(conc, 0.0) + pass_wall_s
            pooled_round_ttfts.setdefault(conc, []).extend(pass_round_ttfts)

            ok_pass = [s for s in samples_for_pass if s.ok]
            pass_toks = sum(s.output_tokens for s in ok_pass)
            pass_ttfts = [s.ttft_ms for s in ok_pass]
            pass_stream_tps = [s.decode_tps for s in ok_pass]
            sweep_passes.append(
                {
                    "step_idx": int(step_idx),
                    "concurrency": int(conc),
                    "pass_idx": int(pass_idx),
                    "requests_total": len(samples_for_pass),
                    "requests_ok": len(ok_pass),
                    "requests_failed": len(samples_for_pass) - len(ok_pass),
                    "level_wall_s": round(pass_wall_s, 4),
                    "total_output_tokens": int(pass_toks),
                    "ttft_p50_ms": round(_percentile(pass_ttfts, 50.0), 2),
                    "aggregate_tps": round(float(pass_toks) / pass_wall_s, 2) if ok_pass else 0.0,
                    "per_stream_decode_tps": round(statistics.mean(pass_stream_tps), 2) if pass_stream_tps else 0.0,
                }
            )

            for s in sorted(samples_for_pass, key=lambda x: x.request_idx):
                rec_key = (
                    f"c{s.concurrency}-p{pass_idx}-i{s.request_idx}"
                    if repeated_conc
                    else f"c{s.concurrency}-i{s.request_idx}"
                )
                rec: dict[str, Any] = {
                    "key": rec_key,
                    "concurrency": int(s.concurrency),
                    "pass_idx": int(pass_idx),
                    "sweep_step": int(step_idx),
                    "request_idx": int(s.request_idx),
                    "ok": bool(s.ok),
                    "output_tokens": int(s.output_tokens),
                    "prompt_sha256": s.prompt_sha256,
                    "output_sha256": s.output_sha256,
                }
                if record_outputs:
                    rec["output_text"] = s.output_text
                output_records.append(rec)

        c1_agg_tps: float | None = None
        for conc in sorted(pooled_samples.keys()):
            samples_for_c = pooled_samples[conc]
            level_wall_s = max(pooled_wall_s[conc], 1e-9)
            round_ttfts = pooled_round_ttfts.get(conc) or []

            if cache_mode_norm in ("cold", "cold-frozen") and len(round_ttfts) >= 2:
                per_round_p50 = [_percentile(vals, 50.0) for vals in round_ttfts if vals]
                if len(per_round_p50) >= 2 and per_round_p50[0] >= 20.0:
                    r1_p50 = per_round_p50[0]
                    if any(rk < 0.60 * r1_p50 for rk in per_round_p50[1:]):
                        prefix_cache_contaminated = True

            ok_samples = [s for s in samples_for_c if s.ok]
            ttfts = [s.ttft_ms for s in ok_samples]
            all_itls = [x for s in ok_samples for x in s.itl_ms_samples]
            all_step_cycles = [
                x
                for s in ok_samples
                for x in (s.step_cycle_ms_samples or coalesce_step_cycles_ms(s.itl_ms_samples))
            ]
            stream_tps = [s.decode_tps for s in ok_samples]
            mean_stream_tps = statistics.mean(stream_tps) if stream_tps else 0.0
            tot_toks = sum(s.output_tokens for s in ok_samples)
            agg_tps = round(float(tot_toks) / level_wall_s, 2) if ok_samples else 0.0
            if c1_agg_tps is None and ok_samples and agg_tps > 0.0:
                c1_agg_tps = agg_tps

            spec_burst_lvl = bool(
                any(s.speculative_burst_detected for s in ok_samples)
                or detect_speculative_burst(all_itls)
            )
            srv_pred_vals = [
                s.server_predicted_ms_per_tok for s in ok_samples if s.server_predicted_ms_per_tok is not None
            ]
            srv_pred_mean = round(statistics.mean(srv_pred_vals), 3) if srv_pred_vals else None

            scale = round(agg_tps / c1_agg_tps, 3) if (c1_agg_tps and c1_agg_tps > 0.0 and ok_samples) else None
            level_summaries.append(
                ConcurrencyLevelSummary(
                    concurrency=conc,
                    requests_total=len(samples_for_c),
                    requests_ok=len(ok_samples),
                    requests_failed=len(samples_for_c) - len(ok_samples),
                    level_wall_s=round(level_wall_s, 4),
                    total_output_tokens=int(tot_toks),
                    ttft_p50_ms=round(_percentile(ttfts, 50.0), 2),
                    ttft_p95_ms=round(_percentile(ttfts, 95.0), 2),
                    itl_p50_ms=round(_percentile(all_itls, 50.0), 2),
                    itl_p95_ms=round(_percentile(all_itls, 95.0), 2),
                    per_stream_decode_tps=round(mean_stream_tps, 2),
                    aggregate_tps=agg_tps,
                    scaling_vs_c1=scale,
                    itl_p99_ms=round(_percentile(all_itls, 99.0), 2),
                    step_cycle_p50_ms=round(_percentile(all_step_cycles, 50.0), 2),
                    step_cycle_p95_ms=round(_percentile(all_step_cycles, 95.0), 2),
                    speculative_burst_detected=spec_burst_lvl,
                    server_predicted_ms_per_tok=srv_pred_mean,
                    passes=int(conc_totals[conc]),
                )
            )
    finally:
        shared_client.close()
        mem_stats = sampler.stop()

    if prefix_cache_contaminated:
        diagnostics.append("PREFIX_CACHE_CONTAMINATED")

    raw_swap = mem_stats.get("vm_swap_kb")
    if raw_swap is None:
        raw_swap = mem_stats.get("max_vm_swap_kb")
    vm_swap_kb = max(0, int(raw_swap or 0))
    total_ok = sum(lv.requests_ok for lv in level_summaries)
    void = bool(vm_swap_kb > 0 or total_ok == 0)
    if vm_swap_kb > 0 and "SWAP_THRASH_VOID" not in diagnostics:
        diagnostics.append("SWAP_THRASH_VOID")
    if total_ok == 0 and "ALL_REQUESTS_FAILED" not in diagnostics:
        diagnostics.append("ALL_REQUESTS_FAILED")

    verdict = classify_roofline_verdict(
        level_summaries,
        mem_stats,
        graph_vram_floor_mib=graph_vram_floor_mib,
    )

    return {
        "schema_version": API_BENCH_SCHEMA_VERSION,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "url": norm_url,
        "model": resolved_model,
        "cache_mode": cache_mode_norm,
        "cold_salt": run_salt,
        "cold_salt_source": cold_salt_source,
        "prompt_count": len(prompt_list),
        "prompts_sha256": prompts_sha256,
        "prompt_queue": bool(prompt_queue),
        "concurrency_schedule": conc_schedule,
        "temperature": float(temperature),
        "seed": int(seed),
        "record_outputs": bool(record_outputs),
        "prefix_cache_contaminated": prefix_cache_contaminated,
        "vm_swap_kb": vm_swap_kb,
        "void": void,
        "diagnostics": diagnostics,
        "max_tokens": max_tokens_i,
        "rounds": rounds_i,
        "warmup": warmup_i,
        "memory": mem_stats,
        "roofline_verdict": verdict,
        "levels": [asdict(lv) for lv in level_summaries],
        "sweep_passes": sweep_passes,
        "output_records": output_records,
    }


def _clean_ascii(text: str) -> str:
    s = text.replace("\u2014", "-").replace("\u2013", "-").replace("\t", " ")
    s = re.sub(r"[\x00-\x1f\x7f]+", " ", s)
    return s.encode("ascii", errors="replace").decode("ascii")


def render_api_bench_table(report: dict[str, Any], *, max_width: int = 78) -> str:
    """Render a crisp pure-ASCII Glass-Box API Concurrency & Roofline Table (<= 78 cols)."""
    w = max(68, min(78, int(max_width)))
    inner = w - 4
    bar = "+" + "-" * (w - 2) + "+"

    def _box_row(text: str) -> str:
        c = _clean_ascii(text)
        if len(c) > inner:
            c = c[: inner - 3] + "..."
        return f"| {c:<{inner}} |"

    mem = report.get("memory") or {}
    verd = report.get("roofline_verdict") or {}
    cache_mode_s = str(report.get("cache_mode") or "cold")
    if cache_mode_s == "cold" and report.get("cold_salt_source") == "explicit" and report.get("cold_salt"):
        cache_lbl = f"cold(salt={report['cold_salt']})"
    else:
        cache_lbl = cache_mode_s
    diags = list(report.get("diagnostics") or [])

    sched = report.get("concurrency_schedule")
    lv_list = report.get("levels") or []
    q_tag = ", queue=all" if report.get("prompt_queue") else ""
    lines: list[str] = [
        bar,
        _box_row(f"ROOFLAB API BENCH | {report.get('model', 'unknown')}"),
        _box_row(f"Endpoint: {report.get('url', '')} (tok={report.get('max_tokens', 0)}, cache={cache_lbl}{q_tag})"),
    ]
    if isinstance(sched, list) and len(sched) > len(lv_list):
        sched_s = ",".join(str(x) for x in sched)
        lines.append(_box_row(f"Schedule: {sched_s} (pooled per C)"))
    lines.extend(
        [
            bar,
            _box_row(f"{'Conc':>4} {'OK':>5} {'TTFT p50/95ms':>14} {'ITL p50/95ms':>13} {'Stream':>8} {'Agg t/s':>8} {'Scale':>6}"),
            bar,
        ]
    )
    for lv in report.get("levels") or []:
        ok_s = f"{lv['requests_ok']}/{lv['requests_total']}"
        ttft_s = f"{float(lv['ttft_p50_ms']):.0f}/{float(lv['ttft_p95_ms']):.0f}"
        if lv.get("speculative_burst_detected") and float(lv.get("step_cycle_p50_ms") or 0.0) > 0.0:
            itl_s = f"{float(lv['step_cycle_p50_ms']):.1f}/{float(lv['step_cycle_p95_ms']):.1f}"
        else:
            itl_s = f"{float(lv['itl_p50_ms']):.1f}/{float(lv['itl_p95_ms']):.1f}"
        st_s = f"{float(lv['per_stream_decode_tps']):.1f}"
        ag_s = f"{float(lv['aggregate_tps']):.1f}"
        sc_s = f"{float(lv['scaling_vs_c1']):.2f}x" if lv.get("scaling_vs_c1") is not None else "-"
        lines.append(
            _box_row(f"{int(lv['concurrency']):>4} {ok_s:>5} {ttft_s:>14} {itl_s:>13} {st_s:>8} {ag_s:>8} {sc_s:>6}")
        )

    lines.append(bar)
    pv = f"{mem['peak_vram_mib']:.0f} MiB" if mem.get("peak_vram_mib") is not None else "n/a"
    mf = f"{mem['min_free_vram_mib']:.0f} MiB" if mem.get("min_free_vram_mib") is not None else "n/a"
    pg = f" GTT={mem['peak_gtt_mib']:.0f} MiB" if mem.get("peak_gtt_mib") is not None else ""
    lines.append(_box_row(f"Memory ({mem.get('poller_source', 'n/a')}): PeakVRAM={pv} MinFree={mf}{pg}"))
    if diags:
        lines.append(_box_row(f"Diagnostics: {', '.join(str(d) for d in diags)}"))
    lines.append(_box_row(f"Roofline Verdict: {verd.get('verdict', 'UNKNOWN')}"))
    reason = str(verd.get("reason") or "")
    if reason:
        lines.append(_box_row(f"Why: {reason}"))
    lines.append(bar)
    return "\n".join(lines) + "\n"


def _assert_finite(obj: Any) -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float in api_bench output: {obj}")
    elif isinstance(obj, dict):
        for v in obj.values():
            _assert_finite(v)
    elif isinstance(obj, list):
        for v in obj:
            _assert_finite(v)


def api_bench_to_json(report: dict[str, Any]) -> str:
    """Serialize API benchmark report to strict finite JSON (allow_nan=False)."""
    _assert_finite(report)
    return json.dumps(report, indent=2, allow_nan=False) + "\n"
