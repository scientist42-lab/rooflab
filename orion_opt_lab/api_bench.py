"""Universal OpenAI SSE Concurrency & Roofline Verdict Benchmark (`orion-opt-lab bench-api`).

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

import concurrent.futures
import http.client
import json
import math
import statistics
import threading
import time
import urllib.parse
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

API_BENCH_SCHEMA_VERSION = "1.0.0"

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
    for card in sorted(root.glob("card*")):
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
        used_eff = (v_used or 0.0) + (g_used or 0.0) if (g_tot is not None and (v_tot or 0.0) < g_tot) else (v_used or g_used or 0.0)
        tot_eff = max(v_tot or 0.0, g_tot or 0.0)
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

    def start(self) -> None:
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
        return {
            "poller_source": self.source,
            "samples": self.samples,
            "peak_vram_mib": round(self.peak_vram_mib, 2) if self.peak_vram_mib is not None else None,
            "min_free_vram_mib": round(self.min_free_vram_mib, 2) if self.min_free_vram_mib is not None else None,
            "peak_gtt_mib": round(self.peak_gtt_mib, 2) if self.peak_gtt_mib is not None else None,
        }


def _parse_endpoint(url: str) -> tuple[str, str, int, str]:
    raw = url.strip().rstrip("/")
    if not raw.startswith(("http://", "https://")):
        raw = "http://" + raw
    parsed = urllib.parse.urlparse(raw)
    scheme = parsed.scheme.lower()
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    base_path = parsed.path.rstrip("/")
    if base_path.endswith("/chat/completions"):
        base_path = base_path[: -len("/chat/completions")]
    return scheme, host, port, base_path


def _make_connection(scheme: str, host: str, port: int, timeout: float) -> http.client.HTTPConnection:
    if scheme == "https":
        return http.client.HTTPSConnection(host, port, timeout=timeout)
    return http.client.HTTPConnection(host, port, timeout=timeout)


def _auto_detect_model(url: str, api_key: str | None, timeout: float = 10.0) -> str:
    scheme, host, port, base_path = _parse_endpoint(url)
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    conn = _make_connection(scheme, host, port, timeout)
    try:
        conn.request("GET", f"{base_path}/models", headers=headers)
        resp = conn.getresponse()
        body = resp.read()
        if resp.status == 200:
            data = json.loads(body.decode("utf-8")).get("data")
            if isinstance(data, list) and data:
                mid = data[0].get("id")
                if isinstance(mid, str) and mid.strip():
                    return mid.strip()
    except Exception:
        pass
    finally:
        conn.close()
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
) -> StreamSample:
    scheme, host, port, base_path = _parse_endpoint(url)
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
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    body_bytes = json.dumps(payload).encode("utf-8")
    conn = _make_connection(scheme, host, port, timeout)

    t0 = time.perf_counter()
    chunk_times: list[float] = []
    usage_completion_tokens: int | None = None
    timings_predicted_n: int | None = None

    try:
        conn.request("POST", f"{base_path}/chat/completions", body=body_bytes, headers=headers)
        resp = conn.getresponse()
        if resp.status == 400 and include_stream_options:
            resp.read()
            conn.close()
            return _run_one_sse_request(
                url=url,
                model=model,
                prompt=prompt,
                concurrency=concurrency,
                request_idx=request_idx,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed,
                timeout=timeout,
                api_key=api_key,
                include_stream_options=False,
            )
        if resp.status != 200:
            err_msg = resp.read().decode("utf-8", errors="replace")[:300]
            return StreamSample(
                ok=False,
                concurrency=concurrency,
                request_idx=request_idx,
                ttft_ms=0.0,
                wall_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                output_tokens=0,
                decode_tps=0.0,
                error=f"HTTP {resp.status}: {err_msg}",
            )

        ctype = (resp.getheader("Content-Type") or "").lower()
        if "application/json" in ctype and "event-stream" not in ctype:
            raw_json = json.loads(resp.read().decode("utf-8"))
            t_end = time.perf_counter()
            chunk_times.append(t_end)
            usage = raw_json.get("usage") or {}
            if isinstance(usage.get("completion_tokens"), int):
                usage_completion_tokens = int(usage["completion_tokens"])
            timings = raw_json.get("timings") or {}
            if isinstance(timings.get("predicted_n"), int):
                timings_predicted_n = int(timings["predicted_n"])
        else:
            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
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

                usage = ev.get("usage")
                if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
                    usage_completion_tokens = int(usage["completion_tokens"])

                timings = ev.get("timings")
                if isinstance(timings, dict) and isinstance(timings.get("predicted_n"), int):
                    timings_predicted_n = int(timings["predicted_n"])
            t_end = time.perf_counter()
    except Exception as exc:
        return StreamSample(
            ok=False,
            concurrency=concurrency,
            request_idx=request_idx,
            ttft_ms=0.0,
            wall_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            output_tokens=0,
            decode_tps=0.0,
            error=f"{type(exc).__name__}: {exc}",
        )
    finally:
        conn.close()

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
    itl_jitter = (
        round(c_lo.itl_p95_ms / max(1e-6, c_lo.itl_p50_ms), 3)
        if c_lo.itl_p50_ms > 0.0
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
            or (ttft_ratio is not None and ttft_ratio > 4.0 and c_hi.itl_p95_ms > 1.8 * max(1.0, c_lo.itl_p95_ms))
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
        return {
            "verdict": "DISPATCH_OR_HOST_BOUND",
            "reason": (
                f"High C={c_lo.concurrency} ITL tail jitter (p95/p50={itl_jitter:.2f}x) "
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
) -> dict[str, Any]:
    """Run an OpenAI-compatible SSE concurrency sweep with live memory polling and Roofline verdict."""
    norm_url = url.strip().rstrip("/")
    resolved_model = model or _auto_detect_model(norm_url, api_key=api_key, timeout=min(15.0, timeout))
    prompt_list = list(prompts) if prompts else list(DEFAULT_BENCH_PROMPTS)
    levels_clean = sorted({max(1, int(c)) for c in concurrency})
    if not levels_clean:
        levels_clean = [1]

    sampler = _MemorySampler(
        enabled=poll_memory,
        poll_interval_ms=poll_interval_ms,
        device_index=device_index,
        drm_sysfs_root=drm_sysfs_root,
    )
    sampler.start()

    level_summaries: list[ConcurrencyLevelSummary] = []
    try:
        for w in range(max(0, int(warmup))):
            _ = _run_one_sse_request(
                url=norm_url,
                model=resolved_model,
                prompt=prompt_list[w % len(prompt_list)],
                concurrency=1,
                request_idx=w,
                max_tokens=min(32, max_tokens),
                temperature=temperature,
                seed=seed + w,
                timeout=timeout,
                api_key=api_key,
            )

        c1_agg_tps: float | None = None
        for conc in levels_clean:
            samples_for_c: list[StreamSample] = []
            t_level_start = time.perf_counter()
            for r_idx in range(max(1, int(rounds))):
                barrier = threading.Barrier(conc)

                def _worker(slot: int, rnd: int = r_idx) -> StreamSample:
                    try:
                        barrier.wait(timeout=10.0)
                    except threading.BrokenBarrierError:
                        pass
                    req_id = rnd * conc + slot
                    return _run_one_sse_request(
                        url=norm_url,
                        model=resolved_model,
                        prompt=prompt_list[req_id % len(prompt_list)],
                        concurrency=conc,
                        request_idx=req_id,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        seed=seed + req_id,
                        timeout=timeout,
                        api_key=api_key,
                    )

                with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
                    futs = [pool.submit(_worker, s) for s in range(conc)]
                    for fut in futs:
                        samples_for_c.append(fut.result())
            level_wall_s = max(time.perf_counter() - t_level_start, 1e-9)

            ok_samples = [s for s in samples_for_c if s.ok]
            ttfts = [s.ttft_ms for s in ok_samples]
            all_itls = [x for s in ok_samples for x in s.itl_ms_samples]
            stream_tps = [s.decode_tps for s in ok_samples]
            tot_toks = sum(s.output_tokens for s in ok_samples)
            agg_tps = round(float(tot_toks) / level_wall_s, 2) if ok_samples else 0.0
            if c1_agg_tps is None and ok_samples and agg_tps > 0.0:
                c1_agg_tps = agg_tps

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
                    per_stream_decode_tps=round(statistics.mean(stream_tps), 2) if stream_tps else 0.0,
                    aggregate_tps=agg_tps,
                    scaling_vs_c1=scale,
                )
            )
    finally:
        mem_stats = sampler.stop()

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
        "max_tokens": int(max_tokens),
        "rounds": int(rounds),
        "warmup": int(warmup),
        "memory": mem_stats,
        "roofline_verdict": verdict,
        "levels": [asdict(lv) for lv in level_summaries],
    }


def _clean_ascii(text: str) -> str:
    s = text.replace("\u2014", "-").replace("\u2013", "-").replace("\t", " ")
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

    lines: list[str] = [
        bar,
        _box_row(f"ORION API BENCH | {report.get('model', 'unknown')}"),
        _box_row(f"Endpoint: {report.get('url', '')}  (max_tokens={report.get('max_tokens', 0)})"),
        bar,
        _box_row(f"{'Conc':>4} {'OK':>5} {'TTFT p50/95ms':>14} {'ITL p50/95ms':>13} {'Stream':>8} {'Agg t/s':>8} {'Scale':>6}"),
        bar,
    ]
    for lv in report.get("levels") or []:
        ok_s = f"{lv['requests_ok']}/{lv['requests_total']}"
        ttft_s = f"{float(lv['ttft_p50_ms']):.0f}/{float(lv['ttft_p95_ms']):.0f}"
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
