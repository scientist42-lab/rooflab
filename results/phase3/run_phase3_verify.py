#!/usr/bin/env python3
"""Phase 3.3 Rigorous N=6 AB/BA Verification + Telemetry + Parity Audit for ROCm P2d."""

from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rooflab.amd_gpu_metrics import AmdDfBandwidthSampler, AmdGpuMetricsSampler  # noqa: E402
from rooflab.stats_gate import ab_stats_to_dict, analyze_paired_ab  # noqa: E402

PHASE3_DIR = REPO_ROOT / "results" / "phase3"
STOCK_BIN_DIR = Path("/tmp/rocm_stock_bin")
PATCHED_BIN_DIR = Path(os.environ.get("LLAMA_CPP_ROOT", "/path/to/llama.cpp")) / "build-rocm/bin"
PORT = 18099
BASE_URL = f"http://127.0.0.1:{PORT}"

MODELS = [
    {
        "key": "qwen38_27b",
        "name": "Qwen3.8-27B",
        "path": os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf"),
    },
    {
        "key": "gemma4_26b",
        "name": "Gemma-4-26B",
        "path": os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "coder-candidates/gemma4-26b-a4b-qat/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"),
    },
    {
        "key": "qwen36_35b",
        "name": "Qwen3.6-35B",
        "path": "/mnt/models/ai-stack-models/qwen36-35b-a3b-mtp/Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf",
    },
]

Q38_DFLASH2 = "/mnt/models/ai-stack-models/qwen3.8-27b-dflash2/Qwen3.8-27B-DFlash2-Q4_K_M.gguf"

PROMPTS = [
    (
        "code_refactor",
        "Write a self-contained Python 3 module implementing a deterministic bounded FIFO ring buffer "
        "class `RingBuffer` with `push`, `pop`, `peek`, and `__len__`, plus inline docstrings and 4 unit assertions. "
        "Output clean Python code and concise explanations.\n\n```python\n",
    ),
    (
        "technical_de_prose",
        "Erklaere praezise auf Deutsch die Unterschiede zwischen speicherbandbreiten-limitiertem Decoding (B=1) "
        "und spekulativer Verifikation (B=4 bis B=8) auf einer AMD Strix Halo APU mit Unified Memory und 256 GB/s LPDDR5X. "
        "Gehe dabei speziell auf Arithmetische Intensitaet, Ridge-Point, Rejection Sampling und Energie pro Token ein.",
    ),
    (
        "structured_json",
        "Return a valid JSON specification object describing a 3-stage local inference benchmark harness "
        "with keys `stages`, `gates`, `telemetry`, `parity_checks`, and nested thresholds for `vm_swap_kb`, "
        "`cache_n`, `alpha_ci`, and `min_e2e_gain_pct`. Ensure deterministic valid JSON syntax.\n{\n",
    ),
]
WARMUP_PROMPT = "Count from 1 to 20 separated by commas."
PAIR_ORDERS = ["AB", "BA", "AB", "BA", "AB", "BA"]


def _rocm_env(bin_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{bin_dir}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    return env


def _read_vmswap_kb(pid: int) -> int:
    try:
        for line in Path(f"/proc/{pid}/status").read_text(errors="ignore").splitlines():
            if line.startswith("VmSwap:"):
                return int(line.split()[1])
    except (OSError, ValueError):
        pass
    return 0


def _read_gpu_busy_pct() -> int | None:
    try:
        return int(Path("/sys/class/drm/card1/device/gpu_busy_percent").read_text().strip())
    except (OSError, ValueError):
        return None


def _wait_gpu_idle(max_pct: int = 15, timeout_s: float = 20.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        b = _read_gpu_busy_pct()
        if b is None or b <= max_pct:
            return
        time.sleep(0.25)


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout_s: float = 240.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


class _WindowTelemetry:
    """Samples AMD SMU gpu_metrics_v3_0, 48-bit amd_df DRAM read BW, and process VmSwap."""

    def __init__(self, pid: int, poll_s: float = 0.1) -> None:
        self._pid = pid
        self._poll_s = poll_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._smu = AmdGpuMetricsSampler()
        self._df = AmdDfBandwidthSampler()
        self._power_samples: list[float] = []
        self._gfx_power_samples: list[float] = []
        self._temp_samples: list[float] = []
        self._gfxclk_samples: list[float] = []
        self._smu_dram_samples: list[float] = []
        self._df_samples: list[float] = []
        self._first_smu: dict[str, Any] | None = None
        self._last_smu: dict[str, Any] | None = None
        self.max_vm_swap_kb: int = 0
        self._df_t0: float = 0.0
        self._df_available: bool = False

    def __enter__(self) -> "_WindowTelemetry":
        self._df_available = self._df.open()
        if self._df_available:
            self._df.sample()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.is_set():
            self.max_vm_swap_kb = max(self.max_vm_swap_kb, _read_vmswap_kb(self._pid))
            snap = self._smu.sample()
            if snap.get("available"):
                if self._first_smu is None:
                    self._first_smu = snap
                self._last_smu = snap
                if snap.get("socket_power_w") is not None:
                    self._power_samples.append(float(snap["socket_power_w"]))
                if snap.get("gfx_power_w") is not None:
                    self._gfx_power_samples.append(float(snap["gfx_power_w"]))
                if snap.get("temp_c") is not None:
                    self._temp_samples.append(float(snap["temp_c"]))
                if snap.get("gfxclk_mhz") is not None:
                    self._gfxclk_samples.append(float(snap["gfxclk_mhz"]))
                if snap.get("dram_read_gbps") is not None:
                    self._smu_dram_samples.append(float(snap["dram_read_gbps"]))
            if self._df_available:
                df_snap = self._df.sample()
                if df_snap.get("available") and df_snap.get("df_dram_read_gbps") is not None:
                    self._df_samples.append(float(df_snap["df_dram_read_gbps"]))
            self._stop.wait(self._poll_s)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._df_available:
            self._df.close()

    def summary(self) -> dict[str, Any]:
        throttle_deltas: dict[str, int] = {}
        if self._first_smu and self._last_smu:
            b = self._first_smu.get("throttle_residency") or {}
            a = self._last_smu.get("throttle_residency") or {}
            for k, av in a.items():
                bv = b.get(k)
                if isinstance(bv, int) and isinstance(av, int) and av >= bv:
                    if av - bv > 0:
                        throttle_deltas[k] = av - bv
        return {
            "socket_power_w_mean": round(statistics.mean(self._power_samples), 2) if self._power_samples else None,
            "gfx_power_w_mean": round(statistics.mean(self._gfx_power_samples), 2) if self._gfx_power_samples else None,
            "temp_c_mean": round(statistics.mean(self._temp_samples), 2) if self._temp_samples else None,
            "gfxclk_mhz_mean": round(statistics.mean(self._gfxclk_samples), 1) if self._gfxclk_samples else None,
            "smu_dram_read_gbps_mean": round(statistics.mean(self._smu_dram_samples), 2) if self._smu_dram_samples else None,
            "df_dram_read_gbps_mean": round(statistics.mean(self._df_samples), 2) if self._df_samples else None,
            "throttle_deltas": throttle_deltas,
            "max_vm_swap_kb": self.max_vm_swap_kb,
        }


def _run_bench_once(bin_dir: Path, model_path: str) -> dict[str, Any]:
    _wait_gpu_idle()
    cmd = [
        str(bin_dir / "llama-bench"),
        "-m", model_path, "-ngl", "99", "-fa", "1",
        "-ctk", "q8_0", "-ctv", "q8_0", "-lm", "none",
        "-p", "4,8,512", "-n", "128", "-d", "0", "-r", "2", "-o", "json",
    ]
    proc = subprocess.Popen(cmd, env=_rocm_env(bin_dir), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    with _WindowTelemetry(proc.pid) as tel:
        deadline = time.monotonic() + 240.0
        while proc.poll() is None:
            if time.monotonic() > deadline:
                proc.kill()
                raise RuntimeError("llama-bench timed out after 240s")
            time.sleep(0.2)
    stdout, stderr = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"llama-bench failed ({proc.returncode}): {stderr[-500:]}")
    metrics: dict[str, float] = {}
    for row in json.loads(stdout):
        np = int(row.get("n_prompt", 0))
        ng = int(row.get("n_gen", 0))
        ts = float(row.get("avg_ts", 0.0))
        if np == 4 and ng == 0:
            metrics["pp4"] = ts
        elif np == 8 and ng == 0:
            metrics["pp8"] = ts
        elif np == 512 and ng == 0:
            metrics["pp512"] = ts
        elif ng == 128 and np == 0:
            metrics["tg128_d0"] = ts
    return {"metrics": metrics, "telemetry": tel.summary()}


def verify_llama_bench_n6() -> dict[str, Any]:
    all_models: dict[str, Any] = {}
    for m in MODELS:
        print(f"=== [Phase 3.3 N=6 AB/BA llama-bench] {m['name']} ===", flush=True)
        pairs: list[dict[str, Any]] = []
        by_arm: dict[str, dict[str, list[float]]] = {
            "stock": {k: [] for k in ("tg128_d0", "pp4", "pp8", "pp512")},
            "p2d": {k: [] for k in ("tg128_d0", "pp4", "pp8", "pp512")},
        }
        tel_by_arm: dict[str, list[dict[str, Any]]] = {"stock": [], "p2d": []}

        for idx, order in enumerate(PAIR_ORDERS):
            first = ("stock", STOCK_BIN_DIR) if order == "AB" else ("p2d", PATCHED_BIN_DIR)
            second = ("p2d", PATCHED_BIN_DIR) if order == "AB" else ("stock", STOCK_BIN_DIR)
            pair_rec: dict[str, Any] = {"pair": idx, "order": order}
            for arm_name, bdir in (first, second):
                res = _run_bench_once(bdir, m["path"])
                pair_rec[arm_name] = res
                tel_by_arm[arm_name].append(res["telemetry"])
                for k, v in res["metrics"].items():
                    by_arm[arm_name][k].append(v)
            pairs.append(pair_rec)

        stats_summary: dict[str, Any] = {}
        for k in ("tg128_d0", "pp4", "pp8", "pp512"):
            s_vals = by_arm["stock"][k]
            p_vals = by_arm["p2d"][k]
            st = ab_stats_to_dict(analyze_paired_ab(s_vals, p_vals, higher_is_better=True, pair_orders=PAIR_ORDERS))
            s_mean = statistics.mean(s_vals)
            p_mean = statistics.mean(p_vals)
            delta_pct = ((p_mean - s_mean) / s_mean) * 100.0
            stats_summary[k] = {
                "stock_mean_tps": round(s_mean, 3),
                "p2d_mean_tps": round(p_mean, 3),
                "delta_pct": round(delta_pct, 2),
                "stats": st,
            }
            print(
                f"  {k:8s}: {s_mean:7.2f} -> {p_mean:7.2f} t/s ({delta_pct:+5.2f}%) "
                f"[p={st['perm_p_two_sided']:.4f}, 95%CI=({st['t_ci95_low_pct']:+.2f}%, {st['t_ci95_high_pct']:+.2f}%), {st['stat_verdict']}]",
                flush=True,
            )

        def _agg_tel(rows: list[dict[str, Any]]) -> dict[str, Any]:
            def _m(key: str) -> float | None:
                vals = [float(r[key]) for r in rows if r.get(key) is not None]
                return round(statistics.mean(vals), 2) if vals else None

            return {
                "socket_power_w": _m("socket_power_w_mean"),
                "gfx_power_w": _m("gfx_power_w_mean"),
                "temp_c": _m("temp_c_mean"),
                "gfxclk_mhz": _m("gfxclk_mhz_mean"),
                "df_dram_read_gbps": _m("df_dram_read_gbps_mean"),
                "smu_dram_read_gbps": _m("smu_dram_read_gbps_mean"),
                "max_vm_swap_kb": max(int(r.get("max_vm_swap_kb", 0)) for r in rows),
            }

        all_models[m["key"]] = {
            "name": m["name"],
            "n_pairs": len(PAIR_ORDERS),
            "workloads": stats_summary,
            "telemetry": {"stock": _agg_tel(tel_by_arm["stock"]), "p2d": _agg_tel(tel_by_arm["p2d"])},
            "pairs": pairs,
        }
    return all_models


class _ManagedRocmServer:
    def __init__(self, bin_dir: Path, model_path: str, extra_args: list[str], log_path: Path) -> None:
        self.bin_dir = bin_dir
        self.model_path = model_path
        self.extra_args = extra_args
        self.log_path = log_path
        self.proc: subprocess.Popen[str] | None = None
        self.log_file: Any = None

    def __enter__(self) -> "_ManagedRocmServer":
        _wait_gpu_idle()
        cmd = [
            str(self.bin_dir / "llama-server"),
            "-m", self.model_path,
            "--host", "127.0.0.1",
            "--port", str(PORT),
            "-ngl", "99",
            "-fa", "on",
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "-lm", "none",
            "-c", "8192",
            "-np", "1",
            "--cache-reuse", "0",
            "--no-context-shift",
            "--metrics",
            *self.extra_args,
        ]
        self.log_file = self.log_path.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(
            cmd, stdout=self.log_file, stderr=subprocess.STDOUT, text=True, env=_rocm_env(self.bin_dir)
        )
        t0 = time.monotonic()
        while time.monotonic() - t0 < 120.0:
            if self.proc.poll() is not None:
                self.log_file.flush()
                tail = self.log_path.read_text(errors="ignore").splitlines()[-15:]
                raise RuntimeError(f"llama-server exited early rc={self.proc.returncode}: {' | '.join(tail)}")
            try:
                if _http_json(f"{BASE_URL}/health", timeout_s=2.0).get("status") == "ok":
                    return self
            except Exception:
                pass
            time.sleep(0.3)
        raise TimeoutError("llama-server health timeout")

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5.0)
        if self.log_file is not None:
            self.log_file.close()


def _complete(prompt: str, *, with_probs: bool = False, n_predict: int = 192) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "cache_prompt": False,
        "return_tokens": True,
        "stream": False,
    }
    if with_probs:
        payload["n_probs"] = 5
        payload["post_sampling_probs"] = False
    return _http_json(f"{BASE_URL}/completion", payload=payload, timeout_s=240.0)


def _compare_outputs(stock_resp: dict[str, Any], p2d_resp: dict[str, Any], mode: str, pid: str) -> dict[str, Any]:
    s_toks = [int(t) for t in (stock_resp.get("tokens") or [])]
    p_toks = [int(t) for t in (p2d_resp.get("tokens") or [])]
    s_txt = str(stock_resp.get("content", ""))
    p_txt = str(p2d_resp.get("content", ""))
    s_sha = hashlib.sha256(s_txt.encode("utf-8")).hexdigest()[:16]
    p_sha = hashlib.sha256(p_txt.encode("utf-8")).hexdigest()[:16]

    t_diff: int | None = None
    for i in range(min(len(s_toks), len(p_toks))):
        if s_toks[i] != p_toks[i]:
            t_diff = i
            break
    if t_diff is None and len(s_toks) != len(p_toks):
        t_diff = min(len(s_toks), len(p_toks))

    if t_diff is None:
        return {
            "mode": mode,
            "prompt_id": pid,
            "verdict": "EXACT_MATCH",
            "t_diff": None,
            "n_tokens": len(s_toks),
            "sha256_match": s_sha == p_sha,
            "stock_sha256": s_sha,
            "p2d_sha256": p_sha,
        }

    probs = list(stock_resp.get("completion_probabilities") or [])
    entry = probs[t_diff] if t_diff < len(probs) else {}
    top_list = list(entry.get("top_logprobs") or entry.get("top_probs") or [])
    p2d_tok = p_toks[t_diff] if t_diff < len(p_toks) else None
    lp1 = top_list[0].get("logprob") if len(top_list) >= 1 else None
    lp2 = top_list[1].get("logprob") if len(top_list) >= 2 else None
    logit_gap = round(float(lp1) - float(lp2), 6) if (lp1 is not None and lp2 is not None) else None
    p2d_rank = None
    for idx, cand in enumerate(top_list, start=1):
        if int(cand.get("id", -1)) == p2d_tok:
            p2d_rank = idx
            break
    verdict = "FP_REDUCTION_TIE_BREAK" if (p2d_rank in (1, 2) and logit_gap is not None and logit_gap < 0.25) else "DIVERGED"
    return {
        "mode": mode,
        "prompt_id": pid,
        "verdict": verdict,
        "t_diff": t_diff,
        "logit_gap": logit_gap,
        "p2d_rank_in_stock_top5": p2d_rank,
        "stock_sha256": s_sha,
        "p2d_sha256": p_sha,
    }


def verify_rocm_dflash2_and_parity() -> dict[str, Any]:
    q38_path = MODELS[0]["path"]
    spec_args = ["--spec-type", "draft-dflash2", "-md", Q38_DFLASH2, "--spec-draft-n-max", "6", "--spec-draft-n-min", "1"]

    print("=== [Phase 3.3 Plain B=1 Greedy Parity Audit] Qwen3.8-27B ===", flush=True)
    plain_parity: list[dict[str, Any]] = []
    plain_s_log = PHASE3_DIR / "_tmp_plain_stock.log"
    plain_p_log = PHASE3_DIR / "_tmp_plain_p2d.log"
    s_plain_resps: dict[str, dict[str, Any]] = {}
    p_plain_resps: dict[str, dict[str, Any]] = {}
    with _ManagedRocmServer(STOCK_BIN_DIR, q38_path, ["--spec-type", "none"], plain_s_log):
        _complete(WARMUP_PROMPT, n_predict=8)
        for pid, ptxt in PROMPTS:
            s_plain_resps[pid] = _complete(ptxt, with_probs=True, n_predict=192)
    with _ManagedRocmServer(PATCHED_BIN_DIR, q38_path, ["--spec-type", "none"], plain_p_log):
        _complete(WARMUP_PROMPT, n_predict=8)
        for pid, ptxt in PROMPTS:
            p_plain_resps[pid] = _complete(ptxt, with_probs=False, n_predict=192)
    plain_s_log.unlink(missing_ok=True)
    plain_p_log.unlink(missing_ok=True)
    for pid, _ in PROMPTS:
        rec = _compare_outputs(s_plain_resps[pid], p_plain_resps[pid], "plain_b1", pid)
        plain_parity.append(rec)
        print(f"  plain {pid:18s}: {rec['verdict']} (t_diff={rec['t_diff']}, sha_match={rec.get('sha256_match')})", flush=True)

    print("=== [Phase 3.3 N=6 AB/BA ROCm DFlash2 k=6] Qwen3.8-27B ===", flush=True)
    s_tps_list: list[float] = []
    p_tps_list: list[float] = []
    s_ppt_list: list[float] = []
    p_ppt_list: list[float] = []
    s_df_list: list[float] = []
    p_df_list: list[float] = []
    pair_records: list[dict[str, Any]] = []
    spec_parity: list[dict[str, Any]] = []
    max_swap_kb = 0

    for idx, order in enumerate(PAIR_ORDERS):
        first = ("stock", STOCK_BIN_DIR) if order == "AB" else ("p2d", PATCHED_BIN_DIR)
        second = ("p2d", PATCHED_BIN_DIR) if order == "AB" else ("stock", STOCK_BIN_DIR)
        pair_resps: dict[str, dict[str, dict[str, Any]]] = {}
        pair_summary: dict[str, Any] = {"pair": idx, "order": order}

        for arm_name, bdir in (first, second):
            srv_log = PHASE3_DIR / f"_tmp_spec_{arm_name}_{idx}.log"
            with _ManagedRocmServer(bdir, q38_path, spec_args, srv_log) as srv:
                _complete(WARMUP_PROMPT, n_predict=8)
                assert srv.proc is not None
                pair_resps[arm_name] = {}
                with _WindowTelemetry(srv.proc.pid) as tel:
                    tot_toks = 0
                    tot_ms = 0.0
                    for pid, ptxt in PROMPTS:
                        resp = _complete(ptxt, with_probs=(idx == 0 and arm_name == "stock"), n_predict=192)
                        pair_resps[arm_name][pid] = resp
                        tim = resp.get("timings") or {}
                        tot_toks += int(tim.get("predicted_n", len(resp.get("tokens") or [])))
                        tot_ms += float(tim.get("predicted_ms", 0.0))
                tsum = tel.summary()
            srv_log.unlink(missing_ok=True)
            max_swap_kb = max(max_swap_kb, int(tsum.get("max_vm_swap_kb", 0)))
            tps = (tot_toks / (tot_ms / 1000.0)) if tot_ms > 0 else 0.0
            pw = tsum.get("socket_power_w_mean")
            j_per_tok = round(pw / tps, 4) if (pw is not None and tps > 0) else None
            pair_summary[arm_name] = {"tps": round(tps, 3), "j_per_tok": j_per_tok, "telemetry": tsum}
            if arm_name == "stock":
                s_tps_list.append(tps)
                if pw is not None:
                    s_ppt_list.append(float(pw))
                if tsum.get("df_dram_read_gbps_mean") is not None:
                    s_df_list.append(float(tsum["df_dram_read_gbps_mean"]))
            else:
                p_tps_list.append(tps)
                if pw is not None:
                    p_ppt_list.append(float(pw))
                if tsum.get("df_dram_read_gbps_mean") is not None:
                    p_df_list.append(float(tsum["df_dram_read_gbps_mean"]))

        if idx == 0:
            for pid, _ in PROMPTS:
                rec = _compare_outputs(pair_resps["stock"][pid], pair_resps["p2d"][pid], "dflash2_k6", pid)
                spec_parity.append(rec)
                print(f"  spec  {pid:18s}: {rec['verdict']} (t_diff={rec['t_diff']}, sha_match={rec.get('sha256_match')})", flush=True)
        pair_records.append(pair_summary)

    st = ab_stats_to_dict(analyze_paired_ab(s_tps_list, p_tps_list, higher_is_better=True, pair_orders=PAIR_ORDERS))
    s_mean = statistics.mean(s_tps_list)
    p_mean = statistics.mean(p_tps_list)
    delta_pct = ((p_mean - s_mean) / s_mean) * 100.0
    s_pw_m = round(statistics.mean(s_ppt_list), 2) if s_ppt_list else None
    p_pw_m = round(statistics.mean(p_ppt_list), 2) if p_ppt_list else None
    s_df_m = round(statistics.mean(s_df_list), 2) if s_df_list else None
    p_df_m = round(statistics.mean(p_df_list), 2) if p_df_list else None
    df_str = f"{s_df_m:.1f}->{p_df_m:.1f} GB/s" if (s_df_m is not None and p_df_m is not None) else "n/a"
    print(
        f"  DFlash2 k=6 N=6: {s_mean:.2f} -> {p_mean:.2f} t/s ({delta_pct:+.2f}%) "
        f"[p={st['perm_p_two_sided']:.4f}, 95%CI=({st['t_ci95_low_pct']:+.2f}%, {st['t_ci95_high_pct']:+.2f}%), "
        f"{st['stat_verdict']}, DF={df_str}, swap={max_swap_kb} kB]",
        flush=True,
    )
    return {
        "model": "Qwen3.8-27B",
        "draft": "DFlash2 (k=6)",
        "n_pairs": len(PAIR_ORDERS),
        "stock_mean_tps": round(s_mean, 3),
        "p2d_mean_tps": round(p_mean, 3),
        "delta_pct": round(delta_pct, 2),
        "stock_mean_socket_w": s_pw_m,
        "p2d_mean_socket_w": p_pw_m,
        "stock_j_per_tok": round(s_pw_m / s_mean, 4) if (s_pw_m and s_mean > 0) else None,
        "p2d_j_per_tok": round(p_pw_m / p_mean, 4) if (p_pw_m and p_mean > 0) else None,
        "stock_df_gbps_mean": s_df_m,
        "p2d_df_gbps_mean": p_df_m,
        "max_vm_swap_kb": max_swap_kb,
        "paired_stats": st,
        "parity_audit": {"plain_b1": plain_parity, "dflash2_k6": spec_parity},
        "pairs": pair_records,
    }


def main() -> int:
    PHASE3_DIR.mkdir(parents=True, exist_ok=True)
    bench_n6 = verify_llama_bench_n6()
    dflash2_n6 = verify_rocm_dflash2_and_parity()
    out = {
        "phase": "3.3",
        "hardware": "AMD Strix Halo gfx1151 / Radeon 8060S (BeyondMax AXB35-02)",
        "power_sensor_note": "SMU socket_power_w is APU total socket power; DF BW is 48-bit amd_df CS beat counter.",
        "llama_bench_n6": bench_n6,
        "rocm_dflash2_n6_and_parity": dflash2_n6,
    }
    out_path = PHASE3_DIR / "phase3_3_ab_verified.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
