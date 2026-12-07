#!/usr/bin/env python3
"""Phase 2B: Lossless Speculative Decoding (N=2 fast screen -> N=6 AB/BA + Exact Greedy Parity Gate)."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rooflab.perf_gate import PerfEventOpenCollector  # noqa: E402
from rooflab.stats_gate import ab_stats_to_dict, analyze_paired_ab  # noqa: E402

PHASE2_DIR = REPO_ROOT / "results" / "phase2"
LLAMA_SERVER_VK = os.path.join(os.environ.get("LLAMA_CPP_ROOT", "/path/to/llama.cpp"), "build-vk/bin/llama-server")
PORT = 18099
BASE_URL = f"http://127.0.0.1:{PORT}"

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

WARMUP_PROMPT = ("warmup", "Count from 1 to 20 separated by commas.")


def clean_vk_env() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)
    env["VK_ICD_FILENAMES"] = "/usr/share/vulkan/icd.d/radeon_icd.json"
    return env


def read_vmswap_kb(pid: int) -> int:
    try:
        for line in Path(f"/proc/{pid}/status").read_text(errors="ignore").splitlines():
            if line.startswith("VmSwap:"):
                return int(line.split()[1])
    except (OSError, ValueError):
        pass
    return 0


def read_hwmon_ppt_w() -> float | None:
    try:
        return round(int(Path("/sys/class/drm/card1/device/hwmon/hwmon3/power1_average").read_text().strip()) / 1e6, 2)
    except (OSError, ValueError):
        return None


def read_gpu_busy_pct() -> int | None:
    try:
        return int(Path("/sys/class/drm/card1/device/gpu_busy_percent").read_text().strip())
    except (OSError, ValueError):
        return None


def wait_gpu_idle(max_pct: int = 15, timeout_s: float = 20.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        b = read_gpu_busy_pct()
        if b is None or b <= max_pct:
            return
        time.sleep(0.25)


def http_json(url: str, payload: dict[str, Any] | None = None, timeout_s: float = 180.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


class ManagedServer:
    def __init__(self, model_path: str, extra_args: list[str], log_path: Path) -> None:
        self.model_path = model_path
        self.extra_args = extra_args
        self.log_path = log_path
        self.proc: subprocess.Popen[str] | None = None
        self.log_file: Any = None
        self.max_vmswap_kb = 0

    def __enter__(self) -> "ManagedServer":
        wait_gpu_idle()
        cmd = [
            LLAMA_SERVER_VK,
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
            cmd,
            stdout=self.log_file,
            stderr=subprocess.STDOUT,
            text=True,
            env=clean_vk_env(),
        )
        t0 = time.monotonic()
        while time.monotonic() - t0 < 120.0:
            if self.proc.poll() is not None:
                self.log_file.flush()
                tail = self.log_path.read_text(errors="ignore").splitlines()[-20:]
                raise RuntimeError(f"llama-server exited early rc={self.proc.returncode}: " + " | ".join(tail))
            try:
                h = http_json(f"{BASE_URL}/health", timeout_s=2.0)
                if h.get("status") == "ok":
                    self.max_vmswap_kb = max(self.max_vmswap_kb, read_vmswap_kb(self.proc.pid))
                    return self
            except Exception:
                pass
            time.sleep(0.3)
        raise TimeoutError("llama-server health check timed out after 120s")

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.max_vmswap_kb = max(self.max_vmswap_kb, read_vmswap_kb(self.proc.pid))
            self.proc.terminate()
            try:
                self.proc.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5.0)
        if self.log_file is not None:
            self.log_file.close()


def run_completion(server: ManagedServer, prompt_id: str, prompt_text: str, n_predict: int = 192) -> dict[str, Any]:
    assert server.proc is not None
    stop_ev = threading.Event()
    active_ppt: list[float] = []
    all_ppt: list[float] = []

    def _poll() -> None:
        while not stop_ev.is_set():
            server.max_vmswap_kb = max(server.max_vmswap_kb, read_vmswap_kb(server.proc.pid))
            ppt = read_hwmon_ppt_w()
            busy = read_gpu_busy_pct()
            if ppt is not None:
                all_ppt.append(ppt)
                if busy is not None and busy >= 50:
                    active_ppt.append(ppt)
            time.sleep(0.08)

    col = PerfEventOpenCollector(include_hw=False, include_uncore_imc=False, include_power_pmu=True)
    col.open()
    t_poll = threading.Thread(target=_poll, daemon=True)
    t_poll.start()
    t0 = time.monotonic()
    try:
        res = http_json(
            f"{BASE_URL}/completion",
            payload={
                "prompt": prompt_text,
                "n_predict": n_predict,
                "temperature": 0.0,
                "top_k": 1,
                "seed": 42,
                "cache_prompt": False,
                "stream": False,
            },
            timeout_s=240.0,
        )
    finally:
        dt = time.monotonic() - t0
        stop_ev.set()
        t_poll.join(timeout=2.0)
        pwr = col.read_summary(wall_s=dt)
        col.close()

    server.max_vmswap_kb = max(server.max_vmswap_kb, read_vmswap_kb(server.proc.pid))
    content = str(res.get("content", ""))
    timings = res.get("timings", {}) or {}
    pred_n = int(timings.get("predicted_n") or 0)
    pred_ms = float(timings.get("predicted_ms") or 0.0)
    pred_tps = float(timings.get("predicted_per_second") or 0.0)
    prompt_ms = float(timings.get("prompt_ms") or 0.0)
    cache_n = int(timings.get("cache_n") or 0)
    draft_n = int(timings.get("draft_n") or 0)
    draft_acc = int(timings.get("draft_n_accepted") or 0)
    verify_steps = max(1, pred_n - draft_acc) if pred_n > 0 else 1
    e_tau = round(pred_n / verify_steps, 4) if pred_n > 0 else None
    acc_rate = round(draft_acc / draft_n, 4) if draft_n > 0 else None
    ppt_w = round(statistics.fmean(active_ppt), 2) if active_ppt else (round(statistics.fmean(all_ppt), 2) if all_ppt else None)
    j_per_tok = round(ppt_w / pred_tps, 4) if (ppt_w is not None and pred_tps > 0) else None
    sha = hashlib.sha256(content.encode("utf-8")).hexdigest()

    return {
        "prompt_id": prompt_id,
        "predicted_n": pred_n,
        "predicted_ms": round(pred_ms, 3),
        "predicted_per_second": round(pred_tps, 3),
        "prompt_ms": round(prompt_ms, 3),
        "cache_n": cache_n,
        "draft_n": draft_n,
        "draft_n_accepted": draft_acc,
        "accept_rate": acc_rate,
        "e_tau": e_tau,
        "active_ppt_w": ppt_w,
        "active_ppt_samples": len(active_ppt),
        "rapl_pkg_w": pwr.get("rapl_avg_watts"),
        "rapl_core_w": pwr.get("rapl_core_watts"),
        "j_per_tok_ppt": j_per_tok,
        "output_sha256": sha,
        "content_preview": content[:120],
        "vm_swap_kb": server.max_vmswap_kb,
    }


def evaluate_config_screen(
    model_key: str,
    model_path: str,
    cfg_label: str,
    extra_args: list[str],
    plain_hashes: dict[str, str] | None,
    n_runs: int = 2,
) -> dict[str, Any]:
    log_p = PHASE2_DIR / f"_tmp_{model_key}_{cfg_label}.log"
    with ManagedServer(model_path, extra_args, log_p) as srv:
        _ = run_completion(srv, WARMUP_PROMPT[0], WARMUP_PROMPT[1], n_predict=16)
        runs: list[dict[str, Any]] = []
        for idx in range(n_runs):
            pid, ptxt = PROMPTS[idx % len(PROMPTS)]
            rec = run_completion(srv, pid, ptxt, n_predict=192)
            if plain_hashes is not None and pid in plain_hashes:
                rec["parity_exact"] = (rec["output_sha256"] == plain_hashes[pid])
            runs.append(rec)
        max_sw = srv.max_vmswap_kb
    log_txt = log_p.read_text(errors="ignore")
    spec_lines = [l.strip() for l in log_txt.splitlines() if any(k in l.lower() for k in ("spec", "mtp", "dflash", "draft"))]
    log_p.unlink(missing_ok=True)
    mean_tps = round(statistics.fmean(r["predicted_per_second"] for r in runs), 3)
    ppt_vals = [r["active_ppt_w"] for r in runs if r["active_ppt_w"] is not None]
    mean_ppt = round(statistics.fmean(ppt_vals), 2) if ppt_vals else None
    etau_vals = [r["e_tau"] for r in runs if r["e_tau"] is not None]
    acc_vals = [r["accept_rate"] for r in runs if r["accept_rate"] is not None]
    return {
        "label": cfg_label,
        "args": extra_args,
        "n_runs": n_runs,
        "mean_tps": mean_tps,
        "mean_ppt_w": mean_ppt,
        "j_per_tok_ppt": round(mean_ppt / mean_tps, 4) if (mean_ppt and mean_tps > 0) else None,
        "mean_e_tau": round(statistics.fmean(etau_vals), 4) if etau_vals else None,
        "mean_accept_rate": round(statistics.fmean(acc_vals), 4) if acc_vals else None,
        "max_cache_n": max(r["cache_n"] for r in runs),
        "max_vm_swap_kb": max_sw,
        "all_parity_exact": all(r.get("parity_exact", True) for r in runs),
        "runs": runs,
        "server_spec_log_sample": spec_lines[:10],
    }


def run_ab_ba_n6(
    model_key: str,
    model_path: str,
    plain_args: list[str],
    spec_label: str,
    spec_args: list[str],
    plain_hashes: dict[str, str],
) -> dict[str, Any]:
    """Counterbalanced N=6 AB/BA/AB/BA/AB/BA gate (each pair uses the exact same prompt)."""
    plain_tps: list[float] = []
    spec_tps: list[float] = []
    plain_ppt: list[float] = []
    spec_ppt: list[float] = []
    pairs: list[dict[str, Any]] = []
    all_parity_ok = True
    max_swap = 0

    pair_orders: list[str] = []
    for pair_idx in range(6):
        pid, ptxt = PROMPTS[pair_idx % len(PROMPTS)]
        order = ("A", "B") if (pair_idx % 2 == 0) else ("B", "A")
        pair_orders.append("".join(order))
        pair_rec: dict[str, Any] = {"pair_index": pair_idx, "prompt_id": pid, "order": "".join(order)}
        for arm in order:
            lbl = "plain" if arm == "A" else spec_label
            args = plain_args if arm == "A" else spec_args
            log_p = PHASE2_DIR / f"_tmp_ab_{model_key}_{pair_idx}_{lbl}.log"
            with ManagedServer(model_path, args, log_p) as srv:
                _ = run_completion(srv, WARMUP_PROMPT[0], WARMUP_PROMPT[1], n_predict=16)
                rec = run_completion(srv, pid, ptxt, n_predict=192)
                max_swap = max(max_swap, srv.max_vmswap_kb, rec["vm_swap_kb"])
            log_p.unlink(missing_ok=True)
            rec["parity_exact"] = (rec["output_sha256"] == plain_hashes[pid])
            if not rec["parity_exact"]:
                all_parity_ok = False
            if arm == "A":
                plain_tps.append(rec["predicted_per_second"])
                if rec["active_ppt_w"] is not None:
                    plain_ppt.append(rec["active_ppt_w"])
                pair_rec["plain"] = rec
            else:
                spec_tps.append(rec["predicted_per_second"])
                if rec["active_ppt_w"] is not None:
                    spec_ppt.append(rec["active_ppt_w"])
                pair_rec["spec"] = rec
        pairs.append(pair_rec)

    stats = analyze_paired_ab(plain_tps, spec_tps, pair_orders=pair_orders)
    stats_dict = ab_stats_to_dict(stats)
    mean_a = statistics.fmean(plain_tps)
    mean_b = statistics.fmean(spec_tps)
    ppt_a = statistics.fmean(plain_ppt) if plain_ppt else None
    ppt_b = statistics.fmean(spec_ppt) if spec_ppt else None
    etau_b = statistics.fmean(p["spec"]["e_tau"] for p in pairs if p["spec"]["e_tau"] is not None)
    acc_b_vals = [p["spec"]["accept_rate"] for p in pairs if p["spec"]["accept_rate"] is not None]
    acc_b = statistics.fmean(acc_b_vals) if acc_b_vals else None

    return {
        "spec_label": spec_label,
        "spec_args": spec_args,
        "n_pairs": 6,
        "plain_mean_tps": round(mean_a, 3),
        "spec_mean_tps": round(mean_b, 3),
        "speedup_x": round(mean_b / mean_a, 4) if mean_a > 0 else None,
        "delta_pct": round(((mean_b - mean_a) / mean_a) * 100.0, 2) if mean_a > 0 else None,
        "plain_mean_ppt_w": round(ppt_a, 2) if ppt_a else None,
        "spec_mean_ppt_w": round(ppt_b, 2) if ppt_b else None,
        "plain_j_per_tok": round(ppt_a / mean_a, 4) if (ppt_a and mean_a > 0) else None,
        "spec_j_per_tok": round(ppt_b / mean_b, 4) if (ppt_b and mean_b > 0) else None,
        "mean_e_tau": round(etau_b, 4),
        "mean_accept_rate": round(acc_b, 4) if acc_b is not None else None,
        "all_parity_exact": all_parity_ok,
        "max_vm_swap_kb": max_swap,
        "paired_stats": stats_dict,
        "pairs": pairs,
    }


def main() -> None:
    PHASE2_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {
        "phase": "2B",
        "hardware": "AMD Strix Halo gfx1151 / Radeon 8060S",
        "backend": "Vulkan_RADV",
        "kv_cache": "q8_0",
        "quality_constraint": "0% loss (temperature=0.0, top_k=1, seed=42, cache_reuse=0, no-context-shift, exact greedy SHA-256 parity vs Plain)",
        "power_sensor_caveat": "hwmon3 power1_average (PPT) is APU socket package power; PerfEventOpenCollector records RAPL energy-pkg + 16-core energy-core.",
        "models": {},
    }

    q38_target = os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf")
    q38_dflash = "/mnt/models/ai-stack-models/qwen3.8-27b-dflash2/Qwen3.8-27B-DFlash2-Q4_K_M.gguf"
    q38_draft1b = os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "qwen3.8-27b-nvidia-draft-llama1b/llama-3.2-1b-qwen3.8-27b-draft-q4_k_m.gguf")

    g4_target = os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "coder-candidates/gemma4-26b-a4b-qat/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf")
    g4_mtp = os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "coder-candidates/gemma4-26b-a4b-qat/MTP/gemma-4-26B-A4B-it-Q8_0-MTP.gguf")

    q36_target = "/mnt/models/ai-stack-models/qwen36-35b-a3b-mtp/Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf"

    specs_plan = [
        (
            "qwen38_27b",
            "Qwen3.8-27B",
            q38_target,
            [
                ("dflash2_k2", ["--spec-type", "draft-dflash2", "-md", q38_dflash, "--spec-draft-n-max", "2", "--spec-draft-n-min", "1"]),
                ("dflash2_k4", ["--spec-type", "draft-dflash2", "-md", q38_dflash, "--spec-draft-n-max", "4", "--spec-draft-n-min", "1"]),
                ("dflash2_k6", ["--spec-type", "draft-dflash2", "-md", q38_dflash, "--spec-draft-n-max", "6", "--spec-draft-n-min", "1"]),
                ("dflash2_k7", ["--spec-type", "draft-dflash2", "-md", q38_dflash, "--spec-draft-n-max", "7", "--spec-draft-n-min", "1"]),
                ("draft1b_k2", ["--spec-type", "draft-simple", "-md", q38_draft1b, "--spec-draft-n-max", "2", "--spec-draft-n-min", "1"]),
                ("draft1b_k4", ["--spec-type", "draft-simple", "-md", q38_draft1b, "--spec-draft-n-max", "4", "--spec-draft-n-min", "1"]),
                ("draft1b_k6", ["--spec-type", "draft-simple", "-md", q38_draft1b, "--spec-draft-n-max", "6", "--spec-draft-n-min", "1"]),
                ("ngram_mod_k6", ["--spec-type", "ngram-mod", "--spec-draft-n-max", "6", "--spec-draft-n-min", "1"]),
            ],
        ),
        (
            "gemma4_26b",
            "Gemma-4-26B",
            g4_target,
            [
                ("mtp_k1", ["--spec-type", "draft-mtp", "-md", g4_mtp, "--spec-draft-n-max", "1", "--spec-draft-n-min", "1"]),
                ("mtp_k2", ["--spec-type", "draft-mtp", "-md", g4_mtp, "--spec-draft-n-max", "2", "--spec-draft-n-min", "1"]),
                ("mtp_k3", ["--spec-type", "draft-mtp", "-md", g4_mtp, "--spec-draft-n-max", "3", "--spec-draft-n-min", "1"]),
                ("mtp_k4", ["--spec-type", "draft-mtp", "-md", g4_mtp, "--spec-draft-n-max", "4", "--spec-draft-n-min", "1"]),
                ("ngram_mod_k4", ["--spec-type", "ngram-mod", "--spec-draft-n-max", "4", "--spec-draft-n-min", "1"]),
            ],
        ),
        (
            "qwen36_35b",
            "Qwen3.6-35B",
            q36_target,
            [
                ("mtp_native_k1", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-n-min", "1"]),
                ("mtp_native_k2", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-n-min", "1"]),
                ("mtp_native_k3", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--spec-draft-n-min", "1"]),
                ("mtp_native_k4", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4", "--spec-draft-n-min", "1"]),
                ("ngram_mod_k4", ["--spec-type", "ngram-mod", "--spec-draft-n-max", "4", "--spec-draft-n-min", "1"]),
            ],
        ),
    ]

    for mkey, mname, mpath, candidates in specs_plan:
        print(f"\n=== [2B] {mname} Plain Baseline (3-Prompt Parity Reference + N=2 Screen) ===", flush=True)
        plain_ref = evaluate_config_screen(mkey, mpath, "plain_ref", ["--spec-type", "none"], None, n_runs=3)
        plain_hashes = {r["prompt_id"]: r["output_sha256"] for r in plain_ref["runs"]}
        plain_tps_n2 = round(statistics.fmean(r["predicted_per_second"] for r in plain_ref["runs"][:2]), 3)
        print(f"  Plain N=3 mean={plain_ref['mean_tps']} t/s (N=2={plain_tps_n2} t/s), cache_n={plain_ref['max_cache_n']}, VmSwap={plain_ref['max_vm_swap_kb']} kB", flush=True)

        screen_results: list[dict[str, Any]] = []
        dflash_fallback = False
        for lbl, args in candidates:
            use_args = list(args)
            if dflash_fallback and "draft-dflash2" in use_args:
                use_args[use_args.index("draft-dflash2")] = "draft-dflash"
            try:
                res = evaluate_config_screen(mkey, mpath, lbl, use_args, plain_hashes, n_runs=2)
            except Exception as exc:
                if "draft-dflash2" in use_args:
                    print(f"  [fallback] {lbl} failed with draft-dflash2 ({exc}); retrying draft-dflash ...", flush=True)
                    use_args[use_args.index("draft-dflash2")] = "draft-dflash"
                    dflash_fallback = True
                    try:
                        res = evaluate_config_screen(mkey, mpath, lbl, use_args, plain_hashes, n_runs=2)
                    except Exception as exc2:
                        res = {"label": lbl, "args": use_args, "error": str(exc2), "mean_tps": 0.0, "all_parity_exact": False}
                else:
                    res = {"label": lbl, "args": use_args, "error": str(exc), "mean_tps": 0.0, "all_parity_exact": False}

            gain_pct = round(((res.get("mean_tps", 0.0) - plain_tps_n2) / plain_tps_n2) * 100.0, 2) if plain_tps_n2 > 0 else 0.0
            res["vs_plain_n2_pct"] = gain_pct
            screen_results.append(res)
            print(
                f"  Screen {lbl:16s}: {res.get('mean_tps')} t/s ({gain_pct:+.2f}%), "
                f"E[tau]={res.get('mean_e_tau')}, acc={res.get('mean_accept_rate')}, "
                f"parity={res.get('all_parity_exact')}, err={res.get('error', 'none')}",
                flush=True,
            )

        eligible = [
            r for r in screen_results
            if r.get("error") is None and r.get("all_parity_exact") and r.get("vs_plain_n2_pct", -999.0) >= 3.0
        ]
        n6_confirm: dict[str, Any] | None = None
        if eligible:
            winner = max(eligible, key=lambda r: r["mean_tps"])
            print(f"=== [2B] {mname} N=6 AB/BA Confirmation on Winner: {winner['label']} ===", flush=True)
            n6_confirm = run_ab_ba_n6(mkey, mpath, ["--spec-type", "none"], winner["label"], winner["args"], plain_hashes)
            print(
                f"  N=6 {winner['label']}: {n6_confirm['plain_mean_tps']} -> {n6_confirm['spec_mean_tps']} t/s "
                f"({n6_confirm['delta_pct']:+.2f}%, {n6_confirm['speedup_x']}x), E[tau]={n6_confirm['mean_e_tau']}, "
                f"parity={n6_confirm['all_parity_exact']}, VmSwap={n6_confirm['max_vm_swap_kb']}kB, "
                f"verdict={n6_confirm['paired_stats']['stat_verdict']} (p={n6_confirm['paired_stats']['perm_p_two_sided']})",
                flush=True,
            )
        else:
            print(f"=== [2B] {mname} No >= +3% parity-exact speculative winner in Stage 1 ===", flush=True)

        out["models"][mkey] = {
            "name": mname,
            "model_path": mpath,
            "plain_ref_n3": plain_ref,
            "plain_n2_tps": plain_tps_n2,
            "stage1_screen": screen_results,
            "stage2_ab_ba_n6": n6_confirm,
        }
        # Persist incrementally after each model
        (PHASE2_DIR / "spec_results.json").write_text(json.dumps(out, indent=2))

    print(f"\nSaved {PHASE2_DIR / 'spec_results.json'}", flush=True)


if __name__ == "__main__":
    main()
