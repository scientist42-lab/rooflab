#!/usr/bin/env python3
"""Phase 5 A1 fast screen: Gemma-4-26B MTP draft quantizations (Q4_0 / Q4_K_M) and K={3,4,5}."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

PHASE5_DIR = Path(__file__).resolve().parent
BIN_DIR = Path("/tmp/vk_p4_bin")
TARGET_MODEL = os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "coder-candidates/gemma4-26b-a4b-qat/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf")
Q8_DRAFT = os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "coder-candidates/gemma4-26b-a4b-qat/MTP/gemma-4-26B-A4B-it-Q8_0-MTP.gguf")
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
WARMUP_PROMPT = "Count from 1 to 20 separated by commas."


def _vk_env(bin_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    for k in ("DISPLAY", "WAYLAND_DISPLAY", "GGML_VK_DISABLE_COOPMAT", "GGML_VK_MAX_NODES_PER_SUBMIT",
              "GGML_VK_FORCE_MMVQ", "GGML_VK_DISABLE_MMVQ", "GGML_VK_PERF_LOGGER"):
        env.pop(k, None)
    env["VK_ICD_FILENAMES"] = "/usr/share/vulkan/icd.d/radeon_icd.json"
    env["LD_LIBRARY_PATH"] = f"{bin_dir}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    return env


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


def _complete(prompt: str, n_predict: int = 128) -> dict[str, Any]:
    return _http_json(
        f"{BASE_URL}/completion",
        {
            "prompt": prompt,
            "n_predict": n_predict,
            "temperature": 0.0,
            "top_k": 1,
            "seed": 42,
            "cache_prompt": False,
            "return_tokens": True,
            "stream": False,
        },
    )


def run_candidate(label: str, draft_path: str, k_max: int, baseline_shas: dict[str, str] | None) -> dict[str, Any]:
    log_path = PHASE5_DIR / f"_tmp_screen_{label}.log"
    cmd = [
        str(BIN_DIR / "llama-server"),
        "-m", TARGET_MODEL,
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
        "--spec-type", "draft-mtp",
        "-md", draft_path,
        "--spec-draft-n-max", str(k_max),
        "--spec-draft-n-min", "1",
    ]
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True, env=_vk_env(BIN_DIR))
        try:
            t0 = time.monotonic()
            while time.monotonic() - t0 < 120.0:
                if proc.poll() is not None:
                    lf.flush()
                    raise RuntimeError(f"llama-server died: {log_path.read_text()[-400:]}")
                try:
                    if _http_json(f"{BASE_URL}/health", timeout_s=2.0).get("status") == "ok":
                        break
                except Exception:
                    pass
                time.sleep(0.3)
            _complete(WARMUP_PROMPT, n_predict=8)
            tot_toks = 0
            tot_ms = 0.0
            tot_draft_n = 0
            tot_draft_acc = 0
            shas: dict[str, str] = {}
            for pid, ptxt in PROMPTS:
                resp = _complete(ptxt, n_predict=128)
                tim = resp.get("timings") or {}
                tot_toks += int(tim.get("predicted_n", len(resp.get("tokens") or [])))
                tot_ms += float(tim.get("predicted_ms", 0.0))
                tot_draft_n += int(tim.get("draft_n", 0))
                tot_draft_acc += int(tim.get("draft_n_accepted", 0))
                shas[pid] = hashlib.sha256(str(resp.get("content", "")).encode("utf-8")).hexdigest()[:16]
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=8.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5.0)
    log_path.unlink(missing_ok=True)
    tps = tot_toks / (tot_ms / 1000.0) if tot_ms > 0 else 0.0
    acc = tot_draft_acc / tot_draft_n if tot_draft_n > 0 else 0.0
    parity_matches = (
        sum(1 for pid in shas if baseline_shas and shas[pid] == baseline_shas.get(pid))
        if baseline_shas is not None
        else len(shas)
    )
    return {
        "label": label,
        "draft": draft_path,
        "k_max": k_max,
        "tps": round(tps, 3),
        "accept_rate": round(acc, 4),
        "draft_n": tot_draft_n,
        "draft_acc": tot_draft_acc,
        "predicted_n": tot_toks,
        "predicted_ms": round(tot_ms, 2),
        "shas": shas,
        "parity_exact": f"{parity_matches}/{len(shas)}",
    }


def main() -> int:
    PHASE5_DIR.mkdir(parents=True, exist_ok=True)
    candidates = [
        ("q8_0_k3_base", Q8_DRAFT, 3),
        ("q4_0_all_k3", "/tmp/g4_mtp_candidates/g4_q4_0_all.gguf", 3),
        ("q4_0_all_k4", "/tmp/g4_mtp_candidates/g4_q4_0_all.gguf", 4),
        ("q4_0_all_k5", "/tmp/g4_mtp_candidates/g4_q4_0_all.gguf", 5),
        ("q4_k_m_q40embd_k3", "/tmp/g4_mtp_candidates/g4_q4_k_m_q40embd.gguf", 3),
        ("q4_k_m_q40embd_k4", "/tmp/g4_mtp_candidates/g4_q4_k_m_q40embd.gguf", 4),
        ("q4_k_m_q4kembd_k3", "/tmp/g4_mtp_candidates/g4_q4_k_m_q4kembd.gguf", 3),
        ("q4_k_m_q4kembd_k4", "/tmp/g4_mtp_candidates/g4_q4_k_m_q4kembd.gguf", 4),
    ]
    results = []
    base_shas: dict[str, str] | None = None
    base_tps = 0.0
    for label, path, k in candidates:
        res = run_candidate(label, path, k, base_shas)
        if base_shas is None:
            base_shas = res["shas"]
            base_tps = res["tps"]
        delta_pct = ((res["tps"] / base_tps) - 1.0) * 100.0 if base_tps > 0 else 0.0
        res["delta_pct"] = round(delta_pct, 2)
        results.append(res)
        print(
            f"{label:20s} K={k} | {res['tps']:7.2f} t/s ({delta_pct:+6.2f}%) | "
            f"acc={res['accept_rate']*100:5.2f}% ({res['draft_acc']}/{res['draft_n']}) | parity={res['parity_exact']}",
            flush=True,
        )
    (PHASE5_DIR / "screen_a1_gemma4_mtp.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
