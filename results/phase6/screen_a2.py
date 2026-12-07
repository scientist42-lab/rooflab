#!/usr/bin/env python3
"""Phase 6 A2 fast screen: LLAMA_DRAFT_LM_HEAD_TYPE + K-sweep on Qwen3.6-35B MTP and Qwen3.8-27B DFlash2."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

PHASE6_DIR = Path(__file__).resolve().parent
P5_BIN_DIR = Path("/tmp/vk_p5_bin")
P6_BIN_DIR = Path(os.environ.get("LLAMA_CPP_ROOT", "/path/to/llama.cpp")) / "build-vk/bin"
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

Q36_MODEL = "/mnt/models/ai-stack-models/qwen36-35b-a3b-mtp/Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf"
Q38_MODEL = os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf")
Q38_DRAFT = "/mnt/models/ai-stack-models/qwen3.8-27b-dflash2/Qwen3.8-27B-DFlash2-Q4_K_M.gguf"


def _vk_env(bin_dir: Path, draft_head_type: str) -> dict[str, str]:
    env = os.environ.copy()
    for k in ("DISPLAY", "WAYLAND_DISPLAY", "GGML_VK_DISABLE_COOPMAT", "GGML_VK_MAX_NODES_PER_SUBMIT",
              "GGML_VK_FORCE_MMVQ", "GGML_VK_DISABLE_MMVQ", "GGML_VK_PERF_LOGGER"):
        env.pop(k, None)
    env["VK_ICD_FILENAMES"] = "/usr/share/vulkan/icd.d/radeon_icd.json"
    env["LD_LIBRARY_PATH"] = f"{bin_dir}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    env["LLAMA_DRAFT_LM_HEAD_TYPE"] = draft_head_type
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


def run_one(
    label: str,
    bin_dir: Path,
    model_path: str,
    spec_args: list[str],
    draft_head_type: str,
    base_shas: dict[str, str] | None,
) -> dict[str, Any]:
    log_path = PHASE6_DIR / f"_tmp_screen_{label}.log"
    cmd = [
        str(bin_dir / "llama-server"),
        "-m", model_path,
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
        *spec_args,
    ]
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True, env=_vk_env(bin_dir, draft_head_type))
        try:
            t0 = time.monotonic()
            while time.monotonic() - t0 < 120.0:
                if proc.poll() is not None:
                    lf.flush()
                    raise RuntimeError(f"llama-server exited early ({label}): {log_path.read_text()[-600:]}")
                try:
                    if _http_json(f"{BASE_URL}/health", timeout_s=2.0).get("status") == "ok":
                        break
                except Exception:
                    pass
                time.sleep(0.3)
            else:
                raise TimeoutError(f"health timeout ({label})")
            _complete(WARMUP_PROMPT, n_predict=8)
            tot_toks = 0
            tot_ms = 0.0
            tot_dn = 0
            tot_da = 0
            shas: dict[str, str] = {}
            for pid, ptxt in PROMPTS:
                resp = _complete(ptxt, n_predict=128)
                tim = resp.get("timings") or {}
                tot_toks += int(tim.get("predicted_n", len(resp.get("tokens") or [])))
                tot_ms += float(tim.get("predicted_ms", 0.0))
                tot_dn += int(tim.get("draft_n", 0))
                tot_da += int(tim.get("draft_n_accepted", 0))
                shas[pid] = hashlib.sha256(str(resp.get("content", "")).encode("utf-8")).hexdigest()[:16]
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=8.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5.0)
    log_txt = log_path.read_text(errors="ignore")
    log_path.unlink(missing_ok=True)
    m = re.search(r"built output_draft\.weight \(([^\)]+)\)", log_txt)
    build_info = m.group(1) if m else None
    w_lines = [ln.strip() for ln in log_txt.splitlines() if "load_tensors_draft_output:" in ln and not m]
    tps = tot_toks / (tot_ms / 1000.0) if tot_ms > 0 else 0.0
    acc = tot_da / tot_dn if tot_dn > 0 else 0.0
    matches = sum(1 for k in shas if base_shas and shas[k] == base_shas.get(k)) if base_shas is not None else len(shas)
    return {
        "label": label,
        "draft_head_type": draft_head_type,
        "tps": round(tps, 3),
        "accept_rate": round(acc, 4),
        "draft_acc": tot_da,
        "draft_n": tot_dn,
        "parity": f"{matches}/{len(shas)}",
        "shas": shas,
        "output_draft_info": build_info or (w_lines[0] if w_lines else None),
    }


def screen_q36() -> list[dict[str, Any]]:
    print("=== Screen Qwen3.6-35B + MTP ===", flush=True)
    rows: list[dict[str, Any]] = []
    base_shas: dict[str, str] | None = None
    base_tps = 0.0
    head_types = ["off", "q4_0", "q4_k", "q3_k", "q2_k", "iq4_nl", "iq4_xs", "iq3_xxs", "iq3_s"]
    for ht in head_types:
        spec_args = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-n-min", "1"]
        bdir = P5_BIN_DIR if ht == "off" else P6_BIN_DIR
        try:
            r = run_one(f"q36_k2_{ht}", bdir, Q36_MODEL, spec_args, ht, base_shas)
        except Exception as e:
            print(f"  q36 K=2 head={ht:8s} ERROR: {e}", flush=True)
            continue
        if base_shas is None:
            base_shas = r["shas"]
            base_tps = r["tps"]
        r["delta_pct"] = round(((r["tps"] / base_tps) - 1.0) * 100.0, 2)
        rows.append(r)
        print(
            f"  q36 K=2 head={ht:8s} | {r['tps']:6.2f} t/s ({r['delta_pct']:+6.2f}%) | "
            f"acc={r['accept_rate']*100:5.2f}% ({r['draft_acc']}/{r['draft_n']}) | parity={r['parity']} | {r['output_draft_info']}",
            flush=True,
        )

    # Take top 2 quantized head types by t/s and sweep K={3,4}
    quant_rows = [r for r in rows if r["draft_head_type"] != "off"]
    quant_rows.sort(key=lambda x: x["tps"], reverse=True)
    for best in quant_rows[:2]:
        ht = best["draft_head_type"]
        for k in (3, 4):
            spec_args = ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(k), "--spec-draft-n-min", "1"]
            r = run_one(f"q36_k{k}_{ht}", P6_BIN_DIR, Q36_MODEL, spec_args, ht, base_shas)
            r["delta_pct"] = round(((r["tps"] / base_tps) - 1.0) * 100.0, 2)
            rows.append(r)
            print(
                f"  q36 K={k} head={ht:8s} | {r['tps']:6.2f} t/s ({r['delta_pct']:+6.2f}%) | "
                f"acc={r['accept_rate']*100:5.2f}% ({r['draft_acc']}/{r['draft_n']}) | parity={r['parity']}",
                flush=True,
            )
    return rows


def screen_q38() -> list[dict[str, Any]]:
    print("\n=== Screen Qwen3.8-27B + DFlash2 ===", flush=True)
    rows: list[dict[str, Any]] = []
    base_shas: dict[str, str] | None = None
    base_tps = 0.0
    configs = [
        ("p5_k6_off", P5_BIN_DIR, 6, "off"),
        ("p6_k6_off_a2b", P6_BIN_DIR, 6, "off"),
        ("p6_k6_q4_0", P6_BIN_DIR, 6, "q4_0"),
        ("p6_k6_q3_k", P6_BIN_DIR, 6, "q3_k"),
        ("p6_k6_q2_k", P6_BIN_DIR, 6, "q2_k"),
        ("p6_k6_iq4_nl", P6_BIN_DIR, 6, "iq4_nl"),
        ("p6_k6_iq3_xxs", P6_BIN_DIR, 6, "iq3_xxs"),
        ("p6_k7_q4_0", P6_BIN_DIR, 7, "q4_0"),
        ("p6_k7_q3_k", P6_BIN_DIR, 7, "q3_k"),
    ]
    for label, bdir, k, ht in configs:
        spec_args = [
            "--spec-type", "draft-dflash2",
            "-md", Q38_DRAFT,
            "--spec-draft-n-max", str(k),
            "--spec-draft-n-min", "1",
        ]
        try:
            r = run_one(label, bdir, Q38_MODEL, spec_args, ht, base_shas)
        except Exception as e:
            print(f"  {label:16s} K={k} head={ht:8s} ERROR: {e}", flush=True)
            continue
        if base_shas is None:
            base_shas = r["shas"]
            base_tps = r["tps"]
        r["k_max"] = k
        r["delta_pct"] = round(((r["tps"] / base_tps) - 1.0) * 100.0, 2)
        rows.append(r)
        print(
            f"  {label:16s} K={k} head={ht:8s} | {r['tps']:6.2f} t/s ({r['delta_pct']:+6.2f}%) | "
            f"acc={r['accept_rate']*100:5.2f}% ({r['draft_acc']}/{r['draft_n']}) | parity={r['parity']} | {r['output_draft_info']}",
            flush=True,
        )
    return rows


def main() -> int:
    PHASE6_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "qwen36": screen_q36(),
        "qwen38": screen_q38(),
    }
    (PHASE6_DIR / "screen_a2.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
