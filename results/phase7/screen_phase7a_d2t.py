#!/usr/bin/env python3
"""Phase 7A fast screen: d2t draft-vocab sidecars + iq3_xxs shadow quant across Gemma-4-26B, Qwen3.6-35B, Qwen3.8-27B."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

PHASE7_DIR = Path(__file__).resolve().parent
P6_BIN_DIR = Path(os.environ.get("P6_BIN_DIR", "/tmp/vk_p6_bin"))
P7_BIN_DIR = Path(os.environ.get("LLAMA_CPP_ROOT", "/path/to/llama.cpp")) / "build-vk/bin"
SIDECAR_DIR = Path(os.environ.get("SIDECAR_DIR", "/tmp/d2t_sidecars"))
MODELS_DIR = os.environ.get("MODELS_DIR", "/path/to/models")

PORT = int(os.environ.get("ROOFLAB_TEST_PORT", "18099"))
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

G4_MODEL = os.path.join(MODELS_DIR, "coder-candidates/gemma4-26b-a4b-qat/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf")
G4_DRAFT = os.path.join(MODELS_DIR, "coder-candidates/gemma4-26b-a4b-qat/MTP/gemma-4-26B-A4B-it-Q4_0-MTP.gguf")
Q36_MODEL = os.environ.get("Q36_MODEL", "/mnt/models/ai-stack-models/qwen36-35b-a3b-mtp/Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf")
Q38_MODEL = os.path.join(MODELS_DIR, "qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf")
Q38_DRAFT = os.environ.get("Q38_DRAFT", "/mnt/models/ai-stack-models/qwen3.8-27b-dflash2/Qwen3.8-27B-DFlash2-Q4_K_M.gguf")


def _vk_env(bin_dir: Path, draft_head_type: str, sidecar_path: str | None) -> dict[str, str]:
    env = os.environ.copy()
    for k in (
        "DISPLAY",
        "WAYLAND_DISPLAY",
        "GGML_VK_DISABLE_COOPMAT",
        "GGML_VK_MAX_NODES_PER_SUBMIT",
        "GGML_VK_FORCE_MMVQ",
        "GGML_VK_DISABLE_MMVQ",
        "GGML_VK_PERF_LOGGER",
        "ORION_DISABLE_MTP_DRAFT_VOCAB",
        "ORION_MTP_DRAFT_VOCAB_GGUF",
        "LLAMA_DRAFT_LM_HEAD_TYPE",
    ):
        env.pop(k, None)
    env["VK_ICD_FILENAMES"] = "/usr/share/vulkan/icd.d/radeon_icd.json"
    env["LD_LIBRARY_PATH"] = f"{bin_dir}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    if draft_head_type and draft_head_type != "off":
        env["LLAMA_DRAFT_LM_HEAD_TYPE"] = draft_head_type
    if sidecar_path:
        env["ORION_MTP_DRAFT_VOCAB_GGUF"] = sidecar_path
    return env


def _read_vm_swap_kb(pid: int) -> int:
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmSwap:"):
                return int(line.split()[1])
    except Exception:
        pass
    return -1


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


def _complete(prompt: str, n_predict: int = 192) -> dict[str, Any]:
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
    sidecar_path: str | None,
    base_shas: dict[str, str] | None,
) -> dict[str, Any]:
    log_path = PHASE7_DIR / f"_tmp_screen_{label}.log"
    cmd = [
        str(bin_dir / "llama-server"),
        "-m",
        model_path,
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "-ngl",
        "99",
        "-fa",
        "on",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "-lm",
        "none",
        "-c",
        "8192",
        "-np",
        "1",
        "--cache-reuse",
        "0",
        "--no-context-shift",
        *spec_args,
    ]
    vm_swap_kb = 0
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd,
            stdout=lf,
            stderr=subprocess.STDOUT,
            text=True,
            env=_vk_env(bin_dir, draft_head_type, sidecar_path),
        )
        try:
            t0 = time.monotonic()
            while time.monotonic() - t0 < 120.0:
                if proc.poll() is not None:
                    lf.flush()
                    raise RuntimeError(f"llama-server exited early ({label}): {log_path.read_text()[-800:]}")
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
                resp = _complete(ptxt, n_predict=192)
                tim = resp.get("timings") or {}
                tot_toks += int(tim.get("predicted_n", len(resp.get("tokens") or [])))
                tot_ms += float(tim.get("predicted_ms", 0.0))
                tot_dn += int(tim.get("draft_n", 0))
                tot_da += int(tim.get("draft_n_accepted", 0))
                shas[pid] = hashlib.sha256(str(resp.get("content", "")).encode("utf-8")).hexdigest()[:16]
                vm_swap_kb = max(vm_swap_kb, _read_vm_swap_kb(proc.pid))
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
    sidecar_info = [ln.strip() for ln in log_txt.splitlines() if "load_mtp_draft_vocab_sidecar:" in ln]
    shadow_info = [ln.strip() for ln in log_txt.splitlines() if "load_tensors_draft_output:" in ln]
    tps = tot_toks / (tot_ms / 1000.0) if tot_ms > 0 else 0.0
    acc = tot_da / tot_dn if tot_dn > 0 else 0.0
    matches = sum(1 for k in shas if base_shas and shas[k] == base_shas.get(k)) if base_shas is not None else len(shas)
    return {
        "label": label,
        "tps": round(tps, 3),
        "tot_toks": tot_toks,
        "tot_ms": round(tot_ms, 2),
        "draft_n": tot_dn,
        "draft_acc": tot_da,
        "accept_rate": round(acc, 4),
        "parity_matches": matches,
        "parity_total": len(shas),
        "vm_swap_kb": vm_swap_kb,
        "shas": shas,
        "sidecar_info": sidecar_info,
        "shadow_info": shadow_info,
    }


def _screen_family(
    name: str,
    model_path: str,
    cases: list[tuple[str, Path, list[str], str, str | None]],
) -> dict[str, Any]:
    print(f"\n=== SCREEN: {name} ===", flush=True)
    results = []
    base_shas: dict[str, str] | None = None
    base_tps: float | None = None
    for idx, (label, bdir, spec_args, head_type, sidecar) in enumerate(cases):
        res = run_one(label, bdir, model_path, spec_args, head_type, sidecar, base_shas)
        if idx == 0:
            base_shas = res["shas"]
            base_tps = res["tps"]
            res["parity_matches"] = len(base_shas)
            delta_str = "baseline"
        else:
            delta_pct = (res["tps"] / base_tps - 1.0) * 100.0 if base_tps else 0.0
            res["delta_vs_base_pct"] = round(delta_pct, 2)
            delta_str = f"{delta_pct:+.2f}%"
        results.append(res)
        print(
            f"  {label:28s}: {res['tps']:7.2f} t/s ({delta_str:>8s}) | "
            f"acc={res['accept_rate']*100:5.2f}% ({res['draft_acc']}/{res['draft_n']}) | "
            f"parity={res['parity_matches']}/{res['parity_total']} | swap={res['vm_swap_kb']}kB",
            flush=True,
        )
        for sline in res["sidecar_info"] + res["shadow_info"]:
            print(f"    -> {sline}", flush=True)
    return {"base_shas": base_shas, "cases": results}


def main() -> int:
    PHASE7_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {}

    g4_k3 = ["--spec-type", "draft-mtp", "-md", G4_DRAFT, "--spec-draft-n-max", "3", "--spec-draft-n-min", "1"]
    g4_k4 = ["--spec-type", "draft-mtp", "-md", G4_DRAFT, "--spec-draft-n-max", "4", "--spec-draft-n-min", "1"]
    out["gemma4_26b"] = _screen_family(
        "Gemma-4-26B + Q4_0-MTP",
        G4_MODEL,
        [
            ("g4_p6_base_k3", P6_BIN_DIR, g4_k3, "off", None),
            ("g4_p7_shadow_iq3_k3", P7_BIN_DIR, g4_k3, "iq3_xxs", None),
            ("g4_p7_d2t32k_q40_k3", P7_BIN_DIR, g4_k3, "off", str(SIDECAR_DIR / "gemma4_26b_mtp_d2t_32768.gguf")),
            ("g4_p7_d2t40k_q40_k3", P7_BIN_DIR, g4_k3, "off", str(SIDECAR_DIR / "gemma4_26b_mtp_d2t_40960.gguf")),
            ("g4_p7_d2t65k_q40_k3", P7_BIN_DIR, g4_k3, "off", str(SIDECAR_DIR / "gemma4_26b_mtp_d2t_65536.gguf")),
            ("g4_p7_d2t32k_iq3_k3", P7_BIN_DIR, g4_k3, "iq3_xxs", str(SIDECAR_DIR / "gemma4_26b_mtp_d2t_32768.gguf")),
            ("g4_p7_d2t40k_iq3_k3", P7_BIN_DIR, g4_k3, "iq3_xxs", str(SIDECAR_DIR / "gemma4_26b_mtp_d2t_40960.gguf")),
            ("g4_p7_d2t32k_iq3_k4", P7_BIN_DIR, g4_k4, "iq3_xxs", str(SIDECAR_DIR / "gemma4_26b_mtp_d2t_32768.gguf")),
        ],
    )

    q36_k3 = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--spec-draft-n-min", "1"]
    q36_k4 = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4", "--spec-draft-n-min", "1"]
    out["qwen36_35b"] = _screen_family(
        "Qwen3.6-35B + MTP",
        Q36_MODEL,
        [
            ("q36_p6_base_k3_iq3", P6_BIN_DIR, q36_k3, "iq3_xxs", None),
            ("q36_p7_d2t32k_q80_k3", P7_BIN_DIR, q36_k3, "off", str(SIDECAR_DIR / "qwen36_35b_d2t_32768.gguf")),
            ("q36_p7_d2t40k_q80_k3", P7_BIN_DIR, q36_k3, "off", str(SIDECAR_DIR / "qwen36_35b_d2t_40960.gguf")),
            ("q36_p7_d2t65k_q80_k3", P7_BIN_DIR, q36_k3, "off", str(SIDECAR_DIR / "qwen36_35b_d2t_65536.gguf")),
            ("q36_p7_d2t32k_iq3_k3", P7_BIN_DIR, q36_k3, "iq3_xxs", str(SIDECAR_DIR / "qwen36_35b_d2t_32768.gguf")),
            ("q36_p7_d2t40k_iq3_k3", P7_BIN_DIR, q36_k3, "iq3_xxs", str(SIDECAR_DIR / "qwen36_35b_d2t_40960.gguf")),
            ("q36_p7_d2t65k_iq3_k3", P7_BIN_DIR, q36_k3, "iq3_xxs", str(SIDECAR_DIR / "qwen36_35b_d2t_65536.gguf")),
            ("q36_p7_d2t32k_iq3_k4", P7_BIN_DIR, q36_k4, "iq3_xxs", str(SIDECAR_DIR / "qwen36_35b_d2t_32768.gguf")),
        ],
    )

    q38_k6 = ["--spec-type", "draft-dflash2", "-md", Q38_DRAFT, "--spec-draft-n-max", "6", "--spec-draft-n-min", "1"]
    out["qwen38_27b"] = _screen_family(
        "Qwen3.8-27B + DFlash2 K=6",
        Q38_MODEL,
        [
            ("q38_p6_base_k6_iq3", P6_BIN_DIR, q38_k6, "iq3_xxs", None),
            ("q38_p7_d2t32k_q6k_k6", P7_BIN_DIR, q38_k6, "off", str(SIDECAR_DIR / "qwen38_27b_d2t_32768.gguf")),
            ("q38_p7_d2t40k_q6k_k6", P7_BIN_DIR, q38_k6, "off", str(SIDECAR_DIR / "qwen38_27b_d2t_40960.gguf")),
            ("q38_p7_d2t65k_q6k_k6", P7_BIN_DIR, q38_k6, "off", str(SIDECAR_DIR / "qwen38_27b_d2t_65536.gguf")),
            ("q38_p7_d2t32k_iq3_k6", P7_BIN_DIR, q38_k6, "iq3_xxs", str(SIDECAR_DIR / "qwen38_27b_d2t_32768.gguf")),
            ("q38_p7_d2t40k_iq3_k6", P7_BIN_DIR, q38_k6, "iq3_xxs", str(SIDECAR_DIR / "qwen38_27b_d2t_40960.gguf")),
            ("q38_p7_d2t65k_iq3_k6", P7_BIN_DIR, q38_k6, "iq3_xxs", str(SIDECAR_DIR / "qwen38_27b_d2t_65536.gguf")),
        ],
    )

    out_path = PHASE7_DIR / "screen_phase7a_d2t.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
