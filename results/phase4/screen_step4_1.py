#!/usr/bin/env python3
"""Phase 4 Step 4.1: Fast Zero-Compile Env & Diagnostic Screen (Vulkan RADV + ROCm HIP)."""

from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

OUT_DIR = Path(__file__).resolve().parent
VK_BIN_DIR = Path("/tmp/vk_stock_bin")
ROCM_BIN_DIR = Path(os.environ.get("LLAMA_CPP_ROOT", "/path/to/llama.cpp")) / "build-rocm/bin"

MODELS = [
    {
        "key": "qwen36_35b",
        "name": "Qwen3.6-35B",
        "path": "/mnt/models/ai-stack-models/qwen36-35b-a3b-mtp/Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf",
        "verify_p": 3,
    },
    {
        "key": "gemma4_26b",
        "name": "Gemma-4-26B",
        "path": os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "coder-candidates/gemma4-26b-a4b-qat/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"),
        "verify_p": 4,
    },
    {
        "key": "qwen38_27b",
        "name": "Qwen3.8-27B",
        "path": os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf"),
        "verify_p": 7,
    },
]

ENV_MODES = [
    ("stock", {}),
    ("max_nodes_10k", {"GGML_VK_MAX_NODES_PER_SUBMIT": "10000"}),
    ("force_mmvq", {"GGML_VK_FORCE_MMVQ": "1"}),
    ("disable_mmvq", {"GGML_VK_DISABLE_MMVQ": "1"}),
    ("nodes10k_force_mmvq", {"GGML_VK_MAX_NODES_PER_SUBMIT": "10000", "GGML_VK_FORCE_MMVQ": "1"}),
]


def _vk_env(extra: dict[str, str]) -> dict[str, str]:
    env = os.environ.copy()
    for k in ("DISPLAY", "WAYLAND_DISPLAY", "GGML_VK_DISABLE_COOPMAT", "GGML_VK_MAX_NODES_PER_SUBMIT",
              "GGML_VK_FORCE_MMVQ", "GGML_VK_DISABLE_MMVQ", "GGML_VK_PERF_LOGGER"):
        env.pop(k, None)
    env["VK_ICD_FILENAMES"] = "/usr/share/vulkan/icd.d/radeon_icd.json"
    env["LD_LIBRARY_PATH"] = f"{VK_BIN_DIR}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    env.update(extra)
    return env


def _rocm_env(extra: dict[str, str]) -> dict[str, str]:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{ROCM_BIN_DIR}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    env.update(extra)
    return env


def _read_vmswap_kb(pid: int) -> int:
    try:
        for line in Path(f"/proc/{pid}/status").read_text(errors="ignore").splitlines():
            if line.startswith("VmSwap:"):
                return int(line.split()[1])
    except (OSError, ValueError):
        pass
    return 0


def _run_bench(bin_dir: Path, env: dict[str, str], model_path: str, verify_p: int, reps: int = 3) -> dict[str, Any]:
    cmd = [
        str(bin_dir / "llama-bench"),
        "-m", model_path, "-ngl", "99", "-fa", "1",
        "-ctk", "q8_0", "-ctv", "q8_0", "-lm", "none",
        "-p", f"{verify_p},512", "-n", "128", "-d", "0", "-r", str(reps), "-o", "json",
    ]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    max_swap_kb = 0
    deadline = time.monotonic() + 240.0
    while proc.poll() is None:
        max_swap_kb = max(max_swap_kb, _read_vmswap_kb(proc.pid))
        if time.monotonic() > deadline:
            proc.kill()
            raise RuntimeError("llama-bench timed out")
        time.sleep(0.2)
    stdout, stderr = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"llama-bench failed rc={proc.returncode}: {stderr[-600:]}")
    out: dict[str, Any] = {"vm_swap_kb": max_swap_kb}
    for row in json.loads(stdout):
        np_ = int(row.get("n_prompt", 0))
        ng = int(row.get("n_gen", 0))
        ts = float(row.get("avg_ts", 0.0))
        ns = float(row.get("avg_ns", 0.0))
        if np_ == verify_p and ng == 0:
            out[f"pp{verify_p}_ts"] = round(ts, 3)
            out[f"pp{verify_p}_ms"] = round(ns / 1e6, 3)
        elif np_ == 512 and ng == 0:
            out["pp512_ts"] = round(ts, 3)
        elif ng == 128 and np_ == 0:
            out["tg128_ts"] = round(ts, 3)
            out["tg128_ms_tok"] = round((ns / 128.0) / 1e6, 3) if ns > 0 else round(1000.0 / ts, 3)
    return out


def _run_capture(cmd: list[str], env: dict[str, str], timeout_s: int = 180) -> str:
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
    if res.returncode != 0:
        raise RuntimeError(f"cmd failed rc={res.returncode}: {res.stderr[-600:]}")
    return res.stdout + "\n=== STDERR ===\n" + res.stderr


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []
    results: dict[str, Any] = {"env_screen": {}, "vk_perf_logger": {}, "rocm_graph_debug": {}}

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    # 1 + 2: Vulkan zero-compile env screen (r=3)
    for m in MODELS:
        key = m["key"]
        vp = m["verify_p"]
        log(f"\n=== [Step 4.1 Vulkan Env Screen r=3] {m['name']} (verify_p={vp}) ===")
        m_res: dict[str, Any] = {}
        stock_vals: dict[str, float] = {}
        for mode_name, extra in ENV_MODES:
            res = _run_bench(VK_BIN_DIR, _vk_env(extra), m["path"], vp, reps=3)
            m_res[mode_name] = res
            if mode_name == "stock":
                stock_vals = {
                    "tg128": res["tg128_ts"],
                    f"pp{vp}": res[f"pp{vp}_ts"],
                    "pp512": res["pp512_ts"],
                }
            d_tg = ((res["tg128_ts"] - stock_vals["tg128"]) / stock_vals["tg128"]) * 100.0
            d_vp = ((res[f"pp{vp}_ts"] - stock_vals[f"pp{vp}"]) / stock_vals[f"pp{vp}"]) * 100.0
            d_p5 = ((res["pp512_ts"] - stock_vals["pp512"]) / stock_vals["pp512"]) * 100.0
            log(
                f"  {mode_name:20s}: tg128={res['tg128_ts']:6.2f} ({d_tg:+5.2f}%) | "
                f"pp{vp}={res[f'pp{vp}_ts']:7.2f} ({res[f'pp{vp}_ms']:6.2f} ms, {d_vp:+5.2f}%) | "
                f"pp512={res['pp512_ts']:7.2f} ({d_p5:+5.2f}%) | swap={res['vm_swap_kb']} kB"
            )
        results["env_screen"][key] = m_res

    # 3a: GGML_VK_PERF_LOGGER on Qwen3.6-35B decode (stock vs max_nodes=10000)
    log("\n=== [Step 4.1 Perf Logger] Qwen3.6-35B -p 0 -n 16 (stock vs max_nodes=10000) ===")
    q36_path = MODELS[0]["path"]
    for label, extra in (("q36_stock", {"GGML_VK_PERF_LOGGER": "1"}),
                         ("q36_nodes10k", {"GGML_VK_PERF_LOGGER": "1", "GGML_VK_MAX_NODES_PER_SUBMIT": "10000"})):
        out = _run_capture(
            [str(VK_BIN_DIR / "llama-bench"), "-m", q36_path, "-ngl", "99", "-fa", "1",
             "-ctk", "q8_0", "-ctv", "q8_0", "-lm", "none", "-p", "0", "-n", "16", "-r", "1"],
            _vk_env(extra),
        )
        (OUT_DIR / f"perf_logger_{label}.txt").write_text(out, encoding="utf-8")
        # Extract last perf logger table or summary lines
        perf_lines = [l for l in out.splitlines() if ("total" in l.lower() or "submit" in l.lower() or "MUL_MAT" in l or "GATED_DELTA_NET" in l or "us" in l)]
        log(f"  {label}: saved full log ({len(out.splitlines())} lines) -> perf_logger_{label}.txt")
        results["vk_perf_logger"][label] = f"perf_logger_{label}.txt"

    # 3b: GGML_VK_PERF_LOGGER on Qwen3.8-27B pp4 vs pp7
    log("\n=== [Step 4.1 Perf Logger] Qwen3.8-27B pp4 vs pp7 ===")
    q38_path = MODELS[2]["path"]
    for p_val in (4, 7):
        label = f"q38_pp{p_val}"
        out = _run_capture(
            [str(VK_BIN_DIR / "llama-bench"), "-m", q38_path, "-ngl", "99", "-fa", "1",
             "-ctk", "q8_0", "-ctv", "q8_0", "-lm", "none", "-p", str(p_val), "-n", "0", "-r", "1"],
            _vk_env({"GGML_VK_PERF_LOGGER": "1"}),
        )
        (OUT_DIR / f"perf_logger_{label}.txt").write_text(out, encoding="utf-8")
        log(f"  {label}: saved full log ({len(out.splitlines())} lines) -> perf_logger_{label}.txt")
        results["vk_perf_logger"][label] = f"perf_logger_{label}.txt"

    # 4: ROCm GGML_CUDA_GRAPH_DEBUG=1 on Gemma-4-26B and Qwen3.6-35B
    log("\n=== [Step 4.1 ROCm GGML_CUDA_GRAPH_DEBUG=1] Gemma-4-26B & Qwen3.6-35B ===")
    for key, name, path in (
        ("gemma4_26b", "Gemma-4-26B", MODELS[1]["path"]),
        ("qwen36_35b", "Qwen3.6-35B", MODELS[0]["path"]),
    ):
        out = _run_capture(
            [str(ROCM_BIN_DIR / "llama-bench"), "-m", path, "-ngl", "99", "-fa", "1",
             "-ctk", "q8_0", "-ctv", "q8_0", "-lm", "none", "-p", "0", "-n", "16", "-r", "1"],
            _rocm_env({"GGML_CUDA_GRAPH_DEBUG": "1"}),
        )
        (OUT_DIR / f"rocm_graph_debug_{key}.txt").write_text(out, encoding="utf-8")
        graph_lines = [l for l in out.splitlines() if ("graph" in l.lower() or "cuda" in l.lower() or "disabling" in l.lower() or "reused" in l.lower() or "captured" in l.lower())]
        # Deduplicate while preserving order
        seen: set[str] = set()
        uniq = []
        for l in graph_lines:
            if l not in seen:
                seen.add(l)
                uniq.append(l)
        log(f"  {name} unique graph debug lines ({len(uniq)}):")
        for l in uniq[:15]:
            log(f"    {l}")
        results["rocm_graph_debug"][key] = {
            "log_file": f"rocm_graph_debug_{key}.txt",
            "unique_lines": uniq[:30],
        }

    (OUT_DIR / "screen_env.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (OUT_DIR / "screen_env.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    log(f"\nDone. Wrote {OUT_DIR / 'screen_env.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
