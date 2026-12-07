#!/usr/bin/env python3
"""Phase 3.2 Vulkan RADV P1 Ablation: p1c_mode1 WITHOUT p1b_gfxq (N=2 AB/BA)."""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE3_DIR = REPO_ROOT / "results" / "phase3"
VK_BENCH = os.path.join(os.environ.get("LLAMA_CPP_ROOT", "/path/to/llama.cpp"), "build-vk/bin/llama-bench")

MODELS = [
    {"key": "gemma4_26b", "name": "Gemma-4-26B", "path": os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "coder-candidates/gemma4-26b-a4b-qat/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf")},
    {"key": "qwen38_27b", "name": "Qwen3.8-27B", "path": os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf")},
    {"key": "qwen36_35b", "name": "Qwen3.6-35B", "path": "/mnt/models/ai-stack-models/qwen36-35b-a3b-mtp/Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf"},
]

MODES = [
    ("stock", {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "0", "GGML_VK_RDNA3_WAVE32_MODE": "0"}),
    ("p1c_mode1_only", {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "0", "GGML_VK_RDNA3_WAVE32_MODE": "1"}),
]


def _vk_env(extra: dict[str, str]) -> dict[str, str]:
    env = dict(os.environ)
    for k in ("DISPLAY", "WAYLAND_DISPLAY", "GGML_VK_DISABLE_COOPMAT"):
        env.pop(k, None)
    env["VK_ICD_FILENAMES"] = "/usr/share/vulkan/icd.d/radeon_icd.json"
    env.update(extra)
    return env


def _read_vm_swap_kb(pid: int) -> int:
    try:
        text = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
        for line in text.splitlines():
            if line.startswith("VmSwap:"):
                return int(line.split()[1])
    except OSError:
        pass
    return 0


def _run_one(model_path: str, env_extra: dict[str, str]) -> dict[str, float]:
    cmd = [
        VK_BENCH, "-m", model_path, "-ngl", "99", "-fa", "1",
        "-ctk", "q8_0", "-ctv", "q8_0", "-lm", "none",
        "-p", "512", "-n", "128", "-d", "0,4096", "-r", "2", "-o", "json",
    ]
    proc = subprocess.Popen(cmd, env=_vk_env(env_extra), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    max_swap_kb = 0
    deadline = time.monotonic() + 240.0
    while proc.poll() is None:
        max_swap_kb = max(max_swap_kb, _read_vm_swap_kb(proc.pid))
        if time.monotonic() > deadline:
            proc.kill()
            raise RuntimeError("llama-bench timed out after 240s")
        time.sleep(0.5)
    stdout, stderr = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"llama-bench failed ({proc.returncode}): {stderr[-500:]}")
    rows = json.loads(stdout)
    out: dict[str, float] = {"vm_swap_kb": float(max_swap_kb)}
    for row in rows:
        np = int(row.get("n_prompt", 0))
        ng = int(row.get("n_gen", 0))
        nd = int(row.get("n_depth", 0))
        ts = float(row.get("avg_ts", 0.0))
        if np > 0 and ng == 0 and nd == 0:
            out["pp512"] = ts
        elif ng > 0 and np == 0 and nd == 0:
            out["tg128_d0"] = ts
        elif ng > 0 and np == 0 and nd == 4096:
            out["tg128_d4096"] = ts
    return out


def main() -> int:
    PHASE3_DIR.mkdir(parents=True, exist_ok=True)
    all_res: dict[str, Any] = {"models": {}}
    for m in MODELS:
        print(f"=== [P1c-Only Vulkan Ablation N=2 AB/BA] {m['name']} ===", flush=True)
        per_mode: dict[str, list[dict[str, float]]] = {name: [] for name, _ in MODES}
        for name, extra in MODES:
            per_mode[name].append(_run_one(m["path"], extra))
        for name, extra in reversed(MODES):
            per_mode[name].append(_run_one(m["path"], extra))

        summary: dict[str, Any] = {}
        stock_mean = {
            k: statistics.mean(r[k] for r in per_mode["stock"] if k in r)
            for k in ("tg128_d0", "tg128_d4096", "pp512")
        }
        for name, _ in MODES:
            runs = per_mode[name]
            means = {
                k: round(statistics.mean(r[k] for r in runs if k in r), 3)
                for k in ("tg128_d0", "tg128_d4096", "pp512")
            }
            deltas = {
                k: round(((means[k] - stock_mean[k]) / stock_mean[k]) * 100.0, 2)
                for k in ("tg128_d0", "tg128_d4096", "pp512")
            }
            max_swap = max(int(r.get("vm_swap_kb", 0)) for r in runs)
            summary[name] = {
                "runs": runs,
                "mean_tps": means,
                "delta_vs_stock_pct": deltas,
                "max_vm_swap_kb": max_swap,
            }
            print(
                f"  {name:14s}: d0={means['tg128_d0']:6.2f} ({deltas['tg128_d0']:+5.2f}%) | "
                f"d4k={means['tg128_d4096']:6.2f} ({deltas['tg128_d4096']:+5.2f}%) | "
                f"pp512={means['pp512']:7.2f} ({deltas['pp512']:+5.2f}%) | swap={max_swap} kB",
                flush=True,
            )
        all_res["models"][m["key"]] = summary

    out_path = PHASE3_DIR / "phase3_2_vulkan_p1c_only_screen.json"
    out_path.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
