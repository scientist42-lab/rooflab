#!/usr/bin/env python3
"""Phase 3.2 Vulkan RADV P1 Fast N=2 Screen (`ALLOW_GRAPHICS_QUEUE` + `RDNA3_WAVE32_MODE`)."""

from __future__ import annotations

import json
import os
import statistics
import subprocess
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
    ("p1b_gfxq", {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1", "GGML_VK_RDNA3_WAVE32_MODE": "0"}),
    ("p1c_mode1", {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1", "GGML_VK_RDNA3_WAVE32_MODE": "1"}),
    ("p1c_mode2", {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1", "GGML_VK_RDNA3_WAVE32_MODE": "2"}),
    ("p1c_mode3", {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1", "GGML_VK_RDNA3_WAVE32_MODE": "3"}),
]


def _vk_env(extra: dict[str, str]) -> dict[str, str]:
    env = dict(os.environ)
    for k in ("DISPLAY", "WAYLAND_DISPLAY", "GGML_VK_DISABLE_COOPMAT"):
        env.pop(k, None)
    env["VK_ICD_FILENAMES"] = "/usr/share/vulkan/icd.d/radeon_icd.json"
    env.update(extra)
    return env


def _run_one(model_path: str, env_extra: dict[str, str]) -> dict[str, float]:
    cmd = [
        VK_BENCH, "-m", model_path, "-ngl", "99", "-fa", "1",
        "-ctk", "q8_0", "-ctv", "q8_0", "-lm", "none",
        "-p", "512", "-n", "128", "-d", "0,4096", "-r", "2", "-o", "json",
    ]
    # Note: `-p 512 -n 128 -d 0,4096` emits 4 rows: (p512,d0), (n128,d0), (p512,d4096), (n128,d4096)
    res = subprocess.run(cmd, env=_vk_env(env_extra), capture_output=True, text=True, timeout=240, check=True)
    rows = json.loads(res.stdout)
    out: dict[str, float] = {}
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
        print(f"=== [P1 Vulkan Screen N=2] {m['name']} ===", flush=True)
        per_mode: dict[str, list[dict[str, float]]] = {name: [] for name, _ in MODES}
        # Pass 1 forward, Pass 2 reverse (AB/BA balanced across thermal warmup)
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
            summary[name] = {"runs": runs, "mean_tps": means, "delta_vs_stock_pct": deltas}
            print(
                f"  {name:10s}: d0={means['tg128_d0']:6.2f} ({deltas['tg128_d0']:+5.2f}%) | "
                f"d4k={means['tg128_d4096']:6.2f} ({deltas['tg128_d4096']:+5.2f}%) | "
                f"pp512={means['pp512']:7.2f} ({deltas['pp512']:+5.2f}%)",
                flush=True,
            )
        all_res["models"][m["key"]] = summary

    out_path = PHASE3_DIR / "phase3_2_vulkan_p1_screen.json"
    out_path.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
