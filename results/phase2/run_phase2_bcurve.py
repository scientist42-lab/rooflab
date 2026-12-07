#!/usr/bin/env python3
"""Phase 2A: Monotone B=1..8 Verify/Decode Curve (d=0 + fresh d=4096 on Vulkan RADV) & Cliff Analysis."""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE1_DIR = REPO_ROOT / "results" / "phase1"
PHASE2_DIR = REPO_ROOT / "results" / "phase2"
LLAMA_BENCH_VK = os.path.join(os.environ.get("LLAMA_CPP_ROOT", "/path/to/llama.cpp"), "build-vk/bin/llama-bench")

MODELS = [
    {
        "key": "gemma4_26b",
        "name": "Gemma-4-26B",
        "path": os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "coder-candidates/gemma4-26b-a4b-qat/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"),
        "xray": PHASE1_DIR / "xray_gemma4_26b.json",
    },
    {
        "key": "qwen38_27b",
        "name": "Qwen3.8-27B",
        "path": os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf"),
        "xray": PHASE1_DIR / "xray_qwen38_27b.json",
    },
    {
        "key": "qwen36_35b",
        "name": "Qwen3.6-35B",
        "path": "/mnt/models/ai-stack-models/qwen36-35b-a3b-mtp/Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf",
        "xray": PHASE1_DIR / "xray_qwen36_35b.json",
    },
]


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


def analyze_curve(points: list[dict[str, Any]], ms_key: str) -> dict[str, Any]:
    if not points:
        return {"points": [], "cliffs": []}
    c1 = float(points[0][ms_key])
    diffs: list[float] = []
    enriched: list[dict[str, Any]] = []
    prev_ms: float | None = None
    for pt in points:
        b = int(pt["batch_b"])
        ms = float(pt[ms_key])
        ratio = round(ms / max(1e-6, c1), 4)
        s_max = round(b / max(1e-6, ratio), 3)
        delta_prev = round(ms - prev_ms, 3) if prev_ms is not None else None
        if delta_prev is not None:
            diffs.append(delta_prev)
        enriched.append({
            "batch_b": b,
            "ms": round(ms, 3),
            "c_b_over_c_1": ratio,
            "delta_prev_ms": delta_prev,
            "s_max_theoretical": s_max,
        })
        prev_ms = ms
    avg_step = statistics.fmean(diffs) if diffs else 0.0
    cliffs = [
        {"from_b": enriched[i]["batch_b"], "to_b": enriched[i + 1]["batch_b"], "delta_ms": enriched[i + 1]["delta_prev_ms"], "ratio_to_avg_step": round(enriched[i + 1]["delta_prev_ms"] / avg_step, 2)}
        for i in range(len(enriched) - 1)
        if avg_step > 0 and enriched[i + 1]["delta_prev_ms"] > 1.5 * avg_step
    ]
    return {
        "c1_ms": round(c1, 3),
        "avg_step_ms": round(avg_step, 3),
        "monotone_increasing": all(d >= -0.05 for d in diffs),
        "points": enriched,
        "cliffs": cliffs,
    }


def run_bench_d4096(model_path: str) -> dict[str, Any]:
    cmd = [
        LLAMA_BENCH_VK,
        "-m", model_path,
        "-ngl", "99",
        "-fa", "1",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-lm", "none",
        "-n", "0",
        "-p", "1,2,3,4,5,6,7,8",
        "-d", "4096",
        "-r", "3",
        "-o", "json",
    ]
    stop_ev = threading.Event()
    max_vmswap_kb = 0
    active_ppt: list[float] = []
    all_ppt: list[float] = []

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=clean_vk_env())

    def _poll() -> None:
        nonlocal max_vmswap_kb
        while not stop_ev.is_set():
            if proc.poll() is not None:
                break
            sw = read_vmswap_kb(proc.pid)
            if sw > max_vmswap_kb:
                max_vmswap_kb = sw
            ppt = read_hwmon_ppt_w()
            busy = read_gpu_busy_pct()
            if ppt is not None:
                all_ppt.append(ppt)
                if busy is not None and busy >= 50:
                    active_ppt.append(ppt)
            time.sleep(0.1)

    t = threading.Thread(target=_poll, daemon=True)
    t.start()
    stdout, stderr = proc.communicate(timeout=240)
    stop_ev.set()
    t.join(timeout=2.0)

    if proc.returncode != 0:
        raise RuntimeError(f"llama-bench failed rc={proc.returncode}: {stderr[-500:]}")
    rows = json.loads(stdout)
    pts: list[dict[str, Any]] = []
    for row in rows:
        b = int(row.get("n_prompt", 0))
        avg_ns = float(row.get("avg_ns", 0.0))
        stddev_ns = float(row.get("stddev_ns", 0.0))
        avg_ts = float(row.get("avg_ts", 0.0))
        pts.append({
            "batch_b": b,
            "ms": avg_ns / 1e6,
            "stddev_ms": round(stddev_ns / 1e6, 3),
            "pp_ts": round(avg_ts, 2),
        })
    pts.sort(key=lambda x: x["batch_b"])
    return {
        "rows": pts,
        "analysis": analyze_curve(pts, "ms"),
        "max_vmswap_kb": max_vmswap_kb,
        "active_ppt_mean_w": round(statistics.fmean(active_ppt), 2) if active_ppt else (round(statistics.fmean(all_ppt), 2) if all_ppt else None),
        "active_ppt_samples": len(active_ppt),
    }


def main() -> None:
    PHASE2_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {
        "phase": "2A",
        "hardware": "AMD Strix Halo gfx1151 / Radeon 8060S",
        "backend": "Vulkan_RADV (winner)",
        "kv_cache": "q8_0",
        "power_sensor_caveat": "hwmon3 power1_average (PPT) is full APU socket package power (CPU + GPU + SoC), not isolated GPU rail.",
        "models": {},
    }

    for m in MODELS:
        print(f"[2A] Processing {m['name']} ...", flush=True)
        xray = json.loads(m["xray"].read_text())
        vc = xray.get("verify_curve", [])
        vk_d0 = analyze_curve(vc, "a_ms")
        rocm_d0 = analyze_curve(vc, "b_ms")
        vk_d4096 = run_bench_d4096(m["path"])
        out["models"][m["key"]] = {
            "name": m["name"],
            "model_path": m["path"],
            "d0_vulkan_radv": vk_d0,
            "d0_rocm_hip": rocm_d0,
            "d4096_vulkan_radv": vk_d4096,
        }
        print(
            f"  {m['name']} d=4096: B1={vk_d4096['analysis']['c1_ms']}ms "
            f"B4={vk_d4096['analysis']['points'][3]['c_b_over_c_1']}x(Smax={vk_d4096['analysis']['points'][3]['s_max_theoretical']}x) "
            f"B8={vk_d4096['analysis']['points'][7]['c_b_over_c_1']}x(Smax={vk_d4096['analysis']['points'][7]['s_max_theoretical']}x) "
            f"cliffs={vk_d4096['analysis']['cliffs']} VmSwap={vk_d4096['max_vmswap_kb']}kB PPT={vk_d4096['active_ppt_mean_w']}W",
            flush=True,
        )

    out_path = PHASE2_DIR / "b1_8_curves.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
