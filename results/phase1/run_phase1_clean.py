#!/usr/bin/env python3
"""Clean isolated-phase Phase 1 N=6 AB/BA matrix using rooflab.stats_gate.

Covers:
1) Vulkan_RADV vs ROCm_HIP with F16 KV across Gemma-4-26B, Qwen3.8-27B, Qwen3.6-35B
   (strictly isolated pp512, tg128, tg128@d4096) + Q8_0 KV pp512 & tg128@d4096 (complementing xray tg128).
2) Vulkan GGML_VK_DISABLE_COOPMAT=0 vs 1 (F16 KV, pp512 & tg128) on Gemma-4-26B.
3) ROCm ROCBLAS_USE_HIPBLASLT=0 vs 1 (F16 KV, pp512 & tg128) on Gemma-4-26B & Qwen3.8-27B.
4) Linux UMA -lm none vs -lm mmap (Q8_0 KV, pp512 & tg128 + load wall + majflt) on Qwen3.6-35B.
"""

from __future__ import annotations

import json
import os
import resource
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rooflab.stats_gate import analyze_paired_ab, build_balanced_ab_schedule, sample_telemetry

VK_BENCH = os.path.join(os.environ.get("LLAMA_CPP_ROOT", "/path/to/llama.cpp"), "build-vk/bin/llama-bench")
ROCM_BENCH = os.path.join(os.environ.get("LLAMA_CPP_ROOT", "/path/to/llama.cpp"), "build-rocm/bin/llama-bench")

DRM_DEV = Path("/sys/class/drm/card1/device")
HWMON_DIR = DRM_DEV / "hwmon/hwmon3"

MODELS = {
    "gemma4-26b": {
        "path": os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "coder-candidates/gemma4-26b-a4b-qat/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"),
        "exact_active_mib": 2088.3,
        "read_stream_gbs": 237.31,
        "vk_cpy_gbs": 207.09,
    },
    "qwen38-27b": {
        "path": os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf"),
        "exact_active_mib": 15718.5,
        "read_stream_gbs": 234.92,  # GTT Read-STREAM (>16 GiB carve-out)
        "vk_cpy_gbs": 207.09,
    },
    "qwen36-35b": {
        "path": "/mnt/models/ai-stack-models/qwen36-35b-a3b-mtp/Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf",
        "exact_active_mib": 2749.2,
        "read_stream_gbs": 234.92,  # 25.9 GiB file crosses into GTT
        "vk_cpy_gbs": 207.09,
    },
}


@dataclass
class ArmSpec:
    name: str
    binary: str
    env: dict[str, str]


def _read_int(path: Path) -> int | None:
    try:
        return int(path.read_text().strip())
    except Exception:
        return None


def _base_env(extra: dict[str, str]) -> dict[str, str]:
    env = os.environ.copy()
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)
    env["VK_ICD_FILENAMES"] = "/usr/share/vulkan/icd.d/radeon_icd.json"
    env.update(extra)
    return env


def _disable_coredumps() -> None:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _read_proc_mem_faults(pid: int) -> tuple[int | None, int | None]:
    vmswap_kb = None
    majflt = None
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmSwap:"):
                vmswap_kb = int(line.split()[1])
                break
    except Exception:
        pass
    try:
        stat_txt = Path(f"/proc/{pid}/stat").read_text()
        rparen = stat_txt.rfind(")")
        fields = stat_txt[rparen + 2 :].split()
        majflt = int(fields[9])
    except Exception:
        pass
    return vmswap_kb, majflt


def wait_gpu_idle(max_wait_s: float = 8.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < max_wait_s:
        busy = _read_int(DRM_DEV / "gpu_busy_percent")
        if busy is None or busy <= 10:
            return
        time.sleep(0.2)


def run_isolated_phase(
    arm: ArmSpec,
    model_path: str,
    p_len: int,
    n_len: int,
    d_len: int,
    kv_type: str,
    load_mode: str = "none",
    reps: int = 1,
) -> dict[str, Any]:
    wait_gpu_idle()
    cmd = [
        arm.binary,
        "-m",
        model_path,
        "-ngl",
        "999",
        "-fa",
        "on",
        "-ctk",
        kv_type,
        "-ctv",
        kv_type,
        "-lm",
        load_mode,
        "-t",
        "16",
        "-p",
        str(p_len),
        "-n",
        str(n_len),
        "-d",
        str(d_len),
        "-r",
        str(reps),
        "-o",
        "json",
    ]
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_base_env(arm.env),
        preexec_fn=_disable_coredumps,
    )

    max_vmswap_kb = 0
    max_majflt = 0
    all_ppt: list[float] = []
    active_ppt: list[float] = []
    active_sclk: list[float] = []
    temps: list[float] = []

    while proc.poll() is None:
        vsw, mflt = _read_proc_mem_faults(proc.pid)
        if vsw is not None and vsw > max_vmswap_kb:
            max_vmswap_kb = vsw
        if mflt is not None and mflt > max_majflt:
            max_majflt = mflt
        pw = _read_int(HWMON_DIR / "power1_average")
        busy = _read_int(DRM_DEV / "gpu_busy_percent")
        fq = _read_int(HWMON_DIR / "freq1_input")
        tp = _read_int(HWMON_DIR / "temp1_input")
        if pw is not None:
            w = pw / 1e6
            all_ppt.append(w)
            if busy is not None and busy >= 50:
                active_ppt.append(w)
        if fq is not None and busy is not None and busy >= 50:
            active_sclk.append(fq / 1e6)
        if tp is not None:
            temps.append(tp / 1e3)
        time.sleep(0.10)

    stdout, stderr = proc.communicate()
    wall_s = time.monotonic() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"llama-bench failed ({proc.returncode}): {stderr[-800:]}")

    rows = json.loads(stdout)
    ts = float(rows[0]["avg_ts"])
    avg_ms = float(rows[0]["avg_ns"]) / 1e6
    eff_ppt = round(statistics.mean(active_ppt), 2) if len(active_ppt) >= 2 else (round(statistics.mean(all_ppt), 2) if all_ppt else None)
    return {
        "tok_s": ts,
        "avg_ms": round(avg_ms, 2),
        "wall_s": round(wall_s, 3),
        "max_vmswap_kb": max_vmswap_kb,
        "majflt": max_majflt,
        "active_ppt_w": eff_ppt,
        "all_ppt_w": round(statistics.mean(all_ppt), 2) if all_ppt else None,
        "n_active_power_samples": len(active_ppt),
        "active_sclk_mhz": round(statistics.mean(active_sclk), 1) if active_sclk else None,
        "max_temp_c": round(max(temps), 1) if temps else None,
    }


def run_ab_ba_phase(
    label: str,
    model_key: str,
    phase_name: str,
    p_len: int,
    n_len: int,
    d_len: int,
    kv_type: str,
    arm_a: ArmSpec,
    arm_b: ArmSpec,
    lm_a: str = "none",
    lm_b: str = "none",
    n_pairs: int = 6,
) -> dict[str, Any]:
    m_info = MODELS[model_key]
    sched = build_balanced_ab_schedule(n_pairs, start_with="AB")
    orders: list[str] = list(sched["orders"])

    a_vals: list[float] = []
    b_vals: list[float] = []
    a_ppts: list[float] = []
    b_ppts: list[float] = []
    a_walls: list[float] = []
    b_walls: list[float] = []
    a_majflt = 0
    b_majflt = 0
    max_swap_a = 0
    max_swap_b = 0

    for idx, order in enumerate(orders, start=1):
        first, second = ("A", "B") if order == "AB" else ("B", "A")
        pair_rec: dict[str, Any] = {}
        for side in (first, second):
            arm = arm_a if side == "A" else arm_b
            lm = lm_a if side == "A" else lm_b
            res = run_isolated_phase(
                arm=arm,
                model_path=m_info["path"],
                p_len=p_len,
                n_len=n_len,
                d_len=d_len,
                kv_type=kv_type,
                load_mode=lm,
                reps=1,
            )
            pair_rec[side] = res
        ra, rb = pair_rec["A"], pair_rec["B"]
        a_vals.append(ra["tok_s"])
        b_vals.append(rb["tok_s"])
        a_walls.append(ra["wall_s"])
        b_walls.append(rb["wall_s"])
        a_majflt = max(a_majflt, ra["majflt"])
        b_majflt = max(b_majflt, rb["majflt"])
        max_swap_a = max(max_swap_a, ra["max_vmswap_kb"])
        max_swap_b = max(max_swap_b, rb["max_vmswap_kb"])
        if ra["active_ppt_w"] is not None:
            a_ppts.append(ra["active_ppt_w"])
        if rb["active_ppt_w"] is not None:
            b_ppts.append(rb["active_ppt_w"])
        print(
            f"[{idx}/{n_pairs}] {label} ({phase_name}/{kv_type}) | "
            f"A={ra['tok_s']:.2f} ({ra['active_ppt_w']}W, n_act={ra['n_active_power_samples']}, swap={ra['max_vmswap_kb']}kB) | "
            f"B={rb['tok_s']:.2f} ({rb['active_ppt_w']}W, n_act={rb['n_active_power_samples']}, swap={rb['max_vmswap_kb']}kB)",
            flush=True,
        )

    ab = analyze_paired_ab(a_vals, b_vals, higher_is_better=True, pair_orders=orders)
    active_gb = (m_info["exact_active_mib"] * 1024.0 * 1024.0) / 1e9
    mean_a = ab.mean_off
    mean_b = ab.mean_on
    med_a = statistics.median(a_vals)
    med_b = statistics.median(b_vals)
    ppt_a = round(statistics.mean(a_ppts), 2) if a_ppts else None
    ppt_b = round(statistics.mean(b_ppts), 2) if b_ppts else None

    extra: dict[str, Any] = {
        "med_a_tok_s": round(med_a, 2),
        "med_b_tok_s": round(med_b, 2),
        "wall_med_a_s": round(statistics.median(a_walls), 2),
        "wall_med_b_s": round(statistics.median(b_walls), 2),
        "max_majflt": {"a": a_majflt, "b": b_majflt},
        "max_vmswap_kb": {"a": max_swap_a, "b": max_swap_b},
        "active_ppt_w": {"a": ppt_a, "b": ppt_b},
    }
    if n_len > 0 and p_len == 0:
        bw_a = active_gb * med_a
        bw_b = active_gb * med_b
        extra["ms_per_tok"] = {"a": round(1000.0 / med_a, 2), "b": round(1000.0 / med_b, 2)}
        extra["pct_read_stream"] = {
            "a": round((bw_a / m_info["read_stream_gbs"]) * 100.0, 1),
            "b": round((bw_b / m_info["read_stream_gbs"]) * 100.0, 1),
        }
        extra["pct_vk_cpy"] = {
            "a": round((bw_a / m_info["vk_cpy_gbs"]) * 100.0, 1),
            "b": round((bw_b / m_info["vk_cpy_gbs"]) * 100.0, 1),
        }
        extra["j_per_tok"] = {
            "a": round(ppt_a / med_a, 3) if ppt_a else None,
            "b": round(ppt_b / med_b, 3) if ppt_b else None,
        }
    elif p_len > 0 and n_len == 0:
        extra["ttft_ms"] = {
            "a": round((p_len / med_a) * 1000.0, 1),
            "b": round((p_len / med_b) * 1000.0, 1),
        }

    return {
        "label": label,
        "model": model_key,
        "phase": phase_name,
        "kv_type": kv_type,
        "arm_a": f"{arm_a.name} (lm={lm_a})",
        "arm_b": f"{arm_b.name} (lm={lm_b})",
        "stats_summary": ab.summary_line,
        "stat_verdict": ab.stat_verdict,
        "mean_delta_pct": round(ab.mean_delta_pct, 2),
        "t_ci95_pct": [round(ab.t_ci95_low_pct, 2), round(ab.t_ci95_high_pct, 2)],
        "mde95_pct": round(ab.observed_mde95_pct, 2),
        "cv_pct": {"a": round(ab.cv_off_pct, 2), "b": round(ab.cv_on_pct, 2)},
        "position_bias_warning": bool((ab.position_bias or {}).get("position_bias_warning", False)),
        "a_samples": [round(x, 2) for x in a_vals],
        "b_samples": [round(x, 2) for x in b_vals],
        "power_caveat": "hwmon3 power1_average is PPT (total APU socket package power, filtered to gpu_busy>=50%)",
        **extra,
    }


def main() -> None:
    vk_on = ArmSpec("vk_coopmat_on", VK_BENCH, {"GGML_VK_DISABLE_COOPMAT": "0"})
    vk_off = ArmSpec("vk_coopmat_off", VK_BENCH, {"GGML_VK_DISABLE_COOPMAT": "1"})
    rocm_def = ArmSpec("rocm_default", ROCM_BENCH, {"ROCBLAS_USE_HIPBLASLT": "0"})
    rocm_blt = ArmSpec("rocm_hipblaslt", ROCM_BENCH, {"ROCBLAS_USE_HIPBLASLT": "1"})

    out_path = REPO_ROOT / "results/phase1/phase1_clean_matrix.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    def _save(rec: dict[str, Any]) -> None:
        results.append(rec)
        out_path.write_text(json.dumps({"telemetry_start": telem0, "experiments": results}, indent=2))

    telem0 = sample_telemetry()

    # 1. Vulkan vs ROCm F16 KV across all 3 models (pp512, tg128, tg128@d4096) + Q8_0 KV pp512 & tg128@d4096
    for m_key in ("gemma4-26b", "qwen38-27b", "qwen36-35b"):
        for kv in ("f16", "q8_0"):
            _save(run_ab_ba_phase(f"{m_key}_vk_vs_rocm_{kv}_pp512", m_key, "pp512", 512, 0, 0, kv, vk_on, rocm_def))
            if kv == "f16":
                _save(run_ab_ba_phase(f"{m_key}_vk_vs_rocm_{kv}_tg128", m_key, "tg128", 0, 128, 0, kv, vk_on, rocm_def))
            _save(run_ab_ba_phase(f"{m_key}_vk_vs_rocm_{kv}_d4096", m_key, "tg128@d4096", 0, 128, 4096, kv, vk_on, rocm_def))

    # 2. Vulkan COOPMAT=0 vs 1 on Gemma-4-26B (F16 KV)
    _save(run_ab_ba_phase("gemma4-26b_vk_coopmat_pp512", "gemma4-26b", "pp512", 512, 0, 0, "f16", vk_on, vk_off))
    _save(run_ab_ba_phase("gemma4-26b_vk_coopmat_tg128", "gemma4-26b", "tg128", 0, 128, 0, "f16", vk_on, vk_off))

    # 3. ROCm hipBLASLt=0 vs 1 on Gemma-4-26B and Qwen3.8-27B (F16 KV)
    _save(run_ab_ba_phase("gemma4-26b_rocm_blt_pp512", "gemma4-26b", "pp512", 512, 0, 0, "f16", rocm_def, rocm_blt))
    _save(run_ab_ba_phase("gemma4-26b_rocm_blt_tg128", "gemma4-26b", "tg128", 0, 128, 0, "f16", rocm_def, rocm_blt))
    _save(run_ab_ba_phase("qwen38-27b_rocm_blt_pp512", "qwen38-27b", "pp512", 512, 0, 0, "f16", rocm_def, rocm_blt))
    _save(run_ab_ba_phase("qwen38-27b_rocm_blt_tg128", "qwen38-27b", "tg128", 0, 128, 0, "f16", rocm_def, rocm_blt))

    # 4. Linux UMA -lm none vs -lm mmap on Qwen3.6-35B (25.9 GiB > 16 GiB carve-out)
    _save(run_ab_ba_phase("qwen36-35b_vk_lm_pp512", "qwen36-35b", "pp512", 512, 0, 0, "q8_0", vk_on, vk_on, lm_a="none", lm_b="mmap"))
    _save(run_ab_ba_phase("qwen36-35b_vk_lm_tg128", "qwen36-35b", "tg128", 0, 128, 0, "q8_0", vk_on, vk_on, lm_a="none", lm_b="mmap"))
    _save(run_ab_ba_phase("qwen36-35b_rocm_lm_pp512", "qwen36-35b", "pp512", 512, 0, 0, "q8_0", rocm_def, rocm_def, lm_a="none", lm_b="mmap"))
    _save(run_ab_ba_phase("qwen36-35b_rocm_lm_tg128", "qwen36-35b", "tg128", 0, 128, 0, "q8_0", rocm_def, rocm_def, lm_a="none", lm_b="mmap"))

    print(f"Completed {len(results)} clean N=6 experiments -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
