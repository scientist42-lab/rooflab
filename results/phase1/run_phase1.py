#!/usr/bin/env python3
"""Phase 1 benchmark harness for Strix Halo (gfx1151): Vulkan RADV vs ROCm/HIP.

Supports:
  - fast N=2 screening (--mode screen)
  - counterbalanced N=6 AB/BA matrix (--mode matrix)
Collects llama-bench JSON output plus live /proc/<pid> VmSwap/majflt and hwmon3 PPT/SCLK/temp.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import statistics
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

VK_BENCH = os.path.join(os.environ.get("LLAMA_CPP_ROOT", "/path/to/llama.cpp"), "build-vk/bin/llama-bench")
ROCM_BENCH = os.path.join(os.environ.get("LLAMA_CPP_ROOT", "/path/to/llama.cpp"), "build-rocm/bin/llama-bench")

HWMON_DIR = Path("/sys/class/drm/card1/device/hwmon/hwmon3")
GPU_BUSY_PATH = Path("/sys/class/drm/card1/device/gpu_busy_percent")

MODELS = {
    "gemma4-26b": {
        "path": os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "coder-candidates/gemma4-26b-a4b-qat/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"),
        "active_mib": 2757.2,
        "roof_copy_gbs": 211.65,
        "roof_read_gbs": 237.31,
    },
    "qwen38-27b": {
        "path": os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf"),
        "active_mib": 16735.2,
        "roof_copy_gbs": 200.70,  # >16 GiB spills into GTT unified pool
        "roof_read_gbs": 234.92,
    },
    "qwen36-35b": {
        "path": "/mnt/models/ai-stack-models/qwen36-35b-a3b-mtp/Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf",
        "active_mib": 4571.3,
        "roof_copy_gbs": 200.70,  # 25.9 GiB file crosses 16 GiB carve-out into GTT
        "roof_read_gbs": 234.92,
    },
}


@dataclass
class ArmSpec:
    name: str
    binary: str
    env: dict[str, str]
    extra_args: list[str]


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


def _read_proc_mem_faults(pid: int) -> tuple[int | None, int | None, int | None]:
    vmswap_kb = None
    vmhwm_kb = None
    majflt = None
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmSwap:"):
                vmswap_kb = int(line.split()[1])
            elif line.startswith("VmHWM:"):
                vmhwm_kb = int(line.split()[1])
    except Exception:
        pass
    try:
        stat_txt = Path(f"/proc/{pid}/stat").read_text()
        rparen = stat_txt.rfind(")")
        fields = stat_txt[rparen + 2 :].split()
        # fields[0]=state, fields[9]=majflt (index 11 in 0-based full stat, minus pid & comm = 9)
        majflt = int(fields[9])
    except Exception:
        pass
    return vmswap_kb, vmhwm_kb, majflt


def wait_gpu_idle(max_wait_s: float = 10.0) -> int:
    t0 = time.monotonic()
    last = -1
    while time.monotonic() - t0 < max_wait_s:
        busy = _read_int(GPU_BUSY_PATH)
        if busy is None or busy <= 5:
            return busy if busy is not None else 0
        last = busy
        time.sleep(0.25)
    return last


def run_llama_bench_once(
    arm: ArmSpec,
    model_path: str,
    p_len: int,
    n_len: int,
    d_len: int,
    ctk: str,
    ctv: str,
    load_mode: str,
    reps: int,
    fa: str = "on",
    threads: int = 16,
) -> dict[str, Any]:
    wait_gpu_idle(5.0)
    cmd = [
        arm.binary,
        "-m",
        model_path,
        "-p",
        str(p_len),
        "-n",
        str(n_len),
        "-d",
        str(d_len),
        "-fa",
        fa,
        "-ngl",
        "999",
        "-ctk",
        ctk,
        "-ctv",
        ctv,
        "-lm",
        load_mode,
        "-t",
        str(threads),
        "-r",
        str(reps),
        "-o",
        "json",
        *arm.extra_args,
    ]
    env = _base_env(arm.env)
    t_start = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        preexec_fn=_disable_coredumps,
    )

    max_vmswap_kb = 0
    max_vmhwm_kb = 0
    max_majflt = 0
    ppt_samples_w: list[float] = []
    sclk_samples_mhz: list[float] = []
    temp_samples_c: list[float] = []

    while proc.poll() is None:
        vmswap_kb, vmhwm_kb, majflt = _read_proc_mem_faults(proc.pid)
        if vmswap_kb is not None and vmswap_kb > max_vmswap_kb:
            max_vmswap_kb = vmswap_kb
        if vmhwm_kb is not None and vmhwm_kb > max_vmhwm_kb:
            max_vmhwm_kb = vmhwm_kb
        if majflt is not None and majflt > max_majflt:
            max_majflt = majflt

        pw = _read_int(HWMON_DIR / "power1_average")
        fq = _read_int(HWMON_DIR / "freq1_input")
        tp = _read_int(HWMON_DIR / "temp1_input")
        if pw is not None:
            ppt_samples_w.append(pw / 1e6)
        if fq is not None:
            sclk_samples_mhz.append(fq / 1e6)
        if tp is not None:
            temp_samples_c.append(tp / 1e3)
        time.sleep(0.15)

    stdout, stderr = proc.communicate()
    wall_s = time.monotonic() - t_start
    if proc.returncode != 0:
        raise RuntimeError(f"llama-bench failed ({proc.returncode}): {stderr[-1000:]}")

    rows = json.loads(stdout)
    return {
        "arm": arm.name,
        "cmd": cmd,
        "wall_s": round(wall_s, 3),
        "max_vmswap_kb": max_vmswap_kb,
        "max_vmhwm_mib": round(max_vmhwm_kb / 1024.0, 1),
        "majflt": max_majflt,
        "mean_ppt_w": round(statistics.mean(ppt_samples_w), 2) if ppt_samples_w else None,
        "max_ppt_w": round(max(ppt_samples_w), 2) if ppt_samples_w else None,
        "mean_sclk_mhz": round(statistics.mean(sclk_samples_mhz), 1) if sclk_samples_mhz else None,
        "max_temp_c": round(max(temp_samples_c), 1) if temp_samples_c else None,
        "rows": rows,
    }


def extract_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for r in rows:
        np_ = r.get("n_prompt", 0)
        ng_ = r.get("n_gen", 0)
        nd_ = r.get("n_depth", 0)
        ts = float(r.get("avg_ts", 0.0))
        if np_ > 0 and ng_ == 0 and nd_ == 0:
            out[f"pp{np_}"] = ts
        elif np_ == 0 and ng_ > 0 and nd_ == 0:
            out[f"tg{ng_}"] = ts
        elif np_ == 0 and ng_ > 0 and nd_ > 0:
            out[f"tg{ng_}@d{nd_}"] = ts
    return out


def run_screen(out_dir: Path) -> None:
    arms = [
        ArmSpec("vk_coopmat_on", VK_BENCH, {"GGML_VK_DISABLE_COOPMAT": "0"}, []),
        ArmSpec("vk_coopmat_off", VK_BENCH, {"GGML_VK_DISABLE_COOPMAT": "1"}, []),
        ArmSpec("rocm_default", ROCM_BENCH, {"ROCBLAS_USE_HIPBLASLT": "0"}, []),
        ArmSpec("rocm_hipblaslt", ROCM_BENCH, {"ROCBLAS_USE_HIPBLASLT": "1"}, []),
        ArmSpec("rocm_no_graphs", ROCM_BENCH, {"ROCBLAS_USE_HIPBLASLT": "0", "GGML_CUDA_DISABLE_GRAPHS": "1"}, []),
    ]
    screen_results: list[dict[str, Any]] = []
    for m_key in ["gemma4-26b", "qwen38-27b"]:
        m_path = MODELS[m_key]["path"]
        for arm in arms:
            res = run_llama_bench_once(
                arm=arm,
                model_path=m_path,
                p_len=512,
                n_len=128,
                d_len=0,
                ctk="f16",
                ctv="f16",
                load_mode="none",
                reps=2,
            )
            metrics = extract_metrics(res["rows"])
            entry = {
                "model": m_key,
                "arm": arm.name,
                "metrics": metrics,
                "wall_s": res["wall_s"],
                "max_vmswap_kb": res["max_vmswap_kb"],
                "mean_ppt_w": res["mean_ppt_w"],
                "mean_sclk_mhz": res["mean_sclk_mhz"],
                "max_temp_c": res["max_temp_c"],
            }
            screen_results.append(entry)
            print(f"[SCREEN] {m_key:11s} | {arm.name:15s} | {metrics} | PPT={res['mean_ppt_w']}W | swap={res['max_vmswap_kb']}kB", flush=True)

        # Quick lm=none vs lm=mmap screen on both backends (N=2)
        for arm_base in [arms[0], arms[2]]:
            for lm in ["none", "mmap"]:
                res = run_llama_bench_once(
                    arm=arm_base,
                    model_path=m_path,
                    p_len=512,
                    n_len=128,
                    d_len=0,
                    ctk="f16",
                    ctv="f16",
                    load_mode=lm,
                    reps=2,
                )
                metrics = extract_metrics(res["rows"])
                entry = {
                    "model": m_key,
                    "arm": f"{arm_base.name}_lm_{lm}",
                    "metrics": metrics,
                    "wall_s": res["wall_s"],
                    "majflt": res["majflt"],
                    "max_vmswap_kb": res["max_vmswap_kb"],
                }
                screen_results.append(entry)
                print(f"[LM]     {m_key:11s} | {arm_base.name:15s} lm={lm:4s} | {metrics} | wall={res['wall_s']}s | majflt={res['majflt']} | swap={res['max_vmswap_kb']}kB", flush=True)

    (out_dir / "phase1_screen.json").write_text(json.dumps(screen_results, indent=2))


def summarize_paired(pairs: list[tuple[dict[str, Any], dict[str, Any]]], metric_keys: list[str]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for mk in metric_keys:
        a_vals = [extract_metrics(a["rows"]).get(mk) for a, _ in pairs]
        b_vals = [extract_metrics(b["rows"]).get(mk) for _, b in pairs]
        a_clean = [v for v in a_vals if v is not None]
        b_clean = [v for v in b_vals if v is not None]
        if not a_clean or not b_clean:
            continue
        a_med = statistics.median(a_clean)
        b_med = statistics.median(b_clean)
        pct = ((b_med - a_med) / a_med) * 100.0 if a_med > 0 else 0.0
        summary[mk] = {
            "a_median": round(a_med, 2),
            "a_min": round(min(a_clean), 2),
            "a_max": round(max(a_clean), 2),
            "b_median": round(b_med, 2),
            "b_min": round(min(b_clean), 2),
            "b_max": round(max(b_clean), 2),
            "b_vs_a_pct": round(pct, 2),
            "a_samples": [round(x, 2) for x in a_clean],
            "b_samples": [round(x, 2) for x in b_clean],
        }
    return summary


def run_ab_ba(
    name: str,
    model_key: str,
    arm_a: ArmSpec,
    arm_b: ArmSpec,
    kv_dtype: str,
    lm_a: str = "none",
    lm_b: str = "none",
    include_d4096: bool = True,
) -> dict[str, Any]:
    m_info = MODELS[model_key]
    m_path = m_info["path"]
    # Balanced AB / BA / BA / AB / AB / BA (6 pairs = 12 runs total)
    schedule = [("A", "B"), ("B", "A"), ("B", "A"), ("A", "B"), ("A", "B"), ("B", "A")]
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []

    def _run_side(arm: ArmSpec, lm: str) -> dict[str, Any]:
        # Run pp512 + tg128 together, and optionally tg128@d4096
        r1 = run_llama_bench_once(
            arm=arm,
            model_path=m_path,
            p_len=512,
            n_len=128,
            d_len=0,
            ctk=kv_dtype,
            ctv=kv_dtype,
            load_mode=lm,
            reps=1,
        )
        if include_d4096:
            r2 = run_llama_bench_once(
                arm=arm,
                model_path=m_path,
                p_len=0,
                n_len=128,
                d_len=4096,
                ctk=kv_dtype,
                ctv=kv_dtype,
                load_mode=lm,
                reps=1,
            )
            r1["rows"].extend(r2["rows"])
            r1["max_vmswap_kb"] = max(r1["max_vmswap_kb"], r2["max_vmswap_kb"])
            r1["majflt"] = max(r1["majflt"], r2["majflt"])
            if r2["mean_ppt_w"] is not None:
                ppts = [x for x in [r1["mean_ppt_w"], r2["mean_ppt_w"]] if x is not None]
                r1["mean_ppt_w"] = round(statistics.mean(ppts), 2)
        return r1

    for idx, (first, second) in enumerate(schedule, start=1):
        if first == "A":
            ra = _run_side(arm_a, lm_a)
            rb = _run_side(arm_b, lm_b)
        else:
            rb = _run_side(arm_b, lm_b)
            ra = _run_side(arm_a, lm_a)
        pairs.append((ra, rb))
        ma = extract_metrics(ra["rows"])
        mb = extract_metrics(rb["rows"])
        print(
            f"[N6 {idx}/6] {name} | A({arm_a.name})={ma} PPT={ra['mean_ppt_w']}W swap={ra['max_vmswap_kb']}kB"
            f" | B({arm_b.name})={mb} PPT={rb['mean_ppt_w']}W swap={rb['max_vmswap_kb']}kB",
            flush=True,
        )

    metric_keys = ["pp512", "tg128"] + (["tg128@d4096"] if include_d4096 else [])
    summary = summarize_paired(pairs, metric_keys)
    a_ppts = [a["mean_ppt_w"] for a, _ in pairs if a["mean_ppt_w"] is not None]
    b_ppts = [b["mean_ppt_w"] for _, b in pairs if b["mean_ppt_w"] is not None]
    a_swaps = max(a["max_vmswap_kb"] for a, _ in pairs)
    b_swaps = max(b["max_vmswap_kb"] for _, b in pairs)

    # Derived roofline and energy metrics
    active_gb = (m_info["active_mib"] * 1024.0 * 1024.0) / 1e9
    for mk in ("tg128", "tg128@d4096"):
        if mk in summary:
            for side, ppt_list in (("a", a_ppts), ("b", b_ppts)):
                tps = summary[mk][f"{side}_median"]
                bw_eff = active_gb * tps
                summary[mk][f"{side}_ms_per_tok"] = round(1000.0 / tps, 2) if tps > 0 else None
                summary[mk][f"{side}_pct_copy_roof"] = round((bw_eff / m_info["roof_copy_gbs"]) * 100.0, 1)
                summary[mk][f"{side}_pct_read_roof"] = round((bw_eff / m_info["roof_read_gbs"]) * 100.0, 1)
                if ppt_list and tps > 0:
                    mean_w = statistics.mean(ppt_list)
                    summary[mk][f"{side}_mean_ppt_w"] = round(mean_w, 2)
                    summary[mk][f"{side}_j_per_tok"] = round(mean_w / tps, 3)
    if "pp512" in summary:
        for side in ("a", "b"):
            tps = summary["pp512"][f"{side}_median"]
            summary["pp512"][f"{side}_ttft_ms"] = round((512.0 / tps) * 1000.0, 1) if tps > 0 else None

    return {
        "experiment": name,
        "model": model_key,
        "kv_dtype": kv_dtype,
        "arm_a": arm_a.name,
        "arm_b": arm_b.name,
        "lm_a": lm_a,
        "lm_b": lm_b,
        "max_vmswap_kb": {"a": a_swaps, "b": b_swaps},
        "power_caveat": "hwmon3 power1_average is PPT (total APU socket package power, not isolated GPU rail)",
        "summary": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["screen", "matrix"], required=True)
    parser.add_argument("--vk-winner", default="vk_coopmat_on", choices=["vk_coopmat_on", "vk_coopmat_off"])
    parser.add_argument("--rocm-winner", default="rocm_default", choices=["rocm_default", "rocm_hipblaslt"])
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "screen":
        run_screen(out_dir)
        return

    arms_map = {
        "vk_coopmat_on": ArmSpec("vk_coopmat_on", VK_BENCH, {"GGML_VK_DISABLE_COOPMAT": "0"}, []),
        "vk_coopmat_off": ArmSpec("vk_coopmat_off", VK_BENCH, {"GGML_VK_DISABLE_COOPMAT": "1"}, []),
        "rocm_default": ArmSpec("rocm_default", ROCM_BENCH, {"ROCBLAS_USE_HIPBLASLT": "0"}, []),
        "rocm_hipblaslt": ArmSpec("rocm_hipblaslt", ROCM_BENCH, {"ROCBLAS_USE_HIPBLASLT": "1"}, []),
        "rocm_no_graphs": ArmSpec("rocm_no_graphs", ROCM_BENCH, {"ROCBLAS_USE_HIPBLASLT": "0", "GGML_CUDA_DISABLE_GRAPHS": "1"}, []),
    }
    vk_win = arms_map[args.vk_winner]
    rocm_win = arms_map[args.rocm_winner]

    out_path = out_dir / "phase1_matrix.json"
    results: list[dict[str, Any]] = []

    def _save(item: dict[str, Any]) -> None:
        results.append(item)
        out_path.write_text(json.dumps(results, indent=2))

    # 1. Vulkan coopmat ON vs OFF on Gemma4-26B (F16 KV; Qwen38 was <0.3% in N=2 screen)
    _save(
        run_ab_ba(
            "gemma4-26b_vk_coopmat_ab",
            "gemma4-26b",
            arms_map["vk_coopmat_on"],
            arms_map["vk_coopmat_off"],
            kv_dtype="f16",
            include_d4096=True,
        )
    )

    # 2. ROCm default vs hipBLASLt & Graphs ON vs OFF
    _save(
        run_ab_ba(
            "gemma4-26b_rocm_hipblaslt_ab",
            "gemma4-26b",
            arms_map["rocm_default"],
            arms_map["rocm_hipblaslt"],
            kv_dtype="f16",
            include_d4096=True,
        )
    )
    _save(
        run_ab_ba(
            "qwen38-27b_rocm_hipblaslt_ab",
            "qwen38-27b",
            arms_map["rocm_default"],
            arms_map["rocm_hipblaslt"],
            kv_dtype="f16",
            include_d4096=False,
        )
    )
    _save(
        run_ab_ba(
            "gemma4-26b_rocm_graphs_ab",
            "gemma4-26b",
            arms_map["rocm_default"],
            arms_map["rocm_no_graphs"],
            kv_dtype="f16",
            include_d4096=False,
        )
    )

    # 3. Winning Vulkan vs Winning ROCm across all 3 models, both F16 and Q8_0 KV
    for m_key in ["gemma4-26b", "qwen38-27b", "qwen36-35b"]:
        for kv in ["f16", "q8_0"]:
            _save(
                run_ab_ba(
                    f"{m_key}_vk_vs_rocm_{kv}",
                    m_key,
                    vk_win,
                    rocm_win,
                    kv_dtype=kv,
                    include_d4096=True,
                )
            )

    # 4. Linux UMA mmap check (-lm none vs -lm mmap) on Qwen3.6-35B (26 GiB > 16 GiB carve-out)
    _save(
        run_ab_ba(
            "qwen36-35b_vk_lm_none_vs_mmap",
            "qwen36-35b",
            vk_win,
            vk_win,
            kv_dtype="q8_0",
            lm_a="none",
            lm_b="mmap",
            include_d4096=False,
        )
    )
    _save(
        run_ab_ba(
            "qwen36-35b_rocm_lm_none_vs_mmap",
            "qwen36-35b",
            rocm_win,
            rocm_win,
            kv_dtype="q8_0",
            lm_a="none",
            lm_b="mmap",
            include_d4096=False,
        )
    )

    print(f"Saved {len(results)} experiments to {out_path}", flush=True)


if __name__ == "__main__":
    main()
