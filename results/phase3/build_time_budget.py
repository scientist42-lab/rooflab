#!/usr/bin/env python3
"""Phase 3.1: Hardware-Timestamped Vulkan Time Budgets + True COOPMAT-ON pp512 Check."""

from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE3_DIR = REPO_ROOT / "results" / "phase3"
VK_BENCH = os.path.join(os.environ.get("LLAMA_CPP_ROOT", "/path/to/llama.cpp"), "build-vk/bin/llama-bench")
ROCM_BENCH = os.path.join(os.environ.get("LLAMA_CPP_ROOT", "/path/to/llama.cpp"), "build-rocm/bin/llama-bench")

MODELS = [
    {
        "key": "gemma4_26b",
        "name": "Gemma-4-26B",
        "path": os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "coder-candidates/gemma4-26b-a4b-qat/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf"),
        "exact_active_mib": 2088.3,
        "stream_roof_gbps": 237.31,
    },
    {
        "key": "qwen36_35b",
        "name": "Qwen3.6-35B",
        "path": "/mnt/models/ai-stack-models/qwen36-35b-a3b-mtp/Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf",
        "exact_active_mib": 2749.2,
        "stream_roof_gbps": 234.92,
    },
]


def clean_vk_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)
    # Explicitly ensure GGML_VK_DISABLE_COOPMAT is NOT present (ggml-vulkan checks !getenv)
    env.pop("GGML_VK_DISABLE_COOPMAT", None)
    env["VK_ICD_FILENAMES"] = "/usr/share/vulkan/icd.d/radeon_icd.json"
    if extra:
        env.update(extra)
    return env


def classify_op(op_name: str) -> str:
    # Priority order: kv_and_state, weight_read, non_weight_kernels
    if any(k in op_name for k in ("FLASH_ATTN_EXT", "GATED_DELTA_NET", "SSM_CONV", "SET_ROWS", "CONCAT")):
        return "kv_and_state_us"
    if any(k in op_name for k in ("MUL_MAT_ID_VEC", "MUL_MAT_ID_MUL", "MUL_MAT_VEC", "MUL_MAT_ADD")):
        # Small f32 GEMV attention score ops (e.g. m<=256 or k=64) inside multi-op chains are KV/attn state or non-weight; check pure weight types vs small f32
        if "MUL_MAT_VEC f32" in op_name and ("m=64 " in op_name or "m=256 " in op_name or "m=32 " in op_name or "m=1 " in op_name or "m=128 " in op_name):
            # Only GATED_DELTA_NET/SSM_CONV/ROPE small f32 projections or tiny attn projections; wait check carefully:
            if "m=128 n=1 k=2816" in op_name or "m=256 n=1 k=2048" in op_name:
                return "weight_read_us"  # router / ssm gate projections
            return "non_weight_kernels_us"
        return "weight_read_us"
    return "non_weight_kernels_us"


def parse_last_vulkan_timings(stderr_stdout: str) -> dict[str, Any]:
    blocks = stderr_stdout.split("Vulkan Timings:")
    if len(blocks) < 2:
        raise RuntimeError("No 'Vulkan Timings:' block found in PERF_LOGGER output")
    last = blocks[-1]
    buckets = {
        "weight_read_us": 0.0,
        "kv_and_state_us": 0.0,
        "non_weight_kernels_us": 0.0,
    }
    ops: list[dict[str, Any]] = []
    total_gpu_us = 0.0
    line_re = re.compile(r"^(.+?):\s+(\d+)\s+x\s+([0-9.]+)\s+us\s+=\s+([0-9.]+)\s+us")
    tot_re = re.compile(r"^Total time:\s+([0-9.]+)\s+us\.")
    for line in last.splitlines():
        s = line.strip()
        m_tot = tot_re.match(s)
        if m_tot:
            total_gpu_us = float(m_tot.group(1))
            break
        m = line_re.match(s)
        if not m:
            continue
        op_name = m.group(1).strip()
        count = int(m.group(2))
        per_us = float(m.group(3))
        sum_us = float(m.group(4))
        bucket = classify_op(op_name)
        buckets[bucket] += sum_us
        ops.append({
            "op": op_name,
            "count": count,
            "per_call_us": round(per_us, 3),
            "sum_us": round(sum_us, 3),
            "bucket": bucket,
        })
    ops.sort(key=lambda x: x["sum_us"], reverse=True)
    return {
        "gpu_total_us": round(total_gpu_us, 2),
        "buckets_us": {k: round(v, 2) for k, v in buckets.items()},
        "top_ops": ops[:15],
        "all_ops_count": len(ops),
    }


def run_bench_json(cmd: list[str], env: dict[str, str]) -> list[dict[str, Any]]:
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180, check=True)
    return json.loads(res.stdout)


def main() -> None:
    PHASE3_DIR.mkdir(parents=True, exist_ok=True)
    budgets: dict[str, Any] = {}

    for m in MODELS:
        print(f"[3.1] Profiling {m['name']} ...", flush=True)
        # 1) Non-logger E2E baselines at d=0 and d=4096 (true COOPMAT ON)
        rows = run_bench_json(
            [
                VK_BENCH, "-m", m["path"], "-ngl", "99", "-fa", "1",
                "-ctk", "q8_0", "-ctv", "q8_0", "-lm", "none",
                "-p", "0", "-n", "128", "-d", "0,4096", "-r", "3", "-o", "json",
            ],
            clean_vk_env(),
        )
        e2e = {}
        for r in rows:
            d_val = int(r.get("n_depth", 0))
            ms_tok = (float(r["avg_ns"]) / 1e6) / max(1, int(r["n_gen"]))
            e2e[f"d{d_val}"] = {
                "tok_s": round(float(r["avg_ts"]), 2),
                "ms_per_tok": round(ms_tok, 3),
                "us_per_tok": round(ms_tok * 1000.0, 1),
            }

        # 2) Vulkan PERF_LOGGER timestamps
        perf_cmd = [
            VK_BENCH, "-m", m["path"], "-ngl", "99", "-fa", "1",
            "-ctk", "q8_0", "-ctv", "q8_0", "-lm", "none",
            "-p", "0", "-n", "32", "-r", "1",
        ]
        perf_res = subprocess.run(
            perf_cmd,
            env=clean_vk_env({"GGML_VK_PERF_LOGGER": "1", "GGML_VK_PERF_LOGGER_CONCURRENT": "1"}),
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
        parsed = parse_last_vulkan_timings(perf_res.stdout + "\n" + perf_res.stderr)
        e2e_d0_us = e2e["d0"]["us_per_tok"]
        gpu_tot_us = parsed["gpu_total_us"]
        host_tax_us = round(max(0.0, e2e_d0_us - gpu_tot_us), 2)

        stream_floor_us = round((m["exact_active_mib"] * (1024 ** 2) / (m["stream_roof_gbps"] * 1e9)) * 1e6, 1)
        full_buckets = dict(parsed["buckets_us"])
        full_buckets["host_launch_tax_us"] = host_tax_us
        pct_of_e2e = {
            k.replace("_us", "_pct"): round((v / e2e_d0_us) * 100.0, 2)
            for k, v in full_buckets.items()
        }

        budgets[m["key"]] = {
            "name": m["name"],
            "exact_active_mib": m["exact_active_mib"],
            "stream_roof_gbps": m["stream_roof_gbps"],
            "stream_floor_us": stream_floor_us,
            "stream_floor_tps": round(1e6 / stream_floor_us, 2),
            "e2e": e2e,
            "gpu_total_us": gpu_tot_us,
            "buckets_us": full_buckets,
            "buckets_pct_of_e2e": pct_of_e2e,
            "reclaimable_gap_us": round(e2e_d0_us - stream_floor_us, 1),
            "top_ops": parsed["top_ops"],
            "all_ops_count": parsed["all_ops_count"],
        }
        print(
            f"  {m['name']}: e2e_d0={e2e_d0_us:.1f}us ({e2e['d0']['tok_s']} t/s), "
            f"stream_floor={stream_floor_us}us ({budgets[m['key']]['stream_floor_tps']} t/s), "
            f"weight={full_buckets['weight_read_us']}us ({pct_of_e2e['weight_read_pct']}%), "
            f"kv_state={full_buckets['kv_and_state_us']}us ({pct_of_e2e['kv_and_state_pct']}%), "
            f"non_weight={full_buckets['non_weight_kernels_us']}us ({pct_of_e2e['non_weight_kernels_pct']}%), "
            f"host_tax={host_tax_us}us ({pct_of_e2e['host_launch_tax_pct']}%)",
            flush=True,
        )

    # 3) True COOPMAT-ON Vulkan RADV vs ROCm HIP pp512 check (documenting GGML_VK_DISABLE_COOPMAT=0 env bug)
    pp_targets = [
        ("gemma4_26b", "Gemma-4-26B", os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "coder-candidates/gemma4-26b-a4b-qat/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf")),
        ("qwen38_27b", "Qwen3.8-27B", os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf")),
        ("qwen36_35b", "Qwen3.6-35B", "/mnt/models/ai-stack-models/qwen36-35b-a3b-mtp/Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf"),
    ]
    pp512_audit: dict[str, Any] = {}
    for k, name, path in pp_targets:
        vk_r = run_bench_json(
            [VK_BENCH, "-m", path, "-ngl", "99", "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0", "-lm", "none", "-p", "512", "-n", "0", "-r", "3", "-o", "json"],
            clean_vk_env(),
        )[0]
        rocm_r = run_bench_json(
            [ROCM_BENCH, "-m", path, "-ngl", "99", "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0", "-lm", "none", "-p", "512", "-n", "0", "-r", "3", "-o", "json"],
            os.environ.copy(),
        )[0]
        vk_tps = round(float(vk_r["avg_ts"]), 2)
        rocm_tps = round(float(rocm_r["avg_ts"]), 2)
        pp512_audit[k] = {
            "name": name,
            "vk_coopmat_true_on_pp512_tps": vk_tps,
            "rocm_hip_pp512_tps": rocm_tps,
            "vk_vs_rocm_pct": round(((vk_tps - rocm_tps) / rocm_tps) * 100.0, 2),
        }
        print(f"  [pp512 audit] {name}: Vulkan(true COOPMAT ON)={vk_tps} t/s vs ROCm={rocm_tps} t/s ({pp512_audit[k]['vk_vs_rocm_pct']:+.2f}%)", flush=True)

    out = {
        "phase": "3.1",
        "note": "In Phase 1, setting GGML_VK_DISABLE_COOPMAT=0 accidentally disabled coopmat because ggml-vulkan.cpp checks `!getenv(\"GGML_VK_DISABLE_COOPMAT\")` regardless of value. True COOPMAT-ON Vulkan pp512 baselines are recorded below.",
        "time_budgets": budgets,
        "pp512_true_coopmat_audit": pp512_audit,
    }
    out_p = PHASE3_DIR / "time_budgets.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
