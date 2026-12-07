#!/usr/bin/env python3
"""Helper for ROCm HIP Phase 3.2 microbench & N=2 llama-bench screens."""

from __future__ import annotations

import argparse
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
STOCK_BIN_DIR = Path("/tmp/rocm_stock_bin")
PATCHED_BIN_DIR = Path(os.environ.get("LLAMA_CPP_ROOT", "/path/to/llama.cpp")) / "build-rocm/bin"

MODELS = [
    {"key": "gemma4_26b", "name": "Gemma-4-26B", "path": os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "coder-candidates/gemma4-26b-a4b-qat/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf")},
    {"key": "qwen38_27b", "name": "Qwen3.8-27B", "path": os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf")},
    {"key": "qwen36_35b", "name": "Qwen3.6-35B", "path": "/mnt/models/ai-stack-models/qwen36-35b-a3b-mtp/Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf"},
]

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
PERF_LINE_RE = re.compile(
    r"^\s*(MUL_MAT(?:_ID)?\([^)]+\)):\s+\d+\s+runs\s+-\s+([\d.]+)\s+(us|ms)/run\s+-\s+[\d.]+\s+\w+/run\s+-\s+([\d.]+)\s+(GFLOPS|TFLOPS)"
)


def _rocm_env(bin_dir: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{bin_dir}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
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


def run_microbench(bin_dir: Path) -> dict[str, Any]:
    env = _rocm_env(bin_dir)
    cases: dict[str, dict[str, float]] = {}
    raw_chunks: list[str] = []
    for op, pat in (
        ("MUL_MAT", r"type_a=(q4_0|q4_K|q5_K|q6_K|q8_0|iq4_xs),type_b=f32,m=(4096|14336),n=(1|4|8),k=(4096|14336),.*"),
        ("MUL_MAT_ID", r"type_a=(q4_0|q4_K|q5_K|q6_K|q8_0|iq4_xs),type_b=f32,n_mats=128,n_used=8,b=0,m=768,n=(1|4|8),.*"),
    ):
        cmd = [str(bin_dir / "test-backend-ops"), "perf", "-b", "ROCm0", "-o", op, "-p", pat]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
        combined = res.stdout + "\n" + res.stderr
        raw_chunks.append(combined)
        if res.returncode != 0:
            raise RuntimeError(f"test-backend-ops perf {op} failed:\n{combined}")
        for line in combined.splitlines():
            clean = ANSI_RE.sub("", line).strip()
            m = PERF_LINE_RE.match(clean)
            if m:
                val = float(m.group(2))
                if m.group(3) == "ms":
                    val *= 1000.0
                tflops = float(m.group(4))
                if m.group(5) == "GFLOPS":
                    tflops /= 1000.0
                cases[m.group(1)] = {"us": val, "tflops": tflops}
    if not cases:
        sample = "\n".join(raw_chunks)[:1500]
        raise RuntimeError(f"Captured 0 microbench cases! Raw output sample:\n{sample}")
    return cases


def run_correctness(bin_dir: Path) -> bool:
    env = _rocm_env(bin_dir)
    for op in ("MUL_MAT", "MUL_MAT_ID"):
        cmd = [str(bin_dir / "test-backend-ops"), "test", "-b", "ROCm0", "-o", op]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
        if res.returncode != 0 or "OK" not in res.stdout:
            print(f"FAIL correctness {op}:\n{res.stdout[-1500:]}\n{res.stderr[-500:]}", flush=True)
            return False
        print(f"PASS correctness {op} ({bin_dir})", flush=True)
    return True


def run_llama_bench_once(bin_dir: Path, model_path: str) -> dict[str, float]:
    cmd = [
        str(bin_dir / "llama-bench"),
        "-m", model_path, "-ngl", "99", "-fa", "1",
        "-ctk", "q8_0", "-ctv", "q8_0", "-lm", "none",
        "-p", "512", "-n", "128", "-d", "0,4096", "-r", "2", "-o", "json",
    ]
    proc = subprocess.Popen(cmd, env=_rocm_env(bin_dir), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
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


def compare_microbench(stock_cases: dict[str, Any], patched_cases: dict[str, Any], label: str) -> dict[str, Any]:
    print(f"=== [ROCm Microbench: {label} vs stock] ===", flush=True)
    deltas: dict[str, Any] = {}
    for k, sv in stock_cases.items():
        if k not in patched_cases:
            continue
        pv = patched_cases[k]
        pct = ((sv["us"] - pv["us"]) / sv["us"]) * 100.0
        short = k.split(",bs=")[0].split(",nr=")[0]
        deltas[k] = {"stock_us": sv["us"], "patched_us": pv["us"], "speedup_pct": round(pct, 2)}
        print(f"  {short:62s}: {sv['us']:7.2f} -> {pv['us']:7.2f} us ({pct:+6.2f}%)", flush=True)
    return deltas


def run_paired_models(variants: list[tuple[str, Path]], label: str) -> dict[str, Any]:
    all_res: dict[str, Any] = {"models": {}}
    for m in MODELS:
        print(f"=== [{label} N=2 AB/BA] {m['name']} ===", flush=True)
        per_var: dict[str, list[dict[str, float]]] = {name: [] for name, _ in variants}
        for name, bdir in variants:
            per_var[name].append(run_llama_bench_once(bdir, m["path"]))
        for name, bdir in reversed(variants):
            per_var[name].append(run_llama_bench_once(bdir, m["path"]))

        stock_name = variants[0][0]
        stock_mean = {
            k: statistics.mean(r[k] for r in per_var[stock_name] if k in r)
            for k in ("tg128_d0", "tg128_d4096", "pp512")
        }
        summary: dict[str, Any] = {}
        for name, _ in variants:
            runs = per_var[name]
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
    return all_res


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--action", choices=["baseline", "stock-microbench", "microbench", "correctness", "screen"], required=True)
    parser.add_argument("--label", default="patched")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    PHASE3_DIR.mkdir(parents=True, exist_ok=True)
    if args.action == "stock-microbench":
        base_path = Path(args.out) if args.out else PHASE3_DIR / "phase3_2_rocm_baseline.json"
        data = json.loads(base_path.read_text(encoding="utf-8"))
        micro = run_microbench(STOCK_BIN_DIR)
        data["microbench"] = micro
        base_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"Updated {base_path} with {len(micro)} stock microbench cases.", flush=True)
        for k, v in micro.items():
            print(f"  {k.split(',bs=')[0].split(',m_v=')[0]:64s}: {v['us']:7.2f} us ({v['tflops']:.3f} TFLOPS)", flush=True)
        return 0

    if args.action == "baseline":
        micro = run_microbench(STOCK_BIN_DIR)
        print(f"Captured {len(micro)} stock microbench cases.", flush=True)
        models: dict[str, Any] = {}
        for m in MODELS:
            print(f"=== [Stock ROCm Baseline N=2] {m['name']} ===", flush=True)
            runs = [run_llama_bench_once(STOCK_BIN_DIR, m["path"]), run_llama_bench_once(STOCK_BIN_DIR, m["path"])]
            means = {
                k: round(statistics.mean(r[k] for r in runs if k in r), 3)
                for k in ("tg128_d0", "tg128_d4096", "pp512")
            }
            max_swap = max(int(r.get("vm_swap_kb", 0)) for r in runs)
            models[m["key"]] = {"runs": runs, "mean_tps": means, "max_vm_swap_kb": max_swap}
            print(
                f"  stock         : d0={means['tg128_d0']:6.2f} | d4k={means['tg128_d4096']:6.2f} | pp512={means['pp512']:7.2f} | swap={max_swap} kB",
                flush=True,
            )
        out_path = Path(args.out) if args.out else PHASE3_DIR / "phase3_2_rocm_baseline.json"
        out_path.write_text(json.dumps({"microbench": micro, "models": models}, indent=2), encoding="utf-8")
        print(f"Wrote {out_path}", flush=True)
        return 0

    if args.action == "correctness":
        return 0 if run_correctness(PATCHED_BIN_DIR) else 1

    if args.action == "microbench":
        base_path = PHASE3_DIR / "phase3_2_rocm_baseline.json"
        stock_micro = json.loads(base_path.read_text(encoding="utf-8"))["microbench"]
        patched_micro = run_microbench(PATCHED_BIN_DIR)
        deltas = compare_microbench(stock_micro, patched_micro, args.label)
        if args.out:
            Path(args.out).write_text(
                json.dumps({"label": args.label, "patched": patched_micro, "vs_stock": deltas}, indent=2),
                encoding="utf-8",
            )
        return 0

    if args.action == "screen":
        ok = run_correctness(PATCHED_BIN_DIR)
        if not ok:
            return 1
        base_path = PHASE3_DIR / "phase3_2_rocm_baseline.json"
        stock_micro = json.loads(base_path.read_text(encoding="utf-8"))["microbench"]
        patched_micro = run_microbench(PATCHED_BIN_DIR)
        micro_deltas = compare_microbench(stock_micro, patched_micro, args.label)
        paired = run_paired_models([("stock", STOCK_BIN_DIR), (args.label, PATCHED_BIN_DIR)], args.label)
        out_path = Path(args.out) if args.out else PHASE3_DIR / f"phase3_2_rocm_{args.label}_screen.json"
        out_path.write_text(
            json.dumps({"label": args.label, "microbench_vs_stock": micro_deltas, **paired}, indent=2),
            encoding="utf-8",
        )
        print(f"Wrote {out_path}", flush=True)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
