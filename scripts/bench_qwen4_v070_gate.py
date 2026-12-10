#!/usr/bin/env python3
"""Same-harness N=6 counterbalanced AB/BA gate for Qwen4-35B-A3B v0.7.0 and --ple precision audit.

Pure Python stdlib (zero third-party dependencies). Designed to run directly on a
Linux CUDA workstation with strict hardware hygiene:
  - Counterbalanced AB,BA,AB,BA,AB,BA schedule via rooflab.stats_gate
  - Per-run NVML telemetry (VRAM MiB, GPU board power W, J/tok) when libnvidia-ml is available
  - Process RSS, VmSwap == 0 kB assertion, and /proc/<pid>/stat major page-fault (majflt) tracking
  - Optional --ple-arms sweep via llama-server (--ple IQ4_NL vs Q8_0 vs BF16 engram shards)
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rooflab.stats_gate import ab_stats_to_dict, analyze_paired_ab  # noqa: E402

DEFAULT_PLE_PROMPT = (
    "Derive the Euler-Lagrange equation from Hamilton's principle of stationary action "
    "in classical mechanics, showing every integration-by-parts step clearly."
)


def _read_nvml_snapshot(gpu_index: int) -> dict[str, Any] | None:
    try:
        nvml = ctypes.CDLL("libnvidia-ml.so.1")
        if nvml.nvmlInit_v2() != 0:
            return None
        handle = ctypes.c_void_p()
        if nvml.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(gpu_index), ctypes.byref(handle)) != 0:
            nvml.nvmlShutdown()
            return None
        power_mw = ctypes.c_uint(0)
        rc_p = nvml.nvmlDeviceGetPowerUsage(handle, ctypes.byref(power_mw))
        energy_mj = ctypes.c_ulonglong(0)
        rc_e = nvml.nvmlDeviceGetTotalEnergyConsumption(handle, ctypes.byref(energy_mj))
        temp_c = ctypes.c_uint(0)
        rc_t = nvml.nvmlDeviceGetTemperature(handle, ctypes.c_uint(0), ctypes.byref(temp_c))
        mem_clk = ctypes.c_uint(0)
        rc_m = nvml.nvmlDeviceGetClockInfo(handle, ctypes.c_uint(2), ctypes.byref(mem_clk))
        nvml.nvmlShutdown()
        return {
            "power_w": round(power_mw.value / 1000.0, 2) if rc_p == 0 else None,
            "energy_mj": int(energy_mj.value) if rc_e == 0 else None,
            "temp_c": int(temp_c.value) if rc_t == 0 else None,
            "mem_clk_mhz": int(mem_clk.value) if rc_m == 0 else None,
        }
    except Exception:
        return None


def _read_proc_mem_and_faults(pid: int) -> dict[str, int]:
    out = {"vm_rss_kb": 0, "vm_swap_kb": 0, "majflt": 0}
    try:
        status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace")
        for line in status.splitlines():
            if line.startswith("VmRSS:"):
                out["vm_rss_kb"] = int(line.split()[1])
            elif line.startswith("VmSwap:"):
                out["vm_swap_kb"] = int(line.split()[1])
    except OSError:
        pass
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        rparen = stat.rfind(")")
        if rparen >= 0:
            fields = stat[rparen + 2 :].split()
            if len(fields) > 9:
                out["majflt"] = int(fields[9])
    except OSError:
        pass
    return out


def _parse_llama_bench_json(stdout: str) -> list[dict[str, Any]]:
    text = stdout.strip()
    start = text.find("[")
    end = text.rfind("]")
    if start < 0 or end <= start:
        raise ValueError(f"Could not find JSON array in llama-bench output:\n{text[:500]}")
    return json.loads(text[start : end + 1])


def _sanitize_label_path(path: str | None) -> str:
    if not path or path.lower() == "default":
        return "default"
    return Path(path).name


def _run_bench_once(
    binary: str,
    model_path: str,
    *,
    gpu_index: int,
    n_gen: int,
    n_prompt: int,
    n_depth: int,
    reps: int,
    kv_dtype: str,
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    cmd = [
        binary,
        "-m",
        model_path,
        "-ngl",
        "99",
        "-fa",
        "1",
        "-ctk",
        kv_dtype,
        "-ctv",
        kv_dtype,
        "-p",
        str(n_prompt),
        "-n",
        str(n_gen),
        "-d",
        str(n_depth),
        "-r",
        str(reps),
        "-o",
        "json",
    ]

    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    if extra_env:
        env.update(extra_env)

    nv_before = _read_nvml_snapshot(gpu_index)
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    peak_rss_kb = 0
    peak_swap_kb = 0
    peak_majflt = 0
    while proc.poll() is None:
        m = _read_proc_mem_and_faults(proc.pid)
        peak_rss_kb = max(peak_rss_kb, m["vm_rss_kb"])
        peak_swap_kb = max(peak_swap_kb, m["vm_swap_kb"])
        peak_majflt = max(peak_majflt, m["majflt"])
        time.sleep(0.1)
    stdout, stderr = proc.communicate()
    elapsed_s = time.perf_counter() - t0
    nv_after = _read_nvml_snapshot(gpu_index)

    if proc.returncode != 0:
        raise RuntimeError(
            f"llama-bench failed (rc={proc.returncode}) for {Path(binary).name}:\n{stderr[-1000:]}"
        )

    rows = _parse_llama_bench_json(stdout)
    tg_row = next((r for r in rows if int(r.get("n_gen", 0)) == n_gen and int(r.get("n_prompt", 0)) == 0), None)
    pp_row = next((r for r in rows if int(r.get("n_prompt", 0)) == n_prompt and int(r.get("n_gen", 0)) == 0), None)

    energy_delta_mj = None
    if nv_before and nv_after and nv_before.get("energy_mj") is not None and nv_after.get("energy_mj") is not None:
        diff = int(nv_after["energy_mj"]) - int(nv_before["energy_mj"])
        if diff >= 0:
            energy_delta_mj = diff

    return {
        "binary": Path(binary).name,
        "ple_path": "default",
        "tg_tps": float(tg_row["avg_ts"]) if tg_row else None,
        "tg_stddev": float(tg_row.get("stddev_ts", 0.0)) if tg_row else None,
        "pp_tps": float(pp_row["avg_ts"]) if pp_row else None,
        "elapsed_s": round(elapsed_s, 3),
        "peak_rss_mib": round(peak_rss_kb / 1024.0, 1),
        "peak_vmswap_kb": peak_swap_kb,
        "peak_majflt": peak_majflt,
        "nvml_before": nv_before,
        "nvml_after": nv_after,
        "energy_delta_mj": energy_delta_mj,
    }


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run_ple_server_once(
    server_bin: str,
    model_path: str,
    *,
    gpu_index: int,
    n_gen: int,
    reps: int,
    kv_dtype: str,
    ple_path: str | None = None,
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run PLE shard benchmark via llama-server (llama-bench does not accept --ple)."""
    port = _find_free_port()
    cmd = [
        server_bin,
        "-m",
        model_path,
        "-ngl",
        "99",
        "-fa",
        "on",
        "-ctk",
        kv_dtype,
        "-ctv",
        kv_dtype,
        "--lazy-mode",
        "auto",
        "-c",
        "4096",
        "-np",
        "1",
        "--no-webui",
        "--no-cache-prompt",
        "--cache-ram",
        "0",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    if ple_path and ple_path.lower() != "default":
        cmd.extend(["--ple", ple_path])

    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    bin_dir = str(Path(server_bin).resolve().parent)
    old_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{bin_dir}:{old_ld}" if old_ld else bin_dir
    if extra_env:
        env.update(extra_env)

    log_fd, log_path_str = tempfile.mkstemp(prefix="rooflab_ple_srv_", suffix=".log")
    log_path = Path(log_path_str)
    log_fh = os.fdopen(log_fd, "w+", encoding="utf-8", errors="replace")

    nv_before = _read_nvml_snapshot(gpu_index)
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, text=True, env=env)

    peak_rss_kb = 0
    peak_swap_kb = 0
    peak_majflt = 0
    tg_samples: list[float] = []
    pp_samples: list[float] = []

    def _sample_proc() -> None:
        nonlocal peak_rss_kb, peak_swap_kb, peak_majflt
        m = _read_proc_mem_and_faults(proc.pid)
        peak_rss_kb = max(peak_rss_kb, m["vm_rss_kb"])
        peak_swap_kb = max(peak_swap_kb, m["vm_swap_kb"])
        peak_majflt = max(peak_majflt, m["majflt"])

    try:
        health_url = f"http://127.0.0.1:{port}/health"
        deadline = time.monotonic() + 180.0
        ready = False
        while time.monotonic() < deadline:
            _sample_proc()
            rc = proc.poll()
            if rc is not None:
                log_fh.flush()
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                raise RuntimeError(f"llama-server exited early (rc={rc}):\n{tail}")
            try:
                with urllib.request.urlopen(health_url, timeout=1.5) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(0.4)
        if not ready:
            raise TimeoutError("llama-server did not become healthy within 180s")

        # 1 warmup + reps timed completions
        for rep_idx in range(reps + 1):
            body = json.dumps({
                "model": "local",
                "messages": [{"role": "user", "content": DEFAULT_PLE_PROMPT}],
                "temperature": 0.0,
                "top_k": 1,
                "seed": 42,
                "max_tokens": n_gen,
                "cache_prompt": False,
                "stream": False,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=180.0) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            _sample_proc()
            if rep_idx == 0:
                continue
            timings = raw.get("timings") or {}
            pred_n = timings.get("predicted_n")
            pred_ms = timings.get("predicted_ms")
            prompt_n = timings.get("prompt_n")
            prompt_ms = timings.get("prompt_ms")
            if isinstance(pred_n, int) and isinstance(pred_ms, (int, float)) and pred_ms > 0:
                tg_samples.append(float(pred_n) / (float(pred_ms) / 1000.0))
            if isinstance(prompt_n, int) and isinstance(prompt_ms, (int, float)) and prompt_ms > 0:
                pp_samples.append(float(prompt_n) / (float(prompt_ms) / 1000.0))
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
        try:
            log_fh.close()
        except Exception:
            pass
        try:
            log_path.unlink(missing_ok=True)
        except OSError:
            pass

    elapsed_s = time.perf_counter() - t0
    nv_after = _read_nvml_snapshot(gpu_index)
    energy_delta_mj = None
    if nv_before and nv_after and nv_before.get("energy_mj") is not None and nv_after.get("energy_mj") is not None:
        diff = int(nv_after["energy_mj"]) - int(nv_before["energy_mj"])
        if diff >= 0:
            energy_delta_mj = diff

    tg_mean = (sum(tg_samples) / len(tg_samples)) if tg_samples else None
    pp_mean = (sum(pp_samples) / len(pp_samples)) if pp_samples else None

    return {
        "binary": Path(server_bin).name,
        "ple_path": _sanitize_label_path(ple_path),
        "tg_tps": round(tg_mean, 3) if tg_mean is not None else None,
        "pp_tps": round(pp_mean, 3) if pp_mean is not None else None,
        "elapsed_s": round(elapsed_s, 3),
        "peak_rss_mib": round(peak_rss_kb / 1024.0, 1),
        "peak_vmswap_kb": peak_swap_kb,
        "peak_majflt": peak_majflt,
        "nvml_before": nv_before,
        "nvml_after": nv_after,
        "energy_delta_mj": energy_delta_mj,
    }


def _parse_ple_arms(raw: str) -> list[tuple[str, str]]:
    arms: list[tuple[str, str]] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Expected LABEL=PATH in --ple-arms, got {item!r}")
        label, path = item.split("=", 1)
        arms.append((label.strip(), path.strip()))
    return arms


def _assert_mem_hygiene(run_res: dict[str, Any], *, ctx: str, strict_majflt: bool) -> None:
    if int(run_res.get("peak_vmswap_kb", 0)) > 0:
        raise RuntimeError(
            f"VmSwap hygiene violation in {ctx}: peak_vmswap_kb={run_res['peak_vmswap_kb']}"
        )
    if strict_majflt and int(run_res.get("peak_majflt", 0)) > 0:
        raise RuntimeError(
            f"Major page-fault violation in {ctx}: peak_majflt={run_res['peak_majflt']}"
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Counterbalanced N=6 AB/BA gate for Qwen4-35B-A3B v0.7.0 and --ple precision verification."
    )
    ap.add_argument("--model", required=True, help="Path to Qwen4-35B-A3B shard-1 GGUF")
    ap.add_argument("--stock-bin", default=None, help="Path to stock llama.cpp b12631 llama-bench")
    ap.add_argument("--cand-bin", required=True, help="Path to candidate v0.7.0 llama-bench")
    ap.add_argument(
        "--server-bin",
        default=None,
        help="Path to candidate v0.7.0 llama-server for --ple-arms (defaults to sibling of --cand-bin).",
    )
    ap.add_argument("--gpu-index", type=int, default=0, help="CUDA device index (PCI_BUS_ID ordering)")
    ap.add_argument("--pairs", type=int, default=6, help="Counterbalanced AB/BA pairs (default: 6)")
    ap.add_argument("--n-gen", type=int, default=128, help="Decode tokens per bench rep (default: 128)")
    ap.add_argument("--n-prompt", type=int, default=512, help="Prompt tokens per bench rep (default: 512)")
    ap.add_argument("--n-depth", type=int, default=0, help="KV depth offset (default: 0)")
    ap.add_argument("--reps", type=int, default=3, help="Repetitions per call (default: 3)")
    ap.add_argument("--kv-dtype", default="q8_0", choices=["q8_0", "f16", "q4_0"])
    ap.add_argument(
        "--ple-arms",
        default=None,
        help="Optional comma-separated LABEL=PATH list (run via --server-bin, e.g. IQ4_NL=default,Q8_0=/path/engram-Q8_0.gguf_file)",
    )
    ap.add_argument("--strict-majflt", action="store_true", help="Fail if any run observes peak_majflt > 0.")
    ap.add_argument("--max-perm-p", type=float, default=0.03125, help="Max sign-flip p-value for stock_vs_cand_tg pass (default: 0.03125).")
    ap.add_argument("--out", default=None, help="Optional JSON output report path")
    args = ap.parse_args(argv)

    if not Path(args.model).is_file():
        print(f"ERROR: model not found: {args.model}", file=sys.stderr)
        return 2
    if not Path(args.cand_bin).is_file():
        print(f"ERROR: --cand-bin not found: {args.cand_bin}", file=sys.stderr)
        return 2
    if args.stock_bin and not Path(args.stock_bin).is_file():
        print(f"ERROR: --stock-bin not found: {args.stock_bin}", file=sys.stderr)
        return 2

    server_bin_path = Path(args.server_bin) if args.server_bin else Path(args.cand_bin).parent / "llama-server"
    if args.ple_arms and not server_bin_path.is_file():
        print(f"ERROR: --ple-arms requires llama-server binary, not found: {server_bin_path}", file=sys.stderr)
        return 2

    report: dict[str, Any] = {
        "schema_version": "1.1",
        "model": Path(args.model).name,
        "gpu_index": int(args.gpu_index),
        "pairs": int(args.pairs),
        "n_gen": int(args.n_gen),
        "n_prompt": int(args.n_prompt),
        "kv_dtype": args.kv_dtype,
    }

    orders = ["AB" if i % 2 == 0 else "BA" for i in range(int(args.pairs))]
    gate_failed = False

    # 1. Direct Stock vs Candidate same-harness AB/BA gate
    if args.stock_bin:
        off_vals: list[float] = []
        on_vals: list[float] = []
        pair_logs: list[dict[str, Any]] = []
        for idx, order in enumerate(orders):
            if order == "AB":
                r_off = _run_bench_once(
                    args.stock_bin, args.model, gpu_index=args.gpu_index,
                    n_gen=args.n_gen, n_prompt=args.n_prompt, n_depth=args.n_depth,
                    reps=args.reps, kv_dtype=args.kv_dtype,
                )
                r_on = _run_bench_once(
                    args.cand_bin, args.model, gpu_index=args.gpu_index,
                    n_gen=args.n_gen, n_prompt=args.n_prompt, n_depth=args.n_depth,
                    reps=args.reps, kv_dtype=args.kv_dtype,
                    extra_env={"ORION_DISABLE_R2_SM86": "1"},
                )
            else:
                r_on = _run_bench_once(
                    args.cand_bin, args.model, gpu_index=args.gpu_index,
                    n_gen=args.n_gen, n_prompt=args.n_prompt, n_depth=args.n_depth,
                    reps=args.reps, kv_dtype=args.kv_dtype,
                    extra_env={"ORION_DISABLE_R2_SM86": "1"},
                )
                r_off = _run_bench_once(
                    args.stock_bin, args.model, gpu_index=args.gpu_index,
                    n_gen=args.n_gen, n_prompt=args.n_prompt, n_depth=args.n_depth,
                    reps=args.reps, kv_dtype=args.kv_dtype,
                )
            _assert_mem_hygiene(r_off, ctx=f"stock_vs_cand pair {idx} off", strict_majflt=args.strict_majflt)
            _assert_mem_hygiene(r_on, ctx=f"stock_vs_cand pair {idx} on", strict_majflt=args.strict_majflt)
            if r_off["tg_tps"] is None or r_on["tg_tps"] is None:
                raise RuntimeError(f"Missing tg_tps in pair {idx}")
            off_vals.append(r_off["tg_tps"])
            on_vals.append(r_on["tg_tps"])
            pair_logs.append({"pair": idx, "order": order, "off": r_off, "on": r_on})

        st = analyze_paired_ab(off_vals, on_vals, higher_is_better=True, pair_orders=orders)
        stats_dict = ab_stats_to_dict(st)
        stock_cand_pass = bool(st.perm_p_two_sided <= float(args.max_perm_p) and st.mean_on > st.mean_off)
        if not stock_cand_pass:
            gate_failed = True
        report["stock_vs_cand_tg"] = {
            "orders": orders,
            "off_tps": off_vals,
            "on_tps": on_vals,
            "stats": stats_dict,
            "gate_passed": stock_cand_pass,
            "max_perm_p": float(args.max_perm_p),
            "pairs": pair_logs,
        }

    # 2. Optional PLE precision sweep via llama-server (--ple IQ4_NL vs Q8_0 vs BF16)
    if args.ple_arms:
        arms = _parse_ple_arms(args.ple_arms)
        if len(arms) < 2:
            raise ValueError("--ple-arms requires at least 2 LABEL=PATH entries")
        base_label, base_ple = arms[0]
        ple_results: dict[str, Any] = {}
        for cand_label, cand_ple in arms[1:]:
            base_vals: list[float] = []
            cand_vals: list[float] = []
            logs: list[dict[str, Any]] = []
            for idx, order in enumerate(orders):
                if order == "AB":
                    rb = _run_ple_server_once(
                        str(server_bin_path), args.model, gpu_index=args.gpu_index,
                        n_gen=args.n_gen, reps=args.reps, kv_dtype=args.kv_dtype,
                        ple_path=base_ple, extra_env={"ORION_DISABLE_R2_SM86": "1"},
                    )
                    rc = _run_ple_server_once(
                        str(server_bin_path), args.model, gpu_index=args.gpu_index,
                        n_gen=args.n_gen, reps=args.reps, kv_dtype=args.kv_dtype,
                        ple_path=cand_ple, extra_env={"ORION_DISABLE_R2_SM86": "1"},
                    )
                else:
                    rc = _run_ple_server_once(
                        str(server_bin_path), args.model, gpu_index=args.gpu_index,
                        n_gen=args.n_gen, reps=args.reps, kv_dtype=args.kv_dtype,
                        ple_path=cand_ple, extra_env={"ORION_DISABLE_R2_SM86": "1"},
                    )
                    rb = _run_ple_server_once(
                        str(server_bin_path), args.model, gpu_index=args.gpu_index,
                        n_gen=args.n_gen, reps=args.reps, kv_dtype=args.kv_dtype,
                        ple_path=base_ple, extra_env={"ORION_DISABLE_R2_SM86": "1"},
                    )
                _assert_mem_hygiene(rb, ctx=f"ple {base_label} pair {idx}", strict_majflt=args.strict_majflt)
                _assert_mem_hygiene(rc, ctx=f"ple {cand_label} pair {idx}", strict_majflt=args.strict_majflt)
                if rb["tg_tps"] is None or rc["tg_tps"] is None:
                    raise RuntimeError(f"Missing tg_tps in PLE pair {idx}")
                base_vals.append(rb["tg_tps"])
                cand_vals.append(rc["tg_tps"])
                logs.append({"pair": idx, "order": order, base_label: rb, cand_label: rc})
            st_ple = analyze_paired_ab(base_vals, cand_vals, higher_is_better=True, pair_orders=orders)
            ple_results[f"{base_label}_vs_{cand_label}"] = {
                "orders": orders,
                "base_tps": base_vals,
                "cand_tps": cand_vals,
                "stats": ab_stats_to_dict(st_ple),
                "max_peak_majflt": max(
                    max(int(p[base_label]["peak_majflt"]), int(p[cand_label]["peak_majflt"]))
                    for p in logs
                ),
                "pairs": logs,
            }
        report["ple_precision_audit"] = ple_results

    out_json = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(out_json + "\n", encoding="utf-8")
    print(out_json)
    return 1 if gate_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
