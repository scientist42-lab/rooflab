#!/usr/bin/env python3
"""
rooflab step-audit: 1-command live in-graph per-step bandwidth & Baustein profiler.
Runs llama.cpp (`llama-bench` / `llama-server` resolved via PATH or `--runner`)
with ORION_CUDA_GSTEP_PROF under serialized GPU lock (`ulimit -c 0`,
`CUDA_DEVICE_ORDER=PCI_BUS_ID`, descendant-PID `VmSwap=0` check, NVML P2/P0 clock probe)
and invokes `rooflab.step_render` in-process for complete Baustein conservation
(`|residual|/T_wall < 1.0%`, `Eff_BW_wall` vs P2/P0, L2/SMEM <4MB, Compute/FA).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
try:
    import resource
except ImportError:
    resource = None  # type: ignore[assignment]
import shutil
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .step_render import render_step_audit_artifacts

DEFAULT_LOCK = "/tmp/orion_rtx3090.lock"


def _resolve_runner(runner: Optional[str]) -> str:
    """Resolve explicit runner path/command or locate llama-bench/llama-server on PATH."""
    if runner:
        if os.path.exists(runner):
            return runner
        if os.path.sep not in runner:
            found = shutil.which(runner)
            if found:
                return found
        raise FileNotFoundError(f"Step-audit runner binary not found: {runner}")

    for env_key in ("ROOFLAB_LLAMA_BENCH", "ROOFLAB_STEP_AUDIT_RUNNER"):
        env_val = os.environ.get(env_key, "").strip()
        if env_val:
            if os.path.exists(env_val):
                return env_val
            found = shutil.which(env_val)
            if found:
                return found

    for cand in ("llama-bench", "llama-server"):
        found = shutil.which(cand)
        if found:
            return found

    raise FileNotFoundError(
        "No step-audit runner binary found on PATH (pass --runner <path> or install llama-bench / llama-server)"
    )


def _is_llama_bench(bin_path: str) -> bool:
    return Path(bin_path).name == "llama-bench"


def _extract_live_tps(stdout_text: str) -> float:
    # Try JSON array emitted by llama-bench -o json first
    start = stdout_text.find("[")
    end = stdout_text.rfind("]")
    if start != -1 and end > start:
        try:
            rows = json.loads(stdout_text[start : end + 1])
            if isinstance(rows, list):
                for r in rows:
                    if isinstance(r, dict) and int(r.get("n_gen", 0)) > 0 and float(r.get("avg_ts", 0)) > 0:
                        return float(r["avg_ts"])
        except Exception:
            pass
    m = re.search(r"SPEED_TPS:\s*([0-9]+(?:\.[0-9]+)?)", stdout_text)
    if m:
        return float(m.group(1))
    m2 = re.search(r"eval time\s*=.*?([0-9]+(?:\.[0-9]+)?)\s*tokens per second", stdout_text)
    if m2:
        return float(m2.group(1))
    return 0.0


def _read_proc_vmswap_kb(pid: int, proc_root: str = "/proc") -> int:
    try:
        status_path = Path(proc_root) / str(pid) / "status"
        for ln in status_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.startswith("VmSwap:"):
                return int(ln.split()[1])
    except (OSError, ValueError, IndexError):
        return 0
    return 0


def _find_descendant_pids(root_pid: int, proc_root: str = "/proc") -> List[int]:
    """Collect root_pid and all descendant PIDs from /proc/<pid>/stat."""
    children: Dict[int, List[int]] = {}
    proc_dir = Path(proc_root)
    try:
        entries = list(proc_dir.iterdir())
    except OSError:
        return [root_pid]

    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            stat_txt = (entry / "stat").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        rparen = stat_txt.rfind(")")
        if rparen == -1:
            continue
        rest = stat_txt[rparen + 2 :].split()
        if len(rest) < 2:
            continue
        try:
            ppid = int(rest[1])
        except ValueError:
            continue
        children.setdefault(ppid, []).append(pid)

    visited: set[int] = set()
    queue: List[int] = [root_pid]
    out: List[int] = []
    while queue:
        cur = queue.pop(0)
        if cur in visited:
            continue
        visited.add(cur)
        out.append(cur)
        queue.extend(children.get(cur, ()))
    return out


def _read_process_tree_vmswap_kb(root_pid: int, proc_root: str = "/proc") -> Tuple[int, List[int]]:
    """Measure VmSwap (kB) across the actual child inference PIDs under a wrapper PID."""
    pids = _find_descendant_pids(root_pid, proc_root=proc_root)
    total_kb = sum(_read_proc_vmswap_kb(pid, proc_root=proc_root) for pid in pids)
    return total_kb, pids


def probe_supported_mem_clocks_nvidia_smi(gpu_index: str) -> List[float]:
    """Query real VBIOS supported memory clocks via nvidia-smi -q -d SUPPORTED_CLOCKS."""
    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    try:
        p = subprocess.run(
            ["nvidia-smi", "-i", str(gpu_index), "-q", "-d", "SUPPORTED_CLOCKS"],
            env=env,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if p.returncode != 0 or not p.stdout:
            return []
        vals: set[float] = set()
        for m in re.finditer(r"^\s*Memory\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*MHz\s*$", p.stdout, re.MULTILINE):
            vals.add(float(m.group(1)))
        return sorted(vals, reverse=True)
    except Exception:
        return []


def probe_gpu_clocks_nvidia_smi(gpu_index: str) -> Dict[str, Any]:
    """Query live NVML/nvidia-smi memory/SM clocks, P-state, and VBIOS supported clocks."""
    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    try:
        p = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                str(gpu_index),
                "--query-gpu=name,pstate,clocks.mem,clocks.max.mem,clocks.gr,clocks.max.gr,power.draw,power.limit",
                "--format=csv,noheader,nounits",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if p.returncode != 0 or not p.stdout.strip():
            return {}
        parts = [x.strip() for x in p.stdout.strip().splitlines()[0].split(",")]
        if len(parts) < 8:
            return {}

        def _f(v: str) -> float:
            try:
                return float(v)
            except Exception:
                return 0.0

        supported_mem = probe_supported_mem_clocks_nvidia_smi(str(gpu_index))
        max_mem = _f(parts[3])
        p0_supported = max(supported_mem) if supported_mem else max_mem
        return {
            "name": parts[0],
            "pstate": parts[1],
            "live_mem_mhz": _f(parts[2]),
            "max_mem_mhz": p0_supported if p0_supported > 0 else max_mem,
            "supported_mem_clocks_mhz": supported_mem,
            "p0_supported_mem_mhz": p0_supported,
            "live_gr_mhz": _f(parts[4]),
            "max_gr_mhz": _f(parts[5]),
            "power_draw_w": _f(parts[6]),
            "power_limit_w": _f(parts[7]),
        }
    except Exception:
        return {}


def _enforce_no_core() -> None:
    if resource is not None and hasattr(resource, "RLIMIT_CORE"):
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def run_step_diff(
    path_a: str,
    path_b: str,
    *,
    out_md: Optional[str] = None,
    out_json: Optional[str] = None,
    bw_cliff_pct: float = 15.0,
    reg_us_threshold: float = 30.0,
    min_step_pct: float = 0.5,
    label_a: str = "baseline",
    label_b: str = "candidate",
) -> dict:
    """Compare two GSTEP JSON captures and flag fusion drop-offs, BW cliffs, and regressions."""
    from .step_diff import diff_step_audits, render_step_diff_markdown

    diff = diff_step_audits(
        path_a,
        path_b,
        bw_cliff_pct=bw_cliff_pct,
        reg_us_threshold=reg_us_threshold,
        min_step_pct=min_step_pct,
        label_a=label_a,
        label_b=label_b,
    )
    if out_md:
        Path(out_md).write_text(render_step_diff_markdown(diff), encoding="utf-8")
    if out_json:
        Path(out_json).write_text(json.dumps(diff, indent=2) + "\n", encoding="utf-8")
    return diff


def run_step_audit(
    model_or_json: str,
    *,
    out_md: Optional[str] = None,
    out_png: Optional[str] = None,
    out_json: Optional[str] = None,
    out_summary_json: Optional[str] = None,
    model_name: Optional[str] = None,
    live_tps: float = 0.0,
    n_predict: int = 40,
    n_prompt: int = 32,
    kv_dtype: str = "q8_0",
    mode: str = "greedy",
    cuda_device: str = "1",
    runner: Optional[str] = None,
    lock_file: str = DEFAULT_LOCK,
    timeout_s: int = 120,
    vlm_xray: Optional[str] = None,
    p0_mem_mhz: float = 0.0,
    l2_bw_gbps: float = 2950.0,
    extra_env: Optional[Dict[str, str]] = None,
    extra_args: Optional[Sequence[str]] = None,
    allow_no_warmup: bool = False,
) -> dict:
    src = Path(model_or_json)
    if not src.exists():
        raise FileNotFoundError(f"Input not found: {model_or_json}")

    if src.suffix.lower() == ".json":
        with open(src, encoding="utf-8") as f:
            raw = json.load(f)
        if "steps" in raw and ("tot_cal_us" in raw or "sum_cal_us" in raw):
            render_step_audit_artifacts(
                single_json=str(src),
                model_name=model_name or src.stem,
                live_tps=live_tps,
                out_md=out_md,
                out_png=out_png or None,
                out_json=out_summary_json,
                vlm_xray_path=vlm_xray,
                p0_mem_mhz=p0_mem_mhz,
                l2_bw_gbps=l2_bw_gbps,
            )
        else:
            render_step_audit_artifacts(
                manifest_json=str(src),
                out_md=out_md,
                out_png=out_png or None,
                out_json=out_summary_json,
                vlm_xray_path=vlm_xray,
                p0_mem_mhz=p0_mem_mhz,
                l2_bw_gbps=l2_bw_gbps,
            )
        return {
            "mode": "render_only",
            "input": str(src),
            "out_md": out_md,
            "out_png": out_png,
            "out_summary_json": out_summary_json,
        }

    if not allow_no_warmup:
        for arg in extra_args or ():
            if str(arg).strip() == "--no-warmup":
                raise ValueError("Steady-state step-audit rejects --no-warmup (cold-start contamination)")
        for ev in (extra_env or {}).values():
            if "--no-warmup" in str(ev):
                raise ValueError("Steady-state step-audit rejects --no-warmup in extra_env")

    bin_path = _resolve_runner(runner)
    gstep_json = out_json or os.path.join(tempfile.gettempdir(), f"gstep_{src.stem}.json")
    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(cuda_device)
    env["ORION_CUDA_GSTEP_PROF"] = gstep_json
    bin_dir = str(Path(bin_path).resolve().parent)
    old_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{bin_dir}:{old_ld}" if old_ld else bin_dir
    if extra_env:
        for ek, ev in extra_env.items():
            env[str(ek)] = str(ev)

    if _is_llama_bench(bin_path):
        inner_cmd = [
            bin_path,
            "-m", str(src),
            "-dev", "CUDA0",
            "-ngl", "99",
            "-fa", "1",
            "-ctk", kv_dtype,
            "-ctv", kv_dtype,
            "-p", str(int(n_prompt)),
            "-n", str(int(n_predict)),
            "-r", "2",
            "-o", "json",
            *[str(a) for a in (extra_args or ())],
        ]
    else:
        inner_cmd = [bin_path, str(src), mode, str(int(n_predict)), *[str(a) for a in (extra_args or ())]]

    if os.name != "nt" and shutil.which("flock") and shutil.which("timeout"):
        cmd = ["flock", lock_file, "timeout", f"{int(timeout_s)}s", *inner_cmd]
    else:
        cmd = list(inner_cmd)
    peak_swap_kb = 0
    clock_sample: Dict[str, Any] = {}
    t_start = time.monotonic()

    # Redirect runner output to temp files instead of PIPE to prevent 64 KiB pipe buffer deadlocks.
    with (
        tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace") as stdout_f,
        tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace") as stderr_f,
    ):
        popen_kwargs: Dict[str, Any] = {
            "env": env,
            "stdout": stdout_f,
            "stderr": stderr_f,
        }
        if os.name != "nt" and resource is not None:
            popen_kwargs["preexec_fn"] = _enforce_no_core
        proc = subprocess.Popen(cmd, **popen_kwargs)
        while proc.poll() is None:
            if (time.monotonic() - t_start) > float(timeout_s):
                proc.kill()
                proc.wait()
                raise TimeoutError(f"Step-audit runner exceeded timeout ({timeout_s}s)")
            tree_swap_kb, _ = _read_process_tree_vmswap_kb(proc.pid)
            peak_swap_kb = max(peak_swap_kb, tree_swap_kb)
            if not clock_sample and (time.monotonic() - t_start) > 1.5:
                clock_sample = probe_gpu_clocks_nvidia_smi(str(cuda_device))
            time.sleep(0.05)
        proc.wait()
        stdout_f.seek(0)
        stderr_f.seek(0)
        stdout_txt = stdout_f.read()
        stderr_txt = stderr_f.read()

    if proc.returncode != 0:
        raise RuntimeError(
            f"step-audit capture failed (rc={proc.returncode}):\n"
            f"{stderr_txt[-1200:]}\n{stdout_txt[-1200:]}"
        )
    if peak_swap_kb > 0:
        raise RuntimeError(f"VmSwap hygiene violation during step-audit: peak_vmswap_kb={peak_swap_kb}")
    if not os.path.exists(gstep_json):
        raise RuntimeError(f"ORION_CUDA_GSTEP_PROF did not produce {gstep_json}")

    if not clock_sample:
        clock_sample = probe_gpu_clocks_nvidia_smi(str(cuda_device))

    # Inject live NVML/SUPPORTED_CLOCKS observation into gstep JSON cleanly
    with open(gstep_json, encoding="utf-8") as f:
        raw = json.load(f)
    if clock_sample.get("live_mem_mhz") or clock_sample.get("supported_mem_clocks_mhz"):
        if clock_sample.get("live_mem_mhz"):
            raw["live_mem_mhz"] = clock_sample["live_mem_mhz"]
        if clock_sample.get("max_mem_mhz") or raw.get("mem_clock_mhz"):
            raw["max_mem_mhz"] = clock_sample.get("max_mem_mhz", raw.get("mem_clock_mhz"))
        if clock_sample.get("supported_mem_clocks_mhz"):
            raw["supported_mem_clocks_mhz"] = clock_sample["supported_mem_clocks_mhz"]
        raw["pstate_during_run"] = clock_sample.get("pstate", "")
        with open(gstep_json, "w", encoding="utf-8") as f:
            json.dump(raw, f)

    measured_tps = live_tps if live_tps > 0 else _extract_live_tps(stdout_txt + "\n" + stderr_txt)
    disp_name = model_name or src.stem

    render_step_audit_artifacts(
        single_json=gstep_json,
        model_name=disp_name,
        live_tps=measured_tps,
        out_md=out_md,
        out_png=out_png or None,
        out_json=out_summary_json,
        vlm_xray_path=vlm_xray,
        p0_mem_mhz=p0_mem_mhz,
        l2_bw_gbps=l2_bw_gbps,
    )

    return {
        "mode": "live_capture",
        "model": str(src),
        "model_name": disp_name,
        "runner": bin_path,
        "gstep_json": gstep_json,
        "out_md": out_md,
        "out_png": out_png,
        "out_summary_json": out_summary_json,
        "live_tps": measured_tps,
        "peak_vmswap_kb": peak_swap_kb,
        "gpu_name": raw.get("gpu_name"),
        "mem_clock_mhz": raw.get("mem_clock_mhz"),
        "live_mem_mhz": raw.get("live_mem_mhz"),
        "max_mem_mhz": raw.get("max_mem_mhz"),
        "bus_peak_gbps": raw.get("bus_peak_gbps"),
        "measured_ro_stream_gbps": raw.get("measured_ro_stream_gbps"),
        "tot_cal_us": raw.get("tot_cal_us"),
        "n_steps": raw.get("n_steps"),
    }
