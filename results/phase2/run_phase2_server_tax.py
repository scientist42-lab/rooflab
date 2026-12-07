#!/usr/bin/env python3
"""Phase 2C: llama-bench vs real llama-server (c=1 HTTP/host tax & c=4 batching scaling) via rooflab bench-api."""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rooflab.perf_gate import PerfEventOpenCollector  # noqa: E402

PHASE1_DIR = REPO_ROOT / "results" / "phase1"
PHASE2_DIR = REPO_ROOT / "results" / "phase2"
LLAMA_SERVER_VK = os.path.join(os.environ.get("LLAMA_CPP_ROOT", "/path/to/llama.cpp"), "build-vk/bin/llama-server")
PORT = 18099
BASE_URL = f"http://127.0.0.1:{PORT}"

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


def wait_gpu_idle(max_pct: int = 15, timeout_s: float = 20.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        b = read_gpu_busy_pct()
        if b is None or b <= max_pct:
            return
        time.sleep(0.25)


def http_get_json(url: str, timeout_s: float = 2.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def bench_model_server(m: dict[str, Any]) -> dict[str, Any]:
    xray = json.loads(m["xray"].read_text())
    bench_tg128 = float(xray["backend_a"]["mean_tok_s"])  # backend_a is Vulkan_RADV (q8_0 KV)
    bench_ppt_w = float(xray["backend_a"]["mean_watts"])

    wait_gpu_idle()
    log_p = PHASE2_DIR / f"_tmp_srv_tax_{m['key']}.log"
    out_api_p = PHASE2_DIR / f"bench_api_{m['key']}.json"

    cmd_srv = [
        LLAMA_SERVER_VK,
        "-m", m["path"],
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "-ngl", "99",
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-lm", "none",
        "-c", "16384",
        "-np", "4",
        "--cache-reuse", "0",
        "--no-context-shift",
        "--metrics",
    ]

    log_f = log_p.open("w", encoding="utf-8")
    srv = subprocess.Popen(cmd_srv, stdout=log_f, stderr=subprocess.STDOUT, text=True, env=clean_vk_env())
    max_srv_swap_kb = 0
    active_ppt: list[float] = []
    all_ppt: list[float] = []
    stop_ev = threading.Event()

    try:
        t0 = time.monotonic()
        ready = False
        while time.monotonic() - t0 < 120.0:
            if srv.poll() is not None:
                log_f.flush()
                tail = log_p.read_text(errors="ignore").splitlines()[-20:]
                raise RuntimeError(f"llama-server failed rc={srv.returncode}: {' | '.join(tail)}")
            try:
                if http_get_json(f"{BASE_URL}/health").get("status") == "ok":
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.3)
        if not ready:
            raise TimeoutError("llama-server health timeout")

        max_srv_swap_kb = max(max_srv_swap_kb, read_vmswap_kb(srv.pid))

        def _poll() -> None:
            nonlocal max_srv_swap_kb
            while not stop_ev.is_set():
                max_srv_swap_kb = max(max_srv_swap_kb, read_vmswap_kb(srv.pid))
                ppt = read_hwmon_ppt_w()
                busy = read_gpu_busy_pct()
                if ppt is not None:
                    all_ppt.append(ppt)
                    if busy is not None and busy >= 50:
                        active_ppt.append(ppt)
                time.sleep(0.1)

        col = PerfEventOpenCollector(include_hw=False, include_uncore_imc=False, include_power_pmu=True)
        col.open()
        t_poll = threading.Thread(target=_poll, daemon=True)
        t_poll.start()
        t_bench0 = time.monotonic()

        env_api = os.environ.copy()
        env_api["PYTHONPATH"] = str(REPO_ROOT)
        cmd_api = [
            "/usr/bin/python3",
            "-m",
            "rooflab",
            "bench-api",
            "--url", f"{BASE_URL}/v1",
            "--concurrency", "1,4",
            "--max-tokens", "128",
            "--rounds", "3",
            "--warmup", "1",
            "--cache-mode", "cold",
            "--json",
            "--out", str(out_api_p),
        ]
        res_api = subprocess.run(cmd_api, cwd=str(REPO_ROOT), env=env_api, capture_output=True, text=True, timeout=300, check=False)
        dt_bench = time.monotonic() - t_bench0
        stop_ev.set()
        t_poll.join(timeout=2.0)
        pwr = col.read_summary(wall_s=dt_bench)
        col.close()

        if res_api.returncode != 0:
            raise RuntimeError(f"bench-api failed rc={res_api.returncode}: {res_api.stderr[-400:]}")
    finally:
        if srv.poll() is None:
            max_srv_swap_kb = max(max_srv_swap_kb, read_vmswap_kb(srv.pid))
            srv.terminate()
            try:
                srv.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                srv.kill()
                srv.wait(timeout=5.0)
        log_f.close()
        log_p.unlink(missing_ok=True)

    api_report = json.loads(out_api_p.read_text())
    levels = {int(lv["concurrency"]): lv for lv in api_report.get("levels", [])}
    c1 = levels[1]
    c4 = levels[4]
    c1_stream_tps = float(c1["per_stream_decode_tps"])
    c1_agg_tps = float(c1["aggregate_tps"])
    c4_stream_tps = float(c4["per_stream_decode_tps"])
    c4_agg_tps = float(c4["aggregate_tps"])
    c1_srv_tps = round(1000.0 / float(c1["server_predicted_ms_per_tok"]), 3) if c1.get("server_predicted_ms_per_tok") else None
    tax_vs_bench_pct = round(((c1_stream_tps - bench_tg128) / bench_tg128) * 100.0, 2)
    srv_tax_vs_bench_pct = round(((c1_srv_tps - bench_tg128) / bench_tg128) * 100.0, 2) if c1_srv_tps else None
    ppt_w = round(statistics.fmean(active_ppt), 2) if active_ppt else (round(statistics.fmean(all_ppt), 2) if all_ppt else None)

    return {
        "name": m["name"],
        "bench_api_file": str(out_api_p),
        "llama_bench_tg128_q8_tps": bench_tg128,
        "llama_bench_ppt_w": bench_ppt_w,
        "server_c1_stream_tps": c1_stream_tps,
        "server_c1_agg_tps": c1_agg_tps,
        "server_c1_internal_tps": c1_srv_tps,
        "server_c1_ttft_p50_ms": c1["ttft_p50_ms"],
        "server_c1_itl_p50_ms": c1["itl_p50_ms"],
        "http_host_tax_pct": tax_vs_bench_pct,
        "server_internal_vs_bench_pct": srv_tax_vs_bench_pct,
        "server_c4_stream_tps": c4_stream_tps,
        "server_c4_agg_tps": c4_agg_tps,
        "server_c4_ttft_p50_ms": c4["ttft_p50_ms"],
        "server_c4_scaling_vs_c1": c4["scaling_vs_c1"],
        "roofline_verdict": api_report.get("roofline_verdict"),
        "server_max_vm_swap_kb": max_srv_swap_kb,
        "bench_api_vm_swap_kb": api_report.get("vm_swap_kb"),
        "active_ppt_w": ppt_w,
        "rapl_pkg_w": pwr.get("rapl_avg_watts"),
        "rapl_core_w": pwr.get("rapl_core_watts"),
    }


def main() -> None:
    PHASE2_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {
        "phase": "2C",
        "hardware": "AMD Strix Halo gfx1151 / Radeon 8060S",
        "backend": "Vulkan_RADV",
        "kv_cache": "q8_0",
        "power_sensor_caveat": "hwmon3 power1_average (PPT) is APU socket package power; RAPL pkg+core logged over entire c=1,4 run.",
        "models": {},
    }
    for m in MODELS:
        print(f"[2C] Running rooflab bench-api on {m['name']} ...", flush=True)
        res = bench_model_server(m)
        out["models"][m["key"]] = res
        print(
            f"  {m['name']}: llama-bench={res['llama_bench_tg128_q8_tps']} t/s | "
            f"c=1 stream={res['server_c1_stream_tps']} t/s (internal={res['server_c1_internal_tps']}, tax={res['http_host_tax_pct']:+.2f}%) | "
            f"c=4 agg={res['server_c4_agg_tps']} t/s ({res['server_c4_scaling_vs_c1']}x) | "
            f"VmSwap={res['server_max_vm_swap_kb']}kB | verdict={res['roofline_verdict']['verdict']}",
            flush=True,
        )
    out_path = PHASE2_DIR / "server_tax_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
