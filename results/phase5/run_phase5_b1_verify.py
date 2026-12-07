#!/usr/bin/env python3
"""Phase 5 Step 3 (B1): Strict N=6 AB/BA Verification of GATED_DELTA_NET_CPY Zero-Copy Fusion."""

from __future__ import annotations

import os
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
PHASE4_DIR = REPO_ROOT / "results" / "phase4"
if str(PHASE4_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE4_DIR))

from rooflab.stats_gate import ab_stats_to_dict, analyze_paired_ab  # noqa: E402
import run_phase4_verify as p4  # noqa: E402

PHASE5_DIR = REPO_ROOT / "results" / "phase5"
P4_BIN_DIR = Path("/tmp/vk_p4_bin")
B1_BIN_DIR = Path(os.environ.get("LLAMA_CPP_ROOT", "/path/to/llama.cpp")) / "build-vk/bin"

SPEC_MODELS = [
    p4.SPEC_MODELS[0],  # Qwen3.8-27B + DFlash2 K=6
    p4.SPEC_MODELS[2],  # Qwen3.6-35B + MTP K=2
]

BENCH_MODELS = [
    {
        "key": "qwen38_27b",
        "name": "Qwen3.8-27B",
        "path": os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf"),
        "p_list": "7,8",
        "workloads": ["tg128_d0", "pp7", "pp8"],
    },
    {
        "key": "qwen36_35b",
        "name": "Qwen3.6-35B",
        "path": "/mnt/models/ai-stack-models/qwen36-35b-a3b-mtp/Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf",
        "p_list": "3",
        "workloads": ["tg128_d0", "pp3"],
    },
]


def _run_llama_bench_once(bin_dir: Path, model_path: str, p_list: str, reps: int = 5) -> dict[str, dict[str, Any]]:
    cmd = [
        str(bin_dir / "llama-bench"),
        "-m", model_path,
        "-ngl", "99",
        "-fa", "1",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-b", "2048",
        "-ub", "512",
        "-p", p_list,
        "-n", "128",
        "-r", str(reps),
        "-o", "json",
    ]
    proc = subprocess.run(cmd, env=p4._vk_env(bin_dir), capture_output=True, text=True, check=True, timeout=600)
    txt = proc.stdout.strip()
    start = txt.find("[")
    if start < 0:
        raise RuntimeError(f"Unexpected llama-bench output: {txt[:300]}")
    rows = json.loads(txt[start:])
    parsed: dict[str, dict[str, Any]] = {}
    for row in rows:
        n_prompt = int(row.get("n_prompt", 0))
        n_gen = int(row.get("n_gen", 0))
        if n_prompt > 0 and n_gen == 0:
            key = f"pp{n_prompt}"
        elif n_gen > 0 and n_prompt == 0:
            key = f"tg{n_gen}_d0"
        else:
            key = f"p{n_prompt}_n{n_gen}"
        if key not in parsed:
            parsed[key] = {
                "avg_ts": float(row.get("avg_ts", 0.0)),
                "stddev_ts": float(row.get("stddev_ts", 0.0)),
                "samples_ts": [float(x) for x in (row.get("samples_ts") or [])],
            }
    return parsed


def verify_llama_bench() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for bm in BENCH_MODELS:
        print(f"\n=== [B1 llama-bench AB] {bm['name']} ===", flush=True)
        p4._wait_gpu_idle()
        a_res = _run_llama_bench_once(P4_BIN_DIR, bm["path"], bm["p_list"], reps=5)
        p4._wait_gpu_idle()
        b_res = _run_llama_bench_once(B1_BIN_DIR, bm["path"], bm["p_list"], reps=5)
        w_out: dict[str, Any] = {}
        for wl in bm["workloads"]:
            if wl not in a_res or wl not in b_res:
                continue
            a_avg = a_res[wl]["avg_ts"]
            b_avg = b_res[wl]["avg_ts"]
            delta_pct = ((b_avg - a_avg) / a_avg) * 100.0 if a_avg > 0 else 0.0
            w_out[wl] = {
                "p4_avg_ts": round(a_avg, 2),
                "b1_avg_ts": round(b_avg, 2),
                "p4_std_ts": round(a_res[wl]["stddev_ts"], 2),
                "b1_std_ts": round(b_res[wl]["stddev_ts"], 2),
                "delta_pct": round(delta_pct, 2),
            }
            print(f"  {wl:8s}: {a_avg:7.2f} -> {b_avg:7.2f} t/s ({delta_pct:+6.2f}%)", flush=True)
        out[bm["key"]] = w_out
    return out


def verify_spec_e2e_n6() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for sm in SPEC_MODELS:
        print(f"\n=== [Phase 5 B1 N=6 AB/BA Speculative E2E] {sm['name']} ===", flush=True)
        spec_parity: list[dict[str, Any]] = []
        a_parity: dict[str, dict[str, Any]] = {}
        b_parity: dict[str, dict[str, Any]] = {}
        log_a = PHASE5_DIR / f"_tmp_b1_{sm['key']}_parity_p4.log"
        log_b = PHASE5_DIR / f"_tmp_b1_{sm['key']}_parity_b1.log"
        with p4._ManagedVkServer(P4_BIN_DIR, sm["path"], sm["spec_args"], log_a):
            p4._complete(p4.WARMUP_PROMPT, n_predict=8)
            for pid, ptxt in p4.PROMPTS:
                a_parity[pid] = p4._complete(ptxt, with_probs=True, n_predict=128)
        with p4._ManagedVkServer(B1_BIN_DIR, sm["path"], sm["spec_args"], log_b):
            p4._complete(p4.WARMUP_PROMPT, n_predict=8)
            for pid, ptxt in p4.PROMPTS:
                b_parity[pid] = p4._complete(ptxt, with_probs=False, n_predict=128)
        log_a.unlink(missing_ok=True)
        log_b.unlink(missing_ok=True)
        for pid, _ in p4.PROMPTS:
            rec = p4._compare_outputs(a_parity[pid], b_parity[pid], sm["key"], pid)
            spec_parity.append(rec)
            print(f"  parity {pid:18s}: {rec['verdict']} (t_diff={rec['t_diff']}, sha_match={rec.get('sha256_match')})", flush=True)

        a_tps: list[float] = []
        b_tps: list[float] = []
        a_pwr: list[float] = []
        b_pwr: list[float] = []
        a_df: list[float] = []
        b_df: list[float] = []
        a_acc: list[float] = []
        b_acc: list[float] = []
        pairs: list[dict[str, Any]] = []
        max_swap_kb = 0

        for idx, order in enumerate(p4.PAIR_ORDERS):
            first = ("p4_base", P4_BIN_DIR) if order == "AB" else ("b1_patched", B1_BIN_DIR)
            second = ("b1_patched", B1_BIN_DIR) if order == "AB" else ("p4_base", P4_BIN_DIR)
            prec: dict[str, Any] = {"pair": idx, "order": order}

            for arm_name, bdir in (first, second):
                slog = PHASE5_DIR / f"_tmp_b1_{sm['key']}_{arm_name}_{idx}.log"
                with p4._ManagedVkServer(bdir, sm["path"], sm["spec_args"], slog) as srv:
                    p4._complete(p4.WARMUP_PROMPT, n_predict=8)
                    assert srv.proc is not None
                    with p4._WindowTelemetry(srv.proc.pid) as tel:
                        tot_toks = 0
                        tot_ms = 0.0
                        tot_dn = 0
                        tot_da = 0
                        for pid, ptxt in p4.PROMPTS:
                            resp = p4._complete(ptxt, with_probs=False, n_predict=128)
                            tim = resp.get("timings") or {}
                            tot_toks += int(tim.get("predicted_n", len(resp.get("tokens") or [])))
                            tot_ms += float(tim.get("predicted_ms", 0.0))
                            tot_dn += int(tim.get("draft_n", 0))
                            tot_da += int(tim.get("draft_n_accepted", 0))
                    tsum = tel.summary()
                slog.unlink(missing_ok=True)
                max_swap_kb = max(max_swap_kb, int(tsum.get("max_vm_swap_kb", 0)))
                tps = (tot_toks / (tot_ms / 1000.0)) if tot_ms > 0 else 0.0
                acc = (tot_da / tot_dn) if tot_dn > 0 else None
                pw = tsum.get("socket_power_w_mean")
                jpt = round(pw / tps, 4) if (pw is not None and tps > 0) else None
                prec[arm_name] = {
                    "tps": round(tps, 3),
                    "accept_rate": round(acc, 4) if acc is not None else None,
                    "j_per_tok": jpt,
                    "telemetry": tsum,
                }
                if arm_name == "p4_base":
                    a_tps.append(tps)
                    if pw is not None:
                        a_pwr.append(float(pw))
                    if tsum.get("df_dram_read_gbps_mean") is not None:
                        a_df.append(float(tsum["df_dram_read_gbps_mean"]))
                    if acc is not None:
                        a_acc.append(acc)
                else:
                    b_tps.append(tps)
                    if pw is not None:
                        b_pwr.append(float(pw))
                    if tsum.get("df_dram_read_gbps_mean") is not None:
                        b_df.append(float(tsum["df_dram_read_gbps_mean"]))
                    if acc is not None:
                        b_acc.append(acc)

            pairs.append(prec)
            print(
                f"  pair {idx} ({order}): P4={prec['p4_base']['tps']:.2f} t/s vs "
                f"B1={prec['b1_patched']['tps']:.2f} t/s",
                flush=True,
            )

        st = ab_stats_to_dict(analyze_paired_ab(a_tps, b_tps, higher_is_better=True, pair_orders=p4.PAIR_ORDERS))
        a_mean = statistics.mean(a_tps)
        b_mean = statistics.mean(b_tps)
        delta_pct = ((b_mean - a_mean) / a_mean) * 100.0
        a_pw_m = round(statistics.mean(a_pwr), 2) if a_pwr else None
        b_pw_m = round(statistics.mean(b_pwr), 2) if b_pwr else None
        a_j = round(a_pw_m / a_mean, 4) if (a_pw_m and a_mean > 0) else None
        b_j = round(b_pw_m / b_mean, 4) if (b_pw_m and b_mean > 0) else None
        a_df_m = round(statistics.mean(a_df), 2) if a_df else None
        b_df_m = round(statistics.mean(b_df), 2) if b_df else None
        print(
            f"  E2E N=6: {a_mean:.2f} -> {b_mean:.2f} t/s ({delta_pct:+.2f}%) "
            f"[p={st['perm_p_two_sided']:.4f}, 95%CI=({st['t_ci95_low_pct']:+.2f}%, {st['t_ci95_high_pct']:+.2f}%), "
            f"{st['stat_verdict']}, J/tok={a_j}->{b_j}, swap={max_swap_kb} kB]",
            flush=True,
        )
        out[sm["key"]] = {
            "name": sm["name"],
            "n_pairs": len(p4.PAIR_ORDERS),
            "p4_tps_values": [round(x, 3) for x in a_tps],
            "b1_tps_values": [round(x, 3) for x in b_tps],
            "p4_mean_tps": round(a_mean, 3),
            "b1_mean_tps": round(b_mean, 3),
            "p4_median_tps": round(statistics.median(a_tps), 3),
            "b1_median_tps": round(statistics.median(b_tps), 3),
            "p4_min_max": [round(min(a_tps), 2), round(max(a_tps), 2)],
            "b1_min_max": [round(min(b_tps), 2), round(max(b_tps), 2)],
            "p4_std": round(statistics.stdev(a_tps), 3),
            "b1_std": round(statistics.stdev(b_tps), 3),
            "delta_pct": round(delta_pct, 2),
            "p4_accept_rate": round(statistics.mean(a_acc), 4) if a_acc else None,
            "b1_accept_rate": round(statistics.mean(b_acc), 4) if b_acc else None,
            "p4_mean_socket_w": a_pw_m,
            "b1_mean_socket_w": b_pw_m,
            "p4_j_per_tok": a_j,
            "b1_j_per_tok": b_j,
            "p4_df_gbps_mean": a_df_m,
            "b1_df_gbps_mean": b_df_m,
            "max_vm_swap_kb": max_swap_kb,
            "parity": spec_parity,
            "ab_stats": st,
            "pairs": pairs,
        }
    return out


def main() -> int:
    PHASE5_DIR.mkdir(parents=True, exist_ok=True)
    result = {
        "spec_e2e_n6": verify_spec_e2e_n6(),
        "llama_bench": verify_llama_bench(),
    }
    (PHASE5_DIR / "b1_gdn_zero_copy_ab.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
