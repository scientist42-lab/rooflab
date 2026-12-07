#!/usr/bin/env python3
"""Phase 5 Step 2 (A1): Strict N=6 AB/BA Verification of Gemma-4-26B MTP Q8_0 vs Q4_0 Draft."""

from __future__ import annotations

import json
import os
import statistics
import sys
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
BIN_DIR = Path("/tmp/vk_p4_bin")
TARGET_MODEL = os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "coder-candidates/gemma4-26b-a4b-qat/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf")
Q8_DRAFT = os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "coder-candidates/gemma4-26b-a4b-qat/MTP/gemma-4-26B-A4B-it-Q8_0-MTP.gguf")
Q4_DRAFT = "/tmp/g4_mtp_candidates/g4_q4_0_all.gguf"

PROMPTS = p4.PROMPTS
WARMUP_PROMPT = p4.WARMUP_PROMPT
PAIR_ORDERS = p4.PAIR_ORDERS


def _draft_args(draft_path: str, k_max: int = 3) -> list[str]:
    return [
        "--spec-type", "draft-mtp",
        "-md", draft_path,
        "--spec-draft-n-max", str(k_max),
        "--spec-draft-n-min", "1",
    ]


def main() -> int:
    PHASE5_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Untimed greedy parity audit (with_probs=True on Q8 baseline for logprob check if ever needed)
    parity_rows: list[dict[str, Any]] = []
    q8_resps: dict[str, dict[str, Any]] = {}
    q4_resps: dict[str, dict[str, Any]] = {}
    log_a = PHASE5_DIR / "_tmp_a1_parity_q8.log"
    log_b = PHASE5_DIR / "_tmp_a1_parity_q4.log"
    with p4._ManagedVkServer(BIN_DIR, TARGET_MODEL, _draft_args(Q8_DRAFT, 3), log_a):
        p4._complete(WARMUP_PROMPT, n_predict=8)
        for pid, ptxt in PROMPTS:
            q8_resps[pid] = p4._complete(ptxt, with_probs=True, n_predict=128)
    with p4._ManagedVkServer(BIN_DIR, TARGET_MODEL, _draft_args(Q4_DRAFT, 3), log_b):
        p4._complete(WARMUP_PROMPT, n_predict=8)
        for pid, ptxt in PROMPTS:
            q4_resps[pid] = p4._complete(ptxt, with_probs=False, n_predict=128)
    log_a.unlink(missing_ok=True)
    log_b.unlink(missing_ok=True)

    for pid, _ in PROMPTS:
        rec = p4._compare_outputs(q8_resps[pid], q4_resps[pid], "gemma4_a1_q4_0", pid)
        parity_rows.append(rec)
        print(f"  parity {pid:18s}: {rec['verdict']} (t_diff={rec['t_diff']}, sha_match={rec.get('sha256_match')})", flush=True)

    # 2. Symmetric N=6 AB/BA pairs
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

    for idx, order in enumerate(PAIR_ORDERS):
        first = ("q8_base", Q8_DRAFT) if order == "AB" else ("q4_draft", Q4_DRAFT)
        second = ("q4_draft", Q4_DRAFT) if order == "AB" else ("q8_base", Q8_DRAFT)
        prec: dict[str, Any] = {"pair": idx, "order": order}

        for arm_name, dpath in (first, second):
            slog = PHASE5_DIR / f"_tmp_a1_{arm_name}_{idx}.log"
            with p4._ManagedVkServer(BIN_DIR, TARGET_MODEL, _draft_args(dpath, 3), slog) as srv:
                p4._complete(WARMUP_PROMPT, n_predict=8)
                assert srv.proc is not None
                with p4._WindowTelemetry(srv.proc.pid) as tel:
                    tot_toks = 0
                    tot_ms = 0.0
                    tot_dn = 0
                    tot_da = 0
                    for pid, ptxt in PROMPTS:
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
            if arm_name == "q8_base":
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
            f"  pair {idx} ({order}): Q8={prec['q8_base']['tps']:.2f} t/s (acc={prec['q8_base']['accept_rate']}) vs "
            f"Q4={prec['q4_draft']['tps']:.2f} t/s (acc={prec['q4_draft']['accept_rate']})",
            flush=True,
        )

    ab = ab_stats_to_dict(analyze_paired_ab(a_tps, b_tps, higher_is_better=True, pair_orders=PAIR_ORDERS))
    a_mean = statistics.mean(a_tps)
    b_mean = statistics.mean(b_tps)
    delta_pct = ((b_mean - a_mean) / a_mean) * 100.0
    a_med = statistics.median(a_tps)
    b_med = statistics.median(b_tps)
    a_pwr_mean = statistics.mean(a_pwr) if a_pwr else None
    b_pwr_mean = statistics.mean(b_pwr) if b_pwr else None
    a_j = round(a_pwr_mean / a_mean, 4) if a_pwr_mean else None
    b_j = round(b_pwr_mean / b_mean, 4) if b_pwr_mean else None

    result = {
        "model": "Gemma-4-26B + MTP K=3",
        "target_model": TARGET_MODEL,
        "draft_a": Q8_DRAFT,
        "draft_b": Q4_DRAFT,
        "q8_bytes": os.path.getsize(Q8_DRAFT),
        "q4_bytes": os.path.getsize(Q4_DRAFT),
        "parity": parity_rows,
        "pairs": pairs,
        "q8_tps_values": [round(x, 3) for x in a_tps],
        "q4_tps_values": [round(x, 3) for x in b_tps],
        "q8_mean_tps": round(a_mean, 3),
        "q4_mean_tps": round(b_mean, 3),
        "delta_pct": round(delta_pct, 2),
        "q8_median_tps": round(a_med, 3),
        "q4_median_tps": round(b_med, 3),
        "q8_min_max": [round(min(a_tps), 2), round(max(a_tps), 2)],
        "q4_min_max": [round(min(b_tps), 2), round(max(b_tps), 2)],
        "q8_std": round(statistics.stdev(a_tps), 3),
        "q4_std": round(statistics.stdev(b_tps), 3),
        "q8_accept_mean": round(statistics.mean(a_acc), 4) if a_acc else None,
        "q4_accept_mean": round(statistics.mean(b_acc), 4) if b_acc else None,
        "q8_power_w_mean": round(a_pwr_mean, 2) if a_pwr_mean else None,
        "q4_power_w_mean": round(b_pwr_mean, 2) if b_pwr_mean else None,
        "q8_j_per_tok": a_j,
        "q4_j_per_tok": b_j,
        "q8_df_gbps_mean": round(statistics.mean(a_df), 2) if a_df else None,
        "q4_df_gbps_mean": round(statistics.mean(b_df), 2) if b_df else None,
        "max_vm_swap_kb": max_swap_kb,
        "ab_stats": ab,
    }
    (PHASE5_DIR / "a1_gemma4_mtp_ab.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"SUMMARY A1 Gemma-4-26B + MTP K=3: {a_mean:.2f} -> {b_mean:.2f} t/s "
        f"({delta_pct:+.2f}%, p={ab['perm_p_two_sided']:.4f}, "
        f"95%CI=({ab['t_ci95_low_pct']:+.2f}%, {ab['t_ci95_high_pct']:+.2f}%), "
        f"{ab['stat_verdict']}, J/tok={a_j}->{b_j}, swap={max_swap_kb} kB)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
