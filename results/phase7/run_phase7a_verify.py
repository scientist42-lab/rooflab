#!/usr/bin/env python3
"""Phase 7A: Strict N=6 AB/BA Verification of Calibrated 32K d2t Sidecar (Qwen3.6) and Draft iq3_xxs (Gemma-4)."""

from __future__ import annotations

import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any

PHASE7_DIR = Path(__file__).resolve().parent
REPO_ROOT = PHASE7_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
PHASE4_DIR = REPO_ROOT / "results" / "phase4"
if str(PHASE4_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE4_DIR))

from rooflab.stats_gate import ab_stats_to_dict, analyze_paired_ab  # noqa: E402
import run_phase4_verify as p4  # noqa: E402

P6_BIN_DIR = Path(os.environ.get("P6_BIN_DIR", "/tmp/vk_p6_bin"))
P7_BIN_DIR = Path(os.environ.get("LLAMA_CPP_ROOT", "/path/to/llama.cpp")) / "build-vk/bin"
SIDECAR_DIR = Path(os.environ.get("SIDECAR_DIR", "/tmp/d2t_sidecars"))
MODELS_DIR = os.environ.get("MODELS_DIR", "/path/to/models")

Q36_MODEL = os.environ.get("Q36_MODEL", "/mnt/models/ai-stack-models/qwen36-35b-a3b-mtp/Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf")
G4_MODEL = os.path.join(MODELS_DIR, "coder-candidates/gemma4-26b-a4b-qat/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf")
G4_DRAFT = os.path.join(MODELS_DIR, "coder-candidates/gemma4-26b-a4b-qat/MTP/gemma-4-26B-A4B-it-Q4_0-MTP.gguf")

EXPERIMENTS = [
    {
        "key": "qwen36_k4_cal32k_iq3",
        "name": "Qwen3.6-35B + MTP K=4 (cal d2t 32K + iq3_xxs vs Phase 6 K=3 iq3_xxs)",
        "model": Q36_MODEL,
        "a_args": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--spec-draft-n-min", "1"],
        "a_env": {"LLAMA_DRAFT_LM_HEAD_TYPE": "iq3_xxs", "ORION_MTP_DRAFT_VOCAB_GGUF": None},
        "b_args": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "4", "--spec-draft-n-min", "1"],
        "b_env": {
            "LLAMA_DRAFT_LM_HEAD_TYPE": "iq3_xxs",
            "ORION_MTP_DRAFT_VOCAB_GGUF": str(SIDECAR_DIR / "qwen36_35b_cal_d2t_32768.gguf"),
        },
        "stock_ref_tps": 81.811,
    },
    {
        "key": "gemma4_k3_shadow_iq3",
        "name": "Gemma-4-26B + Q4_0-MTP K=3 (iq3_xxs shadow LM head vs Phase 6 off)",
        "model": G4_MODEL,
        "a_args": ["--spec-type", "draft-mtp", "-md", G4_DRAFT, "--spec-draft-n-max", "3", "--spec-draft-n-min", "1"],
        "a_env": {"LLAMA_DRAFT_LM_HEAD_TYPE": "off", "ORION_MTP_DRAFT_VOCAB_GGUF": None},
        "b_args": ["--spec-type", "draft-mtp", "-md", G4_DRAFT, "--spec-draft-n-max", "3", "--spec-draft-n-min", "1"],
        "b_env": {"LLAMA_DRAFT_LM_HEAD_TYPE": "iq3_xxs", "ORION_MTP_DRAFT_VOCAB_GGUF": None},
        "stock_ref_tps": 96.625,
    },
]


class _EnvSet:
    def __init__(self, overrides: dict[str, str | None]) -> None:
        self._overrides = overrides
        self._prev: dict[str, str | None] = {}

    def __enter__(self) -> None:
        for k, v in self._overrides.items():
            self._prev[k] = os.environ.get(k)
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for k, prev in self._prev.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


def run_experiment(exp: dict[str, Any]) -> dict[str, Any]:
    print(f"\n=== [Phase 7A N=6 AB/BA] {exp['name']} ===", flush=True)
    parity: list[dict[str, Any]] = []
    a_resps: dict[str, dict[str, Any]] = {}
    b_resps: dict[str, dict[str, Any]] = {}
    log_a = PHASE7_DIR / f"_tmp_{exp['key']}_parity_a.log"
    log_b = PHASE7_DIR / f"_tmp_{exp['key']}_parity_b.log"
    with _EnvSet(exp["a_env"]):
        with p4._ManagedVkServer(P6_BIN_DIR, exp["model"], exp["a_args"], log_a):
            p4._complete(p4.WARMUP_PROMPT, n_predict=8)
            for pid, ptxt in p4.PROMPTS:
                a_resps[pid] = p4._complete(ptxt, with_probs=True, n_predict=128)
    with _EnvSet(exp["b_env"]):
        with p4._ManagedVkServer(P7_BIN_DIR, exp["model"], exp["b_args"], log_b):
            p4._complete(p4.WARMUP_PROMPT, n_predict=8)
            for pid, ptxt in p4.PROMPTS:
                b_resps[pid] = p4._complete(ptxt, with_probs=False, n_predict=128)
    log_a.unlink(missing_ok=True)
    log_b.unlink(missing_ok=True)
    for pid, _ in p4.PROMPTS:
        rec = p4._compare_outputs(a_resps[pid], b_resps[pid], exp["key"], pid)
        parity.append(rec)
        print(
            f"  parity {pid:18s}: {rec['verdict']} (t_diff={rec['t_diff']}, gap={rec.get('logit_gap')}, sha_match={rec.get('sha256_match')})",
            flush=True,
        )

    a_tps: list[float] = []
    b_tps: list[float] = []
    a_pwr: list[float] = []
    b_pwr: list[float] = []
    a_acc: list[float] = []
    b_acc: list[float] = []
    pairs: list[dict[str, Any]] = []
    max_swap_kb = 0

    for idx, order in enumerate(p4.PAIR_ORDERS):
        arm_a = ("p6_base", P6_BIN_DIR, exp["a_args"], exp["a_env"])
        arm_b = ("p7_cand", P7_BIN_DIR, exp["b_args"], exp["b_env"])
        seq = (arm_a, arm_b) if order == "AB" else (arm_b, arm_a)
        prec: dict[str, Any] = {"pair": idx, "order": order}

        for arm_name, bdir, args, env_map in seq:
            slog = PHASE7_DIR / f"_tmp_{exp['key']}_{arm_name}_{idx}.log"
            with _EnvSet(env_map):
                with p4._ManagedVkServer(bdir, exp["model"], args, slog) as srv:
                    p4._complete(p4.WARMUP_PROMPT, n_predict=8)
                    assert srv.proc is not None
                    with p4._WindowTelemetry(srv.proc.pid) as tel:
                        tot_toks = 0
                        tot_ms = 0.0
                        tot_dn = 0
                        tot_da = 0
                        for _pid, ptxt in p4.PROMPTS:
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
            if arm_name == "p6_base":
                a_tps.append(tps)
                if pw is not None:
                    a_pwr.append(float(pw))
                if acc is not None:
                    a_acc.append(acc)
            else:
                b_tps.append(tps)
                if pw is not None:
                    b_pwr.append(float(pw))
                if acc is not None:
                    b_acc.append(acc)

        pairs.append(prec)
        print(
            f"  pair {idx} ({order}): P6={prec['p6_base']['tps']:.2f} t/s (acc={prec['p6_base']['accept_rate']}) vs "
            f"P7A={prec['p7_cand']['tps']:.2f} t/s (acc={prec['p7_cand']['accept_rate']})",
            flush=True,
        )

    st = ab_stats_to_dict(analyze_paired_ab(a_tps, b_tps, higher_is_better=True, pair_orders=p4.PAIR_ORDERS))
    a_mean = statistics.mean(a_tps)
    b_mean = statistics.mean(b_tps)
    delta_pct = ((b_mean - a_mean) / a_mean) * 100.0
    cum_stock_pct = ((b_mean - exp["stock_ref_tps"]) / exp["stock_ref_tps"]) * 100.0
    a_pw_m = round(statistics.mean(a_pwr), 2) if a_pwr else None
    b_pw_m = round(statistics.mean(b_pwr), 2) if b_pwr else None
    a_j = round(a_pw_m / a_mean, 4) if (a_pw_m and a_mean > 0) else None
    b_j = round(b_pw_m / b_mean, 4) if (b_pw_m and b_mean > 0) else None
    print(
        f"  E2E N=6: {a_mean:.2f} -> {b_mean:.2f} t/s ({delta_pct:+.2f}%, vs Stock {cum_stock_pct:+.2f}%) "
        f"[p={st['perm_p_two_sided']:.4f}, 95%CI=({st['t_ci95_low_pct']:+.2f}%, {st['t_ci95_high_pct']:+.2f}%), "
        f"{st['stat_verdict']}, J/tok={a_j}->{b_j}, swap={max_swap_kb} kB]",
        flush=True,
    )
    return {
        "name": exp["name"],
        "n_pairs": len(p4.PAIR_ORDERS),
        "stock_ref_tps": exp["stock_ref_tps"],
        "p6_tps_values": [round(x, 3) for x in a_tps],
        "p7_tps_values": [round(x, 3) for x in b_tps],
        "p6_mean_tps": round(a_mean, 3),
        "p7_mean_tps": round(b_mean, 3),
        "p6_median_tps": round(statistics.median(a_tps), 3),
        "p7_median_tps": round(statistics.median(b_tps), 3),
        "p6_min_max": [round(min(a_tps), 2), round(max(a_tps), 2)],
        "p7_min_max": [round(min(b_tps), 2), round(max(b_tps), 2)],
        "p6_std": round(statistics.stdev(a_tps), 3),
        "p7_std": round(statistics.stdev(b_tps), 3),
        "delta_pct": round(delta_pct, 2),
        "cumul_vs_stock_pct": round(cum_stock_pct, 2),
        "p6_accept_rate": round(statistics.mean(a_acc), 4) if a_acc else None,
        "p7_accept_rate": round(statistics.mean(b_acc), 4) if b_acc else None,
        "p6_mean_socket_w": a_pw_m,
        "p7_mean_socket_w": b_pw_m,
        "p6_j_per_tok": a_j,
        "p7_j_per_tok": b_j,
        "max_vm_swap_kb": max_swap_kb,
        "parity": parity,
        "ab_stats": st,
        "pairs": pairs,
    }


def main() -> int:
    PHASE7_DIR.mkdir(parents=True, exist_ok=True)
    out = {exp["key"]: run_experiment(exp) for exp in EXPERIMENTS}
    (PHASE7_DIR / "phase7a_d2t_ab.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
