#!/usr/bin/env python3
"""Phase 6 Step 4 (A2): Strict N=6 AB/BA Verification of Draft Shadow LM-Head & DFlash2 Pos-0 Skip."""

from __future__ import annotations

import os
import json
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

PHASE6_DIR = REPO_ROOT / "results" / "phase6"
P5_BIN_DIR = Path("/tmp/vk_p5_bin")
P6_BIN_DIR = Path(os.environ.get("LLAMA_CPP_ROOT", "/path/to/llama.cpp")) / "build-vk/bin"

Q36_MODEL = "/mnt/models/ai-stack-models/qwen36-35b-a3b-mtp/Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf"
Q38_MODEL = os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf")
Q38_DRAFT = "/mnt/models/ai-stack-models/qwen3.8-27b-dflash2/Qwen3.8-27B-DFlash2-Q4_K_M.gguf"

EXPERIMENTS = [
    {
        "key": "qwen36_k2_iq3xxs",
        "name": "Qwen3.6-35B + MTP K=2 (iq3_xxs head vs K=2 off)",
        "model": Q36_MODEL,
        "a_args": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-n-min", "1"],
        "a_head": "off",
        "b_args": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-n-min", "1"],
        "b_head": "iq3_xxs",
    },
    {
        "key": "qwen36_k3_iq3xxs",
        "name": "Qwen3.6-35B + MTP K=3 (iq3_xxs head vs K=2 off)",
        "model": Q36_MODEL,
        "a_args": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-n-min", "1"],
        "a_head": "off",
        "b_args": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--spec-draft-n-min", "1"],
        "b_head": "iq3_xxs",
    },
    {
        "key": "qwen38_k6_iq3xxs",
        "name": "Qwen3.8-27B + DFlash2 K=6 (A2b + iq3_xxs head vs K=6 off)",
        "model": Q38_MODEL,
        "a_args": ["--spec-type", "draft-dflash2", "-md", Q38_DRAFT, "--spec-draft-n-max", "6", "--spec-draft-n-min", "1"],
        "a_head": "off",
        "b_args": ["--spec-type", "draft-dflash2", "-md", Q38_DRAFT, "--spec-draft-n-max", "6", "--spec-draft-n-min", "1"],
        "b_head": "iq3_xxs",
    },
]


class _EnvGuard:
    def __init__(self, key: str, value: str) -> None:
        self._key = key
        self._value = value
        self._prev: str | None = None

    def __enter__(self) -> None:
        self._prev = p4.os.environ.get(self._key)
        p4.os.environ[self._key] = self._value

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._prev is None:
            p4.os.environ.pop(self._key, None)
        else:
            p4.os.environ[self._key] = self._prev


def run_experiment(exp: dict[str, Any]) -> dict[str, Any]:
    print(f"\n=== [Phase 6 N=6 AB/BA] {exp['name']} ===", flush=True)
    # 1. Untimed parity audit
    parity: list[dict[str, Any]] = []
    a_resps: dict[str, dict[str, Any]] = {}
    b_resps: dict[str, dict[str, Any]] = {}
    log_a = PHASE6_DIR / f"_tmp_{exp['key']}_parity_a.log"
    log_b = PHASE6_DIR / f"_tmp_{exp['key']}_parity_b.log"
    with _EnvGuard("LLAMA_DRAFT_LM_HEAD_TYPE", exp["a_head"]):
        with p4._ManagedVkServer(P5_BIN_DIR, exp["model"], exp["a_args"], log_a):
            p4._complete(p4.WARMUP_PROMPT, n_predict=8)
            for pid, ptxt in p4.PROMPTS:
                a_resps[pid] = p4._complete(ptxt, with_probs=True, n_predict=128)
    with _EnvGuard("LLAMA_DRAFT_LM_HEAD_TYPE", exp["b_head"]):
        with p4._ManagedVkServer(P6_BIN_DIR, exp["model"], exp["b_args"], log_b):
            p4._complete(p4.WARMUP_PROMPT, n_predict=8)
            for pid, ptxt in p4.PROMPTS:
                b_resps[pid] = p4._complete(ptxt, with_probs=False, n_predict=128)
    log_a.unlink(missing_ok=True)
    log_b.unlink(missing_ok=True)
    for pid, _ in p4.PROMPTS:
        rec = p4._compare_outputs(a_resps[pid], b_resps[pid], exp["key"], pid)
        parity.append(rec)
        print(f"  parity {pid:18s}: {rec['verdict']} (t_diff={rec['t_diff']}, sha_match={rec.get('sha256_match')})", flush=True)

    # 2. Symmetric N=6 AB/BA pairs
    a_tps: list[float] = []
    b_tps: list[float] = []
    a_pwr: list[float] = []
    b_pwr: list[float] = []
    a_acc: list[float] = []
    b_acc: list[float] = []
    pairs: list[dict[str, Any]] = []
    max_swap_kb = 0

    for idx, order in enumerate(p4.PAIR_ORDERS):
        arm_a = ("p5_base", P5_BIN_DIR, exp["a_args"], exp["a_head"])
        arm_b = ("p6_a2", P6_BIN_DIR, exp["b_args"], exp["b_head"])
        seq = (arm_a, arm_b) if order == "AB" else (arm_b, arm_a)
        prec: dict[str, Any] = {"pair": idx, "order": order}

        for arm_name, bdir, args, head_type in seq:
            slog = PHASE6_DIR / f"_tmp_{exp['key']}_{arm_name}_{idx}.log"
            with _EnvGuard("LLAMA_DRAFT_LM_HEAD_TYPE", head_type):
                with p4._ManagedVkServer(bdir, exp["model"], args, slog) as srv:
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
            if arm_name == "p5_base":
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
            f"  pair {idx} ({order}): P5={prec['p5_base']['tps']:.2f} t/s (acc={prec['p5_base']['accept_rate']}) vs "
            f"P6={prec['p6_a2']['tps']:.2f} t/s (acc={prec['p6_a2']['accept_rate']})",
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
    print(
        f"  E2E N=6: {a_mean:.2f} -> {b_mean:.2f} t/s ({delta_pct:+.2f}%) "
        f"[p={st['perm_p_two_sided']:.4f}, 95%CI=({st['t_ci95_low_pct']:+.2f}%, {st['t_ci95_high_pct']:+.2f}%), "
        f"{st['stat_verdict']}, J/tok={a_j}->{b_j}, swap={max_swap_kb} kB]",
        flush=True,
    )
    return {
        "name": exp["name"],
        "n_pairs": len(p4.PAIR_ORDERS),
        "p5_tps_values": [round(x, 3) for x in a_tps],
        "p6_tps_values": [round(x, 3) for x in b_tps],
        "p5_mean_tps": round(a_mean, 3),
        "p6_mean_tps": round(b_mean, 3),
        "p5_median_tps": round(statistics.median(a_tps), 3),
        "p6_median_tps": round(statistics.median(b_tps), 3),
        "p5_min_max": [round(min(a_tps), 2), round(max(a_tps), 2)],
        "p6_min_max": [round(min(b_tps), 2), round(max(b_tps), 2)],
        "p5_std": round(statistics.stdev(a_tps), 3),
        "p6_std": round(statistics.stdev(b_tps), 3),
        "delta_pct": round(delta_pct, 2),
        "p5_accept_rate": round(statistics.mean(a_acc), 4) if a_acc else None,
        "p6_accept_rate": round(statistics.mean(b_acc), 4) if b_acc else None,
        "p5_mean_socket_w": a_pw_m,
        "p6_mean_socket_w": b_pw_m,
        "p5_j_per_tok": a_j,
        "p6_j_per_tok": b_j,
        "max_vm_swap_kb": max_swap_kb,
        "parity": parity,
        "ab_stats": st,
        "pairs": pairs,
    }


def main() -> int:
    PHASE6_DIR.mkdir(parents=True, exist_ok=True)
    out = {exp["key"]: run_experiment(exp) for exp in EXPERIMENTS}
    (PHASE6_DIR / "a2_draft_lm_head_ab.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
