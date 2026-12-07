#!/usr/bin/env python3
"""Phase 2B Addendum: Logit-Margin Parity Audit + N=6 AB/BA Confirmation for Gemma-4-26B & Qwen3.6-35B."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PHASE2_DIR = Path(__file__).resolve().parent
if str(PHASE2_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE2_DIR))

from run_phase2_spec import (  # noqa: E402
    BASE_URL,
    LLAMA_SERVER_VK,
    PORT,
    PROMPTS,
    WARMUP_PROMPT,
    ManagedServer,
    clean_vk_env,
    http_json,
    read_vmswap_kb,
    run_ab_ba_n6,
    run_completion,
    wait_gpu_idle,
)

PROMPT_MAP = {pid: txt for pid, txt in PROMPTS}


class F16KvServer:
    def __init__(self, model_path: str, extra_args: list[str], log_path: Path) -> None:
        self.model_path = model_path
        self.extra_args = extra_args
        self.log_path = log_path
        self.proc: subprocess.Popen[str] | None = None
        self.log_file: Any = None

    def __enter__(self) -> "F16KvServer":
        wait_gpu_idle()
        cmd = [
            LLAMA_SERVER_VK,
            "-m", self.model_path,
            "--host", "127.0.0.1",
            "--port", str(PORT),
            "-ngl", "99",
            "-fa", "on",
            "-ctk", "f16",
            "-ctv", "f16",
            "-lm", "none",
            "-c", "8192",
            "-np", "1",
            "--cache-reuse", "0",
            "--no-context-shift",
            "--metrics",
            *self.extra_args,
        ]
        self.log_file = self.log_path.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(cmd, stdout=self.log_file, stderr=subprocess.STDOUT, text=True, env=clean_vk_env())
        t0 = time.monotonic()
        while time.monotonic() - t0 < 120.0:
            if self.proc.poll() is not None:
                self.log_file.flush()
                tail = self.log_path.read_text(errors="ignore").splitlines()[-15:]
                raise RuntimeError(f"llama-server exited early rc={self.proc.returncode}: {' | '.join(tail)}")
            try:
                if http_json(f"{BASE_URL}/health", timeout_s=2.0).get("status") == "ok":
                    return self
            except Exception:
                pass
            time.sleep(0.3)
        raise TimeoutError("llama-server health timeout")

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5.0)
        if self.log_file is not None:
            self.log_file.close()


def fetch_tokens_and_probs(prompt_text: str, *, with_probs: bool, n_predict: int = 192) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "prompt": prompt_text,
        "n_predict": n_predict,
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "cache_prompt": False,
        "return_tokens": True,
        "stream": False,
    }
    if with_probs:
        payload["n_probs"] = 5
        payload["post_sampling_probs"] = False
    return http_json(f"{BASE_URL}/completion", payload=payload, timeout_s=240.0)


def compare_plain_vs_spec(
    plain_resp: dict[str, Any],
    spec_resp: dict[str, Any],
    label: str,
    prompt_id: str,
    kv_mode: str,
) -> dict[str, Any]:
    p_toks = list(plain_resp.get("tokens") or [])
    s_toks = list(spec_resp.get("tokens") or [])
    probs = list(plain_resp.get("completion_probabilities") or [])
    p_txt = str(plain_resp.get("content", ""))
    s_txt = str(spec_resp.get("content", ""))

    t_diff: int | None = None
    min_len = min(len(p_toks), len(s_toks))
    for i in range(min_len):
        if int(p_toks[i]) != int(s_toks[i]):
            t_diff = i
            break
    if t_diff is None and len(p_toks) != len(s_toks):
        t_diff = min_len

    if t_diff is None:
        return {
            "label": label,
            "prompt_id": prompt_id,
            "kv_mode": kv_mode,
            "verdict": "EXACT_MATCH",
            "t_diff": None,
            "plain_len": len(p_toks),
            "spec_len": len(s_toks),
            "text_exact": p_txt == s_txt,
        }

    entry = probs[t_diff] if t_diff < len(probs) else {}
    top_list = list(entry.get("top_logprobs") or entry.get("top_probs") or [])
    spec_tok_id = int(s_toks[t_diff]) if t_diff < len(s_toks) else None

    top1 = top_list[0] if len(top_list) >= 1 else {}
    top2 = top_list[1] if len(top_list) >= 2 else {}
    lp1 = top1.get("logprob")
    lp2 = top2.get("logprob")
    p1 = round(math.exp(float(lp1)), 6) if lp1 is not None else None
    p2 = round(math.exp(float(lp2)), 6) if lp2 is not None else None
    logit_gap = round(float(lp1) - float(lp2), 6) if (lp1 is not None and lp2 is not None) else None

    spec_rank = None
    for idx, cand in enumerate(top_list, start=1):
        if int(cand.get("id", -1)) == spec_tok_id:
            spec_rank = idx
            break
    spec_picked_rank2 = (spec_rank == 2)

    if spec_picked_rank2 and logit_gap is not None and logit_gap < 0.15:
        verdict = "FP_BATCH_TIE_BREAK"
    elif spec_rank is not None and logit_gap is not None and logit_gap < 0.5:
        verdict = "TOP5_NEAR_TIE"
    else:
        verdict = "SUSPECT_SPEC_BUG"

    return {
        "label": label,
        "prompt_id": prompt_id,
        "kv_mode": kv_mode,
        "verdict": verdict,
        "t_diff": t_diff,
        "plain_top1_id": top1.get("id"),
        "plain_top1_token": top1.get("token"),
        "plain_top1_prob": p1,
        "plain_top2_id": top2.get("id"),
        "plain_top2_token": top2.get("token"),
        "plain_top2_prob": p2,
        "logit_gap": logit_gap,
        "spec_tok_id": spec_tok_id,
        "spec_rank_in_plain_top5": spec_rank,
        "spec_picked_rank2": spec_picked_rank2,
        "plain_top5": [
            {"id": c.get("id"), "token": c.get("token"), "logprob": round(float(c.get("logprob", 0.0)), 6)}
            for c in top_list[:5]
        ],
    }


def run_parity_pair(
    model_key: str,
    model_path: str,
    spec_label: str,
    spec_args: list[str],
    prompt_ids: list[str],
    kv_mode: str = "q8_0",
) -> list[dict[str, Any]]:
    srv_cls = ManagedServer if kv_mode == "q8_0" else F16KvServer
    p_log = PHASE2_DIR / f"_tmp_par_{model_key}_plain_{kv_mode}.log"
    s_log = PHASE2_DIR / f"_tmp_par_{model_key}_{spec_label}_{kv_mode}.log"

    plain_resps: dict[str, dict[str, Any]] = {}
    with srv_cls(model_path, ["--spec-type", "none"], p_log) as _:
        _ = fetch_tokens_and_probs(WARMUP_PROMPT[1], with_probs=False, n_predict=8)
        for pid in prompt_ids:
            plain_resps[pid] = fetch_tokens_and_probs(PROMPT_MAP[pid], with_probs=True, n_predict=192)
    p_log.unlink(missing_ok=True)

    spec_resps: dict[str, dict[str, Any]] = {}
    with srv_cls(model_path, spec_args, s_log) as _:
        _ = fetch_tokens_and_probs(WARMUP_PROMPT[1], with_probs=False, n_predict=8)
        for pid in prompt_ids:
            spec_resps[pid] = fetch_tokens_and_probs(PROMPT_MAP[pid], with_probs=False, n_predict=192)
    s_log.unlink(missing_ok=True)

    return [
        compare_plain_vs_spec(plain_resps[pid], spec_resps[pid], spec_label, pid, kv_mode)
        for pid in prompt_ids
    ]


def main() -> None:
    spec_json_path = PHASE2_DIR / "spec_results.json"
    data = json.loads(spec_json_path.read_text())

    q38_target = os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_XL.gguf")
    q38_dflash = "/mnt/models/ai-stack-models/qwen3.8-27b-dflash2/Qwen3.8-27B-DFlash2-Q4_K_M.gguf"
    g4_target = os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "coder-candidates/gemma4-26b-a4b-qat/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf")
    g4_mtp = os.path.join(os.environ.get("MODELS_DIR", "/path/to/models"), "coder-candidates/gemma4-26b-a4b-qat/MTP/gemma-4-26B-A4B-it-Q8_0-MTP.gguf")
    q36_target = "/mnt/models/ai-stack-models/qwen36-35b-a3b-mtp/Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf"

    print("=== [PART A] Logit-Margin Parity Audit ===", flush=True)
    audit_results: list[dict[str, Any]] = []
    audit_cases = [
        ("qwen38_27b", q38_target, "dflash2_k6", ["--spec-type", "draft-dflash2", "-md", q38_dflash, "--spec-draft-n-max", "6", "--spec-draft-n-min", "1"], ["structured_json"], "q8_0"),
        ("gemma4_26b", g4_target, "mtp_k3", ["--spec-type", "draft-mtp", "-md", g4_mtp, "--spec-draft-n-max", "3", "--spec-draft-n-min", "1"], ["technical_de_prose"], "q8_0"),
        ("qwen36_35b", q36_target, "mtp_native_k2", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-n-min", "1"], ["code_refactor"], "q8_0"),
        ("qwen36_35b", q36_target, "mtp_native_k1", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "1", "--spec-draft-n-min", "1"], ["technical_de_prose"], "q8_0"),
        ("qwen36_35b", q36_target, "mtp_native_k2", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-n-min", "1"], ["code_refactor", "technical_de_prose"], "f16"),
    ]
    for mkey, mpath, lbl, args, pids, kv_mode in audit_cases:
        res_list = run_parity_pair(mkey, mpath, lbl, args, pids, kv_mode=kv_mode)
        for r in res_list:
            r["model"] = mkey
            audit_results.append(r)
            print(
                f"  AUDIT {mkey:10s} {lbl:14s} [{kv_mode}] {r['prompt_id']:18s}: "
                f"verdict={r['verdict']}, t_diff={r.get('t_diff')}, "
                f"top1={r.get('plain_top1_token')!r}({r.get('plain_top1_prob')}), "
                f"top2={r.get('plain_top2_token')!r}({r.get('plain_top2_prob')}), "
                f"gap={r.get('logit_gap')}, spec_rank={r.get('spec_rank_in_plain_top5')}",
                flush=True,
            )

    data["parity_audit"] = audit_results
    spec_json_path.write_text(json.dumps(data, indent=2))

    # Abort early cleanly if any real bug appears
    bugs = [r for r in audit_results if r["verdict"] == "SUSPECT_SPEC_BUG"]
    if bugs:
        print(f"\n[ABORT] Found SUSPECT_SPEC_BUG: {bugs}", flush=True)
        sys.exit(2)

    print("\n=== [PART B] Completing N=6 AB/BA Confirmation for Gemma-4-26B & Qwen3.6-35B ===", flush=True)
    for mkey, mpath, lbl, args in [
        ("gemma4_26b", g4_target, "mtp_k3", ["--spec-type", "draft-mtp", "-md", g4_mtp, "--spec-draft-n-max", "3", "--spec-draft-n-min", "1"]),
        ("qwen36_35b", q36_target, "mtp_native_k2", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-n-min", "1"]),
    ]:
        plain_hashes = {r["prompt_id"]: r["output_sha256"] for r in data["models"][mkey]["plain_ref_n3"]["runs"]}
        print(f"  Running N=6 AB/BA for {mkey} ({lbl}) ...", flush=True)
        n6 = run_ab_ba_n6(mkey, mpath, ["--spec-type", "none"], lbl, args, plain_hashes)
        data["models"][mkey]["stage2_ab_ba_n6"] = n6
        spec_json_path.write_text(json.dumps(data, indent=2))
        print(
            f"  N=6 {mkey} {lbl}: {n6['plain_mean_tps']} -> {n6['spec_mean_tps']} t/s "
            f"({n6['delta_pct']:+.2f}%, {n6['speedup_x']}x), E[tau]={n6['mean_e_tau']}, "
            f"VmSwap={n6['max_vm_swap_kb']}kB, verdict={n6['paired_stats']['stat_verdict']} "
            f"(p={n6['paired_stats']['perm_p_two_sided']})",
            flush=True,
        )

    print(f"\nUpdated {spec_json_path}", flush=True)


if __name__ == "__main__":
    main()
