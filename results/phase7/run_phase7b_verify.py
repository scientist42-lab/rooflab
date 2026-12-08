#!/usr/bin/env python3
"""Phase 7B Rigorous N=6 AB/BA Verification + Telemetry + Parity Audit (Vulkan RADV).

Compares Phase 7A (/tmp/vk_p7a_bin) vs Phase 7B ($LLAMA_CPP_ROOT/build-vk/bin) across
all 3 Strix Halo target models on BOTH:
  - Standard Cold 3-prompt suite (n_predict=128)
  - Code-Edit / Refactor 3-prompt suite (n_predict=192)
Includes automatic GGML_VK_DISABLE_MMVQ=1 cross-check on any Edit prompt that shows a
Q8_1 MMVQ -> FP16 CoopMat transition under default heuristics.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE4_DIR = REPO_ROOT / "results/phase4"
PHASE7_DIR = REPO_ROOT / "results/phase7"
for d in (REPO_ROOT, PHASE4_DIR, PHASE7_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

from rooflab.stats_gate import ab_stats_to_dict, analyze_paired_ab  # noqa: E402
import run_phase4_verify as p4  # noqa: E402
import screen_phase7a_d2t as s7  # noqa: E402
import screen_phase7b_labd_hg as sb  # noqa: E402

P7A_BIN_DIR = Path(os.environ.get("P7A_BIN_DIR", "/tmp/vk_p7a_bin"))
P7B_BIN_DIR = Path(os.environ.get("LLAMA_CPP_ROOT", "/path/to/llama.cpp")) / "build-vk/bin"
Q36_D2T_40K = sb.Q36_D2T_40K


class _VkEnvCtx:
    """Temporarily sets model env vars and preserves GGML_VK_DISABLE_MMVQ past p4._vk_env."""

    def __init__(self, extra_env: dict[str, str | None]) -> None:
        self.extra_env = extra_env
        self._saved_env: dict[str, str | None] = {}
        self._orig_vk_env = p4._vk_env

    def __enter__(self) -> "_VkEnvCtx":
        for k, v in self.extra_env.items():
            self._saved_env[k] = os.environ.get(k)
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)

        disable_mmvq = self.extra_env.get("GGML_VK_DISABLE_MMVQ")
        orig_vk_env = self._orig_vk_env

        def _wrapped_vk_env(bin_dir: Path) -> dict[str, str]:
            env = orig_vk_env(bin_dir)
            if disable_mmvq is not None:
                env["GGML_VK_DISABLE_MMVQ"] = str(disable_mmvq)
            return env

        p4._vk_env = _wrapped_vk_env
        return self

    def __exit__(self, *args: Any) -> None:
        p4._vk_env = self._orig_vk_env
        for k, prev in self._saved_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


MODELS = [
    {
        "key": "gemma4_26b",
        "name": "Gemma-4-26B + Q4_0-MTP K=3 (iq3_xxs)",
        "path": s7.G4_MODEL,
        "spec_args": ["--spec-type", "draft-mtp", "-md", s7.G4_DRAFT, "--spec-draft-n-max", "3", "--spec-draft-n-min", "1"],
        "env": {"LLAMA_DRAFT_LM_HEAD_TYPE": "iq3_xxs", "ORION_MTP_DRAFT_VOCAB_GGUF": None},
    },
    {
        "key": "qwen36_35b",
        "name": "Qwen3.6-35B + MTP K=3 (cal 40K d2t + iq3_xxs)",
        "path": s7.Q36_MODEL,
        "spec_args": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--spec-draft-n-min", "1"],
        "env": {"LLAMA_DRAFT_LM_HEAD_TYPE": "iq3_xxs", "ORION_MTP_DRAFT_VOCAB_GGUF": Q36_D2T_40K},
    },
    {
        "key": "qwen38_27b",
        "name": "Qwen3.8-27B + DFlash2 K=6 (iq3_xxs)",
        "path": s7.Q38_MODEL,
        "spec_args": ["--spec-type", "draft-dflash2", "-md", s7.Q38_DRAFT, "--spec-draft-n-max", "6", "--spec-draft-n-min", "1"],
        "env": {"LLAMA_DRAFT_LM_HEAD_TYPE": "iq3_xxs", "ORION_MTP_DRAFT_VOCAB_GGUF": None},
    },
]


def _run_parity(
    model_cfg: dict[str, Any],
    suite_key: str,
    prompts: list[tuple[str, str]],
    n_predict: int,
    extra_env: dict[str, str | None] | None = None,
) -> list[dict[str, Any]]:
    full_env = {**model_cfg["env"], **(extra_env or {})}
    a_resps: dict[str, dict[str, Any]] = {}
    b_resps: dict[str, dict[str, Any]] = {}
    tag = f"{model_cfg['key']}_{suite_key}"
    a_log = PHASE7_DIR / f"_tmp_{tag}_par_p7a.log"
    b_log = PHASE7_DIR / f"_tmp_{tag}_par_p7b.log"
    with _VkEnvCtx(full_env):
        with p4._ManagedVkServer(P7A_BIN_DIR, model_cfg["path"], model_cfg["spec_args"], a_log):
            p4._complete(p4.WARMUP_PROMPT, n_predict=8)
            for pid, ptxt in prompts:
                a_resps[pid] = p4._complete(ptxt, with_probs=True, n_predict=n_predict)
        with p4._ManagedVkServer(P7B_BIN_DIR, model_cfg["path"], model_cfg["spec_args"], b_log):
            p4._complete(p4.WARMUP_PROMPT, n_predict=8)
            for pid, ptxt in prompts:
                b_resps[pid] = p4._complete(ptxt, with_probs=False, n_predict=n_predict)
    a_log.unlink(missing_ok=True)
    b_log.unlink(missing_ok=True)
    out: list[dict[str, Any]] = []
    for pid, _ in prompts:
        rec = p4._compare_outputs(a_resps[pid], b_resps[pid], tag, pid)
        out.append(rec)
    return out


def verify_model_suite(model_cfg: dict[str, Any], suite_key: str, prompts: list[tuple[str, str]], n_predict: int) -> dict[str, Any]:
    print(f"\n=== [Phase 7B N=6 AB/BA {suite_key.upper()}] {model_cfg['name']} ===", flush=True)
    parity = _run_parity(model_cfg, suite_key, prompts, n_predict)
    for rec in parity:
        print(
            f"  parity {rec['prompt_id']:20s}: {rec['verdict']} "
            f"(t_diff={rec.get('t_diff')}, gap={rec.get('logit_gap')}, rank={rec.get('patched_rank_in_stock_top5')})",
            flush=True,
        )

    parity_nommvq: list[dict[str, Any]] | None = None
    if suite_key == "edit" and any(r["verdict"] == "DIVERGED" for r in parity):
        print("  -> Running GGML_VK_DISABLE_MMVQ=1 parity cross-check (FP16 CoopMat on both arms)...", flush=True)
        parity_nommvq = _run_parity(
            model_cfg,
            f"{suite_key}_nommvq",
            prompts,
            n_predict,
            extra_env={"GGML_VK_DISABLE_MMVQ": "1"},
        )
        for rec in parity_nommvq:
            print(
                f"  nommvq {rec['prompt_id']:20s}: {rec['verdict']} "
                f"(t_diff={rec.get('t_diff')}, gap={rec.get('logit_gap')}, rank={rec.get('patched_rank_in_stock_top5')})",
                flush=True,
            )

    a_tps_list: list[float] = []
    b_tps_list: list[float] = []
    a_ppt_list: list[float] = []
    b_ppt_list: list[float] = []
    a_df_list: list[float] = []
    b_df_list: list[float] = []
    a_acc_list: list[float] = []
    b_acc_list: list[float] = []
    pair_records: list[dict[str, Any]] = []
    max_swap_kb = 0

    with _VkEnvCtx(model_cfg["env"]):
        for idx, order in enumerate(p4.PAIR_ORDERS):
            first = ("p7a", P7A_BIN_DIR) if order == "AB" else ("p7b", P7B_BIN_DIR)
            second = ("p7b", P7B_BIN_DIR) if order == "AB" else ("p7a", P7A_BIN_DIR)
            pair_summary: dict[str, Any] = {"pair": idx, "order": order}

            for arm_name, bdir in (first, second):
                srv_log = PHASE7_DIR / f"_tmp_{model_cfg['key']}_{suite_key}_{arm_name}_{idx}.log"
                with p4._ManagedVkServer(bdir, model_cfg["path"], model_cfg["spec_args"], srv_log) as srv:
                    p4._complete(p4.WARMUP_PROMPT, n_predict=8)
                    assert srv.proc is not None
                    with p4._WindowTelemetry(srv.proc.pid) as tel:
                        tot_toks = 0
                        tot_ms = 0.0
                        tot_dn = 0
                        tot_da = 0
                        for _, ptxt in prompts:
                            resp = p4._complete(ptxt, with_probs=False, n_predict=n_predict)
                            tim = resp.get("timings") or {}
                            tot_toks += int(tim.get("predicted_n", len(resp.get("tokens") or [])))
                            tot_ms += float(tim.get("predicted_ms", 0.0))
                            tot_dn += int(tim.get("draft_n", 0))
                            tot_da += int(tim.get("draft_n_accepted", 0))
                    tsum = tel.summary()
                srv_log.unlink(missing_ok=True)
                max_swap_kb = max(max_swap_kb, int(tsum.get("max_vm_swap_kb", 0)))
                tps = (tot_toks / (tot_ms / 1000.0)) if tot_ms > 0 else 0.0
                acc_rate = (tot_da / tot_dn) if tot_dn > 0 else None
                pw = tsum.get("socket_power_w_mean")
                j_per_tok = round(pw / tps, 4) if (pw is not None and tps > 0) else None
                pair_summary[arm_name] = {
                    "tps": round(tps, 3),
                    "accept_rate": round(acc_rate, 4) if acc_rate is not None else None,
                    "draft_n": tot_dn,
                    "draft_acc": tot_da,
                    "j_per_tok": j_per_tok,
                    "telemetry": tsum,
                }
                if arm_name == "p7a":
                    a_tps_list.append(tps)
                    if pw is not None:
                        a_ppt_list.append(float(pw))
                    if tsum.get("df_dram_read_gbps_mean") is not None:
                        a_df_list.append(float(tsum["df_dram_read_gbps_mean"]))
                    if acc_rate is not None:
                        a_acc_list.append(acc_rate)
                else:
                    b_tps_list.append(tps)
                    if pw is not None:
                        b_ppt_list.append(float(pw))
                    if tsum.get("df_dram_read_gbps_mean") is not None:
                        b_df_list.append(float(tsum["df_dram_read_gbps_mean"]))
                    if acc_rate is not None:
                        b_acc_list.append(acc_rate)

            pair_records.append(pair_summary)

    st = ab_stats_to_dict(analyze_paired_ab(a_tps_list, b_tps_list, higher_is_better=True, pair_orders=p4.PAIR_ORDERS))
    a_mean = statistics.mean(a_tps_list)
    b_mean = statistics.mean(b_tps_list)
    delta_pct = ((b_mean - a_mean) / a_mean) * 100.0
    a_pw_m = round(statistics.mean(a_ppt_list), 2) if a_ppt_list else None
    b_pw_m = round(statistics.mean(b_ppt_list), 2) if b_ppt_list else None
    a_df_m = round(statistics.mean(a_df_list), 2) if a_df_list else None
    b_df_m = round(statistics.mean(b_df_list), 2) if b_df_list else None
    df_str = f"{a_df_m:.1f}->{b_df_m:.1f} GB/s" if (a_df_m is not None and b_df_m is not None) else "n/a"
    print(
        f"  E2E N=6 ({suite_key}): {a_mean:.2f} -> {b_mean:.2f} t/s ({delta_pct:+.2f}%) "
        f"[p={st['perm_p_two_sided']:.4f}, 95%CI=({st['t_ci95_low_pct']:+.2f}%, {st['t_ci95_high_pct']:+.2f}%), "
        f"{st['stat_verdict']}, DF={df_str}, swap={max_swap_kb} kB]",
        flush=True,
    )

    out_rec: dict[str, Any] = {
        "name": model_cfg["name"],
        "suite": suite_key,
        "n_predict": n_predict,
        "n_pairs": len(p4.PAIR_ORDERS),
        "p7a_mean_tps": round(a_mean, 3),
        "p7b_mean_tps": round(b_mean, 3),
        "delta_pct": round(delta_pct, 2),
        "p7a_accept_rate": round(statistics.mean(a_acc_list), 4) if a_acc_list else None,
        "p7b_accept_rate": round(statistics.mean(b_acc_list), 4) if b_acc_list else None,
        "p7a_mean_socket_w": a_pw_m,
        "p7b_mean_socket_w": b_pw_m,
        "p7a_j_per_tok": round(a_pw_m / a_mean, 4) if (a_pw_m and a_mean > 0) else None,
        "p7b_j_per_tok": round(b_pw_m / b_mean, 4) if (b_pw_m and b_mean > 0) else None,
        "p7a_df_gbps_mean": a_df_m,
        "p7b_df_gbps_mean": b_df_m,
        "max_vm_swap_kb": max_swap_kb,
        "paired_stats": st,
        "parity_audit": parity,
        "pairs": pair_records,
    }
    if parity_nommvq is not None:
        out_rec["parity_audit_nommvq"] = parity_nommvq
    return out_rec


def main() -> int:
    out: dict[str, Any] = {
        "phase": "7B",
        "backend": "Vulkan_RADV",
        "hardware": "AMD Strix Halo gfx1151 / Radeon 8060S",
        "cold": {},
        "edit": {},
    }
    for mcfg in MODELS:
        out["cold"][mcfg["key"]] = verify_model_suite(mcfg, "cold", s7.PROMPTS, 128)
        out["edit"][mcfg["key"]] = verify_model_suite(mcfg, "edit", sb.EDIT_PROMPTS, 192)

    out_path = PHASE7_DIR / "phase7b_labd_ab.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
