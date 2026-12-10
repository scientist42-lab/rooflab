"""Cross-OS unit tests for rooflab.evolve closed-loop hypothesis ledger, valley ranker, and CLI.

Runs cleanly on Linux, macOS, and Windows with zero GPU and zero external dependencies.
"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import rooflab
from rooflab import cli
from rooflab.evolve import (
    EVOLUTION_STAGES,
    EvolutionGatePolicy,
    HypothesisEvolutionLedger,
    compute_hypothesis_signature,
    evolution_report_to_json,
    normalize_hypothesis_key,
    rank_valley_targets,
    render_evolution_ascii,
    render_evolution_markdown,
)
from rooflab.fleet_audit import audit_fleet


def _sample_fleet_inputs() -> list[dict[str, Any]]:
    return [
        {
            "model": "MoE-24B",
            "regime": "Plain B=1",
            "wall_us": 7000.0,
            "stream_gbps": 860.0,
            "sm_count": 82,
            "ops": [
                {"name": "ffn_moe_logits", "op_type": "FUSED:RMS_NORM->MUL_MAT", "us": 900.0, "bytes": int(45e6), "blocks": 85},
                {"name": "attn_proj", "op_type": "MUL_MAT", "us": 400.0, "bytes": int(280e6), "blocks": 246},
                {"name": "ffn_down_exps", "op_type": "MUL_MAT_ID", "us": 5500.0, "bytes": int(4200e6), "blocks": 246},
            ],
            "host_sync_us": 200.0,
            "five_bar_decomposition_us": {
                "T_weights_roof_us": 4800.0,
                "T_kv_state_roof_us": 50.0,
                "T_kernel_bw_gap_us": 1750.0,
                "T_graph_launch_tax_us": 200.0,
                "T_host_sync_d2h_us": 200.0,
            },
        },
        {
            "model": "Dense-27B",
            "regime": "Speculative",
            "wall_us": 9000.0,
            "stream_gbps": 860.0,
            "sm_count": 82,
            "ops": [
                {"name": "gdn_verify", "op_type": "GATED_DELTA_NET", "us": 1800.0, "bytes": int(220e6), "blocks": 164},
                {"name": "dense_mlp", "op_type": "MUL_MAT", "us": 6850.0, "bytes": int(5200e6), "blocks": 328},
            ],
            "host_sync_us": 350.0,
            "five_bar_decomposition_us": {
                "T_weights_roof_us": 6300.0,
                "T_kv_state_roof_us": 400.0,
                "T_kernel_bw_gap_us": 1700.0,
                "T_graph_launch_tax_us": 250.0,
                "T_host_sync_d2h_us": 350.0,
            },
        },
    ]


class TestEvolveClosedLoopEngine(unittest.TestCase):
    def test_lazy_exports_available(self) -> None:
        self.assertIs(rooflab.HypothesisEvolutionLedger, HypothesisEvolutionLedger)
        self.assertIs(rooflab.rank_valley_targets, rank_valley_targets)
        self.assertIs(rooflab.render_evolution_markdown, render_evolution_markdown)
        self.assertIs(rooflab.render_evolution_ascii, render_evolution_ascii)

    def test_valley_ranking_and_falsification_filtering(self) -> None:
        fleet_rep = audit_fleet(_sample_fleet_inputs())
        ledger = HypothesisEvolutionLedger(ledger_name="test_evo")

        q1 = rank_valley_targets([fleet_rep], ledger=ledger, top_n=10)
        self.assertEqual(q1["schema"], "rooflab_valley_target_queue_v1")
        self.assertGreaterEqual(q1["actionable_count"], 3)
        top1 = q1["number_one_target"]
        self.assertIsNotNone(top1)
        self.assertEqual(top1["model"], "Dense-27B")
        self.assertEqual(top1["target_site"], "gdn_verify")
        self.assertEqual(top1["rank"], 1)

        # Falsify the #1 target in the ledger and re-rank: it MUST move to blocked_targets!
        ledger.mark_falsified(
            "FALS-GDN-01",
            reason="Spilled 64 B on sm_86 under cooperative warp layout",
            evidence="ptxas spill=64B",
            model=top1["model"],
            regime=top1["regime"],
            target_site=top1["target_site"],
            mutation_family=top1["suggested_family"],
        )
        q2 = rank_valley_targets([fleet_rep], ledger=ledger, top_n=10)
        self.assertEqual(q2["blocked_falsified_count"], 1)
        self.assertEqual(q2["blocked_targets"][0]["target_site"], "gdn_verify")
        self.assertEqual(q2["blocked_targets"][0]["falsified_ref_id"], "FALS-GDN-01")
        # Next #1 target should now be MoE-24B ffn_moe_logits
        self.assertEqual(q2["number_one_target"]["model"], "MoE-24B")
        self.assertEqual(q2["number_one_target"]["target_site"], "ffn_moe_logits")

        md = render_evolution_markdown(q2)
        self.assertIn("Blocked Falsified Paths", md)
        self.assertNotIn("\u2014", md)
        self.assertNotIn("\u2013", md)

    def test_blocks_known_falsifications_registry_and_local_retests(self) -> None:
        ledger = HypothesisEvolutionLedger(ledger_name="anti_retest")

        # 1. Known falsification: Cauchy-Schwarz lm_head pruning
        r_known = ledger.propose(
            hyp_id="H_CS",
            model="MoE-24B",
            regime="Plain B=1",
            target_site="lm_head",
            mutation_family="lm_head_cauchy_schwarz",
            hypothesis="Apply Cauchy-Schwarz upper-bound row pruning to lm_head",
        )
        self.assertFalse(r_known["accepted"])
        self.assertEqual(r_known["status"], "BLOCKED_FALSIFIED")
        self.assertEqual(r_known["falsification_check"]["source"], "known_falsifications")
        self.assertEqual(len(ledger.blocked_retests), 1)

        # 2. Known falsification via flag: --lora-draft
        r_flag = ledger.propose(
            hyp_id="H_LORA",
            model="Dense-27B",
            regime="Speculative",
            target_site="drafter",
            mutation_family="runtime_adapter",
            hypothesis="Evaluate adapter online",
            flags=["--lora-draft"],
        )
        self.assertFalse(r_flag["accepted"])
        self.assertEqual(r_flag["status"], "BLOCKED_FALSIFIED")

        # 3. Clean proposal -> fail at spill -> becomes FALSIFIED -> second proposal blocked!
        r_ok = ledger.propose(
            hyp_id="H_NEW_1",
            model="MoE-24B",
            regime="Plain B=1",
            target_site="ffn_moe_logits",
            mutation_family="moe_soa_fusion",
            hypothesis="Fuse RMSNorm into router GEMV",
            recoverable_us_est=600.0,
        )
        self.assertTrue(r_ok["accepted"])
        t1 = ledger.advance("H_NEW_1", "microbench", {"speedup_pct": 14.5, "eff_bw_gbps": 610.0})
        self.assertTrue(t1["stage_passed"])
        self.assertEqual(t1["next_stage"], "spill")

        t2 = ledger.advance("H_NEW_1", "spill", {"spill_bytes": 48, "stack_bytes": 16, "regs_per_thread": 96})
        self.assertFalse(t2["stage_passed"])
        self.assertEqual(t2["status"], "FALSIFIED")

        # Re-proposing the exact same path must be blocked automatically
        r_dup = ledger.propose(
            hyp_id="H_NEW_2",
            model="MoE-24B",
            regime="Plain B=1",
            target_site="ffn_moe_logits",
            mutation_family="moe_soa_fusion",
            hypothesis="Retry same router fusion",
        )
        self.assertFalse(r_dup["accepted"])
        self.assertEqual(r_dup["status"], "BLOCKED_FALSIFIED")
        self.assertEqual(r_dup["falsification_check"]["source"], "evolution_ledger")
        self.assertEqual(ledger.summary()["blocked_retests_prevented"], 3)

    def test_strict_stage_order_and_full_kept_promotion_and_persistence(self) -> None:
        ledger = HypothesisEvolutionLedger(ledger_name="full_lifecycle")
        res = ledger.propose(
            hyp_id="H_WIN",
            model="Dense-27B",
            regime="Speculative",
            target_site="gdn_verify",
            mutation_family="warp_register_state",
            hypothesis="Keep recurrent column state in warp registers across verify steps",
            recoverable_us_est=1200.0,
            wall_us_baseline=9000.0,
        )
        self.assertTrue(res["accepted"])

        # Out-of-order jump must fail when strict_order=True
        with self.assertRaises(ValueError):
            ledger.advance("H_WIN", "ab_ba", {"n_pairs": 6, "mean_delta_pct": 5.0, "p_perm": 0.0156})

        # Stage 1: microbench
        s1 = ledger.advance("H_WIN", "microbench", {"baseline_us": 1800.0, "candidate_us": 920.0, "eff_bw_gbps": 780.0})
        self.assertTrue(s1["stage_passed"])
        self.assertEqual(s1["next_stage"], "spill")

        # Stage 2: spill (multi-arch)
        s2 = ledger.advance(
            "H_WIN",
            "spill",
            {
                "sm_80": {"nonzero_spills": 0, "spill_bytes": 0, "stack_bytes": 0, "max_regs": 55},
                "sm_86": {"nonzero_spills": 0, "spill_bytes": 0, "stack_bytes": 0, "max_regs": 53},
                "sm_89": {"nonzero_spills": 0, "spill_bytes": 0, "stack_bytes": 0, "max_regs": 55},
            },
        )
        self.assertTrue(s2["stage_passed"])
        self.assertEqual(s2["next_stage"], "sanitizer")

        # Stage 3: sanitizer
        s3 = ledger.advance("H_WIN", "sanitizer", {"memcheck_errors": 0, "racecheck_errors": 0, "synccheck_errors": 0})
        self.assertTrue(s3["stage_passed"])
        self.assertEqual(s3["next_stage"], "kld")

        # Stage 4: kld (from raw logprobs)
        s4 = ledger.advance(
            "H_WIN",
            "kld",
            {
                "ref_logprobs": [
                    {"top_logprobs": [{"id": 1, "logprob": -0.02}, {"id": 2, "logprob": -4.0}]},
                    {"top_logprobs": [{"id": 5, "logprob": -0.08}, {"id": 6, "logprob": -2.5}]},
                ],
                "cand_logprobs": [
                    {"top_logprobs": [{"id": 1, "logprob": -0.02}, {"id": 2, "logprob": -4.0}]},
                    {"top_logprobs": [{"id": 5, "logprob": -0.08}, {"id": 6, "logprob": -2.5}]},
                ],
            },
        )
        self.assertTrue(s4["stage_passed"])
        self.assertEqual(s4["next_stage"], "ab_ba")

        # Stage 5a: confounded AB/BA triggers rerun_required without falsifying
        s5a = ledger.advance(
            "H_WIN",
            "ab_ba",
            {"n_pairs": 6, "mean_delta_pct": 4.2, "p_perm": 0.0156, "confound_warning": True},
        )
        self.assertFalse(s5a["stage_passed"])
        self.assertTrue(s5a["rerun_required"])
        self.assertEqual(s5a["status"], "IN_PROGRESS")

        # Stage 5b: clean counterbalanced AB/BA via raw samples -> KEPT!
        s5b = ledger.advance(
            "H_WIN",
            "ab_ba",
            {
                "baseline_samples": [110.0, 110.2, 109.9, 110.1, 110.0, 110.2],
                "candidate_samples": [122.0, 122.3, 121.9, 122.2, 122.1, 122.4],
                "pair_orders": ["AB", "BA", "AB", "BA", "AB", "BA"],
                "unexplained_residual_pct": 0.08,
                "vmswap_kb": 0,
                "majflt": 0,
            },
        )
        self.assertTrue(s5b["stage_passed"])
        self.assertEqual(s5b["status"], "KEPT")
        self.assertEqual(all(s5b["stages_passed"][st] for st in EVOLUTION_STAGES), True)

        # Round-trip JSONL persistence
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "evo.jsonl"
            ledger.save_jsonl(p)
            reloaded = HypothesisEvolutionLedger.load_jsonl(p)
            self.assertEqual(reloaded.ledger_name, "full_lifecycle")
            self.assertEqual(reloaded.hypotheses["H_WIN"].status, "KEPT")
            self.assertEqual(len(reloaded.hypotheses["H_WIN"].transitions), 6)

            rep = reloaded.summary()
            jtxt = evolution_report_to_json(rep)
            self.assertEqual(json.loads(jtxt)["counts"]["KEPT"], 1)
            md = render_evolution_markdown(rep)
            self.assertIn("H_WIN", md)
            self.assertNotIn("\u2014", md)
            self.assertNotIn("\u2013", md)
            asc = render_evolution_ascii(rep)
            for line in asc.splitlines():
                self.assertLessEqual(len(line), 78)

    def test_sanitizer_and_kld_failures_falsify_hypothesis(self) -> None:
        ledger = HypothesisEvolutionLedger()
        ledger.propose(
            hyp_id="H_SAN",
            model="M1",
            regime="Plain B=1",
            target_site="op_a",
            mutation_family="fam_a",
            hypothesis="Test sanitizer catch",
        )
        ledger.advance("H_SAN", "microbench", {"speedup_pct": 8.0})
        ledger.advance("H_SAN", "spill", {"spill_bytes": 0, "stack_bytes": 0})
        r_san = ledger.advance("H_SAN", "sanitizer", {"racecheck_errors": 2})
        self.assertFalse(r_san["stage_passed"])
        self.assertEqual(r_san["status"], "FALSIFIED")

        ledger.propose(
            hyp_id="H_KLD",
            model="M1",
            regime="Plain B=1",
            target_site="op_b",
            mutation_family="fam_b",
            hypothesis="Test KLD drift catch",
        )
        ledger.advance("H_KLD", "microbench", {"speedup_pct": 9.0})
        ledger.advance("H_KLD", "spill", {"spill_bytes": 0, "stack_bytes": 0})
        ledger.advance("H_KLD", "sanitizer", {"memcheck_errors": 0, "racecheck_errors": 0, "synccheck_errors": 0})
        r_kld = ledger.advance("H_KLD", "kld", {"kl_div": 0.02, "max_abs_logprob_diff": 0.3, "top1_agreement": 0.7})
        self.assertFalse(r_kld["stage_passed"])
        self.assertEqual(r_kld["status"], "FALSIFIED")

    def test_cli_closed_loop_workflow(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fleet_p = root / "fleet.json"
            ledger_p = root / "evo.jsonl"
            rep_json = root / "evo_report.json"
            rep_md = root / "evo_report.md"
            fleet_p.write_text(json.dumps(audit_fleet(_sample_fleet_inputs())), encoding="utf-8")

            # 1. Rank valleys via CLI
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["evolve", "rank", str(fleet_p), "--json"])
            self.assertEqual(rc, 0)
            q = json.loads(buf.getvalue())
            self.assertEqual(q["number_one_target"]["target_site"], "gdn_verify")

            # 2. Propose via CLI
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(
                    [
                        "evolve",
                        "propose",
                        str(ledger_p),
                        "--id",
                        "H_CLI_1",
                        "--model",
                        "Dense-27B",
                        "--regime",
                        "Speculative",
                        "--target",
                        "gdn_verify",
                        "--family",
                        "mid_valley_bw_opt",
                        "--hypothesis",
                        "Register-resident GDN tree verify",
                        "--recoverable-us",
                        "1200",
                    ]
                )
            self.assertEqual(rc, 0)

            # 3. Advance through all 5 stages via CLI
            for stage_args in (
                ["--stage", "microbench", "--speedup-pct", "18.5"],
                ["--stage", "spill", "--spill-bytes", "0", "--stack-bytes", "0", "--regs", "55"],
                ["--stage", "sanitizer", "--memcheck-errors", "0", "--racecheck-errors", "0", "--synccheck-errors", "0"],
                ["--stage", "kld", "--kl-div", "0.0", "--max-lp-diff", "0.0", "--top1", "1.0"],
                ["--stage", "ab_ba", "--n-pairs", "6", "--delta-pct", "11.2", "--p-perm", "0.0156", "--residual-pct", "0.05", "--vmswap-kb", "0"],
            ):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli.main(["evolve", "advance", str(ledger_p), "--id", "H_CLI_1", *stage_args])
                self.assertEqual(rc, 0)

            # 4. Falsify a separate path via CLI and verify check-falsified returns exit 2
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(
                    [
                        "evolve",
                        "falsify",
                        str(ledger_p),
                        "--id",
                        "H_DEAD",
                        "--model",
                        "MoE-24B",
                        "--regime",
                        "Plain B=1",
                        "--target",
                        "ffn_moe_logits",
                        "--family",
                        "tail_wave_split_k",
                        "--reason",
                        "Measured -3.2% regression in L2-cold microbench",
                    ]
                )
            self.assertEqual(rc, 0)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(
                    [
                        "evolve",
                        "check-falsified",
                        str(ledger_p),
                        "--model",
                        "MoE-24B",
                        "--regime",
                        "Plain B=1",
                        "--target",
                        "ffn_moe_logits",
                        "--family",
                        "tail_wave_split_k",
                    ]
                )
            self.assertEqual(rc, 2)

            # 5. Report JSON + Markdown with attached next-target queue
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(
                    [
                        "evolve",
                        "report",
                        str(ledger_p),
                        "--inputs",
                        str(fleet_p),
                        "--md",
                        "--out",
                        str(rep_json),
                        "--md-out",
                        str(rep_md),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(rep_json.is_file())
            self.assertTrue(rep_md.is_file())
            rep_data = json.loads(rep_json.read_text(encoding="utf-8"))
            self.assertEqual(rep_data["counts"]["KEPT"], 1)
            self.assertEqual(rep_data["counts"]["FALSIFIED"], 1)
            self.assertEqual(rep_data["valley_queue"]["blocked_falsified_count"], 1)

    def test_key_and_signature_helpers(self) -> None:
        k1 = normalize_hypothesis_key("ModelX", "plain_b1", "FFN_Down", "SoA_Fusion")
        k2 = normalize_hypothesis_key("modelx", "Plain B=1", "ffn_down", "soa_fusion")
        self.assertEqual(k1, k2)
        s1 = compute_hypothesis_signature("ModelX", "plain_b1", "FFN_Down", "SoA_Fusion", ["b", "a"])
        s2 = compute_hypothesis_signature("modelx", "Plain B=1", "ffn_down", "soa_fusion", ["a", "b"])
        self.assertEqual(s1, s2)
        self.assertEqual(len(s1), 24)


if __name__ == "__main__":
    unittest.main()
