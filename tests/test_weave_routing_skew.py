"""Unit tests for MoE routing-skew, duplicate-pair, and straggler models (E1-E5)."""

from __future__ import annotations

import contextlib
import io
import json
import math
import unittest

from rooflab.cli import main as cli_main
from rooflab.dag_solver import (
    SiliconModel,
    predict_hybrid_step,
    predict_moe_routing_skew_step,
)
from rooflab.spec_control import (
    _binomial_tail_table,
    _zipf_expert_inclusion_probs,
    compute_moe_skew_tail_factor,
    expected_max_expert_load,
    make_moe_verify_cost_fn,
    make_silicon_verify_cost_fn,
    solve_optimal_k,
)


class TestWeaveRoutingSkew(unittest.TestCase):
    """Verify routing-skew E1-E5 identities, continuity at s->0+, empirical validation, and CLI."""

    def test_e1_to_e4_identities_and_reference_table(self) -> None:
        # Reference table (Section 3.2, s=0, C=8)
        refs = [
            (256, 8, 16, 101.96, 7e-8, 3.27),
            (128, 8, 16, 82.42, 1.4e-5, 4.15),
            (32, 4, 16, 28.22, 1.2e-3, 5.07),
            (32, 4, 8, 21.00, 0.0, 3.24),
        ]
        for e_cnt, k_act, b_val, exp_u, exp_d, exp_l in refs:
            sk = compute_moe_skew_tail_factor(
                b_val, e_cnt, k_act, sm_count=82, ctas_per_expert=16, zipf_s=0.0, tile_tokens=8
            )
            self.assertAlmostEqual(sk["u_eff_skewed"], exp_u, delta=0.02)
            self.assertAlmostEqual(sk["d_dup"], exp_d, delta=max(1e-5, 0.25 * exp_d))
            self.assertAlmostEqual(sk["l_lo"], exp_l, delta=0.02)
            self.assertGreaterEqual(sk["l_hi"], sk["l_lo"])

            # Contract 3.2.1: s=0 matches exact U_unif to 1e-12
            qs0 = _zipf_expert_inclusion_probs(e_cnt, k_act, 0.0)
            tables0 = [_binomial_tail_table(b_val, q) for q in qs0]
            u_exact = sum(t[0] for t in tables0)
            u_formula = float(e_cnt) * (1.0 - (1.0 - float(k_act) / float(e_cnt)) ** b_val)
            self.assertAlmostEqual(u_exact, u_formula, delta=1e-12)

            # Contract 3.2.7: sum_e sum_m S_e(m) == B * k across s in {0.0, 0.8, 1.2}
            for s in (0.0, 0.8, 1.2):
                qs = _zipf_expert_inclusion_probs(e_cnt, k_act, s)
                self.assertAlmostEqual(sum(qs), float(k_act), delta=1e-10)
                tables = [_binomial_tail_table(b_val, q) for q in qs]
                self.assertAlmostEqual(sum(sum(t) for t in tables), float(b_val * k_act), delta=1e-9)

                # Contract 3.2.4 & 3.2.7: N_pairs(C) non-increasing in C and bounded
                n_prev = float("inf")
                u_s = sum(t[0] for t in tables)
                for c_w in (1, 4, 8, b_val, b_val + 4):
                    sk_c = compute_moe_skew_tail_factor(
                        b_val, e_cnt, k_act, zipf_s=s, tile_tokens=c_w
                    )
                    n_c = sk_c["n_pairs"]
                    upper = min(float(b_val * k_act), float(e_cnt * math.ceil(b_val / c_w)))
                    self.assertGreaterEqual(n_c, u_s - 1e-6)
                    self.assertLessEqual(n_c, upper + 1e-6)
                    self.assertLessEqual(n_c, n_prev + 1e-6)
                    n_prev = n_c
                # C=1 gives N_pairs == B*k; C>=B or None gives pair_mult == 1.0
                sk_c1 = compute_moe_skew_tail_factor(b_val, e_cnt, k_act, zipf_s=s, tile_tokens=1)
                self.assertAlmostEqual(sk_c1["n_pairs"], float(b_val * k_act), delta=1e-4)
                sk_none = compute_moe_skew_tail_factor(b_val, e_cnt, k_act, zipf_s=s, tile_tokens=None)
                self.assertEqual(sk_none["pair_mult"], 1.0)

    def test_continuity_at_zero_and_b1_exact(self) -> None:
        # B=1 exactness across all skew values
        for s in (0.0, 1e-4, 0.8, 1.2):
            self.assertEqual(expected_max_expert_load(1, 256, 8, zipf_s=s), 1.0)
            sk1 = compute_moe_skew_tail_factor(1, 256, 8, sm_count=82, ctas_per_expert=16, zipf_s=s)
            self.assertEqual(sk1["n_pairs"], 8.0)
            self.assertEqual(sk1["l_lo"], 1.0)
            self.assertEqual(sk1["l_hi"], 1.0)
            self.assertEqual(sk1["tail_factor"], 1.0)
            self.assertEqual(sk1["straggler_wave_penalty_pct"], 0.0)

        # Continuity at s -> 0+ (no jump discontinuity!)
        sk0 = compute_moe_skew_tail_factor(8, 128, 8, sm_count=82, ctas_per_expert=44, zipf_s=0.0)
        sk_eps = compute_moe_skew_tail_factor(8, 128, 8, sm_count=82, ctas_per_expert=44, zipf_s=1e-4)
        self.assertEqual(sk0["tail_factor"], 1.0)
        self.assertLess(abs(sk_eps["tail_factor"] - 1.0), 1e-4)
        self.assertLess(abs(sk_eps["p_rel"] - sk0["p_rel"]), 1e-4)

        v0 = make_moe_verify_cost_fn(
            t_verify_base_ms=3.2, expert_count=128, experts_active=8, expert_time_share=0.55, skew_zipf_s=0.0
        )
        veps = make_moe_verify_cost_fn(
            t_verify_base_ms=3.2, expert_count=128, experts_active=8, expert_time_share=0.55, skew_zipf_s=1e-4
        )
        self.assertLess(abs(veps(8) - v0(8)), 1e-4)

    def test_monotonicity_and_k_star_behavior(self) -> None:
        skews = (0.0, 0.4, 0.7, 0.9, 1.0)
        l_los: list[float] = []
        k_stars: list[int] = []
        for s in skews:
            sk = compute_moe_skew_tail_factor(
                16, 256, 8, sm_count=82, ctas_per_expert=16, zipf_s=s, tile_tokens=8
            )
            l_los.append(float(sk["l_lo"]))
            v_fn = make_moe_verify_cost_fn(
                t_verify_base_ms=5.0,
                expert_count=256,
                experts_active=8,
                expert_time_share=0.70,
                skew_zipf_s=s,
                sm_count=82,
                ctas_per_expert=16,
                tile_tokens=8,
            )
            sol = solve_optimal_k(
                t_verify_base_ms=5.0, t_draft_step_ms=0.75, k_max=6, alpha=0.80, t_verify_fn=v_fn
            )
            k_stars.append(sol.optimal_k)

        for i in range(len(skews) - 1):
            self.assertLessEqual(l_los[i], l_los[i + 1] + 1e-12)
            self.assertGreaterEqual(k_stars[i], k_stars[i + 1])
        self.assertGreater(l_los[-1], l_los[0])

    def test_empirical_counts_validation_and_hot_straggler(self) -> None:
        # Invalid empirical_counts MUST raise ValueError (Contract 3.2.3)
        with self.assertRaises(ValueError):
            compute_moe_skew_tail_factor(4, 32, 4, empirical_counts=[1] * 16)  # wrong length
        with self.assertRaises(ValueError):
            compute_moe_skew_tail_factor(4, 32, 4, empirical_counts=[1] * 15 + [0] * 17)  # sum != 16
        with self.assertRaises(ValueError):
            compute_moe_skew_tail_factor(4, 32, 4, empirical_counts=[5] + [1] * 11 + [0] * 20)  # c > B=4
        with self.assertRaises(ValueError):
            compute_moe_skew_tail_factor(4, 32, 4, empirical_counts=[-1, 2] + [1] * 15 + [0] * 15)  # c < 0

        # Valid deterministic balanced counts (q_e in {0, 1}) at B=4, E=32, k=4 -> sum=16 -> exact 0.0%
        bal_exact = [4] * 4 + [0] * 28
        bal_det = compute_moe_skew_tail_factor(
            4, 32, 4, sm_count=82, ctas_per_expert=16, empirical_counts=bal_exact
        )
        self.assertTrue(bal_det["used_empirical_counts"])
        self.assertEqual(bal_det["straggler_wave_penalty_pct"], 0.0)
        self.assertEqual(bal_det["recommended_schedule"], "static_cta")

        # Valid uniform empirical counts at B=4, E=32, k=4 -> sum=16 -> static_cta (< 1.5%)
        bal_counts = [1] * 16 + [0] * 16
        bal = compute_moe_skew_tail_factor(
            4, 32, 4, sm_count=82, ctas_per_expert=16, empirical_counts=bal_counts
        )
        self.assertTrue(bal["used_empirical_counts"])
        self.assertEqual(bal["u_eff"], 16.0)
        self.assertLess(bal["straggler_wave_penalty_pct"], 1.5)
        self.assertEqual(bal["recommended_schedule"], "static_cta")

        # Valid hot straggler at B=12, E=32, k=4 -> sum=48, hot expert=12 tokens (> C=8), 36 tokens across 18 others
        hot_counts = [12] + [2] * 18 + [0] * 13
        hot = compute_moe_skew_tail_factor(
            12, 32, 4, sm_count=82, ctas_per_expert=16, empirical_counts=hot_counts, tile_tokens=8
        )
        self.assertGreater(hot["d_dup"], 0.0)
        self.assertGreater(hot["straggler_wave_penalty_pct"], 1.5)
        self.assertEqual(hot["recommended_schedule"], "dynamic_tile_stealing")

    def test_backward_compatibility_xshare_and_cli_wiring(self) -> None:
        base_fn = make_moe_verify_cost_fn(
            t_verify_base_ms=5.0, expert_count=256, experts_active=8, expert_time_share=0.65
        )
        zero_skew_fn = make_moe_verify_cost_fn(
            t_verify_base_ms=5.0,
            expert_count=256,
            experts_active=8,
            expert_time_share=0.65,
            skew_zipf_s=0.0,
        )
        for b in range(1, 17):
            self.assertEqual(base_fn(b), zero_skew_fn(b))

        # Reconciled XShare U_eff(s) < U_unif -> apply_xshare_dedup=True lowers verify cost vs False
        xs_fn = make_moe_verify_cost_fn(
            t_verify_base_ms=5.0,
            expert_count=256,
            experts_active=8,
            expert_time_share=0.65,
            skew_zipf_s=0.8,
            apply_xshare_dedup=True,
        )
        no_xs_fn = make_moe_verify_cost_fn(
            t_verify_base_ms=5.0,
            expert_count=256,
            experts_active=8,
            expert_time_share=0.65,
            skew_zipf_s=0.8,
            apply_xshare_dedup=False,
        )
        self.assertLess(xs_fn(8), no_xs_fn(8))

        model = SiliconModel(gpu_sm_count=82, bw_gpu_gbps=912.1)
        si_fn = make_silicon_verify_cost_fn(
            model,
            t_verify_base_ms=5.0,
            n_gpu_launches=200,
            expert_count=256,
            experts_active=8,
            expert_time_share=0.65,
            skew_zipf_s=0.8,
        )
        self.assertGreater(si_fn(8), base_fn(8))

        plain = predict_hybrid_step(model, gpu_bytes=400e6, cpu_bytes=0.0, batch_size=16, n_experts=256)
        self.assertNotIn("straggler_wave_penalty_pct", plain)

        skewed = predict_hybrid_step(
            model,
            gpu_bytes=400e6,
            cpu_bytes=0.0,
            batch_size=16,
            n_experts=256,
            routing_skew_zipf=0.8,
            experts_active=8,
            ctas_per_expert=16,
        )
        self.assertIn("u_eff", skewed)
        self.assertIn("max_expert_tokens", skewed)
        self.assertIn("straggler_wave_penalty_pct", skewed)
        self.assertEqual(skewed["recommended_schedule"], "dynamic_tile_stealing")
        self.assertGreater(skewed["overlapped_us"], plain["overlapped_us"])

        step_info = predict_moe_routing_skew_step(
            model, batch_size=16, expert_count=256, experts_active=8, zipf_s=0.8
        )
        self.assertIn("e2e_step_penalty_pct", step_info)
        self.assertIn("u_eff_xshare", step_info)
        self.assertGreater(step_info["l_hi"], step_info["l_lo"])

        # CLI checks
        buf_legacy = io.StringIO()
        with contextlib.redirect_stdout(buf_legacy):
            rc = cli_main([
                "spec-control", "--alpha", "0.80", "--t-verify-base", "5.0",
                "--t-draft-step", "0.75", "--experts", "256", "--active-experts", "8", "--expert-share", "0.70",
            ])
        self.assertEqual(rc, 0)
        legacy = json.loads(buf_legacy.getvalue())
        self.assertNotIn("skew_diagnostics", legacy)

        buf_skew = io.StringIO()
        with contextlib.redirect_stdout(buf_skew):
            rc2 = cli_main([
                "spec-control", "--alpha", "0.80", "--t-verify-base", "5.0",
                "--t-draft-step", "0.75", "--experts", "256", "--active-experts", "8",
                "--expert-share", "0.70", "--skew-zipf", "0.9", "--sm-count", "82",
            ])
        self.assertEqual(rc2, 0)
        skew_out = json.loads(buf_skew.getvalue())
        self.assertIn("skew_diagnostics", skew_out)
        self.assertLessEqual(skew_out["optimal_k"], legacy["optimal_k"])

        buf_dag = io.StringIO()
        with contextlib.redirect_stdout(buf_dag):
            rc3 = cli_main([
                "dag-solve", "--batch-size", "16", "--experts", "256", "--active-experts", "8",
                "--ctas-per-expert", "16", "--routing-skew-zipf", "0.8", "--json",
            ])
        self.assertEqual(rc3, 0)
        dag_out = json.loads(buf_dag.getvalue())
        self.assertIn("u_eff", dag_out)
        self.assertIn("max_expert_tokens", dag_out)
        self.assertIn("straggler_wave_penalty_pct", dag_out)
        self.assertEqual(dag_out["recommended_schedule"], "dynamic_tile_stealing")


if __name__ == "__main__":
    unittest.main()
