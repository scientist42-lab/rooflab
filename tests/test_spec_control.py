"""Unit tests for Law 5 Online EWMA Speculative Control (`orion_opt_lab.spec_control`)."""

from __future__ import annotations

import contextlib
import io
import json
import random
import unittest

from orion_opt_lab.cli import main as cli_main
from orion_opt_lab.spec_control import (
    EwmaAcceptanceEstimator,
    SpeculativeKController,
    make_moe_verify_cost_fn,
    solve_optimal_k,
)


class TestSpecControlLaw5(unittest.TestCase):
    """Verify EWMA acceptance, Theorem 3 exact K* TPOT(K), W8 overlap, and hysteresis."""

    def test_ewma_survival_curve_and_theorem3_exact_k_star(self) -> None:
        est = EwmaAcceptanceEstimator(k_max=6, ewma_eta=0.5)
        self.assertFalse(est.is_calibrated)
        # Feed perfect 4/4 acceptances -> high survival curve
        for _ in range(8):
            est.update(4, 4)
        self.assertTrue(est.is_calibrated)
        self.assertGreater(est.expected_accepted(4), 4.8)

        # Low acceptance on MoE with Coupon-Collector fan-out -> K* MUST collapse to 0 (plain wins!)
        moe_v = make_moe_verify_cost_fn(
            t_verify_base_ms=33.0, expert_count=64, experts_active=4, expert_time_share=0.65, gamma=0.66
        )
        sol_low = solve_optimal_k(t_verify_base_ms=33.0, t_draft_step_ms=2.2, k_max=5, alpha=0.25, t_verify_fn=moe_v)
        self.assertEqual(sol_low.optimal_k, 0)
        self.assertFalse(sol_low.beats_plain_decode)
        self.assertAlmostEqual(sol_low.expected_speedup, 1.0, places=3)

        # High acceptance (alpha=0.85) on dense GPU -> K* >= 4 with strong speedup
        sol_hi = solve_optimal_k(t_verify_base_ms=24.0, t_draft_step_ms=1.2, k_max=6, alpha=0.85)
        self.assertTrue(sol_hi.beats_plain_decode)
        self.assertGreaterEqual(sol_hi.optimal_k, 4)
        self.assertGreater(sol_hi.expected_speedup, 2.2)

        # W8 PipeSpec overlap_frac=1.0 strictly improves expected speedup over overlap_frac=0.0
        sol_ser = solve_optimal_k(t_verify_base_ms=30.0, t_draft_step_ms=3.0, k_max=5, alpha=0.80, overlap_frac=0.0)
        sol_w8 = solve_optimal_k(t_verify_base_ms=30.0, t_draft_step_ms=3.0, k_max=5, alpha=0.80, overlap_frac=1.0)
        self.assertGreater(sol_w8.expected_speedup, sol_ser.expected_speedup)
        self.assertGreaterEqual(sol_w8.optimal_k, sol_ser.optimal_k)

    def test_dynamic_k_controller_truncates_on_oov_cliff_and_recovers(self) -> None:
        moe_v = make_moe_verify_cost_fn(
            t_verify_base_ms=40.0, expert_count=256, experts_active=8, expert_time_share=0.70, gamma=0.62
        )
        ctrl = SpeculativeKController(
            t_verify_base_ms=40.0, t_draft_step_ms=2.0, k_max=5, initial_k=3,
            ewma_eta=0.45, hysteresis_margin_pct=2.0, min_dwell_steps=2, t_verify_fn=moe_v,
        )
        # High-acceptance coding stretch keeps K >= 2
        for _ in range(5):
            st = ctrl.step(3, 3)
        self.assertGreaterEqual(st["current_k"], 2)

        # Sudden OOV German umlaut cliff (0/3 accepted) -> controller truncates down to K=0
        for _ in range(6):
            st = ctrl.step(max(1, ctrl.current_k), 0)
        self.assertEqual(st["current_k"], 0)

        # CLI smoke check
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["spec-control", "--alpha", "0.82", "--t-verify-base", "25.0", "--t-draft-step", "1.5", "--k-max", "5"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["beats_plain_decode"])
        self.assertGreater(parsed["optimal_k"], 0)

    def test_conditional_survival_no_double_decay_and_k_invariant_scalar(self) -> None:
        # Exact stationary geometric acceptance p=0.80 at K=4:
        # P(acc=0)=0.20 (125), P(1)=0.16 (100), P(2)=0.128 (80), P(3)=0.1024 (64), P(4)=0.4096 (256) out of 625.
        block_k4 = [0] * 125 + [1] * 100 + [2] * 80 + [3] * 64 + [4] * 256
        rng = random.Random(42)
        est_k4 = EwmaAcceptanceEstimator(k_max=6, ewma_eta=0.01)
        for _ in range(5):
            perm = list(block_k4)
            rng.shuffle(perm)
            for acc in perm:
                est_k4.update(4, acc)

        self.assertAlmostEqual(est_k4.alpha_scalar, 0.80, delta=0.025)
        surv = est_k4.survival_curve(4)
        for j, target in enumerate([0.80, 0.64, 0.512, 0.4096]):
            self.assertAlmostEqual(surv[j], target, delta=0.04)
        # True E[tau] = 1 + 0.8 + 0.64 + 0.512 + 0.4096 = 3.3616 (buggy double-decay gave ~2.68)
        self.assertAlmostEqual(est_k4.expected_accepted(4), 3.3616, delta=0.10)

        # K-invariance check at K=2: P(0)=0.20 (20), P(1)=0.16 (16), P(2)=0.64 (64) out of 100
        block_k2 = [0] * 20 + [1] * 16 + [2] * 64
        est_k2 = EwmaAcceptanceEstimator(k_max=6, ewma_eta=0.01)
        for _ in range(25):
            perm = list(block_k2)
            rng.shuffle(perm)
            for acc in perm:
                est_k2.update(2, acc)
        self.assertAlmostEqual(est_k2.alpha_scalar, 0.80, delta=0.025)


if __name__ == "__main__":
    unittest.main()
