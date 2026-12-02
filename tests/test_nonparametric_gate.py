"""TDD tests for nonparametric A/B gating (Mann-Whitney U, Hodges-Lehmann CI),
longitudinal delta_iqr drift guard, and cross-GPU hold-out SKU validation.

Zero GPU runs, zero network calls, zero private host paths.
"""

from __future__ import annotations

import json
import math
import random
import statistics
import unittest

from rooflab.dag_solver import SiliconModel, predict_hybrid_step, stage_wgt_transfer_us
from rooflab.stats_gate import (
    compare_nonparametric_ab,
    compute_forecast_metrics,
    evaluate_delta_iqr_drift,
    hodges_lehmann_shift_ci,
    mann_whitney_u_test,
)


class TestMannWhitneyUTest(unittest.TestCase):
    def test_exact_small_sample_textbook_p_values(self) -> None:
        # Completely separated n1=n2=3 -> U=0, exact two-sided p = 2 / C(6,3) = 2/20 = 0.10
        r3 = mann_whitney_u_test([10.0, 11.0, 12.0], [20.0, 21.0, 22.0])
        self.assertEqual(r3["method"], "exact")
        self.assertEqual(r3["u_stat"], 0.0)
        self.assertEqual(r3["u_b"], 9.0)
        self.assertAlmostEqual(r3["p_value"], 0.10, places=6)
        self.assertFalse(r3["significant"])
        self.assertAlmostEqual(r3["rank_biserial"], 1.0, places=6)
        self.assertAlmostEqual(r3["cles"], 1.0, places=6)

        # Completely separated n1=n2=4 -> exact two-sided p = 2 / C(8,4) = 2/70 = 0.028571
        r4 = mann_whitney_u_test([1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0])
        self.assertEqual(r4["method"], "exact")
        self.assertAlmostEqual(r4["p_value"], 2.0 / 70.0, places=6)
        self.assertTrue(r4["significant"])

        # Completely separated n1=n2=5 -> exact two-sided p = 2 / C(10,5) = 2/252 = 0.007937
        r5 = mann_whitney_u_test([1.0, 2.0, 3.0, 4.0, 5.0], [6.0, 7.0, 8.0, 9.0, 10.0])
        self.assertAlmostEqual(r5["p_value"], 2.0 / 252.0, places=6)
        self.assertTrue(r5["significant"])

        # Reversed direction (B < A) flips rank_biserial sign while preserving exact p-value
        r5_rev = mann_whitney_u_test([6.0, 7.0, 8.0, 9.0, 10.0], [1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertAlmostEqual(r5_rev["p_value"], r5["p_value"], places=6)
        self.assertAlmostEqual(r5_rev["rank_biserial"], -1.0, places=6)
        self.assertAlmostEqual(r5_rev["cles"], 0.0, places=6)

    def test_ties_exact_and_asymptotic_and_identical_samples(self) -> None:
        # Identical constant samples -> exact tied DP gives p=1.0, z=0.0, strict finite JSON
        ident = mann_whitney_u_test([42.0, 42.0, 42.0, 42.0], [42.0, 42.0, 42.0, 42.0])
        self.assertEqual(ident["method"], "exact_tied")
        self.assertTrue(ident["has_ties"])
        self.assertAlmostEqual(ident["p_value"], 1.0, places=6)
        self.assertAlmostEqual(ident["z_stat"], 0.0, places=6)
        self.assertFalse(ident["significant"])
        json.dumps(ident, allow_nan=False)

        # Small heavily tied separated samples (comb(12,6)=924 <= 20000) use exact tied permutation DP
        tied = mann_whitney_u_test(
            [10.0, 10.0, 10.0, 11.0, 11.0, 11.0],
            [12.0, 12.0, 12.0, 13.0, 13.0, 13.0],
        )
        self.assertEqual(tied["method"], "exact_tied")
        self.assertTrue(tied["has_ties"])
        self.assertAlmostEqual(tied["p_value"], 2.0 / 924.0, places=6)
        self.assertGreater(tied["z_stat"], 2.5)
        self.assertTrue(tied["significant"])

        # Large tied samples (comb(24,12) > 20000) switch cleanly to tie-corrected asymptotic normal
        tied_big = mann_whitney_u_test(
            [10.0] * 6 + [11.0] * 6,
            [12.0] * 6 + [13.0] * 6,
        )
        self.assertEqual(tied_big["method"], "asymptotic")
        self.assertTrue(tied_big["has_ties"])
        self.assertLess(tied_big["p_value"], 0.001)
        self.assertTrue(tied_big["significant"])

    def test_large_sample_asymptotic_and_input_validation(self) -> None:
        rng = random.Random(77)
        a = [rng.gauss(50.0, 1.0) for _ in range(25)]
        b_same = [rng.gauss(50.0, 1.0) for _ in range(25)]
        b_shift = [rng.gauss(52.5, 1.0) for _ in range(25)]

        res_same = mann_whitney_u_test(a, b_same)
        res_shift = mann_whitney_u_test(a, b_shift)
        self.assertEqual(res_same["method"], "asymptotic")
        self.assertGreater(res_same["p_value"], 0.05)
        self.assertLess(res_shift["p_value"], 1e-6)
        self.assertTrue(res_shift["significant"])

        with self.assertRaises(ValueError):
            mann_whitney_u_test([], [1.0, 2.0])
        with self.assertRaises(ValueError):
            mann_whitney_u_test([1.0, math.nan], [1.0, 2.0])
        with self.assertRaises(ValueError):
            mann_whitney_u_test([1.0, 2.0], [1.0, 2.0], alpha=1.2)


class TestHodgesLehmannShiftCI(unittest.TestCase):
    def test_exact_shift_recovery_and_test_inversion_duality(self) -> None:
        # Exact constant shift: B = A + 5.0 -> HL shift must equal +5.0 exactly
        a = [10.0, 12.0, 15.0, 19.0, 24.0]
        b = [x + 5.0 for x in a]
        hl = hodges_lehmann_shift_ci(a, b, higher_is_better=True, alpha=0.05)
        self.assertAlmostEqual(hl["shift"], 5.0, places=6)
        self.assertEqual(hl["ci_method"], "exact")
        self.assertGreaterEqual(hl["achieved_confidence"], 0.95)
        self.assertLessEqual(hl["ci_low"], hl["shift"])
        self.assertGreaterEqual(hl["ci_high"], hl["shift"])

        # Exact Moses test-inversion duality on n1=n2=4: separated -> CI excludes 0 & p < 0.05
        a4 = [10.0, 11.0, 12.0, 13.0]
        b4 = [14.0, 15.0, 16.0, 17.0]
        hl4 = hodges_lehmann_shift_ci(a4, b4, higher_is_better=True)
        mw4 = mann_whitney_u_test(a4, b4)
        self.assertTrue(mw4["significant"])
        self.assertGreater(hl4["ci_low"], 0.0)
        self.assertGreater(hl4["shift_pct"], 25.0)
        self.assertGreater(hl4["ci_low_pct"], 0.0)

        # Lower-is-better latency: B faster (lower ms) -> positive shift & positive pct speedup
        hl_lat = hodges_lehmann_shift_ci(b4, a4, higher_is_better=False)
        self.assertAlmostEqual(hl_lat["shift"], 4.0, places=6)
        self.assertGreater(hl_lat["ci_low"], 0.0)
        self.assertGreater(hl_lat["shift_pct"], 20.0)

    def test_small_n_honest_confidence_and_large_n_asymptotic(self) -> None:
        # n1=n2=3 max achievable exact confidence is 1 - 2/20 = 0.90 (< 0.95)
        hl3 = hodges_lehmann_shift_ci([10.0, 11.0, 12.0], [20.0, 21.0, 22.0])
        self.assertEqual(hl3["ci_method"], "exact")
        self.assertAlmostEqual(hl3["achieved_confidence"], 0.90, places=4)
        json.dumps(hl3, allow_nan=False)

        # Large-N asymptotic CI contains true shift +3.0
        rng = random.Random(42)
        a_big = [rng.gauss(100.0, 2.0) for _ in range(35)]
        b_big = [rng.gauss(103.0, 2.0) for _ in range(35)]
        hl_big = hodges_lehmann_shift_ci(a_big, b_big, higher_is_better=True)
        self.assertEqual(hl_big["ci_method"], "asymptotic")
        self.assertLess(hl_big["ci_low"], 3.0)
        self.assertGreater(hl_big["ci_high"], 3.0)

    def test_compare_nonparametric_ab_verdicts_and_outlier_robustness(self) -> None:
        # Skewed outlier in candidate should NOT flip a genuine median win
        off = [44.0, 44.2, 43.9, 44.1, 44.0, 44.3]
        on_win = [46.5, 46.8, 46.4, 46.7, 46.6, 52.0]  # 1 upward jitter spike
        res_win = compare_nonparametric_ab(off, on_win, higher_is_better=True)
        self.assertEqual(res_win["stat_verdict"], "STAT_WIN")
        self.assertLess(res_win["mann_whitney"]["p_value"], 0.01)
        self.assertGreater(res_win["hodges_lehmann"]["shift_pct"], 5.0)
        self.assertIn("STAT_WIN", res_win["summary_line"])
        json.dumps(res_win, allow_nan=False)

        # Regression detected cleanly
        on_loss = [41.5, 41.2, 41.4, 41.6, 41.3, 41.1]
        res_loss = compare_nonparametric_ab(off, on_loss, higher_is_better=True)
        self.assertEqual(res_loss["stat_verdict"], "STAT_REGRESSION")
        self.assertLess(res_loss["hodges_lehmann"]["ci_high_pct"], 0.0)

        # Noise-floor override suppresses tiny sub-floor shift to NEUTRAL_OR_UNDERPOWERED
        on_tiny = [44.35, 44.40, 44.38, 44.42, 44.36, 44.45]
        res_floor = compare_nonparametric_ab(off, on_tiny, higher_is_better=True, noise_floor_pct=1.5)
        self.assertEqual(res_floor["stat_verdict"], "NEUTRAL_OR_UNDERPOWERED")


class TestDeltaIQRDriftGuard(unittest.TestCase):
    def test_stable_regression_and_improvement_fences(self) -> None:
        # Historical throughput series around 45.0 t/s (Q25~44.8, Q75~45.2, IQR~0.4)
        hist = [44.7, 45.1, 44.9, 45.3, 44.8, 45.2, 45.0, 45.1]

        stable = evaluate_delta_iqr_drift(hist, 44.95, higher_is_better=True)
        self.assertEqual(stable["status"], "STABLE")
        self.assertFalse(stable["regression_detected"])
        json.dumps(stable, allow_nan=False)

        reg = evaluate_delta_iqr_drift(hist, 43.2, higher_is_better=True)
        self.assertEqual(reg["status"], "REGRESSION_DRIFT")
        self.assertTrue(reg["regression_detected"])
        self.assertLess(reg["delta_iqr"], -3.0)
        self.assertLess(reg["delta_pct"], -3.0)

        imp = evaluate_delta_iqr_drift(hist, 47.0, higher_is_better=True)
        self.assertEqual(imp["status"], "IMPROVEMENT_SHIFT")
        self.assertFalse(imp["regression_detected"])
        self.assertGreater(imp["delta_iqr"], 3.0)

        # Lower-is-better latency: higher ms is REGRESSION_DRIFT, lower ms is IMPROVEMENT_SHIFT
        lat_hist = [100.0, 101.0, 99.5, 100.5, 100.2, 99.8, 100.4, 100.1]
        lat_reg = evaluate_delta_iqr_drift(lat_hist, [105.0, 105.5, 104.8], higher_is_better=False)
        self.assertEqual(lat_reg["status"], "REGRESSION_DRIFT")
        self.assertTrue(lat_reg["regression_detected"])

    def test_zero_iqr_floor_and_longitudinal_theil_sen_trend(self) -> None:
        # Constant zero-IQR history must not divide by zero or false-alarm on sub-floor noise
        const_hist = [50.0, 50.0, 50.0, 50.0, 50.0, 50.0]
        ok = evaluate_delta_iqr_drift(const_hist, 49.95, higher_is_better=True, min_effect_pct=0.5)
        self.assertEqual(ok["status"], "STABLE")
        self.assertGreater(ok["iqr_eff"], 0.0)

        drop = evaluate_delta_iqr_drift(const_hist, 48.0, higher_is_better=True, min_effect_pct=0.5)
        self.assertEqual(drop["status"], "REGRESSION_DRIFT")

        # Slow boiling-frog downward drift across 10 commits caught by Theil-Sen longitudinal guard
        drifting = [50.0, 49.7, 49.4, 49.0, 48.7, 48.3, 48.0, 47.6, 47.3, 47.0]
        res = evaluate_delta_iqr_drift(drifting, 46.7, higher_is_better=True)
        self.assertLess(res["theil_sen_slope_pct_per_step"], -0.5)
        self.assertTrue(res["longitudinal_drift_warning"])

        with self.assertRaises(ValueError):
            evaluate_delta_iqr_drift([1.0, 2.0, 3.0], 2.0)  # < 4 history points


class TestCrossGpuHoldOutSkuCheck(unittest.TestCase):
    """Cross-GPU hold-out SKU validation across discrete sm_61/sm_75/sm_89 and UMA profiles."""

    @staticmethod
    def _sku_models() -> dict[str, SiliconModel]:
        specs = {
            "p52_sm61": {
                "gpu_available": True,
                "gpu_device": {"arch": "sm_61", "cc_major": 6, "sm_count": 4, "clock_khz": 1500000, "l2_cache_bytes": 524288, "integrated": False},
                "derived": {
                    "cpu": {"peak_read_gbps": 30.37, "peak_copy_gbps": 21.99, "physical_cores": 6, "loaded_latency": {"b_knee_20pct_gbps": 20.32}},
                    "gpu_mem": {"peak_read_gbps": 88.09},
                    "pcie": {"alpha_us": 8.2, "beta_gbps": 12.83, "beta_d2h_gbps": 13.03, "pageable": {"h2d": {"beta_gbps": 10.33}}},
                    "gpu_control": {"loggp": {"o_s_stream_us": 1.07, "g_stream_us": 0.65, "o_s_graph_us": 1.20, "g_graph_us": 0.59, "l_plus_or_us": 5.55}, "stream_sync_rt_us": 1.9, "d2h_4b_flag_us": 7.6},
                },
            },
            "t4_sm75": {
                "gpu_available": True,
                "gpu_device": {"arch": "sm_75", "cc_major": 7, "sm_count": 40, "clock_khz": 1590000, "l2_cache_bytes": 4194304, "integrated": False},
                "derived": {
                    "cpu": {"peak_read_gbps": 52.0, "peak_copy_gbps": 45.53, "physical_cores": 4, "loaded_latency": {"b_knee_20pct_gbps": 33.7}},
                    "gpu_mem": {"peak_read_gbps": 230.0},
                    "pcie": {"alpha_us": 7.8, "beta_gbps": 12.12, "beta_d2h_gbps": 12.20, "pageable": {"h2d": {"beta_gbps": 4.34}}},
                    "gpu_control": {"loggp": {"o_s_stream_us": 1.1, "g_stream_us": 0.7, "o_s_graph_us": 1.2, "g_graph_us": 0.6, "l_plus_or_us": 5.1}, "stream_sync_rt_us": 2.0, "d2h_4b_flag_us": 7.2},
                },
            },
            "l4_sm89": {
                "gpu_available": True,
                "gpu_device": {"arch": "sm_89", "cc_major": 8, "sm_count": 58, "clock_khz": 2040000, "l2_cache_bytes": 50331648, "integrated": False},
                "derived": {
                    "cpu": {"peak_read_gbps": 65.51, "peak_copy_gbps": 48.67, "physical_cores": 6, "loaded_latency": {"b_knee_20pct_gbps": 38.40}},
                    "gpu_mem": {"peak_read_gbps": 258.27},
                    "pcie": {"alpha_us": 7.5, "beta_gbps": 12.13, "beta_d2h_gbps": 12.20, "pageable": {"h2d": {"beta_gbps": 4.24}}},
                    "gpu_control": {"loggp": {"o_s_stream_us": 1.1, "g_stream_us": 0.7, "o_s_graph_us": 1.2, "g_graph_us": 0.6, "l_plus_or_us": 4.8}, "stream_sync_rt_us": 2.0, "d2h_4b_flag_us": 7.0},
                },
            },
            "uma_soc": {
                "gpu_available": True,
                "gpu_device": {"arch": "sm_87", "cc_major": 8, "sm_count": 16, "clock_khz": 1300000, "l2_cache_bytes": 4194304, "integrated": True},
                "derived": {
                    "cpu": {"peak_read_gbps": 140.0, "peak_copy_gbps": 130.0, "physical_cores": 8},
                    "gpu_mem": {"peak_read_gbps": 180.0},
                    "pcie": {"alpha_us": 0.0, "beta_gbps": 140.0},
                    "gpu_control": {"stream_sync_rt_us": 1.5, "d2h_4b_flag_us": 0.0},
                },
            },
        }
        return {k: SiliconModel.from_silicon_json(v) for k, v in specs.items()}

    def test_zero_shot_holdout_sku_copy_wgt_accuracy_and_ordering(self) -> None:
        skus = self._sku_models()

        # Held-out T4 & L4 B=256 L=4096 empirical copy_wgt anchor observations (ms)
        holdout_cases = [
            ("t4_sm75", 12.08e9, 92, 1571.7),
            ("l4_sm89", 12.08e9, 92, 1557.6),
            ("l4_sm89", 18.18e9, 98, 2113.4),
            ("l4_sm89", 12.54e9, 54, 1689.9),
        ]
        obs_ms = [c[3] for c in holdout_cases]
        v31_ms = [stage_wgt_transfer_us(b, skus[s], n_stages=ns, pinned=False) / 1000.0 for s, b, ns, _ in holdout_cases]
        # Legacy v3 geometric mean baseline: sqrt(beta_pin * beta_pageable)
        v3_geom_ms = [
            (ns * (skus[s].alpha_us + skus[s].t_sync_us) + (b / 1e9) / math.sqrt(skus[s].beta_h2d_gbps * skus[s].beta_h2d_pageable_gbps) * 1e6) / 1000.0
            for s, b, ns, _ in holdout_cases
        ]

        m_v31 = compute_forecast_metrics(
            obs_ms,
            v31_ms,
            naive_scale=float(statistics.fmean(abs(o - g) for o, g in zip(obs_ms, v3_geom_ms))),
        )
        m_v3 = compute_forecast_metrics(obs_ms, v3_geom_ms)
        self.assertLess(m_v31["mape_pct"], 7.0)
        self.assertLess(m_v31["mape_pct"], m_v3["mape_pct"])
        self.assertLess(m_v31["mase"], 0.65)

        # Cross-SKU monotonicity on identical dense decode workload: L4 < T4 < P52
        step_p52 = predict_hybrid_step(skus["p52_sm61"], gpu_bytes=2.0e9, cpu_bytes=0.0, n_gpu_launches=300, batch_size=1, overlap_gpu_cpu=False)
        step_t4 = predict_hybrid_step(skus["t4_sm75"], gpu_bytes=2.0e9, cpu_bytes=0.0, n_gpu_launches=300, batch_size=1, overlap_gpu_cpu=False)
        step_l4 = predict_hybrid_step(skus["l4_sm89"], gpu_bytes=2.0e9, cpu_bytes=0.0, n_gpu_launches=300, batch_size=1, overlap_gpu_cpu=False)
        self.assertLess(step_l4["serial_us"], step_t4["serial_us"])
        self.assertLess(step_t4["serial_us"], step_p52["serial_us"])

        # UMA SKU pays zero PCIe staging cost
        self.assertEqual(stage_wgt_transfer_us(12.0e9, skus["uma_soc"], n_stages=60, pinned=False), 0.0)

        # Nonparametric cross-SKU gate cleanly resolves a +6% candidate gain across 5 runs per SKU
        for sku_name, base_us in [("p52_sm61", step_p52["serial_us"]), ("t4_sm75", step_t4["serial_us"]), ("l4_sm89", step_l4["serial_us"])]:
            off_lat = [base_us * f for f in (0.996, 1.002, 0.999, 1.004, 1.001)]
            on_lat = [base_us * 0.94 * f for f in (0.997, 1.003, 0.998, 1.001, 1.002)]
            gate = compare_nonparametric_ab(off_lat, on_lat, higher_is_better=False)
            self.assertEqual(gate["stat_verdict"], "STAT_WIN", msg=f"SKU {sku_name} failed win gate")
            self.assertGreater(gate["hodges_lehmann"]["shift_pct"], 5.0)


if __name__ == "__main__":
    unittest.main()
