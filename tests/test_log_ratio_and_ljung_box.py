"""TDD tests for Tofallis (2015) log-accuracy metrics, Hoefler & Belli (SC15) geomean ratio,
and Ljung-Box (1978) whiteness test with pure-stdlib/NumPy chi-squared survival & Bartlett N_eff.

Zero GPU runs, zero SciPy dependency, zero private host paths.
"""

from __future__ import annotations

import json
import math
import random
import statistics
import unittest

from rooflab.stats_gate import (
    compute_forecast_metrics,
    compute_log_accuracy_metrics,
    ljung_box_whiteness_test,
)


class TestLogAccuracyMetrics(unittest.TestCase):
    def test_exact_symmetric_log_ratio_and_geomean(self) -> None:
        # Multiplicative symmetry: 2x overprediction (+ln 2) and 2x underprediction (-ln 2)
        # cancel to exact geomean_ratio = 1.0 and signed_bias_pct = 0.0
        obs = [10.0, 20.0, 100.0, 200.0]
        pred = [20.0, 10.0, 200.0, 100.0]
        m = compute_log_accuracy_metrics(pred, obs)
        self.assertEqual(m["n"], 4)
        self.assertAlmostEqual(m["mean_log_ratio"], 0.0, places=6)
        self.assertAlmostEqual(m["geomean_ratio"], 1.0, places=6)
        self.assertAlmostEqual(m["signed_bias_pct"], 0.0, places=4)
        self.assertAlmostEqual(m["median_abs_log_ratio"], math.log(2.0), places=6)
        self.assertAlmostEqual(m["rms_log_ratio"], math.log(2.0), places=6)
        self.assertAlmostEqual(m["median_log_acc_pct"], 100.0, places=4)
        self.assertFalse(m["underpredict_bias_flag"])
        json.dumps(m, allow_nan=False)

    def test_tofallis_underprediction_bias_detection(self) -> None:
        # Uniform 15% underprediction: pred = 0.85 * obs -> ln(0.85) = -0.162519
        obs = [50.0, 100.0, 150.0, 200.0, 250.0]
        pred_under = [0.85 * x for x in obs]
        m_u = compute_log_accuracy_metrics(pred_under, obs)
        self.assertAlmostEqual(m_u["geomean_ratio"], 0.85, places=5)
        self.assertAlmostEqual(m_u["signed_bias_pct"], -15.0, places=3)
        self.assertAlmostEqual(m_u["mean_log_ratio"], math.log(0.85), places=5)
        self.assertAlmostEqual(m_u["p90_abs_log_ratio"], abs(math.log(0.85)), places=5)
        self.assertTrue(m_u["underpredict_bias_flag"])

        # Uniform 15% overprediction must NOT set underpredict_bias_flag
        pred_over = [1.15 * x for x in obs]
        m_o = compute_log_accuracy_metrics(pred_over, obs)
        self.assertAlmostEqual(m_o["geomean_ratio"], 1.15, places=5)
        self.assertAlmostEqual(m_o["signed_bias_pct"], 15.0, places=3)
        self.assertFalse(m_o["underpredict_bias_flag"])

    def test_forecast_metrics_additive_log_keys_and_validation(self) -> None:
        obs = [100.0, 200.0, 50.0, 150.0]
        pred = [110.0, 190.0, 60.0, 140.0]
        fm = compute_forecast_metrics(obs, pred, naive_scale=20.0)
        # Preserve original keys identically
        self.assertAlmostEqual(fm["mae"], 10.0, places=5)
        self.assertAlmostEqual(fm["mase"], 0.5, places=5)
        # Verify additive log-accuracy keys match standalone compute_log_accuracy_metrics(pred, obs)
        la = compute_log_accuracy_metrics(pred, obs)
        for key in (
            "mean_log_ratio",
            "geomean_ratio",
            "median_abs_log_ratio",
            "p90_abs_log_ratio",
            "rms_log_ratio",
            "median_log_acc_pct",
            "signed_bias_pct",
            "underpredict_bias_flag",
        ):
            self.assertIn(key, fm)
            self.assertEqual(fm[key], la[key])
        json.dumps(fm, allow_nan=False)

        # Zero values in compute_forecast_metrics must still succeed with None log keys
        fm_zero = compute_forecast_metrics([0.0, 10.0], [0.0, 11.0])
        self.assertIsNone(fm_zero["geomean_ratio"])
        self.assertFalse(fm_zero["underpredict_bias_flag"])
        json.dumps(fm_zero, allow_nan=False)

        with self.assertRaises(ValueError):
            compute_log_accuracy_metrics([], [])
        with self.assertRaises(ValueError):
            compute_log_accuracy_metrics([1.0, 0.0], [1.0, 2.0])
        with self.assertRaises(ValueError):
            compute_log_accuracy_metrics([1.0, -2.0], [1.0, 2.0])
        with self.assertRaises(ValueError):
            compute_log_accuracy_metrics([1.0, math.nan], [1.0, 2.0])


class TestLjungBoxWhitenessTest(unittest.TestCase):
    def test_white_noise_passes_and_ar1_fails_with_bartlett_neff(self) -> None:
        rng = random.Random(2026)
        white = [rng.gauss(0.0, 1.0) for _ in range(120)]
        lb_w = ljung_box_whiteness_test(white, max_lag=5)
        self.assertEqual(lb_w["df"], 5)
        self.assertGreater(lb_w["p_value"], 0.05)
        self.assertTrue(lb_w["white_noise_pass"])
        self.assertFalse(lb_w["autocorrelation_warning"])
        self.assertGreater(lb_w["bartlett_n_eff"], 80.0)
        json.dumps(lb_w, allow_nan=False)

        # Strong AR(1) persistence (phi = 0.75) must fail whiteness and shrink Bartlett N_eff sharply
        ar1 = [0.0]
        eps = [rng.gauss(0.0, 1.0) for _ in range(120)]
        for e in eps:
            ar1.append(0.75 * ar1[-1] + float(e))
        lb_a = ljung_box_whiteness_test(ar1[1:], max_lag=5)
        self.assertLess(lb_a["p_value"], 1e-6)
        self.assertFalse(lb_a["white_noise_pass"])
        self.assertTrue(lb_a["autocorrelation_warning"])
        self.assertGreater(lb_a["rho_1"], 0.55)
        self.assertLess(lb_a["bartlett_n_eff"], 40.0)
        # Verify Bartlett formula consistency: N * (1 - rho_1) / (1 + rho_1)
        expected_neff = 120.0 * (1.0 - lb_a["rho_1"]) / (1.0 + lb_a["rho_1"])
        self.assertAlmostEqual(lb_a["bartlett_n_eff"], expected_neff, delta=0.15)

    def test_exact_ljung_box_q_and_chi2_sf_accuracy(self) -> None:
        # Deterministic monotone sequence -> exact manual verification of Q_stat at max_lag=1
        res = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
        m = statistics.fmean(res)
        e = [x - m for x in res]
        rho1 = sum(a * b for a, b in zip(e[1:], e[:-1])) / sum(x * x for x in e)
        expected_q = 10.0 * 12.0 * (rho1 * rho1) / 9.0
        lb = ljung_box_whiteness_test(res, max_lag=1)
        self.assertAlmostEqual(lb["rho_1"], rho1, places=6)
        self.assertAlmostEqual(lb["q_stat"], expected_q, places=5)
        self.assertEqual(lb["df"], 1)
        # For df=1, chi2 survival function is erfc(sqrt(q/2))
        expected_p = math.erfc(math.sqrt(expected_q / 2.0))
        self.assertAlmostEqual(lb["p_value"], expected_p, places=5)
        self.assertFalse(lb["white_noise_pass"])

    def test_constant_residuals_and_invalid_inputs(self) -> None:
        lb_const = ljung_box_whiteness_test([3.0, 3.0, 3.0, 3.0, 3.0, 3.0])
        self.assertEqual(lb_const["q_stat"], 0.0)
        self.assertEqual(lb_const["p_value"], 1.0)
        self.assertTrue(lb_const["white_noise_pass"])
        self.assertFalse(lb_const["autocorrelation_warning"])
        self.assertAlmostEqual(lb_const["bartlett_n_eff"], 6.0, places=4)

        with self.assertRaises(ValueError):
            ljung_box_whiteness_test([1.0, 2.0])
        with self.assertRaises(ValueError):
            ljung_box_whiteness_test([1.0, 2.0, 3.0, 4.0], max_lag=4)
        with self.assertRaises(ValueError):
            ljung_box_whiteness_test([1.0, math.inf, 3.0, 4.0])


if __name__ == "__main__":
    unittest.main()
