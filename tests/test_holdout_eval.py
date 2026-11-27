"""TDD tests for Frozen Hold-Out Evaluation Harness (SHA-256 split lock + Tofallis Log-Ratio + NIS z_WH)."""

from __future__ import annotations

import json
import math
import unittest

from orion_opt_lab.holdout_eval import (
    HoldoutRecord,
    assert_disjoint_splits,
    compute_prediction_digest,
    compute_split_digest,
    evaluate_frozen_holdout,
    verify_frozen_lock,
)


def _make_holdout_records() -> list[HoldoutRecord]:
    return [
        HoldoutRecord("t4-qwen-b1", "sm_75", "qwen36-35b", "Q4_K_M", 1, 100.0, 104.0, 5.0, "holdout"),
        HoldoutRecord("t4-qwen-b4", "sm_75", "qwen36-35b", "Q4_K_M", 4, 120.0, 115.0, 6.0, "holdout"),
        HoldoutRecord("t4-gemma-b1", "sm_75", "gemma4-26b", "Q4_0", 1, 80.0, 82.0, 4.0, "holdout"),
        HoldoutRecord("t4-lfm-b1", "sm_75", "lfm24b", "Q4_K_M", 1, 60.0, 58.0, 3.0, "holdout"),
    ]


class TestHoldoutEval(unittest.TestCase):
    def test_split_digest_order_invariance_and_tamper_detection(self) -> None:
        recs = _make_holdout_records()
        d1 = compute_split_digest(recs, split_name="holdout")
        d2 = compute_split_digest(list(reversed(recs)), split_name="holdout")
        self.assertEqual(len(d1), 64)
        self.assertEqual(d1, d2)

        # Updating model predictions MUST NOT change the frozen ground-truth split digest
        recs_v2 = [
            HoldoutRecord(r.record_id, r.hardware, r.model, r.quant, r.batch_size, r.observed_ms, r.predicted_ms * 1.02, r.pred_std_ms, r.split)
            for r in recs
        ]
        self.assertEqual(compute_split_digest(recs_v2, split_name="holdout"), d1)
        self.assertNotEqual(compute_prediction_digest(recs), compute_prediction_digest(recs_v2))

        # Changing observed_ms or dropping a record breaks the frozen split lock
        tampered = list(recs[:-1])
        self.assertNotEqual(compute_split_digest(tampered, split_name="holdout"), d1)
        chk = verify_frozen_lock(tampered, d1, split_name="holdout", strict=False)
        self.assertFalse(chk["locked"])
        with self.assertRaises(ValueError):
            verify_frozen_lock(tampered, d1, split_name="holdout", strict=True)

    def test_disjoint_split_guard_blocks_calibration_leakage(self) -> None:
        cal = [
            HoldoutRecord("p52-qwen-b1", "sm_61", "qwen36-35b", "Q4_K_M", 1, 140.0, 138.0, 7.0, "calibration"),
            HoldoutRecord("l4-qwen-b1", "sm_89", "qwen36-35b", "Q4_K_M", 1, 42.0, 41.0, 2.0, "calibration"),
        ]
        hold = _make_holdout_records()
        ok = assert_disjoint_splits(cal, hold)
        self.assertTrue(ok["disjoint"])
        self.assertEqual(ok["n_calibration"], 2)
        self.assertEqual(ok["n_holdout"], 4)

        # Same record_id leaked into holdout -> raises ValueError
        leaked_id = hold + [HoldoutRecord("p52-qwen-b1", "sm_61", "other", "Q4_0", 1, 99.0, 99.0, 5.0, "holdout")]
        with self.assertRaises(ValueError):
            assert_disjoint_splits(cal, leaked_id)

        # Same physical sample tuple under renamed record_id -> raises ValueError
        leaked_tuple = hold + [HoldoutRecord("renamed-rec", "sm_61", "qwen36-35b", "Q4_K_M", 1, 140.0, 141.0, 7.0, "holdout")]
        with self.assertRaises(ValueError):
            assert_disjoint_splits(cal, leaked_tuple)

        # Calibration-labeled record inside holdout list -> raises ValueError
        mislabeled = hold + [HoldoutRecord("extra-cal", "sm_75", "m", "Q4_0", 1, 50.0, 50.0, 2.0, "calibration")]
        with self.assertRaises(ValueError):
            assert_disjoint_splits(cal, mislabeled)

    def test_evaluate_frozen_holdout_metrics_and_underpredict_bias(self) -> None:
        cal = [
            HoldoutRecord("p52-qwen-b1", "sm_61", "qwen36-35b", "Q4_K_M", 1, 140.0, 138.0, 7.0, "calibration"),
        ]
        hold = _make_holdout_records()
        digest = compute_split_digest(hold, split_name="holdout")

        rep = evaluate_frozen_holdout(
            hold,
            split_name="holdout",
            expected_split_digest=digest,
            calibration_records=cal,
            model_iteration_count=3,
        )
        self.assertTrue(rep["digest_verified"])
        self.assertTrue(rep["disjoint_verified"])
        self.assertEqual(rep["n_records"], 4)
        self.assertEqual(rep["model_iteration_count"], 3)
        self.assertEqual(rep["hardware_skus"], ["sm_75"])

        # Exact Tofallis log-accuracy check
        expected_lrs = [math.log(r.predicted_ms / r.observed_ms) for r in hold]
        self.assertAlmostEqual(rep["mean_log_ratio"], sum(expected_lrs) / 4.0, places=5)
        self.assertAlmostEqual(rep["geomean_ratio"], math.exp(sum(expected_lrs) / 4.0), places=5)
        self.assertFalse(rep["underpredict_bias_flag"])

        # Percentage and NIS / Wilson-Hilferty checks
        self.assertGreater(rep["mape_pct"], 2.0)
        self.assertLess(rep["mape_pct"], 5.0)
        self.assertLess(rep["max_ape_pct"], 5.0)
        self.assertIsNotNone(rep["mase"])
        self.assertEqual(rep["nis_df"], 4)
        self.assertTrue(rep["nis_95_pass"])
        self.assertLess(abs(rep["z_wh"]), 1.96)
        self.assertIn("sm_75", rep["per_hardware_summary"])

        # Strict finite JSON check
        encoded = json.dumps(rep, allow_nan=False)
        self.assertIn(digest, encoded)

        # Systematic under-predictor triggers underpredict_bias_flag + NIS failure
        under = [
            HoldoutRecord(r.record_id, r.hardware, r.model, r.quant, r.batch_size, r.observed_ms, r.observed_ms * 0.70, 2.0, "holdout")
            for r in hold
        ]
        rep_under = evaluate_frozen_holdout(under, split_name="holdout")
        self.assertTrue(rep_under["underpredict_bias_flag"])
        self.assertLess(rep_under["signed_bias_pct"], -25.0)
        self.assertFalse(rep_under["nis_95_pass"])
        self.assertGreater(rep_under["z_wh"], 1.96)


if __name__ == "__main__":
    unittest.main()
