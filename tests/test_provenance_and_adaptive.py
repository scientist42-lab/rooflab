"""TDD tests for GGUF drafter provenance checking, forecast error metrics, and adaptive A/B decisions.

All GGUF fixtures are synthesized in temporary directories (zero local model paths,
zero GPU usage, zero network calls).
"""

from __future__ import annotations

import importlib.util
import json
import math
import statistics
import struct
import tempfile
import unittest
from pathlib import Path

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
if HAS_NUMPY:
    import numpy as np  # type: ignore[import-not-found]
else:
    np = None  # type: ignore[assignment]

from rooflab.stats_gate import (
    adaptive_ab_decision,
    compute_forecast_metrics,
)
from rooflab.wsp_inspect import (
    GGUF_MAGIC,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
    check_drafter_provenance,
    provenance_to_dict,
)


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_synth_drafter_gguf(
    path: Path,
    *,
    arch: str = "gemma4-assistant",
    tensors: list[tuple[str, list[int], int, bytes]],
) -> None:
    """Write a minimal valid GGUF v3 file with 32-byte alignment."""
    kvs: list[tuple[str, int, bytes]] = [
        ("general.architecture", GGUF_TYPE_STRING, _pack_str(arch)),
        ("general.name", GGUF_TYPE_STRING, _pack_str("synth-drafter")),
        ("general.alignment", GGUF_TYPE_UINT32, struct.pack("<I", 32)),
    ]

    hdr = bytearray()
    hdr.extend(GGUF_MAGIC)
    hdr.extend(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
    for k, vt, payload in kvs:
        hdr.extend(_pack_str(k))
        hdr.extend(struct.pack("<I", vt))
        hdr.extend(payload)

    offsets: list[int] = []
    cur = 0
    for _, _, _, raw in tensors:
        offsets.append(cur)
        cur += len(raw)
        rem = cur % 32
        if rem:
            cur += 32 - rem

    for (name, dims, tid, _), off in zip(tensors, offsets):
        hdr.extend(_pack_str(name))
        hdr.extend(struct.pack("<I", len(dims)))
        for d in dims:
            hdr.extend(struct.pack("<Q", d))
        hdr.extend(struct.pack("<IQ", tid, off))

    rem_h = len(hdr) % 32
    if rem_h:
        hdr.extend(b"\x00" * (32 - rem_h))

    with path.open("wb") as f:
        f.write(hdr)
        written = 0
        for (_, _, _, raw), off in zip(tensors, offsets):
            if written < off:
                f.write(b"\x00" * (off - written))
                written = off
            f.write(raw)
            written += len(raw)


def _make_q4_0_bytes(n_elements: int, seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    n_blk = n_elements // 32
    return rng.integers(0, 255, size=n_blk * 18, dtype=np.uint8).tobytes()


def _make_q8_0_bytes(n_elements: int, seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    n_blk = n_elements // 32
    return rng.integers(0, 255, size=n_blk * 34, dtype=np.uint8).tobytes()


@unittest.skipUnless(HAS_NUMPY, "optional forensics extra (numpy) not installed")
class TestDrafterProvenance(unittest.TestCase):
    def test_same_checkpoint_different_quant_passes(self) -> None:
        """Q4_0 and Q8_0 quantized from the same parent checkpoint share identical F32 norms -> PASS."""
        rng = np.random.default_rng(101)
        norm0 = rng.normal(1.0, 0.15, size=128).astype(np.float32)
        out_norm = rng.normal(1.0, 0.10, size=128).astype(np.float32)
        scale0 = np.array([0.25], dtype=np.float32)
        bias0 = np.zeros(64, dtype=np.float32)

        with tempfile.TemporaryDirectory() as td:
            p_q4 = Path(td) / "same_q4.gguf"
            p_q8 = Path(td) / "same_q8.gguf"
            _write_synth_drafter_gguf(
                p_q4,
                tensors=[
                    ("blk.0.attn_norm.weight", [128], 0, norm0.tobytes()),
                    ("output_norm.weight", [128], 0, out_norm.tobytes()),
                    ("blk.0.layer_output_scale.weight", [1], 0, scale0.tobytes()),
                    ("blk.0.attn_q.bias", [64], 0, bias0.tobytes()),
                    ("token_embd.weight", [128, 64], 2, _make_q4_0_bytes(128 * 64, 1)),
                ],
            )
            # Tiny 1e-4 FP16 round-trip perturbation on norms still passes cleanly
            norm0_tiny = (norm0 + rng.normal(0.0, 1e-4, size=128)).astype(np.float32)
            _write_synth_drafter_gguf(
                p_q8,
                tensors=[
                    ("blk.0.attn_norm.weight", [128], 0, norm0_tiny.tobytes()),
                    ("output_norm.weight", [128], 0, out_norm.tobytes()),
                    ("blk.0.layer_output_scale.weight", [1], 0, scale0.tobytes()),
                    ("blk.0.attn_q.bias", [64], 0, bias0.tobytes()),
                    ("token_embd.weight", [128, 64], 8, _make_q8_0_bytes(128 * 64, 2)),
                ],
            )

            rep = check_drafter_provenance(p_q4, p_q8)
            self.assertEqual(rep.status, "PASS")
            self.assertTrue(rep.compatible)
            self.assertEqual(rep.n_compared_norm_bias, 4)
            self.assertEqual(rep.n_failed_tensors, 0)
            self.assertIsNotNone(rep.min_cosine_similarity)
            self.assertIsNotNone(rep.max_rel_l2_diff)
            self.assertGreaterEqual(rep.min_cosine_similarity, 0.999)
            self.assertLessEqual(rep.max_rel_l2_diff, 0.01)

            # Self-comparison must be exact 1.0 / 0.0
            rep_self = check_drafter_provenance(p_q4, p_q4)
            self.assertEqual(rep_self.status, "PASS")
            self.assertIsNotNone(rep_self.min_cosine_similarity)
            self.assertIsNotNone(rep_self.max_rel_l2_diff)
            self.assertAlmostEqual(rep_self.min_cosine_similarity, 1.0, places=6)
            self.assertAlmostEqual(rep_self.max_rel_l2_diff, 0.0, places=6)

            # Must serialize cleanly with allow_nan=False
            blob = json.dumps(provenance_to_dict(rep), allow_nan=False)
            self.assertIn("PASS", blob)

    def test_qat_vs_non_qat_mismatch_flagged(self) -> None:
        """Simulates QAT Q4_0 vs non-QAT Q8_0 (divergent F32 norm weights) -> PROVENANCE_MISMATCH."""
        rng = np.random.default_rng(202)
        norm_qat = rng.normal(1.0, 0.25, size=256).astype(np.float32)
        # Replicate ~35% rel_l2 / cos ~0.98 divergence observed between QAT and non-QAT MTP checkpoints
        norm_non_qat = (norm_qat * 0.72 + rng.normal(0.0, 0.28, size=256)).astype(np.float32)
        out_norm_a = rng.normal(1.0, 0.15, size=256).astype(np.float32)
        out_norm_b = (out_norm_a + rng.normal(0.0, 0.15, size=256)).astype(np.float32)

        with tempfile.TemporaryDirectory() as td:
            p_qat = Path(td) / "mtp_qat_q4.gguf"
            p_non = Path(td) / "mtp_nonqat_q8.gguf"
            _write_synth_drafter_gguf(
                p_qat,
                tensors=[
                    ("blk.0.attn_norm.weight", [256], 0, norm_qat.tobytes()),
                    ("output_norm.weight", [256], 0, out_norm_a.tobytes()),
                    ("token_embd.weight", [256, 32], 2, _make_q4_0_bytes(256 * 32, 3)),
                ],
            )
            _write_synth_drafter_gguf(
                p_non,
                tensors=[
                    ("blk.0.attn_norm.weight", [256], 0, norm_non_qat.tobytes()),
                    ("output_norm.weight", [256], 0, out_norm_b.tobytes()),
                    ("token_embd.weight", [256, 32], 8, _make_q8_0_bytes(256 * 32, 4)),
                ],
            )

            rep = check_drafter_provenance(p_qat, p_non)
            self.assertEqual(rep.status, "PROVENANCE_MISMATCH")
            self.assertFalse(rep.compatible)
            self.assertGreater(rep.n_failed_tensors, 0)
            self.assertGreater(rep.max_rel_l2_diff or 0.0, 0.05)

            # Symmetric check: reversing argument order gives identical decision and metrics
            rep_rev = check_drafter_provenance(p_non, p_qat)
            self.assertEqual(rep_rev.status, "PROVENANCE_MISMATCH")
            self.assertAlmostEqual(rep.min_cosine_similarity or 0.0, rep_rev.min_cosine_similarity or 0.0, places=6)
            self.assertAlmostEqual(rep.max_rel_l2_diff or 0.0, rep_rev.max_rel_l2_diff or 0.0, places=6)

    def test_scale_only_shift_caught_by_rel_l2(self) -> None:
        """Collinear norms (cos=1.0) scaled by 1.25x must still fail rel_l2 <= 0.05."""
        rng = np.random.default_rng(303)
        norm_a = rng.normal(1.0, 0.1, size=128).astype(np.float32)
        norm_b = (norm_a * 1.25).astype(np.float32)

        with tempfile.TemporaryDirectory() as td:
            pa = Path(td) / "a.gguf"
            pb = Path(td) / "b.gguf"
            _write_synth_drafter_gguf(pa, tensors=[("blk.0.attn_norm.weight", [128], 0, norm_a.tobytes())])
            _write_synth_drafter_gguf(pb, tensors=[("blk.0.attn_norm.weight", [128], 0, norm_b.tobytes())])

            rep = check_drafter_provenance(pa, pb)
            self.assertEqual(rep.status, "PROVENANCE_MISMATCH")
            self.assertAlmostEqual(rep.min_cosine_similarity or 0.0, 1.0, places=5)
            self.assertGreater(rep.max_rel_l2_diff or 0.0, 0.15)

    def test_schema_mismatch_and_missing_f32_guards(self) -> None:
        norm = np.ones(64, dtype=np.float32)
        with tempfile.TemporaryDirectory() as td:
            p_arch_a = Path(td) / "arch_a.gguf"
            p_arch_b = Path(td) / "arch_b.gguf"
            p_shape_b = Path(td) / "shape_b.gguf"
            p_nof32_a = Path(td) / "nof32_a.gguf"
            p_nof32_b = Path(td) / "nof32_b.gguf"

            _write_synth_drafter_gguf(p_arch_a, arch="gemma4-assistant", tensors=[("output_norm.weight", [64], 0, norm.tobytes())])
            _write_synth_drafter_gguf(p_arch_b, arch="dflash", tensors=[("output_norm.weight", [64], 0, norm.tobytes())])
            _write_synth_drafter_gguf(p_shape_b, arch="gemma4-assistant", tensors=[("output_norm.weight", [128], 0, np.ones(128, dtype=np.float32).tobytes())])
            _write_synth_drafter_gguf(p_nof32_a, tensors=[("token_embd.weight", [64, 32], 2, _make_q4_0_bytes(64 * 32, 7))])
            _write_synth_drafter_gguf(p_nof32_b, tensors=[("token_embd.weight", [64, 32], 8, _make_q8_0_bytes(64 * 32, 8))])

            r_arch = check_drafter_provenance(p_arch_a, p_arch_b)
            self.assertEqual(r_arch.status, "SCHEMA_MISMATCH")
            self.assertFalse(r_arch.compatible)

            r_shape = check_drafter_provenance(p_arch_a, p_shape_b)
            self.assertEqual(r_shape.status, "SCHEMA_MISMATCH")
            self.assertFalse(r_shape.compatible)

            r_nof32 = check_drafter_provenance(p_nof32_a, p_nof32_b)
            self.assertEqual(r_nof32.status, "INSUFFICIENT_F32_TENSORS")
            self.assertFalse(r_nof32.compatible)

    def test_nonfinite_f32_handled_without_nan_json(self) -> None:
        norm_ok = np.ones(32, dtype=np.float32)
        norm_nan = np.ones(32, dtype=np.float32)
        norm_nan[5] = np.nan
        with tempfile.TemporaryDirectory() as td:
            pa = Path(td) / "ok.gguf"
            pb = Path(td) / "nan.gguf"
            _write_synth_drafter_gguf(pa, tensors=[("output_norm.weight", [32], 0, norm_ok.tobytes())])
            _write_synth_drafter_gguf(pb, tensors=[("output_norm.weight", [32], 0, norm_nan.tobytes())])
            rep = check_drafter_provenance(pa, pb)
            self.assertEqual(rep.status, "PROVENANCE_MISMATCH")
            self.assertFalse(rep.compatible)
            # Must remain strictly finite for JSON serialization
            json.dumps(provenance_to_dict(rep), allow_nan=False)


class TestForecastMetrics(unittest.TestCase):
    def test_exact_hyndman_metrics_and_explicit_naive_scale(self) -> None:
        obs = [100.0, 200.0, 50.0, 150.0]
        pred = [110.0, 190.0, 60.0, 140.0]
        # Every absolute error is exactly 10.0
        # APEs: 10%, 5%, 20%, 6.666667% -> mean=10.416667%, median=8.333333%, max=20.0%
        # sMAPEs: 200*10/210, 200*10/390, 200*10/110, 200*10/290
        expected_smape = statistics.fmean([
            200.0 * 10.0 / 210.0,
            200.0 * 10.0 / 390.0,
            200.0 * 10.0 / 110.0,
            200.0 * 10.0 / 290.0,
        ])
        m = compute_forecast_metrics(obs, pred, naive_scale=20.0)
        self.assertAlmostEqual(m["mae"], 10.0, places=5)
        self.assertAlmostEqual(m["mape_pct"], 10.416667, places=4)
        self.assertAlmostEqual(m["median_ape_pct"], 8.333333, places=4)
        self.assertAlmostEqual(m["max_ape_pct"], 20.0, places=5)
        self.assertAlmostEqual(m["smape_pct"], float(expected_smape), places=4)
        self.assertAlmostEqual(m["mase"], 0.5, places=5)

    def test_default_naive_scale_in_sample_random_walk(self) -> None:
        obs = [10.0, 20.0, 30.0, 40.0]
        # Naive-1 scale = mean(|diff(obs)|) = 10.0; predicting obs[t-1] gives MAE=10.0 on tail
        pred = [10.0, 15.0, 25.0, 35.0]  # abs errs = [0, 5, 5, 5] -> MAE = 3.75 -> MASE = 0.375
        m = compute_forecast_metrics(obs, pred)
        self.assertAlmostEqual(m["mae"], 3.75, places=5)
        self.assertAlmostEqual(m["mase"], 0.375, places=5)

    def test_perfect_forecast_and_smape_symmetry(self) -> None:
        obs = [12.5, 45.0, 128.0]
        m0 = compute_forecast_metrics(obs, obs, naive_scale=5.0)
        self.assertEqual(m0["mae"], 0.0)
        self.assertEqual(m0["mape_pct"], 0.0)
        self.assertEqual(m0["median_ape_pct"], 0.0)
        self.assertEqual(m0["max_ape_pct"], 0.0)
        self.assertEqual(m0["smape_pct"], 0.0)
        self.assertEqual(m0["mase"], 0.0)

        a = [10.0, 40.0, 90.0]
        b = [14.0, 35.0, 99.0]
        self.assertAlmostEqual(
            compute_forecast_metrics(a, b)["smape_pct"],
            compute_forecast_metrics(b, a)["smape_pct"],
            places=6,
        )

    def test_small_denominator_mape_vs_median_ape_and_validation(self) -> None:
        # One tiny-denominator point inflates MAPE while Median APE stays robust
        obs = [5.0, 100.0, 110.0, 120.0, 130.0]
        pred = [7.5, 102.0, 112.2, 121.2, 131.3]
        m = compute_forecast_metrics(obs, pred)
        self.assertGreater(m["mape_pct"], m["median_ape_pct"] * 4.0)
        self.assertAlmostEqual(m["max_ape_pct"], 50.0, places=4)
        self.assertLess(m["median_ape_pct"], 2.1)

        with self.assertRaises(ValueError):
            compute_forecast_metrics([], [])
        with self.assertRaises(ValueError):
            compute_forecast_metrics([1.0, 2.0], [1.0])
        with self.assertRaises(ValueError):
            compute_forecast_metrics([1.0, math.nan], [1.0, 2.0])
        with self.assertRaises(ValueError):
            compute_forecast_metrics([1.0, 2.0], [1.0, 2.0], naive_scale=0.0)


class TestAdaptiveABDecision(unittest.TestCase):
    def test_stop_win_and_stop_loss_at_n3(self) -> None:
        win = adaptive_ab_decision([3.1, 3.4, 2.9], max_pairs=7)
        self.assertEqual(win["decision"], "STOP_WIN")
        self.assertGreater(win["t_ci95_low_pct"], 0.0)
        self.assertEqual(win["n_pairs"], 3)

        # Clear regression passing O'Brien-Fleming alpha-spent boundary at N=3/7
        loss = adaptive_ab_decision([-2.9, -3.1, -2.8], max_pairs=7)
        self.assertEqual(loss["decision"], "STOP_LOSS")
        self.assertLess(loss["t_ci95_high_pct"], 0.0)

        # Moderate N=3 regression below OBF alpha_inc=0.00275 properly extends instead of peeking
        marginal_loss = adaptive_ab_decision([-2.8, -3.2, -2.5], max_pairs=7)
        self.assertEqual(marginal_loss["decision"], "EXTEND_TO_5")

    def test_extend_to_5_and_extend_to_7_staged_escalation(self) -> None:
        # N=3 ambiguous with meaningful upside -> EXTEND_TO_5
        ambig3 = adaptive_ab_decision([1.4, 0.2, 1.8], max_pairs=7)
        self.assertEqual(ambig3["decision"], "EXTEND_TO_5")
        self.assertEqual(ambig3["recommended_total_pairs"], 5)

        # N=5 still straddling 0 with >0.5% plausible -> EXTEND_TO_7
        ambig5 = adaptive_ab_decision([0.9, -0.2, 1.1, 0.4, 0.7], max_pairs=7)
        self.assertEqual(ambig5["decision"], "EXTEND_TO_7")
        self.assertEqual(ambig5["recommended_total_pairs"], 7)

    def test_stop_neutral_at_max_pairs_and_tight_equivalence(self) -> None:
        # Reached max_pairs=7 still straddling zero -> STOP_NEUTRAL
        at_max = adaptive_ab_decision([0.6, -0.4, 0.8, -0.3, 0.5, -0.2, 0.4], max_pairs=7)
        self.assertEqual(at_max["decision"], "STOP_NEUTRAL")
        self.assertEqual(at_max["n_pairs"], 7)

        # Tightly bounded within noise/equivalence band at N=3 -> early STOP_NEUTRAL
        tight = adaptive_ab_decision([0.04, -0.03, 0.02], max_pairs=7)
        self.assertEqual(tight["decision"], "STOP_NEUTRAL")

        # Noise floor override: statistically >0 on raw deltas but below calibrated noise_floor_pct
        under_floor = adaptive_ab_decision([0.45, 0.48, 0.42], max_pairs=7, noise_floor_pct=0.8)
        self.assertNotEqual(under_floor["decision"], "STOP_WIN")

    def test_edge_cases_and_strict_json(self) -> None:
        # N=1 or N=2 below min_pairs=3 -> EXTEND_TO_5 (or EXTEND_TO_7 if max_pairs allows)
        d1 = adaptive_ab_decision([2.5], max_pairs=7)
        self.assertEqual(d1["decision"], "EXTEND_TO_5")
        json.dumps(d1, allow_nan=False)

        d2 = adaptive_ab_decision([2.0, 2.2], max_pairs=7)
        self.assertEqual(d2["decision"], "EXTEND_TO_5")
        json.dumps(d2, allow_nan=False)

        with self.assertRaises(ValueError):
            adaptive_ab_decision([])
        with self.assertRaises(ValueError):
            adaptive_ab_decision([1.0, float("inf")])


if __name__ == "__main__":
    unittest.main()
