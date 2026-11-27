"""Unit tests for Law 4 Hysteresis Cache & R_min^eff (`orion_opt_lab.hysteresis_cache`)."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from orion_opt_lab.cli import main as cli_main
from orion_opt_lab.hysteresis_cache import (
    EmpiricalMRC,
    GhostHitCusum,
    build_domain_heatmap,
    compute_r_min,
    compute_r_zc_vs_copy,
    estimate_hit_rate,
    replay_moe_trace,
)


class TestHysteresisCacheLaw4(unittest.TestCase):
    """Verify R_min^eff w/ exact IMC contention tax, EmpiricalMRC, GhostHitCusum, and trace replay."""

    def test_r_min_sync_vs_async_imc_contention_tax(self) -> None:
        # P52 real Layer-0 numbers: 4.27 MiB expert, DDR4 35.24 GB/s, GDDR5 88.03 GB/s, PCIe 12.95 GB/s
        r_sync = compute_r_min(
            expert_mib=4.27, bw_cpu_gbps=35.24, bw_gpu_gbps=88.03,
            alpha_us=8.2, beta_h2d_gbps=12.95, k_cpu_dma=0.702, k_dma_cpu=0.865, async_hide_frac=0.0,
        )
        r_async_cont = compute_r_min(
            expert_mib=4.27, bw_cpu_gbps=35.24, bw_gpu_gbps=88.03,
            alpha_us=8.2, beta_h2d_gbps=12.95, k_cpu_dma=0.702, k_dma_cpu=0.865, async_hide_frac=0.95,
        )
        r_async_nocont = compute_r_min(
            expert_mib=4.27, bw_cpu_gbps=35.24, bw_gpu_gbps=88.03,
            alpha_us=8.2, beta_h2d_gbps=12.95, k_cpu_dma=1.0, k_dma_cpu=1.0, async_hide_frac=0.95,
        )
        # Blocking upload requires ~4-6 hits; async hides stall but IMC tax (1 - k_cpu_dma) raises c_up_eff!
        self.assertGreater(r_sync.r_min_sync, 4.0)
        self.assertLess(r_async_cont.r_min_eff, r_sync.r_min_sync)
        self.assertAlmostEqual(r_async_cont.imc_contention_tax_us, 115.48, delta=0.5)
        self.assertGreater(r_async_cont.r_min_eff, r_async_nocont.r_min_eff * 3.0)

        # Short CPU concurrent window caps IMC tax at cpu_concurrent_us * (1/k_cd - 1)
        r_short_cpu = compute_r_min(
            expert_mib=4.27, bw_cpu_gbps=35.24, bw_gpu_gbps=88.03,
            alpha_us=8.2, beta_h2d_gbps=12.95, k_cpu_dma=0.702, k_dma_cpu=0.865,
            async_hide_frac=0.95, cpu_concurrent_us=100.0,
        )
        self.assertAlmostEqual(r_short_cpu.imc_contention_tax_us, 100.0 * ((1.0 / 0.702) - 1.0), delta=0.2)

    def test_empirical_mrc_monotone_interpolation_and_uncalibrated_floor(self) -> None:
        mrc = EmpiricalMRC.from_points([(0.0, 0.0), (0.10, 0.40), (0.25, 0.70), (1.0, 1.0)])
        self.assertAlmostEqual(mrc.predict_hit_rate(0.175), 0.55, places=3)
        h_cal, is_cal = estimate_hit_rate(250.0, 1000.0, mrc=mrc)
        self.assertTrue(is_cal)
        self.assertAlmostEqual(h_cal, 0.70, places=3)

        h_uncal, is_cal2 = estimate_hit_rate(250.0, 1000.0, mrc=None)
        self.assertFalse(is_cal2)
        self.assertAlmostEqual(h_uncal, 0.25, places=3)

    def test_ghost_hit_cusum_detects_phase_shift_and_beats_static_guard(self) -> None:
        det = GhostHitCusum(baseline_rate=0.08, drift_delta=0.04, threshold_h=0.35, base_margin=1.25, base_half_life=128)
        self.assertAlmostEqual(det.admit_margin, 1.25, places=3)
        self.assertEqual(det.half_life, 128)
        # Steady low ghost rate -> no shift
        self.assertFalse(det.update(2, 32))
        self.assertEqual(det.shifts_detected, 0)
        # Sudden topic shift (high ghost hit rate) -> triggers relaxation to margin=1.0, half_life=16
        self.assertTrue(det.update(20, 32))
        self.assertEqual(det.shifts_detected, 1)
        self.assertAlmostEqual(det.admit_margin, 1.0, places=3)
        self.assertEqual(det.half_life, 16)

        # 2-phase EN -> DE topic shift trace (slots=8):
        # Phase 1 builds very high EN counts on experts 0..7; Phase 2 shifts to DE experts 20..27!
        trace = [(0, i % 8) for i in range(400)] + [(0, 20 + (i % 8)) for i in range(240)]
        rmin = compute_r_min(expert_mib=4.0, bw_cpu_gbps=35.0, bw_gpu_gbps=88.0, async_hide_frac=0.95)
        res_static = replay_moe_trace(trace, capacity_slots=8, policy="static_guard", base_margin=1.25, base_half_life=256, r_min_result=rmin)
        res_cusum = replay_moe_trace(trace, capacity_slots=8, policy="cusum_guard", base_margin=1.25, base_half_life=256, r_min_result=rmin, cusum_window=16)
        self.assertGreater(res_cusum["phase_shifts_detected"], 0)
        self.assertGreater(res_cusum["hit_rate"], res_static["hit_rate"] + 0.15)
        self.assertGreater(res_cusum["net_saved_ms"], res_static["net_saved_ms"])

        # Domain heatmap + CLI smoke test
        hm = build_domain_heatmap(trace[:400], top_k=4)
        self.assertEqual(len(hm), 4)
        self.assertAlmostEqual(hm[0]["share"], 0.125, places=3)

        with tempfile.TemporaryDirectory() as td:
            tp = Path(td) / "experts.jsonl"
            tp.write_text("\n".join(json.dumps({"layer_id": l, "expert_id": e}) for l, e in trace[:80]) + "\n", encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["cache-replay", "--trace", str(tp), "--slots", "8", "--preload"])
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            self.assertIn("cusum_guard", out["replay"])
            self.assertGreater(out["r_min"]["r_min_sync"], out["r_min"]["r_min_eff"])

    def test_v2_knee_bw_and_zero_copy_vs_copy_crossover(self) -> None:
        # GH200 exact bandwidth crossover: 450 GB/s C2C vs 4000 GB/s HBM3 -> R* ~ 1.127 (integer R=2, NOT 3-4)
        gh = compute_r_zc_vs_copy(tensor_mib=4.0, alpha_copy_us=0.0, beta_copy_gbps=450.0, beta_zc_gbps=450.0, bw_vram_gbps=4000.0)
        self.assertFalse(gh["zero_copy_always_wins"])
        self.assertAlmostEqual(gh["r_star"], 1.0 / (1.0 - 450.0 / 4000.0), places=3)
        self.assertEqual(gh["recommended_min_reuse"], 2)

        # Apple UMA (B_zc == B_vram): zero-copy always wins
        uma = compute_r_zc_vs_copy(tensor_mib=4.0, alpha_copy_us=0.0, beta_copy_gbps=215.0, beta_zc_gbps=215.0, bw_vram_gbps=215.0)
        self.assertTrue(uma["zero_copy_always_wins"])
        self.assertIsNone(uma["r_star"])

        # Lower loaded-latency knee BW increases delta_t_hit -> lowers R_min_eff (caching pays off sooner)
        r_peak = compute_r_min(expert_mib=4.27, bw_cpu_gbps=35.24, bw_gpu_gbps=88.03, async_hide_frac=0.90)
        r_knee = compute_r_min(expert_mib=4.27, bw_cpu_gbps=35.24, bw_gpu_gbps=88.03, async_hide_frac=0.90, bw_cpu_knee_gbps=24.0, use_knee_bw=True)
        self.assertGreater(r_knee.delta_t_hit_us, r_peak.delta_t_hit_us)
        self.assertLess(r_knee.r_min_eff, r_peak.r_min_eff)


if __name__ == "__main__":
    unittest.main()
