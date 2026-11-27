"""TDD tests for Ding & Williams (SC19) First-Principles GPU Instruction Roofline."""

from __future__ import annotations

import json
import unittest

from orion_opt_lab.instruction_roofline import (
    GPU_ARCH_SPECS,
    QUANT_KERNEL_SPECS,
    compare_architectures,
    instruction_roofline_to_dict,
    predict_instruction_roofline,
    sweep_quant_batch,
)


class TestInstructionRoofline(unittest.TestCase):
    def test_arch_and_quant_specs_loaded_with_exact_hardware_bounds(self) -> None:
        for arch in ("sm_61", "sm_75", "sm_89"):
            self.assertIn(arch, GPU_ARCH_SPECS)
            spec = GPU_ARCH_SPECS[arch]
            self.assertGreater(spec.sm_count, 0)
            self.assertGreater(spec.bw_peak_gbps, 0.0)
            self.assertGreater(spec.clock_ghz, 0.0)
        for q in ("FP32", "Q8_0", "Q4_0", "Q4_K", "Q6_K"):
            self.assertIn(q, QUANT_KERNEL_SPECS)

        # Verify exact P1000 sm_61 ridge point: 4 SMs * 4 scheds * 1.5185 GHz / 88.086 GB/s = 0.2758
        p1000_fp32 = predict_instruction_roofline("sm_61", "FP32", batch_size=1)
        self.assertAlmostEqual(p1000_fp32.wips_peak_gwips, 24.296, places=2)
        self.assertAlmostEqual(p1000_fp32.i_ridge_peak, 0.2758, places=3)

    def test_sm61_explains_fp32_vs_quantized_eta_gap_from_first_principles(self) -> None:
        # Opus critique: why does FP32 GEMV hit ~0.935 (82.39 GB/s) while Q4_K B=1 hits ~0.68?
        fp32 = predict_instruction_roofline("sm_61", "FP32", batch_size=1)
        q8_0 = predict_instruction_roofline("sm_61", "Q8_0", batch_size=1)
        q4_0 = predict_instruction_roofline("sm_61", "Q4_0", batch_size=1)
        q4_k = predict_instruction_roofline("sm_61", "Q4_K", batch_size=1)
        q6_k = predict_instruction_roofline("sm_61", "Q6_K", batch_size=1)

        # FP32 GEMV matches measured 82.39 / 88.086 = 0.935 and is purely memory-BW bound
        self.assertGreaterEqual(fp32.eta_pred, 0.91)
        self.assertLessEqual(fp32.eta_pred, 0.96)
        self.assertEqual(fp32.primary_limiter, "MEMORY_BW_BOUND")

        # Q4_K B=1 falls squarely in Orion's measured 0.65..0.74 band and has heavy unpack share
        self.assertGreaterEqual(q4_k.eta_pred, 0.64)
        self.assertLessEqual(q4_k.eta_pred, 0.74)
        self.assertGreater(q4_k.unpack_share_pct, 25.0)
        self.assertLess(q4_k.r_inst_headroom, 1.0)  # Near/past effective instruction ridge!

        # Strict physical ordering on sm_61 B=1: FP32 > Q8_0 > Q4_0 > Q4_K
        self.assertGreater(fp32.eta_pred, q8_0.eta_pred)
        self.assertGreater(q8_0.eta_pred, q4_0.eta_pred)
        self.assertGreater(q4_0.eta_pred, q4_k.eta_pred)

        # Q6_K and Q4_K both sit in the measured quantized band (~0.64..0.82)
        self.assertGreaterEqual(q6_k.eta_pred, 0.62)
        self.assertLessEqual(q6_k.eta_pred, 0.76)
        self.assertGreaterEqual(q4_0.eta_pred, 0.75)
        self.assertLessEqual(q4_0.eta_pred, 0.86)

    def test_sm61_mmq_b4_dip_and_multi_gpu_headroom_ordering(self) -> None:
        # On Pascal sm_61, B=4 MMQ dips sharply below B=1 MMVQ due to DP4A instruction scaling + occupancy drop
        p1000_b1 = predict_instruction_roofline("sm_61", "Q4_K", batch_size=1)
        p1000_b4 = predict_instruction_roofline("sm_61", "Q4_K", batch_size=4)
        self.assertLess(p1000_b4.eta_pred, p1000_b1.eta_pred - 0.15)
        self.assertGreaterEqual(p1000_b4.eta_pred, 0.34)
        self.assertLessEqual(p1000_b4.eta_pred, 0.52)
        self.assertLess(p1000_b4.active_warps_per_sm, p1000_b1.active_warps_per_sm)

        # Multi-GPU comparison at B=1 Q4_K: L4 has much higher instruction headroom than T4 > P1000
        comp = compare_architectures("Q4_K", batch_size=1)
        self.assertGreater(comp["sm_89"]["r_inst_headroom"], comp["sm_75"]["r_inst_headroom"])
        self.assertGreater(comp["sm_75"]["r_inst_headroom"], comp["sm_61"]["r_inst_headroom"])
        # L4 (sm_89) is comfortably memory-bound on Q4_K B=1 (consistent with Chen 2026 ~81% floor)
        self.assertGreater(comp["sm_89"]["r_inst_headroom"], 2.0)
        self.assertGreaterEqual(comp["sm_89"]["eta_pred"], 0.78)

        # Sweep and strict finite JSON serialization
        rows = sweep_quant_batch("sm_61", quants=("FP32", "Q4_0", "Q4_K"), batches=(1, 4))
        self.assertEqual(len(rows), 6)
        payload = [instruction_roofline_to_dict(r) for r in rows]
        encoded = json.dumps(payload, allow_nan=False)
        self.assertIn("DEQUANT_INSTRUCTION", encoded)


if __name__ == "__main__":
    unittest.main()
