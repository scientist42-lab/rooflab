"""TDD tests for v3.3 Dual-Pipe ALU+LSU Instruction Roofline & Multi-SM Tail-Wave Model."""

from __future__ import annotations

import json
import unittest

from orion_opt_lab.instruction_roofline import (
    GPU_ARCH_SPECS,
    QUANT_KERNEL_SPECS,
    MatrixShapeSpec,
    compare_architectures,
    compute_mmvq_launch_geometry,
    compute_model_tail_wave_summary,
    compute_tail_wave_efficiency,
    instruction_roofline_to_dict,
    predict_instruction_roofline,
    sweep_quant_batch,
)


def _gemma4_e2b_matrices() -> list[MatrixShapeSpec]:
    """Exact active 2D decode weight geometry from gemma-4-E2B (1,278.22 MB, Q4_0)."""
    return [
        MatrixShapeSpec("ffn_gate_up_12k", 12288, 1536, "Q4_0", 424_673_280),
        MatrixShapeSpec("token_embd_lm", 262144, 1536, "Q4_0", 226_492_416),
        MatrixShapeSpec("ffn_down_12k", 1536, 12288, "Q4_0", 212_336_640),
        MatrixShapeSpec("ffn_gate_up_6k", 6144, 1536, "Q4_0", 159_252_480),
        MatrixShapeSpec("ffn_down_6k", 1536, 6144, "Q4_0", 79_626_240),
        MatrixShapeSpec("attn_o_2k", 1536, 2048, "Q4_0", 49_545_216),
        MatrixShapeSpec("attn_q_2k", 2048, 1536, "Q4_0", 49_545_216),
        MatrixShapeSpec("attn_o_4k", 1536, 4096, "Q4_0", 24_772_608),
        MatrixShapeSpec("attn_q_4k", 4096, 1536, "Q4_0", 24_772_608),
        MatrixShapeSpec("attn_kv_256", 256, 1536, "Q4_0", 10_398_720),
        MatrixShapeSpec("ple_model_proj", 8960, 1536, "Q4_0", 7_741_440),
        MatrixShapeSpec("ple_layer_proj", 1536, 256, "Q4_0", 7_741_440),
        MatrixShapeSpec("attn_kv_512", 512, 1536, "Q4_0", 1_327_104),
    ]


class TestInstructionRoofline(unittest.TestCase):
    def test_arch_and_quant_specs_loaded_with_exact_hardware_bounds(self) -> None:
        for arch in ("sm_61", "sm_75", "sm_80", "sm_89", "sm_120"):
            self.assertIn(arch, GPU_ARCH_SPECS)
            spec = GPU_ARCH_SPECS[arch]
            self.assertGreater(spec.sm_count, 0)
            self.assertGreater(spec.bw_peak_gbps, 0.0)
            self.assertGreater(spec.clock_ghz, 0.0)
            self.assertEqual(spec.lsu_warp_inst_per_cycle_per_sm, 1.0)
        for q in ("FP32", "Q8_0", "Q4_0", "Q4_K", "Q6_K"):
            self.assertIn(q, QUANT_KERNEL_SPECS)

        # Verify exact P1000 sm_61 ridge points:
        # ALU: 4 SMs * 4 scheds * 1.5185 GHz / 88.086 GB/s = 0.2758 peak, 0.2151 eff
        # LSU: 4 SMs * 1 LSU    * 1.5185 GHz * 0.78 / 88.086 GB/s = 0.05379 eff (4:1 ratio)
        p1000_fp32 = predict_instruction_roofline("sm_61", "FP32", batch_size=1)
        self.assertAlmostEqual(p1000_fp32.wips_peak_gwips, 24.296, places=2)
        self.assertAlmostEqual(p1000_fp32.i_ridge_peak, 0.2758, places=3)
        self.assertAlmostEqual(p1000_fp32.i_ridge_lsu_eff, 0.05379, places=4)

    def test_sm61_explains_fp32_vs_quantized_eta_gap_from_first_principles(self) -> None:
        fp32 = predict_instruction_roofline("sm_61", "FP32", batch_size=1)
        q8_0 = predict_instruction_roofline("sm_61", "Q8_0", batch_size=1)
        q4_0 = predict_instruction_roofline("sm_61", "Q4_0", batch_size=1)
        q4_k = predict_instruction_roofline("sm_61", "Q4_K", batch_size=1)
        q6_k = predict_instruction_roofline("sm_61", "Q6_K", batch_size=1)

        # FP32 GEMV matches measured 82.39 / 88.086 = 0.935 and is purely memory-BW bound
        self.assertGreaterEqual(fp32.eta_pred, 0.91)
        self.assertLessEqual(fp32.eta_pred, 0.96)
        self.assertEqual(fp32.primary_limiter, "MEMORY_BW_BOUND")

        # Q4_K B=1 falls squarely in measured 0.65..0.74 band and has heavy unpack share
        self.assertGreaterEqual(q4_k.eta_pred, 0.64)
        self.assertLessEqual(q4_k.eta_pred, 0.74)
        self.assertGreater(q4_k.unpack_share_pct, 25.0)
        self.assertLess(q4_k.r_inst_headroom, 1.0)
        # B=1 MMVQ is NOT LSU-bound (r_lsu > 1.4)
        self.assertGreater(q4_k.r_lsu_headroom, 1.4)
        self.assertGreater(q8_0.r_lsu_headroom, 1.4)

        # Strict physical ordering on sm_61 B=1: FP32 > Q8_0 > Q4_0 > Q4_K
        self.assertGreater(fp32.eta_pred, q8_0.eta_pred)
        self.assertGreater(q8_0.eta_pred, q4_0.eta_pred)
        self.assertGreater(q4_0.eta_pred, q4_k.eta_pred)

        self.assertGreaterEqual(q6_k.eta_pred, 0.62)
        self.assertLessEqual(q6_k.eta_pred, 0.76)
        self.assertGreaterEqual(q4_0.eta_pred, 0.75)
        self.assertLessEqual(q4_0.eta_pred, 0.86)

    def test_sm61_mmq_b4_dip_and_multi_gpu_headroom_ordering(self) -> None:
        p1000_b1 = predict_instruction_roofline("sm_61", "Q4_K", batch_size=1)
        p1000_b4 = predict_instruction_roofline("sm_61", "Q4_K", batch_size=4)
        self.assertLess(p1000_b4.eta_pred, p1000_b1.eta_pred - 0.15)
        self.assertGreaterEqual(p1000_b4.eta_pred, 0.34)
        self.assertLessEqual(p1000_b4.eta_pred, 0.52)
        self.assertLess(p1000_b4.active_warps_per_sm, p1000_b1.active_warps_per_sm)

        comp = compare_architectures("Q4_K", batch_size=1)
        self.assertGreater(comp["sm_89"]["r_inst_headroom"], comp["sm_75"]["r_inst_headroom"])
        self.assertGreater(comp["sm_75"]["r_inst_headroom"], comp["sm_61"]["r_inst_headroom"])
        self.assertGreater(comp["sm_89"]["r_inst_headroom"], 2.0)
        self.assertGreaterEqual(comp["sm_89"]["eta_pred"], 0.78)

        rows = sweep_quant_batch("sm_61", quants=("FP32", "Q4_0", "Q4_K"), batches=(1, 4))
        self.assertEqual(len(rows), 6)
        payload = [instruction_roofline_to_dict(r) for r in rows]
        encoded = json.dumps(payload, allow_nan=False)
        self.assertIn("DEQUANT_INSTRUCTION", encoded)

    def test_dev2_sm61_q80_dual_pipe_lsu_roofline_and_w5_1e_to_w5_10_ladder(self) -> None:
        # 1. Pre-W5-1E Q8_0 B=6 (104r -> 16w/SM occ=2, 34B unaligned coal=0.91, 1-LSU/SM wall)
        pre_w51e = predict_instruction_roofline("sm_61", "Q8_0", batch_size=6, mmq_regs_override=104)
        self.assertEqual(pre_w51e.active_warps_per_sm, 16)
        self.assertAlmostEqual(pre_w51e.eta_coalesce, 0.91, places=3)
        self.assertAlmostEqual(pre_w51e.r_lsu_headroom, 0.613, delta=0.005)
        self.assertAlmostEqual(pre_w51e.eta_pred, 0.463, delta=0.005)

        # 2. Post-W5-1E-v2 Q8_0 B=6 (64r -> 32w/SM occ=4): LSU pipe becomes primary limiter
        post_w51e = predict_instruction_roofline("sm_61", "Q8_0", batch_size=6)
        self.assertEqual(post_w51e.active_warps_per_sm, 32)
        self.assertEqual(post_w51e.primary_limiter, "LSU_PIPE_BOUND")
        self.assertAlmostEqual(post_w51e.eta_pred, 0.536, delta=0.005)
        w51e_mmq_gain_pct = 100.0 * (post_w51e.eta_pred / pre_w51e.eta_pred - 1.0)
        self.assertGreater(w51e_mmq_gain_pct, 13.0)
        self.assertLess(w51e_mmq_gain_pct, 19.0)

        # 3. Post-W5-10 Q8_0 SMEM +4 stride LDS.128 (20.5 -> 9.0..9.5 LDS/trip): clears LSU wall
        post_w510_cons = predict_instruction_roofline(
            "sm_61", "Q8_0", batch_size=6, mmq_lsu_dot_scale=9.5 / 20.5
        )
        post_w510 = predict_instruction_roofline(
            "sm_61", "Q8_0", batch_size=6, mmq_lsu_dot_scale=9.0 / 20.5
        )
        self.assertGreater(post_w510_cons.r_lsu_headroom, 0.93)
        self.assertAlmostEqual(post_w510.r_lsu_headroom, 0.959, delta=0.005)
        self.assertAlmostEqual(post_w510.eta_pred, 0.632, delta=0.008)
        w510_mmq_gain_pct = 100.0 * (post_w510.eta_pred / post_w51e.eta_pred - 1.0)
        self.assertGreater(w510_mmq_gain_pct, 15.0)

        # 4. High-SM GPUs (T4/L4) are NOT LSU-bound on Q8_0 B=6
        l4_q8 = predict_instruction_roofline("sm_89", "Q8_0", batch_size=6)
        self.assertGreater(l4_q8.r_lsu_headroom, 3.0)

    def test_dev3_zero_new_param_tail_wave_closes_l4_residual_and_stays_neutral_on_p1000(self) -> None:
        mats = _gemma4_e2b_matrices()

        # 1. Exact launch geometry check on gemma4-e2b ffn_down (M=1536, K=12288, Q4_0)
        nblk_b1, nw_b1, rpb_b1, sk_b1 = compute_mmvq_launch_geometry("sm_89", "Q4_0", 1536, 12288, batch_size=1)
        self.assertEqual((nblk_b1, nw_b1, rpb_b1, sk_b1), (1536, 4, 1, False))
        nblk_b4, nw_b4, rpb_b4, _ = compute_mmvq_launch_geometry("sm_89", "Q4_0", 1536, 12288, batch_size=4)
        self.assertEqual((nblk_b4, nw_b4, rpb_b4), (768, 4, 2))
        # ple_layer_proj (M=1536, K=256) triggers small_k on B=1 -> rpb=4 -> nblk=384
        nblk_ple, _, rpb_ple, sk_ple = compute_mmvq_launch_geometry("sm_89", "Q4_0", 1536, 256, batch_size=1)
        self.assertEqual((nblk_ple, rpb_ple, sk_ple), (384, 4, True))

        # 2. 4-SM Quadro P1000 (sm_61): wave_eff_LT is neutral (~0.998) and split-K is NO_GO (+0.0%)
        p52_b1 = compute_model_tail_wave_summary("sm_61", mats, batch_size=1)
        self.assertGreater(p52_b1["wave_eff_lt"], 0.995)
        self.assertEqual(p52_b1["split_k_gain_pct"], 0.0)

        # 3. 58-SM NVIDIA L4 (sm_89) B=1: monotonic straggler-tail efficiency with exact QI4_0=4
        #    (small_k triggers on K=1536 Q4_0 layers -> wave_eff_LT ~0.941, eta 0.864 -> 0.813)
        l4_b1 = compute_model_tail_wave_summary("sm_89", mats, batch_size=1)
        self.assertGreater(l4_b1["wave_eff_sm"], 0.980)
        self.assertAlmostEqual(l4_b1["wave_eff_lt"], 0.941, delta=0.008)
        l4_ir_q40 = predict_instruction_roofline("sm_89", "Q4_0", batch_size=1)
        eta_eff_l4 = l4_ir_q40.eta_pred * l4_b1["wave_eff_lt"]
        self.assertAlmostEqual(eta_eff_l4, 0.813, delta=0.012)
        self.assertGreaterEqual(l4_b1["split_k_gain_pct"], 0.0)

        # 4. L4 B=4 & A100/Blackwell B=1..8: severe tail-wave starvation & strong split-K headroom
        l4_b4 = compute_model_tail_wave_summary("sm_89", mats, batch_size=4)
        self.assertLess(l4_b4["wave_eff_lt"], 0.93)
        self.assertGreater(l4_b4["split_k_gain_pct"], 5.0)

        a100_b1 = compute_model_tail_wave_summary("sm_80", mats, batch_size=1)
        a100_b8 = compute_model_tail_wave_summary("sm_80", mats, batch_size=8)
        bw_b4 = compute_model_tail_wave_summary("sm_120", mats, batch_size=4)
        self.assertLess(a100_b1["wave_eff_lt"], 0.80)
        self.assertGreater(a100_b1["split_k_gain_pct"], 10.0)
        self.assertGreater(a100_b8["split_k_gain_pct"], 38.0)
        self.assertLess(bw_b4["wave_eff_lt"], 0.68)
        self.assertGreater(bw_b4["split_k_gain_pct"], 25.0)

        # 5. Optional single-matrix wave scaling wired cleanly into predict_instruction_roofline
        single = predict_instruction_roofline("sm_89", "Q4_0", batch_size=1, matrix_rows=1536, matrix_cols=12288)
        tw_ffn = compute_tail_wave_efficiency("sm_89", "Q4_0", 1536, 12288, batch_size=1)
        self.assertAlmostEqual(single.wave_eff_lt, tw_ffn.wave_eff_lt, places=4)
        self.assertAlmostEqual(single.eta_pred_with_wave, single.eta_pred * single.wave_eff_lt, delta=0.002)
        json.dumps(l4_b1, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
