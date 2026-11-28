"""TDD tests for System Model v3.2 in dag_solver: Instruction Roofline eta_q(B) + XShare skewed occupancy."""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

from orion_opt_lab.dag_solver import (
    SiliconModel,
    _resolve_roofline_arch,
    cc_logged_bytes_dedup,
    gpu_mem_attainment,
    gpu_mem_attainment_details,
    occupancy_logged_bytes_dedup,
    predict_hybrid_step,
    xshare_skewed_occupancy,
)
from orion_opt_lab.instruction_roofline import predict_instruction_roofline
from orion_opt_lab.holdout_eval import (
    HoldoutRecord,
    assert_disjoint_splits,
    compute_split_digest,
    evaluate_frozen_holdout,
)


def _p52_silicon() -> SiliconModel:
    return SiliconModel(
        profile_id="sm_61",
        bw_cpu_gbps=30.369,
        bw_cpu_copy_gbps=21.99,
        bw_cpu_knee_gbps=20.315,
        bw_gpu_gbps=88.086,
        alpha_us=8.2,
        beta_h2d_gbps=12.83,
        beta_d2h_gbps=13.03,
        l_plus_or_us=5.528,
        o_s_graph_us=0.681,
        g_graph_us=0.577,
        t_sync_us=0.257,
        d2h_flag_us=6.443,
        gpu_cc_major=6,
        gpu_sm_count=4,
        gpu_fp32_tflops=1.555,
        gpu_quant_tops=6.22,
        gpu_l2_bytes=524288,
        cpu_phys_cores=6,
    )


def _t4_silicon() -> SiliconModel:
    return SiliconModel(
        profile_id="sm_75",
        bw_cpu_gbps=33.7,
        bw_cpu_copy_gbps=45.53,
        bw_gpu_gbps=279.919,
        alpha_us=7.5,
        beta_h2d_gbps=12.12,
        l_plus_or_us=4.195,
        gpu_cc_major=7,
        gpu_sm_count=40,
        gpu_fp32_tflops=8.14,
        gpu_quant_tops=65.13,
        gpu_l2_bytes=4194304,
        cpu_phys_cores=2,
    )


def _l4_silicon() -> SiliconModel:
    return SiliconModel(
        profile_id="sm_89",
        bw_cpu_gbps=65.508,
        bw_cpu_copy_gbps=48.668,
        bw_cpu_knee_gbps=38.397,
        bw_gpu_gbps=258.270,
        alpha_us=7.5,
        beta_h2d_gbps=12.126,
        l_plus_or_us=4.676,
        gpu_cc_major=8,
        gpu_sm_count=58,
        gpu_fp32_tflops=30.29,
        gpu_quant_tops=242.3,
        gpu_l2_bytes=50331648,
        cpu_phys_cores=6,
    )


class TestDagSolverV32(unittest.TestCase):
    def test_v32_instruction_roofline_eta_wiring_and_v31_backward_compat(self) -> None:
        p52 = _p52_silicon()
        t4 = _t4_silicon()
        l4 = _l4_silicon()

        # Backward compatibility: default quant_type=None stays exact v3.1
        self.assertAlmostEqual(gpu_mem_attainment(p52, 1, 200), 0.68, places=4)
        self.assertAlmostEqual(gpu_mem_attainment(p52, 4, 200), 0.44, places=4)

        # Opt-in v3.2 Ding & Williams Instruction Roofline differentiates quants on sm_61
        eta_fp32 = gpu_mem_attainment(p52, 1, 200, quant_type="FP32")
        eta_q8 = gpu_mem_attainment(p52, 1, 200, quant_type="Q8_0")
        eta_q40 = gpu_mem_attainment(p52, 1, 200, quant_type="Q4_0")
        eta_q4k = gpu_mem_attainment(p52, 1, 200, quant_type="UD-Q4_K_XL")
        eta_q6k = gpu_mem_attainment(p52, 1, 200, quant_type="Q6_K")

        self.assertGreater(eta_fp32, eta_q8)
        self.assertGreater(eta_q8, eta_q40)
        self.assertGreater(eta_q40, eta_q4k)
        self.assertAlmostEqual(eta_fp32, 0.935, delta=0.01)
        self.assertAlmostEqual(eta_q4k, 0.672, delta=0.01)
        self.assertAlmostEqual(eta_q6k, 0.694, delta=0.01)

        # sm_61 Q4_K B=4 MMQ dip derived analytically (~0.428); Q8_0 B=4 capped by occ=2 (16 warps/SM)
        eta_q4k_b4 = gpu_mem_attainment(p52, 4, 200, quant_type="Q4_K_M")
        eta_q8_b4 = gpu_mem_attainment(p52, 4, 200, quant_type="Q8_0")
        self.assertLess(eta_q4k_b4, 0.46)
        self.assertGreater(eta_q4k_b4, 0.38)
        self.assertGreater(eta_q8_b4, eta_q4k_b4)
        self.assertLess(eta_q8_b4, 0.60)  # Matches real ptxas -v 104r -> 16 warps/SM occ=2 cap

        # use_instruction_roofline=True without quant_type defaults cleanly to Q4_K
        det_def = gpu_mem_attainment_details(p52, 1, 200, use_instruction_roofline=True)
        self.assertEqual(det_def["source"], "v32_instruction_roofline")
        self.assertEqual(det_def["quant_norm"], "Q4_K")
        self.assertAlmostEqual(det_def["eta"], eta_q4k, places=4)

        # Tensor-Core GPUs (T4 sm_75, L4 sm_89) scale monotonically from B=1 instruction floor
        t4_b1 = gpu_mem_attainment(t4, 1, 200, quant_type="Q4_K_M")
        t4_b16 = gpu_mem_attainment(t4, 16, 200, quant_type="Q4_K_M")
        l4_b1 = gpu_mem_attainment(l4, 1, 200, quant_type="Q4_K_M")
        l4_b64 = gpu_mem_attainment(l4, 64, 200, quant_type="Q4_K_M")
        self.assertGreaterEqual(t4_b1, 0.75)
        self.assertGreater(t4_b16, t4_b1)
        self.assertGreaterEqual(l4_b1, 0.80)
        self.assertGreater(l4_b64, 1.05)  # 48 MiB L2 working-set reuse

        # Detailed metadata & predict_hybrid_step wiring
        det = gpu_mem_attainment_details(p52, 1, 200, quant_type="UD-Q4_K_S")
        self.assertEqual(det["source"], "v32_instruction_roofline")
        self.assertEqual(det["quant_norm"], "Q4_K")
        self.assertEqual(det["primary_limiter"], "DEQUANT_INSTRUCTION_BOUND")

        step_v31 = predict_hybrid_step(p52, gpu_bytes=1.6e9, cpu_bytes=0.0, n_gpu_launches=300, batch_size=1)
        step_v32 = predict_hybrid_step(
            p52, gpu_bytes=1.6e9, cpu_bytes=0.0, n_gpu_launches=300, batch_size=1, quant_type="Q4_K_M"
        )
        self.assertEqual(step_v31["eta_source"], "v31_arch_prior")
        self.assertEqual(step_v32["eta_source"], "v32_instruction_roofline")
        self.assertEqual(step_v32["quant_type"], "Q4_K")
        # Q4_K v3.2 eta=0.672 < v3.1 0.680 -> slightly higher T_hat (reduces underprediction bias)
        self.assertGreater(step_v32["t_gpu_mem_us"], step_v31["t_gpu_mem_us"])
        json.dumps(step_v32, allow_nan=False)

    def test_xshare_skewed_occupancy_and_multiplicative_gamma_identity(self) -> None:
        # 1. Exact uniform distribution: gamma_skew == 0 -> e_skew == e_unif
        unif_probs = [1.0 / 128.0] * 128
        u = xshare_skewed_occupancy(batch_size=8, expert_count=128, experts_active=8, expert_probs=unif_probs, gamma_temporal=0.30)
        expected_unif = 128.0 * (1.0 - (1.0 - 8.0 / 128.0) ** 8)
        self.assertAlmostEqual(u["e_unif"], expected_unif, places=4)
        self.assertAlmostEqual(u["e_skew"], expected_unif, places=4)
        self.assertAlmostEqual(u["gamma_skew"], 0.0, places=5)
        self.assertAlmostEqual(u["gamma_total"], 0.30, places=5)

        # 2. Heavy-tailed Zipf distribution: e_skew < e_unif and exact multiplicative identity holds
        zipf_w = [1.0 / ((i + 1) ** 1.15) for i in range(128)]
        z = xshare_skewed_occupancy(batch_size=8, expert_count=128, experts_active=8, expert_probs=zipf_w, gamma_temporal=0.28)
        self.assertTrue(z["used_empirical_probs"])
        self.assertLess(z["e_skew"], z["e_unif"])
        self.assertGreater(z["gamma_skew"], 0.10)
        # Exact multiplicative identity: (1 - gamma_total) == (1 - gamma_skew) * (1 - gamma_temporal)
        lhs = 1.0 - z["gamma_total"]
        rhs = (1.0 - z["gamma_skew"]) * (1.0 - z["gamma_temporal"])
        self.assertAlmostEqual(lhs, rhs, places=6)
        self.assertLess(z["e_eff"], z["e_skew"])

        # 3. Analytical (gamma_skew, gamma_temporal) without empirical probs
        ana = xshare_skewed_occupancy(batch_size=8, expert_count=128, experts_active=8, gamma_skew=0.258, gamma_temporal=0.257)
        self.assertFalse(ana["used_empirical_probs"])
        expected_gtot = 1.0 - (1.0 - 0.258) * (1.0 - 0.257)
        self.assertAlmostEqual(ana["gamma_total"], expected_gtot, places=5)
        self.assertAlmostEqual(ana["gamma_total"], 0.449, delta=0.002)  # Matches measured gemma4-26b B=8!

        # 4. cc_logged_bytes_dedup / occupancy_logged_bytes_dedup wiring & v3.1 compat
        d_v31, c_v31 = cc_logged_bytes_dedup(8, 128, 8, gamma=0.31)
        d_v32, c_v32 = occupancy_logged_bytes_dedup(8, 128, 8, expert_probs=zipf_w, gamma_temporal=0.28)
        self.assertEqual(c_v31, c_v32)
        self.assertLess(d_v32, d_v31)  # Heavy skew + temporal correlation reduces distinct DRAM expert reads
        json.dumps(z, allow_nan=False)

    def test_v32_frozen_holdout_evaluation_contract(self) -> None:
        # Synthetic cross-GPU holdout lock check: calibrate on P52+L4, evaluate once on frozen T4 holdout
        p52, t4, l4 = _p52_silicon(), _t4_silicon(), _l4_silicon()
        cal_recs = [
            HoldoutRecord("p52-q4k-b1", "sm_61", "qwen36", "Q4_K", 1, 29.0, 28.8, 1.5, "calibration"),
            HoldoutRecord("l4-q4k-b1", "sm_89", "qwen36", "Q4_K", 1, 8.8, 8.9, 0.5, "calibration"),
        ]
        # Generate T4 holdout predictions with v3.2 quant_type="Q4_K"
        t4_b1_pred = predict_hybrid_step(t4, gpu_bytes=1.6e9, cpu_bytes=0.0, n_gpu_launches=300, batch_size=1, quant_type="Q4_K")
        t4_b4_pred = predict_hybrid_step(t4, gpu_bytes=1.6e9, cpu_bytes=0.0, n_gpu_launches=300, batch_size=4, quant_type="Q4_K")
        hold_recs = [
            HoldoutRecord("t4-q4k-b1", "sm_75", "qwen36", "Q4_K", 1, 7.90, t4_b1_pred["serial_us"] / 1000.0, 0.5, "holdout"),
            HoldoutRecord("t4-q4k-b4", "sm_75", "qwen36", "Q4_K", 4, 7.60, t4_b4_pred["serial_us"] / 1000.0, 0.5, "holdout"),
        ]
        digest = compute_split_digest(hold_recs, split_name="holdout")
        assert_disjoint_splits(cal_recs, hold_recs)
        rep = evaluate_frozen_holdout(
            hold_recs,
            split_name="holdout",
            expected_split_digest=digest,
            calibration_records=cal_recs,
            model_iteration_count=1,
        )
        self.assertTrue(rep["digest_verified"])
        self.assertTrue(rep["disjoint_verified"])
        self.assertFalse(rep["underpredict_bias_flag"])
        self.assertLess(rep["mape_pct"], 10.0)
        self.assertTrue(math.isfinite(rep["z_wh"]))

    def test_sm80_and_sm120_roofline_arch_resolution_and_a100_profile_roundtrip(self) -> None:
        # Non-regression on P52 sm_61, T4 sm_75, L4 sm_89, and CPU-only
        self.assertEqual(_resolve_roofline_arch(_p52_silicon()), "sm_61")
        self.assertEqual(_resolve_roofline_arch(_t4_silicon()), "sm_75")
        self.assertEqual(_resolve_roofline_arch(_l4_silicon()), "sm_89")
        self.assertIsNone(_resolve_roofline_arch(SiliconModel(profile_id="cpu_only", gpu_cc_major=0)))

        # sm_80 (A100) resolution via underscore tag, compact tag, and cc=8 high-SM/HBM fallback
        a100_tag = SiliconModel(
            profile_id="sm_80", bw_gpu_gbps=1717.10, gpu_cc_major=8, gpu_sm_count=108, gpu_l2_bytes=41943040
        )
        a100_compact = SiliconModel(
            profile_id="colab_a100_sm80", bw_gpu_gbps=1717.10, gpu_cc_major=8, gpu_sm_count=108, gpu_l2_bytes=41943040
        )
        a100_fallback = SiliconModel(
            profile_id="datacenter_hbm", bw_gpu_gbps=1702.23, gpu_cc_major=8, gpu_sm_count=108, gpu_l2_bytes=41943040
        )
        for m in (a100_tag, a100_compact, a100_fallback):
            self.assertEqual(_resolve_roofline_arch(m), "sm_80")

        # sm_120 (Blackwell) resolution via tag, compact tag, cc_major>=12, and from_silicon_json (omitted cc_major)
        bw_tag = SiliconModel(
            profile_id="sm_120", bw_gpu_gbps=1792.0, gpu_cc_major=12, gpu_sm_count=188, gpu_l2_bytes=100663296
        )
        bw_compact = SiliconModel(
            profile_id="colab_g4_sm120", bw_gpu_gbps=1792.0, gpu_cc_major=12, gpu_sm_count=188, gpu_l2_bytes=100663296
        )
        bw_fallback = SiliconModel(
            profile_id="blackwell_g4", bw_gpu_gbps=1792.0, gpu_cc_major=12, gpu_sm_count=188, gpu_l2_bytes=100663296
        )
        bw_from_json = SiliconModel.from_silicon_json({
            "gpu_available": True,
            "gpu_device": {
                "arch": "sm_120",
                "sm_count": 188,
                "clock_khz": 2400000,
                "l2_cache_bytes": 100663296,
            },
            "derived": {"gpu_mem": {"peak_read_gbps": 1792.0}, "cpu": {"peak_read_gbps": 60.0}},
        })
        self.assertEqual(bw_from_json.gpu_cc_major, 12)
        for m in (bw_tag, bw_compact, bw_fallback, bw_from_json):
            self.assertEqual(_resolve_roofline_arch(m), "sm_120")

        # Exact Instruction Roofline wiring (zero fallback to sm_89!)
        det_a100 = gpu_mem_attainment_details(a100_tag, 1, 200, quant_type="Q4_K_M")
        exp_a100 = predict_instruction_roofline("sm_80", "Q4_K", batch_size=1)
        self.assertEqual(det_a100["arch"], "sm_80")
        self.assertEqual(det_a100["source"], "v32_instruction_roofline")
        self.assertAlmostEqual(det_a100["eta"], exp_a100.eta_pred, places=4)
        self.assertLess(det_a100["eta"], 0.55)  # Distinct from sm_89's ~0.845!

        det_bw = gpu_mem_attainment_details(bw_from_json, 1, 200, quant_type="Q4_K_M")
        exp_bw = predict_instruction_roofline("sm_120", "Q4_K", batch_size=1)
        self.assertEqual(det_bw["arch"], "sm_120")
        self.assertEqual(det_bw["source"], "v32_instruction_roofline")
        self.assertAlmostEqual(det_bw["eta"], exp_bw.eta_pred, places=4)

        # Roundtrip live sanitized profiles/colab_a100_sm80.json when bundled in the repo
        prof_path = Path(__file__).resolve().parents[1] / "profiles" / "colab_a100_sm80.json"
        if prof_path.is_file():
            a100_prof = SiliconModel.from_silicon_json(prof_path)
            self.assertEqual(a100_prof.profile_id, "sm_80")
            self.assertEqual(a100_prof.gpu_cc_major, 8)
            self.assertEqual(a100_prof.gpu_sm_count, 108)
            self.assertEqual(a100_prof.gpu_l2_bytes, 41943040)
            self.assertAlmostEqual(a100_prof.bw_gpu_gbps, 1717.1005, places=3)
            self.assertEqual(_resolve_roofline_arch(a100_prof), "sm_80")
            det_prof = gpu_mem_attainment_details(a100_prof, 1, 200, quant_type="Q4_K_M")
            self.assertEqual(det_prof["arch"], "sm_80")
            self.assertAlmostEqual(det_prof["eta"], exp_a100.eta_pred, places=4)
            step_a100 = predict_hybrid_step(
                a100_prof, gpu_bytes=4.9e9, cpu_bytes=0.0, n_gpu_launches=300, batch_size=1, quant_type="Q4_K_M"
            )
            self.assertEqual(step_a100["eta_source"], "v32_instruction_roofline")
            self.assertAlmostEqual(step_a100["eta_gpu_mem"], exp_a100.eta_pred, places=4)
            json.dumps(step_a100, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
