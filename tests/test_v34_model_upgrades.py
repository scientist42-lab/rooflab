"""Dedicated unit tests for System Model v3.4 Upgrades (Slices M3, M4, M5, M2)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from orion_opt_lab.cuda_microbench import (
    generate_eta_q_anchor_probe_cu,
    generate_small_op_floor_probe_cu,
    parse_eta_q_anchor_probe,
    parse_small_op_floor_probe,
)
from orion_opt_lab.dag_solver import (
    SiliconModel,
    compute_moe_admission_margin,
    cuda_graph_vram_cliff_penalty,
    gpu_mem_attainment_details,
    loggp_control_us,
    predict_hybrid_step,
)
from orion_opt_lab.hw_probe import fit_silicon_parameters, validate_silicon_profile
from orion_opt_lab.hw_probe_v2 import (
    OMP_BARRIER_PROBE_CPP,
    fit_eta_q_anchors,
    fit_omp_barrier_us,
    fit_small_op_floor_us,
    measure_cpu_omp_barrier_us,
    parse_omp_barrier_probe,
)
from orion_opt_lab.instruction_roofline import MatrixShapeSpec
from orion_opt_lab.optimize import solve_coupled_optimum
from orion_opt_lab.vn_framework import VN_PROFILES

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestSliceM3CudaGraphVramCliff(unittest.TestCase):
    """Verify opt-in 144 MiB CUDA-Graph skip_low_vram cliff in dag_solver.py and optimize.py."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.p52_path = REPO_ROOT / "profiles" / "orion_p52_v2.json"
        cls.p52_raw = json.loads(cls.p52_path.read_text(encoding="utf-8"))
        cls.p52 = SiliconModel.from_silicon_json(cls.p52_raw)

    def test_m3_opt_in_backward_compatibility_bit_identical_when_none(self) -> None:
        base = predict_hybrid_step(
            self.p52,
            gpu_bytes=1.2e9,
            cpu_bytes=0.6e9,
            n_gpu_launches=360,
            n_cpu_splits=30,
            use_cuda_graph=True,
            overlap_gpu_cpu=True,
        )
        with_none = predict_hybrid_step(
            self.p52,
            gpu_bytes=1.2e9,
            cpu_bytes=0.6e9,
            n_gpu_launches=360,
            n_cpu_splits=30,
            use_cuda_graph=True,
            overlap_gpu_cpu=True,
            free_vram_mib=None,
            graph_vram_floor_mib=144.0,
            verify_batch_scratch_mib=32.0,
        )
        self.assertEqual(base, with_none)
        self.assertFalse(base["graph_cliff_active"])
        self.assertEqual(base["skip_low_vram_penalty_us"], 0.0)
        self.assertEqual(base["recommended_mc_trim_mib"], 0.0)
        self.assertAlmostEqual(
            base["t_ctrl_us"],
            loggp_control_us(360, self.p52, use_cuda_graph=True),
            places=2,
        )

    def test_m3_smooth_transition_and_live_w5_a3_vs_w5_a3b_validation(self) -> None:
        # Live W5-A3 (gemma4-26b-mtp mc=1008 -> peak 3,896 MiB on 4,031 MiB P1000 => free=135 MiB, B=4 scratch=32 MiB)
        # vs W5-A3b (mc=944 -> peak 3,808 MiB => free=223 MiB, B=4 scratch=32 MiB => eff_free=191 >= 144 MiB, 0 skips)
        w5_a3 = predict_hybrid_step(
            self.p52,
            gpu_bytes=1.2e9,
            cpu_bytes=0.6e9,
            n_gpu_launches=360,
            n_cpu_splits=30,
            batch_size=4,
            use_cuda_graph=True,
            free_vram_mib=4031.0 - 3896.0,
            graph_vram_floor_mib=144.0,
            verify_batch_scratch_mib=32.0,
        )
        w5_a3b = predict_hybrid_step(
            self.p52,
            gpu_bytes=1.2e9,
            cpu_bytes=0.6e9,
            n_gpu_launches=360,
            n_cpu_splits=30,
            batch_size=4,
            use_cuda_graph=True,
            free_vram_mib=4031.0 - 3808.0,
            graph_vram_floor_mib=144.0,
            verify_batch_scratch_mib=32.0,
        )
        self.assertTrue(w5_a3["graph_cliff_active"])
        self.assertEqual(w5_a3["graph_skip_fraction"], 1.0)
        self.assertGreater(w5_a3["skip_low_vram_penalty_us"], 1500.0)
        # Recommended trim frees >= deficit (41 MiB -> 48 MiB slab-aligned)
        self.assertGreaterEqual(w5_a3["recommended_mc_trim_mib"], 48.0)
        self.assertGreaterEqual(
            (4031.0 - 3896.0) + w5_a3["recommended_mc_trim_mib"] - 32.0,
            144.0,
        )

        self.assertFalse(w5_a3b["graph_cliff_active"])
        self.assertEqual(w5_a3b["graph_skip_fraction"], 0.0)
        self.assertEqual(w5_a3b["skip_low_vram_penalty_us"], 0.0)
        self.assertEqual(w5_a3b["recommended_mc_trim_mib"], 0.0)
        self.assertLess(w5_a3b["overlapped_us"], w5_a3["overlapped_us"] - 1500.0)

        # Strict monotone smoothstep transition across the 144 MiB cliff
        penalties = [
            cuda_graph_vram_cliff_penalty(
                360, self.p52, use_cuda_graph=True, free_vram_mib=fv, graph_vram_floor_mib=144.0
            )["skip_low_vram_penalty_us"]
            for fv in (160.0, 144.0, 136.0, 128.0, 120.0, 112.0, 96.0)
        ]
        self.assertEqual(penalties[0], 0.0)
        self.assertEqual(penalties[1], 0.0)
        self.assertGreater(penalties[2], 0.0)
        self.assertLess(penalties[2], penalties[3])
        self.assertLess(penalties[3], penalties[4])
        self.assertLess(penalties[4], penalties[5])
        self.assertEqual(penalties[5], penalties[6])

        # UMA & use_cuda_graph=False never trigger discrete graph cliff
        uma = SiliconModel(profile_id="uma_strix", is_uma=True, bw_gpu_gbps=215.0, bw_cpu_gbps=215.0)
        c_uma = cuda_graph_vram_cliff_penalty(360, uma, use_cuda_graph=True, free_vram_mib=50.0)
        self.assertFalse(c_uma["graph_cliff_active"])
        self.assertEqual(c_uma["skip_low_vram_penalty_us"], 0.0)

        c_nograph = cuda_graph_vram_cliff_penalty(360, self.p52, use_cuda_graph=False, free_vram_mib=50.0)
        self.assertFalse(c_nograph["graph_cliff_active"])
        self.assertEqual(c_nograph["skip_low_vram_penalty_us"], 0.0)

    def test_m3_optimize_auto_trims_moe_cache_to_avoid_144_mib_cliff(self) -> None:
        # Tight P52 3,900 MiB budget + 64 MiB desktop VRAM: optimizer must pick cliff-safe moe-cache-mib
        plan_safe = solve_coupled_optimum(
            silicon_path=self.p52_raw,
            workload_preset="gemma4-26b-a4b",
            vram_budget_mib=3900.0,
            alpha_scalar=0.75,
            desktop_vram_mib=64.0,
            graph_vram_floor_mib=144.0,
            avoid_graph_cliff=True,
        )
        plan_naive = solve_coupled_optimum(
            silicon_path=self.p52_raw,
            workload_preset="gemma4-26b-a4b",
            vram_budget_mib=3900.0,
            alpha_scalar=0.75,
            desktop_vram_mib=64.0,
            graph_vram_floor_mib=144.0,
            avoid_graph_cliff=False,
        )
        s1_safe = plan_safe["stage1_static_config"]
        s1_naive = plan_naive["stage1_static_config"]
        cp_safe = s1_safe["constraint_proof"]
        self.assertFalse(cp_safe["graph_cliff_active"])
        self.assertEqual(cp_safe["skip_low_vram_penalty_us"], 0.0)
        self.assertEqual(cp_safe["recommended_mc_trim_mib"], 0.0)
        self.assertGreaterEqual(
            cp_safe["free_vram_mib"] - cp_safe["verify_batch_scratch_mib"],
            144.0,
        )
        # Cliff-aware optimizer selects strictly smaller MoE cache than naive 0.95*max_cache
        self.assertLess(s1_safe["moe_cache_mib"], s1_naive["moe_cache_mib"])


class TestSliceM4MultiSmTailWave(unittest.TestCase):
    """Verify opt-in post-C3 monotonic multi-SM tail-wave scaling in dag_solver.py."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.p52 = SiliconModel.from_silicon_json(REPO_ROOT / "profiles" / "orion_p52_v2.json")
        cls.t4 = SiliconModel.from_silicon_json(REPO_ROOT / "profiles" / "colab_t4_v2.json")
        cls.l4 = SiliconModel.from_silicon_json(REPO_ROOT / "profiles" / "colab_l4_v2.json")
        cls.a100 = SiliconModel.from_silicon_json(REPO_ROOT / "profiles" / "colab_a100_sm80.json")
        cls.blackwell = SiliconModel(
            profile_id="sm_120",
            bw_cpu_gbps=120.0,
            bw_gpu_gbps=1792.0,
            gpu_cc_major=12,
            gpu_sm_count=188,
            gpu_l2_bytes=96 * 1024 * 1024,
        )
        # Representative Gemma-4-E2B dense projections (small-M ffn_down/attn_o + wider ffn_gate/up)
        cls.e2b_dims = [
            MatrixShapeSpec("ffn_down", 1536, 12288, "Q4_0", 1536 * 12288 // 32 * 18 * 35),
            MatrixShapeSpec("ffn_gate_up", 12288, 1536, "Q4_0", 12288 * 1536 // 32 * 18 * 70),
            MatrixShapeSpec("attn_o", 1536, 2048, "Q4_0", 1536 * 2048 // 32 * 18 * 35),
        ]

    def test_m4_opt_in_backward_compatibility(self) -> None:
        base = predict_hybrid_step(
            self.l4,
            gpu_bytes=1.28e9,
            cpu_bytes=0.0,
            n_gpu_launches=350,
            batch_size=1,
            quant_type="Q4_0",
            use_instruction_roofline=True,
        )
        with_dims_off = predict_hybrid_step(
            self.l4,
            gpu_bytes=1.28e9,
            cpu_bytes=0.0,
            n_gpu_launches=350,
            batch_size=1,
            quant_type="Q4_0",
            use_instruction_roofline=True,
            layer_dims=self.e2b_dims,
            apply_tail_wave=False,
        )
        self.assertEqual(base, with_dims_off)
        self.assertFalse(base["tail_wave_applied"])
        self.assertEqual(base["wave_eff_lt"], 1.0)
        self.assertEqual(base["split_k_gain_pct"], 0.0)

    def test_m4_leaves_p1000_untouched_while_scaling_multi_sm_gpus(self) -> None:
        # Low-SM P1000 (4 SMs): wave_eff_lt stays ~1.00 (>= 0.99), split_k_gain = 0%
        d_p52 = gpu_mem_attainment_details(
            self.p52, 1, 350, quant_type="Q4_0", use_instruction_roofline=True,
            layer_dims=self.e2b_dims, apply_tail_wave=True,
        )
        self.assertTrue(d_p52["tail_wave_applied"])
        self.assertGreaterEqual(d_p52["wave_eff_lt"], 0.99)
        self.assertEqual(d_p52["split_k_gain_pct"], 0.0)

        # High-SM L4 (58 SMs) B=1 with exact QI4_0=4: closes L4 gap (wave_eff_lt ~ 0.971)
        d_l4_b1 = gpu_mem_attainment_details(
            self.l4, 1, 350, quant_type="Q4_0", use_instruction_roofline=True,
            layer_dims=self.e2b_dims, apply_tail_wave=True,
        )
        self.assertLess(d_l4_b1["wave_eff_lt"], 0.985)
        self.assertGreater(d_l4_b1["wave_eff_lt"], 0.95)
        self.assertLess(d_l4_b1["eta"], d_l4_b1["eta_pre_tail_wave"])

        # T4/L4/A100/Blackwell at B=8: significant multi-SM tail-wave drop + split-K headroom
        for sku, min_sk_gain in (
            (self.t4, 5.0),
            (self.a100, 20.0),
            (self.blackwell, 30.0),
        ):
            s_off = predict_hybrid_step(
                sku, gpu_bytes=1.28e9, cpu_bytes=0.0, n_gpu_launches=350, batch_size=8,
                quant_type="Q4_0", use_instruction_roofline=True, apply_tail_wave=False,
            )
            s_on = predict_hybrid_step(
                sku, gpu_bytes=1.28e9, cpu_bytes=0.0, n_gpu_launches=350, batch_size=8,
                quant_type="Q4_0", use_instruction_roofline=True,
                layer_dims=self.e2b_dims, apply_tail_wave=True,
            )
            self.assertTrue(s_on["tail_wave_applied"])
            self.assertLess(s_on["wave_eff_lt"], 0.90)
            self.assertGreater(s_on["split_k_gain_pct"], min_sk_gain)
            self.assertGreater(s_on["t_gpu_mem_us"], s_off["t_gpu_mem_us"])

        # Flexible tuple/dict layer_dims coercion and B>8 MMQ bypass
        d_tup = gpu_mem_attainment_details(
            self.a100, 4, 350, quant_type="Q4_0", use_instruction_roofline=True,
            layer_dims=[(1536, 12288), {"rows_m": 12288, "cols_k": 1536, "quant": "Q4_0"}],
            apply_tail_wave=True,
        )
        self.assertTrue(d_tup["tail_wave_applied"])
        self.assertLess(d_tup["wave_eff_lt"], 0.95)

        d_b16 = gpu_mem_attainment_details(
            self.a100, 16, 350, quant_type="Q4_0", use_instruction_roofline=True,
            layer_dims=self.e2b_dims, apply_tail_wave=True,
        )
        self.assertFalse(d_b16["tail_wave_applied"])
        self.assertEqual(d_b16["wave_eff_lt"], 1.0)


class TestSliceM5AdaptiveAdmissionMargin(unittest.TestCase):
    """Verify physics-derived Law-4 R_min break-even & adaptive ORION_W4_ADMIT_MARGIN."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.p52_raw = json.loads((REPO_ROOT / "profiles" / "orion_p52_v2.json").read_text(encoding="utf-8"))
        cls.p52 = SiliconModel.from_silicon_json(cls.p52_raw)
        cls.a100_colab = SiliconModel.from_silicon_json(
            json.loads((REPO_ROOT / "profiles" / "colab_a100_sm80.json").read_text(encoding="utf-8"))
        )
        cls.p52_vn = SiliconModel.from_vn_profile(VN_PROFILES["orion-p52-p1000"])
        cls.rtx3090 = SiliconModel.from_vn_profile(VN_PROFILES["rtx-3090-discrete"])
        cls.strix_halo = SiliconModel.from_vn_profile(VN_PROFILES["amd-strix-halo-apu"])
        cls.a100_pcie4 = SiliconModel(
            profile_id="a100-pcie4-host",
            bw_cpu_gbps=55.0,
            bw_gpu_gbps=1555.0,
            alpha_us=7.5,
            beta_h2d_gbps=26.0,
            beta_d2h_gbps=26.0,
            k_cpu_dma=0.90,
            k_dma_cpu=0.94,
            gpu_cc_major=8,
            gpu_sm_count=108,
            is_uma=False,
        )
        cls.expert_bytes = 3.19 * 1024.0 * 1024.0

    def test_m5_predicts_hardware_regimes_without_hardcoding(self) -> None:
        # 1) Default async DMA hiding (~95%, Gate R7b calibrated): P52/RTX 3090/A100 all predict ~1.0
        m_p52_async = compute_moe_admission_margin(self.p52, self.expert_bytes)
        self.assertAlmostEqual(m_p52_async["r_min_sync"], 3.71, delta=0.15)
        self.assertAlmostEqual(m_p52_async["async_hide_frac"], 0.95, places=2)
        self.assertGreaterEqual(m_p52_async["admit_margin"], 0.90)
        self.assertLessEqual(m_p52_async["admit_margin"], 1.15)
        self.assertAlmostEqual(m_p52_async["ghost_margin"], 0.50, delta=0.08)
        self.assertEqual(m_p52_async["regime"], "PCIE_ASYNC_BALANCED")

        for sku in (self.rtx3090, self.a100_colab, self.a100_pcie4):
            m_fast = compute_moe_admission_margin(sku, self.expert_bytes)
            self.assertGreaterEqual(m_fast["admit_margin"], 0.80)
            self.assertLessEqual(m_fast["admit_margin"], 1.15)
            self.assertEqual(m_fast["regime"], "PCIE_ASYNC_BALANCED")

        # 2) Sync / low-overlap DMA fallback (async_hide_frac <= 0.50): predicts strict 1.6..2.0 gate
        m_p52_h50 = compute_moe_admission_margin(self.p52, self.expert_bytes, async_hide_frac=0.50)
        self.assertGreaterEqual(m_p52_h50["admit_margin"], 1.60)
        self.assertLessEqual(m_p52_h50["admit_margin"], 2.00)
        self.assertEqual(m_p52_h50["regime"], "PCIE_STRICT_GATE")

        m_p52_sync = compute_moe_admission_margin(self.p52, self.expert_bytes, async_hide_frac=0.0)
        self.assertGreaterEqual(m_p52_sync["admit_margin"], 1.80)
        self.assertLessEqual(m_p52_sync["admit_margin"], 2.00)
        self.assertEqual(m_p52_sync["regime"], "PCIE_STRICT_GATE")

        m_p52_vn_sync = compute_moe_admission_margin(self.p52_vn, self.expert_bytes, async_hide_frac=0.50)
        self.assertGreaterEqual(m_p52_vn_sync["admit_margin"], 1.60)
        self.assertEqual(m_p52_vn_sync["regime"], "PCIE_STRICT_GATE")

        # 3) UMA (Strix Halo): zero PCIe upload cost -> R_min = 0, admit_margin = 0.50
        m_uma = compute_moe_admission_margin(self.strix_halo, self.expert_bytes)
        self.assertEqual(m_uma["t_upload_pcie_us"], 0.0)
        self.assertEqual(m_uma["r_min_sync"], 0.0)
        self.assertEqual(m_uma["r_min_eff"], 0.0)
        self.assertAlmostEqual(m_uma["admit_margin"], 0.50, places=3)
        self.assertAlmostEqual(m_uma["ghost_margin"], 0.25, places=3)
        self.assertEqual(m_uma["regime"], "UMA_ZERO_COPY")

    def test_m5_monotonicity_and_edge_cases(self) -> None:
        # Faster PCIe H2D strictly lowers R_min_sync and admit_margin
        pcie3 = SiliconModel(bw_cpu_gbps=40.0, bw_gpu_gbps=400.0, alpha_us=8.0, beta_h2d_gbps=12.0, k_cpu_dma=0.85)
        pcie4 = SiliconModel(bw_cpu_gbps=40.0, bw_gpu_gbps=400.0, alpha_us=8.0, beta_h2d_gbps=25.0, k_cpu_dma=0.85)
        pcie5 = SiliconModel(bw_cpu_gbps=40.0, bw_gpu_gbps=400.0, alpha_us=8.0, beta_h2d_gbps=50.0, k_cpu_dma=0.85)
        r3 = compute_moe_admission_margin(pcie3, self.expert_bytes)
        r4 = compute_moe_admission_margin(pcie4, self.expert_bytes)
        r5 = compute_moe_admission_margin(pcie5, self.expert_bytes)
        self.assertGreater(r3["r_min_sync"], r4["r_min_sync"])
        self.assertGreater(r4["r_min_sync"], r5["r_min_sync"])
        self.assertGreater(r3["admit_margin"], r4["admit_margin"])
        self.assertGreater(r4["admit_margin"], r5["admit_margin"])

        # Higher async_hide_frac lowers R_min_eff and admit_margin
        r_sync = compute_moe_admission_margin(self.p52, self.expert_bytes, async_hide_frac=0.0)
        r_mid = compute_moe_admission_margin(self.p52, self.expert_bytes, async_hide_frac=0.50)
        r_async = compute_moe_admission_margin(self.p52, self.expert_bytes, async_hide_frac=0.95)
        self.assertGreater(r_sync["r_min_eff"], r_mid["r_min_eff"])
        self.assertGreater(r_mid["r_min_eff"], r_async["r_min_eff"])
        self.assertGreater(r_mid["admit_margin"], r_async["admit_margin"])

        # Discrete SKU with bw_gpu <= bw_cpu returns finite JSON-safe NO_GPU_SPEEDUP
        no_speedup = SiliconModel(bw_cpu_gbps=100.0, bw_gpu_gbps=80.0, beta_h2d_gbps=12.0, is_uma=False)
        r_ns = compute_moe_admission_margin(no_speedup, self.expert_bytes)
        self.assertEqual(r_ns["regime"], "NO_GPU_SPEEDUP")
        self.assertEqual(r_ns["admit_margin"], 2.0)

    def test_m5_optimize_emits_physics_adaptive_w4_margin(self) -> None:
        # P52 real profile (Gate R7b async DMA ~95%): optimizer selects ~1.0..1.15 (NOT over-strict 1.25/1.5)
        plan_p52 = solve_coupled_optimum(
            silicon_path=self.p52_raw,
            workload_preset="gemma4-26b-a4b",
        )
        s1 = plan_p52["stage1_static_config"]
        self.assertIn("w4_physics_recommendation", s1)
        admit_p52 = float(s1["w4_margins"]["admit_margin"])
        self.assertGreaterEqual(admit_p52, 0.90)
        self.assertLessEqual(admit_p52, 1.15)
        self.assertEqual(s1["env_vars"]["ORION_W4_ADMIT_MARGIN"], f"{admit_p52:.2f}")

        # UMA profile (synthetic integrated flag + shared memory) -> physics recommendation 0.50
        uma_raw = json.loads(json.dumps(self.p52_raw))
        uma_raw["gpu_device"]["integrated"] = True
        plan_uma = solve_coupled_optimum(
            silicon_path=uma_raw,
            workload_preset="gemma4-26b-a4b",
        )
        s1_uma = plan_uma["stage1_static_config"]
        self.assertEqual(s1_uma["w4_physics_recommendation"]["regime"], "UMA_ZERO_COPY")
        self.assertAlmostEqual(float(s1_uma["w4_margins"]["admit_margin"]), 0.50, places=2)


class TestSliceM2Layer0MicroProbes(unittest.TestCase):
    """Verify Slice M2 Layer-0 micro-probes (omp_barrier, small_op_floor, eta_q_anchors) + SiliconModel."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.p52_raw = json.loads((REPO_ROOT / "profiles" / "orion_p52_v2.json").read_text(encoding="utf-8"))
        cls.a100_raw = json.loads((REPO_ROOT / "profiles" / "colab_a100_sm80.json").read_text(encoding="utf-8"))
        cls.l4_raw = json.loads((REPO_ROOT / "profiles" / "colab_l4_v2.json").read_text(encoding="utf-8"))

    @classmethod
    def _strip_m2_fields(cls, raw: dict) -> dict:
        stripped = json.loads(json.dumps(raw))
        for k in ("probe1b_omp_barrier", "probe4b_small_op_floor", "probe5b_eta_q_anchors"):
            stripped.pop(k, None)
        derived = stripped.get("derived")
        if isinstance(derived, dict):
            if isinstance(derived.get("cpu"), dict):
                derived["cpu"].pop("omp_barrier_us", None)
                derived["cpu"].pop("omp_barrier", None)
            if isinstance(derived.get("gpu_control"), dict):
                derived["gpu_control"].pop("small_op_floor_us", None)
                derived["gpu_control"].pop("small_op_floor", None)
            if isinstance(derived.get("gpu_mem"), dict):
                derived["gpu_mem"].pop("eta_q_anchors", None)
                derived["gpu_mem"].pop("eta_q", None)
        return stripped

    def test_m2_opt_in_backward_compatibility_defaults(self) -> None:
        # Verify live P52 profile now carries populated M2 bare-metal anchors
        p52_live = SiliconModel.from_silicon_json(self.p52_raw)
        self.assertIsNotNone(p52_live.omp_barrier_us)
        self.assertIsNotNone(p52_live.small_op_floor_us)
        self.assertGreaterEqual(len(p52_live.eta_q_anchors), 12)

        # Strip M2 fields to verify legacy profile backward-compatibility defaults
        p52 = SiliconModel.from_silicon_json(self._strip_m2_fields(self.p52_raw))
        a100 = SiliconModel.from_silicon_json(self.a100_raw)
        self.assertIsNone(p52.omp_barrier_us)
        self.assertIsNone(p52.small_op_floor_us)
        self.assertEqual(p52.eta_q_anchors, ())
        self.assertEqual(a100.eta_q_anchors, ())

        # Default omp_barrier_us fallback is exact 95.0 us; explicit caller arg still overrides
        r_def = predict_hybrid_step(p52, gpu_bytes=5e8, cpu_bytes=4e8, n_gpu_launches=200, n_cpu_splits=20)
        r_exp = predict_hybrid_step(
            p52, gpu_bytes=5e8, cpu_bytes=4e8, n_gpu_launches=200, n_cpu_splits=20, cpu_split_barrier_us=95.0
        )
        self.assertEqual(r_def, r_exp)
        self.assertEqual(r_def["omp_barrier_us_used"], 95.0)
        expected_small = max(2.5, p52.l_plus_or_us) if p52.l_plus_or_us > 0.0 else 4.5
        self.assertAlmostEqual(r_def["small_op_floor_us_used"], expected_small, places=3)

        # Fallback small_op_floor_us when l_plus_or_us == 0 is exact 4.5 us
        plain_gpu = SiliconModel(gpu_cc_major=8, l_plus_or_us=0.0, bw_gpu_gbps=500.0)
        r_plain = predict_hybrid_step(plain_gpu, gpu_bytes=5e8, cpu_bytes=0.0, n_gpu_launches=100)
        self.assertEqual(r_plain["small_op_floor_us_used"], 4.5)

    def test_m2_silicon_model_overrides_and_eta_q_anchors_interpolation(self) -> None:
        # 1) omp_barrier_us + small_op_floor_us overrides on SiliconModel (vs uncalibrated legacy baseline)
        base = SiliconModel.from_silicon_json(self._strip_m2_fields(self.p52_raw))
        tuned = SiliconModel(
            **{
                **base.__dict__,
                "omp_barrier_us": 38.5,
                "small_op_floor_us": 1.9,
            }
        )
        r_base = predict_hybrid_step(base, gpu_bytes=4e8, cpu_bytes=3e8, n_gpu_launches=200, n_cpu_splits=24)
        r_tuned = predict_hybrid_step(tuned, gpu_bytes=4e8, cpu_bytes=3e8, n_gpu_launches=200, n_cpu_splits=24)
        self.assertEqual(r_tuned["omp_barrier_us_used"], 38.5)
        self.assertEqual(r_tuned["small_op_floor_us_used"], 1.9)
        self.assertLess(r_tuned["t_cpu_solo_us"], r_base["t_cpu_solo_us"])
        self.assertLess(r_tuned["t_gpu_small_us"], r_base["t_gpu_small_us"])

        # Explicit cpu_split_barrier_us kwarg still takes precedence over SiliconModel.omp_barrier_us
        r_override = predict_hybrid_step(
            tuned, gpu_bytes=4e8, cpu_bytes=3e8, n_gpu_launches=200, n_cpu_splits=24, cpu_split_barrier_us=60.0
        )
        self.assertEqual(r_override["omp_barrier_us_used"], 60.0)

        # 2) Measured B={1, 4, 8} eta_q_anchors on sm_80/sm_89/sm_120 replace pure log2 interpolation
        a100_base = SiliconModel.from_silicon_json(self.a100_raw)
        anchors = (("Q4_K", 1, 0.72), ("Q4_K", 4, 0.84), ("Q4_K", 8, 0.90))
        a100_anc = SiliconModel(**{**a100_base.__dict__, "eta_q_anchors": anchors})

        d1 = gpu_mem_attainment_details(a100_anc, 1, 300, quant_type="Q4_K", use_instruction_roofline=True)
        d2 = gpu_mem_attainment_details(a100_anc, 2, 300, quant_type="Q4_K", use_instruction_roofline=True)
        d4 = gpu_mem_attainment_details(a100_anc, 4, 300, quant_type="Q4_K", use_instruction_roofline=True)
        d8 = gpu_mem_attainment_details(a100_anc, 8, 300, quant_type="Q4_K", use_instruction_roofline=True)
        d32 = gpu_mem_attainment_details(a100_anc, 32, 300, quant_type="Q4_K", use_instruction_roofline=True)

        self.assertEqual(d1["source"], "v34_measured_eta_q_anchors")
        self.assertAlmostEqual(d1["eta"], 0.72, places=4)
        # B=2 is exact midpoint in log2(B) between B=1 (0.72) and B=4 (0.84) -> 0.78
        self.assertAlmostEqual(d2["eta"], 0.78, places=4)
        self.assertAlmostEqual(d4["eta"], 0.84, places=4)
        self.assertAlmostEqual(d8["eta"], 0.90, places=4)
        self.assertGreater(d32["eta"], 0.90)

        # Composes cleanly with Slice M4 tail-wave efficiency
        d4_tw = gpu_mem_attainment_details(
            a100_anc, 4, 300, quant_type="Q4_K", use_instruction_roofline=True,
            layer_dims=[(1536, 12288), (12288, 1536)], apply_tail_wave=True,
        )
        self.assertEqual(d4_tw["source"], "v34_measured_eta_q_anchors_tail_wave")
        self.assertTrue(d4_tw["tail_wave_applied"])
        self.assertLess(d4_tw["eta"], d4["eta"])

        # Unmeasured quant (Q8_0) gracefully falls back to v32_instruction_roofline
        d_q8 = gpu_mem_attainment_details(a100_anc, 4, 300, quant_type="Q8_0", use_instruction_roofline=True)
        self.assertEqual(d_q8["source"], "v32_instruction_roofline")

    def test_m2_micro_probe_sources_parsers_and_cpu_barrier_probe(self) -> None:
        # 1) Pure-ASCII check + structural markers on all 3 C/CUDA probe sources (NO GPU executed)
        sof_cu = generate_small_op_floor_probe_cu(ops_per_chain=64, hidden_dim=2048, samples=15)
        eta_cu = generate_eta_q_anchor_probe_cu(quants=("Q4_K", "Q8_0"), batch_sizes=(1, 4, 8))
        for src in (OMP_BARRIER_PROBE_CPP, sof_cu, eta_cu):
            self.assertNotIn("\u2014", src)
            self.assertNotIn("\u2013", src)
            self.assertTrue(all(ord(ch) < 128 for ch in src))
        self.assertIn("omp_barrier_probe", OMP_BARRIER_PROBE_CPP)
        self.assertIn("CLOCK_MONOTONIC_RAW", OMP_BARRIER_PROBE_CPP)
        self.assertIn("small_op_floor_probe", sof_cu)
        self.assertIn("cudaStreamBeginCapture", sof_cu)
        self.assertIn("rmsnorm_tiny_kernel", sof_cu)
        self.assertIn("eta_q_anchor_probe", eta_cu)
        self.assertIn("l2_flush_kernel", eta_cu)

        # 2) Pure-CPU real thread-barrier micro-probe (fast, zero GPU)
        live_bar = measure_cpu_omp_barrier_us(n_threads=2, n_samples=11, iters_per_sample=40, warmup=2)
        self.assertTrue(live_bar["ok"])
        self.assertGreater(live_bar["omp_barrier_us"], 0.0)
        self.assertEqual(live_bar["n_samples"], 11)
        self.assertLessEqual(live_bar["median_ci_lo"], live_bar["omp_barrier_us"])
        self.assertGreaterEqual(live_bar["median_ci_hi"], live_bar["omp_barrier_us"])

        # 3) Parsers for all 3 Layer-0 probes
        omp_stdout = json.dumps({
            "mode": "omp_barrier_probe", "method": "openmp_fork_join", "threads": 6,
            "samples_us": [41.0, 42.0, 42.5, 43.0, 42.2, 41.8, 42.4, 42.6, 42.1, 42.3, 42.7],
        })
        p_omp = parse_omp_barrier_probe(omp_stdout)
        self.assertTrue(p_omp["ok"])
        self.assertAlmostEqual(p_omp["omp_barrier_us"], 42.3, delta=0.2)

        # 64 ops * 2.5 us + 4.0 us graph launch = 164.0 us chain -> per-op floor = 2.5 us
        sof_stdout = json.dumps({
            "mode": "small_op_floor_probe", "ops_per_chain": 64, "graph_captured": True,
            "graph_launch_overhead_us": 4.0,
            "chain_samples_us": [163.2, 164.0, 164.8, 163.6, 164.0, 164.4, 164.0, 163.8, 164.2, 164.0, 164.1],
        })
        p_sof = parse_small_op_floor_probe(sof_stdout)
        self.assertTrue(p_sof["ok"])
        self.assertTrue(p_sof["graph_captured"])
        self.assertAlmostEqual(p_sof["small_op_floor_us"], 2.5, delta=0.05)

        eta_lines = "\n".join([
            json.dumps({"mode": "eta_q_anchor_probe", "quant": "Q4_K", "batch_size": 1, "achieved_bw_gbps": 210.0}),
            json.dumps({"mode": "eta_q_anchor_probe", "quant": "Q4_K", "batch_size": 4, "achieved_bw_gbps": 240.0}),
            json.dumps({"mode": "eta_q_anchor_probe", "quant": "Q4_K", "batch_size": 8, "achieved_bw_gbps": 255.0}),
            json.dumps({"mode": "eta_q_anchor_probe", "quant": "Q8_0", "batch_size": 1, "achieved_bw_gbps": 234.0}),
        ])
        p_eta = parse_eta_q_anchor_probe(eta_lines, peak_vram_bw_gbps=300.0)
        self.assertTrue(p_eta["ok"])
        self.assertAlmostEqual(p_eta["anchors"]["Q4_K"]["1"], 0.70, places=3)
        self.assertAlmostEqual(p_eta["anchors"]["Q4_K"]["4"], 0.80, places=3)
        self.assertAlmostEqual(p_eta["anchors"]["Q4_K"]["8"], 0.85, places=3)
        self.assertAlmostEqual(p_eta["anchors"]["Q8_0"]["1"], 0.78, places=3)

    def test_m2_hw_probe_fit_and_silicon_json_roundtrip(self) -> None:
        raw = json.loads(json.dumps(self.l4_raw))
        raw["probe1b_omp_barrier"] = {
            "method": "openmp_fork_join",
            "threads": 4,
            "samples_us": [28.0, 29.0, 28.5, 28.4, 28.6, 28.2, 28.8, 28.5, 28.3, 28.7, 28.5],
        }
        raw["probe4b_small_op_floor"] = {
            "ops_per_chain": 64,
            "graph_launch_overhead_us": 3.0,
            "chain_samples_us": [131.0] * 11,  # (131 - 3) / 64 = 2.0 us
        }
        peak_l4 = float(raw["derived"]["gpu_mem"]["peak_read_gbps"])
        raw["probe5b_eta_q_anchors"] = {
            "records": [
                {"quant": "Q4_K", "batch_size": 1, "achieved_bw_gbps": round(0.75 * peak_l4, 3)},
                {"quant": "Q4_K", "batch_size": 4, "achieved_bw_gbps": round(0.83 * peak_l4, 3)},
                {"quant": "Q4_K", "batch_size": 8, "achieved_bw_gbps": round(0.89 * peak_l4, 3)},
            ]
        }
        raw["derived"] = fit_silicon_parameters(raw)
        self.assertEqual(validate_silicon_profile(raw), [])
        model = SiliconModel.from_silicon_json(raw)
        self.assertAlmostEqual(model.omp_barrier_us, 28.5, delta=0.1)
        self.assertAlmostEqual(model.small_op_floor_us, 2.0, delta=0.05)
        self.assertEqual(len(model.eta_q_anchors), 3)

        d4 = gpu_mem_attainment_details(model, 4, 350, quant_type="Q4_K", use_instruction_roofline=True)
        self.assertEqual(d4["source"], "v34_measured_eta_q_anchors")
        self.assertAlmostEqual(d4["eta"], 0.83, delta=0.005)


if __name__ == "__main__":
    unittest.main()
