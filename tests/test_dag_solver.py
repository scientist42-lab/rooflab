"""Unit tests for Laws 1-3 Coupled DAG & Contention Solver (`orion_opt_lab.dag_solver`)."""

from __future__ import annotations

import contextlib
import io
import json
import unittest

from orion_opt_lab.cli import main as cli_main
from orion_opt_lab.dag_solver import (
    CycleEdge,
    DagNode,
    SiliconModel,
    cc_logged_bytes_dedup,
    dag_report_to_ascii,
    effective_pool_bw,
    evaluate_overlap_theorem1,
    gpu_mem_attainment,
    karp_max_cycle_mean,
    loggp_control_us,
    min_buffer_depth,
    multiplicative_tdp_overlap_us,
    occupancy_logged_bytes_dedup,
    pcie_transfer_us,
    predict_hybrid_step,
    solve_dag_cpm,
    stage_wgt_transfer_us,
    thermal_penalty_us,
)


class TestDagSolverLaws2And3(unittest.TestCase):
    """Verify Max-Plus MCM, finite CPM, Theorems 1-2, and coupled IMC/DMA/TDP physics."""

    def test_karp_max_cycle_mean_pipespec_serial_vs_pipelined(self) -> None:
        # Serial W8 cycle: Verify(45ms) -> Draft(3ms) -> Sync(0.5ms, h=1) => 48.5 ms
        serial_edges = [
            CycleEdge("verify", "draft", 45000.0, delay_h=0),
            CycleEdge("draft", "sync", 3000.0, delay_h=0),
            CycleEdge("sync", "verify", 500.0, delay_h=1),
        ]
        s_res = karp_max_cycle_mean(serial_edges)
        self.assertAlmostEqual(s_res["lambda_star_us"], 48500.0, places=2)

        # Pipelined h=1 W8 PipeSpec: Verify loop 45.2ms vs Draft loop 3.2ms => 45.2 ms
        pipe_edges = [
            CycleEdge("verify", "verify", 45200.0, delay_h=1),
            CycleEdge("draft", "draft", 3200.0, delay_h=1),
            CycleEdge("verify", "draft", 200.0, delay_h=0),
            CycleEdge("draft", "verify", 3000.0, delay_h=1),
        ]
        p_res = karp_max_cycle_mean(pipe_edges)
        self.assertAlmostEqual(p_res["lambda_star_us"], 45200.0, places=2)

        # Double-buffered h=2 ring halves effective cycle weight
        db_res = karp_max_cycle_mean([CycleEdge("a", "b", 600.0, 1), CycleEdge("b", "a", 400.0, 1)])
        self.assertAlmostEqual(db_res["lambda_star_us"], 500.0, places=2)

        # Positive zero-delay feedback cycle must raise ValueError
        with self.assertRaises(ValueError):
            karp_max_cycle_mean([CycleEdge("x", "y", 10.0, 0), CycleEdge("y", "x", 5.0, 0)])

    def test_finite_dag_cpm_critical_path_and_zero_derivative_slack(self) -> None:
        nodes = [
            DagNode("attn", 100.0, "gpu", ()),
            DagNode("gpu_hit", 300.0, "gpu", ("attn",)),
            DagNode("cpu_miss", 800.0, "cpu", ("attn",)),
            DagNode("merge", 50.0, "gpu", ("gpu_hit", "cpu_miss")),
        ]
        res = solve_dag_cpm(nodes)
        self.assertAlmostEqual(res["makespan_us"], 950.0, places=2)
        self.assertEqual(res["critical_nodes"], ["attn", "cpu_miss", "merge"])
        self.assertEqual(res["zero_derivative_nodes"], ["gpu_hit"])
        self.assertAlmostEqual(res["schedule"]["gpu_hit"]["slack_us"], 500.0, places=2)

    def test_theorem1_overlap_and_theorem2_buffer_depth(self) -> None:
        win = evaluate_overlap_theorem1(3000.0, 5000.0, delta_cont_us=200.0, delta_tdp_us=0.0, g_async_us=100.0)
        self.assertTrue(win["beneficial"])
        self.assertEqual(win["regime"], "OVERLAP_WIN")
        self.assertAlmostEqual(win["net_gain_us"], 2700.0, places=2)

        no_sh = evaluate_overlap_theorem1(2000.0, 0.0)
        self.assertFalse(no_sh["beneficial"])
        self.assertEqual(no_sh["regime"], "NO_SHADOW")

        cont_loss = evaluate_overlap_theorem1(1000.0, 3000.0, delta_cont_us=900.0, delta_tdp_us=300.0)
        self.assertFalse(cont_loss["beneficial"])
        self.assertEqual(cont_loss["regime"], "CONTENTION_TDP_EXCEEDS_GAIN")

        self.assertEqual(min_buffer_depth(150.0, 100.0), 2)
        self.assertEqual(min_buffer_depth(100.0, 100.0), 1)

    def test_law3_coupled_contention_deferred_dma_and_cli(self) -> None:
        p52 = SiliconModel(
            profile_id="sm_61", bw_cpu_gbps=35.24, bw_gpu_gbps=88.03,
            alpha_us=8.2, beta_h2d_gbps=12.95, beta_d2h_gbps=13.03,
            k_cpu_dma=0.702, k_dma_cpu=0.865, t_graph_node_us=0.68, shared_tdp_detected=False,
        )
        # Optimal hit balance h* = 88.03 / (88.03 + 35.24) = 0.7141
        defer = predict_hybrid_step(
            p52, gpu_bytes=1.6e9, cpu_bytes=0.8e9, pcie_act_bytes=320e3, n_pcie_xfers=40,
            dma_upload_bytes=16e6, n_dma_uploads=4, overlap_gpu_cpu=True, defer_dma_after_cpu=True,
        )
        conc = predict_hybrid_step(
            p52, gpu_bytes=1.6e9, cpu_bytes=0.8e9, pcie_act_bytes=320e3, n_pcie_xfers=40,
            dma_upload_bytes=16e6, n_dma_uploads=4, overlap_gpu_cpu=True, defer_dma_after_cpu=False,
        )
        self.assertAlmostEqual(defer["imc_penalty_us"], 0.0, places=3)
        self.assertAlmostEqual(conc["imc_penalty_us"], conc["t_dma_us"] * (1.0 - p52.k_cpu_dma), places=1)
        self.assertAlmostEqual(conc["exposed_dma_us"], 0.0, places=3)
        self.assertGreater(defer["overlap_speedup"], 1.35)
        self.assertAlmostEqual(defer["optimal_gpu_hit_fraction"], 88.03 / (88.03 + 35.24), places=3)

        # Exact IMC boundary regime 1: t_cpu_solo < t_dma < t_cpu_solo / k_cd -> DMA finishes before slowed CPU!
        # cpu_bytes=35.24e6 -> t_cpu_solo=1000 us, t_cpu_solo/0.702=1424.5 us; dma=13.5e6 -> t_dma~1213 us.
        mid = predict_hybrid_step(
            p52, gpu_bytes=0.0, cpu_bytes=35.24e6, dma_upload_bytes=13.5e6, n_dma_uploads=1,
            overlap_gpu_cpu=True, defer_dma_after_cpu=False,
        )
        self.assertGreater(mid["t_dma_us"], mid["t_cpu_solo_us"])
        self.assertLess(mid["t_dma_us"], mid["t_cpu_eff_us"])
        self.assertAlmostEqual(mid["exposed_dma_us"], 0.0, places=3)
        self.assertAlmostEqual(mid["imc_penalty_us"], mid["t_dma_us"] * (1.0 - p52.k_cpu_dma), places=1)

        # Exact IMC boundary regime 2: t_dma > t_cpu_solo / k_cd -> CPU finishes first at t_cpu_solo / k_cd!
        long_dma = predict_hybrid_step(
            p52, gpu_bytes=0.0, cpu_bytes=35.24e6, dma_upload_bytes=25.0e6, n_dma_uploads=1,
            overlap_gpu_cpu=True, defer_dma_after_cpu=False,
        )
        self.assertAlmostEqual(long_dma["imc_penalty_us"], long_dma["t_cpu_solo_us"] * ((1.0 / p52.k_cpu_dma) - 1.0), places=1)
        self.assertAlmostEqual(long_dma["exposed_dma_us"], long_dma["t_dma_us"] - long_dma["t_cpu_eff_us"], places=1)
        self.assertGreater(long_dma["exposed_dma_us"], 500.0)

        # Sub-additive UMA pool & thermal droop
        self.assertAlmostEqual(effective_pool_bw(215.0, 2, 0.25), 172.0, places=2)
        self.assertAlmostEqual(thermal_penalty_us(1000.0, 2700.0, 3600.0, 1.0), 250.0, places=2)
        self.assertGreater(pcie_transfer_us(1e6, p52, cpu_concurrent=True), pcie_transfer_us(1e6, p52, cpu_concurrent=False))

        # ASCII <= 74 cols and CLI smoke check
        box = dag_report_to_ascii(defer)
        for ln in box.splitlines():
            self.assertLessEqual(len(ln), 74)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["dag-solve", "--gpu-mib", "1600", "--cpu-mib", "800", "--json"])
        self.assertEqual(rc, 0)
        self.assertGreater(json.loads(buf.getvalue())["overlap_speedup"], 1.2)

    def test_v2_loggp_split_and_bidirectional_d2h_contention_in_dag_solver(self) -> None:
        v2_mod = SiliconModel(
            profile_id="sm_61_v2", bw_cpu_gbps=35.24, bw_gpu_gbps=88.03,
            bw_cpu_knee_gbps=24.5, alpha_us=8.2, beta_h2d_gbps=12.95, beta_d2h_gbps=13.03,
            k_cpu_dma=0.702, k_dma_cpu=0.865, k_cpu_d2h=0.78, k_d2h_cpu=0.82,
            o_s_stream_us=1.07, g_stream_us=0.65, o_s_graph_us=1.20, g_graph_us=0.59, l_plus_or_us=5.55,
            e_mem_cpu_gpu=0.99, k_cpu_gpu=1.0, k_gpu_cpu=1.0,
        )
        # Split LogGP: Graph pays o_s_graph once (~65.16 us for K=100), Stream pays o_s per node (~112.5 us)
        self.assertAlmostEqual(loggp_control_us(100, v2_mod, use_cuda_graph=True), 65.16, places=2)
        self.assertAlmostEqual(loggp_control_us(100, v2_mod, use_cuda_graph=False), 112.55, places=2)
        # Bidirectional D2H uses k_d2h_cpu (0.82) rather than k_dma_cpu (0.865) when cpu_concurrent=True
        t_d2h_conc = pcie_transfer_us(16e6, v2_mod, direction="d2h", cpu_concurrent=True, n_transfers=1)
        t_d2h_solo = pcie_transfer_us(16e6, v2_mod, direction="d2h", cpu_concurrent=False, n_transfers=1)
        self.assertAlmostEqual(t_d2h_conc - v2_mod.alpha_us, (t_d2h_solo - v2_mod.alpha_us) / 0.82, places=1)
        step = predict_hybrid_step(v2_mod, gpu_bytes=800e6, cpu_bytes=400e6, n_gpu_launches=100, use_cuda_graph=True)
        self.assertAlmostEqual(step["t_ctrl_us"], 65.16, places=1)
        self.assertAlmostEqual(step["cpu_knee_bw_gbps"], 24.5, places=2)

    def test_v3_s1b_copy_wgt_pageable_vs_pinned_staging(self) -> None:
        l4_json = {
            "gpu_available": True,
            "gpu_device": {"arch": "sm_89", "cc_major": 8, "sm_count": 58, "clock_khz": 2040000, "l2_cache_bytes": 48 * 1024 * 1024, "integrated": False},
            "derived": {
                "cpu": {"peak_read_gbps": 44.0, "peak_copy_gbps": 39.0, "physical_cores": 6, "loaded_latency": {"b_knee_20pct_gbps": 38.4}},
                "gpu_mem": {"peak_read_gbps": 272.0},
                "pcie": {"alpha_us": 7.5, "beta_gbps": 12.13, "beta_d2h_gbps": 12.20, "pageable": {"h2d": {"beta_gbps": 4.24}}},
                "gpu_control": {"loggp": {"o_s_stream_us": 1.1, "g_stream_us": 0.7, "o_s_graph_us": 1.2, "g_graph_us": 0.6, "l_plus_or_us": 4.8}, "stream_sync_rt_us": 2.0, "d2h_4b_flag_us": 7.0},
            },
        }
        l4 = SiliconModel.from_silicon_json(l4_json)
        self.assertEqual(l4.gpu_cc_major, 8)
        self.assertAlmostEqual(l4.beta_h2d_pageable_gbps, 4.24, places=2)
        self.assertGreater(l4.gpu_quant_tops, 200.0)

        # 12 GB uncached S1b staging -> ~1.61 s at serial harmonic 1/(1/12.13 + 1/19.5) = 7.48 GB/s vs ~0.99 s pinned
        t_pag = stage_wgt_transfer_us(12e9, l4, n_stages=60, pinned=False)
        t_pin = stage_wgt_transfer_us(12e9, l4, n_stages=60, pinned=True)
        self.assertGreater(t_pag, 1.5e6)
        self.assertLess(t_pag, 1.85e6)
        self.assertGreater(t_pag, t_pin * 1.5)
        # UMA has zero PCIe weight staging penalty
        uma = SiliconModel(is_uma=True, beta_h2d_gbps=12.0, beta_h2d_pageable_gbps=4.0)
        self.assertEqual(stage_wgt_transfer_us(12e9, uma, n_stages=60, pinned=False), 0.0)

    def test_v3_compute_flops_roofline_and_small_kernel_floor(self) -> None:
        t4 = SiliconModel(
            profile_id="sm_75", bw_cpu_gbps=33.7, bw_gpu_gbps=230.0, l_plus_or_us=5.1,
            gpu_cc_major=7, gpu_sm_count=40, gpu_fp32_tflops=8.1, gpu_quant_tops=64.8, gpu_l2_bytes=4 * 1024 * 1024,
        )
        p52 = SiliconModel(
            profile_id="sm_61", bw_cpu_gbps=30.4, bw_gpu_gbps=88.1, l_plus_or_us=5.5,
            gpu_cc_major=6, gpu_sm_count=4, gpu_fp32_tflops=1.55, gpu_quant_tops=6.22, gpu_l2_bytes=512 * 1024,
        )
        # B=1 is memory-bound + small-op floor; B=256 transitions to FLOPS compute roofline
        b1 = predict_hybrid_step(t4, gpu_bytes=1.2e9, gpu_weight_bytes=1.1e9, cpu_bytes=0.0, n_gpu_launches=700, batch_size=1, overlap_gpu_cpu=False)
        b256 = predict_hybrid_step(t4, gpu_bytes=2.5e9, gpu_weight_bytes=1.1e9, cpu_bytes=0.0, n_gpu_launches=700, batch_size=256, overlap_gpu_cpu=False)
        self.assertEqual(b1["t_gpu_comp_us"], 0.0)
        self.assertGreater(b1["t_gpu_small_us"], 1000.0)
        self.assertGreater(b256["t_gpu_comp_us"], b256["t_gpu_mem_us"])
        self.assertGreater(b256["t_gpu_us"], b1["t_gpu_us"] * 2.5)
        # Pascal sm_61 small-M attainment dip at B=4 vs B=1
        self.assertAlmostEqual(gpu_mem_attainment(p52, 1, 200), 0.68, places=2)
        self.assertAlmostEqual(gpu_mem_attainment(p52, 4, 200), 0.44, places=2)

    def test_v3_cpu_moe_bk20_barrier_cc_dedup_and_partial_shadow(self) -> None:
        # Coupon-Collector dedup: B=1 -> (1,1); B=4 -> dedup < 1; B=64 -> comp_mult > 1
        d1, c1 = cc_logged_bytes_dedup(1, 128, 8)
        d4, c4 = cc_logged_bytes_dedup(4, 128, 8)
        d64, c64 = cc_logged_bytes_dedup(64, 128, 8)
        self.assertEqual((d1, c1), (1.0, 1.0))
        self.assertLess(d4, 0.85)
        self.assertEqual(c4, 1.0)
        self.assertGreater(c64, 3.0)

        p52 = SiliconModel(
            profile_id="sm_61", bw_cpu_gbps=30.37, bw_cpu_knee_gbps=20.315, bw_gpu_gbps=88.09,
            gpu_cc_major=6, gpu_sm_count=4, gpu_fp32_tflops=1.55, gpu_quant_tops=6.22, cpu_phys_cores=6,
        )
        # B_k20 + 30*95us barrier slows CPU relative to peak 30.37 GB/s; partial shadow keeps 75% GPU serial
        full_ovl = predict_hybrid_step(
            p52, gpu_bytes=2.0e9, cpu_bytes=1.0e9, n_gpu_launches=300, n_cpu_splits=30,
            batch_size=4, gpu_overlap_shadow_frac=1.0, overlap_gpu_cpu=True,
        )
        part_ovl = predict_hybrid_step(
            p52, gpu_bytes=2.0e9, cpu_bytes=1.0e9, n_gpu_launches=300, n_cpu_splits=30,
            batch_size=4, gpu_overlap_shadow_frac=0.25, overlap_gpu_cpu=True,
        )
        # Expected t_cpu_solo ~ 1e9/20.315e9*1e6 + 30*95 = 52075 us (>> 32927 us peak)
        self.assertGreater(part_ovl["t_cpu_solo_us"], 51000.0)
        self.assertGreater(part_ovl["overlapped_us"], full_ovl["overlapped_us"] + 20000.0)

    def test_v31_serial_harmonic_vs_pipelined_stage_wgt(self) -> None:
        l4 = SiliconModel(
            profile_id="sm_89", bw_cpu_gbps=65.5, bw_cpu_copy_gbps=48.668,
            beta_h2d_gbps=12.126, beta_h2d_pageable_gbps=4.243, alpha_us=7.5, t_sync_us=2.0,
        )
        # Serial harmonic: bw_bounce = 0.5*48.668 = 24.334 -> beta_harm = 1/(1/12.126 + 1/24.334) = 8.093 GB/s
        t_serial = stage_wgt_transfer_us(12.08e9, l4, n_stages=92, pinned=False, pipelined=False)
        t_pipe = stage_wgt_transfer_us(12.08e9, l4, n_stages=92, pinned=False, pipelined=True)
        t_chunked = stage_wgt_transfer_us(
            12.08e9, l4, n_stages=92, pinned=False, pipelined=True, chunk_bytes=4 * 1024 * 1024,
        )
        t_full_chunk = stage_wgt_transfer_us(
            12.08e9, l4, n_stages=92, pinned=False, pipelined=True, chunk_bytes=1e12,
        )
        t_pin = stage_wgt_transfer_us(12.08e9, l4, n_stages=92, pinned=True)
        self.assertAlmostEqual(t_serial, 1493900.0, delta=2500.0)
        # Exact pipeline identity: chunk_bytes >= stage size collapses identically to serial harmonic
        self.assertAlmostEqual(t_full_chunk, t_serial, places=2)
        # Strict physical ordering: pinned <= pipelined < chunked < serial harmonic
        self.assertLessEqual(t_pin, t_pipe + 1e-6)
        self.assertLess(t_pipe, t_chunked)
        self.assertLess(t_chunked, t_serial)

    def test_v31_multiplicative_tdp_overlap_and_occupancy_alias(self) -> None:
        # Exact symmetric case: t_g=40ms, t_c=50ms, s_g=s_c=0.80 -> 50 + 40*(0.2/0.8) = 60.0 ms (v3 additive was 58.0 ms)
        self.assertAlmostEqual(multiplicative_tdp_overlap_us(40000.0, 50000.0, 0.80, 0.80, True), 60000.0, places=2)
        # Symmetric severe droop: s_g=s_c=0.70 -> 50 + 40*(0.3/0.7) = 67.143 ms (v3 additive was 62.0 ms)
        self.assertAlmostEqual(multiplicative_tdp_overlap_us(40000.0, 50000.0, 0.70, 0.70, True), 67142.857, places=2)
        # Slack-hidden GPU droop: s_c=1.0, s_g=0.85 -> GPU finishes at 47.06ms < 50ms -> zero TDP tax
        self.assertAlmostEqual(multiplicative_tdp_overlap_us(40000.0, 50000.0, 0.85, 1.00, True), 50000.0, places=2)
        # Shared TDP off -> exact max(t_g, t_c)
        self.assertAlmostEqual(multiplicative_tdp_overlap_us(40000.0, 50000.0, 0.70, 0.70, False), 50000.0, places=2)

        # End-to-end predict_hybrid_step check with partial GPU shadow + shared TDP
        laptop = SiliconModel(
            profile_id="sm_61_tdp", bw_cpu_gbps=20.0, bw_gpu_gbps=100.0,
            shared_tdp_detected=True, gpu_clock_ret_both=0.80, cpu_clock_ret_both=0.80,
        )
        # gpu_bytes=4e9 -> 40ms GPU; cpu_bytes=1e9 -> 50ms CPU; full shadow -> t_tdp=10ms, overlapped=60ms
        full = predict_hybrid_step(laptop, gpu_bytes=4e9, cpu_bytes=1e9, gpu_overlap_shadow_frac=1.0, overlap_gpu_cpu=True)
        self.assertAlmostEqual(full["t_tdp_us"], 10000.0, places=1)
        self.assertAlmostEqual(full["overlapped_us"], 60000.0, places=1)
        # Half shadow: 20ms serial GPU + 20ms shadow GPU overlapping 50ms CPU -> t_tdp = 20*(0.2/0.8) = 5ms, total = 75ms
        half = predict_hybrid_step(laptop, gpu_bytes=4e9, cpu_bytes=1e9, gpu_overlap_shadow_frac=0.5, overlap_gpu_cpu=True)
        self.assertAlmostEqual(half["t_tdp_us"], 5000.0, places=1)
        self.assertAlmostEqual(half["overlapped_us"], 75000.0, places=1)

        # Classical Occupancy alias parity & correlation sign convention (gamma=0 indep, gamma=0.95 correlated)
        self.assertEqual(occupancy_logged_bytes_dedup(4, 128, 8, 0.31), cc_logged_bytes_dedup(4, 128, 8, 0.31))
        d_indep, _ = occupancy_logged_bytes_dedup(4, 128, 8, gamma=0.0)
        d_corr, _ = occupancy_logged_bytes_dedup(4, 128, 8, gamma=0.95)
        self.assertGreater(d_indep, d_corr)


if __name__ == "__main__":
    unittest.main()
