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
    dag_report_to_ascii,
    effective_pool_bw,
    evaluate_overlap_theorem1,
    karp_max_cycle_mean,
    loggp_control_us,
    min_buffer_depth,
    pcie_transfer_us,
    predict_hybrid_step,
    solve_dag_cpm,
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


if __name__ == "__main__":
    unittest.main()
