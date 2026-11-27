"""TDD tests for Warm-L2 + Cold-L2 Quant->GEMM->Norm Graph-Chain CUDA microbench gate."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from orion_opt_lab.cuda_microbench import (
    NVBENCH_LITE_CUH,
    evaluate_chain_ab,
    export_nvbench_lite_header,
    parse_chain_bench_json,
)


class TestCudaMicrobenchChain(unittest.TestCase):
    def test_header_file_matches_embedded_constant_and_contains_graph_chain(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        hdr_path = repo_root / "headers" / "orion_nvbench_lite.cuh"
        self.assertTrue(hdr_path.exists(), f"Missing header at {hdr_path}")
        disk_text = hdr_path.read_text(encoding="utf-8")
        self.assertEqual(disk_text, NVBENCH_LITE_CUH)

        # Verify exported header is also byte-identical
        with tempfile.TemporaryDirectory() as td:
            exported = export_nvbench_lite_header(Path(td) / "orion_nvbench_lite.cuh")
            self.assertEqual(exported.read_text(encoding="utf-8"), disk_text)

        # Backwards compatibility: legacy run_cold_kernel API intact
        self.assertIn("inline BenchResult run_cold_kernel(", disk_text)
        self.assertIn("class L2Flusher", disk_text)

        # New Warm-L2 + Cold-L2 Quant->GEMM->Norm CUDA Graph chain API
        for required_symbol in (
            "struct ChainBenchResult",
            "run_quant_gemm_norm_chain",
            "cudaStreamBeginCapture",
            "cudaStreamEndCapture",
            "cudaGraphInstantiate",
            "cudaGraphLaunch",
            "quant_f32_to_q8_1_probe",
            "rms_norm_f32_probe",
            "quant_gemm_norm_chain",
        ):
            self.assertIn(required_symbol, disk_text)

    def test_parse_chain_bench_json_filters_and_parses_stdout(self) -> None:
        raw_stdout = "\n".join([
            "# warmup complete",
            '{"kernel": "legacy_mmvq", "samples": 16, "median_us": 400.0}',
            '{"mode": "quant_gemm_norm_chain", "kernel": "mmq_q4k_b4", "cold_gemm_median_us": 500.0, "cold_gemm_bw_gbs": 56.0, "warm_chain_stream_us": 440.0, "warm_chain_graph_us": 420.0, "warm_chain_graph_bw_gbs": 68.5, "warm_chain_graph_bus_util_pct": 83.1, "graph_saved_us": 20.0, "cold_to_warm_ratio": 1.190, "graph_captured": true, "samples_cold": 20, "samples_stream": 20, "samples_graph": 20, "l2_flush_bytes": 2097152}',
            "not json at all",
        ])
        records = parse_chain_bench_json(raw_stdout)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["kernel"], "mmq_q4k_b4")
        self.assertEqual(records[0]["warm_chain_graph_us"], 420.0)
        self.assertTrue(records[0]["graph_captured"])

    def test_evaluate_chain_ab_rejects_w4_1_style_cold_vs_warm_inversion(self) -> None:
        # Mirrors Wave-4 W4-1 mmvq.cu inversion: wins isolated Cold-L2 (+25%)
        # while regressing realistic Warm-L2 CUDA Graph chain (-6.5%)
        baseline = {
            "mode": "quant_gemm_norm_chain",
            "kernel": "mmq_q4k_b4_base",
            "cold_gemm_median_us": 500.0,
            "warm_chain_stream_us": 440.0,
            "warm_chain_graph_us": 420.0,
            "graph_captured": True,
        }
        cand_w4_1 = {
            "mode": "quant_gemm_norm_chain",
            "kernel": "mmvq_q4k_b4_w4_1",
            "cold_gemm_median_us": 375.0,  # +25.0% faster isolated Cold-L2
            "warm_chain_stream_us": 465.0,
            "warm_chain_graph_us": 447.3,  # -6.5% slower in full Warm-L2 Graph chain
            "graph_captured": True,
        }
        res = evaluate_chain_ab(baseline, cand_w4_1, min_graph_gain_pct=3.0)
        self.assertFalse(res["passed"])
        self.assertTrue(res["inversion_detected"])
        self.assertEqual(res["verdict"], "REJECT_INVERSION")
        self.assertAlmostEqual(res["cold_gain_pct"], 25.0, places=2)
        self.assertLess(res["warm_graph_gain_pct"], -6.0)
        # Strict finite JSON check
        json.dumps(res, allow_nan=False)

    def test_evaluate_chain_ab_pass_below_threshold_and_capture_fail(self) -> None:
        baseline = {
            "mode": "quant_gemm_norm_chain",
            "kernel": "base",
            "cold_gemm_median_us": 500.0,
            "warm_chain_stream_us": 450.0,
            "warm_chain_graph_us": 420.0,
            "graph_captured": True,
        }

        # Genuine speedup (+8% cold, +6.2% warm graph chain) -> PASS_CHAIN_GATE
        cand_win = {
            "mode": "quant_gemm_norm_chain",
            "kernel": "cand_win",
            "cold_gemm_median_us": 460.0,
            "warm_chain_stream_us": 420.0,
            "warm_chain_graph_us": 394.0,
            "graph_captured": True,
        }
        res_win = evaluate_chain_ab(baseline, cand_win, min_graph_gain_pct=3.0)
        self.assertTrue(res_win["passed"])
        self.assertFalse(res_win["inversion_detected"])
        self.assertEqual(res_win["verdict"], "PASS_CHAIN_GATE")
        self.assertGreater(res_win["warm_graph_gain_pct"], 6.0)

        # Tiny gain (+1.2% warm graph < 3.0% threshold) -> REJECT_BELOW_THRESHOLD
        cand_tiny = {
            "mode": "quant_gemm_norm_chain",
            "kernel": "cand_tiny",
            "cold_gemm_median_us": 495.0,
            "warm_chain_stream_us": 445.0,
            "warm_chain_graph_us": 415.0,
            "graph_captured": True,
        }
        res_tiny = evaluate_chain_ab(baseline, cand_tiny, min_graph_gain_pct=3.0)
        self.assertFalse(res_tiny["passed"])
        self.assertEqual(res_tiny["verdict"], "REJECT_BELOW_THRESHOLD")

        # Graph capture failed -> REJECT_GRAPH_CAPTURE_FAILED
        cand_nocap = dict(cand_win, graph_captured=False)
        res_nocap = evaluate_chain_ab(baseline, cand_nocap, require_graph_captured=True)
        self.assertFalse(res_nocap["passed"])
        self.assertEqual(res_nocap["verdict"], "REJECT_GRAPH_CAPTURE_FAILED")

        # Invalid zero/negative latency raises ValueError
        with self.assertRaises(ValueError):
            evaluate_chain_ab(baseline, dict(cand_win, warm_chain_graph_us=0.0))


if __name__ == "__main__":
    unittest.main()
