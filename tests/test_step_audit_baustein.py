"""Unit tests for Baustein step-audit conservation engine & CLI (`rooflab.step_audit`)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from rooflab.cli import main as cli_main
from rooflab.step_audit import _extract_live_tps, run_step_audit


def _load_renderer():
    from rooflab import step_render

    return step_render


def _sample_gstep(*, batch_b: int = 1, tot_cal_us: float = 1000.0, sum_cal_us: float = 1000.0) -> dict:
    # Step 0: large DRAM GEMV (50 MB in 60 us = 833 GB/s -> >=85% P2 936.1)
    # Step 1: stalled DRAM GEMV (20 MB in 40 us = 500 GB/s -> <85% P2)
    # Step 2: L2-resident micro-op (<4 MB: 0.5 MB in 20 us -> l2_micro, NOT DRAM-bound)
    # Step 3: FlashAttn compute/FA step (1.0 MB in 30 us -> compute_fa)
    scale = sum_cal_us / 150.0
    steps = [
        {
            "idx": 0, "layer": 0, "op_type": "MUL_MAT", "op_name": "ffn_up-0",
            "w_name": "blk.0.ffn_up.weight", "w_type": "q4_0", "w_shape": [2560, 9216, 1],
            "n_fused": 1, "is_colbound": 0,
            "bytes_r": 49_900_000, "bytes_w": 100_000, "bytes_phys": 50_000_000,
            "raw_us": 60.0 * scale + 0.75, "cal_us": 60.0 * scale,
        },
        {
            "idx": 1, "layer": 0, "op_type": "MUL_MAT", "op_name": "attn_output-0",
            "w_name": "blk.0.attn_output.weight", "w_type": "q4_0", "w_shape": [2048, 2048, 1],
            "n_fused": 1, "is_colbound": 0,
            "bytes_r": 19_900_000, "bytes_w": 100_000, "bytes_phys": 20_000_000,
            "raw_us": 40.0 * scale + 0.75, "cal_us": 40.0 * scale,
        },
        {
            "idx": 2, "layer": 0, "op_type": "FUSED:RMS_NORM->MUL", "op_name": "attn_norm-0",
            "w_name": "", "w_type": "-", "w_shape": [0, 0, 0],
            "n_fused": 2, "is_colbound": 0,
            "bytes_r": 400_000, "bytes_w": 100_000, "bytes_phys": 500_000,
            "raw_us": 20.0 * scale + 0.75, "cal_us": 20.0 * scale,
        },
        {
            "idx": 3, "layer": 0, "op_type": "FLASH_ATTN_EXT", "op_name": "fattn-0",
            "w_name": "", "w_type": "f16", "w_shape": [0, 0, 0],
            "n_fused": 1, "is_colbound": 0,
            "bytes_r": 900_000, "bytes_w": 100_000, "bytes_phys": 1_000_000,
            "raw_us": 30.0 * scale + 0.75, "cal_us": 30.0 * scale,
        },
    ]
    return {
        "gpu_name": "NVIDIA GeForce RTX 3090",
        "sm_count": 82,
        "mem_clock_mhz": 9751.0,
        "live_mem_mhz": 9501.0,
        "bus_bits": 384,
        "bus_peak_gbps": 936.1,
        "measured_ro_stream_gbps": 870.9,
        "n_nodes": 4,
        "batch_B": batch_b,
        "graph_sig": "abc",
        "n_steps": len(steps),
        "n_meas": 20,
        "stamp_overhead_us": 0.75,
        "wall_span_us": tot_cal_us + len(steps) * 0.75,
        "tot_raw_us": tot_cal_us + len(steps) * 0.75,
        "sum_cal_us": sum_cal_us,
        "tot_cal_us": tot_cal_us,
        "steps": steps,
    }


class TestStepAuditBaustein(unittest.TestCase):
    def test_baustein_classification_l2_p2_p0_and_conservation(self) -> None:
        mod = _load_renderer()
        with tempfile.TemporaryDirectory() as td:
            gpath = Path(td) / "g_b1.json"
            gpath.write_text(json.dumps(_sample_gstep(batch_b=1, tot_cal_us=150.0, sum_cal_us=150.0)), encoding="utf-8")

            # 5000 tok/s -> T_wall = 200 us, T_graph = 150 us -> Launch+Host = 50 us
            m = mod.load_model_data({"name": "TestB1", "gstep_json": str(gpath), "live_greedy_tps": 5000.0})
            self.assertTrue(m["clocks"]["p2_clamp_flagged"])
            self.assertEqual(m["clocks"]["p0_mem_mhz"], 9751.0)
            self.assertAlmostEqual(m["clocks"]["p0_peak_gbps"], 936.1, delta=0.1)
            self.assertAlmostEqual(m["live_wall_us"], 200.0, places=6)
            self.assertAlmostEqual(m["host_gap_us"], 50.0, places=6)
            self.assertAlmostEqual(sum(m["wb_us"]), m["live_wall_us"], places=6)
            self.assertLess(m["residual_pct"], 1.0)

            # Verify L2/Micro (<4MB) separation and Eff_BW_wall
            self.assertEqual(m["wb_cnt"][mod.WB_IDX["vram_ge85"]], 1)
            self.assertEqual(m["wb_cnt"][mod.WB_IDX["vram_stall"]], 1)
            self.assertEqual(m["wb_cnt"][mod.WB_IDX["l2_micro"]], 1)
            self.assertEqual(m["wb_cnt"][mod.WB_IDX["compute_fa"]], 1)
            self.assertAlmostEqual(m["eff_bw_wall_gbps"], 71.5 * 1e3 / 200.0, places=3)

    def test_multistream_and_b_gt_1_no_negative_host_gap(self) -> None:
        mod = _load_renderer()
        # Two-stream overlap inside graph (sum_cal_us = 300 > tot_cal_us = 180) and B=4
        with tempfile.TemporaryDirectory() as td:
            gpath = Path(td) / "g_b4.json"
            gpath.write_text(json.dumps(_sample_gstep(batch_b=4, tot_cal_us=180.0, sum_cal_us=300.0)), encoding="utf-8")

            # Even if user passes high per-token tps (100 us/tok < 180 us/step):
            m = mod.load_model_data({"name": "TestB4", "gstep_json": str(gpath), "live_greedy_tps": 10000.0})
            self.assertGreaterEqual(m["host_gap_us"], 0.0)
            self.assertEqual(m["stream_overlap_us"], 120.0)
            self.assertAlmostEqual(sum(m["wb_us"]), m["live_wall_us"], places=6)
            self.assertLess(m["residual_pct"], 1.0)

    def test_extract_live_tps_llama_bench_json_and_render_cli(self) -> None:
        sample_stdout = '[{"n_prompt": 32, "n_gen": 0, "avg_ts": 2500.0}, {"n_prompt": 0, "n_gen": 40, "avg_ts": 312.45}]'
        self.assertAlmostEqual(_extract_live_tps(sample_stdout), 312.45, places=6)

        has_viz = (
            importlib.util.find_spec("matplotlib") is not None
            and importlib.util.find_spec("numpy") is not None
        )
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            gpath = tmp_path / "g_cli.json"
            gpath.write_text(json.dumps(_sample_gstep(batch_b=1, tot_cal_us=150.0, sum_cal_us=150.0)), encoding="utf-8")
            out_md = tmp_path / "out.md"
            out_png = tmp_path / "out.png"
            out_sum = tmp_path / "summary.json"
            cli_argv = [
                "step-audit", str(gpath),
                "--name", "CLI-Smoke",
                "--live-tps", "5000",
                "--out-md", str(out_md),
                "--out-summary-json", str(out_sum),
            ]
            if has_viz:
                cli_argv.extend(["--out-png", str(out_png)])
            rc = cli_main(cli_argv)
            self.assertEqual(rc, 0)
            md_txt = out_md.read_text(encoding="utf-8")
            self.assertNotIn("\u2013", md_txt)
            self.assertNotIn("\u2014", md_txt)
            self.assertIn("Eff_BW_wall", md_txt)
            if has_viz:
                self.assertTrue(out_png.exists())
            summary = json.loads(out_sum.read_text(encoding="utf-8"))
            self.assertEqual(summary["schema"], "orion_baustein_step_audit_v2")
            self.assertLess(summary["models"][0]["conservation"]["residual_pct"], 1.0)
            # Verify legacy run_step_audit positional/keyword compatibility
            res = run_step_audit(
                str(gpath),
                out_md=str(out_md),
                out_png=str(out_png) if has_viz else None,
                model_name="Compat",
                live_tps=5000.0,
            )
            self.assertEqual(res["mode"], "render_only")

    def test_strided_set_rows_clamped_to_l2_micro(self) -> None:
        mod = _load_renderer()
        with tempfile.TemporaryDirectory() as td:
            g = _sample_gstep(batch_b=4, tot_cal_us=153.0, sum_cal_us=153.0)
            g["steps"].append({
                "idx": 4, "layer": -1, "op_type": "SET_ROWS", "op_name": "cache_ple_r_l1 (view)",
                "w_name": "", "w_type": "-", "w_shape": [0, 0, 0], "n_fused": 1, "is_colbound": 0,
                "bytes_r": 425_996, "bytes_w": 9_663_676_416, "bytes_phys": 9_664_102_412,
                "raw_us": 3.75, "cal_us": 3.0,
            })
            gpath = Path(td) / "g_sr.json"
            gpath.write_text(json.dumps(g), encoding="utf-8")
            m = mod.load_model_data({"name": "StridedSR", "gstep_json": str(gpath), "live_step_wall_us": 153.0})
            self.assertLess(m["tot_phys_mb"], 80.0)
            self.assertEqual(m["wb_cnt"][mod.WB_IDX["l2_micro"]], 2)

    def test_moe_b4_wire_mb_consistent_across_tables(self) -> None:
        mod = _load_renderer()
        with tempfile.TemporaryDirectory() as td:
            g = {
                "gpu_name": "NVIDIA GeForce RTX 3090",
                "sm_count": 82,
                "mem_clock_mhz": 9751.0,
                "live_mem_mhz": 9501.0,
                "bus_bits": 384,
                "bus_peak_gbps": 936.1,
                "measured_ro_stream_gbps": 870.9,
                "n_nodes": 1,
                "batch_B": 4,
                "graph_sig": "moe4",
                "n_steps": 1,
                "n_meas": 20,
                "stamp_overhead_us": 0.75,
                "wall_span_us": 100.75,
                "tot_raw_us": 100.75,
                "sum_cal_us": 100.0,
                "tot_cal_us": 100.0,
                "steps": [
                    {
                        "idx": 0, "layer": 0, "op_type": "MUL_MAT_ID", "op_name": "ffn_moe-0",
                        "w_name": "blk.0.ffn_up_exps.weight", "w_type": "q4_K", "w_shape": [512, 2048, 256],
                        "n_fused": 1, "is_colbound": 0,
                        "bytes_r": 100_000_000, "bytes_w": 100_000, "bytes_phys": 100_100_000,
                        "raw_us": 100.75, "cal_us": 100.0,
                    }
                ],
            }
            gpath = Path(td) / "g_moe4.json"
            gpath.write_text(json.dumps(g), encoding="utf-8")
            m = mod.load_model_data({"name": "MoEB4", "gstep_json": str(gpath), "live_step_wall_us": 100.0})
            summary = mod.build_summary_dict([m])
            sm = summary["models"][0]
            self.assertGreater(sm["tot_logical_mb"], sm["tot_phys_mb"])
            self.assertAlmostEqual(sum(m["wb_mb"]), m["tot_phys_mb"], places=6)
            self.assertLessEqual(m["steps"][0]["phys_gbps"], 960.1 * 1.01)
            if summary["ranked_gaps_unfiltered"]:
                rg = summary["ranked_gaps_unfiltered"][0]
                self.assertLessEqual(rg["step_gbps"], 960.1 * 1.01)
                self.assertAlmostEqual(rg["phys_mb_per_step"], sm["tot_phys_mb"], delta=0.05)


if __name__ == "__main__":
    unittest.main()
