"""Unit tests for Law 1 Zero-Sync Causal Trace Parser (`orion_opt_lab.bubble_trace`)."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from orion_opt_lab.bubble_trace import (
    BUBBLE_CLASSES,
    analyze_trace,
    bubble_report_to_ascii,
    bubble_report_to_dict,
    load_trace_jsonl,
    parse_trace_records,
)
from orion_opt_lab.cli import main as cli_main


class TestBubbleTraceLaw1(unittest.TestCase):
    """Verify exact Law 1 wall-clock, resource-domain, and 7-class bubble conservation."""

    def test_serial_ping_pong_conservation_and_overlap_ceiling(self) -> None:
        # Realistic hybrid MoE ping-pong: GPU -> 200us sync -> CPU -> 150us sync -> GPU (30us launch gap)
        records = [
            {"op_idx": 0, "op_name": "blk.0.attn", "op_type": "FLASH_ATTN", "backend": "CUDA0",
             "host_start_us": 0.0, "host_end_us": 10.0, "gpu_start_us": 0.0, "gpu_end_us": 1000.0,
             "bytes_read": 4000000, "bytes_written": 32768, "layer_id": 0},
            {"op_idx": 1, "op_name": "blk.0.moe_cpu", "op_type": "MUL_MAT_ID", "backend": "CPU",
             "host_start_us": 1200.0, "host_end_us": 3200.0, "gpu_start_us": None, "gpu_end_us": None,
             "bytes_read": 32000000, "bytes_written": 32768, "layer_id": 0},
            {"op_idx": 2, "op_name": "blk.1.norm", "op_type": "RMS_NORM", "backend": "CUDA0",
             "host_start_us": 3340.0, "host_end_us": 3345.0, "gpu_start_us": 3350.0, "gpu_end_us": 3450.0,
             "bytes_read": 16384, "bytes_written": 16384, "layer_id": 1},
            {"op_idx": 3, "op_name": "blk.1.qkv", "op_type": "MUL_MAT", "backend": "CUDA0",
             "host_start_us": 3455.0, "host_end_us": 3460.0, "gpu_start_us": 3480.0, "gpu_end_us": 4480.0,
             "bytes_read": 8000000, "bytes_written": 32768, "layer_id": 1},
        ]
        rep = analyze_trace(parse_trace_records(records))
        self.assertAlmostEqual(rep.t_wall_us, 4480.0, places=3)
        self.assertLess(rep.resource_conservation_err_us, 1e-6)
        self.assertLess(rep.crit_conservation_err_us, 1e-6)
        self.assertAlmostEqual(rep.backend_busy_us["gpu"], 2100.0, places=3)
        self.assertAlmostEqual(rep.backend_busy_us["cpu"], 2000.0, places=3)
        self.assertAlmostEqual(rep.t_overlap_us, 0.0, places=3)
        self.assertAlmostEqual(rep.t_dead_us, 380.0, places=3)
        # 200 + 150 = 350 us cross-backend sync, 30 us intra-GPU launch gap
        self.assertAlmostEqual(rep.bubbles_us["B_sync"], 350.0, places=3)
        self.assertAlmostEqual(rep.bubbles_us["B_launch"], 30.0, places=3)
        self.assertAlmostEqual(rep.overlap_ceiling_us, 2100.0, places=3)
        self.assertGreater(rep.ideal_overlap_speedup, 2.0)

    def test_concurrent_gpu_cpu_overlap_conservation(self) -> None:
        # GPU hit experts [0..1500] overlapped with CPU miss experts [200..1700]
        records = [
            {"op_idx": 0, "op_name": "gpu_hits", "op_type": "MUL_MAT_ID", "backend": "CUDA0",
             "host_start_us": 0.0, "host_end_us": 15.0, "gpu_start_us": 0.0, "gpu_end_us": 1500.0, "layer_id": 0},
            {"op_idx": 1, "op_name": "cpu_misses", "op_type": "MUL_MAT_ID", "backend": "CPU",
             "host_start_us": 200.0, "host_end_us": 1700.0, "gpu_start_us": None, "gpu_end_us": None, "layer_id": 0},
            {"op_idx": 2, "op_name": "merge", "op_type": "ADD", "backend": "CUDA0",
             "host_start_us": 1710.0, "host_end_us": 1720.0, "gpu_start_us": 1720.0, "gpu_end_us": 1760.0,
             "deps": [0, 1], "layer_id": 0},
        ]
        rep = analyze_trace(parse_trace_records(records))
        self.assertAlmostEqual(rep.t_wall_us, 1760.0, places=3)
        self.assertAlmostEqual(rep.t_overlap_us, 1300.0, places=3)
        self.assertAlmostEqual(rep.t_dead_us, 20.0, places=3)
        self.assertLess(rep.resource_conservation_err_us, 1e-6)
        self.assertLess(rep.crit_conservation_err_us, 1e-6)
        self.assertEqual(set(rep.bubbles_us.keys()), set(BUBBLE_CLASSES))
        # Overlap already near ceiling -> speedup close to 1.14x
        self.assertLess(rep.ideal_overlap_speedup, 1.2)

    def test_jsonl_roundtrip_ascii_width_and_cli(self) -> None:
        recs = [
            {"record_type": "meta", "version": 2},
            {"op_idx": 0, "op_name": "qkv", "op_type": "MUL_MAT", "backend": "CUDA0",
             "host_start_us": 100.0, "host_end_us": 105.0, "gpu_start_us": 100.0, "gpu_end_us": 600.0, "layer_id": 0},
            {"op_idx": 1, "op_name": "dma_up", "op_type": "PCIE_UPLOAD", "backend": "DMA",
             "host_start_us": 650.0, "host_end_us": 950.0, "layer_id": 0},
        ]
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td) / "prof2.jsonl"
            tp.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
            ev = load_trace_jsonl(tp)
            self.assertEqual(len(ev), 2)
            rep = analyze_trace(ev)
            self.assertGreater(rep.bubbles_us["B_bus_cont"], 0.0)
            box = bubble_report_to_ascii(rep, max_width=74)
            self.assertNotIn("\u2014", box)
            self.assertNotIn("\u2013", box)
            for ln in box.splitlines():
                self.assertLessEqual(len(ln), 74)
            json.dumps(bubble_report_to_dict(rep))

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["bubble-trace", str(tp), "--json"])
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertAlmostEqual(parsed["t_wall_us"], 850.0, places=2)

    def test_multitoken_op_idx_reset_and_dma_device_timestamps(self) -> None:
        # Multi-token ORION_CUDA_PROFILE=2 trace where op_idx resets to 0..1 per token_idx,
        # and a DMA event whose host enqueue (5 us) differs from real Copy-Engine span (300 us).
        records = [
            {"op_idx": 0, "token_idx": 0, "op_name": "t0_gpu", "op_type": "MUL_MAT", "backend": "CUDA0",
             "host_start_us": 0.0, "host_end_us": 5.0, "gpu_start_us": 0.0, "gpu_end_us": 500.0, "layer_id": 0},
            {"op_idx": 1, "token_idx": 0, "op_name": "t0_dma", "op_type": "PCIE_UPLOAD", "backend": "DMA",
             "host_start_us": 500.0, "host_end_us": 505.0, "gpu_start_us": 500.0, "gpu_end_us": 800.0,
             "deps": [0], "layer_id": 0},
            {"op_idx": 0, "token_idx": 1, "op_name": "t1_gpu", "op_type": "MUL_MAT", "backend": "CUDA0",
             "host_start_us": 800.0, "host_end_us": 805.0, "gpu_start_us": 800.0, "gpu_end_us": 1300.0, "layer_id": 0},
            {"op_idx": 1, "token_idx": 1, "op_name": "t1_cpu", "op_type": "MUL_MAT_ID", "backend": "CPU",
             "host_start_us": 1300.0, "host_end_us": 1700.0, "gpu_start_us": None, "gpu_end_us": None,
             "deps": [0], "layer_id": 0},
        ]
        rep = analyze_trace(parse_trace_records(records))
        self.assertEqual(rep.critical_path_len, 4)
        self.assertAlmostEqual(rep.backend_busy_us["dma"], 300.0, places=3)
        self.assertAlmostEqual(rep.bubbles_us["B_unattr"], 0.0, places=3)
        self.assertAlmostEqual(rep.t_useful_crit_us, 1700.0, places=3)
        self.assertLess(rep.crit_conservation_err_us, 1e-6)
        self.assertLess(rep.resource_conservation_err_us, 1e-6)


if __name__ == "__main__":
    unittest.main()
