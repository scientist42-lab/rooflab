"""Unit tests for Law 1 Zero-Sync Causal Trace Parser (`rooflab.bubble_trace`)."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from rooflab.bubble_trace import (
    BUBBLE_CLASSES,
    TRACE_BYTES_UNDERREPORT_RATIO,
    analyze_trace,
    bubble_report_to_ascii,
    bubble_report_to_dict,
    check_trace_bytes_integrity,
    count_loop_passes,
    effective_sparse_op_bytes,
    infer_eval_batch_size,
    infer_session_sp0_unit_bytes,
    is_sparse_table_op,
    load_trace_jsonl,
    parse_trace_records,
    segment_loop_passes,
)
from rooflab.cli import main as cli_main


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

    def test_v3_looplm_pass_segmentation_and_virtual_layer_stability(self) -> None:
        # 3-pass LoopLM: physical GPU MUL_MAT_ID layers 6..9 repeat 3x while virtual ADD/CPU_SPLIT use 6..9, 24..27, 36..39
        records = []
        op_i = 0
        sp_i = 1
        t = 0.0
        for p_idx, virt_base in enumerate((6, 24, 36)):
            for offset in range(4):
                phys_l = 6 + offset
                virt_l = virt_base + offset
                records.append({
                    "op_idx": op_i, "op_name": f"ffn_moe_gate-{phys_l}", "op_type": "MUL_MAT_ID",
                    "backend": "CUDA0", "host_start_us": t, "host_end_us": t + 5.0,
                    "gpu_start_us": t, "gpu_end_us": t + 100.0, "bytes_read": 20_000_000,
                    "bytes_written": 32768, "layer_id": phys_l, "split_id": sp_i, "token_idx": 0,
                })
                op_i += 1
                records.append({
                    "op_idx": op_i, "op_name": f"cpu_split_{sp_i + 1}:node_{op_i}", "op_type": "CPU_SPLIT",
                    "backend": "CPU", "host_start_us": t + 100.0, "host_end_us": t + 250.0,
                    "bytes_read": 20_000_000, "bytes_written": 32768, "layer_id": virt_l,
                    "split_id": sp_i + 1, "token_idx": 0,
                })
                op_i += 1
                records.append({
                    "op_idx": op_i, "op_name": f"ffn_out-{virt_l}", "op_type": "ADD",
                    "backend": "CUDA0", "host_start_us": t + 250.0, "host_end_us": t + 255.0,
                    "gpu_start_us": t + 250.0, "gpu_end_us": t + 260.0, "bytes_read": 32768,
                    "bytes_written": 32768, "layer_id": virt_l, "split_id": sp_i + 2, "token_idx": 0,
                })
                op_i += 1
                sp_i += 3
                t += 265.0
        evs = parse_trace_records(records)
        seg = segment_loop_passes(evs)
        self.assertEqual(count_loop_passes(seg), 3)
        # Verify each pass tags both GPU MUL_MAT_ID and its paired CPU_SPLIT identically
        mmid_passes = [e.loop_pass_idx for e in seg if e.op_type == "MUL_MAT_ID"]
        cpu_passes = [e.loop_pass_idx for e in seg if e.op_type == "CPU_SPLIT"]
        self.assertEqual(mmid_passes, [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
        self.assertEqual(cpu_passes, [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])

        # Non-looped monotonic trace stays single pass
        mono = segment_loop_passes(parse_trace_records(records[:12]))
        self.assertEqual(count_loop_passes(mono), 1)

    def test_v3_sparse_table_op_filter_and_batch_size_inference(self) -> None:
        recs = [
            # Sparse PLE split 0 (1548 MB table read, 167936 B gathered for B=4)
            {"op_idx": 0, "op_name": "cpu_split_0:inp_per_layer_selected", "op_type": "CPU_SPLIT", "backend": "CPU",
             "host_start_us": 0.0, "host_end_us": 80.0, "bytes_read": 1_548_000_000, "bytes_written": 167936,
             "layer_id": -1, "split_id": 0, "token_idx": 1},
            # Sparse GPU SET_ROWS KV view (268 MB buffer logged)
            {"op_idx": 1, "op_name": "k_cache_set-0", "op_type": "SET_ROWS", "backend": "CUDA0",
             "host_start_us": 80.0, "host_end_us": 85.0, "gpu_start_us": 80.0, "gpu_end_us": 92.0,
             "bytes_read": 268_435_456, "bytes_written": 268_435_456, "layer_id": 0, "split_id": 1, "token_idx": 1},
            # Sparse CPU global-KV view (571 MB rd / 570 MB wr -> wr >= 0.75 * rd)
            {"op_idx": 2, "op_name": "cpu_split_17:node_900", "op_type": "CPU_SPLIT", "backend": "CPU",
             "host_start_us": 92.0, "host_end_us": 130.0, "bytes_read": 571_300_000, "bytes_written": 570_500_000,
             "layer_id": 5, "split_id": 17, "token_idx": 1},
            # Real GPU MUL_MAT and real MoE CPU_SPLIT must NOT be filtered
            {"op_idx": 3, "op_name": "blk.0.attn_q", "op_type": "MUL_MAT", "backend": "CUDA0",
             "host_start_us": 130.0, "host_end_us": 135.0, "gpu_start_us": 130.0, "gpu_end_us": 500.0,
             "bytes_read": 160_000_000, "bytes_written": 32768, "layer_id": 0, "split_id": 18, "token_idx": 1},
            {"op_idx": 4, "op_name": "cpu_split_19:node_910", "op_type": "CPU_SPLIT", "backend": "CPU",
             "host_start_us": 500.0, "host_end_us": 2000.0, "bytes_read": 58_984_064, "bytes_written": 950400,
             "layer_id": 0, "split_id": 19, "token_idx": 1},
        ]
        evs = parse_trace_records(recs)
        self.assertTrue(is_sparse_table_op(evs[0]))
        self.assertTrue(is_sparse_table_op(evs[1]))
        self.assertTrue(is_sparse_table_op(evs[2]))
        self.assertFalse(is_sparse_table_op(evs[3]))
        self.assertFalse(is_sparse_table_op(evs[4]))
        er0, ew0 = effective_sparse_op_bytes(evs[0], batch_size=4)
        self.assertLess(er0, 1_000_000.0)
        self.assertEqual(ew0, 167936.0)
        er1, ew1 = effective_sparse_op_bytes(evs[1], batch_size=4)
        self.assertEqual(er1, 16384.0 * 4)
        self.assertEqual(ew1, 16384.0 * 4)

        # PLE batch size inference across B=1 (41984 B), B=4 (167936 B), B=13 (545792 B)
        ev_map = {
            0: parse_trace_records([{**recs[0], "token_idx": 0, "bytes_written": 41984}]),
            1: evs,
            2: parse_trace_records([{**recs[0], "token_idx": 2, "bytes_written": 545792}]),
        }
        unit = infer_session_sp0_unit_bytes(ev_map, [0, 1, 2])
        self.assertEqual(unit, 41984)
        self.assertEqual(infer_eval_batch_size(ev_map[0], unit_sp0_bytes=unit), 1)
        self.assertEqual(infer_eval_batch_size(ev_map[1], unit_sp0_bytes=unit), 4)
        self.assertEqual(infer_eval_batch_size(ev_map[2], unit_sp0_bytes=unit), 13)

    def test_trace_bytes_vs_fit_active_bytes_integrity_guard(self) -> None:
        # 1. Wave 4D super-fusion under-counting case: 1.56 GB logged vs 1.70 GB static fit -> ratio ~0.9176 < 0.95
        c_warn = check_trace_bytes_integrity(1_560_000_000, 1_700_000_000)
        self.assertTrue(c_warn["checked"])
        self.assertTrue(c_warn["trace_bytes_underreport_warning"])
        self.assertEqual(c_warn["status"], "UNDERREPORT_WARNING")
        self.assertAlmostEqual(c_warn["trace_to_fit_bytes_ratio"], 1.56 / 1.70, places=4)
        self.assertIn("under-counting", str(c_warn["warning_detail"]))

        # 2. Clean trace >= 0.95x fit_active_bytes (1.72 GB vs 1.70 GB) -> no warning
        c_ok = check_trace_bytes_integrity(1_720_000_000, 1_700_000_000)
        self.assertTrue(c_ok["checked"])
        self.assertFalse(c_ok["trace_bytes_underreport_warning"])
        self.assertEqual(c_ok["status"], "OK")
        self.assertAlmostEqual(c_ok["trace_to_fit_bytes_ratio"], 1.72 / 1.70, places=4)

        # 3. Exact 0.95 boundary vs just below 0.95
        c_exact = check_trace_bytes_integrity(TRACE_BYTES_UNDERREPORT_RATIO * 1_700_000_000, 1_700_000_000)
        self.assertFalse(c_exact["trace_bytes_underreport_warning"])
        c_below = check_trace_bytes_integrity(0.949 * 1_700_000_000, 1_700_000_000)
        self.assertTrue(c_below["trace_bytes_underreport_warning"])

        # 4. Missing inputs -> NOT_CHECKED, no false warning
        c_none = check_trace_bytes_integrity(1_560_000_000, None)
        self.assertFalse(c_none["checked"])
        self.assertFalse(c_none["trace_bytes_underreport_warning"])
        self.assertIsNone(c_none["trace_to_fit_bytes_ratio"])

        # 5. End-to-end analyze_trace + sparse GET_ROWS must not mask fused under-count + CLI + ASCII <= 74 cols
        recs = [
            {"op_idx": 0, "op_name": "inp_embd", "op_type": "GET_ROWS", "backend": "CPU",
             "host_start_us": 0.0, "host_end_us": 20.0, "bytes_read": 1_500_000_000, "bytes_written": 8192, "layer_id": -1},
            {"op_idx": 1, "op_name": "fused_qkvz_ab", "op_type": "MUL_MAT", "backend": "CUDA0",
             "host_start_us": 20.0, "host_end_us": 25.0, "gpu_start_us": 20.0, "gpu_end_us": 1800.0,
             "bytes_read": 1_559_983_616, "bytes_written": 32768, "layer_id": 0},
        ]
        rep = analyze_trace(parse_trace_records(recs), fit_active_bytes=1_700_000_000)
        self.assertTrue(rep.trace_bytes_underreport_warning)
        self.assertIsNotNone(rep.trace_to_fit_bytes_ratio)
        self.assertLess(float(rep.trace_to_fit_bytes_ratio or 1.0), 0.95)
        box = bubble_report_to_ascii(rep, max_width=74)
        self.assertIn("WARN trace=", box)
        for ln in box.splitlines():
            self.assertLessEqual(len(ln), 74)

        with tempfile.TemporaryDirectory() as td:
            tp = Path(td) / "wave4d_fused.jsonl"
            tp.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["bubble-trace", str(tp), "--fit-active-bytes", "1700000000", "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["trace_bytes_underreport_warning"])
            self.assertAlmostEqual(payload["trace_to_fit_bytes_ratio"], 0.9176, places=3)


if __name__ == "__main__":
    unittest.main()
