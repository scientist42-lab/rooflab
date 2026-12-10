"""Offline pure-CPU unit tests for rooflab.trace_audit and `rooflab trace-audit`.

100% self-contained synthetic fixtures (zero external trace files, zero GPU,
zero numpy, zero em/en-dashes).
"""

from __future__ import annotations

import io
import json
import math
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

from rooflab.cli import main as cli_main
from rooflab.trace_audit import (
    TRACE_AUDIT_SCHEMA_VERSION,
    audit_trace_file,
    audit_trace_records,
    render_trace_audit_ascii,
    trace_audit_to_json,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_step_records(
    token_idx: int,
    t0_us: float,
    *,
    n_hc_repeats: int = 4,
    cold_extra_us: float = 0.0,
    extra_warmup_op: bool = False,
    gap_us: float = 6.0,
    lead_host_us: float = 200.0,
    meta_wall_us: float | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Build deterministic synthetic JSONL trace records for one decode token."""
    recs: list[dict[str, Any]] = []
    op_idx = token_idx * 1000

    # Sparse table CPU_SPLIT (11.87 GB PLE view -> must be clamped, not inflated)
    recs.append(
        {
            "op_idx": op_idx,
            "op_name": "cpu_split_0:node_0",
            "op_type": "CPU_SPLIT",
            "backend": "CPU",
            "host_start_us": t0_us,
            "host_end_us": t0_us + 80.0 + cold_extra_us,
            "gpu_start_us": None,
            "gpu_end_us": None,
            "bytes_read": 11_869_892_676,
            "bytes_written": 16_384,
            "layer_id": -1,
            "stream_id": 0,
            "token_idx": token_idx,
            "split_id": 0,
        }
    )
    op_idx += 1

    meta_rec: dict[str, Any] = {
        "record_type": "meta",
        "phase": "copy_inp",
        "host_start_us": t0_us + 85.0 + cold_extra_us,
        "host_end_us": t0_us + 95.0 + cold_extra_us,
        "split_id": 1,
        "token_idx": token_idx,
    }
    if meta_wall_us is not None:
        meta_rec["wall_us"] = meta_wall_us
    recs.append(meta_rec)

    cur_g = t0_us + lead_host_us + cold_extra_us

    def _emit_gpu(
        name: str,
        op_type: str,
        dur_us: float,
        br: int,
        bw: int,
        layer_id: int = 0,
        stream_id: int = 0,
        add_gap: bool = True,
    ) -> None:
        nonlocal op_idx, cur_g
        if add_gap and recs and recs[-1].get("backend") == "CUDA0":
            cur_g += gap_us
        g_s = cur_g
        g_e = g_s + dur_us
        recs.append(
            {
                "op_idx": op_idx,
                "op_name": name,
                "op_type": op_type,
                "backend": "CUDA0",
                "host_start_us": max(t0_us + 100.0, g_s - 20.0),
                "host_end_us": max(t0_us + 105.0, g_s - 15.0),
                "gpu_start_us": g_s,
                "gpu_end_us": g_e,
                "bytes_read": br,
                "bytes_written": bw,
                "layer_id": layer_id,
                "stream_id": stream_id,
                "token_idx": token_idx,
                "split_id": 1,
            }
        )
        op_idx += 1
        cur_g = g_e

    if extra_warmup_op:
        _emit_gpu("warmup_init", "FILL", 500.0, 4096, 4096, layer_id=-1)

    # Repeating dark-microsecond Hyper-Connection + GDN chain
    for layer_i in range(n_hc_repeats):
        _emit_gpu(f"hc_norm-{layer_i}", "FUSED:RMS_NORM->MUL", 10.0, 65_536, 32_768, layer_id=layer_i)
        _emit_gpu(f"hc_down-{layer_i}", "MUL_MAT", 18.0, 2_200_000, 1_040, layer_id=layer_i)
        _emit_gpu(f"hc_scale-{layer_i}", "SCALE", 8.0, 1_040, 1_040, layer_id=layer_i)
        _emit_gpu(f"hc_unary-{layer_i}", "UNARY", 8.0, 1_024, 1_024, layer_id=layer_i)
        _emit_gpu(f"hc_up-{layer_i}", "MUL_MAT", 18.0, 1_700_000, 32_768, layer_id=layer_i)
        _emit_gpu(f"hc_mix-{layer_i}", "DSV4_HC_PRE", 9.0, 65_536, 8_192, layer_id=layer_i)
        _emit_gpu(
            f"cache_s_l{layer_i}",
            "FUSED:GATED_DELTA_NET->CPY",
            14.0,
            4_194_304,
            2_097_152,
            layer_id=layer_i,
        )

    # One saturated LM-head projection (~800 GB/s: 400 MB in 500 us)
    _emit_gpu("result_output", "MUL_MAT", 500.0, 400_000_000, 1_000_000, layer_id=-1)
    return (recs, cur_g)


class TestTraceAuditConservation(unittest.TestCase):
    def test_steady_state_conservation_valleys_and_fusion_ranking(self) -> None:
        all_recs: list[dict[str, Any]] = []
        # Token 0: cold warmup (slow + extra op); Tokens 1..3: steady-state decode
        r0, e0 = _make_synthetic_step_records(0, 1000.0, cold_extra_us=1500.0, extra_warmup_op=True)
        all_recs.extend(r0)
        t_cur = e0 + 300.0
        for tok in (1, 2, 3):
            rt, et = _make_synthetic_step_records(tok, t_cur)
            all_recs.extend(rt)
            t_cur = et + 250.0  # 250 us inter-token host tail

        rep = audit_trace_records(all_recs, stream_gbps=800.0, target_util=0.92, source_label="synth.jsonl")
        self.assertEqual(rep["schema_version"], TRACE_AUDIT_SCHEMA_VERSION)
        self.assertEqual(rep["tokens_total"], 4)
        self.assertEqual(rep["tokens_skipped_warmup"], [0])
        self.assertEqual(rep["tokens_analyzed"], [1, 2, 3])

        con = rep["conservation"]
        bar_sum = (
            con["T_weights_roof"]
            + con["T_kv_state_roof"]
            + con["T_kernel_bw_gap"]
            + con["T_launch_tax"]
            + con["T_host_sync"]
        )
        self.assertAlmostEqual(bar_sum, con["T_wall_us"], places=2)
        self.assertLess(con["residual_pct"], 1.0)
        self.assertFalse(con["residual_warning"])
        self.assertFalse(con["conservation_violation"])
        self.assertEqual(con["status"], "PASS")
        self.assertAlmostEqual(con["T_host_sync"], 200.0, places=2)
        # 29 GPU ops -> 28 inter-op gaps * 6.0 us = 168.0 us launch tax
        self.assertAlmostEqual(con["T_launch_tax"], 28.0 * 6.0, places=2)
        self.assertGreater(con["T_weights_roof"], 500.0)
        self.assertGreater(con["T_kv_state_roof"], 25.0)
        self.assertGreater(con["T_kernel_bw_gap"], 200.0)

        # Sparse 11.87 GB CPU_SPLIT must be clamped so traffic stays near ~441 MB/tok
        val = rep["valleys"]
        self.assertLess(val["aggregate_traffic_mb_per_tok"], 500.0)
        self.assertGreater(val["aggregate_traffic_mb_per_tok"], 400.0)
        self.assertGreater(val["pct_below_75_stream"], 50.0)
        self.assertGreater(val["pct_below_10_stream"], 25.0)
        self.assertGreater(val["pct_saturated_ge_75_stream"], 35.0)
        self.assertAlmostEqual(
            val["pct_below_75_stream"] + val["pct_saturated_ge_75_stream"],
            100.0,
            places=1,
        )
        self.assertGreater(val["recoverable_us_per_tok_at_target"], 500.0)
        self.assertEqual(rep["verdict"], "VALLEY_DOMINATED")
        self.assertFalse(rep["saturation_claim_allowed"])

        # Inter-token cadence (ITL) + inter-token host tail = 250.0 us
        itl = rep["itl_ms"]
        self.assertIsNotNone(itl)
        self.assertEqual(itl["n_intervals"], 2)
        self.assertAlmostEqual(itl["mean_inter_token_host_tail_us"], 250.0, places=2)

        # Fusion ranking surfaces HC chains with exact count=4 and launches eliminated=8 (3-op)
        seqs = rep["top_fusion_sequences"]
        self.assertTrue(len(seqs) > 0)
        seq_names = [s["sequence"] for s in seqs]
        self.assertTrue(
            any("SCALE -> UNARY -> MUL_MAT" in s for s in seq_names),
            msg=f"Expected HC chain in top fusion sequences, got: {seq_names}",
        )
        hc_seq = next(s for s in seqs if s["sequence"] == "SCALE -> UNARY -> MUL_MAT")
        self.assertEqual(hc_seq["count_per_tok"], 4.0)
        self.assertEqual(hc_seq["launches_eliminated_per_tok"], 8.0)

        # Op categories cover MUL_MAT, UNARY, SCALE, DSV4_HC_PRE, and GDN
        cat_names = [c["op_type"] for c in rep["top_op_categories"]]
        self.assertIn("MUL_MAT", cat_names)
        self.assertIn("UNARY", cat_names)
        self.assertIn("DSV4_HC_PRE", cat_names)

        # Subsystem rollup includes Hyper-Connection and GDN/SSM State
        sub_names = [s["subsystem"] for s in rep["subsystem_summary"]]
        self.assertIn("Hyper-Connection", sub_names)
        self.assertIn("GDN/SSM State", sub_names)

    def test_residual_warning_threshold_and_strict_cli_exit(self) -> None:
        recs, end_us = _make_synthetic_step_records(0, 1000.0, n_hc_repeats=2)
        base_span = end_us - 1000.0

        # Case 1: 0.5% residual (< 1.0%) -> PASS, --strict returns 0
        wall_ok = base_span / (1.0 - 0.005)
        rep_ok = audit_trace_records(recs, stream_gbps=800.0, wall_us=wall_ok, warmup=0)
        self.assertLess(rep_ok["conservation"]["residual_pct"], 1.0)
        self.assertFalse(rep_ok["conservation"]["residual_warning"])
        self.assertEqual(rep_ok["conservation"]["status"], "PASS")

        # Case 2: Exact 1.0% residual (>= 1.0%) -> VIOLATION
        wall_edge = base_span / 0.99
        rep_edge = audit_trace_records(recs, stream_gbps=800.0, wall_us=wall_edge, warmup=0)
        self.assertGreaterEqual(rep_edge["conservation"]["residual_pct"], 1.0)
        self.assertTrue(rep_edge["conservation"]["residual_warning"])
        self.assertTrue(rep_edge["conservation"]["conservation_violation"])
        self.assertEqual(rep_edge["conservation"]["status"], "VIOLATION")
        self.assertEqual(rep_edge["verdict"], "CONSERVATION_VIOLATION")
        self.assertFalse(rep_edge["saturation_claim_allowed"])

        # Case 3: Meta record self-declaring larger wall_us triggers automatic violation
        recs_meta, _ = _make_synthetic_step_records(0, 1000.0, n_hc_repeats=2, meta_wall_us=base_span * 1.2)
        rep_meta = audit_trace_records(recs_meta, stream_gbps=800.0, warmup=0)
        self.assertTrue(rep_meta["conservation"]["residual_warning"])
        self.assertGreater(rep_meta["conservation"]["residual_pct"], 15.0)

        # CLI --strict exit codes (0 on pass, 2 on violation) + strict finite JSON + ASCII <= 78 cols
        with tempfile.TemporaryDirectory(prefix="rooflab_trace_audit_") as td:
            tr_path = Path(td) / "trace.jsonl"
            out_path = Path(td) / "audit.json"
            tr_path.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

            buf_ok = io.StringIO()
            with redirect_stdout(buf_ok):
                rc_ok = cli_main([
                    "trace-audit",
                    str(tr_path),
                    "--stream-gbps",
                    "800",
                    "--strict",
                    "--out",
                    str(out_path),
                ])
            self.assertEqual(rc_ok, 0)
            ascii_txt = buf_ok.getvalue()
            self.assertIn("ROOFLAB DARK-MICROSECOND CONSERVATION AUDIT", ascii_txt)
            self.assertIn("[PASS <1.0%]", ascii_txt)
            self.assertNotIn("\u2014", ascii_txt)
            self.assertNotIn("\u2013", ascii_txt)
            for line in ascii_txt.splitlines():
                self.assertLessEqual(len(line), 78)
                self.assertTrue(all(ord(ch) < 128 for ch in line))
            saved = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["conservation"]["status"], "PASS")

            buf_fail = io.StringIO()
            with redirect_stdout(buf_fail):
                rc_fail = cli_main([
                    "trace-audit",
                    str(tr_path),
                    "--stream-gbps",
                    "800",
                    "--wall-us",
                    f"{base_span * 1.15:.2f}",
                    "--strict",
                    "--json",
                ])
            self.assertEqual(rc_fail, 2)
            parsed = json.loads(buf_fail.getvalue())
            self.assertTrue(parsed["conservation"]["residual_warning"])
            self.assertEqual(parsed["verdict"], "CONSERVATION_VIOLATION")

            # Verify audit_trace_file + trace_audit_to_json strict finite serialization
            frep = audit_trace_file(tr_path, stream_gbps=800.0)
            js_txt = trace_audit_to_json(frep)
            self.assertNotIn("NaN", js_txt)
            self.assertNotIn("Infinity", js_txt)
            reloaded = json.loads(js_txt)
            self.assertTrue(math.isfinite(reloaded["conservation"]["T_wall_us"]))

    def test_saturated_verdict_l2_super_stream_and_multistream_overlap(self) -> None:
        # 1. Saturated trace (>90% STREAM, tiny host/launch overhead) + L2 super-stream hit
        sat_recs = [
            {
                "op_idx": 0,
                "op_name": "gemv_0",
                "op_type": "MUL_MAT",
                "backend": "CUDA0",
                "host_start_us": 100.0,
                "host_end_us": 102.0,
                "gpu_start_us": 105.0,
                "gpu_end_us": 605.0,
                "bytes_read": 410_000_000,  # 820 GB/s > 800 GB/s STREAM (L2/boost hit)
                "bytes_written": 0,
                "layer_id": 0,
                "stream_id": 0,
                "token_idx": 0,
            },
            {
                "op_idx": 1,
                "op_name": "gemv_1",
                "op_type": "MUL_MAT",
                "backend": "CUDA0",
                "host_start_us": 103.0,
                "host_end_us": 104.0,
                "gpu_start_us": 607.0,
                "gpu_end_us": 1107.0,
                "bytes_read": 370_000_000,  # 740 GB/s (92.5% STREAM)
                "bytes_written": 0,
                "layer_id": 1,
                "stream_id": 0,
                "token_idx": 0,
            },
        ]
        rep_sat = audit_trace_records(sat_recs, stream_gbps=800.0, warmup=0)
        self.assertEqual(rep_sat["verdict"], "TIME_RESOLVED_SATURATED")
        self.assertTrue(rep_sat["saturation_claim_allowed"])
        self.assertFalse(rep_sat["conservation"]["residual_warning"])
        self.assertGreater(rep_sat["conservation"]["l2_super_stream_saved_us"], 0.0)
        self.assertGreaterEqual(rep_sat["conservation"]["T_kernel_bw_gap"], 0.0)

        # 2. Overlapping dual-stream GPU ops must still conserve T_wall_us exactly
        ovl_recs = [
            {
                "op_idx": 0,
                "op_name": "stream0_mm",
                "op_type": "MUL_MAT",
                "backend": "CUDA0",
                "host_start_us": 0.0,
                "host_end_us": 5.0,
                "gpu_start_us": 10.0,
                "gpu_end_us": 110.0,
                "bytes_read": 40_000_000,
                "bytes_written": 0,
                "layer_id": 0,
                "stream_id": 0,
                "token_idx": 0,
            },
            {
                "op_idx": 1,
                "op_name": "stream1_mm",
                "op_type": "MUL_MAT",
                "backend": "CUDA0",
                "host_start_us": 2.0,
                "host_end_us": 6.0,
                "gpu_start_us": 60.0,
                "gpu_end_us": 160.0,
                "bytes_read": 40_000_000,
                "bytes_written": 0,
                "layer_id": 0,
                "stream_id": 1,
                "token_idx": 0,
            },
        ]
        rep_ovl = audit_trace_records(ovl_recs, stream_gbps=800.0, warmup=0)
        self.assertAlmostEqual(rep_ovl["conservation"]["T_wall_us"], 160.0, places=2)
        self.assertLess(rep_ovl["conservation"]["residual_pct"], 0.01)
        self.assertFalse(rep_ovl["conservation"]["residual_warning"])

    def test_zero_numpy_subprocess_and_source_hygiene(self) -> None:
        code = (
            "import sys; sys.modules['numpy'] = None; "
            "from rooflab import audit_trace_records, render_trace_audit_ascii, trace_audit_to_json; "
            "r = audit_trace_records([{'op_idx':0,'op_name':'mm','op_type':'MUL_MAT','backend':'CUDA0',"
            "'host_start_us':0.0,'host_end_us':1.0,'gpu_start_us':2.0,'gpu_end_us':102.0,"
            "'bytes_read':40000000,'bytes_written':0,'token_idx':0}], stream_gbps=800.0); "
            "assert r['conservation']['status'] == 'PASS'; "
            "assert 'ROOFLAB DARK-MICROSECOND' in render_trace_audit_ascii(r); "
            "assert 'T_wall_us' in trace_audit_to_json(r)"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

        brand_token = "".join(("o", "r", "i", "o", "n"))
        for rel in ("rooflab/trace_audit.py", "tests/test_trace_audit.py"):
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("\u2014", txt, msg=f"Em-dash found in {rel}")
            self.assertNotIn("\u2013", txt, msg=f"En-dash found in {rel}")
            self.assertNotIn(brand_token, txt.lower(), msg=f"Internal brand name found in {rel}")


if __name__ == "__main__":
    unittest.main()
