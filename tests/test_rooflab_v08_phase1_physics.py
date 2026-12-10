"""Unit tests for rooflab v0.8 Phase 1 Track 1 (Physics, Telemetry & Contract Guards)."""

from __future__ import annotations

import json
import struct
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from rooflab.api_bench import run_api_bench
from rooflab.contract_guard import validate_bench_contract, validate_real_gguf_export
from rooflab.fleet_audit import FleetGatePolicy, evaluate_fleet_entry
from rooflab.sensor_forensics import compute_tail_wave_efficiency
from rooflab.step_audit import (
    probe_supported_mem_clocks_nvidia_smi,
    run_step_audit,
    run_step_diff,
)
from rooflab.step_diff import diff_step_audits, render_step_diff_markdown


def _load_renderer():
    from rooflab import step_render

    return step_render


def _write_minimal_gguf(path: Path, quantized_by: str) -> None:
    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, 0, 1)  # version=3, n_tensors=0, n_kv=1
    buf += _pack_str("general.quantized_by")
    buf += struct.pack("<I", 8)  # GGUF_TYPE_STRING
    buf += _pack_str(quantized_by)
    path.write_bytes(bytes(buf))


class TestV08Phase1Track1PhysicsAndContracts(unittest.TestCase):
    def test_contract_guard_rejects_zero_tok_rollback_and_flags_cold_start(self) -> None:
        bad = validate_bench_contract(
            samples=[
                {"ok": True, "output_tokens": 528},
                {"ok": True, "output_tokens": 0},
            ],
            n_pages=2,
            complete_pages=1,
            vmswap_kb=128,
            log_text="[SPEC_RB_RECOVER] partial seq_rm failed; cannot re-prefill multimodal/embedding slot",
            parity={},
            require_parity=True,
            rep_timings_ms=[17.01, 9.46, 9.50, 9.48],
        )
        self.assertFalse(bad["passed"])
        self.assertTrue(bad["cold_start_warning"])
        joined = "\n".join(bad["blocking_failures"])
        self.assertIn("ZERO_OUTPUT_TOKENS", joined)
        self.assertIn("INCOMPLETE_PAGES", joined)
        self.assertIn("VMSWAP_NONZERO", joined)
        self.assertIn("LOG_ERROR_PATTERN", joined)
        self.assertIn("EMPTY_OR_UNMEASURED_PARITY_METRICS", joined)

        good = validate_bench_contract(
            samples=[{"ok": True, "output_tokens": 528}, {"ok": True, "output_tokens": 431}],
            vmswap_kb=0,
            parity={"kl_div": 0.0, "max_abs_logprob_diff": 0.0, "top1_agreement": 1.0},
            require_parity=True,
            rep_timings_ms=[9.46, 9.50, 9.48, 9.52],
        )
        self.assertTrue(good["passed"])
        self.assertEqual(good["status"], "PASS")
        self.assertFalse(good["cold_start_warning"])

    def test_validate_real_gguf_export_blocks_proxy_and_inherited_metadata(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            bad_gguf = Path(td) / "bad.gguf"
            _write_minimal_gguf(bad_gguf, "Unsloth")
            res_bad = validate_real_gguf_export(
                gguf_path=bad_gguf,
                is_bf16_proxy=True,
                quantized_eval_passed=False,
                biv_parity_matched=3,
                biv_parity_total=4,
            )
            self.assertFalse(res_bad["passed"])
            joined = "\n".join(res_bad["blocking_failures"])
            self.assertIn("BF16_PROXY_REJECTED", joined)
            self.assertIn("MISSING_REAL_QUANTIZED_EVAL", joined)
            self.assertIn("MISSING_OR_FAILED_BIV_PARITY", joined)
            self.assertIn("INVALID_GENERAL_QUANTIZED_BY", joined)

            good_gguf = Path(td) / "good.gguf"
            _write_minimal_gguf(good_gguf, "Orion-QATOpt")
            res_good = validate_real_gguf_export(
                gguf_path=good_gguf,
                is_bf16_proxy=False,
                quantized_eval_passed=True,
                biv_parity_matched=4,
                biv_parity_total=4,
                expected_quantized_by="Orion-QATOpt",
            )
            self.assertTrue(res_good["passed"])
            self.assertEqual(res_good["general_quantized_by"], "Orion-QATOpt")

    def test_step_diff_catches_b8_to_b16_fusion_dropoff_and_bw_cliff(self) -> None:
        import tempfile

        steps_a = [
            {
                "idx": i,
                "layer": i,
                "op_type": "FUSED:MUL_MAT->MUL_MAT",
                "op_name": f"ffn_up-{i}",
                "w_name": f"blk.{i}.ffn_up.weight",
                "w_type": "q4_0",
                "w_shape": [2560, 9728, 1],
                "n_fused": 2,
                "bytes_phys": 28_733_440,
                "cal_us": 38.94,
            }
            for i in range(5)
        ]
        steps_b = []
        for i in range(5):
            steps_b.append(
                {
                    "idx": 2 * i,
                    "layer": i,
                    "op_type": "MUL_MAT",
                    "op_name": f"node_{10 + 2*i}",
                    "w_name": f"blk.{i}.ffn_up.weight",
                    "w_type": "q4_0",
                    "w_shape": [2560, 9728, 1],
                    "n_fused": 1,
                    "bytes_phys": 14_800_000,
                    "cal_us": 33.25,
                }
            )
            steps_b.append(
                {
                    "idx": 2 * i + 1,
                    "layer": i,
                    "op_type": "MUL_MAT",
                    "op_name": f"node_{11 + 2*i}",
                    "w_name": f"blk.{i}.ffn_up.weight",
                    "w_type": "q4_0",
                    "w_shape": [2560, 9728, 1],
                    "n_fused": 1,
                    "bytes_phys": 14_800_000,
                    "cal_us": 33.25,
                }
            )

        with tempfile.TemporaryDirectory() as td:
            pa = Path(td) / "b8.json"
            pb = Path(td) / "b16.json"
            out_md = Path(td) / "diff.md"
            pa.write_text(json.dumps({"batch_B": 8, "steps": steps_a}), encoding="utf-8")
            pb.write_text(json.dumps({"batch_B": 16, "steps": steps_b}), encoding="utf-8")

            diff = run_step_diff(str(pa), str(pb), out_md=str(out_md), label_a="B8", label_b="B16")
            self.assertFalse(diff["passed"])
            self.assertTrue(diff["has_fusion_dropoff"])
            self.assertTrue(diff["has_bw_cliff"])
            self.assertTrue(diff["has_regression"])
            alert0 = diff["alerts"][0]
            self.assertEqual(alert0["calls_a"], 5)
            self.assertEqual(alert0["calls_b"], 10)
            self.assertIn("FUSION_DROPOFF", alert0["flags"])
            self.assertIn("CALL_MULTIPLICATION", alert0["flags"])
            self.assertIn("BW_CLIFF", alert0["flags"])

            md = out_md.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", md)
            self.assertNotIn("\u2013", md)
            self.assertIn("FUSION_DROPOFF", md)

    def test_supported_clocks_no_10001_no_warmup_and_cold_small_weights_are_dram(self) -> None:
        import tempfile

        fake_smi = "Attached GPUs : 1\n    Supported Clocks\n        Memory : 9751 MHz\n        Memory : 9501 MHz\n"
        with mock.patch("subprocess.run", return_value=SimpleNamespace(returncode=0, stdout=fake_smi)):
            clks = probe_supported_mem_clocks_nvidia_smi("1")
        self.assertEqual(clks, [9751.0, 9501.0])

        mod = _load_renderer()
        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "g_small_wt.json"
            gp.write_text(
                json.dumps(
                    {
                        "gpu_name": "NVIDIA GeForce RTX 3090",
                        "sm_count": 82,
                        "mem_clock_mhz": 9501.0,
                        "live_mem_mhz": 9501.0,
                        "supported_mem_clocks_mhz": [9751.0, 9501.0],
                        "bus_bits": 384,
                        "bus_peak_gbps": 912.1,
                        "measured_ro_stream_gbps": 893.0,
                        "batch_B": 8,
                        "tot_cal_us": 20.0,
                        "sum_cal_us": 20.0,
                        "steps": [
                            {
                                "idx": 0,
                                "layer": 0,
                                "op_type": "MUL_MAT",
                                "op_name": "Kcur-0",
                                "w_name": "blk.0.attn_k.weight",
                                "w_type": "q4_0",
                                "w_shape": [2560, 1024, 1],
                                "n_fused": 1,
                                "is_colbound": 0,
                                "bytes_r": 1_587_200,
                                "bytes_w": 0,
                                "bytes_phys": 1_587_200,
                                "raw_us": 10.75,
                                "cal_us": 10.0,
                            },
                            {
                                "idx": 1,
                                "layer": 0,
                                "op_type": "FUSED:RMS_NORM->MUL",
                                "op_name": "norm-0",
                                "w_name": "",
                                "w_type": "-",
                                "w_shape": [0, 0, 0],
                                "n_fused": 2,
                                "is_colbound": 0,
                                "bytes_r": 200_000,
                                "bytes_w": 50_000,
                                "bytes_phys": 250_000,
                                "raw_us": 10.75,
                                "cal_us": 10.0,
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            m = mod.load_model_data({"name": "KVWeightCheck", "gstep_json": str(gp), "live_step_wall_us": 20.0})
            self.assertEqual(m["clocks"]["p0_mem_mhz"], 9751.0)
            self.assertNotEqual(m["clocks"]["p0_mem_mhz"], 10001.0)
            self.assertEqual(m["wb_cnt"][mod.WB_IDX["vram_stall"]], 1)
            self.assertEqual(m["wb_cnt"][mod.WB_IDX["l2_micro"]], 1)

            dummy_model = Path(td) / "dummy.gguf"
            dummy_model.write_bytes(b"GGUF")
            with self.assertRaises(ValueError):
                run_step_audit(
                    str(dummy_model),
                    out_md=str(Path(td) / "a.md"),
                    out_png=str(Path(td) / "a.png"),
                    extra_args=["--no-warmup"],
                )

    def test_tail_wave_single_wave_reconciliation(self) -> None:
        # 68 CTAs on 82 SMs with bpsm=6 is 1 wave (no tail wave, SM utilization 68/82 = 0.8293 != 0.14)
        tw68 = compute_tail_wave_efficiency(68, 82, blocks_per_sm=6)
        self.assertEqual(tw68["waves"], 1)
        self.assertAlmostEqual(tw68["wave_efficiency"], 68.0 / 82.0, places=4)
        self.assertFalse(tw68["tail_wave_cliff"])

        # Delegates cleanly when called with instruction_roofline signature
        tw_ir = compute_tail_wave_efficiency("sm_89", "Q4_0", 1536, 12288, batch_size=1)
        self.assertEqual(tw_ir.arch, "sm_89")

    def test_api_bench_and_fleet_audit_contract_wiring(self) -> None:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        class _ZeroTokHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                body = json.dumps({"data": [{"id": "zero-tok-model"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                sse = (
                    b'data: {"choices":[{"delta":{}}]}\n\n'
                    b'data: {"choices":[],"usage":{"completion_tokens":0}}\n\n'
                    b"data: [DONE]\n\n"
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(sse)))
                self.end_headers()
                self.wfile.write(sse)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _ZeroTokHandler)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            rep = run_api_bench(
                f"http://127.0.0.1:{srv.server_address[1]}/v1",
                concurrency=(1,),
                rounds=1,
                warmup=0,
                max_tokens=16,
                poll_memory=False,
            )
        finally:
            srv.shutdown()
            srv.server_close()

        self.assertEqual(rep["levels"][0]["requests_ok"], 0)
        self.assertEqual(rep["levels"][0]["requests_failed"], 1)

        ev_empty_parity = evaluate_fleet_entry(
            {
                "model": "EmptyParityModel",
                "regime": "Plain B=1",
                "parity": {},
                "output_tokens": 0,
            },
            policy=FleetGatePolicy(),
        )
        self.assertFalse(ev_empty_parity["passed"])
        joined = "\n".join(ev_empty_parity["blocking_failures"])
        self.assertIn("MISSING_PARITY_METRICS", joined)
        self.assertIn("ZERO_OUTPUT_TOKENS", joined)
