"""Pure-CPU unit tests for kits/chandra2_rtx3090/bench_chandra2_maxstack.py."""

from __future__ import annotations

import contextlib
import http.server
import importlib.util
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
MAXSTACK_SCRIPT = REPO_ROOT / "kits" / "chandra2_rtx3090" / "bench_chandra2_maxstack.py"


def _load_maxstack_module():
    spec = importlib.util.spec_from_file_location("bench_chandra2_maxstack", MAXSTACK_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestChandra2Maxstack(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load_maxstack_module()

    def test_pixel_lossless_overrides_trim_and_pad_in_benchmark_stage_live(self) -> None:
        captured: dict[str, Any] = {}

        def _fake_run_ocr_bench(**kwargs: Any) -> dict[str, Any]:
            captured.update(kwargs)
            return {
                "schema_version": "1.0.0",
                "benchmark": "ocr_pipeline",
                "label": "+MMFlash D-PACE",
                "pages_per_min": 20.0,
                "sec_per_page_p50": 3.0,
                "ttft_p50_ms": 100.0,
                "decode_tps": 150.0,
                "aggregate_tps": 300.0,
                "gpu_idle_gap_p50_ms": 0.5,
                "vision_tokens_mean": 1887.0,
                "loop_aborts": 0,
                "peak_vram_mib": 20000.0,
                "vm_swap_kb": 0,
                "parity": {"pass": True, "cer_pct": 0.0},
                "verdict": "MEMORY_BW_BOUND",
                "void": False,
                "levels": [{"concurrency": 1, "pages_per_min": 20.0}],
                "pages": [{"page_idx": 0, "ok": True, "text": "ok"}],
            }

        with mock.patch.object(self.mod, "run_ocr_bench", side_effect=_fake_run_ocr_bench):
            self.mod.benchmark_stage_live(
                "+MMFlash D-PACE",
                "http://127.0.0.1:8000/v1",
                poll_memory=False,
                pixel_lossless=False,
            )
            self.assertTrue(captured["trim_margins"])
            self.assertTrue(captured["pad_to_patch"])

            captured.clear()
            self.mod.benchmark_stage_live(
                "+MMFlash D-PACE",
                "http://127.0.0.1:8000/v1",
                poll_memory=False,
                pixel_lossless=True,
            )
            self.assertFalse(captured["trim_margins"])
            self.assertFalse(captured["pad_to_patch"])

    def test_cli_pixel_lossless_and_baseline_maxstack_json_unwrap(self) -> None:
        texts = [d["text"] for d in self.mod.DEMO_DOMAIN_TEXTS[:2]]
        srv_ok = http.server.ThreadingHTTPServer(
            ("127.0.0.1", 0),
            self.mod._make_mock_vision_handler(
                ttft_delay_s=0.004,
                burst_delay_s=0.008,
                speculative=True,
                page_texts=texts,
            ),
        )
        srv_bad = http.server.ThreadingHTTPServer(
            ("127.0.0.1", 0),
            self.mod._make_mock_vision_handler(
                ttft_delay_s=0.004,
                burst_delay_s=0.008,
                speculative=True,
                page_texts=texts,
                corrupt=True,
            ),
        )
        for srv in (srv_ok, srv_bad):
            threading.Thread(target=srv.serve_forever, daemon=True).start()

        try:
            u_ok = f"http://127.0.0.1:{srv_ok.server_address[1]}/v1"
            u_bad = f"http://127.0.0.1:{srv_bad.server_address[1]}/v1"

            rep_stock = self.mod.benchmark_stage_live(
                "Stock BF16",
                u_ok,
                num_pages=2,
                width=280,
                height=392,
                concurrency_override=(1,),
                poll_memory=False,
            )
            rep_other = self.mod.benchmark_stage_live(
                "+rooflab Pipeline",
                u_bad,
                num_pages=2,
                width=280,
                height=392,
                concurrency_override=(1,),
                poll_memory=False,
            )

            with tempfile.TemporaryDirectory(prefix="test_chandra2_maxstack_") as td:
                td_p = Path(td)

                # Multi-stage maxstack JSON baseline containing Stock BF16 + another corrupted stage
                multi_bl = self.mod.build_maxstack_comparison(
                    {"Stock BF16": rep_stock, "+rooflab Pipeline": rep_other},
                    max_cer_pct=0.0,
                    source_mode="live",
                )
                multi_bl_path = td_p / "baseline_multi.json"
                multi_bl_path.write_text(self.mod.maxstack_to_json(multi_bl), encoding="utf-8")

                out_pass_json = td_p / "cand_pass.json"
                with contextlib.redirect_stdout(io.StringIO()):
                    rc_pass = self.mod.main(
                        [
                            "--url",
                            u_ok,
                            "--stage",
                            "+MMFlash D-PACE",
                            "--concurrency",
                            "1",
                            "--pages",
                            "2",
                            "--width",
                            "280",
                            "--height",
                            "392",
                            "--no-mem-poll",
                            "--pixel-lossless",
                            "--baseline",
                            str(multi_bl_path),
                            "--max-cer-pct",
                            "0.0",
                            "--out-json",
                            str(out_pass_json),
                        ]
                    )
                self.assertEqual(rc_pass, 0)
                res_pass = json.loads(out_pass_json.read_text(encoding="utf-8"))
                st_pass = res_pass["stages"]["+MMFlash D-PACE"]
                self.assertFalse(st_pass["trim_margins"])
                self.assertEqual(
                    st_pass["vision_tokens_mean"],
                    float(self.mod.compute_vision_tokens_est(280, 392, patch_align=28)),
                )
                self.assertEqual(res_pass["parity_gate"], "PASS")
                self.assertFalse(res_pass["void"])
                pass_rows = {r["stage"]: r for r in res_pass["comparison_table"]}
                self.assertEqual(pass_rows["+MMFlash D-PACE"]["cer_pct"], 0.0)
                self.assertEqual(pass_rows["+MMFlash D-PACE"]["parity_gate"], "PASS")
                self.assertEqual(st_pass["parity"]["mean_cer_pct"], 0.0)

                # Single-stage maxstack JSON baseline (non-"Stock BF16" key unwraps len==1)
                single_bl = self.mod.build_maxstack_comparison(
                    {"+rooflab Pipeline": rep_stock},
                    max_cer_pct=0.0,
                    source_mode="live",
                )
                single_bl_path = td_p / "baseline_single.json"
                single_bl_path.write_text(self.mod.maxstack_to_json(single_bl), encoding="utf-8")

                out_fail_json = td_p / "cand_fail.json"
                with contextlib.redirect_stdout(io.StringIO()):
                    rc_fail = self.mod.main(
                        [
                            "--url",
                            u_bad,
                            "--stage",
                            "+MMFlash D-PACE",
                            "--concurrency",
                            "1",
                            "--pages",
                            "2",
                            "--width",
                            "280",
                            "--height",
                            "392",
                            "--no-mem-poll",
                            "--baseline",
                            str(single_bl_path),
                            "--max-cer-pct",
                            "0.0",
                            "--out-json",
                            str(out_fail_json),
                        ]
                    )
                self.assertEqual(rc_fail, 2)
                res_fail = json.loads(out_fail_json.read_text(encoding="utf-8"))
                self.assertEqual(res_fail["parity_gate"], "PARITY_FAIL")
                self.assertTrue(res_fail["void"])
                fail_rows = {r["stage"]: r for r in res_fail["comparison_table"]}
                self.assertGreater(fail_rows["+MMFlash D-PACE"]["cer_pct"], 0.0)
                self.assertEqual(fail_rows["+MMFlash D-PACE"]["parity_gate"], "PARITY_FAIL")
                self.assertGreater(res_fail["stages"]["+MMFlash D-PACE"]["parity"]["mean_cer_pct"], 0.0)
        finally:
            for srv in (srv_ok, srv_bad):
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
