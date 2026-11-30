"""Unit tests for Chandra-OCR-2 Maximum-Stack kit (`serve_chandra2_maxstack.sh` & `bench_chandra2_maxstack.py`)."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
KIT_DIR = REPO_ROOT / "kits" / "chandra2_rtx3090"
SERVE_SH = KIT_DIR / "serve_chandra2_maxstack.sh"
BENCH_PY = KIT_DIR / "bench_chandra2_maxstack.py"


def _load_maxstack_module() -> Any:
    spec = importlib.util.spec_from_file_location("bench_chandra2_maxstack", BENCH_PY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


maxstack = _load_maxstack_module()


class TestChandra2MaxStackKit(unittest.TestCase):
    def test_serve_script_help_syntax_and_all_dry_run_profiles(self) -> None:
        self.assertTrue(SERVE_SH.is_file())
        syn = subprocess.run(
            ["bash", "-n", str(SERVE_SH)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(syn.returncode, 0, msg=syn.stderr)

        hlp = subprocess.run(
            ["bash", str(SERVE_SH), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(hlp.returncode, 0, msg=hlp.stderr)
        for profile in ("mmflash-bf16", "mmflash-w8a16", "mtp-v2-radix", "mtp-v2-w8a16"):
            self.assertIn(profile, hlp.stdout)

        cases = [
            ("mmflash-bf16", "sglang", ["--speculative-algorithm", "DFLASH", "Scientist42/chandra-ocr-2-mmflash-dpace-v3", "--disable-radix-cache"]),
            ("mmflash-bf16", "vllm", ["datalab-to/chandra-ocr-2", "dflash", "Scientist42/chandra-ocr-2-mmflash-dpace-v3"]),
            ("mmflash-w8a16", "sglang", ["--quantization", "compressed-tensors", "DFLASH"]),
            ("mmflash-w8a16", "vllm", ["--quantization", "compressed-tensors", "dflash"]),
            ("mtp-v2-radix", "sglang", ["chandra-ocr-2-mtp-v2-repacked", "EAGLE", "--speculative-num-steps"]),
            ("mtp-v2-radix", "vllm", ["chandra-ocr-2-mtp-v2-repacked", "--enable-prefix-caching", "mtp"]),
            ("mtp-v2-radix", "llamacpp", ["--spec-type", "draft-mtp", "--mmproj", "--port", "8080"]),
            ("mtp-v2-w8a16", "sglang", ["--quantization", "compressed-tensors", "EAGLE"]),
            ("mtp-v2-w8a16", "vllm", ["--quantization", "compressed-tensors", "--enable-prefix-caching", "mtp"]),
            ("mtp-v2-w8a16", "llamacpp", ["chandra-ocr-2-Q4_K_M.gguf", "--spec-type", "draft-mtp"]),
        ]
        for profile, engine, expected_tokens in cases:
            res = subprocess.run(
                ["bash", str(SERVE_SH), "--profile", profile, "--engine", engine, "--port", "8080", "--dry-run"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=f"{profile}/{engine} stderr={res.stderr}")
            for tok in expected_tokens:
                self.assertIn(tok, res.stdout, msg=f"Missing {tok!r} in {profile}/{engine}:\n{res.stdout}")

        # mmflash-* on llamacpp should fail cleanly with exit 2
        bad = subprocess.run(
            ["bash", str(SERVE_SH), "--profile", "mmflash-bf16", "--engine", "llamacpp", "--dry-run"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(bad.returncode, 2)
        self.assertIn("DFlash", bad.stderr)

    def test_bench_maxstack_demo_parity_zero_numpy_and_self_test(self) -> None:
        with mock.patch.dict(sys.modules, {"numpy": None}):
            demo = maxstack.run_maxstack_demo(max_cer_pct=0.0)
            self.assertEqual(demo["schema_version"], maxstack.MAXSTACK_SCHEMA_VERSION)
            self.assertFalse(demo["void"])
            self.assertEqual(demo["parity_gate"], "PASS")
            self.assertEqual(len(demo["comparison_table"]), 5)
            rows = {r["stage"]: r for r in demo["comparison_table"]}
            self.assertEqual(rows["Stock BF16"]["speedup_vs_stock"], 1.0)
            self.assertGreater(rows["+W8A16 Marlin + MMFlash"]["speedup_vs_stock"], 10.0)
            for name in maxstack.MAXSTACK_STAGES:
                self.assertEqual(rows[name]["cer_pct"], 0.0)

            md = maxstack.render_maxstack_markdown(demo)
            self.assertNotIn("\u2014", md)
            self.assertNotIn("\u2013", md)
            for name in maxstack.MAXSTACK_STAGES:
                self.assertIn(name, md)

            raw_json = maxstack.maxstack_to_json(demo)
            self.assertEqual(json.loads(raw_json)["parity_gate"], "PASS")

            # Verify CER drift fails parity gate cleanly
            bad_cand = json.loads(raw_json)["stages"]["+MMFlash D-PACE"]
            bad_cand["pages"][0]["text"] = bad_cand["pages"][0]["text"].replace("482", "999")
            cmp_fail = maxstack.build_maxstack_comparison(
                {"Stock BF16": demo["stages"]["Stock BF16"], "+MMFlash D-PACE": bad_cand},
                max_cer_pct=0.0,
            )
            self.assertTrue(cmp_fail["void"])
            self.assertEqual(cmp_fail["parity_gate"], "PARITY_FAIL")

        # Subprocess --demo and --self-test with numpy blocked
        with tempfile.TemporaryDirectory() as tmpd:
            td = Path(tmpd)
            out_j = td / "demo.json"
            out_m = td / "demo.md"
            proc_demo = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    (
                        "import sys; sys.modules['numpy']=None; "
                        f"import runpy; sys.argv=[{str(BENCH_PY)!r}, '--demo', '--out-json', {str(out_j)!r}, '--out-md', {str(out_m)!r}]; "
                        "runpy.run_path(sys.argv[0], run_name='__main__')"
                    ),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_demo.returncode, 0, msg=f"STDOUT:\n{proc_demo.stdout}\nSTDERR:\n{proc_demo.stderr}")
            self.assertTrue(out_j.is_file() and out_m.is_file())
            self.assertEqual(json.loads(out_j.read_text(encoding="utf-8"))["parity_gate"], "PASS")

        proc_st = subprocess.run(
            [sys.executable, "-B", "-W", "error", str(BENCH_PY), "--self-test"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_st.returncode, 0, msg=f"STDOUT:\n{proc_st.stdout}\nSTDERR:\n{proc_st.stderr}")
        self.assertIn("[SELF-TEST PASS]", proc_st.stdout)


if __name__ == "__main__":
    unittest.main()
