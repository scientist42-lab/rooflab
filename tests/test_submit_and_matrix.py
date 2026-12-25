"""Pure-stdlib unit tests for privacy-scrubbed hardware submission URLs & Hardware Matrix."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import unittest
from urllib.parse import parse_qs, urlparse

import rooflab
from rooflab.submit import (
    build_hardware_submission_url,
    render_hardware_matrix_markdown,
    sanitize_probe_receipt,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _sample_probe_with_pii() -> dict:
    fake_uuid_1 = "GPU-" + "-".join(["12345678", "aaaa", "bbbb", "cccc", "1234567890ab"])
    fake_uuid_2 = "GPU-" + "-".join(["abcdef12", "3456", "7890", "abcd", "ef1234567890"])
    fake_ip = ".".join(["192", "168", "1", "42"])
    fake_linux_bin = "/" + "/".join(["home", "alice", "llama.cpp", "build", "bin", "llama-bench"])
    fake_mac_bin = "/" + "/".join(["Users", "alice", "dev", "llama.cpp", "llama-bench"])
    return {
        "detected_host": {
            "platform": "Linux-6.12.0-x86_64",
            "system": "linux",
            "hostname": "secret-workstation.local",
            "username": "alice",
            "cpu_model": "AMD Ryzen 9 7950X",
            "physical_cores": 16,
            "ram_total_mib": 65536,
            "gpus": [
                {
                    "vendor": "NVIDIA",
                    "name": "NVIDIA GeForce RTX 4090",
                    "arch": "sm_89",
                    "is_uma": False,
                    "vram_total_mib": 24576,
                    "pcie_gen": "4",
                    "pcie_width": "16",
                    "uuid": fake_uuid_1,
                    "serial": "SN-999999",
                }
            ],
            "os_warnings": [
                f"Binary {fake_linux_bin} reached {fake_ip} \u2014 note {fake_uuid_2}"
            ],
        },
        "binary": fake_mac_bin,
    }


class TestSubmitAndHardwareMatrix(unittest.TestCase):
    def test_sanitize_probe_receipt_strips_pii_uuids_paths_and_dashes(self) -> None:
        self.assertIs(rooflab.sanitize_probe_receipt, sanitize_probe_receipt)
        self.assertIs(rooflab.build_hardware_submission_url, build_hardware_submission_url)
        self.assertIs(rooflab.render_hardware_matrix_markdown, render_hardware_matrix_markdown)

        rec = sanitize_probe_receipt(_sample_probe_with_pii())
        dumped = json.dumps(rec, sort_keys=True)
        self.assertNotIn("secret-workstation", dumped)
        self.assertNotIn("alice", dumped)
        self.assertNotIn("GPU-12345678", dumped)
        self.assertNotIn("GPU-abcdef12", dumped)
        self.assertNotIn("SN-999999", dumped)
        self.assertNotIn(".".join(["192", "168", "1", "42"]), dumped)
        self.assertNotIn("\u2014", dumped)
        self.assertNotIn("\u2013", dumped)
        self.assertEqual(rec["binary"], "llama-bench")
        self.assertEqual(rec["rooflab_version"], rooflab.__version__)
        self.assertEqual(len(rec["receipt_fingerprint"]), 12)

    def test_build_hardware_submission_url_and_platform_tiers(self) -> None:
        sub = build_hardware_submission_url(_sample_probe_with_pii())
        self.assertEqual(sub["platform"], "NVIDIA Discrete GPU (CUDA / Tensor Cores)")
        self.assertIn("RTX 4090", sub["hardware_name"])
        self.assertFalse(sub["truncated_json"])

        parsed = urlparse(sub["url"])
        self.assertEqual(parsed.scheme, "https")
        self.assertEqual(parsed.netloc, "github.com")
        self.assertEqual(parsed.path, "/scientist42-lab/rooflab/issues/new")
        qs = parse_qs(parsed.query)
        self.assertEqual(qs["template"], ["hardware_profile.yml"])
        self.assertEqual(qs["platform"], ["NVIDIA Discrete GPU (CUDA / Tensor Cores)"])
        self.assertNotIn("alice", sub["url"])
        self.assertNotIn("GPU-12345678", sub["url"])

        # Apple Silicon tier
        apple = build_hardware_submission_url(
            {"detected_host": {"system": "darwin", "cpu_model": "Apple M4 Max", "ram_total_mib": 131072, "gpus": [{"vendor": "Apple", "name": "Apple M4 Max", "is_uma": True, "vram_total_mib": 98304}]}}
        )
        self.assertEqual(apple["platform"], "Apple Silicon (Metal / MLX)")

        # AMD UMA tier
        amd = build_hardware_submission_url(
            {"detected_host": {"system": "linux", "cpu_model": "AMD Ryzen AI Max+ 395", "ram_total_mib": 131072, "gpus": [{"vendor": "AMD", "name": "Radeon 8060S", "arch": "gfx1151", "is_uma": True, "vram_total_mib": 126976}]}}
        )
        self.assertEqual(amd["platform"], "AMD Unified Memory / APU (ROCm HIP / Vulkan RADV)")

        # Low-VRAM hybrid laptop tier
        laptop = build_hardware_submission_url(
            {"detected_host": {"system": "linux", "cpu_model": "Intel i7", "ram_total_mib": 32768, "gpus": [{"vendor": "NVIDIA", "name": "Quadro P1000", "arch": "sm_61", "is_uma": False, "vram_total_mib": 4096}]}}
        )
        self.assertEqual(laptop["platform"], "Low-VRAM Hybrid Laptop (4-8 GiB dGPU + DDR4/DDR5)")

        # CPU-only tier
        cpu_only = build_hardware_submission_url(
            {"detected_host": {"system": "linux", "cpu_model": "AMD EPYC 9654", "ram_total_mib": 262144, "gpus": []}}
        )
        self.assertEqual(cpu_only["platform"], "CPU-Only Server / Workstation")

        # Invalid repo rejected
        with self.assertRaises(ValueError):
            build_hardware_submission_url(_sample_probe_with_pii(), repo="bad repo/name!")

    def test_url_truncation_budget_enforced(self) -> None:
        big = _sample_probe_with_pii()
        big["detected_host"]["os_warnings"] = [f"warning-{i}-" + ("x" * 120) for i in range(60)]
        sub = build_hardware_submission_url(big, max_url_len=2400)
        self.assertTrue(sub["truncated_json"])
        self.assertLessEqual(len(sub["url"]), 2400)

    def test_render_hardware_matrix_from_checked_in_profiles(self) -> None:
        md = render_hardware_matrix_markdown(REPO_ROOT / "profiles")
        self.assertIn("# Verified Hardware Roofline Matrix", md)
        self.assertIn("uvx rooflab probe --detect-only --submit-url", md)
        self.assertIn("NVIDIA GeForce RTX 3090", md)
        self.assertIn("NVIDIA GeForce RTX 5090", md)
        self.assertIn("AMD Radeon 8060S Graphics", md)
        self.assertIn("NVIDIA A100-SXM4-80GB", md)
        self.assertNotIn("\u2014", md)
        self.assertNotIn("\u2013", md)

    def test_cli_probe_submit_url_without_numpy(self) -> None:
        script = (
            "import io, json, sys\n"
            "from contextlib import redirect_stdout\n"
            "sys.modules['numpy'] = None\n"
            "from rooflab.cli import main\n"
            "buf_txt = io.StringIO()\n"
            "with redirect_stdout(buf_txt):\n"
            "    rc1 = main(['probe', '--detect-only', '--submit-url'])\n"
            "assert rc1 == 0, rc1\n"
            "out1 = buf_txt.getvalue()\n"
            "assert 'https://github.com/scientist42-lab/rooflab/issues/new?' in out1, out1\n"
            "assert 'GPU-' not in out1, out1\n"
            "buf_json = io.StringIO()\n"
            "with redirect_stdout(buf_json):\n"
            "    rc2 = main(['probe', '--detect-only', '--submit-url', '--json'])\n"
            "assert rc2 == 0, rc2\n"
            "doc = json.loads(buf_json.getvalue())\n"
            "assert doc['url'].startswith('https://github.com/scientist42-lab/rooflab/issues/new?'), doc\n"
            "assert 'receipt_fingerprint' in doc['sanitized_receipt'], doc\n"
            "print('PROBE_SUBMIT_CLI_OK')\n"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)
        proc = subprocess.run(
            [sys.executable, "-B", "-c", script],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        self.assertIn("PROBE_SUBMIT_CLI_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
