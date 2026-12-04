#!/usr/bin/env python3
"""Offline unit tests for AMD Strix Halo Day-1 X-Ray, Benchmark & Comparison Kit."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Sequence
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kits.strix_halo import strix_halo_xray as xray


SAMPLE_AMDGCN_MULTI = """\
.amdhsa_kernel moe_q4k_gfx1151
\t.amdhsa_next_free_vgpr 96
\t.amdhsa_next_free_sgpr 64
\t.amdhsa_group_segment_fixed_size 4096
; kernel 1
\tbuffer_load_ushort v4, v2, s[0:3], 0 offen
\ts_waitcnt vmcnt(0)
\tscratch_store_dword off, v4, off
\ts_barrier
\tv_fma_f32 v6, v4, v5, v6
\ts_endpgm
.amdhsa_kernel gemv_q8_0_gfx1151
\t.amdhsa_next_free_vgpr 48
\t.amdhsa_next_free_sgpr 32
\t.amdhsa_group_segment_fixed_size 0
; kernel 2
\tglobal_load_dwordx4 v[0:3], v[4:5], off
\ts_waitcnt vmcnt(0)
\tv_fma_f32 v8, v0, v1, v8
\ts_endpgm
"""


def _iter_png_chunks(raw: bytes) -> list[bytes]:
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")
    pos = 8
    chunks: list[bytes] = []
    while pos + 8 <= len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        chunks.append(ctype)
        pos += 12 + length
        if ctype == b"IEND":
            break
    assert pos == len(raw), "Trailing bytes after PNG IEND"
    return chunks


class TestStrixHaloKit(unittest.TestCase):
    def test_doctor_pass_and_warn_paths(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            proc_root = root / "proc"
            sys_root = root / "sys"
            proc_root.mkdir(parents=True)

            # PASS fixture: 128 GiB UMA + tuned gttsize/ttm + AMD DRM + hwmon
            (proc_root / "cmdline").write_text(
                "root=/dev/nvme0n1p2 amdgpu.gttsize=122880 ttm.pages_limit=31457280 amd_iommu=off\n",
                encoding="utf-8",
            )
            (proc_root / "meminfo").write_text("MemTotal:       131800000 kB\n", encoding="utf-8")
            hwmon = sys_root / "class" / "drm" / "card0" / "device" / "hwmon" / "hwmon0"
            hwmon.mkdir(parents=True)
            (sys_root / "class" / "drm" / "card0" / "device" / "vendor").write_text("0x1002\n", encoding="utf-8")
            (sys_root / "class" / "drm" / "card0" / "device" / "device").write_text("0x1586\n", encoding="utf-8")
            (sys_root / "class" / "drm" / "card0" / "device" / "mem_info_vram_total").write_text(
                str(512 * 1024 * 1024) + "\n", encoding="utf-8"
            )
            (sys_root / "class" / "drm" / "card0" / "device" / "mem_info_gtt_total").write_text(
                str(120 * 1024 * 1024 * 1024) + "\n", encoding="utf-8"
            )
            (hwmon / "name").write_text("amdgpu\n", encoding="utf-8")
            (hwmon / "power1_average").write_text("64000000\n", encoding="utf-8")

            def fake_which(name: str) -> str | None:
                return name if name in ("vulkaninfo", "rocminfo", "llama-bench", "rocobjdump") else None

            def fake_runner(argv: Sequence[str], _timeout: int) -> tuple[int, str, str]:
                cmd = Path(argv[0]).name
                if cmd == "vulkaninfo":
                    return 0, "deviceName = AMD Radeon 8060S Graphics (RADV GFX1151)\n", ""
                if cmd == "rocminfo":
                    return 0, "Agent 2\n  Name:                    gfx1151\n", ""
                return 0, "", ""

            rep = xray.run_doctor(
                proc_root=proc_root,
                sys_root=sys_root,
                which_fn=fake_which,
                cmd_runner=fake_runner,
            )
            self.assertEqual(rep["overall_status"], "PASS")
            txt = xray.format_doctor_text(rep)
            self.assertIn("[PASS]", txt)
            self.assertNotIn("\u2014", txt)
            self.assertNotIn("\u2013", txt)

            # WARN fixture: default 50% TTM cap + missing hwmon + missing rocminfo
            (proc_root / "cmdline").write_text("BOOT_IMAGE=/vmlinuz quiet\n", encoding="utf-8")
            (hwmon / "power1_average").unlink()
            rep_warn = xray.run_doctor(
                proc_root=proc_root,
                sys_root=sys_root,
                which_fn=lambda name: name if name == "vulkaninfo" else None,
                cmd_runner=fake_runner,
            )
            self.assertEqual(rep_warn["overall_status"], "WARN")
            by_id = {c["id"]: c for c in rep_warn["checks"]}
            self.assertEqual(by_id["kernel_cmdline_ttm"]["status"], "WARN")
            self.assertEqual(by_id["drm_sysfs_uma"]["status"], "WARN")
            self.assertEqual(by_id["rocm_hip"]["status"], "WARN")

    @unittest.skipIf(os.name == "nt", "Linux sysfs RAPL path with colon")
    def test_power_sampler_rapl_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sys_root = Path(td) / "sys"
            rapl = sys_root / "class" / "powercap" / "intel-rapl:0"
            rapl.mkdir(parents=True)
            energy_file = rapl / "energy_uj"
            energy_file.write_text("10000000\n", encoding="utf-8")
            (rapl / "max_energy_range_uj").write_text("1000000000\n", encoding="utf-8")
            (rapl / "name").write_text("package-0\n", encoding="utf-8")

            sampler = xray.PowerSampler(sys_root=sys_root, interval_sec=0.05)
            self.assertEqual(sampler.source, "rapl_energy_uj")
            sampler.start()
            try:
                # Wait deterministically for the sampler thread to finish its initial
                # baseline read and record at least one sample before updating energy_uj.
                deadline = time.monotonic() + 3.0
                while len(sampler.samples_w) < 1 and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertGreaterEqual(len(sampler.samples_w), 1)

                tmp_energy = rapl / "energy_uj.tmp"
                tmp_energy.write_text("15000000\n", encoding="utf-8")
                os.replace(tmp_energy, energy_file)

                deadline = time.monotonic() + 3.0
                while not any(w > 0.0 for w in list(sampler.samples_w)) and time.monotonic() < deadline:
                    time.sleep(0.01)
            finally:
                res = sampler.stop()
            self.assertGreaterEqual(res["n_samples"], 1)
            self.assertIsNotNone(res["mean_watts"])
            self.assertGreater(res["mean_watts"], 0.0)

    def test_bench_ab_ba_power_curve_and_amdgcn_audit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sys_root = root / "sys"
            hwmon = sys_root / "class" / "drm" / "card0" / "device" / "hwmon" / "hwmon0"
            hwmon.mkdir(parents=True)
            (hwmon / "power1_average").write_text("72000000\n", encoding="utf-8")

            so_path = root / "libggml-hip.so"
            so_path.write_bytes(b"\x7fELF" + b"\x00" * 64)
            bin_a = root / "llama-bench-vk"
            bin_b = root / "llama-bench-rocm"
            bin_a.write_text("#!/bin/sh\n", encoding="utf-8")
            bin_b.write_text("#!/bin/sh\n", encoding="utf-8")

            vk_vals = [62.1, 61.9, 62.3, 62.0, 61.8, 62.2]
            rocm_vals = [71.4, 71.1, 71.8, 71.2, 71.5, 71.6]
            calls = {"a": 0, "b": 0}
            seen_cmds: list[list[str]] = []

            def fake_runner(argv: Sequence[str], _timeout: int) -> tuple[int, str, str]:
                cmd0 = Path(argv[0]).name
                seen_cmds.append(list(argv))
                if cmd0 == "rocobjdump":
                    return 0, SAMPLE_AMDGCN_MULTI, ""

                n_prompt = 0
                n_gen = 128
                for i, tok in enumerate(argv):
                    if tok == "-p" and i + 1 < len(argv):
                        n_prompt = int(argv[i + 1])
                    elif tok == "-n" and i + 1 < len(argv):
                        n_gen = int(argv[i + 1])

                is_b = cmd0 == "llama-bench-rocm"
                if n_prompt > 0 and n_gen == 1:
                    base = 11.5 if is_b else 13.8
                    slope = 1.1 if is_b else 1.5
                    ms = base + slope * n_prompt
                    return 0, json.dumps([{"n_prompt": n_prompt, "n_gen": 1, "avg_ns": int(ms * 1e6)}]), ""

                key = "b" if is_b else "a"
                val = rocm_vals[calls[key]] if is_b else vk_vals[calls[key]]
                calls[key] += 1
                time.sleep(0.06)
                return 0, json.dumps([{"n_prompt": 0, "n_gen": n_gen, "avg_ts": val}]), ""

            res = xray.run_benchmark(
                model_path=str(root / "Qwen3.6-35B-A3B-Q4_K_M.gguf"),
                bin_a=str(bin_a),
                bin_b=str(bin_b),
                model_name="Qwen3.6-35B",
                n_pairs=6,
                power_interval_sec=0.05,
                sys_root=sys_root,
                which_fn=lambda name: name if name == "rocobjdump" else None,
                cmd_runner=fake_runner,
            )

            self.assertEqual(res["paired_stats"]["schedule_orders"], ["AB", "BA", "BA", "AB", "AB", "BA"])
            self.assertEqual(res["paired_stats"]["verdict"], "STAT_WIN")
            self.assertEqual(res["paired_stats"]["winner"], "ROCm_HIP")
            self.assertEqual(len(res["verify_curve"]), 8)
            self.assertEqual(res["amdgcn_audit"][0]["n_kernels_audited"], 2)
            self.assertEqual(res["amdgcn_audit"][0]["max_vgprs"], 96)
            self.assertEqual(res["amdgcn_audit"][0]["max_sgprs"], 64)
            self.assertEqual(res["amdgcn_audit"][0]["total_scratch_spill_ops"], 1)
            self.assertIsNotNone(res["backend_a"]["joules_per_tok"])
            self.assertAlmostEqual(
                res["backend_a"]["joules_per_tok"],
                res["backend_a"]["mean_watts"] / res["backend_a"]["mean_tok_s"],
                places=2,
            )
            decode_cmds = [c for c in seen_cmds if "llama-bench" in Path(c[0]).name]
            self.assertTrue(all("-mmp" in c and "0" in c for c in decode_cmds))

            # TIE scenario + strict JSON non-finite rejection
            res_tie = xray.run_benchmark(
                model_path=str(root / "Gemma-4-26B-Q4_K_M.gguf"),
                bin_a=str(bin_a),
                bin_b=str(bin_b),
                model_name="Gemma-4-26B",
                n_pairs=4,
                verify_batches=(),
                audit_binaries=(),
                sys_root=sys_root,
                which_fn=lambda _n: None,
                cmd_runner=lambda _argv, _t: (
                    0,
                    json.dumps([{"n_prompt": 0, "n_gen": 128, "avg_ts": 55.0}]),
                    "",
                ),
            )
            self.assertEqual(res_tie["paired_stats"]["verdict"], "TIE")

            json_out = xray.strict_json_dumps(res)
            parsed = json.loads(json_out)
            self.assertEqual(parsed["model_name"], "Qwen3.6-35B")
            with self.assertRaises(ValueError):
                xray.strict_json_dumps({"bad": float("nan")})

    def test_audit_binary_sass_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            so_path = Path(td) / "mock_kernel.so"
            so_path.write_bytes(b"\x7fELF" + b"\x00" * 32)
            fake_ret = {
                "status": "OK",
                "arch": "gfx1151",
                "n_kernels_audited": 1,
                "n_kernels_flagged": 1,
                "flag_summary": {"SPILL_DETECTED": 1},
                "top_hot_windows": [{"name": "k0", "regs": 88, "sgprs": 48, "spill_ops": 2}],
                "all_kernels": [{"name": "k0", "regs": 88, "sgprs": 48, "spill_ops": 2}],
            }
            with mock.patch.object(xray, "audit_binary_sass", return_value=fake_ret) as m:
                out = xray.audit_amdgcn_binary(so_path, which_fn=lambda _n: None)
            m.assert_called_once()
            self.assertEqual(out["status"], "OK")
            self.assertEqual(out["max_vgprs"], 88)
            self.assertEqual(out["total_scratch_spill_ops"], 2)

    def test_compare_chart_zero_metadata_png_and_svg(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sample = {
                "schema_version": xray.SCHEMA_VERSION,
                "mode": "bench",
                "models": [
                    {
                        "model_name": "Qwen3.6-35B",
                        "backend_a": {"label": "Vulkan_RADV", "mean_tok_s": 68.4, "joules_per_tok": 1.02},
                        "backend_b": {"label": "ROCm_HIP", "mean_tok_s": 74.1, "joules_per_tok": 0.94},
                        "verify_curve": [
                            {"batch_b": b, "a_ms": 14.0 + 1.4 * b, "b_ms": 12.0 + 1.1 * b}
                            for b in range(1, 9)
                        ],
                    },
                    {
                        "model_name": "Gemma-4-26B",
                        "backend_a": {"label": "Vulkan_RADV", "mean_tok_s": 61.2, "joules_per_tok": 1.12},
                        "backend_b": {"label": "ROCm_HIP", "mean_tok_s": 66.5, "joules_per_tok": 1.01},
                    },
                ],
            }
            json_path = root / "strix_halo_xray.json"
            json_path.write_text(xray.strict_json_dumps(sample), encoding="utf-8")

            if importlib.util.find_spec("matplotlib") is None or importlib.util.find_spec("numpy") is None:
                models_map, curve, la, lb = xray._extract_strix_models_for_chart(sample)
                self.assertIn("Qwen3.6-35B", models_map)
                self.assertEqual(len(curve), 8)
                self.assertEqual((la, lb), ("Vulkan_RADV", "ROCm_HIP"))
                if importlib.util.find_spec("matplotlib") is None:
                    with self.assertRaisesRegex(RuntimeError, "matplotlib"):
                        xray.generate_comparison_chart(json_path, out_prefix=root / "showdown", dpi=150)
                return

            res = xray.generate_comparison_chart(json_path, out_prefix=root / "showdown", dpi=150)
            png_path = Path(res["png_path"])
            svg_path = Path(res["svg_path"])
            self.assertTrue(png_path.exists() and png_path.stat().st_size > 2000)
            self.assertTrue(svg_path.exists() and svg_path.stat().st_size > 2000)

            chunks = _iter_png_chunks(png_path.read_bytes())
            for forbidden in (b"tEXt", b"zTXt", b"iTXt", b"eXIf"):
                self.assertNotIn(forbidden, chunks)

            svg_text = svg_path.read_text(encoding="utf-8")
            self.assertNotIn("<metadata>", svg_text)
            self.assertNotIn("\u2014", svg_text)
            self.assertNotIn("\u2013", svg_text)

    def test_cli_self_test_and_shell_runner_and_hygiene(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-B", "-W", "error", str(REPO_ROOT / "kits/strix_halo/strix_halo_xray.py"), "--self-test"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["status"], "PASS")

        if os.name != "nt":
            sh_path = REPO_ROOT / "kits/strix_halo/run_strix_halo_day1.sh"
            self.assertTrue(os.access(sh_path, os.X_OK), "run_strix_halo_day1.sh must be executable")
            syntax = subprocess.run(["bash", "-n", str(sh_path)], capture_output=True, text=True, check=False)
            self.assertEqual(syntax.returncode, 0, msg=syntax.stderr)

            dry = subprocess.run(
                [str(sh_path), "--dry-run", "--model", "Qwen3.6-35B.gguf"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(dry.returncode, 0, msg=dry.stderr)
            self.assertIn("--doctor", dry.stdout)
            self.assertIn("--bench", dry.stdout)
            self.assertIn("--compare-chart", dry.stdout)

        host_path_re = re.compile(r"/" + r"home/[A-Za-z0-9._-]+")
        for rel in (
            "kits/strix_halo/strix_halo_xray.py",
            "kits/strix_halo/run_strix_halo_day1.sh",
            "kits/strix_halo/README.md",
            "tests/test_strix_halo_kit.py",
        ):
            text = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertIsNone(host_path_re.search(text), f"Host path leaked in {rel}")
            self.assertNotIn("\u2014", text, f"Em-dash found in {rel}")
            self.assertNotIn("\u2013", text, f"En-dash found in {rel}")
            self.assertNotIn("# no" + "qa", text, f"Forbidden suppression comment in {rel}")
            self.assertNotIn("# type: ig" + "nore", text, f"Forbidden type ignore in {rel}")


if __name__ == "__main__":
    unittest.main()
