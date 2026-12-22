"""Unit tests for rooflab v0.8 Phase 2 Track 1 (pure-stdlib step_render & self-contained step_audit)."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile
import unittest
from unittest import mock

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 stdlib fallback
    tomllib = None  # type: ignore[assignment]

from rooflab.step_audit import (
    _find_descendant_pids,
    _read_process_tree_vmswap_kb,
    _resolve_runner,
    run_step_audit,
)


def _sample_gstep(tot_cal_us: float = 150.0, sum_cal_us: float = 150.0) -> dict:
    steps = [
        {
            "idx": 0, "layer": 0, "op_type": "MUL_MAT", "op_name": "ffn_up-0",
            "w_name": "blk.0.ffn_up.weight", "w_type": "q4_0", "w_shape": [2560, 9216, 1],
            "n_fused": 1, "is_colbound": 0,
            "bytes_r": 49_900_000, "bytes_w": 100_000, "bytes_phys": 50_000_000,
            "raw_us": 60.75, "cal_us": 60.0,
        },
        {
            "idx": 1, "layer": 0, "op_type": "MUL_MAT", "op_name": "attn_output-0",
            "w_name": "blk.0.attn_output.weight", "w_type": "q4_0", "w_shape": [2048, 2048, 1],
            "n_fused": 1, "is_colbound": 0,
            "bytes_r": 19_900_000, "bytes_w": 100_000, "bytes_phys": 20_000_000,
            "raw_us": 40.75, "cal_us": 40.0,
        },
        {
            "idx": 2, "layer": 0, "op_type": "FUSED:RMS_NORM->MUL", "op_name": "attn_norm-0",
            "w_name": "", "w_type": "-", "w_shape": [0, 0, 0],
            "n_fused": 2, "is_colbound": 0,
            "bytes_r": 400_000, "bytes_w": 100_000, "bytes_phys": 500_000,
            "raw_us": 20.75, "cal_us": 20.0,
        },
        {
            "idx": 3, "layer": 0, "op_type": "FLASH_ATTN_EXT", "op_name": "fattn-0",
            "w_name": "", "w_type": "f16", "w_shape": [0, 0, 0],
            "n_fused": 1, "is_colbound": 0,
            "bytes_r": 900_000, "bytes_w": 100_000, "bytes_phys": 1_000_000,
            "raw_us": 30.75, "cal_us": 30.0,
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
        "batch_B": 1,
        "graph_sig": "p2_render",
        "n_steps": len(steps),
        "n_meas": 20,
        "stamp_overhead_us": 0.75,
        "wall_span_us": tot_cal_us + len(steps) * 0.75,
        "tot_raw_us": tot_cal_us + len(steps) * 0.75,
        "sum_cal_us": sum_cal_us,
        "tot_cal_us": tot_cal_us,
        "steps": steps,
    }


def _parse_pyproject_deps(pyproject_text: str) -> tuple[list[str], list[str]]:
    if tomllib is not None:
        pyproject = tomllib.loads(pyproject_text)
        return (
            list(pyproject["project"]["dependencies"]),
            list(pyproject["project"]["optional-dependencies"]["viz"]),
        )
    dep_match = re.search(r"(?m)^dependencies\s*=\s*(\[[^\]]*\])", pyproject_text)
    viz_match = re.search(r"(?m)^viz\s*=\s*(\[[^\]]*\])", pyproject_text)
    if not dep_match or not viz_match:
        raise AssertionError("Could not parse dependencies/viz extras from pyproject.toml")
    return list(ast.literal_eval(dep_match.group(1))), list(ast.literal_eval(viz_match.group(1)))


class TestV08Phase2RenderAndStepAudit(unittest.TestCase):
    def test_stdlib_md_json_works_without_matplotlib_and_numpy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            gpath = tmp_path / "trace.json"
            gpath.write_text(json.dumps(_sample_gstep()), encoding="utf-8")
            out_md = tmp_path / "report.md"
            out_json = tmp_path / "summary.json"
            out_png = tmp_path / "chart.png"

            # Block optional viz dependencies completely during fresh import & execution.
            blocked_names = [
                mod_name
                for mod_name in list(sys.modules)
                if mod_name == "matplotlib"
                or mod_name.startswith("matplotlib.")
                or mod_name == "numpy"
                or mod_name.startswith("numpy.")
            ]
            saved_mods = {name: sys.modules.pop(name) for name in blocked_names}
            try:
                with mock.patch.dict(
                    sys.modules,
                    {
                        "matplotlib": None,
                        "matplotlib.pyplot": None,
                        "matplotlib.patches": None,
                        "numpy": None,
                    },
                ):
                    import rooflab.step_render as step_render

                    importlib.reload(step_render)

                    res = run_step_audit(
                        str(gpath),
                        out_md=str(out_md),
                        out_png=None,
                        out_summary_json=str(out_json),
                        model_name="StdlibOnly",
                        live_tps=5000.0,
                    )
                    self.assertEqual(res["mode"], "render_only")
                    self.assertTrue(out_md.exists())
                    self.assertTrue(out_json.exists())
                    md_txt = out_md.read_text(encoding="utf-8")
                    self.assertIn("StdlibOnly", md_txt)
                    self.assertNotIn("\u2013", md_txt)
                    self.assertNotIn("\u2014", md_txt)
                    summary = json.loads(out_json.read_text(encoding="utf-8"))
                    self.assertEqual(summary["schema"], "orion_baustein_step_audit_v2")
                    self.assertLess(summary["models"][0]["conservation"]["residual_pct"], 1.0)

                    with self.assertRaisesRegex(ImportError, r"rooflab\[viz\]"):
                        step_render.render_step_audit_artifacts(
                            single_json=str(gpath),
                            model_name="NeedViz",
                            out_md=str(out_md),
                            out_png=str(out_png),
                        )
            finally:
                sys.modules.update(saved_mods)

    def test_zero_hardcoded_home_paths_or_uuids_and_pyproject_viz_extra(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        for rel in ("rooflab/step_render.py", "rooflab/step_audit.py"):
            txt = (repo_root / rel).read_text(encoding="utf-8")
            self.assertNotIn("/home/", txt, f"Found /home/ in {rel}")
            self.assertNotIn("sys.path.insert", txt, f"Found sys.path.insert in {rel}")
            self.assertIsNone(
                re.search(
                    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
                    txt,
                    re.IGNORECASE,
                ),
                f"Found UUID in {rel}",
            )
            self.assertNotIn("orion_gstep_render.py", txt, f"Found subprocess renderer path in {rel}")
            self.assertNotIn("\u2013", txt, f"Found en dash in {rel}")
            self.assertNotIn("\u2014", txt, f"Found em dash in {rel}")

        pyproject_txt = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
        deps, viz_deps = _parse_pyproject_deps(pyproject_txt)
        self.assertEqual(deps, [])
        self.assertEqual(viz_deps, ["matplotlib", "numpy"])
        # Verify Python 3.10 fallback parser matches tomllib identically.
        with mock.patch.object(sys.modules[__name__], "tomllib", None):
            deps_fb, viz_fb = _parse_pyproject_deps(pyproject_txt)
        self.assertEqual(deps_fb, [])
        self.assertEqual(viz_fb, ["matplotlib", "numpy"])

    def test_resolve_runner_from_path_without_home_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            bin_name = "llama-bench.exe" if os.name == "nt" else "llama-bench"
            fake_bin = tmp_path / bin_name
            fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)

            clean_env = dict(os.environ)
            clean_env.pop("ROOFLAB_LLAMA_BENCH", None)
            clean_env.pop("ROOFLAB_STEP_AUDIT_RUNNER", None)
            clean_env["PATH"] = str(tmp_path)
            with mock.patch.dict(os.environ, clean_env, clear=True):
                resolved = _resolve_runner(None)
                self.assertEqual(Path(resolved).resolve(), fake_bin.resolve())

            empty_env = dict(clean_env)
            empty_env["PATH"] = str(tmp_path / "empty")
            with mock.patch.dict(os.environ, empty_env, clear=True):
                with self.assertRaises(FileNotFoundError):
                    _resolve_runner(None)

    def test_descendant_pid_vmswap_detection_on_synthetic_proc(self) -> None:
        # Simulate flock wrapper (pid 100, swap 0) -> timeout (pid 101, swap 0) -> llama-bench (pid 102, swap 4096)
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            proc_map = {
                100: (1, "flock", 0),
                101: (100, "timeout", 0),
                102: (101, "llama (bench)", 4096),
                200: (1, "unrelated", 8192),
            }
            for pid, (ppid, comm, swap_kb) in proc_map.items():
                pdir = tmp_path / str(pid)
                pdir.mkdir()
                (pdir / "stat").write_text(f"{pid} ({comm}) S {ppid} 100 100 0 -1 0 0 0 0 0\n", encoding="utf-8")
                (pdir / "status").write_text(f"Name:\t{comm}\nVmSwap:\t{swap_kb:>8} kB\n", encoding="utf-8")

            pids = _find_descendant_pids(100, proc_root=str(tmp_path))
            self.assertEqual(pids, [100, 101, 102])
            total_swap, sampled = _read_process_tree_vmswap_kb(100, proc_root=str(tmp_path))
            self.assertEqual(total_swap, 4096)
            self.assertEqual(sampled, [100, 101, 102])

    def test_live_capture_redirects_large_output_and_checks_child_vmswap(self) -> None:
        if os.name != "posix" or shutil.which("flock") is None or shutil.which("timeout") is None:
            self.skipTest("Live step-audit capture requires POSIX flock and timeout")

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            dummy_model = tmp_path / "model.gguf"
            dummy_model.write_bytes(b"GGUF")

            # Runner emitting >256 KiB stdout + >256 KiB stderr without pipe deadlock
            runner_py = tmp_path / "fake_runner.py"
            runner_py.write_text(
                "import json, os, sys, time\n"
                "from pathlib import Path\n"
                f"payload = {json.dumps(_sample_gstep())!r}\n"
                "sys.stdout.write('X' * 300000 + '\\nSPEED_TPS: 420.5\\n')\n"
                "sys.stderr.write('Y' * 300000 + '\\n')\n"
                "sys.stdout.flush(); sys.stderr.flush()\n"
                "Path(os.environ['ORION_CUDA_GSTEP_PROF']).write_text(payload, encoding='utf-8')\n"
                "time.sleep(0.08)\n",
                encoding="utf-8",
            )
            runner_py.chmod(runner_py.stat().st_mode | stat.S_IEXEC)
            wrapper_sh = tmp_path / "llama-bench"
            wrapper_sh.write_text(f"#!/bin/sh\nexec {sys.executable} {runner_py}\n", encoding="utf-8")
            wrapper_sh.chmod(wrapper_sh.stat().st_mode | stat.S_IEXEC)

            lock_file = tmp_path / "gpu.lock"
            out_md = tmp_path / "live.md"
            out_sum = tmp_path / "live_summary.json"
            out_gstep = tmp_path / "live_gstep.json"

            with mock.patch("rooflab.step_audit.probe_gpu_clocks_nvidia_smi", return_value={}):
                res = run_step_audit(
                    str(dummy_model),
                    out_md=str(out_md),
                    out_png=None,
                    out_json=str(out_gstep),
                    out_summary_json=str(out_sum),
                    runner=str(wrapper_sh),
                    lock_file=str(lock_file),
                    timeout_s=30,
                )
            self.assertEqual(res["mode"], "live_capture")
            self.assertAlmostEqual(res["live_tps"], 420.5, places=6)
            self.assertTrue(out_md.exists() and out_sum.exists())

            # Non-zero descendant VmSwap must fail even if wrapper PID itself has 0 kB swap.
            with (
                mock.patch("rooflab.step_audit._read_process_tree_vmswap_kb", return_value=(2048, [999, 1000])),
                mock.patch("rooflab.step_audit.probe_gpu_clocks_nvidia_smi", return_value={}),
            ):
                with self.assertRaisesRegex(RuntimeError, "VmSwap hygiene violation"):
                    run_step_audit(
                        str(dummy_model),
                        out_md=str(out_md),
                        out_png=None,
                        out_json=str(out_gstep),
                        runner=str(wrapper_sh),
                        lock_file=str(lock_file),
                        timeout_s=30,
                    )

    def test_legacy_orion_gstep_render_shim_works(self) -> None:
        shim_path = Path(__file__).resolve().parents[3] / "scripts" / "orion_gstep_render.py"
        if not shim_path.exists():
            self.skipTest("External legacy shim not present on host")
        spec = importlib.util.spec_from_file_location("orion_gstep_render_shim", str(shim_path))
        self.assertIsNotNone(spec)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            gpath = tmp_path / "shim.json"
            gpath.write_text(json.dumps(_sample_gstep()), encoding="utf-8")
            out_md = tmp_path / "shim.md"
            out_json = tmp_path / "shim_summary.json"
            rc = mod.main([
                "--single-json", str(gpath),
                "--model-name", "ShimCheck",
                "--live-tps", "5000",
                "--out-md", str(out_md),
                "--out-json", str(out_json),
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(out_md.exists())
            self.assertIn("ShimCheck", out_md.read_text(encoding="utf-8"))
            self.assertEqual(json.loads(out_json.read_text(encoding="utf-8"))["schema"], "orion_baustein_step_audit_v2")

    def test_cli_phase2b_step_audit_no_png_and_ledger_events_and_gate_hook(self) -> None:
        from rooflab.cli import main as cli_main

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            gpath = tmp_path / "cli_nopng.json"
            gpath.write_text(json.dumps(_sample_gstep()), encoding="utf-8")
            out_md = tmp_path / "cli_nopng.md"
            out_sum = tmp_path / "cli_nopng_summary.json"
            rc = cli_main([
                "step-audit", str(gpath),
                "--name", "CliNoPng",
                "--live-tps", "5000",
                "--out-md", str(out_md),
                "--out-summary-json", str(out_sum),
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(out_md.exists())
            self.assertIn("CliNoPng", out_md.read_text(encoding="utf-8"))
            self.assertTrue(out_sum.exists())

            events_path = tmp_path / "events.chained.jsonl"
            fake_gate_rep = {
                "gate_passed": True,
                "pairs_executed": 6,
                "stats": {
                    "n_pairs": 6,
                    "wins": 6,
                    "perm_p_two_sided": 1.0 / 32.0,
                    "mean_delta_pct": 4.2,
                    "t_ci95_low_pct": 2.1,
                    "t_ci95_high_pct": 6.3,
                    "drift_warning": False,
                    "telemetry_correlation": {"confound_warning": False},
                },
                "position_bias": {"schedule_imbalance_contaminated": False},
                "warmup": {"executed": True},
                "parity_checked": True,
                "parity_exact": True,
                "parity_status": "BIT_EXACT",
                "max_swap_delta_kb": 0,
                "max_majflt_delta": 0,
                "vram_telemetry_seen": False,
            }
            gate_json = tmp_path / "gate_rep.json"
            with mock.patch("rooflab.test_runner.run_oneshot_gate", return_value=fake_gate_rep):
                rc_g = cli_main([
                    "gate",
                    "--label", "Phase2Gate",
                    "--cmd", "echo ok",
                    "--kill-switch", "ORION_SW",
                    "--pairs", "6",
                    "--events-path", str(events_path),
                    "--slice-id", "S_TEST",
                    "--model", "TestModel",
                    "--hardware", "cpu-only",
                    "--json", str(gate_json),
                ])
            self.assertEqual(rc_g, 0)
            self.assertEqual(
                json.loads(gate_json.read_text(encoding="utf-8"))["recorded_event"]["event_type"],
                "gate.recorded",
            )

            self.assertEqual(cli_main(["ledger", "events-verify", str(events_path), "--min-events", "1"]), 0)
            exported_md = tmp_path / "exported_ledger.md"
            self.assertEqual(
                cli_main(["ledger", "events-export", str(events_path), "--format", "perf-ledger", "--out", str(exported_md)]),
                0,
            )
            self.assertIn("S_TEST", exported_md.read_text(encoding="utf-8"))

            # Test events-import using minimal synthetic legacy stores
            leg = tmp_path / "leg.jsonl"
            leg.write_text("", encoding="utf-8")
            bl = tmp_path / "backlog.json"
            bl.write_text(json.dumps({"wave_name": "W", "slices": []}), encoding="utf-8")
            fl = tmp_path / "fals.json"
            fl.write_text(json.dumps({"schema_version": "1.0.0", "entries": []}), encoding="utf-8")
            imp_ev = tmp_path / "imported_events.jsonl"
            self.assertEqual(
                cli_main([
                    "ledger", "events-import", str(imp_ev),
                    "--ledger", str(leg),
                    "--backlog", str(bl),
                    "--falsifications", str(fl),
                ]),
                0,
            )
            self.assertEqual(cli_main(["ledger", "events-verify", str(imp_ev), "--min-events", "1"]), 0)


if __name__ == "__main__":
    unittest.main()
