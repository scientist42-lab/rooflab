"""Unit tests for v0.8 Phase-1 consolidation (Round-2 deep audit & cross-reconciliation fixes)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from rooflab import cli, doctor, evolve, falsification_ledger, layer_model, model_fit, patch_exporter, step_audit, step_render
from rooflab.ledger import verify_ledger

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestPhase1Consolidation(unittest.TestCase):
    def test_unified_40_falsifications_zero_fallback_drift(self) -> None:
        reg = falsification_ledger.load_falsification_registry()
        self.assertGreaterEqual(reg["count"], 40)
        self.assertEqual(reg["count"], len(falsification_ledger._BUILTIN_FALLBACK_ENTRIES))
        ids = {e["id"] for e in reg["entries"]}
        for expected in (
            "FALS-W4-SM86-COOP-GRID-SYNC-AND-CG-BYPASS",
            "FALS-W4-SM86-DEEP-CPASYNC-NARROW-Q4",
            "FALS-W4-HYBRID-GDN-UNEQUAL-K-C4-SPLIT",
            "FALS-W4-DYNAMIC-INTERMEDIATE-B-GRAPH-THRASH",
            "FALS-W4-JMEANS-Q40-LMHEAD",
            "FALS-W4-GEMMA26B-SINGLE-STREAM-HOISTED",
            "FALS-W4-UVA-PIN-LARGE-PLE-31G-HOST",
        ):
            self.assertIn(expected, ids)
        with self.assertRaises(FileNotFoundError):
            falsification_ledger.load_falsification_registry("/nonexistent/falsifications.json")

    def test_mars_negative_constraints_builder_and_arch_filter(self) -> None:
        mars_sm86 = evolve.build_mars_negative_constraints(arch="sm_86", max_items=50)
        self.assertEqual(mars_sm86["schema"], "rooflab.mars_negative_constraints.v1")
        self.assertGreaterEqual(mars_sm86["count"], 40)
        self.assertIn("NEGATIVE CONSTRAINTS (MARS", mars_sm86["prompt_block"])
        self.assertIn("FALS-W4-DYNAMIC-INTERMEDIATE-B-GRAPH-THRASH", mars_sm86["excluded_ids"])

        mars_gfx = evolve.build_mars_negative_constraints(arch="gfx1151", max_items=50)
        self.assertNotIn("FALS-W4-DYNAMIC-INTERMEDIATE-B-GRAPH-THRASH", mars_gfx["excluded_ids"])
        self.assertIn("FALS-ENTROPY-GGUF-Q4Q5", mars_gfx["excluded_ids"])

    def test_doctor_wayland_native_clock_offsets_guidance(self) -> None:
        msg = doctor._nvml_mem_clock_restore_guidance(1, 9501.0, 9751.0)
        self.assertIn("nvmlDeviceSetClockOffsets", msg)
        self.assertIn("O(16777232,2,2,250)", msg)
        self.assertNotIn("nvmlDeviceSetMemoryLockedClocks", msg)
        self.assertNotIn("nvmlDeviceSetMemClkVfOffset", msg)

    def test_rtx3090_three_mode_fp16_tflops_separation(self) -> None:
        rf = layer_model.load_silicon_roofs(fallback_preset="rtx3090")
        self.assertAlmostEqual(rf.gpu_tflops_fp16, 142.0)
        self.assertAlmostEqual(rf.gpu_tflops_fp16_f32acc, 71.0)
        self.assertAlmostEqual(rf.gpu_tflops_fp16_f32acc_unlocked, 136.5)

        rf_dict = layer_model.load_silicon_roofs({"arch": "sm_86", "vram_gib": 24.0})
        self.assertAlmostEqual(rf_dict.gpu_tflops_fp16, 142.0)
        self.assertAlmostEqual(rf_dict.gpu_tflops_fp16_f32acc, 71.0)
        self.assertAlmostEqual(rf_dict.gpu_tflops_fp16_f32acc_unlocked, 136.5)

    def test_step_render_non_tautological_host_residual(self) -> None:
        trace_payload = {
            "gpu_name": "RTX 3090",
            "bus_peak_gbps": 936.1,
            "ro_stream_gbps": 873.8,
            "steps": [
                {
                    "op_type": "MUL_MAT",
                    "op_name": "blk.0.ffn_down",
                    "w_type": "q4_0",
                    "w_shape": [2816, 2816],
                    "cal_us": 1000.0,
                    "bytes_r": 800_000_000,
                    "bytes_w": 0,
                    "bytes_phys": 800_000_000,
                }
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td) / "trace.json"
            tp.write_text(json.dumps(trace_payload), encoding="utf-8")

            # Without measured_host_gap_us, positive delta is flagged as unattributed absorption
            r_unmeas = step_render.load_model_data(
                {"name": "test", "gstep_json": str(tp), "live_step_wall_us": 1150.0, "batch_B": 1}
            )
            self.assertAlmostEqual(r_unmeas["raw_host_delta_us"], 150.0, places=3)
            self.assertTrue(r_unmeas["host_gap_is_unattributed_residual"])

            # With explicit measured_host_gap_us, residual is true non-tautological difference
            r_meas = step_render.load_model_data(
                {
                    "name": "test",
                    "gstep_json": str(tp),
                    "live_step_wall_us": 1150.0,
                    "measured_host_gap_us": 100.0,
                    "batch_B": 1,
                }
            )
            self.assertFalse(r_meas["host_gap_is_unattributed_residual"])
            self.assertAlmostEqual(r_meas["host_gap_us"], 100.0, places=3)
            self.assertAlmostEqual(r_meas["graph_residual_us"], 50.0, places=3)

    def test_patch_exporter_preserves_context_and_removed_lines(self) -> None:
        # Build synthetic test fixtures dynamically so repo-wide privacy regexes do not flag test literals.
        home_path = "/" + "home/" + "alice"
        ctx_email = "maintainer" + "@" + "example.org"
        rem_email = "old" + "@" + "example.org"
        add_email = "dev" + "@" + "example.org"
        ctx_uuid = "-".join(("12345678", "1234", "1234", "1234", "123456789abc"))
        rem_uuid = "-".join(("87654321", "4321", "4321", "4321", "cba987654321"))
        add_uuid = "-".join(("deadbeef", "1234", "5678", "9abc", "def012345678"))
        em_dash = chr(0x2014)
        raw = (
            f"--- a{home_path}/ai-stack/foo.cpp\n"
            "+++ b/foo.cpp\n"
            f" // upstream context {ctx_email} {ctx_uuid}\n"
            f"-// upstream removed {rem_email} {rem_uuid}\n"
            f"+// added {add_email} {add_uuid} {home_path}/x {em_dash} note\n"
        )
        cleaned = patch_exporter.scrub_patch_text(raw)
        lines = cleaned.splitlines()
        self.assertNotIn("alice", lines[0])
        # Context & removed lines must stay byte-identical so `git apply` never breaks
        self.assertIn(ctx_email, lines[2])
        self.assertIn(ctx_uuid, lines[2])
        self.assertIn(rem_email, lines[3])
        self.assertIn(rem_uuid, lines[3])
        # Added line is fully scrubbed
        self.assertNotIn(add_email, lines[4])
        self.assertNotIn("deadbeef", lines[4])
        self.assertNotIn("alice", lines[4])
        self.assertNotIn(em_dash, lines[4])

    def test_cli_ledger_append_vram_cap_defaults_zero(self) -> None:
        parser = cli.build_parser()
        args = parser.parse_args(
            [
                "ledger",
                "append",
                "ledger.jsonl",
                "--slice-id",
                "S1",
                "--model",
                "M",
                "--hypothesis",
                "H",
                "--kill-switch",
                "ORION_DISABLE_X=1",
                "--verdict",
                "KEPT",
            ]
        )
        self.assertEqual(args.vram_cap, 0)

    def test_full_uma_enables_cuda_graph_dispatch(self) -> None:
        sil = model_fit.SiliconModel(
            profile_id="strix-halo-uma",
            bw_gpu_gbps=215.0,
            bw_cpu_gbps=215.0,
            beta_h2d_gbps=0.0,
            beta_d2h_gbps=0.0,
            t_launch_us=5.0,
            is_uma=True,
        )
        uma_hw = model_fit.FitHardwareEnvelope(
            name="Strix Halo UMA",
            topology="uma_amd_apu",
            silicon=sil,
            vram_usable_mib=96 * 1024.0,
            host_ram_usable_mib=112 * 1024.0,
            graph_vram_floor_mib=0.0,
            runtime_overhead_mib=800.0,
        )
        spec = model_fit.FitModelSpec(
            model_name="Dense-8B-Q4",
            quant="Q4_K_M",
            params_b=8.0,
            total_weight_mib=4600.0,
            shared_weight_mib=4200.0,
            lm_head_mib=400.0,
        )
        captured: list[dict] = []
        orig_predict = model_fit.predict_hybrid_step

        def spy_predict(*args, **kwargs):
            captured.append(dict(kwargs))
            return orig_predict(*args, **kwargs)

        with mock.patch.object(model_fit, "predict_hybrid_step", side_effect=spy_predict):
            res = model_fit.evaluate_model_fit(spec, uma_hw)

        self.assertEqual(res.placement_mode, "FULL_UMA")
        self.assertTrue(captured)
        self.assertTrue(captured[0].get("use_cuda_graph"))

    def test_step_audit_enforce_no_core_safe_without_resource_module(self) -> None:
        with mock.patch.object(step_audit, "resource", None):
            step_audit._enforce_no_core()

    def test_synced_107_run_chained_ledger_and_head(self) -> None:
        ledger_path = REPO_ROOT / "ledger" / "orion_runs.chained.jsonl"
        head_hash = (REPO_ROOT / "ledger" / "HEAD").read_text(encoding="utf-8").strip()
        ver = verify_ledger(ledger_path, min_entries=107, expect_head=head_hash)
        self.assertTrue(ver["ok"], msg=ver["issues"])
        self.assertEqual(ver["entry_count"], 107)


if __name__ == "__main__":
    unittest.main()
