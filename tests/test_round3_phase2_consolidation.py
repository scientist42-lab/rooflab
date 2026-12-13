"""Regression unit tests for v0.8 Phase-2 consolidation (Round-3 blind-spot fixes)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from rooflab import (
    diagnose,
    doctor,
    evolve,
    falsification_ledger,
    hw_info_model,
    instruction_roofline,
    layer_model,
    perf_gate,
    roofline_probe,
    sensor_forensics,
    step_render,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestPhase2Round3Consolidation(unittest.TestCase):
    def test_hw_info_model_v1_honest_default_profile_and_legacy_alias(self) -> None:
        prof = hw_info_model.get_profile("rtx3090_i7_8850h_tb3")
        legacy = hw_info_model.get_profile("orion_rtx3090_e5_1650v4")
        self.assertEqual(prof, legacy)

        cpu = next(e for e in prof["engines"] if e["engine_id"] == "cpu0")
        dgpu = next(e for e in prof["engines"] if e["engine_id"] == "dgpu0")
        ddr4 = next(p for p in prof["memory_pools"] if p["pool_id"] == "host_ddr4")
        tb3 = prof["layer3_interconnects"]["links"][0]

        self.assertEqual(cpu["layer0_topology_isa"]["arch_id"], "x86_64_coffee_lake_h")
        self.assertAlmostEqual(cpu["layer1_onchip_memory"]["l3_or_shared_llc"]["total_mib"], 9.0)
        self.assertEqual(ddr4["channels"], 2)
        self.assertEqual(ddr4["bus_width_bits"], 128)
        self.assertAlmostEqual(ddr4["engine_access_roofs"][0]["sustained_ro_gbps"]["value"], 36.71)
        self.assertAlmostEqual(dgpu["layer5_command_path"]["hw_timer_tick_ns"]["value"], 32.0)
        self.assertAlmostEqual(dgpu["layer1_onchip_memory"]["l2_private_or_engine"]["bandwidth_ro_gbps"]["value"], 2544.5)
        self.assertAlmostEqual(tb3["pinned_h2d_beta_gbps"]["value"], 2.38)
        self.assertAlmostEqual(tb3["pinned_d2h_beta_gbps"]["value"], 2.88)

        defaults = step_render._hw_im_defaults()
        self.assertAlmostEqual(defaults["l2_bw_gbps"], 2544.5)

    def test_layer_model_no_tflops_unit_conflation_and_4tier_bw_load(self) -> None:
        # INT8 quant_tops=200 must convert to 100 FP16 TFLOPS on unknown arch, never 200 (1:1 conflation).
        rf_unknown = layer_model.load_silicon_roofs(
            {
                "arch": "custom_npu_gpu",
                "vram_gib": 16.0,
                "vram_gbps": 400.0,
                "gpu_quant_tops": 200.0,
                "bandwidth_tiers": {
                    "wire_peak_gbps": 512.0,
                    "read_only_gbps": 460.0,
                    "stream_rw_gbps": 420.0,
                    "mem_clock_active_mhz": 8000.0,
                    "mem_clock_max_mhz": 8500.0,
                },
            }
        )
        self.assertAlmostEqual(rf_unknown.gpu_tflops_fp16, 100.0)
        self.assertAlmostEqual(rf_unknown.wire_peak_gbps, 512.0)
        self.assertAlmostEqual(rf_unknown.read_only_gbps, 460.0)
        self.assertAlmostEqual(rf_unknown.stream_rw_gbps, 420.0)
        self.assertAlmostEqual(rf_unknown.mem_clock_active_mhz, 8000.0)
        self.assertAlmostEqual(rf_unknown.mem_clock_max_mhz, 8500.0)

        # Strix Halo v2 profile loads uma_pool_alpha from vn_profile.backend_quirks (not 0.0).
        strix_path = REPO_ROOT / "profiles" / "strix_halo_v2.json"
        rf_strix = layer_model.load_silicon_roofs(strix_path)
        self.assertTrue(rf_strix.is_unified_memory)
        self.assertAlmostEqual(rf_strix.uma_pool_alpha, 0.18)

    def test_instruction_roofline_sm86_calibration_and_profile_overrides(self) -> None:
        spec = instruction_roofline.GPU_ARCH_SPECS["sm_86"]
        self.assertGreaterEqual(spec.bw_peak_gbps * spec.dram_controller_eff, 880.0)
        self.assertAlmostEqual(spec.vram_latency_ns, 275.9, places=1)

        base = instruction_roofline.predict_instruction_roofline("sm_86", "Q4_K", batch_size=1)
        ovr = instruction_roofline.predict_instruction_roofline(
            "sm_86",
            "Q4_K",
            batch_size=1,
            bw_peak_gbps_override=912.1,
            vram_latency_ns_override=260.0,
        )
        self.assertLess(ovr.w_min_latency_hiding, base.w_min_latency_hiding)

    def test_sensor_forensics_logit_parity_prefix_and_symmetric_tail_floor(self) -> None:
        # Early near-tie flip at token 0 across 8 free-running tokens must flag early_divergence_distorts_top1.
        ref = [{"top_logprobs": [{"id": 1, "logprob": -0.692}, {"id": 2, "logprob": -0.694}]}]
        cand = [{"top_logprobs": [{"id": 2, "logprob": -0.691}, {"id": 1, "logprob": -0.695}]}]
        for idx in range(1, 8):
            ref.append({"top_logprobs": [{"id": 100 + idx, "logprob": -0.05}, {"id": 200 + idx, "logprob": -3.5}]})
            cand.append({"top_logprobs": [{"id": 300 + idx, "logprob": -0.05}, {"id": 400 + idx, "logprob": -3.5}]})

        res = sensor_forensics.compute_logit_parity(ref, cand)
        self.assertEqual(res["first_div_token_idx"], 0)
        self.assertEqual(res["prefix_tokens_scored"], 1)
        self.assertTrue(res["early_divergence_distorts_top1"])
        self.assertEqual(res["classification"], "TIE_BREAK_SAFE")
        self.assertTrue(res["passed"])

    def test_perf_gate_dynamic_rapl_tau_and_full_perf_events(self) -> None:
        self.assertIn("cycles", perf_gate.FULL_PERF_EVENTS)
        self.assertNotIn("cycles:u", perf_gate.FULL_PERF_EVENTS)

        with tempfile.TemporaryDirectory() as td:
            if sys.platform != "win32":
                rapl_dir = Path(td) / "intel-rapl:0"
                rapl_dir.mkdir(parents=True)
                (rapl_dir / "constraint_0_time_window_us").write_text("56000000\n", encoding="utf-8")
                self.assertAlmostEqual(perf_gate.read_rapl_time_window_s(td), 56.0)
            self.assertAlmostEqual(perf_gate.read_rapl_time_window_s(Path(td) / "missing"), 28.0)

        series = [(float(t), 4000.0 if t < 12.0 else 3000.0) for t in range(0, 65, 5)]
        ph = perf_gate.classify_pl1_pl2_phase(series, pl1_tau_s=45.0)
        self.assertAlmostEqual(ph["pl1_tau_s"], 45.0)
        self.assertEqual(ph["power_phase"], "PL1_DECAY")

    def test_doctor_toolchain_as_path_shadowing_detection(self) -> None:
        host_bad = {
            "system": "Linux",
            "ram_total_mib": 32768,
            "ram_available_mib": 24000,
            "rlimit_core": (0, 0),
            "path_as_entries": ["/opt/custom-agent/bin/as", "/usr/bin/as"],
        }
        rep_bad = doctor.run_doctor(host_info=host_bad)
        by_id_bad = {c["id"]: c for c in rep_bad["checks"]}
        self.assertIn("host_toolchain_as_shadow", by_id_bad)
        self.assertEqual(by_id_bad["host_toolchain_as_shadow"]["status"], "WARN")
        self.assertIn("PATH=/usr/bin", by_id_bad["host_toolchain_as_shadow"]["fix_cmd"])

        host_ok = dict(host_bad, path_as_entries=["/usr/bin/as", "/opt/custom-agent/bin/as"])
        rep_ok = doctor.run_doctor(host_info=host_ok)
        self.assertNotIn("host_toolchain_as_shadow", {c["id"] for c in rep_ok["checks"]})

    def test_roofline_probe_multithreaded_host_bw_runs_cleanly(self) -> None:
        bw = roofline_probe.benchmark_host_memory_gbs(array_mib=2, repeats=1, threads=2)
        self.assertGreater(bw, 0.0)

    def test_diagnose_auto_enables_instruction_roofline_when_quant_provided(self) -> None:
        # Signature check: defaults are None so quant_type/layer_dims auto-activate v3.2+ physics.
        import inspect

        sig = inspect.signature(diagnose.compute_gray_box_residual)
        self.assertIsNone(sig.parameters["use_instruction_roofline"].default)
        self.assertIsNone(sig.parameters["apply_tail_wave"].default)

    def test_round3_falsifications_unified_and_mars_wired(self) -> None:
        reg = falsification_ledger.load_falsification_registry()
        self.assertGreaterEqual(reg["count"], 58)
        self.assertEqual(reg["count"], len(falsification_ledger._BUILTIN_FALLBACK_ENTRIES))
        ids = {e["id"] for e in reg["entries"]}
        for expected in (
            "FALS-R3-SM86-I2F-MAGIC-IMMA",
            "FALS-R3-GLOBAL-MMQ-MAX-X-CLAMP",
            "FALS-R3-COLBOUND-K4096-BITBOUND4B",
            "FALS-R3-GDN-FP16-STATE-QUALITY-CLIFF",
            "FALS-R3-LOOPLM-LAST-LOOP-SHARED-KV",
            "FALS-R3-NCU-GRAPH-REPLAY-APPLICATION",
        ):
            self.assertIn(expected, ids)

        mars = evolve.build_mars_negative_constraints(arch="sm_86", max_items=80)
        self.assertIn("FALS-R3-SM86-I2F-MAGIC-IMMA", mars["excluded_ids"])
        self.assertIn("FALS-R3-NCU-GRAPH-REPLAY-APPLICATION", mars["excluded_ids"])


if __name__ == "__main__":
    unittest.main()
