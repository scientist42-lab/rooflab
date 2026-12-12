"""Regression unit tests for 2026-12-12 P0 Rooflab audit remediation.

Covers:
  1. discover.py regime-mismatch guard (speculative / batched / >105% B=1 ceiling)
  2. doctor.py idle-P0 false-PASS guard (WARN on idle util < 5% and VRAM < 256 MiB)
  3. api_bench.py bimodal ITL p95/p50 tracking across ALL concurrency levels
  4. stats_gate.py Holm-Bonferroni adjustment, Cliff's delta, and time-weighted op BW distribution
  5. sanitizer_gate.py 3-tool compute-sanitizer parser, runner, and CLI wiring
  6. roofline_probe.py NVML util/energy fallback schema and cli.py report --speculative --batch-size
"""

from __future__ import annotations

import contextlib
import io
import json
import unittest
from types import SimpleNamespace
from unittest import mock

from rooflab import api_bench, cli, discover, doctor, roofline_probe, sanitizer_gate, stats_gate


class TestP0AuditRemediation(unittest.TestCase):
    def test_discover_regime_mismatch_guard_blocks_false_silicon_wall(self) -> None:
        # Speculative decode (666.86 t/s vs 194 t/s B=1 ceiling = 343.8%)
        self.assertEqual(
            discover.classify_headroom_status(343.8, is_speculative=True, batch_size=1),
            "REGIME_MISMATCH_SPECULATIVE",
        )
        # Over-105% without explicit flags still flags regime mismatch, never AT_SILICON_WALL
        self.assertEqual(
            discover.classify_headroom_status(150.0),
            "REGIME_MISMATCH_OVER_100PCT",
        )
        # Batched decode (B=16) flags batched mismatch when above 105%
        self.assertEqual(
            discover.classify_headroom_status(210.0, batch_size=16),
            "REGIME_MISMATCH_BATCHED",
        )
        # True B=1 decode at 96% remains AT_SILICON_WALL
        self.assertEqual(
            discover.classify_headroom_status(96.0, is_speculative=False, batch_size=1),
            "AT_SILICON_WALL",
        )

        # compute_measured_ceiling_target emits regime_warning + REGIME_MISMATCH_SPECULATIVE
        tgt = discover.compute_measured_ceiling_target(
            vram_stream_gbps=905.9,
            active_weight_mib=4670.0,
            measured_tps=666.86,
            is_speculative=True,
            batch_size=1,
        )
        self.assertEqual(tgt["headroom_status"], "REGIME_MISMATCH_SPECULATIVE")
        self.assertIsNotNone(tgt["regime_warning"])
        self.assertIn("speculative", str(tgt["regime_warning"]).lower())

    def test_doctor_idle_p0_emits_warn_while_loaded_p0_passes(self) -> None:
        # Idle P0 snapshot (util=0%, vram=14 MiB) MUST emit WARN (unverified)
        idle_gpu = [
            {
                "index": 0,
                "name": "NVIDIA GeForce RTX 3090",
                "pstate": 0,
                "pstate_label": "P0",
                "clock_sm_mhz": 1700,
                "clock_mem_mhz": 9501,
                "max_clock_mem_mhz": 9501,
                "power_w": 24.5,
                "power_limit_w": 330.0,
                "default_power_limit_w": 350.0,
                "temp_c": 38,
                "vram_used_mib": 14,
                "vram_total_mib": 24576,
                "gpu_util_pct": 0.0,
            }
        ]
        checks = doctor._check_nvidia_gpus(
            idle_gpu, nvml_info=None, use_host_nvml=False, smi_extra={}
        )
        pstate_chk = next(c for c in checks if c["id"].endswith("_p2_clamp"))
        self.assertEqual(pstate_chk["status"], "WARN")
        self.assertIn("idle", pstate_chk["measured"].lower())

        # Active loaded P0 snapshot (util=88%, vram=18000 MiB) MUST PASS
        active_gpu = [
            dict(idle_gpu[0], gpu_util_pct=88.0, vram_used_mib=18000, power_w=325.0)
        ]
        checks_act = doctor._check_nvidia_gpus(
            active_gpu, nvml_info=None, use_host_nvml=False, smi_extra={}
        )
        pstate_act = next(c for c in checks_act if c["id"].endswith("_p2_clamp"))
        self.assertEqual(pstate_act["status"], "PASS")

    def test_api_bench_tracks_bimodal_itl_across_all_concurrencies(self) -> None:
        # c=1 is steady (ratio 1.05x), c=2 has severe bimodal jitter (ratio 2.0x)
        levels = [
            api_bench.ConcurrencyLevelSummary(
                concurrency=1,
                requests_total=4,
                requests_ok=4,
                requests_failed=0,
                level_wall_s=2.0,
                total_output_tokens=100,
                ttft_p50_ms=40.0,
                ttft_p95_ms=45.0,
                itl_p50_ms=20.0,
                itl_p95_ms=21.0,
                per_stream_decode_tps=50.0,
                aggregate_tps=50.0,
                scaling_vs_c1=1.0,
            ),
            api_bench.ConcurrencyLevelSummary(
                concurrency=2,
                requests_total=4,
                requests_ok=4,
                requests_failed=0,
                level_wall_s=2.2,
                total_output_tokens=190,
                ttft_p50_ms=60.0,
                ttft_p95_ms=90.0,
                itl_p50_ms=22.0,
                itl_p95_ms=44.0,
                per_stream_decode_tps=44.0,
                aggregate_tps=88.0,
                scaling_vs_c1=1.76,
            ),
        ]
        cl = api_bench.classify_roofline_verdict(levels, {"min_free_vram_mib": 4096.0})
        self.assertAlmostEqual(cl["itl_p95_to_p50"], 1.05, places=3)
        self.assertAlmostEqual(cl["itl_p95_to_p50_by_c"]["1"], 1.05, places=3)
        self.assertAlmostEqual(cl["itl_p95_to_p50_by_c"]["2"], 2.0, places=3)
        self.assertAlmostEqual(cl["itl_p95_to_p50_max"], 2.0, places=3)
        self.assertTrue(cl["bimodal_itl_warning"])

    def test_stats_gate_holm_cliffs_delta_and_bw_distribution(self) -> None:
        # Holm-Bonferroni step-down adjustment
        hb = stats_gate.holm_bonferroni_adjust([0.005, 0.02, 0.04, 0.50])
        self.assertEqual(hb["m"], 4)
        self.assertAlmostEqual(hb["adjusted_p"][0], 0.02, places=6)
        self.assertAlmostEqual(hb["adjusted_p"][1], 0.06, places=6)
        self.assertAlmostEqual(hb["adjusted_p"][2], 0.08, places=6)
        self.assertAlmostEqual(hb["adjusted_p"][3], 0.50, places=6)
        self.assertEqual(hb["rejected"], [True, False, False, False])

        # Unsorted input preserves original index order and monotonicity
        hb2 = stats_gate.holm_bonferroni_adjust([0.20, 0.01, 0.03])
        self.assertAlmostEqual(hb2["adjusted_p"][1], 0.03, places=6)
        self.assertAlmostEqual(hb2["adjusted_p"][2], 0.06, places=6)
        self.assertAlmostEqual(hb2["adjusted_p"][0], 0.20, places=6)

        # Cliff's delta: complete dominance -> +1.0 (large), identical -> 0.0 (negligible)
        cd_pos = stats_gate.cliffs_delta([10.0, 11.0, 12.0], [20.0, 21.0, 22.0])
        self.assertAlmostEqual(cd_pos["delta"], 1.0, places=4)
        self.assertEqual(cd_pos["magnitude"], "large")

        cd_zero = stats_gate.cliffs_delta([10.0, 10.0], [10.0, 10.0])
        self.assertAlmostEqual(cd_zero["delta"], 0.0, places=4)
        self.assertEqual(cd_zero["magnitude"], "negligible")

        # Time-weighted op BW distribution (valleys vs saturated peak)
        ops = [
            {"op_name": "dead_norm", "dur_us": 20.0, "bytes_phys": 0},
            {"op_name": "low_kv", "dur_us": 30.0, "bytes_phys": 3_000_000},      # 100 GB/s (10% roof)
            {"op_name": "high_gemv", "dur_us": 50.0, "bytes_phys": 45_000_000},  # 900 GB/s (90% roof)
        ]
        dist = stats_gate.summarize_op_bw_distribution(ops, stream_gbps=1000.0)
        self.assertEqual(dist["n_ops"], 3)
        self.assertAlmostEqual(dist["total_us"], 100.0, places=2)
        self.assertAlmostEqual(dist["valley_time_pct"]["dead_lt10"], 20.0, places=2)
        self.assertAlmostEqual(dist["valley_time_pct"]["low_10_50"], 30.0, places=2)
        self.assertAlmostEqual(dist["valley_time_pct"]["high_ge75"], 50.0, places=2)
        self.assertAlmostEqual(dist["bw_quantiles_gbps"]["p90"], 900.0, places=2)

    def test_sanitizer_gate_parser_and_mocked_runner_and_cli(self) -> None:
        p_mem = sanitizer_gate.parse_sanitizer_output(
            "memcheck", "========= ERROR SUMMARY: 0 errors\n", ""
        )
        self.assertEqual(p_mem["errors"], 0)
        self.assertIsNone(p_mem["hazards"])

        p_race_fail = sanitizer_gate.parse_sanitizer_output(
            "racecheck",
            "========= RACECHECK SUMMARY: 2 hazards displayed (2 errors, 0 warnings)\n",
            "",
        )
        self.assertEqual(p_race_fail["hazards"], 2)
        self.assertEqual(p_race_fail["errors"], 2)

        p_sync = sanitizer_gate.parse_sanitizer_output(
            "synccheck", "========= SYNCCHECK SUMMARY: 0 errors\n", ""
        )
        self.assertEqual(p_sync["errors"], 0)

        def fake_runner(argv, **kwargs):
            tool = argv[argv.index("--tool") + 1]
            if tool == "memcheck":
                out = "========= ERROR SUMMARY: 0 errors\n"
            elif tool == "racecheck":
                out = "========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)\n"
            else:
                out = "========= SYNCCHECK SUMMARY: 0 errors\n"
            return SimpleNamespace(returncode=0, stdout=out, stderr="")

        with mock.patch.object(sanitizer_gate, "find_compute_sanitizer", return_value="/fake/compute-sanitizer"):
            rep = sanitizer_gate.run_sanitizer_gate(
                ["/fake/kernel_bench"],
                runner=fake_runner,
            )
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["verdict"], "PASS")
        self.assertEqual([r["tool"] for r in rep["results"]], ["memcheck", "racecheck", "synccheck"])

        # CLI wiring test
        buf = io.StringIO()
        with mock.patch.object(sanitizer_gate, "run_sanitizer_gate", return_value=rep):
            with contextlib.redirect_stdout(buf):
                rc = cli.main(["sanitizer", "--cmd", "/fake/kernel_bench", "--json"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["verdict"], "PASS")

    def test_nvml_telemetry_fields_schema_and_cli_report_speculative_flag(self) -> None:
        # Check probe_nvml_device_telemetry gracefully populates util/energy keys when NVML absent
        def _fail_loader(_name: str):
            raise OSError("no nvml")

        snap = roofline_probe.probe_nvml_device_telemetry(0, lib_loader=_fail_loader)
        self.assertFalse(snap["available"])
        self.assertIn("gpu_util_pct", snap)
        self.assertIn("mem_util_pct", snap)
        self.assertIn("total_energy_mj", snap)

        # CLI report --speculative --batch-size forwards into run_discover (mocking host doctor/fit)
        fake_rep = {"schema_version": "4.0.0", "verdict": "OK"}
        with (
            mock.patch.object(doctor, "run_doctor", return_value={"status": "PASS", "checks": []}),
            mock.patch("rooflab.model_fit.run_fit_matrix", return_value={"models": []}),
            mock.patch.object(discover, "run_discover", return_value=fake_rep) as m_disc,
        ):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli.main(
                    [
                        "report",
                        "--measured-tps",
                        "666.86",
                        "--speculative",
                        "--batch-size",
                        "16",
                        "--json",
                    ]
                )
        self.assertEqual(rc, 0)
        self.assertTrue(m_disc.call_args.kwargs["is_speculative"])
        self.assertEqual(m_disc.call_args.kwargs["batch_size"], 16)


if __name__ == "__main__":
    unittest.main()
