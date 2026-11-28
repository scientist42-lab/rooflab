"""TDD tests for perf_gate v2: /proc/vmstat, RAPL, PL1/PL2 clock phase, and 1k/16k/64k context ladder."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from orion_opt_lab.perf_gate import (
    DEFAULT_CONTEXT_LADDER,
    build_context_ladder_plan,
    classify_pl1_pl2_phase,
    compute_rapl_watts,
    context_ladder_to_dict,
    diagnose_counters,
    diff_vmstat,
    perf_report_to_dict,
    read_proc_vmstat,
    read_rapl_snapshot,
    run_context_ladder,
    run_perf_gate,
)


class TestPerfGateV2(unittest.TestCase):
    def test_vmstat_parse_and_diff(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p0 = Path(td) / "vmstat_before"
            p1 = Path(td) / "vmstat_after"
            p0.write_text(
                "\n".join([
                    "nr_free_pages 500000",
                    "pswpin 100",
                    "pswpout 200",
                    "pgfault 10000",
                    "pgmajfault 12",
                    "pgsteal_kswapd 300",
                    "pgsteal_direct 20",
                    "compact_stall 5",
                    "thp_fault_alloc 40",
                ]) + "\n",
                encoding="utf-8",
            )
            p1.write_text(
                "\n".join([
                    "nr_free_pages 495000",
                    "pswpin 103",
                    "pswpout 207",
                    "pgfault 14500",
                    "pgmajfault 75",
                    "pgsteal_kswapd 340",
                    "pgsteal_direct 30",
                    "compact_stall 8",
                    "thp_fault_alloc 190",
                ]) + "\n",
                encoding="utf-8",
            )
            before = read_proc_vmstat(p0)
            after = read_proc_vmstat(p1)
            delta = diff_vmstat(before, after)

            self.assertEqual(delta["pswpin_delta"], 3)
            self.assertEqual(delta["pswpout_delta"], 7)
            self.assertEqual(delta["pgfault_delta"], 4500)
            self.assertEqual(delta["pgmajfault_delta"], 63)
            self.assertEqual(delta["pgsteal_kswapd_delta"], 40)
            self.assertEqual(delta["pgsteal_direct_delta"], 10)
            self.assertEqual(delta["pgsteal_delta"], 50)
            self.assertEqual(delta["compact_stall_delta"], 3)
            self.assertEqual(delta["thp_fault_alloc_delta"], 150)

            # Missing file returns empty dict cleanly
            self.assertEqual(read_proc_vmstat(Path(td) / "missing_vmstat"), {})
            self.assertEqual(diff_vmstat({}, after), {})

    def test_rapl_permission_denied_and_wraparound(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rapl_dir = Path(td) / "intel-rapl:0"
            rapl_dir.mkdir()
            (rapl_dir / "constraint_0_power_limit_uw").write_text("45000000\n", encoding="utf-8")
            (rapl_dir / "constraint_1_power_limit_uw").write_text("78000000\n", encoding="utf-8")
            (rapl_dir / "max_energy_range_uj").write_text("1000000000\n", encoding="utf-8")
            energy_file = rapl_dir / "energy_uj"
            energy_file.write_text("950000000\n", encoding="utf-8")

            # Readable + wrap-around case: 950M -> 50M across 1000M max range = 100M uJ in 2.0s = 50.0 W
            snap0 = read_rapl_snapshot(rapl_dir)
            self.assertEqual(snap0["status"], "ok")
            self.assertEqual(snap0["pl1_limit_w"], 45.0)
            self.assertEqual(snap0["pl2_limit_w"], 78.0)
            self.assertEqual(snap0["energy_uj"], 950000000)

            energy_file.write_text("50000000\n", encoding="utf-8")
            snap1 = read_rapl_snapshot(rapl_dir)
            watts = compute_rapl_watts(snap0, snap1, wall_s=2.0)
            self.assertEqual(watts, 50.0)

            # Negative jump without max_energy_range_uj returns None cleanly
            self.assertIsNone(
                compute_rapl_watts(
                    {"status": "ok", "energy_uj": 500, "max_energy_range_uj": None},
                    {"status": "ok", "energy_uj": 100, "max_energy_range_uj": None},
                    wall_s=1.0,
                )
            )

            # PermissionError fallback (Linux 0400 root:root on energy_uj): never crashes, PL1/PL2 still read
            if os.geteuid() != 0:
                energy_file.chmod(0o000)
                try:
                    denied = read_rapl_snapshot(rapl_dir)
                    self.assertEqual(denied["status"], "permission_denied")
                    self.assertIsNone(denied["energy_uj"])
                    self.assertEqual(denied["pl1_limit_w"], 45.0)
                    self.assertEqual(denied["pl2_limit_w"], 78.0)
                    self.assertIsNone(compute_rapl_watts(denied, denied, wall_s=2.0))
                finally:
                    energy_file.chmod(0o644)

            # Unavailable directory
            unavail = read_rapl_snapshot(Path(td) / "nonexistent_rapl")
            self.assertEqual(unavail["status"], "unavailable")
            self.assertIsNone(unavail["pl1_limit_w"])

    def test_pl1_pl2_clock_phase_classifier_and_diagnostics(self) -> None:
        # 40s run: 0..10s PL2 burst at 4000 MHz, 28..40s PL1 sustained droop at 3100 MHz
        series = [
            (0.0, 4000.0),
            (3.0, 4020.0),
            (6.0, 3980.0),
            (9.0, 4000.0),
            (18.0, 3600.0),
            (28.5, 3120.0),
            (32.0, 3100.0),
            (36.0, 3080.0),
            (40.0, 3100.0),
        ]
        phase = classify_pl1_pl2_phase(series, pl1_limit_w=45.0, rapl_avg_watts=44.2)
        self.assertEqual(phase["pl2_burst_mhz"], 4000.0)
        self.assertEqual(phase["pl1_sustained_mhz"], 3100.0)
        self.assertEqual(phase["pl1_retention_ratio"], 0.775)
        self.assertEqual(phase["power_phase"], "PL1_DECAY")

        # Steady boost run (ratio >= 0.95)
        steady_series = [(0.0, 3800.0), (5.0, 3810.0), (15.0, 3790.0), (30.0, 3780.0), (38.0, 3780.0)]
        steady = classify_pl1_pl2_phase(steady_series, pl1_limit_w=45.0, rapl_avg_watts=32.0)
        self.assertGreaterEqual(steady["pl1_retention_ratio"], 0.95)
        self.assertEqual(steady["power_phase"], "STEADY_BOOST")

        # Edge cases: empty and single-sample series
        self.assertEqual(classify_pl1_pl2_phase([])["power_phase"], "UNKNOWN")
        single = classify_pl1_pl2_phase([(0.0, 3500.0)])
        self.assertEqual(single["power_phase"], "SHORT_RUN")
        self.assertEqual(single["pl1_retention_ratio"], 1.0)

        # diagnose_counters flags vmstat swap, major faults, THP alloc, PL1 decay, RAPL clamp
        _, _, _, diags = diagnose_counters(
            {},
            wall_time_s=40.0,
            involuntary_ctx_sw=10,
            cpu_min_mhz=3080.0,
            cpu_max_mhz=4020.0,
            gpu_min_mhz=1518.0,
            gpu_max_mhz=1518.0,
            vmstat_delta={
                "pswpin_delta": 2,
                "pswpout_delta": 0,
                "pgmajfault_delta": 80,
                "thp_fault_alloc_delta": 140,
            },
            rapl_avg_watts=44.2,
            rapl_pl1_limit_w=45.0,
            pl1_retention_ratio=0.775,
        )
        joined = " ".join(diags)
        self.assertIn("HOST_SWAP_ACTIVITY", joined)
        self.assertIn("MAJOR_PAGE_FAULTS", joined)
        self.assertIn("THP_ALLOC_PRESSURE", joined)
        self.assertIn("PL1_POWER_DECAY", joined)
        self.assertIn("RAPL_PL1_CLAMPED", joined)

    def test_context_ladder_plan_clamping_and_hard_gates(self) -> None:
        self.assertEqual(DEFAULT_CONTEXT_LADDER, (1024, 16384, 65536))

        # 128k context: all 3 points exact
        plan_128k = build_context_ladder_plan(131072)
        self.assertEqual([p["effective_prompt_tokens"] for p in plan_128k], [1024, 16384, 65536])
        self.assertTrue(all(p["skipped_reason"] is None for p in plan_128k))

        # 32k context: 1k, 16k exact, 64k clamped once to 32768 - 128 - 64 = 32576
        plan_32k = build_context_ladder_plan(32768)
        self.assertEqual([p["effective_prompt_tokens"] for p in plan_32k], [1024, 16384, 32576])
        self.assertEqual(plan_32k[2]["clamped_from"], 65536)
        self.assertIsNone(plan_32k[2]["skipped_reason"])

        # 16k context: 1k exact, 16k clamped to 16192, 64k skipped
        plan_16k = build_context_ladder_plan(16384)
        self.assertEqual(plan_16k[0]["effective_prompt_tokens"], 1024)
        self.assertEqual(plan_16k[1]["effective_prompt_tokens"], 16192)
        self.assertEqual(plan_16k[1]["clamped_from"], 16384)
        self.assertEqual(plan_16k[2]["skipped_reason"], "exceeds_preset_ctx_limit")

        # Runner-injectable context ladder: passing case
        def mock_eval_ok(prompt_tokens: int) -> dict[str, object]:
            tg = 20.0 - 2.0 * (prompt_tokens / 16384.0)
            return {
                "pp_tps": 180.0,
                "tg_tps": tg,
                "ms_per_eval": 1000.0 / tg,
                "peak_vram_mib": 3200.0 + 100.0 * (prompt_tokens / 16384.0),
                "vm_swap_kb": 0,
                "vmstat_delta": {"pswpin_delta": 0, "pswpout_delta": 0, "pgmajfault_delta": 0},
                "pl1_retention_ratio": 0.96,
            }

        rep_ok = run_context_ladder("inkling2-q4km-128k-solo", 131072, mock_eval_ok, vram_cap_mib=3900.0)
        self.assertTrue(rep_ok.all_hard_gates_passed)
        self.assertEqual(len(rep_ok.points), 3)
        self.assertIsNotNone(rep_ok.tg_decay_pct_per_16k)
        self.assertGreater(rep_ok.tg_decay_pct_per_16k, 9.0)
        # Strict finite JSON check
        encoded = json.dumps(context_ladder_to_dict(rep_ok), allow_nan=False)
        self.assertIn("inkling2-q4km-128k-solo", encoded)

        # Runner-injectable context ladder: failing VRAM + swap hard gates at 64k
        def mock_eval_fail(prompt_tokens: int) -> dict[str, object]:
            high = prompt_tokens >= 65536
            return {
                "pp_tps": 150.0,
                "tg_tps": 14.0 if high else 20.0,
                "ms_per_eval": 71.4 if high else 50.0,
                "peak_vram_mib": 3960.0 if high else 3300.0,
                "vm_swap_kb": 4096 if high else 0,
                "vmstat_delta": {"pswpin_delta": 5 if high else 0, "pswpout_delta": 0},
            }

        rep_fail = run_context_ladder("test-preset-128k", 131072, mock_eval_fail, vram_cap_mib=3900.0)
        self.assertFalse(rep_fail.all_hard_gates_passed)
        self.assertTrue(rep_fail.points[0].passed_hard_gates)
        self.assertFalse(rep_fail.points[2].passed_hard_gates)
        v_text = " ".join(rep_fail.points[2].violations)
        self.assertIn("VRAM_CAP_EXCEEDED", v_text)
        self.assertIn("PROCESS_VMSWAP_VIOLATION", v_text)
        self.assertIn("HOST_SWAP_ACTIVITY", v_text)

    def test_run_perf_gate_populates_v2_fields_and_strict_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_vmstat = Path(td) / "vmstat"
            fake_vmstat.write_text("pswpin 10\npswpout 20\npgfault 100\npgmajfault 2\nthp_fault_alloc 0\n", encoding="utf-8")
            fake_rapl = Path(td) / "rapl"
            fake_rapl.mkdir()
            (fake_rapl / "constraint_0_power_limit_uw").write_text("45000000\n", encoding="utf-8")
            (fake_rapl / "constraint_1_power_limit_uw").write_text("78000000\n", encoding="utf-8")
            (fake_rapl / "max_energy_range_uj").write_text("1000000000\n", encoding="utf-8")
            (fake_rapl / "energy_uj").write_text("1000000\n", encoding="utf-8")

            from unittest import mock

            fake_tel = {"gpu_vram_used_mib": 1200.0, "cpu_freq_avg_mhz": 3600.0, "cpu_temp_c": 58.0}
            with mock.patch("orion_opt_lab.perf_gate.sample_telemetry", return_value=fake_tel):
                rep = run_perf_gate(
                    [sys.executable, "-c", "sum(range(50000))"],
                    prefer_perf=False,
                    sample_interval_s=0.05,
                    vmstat_path=fake_vmstat,
                    rapl_dir=fake_rapl,
                )
            self.assertEqual(rep.returncode, 0)
            self.assertEqual(rep.rapl_status, "ok")
            self.assertEqual(rep.rapl_pl1_limit_w, 45.0)
            self.assertEqual(rep.rapl_pl2_limit_w, 78.0)
            self.assertEqual(rep.vmstat_delta["pswpin_delta"], 0)
            payload = perf_report_to_dict(rep)
            serialized = json.dumps(payload, allow_nan=False)
            self.assertIn("vmstat_delta", serialized)
            self.assertIn("rapl_status", serialized)
            self.assertIn("cpu_pl1_retention_ratio", serialized)


if __name__ == "__main__":
    unittest.main()
