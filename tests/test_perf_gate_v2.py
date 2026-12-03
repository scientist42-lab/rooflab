"""TDD tests for perf_gate v2: /proc/vmstat, RAPL, PL1/PL2 clock phase, and 1k/16k/64k context ladder."""

from __future__ import annotations

import json
import math
import os
import platform
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from rooflab.perf_gate import (
    DEFAULT_CONTEXT_LADDER,
    PerfEventOpenCollector,
    QuiescenceReport,
    build_context_ladder_plan,
    check_host_quiescence,
    classify_pl1_pl2_phase,
    compute_rapl_watts,
    context_ladder_to_dict,
    diagnose_counters,
    diff_vmstat,
    evaluate_observer_overhead,
    perf_report_to_dict,
    read_proc_vmstat,
    read_rapl_snapshot,
    run_context_ladder,
    run_perf_gate,
    wait_for_host_quiescence,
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

    @unittest.skipIf(os.name == "nt", "Linux sysfs RAPL path with colon and POSIX geteuid")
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
            with mock.patch("rooflab.perf_gate.sample_telemetry", return_value=fake_tel):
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

    def test_host_quiescence_check_and_wait_with_pid_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stat_path = root / "stat"
            proc_dir = root / "proc"
            (proc_dir / "4242").mkdir(parents=True)

            # Sequence 1: 40% total busy, ALL from target_pid 4242 -> other_cpu_busy_pct == 0% -> QUIESCENT.
            stat_seq = iter([
                "cpu  100 0 0 900 0 0 0 0 0 0\n",
                "cpu  140 0 0 960 0 0 0 0 0 0\n",
            ])
            pid_seq = iter([
                "4242 (python) R 1 1 1 0 -1 0 0 0 0 0 100 10 0 0 20 0 1 0 100\n",
                "4242 (python) R 1 1 1 0 -1 0 0 0 0 0 135 15 0 0 20 0 1 0 100\n",
            ])

            orig_read = Path.read_text

            def _fake_read_text(path_self: Path, *args, **kwargs):
                if path_self == stat_path:
                    return next(stat_seq)
                if path_self == proc_dir / "4242" / "stat":
                    return next(pid_seq)
                return orig_read(path_self, *args, **kwargs)

            with mock.patch.object(Path, "read_text", _fake_read_text):
                q_ok = check_host_quiescence(
                    sample_s=0.0,
                    max_other_cpu_pct=10.0,
                    max_gpu_util_pct=5.0,
                    target_pid=4242,
                    proc_stat_path=stat_path,
                    proc_root=proc_dir,
                    gpu_util_fn=lambda: 2.0,
                    sleep_fn=lambda _: None,
                )
            self.assertTrue(q_ok.quiescent)
            self.assertEqual(q_ok.verdict, "QUIESCENT")
            self.assertEqual(q_ok.other_cpu_busy_pct, 0.0)
            self.assertEqual(q_ok.gpu_util_pct, 2.0)

            # Sequence 2: 30% non-target CPU noise + 18% GPU util -> VOID_NOISE.
            noisy_stat = iter([
                "cpu  100 0 0 900 0 0 0 0 0 0\n",
                "cpu  130 0 0 970 0 0 0 0 0 0\n",
            ])
            with mock.patch.object(
                Path,
                "read_text",
                lambda path_self, *args, **kwargs: next(noisy_stat)
                if path_self == stat_path
                else orig_read(path_self, *args, **kwargs),
            ):
                q_noisy = check_host_quiescence(
                    sample_s=0.0,
                    max_other_cpu_pct=10.0,
                    max_gpu_util_pct=5.0,
                    proc_stat_path=stat_path,
                    proc_root=proc_dir,
                    gpu_util_fn=lambda: 18.0,
                    sleep_fn=lambda _: None,
                )
            self.assertFalse(q_noisy.quiescent)
            self.assertEqual(q_noisy.verdict, "VOID_NOISE")
            self.assertGreater(q_noisy.other_cpu_busy_pct or 0.0, 10.0)
            self.assertIn("other_cpu_busy_pct", q_noisy.reason)
            self.assertIn("gpu_util_pct", q_noisy.reason)

            # Sequence 3: wait_for_host_quiescence clears on attempt 2.
            wait_stat = iter([
                "cpu  100 0 0 900 0 0 0 0 0 0\n",
                "cpu  135 0 0 965 0 0 0 0 0 0\n",
                "cpu  136 0 0 1064 0 0 0 0 0 0\n",
                "cpu  138 0 0 1162 0 0 0 0 0 0\n",
            ])
            gpu_vals = iter([12.0, 1.5])
            clock_vals = iter([100.0, 100.5, 101.2])
            with mock.patch.object(
                Path,
                "read_text",
                lambda path_self, *args, **kwargs: next(wait_stat)
                if path_self == stat_path
                else orig_read(path_self, *args, **kwargs),
            ):
                q_wait = wait_for_host_quiescence(
                    max_other_cpu_pct=10.0,
                    max_gpu_util_pct=5.0,
                    max_wait_s=5.0,
                    poll_interval_s=0.5,
                    sample_s=0.0,
                    proc_stat_path=stat_path,
                    proc_root=proc_dir,
                    gpu_util_fn=lambda: next(gpu_vals),
                    sleep_fn=lambda _: None,
                    monotonic_fn=lambda: next(clock_vals),
                )
            self.assertTrue(q_wait.quiescent)
            self.assertEqual(q_wait.verdict, "QUIESCENT")
            self.assertEqual(q_wait.attempts, 2)
            self.assertGreater(q_wait.waited_s, 0.0)

            # Sequence 4: missing sensors -> graceful QUIESCENT with sensors_unavailable.
            q_missing = check_host_quiescence(
                sample_s=0.0,
                proc_stat_path=root / "missing_stat",
                gpu_util_fn=lambda: None,
                sleep_fn=lambda _: None,
            )
            self.assertTrue(q_missing.quiescent)
            self.assertEqual(q_missing.reason, "sensors_unavailable")

    def test_perf_event_open_collector_mock_hw_imc_rapl_and_fd_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pmu_root = Path(td)
            imc = pmu_root / "uncore_imc"
            (imc / "format").mkdir(parents=True)
            (imc / "events").mkdir(parents=True)
            (imc / "type").write_text("13\n", encoding="utf-8")
            (imc / "cpumask").write_text("0\n", encoding="utf-8")
            (imc / "format" / "event").write_text("config:0-7\n", encoding="utf-8")
            (imc / "events" / "data_reads").write_text("event=0x01\n", encoding="utf-8")
            (imc / "events" / "data_reads.scale").write_text("6.103515625e-5\n", encoding="utf-8")
            (imc / "events" / "data_reads.unit").write_text("MiB\n", encoding="utf-8")
            (imc / "events" / "data_writes").write_text("event=0x02\n", encoding="utf-8")
            (imc / "events" / "data_writes.scale").write_text("6.103515625e-5\n", encoding="utf-8")
            (imc / "events" / "data_writes.unit").write_text("MiB\n", encoding="utf-8")

            pwr = pmu_root / "power"
            (pwr / "format").mkdir(parents=True)
            (pwr / "events").mkdir(parents=True)
            (pwr / "type").write_text("23\n", encoding="utf-8")
            (pwr / "cpumask").write_text("0\n", encoding="utf-8")
            (pwr / "format" / "event").write_text("config:0-7\n", encoding="utf-8")
            (pwr / "events" / "energy-pkg").write_text("event=0x02\n", encoding="utf-8")
            (pwr / "events" / "energy-pkg.scale").write_text("2.3283064365386962890625e-10\n", encoding="utf-8")
            (pwr / "events" / "energy-pkg.unit").write_text("Joules\n", encoding="utf-8")
            (pwr / "events" / "energy-ram").write_text("event=0x03\n", encoding="utf-8")
            (pwr / "events" / "energy-ram.scale").write_text("2.3283064365386962890625e-10\n", encoding="utf-8")
            (pwr / "events" / "energy-ram.unit").write_text("Joules\n", encoding="utf-8")

            next_fd = 100
            open_fds: dict[int, list[int]] = {}
            counters_seq = {
                (0, 0): [1000, 2_001_000],
                (0, 1): [500, 3_000_500],
                (0, 2): [0, 100_000],
                (0, 3): [0, 5_000],
                (0, 4): [0, 50_000],
                (0, 5): [0, 500],
                (13, 1): [10_000, 100_010_000],
                (13, 2): [20_000, 50_020_000],
                (23, 2): [0, 50 * (1 << 32)],
                (23, 3): [0, 10 * (1 << 32)],
            }
            syscall_nrs: list[int] = []

            def _fake_syscall(nr, attr_ptr, pid, cpu, group_fd, flags):
                nonlocal next_fd
                _ = (pid, cpu, group_fd, flags)
                syscall_nrs.append(int(nr.value))
                attr_obj = getattr(attr_ptr, "_obj")
                key = (int(attr_obj.type), int(attr_obj.config))
                if key not in counters_seq:
                    return -1
                fd = next_fd
                next_fd += 1
                open_fds[fd] = list(counters_seq[key])
                return fd

            def _fake_read(fd: int, size: int) -> bytes:
                _ = size
                val = open_fds[fd].pop(0)
                return struct.pack("Q", val)

            def _fake_close(fd: int) -> None:
                open_fds.pop(fd)

            clock = iter([100.0, 102.0])
            with PerfEventOpenCollector(
                pid=999,
                sys_pmu_root=pmu_root,
                syscall_fn=_fake_syscall,
                read_fd_fn=_fake_read,
                close_fd_fn=_fake_close,
                monotonic_fn=lambda: next(clock),
            ) as col:
                self.assertEqual(col.active_fd_count, 10)
                self.assertTrue(all(nr == 298 for nr in syscall_nrs))
                summary = col.read_summary()

            self.assertEqual(col.active_fd_count, 0)
            self.assertEqual(col.opened_fd_count, 10)
            self.assertEqual(col.closed_fd_count, 10)
            self.assertEqual(open_fds, {})
            self.assertTrue(summary["available"])
            self.assertTrue(summary["hw_available"])
            self.assertTrue(summary["imc_available"])
            self.assertTrue(summary["rapl_available"])
            self.assertEqual(summary["ipc"], 1.5)
            self.assertEqual(summary["cache_miss_rate_pct"], 5.0)
            self.assertEqual(summary["branch_miss_rate_pct"], 1.0)
            self.assertAlmostEqual(summary["ddr4_read_gbps"], 3.2, places=3)
            self.assertAlmostEqual(summary["ddr4_write_gbps"], 1.6, places=3)
            self.assertAlmostEqual(summary["ddr4_total_gbps"], 4.8, places=3)
            self.assertAlmostEqual(summary["rapl_avg_watts"], 25.0, places=2)
            self.assertAlmostEqual(summary["rapl_dram_watts"], 5.0, places=2)

            # EACCES (-1) fallback closes nothing leaked and marks unavailable.
            col_err = PerfEventOpenCollector(
                pid=999,
                sys_pmu_root=pmu_root,
                syscall_fn=lambda *args: -1,
                online_cpus=[0],
            )
            self.assertFalse(col_err.open())
            err_sum = col_err.read_summary(wall_s=1.0)
            col_err.close()
            self.assertFalse(err_sum["available"])
            self.assertEqual(col_err.active_fd_count, 0)
            self.assertEqual(col_err.opened_fd_count, 0)

    def test_run_perf_gate_uses_perf_event_open_when_perf_cli_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_vmstat = root / "vmstat"
            fake_vmstat.write_text("pswpin 0\npswpout 0\npgfault 10\npgmajfault 0\nthp_fault_alloc 0\n", encoding="utf-8")
            missing_rapl = root / "no_powercap"

            fake_pmu = root / "pmu"
            pwr = fake_pmu / "power"
            (pwr / "format").mkdir(parents=True)
            (pwr / "events").mkdir(parents=True)
            (pwr / "type").write_text("23\n", encoding="utf-8")
            (pwr / "cpumask").write_text("0\n", encoding="utf-8")
            (pwr / "format" / "event").write_text("config:0-7\n", encoding="utf-8")
            (pwr / "events" / "energy-pkg").write_text("event=0x02\n", encoding="utf-8")
            (pwr / "events" / "energy-pkg.scale").write_text("2.3283064365386962890625e-10\n", encoding="utf-8")
            (pwr / "events" / "energy-pkg.unit").write_text("Joules\n", encoding="utf-8")

            imc = fake_pmu / "uncore_imc"
            (imc / "format").mkdir(parents=True)
            (imc / "events").mkdir(parents=True)
            (imc / "type").write_text("13\n", encoding="utf-8")
            (imc / "cpumask").write_text("0\n", encoding="utf-8")
            (imc / "format" / "event").write_text("config:0-7\n", encoding="utf-8")
            (imc / "events" / "data_reads").write_text("event=0x01\n", encoding="utf-8")
            (imc / "events" / "data_reads.scale").write_text("6.103515625e-5\n", encoding="utf-8")
            (imc / "events" / "data_reads.unit").write_text("MiB\n", encoding="utf-8")

            fd_seq = 200
            fd_vals: dict[int, list[int]] = {}

            def _sc(nr, attr_ptr, pid, cpu, group_fd, flags):
                nonlocal fd_seq
                _ = (nr, pid, cpu, group_fd, flags)
                attr_obj = getattr(attr_ptr, "_obj")
                key = (int(attr_obj.type), int(attr_obj.config))
                mapping = {
                    (0, 0): [0, 1_000_000],
                    (0, 1): [0, 1_250_000],
                    (13, 1): [0, 25_000_000],
                    (23, 2): [0, 12 * (1 << 32)],
                }
                if key not in mapping:
                    return -1
                fd = fd_seq
                fd_seq += 1
                fd_vals[fd] = list(mapping[key])
                return fd

            col = PerfEventOpenCollector(
                sys_pmu_root=fake_pmu,
                syscall_fn=_sc,
                read_fd_fn=lambda fd, sz: struct.pack("Q", fd_vals[fd].pop(0)),
                close_fd_fn=lambda fd: fd_vals.pop(fd),
            )
            fake_tel = {"gpu_vram_used_mib": 512.0, "cpu_freq_avg_mhz": 3500.0, "cpu_temp_c": 55.0}
            noisy_q = QuiescenceReport(
                quiescent=False,
                verdict="VOID_NOISE",
                other_cpu_busy_pct=24.0,
                gpu_util_pct=1.0,
                waited_s=0.0,
                attempts=1,
                reason="other_cpu_busy_pct=24.00%>10.0%",
            )
            with (
                mock.patch("rooflab.perf_gate.shutil.which", return_value=None),
                mock.patch("rooflab.perf_gate.sample_telemetry", return_value=fake_tel),
                mock.patch("rooflab.perf_gate.check_host_quiescence", return_value=noisy_q),
            ):
                rep = run_perf_gate(
                    [sys.executable, "-c", "sum(range(50000))"],
                    prefer_perf=True,
                    sample_interval_s=0.05,
                    vmstat_path=fake_vmstat,
                    rapl_dir=missing_rapl,
                    check_quiescence=True,
                    peo_collector=col,
                )

            self.assertEqual(rep.returncode, 0)
            self.assertEqual(rep.backend, "perf_event_open")
            self.assertEqual(rep.ipc, 1.25)
            self.assertIsNotNone(rep.ddr4_read_gbps)
            self.assertGreater(rep.ddr4_read_gbps or 0.0, 0.0)
            self.assertEqual(rep.rapl_status, "perf_event_open")
            self.assertGreater(rep.rapl_avg_watts or 0.0, 0.0)
            self.assertEqual(col.active_fd_count, 0)
            self.assertEqual(fd_vals, {})
            self.assertIsNotNone(rep.quiescence)
            self.assertEqual(rep.quiescence["verdict"], "VOID_NOISE")
            self.assertTrue(any("VOID_NOISE" in d for d in rep.diagnostics))
            payload = json.dumps(perf_report_to_dict(rep), allow_nan=False)
            self.assertIn("perf_event_open", payload)

            # Fallback to rusage_fallback when perf CLI is missing and EACCES blocks perf_event_open.
            col_denied = PerfEventOpenCollector(sys_pmu_root=fake_pmu, syscall_fn=lambda *a: -1)
            with (
                mock.patch("rooflab.perf_gate.shutil.which", return_value=None),
                mock.patch("rooflab.perf_gate.sample_telemetry", return_value=fake_tel),
            ):
                rep_fb = run_perf_gate(
                    [sys.executable, "-c", "sum(range(10000))"],
                    prefer_perf=True,
                    sample_interval_s=0.05,
                    vmstat_path=fake_vmstat,
                    rapl_dir=missing_rapl,
                    peo_collector=col_denied,
                )
            self.assertEqual(rep_fb.backend, "rusage_fallback")

    def test_evaluate_observer_overhead_budget_pass_fail_and_validation(self) -> None:
        safe = evaluate_observer_overhead([100.0, 100.2, 100.1], [99.9, 100.1, 100.0], budget_pct=0.3)
        self.assertTrue(safe["passed"])
        self.assertEqual(safe["verdict"], "OBSERVER_SAFE")
        self.assertLessEqual(abs(safe["delta_pct"]), 0.3)

        bad = evaluate_observer_overhead([100.0, 100.0], [98.5, 98.5], budget_pct=0.3)
        self.assertFalse(bad["passed"])
        self.assertEqual(bad["verdict"], "OBSERVER_OVERHEAD_EXCEEDED")
        self.assertAlmostEqual(bad["delta_pct"], -1.5, places=3)

        with self.assertRaises(ValueError):
            evaluate_observer_overhead([], [])
        with self.assertRaises(ValueError):
            evaluate_observer_overhead([100.0], [100.0, 99.0])
        with self.assertRaises(ValueError):
            evaluate_observer_overhead([0.0], [100.0])

    def test_live_bare_metal_perf_event_open_imc_rapl_smoke(self) -> None:
        pmu_root = Path("/sys/bus/event_source/devices")
        paranoid_path = Path("/proc/sys/kernel/perf_event_paranoid")
        has_live_pmus = (
            sys.platform == "linux"
            and platform.machine().lower() in ("x86_64", "amd64")
            and (pmu_root / "uncore_imc").is_dir()
            and (pmu_root / "power").is_dir()
            and paranoid_path.is_file()
        )
        paranoid_val = int(paranoid_path.read_text(encoding="utf-8").strip()) if paranoid_path.is_file() else 99

        with PerfEventOpenCollector(include_hw=True, pid=0) as col:
            if col.active_fd_count > 0:
                _ = sum(i * i for i in range(400_000))
            summary = col.read_summary()

        self.assertEqual(col.active_fd_count, 0)
        self.assertEqual(col.opened_fd_count, col.closed_fd_count)
        if has_live_pmus and paranoid_val <= 0:
            self.assertTrue(summary["hw_available"])
            self.assertTrue(summary["imc_available"])
            self.assertTrue(summary["rapl_available"])
            self.assertIsNotNone(summary["ipc"])
            self.assertGreater(float(summary["ipc"]), 0.0)
            self.assertIsNotNone(summary["ddr4_read_gbps"])
            self.assertTrue(math.isfinite(float(summary["ddr4_read_gbps"])))
            self.assertGreaterEqual(float(summary["ddr4_read_gbps"]), 0.0)
            self.assertIsNotNone(summary["rapl_avg_watts"])
            self.assertTrue(math.isfinite(float(summary["rapl_avg_watts"])))
            self.assertGreater(float(summary["rapl_avg_watts"]), 0.0)


if __name__ == "__main__":
    unittest.main()
