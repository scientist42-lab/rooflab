"""Cross-OS unit tests for rooflab.sensor_forensics and sensors/valleys CLI commands.

Runs cleanly on Linux, macOS, and Windows with zero GPU and zero external dependencies.
"""

from __future__ import annotations

import ctypes
import io
import json
import math
import os
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from typing import Any
from unittest import mock

import rooflab
from rooflab import cli
from rooflab.sensor_forensics import (
    NVML_CLOCK_MEM,
    NVML_CLOCK_SM,
    NVML_PCIE_UTIL_RX_BYTES,
    NVML_PCIE_UTIL_TX_BYTES,
    NVML_REASON_HW_THERMAL,
    NVML_REASON_SW_POWER_CAP,
    HostBusAndSchedSensor,
    NvmlHardwareSensor,
    compute_bandwidth_valleys,
    compute_logit_parity,
    compute_rapl_delta_uj,
    compute_tail_wave_efficiency,
    decode_throttle_reasons,
    probe_all_sensors,
    render_sensors_ascii,
    render_valleys_ascii,
)


def _deref_ctypes(ptr: Any) -> Any:
    """Extract the underlying ctypes object from a ctypes.byref() argument."""
    return ptr._obj


class _FakeNvmlLib:
    """In-memory mock of libnvidia-ml.so.1 / nvml.dll for cross-OS unit testing."""

    def __init__(
        self,
        *,
        name: str = "Mock RTX 3090",
        bus_id: str = "00000000:3D:00.0",
        energy_rc: int = 0,
        energy_values_mj: list[int] | None = None,
        power_mw: int = 285000,
        power_limit_mw: int = 350000,
        temp_c: int = 64,
        gpu_util: int = 92,
        mem_util: int = 88,
        sm_mhz: int = 1860,
        mem_mhz: int = 9501,
        mem_max_mhz: int = 9751,
        pstate: int = 2,
        pcie_gen: int = 3,
        pcie_gen_max: int = 4,
        pcie_width: int = 4,
        pcie_width_max: int = 16,
        pcie_tx_kbps: int = 1200000,
        pcie_rx_kbps: int = 800000,
        pcie_replays: int = 3,
        throttle_mask: int = NVML_REASON_SW_POWER_CAP,
    ) -> None:
        self.name = name
        self.bus_id = bus_id
        self.energy_rc = energy_rc
        self._energy_seq = list(energy_values_mj if energy_values_mj is not None else [500000, 500000, 564000])
        self._energy_idx = 0
        self.power_mw = power_mw
        self.power_limit_mw = power_limit_mw
        self.temp_c = temp_c
        self.gpu_util = gpu_util
        self.mem_util = mem_util
        self.sm_mhz = sm_mhz
        self.mem_mhz = mem_mhz
        self.mem_max_mhz = mem_max_mhz
        self.pstate = pstate
        self.pcie_gen = pcie_gen
        self.pcie_gen_max = pcie_gen_max
        self.pcie_width = pcie_width
        self.pcie_width_max = pcie_width_max
        self.pcie_tx_kbps = pcie_tx_kbps
        self.pcie_rx_kbps = pcie_rx_kbps
        self.pcie_replays = pcie_replays
        self.throttle_mask = throttle_mask
        self.shutdown_called = False

    def nvmlInit_v2(self) -> int:
        return 0

    def nvmlShutdown(self) -> int:
        self.shutdown_called = True
        return 0

    def nvmlDeviceGetHandleByIndex_v2(self, idx: Any, out_ptr: Any) -> int:
        _ = idx
        _deref_ctypes(out_ptr).value = 0x1234
        return 0

    def nvmlDeviceGetName(self, h: Any, buf: Any, length: Any) -> int:
        _ = (h, length)
        buf.value = self.name.encode("utf-8")
        return 0

    def nvmlDeviceGetPciInfo_v3(self, h: Any, out_ptr: Any) -> int:
        _ = h
        info = _deref_ctypes(out_ptr)
        info.busId = self.bus_id.encode("ascii")
        return 0

    def nvmlDeviceGetTotalEnergyConsumption(self, h: Any, out_ptr: Any) -> int:
        _ = h
        if self.energy_rc != 0:
            return self.energy_rc
        val = self._energy_seq[min(self._energy_idx, len(self._energy_seq) - 1)]
        self._energy_idx += 1
        _deref_ctypes(out_ptr).value = val
        return 0

    def nvmlDeviceGetPowerUsage(self, h: Any, out_ptr: Any) -> int:
        _ = h
        _deref_ctypes(out_ptr).value = self.power_mw
        return 0

    def nvmlDeviceGetPowerManagementLimit(self, h: Any, out_ptr: Any) -> int:
        _ = h
        _deref_ctypes(out_ptr).value = self.power_limit_mw
        return 0

    def nvmlDeviceGetTemperature(self, h: Any, sensor_type: Any, out_ptr: Any) -> int:
        _ = (h, sensor_type)
        _deref_ctypes(out_ptr).value = self.temp_c
        return 0

    def nvmlDeviceGetUtilizationRates(self, h: Any, out_ptr: Any) -> int:
        _ = h
        ut = _deref_ctypes(out_ptr)
        ut.gpu = self.gpu_util
        ut.memory = self.mem_util
        return 0

    def nvmlDeviceGetClockInfo(self, h: Any, clock_type: Any, out_ptr: Any) -> int:
        _ = h
        ct = int(clock_type.value)
        if ct == NVML_CLOCK_SM:
            _deref_ctypes(out_ptr).value = self.sm_mhz
            return 0
        if ct == NVML_CLOCK_MEM:
            _deref_ctypes(out_ptr).value = self.mem_mhz
            return 0
        return 1

    def nvmlDeviceGetMaxClockInfo(self, h: Any, clock_type: Any, out_ptr: Any) -> int:
        _ = h
        if int(clock_type.value) == NVML_CLOCK_MEM:
            _deref_ctypes(out_ptr).value = self.mem_max_mhz
            return 0
        return 1

    def nvmlDeviceGetPerformanceState(self, h: Any, out_ptr: Any) -> int:
        _ = h
        _deref_ctypes(out_ptr).value = self.pstate
        return 0

    def nvmlDeviceGetCurrPcieLinkGeneration(self, h: Any, out_ptr: Any) -> int:
        _ = h
        _deref_ctypes(out_ptr).value = self.pcie_gen
        return 0

    def nvmlDeviceGetMaxPcieLinkGeneration(self, h: Any, out_ptr: Any) -> int:
        _ = h
        _deref_ctypes(out_ptr).value = self.pcie_gen_max
        return 0

    def nvmlDeviceGetCurrPcieLinkWidth(self, h: Any, out_ptr: Any) -> int:
        _ = h
        _deref_ctypes(out_ptr).value = self.pcie_width
        return 0

    def nvmlDeviceGetMaxPcieLinkWidth(self, h: Any, out_ptr: Any) -> int:
        _ = h
        _deref_ctypes(out_ptr).value = self.pcie_width_max
        return 0

    def nvmlDeviceGetPcieThroughput(self, h: Any, counter: Any, out_ptr: Any) -> int:
        _ = h
        c = int(counter.value)
        if c == NVML_PCIE_UTIL_TX_BYTES:
            _deref_ctypes(out_ptr).value = self.pcie_tx_kbps
            return 0
        if c == NVML_PCIE_UTIL_RX_BYTES:
            _deref_ctypes(out_ptr).value = self.pcie_rx_kbps
            return 0
        return 1

    def nvmlDeviceGetPcieReplayCounter(self, h: Any, out_ptr: Any) -> int:
        _ = h
        _deref_ctypes(out_ptr).value = self.pcie_replays
        return 0

    def nvmlDeviceGetCurrentClocksEventReasons(self, h: Any, out_ptr: Any) -> int:
        _ = h
        _deref_ctypes(out_ptr).value = self.throttle_mask
        return 0


class TestNvmlHardwareSensor(unittest.TestCase):
    def test_mocked_full_snapshot_and_energy_window(self) -> None:
        # Sequence: open() probe -> begin_energy_window -> end_energy_window -> read_snapshot
        fake = _FakeNvmlLib(
            energy_values_mj=[100000, 100000, 164000, 164500],
            throttle_mask=NVML_REASON_SW_POWER_CAP | NVML_REASON_HW_THERMAL,
        )
        clocks = iter([10.0, 12.0])
        with NvmlHardwareSensor(
            device_index=0,
            cuda_selector="0",
            lib_loader=lambda _name: fake,
            platform_name="linux",
            monotonic_fn=lambda: next(clocks),
        ) as sensor:
            self.assertTrue(sensor.available)
            self.assertTrue(sensor.energy_supported)
            self.assertEqual(sensor.energy_rc, 0)

            start = sensor.begin_energy_window()
            self.assertEqual(start["start_mj"], 100000)
            win = sensor.end_energy_window(tokens=128)
            self.assertTrue(win["valid"])
            self.assertEqual(win["delta_mj"], 64000)
            self.assertAlmostEqual(win["joules"], 64.0, places=4)
            self.assertAlmostEqual(win["j_per_tok"], 0.5, places=4)
            self.assertAlmostEqual(win["avg_watts"], 32.0, places=3)

            snap = sensor.read_snapshot()
            self.assertEqual(snap["name"], "Mock RTX 3090")
            self.assertEqual(snap["pci_bus_id"], "0000:3d:00.0")
            self.assertEqual(snap["energy_mj"], 164500)
            self.assertEqual(snap["pcie_tx_kbps"], 1200000)
            self.assertEqual(snap["pcie_rx_kbps"], 800000)
            self.assertEqual(snap["pcie_replay_counter"], 3)
            self.assertTrue(snap["pcie_downgraded"])
            self.assertTrue(snap["p2_mem_clamped"])
            self.assertEqual(snap["mem_clock_deficit_mhz"], 250.0)
            self.assertEqual(snap["gpu_util_pct"], 92.0)
            self.assertEqual(snap["mem_ctrl_util_pct"], 88.0)
            self.assertTrue(snap["sw_power_cap"])
            self.assertTrue(snap["thermal_throttled"])
            self.assertIn("SW_POWER_CAP", snap["throttle_reasons"])
            self.assertIn("HW_THERMAL", snap["throttle_reasons"])

        self.assertTrue(fake.shutdown_called)

    def test_energy_unsupported_and_p0_unclamped(self) -> None:
        fake = _FakeNvmlLib(energy_rc=3, pstate=0, mem_mhz=9751, mem_max_mhz=9751, pcie_width=16, pcie_width_max=16)
        with NvmlHardwareSensor(lib_loader=lambda _n: fake, platform_name="linux") as sensor:
            self.assertTrue(sensor.available)
            self.assertFalse(sensor.energy_supported)
            self.assertEqual(sensor.energy_rc, 3)
            snap = sensor.read_snapshot()
            self.assertIsNone(snap["energy_mj"])
            self.assertFalse(snap["p2_mem_clamped"])
            self.assertFalse(snap["pcie_downgraded"])

    def test_cross_os_library_loading_and_graceful_fallback(self) -> None:
        loaded: list[str] = []

        def _win_loader(name: str) -> Any:
            loaded.append(name)
            raise OSError("not installed")

        s_win = NvmlHardwareSensor(lib_loader=_win_loader, platform_name="win32")
        self.assertFalse(s_win.open())
        self.assertFalse(s_win.available)
        self.assertIn("nvml.dll", loaded[0])

        # macOS without custom loader must cleanly return False
        s_mac = NvmlHardwareSensor(platform_name="darwin")
        self.assertFalse(s_mac.open())
        self.assertFalse(s_mac.read_snapshot()["available"])

        # Throttle mask decoder sanity
        dec = decode_throttle_reasons(NVML_REASON_SW_POWER_CAP)
        self.assertTrue(dec["sw_power_cap"])
        self.assertFalse(dec["thermal_throttled"])
        self.assertEqual(dec["summary"], "SW_POWER_CAP")


class TestHostBusAndSchedSensor(unittest.TestCase):
    def _build_mock_sys_proc(
        self,
        root: Path,
        *,
        aer_cor: int = 0,
        vm_swap_kb: int = 0,
        majflt: int = 0,
        create_colon_sysfs: bool = True,
    ) -> tuple[Path, Path]:
        sys_root = root / "sys"
        proc_root = root / "proc"

        if create_colon_sysfs:
            # PCIe AER device
            dev_dir = sys_root / "bus" / "pci" / "devices" / "0000:3d:00.0"
            dev_dir.mkdir(parents=True)
            (dev_dir / "vendor").write_text("0x10de\n", encoding="utf-8")
            (dev_dir / "aer_dev_correctable").write_text(f"RxErr {aer_cor}\nTOTAL_ERR_COR {aer_cor}\n", encoding="utf-8")
            (dev_dir / "aer_dev_nonfatal").write_text("TLP 0\nTOTAL_ERR_NONFATAL 0\n", encoding="utf-8")
            (dev_dir / "aer_dev_fatal").write_text("DLP 0\nTOTAL_ERR_FATAL 0\n", encoding="utf-8")

            # Intel RAPL primary domains + duplicate mmio domains (must NOT be double-counted)
            rapl_specs = [
                ("intel-rapl:0", "package-0", 262143000000, 262143328850),
                ("intel-rapl:0:0", "core", 150000000000, 262143328850),
                ("intel-rapl:0:1", "uncore", 12000000000, 262143328850),
                ("intel-rapl:0:2", "dram", 40000000000, 262143328850),
                ("intel-rapl-mmio:0", "package-0", 999999999999, 262143328850),
                ("intel-rapl-mmio:0:0", "dram", 999999999999, 262143328850),
            ]
            for dom_id, dom_name, en_uj, max_uj in rapl_specs:
                ddir = sys_root / "class" / "powercap" / dom_id
                ddir.mkdir(parents=True)
                (ddir / "name").write_text(f"{dom_name}\n", encoding="utf-8")
                (ddir / "energy_uj").write_text(f"{en_uj}\n", encoding="utf-8")
                (ddir / "max_energy_range_uj").write_text(f"{max_uj}\n", encoding="utf-8")
        else:
            sys_root.mkdir(parents=True, exist_ok=True)

        # /proc/4242/{schedstat,status,stat}
        pdir = proc_root / "4242"
        pdir.mkdir(parents=True)
        (pdir / "schedstat").write_text("900000000 100000000 250\n", encoding="utf-8")
        (pdir / "status").write_text(f"Name:\tllama-server\nVmRSS:\t123456 kB\nVmSwap:\t{vm_swap_kb} kB\n", encoding="utf-8")
        # Include spaces AND parentheses in comm to verify safe rfind(')') parsing:
        # fields after ')': state ppid pgrp session tty_nr tpgid flags minflt cminflt majflt
        (pdir / "stat").write_text(f"4242 (llama server (0)) S 1 4242 4242 0 -1 4194304 9876 0 {majflt} 0\n", encoding="utf-8")

        # NVIDIA params & perf_event_paranoid
        nv_dir = proc_root / "driver" / "nvidia"
        nv_dir.mkdir(parents=True)
        (nv_dir / "params").write_text("ResmanDebugLevel: 4294967295\nRmProfilingAdminOnly: 0\n", encoding="utf-8")
        kern_dir = proc_root / "sys" / "kernel"
        kern_dir.mkdir(parents=True)
        (kern_dir / "perf_event_paranoid").write_text("0\n", encoding="utf-8")

        return sys_root, proc_root

    @unittest.skipIf(os.name == "nt", "Linux sysfs colon directory names cannot be created on Windows NTFS")
    def test_linux_aer_rapl_schedstat_faults_and_wraparound(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sys_root, proc_root = self._build_mock_sys_proc(Path(td), aer_cor=2, vm_swap_kb=0, majflt=0)
            clocks = iter([100.0, 102.0])
            sensor = HostBusAndSchedSensor(
                sys_root=sys_root,
                proc_root=proc_root,
                platform_name="linux",
                which_fn=lambda tool: f"/usr/bin/{tool}" if tool in ("ncu", "compute-sanitizer") else None,
                monotonic_fn=lambda: next(clocks),
            )

            # Verify RAPL energy window with 32-bit max_energy_range_uj wraparound
            start_rapl = sensor.begin_energy_window()
            self.assertTrue(start_rapl["available"])
            self.assertEqual(start_rapl["source"], "intel-rapl")
            self.assertEqual(start_rapl["package_uj"], 262143000000)
            self.assertEqual(start_rapl["core_uj"], 150000000000)
            self.assertEqual(start_rapl["uncore_uj"], 12000000000)
            self.assertEqual(start_rapl["dram_uj"], 40000000000)
            self.assertEqual(len(start_rapl["domains"]), 4)

            # Simulate package-0 wrapping around max_energy_range_uj (262143328850) by +5_000_000 uJ (5.0 J)
            # (262143328850 - 262143000000) + 4671150 = 5_000_000 uJ
            (sys_root / "class" / "powercap" / "intel-rapl:0" / "energy_uj").write_text("4671150\n", encoding="utf-8")
            # Simulate dram advancing by +1_000_000 uJ (1.0 J)
            (sys_root / "class" / "powercap" / "intel-rapl:0:2" / "energy_uj").write_text("40001000000\n", encoding="utf-8")
            delta = sensor.end_energy_window(tokens=100)
            self.assertTrue(delta["valid"])
            self.assertEqual(delta["domains"]["package-0"]["delta_uj"], 5000000)
            self.assertAlmostEqual(delta["cpu_pkg_joules"], 5.0, places=5)
            self.assertAlmostEqual(delta["dram_joules"], 1.0, places=5)
            self.assertAlmostEqual(delta["host_pkg_plus_dram_joules"], 6.0, places=5)
            self.assertAlmostEqual(delta["host_pkg_plus_dram_j_per_tok"], 0.06, places=5)

            snap = sensor.snapshot(pid=4242)
            self.assertTrue(snap["pcie_aer"]["available"])
            self.assertEqual(snap["pcie_aer"]["pci_bus_id"], "0000:3d:00.0")
            self.assertEqual(snap["pcie_aer"]["correctable_total"], 2)
            self.assertTrue(snap["pcie_aer"]["aer_errors_detected"])
            self.assertFalse(snap["pcie_aer"]["aer_fatal_or_nonfatal_detected"])

            self.assertTrue(snap["schedstat"]["available"])
            self.assertAlmostEqual(snap["schedstat"]["wait_ratio_pct"], 10.0, places=3)

            self.assertTrue(snap["memory_hygiene"]["vmswap_zero_ok"])
            self.assertEqual(snap["memory_hygiene"]["vm_rss_kb"], 123456)

            self.assertTrue(snap["page_faults"]["available"])
            self.assertEqual(snap["page_faults"]["comm"], "llama server (0)")
            self.assertEqual(snap["page_faults"]["minflt"], 9876)
            self.assertEqual(snap["page_faults"]["majflt"], 0)
            self.assertTrue(snap["page_faults"]["majflt_zero_ok"])

            caps = snap["capabilities"]
            self.assertEqual(caps["rapl_status"], "readable")
            self.assertEqual(caps["rm_profiling_admin_only"], 0)
            self.assertTrue(caps["ncu_nonroot_allowed"])
            self.assertEqual(caps["perf_event_paranoid"], 0)
            self.assertTrue(caps["perf_uncore_allowed"])
            self.assertTrue(caps["ncu_available"])
            self.assertTrue(caps["compute_sanitizer_available"])

    def test_rapl_delta_helper_edge_cases(self) -> None:
        self.assertEqual(compute_rapl_delta_uj(100, 250, 1000), 150)
        self.assertEqual(compute_rapl_delta_uj(900, 100, 1000), 200)
        self.assertIsNone(compute_rapl_delta_uj(900, 100, None))
        self.assertIsNone(compute_rapl_delta_uj(None, 100, 1000))

    def test_non_linux_platforms_degrade_cleanly(self) -> None:
        for plat in ("darwin", "win32"):
            s = HostBusAndSchedSensor(platform_name=plat, which_fn=lambda _t: None)
            snap = s.snapshot(pid=123)
            self.assertFalse(snap["rapl"]["available"])
            self.assertEqual(snap["rapl"]["status"], "non_linux")
            self.assertFalse(snap["pcie_aer"]["available"])
            self.assertEqual(snap["pcie_aer"]["reason"], "non_linux")
            self.assertFalse(snap["schedstat"]["available"])
            self.assertFalse(snap["memory_hygiene"]["available"])
            self.assertFalse(snap["page_faults"]["available"])


class TestBandwidthValleysAndTailWave(unittest.TestCase):
    def test_conservation_pass_valleys_tail_wave_and_itl(self) -> None:
        # STREAM = 1000 GB/s; target 92% = 920 GB/s
        # Op 1: 700 us, 630 MB -> 900 GB/s (90% STREAM, SATURATED_GE75)
        # Op 2: 200 us, 80 MB  -> 400 GB/s (40% STREAM, MID_VALLEY_10_75, blocks=83 on 82 SMs -> cliff!)
        # Op 3: 50 us,  1 MB   -> 20 GB/s  (2% STREAM, DEAD_VALLEY_LT10)
        # Host sync: 45 us (DEAD_VALLEY_LT10)
        # Accounted = 995 us vs wall_us = 1000 us -> residual = 5 us = 0.5% < 1.0% -> PASS!
        ops = [
            {"name": "mmvq_ffn_down", "us": 700.0, "bytes": 630_000_000, "blocks": 164},
            {"name": "gdn_recurrence", "us": 200.0, "bytes": 80_000_000, "blocks": 83},
            {"name": "rmsnorm_small", "us": 50.0, "bytes": 1_000_000, "blocks": 32},
        ]
        res = compute_bandwidth_valleys(
            ops,
            wall_us=1000.0,
            stream_gbps=1000.0,
            target_util=0.92,
            residual_warn_pct=1.0,
            sm_count=82,
            host_sync_us=45.0,
            itl_samples_ms=[1.0, 1.02, 1.05, 1.10, 1.50],
        )
        self.assertFalse(res["conservation_violation"])
        self.assertEqual(res["conservation_status"], "PASS")
        self.assertAlmostEqual(res["unexplained_residual_us"], 5.0, places=3)
        self.assertAlmostEqual(res["unexplained_residual_pct"], 0.5, places=3)

        # Valleys: dead = 50 + 45 = 95 us (9.5%), mid = 200 us (20.0%), below_75 = 29.5%
        self.assertAlmostEqual(res["pct_time_dead_below_10_stream"], 9.5, places=2)
        self.assertAlmostEqual(res["pct_time_below_75_stream"], 29.5, places=2)
        self.assertAlmostEqual(res["pct_time_saturated_ge_75_stream"], 70.0, places=2)
        self.assertEqual(res["verdict"], "VALLEY_DOMINATED")
        self.assertFalse(res["saturation_claim_allowed"])

        # Recoverable @ 920 GB/s:
        # gdn_recurrence: 200 - (80e6 / 920e3) = 200 - 86.9565 = 113.0435 us
        # rmsnorm_small: 50 - (1e6 / 920e3) = 50 - 1.0870 = 48.9130 us
        self.assertAlmostEqual(res["recoverable_us_mid_10_75"], 113.043, places=2)
        self.assertAlmostEqual(res["recoverable_us_dead_lt10"], 48.913, places=2)

        # Tail-wave check: 83 blocks on 82 SMs -> 2 waves -> 49.39% waste -> cliff!
        tw = res["tail_wave_summary"]
        self.assertEqual(tw["ops_evaluated"], 3)
        self.assertTrue(tw["has_tail_wave_cliff"])
        self.assertEqual(tw["worst_op"]["name"], "rmsnorm_small")

        # ITL percentiles present and finite
        self.assertIsNotNone(res["itl_ms"])
        self.assertAlmostEqual(res["itl_ms"]["p50_ms"], 1.05, places=3)
        self.assertGreaterEqual(res["itl_ms"]["p99_ms"], res["itl_ms"]["p95_ms"])

    def test_conservation_violation_flagged_above_1pct(self) -> None:
        ops = [
            {"name": "dense_gemv", "us": 900.0, "bytes": 810_000_000},
        ]
        # 100 us unexplained out of 1000 us = 10.0% > 1.0% -> MUST flag conservation_violation=True!
        res = compute_bandwidth_valleys(ops, wall_us=1000.0, stream_gbps=1000.0)
        self.assertTrue(res["conservation_violation"])
        self.assertEqual(res["conservation_status"], "VIOLATION")
        self.assertAlmostEqual(res["unexplained_residual_pct"], 10.0, places=3)
        self.assertEqual(res["verdict"], "CONSERVATION_VIOLATION")
        self.assertFalse(res["saturation_claim_allowed"])

    def test_five_bar_decomposition_conservation_and_true_saturation(self) -> None:
        ops = [
            {"name": "mmvq_all", "us": 960.0, "bytes": 880_000_000, "blocks": 164},
            {"name": "norm_tail", "us": 30.0, "bytes": 2_000_000, "blocks": 82},
        ]
        decomp = {
            "T_weights_roof": 850.0,
            "T_kv_state_roof": 30.0,
            "T_kernel_bw_gap": 80.0,
            "T_graph_launch_tax": 30.0,
            "T_host_sync_d2h": 8.0,
        }
        # Sum = 998 us vs 1000 us -> 0.2% < 1.0% -> PASS, and >= 85% STREAM + <= 25% valleys -> TIME_RESOLVED_SATURATED
        res = compute_bandwidth_valleys(ops, wall_us=1000.0, stream_gbps=1000.0, sm_count=82, decomposition_us=decomp)
        self.assertFalse(res["conservation_violation"])
        self.assertEqual(res["conservation_mode"], "five_bar")
        self.assertEqual(res["verdict"], "TIME_RESOLVED_SATURATED")
        self.assertTrue(res["saturation_claim_allowed"])
        self.assertFalse(res["tail_wave_summary"]["has_tail_wave_cliff"])

    def test_tail_wave_helper_exact_math(self) -> None:
        cliff = compute_tail_wave_efficiency(83, 82)
        self.assertEqual(cliff["waves"], 2)
        self.assertAlmostEqual(cliff["wave_efficiency"], 83.0 / 164.0, places=4)
        self.assertTrue(cliff["tail_wave_cliff"])

        exact = compute_tail_wave_efficiency(164, 82)
        self.assertEqual(exact["waves"], 2)
        self.assertAlmostEqual(exact["tail_waste_pct"], 0.0, places=4)
        self.assertFalse(exact["tail_wave_cliff"])


class TestLogitParityClassifier(unittest.TestCase):
    def test_bit_exact_llama_server_format(self) -> None:
        trace = [
            {"top_logprobs": [{"id": 10, "logprob": -0.05}, {"id": 20, "logprob": -3.10}]},
            {"top_logprobs": [{"id": 42, "logprob": -0.01}, {"id": 99, "logprob": -4.60}]},
        ]
        res = compute_logit_parity(trace, trace)
        self.assertEqual(res["classification"], "BIT_EXACT")
        self.assertTrue(res["passed"])
        self.assertEqual(res["top1_match_rate"], 1.0)
        self.assertEqual(res["max_abs_logprob_diff"], 0.0)
        self.assertEqual(res["kl_div"], 0.0)
        self.assertEqual(res["first_div_token_idx"], -1)

    def test_tie_break_safe_near_tie_flip(self) -> None:
        ref = [
            {"top_logprobs": [{"id": 1, "logprob": -0.02}, {"id": 2, "logprob": -4.0}]},
            # Near-tie between token 7 and 8 (margin = 0.002)
            {"top_logprobs": [{"id": 7, "logprob": -0.6921}, {"id": 8, "logprob": -0.6941}]},
        ]
        cand = [
            {"top_logprobs": [{"id": 1, "logprob": -0.0201}, {"id": 2, "logprob": -3.9995}]},
            # Flipped top-1 due to 0.003 logprob jitter on a near-tie
            {"top_logprobs": [{"id": 8, "logprob": -0.6915}, {"id": 7, "logprob": -0.6947}]},
        ]
        res = compute_logit_parity(ref, cand)
        self.assertEqual(res["classification"], "TIE_BREAK_SAFE")
        self.assertTrue(res["passed"])
        self.assertEqual(res["first_div_token_idx"], 1)
        self.assertLess(res["kl_div"], 1e-4)
        self.assertLess(res["max_abs_logprob_diff"], 1e-2)

    def test_quant_or_kernel_drift_and_nan_rejection(self) -> None:
        # Dict format with large drift
        ref_d = [{1: -0.05, 2: -3.20}]
        cand_d = [{1: -1.80, 2: -0.20}]
        res = compute_logit_parity(ref_d, cand_d)
        self.assertEqual(res["classification"], "QUANT_OR_KERNEL_DRIFT")
        self.assertFalse(res["passed"])
        self.assertGreater(res["kl_div"], 0.1)

        # Raw float sequence with NaN
        ref_s = [[-0.1, -2.5]]
        cand_s = [[math.nan, -2.5]]
        res_nan = compute_logit_parity(ref_s, cand_s)
        self.assertTrue(res_nan["nan_detected"])
        self.assertEqual(res_nan["classification"], "QUANT_OR_KERNEL_DRIFT")
        self.assertFalse(res_nan["passed"])


class TestCliAndExportsSmoke(unittest.TestCase):
    def test_lazy_exports_in_package_init(self) -> None:
        for sym in (
            "NvmlHardwareSensor",
            "HostBusAndSchedSensor",
            "compute_bandwidth_valleys",
            "compute_logit_parity",
            "compute_rapl_delta_uj",
            "compute_tail_wave_efficiency",
            "probe_all_sensors",
            "render_sensors_ascii",
            "render_valleys_ascii",
        ):
            self.assertIn(sym, rooflab.__all__)
            self.assertIsNotNone(getattr(rooflab, sym))

    def test_cli_sensors_smoke_mocked_zero_gpu(self) -> None:
        fake_nvml = _FakeNvmlLib(energy_values_mj=[250000, 250000])
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            helper = TestHostBusAndSchedSensor()
            on_win = os.name == "nt"
            sys_root, proc_root = helper._build_mock_sys_proc(
                root,
                aer_cor=0,
                vm_swap_kb=0,
                majflt=0,
                create_colon_sysfs=not on_win,
            )
            with ExitStack() as stack:
                if on_win:
                    stack.enter_context(
                        mock.patch.object(
                            HostBusAndSchedSensor,
                            "read_pcie_aer",
                            return_value={
                                "available": True,
                                "pci_bus_id": "0000:3d:00.0",
                                "correctable_total": 0,
                                "nonfatal_total": 0,
                                "fatal_total": 0,
                                "aer_errors_detected": False,
                                "aer_fatal_or_nonfatal_detected": False,
                                "counters": {},
                                "reason": "ok",
                            },
                        )
                    )
                    stack.enter_context(
                        mock.patch.object(
                            HostBusAndSchedSensor,
                            "read_rapl_energy",
                            return_value={
                                "available": True,
                                "present": True,
                                "status": "ok",
                                "source": "intel-rapl",
                                "package_uj": 262143000000,
                                "core_uj": 150000000000,
                                "uncore_uj": 12000000000,
                                "dram_uj": 40000000000,
                                "domains": [
                                    {
                                        "id": "intel-rapl:0",
                                        "name": "package-0",
                                        "energy_uj": 262143000000,
                                        "max_energy_range_uj": 262143328850,
                                    }
                                ],
                                "by_name": {"package-0": 262143000000},
                            },
                        )
                    )
                canned = probe_all_sensors(
                    device_index=0,
                    pid=4242,
                    nvml_loader=lambda _n: fake_nvml,
                    sys_root=sys_root,
                    proc_root=proc_root,
                    platform_name="linux",
                    which_fn=lambda _t: None,
                )
            self.assertTrue(canned["combined_energy"]["full_system_hw_energy_ready"])
            ascii_txt = render_sensors_ascii(canned)
            self.assertIn("ROOFLAB FULL-SENSOR & CAPABILITY PROBE", ascii_txt)
            self.assertIn("RAPL CPU", ascii_txt)
            self.assertNotIn("\u2014", ascii_txt)
            self.assertNotIn("\u2013", ascii_txt)

            out_json = root / "sensors_out.json"
            with mock.patch("rooflab.sensor_forensics.probe_all_sensors", return_value=canned):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli.main(["sensors", "--json", "--out", str(out_json)])
                self.assertEqual(rc, 0)
                parsed = json.loads(buf.getvalue())
                self.assertEqual(parsed["schema"], "rooflab_sensors_probe_v1")
                self.assertTrue(out_json.is_file())

                buf_ascii = io.StringIO()
                with redirect_stdout(buf_ascii):
                    rc2 = cli.main(["sensors"])
                self.assertEqual(rc2, 0)
                self.assertIn("Mock RTX 3090", buf_ascii.getvalue())

    def test_cli_valleys_smoke_pass_violation_and_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            good_prof = root / "good.json"
            good_prof.write_text(
                json.dumps(
                    {
                        "wall_us": 1000.0,
                        "stream_gbps": 862.3,
                        "sm_count": 82,
                        "ops": [
                            {"name": "ffn_down", "us": 750.0, "bytes": 600_000_000, "blocks": 164},
                            {"name": "gdn_step", "us": 245.0, "bytes": 40_000_000, "blocks": 83},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            out_json = root / "valleys_out.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["valleys", str(good_prof), "--strict", "--json", "--out", str(out_json)])
            self.assertEqual(rc, 0)
            rep = json.loads(buf.getvalue())
            self.assertFalse(rep["conservation_violation"])
            self.assertTrue(out_json.is_file())

            # ASCII mode
            buf_a = io.StringIO()
            with redirect_stdout(buf_a):
                rc_a = cli.main(["valleys", str(good_prof)])
            self.assertEqual(rc_a, 0)
            self.assertIn("ROOFLAB TIME-RESOLVED BANDWIDTH VALLEYS", buf_a.getvalue())
            self.assertIn("gdn_step", buf_a.getvalue())

            # Conservation violation with --strict MUST exit 2
            bad_prof = root / "bad.json"
            bad_prof.write_text(
                json.dumps(
                    {
                        "wall_us": 1000.0,
                        "stream_gbps": 862.3,
                        "ops": [{"name": "only_half", "us": 500.0, "bytes": 400_000_000}],
                    }
                ),
                encoding="utf-8",
            )
            buf_b = io.StringIO()
            with redirect_stdout(buf_b):
                rc_b = cli.main(["valleys", str(bad_prof), "--strict", "--json"])
            self.assertEqual(rc_b, 2)
            self.assertTrue(json.loads(buf_b.getvalue())["conservation_violation"])

            # JSONL trace support
            trace_jl = root / "trace.jsonl"
            trace_jl.write_text(
                "\n".join(
                    [
                        json.dumps({"record_type": "meta", "version": 2}),
                        json.dumps({"op_name": "blk.0.ffn", "op_type": "MUL_MAT", "gpu_start_us": 0.0, "gpu_end_us": 500.0, "bytes_read": 400_000_000, "bytes_written": 0}),
                        json.dumps({"op_name": "blk.0.norm", "op_type": "RMS_NORM", "gpu_start_us": 500.0, "gpu_end_us": 550.0, "bytes_read": 1_000_000, "bytes_written": 1_000_000}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            buf_jl = io.StringIO()
            with redirect_stdout(buf_jl):
                rc_jl = cli.main(["valleys", str(trace_jl), "--stream-gbps", "862.3", "--json"])
            self.assertEqual(rc_jl, 0)
            rep_jl = json.loads(buf_jl.getvalue())
            self.assertEqual(rep_jl["n_ops"], 2)
            self.assertFalse(rep_jl["conservation_violation"])


if __name__ == "__main__":
    unittest.main()
