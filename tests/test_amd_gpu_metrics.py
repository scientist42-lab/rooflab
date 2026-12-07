"""Unit tests for AMD `gpu_metrics_v3_0` binary parser and telemetry integration."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

from rooflab.amd_gpu_metrics import (
    _V3_0_STRUCT,
    AmdDfBandwidthSampler,
    AmdGpuMetricsSampler,
    diff_throttle_residency,
    find_amd_gpu_metrics_path,
    parse_gpu_metrics_v3_0,
    read_amd_gpu_metrics,
)
from rooflab.live_monitor import parse_throttle_reasons
from rooflab.stats_gate import sample_telemetry


def _pack_v3_0_sample(
    *,
    temp_gfx_cc: int = 5100,
    temp_soc_cc: int = 5200,
    dram_reads: int = 1234,
    dram_writes: int = 567,
    socket_pwr_mw: int = 45000,
    apu_pwr_mw: int = 44500,
    gfx_pwr_mw: int = 21000,
    all_core_pwr_mw: int = 12000,
    gfxclk: int = 2900,
    fclk: int = 2000,
    uclk: int = 1000,
    th_spl: int = 100,
    th_thm_core: int = 50,
    core3_c0: int = 99,
    core3_pwr: int = 12500,
    core3_clk: int = 5150,
) -> bytes:
    u16_49 = [0xFFFF] * 49
    u16_49[0] = temp_gfx_cc
    u16_49[1] = temp_soc_cc
    u16_49[2] = 4800  # core 0 temp
    u16_49[19] = 45    # gfx_activity
    u16_49[29 + 3] = core3_c0
    u16_49[45] = dram_reads
    u16_49[46] = dram_writes

    u16_45 = [0xFFFF] * 45
    u16_45[3] = core3_pwr
    u16_45[19] = gfxclk
    u16_45[20] = 1472  # socclk
    u16_45[23] = fclk
    u16_45[25] = uclk
    u16_45[27 + 3] = core3_clk

    return _V3_0_STRUCT.pack(
        264,
        3,
        0,
        *u16_49,
        1234567890,
        socket_pwr_mw,
        0,
        apu_pwr_mw,
        gfx_pwr_mw,
        0xFFFFFFFF,  # dgpu_power unsupported on APU
        all_core_pwr_mw,
        *u16_45,
        0,           # prochot
        th_spl,      # spl
        10,          # fppt
        20,          # sppt
        th_thm_core, # thm_core
        5,           # thm_gfx
        0,           # thm_soc
        1000000,     # time_filter_alphavalue
    )


class TestAmdGpuMetrics(unittest.TestCase):
    def test_pack_unpack_exact_layout_and_sentinels(self) -> None:
        raw = _pack_v3_0_sample()
        self.assertEqual(len(raw), 264)
        parsed = parse_gpu_metrics_v3_0(raw)
        self.assertEqual(parsed["metrics_version"], "3.0")
        self.assertEqual(parsed["temperature_gfx_c"], 51.0)
        self.assertEqual(parsed["temperature_soc_c"], 52.0)
        self.assertEqual(parsed["temperature_core_c"][0], 48.0)
        self.assertIsNone(parsed["temperature_core_c"][1])
        self.assertEqual(parsed["gfx_activity_pct"], 45)
        self.assertEqual(parsed["core_c0_pct"][3], 99)
        self.assertEqual(parsed["dram_reads_mbs"], 1234)
        self.assertEqual(parsed["dram_writes_mbs"], 567)
        self.assertEqual(parsed["socket_power_w"], 45.0)
        self.assertEqual(parsed["gfx_power_w"], 21.0)
        self.assertEqual(parsed["all_core_power_w"], 12.0)
        self.assertIsNone(parsed["dgpu_power_w"])
        self.assertEqual(parsed["core_power_mw"][3], 12500)
        self.assertEqual(parsed["core_freq_mhz"][3], 5150)
        self.assertEqual(parsed["gfxclk_mhz"], 2900)
        self.assertEqual(parsed["fclk_mhz"], 2000)
        self.assertEqual(parsed["uclk_mhz"], 1000)
        self.assertEqual(parsed["time_filter_alpha_us"], 1000000)

    def test_throttle_diff_and_parse_throttle_reasons(self) -> None:
        a = parse_gpu_metrics_v3_0(_pack_v3_0_sample(th_spl=100, th_thm_core=50))
        b = parse_gpu_metrics_v3_0(_pack_v3_0_sample(th_spl=140, th_thm_core=50))
        d = diff_throttle_residency(a, b)
        self.assertTrue(d["any_throttled"])
        self.assertEqual(d["active_reasons"], ["SPL"])
        self.assertEqual(d["deltas"]["spl"], 40)
        # Power limit alone should NOT trigger thermal_throttled
        th_flag, reasons = parse_throttle_reasons("SPL,FPPT")
        self.assertFalse(th_flag)
        self.assertEqual(reasons, "SPL,FPPT")
        th_flag2, _ = parse_throttle_reasons("SPL,THM_CORE")
        self.assertTrue(th_flag2)

    def test_sampler_u16_dram_unwrap_across_wrap_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "gpu_metrics"
            sampler = AmdGpuMetricsSampler(metrics_path=p)
            self.assertFalse(sampler.available)

            # Sequence simulating 10 Hz ramp 0 -> ~197 GB/s (steps < 32768 MB/s)
            seq_raw = [9488, 35000, 59904, 15000, 33959, 64362, 22665, 54755, 563]
            unwrapped = []
            for r in seq_raw:
                p.write_bytes(_pack_v3_0_sample(dram_reads=r))
                s = sampler.sample()
                unwrapped.append(s["dram_reads_unwrapped_mbs"])
            self.assertEqual(unwrapped[-1], 3 * 65536 + 563)

    def test_live_sysfs_smoke_if_present(self) -> None:
        gm_path = find_amd_gpu_metrics_path()
        if gm_path is None:
            self.skipTest("No AMD gpu_metrics sysfs node present")
        parsed = read_amd_gpu_metrics(gm_path)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["metrics_version"], "3.0")
        self.assertIsNotNone(parsed["socket_power_w"])
        self.assertIsNotNone(parsed["gfxclk_mhz"])
        snap = sample_telemetry()
        self.assertIn("socket_power_w", snap)
        self.assertIn("throttle_residency", snap)

    def test_amd_df_sampler_if_present(self) -> None:
        if not Path("/sys/bus/event_source/devices/amd_df/type").is_file():
            self.skipTest("amd_df PMU not present")
        import time as _time

        with AmdDfBandwidthSampler() as df:
            if not df.available:
                self.skipTest("amd_df perf_event_open restricted")
            s0 = df.sample()
            self.assertTrue(s0["available"])
            _time.sleep(0.05)
            s1 = df.sample()
            self.assertIsNotNone(s1["df_dram_read_gbps"])
            self.assertGreaterEqual(s1["df_dram_read_gbps"], 0.0)


if __name__ == "__main__":
    unittest.main()
