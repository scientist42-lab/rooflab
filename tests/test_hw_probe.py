"""Unit tests for Layer 0 Portable Silicon System Identification (`orion-opt-lab hw-probe`).

All tests run purely on CPU without requiring nvcc or GPU execution.
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from orion_opt_lab.cli import main as cli_main
from orion_opt_lab.hw_probe import (
    CSRC_PATH,
    binomial_median_ci,
    classify_nvml_throttle_window,
    compute_pcie_wire_efficiency,
    detect_cache_knees,
    evaluate_overlap_tensor,
    find_nvcc,
    fit_cooldown_single_exp,
    fit_loaded_latency_closed_loop,
    fit_loggp_split,
    fit_pcie_alpha_beta,
    fit_silicon_parameters,
    normalize_cuda_arch,
    parse_proc_stat_steal_ticks,
    predict_loggp_burst_us,
    profile_from_silicon_json,
    read_rapl_constraints,
    silicon_profile_to_ascii,
    summarize_samples_v2,
    validate_silicon_profile,
)
from orion_opt_lab.vn_framework import (
    REFERENCE_WORKLOADS,
    ExecutionRegime,
    HardwareDomain,
    TierKind,
    classify_regime,
    optimize_placement,
    solve_roofline,
)


def _st(val: float) -> dict[str, Any]:
    return {
        "median": round(val, 4),
        "p10": round(val * 0.98, 4),
        "p90": round(val * 1.02, 4),
        "iqr": round(val * 0.02, 4),
        "min": round(val * 0.97, 4),
        "max": round(val * 1.03, 4),
        "mean": round(val, 4),
        "n": 7,
    }


def _make_synthetic_pcie_rows(
    alpha_us: float,
    beta_gbps: float,
    mult: float = 1.0,
) -> list[dict[str, Any]]:
    sizes = [
        64, 256, 1024, 4096, 16384, 65536,
        262144, 1048576, 4194304, 16777216, 67108864,
    ]
    rows: list[dict[str, Any]] = []
    for sz in sizes:
        eff_bytes = float(sz) * mult
        t_us = alpha_us + (eff_bytes / 1000.0) / beta_gbps
        bw = eff_bytes / (t_us * 1000.0)
        rows.append({"size_bytes": sz, "time_us": _st(t_us), "gbps": _st(bw)})
    return rows


def _make_synthetic_silicon_profile(
    *,
    gpu_available: bool = True,
    gpu_name: str = "Quadro P1000",
    gpu_arch: str = "sm_61",
    cc_major: int = 6,
    cc_minor: int = 1,
    total_vram_mib: float = 4031.0,
    free_vram_mib: float = 3900.0,
    vram_bw_gbps: float = 82.39,
    host_bw_gbps: float = 36.71,
    pcie_alpha_us: float = 8.2,
    pcie_h2d_gbps: float = 12.95,
    pcie_d2h_gbps: float = 13.03,
    shared_tdp: bool = True,
) -> dict[str, Any]:
    ladder_cpu = [
        {"working_set_bytes": 4 * 1024, "ns_per_access": _st(1.1)},
        {"working_set_bytes": 16 * 1024, "ns_per_access": _st(1.2)},
        {"working_set_bytes": 32 * 1024, "ns_per_access": _st(1.2)},
        {"working_set_bytes": 64 * 1024, "ns_per_access": _st(3.4)},     # L1->L2 knee
        {"working_set_bytes": 256 * 1024, "ns_per_access": _st(3.6)},
        {"working_set_bytes": 512 * 1024, "ns_per_access": _st(11.8)},   # L2->L3 knee
        {"working_set_bytes": 8 * 1024 * 1024, "ns_per_access": _st(13.2)},
        {"working_set_bytes": 32 * 1024 * 1024, "ns_per_access": _st(78.5)},  # L3->DRAM knee
        {"working_set_bytes": 128 * 1024 * 1024, "ns_per_access": _st(84.2)},
    ]
    raw: dict[str, Any] = {
        "schema_version": "1.0.0",
        "probe_binary": "orion_hw_probe",
        "cuda_compiled": gpu_available,
        "gpu_available": gpu_available,
        "warmup": 3,
        "trials": 7,
        "quick": False,
        "elapsed_s": 42.3,
        "host_meta": {
            "platform": "Linux-x86_64",
            "machine": "x86_64",
            "cpu_model": "Synthetic 6C/12T Workstation CPU",
            "cpu_isa": ["AVX2", "FMA", "F16C"],
            "timestamp_utc": "2026-11-26T20:00:00Z",
        },
        "probe1_cpu_imc": {
            "logical_cpus": 12,
            "total_ram_mib": 32768,
            "avail_ram_mib": 28000,
            "latency_ladder": ladder_cpu,
            "tlb": {
                "working_set_bytes": 64 * 1024 * 1024,
                "lat_4k_ns": _st(91.4),
                "lat_2m_ns": _st(79.1),
                "delta_ns": 12.3,
            },
            "stream_array_bytes": 64 * 1024 * 1024,
            "best_read_threads": 6,
            "peak_read_gbps": host_bw_gbps,
            "stream_scaling": [
                {
                    "threads": 1,
                    "read_gbps": _st(host_bw_gbps * 0.48),
                    "write_gbps": _st(host_bw_gbps * 0.36),
                    "copy_gbps": _st(host_bw_gbps * 0.42),
                    "triad_gbps": _st(host_bw_gbps * 0.44),
                },
                {
                    "threads": 6,
                    "read_gbps": _st(host_bw_gbps),
                    "write_gbps": _st(host_bw_gbps * 0.72),
                    "copy_gbps": _st(host_bw_gbps * 0.85),
                    "triad_gbps": _st(host_bw_gbps * 0.88),
                },
            ],
            "stride_threads": 6,
            "row_miss_ratio": 2.4,
            "strided_access": [
                {"stride_bytes": 64, "eff_gbps": _st(36.0), "ns_per_line": _st(1.78)},
                {"stride_bytes": 256, "eff_gbps": _st(32.5), "ns_per_line": _st(1.97)},
                {"stride_bytes": 1024, "eff_gbps": _st(25.0), "ns_per_line": _st(2.56)},
                {"stride_bytes": 4096, "eff_gbps": _st(18.0), "ns_per_line": _st(3.56)},
                {"stride_bytes": 16384, "eff_gbps": _st(15.0), "ns_per_line": _st(4.27)},
            ],
        },
    }

    if gpu_available:
        raw["gpu_device"] = {
            "name": gpu_name,
            "arch": gpu_arch,
            "cc_major": cc_major,
            "cc_minor": cc_minor,
            "sm_count": 5 if cc_major == 6 else 58,
            "clock_khz": 1493000 if cc_major == 6 else 2040000,
            "mem_clock_khz": 3004000,
            "mem_bus_width_bits": 128 if cc_major == 6 else 192,
            "l2_cache_bytes": 1048576 if cc_major == 6 else 50331648,
            "total_vram_mib": total_vram_mib,
            "free_vram_mib": free_vram_mib,
            "pcie_bus_id": 1,
        }
        raw["probe2_pcie_bus"] = {
            "ok": True,
            "error": "",
            "pinned": {
                "h2d": _make_synthetic_pcie_rows(pcie_alpha_us, pcie_h2d_gbps, 1.0),
                "d2h": _make_synthetic_pcie_rows(pcie_alpha_us + 0.4, pcie_d2h_gbps, 1.0),
                "duplex": _make_synthetic_pcie_rows(pcie_alpha_us + 1.5, 22.8, 2.0),
            },
            "pageable": {
                "h2d": _make_synthetic_pcie_rows(pcie_alpha_us + 6.0, pcie_h2d_gbps * 0.62, 1.0),
                "d2h": _make_synthetic_pcie_rows(pcie_alpha_us + 6.5, pcie_d2h_gbps * 0.58, 1.0),
                "duplex": _make_synthetic_pcie_rows(pcie_alpha_us + 9.0, 12.1, 2.0),
            },
        }
        raw["probe3_coupled_contention"] = {
            "ok": True,
            "error": "",
            "cpu_threads": 6,
            "cpu_buf_bytes": 128 * 1024 * 1024,
            "dma_buf_bytes": 32 * 1024 * 1024,
            "bw_cpu_solo": _st(36.71),
            "bw_dma_solo": _st(12.95),
            "bw_cpu_under_dma": _st(29.74),
            "bw_dma_under_cpu": _st(11.20),
            "k_cpu_dma": 0.8101,
            "k_dma_cpu": 0.8649,
            "combined_imc_gbps": 40.94,
        }
        raw["probe4_gpu_control_path"] = {
            "ok": True,
            "error": "",
            "empty_launch_host_submit_us": _st(3.2),
            "empty_launch_single_sync_us": _st(9.4),
            "empty_launch_burst100_total_us": _st(340.0),
            "empty_launch_burst100_per_node_us": _st(3.4),
            "cuda_graph_100_total_us": _st(68.0),
            "cuda_graph_100_per_node_us": _st(0.68),
            "cross_stream_event_sync_us": _st(11.8),
            "stream_sync_host_rt_us": _st(1.9),
            "pinned_4b_d2h_flag_us": _st(7.6),
        }
        raw["probe5_gpu_mem_controller"] = {
            "ok": True,
            "error": "",
            "vram_cap_bytes": 512 * 1024 * 1024,
            "peak_read_gbps": vram_bw_gbps,
            "peak_write_gbps": vram_bw_gbps * 0.94,
            "peak_copy_gbps": vram_bw_gbps * 0.98,
            "coalesced_bw": [
                {
                    "size_bytes": 64 * 1024 * 1024,
                    "read_gbps": _st(vram_bw_gbps),
                    "write_gbps": _st(vram_bw_gbps * 0.94),
                    "copy_gbps": _st(vram_bw_gbps * 0.98),
                }
            ],
            "strided_coalescing": [
                {"stride_floats": 1, "eff_gbps": _st(vram_bw_gbps * 0.92), "penalty_vs_s1": 1.0},
                {"stride_floats": 4, "eff_gbps": _st(vram_bw_gbps * 0.31), "penalty_vs_s1": 2.97},
                {"stride_floats": 32, "eff_gbps": _st(vram_bw_gbps * 0.06), "penalty_vs_s1": 15.33},
            ],
            "latency_ladder": [
                {"working_set_bytes": 16 * 1024, "cycles_per_access": _st(34.0), "ns_per_access": _st(23.0)},
                {"working_set_bytes": 256 * 1024, "cycles_per_access": _st(195.0), "ns_per_access": _st(131.0)},
                {"working_set_bytes": 16 * 1024 * 1024, "cycles_per_access": _st(440.0), "ns_per_access": _st(295.0)},
            ],
        }
        raw["probe6_thermal_coupling"] = {
            "skipped": False,
            "duration_per_phase_s": 10.0,
            "phases": {
                "cpu_solo": {
                    "cpu_triad_gbps": 32.1,
                    "gpu_copy_fma_gbps": 0.0,
                    "cpu_freq_mean_mhz": 3600.0,
                    "cpu_temp_max_c": 78.0,
                    "gpu_sm_clock_mean_mhz": 139.0,
                    "gpu_temp_max_c": 48.0,
                    "gpu_power_max_w": 5.0,
                },
                "gpu_solo": {
                    "cpu_triad_gbps": 0.0,
                    "gpu_copy_fma_gbps": vram_bw_gbps * 0.95,
                    "cpu_freq_mean_mhz": 2600.0,
                    "cpu_temp_max_c": 56.0,
                    "gpu_sm_clock_mean_mhz": 1493.0,
                    "gpu_temp_max_c": 66.0,
                    "gpu_power_max_w": 39.5,
                },
                "both": {
                    "cpu_triad_gbps": 28.4 if shared_tdp else 31.8,
                    "gpu_copy_fma_gbps": vram_bw_gbps * (0.86 if shared_tdp else 0.94),
                    "cpu_freq_mean_mhz": 3100.0 if shared_tdp else 3560.0,
                    "cpu_temp_max_c": 85.0 if shared_tdp else 79.0,
                    "gpu_sm_clock_mean_mhz": 1320.0 if shared_tdp else 1485.0,
                    "gpu_temp_max_c": 73.0 if shared_tdp else 67.0,
                    "gpu_power_max_w": 38.0,
                },
            },
        }
    else:
        raw["gpu_device"] = None
        raw["probe2_pcie_bus"] = None
        raw["probe3_coupled_contention"] = None
        raw["probe4_gpu_control_path"] = None
        raw["probe5_gpu_mem_controller"] = None
        raw["probe6_thermal_coupling"] = {"skipped": True, "phases": {}}

    return raw


class TestHwProbeMathAndSchema(unittest.TestCase):
    """Verify WLS PCIe regression math, cache knee detection, and schema validation."""

    def test_wls_pcie_exact_recovery_across_6_orders_of_magnitude(self) -> None:
        sizes = [64, 256, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216, 67108864]
        true_alpha = 7.5
        true_beta = 12.95
        times = [true_alpha + (s / 1000.0) / true_beta for s in sizes]
        fit = fit_pcie_alpha_beta(sizes, times)
        self.assertAlmostEqual(fit["alpha_us"], true_alpha, places=3)
        self.assertAlmostEqual(fit["beta_gbps"], true_beta, places=3)
        expected_shalf = (true_alpha * 1000.0 * true_beta) / 1024.0
        self.assertAlmostEqual(fit["s_half_kib"], expected_shalf, places=2)
        self.assertGreater(fit["r2_weighted"], 0.9999)

    def test_wls_pcie_noisy_robustness(self) -> None:
        sizes = [64, 256, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216, 67108864]
        true_alpha = 9.0
        true_beta = 24.0
        jitter = [1.015, 0.985, 1.01, 0.99, 1.02, 0.98, 1.01, 0.995, 1.005, 0.99, 1.01]
        times = [(true_alpha + (s / 1000.0) / true_beta) * j for s, j in zip(sizes, jitter)]
        fit = fit_pcie_alpha_beta(sizes, times)
        self.assertLess(abs(fit["alpha_us"] - true_alpha) / true_alpha, 0.03)
        self.assertLess(abs(fit["beta_gbps"] - true_beta) / true_beta, 0.03)
        self.assertGreater(fit["r2_weighted"], 0.99)

    def test_schema_validation_accepts_valid_and_rejects_broken(self) -> None:
        p52 = _make_synthetic_silicon_profile(gpu_available=True)
        self.assertEqual(validate_silicon_profile(p52), [])

        cpu_only = _make_synthetic_silicon_profile(gpu_available=False)
        self.assertEqual(validate_silicon_profile(cpu_only), [])

        broken = dict(p52)
        del broken["probe1_cpu_imc"]
        errs = validate_silicon_profile(broken)
        self.assertTrue(any("probe1_cpu_imc" in e for e in errs))

        nan_case = _make_synthetic_silicon_profile(gpu_available=False)
        nan_case["elapsed_s"] = float("nan")
        errs_nan = validate_silicon_profile(nan_case)
        self.assertTrue(any("Non-finite" in e for e in errs_nan))

    def test_derived_parameters_contention_knees_and_thermal(self) -> None:
        raw = _make_synthetic_silicon_profile(gpu_available=True, shared_tdp=True)
        d = fit_silicon_parameters(raw)

        # CPU IMC knees, TLB delta, row-miss ratio
        self.assertEqual(len(d["cpu"]["cache_knees"]), 3)
        self.assertAlmostEqual(d["cpu"]["tlb_delta_ns"], 12.3, places=2)
        self.assertAlmostEqual(d["cpu"]["row_miss_ratio"], 36.0 / 15.0, places=3)

        # PCIe alpha/beta/s_half and pinned-vs-pageable gain
        self.assertAlmostEqual(d["pcie"]["alpha_us"], 8.2, places=2)
        self.assertAlmostEqual(d["pcie"]["beta_gbps"], 12.95, places=2)
        self.assertGreater(d["pcie"]["pinned_vs_pageable_h2d_x"], 1.5)

        # Contention matrix ratios
        self.assertAlmostEqual(d["contention"]["k_cpu_dma"], 29.74 / 36.71, places=3)
        self.assertAlmostEqual(d["contention"]["k_dma_cpu"], 11.20 / 12.95, places=3)
        self.assertAlmostEqual(d["contention"]["combined_imc_gbps"], 40.94, places=2)

        # GPU control path & CUDA Graph speedup
        self.assertAlmostEqual(d["gpu_control"]["launch_bubble_us"], 9.4, places=2)
        self.assertAlmostEqual(d["gpu_control"]["graph_speedup_x"], 5.0, places=2)
        self.assertAlmostEqual(d["gpu_control"]["d2h_4b_flag_us"], 7.6, places=2)

        # GPU memory controller
        self.assertAlmostEqual(d["gpu_mem"]["peak_read_gbps"], 82.39, places=2)
        self.assertAlmostEqual(d["gpu_mem"]["coalesce_penalty_s32"], 15.33, places=2)
        self.assertAlmostEqual(d["gpu_mem"]["vram_cycles"], 440.0, places=1)

        # Probe 6 shared-TDP detection
        self.assertTrue(d["thermal_coupling"]["shared_tdp_detected"])
        raw_desk = _make_synthetic_silicon_profile(gpu_available=True, shared_tdp=False)
        d_desk = fit_silicon_parameters(raw_desk)
        self.assertFalse(d_desk["thermal_coupling"]["shared_tdp_detected"])

    def test_detect_cache_knees_edge_cases(self) -> None:
        empty = detect_cache_knees([])
        self.assertEqual(empty["knees"], [])
        self.assertIsNone(empty["l1_ns"])
        self.assertIsNone(empty["dram_ns"])

        flat = [
            {"working_set_bytes": 4096, "ns_per_access": _st(5.0)},
            {"working_set_bytes": 16384, "ns_per_access": _st(5.1)},
            {"working_set_bytes": 65536, "ns_per_access": _st(5.2)},
        ]
        res = detect_cache_knees(flat)
        self.assertEqual(res["knees"], [])
        self.assertAlmostEqual(res["l1_ns"], 5.0, places=3)
        self.assertAlmostEqual(res["dram_ns"], 5.2, places=3)

    def test_arch_normalization_and_env_nvcc_which(self) -> None:
        self.assertEqual(normalize_cuda_arch("61"), "sm_61")
        self.assertEqual(normalize_cuda_arch("7.5"), "sm_75")
        self.assertEqual(normalize_cuda_arch("SM_89"), "sm_89")
        self.assertEqual(normalize_cuda_arch("compute_61"), "sm_61")
        self.assertEqual(normalize_cuda_arch("90a"), "sm_90a")
        self.assertIsNone(normalize_cuda_arch(None))
        self.assertIsNone(normalize_cuda_arch("  "))

        with mock.patch.dict("os.environ", {"ORION_NVCC": "nvcc-custom"}, clear=False):
            with mock.patch("orion_opt_lab.hw_probe.shutil.which", return_value="/usr/bin/nvcc-custom"):
                self.assertEqual(find_nvcc(), "/usr/bin/nvcc-custom")

    def test_gpu_l2_spike_excluded_from_offchip_vram_peak(self) -> None:
        # Simulate Tesla T4 (4 MiB L2): 4 MiB L2-resident spike (666 GB/s) must NOT
        # contaminate off-chip VRAM BW (280 GB/s at 16..256 MiB >= 4 * L2).
        raw = _make_synthetic_silicon_profile(
            gpu_available=True,
            gpu_name="Tesla T4",
            cc_major=7,
            cc_minor=5,
            total_vram_mib=15360.0,
            free_vram_mib=14800.0,
            vram_bw_gbps=280.0,
        )
        raw["gpu_device"]["l2_cache_bytes"] = 4 * 1024 * 1024
        # Intentionally inject contaminated legacy raw peak + stale legacy derived block
        raw["probe5_gpu_mem_controller"]["peak_read_gbps"] = 666.0
        raw["probe5_gpu_mem_controller"]["coalesced_bw"] = [
            {"size_bytes": 1 * 1024 * 1024, "read_gbps": _st(540.0), "write_gbps": _st(410.0), "copy_gbps": _st(390.0)},
            {"size_bytes": 4 * 1024 * 1024, "read_gbps": _st(666.0), "write_gbps": _st(520.0), "copy_gbps": _st(490.0)},
            {"size_bytes": 16 * 1024 * 1024, "read_gbps": _st(275.0), "write_gbps": _st(228.0), "copy_gbps": _st(225.0)},
            {"size_bytes": 64 * 1024 * 1024, "read_gbps": _st(280.0), "write_gbps": _st(231.5), "copy_gbps": _st(228.3)},
            {"size_bytes": 256 * 1024 * 1024, "read_gbps": _st(279.2), "write_gbps": _st(230.9), "copy_gbps": _st(227.8)},
        ]
        raw["derived"] = {
            "cpu": fit_silicon_parameters(raw)["cpu"],
            "gpu_mem": {"peak_read_gbps": 666.0, "peak_write_gbps": 520.0, "peak_copy_gbps": 490.0},
        }

        d = fit_silicon_parameters(raw)
        self.assertAlmostEqual(d["gpu_mem"]["peak_read_gbps"], 280.0, places=2)
        self.assertAlmostEqual(d["gpu_mem"]["peak_write_gbps"], 231.5, places=2)
        self.assertAlmostEqual(d["gpu_mem"]["peak_copy_gbps"], 228.3, places=2)
        self.assertAlmostEqual(d["gpu_mem"]["l2_peak_read_gbps"], 666.0, places=2)

        # Legacy JSON with stale derived (lacking l2_peak_read_gbps) is upgraded cleanly
        box = silicon_profile_to_ascii(raw, max_width=74)
        self.assertIn("R=280.00", box)
        self.assertIn("L2_R=666.0 GB/s", box)
        for ln in box.splitlines():
            self.assertLessEqual(len(ln), 74, f"Line exceeds 74 cols ({len(ln)}): {ln!r}")

        prof = profile_from_silicon_json(raw, profile_id="measured-t4-l2-filter")
        self.assertAlmostEqual(prof.primary_tier().measured_bw_gbs, 228.3, places=2)  # type: ignore[union-attr]
        self.assertAlmostEqual(prof.backend_quirks["gpu_l2_peak_read_gbps"], 666.0, places=2)

        # Large-L2 fallback (e.g. L4 48 MiB L2 if only <= 128 MiB was measured): use largest point
        l4_small = _make_synthetic_silicon_profile(gpu_available=True, gpu_name="NVIDIA L4", cc_major=8, cc_minor=9)
        l4_small["gpu_device"]["l2_cache_bytes"] = 48 * 1024 * 1024
        l4_small["probe5_gpu_mem_controller"]["coalesced_bw"] = [
            {"size_bytes": 16 * 1024 * 1024, "read_gbps": _st(1400.0), "write_gbps": _st(1100.0), "copy_gbps": _st(950.0)},
            {"size_bytes": 128 * 1024 * 1024, "read_gbps": _st(275.0), "write_gbps": _st(240.0), "copy_gbps": _st(235.0)},
        ]
        d_l4_fb = fit_silicon_parameters(l4_small)
        self.assertAlmostEqual(d_l4_fb["gpu_mem"]["peak_read_gbps"], 275.0, places=2)
        self.assertAlmostEqual(d_l4_fb["gpu_mem"]["l2_peak_read_gbps"], 1400.0, places=2)


class TestAsciiFormattingAndVnAdapter(unittest.TestCase):
    """Verify <=74-col ASCII rendering, vn_framework adapter, CLI, and C++ source hygiene."""

    def test_ascii_summary_strictly_within_74_columns_and_zero_dashes(self) -> None:
        for gpu_flag in (True, False):
            raw = _make_synthetic_silicon_profile(gpu_available=gpu_flag)
            box = silicon_profile_to_ascii(raw, max_width=74)
            self.assertNotIn("\u2014", box)
            self.assertNotIn("\u2013", box)
            lines = box.splitlines()
            self.assertGreater(len(lines), 6)
            for ln in lines:
                self.assertLessEqual(len(ln), 74, f"Line exceeds 74 cols ({len(ln)}): {ln!r}")

    def test_profile_from_silicon_json_p52_colab_l4_and_cpu_only(self) -> None:
        # 1. ThinkPad P52 calibrated silicon -> HYBRID_MOE_CACHE on Qwen3.6, FULL_GPU on Gemma-4-E2B
        p52_raw = _make_synthetic_silicon_profile(gpu_available=True)
        p52_prof = profile_from_silicon_json(p52_raw, profile_id="measured-p52")
        self.assertEqual(p52_prof.domain, HardwareDomain.DISCRETE_PCIE)
        self.assertEqual(p52_prof.primary_tier().kind, TierKind.VRAM)  # type: ignore[union-attr]
        self.assertAlmostEqual(p52_prof.host_tier().measured_bw_gbs, 36.71, places=2)
        self.assertAlmostEqual(p52_prof.transfer_bw_gbs("host_ram", "vram"), 12.95, places=2)
        self.assertAlmostEqual(p52_prof.backend_quirks["k_cpu_dma"], 29.74 / 36.71, places=3)
        self.assertTrue(p52_prof.backend_quirks["shared_tdp_detected"])

        r_qwen = classify_regime(p52_prof, REFERENCE_WORKLOADS["qwen36-35b-a3b"])
        self.assertEqual(r_qwen.regime, ExecutionRegime.HYBRID_MOE_CACHE)
        r_e2b = classify_regime(p52_prof, REFERENCE_WORKLOADS["gemma4-e2b-q4"])
        self.assertEqual(r_e2b.regime, ExecutionRegime.FULL_GPU_RESIDENT)
        plan = optimize_placement(p52_prof, REFERENCE_WORKLOADS["qwen36-35b-a3b"])
        self.assertGreater(plan.roofline.realistic_b1_tok_s, 0.0)

        # 2. Colab L4 (23 GiB VRAM, 300 GB/s) -> FULL_GPU_RESIDENT on Qwen3.6-35B-A3B
        l4_raw = _make_synthetic_silicon_profile(
            gpu_available=True,
            gpu_name="NVIDIA L4",
            gpu_arch="sm_89",
            cc_major=8,
            cc_minor=9,
            total_vram_mib=23034.0,
            free_vram_mib=22600.0,
            vram_bw_gbps=290.0,
            host_bw_gbps=48.0,
            pcie_h2d_gbps=24.0,
            pcie_d2h_gbps=24.0,
            shared_tdp=False,
        )
        l4_prof = profile_from_silicon_json(l4_raw, profile_id="measured-colab-l4")
        r_l4 = classify_regime(l4_prof, REFERENCE_WORKLOADS["qwen36-35b-a3b"])
        self.assertEqual(r_l4.regime, ExecutionRegime.FULL_GPU_RESIDENT)
        rf_l4 = solve_roofline(l4_prof, REFERENCE_WORKLOADS["qwen36-35b-a3b"])
        self.assertGreater(rf_l4.realistic_b1_tok_s, plan.roofline.realistic_b1_tok_s)

        # 3. CPU-only silicon profile
        cpu_raw = _make_synthetic_silicon_profile(gpu_available=False)
        cpu_prof = profile_from_silicon_json(cpu_raw)
        self.assertEqual(cpu_prof.domain, HardwareDomain.CPU_ONLY)
        self.assertIsNone(cpu_prof.primary_tier())
        r_cpu = classify_regime(cpu_prof, REFERENCE_WORKLOADS["gemma4-e2b-q4"])
        self.assertEqual(r_cpu.regime, ExecutionRegime.CPU_ONLY_RESIDENT)

    def test_cli_hw_probe_from_json_and_emit_vn_profile(self) -> None:
        raw = _make_synthetic_silicon_profile(gpu_available=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = Path(tmpdir) / "silicon_in.json"
            out_path = Path(tmpdir) / "silicon_out.json"
            in_path.write_text(json.dumps(raw), encoding="utf-8")

            buf_ascii = io.StringIO()
            with contextlib.redirect_stdout(buf_ascii):
                rc = cli_main(["hw-probe", "--from-json", str(in_path), "--out", str(out_path), "--emit-vn-profile"])
            self.assertEqual(rc, 0)
            for ln in buf_ascii.getvalue().splitlines():
                self.assertLessEqual(len(ln), 74)

            written = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertIn("derived", written)
            self.assertIn("vn_profile", written)
            self.assertEqual(written["vn_profile"]["domain"], "discrete_pcie")

            buf_json = io.StringIO()
            with contextlib.redirect_stdout(buf_json):
                rc2 = cli_main(["hw-probe", "--from-json", str(in_path), "--json"])
            self.assertEqual(rc2, 0)
            parsed = json.loads(buf_json.getvalue())
            self.assertEqual(parsed["schema_version"], "1.0.0")

    def test_cli_hw_probe_no_thermal_flag(self) -> None:
        raw = _make_synthetic_silicon_profile(gpu_available=False)
        raw["derived"] = fit_silicon_parameters(raw)
        with mock.patch("orion_opt_lab.cli.run_hw_probe", return_value=raw) as mocked_run:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["hw-probe", "--no-thermal", "--quick", "--cpu-only", "--arch", "61"])
            self.assertEqual(rc, 0)
            mocked_run.assert_called_once()
            _, kwargs = mocked_run.call_args
            self.assertEqual(kwargs["thermal_sec"], 0.0)
            self.assertTrue(kwargs["quick"])
            self.assertTrue(kwargs["cpu_only"])
            self.assertEqual(kwargs["arch"], "61")

    def test_csrc_exists_and_enforces_hygiene(self) -> None:
        self.assertTrue(CSRC_PATH.is_file(), f"Missing {CSRC_PATH}")
        src = CSRC_PATH.read_text(encoding="utf-8")
        self.assertIn("RLIMIT_CORE", src)
        self.assertIn("ORION_HW_PROBE_CPU_ONLY", src)
        self.assertIn("cudaGraphInstantiateWithFlags", src)
        self.assertIn("MADV_HUGEPAGE", src)
        self.assertIn("__shfl_down_sync", src)
        self.assertNotIn("\u2014", src)
        self.assertNotIn("\u2013", src)
        self.assertNotIn("/home/", src)


class TestHwProbeV2AuditedUpgrades(unittest.TestCase):
    """Verify all cross-model audited Tier-A hw-probe v2 math, safety, and schema upgrades."""

    def test_v2_binomial_median_ci_exact_and_tie_safe(self) -> None:
        # Exact binomial order-statistic CI at n=11: [x_(2), x_(10)] = 98.828%
        vals = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0]
        ci = binomial_median_ci(vals, target_confidence=0.95)
        self.assertTrue(ci["n_meets_min_11"])
        self.assertEqual(ci["order_lo_1based"], 2)
        self.assertEqual(ci["order_hi_1based"], 10)
        self.assertAlmostEqual(ci["ci_lo"], 11.0, places=4)
        self.assertAlmostEqual(ci["ci_hi"], 19.0, places=4)
        self.assertAlmostEqual(ci["ci_level"], 1.0 - 2.0 * (1 + 11) / 2048.0, places=4)

        # Tied/quantized samples NEVER crash with NaN (unlike BCa bootstrap!)
        tied = [42.0] * 11
        st = summarize_samples_v2(tied)
        self.assertAlmostEqual(st["median"], 42.0, places=4)
        self.assertAlmostEqual(st["median_ci_lo"], 42.0, places=4)
        self.assertAlmostEqual(st["median_ci_hi"], 42.0, places=4)
        self.assertGreater(st["median_ci_level"], 0.98)

    def test_v2_loaded_latency_closed_loop_mva_and_operational_knees(self) -> None:
        # Synthetic closed-loop MVA curve: L0=50 ns, B_sat=35.2 GB/s, N_eff=77 lines -> L_sat=140.0 ns
        b_sat = 35.2
        l0 = 50.0
        n_eff = 77.0
        l_sat = n_eff * 64.0 / b_sat  # 140.0 ns
        pts = [
            # C++ emits unloaded rho=0 point with think_time_z_ns=0.0 (meaning Z=+inf -> pred=L_0)
            {"achieved_bw_gbps": _st(0.0), "chase_ns": _st(l0), "think_time_z_ns": 0.0},
            {"achieved_bw_gbps": _st(12.0), "chase_ns": _st(52.0), "think_time_z_ns": 100.0},
            {"achieved_bw_gbps": _st(22.0), "chase_ns": _st(58.0), "think_time_z_ns": 82.0},
            {"achieved_bw_gbps": _st(28.0), "chase_ns": _st(78.0), "think_time_z_ns": 62.0},
            {"achieved_bw_gbps": _st(32.5), "chase_ns": _st(110.0), "think_time_z_ns": 30.0},
            {"achieved_bw_gbps": _st(b_sat), "chase_ns": _st(l_sat), "think_time_z_ns": 0.0},
        ]
        fit = fit_loaded_latency_closed_loop(pts)
        self.assertTrue(fit["ok"])
        self.assertAlmostEqual(fit["l0_ns"], l0, places=2)
        self.assertAlmostEqual(fit["b_sat_gbps"], b_sat, places=2)
        self.assertAlmostEqual(fit["n_eff_lines"], n_eff, delta=1.5)
        self.assertAlmostEqual(fit["l_sat_ns"], l_sat, delta=3.0)
        # 20% knee (L=60 ns) interpolates cleanly between (22, 58) and (28, 78) -> 22 + 0.1*6 = 22.6 GB/s
        self.assertAlmostEqual(fit["b_knee_20pct_gbps"], 22.6, delta=0.1)
        # 50% knee (L=75 ns) interpolates cleanly between (22, 58) and (28, 78) -> 22 + (17/20)*6 = 27.1 GB/s
        self.assertAlmostEqual(fit["b_knee_50pct_gbps"], 27.1, delta=0.1)
        self.assertEqual(fit["dram_write_rfo_factor"], 2.0)
        self.assertGreater(fit["closed_loop_r2"], 0.98)

    def test_v2_loggp_split_graph_vs_stream_p52_and_t4(self) -> None:
        # P52 real-like probe4 with K={1,8,64,128} graph sweep: o_s_graph=1.2us, g_graph=0.59us, L+o_r=5.55us
        p4 = {
            "ok": True,
            "empty_launch_host_submit_us": _st(1.07),
            "empty_launch_single_sync_us": _st(6.62),
            "empty_launch_burst100_total_us": _st(130.0),
            "empty_launch_burst100_per_node_us": _st(1.30),
            "gpu_event_stream_gap_us": _st(0.65),
            "cuda_graph_100_total_us": _st(65.29),
            "cuda_graph_100_per_node_us": _st(0.6529),
            "graph_k_sweep": [
                {"k_nodes": k, "total_us": _st(1.20 + (k - 1) * 0.59 + 5.55)}
                for k in (1, 8, 64, 128)
            ],
            "clock_align": {"ok": True, "globaltimer_step_ns": 1024.0, "rtt_min_ns": 1800.0, "clock_align_bound_ns": 900.0},
        }
        lg = fit_loggp_split(p4)
        self.assertAlmostEqual(lg["o_s_stream_us"], 1.07, places=2)
        self.assertAlmostEqual(lg["l_plus_or_us"], 5.55, places=2)
        self.assertAlmostEqual(lg["o_s_graph_us"], 1.20, places=2)
        self.assertAlmostEqual(lg["g_graph_us"], 0.59, places=3)
        self.assertFalse(lg["l_and_or_separately_identifiable"])

        # K=100 graph replay predicts ~65.16 us (NOT 112.45 us from old broken formula!)
        t_g100 = predict_loggp_burst_us(
            100, o_s_stream_us=lg["o_s_stream_us"], g_stream_us=lg["g_stream_us"],
            o_s_graph_us=lg["o_s_graph_us"], g_graph_us=lg["g_graph_us"],
            l_plus_or_us=lg["l_plus_or_us"], use_cuda_graph=True,
        )
        t_s100 = predict_loggp_burst_us(
            100, o_s_stream_us=lg["o_s_stream_us"], g_stream_us=lg["g_stream_us"],
            o_s_graph_us=lg["o_s_graph_us"], g_graph_us=lg["g_graph_us"],
            l_plus_or_us=lg["l_plus_or_us"], use_cuda_graph=False,
        )
        self.assertAlmostEqual(t_g100, 65.16, delta=0.5)
        self.assertGreater(t_s100, 110.0)

    def test_v2_pcie_gen3_wire_efficiency_and_aspm_idle_guard(self) -> None:
        # Active-window Gen3 x16: line rate = 8 * (128/130) * 16 / 8 = 15.754 GB/s
        active = compute_pcie_wire_efficiency(
            {"current_link_speed": "8.0 GT/s PCIe", "current_link_width": "16",
             "max_link_speed": "8.0 GT/s PCIe", "max_link_width": "16",
             "active_window_sampled": True, "mps_bytes": None},
            beta_h2d_gbps=12.64, beta_d2h_gbps=13.06,
        )
        self.assertAlmostEqual(active["line_rate_gbps"], 15.754, places=2)
        self.assertEqual(active["encoding"], "128b/130b")
        self.assertAlmostEqual(active["tlp_efficiency_h2d"], 12.64 / 15.7538, places=3)
        self.assertIsNone(active["mps_bytes"])
        self.assertFalse(active["mps_identifiable"])
        self.assertAlmostEqual(active["gen3_mps128_ceil_4dw_gbps"], 15.7538 * (128.0 / 152.0), places=2)

        # Idle ASPM Gen1 2.5 GT/s trap when NOT active-window sampled -> falls back to max_link (8.0 GT/s)!
        idle_trap = compute_pcie_wire_efficiency(
            {"current_link_speed": "2.5 GT/s PCIe", "current_link_width": "16",
             "max_link_speed": "8.0 GT/s PCIe", "max_link_width": "16",
             "active_window_sampled": False},
            beta_h2d_gbps=12.64, beta_d2h_gbps=13.06,
        )
        self.assertAlmostEqual(idle_trap["line_rate_gbps"], 15.754, places=2)
        self.assertLess(idle_trap["tlp_efficiency_h2d"], 1.0)

    def test_v2_overlap_tensor_and_strict_integrated_uma_domain(self) -> None:
        # Discrete high-BW GPU (2000 GB/s HBM + 40 GB/s CPU -> old broken alpha_p = 1.02 < 1.05!)
        # Must remain DISCRETE_PCIE with E_mem=1.00 and S_ret=2.00!
        ovl_raw = {
            "ok": True,
            "h2d_d2h": {"ok": True, "h2d_solo_gbps": _st(25.0), "d2h_solo_gbps": _st(25.0),
                        "h2d_joint_gbps": _st(22.5), "d2h_joint_gbps": _st(22.5)},
            "gpu_mem_h2d": {"ok": True, "gpu_mem_solo_gbps": _st(2000.0), "h2d_solo_gbps": _st(25.0),
                            "gpu_mem_joint_gbps": _st(1980.0), "h2d_joint_gbps": _st(24.5)},
            "gpu_mem_d2h": {"ok": True, "gpu_mem_solo_gbps": _st(2000.0), "d2h_solo_gbps": _st(25.0),
                            "gpu_mem_joint_gbps": _st(1980.0), "d2h_joint_gbps": _st(24.5)},
            "gpu_mem_h2d_d2h": {"ok": True, "gpu_mem_solo_gbps": _st(2000.0), "h2d_solo_gbps": _st(25.0), "d2h_solo_gbps": _st(25.0),
                                "gpu_mem_joint_gbps": _st(1960.0), "h2d_joint_gbps": _st(22.5), "d2h_joint_gbps": _st(22.5)},
            "cpu_dram_gpu_vram": {"ok": True, "cpu_dram_solo_gbps": _st(40.0), "gpu_vram_solo_gbps": _st(2000.0),
                                  "cpu_dram_joint_gbps": _st(40.0), "gpu_vram_joint_gbps": _st(2000.0)},
        }
        ev = evaluate_overlap_tensor(ovl_raw, integrated=False)
        self.assertIsNotNone(ev)
        self.assertAlmostEqual(ev["e_mem_cpu_gpu"], 1.0, places=4)  # type: ignore[index]
        self.assertAlmostEqual(ev["s_ret_cpu_gpu"], 2.0, places=4)  # type: ignore[index]
        self.assertFalse(ev["domain_is_uma"])  # type: ignore[index]
        self.assertTrue(ev["memory_pools_independent"])  # type: ignore[index]

        # Integrated=False with pageable_memory_access=True (Linux HMM) STILL yields DISCRETE_PCIE
        raw_d = _make_synthetic_silicon_profile(gpu_available=True)
        raw_d["schema_version"] = "2.0.0"
        raw_d["gpu_device"]["integrated"] = False
        raw_d["gpu_device"]["pageable_uses_host_page_tables"] = True
        raw_d["gpu_device"]["smem_per_sm_bytes"] = 98304
        raw_d["probe3_overlap_tensor"] = ovl_raw
        prof_d = profile_from_silicon_json(raw_d)
        self.assertEqual(prof_d.domain, HardwareDomain.DISCRETE_PCIE)
        self.assertEqual(prof_d.compute_units["gpu"].smem_per_sm_bytes, 98304)

        # Integrated=True -> UNIFIED_MEMORY with UMA zero-copy tier!
        raw_u = _make_synthetic_silicon_profile(gpu_available=True, gpu_name="Integrated SoC", total_vram_mib=98304.0, free_vram_mib=92000.0, vram_bw_gbps=215.0)
        raw_u["gpu_device"]["integrated"] = True
        prof_u = profile_from_silicon_json(raw_u)
        self.assertEqual(prof_u.domain, HardwareDomain.UNIFIED_MEMORY)
        self.assertEqual(prof_u.primary_tier().kind, TierKind.UMA)  # type: ignore[union-attr]
        self.assertTrue(prof_u.is_zero_copy_edge("host_ram", "uma"))

    def test_v2_nvml_throttle_debounce_rapl_steal_cooldown_and_l2_half(self) -> None:
        # 1. SwPowerCap (0x04) alone is normal GEMV label, NOT a drift fault
        c_pwr = classify_nvml_throttle_window([0x04, 0x04, 0x04, 0x04], sm_clocks_mhz=[1493.0] * 4)
        self.assertTrue(c_pwr["sw_power_cap_seen"])
        self.assertFalse(c_pwr["hard_fault_detected"])
        self.assertFalse(c_pwr["dvfs_drift_detected"])

        # 2. Single-sample 0x08 P-state ramp glitch is debounced out
        c_glitch = classify_nvml_throttle_window([0x04, 0x0C, 0x04, 0x04], sm_clocks_mhz=[1493.0] * 4)
        self.assertFalse(c_glitch["hw_slowdown_debounced"])
        self.assertFalse(c_glitch["dvfs_drift_detected"])

        # 3. Consecutive >=2 sample 0x08 triggers hw_slowdown_debounced + drift
        c_persist = classify_nvml_throttle_window([0x04, 0x0C, 0x0C, 0x04], sm_clocks_mhz=[1493.0, 1200.0, 1200.0, 1493.0])
        self.assertTrue(c_persist["hw_slowdown_debounced"])
        self.assertTrue(c_persist["dvfs_drift_detected"])

        # 4. Thermal violation counter delta > 0 flags drift even if polling missed instant bit
        c_viol = classify_nvml_throttle_window([0x04, 0x04], thermal_violation_ns_delta=5000000)
        self.assertTrue(c_viol["dvfs_drift_detected"])

        # 5. /proc/stat steal parser strictly reads 0-indexed token 8 (NOT token 7 softirq!)
        fake_stat = "cpu  1000 20 300 50000 10 0 777 4321 0 0\ncpu0 500 10 150 25000 5 0 388 2160 0 0\n"
        self.assertEqual(parse_proc_stat_steal_ticks(fake_stat), 4321)

        # 6. World-readable 0644 RAPL constraints reader
        with tempfile.TemporaryDirectory() as td:
            rp = Path(td)
            (rp / "name").write_text("package-0\n", encoding="utf-8")
            (rp / "constraint_0_power_limit_uw").write_text("48000000\n", encoding="utf-8")
            (rp / "constraint_0_time_window_us").write_text("27983872\n", encoding="utf-8")
            (rp / "constraint_1_power_limit_uw").write_text("52000000\n", encoding="utf-8")
            (rp / "constraint_1_time_window_us").write_text("2440\n", encoding="utf-8")
            rc = read_rapl_constraints(rp)
            self.assertTrue(rc["available"])
            self.assertAlmostEqual(rc["pl1_w"], 48.0, places=2)
            self.assertAlmostEqual(rc["pl2_w"], 52.0, places=2)
            self.assertAlmostEqual(rc["pl1_time_window_s"], 27.9839, places=3)

        # 7. Short 15s cooldown fits single tau_cool_fast_s and marks tau2_identifiable=False
        ts = [float(i) for i in range(16)]
        temps = [50.0 + 30.0 * (2.718281828 ** (-t / 12.0)) for t in ts]
        cool = fit_cooldown_single_exp(ts, temps)
        self.assertTrue(cool["ok"])
        self.assertFalse(cool["tau2_identifiable"])
        self.assertAlmostEqual(cool["tau_cool_fast_s"], 12.0, delta=1.5)

        # 8. P1000 512 KiB L2 + 0.5*L2 (256 KiB) produces non-null l2_peak_read_gbps & aliasing check
        p1k = _make_synthetic_silicon_profile(gpu_available=True, vram_bw_gbps=88.0)
        p1k["gpu_device"]["l2_cache_bytes"] = 512 * 1024
        p1k["gpu_device"]["mem_clock_khz"] = 3004000
        p1k["gpu_device"]["mem_bus_width_bits"] = 128  # 2x ceiling = 96.128 GB/s
        p1k["probe5_gpu_mem_controller"]["coalesced_bw"] = [
            {"size_bytes": 256 * 1024, "read_gbps": _st(195.0), "write_gbps": _st(160.0), "copy_gbps": _st(140.0)},
            {"size_bytes": 64 * 1024 * 1024, "read_gbps": _st(88.0), "write_gbps": _st(80.0), "copy_gbps": _st(84.0)},
        ]
        d_p1k = fit_silicon_parameters(p1k)
        self.assertAlmostEqual(d_p1k["gpu_mem"]["l2_peak_read_gbps"], 195.0, places=1)
        self.assertAlmostEqual(d_p1k["gpu_mem"]["peak_read_gbps"], 88.0, places=1)
        self.assertFalse(d_p1k["gpu_mem"]["vram_aliased_flag"])

        # Aliased >1.05x physical 2x ceiling must trip vram_aliased_flag
        p1k["probe5_gpu_mem_controller"]["coalesced_bw"][1]["read_gbps"] = _st(150.0)
        self.assertTrue(fit_silicon_parameters(p1k)["gpu_mem"]["vram_aliased_flag"])

    def test_v2_csrc_audited_symbols_and_safety_guards(self) -> None:
        src = CSRC_PATH.read_text(encoding="utf-8")
        # Audited mandatory Tier-A v2 symbols present
        for sym in (
            '"schema_version\\":\\"2.0.0\\"',
            "cap_user_rdpmc",
            "if (seq & 1u)",
            "max_leaf < 7u",
            "idx != 0u",
            "pmc_width",
            "0x3f84000001ULL",
            "cudaDevAttrMaxSharedMemoryPerMultiprocessor",
            "cudaDevAttrAsyncEngineCount",
            "cudaDevAttrIntegrated",
            "cudaDevAttrPageableMemoryAccessUsesHostPageTables",
            "cudaDeviceScheduleBlockingSync",
            "AnonHugePages:",
            "clflushopt",
            "lfence",
            "st.global.wt.u64",
            "probe3_overlap_tensor",
            "cudaStreamWaitEvent(s_comp, ev_gate, 0)",
            "cpu_buf[i + 24]",
            "loaded_latency",
            "drama_row_conflict",
            "graph_k_sweep",
        ):
            self.assertIn(sym, src, f"Missing audited v2 symbol: {sym}")
        # Prohibited broken v1/pre-audit patterns absent from code
        self.assertNotIn("0x18001ULL", src)
        self.assertNotIn("0x01cdULL", src)
        self.assertNotIn("__threadfence_system();", src)
        self.assertEqual(src.count("{"), src.count("}"), "Unbalanced curly braces in orion_hw_probe.cu")
        self.assertEqual(src.count("("), src.count(")"), "Unbalanced parentheses in orion_hw_probe.cu")


if __name__ == "__main__":
    unittest.main()
