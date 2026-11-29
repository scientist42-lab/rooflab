"""Pure-CPU unit tests for orion_opt_lab.doctor, compare, and card.

Zero GPU, zero network, zero numpy: verifies Strix Halo low-TTM, RTX 3090 P2 clamp
+ high GDDR6X NVML Field-82 temp, Apple Silicon UMA, healthy/unhealthy Linux hosts,
Vulkan vs HIP tier_b_probe comparison, llama.cpp vs vLLM bench-api comparison,
hard VOID propagation, pure-SVG XML scorecard rendering (light & dark themes across
all schemas), zero em/en-dashes, zero PII, and sys.modules["numpy"] = None execution.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from unittest import mock

import orion_opt_lab
import rooflab

from orion_opt_lab.card import (
    CARD_HEIGHT,
    CARD_WIDTH,
    OKABE_ITO,
    render_svg_card,
    write_svg_card,
)
from orion_opt_lab.compare import (
    compare_runs,
    compare_to_json,
    detect_run_schema,
    render_compare_ascii,
    render_compare_markdown,
)
from orion_opt_lab.doctor import (
    VALID_CHECK_STATUSES,
    doctor_to_json,
    render_doctor_ascii,
    run_doctor,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _check_map(report: dict) -> dict[str, dict]:
    return {c["id"]: c for c in report["checks"]}


def _assert_clean_ascii_lines(testcase: unittest.TestCase, text: str, max_cols: int = 78) -> None:
    testcase.assertNotIn("\u2014", text)
    testcase.assertNotIn("\u2013", text)
    for line in text.splitlines():
        testcase.assertLessEqual(len(line), max_cols, f"Line exceeds {max_cols} cols: {line!r}")


class TestDoctor(unittest.TestCase):
    def test_strix_halo_low_ttm_and_sysfs_scan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            proc_root = root / "proc"
            sys_root = root / "sys"
            (proc_root).mkdir(parents=True)
            (proc_root / "cpuinfo").write_text(
                "processor\t: 0\nmodel name\t: AMD Ryzen AI Max+ 395\n"
                "physical id\t: 0\ncore id\t: 0\nflags\t: avx2 fma avx512f\n",
                encoding="utf-8",
            )
            mem_total_kb = 128 * 1024 * 1024
            mem_avail_kb = 112 * 1024 * 1024
            (proc_root / "meminfo").write_text(
                f"MemTotal:       {mem_total_kb} kB\n"
                f"MemAvailable:   {mem_avail_kb} kB\n"
                "SwapTotal:             0 kB\n"
                "SwapFree:              0 kB\n",
                encoding="utf-8",
            )

            ttm_dir = sys_root / "module" / "ttm" / "parameters"
            ttm_dir.mkdir(parents=True)
            # 32 GiB pages_limit out of 128 GiB RAM (25% < 50% -> FAIL)
            low_pages = (32768 * 1024 * 1024) // 4096
            (ttm_dir / "pages_limit").write_text(f"{low_pages}\n", encoding="utf-8")
            (ttm_dir / "page_pool_size").write_text(f"{low_pages}\n", encoding="utf-8")

            drm_dev = sys_root / "class" / "drm" / "card0" / "device"
            drm_dev.mkdir(parents=True)
            (drm_dev / "vendor").write_text("0x1002\n", encoding="utf-8")
            (drm_dev / "product_name").write_text("Radeon 8060S (Strix Halo)\n", encoding="utf-8")
            (drm_dev / "mem_info_vram_total").write_text(str(512 * 1024 * 1024), encoding="utf-8")
            (drm_dev / "mem_info_vram_used").write_text(str(64 * 1024 * 1024), encoding="utf-8")
            (drm_dev / "mem_info_gtt_total").write_text(str(32768 * 1024 * 1024), encoding="utf-8")
            (drm_dev / "mem_info_gtt_used").write_text(str(128 * 1024 * 1024), encoding="utf-8")

            acpi_dir = sys_root / "firmware" / "acpi"
            acpi_dir.mkdir(parents=True)
            (acpi_dir / "platform_profile").write_text("balanced\n", encoding="utf-8")

            cpufreq_dir = sys_root / "devices" / "system" / "cpu" / "cpu0" / "cpufreq"
            cpufreq_dir.mkdir(parents=True)
            (cpufreq_dir / "scaling_governor").write_text("powersave\n", encoding="utf-8")

            with (
                mock.patch("sys.platform", "linux"),
                mock.patch("orion_opt_lab.doctor.platform.system", return_value="Linux"),
                mock.patch("orion_opt_lab.roofline_probe.platform.system", return_value="Linux"),
            ):
                rep = run_doctor(proc_root=proc_root, sys_root=sys_root)
            self.assertTrue(rep["read_only"])
            self.assertEqual(rep["overall_status"], "FAIL")

            cmap = _check_map(rep)
            for chk in rep["checks"]:
                self.assertIn(chk["status"], VALID_CHECK_STATUSES)

            self.assertEqual(cmap["amd_ttm_pages_limit"]["status"], "FAIL")
            self.assertIn("ttm.pages_limit=", cmap["amd_ttm_pages_limit"]["fix_cmd"])
            self.assertIn("ttm.page_pool_size=", cmap["amd_ttm_pages_limit"]["fix_cmd"])
            self.assertIn("GRUB", cmap["amd_ttm_pages_limit"]["fix_cmd"])

            self.assertEqual(cmap["amdgpu_gtt_vram_split"]["status"], "WARN")
            self.assertEqual(cmap["amd_platform_profile"]["status"], "WARN")
            self.assertEqual(cmap["amd_uma_no_mmap"]["status"], "WARN")
            self.assertIn("--no-mmap", cmap["amd_uma_no_mmap"]["fix_cmd"])
            self.assertEqual(cmap["cpu_scaling_governor"]["status"], "WARN")
            self.assertEqual(cmap["host_swap_used"]["status"], "PASS")
            self.assertEqual(cmap["host_mem_available"]["status"], "PASS")

            ascii_out = render_doctor_ascii(rep)
            _assert_clean_ascii_lines(self, ascii_out)
            self.assertIn("[FAIL]", ascii_out)
            self.assertIn("ttm.pages_limit=", ascii_out)
            json.loads(doctor_to_json(rep))

    def test_rtx3090_p2_clamp_high_field82_temp_rebar_and_pcie(self) -> None:
        rtx_host = {
            "system": "linux",
            "cpu_model": "AMD Ryzen 9 5950X",
            "physical_cores": 16,
            "ram_total_mib": 65536,
            "ram_available_mib": 52000,
            "swap_used_mib": 0,
            "scaling_governor": "performance",
            "rlimit_core": (0, 0),
            "gpus": [
                {
                    "vendor": "NVIDIA",
                    "name": "NVIDIA GeForce RTX 3090",
                    "arch": "sm_86",
                    "cc_major": 8,
                    "cc_minor": 6,
                    "is_uma": False,
                    "vram_total_mib": 24576,
                    "vram_used_mib": 4200,
                    "vram_free_mib": 20376,
                    "pcie_gen": 3,
                    "pcie_gen_max": 4,
                    "pcie_width": 8,
                    "pcie_width_max": 16,
                    "display_active": True,
                }
            ],
        }
        nvml_hot_warn = {
            "available": True,
            "device_index": 0,
            "pstate": 2,
            "pstate_label": "P2",
            "mem_clock_mhz": 9501.0,
            "max_mem_clock_mhz": 9751.0,
            "memory_temp_c": 98.5,
            "bar1_total_mib": 256.0,
            "rebar_enabled": False,
        }
        rep_warn = run_doctor(host_info=rtx_host, nvml_info=nvml_hot_warn)
        self.assertEqual(rep_warn["overall_status"], "WARN")
        cmap = _check_map(rep_warn)
        self.assertEqual(cmap["nvidia_gpu0_p2_clamp"]["status"], "WARN")
        self.assertIn("P2", cmap["nvidia_gpu0_p2_clamp"]["measured"])
        self.assertEqual(cmap["nvidia_gpu0_memory_temp"]["status"], "WARN")
        self.assertIn("98.5 C", cmap["nvidia_gpu0_memory_temp"]["measured"])
        self.assertEqual(cmap["nvidia_gpu0_pcie_link"]["status"], "WARN")
        self.assertEqual(cmap["nvidia_gpu0_rebar_bar1"]["status"], "WARN")
        self.assertEqual(cmap["nvidia_gpu0_display_vram"]["status"], "WARN")

        # >= 105 C GDDR6X junction temp must escalate to FAIL
        nvml_crit = dict(nvml_hot_warn, memory_temp_c=106.0)
        rep_fail = run_doctor(host_info=rtx_host, nvml_info=nvml_crit)
        self.assertEqual(rep_fail["overall_status"], "FAIL")
        self.assertEqual(_check_map(rep_fail)["nvidia_gpu0_memory_temp"]["status"], "FAIL")

    def test_healthy_linux_host_and_apple_uma(self) -> None:
        healthy_host = {
            "system": "linux",
            "cpu_model": "AMD EPYC 9124",
            "physical_cores": 16,
            "ram_total_mib": 131072,
            "ram_available_mib": 115000,
            "swap_used_mib": 0,
            "scaling_governor": "performance",
            "rlimit_core": (0, 0),
            "gpus": [
                {
                    "vendor": "NVIDIA",
                    "name": "NVIDIA RTX 3090",
                    "cc_major": 8,
                    "cc_minor": 6,
                    "vram_total_mib": 24576,
                    "vram_used_mib": 120,
                    "pcie_gen": 4,
                    "pcie_gen_max": 4,
                    "pcie_width": 16,
                    "pcie_width_max": 16,
                    "pstate": 0,
                    "pstate_label": "P0",
                    "memory_temp_c": 74.0,
                    "bar1_total_mib": 24576.0,
                    "rebar_enabled": True,
                }
            ],
        }
        rep = run_doctor(host_info=healthy_host)
        self.assertEqual(rep["overall_status"], "PASS")
        self.assertEqual(rep["summary"]["fail"], 0)
        self.assertEqual(rep["summary"]["warn"], 0)
        self.assertEqual(rep["recommendations"], [])

        apple_host = {
            "system": "darwin",
            "cpu_model": "Apple M3 Max",
            "physical_cores": 16,
            "ram_total_mib": 131072,
            "ram_available_mib": 100000,
            "swap_used_mib": 0,
            "rlimit_core": (0, 0),
            "iogpu_wired_limit_mb": 0,
            "gpus": [{"vendor": "Apple", "name": "Apple M3 Max Metal GPU", "arch": "apple_metal_uma", "is_uma": True}],
        }
        rep_mac = run_doctor(host_info=apple_host)
        cmap_mac = _check_map(rep_mac)
        self.assertEqual(cmap_mac["apple_wired_limit"]["status"], "WARN")
        self.assertIn("iogpu.wired_limit_mb", cmap_mac["apple_wired_limit"]["fix_cmd"])
        self.assertEqual(cmap_mac["apple_mlx_vs_metal"]["status"], "PASS")

        # Generic Linux NVIDIA host with kernel ttm module loaded must NOT trigger AMD UMA TTM checks
        nvidia_with_ttm = dict(healthy_host, ttm={"present": True, "pages_limit_mib": 15918})
        rep_nv_ttm = run_doctor(host_info=nvidia_with_ttm)
        self.assertNotIn("amd_ttm_pages_limit", _check_map(rep_nv_ttm))

        # Pre-Turing Pascal (cc_major=6) fixed 256 MiB BAR1 is expected hardware behavior (PASS)
        pascal_host = dict(
            healthy_host,
            gpus=[
                {
                    "vendor": "NVIDIA",
                    "name": "Quadro P1000",
                    "cc_major": 6,
                    "cc_minor": 1,
                    "vram_total_mib": 4096,
                    "vram_used_mib": 120,
                    "pcie_gen": 3,
                    "pcie_gen_max": 3,
                    "pcie_width": 16,
                    "pcie_width_max": 16,
                    "pstate": 0,
                    "pstate_label": "P0",
                    "bar1_total_mib": 256.0,
                    "rebar_enabled": False,
                }
            ],
        )
        rep_pas = run_doctor(host_info=pascal_host)
        self.assertEqual(_check_map(rep_pas)["nvidia_gpu0_rebar_bar1"]["status"], "PASS")

    def test_doctor_reuses_roofline_probe_when_not_injected(self) -> None:
        fake_host = {
            "system": "linux",
            "cpu_model": "Mock CPU",
            "physical_cores": 8,
            "ram_total_mib": 32768,
            "ram_available_mib": 24000,
            "swap_used_mib": 0,
            "gpus": [{"vendor": "NVIDIA", "name": "Mock GPU", "vram_total_mib": 8192, "vram_used_mib": 100, "pcie_gen": 3, "pcie_width": 16}],
            "ttm": {},
        }
        fake_nvml = {
            "available": True,
            "device_index": 0,
            "pstate": 0,
            "pstate_label": "P0",
            "memory_temp_c": None,
            "bar1_total_mib": 8192.0,
            "rebar_enabled": True,
        }
        with (
            mock.patch("orion_opt_lab.doctor.detect_host_hardware", return_value=fake_host) as m_det,
            mock.patch("orion_opt_lab.doctor.probe_nvml_device_telemetry", return_value=fake_nvml) as m_nvml,
        ):
            rep = run_doctor()
        m_det.assert_called_once()
        m_nvml.assert_called_once_with(0)
        self.assertEqual(_check_map(rep)["nvidia_gpu0_p2_clamp"]["status"], "PASS")


class TestCompare(unittest.TestCase):
    def _make_tier_b_probe(
        self,
        *,
        backend: str,
        tg_samples: list[float],
        pp_samples: list[float],
        aa_cv: float = 0.35,
        self_consistent: bool = True,
        vm_swap_kb: int = 0,
        void: bool = False,
    ) -> dict:
        tg_avg = sum(tg_samples) / len(tg_samples)
        pp_avg = sum(pp_samples) / len(pp_samples)
        out = {
            "schema_version": "4.0.0",
            "source": "rooflab_tier_b_probe",
            "provenance": "MEASURED",
            "gpu_available": True,
            "host_meta": {"cpu_model": "Ryzen AI Max+ 395", "swap_used_mib": 0},
            "gpu_device": {
                "name": "Radeon 8060S",
                "total_vram_mib": 512,
                "free_vram_mib": 440,
                "gtt_total_mib": 98304,
                "integrated": True,
            },
            "facts": {
                "gpu_mem_bw_gbps": {"value": 212.5, "unit": "GB/s", "prov": "MEAS", "tier": "B"},
                "aa_self_determinism": {
                    "value": {
                        "repeats": 3,
                        "aa_delta_pct": 0.6,
                        "aa_cv_pct": aa_cv,
                        "self_consistent": self_consistent,
                    },
                    "prov": "MEAS",
                    "tier": "B",
                },
            },
            "tier_b": {
                "status": "MEASURED",
                "target_devices": [backend],
                "llama_bench_runs": [
                    {
                        "phase": "tg",
                        "backends": backend,
                        "model_filename": "Qwen3-30B-Q4_K_M.gguf",
                        "load_mode": "none",
                        "avg_ts": tg_avg,
                        "samples_ts": tg_samples,
                    },
                    {
                        "phase": "pp",
                        "backends": backend,
                        "model_filename": "Qwen3-30B-Q4_K_M.gguf",
                        "load_mode": "none",
                        "avg_ts": pp_avg,
                        "samples_ts": pp_samples,
                    },
                ],
                "aa_determinism": {
                    "repeats": 3,
                    "aa_delta_pct": 0.6,
                    "aa_cv_pct": aa_cv,
                    "self_consistent": self_consistent,
                },
            },
            "pct_silicon_ceiling": 74.2,
        }
        if vm_swap_kb:
            out["vm_swap_kb"] = vm_swap_kb
        if void:
            out["void"] = True
        return out

    def _make_bench_api(
        self,
        *,
        url: str,
        model: str,
        engine: str,
        tg: float,
        ttft: float,
        itl50: float,
        itl95: float,
        vram: float,
        verdict: str = "MEMORY_BW_BOUND",
        vm_swap_kb: int = 0,
        void: bool = False,
    ) -> dict:
        rep = {
            "schema_version": "1.0.0",
            "timestamp_utc": "2026-11-29T12:00:00Z",
            "url": url,
            "model": model,
            "engine": engine,
            "hardware": "NVIDIA RTX 3090",
            "max_tokens": 128,
            "memory": {
                "poller_source": "nvml",
                "peak_vram_mib": vram,
                "min_free_vram_mib": 24576.0 - vram,
                "vm_swap_kb": vm_swap_kb,
            },
            "roofline_verdict": {"verdict": verdict, "reason": "Steady decode stream"},
            "levels": [
                {
                    "concurrency": 1,
                    "requests_total": 4,
                    "requests_ok": 4,
                    "requests_failed": 0,
                    "ttft_p50_ms": ttft,
                    "ttft_p95_ms": ttft * 1.15,
                    "itl_p50_ms": itl50,
                    "itl_p95_ms": itl95,
                    "per_stream_decode_tps": tg,
                    "aggregate_tps": tg,
                }
            ],
            "pct_silicon_ceiling": 81.5,
        }
        if void:
            rep["void"] = True
        return rep

    def test_compare_vulkan_vs_hip_tier_b_probe_with_stats(self) -> None:
        vk = self._make_tier_b_probe(
            backend="Vulkan0",
            tg_samples=[51.2, 51.5, 51.4, 51.1, 51.3],
            pp_samples=[310.0, 312.0, 311.0, 309.0, 310.5],
        )
        hip = self._make_tier_b_probe(
            backend="ROCm0",
            tg_samples=[58.6, 58.9, 58.7, 58.5, 58.8],
            pp_samples=[480.0, 482.0, 479.0, 481.0, 480.5],
        )
        self.assertEqual(detect_run_schema(vk), "tier_b_probe")
        cmp_rep = compare_runs(vk, hip, label_a="Vulkan RADV", label_b="ROCm HIP")

        self.assertFalse(cmp_rep["void"])
        self.assertEqual(cmp_rep["winner"], "B")
        self.assertEqual(cmp_rep["winner_label"], "ROCm HIP")
        self.assertEqual(cmp_rep["verdict"], "B_WINS")
        self.assertEqual(cmp_rep["arms"]["a"]["provenance"], "MEAS")
        self.assertEqual(cmp_rep["arms"]["a"]["aa_status"]["status"], "PASS")

        ps = cmp_rep["primary_stats"]
        self.assertIsNotNone(ps)
        pt = ps["paired_student_t"]
        hl = ps["hodges_lehmann"]
        self.assertTrue(pt["significant"])
        self.assertGreater(pt["mean_delta_pct"], 10.0)
        self.assertLess(pt["p_value"], 0.01)
        self.assertLess(hl["mann_whitney_p_value"], 0.05)
        self.assertGreater(hl["shift_pct"], 10.0)

        ascii_tbl = render_compare_ascii(cmp_rep)
        _assert_clean_ascii_lines(self, ascii_tbl)
        self.assertIn("ROCm HIP", ascii_tbl)
        self.assertIn("Student-t", ascii_tbl)
        self.assertIn("Hodges-Lehmann", ascii_tbl)

        md = render_compare_markdown(cmp_rep)
        self.assertNotIn("\u2014", md)
        self.assertNotIn("\u2013", md)
        self.assertIn("Paired Student-t", md)
        json.loads(compare_to_json(cmp_rep))

    def test_compare_llamacpp_vs_vllm_bench_api(self) -> None:
        llama_api = self._make_bench_api(
            url="http://127.0.0.1:8081/v1",
            model="Qwen2.5-14B",
            engine="llamacpp",
            tg=62.4,
            ttft=145.0,
            itl50=16.0,
            itl95=19.8,
            vram=11200.0,
        )
        vllm_api = self._make_bench_api(
            url="http://127.0.0.1:8000/v1",
            model="Qwen2.5-14B",
            engine="vllm",
            tg=74.8,
            ttft=92.0,
            itl50=13.4,
            itl95=15.9,
            vram=18400.0,
        )
        cmp_rep = compare_runs(llama_api, vllm_api, label_a="llama.cpp", label_b="vLLM Marlin")
        self.assertFalse(cmp_rep["void"])
        self.assertEqual(cmp_rep["winner"], "B")
        mmap = {m["key"]: m for m in cmp_rep["metrics"]}
        self.assertGreater(mmap["tg_tps"]["delta_pct"], 15.0)
        self.assertLess(mmap["ttft_ms"]["delta_pct"], -30.0)
        self.assertGreater(mmap["ttft_ms"]["improvement_pct"], 30.0)
        self.assertEqual(mmap["ttft_ms"]["better_arm"], "B")
        self.assertEqual(mmap["peak_vram_mib"]["better_arm"], "A")

    def test_void_propagation_refuses_winner_on_swap_or_void(self) -> None:
        clean_arm = self._make_bench_api(
            url="http://127.0.0.1:8081/v1",
            model="M",
            engine="llamacpp",
            tg=50.0,
            ttft=120.0,
            itl50=20.0,
            itl95=24.0,
            vram=3700.0,
        )
        swap_arm = self._make_bench_api(
            url="http://127.0.0.1:8000/v1",
            model="M",
            engine="vllm",
            tg=95.0,
            ttft=80.0,
            itl50=10.5,
            itl95=12.0,
            vram=3800.0,
            vm_swap_kb=8192,
        )
        cmp_swap = compare_runs(clean_arm, swap_arm, label_a="clean", label_b="swapped")
        self.assertTrue(cmp_swap["void"])
        self.assertEqual(cmp_swap["verdict"], "VOID")
        self.assertIsNone(cmp_swap["winner"])
        self.assertEqual(cmp_swap["winner_label"], "VOID")
        self.assertTrue(any("VMSWAP_NONZERO" in r for r in cmp_swap["void_reasons"]))
        for m in cmp_swap["metrics"]:
            self.assertIsNone(m["delta_pct"])
            self.assertIsNone(m["better_arm"])
            self.assertTrue(m["suppressed_due_to_void"])

        ascii_void = render_compare_ascii(cmp_swap)
        _assert_clean_ascii_lines(self, ascii_void)
        self.assertIn("VOID", ascii_void)
        self.assertIn("NO WINNER", ascii_void)

        # Explicit void=True on Arm A must also propagate VOID
        void_arm = self._make_tier_b_probe(
            backend="Vulkan0",
            tg_samples=[40.0, 41.0],
            pp_samples=[200.0, 205.0],
            void=True,
        )
        ok_arm = self._make_tier_b_probe(
            backend="ROCm0",
            tg_samples=[55.0, 56.0],
            pp_samples=[300.0, 305.0],
        )
        cmp_explicit = compare_runs(void_arm, ok_arm)
        self.assertTrue(cmp_explicit["void"])
        self.assertIsNone(cmp_explicit["winner"])
        self.assertEqual(cmp_explicit["verdict"], "VOID")

    def test_compare_autopilot_and_ab_gate_schemas(self) -> None:
        auto_plan = {
            "schema_version": "3.4.0",
            "stage0_hardware": {"profile_name": "p52", "gpu_name": "Quadro P1000", "memory_summary": {"usable_gpu_mib": 3830}},
            "stage1_plan": {
                "model_summary": {"name": "Model-X"},
                "selected_knobs": {"engine": "llamacpp"},
                "pareto_candidates": [{"vram_mib": 2700.0}],
                "bottleneck_breakdown": {"predicted_tok_s": 60.0, "pct_of_silicon_ceiling": 72.0},
            },
            "stage2_ab_gate": {"status": "SKIPPED_PLAN_ONLY"},
        }
        auto_meas = {
            "schema_version": "3.4.0",
            "stage0_hardware": {"profile_name": "p52", "gpu_name": "Quadro P1000", "memory_summary": {"usable_gpu_mib": 3830}},
            "stage1_plan": {
                "model_summary": {"name": "Model-X"},
                "selected_knobs": {"engine": "llamacpp"},
                "pareto_candidates": [{"vram_mib": 2700.0}],
                "bottleneck_breakdown": {"predicted_tok_s": 60.0, "pct_of_silicon_ceiling": 78.5},
            },
            "stage2_ab_gate": {
                "status": "EXECUTED",
                "verdict": "STAT_WIN",
                "void": False,
                "parity_status": "BIT_EXACT",
                "peak_vram_mib": 2750.0,
                "max_swap_delta_kb": 0,
                "off_values": [60.0, 60.2, 59.9],
                "on_values": [68.4, 68.7, 68.5],
            },
        }
        self.assertEqual(detect_run_schema(auto_plan), "autopilot")
        cmp_auto = compare_runs(auto_plan, auto_meas, label_a="Prior Plan", label_b="Executed AB")
        self.assertFalse(cmp_auto["void"])
        self.assertEqual(cmp_auto["arms"]["a"]["provenance"], "PRIOR")
        self.assertEqual(cmp_auto["arms"]["b"]["provenance"], "MEAS")
        self.assertEqual(cmp_auto["winner"], "B")

        ab_off = {
            "label": "baseline",
            "compare_arm": "off",
            "off_values": [30.1, 30.2, 30.0, 30.3],
            "on_values": [33.5, 33.7, 33.6, 33.8],
            "peak_vram_mib": 3500.0,
            "vram_cap_mib": 3900.0,
            "max_swap_delta_kb": 0,
            "parity_status": "BIT_EXACT",
        }
        ab_on = dict(ab_off, label="candidate", compare_arm="on")
        self.assertEqual(detect_run_schema(ab_off), "ab_gate")
        cmp_ab = compare_runs(ab_off, ab_on)
        self.assertFalse(cmp_ab["void"])
        self.assertEqual(cmp_ab["winner"], "B")
        self.assertTrue(cmp_ab["primary_stats"]["paired_student_t"]["significant"])


class TestCard(unittest.TestCase):
    def _assert_valid_svg_xml(self, svg: str) -> ET.Element:
        self.assertNotIn("\u2014", svg)
        self.assertNotIn("\u2013", svg)
        root = ET.fromstring(svg)
        self.assertTrue(root.tag.endswith("svg"))
        self.assertEqual(root.attrib.get("width"), str(CARD_WIDTH))
        self.assertEqual(root.attrib.get("height"), str(CARD_HEIGHT))
        self.assertEqual(root.attrib.get("viewBox"), f"0 0 {CARD_WIDTH} {CARD_HEIGHT}")
        return root

    def test_svg_card_across_all_schemas_and_themes(self) -> None:
        bench_rep = {
            "schema_version": "1.0.0",
            "timestamp_utc": "2026-11-29T12:00:00Z",
            "url": "http://127.0.0.1:8000/v1",
            "model": "Test&Model <Q4_K>",
            "engine": "vllm",
            "hardware": "RTX 3090",
            "memory": {"poller_source": "nvml", "peak_vram_mib": 16420.0, "min_free_vram_mib": 8156.0, "vm_swap_kb": 0},
            "roofline_verdict": {"verdict": "COMPUTE_BOUND", "reason": "Batched decode scales well"},
            "levels": [
                {
                    "concurrency": 1,
                    "requests_total": 4,
                    "requests_ok": 4,
                    "ttft_p50_ms": 84.0,
                    "itl_p50_ms": 8.1,
                    "itl_p95_ms": 9.4,
                    "per_stream_decode_tps": 123.4,
                    "aggregate_tps": 123.4,
                }
            ],
            "pct_silicon_ceiling": 82.6,
        }
        for theme in ("light", "dark"):
            svg = render_svg_card(bench_rep, theme=theme)
            self._assert_valid_svg_xml(svg)
            self.assertIn("MEAS/B", svg)
            self.assertIn("COMPUTE", svg)
            self.assertIn("123.4 t/s", svg)
            self.assertIn("82.6%", svg)
            self.assertIn("&amp;", svg)
            self.assertTrue(any(c in svg for c in OKABE_ITO.values()))

        # Compare schema
        cmp_rep = compare_runs(
            {"tg_tps": 42.0, "pp_tps": 250.0, "peak_vram_mib": 3200.0, "vm_swap_kb": 0, "provenance": "MEAS"},
            {"tg_tps": 55.5, "pp_tps": 310.0, "peak_vram_mib": 3180.0, "vm_swap_kb": 0, "provenance": "MEAS", "pct_silicon_ceiling": 79.1},
            label_a="Baseline",
            label_b="Tuned",
        )
        svg_cmp = render_svg_card(cmp_rep, theme="dark")
        self._assert_valid_svg_xml(svg_cmp)
        self.assertIn("MEAS/B", svg_cmp)
        self.assertIn("42.0 -&gt; 55.5", svg_cmp)

        # Autopilot plan-only (PRIOR) schema
        auto_rep = {
            "schema_version": "3.4.0",
            "stage0_hardware": {
                "profile_name": "strix-halo-128g",
                "topology_class": "uma_amd_apu",
                "gpu_name": "Radeon 8060S",
                "memory_summary": {"usable_gpu_mib": 98304},
            },
            "stage1_plan": {
                "model_summary": {"name": "Synthetic-30B-A3B"},
                "selected_knobs": {"engine": "llamacpp"},
                "pareto_candidates": [{"placement": "full_gpu", "vram_mib": 19200.0}],
                "bottleneck_breakdown": {
                    "dominant_bottleneck": "UMA_CONTENTION",
                    "predicted_tok_s": 57.3,
                    "silicon_ceiling_tok_s": 78.0,
                    "pct_of_silicon_ceiling": 73.5,
                    "next_highest_roi": "Test Vulkan vs HIP",
                },
            },
            "stage2_ab_gate": {"status": "SKIPPED_PLAN_ONLY", "max_swap_delta_kb": 0, "parity_status": "NOT_RUN"},
        }
        svg_auto = render_svg_card(auto_rep, theme="light")
        self._assert_valid_svg_xml(svg_auto)
        self.assertIn("PRIOR", svg_auto)
        self.assertIn("PCIe/UMA", svg_auto)
        self.assertIn("57.3 t/s", svg_auto)

        # VOID input across both themes
        void_rep = compare_runs(
            {"tg_tps": 50.0, "vm_swap_kb": 0},
            {"tg_tps": 80.0, "vm_swap_kb": 2048},
        )
        for theme in ("light", "dark"):
            svg_void = render_svg_card(void_rep, theme=theme)
            self._assert_valid_svg_xml(svg_void)
            self.assertIn("VOID", svg_void)
            self.assertIn(OKABE_ITO["vermilion"], svg_void)

        # Invalid theme raises ValueError
        with self.assertRaises(ValueError):
            render_svg_card(bench_rep, theme="neon")

        # write_svg_card persists valid XML
        with tempfile.TemporaryDirectory() as tmp:
            dst = write_svg_card(bench_rep, pathlib.Path(tmp) / "nested" / "card.svg", title="Custom Title")
            self.assertTrue(dst.is_file())
            txt = dst.read_text(encoding="utf-8")
            self._assert_valid_svg_xml(txt)
            self.assertIn("Custom Title", txt)

        # fit + tier_b_probe (MEAS/B & MEAS/A) + LAUNCH bottleneck tag + zero hardcoded numbers
        fit_rep = {
            "schema_version": "1.0.0",
            "kv_dtype": "q8_0",
            "hardware": {"name": "Custom Host 999", "topology": "uma", "vram_usable_mib": 98304, "provenance": "PRIOR"},
            "counts": {"FULL_UMA": 1, "OOM": 0},
            "recommendations": {"fastest_runnable": "Synthetic-99B", "largest_runnable": "Synthetic-99B"},
            "models": [
                {
                    "model_name": "Synthetic-99B",
                    "placement_mode": "FULL_UMA",
                    "pred_tg_tps": 987.6,
                    "pred_pp_tps": 4321.0,
                    "vram_used_mib": 54321.0,
                    "max_safe_ctx": 32768,
                    "pct_silicon_ceiling": 88.8,
                }
            ],
        }
        svg_fit = render_svg_card(fit_rep, theme="light")
        self._assert_valid_svg_xml(svg_fit)
        self.assertIn("PRIOR", svg_fit)
        self.assertIn("987.6 t/s", svg_fit)
        self.assertIn("88.8%", svg_fit)
        self.assertNotIn("70.12", svg_fit)

        tb_tier_a_only = {
            "schema_version": "4.0.0",
            "source": "rooflab_tier_b_probe",
            "gpu_available": False,
            "host_meta": {"cpu_model": "Test CPU", "swap_used_mib": 0},
            "facts": {"cpu_ram_total_mib": {"value": 32768, "prov": "MEAS", "tier": "A"}},
            "tier_b": {"status": "UNAVAILABLE_NO_BINARIES", "target_devices": ["CPU"]},
        }
        svg_tb_a = render_svg_card(tb_tier_a_only, theme="dark")
        self._assert_valid_svg_xml(svg_tb_a)
        self.assertIn("MEAS/A", svg_tb_a)

        tb_tier_b = {
            "schema_version": "4.0.0",
            "source": "rooflab_tier_b_probe",
            "gpu_available": True,
            "host_meta": {"cpu_model": "Test CPU", "swap_used_mib": 0},
            "gpu_device": {"name": "Test GPU", "total_vram_mib": 24576, "free_vram_mib": 24000, "integrated": False},
            "facts": {
                "cpu_ram_total_mib": {"value": 65536, "prov": "MEAS", "tier": "A"},
                "gpu_mem_bw_gbps": {"value": 810.5, "prov": "MEAS", "tier": "B"},
            },
            "tier_b": {
                "status": "MEASURED",
                "target_devices": ["CUDA0"],
                "llama_bench_runs": [{"phase": "tg", "avg_ts": 145.2}, {"phase": "pp", "avg_ts": 2200.0}],
            },
            "pct_silicon_ceiling": 86.4,
        }
        svg_tb_b = render_svg_card(tb_tier_b, theme="light")
        self._assert_valid_svg_xml(svg_tb_b)
        self.assertIn("MEAS/B", svg_tb_b)
        self.assertIn("145.2 t/s", svg_tb_b)

        launch_rep = {"label": "Launch Test", "tg_tps": 321.0, "bottleneck": "LAUNCH_BARRIER", "pct_silicon_ceiling": 61.5}
        svg_launch = render_svg_card(launch_rep)
        self._assert_valid_svg_xml(svg_launch)
        self.assertIn("LAUNCH", svg_launch)


class TestZeroNumpy(unittest.TestCase):
    def test_all_three_modules_work_with_numpy_disabled(self) -> None:
        script = (
            "import sys, xml.etree.ElementTree as ET\n"
            "sys.modules['numpy'] = None\n"
            "from orion_opt_lab.doctor import run_doctor, render_doctor_ascii\n"
            "from orion_opt_lab.compare import compare_runs, render_compare_ascii, render_compare_markdown\n"
            "from orion_opt_lab.card import render_svg_card\n"
            "doc = run_doctor(host_info={'system': 'linux', 'ram_total_mib': 32768, 'ram_available_mib': 28000, 'swap_used_mib': 0, 'rlimit_core': (0, 0), 'scaling_governor': 'performance', 'gpus': []})\n"
            "assert doc['overall_status'] == 'PASS'\n"
            "assert 'ROOFLAB DOCTOR' in render_doctor_ascii(doc)\n"
            "a = {'tg_tps': 40.0, 'tg_samples': [40.0, 40.2, 39.8, 40.1], 'vm_swap_kb': 0, 'provenance': 'MEAS'}\n"
            "b = {'tg_tps': 48.0, 'tg_samples': [48.0, 48.3, 47.9, 48.2], 'vm_swap_kb': 0, 'provenance': 'MEAS'}\n"
            "cmp = compare_runs(a, b)\n"
            "assert cmp['winner'] == 'B'\n"
            "assert cmp['primary_stats']['paired_student_t']['significant'] is True\n"
            "assert cmp['primary_stats']['hodges_lehmann']['shift_pct'] > 15.0\n"
            "assert 'ROOFLAB COMPARE' in render_compare_ascii(cmp)\n"
            "assert 'Hodges-Lehmann' in render_compare_markdown(cmp)\n"
            "svg = render_svg_card(cmp, theme='dark')\n"
            "ET.fromstring(svg)\n"
            "print('ZERO_NUMPY_OK')\n"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)
        proc = subprocess.run(
            [sys.executable, "-B", "-c", script],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")
        self.assertIn("ZERO_NUMPY_OK", proc.stdout)


class TestCliDoctorCompareCard(unittest.TestCase):
    def test_cli_doctor_json_and_out_without_numpy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_path = pathlib.Path(tmp) / "doctor.json"
            script = (
                "import sys\n"
                "sys.modules['numpy'] = None\n"
                "from rooflab.cli import main\n"
                f"rc = main(['doctor', '--json', '--out', {str(out_path)!r}])\n"
                "raise SystemExit(rc)\n"
            )
            env = dict(os.environ)
            env["PYTHONPATH"] = str(REPO_ROOT)
            proc = subprocess.run(
                [sys.executable, "-B", "-c", script],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            stdout_doc = json.loads(proc.stdout)
            file_doc = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(stdout_doc["schema_version"], "1.0.0")
            self.assertEqual(stdout_doc["overall_status"], file_doc["overall_status"])
            self.assertTrue(file_doc["read_only"])

    def test_cli_compare_json_md_and_void_without_numpy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = pathlib.Path(tmp)
            a_path = tmp_dir / "a.json"
            b_path = tmp_dir / "b.json"
            c_void_path = tmp_dir / "c_void.json"
            cmp_json = tmp_dir / "cmp.json"
            cmp_md = tmp_dir / "cmp.md"
            void_json = tmp_dir / "void.json"
            a_path.write_text(
                json.dumps({"tg_tps": 41.0, "tg_samples": [41.0, 41.2, 40.9], "vm_swap_kb": 0, "provenance": "MEAS"}),
                encoding="utf-8",
            )
            b_path.write_text(
                json.dumps({"tg_tps": 52.0, "tg_samples": [52.0, 52.3, 51.8], "vm_swap_kb": 0, "provenance": "MEAS"}),
                encoding="utf-8",
            )
            c_void_path.write_text(
                json.dumps({"tg_tps": 80.0, "tg_samples": [80.0, 80.5, 80.2], "vm_swap_kb": 4096, "provenance": "MEAS"}),
                encoding="utf-8",
            )
            script = (
                "import sys\n"
                "sys.modules['numpy'] = None\n"
                "from rooflab.cli import main\n"
                f"rc1 = main(['compare', {str(a_path)!r}, {str(b_path)!r}, '--label-a', 'Vulkan', '--label-b', 'HIP', '--json', '--out', {str(cmp_json)!r}])\n"
                f"rc2 = main(['compare', {str(a_path)!r}, {str(b_path)!r}, '--md', '--out', {str(cmp_md)!r}])\n"
                f"rc3 = main(['compare', {str(a_path)!r}, {str(c_void_path)!r}, '--json', '--out', {str(void_json)!r}])\n"
                "assert rc1 == 0 and rc2 == 0, f'unexpected rc1={rc1}, rc2={rc2}'\n"
                "assert rc3 == 2, f'expected VOID exit code 2, got {rc3}'\n"
            )
            env = dict(os.environ)
            env["PYTHONPATH"] = str(REPO_ROOT)
            proc = subprocess.run(
                [sys.executable, "-B", "-c", script],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            rep = json.loads(cmp_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["winner"], "B")
            self.assertEqual(rep["winner_label"], "HIP")
            self.assertIn("## rooflab Compare:", cmp_md.read_text(encoding="utf-8"))
            void_rep = json.loads(void_json.read_text(encoding="utf-8"))
            self.assertTrue(void_rep["void"])
            self.assertEqual(void_rep["verdict"], "VOID")
            self.assertIsNone(void_rep["winner"])

    def test_cli_card_light_and_dark_svg_without_numpy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = pathlib.Path(tmp)
            rep_path = tmp_dir / "bench.json"
            svg_path = tmp_dir / "scorecard.svg"
            rep_path.write_text(
                json.dumps(
                    {
                        "schema_version": "1.0.0",
                        "url": "http://127.0.0.1:8000/v1",
                        "model": "CLI-Test-Model",
                        "engine": "vllm",
                        "memory": {"poller_source": "nvml", "peak_vram_mib": 12000.0, "vm_swap_kb": 0},
                        "roofline_verdict": {"verdict": "MEMORY_BW_BOUND", "reason": "CLI smoke check"},
                        "levels": [
                            {
                                "concurrency": 1,
                                "requests_total": 2,
                                "requests_ok": 2,
                                "ttft_p50_ms": 65.0,
                                "itl_p50_ms": 10.0,
                                "itl_p95_ms": 11.5,
                                "per_stream_decode_tps": 99.5,
                                "aggregate_tps": 99.5,
                            }
                        ],
                        "pct_silicon_ceiling": 80.2,
                    }
                ),
                encoding="utf-8",
            )
            script = (
                "import sys\n"
                "sys.modules['numpy'] = None\n"
                "import rooflab\n"
                "from rooflab.cli import main\n"
                "assert callable(rooflab.run_doctor)\n"
                "assert callable(rooflab.compare_runs)\n"
                "assert callable(rooflab.write_svg_card)\n"
                f"rc = main(['card', {str(rep_path)!r}, '--out', {str(svg_path)!r}, '--title', 'CLI Card', '--theme', 'dark'])\n"
                "raise SystemExit(rc)\n"
            )
            env = dict(os.environ)
            env["PYTHONPATH"] = str(REPO_ROOT)
            proc = subprocess.run(
                [sys.executable, "-B", "-c", script],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertTrue(svg_path.is_file())
            svg_txt = svg_path.read_text(encoding="utf-8")
            root = ET.fromstring(svg_txt)
            self.assertEqual(root.attrib.get("width"), str(CARD_WIDTH))
            self.assertEqual(root.attrib.get("height"), str(CARD_HEIGHT))
            self.assertIn("CLI Card", svg_txt)
            self.assertIn("99.5 t/s", svg_txt)


class TestHardeningRegressionsAndParity(unittest.TestCase):
    def test_compare_rejects_nan_negative_host_swap_and_untrusted_allow_swap(self) -> None:
        clean = {"tg_tps": 40.0, "vm_swap_kb": 0, "peak_vram_mib": 3200.0, "provenance": "MEAS"}

        for bad_arm in (
            {"tg_tps": 90.0, "vm_swap_kb": float("nan")},
            {"tg_tps": 90.0, "vm_swap_kb": float("inf")},
            {"tg_tps": 90.0, "vm_swap_kb": -4.0},
            {"tg_tps": 90.0, "peak_vram_mib": float("nan")},
            {"tg_tps": 90.0, "peak_vram_mib": -128.0},
            {"tg_tps": 90.0, "peak_gtt_mib": -1.0},
        ):
            rep = compare_runs(clean, bad_arm)
            self.assertTrue(rep["void"], msg=f"bad telemetry did not VOID: {bad_arm}")
            self.assertEqual(rep["verdict"], "VOID")
            self.assertIsNone(rep["winner"])

        # Untrusted JSON allow_swap must NEVER suppress VOID
        smuggled = {"tg_tps": 99.0, "vm_swap_kb": 2048, "allow_swap": True, "provenance": "MEAS"}
        rep_untrusted = compare_runs(clean, smuggled)
        self.assertTrue(rep_untrusted["void"])
        self.assertEqual(rep_untrusted["verdict"], "VOID")

        # Only explicit parameter allow_swap=True suppresses swap VOID
        rep_explicit = compare_runs(clean, smuggled, allow_swap=True)
        self.assertFalse(rep_explicit["void"])
        self.assertEqual(rep_explicit["winner"], "B")

        # tier_b_probe host_meta["swap_used_mib"] > 0 -> VOID
        tb_clean = TestCompare()._make_tier_b_probe(backend="CUDA0", tg_samples=[50.0, 50.2], pp_samples=[200.0, 201.0])
        tb_swap = TestCompare()._make_tier_b_probe(backend="CUDA0", tg_samples=[60.0, 60.2], pp_samples=[250.0, 251.0])
        tb_swap["host_meta"]["swap_used_mib"] = 64
        rep_tb = compare_runs(tb_clean, tb_swap)
        self.assertTrue(rep_tb["void"])
        self.assertTrue(any("VMSWAP_HOST_ACTIVE" in r for r in rep_tb["void_reasons"]))

        # Unsampled swap on bench-api and fit -> None (never fabricated 0.0)
        api_no_swap = {
            "url": "http://127.0.0.1:8081/v1",
            "memory": {"poller_source": "nvml", "peak_vram_mib": 8000.0},
            "levels": [{"concurrency": 1, "requests_total": 1, "requests_ok": 1, "per_stream_decode_tps": 55.0}],
        }
        fit_arm = {
            "schema_version": "1.0.0",
            "hardware": {"name": "Host", "topology": "uma", "provenance": "PRIOR"},
            "counts": {"FULL_UMA": 1, "OOM": 0},
            "models": [{"model_name": "M1", "placement_mode": "FULL_UMA", "pred_tg_tps": 60.0, "vram_used_mib": 7000.0}],
        }
        rep_noswap = compare_runs(api_no_swap, fit_arm)
        sw_row = next(m for m in rep_noswap["metrics"] if m["key"] == "vm_swap_kb")
        self.assertIsNone(sw_row["val_a"])
        self.assertIsNone(sw_row["val_b"])

        # engine_adapter.engine on autopilot report
        ap_rep = {
            "stage0_hardware": {"gpu_name": "RTX 3090", "topology_class": "discrete_cuda", "memory_summary": {"usable_gpu_mib": 23000}},
            "stage1_plan": {"model_summary": {"name": "Qwen"}, "selected_knobs": {"engine": "llamacpp"}, "bottleneck_breakdown": {"predicted_tok_s": 120.0}},
            "stage2_ab_gate": {"status": "SKIPPED_PLAN_ONLY"},
            "engine_adapter": {"engine": "vllm"},
        }
        rep_eng = compare_runs(clean, ap_rep)
        self.assertEqual(rep_eng["arms"]["b"]["engine"], "vllm")

    def test_card_null_delta_ctrl_chars_na_swap_void_provenance_and_symlink(self) -> None:
        # 1) tier_b_probe tg_delta_pct=None + control chars + host swap VOID
        tb_none_delta = {
            "schema_version": "4.0.0",
            "source": "rooflab_tier_b_probe",
            "gpu_available": False,
            "host_meta": {"cpu_model": "CPU\x1b[31mTest\x07\x00", "swap_used_mib": 0},
            "facts": {"cpu_ram_total_mib": {"value": 32768, "prov": "MEAS", "tier": "A"}},
            "tier_b": {
                "status": "MEASURED",
                "target_devices": ["CPU"],
                "mmap_comparison": {"recommended_load_mode": "mmap", "tg_delta_pct": None},
            },
            "engine_preference": "llamacpp",
        }
        svg_ok = render_svg_card(tb_none_delta)
        ET.fromstring(svg_ok)
        self.assertIn("none vs mmap: n/a", svg_ok)
        self.assertNotIn("\x1b", svg_ok)
        self.assertNotIn("\x00", svg_ok)

        tb_swapped = {**tb_none_delta, "host_meta": {"cpu_model": "CPU", "swap_used_mib": 128}}
        svg_tb_void = render_svg_card(tb_swapped)
        ET.fromstring(svg_tb_void)
        self.assertIn("VOID", svg_tb_void)

        # 2) bench-api without vm_swap_kb displays "Swap: N/A" (never "0 kB") & VRAM cap breach VOIDs
        api_unsampled = {
            "url": "http://127.0.0.1:8000/v1",
            "model": "Test\x1bModel",
            "engine_adapter": {"engine": "vllm"},
            "memory": {"poller_source": "nvml", "peak_vram_mib": 18000.0},
            "levels": [{"concurrency": 1, "requests_total": 1, "requests_ok": 1, "per_stream_decode_tps": 70.0}],
        }
        svg_api = render_svg_card(api_unsampled)
        ET.fromstring(svg_api)
        self.assertIn("Swap: N/A", svg_api)
        self.assertNotIn("0 kB", svg_api)
        self.assertIn("Engine: vllm", svg_api)

        api_vram_breach = {**api_unsampled, "vram_cap_mib": 16000.0}
        svg_vram_void = render_svg_card(api_vram_breach)
        ET.fromstring(svg_vram_void)
        self.assertIn("VOID", svg_vram_void)

        # 3) autopilot safety_void / max_swap_delta_kb > 0 enforces VOID
        auto_swap_void = {
            "stage0_hardware": {"gpu_name": "RTX 3090", "topology_class": "discrete_cuda", "memory_summary": {"usable_gpu_mib": 23000}},
            "stage1_plan": {"model_summary": {"name": "M1"}, "selected_knobs": {}, "bottleneck_breakdown": {"predicted_tok_s": 50.0}},
            "stage2_ab_gate": {"status": "EXECUTED", "max_swap_delta_kb": 1024, "safety_void": False, "on_values": [50.0]},
            "engine_adapter": {"engine": "sglang"},
        }
        svg_ap_void = render_svg_card(auto_swap_void)
        ET.fromstring(svg_ap_void)
        self.assertIn("VOID", svg_ap_void)
        self.assertIn("Engine: sglang", svg_ap_void)

        # 4) fit card distinguishes HW: MEAS/B from EST provenance badge +Swap: N/A + engine_preference
        fit_meas_hw = {
            "schema_version": "1.0.0",
            "kv_dtype": "q8_0",
            "engine_preference": "vllm",
            "hardware": {"name": "RTX 3090", "topology": "discrete_cuda", "vram_usable_mib": 23000, "provenance": "MEAS/B"},
            "counts": {"FULL_GPU": 1, "OOM": 0},
            "recommendations": {"fastest_runnable": "ModelX", "largest_runnable": "ModelX"},
            "models": [{"model_name": "ModelX", "placement_mode": "FULL_GPU", "pred_tg_tps": 150.0, "vram_used_mib": 18000.0}],
        }
        svg_fit = render_svg_card(fit_meas_hw)
        ET.fromstring(svg_fit)
        self.assertIn(">EST<", svg_fit)
        self.assertIn("HW: MEAS/B", svg_fit)
        self.assertIn("Swap: N/A", svg_fit)
        self.assertIn("Engine: vllm", svg_fit)

        # 5) write_svg_card rejects symlinks
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = pathlib.Path(tmp)
            target = tmp_dir / "real.svg"
            target.write_text("original", encoding="utf-8")
            link = tmp_dir / "link.svg"
            try:
                link.symlink_to(target)
            except (OSError, NotImplementedError):
                pass
            else:
                with self.assertRaises(OSError):
                    write_svg_card(api_unsampled, link)
                self.assertEqual(target.read_text(encoding="utf-8"), "original")

    def test_stats_cli_and_build_parser_without_numpy_or_resource_and_version_040(self) -> None:
        pyproject_txt = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        m_ver = re.search(r'^version\s*=\s*"([^"]+)"', pyproject_txt, re.M)
        self.assertIsNotNone(m_ver)
        expected_ver = "0.4.1"
        self.assertEqual(m_ver.group(1), expected_ver)
        self.assertEqual(rooflab.__version__, expected_ver)
        self.assertEqual(orion_opt_lab.__version__, expected_ver)

        script = (
            "import io, json, sys\n"
            "from contextlib import redirect_stdout\n"
            "sys.modules['numpy'] = None\n"
            "sys.modules['scipy'] = None\n"
            "sys.modules['resource'] = None\n"
            "sys.argv = ['rooflab', '--help']\n"
            "from rooflab.cli import build_parser, main\n"
            "from orion_opt_lab.cli import _envelope_from_detected\n"
            "p = build_parser()\n"
            "assert p.prog == 'rooflab', p.prog\n"
            "buf_ver = io.StringIO()\n"
            "with redirect_stdout(buf_ver):\n"
            "    try:\n"
            "        p.parse_args(['--version'])\n"
            "    except SystemExit as exc:\n"
            "        assert exc.code == 0\n"
            "assert '0.4.1' in buf_ver.getvalue(), buf_ver.getvalue()\n"
            "buf_eng = io.StringIO()\n"
            "with redirect_stdout(buf_eng):\n"
            "    assert main(['probe', '--list-engines']) == 0\n"
            "assert 'v0.4.1' in buf_eng.getvalue(), buf_eng.getvalue()\n"
            "for args in (\n"
            "    ['stats', 'ab', '--off', '10,10.1,10.2', '--on', '11,11.1,11.2'],\n"
            "    ['stats', 'aa', '--values', '24.0,24.1,23.9,24.05'],\n"
            "    ['stats', 'adapt', '--off', '10,10.1,10.2', '--on', '11,11.1,11.2'],\n"
            "):\n"
            "    out = io.StringIO()\n"
            "    with redirect_stdout(out):\n"
            "        assert main(args) == 0\n"
            "    json.loads(out.getvalue())\n"
            "from orion_opt_lab.roofline_probe import detect_host_silicon\n"
            "det = detect_host_silicon(profile_override='cpu')\n"
            "det['provenance'] = 'MEAS'\n"
            "env = _envelope_from_detected(det)\n"
            "assert env.provenance == 'MEAS', env.provenance\n"
            "print('STDLIB_CLI_STATS_OK')\n"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)
        proc = subprocess.run(
            [sys.executable, "-B", "-c", script],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        self.assertIn("STDLIB_CLI_STATS_OK", proc.stdout)

    def test_documented_cli_commands_parse_cleanly(self) -> None:
        from rooflab.cli import build_parser

        parser = build_parser()
        doc_paths = [
            REPO_ROOT / "README.md",
            REPO_ROOT / "docs" / "HARDWARE_GUIDES.md",
        ]
        extracted_cmds: list[tuple[str, list[str]]] = []
        for dp in doc_paths:
            raw = dp.read_text(encoding="utf-8")
            # Collect fenced code blocks with bash/sh/no tag + inline `rooflab ...` commands
            in_fence = False
            buf = ""
            for ln in raw.splitlines():
                s = ln.strip()
                if s.startswith("```"):
                    if in_fence and buf:
                        if buf.startswith("rooflab "):
                            extracted_cmds.append((dp.name, shlex.split(buf)))
                        elif buf.startswith("python3 -B -m rooflab "):
                            extracted_cmds.append((dp.name, ["rooflab"] + shlex.split(buf)[4:]))
                        buf = ""
                    in_fence = not in_fence
                    continue
                if in_fence:
                    if not s or s.startswith("#"):
                        continue
                    part = s[:-1].rstrip() if s.endswith("\\") else s
                    buf = (buf + " " + part).strip() if buf else part
                    if not s.endswith("\\"):
                        if buf.startswith("rooflab "):
                            extracted_cmds.append((dp.name, shlex.split(buf)))
                        elif buf.startswith("python3 -B -m rooflab "):
                            extracted_cmds.append((dp.name, ["rooflab"] + shlex.split(buf)[4:]))
                        buf = ""
                else:
                    for m in re.finditer(r"`(rooflab\s+[^`]+)`", ln):
                        toks = shlex.split(m.group(1).strip())
                        # Inline prose mentions like `rooflab autopilot` or `rooflab card` lack positional args
                        if len(toks) > 2:
                            extracted_cmds.append((dp.name, toks))

        self.assertGreater(len(extracted_cmds), 12)
        for src_name, toks in extracted_cmds:
            argv = toks[1:]
            if not argv:
                continue
            try:
                ns = parser.parse_args(argv)
            except SystemExit as exc:
                self.fail(f"Documented command in {src_name} failed to parse: {toks!r} (exit={exc})")
            self.assertTrue(hasattr(ns, "func"), msg=f"Missing handler for {toks!r}")

    def test_v04_cli_live_explain_xray_and_bench_api_cache_mode_without_numpy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = pathlib.Path(tmp)
            html_out = tmp_dir / "xray.html"
            script = (
                "import io, json, sys\n"
                "from contextlib import redirect_stdout\n"
                "from unittest import mock\n"
                "sys.modules['numpy'] = None\n"
                "sys.modules['scipy'] = None\n"
                "sys.modules['resource'] = None\n"
                "from rooflab.cli import main\n"
                "buf_live = io.StringIO()\n"
                "with redirect_stdout(buf_live):\n"
                "    rc_live = main(['live', '--demo', '--once', '--no-color'])\n"
                "assert rc_live == 0, rc_live\n"
                "assert 'DEMO' in buf_live.getvalue() or 'Gemma' in buf_live.getvalue(), buf_live.getvalue()\n"
                "buf_exp = io.StringIO()\n"
                "with redirect_stdout(buf_exp):\n"
                "    rc_exp = main(['explain', '--demo'])\n"
                "assert rc_exp == 0, rc_exp\n"
                "assert 'L1' in buf_exp.getvalue() or 'Gemma' in buf_exp.getvalue(), buf_exp.getvalue()\n"
                "buf_xr = io.StringIO()\n"
                "with redirect_stdout(buf_xr):\n"
                f"    rc_xr = main(['xray', '--demo', '--measured-tps', '28.8', '--html', {str(html_out)!r}, '--json'])\n"
                "assert rc_xr == 0, rc_xr\n"
                "xr_doc = json.loads(buf_xr.getvalue())\n"
                "assert xr_doc['residual']['measured_tok_s'] == 28.8\n"
                "captured = {}\n"
                "def _fake_api_bench(**kwargs):\n"
                "    captured.update(kwargs)\n"
                "    return {'schema_version': '1.0.0', 'url': kwargs['url'], 'cache_mode': kwargs['cache_mode'], 'levels': [], 'roofline_verdict': {'verdict': 'MEMORY_BW_BOUND'}}\n"
                "with mock.patch('orion_opt_lab.api_bench.run_api_bench', side_effect=_fake_api_bench):\n"
                "    buf_ba = io.StringIO()\n"
                "    with redirect_stdout(buf_ba):\n"
                "        rc_ba = main(['bench-api', '--url', 'http://127.0.0.1:8081/v1', '--cache-mode', 'warm', '--json'])\n"
                "    assert rc_ba == 0, rc_ba\n"
                "assert captured.get('cache_mode') == 'warm', captured\n"
                "print('V04_CLI_SMOKE_OK')\n"
            )
            env = dict(os.environ)
            env["PYTHONPATH"] = str(REPO_ROOT)
            proc = subprocess.run(
                [sys.executable, "-B", "-c", script],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            self.assertIn("V04_CLI_SMOKE_OK", proc.stdout)
            self.assertTrue(html_out.is_file())
            self.assertIn("<svg", html_out.read_text(encoding="utf-8").lower())

            # --html rejects symlinks cleanly
            sym_html = tmp_dir / "link.html"
            victim = tmp_dir / "victim.html"
            victim.write_text("keep", encoding="utf-8")
            try:
                sym_html.symlink_to(victim)
            except (OSError, NotImplementedError):
                pass
            else:
                import io
                from rooflab.cli import main as cli_main

                with mock.patch("sys.stderr", new=io.StringIO()):
                    rc_sym = cli_main(["xray", "--demo", "--html", str(sym_html)])
                self.assertEqual(rc_sym, 2)
                self.assertEqual(victim.read_text(encoding="utf-8"), "keep")

    def test_ocr_bench_cli_demo_text_and_json_without_numpy(self) -> None:
        script = (
            "import io, json, sys\n"
            "from contextlib import redirect_stdout\n"
            "sys.modules['numpy'] = None\n"
            "sys.modules['PIL'] = None\n"
            "sys.modules['pypdfium2'] = None\n"
            "import orion_opt_lab\n"
            "assert callable(orion_opt_lab.run_ocr_bench)\n"
            "assert callable(orion_opt_lab.run_ocr_bench_demo)\n"
            "assert callable(orion_opt_lab.compute_ocr_parity)\n"
            "assert callable(orion_opt_lab.render_ocr_bench_table)\n"
            "from rooflab.cli import main\n"
            "buf_txt = io.StringIO()\n"
            "with redirect_stdout(buf_txt):\n"
            "    rc_txt = main(['ocr-bench', '--demo'])\n"
            "assert rc_txt == 0, rc_txt\n"
            "tbl = buf_txt.getvalue()\n"
            "assert 'chandra-ocr-2' in tbl and 'CER=0.00%' in tbl, tbl\n"
            "assert all(len(line) <= 76 for line in tbl.splitlines()), tbl\n"
            "buf_json = io.StringIO()\n"
            "with redirect_stdout(buf_json):\n"
            "    rc_json = main(['ocr-bench', '--demo', '--json'])\n"
            "assert rc_json == 0, rc_json\n"
            "doc = json.loads(buf_json.getvalue())\n"
            "assert doc['schema_version'] == '1.0.0'\n"
            "assert doc['parity']['cer_pct'] == 0.0\n"
            "assert doc['void'] is False\n"
            "print('OCR_BENCH_CLI_OK')\n"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)
        proc = subprocess.run(
            [sys.executable, "-B", "-c", script],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        self.assertIn("OCR_BENCH_CLI_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
