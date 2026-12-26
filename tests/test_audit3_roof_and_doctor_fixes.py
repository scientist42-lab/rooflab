"""Regression unit tests for Audit-3 measurement, doctor, discover, and xray roofline fixes.

Pure Python >= 3.10 standard library (zero numpy, zero GPU execution, zero network).
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import pathlib
import struct
import tempfile
import unittest
from unittest import mock

from rooflab.cli import main as cli_main
from rooflab.discover import DEFAULT_ATLAS_PATH, run_discover
from rooflab.doctor import run_doctor
from rooflab.layer_model import (
    SiliconRoofs,
    compute_memory_map,
    compute_token_latency,
    load_silicon_roofs,
)
from rooflab.optimize import read_gguf_model_geometry

KvItem = tuple[str, int, bytes]


def _pack_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _str(key: str, value: str) -> KvItem:
    return (key, 8, _pack_str(value))


def _u32(key: str, value: int) -> KvItem:
    return (key, 4, struct.pack("<I", value))


def _u32_arr(key: str, values: list[int]) -> KvItem:
    return (key, 9, struct.pack("<IQ", 4, len(values)) + b"".join(struct.pack("<I", v) for v in values))


def _write_synthetic_gguf(
    path: pathlib.Path,
    *,
    arch: str,
    name: str,
    kvs: list[KvItem],
    tensors: list[tuple[str, tuple[int, ...], int]],
) -> pathlib.Path:
    all_kvs = [_str("general.architecture", arch), _str("general.name", name)] + list(kvs)
    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, len(tensors), len(all_kvs))
    for key, vtype, raw in all_kvs:
        buf += _pack_str(key) + struct.pack("<I", vtype) + raw
    offset = 0
    for tname, dims, tid in tensors:
        buf += _pack_str(tname) + struct.pack("<I", len(dims))
        for dim in dims:
            buf += struct.pack("<Q", dim)
        buf += struct.pack("<IQ", tid, offset)
        offset += 64
    path.write_bytes(bytes(buf))
    return path


def _check_map(report: dict) -> dict[str, dict]:
    return {c["id"]: c for c in report["checks"]}


class TestDoctorAudit3Fixes(unittest.TestCase):
    def test_idle_p8_gpu_returns_unknown_not_pass(self) -> None:
        base_host = {
            "system": "linux",
            "cpu_model": "Intel Xeon E-2176M",
            "physical_cores": 6,
            "ram_total_mib": 32768,
            "ram_available_mib": 24000,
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
                    "vram_total_mib": 24576,
                    "vram_used_mib": 120,
                    "pcie_gen": 4,
                    "pcie_gen_max": 4,
                    "pcie_width": 16,
                    "pcie_width_max": 16,
                    "bar1_total_mib": 24576.0,
                    "rebar_enabled": True,
                }
            ],
        }
        # Idle P8 at 405/9751 MHz must NEVER emit a vacuous PASS
        idle_nvml = {
            "available": True,
            "device_index": 0,
            "pstate": 8,
            "pstate_label": "P8",
            "mem_clock_mhz": 405.0,
            "max_mem_clock_mhz": 9751.0,
            "memory_temp_c": 46.0,
        }
        rep_idle = run_doctor(host_info=base_host, nvml_info=idle_nvml)
        chk_idle = _check_map(rep_idle)["nvidia_gpu0_p2_clamp"]
        self.assertEqual(chk_idle["status"], "UNKNOWN")
        self.assertIn("idle", chk_idle["measured"].lower())
        self.assertIn("unverified", chk_idle["measured"].lower())
        self.assertTrue(chk_idle["fix_cmd"])

        # Active P2 clamp (9501/9751 MHz) emits WARN
        p2_nvml = dict(idle_nvml, pstate=2, pstate_label="P2", mem_clock_mhz=9501.0)
        rep_p2 = run_doctor(host_info=base_host, nvml_info=p2_nvml)
        self.assertEqual(_check_map(rep_p2)["nvidia_gpu0_p2_clamp"]["status"], "WARN")

        # Active P0 at full clock (9751/9751 MHz) emits PASS
        p0_nvml = dict(idle_nvml, pstate=0, pstate_label="P0", mem_clock_mhz=9751.0)
        rep_p0 = run_doctor(host_info=base_host, nvml_info=p0_nvml)
        self.assertEqual(_check_map(rep_p0)["nvidia_gpu0_p2_clamp"]["status"], "PASS")

    def test_field82_unavailable_reason_distinguishes_ampere_gddr6x_vs_pascal(self) -> None:
        rtx_host = {
            "system": "linux",
            "cpu_model": "Mock CPU",
            "physical_cores": 6,
            "ram_total_mib": 32768,
            "ram_available_mib": 24000,
            "swap_used_mib": 0,
            "gpus": [
                {
                    "vendor": "NVIDIA",
                    "name": "NVIDIA GeForce RTX 3090",
                    "arch": "sm_86",
                    "cc_major": 8,
                    "cc_minor": 6,
                    "vram_total_mib": 24576,
                    "vram_used_mib": 100,
                    "pstate": 0,
                    "mem_clock_mhz": 9751.0,
                    "max_mem_clock_mhz": 9751.0,
                    "memory_temp_c": None,
                }
            ],
        }
        rep_rtx = run_doctor(host_info=rtx_host)
        rtx_temp = _check_map(rep_rtx)["nvidia_gpu0_memory_temp"]
        self.assertEqual(rtx_temp["status"], "UNKNOWN")
        self.assertNotIn("pre-Ampere", rtx_temp["measured"])
        self.assertIn("probe failed", rtx_temp["measured"])

        p1000_host = {
            "system": "linux",
            "cpu_model": "Mock CPU",
            "physical_cores": 6,
            "ram_total_mib": 32768,
            "ram_available_mib": 24000,
            "swap_used_mib": 0,
            "gpus": [
                {
                    "vendor": "NVIDIA",
                    "name": "Quadro P1000",
                    "arch": "sm_61",
                    "cc_major": 6,
                    "cc_minor": 1,
                    "vram_total_mib": 4096,
                    "vram_used_mib": 100,
                    "pstate": 0,
                    "mem_clock_mhz": 3004.0,
                    "max_mem_clock_mhz": 3004.0,
                    "memory_temp_c": None,
                }
            ],
        }
        rep_p1000 = run_doctor(host_info=p1000_host)
        p1000_temp = _check_map(rep_p1000)["nvidia_gpu0_memory_temp"]
        self.assertEqual(p1000_temp["status"], "UNKNOWN")
        self.assertIn("pre-Ampere", p1000_temp["measured"])


class TestDiscoverAudit3Fixes(unittest.TestCase):
    def test_multi_gpu_selects_target_arch_and_marks_idle_p8_probe_required(self) -> None:
        dual_gpu_doctor_idle = {
            "overall_status": "PASS",
            "devices": {
                "nvidia_gpus": [
                    {
                        "index": 0,
                        "name": "Quadro P1000",
                        "arch": "sm_61",
                        "cc_major": 6,
                        "cc_minor": 1,
                        "vram_total_mib": 4096,
                        "pstate": 8,
                        "mem_clock_mhz": 405.0,
                        "max_mem_clock_mhz": 3004.0,
                    },
                    {
                        "index": 1,
                        "name": "NVIDIA GeForce RTX 3090",
                        "arch": "sm_86",
                        "cc_major": 8,
                        "cc_minor": 6,
                        "vram_total_mib": 24576,
                        "pstate": 8,
                        "mem_clock_mhz": 405.0,
                        "max_mem_clock_mhz": 9751.0,
                        "power_limit_w": 350.0,
                        "default_power_limit_w": 350.0,
                    },
                ]
            },
            "checks": [
                {
                    "id": "nvidia_gpu0_p2_clamp",
                    "status": "UNKNOWN",
                    "measured": "P8 (idle/low-power, unverified), mem_clk=405/3004 MHz",
                },
                {
                    "id": "nvidia_gpu1_p2_clamp",
                    "status": "UNKNOWN",
                    "measured": "P8 (idle/low-power, unverified), mem_clk=405/9751 MHz",
                },
            ],
        }
        # Single-probe atlas without active mem clock telemetry so doctor idle state governs
        atlas_no_clk = {
            "schema_version": "1.0.0",
            "gpu": {"name": "NVIDIA GeForce RTX 3090", "arch": "sm_86", "cc_major": 8, "cc_minor": 6, "sm_count": 82},
            "probe_vector": {
                "vram_stream_gbps": 878.2,
                "l2_bw_gbps": 2232.0,
                "l2_hw_mb": 6.0,
                "l2_cliff_mb": 6.0,
                "cuda_graph_us_per_node": 1.02,
                "pcie_d2h_gbps": 2.88,
                "pcie_h2d_gbps": 2.38,
            },
        }
        rep_idle = run_discover(
            atlas_data=atlas_no_clk,
            doctor_data=dual_gpu_doctor_idle,
            arch="sm_86",
            measured_tps=285.0,
        )
        opp_idle = {o["id"]: o for o in rep_idle["opportunities"]}["L3_p2_clock_and_power"]
        self.assertEqual(opp_idle["status"], "PROBE_REQUIRED")
        self.assertEqual(opp_idle["evidence"]["selected_gpu_name"], "NVIDIA GeForce RTX 3090")
        self.assertTrue(opp_idle["evidence"]["p2_idle_unverified"])
        self.assertAlmostEqual(opp_idle["evidence"]["max_mem_clock_mhz"], 9751.0, places=1)

        # When GPU1 (RTX 3090) is active P2 clamped while GPU0 (Quadro P1000) is idle P8 -> GO
        dual_gpu_doctor_p2 = json.loads(json.dumps(dual_gpu_doctor_idle))
        dual_gpu_doctor_p2["devices"]["nvidia_gpus"][1]["pstate"] = 2
        dual_gpu_doctor_p2["devices"]["nvidia_gpus"][1]["mem_clock_mhz"] = 9501.0
        dual_gpu_doctor_p2["checks"][1] = {
            "id": "nvidia_gpu1_p2_clamp",
            "status": "WARN",
            "measured": "P2, mem_clk=9501/9751 MHz",
        }
        rep_p2 = run_discover(
            atlas_data=atlas_no_clk,
            doctor_data=dual_gpu_doctor_p2,
            arch="sm_86",
            measured_tps=285.0,
        )
        opp_p2 = {o["id"]: o for o in rep_p2["opportunities"]}["L3_p2_clock_and_power"]
        self.assertEqual(opp_p2["status"], "GO")
        self.assertEqual(opp_p2["evidence"]["selected_gpu_name"], "NVIDIA GeForce RTX 3090")
        self.assertTrue(opp_p2["evidence"]["p2_clamped"])


class TestXrayGgufAndLayerModelAudit3Fixes(unittest.TestCase):
    def test_layer_probe_and_atlas_json_load_as_measured_roofs(self) -> None:
        probe_json = {
            "schema_version": "1.0.0",
            "gpu": {
                "name": "NVIDIA GeForce RTX 3090",
                "arch": "sm_86",
                "vram_total_mib": 24576,
                "l2_hw_mb": 6.0,
            },
            "probe_vector": {
                "vram_stream_gbps": 878.2,
                "vram_rw_gbps": 819.8,
                "pcie_d2h_gbps": 2.88,
                "pcie_h2d_gbps": 2.38,
                "cuda_graph_us_per_node": 1.02,
            },
        }
        roofs = load_silicon_roofs(probe_json)
        self.assertTrue(roofs.measured)
        self.assertEqual(roofs.provenance, "MEASURED")
        self.assertEqual(roofs.arch, "sm_86")
        self.assertAlmostEqual(roofs.vram_gbps, 878.2, places=1)
        self.assertAlmostEqual(roofs.vram_rw_gbps or 0.0, 819.8, places=1)
        self.assertAlmostEqual(roofs.pcie_d2h_gbps, 2.88, places=2)
        self.assertAlmostEqual(roofs.pcie_h2d_gbps, 2.38, places=2)
        self.assertAlmostEqual(roofs.launch_floor_us, 1.02, places=2)
        self.assertAlmostEqual(roofs.gpu_l2_mib, 6.0, places=1)

        if DEFAULT_ATLAS_PATH.is_file():
            atlas_roofs = load_silicon_roofs(DEFAULT_ATLAS_PATH)
            self.assertTrue(atlas_roofs.measured)
            self.assertEqual(atlas_roofs.provenance, "MEASURED")
            self.assertGreater(atlas_roofs.vram_gbps, 50.0)

    def test_ssm_state_uses_rw_bandwidth_ceiling(self) -> None:
        spec = {
            "name": "Hybrid-GDN-Test",
            "n_layers": 40,
            "n_ssm_layers": 30,
            "n_embd": 4096,
            "n_head": 32,
            "n_head_kv": 8,
            "context_len": 4096,
            "total_weight_mib": 8000.0,
            "shared_weight_mib": 7500.0,
            "embed_lm_head_mib": 500.0,
        }
        roof_fast_rw = SiliconRoofs(
            vram_gbps=900.0,
            ram_gbps=40.0,
            pcie_h2d_gbps=16.0,
            pcie_d2h_gbps=16.0,
            launch_floor_us=1.0,
            vram_gib=24.0,
            ram_gib=64.0,
            is_unified_memory=False,
            gpu_name="Test GPU",
            measured=True,
            provenance="MEASURED",
            arch="sm_86",
            vram_rw_gbps=900.0,
        )
        roof_slow_rw = SiliconRoofs(
            vram_gbps=900.0,
            ram_gbps=40.0,
            pcie_h2d_gbps=16.0,
            pcie_d2h_gbps=16.0,
            launch_floor_us=1.0,
            vram_gib=24.0,
            ram_gib=64.0,
            is_unified_memory=False,
            gpu_name="Test GPU",
            measured=True,
            provenance="MEASURED",
            arch="sm_86",
            vram_rw_gbps=450.0,
        )
        bd_fast = compute_token_latency(spec, roof_fast_rw)
        bd_slow = compute_token_latency(spec, roof_slow_rw)
        self.assertGreater(bd_slow.ssm_state_ms, bd_fast.ssm_state_ms)
        self.assertGreater(bd_slow.ssm_ideal_ms, bd_fast.ssm_ideal_ms)
        self.assertEqual(bd_slow.attn_kv_gpu_ms, bd_fast.attn_kv_gpu_ms)
        self.assertEqual(bd_slow.dense_ffn_gpu_ms, bd_fast.dense_ffn_gpu_ms)

    def test_cli_xray_gguf_preserves_vocab_tied_lfm_ssm_and_looplm_passes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rooflab_audit3_gguf_") as td:
            root = pathlib.Path(td)

            # 1. Gemma-style tied MoE with vocab_size=262144 and no output.weight
            gemma_gguf = _write_synthetic_gguf(
                root / "gemma4_tied.gguf",
                arch="gemma4",
                name="Gemma-4-26B-Tied-Test",
                kvs=[
                    _u32("gemma4.block_count", 30),
                    _u32("gemma4.embedding_length", 2816),
                    _u32("gemma4.context_length", 131072),
                    _u32("gemma4.vocab_size", 262144),
                    _u32("gemma4.attention.head_count", 16),
                    _u32("gemma4.attention.head_count_kv", 8),
                    _u32("gemma4.expert_count", 128),
                    _u32("gemma4.expert_used_count", 8),
                ],
                tensors=[
                    ("token_embd.weight", (2816, 262144), 2),  # Q4_0 tied embedding
                    ("blk.0.attn_q.weight", (2816, 2048), 2),
                    ("blk.0.ffn_gate_exps.weight", (2816, 704, 128), 2),
                ],
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["xray", "--model", str(gemma_gguf), "--profile", "rtx3090", "--context-len", "4096", "--json"])
            self.assertEqual(rc, 0)
            rep_gemma = json.loads(buf.getvalue())
            self.assertEqual(rep_gemma["model_spec"]["vocab_size"], 262144)
            self.assertTrue(rep_gemma["model_spec"]["tied_embeddings"])

            # 2. LFM2.5 hybrid shortconv (40 layers: 10 attention + 30 shortconv where head_count_kv == 0)
            lfm_hkv = [8 if i in {2, 6, 10, 14, 18, 22, 26, 30, 34, 38} else 0 for i in range(40)]
            lfm_gguf = _write_synthetic_gguf(
                root / "lfm25_hybrid.gguf",
                arch="lfm2moe",
                name="LFM2.5-24B-A2B-Test",
                kvs=[
                    _u32("lfm2moe.block_count", 40),
                    _u32("lfm2moe.embedding_length", 2048),
                    _u32("lfm2moe.context_length", 32768),
                    _u32("lfm2moe.vocab_size", 65536),
                    _u32("lfm2moe.attention.head_count", 32),
                    _u32_arr("lfm2moe.attention.head_count_kv", lfm_hkv),
                    _u32("lfm2moe.expert_count", 32),
                    _u32("lfm2moe.expert_used_count", 4),
                ],
                tensors=[
                    ("token_embd.weight", (2048, 65536), 2),
                    ("blk.2.attn_q.weight", (2048, 2048), 2),
                    ("blk.2.ffn_gate_exps.weight", (2048, 1536, 32), 2),
                ],
            )
            geom_lfm = read_gguf_model_geometry(lfm_gguf)
            self.assertEqual(geom_lfm.workload.n_recurrent_layers, 30)
            self.assertEqual(geom_lfm.workload.n_kv_layers, 10)

            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = cli_main(["xray", "--model", str(lfm_gguf), "--profile", "rtx3090", "--context-len", "8192", "--json"])
            self.assertEqual(rc2, 0)
            rep_lfm = json.loads(buf2.getvalue())
            self.assertEqual(rep_lfm["model_spec"]["n_ssm_layers"], 30)
            self.assertTrue(rep_lfm["model_spec"]["tied_embeddings"])
            ssm_cnt = sum(1 for lp in rep_lfm["memory_map"]["layers"] if lp["layer_kind"] == "ssm")
            attn_cnt = sum(1 for lp in rep_lfm["memory_map"]["layers"] if lp["layer_kind"] != "ssm")
            self.assertEqual(ssm_cnt, 30)
            self.assertEqual(attn_cnt, 10)

            # 3. Looped Transformer (24 blocks, loop.count=2) vs 1-pass baseline
            common_tensors = [
                ("token_embd.weight", (2048, 128000), 8),  # Q8_0
                ("output.weight", (2048, 128000), 8),
            ] + [(f"blk.{i}.ffn_gate.weight", (2048, 4096), 2) for i in range(24)]
            loop1_gguf = _write_synthetic_gguf(
                root / "inkling_1pass.gguf",
                arch="inkling2",
                name="Inkling-1Pass",
                kvs=[
                    _u32("inkling2.block_count", 24),
                    _u32("inkling2.embedding_length", 2048),
                    _u32("inkling2.context_length", 32768),
                    _u32("inkling2.attention.head_count", 16),
                    _u32("inkling2.attention.head_count_kv", 4),
                    _u32("inkling2.loop.count", 1),
                ],
                tensors=common_tensors,
            )
            loop2_gguf = _write_synthetic_gguf(
                root / "inkling_2pass.gguf",
                arch="inkling2",
                name="Inkling-2Pass",
                kvs=[
                    _u32("inkling2.block_count", 24),
                    _u32("inkling2.embedding_length", 2048),
                    _u32("inkling2.context_length", 32768),
                    _u32("inkling2.attention.head_count", 16),
                    _u32("inkling2.attention.head_count_kv", 4),
                    _u32("inkling2.loop.count", 2),
                    _u32("inkling2.loop.start", 0),
                    _u32("inkling2.loop.end", 24),
                ],
                tensors=common_tensors,
            )
            buf_l1 = io.StringIO()
            with contextlib.redirect_stdout(buf_l1):
                rc_l1 = cli_main(["xray", "--model", str(loop1_gguf), "--profile", "rtx3090", "--context-len", "4096", "--json"])
            self.assertEqual(rc_l1, 0)
            rep_l1 = json.loads(buf_l1.getvalue())

            buf_l2 = io.StringIO()
            with contextlib.redirect_stdout(buf_l2):
                rc_l2 = cli_main(["xray", "--model", str(loop2_gguf), "--profile", "rtx3090", "--context-len", "4096", "--json"])
            self.assertEqual(rc_l2, 0)
            rep_l2 = json.loads(buf_l2.getvalue())

            # Physical weights stored 1x, KV cache and per-token block reads scale 2x, lm_head stays 1x
            self.assertEqual(rep_l2["model_spec"]["loop_count"], 2)
            self.assertAlmostEqual(
                rep_l2["memory_map"]["total_weights_mib"],
                rep_l1["memory_map"]["total_weights_mib"],
                places=1,
            )
            self.assertAlmostEqual(
                rep_l2["memory_map"]["kv_cache_total_mib"],
                rep_l1["memory_map"]["kv_cache_total_mib"] * 2.0,
                places=1,
            )
            self.assertAlmostEqual(
                rep_l2["breakdown"]["embed_lm_head_mb_per_tok"],
                rep_l1["breakdown"]["embed_lm_head_mb_per_tok"],
                places=1,
            )
            b1_blocks = rep_l1["breakdown"]["total_mb_per_tok"] - rep_l1["breakdown"]["embed_lm_head_mb_per_tok"]
            b2_blocks = rep_l2["breakdown"]["total_mb_per_tok"] - rep_l2["breakdown"]["embed_lm_head_mb_per_tok"]
            self.assertAlmostEqual(b2_blocks, b1_blocks * 2.0, places=1)


class TestPrimaryGpuSelection(unittest.TestCase):
    def test_select_primary_gpu_prefers_largest_discrete_unless_pinned(self) -> None:
        from rooflab.roofline_probe import _select_primary_gpu

        gpus = [
            {"index": 0, "vendor": "NVIDIA", "name": "Quadro P1000", "is_uma": False, "vram_total_mib": 4096},
            {"index": 1, "vendor": "NVIDIA", "name": "NVIDIA GeForce RTX 3090", "is_uma": False, "vram_total_mib": 24576},
        ]
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}, clear=False):
            picked = _select_primary_gpu(gpus)
            self.assertEqual(picked["name"], "NVIDIA GeForce RTX 3090")

        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}, clear=False):
            pinned = _select_primary_gpu(gpus)
            self.assertEqual(pinned["name"], "Quadro P1000")

        mixed = [
            {"index": 0, "vendor": "AMD", "name": "Radeon iGPU", "is_uma": True, "vram_total_mib": 32768},
            {"index": 1, "vendor": "NVIDIA", "name": "RTX 4090", "is_uma": False, "vram_total_mib": 24576},
        ]
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}, clear=False):
            picked_dgpu = _select_primary_gpu(mixed)
            self.assertEqual(picked_dgpu["name"], "RTX 4090")


if __name__ == "__main__":
    unittest.main()
