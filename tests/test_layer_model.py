"""Pure-CPU, zero-numpy unit tests for rooflab.layer_model (5-Layer X-Ray)."""

from __future__ import annotations

import importlib
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from rooflab.layer_model import (
    BOTTLENECK_CLASSES,
    BUILTIN_PRESETS,
    DEFAULT_SWEEP_CONTEXTS,
    KernelEfficiency,
    LayerXRayReport,
    SiliconRoofs,
    analyze_layer_xray,
    compute_context_sweep,
    compute_expected_unique_experts,
    compute_memory_map,
    compute_prefill_breakdown,
    compute_token_latency,
    default_kernel_efficiency,
    diagnose_residual,
    explain_preset,
    load_silicon_roofs,
    normalize_model_spec,
    render_xray_html,
    render_xray_terminal,
    xray_to_json,
)
from rooflab.model_fit import REFERENCE_FIT_CATALOG

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _dense_llama_dict(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "name": "Test-Llama-8B",
        "quant": "Q4_K_M",
        "quant_bpw": 0.5625,
        "n_layers": 32,
        "n_embd": 4096,
        "n_head": 32,
        "n_head_kv": 8,
        "n_ff": 14336,
        "n_expert": 0,
        "n_expert_used": 0,
        "is_moe": False,
        "is_mla": False,
        "kv_lora_rank": 0,
        "n_ssm_layers": 0,
        "vocab_size": 128256,
        "ngl": 32,
        "moe_cache_mib": 0.0,
        "kv_quant_bytes": 2.0,
        "context_len": 8192,
    }
    base.update(overrides)
    return base


def _hybrid_moe_dict(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "name": "Test-MoE-26B",
        "quant": "Q4_K_M",
        "quant_bpw": 0.5625,
        "n_layers": 30,
        "n_embd": 2816,
        "n_head": 16,
        "n_head_kv": 8,
        "n_ff": 704,
        "n_expert": 128,
        "n_expert_used": 8,
        "is_moe": True,
        "is_mla": False,
        "kv_lora_rank": 0,
        "n_ssm_layers": 0,
        "vocab_size": 262144,
        "ngl": 30,
        "moe_cache_mib": 768.0,
        "kv_quant_bytes": 1.0625,
        "context_len": 8192,
        "total_weight_mib": 13588.5,
        "shared_weight_mib": 1350.0,
        "expert_weight_mib": 11878.5,
        "embed_lm_head_mib": 360.0,
    }
    base.update(overrides)
    return base


class TestZeroNumpyAndIntegrity(unittest.TestCase):
    def test_zero_numpy_in_process_and_subprocess(self) -> None:
        with mock.patch.dict(sys.modules, {"numpy": None}):
            import rooflab.layer_model as lm

            # Reloading rebinds every class object; restore the original module namespace
            # afterwards so isinstance checks in later tests still see the imported classes.
            self.addCleanup(vars(lm).update, dict(vars(lm)))

            importlib.reload(lm)
            rep = lm.explain_preset("gemma4-e2b-mtp")
            self.assertGreater(rep.breakdown.predicted_tok_s, 0.0)
            txt = lm.render_xray_terminal(rep)
            self.assertIn("ROOFLAB 6-STAGE PHYSICAL X-RAY", txt)

        code = (
            "import sys; sys.modules['numpy'] = None; "
            "from rooflab.layer_model import explain_preset, render_xray_html; "
            "r = explain_preset('rtx3090-llama3-8b'); "
            "h = render_xray_html(r); "
            "assert r.breakdown.predicted_tok_s > 50 and '<svg' in h and 'Stage 6/6' in h"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_zero_em_or_en_dashes_in_sources_and_docs(self) -> None:
        targets = [
            REPO_ROOT / "rooflab" / "layer_model.py",
            REPO_ROOT / "docs" / "LAYER_MODEL.md",
            REPO_ROOT / "tests" / "test_layer_model.py",
        ]
        for p in targets:
            content = p.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", content, f"em-dash found in {p}")
            self.assertNotIn("\u2013", content, f"en-dash found in {p}")


class TestL1SiliconRoofs(unittest.TestCase):
    def test_load_fallback_when_none_or_missing(self) -> None:
        r_none = load_silicon_roofs(None)
        self.assertFalse(r_none.measured)
        self.assertGreater(r_none.vram_gbps, 0.0)

        r_miss = load_silicon_roofs(REPO_ROOT / "does_not_exist_12345.json")
        self.assertFalse(r_miss.measured)

    def test_load_silicon_profile_v4_nested_and_flat(self) -> None:
        v4_payload = {
            "schema_version": "4.0.0",
            "provenance": "MEASURED",
            "synthetic": False,
            "gpu_available": True,
            "gpu_device": {
                "name": "NVIDIA GeForce RTX 3090",
                "arch": "sm_86",
                "integrated": False,
                "total_vram_mib": 24576,
                "l2_cache_bytes": 6291456,
                "quant_tops": 142.0,
            },
            "host_meta": {
                "total_ram_mib": 65536,
                "physical_cores": 8,
            },
            "facts": {
                "gpu_mem_bw_gbps": {"value": 872.5, "prov": "MEAS", "tier": "B"},
                "cpu_mem_bw_gbps": {"value": 54.2, "prov": "MEAS", "tier": "B"},
                "gpu_vram_total_mib": {"value": 24576, "prov": "MEAS", "tier": "A"},
                "cpu_ram_total_mib": {"value": 65536, "prov": "MEAS", "tier": "A"},
                "flash_attn_long_ctx_floor_us": {"value": 98.0, "prov": "MEAS", "tier": "B"},
                "eta_q": {
                    "Q4_K": {"1": {"value": 0.85, "prov": "MEAS", "tier": "B"}},
                },
            },
            "tier_b": {"status": "MEASURED"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "silicon_profile_v4.json"
            p.write_text(json.dumps(v4_payload), encoding="utf-8")
            roofs = load_silicon_roofs(p)
        self.assertTrue(roofs.measured)
        self.assertAlmostEqual(roofs.vram_gbps, 872.5, places=1)
        self.assertAlmostEqual(roofs.ram_gbps, 54.2, places=1)
        self.assertAlmostEqual(roofs.vram_gib, 24.0, places=1)
        self.assertAlmostEqual(roofs.ram_gib, 64.0, places=1)
        self.assertAlmostEqual(roofs.gpu_l2_mib, 6.0, places=2)
        self.assertEqual(roofs.eta_anchors["Q4_K"]["1"], 0.85)

        flat_roofs = load_silicon_roofs(
            {
                "vram_gbps": 400.0,
                "ram_gbps": 400.0,
                "pcie_h2d_gbps": 0.0,
                "pcie_d2h_gbps": 0.0,
                "launch_floor_us": 3.0,
                "vram_gib": 48.0,
                "ram_gib": 64.0,
                "is_unified_memory": True,
                "gpu_name": "Apple M3 Max",
                "cpu_l3_mib": 32.0,
                "gpu_l2_mib": 24.0,
                "measured": True,
            }
        )
        self.assertTrue(flat_roofs.measured)
        self.assertTrue(flat_roofs.is_unified_memory)
        self.assertEqual(flat_roofs.pcie_h2d_gbps, 0.0)
        self.assertEqual(flat_roofs.gpu_l2_mib, 24.0)

    def test_load_existing_repo_profiles(self) -> None:
        p52 = load_silicon_roofs(REPO_ROOT / "profiles" / "orion_p52_v2.json")
        self.assertTrue(p52.measured)
        self.assertGreater(p52.vram_gbps, 70.0)
        self.assertFalse(p52.is_unified_memory)

        a100 = load_silicon_roofs(REPO_ROOT / "profiles" / "colab_a100_sm80.json")
        self.assertTrue(a100.measured)
        self.assertGreater(a100.vram_gbps, 1500.0)
        self.assertGreater(a100.vram_gib, 75.0)


class TestL2PlacementAndArchitectures(unittest.TestCase):
    def test_dense_gpu_and_quant_bpw_unit_normalization(self) -> None:
        s_bytes = normalize_model_spec(_dense_llama_dict(quant_bpw=0.5625))
        s_bits = normalize_model_spec(_dense_llama_dict(quant_bpw=4.5))
        self.assertAlmostEqual(s_bytes.quant_bpw, s_bits.quant_bpw, places=5)

        rtx = load_silicon_roofs(BUILTIN_PRESETS["rtx3090-llama3-8b"]["silicon"])
        mmap = compute_memory_map(s_bytes, rtx)
        self.assertEqual(mmap.placement_mode, "FULL_GPU")
        self.assertEqual(len(mmap.layers), 32)
        self.assertEqual(mmap.layers[0].layer_name, "Block 0")
        self.assertEqual(mmap.layers[-1].layer_name, "Block 31")
        self.assertTrue(all(lp.placement == "GPU" for lp in mmap.layers))
        self.assertEqual(mmap.swap_risk, "NONE")

    def test_hybrid_moe_mrc_and_fit_model_spec_interop(self) -> None:
        p52 = load_silicon_roofs(BUILTIN_PRESETS["gemma4-26b-mtp"]["silicon"])
        m_small_cache = compute_memory_map(_hybrid_moe_dict(moe_cache_mib=256.0), p52)
        m_large_cache = compute_memory_map(_hybrid_moe_dict(moe_cache_mib=912.0), p52)
        self.assertEqual(m_small_cache.placement_mode, "HYBRID_MOE_CACHE")
        self.assertGreater(m_large_cache.moe_cache_hit_rate, m_small_cache.moe_cache_hit_rate)
        self.assertEqual(m_large_cache.layers[0].placement, "HYBRID_GPU_SHARED_CPU_MOE")

        # Interop directly with FitModelSpec dataclass from model_fit.py
        fit_gemma = next(m for m in REFERENCE_FIT_CATALOG if "Gemma-4-26B" in m.model_name)
        m_from_fit = compute_memory_map(fit_gemma, p52)
        self.assertEqual(m_from_fit.n_layers, 30)
        self.assertEqual(m_from_fit.placement_mode, "HYBRID_MOE_CACHE")

    def test_mla_kv_compression_vs_gqa(self) -> None:
        rtx = load_silicon_roofs(BUILTIN_PRESETS["rtx3090-llama3-8b"]["silicon"])
        gqa = _dense_llama_dict(n_layers=32, n_head=32, n_head_kv=8, head_dim=128, context_len=32768, is_mla=False)
        mla = _dense_llama_dict(
            n_layers=32, n_head=32, n_head_kv=8, head_dim=128, context_len=32768, is_mla=True, kv_lora_rank=512
        )
        m_gqa = compute_memory_map(gqa, rtx)
        m_mla = compute_memory_map(mla, rtx)
        # GQA 2*8*128 = 2048 elems vs MLA 512+64 = 576 elems (~3.55x smaller KV)
        self.assertLess(m_mla.kv_cache_total_mib, m_gqa.kv_cache_total_mib * 0.35)

    def test_hybrid_ssm_attention_zero_kv_on_ssm_layers(self) -> None:
        p52 = load_silicon_roofs(BUILTIN_PRESETS["lfm3-1.7b-dflash"]["silicon"])
        spec = BUILTIN_PRESETS["lfm3-1.7b-dflash"]["model"]
        mmap = compute_memory_map(spec, p52)
        ssm_layers = [lp for lp in mmap.layers if lp.layer_kind == "ssm"]
        attn_layers = [lp for lp in mmap.layers if lp.layer_kind != "ssm"]
        self.assertEqual(len(ssm_layers), 18)
        self.assertEqual(len(attn_layers), 6)
        self.assertTrue(all(lp.kv_cache_mib == 0.0 for lp in ssm_layers))
        self.assertTrue(all(lp.kv_cache_mib > 0.0 for lp in attn_layers))


class TestL3L4L5PhysicsAndAddendum(unittest.TestCase):
    def test_unified_memory_zero_pcie_staging(self) -> None:
        rep = explain_preset("m4max-qwen-32b")
        self.assertTrue(rep.roofs.is_unified_memory)
        self.assertEqual(rep.memory_map.placement_mode, "FULL_UMA")
        self.assertEqual(rep.breakdown.pcie_staging_ms, 0.0)

        # Even hybrid/offloaded UMA must have strictly 0 pcie_staging_ms
        uma_roofs = SiliconRoofs(
            vram_gbps=215.0,
            ram_gbps=215.0,
            pcie_h2d_gbps=0.0,
            pcie_d2h_gbps=0.0,
            launch_floor_us=5.0,
            vram_gib=106.0,
            ram_gib=128.0,
            is_unified_memory=True,
            gpu_name="AMD Strix Halo UMA",
            arch="gfx1151",
        )
        bd = compute_token_latency(_hybrid_moe_dict(ngl=20), uma_roofs)
        self.assertEqual(bd.pcie_staging_ms, 0.0)

    def test_kernel_efficiency_overrides_and_quant_alu_eta(self) -> None:
        rtx = load_silicon_roofs(BUILTIN_PRESETS["rtx3090-llama3-8b"]["silicon"])
        p52 = load_silicon_roofs(BUILTIN_PRESETS["gemma4-e2b-mtp"]["silicon"])

        ke_q40 = default_kernel_efficiency(p52, _dense_llama_dict(quant="Q4_0"))
        ke_iq2 = default_kernel_efficiency(p52, _dense_llama_dict(quant="IQ2_XXS"))
        self.assertGreater(ke_q40.quant_alu_eta, ke_iq2.quant_alu_eta)

        bd_fast = compute_token_latency(_dense_llama_dict(), rtx, kernel_efficiency={"gpu_dense_eta": 0.85})
        bd_slow = compute_token_latency(_dense_llama_dict(), rtx, kernel_efficiency={"gpu_dense_eta": 0.45})
        self.assertGreater(bd_slow.total_ms, bd_fast.total_ms)
        self.assertGreater(bd_slow.bandwidth_lost_ms, bd_fast.bandwidth_lost_ms)

    def test_l2_l3_cache_hierarchy_penalty(self) -> None:
        big_cache = load_silicon_roofs({**BUILTIN_PRESETS["gemma4-26b-mtp"]["silicon"], "cpu_l3_mib": 128.0, "gpu_l2_mib": 64.0})
        tiny_cache = load_silicon_roofs({**BUILTIN_PRESETS["gemma4-26b-mtp"]["silicon"], "cpu_l3_mib": 1.0, "gpu_l2_mib": 0.25})
        bd_big = compute_token_latency(_hybrid_moe_dict(draft_k=4), big_cache)
        bd_tiny = compute_token_latency(_hybrid_moe_dict(draft_k=4), tiny_cache)
        self.assertGreater(bd_tiny.cache_thrash_penalty_ms, bd_big.cache_thrash_penalty_ms)
        self.assertGreater(bd_tiny.total_ms, bd_big.total_ms)

    def test_critical_path_dag_overlap(self) -> None:
        p52 = load_silicon_roofs(BUILTIN_PRESETS["gemma4-26b-mtp"]["silicon"])
        spec = BUILTIN_PRESETS["gemma4-26b-mtp"]["model"]
        bd_serial = compute_token_latency(spec, p52, overlap_efficiency=0.0)
        bd_ovl = compute_token_latency(spec, p52, overlap_efficiency=0.6)
        self.assertEqual(bd_serial.overlap_saved_ms, 0.0)
        self.assertAlmostEqual(bd_serial.critical_path_ms, bd_serial.serial_sum_ms, places=3)
        self.assertGreater(bd_ovl.overlap_saved_ms, 0.0)
        self.assertAlmostEqual(bd_ovl.critical_path_ms, bd_ovl.serial_sum_ms - bd_ovl.overlap_saved_ms, places=3)
        self.assertLess(bd_ovl.critical_path_ms, bd_serial.critical_path_ms)

    def test_multi_slot_concurrent_batching(self) -> None:
        rtx = load_silicon_roofs(BUILTIN_PRESETS["rtx3090-llama3-8b"]["silicon"])
        spec = _dense_llama_dict(context_len=4096)
        m1 = compute_memory_map(spec, rtx, n_slots=1)
        m4 = compute_memory_map(spec, rtx, n_slots=4)
        self.assertAlmostEqual(m4.kv_cache_total_mib, m1.kv_cache_total_mib * 4.0, places=1)

        bd1 = compute_token_latency(spec, rtx, n_slots=1)
        bd4 = compute_token_latency(spec, rtx, n_slots=4)
        # Aggregate throughput scales up while shared weights read 1x across 4 slots
        self.assertGreater(bd4.predicted_tok_s, bd1.predicted_tok_s * 2.0)
        self.assertLess(bd4.per_slot_tok_s, bd1.per_slot_tok_s)

        # Multi-slot dilutes MoE cache residency
        p52 = load_silicon_roofs(BUILTIN_PRESETS["gemma4-26b-mtp"]["silicon"])
        moe_spec = _hybrid_moe_dict()
        mm1 = compute_memory_map(moe_spec, p52, n_slots=1)
        mm4 = compute_memory_map(moe_spec, p52, n_slots=4)
        self.assertLess(mm4.moe_cache_hit_rate, mm1.moe_cache_hit_rate)

    def test_e_unique_experts_bounds_and_override(self) -> None:
        e_b1 = compute_expected_unique_experts(1, 128, 8, zipf_alpha=0.9)
        self.assertAlmostEqual(e_b1, 8.0, places=4)
        e_b4_zipf = compute_expected_unique_experts(4, 128, 8, zipf_alpha=0.9)
        e_b4_unif = compute_expected_unique_experts(4, 128, 8, zipf_alpha=0.0)
        self.assertGreater(e_b4_zipf, 8.0)
        self.assertLessEqual(e_b4_zipf, 32.0)
        self.assertLess(e_b4_zipf, e_b4_unif)

        e_ovr = compute_expected_unique_experts(4, 128, 8, measured_e_unique=21.5)
        self.assertAlmostEqual(e_ovr, 21.5, places=4)

    def test_2d_roofline_prefill_quadratic_attn_vs_linear_ssm(self) -> None:
        rtx = load_silicon_roofs(BUILTIN_PRESETS["rtx3090-llama3-8b"]["silicon"])
        attn_spec = _dense_llama_dict(n_layers=24, n_ssm_layers=0)
        ssm_spec = _dense_llama_dict(n_layers=24, n_ssm_layers=24)

        pf_a_short = compute_prefill_breakdown(attn_spec, rtx, prompt_len=16)
        pf_a_2k = compute_prefill_breakdown(attn_spec, rtx, prompt_len=2048)
        pf_a_4k = compute_prefill_breakdown(attn_spec, rtx, prompt_len=4096)
        self.assertEqual(pf_a_short.regime, "MEMORY_BW_BOUND")
        self.assertEqual(pf_a_4k.regime, "COMPUTE_BOUND")
        # Doubling L from 2K to 4K quadruples O(L^2) attention FLOPs
        self.assertAlmostEqual(pf_a_4k.attn_quadratic_ms / pf_a_2k.attn_quadratic_ms, 4.0, places=2)

        pf_s_2k = compute_prefill_breakdown(ssm_spec, rtx, prompt_len=2048)
        pf_s_4k = compute_prefill_breakdown(ssm_spec, rtx, prompt_len=4096)
        self.assertEqual(pf_s_4k.attn_quadratic_ms, 0.0)
        self.assertAlmostEqual(pf_s_4k.ssm_linear_ms / pf_s_2k.ssm_linear_ms, 2.0, places=2)


class TestContextSweepAndDiagnostics(unittest.TestCase):
    def test_context_sweep_and_crossover(self) -> None:
        rtx = load_silicon_roofs(BUILTIN_PRESETS["rtx3090-llama3-8b"]["silicon"])
        sw_gqa = compute_context_sweep(_dense_llama_dict(), rtx)
        self.assertEqual(tuple(p.context_len for p in sw_gqa.points), DEFAULT_SWEEP_CONTEXTS)
        self.assertIsNotNone(sw_gqa.kv_crossover_ctx)
        self.assertGreater(sw_gqa.kv_crossover_ctx, 10000)
        self.assertLess(sw_gqa.points[-1].tok_s, sw_gqa.points[0].tok_s)
        self.assertGreater(sw_gqa.points[-1].kv_read_share_pct, sw_gqa.points[0].kv_read_share_pct)

        # MLA pushes KV crossover dramatically higher
        sw_mla = compute_context_sweep(_dense_llama_dict(is_mla=True, kv_lora_rank=512), rtx)
        self.assertGreater(sw_mla.kv_crossover_ctx, sw_gqa.kv_crossover_ctx * 2)

        # Pure SSM never crosses over
        sw_ssm = compute_context_sweep(_dense_llama_dict(n_layers=24, n_ssm_layers=24), rtx)
        self.assertIsNone(sw_ssm.kv_crossover_ctx)

    def test_residual_e2e_per_op_and_hardware_sensors(self) -> None:
        rep = explain_preset("gemma4-26b-mtp")
        # 1. E2E residual with unexpected slowdown
        diag_slow = diagnose_residual(rep, measured_tok_s=12.0)
        self.assertEqual(diag_slow.bottleneck_class, "UNEXPLAINED_OVERHEAD")
        self.assertGreater(diag_slow.residual_ms, 20.0)
        self.assertIn(diag_slow.bottleneck_class, BOTTLENECK_CLASSES)
        self.assertGreaterEqual(len(diag_slow.recommendations), 1)

        # 2. Per-op ORION_LAYER_PROFILE=1 telemetry + hardware IMC/RAPL/NVML/ITL sensors
        diag_ops = diagnose_residual(
            rep,
            measured_tok_s=28.84,
            measured_ops_ms={
                "attn_kv": 9.8,
                "moe_cpu": 16.4,
                "moe_gpu": 5.2,
                "pcie_copy": 0.45,
                "topk": 2.9,
                "draft_verify": 1.1,
                "other": 0.42,
            },
            measured_ddr4_gbps=29.8,
            measured_pcie_gbps=2.4,
            measured_gpu_idle_ms=11.5,
            measured_moe_hit_rate=0.44,
            measured_e_unique=19.2,
            measured_joules_per_tok=1.45,
            measured_itl_p50_ms=32.5,
            measured_itl_p95_ms=48.0,
            measured_itl_p99_ms=61.0,
        )
        self.assertEqual(diag_ops.bottleneck_class, "MEMORY_BOUND_DDR4")
        topk_delta = next(d for d in diag_ops.op_deltas if d.op_name == "topk")
        self.assertEqual(topk_delta.status, "SLOWER_THAN_MODELED")
        self.assertIn("measured_ddr4_gbps", diag_ops.sensor_telemetry)
        self.assertIn("tok_per_kilojoule", diag_ops.sensor_telemetry)
        self.assertTrue(any("TopK" in r.title or "GPU idle" in r.title for r in diag_ops.recommendations))

        with self.assertRaises(ValueError):
            diagnose_residual(rep, measured_tok_s=0.0)


class TestPresetsAndRenderers(unittest.TestCase):
    def test_all_builtin_presets_stage1_to_6_terminal_and_json(self) -> None:
        expected_names = {
            "gemma4-26b-mtp",
            "gemma4-e2b-mtp",
            "lfm3-1.7b-dflash",
            "rtx3090-llama3-8b",
            "m4max-qwen-32b",
        }
        forbidden_stage_labels = (
            "L1 [",
            "L2 PLACEMENT",
            "L3/L4/L5",
            "L4 ETA",
            "L5 SPEC",
            "L3 MoE",
            "Modeled L3",
            "5-Layer",
        )
        self.assertTrue(expected_names.issubset(set(BUILTIN_PRESETS.keys())))
        for name in expected_names:
            rep = explain_preset(name)
            self.assertIsInstance(rep, LayerXRayReport)
            self.assertEqual(len(rep.stages), 6)
            self.assertEqual([s.stage for s in rep.stages], [1, 2, 3, 4, 5, 6])
            self.assertGreater(rep.breakdown.total_mb_per_tok, 0.0)
            self.assertGreater(rep.breakdown.ideal_roofline_ms, 0.0)
            self.assertAlmostEqual(
                rep.breakdown.serial_sum_ms,
                rep.breakdown.ideal_roofline_ms + rep.breakdown.kernel_tax_ms + rep.breakdown.spec_overhead_ms,
                places=2,
            )

            term = render_xray_terminal(rep, width=74)
            self.assertNotIn("\u2014", term)
            self.assertNotIn("\u2013", term)
            for s_idx in range(1, 7):
                self.assertIn(f"[Stage {s_idx}/6]", term)
            self.assertIn("MB/tok", term)
            self.assertIn("Ideal", term)
            self.assertIn("Tax +", term)
            for bad in forbidden_stage_labels:
                self.assertNotIn(bad, term, f"Collision label {bad!r} leaked in terminal {name}")
            for line in term.splitlines():
                self.assertLessEqual(len(line), 74, f"Line > 74 cols in {name}: {line!r}")

            parsed = json.loads(xray_to_json(rep))
            self.assertEqual(parsed["preset_id"], name)
            self.assertEqual(len(parsed["stages"]), 6)
            self.assertEqual([s["stage"] for s in parsed["stages"]], [1, 2, 3, 4, 5, 6])
            for st in parsed["stages"]:
                for req_k in ("stage", "name", "question", "summary", "metrics", "provenance", "ideal_ms", "real_ms", "waste_ms", "lever"):
                    self.assertIn(req_k, st)

    def test_html_renderer_stage1_to_6_svg_and_xss_escaping(self) -> None:
        xss_model = _dense_llama_dict(name='<script>alert("xss")</script>')
        xss_roofs = {
            **BUILTIN_PRESETS["rtx3090-llama3-8b"]["silicon"],
            "gpu_name": 'RTX<img src=x onerror="alert(1)">',
        }
        rep = analyze_layer_xray(
            xss_model,
            xss_roofs,
            measured_tok_s=110.0,
            measured_ops_ms={"attn_kv": 3.0, "dense_gpu": 5.5, "other": 0.5},
            measured_ddr4_gbps=18.2,
            measured_joules_per_tok=1.9,
        )
        html_out = render_xray_html(rep)
        self.assertIn("<!DOCTYPE html>", html_out)
        self.assertIn("<svg", html_out)
        for s_idx in range(1, 7):
            self.assertIn(f"Stage {s_idx}/6", html_out)
        self.assertIn("MB/tok", html_out)
        self.assertIn("Block 0..Block", html_out)
        self.assertIn("Context-Length Scaling Sweep", html_out)
        self.assertIn("Hardware Sensor Calibration", html_out)
        self.assertNotIn("L1 Silicon", html_out)
        self.assertNotIn("L3-L5", html_out)
        self.assertNotIn("L2 Per-Layer", html_out)
        self.assertNotIn("<script>alert", html_out)
        self.assertNotIn('onerror="alert(1)"', html_out)
        self.assertIn("&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;", html_out)
        self.assertNotIn("http://", html_out)
        self.assertNotIn("https://", html_out)
        self.assertNotIn("\u2014", html_out)
        self.assertNotIn("\u2013", html_out)


if __name__ == "__main__":
    unittest.main()
