"""Deterministic unit tests for `orion-opt-lab optimize` (6 tests, pure CPU)."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path
from typing import Any

from orion_opt_lab.dag_solver import SiliconModel, predict_hybrid_step
from orion_opt_lab.hw_probe import fit_silicon_parameters
from orion_opt_lab.hysteresis_cache import EmpiricalMRC
from orion_opt_lab.optimize import (
    AlphaEntropyCurve,
    evaluate_candidate_theta,
    geometry_from_preset,
    optimize_report_to_ascii,
    read_gguf_model_geometry,
    solve_coupled_optimum,
)
from tests.test_hw_probe import _make_synthetic_silicon_profile


def _make_p52_silicon(*, shared_tdp: bool = False, hard_thermal_fault: bool = False) -> dict[str, Any]:
    prof = _make_synthetic_silicon_profile(
        gpu_name="Quadro P1000",
        gpu_arch="sm_61",
        total_vram_mib=4031.0,
        free_vram_mib=3900.0,
        vram_bw_gbps=82.39,
        host_bw_gbps=36.71,
        pcie_alpha_us=8.2,
        pcie_h2d_gbps=12.95,
        pcie_d2h_gbps=13.03,
        shared_tdp=shared_tdp,
    )
    prof["schema_version"] = "2.0.0"
    prof["derived"] = fit_silicon_parameters(prof)
    prof["derived"]["cpu"]["loaded_latency"] = {"ok": True, "b_knee_20pct_gbps": 27.8, "b_sat_gbps": 36.7}
    prof["derived"]["overlap_tensor"] = {
        "ok": True,
        "e_mem_cpu_gpu": 0.968,
        "s_ret_cpu_gpu": 1.936,
        "k_cpu_gpu": 0.936,
        "k_gpu_cpu": 0.9998,
        "memory_pools_independent": True,
    }
    if hard_thermal_fault:
        prof["probe6_thermal_coupling"]["phases"]["both"]["nvml_throttle"] = {
            "hard_fault_detected": True,
            "throttle_bitmask_debounced": 0x40,
        }
    return prof


def _write_minimal_gguf_v3(
    path: Path,
    *,
    arch: str,
    model_name: str,
    n_layers: int,
    expert_count: int,
    expert_used: int,
    tensors: list[tuple[str, tuple[int, ...], int]],
) -> Path:
    """Write a minimal valid GGUF v3 header + full tensor table (no payload required)."""
    def _s(val: str) -> bytes:
        b = val.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs: list[tuple[str, int, bytes]] = [
        ("general.architecture", 8, _s(arch)),
        ("general.name", 8, _s(model_name)),
        (f"{arch}.block_count", 4, struct.pack("<I", n_layers)),
        (f"{arch}.expert_count", 4, struct.pack("<I", expert_count)),
        (f"{arch}.expert_used_count", 4, struct.pack("<I", expert_used)),
        (f"{arch}.attention.head_count_kv", 9, struct.pack("<IQ", 4, n_layers) + struct.pack(f"<{n_layers}I", *([4] * n_layers))),
        (f"{arch}.attention.key_length", 4, struct.pack("<I", 128)),
        (f"{arch}.embedding_length", 4, struct.pack("<I", 2048)),
        (f"{arch}.context_length", 4, struct.pack("<I", 32768)),
        # Vision key that must be filtered out
        ("clip.block_count", 4, struct.pack("<I", 99)),
    ]
    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
    for k, vt, payload in kvs:
        buf.extend(_s(k))
        buf.extend(struct.pack("<I", vt))
        buf.extend(payload)
    offset = 0
    for tname, dims, tid in tensors:
        buf.extend(_s(tname))
        buf.extend(struct.pack("<I", len(dims)))
        for d in dims:
            buf.extend(struct.pack("<Q", d))
        buf.extend(struct.pack("<IQ", tid, offset))
        offset += 4096
    path.write_bytes(bytes(buf))
    return path


class TestOptimizeEngine(unittest.TestCase):
    def test_vram_swap_kld_thermal_hard_constraints(self) -> None:
        sil = _make_p52_silicon()
        smod = SiliconModel.from_silicon_json(sil)
        geom = geometry_from_preset("qwen36-35b-a3b")
        ac = AlphaEntropyCurve(True, "scalar", scalar_alpha=0.75)
        w4p = {"guard_enabled": True, "admit_margin": 1.0, "ghost_margin": 0.5, "reset_mult": 8}

        # 1) VRAM > cap rejected
        r_vram = evaluate_candidate_theta(
            silicon=smod, raw_silicon=sil, geom=geom, placement="hybrid_moe_cache",
            kv_dtype="q8_0", flash_attn=True, moe_cache_mib=3500.0, moe_cache_cpu_share=0.98,
            overlap_mode="serial", w4_profile=w4p, ubatch=8, k_draft=0, h_sem=1.0,
            alpha_curve=ac, mrc=None, delta_h_w4=0.0, vram_budget_mib=3772.0,
            host_usable_cap_mib=27000.0, runtime_overhead_mib=340.0,
        )
        self.assertFalse(r_vram["feasible"])
        self.assertTrue(any("vram_exceeds_cap" in x for x in r_vram["reject_reasons"]))

        # 2) q8_0 + flash_attn=False rejected
        r_fa = evaluate_candidate_theta(
            silicon=smod, raw_silicon=sil, geom=geom, placement="hybrid_moe_cache",
            kv_dtype="q8_0", flash_attn=False, moe_cache_mib=800.0, moe_cache_cpu_share=0.98,
            overlap_mode="serial", w4_profile=w4p, ubatch=8, k_draft=0, h_sem=1.0,
            alpha_curve=ac, mrc=None, delta_h_w4=0.0, vram_budget_mib=3772.0,
            host_usable_cap_mib=27000.0, runtime_overhead_mib=340.0,
        )
        self.assertFalse(r_fa["feasible"])
        self.assertIn("q8_0_kv_requires_flash_attn", r_fa["reject_reasons"])

        # 3) KLD > 1e-4 rejected
        r_kld = evaluate_candidate_theta(
            silicon=smod, raw_silicon=sil, geom=geom, placement="hybrid_moe_cache",
            kv_dtype="q8_0", flash_attn=True, moe_cache_mib=800.0, moe_cache_cpu_share=0.98,
            overlap_mode="serial", w4_profile=w4p, ubatch=8, k_draft=0, h_sem=1.0,
            alpha_curve=ac, mrc=None, delta_h_w4=0.0, vram_budget_mib=3772.0,
            host_usable_cap_mib=27000.0, runtime_overhead_mib=340.0,
            kld_audit={"kv_dtype": "q8_0", "ubatch": 8, "flash_attn": True, "mean_kld": 0.0025},
        )
        self.assertFalse(r_kld["feasible"])
        self.assertTrue(any("kld_exceeds_1e-4" in x for x in r_kld["reject_reasons"]))

        # 4) RSS > host_ram rejected (VmSwap == 0 invariant)
        r_ram = evaluate_candidate_theta(
            silicon=smod, raw_silicon=sil, geom=geom, placement="hybrid_moe_cache",
            kv_dtype="q8_0", flash_attn=True, moe_cache_mib=800.0, moe_cache_cpu_share=0.98,
            overlap_mode="serial", w4_profile=w4p, ubatch=8, k_draft=0, h_sem=1.0,
            alpha_curve=ac, mrc=None, delta_h_w4=0.0, vram_budget_mib=3772.0,
            host_usable_cap_mib=8000.0, runtime_overhead_mib=340.0,
        )
        self.assertFalse(r_ram["feasible"])
        self.assertTrue(any("host_ram_exceeds_cap" in x for x in r_ram["reject_reasons"]))

        # 5) Probe 6 hard thermal fault 0xE0 rejects dual-domain overlap
        sil_hot = _make_p52_silicon(hard_thermal_fault=True)
        r_hot = evaluate_candidate_theta(
            silicon=SiliconModel.from_silicon_json(sil_hot), raw_silicon=sil_hot, geom=geom,
            placement="hybrid_moe_cache", kv_dtype="q8_0", flash_attn=True, moe_cache_mib=800.0,
            moe_cache_cpu_share=0.98, overlap_mode="shared_expert_parallel", w4_profile=w4p,
            ubatch=8, k_draft=0, h_sem=1.0, alpha_curve=ac, mrc=None, delta_h_w4=0.0,
            vram_budget_mib=3772.0, host_usable_cap_mib=27000.0, runtime_overhead_mib=340.0,
        )
        self.assertFalse(r_hot["feasible"])
        self.assertIn("probe6_hard_thermal_fault_0xE0", r_hot["reject_reasons"])

        # 6) Feasible config passes with valid constraint_proof
        r_ok = evaluate_candidate_theta(
            silicon=smod, raw_silicon=sil, geom=geom, placement="hybrid_moe_cache",
            kv_dtype="q8_0", flash_attn=True, moe_cache_mib=800.0, moe_cache_cpu_share=0.98,
            overlap_mode="serial", w4_profile=w4p, ubatch=8, k_draft=0, h_sem=1.0,
            alpha_curve=ac, mrc=None, delta_h_w4=0.0, vram_budget_mib=3772.0,
            host_usable_cap_mib=27000.0, runtime_overhead_mib=340.0,
        )
        self.assertTrue(r_ok["feasible"])
        self.assertEqual(r_ok["constraint_proof"]["vm_swap_risk_kb"], 0)
        self.assertLessEqual(r_ok["constraint_proof"]["peak_vram_mib"], 3772.0)

    def test_shared_expert_vs_pure_moe_overlap_autogating(self) -> None:
        sil = _make_p52_silicon(shared_tdp=False)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # (a) Qwen3.6 GGUF with blk.0.ffn_gate_shexp.weight -> has_shared_expert=True
            qwen_gguf = _write_minimal_gguf_v3(
                root / "qwen36.gguf", arch="qwen35moe", model_name="Qwen3.6-Test",
                n_layers=20, expert_count=256, expert_used=8,
                tensors=[
                    ("token_embd.weight", (2048, 32000), 12),
                    ("blk.0.attn_q.weight", (2048, 2048), 12),
                    ("blk.0.ffn_gate_shexp.weight", (2048, 4096), 12),
                    ("blk.0.ffn_gate_exps.weight", (2048, 512, 256), 12),
                ],
            )
            g_qwen = read_gguf_model_geometry(qwen_gguf)
            self.assertTrue(g_qwen.has_shared_expert)
            self.assertGreater(g_qwen.shared_expert_mib, 0.0)

            # (b) Gemma-4-26B GGUF with co-located blk.0.ffn_gate.weight + blk.0.ffn_gate_exps.weight -> True!
            # Use 48-layer per-layer array (cnt=48 > 32) and arch="gemma4" with arbitrary model name -> gamma=0.320!
            gemma_gguf = _write_minimal_gguf_v3(
                root / "gemma4_26b.gguf", arch="gemma4", model_name="Custom-MoE-File",
                n_layers=48, expert_count=128, expert_used=8,
                tensors=[
                    ("token_embd.weight", (2816, 32000), 12),
                    ("blk.0.ffn_gate.weight", (2816, 4096), 12),
                    ("blk.0.ffn_up.weight", (2816, 4096), 12),
                    ("blk.0.ffn_down.weight", (4096, 2816), 12),
                    ("blk.0.ffn_gate_exps.weight", (2816, 704, 128), 12),
                ],
            )
            g_gemma = read_gguf_model_geometry(gemma_gguf)
            self.assertTrue(g_gemma.has_shared_expert)
            self.assertGreater(g_gemma.shared_expert_mib, 0.0)
            self.assertEqual(g_gemma.workload.kv_elems_per_layer_per_token, 2 * 4 * 128)
            p_gemma_file = solve_coupled_optimum(silicon_path=sil, model_path=gemma_gguf)
            self.assertTrue(p_gemma_file["model_summary"]["mrc_calibrated"])
            self.assertIn("0.319", p_gemma_file["model_summary"]["mrc_source"])

            # (c) Pure MoE (lfm25 / inkling2) with ffn_gate_exps.weight alone -> has_shared_expert=False + calibrated Stage 2A Exp 2 w4_s3fifo gammas
            pure_gguf = _write_minimal_gguf_v3(
                root / "pure_moe.gguf", arch="lfm2moe", model_name="LFM25-Pure-Test",
                n_layers=20, expert_count=64, expert_used=4,
                tensors=[
                    ("token_embd.weight", (2048, 32000), 2),
                    ("blk.0.attn_q.weight", (2048, 2048), 2),
                    ("blk.0.ffn_gate_exps.weight", (2048, 1024, 64), 2),
                ],
            )
            g_pure = read_gguf_model_geometry(pure_gguf)
            self.assertFalse(g_pure.has_shared_expert)
            p_lfm_file = solve_coupled_optimum(silicon_path=sil, model_path=pure_gguf)
            self.assertIn("0.402", p_lfm_file["model_summary"]["mrc_source"])

            ink_gguf = _write_minimal_gguf_v3(
                root / "inkling2.gguf", arch="qwen3moe", model_name="Inkling-2-Mini-UD-Q4_K_M",
                n_layers=24, expert_count=128, expert_used=8,
                tensors=[
                    ("token_embd.weight", (2048, 32000), 12),
                    ("blk.0.attn_q.weight", (2048, 2048), 12),
                    ("blk.0.ffn_gate_exps.weight", (2048, 1024, 128), 12),
                ],
            )
            g_ink = read_gguf_model_geometry(ink_gguf)
            self.assertFalse(g_ink.has_shared_expert)
            p_ink_file = solve_coupled_optimum(silicon_path=sil, model_path=ink_gguf)
            self.assertIn("0.283", p_ink_file["model_summary"]["mrc_source"])

        # End-to-end optimizer auto-gating on P52 silicon (standardized w4_s3fifo gammas)
        plan_q36 = solve_coupled_optimum(silicon_path=sil, workload_preset="qwen36-35b-a3b")
        plan_g4 = solve_coupled_optimum(silicon_path=sil, workload_preset="gemma4-26b-a4b")
        plan_lfm = solve_coupled_optimum(silicon_path=sil, workload_preset="lfm25-24b-a2b")
        plan_ink = solve_coupled_optimum(silicon_path=sil, workload_preset="inkling2-mini-256k")

        self.assertTrue(plan_q36["model_summary"]["has_shared_expert"])
        self.assertEqual(plan_q36["stage1_static_config"]["overlap_mode"], "shared_expert_parallel")
        self.assertEqual(plan_q36["stage1_static_config"]["env_vars"]["ORION_DISABLE_MOE_INTRA_OVERLAP"], "0")
        self.assertIn("0.246", plan_q36["model_summary"]["mrc_source"])

        self.assertTrue(plan_g4["model_summary"]["has_shared_expert"])
        self.assertEqual(plan_g4["stage1_static_config"]["overlap_mode"], "shared_expert_parallel")
        self.assertEqual(plan_g4["stage1_static_config"]["env_vars"]["ORION_DISABLE_MOE_INTRA_OVERLAP"], "0")
        self.assertIn("0.319", plan_g4["model_summary"]["mrc_source"])

        # Pure-MoE models WITHOUT shared expert auto-gate to serial (ORION_DISABLE_MOE_INTRA_OVERLAP=1)
        self.assertFalse(plan_lfm["model_summary"]["has_shared_expert"])
        self.assertEqual(plan_lfm["stage1_static_config"]["overlap_mode"], "serial")
        self.assertEqual(plan_lfm["stage1_static_config"]["env_vars"]["ORION_DISABLE_MOE_INTRA_OVERLAP"], "1")
        self.assertIn("0.402", plan_lfm["model_summary"]["mrc_source"])

        self.assertFalse(plan_ink["model_summary"]["has_shared_expert"])
        self.assertEqual(plan_ink["stage1_static_config"]["overlap_mode"], "serial")
        self.assertEqual(plan_ink["stage1_static_config"]["env_vars"]["ORION_DISABLE_MOE_INTRA_OVERLAP"], "1")
        self.assertIn("0.283", plan_ink["model_summary"]["mrc_source"])

    def test_load_real_stage2a_exp2_mrc_curves_schema(self) -> None:
        from orion_opt_lab.optimize import load_mrc_source

        sil = _make_p52_silicon()
        exp2_payload = {
            "experiment": "s2a_exp2_moe_mrc_phaseshift",
            "models": {
                "qwen36": {
                    "pure_domain_aggregate": {
                        "w4_s3fifo": {
                            "curve": [
                                {"cap_frac": 0.10, "steady_hit_rate": 0.554},
                                {"cap_frac": 0.20, "steady_hit_rate": 0.730},
                                {"cap_frac": 0.40, "steady_hit_rate": 0.904},
                                {"cap_frac": 0.65, "steady_hit_rate": 0.982},
                            ],
                            "legacy_pow055_comparison": {"fitted_power_exponent": 0.2458},
                        },
                        "baseline_classlru": {
                            "curve": [{"cap_frac": 0.20, "steady_hit_rate": 0.729}],
                            "legacy_pow055_comparison": {"fitted_power_exponent": 0.2468},
                        },
                    }
                },
                "gemma4-26b": {
                    "pure_domain_aggregate": {
                        "w4_s3fifo": {
                            "curve": [
                                {"cap_frac": 0.10, "steady_hit_rate": 0.468},
                                {"cap_frac": 0.20, "steady_hit_rate": 0.665},
                                {"cap_frac": 0.40, "steady_hit_rate": 0.875},
                            ],
                            "legacy_pow055_comparison": {"fitted_power_exponent": 0.3188},
                        }
                    }
                },
                "lfm25-24b": {
                    "pure_domain_aggregate": {
                        "baseline_classlru": {
                            "curve": [],
                            "legacy_pow055_comparison": {"fitted_power_exponent": 0.4053},
                        }
                    }
                },
                "inkling2": {
                    "pure_domain_aggregate": {
                        "w4_s3fifo": {
                            "curve": [
                                {"cap_frac": 0.10, "steady_hit_rate": 0.513},
                                {"cap_frac": 0.20, "steady_hit_rate": 0.677},
                                {"cap_frac": 0.40, "steady_hit_rate": 0.855},
                            ],
                            "legacy_pow055_comparison": {"fitted_power_exponent": 0.2835},
                        }
                    }
                },
            },
        }
        with tempfile.TemporaryDirectory() as td:
            mrc_file = Path(td) / "mrc_curves.json"
            mrc_file.write_text(json.dumps(exp2_payload), encoding="utf-8")

            # Direct curve extraction via short-ID matching across all 3 curve-bearing models
            for preset, exp_key, exp_h20 in (
                ("qwen36-35b-a3b", "qwen36", 0.730),
                ("gemma4-26b-a4b", "gemma4-26b", 0.665),
                ("inkling2-mini-256k", "inkling2", 0.677),
            ):
                geom = geometry_from_preset(preset)
                mrc, cal, src, _dw4 = load_mrc_source(mrc_file, geom)
                self.assertTrue(cal)
                self.assertIsNotNone(mrc)
                self.assertEqual(src, f"exp2_mrc_json:{exp_key}:w4_s3fifo")
                self.assertAlmostEqual(mrc.predict_hit_rate(0.20), exp_h20, places=3)

            # Fallback to fitted_power_exponent when curve list is empty
            geom_lfm = geometry_from_preset("lfm25-24b-a2b")
            mrc_lfm, cal_lfm, src_lfm, _ = load_mrc_source(mrc_file, geom_lfm)
            self.assertTrue(cal_lfm)
            self.assertIsNotNone(mrc_lfm)
            self.assertEqual(src_lfm, "exp2_gamma_json:lfm25-24b:baseline_classlru:0.405")

            # End-to-end solve_coupled_optimum consumes real Exp 2 mrc_curves.json without falling back
            plan = solve_coupled_optimum(silicon_path=sil, workload_preset="qwen36-35b-a3b", mrc_path=mrc_file)
            self.assertEqual(plan["model_summary"]["mrc_source"], "exp2_mrc_json:qwen36:w4_s3fifo")

    def test_coupon_collector_and_eff_max_batch8_cliff(self) -> None:
        sil = _make_p52_silicon()
        smod = SiliconModel.from_silicon_json(sil)
        geom = geometry_from_preset("qwen36-35b-a3b")
        ac = AlphaEntropyCurve(True, "scalar", scalar_alpha=0.80)
        mrc = EmpiricalMRC.from_points([(0.0, 0.0), (0.05, 0.45), (0.10, 0.62), (0.25, 0.80), (1.0, 1.0)])
        w4p = {"guard_enabled": True, "admit_margin": 1.0, "ghost_margin": 0.5, "reset_mult": 8}

        ev_small = evaluate_candidate_theta(
            silicon=smod, raw_silicon=sil, geom=geom, placement="hybrid_moe_cache",
            kv_dtype="q8_0", flash_attn=True, moe_cache_mib=400.0, moe_cache_cpu_share=0.98,
            overlap_mode="serial", w4_profile=w4p, ubatch=8, k_draft=3, h_sem=0.5,
            alpha_curve=ac, mrc=mrc, delta_h_w4=0.0, vram_budget_mib=3772.0,
            host_usable_cap_mib=27000.0, runtime_overhead_mib=340.0,
        )
        ev_big = evaluate_candidate_theta(
            silicon=smod, raw_silicon=sil, geom=geom, placement="hybrid_moe_cache",
            kv_dtype="q8_0", flash_attn=True, moe_cache_mib=1100.0, moe_cache_cpu_share=0.98,
            overlap_mode="serial", w4_profile=w4p, ubatch=8, k_draft=3, h_sem=0.5,
            alpha_curve=ac, mrc=mrc, delta_h_w4=0.0, vram_budget_mib=3772.0,
            host_usable_cap_mib=27000.0, runtime_overhead_mib=340.0,
        )
        ev_cliff = evaluate_candidate_theta(
            silicon=smod, raw_silicon=sil, geom=geom, placement="hybrid_moe_cache",
            kv_dtype="q8_0", flash_attn=True, moe_cache_mib=1100.0, moe_cache_cpu_share=0.98,
            overlap_mode="serial", w4_profile=w4p, ubatch=8, k_draft=8, h_sem=0.5,  # B_ver = 9 > 8!
            alpha_curve=ac, mrc=mrc, delta_h_w4=0.0, vram_budget_mib=3772.0,
            host_usable_cap_mib=27000.0, runtime_overhead_mib=340.0,
        )
        self.assertGreater(ev_big["h_eff"], ev_small["h_eff"])
        self.assertGreater(ev_big["e_act"], geom.workload.experts_active)
        self.assertEqual(ev_cliff["h_eff"], 0.0)

    def test_online_k_table_monotone_in_entropy(self) -> None:
        sil = _make_p52_silicon()
        plan = solve_coupled_optimum(
            silicon_path=sil,
            workload_preset="qwen36-35b-a3b",
            alpha_curve_arg="2.5,-1.8",
        )
        tbl = plan["stage2_online_policy"]["table"]
        self.assertTrue(plan["stage2_online_policy"]["alpha_calibrated"])
        self.assertGreaterEqual(len(tbl), 2)
        ks = [int(r["k_star"]) for r in tbl]
        self.assertEqual(ks, sorted(ks, reverse=True))
        self.assertGreaterEqual(ks[0], 3)
        self.assertEqual(ks[-1], 0)

    def test_gray_box_5pct_residual_guard(self) -> None:
        sil = _make_p52_silicon()
        smod = SiliconModel.from_silicon_json(sil)
        pred = predict_hybrid_step(
            smod, gpu_bytes=160_000_000.0, cpu_bytes=0.0, n_gpu_launches=1, use_cuda_graph=False, overlap_gpu_cpu=False,
        )
        t_hat = float(pred["serial_us"])
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # (a) 2.5% residual -> MODEL_VALIDATED
            ok_p = root / "ok.jsonl"
            ok_p.write_text(
                "\n".join(
                    json.dumps({
                        "op_idx": 0, "op_name": "dense-0", "op_type": "MUL_MAT", "backend": "CUDA0",
                        "host_start_us": tok * 3000.0, "host_end_us": tok * 3000.0 + 30.0,
                        "gpu_start_us": tok * 3000.0, "gpu_end_us": tok * 3000.0 + t_hat * 1.025,
                        "bytes_read": 160_000_000, "bytes_written": 0, "layer_id": 0, "token_idx": tok,
                    })
                    for tok in range(5)
                ) + "\n",
                encoding="utf-8",
            )
            p_ok = solve_coupled_optimum(silicon_path=sil, workload_preset="qwen36-35b-a3b", trace_path=ok_p)
            self.assertEqual(p_ok["stage3_gray_box_guard"]["status"], "MODEL_VALIDATED")

            # (b) ~20% unmodeled copy_wgt residual -> CODE_FIX_BEATS_FLAGS referencing diagnose
            bad_recs = []
            for tok in range(5):
                b = tok * 4000.0
                bad_recs.append({
                    "op_idx": 0, "op_name": "dense-0", "op_type": "MUL_MAT", "backend": "CUDA0",
                    "host_start_us": b, "host_end_us": b + 30.0,
                    "gpu_start_us": b, "gpu_end_us": b + t_hat,
                    "bytes_read": 160_000_000, "bytes_written": 0, "layer_id": 0, "token_idx": tok,
                })
                bad_recs.append({
                    "record_type": "meta", "phase": "copy_wgt",
                    "host_start_us": b + t_hat, "host_end_us": b + t_hat + 500.0, "split_id": 1, "token_idx": tok,
                })
                bad_recs.append({
                    "op_idx": 1, "op_name": "tail-0", "op_type": "ADD", "backend": "CUDA0",
                    "host_start_us": b + t_hat + 500.0, "host_end_us": b + t_hat + 520.0,
                    "gpu_start_us": b + t_hat + 500.0, "gpu_end_us": b + t_hat + 520.0,
                    "bytes_read": 65536, "bytes_written": 32768, "layer_id": 0, "token_idx": tok,
                })
            bad_p = root / "bad.jsonl"
            bad_p.write_text("\n".join(json.dumps(r) for r in bad_recs) + "\n", encoding="utf-8")
            p_bad = solve_coupled_optimum(silicon_path=sil, workload_preset="qwen36-35b-a3b", trace_path=bad_p)
            self.assertEqual(p_bad["stage3_gray_box_guard"]["status"], "CODE_FIX_BEATS_FLAGS")
            self.assertIn("diagnose", p_bad["stage3_gray_box_guard"]["message"])

    def test_optimize_ascii_74_and_strict_json(self) -> None:
        sil = _make_p52_silicon()
        plan = solve_coupled_optimum(
            silicon_path=sil,
            workload_preset="qwen36-35b-a3b",
            alpha_curve_arg="2.4,-1.7",
        )
        ascii_out = optimize_report_to_ascii(plan, max_width=74)
        for line in ascii_out.splitlines():
            self.assertLessEqual(len(line), 74, f"Line > 74 chars: {line!r}")
            self.assertNotIn("\u2014", line)
            self.assertNotIn("\u2013", line)
        js = json.dumps(plan, allow_nan=False)
        self.assertNotIn("\u2014", js)
        self.assertNotIn("\u2013", js)
        self.assertNotIn("/home/", js)
        # All 4 W4 env vars present
        ev = plan["stage1_static_config"]["env_vars"]
        for k in (
            "ORION_DISABLE_MOE_INTRA_OVERLAP",
            "ORION_DISABLE_W4_MOE_ADMISSION_GUARD",
            "ORION_W4_ADMIT_MARGIN",
            "ORION_W4_GHOST_MARGIN",
            "ORION_W4_RESET_MULT",
        ):
            self.assertIn(k, ev)

    def test_v3_ple_gguf_exclusion_and_gemma4_router_f32_flag(self) -> None:
        sil = _make_p52_silicon()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Dense Gemma-4-E2B with large per_layer_token_embd table -> excluded from streamed shared_weight_mib
            e2b_gguf = _write_minimal_gguf_v3(
                root / "gemma4_e2b.gguf", arch="gemma4", model_name="Gemma-4-E2B",
                n_layers=35, expert_count=0, expert_used=0,
                tensors=[
                    ("token_embd.weight", (1536, 262144), 12),
                    ("per_layer_token_embd.weight", (8960, 262144), 12),
                    ("blk.0.attn_q.weight", (1536, 1536), 12),
                ],
            )
            g_e2b = read_gguf_model_geometry(e2b_gguf)
            self.assertFalse(g_e2b.router_f32_required)
            self.assertGreater(g_e2b.workload.token_embd_mib, 1000.0)
            self.assertLess(g_e2b.workload.shared_weight_mib, 50.0)

            # Gemma-4-26B MoE -> router_f32_required=True surfaced in model_summary
            g4_plan = solve_coupled_optimum(silicon_path=sil, workload_preset="gemma4-26b-a4b")
            self.assertTrue(g4_plan["model_summary"]["router_f32_required"])
            q36_plan = solve_coupled_optimum(silicon_path=sil, workload_preset="qwen36-35b-a3b")
            self.assertFalse(q36_plan["model_summary"]["router_f32_required"])

    def test_v3_s1b_copy_wgt_cliff_penalizes_ubatch_gt_8(self) -> None:
        sil = _make_p52_silicon()
        smod = SiliconModel.from_silicon_json(sil)
        geom = geometry_from_preset("qwen36-35b-a3b")
        ac = AlphaEntropyCurve(True, "scalar", scalar_alpha=0.80)
        mrc = EmpiricalMRC.from_points([(0.0, 0.0), (0.10, 0.62), (0.25, 0.80), (1.0, 1.0)])
        w4p = {"guard_enabled": True, "admit_margin": 1.0, "ghost_margin": 0.5, "reset_mult": 8}

        ev_ub8 = evaluate_candidate_theta(
            silicon=smod, raw_silicon=sil, geom=geom, placement="hybrid_moe_cache",
            kv_dtype="q8_0", flash_attn=True, moe_cache_mib=1000.0, moe_cache_cpu_share=0.98,
            overlap_mode="serial", w4_profile=w4p, ubatch=8, k_draft=3, h_sem=0.5,
            alpha_curve=ac, mrc=mrc, delta_h_w4=0.0, vram_budget_mib=3772.0,
            host_usable_cap_mib=27000.0, runtime_overhead_mib=340.0,
        )
        ev_ub16 = evaluate_candidate_theta(
            silicon=smod, raw_silicon=sil, geom=geom, placement="hybrid_moe_cache",
            kv_dtype="q8_0", flash_attn=True, moe_cache_mib=1000.0, moe_cache_cpu_share=0.98,
            overlap_mode="serial", w4_profile=w4p, ubatch=16, k_draft=3, h_sem=0.5,
            alpha_curve=ac, mrc=mrc, delta_h_w4=0.0, vram_budget_mib=3772.0,
            host_usable_cap_mib=27000.0, runtime_overhead_mib=340.0,
        )
        self.assertEqual(ev_ub8["t_copy_wgt_ms"], 0.0)
        self.assertGreater(ev_ub16["t_copy_wgt_ms"], 50.0)
        self.assertEqual(ev_ub16["h_eff"], 0.0)
        self.assertGreater(ev_ub16["t_verify_ms"], ev_ub8["t_verify_ms"])
        plan = solve_coupled_optimum(silicon_path=sil, workload_preset="qwen36-35b-a3b")
        self.assertLessEqual(plan["stage1_static_config"]["ubatch"], 8)


if __name__ == "__main__":
    unittest.main()
