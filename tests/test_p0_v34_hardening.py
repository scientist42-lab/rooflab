"""Regression tests for P0 #1-#3 system-model & statistical hardening.

Covers:
  - P0 #1: Exact llama.cpp QUANT_KERNEL_SPECS (QI4_0=4, MMVQ 128t / sm_75 64t,
    MMQ 256t, unaligned get_int_b2 for Q4_0/Q6_K), sm_86 RTX 3090 architecture
    registration & SiliconModel routing, and consistent gamma routing-correlation
    sign between spec_control.py, dag_solver.py, and vn_framework.py.
  - P0 #2: Live wiring of quant_type, use_instruction_roofline, layer_dims,
    apply_tail_wave, and free_vram_mib across diagnose.py, optimize.py, and cli.py.
  - P0 #3: Lan-DeMets O'Brien-Fleming sequential alpha spending in
    adaptive_ab_decision & adaptive_stop_decision (Monte Carlo FWER <= 0.05),
    Ljung-Box + Newey-West HAC SE adjustment in analyze_paired_ab, and
    holdout_eval.py rel_sigma_default == 0.025 calibration power.
"""

from __future__ import annotations

import contextlib
import copy
import inspect
import io
import json
import math
import random
import statistics
import struct
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

from rooflab.cli import main as cli_main
from rooflab.dag_solver import (
    SiliconModel,
    _resolve_roofline_arch,
    cc_logged_bytes_dedup,
    gpu_mem_attainment_details,
)
from rooflab.diagnose import diagnose_session
from rooflab.holdout_eval import evaluate_frozen_holdout
from rooflab.instruction_roofline import (
    GPU_ARCH_SPECS,
    QUANT_KERNEL_SPECS,
    MatrixShapeSpec,
    compute_mmvq_launch_geometry,
    predict_instruction_roofline,
)
from rooflab.optimize import read_gguf_model_geometry, solve_coupled_optimum
from rooflab.spec_control import (
    expected_unique_experts_cc,
    make_moe_verify_cost_fn,
)
from rooflab.stats_gate import (
    adaptive_ab_decision,
    adaptive_stop_decision,
    analyze_paired_ab,
    newey_west_hac_sem,
    obrien_fleming_alpha_spend,
    obrien_fleming_step_alpha,
    student_t_sf_two_sided,
    t_critical,
)
from rooflab.vn_framework import VN_PROFILES, WorkloadSpec


def _build_minimal_silicon_json(
    *,
    profile_id: str = "rtx-3090-test",
    gpu_name: str = "NVIDIA GeForce RTX 3090",
    arch: str = "sm_86",
    cc_major: int = 8,
    sm_count: int = 82,
    l2_bytes: int = 6_291_456,
    bw_gpu_gbps: float = 850.0,
    vram_total_mib: int = 24576,
) -> dict:
    base = json.loads((REPO_ROOT / "profiles" / "colab_l4_v2.json").read_text(encoding="utf-8"))
    prof = copy.deepcopy(base)
    prof["profile_id"] = profile_id
    prof["gpu_device"]["name"] = gpu_name
    prof["gpu_device"]["arch"] = arch
    prof["gpu_device"]["cc_major"] = cc_major
    prof["gpu_device"]["sm_count"] = sm_count
    prof["gpu_device"]["l2_cache_bytes"] = l2_bytes
    prof["gpu_device"]["vram_total_mib"] = vram_total_mib
    if isinstance(prof.get("derived", {}).get("gpu_mem"), dict):
        prof["derived"]["gpu_mem"]["bw_gpu_gbps"] = bw_gpu_gbps
    return prof


def _write_synthetic_prof2_trace(path: Path, n_evals: int = 5) -> None:
    rows = []
    t = 1000.0
    for tok in range(n_evals):
        for layer in range(12):
            rows.append({
                "op_idx": layer,
                "token_idx": tok,
                "layer_id": layer,
                "split_id": 0,
                "backend": "CUDA0",
                "op_type": "MUL_MAT",
                "op_name": f"ffn_gate-{layer}",
                "host_start_us": t,
                "host_end_us": t + 50.0,
                "gpu_start_us": t,
                "gpu_end_us": t + 400.0,
                "bytes_read": 32_000_000,
                "bytes_written": 1_000_000,
            })
            t += 405.0
        t += 500.0
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _write_synthetic_gguf(path: Path, *, quant_tid: int = 2, n_layers: int = 2) -> None:
    """Write a minimal valid GGUF v3 file with 2D dense Q4_0/Q4_K weight tensors."""
    def _w_str(buf: bytearray, s: str) -> None:
        b = s.encode("utf-8")
        buf += struct.pack("<Q", len(b)) + b

    kvs = [
        ("general.architecture", 8, "gemma4"),
        ("general.name", 8, "synthetic-dense-test"),
        ("gemma4.block_count", 4, n_layers),
        ("gemma4.embedding_length", 4, 1536),
        ("gemma4.attention.head_count_kv", 4, 4),
        ("gemma4.attention.key_length", 4, 128),
        ("gemma4.context_length", 4, 8192),
    ]
    tensors = []
    for il in range(n_layers):
        tensors.append((f"blk.{il}.attn_q.weight", (1536, 1536), quant_tid))
        tensors.append((f"blk.{il}.ffn_gate.weight", (1536, 12288), quant_tid))
        tensors.append((f"blk.{il}.ffn_down.weight", (12288, 1536), quant_tid))

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for k, vt, v in kvs:
        _w_str(buf, k)
        buf += struct.pack("<I", vt)
        if vt == 8:
            _w_str(buf, str(v))
        else:
            buf += struct.pack("<I", int(v))
    offset = 0
    for name, dims, tid in tensors:
        _w_str(buf, name)
        buf += struct.pack("<I", len(dims))
        buf += struct.pack("<" + "Q" * len(dims), *dims)
        buf += struct.pack("<IQ", tid, offset)
        offset += 64
    path.write_bytes(bytes(buf))


class TestP0SystemModelPhysicsFixes(unittest.TestCase):
    def test_quant_kernel_specs_match_llama_cpp_ground_truth(self) -> None:
        # 1. Q4_0 QI4_0 = 4 (block_q4_0 has 16B qs / 4B int = 4 ints)
        self.assertEqual(QUANT_KERNEL_SPECS["Q4_0"].mmvq_qi, 4)
        # 2. MMVQ launches 128 threads/block (4 warps) across FP32/Q8_0/Q4_0/Q4_K/Q6_K
        for q in ("FP32", "Q8_0", "Q4_0", "Q4_K", "Q6_K"):
            self.assertEqual(QUANT_KERNEL_SPECS[q].mmvq_threads_per_block, 128)
        # 3. MMQ launches 256 threads/block (8 warps) for Q4_0/Q4_K/Q6_K
        for q in ("Q4_0", "Q4_K", "Q6_K"):
            self.assertEqual(QUANT_KERNEL_SPECS[q].mmq_threads_per_block, 256)
        # 4. Q4_0 (18B), Q6_K (210B), Q8_0 (34B) use unaligned get_int_b2 (aligned_loader=False)
        self.assertFalse(QUANT_KERNEL_SPECS["Q4_0"].mmq_aligned_loader)
        self.assertFalse(QUANT_KERNEL_SPECS["Q6_K"].mmq_aligned_loader)
        self.assertFalse(QUANT_KERNEL_SPECS["Q8_0"].mmq_aligned_loader)
        self.assertTrue(QUANT_KERNEL_SPECS["Q4_K"].mmq_aligned_loader)
        self.assertTrue(QUANT_KERNEL_SPECS["FP32"].mmq_aligned_loader)

        # Turing sm_75 special-case uses 64 threads (2 warps) for Q4_K / Q6_K MMVQ
        _, nwarps_t4_q4k, _, _ = compute_mmvq_launch_geometry("sm_75", "Q4_K", 2048, 4096, batch_size=1)
        _, nwarps_t4_q40, _, _ = compute_mmvq_launch_geometry("sm_75", "Q4_0", 2048, 4096, batch_size=1)
        self.assertEqual(nwarps_t4_q4k * 32, 64)
        self.assertEqual(nwarps_t4_q40 * 32, 128)
        ir_t4_q4k = predict_instruction_roofline("sm_75", "Q4_K", batch_size=1)
        self.assertGreater(ir_t4_q4k.eta_pred, 0.5)

    def test_sm86_rtx3090_architecture_and_routing(self) -> None:
        self.assertIn("sm_86", GPU_ARCH_SPECS)
        spec = GPU_ARCH_SPECS["sm_86"]
        self.assertEqual(spec.sm_count, 82)
        self.assertAlmostEqual(spec.bw_peak_gbps, 936.0, places=1)
        self.assertEqual(spec.l2_bytes, 6 * 1024 * 1024)

        # sm_86 must be distinct from sm_89 (RTX 3090 has 3.1x higher BW/SM than L4)
        ir_86 = predict_instruction_roofline("sm_86", "Q4_K", batch_size=1)
        ir_89 = predict_instruction_roofline("sm_89", "Q4_K", batch_size=1)
        self.assertEqual(ir_86.arch, "sm_86")
        # Measured GA102 256 MiB DRAM latency (275.9 ns) yields W_min ~ 39.37 warps/SM
        # (no spurious <1.0 occupancy penalty on 40-warp kernels, still >2x L4 sm_89).
        self.assertGreater(ir_86.w_min_latency_hiding, 35.0)
        self.assertLess(ir_86.w_min_latency_hiding, 45.0)
        self.assertGreater(ir_86.w_min_latency_hiding, 2.0 * ir_89.w_min_latency_hiding)

        # SiliconModel.from_vn_profile(VN_PROFILES["rtx-3090-discrete"]) resolves sm_86, NOT sm_89
        sil_3090 = SiliconModel.from_vn_profile(VN_PROFILES["rtx-3090-discrete"])
        self.assertEqual(sil_3090.gpu_cc_major, 8)
        self.assertEqual(_resolve_roofline_arch(sil_3090), "sm_86")

        # SiliconModel from RTX 3090 silicon JSON (both explicit sm_86 and generic arch tag) resolves sm_86
        sil_json = SiliconModel.from_silicon_json(_build_minimal_silicon_json(arch="sm_86"))
        self.assertEqual(_resolve_roofline_arch(sil_json), "sm_86")
        sil_json_generic = SiliconModel.from_silicon_json(_build_minimal_silicon_json(arch="cuda_ampere"))
        self.assertEqual(_resolve_roofline_arch(sil_json_generic), "sm_86")
        det = gpu_mem_attainment_details(sil_json, 1, 300, quant_type="Q4_K", use_instruction_roofline=True)
        self.assertEqual(det["arch"], "sm_86")

    def test_gamma_routing_correlation_sign_consistency(self) -> None:
        # gamma=0.0 -> independent uniform coupon collector U_unif
        # gamma=1.0 -> fully correlated (all tokens pick same k_active experts)
        e_cnt, k_act, b_ver = 128, 8, 8
        u_unif = e_cnt * (1.0 - (1.0 - k_act / float(e_cnt)) ** b_ver)
        self.assertAlmostEqual(expected_unique_experts_cc(e_cnt, k_act, b_ver, gamma=0.0), u_unif, places=6)
        self.assertAlmostEqual(expected_unique_experts_cc(e_cnt, k_act, b_ver, gamma=1.0), float(k_act), places=6)

        # Higher correlation gamma MUST yield FEWER unique experts (monotonically decreasing)
        e_low = expected_unique_experts_cc(e_cnt, k_act, b_ver, gamma=0.20)
        e_mid = expected_unique_experts_cc(e_cnt, k_act, b_ver, gamma=0.31)
        e_hi = expected_unique_experts_cc(e_cnt, k_act, b_ver, gamma=0.60)
        self.assertGreater(e_low, e_mid)
        self.assertGreater(e_mid, e_hi)

        # Exact algebraic agreement with dag_solver.cc_logged_bytes_dedup(gamma=0.31)
        logged = min(e_cnt, b_ver * k_act)
        expected_ratio = e_mid / float(logged)
        dedup_ratio, _comp_mult = cc_logged_bytes_dedup(b_ver, expert_count=e_cnt, experts_active=k_act, gamma=0.31)
        self.assertAlmostEqual(dedup_ratio, expected_ratio, places=6)

        # vn_framework.WorkloadSpec default matches canonical gamma = 0.31
        wl = WorkloadSpec(
            model_name="test-moe", architecture="qwen35moe",
            total_weight_mib=20000.0, shared_weight_mib=2000.0, expert_weight_mib=18000.0,
            expert_count=128, experts_active=8,
        )
        self.assertAlmostEqual(wl.routing_correlation_gamma, 0.31, places=4)

        # make_moe_verify_cost_fn decreases verify cost as correlation gamma increases
        f_unif = make_moe_verify_cost_fn(
            t_verify_base_ms=10.0, expert_count=128, experts_active=8, expert_time_share=0.7, gamma=0.0
        )
        f_corr = make_moe_verify_cost_fn(
            t_verify_base_ms=10.0, expert_count=128, experts_active=8, expert_time_share=0.7, gamma=0.6
        )
        self.assertLess(f_corr(8), f_unif(8))


class TestP0LiveWiringDiagnoseOptimizeCLI(unittest.TestCase):
    def test_diagnose_wires_instruction_roofline_tail_wave_and_free_vram(self) -> None:
        sil = _build_minimal_silicon_json(
            profile_id="l4-diag-test",
            gpu_name="NVIDIA L4",
            arch="sm_89",
            cc_major=8,
            sm_count=58,
            l2_bytes=48 * 1024 * 1024,
            bw_gpu_gbps=260.0,
        )
        dims = [
            MatrixShapeSpec(
                name="ffn_down",
                rows_m=1536,
                cols_k=12288,
                quant="Q4_0",
                n_bytes=(1536 * 12288 // 32) * 18,
            )
        ] * 4
        with tempfile.TemporaryDirectory() as td:
            tr_path = Path(td) / "trace.jsonl"
            _write_synthetic_prof2_trace(tr_path, n_evals=4)

            base_rep = diagnose_session(silicon_path=sil, trace_path=tr_path, skip_warmup_evals=1)
            gb_base = base_rep["gray_box_residual"]
            self.assertEqual(gb_base["eta_source"], "v31_arch_prior")
            self.assertFalse(gb_base["tail_wave_applied"])
            self.assertFalse(gb_base["graph_cliff_active_any"])

            v34_rep = diagnose_session(
                silicon_path=sil,
                trace_path=tr_path,
                skip_warmup_evals=1,
                quant_type="Q4_0",
                use_instruction_roofline=True,
                layer_dims=dims,
                apply_tail_wave=True,
                health_json_path={"gpu_vram_free_mib": 100.0},
            )
            gb_v34 = v34_rep["gray_box_residual"]
            self.assertIn("instruction_roofline", gb_v34["eta_source"])
            self.assertTrue(gb_v34["tail_wave_applied"])
            self.assertLess(gb_v34["wave_eff_lt"], 1.0)
            self.assertEqual(gb_v34["quant_type"], "Q4_0")
            json.dumps(v34_rep, allow_nan=False)

    def test_optimize_wires_gguf_layer_dims_and_instruction_roofline(self) -> None:
        sil = _build_minimal_silicon_json(
            profile_id="l4-opt-test",
            gpu_name="NVIDIA L4",
            arch="sm_89",
            cc_major=8,
            sm_count=58,
            l2_bytes=48 * 1024 * 1024,
            bw_gpu_gbps=260.0,
            vram_total_mib=24576,
        )
        with tempfile.TemporaryDirectory() as td:
            gguf_path = Path(td) / "dense_q40.gguf"
            _write_synthetic_gguf(gguf_path, quant_tid=2, n_layers=2)
            geom = read_gguf_model_geometry(gguf_path)
            self.assertGreaterEqual(len(geom.layer_dims), 6)

            plan = solve_coupled_optimum(silicon_path=sil, model_path=gguf_path)
            s1 = plan["stage1_static_config"]
            self.assertIn("instruction_roofline", s1["eta_source"])
            self.assertTrue(s1["tail_wave_applied"])
            self.assertLess(s1["wave_eff_lt"], 1.0)
            self.assertEqual(s1["quant_type"], "Q4_0")
            json.dumps(plan, allow_nan=False)

    def test_cli_exposes_v34_flags_across_dag_solve_diagnose_optimize(self) -> None:
        sil = _build_minimal_silicon_json()
        with tempfile.TemporaryDirectory() as td:
            sil_path = Path(td) / "silicon.json"
            tr_path = Path(td) / "trace.jsonl"
            sil_path.write_text(json.dumps(sil), encoding="utf-8")
            _write_synthetic_prof2_trace(tr_path, n_evals=4)

            buf1 = io.StringIO()
            with contextlib.redirect_stdout(buf1):
                rc1 = cli_main([
                    "dag-solve", "--silicon", str(sil_path),
                    "--quant-type", "Q4_0", "--instruction-roofline",
                    "--layer-dims", "1536x12288:Q4_0,12288x1536:Q4_0", "--apply-tail-wave",
                    "--free-vram-mib", "96", "--json",
                ])
            self.assertEqual(rc1, 0)
            d1 = json.loads(buf1.getvalue())
            self.assertIn("instruction_roofline", d1["eta_source"])
            self.assertTrue(d1["tail_wave_applied"])
            self.assertTrue(d1["graph_cliff_active"])

            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = cli_main([
                    "diagnose", "--silicon", str(sil_path), "--trace", str(tr_path),
                    "--skip-warmup-evals", "1", "--quant-type", "Q4_0",
                    "--instruction-roofline", "--layer-dims", "1536x12288:Q4_0",
                    "--apply-tail-wave", "--free-vram-mib", "100", "--json",
                ])
            self.assertEqual(rc2, 0)
            d2 = json.loads(buf2.getvalue())
            self.assertTrue(d2["gray_box_residual"]["tail_wave_applied"])

            buf3 = io.StringIO()
            with contextlib.redirect_stdout(buf3):
                rc3 = cli_main([
                    "optimize", "--silicon", str(sil_path),
                    "--workload", "qwen36-35b-a3b", "--quant-type", "Q4_K",
                    "--layer-dims", "2048x8192:Q4_K", "--desktop-vram-mib", "256", "--json",
                ])
            self.assertEqual(rc3, 0)
            d3 = json.loads(buf3.getvalue())
            self.assertIn("instruction_roofline", d3["stage1_static_config"]["eta_source"])
            self.assertTrue(d3["stage1_static_config"]["tail_wave_applied"])


class TestP0StatisticalHardening(unittest.TestCase):
    def test_obrien_fleming_alpha_spending_controls_null_fwer(self) -> None:
        # Boundary sanity: alpha_spend(1.0) == alpha, monotone increasing, exact t_critical inversion
        self.assertAlmostEqual(obrien_fleming_alpha_spend(1.0, 0.05), 0.05, places=8)
        self.assertLess(obrien_fleming_alpha_spend(3.0 / 7.0, 0.05), 0.005)
        a_step = obrien_fleming_step_alpha(3, 7, 0, alpha=0.05)
        tc = t_critical(2, a_step)
        self.assertAlmostEqual(student_t_sf_two_sided(tc, 2), a_step, places=8)

        # Deterministic Monte Carlo H0 FWER check across 3->5->7 (must be <= 0.05)
        rng = random.Random(2026)
        n_trials = 4000
        draws = [[rng.gauss(0.0, 1.0) for _ in range(10)] for _ in range(n_trials)]

        # 3->5->7 schedule
        t_crits_357 = {
            3: t_critical(2, obrien_fleming_step_alpha(3, 7, 0, alpha=0.05)),
            5: t_critical(4, obrien_fleming_step_alpha(5, 7, 3, alpha=0.05)),
            7: t_critical(6, obrien_fleming_step_alpha(7, 7, 5, alpha=0.05)),
        }
        fp_357 = 0
        for row in draws:
            for k in (3, 5, 7):
                sub = row[:k]
                se = statistics.stdev(sub) / math.sqrt(k)
                if se > 0.0 and abs(statistics.fmean(sub)) > t_crits_357[k] * se:
                    fp_357 += 1
                    break
        fwer_357 = fp_357 / float(n_trials)
        self.assertLessEqual(fwer_357, 0.055)
        self.assertGreater(fwer_357, 0.020)

        # Every-pair 3..10 schedule (adaptive_stop_decision)
        t_crits_310 = {
            k: t_critical(k - 1, obrien_fleming_step_alpha(k, 10, 0 if k == 3 else k - 1, alpha=0.05))
            for k in range(3, 11)
        }
        fp_310 = 0
        for row in draws:
            for k in range(3, 11):
                sub = row[:k]
                se = statistics.stdev(sub) / math.sqrt(k)
                if se > 0.0 and abs(statistics.fmean(sub)) > t_crits_310[k] * se:
                    fp_310 += 1
                    break
        fwer_310 = fp_310 / float(n_trials)
        self.assertLessEqual(fwer_310, 0.050)

        # Verify adaptive_stop_decision exposes OBF metadata and refuses premature peeking
        off = [100.0, 100.0, 100.0]
        on = [102.0, 102.5, 101.6]  # mean +2.03%, t ~ 7.8 (would wrongly STOP_WIN unadjusted!)
        dec = adaptive_stop_decision(off, on, min_pairs=3, max_pairs=10, target_stdrel_pct=0.5)
        self.assertEqual(dec["alpha_spending"], "obf")
        self.assertEqual(dec["action"], "CONTINUE_NEXT_PAIR")
        self.assertLess(dec["look_alpha"], 0.001)

    def test_newey_west_hac_widens_se_on_positive_autocorrelation(self) -> None:
        # Positively autocorrelated deltas (slowly drifting around +1.0%)
        off_ac = [100.0] * 10
        deltas_ac = [0.2, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 1.8]
        on_ac = [o * (1.0 + d / 100.0) for o, d in zip(off_ac, deltas_ac)]
        st_ac = analyze_paired_ab(off_ac, on_ac)
        self.assertTrue(st_ac.autocorrelation["hac_applied"])
        self.assertGreater(st_ac.autocorrelation["rho_1"], 0.5)
        self.assertGreater(st_ac.autocorrelation["hac_inflation_factor"], 1.5)
        self.assertGreater(st_ac.sem_delta_pct, st_ac.autocorrelation["sem_iid_pct"])

        # Negatively autocorrelated (alternating) deltas -> HAC NOT applied, exact i.i.d. SEM
        deltas_alt = [1.5, 0.5, 1.5, 0.5, 1.5, 0.5]
        hac_alt = newey_west_hac_sem(deltas_alt)
        self.assertFalse(hac_alt["hac_applied"])
        self.assertAlmostEqual(hac_alt["sem_eff_pct"], hac_alt["sem_iid_pct"], places=9)

    def test_holdout_eval_default_rel_sigma_is_0p025(self) -> None:
        # 8% systematic bias across 6 configs MUST be caught by default rel_sigma=0.025
        # (previously masked when rel_sigma_default was 0.10!)
        records_biased = [
            {
                "record_id": f"cfg_{i}",
                "hardware": "orion-p52",
                "model": f"m_{i}",
                "quant": "Q4_K",
                "batch_size": 1,
                "predicted_ms": 100.0,
                "observed_ms": 108.0,
            }
            for i in range(6)
        ]
        sig = inspect.signature(evaluate_frozen_holdout)
        self.assertAlmostEqual(sig.parameters["rel_sigma_default"].default, 0.025, places=6)
        rep_biased = evaluate_frozen_holdout(records_biased)
        self.assertFalse(rep_biased["nis_95_pass"])
        self.assertGreater(rep_biased["z_wh"], 1.96)

        # Calibrated ~1.5% noise still passes cleanly under rel_sigma_default=0.025
        records_cal = [
            {
                "record_id": f"cfg_{i}",
                "hardware": "orion-p52",
                "model": f"m_{i}",
                "quant": "Q4_K",
                "batch_size": 1,
                "predicted_ms": 100.0,
                "observed_ms": 100.0 + (1.5 if i % 2 == 0 else -1.5),
            }
            for i in range(6)
        ]
        rep_cal = evaluate_frozen_holdout(records_cal)
        self.assertTrue(rep_cal["nis_95_pass"])
        self.assertLessEqual(rep_cal["z_wh"], 1.96)


if __name__ == "__main__":
    unittest.main()
