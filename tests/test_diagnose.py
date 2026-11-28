"""Deterministic unit tests for `orion-opt-lab diagnose` (16 tests, pure CPU)."""

from __future__ import annotations

import contextlib
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path
from typing import Any

from orion_opt_lab.cli import main as cli_main
from orion_opt_lab.dag_solver import SiliconModel, predict_hybrid_step
from orion_opt_lab.hw_probe import fit_silicon_parameters
from orion_opt_lab.diagnose import (
    MECE_KEYS,
    _chi2_crit_per_df,
    _extract_bw_ci_half,
    _parse_proc_stat_total_and_steal,
    decompose_eval_mece,
    decompose_l4_inter_eval_gap,
    diagnose_report_to_ascii,
    diagnose_session,
    evaluate_l0_health,
    is_moe_cpu_split,
    parse_host_gap_log,
    parse_mct1_trace,
    parse_moe_cache_log,
    parse_prof2_trace,
    parse_prometheus_metrics,
    sample_live_host_health,
    wilson_hilferty_z,
)
from tests.test_hw_probe import _make_synthetic_silicon_profile


def _make_p52_silicon() -> dict[str, Any]:
    prof = _make_synthetic_silicon_profile(
        gpu_name="Quadro P1000",
        gpu_arch="sm_61",
        vram_bw_gbps=82.39,
        host_bw_gbps=36.71,
        pcie_alpha_us=8.2,
        pcie_h2d_gbps=12.95,
        pcie_d2h_gbps=13.03,
        shared_tdp=False,
    )
    prof["schema_version"] = "2.0.0"
    prof["derived"] = fit_silicon_parameters(prof)
    prof["derived"]["cpu"]["loaded_latency"] = {"ok": True, "b_knee_20pct_gbps": 27.8, "b_sat_gbps": 36.7}
    prof["derived"]["pcie"]["active_link_speed_gts"] = 8.0
    prof["derived"]["pcie"]["max_link_speed_gts"] = 8.0
    prof["derived"]["gpu_control"]["clock_align_bound_ns"] = 629.0
    prof["derived"]["overlap_tensor"] = {
        "ok": True,
        "e_mem_cpu_gpu": 0.968,
        "s_ret_cpu_gpu": 1.936,
        "k_cpu_gpu": 0.936,
        "k_gpu_cpu": 0.9998,
        "memory_pools_independent": True,
    }
    return prof


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


def _write_mct1_shift_trace(path: Path) -> Path:
    """Create a synthetic binary MCT1 trace with a sharp domain shift (EN -> DE)."""
    buf = bytearray()
    buf.extend(b"MCT1")
    buf.extend(struct.pack("<III", 4, 4, 1))  # n_layer=4, n_expert_used=4, n_group=1
    buf.extend(struct.pack("<III", 0, 64, 4))  # dev=0, n_expert=64, g_n_layers=4
    buf.extend(struct.pack("<4I", 0, 1, 2, 3))
    buf.extend(struct.pack("<dd", 1.0, 1.0))
    buf.extend(struct.pack("<QQQ", 4 * 64 * 4_500_000, 4 * 64 * 4_500_000, 256))
    buf.extend(struct.pack("<I", 3))
    buf.extend(struct.pack("<3Q", 1_500_000, 1_500_000, 1_500_000))
    # Phase 1: hot experts 0..11 + cold one-hit wonders; Phase 2: shift to 20..31
    for step in range(40):
        il = step % 4
        ids = [0, 1, 2, 40 + (step % 20)] if step < 20 else [20, 21, 22, 40 + (step % 20)]
        buf.extend(struct.pack("<iii", il, len(ids), len(ids)))
        buf.extend(struct.pack(f"<{len(ids)}i", *ids))
    path.write_bytes(bytes(buf))
    return path


class TestDiagnoseEngine(unittest.TestCase):
    def test_mece_conservation_exact_zero_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sil = _make_p52_silicon()
            recs: list[dict[str, Any]] = []
            t = 1000.0
            for tok in range(5):
                # Target eval
                recs.append({
                    "op_idx": 0, "op_name": "attn_qkv-0", "op_type": "MUL_MAT", "backend": "CUDA0",
                    "host_start_us": t, "host_end_us": t + 100.0,
                    "gpu_start_us": t, "gpu_end_us": t + 1000.0,
                    "bytes_read": 40_000_000, "bytes_written": 65536, "layer_id": 0, "token_idx": tok, "split_id": 0,
                })
                recs.append({
                    "record_type": "meta", "phase": "copy_wgt",
                    "host_start_us": t + 1000.0, "host_end_us": t + 1400.0, "split_id": 1, "token_idx": tok,
                })
                recs.append({
                    "record_type": "meta", "phase": "copy_inp",
                    "host_start_us": t + 1400.0, "host_end_us": t + 1650.0, "split_id": 1, "token_idx": tok,
                })
                recs.append({
                    "op_idx": 1, "op_name": "cpu_split_1:ffn_moe_gate-0", "op_type": "CPU_SPLIT", "backend": "CPU",
                    "host_start_us": t + 1700.0, "host_end_us": t + 5700.0,
                    "bytes_read": 120_000_000, "bytes_written": 32768, "layer_id": 0, "token_idx": tok, "split_id": 1,
                })
                recs.append({
                    "op_idx": 2, "op_name": "moe_dma_upload-0", "op_type": "DMA_H2D_MOE", "backend": "DMA",
                    "host_start_us": t + 5700.0, "host_end_us": t + 6000.0,
                    "gpu_start_us": t + 5700.0, "gpu_end_us": t + 6000.0,
                    "bytes_read": 4_000_000, "bytes_written": 4_000_000, "layer_id": 0, "token_idx": tok, "split_id": 1,
                })
                recs.append({
                    "op_idx": 3, "op_name": "cpu_split_2:zero_skip", "op_type": "CPU_SPLIT_ZERO_SKIP", "backend": "CPU",
                    "host_start_us": t + 6010.0, "host_end_us": t + 6020.0,
                    "bytes_read": 0, "bytes_written": 0, "layer_id": 1, "token_idx": tok, "split_id": 2,
                })
                recs.append({
                    "op_idx": 4, "op_name": "cpu_non_moe_embed", "op_type": "CPU_SPLIT", "backend": "CPU",
                    "host_start_us": t + 6050.0, "host_end_us": t + 6250.0,
                    "bytes_read": 65536, "bytes_written": 16384, "layer_id": -1, "token_idx": tok, "split_id": 3,
                })
                recs.append({
                    "record_type": "meta", "phase": "prev_sync",
                    "host_start_us": t + 6250.0, "host_end_us": t + 6350.0, "split_id": 4, "token_idx": tok,
                })
                for lid in range(1, 10):
                    recs.append({
                        "op_idx": 10 + lid, "op_name": f"attn_out-{lid}", "op_type": "MUL_MAT", "backend": "CUDA0",
                        "host_start_us": t + 6350.0 + lid * 50.0, "host_end_us": t + 6390.0 + lid * 50.0,
                        "gpu_start_us": t + 6350.0 + lid * 50.0, "gpu_end_us": t + 6395.0 + lid * 50.0,
                        "bytes_read": 2_000_000, "bytes_written": 16384, "layer_id": lid, "token_idx": tok, "split_id": 4,
                    })
                # Interleaved draft eval (1 layer, short)
                dt0 = t + 7200.0
                recs.append({
                    "op_idx": 0, "op_name": "draft_attn-0", "op_type": "MUL_MAT", "backend": "CUDA0",
                    "host_start_us": dt0, "host_end_us": dt0 + 300.0,
                    "gpu_start_us": dt0, "gpu_end_us": dt0 + 300.0,
                    "bytes_read": 8_000_000, "bytes_written": 16384, "layer_id": 0, "token_idx": 100 + tok, "split_id": 0,
                })
                t += 8200.0

            tr_p = _write_jsonl(root / "trace.jsonl", recs)
            rep = diagnose_session(silicon_path=sil, trace_path=tr_p, skip_warmup_evals=1)
            wf = rep["mece_waterfall"]
            self.assertLess(wf["mece_conservation_err_us"], 1e-6)
            for k in MECE_KEYS:
                self.assertGreaterEqual(wf["buckets_us"][k], 0.0)
            pct_sum = sum(wf["pct_of_total"].values())
            self.assertAlmostEqual(pct_sum, 100.0, delta=0.1)
            self.assertGreater(wf["sub_buckets_ms_per_eval"]["L4_inter_eval_gap"], 0.0)
            self.assertGreater(wf["sub_buckets_ms_per_eval"]["L4_traced_draft"], 0.0)
            self.assertGreater(wf["sub_buckets_ms_per_eval"]["L3_copy_wgt"], 0.0)
            self.assertGreater(wf["sub_buckets_ms_per_eval"]["L3_dma_refill_crit"], 0.0)

    def test_l4_spec_loss_triggers_and_suppresses_l1(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sil = _make_p52_silicon()
            recs = []
            t = 0.0
            for tok in range(4):
                # Slow L1 GPU kernel (eta < 0.5) so L1 lever exists and must be suppressed!
                recs.append({
                    "op_idx": 0, "op_name": "slow_attn-0", "op_type": "MUL_MAT", "backend": "CUDA0",
                    "host_start_us": t, "host_end_us": t + 100.0,
                    "gpu_start_us": t, "gpu_end_us": t + 12000.0,
                    "bytes_read": 150_000_000, "bytes_written": 32768, "layer_id": 0, "token_idx": tok,
                })
                t += 12500.0
            tr_p = _write_jsonl(root / "t.jsonl", recs)
            prom_p = root / "metrics.prom"
            prom_p.write_text(
                "\n".join([
                    "llamacpp:spec_decode_num_draft_tokens_total 500",
                    "llamacpp:spec_decode_num_accepted_tokens_total 125",
                    "llamacpp:spec_decode_num_drafts_total 100",
                ]) + "\n",
                encoding="utf-8",
            )
            rep = diagnose_session(
                silicon_path=sil, trace_path=tr_p, metrics_src=prom_p, skip_warmup_evals=1,
                expert_count_hint=256, experts_active_hint=8,
            )
            self.assertEqual(rep["primary_verdict"], "L4_CONTROL_BOUND")
            self.assertTrue(rep["layers"]["L4"]["triggered"])
            self.assertIn(rep["layers"]["L4"]["optimal_k"], (0, 1))
            self.assertTrue(rep["l1_suppressed"])
            self.assertTrue(any(lv["layer"] == "L1" for lv in rep["suppressed_levers"]))
            self.assertFalse(any(lv["layer"] == "L1" for lv in rep["top_levers"]))

    def test_l3_moe_miss_and_copy_wgt_dominance(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sil = _make_p52_silicon()
            mct_p = _write_mct1_shift_trace(root / "shift.mct1")
            parsed_mct = parse_mct1_trace(mct_p)
            self.assertGreater(len(parsed_mct["trace"]), 50)

            recs = []
            t = 0.0
            for tok in range(4):
                recs.append({
                    "op_idx": 0, "op_name": "attn-0", "op_type": "MUL_MAT", "backend": "CUDA0",
                    "host_start_us": t, "host_end_us": t + 50.0,
                    "gpu_start_us": t, "gpu_end_us": t + 1000.0,
                    "bytes_read": 75_000_000, "bytes_written": 32768, "layer_id": 0, "token_idx": tok,
                })
                recs.append({
                    "record_type": "meta", "phase": "copy_wgt",
                    "host_start_us": t + 1000.0, "host_end_us": t + 9000.0, "split_id": 1, "token_idx": tok,
                })
                recs.append({
                    "op_idx": 1, "op_name": "cpu_split_1:ffn_moe_gate-0", "op_type": "CPU_SPLIT", "backend": "CPU",
                    "host_start_us": t + 9000.0, "host_end_us": t + 29000.0,
                    "bytes_read": 700_000_000, "bytes_written": 32768, "layer_id": 0, "token_idx": tok,
                })
                t += 29100.0
            tr_p = _write_jsonl(root / "l3.jsonl", recs)
            rep = diagnose_session(
                silicon_path=sil, trace_path=tr_p, mct1_path=mct_p, moe_slots=12, skip_warmup_evals=1,
            )
            self.assertEqual(rep["primary_verdict"], "L3_CACHE_WORKING_SET_BOUND")
            self.assertTrue(rep["layers"]["L3"]["triggered"])
            self.assertGreater(rep["layers"]["L3"]["r_min_eff"], 1.0)
            self.assertIsNotNone(rep["layers"]["L3"]["mct1_replay"])
            self.assertTrue(rep["l1_suppressed"])

    def test_l2_shared_expert_overlap_and_copy_inp_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sil = _make_p52_silicon()
            recs = []
            t = 0.0
            for tok in range(4):
                cur = t
                for lid in range(6):
                    # Serialized GPU shared expert before CPU MoE split
                    recs.append({
                        "op_idx": lid * 3, "op_name": f"ffn_shexp-{lid}", "op_type": "MUL_MAT", "backend": "CUDA0",
                        "host_start_us": cur, "host_end_us": cur + 50.0,
                        "gpu_start_us": cur, "gpu_end_us": cur + 700.0,
                        "bytes_read": 50_000_000, "bytes_written": 32768, "layer_id": lid, "token_idx": tok, "split_id": lid * 2,
                    })
                    recs.append({
                        "record_type": "meta", "phase": "copy_inp",
                        "host_start_us": cur + 700.0, "host_end_us": cur + 1150.0, "split_id": lid * 2 + 1, "token_idx": tok,
                    })
                    recs.append({
                        "op_idx": lid * 3 + 1, "op_name": f"cpu_split_{lid}:ffn_moe_gate-{lid}", "op_type": "CPU_SPLIT", "backend": "CPU",
                        "host_start_us": cur + 1150.0, "host_end_us": cur + 2050.0,
                        "bytes_read": 32_000_000, "bytes_written": 32768, "layer_id": lid, "token_idx": tok, "split_id": lid * 2 + 1,
                    })
                    cur += 2060.0
                t = cur + 100.0
            tr_p = _write_jsonl(root / "l2.jsonl", recs)
            rep = diagnose_session(silicon_path=sil, trace_path=tr_p, skip_warmup_evals=1)
            self.assertEqual(rep["primary_verdict"], "L2_DAG_OVERLAP_SYNC_BOUND")
            self.assertTrue(rep["layers"]["L2"]["triggered"])
            self.assertGreater(rep["layers"]["L2"]["shared_expert_overlap_gain_ms"], 3.0)
            lever_ids = [lv["lever_id"] for lv in rep["top_levers"]]
            self.assertIn("l2_shared_expert_overlap", lever_ids)
            self.assertIn("l2_eliminate_copy_inp", lever_ids)

    def test_l2_imc_contention_no_double_counting(self) -> None:
        sil = _make_p52_silicon()
        smod = SiliconModel.from_silicon_json(sil)
        # Concurrent CPU_SPLIT (0..10000 us) and DMA_H2D_MOE (2000..7000 us -> 5000 us overlap)
        evs_raw = [
            {
                "op_idx": 0, "op_name": "cpu_split_1:ffn_moe_gate-0", "op_type": "CPU_SPLIT", "backend": "CPU",
                "host_start_us": 0.0, "host_end_us": 10000.0,
                "bytes_read": 250_000_000, "bytes_written": 32768, "layer_id": 0, "token_idx": 0,
            },
            {
                "op_idx": 1, "op_name": "moe_dma_upload-0", "op_type": "DMA_H2D_MOE", "backend": "DMA",
                "host_start_us": 2000.0, "host_end_us": 7000.0,
                "gpu_start_us": 2000.0, "gpu_end_us": 7000.0,
                "bytes_read": 50_000_000, "bytes_written": 50_000_000, "layer_id": 0, "token_idx": 0,
            },
        ]
        with tempfile.TemporaryDirectory() as td:
            tr_p = _write_jsonl(Path(td) / "imc.jsonl", evs_raw)
            ev_map, meta_map = parse_prof2_trace(tr_p)
            d = decompose_eval_mece(ev_map[0], meta_map.get(0, ()), smod, sil)
            expected_imc = 5000.0 * (1.0 - smod.k_cpu_dma)
            self.assertAlmostEqual(d["sub_buckets_us"]["L2_imc_bus_cont"], expected_imc, places=2)
            self.assertLess(d["mece_err_us"], 1e-6)
            self.assertAlmostEqual(sum(d["buckets_us"].values()), 10000.0, places=6)

    def test_l1_zero_slack_causal_filter_and_activation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sil = _make_p52_silicon()
            recs = []
            t = 0.0
            for tok in range(4):
                # Slow zero-slack GPU op: 100 MB at 82.39 GB/s -> roof=1213.7 us, obs=2890 us (eta=0.42)
                recs.append({
                    "op_idx": 0, "op_name": "slow_crit_gemv-0", "op_type": "MUL_MAT", "backend": "CUDA0",
                    "host_start_us": t, "host_end_us": t + 100.0,
                    "gpu_start_us": t, "gpu_end_us": t + 2890.0,
                    "bytes_read": 100_000_000, "bytes_written": 32768, "layer_id": 0, "token_idx": tok,
                })
                # Slow OFF-critical-path concurrent op (positive slack, fully hidden inside op 0)
                recs.append({
                    "op_idx": 1, "op_name": "hidden_slack_op-0", "op_type": "MUL_MAT", "backend": "CPU",
                    "host_start_us": t + 100.0, "host_end_us": t + 2000.0,
                    "bytes_read": 500_000, "bytes_written": 1024, "layer_id": -1, "token_idx": tok,
                })
                t += 2900.0
            tr_p = _write_jsonl(root / "l1.jsonl", recs)
            rep = diagnose_session(silicon_path=sil, trace_path=tr_p, skip_warmup_evals=1)
            self.assertEqual(rep["primary_verdict"], "L1_KERNEL_ROOFLINE_BOUND")
            self.assertFalse(rep["l1_suppressed"])
            self.assertTrue(rep["layers"]["L1"]["triggered"])
            self.assertGreaterEqual(rep["layers"]["L1"]["off_crit_ops_ignored"], 3)
            knames = [k["op_name"] for k in rep["layers"]["L1"]["top_crit_kernels"]]
            self.assertIn("slow_crit_gemv-L", knames)
            self.assertNotIn("hidden_slack_op-L", knames)

    def test_l0_health_swap_nvml_steal_aspm_gates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sil = _make_p52_silicon()
            recs = [
                {
                    "op_idx": 0, "op_name": "attn-0", "op_type": "MUL_MAT", "backend": "CUDA0",
                    "host_start_us": 0.0, "host_end_us": 100.0,
                    "gpu_start_us": 0.0, "gpu_end_us": 1000.0,
                    "bytes_read": 80_000_000, "bytes_written": 32768, "layer_id": 0, "token_idx": tok,
                }
                for tok in range(3)
            ]
            tr_p = _write_jsonl(root / "h.jsonl", recs)

            # 1) Critical failures: VmSwap, HwThermal 0x40, steal=8%, ASPM 2.5 GT/s
            bad_health = {
                "vm_swap_kb": 1024,
                "nvml_reason_samples": [0x40, 0x40],
                "steal_pct": 8.0,
                "pcie_current_link_speed_gts": 2.5,
                "pcie_max_link_speed_gts": 8.0,
            }
            rep_bad = diagnose_session(
                silicon_path=sil, trace_path=tr_p, health_json_path=bad_health, skip_warmup_evals=0,
            )
            self.assertEqual(rep_bad["primary_verdict"], "L0_HEALTH_CRITICAL")
            self.assertTrue(rep_bad["l1_suppressed"])
            failed = set(rep_bad["layers"]["L0"]["critical_failed_checks"])
            self.assertTrue({"vm_swap", "nvml_throttle", "os_steal_preemption", "pcie_link_aspm"} <= failed)

            # 2) SwPowerCap 0x04 alone MUST stay PASS
            ok_health = {
                "vm_swap_kb": 0,
                "nvml_reason_samples": [0x04, 0x04, 0x04],
                "steal_pct": 0.1,
                "pcie_current_link_speed_gts": 8.0,
                "pcie_max_link_speed_gts": 8.0,
            }
            rep_ok = diagnose_session(
                silicon_path=sil, trace_path=tr_p, health_json_path=ok_health, skip_warmup_evals=0,
            )
            nvml_chk = next(c for c in rep_ok["layers"]["L0"]["checks"] if c["check_id"] == "nvml_throttle")
            self.assertEqual(nvml_chk["status"], "PASS")
            self.assertIn("0x04", nvml_chk["detail"])

            # 3) Real v2 schema: probe2_pcie_bus.pcie_link active Gen1 ASPM downgrade + phases_nvml.both preservation
            sil_v2 = _make_p52_silicon()
            sil_v2["probe2_pcie_bus"]["pcie_link"] = {
                "current_link_speed": "2.5 GT/s PCIe",
                "max_link_speed": "8.0 GT/s PCIe",
                "current_link_width": "16",
                "max_link_width": "16",
                "active_window_sampled": True,
            }
            sil_v2["derived"]["thermal_coupling"]["phases_nvml"] = {
                "both": {
                    "throttle_bitmask_debounced": 0x08,
                    "throttle_bitmask_hex": "0x8",
                    "sw_power_cap_seen": False,
                    "hw_slowdown_debounced": True,
                    "hard_fault_detected": False,
                    "thermal_violation_ns_delta": 0,
                    "sm_clock_cv_pct": 7.5,
                }
            }
            l0_v2 = evaluate_l0_health(sil_v2, None, 10.0)
            pcie_chk = next(c for c in l0_v2["checks"] if c["check_id"] == "pcie_link_aspm")
            nvml_v2_chk = next(c for c in l0_v2["checks"] if c["check_id"] == "nvml_throttle")
            self.assertEqual(pcie_chk["status"], "FAIL")
            self.assertEqual(nvml_v2_chk["status"], "WARN")
            self.assertTrue(nvml_v2_chk["nvml"]["hw_slowdown_debounced"])
            self.assertAlmostEqual(nvml_v2_chk["nvml"]["sm_clock_cv_pct"], 7.5, places=2)

            # 4) Idle (active_window_sampled=False) 2.5 GT/s must NOT false-alarm ASPM FAIL
            sil_v2["probe2_pcie_bus"]["pcie_link"]["active_window_sampled"] = False
            l0_idle = evaluate_l0_health(sil_v2, None, 10.0)
            pcie_idle = next(c for c in l0_idle["checks"] if c["check_id"] == "pcie_link_aspm")
            self.assertEqual(pcie_idle["status"], "PASS")

    def test_gray_box_nis_calibrated_vs_unmodeled_fault(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sil = _make_p52_silicon()
            sil_p = root / "sil.json"
            sil_p.write_text(json.dumps(sil), encoding="utf-8")
            smod = SiliconModel.from_silicon_json(sil)

            # Exact prediction for 160 MB GPU op -> ~1942 us + launch
            pred = predict_hybrid_step(
                smod, gpu_bytes=160_000_000.0, cpu_bytes=0.0, n_gpu_launches=1, use_cuda_graph=False, overlap_gpu_cpu=False,
            )
            t_hat = float(pred["serial_us"])

            # (0) Verify real v2 schema CI extraction (probe1_cpu_imc / probe2_pcie_bus / probe5_gpu_mem_controller.coalesced_bw)
            sil["gpu_device"]["l2_cache_bytes"] = 512 * 1024
            sil["probe1_cpu_imc"]["stream_scaling"][-1]["read_gbps"]["median_ci_lo"] = 35.0
            sil["probe1_cpu_imc"]["stream_scaling"][-1]["read_gbps"]["median_ci_hi"] = 37.0
            sil["probe2_pcie_bus"]["pinned"]["h2d"][-1]["gbps"]["median_ci_lo"] = 12.2
            sil["probe2_pcie_bus"]["pinned"]["h2d"][-1]["gbps"]["median_ci_hi"] = 13.4
            # Add an L2-sized row with huge CI (must be filtered out) + off-chip row with 1.0 GB/s half-width
            sil["probe5_gpu_mem_controller"]["coalesced_bw"] = [
                {"size_bytes": 256 * 1024, "read_gbps": {"median": 180.0, "median_ci_lo": 100.0, "median_ci_hi": 260.0}},
                {"size_bytes": 64 * 1024 * 1024, "read_gbps": {"median": 82.4, "median_ci_lo": 81.4, "median_ci_hi": 83.4}},
            ]
            d_gpu, d_cpu, d_beta, _ = _extract_bw_ci_half(sil)
            self.assertAlmostEqual(d_gpu, 1.0, places=3)
            self.assertAlmostEqual(d_cpu, 1.0, places=3)
            self.assertAlmostEqual(d_beta, 0.6, places=3)

            # (a) Calibrated trace matching predict_hybrid_step within 2%
            cal_recs = []
            t = 0.0
            for tok in range(6):
                dur = t_hat * (1.01 + 0.005 * (tok % 2))
                cal_recs.append({
                    "op_idx": 0, "op_name": "dense-0", "op_type": "MUL_MAT", "backend": "CUDA0",
                    "host_start_us": t, "host_end_us": t + 50.0,
                    "gpu_start_us": t, "gpu_end_us": t + dur,
                    "bytes_read": 160_000_000, "bytes_written": 0, "layer_id": 0, "token_idx": tok,
                })
                t += dur + 20.0
            cal_p = _write_jsonl(root / "cal.jsonl", cal_recs)
            rep_cal = diagnose_session(silicon_path=sil, trace_path=cal_p, skip_warmup_evals=1)
            self.assertEqual(rep_cal["gray_box_residual"]["status"], "CALIBRATED")
            self.assertLess(rep_cal["gray_box_residual"]["mean_nis"], rep_cal["gray_box_residual"]["chi2_95_per_df"])

            # (b) Unmodeled +20 ms copy_wgt stall -> UNMODELED_FAULT + CLI --strict-nis exit code 3
            flt_recs = []
            t = 0.0
            for tok in range(6):
                flt_recs.append({
                    "op_idx": 0, "op_name": "dense-0", "op_type": "MUL_MAT", "backend": "CUDA0",
                    "host_start_us": t, "host_end_us": t + 50.0,
                    "gpu_start_us": t, "gpu_end_us": t + t_hat,
                    "bytes_read": 160_000_000, "bytes_written": 0, "layer_id": 0, "token_idx": tok,
                })
                flt_recs.append({
                    "record_type": "meta", "phase": "copy_wgt",
                    "host_start_us": t + t_hat, "host_end_us": t + t_hat + 20000.0, "split_id": 1, "token_idx": tok,
                })
                flt_recs.append({
                    "op_idx": 1, "op_name": "tail-0", "op_type": "ADD", "backend": "CUDA0",
                    "host_start_us": t + t_hat + 20000.0, "host_end_us": t + t_hat + 20050.0,
                    "gpu_start_us": t + t_hat + 20000.0, "gpu_end_us": t + t_hat + 20050.0,
                    "bytes_read": 65536, "bytes_written": 32768, "layer_id": 0, "token_idx": tok,
                })
                t += t_hat + 20100.0
            flt_p = _write_jsonl(root / "flt.jsonl", flt_recs)
            rep_flt = diagnose_session(silicon_path=sil, trace_path=flt_p, skip_warmup_evals=1)
            gb = rep_flt["gray_box_residual"]
            self.assertEqual(gb["status"], "UNMODELED_FAULT")
            self.assertGreater(gb["mean_nis"], gb["chi2_99_per_df"])
            self.assertEqual(gb["primary_residual_source"], "sync_copy")

            # (c) 22% unexplained drift (in 20..25% range) with wide variance must emit DRIFT_WARN, never CALIBRATED
            sil_wide = _make_p52_silicon()
            sil_wide["probe5_gpu_mem_controller"]["coalesced_bw"] = [
                {"size_bytes": 64 * 1024 * 1024, "read_gbps": {"median": 82.4, "median_ci_lo": 50.0, "median_ci_hi": 115.0}},
            ]
            drift_recs = [
                {
                    "op_idx": 0, "op_name": "dense-0", "op_type": "MUL_MAT", "backend": "CUDA0",
                    "host_start_us": tok * 5000.0, "host_end_us": tok * 5000.0 + 50.0,
                    "gpu_start_us": tok * 5000.0, "gpu_end_us": tok * 5000.0 + t_hat * 1.285,
                    "bytes_read": 160_000_000, "bytes_written": 0, "layer_id": 0, "token_idx": tok,
                }
                for tok in range(6)
            ]
            drift_p = _write_jsonl(root / "drift.jsonl", drift_recs)
            rep_drift = diagnose_session(silicon_path=sil_wide, trace_path=drift_p, skip_warmup_evals=1)
            self.assertGreater(rep_drift["gray_box_residual"]["unexplained_pct"], 20.0)
            self.assertLessEqual(rep_drift["gray_box_residual"]["unexplained_pct"], 25.0)
            self.assertEqual(rep_drift["gray_box_residual"]["status"], "DRIFT_WARN")

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main([
                    "diagnose", "--silicon", str(sil_p), "--trace", str(flt_p),
                    "--skip-warmup-evals", "1", "--strict-nis", "--json",
                ])
            self.assertEqual(rc, 3)

    def test_opaque_cuda_graph_replay_handling(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sil = _make_p52_silicon()
            recs = [
                {
                    "op_idx": 0, "op_name": "cuda_graph_0", "op_type": "CUDA_GRAPH_REPLAY", "backend": "CUDA0",
                    "host_start_us": tok * 5000.0, "host_end_us": tok * 5000.0 + 40.0,
                    "gpu_start_us": tok * 5000.0, "gpu_end_us": tok * 5000.0 + 4000.0,
                    "bytes_read": 320_000_000, "bytes_written": 65536, "layer_id": -1, "token_idx": tok,
                }
                for tok in range(4)
            ]
            tr_p = _write_jsonl(root / "graph.jsonl", recs)
            rep = diagnose_session(silicon_path=sil, trace_path=tr_p, skip_warmup_evals=1)
            self.assertGreater(rep["trace_summary"]["opaque_cuda_graph_replays"], 0)
            self.assertTrue(rep["layers"]["L1"]["partially_observed"])
            self.assertEqual(rep["layers"]["L2"]["delta_graph_ms"], 0.0)
            self.assertTrue(any("partially_observed" in n for n in rep["trace_summary"]["data_completeness"]["notes"]))

    def test_ascii_width_74_strict_json_and_zero_dashes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sil = _make_p52_silicon()
            recs = [
                {
                    "op_idx": 0, "op_name": "attn-0", "op_type": "MUL_MAT", "backend": "CUDA0",
                    "host_start_us": tok * 2000.0, "host_end_us": tok * 2000.0 + 50.0,
                    "gpu_start_us": tok * 2000.0, "gpu_end_us": tok * 2000.0 + 1800.0,
                    "bytes_read": 100_000_000, "bytes_written": 32768, "layer_id": 0, "token_idx": tok,
                }
                for tok in range(4)
            ]
            tr_p = _write_jsonl(root / "a.jsonl", recs)
            rep = diagnose_session(silicon_path=sil, trace_path=tr_p, skip_warmup_evals=1)
            ascii_out = diagnose_report_to_ascii(rep, max_width=74)
            for line in ascii_out.splitlines():
                self.assertLessEqual(len(line), 74, f"Line > 74 chars: {line!r}")
                self.assertNotIn("\u2014", line)
                self.assertNotIn("\u2013", line)
            js = json.dumps(rep, allow_nan=False)
            self.assertNotIn("\u2014", js)
            self.assertNotIn("\u2013", js)
            self.assertNotIn("/home/", js)

    def test_hybrid_neg_skip_byte_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sil = _make_p52_silicon()
            smod = SiliconModel.from_silicon_json(sil)

            # Live cand_prof2.jsonl:7908 dual-path hybrid layer 3 + zero-skip layer 4 + uncached CPU layer 5
            recs = [
                # Layer 3 dual-path (GPU MUL_MAT_ID + live auto-named CPU_SPLIT)
                {
                    "op_idx": 0, "op_name": "ffn_moe_gate-3", "op_type": "MUL_MAT_ID", "backend": "CUDA0",
                    "host_start_us": 0.0, "host_end_us": 15.0,
                    "gpu_start_us": 0.0, "gpu_end_us": 500.0,
                    "bytes_read": 58_984_064, "bytes_written": 65536, "layer_id": 3, "token_idx": 0, "split_id": 11,
                },
                {
                    "op_idx": 1, "op_name": "cpu_split_12:node_492", "op_type": "CPU_SPLIT", "backend": "CPU",
                    "host_start_us": 500.0, "host_end_us": 1000.0,
                    "bytes_read": 58_984_064, "bytes_written": 950400, "layer_id": 3, "token_idx": 0, "split_id": 12,
                },
                # Layer 4 zero-skip (100% GPU hit -> h_eff=1.0)
                {
                    "op_idx": 2, "op_name": "ffn_moe_gate-4", "op_type": "MUL_MAT_ID", "backend": "CUDA0",
                    "host_start_us": 1000.0, "host_end_us": 1010.0,
                    "gpu_start_us": 1000.0, "gpu_end_us": 1700.0,
                    "bytes_read": 58_984_064, "bytes_written": 65536, "layer_id": 4, "token_idx": 0, "split_id": 13,
                },
                {
                    "op_idx": 3, "op_name": "cpu_split_14:node_510", "op_type": "CPU_SPLIT_ZERO_SKIP", "backend": "CPU",
                    "host_start_us": 1700.0, "host_end_us": 1705.0,
                    "bytes_read": 0, "bytes_written": 0, "layer_id": 4, "token_idx": 0, "split_id": 14,
                },
                # Layer 5 uncached CPU MoE (no GPU MUL_MAT_ID, auto-named cpu_split_N:node_M >= 1 MiB -> h_eff=0.0)
                {
                    "op_idx": 4, "op_name": "cpu_split_16:node_600", "op_type": "CPU_SPLIT", "backend": "CPU",
                    "host_start_us": 1705.0, "host_end_us": 3305.0,
                    "bytes_read": 58_984_064, "bytes_written": 950400, "layer_id": 5, "token_idx": 0, "split_id": 16,
                },
            ]
            tr_p = _write_jsonl(root / "negskip.jsonl", recs)
            ev_map, meta_map = parse_prof2_trace(tr_p)
            evs = ev_map[0]
            self.assertTrue(is_moe_cpu_split(evs[1], {3, 4}))
            self.assertTrue(is_moe_cpu_split(evs[4], {3, 4}))

            # (a) With --moe-log hit_rate = 70.0%
            moe_log_p = root / "moe.log"
            moe_log_p.write_text(
                "llama_moe_cache: W4 admission guard = enabled (admit_margin=1.00, ghost_margin=0.50, reset_mult=8, host_meta=12.0 KiB, delta_vram=0 B)\n"
                "llama_moe_cache: ubatch <= 8: hits = 700, misses = 300 (290 on the CPU, 50 W4-rejected), hit rate = 70.00%, uploaded = 42.50 MiB\n",
                encoding="utf-8",
            )
            parsed_log = parse_moe_cache_log(moe_log_p)
            self.assertAlmostEqual(parsed_log.small_hit_rate_pct or 0.0, 70.0, places=2)
            d_log = decompose_eval_mece(evs, meta_map.get(0, ()), smod, sil, moe_log_hit_pct=parsed_log.small_hit_rate_pct)
            self.assertEqual(d_log["moe_hit_rate_source"], "moe_log")
            self.assertAlmostEqual(d_log["h_by_layer"][3], 0.70, places=4)
            self.assertAlmostEqual(d_log["h_by_layer"][4], 1.00, places=4)
            self.assertAlmostEqual(d_log["h_by_layer"][5], 0.00, places=4)
            # Layer 3 total effective bytes read = 0.7*58.98M (GPU) + 0.3*58.98M (CPU) == 1.0 * 58.98M (no 2x inflation!)
            expected_gpu_read = 0.70 * 58_984_064 + 58_984_064 + 2 * 65536
            expected_cpu_read = 0.30 * 58_984_064 + 58_984_064 + 2 * 950400
            self.assertAlmostEqual(d_log["workload_counters"]["gpu_bytes"], expected_gpu_read, delta=10.0)
            self.assertAlmostEqual(d_log["workload_counters"]["cpu_bytes"], expected_cpu_read, delta=10.0)
            self.assertLess(d_log["mece_err_us"], 1e-6)

            # (b) Without --moe-log -> bandwidth_ratio_estimate fallback + completeness note
            rep_fb = diagnose_session(silicon_path=sil, trace_path=tr_p, skip_warmup_evals=0)
            self.assertEqual(rep_fb["trace_summary"]["data_completeness"]["moe_hit_rate_source"], "bandwidth_ratio_estimate")
            self.assertTrue(any("--moe-log" in n for n in rep_fb["trace_summary"]["data_completeness"]["notes"]))
            self.assertLess(rep_fb["mece_waterfall"]["mece_conservation_err_us"], 1e-6)

    def test_sample_live_host_health_and_proc_stat_parser(self) -> None:
        # 1) Exact /proc/stat total + steal tick parsing (fields 1..10, steal is index 8)
        sample_stat = (
            "cpu  100 20 30 800 10 5 5 30 0 0\n"
            "cpu0 50 10 15 400 5 2 3 15 0 0\n"
        )
        parsed = _parse_proc_stat_total_and_steal(sample_stat)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        tot, stl = parsed
        self.assertEqual(tot, 1000)
        self.assertEqual(stl, 30)
        self.assertAlmostEqual(100.0 * stl / float(tot), 3.0, places=4)

        # Short or malformed /proc/stat returns None cleanly
        self.assertIsNone(_parse_proc_stat_total_and_steal("cpu  10 20 30\n"))
        self.assertIsNone(_parse_proc_stat_total_and_steal("intr 0 1 2\n"))

    def test_v3_looplm_3pass_aliasing_and_sparse_kv_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sil = _make_p52_silicon()
            recs = []
            for tok in range(4):
                t = tok * 200_000.0
                op_i = 0
                # split 0: 492 MB embedding lookup (must be filtered as sparse, NOT billed as 492 MB CPU!)
                recs.append({
                    "op_idx": op_i, "op_name": "cpu_split_0:embd", "op_type": "CPU_SPLIT", "backend": "CPU",
                    "host_start_us": t, "host_end_us": t + 40.0,
                    "bytes_read": 492_000_000, "bytes_written": 9216, "layer_id": -1, "split_id": 0, "token_idx": tok,
                })
                op_i += 1
                t += 40.0
                # GPU SET_ROWS 268 MB KV view (must NOT inflate GPU bytes)
                recs.append({
                    "op_idx": op_i, "op_name": "k_cache-0", "op_type": "SET_ROWS", "backend": "CUDA0",
                    "host_start_us": t, "host_end_us": t + 5.0, "gpu_start_us": t, "gpu_end_us": t + 15.0,
                    "bytes_read": 268_435_456, "bytes_written": 268_435_456, "layer_id": 0, "split_id": 1, "token_idx": tok,
                })
                op_i += 1
                t += 15.0
                # CPU global-KV view 571 MB rd / 570 MB wr followed by copy_inp (must NOT pollute cpu_bytes or pcie_act_bytes!)
                recs.append({
                    "op_idx": op_i, "op_name": "cpu_split_2:node_100", "op_type": "CPU_SPLIT", "backend": "CPU",
                    "host_start_us": t, "host_end_us": t + 35.0,
                    "bytes_read": 571_300_000, "bytes_written": 570_500_000, "layer_id": 4, "split_id": 2, "token_idx": tok,
                })
                op_i += 1
                t += 35.0
                recs.append({
                    "record_type": "meta", "phase": "copy_inp",
                    "host_start_us": t, "host_end_us": t + 20.0, "split_id": 3, "token_idx": tok,
                })
                t += 20.0
                # 3 LoopLM passes: physical GPU MUL_MAT_ID 6..8 paired with virtual CPU_SPLIT 6..8, 24..26, 36..38
                sp = 3
                for virt_base in (6, 24, 36):
                    for off in range(3):
                        pl, vl = 6 + off, virt_base + off
                        recs.append({
                            "op_idx": op_i, "op_name": f"ffn_moe_gate-{pl}", "op_type": "MUL_MAT_ID", "backend": "CUDA0",
                            "host_start_us": t, "host_end_us": t + 10.0, "gpu_start_us": t, "gpu_end_us": t + 600.0,
                            "bytes_read": 40_000_000, "bytes_written": 32768, "layer_id": pl, "split_id": sp, "token_idx": tok,
                        })
                        op_i += 1
                        recs.append({
                            "op_idx": op_i, "op_name": f"cpu_split_{sp + 1}:node_{op_i}", "op_type": "CPU_SPLIT", "backend": "CPU",
                            "host_start_us": t + 600.0, "host_end_us": t + 1400.0,
                            "bytes_read": 40_000_000, "bytes_written": 32768, "layer_id": vl, "split_id": sp + 1, "token_idx": tok,
                        })
                        op_i += 1
                        sp += 2
                        t += 1410.0
            tr_p = _write_jsonl(root / "looplm.jsonl", recs)
            rep = diagnose_session(silicon_path=sil, trace_path=tr_p, skip_warmup_evals=1)
            self.assertEqual(rep["trace_summary"]["loop_pass_count"], 3)
            self.assertLess(rep["mece_waterfall"]["mece_conservation_err_us"], 1e-6)
            # Without sparse filtering, cpu_bytes > 1 GB and pcie_act_bytes = 570 MB -> >200% residual!
            self.assertLess(abs(rep["gray_box_residual"]["sub_residuals_ms"]["sync_copy"]), 5.0)
            self.assertLess(rep["gray_box_residual"]["unexplained_pct"], 25.0)

    def test_v3_ple_embedding_not_billed_as_dense_cpu_workload(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sil = _make_p52_silicon()
            smod = SiliconModel.from_silicon_json(sil)
            recs = [
                {"op_idx": 0, "op_name": "cpu_split_0:inp_per_layer_selected", "op_type": "CPU_SPLIT", "backend": "CPU",
                 "host_start_us": 0.0, "host_end_us": 95.0, "bytes_read": 1_548_000_000, "bytes_written": 167936,
                 "layer_id": -1, "split_id": 0, "token_idx": 0},
                {"op_idx": 1, "op_name": "k_cache-0", "op_type": "SET_ROWS", "backend": "CUDA0",
                 "host_start_us": 95.0, "host_end_us": 100.0, "gpu_start_us": 95.0, "gpu_end_us": 110.0,
                 "bytes_read": 134_217_728, "bytes_written": 134_217_728, "layer_id": 0, "split_id": 1, "token_idx": 0},
                {"op_idx": 2, "op_name": "blk.0.ffn_gate", "op_type": "MUL_MAT", "backend": "CUDA0",
                 "host_start_us": 110.0, "host_end_us": 115.0, "gpu_start_us": 110.0, "gpu_end_us": 2110.0,
                 "bytes_read": 160_000_000, "bytes_written": 32768, "layer_id": 0, "split_id": 1, "token_idx": 0},
            ]
            tr_p = _write_jsonl(root / "ple.jsonl", recs)
            ev_map, meta_map = parse_prof2_trace(tr_p)
            ed = decompose_eval_mece(ev_map[0], meta_map.get(0, ()), smod, sil, batch_size=4)
            self.assertLess(ed["mece_err_us"], 1e-6)
            self.assertLess(ed["workload_counters"]["cpu_bytes"], 1_000_000.0)
            self.assertLess(ed["workload_counters"]["gpu_bytes"], 165_000_000.0)

        # 2) Sample host health with mocked NVML sidecar (avoids live GPU contention under load)
        from unittest import mock

        class _FakeNvmlIdle:
            def __init__(self, _idx: int = 0) -> None:
                self.closed = False

            def open(self) -> bool:
                return False

            def close(self) -> None:
                self.closed = True

        with mock.patch("orion_opt_lab.diagnose.NvmlSidecar", _FakeNvmlIdle):
            snap = sample_live_host_health()
        self.assertIsInstance(snap, dict)
        if "steal_pct" in snap:
            self.assertGreaterEqual(snap["steal_pct"], 0.0)
            self.assertLessEqual(snap["steal_pct"], 100.0)
        if "vm_swap_kb" in snap:
            self.assertGreaterEqual(snap["vm_swap_kb"], 0)
        # Verify evaluate_l0_health consumes the snapshot cleanly
        sil = _make_p52_silicon()
        l0 = evaluate_l0_health(sil, snap, 10.0)
        self.assertIn(l0["health_status"], ("PASS", "WARN", "FAIL"))
        # Also verify clean synthetic snapshot deterministically yields PASS on all hosts
        l0_clean = evaluate_l0_health(sil, {"vm_swap_kb": 0, "steal_pct": 0.0}, 10.0)
        self.assertEqual(l0_clean["health_status"], "PASS")

        # 3) Mocked NvmlSidecar verifying exact hw_probe_v2.sample() key extraction

        class _FakeNvml:
            def __init__(self, _idx: int = 0) -> None:
                self.closed = False

            def open(self) -> bool:
                return True

            def sample(self) -> dict[str, Any]:
                return {
                    "clocks_event_reasons": 0x04,
                    "gpu_clock_sm_mhz": 1392.0,
                    "gpu_power_w": 24.5,
                }

            def close(self) -> None:
                self.closed = True

        fake_nvml = _FakeNvml()
        with mock.patch("orion_opt_lab.diagnose.NvmlSidecar", return_value=fake_nvml):
            snap_nv = sample_live_host_health()
        self.assertTrue(fake_nvml.closed)
        self.assertEqual(snap_nv["nvml_reason_samples"], [0x04])
        self.assertAlmostEqual(snap_nv["gpu_clock_sm_mhz"], 1392.0, places=2)
        self.assertAlmostEqual(snap_nv["gpu_power_w"], 24.5, places=2)

    def test_wilson_hilferty_z_and_forecast_error_metrics(self) -> None:
        import math

        # 1) Exact inverse identity with Bar-Shalom et al. Wilson-Hilferty cube-root normal transform
        for df in (1, 5, 20):
            for z_ref in (1.64485, 2.32635):
                crit = _chi2_crit_per_df(df, z_ref)
                z_calc = wilson_hilferty_z(crit * df, df)
                self.assertAlmostEqual(z_calc, z_ref, places=6)
            # Zero residual (nis=0) stays strictly finite and negative
            z_zero = wilson_hilferty_z(0.0, df)
            self.assertTrue(math.isfinite(z_zero))
            self.assertLess(z_zero, 0.0)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sil = _make_p52_silicon()
            smod = SiliconModel.from_silicon_json(sil)
            pred = predict_hybrid_step(
                smod, gpu_bytes=160_000_000.0, cpu_bytes=0.0, n_gpu_launches=1,
                use_cuda_graph=False, overlap_gpu_cpu=False,
            )
            t_hat = float(pred["serial_us"])

            # 2) Calibrated trace with 1 outlier eval: verifies Median APE < Max APE and exact sMAPE
            multipliers = [1.01, 1.02, 1.01, 1.03, 1.50]  # 4 tight + 1 outlier (after warmup skip)
            recs = []
            t = 0.0
            for tok, mult in enumerate([1.00] + multipliers):
                dur = t_hat * mult
                recs.append({
                    "op_idx": 0, "op_name": "dense-0", "op_type": "MUL_MAT", "backend": "CUDA0",
                    "host_start_us": t, "host_end_us": t + 40.0,
                    "gpu_start_us": t, "gpu_end_us": t + dur,
                    "bytes_read": 160_000_000, "bytes_written": 0, "layer_id": 0, "token_idx": tok,
                })
                t += dur + 20.0
            tr_p = _write_jsonl(root / "wh_err.jsonl", recs)
            rep = diagnose_session(silicon_path=sil, trace_path=tr_p, skip_warmup_evals=1)
            gb = rep["gray_box_residual"]
            self.assertEqual(gb["df"], 5)
            for key in ("z_wh", "mae_ms", "median_ape_pct", "max_ape_pct", "smape_pct"):
                self.assertIn(key, gb)
                self.assertTrue(math.isfinite(float(gb[key])))
            # Exact expected z_wh consistency with mean_nis
            self.assertAlmostEqual(gb["z_wh"], wilson_hilferty_z(gb["mean_nis"] * gb["df"], gb["df"]), places=2)
            # Median APE (~2%) must resist the 1.5x outlier (~33.3% APE -> Max APE)
            self.assertLess(gb["median_ape_pct"], 5.0)
            self.assertGreater(gb["max_ape_pct"], 25.0)
            self.assertLess(gb["median_ape_pct"], gb["max_ape_pct"])
            self.assertGreater(gb["mae_ms"], 0.0)
            self.assertGreater(gb["smape_pct"], 0.0)
            # Check strict JSON allow_nan=False and <=74-col ASCII rendering
            js = json.dumps(rep, allow_nan=False)
            self.assertNotIn("\u2014", js)
            self.assertNotIn("\u2013", js)
            ascii_out = diagnose_report_to_ascii(rep, max_width=74)
            self.assertIn("z_WH=", ascii_out)
            self.assertIn("MdAPE=", ascii_out)
            for line in ascii_out.splitlines():
                self.assertLessEqual(len(line), 74)
                self.assertNotIn("\u2014", line)
                self.assertNotIn("\u2013", line)

    def test_parse_host_gap_log_and_l4_inter_eval_gap_decomposition(self) -> None:
        # 1) Empty / non-matching / evals=0 returns None cleanly
        self.assertIsNone(parse_host_gap_log("random server startup log\nno host gap here\n"))
        self.assertIsNone(
            parse_host_gap_log(
                "[ORION_W4_HOST_GAP] evals=0 total_us=0.0 smpl_clone_us=0.0 verify_us=0.0 "
                "accept_us=0.0 prompt_cpy_us=0.0 draft_us=0.0 seq_rm_us=0.0\n"
            )
        )

        # 2) Multi-line eval-weighted aggregation (100 evals + 300 evals = 400 evals)
        multi_log = "\n".join([
            "[ORION_W4_HOST_GAP] evals=100 total_us=1000.0 smpl_clone_us=400.0 verify_us=400.0 accept_us=20.0 prompt_cpy_us=80.0 draft_us=80.0 seq_rm_us=20.0",
            "[ORION_W4_HOST_GAP] evals=300 total_us=600.0 smpl_clone_us=0.0 verify_us=400.0 accept_us=20.0 prompt_cpy_us=80.0 draft_us=80.0 seq_rm_us=20.0",
        ])
        parsed = parse_host_gap_log(multi_log)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["evals"], 400)
        self.assertEqual(parsed["n_records"], 2)
        self.assertAlmostEqual(parsed["total_us"], 700.0, places=3)
        self.assertAlmostEqual(parsed["smpl_clone_us"], 100.0, places=3)
        self.assertAlmostEqual(parsed["verify_us"], 400.0, places=3)
        self.assertEqual(parsed["dominant_component"], "verify")

        # 3) Direct decomposition: exact unscaled + scaled-to-fit both conserve gap within <1e-6 us
        dec_exact = decompose_l4_inter_eval_gap(2000.0, parsed)
        self.assertFalse(dec_exact["scaled_to_fit"])
        self.assertAlmostEqual(dec_exact["scale_factor"], 1.0, places=4)
        self.assertAlmostEqual(dec_exact["attributed_ms_per_eval"]["verify"], 0.4, places=4)
        self.assertAlmostEqual(dec_exact["attributed_ms_per_eval"]["other_unattributed"], 1.3, places=4)
        self.assertLess(dec_exact["conservation_err_us"], 1e-6)

        dec_scaled = decompose_l4_inter_eval_gap(350.0, parsed)
        self.assertTrue(dec_scaled["scaled_to_fit"])
        self.assertAlmostEqual(dec_scaled["scale_factor"], 0.5, places=4)
        self.assertAlmostEqual(dec_scaled["attributed_ms_per_eval"]["verify"], 0.2, places=4)
        self.assertAlmostEqual(dec_scaled["attributed_ms_per_eval"]["other_unattributed"], 0.0, places=4)
        self.assertLess(dec_scaled["conservation_err_us"], 1e-6)

        # 4) End-to-end diagnose_session(..., host_gap_log_path=...) decomposes L4_inter_eval_gap
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sil = _make_p52_silicon()
            recs = []
            t = 0.0
            # 5 target evals of 2.0 ms each with 3.0 ms inter-eval gap between consecutive evals
            for tok in range(5):
                recs.append({
                    "op_idx": 0, "op_name": "attn-0", "op_type": "MUL_MAT", "backend": "CUDA0",
                    "host_start_us": t, "host_end_us": t + 50.0,
                    "gpu_start_us": t, "gpu_end_us": t + 2000.0,
                    "bytes_read": 150_000_000, "bytes_written": 32768, "layer_id": 0, "token_idx": tok,
                })
                t += 5000.0  # 2000 us compute + 3000 us inter-eval gap
            tr_p = _write_jsonl(root / "hg_trace.jsonl", recs)
            hg_p = root / "server_host_gap.log"
            hg_p.write_text(
                "[ORION_W4_HOST_GAP] evals=148 total_us=1420.0 smpl_clone_us=520.0 verify_us=640.0 "
                "accept_us=25.0 prompt_cpy_us=120.0 draft_us=95.0 seq_rm_us=20.0\n",
                encoding="utf-8",
            )
            rep = diagnose_session(
                silicon_path=sil, trace_path=tr_p, host_gap_log_path=hg_p, skip_warmup_evals=1,
            )
            wf = rep["mece_waterfall"]
            self.assertLess(wf["mece_conservation_err_us"], 1e-6)
            self.assertTrue(rep["trace_summary"]["data_completeness"]["has_host_gap_log"])
            self.assertEqual(rep["primary_verdict"], "L4_CONTROL_BOUND")
            hg_dec = wf["l4_host_gap_decomposition"]
            self.assertIsNotNone(hg_dec)
            self.assertEqual(hg_dec["dominant_component"], "verify")
            self.assertFalse(hg_dec["scaled_to_fit"])
            self.assertLess(hg_dec["conservation_err_us"], 1e-6)
            # 4 analyzed target evals have 3 inter-eval gaps of 3.0 ms -> 2.25 ms/eval average
            self.assertAlmostEqual(wf["sub_buckets_ms_per_eval"]["L4_inter_eval_gap"], 2.25, places=3)
            self.assertAlmostEqual(wf["sub_buckets_ms_per_eval"]["L4_hg_smpl_clone"], 0.52, places=3)
            self.assertAlmostEqual(wf["sub_buckets_ms_per_eval"]["L4_hg_verify"], 0.64, places=3)
            self.assertAlmostEqual(wf["sub_buckets_ms_per_eval"]["L4_hg_other_unattributed"], 0.83, places=3)
            self.assertEqual(rep["layers"]["L4"]["host_gap_telemetry"]["evals"], 148)
            # Lever evidence reflects dominant host-gap phase
            l4_lev = next(lv for lv in rep["top_levers"] if lv["lever_id"] == "l4_reduce_inter_eval_gap")
            self.assertIn("hg_dom=verify", l4_lev["evidence"])
            # Layer-0 health_status enum strictly stays in ("PASS", "WARN", "FAIL")
            self.assertIn(rep["layers"]["L0"]["health_status"], ("PASS", "WARN", "FAIL"))
            # ASCII box stays <=74 cols and includes host_gap decomposition line
            ascii_out = diagnose_report_to_ascii(rep, max_width=74)
            self.assertIn("host_gap:", ascii_out)
            for line in ascii_out.splitlines():
                self.assertLessEqual(len(line), 74)
                self.assertNotIn("\u2014", line)
                self.assertNotIn("\u2013", line)
            # Strict RFC 8259 JSON serialization
            js = json.dumps(rep, allow_nan=False)
            self.assertNotIn("\u2014", js)
            self.assertNotIn("\u2013", js)
            self.assertNotIn("/home/", js)


if __name__ == "__main__":
    unittest.main()
