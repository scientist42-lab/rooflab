"""TDD regression suite for System Model v3.2.1 diagnose.py accounting fixes:

- Bug A: Jacob-Ng-Wang two-stage copy_wgt staging wired into compute_gray_box_residual()
  without target leakage (preserves UNMODELED_FAULT on unmodeled stalls and avoids
  double-counting overlapped DMA), plus boundary-only L3_copy_wgt MECE attribution.
- Bug B: Dense-GPU prefill chunk classification (B > 8 and partial-layer sub-graphs
  without output projection) in _classify_evals().
- Bug D: Exclude filtered-out prefill bridges and inter-request idle pauses from
  L4_inter_eval_gap under eval_kind='decode' while conserving MECE (< 1e-6 us).
- Dual-dispatch MoE shadow overlap without shared experts (has_shexp_ops=False) and
  diagnostic-only prof2 2x cudaEventRecord (~0.89 us/op) bracket awareness.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from orion_opt_lab.dag_solver import SiliconModel, predict_hybrid_step, stage_wgt_transfer_us
from orion_opt_lab.diagnose import (
    MECE_KEYS,
    _classify_evals,
    compute_gray_box_residual,
    decompose_eval_mece,
    diagnose_report_to_ascii,
    diagnose_session,
    parse_prof2_trace,
)
from orion_opt_lab.hw_probe import fit_silicon_parameters
from tests.test_hw_probe import _make_synthetic_silicon_profile


def _make_p52_silicon_v2() -> dict[str, Any]:
    prof = _make_synthetic_silicon_profile(
        gpu_name="Quadro P1000",
        gpu_arch="sm_61",
        vram_bw_gbps=88.086,
        host_bw_gbps=30.369,
        pcie_alpha_us=8.2,
        pcie_h2d_gbps=12.826,
        pcie_d2h_gbps=13.0,
        shared_tdp=False,
    )
    prof["schema_version"] = "2.0.0"
    prof["probe2_pcie_bus"]["pageable"] = {
        "h2d": [{"size_bytes": 67108864, "gbps": {"median": 10.333}}],
    }
    prof["derived"] = fit_silicon_parameters(prof)
    prof["derived"]["cpu"]["loaded_latency"] = {"ok": True, "b_knee_20pct_gbps": 20.315, "b_sat_gbps": 28.0}
    prof["derived"]["cpu"]["stream_copy_gbps"] = 21.985
    prof["derived"]["pcie"]["active_link_speed_gts"] = 8.0
    prof["derived"]["pcie"]["max_link_speed_gts"] = 8.0
    prof["derived"]["gpu_control"]["clock_align_bound_ns"] = 800.0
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


class TestDiagnoseV321Fixes(unittest.TestCase):
    def test_bug_a_deferred_copy_wgt_uses_jnw_bounce_without_double_counting(self) -> None:
        raw_sil = _make_p52_silicon_v2()
        silicon = SiliconModel.from_silicon_json(raw_sil)

        dma_bytes = 30_000_000.0
        n_stages = 10
        expected_stg_us = stage_wgt_transfer_us(dma_bytes, silicon, n_stages=n_stages, pinned=False)
        pinned_dma_us = (dma_bytes / 1e9) / silicon.beta_h2d_gbps * 1e6
        self.assertGreater(expected_stg_us, pinned_dma_us * 1.5)

        with tempfile.TemporaryDirectory() as td:
            recs: list[dict[str, Any]] = []
            t = 0.0
            for tok in range(5):
                # 1. GPU attention op (80 MB -> ~908 us)
                recs.append({
                    "op_idx": 0, "op_name": "attn_qkv-0", "op_type": "MUL_MAT", "backend": "CUDA0",
                    "host_start_us": t, "host_end_us": t + 40.0,
                    "gpu_start_us": t, "gpu_end_us": t + 950.0,
                    "bytes_read": 80_000_000, "bytes_written": 16384, "layer_id": 0, "token_idx": tok, "split_id": 0,
                })
                # 2. CPU MoE split (60 MB -> ~2953 us at knee)
                recs.append({
                    "op_idx": 1, "op_name": "cpu_split_1:node_1", "op_type": "CPU_SPLIT", "backend": "CPU",
                    "host_start_us": t + 1000.0, "host_end_us": t + 4000.0,
                    "bytes_read": 60_000_000, "bytes_written": 16384, "layer_id": 0, "token_idx": tok, "split_id": 1,
                })
                # 3. Deferred copy_wgt meta spans + DMA_H2D_MOE AFTER CPU split finishes (defer_dma_after_cpu=True)
                stg_t = t + 4000.0
                per_stg = expected_stg_us / float(n_stages)
                for s in range(n_stages):
                    recs.append({
                        "record_type": "meta", "phase": "copy_wgt",
                        "host_start_us": stg_t + s * per_stg,
                        "host_end_us": stg_t + (s + 1) * per_stg,
                        "split_id": 2 + s, "token_idx": tok,
                    })
                recs.append({
                    "op_idx": 2, "op_name": "moe_dma_upload-0", "op_type": "DMA_H2D_MOE", "backend": "DMA",
                    "host_start_us": stg_t, "host_end_us": stg_t + 300.0,
                    "gpu_start_us": stg_t, "gpu_end_us": stg_t + 300.0,
                    "bytes_read": int(dma_bytes), "bytes_written": int(dma_bytes),
                    "layer_id": 0, "token_idx": tok, "split_id": 2,
                })
                # 4. Closing GPU op after staging finishes
                tail_t = stg_t + expected_stg_us
                recs.append({
                    "op_idx": 3, "op_name": "result_output", "op_type": "MUL_MAT", "backend": "CUDA0",
                    "host_start_us": tail_t, "host_end_us": tail_t + 20.0,
                    "gpu_start_us": tail_t, "gpu_end_us": tail_t + 500.0,
                    "bytes_read": 40_000_000, "bytes_written": 16384, "layer_id": 1, "token_idx": tok, "split_id": 12,
                })
                t = tail_t + 2000.0

            tr_p = _write_jsonl(Path(td) / "deferred_wgt.jsonl", recs)
            ev_map, meta_map = parse_prof2_trace(tr_p)
            ed = decompose_eval_mece(ev_map[2], meta_map.get(2, ()), silicon, raw_sil, {})
            wc = ed["workload_counters"]
            self.assertTrue(wc["defer_dma_after_cpu"])
            self.assertTrue(wc["stage_wgt_replaces_dma"])
            self.assertEqual(wc["n_wgt_stages"], n_stages)
            self.assertAlmostEqual(wc["stage_wgt_bytes"], dma_bytes, places=1)

            gb = compute_gray_box_residual([ed], silicon, raw_sil)
            # Compare against legacy pinned-DMA prediction (without stage_wgt_bytes)
            legacy_pred = predict_hybrid_step(
                silicon,
                gpu_bytes=wc["gpu_bytes"],
                gpu_weight_bytes=wc["gpu_weight_bytes"],
                cpu_bytes=wc["cpu_bytes"],
                cpu_compute_bytes=wc["cpu_compute_bytes"],
                pcie_act_bytes=wc["pcie_act_bytes"],
                n_pcie_xfers=wc["n_pcie_xfers"],
                dma_upload_bytes=wc["dma_upload_bytes"],
                n_dma_uploads=wc["n_dma_uploads"],
                n_gpu_launches=wc["n_gpu_launches"],
                n_small_gpu_ops=wc["n_small_gpu_ops"],
                n_cpu_splits=wc["n_cpu_splits"],
                batch_size=wc["batch_size"],
                gpu_overlap_shadow_frac=wc["gpu_overlap_shadow_frac"],
                use_cuda_graph=wc["use_cuda_graph"],
                overlap_gpu_cpu=wc["overlap_gpu_cpu"],
                defer_dma_after_cpu=wc["defer_dma_after_cpu"],
            )
            legacy_hat_ms = (legacy_pred["overlapped_us"] if wc["overlap_gpu_cpu"] else legacy_pred["serial_us"]) / 1000.0
            # New prediction must add JNW bounce excess (~+2.7 ms) without double-counting pinned DMA
            delta_ms = gb["mean_t_hat_ms"] - legacy_hat_ms
            expected_delta_ms = (expected_stg_us - float(legacy_pred["exposed_dma_us"])) / 1000.0
            self.assertAlmostEqual(delta_ms, expected_delta_ms, delta=0.05)
            # sync_copy sub-residual must stay small (~0.3 ms for the 300 us DMA op), not ~+5 ms
            self.assertLess(abs(gb["sub_residuals_ms"]["sync_copy"]), 1.0)

    def test_bug_a_overlapped_dma_keeps_imc_and_zero_target_leakage_fault(self) -> None:
        raw_sil = _make_p52_silicon_v2()
        silicon = SiliconModel.from_silicon_json(raw_sil)

        with tempfile.TemporaryDirectory() as td:
            # Case 1: DMA overlaps CPU -> defer_dma_after_cpu=False -> stage_wgt_replaces_dma=False
            ovl_recs = [
                {
                    "op_idx": 0, "op_name": "cpu_split_0:node_0", "op_type": "CPU_SPLIT", "backend": "CPU",
                    "host_start_us": 0.0, "host_end_us": 4000.0,
                    "bytes_read": 60_000_000, "bytes_written": 16384, "layer_id": 0, "token_idx": 0, "split_id": 0,
                },
                {
                    "op_idx": 1, "op_name": "moe_dma_upload-0", "op_type": "DMA_H2D_MOE", "backend": "DMA",
                    "host_start_us": 500.0, "host_end_us": 2500.0,
                    "gpu_start_us": 500.0, "gpu_end_us": 2500.0,
                    "bytes_read": 20_000_000, "bytes_written": 20_000_000, "layer_id": 0, "token_idx": 0, "split_id": 1,
                },
                {
                    "record_type": "meta", "phase": "copy_wgt",
                    "host_start_us": 4000.0, "host_end_us": 4200.0, "split_id": 2, "token_idx": 0,
                },
                {
                    "op_idx": 2, "op_name": "tail-0", "op_type": "MUL_MAT", "backend": "CUDA0",
                    "host_start_us": 4200.0, "host_end_us": 4500.0,
                    "gpu_start_us": 4200.0, "gpu_end_us": 4500.0,
                    "bytes_read": 20_000_000, "bytes_written": 16384, "layer_id": 0, "token_idx": 0, "split_id": 2,
                },
            ]
            p1 = _write_jsonl(Path(td) / "ovl.jsonl", ovl_recs)
            ev1, meta1 = parse_prof2_trace(p1)
            ed1 = decompose_eval_mece(ev1[0], meta1.get(0, ()), silicon, raw_sil, {})
            self.assertFalse(ed1["workload_counters"]["defer_dma_after_cpu"])
            self.assertFalse(ed1["workload_counters"]["stage_wgt_replaces_dma"])
            self.assertEqual(ed1["workload_counters"]["stage_wgt_bytes"], 0.0)

            # Case 2: Unmodeled +20 ms copy_wgt stall with zero DMA bytes must still trigger UNMODELED_FAULT
            fault_recs: list[dict[str, Any]] = []
            t = 0.0
            for tok in range(5):
                fault_recs.extend([
                    {
                        "op_idx": 0, "op_name": "dense-0", "op_type": "MUL_MAT", "backend": "CUDA0",
                        "host_start_us": t, "host_end_us": t + 50.0,
                        "gpu_start_us": t, "gpu_end_us": t + 1850.0,
                        "bytes_read": 160_000_000, "bytes_written": 0, "layer_id": 0, "token_idx": tok,
                    },
                    {
                        "record_type": "meta", "phase": "copy_wgt",
                        "host_start_us": t + 1850.0, "host_end_us": t + 21850.0, "split_id": 1, "token_idx": tok,
                    },
                    {
                        "op_idx": 1, "op_name": "tail-0", "op_type": "ADD", "backend": "CUDA0",
                        "host_start_us": t + 21850.0, "host_end_us": t + 21900.0,
                        "gpu_start_us": t + 21850.0, "gpu_end_us": t + 21900.0,
                        "bytes_read": 65536, "bytes_written": 32768, "layer_id": 0, "token_idx": tok,
                    },
                ])
                t += 22000.0
            p2 = _write_jsonl(Path(td) / "fault.jsonl", fault_recs)
            rep = diagnose_session(silicon_path=raw_sil, trace_path=p2, skip_warmup_evals=1)
            self.assertEqual(rep["gray_box_residual"]["status"], "UNMODELED_FAULT")
            self.assertEqual(rep["gray_box_residual"]["primary_residual_source"], "sync_copy")

    def test_bug_b_dense_gpu_prefill_and_partial_layer_classification(self) -> None:
        raw_sil = _make_p52_silicon_v2()
        with tempfile.TemporaryDirectory() as td:
            recs: list[dict[str, Any]] = []
            t = 0.0
            unit_b = 8192  # 1-token F32 embedding stride (d_model=2048)

            def add_dense_eval(tok: int, batch_size: int, n_layers: int, include_out: bool, dur_ms: float) -> None:
                nonlocal t
                # Split-0 CPU embedding gather establishing token batch stride
                recs.append({
                    "op_idx": 0, "op_name": "cpu_split_0:inp_embd", "op_type": "CPU_SPLIT", "backend": "CPU",
                    "host_start_us": t, "host_end_us": t + 20.0,
                    "bytes_read": 64_000_000, "bytes_written": unit_b * batch_size,
                    "layer_id": -1, "token_idx": tok, "split_id": 0,
                })
                per_l = (dur_ms * 1000.0 - 50.0) / float(max(1, n_layers + (1 if include_out else 0)))
                cur = t + 25.0
                for lid in range(n_layers):
                    recs.append({
                        "op_idx": 1 + lid, "op_name": f"ffn_out-{lid}", "op_type": "MUL_MAT", "backend": "CUDA0",
                        "host_start_us": cur, "host_end_us": cur + 10.0,
                        "gpu_start_us": cur, "gpu_end_us": cur + per_l,
                        "bytes_read": 12_000_000, "bytes_written": 8192 * batch_size,
                        "layer_id": lid, "token_idx": tok, "split_id": 1,
                    })
                    cur += per_l
                if include_out:
                    recs.append({
                        "op_idx": 1 + n_layers, "op_name": "result_output", "op_type": "MUL_MAT", "backend": "CUDA0",
                        "host_start_us": cur, "host_end_us": cur + 10.0,
                        "gpu_start_us": cur, "gpu_end_us": cur + per_l,
                        "bytes_read": 80_000_000, "bytes_written": 4096 * batch_size,
                        "layer_id": -1, "token_idx": tok, "split_id": 1,
                    })
                    cur += per_l
                t = cur + 4000.0  # 4 ms gap

            # tok 0..1: warmup decode (B=1, B=4, 20 layers)
            add_dense_eval(0, 1, 20, True, 20.0)
            add_dense_eval(1, 4, 20, True, 30.0)
            # tok 2: full-layer dense prefill chunk (B=24 > 8, 20 layers -> must be target_prefill)
            add_dense_eval(2, 24, 20, True, 55.0)
            # tok 3: partial-layer KV-shared prefill sub-graph (B=4, 10/20 layers=50%, no output -> must be target_prefill)
            add_dense_eval(3, 4, 10, False, 18.0)
            # tok 4..7: steady decode verify (B=4, 20 layers) with interleaved 2-layer draft evals
            for idx in range(4, 8):
                add_dense_eval(100 + idx, 1, 2, True, 3.0)  # draft_eval (2/20 = 10% <= 35%, dur < 35%)
                add_dense_eval(idx, 4, 20, True, 30.0)

            tr_p = _write_jsonl(Path(td) / "dense_mix.jsonl", recs)
            ev_map, _ = parse_prof2_trace(tr_p)
            info = _classify_evals(ev_map)

            self.assertEqual(info[0]["kind"], "target_decode_verify")
            self.assertEqual(info[1]["kind"], "target_decode_verify")
            self.assertEqual(info[2]["kind"], "target_prefill")
            self.assertEqual(info[2]["batch_size"], 24)
            self.assertEqual(info[3]["kind"], "target_prefill")
            for idx in range(4, 8):
                self.assertEqual(info[100 + idx]["kind"], "draft_eval")
                self.assertEqual(info[idx]["kind"], "target_decode_verify")

            rep_dec = diagnose_session(
                silicon_path=raw_sil, trace_path=tr_p, skip_warmup_evals=2, eval_kind="decode",
            )
            # Only tok 4..7 (4 evals) analyzed under decode; tok 2 & 3 prefill chunks excluded!
            self.assertEqual(rep_dec["trace_summary"]["target_evals_analyzed"], 4)
            self.assertEqual(rep_dec["trace_summary"]["median_batch_size"], 4)
            self.assertLess(rep_dec["mece_waterfall"]["mece_conservation_err_us"], 1e-6)

    def test_bug_d_decode_excludes_prefill_bridge_and_idle_pause_with_exact_mece(self) -> None:
        raw_sil = _make_p52_silicon_v2()
        with tempfile.TemporaryDirectory() as td:
            recs: list[dict[str, Any]] = []
            t = 0.0
            unit_b = 8192

            def add_eval(tok: int, batch_size: int, dur_us: float, gap_after_us: float) -> None:
                nonlocal t
                recs.append({
                    "op_idx": 0, "op_name": "cpu_split_0:inp_embd", "op_type": "CPU_SPLIT", "backend": "CPU",
                    "host_start_us": t, "host_end_us": t + 20.0,
                    "bytes_read": 32_000_000, "bytes_written": unit_b * batch_size,
                    "layer_id": -1, "token_idx": tok, "split_id": 0,
                })
                recs.append({
                    "op_idx": 1, "op_name": "attn-0", "op_type": "MUL_MAT", "backend": "CUDA0",
                    "host_start_us": t + 25.0, "host_end_us": t + 45.0,
                    "gpu_start_us": t + 25.0, "gpu_end_us": t + dur_us,
                    "bytes_read": 100_000_000, "bytes_written": 8192 * batch_size,
                    "layer_id": 0, "token_idx": tok, "split_id": 1,
                })
                t += dur_us + gap_after_us

            # Warmup (skipped)
            add_eval(0, 1, 20000.0, 5000.0)
            # Request 1 steady decode: 3 evals separated by 5.0 ms gaps
            add_eval(1, 4, 25000.0, 5000.0)
            add_eval(2, 4, 25000.0, 5000.0)
            add_eval(3, 4, 25000.0, 15000.0)
            # Mid-session excluded target_prefill (B=32, 500 ms!) sitting between Req 1 and Req 2
            add_eval(4, 32, 500000.0, 15000.0)
            # Request 2 steady decode: 2 evals separated by 5.0 ms, then 600 ms HTTP idle pause, then 2 more evals
            add_eval(5, 4, 25000.0, 5000.0)
            add_eval(6, 4, 25000.0, 600000.0)  # 600 ms inter-request idle (> max(200 ms, 5 * 25 ms))
            add_eval(7, 4, 25000.0, 5000.0)
            add_eval(8, 4, 25000.0, 0.0)

            tr_p = _write_jsonl(Path(td) / "bridge_idle.jsonl", recs)

            rep_dec = diagnose_session(
                silicon_path=raw_sil, trace_path=tr_p, skip_warmup_evals=1, eval_kind="decode",
            )
            wf = rep_dec["mece_waterfall"]
            ts = rep_dec["trace_summary"]
            # Exact MECE conservation (< 1e-6 us) and pct sum == 100%
            self.assertLess(wf["mece_conservation_err_us"], 1e-6)
            for k in MECE_KEYS:
                self.assertGreaterEqual(wf["buckets_us"][k], 0.0)
            self.assertAlmostEqual(sum(wf["pct_of_total"].values()), 100.0, delta=0.1)

            # 7 analyzed decode evals (tok 1,2,3,5,6,7,8): 4 true 5.0 ms intra-request gaps = 20.0 ms / 7 = 2.857 ms/eval
            # Excluded span = (15 + 500 + 15) ms prefill bridge + 600 ms idle pause = 1130.0 ms!
            self.assertEqual(ts["target_evals_analyzed"], 7)
            self.assertAlmostEqual(wf["sub_buckets_ms_per_eval"]["L4_inter_eval_gap"], 20.0 / 7.0, places=2)
            self.assertAlmostEqual(wf["excluded_inter_segment_ms"], 1130.0, places=1)
            self.assertAlmostEqual(ts["excluded_span_ms"], 1130.0, places=1)

            # Under eval_kind="auto", prefill eval is included (no excluded prefill bridge) and idle pause stays counted
            rep_auto = diagnose_session(
                silicon_path=raw_sil, trace_path=tr_p, skip_warmup_evals=1, eval_kind="auto",
            )
            self.assertEqual(rep_auto["trace_summary"]["target_evals_analyzed"], 8)
            self.assertEqual(rep_auto["mece_waterfall"]["excluded_inter_segment_ms"], 0.0)
            self.assertLess(rep_auto["mece_waterfall"]["mece_conservation_err_us"], 1e-6)

            # Pure ASCII / zero-PII serialization check
            js = json.dumps(rep_dec, allow_nan=False)
            self.assertNotIn("\u2014", js)
            self.assertNotIn("\u2013", js)
            self.assertNotIn("/home/", js)
            asc = diagnose_report_to_ascii(rep_dec, max_width=74)
            for ln in asc.splitlines():
                self.assertLessEqual(len(ln), 74)
                self.assertNotIn("\u2014", ln)
                self.assertNotIn("\u2013", ln)

    def test_copy_wgt_boundary_only_excludes_intra_split_gpu_launch_gaps(self) -> None:
        raw_sil = _make_p52_silicon_v2()
        silicon = SiliconModel.from_silicon_json(raw_sil)
        with tempfile.TemporaryDirectory() as td:
            recs: list[dict[str, Any]] = []
            # Split 0 drains 10 tiny GPU ops with 2.2 us intra-split launch gaps (9 * 2.2 = 19.8 us)
            cur = 0.0
            for i in range(10):
                recs.append({
                    "op_idx": i, "op_name": f"attn_op_{i}-0", "op_type": "ADD", "backend": "CUDA0",
                    "host_start_us": i * 2.0, "host_end_us": i * 2.0 + 1.5,
                    "gpu_start_us": cur, "gpu_end_us": cur + 10.0,
                    "bytes_read": 65536, "bytes_written": 65536,
                    "layer_id": 0, "split_id": 0, "token_idx": 0,
                })
                cur += 12.2 if i < 9 else 10.0
            sp0_end = cur  # 10 * 10 + 9 * 2.2 = 119.8 us
            # Host enters copy_wgt for split 1 early (at t=20.0 us) while split 0 is still draining,
            # then adds a genuine 25.0 us split-boundary dead bubble [sp0_end, sp0_end + 25.0].
            recs.append({
                "record_type": "meta", "phase": "copy_wgt",
                "host_start_us": 20.0, "host_end_us": sp0_end + 25.0,
                "split_id": 1, "token_idx": 0,
            })
            # Split 1 first GPU op begins after the genuine 25.0 us split-boundary dead gap
            recs.append({
                "op_idx": 10, "op_name": "ffn_moe_gate-0", "op_type": "MUL_MAT_ID", "backend": "CUDA0",
                "host_start_us": sp0_end + 25.0, "host_end_us": sp0_end + 27.0,
                "gpu_start_us": sp0_end + 25.0, "gpu_end_us": sp0_end + 125.0,
                "bytes_read": 10_000_000, "bytes_written": 16384,
                "layer_id": 0, "split_id": 1, "token_idx": 0,
            })
            tr_p = _write_jsonl(Path(td) / "boundary_wgt.jsonl", recs)
            ev_map, meta_map = parse_prof2_trace(tr_p)
            ed = decompose_eval_mece(ev_map[0], meta_map.get(0, ()), silicon, raw_sil, {})
            sb = ed["sub_buckets_us"]
            self.assertLess(ed["mece_err_us"], 1e-6)
            # Only the genuine 25.0 us split-boundary dead gap is L3_copy_wgt;
            # all 9 * 2.2 = 19.8 us intra-split GPU gaps remain L2_launch_ctrl!
            self.assertAlmostEqual(sb["L3_copy_wgt"], 25.0, delta=0.05)
            self.assertAlmostEqual(sb["L2_launch_ctrl"], 19.8, delta=0.05)

    def test_dual_dispatch_gpu_moe_shadow_overlap_without_shexp_and_prof2_bracket(self) -> None:
        raw_sil = _make_p52_silicon_v2()
        silicon = SiliconModel.from_silicon_json(raw_sil)
        with tempfile.TemporaryDirectory() as td:
            recs: list[dict[str, Any]] = []
            op_i = 0
            cur = 0.0
            sp = 0
            # 4 non-shexp hybrid MoE layers: 3 GPU ops/layer (> 8 total) + concurrent CPU_SPLIT
            for lid in range(4):
                # Non-MoE GPU attention split (serial)
                recs.append({
                    "op_idx": op_i, "op_name": f"attn_qkv-{lid}", "op_type": "MUL_MAT", "backend": "CUDA0",
                    "host_start_us": cur, "host_end_us": cur + 10.0,
                    "gpu_start_us": cur, "gpu_end_us": cur + 1000.0,
                    "bytes_read": 60_000_000, "bytes_written": 16384,
                    "layer_id": lid, "split_id": sp, "token_idx": 0,
                })
                op_i += 1
                recs.append({
                    "op_idx": op_i, "op_name": f"attn_norm-{lid}", "op_type": "RMS_NORM", "backend": "CUDA0",
                    "host_start_us": cur + 10.0, "host_end_us": cur + 12.0,
                    "gpu_start_us": cur + 1002.0, "gpu_end_us": cur + 1012.0,
                    "bytes_read": 32768, "bytes_written": 32768,
                    "layer_id": lid, "split_id": sp, "token_idx": 0,
                })
                op_i += 1
                sp += 1
                cur += 1020.0
                # Dual-dispatch GPU MoE MUL_MAT_ID (split sp) overlapped with CPU MoE (split sp + 1)
                recs.append({
                    "op_idx": op_i, "op_name": f"ffn_moe_up-{lid}", "op_type": "MUL_MAT_ID", "backend": "CUDA0",
                    "host_start_us": cur, "host_end_us": cur + 10.0,
                    "gpu_start_us": cur, "gpu_end_us": cur + 600.0,
                    "bytes_read": 40_000_000, "bytes_written": 16384,
                    "layer_id": lid, "split_id": sp, "token_idx": 0,
                })
                op_i += 1
                recs.append({
                    "op_idx": op_i, "op_name": f"cpu_split_{sp + 1}:node_{op_i}", "op_type": "CPU_SPLIT",
                    "backend": "CPU",
                    "host_start_us": cur + 20.0, "host_end_us": cur + 920.0,
                    "bytes_read": 40_000_000, "bytes_written": 16384,
                    "layer_id": lid, "split_id": sp + 1, "token_idx": 0,
                })
                op_i += 1
                sp += 2
                cur += 940.0

            tr_p = _write_jsonl(Path(td) / "dual_moe_no_shexp.jsonl", recs)
            ev_map, meta_map = parse_prof2_trace(tr_p)
            ed = decompose_eval_mece(ev_map[0], meta_map.get(0, ()), silicon, raw_sil, {})
            wc = ed["workload_counters"]
            self.assertTrue(wc["overlap_gpu_cpu"])
            self.assertEqual(wc["n_gpu_launches"], 12)
            # Without shexp ops, dual-dispatch GPU MUL_MAT_ID must still populate shadow overlap (>= 0.18, not 0.03)
            self.assertGreaterEqual(wc["gpu_overlap_shadow_frac"], 0.18)
            self.assertLessEqual(wc["gpu_overlap_shadow_frac"], 0.45)

            gb = compute_gray_box_residual([ed], silicon, raw_sil)
            expected_bracket_ms = round(12.0 * 0.89 / 1000.0, 3)
            self.assertAlmostEqual(gb["prof2_event_bracket_est_ms"], expected_bracket_ms, places=3)
            # Ensure diagnostic prof2 bracket is NOT leaked into production t_hat
            direct_pred = predict_hybrid_step(
                silicon,
                gpu_bytes=wc["gpu_bytes"],
                gpu_weight_bytes=wc["gpu_weight_bytes"],
                cpu_bytes=wc["cpu_bytes"],
                cpu_compute_bytes=wc["cpu_compute_bytes"],
                pcie_act_bytes=wc["pcie_act_bytes"],
                n_pcie_xfers=wc["n_pcie_xfers"],
                dma_upload_bytes=wc["dma_upload_bytes"],
                n_dma_uploads=wc["n_dma_uploads"],
                n_gpu_launches=wc["n_gpu_launches"],
                n_small_gpu_ops=wc["n_small_gpu_ops"],
                n_cpu_splits=wc["n_cpu_splits"],
                batch_size=wc["batch_size"],
                gpu_overlap_shadow_frac=wc["gpu_overlap_shadow_frac"],
                use_cuda_graph=wc["use_cuda_graph"],
                overlap_gpu_cpu=wc["overlap_gpu_cpu"],
                defer_dma_after_cpu=wc["defer_dma_after_cpu"],
            )
            self.assertAlmostEqual(gb["mean_t_hat_ms"], direct_pred["overlapped_us"] / 1000.0, places=3)


if __name__ == "__main__":
    unittest.main()
