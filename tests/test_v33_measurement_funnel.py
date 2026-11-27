"""TDD regression suite for v3.3 Tier-1/Tier-2 measurement funnel & analytical physics upgrades:

- stats_gate.py: build_balanced_ab_schedule() (symmetric AB/BA/BA/AB + odd-N warning) and
  check_first_arm_position_bias() (within-pair position effect & schedule bias diagnostics).
- perf_gate.py: build_context_ladder() (full logarithmic ladder + 95% ctx edge),
  build_prefill_sweep(), read_proc_majflt(), check_page_cache_headroom(), and
  build_measurement_funnel_config() (Tier-1 vs Tier-2, warmup >= 128 T2 floor, 500 ms
  observer-safe VRAM polling, temp_vendor_probe config).
- dag_solver.py: opt-in Layer-0 moe_router_sync_us() (19.18 us/layer on P52) and
  predict_long_context_kv_scan_us() (O(L) GPU/CPU Hybrid-ISWA KV scan + BT=1 B*L re-read bug).
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from orion_opt_lab.dag_solver import (
    SiliconModel,
    moe_router_sync_us,
    predict_hybrid_step,
    predict_long_context_kv_scan_us,
)
from orion_opt_lab.perf_gate import (
    DEFAULT_PREFILL_SWEEP,
    DEFAULT_VRAM_POLL_INTERVAL_MS,
    FULL_CONTEXT_LADDER_POINTS,
    MIN_WARMUP_TOKENS_T2_FLOOR,
    build_context_ladder,
    build_measurement_funnel_config,
    build_prefill_sweep,
    check_page_cache_headroom,
    read_proc_majflt,
)
from orion_opt_lab.stats_gate import (
    build_balanced_ab_schedule,
    check_first_arm_position_bias,
)


def _make_p52_silicon_model(*, is_uma: bool = False) -> SiliconModel:
    return SiliconModel(
        bw_gpu_gbps=88.086,
        bw_cpu_gbps=30.369,
        bw_cpu_knee_gbps=20.315,
        bw_cpu_copy_gbps=21.985,
        alpha_us=6.9106,
        beta_h2d_gbps=12.826,
        beta_d2h_gbps=13.0,
        beta_h2d_pageable_gbps=10.333,
        k_cpu_dma=0.852,
        k_dma_cpu=0.988,
        d2h_flag_us=6.443,
        t_sync_us=0.257,
        o_s_stream_us=1.078,
        g_stream_us=1.302,
        o_s_graph_us=0.681,
        g_graph_us=0.577,
        l_plus_or_us=5.5281,
        is_uma=is_uma,
        gpu_cc_major=6,
        gpu_sm_count=4,
    )


class TestV33MeasurementFunnel(unittest.TestCase):
    def test_balanced_ab_schedule_4pair_palindrome_and_odd_imbalance_warning(self) -> None:
        s4 = build_balanced_ab_schedule(4)
        self.assertEqual(s4["orders"], ["AB", "BA", "BA", "AB"])
        self.assertEqual(s4["schedule_str"], "AB/BA/BA/AB")
        self.assertEqual(s4["arm_pairs"], [("OFF", "ON"), ("ON", "OFF"), ("ON", "OFF"), ("OFF", "ON")])
        self.assertEqual(s4["n_ab_first"], 2)
        self.assertEqual(s4["n_ba_first"], 2)
        self.assertTrue(s4["first_arm_balanced"])
        self.assertFalse(s4["first_arm_imbalance_warning"])
        self.assertEqual(s4["first_arm_balance_ratio"], 1.0)
        self.assertEqual(s4["linear_trend_balance_score"], 0.0)
        self.assertIsNone(s4["warning"])

        # Mirror start_with="BA"
        s4_ba = build_balanced_ab_schedule(4, start_with="ON->OFF")
        self.assertEqual(s4_ba["schedule_str"], "BA/AB/AB/BA")
        self.assertTrue(s4_ba["first_arm_balanced"])
        self.assertEqual(s4_ba["linear_trend_balance_score"], 0.0)

        # Even schedules stay 50/50 balanced; multiples of 4 also cancel linear trend
        for even_n in (2, 6, 8):
            se = build_balanced_ab_schedule(even_n)
            self.assertTrue(se["first_arm_balanced"])
            self.assertFalse(se["first_arm_imbalance_warning"])
            self.assertEqual(se["n_ab_first"], even_n // 2)
            self.assertEqual(se["n_ba_first"], even_n // 2)
            if even_n % 4 == 0:
                self.assertEqual(se["linear_trend_balance_score"], 0.0)

        # Odd 3-pair schedule explicitly warns on first-arm imbalance (2/3 OFF first)
        s3 = build_balanced_ab_schedule(3)
        self.assertEqual(s3["schedule_str"], "AB/BA/AB")
        self.assertFalse(s3["first_arm_balanced"])
        self.assertTrue(s3["first_arm_imbalance_warning"])
        self.assertEqual(s3["n_ab_first"], 2)
        self.assertEqual(s3["n_ba_first"], 1)
        self.assertIsNotNone(s3["warning"])
        self.assertIn("AB/BA/BA/AB", str(s3["warning"]))

        with self.assertRaises(ValueError):
            build_balanced_ab_schedule(0)

    def test_first_arm_position_bias_detection_and_debiasing(self) -> None:
        # True effect = 0.0%, within-pair first-arm penalty = +3.6% (AB inflated +3.6, BA depressed -3.6)
        diag_odd = check_first_arm_position_bias([3.6, -3.6, 3.6], ["OFF->ON", "ON->OFF", "OFF->ON"])
        self.assertFalse(diag_odd["first_arm_balanced"])
        self.assertAlmostEqual(diag_odd["within_pair_position_effect_pct"], 3.6, places=4)
        self.assertAlmostEqual(diag_odd["ab_minus_ba_gap_pct"], 7.2, places=4)
        self.assertAlmostEqual(diag_odd["raw_mean_delta_pct"], 1.2, places=4)
        self.assertAlmostEqual(diag_odd["debiased_mean_delta_pct"], 0.0, places=4)
        self.assertAlmostEqual(diag_odd["induced_schedule_bias_pct"], 1.2, places=4)
        self.assertTrue(diag_odd["position_bias_warning"])
        self.assertTrue(diag_odd["schedule_imbalance_contaminated"])

        # Same position effect under symmetric AB/BA/BA/AB cancels cleanly (induced_bias == 0.0)
        diag_bal = check_first_arm_position_bias([3.6, -3.6, -3.6, 3.6], ["AB", "BA", "BA", "AB"])
        self.assertTrue(diag_bal["first_arm_balanced"])
        self.assertAlmostEqual(diag_bal["within_pair_position_effect_pct"], 3.6, places=4)
        self.assertAlmostEqual(diag_bal["raw_mean_delta_pct"], 0.0, places=4)
        self.assertAlmostEqual(diag_bal["debiased_mean_delta_pct"], 0.0, places=4)
        self.assertAlmostEqual(diag_bal["induced_schedule_bias_pct"], 0.0, places=4)
        self.assertTrue(diag_bal["position_bias_warning"])
        self.assertFalse(diag_bal["schedule_imbalance_contaminated"])

        # Clean low-bias real win (+5.0% across both orders)
        diag_clean = check_first_arm_position_bias([5.2, 4.9, 5.1, 4.8], ["AB", "BA", "BA", "AB"])
        self.assertFalse(diag_clean["position_bias_warning"])
        self.assertFalse(diag_clean["schedule_imbalance_contaminated"])
        self.assertAlmostEqual(diag_clean["debiased_mean_delta_pct"], 5.0, places=4)

        # Single-order schedule cannot separate position bias
        diag_single = check_first_arm_position_bias([2.0, 2.2], ["AB", "AB"])
        self.assertTrue(diag_single["schedule_imbalance_contaminated"])
        self.assertIsNone(diag_single["debiased_mean_delta_pct"])

    def test_context_ladder_logarithmic_and_95pct_edge_and_prefill_sweep(self) -> None:
        self.assertEqual(
            FULL_CONTEXT_LADDER_POINTS,
            (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144),
        )
        # 128K context with 95% edge (124518)
        lad_128k = build_context_ladder(131072)
        self.assertEqual(lad_128k, [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 124518])
        self.assertTrue(all(x < 131072 for x in lad_128k))

        # 256K context with 95% edge (249036)
        lad_256k = build_context_ladder(262144)
        self.assertEqual(lad_256k, [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 249036])

        # Exact 10-point logarithmic cap when include_edge_95pct=False
        lad_full_raw = build_context_ladder(262144, include_edge_95pct=False)
        self.assertEqual(lad_full_raw, list(FULL_CONTEXT_LADDER_POINTS))

        # Small context still yields a valid 95% edge point
        self.assertEqual(build_context_ladder(512), [486])

        # Prefill sweep defaults & capping
        self.assertEqual(build_prefill_sweep(), list(DEFAULT_PREFILL_SWEEP))
        self.assertEqual(build_prefill_sweep(), [64, 128, 512, 2048, 8192])
        self.assertEqual(build_prefill_sweep(max_prompt_tokens=1024), [64, 128, 512])

        with self.assertRaises(ValueError):
            build_context_ladder(0)
        with self.assertRaises(ValueError):
            build_prefill_sweep(max_prompt_tokens=0)

    def test_proc_majflt_parsing_and_page_cache_headroom(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Linux /proc/<pid>/stat with spaces and nested parens in comm; field 12 (majflt) = 427
            stat_line = (
                "12345 (llama-server (w5)) S 1 12345 12345 0 -1 4194304 "
                "98765 0 427 3 100 50 0 0 20 0 8 0 9999\n"
            )
            p = Path(td) / "stat"
            p.write_text(stat_line, encoding="utf-8")
            self.assertEqual(read_proc_majflt(stat_path=p), 427)
            self.assertIsNone(read_proc_majflt(stat_path=Path(td) / "missing_stat"))

        # Live self-PID read works on Linux and returns non-negative int
        live_val = read_proc_majflt()
        if Path("/proc/self/stat").exists():
            self.assertIsInstance(live_val, int)
            self.assertGreaterEqual(int(live_val), 0)

        # Page-cache headroom: Qwen3.6 tight-RAM thrash case vs healthy headroom
        thrash = check_page_cache_headroom(model_gib=19.5, cache_ram_gib=4.0, avail_ram_gib=20.5)
        self.assertEqual(thrash["status"], "THRASH_RISK")
        self.assertTrue(thrash["thrash_risk"])
        self.assertAlmostEqual(thrash["deficit_gib"], 4.0, places=2)
        self.assertLess(thrash["estimated_resident_fraction"], 0.85)
        self.assertEqual(thrash["recommended_cache_ram_gib"], 0.0)

        ok = check_page_cache_headroom(model_gib=5.0, cache_ram_gib=1.0, avail_ram_gib=24.0)
        self.assertEqual(ok["status"], "OK")
        self.assertFalse(ok["thrash_risk"])
        self.assertEqual(ok["deficit_gib"], 0.0)
        self.assertEqual(ok["estimated_resident_fraction"], 1.0)

    def test_measurement_funnel_tier1_and_tier2_configs(self) -> None:
        t1 = build_measurement_funnel_config("tier1", ctx_size=32768, warmup_tokens=30)
        self.assertEqual(t1["tier"], "tier1_fast_gate")
        self.assertEqual(t1["ab_schedule"]["schedule_str"], "AB/BA/BA/AB")
        self.assertEqual(t1["warmup_tokens"], MIN_WARMUP_TOKENS_T2_FLOOR)
        self.assertTrue(t1["warmup_clamped_to_t2_floor"])
        self.assertEqual(t1["vram_poll_interval_ms"], DEFAULT_VRAM_POLL_INTERVAL_MS)
        self.assertTrue(t1["observer_safe_polling"])
        self.assertTrue(t1["temp_vendor_probe"]["enabled"])
        self.assertEqual(t1["temp_vendor_probe"]["temperature"], 0.1)

        t2 = build_measurement_funnel_config(
            "tier2",
            ctx_size=131072,
            warmup_tokens=256,
            vram_poll_interval_ms=100,
            temp_vendor_probe={"temperature": 1.0, "top_k": 0},
        )
        self.assertEqual(t2["tier"], "tier2_deep_characterization")
        self.assertEqual(t2["warmup_tokens"], 256)
        self.assertFalse(t2["warmup_clamped_to_t2_floor"])
        self.assertFalse(t2["observer_safe_polling"])
        self.assertEqual(t2["context_ladder"][-1], 124518)
        self.assertEqual(t2["prefill_sweep"], [64, 128, 512, 2048, 8192])
        self.assertEqual(t2["temp_vendor_probe"]["temperature"], 1.0)
        self.assertEqual(t2["temp_vendor_probe"]["top_k"], 0)
        # Strict JSON serialization safety
        json.dumps({"t1": t1, "t2": t2}, allow_nan=False)

    def test_dag_solver_v33_router_sync_and_long_context_kv_scan_with_bt1_bug(self) -> None:
        p52 = _make_p52_silicon_model(is_uma=False)
        uma = _make_p52_silicon_model(is_uma=True)

        # Exact Layer-0 router sync: 19.1786 us/layer on P52 (48 layers -> 920.57 us = 0.921 ms)
        per_l = moe_router_sync_us(p52, n_moe_router_syncs=1, n_experts=128)
        self.assertAlmostEqual(per_l, 19.1786, places=2)
        tot_48 = moe_router_sync_us(p52, n_moe_router_syncs=48, n_experts=128)
        self.assertAlmostEqual(tot_48, 48.0 * per_l, places=2)
        self.assertEqual(moe_router_sync_us(uma, n_moe_router_syncs=48, n_experts=128), 0.0)
        self.assertEqual(moe_router_sync_us(p52, n_moe_router_syncs=0, n_experts=128), 0.0)

        # Opt-in backward compatibility: default predict_hybrid_step has t_sync_router_us == 0 and t_kv_scan == 0
        base = predict_hybrid_step(
            p52,
            gpu_bytes=800_000_000.0,
            cpu_bytes=500_000_000.0,
            n_gpu_launches=100,
            n_cpu_splits=16,
            overlap_gpu_cpu=True,
        )
        self.assertEqual(base["t_sync_router_us"], 0.0)
        self.assertEqual(base["t_kv_scan_total_us"], 0.0)

        with_router = predict_hybrid_step(
            p52,
            gpu_bytes=800_000_000.0,
            cpu_bytes=500_000_000.0,
            n_gpu_launches=100,
            n_cpu_splits=16,
            overlap_gpu_cpu=True,
            n_moe_router_syncs=48,
            n_experts=128,
        )
        self.assertAlmostEqual(with_router["t_sync_router_us"], tot_48, places=2)
        self.assertAlmostEqual(with_router["overlapped_us"] - base["overlapped_us"], tot_48, places=1)

        # Long-context O(L) KV scan: Hybrid CPU Global KV at 128K with BT=1 B*L bug vs tiled BT=8
        kv_128k_bt1 = predict_long_context_kv_scan_us(
            p52,
            ctx_len=131072,
            n_kv_layers_cpu=8,
            n_kv_heads=4,
            head_dim=128,
            bytes_per_elem=2.0,
            batch_size=3,
            bt_verify_split=1,
        )
        # 2 * 4 * 128 * 2 = 2048 B/tok/layer * 8 layers * 131072 = 2,147,483,648 B (2.0 GiB per query)
        self.assertEqual(kv_128k_bt1["bytes_per_tok_layer"], 2048.0)
        self.assertEqual(kv_128k_bt1["cpu_kv_bytes_1tok"], 2_147_483_648.0)
        self.assertEqual(kv_128k_bt1["cpu_kv_reread_mult"], 3.0)
        self.assertEqual(kv_128k_bt1["cpu_kv_bytes_total"], 3.0 * 2_147_483_648.0)
        self.assertTrue(kv_128k_bt1["cpu_kv_exceeds_l3"])
        self.assertTrue(kv_128k_bt1["bt1_reread_bug"])
        self.assertAlmostEqual(
            kv_128k_bt1["bt1_excess_cpu_kv_us"],
            2.0 * kv_128k_bt1["t_cpu_kv_tiled_us"],
            places=1,
        )

        # Tiled BT=8 eliminates the B*L re-read multiplier completely
        kv_128k_tiled = predict_long_context_kv_scan_us(
            p52,
            ctx_len=131072,
            n_kv_layers_cpu=8,
            n_kv_heads=4,
            head_dim=128,
            bytes_per_elem=2.0,
            batch_size=3,
            bt_verify_split=8,
        )
        self.assertFalse(kv_128k_tiled["bt1_reread_bug"])
        self.assertEqual(kv_128k_tiled["cpu_kv_reread_mult"], 1.0)
        self.assertEqual(kv_128k_tiled["bt1_excess_cpu_kv_us"], 0.0)
        self.assertLess(kv_128k_tiled["t_cpu_kv_us"], kv_128k_bt1["t_cpu_kv_us"] / 2.5)

        # Short context (256 tokens) fits cleanly inside 9 MiB L3 cache
        kv_short = predict_long_context_kv_scan_us(
            p52, ctx_len=256, n_kv_layers_cpu=8, n_kv_heads=4, head_dim=128, bytes_per_elem=2.0,
        )
        self.assertFalse(kv_short["cpu_kv_exceeds_l3"])

        # GPU Hybrid-ISWA (SWA capped at 512 + Global O(L)) wired cleanly into predict_hybrid_step()
        kv_gpu_iswa = predict_long_context_kv_scan_us(
            p52,
            ctx_len=131072,
            n_kv_layers_gpu=5,
            n_swa_layers_gpu=30,
            swa_window=512,
            n_kv_heads=1,
            head_dim=512,
            bytes_per_elem=2.0,
        )
        expected_gpu_bytes = (5 * 131072 + 30 * 512) * (2 * 1 * 512 * 2)
        self.assertEqual(kv_gpu_iswa["gpu_kv_bytes"], float(expected_gpu_bytes))
        self.assertGreater(kv_gpu_iswa["t_gpu_kv_us"], 15_000.0)

        dense_base = predict_hybrid_step(p52, gpu_bytes=800_000_000.0, cpu_bytes=0.0, overlap_gpu_cpu=False)
        dense_long = predict_hybrid_step(
            p52, gpu_bytes=800_000_000.0, cpu_bytes=0.0, overlap_gpu_cpu=False, kv_scan=kv_gpu_iswa,
        )
        self.assertAlmostEqual(dense_long["t_kv_scan_gpu_us"], kv_gpu_iswa["t_gpu_kv_us"], places=2)
        self.assertAlmostEqual(
            dense_long["serial_us"] - dense_base["serial_us"],
            kv_gpu_iswa["t_gpu_kv_us"],
            places=1,
        )


if __name__ == "__main__":
    unittest.main()
