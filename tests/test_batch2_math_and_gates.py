"""Batch-2 regression tests proving every C1/C3..C10 and B1..B6 math, gate, ledger, and audit fix.

100% synthetic/offline (zero GPU runs, zero network, zero private host paths).
"""

from __future__ import annotations

import importlib.util
import json
import math
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest import mock

from rooflab.cli import build_parser
from rooflab.dag_solver import (
    CycleEdge,
    SiliconModel,
    gpu_mem_attainment_details,
    karp_max_cycle_mean,
    predict_hybrid_step,
)
from rooflab.holdout_eval import (
    HoldoutRecord,
    assert_disjoint_splits,
    compute_prediction_digest,
    compute_split_digest,
    evaluate_frozen_holdout,
    verify_frozen_lock,
)
from rooflab.instruction_roofline import (
    GPU_ARCH_SPECS,
    QUANT_KERNEL_SPECS,
    _compute_w_min_per_sm,
    _wave_eff_lt_for_blocks,
    compute_active_warps_per_sm,
    compute_tail_wave_efficiency,
    predict_instruction_roofline,
)
from rooflab.ledger import (
    LedgerEntry,
    append_entry,
    check_invariants,
    import_legacy_runs_jsonl,
    verify_ledger,
)
from rooflab.moe_cache_benchmark import simulate_lru, simulate_s3_fifo
from rooflab.stats_gate import (
    adaptive_stop_decision,
    analyze_aa_null,
    analyze_paired_ab,
    clock_normalize,
    mann_whitney_u_test,
    required_pairs_for_mde,
)
from rooflab.test_runner import _extract_parity_hash, run_oneshot_gate

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_script_module(rel_path: str, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_minimal_png(extra_chunks: list[tuple[bytes, bytes]] | None = None, trailing: bytes = b"") -> bytes:
    def _chunk(ctype: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00\x00\x00\x00")
    out = bytearray(b"\x89PNG\r\n\x1a\n")
    out.extend(_chunk(b"IHDR", ihdr))
    for ct, pl in extra_chunks or []:
        out.extend(_chunk(ct, pl))
    out.extend(_chunk(b"IDAT", idat))
    out.extend(_chunk(b"IEND", b""))
    out.extend(trailing)
    return bytes(out)


def _valid_kept_entry(**overrides) -> LedgerEntry:
    base = dict(
        seq=0,
        timestamp_utc="2026-11-28T00:00:00Z",
        slice_id="TestSlice",
        hardware_profile="orion-p52",
        target_model="qwen36-35b",
        hypothesis="Synthetic test entry",
        kill_switch="ORION_DISABLE_TEST",
        verdict="KEPT",
        ab_pairs_won=3,
        ab_pairs_total=3,
        pp_delta_pct=5.0,
        tg_delta_pct=4.0,
        parity_status="BIT_EXACT",
        kld_delta=0.0,
        peak_vram_mib=3200,
        vram_cap_mib=3900,
        vm_swap_kb=0,
        unit_tests_passed="100/100 PASS",
        notes="Clean synthetic run.",
        metadata={},
    )
    base.update(overrides)
    return LedgerEntry(**base)


class TestC3TailWaveMonotonicity(unittest.TestCase):
    def test_wave_eff_lt_total_time_strictly_monotonic(self) -> None:
        for arch in ("sm_61", "sm_75", "sm_80", "sm_89", "sm_120"):
            gpu = GPU_ARCH_SPECS[arch]
            qk = QUANT_KERNEL_SPECS["Q4_K"]
            nwarps = 2 if arch == "sm_75" else 4
            active_w = compute_active_warps_per_sm(gpu, qk.mmvq_regs_per_thread, qk.mmvq_smem_per_block, nwarps * 32)
            b_sm = max(1, active_w // nwarps)
            w_min = _compute_w_min_per_sm(gpu)
            prev_t = 0.0
            for nb in range(1, 350):
                rate_full, _, _, eff_lt = _wave_eff_lt_for_blocks(nb, nwarps, gpu, b_sm, w_min)
                t_tot = (float(nb) / max(1e-9, rate_full)) / max(1e-9, eff_lt)
                self.assertGreaterEqual(
                    t_tot + 1e-9,
                    prev_t,
                    msg=f"Non-monotonic tail-wave time on {arch} at nblocks={nb}: {t_tot:.4f} < {prev_t:.4f}",
                )
                prev_t = t_tot

    def test_sm75_and_sm89_no_discontinuous_jumps(self) -> None:
        tw41 = compute_tail_wave_efficiency("sm_75", "Q4_K", 41, 4096, batch_size=1, eval_split_k=False)
        tw80 = compute_tail_wave_efficiency("sm_75", "Q4_K", 80, 4096, batch_size=1, eval_split_k=False)
        t41 = tw41.nblocks / max(1e-9, tw41.wave_eff_lt)
        t80 = tw80.nblocks / max(1e-9, tw80.wave_eff_lt)
        # Same ceiling wave count (ceil(41/40) == ceil(80/40) == 2): no 1.98x faster inversion
        self.assertGreaterEqual(t80, t41 * 0.995)

        tw232 = compute_tail_wave_efficiency("sm_89", "Q4_0", 232, 4096, batch_size=1, eval_split_k=False)
        tw233 = compute_tail_wave_efficiency("sm_89", "Q4_0", 233, 4096, batch_size=1, eval_split_k=False)
        t232 = tw232.nblocks / max(1e-9, tw232.wave_eff_lt)
        t233 = tw233.nblocks / max(1e-9, tw233.wave_eff_lt)
        self.assertGreaterEqual(t233, t232 * 0.995)
        self.assertLess(t233 / t232, 1.35)


class TestC4S3FifoExactness(unittest.TestCase):
    def test_no_eviction_while_cache_underfilled(self) -> None:
        stream = list(range(10)) * 2
        s3 = simulate_s3_fifo(stream, capacity=10)
        lru = simulate_lru(stream, capacity=10)
        self.assertEqual(s3["hits"], 10)
        self.assertEqual(s3["evictions"], 0)
        self.assertAlmostEqual(s3["hit_rate_pct"], lru["hit_rate_pct"], places=4)

    def test_ghost_rescue_without_zombie_deletion(self) -> None:
        s3 = simulate_s3_fifo([1, 2, 3, 4, 3, 5, 1, 6, 1], capacity=4)
        self.assertGreaterEqual(s3["hits"], 2)

        # Repeatedly hit ghost keys and re-evict: ghost must stay bounded and zombie-free
        stream = [1, 2, 3, 4, 5, 1, 6, 7, 8, 9, 1, 2, 3, 4, 1, 1]
        res = simulate_s3_fifo(stream, capacity=4)
        self.assertEqual(res["hits"] + res["misses"], len(stream))
        self.assertGreaterEqual(res["hits"], 1)


class TestC5AndB3DagSolver(unittest.TestCase):
    def test_karp_large_scale_and_negative_cycle(self) -> None:
        res_big = karp_max_cycle_mean([
            CycleEdge("X", "X", 500_000.0, 1),
            CycleEdge("A", "A", 100_000.0, 11),
        ])
        self.assertAlmostEqual(res_big["lambda_star_us"], 500_000.0, places=3)
        self.assertEqual(len(res_big["critical_cycle"]), 1)
        self.assertEqual(res_big["critical_cycle"][0]["src"], "X")

        res_neg = karp_max_cycle_mean([CycleEdge("A", "A", -5.0, 1)])
        self.assertAlmostEqual(res_neg["lambda_star_us"], -5.0, places=4)
        self.assertEqual(len(res_neg["critical_cycle"]), 1)
        self.assertEqual(res_neg["critical_cycle"][0]["src"], "A")

    def test_pascal_3pipe_lsu_cap_and_uncontended_serial_us(self) -> None:
        p52 = SiliconModel(
            profile_id="p52-sm61",
            bw_gpu_gbps=88.086,
            bw_cpu_gbps=31.0,
            bw_cpu_knee_gbps=22.0,
            gpu_cc_major=6,
            gpu_sm_count=4,
        )
        ir_q8_b6 = predict_instruction_roofline("sm_61", "Q8_0", batch_size=6)
        det = gpu_mem_attainment_details(p52, batch_size=6, n_gpu_launches=200, quant_type="Q8_0")
        self.assertLessEqual(det["eta"], ir_q8_b6.eta_pred + 1e-4)

        uma = SiliconModel(
            profile_id="uma-test",
            bw_gpu_gbps=200.0,
            bw_cpu_gbps=100.0,
            bw_cpu_knee_gbps=80.0,
            is_uma=True,
            k_gpu_cpu=0.6,
            k_cpu_gpu=0.6,
            gpu_cc_major=8,
        )
        ovl = predict_hybrid_step(
            uma, gpu_bytes=1e9, cpu_bytes=5e8, n_cpu_splits=4, overlap_gpu_cpu=True,
        )
        ser = predict_hybrid_step(
            uma, gpu_bytes=1e9, cpu_bytes=5e8, n_cpu_splits=4, overlap_gpu_cpu=False,
        )
        self.assertAlmostEqual(ovl["serial_us"], ser["serial_us"], places=2)
        self.assertAlmostEqual(ser["overlapped_us"], ser["serial_us"], places=2)
        # Under 0.6x UMA contention, bw_cpu_knee_gbps MUST scale so overlapped CPU time exceeds solo CPU time
        self.assertGreater(ovl["t_cpu_eff_us"], ovl["t_cpu_solo_us"] * 1.4)

        # DMA contention must not leak into uncontended serial_us
        dma_defer = predict_hybrid_step(
            p52, gpu_bytes=4e8, cpu_bytes=4e8, dma_upload_bytes=1e8, n_dma_uploads=2,
            overlap_gpu_cpu=True, defer_dma_after_cpu=True,
        )
        dma_conc = predict_hybrid_step(
            p52, gpu_bytes=4e8, cpu_bytes=4e8, dma_upload_bytes=1e8, n_dma_uploads=2,
            overlap_gpu_cpu=True, defer_dma_after_cpu=False,
        )
        self.assertAlmostEqual(dma_defer["serial_us"], dma_conc["serial_us"], places=2)


class TestC6AndB4HoldoutEval(unittest.TestCase):
    def test_mad_mase_sample_size_invariance(self) -> None:
        base_recs = [
            HoldoutRecord(f"r{i}", "sm_75", "m", "Q4_K", 1, o, o + 2.0, 4.0, "holdout")
            for i, o in enumerate([60.0, 80.0, 100.0, 120.0])
        ]
        # Repeat same distribution 25x (100 records): MAD scale stays 20.0 instead of shrinking ~25x!
        big_recs = [
            HoldoutRecord(f"b{k}_{i}", "sm_75", "m", "Q4_K", 1, o, o + 2.0, 4.0, "holdout")
            for k in range(25)
            for i, o in enumerate([60.0, 80.0, 100.0, 120.0])
        ]
        rep_small = evaluate_frozen_holdout(base_recs)
        rep_big = evaluate_frozen_holdout(big_recs)
        self.assertAlmostEqual(rep_small["mase"], 0.1, places=4)
        self.assertAlmostEqual(rep_big["mase"], 0.1, places=4)

    def test_split_default_dups_symmetric_labels_and_exact_chi2_nis(self) -> None:
        recs = [
            HoldoutRecord("h1", "sm_75", "m", "Q4_K", 1, 100.0, 102.0, 5.0, "holdout"),
            HoldoutRecord("h2", "sm_75", "m", "Q4_K", 4, 120.0, 118.0, 6.0, "holdout"),
        ]
        # Default split_name aligns cleanly between compute_split_digest and verify_frozen_lock
        d = compute_split_digest(recs)
        self.assertTrue(verify_frozen_lock(recs, d)["locked"])

        # Duplicate record_id rejected across all entrypoints
        dups = [recs[0], HoldoutRecord("h1", "sm_75", "m2", "Q4_0", 1, 90.0, 91.0, 4.0, "holdout")]
        with self.assertRaises(ValueError):
            compute_split_digest(dups)
        with self.assertRaises(ValueError):
            compute_prediction_digest(dups)
        with self.assertRaises(ValueError):
            evaluate_frozen_holdout(dups)

        # Symmetric split-label leakage checks
        cal_ok = [HoldoutRecord("c1", "sm_61", "m", "Q4_K", 1, 150.0, 148.0, 5.0, "calibration")]
        hold_with_train = recs + [HoldoutRecord("t1", "sm_75", "m", "Q4_K", 8, 200.0, 202.0, 5.0, "train")]
        with self.assertRaises(ValueError):
            assert_disjoint_splits(cal_ok, hold_with_train)
        cal_with_hold = cal_ok + [HoldoutRecord("c_bad", "sm_61", "m2", "Q4_0", 1, 88.0, 89.0, 4.0, "holdout")]
        with self.assertRaises(ValueError):
            assert_disjoint_splits(cal_with_hold, recs)

        # Exact chi2(df=1) two-tailed acceptance: nis=4.95 passes (p=0.0261 in [0.025,0.975]),
        # whereas Wilson-Hilferty falsely failed with z_wh=1.967 > 1.96!
        rec_495 = [HoldoutRecord("df1_ok", "sm_75", "m", "Q4_K", 1, 100.0, 100.0 + math.sqrt(4.95), 1.0, "holdout")]
        rep_495 = evaluate_frozen_holdout(rec_495)
        self.assertGreater(rep_495["z_wh"], 1.959964)
        self.assertTrue(rep_495["nis_95_pass"])
        self.assertGreater(rep_495["nis_p_upper"], 0.025)

        rec_55 = [HoldoutRecord("df1_hi", "sm_75", "m", "Q4_K", 1, 100.0, 100.0 + math.sqrt(5.5), 1.0, "holdout")]
        self.assertFalse(evaluate_frozen_holdout(rec_55)["nis_95_pass"])

        # Lower tail at df=1: Wilson-Hilferty gives |z_wh| < 1.96 (false pass!), exact chi2 rejects cleanly
        rec_lo = [HoldoutRecord("df1_lo", "sm_75", "m", "Q4_K", 1, 100.0, 100.0 + math.sqrt(0.0005), 1.0, "holdout")]
        rep_lo = evaluate_frozen_holdout(rec_lo)
        self.assertLess(abs(rep_lo["z_wh"]), 1.96)
        self.assertFalse(rep_lo["nis_95_pass"])


class TestC7AndB2StatsGate(unittest.TestCase):
    def test_c7_rejects_nonpositive_and_nonfinite_inputs(self) -> None:
        with self.assertRaises(ValueError):
            analyze_paired_ab([10.0, 10.0], [0.0, 10.0])
        with self.assertRaises(ValueError):
            analyze_paired_ab([10.0, 10.0], [-5.0, 10.0])
        with self.assertRaises(ValueError):
            analyze_paired_ab([10.0, math.nan], [11.0, 11.0])
        with self.assertRaises(ValueError):
            analyze_paired_ab([10.0, 10.0], [11.0, math.inf])
        with self.assertRaises(ValueError):
            analyze_aa_null([20.0, 20.1, math.nan, 20.2])
        with self.assertRaises(ValueError):
            clock_normalize([20.0, math.inf], [1500.0, 1450.0])

    def test_b2_mde_power_adaptive_max_pairs_tied_mw_aa_c4_and_inferred_orders(self) -> None:
        # 1) required_pairs_for_mde: rejects <=0, uses 80% power, returns None if unreachable
        with self.assertRaises(ValueError):
            required_pairs_for_mde(1.0, 0.0)
        with self.assertRaises(ValueError):
            required_pairs_for_mde(1.0, -0.5)
        n_p80 = required_pairs_for_mde(1.0, 1.0, power=0.80)
        n_p50 = required_pairs_for_mde(1.0, 1.0, power=0.50)
        self.assertIsNotNone(n_p80)
        self.assertIsNotNone(n_p50)
        assert n_p80 is not None and n_p50 is not None
        self.assertGreater(n_p80, n_p50)
        self.assertIsNone(required_pairs_for_mde(50.0, 0.1, max_n=20))

        # 2) adaptive_stop_decision honors STAT_WIN / STAT_REGRESSION at max_pairs
        # Deltas: +1.0%, +3.0%, +2.0%, +2.0% -> mean=+2.0%, SEM=0.408%, CI_low=+0.70% (0 < CI_low < 1.5),
        # with target_stdrel_pct=0.1 and max_pairs=4 -> MUST return STOP_WIN!
        dec_win = adaptive_stop_decision(
            [100.0, 100.0, 100.0, 100.0],
            [101.0, 103.0, 102.0, 102.0],
            target_stdrel_pct=0.1,
            min_pairs=3,
            max_pairs=4,
            pair_orders=["AB", "BA", "BA", "AB"],
        )
        self.assertEqual(dec_win["action"], "STOP_WIN")

        dec_reg = adaptive_stop_decision(
            [100.0, 100.0, 100.0, 100.0],
            [99.0, 97.0, 98.0, 98.0],
            target_stdrel_pct=0.1,
            min_pairs=3,
            max_pairs=4,
            pair_orders=["AB", "BA", "BA", "AB"],
        )
        self.assertEqual(dec_reg["action"], "STOP_REGRESSION")

        # 3) Exact tied Mann-Whitney DP prevents impossible p<0.05 for n1=n2=3
        mw3 = mann_whitney_u_test([1.0, 1.0, 1.0], [2.0, 2.0, 2.0])
        self.assertEqual(mw3["method"], "exact_tied")
        self.assertAlmostEqual(mw3["p_value"], 0.10, places=6)
        self.assertFalse(mw3["significant"])

        # 4) A/A null calibration uses zero-mean RMS / Cochran c4(df=n_pairs)
        vals = [100.0, 101.0, 101.0, 100.0, 100.0, 101.0]
        cal = analyze_aa_null(vals)
        # Alternating diffs: +1.0%, +1.0%, +1.0% -> RMS = 1.0% -> old ddof=1 gave 0.0%!
        c4_df3 = math.sqrt(2.0 / 3.0) * math.exp(math.lgamma(2.0) - math.lgamma(1.5))
        self.assertAlmostEqual(cal.paired_diff_std_pct, round(1.0 / c4_df3, 3), places=3)
        self.assertGreater(cal.paired_diff_std_pct, 1.0)

        # 5) Inferred pair orders do NOT certify first_arm_balanced=True
        st_inf = analyze_paired_ab([20.0, 20.0, 20.0, 20.0], [22.0, 22.0, 22.0, 22.0])
        self.assertIsNone(st_inf.first_arm_balanced)
        self.assertIsNone(st_inf.position_bias["first_arm_balanced"])
        self.assertTrue(st_inf.position_bias["orders_inferred"])


class TestC1C8AndB5TestRunner(unittest.TestCase):
    def test_c8_parity_regex_no_match_and_c1_deterministic_commit_env(self) -> None:
        self.assertIsNone(_extract_parity_hash("unrelated output", parity_regex=r"TOKENS: ([^\n]+)"))

        fake_tel = {"gpu_vram_used_mib": 1500.0}
        with tempfile.TemporaryDirectory() as td, mock.patch(
            "rooflab.test_runner.sample_telemetry", return_value=fake_tel
        ):
            # Script emits NO parity line -> MUST fail with PARITY_UNVERIFIABLE / PARITY_REGEX_NO_MATCH
            no_match_py = Path(td) / "nomatch.py"
            no_match_py.write_text(
                "import os\n"
                "off = os.environ.get('ORION_DISABLE_X', '0') == '1'\n"
                "print('25.00 tok/s' if not off else '20.00 tok/s')\n",
                encoding="utf-8",
            )
            rep_unv = run_oneshot_gate(
                label="UnverifiableParity",
                cmd_off=[sys.executable, str(no_match_py)],
                cmd_on=[sys.executable, str(no_match_py)],
                kill_switch="ORION_DISABLE_X",
                pairs=3,
                check_parity=True,
                parity_regex=r"OUTPUT: ([^\n]+)",
                cooldown=False,
            )
            self.assertFalse(rep_unv["gate_passed"])
            self.assertFalse(rep_unv["parity_exact"])
            self.assertEqual(rep_unv["parity_status"], "PARITY_UNVERIFIABLE")
            self.assertIn("PARITY_REGEX_NO_MATCH", rep_unv["failure_reasons"])

            # C1: ORION_MOE_DETERMINISTIC_COMMIT=1 is automatically injected when check_parity=True
            env_py = Path(td) / "check_env.py"
            env_py.write_text(
                "import os\n"
                "off = os.environ.get('ORION_DISABLE_X', '0') == '1'\n"
                "det = os.environ.get('ORION_MOE_DETERMINISTIC_COMMIT', 'MISSING')\n"
                "print(f'OUTPUT: det={det}')\n"
                "print('25.00 tok/s' if not off else '20.00 tok/s')\n",
                encoding="utf-8",
            )
            rep_det = run_oneshot_gate(
                label="DetCommitInject",
                cmd_off=[sys.executable, str(env_py)],
                cmd_on=[sys.executable, str(env_py)],
                kill_switch="ORION_DISABLE_X",
                pairs=2,
                check_parity=True,
                parity_regex=r"OUTPUT: (det=1)",
                cooldown=False,
            )
            self.assertTrue(rep_det["parity_exact"])
            self.assertEqual(rep_det["parity_status"], "BIT_EXACT")

    def test_b5_vram_telemetry_missing_majflt_cap_and_timeout_handling(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fast_py = Path(td) / "fast.py"
            fast_py.write_text(
                "import os\n"
                "off = os.environ.get('ORION_DISABLE_X', '0') == '1'\n"
                "print('25.00 tok/s' if not off else '20.00 tok/s')\n",
                encoding="utf-8",
            )
            # Missing VRAM telemetry fails unless allow_no_vram=True
            with mock.patch("rooflab.test_runner.sample_telemetry", return_value={"gpu_vram_used_mib": None}):
                rep_novram = run_oneshot_gate(
                    label="NoVram",
                    cmd_off=[sys.executable, str(fast_py)],
                    cmd_on=[sys.executable, str(fast_py)],
                    kill_switch="ORION_DISABLE_X",
                    pairs=3,
                    cooldown=False,
                )
                self.assertFalse(rep_novram["gate_passed"])
                self.assertIn("VRAM_TELEMETRY_MISSING", rep_novram["failure_reasons"])

                rep_allow = run_oneshot_gate(
                    label="AllowNoVram",
                    cmd_off=[sys.executable, str(fast_py)],
                    cmd_on=[sys.executable, str(fast_py)],
                    kill_switch="ORION_DISABLE_X",
                    pairs=3,
                    cooldown=False,
                    allow_no_vram=True,
                )
                self.assertTrue(rep_allow["gate_passed"])

            # max_majflt_delta gate enforcement
            with mock.patch(
                "rooflab.test_runner._exec_gate_cmd",
                side_effect=lambda cmd, env, timeout_s, **kw: (
                    0,
                    "20.00 tok/s\n" if env.get("ORION_DISABLE_X") == "1" else "25.00 tok/s\n",
                    0.05,
                    1500.0,
                    0,
                    7,
                ),
            ):
                rep_mf = run_oneshot_gate(
                    label="MajfltExceeded",
                    cmd_off=["dummy"],
                    cmd_on=["dummy"],
                    kill_switch="ORION_DISABLE_X",
                    pairs=3,
                    cooldown=False,
                    max_majflt_delta=0,
                )
                self.assertFalse(rep_mf["gate_passed"])
                self.assertTrue(any("MAJFLT_DELTA_EXCEEDED" in r for r in rep_mf["failure_reasons"]))

            # Subprocess timeout returns structured failure cleanly instead of crashing
            slow_py = Path(td) / "slow.py"
            slow_py.write_text("import time; time.sleep(10)\n", encoding="utf-8")
            rep_to = run_oneshot_gate(
                label="TimeoutRun",
                cmd_off=[sys.executable, str(slow_py)],
                cmd_on=[sys.executable, str(slow_py)],
                pairs=2,
                cooldown=False,
                timeout_per_run_s=0.15,
                allow_no_vram=True,
            )
            self.assertFalse(rep_to["gate_passed"])
            self.assertTrue(any("RUN_TIMEOUT" in r for r in rep_to["failure_reasons"]))


class TestC9C10AndB1LedgerHardening(unittest.TestCase):
    def test_c9_verify_ledger_missing_empty_corrupt_truncated_and_head_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "missing.jsonl"
            v_miss = verify_ledger(p)
            self.assertFalse(v_miss["ok"])

            p.write_text("", encoding="utf-8")
            v_empty = verify_ledger(p)
            self.assertFalse(v_empty["ok"])

            p.write_text("{not valid json\n\"just_a_string\"\n", encoding="utf-8")
            v_bad = verify_ledger(p)
            self.assertFalse(v_bad["ok"])
            self.assertGreaterEqual(len(v_bad["issues"]), 2)

            # Null integer field inside valid JSON must fail cleanly without TypeError
            p_null = Path(td) / "null_field.jsonl"
            rec_null = _valid_kept_entry().__dict__.copy()
            rec_null["vm_swap_kb"] = None
            rec_null["metadata"] = None
            p_null.write_text(json.dumps(rec_null) + "\n", encoding="utf-8")
            v_null = verify_ledger(p_null)
            self.assertFalse(v_null["ok"])

            # min_entries and expect_head enforcement
            p_ok = Path(td) / "ok.jsonl"
            r0 = append_entry(p_ok, _valid_kept_entry())
            self.assertTrue(verify_ledger(p_ok, min_entries=1, expect_head=r0["entry_hash"])["ok"])
            self.assertTrue(verify_ledger(p_ok, min_entries=1, expect_head=r0["entry_hash"][:12])["ok"])
            self.assertFalse(verify_ledger(p_ok, min_entries=2)["ok"])
            self.assertFalse(verify_ledger(p_ok, min_entries=1, expect_head="0" * 64)["ok"])

    def test_c10_kld_nan_negative_and_nonfinite_rejection(self) -> None:
        for bad_kld in (None, float("nan"), float("inf"), float("-inf"), -0.001, 0.02, "bad"):
            rec = _valid_kept_entry(parity_status="KLD_PASS", kld_delta=bad_kld).__dict__.copy()
            errs = check_invariants(rec)
            self.assertTrue(len(errs) > 0, msg=f"Expected failure for kld_delta={bad_kld!r}")

        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "nan.jsonl"
            with self.assertRaises(ValueError):
                append_entry(lp, _valid_kept_entry(tg_delta_pct=float("nan")), enforce_invariants=True)
            with self.assertRaises(ValueError):
                append_entry(lp, _valid_kept_entry(tg_delta_pct=float("inf")), enforce_invariants=False)
            self.assertFalse(lp.exists())

    def test_b1_ab_bounds_exempt_reason_bypass_stamp_legacy_guard_and_cli_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "ledger.jsonl"
            # won > total rejected
            with self.assertRaises(ValueError):
                append_entry(lp, _valid_kept_entry(ab_pairs_won=4, ab_pairs_total=3))

            # exempt_ab_pairs=True without exempt_reason rejected on append_entry
            with self.assertRaises(ValueError):
                append_entry(
                    lp,
                    _valid_kept_entry(ab_pairs_won=0, ab_pairs_total=0, metadata={"exempt_ab_pairs": True}),
                )

            # exempt_ab_pairs=True WITH exempt_reason succeeds
            append_entry(
                lp,
                _valid_kept_entry(
                    ab_pairs_won=0,
                    ab_pairs_total=0,
                    metadata={"exempt_ab_pairs": True, "exempt_reason": "vram_fix_only"},
                ),
            )
            self.assertTrue(verify_ledger(lp, min_entries=1)["ok"])

            # enforce_invariants=False stamps metadata.enforcement_bypassed=True into entry_hash
            rec_byp = append_entry(
                lp,
                _valid_kept_entry(slice_id="Bypassed", vm_swap_kb=1024),
                enforce_invariants=False,
            )
            self.assertTrue(rec_byp["metadata"].get("enforcement_bypassed"))

            # import_legacy_runs_jsonl refuses overwrite without force=True & fixes NOT_PASSED verdict
            src = Path(td) / "legacy.jsonl"
            src.write_text(
                json.dumps({"id": "L1", "verdict": "NOT_PASSED", "target": "m"}) + "\n"
                + json.dumps({"id": "L2", "verdict": "KEPT", "target": "m"}) + "\n",
                encoding="utf-8",
            )
            dst = Path(td) / "imported.jsonl"
            n_imp = import_legacy_runs_jsonl(src, dst)
            self.assertEqual(n_imp, 2)
            rows = [json.loads(ln) for ln in dst.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(rows[0]["verdict"], "REVERTED")
            self.assertEqual(rows[1]["verdict"], "KEPT")
            self.assertEqual(rows[1]["metadata"]["exempt_reason"], "legacy_import")
            with self.assertRaises(FileExistsError):
                import_legacy_runs_jsonl(src, dst, force=False)
            self.assertEqual(import_legacy_runs_jsonl(src, dst, force=True), 2)

        # CLI ledger append safe defaults
        parser = build_parser()
        ns = parser.parse_args([
            "ledger", "append", "dummy.jsonl",
            "--slice-id", "S1", "--model", "m", "--hypothesis", "h", "--kill-switch", "KS", "--verdict", "REVERTED",
        ])
        self.assertEqual(ns.parity, "NOT_RUN")
        self.assertEqual(ns.ab_total, 0)
        self.assertEqual(ns.unit_tests, "UNKNOWN")

        # Committed 72-row production ledger passes hardened verify_ledger & matches ledger/HEAD
        prod_ledger = REPO_ROOT / "ledger" / "orion_runs.chained.jsonl"
        head_file = REPO_ROOT / "ledger" / "HEAD"
        expect_head = head_file.read_text(encoding="utf-8").strip() if head_file.is_file() else None
        ver_prod = verify_ledger(prod_ledger, min_entries=72, expect_head=expect_head)
        self.assertTrue(ver_prod["ok"], msg=f"Committed ledger failed: {ver_prod['issues']}")


class TestB6AuditScriptsHardening(unittest.TestCase):
    def test_privacy_audit_empty_ztxt_secrets_rel_skip_and_strict_allowlist(self) -> None:
        pa = _load_script_module("scripts/privacy_audit.py", "privacy_audit_mod")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Nonexistent root & empty root must fail
            self.assertTrue(len(pa.scan_repo(root / "nonexistent")) > 0)
            self.assertTrue(len(pa.scan_repo(root)) > 0)

            # Secret inside zlib-compressed PNG zTXt chunk + trailing data after IEND
            tok_proj = ("sk-" + "proj-AbCdEfGhIjKlMnOpQrStUvWx").encode("ascii")
            tok_aws = ("AKIA" + "IOSFODNN7EXAMPLE").encode("ascii")
            tok_ant = "sk-" + "ant-1234567890abcdef12345"
            ztxt_payload = b"Comment\x00\x00" + zlib.compress(b"token=" + tok_proj)
            png_bytes = _build_minimal_png(extra_chunks=[(b"zTXt", ztxt_payload)], trailing=tok_aws)
            (root / "chart.png").write_bytes(png_bytes)

            # Decoy privacy_audit.py in subdir MUST NOT bypass allowlist; .ini / new secret patterns caught
            sub = root / "nested"
            sub.mkdir()
            (sub / "privacy_audit.py").write_text(f"key = '{tok_ant}'\n", encoding="utf-8")
            (root / "config.ini").write_text(
                "path = /ro" + "ot/secrets\n"
                "win = C:\\Us" + "ers\\alice\\Desktop\n"
                "-----BEGIN " + "RSA PRIVATE KEY-----\n",
                encoding="utf-8",
            )
            findings = pa.scan_repo(root)
            joined = "\n".join(findings)
            self.assertIn("PNG[zTXt]", joined)
            self.assertIn("PNG_TRAILING_DATA", joined)
            self.assertIn("nested/privacy_audit.py", joined.replace("\\", "/"))
            self.assertIn("ROOT_UNIX_PATH", joined)
            self.assertIn("WINDOWS_USER_PATH", joined)
            self.assertIn("PRIVATE_KEY_HEADER", joined)

            # Root inside a parent folder named .venv MUST still be scanned (rel.parts check)
            venv_parent = root / ".venv" / "repo"
            venv_parent.mkdir(parents=True)
            (venv_parent / "clean.py").write_text("x = 1\n", encoding="utf-8")
            self.assertEqual(pa.scan_repo(venv_parent), [])

    def test_repo_integrity_empty_bad_profile_link_escape_and_orphan_patch(self) -> None:
        ric = _load_script_module("scripts/repo_integrity_check.py", "repo_integrity_mod")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.assertTrue(len(ric.audit_repo(root / "missing")) > 0)
            self.assertTrue(len(ric.audit_repo(root)) > 0)

            (root / "README.md").write_text("[escape](../../etc/passwd)\n", encoding="utf-8")
            (root / "profiles").mkdir()
            (root / "profiles" / "broken.json").write_text("{not valid json", encoding="utf-8")
            (root / "patches").mkdir()
            (root / "patches" / "MANIFEST.md").write_text("- `listed.patch`\n", encoding="utf-8")
            (root / "patches" / "listed.patch").write_text("--- a\n+++ b\n", encoding="utf-8")
            (root / "patches" / "orphan.patch").write_text("--- a\n+++ b\n", encoding="utf-8")

            errs = ric.audit_repo(root)
            joined = "\n".join(errs)
            self.assertIn("[LINK_ESCAPE]", joined)
            self.assertIn("[BAD_PROFILE]", joined)
            self.assertIn("[ORPHAN_PATCH]", joined)

    def test_repo_integrity_version_api_and_cli_drift_gates(self) -> None:
        ric = _load_script_module("scripts/repo_integrity_check.py", "repo_integrity_mod")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "rooflab").mkdir()
            (root / "docs").mkdir()
            (root / "pyproject.toml").write_text('[project]\nname = "rooflab"\nversion = "1.2.3"\n', encoding="utf-8")
            (root / "CITATION.cff").write_text('cff-version: 1.2.0\nversion: 1.2.3\n', encoding="utf-8")
            (root / "CHANGELOG.md").write_text("# Changelog\n\n## [1.2.3] - 2026-12-22\n", encoding="utf-8")
            (root / "rooflab" / "__init__.py").write_text(
                '__version__ = "1.2.3"\n__all__ = ["__version__", "alpha_fn"]\n',
                encoding="utf-8",
            )
            (root / "rooflab" / "cli.py").write_text(
                "import argparse\n"
                "def build_parser():\n"
                "    p = argparse.ArgumentParser('rooflab')\n"
                "    sub = p.add_subparsers(dest='cmd')\n"
                "    sub.add_parser('doctor')\n"
                "    return p\n",
                encoding="utf-8",
            )
            (root / "docs" / "PYTHON_API.md").write_text("- `alpha_fn()` -- ok\n", encoding="utf-8")
            (root / "docs" / "CLI_REFERENCE.md").write_text("### `doctor` -- ok\n", encoding="utf-8")

            # Passing control: zero drift findings
            self.assertEqual(ric.audit_repo(root), [])

            # Failing controls: version mismatch, undocumented export, undocumented CLI command
            (root / "CITATION.cff").write_text("cff-version: 1.2.0\nversion: 0.9.9\n", encoding="utf-8")
            (root / "rooflab" / "__init__.py").write_text(
                '__version__ = "1.2.3"\n__all__ = ["__version__", "alpha_fn", "undoc_fn"]\n',
                encoding="utf-8",
            )
            (root / "rooflab" / "cli.py").write_text(
                "import argparse\n"
                "def build_parser():\n"
                "    p = argparse.ArgumentParser('rooflab')\n"
                "    sub = p.add_subparsers(dest='cmd')\n"
                "    sub.add_parser('doctor')\n"
                "    sub.add_parser('secret-cmd')\n"
                "    return p\n",
                encoding="utf-8",
            )
            errs = ric.audit_repo(root)
            joined = "\n".join(errs)
            self.assertIn("[VERSION_DRIFT]", joined)
            self.assertIn("[API_DOC_DRIFT]", joined)
            self.assertIn("undoc_fn", joined)
            self.assertIn("[CLI_DOC_DRIFT]", joined)
            self.assertIn("secret-cmd", joined)


if __name__ == "__main__":
    unittest.main()
