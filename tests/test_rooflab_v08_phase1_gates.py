"""Unit tests for rooflab v0.8 Phase 1 Track 2 (GatePolicy, min-reload, falsifications, ledger)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

from rooflab.evolve import EvolutionGatePolicy, HypothesisEvolutionLedger
from rooflab.falsification_ledger import (
    _BUILTIN_FALLBACK_ENTRIES,
    check_known_falsifications,
    load_falsification_registry,
)
from rooflab.gate_policy import DEFAULT_GATE_POLICY, GatePolicy, evaluate_gate_verdict, p_perm_passes
from rooflab.ledger import LedgerEntry, append_entry, check_invariants, verify_ledger
from rooflab.stats_gate import analyze_paired_ab, build_min_reload_schedule
from rooflab.test_runner import run_oneshot_gate

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestRooflabV08Phase1Track2(unittest.TestCase):
    def test_gate_policy_and_p_perm_knife_edge_003125(self) -> None:
        self.assertAlmostEqual(DEFAULT_GATE_POLICY.max_p_perm, 1.0 / 32.0, places=12)
        self.assertTrue(p_perm_passes(0.03125))
        self.assertFalse(p_perm_passes(0.03126))
        self.assertFalse(p_perm_passes(None))

        ev_ok = evaluate_gate_verdict(
            n_pairs=6,
            mean_delta_pct=2.0,
            p_perm=0.03125,
            ci_low_pct=1.1,
            ci_high_pct=2.9,
            parity_ok=True,
            kld_delta=0.0,
            vmswap_kb=0,
            majflt_delta=0,
            warmup_executed=True,
        )
        self.assertTrue(ev_ok.passed)
        self.assertEqual(ev_ok.verdict, "STAT_WIN")

        # Require real warmup when policy demands it
        ev_nowarm = evaluate_gate_verdict(
            n_pairs=6,
            mean_delta_pct=3.0,
            p_perm=0.03125,
            ci_low_pct=1.5,
            warmup_executed=False,
        )
        self.assertFalse(ev_nowarm.passed)
        self.assertEqual(ev_nowarm.verdict, "HYGIENE_FAIL")

        # Evolve N=6 6/6 p_perm=0.03125 MUST pass as STAT_WIN, NOT become FALSIFIED
        evo_pol = EvolutionGatePolicy()
        self.assertAlmostEqual(evo_pol.max_p_perm, 0.03125, places=12)
        evo = HypothesisEvolutionLedger(ledger_name="v08_knife_edge", policy=evo_pol)
        prop = evo.propose(
            hyp_id="H_V08_EXACT",
            model="Chandra-OCR-2",
            regime="-np 4",
            target_site="gdn_tree",
            mutation_family="multislot_ddtree",
            hypothesis="Test exact p_perm=0.03125 gate without knife-edge rejection.",
        )
        self.assertTrue(prop["accepted"])
        for st, ev in [
            ("microbench", {"speedup_pct": 4.0, "eff_bw_gbs": 820.0}),
            ("spill", {"spill_bytes": 0, "regs_per_thread": 48, "occupancy_pct": 50.0}),
            ("sanitizer", {"memcheck_errors": 0, "racecheck_errors": 0, "synccheck_errors": 0}),
            ("kld", {"kl_div": 0.0, "max_abs_logprob_diff": 0.0, "top1_agreement": 1.0}),
            (
                "ab_ba",
                {
                    "n_pairs": 6,
                    "mean_delta_pct": 10.79,
                    "p_perm": 0.03125,
                    "ci95_low_pct": 5.0,
                    "ci95_high_pct": 16.0,
                    "position_bias_warning": False,
                    "drift_warning": False,
                    "confound_warning": False,
                    "vmswap_kb": 0,
                    "majflt": 0,
                },
            ),
        ]:
            adv = evo.advance("H_V08_EXACT", st, ev)
            self.assertTrue(adv["stage_passed"], msg=adv)
        self.assertEqual(adv["status"], "KEPT")

        # Evolve MUST prefer two-sided perm_p_two_sided over p_perm_one_sided against 0.03125
        evo2 = HypothesisEvolutionLedger(ledger_name="v08_twosided_prio", policy=evo_pol)
        evo2.propose(
            hyp_id="H_V08_TWOSIDED",
            model="Chandra-OCR-2",
            regime="-np 4",
            target_site="gdn_tree",
            mutation_family="multislot_ddtree",
            hypothesis="Prefer perm_p_two_sided over one-sided p_perm_one_sided.",
        )
        for st, ev in [
            ("microbench", {"speedup_pct": 4.0, "eff_bw_gbs": 820.0}),
            ("spill", {"spill_bytes": 0, "regs_per_thread": 48, "occupancy_pct": 50.0}),
            ("sanitizer", {"memcheck_errors": 0, "racecheck_errors": 0, "synccheck_errors": 0}),
            ("kld", {"kl_div": 0.0, "max_abs_logprob_diff": 0.0, "top1_agreement": 1.0}),
        ]:
            self.assertTrue(evo2.advance("H_V08_TWOSIDED", st, ev)["stage_passed"])
        adv2 = evo2.advance(
            "H_V08_TWOSIDED",
            "ab_ba",
            {
                "n_pairs": 6,
                "mean_delta_pct": 5.0,
                "perm_p_two_sided": 0.0625,
                "p_perm_one_sided": 0.03125,
                "vmswap_kb": 0,
                "majflt": 0,
            },
        )
        self.assertFalse(adv2["stage_passed"])
        self.assertAlmostEqual(adv2["metrics"]["p_perm"], 0.0625, places=6)

    def test_stats_gate_enforces_p_perm_and_min_reload_schedule(self) -> None:
        # N=6 with 5/6 wins and 1 tiny loss has p_perm = 4/64 = 0.0625 > 0.03125.
        # Even if t_lo > 0, STAT_WIN MUST enforce p_perm <= 0.03125!
        off = [100.0, 100.0, 100.0, 100.0, 100.0, 100.0]
        on = [112.0, 112.1, 112.0, 112.2, 111.9, 99.9]
        st = analyze_paired_ab(off, on, pair_orders=["AB", "BA", "AB", "BA", "AB", "BA"])
        self.assertGreater(st.t_ci95_low_pct, 0.0)
        self.assertGreater(st.perm_p_two_sided, 0.03125)
        self.assertNotEqual(st.stat_verdict, "STAT_WIN")

        # Exact 6/6 wins passes p_perm = 0.03125 -> STAT_WIN
        on6 = [110.0, 110.2, 110.1, 109.9, 110.3, 110.0]
        st6 = analyze_paired_ab(off, on6, pair_orders=["AB", "BA", "AB", "BA", "AB", "BA"])
        self.assertAlmostEqual(st6.perm_p_two_sided, 0.03125, places=5)
        self.assertEqual(st6.stat_verdict, "STAT_WIN")

        # Min-reload schedule A|BB|AA|BB|AA|BB|A -> 7 loads vs 12
        sched = build_min_reload_schedule(6)
        self.assertEqual(sched["load_sequence"], ["A", "BB", "AA", "BB", "AA", "BB", "A"])
        self.assertEqual(sched["load_sequence_str"], "A|BB|AA|BB|AA|BB|A")
        self.assertEqual(sched["n_loads"], 7)
        self.assertEqual(sched["naive_loads"], 12)
        self.assertEqual(sched["loads_saved"], 5)
        self.assertTrue(sched["first_arm_balanced"])
        self.assertEqual(sched["orders"], ["AB", "BA", "AB", "BA", "AB", "BA"])

    def test_run_oneshot_gate_min_reload_warmup_auto_vram_and_void_confound(self) -> None:
        # 1) min_reload=True executes 7 group loads for N=6, real warmup pass, and auto VRAM cap (>3900)
        loads_seen: list[str] = []

        def _fake_group_runner(cmd, env, group_size, visits):
            side = "OFF" if env.get("ORION_DISABLE_X") == "1" else "ON"
            loads_seen.append(f"{side}x{group_size}")
            self.assertEqual(env.get("ORION_GATE_WARMUP_TOKENS"), "128")
            val = 20.0 if side == "OFF" else 24.0
            return [(0, f"OUTPUT: exact_sha\n{val:.2f} tok/s\n", 0.05, 16500.0, 0, 0) for _ in visits]

        with tempfile.TemporaryDirectory() as td:
            warm_py = Path(td) / "warm.py"
            warm_py.write_text("print('20.00 tok/s')\nprint('OUTPUT: exact_sha')\n", encoding="utf-8")
            with (
                mock.patch("rooflab.test_runner._open_nvml_vram_poller", return_value=None),
                mock.patch("rooflab.test_runner.sample_telemetry", return_value={"gpu_vram_used_mib": 16500.0}),
                mock.patch(
                    "rooflab.test_runner._resolve_auto_vram_cap_mib",
                    return_value=(24576.0, "auto_silicon_probe"),
                ),
            ):
                rep = run_oneshot_gate(
                    label="MinReloadN6",
                    cmd_off=[sys.executable, str(warm_py)],
                    cmd_on=[sys.executable, str(warm_py)],
                    kill_switch="ORION_DISABLE_X",
                    pairs=6,
                    min_reload=True,
                    check_parity=True,
                    parity_regex=r"OUTPUT: ([^\n]+)",
                    cooldown=False,
                    policy=GatePolicy(),
                    persistent_group_runner=_fake_group_runner,
                )
        self.assertTrue(rep["gate_passed"], msg=rep["failure_reasons"])
        self.assertEqual(loads_seen, ["OFFx1", "ONx2", "OFFx2", "ONx2", "OFFx2", "ONx2", "OFFx1"])
        self.assertEqual(rep["n_loads"], 7)
        self.assertEqual(rep["loads_saved"], 5)
        self.assertTrue(rep["warmup"]["executed"])
        self.assertGreater(rep["vram_cap_mib"], 3900.0)

        # 2) Telemetry SM-clock confound forwarded by run_oneshot_gate triggers VOID_CONFOUND
        def _fake_tel_seq(*_a, **_kw):
            # Dynamically switch clock by whether we are currently inside OFF or ON run via _fake_exec
            return _fake_tel_seq.current

        _fake_tel_seq.current = {"gpu_vram_used_mib": 2000.0, "clk_sm_mhz": 1500.0, "temp_c": 60.0}

        def _fake_exec_confound(cmd, env, timeout_s, **kw):
            sink = kw.get("telemetry_sink")
            t0_perf = kw.get("gate_t0_perf")
            side_off = env.get("ORION_DISABLE_X") == "1"
            clk = 1400.0 if side_off else 1950.0
            if sink is not None:
                import time as _t

                now_ms = round((_t.perf_counter() - (t0_perf or _t.perf_counter())) * 1000.0, 3)
                sink.append({"t_ms": now_ms, "clk_sm_mhz": clk, "clk_mem_mhz": 9501.0, "temp_c": 60.0, "power_w": 250.0})
                _t.sleep(0.004)
                now_ms2 = round((_t.perf_counter() - (t0_perf or _t.perf_counter())) * 1000.0, 3)
                sink.append({"t_ms": now_ms2, "clk_sm_mhz": clk, "clk_mem_mhz": 9501.0, "temp_c": 60.0, "power_w": 250.0})
            val = 100.0 if side_off else 112.0
            return 0, f"{val:.2f} tok/s\n", 0.005, 2000.0, 0, 0

        with (
            mock.patch("rooflab.test_runner._open_nvml_vram_poller", return_value=None),
            mock.patch("rooflab.test_runner._exec_gate_cmd", side_effect=_fake_exec_confound),
            mock.patch("rooflab.test_runner._resolve_auto_vram_cap_mib", return_value=(24576.0, "auto_fallback")),
        ):
            rep_conf = run_oneshot_gate(
                label="ConfoundGate",
                cmd_off=["dummy"],
                cmd_on=["dummy"],
                kill_switch="ORION_DISABLE_X",
                pairs=6,
                cooldown=False,
            )
        self.assertFalse(rep_conf["gate_passed"])
        self.assertEqual(rep_conf["stats"]["stat_verdict"], "VOID_CONFOUND")
        self.assertIn("VOID_CONFOUND", rep_conf["failure_reasons"])

    def test_ledger_unmeasured_vram_and_falsifications_consistency(self) -> None:
        # 1) Unmeasured peak_vram=0 on non-CPU KEPT entry flags peak_vram_unmeasured + warning
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "test_ledger.jsonl"
            e = LedgerEntry(
                seq=0,
                timestamp_utc="",
                slice_id="TEST-UNMEASURED",
                hardware_profile="orion_rtx3090_sm86",
                target_model="chandra-ocr-2",
                hypothesis="Check unmeasured VRAM flag.",
                kill_switch="ORION_DISABLE_TEST=1",
                verdict="KEPT",
                ab_pairs_won=6,
                ab_pairs_total=6,
                pp_delta_pct=None,
                tg_delta_pct=5.0,
                parity_status="BIT_EXACT",
                kld_delta=0.0,
                peak_vram_mib=0,
                vram_cap_mib=24576,
                vm_swap_kb=0,
                unit_tests_passed="6/6 pass",
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                rec = append_entry(lp, e, enforce_invariants=True)
            self.assertTrue(any("peak_vram_unmeasured" in str(w.message) for w in caught))
            self.assertTrue(rec["metadata"].get("peak_vram_unmeasured"))
            strict_errs = check_invariants(rec, require_measured_vram=True)
            self.assertTrue(any("unmeasured VRAM" in err for err in strict_errs))
            ver_tmp = verify_ledger(lp)
            self.assertTrue(ver_tmp["ok"])
            self.assertTrue(ver_tmp["warnings"])

        # 2) Live public chained ledger verifies cleanly with >= 92 entries
        live_ledger = REPO_ROOT / "ledger" / "orion_runs.chained.jsonl"
        ver_live = verify_ledger(live_ledger, min_entries=92)
        self.assertTrue(ver_live["ok"], msg=ver_live["issues"])

        # 3) Builtin fallback and known_falsifications.json agree on FALS-LMHEAD-CAUCHY-SCHWARZ-EXACT
        reg = load_falsification_registry()
        json_lm = next(x for x in reg["entries"] if x["id"] == "FALS-LMHEAD-CAUCHY-SCHWARZ-EXACT")
        fb_lm = next(x for x in _BUILTIN_FALLBACK_ENTRIES if x["id"] == "FALS-LMHEAD-CAUCHY-SCHWARZ-EXACT")
        self.assertEqual(json_lm["match_all_keywords"], fb_lm["match_all_keywords"])
        self.assertIn("ColBound Bitplane-First", fb_lm["recommended_alternative"])

        # 4) All 5 newly added falsifications match accurately + clean backlog statuses
        for fid, prop in [
            ("FALS-SM86-LAST-CTA-ATOMIC-EPILOGUE", "Add __threadfence last_cta atomic epilogue to GEMV"),
            ("FALS-QWEN4-COMPACT-48EXP-IQ2S-NOIMATRIX", "Use Qwen4 48exp IQ2_S token_embd without imatrix"),
            ("FALS-CHANDRA-W125-DRAFTER-B16", "Run W125 drafter B16 widening on Chandra"),
            ("FALS-CHANDRA-W125-B2A-SUFFIX-TREE", "Enable W125 B2A suffix grafting inside Chandra DDTree"),
            ("FALS-QWEN4-PLE-SIDEDMA-Q1", "Launch Qwen4 PLE side_dma transfer during Q1 B=16"),
        ]:
            chk = check_known_falsifications(proposal_text=prop)
            matched_ids = {m["id"] for m in chk["matches"]}
            self.assertIn(fid, matched_ids, msg=f"{fid} did not match {prop!r}: {matched_ids}")

        backlog_path = REPO_ROOT / "waves" / "orion_backlog.json"
        if backlog_path.exists():
            backlog = json.loads(backlog_path.read_text(encoding="utf-8"))
            by_id = {s["slice_id"]: s["status"] for s in backlog["slices"]}
            self.assertEqual(by_id["W126-CHANDRA-AUTO-SPEC"], "DONE")
            self.assertEqual(by_id["W125-B2A"], "DISPROVEN_REVERTED")
            self.assertEqual(by_id["W125-DRAFTER-B16"], "DISPROVEN_REVERTED")
            self.assertEqual(by_id["W126-Q4-PLE"], "DISPROVEN_Q1_SIDEDMA")


if __name__ == "__main__":
    unittest.main()
