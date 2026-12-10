"""Unit tests for rooflab v0.8 Phase 2 Track 2 (canonical event store & projections)."""

from __future__ import annotations

import json
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

from rooflab.event_store import (
    append_event,
    import_legacy_stores,
    load_events,
    project_backlog,
    project_falsifications,
    project_perf_ledger_md,
    record_gate_report_to_events,
    verify_event_store,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestRooflabV08Phase2EventStore(unittest.TestCase):
    def test_append_verify_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ep = Path(td) / "events.chained.jsonl"
            append_event(
                ep,
                event_type="slice.queued",
                entity_id="W999-TEST",
                payload={
                    "order": 1,
                    "slice_id": "W999-TEST",
                    "title": "Test queued slice",
                    "status": "QUEUED",
                    "target_models": ["chandra-ocr-2"],
                    "kill_switch": "ORION_DISABLE_W999=1",
                    "expected_gain": "+3.0%",
                },
            )
            append_event(
                ep,
                event_type="slice.updated",
                entity_id="W999-TEST",
                payload={"slice_id": "W999-TEST", "status": "DONE"},
            )
            append_event(
                ep,
                event_type="law.added",
                entity_id="LAW-TEST-1",
                payload={
                    "law_id": "LAW-TEST-1",
                    "title": "Test Law",
                    "evidence": "6/6 wins",
                    "implication": "Always gate with N>=6",
                },
            )
            append_event(
                ep,
                event_type="falsification.added",
                entity_id="FALS-TEST-1",
                payload={
                    "id": "FALS-TEST-1",
                    "category": "cuda_kernel",
                    "status": "DISPROVEN",
                    "title": "Synthetic failed kernel",
                    "recommended_alternative": "Keep baseline",
                },
            )

            ver = verify_event_store(ep, min_events=4)
            self.assertTrue(ver["ok"], msg=ver["issues"])
            self.assertEqual(ver["event_count"], 4)

            evs = load_events(ep)
            b = project_backlog(evs)
            self.assertEqual(len(b["slices"]), 1)
            self.assertEqual(b["slices"][0]["status"], "DONE")
            f = project_falsifications(evs)
            self.assertEqual(len(f["entries"]), 1)
            self.assertEqual(f["entries"][0]["id"], "FALS-TEST-1")
            md = project_perf_ledger_md(evs)
            self.assertIn("LAW-TEST-1", md)
            self.assertIn("FALS-TEST-1", md)
            self.assertNotIn("\u2014", md)
            self.assertNotIn("\u2013", md)

            # Tampering payload breaks hash verification
            mutated = ep.read_text(encoding="utf-8").replace("Test queued slice", "Tampered slice")
            ep.write_text(mutated, encoding="utf-8")
            ver_bad = verify_event_store(ep)
            self.assertFalse(ver_bad["ok"])
            self.assertTrue(any("tampered" in msg for msg in ver_bad["issues"]))

    def test_live_events_store_and_round_trip_projections(self) -> None:
        live_ep = REPO_ROOT / "ledger" / "events.chained.jsonl"
        backlog_p = REPO_ROOT / "waves" / "orion_backlog.json"
        orig_f = json.loads((REPO_ROOT / "rooflab" / "known_falsifications.json").read_text(encoding="utf-8"))
        if live_ep.exists() and backlog_p.exists():
            ver = verify_event_store(live_ep, min_events=159)
            self.assertTrue(ver["ok"], msg=ver["issues"])
            self.assertEqual(ver["counts"].get("gate.recorded"), 107)
            self.assertEqual(ver["counts"].get("slice.queued"), 12)
            self.assertEqual(ver["counts"].get("falsification.added"), 33)
            self.assertEqual(ver["counts"].get("law.added"), 6)

            evs = load_events(live_ep)
            proj_b = project_backlog(evs)
            orig_b = json.loads(backlog_p.read_text(encoding="utf-8"))
            self.assertEqual(proj_b["slices"], orig_b["slices"])
            self.assertEqual(proj_b["wave_name"], orig_b["wave_name"])

            proj_f = project_falsifications(evs)
            self.assertEqual(proj_f, orig_f)

            md1 = project_perf_ledger_md(evs)
            md2 = project_perf_ledger_md(evs)
            self.assertEqual(md1, md2)
            self.assertNotIn("\u2014", md1)
            self.assertNotIn("\u2013", md1)
            self.assertIn("Universal Silicon Laws", md1)
            self.assertIn("W125-AUTO-SPEC-FIX", md1)
            self.assertIn("gates=107", md1)

        # Fresh temp import produces deterministic event store from public ledger + falsifications
        with tempfile.TemporaryDirectory() as td:
            if backlog_p.exists():
                b_use = backlog_p
                expected_slices = len(json.loads(backlog_p.read_text(encoding="utf-8")).get("slices", []))
            else:
                b_use = Path(td) / "public_backlog.json"
                b_use.write_text(json.dumps({"wave_name": "Public", "slices": []}), encoding="utf-8")
                expected_slices = 0
            tmp_ep = Path(td) / "reimported.jsonl"
            imp = import_legacy_stores(
                REPO_ROOT / "ledger" / "orion_runs.chained.jsonl",
                b_use,
                REPO_ROOT / "rooflab" / "known_falsifications.json",
                tmp_ep,
                force=True,
            )
            self.assertTrue(imp["ok"])
            ver_tmp = verify_event_store(tmp_ep, min_events=92 + len(orig_f["entries"]))
            self.assertTrue(ver_tmp["ok"], msg=ver_tmp["issues"])
            self.assertEqual(ver_tmp["counts"].get("falsification.added"), len(orig_f["entries"]))
            self.assertEqual(ver_tmp["counts"].get("slice.queued", 0), expected_slices)
            evs_tmp = load_events(tmp_ep)
            self.assertEqual(project_falsifications(evs_tmp), orig_f)
            md_tmp = project_perf_ledger_md(evs_tmp)
            self.assertNotIn("\u2014", md_tmp)
            self.assertNotIn("\u2013", md_tmp)

    def test_record_gate_report_to_events_and_no_vram_forgery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ep = Path(td) / "gate_events.jsonl"

            # 1) Measured VRAM winning gate -> KEPT, peak_vram_unmeasured=False
            rep_win = {
                "pairs_executed": 6,
                "gate_passed": True,
                "failure_reasons": [],
                "parity_checked": True,
                "parity_exact": True,
                "parity_status": "BIT_EXACT",
                "vram_telemetry_seen": True,
                "peak_vram_mib": 14932.2,
                "vram_cap_mib": 24576.0,
                "max_swap_delta_kb": 0,
                "max_majflt_delta": 0,
                "warmup": {"tokens": 128, "executed": True},
                "stats": {
                    "n_pairs": 6,
                    "wins": 6,
                    "mean_delta_pct": 5.4,
                    "perm_p_two_sided": 0.03125,
                    "t_ci95_low_pct": 3.1,
                    "t_ci95_high_pct": 7.7,
                    "drift_warning": False,
                    "stat_verdict": "STAT_WIN",
                    "summary_line": "+5.40% -> STAT_WIN",
                },
            }
            ev_win = record_gate_report_to_events(
                ep,
                rep_win,
                slice_id="SLICE-MEASURED",
                model="chandra-ocr-2",
                hypothesis="Measured gate win",
                kill_switch="ORION_DISABLE_MEASURED=1",
                hardware_profile="orion_rtx3090_sm86",
            )
            self.assertEqual(ev_win["payload"]["verdict"], "KEPT")
            self.assertAlmostEqual(ev_win["payload"]["peak_vram_mib"], 14932.2, places=1)
            self.assertFalse(ev_win["payload"]["peak_vram_unmeasured"])
            self.assertEqual(len(ev_win["payload"]["artifact_sha256"]), 64)

            # 2) Unmeasured VRAM gate MUST NOT forge peak_vram_mib=0; marks unmeasured + warns
            rep_novram = dict(rep_win)
            rep_novram["vram_telemetry_seen"] = False
            rep_novram["peak_vram_mib"] = 0.0
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                ev_nov = record_gate_report_to_events(
                    ep,
                    rep_novram,
                    slice_id="SLICE-NOVRAM",
                    model="chandra-ocr-2",
                    hypothesis="Missing VRAM telemetry test",
                    kill_switch="ORION_DISABLE_NOVRAM=1",
                    hardware_profile="orion_rtx3090_sm86",
                )
            self.assertIsNone(ev_nov["payload"]["peak_vram_mib"])
            self.assertTrue(ev_nov["payload"]["peak_vram_unmeasured"])
            self.assertTrue(any("peak_vram_unmeasured" in str(w.message) for w in caught))

            ver = verify_event_store(ep, min_events=2)
            self.assertTrue(ver["ok"], msg=ver["issues"])
            self.assertTrue(any("SLICE-NOVRAM" in w for w in ver["warnings"]))

            # 3) Regression gate -> DISPROVEN
            rep_reg = {
                **rep_win,
                "gate_passed": False,
                "failure_reasons": ["STAT_REGRESSION"],
                "stats": {
                    "n_pairs": 6,
                    "wins": 0,
                    "mean_delta_pct": -3.2,
                    "perm_p_two_sided": 0.03125,
                    "t_ci95_low_pct": -4.8,
                    "t_ci95_high_pct": -1.6,
                    "drift_warning": False,
                    "stat_verdict": "STAT_REGRESSION",
                    "summary_line": "-3.20% -> STAT_REGRESSION",
                },
            }
            ev_reg = record_gate_report_to_events(
                ep,
                rep_reg,
                slice_id="SLICE-REG",
                model="chandra-ocr-2",
                hypothesis="Regressing kernel",
                kill_switch="ORION_DISABLE_REG=1",
                hardware_profile="orion_rtx3090_sm86",
            )
            self.assertEqual(ev_reg["payload"]["verdict"], "DISPROVEN")

            # 4) Missing warmup, sub-1.5% delta, and noise_floor_pct are all enforced
            rep_nowarm = {k: v for k, v in rep_win.items() if k != "warmup"}
            ev_nw = record_gate_report_to_events(
                ep,
                rep_nowarm,
                slice_id="SLICE-NOWARM",
                model="chandra-ocr-2",
                hypothesis="Missing warmup must not forge executed=True",
                kill_switch="ORION_DISABLE_NW=1",
                hardware_profile="orion_rtx3090_sm86",
            )
            self.assertFalse(ev_nw["payload"]["policy_verdict"]["passed"])
            self.assertEqual(ev_nw["payload"]["policy_verdict"]["verdict"], "HYGIENE_FAIL")
            self.assertNotEqual(ev_nw["payload"]["verdict"], "KEPT")

            rep_small = {
                **rep_win,
                "stats": {**rep_win["stats"], "mean_delta_pct": 1.0},
            }
            ev_sm = record_gate_report_to_events(
                ep,
                rep_small,
                slice_id="SLICE-SMALL",
                model="chandra-ocr-2",
                hypothesis="Below 1.5% default GatePolicy delta",
                kill_switch="ORION_DISABLE_SM=1",
                hardware_profile="orion_rtx3090_sm86",
            )
            self.assertFalse(ev_sm["payload"]["policy_verdict"]["passed"])
            self.assertNotEqual(ev_sm["payload"]["verdict"], "KEPT")

            rep_nf = {
                **rep_win,
                "stats": {**rep_win["stats"], "mean_delta_pct": 2.0},
            }
            ev_nf = record_gate_report_to_events(
                ep,
                rep_nf,
                slice_id="SLICE-NOISEFLOOR",
                model="chandra-ocr-2",
                hypothesis="Noise floor 2.5% blocks 2.0% speedup",
                kill_switch="ORION_DISABLE_NF=1",
                hardware_profile="orion_rtx3090_sm86",
                noise_floor_pct=2.5,
            )
            self.assertFalse(ev_nf["payload"]["policy_verdict"]["passed"])
            self.assertNotEqual(ev_nf["payload"]["verdict"], "KEPT")

            # 5) cmd_gate forwards --noise-floor into record_gate_report_to_events
            from rooflab.cli import main as cli_main

            cli_rep = {
                **rep_win,
                "vram_telemetry_seen": False,
                "peak_vram_mib": 0.0,
                "position_bias": {"schedule_imbalance_contaminated": False},
                "stats": {**rep_win["stats"], "mean_delta_pct": 4.2},
            }
            cli_out = Path(td) / "cli_gate_nf.json"
            with mock.patch("rooflab.test_runner.run_oneshot_gate", return_value=cli_rep):
                rc_cli = cli_main([
                    "gate",
                    "--label", "CliNoiseFloor",
                    "--cmd", "echo ok",
                    "--kill-switch", "ORION_SW",
                    "--pairs", "6",
                    "--noise-floor", "5.0",
                    "--events-path", str(ep),
                    "--slice-id", "SLICE-CLI-NF",
                    "--model", "chandra-ocr-2",
                    "--hardware", "cpu-only",
                    "--json", str(cli_out),
                ])
            self.assertEqual(rc_cli, 0)
            rec_ev = json.loads(cli_out.read_text(encoding="utf-8"))["recorded_event"]
            self.assertFalse(rec_ev["payload"]["policy_verdict"]["passed"])
            self.assertNotEqual(rec_ev["payload"]["verdict"], "KEPT")


if __name__ == "__main__":
    unittest.main()
