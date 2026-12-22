"""Unit tests for Arc-inspired rooflab upgrades (pure stdlib unittest):
1. VALLEY_STAGED verdict + expiry tracking in rooflab.ledger
2. Planted-bug negative-control runner & strict env-flag typo auditor in rooflab.negctl
3. Pre-captured CUDA graph K-buckets + switch-penalty guard + should_draft_at_batch in rooflab.spec_control
4. Cross-hardware Arc/Orion falsifications in known_falsifications.json
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from rooflab.falsification_ledger import check_known_falsifications
from rooflab.ledger import LedgerEntry, append_entry, check_valley_expiry, verify_ledger
from rooflab.negctl import audit_env_flags, run_negctl
from rooflab.spec_control import SpeculativeKController, should_draft_at_batch


def _base_entry(slice_id: str, verdict: str, **overrides) -> LedgerEntry:
    kw = dict(
        seq=0,
        timestamp_utc="",
        slice_id=slice_id,
        hardware_profile="rtx3090-sm86",
        target_model="Qwen4-35B-A3B",
        hypothesis="Enable CUDA graph conditional IF skip for adaptive K",
        kill_switch="ORION_DISABLE_COND_IF=1",
        verdict=verdict,
        ab_pairs_won=0,
        ab_pairs_total=6,
        pp_delta_pct=0.0,
        tg_delta_pct=-1.2,
        parity_status="BIT_EXACT",
        kld_delta=0.0,
        peak_vram_mib=19200,
        vram_cap_mib=24576,
        vm_swap_kb=0,
        unit_tests_passed="12/12",
        notes="staged architectural enabler",
        metadata={},
    )
    kw.update(overrides)
    return LedgerEntry(**kw)


class TestArcUpgrades(unittest.TestCase):
    def test_ledger_valley_staged_invariants_and_expiry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "ledger.jsonl"

            # Missing enabler_invariant must be rejected
            with self.assertRaisesRegex(ValueError, "enabler_invariant"):
                append_entry(lp, _base_entry("s1", "VALLEY_STAGED", metadata={"followup_budget_slices": 2}))

            # Invalid budget (> 4) must be rejected
            with self.assertRaisesRegex(ValueError, "followup_budget_slices"):
                append_entry(
                    lp,
                    _base_entry(
                        "s1",
                        "VALLEY_STAGED",
                        metadata={"enabler_invariant": "cond_if_skip_us: 650->10.1", "followup_budget_slices": 9},
                    ),
                )

            # Non-zero swap must STILL be rejected on VALLEY_STAGED
            with self.assertRaisesRegex(ValueError, "vm_swap_kb"):
                append_entry(
                    lp,
                    _base_entry(
                        "s1",
                        "VALLEY_STAGED",
                        vm_swap_kb=64,
                        metadata={"enabler_invariant": "cond_if_skip_us: 650->10.1", "followup_budget_slices": 2},
                    ),
                )

            # Valid VALLEY_STAGED succeeds and shows up as unresolved (not yet expired)
            append_entry(
                lp,
                _base_entry(
                    "s1_valley",
                    "VALLEY_STAGED",
                    metadata={"enabler_invariant": "cond_if_skip_us: 650->10.1", "followup_budget_slices": 1},
                ),
            )
            v1 = verify_ledger(lp)
            self.assertTrue(v1["ok"])
            self.assertEqual(len(v1["unresolved_valleys"]), 1)
            self.assertEqual(v1["unresolved_valleys"][0]["slice_id"], "s1_valley")
            self.assertFalse(v1["unresolved_valleys"][0]["expired"])

            # A reverted slice on the same model consumes the budget -> expired=True
            append_entry(lp, _base_entry("s2_try", "REVERTED", parity_status="NOT_RUN"))
            v2 = verify_ledger(lp)
            self.assertTrue(v2["ok"])
            self.assertTrue(v2["unresolved_valleys"][0]["expired"])

            # Resolving KEPT slice clears unresolved_valleys
            append_entry(
                lp,
                _base_entry(
                    "s3_cross",
                    "KEPT",
                    ab_pairs_won=6,
                    ab_pairs_total=6,
                    tg_delta_pct=8.4,
                    metadata={"resolves_valley_slice": "s1_valley"},
                ),
            )
            v3 = verify_ledger(lp)
            self.assertTrue(v3["ok"])
            self.assertEqual(v3["unresolved_valleys"], [])
            self.assertEqual(check_valley_expiry([]), [])

    def test_negctl_catches_real_bug_and_flags_blind_test(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            repo = tmp_path / "mini_repo"
            repo.mkdir()
            (repo / "kv.py").write_text(
                "def slot_offset(pos: int, stride: int) -> int:\n    return pos * stride\n",
                encoding="utf-8",
            )
            (repo / "test_kv.py").write_text(
                "from kv import slot_offset\nassert slot_offset(3, 16) == 48\n",
                encoding="utf-8",
            )
            (repo / "unused.py").write_text("X = 1\n", encoding="utf-8")

            p_caught = tmp_path / "plant_wrong_offset.patch"
            p_caught.write_text(
                "--- a/kv.py\n"
                "+++ b/kv.py\n"
                "@@ -1,2 +1,2 @@\n"
                " def slot_offset(pos: int, stride: int) -> int:\n"
                "-    return pos * stride\n"
                "+    return (pos + 1) * stride\n",
                encoding="utf-8",
            )
            p_blind = tmp_path / "plant_uncovered.patch"
            p_blind.write_text(
                "--- a/unused.py\n"
                "+++ b/unused.py\n"
                "@@ -1 +1 @@\n"
                "-X = 1\n"
                "+X = 999\n",
                encoding="utf-8",
            )

            from rooflab.negctl import _split_cmd_str

            self.assertEqual(
                _split_cmd_str(r'C:\hostedtoolcache\windows\Python\3.12.10\x64\python.exe test_kv.py', posix=False),
                [r"C:\hostedtoolcache\windows\Python\3.12.10\x64\python.exe", "test_kv.py"],
            )
            self.assertEqual(
                _split_cmd_str(r'"C:\Program Files\Python312\python.exe" test_kv.py', posix=False),
                [r"C:\Program Files\Python312\python.exe", "test_kv.py"],
            )

            test_cmd = f'"{sys.executable}" test_kv.py'
            res_ok = run_negctl(repo, test_cmd, [p_caught])
            self.assertTrue(res_ok["ok"])
            self.assertEqual(res_ok["verdict"], "PASS")
            self.assertEqual(res_ok["plants_caught"], 1)
            self.assertEqual(res_ok["plants_blind"], 0)
            self.assertIn("return pos * stride", (repo / "kv.py").read_text(encoding="utf-8"))

            res_blind = run_negctl(repo, test_cmd, [p_caught, p_blind])
            self.assertFalse(res_blind["ok"])
            self.assertEqual(res_blind["verdict"], "NEGCTL_FAIL")
            self.assertEqual(res_blind["plants_caught"], 1)
            self.assertEqual(res_blind["plants_blind"], 1)

    def test_audit_env_flags_rejects_typos_and_bad_values(self) -> None:
        good = audit_env_flags(
            {"ORION_DISABLE_W3_DYNAMIC_K": "1", "ORION_ENABLE_COLBOUND_LMHEAD": "1", "PATH": "/usr/bin"}
        )
        self.assertTrue(good["ok"])
        self.assertEqual(good["n_checked"], 2)

        typo = audit_env_flags({"ORION_DISABLE_W3_DYN_K": "1"})
        self.assertFalse(typo["ok"])
        self.assertTrue(any("ORION_DISABLE_W3_DYNAMIC_K" in e for e in typo["errors"]))

        bad_val = audit_env_flags({"ORION_ENABLE_COLBOUND_LMHEAD": "yes"})
        self.assertFalse(bad_val["ok"])
        self.assertTrue(any("Invalid value" in e for e in bad_val["errors"]))

    def test_spec_control_precaptured_ks_switch_penalty_and_draft_policy(self) -> None:
        ctrl = SpeculativeKController(
            t_verify_base_ms=7.0,
            t_draft_step_ms=0.35,
            k_max=6,
            initial_k=4,
            pre_captured_ks=(0, 3, 4),
            graph_switch_penalty_ms=90.0,
            min_dwell_steps=2,
        )
        for _ in range(5):
            out = ctrl.step(drafted_k=4, accepted_count=2)
            self.assertIn(out["current_k"], (0, 3, 4))
            self.assertIn(out["recommended_k"], (0, 3, 4))
            self.assertEqual(out["graph_switch_penalty_ms"], 90.0)

        win = should_draft_at_batch(spec_step_ms=9.0, plain_step_ms=7.0, expected_tokens_per_row=2.8, safety_margin_pct=2.0)
        self.assertTrue(win["enable_draft"])
        self.assertGreater(win["expected_speedup"], 2.0)
        lose = should_draft_at_batch(spec_step_ms=15.0, plain_step_ms=7.0, expected_tokens_per_row=1.5, safety_margin_pct=2.0)
        self.assertFalse(lose["enable_draft"])
        self.assertLess(lose["expected_speedup"], 1.0)

    def test_arc_cross_hardware_falsifications_match(self) -> None:
        m1 = check_known_falsifications(proposal_text="Try monolithic 1kernel_hc down|inject + up|mix fusion")
        self.assertTrue(any(h["id"] == "FALS-1KERNEL-HC-OCCUPANCY-SPILL" for h in m1["matches"]))
        m2 = check_known_falsifications(proposal_text="Apply K=65536 shortlist to small draft mtp-gemma-4-e4b head")
        self.assertTrue(any(h["id"] == "FALS-SMALL-DRAFT-HEAD-SHORTLIST" for h in m2["matches"]))
        m3 = check_known_falsifications(proposal_text="Port hopper_pdl_sm86 gdc_wait to RTX 3090")
        self.assertTrue(any(h["id"] == "FALS-HOPPER-PDL-ON-SM86" for h in m3["matches"]))

    def test_cli_negctl_audit_env_entrypoint(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        p = subprocess.run(
            [sys.executable, "-m", "rooflab", "negctl", "audit-env"],
            cwd=str(repo_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        self.assertEqual(p.returncode, 0, p.stdout)
        data = json.loads(p.stdout)
        self.assertTrue(data["ok"])


if __name__ == "__main__":
    unittest.main()
