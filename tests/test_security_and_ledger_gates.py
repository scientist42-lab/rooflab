"""Prove-It security, privacy-audit, patch-scrubber, and ledger-invariant tests."""

from __future__ import annotations

import importlib.util
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

from orion_opt_lab.ledger import LedgerEntry, append_entry, check_invariants, verify_ledger
from orion_opt_lab.patch_exporter import classify_file_bucket, extract_kill_switches, scrub_patch_text

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_privacy_audit():
    spec = importlib.util.spec_from_file_location("privacy_audit", REPO_ROOT / "scripts" / "privacy_audit.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_png_with_text(keyword: str, value: str) -> bytes:
    """Create a minimal valid 1x1 PNG containing an uncompressed tEXt chunk."""
    def chunk(ctype: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)

    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00\x00\x00\x00")
    text_payload = keyword.encode("latin1") + b"\x00" + value.encode("latin1")
    return sig + chunk(b"IHDR", ihdr) + chunk(b"tEXt", text_payload) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def _sample_kept_entry(**overrides) -> LedgerEntry:
    base = dict(
        seq=0,
        timestamp_utc="2026-11-27T12:00:00Z",
        slice_id="TEST_SLICE",
        hardware_profile="orion_p52_sm61",
        target_model="test-model",
        hypothesis="Synthetic test hypothesis.",
        kill_switch="ORION_DISABLE_TEST=1",
        verdict="KEPT",
        ab_pairs_won=3,
        ab_pairs_total=3,
        pp_delta_pct=1.0,
        tg_delta_pct=2.0,
        parity_status="BIT_EXACT",
        kld_delta=0.0,
        peak_vram_mib=3500,
        vram_cap_mib=3900,
        vm_swap_kb=0,
        unit_tests_passed="all pass",
        notes="clean run",
        metadata={},
    )
    base.update(overrides)
    return LedgerEntry(**base)


class TestPrivacyAuditProveIt(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pa = _load_privacy_audit()

    def test_detects_unix_path_api_key_uuid_dash_and_deny_term(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_home = "/" + "home" + "/alice_example/repo"
            fake_key = "hf_" + "A" * 24
            fake_uuid = "-".join(["12345678", "1234", "5678", "1234", "567812345678"])
            (root / "leak.md").write_text(
                f"path={fake_home}\nkey={fake_key}\nid={fake_uuid}\ndash=a\u2014b\nterm=secretcodename\n",
                encoding="utf-8",
            )
            findings = self.pa.scan_repo(root, deny_terms=["secretcodename"])
            joined = "\n".join(findings)
            self.assertIn("HOME_UNIX_PATH", joined)
            self.assertIn("API_KEY_PATTERN", joined)
            self.assertIn("SESSION_UUID", joined)
            self.assertIn("FORBIDDEN_DASH", joined)
            self.assertIn("DENY_TERM(secretcodename)", joined)

    def test_detects_leaked_path_inside_png_text_chunk(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_home = "/" + "home" + "/bob_example/chart.png"
            (root / "poisoned.png").write_bytes(_make_png_with_text("Software", fake_home))
            findings = self.pa.scan_repo(root)
            self.assertTrue(any("PNG[tEXt]" in f and "HOME_UNIX_PATH" in f for f in findings), findings)

    def test_clean_tree_reports_zero_findings(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "clean.md").write_text("Clean ASCII notes -> 0 leaks.\n", encoding="utf-8")
            (root / "clean.png").write_bytes(_make_png_with_text("Comment", "clean-artifact"))
            self.assertEqual(self.pa.scan_repo(root, deny_terms=["secretcodename"]), [])


class TestPatchExporterGates(unittest.TestCase):
    def test_scrub_patch_text_removes_user_paths_and_dashes(self) -> None:
        raw = (
            f"--- a/{'home'}/alice/ai-stack/foo.cpp\n"
            f" // upstream context \u2014 keep verbatim\n"
            f"-// upstream removed \u2013 keep verbatim\n"
            f"+// path /{'home'}/alice/models/a.gguf \u2014 note\n"
        )
        cleaned = scrub_patch_text(raw)
        self.assertNotIn("alice", cleaned)
        lines = cleaned.splitlines()
        self.assertIn("\u2014", lines[1])
        self.assertIn("\u2013", lines[2])
        self.assertNotIn("\u2014", lines[3])

    def test_privacy_audit_allows_upstream_dash_context_in_patches_only(self) -> None:
        pa = _load_privacy_audit()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "ok.patch").write_text(
                "--- a/foo.cpp\n+++ b/foo.cpp\n@@ -1 +1 @@\n-// upstream \u2014 line\n+// clean - line\n",
                encoding="utf-8",
            )
            self.assertEqual(pa.scan_repo(root), [])
            (root / "bad.patch").write_text(
                "--- a/foo.cpp\n+++ b/foo.cpp\n@@ -1 +1 @@\n+// added \u2014 bad dash\n",
                encoding="utf-8",
            )
            findings = pa.scan_repo(root)
            self.assertTrue(any("bad.patch" in f and "FORBIDDEN_DASH" in f for f in findings), findings)

    def test_extract_kill_switches_and_bucket_classification(self) -> None:
        diff = "+const bool off = getenv(\"ORION_DISABLE_W4_MMVQ_MT\") != nullptr;\n+getenv(\"ORION_W3_GRAPH_STATS\");\n"
        switches = extract_kill_switches(diff)
        self.assertIn("ORION_DISABLE_W4_MMVQ_MT", switches)
        self.assertIn("ORION_W3_GRAPH_STATS", switches)
        self.assertEqual(classify_file_bucket("ggml/src/ggml-cuda/mmvq.cu"), "01_cuda_kernels.patch")
        self.assertEqual(classify_file_bucket("tests/test-dfly-spec.cpp"), "05_tests.patch")


class TestLedgerInvariantsAndTamperDetection(unittest.TestCase):
    def test_rejects_swap_vram_ab_kld_and_dash_violations(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "runs.jsonl"
            with self.assertRaises(ValueError):
                append_entry(p, _sample_kept_entry(vm_swap_kb=64))
            with self.assertRaises(ValueError):
                append_entry(p, _sample_kept_entry(peak_vram_mib=3950))
            with self.assertRaises(ValueError):
                append_entry(p, _sample_kept_entry(ab_pairs_won=2, ab_pairs_total=3))
            with self.assertRaises(ValueError):
                append_entry(p, _sample_kept_entry(parity_status="KLD_PASS", kld_delta=0.02))
            with self.assertRaises(ValueError):
                append_entry(p, _sample_kept_entry(parity_status="BIT_EXACT_4OF5", kld_delta=None))
            ok_partial = _sample_kept_entry(
                slice_id="W5_PARTIAL_OK",
                parity_status="BIT_EXACT_4OF5",
                kld_delta=None,
                metadata={"parity_exception_note": "4/5 presets 100% BIT_EXACT; 1 late tie; no KLD run."},
            )
            append_entry(p, ok_partial)
            errs = check_invariants({"verdict": "REVERTED", "slice_id": "X", "notes": "bad\u2014dash"})
            self.assertTrue(any("Forbidden dash" in e for e in errs))

    def test_detects_tampered_hash_chain(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "runs.jsonl"
            append_entry(p, _sample_kept_entry(slice_id="S1"))
            append_entry(p, _sample_kept_entry(slice_id="S2"))
            self.assertTrue(verify_ledger(p)["ok"])
            # Tamper with S1 notes without recomputing chain
            tampered = p.read_text(encoding="utf-8").replace("clean run", "edited run", 1)
            p.write_text(tampered, encoding="utf-8")
            res = verify_ledger(p)
            self.assertFalse(res["ok"])
            self.assertTrue(any("tampered" in i for i in res["issues"]), res["issues"])


if __name__ == "__main__":
    unittest.main()
