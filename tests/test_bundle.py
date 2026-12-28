"""Positive, negative, zero-numpy CLI, and atlas_bundle_v1 interop tests for rooflab.bundle."""

from __future__ import annotations

import copy
import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import rooflab
from rooflab.bundle import (
    ATLAS_SCHEMA_VERSION,
    BUNDLE_SCHEMA_VERSION,
    build_measurement_bundle,
    build_record_entry,
    canonical_raw_sha256,
    collect_host_bundle,
    compare_measurement_bundles,
    import_atlas_bundle,
    render_bundle_csv,
    render_bundle_jsonl,
    sanitize_bundle_value,
    validate_measurement_bundle,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestMeasurementBundle(unittest.TestCase):
    def test_lazy_public_exports_match_module_symbols(self) -> None:
        self.assertIs(rooflab.build_measurement_bundle, build_measurement_bundle)
        self.assertIs(rooflab.collect_host_bundle, collect_host_bundle)
        self.assertIs(rooflab.validate_measurement_bundle, validate_measurement_bundle)
        self.assertIs(rooflab.compare_measurement_bundles, compare_measurement_bundles)
        self.assertIs(rooflab.render_bundle_csv, render_bundle_csv)
        self.assertIs(rooflab.render_bundle_jsonl, render_bundle_jsonl)

    def test_checked_in_reference_bundles_validate_strictly(self) -> None:
        bdir = REPO_ROOT / "bundles"
        files = sorted(bdir.glob("*.json"))
        self.assertGreaterEqual(len(files), 2)
        for path in files:
            doc = json.loads(path.read_text(encoding="utf-8"))
            errs = validate_measurement_bundle(doc, repo_root=REPO_ROOT, check_hashes=True, strict_controls=True)
            self.assertEqual(errs, [], f"{path.name}: {errs}")
            self.assertEqual(doc["schema_version"], BUNDLE_SCHEMA_VERSION)

    def test_forward_extensible_future_record_and_atlas_bundle_interop(self) -> None:
        # 1. Simulate a future custom record (e.g., NPU + thermal rail sweep) not built into extractors
        custom_raw = {
            "schema_version": "future_npu_v1",
            "rooflab_metrics": [
                {"name": "npu.mall_hit_16mib", "value": 93.5, "unit": "pct", "kind": "invariant"},
                {"name": "npu.read_bw_16mib", "value": 191.2, "unit": "GB/s", "kind": "board_dependent"},
            ],
            "rooflab_controls": [
                {"name": "npu_device_live", "passed": True},
            ],
        }
        future_bundle = build_measurement_bundle(
            bundle_id="future_apu_pilot",
            provenance={
                "timestamp_utc": "2026-12-28T12:00:00Z",
                "system": "linux",
                "platform": "Linux 6.14",
                "hardware_label": "Future APU Board",
                "vmswap_kb_pre": 0,
                "vmswap_kb_post": 0,
            },
            records={
                "npu_mall": build_record_entry(record_id="npu_mall", raw=custom_raw, kind="npu_probe"),
            },
            extensions={"collector_tag": "extensible-test"},
        )
        self.assertEqual(validate_measurement_bundle(future_bundle, check_hashes=True, strict_controls=True), [])

        # 2. Import an atlas_bundle_v1 artifact seamlessly and compare mixed schemas
        atlas_raw_probe = {"cliff_sweep": [{"label": "16M_CACHED", "mall_hit_pct": 98.78}]}
        atlas_doc = {
            "schema_version": ATLAS_SCHEMA_VERSION,
            "bundle_id": "atlas_second_board",
            "provenance": {
                "timestamp_utc": "2026-12-28T12:30:00Z",
                "board_product": "Framework Desktop",
                "bios_version": "1.09",
                "rocm_version": "10.2",
                "kernel_release": "6.14.0-generic",
                "ppt_limit_w": 95.0,
                "vmswap_kb_pre": 0,
                "vmswap_kb_post": 0,
            },
            "probes": {
                "npu_mall": {
                    "probe_version": "1.0",
                    "status": "ok",
                    "metrics": [
                        {"name": "npu.mall_hit_16mib", "value": 92.8, "unit": "pct", "kind": "invariant"},
                        {"name": "npu.read_bw_16mib", "value": 175.0, "unit": "GB/s", "kind": "board_dependent"},
                    ],
                    "controls": [{"name": "npu_device_live", "passed": True}],
                    "raw_sha256": canonical_raw_sha256(atlas_raw_probe),
                    "raw": atlas_raw_probe,
                }
            },
        }
        self.assertEqual(validate_measurement_bundle(atlas_doc, check_hashes=True, strict_controls=True), [])
        imported = import_atlas_bundle(atlas_doc)
        self.assertEqual(imported["schema_version"], BUNDLE_SCHEMA_VERSION)

        md = compare_measurement_bundles([future_bundle, atlas_doc])
        self.assertIn("MATCH (-0.70)", md)
        self.assertIn("-16.20 (-8.5%)", md)

        csv_out = render_bundle_csv([future_bundle, atlas_doc])
        rows = list(csv.DictReader(io.StringIO(csv_out)))
        self.assertEqual(len(rows), 4)

        jsonl_out = render_bundle_jsonl([atlas_doc])
        jrows = [json.loads(line) for line in jsonl_out.splitlines()]
        self.assertEqual(len(jrows), 2)
        self.assertEqual(jrows[0]["bundle_id"], "atlas_second_board")

    def test_negative_controls_reject_bad_hashes_traversal_nonfinite_and_privacy_leaks(self) -> None:
        base = json.loads((REPO_ROOT / "bundles" / "strix_halo_gfx1151_v070.json").read_text(encoding="utf-8"))

        # 1. Tampered raw_sha256 rejected
        bad_sha = copy.deepcopy(base)
        bad_sha["records"]["silicon_profile"]["raw_sha256"] = "0" * 64
        errs = validate_measurement_bundle(bad_sha, repo_root=REPO_ROOT, check_hashes=True)
        self.assertTrue(any("disagrees" in e for e in errs))

        # 2. Path traversal in raw_ref rejected
        bad_ref = copy.deepcopy(base)
        bad_ref["records"]["silicon_profile"]["raw_ref"] = "../../etc/passwd"
        errs = validate_measurement_bundle(bad_ref, repo_root=REPO_ROOT, check_hashes=True)
        self.assertTrue(any("escapes repository root" in e for e in errs))

        # 3. Non-finite and boolean values rejected
        for bad_val in (float("nan"), float("inf"), True):
            bad_num = copy.deepcopy(base)
            bad_num["records"]["silicon_profile"]["metrics"][0]["value"] = bad_val
            errs = validate_measurement_bundle(bad_num, repo_root=REPO_ROOT, check_hashes=False)
            self.assertTrue(any("finite number" in e for e in errs))

        # 4. Duplicate metric name rejected
        dup = copy.deepcopy(base)
        dup["records"]["silicon_profile"]["metrics"].append(
            copy.deepcopy(dup["records"]["silicon_profile"]["metrics"][0])
        )
        errs = validate_measurement_bundle(dup, repo_root=REPO_ROOT, check_hashes=False)
        self.assertTrue(any("duplicate metric name" in e for e in errs))

        # 5. Unsanitized path, UUID, IP, and em-dash rejected; sanitizer cleans them all
        path_parts = ("home", "alice", "models", "test.gguf")
        uuid_parts = ("12345678", "aaaa", "bbbb", "cccc", "1234567890ab")
        ip_parts = ("192", "168", "1", "42")
        fake_path = "/" + "/".join(path_parts)
        fake_uuid = "-".join(uuid_parts)
        fake_ip = ".".join(ip_parts)
        leaked = copy.deepcopy(base)
        leaked["notes"] = f"path={fake_path} id={fake_uuid} host={fake_ip} \u2014 test"
        errs = validate_measurement_bundle(leaked, repo_root=REPO_ROOT, check_hashes=False)
        self.assertTrue(any("local user path" in e for e in errs))
        self.assertTrue(any("raw UUID" in e for e in errs))
        self.assertTrue(any("private IP" in e for e in errs))
        self.assertTrue(any("em-dash" in e for e in errs))

        cleaned = sanitize_bundle_value(leaked)
        self.assertEqual(validate_measurement_bundle(cleaned, repo_root=REPO_ROOT, check_hashes=False), [])

        # 6. Failed control passes non-strict validation, fails strict_controls
        bad_ctrl = copy.deepcopy(base)
        bad_ctrl["records"]["silicon_profile"]["controls"][0]["passed"] = False
        self.assertEqual(validate_measurement_bundle(bad_ctrl, check_hashes=False, strict_controls=False), [])
        strict_errs = validate_measurement_bundle(bad_ctrl, check_hashes=False, strict_controls=True)
        self.assertTrue(any("failed" in e for e in strict_errs))

    def test_cli_bundle_collect_validate_compare_without_numpy(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rooflab_bundle_cli_") as tmp:
            out_bundle = Path(tmp) / "host_bundle.json"
            out_csv = Path(tmp) / "compare.csv"
            script = (
                "import sys\n"
                "sys.modules['numpy'] = None\n"
                "from rooflab.cli import main\n"
                f"assert main(['bundle', 'collect', '--bundle-id', 'ci_host_smoke', '--out', {str(out_bundle)!r}]) == 0\n"
                f"assert main(['bundle', 'validate', {str(out_bundle)!r}]) == 0\n"
                f"assert main(['bundle', 'compare', {str(REPO_ROOT / 'bundles' / 'strix_halo_gfx1151_v070.json')!r}, {str(out_bundle)!r}, '--repo-root', {str(REPO_ROOT)!r}, '--format', 'csv', '--out', {str(out_csv)!r}]) == 0\n"
                "print('BUNDLE_CLI_ZERO_NUMPY_OK')\n"
            )
            env = dict(os.environ)
            env["PYTHONPATH"] = str(REPO_ROOT)
            proc = subprocess.run(
                [sys.executable, "-B", "-c", script],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            self.assertIn("BUNDLE_CLI_ZERO_NUMPY_OK", proc.stdout)
            bundle = json.loads(out_bundle.read_text(encoding="utf-8"))
            self.assertEqual(bundle["schema_version"], BUNDLE_SCHEMA_VERSION)
            self.assertIn("doctor", bundle["records"])
            self.assertIn("probe", bundle["records"])
            self.assertTrue(out_csv.is_file())


if __name__ == "__main__":
    unittest.main()
