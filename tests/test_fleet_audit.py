"""Cross-OS unit tests for rooflab.fleet_audit and `rooflab audit-fleet` CLI.

Runs cleanly on Linux, macOS, and Windows with zero GPU and zero external dependencies.
"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import rooflab
from rooflab import cli
from rooflab.fleet_audit import (
    CANONICAL_REGIMES,
    FleetGatePolicy,
    audit_fleet,
    evaluate_fleet_entry,
    fleet_audit_to_json,
    load_fleet_inputs,
    normalize_regime,
    render_fleet_audit_ascii,
    render_fleet_audit_markdown,
)


def _passing_ops_entry(
    *,
    model: str = "ModelAlpha-35B",
    regime: str = "Plain B=1",
    wall_us: float = 5000.0,
    stream_gbps: float = 860.0,
    residual_extra_us: float = 0.0,
) -> dict[str, Any]:
    return {
        "model": model,
        "regime": regime,
        "wall_us": wall_us + residual_extra_us,
        "stream_gbps": stream_gbps,
        "sm_count": 82,
        "tokens": 512,
        "ops": [
            {"name": "ffn_gate_up", "op_type": "MUL_MAT_ID", "us": 3000.0, "bytes": int(2400e6), "blocks": 246},
            {"name": "ffn_moe_logits", "op_type": "FUSED:RMS_NORM->MUL_MAT", "us": 1200.0, "bytes": int(60e6), "blocks": 85},
            {"name": "attn_kv", "op_type": "FLASH_ATTN_EXT", "us": 600.0, "bytes": int(240e6), "blocks": 164},
        ],
        "host_sync_us": 200.0,
        "five_bar_decomposition_us": {
            "T_weights_roof_us": 3100.0,
            "T_kv_state_roof_us": 100.0,
            "T_kernel_bw_gap_us": 1400.0,
            "T_graph_launch_tax_us": 200.0,
            "T_host_sync_d2h_us": 200.0,
        },
        "energy": {
            "wall_s": 2.56,
            "nvml_start_mj": 100000,
            "nvml_end_mj": 740000,
            "rapl_start": {
                "by_name": {
                    "package-0": {"energy_uj": 990000000, "max_energy_range_uj": 1000000000},
                    "dram": {"energy_uj": 10000000, "max_energy_range_uj": 1000000000},
                }
            },
            "rapl_end": {
                "by_name": {
                    "package-0": {"energy_uj": 40000000, "max_energy_range_uj": 1000000000},
                    "dram": {"energy_uj": 20000000, "max_energy_range_uj": 1000000000},
                }
            },
            "vmswap_kb": 0,
            "majflt": 0,
            "aer_correctable": 0,
            "aer_nonfatal": 0,
            "aer_fatal": 0,
            "pcie_replay_counter": 0,
        },
        "parity": {
            "ref_logprobs": [
                {"top_logprobs": [{"id": 10, "logprob": -0.05}, {"id": 11, "logprob": -3.1}]},
                {"top_logprobs": [{"id": 20, "logprob": -0.10}, {"id": 21, "logprob": -2.4}]},
            ],
            "cand_logprobs": [
                {"top_logprobs": [{"id": 10, "logprob": -0.05}, {"id": 11, "logprob": -3.1}]},
                {"top_logprobs": [{"id": 20, "logprob": -0.10}, {"id": 21, "logprob": -2.4}]},
            ],
        },
        "ptxas": {
            "sm_80": {"nonzero_spills": 0, "spill_bytes": 0, "stack_bytes": 0, "max_regs": 56},
            "sm_86": {"nonzero_spills": 0, "spill_bytes": 0, "stack_bytes": 0, "max_regs": 55},
            "sm_89": {"nonzero_spills": 0, "spill_bytes": 0, "stack_bytes": 0, "max_regs": 55},
            "fma_efficiency_ratio": 0.91,
            "compute_to_shuffle_ratio": 7.8,
        },
        "sanitizer": {
            "memcheck_errors": 0,
            "racecheck_errors": 0,
            "synccheck_errors": 0,
            "passed": True,
        },
        "ab_ba": {
            "baseline_samples": [200.0, 200.2, 199.8, 200.1, 199.9, 200.0],
            "candidate_samples": [212.0, 212.4, 211.8, 212.2, 211.9, 212.1],
            "pair_orders": ["AB", "BA", "AB", "BA", "AB", "BA"],
        },
    }


class TestFleetAuditCore(unittest.TestCase):
    def test_lazy_exports_available(self) -> None:
        self.assertIs(rooflab.audit_fleet, audit_fleet)
        self.assertIs(rooflab.FleetGatePolicy, FleetGatePolicy)
        self.assertIs(rooflab.render_fleet_audit_markdown, render_fleet_audit_markdown)
        self.assertIs(rooflab.render_fleet_audit_ascii, render_fleet_audit_ascii)

    def test_regime_normalization(self) -> None:
        self.assertEqual(normalize_regime("plain_b1"), "Plain B=1")
        self.assertEqual(normalize_regime("b=1"), "Plain B=1")
        self.assertEqual(normalize_regime("speculative"), "Speculative")
        self.assertEqual(normalize_regime("mtp"), "Speculative")
        self.assertEqual(normalize_regime("long_ctx"), "Long-Ctx")
        self.assertEqual(normalize_regime("64k"), "Long-Ctx")
        self.assertEqual(normalize_regime("concurrency"), "Concurrency")
        self.assertEqual(normalize_regime("c8"), "Concurrency")
        self.assertEqual(normalize_regime("Custom-Prefill"), "Custom-Prefill")

    def test_full_passing_four_regime_scorecard_with_rapl_wraparound(self) -> None:
        entries = [
            _passing_ops_entry(model="ModelAlpha-35B", regime="Plain B=1", wall_us=5000.0),
            _passing_ops_entry(model="ModelAlpha-35B", regime="Speculative", wall_us=2500.0),
            _passing_ops_entry(model="ModelBeta-27B", regime="Long-Ctx", wall_us=8000.0),
            _passing_ops_entry(model="ModelBeta-27B", regime="Concurrency", wall_us=6000.0),
        ]
        # Keep 5-bar sums exact for all 4 entries
        entries[1]["five_bar_decomposition_us"]["T_weights_roof_us"] = 600.0
        entries[2]["five_bar_decomposition_us"]["T_weights_roof_us"] = 6100.0
        entries[3]["five_bar_decomposition_us"]["T_weights_roof_us"] = 4100.0

        report = audit_fleet(
            entries,
            policy=FleetGatePolicy(require_all_gates=True, require_sanitizer_clean=True, require_ab_win=True),
            label="Four-Regime Fleet Audit",
        )
        self.assertEqual(report["schema"], "rooflab_fleet_audit_v1")
        self.assertTrue(report["overall_passed"])
        self.assertEqual(report["n_entries"], 4)
        self.assertEqual(report["n_pass"], 4)
        self.assertEqual(report["n_fail"], 0)
        self.assertEqual(report["regimes"], list(CANONICAL_REGIMES))

        # Check NVML mJ (640 J) + wraparound RAPL uJ (50 J pkg + 10 J dram = 60 J host -> 700 J system)
        eh0 = report["entries"][0]["energy_hygiene"]
        self.assertAlmostEqual(eh0["gpu_joules"], 640.0, places=3)
        self.assertAlmostEqual(eh0["host_cpu_pkg_joules"], 50.0, places=3)
        self.assertAlmostEqual(eh0["host_dram_joules"], 10.0, places=3)
        self.assertAlmostEqual(eh0["host_total_joules"], 60.0, places=3)
        self.assertAlmostEqual(eh0["total_system_joules"], 700.0, places=3)
        self.assertTrue(eh0["full_system_energy_available"])

        # Check AB/BA computed via paired_ab_analysis
        ab0 = report["entries"][0]["ab_stats"]
        self.assertEqual(ab0["verdict"], "STAT_WIN")
        self.assertEqual(ab0["n_pairs"], 6)
        self.assertLessEqual(ab0["p_perm"], 0.03125)
        self.assertGreater(ab0["mean_delta_pct"], 5.0)

        # Check top recoverable valleys sorted descending
        top_v = report["top_recoverable_valleys"]
        self.assertGreater(len(top_v), 0)
        for i in range(len(top_v) - 1):
            self.assertGreaterEqual(top_v[i]["recoverable_us"], top_v[i + 1]["recoverable_us"])

        # Render strict JSON, Markdown, and <=78-col pure ASCII with zero forbidden dashes
        jtxt = fleet_audit_to_json(report)
        self.assertEqual(json.loads(jtxt)["n_pass"], 4)
        md = render_fleet_audit_markdown(report)
        self.assertNotIn("\u2014", md)
        self.assertNotIn("\u2013", md)
        self.assertIn("## Multi-Model x Multi-Regime Matrix", md)
        self.assertIn("ModelAlpha-35B", md)
        asc = render_fleet_audit_ascii(report)
        self.assertNotIn("\u2014", asc)
        self.assertNotIn("\u2013", asc)
        for line in asc.splitlines():
            self.assertLessEqual(len(line), 78)

    def test_conservation_violation_recomputed_not_trusted(self) -> None:
        # Even if input claims conservation_err_pct = 0.0, audit_fleet recomputes from 5 bars
        entry = {
            "model": "DriftedModel",
            "regime": "Plain B=1",
            "wall_us": 5000.0,
            "stream_gbps": 860.0,
            "five_bar_decomposition_us": {
                "T_total_us": 5000.0,
                "T_weights_roof_us": 3000.0,
                "T_kv_state_roof_us": 100.0,
                "T_kernel_bw_gap_us": 1000.0,
                "T_graph_launch_tax_us": 200.0,
                "T_host_sync_d2h_us": 200.0,
                "conservation_err_pct": 0.0,  # stale/wrong! actual residual is 500 us = 10%
            },
        }
        ev = evaluate_fleet_entry(entry)
        self.assertFalse(ev["passed"])
        self.assertEqual(ev["gate_status"], "FAIL")
        self.assertTrue(ev["conservation_valleys"]["conservation_violation"])
        self.assertAlmostEqual(ev["conservation_valleys"]["unexplained_residual_pct"], 10.0, places=2)
        self.assertTrue(any("CONSERVATION_VIOLATION" in f for f in ev["blocking_failures"]))

    def test_gate_failures_for_spill_sanitizer_kld_hygiene_and_confounded_ab(self) -> None:
        bad = _passing_ops_entry(model="BrokenKernel")
        bad["energy"]["vmswap_kb"] = 4096
        bad["energy"]["majflt"] = 2
        bad["energy"]["aer_fatal"] = 1
        bad["parity"] = {
            "max_abs_logprob_diff": 0.25,
            "kl_div": 0.05,
            "top1_agreement": 0.62,
            "nan_detected": True,
        }
        bad["ptxas"] = {"sm_86": {"nonzero_spills": 1, "spill_store_bytes": 32, "spill_load_bytes": 32, "stack_bytes": 16}}
        bad["sanitizer"] = {"memcheck_errors": 3, "racecheck_errors": 0, "synccheck_errors": 0}
        bad["ab_ba"] = {
            "n_pairs": 6,
            "mean_delta_pct": 2.5,
            "p_perm": 0.0156,
            "position_bias_warning": True,
            "drift_warning": False,
            "confound_warning": True,
        }

        ev = evaluate_fleet_entry(bad)
        self.assertFalse(ev["passed"])
        joined = "\n".join(ev["blocking_failures"])
        self.assertIn("VMSWAP_NONZERO", joined)
        self.assertIn("MAJFLT_NONZERO", joined)
        self.assertIn("PCIE_AER_ERRORS", joined)
        self.assertIn("PARITY_FAIL", joined)
        self.assertIn("PTXAS_SPILL_FAIL", joined)
        self.assertIn("SANITIZER_FAIL", joined)
        self.assertIn("AB_CONFOUNDED", joined)

    def test_merge_complementary_files_and_manifest_refs_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            valleys_p = root / "valleys_m1.json"
            ab_p = root / "ab_m1.json"
            forensics_p = root / "forensics.json"
            manifest_p = root / "manifest.json"
            out_json = root / "scorecard.json"
            out_md = root / "scorecard.md"

            valleys_p.write_text(
                json.dumps(
                    {
                        "schema": "rooflab_bandwidth_valleys_v1",
                        "model": "ModelOne",
                        "regime": "Plain B=1",
                        "wall_us": 4000.0,
                        "stream_gbps": 860.0,
                        "conservation_mode": "five_bar",
                        "unexplained_residual_us": 4.0,
                        "unexplained_residual_pct": 0.1,
                        "conservation_violation": False,
                        "pct_time_below_75_stream": 42.0,
                        "pct_time_dead_below_10_stream": 8.0,
                        "recoverable_us_valleys": 420.0,
                        "recoverable_us_valleys_incl_host": 540.0,
                        "top_valley_offenders": [
                            {
                                "name": "router_gemv",
                                "op_type": "MUL_MAT",
                                "valley_band": "DEAD_VALLEY_LT10",
                                "us": 300.0,
                                "eff_gbps": 40.0,
                                "stream_util_pct": 4.6,
                                "recoverable_us_at_target": 280.0,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            ab_p.write_text(
                json.dumps(
                    {
                        "slice": "s_test",
                        "regime": "Plain B=1",
                        "ptxas": {"sm_86": {"nonzero_spills": 0, "spill_bytes": 0, "stack_bytes": 0}},
                        "models": {
                            "ModelOne": {
                                "ab_ba": {
                                    "n_pairs": 6,
                                    "off_mean_tps": 240.0,
                                    "on_mean_tps": 250.0,
                                    "mean_delta_pct": 4.17,
                                    "ci95_half_pct": 0.8,
                                    "p_perm_one_sided": 0.0156,
                                    "wins": "6/6",
                                    "position_bias_warning": False,
                                    "drift_warning": False,
                                    "max_vmswap_kb": 0,
                                    "energy_summary": {
                                        "on_mean_gpu_mj": 1200000.0,
                                        "on_mean_rapl_package0_uj": 200000000.0,
                                        "on_mean_rapl_dram_uj": 25000000.0,
                                    },
                                },
                                "parity": {
                                    "max_abs_logprob_diff": 0.0,
                                    "kl_div": 0.0,
                                    "top1_agreement": 1.0,
                                    "nan_detected": False,
                                },
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            forensics_p.write_text(
                json.dumps(
                    {
                        "silicon_constants": {"sm_count": 82, "vram_stream_p2_gbps": 861.5},
                        "models_9_five_bar": [
                            {
                                "model": "ModelTwo",
                                "arch": "moe_test",
                                "measured_plain_b1": {"avg_tps": 150.0, "us_per_tok": 6666.7, "vmswap_kb": 0},
                                "five_bar_decomposition_us": {
                                    "T_total_us": 6666.7,
                                    "T_weights_roof_us": 4000.0,
                                    "T_kv_state_roof_us": 100.0,
                                    "T_kernel_bw_gap_us": 2000.0,
                                    "T_graph_launch_tax_us": 366.7,
                                    "T_host_sync_d2h_us": 200.0,
                                },
                                "bandwidth_valley_duty_cycle": {
                                    "stream_gbps_ref": 861.5,
                                    "lt_75pct_stream_pct_of_op_time": 70.0,
                                    "lt_10pct_dead_valley_pct_of_op_time": 18.0,
                                    "recoverable_us_all_valleys_lt75_at_92pct": 1500.0,
                                },
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            manifest_p.write_text(
                json.dumps(
                    {
                        "entries": [
                            {
                                "model": "ModelThree",
                                "regime": "Long-Ctx",
                                "valleys_file": "valleys_m1.json",
                                "parity": {"max_abs_logprob_diff": 1e-4, "kl_div": 1e-6, "top1_agreement": 1.0},
                                "ptxas": {"spill_bytes": 0, "stack_bytes": 0},
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            # Merging valleys_p + ab_p should produce a single combined ModelOne::Plain B=1 entry
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(
                    [
                        "audit-fleet",
                        str(valleys_p),
                        str(ab_p),
                        str(forensics_p),
                        str(manifest_p),
                        "--strict",
                        "--json",
                        "--out",
                        str(out_json),
                        "--md-out",
                        str(out_md),
                    ]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["overall_passed"])
            self.assertEqual(payload["n_entries"], 3)
            m1 = [e for e in payload["entries"] if e["model"] == "ModelOne"][0]
            self.assertTrue(m1["conservation_valleys"]["present"])
            self.assertTrue(m1["ab_stats"]["present"])
            self.assertTrue(m1["spill_sanitizer"]["zero_spill_ok"])
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_md.is_file())

            # Strict failure exit code = 2 when a broken file is passed
            bad_p = root / "bad.json"
            bad_p.write_text(json.dumps(_passing_ops_entry(residual_extra_us=500.0)), encoding="utf-8")
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli.main(["audit-fleet", str(bad_p), "--strict", "--md"])
            self.assertEqual(rc2, 2)
            self.assertIn("Blocking Gate Failures", buf2.getvalue())

    def test_load_directory_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "a.json").write_text(json.dumps(_passing_ops_entry(model="DirModelA")), encoding="utf-8")
            (d / "b.json").write_text(json.dumps(_passing_ops_entry(model="DirModelB")), encoding="utf-8")
            loaded = load_fleet_inputs([d])
            self.assertEqual(len(loaded), 2)


if __name__ == "__main__":
    unittest.main()
