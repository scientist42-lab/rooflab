"""Unit tests for the slimmed Von-Neumann core (`vn_framework.py`) and its 4 bug fixes."""

from __future__ import annotations

import contextlib
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path

from orion_opt_lab.cli import main as cli_main
from orion_opt_lab.hysteresis_cache import EmpiricalMRC
from orion_opt_lab.roofline_probe import BUILTIN_PROFILES
from orion_opt_lab.spec_control import EwmaAcceptanceEstimator
from orion_opt_lab.vn_framework import (
    REFERENCE_WORKLOADS,
    VN_PROFILES,
    ExecutionRegime,
    HardwareDomain,
    TierKind,
    VonNeumannProfile,
    WorkloadSpec,
    classify_regime,
    estimate_shannon_and_speculation,
    framework_plan_to_ascii,
    framework_plan_to_dict,
    optimize_placement,
    resolve_vn_profile,
    solve_roofline,
)
from orion_opt_lab.wsp_inspect import GGUF_MAGIC, GGUF_TYPE_STRING, GGUF_TYPE_UINT32


def _pack_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_minimal_gguf(path: Path) -> None:
    kvs = [
        ("general.architecture", GGUF_TYPE_STRING, _pack_string("qwen3moe")),
        ("general.name", GGUF_TYPE_STRING, _pack_string("Synthetic-VN-MoE")),
        ("general.alignment", GGUF_TYPE_UINT32, struct.pack("<I", 32)),
        ("qwen3moe.block_count", GGUF_TYPE_UINT32, struct.pack("<I", 24)),
        ("qwen3moe.context_length", GGUF_TYPE_UINT32, struct.pack("<I", 32768)),
        ("qwen3moe.embedding_length", GGUF_TYPE_UINT32, struct.pack("<I", 2048)),
        ("qwen3moe.attention.head_count", GGUF_TYPE_UINT32, struct.pack("<I", 16)),
        ("qwen3moe.attention.head_count_kv", GGUF_TYPE_UINT32, struct.pack("<I", 2)),
        ("qwen3moe.attention.key_length", GGUF_TYPE_UINT32, struct.pack("<I", 128)),
        ("qwen3moe.expert_count", GGUF_TYPE_UINT32, struct.pack("<I", 64)),
        ("qwen3moe.expert_used_count", GGUF_TYPE_UINT32, struct.pack("<I", 8)),
    ]
    buf = bytearray(GGUF_MAGIC + struct.pack("<IQQ", 3, 1, len(kvs)))
    for k, vt, val in kvs:
        buf.extend(_pack_string(k) + struct.pack("<I", vt) + val)
    buf.extend(_pack_string("blk.0.ffn_down_exps.weight") + struct.pack("<IQQIQ", 2, 256, 32, 12, 0))
    if len(buf) % 32:
        buf.extend(b"\x00" * (32 - len(buf) % 32))
    buf.extend(bytes(32 * 144))
    path.write_bytes(bytes(buf))


class TestLeanVnFrameworkFixes(unittest.TestCase):
    """Verify all 4 structural bug fixes, conservation laws, and lean code size."""

    def test_bug1_per_tier_flops_moe_k_active_partial_loops_and_replay_ssm(self) -> None:
        p52 = VN_PROFILES["orion-p52-p1000"]

        # 1a. MoE batch FLOPs scale with k_active * B (NOT u_eff * B) and split GPU vs CPU TOPS
        wl = REFERENCE_WORKLOADS["qwen36-35b-a3b"]
        r1 = solve_roofline(p52, wl, regime=ExecutionRegime.HYBRID_MOE_CACHE, batch_size=1)
        r4 = solve_roofline(p52, wl, regime=ExecutionRegime.HYBRID_MOE_CACHE, batch_size=4)
        self.assertAlmostEqual(r4.active_flops / r1.active_flops, 4.0, places=3)
        # CPU compute time must reflect CPU TOPS (1.488 TOPS), not blended GPU TOPS
        self.assertGreater(r4.cpu_compute_time_ms, r4.gpu_compute_time_ms)

        # 1b. Inkling-2-Mini partial looped layers (12/24 = 0.5 -> 2.0x stream, not 3.0x)
        ink = REFERENCE_WORKLOADS["inkling2-mini-256k"]
        ink_full3x = WorkloadSpec(**{**ink.__dict__, "looped_layer_fraction": 1.0})
        self.assertAlmostEqual(ink.effective_loop_multiplier, 2.0, places=3)
        ink_plan = optimize_placement(p52, ink)
        ink_3x_plan = optimize_placement(p52, ink_full3x)
        self.assertGreater(ink_plan.roofline.realistic_b1_tok_s, 8.5)
        self.assertGreater(ink_plan.roofline.realistic_b1_tok_s, ink_3x_plan.roofline.realistic_b1_tok_s * 1.35)

        # 1c. ReplaySSM savings actually reduce Tier-0 overhead (not dead code!)
        wl_no_ssm = WorkloadSpec(**{**wl.__dict__, "n_recurrent_layers": 0})
        pl_ssm = optimize_placement(p52, wl)
        pl_no = optimize_placement(p52, wl_no_ssm)
        self.assertTrue(pl_ssm.replay_ssm_enabled)
        self.assertGreater(pl_ssm.replay_ssm_savings_mib, 100.0)
        self.assertLess(pl_ssm.runtime_overhead_mib, pl_no.runtime_overhead_mib)

    def test_bug2_empirical_mrc_replaces_hardcoded_power_law(self) -> None:
        p52 = VN_PROFILES["orion-p52-p1000"]
        wl = REFERENCE_WORKLOADS["qwen36-35b-a3b"]

        # Uncalibrated fallback uses honest linear floor, flagged calibrated=False
        pl_uncal = optimize_placement(p52, wl)
        self.assertFalse(pl_uncal.moe_hit_rate_calibrated)
        expected_lin = pl_uncal.moe_cache_mib / wl.expert_weight_mib
        self.assertAlmostEqual(pl_uncal.moe_cache_hit_rate_est, expected_lin, places=3)

        # Empirical MRC curve overrides hit rate cleanly and flags calibrated=True
        mrc = EmpiricalMRC.from_points([(0.0, 0.0), (0.05, 0.35), (0.10, 0.52), (1.0, 1.0)])
        pl_cal = optimize_placement(p52, wl, mrc_curve=mrc)
        self.assertTrue(pl_cal.moe_hit_rate_calibrated)
        self.assertGreater(pl_cal.moe_cache_hit_rate_est, 0.30)
        self.assertGreater(pl_cal.roofline.realistic_b1_tok_s, pl_uncal.roofline.realistic_b1_tok_s)

    def test_bug3_layer0_contention_pcie_alpha_beta_and_overlap_ceiling(self) -> None:
        p52 = VN_PROFILES["orion-p52-p1000"]
        wl = REFERENCE_WORKLOADS["qwen36-35b-a3b"]
        r = solve_roofline(p52, wl, regime=ExecutionRegime.HYBRID_MOE_CACHE, moe_cache_hit_rate=0.25)
        self.assertGreater(r.r_min_eff, 0.0)
        self.assertGreater(r.xfer_time_ms, 0.0)
        self.assertLess(r.overlap_step_ms, r.serial_step_ms)
        self.assertGreater(r.overlap_ceiling_tok_s, r.realistic_b1_tok_s)

        # Raising pcie_alpha_us must strictly increase xfer_time_ms
        p52_hi_alpha = VonNeumannProfile(**{**p52.__dict__, "backend_quirks": {**p52.backend_quirks, "pcie_alpha_us": 40.0}})
        r_hi = solve_roofline(p52_hi_alpha, wl, regime=ExecutionRegime.HYBRID_MOE_CACHE, moe_cache_hit_rate=0.25)
        self.assertGreater(r_hi.xfer_time_ms, r.xfer_time_ms)

    def test_bug4_no_static_priors_and_ewma_spec_control(self) -> None:
        p52 = VN_PROFILES["orion-p52-p1000"]
        wl = REFERENCE_WORKLOADS["lfm25-24b-a2b"]

        # Without live observed_alpha -> uncalibrated, never fabricates a fake win
        sp_uncal = estimate_shannon_and_speculation(p52, wl, regime=ExecutionRegime.HYBRID_MOE_CACHE)
        self.assertFalse(sp_uncal.calibrated)
        self.assertFalse(sp_uncal.beats_plain_decode)
        self.assertEqual(sp_uncal.optimal_k, 0)
        self.assertEqual(sp_uncal.predicted_spec_speedup, 1.0)

        # Low acceptance (real DSpark ~0.25) -> K*=0 (fixes wrong-sign 1.27x WIN bug!)
        sp_low = estimate_shannon_and_speculation(p52, wl, regime=ExecutionRegime.HYBRID_MOE_CACHE, alpha_override=0.25)
        self.assertTrue(sp_low.calibrated)
        self.assertFalse(sp_low.beats_plain_decode)
        self.assertEqual(sp_low.optimal_k, 0)

        # High observed acceptance via live EWMA on Gemma-4-E2B -> clear speedup win
        est = EwmaAcceptanceEstimator(k_max=4)
        for _ in range(10):
            est.update(3, 3)
        sp_hi = estimate_shannon_and_speculation(
            p52, REFERENCE_WORKLOADS["gemma4-e2b-q4"], regime=ExecutionRegime.FULL_GPU_RESIDENT, estimator=est
        )
        self.assertTrue(sp_hi.calibrated)
        self.assertTrue(sp_hi.beats_plain_decode)
        self.assertGreaterEqual(sp_hi.optimal_k, 2)
        self.assertGreater(sp_hi.predicted_spec_speedup, 1.8)

    def test_all_regimes_conservation_legacy_adapters_and_cli(self) -> None:
        for legacy_key in BUILTIN_PROFILES:
            prof = resolve_vn_profile(legacy_key)
            self.assertIsInstance(prof, VonNeumannProfile)
            self.assertGreater(prof.host_tier().usable_mib, 0.0)

        # Check conservation + <=74-col pure ASCII across all profiles x workloads
        for pid, prof in VN_PROFILES.items():
            for wkey, wl in REFERENCE_WORKLOADS.items():
                pl = optimize_placement(prof, wl)
                self.assertTrue(pl.safety_proof["weight_conservation_ok"], f"{pid} x {wkey}")
                self.assertTrue(pl.safety_proof["active_byte_conservation_ok"], f"{pid} x {wkey}")
                self.assertEqual(pl.safety_proof["vm_swap_target_kb"], 0)
                box = framework_plan_to_ascii(pl, max_width=74)
                self.assertNotIn("\u2014", box)
                self.assertNotIn("\u2013", box)
                for ln in box.splitlines():
                    self.assertLessEqual(len(ln), 74)
                json.dumps(framework_plan_to_dict(pl))

        # Check all 6 regimes reachable
        p52 = VN_PROFILES["orion-p52-p1000"]
        self.assertEqual(classify_regime(p52, REFERENCE_WORKLOADS["gemma4-e2b-q4"]).regime, ExecutionRegime.FULL_GPU_RESIDENT)
        self.assertEqual(classify_regime(VN_PROFILES["amd-strix-halo-apu"], REFERENCE_WORKLOADS["moe-80b-a6b-q4"]).regime, ExecutionRegime.FULL_UMA_RESIDENT)
        self.assertEqual(classify_regime(p52, REFERENCE_WORKLOADS["qwen36-35b-a3b"]).regime, ExecutionRegime.HYBRID_MOE_CACHE)
        self.assertEqual(classify_regime(p52, WorkloadSpec("Dense12B", "llama", 12000.0, 11600.0, token_embd_mib=400.0)).regime, ExecutionRegime.HYBRID_LAYER_SPLIT)
        self.assertEqual(classify_regime(VN_PROFILES["epyc-cpu-only"], REFERENCE_WORKLOADS["moe-80b-a6b-q4"]).regime, ExecutionRegime.CPU_ONLY_RESIDENT)
        self.assertEqual(classify_regime(p52, REFERENCE_WORKLOADS["moe-80b-a6b-q4"]).regime, ExecutionRegime.NVME_STREAMING_REQUIRED)

        # CLI synthetic GGUF + --alpha smoke test
        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "mini.gguf"
            _write_minimal_gguf(gp)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["vn-plan", "--model", str(gp), "--profile", "amd-strix-halo-apu", "--alpha", "0.80", "--json"])
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["regime"], "FULL_UMA_RESIDENT")

    def test_vn_framework_is_lean_clean_and_bug_free(self) -> None:
        src = (Path(__file__).resolve().parent.parent / "orion_opt_lab" / "vn_framework.py").read_text(encoding="utf-8")
        lines = src.splitlines()
        self.assertLessEqual(len(lines), 460, f"vn_framework.py bloated to {len(lines)} lines")
        self.assertNotIn("DOMAIN_SEMANTIC_PRIORS", src)
        self.assertNotIn("** 0.55", src)
        self.assertNotIn("\u2014", src)
        self.assertNotIn("\u2013", src)
        self.assertNotIn("/home/", src)


if __name__ == "__main__":
    unittest.main()
