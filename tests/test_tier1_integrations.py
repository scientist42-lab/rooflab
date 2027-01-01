"""Zero-NumPy unit tests for Tier-1 engine adapters (decodrs, llamAmpere), shootout presets,
and Theorem-18a/18b margin-weighted parity diagnostics in rooflab.
"""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

from rooflab.engine_adapters import (
    DecodrsAdapter,
    LlamAmpereAdapter,
    get_engine_adapter,
    list_engine_adapters,
)
from rooflab.parity_gate import (
    compute_goodhart_inversion_window,
    compute_margin_weighted_kl_risk,
    compute_step0_logits_kl,
    compute_top2_margin,
    evaluate_three_stage_parity,
)
from rooflab.shootout import build_shootout_arm_plan, run_shootout


class TestTier1Integrations(unittest.TestCase):
    def test_decodrs_adapter_detect_validate_and_render(self) -> None:
        ad = get_engine_adapter("decodrs-server")
        self.assertIsInstance(ad, DecodrsAdapter)
        info = ad.detect(
            which_fn=lambda c: "/usr/local/bin/decodrs-server" if c == "decodrs-server" else None,
            cmd_runner=lambda cmd, **_: SimpleNamespace(returncode=0, stdout="decodrs-server 0.1.0", stderr=""),
        )
        self.assertTrue(info.available)
        self.assertEqual(info.backends, ("cuda", "cpu"))

        valid, unsup = ad.validate_knobs(
            {
                "ctx_size": 16384,
                "kv_dtype": "q8_0",
                "backend": "gpu",
                "dflash_model": "/models/dflash.gguf",
                "expert_cache": "12",
                "ORION_W4_ADMIT_MARGIN": "0.05",
            }
        )
        self.assertEqual(valid["kv_dtype"], "q8_0")
        self.assertEqual(valid["backend"], "gpu")
        self.assertIn("ORION_W4_ADMIT_MARGIN", unsup)

        cmd = ad.render_launch_cmd("/models/gemma4.gguf", valid, port=8082)
        self.assertIn("DECODRS_Q4_DFLASH=/models/dflash.gguf", cmd)
        self.assertIn("DECODRS_Q4_EXPERT_CACHE=12", cmd)
        self.assertIn("decodrs-server -m /models/gemma4.gguf", cmd)
        self.assertIn("-ctk q8_0 -ctv q8_0", cmd)
        snippet = ad.render_config_snippet("/models/gemma4.gguf", valid)
        self.assertNotIn("\u2014", snippet)
        self.assertNotIn("\u2013", snippet)

    def test_llamampere_adapter_enforces_tvd0_lossless_guard_by_default(self) -> None:
        ad = get_engine_adapter("llama-ampere")
        self.assertIsInstance(ad, LlamAmpereAdapter)
        info = ad.detect(
            which_fn=lambda c: "/opt/llamampere/bin/llamampere-server" if c == "llamampere-server" else None,
            cmd_runner=lambda cmd, **_: SimpleNamespace(returncode=0, stdout="llamAmpere b5100", stderr=""),
        )
        self.assertTrue(info.available)

        # False control: lossy SJ-KVaRN / LSA knobs MUST be rejected under default TVD=0 policy
        valid, unsup = ad.validate_knobs(
            {
                "ctx_size": 8192,
                "cache_type_k": "sjkvarn4",
                "lsa": True,
                "gpu_logit_filter": True,
                "dflash2_plan_slots": True,
            }
        )
        self.assertIn("cache_type_k", unsup)
        self.assertIn("lsa", unsup)
        self.assertTrue(valid["gpu_logit_filter"])
        self.assertTrue(valid["dflash2_plan_slots"])

        cmd = ad.render_launch_cmd("/models/gemma4.gguf", valid, port=8081)
        self.assertIn("LLAMA_GPU_LOGIT_FILTER=1", cmd)
        self.assertIn("LLAMA_DFLASH2_PLAN_SLOTS=1", cmd)
        self.assertIn("-ctk f16 -ctv f16", cmd)

        # Explicit opt-in allows lossy experiment
        valid_lossy, unsup_lossy = ad.validate_knobs(
            {"cache_type_k": "sjkvarn4", "allow_lossy_kv": True}
        )
        self.assertEqual(valid_lossy["cache_type_k"], "sjkvarn4")
        self.assertNotIn("cache_type_k", unsup_lossy)

    def test_shootout_3way_ampere_preset_and_offline_runner(self) -> None:
        plan = build_shootout_arm_plan("/models/gemma4-26b-q4.gguf", engines="ampere-gguf-3way", ctx_size=16384)
        self.assertEqual([a["name"] for a in plan["arms"]], ["llamacpp", "llamampere", "decodrs"])
        self.assertIn("--arm decodrs=http://127.0.0.1:8082/v1", plan["shootout_cli_cmd"])
        self.assertIn("LLAMA_GPU_LOGIT_FILTER=1", plan["arms"][1]["launch_cmd"])
        self.assertIn("decodrs-server", plan["arms"][2]["launch_cmd"])

        # Run deterministic offline 3-way shootout using the preset arms
        def fake_runner(arm: dict[str, object], prompt: str, ctx_len: int, pair_idx: int) -> dict[str, object]:
            speeds = {"llamacpp": 100.0, "llamampere": 112.0, "decodrs": 120.0}
            return {
                "decode_tps": speeds[str(arm["name"])],
                "ttft_ms": 25.0,
                "peak_vram_mib": 14000.0,
                "vm_swap_kb": 0.0,
                "output_text": f"identical deterministic output for ctx={ctx_len} pair={pair_idx}",
            }

        rep = run_shootout(plan["arms"], contexts=(1024,), pairs=4, runner_fn=fake_runner)
        self.assertEqual(rep["baseline_arm"], "llamacpp")
        self.assertEqual(rep["results"][0]["winner"], "decodrs")

    def test_t18a_margin_weighted_kl_risk_and_t18b_goodhart_controls(self) -> None:
        # Exact T18a inversion counterexample: mean KL improves (3.0 -> 2.375) while margin-weighted risk rises (2.5 -> 3.625)
        r_base = compute_margin_weighted_kl_risk([(4.0, 2.0), (2.0, 1.0)])
        r_cand = compute_margin_weighted_kl_risk([(1.5, 2.0), (3.25, 1.0)])
        self.assertLess(r_cand["mean_kl"], r_base["mean_kl"])
        self.assertGreater(r_cand["margin_weighted_risk"], r_base["margin_weighted_risk"])
        self.assertAlmostEqual(r_base["envelope_ratio"], 4.0, places=12)

        # False controls: zero margin or negative KL must fail closed
        with self.assertRaises(ValueError):
            compute_margin_weighted_kl_risk([(0.1, 0.0)])
        with self.assertRaises(ValueError):
            compute_margin_weighted_kl_risk([(-0.1, 1.0)])

        # Step-0 logits helper exposes exact top2_margin_off & margin_weighted_kl_risk
        self.assertAlmostEqual(compute_top2_margin([5.0, 2.5, 1.0]), 2.5, places=12)
        s0 = compute_step0_logits_kl([5.0, 2.5, 1.0], [5.0, 2.5, 1.0])
        self.assertAlmostEqual(s0["top2_margin_off"], 2.5, places=12)
        self.assertEqual(s0["margin_weighted_kl_risk"], 0.0)

        rep = evaluate_three_stage_parity(
            step0_checks=[
                {"prompt_id": "p0", "logits_off": [6.0, 2.0, 0.0], "logits_on": [6.0, 2.0, 0.0]},
                {"prompt_id": "p1", "logits_off": [3.0, 2.5, 0.0], "logits_on": [3.0, 2.5, 0.0]},
            ]
        )
        self.assertTrue(rep["passed"])
        mw = rep["stage2_step0_logits"]["margin_weighted_risk"]
        self.assertIsNotNone(mw)
        self.assertAlmostEqual(mw["min_margin"], 0.5, places=12)
        self.assertAlmostEqual(mw["max_margin"], 4.0, places=12)
        self.assertAlmostEqual(mw["envelope_ratio"], 64.0, places=12)

        # T18b Goodhart cone vs proportionality collapse
        g_open = compute_goodhart_inversion_window(wc=0.3, woff=0.7, alpha=0.8, beta=0.2, delta_c=0.1)
        self.assertTrue(g_open["inversion_cone_nonempty"])
        self.assertFalse(g_open["zero_inversion_guaranteed"])
        g_prop = compute_goodhart_inversion_window(wc=0.3, woff=0.7, alpha=0.6, beta=1.4, delta_c=0.1)
        self.assertFalse(g_prop["inversion_cone_nonempty"])
        self.assertTrue(g_prop["zero_inversion_guaranteed"])

    def test_zero_numpy_import_purity(self) -> None:
        repo_root = str(Path(__file__).resolve().parents[1])
        code = (
            "import sys; sys.modules['numpy'] = None; "
            "import rooflab; "
            "assert set(['decodrs', 'llamampere']).issubset(set(rooflab.list_engine_adapters())); "
            "r = rooflab.compute_margin_weighted_kl_risk([(0.2, 1.0), (0.2, 2.0)]); "
            "assert r['envelope_ratio'] == 4.0"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)


if __name__ == "__main__":
    unittest.main()
