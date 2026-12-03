"""Unit tests for `rooflab discover`, `nogo_feedback_loop`, `rooflab report`, and default autopilot integration.

100% CPU-only (zero GPU allocation, zero numpy requirement, zero em/en-dashes).
"""

from __future__ import annotations

import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

from rooflab.autopilot import MAX_BOX_WIDTH, render_autopilot_glass_box, run_autopilot
from rooflab.cli import main as cli_main
from rooflab.discover import (
    DEFAULT_ATLAS_PATH,
    NOGO_FAILURE_CLASSES,
    recheck_nogo_items,
    render_discover_ascii,
    render_discover_markdown,
    run_discover,
)


def _write_minimal_gguf(
    path: Path,
    *,
    arch: str = "gemma4moe",
    model_name: str = "Test-Gemma4-26B",
    n_layers: int = 8,
    embed_dim: int = 2816,
    expert_ffn: int = 704,
    expert_count: int = 128,
    expert_used: int = 8,
    quant_id: int = 2,  # Q4_0
) -> Path:
    def _s(val: str) -> bytes:
        b = val.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    tensors: list[tuple[str, tuple[int, ...], int]] = [
        ("token_embd.weight", (embed_dim, 262144), quant_id),
    ]
    for i in range(n_layers):
        tensors.append((f"blk.{i}.attn_q.weight", (embed_dim, embed_dim), quant_id))
        tensors.append((f"blk.{i}.ffn_gate_inp.weight", (embed_dim, expert_count), 0))
        tensors.append((f"blk.{i}.ffn_gate_exps.weight", (embed_dim, expert_ffn, expert_count), quant_id))
        tensors.append((f"blk.{i}.ffn_up_exps.weight", (embed_dim, expert_ffn, expert_count), quant_id))
        tensors.append((f"blk.{i}.ffn_down_exps.weight", (expert_ffn, embed_dim, expert_count), quant_id))

    kvs: list[tuple[str, int, bytes]] = [
        ("general.architecture", 8, _s(arch)),
        ("general.name", 8, _s(model_name)),
        (f"{arch}.block_count", 4, struct.pack("<I", n_layers)),
        (f"{arch}.attention.head_count", 4, struct.pack("<I", 16)),
        (f"{arch}.attention.head_count_kv", 4, struct.pack("<I", 8)),
        (f"{arch}.embedding_length", 4, struct.pack("<I", embed_dim)),
        (f"{arch}.expert_feed_forward_length", 4, struct.pack("<I", expert_ffn)),
        (f"{arch}.context_length", 4, struct.pack("<I", 131072)),
        (f"{arch}.expert_count", 4, struct.pack("<I", expert_count)),
        (f"{arch}.expert_used_count", 4, struct.pack("<I", expert_used)),
    ]

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for k, vtype, vbytes in kvs:
        buf += _s(k) + struct.pack("<I", vtype) + vbytes
    offset = 0
    for name, dims, qid in tensors:
        buf += _s(name)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", qid, offset)
        offset += 64
    path.write_bytes(bytes(buf))
    return path


class TestDiscoverFiveLayerAndFeedbackLoop(unittest.TestCase):
    def test_rtx3090_gemma4_audits_all_five_layers_and_nogo_contracts(self) -> None:
        self.assertTrue(DEFAULT_ATLAS_PATH.is_file())
        fit_data: dict[str, Any] = {
            "hardware": {
                "name": "NVIDIA GeForce RTX 3090",
                "topology": "discrete_cuda",
                "profile_id": "rtx3090",
                "bw_gpu_gbps": 862.3,
                "beta_d2h_gbps": 2.88,
            },
            "results": [
                {
                    "model_name": "Gemma-4-26B-A4B",
                    "quant": "Q4_0",
                    "architecture": "gemma4moe",
                    "total_weight_mib": 13588.5,
                    "active_weight_mib": 2189.7,
                    "lm_head_mib": 400.0,
                    "tied_embeddings": True,
                    "vocab_size": 262144,
                    "d_model": 2816,
                    "expert_ff_dim": 704,
                    "expert_count": 128,
                    "experts_active": 8,
                    "n_layers": 30,
                    "is_sparse_moe": True,
                    "pred_tg_tps": 199.47,
                    "placement_mode": "FULL_GPU",
                }
            ],
        }
        doctor_data: dict[str, Any] = {
            "overall_status": "WARN",
            "devices": {
                "nvidia_gpus": [
                    {
                        "index": 0,
                        "name": "NVIDIA GeForce RTX 3090",
                        "pstate": 0,
                        "mem_clock_mhz": 9501.0,
                        "max_mem_clock_mhz": 9751.0,
                        "power_limit_w": 300.0,
                        "default_power_limit_w": 350.0,
                        "pcie_link_width": 4,
                        "pcie_link_width_max": 16,
                    }
                ]
            },
            "checks": [],
        }

        rep = run_discover(
            atlas_path=DEFAULT_ATLAS_PATH,
            fit_data=fit_data,
            doctor_data=doctor_data,
            arch="sm_86",
        )
        opps = rep["opportunities"]
        layers_seen = {o["layer"] for o in opps}
        self.assertEqual(layers_seen, {0, 1, 2, 3, 4})

        # Rank 1 is always a verified GO optimization with highest savings in GO tier
        self.assertIsNotNone(rep["rank1_pick"])
        self.assertEqual(opps[0]["id"], rep["rank1_pick"]["id"])
        self.assertEqual(opps[0]["status"], "GO")
        self.assertGreater(opps[0]["est_savings_us"], 0.0)

        # Ordering: GO tier sorted descending by est_savings_us, then PROBE_REQUIRED, then NO-GO
        go_savs = [o["est_savings_us"] for o in opps if o["status"] == "GO"]
        self.assertEqual(go_savs, sorted(go_savs, reverse=True))

        by_id = {o["id"]: o for o in opps}
        self.assertEqual(by_id["L3_p2_clock_and_power"]["status"], "GO")
        self.assertEqual(by_id["L3_q40_soa128_repack"]["status"], "GO")
        self.assertEqual(by_id["L4_pcie_gpu_argmax_sampling"]["status"], "GO")
        self.assertEqual(by_id["L3_lm_head_exact_pruning"]["status"], "PROBE_REQUIRED")
        self.assertEqual(by_id["L3_shannon_entropy_compress"]["status"], "NO-GO")
        self.assertEqual(by_id["L4_moe_wide_tree_verify"]["status"], "NO-GO")
        self.assertEqual(by_id["L0_ozaki_fp64_emulation"]["status"], "NO-GO")
        self.assertEqual(by_id["L0_ozaki_fp64_emulation"]["failure_class"], "HARD_PHYSICS")

        # Every NO-GO must satisfy strict feedback-loop post-mortem contract
        nogo_list = [o for o in opps if o["status"] == "NO-GO"]
        self.assertGreaterEqual(len(nogo_list), 2)
        for o in nogo_list:
            self.assertIn(o["failure_class"], NOGO_FAILURE_CLASSES)
            self.assertTrue(str(o["root_cause_why"]).strip())
            self.assertTrue(str(o["recheck_trigger"]).strip())
            self.assertTrue(str(o["pivot_hypothesis"]).strip())

        md = render_discover_markdown(rep)
        ascii_box = render_discover_ascii(rep)
        self.assertIn("Inside-Out 5-Layer Opportunity Scan", md)
        self.assertIn("NO-GO Post-Mortem Feedback Loop", md)
        self.assertNotIn("\u2014", md)
        self.assertNotIn("\u2013", md)
        self.assertNotIn("\u2014", ascii_box)
        self.assertNotIn("\u2013", ascii_box)
        _ = json.dumps(rep, allow_nan=False)

    def test_all_four_nogo_failure_classes_and_recheck_promotion(self) -> None:
        # 1) REGIME_BOUND on H100 sm_90: fast x16 PCIe makes 1MB logits D2H (31.3 us) < 1.5% at 5000 us TPOT
        rep_h100_slow = run_discover(
            atlas_path=DEFAULT_ATLAS_PATH,
            arch="sm_90",
            workload_preset="Qwen3-32B",
            baseline_us=5000.0,
        )
        by_id_slow = {o["id"]: o for o in rep_h100_slow["opportunities"]}
        self.assertEqual(by_id_slow["L4_pcie_gpu_argmax_sampling"]["status"], "NO-GO")
        self.assertEqual(by_id_slow["L4_pcie_gpu_argmax_sampling"]["failure_class"], "REGIME_BOUND")
        self.assertEqual(by_id_slow["L3_shannon_entropy_compress"]["failure_class"], "HARD_PHYSICS")

        # After megakernel cuts t_tok 5000 -> 1200 us (-76%), Amdahl shift promotes L4_pcie_gpu_argmax_sampling!
        # Meanwhile HARD_PHYSICS (Shannon entropy) remains NO-GO!
        rep_h100_fast = recheck_nogo_items(
            rep_h100_slow,
            prior_report=rep_h100_slow,
            prev_t_tok_us=5000.0,
            resolved_blockers=(),
        )
        # Re-run cleanly with updated baseline_us=1200 and prior_report=rep_h100_slow
        rep_h100_unlocked = run_discover(
            atlas_path=DEFAULT_ATLAS_PATH,
            arch="sm_90",
            workload_preset="Qwen3-32B",
            baseline_us=1200.0,
            prior_discover_data=rep_h100_slow,
            run_recheck=True,
        )
        self.assertIn("L4_pcie_gpu_argmax_sampling", rep_h100_unlocked["nogo_feedback_loop"]["promoted_ids"])
        promoted_map = {o["id"]: o for o in rep_h100_unlocked["opportunities"]}
        self.assertEqual(promoted_map["L4_pcie_gpu_argmax_sampling"]["status"], "RECHECK_PROMOTED")
        self.assertEqual(promoted_map["L3_shannon_entropy_compress"]["status"], "NO-GO")
        self.assertIsNotNone(rep_h100_fast)

        # 2) DEPENDENCY_BLOCKED (L4_moe_wide_tree_verify) + IMPLEMENTATION_BUG (stage1_guard_missing)
        rep_moe_blocked = run_discover(
            atlas_path=DEFAULT_ATLAS_PATH,
            arch="sm_86",
            workload_preset="Gemma-4-26B-A4B",
            baseline_us=5000.0,
            failed_variants=["f1.2_missing_stage1_guard"],
        )
        b_map = {o["id"]: o for o in rep_moe_blocked["opportunities"]}
        self.assertEqual(b_map["L4_moe_wide_tree_verify"]["status"], "NO-GO")
        self.assertEqual(b_map["L4_moe_wide_tree_verify"]["failure_class"], "DEPENDENCY_BLOCKED")
        self.assertEqual(b_map["L2_fused_norm_barrier"]["status"], "NO-GO")
        self.assertEqual(b_map["L2_fused_norm_barrier"]["failure_class"], "IMPLEMENTATION_BUG")

        # Partial dependency resolution keeps L4_moe_wide_tree_verify blocked
        rep_partial = recheck_nogo_items(rep_moe_blocked, resolved_blockers=["aos_18b_q40"])
        p_map = {o["id"]: o for o in rep_partial["opportunities"]}
        self.assertEqual(p_map["L4_moe_wide_tree_verify"]["status"], "NO-GO")

        # Full dependency resolution + bug fix promotes BOTH cleanly to RECHECK_PROMOTED
        rep_resolved = recheck_nogo_items(
            rep_moe_blocked,
            resolved_blockers=["aos_18b_q40", "k_tail", "stage1_guard_fix"],
        )
        r_map = {o["id"]: o for o in rep_resolved["opportunities"]}
        self.assertEqual(r_map["L4_moe_wide_tree_verify"]["status"], "RECHECK_PROMOTED")
        self.assertEqual(r_map["L2_fused_norm_barrier"]["status"], "RECHECK_PROMOTED")
        self.assertIn("L4_moe_wide_tree_verify", rep_resolved["nogo_feedback_loop"]["promoted_ids"])
        self.assertIn("L2_fused_norm_barrier", rep_resolved["nogo_feedback_loop"]["promoted_ids"])

    def test_lm_head_reality_filter_and_pending_atlas_slot(self) -> None:
        # <15% skip = HARD_PHYSICS NO-GO; >=35% skip = GO
        rep_nogo_lm = run_discover(
            atlas_path=DEFAULT_ATLAS_PATH,
            arch="sm_86",
            workload_preset="Gemma-4-26B-A4B",
            lm_head_audit_data={"best_provable_skip_rate": 0.08},
        )
        m1 = {o["id"]: o for o in rep_nogo_lm["opportunities"]}
        self.assertEqual(m1["L3_lm_head_exact_pruning"]["status"], "NO-GO")
        self.assertEqual(m1["L3_lm_head_exact_pruning"]["failure_class"], "HARD_PHYSICS")

        rep_go_lm = run_discover(
            atlas_path=DEFAULT_ATLAS_PATH,
            arch="sm_86",
            workload_preset="Gemma-4-26B-A4B",
            lm_head_audit_data={"best_provable_skip_rate": 0.44},
        )
        m2 = {o["id"]: o for o in rep_go_lm["opportunities"]}
        self.assertEqual(m2["L3_lm_head_exact_pruning"]["status"], "GO")
        self.assertGreater(m2["L3_lm_head_exact_pruning"]["est_savings_us"], 100.0)

        # Ingested sm_120 Blackwell profile reports empirical 193.585 MB L2 cliff and low FMA gap
        rep_sm120 = run_discover(atlas_path=DEFAULT_ATLAS_PATH, arch="sm_120", workload_preset="Gemma-4-26B-A4B")
        self.assertTrue(rep_sm120["target"]["probe_available"])
        self.assertEqual(rep_sm120["target"]["atlas_source"], "multi_arch_atlas")
        self.assertEqual(rep_sm120["target"]["gpu_name"], "NVIDIA RTX PRO 6000 Blackwell Server Edition")
        m_sm120 = {o["id"]: o for o in rep_sm120["opportunities"]}
        self.assertEqual(m_sm120["L2_l2_persisting_pinning"]["status"], "GO")
        self.assertEqual(m_sm120["L0_register_sass"]["status"], "NO-GO")
        self.assertEqual(m_sm120["L0_register_sass"]["failure_class"], "REGIME_BOUND")

        # Ingested sm_80 (A100) and sm_103 (B300) 7-Gen Atlas profiles report empirical telemetry
        rep_sm80 = run_discover(atlas_path=DEFAULT_ATLAS_PATH, arch="sm_80", workload_preset="Gemma-4-26B-A4B")
        self.assertTrue(rep_sm80["target"]["probe_available"])
        self.assertEqual(rep_sm80["target"]["atlas_source"], "multi_arch_atlas")
        self.assertEqual(rep_sm80["target"]["gpu_name"], "NVIDIA A100-SXM4-80GB")

        rep_sm103 = run_discover(atlas_path=DEFAULT_ATLAS_PATH, arch="sm_103", workload_preset="Gemma-4-26B-A4B")
        self.assertTrue(rep_sm103["target"]["probe_available"])
        self.assertEqual(rep_sm103["target"]["atlas_source"], "multi_arch_atlas")
        self.assertEqual(rep_sm103["target"]["gpu_name"], "NVIDIA B300 SXM6 PC")

        # Pending plug-in slot degrades gracefully to PROBE_REQUIRED without errors
        with tempfile.TemporaryDirectory() as tmp_pend:
            pend_atlas = json.loads(DEFAULT_ATLAS_PATH.read_text(encoding="utf-8"))
            pend_atlas["plugin_slots"]["sm_100"] = {
                "arch": "sm_100",
                "cc_major": 10,
                "cc_minor": 0,
                "status": "PENDING_INGESTION",
            }
            pend_p = Path(tmp_pend) / "pending_atlas.json"
            pend_p.write_text(json.dumps(pend_atlas), encoding="utf-8")
            rep_pend = run_discover(atlas_path=pend_p, arch="sm_100", workload_preset="Gemma-4-26B-A4B")
            self.assertFalse(rep_pend["target"]["probe_available"])
            self.assertEqual(rep_pend["target"]["atlas_source"], "atlas_plugin_slot_pending")
            m3 = {o["id"]: o for o in rep_pend["opportunities"]}
            self.assertEqual(m3["L0_register_sass"]["status"], "PROBE_REQUIRED")
            self.assertEqual(m3["L2_l2_persisting_pinning"]["status"], "PROBE_REQUIRED")

    def test_cli_discover_gguf_recheck_report_and_default_autopilot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gguf_p = _write_minimal_gguf(root / "gemma4_synth.gguf")
            prior_json = root / "prior_discover.json"
            out_json = root / "recheck_discover.json"

            # 1) CLI discover with --gguf --md --out
            buf1 = io.StringIO()
            with redirect_stdout(buf1):
                rc1 = cli_main([
                    "discover",
                    "--atlas", str(DEFAULT_ATLAS_PATH),
                    "--arch", "sm_90",
                    "--gguf", str(gguf_p),
                    "--baseline-us", "5000",
                    "--md",
                    "--out", str(prior_json),
                ])
            self.assertEqual(rc1, 0)
            self.assertTrue(prior_json.is_file())
            prior_obj = json.loads(prior_json.read_text(encoding="utf-8"))
            self.assertEqual(prior_obj["target"]["model_name"], "Test-Gemma4-26B")

            # 2) CLI --recheck-nogos after speedup + blocker resolution
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main([
                    "discover",
                    "--atlas", str(DEFAULT_ATLAS_PATH),
                    "--arch", "sm_90",
                    "--gguf", str(gguf_p),
                    "--baseline-us", "1100",
                    "--recheck-nogos", str(prior_json),
                    "--resolved-blockers", "aos_18b_q40,k_tail",
                    "--json",
                    "--out", str(out_json),
                ])
            self.assertEqual(rc2, 0)
            recheck_obj = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn("L4_moe_wide_tree_verify", recheck_obj["nogo_feedback_loop"]["promoted_ids"])
            self.assertIn("L4_pcie_gpu_argmax_sampling", recheck_obj["nogo_feedback_loop"]["promoted_ids"])

            # 3) CLI `rooflab report` combines doctor + fit + default discover cleanly
            doc_p = root / "doctor.json"
            doc_p.write_text(json.dumps({"overall_status": "PASS", "checks": [], "devices": {"nvidia_gpus": []}}), encoding="utf-8")
            fit_p = root / "fit.json"
            fit_p.write_text(json.dumps({
                "hardware": {"name": "RTX 3090", "topology": "discrete_cuda", "profile_id": "rtx3090", "bw_gpu_gbps": 862.3, "beta_d2h_gbps": 2.88},
                "recommendations": {"fastest_runnable": "Gemma-4-26B-A4B"},
                "results": [{"model_name": "Gemma-4-26B-A4B", "quant": "Q4_0", "active_weight_mib": 2189.7, "pred_tg_tps": 200.0, "placement_mode": "FULL_GPU"}],
            }), encoding="utf-8")
            rep_out = root / "full_report.json"
            buf_rep = io.StringIO()
            with redirect_stdout(buf_rep):
                rc_rep = cli_main([
                    "report",
                    "--atlas", str(DEFAULT_ATLAS_PATH),
                    "--doctor", str(doc_p),
                    "--fit", str(fit_p),
                    "--arch", "sm_86",
                    "--json",
                    "--out", str(rep_out),
                ])
            self.assertEqual(rc_rep, 0)
            combined = json.loads(rep_out.read_text(encoding="utf-8"))
            self.assertIsNotNone(combined["discover"])
            self.assertIn("opportunities", combined["discover"])

            # 4) Default `rooflab autopilot` runs discover by default, respects <=78 col Glass-Box, supports --no-discover
            ap_default = root / "ap_default"
            buf_ap = io.StringIO()
            sum_def = run_autopilot(
                workload_preset="qwen36-35b-a3b",
                profile="rtx3090",
                plan_only=True,
                out_dir=ap_default,
                stream=buf_ap,
            )
            self.assertIn("stage1_discover", sum_def)
            self.assertEqual(sum_def["stage3_artifacts"]["autopilot_discover_json"], "autopilot_discover.json")
            self.assertTrue((ap_default / "autopilot_discover.json").is_file())
            ap_md = (ap_default / "autopilot_report.md").read_text(encoding="utf-8")
            self.assertIn("Inside-Out 5-Layer Opportunity Scan", ap_md)
            self.assertIn("INSIDE-OUT 5-LAYER DISCOVER", buf_ap.getvalue())
            for line in render_autopilot_glass_box(sum_def).splitlines():
                self.assertLessEqual(len(line), MAX_BOX_WIDTH)

            ap_nodisc = root / "ap_nodisc"
            rc_ap_cli = cli_main([
                "autopilot",
                "--workload", "qwen36-35b-a3b",
                "--profile", "rtx3090",
                "--out-dir", str(ap_nodisc),
                "--no-discover",
                "--quiet",
            ])
            self.assertEqual(rc_ap_cli, 0)
            self.assertFalse((ap_nodisc / "autopilot_discover.json").exists())
            sum_nd = json.loads((ap_nodisc / "autopilot_summary.json").read_text(encoding="utf-8"))
            self.assertNotIn("stage1_discover", sum_nd)

    def test_zero_numpy_discover_and_benchmark_script_syntax(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        code = (
            "import sys, json\n"
            "sys.modules['numpy'] = None\n"
            "from rooflab.cli import main\n"
            "assert main(['discover', '--arch', 'sm_86', '--workload', 'Gemma-4-26B-A4B', '--json']) == 0\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        parsed = json.loads(proc.stdout)
        self.assertEqual(parsed["target"]["arch"], "sm_86")
        self.assertIn("nogo_feedback_loop", parsed)

        if os.name != "nt":
            script_path = repo_root / "scripts" / "benchmark_your_gpu.sh"
            syn = subprocess.run(["bash", "-n", str(script_path)], capture_output=True, text=True, check=False)
            self.assertEqual(syn.returncode, 0, msg=syn.stderr)
            hlp = subprocess.run(["bash", str(script_path), "--help"], capture_output=True, text=True, check=False)
            self.assertEqual(hlp.returncode, 0, msg=hlp.stderr)
            self.assertIn("--no-discover", hlp.stdout)

    def test_ozaki_fp64_crt_reference_cu_gen_parse_mock_run_and_cli(self) -> None:
        from unittest.mock import patch
        from rooflab.cuda_microbench import (
            generate_ozaki_fp64_probe_cu,
            parse_ozaki_fp64_stdout,
            render_ozaki_fp64_ascii,
            run_ozaki_fp64_probe,
            verify_ozaki_fp64_crt_reference,
        )

        # 1) Pure-stdlib Ozaki-II CRT FP64-via-INT8 reference simulator achieves < 1e-10 relative error
        ref = verify_ozaki_fp64_crt_reference(k_dim=64, n_moduli=15, n_trials=20, seed=7)
        self.assertTrue(ref["ok"])
        self.assertLessEqual(ref["max_rel_error"], 1e-10)
        self.assertEqual(ref["llm_decode_verdict"], "NO-GO (HARD_PHYSICS)")

        # 2) Generated CUDA + cuBLAS probe contains cublasDgemm + cublasGemmEx CUDA_R_8I + CRT reconstruct
        cu_src = generate_ozaki_fp64_probe_cu()
        self.assertIn("cublasDgemm(", cu_src)
        self.assertIn("cublasGemmEx(", cu_src)
        self.assertIn("CUDA_R_8I", cu_src)
        self.assertIn("CUDA_R_32I", cu_src)
        self.assertIn("ozaki_reconstruct_crt_f64", cu_src)

        # 3) Parse stdout telemetry + mocked NVCC/probe execution path (zero GPU allocated)
        fake_stdout = json.dumps({
            "mode": "ozaki_fp64",
            "gpu_name": "NVIDIA GeForce RTX 3090",
            "cc_major": 8,
            "cc_minor": 6,
            "sm_count": 82,
            "m": 2048,
            "n": 2048,
            "k": 2048,
            "n_moduli": 14,
            "dynamic_range_bits": 93.4,
            "native_fp64_ms": 31.2,
            "ozaki_int8_ms": 1.45,
            "native_fp64_tflops": 0.5506,
            "ozaki_fp64_tflops": 11.8482,
            "speedup_vs_native": 21.52,
            "max_rel_error": 4.2e-12,
        })
        parsed = parse_ozaki_fp64_stdout(fake_stdout)
        self.assertEqual(parsed["hpc_fp64_verdict"], "GO_HPC_FP64_EMULATION")
        self.assertEqual(parsed["llm_decode_verdict"], "NO-GO (HARD_PHYSICS)")
        self.assertTrue(parsed["accurate_fp64"])
        ascii_tbl = render_ozaki_fp64_ascii(parsed)
        self.assertIn("GO_HPC_FP64_EMULATION", ascii_tbl)
        for line in ascii_tbl.splitlines():
            self.assertLessEqual(len(line), MAX_BOX_WIDTH)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_d = root / "cuda_cache"
            fake_nvcc = root / "nvcc"
            fake_nvcc.write_text("#!/bin/sh\n", encoding="utf-8")

            def _fake_subproc(cmd: list[str], **kwargs: Any) -> Any:
                if "-o" in cmd:
                    out_bin = Path(cmd[cmd.index("-o") + 1])
                    out_bin.write_text("#!/bin/sh\n", encoding="utf-8")
                    ptxas_log = (
                        "ptxas info    : Compiling entry function 'ozaki_reconstruct_crt_f64' for 'sm_86'\n"
                        "ptxas info    : Function properties for ozaki_reconstruct_crt_f64\n"
                        "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
                        "ptxas info    : Used 24 registers, 352 bytes cmem[0]\n"
                    )
                    return subprocess.CompletedProcess(cmd, 0, "", ptxas_log)
                if "--warmup-only" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, "", "")
                return subprocess.CompletedProcess(cmd, 0, fake_stdout + "\n", "")

            with patch("rooflab.hw_probe.find_nvcc", return_value=str(fake_nvcc)):
                with patch("subprocess.run", side_effect=_fake_subproc):
                    res_run = run_ozaki_fp64_probe(
                        m=2048,
                        n=2048,
                        k=2048,
                        n_moduli=14,
                        arch="sm_86",
                        cache_dir=cache_d,
                    )
            self.assertEqual(res_run["hpc_fp64_verdict"], "GO_HPC_FP64_EMULATION")
            self.assertTrue(res_run["ptxas_zero_spills"])

            # 4) CLI `rooflab cuda-bench ozaki-fp64 --self-test` and `--parse-log`
            out_self = root / "oz_self.json"
            buf1 = io.StringIO()
            with redirect_stdout(buf1):
                rc1 = cli_main(["cuda-bench", "ozaki-fp64", "--self-test", "--json", "--out", str(out_self)])
            self.assertEqual(rc1, 0)
            self.assertTrue(json.loads(out_self.read_text(encoding="utf-8"))["ok"])

            log_p = root / "oz_log.txt"
            log_p.write_text(fake_stdout + "\n", encoding="utf-8")
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main(["cuda-bench", "ozaki-fp64", "--parse-log", str(log_p), "--json"])
            self.assertEqual(rc2, 0)
            self.assertEqual(json.loads(buf2.getvalue())["hpc_fp64_verdict"], "GO_HPC_FP64_EMULATION")

    def test_dynamic_measured_ceiling_reanchoring_discover_and_autopilot(self) -> None:
        from rooflab.autopilot import render_autopilot_glass_box, run_autopilot
        from rooflab.discover import classify_headroom_status, compute_measured_ceiling_target

        # 1) Exact classification thresholds
        self.assertEqual(classify_headroom_status(90.0), "AT_SILICON_WALL")
        self.assertEqual(classify_headroom_status(95.4), "AT_SILICON_WALL")
        self.assertEqual(classify_headroom_status(89.99), "PUSH_FURTHER")
        self.assertEqual(classify_headroom_status(70.0), "PUSH_FURTHER")
        self.assertEqual(classify_headroom_status(69.99), "MASSIVE_HEADROOM")
        self.assertEqual(classify_headroom_status(None), "UNKNOWN")

        # 2) Live 9751 MHz RTX 3090 STREAM (879.69 GB/s) + Gemma-4-26B active bytes (2088.3 MiB = 2.1897 GB -> 401.7 t/s floor)
        c_massive = compute_measured_ceiling_target(
            vram_stream_gbps=879.69,
            active_weight_mib=2088.3,
            measured_tps=250.96,
            prior_ceiling_tps=374.0,
            prior_bw_gbps=820.0,
        )
        self.assertTrue(c_massive["available"])
        self.assertAlmostEqual(c_massive["stream_100pct_tps"], 401.73, delta=0.1)
        self.assertAlmostEqual(c_massive["target_95pct_tps"], 381.65, delta=0.1)
        self.assertAlmostEqual(c_massive["measured_stream_pct"], 62.47, delta=0.1)
        self.assertGreater(c_massive["gap_to_95pct_us"], 1300.0)
        self.assertEqual(c_massive["headroom_status"], "MASSIVE_HEADROOM")
        self.assertTrue(c_massive["stale_prior_flagged"])
        self.assertTrue(c_massive["ceiling_reanchored"])

        c_push = compute_measured_ceiling_target(vram_stream_gbps=879.69, active_weight_mib=2088.3, measured_tps=327.60)
        self.assertEqual(c_push["headroom_status"], "PUSH_FURTHER")
        self.assertGreater(c_push["gap_to_95pct_us"], 400.0)

        c_wall = compute_measured_ceiling_target(vram_stream_gbps=879.69, active_weight_mib=2088.3, measured_tps=374.00)
        self.assertEqual(c_wall["headroom_status"], "AT_SILICON_WALL")

        # 3) Live layer-probe JSON in run_discover re-anchors stale fit ceiling across sm_86, sm_120, sm_90
        live_3090_probe = {
            "gpu_name": "NVIDIA GeForce RTX 3090",
            "arch": "sm_86",
            "cc_major": 8,
            "cc_minor": 6,
            "sm_count": 82,
            "vram_stream_gbps": 879.69,
            "vram_stream_ldcg_gbps": 879.69,
            "L2_bw_gbps": 2231.79,
            "L2_cliff_mb": 9.754,
            "pcie_d2h_gbps": 2.88,
            "alpha_fma_vs_add_shfl": 1.5565,
        }
        stale_fit = {
            "hardware": {"name": "NVIDIA GeForce RTX 3090", "topology": "discrete_cuda", "profile_id": "rtx3090", "bw_gpu_gbps": 820.0},
            "results": [{
                "model_name": "Gemma-4-26B-A4B",
                "quant": "Q4_0",
                "active_weight_mib": 2088.3,
                "vocab_size": 262144,
                "d_model": 2816,
                "n_layers": 30,
                "is_sparse_moe": True,
                "expert_count": 128,
                "experts_active": 8,
                "pred_tg_tps": 240.0,
                "silicon_ceiling_tg_tps": 374.0,
            }],
        }
        rep_reanchor = run_discover(atlas_data=live_3090_probe, fit_data=stale_fit, measured_tps=250.96)
        mc_disc = rep_reanchor["measured_ceiling"]
        self.assertEqual(mc_disc["headroom_status"], "MASSIVE_HEADROOM")
        self.assertTrue(mc_disc["stale_prior_flagged"])
        self.assertAlmostEqual(mc_disc["stream_100pct_tps"], 401.73, delta=0.1)
        self.assertEqual(rep_reanchor["baseline"]["headroom_status"], "MASSIVE_HEADROOM")

        md_txt = render_discover_markdown(rep_reanchor)
        self.assertIn("MASSIVE_HEADROOM", md_txt)
        self.assertIn("Measured STREAM Ceiling", md_txt)
        asc_txt = render_discover_ascii(rep_reanchor)
        self.assertIn("MASSIVE_HEADROOM", asc_txt)
        for line in asc_txt.splitlines():
            self.assertLessEqual(len(line), MAX_BOX_WIDTH)

        rep_120 = run_discover(atlas_path=DEFAULT_ATLAS_PATH, fit_data=stale_fit, arch="sm_120", measured_tps=250.96)
        self.assertAlmostEqual(rep_120["measured_ceiling"]["stream_100pct_tps"], 681.29, delta=0.2)
        rep_90 = run_discover(atlas_path=DEFAULT_ATLAS_PATH, fit_data=stale_fit, arch="sm_90", measured_tps=600.0)
        self.assertAlmostEqual(rep_90["measured_ceiling"]["stream_100pct_tps"], 1348.43, delta=0.3)

        # 4) Autopilot re-anchors SiliconModel + host_silicon_profile.json + bottleneck + stage2_ab_gate from --layer-probe
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lp_file = root / "layer_probe_9751.json"
            lp_file.write_text(json.dumps(live_3090_probe), encoding="utf-8")

            def _mock_ab(**kwargs: Any) -> dict[str, Any]:
                return {
                    "pairs_executed": 3,
                    "gate_passed": True,
                    "parity_status": "EXACT_ZERO_DRIFT",
                    "peak_vram_mib": 14500.0,
                    "max_swap_delta_kb": 0,
                    "off_values": [199.0, 200.0, 201.0],
                    "on_values": [250.9, 251.0, 250.9],
                    "pair_order": ["AB", "BA", "AB"],
                    "stats": {"stat_verdict": "STAT_WIN", "pct_delta": 25.47, "ci_low_pct": 24.0, "ci_high_pct": 26.8},
                }

            out_ap = root / "ap_reanchor"
            ap_sum = run_autopilot(
                workload_preset="gemma4-26b-a4b",
                profile="rtx3090",
                layer_probe_path=lp_file,
                llama_server_bin="/usr/bin/true",
                plan_only=False,
                run_ab=True,
                pairs=3,
                ab_runner=_mock_ab,
                out_dir=out_ap,
                quiet=True,
            )
            host_sil = json.loads((out_ap / "host_silicon_profile.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(host_sil["derived"]["gpu_mem"]["peak_read_gbps"], 879.69, places=2)
            bn = ap_sum["stage1_plan"]["bottleneck_breakdown"]
            self.assertIn("stream_100pct_tps", bn)
            self.assertIn("target_95pct_tps", bn)
            self.assertIn("measured_stream_pct", bn)
            self.assertIn("gap_to_95pct_us", bn)
            self.assertIn(bn["headroom_status"], ("MASSIVE_HEADROOM", "PUSH_FURTHER", "AT_SILICON_WALL"))
            st2_mc = ap_sum["stage2_ab_gate"]["measured_ceiling"]
            self.assertIsNotNone(st2_mc)
            self.assertAlmostEqual(st2_mc["stream_bw_gbps"], 879.69, places=2)
            self.assertEqual(st2_mc["off_headroom_status"], "MASSIVE_HEADROOM")
            self.assertEqual(ap_sum["stage1_discover"]["measured_ceiling"]["headroom_status"], st2_mc["headroom_status"])
            md_ap = (out_ap / "autopilot_report.md").read_text(encoding="utf-8")
            self.assertIn("Empirical STREAM Utilization", md_ap)
            for line in render_autopilot_glass_box(ap_sum).splitlines():
                self.assertLessEqual(len(line), MAX_BOX_WIDTH)

            # 5) CLI discover flags --measured-tps and --stream-gbps (catalog preset 3005.53 MiB -> 279.13 t/s @ 879.69 GB/s)
            for tps_arg, exp_stat in (("185.0", "MASSIVE_HEADROOM"), ("250.96", "PUSH_FURTHER")):
                buf_cli = io.StringIO()
                with redirect_stdout(buf_cli):
                    rc_cli = cli_main([
                        "discover",
                        "--arch", "sm_86",
                        "--workload", "Gemma-4-26B-A4B",
                        "--measured-tps", tps_arg,
                        "--stream-gbps", "879.69",
                        "--json",
                    ])
                self.assertEqual(rc_cli, 0)
                cli_payload = json.loads(buf_cli.getvalue())
                self.assertEqual(cli_payload["measured_ceiling"]["headroom_status"], exp_stat)

    def test_discover_single_layer_probe_json_reads_probe_vector_gpu_name(self) -> None:
        single_probe: dict[str, Any] = {
            "schema_version": "1.0.0",
            "ok": True,
            "arch": "sm_86",
            "ptxas_zero_spills": True,
            "probe_vector": {
                "gpu_name": "NVIDIA GeForce RTX 3090",
                "cc_major": 8,
                "cc_minor": 6,
                "sm_count": 82,
                "alpha_fma_vs_add_shfl": 1.55,
                "max_co_resident_blocks": 984,
                "L1_bw_gbps": 7710.0,
                "L1_cliff_mb": 0.125,
                "L2_cliff_mb": 9.75,
                "L2_bw_gbps": 2208.0,
                "cuda_graph_us_per_node": 1.01,
                "cuda_graph_launch_overhead_us": 2.3,
                "atomic_grid_barrier_us": 0.95,
                "threadfence_us": 0.31,
                "vram_stream_gbps": 885.62,
                "pcie_d2h_gbps": 2.88,
                "pcie_h2d_gbps": 2.91,
                "pcie_logits_1mb_d2h_us": 375.7,
                "measured_sm_ghz": 1.95,
                "l2_hw_mb": 6.0,
                "barrier_max_blocks_per_sm": 12,
            },
            "cache_paths": {
                "ldcs_streaming": {"stream_gbps": 880.1, "ws_2mb_gbps": 2150.0},
            },
            "cross_layer_couplings": {
                "layers": {
                    "layer0_registers_exec": {"alpha_fma_vs_add_shfl": 1.55},
                    "layer1_smem_l1_l2": {"l2_cliff_mb": 9.75, "l2_bw_gbps": 2208.0},
                    "layer2_vram_graph_sync": {"vram_stream_gbps": 885.62},
                    "layer3_pcie_host": {"pcie_d2h_gbps": 2.88, "pcie_logits_1mb_d2h_us": 375.7},
                },
                "couplings": {},
            },
            "telemetry_summary": {
                "pcie_link_width": 4,
                "pcie_link_width_max": 16,
                "clk_mem_min_mhz": 9751.0,
                "clk_mem_max_mhz": 9751.0,
                "throttled_sample_count": 0,
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            probe_path = Path(tmp) / "single_layer_probe_rtx3090.json"
            probe_path.write_text(json.dumps(single_probe), encoding="utf-8")

            rep = run_discover(atlas_path=probe_path, workload_preset="Gemma-4-26B-A4B")
            tgt = rep["target"]
            self.assertEqual(tgt["atlas_source"], "single_layer_probe")
            self.assertEqual(tgt["gpu_name"], "NVIDIA GeForce RTX 3090")
            self.assertNotIn("Pending Atlas Slot", tgt["gpu_name"])
            self.assertTrue(tgt["probe_available"])
            self.assertEqual(tgt["arch"], "sm_86")
            self.assertAlmostEqual(rep["measured_ceiling"]["stream_bw_gbps"], 885.62, places=2)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["discover", "--atlas", str(probe_path), "--workload", "Gemma-4-26B-A4B", "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["target"]["gpu_name"], "NVIDIA GeForce RTX 3090")
            self.assertEqual(payload["target"]["atlas_source"], "single_layer_probe")
            self.assertTrue(payload["target"]["probe_available"])

    def test_discover_trace_bytes_underreport_integrity_guard(self) -> None:
        # 1. Explicit Wave 4D under-count (1.56 GB vs 1.70 GB -> ratio 0.9176 < 0.95)
        rep_warn = run_discover(
            arch="sm_86",
            trace_bytes_read=1_560_000_000,
            fit_active_bytes=1_700_000_000,
        )
        ti = rep_warn["trace_integrity"]
        self.assertTrue(ti["checked"])
        self.assertTrue(ti["trace_bytes_underreport_warning"])
        self.assertAlmostEqual(ti["trace_to_fit_bytes_ratio"], 1.56 / 1.70, places=4)
        self.assertTrue(rep_warn["measured_ceiling"]["trace_bytes_underreport_warning"])
        self.assertAlmostEqual(rep_warn["measured_ceiling"]["trace_to_fit_bytes_ratio"], 1.56 / 1.70, places=4)

        ascii_box = render_discover_ascii(rep_warn)
        self.assertIn("WARN trace_bytes=", ascii_box)
        for ln in ascii_box.splitlines():
            self.assertLessEqual(len(ln), 78)
        md_txt = render_discover_markdown(rep_warn)
        self.assertIn("Trace Bytes Integrity Warning", md_txt)

        # 2. Automatic fit_active_bytes derivation from workload preset (Gemma-4-26B ~3005.53 MiB = ~3.1515 GB)
        rep_preset_warn = run_discover(
            arch="sm_86",
            workload_preset="Gemma-4-26B-A4B",
            trace_bytes_read=2_500_000_000,
        )
        self.assertTrue(rep_preset_warn["trace_integrity"]["trace_bytes_underreport_warning"])
        self.assertLess(rep_preset_warn["trace_integrity"]["trace_to_fit_bytes_ratio"], 0.95)

        rep_preset_ok = run_discover(
            arch="sm_86",
            workload_preset="Gemma-4-26B-A4B",
            trace_bytes_read=3_200_000_000,
        )
        self.assertFalse(rep_preset_ok["trace_integrity"]["trace_bytes_underreport_warning"])
        self.assertGreater(rep_preset_ok["trace_integrity"]["trace_to_fit_bytes_ratio"], 1.0)

        # 3. CLI discover --trace-bytes-read + --fit-active-bytes & --bubble-trace JSON
        with tempfile.TemporaryDirectory() as tmp:
            bt_path = Path(tmp) / "bt.json"
            bt_path.write_text(json.dumps({"trace_bytes_read": 1_560_000_000}), encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main([
                    "discover",
                    "--arch", "sm_86",
                    "--bubble-trace", str(bt_path),
                    "--fit-active-bytes", "1700000000",
                    "--json",
                ])
            self.assertEqual(rc, 0)
            cli_rep = json.loads(buf.getvalue())
            self.assertTrue(cli_rep["trace_integrity"]["trace_bytes_underreport_warning"])
            self.assertAlmostEqual(cli_rep["trace_integrity"]["trace_to_fit_bytes_ratio"], 1.56 / 1.70, places=4)


if __name__ == "__main__":
    unittest.main()
