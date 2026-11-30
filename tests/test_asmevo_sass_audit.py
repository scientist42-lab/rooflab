"""Unit tests for AsmEvo (arXiv:2608.20711) gated evolution & Hot-Window SASS/AMDGCN auditor."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from orion_opt_lab import cli, cuda_bench, cuda_microbench, evolve


_SAMPLE_RESOURCE_USAGE = """
Resource usage:
 Common:
  GLOBAL:0 CONSTANT[3]:16
 Function _Z18mmvq_q6k_hot_blockPKvS0_Pfii:
  REG:84 STACK:32 SHARED:2048 LOCAL:64 CONSTANT[0]:384 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _Z21clean_warp_reduce_f32PKfPfi:
  REG:32 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:352 TEXTURE:0 SURFACE:0 SAMPLER:0

arch = sm_86
 Function _Z24gated_delta_net_step_f32PKfS0_Pfi:
  REG:72 STACK:0 SHARED:4096 LOCAL:0 CONSTANT[0]:400 TEXTURE:0 SURFACE:0 SAMPLER:0
"""

_SAMPLE_SASS = """
\tcode for sm_86
\t\tFunction : _Z18mmvq_q6k_hot_blockPKvS0_Pfii
\t/*0000*/                   IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28] ;
\t/*0010*/                   LDG.E.U16 R4, [R2.64] ;
\t/*0020*/                   LDG.E.U16 R5, [R2.64+0x2] ;
\t/*0030*/                   LDG.E.U16 R6, [R2.64+0x4] ;
\t/*0040*/                   LDG.E.U16 R7, [R2.64+0x6] ;
\t/*0050*/                   LDG.E.U16 R8, [R2.64+0x8] ;
\t/*0060*/                   LDG.E.U16 R9, [R2.64+0xa] ;
\t/*0070*/                   LDG.E.U16 R10, [R2.64+0xc] ;
\t/*0080*/                   LDG.E.U16 R11, [R2.64+0xe] ;
\t/*0090*/                   STL [R1+0x10], R4 ;
\t/*00a0*/                   LDL R4, [R1+0x10] ;
\t/*00b0*/                   IDP.4A.S8.S8 R12, R4, R5, R12 ;
\t/*00c0*/                   IDP.4A.S8.S8 R12, R6, R7, R12 ;
\t/*00d0*/                   IDP.4A.S8.S8 R12, R8, R9, R12 ;
\t/*00e0*/                   IDP.4A.S8.S8 R12, R10, R11, R12 ;
\t/*00f0*/                   BAR.SYNC 0x0 ;
\t/*0100*/                   BAR.SYNC 0x0 ;
\t/*0110*/              @P0  CALL.ABS.NOINC 0x0 ;
\t/*0120*/                   EXIT ;

\t\tFunction : _Z21clean_warp_reduce_f32PKfPfi
\t/*0000*/                   IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28] ;
\t/*0010*/                   LDG.E.128 R4, [R2.64] ;
\t/*0020*/                   FFMA R8, R4, R5, R8 ;
\t/*0030*/                   FFMA R8, R6, R7, R8 ;
\t/*0040*/                   STG.E [R10.64], R8 ;
\t/*0050*/                   EXIT ;

\t\tFunction : _Z24gated_delta_net_step_f32PKfS0_Pfi
\t/*0000*/                   LDG.E.128 R4, [R2.64] ;
\t/*0010*/                   HMMA.16816.F32 R8, R4, R6, R8 ;
\t/*0020*/                   BAR.SYNC 0x0 ;
\t/*0030*/                   EXIT ;
"""

_SAMPLE_AMDGCN = """
.amdhsa_kernel moe_q4k_gfx1151
  .amdhsa_next_free_vgpr 96
  .amdhsa_next_free_sgpr 48
  .amdhsa_group_segment_fixed_size 4096
0000000000001000 <moe_q4k_gfx1151>:
  0000: buffer_load_ushort v4, v0, s[0:3], 0 offen
  0004: buffer_load_ushort v5, v1, s[0:3], 0 offen
  0008: buffer_load_ushort v6, v2, s[0:3], 0 offen
  000c: buffer_load_ushort v7, v3, s[0:3], 0 offen
  0010: global_load_dwordx4 v[8:11], v[12:13], off
  0014: s_waitcnt vmcnt(0)
  0018: s_waitcnt vmcnt(0)
  001c: s_waitcnt lgkmcnt(0)
  0020: scratch_store_dword off, v4, s32 offset:16
  0024: scratch_load_dword v4, off, s32 offset:16
  0028: v_mfma_f32_16x16x16f16 v[16:19], v[4:5], v[6:7], v[16:19]
  002c: v_fma_f32 v20, v4, v5, v20
  0030: s_barrier
  0034: s_barrier
  0038: s_waitcnt vmcnt(0)
  003c: s_endpgm
"""


class TestAsmEvoGatedEvolution(unittest.TestCase):
    def test_commit_margin_eq2_regimes_and_floor(self) -> None:
        # Noise-dominated: k*cv = 0.85 * 0.02 = 0.017 > eps=0.002
        m_noisy = evolve.commit_margin(1.20, 0.02, eps=0.002, k=0.85, s_floor=1.0)
        self.assertAlmostEqual(m_noisy, 1.017 * 1.20, places=9)

        # Low-CV: eps=0.002 > k*cv = 0.00085
        m_clean = evolve.commit_margin(1.20, 0.001, eps=0.002, k=0.85, s_floor=1.0)
        self.assertAlmostEqual(m_clean, 1.002 * 1.20, places=9)

        # s_floor kicks in when best_speedup < 1.0
        m_floor = evolve.commit_margin(0.95, 0.001, eps=0.002, k=0.85, s_floor=1.0)
        self.assertAlmostEqual(m_floor, 1.0, places=9)

        with self.assertRaises(ValueError):
            evolve.commit_margin(float("nan"), 0.01)

    def test_evaluate_commit_gate_rejects_noise_accepts_win(self) -> None:
        # Required = 1.017 * 1.10 = 1.1187; 1.115 is within variance band -> reject
        rej = evolve.evaluate_commit_gate(1.115, 1.10, 0.02)
        self.assertFalse(rej["commit"])
        self.assertEqual(rej["failure_signature"], "insufficient_speedup")
        self.assertLess(rej["headroom"], 0.0)

        acc = evolve.evaluate_commit_gate(1.125, 1.10, 0.02)
        self.assertTrue(acc["commit"])
        self.assertIsNone(acc["failure_signature"])
        self.assertGreater(acc["headroom"], 0.0)

    def test_differential_equivalence_eq1(self) -> None:
        ref = [1.0, -2.0, 3.5, 0.25]
        close = [1.0002, -1.9997, 3.5004, 0.2501]
        ok = evolve.check_differential_equivalence(
            close,
            ref,
            cand_int=[7, 42, -3],
            ref_int=[7, 42, -3],
            canary_intact=True,
        )
        self.assertTrue(ok["passed"])
        self.assertIsNone(ok["failure_signature"])
        self.assertGreaterEqual(ok["cosine_similarity"], 0.9999)
        self.assertLessEqual(ok["linf_error"], 1e-3)

        # Canary breach must classify as abi_invalid even with identical outputs
        bad_canary = evolve.check_differential_equivalence(ref, ref, canary_intact=False)
        self.assertFalse(bad_canary["passed"])
        self.assertEqual(bad_canary["failure_signature"], "abi_invalid")

        # L_inf violation -> divergent
        bad_linf = evolve.check_differential_equivalence([1.01, -2.0, 3.5, 0.25], ref)
        self.assertFalse(bad_linf["passed"])
        self.assertEqual(bad_linf["failure_signature"], "divergent")

        # Non-finite FP -> divergent
        bad_nan = evolve.check_differential_equivalence([float("nan"), -2.0, 3.5, 0.25], ref)
        self.assertFalse(bad_nan["passed"])
        self.assertEqual(bad_nan["failure_signature"], "divergent")

        # Int mismatch -> divergent
        bad_int = evolve.check_differential_equivalence(ref, ref, cand_int=[1, 2], ref_int=[1, 3])
        self.assertFalse(bad_int["passed"])
        self.assertEqual(bad_int["failure_signature"], "divergent")

    def test_run_gated_eval_strict_ordering_never_times_unverified(self) -> None:
        timing_calls = {"n": 0}

        def _timing_fn() -> tuple[float, float]:
            timing_calls["n"] += 1
            return (1.25, 0.005)

        ok_eq = evolve.check_differential_equivalence([1.0, 2.0], [1.0, 2.0])
        bad_eq = evolve.check_differential_equivalence([1.0, 2.0], [2.0, 1.0])

        # G0 fail -> timing_fn MUST NOT run
        r0 = evolve.run_gated_eval(build_ok=False, abi_ok=True, equiv_result=ok_eq, timing_fn=_timing_fn)
        self.assertFalse(r0["commit_accepted"])
        self.assertEqual(r0["failure_signature"], "asm_invalid")
        self.assertFalse(r0["timing_executed"])
        self.assertEqual(timing_calls["n"], 0)

        # G1 fail -> timing_fn MUST NOT run
        r1 = evolve.run_gated_eval(build_ok=True, abi_ok=False, equiv_result=ok_eq, timing_fn=_timing_fn)
        self.assertFalse(r1["commit_accepted"])
        self.assertEqual(r1["failure_signature"], "abi_invalid")
        self.assertFalse(r1["timing_executed"])
        self.assertEqual(timing_calls["n"], 0)

        # G2 fail -> timing_fn MUST NOT run
        r2 = evolve.run_gated_eval(build_ok=True, abi_ok=True, equiv_result=bad_eq, timing_fn=_timing_fn)
        self.assertFalse(r2["commit_accepted"])
        self.assertEqual(r2["failure_signature"], "divergent")
        self.assertFalse(r2["timing_executed"])
        self.assertEqual(timing_calls["n"], 0)

        # G0..G2 pass, G3 runs once, G4 commits
        r4 = evolve.run_gated_eval(
            build_ok=True,
            abi_ok=True,
            resource_ok=True,
            equiv_result=ok_eq,
            best_speedup=1.0,
            timing_fn=_timing_fn,
        )
        self.assertTrue(r4["commit_accepted"])
        self.assertEqual(r4["highest_stage_passed"], "G4_commit")
        self.assertTrue(r4["timing_executed"])
        self.assertEqual(timing_calls["n"], 1)

    def test_lineage_tree_dedup_composition_antistall_and_jsonl(self) -> None:
        tree = evolve.VerifiedLineageTree(root_id="root", baseline_speedup=1.0)
        ok_eq = evolve.check_differential_equivalence([1.0, 2.0], [1.0, 2.0])

        # Record two independent verified branches off root
        ev_a = evolve.run_gated_eval(
            build_ok=True, abi_ok=True, equiv_result=ok_eq, timing_speedup=1.10, best_speedup=1.0, timing_cv=0.005
        )
        ra = tree.record_attempt(
            node_id="n_a",
            parent_ids=("root",),
            patch_text="  ldg_vec4(row)  \n  unroll(4) ",
            hot_windows=("win_ldg",),
            eval_result=ev_a,
        )
        self.assertTrue(ra["recorded"])
        self.assertTrue(ra["committed"])

        # Same logical patch (different whitespace) must deduplicate
        dup = tree.record_attempt(
            node_id="n_a_dup",
            parent_ids=("root",),
            patch_text="ldg_vec4(row)\nunroll(4)",
            hot_windows=("win_ldg",),
            eval_result=ev_a,
        )
        self.assertFalse(dup["recorded"])
        self.assertEqual(dup["duplicate_of"], "n_a")
        self.assertEqual(dup["failure_signature"], "duplicate_edit")

        ev_b = evolve.run_gated_eval(
            build_ok=True, abi_ok=True, equiv_result=ok_eq, timing_speedup=1.12, best_speedup=1.0, timing_cv=0.005
        )
        rb = tree.record_attempt(
            node_id="n_b",
            parent_ids=("root",),
            patch_text="warp_shuffle_reduce()",
            hot_windows=("win_bar",),
            eval_result=ev_b,
        )
        self.assertTrue(rb["committed"])

        # Composition <= max(1.10, 1.12) MUST be rejected
        comp_rej = tree.compose_verified_nodes(
            node_id="n_ab_bad",
            parent_a_id="n_a",
            parent_b_id="n_b",
            composed_patch_text="ldg_vec4 + warp_shuffle_bad",
            build_ok=True,
            abi_ok=True,
            equiv_result=ok_eq,
            timing_speedup=1.12,
            timing_cv=0.0,
            eps=0.0,
        )
        self.assertFalse(comp_rej["committed"])
        self.assertEqual(comp_rej["failure_signature"], "insufficient_speedup")

        # Composition > commit_margin(1.12, 0.004) MUST be accepted
        comp_ok = tree.compose_verified_nodes(
            node_id="n_ab_good",
            parent_a_id="n_a",
            parent_b_id="n_b",
            composed_patch_text="ldg_vec4 + warp_shuffle_good",
            build_ok=True,
            abi_ok=True,
            equiv_result=ok_eq,
            timing_speedup=1.22,
            timing_cv=0.004,
        )
        self.assertTrue(comp_ok["committed"])
        self.assertEqual(tree.best_verified_node().node_id, "n_ab_good")
        self.assertEqual(tree.nodes["n_ab_good"].hot_windows, ("win_bar", "win_ldg"))

        # Healthy frontier -> continue
        adv_ok = tree.diagnose_stall_and_advise(stall_threshold=3, candidate_windows=("win_ldg", "win_smem"))
        self.assertFalse(adv_ok["stalled"])
        self.assertEqual(adv_ok["action"], "continue")

        # Trigger 3 consecutive insufficient_speedup failures on win_ldg -> redirect to win_smem
        for i in range(3):
            ev_fail = evolve.run_gated_eval(
                build_ok=True, abi_ok=True, equiv_result=ok_eq, timing_speedup=1.221, best_speedup=1.22, timing_cv=0.01
            )
            tree.record_attempt(
                node_id=f"stall_{i}",
                parent_ids=("n_ab_good",),
                patch_text=f"weak_tweak_{i}",
                hot_windows=("win_ldg",),
                eval_result=ev_fail,
            )

        adv_redir = tree.diagnose_stall_and_advise(stall_threshold=3, candidate_windows=("win_ldg", "win_smem"))
        self.assertTrue(adv_redir["stalled"])
        self.assertEqual(adv_redir["action"], "redirect")
        self.assertEqual(adv_redir["recommended_window"], "win_smem")

        # No untried windows left -> backtrack to verified ancestor
        adv_bt = tree.diagnose_stall_and_advise(stall_threshold=3, candidate_windows=("win_ldg",))
        self.assertTrue(adv_bt["stalled"])
        self.assertEqual(adv_bt["action"], "backtrack")
        self.assertEqual(adv_bt["target_node_id"], "n_a")

        # JSONL persistence round-trip
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "lineage.jsonl"
            tree.save_jsonl(p)
            reloaded = evolve.VerifiedLineageTree.load_jsonl(p)
            self.assertEqual(reloaded.best_verified_node().node_id, "n_ab_good")
            self.assertEqual(reloaded.attempt_order, tree.attempt_order)
            self.assertEqual(reloaded.failure_counts, tree.failure_counts)
            self.assertTrue(reloaded.is_duplicate_edit(ra["edit_hash"]))


class TestSassAndAmdgcnAuditor(unittest.TestCase):
    def test_cuda_bench_shim_and_multiarch_occupancy(self) -> None:
        self.assertIs(cuda_bench.parse_cuobjdump_sass, cuda_microbench.parse_cuobjdump_sass)
        self.assertIs(cuda_bench.analyze_sass_hot_windows, cuda_microbench.analyze_sass_hot_windows)
        for arch in ("sm_61", "sm_86", "sm_89", "sm_90"):
            occ = cuda_bench.compute_occupancy(regs_per_thread=48, smem_bytes=2048, threads_per_block=128, arch=arch)
            self.assertEqual(occ["arch"], arch)
            self.assertGreater(occ["occupancy_pct"], 0.0)

    def test_parse_cuobjdump_resource_and_sass_hot_windows(self) -> None:
        res_map = cuda_microbench.parse_cuobjdump_resource_usage(_SAMPLE_RESOURCE_USAGE)
        sass_map = cuda_microbench.parse_cuobjdump_sass(_SAMPLE_SASS)
        self.assertEqual(res_map["_Z18mmvq_q6k_hot_blockPKvS0_Pfii"]["regs"], 84)
        self.assertEqual(res_map["_Z18mmvq_q6k_hot_blockPKvS0_Pfii"]["stack_bytes"], 32)
        self.assertEqual(res_map["_Z18mmvq_q6k_hot_blockPKvS0_Pfii"]["local_bytes"], 64)

        hot_s = sass_map["_Z18mmvq_q6k_hot_blockPKvS0_Pfii"]
        self.assertEqual(hot_s["ldg_u16_count"], 8)
        self.assertEqual(hot_s["spill_ops"], 2)
        self.assertEqual(hot_s["bar_count"], 2)
        self.assertEqual(hot_s["idp_ops"], 4)
        self.assertEqual(hot_s["call_ops"], 1)
        # IMAD.MOV must not inflate compute_ops
        self.assertEqual(hot_s["compute_ops"], 4)
        self.assertAlmostEqual(hot_s["ldg_per_idp"], 2.0, places=3)

        merged = []
        for fn in sorted(res_map.keys()):
            item = dict(res_map[fn])
            item.update(sass_map.get(fn, {}))
            merged.append(item)

        rep = cuda_microbench.analyze_sass_hot_windows(merged, arch="sm_86", threads_per_block=128, top_k=5)
        self.assertEqual(rep["n_kernels_audited"], 3)
        top0 = rep["top_hot_windows"][0]
        self.assertEqual(top0["name"], "_Z18mmvq_q6k_hot_blockPKvS0_Pfii")
        for expected_flag in (
            "REGISTER_SPILL",
            "NARROW_LDG_U16",
            "WEIGHT_RELOAD_BUG",
            "BARRIER_SMEM_OVERHEAD",
            "LOW_OCCUPANCY_REG",
            "UNINLINED_CALL",
        ):
            self.assertIn(expected_flag, top0["flags"])

        # Clean warp reduce kernel should have zero flags
        clean = [k for k in rep["all_kernels"] if "clean_warp_reduce" in k["name"]][0]
        self.assertEqual(clean["flags"], [])

    def test_parse_amdgcn_disasm_and_hot_window_flags(self) -> None:
        parsed = cuda_microbench.parse_amdgcn_disasm(_SAMPLE_AMDGCN)
        self.assertIn("moe_q4k_gfx1151", parsed)
        rec = parsed["moe_q4k_gfx1151"]
        self.assertEqual(rec["isa"], "amdgcn")
        self.assertEqual(rec["regs"], 96)
        self.assertEqual(rec["sgprs"], 48)
        self.assertEqual(rec["smem_bytes"], 4096)
        self.assertEqual(rec["s_waitcnt_count"], 4)
        self.assertEqual(rec["spill_ops"], 2)
        self.assertEqual(rec["ldg_u16_count"], 4)
        self.assertEqual(rec["ldg_wide_count"], 1)
        self.assertEqual(rec["bar_count"], 2)
        self.assertEqual(rec["compute_ops"], 2)

        rep = cuda_microbench.analyze_sass_hot_windows(list(parsed.values()), arch="gfx_amdgcn", top_k=3)
        top = rep["top_hot_windows"][0]
        self.assertIn("REGISTER_SPILL", top["flags"])
        self.assertIn("NARROW_LDG_U16", top["flags"])
        self.assertIn("BARRIER_SMEM_OVERHEAD", top["flags"])
        self.assertIn("EXCESSIVE_WAITCNT", top["flags"])

    def test_cli_sass_audit_offline_cuda_and_amdgcn(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            res_p = tdp / "res.txt"
            sass_p = tdp / "sass.txt"
            amd_p = tdp / "amd.s"
            out_p = tdp / "audit.json"
            res_p.write_text(_SAMPLE_RESOURCE_USAGE, encoding="utf-8")
            sass_p.write_text(_SAMPLE_SASS, encoding="utf-8")
            amd_p.write_text(_SAMPLE_AMDGCN, encoding="utf-8")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(
                    [
                        "cuda-bench",
                        "sass-audit",
                        "--resource-log",
                        str(res_p),
                        "--sass-log",
                        str(sass_p),
                        "--arch",
                        "sm_86",
                        "--filter",
                        "mmvq|gated_delta",
                        "--out",
                        str(out_p),
                    ]
                )
            self.assertEqual(rc, 0)
            stdout_obj = json.loads(buf.getvalue())
            self.assertEqual(stdout_obj["n_kernels_audited"], 2)
            self.assertNotIn("all_kernels", stdout_obj)
            saved_obj = json.loads(out_p.read_text(encoding="utf-8"))
            self.assertIn("all_kernels", saved_obj)
            self.assertEqual(saved_obj["top_hot_windows"][0]["name"], "_Z18mmvq_q6k_hot_blockPKvS0_Pfii")

            buf_amd = io.StringIO()
            with redirect_stdout(buf_amd):
                rc_amd = cli.main(["cuda-bench", "sass-audit", "--amdgcn-log", str(amd_p)])
            self.assertEqual(rc_amd, 0)
            amd_obj = json.loads(buf_amd.getvalue())
            self.assertEqual(amd_obj["top_hot_windows"][0]["isa"], "amdgcn")

            # Missing inputs -> exit 2
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                rc_err = cli.main(["cuda-bench", "sass-audit"])
            self.assertEqual(rc_err, 2)


if __name__ == "__main__":
    unittest.main()
