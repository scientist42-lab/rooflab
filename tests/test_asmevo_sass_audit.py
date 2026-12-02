"""Unit tests for AsmEvo (arXiv:2608.20711) gated evolution & Hot-Window SASS/AMDGCN auditor."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from rooflab import cli, cuda_bench, cuda_microbench, evolve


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

    def test_sass_instruction_mix_audit_and_ratios(self) -> None:
        mix_sass = """
\tcode for sm_86
\t\tFunction : _Z22test_mixed_kernel_sm86PKvPf
\t/*0000*/                   IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28] ;
\t/*0010*/                   FFMA.FTZ R4, R2, R3, R4 ;
\t/*0020*/              @PT  DFMA R6, R8, R10, R6 ;
\t/*0030*/                   HFMA2 R12, R14, R16, R12 ;
\t/*0040*/                   IDP.4A.S8.S8 R18, R20, R22, R18 ;
\t/*0050*/                   HMMA.16816.F32 R24, R26, R28, R24 ;
\t/*0060*/                   IMMA.16832.S8.S8 R30, R32, R34, R30 ;
\t/*0070*/                   FADD.FTZ R4, R4, R5 ;
\t/*0080*/                   DADD R6, R6, R8 ;
\t/*0090*/                   HADD2.F32 R12, R12, R14 ;
\t/*00a0*/                   IADD R1, R1, 0x4 ;
\t/*00b0*/                   IADD3.X R2, R2, R3, RZ ;
\t/*00c0*/                   FMUL.FTZ R4, R4, R5 ;
\t/*00d0*/                   DMUL R6, R6, R8 ;
\t/*00e0*/                   HMUL2 R12, R12, R14 ;
\t/*00f0*/                   IMUL R2, R2, 0x10 ;
\t/*0100*/                   SHFL.BFLY PT, R4, R4, 0x10, 0x1f ;
\t/*0110*/             @!PT  SHFL.BFLY PT, R4, R4, 0x8, 0x1f ;
\t/*0120*/                   PRMT R5, R4, 0x3210, RZ ;
\t/*0130*/                   LOP3.LUT R6, R6, 0xf0, RZ, 0xc0, !PT ;
\t/*0140*/                   MOV R7, R4 ;
\t/*0150*/                   EXIT ;

\t\tFunction : _Z20test_zero_ops_kernelv
\t/*0000*/                   NOP ;
\t/*0010*/                   EXIT ;
"""
        parsed = cuda_microbench.parse_cuobjdump_sass(mix_sass)
        k = parsed["_Z22test_mixed_kernel_sm86PKvPf"]
        self.assertEqual(k["fma_ops"], 6)
        self.assertEqual(k["unfused_add_ops"], 5)
        self.assertEqual(k["unfused_mul_ops"], 4)
        self.assertEqual(k["shfl_ops"], 2)
        self.assertEqual(k["data_move_overhead_ops"], 5)
        # fma_efficiency_ratio = 6 / (6 + 5 + 4) = 0.4
        self.assertAlmostEqual(k["fma_efficiency_ratio"], 0.4, places=4)
        # compute_ops = FFMA(1)+DFMA(1)+HFMA2(1)+IDP4A(1)+HMMA(1)+IMMA(1)+FADD(1)+HADD2(1)+FMUL(1)+HMUL2(1) = 10; shfl=2 -> 5.0
        self.assertEqual(k["compute_ops"], 10)
        self.assertAlmostEqual(k["compute_to_shuffle_ratio"], 5.0, places=4)

        z = parsed["_Z20test_zero_ops_kernelv"]
        self.assertEqual(z["fma_ops"], 0)
        self.assertEqual(z["fma_efficiency_ratio"], 0.0)
        self.assertEqual(z["compute_to_shuffle_ratio"], 0.0)

        rep = cuda_microbench.analyze_sass_hot_windows(list(parsed.values()), arch="sm_86", top_k=2)
        mix_rep = [row for row in rep["all_kernels"] if "test_mixed_kernel" in row["name"]][0]
        self.assertEqual(mix_rep["fma_ops"], 6)
        self.assertEqual(mix_rep["unfused_add_ops"], 5)
        self.assertEqual(mix_rep["unfused_mul_ops"], 4)
        self.assertEqual(mix_rep["data_move_overhead_ops"], 5)
        self.assertEqual(mix_rep["shfl_ops"], 2)
        self.assertAlmostEqual(mix_rep["fma_efficiency_ratio"], 0.4, places=4)
        self.assertAlmostEqual(mix_rep["compute_to_shuffle_ratio"], 5.0, places=4)

    def test_layer_probe_cu_gen_parser_couplings_and_cli_offline(self) -> None:
        cu_src = cuda_microbench.generate_layer_probe_cu()
        self.assertIn("cudaOccupancyMaxActiveBlocksPerMultiprocessor", cu_src)
        self.assertIn("probe_atomic_barrier_kernel", cu_src)
        self.assertIn("max_spin_cycles", cu_src)
        self.assertIn("__ldg(", cu_src)
        self.assertIn("__ldcg(", cu_src)
        self.assertIn("__ldcs(", cu_src)
        self.assertIn("--warmup-only", cu_src)
        self.assertIn("l2_sweep_curve", cu_src)
        self.assertIn("l1_l2_ldg_curve", cu_src)
        self.assertIn("kernel_us", cu_src)
        self.assertIn("passes", cu_src)
        self.assertNotIn("\u2014", cu_src)
        self.assertNotIn("\u2013", cu_src)

        sample_probe = {
            "mode": "layer_probe",
            "gpu_name": "NVIDIA GeForce RTX 3090",
            "cc_major": 8,
            "cc_minor": 6,
            "sm_count": 82,
            "l2_hw_mb": 6.0,
            "smem_per_sm_bytes": 102400,
            "smem_optin_bytes": 101376,
            "vram_total_mib": 24576.0,
            "vram_free_mib": 24200.0,
            "nominal_sm_ghz": 1.695,
            "measured_sm_ghz": 1.875,
            "cycles_fma_per_op": 0.25,
            "cycles_add_shfl_per_op": 0.62,
            "alpha_fma_vs_add_shfl": 2.48,
            "max_co_resident_blocks": 1312,
            "L1_bw_gbps": 7680.0,
            "L1_cliff_mb": 0.125,
            "L2_cliff_mb": 5.8,
            "L2_bw_gbps": 2840.0,
            "vram_stream_gbps": 883.2,
            "vram_stream_ldg_gbps": 881.5,
            "vram_stream_ldcs_gbps": 885.4,
            "cache_paths": {
                "ldg_l1_l2": {"peak_gbps": 7680.0, "cliff_mb": 0.125, "stream_gbps": 881.5},
                "ldcg_l2_only": {"peak_gbps": 2840.0, "cliff_mb": 5.8, "stream_gbps": 883.2},
                "ldcs_streaming": {"stream_gbps": 885.4, "ws_2mb_gbps": 892.0},
            },
            "cuda_graph_launch_overhead_us": 2.4,
            "cuda_graph_us_per_node": 0.42,
            "atomic_grid_barrier_us": 1.85,
            "barrier_safe_grid": 82,
            "barrier_max_blocks_per_sm": 8,
            "barrier_timed_out": False,
            "threadfence_us": 0.085,
            "pcie_d2h_gbps": 3.12,
            "pcie_h2d_gbps": 3.05,
            "pcie_logits_1mb_d2h_us": 336.1,
            "occupancy_matrix": [
                {"profile": "low_reg", "regs": 20, "local_bytes": 0, "smem_bytes": 0, "blocks_per_sm_128": 12, "blocks_per_sm_256": 6, "grid_blocks_128": 984, "grid_blocks_256": 492},
                {"profile": "low_reg", "regs": 20, "local_bytes": 0, "smem_bytes": 65536, "blocks_per_sm_128": 1, "blocks_per_sm_256": 1, "grid_blocks_128": 82, "grid_blocks_256": 82},
                {"profile": "med_reg", "regs": 56, "local_bytes": 0, "smem_bytes": 0, "blocks_per_sm_128": 8, "blocks_per_sm_256": 4, "grid_blocks_128": 656, "grid_blocks_256": 328},
                {"profile": "high_reg", "regs": 96, "local_bytes": 0, "smem_bytes": 0, "blocks_per_sm_128": 4, "blocks_per_sm_256": 2, "grid_blocks_128": 328, "grid_blocks_256": 164},
            ],
            "l2_sweep_curve": [
                {"ws_mb": 2.0, "gbps": 2840.0, "passes": 512, "kernel_us": 378.15},
                {"ws_mb": 8.0, "gbps": 910.0, "passes": 128, "kernel_us": 1179.91},
            ],
        }
        stdout_txt = "noise line\n" + json.dumps(sample_probe) + "\n"
        rep = cuda_microbench.parse_layer_probe_stdout(stdout_txt)
        self.assertTrue(rep["ok"])
        self.assertAlmostEqual(rep["l2_sweep_curve"][0]["kernel_us"], 378.15, places=2)
        pv = rep["probe_vector"]
        self.assertAlmostEqual(pv["alpha_fma_vs_add_shfl"], 2.48, places=2)
        self.assertAlmostEqual(pv["L2_cliff_mb"], 5.8, places=2)
        self.assertAlmostEqual(pv["vram_stream_gbps"], 883.2, places=1)
        self.assertAlmostEqual(pv["pcie_d2h_gbps"], 3.12, places=2)
        couplings = rep["cross_layer_couplings"]["couplings"]
        self.assertIn("regs_to_occupancy_to_vram_bw", couplings)
        self.assertIn("smem_to_co_residency_and_spills", couplings)
        self.assertIn("batch_b_to_moe_mmvq_mmq_and_pcie_d2h", couplings)
        self.assertIn("graph_cap_to_gpu_starvation", couplings)
        self.assertEqual(couplings["smem_to_co_residency_and_spills"]["single_block_cliff_bytes"], 65536)
        b8 = [x for x in couplings["batch_b_to_moe_mmvq_mmq_and_pcie_d2h"]["batch_sweep"] if x["batch_size"] == 8][0]
        self.assertGreater(b8["est_pcie_d2h_us"], 2000.0)

        with tempfile.TemporaryDirectory() as td:
            log_p = Path(td) / "lp.log"
            out_p = Path(td) / "lp.json"
            log_p.write_text(stdout_txt, encoding="utf-8")

            buf_json = io.StringIO()
            with redirect_stdout(buf_json):
                rc = cli.main(["cuda-bench", "layer-probe", "--parse-log", str(log_p), "--json", "--out", str(out_p)])
            self.assertEqual(rc, 0)
            parsed_cli = json.loads(buf_json.getvalue())
            self.assertEqual(parsed_cli["probe_vector"]["max_co_resident_blocks"], 1312)
            self.assertTrue(out_p.is_file())

            buf_ascii = io.StringIO()
            with redirect_stdout(buf_ascii):
                rc_txt = cli.main(["cuda-bench", "layer-probe", "--parse-log", str(log_p)])
            self.assertEqual(rc_txt, 0)
            ascii_out = buf_ascii.getvalue()
            self.assertNotIn("\u2014", ascii_out)
            self.assertNotIn("\u2013", ascii_out)
            for line in ascii_out.splitlines():
                self.assertLessEqual(len(line), 78)

    def test_run_layer_probe_multipass_iter_lats_offline(self) -> None:
        from unittest import mock

        sample_probe = {
            "mode": "layer_probe",
            "gpu_name": "Mock RTX 3090",
            "cc_major": 8,
            "cc_minor": 6,
            "sm_count": 82,
            "l2_hw_mb": 6.0,
            "L2_cliff_mb": 5.8,
            "L2_bw_gbps": 2840.0,
            "vram_stream_gbps": 862.3,
            "pcie_logits_1mb_d2h_us": 379.2,
            "l2_sweep_curve": [
                {"ws_mb": 2.0, "gbps": 2840.0, "passes": 512, "kernel_us": 378.15},
                {"ws_mb": 8.0, "gbps": 910.0, "passes": 128, "kernel_us": 1179.91},
            ],
        }
        seen_lats: list[float] = []
        seen_cmds: list[list[str]] = []

        class _FakeSampler:
            def __init__(self, *args: object, **kwargs: object) -> None:
                self.samples: list[dict[str, object]] = []

            def __enter__(self) -> "_FakeSampler":
                return self

            def __exit__(self, *args: object) -> None:
                return None

        class _FakeCP:
            returncode = 0
            stdout = json.dumps(sample_probe) + "\n"
            stderr = ""

        def _spy_run(cmd: list[str], *args: object, **kwargs: object) -> _FakeCP:
            seen_cmds.append(list(cmd))
            return _FakeCP()

        def _spy_corr(iter_lats: list[float], *args: object, **kwargs: object) -> dict[str, object]:
            seen_lats.extend(iter_lats)
            return {"sensor_summary": {}, "recommendations": []}

        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            nvcc_p = cdir / "nvcc"
            nvcc_p.write_text("#!/bin/sh\n", encoding="utf-8")
            with (
                mock.patch("rooflab.hw_probe.find_nvcc", return_value=str(nvcc_p)),
                mock.patch("rooflab.hw_probe.detect_cuda_arch", return_value="sm_86"),
                mock.patch("rooflab.cuda_microbench.TelemetrySampler", _FakeSampler),
                mock.patch("rooflab.cuda_microbench.subprocess.run", side_effect=_spy_run),
                mock.patch("rooflab.cuda_microbench.correlate_telemetry", side_effect=_spy_corr),
            ):
                # Force cached binary creation skip by pre-populating the cached executable path
                import hashlib

                sig = hashlib.sha256(
                    f"{hashlib.sha256(cuda_microbench.generate_layer_probe_cu().encode('utf-8')).hexdigest()}|{nvcc_p}|sm_86".encode("utf-8")
                ).hexdigest()[:16]
                bin_p = cdir / f"orion_layer_probe_sm_86_{sig}"
                bin_p.write_text("#!/bin/sh\n", encoding="utf-8")
                bin_p.chmod(0o755)
                rep = cuda_microbench.run_layer_probe(arch="sm_86", cache_dir=cdir)

        self.assertTrue(rep["warmup_performed"])
        self.assertEqual(len(seen_cmds), 2)
        self.assertEqual(seen_cmds[0][-1], "--warmup-only")
        self.assertEqual(len(seen_lats), 2)
        self.assertAlmostEqual(seen_lats[0], 378.15, places=2)
        self.assertAlmostEqual(seen_lats[1], 1179.91, places=2)

    def test_ptxas_12_8_micro_outline_call_rel_noinc_excluded_from_uninlined_call(self) -> None:
        sass = """
\tcode for sm_86
\t\tFunction : _Z24k_coop_micro_outline_okPKfPfi
\t/*0000*/                   LDG.E.128 R4, [R2.64] ;
\t/*0010*/                   FFMA R8, R4, R5, R8 ;
\t/*0020*/                   CALL.REL.NOINC `(_Z24k_coop_micro_outline_okPKfPfi)` 0x0100 ;
\t/*0030*/                   CALL.REL.NOINC 0x0100 ;
\t/*0040*/                   STG.E [R10.64], R8 ;
\t/*0050*/                   EXIT ;
\t/*0100*/                   WARPSYNC 0xffffffff ;
\t/*0110*/                   SHFL.BFLY PT, R9, R8, 0x10, 0x1f ;
\t/*0120*/                   FADD R8, R8, R9 ;
\t/*0130*/                   RET.REL.NODEC R20 0x0 ;

\t\tFunction : _Z26k_mixed_stub_and_abi_callPKfPfi
\t/*0000*/                   LDG.E.128 R4, [R2.64] ;
\t/*0010*/                   FFMA R8, R4, R5, R8 ;
\t/*0020*/                   CALL.REL.NOINC 0x0100 ;
\t/*0030*/              @P0  CALL.ABS.NOINC 0x0 ;
\t/*0040*/                   EXIT ;
\t/*0100*/                   WARPSYNC 0xffffffff ;
\t/*0110*/                   SHFL.BFLY PT, R9, R8, 0x8, 0x1f ;
\t/*0120*/                   RET.REL.NODEC R20 0x0 ;

\t\tFunction : _Z25k_rel_call_to_heavy_bodyPKfPfi
\t/*0000*/                   CALL.REL.NOINC 0x0100 ;
\t/*0010*/                   EXIT ;
\t/*0100*/                   WARPSYNC 0xffffffff ;
\t/*0110*/                   STL [R1+0x10], R4 ;
\t/*0120*/                   SHFL.BFLY PT, R9, R8, 0x8, 0x1f ;
\t/*0130*/                   RET.REL.NODEC R20 0x0 ;
"""
        parsed = cuda_microbench.parse_cuobjdump_sass(sass)
        ok_rec = parsed["_Z24k_coop_micro_outline_okPKfPfi"]
        self.assertEqual(ok_rec["call_ops"], 0)
        self.assertEqual(ok_rec["micro_outline_call_ops"], 2)

        mix_rec = parsed["_Z26k_mixed_stub_and_abi_callPKfPfi"]
        self.assertEqual(mix_rec["call_ops"], 1)
        self.assertEqual(mix_rec["micro_outline_call_ops"], 1)

        heavy_rec = parsed["_Z25k_rel_call_to_heavy_bodyPKfPfi"]
        self.assertEqual(heavy_rec["call_ops"], 1)
        self.assertEqual(heavy_rec["micro_outline_call_ops"], 0)

        rep = cuda_microbench.analyze_sass_hot_windows(
            [
                {**ok_rec, "regs": 48, "smem_bytes": 0, "stack_bytes": 0, "local_bytes": 0},
                {**mix_rec, "regs": 48, "smem_bytes": 0, "stack_bytes": 0, "local_bytes": 0},
                {**heavy_rec, "regs": 48, "smem_bytes": 0, "stack_bytes": 0, "local_bytes": 0},
            ],
            arch="sm_86",
            threads_per_block=128,
        )
        by_name = {k["name"]: k for k in rep["all_kernels"]}
        self.assertNotIn("UNINLINED_CALL", by_name["_Z24k_coop_micro_outline_okPKfPfi"]["flags"])
        self.assertEqual(by_name["_Z24k_coop_micro_outline_okPKfPfi"]["micro_outline_call_ops"], 2)
        self.assertIn("UNINLINED_CALL", by_name["_Z26k_mixed_stub_and_abi_callPKfPfi"]["flags"])
        self.assertEqual(by_name["_Z26k_mixed_stub_and_abi_callPKfPfi"]["micro_outline_call_ops"], 1)
        self.assertIn("UNINLINED_CALL", by_name["_Z25k_rel_call_to_heavy_bodyPKfPfi"]["flags"])

    def test_compute_occupancy_blocks_per_sm_limiter_on_small_ctas(self) -> None:
        # sm_86 max_blocks_per_sm=16 caps tpb=64 CTAs at 16 * 2 = 32/48 warps (66.7%)
        occ_low = cuda_microbench.compute_occupancy(regs_per_thread=26, smem_bytes=0, threads_per_block=64, arch="sm_86")
        self.assertEqual(occ_low["active_blocks_per_sm"], 16)
        self.assertAlmostEqual(occ_low["occupancy_pct"], 66.7, places=1)
        self.assertEqual(occ_low["limiter"], "blocks_per_sm")

        occ_tie = cuda_microbench.compute_occupancy(regs_per_thread=64, smem_bytes=0, threads_per_block=64, arch="sm_86")
        self.assertEqual(occ_tie["active_blocks_per_sm"], 16)
        self.assertAlmostEqual(occ_tie["occupancy_pct"], 66.7, places=1)
        self.assertEqual(occ_tie["limiter"], "blocks_per_sm")

        # Higher register pressure drops below 16 blocks/SM -> regs limiter
        occ_reg = cuda_microbench.compute_occupancy(regs_per_thread=72, smem_bytes=0, threads_per_block=64, arch="sm_86")
        self.assertEqual(occ_reg["active_blocks_per_sm"], 14)
        self.assertEqual(occ_reg["limiter"], "regs")

        # Full 100% occupancy on tpb=128 -> threads limiter
        occ_thr = cuda_microbench.compute_occupancy(regs_per_thread=32, smem_bytes=0, threads_per_block=128, arch="sm_86")
        self.assertEqual(occ_thr["active_blocks_per_sm"], 12)
        self.assertAlmostEqual(occ_thr["occupancy_pct"], 100.0, places=1)
        self.assertEqual(occ_thr["limiter"], "threads")

        # SMEM-bound kernel -> smem limiter
        occ_smem = cuda_microbench.compute_occupancy(regs_per_thread=92, smem_bytes=35840, threads_per_block=128, arch="sm_86")
        self.assertEqual(occ_smem["active_blocks_per_sm"], 2)
        self.assertEqual(occ_smem["limiter"], "smem")


if __name__ == "__main__":
    unittest.main()
