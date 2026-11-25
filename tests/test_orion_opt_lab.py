"""Unit tests for Orion Opt Lab (synthetic GGUFs, zero GPU/disk contention)."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from orion_opt_lab.cli import main as cli_main
from orion_opt_lab.doe_tuner import (
    Factor,
    analyze_morris,
    analyze_taguchi,
    generate_morris_design,
    generate_taguchi_design,
)
from orion_opt_lab.domain_bench import (
    classify_prompt_domain,
    export_prompts_jsonl,
    format_distillation_record,
    get_prompts,
)
from orion_opt_lab.ledger import (
    LedgerEntry,
    append_entry,
    export_ledger_markdown,
    verify_ledger,
)
from orion_opt_lab.perf_gate import diagnose_counters, parse_perf_stat_csv, run_perf_gate
from orion_opt_lab.roofline_probe import (
    BUILTIN_PROFILES,
    detect_host_hardware,
    predict_roofline,
)
from orion_opt_lab.stats_gate import (
    ab_stats_to_markdown,
    adaptive_stop_decision,
    analyze_aa_null,
    analyze_paired_ab,
    binary_sha256,
    clock_normalize,
    sample_telemetry,
    wait_for_cooldown,
)
from orion_opt_lab.wsp_inspect import (
    GGUF_MAGIC,
    GGUF_TYPE_ARRAY,
    GGUF_TYPE_FLOAT32,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
    inspect_gguf,
    report_to_dict,
    report_to_markdown,
)


def _pack_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_synthetic_gguf(path: Path, *, mode: str = "hybrid_moe") -> None:
    """Create a valid minimal GGUF v3 file in temp storage for deterministic tests."""
    rng = np.random.default_rng(42)

    # Build tensors
    tensors_spec: list[tuple[str, list[int], int, bytes]] = []

    # 1. Low-rank F16 attention matrix with narrow exponent range (compressible F16)
    u = rng.normal(0.0, 0.05, size=(64, 4)).astype(np.float32)
    v = rng.normal(0.0, 0.05, size=(4, 64)).astype(np.float32)
    f16_mat = (u @ v).astype(np.float16)
    tensors_spec.append(("blk.0.attn_q.weight", [64, 64], 1, f16_mat.tobytes()))

    # 1b. BF16 matrix (DFloat11 / ZipNN 8-bit exponent lossless regime: ~30%+ savings)
    bf16_f32 = rng.normal(0.0, 0.05, size=(64, 64)).astype(np.float32)
    bf16_u16 = (bf16_f32.view(np.uint32) >> 16).astype(np.uint16)
    tensors_spec.append(("blk.0.attn_v.weight", [64, 64], 30, bf16_u16.tobytes()))

    # 2. F32 MoE router with deliberate norm skew + near-duplicate experts
    router = rng.normal(0.0, 0.1, size=(16, 64)).astype(np.float32)
    router[0] *= 5.0  # Strong norm skew
    router[1] = router[2] * 0.99 + 1e-4  # High cosine similarity
    tensors_spec.append(("blk.0.ffn_gate_inp.weight", [64, 16], 0, router.tobytes()))

    # 3. High-entropy Q4_K weight block (16 blocks x 144 bytes = 4096 elems)
    q4k_raw = rng.integers(0, 256, size=16 * 144, dtype=np.uint8).tobytes()
    tensors_spec.append(("blk.0.ffn_down_exps.weight", [256, 16], 12, q4k_raw))

    # 4. Q8_0 tensor with injected extreme outliers (32 blocks x 34 bytes = 1024 elems)
    q8_blocks = bytearray()
    for blk_i in range(32):
        scale = np.float16(1.0 if blk_i == 0 else 0.01).tobytes()
        qs = rng.integers(-20, 20, size=32, dtype=np.int8)
        if blk_i == 0:
            qs[0] = 127
        q8_blocks.extend(scale)
        q8_blocks.extend(qs.tobytes())
    tensors_spec.append(("output.weight", [32, 32], 8, bytes(q8_blocks)))

    # Metadata KV entries
    kvs: list[tuple[str, int, bytes]] = [
        ("general.architecture", GGUF_TYPE_STRING, _pack_string("gemma4" if mode == "gemma4" else "qwen3moe")),
        ("general.name", GGUF_TYPE_STRING, _pack_string("Synthetic-Orion-Test-Model")),
        ("general.alignment", GGUF_TYPE_UINT32, struct.pack("<I", 32)),
    ]
    arch = "gemma4" if mode == "gemma4" else "qwen3moe"
    kvs.extend([
        (f"{arch}.block_count", GGUF_TYPE_UINT32, struct.pack("<I", 24)),
        (f"{arch}.context_length", GGUF_TYPE_UINT32, struct.pack("<I", 131072)),
        (f"{arch}.embedding_length", GGUF_TYPE_UINT32, struct.pack("<I", 2048)),
        (f"{arch}.attention.head_count", GGUF_TYPE_UINT32, struct.pack("<I", 8)),
        (f"{arch}.attention.head_count_kv", GGUF_TYPE_UINT32, struct.pack("<I", 2)),
        (f"{arch}.attention.key_length", GGUF_TYPE_UINT32, struct.pack("<I", 512 if mode == "gemma4" else 256)),
        (f"{arch}.attention.sliding_window", GGUF_TYPE_UINT32, struct.pack("<I", 1024)),
        (f"{arch}.final_logit_softcapping", GGUF_TYPE_FLOAT32, struct.pack("<f", 30.0)),
        (f"{arch}.expert_count", GGUF_TYPE_UINT32, struct.pack("<I", 128)),
        (f"{arch}.expert_used_count", GGUF_TYPE_UINT32, struct.pack("<I", 8)),
        (f"{arch}.ssm.conv_kernel", GGUF_TYPE_UINT32, struct.pack("<I", 4)),
    ])
    # String array metadata check
    toks = [b"a", b"b", b"c"]
    arr_payload = struct.pack("<IQ", GGUF_TYPE_STRING, len(toks)) + b"".join(
        struct.pack("<Q", len(t)) + t for t in toks
    )
    kvs.append(("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, arr_payload))

    header = bytearray()
    header.extend(GGUF_MAGIC)
    header.extend(struct.pack("<IQQ", 3, len(tensors_spec), len(kvs)))
    for k, vt, payload in kvs:
        header.extend(_pack_string(k))
        header.extend(struct.pack("<I", vt))
        header.extend(payload)

    # Compute aligned tensor offsets
    offsets: list[int] = []
    cur_off = 0
    for _, _, _, raw in tensors_spec:
        offsets.append(cur_off)
        cur_off += len(raw)
        rem = cur_off % 32
        if rem:
            cur_off += 32 - rem

    for (name, dims, tid, _), off in zip(tensors_spec, offsets):
        header.extend(_pack_string(name))
        header.extend(struct.pack("<I", len(dims)))
        for d in dims:
            header.extend(struct.pack("<Q", d))
        header.extend(struct.pack("<IQ", tid, off))

    rem = len(header) % 32
    if rem:
        header.extend(b"\x00" * (32 - rem))

    data = bytearray()
    for _, _, _, raw in tensors_spec:
        data.extend(raw)
        rem = len(data) % 32
        if rem:
            data.extend(b"\x00" * (32 - rem))

    path.write_bytes(bytes(header) + bytes(data))


class TestOrionOptLab(unittest.TestCase):
    def test_wsp_inspect_entropy_structure_and_pitfalls(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gguf_path = Path(td) / "synthetic_gemma4.gguf"
            _write_synthetic_gguf(gguf_path, mode="gemma4")
            rep = inspect_gguf(gguf_path, max_tensors=16, sample_bytes=65536)

            self.assertEqual(rep.gguf_version, 3)
            self.assertEqual(rep.architecture, "gemma4")
            self.assertEqual(rep.tensor_count, 5)

            by_name = {t.name: t for t in rep.tensor_audits}
            # F16 narrow-exponent matrix must show substantial lossless headroom (~15%+)
            f16_audit = by_name["blk.0.attn_q.weight"]
            self.assertGreater(f16_audit.entropy.estimated_lossless_savings_pct, 14.0)
            self.assertEqual(f16_audit.entropy.verdict, "HIGH_LOSSLESS_GAIN")
            # BF16 (8-bit exponent) must hit the DFloat11 ~25-35% lossless regime
            bf16_audit = by_name["blk.0.attn_v.weight"]
            self.assertGreater(bf16_audit.entropy.estimated_lossless_savings_pct, 25.0)
            self.assertEqual(bf16_audit.entropy.verdict, "HIGH_LOSSLESS_GAIN")
            # Low-rank (rank 4 out of 64) must be caught by SVD effective rank
            self.assertIsNotNone(f16_audit.structure)
            assert f16_audit.structure is not None
            self.assertLess(f16_audit.structure.svd_rank95_ratio or 1.0, 0.25)

            # Random Q4_K must be detected as Shannon-saturated
            q4k_audit = by_name["blk.0.ffn_down_exps.weight"]
            self.assertEqual(q4k_audit.entropy.verdict, "SHANNON_SATURATED")

            # Q8_0 injected extreme outlier must trigger HIGH_OUTLIER_SENSITIVE
            out_audit = by_name["output.weight"]
            assert out_audit.structure is not None
            self.assertEqual(out_audit.structure.quant_sensitivity, "HIGH_OUTLIER_SENSITIVE")

            # Router forensics must detect norm skew and high pairwise cosine similarity
            router_audit = by_name["blk.0.ffn_gate_inp.weight"]
            assert router_audit.structure is not None
            self.assertGreater(router_audit.structure.router_norm_cv or 0.0, 0.4)
            self.assertGreater(router_audit.structure.router_max_abs_cos or 0.0, 0.98)

            # Pitfalls must flag DKQ=512, FINAL_ONLY_SOFTCAP, MOE_SPECULATIVE_FANOUT, HYBRID_SSM_ROLLBACK
            codes = {pf.code for pf in rep.pitfalls}
            self.assertIn("DKQ_512_FATTN_VEC", codes)
            self.assertIn("FINAL_ONLY_SOFTCAP", codes)
            self.assertIn("MOE_SPECULATIVE_FANOUT", codes)
            self.assertIn("HYBRID_SSM_ROLLBACK", codes)

            # Markdown export must contain zero em/en-dashes
            md = report_to_markdown(rep)
            self.assertNotIn("\u2014", md)
            self.assertNotIn("\u2013", md)

    def test_roofline_profiles_and_prediction(self) -> None:
        # Lightweight detect-only check (no memory benchmark stress)
        host = detect_host_hardware(bench_mem=False)
        self.assertGreater(host["logical_cpus"], 0)
        self.assertIsNone(host["host_mem_bench_gbs"])

        # Synthetic 20 GiB MoE model (Qwen3.6-35B-A3B class: N=256, k=8)
        fake_report = {
            "model_name": "Qwen3.6-35B-A3B-Q4_K_S",
            "total_tensor_bytes": 20 * 1024 * 1024 * 1024,
            "arch_summary": {"expert_count": 256, "expert_used_count": 8},
        }
        p_orion = predict_roofline(fake_report, BUILTIN_PROFILES["orion-p52"])
        p_3090 = predict_roofline(fake_report, BUILTIN_PROFILES["rtx-3090"])
        p_strix = predict_roofline(fake_report, BUILTIN_PROFILES["strix-halo-128g"])

        self.assertEqual(p_orion["placement_strategy"], "HYBRID_GPU_ATTENTION_CPU_MOE")
        self.assertEqual(p_3090["placement_strategy"], "FULL_GPU_RESIDENT")
        self.assertEqual(p_strix["placement_strategy"], "FULL_UMA_GPU_RESIDENT")
        self.assertGreater(p_3090["realistic_b1_decode_tok_s"], p_strix["realistic_b1_decode_tok_s"])
        self.assertGreater(p_strix["realistic_b1_decode_tok_s"], p_orion["realistic_b1_decode_tok_s"])
        self.assertIn("K=4", p_orion["speculative_cliff"])

    def test_hash_chained_ledger_invariants_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "runs.chained.jsonl"
            e0 = LedgerEntry(
                seq=0,
                timestamp_utc="2026-11-25T13:48:00Z",
                slice_id="Cand2",
                hardware_profile="orion-p52",
                target_model="qwen36-35b-128k-dflash",
                hypothesis="AVX2 Q8_0 GQA FA D=256 + kv-offload-draft",
                kill_switch="ORION_DISABLE_CPU_FA_Q8_D256",
                verdict="KEPT",
                ab_pairs_won=3,
                ab_pairs_total=3,
                pp_delta_pct=93.7,
                tg_delta_pct=54.1,
                parity_status="BIT_EXACT",
                kld_delta=0.0,
                peak_vram_mib=3778,
                vram_cap_mib=3900,
                vm_swap_kb=0,
                unit_tests_passed="7327/7327 ON/OFF",
                notes="Audited CLEAN.",
            )
            append_entry(lp, e0)
            self.assertTrue(verify_ledger(lp)["ok"])

            # Invariant rejection: KEPT with swap > 0 must raise
            bad_swap = LedgerEntry(**{**e0.__dict__, "slice_id": "BadSwap", "vm_swap_kb": 4096})
            with self.assertRaises(ValueError):
                append_entry(lp, bad_swap)

            # Invariant rejection: forbidden em-dash must raise
            bad_dash = LedgerEntry(**{**e0.__dict__, "slice_id": "BadDash", "notes": "Forbidden \u2014 dash"})
            with self.assertRaises(ValueError):
                append_entry(lp, bad_dash)

            # Markdown export check
            md = export_ledger_markdown(lp)
            self.assertIn("Cand2", md)
            self.assertNotIn("\u2014", md)

            # Tamper detection: mutate peak_vram_mib on disk
            txt = lp.read_text(encoding="utf-8").replace("3778", "3777")
            lp.write_text(txt, encoding="utf-8")
            ver = verify_ledger(lp)
            self.assertFalse(ver["ok"])
            self.assertTrue(any("tampered" in msg for msg in ver["issues"]))

    def test_stats_gate_uncertainty_drift_and_aa_calibration(self) -> None:
        # 1. Clear Cand-2-like speedup (+15% across 3 pairs) -> STAT_WIN
        win = analyze_paired_ab([10.80, 10.85, 10.84], [12.40, 12.50, 12.48])
        self.assertEqual(win.stat_verdict, "STAT_WIN")
        self.assertGreater(win.t_ci95_low_pct, 10.0)
        self.assertFalse(win.drift_warning)
        md = ab_stats_to_markdown(win, label="Cand2")
        self.assertNotIn("\u2014", md)
        self.assertNotIn("\u2013", md)

        # 2. Cand-3A-like thermal noise around 0% -> NEUTRAL_OR_UNDERPOWERED
        noise = analyze_paired_ab([23.50, 23.40, 23.60], [23.45, 23.52, 23.56])
        self.assertEqual(noise.stat_verdict, "NEUTRAL_OR_UNDERPOWERED")
        self.assertLess(noise.t_ci95_low_pct, 0.0)
        self.assertGreater(noise.t_ci95_high_pct, 0.0)
        self.assertGreaterEqual(noise.required_pairs_for_0p5_pct, 4)

        # 3. Latency regression (lower_is_better=True -> ON higher ms is regression)
        reg = analyze_paired_ab([80.0, 80.5, 79.8], [86.5, 87.0, 86.2], higher_is_better=False)
        self.assertEqual(reg.stat_verdict, "STAT_REGRESSION")
        self.assertLess(reg.t_ci95_high_pct, 0.0)

        # 4. Thermal ramp drift detector (monotonically throttling OFF baseline)
        drifty = analyze_paired_ab([25.0, 24.3, 23.6, 22.9], [25.1, 24.35, 23.62, 22.95])
        self.assertTrue(drifty.drift_warning)
        self.assertEqual(drifty.stat_verdict, "DRIFT_CONTAMINATED")

        # 5. A/A Null-Calibration on 6 identical runs
        cal = analyze_aa_null([24.10, 24.02, 24.18, 24.08, 24.15, 24.05])
        self.assertEqual(cal.n_pairs, 3)
        self.assertIn("N=3_pairs", cal.mde95_by_pairs)
        self.assertIn("N=7_pairs", cal.mde95_by_pairs)
        self.assertGreater(cal.mde95_by_pairs["N=3_pairs"], cal.mde95_by_pairs["N=7_pairs"])

        # CLI smoke check
        self.assertEqual(cli_main(["stats", "ab", "--off", "10.8,10.9,10.8", "--on", "12.4,12.5,12.4", "--md"]), 0)
        self.assertEqual(cli_main(["stats", "aa", "--values", "24.1,24.0,24.2,24.1,24.15,24.05"]), 0)
        self.assertEqual(cli_main(["stats", "telemetry"]), 0)
        self.assertEqual(cli_main(["stats", "adapt", "--off", "10.8,10.9,10.8", "--on", "12.4,12.5,12.4"]), 0)

        # 6. Clock normalization suppresses PL1/boost clock variance
        raw_clocks = [1518.0, 1450.0, 1380.0, 1500.0]
        raw_tps = [c * 0.02 for c in raw_clocks]  # Pure clock-proportional jitter
        cn = clock_normalize(raw_tps, raw_clocks, higher_is_better=True)
        self.assertGreater(cn["raw_cv_pct"], 3.0)
        self.assertLess(cn["normalized_cv_pct"], 0.01)
        self.assertTrue(cn["throttling_detected"])

        # 7. Adaptive stopping decisions
        d_win = adaptive_stop_decision([10.8, 10.9, 10.8], [12.4, 12.5, 12.4])
        self.assertEqual(d_win["action"], "STOP_WIN")
        d_cont = adaptive_stop_decision([24.0, 23.8, 24.2], [24.3, 24.0, 24.25], target_stdrel_pct=0.2)
        self.assertEqual(d_cont["action"], "CONTINUE_NEXT_PAIR")
        d_drift = adaptive_stop_decision([25.0, 24.3, 23.6, 22.9], [25.1, 24.35, 23.62, 22.95])
        self.assertEqual(d_drift["action"], "STOP_DRIFT_REWARM")

        # 8. Live zero-load telemetry snapshot + deterministic cooldown & binary hash
        snap = sample_telemetry()
        self.assertIn("cpu_freq_avg_mhz", snap)

        temps = iter([
            {"cpu_temp_c": 98.0, "gpu_temp_c": 65.0, "cpu_freq_avg_mhz": 3100.0},
            {"cpu_temp_c": 86.0, "gpu_temp_c": 62.0, "cpu_freq_avg_mhz": 3600.0},
            {"cpu_temp_c": 78.0, "gpu_temp_c": 60.0, "cpu_freq_avg_mhz": 3900.0},
        ])
        cool = wait_for_cooldown(
            max_cpu_temp_c=80.0, max_wait_s=20.0, poll_interval_s=2.0,
            telemetry_fn=lambda: next(temps), sleep_fn=lambda _: None,
        )
        self.assertTrue(cool["cooled"])
        self.assertEqual(cool["polls"], 2)
        self.assertEqual(cool["waited_s"], 4.0)
        self.assertEqual(cool["end_cpu_temp_c"], 78.0)

        with tempfile.TemporaryDirectory() as td:
            bf = Path(td) / "dummy.bin"
            bf.write_bytes(b"orion-binary-check")
            bh = binary_sha256(bf)
            self.assertEqual(bh["size_bytes"], 18)
            self.assertEqual(len(bh["sha256"]), 64)
            self.assertEqual(cli_main(["stats", "bin-hash", str(bf)]), 0)

    def test_perf_gate_csv_diagnostics_and_live_fallback(self) -> None:
        fake_csv = "\n".join([
            "1000000000,,cycles:u,1000000,100.00,,",
            "650000000,,instructions:u,1000000,100.00,0.65,insn per cycle",
            "20000000,,cache-references:u,1000000,100.00,,",
            "4000000,,cache-misses:u,1000000,100.00,20.00,of all cache refs",
            "50000000,,branches:u,1000000,100.00,,",
            "3500000,,branch-misses:u,1000000,100.00,7.00,of all branches",
        ])
        parsed = parse_perf_stat_csv(fake_csv)
        ipc, cmiss, bmiss, diags = diagnose_counters(
            parsed, wall_time_s=1.0, involuntary_ctx_sw=50,
            cpu_min_mhz=2400.0, cpu_max_mhz=3900.0, gpu_min_mhz=1518.0, gpu_max_mhz=1518.0,
        )
        self.assertEqual(ipc, 0.65)
        self.assertEqual(cmiss, 20.0)
        self.assertEqual(bmiss, 7.0)
        joined = " ".join(diags)
        self.assertIn("LOW_IPC_MEM_BOUND", joined)
        self.assertIn("HIGH_CACHE_MISS_OR_FALSE_SHARING", joined)
        self.assertIn("HIGH_BRANCH_MISS", joined)
        self.assertIn("PL1_CPU_THERMAL_THROTTLING", joined)

        # Tiny live command (~20ms) verifying unprivileged fallback works cleanly
        rep = run_perf_gate([sys.executable, "-c", "sum(range(50000))"], prefer_perf=False, sample_interval_s=0.1)
        self.assertEqual(rep.returncode, 0)
        self.assertEqual(rep.backend, "rusage_fallback")
        self.assertGreater(rep.wall_time_s, 0.0)

    def test_doe_morris_screening_and_taguchi_l9(self) -> None:
        factors = [
            Factor("draft_n", [2, 3, 4]),
            Factor("ubatch", [256, 512, 1024]),
            Factor("dead_knob_a", [0, 1, 2]),
            Factor("dead_knob_b", [10, 20, 30]),
        ]
        # Stage 1: Morris screening must keep draft_n & ubatch and drop dead knobs
        m_plan = generate_morris_design(factors, n_trajectories=5, seed=7)
        self.assertEqual(len(m_plan), 5 * (len(factors) + 1))

        def synth_tps(p: dict[str, int]) -> float:
            # True optimum: draft_n=4, ubatch=512; dead knobs ~0 effect
            base = 20.0 + 3.0 * p["draft_n"]
            ub_bonus = {256: -1.5, 512: 4.0, 1024: 1.0}[p["ubatch"]]
            return base + ub_bonus + 0.02 * p["dead_knob_a"]

        m_resp = [synth_tps(r["params"]) for r in m_plan]
        m_res = analyze_morris(factors, m_plan, m_resp)
        self.assertIn("draft_n", m_res["keep_for_taguchi"])
        self.assertIn("ubatch", m_res["keep_for_taguchi"])
        self.assertIn("dead_knob_a", m_res["drop_negligible"])
        self.assertIn("dead_knob_b", m_res["drop_negligible"])

        # Stage 2: Taguchi L9 (9 runs instead of 81 = 9x reduction) recovers exact optimum
        t_plan = generate_taguchi_design(factors)
        self.assertEqual(t_plan["array"], "L9")
        self.assertEqual(t_plan["n_runs"], 9)
        self.assertEqual(t_plan["speedup_vs_grid"], 9.0)
        t_resp = [synth_tps(r["params"]) for r in t_plan["runs"]]
        t_res = analyze_taguchi(t_plan, t_resp, higher_is_better=True)
        self.assertEqual(t_res["recommended_optimal_params"]["draft_n"], 4)
        self.assertEqual(t_res["recommended_optimal_params"]["ubatch"], 512)

        # CLI smoke checks
        self.assertEqual(cli_main(["doe", "presets"]), 0)
        self.assertEqual(cli_main(["doe", "taguchi", "--preset", "orion-moe-spec"]), 0)

    def test_domain_bench_suites_classifier_and_distillation_format(self) -> None:
        self.assertEqual(classify_prompt_domain("```python\ndef foo(): pass\n```"), "code_edit")
        self.assertEqual(classify_prompt_domain("Erklaere Waermedrosselung und Speicherbandbreite."), "german_prose")
        self.assertEqual(classify_prompt_domain("Respond ONLY with valid JSON matching keys: tool, args."), "json_agent")
        self.assertEqual(classify_prompt_domain("Excerpt: Slice V8 uses ncols<=4."), "long_rag")

        prompts = get_prompts(["code_edit", "german_prose"])
        self.assertGreaterEqual(len(prompts), 4)
        rec = format_distillation_record(prompts[0], "qwen36-35b", "int x = 1;", prompt_tokens=50, completion_tokens=20, elapsed_s=1.0)
        self.assertEqual(rec["metrics"]["decode_tok_s"], 20.0)
        self.assertEqual(len(rec["messages"]), 3)

        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "prompts.jsonl"
            n = export_prompts_jsonl(out_p)
            self.assertEqual(n, len(get_prompts()))
            self.assertEqual(len(out_p.read_text(encoding="utf-8").splitlines()), n)

        self.assertEqual(cli_main(["domain", "list"]), 0)

    def test_wave2_manifest_and_repo_zero_dashes(self) -> None:
        root = Path(__file__).resolve().parent.parent
        wave_path = root / "waves" / "wave2_w_phase.json"
        wave = json.loads(wave_path.read_text(encoding="utf-8"))
        self.assertEqual(wave["status"], "QUEUED_WAITING_FOR_LOCK")
        slice_ids = [s["slice_id"] for s in wave["slices"]]
        self.assertEqual(slice_ids, ["W1", "W3", "W4", "W7", "W8", "W14"])

        # CLI wave show check
        self.assertEqual(cli_main(["wave", "show", str(wave_path)]), 0)

        # Verify ZERO em-dashes or en-dashes across every text file in orion-opt-lab
        for p in root.rglob("*"):
            if p.is_file() and p.suffix in (".py", ".md", ".json"):
                content = p.read_text(encoding="utf-8")
                self.assertNotIn("\u2014", content, f"Em-dash found in {p}")
                self.assertNotIn("\u2013", content, f"En-dash found in {p}")


if __name__ == "__main__":
    unittest.main()
