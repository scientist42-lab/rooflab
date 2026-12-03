"""Unit tests for rooflab (synthetic GGUFs, zero GPU/disk contention)."""

from __future__ import annotations

import importlib.util
import json
import os
import random
import struct
import sys
import tempfile
import unittest
from pathlib import Path

HAS_NUMPY = importlib.util.find_spec("numpy") is not None

from rooflab.cli import main as cli_main
from rooflab.doe_tuner import (
    Factor,
    analyze_morris,
    analyze_taguchi,
    generate_morris_design,
    generate_taguchi_design,
)
from rooflab.domain_bench import (
    classify_prompt_domain,
    export_prompts_jsonl,
    format_distillation_record,
    get_prompts,
)
from rooflab.ledger import (
    LedgerEntry,
    append_entry,
    export_ledger_markdown,
    verify_ledger,
)
from rooflab.perf_gate import diagnose_counters, parse_perf_stat_csv, run_perf_gate
from rooflab.roofline_probe import (
    BUILTIN_PROFILES,
    detect_host_hardware,
    predict_roofline,
)
from rooflab.stats_gate import (
    ab_stats_to_markdown,
    adaptive_stop_decision,
    analyze_aa_null,
    analyze_paired_ab,
    binary_sha256,
    clock_normalize,
    sample_telemetry,
    wait_for_cooldown,
)
from rooflab.wsp_inspect import (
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
    """Create a valid minimal GGUF v3 file in temp storage for deterministic tests (pure stdlib)."""
    rng = random.Random(42)

    # Build tensors
    tensors_spec: list[tuple[str, list[int], int, bytes]] = []

    # 1. Low-rank F16 attention matrix with narrow exponent range (compressible F16)
    u = [[rng.gauss(0.0, 0.05) for _ in range(4)] for _ in range(64)]
    v = [[rng.gauss(0.0, 0.05) for _ in range(64)] for _ in range(4)]
    f16_vals = [
        sum(u[r][k] * v[k][c] for k in range(4))
        for r in range(64)
        for c in range(64)
    ]
    f16_bytes = struct.pack(f"<{len(f16_vals)}e", *f16_vals)
    tensors_spec.append(("blk.0.attn_q.weight", [64, 64], 1, f16_bytes))

    # 1b. BF16 matrix (DFloat11 / ZipNN 8-bit exponent lossless regime: ~30%+ savings)
    bf16_u16 = [
        (struct.unpack("<I", struct.pack("<f", rng.gauss(0.0, 0.05)))[0] >> 16) & 0xFFFF
        for _ in range(64 * 64)
    ]
    bf16_bytes = struct.pack(f"<{len(bf16_u16)}H", *bf16_u16)
    tensors_spec.append(("blk.0.attn_v.weight", [64, 64], 30, bf16_bytes))

    # 2. F32 MoE router with deliberate norm skew + near-duplicate experts
    router = [[rng.gauss(0.0, 0.1) for _ in range(64)] for _ in range(16)]
    router[0] = [x * 5.0 for x in router[0]]  # Strong norm skew
    router[1] = [x * 0.99 + 1e-4 for x in router[2]]  # High cosine similarity
    router_flat = [x for row in router for x in row]
    tensors_spec.append(
        ("blk.0.ffn_gate_inp.weight", [64, 16], 0, struct.pack(f"<{len(router_flat)}f", *router_flat))
    )

    # 3. High-entropy Q4_K weight block (16 blocks x 144 bytes = 4096 elems)
    q4k_raw = bytes(rng.randrange(0, 256) for _ in range(16 * 144))
    tensors_spec.append(("blk.0.ffn_down_exps.weight", [256, 16], 12, q4k_raw))

    # 4. Q8_0 tensor with injected extreme outliers (32 blocks x 34 bytes = 1024 elems)
    q8_blocks = bytearray()
    for blk_i in range(32):
        scale = struct.pack("<e", 1.0 if blk_i == 0 else 0.01)
        qs = [rng.randint(-20, 19) for _ in range(32)]
        if blk_i == 0:
            qs[0] = 127
        q8_blocks.extend(scale)
        q8_blocks.extend(struct.pack("<32b", *qs))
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
    @unittest.skipUnless(HAS_NUMPY, "optional forensics extra (numpy) not installed")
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
        from unittest import mock

        # Lightweight detect-only check with mocked GPU subprocess (never touches live GPU under load)
        with mock.patch("rooflab.roofline_probe.shutil.which", return_value=None):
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

        # CLI smoke check (mock telemetry to keep unit tests 100% isolated from live GPU load)
        from unittest import mock

        fake_tel = {
            "cpu_freq_avg_mhz": 3600.0,
            "cpu_freq_min_mhz": 3500.0,
            "cpu_freq_max_mhz": 3700.0,
            "cpu_temp_c": 58.0,
            "rapl_energy_uj": None,
            "gpu_clock_sm_mhz": 1518.0,
            "gpu_clock_mem_mhz": 3004.0,
            "gpu_temp_c": 52.0,
            "gpu_power_w": 18.0,
            "gpu_vram_used_mib": 1200.0,
        }
        self.assertEqual(cli_main(["stats", "ab", "--off", "10.8,10.9,10.8", "--on", "12.4,12.5,12.4", "--md"]), 0)
        self.assertEqual(cli_main(["stats", "aa", "--values", "24.1,24.0,24.2,24.1,24.15,24.05"]), 0)
        with mock.patch("rooflab.cli.sample_telemetry", return_value=fake_tel):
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

        # 8. Deterministic telemetry snapshot (mocked nvidia-smi) + cooldown & binary hash
        with mock.patch("rooflab.stats_gate.shutil.which", return_value=None):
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

        # Tiny live command (~20ms) verifying unprivileged fallback works cleanly (mocked telemetry)
        from unittest import mock

        fake_tel = {"gpu_vram_used_mib": 1200.0, "cpu_freq_avg_mhz": 3600.0, "cpu_temp_c": 58.0}
        with mock.patch("rooflab.perf_gate.sample_telemetry", return_value=fake_tel):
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
        def synth_tps(p: dict[str, int]) -> float:
            # True optimum: draft_n=4, ubatch=512; dead knobs ~0 effect
            base = 20.0 + 3.0 * p["draft_n"]
            ub_bonus = {256: -1.5, 512: 4.0, 1024: 1.0}[p["ubatch"]]
            return base + ub_bonus + 0.02 * p["dead_knob_a"]

        # Stage 1: Morris screening (optional numpy extra) keeps draft_n & ubatch and drops dead knobs
        if HAS_NUMPY:
            m_plan = generate_morris_design(factors, n_trajectories=5, seed=7)
            self.assertEqual(len(m_plan), 5 * (len(factors) + 1))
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

    def test_sharded_backend_ops_and_oneshot_gate(self) -> None:
        from rooflab.test_runner import (
            partition_ops_balanced,
            run_oneshot_gate,
            run_sharded_backend_ops,
        )

        # 1) Balanced LPT partitioning puts heavy ops into separate shards
        ops = ["ADD", "MUL", "MUL_MAT", "MUL_MAT_ID", "FLASH_ATTN_EXT", "CPY", "ABS", "EXP", "RMS_NORM"]
        shards = partition_ops_balanced(ops, n_shards=3)
        self.assertEqual(len(shards), 3)
        heavy = {"MUL_MAT", "MUL_MAT_ID", "FLASH_ATTN_EXT"}
        for s in shards:
            self.assertEqual(len(heavy.intersection(s)), 1)

        if os.name == "nt":
            # Subprocess execution of POSIX #!/usr/bin/env python3 mock binaries is POSIX-only.
            return

        # 2) Mock test-backend-ops verifying crash isolation across parallel CPU shards
        with tempfile.TemporaryDirectory() as td:
            mock_bin = Path(td) / "mock_test_ops.py"
            mock_bin.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "if '--list-ops' in sys.argv:\n"
                "    print('GGML operations:')\n"
                "    for op in ['MUL_MAT', 'FLASH_ATTN_EXT', 'ADD', 'SITU', 'MOE_REDUCE', 'EXP']:\n"
                "        print('  ' + op)\n"
                "    raise SystemExit(0)\n"
                "ops_arg = sys.argv[sys.argv.index('-o') + 1] if '-o' in sys.argv else ''\n"
                "ops = [x for x in ops_arg.split(',') if x]\n"
                "if 'SITU' in ops and '--fail-situ' in sys.argv:\n"
                "    print('SITU failed', file=sys.stderr)\n"
                "    raise SystemExit(134)\n"
                "print(f'Backend CPU: {len(ops)*10}/{len(ops)*10} tests passed')\n",
                encoding="utf-8",
            )
            mock_bin.chmod(0o755)

            rep_native = run_sharded_backend_ops(mock_bin, backend="CPU", workers=6)
            self.assertTrue(rep_native.all_passed)
            self.assertEqual(rep_native.mode, "native")
            self.assertEqual(rep_native.workers, 6)

            rep_ok = run_sharded_backend_ops(mock_bin, backend="CPU", workers=3, mode="shard")
            self.assertTrue(rep_ok.all_passed)
            self.assertEqual(rep_ok.tests_passed, 60)
            self.assertEqual(rep_ok.tests_total, 60)
            self.assertEqual(rep_ok.workers, 3)

            # Crash in one shard MUST NOT cancel passing shards
            rep_fail = run_sharded_backend_ops(mock_bin, backend="CPU", workers=3, mode="shard", extra_args=["--fail-situ"])
            self.assertFalse(rep_fail.all_passed)
            self.assertEqual(len(rep_fail.failed_shards), 1)
            self.assertGreater(rep_fail.tests_passed, 0)

            # GPU backend MUST stay single-worker serial
            rep_gpu = run_sharded_backend_ops(mock_bin, backend="CUDA0", workers=6, ops_override=["ADD", "MUL_MAT"])
            self.assertEqual(rep_gpu.workers, 1)
            self.assertEqual(rep_gpu.mode, "native")

            # 3) One-shot gate: alternating kill-switch + parity + Student-t 95 pct CI (mocked telemetry)
            from unittest import mock

            bench_py = Path(td) / "mock_bench.py"
            bench_py.write_text(
                "import os\n"
                "off = os.environ.get('ORION_DISABLE_TEST', '0') == '1'\n"
                "val = 20.00 if off else 23.40\n"
                "print('OUTPUT: The quick brown fox 42')\n"
                "print(f'eval time = 100.0 ms ( {val:.2f} tokens per second)')\n",
                encoding="utf-8",
            )
            fake_tel = {"gpu_vram_used_mib": 1200.0, "cpu_freq_avg_mhz": 3600.0, "cpu_temp_c": 58.0}
            with mock.patch("rooflab.test_runner.sample_telemetry", return_value=fake_tel):
                g_ok = run_oneshot_gate(
                    label="MockSlice",
                    cmd_off=[sys.executable, str(bench_py)],
                    cmd_on=[sys.executable, str(bench_py)],
                    kill_switch="ORION_DISABLE_TEST",
                    binary_path=mock_bin,
                    pairs=3,
                    check_parity=True,
                    parity_regex=r"OUTPUT: ([^\n]+)",
                    vram_cap_mib=99999.0,
                    cooldown=False,
                )
            self.assertTrue(g_ok["gate_passed"])
            self.assertTrue(g_ok["parity_exact"])
            self.assertEqual(g_ok["pair_order"], ["OFF/ON", "ON/OFF", "OFF/ON"])
            self.assertEqual(g_ok["stats"]["stat_verdict"], "STAT_WIN")
            self.assertGreater(g_ok["stats"]["mean_delta_pct"], 15.0)
            self.assertIsNotNone(g_ok["binary_provenance"])

            # Parity mismatch MUST fail gate even on big speedup
            bad_py = Path(td) / "mock_bad_parity.py"
            bad_py.write_text(
                "import os\n"
                "off = os.environ.get('ORION_DISABLE_TEST', '0') == '1'\n"
                "print('OUTPUT: good' if off else 'OUTPUT: corrupted')\n"
                "print('25.00 tok/s' if not off else '20.00 tok/s')\n",
                encoding="utf-8",
            )
            with mock.patch("rooflab.test_runner.sample_telemetry", return_value=fake_tel):
                g_bad = run_oneshot_gate(
                    label="BadParity",
                    cmd_off=[sys.executable, str(bad_py)],
                    cmd_on=[sys.executable, str(bad_py)],
                    kill_switch="ORION_DISABLE_TEST",
                    pairs=3,
                    check_parity=True,
                    parity_regex=r"OUTPUT: ([^\n]+)",
                    vram_cap_mib=99999.0,
                    cooldown=False,
                )
            self.assertFalse(g_bad["gate_passed"])
            self.assertIn("PARITY_MISMATCH", g_bad["failure_reasons"])

    def test_cuda_microbench_evolve_and_patch_exporter(self) -> None:
        from rooflab.cuda_microbench import compute_occupancy, export_nvbench_lite_header, parse_ptxas_output
        from rooflab.evolve import (
            EvolutionCandidate,
            archive_summary,
            init_archive,
            record_candidate,
            select_diverse_parents,
        )
        from rooflab.patch_exporter import export_sanitized_patches

        # 1) Multi-arch occupancy & ptxas parser
        occ61_56 = compute_occupancy(regs_per_thread=56, smem_bytes=4480, threads_per_block=128, arch="sm_61")
        self.assertEqual(occ61_56["occupancy_pct"], 56.2)
        occ61_64 = compute_occupancy(regs_per_thread=64, smem_bytes=4480, threads_per_block=128, arch="sm_61")
        self.assertEqual(occ61_64["occupancy_pct"], 50.0)
        occ86 = compute_occupancy(regs_per_thread=64, smem_bytes=8192, threads_per_block=128, arch="sm_86")
        self.assertGreater(occ86["occupancy_pct"], 40.0)

        fake_ptxas = (
            "ptxas info    : Compiling entry function 'flash_attn_ext_vec_d512' for 'sm_61'\n"
            "ptxas info    : Function properties for flash_attn_ext_vec_d512\n"
            "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
            "ptxas info    : Used 64 registers, 4480 bytes smem, 400 bytes cmem[0]\n"
        )
        parsed = parse_ptxas_output(fake_ptxas, threads_per_block=128, arch="sm_61")
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["regs"], 64)
        self.assertEqual(parsed[0]["spill_total"], 0)
        self.assertEqual(parsed[0]["occupancy_pct"], 50.0)

        with tempfile.TemporaryDirectory() as td:
            hdr = export_nvbench_lite_header(Path(td) / "orion_nvbench_lite.cuh")
            self.assertTrue(hdr.exists())
            hdr_txt = hdr.read_text(encoding="utf-8")
            self.assertIn("cudaDevAttrL2CacheSize", hdr_txt)
            self.assertIn("run_cold_kernel", hdr_txt)

            # 2) MAP-Elites evolution archive + 5-stage anti-cheat rejection
            arch_p = Path(td) / "archive.jsonl"
            init_archive(arch_p, slice_id="W3_D512", arch="sm_61", baseline_bw_gbs=40.0)
            all5 = {s: True for s in ("ptx_gate", "smoke", "edge_sweep", "parity_kld", "l2_cold_bench")}

            r1 = record_candidate(
                arch_p,
                EvolutionCandidate(
                    cand_id="v1", slice_id="W3_D512", parent_id="root", timestamp_utc="2026-11-25T23:00:00Z",
                    arch="sm_61", shape_regime="d512_q8", mutation_summary="warp-part ncols=4",
                    regs_per_thread=56, spill_bytes=0, occupancy_pct=50.0, eff_bw_gbs=68.5, speedup_pct=18.2,
                    stages_passed=all5,
                ),
            )
            self.assertTrue(r1["promoted_to_elite"])

            # Cheating candidate missing edge_sweep OR having spill bytes MUST be rejected
            r_bad = record_candidate(
                arch_p,
                EvolutionCandidate(
                    cand_id="v_cheat", slice_id="W3_D512", parent_id="v1", timestamp_utc="2026-11-25T23:01:00Z",
                    arch="sm_61", shape_regime="d512_q8", mutation_summary="unverified shortcut",
                    regs_per_thread=40, spill_bytes=16, occupancy_pct=75.0, eff_bw_gbs=80.0, speedup_pct=50.0,
                    stages_passed=all5,
                ),
            )
            self.assertFalse(r_bad["all_stages_passed"])
            self.assertFalse(r_bad["promoted_to_elite"])

            # Distinct MAP-Elites cell (lower regs, higher occ) enters archive alongside v1
            r2 = record_candidate(
                arch_p,
                EvolutionCandidate(
                    cand_id="v2", slice_id="W3_D512", parent_id="v1", timestamp_utc="2026-11-25T23:02:00Z",
                    arch="sm_61", shape_regime="d512_q8", mutation_summary="ncols=2 high occ",
                    regs_per_thread=44, spill_bytes=0, occupancy_pct=75.0, eff_bw_gbs=65.0, speedup_pct=14.0,
                    stages_passed=all5,
                ),
            )
            self.assertTrue(r2["promoted_to_elite"])
            summ = archive_summary(arch_p)
            self.assertEqual(summ["elite_cells"], 2)
            self.assertEqual(summ["rejected_anti_cheat"], 1)
            self.assertEqual(len(select_diverse_parents(arch_p, k=2)), 2)

            # 3) Sanitized patch exporter on temporary synthetic git repo
            import subprocess

            repo = Path(td) / "mock_llama"
            (repo / "ggml/src/ggml-cuda").mkdir(parents=True)
            (repo / "ggml/src/ggml-cuda/fattn-vec.cuh").write_text("// base\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "test"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.email", "scientist42-lab@users.noreply.github.com"], check=True)
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)
            fake_home = "/" + "home/" + "alice"
            (repo / "ggml/src/ggml-cuda/fattn-vec.cuh").write_text(
                f"// {fake_home}/ai-stack/inference/llama.cpp ORION_DISABLE_W3_FATTN_VEC_D512\n",
                encoding="utf-8",
            )
            # Also verify untracked new files are exported cleanly without mutating git index
            (repo / "src").mkdir(parents=True, exist_ok=True)
            (repo / "src/llama-moe-cache-policy.h").write_text(
                f"// {fake_home}/ai-stack ORION_DISABLE_W4_MOE_ADMISSION_GUARD\n",
                encoding="utf-8",
            )
            p_out = Path(td) / "patches_out"
            exp = export_sanitized_patches(repo, p_out)
            self.assertEqual(
                exp["kill_switches"],
                ["ORION_DISABLE_W3_FATTN_VEC_D512", "ORION_DISABLE_W4_MOE_ADMISSION_GUARD"],
            )
            patch_txt = (p_out / "01_cuda_kernels.patch").read_text(encoding="utf-8")
            self.assertNotIn(fake_home, patch_txt)
            self.assertIn("./llama.cpp", patch_txt)
            moe_patch_txt = (p_out / "04_memory_moe_context.patch").read_text(encoding="utf-8")
            self.assertIn("diff --git a/src/llama-moe-cache-policy.h b/src/llama-moe-cache-policy.h", moe_patch_txt)
            self.assertIn("ORION_DISABLE_W4_MOE_ADMISSION_GUARD", moe_patch_txt)
            self.assertNotIn(fake_home, moe_patch_txt)
            st = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "-uall"], capture_output=True, text=True, check=True)
            self.assertIn("?? src/llama-moe-cache-policy.h", st.stdout)
            self.assertTrue((p_out / "MANIFEST.md").exists())

    def test_auto_plan_dense_moe_longctx_parallel_and_drafters(self) -> None:
        from rooflab.auto_plan import (
            build_auto_plan,
            plan_to_ini,
            plan_to_markdown,
            write_sidecar_plan,
        )

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)

            # 1. Small dense GGUF -> 100% GPU with lossless native F16/F16 KV on Orion
            dense_p = tdp / "small-e2b-qat.gguf"
            _write_synthetic_gguf(dense_p, mode="gemma4")
            kvs_dense = [
                ("general.architecture", GGUF_TYPE_STRING, _pack_string("gemma4")),
                ("general.name", GGUF_TYPE_STRING, _pack_string("Dense-2B-Test")),
                ("general.alignment", GGUF_TYPE_UINT32, struct.pack("<I", 32)),
                ("gemma4.block_count", GGUF_TYPE_UINT32, struct.pack("<I", 18)),
                ("gemma4.context_length", GGUF_TYPE_UINT32, struct.pack("<I", 131072)),
                ("gemma4.embedding_length", GGUF_TYPE_UINT32, struct.pack("<I", 1536)),
                ("gemma4.attention.head_count", GGUF_TYPE_UINT32, struct.pack("<I", 8)),
                ("gemma4.attention.head_count_kv", GGUF_TYPE_UINT32, struct.pack("<I", 1)),
                ("gemma4.attention.key_length", GGUF_TYPE_UINT32, struct.pack("<I", 256)),
                ("gemma4.attention.sliding_window", GGUF_TYPE_UINT32, struct.pack("<I", 512)),
            ]
            raw_q4 = bytes(144 * 64)
            hdr = bytearray(GGUF_MAGIC + struct.pack("<IQQ", 3, 1, len(kvs_dense)))
            for k, vt, pay in kvs_dense:
                hdr.extend(_pack_string(k) + struct.pack("<I", vt) + pay)
            hdr.extend(_pack_string("blk.0.attn_k.weight") + struct.pack("<IQQIQ", 2, 256, 64, 12, 0))
            if len(hdr) % 32:
                hdr.extend(b"\x00" * (32 - len(hdr) % 32))
            dense_p.write_bytes(bytes(hdr) + raw_q4)

            # Synthetic MTP drafter
            mtp_p = tdp / "mtp-gemma-4-E2B-Q4_0.gguf"
            kvs_mtp = [
                ("general.architecture", GGUF_TYPE_STRING, _pack_string("gemma4")),
                ("general.name", GGUF_TYPE_STRING, _pack_string("MTP-E2B")),
                ("general.alignment", GGUF_TYPE_UINT32, struct.pack("<I", 32)),
            ]
            hdr_m = bytearray(GGUF_MAGIC + struct.pack("<IQQ", 3, 1, len(kvs_mtp)))
            for k, vt, pay in kvs_mtp:
                hdr_m.extend(_pack_string(k) + struct.pack("<I", vt) + pay)
            hdr_m.extend(_pack_string("mtp.0.weight") + struct.pack("<IQQIQ", 2, 32, 32, 2, 0))
            if len(hdr_m) % 32:
                hdr_m.extend(b"\x00" * (32 - len(hdr_m) % 32))
            mtp_p.write_bytes(bytes(hdr_m) + bytes(18 * 32))

            p_dense = build_auto_plan(dense_p, profile="orion-p52", draft_path=mtp_p, vram_headroom_mib=150)
            self.assertEqual(p_dense.placement_strategy, "FULL_GPU_RESIDENT")
            self.assertEqual(p_dense.kv_cache_type, "f16")
            self.assertEqual(p_dense.llama_ini_params["spec-type"], "ngram-suffix,draft-mtp")
            self.assertEqual(p_dense.llama_ini_params["threads"], 6)
            self.assertEqual(p_dense.llama_ini_params["threads-batch"], 6)
            self.assertTrue(p_dense.safety_proof["fits_vram_cap"])
            self.assertTrue(p_dense.safety_proof["lossless_kv"])

            # 2. Multi-slot SoT plan (--parallel 3) enables kv-unified & cont-batching
            p_sot = build_auto_plan(dense_p, profile="orion-p52", parallel=3, ctx_size=32768)
            self.assertEqual(p_sot.llama_ini_params["parallel"], 3)
            self.assertEqual(p_sot.llama_ini_params["kv-unified"], "true")
            self.assertEqual(p_sot.llama_ini_params["cont-batching"], "true")

            # 3. Synthetic huge MoE (metadata declares 16 GiB expert tensor without writing 16 GiB)
            moe_p = tdp / "qwen36-35b-test.gguf"
            kvs_moe = [
                ("general.architecture", GGUF_TYPE_STRING, _pack_string("qwen35moe")),
                ("general.name", GGUF_TYPE_STRING, _pack_string("Qwen36-35B-Synthetic")),
                ("general.alignment", GGUF_TYPE_UINT32, struct.pack("<I", 32)),
                ("qwen35moe.block_count", GGUF_TYPE_UINT32, struct.pack("<I", 40)),
                ("qwen35moe.context_length", GGUF_TYPE_UINT32, struct.pack("<I", 131072)),
                ("qwen35moe.embedding_length", GGUF_TYPE_UINT32, struct.pack("<I", 2048)),
                ("qwen35moe.attention.head_count", GGUF_TYPE_UINT32, struct.pack("<I", 16)),
                ("qwen35moe.attention.head_count_kv", GGUF_TYPE_UINT32, struct.pack("<I", 2)),
                ("qwen35moe.attention.key_length", GGUF_TYPE_UINT32, struct.pack("<I", 256)),
                ("qwen35moe.expert_count", GGUF_TYPE_UINT32, struct.pack("<I", 256)),
                ("qwen35moe.expert_used_count", GGUF_TYPE_UINT32, struct.pack("<I", 8)),
                ("qwen35moe.ssm.conv_kernel", GGUF_TYPE_UINT32, struct.pack("<I", 4)),
            ]
            t_specs = []
            off = 0
            for li in range(10):
                t_specs.append((f"blk.{li}.attn_k.weight", [256, 512], 12, off))
                off += 512 * 144
            t_specs.append(("blk.0.attn_q.weight", [256, 15000000], 12, off))
            off += 15000000 * 144
            t_specs.append(("blk.0.ffn_down_exps.weight", [256, 100000000], 12, off))
            hdr_moe = bytearray(GGUF_MAGIC + struct.pack("<IQQ", 3, len(t_specs), len(kvs_moe)))
            for k, vt, pay in kvs_moe:
                hdr_moe.extend(_pack_string(k) + struct.pack("<I", vt) + pay)
            for tname, tdims, tid, toff in t_specs:
                hdr_moe.extend(_pack_string(tname) + struct.pack("<I", len(tdims)))
                for d in tdims:
                    hdr_moe.extend(struct.pack("<Q", d))
                hdr_moe.extend(struct.pack("<IQ", tid, toff))
            if len(hdr_moe) % 32:
                hdr_moe.extend(b"\x00" * (32 - len(hdr_moe) % 32))
            moe_p.write_bytes(bytes(hdr_moe) + b"\x00" * 4096)

            p_moe_orion = build_auto_plan(moe_p, profile="orion-p52", ctx_size=16384)
            self.assertEqual(p_moe_orion.placement_strategy, "HYBRID_GPU_ATTENTION_CPU_MOE")
            self.assertEqual(p_moe_orion.llama_ini_params["override-tensor"], r"\.ffn_.*_exps=CPU")
            self.assertGreater(p_moe_orion.llama_ini_params["moe-cache-mib"], 500)
            self.assertEqual(p_moe_orion.llama_ini_params["threads"], 6)
            self.assertEqual(p_moe_orion.llama_ini_params["threads-batch"], 12)
            self.assertTrue(p_moe_orion.safety_proof["fits_vram_cap"])

            p_moe_128k = build_auto_plan(moe_p, profile="orion-p52", ctx_size=131072)
            self.assertEqual(p_moe_128k.kv_location, "ddr4")
            self.assertEqual(p_moe_128k.llama_ini_params.get("kv-offload"), "false")
            self.assertTrue(p_moe_128k.safety_proof["fits_vram_cap"])

            p_moe_3090 = build_auto_plan(moe_p, profile="rtx-3090", ctx_size=32768)
            p_moe_strix = build_auto_plan(moe_p, profile="strix-halo-128g", ctx_size=32768)
            self.assertEqual(p_moe_3090.placement_strategy, "FULL_GPU_RESIDENT")
            self.assertEqual(p_moe_strix.placement_strategy, "FULL_UMA_GPU_RESIDENT")

            sidecar = write_sidecar_plan(p_moe_orion)
            self.assertTrue(sidecar.exists())
            self.assertTrue(sidecar.name.endswith(".orionplan.json"))
            ini_txt = plan_to_ini(p_moe_orion)
            md_txt = plan_to_markdown(p_moe_orion)
            for txt in (ini_txt, md_txt, sidecar.read_text(encoding="utf-8")):
                self.assertNotIn("\u2014", txt)
                self.assertNotIn("\u2013", txt)

            out_json = tdp / "explicit.orionplan.json"
            rc = cli_main(["auto-plan", str(moe_p), "--profile", "orion-p52", "--ctx", "16384", "--out", str(out_json), "--quiet"])
            self.assertEqual(rc, 0)
            self.assertTrue(out_json.exists())

    def test_wave2_manifest_and_repo_zero_dashes(self) -> None:
        root = Path(__file__).resolve().parent.parent
        wave_path = root / "waves" / "wave2_w_phase.json"
        wave = json.loads(wave_path.read_text(encoding="utf-8"))
        self.assertIn(wave["status"], ("QUEUED_WAITING_FOR_LOCK", "COMPLETED_P52_VERIFIED", "COMPLETED"))
        slice_ids = [s["slice_id"] for s in wave["slices"]]
        self.assertEqual(slice_ids, ["W1", "W3", "W4", "W7", "W8", "W14"])

        # CLI wave show check
        self.assertEqual(cli_main(["wave", "show", str(wave_path)]), 0)

        # Verify ZERO em-dashes or en-dashes across every text file in rooflab
        skip_dirs = {".git", ".venv", "venv", "build", "dist", "__pycache__", ".pytest_cache"}
        for p in root.rglob("*"):
            rel_parts = p.relative_to(root).parts
            if any(part in skip_dirs for part in rel_parts):
                continue
            if p.is_file() and p.suffix in (".py", ".md", ".json"):
                content = p.read_text(encoding="utf-8")
                self.assertNotIn("\u2014", content, f"Em-dash found in {p}")
                self.assertNotIn("\u2013", content, f"En-dash found in {p}")


if __name__ == "__main__":
    unittest.main()
