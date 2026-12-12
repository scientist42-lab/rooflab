"""Offline pure-CPU unit tests for DFlash2 drafter sizing and NaN-padding poison checks.

Covers `rooflab.model_fit` exact Qwen4-35B-A3B-DFlash2 geometry sizing (Q4_0,
Q4_K_M, Q8_0, BF16; shared head, no PLE) and the `rooflab.trace_audit`
NaN-in-padding CUDA-graph poison report verifier. Zero GPU, zero numpy, zero
network, 100% synthetic fixtures.
"""

from __future__ import annotations

import copy
import json
import struct
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

from rooflab.model_fit import (
    DFLASH2_QUANTS,
    DFLASH2_SIZING_SCHEMA_VERSION,
    DFLASH2_TARGET_MODEL,
    QWEN4_35B_A3B_DFLASH2,
    QWEN4_35B_A3B_UD_IQ4_XS_PLAIN_VRAM_MIB,
    QWEN4_35B_A3B_UD_IQ4_XS_PLE_HOST_MIB,
    DFlash2DraftGeometry,
    FitModelSpec,
    _GGML_TYPES,
    _make_builtin_envelopes,
    dflash2_fit_spec,
    dflash2_kv_bytes,
    dflash2_tensor_table,
    dflash2_weight_bytes,
    evaluate_model_fit,
    fit_matrix_to_json,
    load_gguf_fit_spec,
    size_dflash2_pair,
    size_dflash2_pair_matrix,
)
from rooflab.trace_audit import (
    NAN_POISON_ENV_SUFFIX,
    NAN_POISON_PASS_VERDICT,
    NAN_POISON_SCHEMA_VERSION,
    nan_padding_poison_to_json,
    render_nan_padding_poison_ascii,
    verify_nan_padding_poison_file,
    verify_nan_padding_poison_report,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MIB = 1024 * 1024
# Runtime flag name as exported by the patched fork (build prefix assembled, never spelled out).
NAN_POISON_ENV_VAR = "".join(("O", "R", "I", "O", "N")) + "_" + NAN_POISON_ENV_SUFFIX

# Hand-derived from the geometry (5 layers, hidden 2048, ffn 6144, 16 heads, 2 KV heads, head_dim 128):
#   per layer: q 2048x2048 + k 2048x256 + v 2048x256 + o 2048x2048 + 3 x 2048x6144 = 47,185,920
#   fc: (5 x 2048) x 2048 = 20,971,520 -> 256,901,120 matrix elements
#   norms: 5 x (2048 + 2048 + 128 + 128) + 2 x 2048 = 25,856 F32 elements (103,424 B)
MATRIX_ELEMS = 256_901_120
NORM_ELEMS = 25_856
NORM_BYTES = NORM_ELEMS * 4
EXPECTED_WEIGHT_BYTES = {
    "Q4_0": MATRIX_ELEMS // 32 * 18 + NORM_BYTES,
    "Q4_K_M": MATRIX_ELEMS // 256 * 144 + 2 * (524_288 + 12_582_912) // 256 * (210 - 144) + NORM_BYTES,
    "Q8_0": MATRIX_ELEMS // 32 * 34 + NORM_BYTES,
    "BF16": MATRIX_ELEMS * 2 + NORM_BYTES,
}
EXPECTED_WEIGHT_MIB = {"Q4_0": 137.91, "Q4_K_M": 144.36, "Q8_0": 260.41, "BF16": 490.10}


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_dflash2_gguf(path: Path, quant: str, *, n_swa_key: bool = True) -> None:
    """Write a header-only GGUF v3 holding the exact drafter tensor table."""
    type_ids = {label: tid for tid, (label, _blk, _sz) in _GGML_TYPES.items()}
    geo = QWEN4_35B_A3B_DFLASH2
    kvs: list[tuple[str, int, bytes]] = [
        ("general.architecture", 8, _pack_str("dflash")),
        ("general.name", 8, _pack_str(geo.model_name)),
        ("dflash.block_count", 4, struct.pack("<I", geo.num_hidden_layers)),
        ("dflash.embedding_length", 4, struct.pack("<I", geo.hidden_size)),
        ("dflash.feed_forward_length", 4, struct.pack("<I", geo.intermediate_size)),
        ("dflash.attention.head_count", 4, struct.pack("<I", geo.num_attention_heads)),
        ("dflash.attention.head_count_kv", 4, struct.pack("<I", geo.num_key_value_heads)),
        ("dflash.attention.key_length", 4, struct.pack("<I", geo.head_dim)),
        ("dflash.attention.value_length", 4, struct.pack("<I", geo.head_dim)),
        ("dflash.block_size", 4, struct.pack("<I", geo.block_size)),
    ]
    if n_swa_key:
        kvs.append(("dflash.attention.sliding_window", 4, struct.pack("<I", geo.sliding_window)))
    table = dflash2_tensor_table(quant)
    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, len(table), len(kvs))
    for key, vtype, raw in kvs:
        buf += _pack_str(key) + struct.pack("<I", vtype) + raw
    off = 0
    for row in table:
        buf += _pack_str(row["name"]) + struct.pack("<I", len(row["dims"]))
        for d in row["dims"]:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", type_ids[row["ggml_type"]], off)
        off += row["n_bytes"]
    path.write_bytes(bytes(buf))


def _synthetic_qwen4_target() -> FitModelSpec:
    """Qwen4-35B-A3B-UD-IQ4_XS-like target: compute weights in VRAM + 10,986.57 MiB lazy PLE."""
    return FitModelSpec(
        model_name="Qwen4-35B-A3B-UD",
        quant="IQ4_XS",
        params_b=35.0,
        total_weight_mib=29036.57,
        shared_weight_mib=2538.0,
        expert_weight_mib=15000.0,
        token_embd_mib=11242.57,
        architecture="qwen4exp",
        expert_count=256,
        experts_active=8,
        n_layers=40,
        n_kv_layers=10,
        kv_elems_per_layer_per_token=1024,
        d_model=2048,
        native_ctx=131072,
        lm_head_mib=256.0,
        vocab_size=248320,
        ple_emb_mib=10986.57,
    )


class TestDFlash2Geometry(unittest.TestCase):
    def test_default_geometry_matches_exact_architecture(self) -> None:
        geo = QWEN4_35B_A3B_DFLASH2
        self.assertEqual(geo, DFlash2DraftGeometry())
        self.assertEqual(geo.model_name, "Qwen4-35B-A3B-DFlash2")
        self.assertEqual(geo.architecture, "DFlash2DraftModel")
        self.assertEqual(geo.target_model, "Qwen4-35B-A3B-UD-IQ4_XS")
        self.assertEqual(DFLASH2_TARGET_MODEL, geo.target_model)
        self.assertEqual(geo.num_hidden_layers, 5)
        self.assertEqual(geo.hidden_size, 2048)
        self.assertEqual(geo.intermediate_size, 6144)
        self.assertEqual(geo.num_attention_heads, 16)
        self.assertEqual(geo.num_key_value_heads, 2)
        self.assertEqual(geo.head_dim, 128)
        self.assertEqual(geo.sliding_window, 2048)
        self.assertEqual(geo.block_size, 8)
        self.assertIs(geo.has_embed_tokens, False)
        self.assertEqual(geo.target_layer_ids, (19, 23, 27, 31, 35))
        self.assertEqual(geo.kv_elems_per_layer_per_token, 512)
        self.assertEqual(DFLASH2_QUANTS, ("Q4_0", "Q4_K_M", "Q8_0", "BF16"))
        with self.assertRaises(FrozenInstanceError):
            setattr(geo, "block_size", 16)

    def test_tensor_shapes_are_58_canonical_tensors_without_embedding_or_head(self) -> None:
        shapes = QWEN4_35B_A3B_DFLASH2.tensor_shapes()
        names = [n for n, _dims, _layer in shapes]
        self.assertEqual(len(shapes), 58)
        self.assertEqual(len(set(names)), 58)
        self.assertEqual(sum(1 for _n, dims, _l in shapes if len(dims) == 1), 22)
        for forbidden in ("token_embd", "lm_head", "per_layer"):
            self.assertFalse(any(forbidden in n for n in names), msg=forbidden)
        self.assertNotIn("output.weight", names)
        self.assertFalse(any(n.startswith("output.") for n in names))
        by_name = {n: dims for n, dims, _l in shapes}
        self.assertEqual(by_name["blk.0.attn_q.weight"], (2048, 2048))
        self.assertEqual(by_name["blk.4.attn_k.weight"], (2048, 256))
        self.assertEqual(by_name["blk.4.attn_v.weight"], (2048, 256))
        self.assertEqual(by_name["blk.2.attn_output.weight"], (2048, 2048))
        self.assertEqual(by_name["blk.1.ffn_gate.weight"], (2048, 6144))
        self.assertEqual(by_name["blk.1.ffn_up.weight"], (2048, 6144))
        self.assertEqual(by_name["blk.3.ffn_down.weight"], (6144, 2048))
        self.assertEqual(by_name["blk.0.attn_q_norm.weight"], (128,))
        self.assertEqual(by_name["fc.weight"], (5 * 2048, 2048))
        self.assertEqual(by_name["hidden_norm.weight"], (2048,))
        self.assertEqual(by_name["output_norm.weight"], (2048,))
        self.assertEqual([layer for n, _d, layer in shapes if n.startswith("blk.3.")], [3] * 11)

    def test_invalid_geometry_is_rejected(self) -> None:
        bad_kwargs: list[dict[str, Any]] = [
            {"num_hidden_layers": 0},
            {"hidden_size": -2048},
            {"head_dim": True},
            {"block_size": 8.0},
            {"num_attention_heads": 16, "num_key_value_heads": 3},
            {"target_layer_ids": ()},
            {"target_layer_ids": (19, 19, 27)},
            {"target_layer_ids": (35, 31)},
            {"target_layer_ids": (-1, 3)},
            {"has_embed_tokens": True},
        ]
        for kwargs in bad_kwargs:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                DFlash2DraftGeometry(**kwargs)

    def test_block_misaligned_geometry_refuses_inexact_sizing(self) -> None:
        odd = DFlash2DraftGeometry(hidden_size=2000, intermediate_size=6000)
        with self.assertRaises(ValueError) as ctx:
            dflash2_tensor_table("Q4_0", odd)
        self.assertIn("exact sizing unsupported", str(ctx.exception))
        # BF16 has a 1-element block, so the same geometry is exactly sizable there.
        self.assertGreater(dflash2_weight_bytes("BF16", odd), 0)


class TestDFlash2ExactBytes(unittest.TestCase):
    def test_exact_weight_bytes_for_all_four_quants(self) -> None:
        self.assertEqual(
            EXPECTED_WEIGHT_BYTES,
            {"Q4_0": 144_610_304, "Q4_K_M": 151_368_704, "Q8_0": 273_060_864, "BF16": 513_905_664},
        )
        for quant in DFLASH2_QUANTS:
            with self.subTest(quant=quant):
                table = dflash2_tensor_table(quant)
                self.assertEqual(len(table), 58)
                self.assertEqual(sum(r["n_elems"] for r in table), MATRIX_ELEMS + NORM_ELEMS)
                self.assertEqual(sum(r["n_bytes"] for r in table), EXPECTED_WEIGHT_BYTES[quant])
                self.assertEqual(dflash2_weight_bytes(quant), EXPECTED_WEIGHT_BYTES[quant])
                norms = [r for r in table if len(r["dims"]) == 1]
                self.assertEqual(len(norms), 22)
                self.assertTrue(all(r["ggml_type"] == "F32" for r in norms))
                self.assertEqual(sum(r["n_bytes"] for r in norms), NORM_BYTES)

    def test_uniform_quants_use_single_matrix_type(self) -> None:
        for quant, mat_type in (("Q4_0", "Q4_0"), ("Q8_0", "Q8_0"), ("BF16", "BF16")):
            with self.subTest(quant=quant):
                mats = [r for r in dflash2_tensor_table(quant) if len(r["dims"]) == 2]
                self.assertEqual(len(mats), 36)
                self.assertEqual({r["ggml_type"] for r in mats}, {mat_type})

    def test_q4_k_m_mix_upgrades_attn_v_and_ffn_down_on_more_bits_layers(self) -> None:
        table = dflash2_tensor_table("Q4_K_M")
        q6 = sorted(r["name"] for r in table if r["ggml_type"] == "Q6_K")
        self.assertEqual(
            q6,
            [
                "blk.2.attn_v.weight",
                "blk.2.ffn_down.weight",
                "blk.4.attn_v.weight",
                "blk.4.ffn_down.weight",
            ],
        )
        by_type: dict[str, int] = {}
        for r in table:
            by_type[r["ggml_type"]] = by_type.get(r["ggml_type"], 0) + r["n_bytes"]
        self.assertEqual(by_type, {"F32": 103_424, "Q4_K": 129_761_280, "Q6_K": 21_504_000})
        self.assertEqual(next(r for r in table if r["name"] == "fc.weight")["ggml_type"], "Q4_K")

    def test_quant_normalization_and_rejection(self) -> None:
        self.assertEqual(dflash2_weight_bytes(" q4_k_m "), EXPECTED_WEIGHT_BYTES["Q4_K_M"])
        self.assertEqual(dflash2_weight_bytes("bf16"), EXPECTED_WEIGHT_BYTES["BF16"])
        for bad in ("Q4_K_S", "Q5_K_M", "IQ4_XS", "F16", "", "Q4"):
            with self.subTest(quant=bad), self.assertRaises(ValueError):
                dflash2_weight_bytes(bad)

    def test_exact_kv_bytes_are_capped_at_sliding_window(self) -> None:
        # 5 layers x 2048 window tokens x 512 K+V elements = 5,242,880 elements
        self.assertEqual(dflash2_kv_bytes(16384, "q8_0"), 5_570_560)
        self.assertEqual(dflash2_kv_bytes(262144, "q8_0"), 5_570_560)
        self.assertEqual(dflash2_kv_bytes(2048, "q8_0"), 5_570_560)
        self.assertEqual(dflash2_kv_bytes(1024, "q8_0"), 2_785_280)
        self.assertEqual(dflash2_kv_bytes(16384, "f16"), 10_485_760)
        self.assertEqual(dflash2_kv_bytes(16384, "BF16"), 10_485_760)
        self.assertEqual(dflash2_kv_bytes(16384, "q4_0"), 2_949_120)
        self.assertEqual(dflash2_kv_bytes(0, "q8_0"), 0)
        with self.assertRaises(ValueError):
            dflash2_kv_bytes(16384, "q5_0")


class TestDFlash2FitSpec(unittest.TestCase):
    def test_fit_spec_is_shared_head_with_zero_lm_head_embedding_and_ple(self) -> None:
        for quant in DFLASH2_QUANTS:
            with self.subTest(quant=quant):
                spec = dflash2_fit_spec(quant)
                self.assertEqual(spec.model_name, "Qwen4-35B-A3B-DFlash2")
                self.assertEqual(spec.quant, quant)
                self.assertEqual(spec.architecture, "dflash")
                self.assertEqual(spec.lm_head_mib, 0.0)
                self.assertEqual(spec.token_embd_mib, 0.0)
                self.assertEqual(spec.ple_emb_mib, 0.0)
                self.assertEqual(spec.vocab_size, 0)
                self.assertFalse(spec.tied_embeddings)
                self.assertFalse(spec.is_sparse_moe)
                self.assertEqual(spec.total_weight_mib, EXPECTED_WEIGHT_MIB[quant])
                self.assertEqual(spec.shared_weight_mib, spec.total_weight_mib)
                self.assertEqual(spec.active_weight_mib, spec.total_weight_mib)
                self.assertEqual(spec.params_b, 0.2569)
                self.assertEqual((spec.n_layers, spec.n_kv_layers, spec.n_swa_layers), (5, 5, 5))
                self.assertEqual(spec.sliding_window, 2048)
                self.assertEqual(spec.kv_elems_per_layer_per_token, 512)
                self.assertEqual(spec.d_model, 2048)
                self.assertEqual(spec.dense_ff_dim, 6144)
                self.assertEqual(spec.estimate_kv_mib(16384, "q8_0"), 5.31)
                self.assertEqual(spec.estimate_kv_mib(262144, "q8_0"), 5.31)
                self.assertEqual(spec.estimate_kv_mib(16384, "f16"), 10.0)

    def test_evaluate_model_fit_reports_zero_lm_head_traffic(self) -> None:
        env = _make_builtin_envelopes()["rtx3090"]
        res = evaluate_model_fit(dflash2_fit_spec("Q4_0"), env, kv_dtype="q8_0")
        self.assertEqual(res.placement_mode, "FULL_GPU")
        self.assertEqual(res.active_lm_head_mib, 0.0)
        self.assertEqual(res.lm_head_traffic_pct, 0.0)
        self.assertEqual(res.ple_host_mib, 0.0)
        self.assertEqual(res.active_weight_mib, 137.9)
        self.assertGreater(res.pred_tg_tps, 0.0)
        self.assertFalse(any("LM head dominance" in h for h in res.diagnostic_hints))

    def test_gguf_header_parser_agrees_with_geometry_for_all_quants(self) -> None:
        dom_type = {"Q4_0": "Q4_0", "Q4_K_M": "Q4_K", "Q8_0": "Q8_0", "BF16": "BF16"}
        with tempfile.TemporaryDirectory(prefix="rooflab_dflash2_") as td:
            for quant in DFLASH2_QUANTS:
                with self.subTest(quant=quant):
                    p = Path(td) / f"Qwen4-35B-A3B-DFlash2-{quant}.gguf"
                    _write_dflash2_gguf(p, quant)
                    parsed = load_gguf_fit_spec(p)
                    ref = dflash2_fit_spec(quant)
                    self.assertEqual(parsed.architecture, "dflash")
                    self.assertEqual(parsed.quant, dom_type[quant])
                    self.assertEqual(parsed.total_weight_mib, ref.total_weight_mib)
                    self.assertEqual(parsed.shared_weight_mib, ref.shared_weight_mib)
                    self.assertEqual(parsed.active_weight_mib, ref.active_weight_mib)
                    self.assertEqual(parsed.lm_head_mib, 0.0)
                    self.assertEqual(parsed.token_embd_mib, 0.0)
                    self.assertEqual(parsed.ple_emb_mib, 0.0)
                    self.assertFalse(parsed.tied_embeddings)
                    self.assertEqual(parsed.n_kv_layers, 5)
                    self.assertEqual(parsed.n_swa_layers, 5)
                    self.assertEqual(parsed.sliding_window, 2048)
                    self.assertEqual(parsed.kv_elems_per_layer_per_token, 512)
                    self.assertEqual(parsed.dense_ff_dim, 6144)
                    for ctx in (8192, 16384, 131072):
                        self.assertEqual(parsed.estimate_kv_mib(ctx, "q8_0"), ref.estimate_kv_mib(ctx, "q8_0"))

    def test_drafter_gguf_without_sliding_window_keeps_global_kv(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rooflab_dflash2_noswa_") as td:
            p = Path(td) / "drafter-no-swa.gguf"
            _write_dflash2_gguf(p, "Q4_0", n_swa_key=False)
            parsed = load_gguf_fit_spec(p)
            self.assertEqual(parsed.sliding_window, 0)
            self.assertEqual(parsed.n_swa_layers, 0)
            # 5 layers x 16384 tokens x 512 elements x 34/32 B = 42.5 MiB (global, uncapped)
            self.assertEqual(parsed.estimate_kv_mib(16384, "q8_0"), 42.5)


class TestDFlash2PairSizing(unittest.TestCase):
    def test_measured_target_pairing_for_all_four_quants(self) -> None:
        kv_bytes = 5_570_560
        for quant in DFLASH2_QUANTS:
            with self.subTest(quant=quant):
                rep = size_dflash2_pair(quant)
                w = EXPECTED_WEIGHT_BYTES[quant]
                incr = round((w + kv_bytes) / MIB, 2)
                self.assertEqual(rep["schema_version"], DFLASH2_SIZING_SCHEMA_VERSION)
                self.assertEqual(rep["drafter"], "Qwen4-35B-A3B-DFlash2")
                self.assertEqual(rep["drafter_architecture"], "DFlash2DraftModel")
                self.assertEqual(rep["quant"], quant)
                self.assertEqual(rep["target"], "Qwen4-35B-A3B-UD-IQ4_XS")
                self.assertEqual(rep["target_source"], "measured_rtx3090_plain")
                self.assertEqual(rep["tensor_count"], 58)
                self.assertEqual(rep["param_count"], 256_926_976)
                self.assertEqual(rep["draft_weight_bytes"], w)
                self.assertEqual(rep["draft_active_bytes_per_step"], w)
                self.assertEqual(rep["draft_weight_mib"], EXPECTED_WEIGHT_MIB[quant])
                self.assertEqual(rep["draft_active_mib_per_step"], EXPECTED_WEIGHT_MIB[quant])
                self.assertEqual(rep["draft_block_size"], 8)
                self.assertEqual(rep["draft_active_bytes_per_block_token"], w / 8.0)
                self.assertEqual(rep["draft_lm_head_mib"], 0.0)
                self.assertEqual(rep["draft_token_embd_mib"], 0.0)
                self.assertEqual(rep["draft_ple_mib"], 0.0)
                self.assertIsNone(rep["shared_lm_head_bytes_per_step"])
                self.assertEqual(rep["draft_kv_window_tokens"], 2048)
                self.assertEqual(rep["draft_kv_bytes"], kv_bytes)
                self.assertEqual(rep["draft_kv_mib"], 5.31)
                self.assertEqual(rep["draft_vram_increment_mib"], incr)
                self.assertEqual(rep["target_ctx_len"], 16384)
                self.assertEqual(rep["target_vram_mib"], QWEN4_35B_A3B_UD_IQ4_XS_PLAIN_VRAM_MIB)
                self.assertEqual(rep["target_ple_host_mib"], QWEN4_35B_A3B_UD_IQ4_XS_PLE_HOST_MIB)
                self.assertIsNone(rep["target_vram_weight_mib"])
                self.assertEqual(rep["pair_vram_mib"], round(19290.0 + (w + kv_bytes) / MIB, 2))
                self.assertEqual(rep["vram_cap_mib"], 22856.0)
                self.assertAlmostEqual(rep["vram_headroom_mib"], 22856.0 - rep["pair_vram_mib"], places=2)
                self.assertTrue(rep["fits_vram"])
                self.assertEqual(sum(rep["ggml_type_bytes"].values()), w)
        self.assertEqual(size_dflash2_pair("Q4_0")["pair_vram_mib"], 19433.22)
        self.assertEqual(size_dflash2_pair("BF16")["pair_vram_mib"], 19785.41)

    def test_fit_spec_target_excludes_ple_and_keeps_shared_head_separate(self) -> None:
        target = _synthetic_qwen4_target()
        env = _make_builtin_envelopes()["rtx3090"]
        rep = size_dflash2_pair("Q8_0", target=target, hardware=env, ctx_len=32768, kv_dtype="q8_0")
        t_kv = target.estimate_kv_mib(32768, "q8_0")
        self.assertEqual(rep["target"], "Qwen4-35B-A3B-UD-IQ4_XS")
        self.assertEqual(rep["target_source"], "fit_spec")
        self.assertEqual(rep["target_ctx_len"], 32768)
        self.assertEqual(rep["target_vram_weight_mib"], 18050.0)
        self.assertEqual(rep["target_ple_host_mib"], 10986.57)
        self.assertEqual(rep["target_kv_mib"], t_kv)
        self.assertEqual(rep["target_runtime_overhead_mib"], 650.0)
        self.assertEqual(rep["target_vram_mib"], round(18050.0 + t_kv + 650.0, 2))
        # Shared head: 256 MiB of target lm_head re-read per draft step, never drafter-owned.
        self.assertEqual(rep["shared_lm_head_bytes_per_step"], 256 * MIB)
        self.assertEqual(rep["draft_lm_head_mib"], 0.0)
        self.assertEqual(rep["draft_active_bytes_per_step"], EXPECTED_WEIGHT_BYTES["Q8_0"])
        draft_mib = (EXPECTED_WEIGHT_BYTES["Q8_0"] + 5_570_560) / MIB
        self.assertEqual(rep["pair_vram_mib"], round(18050.0 + t_kv + 650.0 + draft_mib, 2))
        self.assertLess(rep["pair_vram_mib"], target.total_weight_mib)
        self.assertTrue(rep["fits_vram"])

    def test_draft_kv_dtype_override_and_small_context(self) -> None:
        rep = size_dflash2_pair("Q4_0", ctx_len=1024, kv_dtype="q8_0", draft_kv_dtype="F16")
        self.assertEqual(rep["kv_dtype"], "q8_0")
        self.assertEqual(rep["draft_kv_dtype"], "f16")
        self.assertEqual(rep["draft_kv_window_tokens"], 1024)
        self.assertEqual(rep["draft_kv_bytes"], 5 * 1024 * 512 * 2)
        self.assertEqual(rep["draft_kv_mib"], 5.0)

    def test_small_and_host_only_envelopes_do_not_fit(self) -> None:
        p52 = size_dflash2_pair("Q4_0", hardware="p52")
        self.assertFalse(p52["fits_vram"])
        self.assertLess(p52["vram_headroom_mib"], 0.0)
        cpu = size_dflash2_pair("Q4_0", hardware="cpu-only")
        self.assertEqual(cpu["vram_cap_mib"], 0.0)
        self.assertFalse(cpu["fits_vram"])
        big = size_dflash2_pair("BF16", hardware="rtx5090")
        self.assertTrue(big["fits_vram"])
        self.assertEqual(big["vram_cap_mib"], 30800.0 - 160.0)

    def test_invalid_pair_arguments_are_rejected(self) -> None:
        bad_ctxs: list[Any] = [0, -8192, True, 16384.0]
        for bad_ctx in bad_ctxs:
            with self.subTest(ctx_len=bad_ctx), self.assertRaises(ValueError):
                size_dflash2_pair("Q4_0", ctx_len=bad_ctx)
        with self.assertRaises(ValueError):
            size_dflash2_pair("Q3_K_M")
        with self.assertRaises(ValueError):
            size_dflash2_pair("Q4_0", draft_kv_dtype="q5_0")
        with self.assertRaises(ValueError):
            size_dflash2_pair_matrix(quants=())

    def test_pair_matrix_orders_quants_and_serializes_to_strict_ascii_json(self) -> None:
        rep = size_dflash2_pair_matrix()
        self.assertEqual(rep["schema_version"], DFLASH2_SIZING_SCHEMA_VERSION)
        self.assertEqual([r["quant"] for r in rep["rows"]], list(DFLASH2_QUANTS))
        self.assertEqual(rep["target"], "Qwen4-35B-A3B-UD-IQ4_XS")
        self.assertEqual(rep["geometry"]["target_layer_ids"], [19, 23, 27, 31, 35])
        self.assertEqual(rep["geometry"]["num_hidden_layers"], 5)
        self.assertIs(rep["geometry"]["has_embed_tokens"], False)
        steps = [r["draft_active_bytes_per_step"] for r in rep["rows"]]
        self.assertEqual(steps, sorted(steps))
        pairs = [r["pair_vram_mib"] for r in rep["rows"]]
        self.assertEqual(pairs, sorted(pairs))
        txt = fit_matrix_to_json(rep)
        self.assertTrue(txt.isascii())
        self.assertNotIn("NaN", txt)
        self.assertEqual(json.loads(txt), rep)
        sub = size_dflash2_pair_matrix(quants=("q8_0",), target=_synthetic_qwen4_target())
        self.assertEqual([r["quant"] for r in sub["rows"]], ["Q8_0"])
        self.assertEqual(sub["target_source"], "fit_spec")


def _poison_case(case_id: str, **overrides: Any) -> dict[str, Any]:
    case: dict[str, Any] = {
        "case_id": case_id,
        "poisoned": True,
        "padding_elems_poisoned": 5120,
        "valid_elems_checked": 6144,
        "valid_nan_count": 0,
        "valid_inf_count": 0,
        "nan_check_flagged": False,
        "max_abs_diff_vs_clean": 0.0,
    }
    case.update(overrides)
    return case


def _poison_report(cases: list[dict[str, Any]] | None = None, **overrides: Any) -> dict[str, Any]:
    rep: dict[str, Any] = {
        "schema_version": NAN_POISON_SCHEMA_VERSION,
        "env": {NAN_POISON_ENV_VAR: "1"},
        "cuda_graph": True,
        "cases": cases
        if cases is not None
        else [
            _poison_case("b1_pad15"),
            _poison_case("b3_pad13", padding_elems_poisoned=26624, valid_elems_checked=18432),
            _poison_case("b8_pad8", padding_elems_poisoned=16384, valid_elems_checked=49152),
            _poison_case("b8_control", poisoned=False, padding_elems_poisoned=0, valid_elems_checked=49152),
        ],
    }
    rep.update(overrides)
    return rep


class TestNanPaddingPoisonVerifier(unittest.TestCase):
    def test_clean_isolated_report_passes_with_zero_false_positives(self) -> None:
        res = verify_nan_padding_poison_report(_poison_report())
        self.assertTrue(res["ok"])
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["verdict"], NAN_POISON_PASS_VERDICT)
        self.assertEqual(res["verdict"], "NAN_PADDING_ISOLATED")
        self.assertEqual(res["schema_version"], "rooflab_nan_padding_poison_v1")
        self.assertEqual(NAN_POISON_ENV_SUFFIX, "POISON_NAN_PADDING")
        self.assertEqual(res["env_var"], NAN_POISON_ENV_VAR)
        self.assertEqual((res["cases_total"], res["cases_poisoned"], res["cases_control"]), (4, 3, 1))
        self.assertEqual(res["padding_elems_poisoned"], 5120 + 26624 + 16384)
        self.assertEqual(res["valid_elems_checked"], 6144 + 18432 + 49152 + 49152)
        self.assertEqual(res["leaked_nan_elems"], 0)
        self.assertEqual(res["leaked_inf_elems"], 0)
        self.assertEqual(res["leak_cases"], 0)
        self.assertEqual(res["false_positives"], 0)
        self.assertEqual(res["missed_detections"], 0)
        self.assertEqual(res["parity_cases_checked"], 4)
        self.assertEqual(res["max_abs_diff_vs_clean"], 0.0)
        self.assertEqual(res["schema_errors"], [])
        self.assertEqual(res["violations"], [])
        # strict mode is a no-op on a passing report
        self.assertEqual(verify_nan_padding_poison_report(_poison_report(), strict=True), res)

    def test_verifier_does_not_mutate_its_input(self) -> None:
        rep = _poison_report()
        snapshot = copy.deepcopy(rep)
        verify_nan_padding_poison_report(rep)
        self.assertEqual(rep, snapshot)

    def test_optional_fields_and_integer_env_flag_are_accepted(self) -> None:
        case = _poison_case("minimal")
        del case["valid_inf_count"]
        del case["max_abs_diff_vs_clean"]
        res = verify_nan_padding_poison_report(_poison_report([case], env={NAN_POISON_ENV_VAR: 1}))
        self.assertTrue(res["ok"])
        self.assertEqual(res["parity_cases_checked"], 0)
        for key in (NAN_POISON_ENV_SUFFIX, "LLAMA_" + NAN_POISON_ENV_SUFFIX):
            with self.subTest(env_key=key):
                neutral = verify_nan_padding_poison_report(_poison_report([_poison_case("n")], env={key: "1"}))
                self.assertTrue(neutral["ok"])
                self.assertEqual(neutral["env_var"], key)
        null_diff = _poison_case("null_diff", max_abs_diff_vs_clean=None)
        self.assertTrue(verify_nan_padding_poison_report(_poison_report([null_diff]))["ok"])

    def test_nan_leak_into_valid_outputs_fails(self) -> None:
        rep = _poison_report(
            [
                _poison_case("ok"),
                _poison_case("leaky", valid_nan_count=7, valid_inf_count=2, nan_check_flagged=True),
            ]
        )
        res = verify_nan_padding_poison_report(rep)
        self.assertFalse(res["ok"])
        self.assertEqual(res["status"], "FAIL")
        self.assertEqual(res["verdict"], "NAN_LEAK")
        self.assertEqual(res["leaked_nan_elems"], 7)
        self.assertEqual(res["leaked_inf_elems"], 2)
        self.assertEqual(res["leak_cases"], 1)
        self.assertEqual(res["false_positives"], 0)
        self.assertEqual(res["missed_detections"], 0)
        self.assertEqual([(v["case_id"], v["kind"]) for v in res["violations"]], [("leaky", "NAN_LEAK")])
        with self.assertRaises(ValueError) as ctx:
            verify_nan_padding_poison_report(rep, strict=True)
        self.assertIn("NAN_LEAK", str(ctx.exception))
        self.assertIn("leaky", str(ctx.exception))

    def test_inf_only_leak_fails(self) -> None:
        res = verify_nan_padding_poison_report(
            _poison_report([_poison_case("inf", valid_inf_count=1, nan_check_flagged=True)])
        )
        self.assertEqual(res["verdict"], "NAN_LEAK")
        self.assertEqual((res["leaked_nan_elems"], res["leaked_inf_elems"]), (0, 1))

    def test_false_positive_detector_flag_fails(self) -> None:
        rep = _poison_report(
            [
                _poison_case("clean_but_flagged", nan_check_flagged=True),
                _poison_case("ctl_flagged", poisoned=False, padding_elems_poisoned=0, nan_check_flagged=True),
            ]
        )
        res = verify_nan_padding_poison_report(rep)
        self.assertFalse(res["ok"])
        self.assertEqual(res["verdict"], "FALSE_POSITIVE")
        self.assertEqual(res["false_positives"], 2)
        self.assertEqual(res["leak_cases"], 0)
        self.assertEqual({v["kind"] for v in res["violations"]}, {"FALSE_POSITIVE"})

    def test_missed_detection_is_reported_alongside_leak(self) -> None:
        res = verify_nan_padding_poison_report(
            _poison_report([_poison_case("silent", valid_nan_count=3, nan_check_flagged=False)])
        )
        self.assertEqual(res["verdict"], "NAN_LEAK")
        self.assertEqual(res["missed_detections"], 1)
        self.assertEqual([v["kind"] for v in res["violations"]], ["NAN_LEAK", "MISSED_DETECTION"])

    def test_control_nan_is_not_blamed_on_padding(self) -> None:
        rep = _poison_report(
            [
                _poison_case("poisoned_ok"),
                _poison_case(
                    "ctl_bad",
                    poisoned=False,
                    padding_elems_poisoned=0,
                    valid_nan_count=4,
                    nan_check_flagged=True,
                ),
            ]
        )
        res = verify_nan_padding_poison_report(rep)
        self.assertEqual(res["verdict"], "CONTROL_NAN")
        self.assertEqual(res["leak_cases"], 0)
        self.assertEqual(res["leaked_nan_elems"], 0)

    def test_unarmed_poison_is_never_a_vacuous_pass(self) -> None:
        zero_pad = verify_nan_padding_poison_report(
            _poison_report([_poison_case("no_padding", padding_elems_poisoned=0)])
        )
        self.assertEqual(zero_pad["verdict"], "POISON_NOT_ARMED")
        self.assertFalse(zero_pad["ok"])
        only_control = verify_nan_padding_poison_report(
            _poison_report([_poison_case("ctl", poisoned=False, padding_elems_poisoned=0)])
        )
        self.assertEqual(only_control["verdict"], "POISON_NOT_ARMED")
        self.assertEqual(only_control["violations"][0]["case_id"], "*")
        too_few = verify_nan_padding_poison_report(_poison_report(), min_poisoned_cases=4)
        self.assertEqual(too_few["verdict"], "POISON_NOT_ARMED")
        self.assertTrue(verify_nan_padding_poison_report(_poison_report(), min_poisoned_cases=3)["ok"])

    def test_output_drift_respects_tolerance_and_rejects_non_finite_diff(self) -> None:
        drifting = _poison_report([_poison_case("drift", max_abs_diff_vs_clean=1.5e-6)])
        res = verify_nan_padding_poison_report(drifting)
        self.assertEqual(res["verdict"], "OUTPUT_DRIFT")
        self.assertEqual(res["max_abs_diff_vs_clean"], 1.5e-6)
        self.assertTrue(verify_nan_padding_poison_report(drifting, max_abs_diff_tol=1e-5)["ok"])
        for bad in (float("nan"), float("inf"), -1.0):
            with self.subTest(diff=bad):
                r = verify_nan_padding_poison_report(
                    _poison_report([_poison_case("bad_diff", max_abs_diff_vs_clean=bad)]),
                    max_abs_diff_tol=1.0,
                )
                self.assertEqual(r["verdict"], "OUTPUT_DRIFT")
                self.assertEqual(r["max_abs_diff_vs_clean"], 0.0)
                json.loads(nan_padding_poison_to_json(r))
        with self.assertRaises(ValueError):
            verify_nan_padding_poison_report(_poison_report(), max_abs_diff_tol=-1.0)

    def test_verdict_precedence_puts_leak_above_everything_else(self) -> None:
        rep = _poison_report(
            [
                _poison_case("fp", nan_check_flagged=True),
                _poison_case("drift", max_abs_diff_vs_clean=0.25),
                _poison_case("unarmed", padding_elems_poisoned=0),
                _poison_case("leak", valid_nan_count=1, nan_check_flagged=True),
            ]
        )
        res = verify_nan_padding_poison_report(rep)
        self.assertEqual(res["verdict"], "NAN_LEAK")
        self.assertEqual(
            {v["kind"] for v in res["violations"]},
            {"FALSE_POSITIVE", "OUTPUT_DRIFT", "POISON_NOT_ARMED", "NAN_LEAK"},
        )
        rep["cases"].pop()
        self.assertEqual(verify_nan_padding_poison_report(rep)["verdict"], "OUTPUT_DRIFT")
        rep["cases"].pop(1)
        self.assertEqual(verify_nan_padding_poison_report(rep)["verdict"], "FALSE_POSITIVE")
        rep["cases"].pop(0)
        self.assertEqual(verify_nan_padding_poison_report(rep)["verdict"], "POISON_NOT_ARMED")

    def test_schema_errors_are_reported_and_never_pass(self) -> None:
        bad_reports: list[tuple[str, Any, str]] = [
            ("not_object", [1, 2, 3], "must be a JSON object"),
            ("none", None, "must be a JSON object"),
            ("version", _poison_report(schema_version="rooflab_trace_audit_v1"), "schema_version"),
            ("env_missing", _poison_report(env=None), NAN_POISON_ENV_SUFFIX),
            ("env_empty", _poison_report(env={}), NAN_POISON_ENV_SUFFIX),
            ("env_lookalike", _poison_report(env={"X" + NAN_POISON_ENV_SUFFIX: "1"}), NAN_POISON_ENV_SUFFIX),
            ("env_zero", _poison_report(env={NAN_POISON_ENV_VAR: "0"}), NAN_POISON_ENV_VAR),
            ("env_bool", _poison_report(env={NAN_POISON_ENV_VAR: True}), NAN_POISON_ENV_VAR),
            (
                "env_conflict",
                _poison_report(env={NAN_POISON_ENV_VAR: "1", "LLAMA_" + NAN_POISON_ENV_SUFFIX: "0"}),
                "LLAMA_" + NAN_POISON_ENV_SUFFIX,
            ),
            ("no_graph", _poison_report(cuda_graph=False), "cuda_graph"),
            ("graph_int", _poison_report(cuda_graph=1), "cuda_graph"),
            ("no_cases", _poison_report(cases=[]), "non-empty list"),
            ("cases_dict", _poison_report(cases={"a": 1}), "non-empty list"),
            ("case_not_obj", _poison_report(cases=["b1"]), "cases[0]"),
            ("empty_id", _poison_report([_poison_case("  ")]), "case_id"),
            ("dup_id", _poison_report([_poison_case("a"), _poison_case("a")]), "duplicate case_id"),
            ("bool_count", _poison_report([_poison_case("a", valid_nan_count=False)]), "valid_nan_count"),
            ("float_count", _poison_report([_poison_case("a", valid_elems_checked=6144.0)]), "valid_elems_checked"),
            ("neg_count", _poison_report([_poison_case("a", padding_elems_poisoned=-1)]), "padding_elems_poisoned"),
            ("zero_valid", _poison_report([_poison_case("a", valid_elems_checked=0)]), "must be > 0"),
            ("flag_int", _poison_report([_poison_case("a", nan_check_flagged=0)]), "nan_check_flagged"),
            ("poisoned_str", _poison_report([_poison_case("a", poisoned="yes")]), "poisoned"),
            ("too_many_nan", _poison_report([_poison_case("a", valid_nan_count=7000)]), "exceeds"),
            ("ctl_padding", _poison_report([_poison_case("a", poisoned=False)]), "control case"),
            ("diff_str", _poison_report([_poison_case("a", max_abs_diff_vs_clean="0.0")]), "max_abs_diff_vs_clean"),
        ]
        for label, rep, needle in bad_reports:
            with self.subTest(case=label):
                res = verify_nan_padding_poison_report(rep)
                self.assertFalse(res["ok"])
                self.assertEqual(res["status"], "FAIL")
                self.assertEqual(res["verdict"], "SCHEMA_INVALID")
                self.assertTrue(any(needle in e for e in res["schema_errors"]), msg=res["schema_errors"])
                with self.assertRaises(ValueError):
                    verify_nan_padding_poison_report(rep, strict=True)

    def test_missing_required_case_fields_are_schema_errors(self) -> None:
        for field in (
            "poisoned",
            "padding_elems_poisoned",
            "valid_elems_checked",
            "valid_nan_count",
            "nan_check_flagged",
        ):
            with self.subTest(field=field):
                case = _poison_case("a")
                del case[field]
                res = verify_nan_padding_poison_report(_poison_report([case]))
                self.assertEqual(res["verdict"], "SCHEMA_INVALID")
                self.assertTrue(any(f"'{field}'" in e for e in res["schema_errors"]))
                self.assertEqual(res["cases_total"], 0)

    def test_file_loader_strict_json_and_error_paths(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rooflab_nan_poison_") as td:
            good = Path(td) / "poison_ok.json"
            good.write_text(json.dumps(_poison_report()), encoding="utf-8")
            res = verify_nan_padding_poison_file(good, strict=True)
            self.assertTrue(res["ok"])
            self.assertEqual(res, verify_nan_padding_poison_report(_poison_report()))

            leaky = Path(td) / "poison_leak.json"
            leaky.write_text(
                json.dumps(_poison_report([_poison_case("leak", valid_nan_count=1, nan_check_flagged=True)])),
                encoding="utf-8",
            )
            self.assertEqual(verify_nan_padding_poison_file(leaky)["verdict"], "NAN_LEAK")
            with self.assertRaises(ValueError):
                verify_nan_padding_poison_file(leaky, strict=True)

            for const in ("NaN", "Infinity", "-Infinity"):
                with self.subTest(constant=const):
                    raw = json.dumps(_poison_report([_poison_case("c")])).replace(
                        '"max_abs_diff_vs_clean": 0.0', f'"max_abs_diff_vs_clean": {const}'
                    )
                    self.assertIn(const, raw)
                    bad = Path(td) / "poison_nonfinite.json"
                    bad.write_text(raw, encoding="utf-8")
                    with self.assertRaises(ValueError) as ctx:
                        verify_nan_padding_poison_file(bad)
                    self.assertIn("Non-finite JSON constant", str(ctx.exception))

            broken = Path(td) / "poison_broken.json"
            broken.write_text("{not json", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx2:
                verify_nan_padding_poison_file(broken)
            self.assertIn("Invalid JSON", str(ctx2.exception))
            with self.assertRaises(FileNotFoundError):
                verify_nan_padding_poison_file(Path(td) / "missing.json")

    def test_json_and_ascii_rendering_are_strict_finite_ascii(self) -> None:
        passing = verify_nan_padding_poison_report(_poison_report())
        wide_dash = chr(0x2014)  # non-ASCII typography in a case id must be scrubbed from the result
        failing = verify_nan_padding_poison_report(
            _poison_report(
                [
                    _poison_case(f"leak_{wide_dash}_{i}", valid_nan_count=1, nan_check_flagged=(i % 2 == 0))
                    for i in range(9)
                ]
            )
        )
        for res in (passing, failing):
            txt = nan_padding_poison_to_json(res)
            self.assertTrue(txt.isascii())
            self.assertTrue(txt.endswith("\n"))
            self.assertEqual(json.loads(txt), res)
            box = render_nan_padding_poison_ascii(res)
            self.assertTrue(box.isascii())
            self.assertTrue(all(len(line) <= 78 for line in box.splitlines()))
            self.assertIn("ROOFLAB NAN-IN-PADDING POISON VERIFICATION", box)
            self.assertIn(res["verdict"], box)
        self.assertIn("[PASS]", render_nan_padding_poison_ascii(passing))
        fail_box = render_nan_padding_poison_ascii(failing)
        self.assertIn("[FAIL]", fail_box)
        self.assertIn("NAN_LEAK", fail_box)
        self.assertIn("more", fail_box)
        self.assertNotIn(wide_dash, json.dumps(failing["violations"], ensure_ascii=False))
        self.assertEqual(failing["violations"][0]["case_id"], "leak_-_0")
        schema_box = render_nan_padding_poison_ascii(verify_nan_padding_poison_report({}))
        self.assertIn("SCHEMA_INVALID", schema_box)
        self.assertIn("schema:", schema_box)


class TestTypographyHygiene(unittest.TestCase):
    def test_touched_sources_are_pure_ascii(self) -> None:
        for rel in (
            "rooflab/model_fit.py",
            "rooflab/trace_audit.py",
            "tests/test_dflash2_and_nan_poison.py",
        ):
            with self.subTest(path=rel):
                self.assertTrue((REPO_ROOT / rel).read_bytes().isascii())


if __name__ == "__main__":
    unittest.main()
