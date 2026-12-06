"""Exact per-layer KV cache layout regressions for hybrid-SWA, shared-KV and shortconv-hybrid GGUFs.

Covers Gemma-4-26B-A4B / MedGemma-2-26B-A4B (per-layer head_count_kv plus key_length_swa), Gemma-4-E2B and
Gemma-4-E4B / MedGemma-2-E4B (shared_kv_layers) and LFM2.5 (head dim defaults to embedding_length / head_count,
head_count_kv == 0 marks shortconv layers). Expected values follow llama.cpp: every cache-owning layer stores
n_head_kv(il) * (n_embd_head_k(il) + n_embd_head_v(il)) elements per cached token. Standard Llama / Qwen
files must keep their previous estimates bit for bit.
"""
from __future__ import annotations

import pathlib
import struct
import tempfile
import unittest

from rooflab.model_fit import REFERENCE_FIT_CATALOG, FitModelSpec, load_gguf_fit_spec

MIB = 1024.0 * 1024.0
Q8 = 1.0625  # q8_0 bytes per element
F16 = 2.0

KvItem = tuple[str, int, bytes]


def _pack_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _str(key: str, value: str) -> KvItem:
    return (key, 8, _pack_str(value))


def _u32(key: str, value: int) -> KvItem:
    return (key, 4, struct.pack("<I", value))


def _u32_arr(key: str, values: list[int]) -> KvItem:
    return (key, 9, struct.pack("<IQ", 4, len(values)) + b"".join(struct.pack("<I", v) for v in values))


def _bool_arr(key: str, values: list[bool]) -> KvItem:
    return (key, 9, struct.pack("<IQ", 7, len(values)) + b"".join(struct.pack("<?", bool(v)) for v in values))


def _load_spec(arch: str, name: str, kvs: list[KvItem]) -> FitModelSpec:
    """Write a header-only GGUF v3 file with the given metadata and parse it through the public loader."""
    all_kvs = [_str("general.architecture", arch), _str("general.name", name)] + kvs
    tensors = [("token_embd.weight", (1024, 4096), 12), ("blk.0.ffn_gate.weight", (1024, 4096), 12)]
    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, len(tensors), len(all_kvs))
    for key, vtype, raw in all_kvs:
        buf += _pack_str(key) + struct.pack("<I", vtype) + raw
    offset = 0
    for tname, dims, tid in tensors:
        buf += _pack_str(tname) + struct.pack("<I", len(dims))
        for dim in dims:
            buf += struct.pack("<Q", dim)
        buf += struct.pack("<IQ", tid, offset)
        offset += 64
    with tempfile.TemporaryDirectory(prefix="rooflab_kv_layout_") as td:
        path = pathlib.Path(td) / f"{name}.gguf"
        path.write_bytes(bytes(buf))
        return load_gguf_fit_spec(path)


def _gemma4_kvs(
    *,
    n_layers: int,
    d_model: int,
    n_head: int,
    head_count_kv: int | list[int],
    window: int,
    swa_period: int,
    shared_kv: int,
    ctx: int = 131072,
    experts: tuple[int, int] = (0, 0),
) -> list[KvItem]:
    """Attention metadata of the shipped gemma4 GGUFs (key_length 512, key_length_swa 256)."""
    arch = "gemma4"
    kvs = [
        _u32(f"{arch}.block_count", n_layers),
        _u32(f"{arch}.embedding_length", d_model),
        _u32(f"{arch}.context_length", ctx),
        _u32(f"{arch}.attention.head_count", n_head),
        _u32(f"{arch}.attention.key_length", 512),
        _u32(f"{arch}.attention.value_length", 512),
        _u32(f"{arch}.attention.key_length_swa", 256),
        _u32(f"{arch}.attention.value_length_swa", 256),
        _u32(f"{arch}.attention.sliding_window", window),
        _bool_arr(
            f"{arch}.attention.sliding_window_pattern",
            [(il % swa_period) != swa_period - 1 for il in range(n_layers)],
        ),
        _u32(f"{arch}.attention.shared_kv_layers", shared_kv),
    ]
    if isinstance(head_count_kv, list):
        kvs.append(_u32_arr(f"{arch}.attention.head_count_kv", head_count_kv))
    else:
        kvs.append(_u32(f"{arch}.attention.head_count_kv", head_count_kv))
    if experts[0] > 0:
        kvs.append(_u32(f"{arch}.expert_count", experts[0]))
        kvs.append(_u32(f"{arch}.expert_used_count", experts[1]))
    return kvs


def _lfm2_kvs(arch: str, head_count_kv: list[int], *, experts: tuple[int, int] = (0, 0)) -> list[KvItem]:
    """LFM2 family metadata: no attention.key_length, head_count_kv == 0 on shortconv layers."""
    kvs = [
        _u32(f"{arch}.block_count", len(head_count_kv)),
        _u32(f"{arch}.embedding_length", 2048),
        _u32(f"{arch}.context_length", 128000),
        _u32(f"{arch}.attention.head_count", 32),
        _u32_arr(f"{arch}.attention.head_count_kv", head_count_kv),
        _u32(f"{arch}.shortconv.l_cache", 3),
    ]
    if experts[0] > 0:
        kvs.append(_u32(f"{arch}.expert_count", experts[0]))
        kvs.append(_u32(f"{arch}.expert_used_count", experts[1]))
    return kvs


def _plain_kvs(arch: str, *, n_layers: int, d_model: int, **attn: int) -> list[KvItem]:
    kvs = [
        _u32(f"{arch}.block_count", n_layers),
        _u32(f"{arch}.embedding_length", d_model),
        _u32(f"{arch}.context_length", 131072),
    ]
    kvs.extend(_u32(f"{arch}.attention.{key}", value) for key, value in attn.items())
    return kvs


def _attn_kv_mib(spec: FitModelSpec, ctx: int, kv_dtype: str) -> float:
    """Attention K+V footprint only (v0.7 specs expose it separately from recurrent state)."""
    fn = getattr(spec, "estimate_qsa_kv_mib", None) or spec.estimate_kv_mib
    return fn(ctx, kv_dtype)


def _legacy_kv_mib(n_kv: int, n_swa: int, window: int, elems: int, ctx: int, bpe: float) -> float:
    """Single-geometry formula used before the per-layer layout fix."""
    swa_toks = min(ctx, window) if window > 0 else ctx
    tot_elems = (n_swa * swa_toks + (n_kv - n_swa) * ctx) * elems
    return round((float(tot_elems) * bpe) / MIB, 2)


def _layout(spec: FitModelSpec) -> tuple[int, int, int, int, int, int, int]:
    return (
        spec.n_kv_layers,
        spec.n_swa_layers,
        spec.sliding_window,
        spec.kv_elems_per_layer_per_token,
        spec.kv_elems_swa_per_layer_per_token,
        spec.n_kv_shared_layers,
        spec.n_swa_shared_layers,
    )


class TestExactKvLayout(unittest.TestCase):
    def _assert_kv(self, spec: FitModelSpec, ctx: int, elems: int, q8_mib: float) -> None:
        self.assertAlmostEqual(elems * Q8 / MIB, q8_mib, delta=1e-9)
        self.assertAlmostEqual(_attn_kv_mib(spec, ctx, "q8_0"), q8_mib, delta=0.006)
        self.assertAlmostEqual(_attn_kv_mib(spec, ctx, "f16"), elems * F16 / MIB, delta=0.006)
        self.assertAlmostEqual(spec.estimate_kv_mib(ctx, "q8_0"), q8_mib, delta=0.006)

    def test_gemma4_26b_and_medgemma2_26b_hybrid_swa_head_dims(self) -> None:
        """25 SWA layers hold 8 x (256 + 256), 5 global layers hold 2 x (512 + 512) elements per token."""
        for name in ("Gemma-4-26B-A4B", "MedGemma-2-26B-A4B"):
            with self.subTest(model=name):
                spec = _load_spec(
                    "gemma4",
                    name,
                    _gemma4_kvs(
                        n_layers=30,
                        d_model=2816,
                        n_head=16,
                        head_count_kv=[8, 8, 8, 8, 8, 2] * 5,
                        window=1024,
                        swa_period=6,
                        shared_kv=0,
                        ctx=262144,
                        experts=(128, 8),
                    ),
                )
                self.assertEqual(spec.n_layers, 30)
                self.assertEqual(_layout(spec), (30, 25, 1024, 2048, 4096, 0, 0))
                self._assert_kv(spec, 512, 25 * 512 * 4096 + 5 * 512 * 2048, 58.4375)
                self._assert_kv(spec, 4096, 25 * 1024 * 4096 + 5 * 4096 * 2048, 148.75)
                self._assert_kv(spec, 32768, 25 * 1024 * 4096 + 5 * 32768 * 2048, 446.25)
                self.assertAlmostEqual(_attn_kv_mib(spec, 32768, "f16"), 840.0, delta=0.006)
                self.assertEqual(spec.estimate_kv_shared_read_mib(32768, "q8_0"), 0.0)
                # Pre-fix estimate: max(head_count_kv) x full head dim on all 30 layers = 3.52x over-count
                legacy = _legacy_kv_mib(30, 25, 1024, 8 * (512 + 512), 32768, Q8)
                self.assertEqual(legacy, 1572.5)
                self.assertAlmostEqual(legacy / _attn_kv_mib(spec, 32768, "q8_0"), 3.524, delta=0.001)

    def test_gemma4_e2b_shared_kv_and_swa_layer_counts(self) -> None:
        """35 layers, 4:1 SWA pattern, last 20 layers reuse the cache of layers 13 (SWA) / 14 (global)."""
        spec = _load_spec(
            "gemma4",
            "Gemma-4-E2B",
            _gemma4_kvs(n_layers=35, d_model=1536, n_head=8, head_count_kv=1, window=512, swa_period=5, shared_kv=20),
        )
        self.assertEqual(spec.n_layers, 35)
        self.assertEqual(_layout(spec), (15, 12, 512, 1024, 512, 20, 16))
        self.assertEqual(spec.n_swa_layers + spec.n_swa_shared_layers, 28)  # SWA layers in the whole stack
        self._assert_kv(spec, 256, 12 * 256 * 512 + 3 * 256 * 1024, 2.390625)
        self._assert_kv(spec, 4096, 12 * 512 * 512 + 3 * 4096 * 1024, 15.9375)
        self._assert_kv(spec, 32768, 12 * 512 * 512 + 3 * 32768 * 1024, 105.1875)
        self.assertAlmostEqual(_attn_kv_mib(spec, 32768, "f16"), 198.0, delta=0.006)
        # Shared layers add read traffic only: 16 SWA + 4 global reads of the two source caches
        shared_q8 = (16 * 512 * 512 + 4 * 32768 * 1024) * Q8 / MIB
        self.assertAlmostEqual(shared_q8, 140.25, delta=1e-9)
        self.assertAlmostEqual(spec.estimate_kv_shared_read_mib(32768, "q8_0"), 140.25, delta=0.006)
        if hasattr(spec, "estimate_kv_state_traffic_mib"):
            self.assertAlmostEqual(spec.estimate_kv_state_traffic_mib(32768, "q8_0"), 105.1875 + 140.25, delta=0.02)

    def test_gemma4_e4b_and_medgemma2_e4b_shared_kv_and_swa_layer_counts(self) -> None:
        """42 layers, 5:1 SWA pattern, last 18 layers reuse the cache of layers 22 (SWA) / 23 (global)."""
        for name in ("Gemma-4-E4B", "MedGemma-2-E4B"):
            with self.subTest(model=name):
                spec = _load_spec(
                    "gemma4",
                    name,
                    _gemma4_kvs(
                        n_layers=42, d_model=2560, n_head=8, head_count_kv=2, window=512, swa_period=6, shared_kv=18
                    ),
                )
                self.assertEqual(spec.n_layers, 42)
                self.assertEqual(_layout(spec), (24, 20, 512, 2048, 1024, 18, 15))
                self.assertEqual(spec.n_swa_layers + spec.n_swa_shared_layers, 35)
                self._assert_kv(spec, 256, 20 * 256 * 1024 + 4 * 256 * 2048, 7.4375)
                self._assert_kv(spec, 4096, 20 * 512 * 1024 + 4 * 4096 * 2048, 44.625)
                self._assert_kv(spec, 32768, 20 * 512 * 1024 + 4 * 32768 * 2048, 282.625)
                self.assertAlmostEqual(_attn_kv_mib(spec, 32768, "f16"), 532.0, delta=0.006)
                shared_q8 = (15 * 512 * 1024 + 3 * 32768 * 2048) * Q8 / MIB
                self.assertAlmostEqual(shared_q8, 211.96875, delta=1e-9)
                self.assertAlmostEqual(spec.estimate_kv_shared_read_mib(32768, "q8_0"), shared_q8, delta=0.006)
                if hasattr(spec, "estimate_kv_state_traffic_mib"):
                    self.assertAlmostEqual(
                        spec.estimate_kv_state_traffic_mib(32768, "q8_0"), 282.625 + shared_q8, delta=0.02
                    )

    def test_lfm25_1_2b_head_dim_and_attention_layer_count(self) -> None:
        """16 blocks, 6 attention layers, head dim 2048 / 32 = 64 (no attention.key_length in the file)."""
        hkv = [0, 0, 8, 0, 0, 8, 0, 0, 8, 0, 8, 0, 8, 0, 8, 0]
        spec = _load_spec("lfm2", "LFM2.5-1.2B", _lfm2_kvs("lfm2", hkv))
        self.assertEqual(spec.n_layers, 16)
        self.assertEqual(_layout(spec), (6, 0, 0, 8 * (64 + 64), 0, 0, 0))
        if hasattr(spec, "n_recurrent_layers"):
            self.assertEqual(spec.n_recurrent_layers, 10)
        self.assertAlmostEqual(_attn_kv_mib(spec, 2048, "q8_0"), 12.75, delta=0.006)
        self.assertAlmostEqual(_attn_kv_mib(spec, 32768, "q8_0"), 204.0, delta=0.006)
        self.assertAlmostEqual(_attn_kv_mib(spec, 32768, "f16"), 384.0, delta=0.006)
        # Pre-fix head dim fallback of 128 doubled every attention layer
        self.assertEqual(_legacy_kv_mib(6, 0, 0, 8 * (128 + 128), 32768, Q8), 408.0)

    def test_lfm25_24b_a2b_head_dim_and_attention_layer_count(self) -> None:
        """40 blocks, 10 attention layers (every 4th block), same 64-wide heads."""
        spec = _load_spec("lfm2moe", "LFM2.5-24B-A2B", _lfm2_kvs("lfm2moe", [0, 0, 8, 0] * 10, experts=(64, 4)))
        self.assertEqual(spec.n_layers, 40)
        self.assertEqual(_layout(spec), (10, 0, 0, 1024, 0, 0, 0))
        if hasattr(spec, "n_recurrent_layers"):
            self.assertEqual(spec.n_recurrent_layers, 30)
        self.assertAlmostEqual(_attn_kv_mib(spec, 4096, "q8_0"), 42.5, delta=0.006)
        self.assertAlmostEqual(_attn_kv_mib(spec, 32768, "q8_0"), 340.0, delta=0.006)
        legacy = _legacy_kv_mib(10, 0, 0, 8 * (128 + 128), 32768, Q8)
        self.assertEqual(legacy, 680.0)
        self.assertAlmostEqual(legacy / _attn_kv_mib(spec, 32768, "q8_0"), 2.0, delta=1e-9)

    def test_standard_llama_and_qwen_estimates_are_unchanged(self) -> None:
        """Files without per-layer KV metadata must reproduce the single-geometry estimate exactly."""
        cases = [
            # (arch, kvs, n_kv, n_swa, kv_elems)
            ("llama", _plain_kvs("llama", n_layers=32, d_model=4096, head_count=32, head_count_kv=8), 32, 0, 2048),
            (
                "qwen3",
                _plain_kvs(
                    "qwen3", n_layers=36, d_model=2560, head_count=32, head_count_kv=8, key_length=128, value_length=128
                ),
                36,
                0,
                2048,
            ),
            (
                "qwen35",
                _plain_kvs(
                    "qwen35", n_layers=32, d_model=2560, head_count=16, head_count_kv=4, key_length=256, value_length=256
                ),
                8,
                0,
                2048,
            ),
            ("llama", _plain_kvs("llama", n_layers=32, d_model=4096, head_count_kv=8), 32, 0, 2048),
            (
                "gemma3",
                _plain_kvs(
                    "gemma3",
                    n_layers=36,
                    d_model=2560,
                    head_count=8,
                    head_count_kv=4,
                    key_length=256,
                    value_length=256,
                    sliding_window=1024,
                ),
                36,
                30,
                2048,
            ),
        ]
        for idx, (arch, kvs, n_kv, n_swa, elems) in enumerate(cases):
            with self.subTest(case=idx, arch=arch):
                spec = _load_spec(arch, f"Standard-{arch}-{idx}", kvs)
                window = 1024 if n_swa else 0
                self.assertEqual(_layout(spec), (n_kv, n_swa, window, elems, 0, 0, 0))
                for ctx in (2048, 32768):
                    for dtype, bpe in (("q8_0", Q8), ("f16", F16)):
                        self.assertEqual(
                            _attn_kv_mib(spec, ctx, dtype), _legacy_kv_mib(n_kv, n_swa, window, elems, ctx, bpe)
                        )
                self.assertEqual(spec.estimate_kv_shared_read_mib(32768, "q8_0"), 0.0)
        llama = _load_spec("llama", "Llama-3.1-8B", cases[0][1])
        self.assertEqual(_attn_kv_mib(llama, 4096, "q8_0"), 272.0)
        self.assertEqual(_attn_kv_mib(llama, 32768, "q8_0"), 2176.0)

    def test_missing_key_length_uses_embedding_length_over_head_count(self) -> None:
        """llama.cpp default: n_embd_head = n_embd / n_head (576 / 9 = 64), not a fixed 128."""
        spec = _load_spec(
            "llama", "Small-Dense-64d", _plain_kvs("llama", n_layers=30, d_model=576, head_count=9, head_count_kv=3)
        )
        self.assertEqual(_layout(spec), (30, 0, 0, 3 * (64 + 64), 0, 0, 0))

    def test_spec_defaults_reproduce_single_geometry_formula(self) -> None:
        """New FitModelSpec fields default to 0, so hand-built and catalog specs keep their numbers."""
        spec = FitModelSpec(
            model_name="Legacy-SWA",
            quant="Q4_K_M",
            params_b=1.0,
            total_weight_mib=100.0,
            shared_weight_mib=100.0,
            n_layers=30,
            n_kv_layers=30,
            n_swa_layers=25,
            sliding_window=1024,
            kv_elems_per_layer_per_token=1024,
        )
        self.assertEqual(spec.kv_elems_swa_per_layer_per_token, 0)
        self.assertEqual(spec.estimate_kv_mib(32768, "q8_0"), 196.56)
        self.assertEqual(spec.estimate_kv_shared_read_mib(32768, "q8_0"), 0.0)
        checked = 0
        for cat in REFERENCE_FIT_CATALOG:
            if cat.kv_elems_swa_per_layer_per_token or cat.n_kv_shared_layers:
                continue
            for ctx in (2048, 32768):
                for dtype, bpe in (("q8_0", Q8), ("f16", F16)):
                    self.assertEqual(
                        _attn_kv_mib(cat, ctx, dtype),
                        _legacy_kv_mib(
                            cat.n_kv_layers,
                            cat.n_swa_layers,
                            cat.sliding_window,
                            cat.kv_elems_per_layer_per_token,
                            ctx,
                            bpe,
                        ),
                    )
            checked += 1
        self.assertGreaterEqual(checked, 10)

    def test_reference_catalog_gemma4_entries_match_gguf_layout(self) -> None:
        by_name = dict((cat.model_name, cat) for cat in REFERENCE_FIT_CATALOG)
        self.assertEqual(_layout(by_name["Gemma-4-E2B"]), (15, 12, 512, 1024, 512, 20, 16))
        self.assertAlmostEqual(_attn_kv_mib(by_name["Gemma-4-E2B"], 32768, "q8_0"), 105.1875, delta=0.006)
        self.assertEqual(_layout(by_name["Gemma-4-26B-A4B"]), (30, 25, 1024, 2048, 4096, 0, 0))
        self.assertAlmostEqual(_attn_kv_mib(by_name["Gemma-4-26B-A4B"], 32768, "q8_0"), 446.25, delta=0.006)


if __name__ == "__main__":
    unittest.main()
