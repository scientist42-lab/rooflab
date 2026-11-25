"""Weight-Space-READ GGUF Forensic Analyzer.

Inspects GGUF v2/v3 model files read-only via mmap without loading weights into VRAM.
Computes:
  1. Architecture metadata and kernel pitfall flags (DKQ=512, softcap, SWA/ISWA,
     MoE expert fan-out, SSM/GDN rollback, looped/rel-bias constraints).
  2. Lossless information-theoretic bounds (byte Shannon entropy, zlib ratio,
     F16/BF16 exponent-mantissa split entropy, Q4_0/Q8_0/Q4_K block entropy).
  3. Weight-space structural diagnostics on bounded slices (outlier ratio, >6 sigma
     fraction, kurtosis, sampled SVD effective rank, MoE router norm skew and
     pairwise expert cosine similarity).
"""

from __future__ import annotations

import json
import math
import mmap
import os
import re
import struct
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

GGUF_MAGIC = b"GGUF"

# GGML metadata value types (GGUF v2/v3 spec)
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

_SCALAR_FMT: dict[int, tuple[str, int]] = {
    GGUF_TYPE_UINT8: ("<B", 1),
    GGUF_TYPE_INT8: ("<b", 1),
    GGUF_TYPE_UINT16: ("<H", 2),
    GGUF_TYPE_INT16: ("<h", 2),
    GGUF_TYPE_UINT32: ("<I", 4),
    GGUF_TYPE_INT32: ("<i", 4),
    GGUF_TYPE_FLOAT32: ("<f", 4),
    GGUF_TYPE_BOOL: ("<?", 1),
    GGUF_TYPE_UINT64: ("<Q", 8),
    GGUF_TYPE_INT64: ("<q", 8),
    GGUF_TYPE_FLOAT64: ("<d", 8),
}

# GGML tensor type table: type_id -> (name, block_size, type_size_bytes)
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
}


@dataclass
class TensorInfo:
    name: str
    dims: list[int]
    ggml_type_id: int
    ggml_type: str
    offset: int
    n_elements: int
    n_bytes: int


@dataclass
class EntropyMetrics:
    sample_bytes: int
    byte_entropy_bits: float
    byte_entropy_ratio: float
    zlib_ratio: float
    structured_ideal_ratio: float
    estimated_lossless_savings_pct: float
    verdict: str
    detail: dict[str, float] = field(default_factory=dict)


@dataclass
class StructureMetrics:
    sampled_elements: int
    abs_max: float
    rms: float
    outlier_ratio_max_over_rms: float
    frac_gt_6sigma: float
    excess_kurtosis: float
    quant_sensitivity: str
    svd_effective_rank: float | None = None
    svd_rank95_ratio: float | None = None
    svd_shape: list[int] | None = None
    router_norm_cv: float | None = None
    router_mean_abs_cos: float | None = None
    router_max_abs_cos: float | None = None


@dataclass
class TensorAudit:
    name: str
    ggml_type: str
    dims: list[int]
    n_bytes: int
    entropy: EntropyMetrics
    structure: StructureMetrics | None = None


@dataclass
class PitfallFlag:
    severity: str  # INFO, WARN, OPPORTUNITY
    code: str
    summary: str
    hardware_relevance: str


@dataclass
class ModelInspectionReport:
    path: str
    file_size_bytes: int
    gguf_version: int
    architecture: str
    model_name: str
    tensor_count: int
    total_tensor_bytes: int
    dtype_breakdown_bytes: dict[str, int]
    arch_summary: dict[str, Any]
    moe_fanout: dict[str, float]
    pitfalls: list[PitfallFlag]
    lossless_summary: dict[str, Any]
    tensor_audits: list[TensorAudit]


def _read_exact(f: BinaryIO, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"Unexpected EOF while reading {n} bytes (got {len(buf)})")
    return buf


def _read_string(f: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", _read_exact(f, 8))
    raw = _read_exact(f, length)
    return raw.decode("utf-8", errors="replace")


def _read_kv_value(f: BinaryIO, vtype: int, max_array_store: int = 32) -> Any:
    if vtype in _SCALAR_FMT:
        fmt, size = _SCALAR_FMT[vtype]
        return struct.unpack(fmt, _read_exact(f, size))[0]
    if vtype == GGUF_TYPE_STRING:
        return _read_string(f)
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
        if elem_type in _SCALAR_FMT:
            fmt, size = _SCALAR_FMT[elem_type]
            if count <= max_array_store:
                raw = _read_exact(f, count * size)
                return list(struct.unpack("<" + fmt[1] * count, raw))
            # Skip large numeric arrays without allocating megabytes
            f.seek(count * size, os.SEEK_CUR)
            return {"_array_skipped": True, "elem_type": elem_type, "count": count}
        if elem_type == GGUF_TYPE_STRING:
            items: list[str] = []
            for i in range(count):
                (slen,) = struct.unpack("<Q", _read_exact(f, 8))
                if i < max_array_store:
                    items.append(_read_exact(f, slen).decode("utf-8", errors="replace"))
                else:
                    f.seek(slen, os.SEEK_CUR)
            if count > max_array_store:
                return {"_array_skipped": True, "elem_type": "string", "count": count, "head": items[:8]}
            return items
        items_any = []
        for i in range(count):
            val = _read_kv_value(f, elem_type, max_array_store=max_array_store)
            if i < max_array_store:
                items_any.append(val)
        return items_any
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def compute_tensor_nbytes(dims: list[int], ggml_type_id: int) -> tuple[int, int]:
    n_elements = 1
    for d in dims:
        n_elements *= d
    if ggml_type_id not in GGML_TYPES:
        return n_elements, 0
    _, block_size, type_size = GGML_TYPES[ggml_type_id]
    n_blocks = (n_elements + block_size - 1) // block_size
    return n_elements, n_blocks * type_size


def parse_gguf_header(path: str | Path) -> tuple[int, dict[str, Any], list[TensorInfo], int]:
    """Parse GGUF v2/v3 header, metadata, tensor directory, and data_offset."""
    p = Path(path)
    with p.open("rb") as f:
        magic = _read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file (magic={magic!r})")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(f, 20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version: {version}")

        metadata: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_string(f)
            (vtype,) = struct.unpack("<I", _read_exact(f, 4))
            metadata[key] = _read_kv_value(f, vtype)

        tensors: list[TensorInfo] = []
        for _ in range(tensor_count):
            name = _read_string(f)
            (n_dims,) = struct.unpack("<I", _read_exact(f, 4))
            dims = list(struct.unpack("<" + "Q" * n_dims, _read_exact(f, 8 * n_dims)))
            ggml_type_id, offset = struct.unpack("<IQ", _read_exact(f, 12))
            type_name = GGML_TYPES.get(ggml_type_id, (f"UNKNOWN_{ggml_type_id}", 1, 0))[0]
            n_elements, n_bytes = compute_tensor_nbytes(dims, ggml_type_id)
            tensors.append(
                TensorInfo(
                    name=name,
                    dims=dims,
                    ggml_type_id=ggml_type_id,
                    ggml_type=type_name,
                    offset=offset,
                    n_elements=n_elements,
                    n_bytes=n_bytes,
                )
            )

        alignment = int(metadata.get("general.alignment", 32))
        pos = f.tell()
        rem = pos % alignment
        data_offset = pos if rem == 0 else pos + (alignment - rem)
        return version, metadata, tensors, data_offset


def shannon_entropy_bits(arr: np.ndarray, alphabet_size: int = 256) -> float:
    """Compute empirical Shannon entropy in bits per symbol."""
    if arr.size == 0:
        return 0.0
    counts = np.bincount(arr.ravel(), minlength=alphabet_size)
    probs = counts[counts > 0].astype(np.float64) / float(arr.size)
    return float(-np.sum(probs * np.log2(probs)))


def analyze_slice_entropy(raw: bytes, ggml_type: str) -> EntropyMetrics:
    """Estimate lossless entropy bounds for raw tensor bytes and structured fields."""
    n = len(raw)
    if n == 0:
        return EntropyMetrics(0, 0.0, 0.0, 1.0, 1.0, 0.0, "EMPTY")

    u8 = np.frombuffer(raw, dtype=np.uint8)
    byte_h = shannon_entropy_bits(u8, 256)
    byte_ratio = byte_h / 8.0
    zlib_ratio = len(zlib.compress(raw, level=6)) / float(n)

    detail: dict[str, float] = {}
    structured_ratio = byte_ratio

    if ggml_type in ("F16", "BF16") and n >= 2:
        even_n = (n // 2) * 2
        u16 = np.frombuffer(raw[:even_n], dtype=np.uint16)
        if ggml_type == "F16":
            # IEEE 754 binary16: 1 sign, 5 exp, 10 mantissa
            exp = ((u16 >> 10) & 0x1F).astype(np.uint8)
            sign_exp = ((u16 >> 10) & 0x3F).astype(np.uint8)
            mant_hi = ((u16 >> 8) & 0x03).astype(np.uint8)
            mant_lo = (u16 & 0xFF).astype(np.uint8)
            exp_h = shannon_entropy_bits(exp, 32)
            sign_exp_h = shannon_entropy_bits(sign_exp, 64)
            mant_lo_h = shannon_entropy_bits(mant_lo, 256)
            mant_hi_h = shannon_entropy_bits(mant_hi, 4)
            ideal_bits = sign_exp_h + mant_hi_h + mant_lo_h
            structured_ratio = min(byte_ratio, ideal_bits / 16.0)
            detail = {
                "exp_5b_H": round(exp_h, 3),
                "sign_exp_6b_H": round(sign_exp_h, 3),
                "mant_lo_8b_H": round(mant_lo_h, 3),
                "ideal_bits_per_f16": round(ideal_bits, 3),
            }
        else:
            # BF16: 1 sign, 8 exp, 7 mantissa
            hi = ((u16 >> 8) & 0xFF).astype(np.uint8)
            lo = (u16 & 0xFF).astype(np.uint8)
            hi_h = shannon_entropy_bits(hi, 256)
            lo_h = shannon_entropy_bits(lo, 256)
            structured_ratio = min(byte_ratio, (hi_h + lo_h) / 16.0)
            detail = {
                "hi_byte_H": round(hi_h, 3),
                "lo_byte_H": round(lo_h, 3),
                "ideal_bits_per_bf16": round(hi_h + lo_h, 3),
            }
    elif ggml_type == "Q4_0" and n >= 18:
        n_blk = n // 18
        blocks = u8[: n_blk * 18].reshape(n_blk, 18)
        sc_lo_h = shannon_entropy_bits(blocks[:, 0], 256)
        sc_hi_h = shannon_entropy_bits(blocks[:, 1], 256)
        qs = blocks[:, 2:]
        nib_lo = (qs & 0x0F).ravel()
        nib_hi = ((qs >> 4) & 0x0F).ravel()
        nibs = np.concatenate([nib_lo, nib_hi])
        nib_h = shannon_entropy_bits(nibs, 16)
        ideal_bits_per_blk = sc_lo_h + sc_hi_h + 32.0 * nib_h
        structured_ratio = min(byte_ratio, ideal_bits_per_blk / (18.0 * 8.0))
        detail = {
            "scale_bits_H": round(sc_lo_h + sc_hi_h, 3),
            "nibble_4b_H": round(nib_h, 3),
        }
    elif ggml_type == "Q8_0" and n >= 34:
        n_blk = n // 34
        blocks = u8[: n_blk * 34].reshape(n_blk, 34)
        sc_lo_h = shannon_entropy_bits(blocks[:, 0], 256)
        sc_hi_h = shannon_entropy_bits(blocks[:, 1], 256)
        qs_h = shannon_entropy_bits(blocks[:, 2:], 256)
        ideal_bits_per_blk = sc_lo_h + sc_hi_h + 32.0 * qs_h
        structured_ratio = min(byte_ratio, ideal_bits_per_blk / (34.0 * 8.0))
        detail = {
            "scale_bits_H": round(sc_lo_h + sc_hi_h, 3),
            "qs_8b_H": round(qs_h, 3),
        }
    elif ggml_type == "Q4_K" and n >= 144:
        n_blk = n // 144
        blocks = u8[: n_blk * 144].reshape(n_blk, 144)
        hdr_h = shannon_entropy_bits(blocks[:, :16], 256)
        qs = blocks[:, 16:]
        nibs = np.concatenate([(qs & 0x0F).ravel(), ((qs >> 4) & 0x0F).ravel()])
        nib_h = shannon_entropy_bits(nibs, 16)
        ideal_bits_per_blk = 16.0 * hdr_h + 256.0 * nib_h
        structured_ratio = min(byte_ratio, ideal_bits_per_blk / (144.0 * 8.0))
        detail = {
            "header_byte_H": round(hdr_h, 3),
            "nibble_4b_H": round(nib_h, 3),
        }

    savings_pct = max(0.0, (1.0 - structured_ratio) * 100.0)
    if savings_pct >= 14.0:
        verdict = "HIGH_LOSSLESS_GAIN"
    elif savings_pct >= 6.0:
        verdict = "MODERATE_GAIN"
    else:
        verdict = "SHANNON_SATURATED"

    return EntropyMetrics(
        sample_bytes=n,
        byte_entropy_bits=round(byte_h, 4),
        byte_entropy_ratio=round(byte_ratio, 4),
        zlib_ratio=round(zlib_ratio, 4),
        structured_ideal_ratio=round(structured_ratio, 4),
        estimated_lossless_savings_pct=round(savings_pct, 2),
        verdict=verdict,
        detail=detail,
    )


def dequantize_slice(raw: bytes, ggml_type: str) -> np.ndarray | None:
    """Dequantize a bounded byte slice into FP32 for structural weight-space diagnostics."""
    n = len(raw)
    if n == 0:
        return None
    if ggml_type == "F32":
        m = (n // 4) * 4
        return np.frombuffer(raw[:m], dtype=np.float32).copy()
    if ggml_type == "F16":
        m = (n // 2) * 2
        return np.frombuffer(raw[:m], dtype=np.float16).astype(np.float32)
    if ggml_type == "BF16":
        m = (n // 2) * 2
        u16 = np.frombuffer(raw[:m], dtype=np.uint16).astype(np.uint32)
        return (u16 << 16).view(np.float32)
    if ggml_type == "Q8_0" and n >= 34:
        n_blk = n // 34
        buf = np.frombuffer(raw[: n_blk * 34], dtype=np.uint8).reshape(n_blk, 34)
        scales = buf[:, :2].copy().view(np.float16).astype(np.float32)
        qs = buf[:, 2:].copy().view(np.int8).astype(np.float32)
        return (qs * scales).ravel()
    if ggml_type == "Q4_0" and n >= 18:
        n_blk = n // 18
        buf = np.frombuffer(raw[: n_blk * 18], dtype=np.uint8).reshape(n_blk, 18)
        scales = buf[:, :2].copy().view(np.float16).astype(np.float32)
        qs = buf[:, 2:]
        lo = (qs & 0x0F).astype(np.int16) - 8
        hi = ((qs >> 4) & 0x0F).astype(np.int16) - 8
        vals = np.concatenate([lo, hi], axis=1).astype(np.float32)
        return (vals * scales).ravel()
    return None


def analyze_weight_structure(
    vals: np.ndarray,
    dims: list[int],
    tensor_name: str,
    max_svd_rows: int = 96,
    max_svd_cols: int = 192,
) -> StructureMetrics | None:
    """Compute outlier sensitivity, sampled SVD effective rank, and router skew."""
    finite = vals[np.isfinite(vals)]
    if finite.size < 16:
        return None

    abs_vals = np.abs(finite)
    abs_max = float(np.max(abs_vals))
    rms = float(np.sqrt(np.mean(finite.astype(np.float64) ** 2)))
    std = float(np.std(finite.astype(np.float64)))
    mean = float(np.mean(finite.astype(np.float64)))

    outlier_ratio = abs_max / rms if rms > 1e-12 else 0.0
    frac_6sig = float(np.mean(np.abs(finite - mean) > 6.0 * std)) if std > 1e-12 else 0.0
    if std > 1e-12:
        centered = (finite.astype(np.float64) - mean) / std
        kurt = float(np.mean(centered ** 4) - 3.0)
    else:
        kurt = 0.0

    if outlier_ratio >= 12.0 or frac_6sig >= 0.002 or kurt >= 15.0:
        sens = "HIGH_OUTLIER_SENSITIVE"
    elif outlier_ratio >= 7.0 or kurt >= 5.0:
        sens = "MODERATE_OUTLIER"
    else:
        sens = "WELL_BEHAVED"

    svd_eff_rank: float | None = None
    svd_rank95_ratio: float | None = None
    svd_shape: list[int] | None = None
    router_norm_cv: float | None = None
    router_mean_cos: float | None = None
    router_max_cos: float | None = None

    # Reconstruct 2D matrix slice when dimensions permit
    if len(dims) >= 2 and dims[0] >= 8 and dims[1] >= 8:
        cols = int(dims[0])
        avail_rows = finite.size // cols
        if avail_rows >= 8:
            r = min(avail_rows, max_svd_rows)
            c = min(cols, max_svd_cols)
            mat = finite[: r * cols].reshape(r, cols)[:, :c].astype(np.float64)
            s = np.linalg.svd(mat, compute_uv=False)
            s2 = s ** 2
            tot = float(np.sum(s2))
            if tot > 1e-18:
                p = s2 / tot
                p_nz = p[p > 1e-15]
                eff = float(math.exp(-float(np.sum(p_nz * np.log(p_nz)))))
                cum = np.cumsum(p)
                r95 = int(np.searchsorted(cum, 0.95)) + 1
                svd_eff_rank = round(eff, 2)
                svd_rank95_ratio = round(r95 / float(min(r, c)), 4)
                svd_shape = [r, c]

            # Router forensics on MoE gating tensors (rows = experts, cols = hidden)
            if re.search(r"(ffn_gate_inp|router)", tensor_name) and avail_rows >= 4:
                n_exp = min(avail_rows, int(dims[1]))
                rmat = finite[: n_exp * cols].reshape(n_exp, cols).astype(np.float64)
                norms = np.linalg.norm(rmat, axis=1)
                mean_norm = float(np.mean(norms))
                if mean_norm > 1e-12:
                    router_norm_cv = round(float(np.std(norms) / mean_norm), 4)
                valid = norms > 1e-12
                if int(np.sum(valid)) >= 2:
                    normed = rmat[valid] / norms[valid, None]
                    sim = np.abs(normed @ normed.T)
                    tri = sim[np.triu_indices(sim.shape[0], k=1)]
                    if tri.size > 0:
                        router_mean_cos = round(float(np.mean(tri)), 4)
                        router_max_cos = round(float(np.max(tri)), 4)

    return StructureMetrics(
        sampled_elements=int(finite.size),
        abs_max=round(abs_max, 5),
        rms=round(rms, 5),
        outlier_ratio_max_over_rms=round(outlier_ratio, 3),
        frac_gt_6sigma=round(frac_6sig, 6),
        excess_kurtosis=round(kurt, 3),
        quant_sensitivity=sens,
        svd_effective_rank=svd_eff_rank,
        svd_rank95_ratio=svd_rank95_ratio,
        svd_shape=svd_shape,
        router_norm_cv=router_norm_cv,
        router_mean_abs_cos=router_mean_cos,
        router_max_abs_cos=router_max_cos,
    )


def expected_unique_experts(n_experts: int, k_active: int, batch_k: int) -> float:
    """Expected unique experts activated across batch_k independent decode tokens."""
    if n_experts <= 0 or k_active <= 0:
        return 0.0
    p_not_picked = max(0.0, 1.0 - (k_active / float(n_experts)))
    return float(n_experts * (1.0 - (p_not_picked ** batch_k)))


def _select_representative_tensors(tensors: list[TensorInfo], max_tensors: int) -> list[TensorInfo]:
    """Select high-signal tensors across roles and dtypes (router, lm_head, attn, ffn, experts)."""
    if len(tensors) <= max_tensors:
        return list(tensors)

    selected: list[TensorInfo] = []
    seen: set[str] = set()

    def add(t: TensorInfo) -> None:
        if t.name not in seen and len(selected) < max_tensors:
            selected.append(t)
            seen.add(t.name)

    # 1. Always include output/embed and router tensors first
    for pat in (r"^output\.weight$", r"^token_embd\.weight$", r"ffn_gate_inp", r"router"):
        for t in tensors:
            if re.search(pat, t.name):
                add(t)
                if len(selected) >= max_tensors // 2 and pat in (r"ffn_gate_inp", r"router"):
                    break

    # 2. Ensure at least one representative of each distinct dtype
    by_dtype: dict[str, list[TensorInfo]] = {}
    for t in tensors:
        by_dtype.setdefault(t.ggml_type, []).append(t)
    for dt_list in by_dtype.values():
        largest = max(dt_list, key=lambda x: x.n_bytes)
        add(largest)

    # 3. Fill remaining slots with largest tensors across layers
    for t in sorted(tensors, key=lambda x: x.n_bytes, reverse=True):
        add(t)
        if len(selected) >= max_tensors:
            break

    return selected


def detect_architecture_pitfalls(
    arch: str,
    arch_summary: dict[str, Any],
    dtype_breakdown: dict[str, int],
    total_bytes: int,
    tensors: list[TensorInfo],
) -> list[PitfallFlag]:
    """Flag known Orion / RTX 3090 / Strix Halo kernel and compression pitfalls."""
    flags: list[PitfallFlag] = []

    dkq = arch_summary.get("key_length") or 0
    if dkq >= 512:
        flags.append(
            PitfallFlag(
                severity="OPPORTUNITY",
                code="DKQ_512_FATTN_VEC",
                summary=(
                    f"Head dimension DKQ={dkq} exceeds standard fattn-vec <=256 cap in llama.cpp; "
                    "falls back to fattn-tile + F16 KV scratch unless DKQ=512 vec kernel is enabled (Wave 2 W3)."
                ),
                hardware_relevance="Orion sm_61 (saves 128-256 MiB VRAM), RTX 3090 sm_86, Strix Halo gfx1151",
            )
        )

    attn_sc = arch_summary.get("attn_logit_softcapping") or 0.0
    final_sc = arch_summary.get("final_logit_softcapping") or 0.0
    if final_sc and not attn_sc:
        flags.append(
            PitfallFlag(
                severity="INFO",
                code="FINAL_ONLY_SOFTCAP",
                summary=(
                    f"final_logit_softcapping={final_sc} with attn_logit_softcapping=0: "
                    "FLASH_ATTN_EXT runs with logit_softcap=0 (eligible for fast zero-softcap FA paths)."
                ),
                hardware_relevance="All GPU/CPU backends",
            )
        )

    n_exp = arch_summary.get("expert_count") or 0
    k_act = arch_summary.get("expert_used_count") or 0
    if n_exp > 1 and k_act > 0:
        u4 = expected_unique_experts(n_exp, k_act, 4)
        ratio4 = u4 / float(k_act)
        flags.append(
            PitfallFlag(
                severity="WARN",
                code="MOE_SPECULATIVE_FANOUT",
                summary=(
                    f"Sparse MoE (N={n_exp}, k={k_act}): K=4 speculative verification touches ~{u4:.1f} "
                    f"unique experts ({ratio4:.2f}x K=1 bytes). Gate draft length via EVICT/Cascade utility "
                    "and apply S3-FIFO/W-TinyLFU expert-cache admission (W2/W4)."
                ),
                hardware_relevance="Critical on DDR4-bound Orion (36.71 GB/s) and UMA Strix Halo (256 GB/s)",
            )
        )

    has_rel_bias = any("rel_bias" in t.name or "kq_b" in t.name for t in tensors) or "inkling" in arch.lower()
    if has_rel_bias:
        flags.append(
            PitfallFlag(
                severity="WARN",
                code="REL_BIAS_LOGICAL_POS",
                summary=(
                    "Relative position bias / looped architecture detected: any sparse or paged KV "
                    "optimization MUST preserve logical positions and bound max(kq_b) per page; "
                    "LoopSpec exact 3-loop self-speculation (W7) is lossless."
                ),
                hardware_relevance="Orion Inkling-2-Mini (CPU K3a + CUDA fattn-vec-rel)",
            )
        )

    has_ssm = any(
        k in arch_summary and arch_summary[k]
        for k in ("ssm_conv_kernel", "ssm_state_size", "shortconv_l_cache")
    ) or any("ssm_" in t.name or "shortconv" in t.name for t in tensors)
    if has_ssm:
        flags.append(
            PitfallFlag(
                severity="OPPORTUNITY",
                code="HYBRID_SSM_ROLLBACK",
                summary=(
                    "Hybrid SSM/GDN/ShortConv tensors detected: verify need_n_rs_seq() enables O(1) "
                    "state rollback for N-Gram drafters and consider ReplaySSM input ring buffer (W1)."
                ),
                hardware_relevance="All backends (0 MiB extra VRAM)",
            )
        )

    swa = arch_summary.get("sliding_window") or 0
    if swa > 0:
        flags.append(
            PitfallFlag(
                severity="INFO",
                code="ISWA_HYBRID_KV",
                summary=(
                    f"Sliding window attention (window={swa}) detected: ISWA split "
                    "(--no-kv-offload-base) keeps bounded SWA KV in VRAM while base KV stays in RAM."
                ),
                hardware_relevance="Tight-VRAM GPUs (Orion 4 GB, RTX 3090 24 GB at 128K+ ctx)",
            )
        )

    f16_bytes = dtype_breakdown.get("F16", 0) + dtype_breakdown.get("BF16", 0)
    if total_bytes > 0 and (f16_bytes / float(total_bytes)) >= 0.25:
        pct = (f16_bytes / float(total_bytes)) * 100.0
        flags.append(
            PitfallFlag(
                severity="OPPORTUNITY",
                code="FP16_LOSSLESS_ENTROPY",
                summary=(
                    f"{pct:.1f}% of tensor bytes are F16/BF16: exponent entropy is low, "
                    "enabling ~25-35% strictly lossless compression (DFloat11/ZipNN/SplitZip)."
                ),
                hardware_relevance="RTX 3090 (24 GB), Strix Halo (128 GB), NVMe load bandwidth",
            )
        )
    elif total_bytes > 0:
        q4_bytes = sum(dtype_breakdown.get(k, 0) for k in ("Q4_0", "Q4_K", "IQ4_XS", "IQ4_NL", "Q6_K", "Q5_K"))
        if (q4_bytes / float(total_bytes)) >= 0.70:
            flags.append(
                PitfallFlag(
                    severity="INFO",
                    code="QUANTIZED_SHANNON_CEILING",
                    summary=(
                        "Majority of weights are 4-6 bit block-quantized (Shannon-saturated ~94-99%): "
                        "lossless bitstream compression yields <5-9% and breaks zero-copy mmap. "
                        "Focus on traffic reduction (speculative decoding, MoE cache, fused kernels)."
                    ),
                    hardware_relevance="All backends",
                )
            )

    return flags


def inspect_gguf(
    path: str | Path,
    max_tensors: int = 16,
    sample_bytes: int = 262144,
) -> ModelInspectionReport:
    """Run a full read-only Weight-Space-READ inspection on a GGUF file."""
    p = Path(path)
    file_size = p.stat().st_size
    version, metadata, tensors, data_offset = parse_gguf_header(p)

    arch = str(metadata.get("general.architecture", "unknown"))
    model_name = str(metadata.get("general.name", p.stem))

    def mget(suffix: str, default: Any = None) -> Any:
        return metadata.get(f"{arch}.{suffix}", default)

    n_embd = mget("embedding_length")
    n_head = mget("attention.head_count")
    n_head_kv = mget("attention.head_count_kv")
    key_len = mget("attention.key_length")
    val_len = mget("attention.value_length")
    if key_len is None and n_embd and n_head:
        key_len = int(n_embd) // int(n_head)
    if val_len is None:
        val_len = key_len

    arch_summary: dict[str, Any] = {
        "architecture": arch,
        "block_count": mget("block_count"),
        "context_length": mget("context_length"),
        "embedding_length": n_embd,
        "feed_forward_length": mget("feed_forward_length"),
        "head_count": n_head,
        "head_count_kv": n_head_kv,
        "key_length": key_len,
        "value_length": val_len,
        "sliding_window": mget("attention.sliding_window"),
        "attn_logit_softcapping": mget("attn_logit_softcapping", mget("attention.logit_softcapping", 0.0)),
        "final_logit_softcapping": mget("final_logit_softcapping", 0.0),
        "expert_count": mget("expert_count", 0),
        "expert_used_count": mget("expert_used_count", 0),
        "ssm_conv_kernel": mget("ssm.conv_kernel"),
        "ssm_state_size": mget("ssm.state_size"),
        "shortconv_l_cache": mget("shortconv.l_cache"),
        "vocab_size": metadata.get("tokenizer.ggml.tokens", {}).get("count")
        if isinstance(metadata.get("tokenizer.ggml.tokens"), dict)
        else (len(metadata["tokenizer.ggml.tokens"]) if isinstance(metadata.get("tokenizer.ggml.tokens"), list) else None),
    }

    dtype_breakdown: dict[str, int] = {}
    total_tensor_bytes = 0
    for t in tensors:
        dtype_breakdown[t.ggml_type] = dtype_breakdown.get(t.ggml_type, 0) + t.n_bytes
        total_tensor_bytes += t.n_bytes

    n_exp = int(arch_summary.get("expert_count") or 0)
    k_act = int(arch_summary.get("expert_used_count") or 0)
    moe_fanout: dict[str, float] = {}
    if n_exp > 1 and k_act > 0:
        for bk in (1, 2, 4, 8):
            moe_fanout[f"K={bk}_unique_experts"] = round(expected_unique_experts(n_exp, k_act, bk), 2)

    chosen = _select_representative_tensors(tensors, max_tensors=max_tensors)
    audits: list[TensorAudit] = []
    dtype_savings: dict[str, list[float]] = {}

    with p.open("rb") as f:
        if file_size > 0:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        else:
            mm = None
        try:
            for t in chosen:
                start = data_offset + t.offset
                avail = max(0, min(t.n_bytes, file_size - start))
                read_len = min(avail, sample_bytes)
                raw = mm[start : start + read_len] if (mm is not None and read_len > 0) else b""
                ent = analyze_slice_entropy(raw, t.ggml_type)
                dtype_savings.setdefault(t.ggml_type, []).append(ent.estimated_lossless_savings_pct)
                vals = dequantize_slice(raw, t.ggml_type)
                struct_m = analyze_weight_structure(vals, t.dims, t.name) if vals is not None else None
                audits.append(
                    TensorAudit(
                        name=t.name,
                        ggml_type=t.ggml_type,
                        dims=t.dims,
                        n_bytes=t.n_bytes,
                        entropy=ent,
                        structure=struct_m,
                    )
                )
        finally:
            if mm is not None:
                mm.close()

    # Estimate model-wide lossless savings weighted by dtype bytes
    weighted_saved = 0.0
    per_dtype_avg: dict[str, float] = {}
    for dt, bcount in dtype_breakdown.items():
        if dt in dtype_savings and dtype_savings[dt]:
            avg_pct = float(np.mean(dtype_savings[dt]))
            per_dtype_avg[dt] = round(avg_pct, 2)
            weighted_saved += bcount * (avg_pct / 100.0)
    overall_savings_pct = (weighted_saved / float(total_tensor_bytes) * 100.0) if total_tensor_bytes > 0 else 0.0

    pitfalls = detect_architecture_pitfalls(arch, arch_summary, dtype_breakdown, total_tensor_bytes, tensors)

    return ModelInspectionReport(
        path=str(p),
        file_size_bytes=file_size,
        gguf_version=version,
        architecture=arch,
        model_name=model_name,
        tensor_count=len(tensors),
        total_tensor_bytes=total_tensor_bytes,
        dtype_breakdown_bytes=dtype_breakdown,
        arch_summary=arch_summary,
        moe_fanout=moe_fanout,
        pitfalls=pitfalls,
        lossless_summary={
            "estimated_total_lossless_savings_pct": round(overall_savings_pct, 2),
            "estimated_saved_mib": round(weighted_saved / (1024.0 * 1024.0), 2),
            "per_dtype_avg_savings_pct": per_dtype_avg,
        },
        tensor_audits=audits,
    )


def report_to_dict(report: ModelInspectionReport) -> dict[str, Any]:
    return asdict(report)


def report_to_markdown(report: ModelInspectionReport) -> str:
    lines: list[str] = [
        f"# GGUF Weight-Space Inspection: {report.model_name}",
        "",
        f"- **File:** `{report.path}` (`{report.file_size_bytes / (1024**2):.1f} MiB`, GGUF v{report.gguf_version})",
        f"- **Architecture:** `{report.architecture}` (`{report.tensor_count}` tensors, `{report.total_tensor_bytes / (1024**2):.1f} MiB` weights)",
        f"- **Estimated Model-Wide Lossless Compression Headroom:** `{report.lossless_summary['estimated_total_lossless_savings_pct']:.2f}%` (`~{report.lossless_summary['estimated_saved_mib']:.1f} MiB`)",
        "",
        "## Architecture Summary",
        "",
        "| Field | Value |",
        "|---|---|",
    ]
    for k, v in report.arch_summary.items():
        if v is not None and v != 0 and v != 0.0:
            lines.append(f"| `{k}` | `{v}` |")

    if report.moe_fanout:
        lines.extend(["", "## MoE Speculative Fan-Out (Expected Unique Experts)", ""])
        for k, v in report.moe_fanout.items():
            lines.append(f"- `{k}`: `{v}`")

    lines.extend(["", "## Dtype Breakdown", "", "| Dtype | Size (MiB) | Share | Avg Lossless Savings |", "|---|---:|---:|---:|"])
    tot = max(1, report.total_tensor_bytes)
    per_dt = report.lossless_summary.get("per_dtype_avg_savings_pct", {})
    for dt, bcount in sorted(report.dtype_breakdown_bytes.items(), key=lambda x: x[1], reverse=True):
        sav = f"{per_dt[dt]:.2f}%" if dt in per_dt else "n/a"
        lines.append(f"| `{dt}` | {bcount / (1024**2):.2f} | {bcount / tot * 100:.1f}% | {sav} |")

    if report.pitfalls:
        lines.extend(["", "## Architecture & Kernel Flags", ""])
        for pf in report.pitfalls:
            lines.append(f"- **[{pf.severity}] `{pf.code}`:** {pf.summary} *(Applies to: {pf.hardware_relevance})*")

    lines.extend([
        "",
        "## Sampled Tensor Forensics",
        "",
        "| Tensor | Dtype | Shape | Byte H | zlib | Ideal Savings | Verdict | Outlier (max/rms) | SVD r95 |",
        "|---|---|---|---:|---:|---:|---|---:|---:|",
    ])
    for ta in report.tensor_audits:
        out_str = f"{ta.structure.outlier_ratio_max_over_rms:.2f} ({ta.structure.quant_sensitivity})" if ta.structure else "n/a"
        r95_str = f"{ta.structure.svd_rank95_ratio:.2f}" if (ta.structure and ta.structure.svd_rank95_ratio is not None) else "n/a"
        lines.append(
            f"| `{ta.name}` | `{ta.ggml_type}` | `{ta.dims}` | {ta.entropy.byte_entropy_bits:.2f}/8 | "
            f"{ta.entropy.zlib_ratio*100:.1f}% | {ta.entropy.estimated_lossless_savings_pct:.1f}% | "
            f"`{ta.entropy.verdict}` | {out_str} | {r95_str} |"
        )

    return "\n".join(lines) + "\n"
