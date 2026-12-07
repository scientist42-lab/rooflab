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

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional dependency
    np = None  # type: ignore[assignment]

GGUF_MAGIC = b"GGUF"

MAX_KV_COUNT = 65536
MAX_TENSOR_COUNT = 131072
MAX_NDIMS = 16
MAX_KEY_BYTES = 4096
MAX_STR_BYTES = 1 * 1024 * 1024
MAX_ARRAY_COUNT = 1_000_000
MAX_ARRAY_DEPTH = 4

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
    tensor_role_bytes: dict[str, int] | None = None


def _read_exact(f: BinaryIO, n: int, *, total_len: int | None = None) -> bytes:
    if n < 0:
        raise ValueError(f"Negative GGUF read size: {n}")
    if total_len is not None and f.tell() + n > total_len:
        raise EOFError(f"Truncated GGUF stream (need {n} bytes at {f.tell()}, total={total_len})")
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"Unexpected EOF while reading {n} bytes (got {len(buf)})")
    return buf


def _skip_exact(f: BinaryIO, n: int, *, total_len: int | None = None) -> None:
    if n < 0:
        raise ValueError(f"Negative GGUF skip size: {n}")
    if n == 0:
        return
    if total_len is not None and f.tell() + n > total_len:
        raise EOFError(f"Truncated GGUF stream (seek +{n}B past {total_len}B)")
    f.seek(n, os.SEEK_CUR)


def _read_string(f: BinaryIO, *, max_bytes: int = MAX_STR_BYTES, total_len: int | None = None) -> str:
    (length,) = struct.unpack("<Q", _read_exact(f, 8, total_len=total_len))
    if length > max_bytes:
        raise ValueError(f"GGUF string length {length} exceeds cap {max_bytes}")
    raw = _read_exact(f, length, total_len=total_len)
    return raw.decode("utf-8", errors="replace")


def _read_kv_value(
    f: BinaryIO,
    vtype: int,
    max_array_store: int = 32,
    *,
    total_len: int | None = None,
    depth: int = 0,
) -> Any:
    if vtype in _SCALAR_FMT:
        fmt, size = _SCALAR_FMT[vtype]
        return struct.unpack(fmt, _read_exact(f, size, total_len=total_len))[0]
    if vtype == GGUF_TYPE_STRING:
        return _read_string(f, max_bytes=MAX_STR_BYTES, total_len=total_len)
    if vtype == GGUF_TYPE_ARRAY:
        if depth >= MAX_ARRAY_DEPTH:
            raise ValueError(f"GGUF array nesting depth exceeded {MAX_ARRAY_DEPTH}")
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12, total_len=total_len))
        if count > MAX_ARRAY_COUNT:
            raise ValueError(f"GGUF array count {count} exceeds cap {MAX_ARRAY_COUNT}")
        if elem_type in _SCALAR_FMT:
            fmt, size = _SCALAR_FMT[elem_type]
            nbytes = count * size
            if count <= max_array_store:
                raw = _read_exact(f, nbytes, total_len=total_len)
                return list(struct.unpack("<" + fmt[1] * count, raw))
            # Skip large numeric arrays without allocating megabytes
            _skip_exact(f, nbytes, total_len=total_len)
            return {"_array_skipped": True, "elem_type": elem_type, "count": count}
        if elem_type == GGUF_TYPE_STRING:
            if total_len is not None and f.tell() + count * 8 > total_len:
                raise EOFError(f"Truncated GGUF string array of {count} items")
            items: list[str] = []
            for i in range(count):
                (slen,) = struct.unpack("<Q", _read_exact(f, 8, total_len=total_len))
                if slen > MAX_STR_BYTES:
                    raise ValueError(f"GGUF string element length {slen} exceeds cap {MAX_STR_BYTES}")
                if i < max_array_store:
                    items.append(_read_exact(f, slen, total_len=total_len).decode("utf-8", errors="replace"))
                else:
                    _skip_exact(f, slen, total_len=total_len)
            if count > max_array_store:
                return {"_array_skipped": True, "elem_type": "string", "count": count, "head": items[:8]}
            return items
        if elem_type == GGUF_TYPE_ARRAY:
            if total_len is not None and f.tell() + count * 12 > total_len:
                raise EOFError(f"Truncated GGUF nested array of {count} items")
            items_any = []
            for i in range(count):
                val = _read_kv_value(
                    f,
                    elem_type,
                    max_array_store=max_array_store,
                    total_len=total_len,
                    depth=depth + 1,
                )
                if i < max_array_store:
                    items_any.append(val)
            return items_any
        raise ValueError(f"Unsupported GGUF metadata array element type: {elem_type}")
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


def parse_gguf_header(
    path: str | Path,
    *,
    max_array_store: int = 32,
) -> tuple[int, dict[str, Any], list[TensorInfo], int]:
    """Parse GGUF v2/v3 header, metadata, tensor directory, and data_offset."""
    p = Path(path)
    total_len = p.stat().st_size
    with p.open("rb") as f:
        magic = _read_exact(f, 4, total_len=total_len)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file (magic={magic!r})")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(f, 20, total_len=total_len))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version: {version}")
        if kv_count > MAX_KV_COUNT or tensor_count > MAX_TENSOR_COUNT:
            raise ValueError(
                f"GGUF header counts exceed bounds: tensors={tensor_count} (max {MAX_TENSOR_COUNT}), "
                f"kvs={kv_count} (max {MAX_KV_COUNT})"
            )

        metadata: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_string(f, max_bytes=MAX_KEY_BYTES, total_len=total_len)
            (vtype,) = struct.unpack("<I", _read_exact(f, 4, total_len=total_len))
            metadata[key] = _read_kv_value(
                f,
                vtype,
                max_array_store=max_array_store,
                total_len=total_len,
            )

        tensors: list[TensorInfo] = []
        for _ in range(tensor_count):
            name = _read_string(f, max_bytes=MAX_KEY_BYTES, total_len=total_len)
            (n_dims,) = struct.unpack("<I", _read_exact(f, 4, total_len=total_len))
            if n_dims > MAX_NDIMS:
                raise ValueError(f"GGUF tensor ndims={n_dims} exceeds cap {MAX_NDIMS} for {name!r}")
            dims = list(struct.unpack("<" + "Q" * n_dims, _read_exact(f, 8 * n_dims, total_len=total_len)))
            ggml_type_id, offset = struct.unpack("<IQ", _read_exact(f, 12, total_len=total_len))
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

        raw_align = metadata.get("general.alignment", 32)
        if (
            isinstance(raw_align, bool)
            or not isinstance(raw_align, int)
            or raw_align <= 0
            or (raw_align & (raw_align - 1)) != 0
        ):
            raise ValueError(f"Invalid GGUF general.alignment (expected power-of-two int > 0, got {raw_align!r})")
        alignment = raw_align
        pos = f.tell()
        rem = pos % alignment
        data_offset = pos if rem == 0 else pos + (alignment - rem)
        return version, metadata, tensors, data_offset


def shannon_entropy_bits(arr: np.ndarray, alphabet_size: int = 256) -> float:
    """Compute empirical Shannon entropy in bits per symbol."""
    if np is None:
        raise ImportError("numpy is required for shannon_entropy_bits; install numpy")
    if arr.size == 0:
        return 0.0
    counts = np.bincount(arr.ravel(), minlength=alphabet_size)
    probs = counts[counts > 0].astype(np.float64) / float(arr.size)
    return float(-np.sum(probs * np.log2(probs)))


def _shannon_entropy_bytes_stdlib(raw: bytes) -> float:
    n = len(raw)
    if n == 0:
        return 0.0
    counts = [0] * 256
    for b in raw:
        counts[b] += 1
    inv_n = 1.0 / float(n)
    return -sum((c * inv_n) * math.log2(c * inv_n) for c in counts if c > 0)


def analyze_slice_entropy(raw: bytes, ggml_type: str) -> EntropyMetrics:
    """Estimate lossless entropy bounds for raw tensor bytes and structured fields."""
    n = len(raw)
    if n == 0:
        return EntropyMetrics(0, 0.0, 0.0, 1.0, 1.0, 0.0, "EMPTY")

    zlib_ratio = len(zlib.compress(raw, level=6)) / float(n)
    if np is None:
        byte_h = _shannon_entropy_bytes_stdlib(raw)
        byte_ratio = byte_h / 8.0
        structured_ratio = byte_ratio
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
            detail={},
        )

    u8 = np.frombuffer(raw, dtype=np.uint8)
    byte_h = shannon_entropy_bits(u8, 256)
    byte_ratio = byte_h / 8.0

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
    if np is None:
        return None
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
    if np is None:
        raise ImportError("numpy is required for analyze_weight_structure; install numpy")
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
    """Flag known ThinkPad P52 / RTX 3090 / Strix Halo kernel and compression pitfalls."""
    flags: list[PitfallFlag] = []

    dkq = arch_summary.get("key_length") or 0
    if dkq >= 512:
        flags.append(
            PitfallFlag(
                severity="OPPORTUNITY",
                code="DKQ_512_FATTN_VEC",
                summary=(
                    f"Head dimension DKQ={dkq} exceeds standard fattn-vec <=256 cap in llama.cpp; "
                    "falls back to fattn-tile + F16 KV scratch unless DKQ=512 vec kernel is enabled (W3 patch)."
                ),
                hardware_relevance="Quadro P1000 sm_61 (saves 128-256 MiB VRAM), RTX 3090 sm_86, Strix Halo gfx1151",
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
                hardware_relevance="Critical on DDR4-bound ThinkPad P52 (36.71 GB/s) and UMA Strix Halo (256 GB/s)",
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
                hardware_relevance="ThinkPad P52 Inkling-2-Mini (CPU K3a + CUDA fattn-vec-rel)",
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
                hardware_relevance="Tight-VRAM GPUs (4 GB P1000, RTX 3090 24 GB at 128K+ ctx)",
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
    n_blk_meta = int(arch_summary.get("block_count") or 0)
    last_blk_prefix = f"blk.{n_blk_meta - 1}." if n_blk_meta > 0 else ""
    last_blk_is_mtp = bool(
        last_blk_prefix and any("nextn" in t.name or ".mtp." in t.name for t in tensors if t.name.startswith(last_blk_prefix))
    )
    token_embd_bytes = 0
    output_bytes = 0
    expert_bytes = 0
    inactive_mtp_bytes = 0
    shared_non_emb_bytes = 0
    for t in tensors:
        dtype_breakdown[t.ggml_type] = dtype_breakdown.get(t.ggml_type, 0) + t.n_bytes
        total_tensor_bytes += t.n_bytes
        is_inactive_mtp = (
            "nextn" in t.name
            or ".mtp." in t.name
            or (last_blk_is_mtp and t.name.startswith(last_blk_prefix))
        )
        if is_inactive_mtp:
            inactive_mtp_bytes += t.n_bytes
        elif t.name == "token_embd.weight":
            token_embd_bytes += t.n_bytes
        elif t.name == "output.weight":
            output_bytes += t.n_bytes
        elif "_exps." in t.name or ".exps." in t.name:
            expert_bytes += t.n_bytes
        else:
            shared_non_emb_bytes += t.n_bytes

    tensor_role_bytes = {
        "token_embd_bytes": token_embd_bytes,
        "output_bytes": output_bytes,
        "expert_bytes": expert_bytes,
        "inactive_mtp_bytes": inactive_mtp_bytes,
        "shared_non_emb_bytes": shared_non_emb_bytes,
    }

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
            avg_pct = sum(dtype_savings[dt]) / float(len(dtype_savings[dt]))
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
        tensor_role_bytes=tensor_role_bytes,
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


_NORM_BIAS_TENSOR_RE = re.compile(
    r"(?:^|\.)(?:.*norm.*|.*bias.*|.*scale.*|rope_freqs)$",
    re.IGNORECASE,
)


@dataclass
class ProvenanceTensorComparison:
    name: str
    dims: list[int]
    dtype_a: str
    dtype_b: str
    cosine_similarity: float
    rel_l2_diff: float
    max_abs_diff: float
    passed: bool


@dataclass
class DrafterProvenanceReport:
    path_a: str
    path_b: str
    arch_a: str
    arch_b: str
    status: str  # PASS, PROVENANCE_MISMATCH, SCHEMA_MISMATCH, INSUFFICIENT_F32_TENSORS
    compatible: bool
    n_common_f32_tensors: int
    n_compared_norm_bias: int
    n_passed_tensors: int
    n_failed_tensors: int
    min_cosine_similarity: float | None
    max_rel_l2_diff: float | None
    cos_threshold: float
    rel_l2_threshold: float
    summary: str
    comparisons: list[ProvenanceTensorComparison] = field(default_factory=list)
    schema_issues: list[str] = field(default_factory=list)


def _compare_f32_vectors(va_f32: np.ndarray, vb_f32: np.ndarray) -> tuple[float, float, float, bool]:
    """Numerically stable cosine similarity, symmetric relative L2, and max abs diff on F32 tensors."""
    if np is None:
        raise ImportError("numpy is required for F32 vector comparison; install numpy")
    va = va_f32.astype(np.float64, copy=False).ravel()
    vb = vb_f32.astype(np.float64, copy=False).ravel()
    if va.size == 0 or va.size != vb.size:
        return 0.0, 1.0, 0.0, False
    if not (bool(np.all(np.isfinite(va))) and bool(np.all(np.isfinite(vb)))):
        return 0.0, 1e9, 1e9, False

    max_abs_diff = float(np.max(np.abs(va - vb)))
    scale = float(max(np.max(np.abs(va)), np.max(np.abs(vb))))
    if scale <= 1e-12:
        return 1.0, 0.0, max_abs_diff, True

    sa = va / scale
    sb = vb / scale
    na = float(np.linalg.norm(sa))
    nb = float(np.linalg.norm(sb))
    if na <= 1e-12 and nb <= 1e-12:
        return 1.0, 0.0, max_abs_diff, True
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0, 1.0, max_abs_diff, True

    cos = float(np.dot(sa, sb) / (na * nb))
    cos = max(-1.0, min(1.0, cos))
    rel_l2 = float(np.linalg.norm(sa - sb) / max(na, nb))
    return cos, rel_l2, max_abs_diff, True


def check_drafter_provenance(
    path_a: str | Path,
    path_b: str | Path,
    *,
    cos_threshold: float = 0.995,
    rel_l2_threshold: float = 0.05,
    include_all_f32_fallback: bool = True,
    max_tensor_bytes: int = 16 * 1024 * 1024,
) -> DrafterProvenanceReport:
    """Verify two GGUF drafters/models share the same parent checkpoint (read-only mmap, 0 VRAM).

    Compares unquantized F32 norm, bias, scale, and RoPE frequency tensors across both GGUFs.
    Incompatible checkpoints (for example QAT Q4_0 vs non-QAT Q8_0) exhibit divergent F32 norms
    and are immediately flagged with status='PROVENANCE_MISMATCH' before hybrid splicing or merge.
    """
    pa = Path(path_a)
    pb = Path(path_b)
    size_a = pa.stat().st_size
    size_b = pb.stat().st_size

    _, meta_a, tensors_a, off_a = parse_gguf_header(pa)
    _, meta_b, tensors_b, off_b = parse_gguf_header(pb)

    arch_a = str(meta_a.get("general.architecture", "unknown"))
    arch_b = str(meta_b.get("general.architecture", "unknown"))

    schema_issues: list[str] = []
    if arch_a != arch_b:
        schema_issues.append(f"Architecture mismatch: {arch_a!r} vs {arch_b!r}")

    map_a = {t.name: t for t in tensors_a}
    map_b = {t.name: t for t in tensors_b}
    common_names = sorted(set(map_a.keys()) & set(map_b.keys()))

    common_f32: list[tuple[TensorInfo, TensorInfo]] = []
    for name in common_names:
        ta = map_a[name]
        tb = map_b[name]
        if ta.dims != tb.dims:
            schema_issues.append(f"Shape mismatch on {name}: {ta.dims} vs {tb.dims}")
            continue
        if ta.ggml_type == "F32" and tb.ggml_type == "F32" and ta.n_bytes > 0 and ta.n_bytes <= max_tensor_bytes:
            common_f32.append((ta, tb))

    if schema_issues:
        return DrafterProvenanceReport(
            path_a=str(pa),
            path_b=str(pb),
            arch_a=arch_a,
            arch_b=arch_b,
            status="SCHEMA_MISMATCH",
            compatible=False,
            n_common_f32_tensors=len(common_f32),
            n_compared_norm_bias=0,
            n_passed_tensors=0,
            n_failed_tensors=0,
            min_cosine_similarity=None,
            max_rel_l2_diff=None,
            cos_threshold=cos_threshold,
            rel_l2_threshold=rel_l2_threshold,
            summary="; ".join(schema_issues[:4]),
            comparisons=[],
            schema_issues=schema_issues,
        )

    selected = [(ta, tb) for ta, tb in common_f32 if _NORM_BIAS_TENSOR_RE.search(ta.name)]
    if not selected and include_all_f32_fallback:
        selected = list(common_f32)

    if not selected:
        return DrafterProvenanceReport(
            path_a=str(pa),
            path_b=str(pb),
            arch_a=arch_a,
            arch_b=arch_b,
            status="INSUFFICIENT_F32_TENSORS",
            compatible=False,
            n_common_f32_tensors=0,
            n_compared_norm_bias=0,
            n_passed_tensors=0,
            n_failed_tensors=0,
            min_cosine_similarity=None,
            max_rel_l2_diff=None,
            cos_threshold=cos_threshold,
            rel_l2_threshold=rel_l2_threshold,
            summary="No common unquantized F32 norm/bias tensors available for provenance verification.",
            comparisons=[],
            schema_issues=[],
        )

    comparisons: list[ProvenanceTensorComparison] = []
    with pa.open("rb") as fa, pb.open("rb") as fb:
        mm_a = mmap.mmap(fa.fileno(), 0, access=mmap.ACCESS_READ) if size_a > 0 else None
        mm_b = mmap.mmap(fb.fileno(), 0, access=mmap.ACCESS_READ) if size_b > 0 else None
        try:
            for ta, tb in selected:
                sa_start = off_a + ta.offset
                sb_start = off_b + tb.offset
                if mm_a is None or mm_b is None or sa_start + ta.n_bytes > size_a or sb_start + tb.n_bytes > size_b:
                    schema_issues.append(f"Truncated F32 tensor slice for {ta.name}")
                    continue
                if np is None:
                    raise ImportError("numpy is required for check_drafter_provenance; install numpy")
                va = np.frombuffer(mm_a[sa_start : sa_start + ta.n_bytes], dtype=np.float32)
                vb = np.frombuffer(mm_b[sb_start : sb_start + tb.n_bytes], dtype=np.float32)
                cos, rel_l2, max_abs, is_finite = _compare_f32_vectors(va, vb)
                ok = is_finite and (cos >= cos_threshold) and (rel_l2 <= rel_l2_threshold)
                comparisons.append(
                    ProvenanceTensorComparison(
                        name=ta.name,
                        dims=list(ta.dims),
                        dtype_a=ta.ggml_type,
                        dtype_b=tb.ggml_type,
                        cosine_similarity=round(cos, 6),
                        rel_l2_diff=round(rel_l2, 6),
                        max_abs_diff=round(max_abs, 6),
                        passed=ok,
                    )
                )
        finally:
            if mm_a is not None:
                mm_a.close()
            if mm_b is not None:
                mm_b.close()

    if schema_issues and not comparisons:
        return DrafterProvenanceReport(
            path_a=str(pa),
            path_b=str(pb),
            arch_a=arch_a,
            arch_b=arch_b,
            status="SCHEMA_MISMATCH",
            compatible=False,
            n_common_f32_tensors=len(common_f32),
            n_compared_norm_bias=0,
            n_passed_tensors=0,
            n_failed_tensors=0,
            min_cosine_similarity=None,
            max_rel_l2_diff=None,
            cos_threshold=cos_threshold,
            rel_l2_threshold=rel_l2_threshold,
            summary="; ".join(schema_issues[:4]),
            comparisons=[],
            schema_issues=schema_issues,
        )

    n_passed = sum(1 for c in comparisons if c.passed)
    n_failed = len(comparisons) - n_passed
    min_cos = min(c.cosine_similarity for c in comparisons)
    max_rel = max(c.rel_l2_diff for c in comparisons)

    if schema_issues:
        status = "SCHEMA_MISMATCH"
        compatible = False
        summary = "; ".join(schema_issues[:4])
    elif n_failed > 0:
        status = "PROVENANCE_MISMATCH"
        compatible = False
        worst = max(comparisons, key=lambda c: c.rel_l2_diff)
        summary = (
            f"PROVENANCE_MISMATCH across {n_failed}/{len(comparisons)} F32 norm/bias tensors "
            f"(min_cos={min_cos:.6f} < {cos_threshold} or max_rel_l2={max_rel:.4f} > {rel_l2_threshold}; "
            f"worst={worst.name} cos={worst.cosine_similarity:.6f} rel_l2={worst.rel_l2_diff:.4f})."
        )
    else:
        status = "PASS"
        compatible = True
        summary = (
            f"PASS: all {len(comparisons)} F32 norm/bias tensors match parent checkpoint "
            f"(min_cos={min_cos:.6f} >= {cos_threshold}, max_rel_l2={max_rel:.6f} <= {rel_l2_threshold})."
        )

    return DrafterProvenanceReport(
        path_a=str(pa),
        path_b=str(pb),
        arch_a=arch_a,
        arch_b=arch_b,
        status=status,
        compatible=compatible,
        n_common_f32_tensors=len(common_f32),
        n_compared_norm_bias=len(comparisons),
        n_passed_tensors=n_passed,
        n_failed_tensors=n_failed,
        min_cosine_similarity=round(min_cos, 6),
        max_rel_l2_diff=round(max_rel, 6),
        cos_threshold=cos_threshold,
        rel_l2_threshold=rel_l2_threshold,
        summary=summary,
        comparisons=comparisons,
        schema_issues=schema_issues,
    )


def provenance_to_dict(report: DrafterProvenanceReport) -> dict[str, Any]:
    """Serialize a DrafterProvenanceReport to a JSON-safe dictionary."""
    return asdict(report)
