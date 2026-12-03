#!/usr/bin/env python3
"""
rooflab Patch 25b: Calibrated MTP / Assistant Draft-Vocabulary (d2t) Sidecar Builder.

Builds a compact, aligned GGUF v3 sidecar containing:
  - d2t (GGML_TYPE_I64, [V_draft], strictly ascending target token IDs)
  - draft_lm_head.weight (exact source GGML quant type, [n_embd, V_draft])

Because rows are copied byte-for-byte from the source GGUF output/token_embd weight,
there is zero re-quantization drift, zero modification to base GGUFs, and exact 0%
target quality loss (target still verifies against the full vocabulary).

Usage examples:
  # 1. From Colab/local assistant-only token ID generations (JSONL with {"token_ids": [...]}):
  python3 build_d2t_sidecar.py \
      --src-gguf /path/to/Qwen3.8-27B.gguf \
      --out-gguf /path/to/qwen38_27b_d2t_40960.gguf \
      --draft-vocab 40960 \
      --token-ids-jsonl /path/to/assistant_outputs.jsonl

  # 2. From pre-aggregated token frequency counts JSON ({id: count} or [[id, count], ...]):
  python3 build_d2t_sidecar.py \
      --src-gguf /path/to/mtp-gemma-4-26B.gguf \
      --out-gguf /path/to/g4_26b_mtp_d2t_40960.gguf \
      --draft-vocab 40960 \
      --counts-json /path/to/token_counts.json

  # 3. Deterministic BPE merge-rank prior fallback (zero GPU needed):
  python3 build_d2t_sidecar.py \
      --src-gguf /path/to/model.gguf \
      --out-gguf /path/to/sidecar.gguf \
      --draft-vocab 40960 \
      --vocab-prior

  # 4. Self-test (synthetic GGUF + byte-exact slice verification):
  python3 build_d2t_sidecar.py --self-test
"""

import argparse
import collections
import json
import os
import struct
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
DEFAULT_ALIGNMENT = 32

# GGUF KV value types (ggml/include/gguf.h)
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

# GGML tensor types -> (name, block_size, type_size_bytes)
GGML_TYPE_I64 = 27
GGML_TYPE_INFO: Dict[int, Tuple[str, int, int]] = {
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
}

SCALAR_STRUCT = {
    GGUF_TYPE_UINT8: "<B",
    GGUF_TYPE_INT8: "<b",
    GGUF_TYPE_UINT16: "<H",
    GGUF_TYPE_INT16: "<h",
    GGUF_TYPE_UINT32: "<I",
    GGUF_TYPE_INT32: "<i",
    GGUF_TYPE_FLOAT32: "<f",
    GGUF_TYPE_BOOL: "<?",
    GGUF_TYPE_UINT64: "<Q",
    GGUF_TYPE_INT64: "<q",
    GGUF_TYPE_FLOAT64: "<d",
}


def align_up(offset: int, alignment: int) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def read_str(fp) -> str:
    n = struct.unpack("<Q", fp.read(8))[0]
    raw = fp.read(n)
    return raw.decode("utf-8", errors="replace")


def skip_or_read_val(fp, vtype: int, keep: bool):
    if vtype in SCALAR_STRUCT:
        fmt = SCALAR_STRUCT[vtype]
        sz = struct.calcsize(fmt)
        if keep:
            return struct.unpack(fmt, fp.read(sz))[0]
        fp.seek(sz, os.SEEK_CUR)
        return None
    if vtype == GGUF_TYPE_STRING:
        n = struct.unpack("<Q", fp.read(8))[0]
        if keep:
            return fp.read(n).decode("utf-8", errors="replace")
        fp.seek(n, os.SEEK_CUR)
        return None
    if vtype == GGUF_TYPE_ARRAY:
        atype, count = struct.unpack("<IQ", fp.read(12))
        if atype in SCALAR_STRUCT:
            sz = struct.calcsize(SCALAR_STRUCT[atype])
            if keep:
                raw = fp.read(sz * count)
                return list(struct.unpack("<" + SCALAR_STRUCT[atype][1] * count, raw))
            fp.seek(sz * count, os.SEEK_CUR)
            return None
        if atype == GGUF_TYPE_STRING:
            out = [] if keep else None
            for _ in range(count):
                n = struct.unpack("<Q", fp.read(8))[0]
                if keep:
                    out.append(fp.read(n).decode("utf-8", errors="replace"))
                else:
                    fp.seek(n, os.SEEK_CUR)
            return out
        out = [] if keep else None
        for _ in range(count):
            v = skip_or_read_val(fp, atype, keep)
            if keep:
                out.append(v)
        return out
    raise ValueError(f"Unsupported GGUF value type: {vtype}")


def parse_gguf_header(path: Path, keep_keys: Optional[set] = None) -> dict:
    keep_keys = keep_keys or {"general.alignment", "general.architecture"}
    with path.open("rb") as fp:
        magic = fp.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{path}: bad GGUF magic {magic!r}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", fp.read(20))
        if version not in (2, 3):
            raise ValueError(f"{path}: unsupported GGUF version {version}")

        kvs = {}
        for _ in range(n_kv):
            key = read_str(fp)
            vtype = struct.unpack("<I", fp.read(4))[0]
            want = key in keep_keys
            val = skip_or_read_val(fp, vtype, want)
            if want:
                kvs[key] = val

        tensors = {}
        for _ in range(n_tensors):
            name = read_str(fp)
            n_dims = struct.unpack("<I", fp.read(4))[0]
            dims = list(struct.unpack(f"<{n_dims}Q", fp.read(8 * n_dims)))
            ggml_type, offset = struct.unpack("<IQ", fp.read(12))
            tensors[name] = {
                "name": name,
                "dims": dims,
                "type": ggml_type,
                "offset": offset,
            }

        alignment = int(kvs.get("general.alignment", DEFAULT_ALIGNMENT))
        data_offset = align_up(fp.tell(), alignment)

    return {
        "version": version,
        "alignment": alignment,
        "data_offset": data_offset,
        "kvs": kvs,
        "tensors": tensors,
    }


def row_byte_size(ggml_type: int, n_embd: int) -> int:
    if ggml_type not in GGML_TYPE_INFO:
        raise ValueError(f"Unknown GGML type id {ggml_type}")
    name, blck, tsz = GGML_TYPE_INFO[ggml_type]
    if n_embd % blck != 0:
        raise ValueError(f"n_embd={n_embd} not divisible by {name} block size {blck}")
    return (n_embd // blck) * tsz


def select_source_head_tensor(tensors: dict, explicit_name: Optional[str]) -> dict:
    if explicit_name:
        if explicit_name not in tensors:
            raise KeyError(f"Tensor {explicit_name!r} not found in source GGUF")
        return tensors[explicit_name]
    for cand in ("output.weight", "token_embd.weight"):
        if cand in tensors:
            return tensors[cand]
    # Fallback to any blk.*.nextn.shared_head.head.weight
    for name in sorted(tensors.keys()):
        if name.endswith(".nextn.shared_head.head.weight"):
            return tensors[name]
    raise KeyError("No output.weight, token_embd.weight, or nextn.shared_head.head.weight found")


def load_token_counts(
    n_vocab: int,
    counts_json: Optional[Path],
    token_ids_jsonl: Optional[Path],
) -> Tuple[collections.Counter, int]:
    counts: collections.Counter = collections.Counter()
    total = 0

    if counts_json is not None:
        raw = json.loads(counts_json.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            for k, v in raw.items():
                tid = int(k)
                cnt = int(v)
                if 0 <= tid < n_vocab and cnt > 0:
                    counts[tid] += cnt
                    total += cnt
        elif isinstance(raw, list):
            for item in raw:
                tid, cnt = int(item[0]), int(item[1])
                if 0 <= tid < n_vocab and cnt > 0:
                    counts[tid] += cnt
                    total += cnt
        else:
            raise ValueError("counts_json must be a JSON object or list of [id, count]")

    if token_ids_jsonl is not None:
        with token_ids_jsonl.open("r", encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                tids = obj.get("token_ids", obj.get("tokens", obj)) if isinstance(obj, dict) else obj
                if not isinstance(tids, list):
                    continue
                for tid in tids:
                    t = int(tid)
                    if 0 <= t < n_vocab:
                        counts[t] += 1
                        total += 1

    return counts, total


def select_d2t_ids(
    n_vocab: int,
    draft_vocab: int,
    counts: collections.Counter,
    total_tokens: int,
    special_ids: Optional[List[int]] = None,
) -> Tuple[List[int], float]:
    if draft_vocab <= 0 or draft_vocab > n_vocab:
        raise ValueError(f"draft_vocab={draft_vocab} out of range [1, {n_vocab}]")

    selected = set()
    # Always retain key special tokens (BOS/EOS/EOT/newline) when provided
    for sid in (special_ids or []):
        if 0 <= sid < n_vocab and len(selected) < draft_vocab:
            selected.add(int(sid))

    # Rank by descending empirical count, deterministic ascending token ID tie-break
    for tid, _cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if len(selected) >= draft_vocab:
            break
        selected.add(int(tid))

    # Fill remaining slots from lowest token IDs (BPE merge-rank prior: most frequent merges first)
    if len(selected) < draft_vocab:
        for tid in range(n_vocab):
            if tid not in selected:
                selected.add(tid)
                if len(selected) >= draft_vocab:
                    break

    d2t_sorted = sorted(selected)
    assert len(d2t_sorted) == draft_vocab
    for i in range(1, len(d2t_sorted)):
        assert d2t_sorted[i] > d2t_sorted[i - 1]

    if total_tokens > 0:
        covered = sum(counts[tid] for tid in d2t_sorted)
        coverage_pct = 100.0 * float(covered) / float(total_tokens)
    else:
        coverage_pct = 0.0

    return d2t_sorted, coverage_pct


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_d2t_sidecar_gguf(
    src_gguf: Path,
    src_header: dict,
    src_tensor: dict,
    d2t_ids: List[int],
    coverage_pct: float,
    out_gguf: Path,
) -> dict:
    dims = src_tensor["dims"]
    if len(dims) != 2:
        raise ValueError(f"Expected 2D head tensor, got dims={dims}")
    n_embd, n_vocab = int(dims[0]), int(dims[1])
    ggml_type = int(src_tensor["type"])
    v_draft = len(d2t_ids)
    rbytes = row_byte_size(ggml_type, n_embd)

    d2t_bytes = struct.pack(f"<{v_draft}q", *d2t_ids)
    head_nbytes = v_draft * rbytes

    alignment = DEFAULT_ALIGNMENT
    off_d2t = 0
    off_head = align_up(len(d2t_bytes), alignment)

    kvs: List[Tuple[str, int, bytes]] = [
        ("general.architecture", GGUF_TYPE_STRING, pack_str("orion_d2t_sidecar")),
        ("general.alignment", GGUF_TYPE_UINT32, struct.pack("<I", alignment)),
        ("orion.d2t.source_tensor", GGUF_TYPE_STRING, pack_str(src_tensor["name"])),
        ("orion.d2t.target_vocab", GGUF_TYPE_UINT64, struct.pack("<Q", n_vocab)),
        ("orion.d2t.draft_vocab", GGUF_TYPE_UINT64, struct.pack("<Q", v_draft)),
        ("orion.d2t.n_embd", GGUF_TYPE_UINT64, struct.pack("<Q", n_embd)),
        ("orion.d2t.coverage_pct", GGUF_TYPE_FLOAT32, struct.pack("<f", float(coverage_pct))),
    ]

    tensor_infos = [
        ("d2t", [v_draft], GGML_TYPE_I64, off_d2t),
        ("draft_lm_head.weight", [n_embd, v_draft], ggml_type, off_head),
    ]

    header_buf = bytearray()
    header_buf += GGUF_MAGIC
    header_buf += struct.pack("<IQQ", GGUF_VERSION, len(tensor_infos), len(kvs))
    for key, vtype, vbytes in kvs:
        header_buf += pack_str(key)
        header_buf += struct.pack("<I", vtype)
        header_buf += vbytes
    for name, tdims, ttype, toff in tensor_infos:
        header_buf += pack_str(name)
        header_buf += struct.pack("<I", len(tdims))
        for d in tdims:
            header_buf += struct.pack("<Q", d)
        header_buf += struct.pack("<IQ", ttype, toff)

    pad_header = align_up(len(header_buf), alignment) - len(header_buf)
    header_buf += b"\x00" * pad_header

    src_tensor_abs = src_header["data_offset"] + src_tensor["offset"]

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    with src_gguf.open("rb") as f_in, out_gguf.open("wb") as f_out:
        f_out.write(header_buf)
        f_out.write(d2t_bytes)
        pad_between = off_head - len(d2t_bytes)
        if pad_between > 0:
            f_out.write(b"\x00" * pad_between)

        # Slice rows in ascending order for sequential read efficiency
        for tid in d2t_ids:
            f_in.seek(src_tensor_abs + tid * rbytes)
            row = f_in.read(rbytes)
            if len(row) != rbytes:
                raise IOError(f"Short read on row {tid} of {src_tensor['name']}")
            f_out.write(row)

    os.chmod(out_gguf, 0o644)
    return {
        "out_gguf": str(out_gguf),
        "source_tensor": src_tensor["name"],
        "ggml_type": GGML_TYPE_INFO[ggml_type][0],
        "n_embd": n_embd,
        "target_vocab": n_vocab,
        "draft_vocab": v_draft,
        "row_bytes": rbytes,
        "head_mib": round(head_nbytes / (1024.0 * 1024.0), 3),
        "full_head_mib": round((n_vocab * rbytes) / (1024.0 * 1024.0), 3),
        "compression_ratio": round(float(n_vocab) / float(v_draft), 3),
        "coverage_pct": round(coverage_pct, 4),
        "file_bytes": out_gguf.stat().st_size,
    }


def run_self_test() -> None:
    with tempfile.TemporaryDirectory(prefix="orion_d2t_test_") as td:
        td_path = Path(td)
        src_path = td_path / "synthetic_base.gguf"
        out_path = td_path / "synthetic_sidecar.gguf"
        jsonl_path = td_path / "calib.jsonl"

        n_embd = 64
        n_vocab = 256
        v_draft = 32
        ggml_type = 2  # Q4_0 (32 elems -> 18 bytes, so 64 elems -> 36 bytes/row)
        rbytes = row_byte_size(ggml_type, n_embd)
        assert rbytes == 36

        # Build deterministic synthetic source GGUF with distinct byte pattern per row
        rows = [bytes([(row_idx * 31 + b) & 0xFF for b in range(rbytes)]) for row_idx in range(n_vocab)]
        hdr = bytearray()
        hdr += GGUF_MAGIC
        hdr += struct.pack("<IQQ", GGUF_VERSION, 1, 1)
        hdr += pack_str("general.architecture") + struct.pack("<I", GGUF_TYPE_STRING) + pack_str("qwen35")
        hdr += pack_str("output.weight") + struct.pack("<IQQIQ", 2, n_embd, n_vocab, ggml_type, 0)
        hdr += b"\x00" * (align_up(len(hdr), DEFAULT_ALIGNMENT) - len(hdr))
        with src_path.open("wb") as fp:
            fp.write(hdr)
            for r in rows:
                fp.write(r)

        # Synthetic assistant-only token stream heavily concentrated on 24 tokens
        hot_ids = [5, 12, 19, 33, 44, 51, 60, 77, 88, 99, 105, 111,
                   120, 134, 145, 156, 167, 178, 189, 200, 211, 222, 233, 244]
        with jsonl_path.open("w", encoding="utf-8") as fp:
            fp.write(json.dumps({"token_ids": hot_ids * 40 + [250, 251]}) + "\n")

        src_header = parse_gguf_header(src_path)
        src_tensor = select_source_head_tensor(src_header["tensors"], None)
        counts, total = load_token_counts(n_vocab, None, jsonl_path)
        d2t_ids, cov = select_d2t_ids(n_vocab, v_draft, counts, total, special_ids=[0, 1, 2])
        assert cov > 99.5, f"Expected >99.5% coverage, got {cov}"
        for h in hot_ids:
            assert h in d2t_ids

        summary = write_d2t_sidecar_gguf(src_path, src_header, src_tensor, d2t_ids, cov, out_path)

        # Parse written sidecar and verify every row byte-for-byte
        sc_hdr = parse_gguf_header(
            out_path,
            keep_keys={
                "general.alignment",
                "general.architecture",
                "orion.d2t.target_vocab",
                "orion.d2t.draft_vocab",
                "orion.d2t.n_embd",
                "orion.d2t.coverage_pct",
            },
        )
        assert sc_hdr["kvs"]["orion.d2t.target_vocab"] == n_vocab
        assert sc_hdr["kvs"]["orion.d2t.draft_vocab"] == v_draft
        assert sc_hdr["kvs"]["orion.d2t.n_embd"] == n_embd
        assert "d2t" in sc_hdr["tensors"]
        assert "draft_lm_head.weight" in sc_hdr["tensors"]
        assert sc_hdr["tensors"]["d2t"]["type"] == GGML_TYPE_I64
        assert sc_hdr["tensors"]["d2t"]["dims"] == [v_draft]
        assert sc_hdr["tensors"]["draft_lm_head.weight"]["dims"] == [n_embd, v_draft]

        with out_path.open("rb") as fp:
            fp.seek(sc_hdr["data_offset"] + sc_hdr["tensors"]["d2t"]["offset"])
            got_d2t = list(struct.unpack(f"<{v_draft}q", fp.read(v_draft * 8)))
            assert got_d2t == d2t_ids
            fp.seek(sc_hdr["data_offset"] + sc_hdr["tensors"]["draft_lm_head.weight"]["offset"])
            for i, tid in enumerate(got_d2t):
                got_row = fp.read(rbytes)
                assert got_row == rows[tid], f"Row mismatch at draft_idx={i} (target={tid})"

        print(f"PASS build_d2t_sidecar self-test: {json.dumps(summary)}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build calibrated MTP/assistant d2t draft-vocab GGUF sidecar")
    ap.add_argument("--src-gguf", type=Path, help="Source base or draft GGUF containing output/token_embd weights")
    ap.add_argument("--out-gguf", type=Path, help="Output sidecar GGUF path")
    ap.add_argument("--tensor-name", type=str, default=None, help="Explicit source weight tensor name (auto-detected if omitted)")
    ap.add_argument("--draft-vocab", type=int, default=40960, help="Target draft vocabulary size (default: 40960)")
    ap.add_argument("--counts-json", type=Path, default=None, help="Token frequency counts JSON ({id: count} or [[id, count]])")
    ap.add_argument("--token-ids-jsonl", type=Path, default=None, help="Assistant-only output JSONL with token_ids arrays")
    ap.add_argument("--vocab-prior", action="store_true", help="Allow deterministic BPE merge-rank prior when no counts are given")
    ap.add_argument("--inspect-only", action="store_true", help="Inspect source GGUF head tensor and print projected savings without writing")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic GGUF slice & readback self-test")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    if not args.src_gguf:
        ap.error("--src-gguf is required unless --self-test is set")

    keep = {
        "general.alignment",
        "general.architecture",
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.eot_token_id",
        "tokenizer.ggml.padding_token_id",
    }
    src_header = parse_gguf_header(args.src_gguf, keep_keys=keep)
    src_tensor = select_source_head_tensor(src_header["tensors"], args.tensor_name)
    n_embd, n_vocab = int(src_tensor["dims"][0]), int(src_tensor["dims"][1])
    ggml_type = int(src_tensor["type"])
    rbytes = row_byte_size(ggml_type, n_embd)

    if args.inspect_only:
        info = {
            "src_gguf": str(args.src_gguf.name),
            "arch": src_header["kvs"].get("general.architecture", "unknown"),
            "source_tensor": src_tensor["name"],
            "ggml_type": GGML_TYPE_INFO[ggml_type][0],
            "n_embd": n_embd,
            "target_vocab": n_vocab,
            "draft_vocab": args.draft_vocab,
            "full_head_mib": round((n_vocab * rbytes) / (1024.0 * 1024.0), 2),
            "draft_head_mib": round((args.draft_vocab * rbytes) / (1024.0 * 1024.0), 2),
            "saved_mib_per_draft_token": round(((n_vocab - args.draft_vocab) * rbytes) / (1024.0 * 1024.0), 2),
            "reduction_x": round(float(n_vocab) / float(args.draft_vocab), 2),
        }
        print(json.dumps(info, indent=2))
        return 0

    if not args.out_gguf:
        ap.error("--out-gguf is required unless --inspect-only or --self-test is set")

    counts, total = load_token_counts(n_vocab, args.counts_json, args.token_ids_jsonl)
    if total == 0 and not args.vocab_prior:
        ap.error("Provide --counts-json / --token-ids-jsonl for empirical calibration, or pass --vocab-prior")

    special_ids = []
    for k in ("tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"):
        if k in src_header["kvs"]:
            special_ids.append(int(src_header["kvs"][k]))

    d2t_ids, cov = select_d2t_ids(n_vocab, args.draft_vocab, counts, total, special_ids=special_ids)
    summary = write_d2t_sidecar_gguf(args.src_gguf, src_header, src_tensor, d2t_ids, cov, args.out_gguf)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
