#!/usr/bin/env python3
"""
Workstation Orion Wave 5 - Gemma-4 QAT-MTP On-Policy Distillation (GKD + AngelSpec D-PACE) on A100.

Eliminates BOTH Wave-4 MTP failure modes discovered empirically in #376 and #394:
  1. Zero-Overfit Data Scale: mixes 4,000+ diverse multi-domain prompts (`de_diverse`, `en_chat`,
     `code_diverse`, `json_tools`) with Orion's 480 trajectories and optional on-policy GKD
     teacher rollouts (never supervising CE on off-policy human text).
  2. Strict QAT-Only Provenance Guard: enforces `check_drafter_provenance()` (bit-aligned with
     `rooflab/wsp_inspect.py`, read-only mmap F32 norm/bias comparison `cos >= 0.995` and
     `rel_l2 <= 0.05`) BEFORE training and AFTER export so QAT Q4_0 and non-QAT Q8_0/BF16
     checkpoints are NEVER mixed, and frozen `token_embd.weight` is copied byte-verbatim.
  3. Tencent/AngelSpec D-PACE Dynamic Acceptance-Weighted Loss:
       w_t = stop_grad(prod_{j < t} clamp(q_j(y*_j), min=rho)), default rho=0.5
     over chunked checkpointed full-vocab (`V=262,144`) logits (zero extra matmuls, < 2 GiB logits).
  4. Hard Per-Domain OOD Validation Gate:
     Evaluates base QAT MTP (LoRA B=0) vs trained QAT MTP on strictly unseen disjoint OOD hold-out
     prompts across ALL 3 domains (`de_prose`, `code_refactor`, `json_agent`) under 100% honest
     autoregressive rollout (`eval_ar_rollout=True`). ABORTS export immediately if `E[tau]`
     regresses on ANY unseen domain!

Exports lossless F32 LoRA delta `.npz` (~1.2-8 MiB, strictly < 40 MiB Colab archive cap) bound by
SHA-256 to the exact QAT parent GGUF, plus built-in offline `--apply-lora-npz` mode that verifies
parent provenance and writes a zero-overhead merged Q4_0 GGUF v3 on local Orion disk.

Offline pure-CPU self-test (zero GPU, zero network):
  python3 train_gemma4_qat_mtp_dpace_a100.py --self-test

Offline pure-CPU LoRA merge into verified QAT base GGUF:
  python3 train_gemma4_qat_mtp_dpace_a100.py --apply-lora-npz \
      --base-gguf mtp-gemma-4-26B-A4B-it.gguf --lora-npz delta.npz --out-gguf merged.gguf

Environment knobs (optional):
  - HF_TOKEN                      : Optional Hugging Face token
  - ORION_W5_MTP_TARGET           : Preset in {gemma4-e2b, gemma4-26b} (default: gemma4-26b)
  - ORION_W5_MTP_BASE_GGUF        : Explicit QAT MTP base GGUF path (auto-fetched if unset)
  - ORION_W5_MTP_QAT_REF_GGUF     : Optional reference QAT GGUF for provenance check
  - ORION_W5_MTP_REQUIRE_QAT      : "1" (default) refuses non-QAT base checkpoints
  - ORION_W5_MTP_TEACHER_HF       : Override Hugging Face teacher repo
  - ORION_W5_MTP_CORPORA_TAR      : Corpora tarball (default: /content/w14_corpora_complete.tar.gz)
  - ORION_W5_MTP_EXTRA_SEQS       : Diverse open HF prompts mixed with Orion rows (default: 4000)
  - ORION_W5_MTP_GKD_FRAC         : Fraction of prompts run with on-policy GKD teacher rollout (default: 0.20)
  - ORION_W5_MTP_GKD_MAX_NEW      : Max new tokens for GKD on-policy teacher generation (default: 96)
  - ORION_W5_MTP_RANK             : LoRA rank r (default: 16)
  - ORION_W5_MTP_ALPHA            : LoRA alpha (default: 32.0)
  - ORION_W5_MTP_EPOCHS           : Training epochs (default: 3)
  - ORION_W5_MTP_HORIZON          : Rollout horizon K (default: 4)
  - ORION_W5_MTP_DPACE_RHO        : AngelSpec D-PACE floor rho in [0,1] (default: 0.5; <0 static gamma^t)
  - ORION_W5_MTP_LR               : Peak AdamW LR (default: 2e-4)
  - ORION_W5_MTP_MAX_SEQ_LEN      : Sequence cap (default: 384)
  - ORION_W5_MTP_BATCH_SIZE       : Micro-batch size (default: auto by VRAM: 8 on 80GB, 4 on 40GB, 2 on 24GB)
  - ORION_W5_MTP_GRAD_ACCUM       : Gradient accumulation steps (default: auto to keep eff_batch=16)
  - ORION_W5_MTP_LOGIT_CHUNK      : Token chunk size for full-vocab loss (default: auto 512/256/128)
  - ORION_W5_MTP_VOCAB_CHUNK      : Tiled BF16 vocab chunk size (default: 8192; 0 disables tiling)
  - ORION_W5_MTP_RAM_CACHE_GIB    : Host RAM shard cache budget in GiB (default: auto 45-55% avail RAM)
  - ORION_W5_MTP_TORCH_COMPILE    : "1" (default on sm>=80) enables optional torch.compile with safe fallback
  - ORION_W5_MTP_EVAL_EVERY_STEPS : Periodic OOD eval cadence in opt steps (default: 0 = 2x per epoch)
  - ORION_W5_MTP_EARLY_STOP_PATIENCE : Plateau early stopping patience in OOD evals (default: 3)
  - ORION_W5_MTP_STAGE0_MAX_S     : Stage-0 time budget guard in seconds (default: 900)
  - ORION_W5_MTP_MAX_DOM_DROP     : Max allowed OOD E[tau] regression on any domain (default: 0.0)
  - ORION_W5_MTP_MIN_OVERALL_GAIN : Min required mean OOD E[tau] gain to export (default: 0.005)
  - ORION_OUT_TAR                 : Output tar.gz path (< 40 MiB)
"""

from __future__ import annotations

import argparse
import collections
import copy
import datetime
import gc
import hashlib
import importlib.metadata
import json
import math
import mmap
import os
import random
import re
import resource
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Core-Dump Safety, Strict JSON & QAT-Only Target Catalog
# ---------------------------------------------------------------------------


def enforce_no_core_dumps() -> None:
    """Enforce RLIMIT_CORE=0 for this process and all inherited child processes."""
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except (ValueError, OSError):
        try:
            _, hard = resource.getrlimit(resource.RLIMIT_CORE)
            resource.setrlimit(resource.RLIMIT_CORE, (0, hard))
        except (ValueError, OSError):
            pass


enforce_no_core_dumps()
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ.setdefault("PYTHONUNBUFFERED", "1")

CONTENT_ROOT = Path(os.environ.get("ORION_WORK_ROOT") or ("/content" if Path("/content").is_dir() else "."))
WORK_DIR = CONTENT_ROOT / "w5_qat_mtp_work"
CACHE_ROOT = CONTENT_ROOT / "w5_qat_mtp_cache"
MODELS_DIR = CONTENT_ROOT / "w5_qat_mtp_models"
OUT_DIR = CONTENT_ROOT / "w5_qat_mtp_out"
HARD_TAR_LIMIT_BYTES = 40 * 1024 * 1024  # Strictly < 40 MiB

REQUIRED_OOD_DOMAINS = ("de_prose", "code_refactor", "json_agent")

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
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

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30

GGML_TYPE_SPEC: Dict[int, Tuple[str, int, int]] = {
    GGML_TYPE_F32: ("F32", 1, 4),
    GGML_TYPE_F16: ("F16", 1, 2),
    GGML_TYPE_Q4_0: ("Q4_0", 32, 18),
    GGML_TYPE_Q8_0: ("Q8_0", 32, 34),
    GGML_TYPE_BF16: ("BF16", 1, 2),
}

_SCALAR_FMTS: Dict[int, Tuple[str, int]] = {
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

# Exact F32 norm/bias/scale selector matching rooflab/wsp_inspect.py
_NORM_BIAS_TENSOR_RE = re.compile(r"(?:norm|bias|scale|rope_freqs)", re.IGNORECASE)
_NON_QAT_FILENAME_RE = re.compile(r"(?:q8_0|bf16|f16|imatrix|non[-_]?qat)", re.IGNORECASE)
ADAPTABLE_LINEAR_RE = re.compile(
    r"^(?:nextn\.(?:pre_projection|post_projection)\.weight|"
    r"blk\.\d+\.(?:attn_q|attn_output|ffn_gate|ffn_up|ffn_down)\.weight)$"
)

# Strictly QAT-only Gemma-4 MTP presets (verified in Wave-4 #394: QAT Q4_0 != non-QAT Q8_0!)
QAT_MTP_CATALOG: Dict[str, Dict[str, Any]] = {
    "gemma4-e2b": {
        "key": "gemma4-e2b",
        "corpora_prefix": "gemma4-e2b",
        "default_teacher_hf": "unsloth/gemma-4-E2B-it",
        "fallback_teacher_hf": "google/gemma-4-E2B-it",
        "needs_bnb": False,
        "qat_mtp_hf_repo": "ggml-org/gemma-4-E2B-it-GGUF",
        "qat_mtp_fallback_repos": ["unsloth/gemma-4-E2B-it-qat-GGUF", "unsloth/gemma-4-E2B-it-GGUF"],
        "qat_mtp_filename": "mtp-gemma-4-E2B-it-Q4_0.gguf",
        "expected_qat_sha256_prefix": "718d3a44057924d5",
        "d_tgt": 1536,
        "d_mtp": 256,
        "target_swa_kv_layer": 13,
        "target_glob_kv_layer": 14,
        "swa_window": 512,
        "n_vocab": 262144,
        "export_stem": "mtp-gemma-4-E2B-it-qat-dpace",
    },
    "gemma4-26b": {
        "key": "gemma4-26b",
        "corpora_prefix": "gemma4-26b",
        "default_teacher_hf": "unsloth/gemma-4-26B-A4B-it",
        "fallback_teacher_hf": "google/gemma-4-26B-A4B-it",
        "needs_bnb": True,
        "bf16_vram_min_mib": 70000,
        "qat_mtp_hf_repo": "unsloth/gemma-4-26B-A4B-it-qat-GGUF",
        "qat_mtp_fallback_repos": ["unsloth/gemma-4-26B-A4B-it-GGUF", "ggml-org/gemma-4-26B-A4B-it-GGUF"],
        "qat_mtp_filename": "mtp-gemma-4-26B-A4B-it.gguf",
        "expected_qat_sha256_prefix": "",
        "d_tgt": 2816,
        "d_mtp": 1024,
        "target_swa_kv_layer": 28,
        "target_glob_kv_layer": 29,
        "swa_window": 1024,
        "n_vocab": 262144,
        "export_stem": "mtp-gemma-4-26B-A4B-it-qat-dpace",
    },
}

# Finalized 9-pillar 100% domain mix (sum = 1.00, combined German = 22%, strictly disjoint from P52 eval prompts):
# cs_code 17% | de_prose 14% | de_legal_fin 8% | physics_math 12% | biology_life 11% |
# chem_eng 10% | long_ctx_rag 9% | json_agent 10% | en_science 9%
DIVERSE_HF_BUCKETS: List[Tuple[str, str, float, List[Tuple[str, Optional[str], str]]]] = [
    (
        "cs_code",
        "code_refactor",
        0.17,
        [
            ("iamtarun/python_code_instructions_18k_alpaca", None, "train"),
            ("ise-uiuc/Magicoder-Evol-Instruct-110K", None, "train"),
            ("m-a-p/CodeFeedback-Filtered-Instruction", None, "train"),
        ],
    ),
    (
        "de_prose",
        "de_prose",
        0.14,
        [
            ("FreedomIntelligence/alpaca-gpt4-deutsch", None, "train"),
            ("mayflowergmbh/oasst_de", None, "train"),
            ("DiscoResearch/germanrag", None, "train"),
        ],
    ),
    (
        "de_legal_fin",
        "de_prose",
        0.08,
        [
            ("DiscoResearch/germanrag", None, "train"),
            ("FreedomIntelligence/alpaca-gpt4-deutsch", None, "train"),
            ("mayflowergmbh/oasst_de", None, "train"),
        ],
    ),
    (
        "physics_math",
        "stem_science",
        0.12,
        [
            ("allenai/sciq", None, "train"),
            ("meta-math/MetaMathQA", None, "train"),
            ("TIGER-Lab/WebInstructSub", None, "train"),
        ],
    ),
    (
        "biology_life",
        "stem_science",
        0.11,
        [
            ("qiaojin/PubMedQA", "pqa_artificial", "train"),
            ("allenai/sciq", None, "validation"),
            ("TIGER-Lab/WebInstructSub", None, "train"),
        ],
    ),
    (
        "chem_eng",
        "stem_science",
        0.10,
        [
            ("allenai/sciq", None, "test"),
            ("TIGER-Lab/WebInstructSub", None, "train"),
            ("HuggingFaceH4/ultrachat_200k", None, "train_sft"),
        ],
    ),
    (
        "long_ctx_rag",
        "long_ctx_rag",
        0.09,
        [
            ("DiscoResearch/germanrag", None, "train"),
            ("rajpurkar/squad_v2", None, "train"),
            ("HuggingFaceH4/ultrachat_200k", None, "train_sft"),
        ],
    ),
    (
        "json_agent",
        "json_agent",
        0.10,
        [
            ("NousResearch/hermes-function-calling-v1", None, "train"),
            ("glaiveai/glaive-function-calling-v2", None, "train"),
        ],
    ),
    (
        "en_science",
        "en_science",
        0.09,
        [
            ("HuggingFaceH4/ultrachat_200k", None, "train_sft"),
            ("Open-Orca/SlimOrca-Dedup", None, "train"),
        ],
    ),
]


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [w5-qat-mtp] {msg}", flush=True)


def sanitize_finite(obj: Any) -> Any:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float in strict JSON: {obj!r}")
        return obj
    if isinstance(obj, dict):
        return {str(k): sanitize_finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_finite(x) for x in obj]
    return obj


def strict_json_dumps(obj: Any) -> str:
    return json.dumps(sanitize_finite(obj), indent=2, ensure_ascii=False, allow_nan=False)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def probe_host_ram_gib() -> float:
    """Return available host RAM in GiB from /proc/meminfo (safe offline fallback: 16.0)."""
    try:
        info: Dict[str, int] = {}
        for ln in Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace").splitlines():
            parts = ln.split(":")
            if len(parts) == 2:
                toks = parts[1].strip().split()
                if toks and toks[0].isdigit():
                    info[parts[0].strip()] = int(toks[0])
        kb = info.get("MemAvailable") or info.get("MemFree") or info.get("MemTotal") or 0
        if kb > 0:
            return round(float(kb) / (1024.0 * 1024.0), 2)
    except OSError:
        pass
    return 16.0


def select_vram_turbo_profile(vram_mib: int, avail_ram_gib: float = 32.0) -> Dict[str, Any]:
    """
    Hardware-adaptive Ampere/Hopper Tensor-Core profile scaling batch size, token/vocab chunking,
    and host High-RAM shard pre-cache budget cleanly across H100 80GB, A100 40/80GB, L4 24GB, and T4.
    """
    vm = int(vram_mib)
    ram = max(2.0, float(avail_ram_gib))
    if vm >= 70000:
        return {
            "tier": "h100_a100_80gb",
            "batch_size": 8,
            "grad_accum": 2,
            "logit_chunk": 512,
            "vocab_chunk": 8192,
            "ram_cache_budget_gib": round(max(4.0, min(64.0, ram * 0.55)), 2),
        }
    if vm >= 36000:
        return {
            "tier": "a100_40gb",
            "batch_size": 4,
            "grad_accum": 4,
            "logit_chunk": 256,
            "vocab_chunk": 8192,
            "ram_cache_budget_gib": round(max(4.0, min(48.0, ram * 0.50)), 2),
        }
    if vm >= 20000:
        return {
            "tier": "l4_24gb",
            "batch_size": 2,
            "grad_accum": 8,
            "logit_chunk": 128,
            "vocab_chunk": 8192,
            "ram_cache_budget_gib": round(max(2.0, min(28.0, ram * 0.45)), 2),
        }
    return {
        "tier": "t4_or_cpu",
        "batch_size": 1,
        "grad_accum": 8,
        "logit_chunk": 128,
        "vocab_chunk": 8192,
        "ram_cache_budget_gib": round(max(1.0, min(12.0, ram * 0.35)), 2),
    }


def tiled_logsumexp_np(logits: np.ndarray, vocab_chunk: int = 8192) -> np.ndarray:
    """Exact tiled online logsumexp reference (zero approximation vs full-vocab logsumexp)."""
    x = np.asarray(logits, dtype=np.float64)
    if x.ndim < 1 or x.shape[-1] == 0:
        raise ValueError(f"Expected non-empty vocab axis, got shape={x.shape}")
    v = int(x.shape[-1])
    vc = max(1, int(vocab_chunk)) if vocab_chunk > 0 else v
    lse: Optional[np.ndarray] = None
    for v0 in range(0, v, vc):
        tile = x[..., v0 : min(v, v0 + vc)]
        m = np.max(tile, axis=-1, keepdims=True)
        tlse = m[..., 0] + np.log(np.sum(np.exp(tile - m), axis=-1))
        lse = tlse if lse is None else np.logaddexp(lse, tlse)
    assert lse is not None
    return lse


def build_length_bucketed_batches(
    recs: Sequence[Dict[str, Any]],
    batch_size: int,
    rng: random.Random,
    *,
    length_jitter: int = 16,
) -> List[List[Dict[str, Any]]]:
    """
    Group shards of similar sequence length (with stochastic jitter) into dense micro-batches
    to minimize padding waste while preserving full cross-epoch randomness.
    """
    bs = max(1, int(batch_size))
    if not recs:
        return []
    keyed = [
        (int(r.get("n_tokens", 128)) + rng.randint(-length_jitter, length_jitter), rng.random(), r)
        for r in recs
    ]
    keyed.sort(key=lambda t: (t[0], t[1]))
    batches: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = []
    for _, _, r in keyed:
        cur.append(r)
        if len(cur) >= bs:
            batches.append(cur)
            cur = []
    if cur:
        batches.append(cur)
    rng.shuffle(batches)
    return batches


# ---------------------------------------------------------------------------
# 2. GGUF v3 I/O, GGML Q4_0 Quantizer & QAT-Only Provenance Guard
# ---------------------------------------------------------------------------


def _read_exact(f: BinaryIO, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"Unexpected EOF reading {n} bytes (got {len(buf)})")
    return buf


def _read_gguf_str(f: BinaryIO) -> str:
    (n,) = struct.unpack("<Q", _read_exact(f, 8))
    return _read_exact(f, n).decode("utf-8", errors="replace")


def _write_gguf_str(buf: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    buf.extend(struct.pack("<Q", len(b)))
    buf.extend(b)


def _read_gguf_val(f: BinaryIO, vt: int) -> Any:
    if vt in _SCALAR_FMTS:
        fmt, sz = _SCALAR_FMTS[vt]
        return struct.unpack(fmt, _read_exact(f, sz))[0]
    if vt == GGUF_TYPE_STRING:
        return _read_gguf_str(f)
    if vt == GGUF_TYPE_ARRAY:
        et, cnt = struct.unpack("<IQ", _read_exact(f, 12))
        if et in _SCALAR_FMTS:
            fmt, sz = _SCALAR_FMTS[et]
            raw = _read_exact(f, cnt * sz)
            return list(struct.unpack("<" + fmt[1] * cnt, raw)) if cnt > 0 else []
        if et == GGUF_TYPE_STRING:
            return [_read_gguf_str(f) for _ in range(cnt)]
        return [_read_gguf_val(f, et) for _ in range(cnt)]
    raise ValueError(f"Unsupported GGUF metadata type {vt}")


def _write_gguf_val(buf: bytearray, vt: int, val: Any) -> None:
    if vt in _SCALAR_FMTS:
        fmt, _ = _SCALAR_FMTS[vt]
        buf.extend(struct.pack(fmt, val))
        return
    if vt == GGUF_TYPE_STRING:
        _write_gguf_str(buf, str(val))
        return
    if vt == GGUF_TYPE_ARRAY:
        if not isinstance(val, tuple) or len(val) != 2:
            raise ValueError("Array KV values must be stored as (elem_type, items)")
        et, items = val
        buf.extend(struct.pack("<IQ", int(et), len(items)))
        if et in _SCALAR_FMTS:
            fmt, _ = _SCALAR_FMTS[et]
            if items:
                buf.extend(struct.pack("<" + fmt[1] * len(items), *items))
        elif et == GGUF_TYPE_STRING:
            for s in items:
                _write_gguf_str(buf, str(s))
        else:
            for item in items:
                _write_gguf_val(buf, et, item)
        return
    raise ValueError(f"Unsupported GGUF write type {vt}")


def _read_gguf_val_typed(f: BinaryIO, vt: int) -> Tuple[Any, Any]:
    """Return (python_val, typed_write_val) preserving exact array element types for lossless re-export."""
    if vt == GGUF_TYPE_ARRAY:
        et, cnt = struct.unpack("<IQ", _read_exact(f, 12))
        if et in _SCALAR_FMTS:
            fmt, sz = _SCALAR_FMTS[et]
            raw = _read_exact(f, cnt * sz)
            items = list(struct.unpack("<" + fmt[1] * cnt, raw)) if cnt > 0 else []
        elif et == GGUF_TYPE_STRING:
            items = [_read_gguf_str(f) for _ in range(cnt)]
        else:
            items = [_read_gguf_val(f, et) for _ in range(cnt)]
        return items, (et, items)
    v = _read_gguf_val(f, vt)
    return v, v


def compute_ggml_nbytes(dims: Sequence[int], ggml_type_id: int) -> Tuple[int, int]:
    n_el = 1
    for d in dims:
        n_el *= int(d)
    if ggml_type_id not in GGML_TYPE_SPEC:
        return n_el, 0
    _, bs, ts = GGML_TYPE_SPEC[ggml_type_id]
    return n_el, ((n_el + bs - 1) // bs) * ts


def read_gguf_full(path: Path) -> Dict[str, Any]:
    """Parse full GGUF v2/v3 header, KV list, tensor table, and aligned data_offset."""
    with path.open("rb") as f:
        if _read_exact(f, 4) != GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file: {path}")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(f, 20))
        if ver not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {ver}")
        kv_list: List[Tuple[str, int, Any]] = []
        kv_map: Dict[str, Any] = {}
        for _ in range(n_kv):
            k = _read_gguf_str(f)
            (vt,) = struct.unpack("<I", _read_exact(f, 4))
            py_v, wr_v = _read_gguf_val_typed(f, vt)
            kv_list.append((k, vt, wr_v))
            kv_map[k] = py_v
        tensors: List[Dict[str, Any]] = []
        for _ in range(n_tensors):
            name = _read_gguf_str(f)
            (nd,) = struct.unpack("<I", _read_exact(f, 4))
            dims = list(struct.unpack("<" + "Q" * nd, _read_exact(f, 8 * nd)))
            tid, off = struct.unpack("<IQ", _read_exact(f, 12))
            tname = GGML_TYPE_SPEC.get(tid, (f"UNKNOWN_{tid}", 1, 0))[0]
            nel, nb = compute_ggml_nbytes(dims, tid)
            tensors.append({
                "name": name,
                "dims": dims,
                "type": tid,
                "type_name": tname,
                "offset": off,
                "n_elements": nel,
                "nbytes": nb,
            })
        align = int(kv_map.get("general.alignment", 32))
        pos = f.tell()
        rem = pos % align
        data_offset = pos if rem == 0 else pos + (align - rem)
    return {
        "version": ver,
        "alignment": align,
        "data_offset": data_offset,
        "kv_list": kv_list,
        "kv_map": kv_map,
        "tensors": tensors,
    }


def _compare_f32_vectors(va: np.ndarray, vb: np.ndarray) -> Tuple[float, float, float, bool]:
    fa = va.astype(np.float64, copy=False)
    fb = vb.astype(np.float64, copy=False)
    if not (np.all(np.isfinite(fa)) and np.all(np.isfinite(fb))):
        return 0.0, 1.0, 1.0, False
    diff = np.abs(fa - fb)
    max_abs = float(np.max(diff)) if diff.size > 0 else 0.0
    na = float(np.linalg.norm(fa))
    nb = float(np.linalg.norm(fb))
    if na == 0.0 and nb == 0.0:
        return 1.0, 0.0, 0.0, True
    if na == 0.0 or nb == 0.0:
        return 0.0, 1.0, max_abs, True
    cos = max(-1.0, min(1.0, float(np.dot(fa, fb) / (na * nb))))
    rel_l2 = float(np.linalg.norm(fa - fb) / max(na, nb))
    return cos, rel_l2, max_abs, True


def check_drafter_provenance(
    path_a: Path,
    path_b: Path,
    *,
    cos_threshold: float = 0.995,
    rel_l2_threshold: float = 0.05,
    max_tensor_bytes: int = 16 * 1024 * 1024,
) -> Dict[str, Any]:
    """
    Read-only mmap F32 norm/bias provenance verifier bit-aligned with
    `rooflab/wsp_inspect.py::check_drafter_provenance`.
    Catches incompatible checkpoints (e.g. QAT Q4_0 vs non-QAT Q8_0) with `PROVENANCE_MISMATCH`.
    """
    pa, pb = Path(path_a), Path(path_b)
    sa, sb = pa.stat().st_size, pb.stat().st_size
    ia, ib = read_gguf_full(pa), read_gguf_full(pb)
    arch_a = str(ia["kv_map"].get("general.architecture", "unknown"))
    arch_b = str(ib["kv_map"].get("general.architecture", "unknown"))
    issues: List[str] = []
    if arch_a != arch_b:
        issues.append(f"Architecture mismatch: {arch_a!r} vs {arch_b!r}")

    ma = {t["name"]: t for t in ia["tensors"]}
    mb = {t["name"]: t for t in ib["tensors"]}
    common_f32: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for name in sorted(set(ma.keys()) & set(mb.keys())):
        ta, tb = ma[name], mb[name]
        if ta["dims"] != tb["dims"]:
            issues.append(f"Shape mismatch on {name}: {ta['dims']} vs {tb['dims']}")
            continue
        if ta["type"] == GGML_TYPE_F32 and tb["type"] == GGML_TYPE_F32 and 0 < ta["nbytes"] <= max_tensor_bytes:
            common_f32.append((ta, tb))

    if issues:
        return {"status": "SCHEMA_MISMATCH", "compatible": False, "n_compared": 0, "n_failed": 0, "issues": issues}

    selected = [(ta, tb) for ta, tb in common_f32 if _NORM_BIAS_TENSOR_RE.search(ta["name"])] or list(common_f32)
    if not selected:
        return {"status": "INSUFFICIENT_F32_TENSORS", "compatible": False, "n_compared": 0, "n_failed": 0, "issues": []}

    comps: List[Dict[str, Any]] = []
    with pa.open("rb") as fa, pb.open("rb") as fb:
        mm_a = mmap.mmap(fa.fileno(), 0, access=mmap.ACCESS_READ)
        mm_b = mmap.mmap(fb.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            for ta, tb in selected:
                oa = ia["data_offset"] + ta["offset"]
                ob = ib["data_offset"] + tb["offset"]
                if oa + ta["nbytes"] > sa or ob + tb["nbytes"] > sb:
                    issues.append(f"Truncated slice for {ta['name']}")
                    continue
                va = np.frombuffer(mm_a[oa : oa + ta["nbytes"]], dtype=np.float32)
                vb = np.frombuffer(mm_b[ob : ob + tb["nbytes"]], dtype=np.float32)
                cos, rl2, mabs, fin = _compare_f32_vectors(va, vb)
                ok = fin and (cos >= cos_threshold) and (rl2 <= rel_l2_threshold)
                comps.append({
                    "name": ta["name"],
                    "cosine_similarity": round(cos, 6),
                    "rel_l2_diff": round(rl2, 6),
                    "max_abs_diff": round(mabs, 6),
                    "passed": ok,
                })
        finally:
            mm_a.close()
            mm_b.close()

    n_failed = sum(1 for c in comps if not c["passed"])
    min_cos = min(c["cosine_similarity"] for c in comps) if comps else 0.0
    max_rl2 = max(c["rel_l2_diff"] for c in comps) if comps else 1.0
    status = "SCHEMA_MISMATCH" if issues else ("PROVENANCE_MISMATCH" if n_failed > 0 else "PASS")
    return {
        "status": status,
        "compatible": status == "PASS",
        "arch_a": arch_a,
        "arch_b": arch_b,
        "n_compared": len(comps),
        "n_passed": len(comps) - n_failed,
        "n_failed": n_failed,
        "min_cosine_similarity": round(min_cos, 6),
        "max_rel_l2_diff": round(max_rl2, 6),
        "cos_threshold": cos_threshold,
        "rel_l2_threshold": rel_l2_threshold,
        "issues": issues,
    }


def enforce_qat_base_guard(
    base_gguf_path: Path,
    spec: Dict[str, Any],
    *,
    qat_ref_gguf: Optional[Path] = None,
    require_qat: bool = True,
) -> Dict[str, Any]:
    """
    Hard pre-training guard preventing accidental QAT vs non-QAT checkpoint mixing:
      1. Rejects non-QAT filenames (`Q8_0`, `BF16`, `F16`, `imatrix`) when `require_qat=True`.
      2. Verifies `general.architecture == 'gemma4-assistant'` and Q4_0 base weights.
      3. Verifies known official QAT SHA-256 prefix when specified on the preset.
      4. If `qat_ref_gguf` is provided, runs `check_drafter_provenance(base_gguf_path, qat_ref_gguf)`.
    """
    info = read_gguf_full(base_gguf_path)
    arch = str(info["kv_map"].get("general.architecture", ""))
    if arch != "gemma4-assistant":
        raise ValueError(f"Expected general.architecture='gemma4-assistant', got {arch!r}")

    fname = base_gguf_path.name
    if require_qat and _NON_QAT_FILENAME_RE.search(fname):
        raise ValueError(
            f"QAT_PROVENANCE_BLOCK: refusing non-QAT MTP checkpoint {fname!r} "
            "(Wave-4 #394 proved Q8_0/BF16/imatrix MTPs are non-QAT and incompatible with QAT targets)"
        )

    tmap = {t["name"]: t for t in info["tensors"]}
    emb_t = tmap.get("token_embd.weight")
    if require_qat and emb_t is not None and emb_t["type"] != GGML_TYPE_Q4_0:
        raise ValueError(
            f"QAT_PROVENANCE_BLOCK: expected Q4_0 token_embd.weight for Google QAT MTP, got {emb_t['type_name']}"
        )

    sha = sha256_file(base_gguf_path)
    exp_pref = str(spec.get("expected_qat_sha256_prefix") or "").strip().lower()
    if require_qat and exp_pref and not sha.lower().startswith(exp_pref):
        log(f"WARNING: base GGUF sha256={sha[:16]} differs from catalog prefix {exp_pref} (custom QAT path)")

    prov: Optional[Dict[str, Any]] = None
    if qat_ref_gguf is not None:
        prov = check_drafter_provenance(base_gguf_path, qat_ref_gguf)
        if not prov["compatible"]:
            raise ValueError(f"QAT_PROVENANCE_MISMATCH vs reference {qat_ref_gguf.name}: {prov}")

    return {
        "verified": True,
        "require_qat": bool(require_qat),
        "filename": fname,
        "sha256": sha,
        "architecture": arch,
        "token_embd_dtype": emb_t["type_name"] if emb_t else "missing",
        "reference_provenance": prov,
    }


def quantize_f32_to_ggml_q4_0(arr_f32: np.ndarray) -> bytes:
    x = np.ascontiguousarray(arr_f32, dtype=np.float32)
    if x.shape[-1] % 32 != 0:
        raise ValueError(f"Q4_0 requires inner dim divisible by 32, got shape={x.shape}")
    blocks = x.reshape(-1, 32)
    idx_max = np.argmax(np.abs(blocks), axis=1)
    signed_max = blocks[np.arange(blocks.shape[0]), idx_max]
    d = (signed_max / -8.0).astype(np.float32)
    inv_d = np.where(d != 0.0, 1.0 / d, 0.0).astype(np.float32)
    q = np.clip(np.floor(blocks * inv_d[:, None] + 8.5), 0, 15).astype(np.uint8)
    packed = (q[:, :16] | (q[:, 16:] << 4)).astype(np.uint8)
    d_bytes = d.astype("<f2").view(np.uint8).reshape(-1, 2)
    return np.concatenate([d_bytes, packed], axis=1).tobytes()


def dequantize_tensor_np(raw: bytes, ggml_type: int, dims: Sequence[int]) -> np.ndarray:
    shape_pt = tuple(reversed([int(d) for d in dims]))
    n_el = 1
    for s in shape_pt:
        n_el *= s
    if ggml_type == GGML_TYPE_F32:
        return np.frombuffer(raw, dtype="<f4").copy().reshape(shape_pt)
    if ggml_type == GGML_TYPE_F16:
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape_pt)
    if ggml_type == GGML_TYPE_BF16:
        u16 = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
        return (u16 << 16).view("<f4").reshape(shape_pt)
    if ggml_type == GGML_TYPE_Q4_0:
        nb = n_el // 32
        buf = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 18)
        d = buf[:, :2].copy().view("<f2").astype(np.float32)
        qs = buf[:, 2:]
        lo = (qs & 0x0F).astype(np.int32) - 8
        hi = (qs >> 4).astype(np.int32) - 8
        return (np.concatenate([lo, hi], axis=1).astype(np.float32) * d).reshape(shape_pt)
    if ggml_type == GGML_TYPE_Q8_0:
        nb = n_el // 32
        buf = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 34)
        d = buf[:, :2].copy().view("<f2").astype(np.float32)
        qs = buf[:, 2:].view(np.int8).astype(np.float32)
        return (qs * d).reshape(shape_pt)
    raise ValueError(f"Unsupported GGML dtype id {ggml_type} for dequantization")


def merge_lora_npz_into_qat_gguf(
    base_gguf_path: Path,
    lora_npz_path: Path,
    out_gguf_path: Path,
    *,
    verify_parent_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Apply a trained F32 LoRA `.npz` (`W' = W_base + scale * B @ A`) onto a verified QAT base GGUF,
    copying `token_embd.weight` and all F32 norms BYTE-VERBATIM (zero double-quantization drift!),
    and verify post-export provenance (`min_cos == 1.0, max_rel_l2 == 0.0`).
    """
    base_sha = sha256_file(base_gguf_path)
    if verify_parent_sha256 and base_sha.lower() != verify_parent_sha256.strip().lower():
        raise ValueError(
            f"PARENT_SHA256_MISMATCH: base GGUF {base_sha[:16]} != LoRA parent {verify_parent_sha256[:16]}"
        )
    npz = np.load(str(lora_npz_path))
    adapted_names = sorted({k[:-3] for k in npz.files if k.endswith("::a")})
    info = read_gguf_full(base_gguf_path)
    align = int(info["alignment"])
    data_off_in = int(info["data_offset"])

    out_tensors: List[Dict[str, Any]] = []
    cur_off = 0
    adapted_cnt = 0
    verbatim_cnt = 0

    with base_gguf_path.open("rb") as fin:
        for td in info["tensors"]:
            tname = td["name"]
            dims = td["dims"]
            orig_type = td["type"]
            fin.seek(data_off_in + td["offset"])
            raw_in = _read_exact(fin, td["nbytes"])

            if tname in adapted_names:
                w_base = dequantize_tensor_np(raw_in, orig_type, dims)
                la = npz[f"{tname}::a"].astype(np.float32)
                lb = npz[f"{tname}::b"].astype(np.float32)
                sc = float(npz[f"{tname}::scale"].reshape(-1)[0])
                w_merged = w_base + (lb @ la) * sc
                if orig_type == GGML_TYPE_Q4_0 and len(dims) >= 2 and dims[0] % 32 == 0:
                    raw_out = quantize_f32_to_ggml_q4_0(w_merged)
                    out_type = GGML_TYPE_Q4_0
                else:
                    raw_out = np.ascontiguousarray(w_merged, dtype="<f4").tobytes()
                    out_type = GGML_TYPE_F32
                adapted_cnt += 1
            else:
                # Copy token_embd.weight + all F32 norms/scales byte-verbatim!
                raw_out = raw_in
                out_type = orig_type
                verbatim_cnt += 1

            out_tensors.append({"name": tname, "dims": dims, "type": out_type, "offset": cur_off, "raw": raw_out})
            cur_off = ((cur_off + len(raw_out) + align - 1) // align) * align

    hdr = bytearray()
    hdr.extend(GGUF_MAGIC)
    hdr.extend(struct.pack("<IQQ", GGUF_VERSION, len(out_tensors), len(info["kv_list"])))
    for k, vt, val in info["kv_list"]:
        _write_gguf_str(hdr, k)
        hdr.extend(struct.pack("<I", vt))
        _write_gguf_val(hdr, vt, val)
    for td in out_tensors:
        _write_gguf_str(hdr, td["name"])
        hdr.extend(struct.pack("<I", len(td["dims"])))
        for d in td["dims"]:
            hdr.extend(struct.pack("<Q", d))
        hdr.extend(struct.pack("<IQ", td["type"], td["offset"]))
    pad_hdr = ((len(hdr) + align - 1) // align) * align - len(hdr)
    if pad_hdr > 0:
        hdr.extend(b"\x00" * pad_hdr)

    out_gguf_path.parent.mkdir(parents=True, exist_ok=True)
    with out_gguf_path.open("wb") as fout:
        fout.write(hdr)
        written = 0
        for td in out_tensors:
            if written < td["offset"]:
                fout.write(b"\x00" * (td["offset"] - written))
                written = td["offset"]
            fout.write(td["raw"])
            written += len(td["raw"])

    post_prov = check_drafter_provenance(base_gguf_path, out_gguf_path)
    if not post_prov["compatible"]:
        out_gguf_path.unlink(missing_ok=True)
        raise RuntimeError(f"Post-merge provenance verification FAILED: {post_prov}")

    return {
        "path": str(out_gguf_path),
        "size_mib": round(out_gguf_path.stat().st_size / 1048576.0, 3),
        "sha256": sha256_file(out_gguf_path),
        "adapted_tensors": adapted_cnt,
        "copied_verbatim_tensors": verbatim_cnt,
        "post_provenance": post_prov,
    }


# ---------------------------------------------------------------------------
# 3. AngelSpec D-PACE Math, Diverse Multi-Domain Splitter & Hard OOD Domain Gate
# ---------------------------------------------------------------------------


def compute_dpace_prefix_weights_np(q_probs: np.ndarray, rho: float = 0.5) -> np.ndarray:
    """
    Pure-NumPy Tencent/AngelSpec D-PACE dynamic acceptance-weighted prefix weights:
      w_0 = 1.0
      w_t = prod_{j < t} clamp(q_j(y*_j), min=rho, max=1.0)
    """
    q = np.asarray(q_probs, dtype=np.float64)
    if q.ndim < 1 or q.shape[-1] == 0:
        raise ValueError(f"q_probs must have non-empty horizon axis, got shape={q.shape}")
    rho_f = float(rho)
    if not math.isfinite(rho_f) or rho_f < 0.0 or rho_f > 1.0:
        raise ValueError(f"D-PACE rho must be finite in [0.0, 1.0], got {rho}")
    w = np.ones_like(q, dtype=np.float64)
    if q.shape[-1] > 1:
        w[..., 1:] = np.cumprod(np.clip(q[..., :-1], rho_f, 1.0), axis=-1)
    return w


def evaluate_ood_domain_gate(
    base_by_domain: Mapping[str, Mapping[str, Any]],
    cand_by_domain: Mapping[str, Mapping[str, Any]],
    *,
    required_domains: Sequence[str] = REQUIRED_OOD_DOMAINS,
    max_domain_drop: float = 0.0,
    min_overall_gain: float = 0.005,
) -> Dict[str, Any]:
    """
    Hard anti-overfit OOD validation gate:
      - Requires ALL required domains (`de_prose`, `code_refactor`, `json_agent`) present
      - ABORTS export if ANY unseen domain regresses (`cand_e_tau - base_e_tau < -max_domain_drop`)
      - Requires net positive mean OOD E[tau] improvement >= `min_overall_gain`
    """
    per_domain: Dict[str, Any] = {}
    regressed: List[str] = []
    missing: List[str] = []
    base_taus: List[float] = []
    cand_taus: List[float] = []

    for dom in required_domains:
        if dom not in base_by_domain or dom not in cand_by_domain:
            missing.append(dom)
            continue
        b_tau = float(base_by_domain[dom]["e_tau"])
        c_tau = float(cand_by_domain[dom]["e_tau"])
        delta = c_tau - b_tau
        dom_pass = delta >= -float(max_domain_drop) - 1e-9
        if not dom_pass:
            regressed.append(f"{dom}({delta:+.4f})")
        per_domain[dom] = {
            "base_e_tau": round(b_tau, 4),
            "cand_e_tau": round(c_tau, 4),
            "delta_e_tau": round(delta, 4),
            "pass": dom_pass,
        }
        base_taus.append(b_tau)
        cand_taus.append(c_tau)

    mean_base = sum(base_taus) / len(base_taus) if base_taus else 1.0
    mean_cand = sum(cand_taus) / len(cand_taus) if cand_taus else 1.0
    mean_delta = mean_cand - mean_base

    if missing:
        verdict = "ABORTED_MISSING_DOMAINS"
        allow_export = False
        reason = f"Missing required OOD domains: {missing}"
    elif regressed:
        verdict = "ABORTED_OOD_REGRESSION"
        allow_export = False
        reason = f"OOD domain regression detected: {', '.join(regressed)}"
    elif mean_delta < float(min_overall_gain) - 1e-9:
        verdict = "ABORTED_INSUFFICIENT_GAIN"
        allow_export = False
        reason = f"Mean OOD E[tau] gain {mean_delta:+.4f} < required {min_overall_gain:+.4f}"
    else:
        verdict = "PASS_EXPORT_APPROVED"
        allow_export = True
        reason = f"All {len(required_domains)} unseen domains non-regressing; mean OOD E[tau] {mean_base:.4f} -> {mean_cand:.4f} ({mean_delta:+.4f})"

    return {
        "verdict": verdict,
        "allow_export": allow_export,
        "reason": reason,
        "mean_base_e_tau": round(mean_base, 4),
        "mean_cand_e_tau": round(mean_cand, 4),
        "mean_delta_e_tau": round(mean_delta, 4),
        "max_domain_drop": float(max_domain_drop),
        "min_overall_gain": float(min_overall_gain),
        "per_domain": per_domain,
    }


def compute_prompt_group_key(rec: Mapping[str, Any]) -> str:
    msgs = rec.get("messages") or []
    user_txt = ""
    for m in msgs:
        if isinstance(m, Mapping) and m.get("role") == "user":
            user_txt = str(m.get("content") or "")
            break
    cleaned = re.sub(r"#\d+|\b\d+\b", "#N", user_txt.strip().lower())
    cleaned = re.sub(r"\s+", " ", cleaned)
    return f"{rec.get('_source', 'unk')}:{rec.get('_domain', 'unk')}:{cleaned[:48]}"


def split_train_eval_by_domain_disjoint(
    shard_records: Sequence[Dict[str, Any]],
    *,
    required_domains: Sequence[str] = REQUIRED_OOD_DOMAINS,
    eval_per_domain: int = 40,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    """Prefix-grouped strictly disjoint train/eval split guaranteeing OOD hold-out per required domain."""
    rng = random.Random(seed)
    by_dom: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for rec in shard_records:
        by_dom[str(rec.get("eval_domain") or rec.get("domain") or "other")].append(rec)

    train_recs: List[Dict[str, Any]] = []
    eval_by_dom: Dict[str, List[Dict[str, Any]]] = {}

    for dom, items in sorted(by_dom.items()):
        groups: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for it in items:
            groups[str(it.get("group_key") or it["file"])].append(it)
        gkeys = sorted(groups.keys())
        rng.shuffle(gkeys)

        if dom in required_domains:
            target_ev = max(1, min(int(eval_per_domain), max(1, len(items) // 5)))
            ev_list: List[Dict[str, Any]] = []
            tr_list: List[Dict[str, Any]] = []
            for gk in gkeys:
                b = groups[gk]
                if len(ev_list) < target_ev and (len(ev_list) + len(b) <= max(target_ev + 8, len(items) // 2)):
                    ev_list.extend(b)
                else:
                    tr_list.extend(b)
            if not tr_list and len(ev_list) > 1:
                tr_list = ev_list[1:]
                ev_list = ev_list[:1]
            train_recs.extend(tr_list)
            eval_by_dom[dom] = ev_list
        else:
            train_recs.extend(items)

    return train_recs, eval_by_dom


def _role_norm(raw_role: Any) -> str:
    r = str(raw_role or "").strip().lower()
    if r in ("system", "sys"):
        return "system"
    if r in ("assistant", "gpt", "model", "bot"):
        return "assistant"
    return "user"


def normalize_hf_chat_record(rec: Mapping[str, Any], bucket: str, eval_domain: str) -> Optional[Dict[str, Any]]:
    msgs: List[Dict[str, str]] = []
    if isinstance(rec.get("messages"), list) and len(rec["messages"]) >= 2:
        for m in rec["messages"][:6]:
            if isinstance(m, Mapping):
                ct = str(m.get("content") or m.get("value") or "").strip()
                if ct:
                    msgs.append({"role": _role_norm(m.get("role") or m.get("from")), "content": ct})
    elif isinstance(rec.get("conversations"), list) and len(rec["conversations"]) >= 2:
        for m in rec["conversations"][:6]:
            if isinstance(m, Mapping):
                ct = str(m.get("value") or m.get("content") or "").strip()
                if ct:
                    msgs.append({"role": _role_norm(m.get("from") or m.get("role")), "content": ct})
    elif rec.get("instruction") and (rec.get("output") or rec.get("response")):
        inst = str(rec.get("instruction") or "").strip()
        inp = str(rec.get("input") or "").strip()
        out = str(rec.get("output") or rec.get("response") or "").strip()
        user_txt = f"{inst}\n\n{inp}" if inp else inst
        if user_txt and out:
            msgs = [{"role": "user", "content": user_txt}, {"role": "assistant", "content": out}]
    elif rec.get("message_1") and rec.get("message_2"):
        u = str(rec.get("message_1") or "").strip()
        a = str(rec.get("message_2") or "").strip()
        if u and a:
            msgs = [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    elif rec.get("query") and (rec.get("answer") or rec.get("response")):
        u = str(rec.get("query") or "").strip()
        a = str(rec.get("answer") or rec.get("response") or "").strip()
        if u and a:
            msgs = [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    elif rec.get("problem") and rec.get("solution"):
        u = str(rec.get("problem") or "").strip()
        a = str(rec.get("solution") or "").strip()
        if u and a:
            msgs = [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    elif (rec.get("question") or rec.get("input")) and (rec.get("long_answer") or rec.get("answer") or rec.get("answers") or rec.get("correct_answer")):
        q = str(rec.get("question") or rec.get("input") or "").strip()
        raw_ctx = rec.get("contexts") if rec.get("contexts") is not None else rec.get("context")
        if isinstance(raw_ctx, list):
            ctx_txt = "\n\n".join(str(x).strip() for x in raw_ctx[:6] if str(x).strip())
        elif isinstance(raw_ctx, dict) and isinstance(raw_ctx.get("contexts"), list):
            ctx_txt = "\n\n".join(str(x).strip() for x in raw_ctx["contexts"][:6] if str(x).strip())
        else:
            ctx_txt = str(raw_ctx or "").strip()
        sup = str(rec.get("support") or "").strip()
        raw_ans = rec.get("long_answer") or rec.get("answer")
        if not raw_ans and rec.get("answers") is not None:
            av = rec.get("answers")
            if isinstance(av, list) and av:
                raw_ans = str(av[0])
            elif isinstance(av, dict) and isinstance(av.get("text"), list) and av["text"]:
                raw_ans = str(av["text"][0])
            elif isinstance(av, str):
                raw_ans = av
        ans = str(raw_ans or "").strip()
        corr = str(rec.get("correct_answer") or "").strip()
        if not ans and corr:
            ans = f"{corr}. {sup}" if sup else corr
        user_txt = f"Context:\n{ctx_txt[:12000]}\n\nQuestion: {q}" if ctx_txt else q
        if user_txt and ans:
            msgs = [{"role": "user", "content": user_txt}, {"role": "assistant", "content": ans}]
    elif rec.get("chat") and isinstance(rec.get("chat"), str):
        sys_txt = str(rec.get("system") or "").strip()
        parts = re.split(r"(USER:|ASSISTANT:)", str(rec.get("chat") or ""))
        cur_role = ""
        if sys_txt:
            msgs.append({"role": "system", "content": sys_txt})
        for tok_p in parts:
            t = tok_p.strip()
            if t == "USER:":
                cur_role = "user"
            elif t == "ASSISTANT:":
                cur_role = "assistant"
            elif cur_role and t:
                msgs.append({"role": cur_role, "content": t})
                cur_role = ""
        msgs = msgs[:6]

    while msgs and msgs[-1]["role"] != "assistant":
        msgs.pop()
    if len(msgs) < 2 or msgs[-1]["role"] != "assistant" or len(msgs[-1]["content"]) < 24:
        return None
    if not any(m["role"] == "user" for m in msgs[:-1]):
        return None
    return {"messages": msgs, "_domain": bucket, "_eval_domain": eval_domain, "_source": "hf_diverse"}


def compute_bucket_quotas(n_total: int) -> Dict[str, int]:
    """Allocate exact integer per-bucket quotas matching the 9-pillar 100% weights (sum == n_total)."""
    if n_total <= 0:
        return {b[0]: 0 for b in DIVERSE_HF_BUCKETS}
    raw = [(b[0], float(n_total) * float(b[2])) for b in DIVERSE_HF_BUCKETS]
    quotas = {name: int(math.floor(val)) for name, val in raw}
    rem = int(n_total) - sum(quotas.values())
    for name, _ in sorted(raw, key=lambda kv: (kv[1] - math.floor(kv[1]), kv[1]), reverse=True):
        if rem <= 0:
            break
        quotas[name] += 1
        rem -= 1
    return quotas


def _open_hf_stream_guarded(
    repo_id: str,
    cfg_name: Optional[str],
    split_name: str,
    *,
    seed: int,
    token: Optional[str],
    timeout_s: float,
) -> Tuple[Optional[Any], Optional[Dict[str, Any]], Optional[str]]:
    """Open a streaming HF dataset and fetch its first record inside a daemon thread with hard timeout."""
    import queue
    import threading
    from datasets import load_dataset

    out_q: "queue.Queue[Tuple[Optional[Any], Optional[Dict[str, Any]], Optional[str]]]" = queue.Queue(maxsize=1)

    def _worker() -> None:
        try:
            ds = load_dataset(repo_id, cfg_name, split=split_name, streaming=True, token=token)
            ds = ds.shuffle(seed=seed, buffer_size=256)
            it = iter(ds)
            first = next(it, None)
            out_q.put((it, dict(first) if first is not None else None, None))
        except Exception as exc:
            out_q.put((None, None, str(exc)))

    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    try:
        return out_q.get(timeout=float(timeout_s))
    except queue.Empty:
        return None, None, f"open/first-row timeout after {timeout_s:.0f}s"


def load_diverse_hf_corpora(
    n_total: int,
    seed: int = 42,
    token: Optional[str] = None,
    per_dataset_timeout_s: float = 25.0,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    if n_total <= 0:
        return [], {}

    quotas = compute_bucket_quotas(n_total)
    rows: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}
    t_all = time.monotonic()
    for b_idx, (bucket, eval_dom, _weight, candidates) in enumerate(DIVERSE_HF_BUCKETS):
        target_n = int(quotas.get(bucket, 0))
        if target_n <= 0:
            counts[bucket] = 0
            continue
        t_b = time.monotonic()
        collected: List[Dict[str, Any]] = []
        for repo_id, cfg_name, split_name in candidates:
            if len(collected) >= target_n:
                break
            t_ds = time.monotonic()
            it, first_rec, err_msg = _open_hf_stream_guarded(
                repo_id, cfg_name, split_name,
                seed=seed + b_idx * 17, token=token, timeout_s=float(per_dataset_timeout_s),
            )
            if err_msg is not None or it is None:
                log(f"[Stage-0] Diverse HF dataset {repo_id} skipped ({bucket}): {err_msg}")
                continue
            try:
                seen = 0
                if first_rec is not None:
                    seen += 1
                    norm0 = normalize_hf_chat_record(first_rec, bucket, eval_dom)
                    if norm0 is not None:
                        collected.append(norm0)
                if len(collected) < target_n:
                    for raw_rec in it:
                        seen += 1
                        norm = normalize_hf_chat_record(dict(raw_rec), bucket, eval_dom)
                        if norm is not None:
                            collected.append(norm)
                            if len(collected) >= target_n:
                                break
                        if seen >= target_n * 6:
                            break
                        if (time.monotonic() - t_ds) > float(per_dataset_timeout_s):
                            log(f"[Stage-0] Dataset {repo_id} hit {per_dataset_timeout_s:.0f}s budget ({len(collected)}/{target_n} for {bucket}); advancing")
                            break
            except Exception as exc:
                log(f"[Stage-0] Diverse HF dataset {repo_id} stream error ({bucket}): {exc}")
        counts[bucket] = len(collected)
        rows.extend(collected)
        log(f"[Stage-0] Bucket {bucket}: {len(collected)}/{target_n} rows in {time.monotonic() - t_b:.1f}s")
    log(f"[Stage-0] 9-pillar HF streaming complete: {len(rows)} rows in {time.monotonic() - t_all:.1f}s | counts={counts}")
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows[:n_total], counts


# ---------------------------------------------------------------------------
# 4. PyTorch Gemma-4 QAT-MTP Student + Chunked Full-Vocab D-PACE + GKD Stage-0
# ---------------------------------------------------------------------------


def build_torch_qat_mtp_student(base_gguf_path: Path, lora_rank: int = 16, lora_alpha: float = 32.0):
    """Exact PyTorch mirror of `src/models/gemma4-assistant.cpp` loaded from verified QAT GGUF."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    info = read_gguf_full(base_gguf_path)
    kv = info["kv_map"]
    d_mtp = int(kv["gemma4-assistant.embedding_length"])
    d_tgt = int(kv["gemma4-assistant.embedding_length_out"])
    n_layers = int(kv["gemma4-assistant.block_count"])
    n_head = int(kv["gemma4-assistant.attention.head_count"])
    raw_hkv = kv["gemma4-assistant.attention.head_count_kv"]
    hkv_list = [int(x) for x in raw_hkv] if isinstance(raw_hkv, list) else [int(raw_hkv)] * n_layers
    swa_pat = [bool(x) for x in kv["gemma4-assistant.attention.sliding_window_pattern"]]
    swa_win = int(kv["gemma4-assistant.attention.sliding_window"])
    hd_swa = int(kv["gemma4-assistant.attention.key_length_swa"])
    hd_glob = int(kv["gemma4-assistant.attention.key_length"])
    eps = float(kv.get("gemma4-assistant.attention.layer_norm_rms_epsilon", 1e-6))
    freq_swa = float(kv.get("gemma4-assistant.rope.freq_base_swa", 10000.0))
    freq_glob = float(kv.get("gemma4-assistant.rope.freq_base", 1000000.0))

    raw_tensors: Dict[str, np.ndarray] = {}
    with base_gguf_path.open("rb") as f:
        for td in info["tensors"]:
            f.seek(info["data_offset"] + td["offset"])
            raw_tensors[td["name"]] = dequantize_tensor_np(_read_exact(f, td["nbytes"]), td["type"], td["dims"])

    class LoRALinear(nn.Module):
        def __init__(self, weight_np: np.ndarray, rank: int, alpha: float) -> None:
            super().__init__()
            out_f, in_f = weight_np.shape
            self.register_buffer("base_weight", torch.from_numpy(weight_np.astype(np.float32)))
            self.rank = int(rank)
            self.scale = float(alpha) / float(max(1, rank))
            self.lora_a = nn.Parameter(torch.empty(rank, in_f, dtype=torch.float32))
            self.lora_b = nn.Parameter(torch.zeros(out_f, rank, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5.0))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            base_out = F.linear(x, self.base_weight.to(x.dtype))
            if self.rank <= 0:
                return base_out
            return base_out + F.linear(F.linear(x, self.lora_a.to(x.dtype)), self.lora_b.to(x.dtype)) * self.scale

    def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps_v: float) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps_v) * w.float()).to(x.dtype)

    def _apply_neox_rope(q: torch.Tensor, pos: torch.Tensor, freq_base: float, rope_factors: Optional[torch.Tensor] = None) -> torch.Tensor:
        hd = q.shape[-1]
        half = hd // 2
        idx = torch.arange(0, half, device=q.device, dtype=torch.float32)
        inv_freq = freq_base ** (-2.0 * idx / float(hd))
        if rope_factors is not None:
            inv_freq = inv_freq / rope_factors.to(device=q.device, dtype=torch.float32)
        angles = pos.to(device=q.device, dtype=torch.float32)[:, None] * inv_freq[None, :]
        angles = angles[None, None, :, :]
        qf = q.float()
        q1, q2 = qf[..., :half], qf[..., half:]
        return torch.cat([q1 * torch.cos(angles) - q2 * torch.sin(angles), q1 * torch.sin(angles) + q2 * torch.cos(angles)], dim=-1).to(q.dtype)

    class Gemma4QatMtpStudent(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.d_mtp, self.d_tgt, self.n_layers, self.n_head = d_mtp, d_tgt, n_layers, n_head
            self.hkv_list, self.swa_pat, self.swa_win = hkv_list, swa_pat, swa_win
            self.hd_swa, self.hd_glob, self.eps = hd_swa, hd_glob, eps
            self.freq_swa, self.freq_glob = freq_swa, freq_glob

            self.pre_proj = LoRALinear(raw_tensors["nextn.pre_projection.weight"], lora_rank, lora_alpha)
            self.post_proj = LoRALinear(raw_tensors["nextn.post_projection.weight"], lora_rank, lora_alpha)
            self.register_buffer("output_norm", torch.from_numpy(raw_tensors["output_norm.weight"]))
            self.register_buffer("token_embd", torch.from_numpy(raw_tensors["token_embd.weight"]))
            if "rope_freqs.weight" in raw_tensors:
                self.register_buffer("rope_freqs", torch.from_numpy(raw_tensors["rope_freqs.weight"]))
            else:
                self.rope_freqs = None

            self.blocks = nn.ModuleList()
            for il in range(n_layers):
                blk = nn.Module()
                blk.register_buffer("attn_norm", torch.from_numpy(raw_tensors[f"blk.{il}.attn_norm.weight"]))
                blk.wq = LoRALinear(raw_tensors[f"blk.{il}.attn_q.weight"], lora_rank, lora_alpha)
                blk.register_buffer("attn_q_norm", torch.from_numpy(raw_tensors[f"blk.{il}.attn_q_norm.weight"]))
                blk.wo = LoRALinear(raw_tensors[f"blk.{il}.attn_output.weight"], lora_rank, lora_alpha)
                blk.register_buffer("attn_post_norm", torch.from_numpy(raw_tensors[f"blk.{il}.post_attention_norm.weight"]))
                blk.register_buffer("ffn_norm", torch.from_numpy(raw_tensors[f"blk.{il}.ffn_norm.weight"]))
                blk.ffn_gate = LoRALinear(raw_tensors[f"blk.{il}.ffn_gate.weight"], lora_rank, lora_alpha)
                blk.ffn_up = LoRALinear(raw_tensors[f"blk.{il}.ffn_up.weight"], lora_rank, lora_alpha)
                blk.ffn_down = LoRALinear(raw_tensors[f"blk.{il}.ffn_down.weight"], lora_rank, lora_alpha)
                blk.register_buffer("ffn_post_norm", torch.from_numpy(raw_tensors[f"blk.{il}.post_ffw_norm.weight"]))
                blk.register_buffer("out_scale", torch.from_numpy(raw_tensors[f"blk.{il}.layer_output_scale.weight"]))
                self.blocks.append(blk)

        def forward_step(
            self, x_emb_scaled: torch.Tensor, h_in: torch.Tensor, q_pos: torch.Tensor,
            k_swa: torch.Tensor, v_swa: torch.Tensor, k_glob: torch.Tensor, v_glob: torch.Tensor,
            k_pos: torch.Tensor, max_attend_pos: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            bsz, tq, _ = x_emb_scaled.shape
            cur = self.pre_proj(torch.cat([x_emb_scaled, h_in], dim=-1))
            upper = (q_pos - 1) if max_attend_pos is None else max_attend_pos
            mask_glob = (upper[:, None] - k_pos[None, :]) >= 0
            mask_swa = mask_glob & ((q_pos[:, None] - k_pos[None, :]) <= self.swa_win)

            for il, blk in enumerate(self.blocks):
                is_swa = self.swa_pat[il]
                hd = self.hd_swa if is_swa else self.hd_glob
                rep = self.n_head // max(1, self.hkv_list[il])
                q = blk.wq(_rms_norm(cur, blk.attn_norm, self.eps)).view(bsz, tq, self.n_head, hd)
                q = _rms_norm(q, blk.attn_q_norm, self.eps).transpose(1, 2)
                q = _apply_neox_rope(q, q_pos, self.freq_swa if is_swa else self.freq_glob, None if is_swa else self.rope_freqs)
                k_ref = (k_swa if is_swa else k_glob).to(q.dtype)
                v_ref = (v_swa if is_swa else v_glob).to(q.dtype)
                if rep > 1:
                    k_ref = k_ref.repeat_interleave(rep, dim=1)
                    v_ref = v_ref.repeat_interleave(rep, dim=1)
                scores = torch.matmul(q.float(), k_ref.float().transpose(-2, -1))
                scores = scores.masked_fill(~(mask_swa if is_swa else mask_glob)[None, None, :, :], -1e9)
                attn = torch.matmul(torch.softmax(scores, dim=-1).to(v_ref.dtype), v_ref).transpose(1, 2).contiguous().view(bsz, tq, self.n_head * hd)
                attn_out = cur + _rms_norm(blk.wo(attn), blk.attn_post_norm, self.eps)
                f_in = _rms_norm(attn_out, blk.ffn_norm, self.eps)
                f_out = _rms_norm(blk.ffn_down(F.gelu(blk.ffn_gate(f_in), approximate="tanh") * blk.ffn_up(f_in)), blk.ffn_post_norm, self.eps)
                cur = (attn_out + f_out) * blk.out_scale.to(cur.dtype)

            out = _rms_norm(cur, self.output_norm, self.eps)
            return out, self.post_proj(out)

        def export_lora_ab_npz(self, out_npz: Path) -> Dict[str, Any]:
            out_npz.parent.mkdir(parents=True, exist_ok=True)
            mods: Dict[str, Any] = {
                "nextn.pre_projection.weight": self.pre_proj,
                "nextn.post_projection.weight": self.post_proj,
            }
            for il, blk in enumerate(self.blocks):
                mods[f"blk.{il}.attn_q.weight"] = blk.wq
                mods[f"blk.{il}.attn_output.weight"] = blk.wo
                mods[f"blk.{il}.ffn_gate.weight"] = blk.ffn_gate
                mods[f"blk.{il}.ffn_up.weight"] = blk.ffn_up
                mods[f"blk.{il}.ffn_down.weight"] = blk.ffn_down
            arrays: Dict[str, np.ndarray] = {}
            for name, m in mods.items():
                arrays[f"{name}::a"] = m.lora_a.detach().float().cpu().numpy().astype(np.float32)
                arrays[f"{name}::b"] = m.lora_b.detach().float().cpu().numpy().astype(np.float32)
                arrays[f"{name}::scale"] = np.array([float(m.scale)], dtype=np.float32)
            np.savez_compressed(out_npz, **arrays)
            return {
                "filename": out_npz.name,
                "size_bytes": out_npz.stat().st_size,
                "size_mib": round(out_npz.stat().st_size / 1048576.0, 3),
                "sha256": sha256_file(out_npz),
                "n_adapted_tensors": len(mods),
            }

    return Gemma4QatMtpStudent()


def _chunked_mtp_dpace_step(
    out_h: Any,
    lm_head_w: Any,
    valid_mask: Any,
    y_ce_idx: Any,
    tk_idx: Any,
    tk_lp: Any,
    ce_w_2d: Any,
    step_w_2d: Any,
    logit_chunk: int = 256,
    vocab_chunk: int = 8192,
    use_checkpoint: bool = False,
) -> Tuple[Any, Any, Any, Any, float]:
    """
    Memory-safe token-chunked + tiled BF16 vocab-chunked (`V_chunk=8192`) full-vocab (`V=262,144`)
    D-PACE KL+CE projection: keeps each tile L2-resident (< 16 MiB) with 100% exact online logsumexp
    and zero extra matmuls.
    """
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint as ckpt_fn

    bsz, max_t, d_dim = out_h.shape
    device = out_h.device
    active_pos = torch.nonzero(valid_mask.reshape(-1), as_tuple=False).squeeze(-1)
    pred_flat = torch.zeros((bsz * max_t,), dtype=torch.long, device=device)
    q_flat = torch.ones((bsz * max_t,), dtype=torch.float32, device=device)
    if active_pos.numel() == 0:
        return (
            torch.zeros((), device=device, dtype=torch.float32),
            pred_flat.view(bsz, max_t),
            torch.zeros((bsz, max_t), dtype=torch.bool, device=device),
            q_flat.view(bsz, max_t),
            0.0,
        )

    h_act = out_h.reshape(-1, d_dim).index_select(0, active_pos)
    y_act = y_ce_idx.reshape(-1).index_select(0, active_pos)
    tk_i_act = tk_idx.reshape(-1, tk_idx.size(-1)).index_select(0, active_pos)
    tk_lp_act = tk_lp.reshape(-1, tk_lp.size(-1)).index_select(0, active_pos).float()
    ce_w_act = ce_w_2d.reshape(-1).index_select(0, active_pos).float()
    sw_act = step_w_2d.detach().reshape(-1).index_select(0, active_pos).float()
    vocab_sz = int(lm_head_w.shape[0])
    v_chunk = int(vocab_chunk) if int(vocab_chunk) > 0 else 0

    def _chunk_fn(hc, yc, tic, tlpc, cwc, swc, pred_slot, q_slot):
        if v_chunk > 0 and vocab_sz > v_chunk:
            lse: Optional[torch.Tensor] = None
            best_val: Optional[torch.Tensor] = None
            best_idx: Optional[torch.Tensor] = None
            need_pred = pred_slot[0] is None
            for v0 in range(0, vocab_sz, v_chunk):
                v1 = min(vocab_sz, v0 + v_chunk)
                w_tile = lm_head_w[v0:v1]
                z_tile = F.linear(hc, w_tile.to(hc.dtype))
                z_f32 = z_tile.float()
                tile_lse = torch.logsumexp(z_f32, dim=-1)
                lse = tile_lse if lse is None else torch.logaddexp(lse, tile_lse)
                if need_pred:
                    with torch.no_grad():
                        t_max, t_arg = z_f32.detach().max(dim=-1)
                        t_arg = t_arg + v0
                        if best_val is None:
                            best_val, best_idx = t_max, t_arg
                        else:
                            better = t_max > best_val
                            best_val = torch.where(better, t_max, best_val)
                            best_idx = torch.where(better, t_arg, best_idx)
            assert lse is not None
            if need_pred and best_idx is not None:
                pred_slot[0] = best_idx
            w_tk = F.embedding(tic.clamp(min=0), lm_head_w).to(hc.dtype)
            z_tk = (hc.unsqueeze(1) * w_tk).sum(dim=-1).float()
            st_lp_tk = z_tk - lse.unsqueeze(-1)
            if q_slot[0] is None:
                q_slot[0] = torch.exp(st_lp_tk[:, 0].detach()).clamp(0.0, 1.0)
            w_ce = F.embedding(yc.clamp(min=0), lm_head_w).to(hc.dtype)
            z_ce = (hc * w_ce).sum(dim=-1).float()
            ce_c = lse - z_ce
            p_t = torch.softmax(tlpc, dim=-1)
            kl_c = (p_t * (torch.log_softmax(tlpc, dim=-1) - st_lp_tk)).sum(dim=-1)
            return (swc * (kl_c + cwc * ce_c)).sum()

        logits_c = F.linear(hc, lm_head_w.to(hc.dtype)).float()
        log_p = F.log_softmax(logits_c, dim=-1)
        if pred_slot[0] is None:
            pred_slot[0] = logits_c.detach().argmax(dim=-1)
        if q_slot[0] is None:
            q_slot[0] = torch.exp(torch.gather(log_p.detach(), dim=-1, index=tic[:, :1].clamp(min=0)).squeeze(-1)).clamp(0.0, 1.0)
        st_lp_tk = torch.gather(log_p, dim=-1, index=tic.clamp(min=0))
        p_t = torch.softmax(tlpc, dim=-1)
        kl_c = (p_t * (torch.log_softmax(tlpc, dim=-1) - st_lp_tk)).sum(dim=-1)
        ce_c = F.nll_loss(log_p, yc.clamp(min=0), reduction="none")
        return (swc * (kl_c + cwc * ce_c)).sum()

    n_act = int(active_pos.numel())
    csize = max(16, int(logit_chunk))
    loss_acc = torch.zeros((), device=device, dtype=torch.float32)
    pred_parts: List[torch.Tensor] = []
    q_parts: List[torch.Tensor] = []

    for start in range(0, n_act, csize):
        end = min(n_act, start + csize)
        hc, yc, tic, tlpc, cwc, swc = h_act[start:end], y_act[start:end], tk_i_act[start:end], tk_lp_act[start:end], ce_w_act[start:end], sw_act[start:end]
        p_slot: List[Optional[torch.Tensor]] = [None]
        q_slot: List[Optional[torch.Tensor]] = [None]
        if use_checkpoint and torch.is_grad_enabled() and hc.requires_grad:
            loss_acc = loss_acc + ckpt_fn(
                lambda a, b, c, d, e, f: _chunk_fn(a, b, c, d, e, f, p_slot, q_slot),
                hc, yc, tic, tlpc, cwc, swc, use_reentrant=False,
            )
        else:
            loss_acc = loss_acc + _chunk_fn(hc, yc, tic, tlpc, cwc, swc, p_slot, q_slot)
        assert p_slot[0] is not None and q_slot[0] is not None
        pred_parts.append(p_slot[0])
        q_parts.append(q_slot[0])

    pred_flat.index_copy_(0, active_pos, torch.cat(pred_parts, dim=0))
    q_flat.index_copy_(0, active_pos, torch.cat(q_parts, dim=0))
    pred_2d = pred_flat.view(bsz, max_t)
    q_2d = q_flat.view(bsz, max_t)
    hit_2d = (pred_2d == tk_idx[..., 0]) & valid_mask
    return loss_acc / float(max(1, n_act)), pred_2d, hit_2d, q_2d, float(sw_act.mean().item())


def compute_gemma4_mtp_dpace_loss(
    student: Any,
    tgt_embed_w: Any,
    h_tgt_seq: Any,
    k_swa: Any,
    v_swa: Any,
    k_glob: Any,
    v_glob: Any,
    input_ids: Any,
    assistant_mask: Any,
    topk_ids: Any,
    topk_logprobs: Any,
    *,
    horizon_k: int = 4,
    dpace_rho: float = 0.5,
    gamma: float = 0.85,
    sched_sample_prob: float = 0.0,
    is_onpolicy: Optional[Any] = None,
    logit_chunk: int = 256,
    vocab_chunk: int = 8192,
    eval_ar_rollout: bool = False,
    forward_step_fn: Optional[Any] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """
    GKD + AngelSpec D-PACE rollout loss for Gemma-4 QAT MTP:
      - w_t = stop_grad(prod_{j < t} clamp(q_j(y*_j), min=dpace_rho)) (default rho=0.5)
      - Off-policy diverse rows supervise CE strictly against teacher top-1 (never human text)
      - eval_ar_rollout=True feeds student's own argmax token embedding at s >= 1 (honest OOD E[tau])
    """
    import torch
    import torch.nn.functional as F

    bsz, seq_len = input_ids.shape
    max_t = seq_len - horizon_k - 1
    if max_t <= 1:
        raise ValueError(f"Sequence too short ({seq_len}) for horizon K={horizon_k}")

    device = h_tgt_seq.device
    emb_scale = math.sqrt(float(student.d_tgt))
    k_pos = torch.arange(seq_len, device=device, dtype=torch.long)
    anchor_pos = torch.arange(max_t, device=device, dtype=torch.long)
    step_fn = forward_step_fn if forward_step_fn is not None else student.forward_step

    use_dpace = float(dpace_rho) >= 0.0
    rho_eff = min(1.0, max(0.0, float(dpace_rho))) if use_dpace else -1.0
    use_ckpt = bool(torch.is_grad_enabled() and int(student.token_embd.shape[0]) > 65536)
    eff_pss = 1.0 if eval_ar_rollout else float(sched_sample_prob)

    if is_onpolicy is None:
        onpol_2d = torch.ones((bsz, max_t), dtype=torch.bool, device=device)
    else:
        onpol_2d = is_onpolicy.to(device=device, dtype=torch.bool).view(bsz, 1).expand(bsz, max_t)
    ce_w_2d = torch.where(onpol_2d, torch.full_like(onpol_2d, 0.10, dtype=torch.float32), torch.full_like(onpol_2d, 0.05, dtype=torch.float32))

    prefix_w = torch.ones((bsz, max_t), device=device, dtype=torch.float32)
    h_cur = h_tgt_seq[:, :max_t, :]
    cur_tok_ids = input_ids[:, 1 : 1 + max_t]

    total_loss = torch.zeros((), device=device, dtype=torch.float32)
    weight_sum = 0.0
    step_hits: List[torch.Tensor] = []
    step_valids: List[torch.Tensor] = []
    dpace_w_log: Dict[str, float] = {}

    for s in range(horizon_k):
        x_in = F.embedding(cur_tok_ids, tgt_embed_w).to(h_cur.dtype) * emb_scale
        q_pos = anchor_pos + (1 + s)
        out, h_next = step_fn(x_in, h_cur, q_pos, k_swa, v_swa, k_glob, v_glob, k_pos, max_attend_pos=anchor_pos)

        valid = assistant_mask[:, 2 + s : 2 + s + max_t].bool()
        y_abs = input_ids[:, 2 + s : 2 + s + max_t]
        tk_id = topk_ids[:, 1 + s : 1 + s + max_t, :]
        tk_lp = topk_logprobs[:, 1 + s : 1 + s + max_t, :]
        y_ce = torch.where(onpol_2d, y_abs, tk_id[..., 0])

        step_w_2d = prefix_w.detach() if use_dpace else torch.full((bsz, max_t), float(gamma ** s), device=device, dtype=torch.float32)
        s_loss, pred_2d, hit_2d, q_2d, s_w_mean = _chunked_mtp_dpace_step(
            out_h=out, lm_head_w=student.token_embd, valid_mask=valid,
            y_ce_idx=y_ce, tk_idx=tk_id, tk_lp=tk_lp, ce_w_2d=ce_w_2d, step_w_2d=step_w_2d,
            logit_chunk=logit_chunk, vocab_chunk=vocab_chunk, use_checkpoint=use_ckpt,
        )
        total_loss = total_loss + s_loss
        weight_sum += float(s_w_mean)
        dpace_w_log[f"w{s + 1}"] = round(float(s_w_mean), 4)
        step_hits.append(hit_2d)
        step_valids.append(valid)

        if s + 1 < horizon_k:
            if use_dpace:
                with torch.no_grad():
                    q_cl = torch.where(valid, q_2d.detach().clamp(min=rho_eff, max=1.0), torch.ones_like(q_2d))
                    prefix_w = (prefix_w * q_cl).detach()
            student_next = torch.where(valid, pred_2d, y_abs)
            if eff_pss >= 1.0:
                cur_tok_ids = student_next
            elif eff_pss > 0.0:
                cur_tok_ids = torch.where(torch.rand(y_abs.shape, device=device) < eff_pss, student_next, y_abs)
            else:
                cur_tok_ids = y_abs
        h_cur = h_next

    loss_norm = total_loss / max(weight_sum, 1e-6)
    all_valid = step_valids[0]
    for vm in step_valids[1:]:
        all_valid = all_valid & vm
    n_anchors = int(all_valid.sum().item())
    consec = torch.ones((bsz, max_t), device=device, dtype=torch.bool) & all_valid
    tot_acc = 0.0
    per_h: Dict[str, float] = {}
    for h_i, ht in enumerate(step_hits):
        consec = consec & ht
        per_h[f"h{h_i + 1}"] = round(float(ht[all_valid].float().mean().item()) if n_anchors > 0 else 0.0, 4)
        tot_acc += float(consec.float().sum().item())
    e_tau = (1.0 + tot_acc / float(n_anchors)) if n_anchors > 0 else 1.0
    return loss_norm, {
        "loss": round(float(loss_norm.detach().item()), 6),
        "n_anchors": n_anchors,
        "e_tau": round(e_tau, 4),
        "per_h_acc": per_h,
        "dpace_rho": round(float(dpace_rho), 4),
        "dpace_mean_weights": dpace_w_log,
    }


def _collate_mtp_batch(items: Sequence[Mapping[str, Any]], dev: Any, dtype: Any) -> Dict[str, Any]:
    """
    Collate variable-length Gemma-4 MTP shards into a padded GPU micro-batch.
    Shorter rows are zero-padded with assistant_mask=0; causal/SWA masks strictly bound valid
    queries to k_pos <= anchor_pos < L_i so outputs on all valid positions are bit-identical to bs=1.
    """
    import torch

    bsz = len(items)
    t_max = max(int(it["input_ids"].shape[0]) for it in items)
    d_tgt = int(items[0]["h_tgt"].shape[-1])
    n_kv_swa, _, hd_swa = items[0]["k_swa"].shape
    n_kv_glob, _, hd_glob = items[0]["k_glob"].shape
    k_top = int(items[0]["topk_ids"].shape[-1])

    input_ids = torch.zeros((bsz, t_max), dtype=torch.long)
    asst_mask = torch.zeros((bsz, t_max), dtype=torch.bool)
    is_onpol = torch.zeros((bsz,), dtype=torch.bool)
    h_tgt = torch.zeros((bsz, t_max, d_tgt), dtype=dtype)
    k_swa = torch.zeros((bsz, n_kv_swa, t_max, hd_swa), dtype=dtype)
    v_swa = torch.zeros((bsz, n_kv_swa, t_max, hd_swa), dtype=dtype)
    k_glob = torch.zeros((bsz, n_kv_glob, t_max, hd_glob), dtype=dtype)
    v_glob = torch.zeros((bsz, n_kv_glob, t_max, hd_glob), dtype=dtype)
    topk_ids = torch.zeros((bsz, t_max, k_top), dtype=torch.long)
    topk_lp = torch.zeros((bsz, t_max, k_top), dtype=dtype)

    for bi, it in enumerate(items):
        L = int(it["input_ids"].shape[0])
        input_ids[bi, :L] = it["input_ids"].long()
        asst_mask[bi, :L] = it["assistant_mask"].bool()
        is_onpol[bi] = bool(int(it["is_onpolicy"].reshape(-1)[0].item()))
        h_tgt[bi, :L] = it["h_tgt"].to(dtype)
        k_swa[bi, :, :L, :] = it["k_swa"].to(dtype)
        v_swa[bi, :, :L, :] = it["v_swa"].to(dtype)
        k_glob[bi, :, :L, :] = it["k_glob"].to(dtype)
        v_glob[bi, :, :L, :] = it["v_glob"].to(dtype)
        topk_ids[bi, :L, :] = it["topk_ids"].long()
        topk_lp[bi, :L, :] = it["topk_logprobs"].to(dtype)

    non_block = bool(dev.type == "cuda")
    return {
        "input_ids": input_ids.to(dev, non_blocking=non_block),
        "assistant_mask": asst_mask.to(dev, non_blocking=non_block),
        "is_onpolicy": is_onpol.to(dev, non_blocking=non_block),
        "h_tgt": h_tgt.to(dev, non_blocking=non_block),
        "k_swa": k_swa.to(dev, non_blocking=non_block),
        "v_swa": v_swa.to(dev, non_blocking=non_block),
        "k_glob": k_glob.to(dev, non_blocking=non_block),
        "v_glob": v_glob.to(dev, non_blocking=non_block),
        "topk_ids": topk_ids.to(dev, non_blocking=non_block),
        "topk_logprobs": topk_lp.to(dev, non_blocking=non_block),
    }


def preload_shards_to_ram(
    cache_dir: Path,
    shard_records: Sequence[Dict[str, Any]],
    budget_gib: float,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Pre-load Stage-0 safetensor shards into Colab High-RAM up to budget_gib (0 disk I/O per epoch)."""
    from safetensors.torch import load_file

    ram_cache: Dict[str, Dict[str, Any]] = {}
    budget_bytes = int(max(0.0, float(budget_gib)) * (1024.0 ** 3))
    used_bytes = 0
    for rec in shard_records:
        fname = str(rec["file"])
        if fname in ram_cache:
            continue
        sp = cache_dir / fname
        if not sp.is_file():
            continue
        fsz = sp.stat().st_size
        if used_bytes + fsz > budget_bytes:
            break
        ram_cache[fname] = load_file(str(sp))
        used_bytes += fsz
    total = len(shard_records)
    return ram_cache, {
        "cached_shards": len(ram_cache),
        "total_shards": total,
        "cached_mib": round(used_bytes / (1024.0 * 1024.0), 2),
        "budget_gib": round(float(budget_gib), 2),
        "hit_ratio": round(len(ram_cache) / float(max(1, total)), 4),
    }


def _extract_kv_layer(pkv: Any, il: int) -> Tuple[Any, Any]:
    if hasattr(pkv, "layers") and il < len(pkv.layers):
        k = getattr(pkv.layers[il], "keys", None)
        v = getattr(pkv.layers[il], "values", None)
        if k is not None and v is not None:
            return k, v
    if hasattr(pkv, "key_cache") and il < len(pkv.key_cache):
        k, v = pkv.key_cache[il], pkv.value_cache[il]
        if k is not None and v is not None:
            return k, v
    if isinstance(pkv, (list, tuple)) and il < len(pkv) and pkv[il] is not None:
        return pkv[il][0], pkv[il][1]
    raise RuntimeError(f"Could not extract shared KV at layer {il} from {type(pkv).__name__}")


def _resolve_gemma4_text_root(model: Any) -> Any:
    for path in (("model", "language_model"), ("language_model", "model"), ("language_model",), ("model",)):
        cur = model
        ok = True
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                ok = False
                break
        if ok and hasattr(cur, "embed_tokens") and hasattr(cur, "norm"):
            return cur
    if hasattr(model, "embed_tokens") and hasattr(model, "norm"):
        return model
    raise RuntimeError(f"Could not locate Gemma4TextModel on {type(model).__name__}")


def extract_stage0_gkd_cache(
    spec: Dict[str, Any],
    teacher_hf: str,
    rows: Sequence[Dict[str, Any]],
    cache_dir: Path,
    *,
    max_seq_len: int,
    gkd_frac: float,
    gkd_max_new: int,
    stage0_max_s: float,
    topk_m: int = 64,
    token: Optional[str] = None,
    trust_remote_code: bool = False,
) -> Dict[str, Any]:
    """
    Stage-0 extraction with optional on-policy GKD teacher generation + exact post-norm hidden state
    + shared SWA/Global target KV (`target_swa_kv_layer`, `target_glob_kv_layer`) + top-64 teacher log-probs.
    """
    import torch
    import torch.nn.functional as F
    import transformers
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cache_dir.mkdir(parents=True, exist_ok=True)
    vram_mib = int(torch.cuda.get_device_properties(0).total_memory // (1024 * 1024)) if torch.cuda.is_available() else 0
    bf16_min = int(spec.get("bf16_vram_min_mib", 0))
    use_4bit_bnb = bool(spec.get("needs_bnb")) and not (bf16_min > 0 and vram_mib >= bf16_min)
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

    repo_candidates = [teacher_hf]
    fb_hf = str(spec.get("fallback_teacher_hf") or "").strip()
    if fb_hf and fb_hf != teacher_hf:
        repo_candidates.append(fb_hf)

    loaders: List[Tuple[str, Any]] = []
    for cn in ("Gemma4ForConditionalGeneration", "AutoModelForImageTextToText"):
        cls = getattr(transformers, cn, None)
        if cls is not None:
            loaders.append((cn, cls))
    loaders.append(("AutoModelForCausalLM", AutoModelForCausalLM))

    tok = None
    teacher = None
    used_repo = teacher_hf
    last_err: Optional[Exception] = None
    for cand_hf in repo_candidates:
        try:
            tok = AutoTokenizer.from_pretrained(cand_hf, trust_remote_code=bool(trust_remote_code), token=token)
        except Exception as exc:
            last_err = exc
            log(f"[Stage-0] Tokenizer failed for {cand_hf}: {exc}")
            continue
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        for lname, lcls in loaders:
            try:
                kw: Dict[str, Any] = {"trust_remote_code": bool(trust_remote_code)}
                if token:
                    kw["token"] = token
                if use_4bit_bnb:
                    from transformers import BitsAndBytesConfig
                    import bitsandbytes  # noqa: F401
                    kw["device_map"] = "auto"
                    kw["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=dtype,
                        bnb_4bit_quant_type="nf4",
                    )
                else:
                    kw["dtype"] = dtype
                    if vram_mib >= 70000:
                        kw["device_map"] = "auto"
                log(f"[Stage-0] Loading teacher {cand_hf} via {lname} (4bit={use_4bit_bnb}, dtype={dtype}, vram={vram_mib}MiB)...")
                teacher = lcls.from_pretrained(cand_hf, **kw)
                if "device_map" not in kw and torch.cuda.is_available():
                    teacher = teacher.to(torch.device("cuda:0"))
                used_repo = cand_hf
                log(f"[Stage-0] Loaded Gemma-4 teacher {cand_hf} via {lname} (4bit={use_4bit_bnb}, vram={vram_mib}MiB)")
                break
            except Exception as exc:
                last_err = exc
                log(f"[Stage-0] Loader {lname} skipped for {cand_hf}: {exc}")
        if teacher is not None:
            break
    if teacher is None or tok is None:
        raise RuntimeError(f"Could not load teacher ({repo_candidates}): {last_err}")
    teacher_hf = used_repo
    teacher.eval()

    text_root = _resolve_gemma4_text_root(teacher)
    embed_w = text_root.embed_tokens.weight.detach().to(torch.float16).cpu()
    save_file({"tgt_embed_weight": embed_w}, str(cache_dir / "shared_tables.safetensors"))

    captured_norm: List[Optional[torch.Tensor]] = [None]

    def _norm_hook(_mod, _inp, out):
        t = out[0] if isinstance(out, tuple) else out
        captured_norm[0] = t.detach().to(torch.float16).cpu()

    hook_h = text_root.norm.register_forward_hook(_norm_hook)
    dev = next(teacher.parameters()).device
    swa_il = int(spec["target_swa_kv_layer"])
    glob_il = int(spec["target_glob_kv_layer"])
    eff_max_len = min(int(max_seq_len), max(64, int(spec["swa_window"]) - 1))

    rng = random.Random(42)
    shard_records: List[Dict[str, Any]] = []
    gkd_generated = 0
    t0 = time.monotonic()

    try:
        with torch.inference_mode():
            for idx, rec in enumerate(rows):
                if idx >= 600 and stage0_max_s > 0.0 and (time.monotonic() - t0) >= stage0_max_s:
                    log(f"[Stage-0] Reached time budget ({stage0_max_s:.0f}s) with {len(shard_records)} shards")
                    break
                msgs = rec["messages"]
                try:
                    pt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                    ft = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
                except Exception:
                    pt = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs[:-1]) + "<|im_start|>assistant\n"
                    ft = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)

                pids = tok.encode(pt, add_special_tokens=False)
                is_onpol = 1 if rec.get("_source") == "orion_onpolicy" else 0
                if (not is_onpol) and gkd_frac > 0.0 and rng.random() < gkd_frac and len(pids) < eff_max_len - 24:
                    # On-policy GKD: sample teacher greedy continuation directly from QAT teacher!
                    p_in = torch.tensor([pids], dtype=torch.long, device=dev)
                    gen_ids = teacher.generate(
                        input_ids=p_in,
                        max_new_tokens=min(int(gkd_max_new), eff_max_len - len(pids)),
                        do_sample=False,
                        pad_token_id=tok.pad_token_id,
                    )[0].tolist()
                    fids = gen_ids[:eff_max_len]
                    lcp = min(len(pids), len(fids))
                    is_onpol = 1
                    gkd_generated += 1
                else:
                    fids = tok.encode(ft, add_special_tokens=False)[:eff_max_len]
                    lcp = 0
                    lim = min(len(fids), len(pids))
                    while lcp < lim and fids[lcp] == pids[lcp]:
                        lcp += 1

                amask = [0] * lcp + [1] * (len(fids) - lcp)
                if len(fids) < 16 or sum(amask) < 8:
                    continue

                captured_norm[0] = None
                inp = torch.tensor([fids], dtype=torch.long, device=dev)
                out = teacher(input_ids=inp, use_cache=True)
                if captured_norm[0] is None:
                    raise RuntimeError("Gemma4TextModel norm hook did not fire")
                h_seq = captured_norm[0][0]
                logits = out.logits[0].float()
                tk_lp, tk_id = torch.topk(F.log_softmax(logits, dim=-1), k=min(topk_m, logits.shape[-1]), dim=-1)
                k_swa, v_swa = _extract_kv_layer(out.past_key_values, swa_il)
                k_glob, v_glob = _extract_kv_layer(out.past_key_values, glob_il)

                sp = cache_dir / f"seq_{len(shard_records):05d}.safetensors"
                save_file(
                    {
                        "input_ids": torch.tensor(fids, dtype=torch.int32),
                        "assistant_mask": torch.tensor(amask, dtype=torch.uint8),
                        "is_onpolicy": torch.tensor([is_onpol], dtype=torch.uint8),
                        "h_tgt": h_seq.contiguous(),
                        "k_swa": k_swa[0].detach().to(torch.float16).cpu().contiguous(),
                        "v_swa": v_swa[0].detach().to(torch.float16).cpu().contiguous(),
                        "k_glob": k_glob[0].detach().to(torch.float16).cpu().contiguous(),
                        "v_glob": v_glob[0].detach().to(torch.float16).cpu().contiguous(),
                        "topk_ids": tk_id.to(torch.int32).cpu().contiguous(),
                        "topk_logprobs": tk_lp.to(torch.float16).cpu().contiguous(),
                    },
                    str(sp),
                )
                shard_records.append({
                    "file": sp.name,
                    "is_onpolicy": int(is_onpol),
                    "domain": str(rec.get("_domain", "unknown")),
                    "eval_domain": str(rec.get("_eval_domain") or rec.get("_domain") or "unknown"),
                    "group_key": compute_prompt_group_key(rec),
                    "n_tokens": len(fids),
                    "n_asst": int(sum(amask)),
                })
                if len(shard_records) % 200 == 0:
                    log(f"[Stage-0] Extracted {len(shard_records)} shards (gkd_onpolicy={gkd_generated})")
    finally:
        hook_h.remove()
        del teacher
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    meta = {
        "teacher_hf": teacher_hf,
        "n_sequences": len(shard_records),
        "gkd_generated_seqs": int(gkd_generated),
        "extract_elapsed_s": round(time.monotonic() - t0, 2),
        "shard_records": shard_records,
    }
    (cache_dir / "cache_meta.json").write_text(strict_json_dumps(meta) + "\n", encoding="utf-8")
    return meta


# ---------------------------------------------------------------------------
# 5. Report, Packaging (< 40 MiB) & Pure-CPU Offline Self-Test
# ---------------------------------------------------------------------------


def render_markdown_report(summary: Dict[str, Any]) -> str:
    prov = summary.get("qat_provenance_guard") or {}
    gate = summary.get("ood_domain_gate") or {}
    tr = summary.get("training") or {}
    lines = [
        f"# Workstation Orion Wave 5 - Gemma-4 QAT-MTP GKD + D-PACE Report (`{summary.get('target')}`)",
        "",
        f"- QAT Base Guard: `verified={prov.get('verified')}` (`{prov.get('filename', '')}`, `token_embd={prov.get('token_embd_dtype', '')}`, `sha256={str(prov.get('sha256', ''))[:16]}...`)",
        f"- Loss Objective: GKD + AngelSpec D-PACE (`dpace_rho={tr.get('dpace_rho', 0.5)}`, LoRA `r={tr.get('lora_rank', 16)}`)",
        f"- Per-Domain OOD Gate: `{gate.get('verdict', 'UNKNOWN')}` (`allow_export={gate.get('allow_export')}`): {gate.get('reason', '')}",
        "",
        "| Unseen OOD Domain | Base QAT `E[tau]` | Candidate `E[tau]` | Delta | Pass |",
        "|---|---:|---:|---:|---|",
    ]
    for dom, dm in sorted((gate.get("per_domain") or {}).items()):
        lines.append(
            f"| `{dom}` | {dm['base_e_tau']:.4f} | {dm['cand_e_tau']:.4f} | {dm['delta_e_tau']:+.4f} | `{'PASS' if dm['pass'] else 'REGRESS'}` |"
        )
    lines.append("")
    lines.append(f"- Overall Verdict: `{'PASS' if summary.get('overall_pass') else 'ABORTED_OR_FAIL'}` | Elapsed: `{summary.get('elapsed_total_s', 0.0)}s`")
    lines.append("")
    return "\n".join(lines)


def package_outputs(out_dir: Path, summary: Dict[str, Any], out_tar: Path) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "qat_mtp_dpace_summary.json").write_text(strict_json_dumps(summary) + "\n", encoding="utf-8")
    (out_dir / "qat_mtp_dpace_report.md").write_text(render_markdown_report(summary), encoding="utf-8")
    manifest: Dict[str, str] = {}
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "sha256_manifest.json":
            manifest[str(p.relative_to(out_dir))] = sha256_file(p)
    (out_dir / "sha256_manifest.json").write_text(strict_json_dumps(manifest) + "\n", encoding="utf-8")

    out_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = out_tar.with_suffix(".tmp.tar.gz")
    with tarfile.open(tmp_tar, "w:gz", compresslevel=6) as tf:
        tf.add(out_dir, arcname=f"out_w5_qat_mtp_{summary['target']}")
    sz = tmp_tar.stat().st_size
    if sz >= HARD_TAR_LIMIT_BYTES:
        tmp_tar.unlink(missing_ok=True)
        raise RuntimeError(f"Output tar {sz / (1024**2):.2f} MiB exceeds < 40 MiB cap")
    tmp_tar.replace(out_tar)
    return {"out_tar": str(out_tar), "size_bytes": int(sz), "size_mib": round(sz / (1024.0 * 1024.0), 3)}


def _write_synthetic_mtp_gguf(path: Path, *, norm_shift: float = 0.0, embd_type: int = GGML_TYPE_Q4_0) -> None:
    rng = np.random.default_rng(123)
    d_mtp, d_tgt, n_vocab = 64, 64, 128
    kvs: List[Tuple[str, int, Any]] = [
        ("general.architecture", GGUF_TYPE_STRING, "gemma4-assistant"),
        ("general.alignment", GGUF_TYPE_UINT32, 32),
        ("gemma4-assistant.embedding_length", GGUF_TYPE_UINT32, d_mtp),
        ("gemma4-assistant.embedding_length_out", GGUF_TYPE_UINT32, d_tgt),
        ("gemma4-assistant.block_count", GGUF_TYPE_UINT32, 1),
        ("gemma4-assistant.attention.head_count", GGUF_TYPE_UINT32, 2),
        ("gemma4-assistant.attention.head_count_kv", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, [1])),
        ("gemma4-assistant.attention.sliding_window_pattern", GGUF_TYPE_ARRAY, (GGUF_TYPE_BOOL, [True])),
        ("gemma4-assistant.attention.sliding_window", GGUF_TYPE_UINT32, 64),
        ("gemma4-assistant.attention.key_length_swa", GGUF_TYPE_UINT32, 32),
        ("gemma4-assistant.attention.key_length", GGUF_TYPE_UINT32, 32),
    ]
    w_emb = rng.standard_normal((n_vocab, d_mtp)).astype(np.float32) * 0.1
    w_pre = rng.standard_normal((d_mtp, 2 * d_tgt)).astype(np.float32) * 0.1
    w_norm = np.ones((d_mtp,), dtype=np.float32) + float(norm_shift) * rng.standard_normal((d_mtp,)).astype(np.float32)
    t_specs = [
        ("token_embd.weight", [d_mtp, n_vocab], embd_type, quantize_f32_to_ggml_q4_0(w_emb) if embd_type == GGML_TYPE_Q4_0 else np.ascontiguousarray(w_emb, dtype="<f4").tobytes()),
        ("nextn.pre_projection.weight", [2 * d_tgt, d_mtp], GGML_TYPE_Q4_0, quantize_f32_to_ggml_q4_0(w_pre)),
        ("output_norm.weight", [d_mtp], GGML_TYPE_F32, np.ascontiguousarray(w_norm, dtype="<f4").tobytes()),
        ("blk.0.attn_norm.weight", [d_mtp], GGML_TYPE_F32, np.ascontiguousarray(w_norm, dtype="<f4").tobytes()),
    ]
    align = 32
    cur_off = 0
    packed_t = []
    for name, dims, tid, raw in t_specs:
        packed_t.append((name, dims, tid, cur_off, raw))
        cur_off = ((cur_off + len(raw) + align - 1) // align) * align
    hdr = bytearray()
    hdr.extend(GGUF_MAGIC)
    hdr.extend(struct.pack("<IQQ", GGUF_VERSION, len(packed_t), len(kvs)))
    for k, vt, val in kvs:
        _write_gguf_str(hdr, k)
        hdr.extend(struct.pack("<I", vt))
        _write_gguf_val(hdr, vt, val)
    for name, dims, tid, off, _raw in packed_t:
        _write_gguf_str(hdr, name)
        hdr.extend(struct.pack("<I", len(dims)))
        for d in dims:
            hdr.extend(struct.pack("<Q", d))
        hdr.extend(struct.pack("<IQ", tid, off))
    pad = ((len(hdr) + align - 1) // align) * align - len(hdr)
    if pad:
        hdr.extend(b"\x00" * pad)
    with path.open("wb") as f:
        f.write(hdr)
        written = 0
        for _n, _d, _t, off, raw in packed_t:
            if written < off:
                f.write(b"\x00" * (off - written))
                written = off
            f.write(raw)
            written += len(raw)


def run_self_test() -> int:
    log("=== Running W5 Gemma-4 QAT-MTP GKD+D-PACE --self-test (CPU-only, offline) ===")

    # Test 1: RLIMIT_CORE=0 & parse_known_args
    soft, _ = resource.getrlimit(resource.RLIMIT_CORE)
    assert soft == 0
    ns = parse_args(["--self-test", "-f", "/tmp/colab_kernel.json"])
    assert ns.self_test is True
    log("[PASS 1/8] RLIMIT_CORE=0 & Colab -f parse_known_args verified")

    with tempfile.TemporaryDirectory(prefix="w5_qat_mtp_st_") as td:
        tmp = Path(td)

        # Test 2: QAT-only provenance guard (catches non-QAT filename, Q8_0 dtype & F32 norm drift!)
        qat_a = tmp / "mtp-gemma-4-E2B-it-Q4_0.gguf"
        qat_b = tmp / "mtp-gemma-4-E2B-it-Q4_0_copy.gguf"
        non_qat_drift = tmp / "mtp-gemma-4-E2B-it-other-Q4_0.gguf"
        non_qat_name = tmp / "mtp-gemma-4-E2B-it-Q8_0.gguf"
        _write_synthetic_mtp_gguf(qat_a, norm_shift=0.0, embd_type=GGML_TYPE_Q4_0)
        shutil.copy2(qat_a, qat_b)
        _write_synthetic_mtp_gguf(non_qat_drift, norm_shift=0.45, embd_type=GGML_TYPE_Q4_0)
        _write_synthetic_mtp_gguf(non_qat_name, norm_shift=0.0, embd_type=GGML_TYPE_Q4_0)

        p_ok = check_drafter_provenance(qat_a, qat_b)
        assert p_ok["status"] == "PASS" and p_ok["compatible"] is True and p_ok["max_rel_l2_diff"] == 0.0
        p_bad = check_drafter_provenance(qat_a, non_qat_drift)
        assert p_bad["status"] == "PROVENANCE_MISMATCH" and p_bad["compatible"] is False and p_bad["n_failed"] == 2

        guard_ok = enforce_qat_base_guard(qat_a, {"expected_qat_sha256_prefix": ""}, qat_ref_gguf=qat_b, require_qat=True)
        assert guard_ok["verified"] is True
        rejected_name = False
        try:
            enforce_qat_base_guard(non_qat_name, {"expected_qat_sha256_prefix": ""}, require_qat=True)
        except ValueError:
            rejected_name = True
        assert rejected_name, "Expected non-QAT Q8_0 filename rejection"
        rejected_prov = False
        try:
            enforce_qat_base_guard(non_qat_drift, {"expected_qat_sha256_prefix": ""}, qat_ref_gguf=qat_a, require_qat=True)
        except ValueError:
            rejected_prov = True
        assert rejected_prov, "Expected PROVENANCE_MISMATCH rejection against QAT reference"
        log("[PASS 2/8] QAT-only checkpoint guard & read-only mmap check_drafter_provenance() verified")

        # Test 3: Offline lossless LoRA `.npz` merge into QAT GGUF (byte-verbatim token_embd + F32 norms!)
        delta_npz = tmp / "delta_test.npz"
        np.savez_compressed(
            delta_npz,
            **{
                "nextn.pre_projection.weight::a": np.ones((4, 128), dtype=np.float32) * 0.01,
                "nextn.pre_projection.weight::b": np.ones((64, 4), dtype=np.float32) * 0.01,
                "nextn.pre_projection.weight::scale": np.array([2.0], dtype=np.float32),
            },
        )
        merged_gguf = tmp / "merged_qat.gguf"
        mres = merge_lora_npz_into_qat_gguf(qat_a, delta_npz, merged_gguf, verify_parent_sha256=sha256_file(qat_a))
        assert mres["adapted_tensors"] == 1 and mres["copied_verbatim_tensors"] == 3
        assert mres["post_provenance"]["status"] == "PASS" and mres["post_provenance"]["max_rel_l2_diff"] == 0.0
        # Verify token_embd.weight raw bytes are 100% byte-identical (zero double-quantization drift!)
        ia, im = read_gguf_full(qat_a), read_gguf_full(merged_gguf)
        ta = next(t for t in ia["tensors"] if t["name"] == "token_embd.weight")
        tm = next(t for t in im["tensors"] if t["name"] == "token_embd.weight")
        with qat_a.open("rb") as fa, merged_gguf.open("rb") as fm:
            fa.seek(ia["data_offset"] + ta["offset"])
            fm.seek(im["data_offset"] + tm["offset"])
            assert fa.read(ta["nbytes"]) == fm.read(tm["nbytes"]), "token_embd.weight was not copied byte-verbatim!"
        log("[PASS 3/8] Lossless LoRA merge into QAT GGUF & byte-verbatim token_embd preservation verified")

        # Test 4: AngelSpec D-PACE exact prefix survival weights
        q_arr = np.array([[0.15, 0.85, 0.30, 0.90], [0.95, 0.80, 0.70, 0.60]], dtype=np.float64)
        w_out = compute_dpace_prefix_weights_np(q_arr, rho=0.5)
        w_exp = np.array([[1.0, 0.5, 0.425, 0.2125], [1.0, 0.95, 0.76, 0.532]], dtype=np.float64)
        assert np.allclose(w_out, w_exp, atol=1e-12)
        log("[PASS 4/8] Tencent/AngelSpec D-PACE prefix weights (rho=0.5 floor & cumprod) verified")

        # Test 5: Hard Per-Domain OOD Validation Gate (9-pillar 100% mix + universal pass + single-domain regression abort!)
        assert len(DIVERSE_HF_BUCKETS) == 9
        w_sum = sum(b[2] for b in DIVERSE_HF_BUCKETS)
        assert abs(w_sum - 1.0) < 1e-9, f"9-pillar weight sum must be 1.0, got {w_sum}"
        assert {b[0] for b in DIVERSE_HF_BUCKETS} == {
            "cs_code", "de_prose", "de_legal_fin", "physics_math", "biology_life",
            "chem_eng", "long_ctx_rag", "json_agent", "en_science",
        }
        q4k = compute_bucket_quotas(4000)
        assert sum(q4k.values()) == 4000 and q4k["cs_code"] == 680 and q4k["de_prose"] == 560 and q4k["de_legal_fin"] == 320
        assert q4k["physics_math"] == 480 and q4k["biology_life"] == 440 and q4k["chem_eng"] == 400
        assert q4k["long_ctx_rag"] == 360 and q4k["json_agent"] == 400 and q4k["en_science"] == 360
        n_phys = normalize_hf_chat_record({"message_1": "Derive Maxwell's wave equation.", "message_2": "Taking the curl of Faraday's law yields the electromagnetic wave equation."}, "physics_math", "stem_science")
        n_bio = normalize_hf_chat_record({"question": "What drives ATP synthase?", "correct_answer": "Proton motive force", "support": "The electrochemical proton gradient across the inner mitochondrial membrane drives ATP synthesis."}, "biology_life", "stem_science")
        n_cs = normalize_hf_chat_record({"query": "Prove Dijkstra's algorithm complexity.", "answer": "With a binary heap, Dijkstra runs in O((V + E) log V) time for non-negative edge weights."}, "cs_code", "code_refactor")
        n_rag = normalize_hf_chat_record({"contexts": ["Section 1: Orion uses 4 GiB VRAM."], "question": "How much VRAM does Orion have?", "answers": ["Workstation Orion has 4 GiB of GDDR5 VRAM on the Quadro P2000."]}, "long_ctx_rag", "long_ctx_rag")
        assert n_phys is not None and n_bio is not None and n_cs is not None and n_rag is not None
        assert n_phys["_eval_domain"] == "stem_science" and n_rag["_eval_domain"] == "long_ctx_rag"

        base_d = {"de_prose": {"e_tau": 2.90}, "code_refactor": {"e_tau": 3.10}, "json_agent": {"e_tau": 3.40}, "stem_science": {"e_tau": 3.05}, "long_ctx_rag": {"e_tau": 2.80}}
        win_d = {"de_prose": {"e_tau": 2.96}, "code_refactor": {"e_tau": 3.15}, "json_agent": {"e_tau": 3.44}, "stem_science": {"e_tau": 3.12}, "long_ctx_rag": {"e_tau": 2.85}}
        overfit_d = {"de_prose": {"e_tau": 2.84}, "code_refactor": {"e_tau": 3.25}, "json_agent": {"e_tau": 3.55}, "stem_science": {"e_tau": 3.10}, "long_ctx_rag": {"e_tau": 2.85}}
        stem_reg_d = {"de_prose": {"e_tau": 2.95}, "code_refactor": {"e_tau": 3.16}, "json_agent": {"e_tau": 3.45}, "stem_science": {"e_tau": 2.99}, "long_ctx_rag": {"e_tau": 2.85}}
        doms5 = (*REQUIRED_OOD_DOMAINS, "stem_science", "long_ctx_rag")
        g_win = evaluate_ood_domain_gate(base_d, win_d, required_domains=doms5, max_domain_drop=0.0, min_overall_gain=0.005)
        assert g_win["allow_export"] is True and g_win["verdict"] == "PASS_EXPORT_APPROVED"
        g_abort = evaluate_ood_domain_gate(base_d, overfit_d, required_domains=doms5, max_domain_drop=0.0, min_overall_gain=0.005)
        assert g_abort["allow_export"] is False and g_abort["verdict"] == "ABORTED_OOD_REGRESSION"
        assert "de_prose" in g_abort["reason"]
        g_stem_abort = evaluate_ood_domain_gate(base_d, stem_reg_d, required_domains=doms5, max_domain_drop=0.0, min_overall_gain=0.005)
        assert g_stem_abort["allow_export"] is False and g_stem_abort["verdict"] == "ABORTED_OOD_REGRESSION"
        assert "stem_science" in g_stem_abort["reason"]
        log("[PASS 5/8] Hard per-domain OOD validation gate (9-pillar 100% mix + universal pass + single-domain regression abort) verified")

        # Test 6: Disjoint per-domain prefix-grouped splitter (zero template leakage across train & eval)
        syn = []
        for d in REQUIRED_OOD_DOMAINS:
            for i in range(15):
                rec = {"_source": "hf_diverse", "_domain": d, "messages": [{"role": "user", "content": f"Topic {d} item_alpha_{i}"}, {"role": "assistant", "content": "Detailed response text here."}]}
                syn.append({"file": f"{d}_{i}.safetensors", "eval_domain": d, "group_key": compute_prompt_group_key(rec)})
        tr_s, ev_by_d = split_train_eval_by_domain_disjoint(syn, eval_per_domain=3, seed=42)
        tr_gk = {r["group_key"] for r in tr_s}
        for d in REQUIRED_OOD_DOMAINS:
            assert len(ev_by_d[d]) >= 3
            assert tr_gk.isdisjoint({r["group_key"] for r in ev_by_d[d]}), f"Group leakage in {d}"
        log("[PASS 6/8] Prefix-grouped per-domain disjoint OOD train/eval splitter verified (0 leak)")

        # Test 7: Strict JSON allow_nan=False, zero dashes, zero PII & < 40 MiB packaging
        nan_rej = False
        try:
            strict_json_dumps({"x": float("inf")})
        except ValueError:
            nan_rej = True
        assert nan_rej
        synth_sum = {
            "job": "w5_train_gemma4_qat_mtp_dpace",
            "target": "gemma4-26b",
            "qat_provenance_guard": guard_ok,
            "training": {"dpace_rho": 0.5, "lora_rank": 16},
            "ood_domain_gate": g_win,
            "overall_pass": True,
            "elapsed_total_s": 1.23,
        }
        md = render_markdown_report(synth_sum)
        js = strict_json_dumps(synth_sum)
        for blob in (md, js):
            assert "\u2014" not in blob and "\u2013" not in blob
            assert str(Path.home()) not in blob
        out_t = tmp / "out_w5_qat_mtp.tar.gz"
        pkg = package_outputs(tmp / "pkg_out", synth_sum, out_t)
        assert out_t.is_file() and pkg["size_bytes"] < HARD_TAR_LIMIT_BYTES
        log(f"[PASS 7/8] Strict JSON, zero dashes, zero PII & < 40 MiB packaging verified ({pkg['size_mib']:.4f} MiB)")

        # Test 8: Ampere/Hopper Turbo profile, tiled online logsumexp parity & length-bucketed batching
        p80 = select_vram_turbo_profile(81920, 128.0)
        p40 = select_vram_turbo_profile(40960, 80.0)
        p24 = select_vram_turbo_profile(23034, 50.0)
        p16 = select_vram_turbo_profile(15360, 12.0)
        assert p80["tier"] == "h100_a100_80gb" and p80["batch_size"] == 8 and p80["vocab_chunk"] == 8192
        assert p40["tier"] == "a100_40gb" and p40["batch_size"] == 4
        assert p24["tier"] == "l4_24gb" and p24["batch_size"] == 2
        assert p16["tier"] == "t4_or_cpu" and p16["batch_size"] == 1
        assert probe_host_ram_gib() > 0.0

        rng_np = np.random.default_rng(7)
        z_syn = rng_np.standard_normal((13, 1000)).astype(np.float64) * 3.5
        lse_ref = np.max(z_syn, axis=-1) + np.log(np.sum(np.exp(z_syn - np.max(z_syn, axis=-1, keepdims=True)), axis=-1))
        lse_tiled = tiled_logsumexp_np(z_syn, vocab_chunk=137)
        assert np.allclose(lse_ref, lse_tiled, atol=1e-11), f"Tiled LSE mismatch: {np.max(np.abs(lse_ref - lse_tiled))}"

        bucket_in = [{"file": f"s_{i}.st", "n_tokens": 64 + ((i * 37) % 300)} for i in range(25)]
        batches_out = build_length_bucketed_batches(bucket_in, batch_size=4, rng=random.Random(11))
        flat_files = [r["file"] for b in batches_out for r in b]
        assert sorted(flat_files) == sorted(r["file"] for r in bucket_in)
        assert all(1 <= len(b) <= 4 for b in batches_out)

        try:
            import torch

            torch.manual_seed(0)
            h_a = torch.randn(2, 5, 16, requires_grad=True)
            h_b = h_a.detach().clone().requires_grad_(True)
            w_lm = torch.randn(97, 16)
            vm = torch.tensor([[True, True, False, True, False], [False, True, True, True, True]])
            y_ce = torch.randint(0, 97, (2, 5))
            tk_i = torch.randint(0, 97, (2, 5, 6))
            tk_lp = torch.randn(2, 5, 6)
            ce_w = torch.full((2, 5), 0.1)
            sw = torch.full((2, 5), 0.75)

            la, pa, ha, qa, _ = _chunked_mtp_dpace_step(h_a, w_lm, vm, y_ce, tk_i, tk_lp, ce_w, sw, logit_chunk=4, vocab_chunk=0)
            lb, pb, hb, qb, _ = _chunked_mtp_dpace_step(h_b, w_lm, vm, y_ce, tk_i, tk_lp, ce_w, sw, logit_chunk=4, vocab_chunk=23)
            la.backward()
            lb.backward()
            assert torch.allclose(la.detach(), lb.detach(), atol=1e-5)
            assert torch.equal(pa, pb) and torch.equal(ha, hb)
            assert torch.allclose(qa, qb, atol=1e-5)
            assert h_a.grad is not None and h_b.grad is not None and torch.allclose(h_a.grad, h_b.grad, atol=1e-5)
        except ImportError:
            pass
        log("[PASS 8/8] Ampere/Hopper turbo profiles, tiled online logsumexp parity & length-bucketed batching verified")

    log("=== W5 GEMMA-4 QAT-MTP D-PACE ALL 8 SELF-TESTS PASSED ===")
    return 0


# ---------------------------------------------------------------------------
# 6. CLI & Main Entrypoint (Training + Offline Merge)
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Workstation Orion Wave 5: Gemma-4 QAT-MTP GKD + AngelSpec D-PACE Trainer & Merger."
    )
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU offline verification suite and exit.")
    ap.add_argument("--apply-lora-npz", action="store_true", help="Merge exported F32 LoRA .npz into verified QAT GGUF offline.")
    ap.add_argument("--base-gguf", default="", help="Base QAT MTP GGUF path.")
    ap.add_argument("--lora-npz", default="", help="Trained F32 LoRA .npz path.")
    ap.add_argument("--out-gguf", default="", help="Output merged Q4_0 GGUF path.")
    ap.add_argument("--parent-sha256", default="", help="Expected parent QAT GGUF SHA-256.")
    ap.add_argument("--target", default="", help="Override ORION_W5_MTP_TARGET.")
    ap.add_argument(
        "--trust-remote-code",
        action="store_true",
        default=False,
        help="Opt-in to executing custom HuggingFace model code (default: False).",
    )
    return ap.parse_known_args(argv)[0]


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    if args.apply_lora_npz:
        if not args.base_gguf or not args.lora_npz or not args.out_gguf:
            raise ValueError("--apply-lora-npz requires --base-gguf, --lora-npz, and --out-gguf")
        res = merge_lora_npz_into_qat_gguf(
            Path(args.base_gguf), Path(args.lora_npz), Path(args.out_gguf),
            verify_parent_sha256=(args.parent_sha256 or None),
        )
        print(strict_json_dumps(res))
        return 0

    import contextlib
    import torch
    from safetensors.torch import load_file
    from huggingface_hub import hf_hub_download

    # Remove stale Colab torchao (<0.16) that can break transformers>=5.2 model loading on fresh VMs
    if Path("/content").is_dir():
        try:
            tao_v = importlib.metadata.version("torchao")
            tao_parts = tuple(int("".join(c for c in s if c.isdigit()) or "0") for s in tao_v.split(".")[:3])
            if tao_parts < (0, 16, 0):
                log(f"[Setup] Uninstalling incompatible Colab torchao=={tao_v} (< 0.16.0)...")
                subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False, preexec_fn=enforce_no_core_dumps)
        except importlib.metadata.PackageNotFoundError:
            pass

    t_start = time.monotonic()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    vram_mib = 0
    cc_major, cc_minor = 0, 0
    use_bf16 = False
    tf32_enabled = False
    if dev.type == "cuda":
        cc_major, cc_minor = torch.cuda.get_device_capability(0)
        vram_mib = int(torch.cuda.get_device_properties(0).total_memory // (1024 * 1024))
        use_bf16 = bool(torch.cuda.is_bf16_supported())
        if cc_major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            if hasattr(torch, "set_float32_matmul_precision"):
                torch.set_float32_matmul_precision("high")
            tf32_enabled = True
    avail_ram_gib = probe_host_ram_gib()
    turbo = select_vram_turbo_profile(vram_mib, avail_ram_gib)
    log(
        f"[Hardware] dev={dev} sm_{cc_major}{cc_minor} vram={vram_mib}MiB ram={avail_ram_gib}GiB | "
        f"tier={turbo['tier']} tf32={tf32_enabled} bf16={use_bf16}"
    )

    target_key = (args.target or os.environ.get("ORION_W5_MTP_TARGET", "gemma4-26b")).strip()
    if target_key not in QAT_MTP_CATALOG:
        raise ValueError(f"Unknown ORION_W5_MTP_TARGET={target_key!r}; expected one of {list(QAT_MTP_CATALOG.keys())}")
    spec = copy.deepcopy(QAT_MTP_CATALOG[target_key])

    target_out_dir = OUT_DIR / target_key
    if target_out_dir.exists():
        shutil.rmtree(target_out_dir, ignore_errors=True)
    target_out_dir.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or None

    require_qat = os.environ.get("ORION_W5_MTP_REQUIRE_QAT", "1").strip() != "0"
    base_env = os.environ.get("ORION_W5_MTP_BASE_GGUF", "").strip()
    if base_env and Path(base_env).is_file():
        base_gguf = Path(base_env)
    else:
        from huggingface_hub import HfApi

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        repos = [spec["qat_mtp_hf_repo"]] + [r for r in spec.get("qat_mtp_fallback_repos", []) if r != spec["qat_mtp_hf_repo"]]
        base_gguf = None
        last_dl_err: Optional[Exception] = None
        for repo in repos:
            try:
                base_gguf = Path(
                    hf_hub_download(
                        repo_id=repo,
                        filename=spec["qat_mtp_filename"],
                        local_dir=str(MODELS_DIR),
                        token=token,
                    )
                )
                break
            except Exception as exc:
                last_dl_err = exc
            try:
                api = HfApi(token=token)
                files = [
                    f for f in api.list_repo_files(repo_id=repo)
                    if f.lower().endswith(".gguf")
                    and "mtp" in f.lower()
                    and (not require_qat or not _NON_QAT_FILENAME_RE.search(Path(f).name))
                ]
                if files:
                    base_gguf = Path(
                        hf_hub_download(repo_id=repo, filename=sorted(files)[0], local_dir=str(MODELS_DIR), token=token)
                    )
                    break
            except Exception as exc:
                last_dl_err = exc
        if base_gguf is None:
            raise RuntimeError(f"Failed to download QAT MTP base GGUF ({repos}): {last_dl_err}")
    ref_env = os.environ.get("ORION_W5_MTP_QAT_REF_GGUF", "").strip()
    qat_ref = Path(ref_env) if (ref_env and Path(ref_env).is_file()) else None
    prov_guard = enforce_qat_base_guard(base_gguf, spec, qat_ref_gguf=qat_ref, require_qat=require_qat)
    log(f"[Guard] QAT base verified: {prov_guard['filename']} ({prov_guard['token_embd_dtype']}, sha256={prov_guard['sha256'][:16]}...)")

    # Build multi-domain corpus (Orion on-policy + 4,000 diverse open HF rows)
    extra_seqs = max(0, int(os.environ.get("ORION_W5_MTP_EXTRA_SEQS", "4000")))
    hf_rows, hf_cnts = load_diverse_hf_corpora(extra_seqs, seed=42, token=token)
    orion_rows: List[Dict[str, Any]] = []
    corp_tar = Path(os.environ.get("ORION_W5_MTP_CORPORA_TAR", str(CONTENT_ROOT / "w14_corpora_complete.tar.gz")))
    if corp_tar.is_file():
        with tarfile.open(corp_tar, "r:gz") as tf:
            for m in tf.getmembers():
                if not m.isfile() or not m.name.endswith(".jsonl"):
                    continue
                for dom in REQUIRED_OOD_DOMAINS:
                    if Path(m.name).name == f"{spec['corpora_prefix']}_{dom}.jsonl":
                        ef = tf.extractfile(m)
                        if ef is not None:
                            for ln in ef.read().decode("utf-8", errors="replace").splitlines():
                                if ln.strip():
                                    rec = json.loads(ln)
                                    rec["_domain"] = dom
                                    rec["_eval_domain"] = dom
                                    rec["_source"] = "orion_onpolicy"
                                    orion_rows.append(rec)

    all_rows = orion_rows + hf_rows
    teacher_hf = os.environ.get("ORION_W5_MTP_TEACHER_HF", spec["default_teacher_hf"]).strip()
    cache_dir = CACHE_ROOT / target_key
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)
    stage0_meta = extract_stage0_gkd_cache(
        spec=spec, teacher_hf=teacher_hf, rows=all_rows, cache_dir=cache_dir,
        max_seq_len=max(64, int(os.environ.get("ORION_W5_MTP_MAX_SEQ_LEN", "384"))),
        gkd_frac=max(0.0, min(1.0, float(os.environ.get("ORION_W5_MTP_GKD_FRAC", "0.20")))),
        gkd_max_new=max(16, int(os.environ.get("ORION_W5_MTP_GKD_MAX_NEW", "96"))),
        stage0_max_s=max(0.0, float(os.environ.get("ORION_W5_MTP_STAGE0_MAX_S", "900"))),
        token=token,
        trust_remote_code=bool(args.trust_remote_code),
    )

    lora_rank = max(4, int(os.environ.get("ORION_W5_MTP_RANK", "16")))
    lora_alpha = float(os.environ.get("ORION_W5_MTP_ALPHA", "32.0"))
    epochs = max(1, int(os.environ.get("ORION_W5_MTP_EPOCHS", "3")))
    horizon_k = max(2, min(6, int(os.environ.get("ORION_W5_MTP_HORIZON", "4"))))
    dpace_rho = float(os.environ.get("ORION_W5_MTP_DPACE_RHO", "0.5"))
    lr = float(os.environ.get("ORION_W5_MTP_LR", "2e-4"))
    batch_size = max(1, int(os.environ.get("ORION_W5_MTP_BATCH_SIZE", str(turbo["batch_size"]))))
    grad_accum = max(1, int(os.environ.get("ORION_W5_MTP_GRAD_ACCUM", str(turbo["grad_accum"]))))
    logit_chunk = max(16, int(os.environ.get("ORION_W5_MTP_LOGIT_CHUNK", str(turbo["logit_chunk"]))))
    vocab_chunk = max(0, int(os.environ.get("ORION_W5_MTP_VOCAB_CHUNK", str(turbo["vocab_chunk"]))))
    ram_budget_gib = max(0.0, float(os.environ.get("ORION_W5_MTP_RAM_CACHE_GIB", str(turbo["ram_cache_budget_gib"]))))
    want_compile = os.environ.get("ORION_W5_MTP_TORCH_COMPILE", "1" if cc_major >= 8 else "0").strip() == "1"
    early_stop_patience = max(0, int(os.environ.get("ORION_W5_MTP_EARLY_STOP_PATIENCE", "3")))
    eval_every_env = max(0, int(os.environ.get("ORION_W5_MTP_EVAL_EVERY_STEPS", "0")))
    max_dom_drop = float(os.environ.get("ORION_W5_MTP_MAX_DOM_DROP", "0.0"))
    min_overall_gain = float(os.environ.get("ORION_W5_MTP_MIN_OVERALL_GAIN", "0.005"))

    gate_stem = os.environ.get("ORION_W5_MTP_GATE_STEM", "1").strip() != "0"
    n_stem_shards = sum(1 for r in stage0_meta["shard_records"] if str(r.get("eval_domain") or "") == "stem_science")
    n_rag_shards = sum(1 for r in stage0_meta["shard_records"] if str(r.get("eval_domain") or "") == "long_ctx_rag")
    active_ood_domains = list(REQUIRED_OOD_DOMAINS)
    if gate_stem and n_stem_shards >= 10:
        active_ood_domains.append("stem_science")
    if gate_stem and n_rag_shards >= 10:
        active_ood_domains.append("long_ctx_rag")
    log(
        f"[Stage-1] Active hard OOD gate domains ({len(active_ood_domains)}): {active_ood_domains} "
        f"(stem_shards={n_stem_shards}, long_ctx_rag_shards={n_rag_shards})"
    )

    train_recs, eval_by_dom_recs = split_train_eval_by_domain_disjoint(
        stage0_meta["shard_records"], required_domains=active_ood_domains, eval_per_domain=40, seed=42
    )
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    tgt_embed_w = load_file(str(cache_dir / "shared_tables.safetensors"))["tgt_embed_weight"].to(device=dev, dtype=dtype)

    # Keep trainable LoRA master weights in FP32 while storing large frozen buffers in BF16 on Ampere/Hopper
    student = build_torch_qat_mtp_student(base_gguf, lora_rank=lora_rank, lora_alpha=lora_alpha).to(device=dev)
    if use_bf16:
        for bname, buf in list(student.named_buffers()):
            if buf.is_floating_point() and ("base_weight" in bname or "token_embd" in bname):
                buf.data = buf.data.to(torch.bfloat16)

    trainable_params = [p for p in student.parameters() if p.requires_grad]
    used_fused_adamw = False
    if dev.type == "cuda":
        try:
            optim = torch.optim.AdamW(trainable_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.05, fused=True)
            used_fused_adamw = True
        except (TypeError, RuntimeError):
            optim = torch.optim.AdamW(trainable_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    else:
        optim = torch.optim.AdamW(trainable_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.05)

    compiled_step_fn: Optional[Any] = None
    used_torch_compile = False
    if want_compile and dev.type == "cuda" and hasattr(torch, "compile"):
        try:
            compiled_step_fn = torch.compile(student.forward_step, mode="default", dynamic=True)
            used_torch_compile = True
        except Exception as exc:
            log(f"[Stage-1] torch.compile skipped (using eager): {exc}")

    # Pre-load Stage-0 shards into host High-RAM (0 repeated disk I/O across epochs)
    eval_flat = [r for rl in eval_by_dom_recs.values() for r in rl]
    ram_cache, ram_stats = preload_shards_to_ram(cache_dir, eval_flat + train_recs, ram_budget_gib)
    log(
        f"[Stage-1] Turbo config: bs={batch_size} ga={grad_accum} (eff={batch_size * grad_accum}) | "
        f"logit_chunk={logit_chunk} vocab_chunk={vocab_chunk} | fused_adamw={used_fused_adamw} "
        f"torch_compile={used_torch_compile} | RAM cache={ram_stats['cached_shards']}/{ram_stats['total_shards']} "
        f"({ram_stats['cached_mib']} MiB)"
    )

    def _get_shard(fname: str) -> Dict[str, Any]:
        cached = ram_cache.get(fname)
        return cached if cached is not None else load_file(str(cache_dir / fname))

    def _autocast_ctx():
        if dev.type == "cuda" and use_bf16:
            return torch.amp.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def _eval_domain_shards(recs_list: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        student.eval()
        tau_s, loss_s, n = 0.0, 0.0, 0
        with torch.inference_mode(), _autocast_ctx():
            for r in recs_list:
                it = _get_shard(r["file"])
                if int(it["input_ids"].shape[0]) <= horizon_k + 2:
                    continue
                _, st = compute_gemma4_mtp_dpace_loss(
                    student, tgt_embed_w,
                    it["h_tgt"].unsqueeze(0).to(dev, dtype),
                    it["k_swa"].unsqueeze(0).to(dev, dtype),
                    it["v_swa"].unsqueeze(0).to(dev, dtype),
                    it["k_glob"].unsqueeze(0).to(dev, dtype),
                    it["v_glob"].unsqueeze(0).to(dev, dtype),
                    it["input_ids"].unsqueeze(0).long().to(dev),
                    it["assistant_mask"].unsqueeze(0).bool().to(dev),
                    it["topk_ids"].unsqueeze(0).long().to(dev),
                    it["topk_logprobs"].unsqueeze(0).to(dev, dtype),
                    horizon_k=horizon_k, dpace_rho=dpace_rho,
                    is_onpolicy=it["is_onpolicy"].bool().to(dev),
                    logit_chunk=logit_chunk, vocab_chunk=vocab_chunk, eval_ar_rollout=True,
                )
                tau_s += float(st["e_tau"])
                loss_s += float(st["loss"])
                n += 1
        student.train()
        n = max(1, n)
        return {"e_tau": round(tau_s / n, 4), "loss": round(loss_s / n, 6), "n_eval": n}

    # Exact baseline OOD evaluation at step=0 (LoRA B=0 == unmodified QAT MTP!)
    base_ood = {dom: _eval_domain_shards(rlist) for dom, rlist in eval_by_dom_recs.items()}
    log(f"[Stage-1] Step-0 Base QAT OOD AR E[tau]: {base_ood}")

    best_gate = evaluate_ood_domain_gate(
        base_ood, base_ood, required_domains=active_ood_domains, max_domain_drop=max_dom_drop, min_overall_gain=min_overall_gain
    )
    best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items() if "lora_" in k}
    best_ood = copy.deepcopy(base_ood)
    best_ep = 0
    rng = random.Random(42)

    est_batches_per_ep = max(1, math.ceil(len(train_recs) / float(batch_size)))
    est_opt_steps_per_ep = max(1, math.ceil(est_batches_per_ep / float(grad_accum)))
    total_opt_steps = max(1, est_opt_steps_per_ep * epochs)
    warmup_steps = max(1, int(round(0.05 * total_opt_steps)))
    eval_every_steps = eval_every_env if eval_every_env > 0 else max(1, est_opt_steps_per_ep // 2)

    def _set_cosine_lr(step_idx: int) -> float:
        if step_idx < warmup_steps:
            cur_lr = lr * float(step_idx + 1) / float(warmup_steps)
        else:
            prog = min(1.0, float(step_idx - warmup_steps) / float(max(1, total_opt_steps - warmup_steps)))
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optim.param_groups:
            pg["lr"] = cur_lr
        return cur_lr

    global_opt_step = 0
    stale_evals = 0
    best_eval_mean_tau = float(best_gate["mean_base_e_tau"])
    early_stopped = False
    eval_history: List[Dict[str, Any]] = []

    def _run_periodic_ood_eval(tag: str, ep_num: int) -> bool:
        nonlocal best_gate, best_ood, best_ep, best_state, stale_evals, best_eval_mean_tau
        cur_ood = {dom: _eval_domain_shards(rlist) for dom, rlist in eval_by_dom_recs.items()}
        cur_gate = evaluate_ood_domain_gate(
            base_ood, cur_ood, required_domains=active_ood_domains, max_domain_drop=max_dom_drop, min_overall_gain=min_overall_gain
        )
        log(f"[Stage-1] {tag} (opt_step={global_opt_step}) OOD gate={cur_gate['verdict']} ({cur_gate['reason']})")
        eval_history.append({"tag": tag, "opt_step": global_opt_step, "gate": cur_gate})
        cur_mean = float(cur_gate["mean_cand_e_tau"])
        if cur_gate["allow_export"] and cur_mean > float(best_gate["mean_cand_e_tau"]):
            best_gate = cur_gate
            best_ood = cur_ood
            best_ep = ep_num
            best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items() if "lora_" in k}
        if cur_mean >= best_eval_mean_tau + 0.002:
            best_eval_mean_tau = cur_mean
            stale_evals = 0
        else:
            stale_evals += 1
        return bool(early_stop_patience > 0 and ep_num >= 1 and stale_evals >= early_stop_patience)

    for ep in range(epochs):
        if early_stopped:
            break
        p_ss = 0.0 if ep == 0 else 0.5
        batches = build_length_bucketed_batches(train_recs, batch_size, rng)
        optim.zero_grad(set_to_none=True)
        accum_cnt = 0
        for b_idx, b_recs in enumerate(batches):
            items = [it for it in (_get_shard(r["file"]) for r in b_recs) if int(it["input_ids"].shape[0]) > horizon_k + 2]
            if not items:
                continue
            batch = _collate_mtp_batch(items, dev, dtype)
            with _autocast_ctx():
                try:
                    loss, _ = compute_gemma4_mtp_dpace_loss(
                        student, tgt_embed_w,
                        batch["h_tgt"], batch["k_swa"], batch["v_swa"], batch["k_glob"], batch["v_glob"],
                        batch["input_ids"], batch["assistant_mask"], batch["topk_ids"], batch["topk_logprobs"],
                        horizon_k=horizon_k, dpace_rho=dpace_rho, sched_sample_prob=p_ss,
                        is_onpolicy=batch["is_onpolicy"], logit_chunk=logit_chunk, vocab_chunk=vocab_chunk,
                        eval_ar_rollout=False, forward_step_fn=compiled_step_fn,
                    )
                except Exception as exc:
                    if compiled_step_fn is not None:
                        log(f"[Stage-1] Disabling torch.compile after runtime error (falling back to eager): {exc}")
                        compiled_step_fn = None
                        used_torch_compile = False
                        loss, _ = compute_gemma4_mtp_dpace_loss(
                            student, tgt_embed_w,
                            batch["h_tgt"], batch["k_swa"], batch["v_swa"], batch["k_glob"], batch["v_glob"],
                            batch["input_ids"], batch["assistant_mask"], batch["topk_ids"], batch["topk_logprobs"],
                            horizon_k=horizon_k, dpace_rho=dpace_rho, sched_sample_prob=p_ss,
                            is_onpolicy=batch["is_onpolicy"], logit_chunk=logit_chunk, vocab_chunk=vocab_chunk,
                            eval_ar_rollout=False,
                        )
                    else:
                        raise
            (loss / float(grad_accum)).backward()
            accum_cnt += 1
            is_last = (b_idx + 1) == len(batches)
            if accum_cnt >= grad_accum or is_last:
                _set_cosine_lr(global_opt_step)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optim.step()
                optim.zero_grad(set_to_none=True)
                global_opt_step += 1
                accum_cnt = 0
                if (not is_last) and eval_every_steps > 0 and (global_opt_step % eval_every_steps == 0):
                    if _run_periodic_ood_eval(f"Epoch {ep + 1}/{epochs} mid", ep + 1):
                        log(f"[Stage-1] Plateau early stopping triggered after {stale_evals} stale OOD evals")
                        early_stopped = True
                        break

        if not early_stopped:
            if _run_periodic_ood_eval(f"Epoch {ep + 1}/{epochs} end", ep + 1):
                log(f"[Stage-1] Plateau early stopping triggered after {stale_evals} stale OOD evals")
                early_stopped = True

    export_info: Dict[str, Any] = {"exported": False, "aborted_reason": best_gate["reason"]}
    if best_gate["allow_export"] and best_ep > 0:
        cur_sd = student.state_dict()
        for k, v in best_state.items():
            cur_sd[k].copy_(v.to(dev))
        npz_path = target_out_dir / f"{spec['export_stem']}_lora_r{lora_rank}.npz"
        exp = student.export_lora_ab_npz(npz_path)
        exp["parent_qat_gguf"] = prov_guard["filename"]
        exp["parent_qat_sha256"] = prov_guard["sha256"]
        export_info = {"exported": True, **exp}
    else:
        log(f"[Stage-2] EXPORT ABORTED BY OOD DOMAIN GATE: {best_gate['verdict']} ({best_gate['reason']})")

    ram_cache.clear()
    shutil.rmtree(cache_dir, ignore_errors=True)
    summary: Dict[str, Any] = {
        "job": "w5_train_gemma4_qat_mtp_dpace",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "target": target_key,
        "hardware": {
            "vram_mib": vram_mib,
            "cuda_arch": f"sm_{cc_major}{cc_minor}" if dev.type == "cuda" else "cpu",
            "avail_ram_gib": avail_ram_gib,
            "turbo_tier": turbo["tier"],
            "tf32": tf32_enabled,
            "bf16": use_bf16,
            "fused_adamw": used_fused_adamw,
            "torch_compile": used_torch_compile,
            "ram_cache": ram_stats,
        },
        "qat_provenance_guard": prov_guard,
        "stage0": {k: v for k, v in stage0_meta.items() if k != "shard_records"},
        "diverse_hf_counts": hf_cnts,
        "training": {
            "lora_rank": lora_rank,
            "lora_alpha": lora_alpha,
            "epochs": epochs,
            "best_epoch": best_ep,
            "global_opt_steps": global_opt_step,
            "early_stopped": early_stopped,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "logit_chunk": logit_chunk,
            "vocab_chunk": vocab_chunk,
            "horizon_k": horizon_k,
            "dpace_rho": dpace_rho,
            "n_train": len(train_recs),
            "base_ood": base_ood,
            "best_ood": best_ood,
            "eval_history": eval_history,
        },
        "ood_domain_gate": best_gate,
        "export": export_info,
        "overall_pass": bool(best_gate["allow_export"]),
        "elapsed_total_s": round(time.monotonic() - t_start, 2),
    }
    out_tar = Path(os.environ.get("ORION_OUT_TAR", str(CONTENT_ROOT / f"out_w5_qat_mtp_{target_key}.tar.gz")))
    pkg = package_outputs(target_out_dir, summary, out_tar)
    log(f"=== W5 QAT-MTP Complete ({target_key}) | gate={best_gate['verdict']} | tar={pkg['size_mib']:.3f} MiB ===")
    return 0 if best_gate["allow_export"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
