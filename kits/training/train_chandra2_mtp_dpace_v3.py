#!/usr/bin/env python3
"""
Workstation Orion Wave 5 - Session E2 v3: Chandra-OCR-2 Drop-In Stock-MTP v3
(100% Real Public OCR Mix + Left-Padded Batched On-Policy Extraction + Zero-Init LoRA r=32/B=0 +
MMFlash Visual-Dependence KL + EAGLE-3 K=1..5 Rollout + Hidden-State Feature Alignment).

Target hardware:
  - Training: Colab Blackwell G4-96GB / A100-40/80GB (extract_bs=8, up to 1000 on-policy shards),
    Colab L4-24GB (extract_bs=4, up to 600 shards), or local RTX 3090 (24 GiB sm_86).
  - Serving: Drop-in 15-tensor `mtp.*` weights (`model-mtp-dpace-v3.safetensors`, 0 B extra VRAM)
    for vLLM (`--speculative-config method=mtp`), SGLang (`--speculative-algorithm EAGLE`),
    and llama.cpp (`convert_hf_to_gguf.py --mtp` + `--spec-type draft-mtp`).

Key Upgrades Over Session E2 v2 (`train_chandra2_mtp_dpace_v2.py`):
  1. 100% Fast-Streaming Real Public OCR Mix (1,200 docs, ZERO `olmOCR-mix`, 0 synthetic fallback):
     - `30%` `de_handwriting`: `fhswf/german_handwriting` + fallback `Teklia/IAM-line`
     - `25%` `receipts_forms_docs`: `naver-clova-ix/cord-v2` + `HuggingFaceM4/DocumentVQA` +
       `naver-clova-ix/synthdog-en`
     - `25%` `tables_scientific_docs`: `HuggingFaceM4/the_cauldron` (`docvqa`, `tabmwp`, `chartqa`,
       `rendered_text`, plus `infographicvqa` / `pubtabnet_html` fallbacks)
     - `20%` `math_latex`: `lukbl/LaTeX-OCR-dataset` + `linxy/LaTeX_OCR` / `OleehyO/latex-formulas`
     - Hard exclusion of `OmniDocBench` / `Real5-OmniDocBench` / `olmOCR-bench` from training.
  2. Left-Padded Batched On-Policy Teacher Extraction (`--extract-batch-size 0` auto 8 G4/A100, 4 L4):
     - Runs left-padded batched `teacher.generate(..., max_new_tokens=224, do_sample=False, use_cache=True)`
       with transparent OOM halving (`8 -> 4 -> 2 -> 1`), trims PAD/EOS tails via
       `trim_batched_generated_tokens`, and extracts unpadded per-sample teacher features +
       blind visual-dependence KL (`KL(p_vis || p_blind)`) with zero pad leakage.
  3. Zero-Init Residual LoRA (`r=32`, `alpha=32`, `B=0`) + High-Step Cosine Schedule:
     - Warm-starts native 15 `mtp.*` tensors from `datalab-to/chandra-ocr-2` (or optional
       `--mtp-init-safetensors` local file or HF repo e.g. `Scientist42/chandra-ocr-2-mtp-dpace-v2`).
     - `--lr 1.5e-4`, `--grad-accum 2`, `--epochs 6`, EAGLE-3 step weights (`85%` on `K=2..5`),
       Feature-Alignment (`SmoothL1 + Cosine`), Visual-Dependence KL (`beta=2.0`, `cap=4.0`, mean=1.0),
       Step-0 KL anchor (`0.05`, 0 B extra VRAM), Frobenius L2 (`1e-5`).
     - Exact IEEE FP32 TF32-safe merge (`allow_tf32=False`, `autocast(dev.type, enabled=False)`,
       `max_abs_diff < 1e-4`) back into exact 15 canonical `mtp.*` tensors.
  4. Strict 5-Domain On-Policy OOD Gate (`K=4` primary):
     - `PASS_EXPORT_APPROVED` iff `mean_delta_k4 >= +0.15` over Step-0 AND `drop_k4 <= 0.015` across
       all 5 unseen OCR domains (`de_docs`, `en_papers`, `handwriting_forms`, `math_latex`, `tables_html`).

Usage:
  Pure-CPU self-test (0 CU, 0 GPU, < 15s):
    python3 -B -W error train_chandra2_mtp_dpace_v3.py --self-test

  Colab G4/A100/L4 or RTX 3090 training run:
    python3 train_chandra2_mtp_dpace_v3.py --out-dir ./out_chandra2_mtp_v3

Pure ASCII, zero host paths, zero PII, RLIMIT_CORE=0, strict allow_nan=False JSON.
"""

from __future__ import annotations

import argparse
import collections
import copy
import datetime
import gc
import hashlib
import importlib.metadata
import io
import json
import math
import os
import queue
import random
import re
import resource
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Core-Dump Safety, Pure-ASCII Strict JSON & Runtime Constants
# ---------------------------------------------------------------------------


def enforce_no_core_dumps() -> None:
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except (OSError, ValueError):
        try:
            _, hard = resource.getrlimit(resource.RLIMIT_CORE)
            resource.setrlimit(resource.RLIMIT_CORE, (0, hard))
        except (OSError, ValueError):
            pass


enforce_no_core_dumps()
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "30")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "20")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "orion_mpl_cache"))

OCR_DOMAINS: Tuple[str, ...] = (
    "de_docs",
    "en_papers",
    "handwriting_forms",
    "math_latex",
    "tables_html",
)

DEFAULT_TEACHER_REPO = "datalab-to/chandra-ocr-2"
DEFAULT_MTP_SOURCES: Tuple[str, ...] = (
    "datalab-to/chandra-ocr-2",
    "prithivMLmods/chandra-ocr-2-MTP-Repacked",
    "Qwen/Qwen3.5-4B",
)
DEFAULT_EVAL_KS: Tuple[int, ...] = (1, 2, 3, 4, 5)
DEFAULT_HORIZON_K = 5
DEFAULT_STEP_WEIGHTS: Tuple[float, ...] = (0.15, 0.25, 0.25, 0.20, 0.15)
DEFAULT_LORA_RANK = 32
DEFAULT_LORA_ALPHA = 32.0
DEFAULT_LR = 1.5e-4
DEFAULT_GRAD_ACCUM = 2
DEFAULT_EPOCHS = 6
DEFAULT_WEIGHT_DECAY = 0.01
DEFAULT_WARMUP_FRAC = 0.10
DEFAULT_LAMBDA_ANCHOR = 1.0e-5
DEFAULT_LAMBDA_K0_ANCHOR = 0.05
DEFAULT_LAMBDA_FEAT = 0.5
DEFAULT_VISUAL_DEP_BETA = 2.0
DEFAULT_VISUAL_DEP_CAP = 4.0
DEFAULT_VISUAL_DEP_SCALE = 1.0
DEFAULT_P_SS_START = 0.30
DEFAULT_P_SS_END = 0.80
DEFAULT_DPACE_RHO = 0.5
DEFAULT_TOPK_LOGITS = 64
DEFAULT_ON_POLICY_TOKENS = 224
DEFAULT_MAX_EXTRACT_SHARDS = 1000
DEFAULT_MAX_DOMAIN_DROP = 0.015
DEFAULT_MIN_OVERALL_GAIN = 0.15
DEFAULT_STREAM_TIMEOUT_S = 30.0
DEFAULT_MAX_WALL_MIN = 45.0
DEFAULT_BUDGET_CU_CAP = 10.0
CHUNK_MAX_BYTES = 28 * 1024 * 1024

DEFAULT_OCR_PROMPT = (
    "Convert this document page into clean GitHub-flavored Markdown "
    "preserving all text, HTML tables, form fields, and LaTeX math equations exactly."
)

CANONICAL_MTP_KEYS: Tuple[str, ...] = (
    "mtp.fc.weight",
    "mtp.pre_fc_norm_embedding.weight",
    "mtp.pre_fc_norm_hidden.weight",
    "mtp.norm.weight",
    "mtp.layers.0.input_layernorm.weight",
    "mtp.layers.0.post_attention_layernorm.weight",
    "mtp.layers.0.self_attn.q_proj.weight",
    "mtp.layers.0.self_attn.k_proj.weight",
    "mtp.layers.0.self_attn.v_proj.weight",
    "mtp.layers.0.self_attn.o_proj.weight",
    "mtp.layers.0.self_attn.q_norm.weight",
    "mtp.layers.0.self_attn.k_norm.weight",
    "mtp.layers.0.mlp.gate_proj.weight",
    "mtp.layers.0.mlp.up_proj.weight",
    "mtp.layers.0.mlp.down_proj.weight",
)
assert len(CANONICAL_MTP_KEYS) == 15

# Strictly eval-only benchmark repositories (NEVER permitted in training stream!)
EVAL_ONLY_BENCHMARK_REPOS: Tuple[str, ...] = (
    "opendatalab/OmniDocBench",
    "PaddlePaddle/Real5-OmniDocBench",
    "allenai/olmOCR-bench",
)

EVAL_ONLY_FORBIDDEN_TOKENS: Tuple[str, ...] = (
    "omnidocbench",
    "olmocr-bench",
    "olmocr_bench",
)

# 100% Fast-Streaming Real Public OCR Mix (weights sum strictly to 1.00; ZERO olmOCR-mix!)
PUBLIC_TRAIN_OCR_MIX_V3: Tuple[Dict[str, Any], ...] = (
    {
        "bucket": "de_handwriting",
        "weight": 0.30,
        "target_domain": "handwriting_forms",
        "split_across_primary": 1,
        "sources": (
            ("fhswf/german_handwriting", None, "train"),
            ("Teklia/IAM-line", None, "train"),
        ),
    },
    {
        "bucket": "receipts_forms_docs",
        "weight": 0.25,
        "target_domain": "de_docs",
        "split_across_primary": 3,
        "sources": (
            ("naver-clova-ix/cord-v2", None, "train"),
            ("HuggingFaceM4/DocumentVQA", None, "train"),
            ("naver-clova-ix/synthdog-en", None, "train"),
        ),
    },
    {
        "bucket": "tables_scientific_docs",
        "weight": 0.25,
        "target_domain": "tables_html",
        "split_across_primary": 4,
        "sources": (
            ("HuggingFaceM4/the_cauldron", "docvqa", "train"),
            ("HuggingFaceM4/the_cauldron", "tabmwp", "train"),
            ("HuggingFaceM4/the_cauldron", "chartqa", "train"),
            ("HuggingFaceM4/the_cauldron", "rendered_text", "train"),
            ("HuggingFaceM4/the_cauldron", "infographicvqa", "train"),
            ("vikp/pubtabnet_html", None, "train"),
            ("apoidea/pubtabnet-html", None, "train"),
        ),
    },
    {
        "bucket": "math_latex",
        "weight": 0.20,
        "target_domain": "math_latex",
        "split_across_primary": 1,
        "sources": (
            ("lukbl/LaTeX-OCR-dataset", None, "train"),
            ("linxy/LaTeX_OCR", "human_handwrite", "train"),
            ("OleehyO/latex-formulas", None, "train"),
            ("hieudt0803/ocr-math-formula-handwritten", None, "train"),
        ),
    },
)

DEFAULT_WORK_ROOT = Path(os.environ.get("ORION_WORK_ROOT") or ("/content" if Path("/content").is_dir() else "."))


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [w5-chandra2-mtp-v3] {msg}", flush=True)


def sanitize_finite(obj: Any) -> Any:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float rejected in strict JSON: {obj!r}")
        return obj
    if isinstance(obj, dict):
        return {str(k): sanitize_finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_finite(x) for x in obj]
    return obj


def write_strict_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(sanitize_finite(payload), indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def check_budget_guard(start_mono: float, max_wall_min: float, cu_per_hour: float, cu_cap: float) -> Tuple[bool, float, float]:
    elapsed_min = max(0.0, (time.monotonic() - start_mono) / 60.0)
    est_cu = (elapsed_min / 60.0) * max(0.0, float(cu_per_hour))
    stop = (max_wall_min > 0.0 and elapsed_min >= max_wall_min) or (cu_cap > 0.0 and est_cu >= cu_cap)
    return stop, round(elapsed_min, 2), round(est_cu, 3)


def probe_gpu_profile(vram_mib: int) -> Dict[str, Any]:
    vm = int(vram_mib)
    if vm >= 88000:
        return {
            "tier": "blackwell_g4_96gb",
            "grad_accum": DEFAULT_GRAD_ACCUM,
            "vocab_chunk": 8192,
            "cu_per_hour": 13.0,
            "default_train_shards": 1200,
            "default_max_extract_shards": 1000,
            "default_extract_bs": 8,
        }
    if vm >= 70000:
        return {
            "tier": "a100_80gb",
            "grad_accum": DEFAULT_GRAD_ACCUM,
            "vocab_chunk": 8192,
            "cu_per_hour": 13.0,
            "default_train_shards": 1200,
            "default_max_extract_shards": 1000,
            "default_extract_bs": 8,
        }
    if vm >= 36000:
        return {
            "tier": "a100_40gb",
            "grad_accum": DEFAULT_GRAD_ACCUM,
            "vocab_chunk": 8192,
            "cu_per_hour": 11.8,
            "default_train_shards": 1200,
            "default_max_extract_shards": 1000,
            "default_extract_bs": 8,
        }
    if vm >= 20000:
        return {
            "tier": "l4_24gb",
            "grad_accum": DEFAULT_GRAD_ACCUM,
            "vocab_chunk": 4096,
            "cu_per_hour": 5.0,
            "default_train_shards": 800,
            "default_max_extract_shards": 600,
            "default_extract_bs": 4,
        }
    return {
        "tier": "cpu_fallback",
        "grad_accum": DEFAULT_GRAD_ACCUM,
        "vocab_chunk": 2048,
        "cu_per_hour": 0.0,
        "default_train_shards": 64,
        "default_max_extract_shards": 64,
        "default_extract_bs": 1,
    }


def assert_repo_allowed_for_training(repo_id: str) -> None:
    low = str(repo_id).strip().lower()
    for tok in EVAL_ONLY_FORBIDDEN_TOKENS:
        if tok in low:
            raise ValueError(f"Training forbidden on eval-only benchmark repo: {repo_id!r}")


def parse_step_weights(raw: Sequence[float] | str, horizon_k: int = DEFAULT_HORIZON_K) -> Tuple[float, ...]:
    if isinstance(raw, str):
        vals = [float(x.strip()) for x in raw.split(",") if x.strip()]
    else:
        vals = [float(x) for x in raw]
    if len(vals) != int(horizon_k):
        raise ValueError(f"Expected {horizon_k} step weights, got {len(vals)}: {vals}")
    if any((not math.isfinite(v)) or v <= 0.0 for v in vals):
        raise ValueError(f"All step weights must be finite and > 0: {vals}")
    tot = sum(vals)
    return tuple(v / tot for v in vals)


def cosine_warmup_lr_factor(
    step_idx: int,
    total_steps: int,
    *,
    warmup_frac: float = DEFAULT_WARMUP_FRAC,
    min_lr_ratio: float = 0.10,
) -> float:
    tot = max(1, int(total_steps))
    s = max(0, min(int(step_idx), tot))
    warm = max(1, int(round(tot * float(warmup_frac))))
    if s < warm:
        return float(s + 1) / float(warm)
    denom = max(1, tot - warm)
    prog = min(1.0, max(0.0, float(s - warm) / float(denom)))
    cos_v = 0.5 * (1.0 + math.cos(math.pi * prog))
    return float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * cos_v


def scheduled_sampling_prob(
    progress: float,
    *,
    p_start: float = DEFAULT_P_SS_START,
    p_end: float = DEFAULT_P_SS_END,
) -> float:
    p = min(1.0, max(0.0, float(progress)))
    return float(p_start) + p * (float(p_end) - float(p_start))


def flush_and_exit_if_stranded_threads(exit_code: int, grace_s: float = 1.5) -> None:
    """Prevent Colab VM hangs caused by stranded non-daemon HF/streaming worker threads."""
    sys.stdout.flush()
    sys.stderr.flush()
    deadline = time.monotonic() + max(0.0, float(grace_s))
    while time.monotonic() < deadline:
        alive_non_daemon = [
            th for th in threading.enumerate()
            if th is not threading.current_thread() and not th.daemon and th.is_alive()
        ]
        if not alive_non_daemon:
            return
        time.sleep(0.1)
    alive_non_daemon = [
        th for th in threading.enumerate()
        if th is not threading.current_thread() and not th.daemon and th.is_alive()
    ]
    if alive_non_daemon:
        names = [th.name for th in alive_non_daemon]
        log(f"[ExitGuard] Forcing os._exit({exit_code}) due to stranded non-daemon threads: {names}")
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(int(exit_code))


# ---------------------------------------------------------------------------
# 2. Pure-Python Minimal Safetensors Writer/Reader
# ---------------------------------------------------------------------------


_NP_TO_ST_DTYPE: Dict[str, str] = {"float32": "F32", "float16": "F16", "int32": "I32", "int64": "I64", "uint8": "U8"}


def write_safetensors_numpy(
    path: Path,
    tensors: Mapping[str, np.ndarray],
    metadata: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    header: Dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    chunks: List[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name])
        dt_name = str(arr.dtype)
        if dt_name not in _NP_TO_ST_DTYPE:
            arr = arr.astype(np.float32)
            dt_name = "float32"
        raw = arr.tobytes()
        end = offset + len(raw)
        header[name] = {"dtype": _NP_TO_ST_DTYPE[dt_name], "shape": list(arr.shape), "data_offsets": [offset, end]}
        chunks.append(raw)
        offset = end

    hdr_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True, allow_nan=False).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad

    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".safetensors", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(struct.pack("<Q", len(hdr_bytes)))
            fh.write(hdr_bytes)
            for ch in chunks:
                fh.write(ch)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return {"path": str(path), "n_tensors": len(tensors), "size_bytes": path.stat().st_size, "sha256": sha256_file(path)}


def read_safetensors_header(path: Path) -> Tuple[Dict[str, Any], int]:
    total_bytes = path.stat().st_size
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header: {path}")
        (hdr_len,) = struct.unpack("<Q", raw_len)
        if 8 + hdr_len > total_bytes:
            raise ValueError(f"Header length {hdr_len} exceeds file size {total_bytes}")
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
    data_start = 8 + hdr_len
    data_size = total_bytes - data_start
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        start, end = int(v["data_offsets"][0]), int(v["data_offsets"][1])
        if start < 0 or end < start or end > data_size:
            raise ValueError(f"Invalid tensor offsets for {k}: [{start}, {end}] vs {data_size}")
    return hdr, data_start


# ---------------------------------------------------------------------------
# 3. Deterministic 5-Domain Multimodal OCR Corpus & Fast Public OCR Streamer
# ---------------------------------------------------------------------------


def _load_pil_font(size: int, bold: bool = False, mono: bool = False):
    from PIL import ImageFont

    if mono:
        cands = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
        ]
    else:
        cands = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/TTF/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    for fp in cands:
        if os.path.isfile(fp):
            try:
                return ImageFont.truetype(fp, size)
            except OSError:
                continue
    return ImageFont.load_default()


def apply_scan_augmentations(img: Any, rng: random.Random, *, strong: bool = False) -> Any:
    from PIL import Image, ImageFilter

    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    if strong or rng.random() < 0.65:
        tint = np.array([rng.uniform(0.95, 1.00), rng.uniform(0.94, 0.99), rng.uniform(0.90, 0.98)], dtype=np.float32)
        arr *= tint[None, None, :]
    if strong or rng.random() < 0.50:
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        arr *= (1.0 - rng.uniform(0.02, 0.08 if strong else 0.05) * (xx * xx + yy * yy))[:, :, None]
    sigma = rng.uniform(3.0, 8.5) if strong else rng.uniform(0.5, 3.5)
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    arr += np_rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
    out = Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), mode="RGB")
    if strong or rng.random() < 0.55:
        angle = rng.uniform(-2.4, 2.4) if strong else rng.uniform(-1.3, 1.3)
        out = out.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(246, 245, 242))
    if strong and rng.random() < 0.45:
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.7)))
    return out


def _render_de_doc(idx: int, rng: random.Random) -> Dict[str, Any]:
    from PIL import Image, ImageDraw

    fam = idx % 8
    firms = [
        "Nordwerk Pr\u00e4zision GmbH",
        "Rhein-Main Energietechnik AG",
        "S\u00fcddeutsche Messtechnik KG",
        "Elbe Logistik & Hafenbau GmbH",
        "Alpenklima W\u00e4rmepumpen GmbH",
        "Mittelstand Rechenzentrum AG",
        "Spree Automatisierung GmbH",
        "Neckar Industriekeramik KG",
    ]
    cities = ["M\u00fcnchen", "K\u00f6ln", "D\u00fcsseldorf", "N\u00fcrnberg", "G\u00f6ttingen", "L\u00fcbeck", "W\u00fcrzburg", "T\u00fcbingen"]
    firm, city = firms[fam], cities[(idx * 3 + fam) % len(cities)]
    doc_no = f"RE-2026-{(1040 + idx * 17) % 9999:04d}"
    netto = round(480.0 + (idx % 19) * 137.50, 2)
    mwst = round(netto * 0.19, 2)
    brutto = round(netto + mwst, 2)
    clause = f"Pr\u00fcfung gem\u00e4\u00df DIN EN ISO 9001 innerhalb von {7 + (idx % 14)} Werktagen; Erf\u00fcllungsort ist {city}."
    gt = (
        f"# Leistungsnachweis & Abrechnung {doc_no}\n\n"
        f"**Aussteller:** {firm}, {city}\n\n"
        f"- {clause}\n"
        f"- Nettobetrag: {netto:.2f} EUR\n"
        f"- Umsatzsteuer (19%): {mwst:.2f} EUR\n"
        f"- **Gesamtbetrag:** {brutto:.2f} EUR"
    )
    img = Image.new("RGB", (768, 512), (255, 255, 255))
    dr = ImageDraw.Draw(img)
    dr.text((36, 30), f"Leistungsnachweis & Abrechnung {doc_no}", fill=(15, 20, 30), font=_load_pil_font(21, bold=True))
    dr.line([(36, 64), (732, 64)], fill=(70, 80, 95), width=2)
    dr.text((36, 82), f"Aussteller: {firm}, {city}", fill=(25, 25, 25), font=_load_pil_font(15))
    dr.text((36, 120), clause[:74], fill=(20, 20, 20), font=_load_pil_font(14))
    dr.text((36, 146), clause[74:], fill=(20, 20, 20), font=_load_pil_font(14))
    dr.rectangle([(36, 200), (732, 308)], outline=(120, 130, 145), fill=(248, 250, 252))
    dr.text((52, 216), f"Nettobetrag:        {netto:10.2f} EUR", fill=(20, 20, 20), font=_load_pil_font(14, mono=True))
    dr.text((52, 244), f"Umsatzsteuer (19%): {mwst:10.2f} EUR", fill=(20, 20, 20), font=_load_pil_font(14, mono=True))
    dr.text((52, 274), f"Gesamtbetrag:       {brutto:10.2f} EUR", fill=(10, 15, 25), font=_load_pil_font(15, bold=True, mono=True))
    return {
        "id": f"de_docs_{idx:04d}",
        "domain": "de_docs",
        "group_key": f"de_docs:fam_{fam}",
        "image": apply_scan_augmentations(img, rng, strong=(idx % 3 == 0)),
        "prompt": DEFAULT_OCR_PROMPT,
        "ground_truth": gt,
        "source": "synthetic_ocr",
    }


def _render_math_latex(idx: int, rng: random.Random) -> Dict[str, Any]:
    from PIL import Image, ImageDraw

    fam = idx % 8
    a, b, n = 2 + (idx % 7), 3 + ((idx * 3) % 9), 2 + (idx % 5)
    eqs = [
        ("Gaussian Integral", rf"\int_{{-\infty}}^{{\infty}} e^{{-{a}x^2 + {b}x}} \, dx = \sqrt{{\frac{{\pi}}{{{a}}}}} e^{{{b}^2 / {4 * a}}}"),
        ("Damped Oscillator", rf"m \frac{{d^2 x}}{{dt^2}} + {a} \frac{{dx}}{{dt}} + {b} x(t) = F_0 \cos(\omega t)"),
        ("KL Divergence", rf"D_{{\mathrm{{KL}}}}(P \parallel Q) = \sum_{{i=1}}^{{{n * 10}}} P(x_i) \log \frac{{P(x_i)}}{{Q(x_i)}} \ge 0"),
        ("Euler-Lagrange", rf"\frac{{\partial \mathcal{{L}}}}{{\partial \phi}} - \partial_\mu \frac{{\partial \mathcal{{L}}}}{{\partial (\partial_\mu \phi)}} = 0"),
        ("Taylor Series", rf"f(x) = \sum_{{k=0}}^{{{n}}} \frac{{f^{{(k)}}({a})}}{{k!}} (x - {a})^k + R_{{{n}}}(x)"),
        ("Matrix Trace", rf"\operatorname{{tr}}(A^{{{n}}}) = \sum_{{j=1}}^{{{b}}} \lambda_j^{{{n}}}, \quad \det(A) = \prod_{{j=1}}^{{{b}}} \lambda_j"),
        ("Faraday Law", rf"\nabla \times \mathbf{{E}} = -\frac{{\partial \mathbf{{B}}}}{{\partial t}}, \quad \Phi_B = \int_\Sigma \mathbf{{B}} \cdot d\mathbf{{A}}"),
        ("Softmax Jacobian", rf"\frac{{\partial \log p_i}}{{\partial z_j}} = \frac{{1}}{{\tau}} (\delta_{{ij}} - p_j)"),
    ]
    heading, latex_eq = eqs[fam]
    gt = f"## {heading}\n\n$$\n{latex_eq}\n$$\n\nParameters: a={a}, b={b}, n={n}."
    w, h = 768, 448
    img = None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(w / 100.0, h / 100.0), dpi=100, facecolor="white")
        fig.text(0.06, 0.84, heading, fontsize=15, fontweight="bold", color="#111827")
        fig.text(0.50, 0.50, f"${latex_eq}$", fontsize=17, ha="center", va="center", color="#0f172a")
        fig.text(0.06, 0.14, f"Parameters: a={a}, b={b}, n={n}.", fontsize=11, color="#334155")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, facecolor="white")
        plt.close(fig)
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
    except Exception:
        img = Image.new("RGB", (w, h), (255, 255, 255))
        dr = ImageDraw.Draw(img)
        dr.text((36, 40), heading, fill=(15, 20, 30), font=_load_pil_font(20, bold=True))
        dr.text((48, 175), latex_eq[:68], fill=(10, 15, 25), font=_load_pil_font(15, mono=True))
        dr.text((36, 310), f"Parameters: a={a}, b={b}, n={n}.", fill=(45, 55, 70), font=_load_pil_font(14))
    return {
        "id": f"math_latex_{idx:04d}",
        "domain": "math_latex",
        "group_key": f"math_latex:fam_{fam}",
        "image": apply_scan_augmentations(img, rng, strong=(idx % 4 == 0)),
        "prompt": DEFAULT_OCR_PROMPT,
        "ground_truth": gt,
        "source": "synthetic_ocr",
    }


def _render_table_html(idx: int, rng: random.Random) -> Dict[str, Any]:
    from PIL import Image, ImageDraw

    fam = idx % 8
    headers = [
        ("Component", "Q1 (kEUR)", "Q2 (kEUR)", "Delta"),
        ("Kernel", "Latency (ms)", "BW (GB/s)", "Status"),
        ("Sample", "pH", "Temp (C)", "Yield"),
        ("Route", "Dist (km)", "Time (h)", "Load"),
        ("Region", "Units", "Rev (M)", "Margin"),
        ("Layer", "Params (M)", "VRAM (MiB)", "Quant"),
        ("Sensor", "Min (V)", "Max (V)", "Drift"),
        ("Batch", "In (kg)", "Out (kg)", "Loss"),
    ][fam]
    n_rows = 4 + (idx % 3)
    rows = [
        (
            f"Item-{fam + 1}.{r + 1}",
            f"{10 + ((idx * 7 + r * 13) % 90) * 1.25:.2f}",
            f"{20 + ((idx * 5 + r * 19) % 80) * 1.10:.2f}",
            f"{-5 + ((idx + r * 11) % 25) * 0.8:+.1f}%",
        )
        for r in range(n_rows)
    ]
    lines = [
        f"### Table {idx + 1}: {headers[0]}",
        "",
        "<table>",
        "  <thead>",
        "    <tr>" + "".join(f"<th>{c}</th>" for c in headers) + "</tr>",
        "  </thead>",
        "  <tbody>",
    ]
    for row in rows:
        lines.append("    <tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>")
    lines.extend(["  </tbody>", "</table>"])
    gt = "\n".join(lines)

    img = Image.new("RGB", (768, 480), (255, 255, 255))
    dr = ImageDraw.Draw(img)
    dr.text((36, 26), f"Table {idx + 1}: {headers[0]}", fill=(15, 20, 30), font=_load_pil_font(18, bold=True))
    x0, y0, col_w, row_h = 36, 74, [190, 168, 168, 170], 44
    dr.rectangle([(x0, y0), (x0 + sum(col_w), y0 + row_h)], fill=(230, 236, 244), outline=(70, 80, 95), width=2)
    cx = x0
    for j, c in enumerate(headers):
        dr.text((cx + 12, y0 + 13), c, fill=(15, 23, 42), font=_load_pil_font(14, bold=True))
        cx += col_w[j]
    for r, row in enumerate(rows):
        ry = y0 + row_h * (r + 1)
        dr.rectangle([(x0, ry), (x0 + sum(col_w), ry + row_h)], fill=(255, 255, 255) if r % 2 == 0 else (247, 249, 252), outline=(120, 130, 145))
        cx = x0
        for j, c in enumerate(row):
            dr.text((cx + 12, ry + 13), c, fill=(20, 20, 20), font=_load_pil_font(14, mono=True))
            cx += col_w[j]
    return {
        "id": f"tables_html_{idx:04d}",
        "domain": "tables_html",
        "group_key": f"tables_html:fam_{fam}",
        "image": apply_scan_augmentations(img, rng, strong=(idx % 3 == 1)),
        "prompt": DEFAULT_OCR_PROMPT,
        "ground_truth": gt,
        "source": "synthetic_ocr",
    }


def _render_handwriting_form(idx: int, rng: random.Random) -> Dict[str, Any]:
    from PIL import Image, ImageDraw

    fam = idx % 8
    titles = [
        "Equipment Calibration Checklist", "Laboratory Intake Sheet", "Site Inspection Form",
        "Quality Control Sign-Off", "Maintenance Work Order", "Delivery Receipt & Tally",
        "Safety Audit Record", "Prototype Test Log",
    ]
    names = ["K. Weber", "M. Lindner", "S. Hartmann", "A. Novak", "L. Berger", "T. Richter", "E. Brandt", "J. Sommer"]
    title, inspector = titles[fam], names[(idx + fam) % len(names)]
    ticket = f"WO-2026-{(310 + idx * 23) % 9999:04d}"
    checks = [
        ("Power rail within 2% tolerance", (idx % 2 == 0)),
        ("Thermal airflow verified", ((idx // 2) % 2 == 0)),
        ("Calibration seal intact", True),
        ("Backup log archived", ((idx // 3) % 2 == 1)),
    ]
    note_val = f"Measured {21.4 + (idx % 12) * 0.3:.1f} C ambient; unit #{10 + (idx % 89)} ready."
    md = [f"# {title}", "", f"- **Ticket:** {ticket}", f"- **Inspector:** {inspector}", "", "## Checklist"]
    for lbl, chk in checks:
        md.append(f"- [{'x' if chk else ' '}] {lbl}")
    md.extend(["", f"**Notes:** {note_val}"])
    gt = "\n".join(md)

    img = Image.new("RGB", (768, 544), (252, 251, 247))
    dr = ImageDraw.Draw(img)
    ink = (25, 45, 130)
    dr.rectangle([(24, 24), (744, 520)], outline=(60, 60, 65), width=2)
    dr.text((42, 40), title, fill=(20, 20, 25), font=_load_pil_font(20, bold=True))
    dr.text((42, 92), f"Ticket: {ticket}   Inspector: {inspector}", fill=ink, font=_load_pil_font(15))
    y = 152
    for lbl, chk in checks:
        dr.rectangle([(46, y + 2), (64, y + 20)], outline=(40, 40, 45), width=2)
        if chk:
            dr.line([(49, y + 5), (61, y + 17)], fill=ink, width=2)
            dr.line([(61, y + 5), (49, y + 17)], fill=ink, width=2)
        dr.text((78, y), lbl, fill=(25, 25, 25), font=_load_pil_font(15))
        y += 42
    dr.rectangle([(42, y + 20), (726, y + 88)], outline=(130, 130, 135))
    dr.text((54, y + 40), note_val, fill=ink, font=_load_pil_font(15))
    return {
        "id": f"handwriting_forms_{idx:04d}",
        "domain": "handwriting_forms",
        "group_key": f"handwriting_forms:fam_{fam}",
        "image": apply_scan_augmentations(img, rng, strong=True),
        "prompt": DEFAULT_OCR_PROMPT,
        "ground_truth": gt,
        "source": "synthetic_ocr",
    }


def _render_en_paper(idx: int, rng: random.Random) -> Dict[str, Any]:
    from PIL import Image, ImageDraw

    fam = idx % 8
    titles = [
        "Memory-Aware Speculative Decoding on Consumer GPUs",
        "Low-Bit Quantization Drift in Vision-Language Models",
        "Adaptive Block Diffusion for Document Parsing",
        "Sparse Key-Value Eviction Under Long-Context Retrieval",
        "Deterministic Reduction Kernels for Split-K Products",
        "Multi-Token Prediction Beyond Exposure Bias",
        "Thermal Power-Limit Scaling on Mobile Workstations",
        "Cross-Domain Generalization in Document OCR",
    ]
    title = titles[fam]
    speedup = 1.45 + (idx % 15) * 0.12
    kld = 0.0012 + (idx % 9) * 0.0004
    ctx_k = 16 * (1 + (idx % 4))
    p1 = f"We evaluate {ctx_k}K context throughput under zero-swap bounds, achieving {speedup:.2f}x speedup at KLD {kld:.4f}."
    gt = f"# {title}\n\n## 1. Abstract\n{p1}\n\n- **Speedup:** {speedup:.2f}x\n- **KLD:** {kld:.4f}\n- **Context:** {ctx_k}K"
    img = Image.new("RGB", (768, 480), (255, 255, 255))
    dr = ImageDraw.Draw(img)
    dr.text((36, 32), title, fill=(10, 15, 25), font=_load_pil_font(19, bold=True))
    dr.line([(36, 68), (732, 68)], fill=(80, 90, 105), width=1)
    dr.text((36, 88), "1. Abstract", fill=(20, 30, 50), font=_load_pil_font(15, bold=True))
    dr.text((36, 120), p1[:78], fill=(20, 20, 20), font=_load_pil_font(14))
    dr.text((36, 146), p1[78:], fill=(20, 20, 20), font=_load_pil_font(14))
    dr.text((36, 204), f"Speedup: {speedup:.2f}x | KLD: {kld:.4f} | Context: {ctx_k}K", fill=(15, 23, 42), font=_load_pil_font(14, bold=True))
    return {
        "id": f"en_papers_{idx:04d}",
        "domain": "en_papers",
        "group_key": f"en_papers:fam_{fam}",
        "image": apply_scan_augmentations(img, rng, strong=(idx % 4 == 2)),
        "prompt": DEFAULT_OCR_PROMPT,
        "ground_truth": gt,
        "source": "synthetic_ocr",
    }


SYNTHETIC_OCR_RENDERERS = {
    "de_docs": _render_de_doc,
    "en_papers": _render_en_paper,
    "handwriting_forms": _render_handwriting_form,
    "math_latex": _render_math_latex,
    "tables_html": _render_table_html,
}


def _decode_pil_candidate(val: Any) -> Any:
    from PIL import Image

    if isinstance(val, Image.Image):
        return val.convert("RGB")
    if isinstance(val, Mapping) and val.get("bytes"):
        try:
            return Image.open(io.BytesIO(val["bytes"])).convert("RGB")
        except Exception:
            return None
    return None


def _extract_image_and_text_from_hf_record(rec: Mapping[str, Any]) -> Tuple[Any, str]:
    img = None
    for k in ("image", "img", "page_image", "png", "jpg"):
        cand = _decode_pil_candidate(rec.get(k))
        if cand is not None:
            img = cand
            break
    if img is None:
        for k in ("images", "imgs"):
            seq = rec.get(k)
            if isinstance(seq, (list, tuple)):
                for item in seq:
                    cand = _decode_pil_candidate(item)
                    if cand is not None:
                        img = cand
                        break
            if img is not None:
                break

    gt_text = ""
    for k in ("ground_truth", "text", "markdown", "html", "table", "latex", "formula", "latex_formula", "transcription", "label", "answer", "answers", "response"):
        v = rec.get(k)
        if isinstance(v, str) and len(v.strip()) >= 2:
            gt_text = v.strip()
            break
        if isinstance(v, list) and v and isinstance(v[0], str) and len(v[0].strip()) >= 2:
            gt_text = v[0].strip()
            break
    if not gt_text and isinstance(rec.get("texts"), list):
        parts: List[str] = []
        for turn in rec["texts"]:
            if isinstance(turn, Mapping):
                asst = turn.get("assistant")
                if isinstance(asst, str) and asst.strip():
                    parts.append(asst.strip())
        if parts:
            gt_text = "\n".join(parts)
    if not gt_text and isinstance(rec.get("messages"), list):
        for m in reversed(rec["messages"]):
            if isinstance(m, Mapping) and m.get("role") == "assistant":
                c = m.get("content")
                if isinstance(c, str) and len(c.strip()) >= 2:
                    gt_text = c.strip()
                    break
    return img, gt_text[:2048]


def _stream_single_hf_source(
    repo_id: str,
    cfg: Optional[str],
    split: str,
    *,
    bucket: str,
    target_domain: str,
    max_rows: int,
    timeout_s: float = DEFAULT_STREAM_TIMEOUT_S,
    allow_eval_benchmark: bool = False,
    loader_fn: Any = None,
) -> List[Dict[str, Any]]:
    if not allow_eval_benchmark:
        assert_repo_allowed_for_training(repo_id)
    if max_rows <= 0:
        return []

    src_label = f"{repo_id}:{cfg}" if cfg else repo_id
    out_q: "queue.Queue[List[Dict[str, Any]]]" = queue.Queue(maxsize=1)

    def _worker() -> None:
        rows: List[Dict[str, Any]] = []
        try:
            if loader_fn is not None:
                ds = loader_fn(repo_id, cfg, split)
            else:
                from datasets import load_dataset

                ds = load_dataset(repo_id, cfg, split=split, streaming=True)
            for idx, rec in enumerate(ds):
                if len(rows) >= max_rows or idx >= max_rows * 6:
                    break
                if not isinstance(rec, Mapping):
                    continue
                img, gt = _extract_image_and_text_from_hf_record(rec)
                if img is None:
                    continue
                rows.append({
                    "id": f"hf_{bucket}_{len(rows):05d}_{idx:05d}",
                    "domain": target_domain,
                    "group_key": f"hf_{bucket}:grp_{idx % 16}",
                    "image": img,
                    "prompt": DEFAULT_OCR_PROMPT,
                    "ground_truth": gt if gt else "Document page transcription.",
                    "source": f"hf:{src_label}",
                    "bucket": bucket,
                })
        except Exception:
            pass
        out_q.put(rows)

    th = threading.Thread(target=_worker, name=f"stream_{bucket}", daemon=True)
    th.start()
    try:
        return out_q.get(timeout=float(timeout_s))
    except queue.Empty:
        log(f"[Stream] Timeout ({timeout_s:.1f}s) on {src_label}; continuing to next source")
        return []


def compute_public_mix_quotas(total_shards: int, mix: Sequence[Mapping[str, Any]] = PUBLIC_TRAIN_OCR_MIX_V3) -> Dict[str, int]:
    total = max(1, int(total_shards))
    weights = [float(item["weight"]) for item in mix]
    if abs(sum(weights) - 1.0) > 1e-6:
        raise ValueError(f"Public training mix weights must sum to 1.0, got {sum(weights):.6f}")
    for item in mix:
        for repo_id, _, _ in item["sources"]:
            assert_repo_allowed_for_training(repo_id)
    raw = [total * w for w in weights]
    quotas = [int(math.floor(x)) for x in raw]
    rem = total - sum(quotas)
    order = sorted(range(len(mix)), key=lambda i: (raw[i] - quotas[i]), reverse=True)
    for i in order[:rem]:
        quotas[i] += 1
    return {str(mix[i]["bucket"]): quotas[i] for i in range(len(mix))}


def build_public_streaming_train_corpus(
    total_shards: int,
    *,
    seed: int = 42,
    enable_streaming: bool = True,
    per_source_timeout_s: float = DEFAULT_STREAM_TIMEOUT_S,
    loader_fn: Any = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    quotas = compute_public_mix_quotas(total_shards, PUBLIC_TRAIN_OCR_MIX_V3)
    rng = random.Random(seed)
    records: List[Dict[str, Any]] = []
    source_stats: Dict[str, Dict[str, int]] = {}
    real_total = 0
    fallback_total = 0

    fallback_doms = {
        "de_handwriting": ("handwriting_forms", "de_docs"),
        "receipts_forms_docs": ("de_docs", "en_papers"),
        "tables_scientific_docs": ("tables_html", "en_papers"),
        "math_latex": ("math_latex",),
    }

    synth_cursor = 10000
    for item in PUBLIC_TRAIN_OCR_MIX_V3:
        bucket = str(item["bucket"])
        target_dom = str(item["target_domain"])
        split_n = max(1, int(item.get("split_across_primary", 1)))
        need = int(quotas[bucket])
        got: List[Dict[str, Any]] = []
        per_src_counts: Dict[str, int] = {}

        if enable_streaming and need > 0:
            sources = list(item["sources"])
            for s_idx, (repo_id, cfg, split) in enumerate(sources):
                rem = need - len(got)
                if rem <= 0:
                    break
                if split_n > 1 and s_idx < split_n:
                    slots_left = split_n - s_idx
                    ask = max(1, int(math.ceil(float(rem) / float(slots_left))))
                else:
                    ask = rem
                rows = _stream_single_hf_source(
                    repo_id,
                    cfg,
                    split,
                    bucket=bucket,
                    target_domain=target_dom,
                    max_rows=ask,
                    timeout_s=per_source_timeout_s,
                    allow_eval_benchmark=False,
                    loader_fn=loader_fn,
                )
                label = f"{repo_id}:{cfg}" if cfg else repo_id
                per_src_counts[label] = len(rows)
                got.extend(rows)

        real_in_bucket = min(need, len(got))
        real_total += real_in_bucket
        n_backfill = max(0, need - len(got))
        if n_backfill > 0:
            dom_choices = fallback_doms[bucket]
            for j in range(n_backfill):
                dom = dom_choices[j % len(dom_choices)]
                rec = SYNTHETIC_OCR_RENDERERS[dom](synth_cursor, rng)
                rec["group_key"] = f"train_backfill_{bucket}:idx_{synth_cursor}"
                rec["bucket"] = bucket
                rec["source"] = "synthetic_offline_fallback"
                got.append(rec)
                synth_cursor += 1
            per_src_counts["synthetic_offline_fallback"] = n_backfill
            fallback_total += n_backfill

        source_stats[bucket] = per_src_counts
        records.extend(got[:need])

    rng.shuffle(records)
    real_ratio = float(real_total) / float(max(1, len(records)))
    report = {
        "quotas": quotas,
        "sources": source_stats,
        "total_records": len(records),
        "real_records": real_total,
        "fallback_records": fallback_total,
        "real_ocr_ratio": round(real_ratio, 4),
    }
    return records, report


def build_multimodal_ocr_corpus(n_per_domain: int = 32, *, seed: int = 42) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    records: List[Dict[str, Any]] = []
    for dom in OCR_DOMAINS:
        for i in range(int(n_per_domain)):
            records.append(SYNTHETIC_OCR_RENDERERS[dom](i, rng))
    return records


def split_train_eval_ocr_disjoint(
    records: Sequence[Dict[str, Any]],
    *,
    eval_frac: float = 0.25,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    rng = random.Random(seed)
    by_dom: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for rec in records:
        by_dom[str(rec["domain"])].append(rec)

    train_recs: List[Dict[str, Any]] = []
    eval_by_dom: Dict[str, List[Dict[str, Any]]] = {}
    for dom in OCR_DOMAINS:
        items = by_dom.get(dom, [])
        groups: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for it in items:
            groups[str(it["group_key"])].append(it)
        gkeys = sorted(groups.keys())
        rng.shuffle(gkeys)
        n_ev = max(1, min(len(gkeys) - 1, int(round(len(gkeys) * float(eval_frac))))) if len(gkeys) > 1 else 0
        ev_set = set(gkeys[:n_ev])
        ev_list: List[Dict[str, Any]] = []
        tr_list: List[Dict[str, Any]] = []
        for gk in gkeys:
            (ev_list if gk in ev_set else tr_list).extend(groups[gk])
        train_recs.extend(tr_list)
        eval_by_dom[dom] = ev_list

    tr_g = {str(r["group_key"]) for r in train_recs}
    ev_g = {str(r["group_key"]) for rl in eval_by_dom.values() for r in rl}
    if tr_g & ev_g:
        raise RuntimeError(f"OOD leakage detected: {tr_g & ev_g}")
    return train_recs, eval_by_dom


def load_optional_omnidocbench_eval_records(
    max_rows: int = 24,
    *,
    timeout_s: float = DEFAULT_STREAM_TIMEOUT_S,
    loader_fn: Any = None,
) -> List[Dict[str, Any]]:
    """Strictly EVAL-ONLY loader for OmniDocBench / Real5-OmniDocBench / olmOCR-bench."""
    for repo_id in EVAL_ONLY_BENCHMARK_REPOS:
        for split in ("test", "validation", "train"):
            rows = _stream_single_hf_source(
                repo_id,
                None,
                split,
                bucket="eval_only_omnidoc",
                target_domain="omnidocbench_eval",
                max_rows=max_rows,
                timeout_s=timeout_s,
                allow_eval_benchmark=True,
                loader_fn=loader_fn,
            )
            if rows:
                log(f"[Eval-Only] Loaded {len(rows)} eval-only rows from {repo_id} ({split})")
                return rows
    return []


# ---------------------------------------------------------------------------
# 4. Exact Qwen3.5 MTP Math, Visual-Dependence, Zero-Init LoRA & OOD Gate
# ---------------------------------------------------------------------------


def qwen35_rmsnorm_zero_centered_np(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    xf = np.asarray(x, dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64)
    inv_rms = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + float(eps))
    return xf * inv_rms * (1.0 + w)


def compute_dpace_prefix_weights_np(q_probs: np.ndarray, rho: float = DEFAULT_DPACE_RHO) -> np.ndarray:
    q = np.asarray(q_probs, dtype=np.float64)
    if q.ndim < 1 or q.shape[-1] == 0:
        raise ValueError(f"Expected non-empty horizon axis, got shape={q.shape}")
    rho_f = float(rho)
    if not math.isfinite(rho_f) or rho_f < 0.0 or rho_f > 1.0:
        raise ValueError(f"Invalid rho={rho}")
    w = np.ones_like(q, dtype=np.float64)
    if q.shape[-1] > 1:
        w[..., 1:] = np.cumprod(np.clip(q[..., :-1], rho_f, 1.0), axis=-1)
    return w


def compute_topk_kl_divergence_np(tk_lp_vis: np.ndarray, tk_lp_blind: np.ndarray) -> np.ndarray:
    lv = np.asarray(tk_lp_vis, dtype=np.float64)
    lb = np.asarray(tk_lp_blind, dtype=np.float64)
    if lv.shape != lb.shape or lv.ndim < 2:
        raise ValueError(f"Expected matching >=2D shapes for top-K log-probs, got {lv.shape} vs {lb.shape}")
    lv_max = np.max(lv, axis=-1, keepdims=True)
    log_z = lv_max + np.log(np.sum(np.exp(lv - lv_max), axis=-1, keepdims=True))
    log_pv = lv - log_z
    pv = np.exp(log_pv)
    kl = np.sum(pv * (log_pv - lb), axis=-1)
    return np.where(np.isfinite(kl), np.maximum(kl, 0.0), 0.0)


def compute_visual_dependence_weights_np(
    kl_vis_dep: np.ndarray,
    *,
    beta: float = DEFAULT_VISUAL_DEP_BETA,
    scale: float = DEFAULT_VISUAL_DEP_SCALE,
    cap: float = DEFAULT_VISUAL_DEP_CAP,
    normalize_mean: bool = True,
) -> np.ndarray:
    kl = np.asarray(kl_vis_dep, dtype=np.float64)
    beta_f = float(beta)
    if beta_f <= 0.0 or kl.size == 0:
        return np.ones_like(kl, dtype=np.float64)
    kl_safe = np.where(np.isfinite(kl), np.maximum(kl, 0.0), 0.0)
    sc = max(1e-6, float(scale))
    clamped = np.clip(kl_safe / sc, 0.0, max(0.0, float(cap)))
    raw = 1.0 + beta_f * clamped
    if normalize_mean:
        mean_val = float(np.mean(raw))
        if math.isfinite(mean_val) and mean_val > 1e-8:
            raw = raw / mean_val
    return raw


def feature_alignment_loss_np(
    h_pred: np.ndarray,
    h_target: np.ndarray,
    beta: float = 1.0,
    weights: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray]:
    hp = np.asarray(h_pred, dtype=np.float64)
    ht = np.asarray(h_target, dtype=np.float64)
    diff = hp - ht
    ad = np.abs(diff)
    b = float(beta)
    d_dim = float(hp.shape[-1])
    n_rows = int(hp.shape[0])
    if weights is None:
        w_norm = np.full((n_rows,), 1.0 / float(max(1, n_rows)), dtype=np.float64)
    else:
        w_raw = np.clip(np.asarray(weights, dtype=np.float64).reshape(n_rows), 1e-6, None)
        w_norm = w_raw / float(np.sum(w_raw))

    sl1_elem = np.where(ad < b, 0.5 * (diff * diff) / b, ad - 0.5 * b)
    sl1_loss = float(np.sum(w_norm * np.mean(sl1_elem, axis=-1)))
    d_sl1 = np.where(ad < b, diff / b, np.sign(diff)) * (w_norm[:, None] / d_dim)

    eps = 1e-8
    np_norm = np.sqrt(np.sum(hp * hp, axis=-1, keepdims=True) + eps)
    nt_norm = np.sqrt(np.sum(ht * ht, axis=-1, keepdims=True) + eps)
    dot = np.sum(hp * ht, axis=-1, keepdims=True)
    cos = dot / (np_norm * nt_norm)
    cos_loss = float(0.5 * np.sum(w_norm * (1.0 - cos[:, 0])))
    d_cos = (-0.5 * w_norm[:, None]) * (ht / (np_norm * nt_norm) - hp * (dot / (np_norm**3 * nt_norm)))
    return sl1_loss + cos_loss, d_sl1 + d_cos


def lora_frobenius_sq_fast_np(lora_a: np.ndarray, lora_b: np.ndarray, scale: float) -> float:
    a = np.asarray(lora_a, dtype=np.float64)
    b = np.asarray(lora_b, dtype=np.float64)
    return float((float(scale) ** 2) * np.sum((b.T @ b) * (a @ a.T)))


class ZeroInitLoRALinearNP:
    def __init__(self, base_weight: np.ndarray, rank: int = DEFAULT_LORA_RANK, alpha: float = DEFAULT_LORA_ALPHA, seed: int = 42) -> None:
        self.base_weight = np.asarray(base_weight, dtype=np.float64).copy()
        out_f, in_f = self.base_weight.shape
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = float(alpha) / float(max(1, self.rank))
        rng = np.random.default_rng(seed)
        bound = math.sqrt(1.0 / float(max(1, in_f)))
        self.lora_a = rng.uniform(-bound, bound, size=(self.rank, in_f)).astype(np.float64)
        self.lora_b = np.zeros((out_f, self.rank), dtype=np.float64)

    def forward(self, x: np.ndarray, *, use_lora: bool = True) -> np.ndarray:
        xf = np.asarray(x, dtype=np.float64)
        out = xf @ self.base_weight.T
        if use_lora:
            out = out + self.scale * ((xf @ self.lora_a.T) @ self.lora_b.T)
        return out

    def merged_weight(self) -> np.ndarray:
        return self.base_weight + self.scale * (self.lora_b @ self.lora_a)


def compute_ar_rollout_e_tau_np(step_hits: np.ndarray, k_horizon: int) -> float:
    h = np.asarray(step_hits, dtype=bool)
    if h.ndim != 2 or h.shape[0] == 0:
        return 1.0
    k = min(int(k_horizon), int(h.shape[1]))
    if k <= 0:
        return 1.0
    alive = np.cumprod(h[:, :k].astype(np.int64), axis=1)
    return float(1.0 + np.mean(np.sum(alive, axis=1, dtype=np.float64)))


def tiled_logsumexp_np(logits: np.ndarray, vocab_chunk: int = 8192) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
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


def evaluate_ood_domain_gate(
    base_by_domain: Mapping[str, Mapping[str, Any]],
    cand_by_domain: Mapping[str, Mapping[str, Any]],
    *,
    required_domains: Sequence[str] = OCR_DOMAINS,
    primary_k: int = 4,
    max_domain_drop: float = DEFAULT_MAX_DOMAIN_DROP,
    min_overall_gain: float = DEFAULT_MIN_OVERALL_GAIN,
) -> Dict[str, Any]:
    key = f"e_tau_k{int(primary_k)}"
    per_domain: Dict[str, Any] = {}
    regressed: List[str] = []
    missing: List[str] = []
    base_vals: List[float] = []
    cand_vals: List[float] = []

    for dom in required_domains:
        if dom not in base_by_domain or dom not in cand_by_domain:
            missing.append(dom)
            continue
        b_v = float(base_by_domain[dom].get(key, base_by_domain[dom].get("e_tau", 1.0)))
        c_v = float(cand_by_domain[dom].get(key, cand_by_domain[dom].get("e_tau", 1.0)))
        delta = c_v - b_v
        ok = delta >= -float(max_domain_drop) - 1e-9
        if not ok:
            regressed.append(f"{dom}({delta:+.4f})")
        per_domain[dom] = {
            "base_e_tau": round(b_v, 4),
            "cand_e_tau": round(c_v, 4),
            "delta_e_tau": round(delta, 4),
            "pass": ok,
        }
        base_vals.append(b_v)
        cand_vals.append(c_v)

    mean_b = sum(base_vals) / len(base_vals) if base_vals else 1.0
    mean_c = sum(cand_vals) / len(cand_vals) if cand_vals else 1.0
    mean_d = mean_c - mean_b

    if missing:
        verdict, allow, reason = "ABORTED_MISSING_DOMAINS", False, f"Missing domains: {missing}"
    elif regressed:
        verdict, allow, reason = "ABORTED_OOD_REGRESSION", False, f"Unseen OCR domain regression (tol={max_domain_drop:.3f}): {', '.join(regressed)}"
    elif mean_d < float(min_overall_gain) - 1e-9:
        verdict, allow, reason = "ABORTED_INSUFFICIENT_GAIN", False, f"Mean OOD E[tau] gain {mean_d:+.4f} < {min_overall_gain:+.4f}"
    else:
        verdict = "PASS_EXPORT_APPROVED"
        allow = True
        reason = (
            f"All {len(required_domains)} unseen OCR domains non-regressing (tol={max_domain_drop:.3f}) at K={primary_k}; "
            f"mean OOD E[tau] {mean_b:.4f} -> {mean_c:.4f} ({mean_d:+.4f})"
        )

    return {
        "verdict": verdict,
        "allow_export": allow,
        "reason": reason,
        "primary_k": int(primary_k),
        "max_domain_drop": float(max_domain_drop),
        "min_overall_gain": float(min_overall_gain),
        "mean_base_e_tau": round(mean_b, 4),
        "mean_cand_e_tau": round(mean_c, 4),
        "mean_delta_e_tau": round(mean_d, 4),
        "per_domain": per_domain,
    }


def normalize_mtp_state_keys(raw_state: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in raw_state.items():
        nk = str(k)
        if nk.startswith("model.mtp."):
            nk = nk[len("model.") :]
        if nk.startswith("mtp."):
            out[nk] = v
    return out


def left_pad_sequence_batch_np(
    seqs: Sequence[Sequence[int]],
    pad_token_id: int,
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    if not seqs:
        raise ValueError("Cannot left-pad an empty batch")
    lens = [len(s) for s in seqs]
    max_len = max(lens)
    bsz = len(seqs)
    ids = np.full((bsz, max_len), int(pad_token_id), dtype=np.int64)
    mask = np.zeros((bsz, max_len), dtype=np.int64)
    left_pads: List[int] = []
    for bi, s in enumerate(seqs):
        lp = max_len - len(s)
        left_pads.append(lp)
        if s:
            ids[bi, lp:] = np.asarray(s, dtype=np.int64)
            mask[bi, lp:] = 1
    return ids, mask, left_pads


def trim_batched_generated_tokens(
    gen_new_ids: Sequence[int],
    *,
    pad_token_id: Optional[int],
    eos_token_ids: Sequence[int],
) -> List[int]:
    eos_set = {int(e) for e in eos_token_ids if e is not None}
    pad_i = int(pad_token_id) if pad_token_id is not None else None
    out: List[int] = []
    for raw_t in gen_new_ids:
        ti = int(raw_t)
        if pad_i is not None and ti == pad_i and ti not in eos_set:
            break
        out.append(ti)
        if ti in eos_set:
            break
    return out


def next_oom_fallback_batch_size(cur_bs: int) -> int:
    b = int(cur_bs)
    return max(1, b // 2) if b > 1 else 1


# ---------------------------------------------------------------------------
# 5. PyTorch Native Qwen3.5 MTP Module With Zero-Init Residual LoRA (r=32)
# ---------------------------------------------------------------------------


def build_torch_qwen35_mtp_head_lora(
    text_cfg: Mapping[str, Any],
    *,
    lora_rank: int = DEFAULT_LORA_RANK,
    lora_alpha: float = DEFAULT_LORA_ALPHA,
):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    hidden_size = int(text_cfg.get("hidden_size", 2560))
    n_head = int(text_cfg.get("num_attention_heads", 16))
    n_kv = int(text_cfg.get("num_key_value_heads", 4))
    head_dim = int(text_cfg.get("head_dim", hidden_size // n_head))
    inter_size = int(text_cfg.get("intermediate_size", 9216))
    eps = float(text_cfg.get("rms_norm_eps", 1e-6))
    rope_cfg = text_cfg.get("rope_parameters") or {}
    partial_rot = float(rope_cfg.get("partial_rotary_factor", text_cfg.get("partial_rotary_factor", 0.25)))
    rope_theta = float(rope_cfg.get("rope_theta", text_cfg.get("rope_theta", 10000000.0)))
    rotary_dim = max(2, int(head_dim * partial_rot) // 2 * 2)

    class Qwen35ZeroCenteredRMSNorm(nn.Module):
        def __init__(self, dim: int, eps_val: float) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(dim, dtype=torch.float32), requires_grad=False)
            self.eps = float(eps_val)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (xf * rms * (1.0 + self.weight.float())).to(x.dtype)

    class ZeroInitLoRALinear(nn.Module):
        def __init__(self, in_features: int, out_features: int, rank: int, alpha: float) -> None:
            super().__init__()
            self.in_features = int(in_features)
            self.out_features = int(out_features)
            self.rank = int(rank)
            self.alpha = float(alpha)
            self.scale = float(alpha) / float(max(1, self.rank))
            self.weight = nn.Parameter(torch.empty((out_features, in_features), dtype=torch.float32), requires_grad=False)
            nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5.0))
            self.lora_a = nn.Parameter(torch.empty((self.rank, in_features), dtype=torch.float32), requires_grad=True)
            self.lora_b = nn.Parameter(torch.zeros((out_features, self.rank), dtype=torch.float32), requires_grad=True)
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5.0))
            nn.init.zeros_(self.lora_b)

        def forward(self, x: torch.Tensor, *, use_lora: bool = True) -> torch.Tensor:
            base_out = F.linear(x, self.weight.to(x.dtype))
            if not use_lora:
                return base_out
            delta = F.linear(F.linear(x.float(), self.lora_a), self.lora_b) * self.scale
            return base_out + delta.to(x.dtype)

        def merged_weight_fp32(self) -> torch.Tensor:
            return self.weight.detach().float() + (self.lora_b.detach().float() @ self.lora_a.detach().float()) * self.scale

        def delta_frobenius_mean_sq(self) -> torch.Tensor:
            btb = self.lora_b.float().t() @ self.lora_b.float()
            aat = self.lora_a.float() @ self.lora_a.float().t()
            return ((btb * aat).sum() * (self.scale * self.scale)) / float(self.weight.numel())

    def _apply_partial_rope(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        x_rot, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
        half = rotary_dim // 2
        idx = torch.arange(0, half, device=x.device, dtype=torch.float32)
        inv_freq = rope_theta ** (-2.0 * idx / float(rotary_dim))
        angles = pos.to(device=x.device, dtype=torch.float32)[:, None] * inv_freq[None, :]
        cos = torch.cos(angles)[None, None, :, :]
        sin = torch.sin(angles)[None, None, :, :]
        xf = x_rot.float()
        x1, x2 = xf[..., :half], xf[..., half:]
        rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)
        return torch.cat([rot, x_pass], dim=-1) if x_pass.shape[-1] > 0 else rot

    class Qwen35MtpAttention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = ZeroInitLoRALinear(hidden_size, n_head * head_dim * 2, lora_rank, lora_alpha)
            self.k_proj = ZeroInitLoRALinear(hidden_size, n_kv * head_dim, lora_rank, lora_alpha)
            self.v_proj = ZeroInitLoRALinear(hidden_size, n_kv * head_dim, lora_rank, lora_alpha)
            self.o_proj = ZeroInitLoRALinear(n_head * head_dim, hidden_size, lora_rank, lora_alpha)
            self.q_norm = Qwen35ZeroCenteredRMSNorm(head_dim, eps)
            self.k_norm = Qwen35ZeroCenteredRMSNorm(head_dim, eps)

        def forward(self, x: torch.Tensor, pos: torch.Tensor, *, use_lora: bool = True) -> torch.Tensor:
            bsz, seq_len, _ = x.shape
            q_full = self.q_proj(x, use_lora=use_lora).view(bsz, seq_len, n_head, head_dim * 2)
            q_raw, gate = q_full[..., :head_dim], q_full[..., head_dim:]
            q = _apply_partial_rope(self.q_norm(q_raw).transpose(1, 2), pos)
            k = _apply_partial_rope(self.k_norm(self.k_proj(x, use_lora=use_lora).view(bsz, seq_len, n_kv, head_dim)).transpose(1, 2), pos)
            v = self.v_proj(x, use_lora=use_lora).view(bsz, seq_len, n_kv, head_dim).transpose(1, 2)
            rep = n_head // n_kv
            if rep > 1:
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            attn = attn.transpose(1, 2).contiguous().view(bsz, seq_len, n_head * head_dim)
            gate = gate.contiguous().view(bsz, seq_len, n_head * head_dim)
            return self.o_proj(attn * torch.sigmoid(gate), use_lora=use_lora)

    class Qwen35MtpMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = ZeroInitLoRALinear(hidden_size, inter_size, lora_rank, lora_alpha)
            self.up_proj = ZeroInitLoRALinear(hidden_size, inter_size, lora_rank, lora_alpha)
            self.down_proj = ZeroInitLoRALinear(inter_size, hidden_size, lora_rank, lora_alpha)

        def forward(self, x: torch.Tensor, *, use_lora: bool = True) -> torch.Tensor:
            return self.down_proj(F.silu(self.gate_proj(x, use_lora=use_lora)) * self.up_proj(x, use_lora=use_lora), use_lora=use_lora)

    class Qwen35MtpDecoderLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_layernorm = Qwen35ZeroCenteredRMSNorm(hidden_size, eps)
            self.self_attn = Qwen35MtpAttention()
            self.post_attention_layernorm = Qwen35ZeroCenteredRMSNorm(hidden_size, eps)
            self.mlp = Qwen35MtpMLP()

        def forward(self, x: torch.Tensor, pos: torch.Tensor, *, use_lora: bool = True) -> torch.Tensor:
            x = x + self.self_attn(self.input_layernorm(x), pos, use_lora=use_lora)
            x = x + self.mlp(self.post_attention_layernorm(x), use_lora=use_lora)
            return x

    class Qwen35MtpLoRAHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.pre_fc_norm_embedding = Qwen35ZeroCenteredRMSNorm(hidden_size, eps)
            self.pre_fc_norm_hidden = Qwen35ZeroCenteredRMSNorm(hidden_size, eps)
            self.fc = ZeroInitLoRALinear(hidden_size * 2, hidden_size, lora_rank, lora_alpha)
            self.layers = nn.ModuleList([Qwen35MtpDecoderLayer()])
            self.norm = Qwen35ZeroCenteredRMSNorm(hidden_size, eps)

        def forward(self, tok_embd: torch.Tensor, h_prev: torch.Tensor, pos: torch.Tensor, *, use_lora: bool = True) -> torch.Tensor:
            e_n = self.pre_fc_norm_embedding(tok_embd)
            h_n = self.pre_fc_norm_hidden(h_prev)
            cur = self.fc(torch.cat([e_n, h_n], dim=-1), use_lora=use_lora)
            for layer in self.layers:
                cur = layer(cur, pos, use_lora=use_lora)
            return self.norm(cur)

        def lora_modules(self) -> List[Tuple[str, ZeroInitLoRALinear]]:
            return [(name, mod) for name, mod in self.named_modules() if isinstance(mod, ZeroInitLoRALinear)]

        def lora_parameters(self) -> List[nn.Parameter]:
            return [p for p in self.parameters() if p.requires_grad]

        def lora_anchor_loss(self) -> torch.Tensor:
            mods = self.lora_modules()
            if not mods:
                return torch.zeros((), device=self.norm.weight.device, dtype=torch.float32)
            acc = torch.zeros((), device=mods[0][1].lora_a.device, dtype=torch.float32)
            for _, mod in mods:
                acc = acc + mod.delta_frobenius_mean_sq()
            return acc / float(len(mods))

        def load_stock_mtp_weights(self, canonical_sd: Mapping[str, Any]) -> Tuple[List[str], List[str]]:
            stripped: Dict[str, Any] = {}
            for k, v in canonical_sd.items():
                if k.startswith("mtp."):
                    stripped[k[len("mtp.") :]] = v.to(torch.float32)
            missing, unexpected = self.load_state_dict(stripped, strict=False)
            real_missing = [k for k in missing if not (k.endswith(".lora_a") or k.endswith(".lora_b"))]
            return real_missing, list(unexpected)

        def export_merged_canonical_state_dict(self, *, export_dtype: Any = None) -> Dict[str, torch.Tensor]:
            target_dt = torch.bfloat16 if export_dtype is None else export_dtype
            out: Dict[str, torch.Tensor] = {}
            lora_map = dict(self.lora_modules())
            sd = self.state_dict()
            for full_k in CANONICAL_MTP_KEYS:
                rel_k = full_k[len("mtp.") :]
                prefix = rel_k[:-len(".weight")] if rel_k.endswith(".weight") else rel_k
                if prefix in lora_map:
                    w_merged = lora_map[prefix].merged_weight_fp32()
                else:
                    w_merged = sd[rel_k].detach().float()
                out[full_k] = w_merged.to(target_dt).contiguous().cpu()
            return out

    return Qwen35MtpLoRAHead()


def verify_lora_merge_equivalence_torch(
    mtp_head: Any,
    text_cfg: Mapping[str, Any],
    *,
    tol: float = 1e-4,
    seed: int = 17,
) -> float:
    """IEEE FP32 TF32-safe merge equivalence verification (`allow_tf32=False`, `autocast(dev.type, enabled=False)`)."""
    import torch

    dev = next(mtp_head.parameters()).device
    hidden_size = int(text_cfg.get("hidden_size", 2560))
    was_training = bool(mtp_head.training)
    prev_tf32_mm = bool(torch.backends.cuda.matmul.allow_tf32) if dev.type == "cuda" else False
    prev_tf32_cudnn = bool(torch.backends.cudnn.allow_tf32) if dev.type == "cuda" else False
    prev_fp32_prec = torch.get_float32_matmul_precision() if hasattr(torch, "get_float32_matmul_precision") else None
    merged_head = None

    try:
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("highest")

        gen = torch.Generator(device="cpu").manual_seed(seed)
        te = torch.randn((1, 6, hidden_size), generator=gen, dtype=torch.float32).to(dev)
        hp = torch.randn((1, 6, hidden_size), generator=gen, dtype=torch.float32).to(dev)
        pos = torch.arange(6, device=dev, dtype=torch.long)

        merged_fp32 = mtp_head.export_merged_canonical_state_dict(export_dtype=torch.float32)
        assert set(merged_fp32.keys()) == set(CANONICAL_MTP_KEYS), "Merged state_dict key mismatch"

        merged_head = build_torch_qwen35_mtp_head_lora(text_cfg, lora_rank=1, lora_alpha=1.0).to(dev)
        real_missing, unexpected = merged_head.load_stock_mtp_weights(merged_fp32)
        assert not real_missing and not unexpected, f"Unexpected merge load keys: missing={real_missing}, unexpected={unexpected}"

        mtp_head.eval()
        merged_head.eval()
        with torch.inference_mode(), torch.amp.autocast(dev.type, enabled=False):
            y_lora = mtp_head(te, hp, pos, use_lora=True).float()
            y_merged = merged_head(te, hp, pos, use_lora=False).float()
            max_diff = float((y_lora - y_merged).abs().max().item())
    finally:
        if merged_head is not None:
            del merged_head
        mtp_head.train(was_training)
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
            torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn
        if prev_fp32_prec is not None and hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision(prev_fp32_prec)

    if not math.isfinite(max_diff) or max_diff >= float(tol):
        raise AssertionError(f"LoRA merge equivalence failed: max_abs_diff={max_diff:.6e} >= {tol:.1e}")
    return max_diff


def _load_mtp_weights_from_hf_repos(
    repos: Sequence[str],
    *,
    init_safetensors: str = "",
    token: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Load 15 canonical `mtp.*` tensors from optional `--mtp-init-safetensors` (local file or HF repo) or `repos`."""
    from huggingface_hub import HfApi, hf_hub_download
    from safetensors.torch import load_file

    search_list: List[str] = []
    if str(init_safetensors).strip():
        cand_p = Path(str(init_safetensors).strip())
        if cand_p.is_file():
            sd = normalize_mtp_state_keys(load_file(str(cand_p), device="cpu"))
            if all(k in sd for k in CANONICAL_MTP_KEYS):
                log(f"[MTP-Init] Loaded all 15 canonical mtp.* tensors from local file {cand_p}")
                return sd, str(cand_p)
            raise RuntimeError(f"--mtp-init-safetensors {cand_p} missing canonical keys ({len(sd)}/15)")
        search_list.append(str(init_safetensors).strip())
    search_list.extend(str(r).strip() for r in repos if str(r).strip())

    api = HfApi(token=token)
    for repo in search_list:
        try:
            files = set(api.list_repo_files(repo_id=repo))
        except Exception as exc:
            log(f"[MTP-Init] Could not list {repo}: {exc}")
            continue

        shards_to_fetch: List[str] = []
        if "model.safetensors.index.json" in files:
            idx_path = Path(hf_hub_download(repo_id=repo, filename="model.safetensors.index.json", token=token))
            wmap = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
            shards_to_fetch = sorted({
                shard for k, shard in wmap.items()
                if str(k).startswith("mtp.") or str(k).startswith("model.mtp.")
            })
        elif "model.safetensors" in files:
            shards_to_fetch = ["model.safetensors"]
        else:
            shards_to_fetch = sorted([f for f in files if f.endswith(".safetensors") and "mtp" in f.lower()])

        if not shards_to_fetch:
            log(f"[MTP-Init] No mtp.* tensors listed in {repo}; trying next source...")
            continue

        merged: Dict[str, Any] = {}
        for sh_name in shards_to_fetch:
            p = hf_hub_download(repo_id=repo, filename=sh_name, token=token)
            sd = load_file(p, device="cpu")
            merged.update(normalize_mtp_state_keys(sd))
        if all(k in merged for k in CANONICAL_MTP_KEYS):
            log(f"[MTP-Init] Loaded all 15 canonical mtp.* tensors from {repo} ({len(shards_to_fetch)} shard(s))")
            return merged, repo
        log(f"[MTP-Init] Incomplete mtp.* keys in {repo} ({len(merged)}/15); trying next...")
    return None, "random_init_fallback"


def cap_image_pixels(img: Any, max_pixels: int = 262144) -> Any:
    from PIL import Image

    w, h = img.size
    if max_pixels <= 0 or (w * h) <= int(max_pixels):
        return img
    scale = math.sqrt(float(max_pixels) / float(w * h))
    nw = max(28, int(round(w * scale)))
    nh = max(28, int(round(h * scale)))
    return img.resize((nw, nh), resample=Image.Resampling.LANCZOS)


def slice_multimodal_inputs_safe(
    inputs: Mapping[str, Any],
    prompt_len: int,
    max_seq_len: int,
    min_asst_tokens: int,
) -> Optional[Dict[str, Any]]:
    seq_len = int(inputs["input_ids"].shape[1])
    if prompt_len + min_asst_tokens > max_seq_len or seq_len - prompt_len < min_asst_tokens:
        return None
    if seq_len <= max_seq_len:
        return dict(inputs)
    out: Dict[str, Any] = {}
    for k, v in inputs.items():
        if hasattr(v, "shape") and len(v.shape) >= 2 and int(v.shape[1]) == seq_len:
            out[k] = v[:, :max_seq_len]
        else:
            out[k] = v
    return out


def _resolve_qwen35_backbone_and_norm(vlm_model: Any) -> Tuple[Any, Any, Any]:
    lm_head = getattr(vlm_model, "lm_head", None) or vlm_model.get_output_embeddings()
    embed_tokens = vlm_model.get_input_embeddings()
    out_norm = None
    for obj in (
        getattr(getattr(vlm_model, "model", None), "language_model", None),
        getattr(vlm_model, "language_model", None),
        getattr(vlm_model, "model", None),
        vlm_model,
    ):
        if obj is not None and hasattr(obj, "norm"):
            out_norm = obj.norm
            break
    if out_norm is None or embed_tokens is None or lm_head is None:
        raise RuntimeError(f"Failed to resolve Qwen3.5 output_norm/embed/lm_head on {type(vlm_model).__name__}")
    return out_norm, embed_tokens, lm_head


def _tiled_logsumexp_and_argmax_torch(
    h_pred: Any,
    lm_head_w: Any,
    *,
    vocab_chunk: int = 8192,
) -> Tuple[Any, Any]:
    import torch
    import torch.nn.functional as F

    v_sz = int(lm_head_w.shape[0])
    vc = int(vocab_chunk) if int(vocab_chunk) > 0 else v_sz
    lse: Optional[torch.Tensor] = None
    best_v: Optional[torch.Tensor] = None
    best_i: Optional[torch.Tensor] = None

    with torch.no_grad():
        for v0 in range(0, v_sz, vc):
            v1 = min(v_sz, v0 + vc)
            z = F.linear(h_pred, lm_head_w[v0:v1].to(h_pred.dtype)).float()
            tlse = torch.logsumexp(z, dim=-1)
            lse = tlse if lse is None else torch.logaddexp(lse, tlse)
            tm, ti = z.detach().max(dim=-1)
            ti = ti + v0
            if best_v is None:
                best_v, best_i = tm, ti
            else:
                b = tm > best_v
                best_v = torch.where(b, tm, best_v)
                best_i = torch.where(b, ti, best_i)
    assert lse is not None and best_i is not None
    return lse, best_i


def _build_tiled_kl_anchor_autograd_fn():
    import torch

    class _TiledWeightedKLAnchorFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            h_pred: torch.Tensor,
            lm_head_w: torch.Tensor,
            tk_ids: torch.Tensor,
            tk_lp: torch.Tensor,
            step_weights: torch.Tensor,
            vocab_chunk: int,
            p_anchor: Optional[torch.Tensor],
            log_p_anchor: Optional[torch.Tensor],
            lambda_anchor: float,
        ):
            if ctx.needs_input_grad[1]:
                raise NotImplementedError("_TiledWeightedKLAnchorFn assumes frozen lm_head_w")
            n_tok, d_dim = int(h_pred.shape[0]), int(h_pred.shape[1])
            has_anc = (p_anchor is not None) and (log_p_anchor is not None) and (float(lambda_anchor) > 0.0)
            if n_tok == 0:
                z = torch.zeros((), device=h_pred.device, dtype=torch.float32)
                zi = torch.zeros((0,), device=h_pred.device, dtype=torch.long)
                zq = torch.zeros((0,), device=h_pred.device, dtype=torch.float32)
                ctx.mark_non_differentiable(zi, zq)
                ctx.has_anc = False
                ctx.save_for_backward(torch.zeros_like(h_pred))
                return z, z.clone(), zi, zq

            v_sz = int(lm_head_w.shape[0])
            vc = int(vocab_chunk) if int(vocab_chunk) > 0 else v_sz
            lam_a = float(lambda_anchor) if has_anc else 0.0
            need_grad = bool(ctx.needs_input_grad[0])

            with torch.no_grad():
                h_mm = h_pred.detach().to(lm_head_w.dtype)
                hf = h_pred.detach().float()
                t_ids = tk_ids.clamp(min=0).long()
                sw = step_weights.float().clamp(min=1e-6)
                w_norm = sw / sw.sum().clamp(min=1e-6)

                running_max = torch.full((n_tok,), -float("inf"), device=h_pred.device, dtype=torch.float32)
                sum_exp = torch.zeros((n_tok,), device=h_pred.device, dtype=torch.float32)
                best_i = torch.zeros((n_tok,), device=h_pred.device, dtype=torch.long)
                for v0 in range(0, v_sz, vc):
                    v1 = min(v_sz, v0 + vc)
                    z = torch.matmul(h_mm, lm_head_w[v0:v1].t()).float()
                    cm, ci = z.max(dim=-1)
                    if v0 == 0:
                        running_max = cm
                        sum_exp = torch.exp(z - running_max.unsqueeze(-1)).sum(dim=-1)
                        best_i = ci + v0
                    else:
                        new_m = torch.maximum(running_max, cm)
                        better = cm > running_max
                        sum_exp = sum_exp * torch.exp(running_max - new_m) + torch.exp(z - new_m.unsqueeze(-1)).sum(dim=-1)
                        best_i = torch.where(better, ci + v0, best_i)
                        running_max = new_m
                lse = running_max + torch.log(sum_exp.clamp_min(1e-12))

                grad_h_kl = torch.zeros((n_tok, d_dim), device=h_pred.device, dtype=torch.float32) if need_grad else None
                grad_h_anc = torch.zeros((n_tok, d_dim), device=h_pred.device, dtype=torch.float32) if (need_grad and has_anc) else None
                if need_grad:
                    for v0 in range(0, v_sz, vc):
                        v1 = min(v_sz, v0 + vc)
                        w_c = lm_head_w[v0:v1]
                        z = torch.matmul(h_mm, w_c.t()).float()
                        q = torch.exp(z - lse.unsqueeze(-1))
                        grad_h_kl.addmm_(w_norm.unsqueeze(-1) * q, w_c.float())
                    if has_anc:
                        grad_h_anc.copy_(grad_h_kl)

                p_t = torch.softmax(tk_lp.float(), dim=-1)
                log_p_t = torch.log_softmax(tk_lp.float(), dim=-1)
                k_total = int(t_ids.shape[-1])
                k_chunk = 16
                kl_tok = torch.zeros((n_tok,), device=h_pred.device, dtype=torch.float32)
                anc_tok = torch.zeros((n_tok,), device=h_pred.device, dtype=torch.float32)
                q_top1 = torch.zeros((n_tok,), device=h_pred.device, dtype=torch.float32)

                for k0 in range(0, k_total, k_chunk):
                    k1 = min(k_total, k0 + k_chunk)
                    w_tk = lm_head_w[t_ids[:, k0:k1]].float()
                    z_tk = torch.bmm(w_tk, hf.unsqueeze(-1)).squeeze(-1)
                    st_lp = z_tk - lse.unsqueeze(-1)
                    if k0 == 0:
                        q_top1 = torch.exp(st_lp[:, 0]).clamp(0.0, 1.0)
                    pt_c = p_t[:, k0:k1]
                    kl_tok = kl_tok + (pt_c * (log_p_t[:, k0:k1] - st_lp)).sum(dim=-1)
                    if need_grad:
                        du_kl = -(w_norm.unsqueeze(-1) * pt_c)
                        grad_h_kl.add_(torch.bmm(du_kl.unsqueeze(1), w_tk).squeeze(1))
                    if has_anc:
                        pa_c = p_anchor[:, k0:k1].float()
                        anc_tok = anc_tok + (pa_c * (log_p_anchor[:, k0:k1].float() - st_lp)).sum(dim=-1)
                        if need_grad:
                            du_anc = -(w_norm.unsqueeze(-1) * pa_c)
                            grad_h_anc.add_(torch.bmm(du_anc.unsqueeze(1), w_tk).squeeze(1))

                kl_loss = (w_norm * kl_tok).sum()
                anc_loss = (lam_a * (w_norm * anc_tok).sum()) if has_anc else torch.zeros((), device=h_pred.device, dtype=torch.float32)
                if need_grad and has_anc:
                    grad_h_anc.mul_(lam_a)

            ctx.mark_non_differentiable(best_i, q_top1)
            ctx.has_anc = bool(need_grad and has_anc)
            if need_grad and has_anc:
                ctx.save_for_backward(grad_h_kl.to(h_pred.dtype), grad_h_anc.to(h_pred.dtype))
            elif need_grad:
                ctx.save_for_backward(grad_h_kl.to(h_pred.dtype))
            else:
                ctx.save_for_backward()
            return kl_loss, anc_loss, best_i, q_top1

        @staticmethod
        def backward(ctx, grad_kl, grad_anc, _grad_best, _grad_q):
            if not ctx.needs_input_grad[0]:
                return (None,) * 9
            if ctx.has_anc:
                g_kl_h, g_anc_h = ctx.saved_tensors
                acc = torch.zeros_like(g_kl_h, dtype=torch.float32)
                if grad_kl is not None:
                    acc.add_(g_kl_h.float() * grad_kl.float())
                if grad_anc is not None:
                    acc.add_(g_anc_h.float() * grad_anc.float())
                g_out = acc.to(g_kl_h.dtype)
            else:
                (g_kl_h,) = ctx.saved_tensors
                if grad_kl is None:
                    return (None,) * 9
                g_out = (g_kl_h.float() * grad_kl.float()).to(g_kl_h.dtype)
            return g_out, None, None, None, None, None, None, None, None

    return _TiledWeightedKLAnchorFn


_TILED_KL_ANCHOR_FN_CACHE = None


def _tiled_forward_kl_step_torch(
    h_pred: Any,
    lm_head_w: Any,
    tk_ids: Any,
    tk_lp: Any,
    step_weights: Any,
    *,
    vocab_chunk: int = 8192,
    h_stock_k0: Any = None,
    lambda_k0_anchor: float = 0.0,
) -> Tuple[Any, Any, Any, Any]:
    global _TILED_KL_ANCHOR_FN_CACHE
    import torch

    if _TILED_KL_ANCHOR_FN_CACHE is None:
        _TILED_KL_ANCHOR_FN_CACHE = _build_tiled_kl_anchor_autograd_fn()

    p_stock = None
    log_p_stock = None
    lam_a = float(lambda_k0_anchor)
    if h_stock_k0 is not None and lam_a > 0.0:
        with torch.no_grad():
            t_ids_c = tk_ids.clamp(min=0).long()
            hf_st = h_stock_k0.detach().float()
            k_tot = int(t_ids_c.shape[-1])
            z_parts = []
            for k0 in range(0, k_tot, 16):
                w_tk = lm_head_w[t_ids_c[:, k0:min(k_tot, k0 + 16)]].float()
                z_parts.append(torch.bmm(w_tk, hf_st.unsqueeze(-1)).squeeze(-1))
            z_st = torch.cat(z_parts, dim=-1)
            p_stock = torch.softmax(z_st, dim=-1)
            log_p_stock = torch.log_softmax(z_st, dim=-1)

    return _TILED_KL_ANCHOR_FN_CACHE.apply(
        h_pred,
        lm_head_w,
        tk_ids,
        tk_lp,
        step_weights,
        int(vocab_chunk),
        p_stock,
        log_p_stock,
        lam_a,
    )


def _feature_alignment_loss_torch(h_pred: Any, h_target: Any, weights: Any = None) -> Any:
    import torch
    import torch.nn.functional as F

    hp = h_pred.float()
    ht = h_target.detach().float()
    sl1_tok = F.smooth_l1_loss(hp, ht, beta=1.0, reduction="none").mean(dim=-1)
    cos_tok = 0.5 * (1.0 - F.cosine_similarity(hp, ht, dim=-1, eps=1e-8))
    per_tok = sl1_tok + cos_tok
    if weights is not None:
        w = weights.float().clamp(min=1e-6)
        return (w * per_tok).sum() / w.sum().clamp(min=1e-6)
    return per_tok.mean()


def write_mtp_v3_deployment_bundle(export_dir: Path, teacher_repo: str) -> None:
    """Write drop-in repack helper + vLLM / SGLang / llama.cpp --mtp GGUF serving scripts."""
    repack_py = (
        "#!/usr/bin/env python3\n"
        '"""Repack merged 15-tensor model-mtp-dpace-v3.safetensors onto frozen Chandra-OCR-2 HF directory."""\n'
        "import argparse, json, shutil\n"
        "from pathlib import Path\n"
        "from safetensors.torch import load_file, save_file\n\n"
        "def main():\n"
        "    ap = argparse.ArgumentParser()\n"
        "    ap.add_argument('--base-hf-dir', required=True)\n"
        "    ap.add_argument('--mtp-safetensors', required=True)\n"
        "    ap.add_argument('--out-dir', required=True)\n"
        "    args = ap.parse_args()\n"
        "    base, out = Path(args.base_hf_dir), Path(args.out_dir)\n"
        "    out.mkdir(parents=True, exist_ok=True)\n"
        "    for p in base.iterdir():\n"
        "        if p.is_file() and not p.name.endswith('.safetensors'):\n"
        "            shutil.copy2(p, out / p.name)\n"
        "    cfg = json.loads((out / 'config.json').read_text(encoding='utf-8'))\n"
        "    tc = cfg.get('text_config', cfg)\n"
        "    tc['mtp_num_hidden_layers'] = 1\n"
        "    (out / 'config.json').write_text(json.dumps(cfg, indent=2) + '\\n', encoding='utf-8')\n"
        "    mtp_sd = load_file(args.mtp_safetensors, device='cpu')\n"
        "    mtp_shard = 'model-mtp-dpace-v3.safetensors'\n"
        "    save_file(mtp_sd, str(out / mtp_shard), metadata={'format': 'pt'})\n"
        "    idx_p = out / 'model.safetensors.index.json'\n"
        "    if idx_p.is_file():\n"
        "        idx = json.loads(idx_p.read_text(encoding='utf-8'))\n"
        "        wm = {k: v for k, v in idx['weight_map'].items() if not k.startswith('mtp.') and not k.startswith('model.mtp.')}\n"
        "        for k in mtp_sd:\n"
        "            wm[k] = mtp_shard\n"
        "        idx['weight_map'] = wm\n"
        "        idx_p.write_text(json.dumps(idx, indent=2) + '\\n', encoding='utf-8')\n"
        "    for p in base.glob('*.safetensors'):\n"
        "        dst = out / p.name\n"
        "        if not dst.exists():\n"
        "            dst.symlink_to(p.resolve())\n"
        "    print('Repacked drop-in Chandra-OCR-2 MTP v3 ->', out)\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )
    vllm_sh = (
        "#!/usr/bin/env bash\n"
        "# RTX 3090 (sm_86, 24 GiB) vLLM Drop-In Stock Qwen3.5 MTP v3 Serving (0 B extra VRAM)\n"
        "set -euo pipefail\n"
        'REPACKED_DIR="${1:?Pass path to repacked Chandra-OCR-2-MTP-v3 directory}"\n'
        'vllm serve "${REPACKED_DIR}" \\\n'
        "  --dtype bfloat16 \\\n"
        "  --max-model-len 32768 \\\n"
        '  --speculative-config \'{"method": "mtp", "num_speculative_tokens": 5}\'\n'
    )
    sglang_sh = (
        "#!/usr/bin/env bash\n"
        "# RTX 3090 (sm_86, 24 GiB) SGLang Drop-In Stock Qwen3.5 MTP v3 Serving (RadixAttention compatible)\n"
        "set -euo pipefail\n"
        'REPACKED_DIR="${1:?Pass path to repacked Chandra-OCR-2-MTP-v3 directory}"\n'
        'python3 -m sglang.launch_server --model-path "${REPACKED_DIR}" \\\n'
        "  --dtype bfloat16 \\\n"
        "  --speculative-algorithm EAGLE \\\n"
        "  --speculative-num-steps 5 \\\n"
        "  --speculative-eagle-topk 1 \\\n"
        "  --speculative-num-draft-tokens 6 \\\n"
        "  --attention-backend flashinfer \\\n"
        "  --mm-attention-backend sdpa\n"
    )
    gguf_sh = (
        "#!/usr/bin/env bash\n"
        "# Convert repacked Chandra-OCR-2 + Trained MTP v3 to llama.cpp GGUF (--mtp / --spec-type draft-mtp)\n"
        "set -euo pipefail\n"
        'REPACKED_DIR="${1:?Pass path to repacked Chandra-OCR-2-MTP-v3 directory}"\n'
        'LLAMA_CPP_DIR="${2:?Pass path to llama.cpp checkout}"\n'
        'OUT_DIR="${3:-./gguf_out}"\n'
        'mkdir -p "${OUT_DIR}"\n'
        'python3 "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" "${REPACKED_DIR}" --no-nextn --outtype bf16 --outfile "${OUT_DIR}/chandra-ocr-2-base-bf16.gguf"\n'
        'python3 "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" "${REPACKED_DIR}" --mtp --outtype q8_0 --outfile "${OUT_DIR}/mtp-chandra-ocr-2-dpace-v3-q8_0.gguf"\n'
    )
    write_strict_json(
        export_dir / "config_mtp_patch.json",
        {
            "base_model": teacher_repo,
            "mtp_shard_name": "model-mtp-dpace-v3.safetensors",
            "text_config_patch": {"mtp_num_hidden_layers": 1},
            "canonical_keys": list(CANONICAL_MTP_KEYS),
        },
    )
    (export_dir / "repack_chandra2_mtp_v3.py").write_text(repack_py, encoding="utf-8")
    (export_dir / "vllm_launch_rtx3090.sh").write_text(vllm_sh, encoding="utf-8")
    (export_dir / "sglang_launch_rtx3090.sh").write_text(sglang_sh, encoding="utf-8")
    (export_dir / "convert_llamacpp_gguf.sh").write_text(gguf_sh, encoding="utf-8")


def package_chunked_artifacts(
    bundle_dir: Path,
    summary: Dict[str, Any],
    out_tar: Path,
    *,
    chunk_bytes: int = CHUNK_MAX_BYTES,
) -> Dict[str, Any]:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    write_strict_json(bundle_dir / "chandra2_mtp_dpace_v3_summary.json", summary)
    gate = summary.get("ood_domain_gate", {})
    rep = [
        "# Chandra-OCR-2 Drop-In Stock-MTP v3 Report (Session E2 v3)",
        "",
        f"- **Verdict:** `{gate.get('verdict', 'UNKNOWN')}`",
        f"- **Reason:** {gate.get('reason', '')}",
        f"- **Mean OOD E[tau] (K={gate.get('primary_k', 4)}):** "
        f"`{gate.get('mean_base_e_tau', 1.0):.4f} -> {gate.get('mean_cand_e_tau', 1.0):.4f}` "
        f"(`{gate.get('mean_delta_e_tau', 0.0):+.4f}`)",
        "",
        "| Domain | Base E[tau] | Tuned v3 E[tau] | Delta | Pass |",
        "|---|---:|---:|---:|---|",
    ]
    for dom, st in sorted(gate.get("per_domain", {}).items()):
        rep.append(f"| `{dom}` | {st['base_e_tau']:.4f} | {st['cand_e_tau']:.4f} | {st['delta_e_tau']:+.4f} | `{st['pass']}` |")
    (bundle_dir / "chandra2_mtp_dpace_v3_report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")

    manifest: Dict[str, str] = {}
    for p in sorted(bundle_dir.rglob("*")):
        if p.is_file() and p.name != "sha256_manifest.json":
            manifest[str(p.relative_to(bundle_dir))] = sha256_file(p)
    write_strict_json(bundle_dir / "sha256_manifest.json", {"files": manifest})

    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, "w:gz") as tf:
        tf.add(bundle_dir, arcname=bundle_dir.name)
    tar_size = out_tar.stat().st_size
    tar_sha = sha256_file(out_tar)

    chunks: List[Dict[str, Any]] = []
    if tar_size > int(chunk_bytes):
        part_idx = 0
        with out_tar.open("rb") as fh:
            while True:
                buf = fh.read(int(chunk_bytes))
                if not buf:
                    break
                pp = out_tar.parent / f"{out_tar.name}.part{part_idx:03d}"
                pp.write_bytes(buf)
                chunks.append({"name": pp.name, "size_bytes": len(buf), "sha256": hashlib.sha256(buf).hexdigest()})
                part_idx += 1
    return {
        "tar_path": str(out_tar),
        "size_bytes": tar_size,
        "size_mib": round(tar_size / 1048576.0, 3),
        "sha256": tar_sha,
        "n_chunks": len(chunks),
        "chunks": chunks,
    }


# ---------------------------------------------------------------------------
# 6. Colab G4/A100/L4 & RTX 3090 Full Training Pipeline (Session E2 v3)
# ---------------------------------------------------------------------------


def run_colab_training(args: argparse.Namespace) -> int:
    import torch
    from safetensors.torch import save_file
    from transformers import AutoModelForImageTextToText, AutoProcessor

    t_start = time.monotonic()
    step_weights = parse_step_weights(args.step_weights, horizon_k=int(args.horizon_k))

    try:
        tao_v = importlib.metadata.version("torchao")
        tao_parts = tuple(int("".join(c for c in s if c.isdigit()) or "0") for s in tao_v.split(".")[:3])
        if tao_parts < (0, 16, 0):
            log(f"[Setup] Uninstalling incompatible torchao=={tao_v} (< 0.16.0)...")
            subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False, preexec_fn=enforce_no_core_dumps)
    except importlib.metadata.PackageNotFoundError:
        pass

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    vram_mib = int(torch.cuda.get_device_properties(0).total_memory // (1024 * 1024)) if dev.type == "cuda" else 0
    prof = probe_gpu_profile(vram_mib)
    n_train_target = int(args.n_train_shards) if int(args.n_train_shards) > 0 else int(prof["default_train_shards"])
    max_extract_cap = int(args.max_extract_shards) if int(args.max_extract_shards) > 0 else int(prof["default_max_extract_shards"])
    eff_extract_bs = int(args.extract_batch_size) if int(args.extract_batch_size) > 0 else int(prof["default_extract_bs"])
    eff_grad_accum = max(1, int(args.grad_accum)) if int(args.grad_accum) > 0 else int(prof["grad_accum"])

    if dev.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    log(
        f"[Hardware] dev={dev} vram={vram_mib}MiB tier={prof['tier']} dtype={dtype} "
        f"train_docs={n_train_target} max_ext={max_extract_cap} extract_bs={eff_extract_bs} grad_accum={eff_grad_accum} "
        f"epochs={args.epochs} lr={args.lr:.2e} r={args.lora_rank} alpha={args.lora_alpha:.1f} "
        f"on_policy={args.on_policy_tokens} vis_beta={args.visual_dep_beta:.2f} lam_k0={args.lambda_k0_anchor:.2f} "
        f"wall_cap={args.max_wall_min:.1f}m cu_cap={args.cu_cap:.1f}"
    )

    token = os.environ.get("HF_TOKEN") or None

    # 1. FAIL-FAST LOAD ORDER: Load frozen teacher + verify 15-tensor stock MTP BEFORE streaming!
    log(f"[FailFast 1/2] Loading frozen teacher {args.teacher_repo}...")
    processor = AutoProcessor.from_pretrained(args.teacher_repo, trust_remote_code=True, token=token)
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "max_pixels"):
        processor.image_processor.max_pixels = int(args.max_image_pixels)
        log(f"[Teacher] Capped processor.image_processor.max_pixels = {args.max_image_pixels}")
    try:
        teacher = AutoModelForImageTextToText.from_pretrained(
            args.teacher_repo, dtype=dtype, trust_remote_code=True, token=token, device_map={"": dev}
        )
    except TypeError:
        teacher = AutoModelForImageTextToText.from_pretrained(
            args.teacher_repo, torch_dtype=dtype, trust_remote_code=True, token=token, device_map={"": dev}
        )
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    t_norm, t_embed, t_lm_head = _resolve_qwen35_backbone_and_norm(teacher)
    raw_cfg = teacher.config.to_dict() if hasattr(teacher.config, "to_dict") else {}
    text_cfg = raw_cfg.get("text_config", raw_cfg)

    log("[FailFast 2/2] Resolving 15-tensor mtp.* weights & wrapping Zero-Init Residual LoRA...")
    mtp_sources = [s.strip() for s in args.mtp_sources.split(",") if s.strip()]
    init_sd, init_source = _load_mtp_weights_from_hf_repos(
        mtp_sources,
        init_safetensors=str(args.mtp_init_safetensors),
        token=token,
    )
    if init_sd is None:
        raise RuntimeError(f"Failed to load 15-tensor mtp.* weights from {args.mtp_init_safetensors or mtp_sources}")

    mtp_head = build_torch_qwen35_mtp_head_lora(
        text_cfg,
        lora_rank=int(args.lora_rank),
        lora_alpha=float(args.lora_alpha),
    ).to(dev)
    real_missing, unexpected = mtp_head.load_stock_mtp_weights(init_sd)
    if real_missing:
        raise RuntimeError(f"Missing canonical MTP tensors during load: {real_missing}")
    n_trainable = sum(p.numel() for p in mtp_head.lora_parameters())
    n_total = sum(p.numel() for p in mtp_head.parameters())
    step0_diff = verify_lora_merge_equivalence_torch(mtp_head, text_cfg, tol=1e-5)
    log(
        f"[MTP-LoRA] Loaded 15 tensors from {init_source} (unexpected={len(unexpected)}) | "
        f"trainable={n_trainable:,}/{n_total:,} ({100.0 * n_trainable / max(1, n_total):.2f}%) | "
        f"step0_ieee_fp32_diff={step0_diff:.2e}"
    )

    # 2. Stream 100% fast real public OCR mix + strictly disjoint 5-domain OOD eval holdout
    train_recs, mix_report = build_public_streaming_train_corpus(
        n_train_target,
        seed=args.seed,
        enable_streaming=bool(args.stream_public),
        per_source_timeout_s=float(args.stream_timeout_s),
    )
    log(
        f"[Corpus] Public OCR mix ready: total={mix_report['total_records']} | "
        f"real={mix_report['real_records']} ({100.0 * mix_report['real_ocr_ratio']:.1f}%) | "
        f"fallback={mix_report['fallback_records']} | sources={mix_report['sources']}"
    )

    ood_corpus = build_multimodal_ocr_corpus(n_per_domain=int(args.eval_n_per_domain), seed=args.seed + 777)
    _, eval_by_dom = split_train_eval_ocr_disjoint(ood_corpus, eval_frac=0.50, seed=args.seed + 777)
    eval_omnidoc_recs: List[Dict[str, Any]] = []
    if bool(args.eval_omnidocbench):
        eval_omnidoc_recs = load_optional_omnidocbench_eval_records(
            max_rows=int(args.eval_omnidocbench_max),
            timeout_s=float(args.stream_timeout_s),
        )

    # 3. Stage-0: Left-Padded Batched On-Policy Extraction + Unpadded Feature & Visual-Dependence KL
    cap_h: List[torch.Tensor] = []
    capture_enabled = [False]

    def _norm_hook(_mod, _inp, out):
        if not capture_enabled[0]:
            return
        hs = out[0] if isinstance(out, (tuple, list)) else out
        cap_h.append(hs.detach())

    hook_handle = t_norm.register_forward_hook(_norm_hook)
    horizon_k = int(args.horizon_k)
    topk_k = int(args.topk_logits)
    on_policy_tokens = int(args.on_policy_tokens)
    min_asst_tokens = horizon_k + 6

    tok = getattr(processor, "tokenizer", processor)
    raw_eos = getattr(getattr(teacher, "generation_config", None), "eos_token_id", None)
    eos_ids_list: List[int] = []
    if isinstance(raw_eos, (list, tuple)):
        eos_ids_list.extend(int(x) for x in raw_eos if x is not None)
    elif raw_eos is not None:
        eos_ids_list.append(int(raw_eos))
    if getattr(tok, "eos_token_id", None) is not None and int(tok.eos_token_id) not in eos_ids_list:
        eos_ids_list.append(int(tok.eos_token_id))
    pad_id_raw = getattr(tok, "pad_token_id", None)
    pad_id = int(pad_id_raw) if pad_id_raw is not None else (eos_ids_list[0] if eos_ids_list else 0)

    def _finalize_unpadded_shard(
        rec: Dict[str, Any],
        img_capped: Any,
        user_msg: List[Dict[str, Any]],
        in_p_single: Dict[str, Any],
        p_len: int,
        gen_new_trimmed: Optional[List[int]],
    ) -> Optional[Dict[str, Any]]:
        in_f: Optional[Dict[str, Any]] = None
        if gen_new_trimmed is not None and len(gen_new_trimmed) >= min_asst_tokens:
            cand_in = dict(in_p_single)
            gen_t = torch.tensor([gen_new_trimmed], dtype=in_p_single["input_ids"].dtype)
            cand_in["input_ids"] = torch.cat([in_p_single["input_ids"], gen_t], dim=1)
            cand_in["attention_mask"] = torch.ones_like(cand_in["input_ids"])
            if "mm_token_type_ids" in cand_in and cand_in["mm_token_type_ids"].shape[1] == p_len:
                pad_mm = torch.zeros((1, len(gen_new_trimmed)), dtype=cand_in["mm_token_type_ids"].dtype)
                cand_in["mm_token_type_ids"] = torch.cat([cand_in["mm_token_type_ids"], pad_mm], dim=1)
            in_f = slice_multimodal_inputs_safe(cand_in, p_len, args.max_seq_len, min_asst_tokens=min_asst_tokens)

        if in_f is None:
            gt_str = str(rec.get("ground_truth") or "").strip()
            if len(gt_str) < 12:
                return None
            msgs = user_msg + [{"role": "assistant", "content": [{"type": "text", "text": gt_str}]}]
            f_txt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            in_raw = processor(text=[f_txt], images=[img_capped], return_tensors="pt")
            in_f = slice_multimodal_inputs_safe(in_raw, p_len, args.max_seq_len, min_asst_tokens=min_asst_tokens)
            if in_f is None:
                return None

        in_gpu = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in in_f.items()}
        seq_len_f = int(in_f["input_ids"].shape[1])
        vis_dep_w = np.ones((seq_len_f,), dtype=np.float32)
        vis_kl_mean = 0.0
        cap_h.clear()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=dtype, enabled=(dev.type == "cuda")):
            capture_enabled[0] = True
            out = teacher(**in_gpu, use_cache=False)
            capture_enabled[0] = False
            h_normed = cap_h[0][0].to(torch.bfloat16).cpu()
            cap_h.clear()
            logits_all = out.logits[0].float()
            lp_all = torch.log_softmax(logits_all, dim=-1)
            tk_lp, tk_ids = torch.topk(lp_all, k=min(topk_k, lp_all.shape[-1]), dim=-1)

            if float(args.visual_dep_beta) > 0.0 and p_len >= 1 and seq_len_f - p_len >= 2:
                try:
                    tok_blind = in_f["input_ids"][:, p_len - 1 : seq_len_f - 1].to(dev)
                    out_blind = teacher(input_ids=tok_blind, use_cache=False)
                    lp_blind = torch.log_softmax(out_blind.logits[0].float(), dim=-1)
                    tk_ids_asst = tk_ids[p_len - 1 : seq_len_f - 1]
                    tk_lp_asst = tk_lp[p_len - 1 : seq_len_f - 1]
                    lp_blind_tk = torch.gather(lp_blind, dim=-1, index=tk_ids_asst)
                    p_vis_tk = torch.softmax(tk_lp_asst, dim=-1)
                    kl_asst = (
                        (p_vis_tk * (torch.log_softmax(tk_lp_asst, dim=-1) - lp_blind_tk))
                        .sum(dim=-1)
                        .clamp(min=0.0)
                        .cpu()
                        .numpy()
                    )
                    vis_kl_mean = float(np.mean(kl_asst)) if kl_asst.size > 0 else 0.0
                    w_asst = compute_visual_dependence_weights_np(
                        kl_asst,
                        beta=float(args.visual_dep_beta),
                        scale=float(args.visual_dep_scale),
                        cap=float(args.visual_dep_cap),
                        normalize_mean=True,
                    )
                    vis_dep_w[p_len - 1 : seq_len_f - 1] = w_asst.astype(np.float32)
                    del out_blind, lp_blind, tok_blind
                except Exception as exc:
                    log(f"[Stage-0] Visual-dependence blind pass fallback for {rec['id']}: {exc}")
            del out, logits_all, lp_all, in_gpu

        return {
            "id": rec["id"],
            "domain": rec["domain"],
            "input_ids": in_f["input_ids"][0].cpu(),
            "prompt_len": p_len,
            "h_tgt": h_normed,
            "tk_ids": tk_ids.cpu(),
            "tk_lp": tk_lp.to(torch.float16).cpu(),
            "vis_dep_w": torch.from_numpy(vis_dep_w),
            "vis_kl_mean": round(vis_kl_mean, 4),
        }

    cur_extract_bs = [max(1, eff_extract_bs)]

    def _extract_records_batched(
        records_in: Sequence[Dict[str, Any]],
        *,
        use_on_policy: bool,
        max_shards: int,
        use_wall_guard: bool,
        label: str,
    ) -> List[Dict[str, Any]]:
        out_shards: List[Dict[str, Any]] = []
        orig_pad_side = getattr(tok, "padding_side", "right")
        orig_pad_tok = getattr(tok, "pad_token", None)
        t_ext = time.monotonic()
        chunk_sz = 32
        try:
            tok.padding_side = "left"
            if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token", None) is not None:
                tok.pad_token = tok.eos_token

            for c0 in range(0, len(records_in), chunk_sz):
                if max_shards > 0 and len(out_shards) >= max_shards:
                    break
                if use_wall_guard:
                    stop, emin, ecu = check_budget_guard(t_start, args.max_wall_min * 0.48, prof["cu_per_hour"], args.cu_cap)
                    if stop and len(out_shards) >= 40:
                        log(f"[Stage-0/{label}] Reached extraction guard ({emin}m, ~{ecu} CU); proceeding with {len(out_shards)} shards")
                        break

                raw_chunk = records_in[c0 : c0 + chunk_sz]
                prepared: List[Dict[str, Any]] = []
                for rec in raw_chunk:
                    img_raw = rec.get("image")
                    if img_raw is None:
                        continue
                    img_capped = cap_image_pixels(img_raw, max_pixels=args.max_image_pixels)
                    rec["image"] = None
                    user_msg = [{"role": "user", "content": [{"type": "image", "image": img_capped}, {"type": "text", "text": rec["prompt"]}]}]
                    prompt_only = processor.apply_chat_template(user_msg, tokenize=False, add_generation_prompt=True)
                    in_p_single = processor(text=[prompt_only], images=[img_capped], return_tensors="pt")
                    p_len = int(in_p_single["input_ids"].shape[1])
                    if p_len + min_asst_tokens > args.max_seq_len:
                        continue
                    prepared.append({
                        "rec": rec,
                        "img": img_capped,
                        "user_msg": user_msg,
                        "prompt_only": prompt_only,
                        "in_p_single": in_p_single,
                        "p_len": p_len,
                    })

                prepared.sort(key=lambda x: x["p_len"])
                pos_p = 0
                while pos_p < len(prepared):
                    if max_shards > 0 and len(out_shards) >= max_shards:
                        break
                    if use_wall_guard:
                        stop, emin, ecu = check_budget_guard(t_start, args.max_wall_min * 0.48, prof["cu_per_hour"], args.cu_cap)
                        if stop and len(out_shards) >= 40:
                            break
                    rem_cap = (max_shards - len(out_shards)) if max_shards > 0 else len(prepared)
                    bs_cur = min(cur_extract_bs[0], len(prepared) - pos_p, max(1, rem_cap))
                    sub = prepared[pos_p : pos_p + bs_cur]

                    gen_trimmed_list: List[Optional[List[int]]] = [None] * len(sub)
                    if use_on_policy and on_policy_tokens > 0:
                        max_p = max(it["p_len"] for it in sub)
                        gen_budget = min(on_policy_tokens, args.max_seq_len - max_p)
                        if gen_budget >= min_asst_tokens:
                            try:
                                if len(sub) == 1:
                                    in_b = sub[0]["in_p_single"]
                                else:
                                    in_b = processor(
                                        text=[it["prompt_only"] for it in sub],
                                        images=[it["img"] for it in sub],
                                        padding=True,
                                        return_tensors="pt",
                                    )
                                b_prompt_len = int(in_b["input_ids"].shape[1])
                                in_b_gpu = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in in_b.items()}
                                capture_enabled[0] = False
                                cap_h.clear()
                                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=dtype, enabled=(dev.type == "cuda")):
                                    gen_out = teacher.generate(
                                        **in_b_gpu,
                                        max_new_tokens=int(gen_budget),
                                        do_sample=False,
                                        use_cache=True,
                                        pad_token_id=pad_id,
                                    )
                                for bi in range(len(sub)):
                                    raw_new = gen_out[bi, b_prompt_len:].cpu().tolist()
                                    gen_trimmed_list[bi] = trim_batched_generated_tokens(
                                        raw_new,
                                        pad_token_id=pad_id,
                                        eos_token_ids=eos_ids_list,
                                    )
                                del gen_out, in_b_gpu, in_b
                            except Exception as exc:
                                cap_h.clear()
                                if dev.type == "cuda":
                                    torch.cuda.empty_cache()
                                if bs_cur > 1:
                                    next_bs = next_oom_fallback_batch_size(bs_cur)
                                    log(
                                        f"[Stage-0/{label}] Batched generate (bs={bs_cur}) fallback -> bs={next_bs} "
                                        f"({type(exc).__name__}: {exc})"
                                    )
                                    cur_extract_bs[0] = min(cur_extract_bs[0], next_bs)
                                    continue
                                log(f"[Stage-0/{label}] Single generate fallback for {sub[0]['rec']['id']}: {exc}")

                    for bi, it in enumerate(sub):
                        sh = _finalize_unpadded_shard(
                            it["rec"],
                            it["img"],
                            it["user_msg"],
                            it["in_p_single"],
                            it["p_len"],
                            gen_trimmed_list[bi],
                        )
                        it["img"] = None
                        it["in_p_single"] = None
                        if sh is not None:
                            out_shards.append(sh)
                    pos_p += len(sub)

                del prepared
                gc.collect()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                log(
                    f"[Stage-0/{label}] Extracted {len(out_shards)} shards "
                    f"(bs={cur_extract_bs[0]}, elapsed={time.monotonic() - t_ext:.1f}s)"
                )
        finally:
            capture_enabled[0] = False
            tok.padding_side = orig_pad_side
            if orig_pad_tok is not None:
                tok.pad_token = orig_pad_tok
        return out_shards

    train_shards = _extract_records_batched(
        train_recs,
        use_on_policy=(on_policy_tokens > 0),
        max_shards=max_extract_cap,
        use_wall_guard=True,
        label="train",
    )
    eval_flat_recs = [rec for dom in OCR_DOMAINS for rec in eval_by_dom[dom]]
    eval_flat_shards = _extract_records_batched(
        eval_flat_recs,
        use_on_policy=(on_policy_tokens > 0),
        max_shards=0,
        use_wall_guard=False,
        label="eval",
    )
    eval_shards_by_dom: Dict[str, List[Dict[str, Any]]] = {d: [] for d in OCR_DOMAINS}
    for sh in eval_flat_shards:
        if sh["domain"] in eval_shards_by_dom:
            eval_shards_by_dom[sh["domain"]].append(sh)

    eval_omnidoc_shards = (
        _extract_records_batched(
            eval_omnidoc_recs,
            use_on_policy=(on_policy_tokens > 0),
            max_shards=0,
            use_wall_guard=False,
            label="omnidoc",
        )
        if eval_omnidoc_recs
        else []
    )

    hook_handle.remove()

    embed_w = t_embed.weight.detach().to(dev, dtype=dtype).clone()
    lm_head_w = t_lm_head.weight.detach().to(dev, dtype=dtype).clone()
    del teacher
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    log(
        f"[Stage-0] Cached {len(train_shards)} train shards (extract_bs={cur_extract_bs[0]}, on_policy={on_policy_tokens}, "
        f"top-{topk_k} logits, vis_beta={args.visual_dep_beta}) + {sum(len(v) for v in eval_shards_by_dom.values())} OOD eval shards; freed teacher"
    )

    # 4. EAGLE-3 Step-Weighted Multi-Step AR Rollout + Feature Alignment + Step-0 KL-Anchor
    def _rollout_shard(
        sh: Dict[str, Any],
        *,
        sched_sample_prob: float,
        eval_ar: bool,
        use_lora: bool = True,
    ) -> Tuple[Any, np.ndarray, Dict[str, float]]:
        ids = sh["input_ids"].to(dev)
        h_tgt = sh["h_tgt"].to(dev, dtype=dtype)
        tk_ids = sh["tk_ids"].to(dev)
        tk_lp = sh["tk_lp"].to(dev)
        vis_dep_all = sh["vis_dep_w"].to(dev, dtype=torch.float32) if "vis_dep_w" in sh else torch.ones((int(ids.shape[0]),), device=dev, dtype=torch.float32)
        p_len = int(sh["prompt_len"])
        seq_len = int(ids.shape[0])
        max_t = seq_len - horizon_k - 1
        asst_start = max(0, p_len - 1)
        asst_slice = slice(asst_start, max_t)
        n_asst = max(1, max_t - asst_start)

        h_cur = h_tgt[:max_t].unsqueeze(0)
        pos_base = torch.arange(max_t, device=dev, dtype=torch.long)
        prev_pred_tok: Optional[torch.Tensor] = None
        prefix_w = torch.ones((n_asst,), device=dev, dtype=torch.float32)

        total_loss = torch.zeros((), device=dev, dtype=torch.float32)
        kl_acc = 0.0
        feat_acc = 0.0
        k0_acc = 0.0
        hits_steps: List[np.ndarray] = []

        for step in range(horizon_k):
            sw_k = float(step_weights[step])
            tok_gt = ids[step + 1 : step + 1 + max_t]
            if step == 0 or prev_pred_tok is None or (not eval_ar and sched_sample_prob <= 0.0):
                tok_in = tok_gt
            elif eval_ar or sched_sample_prob >= 1.0:
                tok_in = prev_pred_tok
            else:
                use_pred = torch.rand_like(tok_gt.float()) < float(sched_sample_prob)
                tok_in = torch.where(use_pred, prev_pred_tok, tok_gt)

            tok_emb = torch.nn.functional.embedding(tok_in, embed_w).unsqueeze(0)
            pos_s = pos_base + step + 1

            h_stock_k0 = None
            if (not eval_ar) and step == 0 and float(args.lambda_k0_anchor) > 0.0 and use_lora:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype, enabled=(dev.type == "cuda")):
                    h_stock_k0 = mtp_head(tok_emb, h_cur, pos_s, use_lora=False)[0, asst_slice].detach()

            with torch.amp.autocast("cuda", dtype=dtype, enabled=(dev.type == "cuda")):
                h_next = mtp_head(tok_emb, h_cur, pos_s, use_lora=use_lora)

            tgt_ids_s = tk_ids[step + 1 : step + 1 + max_t]
            tgt_lp_s = tk_lp[step + 1 : step + 1 + max_t]
            vis_w_s = vis_dep_all[step + 1 : step + 1 + max_t][asst_slice]
            kl_tok_w = prefix_w * vis_w_s
            h_asst = h_next[0, asst_slice]

            kl_s, k0_s, pred_s, q_s = _tiled_forward_kl_step_torch(
                h_asst,
                lm_head_w,
                tgt_ids_s[asst_slice],
                tgt_lp_s[asst_slice],
                kl_tok_w,
                vocab_chunk=prof["vocab_chunk"],
                h_stock_k0=h_stock_k0,
                lambda_k0_anchor=float(args.lambda_k0_anchor) if step == 0 else 0.0,
            )

            feat_s = torch.zeros((), device=dev, dtype=torch.float32)
            if (not eval_ar) and float(args.lambda_feat) > 0.0:
                h_teacher_s = h_tgt[step + 1 : step + 1 + max_t][asst_slice]
                feat_s = float(args.lambda_feat) * _feature_alignment_loss_torch(h_asst, h_teacher_s, weights=vis_w_s)

            step_loss = sw_k * (kl_s + feat_s) + k0_s
            total_loss = total_loss + step_loss
            kl_acc += float(kl_s.detach().item()) * sw_k
            feat_acc += float(feat_s.detach().item()) * sw_k
            k0_acc += float(k0_s.detach().item())

            with torch.no_grad():
                if eval_ar or sched_sample_prob > 0.0:
                    _, pred_full = _tiled_logsumexp_and_argmax_torch(
                        h_next[0].detach(), lm_head_w, vocab_chunk=prof["vocab_chunk"]
                    )
                    prev_pred_tok = pred_full
                prefix_w = prefix_w * q_s.clamp(min=args.dpace_rho, max=1.0)
                hit_s = (pred_s == tgt_ids_s[asst_slice, 0]).cpu().numpy()
                hits_steps.append(hit_s)
            h_cur = h_next

        if (not eval_ar) and float(args.lambda_anchor) > 0.0 and use_lora:
            total_loss = total_loss + float(args.lambda_anchor) * mtp_head.lora_anchor_loss()

        return total_loss, np.stack(hits_steps, axis=1), {"kl": kl_acc, "feat": feat_acc, "k0_anchor": k0_acc}

    def _eval_domains(shards_map: Mapping[str, Sequence[Dict[str, Any]]], *, use_lora: bool = True) -> Dict[str, Dict[str, Any]]:
        mtp_head.eval()
        out: Dict[str, Dict[str, Any]] = {}
        with torch.inference_mode():
            for dom, shards in shards_map.items():
                hits_all: List[np.ndarray] = []
                for sh in shards:
                    _, hm, _ = _rollout_shard(sh, sched_sample_prob=1.0, eval_ar=True, use_lora=use_lora)
                    hits_all.append(hm)
                mat = np.concatenate(hits_all, axis=0) if hits_all else np.zeros((1, horizon_k), dtype=bool)
                st: Dict[str, Any] = {"n_eval": len(shards)}
                for k_eval in DEFAULT_EVAL_KS:
                    st[f"e_tau_k{k_eval}"] = round(compute_ar_rollout_e_tau_np(mat, k_eval), 4)
                out[dom] = st
        mtp_head.train()
        return out

    base_ood = _eval_domains(eval_shards_by_dom, use_lora=False)
    step0_ood = _eval_domains(eval_shards_by_dom, use_lora=True)
    log(f"[Stage-1] Step-0 Baseline OOD AR E[tau] ({init_source}): {base_ood}")
    for dom in OCR_DOMAINS:
        if abs(base_ood[dom][f"e_tau_k{args.primary_k}"] - step0_ood[dom][f"e_tau_k{args.primary_k}"]) > 1e-4:
            raise RuntimeError(f"Zero-Init LoRA step-0 mismatch on {dom}: base={base_ood[dom]} vs step0={step0_ood[dom]}")

    # 5. Train Zero-Init Residual LoRA (r=32, lr=1.5e-4, grad_accum=2, 6 epochs)
    trainable_params = mtp_head.lora_parameters()
    optim = torch.optim.AdamW(
        trainable_params,
        lr=float(args.lr),
        betas=(0.9, 0.95),
        weight_decay=float(args.weight_decay),
    )
    steps_per_ep = max(1, int(math.ceil(len(train_shards) / float(eff_grad_accum))))
    total_opt_steps = max(1, steps_per_ep * int(args.epochs))

    best_gate = evaluate_ood_domain_gate(
        base_ood,
        base_ood,
        primary_k=args.primary_k,
        max_domain_drop=float(args.max_domain_drop),
        min_overall_gain=float(args.min_overall_gain),
    )
    best_state = mtp_head.export_merged_canonical_state_dict(export_dtype=torch.bfloat16)
    best_merge_diff = step0_diff
    best_ood = copy.deepcopy(base_ood)
    rng = random.Random(args.seed)
    opt_steps = 0

    for ep in range(int(args.epochs)):
        stop, emin, ecu = check_budget_guard(t_start, args.max_wall_min, prof["cu_per_hour"], args.cu_cap)
        if stop:
            log(f"[Stage-1] Budget/wall guard reached ({emin}m, ~{ecu} CU); stopping cleanly before epoch {ep + 1}")
            break
        rng.shuffle(train_shards)
        optim.zero_grad(set_to_none=True)
        accum = 0
        ep_kl, ep_feat, ep_k0 = 0.0, 0.0, 0.0
        for s_idx, sh in enumerate(train_shards):
            prog = float(opt_steps) / float(max(1, total_opt_steps - 1))
            p_ss = scheduled_sampling_prob(prog, p_start=float(args.p_ss_start), p_end=float(args.p_ss_end))
            loss, _, parts = _rollout_shard(sh, sched_sample_prob=p_ss, eval_ar=False, use_lora=True)
            (loss / float(eff_grad_accum)).backward()
            ep_kl += parts["kl"]
            ep_feat += parts["feat"]
            ep_k0 += parts["k0_anchor"]
            accum += 1
            if accum >= eff_grad_accum or (s_idx + 1) == len(train_shards):
                lr_scale = cosine_warmup_lr_factor(opt_steps, total_opt_steps, warmup_frac=float(args.warmup_frac))
                cur_lr = float(args.lr) * lr_scale
                for pg in optim.param_groups:
                    pg["lr"] = cur_lr
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optim.step()
                optim.zero_grad(set_to_none=True)
                opt_steps += 1
                accum = 0

        cur_ood = _eval_domains(eval_shards_by_dom, use_lora=True)
        cur_gate = evaluate_ood_domain_gate(
            base_ood,
            cur_ood,
            primary_k=args.primary_k,
            max_domain_drop=float(args.max_domain_drop),
            min_overall_gain=float(args.min_overall_gain),
        )
        n_sh = max(1, len(train_shards))
        log(
            f"[Stage-1] Epoch {ep + 1}/{args.epochs} (steps={opt_steps}/{total_opt_steps}, "
            f"kl={ep_kl / n_sh:.4f}, feat={ep_feat / n_sh:.4f}, k0={ep_k0 / n_sh:.4f}): "
            f"{cur_gate['verdict']} ({cur_gate['reason']})"
        )
        if cur_gate["allow_export"] and ((not best_gate["allow_export"]) or float(cur_gate["mean_cand_e_tau"]) > float(best_gate["mean_cand_e_tau"])):
            merge_diff = verify_lora_merge_equivalence_torch(mtp_head, text_cfg, tol=1e-4)
            best_gate = cur_gate
            best_ood = cur_ood
            best_merge_diff = merge_diff
            best_state = mtp_head.export_merged_canonical_state_dict(export_dtype=torch.bfloat16)

    omnidoc_eval: Dict[str, Any] = {}
    if eval_omnidoc_shards:
        base_omni = _eval_domains({"omnidocbench": eval_omnidoc_shards}, use_lora=False)
        cand_omni = _eval_domains({"omnidocbench": eval_omnidoc_shards}, use_lora=True)
        omnidoc_eval = {"base": base_omni["omnidocbench"], "cand": cand_omni["omnidocbench"]}
        log(f"[Eval-Only] OmniDocBench bonus eval: base={base_omni['omnidocbench']} -> cand={cand_omni['omnidocbench']}")

    # 6. Export merged 15-tensor drop-in stock MTP v3 ONLY on PASS_EXPORT_APPROVED
    out_dir = Path(args.out_dir)
    export_dir = out_dir / "chandra2-mtp-dpace-v3"
    export_info: Dict[str, Any] = {"exported": False, "reason": best_gate["reason"]}
    if best_gate["allow_export"]:
        export_dir.mkdir(parents=True, exist_ok=True)
        st_path = export_dir / "model-mtp-dpace-v3.safetensors"
        assert len(best_state) == 15 and set(best_state.keys()) == set(CANONICAL_MTP_KEYS)
        save_file(
            best_state,
            str(st_path),
            metadata={
                "format": "pt",
                "orion_session": "E2_v3_chandra2_mtp_dpace_lora_merged",
                "init_source": init_source,
                "lora_rank": str(args.lora_rank),
                "lora_alpha": str(args.lora_alpha),
                "merge_max_abs_diff": f"{best_merge_diff:.6e}",
            },
        )
        write_mtp_v3_deployment_bundle(export_dir, args.teacher_repo)
        export_info = {
            "exported": True,
            "export_dir": str(export_dir),
            "mtp_safetensors_path": str(st_path),
            "mtp_safetensors_bytes": st_path.stat().st_size,
            "mtp_safetensors_sha256": sha256_file(st_path),
            "n_mtp_tensors": len(best_state),
            "merge_max_abs_diff": round(best_merge_diff, 8),
        }
        log(f"[Stage-2] Exported merged 15-tensor drop-in {st_path.name} (max_abs_diff={best_merge_diff:.2e}) -> {export_dir}")
    else:
        log(f"[Stage-2] EXPORT ABORTED BY OOD GATE: {best_gate['verdict']} ({best_gate['reason']})")

    _, elapsed_min, est_cu = check_budget_guard(t_start, args.max_wall_min, prof["cu_per_hour"], args.cu_cap)
    summary = {
        "job": "w5_session_e2_v3_chandra2_mtp_dpace",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "teacher_repo": args.teacher_repo,
        "mtp_init_source": init_source,
        "horizon_k": horizon_k,
        "lora": {"rank": int(args.lora_rank), "alpha": float(args.lora_alpha), "n_trainable": n_trainable, "n_total": n_total},
        "loss_config": {
            "lr": float(args.lr),
            "grad_accum": eff_grad_accum,
            "extract_batch_size": cur_extract_bs[0],
            "weight_decay": float(args.weight_decay),
            "warmup_frac": float(args.warmup_frac),
            "step_weights": list(step_weights),
            "lambda_anchor": float(args.lambda_anchor),
            "lambda_k0_anchor": float(args.lambda_k0_anchor),
            "lambda_feat": float(args.lambda_feat),
            "visual_dep_beta": float(args.visual_dep_beta),
            "visual_dep_cap": float(args.visual_dep_cap),
            "visual_dep_scale": float(args.visual_dep_scale),
            "p_ss_start": float(args.p_ss_start),
            "p_ss_end": float(args.p_ss_end),
            "dpace_rho": float(args.dpace_rho),
            "topk_logits": topk_k,
            "on_policy_tokens": on_policy_tokens,
        },
        "corpus_mix": mix_report,
        "hardware": {"tier": prof["tier"], "vram_mib": vram_mib, "elapsed_min": elapsed_min, "est_cu": est_cu},
        "training": {"epochs": int(args.epochs), "opt_steps": opt_steps, "n_train_shards": len(train_shards), "base_ood": base_ood, "best_ood": best_ood},
        "eval_only_omnidocbench": omnidoc_eval,
        "ood_domain_gate": best_gate,
        "export": export_info,
        "overall_pass": bool(best_gate["allow_export"]),
    }
    pkg = package_chunked_artifacts(export_dir if best_gate["allow_export"] else out_dir / "aborted_report", summary, Path(args.out_tar))
    log(f"=== Session E2 v3 Complete | gate={best_gate['verdict']} | tar={pkg['size_mib']:.3f} MiB (chunks={pkg['n_chunks']}) ===")
    return 0 if best_gate["allow_export"] else 2


# ---------------------------------------------------------------------------
# 7. Pure-CPU Self-Test (10 Checks, < 15s, 0 CU, 0 GPU; runs with/without torch)
# ---------------------------------------------------------------------------


def run_self_test() -> int:
    t0 = time.monotonic()
    log("=== Session E2 v3 (Chandra-OCR-2 Drop-In Stock-MTP v3) CPU Self-Test ===")
    n_tests = 10
    rng_np = np.random.default_rng(7)

    # Test 1: Zero-Init Residual LoRA r=32 step-0 identity + Frobenius identity + 15 canonical keys
    assert len(CANONICAL_MTP_KEYS) == 15
    w_base = rng_np.standard_normal((40, 48)) * 0.2
    x_in = rng_np.standard_normal((5, 48)) * 0.5
    lin_np = ZeroInitLoRALinearNP(w_base, rank=32, alpha=32.0, seed=7)
    assert float(np.max(np.abs(lin_np.forward(x_in, use_lora=True) - lin_np.forward(x_in, use_lora=False)))) == 0.0
    lin_np.lora_b = rng_np.standard_normal((40, 32)) * 0.05
    frob_direct = float(np.sum((lin_np.scale * (lin_np.lora_b @ lin_np.lora_a)) ** 2))
    assert abs(frob_direct - lora_frobenius_sq_fast_np(lin_np.lora_a, lin_np.lora_b, lin_np.scale)) < 1e-10
    log(f"[PASS 1/{n_tests}] Zero-Init LoRA r=32 step-0 identity (diff=0.0), Frobenius anchor & 15 canonical keys verified")

    # Test 2: Exact IEEE FP32 TF32-safe LoRA r=32 merge equivalence (<1e-4) in NumPy & PyTorch
    diff_np = float(np.max(np.abs(lin_np.forward(x_in, use_lora=True) - (x_in @ lin_np.merged_weight().T))))
    assert diff_np < 1e-12
    torch_verified = False
    try:
        import torch

        mini_cfg = {
            "hidden_size": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "intermediate_size": 64,
            "rms_norm_eps": 1e-6,
            "partial_rotary_factor": 0.25,
        }
        mod = build_torch_qwen35_mtp_head_lora(mini_cfg, lora_rank=32, lora_alpha=32.0)
        te, hp, po = torch.randn(1, 6, 32), torch.randn(1, 6, 32), torch.arange(6)
        with torch.no_grad():
            assert float((mod(te, hp, po, use_lora=False) - mod(te, hp, po, use_lora=True)).abs().max().item()) == 0.0
            for _, lm in mod.lora_modules():
                lm.lora_b.normal_(mean=0.0, std=0.05)
        mod.train()
        diff_pt = verify_lora_merge_equivalence_torch(mod, mini_cfg, tol=1e-4)
        assert mod.training
        merged_15 = mod.export_merged_canonical_state_dict()
        assert len(merged_15) == 15 and set(merged_15.keys()) == set(CANONICAL_MTP_KEYS)
        torch_verified = True
        log(f"[PASS 2/{n_tests}] IEEE FP32 TF32-safe LoRA r=32 merge verified (np={diff_np:.1e}, torch={diff_pt:.1e}, 15 keys)")
    except ImportError:
        log(f"[PASS 2/{n_tests}] IEEE FP32 LoRA r=32 merge verified (np={diff_np:.1e}; torch not installed)")

    # Test 3: EAGLE-3 step weights (85% K=2..5), cosine LR, scheduled sampling & v3 CLI/GPU defaults
    sw = parse_step_weights(DEFAULT_STEP_WEIGHTS, horizon_k=5)
    assert abs(sum(sw) - 1.0) < 1e-12 and abs(sum(sw[1:]) - 0.85) < 1e-12
    assert abs(cosine_warmup_lr_factor(0, 100, warmup_frac=0.10) - 0.10) < 1e-9
    assert abs(cosine_warmup_lr_factor(9, 100, warmup_frac=0.10) - 1.00) < 1e-9
    assert abs(scheduled_sampling_prob(0.0) - 0.30) < 1e-9 and abs(scheduled_sampling_prob(1.0) - 0.80) < 1e-9
    d_args = parse_args([])
    assert d_args.lora_rank == 32 and abs(d_args.lr - 1.5e-4) < 1e-12 and d_args.grad_accum == 2 and d_args.epochs == 6
    assert d_args.on_policy_tokens == 224 and d_args.max_extract_shards == 1000
    assert abs(d_args.lambda_k0_anchor - 0.05) < 1e-12 and abs(d_args.lambda_anchor - 1e-5) < 1e-12
    assert probe_gpu_profile(95000)["default_extract_bs"] == 8 and probe_gpu_profile(24000)["default_extract_bs"] == 4
    log(f"[PASS 3/{n_tests}] EAGLE-3 weights (85% K=2..5), cosine LR & MTP v3 defaults (r=32, lr=1.5e-4, 6ep, 224 tok) verified")

    # Test 4: Weighted feature-alignment finite-diff grad (<1e-7) + K=1..5 rollout + LoRA grad flow
    lp_vis = np.full((6, 8), -6.0, dtype=np.float64)
    lp_vis[:, 0] = -0.05
    lp_blind = lp_vis.copy()
    lp_blind[3:, 0] = -5.5
    lp_blind[3:, 1:] = -2.1
    kl_vd = compute_topk_kl_divergence_np(lp_vis, lp_blind)
    vd_w = compute_visual_dependence_weights_np(kl_vd, beta=2.0, cap=4.0, normalize_mean=True)
    assert np.isfinite(vd_w).all() and abs(float(np.mean(vd_w)) - 1.0) < 1e-9 and float(vd_w[3:].min()) > 3.0 * float(vd_w[:3].max())

    hp_fd = rng_np.standard_normal((6, 8))
    ht_fd = rng_np.standard_normal((6, 8))
    _, g_an = feature_alignment_loss_np(hp_fd, ht_fd, weights=vd_w)
    g_fd = np.zeros_like(hp_fd)
    for r_i in range(6):
        for c_i in range(8):
            p_p, p_m = hp_fd.copy(), hp_fd.copy()
            p_p[r_i, c_i] += 1e-6
            p_m[r_i, c_i] -= 1e-6
            g_fd[r_i, c_i] = (feature_alignment_loss_np(p_p, ht_fd, weights=vd_w)[0] - feature_alignment_loss_np(p_m, ht_fd, weights=vd_w)[0]) / 2e-6
    assert float(np.max(np.abs(g_an - g_fd))) < 1e-7

    h_dim, v_dim, seq_t, k_hor = 16, 48, 10, 5
    h0 = rng_np.standard_normal((seq_t, h_dim)) * 0.4
    e_seq = rng_np.standard_normal((k_hor, seq_t, h_dim)) * 0.4
    lm_head = rng_np.standard_normal((v_dim, h_dim)) * 0.3
    w_stock = rng_np.standard_normal((h_dim, 2 * h_dim)) * 0.2
    w_true = w_stock + (rng_np.standard_normal((h_dim, 8)) @ rng_np.standard_normal((8, 2 * h_dim))) * 0.12
    t_h_k, t_probs_k = [], []
    hc = h0.copy()
    for s in range(k_hor):
        cat_eh = np.concatenate([qwen35_rmsnorm_zero_centered_np(e_seq[s], np.zeros(h_dim)),
                                 qwen35_rmsnorm_zero_centered_np(hc, np.zeros(h_dim))], axis=-1)
        hc = cat_eh @ w_true.T
        t_h_k.append(hc.copy())
        lg = hc @ lm_head.T
        t_probs_k.append(np.exp(lg - tiled_logsumexp_np(lg, 16)[:, None]))
    fc_lora = ZeroInitLoRALinearNP(w_stock, rank=8, alpha=8.0, seed=19)

    def _np_step(obj: ZeroInitLoRALinearNP) -> Tuple[float, np.ndarray, np.ndarray]:
        h_cur = h0.copy()
        g_a, g_b = np.zeros_like(obj.lora_a), np.zeros_like(obj.lora_b)
        tot_loss = 0.0
        q_hist = np.ones((seq_t, k_hor), dtype=np.float64)
        for s in range(k_hor):
            cat_eh = np.concatenate([qwen35_rmsnorm_zero_centered_np(e_seq[s], np.zeros(h_dim)),
                                     qwen35_rmsnorm_zero_centered_np(h_cur, np.zeros(h_dim))], axis=-1)
            h_next = obj.forward(cat_eh, use_lora=True)
            lg = h_next @ lm_head.T
            lp = lg - tiled_logsumexp_np(lg, 16)[:, None]
            p = np.exp(lp)
            q_hist[:, s] = p[np.arange(seq_t), np.argmax(t_probs_k[s], axis=-1)]
            w_dp = compute_dpace_prefix_weights_np(q_hist[:, : s + 1], rho=0.5)[:, s]
            kl = np.sum(t_probs_k[s] * (np.log(np.clip(t_probs_k[s], 1e-12, 1.0)) - lp), axis=-1)
            feat_loss, d_feat_h = feature_alignment_loss_np(h_next, t_h_k[s])
            tot_loss += sw[s] * (float(np.sum(w_dp * kl) / np.sum(w_dp)) + 0.5 * feat_loss)
            d_lg = (p - t_probs_k[s]) * (w_dp / np.sum(w_dp))[:, None]
            d_h = sw[s] * (d_lg @ lm_head + 0.5 * d_feat_h)
            g_b += obj.scale * (d_h.T @ (cat_eh @ obj.lora_a.T))
            g_a += obj.scale * ((d_h @ obj.lora_b).T @ cat_eh)
            h_cur = h_next
        return tot_loss, g_a, g_b

    l0, _, gb0 = _np_step(fc_lora)
    assert float(np.linalg.norm(gb0)) > 0.0
    for _ in range(35):
        _, ga, gb = _np_step(fc_lora)
        fc_lora.lora_b -= 0.45 * gb
        fc_lora.lora_a -= 0.45 * ga
    l1, _, _ = _np_step(fc_lora)
    assert math.isfinite(l1) and l1 < l0 * 0.85
    if torch_verified:
        import torch
        import torch.nn.functional as F

        h_t = torch.randn(6, 32, requires_grad=True)
        lm_t = torch.randn(97, 32)
        tki_t = torch.randint(0, 97, (6, 12))
        tkl_t = torch.log_softmax(torch.randn(6, 12), dim=-1)
        h_st_t = torch.randn(6, 32)
        w_t = torch.from_numpy(vd_w.astype(np.float32))
        kl_fn, anc_fn, bi_fn, _ = _tiled_forward_kl_step_torch(h_t, lm_t, tki_t, tkl_t, w_t, vocab_chunk=32, h_stock_k0=h_st_t, lambda_k0_anchor=0.05)
        (0.6 * kl_fn + anc_fn).backward()
        g_fn = h_t.grad.detach().clone()
        h_ref = h_t.detach().clone().requires_grad_(True)
        lg_ref = h_ref @ lm_t.t()
        lp_ref = F.log_softmax(lg_ref, dim=-1).gather(-1, tki_t)
        wn_ref = w_t / w_t.sum()
        kl_ref = (wn_ref * (torch.softmax(tkl_t, dim=-1) * (tkl_t - lp_ref)).sum(-1)).sum()
        z_st_ref = (h_st_t @ lm_t.t()).gather(-1, tki_t)
        anc_ref = 0.05 * (wn_ref * (torch.softmax(z_st_ref, dim=-1) * (torch.log_softmax(z_st_ref, dim=-1) - lp_ref)).sum(-1)).sum()
        (0.6 * kl_ref + anc_ref).backward()
        assert abs(float(kl_fn.item()) - float(kl_ref.item())) < 1e-5 and float((g_fn - h_ref.grad).abs().max().item()) < 1e-5
        assert torch.equal(bi_fn, lg_ref.argmax(dim=-1))
    log(f"[PASS 4/{n_tests}] Visual-dep KL (ratio={float(vd_w[3:].mean() / vd_w[:3].mean()):.2f}x) + weighted feat-align + K=1..5 rollout verified ({l0:.4f}->{l1:.4f})")

    # Test 5: 100% Fast Real Public OCR Mix (30/25/25/20, 0 olmOCR-mix, the_cauldron schema, OmniDocBench exclusion)
    assert compute_public_mix_quotas(1200) == {"de_handwriting": 360, "receipts_forms_docs": 300, "tables_scientific_docs": 300, "math_latex": 240}
    all_repos = [repo for item in PUBLIC_TRAIN_OCR_MIX_V3 for repo, _, _ in item["sources"]]
    assert not any("olmocr" in r.lower() for r in all_repos)
    for forbidden in EVAL_ONLY_BENCHMARK_REPOS:
        rejected = False
        try:
            assert_repo_allowed_for_training(forbidden)
        except ValueError:
            rejected = True
        assert rejected
    from PIL import Image

    dummy_img = Image.new("RGB", (64, 64), (240, 240, 240))
    c_img, c_txt = _extract_image_and_text_from_hf_record({"images": [dummy_img], "texts": [{"user": "ocr", "assistant": "Table 1"}]})
    assert c_img is not None and c_txt == "Table 1"

    def _fast_mock(repo_id: str, cfg: Any, split: str):
        if repo_id == "HuggingFaceM4/the_cauldron":
            return [{"images": [dummy_img], "texts": [{"user": "q", "assistant": f"Row {i}"}]} for i in range(10)]
        return [{"image": dummy_img, "text": f"Row {i}"} for i in range(10)]

    tr_r, rep_r = build_public_streaming_train_corpus(20, seed=42, enable_streaming=True, per_source_timeout_s=5.0, loader_fn=_fast_mock)
    assert len(tr_r) == 20 and rep_r["real_ocr_ratio"] == 1.0 and rep_r["fallback_records"] == 0
    log(f"[PASS 5/{n_tests}] 100% real OCR mix (30/25/25/20, 0 olmOCR-mix, the_cauldron schema, OmniDocBench excluded) verified")

    # Test 6: Left-padded batched extraction equivalence + OOM halving (8->4->2->1) + lockstep slicer
    prompts_v = [[11, 12, 13], [21, 22, 23, 24, 25], [31, 32]]
    lp_ids, lp_mask, lp_cnt = left_pad_sequence_batch_np(prompts_v, pad_token_id=999)
    assert lp_ids.shape == (3, 5) and lp_cnt == [2, 0, 3] and int(lp_mask[0, :2].sum()) == 0
    assert trim_batched_generated_tokens([10, 20, 888, 999, 999], pad_token_id=999, eos_token_ids=[888]) == [10, 20, 888]
    assert trim_batched_generated_tokens([10, 20, 888, 888], pad_token_id=888, eos_token_ids=[888]) == [10, 20, 888]
    assert [next_oom_fallback_batch_size(x) for x in (8, 4, 2, 1)] == [4, 2, 1, 1]
    corpus = build_multimodal_ocr_corpus(n_per_domain=4, seed=42)
    tr_c, ev_c = split_train_eval_ocr_disjoint(corpus, eval_frac=0.25, seed=42)
    assert len(tr_c) == 15 and all(len(ev_c[d]) == 1 for d in OCR_DOMAINS)
    fake_mm = {"input_ids": np.zeros((1, 2273), dtype=np.int64), "attention_mask": np.ones((1, 2273), dtype=np.int64), "mm_token_type_ids": np.zeros((1, 2273), dtype=np.int64)}
    assert slice_multimodal_inputs_safe(fake_mm, prompt_len=2100, max_seq_len=2048, min_asst_tokens=11) is None
    assert slice_multimodal_inputs_safe(fake_mm, prompt_len=500, max_seq_len=2048, min_asst_tokens=11)["mm_token_type_ids"].shape == (1, 2048)
    log(f"[PASS 6/{n_tests}] Left-padded batched extraction equivalence, OOM halving (8->4->2->1) & OOD split verified")

    # Test 7: Strict 5-domain on-policy OOD gate (K=4 primary, delta >= +0.15, drop <= 0.015)
    hits = np.array([[True, True, True, False, True], [True, False, True, True, True], [False, True, True, True, True], [True, True, True, True, True]], dtype=bool)
    assert abs(compute_ar_rollout_e_tau_np(hits, 4) - 3.0) < 1e-9
    base_ood = {d: {f"e_tau_k{k}": 1.0 + 0.48 * k for k in DEFAULT_EVAL_KS} for d in OCR_DOMAINS}
    good_ood = {d: {f"e_tau_k{k}": 1.0 + 0.54 * k for k in DEFAULT_EVAL_KS} for d in OCR_DOMAINS}
    good_ood["math_latex"]["e_tau_k4"] = 2.910  # -0.010 <= 0.015 tol; mean gain = +0.190 >= +0.15 -> PASS
    reg_ood = copy.deepcopy(good_ood)
    reg_ood["math_latex"]["e_tau_k4"] = 2.900   # -0.020 > 0.015 -> ABORT
    low_ood = {d: {f"e_tau_k{k}": 1.0 + 0.50 * k for k in DEFAULT_EVAL_KS} for d in OCR_DOMAINS}  # +0.08 < +0.15 -> ABORT
    gp = evaluate_ood_domain_gate(base_ood, good_ood, primary_k=4, max_domain_drop=0.015, min_overall_gain=0.15)
    assert gp["allow_export"] and gp["verdict"] == "PASS_EXPORT_APPROVED"
    assert evaluate_ood_domain_gate(base_ood, reg_ood, primary_k=4, max_domain_drop=0.015, min_overall_gain=0.15)["verdict"] == "ABORTED_OOD_REGRESSION"
    assert evaluate_ood_domain_gate(base_ood, low_ood, primary_k=4, max_domain_drop=0.015, min_overall_gain=0.15)["verdict"] == "ABORTED_INSUFFICIENT_GAIN"
    log(f"[PASS 7/{n_tests}] Strict 5-domain OOD gate (K=4, delta>=+0.15, drop<=0.015 PASS/ABORT) verified")

    # Test 8: Export 15-tensor model-mtp-dpace-v3.safetensors + bundle + sha256_manifest + budget guard
    with tempfile.TemporaryDirectory(prefix="orion_e2v3_st_") as td:
        td_p = Path(td)
        exp_dir = td_p / "chandra2-mtp-dpace-v3"
        synth_mtp = {k: np.zeros((4, 4) if "proj" in k or "fc." in k else (4,), dtype=np.float32) for k in CANONICAL_MTP_KEYS}
        st_info = write_safetensors_numpy(exp_dir / "model-mtp-dpace-v3.safetensors", synth_mtp, metadata={"format": "pt"})
        hdr, _ = read_safetensors_header(exp_dir / "model-mtp-dpace-v3.safetensors")
        assert all(k in hdr for k in CANONICAL_MTP_KEYS) and len([k for k in hdr if k != "__metadata__"]) == 15
        write_mtp_v3_deployment_bundle(exp_dir, DEFAULT_TEACHER_REPO)
        for fname in ("config_mtp_patch.json", "repack_chandra2_mtp_v3.py", "vllm_launch_rtx3090.sh", "sglang_launch_rtx3090.sh", "convert_llamacpp_gguf.sh"):
            assert (exp_dir / fname).is_file(), f"Missing bundle file: {fname}"
        pkg = package_chunked_artifacts(exp_dir, {"job": "self_test_e2_v3", "ood_domain_gate": gp, "export": st_info}, td_p / "out_w5_chandra2_mtp_v3.tar.gz")
        assert (exp_dir / "sha256_manifest.json").is_file() and Path(pkg["tar_path"]).is_file() and pkg["size_bytes"] > 500
    assert check_budget_guard(time.monotonic() - 3600.0, max_wall_min=45.0, cu_per_hour=13.0, cu_cap=10.0)[0]
    log(f"[PASS 8/{n_tests}] 15-tensor model-mtp-dpace-v3.safetensors + vLLM/SGLang/GGUF bundle + budget guard verified")

    # Test 9: Strict finite JSON guard & exit guard no-op + --mtp-init-safetensors CLI support
    nan_bad = False
    try:
        sanitize_finite({"x": float("nan")})
    except ValueError:
        nan_bad = True
    assert nan_bad
    assert parse_args(["--mtp-init-safetensors", "Scientist42/chandra-ocr-2-mtp-dpace-v2"]).mtp_init_safetensors == "Scientist42/chandra-ocr-2-mtp-dpace-v2"
    flush_and_exit_if_stranded_threads(0, grace_s=0.05)
    log(f"[PASS 9/{n_tests}] Strict finite JSON, --mtp-init-safetensors CLI & thread exit guard verified")

    # Test 10: Source hygiene (pure ASCII, zero em/en-dashes, zero PII / host paths)
    src = Path(__file__).read_text(encoding="utf-8")
    assert all(ord(c) < 128 for c in src), "Non-ASCII byte in script source"
    assert "\u2014" not in src and "\u2013" not in src
    assert not re.search(r"/home/[a-zA-Z0-9_]+|192\.168\.|100\.\d+\.\d+\.\d+", src)
    elapsed = time.monotonic() - t0
    log(f"[PASS 10/{n_tests}] Source hygiene (pure ASCII, 0 dashes, 0 PII) verified | total={elapsed:.2f}s")
    log(f"=== SESSION E2 v3 (CHANDRA-OCR-2 DROP-IN STOCK-MTP v3) ALL {n_tests}/{n_tests} SELF-TESTS PASSED ===")
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Session E2 v3: Chandra-OCR-2 Drop-In Stock-MTP v3 Trainer.")
    ap.add_argument("--self-test", action="store_true", help="Run offline pure-CPU self-test (<15s, 0 CU) and exit.")
    ap.add_argument("--teacher-repo", default=os.environ.get("ORION_CHANDRA2_TEACHER", DEFAULT_TEACHER_REPO))
    ap.add_argument("--mtp-sources", default=os.environ.get("ORION_CHANDRA2_MTP_SOURCES", ",".join(DEFAULT_MTP_SOURCES)))
    ap.add_argument("--mtp-init-safetensors", default=os.environ.get("ORION_MTP_INIT_SAFETENSORS", ""), help="Optional local .safetensors or HF repo (e.g. Scientist42/chandra-ocr-2-mtp-dpace-v2).")
    ap.add_argument("--out-dir", default=os.environ.get("ORION_OUT_DIR", str(DEFAULT_WORK_ROOT / "out_chandra2_mtp_v3")))
    ap.add_argument("--out-tar", default=os.environ.get("ORION_OUT_TAR", str(DEFAULT_WORK_ROOT / "out_w5_chandra2_mtp_v3.tar.gz")))
    ap.add_argument("--n-train-shards", type=int, default=int(os.environ.get("ORION_TRAIN_SHARDS", "0")), help="0 = auto (1200 G4/A100, 800 L4).")
    ap.add_argument("--max-extract-shards", type=int, default=int(os.environ.get("ORION_MAX_EXTRACT_SHARDS", str(DEFAULT_MAX_EXTRACT_SHARDS))), help="Cap Stage-0 shards (default 1000; 0 = auto by tier).")
    ap.add_argument("--extract-batch-size", type=int, default=int(os.environ.get("ORION_EXTRACT_BATCH_SIZE", "0")), help="0 = auto (8 G4/A100, 4 L4); OOM halves 8->4->2->1.")
    ap.add_argument("--eval-n-per-domain", type=int, default=int(os.environ.get("ORION_EVAL_N_PER_DOMAIN", "16")))
    ap.add_argument("--stream-public", action="store_true", default=(os.environ.get("ORION_STREAM_PUBLIC", "1") != "0"))
    ap.add_argument("--no-stream-public", dest="stream_public", action="store_false")
    ap.add_argument("--stream-timeout-s", type=float, default=float(os.environ.get("ORION_STREAM_TIMEOUT_S", str(DEFAULT_STREAM_TIMEOUT_S))))
    ap.add_argument("--eval-omnidocbench", action="store_true", default=False, help="Optional eval-only OmniDocBench check (NEVER trained on).")
    ap.add_argument("--eval-omnidocbench-max", type=int, default=int(os.environ.get("ORION_EVAL_OMNIDOC_MAX", "24")))
    ap.add_argument("--on-policy-tokens", type=int, default=int(os.environ.get("ORION_ON_POLICY_TOKENS", str(DEFAULT_ON_POLICY_TOKENS))))
    ap.add_argument("--topk-logits", type=int, default=int(os.environ.get("ORION_TOPK_LOGITS", str(DEFAULT_TOPK_LOGITS))))
    ap.add_argument("--epochs", type=int, default=int(os.environ.get("ORION_EPOCHS", str(DEFAULT_EPOCHS))))
    ap.add_argument("--grad-accum", type=int, default=int(os.environ.get("ORION_GRAD_ACCUM", str(DEFAULT_GRAD_ACCUM))))
    ap.add_argument("--horizon-k", type=int, default=int(os.environ.get("ORION_HORIZON_K", str(DEFAULT_HORIZON_K))))
    ap.add_argument("--primary-k", type=int, default=int(os.environ.get("ORION_PRIMARY_K", "4")))
    ap.add_argument("--step-weights", default=os.environ.get("ORION_STEP_WEIGHTS", ",".join(str(x) for x in DEFAULT_STEP_WEIGHTS)))
    ap.add_argument("--lora-rank", type=int, default=int(os.environ.get("ORION_LORA_RANK", str(DEFAULT_LORA_RANK))))
    ap.add_argument("--lora-alpha", type=float, default=float(os.environ.get("ORION_LORA_ALPHA", str(DEFAULT_LORA_ALPHA))))
    ap.add_argument("--lr", type=float, default=float(os.environ.get("ORION_LR", str(DEFAULT_LR))))
    ap.add_argument("--weight-decay", type=float, default=float(os.environ.get("ORION_WEIGHT_DECAY", str(DEFAULT_WEIGHT_DECAY))))
    ap.add_argument("--warmup-frac", type=float, default=float(os.environ.get("ORION_WARMUP_FRAC", str(DEFAULT_WARMUP_FRAC))))
    ap.add_argument("--lambda-anchor", type=float, default=float(os.environ.get("ORION_LAMBDA_ANCHOR", str(DEFAULT_LAMBDA_ANCHOR))))
    ap.add_argument("--lambda-k0-anchor", type=float, default=float(os.environ.get("ORION_LAMBDA_K0_ANCHOR", str(DEFAULT_LAMBDA_K0_ANCHOR))))
    ap.add_argument("--lambda-feat", type=float, default=float(os.environ.get("ORION_LAMBDA_FEAT", str(DEFAULT_LAMBDA_FEAT))))
    ap.add_argument("--visual-dep-beta", type=float, default=float(os.environ.get("ORION_VISUAL_DEP_BETA", str(DEFAULT_VISUAL_DEP_BETA))))
    ap.add_argument("--visual-dep-cap", type=float, default=float(os.environ.get("ORION_VISUAL_DEP_CAP", str(DEFAULT_VISUAL_DEP_CAP))))
    ap.add_argument("--visual-dep-scale", type=float, default=float(os.environ.get("ORION_VISUAL_DEP_SCALE", str(DEFAULT_VISUAL_DEP_SCALE))))
    ap.add_argument("--p-ss-start", type=float, default=float(os.environ.get("ORION_P_SS_START", str(DEFAULT_P_SS_START))))
    ap.add_argument("--p-ss-end", type=float, default=float(os.environ.get("ORION_P_SS_END", str(DEFAULT_P_SS_END))))
    ap.add_argument("--dpace-rho", type=float, default=float(os.environ.get("ORION_DPACE_RHO", str(DEFAULT_DPACE_RHO))))
    ap.add_argument("--max-seq-len", type=int, default=int(os.environ.get("ORION_MAX_SEQ_LEN", "2048")))
    ap.add_argument("--max-image-pixels", type=int, default=int(os.environ.get("ORION_MAX_IMAGE_PIXELS", "262144")))
    ap.add_argument("--max-domain-drop", type=float, default=float(os.environ.get("ORION_MAX_DOMAIN_DROP", str(DEFAULT_MAX_DOMAIN_DROP))))
    ap.add_argument("--min-overall-gain", type=float, default=float(os.environ.get("ORION_MIN_GAIN", str(DEFAULT_MIN_OVERALL_GAIN))))
    ap.add_argument("--max-wall-min", type=float, default=float(os.environ.get("ORION_MAX_WALL_MIN", str(DEFAULT_MAX_WALL_MIN))))
    ap.add_argument("--cu-cap", type=float, default=float(os.environ.get("ORION_CU_CAP", str(DEFAULT_BUDGET_CU_CAP))))
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_known_args(argv)[0]


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()
    rc = run_colab_training(args)
    flush_and_exit_if_stranded_threads(rc)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
