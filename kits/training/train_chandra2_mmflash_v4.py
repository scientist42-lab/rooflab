#!/usr/bin/env python3
"""
Workstation Orion Wave 5 - Session E1 v4: Chandra-OCR-2 MMFlash v4 Endboss Block-Diffusion Drafter
(Warm-Start from Scientist42/chandra-ocr-2-mmflash-dpace-v3 + 2,400 Real Public OCR Mix +
Batched On-Policy 256-Tok Extraction + 2-Stage Anti-Forgetting Training: Stage-1 Zero-Init LoRA r=64
-> IEEE FP32 Merge -> Stage-2 Full-Weight Cosine + Step-0 v3 KL-Anchor + EMA decay=0.995).

Target hardware:
  - Training: Colab Blackwell G4-96GB (up to 1800 shards) / A100-80GB (1200 shards) /
    L4-24GB (800 shards), or local RTX 3090 (24 GiB sm_86).
  - Serving: Drop-in merged 58-tensor BF16 `model.safetensors` (`chandra2-mmflash-v4`, ~1.02 GiB,
    0 B extra VRAM vs v3) for vLLM (`--speculative-config method=dflash`) and SGLang
    (`--speculative-algorithm DFLASH`) in BF16 (RTX 3090 sm_86) or FP8 (RTX 4090 / H100).

Key Upgrades Over Session E1 v3b (`train_chandra2_mmflash_v3.py`, 5.4250 @ B=16, 4.5026 @ B=8):
  1. Warm-Start From Live v3 (`Scientist42/chandra-ocr-2-mmflash-dpace-v3`, fallback v1 / FSCCS):
     - Strict-loads all 58 canonical DFlash tensors (`missing=0, unexpected=0`) and never copies
       legacy `*_summary.json` / `*_report.md` files into the exported `chandra2-mmflash-v4` bundle.
  2. Scaled 100% Real Public OCR Mix (`2,400` real records, 0 synthetic fallback):
     - `30%` `de_handwriting` (boosted to lift `de_docs` and `handwriting_forms`!)
     - `25%` `tables_scientific_docs` (`HuggingFaceM4/the_cauldron` + `pubtabnet_html` fallbacks)
     - `25%` `receipts_forms_docs` (`cord-v2` + `DocumentVQA` + `synthdog-en`)
     - `20%` `math_latex` (`LaTeX-OCR-dataset` + fallbacks)
     - Strictly excludes `OmniDocBench` / `Real5-OmniDocBench` / `olmOCR-bench`.
  3. Batched Left-Padded On-Policy Extraction (`--on-policy-tokens 256` = 16 full B=16 blocks/page):
     - `--extract-batch-size 0` auto `8` on G4/A100 (`4` on L4) with OOM halving (`8->4->2->1`),
       auto `--max-extract-shards` (`1800` G4 / `1200` A100 / `800` L4), zero pad leakage.
  4. 2-Stage Anti-Forgetting Training (Unlocks Full 547M Capacity Without Regression):
     - Stage 1 (2 epochs): Zero-Init Residual LoRA `r=64, alpha=64, B=0` across all 36 linear
       projections (`lr=1.5e-4`, `grad_accum=2`), merged cleanly in exact IEEE FP32
       (`allow_tf32=False`, `autocast(dev.type, enabled=False)`, `max_abs_diff < 1e-4`) into 58 tensors.
     - Stage 2 (3 epochs): Full-weight FP32-master BF16-autocast cosine (`lr=1.2e-5`,
       `weight_decay=0.01`, `grad_accum=2`, `8` blocks/doc, `75/25` `B=16/B=8` schedule) with
       frozen Step-0 v3 KL-Anchor (`lambda_v3_anchor=0.08`) + EMA (`decay=0.995`) +
       MMFlash Visual-Dependence KL (`beta=2.0`, `cap=4.0`, mean=1.0) + AngelSpec D-PACE (`rho=0.5`).
     - Unified Best-Epoch Selection tracks best non-regressing 58-tensor state across Stage 1,
       Stage 2 raw, and Stage 2 EMA.
  5. Strict 5-Domain Dual-Block On-Policy OOD Gate:
     - `PASS_EXPORT_APPROVED` iff `mean_delta_b16 >= +0.20` over Step-0 v3 baseline,
       `drop_b16 <= 0.02`, AND `drop_b8 <= 0.03` across all 5 unseen OCR domains.

Usage:
  Pure-CPU self-test (0 CU, 0 GPU, < 15s):
    python3 -B -W error train_chandra2_mmflash_v4.py --self-test

  Colab G4/A100/L4 or RTX 3090 training run:
    python3 train_chandra2_mmflash_v4.py --out-dir ./out_chandra2_mmflash_v4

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
import shutil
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
DEFAULT_MMFLASH_SOURCES: Tuple[str, ...] = (
    "Scientist42/chandra-ocr-2-mmflash-dpace-v3",
    "Scientist42/chandra-ocr-2-mmflash-dpace",
    "FSCCS/Qwen3.5-4B-MMFlash",
)
DEFAULT_TARGET_LAYER_IDS: Tuple[int, ...] = (1, 8, 15, 22, 29)
DEFAULT_DFLASH_LAYERS = 5
DEFAULT_BLOCK_SIZE_SCHEDULE: Tuple[int, ...] = (16, 16, 16, 8)  # 75% B=16 + 25% B=8
DEFAULT_EVAL_BLOCK_SIZES: Tuple[int, ...] = (8, 16)
DEFAULT_PRIMARY_BLOCK_SIZE = 16

DEFAULT_STAGE1_EPOCHS = 2
DEFAULT_STAGE1_LORA_RANK = 64
DEFAULT_STAGE1_LORA_ALPHA = 64.0
DEFAULT_STAGE1_LR = 1.5e-4
DEFAULT_STAGE1_LAMBDA_LORA = 1.0e-5

DEFAULT_STAGE2_EPOCHS = 3
DEFAULT_STAGE2_LR = 1.2e-5
DEFAULT_EMA_DECAY = 0.995
DEFAULT_GRAD_ACCUM = 2
DEFAULT_WEIGHT_DECAY = 0.01
DEFAULT_WARMUP_FRAC = 0.10
DEFAULT_DPACE_RHO = 0.5
DEFAULT_VISUAL_DEP_BETA = 2.0
DEFAULT_VISUAL_DEP_CAP = 4.0
DEFAULT_VISUAL_DEP_SCALE = 1.0
DEFAULT_LAMBDA_V3_ANCHOR = 0.08
DEFAULT_ON_POLICY_TOKENS = 256
DEFAULT_TOPK_LOGITS = 32
DEFAULT_BLOCKS_PER_DOC = 8
DEFAULT_MAX_DOMAIN_DROP_B16 = 0.02
DEFAULT_MAX_DOMAIN_DROP_B8 = 0.03
DEFAULT_MIN_OVERALL_GAIN_B16 = 0.20
DEFAULT_STREAM_TIMEOUT_S = 30.0
DEFAULT_MAX_WALL_MIN = 55.0
DEFAULT_BUDGET_CU_CAP = 14.0
CHUNK_MAX_BYTES = 28 * 1024 * 1024

DEFAULT_OCR_PROMPT = (
    "Convert this document page into clean GitHub-flavored Markdown "
    "preserving all text, HTML tables, form fields, and LaTeX math equations exactly."
)

# Exact allowlist of HF model config/code files copied from warm-start dir (excludes legacy *_summary.json / *_report.md!)
ALLOWED_WARMSTART_METADATA_FILES: Tuple[str, ...] = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
)


def canonical_dflash_keys(n_layers: int = DEFAULT_DFLASH_LAYERS) -> Tuple[str, ...]:
    keys: List[str] = ["fc.weight", "hidden_norm.weight", "norm.weight"]
    for il in range(int(n_layers)):
        p = f"layers.{il}"
        keys.extend([
            f"{p}.input_layernorm.weight",
            f"{p}.self_attn.q_proj.weight",
            f"{p}.self_attn.k_proj.weight",
            f"{p}.self_attn.v_proj.weight",
            f"{p}.self_attn.o_proj.weight",
            f"{p}.self_attn.q_norm.weight",
            f"{p}.self_attn.k_norm.weight",
            f"{p}.post_attention_layernorm.weight",
            f"{p}.mlp.gate_proj.weight",
            f"{p}.mlp.up_proj.weight",
            f"{p}.mlp.down_proj.weight",
        ])
    return tuple(keys)


CANONICAL_DFLASH_58_KEYS: Tuple[str, ...] = canonical_dflash_keys(DEFAULT_DFLASH_LAYERS)
assert len(CANONICAL_DFLASH_58_KEYS) == 58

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

# Scaled 100% Real Public OCR Mix (2,400 docs default; 30% de_handwriting boosted!)
PUBLIC_TRAIN_OCR_MIX_V4: Tuple[Dict[str, Any], ...] = (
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
        "bucket": "tables_scientific_docs",
        "weight": 0.25,
        "target_domain": "tables_html",
        "split_across_primary": 5,
        "sources": (
            ("HuggingFaceM4/the_cauldron", "docvqa", "train"),
            ("HuggingFaceM4/the_cauldron", "infographicvqa", "train"),
            ("HuggingFaceM4/the_cauldron", "tabmwp", "train"),
            ("HuggingFaceM4/the_cauldron", "chartqa", "train"),
            ("HuggingFaceM4/the_cauldron", "rendered_text", "train"),
            ("vikp/pubtabnet_html", None, "train"),
            ("apoidea/pubtabnet-html", None, "train"),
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
    print(f"[{ts}] [w5-chandra2-mmflash-v4] {msg}", flush=True)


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
    """Tier profile: 1800 shards on G4-96GB, 1200 on A100-40/80GB, 800 on L4-24GB."""
    vm = int(vram_mib)
    if vm >= 88000:
        return {
            "tier": "blackwell_g4_96gb",
            "grad_ckpt": False,
            "grad_accum": DEFAULT_GRAD_ACCUM,
            "vocab_chunk": 8192,
            "cu_per_hour": 13.0,
            "default_train_shards": 2400,
            "default_max_extract_shards": 1800,
            "default_extract_bs": 8,
            "ema_on_cpu": False,
        }
    if vm >= 70000:
        return {
            "tier": "a100_80gb",
            "grad_ckpt": False,
            "grad_accum": DEFAULT_GRAD_ACCUM,
            "vocab_chunk": 8192,
            "cu_per_hour": 13.0,
            "default_train_shards": 2400,
            "default_max_extract_shards": 1200,
            "default_extract_bs": 8,
            "ema_on_cpu": False,
        }
    if vm >= 36000:
        return {
            "tier": "a100_40gb",
            "grad_ckpt": False,
            "grad_accum": DEFAULT_GRAD_ACCUM,
            "vocab_chunk": 8192,
            "cu_per_hour": 11.8,
            "default_train_shards": 2400,
            "default_max_extract_shards": 1200,
            "default_extract_bs": 8,
            "ema_on_cpu": False,
        }
    if vm >= 20000:
        return {
            "tier": "l4_24gb",
            "grad_ckpt": True,
            "grad_accum": DEFAULT_GRAD_ACCUM,
            "vocab_chunk": 4096,
            "cu_per_hour": 5.0,
            "default_train_shards": 1200,
            "default_max_extract_shards": 800,
            "default_extract_bs": 4,
            "ema_on_cpu": True,
        }
    return {
        "tier": "cpu_fallback",
        "grad_ckpt": False,
        "grad_accum": DEFAULT_GRAD_ACCUM,
        "vocab_chunk": 2048,
        "cu_per_hour": 0.0,
        "default_train_shards": 64,
        "default_max_extract_shards": 64,
        "default_extract_bs": 1,
        "ema_on_cpu": True,
    }


def assert_repo_allowed_for_training(repo_id: str) -> None:
    low = str(repo_id).strip().lower()
    for tok in EVAL_ONLY_FORBIDDEN_TOKENS:
        if tok in low:
            raise ValueError(f"Training forbidden on eval-only benchmark repo: {repo_id!r}")


def parse_block_size_schedule(raw: Sequence[int] | str) -> Tuple[int, ...]:
    if isinstance(raw, str):
        vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    else:
        vals = [int(x) for x in raw]
    if not vals or any(v < 2 or v > 64 for v in vals):
        raise ValueError(f"Invalid block-size schedule: {vals}")
    return tuple(vals)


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


def flush_and_exit_if_stranded_threads(exit_code: int, grace_s: float = 1.5) -> None:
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


def should_copy_warmstart_file(filename: str) -> bool:
    """Allow only clean HF model config/code files; NEVER copy legacy *_summary.json / *_report.md / scripts."""
    name = str(filename)
    if name in ALLOWED_WARMSTART_METADATA_FILES:
        return True
    if name.endswith(".py") and not name.startswith("repack_"):
        return True
    return False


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


def compute_public_mix_quotas(total_shards: int, mix: Sequence[Mapping[str, Any]] = PUBLIC_TRAIN_OCR_MIX_V4) -> Dict[str, int]:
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
    quotas = compute_public_mix_quotas(total_shards, PUBLIC_TRAIN_OCR_MIX_V4)
    rng = random.Random(seed)
    records: List[Dict[str, Any]] = []
    source_stats: Dict[str, Dict[str, int]] = {}
    real_total = 0
    fallback_total = 0

    fallback_doms = {
        "de_handwriting": ("handwriting_forms", "de_docs"),
        "tables_scientific_docs": ("tables_html", "en_papers"),
        "receipts_forms_docs": ("de_docs", "en_papers"),
        "math_latex": ("math_latex",),
    }

    synth_cursor = 10000
    for item in PUBLIC_TRAIN_OCR_MIX_V4:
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
# 4. Zero-Init LoRA, EMA Shadow Weights, Visual-Dep KL, D-PACE & Dual OOD Gate
# ---------------------------------------------------------------------------


def compute_dpace_prefix_weights_np(q_probs: np.ndarray, rho: float = DEFAULT_DPACE_RHO) -> np.ndarray:
    q = np.asarray(q_probs, dtype=np.float64)
    if q.ndim < 1 or q.shape[-1] == 0:
        raise ValueError(f"Expected non-empty block axis, got shape={q.shape}")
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


def lora_frobenius_sq_fast_np(lora_a: np.ndarray, lora_b: np.ndarray, scale: float) -> float:
    a = np.asarray(lora_a, dtype=np.float64)
    b = np.asarray(lora_b, dtype=np.float64)
    return float((float(scale) ** 2) * np.sum((b.T @ b) * (a @ a.T)))


class ZeroInitLoRALinearNP:
    def __init__(self, base_weight: np.ndarray, rank: int = DEFAULT_STAGE1_LORA_RANK, alpha: float = DEFAULT_STAGE1_LORA_ALPHA, seed: int = 42) -> None:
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


def ema_update_np(shadow: np.ndarray, current: np.ndarray, decay: float = DEFAULT_EMA_DECAY) -> np.ndarray:
    """Exact EMA step: shadow <- decay * shadow + (1 - decay) * current."""
    d = float(decay)
    if not math.isfinite(d) or d < 0.0 or d >= 1.0:
        raise ValueError(f"Invalid EMA decay={decay}")
    return d * np.asarray(shadow, dtype=np.float64) + (1.0 - d) * np.asarray(current, dtype=np.float64)


def select_best_candidate_across_stages(candidates: Sequence[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """Select the globally highest-scoring PASS_EXPORT_APPROVED candidate across Stage 1, Stage 2 raw, and Stage 2 EMA."""
    best: Optional[Dict[str, Any]] = None
    for cand in candidates:
        gate = cand.get("gate") or {}
        if not bool(gate.get("allow_export", False)):
            continue
        score = float(gate.get("mean_cand_e_tau", -1.0))
        if best is None or score > float(best["gate"]["mean_cand_e_tau"]):
            best = dict(cand)
    return best


def build_mmflash_block_mask_np(ctx_len: int, block_size: int, n_blocks: int) -> np.ndarray:
    q_len = int(n_blocks) * int(block_size)
    k_len = int(ctx_len) + q_len
    mask = np.zeros((q_len, k_len), dtype=bool)
    for b in range(int(n_blocks)):
        q0 = b * int(block_size)
        q1 = q0 + int(block_size)
        ctx_vis = min(int(ctx_len), max(1, (b + 1) * int(block_size)))
        mask[q0:q1, :ctx_vis] = True
        mask[q0:q1, int(ctx_len) + q0 : int(ctx_len) + q1] = True
    return mask


def compute_block_e_tau_np(token_matches: np.ndarray, block_size: int) -> float:
    m = np.asarray(token_matches, dtype=bool)
    if m.ndim != 2 or m.shape[0] == 0:
        return 1.0
    width = min(int(block_size) - 1, int(m.shape[1]))
    if width <= 0:
        return 1.0
    prefix_alive = np.cumprod(m[:, :width].astype(np.int64), axis=1)
    return float(np.mean(1.0 + np.sum(prefix_alive, axis=1, dtype=np.float64)))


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


def weighted_kl_with_v3_anchor_np(
    h_pred: np.ndarray,
    lm_head_w: np.ndarray,
    p_teacher: np.ndarray,
    weights: np.ndarray,
    *,
    p_v3: Optional[np.ndarray] = None,
    lambda_v3_anchor: float = 0.0,
    vocab_chunk: int = 32,
) -> Tuple[float, float, np.ndarray]:
    hf = np.asarray(h_pred, dtype=np.float64)
    wm = np.asarray(lm_head_w, dtype=np.float64)
    pt = np.asarray(p_teacher, dtype=np.float64)
    w_raw = np.clip(np.asarray(weights, dtype=np.float64), 1e-6, None)
    wn = w_raw / float(np.sum(w_raw))

    z = hf @ wm.T
    lse = tiled_logsumexp_np(z, vocab_chunk=vocab_chunk)
    lp = z - lse[:, None]
    q = np.exp(lp)

    kl_tok = np.sum(pt * (np.log(np.clip(pt, 1e-12, 1.0)) - lp), axis=-1)
    kl_loss = float(np.sum(wn * kl_tok))
    d_z = wn[:, None] * (q - pt)

    anc_loss = 0.0
    lam = float(lambda_v3_anchor)
    if p_v3 is not None and lam > 0.0:
        pv3 = np.asarray(p_v3, dtype=np.float64)
        anc_tok = np.sum(pv3 * (np.log(np.clip(pv3, 1e-12, 1.0)) - lp), axis=-1)
        anc_loss = lam * float(np.sum(wn * anc_tok))
        d_z = d_z + (lam * wn[:, None]) * (q - pv3)

    return kl_loss, anc_loss, d_z @ wm


def evaluate_dual_block_ood_gate(
    base_by_domain: Mapping[str, Mapping[str, Any]],
    cand_by_domain: Mapping[str, Mapping[str, Any]],
    *,
    required_domains: Sequence[str] = OCR_DOMAINS,
    primary_block_size: int = DEFAULT_PRIMARY_BLOCK_SIZE,
    secondary_block_size: int = 8,
    max_domain_drop_b16: float = DEFAULT_MAX_DOMAIN_DROP_B16,
    max_domain_drop_b8: float = DEFAULT_MAX_DOMAIN_DROP_B8,
    min_overall_gain_b16: float = DEFAULT_MIN_OVERALL_GAIN_B16,
) -> Dict[str, Any]:
    """
    Strict 5-domain dual-block on-policy OOD gate for MMFlash v4:
      PASS_EXPORT_APPROVED iff:
        - All 5 unseen OCR domains present.
        - mean_delta_b16 >= +0.20 over Step-0 v3 baseline.
        - drop_b16 <= 0.02 across all 5 domains.
        - drop_b8 <= 0.03 across all 5 domains.
    """
    k_pri = f"e_tau_b{int(primary_block_size)}"
    k_sec = f"e_tau_b{int(secondary_block_size)}"
    per_domain: Dict[str, Any] = {}
    regressed: List[str] = []
    missing: List[str] = []
    base_pri_vals: List[float] = []
    cand_pri_vals: List[float] = []
    base_sec_vals: List[float] = []
    cand_sec_vals: List[float] = []
    check_sec = int(secondary_block_size) > 0 and int(secondary_block_size) != int(primary_block_size)

    for dom in required_domains:
        if dom not in base_by_domain or dom not in cand_by_domain:
            missing.append(dom)
            continue
        b_p = float(base_by_domain[dom].get(k_pri, base_by_domain[dom].get("e_tau", 1.0)))
        c_p = float(cand_by_domain[dom].get(k_pri, cand_by_domain[dom].get("e_tau", 1.0)))
        d_p = c_p - b_p
        ok_p = d_p >= -float(max_domain_drop_b16) - 1e-9
        if not ok_p:
            regressed.append(f"{dom}@B{primary_block_size}({d_p:+.4f})")
        base_pri_vals.append(b_p)
        cand_pri_vals.append(c_p)

        dom_entry: Dict[str, Any] = {
            "base_e_tau": round(b_p, 4),
            "cand_e_tau": round(c_p, 4),
            "delta_e_tau": round(d_p, 4),
            "pass_primary": ok_p,
            "pass": ok_p,
        }
        if check_sec and (k_sec in base_by_domain[dom]) and (k_sec in cand_by_domain[dom]):
            b_s = float(base_by_domain[dom][k_sec])
            c_s = float(cand_by_domain[dom][k_sec])
            d_s = c_s - b_s
            ok_s = d_s >= -float(max_domain_drop_b8) - 1e-9
            if not ok_s:
                regressed.append(f"{dom}@B{secondary_block_size}({d_s:+.4f})")
            base_sec_vals.append(b_s)
            cand_sec_vals.append(c_s)
            dom_entry.update({
                f"base_e_tau_b{secondary_block_size}": round(b_s, 4),
                f"cand_e_tau_b{secondary_block_size}": round(c_s, 4),
                f"delta_e_tau_b{secondary_block_size}": round(d_s, 4),
                "pass_secondary": ok_s,
                "pass": bool(ok_p and ok_s),
            })
        per_domain[dom] = dom_entry

    mean_bp = sum(base_pri_vals) / len(base_pri_vals) if base_pri_vals else 1.0
    mean_cp = sum(cand_pri_vals) / len(cand_pri_vals) if cand_pri_vals else 1.0
    mean_dp = mean_cp - mean_bp

    has_sec = len(base_sec_vals) == len(required_domains) and len(base_sec_vals) > 0
    mean_bs = (sum(base_sec_vals) / len(base_sec_vals)) if has_sec else 1.0
    mean_cs = (sum(cand_sec_vals) / len(cand_sec_vals)) if has_sec else 1.0
    mean_ds = (mean_cs - mean_bs) if has_sec else 0.0

    if missing:
        verdict, allow, reason = "ABORTED_MISSING_DOMAINS", False, f"Missing domains: {missing}"
    elif regressed:
        verdict = "ABORTED_OOD_REGRESSION"
        allow = False
        reason = f"Unseen OCR domain regression (tol_b16={max_domain_drop_b16:.3f}, tol_b8={max_domain_drop_b8:.3f}): {', '.join(regressed)}"
    elif mean_dp < float(min_overall_gain_b16) - 1e-9:
        verdict = "ABORTED_INSUFFICIENT_GAIN"
        allow = False
        reason = f"Mean OOD E[tau]@B{primary_block_size} gain {mean_dp:+.4f} < {min_overall_gain_b16:+.4f}"
    else:
        verdict = "PASS_EXPORT_APPROVED"
        allow = True
        sec_str = f"; B{secondary_block_size} {mean_bs:.4f} -> {mean_cs:.4f} ({mean_ds:+.4f})" if has_sec else ""
        reason = (
            f"All {len(required_domains)} unseen OCR domains passed "
            f"(tol_b16={max_domain_drop_b16:.3f}, tol_b8={max_domain_drop_b8:.3f}): "
            f"B{primary_block_size} {mean_bp:.4f} -> {mean_cp:.4f} ({mean_dp:+.4f}){sec_str}"
        )

    out: Dict[str, Any] = {
        "verdict": verdict,
        "allow_export": allow,
        "reason": reason,
        "primary_block_size": int(primary_block_size),
        "secondary_block_size": int(secondary_block_size),
        "max_domain_drop_b16": float(max_domain_drop_b16),
        "max_domain_drop_b8": float(max_domain_drop_b8),
        "min_overall_gain_b16": float(min_overall_gain_b16),
        "mean_base_e_tau": round(mean_bp, 4),
        "mean_cand_e_tau": round(mean_cp, 4),
        "mean_delta_e_tau": round(mean_dp, 4),
        "per_domain": per_domain,
    }
    if has_sec:
        out[f"mean_base_e_tau_b{secondary_block_size}"] = round(mean_bs, 4)
        out[f"mean_cand_e_tau_b{secondary_block_size}"] = round(mean_cs, 4)
        out[f"mean_delta_e_tau_b{secondary_block_size}"] = round(mean_ds, 4)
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
# 5. PyTorch Native DFlash (Stage-1 LoRA r=64 + Stage-2 Full-Weight + EMA)
# ---------------------------------------------------------------------------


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


def _resolve_qwen35_text_components(vlm_model: Any) -> Tuple[Any, Any, Any]:
    lm_head = getattr(vlm_model, "lm_head", None)
    if lm_head is None and hasattr(vlm_model, "get_output_embeddings"):
        lm_head = vlm_model.get_output_embeddings()
    embed_tokens = vlm_model.get_input_embeddings() if hasattr(vlm_model, "get_input_embeddings") else None

    candidates = [
        getattr(getattr(vlm_model, "model", None), "language_model", None),
        getattr(vlm_model, "language_model", None),
        getattr(vlm_model, "model", None),
        vlm_model,
    ]
    layers = None
    for obj in candidates:
        if obj is not None and hasattr(obj, "layers"):
            layers = obj.layers
            if embed_tokens is None and hasattr(obj, "embed_tokens"):
                embed_tokens = obj.embed_tokens
            break
    if layers is None or embed_tokens is None or lm_head is None:
        raise RuntimeError(
            f"Unable to resolve Qwen3.5 backbone components on {type(vlm_model).__name__} "
            f"(layers={layers is not None}, embed={embed_tokens is not None}, lm_head={lm_head is not None})"
        )
    return layers, embed_tokens, lm_head


def detect_dflash_key_prefix(raw_keys: Sequence[str]) -> str:
    kset = set(raw_keys)
    return "model." if ("model.fc.weight" in kset or "model.layers.0.self_attn.q_proj.weight" in kset) else ""


def build_native_dflash_draft_model_lora(
    cfg: Mapping[str, Any],
    *,
    lora_rank: int = DEFAULT_STAGE1_LORA_RANK,
    lora_alpha: float = DEFAULT_STAGE1_LORA_ALPHA,
):
    """Native DFlashDraftModel with Zero-Init Residual LoRA (r=64) across all 36 linear projections."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    d_cfg = cfg.get("dflash_config") or {}
    hidden_size = int(cfg.get("hidden_size", 2560))
    n_layers = int(cfg.get("num_hidden_layers", DEFAULT_DFLASH_LAYERS))
    n_head = int(cfg.get("num_attention_heads", 16))
    n_kv = int(cfg.get("num_key_value_heads", 4))
    head_dim = int(cfg.get("head_dim", hidden_size // n_head))
    inter_size = int(cfg.get("intermediate_size", 9216))
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    rope_cfg = cfg.get("rope_parameters") or {}
    rope_theta = float(rope_cfg.get("rope_theta", cfg.get("rope_theta", 1000000.0)))
    partial_rot = float(rope_cfg.get("partial_rotary_factor", cfg.get("partial_rotary_factor", 1.0)))
    rotary_dim = max(2, int(head_dim * partial_rot) // 2 * 2)
    t_layers = d_cfg.get("target_layer_ids", cfg.get("target_layer_ids", list(DEFAULT_TARGET_LAYER_IDS)))
    n_tgt_layers = len(t_layers)

    class StandardRMSNorm(nn.Module):
        def __init__(self, dim: int, eps_val: float) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32), requires_grad=False)
            self.eps = float(eps_val)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (xf * rms * self.weight.float()).to(x.dtype)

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

    def _apply_rope(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        x_rot, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
        half = rotary_dim // 2
        idx = torch.arange(0, half, device=x.device, dtype=torch.float32)
        inv_freq = rope_theta ** (-2.0 * idx / float(rotary_dim))
        angles = (pos.to(device=x.device, dtype=torch.float32)[:, None] * inv_freq[None, :])[None, None, :, :]
        cos, sin = torch.cos(angles), torch.sin(angles)
        xf = x_rot.float()
        x1, x2 = xf[..., :half], xf[..., half:]
        rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)
        return torch.cat([rot, x_pass], dim=-1) if x_pass.shape[-1] > 0 else rot

    class DFlashAttentionLoRA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = ZeroInitLoRALinear(hidden_size, n_head * head_dim, lora_rank, lora_alpha)
            self.k_proj = ZeroInitLoRALinear(hidden_size, n_kv * head_dim, lora_rank, lora_alpha)
            self.v_proj = ZeroInitLoRALinear(hidden_size, n_kv * head_dim, lora_rank, lora_alpha)
            self.o_proj = ZeroInitLoRALinear(n_head * head_dim, hidden_size, lora_rank, lora_alpha)
            self.q_norm = StandardRMSNorm(head_dim, eps)
            self.k_norm = StandardRMSNorm(head_dim, eps)

        def forward(self, h_norm: torch.Tensor, ctx_g: torch.Tensor, pos_ctx: torch.Tensor, pos_blk: torch.Tensor, *, use_lora: bool = True) -> torch.Tensor:
            bsz, blk_len, _ = h_norm.shape
            ctx_len = ctx_g.shape[1]
            q = _apply_rope(self.q_norm(self.q_proj(h_norm, use_lora=use_lora).view(bsz, blk_len, n_head, head_dim)).transpose(1, 2), pos_blk)
            k_ctx = _apply_rope(self.k_norm(self.k_proj(ctx_g, use_lora=use_lora).view(bsz, ctx_len, n_kv, head_dim)).transpose(1, 2), pos_ctx)
            k_blk = _apply_rope(self.k_norm(self.k_proj(h_norm, use_lora=use_lora).view(bsz, blk_len, n_kv, head_dim)).transpose(1, 2), pos_blk)
            v_ctx = self.v_proj(ctx_g, use_lora=use_lora).view(bsz, ctx_len, n_kv, head_dim).transpose(1, 2)
            v_blk = self.v_proj(h_norm, use_lora=use_lora).view(bsz, blk_len, n_kv, head_dim).transpose(1, 2)
            k = torch.cat([k_ctx, k_blk], dim=2)
            v = torch.cat([v_ctx, v_blk], dim=2)
            rep = n_head // n_kv
            if rep > 1:
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            return self.o_proj(attn.transpose(1, 2).contiguous().view(bsz, blk_len, n_head * head_dim), use_lora=use_lora)

    class DFlashMLPLoRA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = ZeroInitLoRALinear(hidden_size, inter_size, lora_rank, lora_alpha)
            self.up_proj = ZeroInitLoRALinear(hidden_size, inter_size, lora_rank, lora_alpha)
            self.down_proj = ZeroInitLoRALinear(inter_size, hidden_size, lora_rank, lora_alpha)

        def forward(self, x: torch.Tensor, *, use_lora: bool = True) -> torch.Tensor:
            return self.down_proj(F.silu(self.gate_proj(x, use_lora=use_lora)) * self.up_proj(x, use_lora=use_lora), use_lora=use_lora)

    class DFlashDecoderLayerLoRA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_layernorm = StandardRMSNorm(hidden_size, eps)
            self.self_attn = DFlashAttentionLoRA()
            self.post_attention_layernorm = StandardRMSNorm(hidden_size, eps)
            self.mlp = DFlashMLPLoRA()

        def forward(self, h: torch.Tensor, ctx_g: torch.Tensor, pos_ctx: torch.Tensor, pos_blk: torch.Tensor, use_lora: bool = True) -> torch.Tensor:
            h = h + self.self_attn(self.input_layernorm(h), ctx_g, pos_ctx, pos_blk, use_lora=use_lora)
            h = h + self.mlp(self.post_attention_layernorm(h), use_lora=use_lora)
            return h

    class NativeDFlashDraftModelLoRA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n_layers = int(n_layers)
            self.fc = ZeroInitLoRALinear(n_tgt_layers * hidden_size, hidden_size, lora_rank, lora_alpha)
            self.hidden_norm = StandardRMSNorm(hidden_size, eps)
            self.layers = nn.ModuleList([DFlashDecoderLayerLoRA() for _ in range(n_layers)])
            self.norm = StandardRMSNorm(hidden_size, eps)
            self.use_grad_ckpt = False

        def forward(self, target_hidden: torch.Tensor, noise_embedding: torch.Tensor, pos_ctx: torch.Tensor, pos_blk: torch.Tensor, *, use_lora: bool = True) -> torch.Tensor:
            from torch.utils.checkpoint import checkpoint as ckpt_fn

            ctx_g = self.hidden_norm(self.fc(target_hidden, use_lora=use_lora))
            h = noise_embedding
            for layer in self.layers:
                if self.use_grad_ckpt and self.training and use_lora:
                    h = ckpt_fn(layer, h, ctx_g, pos_ctx, pos_blk, use_lora, use_reentrant=False)
                else:
                    h = layer(h, ctx_g, pos_ctx, pos_blk, use_lora=use_lora)
            return self.norm(h)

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

        def load_base_dflash_weights(self, stripped_sd: Mapping[str, Any]) -> Tuple[List[str], List[str]]:
            cast_sd = {str(k): v.to(torch.float32) for k, v in stripped_sd.items()}
            missing, unexpected = self.load_state_dict(cast_sd, strict=False)
            real_missing = [k for k in missing if not (k.endswith(".lora_a") or k.endswith(".lora_b"))]
            return real_missing, list(unexpected)

        def export_merged_canonical_state_dict(self, *, export_dtype: Any = None, key_prefix: str = "") -> Dict[str, torch.Tensor]:
            target_dt = torch.bfloat16 if export_dtype is None else export_dtype
            out: Dict[str, torch.Tensor] = {}
            lora_map = dict(self.lora_modules())
            sd = self.state_dict()
            for bare_k in canonical_dflash_keys(self.n_layers):
                prefix = bare_k[:-len(".weight")] if bare_k.endswith(".weight") else bare_k
                if prefix in lora_map:
                    w_merged = lora_map[prefix].merged_weight_fp32()
                else:
                    w_merged = sd[bare_k].detach().float()
                out[f"{key_prefix}{bare_k}"] = w_merged.to(target_dt).contiguous().cpu()
            return out

    return NativeDFlashDraftModelLoRA()


def build_native_dflash_draft_model_full(cfg: Mapping[str, Any]):
    """Clean 58-tensor full-weight NativeDFlashDraftModel for Stage-2 FP32-master training and frozen v3 anchor."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    d_cfg = cfg.get("dflash_config") or {}
    hidden_size = int(cfg.get("hidden_size", 2560))
    n_layers = int(cfg.get("num_hidden_layers", DEFAULT_DFLASH_LAYERS))
    n_head = int(cfg.get("num_attention_heads", 16))
    n_kv = int(cfg.get("num_key_value_heads", 4))
    head_dim = int(cfg.get("head_dim", hidden_size // n_head))
    inter_size = int(cfg.get("intermediate_size", 9216))
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    rope_cfg = cfg.get("rope_parameters") or {}
    rope_theta = float(rope_cfg.get("rope_theta", cfg.get("rope_theta", 1000000.0)))
    partial_rot = float(rope_cfg.get("partial_rotary_factor", cfg.get("partial_rotary_factor", 1.0)))
    rotary_dim = max(2, int(head_dim * partial_rot) // 2 * 2)
    t_layers = d_cfg.get("target_layer_ids", cfg.get("target_layer_ids", list(DEFAULT_TARGET_LAYER_IDS)))
    n_tgt_layers = len(t_layers)

    class StandardRMSNorm(nn.Module):
        def __init__(self, dim: int, eps_val: float) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
            self.eps = float(eps_val)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (xf * rms * self.weight.float()).to(x.dtype)

    def _apply_rope(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        x_rot, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
        half = rotary_dim // 2
        idx = torch.arange(0, half, device=x.device, dtype=torch.float32)
        inv_freq = rope_theta ** (-2.0 * idx / float(rotary_dim))
        angles = (pos.to(device=x.device, dtype=torch.float32)[:, None] * inv_freq[None, :])[None, None, :, :]
        cos, sin = torch.cos(angles), torch.sin(angles)
        xf = x_rot.float()
        x1, x2 = xf[..., :half], xf[..., half:]
        rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)
        return torch.cat([rot, x_pass], dim=-1) if x_pass.shape[-1] > 0 else rot

    class DFlashAttention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(hidden_size, n_head * head_dim, bias=False)
            self.k_proj = nn.Linear(hidden_size, n_kv * head_dim, bias=False)
            self.v_proj = nn.Linear(hidden_size, n_kv * head_dim, bias=False)
            self.o_proj = nn.Linear(n_head * head_dim, hidden_size, bias=False)
            self.q_norm = StandardRMSNorm(head_dim, eps)
            self.k_norm = StandardRMSNorm(head_dim, eps)

        def forward(self, h_norm: torch.Tensor, ctx_g: torch.Tensor, pos_ctx: torch.Tensor, pos_blk: torch.Tensor) -> torch.Tensor:
            bsz, blk_len, _ = h_norm.shape
            ctx_len = ctx_g.shape[1]
            q = _apply_rope(self.q_norm(self.q_proj(h_norm).view(bsz, blk_len, n_head, head_dim)).transpose(1, 2), pos_blk)
            k_ctx = _apply_rope(self.k_norm(self.k_proj(ctx_g).view(bsz, ctx_len, n_kv, head_dim)).transpose(1, 2), pos_ctx)
            k_blk = _apply_rope(self.k_norm(self.k_proj(h_norm).view(bsz, blk_len, n_kv, head_dim)).transpose(1, 2), pos_blk)
            v_ctx = self.v_proj(ctx_g).view(bsz, ctx_len, n_kv, head_dim).transpose(1, 2)
            v_blk = self.v_proj(h_norm).view(bsz, blk_len, n_kv, head_dim).transpose(1, 2)
            k = torch.cat([k_ctx, k_blk], dim=2)
            v = torch.cat([v_ctx, v_blk], dim=2)
            rep = n_head // n_kv
            if rep > 1:
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            return self.o_proj(attn.transpose(1, 2).contiguous().view(bsz, blk_len, n_head * head_dim))

    class DFlashMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(hidden_size, inter_size, bias=False)
            self.up_proj = nn.Linear(hidden_size, inter_size, bias=False)
            self.down_proj = nn.Linear(inter_size, hidden_size, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class DFlashDecoderLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_layernorm = StandardRMSNorm(hidden_size, eps)
            self.self_attn = DFlashAttention()
            self.post_attention_layernorm = StandardRMSNorm(hidden_size, eps)
            self.mlp = DFlashMLP()

        def forward(self, h: torch.Tensor, ctx_g: torch.Tensor, pos_ctx: torch.Tensor, pos_blk: torch.Tensor) -> torch.Tensor:
            h = h + self.self_attn(self.input_layernorm(h), ctx_g, pos_ctx, pos_blk)
            h = h + self.mlp(self.post_attention_layernorm(h))
            return h

    class NativeDFlashDraftModelFull(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n_layers = int(n_layers)
            self.fc = nn.Linear(n_tgt_layers * hidden_size, hidden_size, bias=False)
            self.hidden_norm = StandardRMSNorm(hidden_size, eps)
            self.layers = nn.ModuleList([DFlashDecoderLayer() for _ in range(n_layers)])
            self.norm = StandardRMSNorm(hidden_size, eps)
            self.use_grad_ckpt = False

        def forward(self, target_hidden: torch.Tensor, noise_embedding: torch.Tensor, pos_ctx: torch.Tensor, pos_blk: torch.Tensor, *, use_lora: bool = True) -> torch.Tensor:
            from torch.utils.checkpoint import checkpoint as ckpt_fn

            _ = use_lora
            ctx_g = self.hidden_norm(self.fc(target_hidden))
            h = noise_embedding
            for layer in self.layers:
                if self.use_grad_ckpt and self.training:
                    h = ckpt_fn(layer, h, ctx_g, pos_ctx, pos_blk, use_reentrant=False)
                else:
                    h = layer(h, ctx_g, pos_ctx, pos_blk)
            return self.norm(h)

        def export_canonical_state_dict(self, *, export_dtype: Any = None, key_prefix: str = "") -> Dict[str, torch.Tensor]:
            target_dt = torch.bfloat16 if export_dtype is None else export_dtype
            sd = self.state_dict()
            return {f"{key_prefix}{k}": sd[k].detach().to(target_dt).contiguous().cpu() for k in canonical_dflash_keys(self.n_layers)}

    return NativeDFlashDraftModelFull()


class TorchEMA:
    """Exponential Moving Average (decay=0.995) over all 58 Stage-2 parameters with safe apply/restore."""

    def __init__(self, model: Any, *, decay: float = DEFAULT_EMA_DECAY, on_cpu: bool = False) -> None:
        self.decay = float(decay)
        self.on_cpu = bool(on_cpu)
        self.shadow: Dict[str, Any] = {}
        self._backup: Dict[str, Any] = {}
        for name, p in model.named_parameters():
            t = p.detach().float().clone()
            self.shadow[name] = t.cpu() if self.on_cpu else t

    def update(self, model: Any) -> None:
        import torch

        d = self.decay
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name not in self.shadow:
                    continue
                src = p.detach().float()
                if self.on_cpu:
                    src = src.cpu()
                self.shadow[name].mul_(d).add_(src, alpha=(1.0 - d))

    def apply_to(self, model: Any) -> None:
        import torch

        self._backup.clear()
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in self.shadow:
                    self._backup[name] = p.detach().clone()
                    p.copy_(self.shadow[name].to(device=p.device, dtype=p.dtype))

    def restore(self, model: Any) -> None:
        import torch

        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in self._backup:
                    p.copy_(self._backup[name])
        self._backup.clear()


def verify_lora_merge_equivalence_torch(
    drafter: Any,
    cfg: Mapping[str, Any],
    *,
    tol: float = 1e-4,
    seed: int = 17,
    block_sizes: Sequence[int] = (8, 16),
) -> float:
    """IEEE FP32 TF32-safe merge check across BOTH B=8 and B=16 (`allow_tf32=False`, `autocast(dev.type, enabled=False)`)."""
    import torch

    dev = next(drafter.parameters()).device
    hidden_size = int(cfg.get("hidden_size", 2560))
    d_cfg = cfg.get("dflash_config") or {}
    t_layers = d_cfg.get("target_layer_ids", cfg.get("target_layer_ids", list(DEFAULT_TARGET_LAYER_IDS)))
    n_tgt = len(t_layers)
    was_training = bool(drafter.training)
    prev_tf32_mm = bool(torch.backends.cuda.matmul.allow_tf32) if dev.type == "cuda" else False
    prev_tf32_cudnn = bool(torch.backends.cudnn.allow_tf32) if dev.type == "cuda" else False
    prev_fp32_prec = torch.get_float32_matmul_precision() if hasattr(torch, "get_float32_matmul_precision") else None
    merged_model = None

    try:
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("highest")

        merged_fp32 = drafter.export_merged_canonical_state_dict(export_dtype=torch.float32, key_prefix="")
        exp_keys = set(canonical_dflash_keys(drafter.n_layers))
        assert set(merged_fp32.keys()) == exp_keys, f"Merged key mismatch: {len(merged_fp32)} vs {len(exp_keys)}"

        merged_model = build_native_dflash_draft_model_full(cfg).to(dev)
        merged_model.load_state_dict(merged_fp32, strict=True)

        drafter.eval()
        merged_model.eval()
        gen = torch.Generator(device="cpu").manual_seed(seed)
        ctx_len = 24
        ctx_h = torch.randn((1, ctx_len, n_tgt * hidden_size), generator=gen, dtype=torch.float32).to(dev)
        pos_ctx = torch.arange(ctx_len, device=dev, dtype=torch.long)

        max_diff = 0.0
        with torch.inference_mode(), torch.amp.autocast(dev.type, enabled=False):
            for bs in block_sizes:
                noise_emb = torch.randn((1, int(bs), hidden_size), generator=gen, dtype=torch.float32).to(dev)
                pos_blk = torch.arange(ctx_len, ctx_len + int(bs), device=dev, dtype=torch.long)
                y_lora = drafter(ctx_h, noise_emb, pos_ctx, pos_blk, use_lora=True).float()
                y_merged = merged_model(ctx_h, noise_emb, pos_ctx, pos_blk).float()
                diff_b = float((y_lora - y_merged).abs().max().item())
                if diff_b > max_diff:
                    max_diff = diff_b
    finally:
        if merged_model is not None:
            del merged_model
        drafter.train(was_training)
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
            torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn
        if prev_fp32_prec is not None and hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision(prev_fp32_prec)

    if not math.isfinite(max_diff) or max_diff >= float(tol):
        raise AssertionError(f"LoRA merge equivalence failed: max_abs_diff={max_diff:.6e} >= {tol:.1e}")
    return max_diff


def load_mmflash_checkpoint_lora_strict(
    mmflash_dir: Path,
    device: Any,
    *,
    lora_rank: int = DEFAULT_STAGE1_LORA_RANK,
    lora_alpha: float = DEFAULT_STAGE1_LORA_ALPHA,
) -> Tuple[Any, Dict[str, Any], str, Dict[str, Any]]:
    """Strict-load 58 canonical DFlash tensors into `NativeDFlashDraftModelLoRA` (`missing=0, unexpected=0`)."""
    from safetensors.torch import load_file

    cfg = json.loads((mmflash_dir / "config.json").read_text(encoding="utf-8"))
    idx_file = mmflash_dir / "model.safetensors.index.json"
    raw_sd: Dict[str, Any] = {}
    if idx_file.is_file():
        wmap = json.loads(idx_file.read_text(encoding="utf-8")).get("weight_map", {})
        for shard in sorted(set(wmap.values())):
            raw_sd.update(load_file(str(mmflash_dir / shard), device="cpu"))
    else:
        st_files = sorted(mmflash_dir.glob("*.safetensors"))
        if not st_files:
            raise FileNotFoundError(f"No .safetensors files in {mmflash_dir}")
        for sf in st_files:
            raw_sd.update(load_file(str(sf), device="cpu"))

    key_prefix = detect_dflash_key_prefix(list(raw_sd.keys()))
    stripped: Dict[str, Any] = {}
    for k, v in raw_sd.items():
        nk = k[len(key_prefix) :] if (key_prefix and k.startswith(key_prefix)) else k
        if nk in ("embed_tokens.weight", "lm_head.weight"):
            continue
        stripped[nk] = v

    if "fc.weight" in stripped:
        cfg["hidden_size"] = int(stripped["fc.weight"].shape[0])
    if "layers.0.self_attn.q_norm.weight" in stripped:
        cfg["head_dim"] = int(stripped["layers.0.self_attn.q_norm.weight"].shape[0])
    if "layers.0.mlp.gate_proj.weight" in stripped:
        cfg["intermediate_size"] = int(stripped["layers.0.mlp.gate_proj.weight"].shape[0])
    if "layers.0.self_attn.q_proj.weight" in stripped and cfg.get("head_dim"):
        cfg["num_attention_heads"] = int(stripped["layers.0.self_attn.q_proj.weight"].shape[0]) // int(cfg["head_dim"])
    if "layers.0.self_attn.k_proj.weight" in stripped and cfg.get("head_dim"):
        cfg["num_key_value_heads"] = int(stripped["layers.0.self_attn.k_proj.weight"].shape[0]) // int(cfg["head_dim"])

    model = build_native_dflash_draft_model_lora(cfg, lora_rank=lora_rank, lora_alpha=lora_alpha).to(device=device)
    real_missing, unexpected = model.load_base_dflash_weights(stripped)
    if real_missing or unexpected:
        raise RuntimeError(f"Strict MMFlash LoRA load mismatch: missing={real_missing}, unexpected={unexpected}")
    n_trainable = sum(p.numel() for p in model.lora_parameters())
    n_total = sum(p.numel() for p in model.parameters())
    log(
        f"[Drafter-LoRA] STRICT-LOADED {len(stripped)} canonical tensors from {mmflash_dir.name} "
        f"(prefix={key_prefix!r}, lora_mods={len(model.lora_modules())}, "
        f"trainable={n_trainable:,}/{n_total:,} ({100.0 * n_trainable / max(1, n_total):.2f}%))"
    )
    return model, cfg, key_prefix, stripped


def resolve_mmflash_warmstart_dir(
    sources: Sequence[str],
    *,
    token: Optional[str] = None,
    downloader_fn: Any = None,
) -> Tuple[Path, str]:
    errors: List[str] = []
    for src in sources:
        s_clean = str(src).strip()
        if not s_clean:
            continue
        local_p = Path(s_clean)
        if local_p.is_dir() and (local_p / "config.json").is_file():
            return local_p, s_clean
        try:
            if downloader_fn is not None:
                dl_p = Path(downloader_fn(s_clean, token))
            else:
                from huggingface_hub import snapshot_download

                dl_p = Path(snapshot_download(s_clean, token=token))
            if (dl_p / "config.json").is_file():
                return dl_p, s_clean
            errors.append(f"{s_clean}: missing config.json")
        except Exception as exc:
            log(f"[WarmStart] Source {s_clean} unavailable ({exc}); trying fallback...")
            errors.append(f"{s_clean}: {exc}")
    raise RuntimeError(f"Failed to resolve any MMFlash warm-start repo from {list(sources)}: {'; '.join(errors)}")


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
            weights: torch.Tensor,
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
                sw = weights.float().clamp(min=1e-6)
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


def _tiled_weighted_kl_with_anchor_torch(
    draft_h: Any,
    lm_head_w: Any,
    tk_ids: Any,
    tk_logprobs: Any,
    weights: Any,
    *,
    vocab_chunk: int = 8192,
    h_anchor: Any = None,
    lambda_anchor: float = 0.0,
) -> Tuple[Any, Any, Any, Any]:
    global _TILED_KL_ANCHOR_FN_CACHE
    import torch

    if _TILED_KL_ANCHOR_FN_CACHE is None:
        _TILED_KL_ANCHOR_FN_CACHE = _build_tiled_kl_anchor_autograd_fn()

    p_anc = None
    log_p_anc = None
    lam_a = float(lambda_anchor)
    if h_anchor is not None and lam_a > 0.0:
        with torch.no_grad():
            t_ids_c = tk_ids.clamp(min=0).long()
            hf_anc = h_anchor.detach().float()
            k_tot = int(t_ids_c.shape[-1])
            z_parts = []
            for k0 in range(0, k_tot, 16):
                w_tk = lm_head_w[t_ids_c[:, k0:min(k_tot, k0 + 16)]].float()
                z_parts.append(torch.bmm(w_tk, hf_anc.unsqueeze(-1)).squeeze(-1))
            z_anc = torch.cat(z_parts, dim=-1)
            p_anc = torch.softmax(z_anc, dim=-1)
            log_p_anc = torch.log_softmax(z_anc, dim=-1)

    return _TILED_KL_ANCHOR_FN_CACHE.apply(
        draft_h,
        lm_head_w,
        tk_ids,
        tk_logprobs,
        weights,
        int(vocab_chunk),
        p_anc,
        log_p_anc,
        lam_a,
    )


def write_mmflash_v4_deployment_bundle(
    export_dir: Path,
    model_rel_name: str,
    teacher_repo: str,
    warmstart_source: str,
) -> None:
    vllm_bf16 = (
        "#!/usr/bin/env bash\n"
        "# RTX 3090 (sm_86, 24 GiB) BF16 vLLM DFlash Serving for Chandra-OCR-2 + MMFlash v4\n"
        "# Interactive C=1: SPEC_TOKENS=15 (B=16) | High-batch PDF C=4..8: SPEC_TOKENS=7 (B=8)\n"
        "set -euo pipefail\n"
        'DRAFT_DIR="${1:-$(dirname "$0")}"\n'
        'SPEC_TOKENS="${SPEC_TOKENS:-15}"\n'
        f"vllm serve {teacher_repo} \\\n"
        "  --dtype bfloat16 \\\n"
        "  --max-model-len 32768 \\\n"
        "  --attention-backend FLASH_ATTN \\\n"
        '  --speculative-config "{\\"method\\": \\"dflash\\", \\"model\\": \\"${DRAFT_DIR}\\", \\"num_speculative_tokens\\": ${SPEC_TOKENS}}"\n'
    )
    sglang_bf16 = (
        "#!/usr/bin/env bash\n"
        "# RTX 3090 (sm_86, 24 GiB) BF16 SGLang DFLASH Serving for Chandra-OCR-2 + MMFlash v4\n"
        "# Interactive C=1: BLOCK_SIZE=16 | High-batch PDF C=4..8: BLOCK_SIZE=8\n"
        "set -euo pipefail\n"
        'DRAFT_DIR="${1:-$(dirname "$0")}"\n'
        'BLOCK_SIZE="${BLOCK_SIZE:-16}"\n'
        "SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1 python3 -m sglang.launch_server \\\n"
        f"  --model-path {teacher_repo} \\\n"
        "  --speculative-algorithm DFLASH \\\n"
        '  --speculative-draft-model-path "${DRAFT_DIR}" \\\n'
        '  --speculative-dflash-block-size "${BLOCK_SIZE}" \\\n'
        "  --dtype bfloat16 \\\n"
        "  --attention-backend flashinfer \\\n"
        "  --mm-attention-backend sdpa \\\n"
        "  --disable-radix-cache \\\n"
        "  --trust-remote-code\n"
    )
    vllm_fp8 = (
        "#!/usr/bin/env bash\n"
        "# RTX 4090 (sm_89) / H100 (sm_90) FP8 vLLM DFlash Serving for Chandra-OCR-2 + MMFlash v4\n"
        "set -euo pipefail\n"
        'DRAFT_DIR="${1:-$(dirname "$0")}"\n'
        'SPEC_TOKENS="${SPEC_TOKENS:-15}"\n'
        f"vllm serve {teacher_repo} \\\n"
        "  --dtype bfloat16 \\\n"
        "  --quantization fp8 \\\n"
        "  --max-model-len 32768 \\\n"
        '  --speculative-config "{\\"method\\": \\"dflash\\", \\"model\\": \\"${DRAFT_DIR}\\", \\"num_speculative_tokens\\": ${SPEC_TOKENS}}"\n'
    )
    sglang_fp8 = (
        "#!/usr/bin/env bash\n"
        "# RTX 4090 (sm_89) / H100 (sm_90) FP8 SGLang DFLASH Serving for Chandra-OCR-2 + MMFlash v4\n"
        "set -euo pipefail\n"
        'DRAFT_DIR="${1:-$(dirname "$0")}"\n'
        'BLOCK_SIZE="${BLOCK_SIZE:-16}"\n'
        "SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1 python3 -m sglang.launch_server \\\n"
        f"  --model-path {teacher_repo} \\\n"
        "  --speculative-algorithm DFLASH \\\n"
        '  --speculative-draft-model-path "${DRAFT_DIR}" \\\n'
        '  --speculative-dflash-block-size "${BLOCK_SIZE}" \\\n'
        "  --dtype bfloat16 \\\n"
        "  --quantization fp8 \\\n"
        "  --attention-backend flashinfer \\\n"
        "  --mm-attention-backend sdpa \\\n"
        "  --disable-radix-cache \\\n"
        "  --trust-remote-code\n"
    )
    readme = (
        f"# {model_rel_name}\n\n"
        f"- **Frozen Teacher:** `{teacher_repo}` (`BF16`, `0.00%` target drift)\n"
        f"- **Warm-Start Drafter:** `{warmstart_source}` (`58` canonical tensors)\n"
        "- **2-Stage Anti-Forgetting Training:** Stage-1 Zero-Init Residual LoRA (`r=64, B=0`, IEEE FP32 merged) "
        "-> Stage-2 Full-Weight Low-LR Cosine (`1.2e-5`) + Frozen Step-0 v3 KL-Anchor (`0.08`) + EMA (`0.995`) + "
        "MMFlash Visual-Dependence KL (`beta=2.0`, `cap=4.0`) + AngelSpec D-PACE (`rho=0.5`) + 75/25 `B=16/B=8`\n"
        "- **Serving Modes:**\n"
        "  - RTX 3090 (`sm_86`, BF16): `vllm_launch_rtx3090.sh` or `sglang_launch_rtx3090.sh`\n"
        "  - RTX 4090 / H100 (`--quantization fp8`): `vllm_launch_fp8_hopper_ada.sh` or `sglang_launch_fp8_hopper_ada.sh`\n"
    )
    (export_dir / "vllm_launch_rtx3090.sh").write_text(vllm_bf16, encoding="utf-8")
    (export_dir / "sglang_launch_rtx3090.sh").write_text(sglang_bf16, encoding="utf-8")
    (export_dir / "vllm_launch_fp8_hopper_ada.sh").write_text(vllm_fp8, encoding="utf-8")
    (export_dir / "sglang_launch_fp8_hopper_ada.sh").write_text(sglang_fp8, encoding="utf-8")
    (export_dir / "MODEL_CARD.md").write_text(readme, encoding="utf-8")


def package_chunked_artifacts(
    bundle_dir: Path,
    summary: Dict[str, Any],
    out_tar: Path,
    *,
    chunk_bytes: int = CHUNK_MAX_BYTES,
) -> Dict[str, Any]:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    write_strict_json(bundle_dir / "chandra2_mmflash_v4_summary.json", summary)
    gate = summary.get("ood_domain_gate", {})
    p_bs = int(gate.get("primary_block_size", 16))
    s_bs = int(gate.get("secondary_block_size", 8))
    rep = [
        "# Chandra-OCR-2 MMFlash v4 2-Stage Training Report (Session E1 v4)",
        "",
        f"- **Verdict:** `{gate.get('verdict', 'UNKNOWN')}`",
        f"- **Selected Stage:** `{summary.get('training', {}).get('best_stage_label', 'none')}`",
        f"- **Reason:** {gate.get('reason', '')}",
        f"- **Mean OOD E[tau] (B={p_bs}):** "
        f"`{gate.get('mean_base_e_tau', 1.0):.4f} -> {gate.get('mean_cand_e_tau', 1.0):.4f}` "
        f"(`{gate.get('mean_delta_e_tau', 0.0):+.4f}`)",
    ]
    if f"mean_cand_e_tau_b{s_bs}" in gate:
        rep.append(
            f"- **Mean OOD E[tau] (B={s_bs}):** "
            f"`{gate[f'mean_base_e_tau_b{s_bs}']:.4f} -> {gate[f'mean_cand_e_tau_b{s_bs}']:.4f}` "
            f"(`{gate[f'mean_delta_e_tau_b{s_bs}']:+.4f}`)"
        )
    rep.extend([
        "",
        f"| Domain | B{p_bs} Base (v3) | B{p_bs} v4 | B{p_bs} Delta | B{s_bs} Base (v3) | B{s_bs} v4 | B{s_bs} Delta | Pass |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for dom, st in sorted(gate.get("per_domain", {}).items()):
        b_s = st.get(f"base_e_tau_b{s_bs}", 0.0)
        c_s = st.get(f"cand_e_tau_b{s_bs}", 0.0)
        d_s = st.get(f"delta_e_tau_b{s_bs}", 0.0)
        rep.append(
            f"| `{dom}` | {st['base_e_tau']:.4f} | {st['cand_e_tau']:.4f} | {st['delta_e_tau']:+.4f} "
            f"| {b_s:.4f} | {c_s:.4f} | {d_s:+.4f} | `{st['pass']}` |"
        )
    (bundle_dir / "chandra2_mmflash_v4_report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")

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
# 6. Colab G4/A100/L4 Full 2-Stage Training Pipeline (Session E1 v4)
# ---------------------------------------------------------------------------


def run_colab_training(args: argparse.Namespace) -> int:
    import torch
    from safetensors.torch import save_file
    from transformers import AutoModelForImageTextToText, AutoProcessor

    t_start = time.monotonic()
    block_schedule = parse_block_size_schedule(args.block_size_schedule)
    max_train_bs = max(block_schedule)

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
        f"s1=({args.stage1_epochs}ep, r={args.stage1_lora_rank}, lr={args.stage1_lr:.1e}) "
        f"s2=({args.stage2_epochs}ep, full, lr={args.stage2_lr:.1e}, ema={args.ema_decay}) "
        f"on_policy={args.on_policy_tokens} blocks/doc={args.blocks_per_doc} lam_v3={args.lambda_v3_anchor:.2f}"
    )

    token = os.environ.get("HF_TOKEN") or None

    # 1. FAIL-FAST LOAD ORDER: Load frozen teacher + strict 58-tensor MMFlash v3 warm-start BEFORE streaming!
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
    t_layers, t_embed, t_lm_head = _resolve_qwen35_text_components(teacher)
    log(f"[Teacher] Frozen 100% ({len(t_layers)} layers, V={t_lm_head.weight.shape[0]}, H={t_lm_head.weight.shape[1]})")

    log("[FailFast 2/2] Resolving MMFlash v3 warm-start & wrapping Stage-1 Zero-Init Residual LoRA r=64...")
    mmflash_sources = [s.strip() for s in args.mmflash_sources.split(",") if s.strip()]
    mmflash_local, warmstart_source = resolve_mmflash_warmstart_dir(mmflash_sources, token=token)
    lora_drafter, mmflash_cfg, key_prefix, v3_step0_stripped = load_mmflash_checkpoint_lora_strict(
        mmflash_local,
        device=dev,
        lora_rank=int(args.stage1_lora_rank),
        lora_alpha=float(args.stage1_lora_alpha),
    )
    d_cfg = mmflash_cfg.get("dflash_config") or {}
    target_layer_ids = tuple(int(x) for x in d_cfg.get("target_layer_ids", mmflash_cfg.get("target_layer_ids", DEFAULT_TARGET_LAYER_IDS)))
    mask_token_id = int(d_cfg.get("mask_token_id", mmflash_cfg.get("mask_token_id", 0)))
    step0_diff = verify_lora_merge_equivalence_torch(lora_drafter, mmflash_cfg, tol=1e-5, block_sizes=DEFAULT_EVAL_BLOCK_SIZES)
    log(
        f"[Drafter] Warm-start={warmstart_source} | target_layer_ids={list(target_layer_ids)} "
        f"| mask_token_id={mask_token_id} | step0_ieee_fp32_diff={step0_diff:.2e}"
    )

    # 2. Stream scaled 2,400 real public OCR mix + strictly disjoint 5-domain OOD eval holdout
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

    # 3. Stage-0: Left-Padded Batched On-Policy Extraction (256 tok = 16 full B=16 blocks/page!)
    captured: Dict[int, torch.Tensor] = {}
    capture_enabled = [False]
    hooks = []
    for lid in target_layer_ids:
        if 0 <= lid < len(t_layers):
            def _make_hook(layer_idx: int):
                def _hook(_mod, _inp, out):
                    if not capture_enabled[0]:
                        return
                    hs = out[0] if isinstance(out, (tuple, list)) else out
                    captured[layer_idx] = hs.detach()
                return _hook
            hooks.append(t_layers[lid].register_forward_hook(_make_hook(lid)))

    topk_k = int(args.topk_logits)
    min_asst_tokens = max(max_train_bs, max(DEFAULT_EVAL_BLOCK_SIZES)) + 4
    on_policy_tokens = int(args.on_policy_tokens)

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
        inputs_f: Optional[Dict[str, Any]] = None
        if gen_new_trimmed is not None and len(gen_new_trimmed) >= min_asst_tokens:
            cand_in = dict(in_p_single)
            gen_t = torch.tensor([gen_new_trimmed], dtype=in_p_single["input_ids"].dtype)
            cand_in["input_ids"] = torch.cat([in_p_single["input_ids"], gen_t], dim=1)
            cand_in["attention_mask"] = torch.ones_like(cand_in["input_ids"])
            if "mm_token_type_ids" in cand_in and cand_in["mm_token_type_ids"].shape[1] == p_len:
                pad_mm = torch.zeros((1, len(gen_new_trimmed)), dtype=cand_in["mm_token_type_ids"].dtype)
                cand_in["mm_token_type_ids"] = torch.cat([cand_in["mm_token_type_ids"], pad_mm], dim=1)
            inputs_f = slice_multimodal_inputs_safe(cand_in, p_len, args.max_seq_len, min_asst_tokens=min_asst_tokens)

        if inputs_f is None:
            gt_str = str(rec.get("ground_truth") or "").strip()
            if len(gt_str) < 16:
                return None
            msgs = user_msg + [{"role": "assistant", "content": [{"type": "text", "text": gt_str}]}]
            full_text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            in_raw = processor(text=[full_text], images=[img_capped], return_tensors="pt")
            inputs_f = slice_multimodal_inputs_safe(in_raw, p_len, args.max_seq_len, min_asst_tokens=min_asst_tokens)
            if inputs_f is None:
                return None

        seq_len = int(inputs_f["input_ids"].shape[1])
        inputs_gpu = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inputs_f.items()}
        captured.clear()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=dtype, enabled=(dev.type == "cuda")):
            capture_enabled[0] = True
            out_img = teacher(**inputs_gpu, use_cache=False)
            capture_enabled[0] = False
            logits_img = out_img.logits[0, p_len - 1 : seq_len - 1].float()
            lp_img = torch.log_softmax(logits_img, dim=-1)
            tk_lp, tk_ids = torch.topk(lp_img, k=min(topk_k, lp_img.shape[-1]), dim=-1)
            h_cat = torch.cat([captured[lid][0] for lid in target_layer_ids], dim=-1).to(torch.bfloat16).cpu()
            captured.clear()

            asst_n = int(tk_ids.shape[0])
            w_vis = np.ones((asst_n,), dtype=np.float32)
            vis_kl_mean = 0.0
            if float(args.visual_dep_beta) > 0.0 and asst_n >= 2:
                try:
                    tok_blind = inputs_f["input_ids"][:, p_len - 1 : seq_len - 1].to(dev)
                    out_blind = teacher(input_ids=tok_blind, use_cache=False)
                    lp_blind = torch.log_softmax(out_blind.logits[0].float(), dim=-1)
                    lp_blind_tk = torch.gather(lp_blind, dim=-1, index=tk_ids)
                    p_vis_tk = torch.softmax(tk_lp, dim=-1)
                    kl_vis = (
                        (p_vis_tk * (torch.log_softmax(tk_lp, dim=-1) - lp_blind_tk))
                        .sum(dim=-1)
                        .clamp(min=0.0)
                        .cpu()
                        .numpy()
                    )
                    vis_kl_mean = float(np.mean(kl_vis)) if kl_vis.size > 0 else 0.0
                    w_vis = compute_visual_dependence_weights_np(
                        kl_vis,
                        beta=float(args.visual_dep_beta),
                        scale=float(args.visual_dep_scale),
                        cap=float(args.visual_dep_cap),
                        normalize_mean=True,
                    ).astype(np.float32)
                    del out_blind, lp_blind, tok_blind
                except Exception as exc:
                    log(f"[Stage-0] Visual-dependence blind pass fallback for {rec['id']}: {exc}")
            del out_img, logits_img, lp_img, inputs_gpu

        return {
            "id": rec["id"],
            "domain": rec["domain"],
            "input_ids": inputs_f["input_ids"][0].cpu(),
            "prompt_len": p_len,
            "target_hidden": h_cat,
            "tk_ids": tk_ids.cpu(),
            "tk_lp": tk_lp.to(torch.float16).cpu(),
            "vis_dep_w": torch.from_numpy(w_vis),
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
                    if stop and len(out_shards) >= 80:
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
                        if stop and len(out_shards) >= 80:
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
                                captured.clear()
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
                                captured.clear()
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
                if (c0 // chunk_sz + 1) % 3 == 0 or len(out_shards) >= max_shards:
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

    for h in hooks:
        h.remove()

    # Free heavy Chandra-2 teacher backbone (all OOD eval shards are already cached!); keep frozen embed_w + lm_head_w!
    embed_w = t_embed.weight.detach().to(dev, dtype=dtype).clone()
    lm_head_w = t_lm_head.weight.detach().to(dev, dtype=dtype).clone()
    del teacher
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    log(
        f"[Stage-0] Cached {len(train_shards)} train shards (extract_bs={cur_extract_bs[0]}, on_policy={on_policy_tokens}) "
        f"+ {sum(len(v) for v in eval_shards_by_dom.values())} OOD eval shards; freed teacher backbone"
    )

    # 4. Shared Dual Block-Size (B=8 & B=16) OOD Evaluator
    def _eval_domains(model_obj: Any, shards_map: Mapping[str, Sequence[Dict[str, Any]]], *, use_lora: bool = True) -> Dict[str, Dict[str, Any]]:
        was_tr = bool(model_obj.training)
        model_obj.eval()
        res: Dict[str, Dict[str, Any]] = {}
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=dtype, enabled=(dev.type == "cuda")):
            for dom, shards in shards_map.items():
                dom_stat: Dict[str, Any] = {"n_eval": len(shards)}
                for bs in DEFAULT_EVAL_BLOCK_SIZES:
                    matches_all: List[np.ndarray] = []
                    for sh in shards:
                        p_len = int(sh["prompt_len"])
                        ids = sh["input_ids"].to(dev)
                        t_hid = sh["target_hidden"].unsqueeze(0).to(dev, dtype=dtype)
                        tk0 = sh["tk_ids"][:, 0].to(dev)
                        asst_len = int(tk0.shape[0])
                        for pos in range(0, asst_len - bs, bs):
                            anchor_abs = p_len + pos
                            ctx_h = t_hid[:, :anchor_abs, :]
                            blk_ids = torch.full((1, bs), mask_token_id, dtype=torch.long, device=dev)
                            blk_ids[0, 0] = ids[anchor_abs - 1]
                            noise_emb = torch.nn.functional.embedding(blk_ids, embed_w)
                            pos_ctx = torch.arange(anchor_abs, device=dev)
                            pos_blk = torch.arange(anchor_abs, anchor_abs + bs, device=dev)
                            dh = model_obj(ctx_h, noise_emb, pos_ctx, pos_blk, use_lora=use_lora)
                            _, _, pred_blk, _ = _tiled_weighted_kl_with_anchor_torch(
                                dh[0, 1:bs],
                                lm_head_w,
                                sh["tk_ids"][pos + 1 : pos + bs].to(dev),
                                sh["tk_lp"][pos + 1 : pos + bs].to(dev),
                                torch.ones(bs - 1, device=dev),
                                vocab_chunk=prof["vocab_chunk"],
                            )
                            matches_all.append((pred_blk == tk0[pos + 1 : pos + bs]).cpu().numpy())
                    e_tau = compute_block_e_tau_np(np.stack(matches_all, axis=0), bs) if matches_all else 1.0
                    dom_stat[f"e_tau_b{bs}"] = round(e_tau, 4)
                res[dom] = dom_stat
        model_obj.train(was_tr)
        return res

    base_ood = _eval_domains(lora_drafter, eval_shards_by_dom, use_lora=False)
    step0_ood = _eval_domains(lora_drafter, eval_shards_by_dom, use_lora=True)
    log(f"[Stage-1] Step-0 Warm-Start v3 Baseline OOD E[tau] ({warmstart_source}): {base_ood}")
    for dom in OCR_DOMAINS:
        if abs(base_ood[dom]["e_tau_b16"] - step0_ood[dom]["e_tau_b16"]) > 1e-4:
            raise RuntimeError(f"Zero-Init LoRA step-0 mismatch on {dom}: base={base_ood[dom]} vs step0={step0_ood[dom]}")

    # Unified global best tracker across BOTH Stage 1 (LoRA r=64) and Stage 2 (Full-Weight raw & EMA)!
    best_gate = evaluate_dual_block_ood_gate(
        base_ood,
        base_ood,
        primary_block_size=DEFAULT_PRIMARY_BLOCK_SIZE,
        secondary_block_size=8,
        max_domain_drop_b16=float(args.max_domain_drop_b16),
        max_domain_drop_b8=float(args.max_domain_drop_b8),
        min_overall_gain_b16=float(args.min_overall_gain_b16),
    )
    best_state = lora_drafter.export_merged_canonical_state_dict(export_dtype=torch.bfloat16, key_prefix=key_prefix)
    best_ood = copy.deepcopy(base_ood)
    best_stage_label = "step0_v3"
    best_merge_diff = step0_diff
    stage1_best_nonreg_fp32 = lora_drafter.export_merged_canonical_state_dict(export_dtype=torch.float32, key_prefix="")
    stage1_best_nonreg_b16 = float(best_gate["mean_base_e_tau"])

    rng = random.Random(args.seed)
    step_bs_cursor = 0
    total_opt_steps_run = 0
    stage_history: List[Dict[str, Any]] = []

    # -----------------------------------------------------------------------
    # 5A. STAGE 1: Zero-Init Residual LoRA r=64 (2 epochs, lr=1.5e-4, grad_accum=2)
    # -----------------------------------------------------------------------
    if prof.get("grad_ckpt"):
        lora_drafter.use_grad_ckpt = True
    s1_params = lora_drafter.lora_parameters()
    optim_s1 = torch.optim.AdamW(s1_params, lr=float(args.stage1_lr), betas=(0.9, 0.95), weight_decay=float(args.weight_decay))
    steps_per_ep = max(1, int(math.ceil(len(train_shards) / float(eff_grad_accum))))
    s1_total_steps = max(1, steps_per_ep * int(args.stage1_epochs))
    s1_opt_steps = 0

    for ep in range(int(args.stage1_epochs)):
        stop, emin, ecu = check_budget_guard(t_start, args.max_wall_min * 0.72, prof["cu_per_hour"], args.cu_cap)
        if stop:
            log(f"[Stage-1] Budget/wall guard reached ({emin}m, ~{ecu} CU); advancing cleanly to Stage 2")
            break
        rng.shuffle(train_shards)
        optim_s1.zero_grad(set_to_none=True)
        accum = 0
        ep_kl, ep_anc, ep_l2, ep_docs = 0.0, 0.0, 0.0, 0

        for s_idx, sh in enumerate(train_shards):
            bs_cur = int(block_schedule[step_bs_cursor % len(block_schedule)])
            step_bs_cursor += 1
            p_len = int(sh["prompt_len"])
            ids = sh["input_ids"].to(dev)
            t_hid = sh["target_hidden"].unsqueeze(0).to(dev, dtype=dtype)
            tk_ids = sh["tk_ids"].to(dev)
            tk_lp = sh["tk_lp"].to(dev)
            w_vis = sh["vis_dep_w"].to(dev, dtype=torch.float32)
            asst_len = int(tk_ids.shape[0])
            starts = list(range(0, max(1, asst_len - bs_cur), bs_cur))
            if not starts:
                continue
            rng.shuffle(starts)
            starts = starts[: int(args.blocks_per_doc)]

            doc_loss = torch.zeros((), device=dev, dtype=torch.float32)
            doc_kl, doc_anc = 0.0, 0.0
            for pos in starts:
                anchor_abs = p_len + pos
                ctx_h = t_hid[:, :anchor_abs, :]
                blk_ids = torch.full((1, bs_cur), mask_token_id, dtype=torch.long, device=dev)
                blk_ids[0, 0] = ids[anchor_abs - 1]
                noise_emb = torch.nn.functional.embedding(blk_ids, embed_w)
                pos_ctx = torch.arange(anchor_abs, device=dev)
                pos_blk = torch.arange(anchor_abs, anchor_abs + bs_cur, device=dev)

                h_v3_blk = None
                if float(args.lambda_v3_anchor) > 0.0:
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype, enabled=(dev.type == "cuda")):
                        h_v3_blk = lora_drafter(ctx_h, noise_emb, pos_ctx, pos_blk, use_lora=False)[0, 1:bs_cur].detach()

                with torch.amp.autocast("cuda", dtype=dtype, enabled=(dev.type == "cuda")):
                    dh = lora_drafter(ctx_h, noise_emb, pos_ctx, pos_blk, use_lora=True)

                _, _, _, q_blk = _tiled_weighted_kl_with_anchor_torch(
                    dh[0, 1:bs_cur].detach(),
                    lm_head_w,
                    tk_ids[pos + 1 : pos + bs_cur],
                    tk_lp[pos + 1 : pos + bs_cur],
                    torch.ones(bs_cur - 1, device=dev),
                    vocab_chunk=prof["vocab_chunk"],
                )
                w_dpace = torch.from_numpy(compute_dpace_prefix_weights_np(q_blk.cpu().numpy(), rho=float(args.dpace_rho)).astype(np.float32)).to(dev)
                w_comb = w_vis[pos + 1 : pos + bs_cur] * w_dpace

                kl_b, anc_b, _, _ = _tiled_weighted_kl_with_anchor_torch(
                    dh[0, 1:bs_cur],
                    lm_head_w,
                    tk_ids[pos + 1 : pos + bs_cur],
                    tk_lp[pos + 1 : pos + bs_cur],
                    w_comb,
                    vocab_chunk=prof["vocab_chunk"],
                    h_anchor=h_v3_blk,
                    lambda_anchor=float(args.lambda_v3_anchor),
                )
                doc_loss = doc_loss + (kl_b + anc_b) / float(len(starts))
                doc_kl += float(kl_b.detach().item()) / float(len(starts))
                doc_anc += float(anc_b.detach().item()) / float(len(starts))

            if float(args.stage1_lambda_lora) > 0.0:
                l2_pen = float(args.stage1_lambda_lora) * lora_drafter.lora_anchor_loss()
                doc_loss = doc_loss + l2_pen
                ep_l2 += float(l2_pen.detach().item())

            (doc_loss / float(eff_grad_accum)).backward()
            ep_kl += doc_kl
            ep_anc += doc_anc
            ep_docs += 1
            accum += 1
            if accum >= eff_grad_accum or (s_idx + 1) == len(train_shards):
                lr_scale = cosine_warmup_lr_factor(s1_opt_steps, s1_total_steps, warmup_frac=float(args.warmup_frac))
                for pg in optim_s1.param_groups:
                    pg["lr"] = float(args.stage1_lr) * lr_scale
                torch.nn.utils.clip_grad_norm_(s1_params, 1.0)
                optim_s1.step()
                optim_s1.zero_grad(set_to_none=True)
                s1_opt_steps += 1
                total_opt_steps_run += 1
                accum = 0

        cur_ood = _eval_domains(lora_drafter, eval_shards_by_dom, use_lora=True)
        cur_gate = evaluate_dual_block_ood_gate(
            base_ood,
            cur_ood,
            primary_block_size=DEFAULT_PRIMARY_BLOCK_SIZE,
            secondary_block_size=8,
            max_domain_drop_b16=float(args.max_domain_drop_b16),
            max_domain_drop_b8=float(args.max_domain_drop_b8),
            min_overall_gain_b16=float(args.min_overall_gain_b16),
        )
        n_d = max(1, ep_docs)
        log(
            f"[Stage-1 LoRA r={args.stage1_lora_rank}] Epoch {ep + 1}/{args.stage1_epochs} "
            f"(steps={s1_opt_steps}/{s1_total_steps}, kl={ep_kl / n_d:.4f}, v3_anc={ep_anc / n_d:.4f}, l2={ep_l2 / n_d:.2e}): "
            f"{cur_gate['verdict']} ({cur_gate['reason']})"
        )
        stage_history.append({"stage": f"stage1_ep{ep + 1}", "verdict": cur_gate["verdict"], "mean_b16": cur_gate["mean_cand_e_tau"], "delta_b16": cur_gate["mean_delta_e_tau"], "mean_b8": cur_gate.get("mean_cand_e_tau_b8", 0.0)})

        all_nonreg = all(bool(st.get("pass", False)) for st in cur_gate.get("per_domain", {}).values()) and len(cur_gate.get("per_domain", {})) == len(OCR_DOMAINS)
        if all_nonreg and float(cur_gate["mean_cand_e_tau"]) >= stage1_best_nonreg_b16:
            m_diff = verify_lora_merge_equivalence_torch(lora_drafter, mmflash_cfg, tol=1e-4, block_sizes=DEFAULT_EVAL_BLOCK_SIZES)
            stage1_best_nonreg_b16 = float(cur_gate["mean_cand_e_tau"])
            stage1_best_nonreg_fp32 = lora_drafter.export_merged_canonical_state_dict(export_dtype=torch.float32, key_prefix="")
            best_merge_diff = m_diff
            log(f"[Stage-1] Updated Stage-1 best merged handoff (mean_b16={stage1_best_nonreg_b16:.4f}, ieee_fp32_diff={m_diff:.2e})")
            if cur_gate["allow_export"] and ((not best_gate["allow_export"]) or float(cur_gate["mean_cand_e_tau"]) > float(best_gate["mean_cand_e_tau"])):
                best_gate = cur_gate
                best_ood = cur_ood
                best_stage_label = f"stage1_lora_ep{ep + 1}"
                best_state = {f"{key_prefix}{k}": v.to(torch.bfloat16).contiguous().cpu() for k, v in stage1_best_nonreg_fp32.items()}

    # Cleanly release Stage-1 LoRA module & optimizer before Stage-2 full-weight training
    del lora_drafter, optim_s1, s1_params
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # 5B. STAGE 2: Full-Weight Low-LR Cosine (3 ep, lr=1.2e-5) + Frozen v3 KL-Anchor + EMA (0.995)
    # -----------------------------------------------------------------------
    if int(args.stage2_epochs) > 0:
        full_drafter = build_native_dflash_draft_model_full(mmflash_cfg).to(device=dev, dtype=torch.float32)
        full_drafter.load_state_dict(stage1_best_nonreg_fp32, strict=True)
        if prof.get("grad_ckpt"):
            full_drafter.use_grad_ckpt = True

        v3_anchor_model = None
        if float(args.lambda_v3_anchor) > 0.0:
            v3_anchor_model = build_native_dflash_draft_model_full(mmflash_cfg).to(device=dev, dtype=dtype)
            v3_anchor_model.load_state_dict({k: v.to(dtype) for k, v in v3_step0_stripped.items()}, strict=True)
            v3_anchor_model.eval()
            for p in v3_anchor_model.parameters():
                p.requires_grad_(False)

        ema = TorchEMA(full_drafter, decay=float(args.ema_decay), on_cpu=bool(prof.get("ema_on_cpu", False)))
        s2_params = [p for p in full_drafter.parameters() if p.requires_grad]
        optim_s2 = torch.optim.AdamW(s2_params, lr=float(args.stage2_lr), betas=(0.9, 0.95), weight_decay=float(args.weight_decay))
        s2_total_steps = max(1, steps_per_ep * int(args.stage2_epochs))
        s2_opt_steps = 0
        log(
            f"[Stage-2] Starting full-weight anti-forgetting fine-tune (58 tensors, lr={args.stage2_lr:.1e}, "
            f"ema={args.ema_decay}, v3_anchor={args.lambda_v3_anchor:.2f}, total_steps={s2_total_steps})"
        )

        for ep in range(int(args.stage2_epochs)):
            stop, emin, ecu = check_budget_guard(t_start, args.max_wall_min, prof["cu_per_hour"], args.cu_cap)
            if stop:
                log(f"[Stage-2] Budget/wall guard reached ({emin}m, ~{ecu} CU); stopping cleanly before epoch {ep + 1}")
                break
            rng.shuffle(train_shards)
            optim_s2.zero_grad(set_to_none=True)
            accum = 0
            ep_kl, ep_anc, ep_docs = 0.0, 0.0, 0

            for s_idx, sh in enumerate(train_shards):
                bs_cur = int(block_schedule[step_bs_cursor % len(block_schedule)])
                step_bs_cursor += 1
                p_len = int(sh["prompt_len"])
                ids = sh["input_ids"].to(dev)
                t_hid = sh["target_hidden"].unsqueeze(0).to(dev, dtype=dtype)
                tk_ids = sh["tk_ids"].to(dev)
                tk_lp = sh["tk_lp"].to(dev)
                w_vis = sh["vis_dep_w"].to(dev, dtype=torch.float32)
                asst_len = int(tk_ids.shape[0])
                starts = list(range(0, max(1, asst_len - bs_cur), bs_cur))
                if not starts:
                    continue
                rng.shuffle(starts)
                starts = starts[: int(args.blocks_per_doc)]

                doc_loss = torch.zeros((), device=dev, dtype=torch.float32)
                doc_kl, doc_anc = 0.0, 0.0
                for pos in starts:
                    anchor_abs = p_len + pos
                    ctx_h = t_hid[:, :anchor_abs, :]
                    blk_ids = torch.full((1, bs_cur), mask_token_id, dtype=torch.long, device=dev)
                    blk_ids[0, 0] = ids[anchor_abs - 1]
                    noise_emb = torch.nn.functional.embedding(blk_ids, embed_w)
                    pos_ctx = torch.arange(anchor_abs, device=dev)
                    pos_blk = torch.arange(anchor_abs, anchor_abs + bs_cur, device=dev)

                    h_v3_blk = None
                    if v3_anchor_model is not None:
                        with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype, enabled=(dev.type == "cuda")):
                            h_v3_blk = v3_anchor_model(ctx_h, noise_emb, pos_ctx, pos_blk)[0, 1:bs_cur].detach()

                    with torch.amp.autocast("cuda", dtype=dtype, enabled=(dev.type == "cuda")):
                        dh = full_drafter(ctx_h, noise_emb, pos_ctx, pos_blk)

                    _, _, _, q_blk = _tiled_weighted_kl_with_anchor_torch(
                        dh[0, 1:bs_cur].detach(),
                        lm_head_w,
                        tk_ids[pos + 1 : pos + bs_cur],
                        tk_lp[pos + 1 : pos + bs_cur],
                        torch.ones(bs_cur - 1, device=dev),
                        vocab_chunk=prof["vocab_chunk"],
                    )
                    w_dpace = torch.from_numpy(compute_dpace_prefix_weights_np(q_blk.cpu().numpy(), rho=float(args.dpace_rho)).astype(np.float32)).to(dev)
                    w_comb = w_vis[pos + 1 : pos + bs_cur] * w_dpace

                    kl_b, anc_b, _, _ = _tiled_weighted_kl_with_anchor_torch(
                        dh[0, 1:bs_cur],
                        lm_head_w,
                        tk_ids[pos + 1 : pos + bs_cur],
                        tk_lp[pos + 1 : pos + bs_cur],
                        w_comb,
                        vocab_chunk=prof["vocab_chunk"],
                        h_anchor=h_v3_blk,
                        lambda_anchor=float(args.lambda_v3_anchor),
                    )
                    doc_loss = doc_loss + (kl_b + anc_b) / float(len(starts))
                    doc_kl += float(kl_b.detach().item()) / float(len(starts))
                    doc_anc += float(anc_b.detach().item()) / float(len(starts))

                (doc_loss / float(eff_grad_accum)).backward()
                ep_kl += doc_kl
                ep_anc += doc_anc
                ep_docs += 1
                accum += 1
                if accum >= eff_grad_accum or (s_idx + 1) == len(train_shards):
                    lr_scale = cosine_warmup_lr_factor(s2_opt_steps, s2_total_steps, warmup_frac=float(args.warmup_frac))
                    for pg in optim_s2.param_groups:
                        pg["lr"] = float(args.stage2_lr) * lr_scale
                    torch.nn.utils.clip_grad_norm_(s2_params, 1.0)
                    optim_s2.step()
                    optim_s2.zero_grad(set_to_none=True)
                    ema.update(full_drafter)
                    s2_opt_steps += 1
                    total_opt_steps_run += 1
                    accum = 0

            # Evaluate BOTH raw full weights AND EMA weights; keep globally best passing checkpoint across Stage 1 + Stage 2!
            raw_ood = _eval_domains(full_drafter, eval_shards_by_dom)
            raw_gate = evaluate_dual_block_ood_gate(
                base_ood,
                raw_ood,
                primary_block_size=DEFAULT_PRIMARY_BLOCK_SIZE,
                secondary_block_size=8,
                max_domain_drop_b16=float(args.max_domain_drop_b16),
                max_domain_drop_b8=float(args.max_domain_drop_b8),
                min_overall_gain_b16=float(args.min_overall_gain_b16),
            )
            ema.apply_to(full_drafter)
            ema_ood = _eval_domains(full_drafter, eval_shards_by_dom)
            ema_gate = evaluate_dual_block_ood_gate(
                base_ood,
                ema_ood,
                primary_block_size=DEFAULT_PRIMARY_BLOCK_SIZE,
                secondary_block_size=8,
                max_domain_drop_b16=float(args.max_domain_drop_b16),
                max_domain_drop_b8=float(args.max_domain_drop_b8),
                min_overall_gain_b16=float(args.min_overall_gain_b16),
            )
            ema_bf16_state = full_drafter.export_canonical_state_dict(export_dtype=torch.bfloat16, key_prefix=key_prefix)
            ema.restore(full_drafter)

            n_d = max(1, ep_docs)
            log(
                f"[Stage-2 Full] Epoch {ep + 1}/{args.stage2_epochs} (steps={s2_opt_steps}/{s2_total_steps}, "
                f"kl={ep_kl / n_d:.4f}, v3_anc={ep_anc / n_d:.4f}) | "
                f"RAW: {raw_gate['verdict']} ({raw_gate['mean_cand_e_tau']:.4f}, {raw_gate['mean_delta_e_tau']:+.4f}) | "
                f"EMA: {ema_gate['verdict']} ({ema_gate['mean_cand_e_tau']:.4f}, {ema_gate['mean_delta_e_tau']:+.4f})"
            )
            stage_history.append({"stage": f"stage2_raw_ep{ep + 1}", "verdict": raw_gate["verdict"], "mean_b16": raw_gate["mean_cand_e_tau"], "delta_b16": raw_gate["mean_delta_e_tau"], "mean_b8": raw_gate.get("mean_cand_e_tau_b8", 0.0)})
            stage_history.append({"stage": f"stage2_ema_ep{ep + 1}", "verdict": ema_gate["verdict"], "mean_b16": ema_gate["mean_cand_e_tau"], "delta_b16": ema_gate["mean_delta_e_tau"], "mean_b8": ema_gate.get("mean_cand_e_tau_b8", 0.0)})

            for tag, g_c, o_c, st_fn in (
                (f"stage2_raw_ep{ep + 1}", raw_gate, raw_ood, lambda: full_drafter.export_canonical_state_dict(export_dtype=torch.bfloat16, key_prefix=key_prefix)),
                (f"stage2_ema_ep{ep + 1}", ema_gate, ema_ood, lambda: ema_bf16_state),
            ):
                if g_c["allow_export"] and ((not best_gate["allow_export"]) or float(g_c["mean_cand_e_tau"]) > float(best_gate["mean_cand_e_tau"])):
                    best_gate = g_c
                    best_ood = o_c
                    best_stage_label = tag
                    best_state = st_fn()
            del ema_bf16_state

        if eval_omnidoc_shards and best_gate["allow_export"]:
            stripped_best = {k[len(key_prefix):] if (key_prefix and k.startswith(key_prefix)) else k: v.to(dev, dtype=torch.float32) for k, v in best_state.items()}
            full_drafter.load_state_dict(stripped_best, strict=True)
            cand_omni = _eval_domains(full_drafter, {"omnidocbench": eval_omnidoc_shards})
            log(f"[Eval-Only] OmniDocBench bonus eval: {cand_omni['omnidocbench']}")

        del full_drafter, optim_s2, ema
        if v3_anchor_model is not None:
            del v3_anchor_model
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # 6. Export clean 58-tensor BF16 chandra2-mmflash-v4 ONLY on PASS_EXPORT_APPROVED (ZERO legacy summary files!)
    out_dir = Path(args.out_dir)
    export_dir = out_dir / "chandra2-mmflash-v4"
    export_info: Dict[str, Any] = {"exported": False, "reason": best_gate["reason"]}
    if best_gate["allow_export"]:
        export_dir.mkdir(parents=True, exist_ok=True)
        for f_src in mmflash_local.iterdir():
            if f_src.is_file() and should_copy_warmstart_file(f_src.name):
                shutil.copy2(f_src, export_dir / f_src.name)
        assert len(best_state) == 58, f"Expected exact 58 canonical tensors, got {len(best_state)}"
        st_path = export_dir / "model.safetensors"
        save_file(
            best_state,
            str(st_path),
            metadata={
                "format": "pt",
                "orion_session": "E1_v4_chandra2_mmflash_2stage",
                "warmstart_source": warmstart_source,
                "best_stage": best_stage_label,
                "stage1_lora_rank": str(args.stage1_lora_rank),
                "stage1_merge_max_abs_diff": f"{best_merge_diff:.6e}",
                "ema_decay": str(args.ema_decay),
                "block_size_schedule": ",".join(str(x) for x in block_schedule),
            },
        )
        write_mmflash_v4_deployment_bundle(export_dir, "chandra2-mmflash-v4", args.teacher_repo, warmstart_source)
        export_info = {
            "exported": True,
            "export_dir": str(export_dir),
            "safetensors_path": str(st_path),
            "safetensors_bytes": st_path.stat().st_size,
            "safetensors_sha256": sha256_file(st_path),
            "n_tensors": len(best_state),
            "best_stage_label": best_stage_label,
            "stage1_merge_max_abs_diff": round(best_merge_diff, 8),
        }
        log(f"[Stage-2] Exported clean 58-tensor BF16 chandra2-mmflash-v4 ({best_stage_label}) -> {export_dir}")
    else:
        log(f"[Stage-2] EXPORT ABORTED BY DUAL-BLOCK OOD GATE: {best_gate['verdict']} ({best_gate['reason']})")

    _, elapsed_min, est_cu = check_budget_guard(t_start, args.max_wall_min, prof["cu_per_hour"], args.cu_cap)
    summary = {
        "job": "w5_session_e1_v4_chandra2_mmflash_2stage",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "teacher_repo": args.teacher_repo,
        "warmstart_source": warmstart_source,
        "target_layer_ids": list(target_layer_ids),
        "block_size_schedule": list(block_schedule),
        "eval_block_sizes": list(DEFAULT_EVAL_BLOCK_SIZES),
        "loss_config": {
            "stage1_epochs": int(args.stage1_epochs),
            "stage1_lora_rank": int(args.stage1_lora_rank),
            "stage1_lora_alpha": float(args.stage1_lora_alpha),
            "stage1_lr": float(args.stage1_lr),
            "stage1_lambda_lora": float(args.stage1_lambda_lora),
            "stage2_epochs": int(args.stage2_epochs),
            "stage2_lr": float(args.stage2_lr),
            "ema_decay": float(args.ema_decay),
            "grad_accum": eff_grad_accum,
            "extract_batch_size": cur_extract_bs[0],
            "weight_decay": float(args.weight_decay),
            "warmup_frac": float(args.warmup_frac),
            "dpace_rho": float(args.dpace_rho),
            "visual_dep_beta": float(args.visual_dep_beta),
            "visual_dep_cap": float(args.visual_dep_cap),
            "visual_dep_scale": float(args.visual_dep_scale),
            "lambda_v3_anchor": float(args.lambda_v3_anchor),
            "on_policy_tokens": on_policy_tokens,
            "topk_logits": topk_k,
            "blocks_per_doc": int(args.blocks_per_doc),
        },
        "corpus_mix": mix_report,
        "hardware": {"tier": prof["tier"], "vram_mib": vram_mib, "elapsed_min": elapsed_min, "est_cu": est_cu},
        "training": {
            "opt_steps_total": total_opt_steps_run,
            "n_train_shards": len(train_shards),
            "best_stage_label": best_stage_label,
            "stage_history": stage_history,
            "base_ood": base_ood,
            "best_ood": best_ood,
        },
        "ood_domain_gate": best_gate,
        "export": export_info,
        "overall_pass": bool(best_gate["allow_export"]),
    }
    pkg = package_chunked_artifacts(export_dir if best_gate["allow_export"] else out_dir / "aborted_report", summary, Path(args.out_tar))
    log(f"=== Session E1 v4 Complete | gate={best_gate['verdict']} | best={best_stage_label} | tar={pkg['size_mib']:.3f} MiB (chunks={pkg['n_chunks']}) ===")
    return 0 if best_gate["allow_export"] else 2


# ---------------------------------------------------------------------------
# 7. Pure-CPU Self-Test (10 Checks, < 15s, 0 CU, 0 GPU; runs with/without torch)
# ---------------------------------------------------------------------------


def run_self_test() -> int:
    t0 = time.monotonic()
    log("=== Session E1 v4 (Chandra-OCR-2 MMFlash v4 2-Stage Endboss) CPU Self-Test ===")
    n_tests = 10
    rng_np = np.random.default_rng(7)

    # Test 1: Stage-1 Zero-Init Residual LoRA r=64 step-0 identity, Frobenius anchor & exact 58 keys
    assert len(CANONICAL_DFLASH_58_KEYS) == 58
    lora_proj_keys = [k for k in CANONICAL_DFLASH_58_KEYS if k == "fc.weight" or "_proj.weight" in k]
    assert len(lora_proj_keys) == 36
    w_base = rng_np.standard_normal((72, 80)) * 0.2
    x_in = rng_np.standard_normal((5, 80)) * 0.5
    lin_np = ZeroInitLoRALinearNP(w_base, rank=64, alpha=64.0, seed=7)
    assert float(np.max(np.abs(lin_np.forward(x_in, use_lora=True) - lin_np.forward(x_in, use_lora=False)))) == 0.0
    lin_np.lora_b = rng_np.standard_normal((72, 64)) * 0.05
    frob_direct = float(np.sum((lin_np.scale * (lin_np.lora_b @ lin_np.lora_a)) ** 2))
    assert abs(frob_direct - lora_frobenius_sq_fast_np(lin_np.lora_a, lin_np.lora_b, lin_np.scale)) < 1e-10
    log(f"[PASS 1/{n_tests}] Stage-1 Zero-Init LoRA r=64 step-0 identity (diff=0.0), Frobenius & 58 keys verified")

    # Test 2: IEEE FP32 TF32-safe Stage-1 -> Stage-2 merge equivalence (<1e-4) + EMA (0.995) + unified selector
    diff_np = float(np.max(np.abs(lin_np.forward(x_in, use_lora=True) - (x_in @ lin_np.merged_weight().T))))
    assert diff_np < 1e-12
    sh0 = np.zeros((4, 4), dtype=np.float64)
    sh1 = ema_update_np(sh0, np.ones((4, 4), dtype=np.float64), decay=0.995)
    assert abs(float(sh1[0, 0]) - 0.005) < 1e-12
    best_c = select_best_candidate_across_stages([
        {"label": "stage1_ep1", "gate": {"allow_export": True, "mean_cand_e_tau": 5.65}},
        {"label": "stage2_raw_ep2", "gate": {"allow_export": False, "mean_cand_e_tau": 5.90}},
        {"label": "stage2_ema_ep2", "gate": {"allow_export": True, "mean_cand_e_tau": 5.78}},
    ])
    assert best_c is not None and best_c["label"] == "stage2_ema_ep2"

    torch_verified = False
    try:
        import torch

        mini_cfg = {"hidden_size": 32, "num_hidden_layers": 5, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "intermediate_size": 64, "dflash_config": {"target_layer_ids": [1, 8, 15, 22, 29]}}
        mod = build_native_dflash_draft_model_lora(mini_cfg, lora_rank=64, lora_alpha=64.0)
        with torch.no_grad():
            for _, lm in mod.lora_modules():
                lm.lora_b.normal_(mean=0.0, std=0.04)
        mod.train()
        diff_pt = verify_lora_merge_equivalence_torch(mod, mini_cfg, tol=1e-4, block_sizes=(8, 16))
        assert mod.training
        merged_58 = mod.export_merged_canonical_state_dict(export_dtype=torch.float32, key_prefix="")
        full_m = build_native_dflash_draft_model_full(mini_cfg)
        full_m.load_state_dict(merged_58, strict=True)
        ema_t = TorchEMA(full_m, decay=0.995)
        with torch.no_grad():
            full_m.fc.weight.add_(0.1)
        ema_t.update(full_m)
        w_before = full_m.fc.weight.detach().clone()
        ema_t.apply_to(full_m)
        assert float((full_m.fc.weight - w_before).abs().max().item()) > 0.05
        ema_t.restore(full_m)
        assert float((full_m.fc.weight - w_before).abs().max().item()) == 0.0
        torch_verified = True
        log(f"[PASS 2/{n_tests}] IEEE FP32 LoRA r=64 -> full merge (torch={diff_pt:.1e}), EMA & unified stage selector verified")
    except ImportError:
        log(f"[PASS 2/{n_tests}] IEEE FP32 LoRA r=64 merge (np={diff_np:.1e}), EMA (0.995) & unified stage selector verified")

    # Test 3: MMFlash Visual-Dependence Weighting KL(p_vis || p_blind)
    lp_vis = np.full((6, 8), -6.0, dtype=np.float64)
    lp_vis[:, 0] = -0.05
    lp_blind = lp_vis.copy()
    lp_blind[3:, 0] = -5.5
    lp_blind[3:, 1:] = -2.1
    kl_vd = compute_topk_kl_divergence_np(lp_vis, lp_blind)
    vd_w = compute_visual_dependence_weights_np(kl_vd, beta=2.0, cap=4.0, normalize_mean=True)
    assert np.isfinite(vd_w).all() and abs(float(np.mean(vd_w)) - 1.0) < 1e-9 and float(vd_w[3:].min()) > 3.0 * float(vd_w[:3].max())
    log(f"[PASS 3/{n_tests}] MMFlash visual-dependence weighting KL(p_vis||p_blind) verified (mean=1.0, ratio={float(vd_w[3:].mean() / vd_w[:3].mean()):.2f}x)")

    # Test 4: 75/25 B16/B8 schedule, D-PACE, tiled LSE, cosine LR & v4 defaults (2400 docs, 1800 G4 / 1200 A100 / 800 L4)
    sched = parse_block_size_schedule("16,16,16,8")
    assert sched == (16, 16, 16, 8) and sched.count(16) == 3 and sched.count(8) == 1
    w_dp = compute_dpace_prefix_weights_np(np.array([0.9, 0.2, 0.8, 0.7]), rho=0.5)
    assert np.allclose(w_dp, [1.0, 0.9, 0.45, 0.36], atol=1e-12)
    z_test = rng_np.standard_normal((8, 257)) * 2.0
    lse_ref = np.max(z_test, axis=-1) + np.log(np.sum(np.exp(z_test - np.max(z_test, axis=-1, keepdims=True)), axis=-1))
    assert np.allclose(lse_ref, tiled_logsumexp_np(z_test, vocab_chunk=64), atol=1e-11)
    da = parse_args([])
    assert da.stage1_epochs == 2 and da.stage1_lora_rank == 64 and abs(da.stage1_lr - 1.5e-4) < 1e-12
    assert da.stage2_epochs == 3 and abs(da.stage2_lr - 1.2e-5) < 1e-12 and abs(da.ema_decay - 0.995) < 1e-12
    assert da.on_policy_tokens == 256 and da.blocks_per_doc == 8 and abs(da.lambda_v3_anchor - 0.08) < 1e-12
    assert probe_gpu_profile(95000)["default_max_extract_shards"] == 1800
    assert probe_gpu_profile(80000)["default_max_extract_shards"] == 1200
    assert probe_gpu_profile(24000)["default_max_extract_shards"] == 800
    log(f"[PASS 4/{n_tests}] 75/25 schedule, D-PACE, tiled LSE & v4 2-stage defaults (G4=1800/A100=1200/L4=800, 256 tok) verified")

    # Test 5: Frozen Step-0 v3 KL-anchor (0.08) finite-diff grad parity (<1e-7) & anti-forgetting drift reduction
    n_tok, h_dim, v_dim = 6, 12, 48
    h_init = rng_np.standard_normal((n_tok, h_dim)) * 0.4
    lm_w = rng_np.standard_normal((v_dim, h_dim)) * 0.3
    z_v3 = h_init @ lm_w.T
    p_v3 = np.exp(z_v3 - tiled_logsumexp_np(z_v3, 16)[:, None])
    z_t = (h_init + rng_np.standard_normal((n_tok, h_dim)) * 0.6) @ lm_w.T
    p_t = np.exp(z_t - tiled_logsumexp_np(z_t, 16)[:, None])
    kl0, anc0, _ = weighted_kl_with_v3_anchor_np(h_init, lm_w, p_t, vd_w, p_v3=p_v3, lambda_v3_anchor=0.08)
    assert abs(anc0) < 1e-12
    h_pert = h_init + rng_np.standard_normal((n_tok, h_dim)) * 0.25
    _, _, g_an = weighted_kl_with_v3_anchor_np(h_pert, lm_w, p_t, vd_w, p_v3=p_v3, lambda_v3_anchor=0.08)
    g_fd = np.zeros_like(h_pert)
    for r_i in range(n_tok):
        for c_i in range(h_dim):
            hp, hm = h_pert.copy(), h_pert.copy()
            hp[r_i, c_i] += 1e-6
            hm[r_i, c_i] -= 1e-6
            kp, ap, _ = weighted_kl_with_v3_anchor_np(hp, lm_w, p_t, vd_w, p_v3=p_v3, lambda_v3_anchor=0.08)
            km, am, _ = weighted_kl_with_v3_anchor_np(hm, lm_w, p_t, vd_w, p_v3=p_v3, lambda_v3_anchor=0.08)
            g_fd[r_i, c_i] = ((kp + ap) - (km + am)) / 2e-6
    assert float(np.max(np.abs(g_an - g_fd))) < 1e-7
    h_u, h_a = h_init.copy(), h_init.copy()
    for _ in range(25):
        _, _, gu = weighted_kl_with_v3_anchor_np(h_u, lm_w, p_t, vd_w, p_v3=None, lambda_v3_anchor=0.0)
        _, _, ga = weighted_kl_with_v3_anchor_np(h_a, lm_w, p_t, vd_w, p_v3=p_v3, lambda_v3_anchor=0.40)
        h_u -= 1.2 * gu
        h_a -= 1.2 * ga
    _, dr_u, _ = weighted_kl_with_v3_anchor_np(h_u, lm_w, p_t, vd_w, p_v3=p_v3, lambda_v3_anchor=1.0)
    kl_a, dr_a, _ = weighted_kl_with_v3_anchor_np(h_a, lm_w, p_t, vd_w, p_v3=p_v3, lambda_v3_anchor=1.0)
    assert kl_a < kl0 * 0.65 and dr_a < dr_u
    if torch_verified:
        import torch
        import torch.nn.functional as F

        ht = torch.randn(6, 32, requires_grad=True)
        lm_t = torch.randn(97, 32)
        tki = torch.randint(0, 97, (6, 12))
        tkl = torch.log_softmax(torch.randn(6, 12), dim=-1)
        hv3 = torch.randn(6, 32)
        wt = torch.from_numpy(vd_w.astype(np.float32))
        kl_f, anc_f, bi_f, _ = _tiled_weighted_kl_with_anchor_torch(ht, lm_t, tki, tkl, wt, vocab_chunk=32, h_anchor=hv3, lambda_anchor=0.08)
        (kl_f + anc_f).backward()
        gf = ht.grad.detach().clone()
        href = ht.detach().clone().requires_grad_(True)
        lg_r = href @ lm_t.t()
        lp_r = F.log_softmax(lg_r, dim=-1).gather(-1, tki)
        wn_r = wt / wt.sum()
        kl_r = (wn_r * (torch.softmax(tkl, dim=-1) * (tkl - lp_r)).sum(-1)).sum()
        zv3_r = (hv3 @ lm_t.t()).gather(-1, tki)
        anc_r = 0.08 * (wn_r * (torch.softmax(zv3_r, dim=-1) * (torch.log_softmax(zv3_r, dim=-1) - lp_r)).sum(-1)).sum()
        (kl_r + anc_r).backward()
        assert abs(float(kl_f.item()) - float(kl_r.item())) < 1e-5 and float((gf - href.grad).abs().max().item()) < 1e-5
        assert torch.equal(bi_f, lg_r.argmax(dim=-1))
    log(f"[PASS 5/{n_tests}] Step-0 v3 KL-anchor (0.08) + finite-diff grad parity verified (kl {kl0:.3f}->{kl_a:.3f}, drift {dr_a:.3f}<{dr_u:.3f})")

    # Test 6: Scaled 2,400 100% real OCR mix (30/25/25/20) + batched left-padded extraction equivalence + OOM halving
    assert compute_public_mix_quotas(2400) == {"de_handwriting": 720, "tables_scientific_docs": 600, "receipts_forms_docs": 600, "math_latex": 480}
    all_repos = [repo for item in PUBLIC_TRAIN_OCR_MIX_V4 for repo, _, _ in item["sources"]]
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
    c_img, c_txt = _extract_image_and_text_from_hf_record({"images": [dummy_img], "texts": [{"user": "q", "assistant": "v4 table"}]})
    assert c_img is not None and c_txt == "v4 table"

    def _fast_mock(repo_id: str, cfg: Any, split: str):
        if repo_id == "HuggingFaceM4/the_cauldron":
            return [{"images": [dummy_img], "texts": [{"user": "q", "assistant": f"Row {i}"}]} for i in range(10)]
        return [{"image": dummy_img, "text": f"Row {i}"} for i in range(10)]

    tr_r, rep_r = build_public_streaming_train_corpus(20, seed=42, enable_streaming=True, per_source_timeout_s=5.0, loader_fn=_fast_mock)
    assert len(tr_r) == 20 and rep_r["real_ocr_ratio"] == 1.0 and rep_r["fallback_records"] == 0
    lp_ids, lp_mask, lp_cnt = left_pad_sequence_batch_np([[1, 2], [3, 4, 5, 6]], pad_token_id=999)
    assert lp_ids.shape == (2, 4) and lp_cnt == [2, 0] and int(lp_mask[0, :2].sum()) == 0
    assert trim_batched_generated_tokens([10, 20, 888, 999], pad_token_id=999, eos_token_ids=[888]) == [10, 20, 888]
    assert [next_oom_fallback_batch_size(x) for x in (8, 4, 2, 1)] == [4, 2, 1, 1]
    log(f"[PASS 6/{n_tests}] Scaled 2,400 real OCR mix (30/25/25/20), left-padded batched trim & OOM halving verified")

    # Test 7: 5-domain OCR corpus, disjoint OOD split, lockstep slicer & warm-start chain (v3 -> v1 -> FSCCS)
    corpus = build_multimodal_ocr_corpus(n_per_domain=4, seed=42)
    tr_c, ev_c = split_train_eval_ocr_disjoint(corpus, eval_frac=0.25, seed=42)
    assert len(tr_c) == 15 and all(len(ev_c[d]) == 1 for d in OCR_DOMAINS)
    assert DEFAULT_MMFLASH_SOURCES == ("Scientist42/chandra-ocr-2-mmflash-dpace-v3", "Scientist42/chandra-ocr-2-mmflash-dpace", "FSCCS/Qwen3.5-4B-MMFlash")
    assert detect_dflash_key_prefix(["model.fc.weight"]) == "model." and detect_dflash_key_prefix(["fc.weight"]) == ""
    log(f"[PASS 7/{n_tests}] 5-domain OCR corpus, disjoint OOD split & warm-start chain (v3->v1->FSCCS) verified")

    # Test 8: Strict 5-domain dual-block OOD gate over live v3 baseline (delta_b16 >= +0.20, drop_b16 <= 0.02, drop_b8 <= 0.03)
    base_v3 = {
        "de_docs": {"e_tau_b8": 3.8092, "e_tau_b16": 4.0278},
        "en_papers": {"e_tau_b8": 4.8618, "e_tau_b16": 6.2083},
        "handwriting_forms": {"e_tau_b8": 4.0132, "e_tau_b16": 4.7639},
        "math_latex": {"e_tau_b8": 4.8289, "e_tau_b16": 5.9583},
        "tables_html": {"e_tau_b8": 5.0000, "e_tau_b16": 6.1667},
    }  # mean_b16 = 5.4250
    good_v4 = {
        "de_docs": {"e_tau_b8": 4.10, "e_tau_b16": 4.55},
        "en_papers": {"e_tau_b8": 4.95, "e_tau_b16": 6.38},
        "handwriting_forms": {"e_tau_b8": 4.25, "e_tau_b16": 5.15},
        "math_latex": {"e_tau_b8": 4.92, "e_tau_b16": 6.12},
        "tables_html": {"e_tau_b8": 4.98, "e_tau_b16": 6.15},  # -0.0167 <= 0.02, -0.02 <= 0.03
    }  # mean_b16 = 5.6700 (+0.2450 >= +0.20)
    gp = evaluate_dual_block_ood_gate(base_v3, good_v4)
    assert gp["allow_export"] and gp["verdict"] == "PASS_EXPORT_APPROVED"
    reg_b16 = copy.deepcopy(good_v4)
    reg_b16["tables_html"]["e_tau_b16"] = 6.14  # -0.0267 > 0.02 -> ABORT
    assert evaluate_dual_block_ood_gate(base_v3, reg_b16)["verdict"] == "ABORTED_OOD_REGRESSION"
    reg_b8 = copy.deepcopy(good_v4)
    reg_b8["tables_html"]["e_tau_b8"] = 4.96  # -0.04 > 0.03 -> ABORT
    assert evaluate_dual_block_ood_gate(base_v3, reg_b8)["verdict"] == "ABORTED_OOD_REGRESSION"
    low_gain = copy.deepcopy(base_v3)
    low_gain["de_docs"]["e_tau_b16"] = 4.60  # +0.1144 < +0.20 -> ABORT
    assert evaluate_dual_block_ood_gate(base_v3, low_gain)["verdict"] == "ABORTED_INSUFFICIENT_GAIN"
    log(f"[PASS 8/{n_tests}] Strict 5-domain dual-block OOD gate over live v3 baseline (delta>=+0.20, drop<=0.02/0.03) verified")

    # Test 9: Clean 58-tensor model.safetensors export (excludes legacy *_summary.json!) + BF16/FP8 scripts + JSON/exit guard
    assert should_copy_warmstart_file("config.json") and should_copy_warmstart_file("modeling_dflash.py")
    assert not should_copy_warmstart_file("chandra2_mmflash_dpace_summary.json")
    assert not should_copy_warmstart_file("chandra2_mmflash_v3_summary.json")
    assert not should_copy_warmstart_file("sha256_manifest.json")
    with tempfile.TemporaryDirectory(prefix="orion_mmv4_st_") as td:
        td_p = Path(td)
        exp_dir = td_p / "chandra2-mmflash-v4"
        synth_58 = {k: np.zeros((4, 4) if (k == "fc.weight" or "_proj.weight" in k) else (4,), dtype=np.float32) for k in CANONICAL_DFLASH_58_KEYS}
        st_info = write_safetensors_numpy(exp_dir / "model.safetensors", synth_58, metadata={"format": "pt"})
        hdr, _ = read_safetensors_header(exp_dir / "model.safetensors")
        st_keys = [k for k in hdr if k != "__metadata__"]
        assert len(st_keys) == 58 and set(st_keys) == set(CANONICAL_DFLASH_58_KEYS)
        write_strict_json(exp_dir / "config.json", {"architectures": ["DFlashDraftModel"], "block_size": 16})
        write_mmflash_v4_deployment_bundle(exp_dir, "chandra2-mmflash-v4", DEFAULT_TEACHER_REPO, DEFAULT_MMFLASH_SOURCES[0])
        for fname in ("vllm_launch_rtx3090.sh", "sglang_launch_rtx3090.sh", "vllm_launch_fp8_hopper_ada.sh", "sglang_launch_fp8_hopper_ada.sh", "MODEL_CARD.md"):
            assert (exp_dir / fname).is_file(), f"Missing bundle file: {fname}"
        pkg = package_chunked_artifacts(exp_dir, {"job": "self_test_e1_v4", "training": {"best_stage_label": "stage2_ema_ep2"}, "ood_domain_gate": gp, "export": st_info}, td_p / "out_w5_chandra2_mmflash_v4.tar.gz")
        assert (exp_dir / "sha256_manifest.json").is_file() and Path(pkg["tar_path"]).is_file() and pkg["size_bytes"] > 500
    nan_bad = False
    try:
        sanitize_finite({"bad": float("nan")})
    except ValueError:
        nan_bad = True
    assert nan_bad
    assert check_budget_guard(time.monotonic() - 4000.0, max_wall_min=55.0, cu_per_hour=13.0, cu_cap=14.0)[0]
    flush_and_exit_if_stranded_threads(0, grace_s=0.05)
    log(f"[PASS 9/{n_tests}] Clean 58-tensor model.safetensors export (0 legacy JSON leak) + bundle + guards verified")

    # Test 10: Source hygiene (pure ASCII, zero em/en-dashes, zero PII / host paths)
    src = Path(__file__).read_text(encoding="utf-8")
    assert all(ord(c) < 128 for c in src), "Non-ASCII byte in script source"
    assert "\u2014" not in src and "\u2013" not in src
    assert not re.search(r"/home/[a-zA-Z0-9_]+|192\.168\.|100\.\d+\.\d+\.\d+", src)
    elapsed = time.monotonic() - t0
    log(f"[PASS 10/{n_tests}] Source hygiene (pure ASCII, 0 dashes, 0 PII) verified | total={elapsed:.2f}s")
    log(f"=== SESSION E1 v4 (CHANDRA-OCR-2 MMFLASH v4) ALL {n_tests}/{n_tests} SELF-TESTS PASSED ===")
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Session E1 v4: Chandra-OCR-2 MMFlash v4 2-Stage Anti-Forgetting Trainer.")
    ap.add_argument("--self-test", action="store_true", help="Run offline pure-CPU self-test (<15s, 0 CU) and exit.")
    ap.add_argument("--teacher-repo", default=os.environ.get("ORION_CHANDRA2_TEACHER", DEFAULT_TEACHER_REPO))
    ap.add_argument("--mmflash-sources", default=os.environ.get("ORION_CHANDRA2_MMFLASH_SOURCES", ",".join(DEFAULT_MMFLASH_SOURCES)))
    ap.add_argument("--out-dir", default=os.environ.get("ORION_OUT_DIR", str(DEFAULT_WORK_ROOT / "out_chandra2_mmflash_v4")))
    ap.add_argument("--out-tar", default=os.environ.get("ORION_OUT_TAR", str(DEFAULT_WORK_ROOT / "out_w5_chandra2_mmflash_v4.tar.gz")))
    ap.add_argument("--n-train-shards", type=int, default=int(os.environ.get("ORION_TRAIN_SHARDS", "0")), help="0 = auto (2400 G4/A100, 1200 L4).")
    ap.add_argument("--max-extract-shards", type=int, default=int(os.environ.get("ORION_MAX_EXTRACT_SHARDS", "0")), help="0 = auto (1800 G4, 1200 A100, 800 L4).")
    ap.add_argument("--extract-batch-size", type=int, default=int(os.environ.get("ORION_EXTRACT_BATCH_SIZE", "0")), help="0 = auto (8 G4/A100, 4 L4); OOM halves 8->4->2->1.")
    ap.add_argument("--eval-n-per-domain", type=int, default=int(os.environ.get("ORION_EVAL_N_PER_DOMAIN", "16")))
    ap.add_argument("--stream-public", action="store_true", default=(os.environ.get("ORION_STREAM_PUBLIC", "1") != "0"))
    ap.add_argument("--no-stream-public", dest="stream_public", action="store_false")
    ap.add_argument("--stream-timeout-s", type=float, default=float(os.environ.get("ORION_STREAM_TIMEOUT_S", str(DEFAULT_STREAM_TIMEOUT_S))))
    ap.add_argument("--eval-omnidocbench", action="store_true", default=False, help="Optional eval-only OmniDocBench check (NEVER trained on).")
    ap.add_argument("--eval-omnidocbench-max", type=int, default=int(os.environ.get("ORION_EVAL_OMNIDOC_MAX", "24")))
    ap.add_argument("--block-size-schedule", default=os.environ.get("ORION_BLOCK_SIZE_SCHEDULE", ",".join(str(x) for x in DEFAULT_BLOCK_SIZE_SCHEDULE)))
    ap.add_argument("--on-policy-tokens", type=int, default=int(os.environ.get("ORION_ON_POLICY_TOKENS", str(DEFAULT_ON_POLICY_TOKENS))))
    ap.add_argument("--topk-logits", type=int, default=int(os.environ.get("ORION_TOPK_LOGITS", str(DEFAULT_TOPK_LOGITS))))
    ap.add_argument("--blocks-per-doc", type=int, default=int(os.environ.get("ORION_BLOCKS_PER_DOC", str(DEFAULT_BLOCKS_PER_DOC))))
    ap.add_argument("--stage1-epochs", type=int, default=int(os.environ.get("ORION_STAGE1_EPOCHS", str(DEFAULT_STAGE1_EPOCHS))))
    ap.add_argument("--stage1-lora-rank", type=int, default=int(os.environ.get("ORION_STAGE1_LORA_RANK", str(DEFAULT_STAGE1_LORA_RANK))))
    ap.add_argument("--stage1-lora-alpha", type=float, default=float(os.environ.get("ORION_STAGE1_LORA_ALPHA", str(DEFAULT_STAGE1_LORA_ALPHA))))
    ap.add_argument("--stage1-lr", type=float, default=float(os.environ.get("ORION_STAGE1_LR", str(DEFAULT_STAGE1_LR))))
    ap.add_argument("--stage1-lambda-lora", type=float, default=float(os.environ.get("ORION_STAGE1_LAMBDA_LORA", str(DEFAULT_STAGE1_LAMBDA_LORA))))
    ap.add_argument("--stage2-epochs", type=int, default=int(os.environ.get("ORION_STAGE2_EPOCHS", str(DEFAULT_STAGE2_EPOCHS))))
    ap.add_argument("--stage2-lr", type=float, default=float(os.environ.get("ORION_STAGE2_LR", str(DEFAULT_STAGE2_LR))))
    ap.add_argument("--ema-decay", type=float, default=float(os.environ.get("ORION_EMA_DECAY", str(DEFAULT_EMA_DECAY))))
    ap.add_argument("--grad-accum", type=int, default=int(os.environ.get("ORION_GRAD_ACCUM", str(DEFAULT_GRAD_ACCUM))))
    ap.add_argument("--weight-decay", type=float, default=float(os.environ.get("ORION_WEIGHT_DECAY", str(DEFAULT_WEIGHT_DECAY))))
    ap.add_argument("--warmup-frac", type=float, default=float(os.environ.get("ORION_WARMUP_FRAC", str(DEFAULT_WARMUP_FRAC))))
    ap.add_argument("--dpace-rho", type=float, default=float(os.environ.get("ORION_DPACE_RHO", str(DEFAULT_DPACE_RHO))))
    ap.add_argument("--visual-dep-beta", type=float, default=float(os.environ.get("ORION_VISUAL_DEP_BETA", str(DEFAULT_VISUAL_DEP_BETA))))
    ap.add_argument("--visual-dep-cap", type=float, default=float(os.environ.get("ORION_VISUAL_DEP_CAP", str(DEFAULT_VISUAL_DEP_CAP))))
    ap.add_argument("--visual-dep-scale", type=float, default=float(os.environ.get("ORION_VISUAL_DEP_SCALE", str(DEFAULT_VISUAL_DEP_SCALE))))
    ap.add_argument("--lambda-v3-anchor", type=float, default=float(os.environ.get("ORION_LAMBDA_V3_ANCHOR", str(DEFAULT_LAMBDA_V3_ANCHOR))))
    ap.add_argument("--max-seq-len", type=int, default=int(os.environ.get("ORION_MAX_SEQ_LEN", "2048")))
    ap.add_argument("--max-image-pixels", type=int, default=int(os.environ.get("ORION_MAX_IMAGE_PIXELS", "262144")))
    ap.add_argument("--max-domain-drop-b16", type=float, default=float(os.environ.get("ORION_MAX_DROP_B16", str(DEFAULT_MAX_DOMAIN_DROP_B16))))
    ap.add_argument("--max-domain-drop-b8", type=float, default=float(os.environ.get("ORION_MAX_DROP_B8", str(DEFAULT_MAX_DOMAIN_DROP_B8))))
    ap.add_argument("--min-overall-gain-b16", type=float, default=float(os.environ.get("ORION_MIN_GAIN_B16", str(DEFAULT_MIN_OVERALL_GAIN_B16))))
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
