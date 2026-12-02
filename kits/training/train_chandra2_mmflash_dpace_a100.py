#!/usr/bin/env python3
"""
Workstation Orion Wave 5 - Session E1: Chandra-OCR-2 MMFlash Block-Diffusion D-PACE Trainer.

Target hardware:
  - Training: Colab A100-40/80GB or L4-24GB (budget guard: ~15-25 CU, <= 45 min wall-clock).
  - Serving: RTX 3090 (sm_86, 24 GiB) via SGLang (`--speculative-algorithm DFLASH`) or vLLM
    (`--speculative-config '{"method": "dflash", ...}'`), plus ThinkPad P52 validation.

Architecture & Algorithm:
  1. Frozen Teacher Backbone (0.00% target drift):
     Loads `datalab-to/chandra-ocr-2` (`Qwen3_5ForConditionalGeneration`, BF16, V=248,320,
     H=2,560, 32 layers) with 100% of parameters frozen (`vision_encoder`, all 32 Qwen3.5
     layers, `embed_tokens`, `lm_head`).
  2. Vision-Free Block-Diffusion Drafter Warm-Start:
     Warm-starts from `FSCCS/Qwen3.5-4B-MMFlash` (`DFlashDraftModel`, `block_size=16`,
     `target_layer_ids=[1, 8, 15, 22, 29]`, ~537M params) reading live post-vision fused
     hidden states directly from the frozen Chandra-2 teacher layers.
  3. MMFlash Visual-Grounding-Weighted Forward-KL + AngelSpec D-PACE Loss:
     - Computes per-token visual grounding weight from KL divergence between teacher
       distributions with-image vs without-image:
         w_vis(t) = 1.0 + beta_vis * clamp(KL(p_img(t) || p_noimg(t)), 0, kl_cap)
     - Combines visual grounding weight with block-position D-PACE prefix weights
       (rho=0.5) over exact tiled full-vocab (V=248,320, vocab_chunk=8192) online
       logsumexp Forward-KL (zero logit OOM, < 16 MiB per vocab tile).
  4. Deterministic 5-Domain Multimodal OCR Corpus + Strict OOD Gate:
     Generates crisp digital + scanned/noisy/skewed document images paired with exact
     Markdown/HTML/LaTeX ground truth across 5 domains (`de_docs`, `math_latex`,
     `tables_html`, `handwriting_forms`, `en_papers`), with optional timeout-guarded HF
     OCR augmentation and strictly disjoint prompt-group OOD holdout.
     Evaluates Baseline (`FSCCS/Qwen3.5-4B-MMFlash` zero-shot on Chandra-2) vs Tuned
     (`Chandra-2-MMFlash`) E[tau] at block_size=8 and block_size=16 across all 5 unseen
     OOD domains. Exports drop-in SGLang/vLLM HF Safetensors ONLY on `PASS_EXPORT_APPROVED`.

Usage:
  Pure-CPU self-test (0 CU, 0 GPU, < 15s):
    python3 train_chandra2_mmflash_dpace_a100.py --self-test

  Colab A100/L4 training run:
    python3 train_chandra2_mmflash_dpace_a100.py --out-dir /content/out_chandra2_mmflash

Pure ASCII, zero host paths, zero PII, RLIMIT_CORE=0, strict allow_nan=False JSON.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import copy
import datetime
import gc
import hashlib
import importlib.metadata
import inspect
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
# 1. Core-Dump Safety, Pure-ASCII Strict JSON & Runtime Guards
# ---------------------------------------------------------------------------


def enforce_no_core_dumps() -> None:
    """Disable core dumps (RLIMIT_CORE=0) for this process and child processes."""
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
    "math_latex",
    "tables_html",
    "handwriting_forms",
    "en_papers",
)

OCR_DOMAIN_WEIGHTS: Dict[str, float] = {
    "de_docs": 0.22,
    "math_latex": 0.20,
    "tables_html": 0.22,
    "handwriting_forms": 0.18,
    "en_papers": 0.18,
}
assert abs(sum(OCR_DOMAIN_WEIGHTS.values()) - 1.0) < 1e-9

DEFAULT_TEACHER_REPO = "datalab-to/chandra-ocr-2"
DEFAULT_MMFLASH_REPO = "FSCCS/Qwen3.5-4B-MMFlash"
DEFAULT_TARGET_LAYER_IDS: Tuple[int, ...] = (1, 8, 15, 22, 29)
DEFAULT_BLOCK_SIZE = 16
DEFAULT_EVAL_BLOCK_SIZES: Tuple[int, ...] = (8, 16)
DEFAULT_OCR_PROMPT = (
    "Convert this document page into clean GitHub-flavored Markdown "
    "preserving all text, HTML tables, form fields, and LaTeX math equations exactly."
)
DEFAULT_MAX_WALL_MIN = 45.0
DEFAULT_BUDGET_CU_CAP = 25.0
CHUNK_MAX_BYTES = 28 * 1024 * 1024  # Safe <= 28 MiB Colab HTTP chunk transfer limit

# Optional ungated HF OCR datasets (best-effort with hard timeout and offline fallback)
OPTIONAL_HF_OCR_DATASETS: Dict[str, List[Tuple[str, Optional[str], str]]] = {
    "tables_html": [
        ("naver-clova-ix/cord-v2", None, "train"),
    ],
    "math_latex": [
        ("linxy/LaTeX_OCR", "human_handwrite", "train"),
    ],
    "en_papers": [
        ("HuggingFaceM4/DocumentVQA", None, "train"),
    ],
}


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [w5-chandra2-mmflash] {msg}", flush=True)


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
    """Atomically write strict RFC-8259 JSON with allow_nan=False."""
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
    """Return (should_stop, elapsed_min, est_cu) enforcing time and CU ceilings."""
    elapsed_min = max(0.0, (time.monotonic() - start_mono) / 60.0)
    est_cu = (elapsed_min / 60.0) * max(0.0, float(cu_per_hour))
    stop = (max_wall_min > 0.0 and elapsed_min >= max_wall_min) or (cu_cap > 0.0 and est_cu >= cu_cap)
    return stop, round(elapsed_min, 2), round(est_cu, 3)


def probe_gpu_profile(vram_mib: int) -> Dict[str, Any]:
    """Select safe A100/L4/CPU training hyperparameters and CU/hr estimate."""
    vm = int(vram_mib)
    if vm >= 70000:
        return {
            "tier": "a100_80gb",
            "grad_ckpt": False,
            "batch_size": 4,
            "grad_accum": 4,
            "vocab_chunk": 8192,
            "cu_per_hour": 13.0,
        }
    if vm >= 36000:
        return {
            "tier": "a100_40gb",
            "grad_ckpt": False,
            "batch_size": 2,
            "grad_accum": 8,
            "vocab_chunk": 8192,
            "cu_per_hour": 11.8,
        }
    if vm >= 20000:
        return {
            "tier": "l4_24gb",
            "grad_ckpt": True,
            "batch_size": 1,
            "grad_accum": 16,
            "vocab_chunk": 4096,
            "cu_per_hour": 5.0,
        }
    return {
        "tier": "cpu_fallback",
        "grad_ckpt": False,
        "batch_size": 1,
        "grad_accum": 4,
        "vocab_chunk": 2048,
        "cu_per_hour": 0.0,
    }


# ---------------------------------------------------------------------------
# 2. Pure-Python Minimal Safetensors Writer/Reader (Zero Extra Deps for Tests)
# ---------------------------------------------------------------------------


_NP_TO_ST_DTYPE: Dict[str, str] = {
    "float32": "F32",
    "float16": "F16",
    "int32": "I32",
    "int64": "I64",
    "uint8": "U8",
}
_ST_TO_NP_DTYPE: Dict[str, Any] = {
    "F32": np.float32,
    "F16": np.float16,
    "I32": np.int32,
    "I64": np.int64,
    "U8": np.uint8,
}


def write_safetensors_numpy(
    path: Path,
    tensors: Mapping[str, np.ndarray],
    metadata: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Write a spec-compliant HuggingFace `.safetensors` file atomically from NumPy arrays."""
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
        header[name] = {
            "dtype": _NP_TO_ST_DTYPE[dt_name],
            "shape": list(arr.shape),
            "data_offsets": [offset, end],
        }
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
    return {
        "path": str(path),
        "n_tensors": len(tensors),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def read_safetensors_header(path: Path) -> Tuple[Dict[str, Any], int]:
    """Validate safetensors binary framing and return (header_dict, data_start_offset)."""
    total_bytes = path.stat().st_size
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header length: {path}")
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
# 3. Deterministic 5-Domain Multimodal OCR Corpus Generator (PIL + Scan Aug)
# ---------------------------------------------------------------------------


def _load_pil_font(size: int, bold: bool = False, mono: bool = False):
    from PIL import ImageFont

    candidates: List[str] = []
    if mono:
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
        ]
    else:
        candidates = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/TTF/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    for fp in candidates:
        if os.path.isfile(fp):
            try:
                return ImageFont.truetype(fp, size)
            except OSError:
                continue
    return ImageFont.load_default()


def apply_scan_augmentations(img: Any, rng: random.Random, *, strong: bool = False) -> Any:
    """Apply deterministic clean-vs-scanned document degradations (paper tint, skew, vignette, grain)."""
    from PIL import Image, ImageFilter

    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape

    # Paper tint (warm off-white / slightly aged scan)
    if strong or rng.random() < 0.65:
        tint = np.array(
            [
                rng.uniform(0.95, 1.00),
                rng.uniform(0.94, 0.99),
                rng.uniform(0.90, 0.98),
            ],
            dtype=np.float32,
        )
        arr *= tint[None, None, :]

    # Subtle scanner illumination gradient / vignette
    if strong or rng.random() < 0.50:
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        grad = 1.0 - rng.uniform(0.02, 0.08 if strong else 0.05) * (xx * xx + yy * yy)
        arr *= grad[:, :, None]

    # Sensor noise
    sigma = rng.uniform(3.0, 8.5) if strong else rng.uniform(0.5, 3.5)
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    arr += np_rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
    out = Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), mode="RGB")

    # Slight deskew rotation
    if strong or rng.random() < 0.55:
        angle = rng.uniform(-2.4, 2.4) if strong else rng.uniform(-1.3, 1.3)
        fill = (246, 245, 242)
        out = out.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=fill)

    # Mild scanner blur on a subset
    if strong and rng.random() < 0.45:
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.7)))

    return out


def _render_de_doc(idx: int, rng: random.Random) -> Dict[str, Any]:
    """Render German business letter / invoice / technical spec with authentic umlauts."""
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
    firm = firms[fam]
    city = cities[(idx * 3 + fam) % len(cities)]
    doc_no = f"RE-2026-{(1040 + idx * 17) % 9999:04d}"
    day = 1 + (idx % 27)
    month = 1 + ((idx // 3) % 12)
    netto = round(480.0 + (idx % 19) * 137.50, 2)
    mwst = round(netto * 0.19, 2)
    brutto = round(netto + mwst, 2)
    clauses = [
        f"Die Pr\u00fcfung der gelieferten Baugruppen erfolgt gem\u00e4\u00df DIN EN ISO 9001 innerhalb von {7 + (idx % 14)} Werktagen.",
        f"S\u00e4mtliche Gew\u00e4hrleistungsanspr\u00fcche richten sich nach \u00a7 437 BGB; Erf\u00fcllungsort ist {city}.",
        f"Der j\u00e4hrliche Wirkungsgrad betr\u00e4gt {88.2 + (idx % 9) * 0.8:.1f} Prozent bei einer Vorlauftemperatur von {45 + (idx % 15)} Grad Celsius.",
        f"Bitte \u00fcberweisen Sie den Gesamtbetrag ohne Abzug unter Angabe der Belegnummer {doc_no}.",
    ]
    title = f"Leistungsnachweis & Abrechnung {doc_no}"
    md_lines = [
        f"# {title}",
        "",
        f"**Aussteller:** {firm}, {city}  ",
        f"**Datum:** {day:02d}.{month:02d}.2026 | **Aktenzeichen:** AZ-{fam:02d}-{idx:03d}",
        "",
        "## Leistungsbeschreibung",
        f"- {clauses[idx % len(clauses)]}",
        f"- {clauses[(idx + 1) % len(clauses)]}",
        "",
        "## Betrags\u00fcbersicht",
        f"- Nettobetrag: {netto:.2f} EUR",
        f"- Umsatzsteuer (19%): {mwst:.2f} EUR",
        f"- **Gesamtbetrag:** {brutto:.2f} EUR",
    ]
    gt_text = "\n".join(md_lines)

    w, h = 768, 576
    img = Image.new("RGB", (w, h), (255, 255, 255))
    dr = ImageDraw.Draw(img)
    f_h1 = _load_pil_font(22, bold=True)
    f_h2 = _load_pil_font(17, bold=True)
    f_bd = _load_pil_font(14, bold=False)
    y = 28
    dr.text((36, y), title, fill=(15, 20, 30), font=f_h1)
    y += 34
    dr.line([(36, y), (w - 36, y)], fill=(60, 75, 95), width=2)
    y += 16
    dr.text((36, y), f"Aussteller: {firm}, {city}", fill=(25, 25, 25), font=f_bd)
    y += 22
    dr.text((36, y), f"Datum: {day:02d}.{month:02d}.2026   |   Aktenzeichen: AZ-{fam:02d}-{idx:03d}", fill=(40, 40, 40), font=f_bd)
    y += 34
    dr.text((36, y), "Leistungsbeschreibung", fill=(20, 35, 60), font=f_h2)
    y += 28
    for c_line in (clauses[idx % len(clauses)], clauses[(idx + 1) % len(clauses)]):
        words = c_line.split()
        cur_ln = "- "
        for wd in words:
            if len(cur_ln) + len(wd) + 1 > 76:
                dr.text((40, y), cur_ln, fill=(20, 20, 20), font=f_bd)
                y += 22
                cur_ln = "  " + wd
            else:
                cur_ln += (" " if len(cur_ln) > 2 else "") + wd
        dr.text((40, y), cur_ln, fill=(20, 20, 20), font=f_bd)
        y += 26
    y += 14
    dr.text((36, y), "Betrags\u00fcbersicht", fill=(20, 35, 60), font=f_h2)
    y += 28
    dr.rectangle([(36, y), (w - 36, y + 96)], outline=(120, 130, 145), width=1, fill=(248, 250, 252))
    dr.text((52, y + 12), f"Nettobetrag:          {netto:10.2f} EUR", fill=(20, 20, 20), font=_load_pil_font(14, mono=True))
    dr.text((52, y + 38), f"Umsatzsteuer (19%):   {mwst:10.2f} EUR", fill=(20, 20, 20), font=_load_pil_font(14, mono=True))
    dr.text((52, y + 66), f"Gesamtbetrag:         {brutto:10.2f} EUR", fill=(10, 15, 25), font=_load_pil_font(15, bold=True, mono=True))

    img = apply_scan_augmentations(img, rng, strong=(idx % 3 == 0))
    return {
        "id": f"de_docs_{idx:04d}",
        "domain": "de_docs",
        "group_key": f"de_docs:fam_{fam}",
        "image": img,
        "prompt": DEFAULT_OCR_PROMPT,
        "ground_truth": gt_text,
        "source": "synthetic_ocr",
    }


def _render_math_latex(idx: int, rng: random.Random) -> Dict[str, Any]:
    """Render crisp mathematical equations (matplotlib mathtext with clean PIL fallback)."""
    from PIL import Image, ImageDraw

    fam = idx % 8
    a = 2 + (idx % 7)
    b = 3 + ((idx * 3) % 9)
    n = 2 + (idx % 5)
    templates: List[Tuple[str, str, str]] = [
        (
            "Gaussian Integral & Normalization",
            rf"\int_{{-\infty}}^{{\infty}} e^{{-{a}x^2 + {b}x}} \, dx = \sqrt{{\frac{{\pi}}{{{a}}}}} \exp\left(\frac{{{b}^2}}{{{4 * a}}}\right)",
            f"Note: converges strictly for Re(a) = {a} > 0.",
        ),
        (
            "Damped Harmonic Oscillator",
            rf"m \frac{{d^2 x}}{{dt^2}} + {a} \frac{{dx}}{{dt}} + {b} x(t) = F_0 \cos(\omega t)",
            f"Quality factor Q = sqrt(m * {b}) / {a}.",
        ),
        (
            "Kullback-Leibler Divergence",
            rf"D_{{\mathrm{{KL}}}}(P \parallel Q) = \sum_{{i=1}}^{{{n * 10}}} P(x_i) \log \frac{{P(x_i)}}{{Q(x_i)}} \ge 0",
            "Equality holds if and only if P(x_i) = Q(x_i) for all i.",
        ),
        (
            "Euler-Lagrange Field Equation",
            rf"\frac{{\partial \mathcal{{L}}}}{{\partial \phi}} - \partial_\mu \left(\frac{{\partial \mathcal{{L}}}}{{\partial (\partial_\mu \phi)}}\right) = 0",
            f"Evaluated on {n}-dimensional Minkowski spacetime.",
        ),
        (
            "Taylor Remainder Bound",
            rf"f(x) = \sum_{{k=0}}^{{{n}}} \frac{{f^{{(k)}}({a})}}{{k!}} (x - {a})^k + R_{{{n}}}(x)",
            f"Lagrange remainder scales as |x - {a}|^{n + 1} / ({n + 1})!.",
        ),
        (
            "Eigenvalue Trace Identity",
            rf"\operatorname{{tr}}(A^{{{n}}}) = \sum_{{j=1}}^{{{b}}} \lambda_j^{{{n}}}, \quad \det(A) = \prod_{{j=1}}^{{{b}}} \lambda_j",
            f"Valid for any {b}x{b} matrix over C.",
        ),
        (
            "Maxwell-Faraday Induction Law",
            rf"\nabla \times \mathbf{{E}} = -\frac{{\partial \mathbf{{B}}}}{{\partial t}}, \quad \oint_{{\partial \Sigma}} \mathbf{{E}} \cdot d\mathbf{{l}} = -\frac{{d\Phi_B}}{{dt}}",
            f"Loop index k = {a}, flux factor {b}.",
        ),
        (
            "Softmax Temperature Gradient",
            rf"\frac{{\partial \log p_i}}{{\partial z_j}} = \frac{{1}}{{\tau}} \left(\delta_{{ij}} - \frac{{e^{{z_j / \tau}}}}{{\sum_k e^{{z_k / \tau}}}}\right)",
            f"Temperature parameter tau = {a / 10.0:.1f}.",
        ),
    ]
    heading, latex_eq, note = templates[fam]
    gt_text = f"## {heading}\n\n$$\n{latex_eq}\n$$\n\n{note}"

    w, h = 768, 448
    img = None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(w / 100.0, h / 100.0), dpi=100, facecolor="white")
        fig.text(0.06, 0.84, heading, fontsize=15, fontweight="bold", color="#111827")
        fig.text(0.50, 0.50, f"${latex_eq}$", fontsize=17, ha="center", va="center", color="#0f172a")
        fig.text(0.06, 0.14, note, fontsize=11, color="#334155")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, facecolor="white")
        plt.close(fig)
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
    except Exception:
        img = Image.new("RGB", (w, h), (255, 255, 255))
        dr = ImageDraw.Draw(img)
        dr.text((36, 40), heading, fill=(15, 20, 30), font=_load_pil_font(20, bold=True))
        dr.rectangle([(36, 120), (w - 36, 260)], outline=(100, 110, 125), width=2, fill=(249, 250, 251))
        dr.text((52, 175), latex_eq[:68], fill=(10, 15, 25), font=_load_pil_font(15, mono=True))
        dr.text((36, 310), note, fill=(45, 55, 70), font=_load_pil_font(14))

    img = apply_scan_augmentations(img, rng, strong=(idx % 4 == 0))
    return {
        "id": f"math_latex_{idx:04d}",
        "domain": "math_latex",
        "group_key": f"math_latex:fam_{fam}",
        "image": img,
        "prompt": DEFAULT_OCR_PROMPT,
        "ground_truth": gt_text,
        "source": "synthetic_ocr",
    }


def _render_table_html(idx: int, rng: random.Random) -> Dict[str, Any]:
    """Render structured multi-column tables paired with exact HTML ground truth."""
    from PIL import Image, ImageDraw

    fam = idx % 8
    headers_sets = [
        ("Component", "Q1 (kEUR)", "Q2 (kEUR)", "YoY Delta"),
        ("Kernel", "Latency (ms)", "BW (GB/s)", "Status"),
        ("Sample ID", "pH", "Temp (C)", "Yield (%)"),
        ("Route", "Distance (km)", "Transit (h)", "Load (%)"),
        ("Region", "Units", "Revenue (M)", "Margin (%)"),
        ("Layer", "Params (M)", "VRAM (MiB)", "Quant"),
        ("Sensor", "Min (V)", "Max (V)", "Drift (mV)"),
        ("Batch", "Input (kg)", "Output (kg)", "Loss (%)"),
    ]
    hdr = headers_sets[fam]
    n_rows = 4 + (idx % 3)
    rows: List[Tuple[str, str, str, str]] = []
    for r in range(n_rows):
        c0 = f"Item-{fam + 1}.{r + 1}"
        c1 = f"{10.0 + ((idx * 7 + r * 13) % 90) * 1.25:.2f}"
        c2 = f"{20.0 + ((idx * 5 + r * 19) % 80) * 1.10:.2f}"
        c3 = f"{(-5.0 + ((idx + r * 11) % 25) * 0.8):+.1f}%"
        rows.append((c0, c1, c2, c3))

    html_lines = [
        f"### Table {idx + 1}: {hdr[0]} Summary",
        "",
        "<table>",
        "  <thead>",
        "    <tr>" + "".join(f"<th>{h_col}</th>" for h_col in hdr) + "</tr>",
        "  </thead>",
        "  <tbody>",
    ]
    for row in rows:
        html_lines.append("    <tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>")
    html_lines.extend(["  </tbody>", "</table>"])
    gt_text = "\n".join(html_lines)

    w, h = 768, 480
    img = Image.new("RGB", (w, h), (255, 255, 255))
    dr = ImageDraw.Draw(img)
    f_title = _load_pil_font(18, bold=True)
    f_th = _load_pil_font(14, bold=True)
    f_td = _load_pil_font(14, mono=True)
    dr.text((36, 26), f"Table {idx + 1}: {hdr[0]} Summary", fill=(15, 20, 30), font=f_title)

    x0, y0 = 36, 74
    col_w = [190, 168, 168, 170]
    row_h = 44
    # Header background
    dr.rectangle([(x0, y0), (x0 + sum(col_w), y0 + row_h)], fill=(230, 236, 244), outline=(70, 80, 95), width=2)
    cx = x0
    for j, h_col in enumerate(hdr):
        dr.text((cx + 12, y0 + 13), h_col, fill=(15, 23, 42), font=f_th)
        cx += col_w[j]
        if j < len(hdr) - 1:
            dr.line([(cx, y0), (cx, y0 + row_h * (n_rows + 1))], fill=(120, 130, 145), width=1)
    for r, row in enumerate(rows):
        ry = y0 + row_h * (r + 1)
        bg = (255, 255, 255) if r % 2 == 0 else (247, 249, 252)
        dr.rectangle([(x0, ry), (x0 + sum(col_w), ry + row_h)], fill=bg, outline=(120, 130, 145), width=1)
        cx = x0
        for j, cell in enumerate(row):
            dr.text((cx + 12, ry + 13), cell, fill=(20, 20, 20), font=f_td)
            cx += col_w[j]
    dr.rectangle([(x0, y0), (x0 + sum(col_w), y0 + row_h * (n_rows + 1))], outline=(70, 80, 95), width=2)

    img = apply_scan_augmentations(img, rng, strong=(idx % 3 == 1))
    return {
        "id": f"tables_html_{idx:04d}",
        "domain": "tables_html",
        "group_key": f"tables_html:fam_{fam}",
        "image": img,
        "prompt": DEFAULT_OCR_PROMPT,
        "ground_truth": gt_text,
        "source": "synthetic_ocr",
    }


def _render_handwriting_form(idx: int, rng: random.Random) -> Dict[str, Any]:
    """Render intake forms / checklists with checkboxes, jittered handwritten-style entries, and scan noise."""
    from PIL import Image, ImageDraw

    fam = idx % 8
    form_titles = [
        "Equipment Calibration Checklist",
        "Laboratory Intake Sheet",
        "Site Inspection Form",
        "Quality Control Sign-Off",
        "Maintenance Work Order",
        "Delivery Receipt & Tally",
        "Safety Audit Record",
        "Prototype Test Log",
    ]
    names = ["K. Weber", "M. Lindner", "S. Hartmann", "A. Novak", "L. Berger", "T. Richter", "E. Brandt", "J. Sommer"]
    title = form_titles[fam]
    inspector = names[(idx + fam) % len(names)]
    ticket = f"WO-{2026}-{(310 + idx * 23) % 9999:04d}"
    checks = [
        ("Power rail within 2% tolerance", (idx % 2 == 0)),
        ("Thermal paste & fan airflow verified", ((idx // 2) % 2 == 0)),
        ("Calibration seal intact", True),
        ("Backup log archived to storage", ((idx // 3) % 2 == 1)),
    ]
    note_val = f"Measured {21.4 + (idx % 12) * 0.3:.1f} C ambient; unit #{10 + (idx % 89)} ready."

    md_lines = [
        f"# {title}",
        "",
        f"- **Ticket:** {ticket}",
        f"- **Inspector:** {inspector}",
        "",
        "## Checklist",
    ]
    for label, checked in checks:
        mark = "x" if checked else " "
        md_lines.append(f"- [{mark}] {label}")
    md_lines.extend(["", f"**Notes:** {note_val}"])
    gt_text = "\n".join(md_lines)

    w, h = 768, 544
    img = Image.new("RGB", (w, h), (252, 251, 247))
    dr = ImageDraw.Draw(img)
    f_h1 = _load_pil_font(20, bold=True)
    f_lbl = _load_pil_font(14, bold=True)
    f_hand = _load_pil_font(15, mono=False)

    dr.rectangle([(24, 24), (w - 24, h - 24)], outline=(60, 60, 65), width=2)
    dr.text((42, 40), title, fill=(20, 20, 25), font=f_h1)
    dr.line([(42, 72), (w - 42, 72)], fill=(90, 90, 95), width=1)

    # Form fields with slight handwritten baseline jitter & blue-ink tint
    ink = (25, 45, 130)
    dr.text((42, 92), "Ticket:", fill=(30, 30, 30), font=f_lbl)
    dr.line([(130, 112), (340, 112)], fill=(120, 120, 120), width=1)
    dr.text((138 + rng.randint(-2, 3), 90 + rng.randint(-2, 2)), ticket, fill=ink, font=f_hand)

    dr.text((380, 92), "Inspector:", fill=(30, 30, 30), font=f_lbl)
    dr.line([(480, 112), (700, 112)], fill=(120, 120, 120), width=1)
    dr.text((488 + rng.randint(-2, 3), 90 + rng.randint(-2, 2)), inspector, fill=ink, font=f_hand)

    y = 148
    dr.text((42, y), "Checklist", fill=(20, 20, 25), font=_load_pil_font(16, bold=True))
    y += 32
    for label, checked in checks:
        bx0, by0 = 46, y + 2
        dr.rectangle([(bx0, by0), (bx0 + 18, by0 + 18)], outline=(40, 40, 45), width=2)
        if checked:
            dr.line([(bx0 + 3, by0 + 3), (bx0 + 15, by0 + 15)], fill=ink, width=2)
            dr.line([(bx0 + 15, by0 + 3), (bx0 + 3, by0 + 15)], fill=ink, width=2)
        dr.text((78, y + rng.randint(-1, 1)), label, fill=(25, 25, 25), font=f_hand)
        y += 42

    y += 18
    dr.text((42, y), "Notes:", fill=(30, 30, 30), font=f_lbl)
    dr.rectangle([(42, y + 24), (w - 42, y + 92)], outline=(130, 130, 135), width=1)
    dr.text((54 + rng.randint(-2, 3), y + 44 + rng.randint(-2, 2)), note_val, fill=ink, font=f_hand)

    img = apply_scan_augmentations(img, rng, strong=True)
    return {
        "id": f"handwriting_forms_{idx:04d}",
        "domain": "handwriting_forms",
        "group_key": f"handwriting_forms:fam_{fam}",
        "image": img,
        "prompt": DEFAULT_OCR_PROMPT,
        "ground_truth": gt_text,
        "source": "synthetic_ocr",
    }


def _render_en_paper(idx: int, rng: random.Random) -> Dict[str, Any]:
    """Render structured scientific paper excerpt with sections, citations, and metrics."""
    from PIL import Image, ImageDraw

    fam = idx % 8
    topics = [
        ("Memory-Aware Speculative Decoding on Consumer GPUs", "1. Introduction", "2. Roofline Analysis"),
        ("Low-Bit Quantization Drift in Vision-Language Transformers", "1. Background", "2. Calibration Study"),
        ("Adaptive Block Diffusion for Document Parsing", "1. Motivation", "2. Experimental Results"),
        ("Sparse Key-Value Eviction Under Long-Context Retrieval", "1. Overview", "2. Latency Breakdown"),
        ("Deterministic Reduction Kernels for Split-K Matrix Products", "1. Design", "2. Numerical Stability"),
        ("Multi-Token Prediction Beyond Single-Step Exposure Bias", "1. Problem Setup", "2. Rollout Distillation"),
        ("Thermal Power-Limit Scaling on Mobile Workstations", "1. Measurement Protocol", "2. Sustained Clocks"),
        ("Cross-Domain Generalization in Optical Character Recognition", "1. Benchmark Suite", "2. Error Analysis"),
    ]
    title, sec1, sec2 = topics[fam]
    speedup = 1.45 + (idx % 15) * 0.12
    kld = 0.0012 + (idx % 9) * 0.0004
    ctx_k = 16 * (1 + (idx % 4))
    p1 = (
        f"We evaluate throughput across {ctx_k}K context windows under strict zero-swap memory bounds "
        f"[Smith et al., 2025]. Our method achieves a {speedup:.2f}x median speedup while preserving "
        f"KL divergence below {kld:.4f} on unseen document layouts."
    )
    p2 = (
        f"Across {5 + (idx % 4)} held-out benchmarks, register pressure remains spill-free (0 B local stack) "
        f"and memory traffic stays within {82 + (idx % 12)}% of theoretical bandwidth."
    )
    gt_text = (
        f"# {title}\n\n"
        f"## {sec1}\n{p1}\n\n"
        f"## {sec2}\n{p2}\n\n"
        f"- **Speedup:** {speedup:.2f}x\n"
        f"- **KLD:** {kld:.4f}\n"
        f"- **Context:** {ctx_k}K tokens"
    )

    w, h = 768, 544
    img = Image.new("RGB", (w, h), (255, 255, 255))
    dr = ImageDraw.Draw(img)
    f_t = _load_pil_font(19, bold=True)
    f_h = _load_pil_font(15, bold=True)
    f_b = _load_pil_font(13, bold=False)

    y = 30
    dr.text((36, y), title, fill=(10, 15, 25), font=f_t)
    y += 36
    dr.line([(36, y), (w - 36, y)], fill=(80, 90, 105), width=1)
    y += 18

    def _draw_para(sec_head: str, text: str, yy: int) -> int:
        dr.text((36, yy), sec_head, fill=(20, 30, 50), font=f_h)
        yy += 24
        words = text.split()
        line = ""
        for wd in words:
            if len(line) + len(wd) + 1 > 82:
                dr.text((36, yy), line, fill=(20, 20, 20), font=f_b)
                yy += 20
                line = wd
            else:
                line = f"{line} {wd}".strip()
        if line:
            dr.text((36, yy), line, fill=(20, 20, 20), font=f_b)
            yy += 24
        return yy

    y = _draw_para(sec1, p1, y) + 10
    y = _draw_para(sec2, p2, y) + 14
    dr.text((44, y), f"* Speedup: {speedup:.2f}x   |   KLD: {kld:.4f}   |   Context: {ctx_k}K tokens", fill=(15, 23, 42), font=_load_pil_font(13, bold=True))

    img = apply_scan_augmentations(img, rng, strong=(idx % 4 == 2))
    return {
        "id": f"en_papers_{idx:04d}",
        "domain": "en_papers",
        "group_key": f"en_papers:fam_{fam}",
        "image": img,
        "prompt": DEFAULT_OCR_PROMPT,
        "ground_truth": gt_text,
        "source": "synthetic_ocr",
    }


def _try_load_optional_hf_ocr(domain: str, max_rows: int, timeout_s: float = 20.0) -> List[Dict[str, Any]]:
    """Best-effort timeout-guarded HF OCR augmentation; returns [] cleanly when offline/slow."""
    if max_rows <= 0 or domain not in OPTIONAL_HF_OCR_DATASETS:
        return []
    out_q: "queue.Queue[List[Dict[str, Any]]]" = queue.Queue(maxsize=1)

    def _worker() -> None:
        rows: List[Dict[str, Any]] = []
        try:
            from datasets import load_dataset
            from PIL import Image

            for repo_id, cfg, split in OPTIONAL_HF_OCR_DATASETS[domain]:
                if len(rows) >= max_rows:
                    break
                try:
                    ds = load_dataset(repo_id, cfg, split=split, streaming=True)
                    for idx, rec in enumerate(ds):
                        if len(rows) >= max_rows or idx >= max_rows * 4:
                            break
                        img = rec.get("image")
                        if not isinstance(img, Image.Image):
                            continue
                        gt = (
                            rec.get("ground_truth")
                            or rec.get("text")
                            or rec.get("latex")
                            or (rec.get("answers")[0] if isinstance(rec.get("answers"), list) and rec.get("answers") else None)
                        )
                        if not gt or len(str(gt).strip()) < 8:
                            continue
                        rows.append({
                            "id": f"hf_{domain}_{idx:04d}",
                            "domain": domain,
                            "group_key": f"hf_{domain}:bucket_{idx % 8}",
                            "image": img.convert("RGB"),
                            "prompt": DEFAULT_OCR_PROMPT,
                            "ground_truth": str(gt).strip()[:2048],
                            "source": f"hf:{repo_id}",
                        })
                except Exception:
                    continue
        except Exception:
            pass
        out_q.put(rows)

    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    try:
        return out_q.get(timeout=float(timeout_s))
    except queue.Empty:
        log(f"[Corpus] Optional HF OCR stream timed out for {domain} after {timeout_s:.0f}s; using synthetic generator")
        return []


def build_multimodal_ocr_corpus(
    n_per_domain: int = 32,
    *,
    seed: int = 42,
    enable_hf_augment: bool = False,
    hf_max_per_domain: int = 16,
) -> List[Dict[str, Any]]:
    """Build deterministic 5-domain multimodal OCR dataset with optional HF augmentation."""
    rng = random.Random(seed)
    renderers = {
        "de_docs": _render_de_doc,
        "math_latex": _render_math_latex,
        "tables_html": _render_table_html,
        "handwriting_forms": _render_handwriting_form,
        "en_papers": _render_en_paper,
    }
    records: List[Dict[str, Any]] = []
    for dom in OCR_DOMAINS:
        fn = renderers[dom]
        for i in range(int(n_per_domain)):
            records.append(fn(i, rng))
        if enable_hf_augment:
            records.extend(_try_load_optional_hf_ocr(dom, max_rows=int(hf_max_per_domain)))
    return records


def split_train_eval_ocr_disjoint(
    records: Sequence[Dict[str, Any]],
    *,
    eval_frac: float = 0.25,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    """Split records strictly by group_key per domain guaranteeing 0 group overlap."""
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
        n_eval_groups = max(1, min(len(gkeys) - 1, int(round(len(gkeys) * float(eval_frac))))) if len(gkeys) > 1 else 0
        eval_gkeys = set(gkeys[:n_eval_groups])
        ev_list: List[Dict[str, Any]] = []
        tr_list: List[Dict[str, Any]] = []
        for gk in gkeys:
            if gk in eval_gkeys:
                ev_list.extend(groups[gk])
            else:
                tr_list.extend(groups[gk])
        train_recs.extend(tr_list)
        eval_by_dom[dom] = ev_list

    train_groups = {str(r["group_key"]) for r in train_recs}
    eval_groups = {str(r["group_key"]) for rl in eval_by_dom.values() for r in rl}
    if train_groups & eval_groups:
        raise RuntimeError(f"OOD leakage detected across groups: {train_groups & eval_groups}")
    return train_recs, eval_by_dom


# ---------------------------------------------------------------------------
# 4. MMFlash Visual-Grounding + D-PACE Math & Hard 5-Domain OOD Gate
# ---------------------------------------------------------------------------


def compute_dpace_prefix_weights_np(q_probs: np.ndarray, rho: float = 0.5) -> np.ndarray:
    """AngelSpec D-PACE prefix weights: w_0 = 1.0, w_t = prod_{j<t} clamp(q_j, rho, 1.0)."""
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


def compute_visual_grounding_weights_np(
    kl_img_vs_noimg: np.ndarray,
    *,
    beta_vis: float = 1.5,
    kl_cap: float = 4.0,
) -> np.ndarray:
    """
    MMFlash visual-grounding token weight:
      w_vis(t) = 1.0 + beta_vis * clamp(KL(p_with_img(t) || p_no_img(t)), 0, kl_cap)
    Upweights OCR tokens grounded in the document image (digits, math, names, table cells)
    over pure language boilerplate.
    """
    kl = np.asarray(kl_img_vs_noimg, dtype=np.float64)
    kl_clamped = np.clip(np.where(np.isfinite(kl), kl, 0.0), 0.0, float(kl_cap))
    return 1.0 + float(beta_vis) * kl_clamped


def build_mmflash_block_mask_np(ctx_len: int, block_size: int, n_blocks: int) -> np.ndarray:
    """
    Exact DFlash/MMFlash attention mask for [ctx_len] target context + [n_blocks * block_size]
    query tokens: each query token in block b attends to all context positions <= block_anchor(b)
    and bidirectionally to all tokens inside its own block b (zero cross-block leakage).
    """
    q_len = int(n_blocks) * int(block_size)
    k_len = int(ctx_len) + q_len
    mask = np.zeros((q_len, k_len), dtype=bool)
    for b in range(int(n_blocks)):
        q0 = b * int(block_size)
        q1 = q0 + int(block_size)
        # Context attends up to current block's visible prefix
        ctx_vis = min(int(ctx_len), max(1, (b + 1) * int(block_size)))
        mask[q0:q1, :ctx_vis] = True
        # Full bidirectional intra-block diffusion attention
        mask[q0:q1, int(ctx_len) + q0 : int(ctx_len) + q1] = True
    return mask


def compute_block_e_tau_np(token_matches: np.ndarray, block_size: int) -> float:
    """
    Compute exact speculative acceptance length E[tau] for parallel block-diffusion drafting:
    Given boolean match matrix `[N_blocks, block_size - 1]` (draft positions 1..B-1 against
    teacher argmax), each block yields 1 (bonus token) + length of longest consecutive prefix
    of exact matches starting at position 0.
    """
    m = np.asarray(token_matches, dtype=bool)
    if m.ndim != 2 or m.shape[0] == 0:
        return 1.0
    width = min(int(block_size) - 1, int(m.shape[1]))
    if width <= 0:
        return 1.0
    prefix_alive = np.cumprod(m[:, :width].astype(np.int64), axis=1)
    accepted_per_block = 1.0 + np.sum(prefix_alive, axis=1, dtype=np.float64)
    return float(np.mean(accepted_per_block))


def evaluate_ood_domain_gate(
    base_by_domain: Mapping[str, Mapping[str, Any]],
    cand_by_domain: Mapping[str, Mapping[str, Any]],
    *,
    required_domains: Sequence[str] = OCR_DOMAINS,
    primary_block_size: int = 16,
    max_domain_drop: float = 0.0,
    min_overall_gain: float = 0.02,
) -> Dict[str, Any]:
    """
    Hard 5-domain OOD gate for MMFlash:
      - Requires all 5 unseen OCR domains present.
      - ABORTS export if ANY unseen domain regresses at primary block_size.
      - Requires mean OOD E[tau] gain >= min_overall_gain.
    """
    key = f"e_tau_b{int(primary_block_size)}"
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
        verdict, allow, reason = "ABORTED_OOD_REGRESSION", False, f"Unseen OCR domain regression: {', '.join(regressed)}"
    elif mean_d < float(min_overall_gain) - 1e-9:
        verdict, allow, reason = "ABORTED_INSUFFICIENT_GAIN", False, f"Mean OOD E[tau] gain {mean_d:+.4f} < {min_overall_gain:+.4f}"
    else:
        verdict = "PASS_EXPORT_APPROVED"
        allow = True
        reason = (
            f"All {len(required_domains)} unseen OCR domains non-regressing at B={primary_block_size}; "
            f"mean OOD E[tau] {mean_b:.4f} -> {mean_c:.4f} ({mean_d:+.4f})"
        )

    return {
        "verdict": verdict,
        "allow_export": allow,
        "reason": reason,
        "primary_block_size": int(primary_block_size),
        "mean_base_e_tau": round(mean_b, 4),
        "mean_cand_e_tau": round(mean_c, 4),
        "mean_delta_e_tau": round(mean_d, 4),
        "per_domain": per_domain,
    }


def tiled_logsumexp_np(logits: np.ndarray, vocab_chunk: int = 8192) -> np.ndarray:
    """Exact tiled online logsumexp (matches full-vocab logsumexp to float64 precision)."""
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


# ---------------------------------------------------------------------------
# 5. PyTorch Teacher Backbone Resolver, MMFlash Forward & Tiled Forward-KL
# ---------------------------------------------------------------------------


def _resolve_qwen35_text_components(vlm_model: Any) -> Tuple[Any, Any, Any]:
    """
    Resolve (layers_module_list, embed_tokens, lm_head) cleanly across Qwen3_5ForConditionalGeneration,
    Qwen3VLForConditionalGeneration, and Qwen3_5ForCausalLM layouts.
    """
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


def _tiled_weighted_forward_kl_torch(
    draft_h: Any,
    lm_head_w: Any,
    tk_ids: Any,
    tk_logprobs: Any,
    weights: Any,
    *,
    vocab_chunk: int = 8192,
) -> Tuple[Any, Any, Any]:
    """
    Memory-safe tiled full-vocab (V=248,320) weighted Forward-KL loss:
      L = sum_i w_i * KL(p_teacher(i) || p_draft(i)) / sum_i w_i
    Returns (loss_scalar, pred_argmax, q_prob_top1).
    """
    import torch
    import torch.nn.functional as F

    n_tok, d_hid = draft_h.shape
    v_sz = int(lm_head_w.shape[0])
    vc = int(vocab_chunk) if int(vocab_chunk) > 0 else v_sz

    lse: Optional[torch.Tensor] = None
    best_val: Optional[torch.Tensor] = None
    best_idx: Optional[torch.Tensor] = None

    for v0 in range(0, v_sz, vc):
        v1 = min(v_sz, v0 + vc)
        z_tile = F.linear(draft_h, lm_head_w[v0:v1].to(draft_h.dtype)).float()
        t_lse = torch.logsumexp(z_tile, dim=-1)
        lse = t_lse if lse is None else torch.logaddexp(lse, t_lse)
        with torch.no_grad():
            tm, ti = z_tile.detach().max(dim=-1)
            ti = ti + v0
            if best_val is None:
                best_val, best_idx = tm, ti
            else:
                better = tm > best_val
                best_val = torch.where(better, tm, best_val)
                best_idx = torch.where(better, ti, best_idx)

    assert lse is not None and best_idx is not None
    w_tk = F.embedding(tk_ids.clamp(min=0), lm_head_w).to(draft_h.dtype)
    z_tk = (draft_h.unsqueeze(1) * w_tk).sum(dim=-1).float()
    draft_lp_tk = z_tk - lse.unsqueeze(-1)
    q_top1 = torch.exp(draft_lp_tk[:, 0].detach()).clamp(0.0, 1.0)

    p_t = torch.softmax(tk_logprobs.float(), dim=-1)
    t_lp = torch.log_softmax(tk_logprobs.float(), dim=-1)
    kl_tok = (p_t * (t_lp - draft_lp_tk)).sum(dim=-1)
    w_norm = weights.float().clamp(min=1e-6)
    loss = (w_norm * kl_tok).sum() / w_norm.sum().clamp(min=1e-6)
    return loss, best_idx, q_top1


def cap_image_pixels(img: Any, max_pixels: int = 262144) -> Any:
    """Proportionally downscale an OCR image so w * h <= max_pixels (keeps vision tokens ~250-550)."""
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
    """
    Safely truncate multimodal processor outputs to `max_seq_len` WITHOUT ever cutting into
    prompt/vision `<|image_pad|>` tokens (`prompt_len`) and slicing ALL sequence-axis tensors
    (`input_ids`, `attention_mask`, `mm_token_type_ids`, `token_type_ids`, etc.) in lockstep.
    """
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


def build_native_dflash_draft_model(cfg: Mapping[str, Any]):
    """
    Native PyTorch `DFlashDraftModel` bit-aligned with `FSCCS/Qwen3.5-4B-MMFlash` and
    `llama.cpp/src/models/dflash.cpp` (lines 421-615):
      - `ctx_g = hidden_norm(fc(target_hidden))` (`[B, ctx_len, n_tgt*H] -> [B, ctx_len, H]`)
      - Non-causal Qwen3 block-diffusion layers: Q from `input_layernorm(noise_h)`,
        K/V from `cat([ctx_g, input_layernorm(noise_h)])` with `q_norm`, `k_norm`, RoPE, SwiGLU MLP.
      - Loads `model.safetensors` directly with `strict=True` (zero silent `Qwen3Model` fallback!).
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    d_cfg = cfg.get("dflash_config") or {}
    hidden_size = int(cfg.get("hidden_size", 2560))
    n_layers = int(cfg.get("num_hidden_layers", 5))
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
        # x: [B, n_h, T, head_dim], pos: [T]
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

    class NativeDFlashDraftModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(n_tgt_layers * hidden_size, hidden_size, bias=False)
            self.hidden_norm = StandardRMSNorm(hidden_size, eps)
            self.layers = nn.ModuleList([DFlashDecoderLayer() for _ in range(n_layers)])
            self.norm = StandardRMSNorm(hidden_size, eps)
            self.use_grad_ckpt = False

        def forward(self, target_hidden: torch.Tensor, noise_embedding: torch.Tensor, pos_ctx: torch.Tensor, pos_blk: torch.Tensor) -> torch.Tensor:
            from torch.utils.checkpoint import checkpoint as ckpt_fn

            ctx_g = self.hidden_norm(self.fc(target_hidden))
            h = noise_embedding
            for layer in self.layers:
                if self.use_grad_ckpt and self.training:
                    h = ckpt_fn(layer, h, ctx_g, pos_ctx, pos_blk, use_reentrant=False)
                else:
                    h = layer(h, ctx_g, pos_ctx, pos_blk)
            return self.norm(h)

    return NativeDFlashDraftModel()


def load_mmflash_checkpoint_strict(mmflash_dir: Path, device: Any, dtype: Any) -> Tuple[Any, Dict[str, Any], str]:
    """
    Load `FSCCS/Qwen3.5-4B-MMFlash` directly from `config.json` + `.safetensors` with `strict=True`,
    eliminating HuggingFace `AutoModel` -> `Qwen3Model` fallback that dropped `fc.weight` & `hidden_norm.weight`!
    Returns `(model, raw_config_dict, key_prefix)`.
    """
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

    # Detect optional "model." key prefix so export restores exact SGLang/vLLM safetensors key names
    key_prefix = "model." if ("model.fc.weight" in raw_sd or "model.layers.0.self_attn.q_proj.weight" in raw_sd) else ""
    stripped: Dict[str, Any] = {}
    for k, v in raw_sd.items():
        nk = k[len(key_prefix) :] if (key_prefix and k.startswith(key_prefix)) else k
        if nk in ("embed_tokens.weight", "lm_head.weight"):
            continue
        stripped[nk] = v

    # Infer exact layer count / head_dim / inter_size from checkpoint shapes if config omits them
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

    model = build_native_dflash_draft_model(cfg)
    model.load_state_dict(stripped, strict=True)
    model = model.to(device=device, dtype=dtype)
    log(
        f"[Drafter] STRICT-LOADED NativeDFlashDraftModel from {mmflash_dir.name}: "
        f"tensors={len(stripped)}, prefix={key_prefix!r}, missing=0, unexpected=0, "
        f"H={cfg.get('hidden_size')}, L={cfg.get('num_hidden_layers')}, hd={cfg.get('head_dim')}"
    )
    return model, cfg, key_prefix


def write_rtx3090_serving_scripts(export_dir: Path, model_rel_name: str, teacher_repo: str) -> None:
    """Emit ready-to-run RTX 3090 (sm_86, 24 GiB) SGLang and vLLM serving scripts."""
    sglang_sh = (
        "#!/usr/bin/env bash\n"
        "# RTX 3090 (sm_86, 24 GiB) SGLang DFLASH Serving Launch for Chandra-OCR-2 + MMFlash\n"
        "# Note: sm_86 uses flashinfer/triton/fa2 (fa3 requires Hopper sm_90).\n"
        "set -euo pipefail\n"
        f'DRAFT_DIR="${{1:-$(dirname "$0")}}"\n'
        "SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1 python3 -m sglang.launch_server \\\n"
        f"  --model-path {teacher_repo} \\\n"
        '  --speculative-algorithm DFLASH \\\n'
        '  --speculative-draft-model-path "${DRAFT_DIR}" \\\n'
        "  --speculative-dflash-block-size 16 \\\n"
        "  --dtype bfloat16 \\\n"
        "  --attention-backend flashinfer \\\n"
        "  --mm-attention-backend sdpa \\\n"
        "  --disable-radix-cache \\\n"
        "  --trust-remote-code\n"
    )
    vllm_sh = (
        "#!/usr/bin/env bash\n"
        "# RTX 3090 (sm_86, 24 GiB) vLLM DFlash Serving Launch for Chandra-OCR-2 + MMFlash\n"
        "set -euo pipefail\n"
        f'DRAFT_DIR="${{1:-$(dirname "$0")}}"\n'
        f"vllm serve {teacher_repo} \\\n"
        "  --dtype bfloat16 \\\n"
        "  --max-model-len 32768 \\\n"
        "  --attention-backend FLASH_ATTN \\\n"
        '  --speculative-config "{\\"method\\": \\"dflash\\", \\"model\\": \\"${DRAFT_DIR}\\", \\"num_speculative_tokens\\": 15}"\n'
    )
    (export_dir / "sglang_launch_rtx3090.sh").write_text(sglang_sh, encoding="utf-8")
    (export_dir / "vllm_launch_rtx3090.sh").write_text(vllm_sh, encoding="utf-8")
    readme = (
        f"# {model_rel_name}\n\n"
        f"- **Frozen Teacher:** `{teacher_repo}` (`BF16`, `0.00%` target drift)\n"
        f"- **Warm-Start Drafter:** `{DEFAULT_MMFLASH_REPO}` (`DFlashDraftModel`, `block_size=16`, `target_layer_ids={list(DEFAULT_TARGET_LAYER_IDS)}`)\n"
        "- **Objective:** MMFlash Visual-Grounding-Weighted Forward-KL + AngelSpec D-PACE (`rho=0.5`)\n"
        "- **Target Serving Hardware:** NVIDIA RTX 3090 (`sm_86`, `24 GiB`) via SGLang (`sglang_launch_rtx3090.sh`) or vLLM (`vllm_launch_rtx3090.sh`)\n"
    )
    (export_dir / "MODEL_CARD.md").write_text(readme, encoding="utf-8")


def package_chunked_artifacts(
    bundle_dir: Path,
    summary: Dict[str, Any],
    out_tar: Path,
    *,
    chunk_bytes: int = CHUNK_MAX_BYTES,
) -> Dict[str, Any]:
    """Write summary, sha256_manifest.json, report MD, and tar.gz (split into <=28 MiB chunks if large)."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    write_strict_json(bundle_dir / "chandra2_mmflash_dpace_summary.json", summary)

    gate = summary.get("ood_domain_gate", {})
    rep_lines = [
        "# Chandra-OCR-2 MMFlash D-PACE Training Report (Session E1)",
        "",
        f"- **Verdict:** `{gate.get('verdict', 'UNKNOWN')}`",
        f"- **Reason:** {gate.get('reason', '')}",
        f"- **Mean OOD E[tau] (B={gate.get('primary_block_size', 16)}):** "
        f"`{gate.get('mean_base_e_tau', 1.0):.4f} -> {gate.get('mean_cand_e_tau', 1.0):.4f}` "
        f"(`{gate.get('mean_delta_e_tau', 0.0):+.4f}`)",
        "",
        "| Domain | Base E[tau] | Tuned E[tau] | Delta | Pass |",
        "|---|---:|---:|---:|---|",
    ]
    for dom, st in sorted(gate.get("per_domain", {}).items()):
        rep_lines.append(
            f"| `{dom}` | {st['base_e_tau']:.4f} | {st['cand_e_tau']:.4f} | {st['delta_e_tau']:+.4f} | `{st['pass']}` |"
        )
    (bundle_dir / "chandra2_mmflash_dpace_report.md").write_text("\n".join(rep_lines) + "\n", encoding="utf-8")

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
                part_path = out_tar.parent / f"{out_tar.name}.part{part_idx:03d}"
                part_path.write_bytes(buf)
                chunks.append({
                    "name": part_path.name,
                    "size_bytes": len(buf),
                    "sha256": hashlib.sha256(buf).hexdigest(),
                })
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
# 6. Colab A100/L4 Full Training Pipeline (Session E1)
# ---------------------------------------------------------------------------


def run_colab_training(args: argparse.Namespace) -> int:
    import torch
    import torch.nn as nn
    from huggingface_hub import snapshot_download
    from safetensors.torch import save_file
    from transformers import AutoModel, AutoModelForImageTextToText, AutoProcessor

    t_start = time.monotonic()

    # Guard against stale Colab torchao (< 0.16.0) breaking transformers>=5.2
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
    if dev.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    log(
        f"[Hardware] dev={dev} vram={vram_mib}MiB tier={prof['tier']} dtype={dtype} "
        f"wall_cap={args.max_wall_min:.1f}m cu_cap={args.cu_cap:.1f}"
    )

    token = os.environ.get("HF_TOKEN") or None
    log(f"[Corpus] Building 5-domain multimodal OCR corpus ({args.n_per_domain}/domain, hf_aug={args.hf_augment})...")
    corpus = build_multimodal_ocr_corpus(
        n_per_domain=args.n_per_domain,
        seed=args.seed,
        enable_hf_augment=bool(args.hf_augment),
        hf_max_per_domain=args.hf_max_per_domain,
    )
    train_recs, eval_by_dom = split_train_eval_ocr_disjoint(corpus, eval_frac=0.25, seed=args.seed)
    log(
        f"[Corpus] Split complete: train={len(train_recs)} | eval="
        + ", ".join(f"{d}:{len(eval_by_dom[d])}" for d in OCR_DOMAINS)
    )

    # 1. Load frozen Chandra-OCR-2 BF16 teacher
    log(f"[Teacher] Loading frozen teacher {args.teacher_repo}...")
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
    embed_w = t_embed.weight.detach()
    lm_head_w = t_lm_head.weight.detach()
    log(f"[Teacher] Frozen 100% ({len(t_layers)} layers, V={lm_head_w.shape[0]}, H={lm_head_w.shape[1]})")

    # 2. Load MMFlash warm-start drafter strictly (zero silent Qwen3Model fallback!)
    log(f"[Drafter] Loading warm-start MMFlash {args.mmflash_repo} via strict NativeDFlashDraftModel...")
    mmflash_local = Path(snapshot_download(args.mmflash_repo, token=token))
    drafter, mmflash_cfg, key_prefix = load_mmflash_checkpoint_strict(mmflash_local, device=dev, dtype=dtype)

    d_cfg = mmflash_cfg.get("dflash_config") or {}
    target_layer_ids = tuple(int(x) for x in d_cfg.get("target_layer_ids", mmflash_cfg.get("target_layer_ids", DEFAULT_TARGET_LAYER_IDS)))
    block_size = int(mmflash_cfg.get("block_size", d_cfg.get("block_size", DEFAULT_BLOCK_SIZE)))
    mask_token_id = int(d_cfg.get("mask_token_id", mmflash_cfg.get("mask_token_id", 0)))
    log(f"[Drafter] Warm-start loaded: block_size={block_size}, target_layer_ids={list(target_layer_ids)}, mask_token_id={mask_token_id}")

    # 3. Stage-0: Extract post-vision hidden states + top-K logits + visual-grounding KL weights
    captured: Dict[int, torch.Tensor] = {}
    hooks = []
    for lid in target_layer_ids:
        if 0 <= lid < len(t_layers):
            def _make_hook(layer_idx: int):
                def _hook(_mod, _inp, out):
                    hs = out[0] if isinstance(out, (tuple, list)) else out
                    captured[layer_idx] = hs.detach()
                return _hook
            hooks.append(t_layers[lid].register_forward_hook(_make_hook(lid)))

    def _extract_shard(rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        captured.clear()
        img_capped = cap_image_pixels(rec["image"], max_pixels=args.max_image_pixels)
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img_capped},
                    {"type": "text", "text": rec["prompt"]},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": rec["ground_truth"]}],
            },
        ]
        prompt_only = processor.apply_chat_template(msgs[:1], tokenize=False, add_generation_prompt=True)
        full_text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        inputs_p = processor(text=[prompt_only], images=[img_capped], return_tensors="pt")
        inputs_f = processor(text=[full_text], images=[img_capped], return_tensors="pt")
        p_len = int(inputs_p["input_ids"].shape[1])
        sliced = slice_multimodal_inputs_safe(inputs_f, p_len, args.max_seq_len, min_asst_tokens=block_size + 4)
        if sliced is None:
            return None
        inputs_f = sliced
        seq_len = int(inputs_f["input_ids"].shape[1])

        inputs_gpu = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inputs_f.items()}
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=dtype, enabled=(dev.type == "cuda")):
            out_img = teacher(**inputs_gpu, use_cache=False)
            logits_img = out_img.logits[0, p_len - 1 : seq_len - 1].float()
            lp_img = torch.log_softmax(logits_img, dim=-1)
            tk_lp, tk_ids = torch.topk(lp_img, k=min(16, lp_img.shape[-1]), dim=-1)
            h_cat = torch.cat([captured[lid][0] for lid in target_layer_ids], dim=-1).to(torch.bfloat16).cpu()

            # Text-only pass (without image) aligned 1:1 with logits_img:
            # input token [p_len - 1 .. seq_len - 2] predicts exact same assistant token [p_len .. seq_len - 1]
            tok_noimg = inputs_f["input_ids"][:, p_len - 1 : seq_len - 1].to(dev)
            out_noimg = teacher(input_ids=tok_noimg, use_cache=False)
            logits_noimg = out_noimg.logits[0].float()
            lp_noimg = torch.log_softmax(logits_noimg, dim=-1)
            lp_noimg_tk = torch.gather(lp_noimg, dim=-1, index=tk_ids)
            p_img_tk = torch.softmax(tk_lp, dim=-1)
            kl_vis = (p_img_tk * (torch.log_softmax(tk_lp, dim=-1) - lp_noimg_tk)).sum(dim=-1).clamp(min=0.0).cpu().numpy()
            w_vis = compute_visual_grounding_weights_np(kl_vis, beta_vis=args.vis_beta, kl_cap=args.vis_kl_cap)

        return {
            "id": rec["id"],
            "domain": rec["domain"],
            "input_ids": inputs_f["input_ids"][0].cpu(),
            "prompt_len": p_len,
            "target_hidden": h_cat,
            "tk_ids": tk_ids.cpu(),
            "tk_lp": tk_lp.to(torch.float16).cpu(),
            "w_vis": torch.from_numpy(w_vis.astype(np.float32)),
        }

    train_shards: List[Dict[str, Any]] = []
    eval_shards_by_dom: Dict[str, List[Dict[str, Any]]] = {d: [] for d in OCR_DOMAINS}
    for rec in train_recs:
        stop, emin, ecu = check_budget_guard(t_start, args.max_wall_min * 0.45, prof["cu_per_hour"], args.cu_cap)
        if stop and len(train_shards) >= 20:
            log(f"[Stage-0] Reached extraction time guard ({emin}m, ~{ecu} CU); proceeding with {len(train_shards)} train shards")
            break
        sh = _extract_shard(rec)
        if sh is not None:
            train_shards.append(sh)
    for dom in OCR_DOMAINS:
        for rec in eval_by_dom[dom]:
            sh = _extract_shard(rec)
            if sh is not None:
                eval_shards_by_dom[dom].append(sh)
    for h in hooks:
        h.remove()

    # Free teacher layers from VRAM; keep ONLY frozen embed_tokens + lm_head on GPU!
    embed_w = embed_w.to(dev, dtype=dtype).clone()
    lm_head_w = lm_head_w.to(dev, dtype=dtype).clone()
    del teacher
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    log(f"[Stage-0] Extracted {len(train_shards)} train shards; freed teacher backbone (kept frozen embed+lm_head)")

    # 4. Evaluation helper across block_size in (8, 16)
    def _eval_ood() -> Dict[str, Dict[str, Any]]:
        drafter.eval()
        res: Dict[str, Dict[str, Any]] = {}
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=dtype, enabled=(dev.type == "cuda")):
            for dom in OCR_DOMAINS:
                shards = eval_shards_by_dom.get(dom, [])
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
                            dh = drafter(ctx_h, noise_emb, pos_ctx, pos_blk)
                            _, pred_blk, _ = _tiled_weighted_forward_kl_torch(
                                dh[0, 1:bs], lm_head_w, sh["tk_ids"][pos + 1 : pos + bs].to(dev),
                                sh["tk_lp"][pos + 1 : pos + bs].to(dev),
                                torch.ones(bs - 1, device=dev), vocab_chunk=prof["vocab_chunk"],
                            )
                            eq = (pred_blk == tk0[pos + 1 : pos + bs]).cpu().numpy()
                            matches_all.append(eq)
                    if matches_all:
                        e_tau = compute_block_e_tau_np(np.stack(matches_all, axis=0), bs)
                    else:
                        e_tau = 1.0
                    dom_stat[f"e_tau_b{bs}"] = round(e_tau, 4)
                res[dom] = dom_stat
        drafter.train()
        return res

    base_ood = _eval_ood()
    log(f"[Stage-1] Step-0 Baseline OOD E[tau] (zero-shot FSCCS/MMFlash on Chandra-2): {base_ood}")

    # 5. Train MMFlash parameters with Visual-Grounding-Weighted Forward-KL + D-PACE
    for p in drafter.parameters():
        p.requires_grad_(True)
    if prof.get("grad_ckpt"):
        drafter.use_grad_ckpt = True
        log("[Drafter] Enabled gradient checkpointing for 24 GiB L4 headroom")
    optim = torch.optim.AdamW([p for p in drafter.parameters() if p.requires_grad], lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    best_gate = evaluate_ood_domain_gate(base_ood, base_ood, primary_block_size=block_size, min_overall_gain=args.min_overall_gain)
    best_state = {k: v.detach().cpu().clone() for k, v in drafter.state_dict().items()}
    best_ood = copy.deepcopy(base_ood)
    rng = random.Random(args.seed)
    opt_steps = 0

    for ep in range(args.epochs):
        stop, emin, ecu = check_budget_guard(t_start, args.max_wall_min, prof["cu_per_hour"], args.cu_cap)
        if stop:
            log(f"[Stage-1] Budget/wall guard reached ({emin}m, ~{ecu} CU); stopping cleanly before epoch {ep + 1}")
            break
        rng.shuffle(train_shards)
        optim.zero_grad(set_to_none=True)
        accum = 0
        for s_idx, sh in enumerate(train_shards):
            p_len = int(sh["prompt_len"])
            ids = sh["input_ids"].to(dev)
            t_hid = sh["target_hidden"].unsqueeze(0).to(dev, dtype=dtype)
            tk_ids = sh["tk_ids"].to(dev)
            tk_lp = sh["tk_lp"].to(dev)
            w_vis = sh["w_vis"].to(dev)
            asst_len = int(tk_ids.shape[0])
            starts = list(range(0, max(1, asst_len - block_size), block_size))
            if not starts:
                continue
            rng.shuffle(starts)
            starts = starts[: args.blocks_per_doc]

            doc_loss = torch.zeros((), device=dev, dtype=torch.float32)
            for pos in starts:
                anchor_abs = p_len + pos
                ctx_h = t_hid[:, :anchor_abs, :]
                blk_ids = torch.full((1, block_size), mask_token_id, dtype=torch.long, device=dev)
                blk_ids[0, 0] = ids[anchor_abs - 1]
                noise_emb = torch.nn.functional.embedding(blk_ids, embed_w)
                pos_ctx = torch.arange(anchor_abs, device=dev)
                pos_blk = torch.arange(anchor_abs, anchor_abs + block_size, device=dev)
                with torch.amp.autocast("cuda", dtype=dtype, enabled=(dev.type == "cuda")):
                    dh = drafter(ctx_h, noise_emb, pos_ctx, pos_blk)
                # Two-step weight: compute q_top1 first (detached) for D-PACE prefix weights
                _, _, q_blk = _tiled_weighted_forward_kl_torch(
                    dh[0, 1:block_size].detach(), lm_head_w,
                    tk_ids[pos + 1 : pos + block_size], tk_lp[pos + 1 : pos + block_size],
                    torch.ones(block_size - 1, device=dev), vocab_chunk=prof["vocab_chunk"],
                )
                w_dpace = torch.from_numpy(
                    compute_dpace_prefix_weights_np(q_blk.cpu().numpy(), rho=args.dpace_rho).astype(np.float32)
                ).to(dev)
                w_comb = w_vis[pos + 1 : pos + block_size] * w_dpace
                b_loss, _, _ = _tiled_weighted_forward_kl_torch(
                    dh[0, 1:block_size], lm_head_w,
                    tk_ids[pos + 1 : pos + block_size], tk_lp[pos + 1 : pos + block_size],
                    w_comb, vocab_chunk=prof["vocab_chunk"],
                )
                doc_loss = doc_loss + b_loss / float(len(starts))

            (doc_loss / float(prof["grad_accum"])).backward()
            accum += 1
            if accum >= prof["grad_accum"] or (s_idx + 1) == len(train_shards):
                torch.nn.utils.clip_grad_norm_(drafter.parameters(), 1.0)
                optim.step()
                optim.zero_grad(set_to_none=True)
                opt_steps += 1
                accum = 0

        cur_ood = _eval_ood()
        cur_gate = evaluate_ood_domain_gate(
            base_ood, cur_ood, primary_block_size=block_size, min_overall_gain=args.min_overall_gain
        )
        log(f"[Stage-1] Epoch {ep + 1}/{args.epochs} (steps={opt_steps}): {cur_gate['verdict']} ({cur_gate['reason']})")
        if cur_gate["allow_export"] and float(cur_gate["mean_cand_e_tau"]) > float(best_gate["mean_cand_e_tau"]):
            best_gate = cur_gate
            best_ood = cur_ood
            best_state = {k: v.detach().cpu().clone() for k, v in drafter.state_dict().items()}

    # 6. Export drop-in SGLang/vLLM HF Safetensors ONLY on PASS_EXPORT_APPROVED
    out_dir = Path(args.out_dir)
    export_dir = out_dir / "chandra2-mmflash-dpace"
    export_info: Dict[str, Any] = {"exported": False, "reason": best_gate["reason"]}
    if best_gate["allow_export"]:
        export_dir.mkdir(parents=True, exist_ok=True)
        for f_src in mmflash_local.iterdir():
            if f_src.is_file() and f_src.suffix in (".json", ".py", ".txt") and not f_src.name.endswith(".index.json"):
                shutil.copy2(f_src, export_dir / f_src.name)
        bf16_sd = {f"{key_prefix}{k}": v.to(torch.bfloat16).contiguous() for k, v in best_state.items()}
        st_path = export_dir / "model.safetensors"
        save_file(bf16_sd, str(st_path), metadata={"format": "pt", "orion_session": "E1_chandra2_mmflash_dpace"})
        write_rtx3090_serving_scripts(export_dir, "chandra2-mmflash-dpace", args.teacher_repo)
        export_info = {
            "exported": True,
            "export_dir": str(export_dir),
            "safetensors_bytes": st_path.stat().st_size,
            "safetensors_sha256": sha256_file(st_path),
        }
        log(f"[Stage-2] Exported drop-in SGLang/vLLM Safetensors -> {export_dir}")
    else:
        log(f"[Stage-2] EXPORT ABORTED BY OOD GATE: {best_gate['verdict']} ({best_gate['reason']})")

    _, elapsed_min, est_cu = check_budget_guard(t_start, args.max_wall_min, prof["cu_per_hour"], args.cu_cap)
    summary = {
        "job": "w5_session_e1_chandra2_mmflash_dpace",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "teacher_repo": args.teacher_repo,
        "mmflash_repo": args.mmflash_repo,
        "block_size": block_size,
        "target_layer_ids": list(target_layer_ids),
        "hardware": {"tier": prof["tier"], "vram_mib": vram_mib, "elapsed_min": elapsed_min, "est_cu": est_cu},
        "training": {"epochs": args.epochs, "opt_steps": opt_steps, "n_train_shards": len(train_shards), "base_ood": base_ood, "best_ood": best_ood},
        "ood_domain_gate": best_gate,
        "export": export_info,
        "overall_pass": bool(best_gate["allow_export"]),
    }
    pkg = package_chunked_artifacts(export_dir if best_gate["allow_export"] else out_dir / "aborted_report", summary, Path(args.out_tar))
    log(f"=== Session E1 Complete | gate={best_gate['verdict']} | tar={pkg['size_mib']:.3f} MiB (chunks={pkg['n_chunks']}) ===")
    return 0 if best_gate["allow_export"] else 2


# ---------------------------------------------------------------------------
# 7. Pure-CPU Self-Test (< 15s, 0 CU, 0 GPU; runs with or without PyTorch)
# ---------------------------------------------------------------------------


def run_self_test() -> int:
    t0 = time.monotonic()
    log("=== Session E1 (Chandra-OCR-2 MMFlash D-PACE) CPU Self-Test ===")

    # Test 1: Deterministic 5-domain multimodal OCR rendering + scan augmentation
    corpus = build_multimodal_ocr_corpus(n_per_domain=4, seed=42, enable_hf_augment=False)
    assert len(corpus) == 5 * 4
    dom_counts = collections.Counter(r["domain"] for r in corpus)
    assert all(dom_counts[d] == 4 for d in OCR_DOMAINS)
    for rec in corpus:
        arr = np.asarray(rec["image"], dtype=np.uint8)
        assert arr.ndim == 3 and arr.shape[2] == 3 and arr.shape[0] >= 300 and arr.shape[1] >= 500
        assert float(arr.std()) > 5.0, f"Blank image detected for {rec['id']}"
        assert len(rec["ground_truth"]) >= 32
    log(f"[PASS 1/7] 5-domain multimodal OCR renderer verified ({len(corpus)} crisp+scanned PNGs across {list(OCR_DOMAINS)})")

    # Test 2: Zero-overlap group-disjoint OOD split + lockstep multimodal slicing & image pixel cap
    train_recs, eval_by_dom = split_train_eval_ocr_disjoint(corpus, eval_frac=0.25, seed=42)
    assert len(train_recs) == 15 and all(len(eval_by_dom[d]) == 1 for d in OCR_DOMAINS)
    tr_g = {r["group_key"] for r in train_recs}
    ev_g = {r["group_key"] for rl in eval_by_dom.values() for r in rl}
    assert len(tr_g & ev_g) == 0
    capped = cap_image_pixels(corpus[0]["image"], max_pixels=262144)
    assert capped.size[0] * capped.size[1] <= 262144 + 2048
    fake_mm = {
        "input_ids": np.zeros((1, 2273), dtype=np.int64),
        "attention_mask": np.ones((1, 2273), dtype=np.int64),
        "mm_token_type_ids": np.zeros((1, 2273), dtype=np.int64),
        "pixel_values": np.zeros((400, 1176), dtype=np.float32),
        "image_grid_thw": np.array([[1, 20, 20]], dtype=np.int64),
    }
    assert slice_multimodal_inputs_safe(fake_mm, prompt_len=2100, max_seq_len=2048, min_asst_tokens=20) is None
    sl_ok = slice_multimodal_inputs_safe(fake_mm, prompt_len=500, max_seq_len=2048, min_asst_tokens=20)
    assert sl_ok is not None
    assert sl_ok["input_ids"].shape == (1, 2048) and sl_ok["attention_mask"].shape == (1, 2048) and sl_ok["mm_token_type_ids"].shape == (1, 2048)
    assert sl_ok["pixel_values"].shape == (400, 1176) and sl_ok["image_grid_thw"].shape == (1, 3)
    log("[PASS 2/7] Disjoint OOD splitter, image pixel cap & lockstep mm_token_type_ids slicer verified")

    # Test 3: Block-diffusion attention mask, visual-grounding weights, D-PACE prefix weights & tiled LSE
    mask = build_mmflash_block_mask_np(ctx_len=32, block_size=8, n_blocks=2)
    assert mask.shape == (16, 48)
    assert mask[0, :8].all() and not mask[0, 8:32].any()
    assert mask[0, 32:40].all() and not mask[0, 40:48].any()
    assert mask[8, :16].all() and mask[8, 40:48].all() and not mask[8, 32:40].any()

    kl_vis = np.array([0.0, 0.5, 2.0, 10.0, float("nan")], dtype=np.float64)
    w_vis = compute_visual_grounding_weights_np(kl_vis, beta_vis=1.5, kl_cap=4.0)
    assert np.allclose(w_vis, [1.0, 1.75, 4.0, 7.0, 1.0], atol=1e-12)
    assert w_vis[3] > w_vis[1] > w_vis[0]

    w_dp = compute_dpace_prefix_weights_np(np.array([0.9, 0.2, 0.8, 0.7]), rho=0.5)
    assert np.allclose(w_dp, [1.0, 0.9, 0.45, 0.36], atol=1e-12)

    rng_np = np.random.default_rng(7)
    z = rng_np.standard_normal((10, 512)) * 2.5
    lse_ref = np.max(z, axis=-1) + np.log(np.sum(np.exp(z - np.max(z, axis=-1, keepdims=True)), axis=-1))
    lse_tiled = tiled_logsumexp_np(z, vocab_chunk=97)
    assert np.allclose(lse_ref, lse_tiled, atol=1e-11)
    log("[PASS 3/7] Block-diffusion mask, MMFlash visual-grounding weights, D-PACE weights & tiled LSE verified")

    # Test 4: Synthetic MMFlash forward + backward optimization step (NumPy + optional PyTorch)
    h_dim, v_dim, b_sz = 32, 64, 16
    x_ctx = rng_np.standard_normal((b_sz - 1, h_dim)).astype(np.float64) * 0.5
    lm_head = rng_np.standard_normal((v_dim, h_dim)).astype(np.float64) * 0.3
    t_logits = (x_ctx @ (rng_np.standard_normal((h_dim, h_dim)) * 0.4)) @ lm_head.T
    t_probs = np.exp(t_logits - tiled_logsumexp_np(t_logits, 16)[:, None])
    w_proj = np.eye(h_dim, dtype=np.float64) * 0.1
    tok_w = compute_visual_grounding_weights_np(np.linspace(0.1, 3.0, b_sz - 1))

    def _np_kl_step(w_mat: np.ndarray) -> Tuple[float, np.ndarray]:
        h_out = x_ctx @ w_mat
        logits = h_out @ lm_head.T
        lse = tiled_logsumexp_np(logits, 16)
        lp = logits - lse[:, None]
        p = np.exp(lp)
        kl = np.sum(t_probs * (np.log(np.clip(t_probs, 1e-12, 1.0)) - lp), axis=-1)
        loss = float(np.sum(tok_w * kl) / np.sum(tok_w))
        d_logits = (p - t_probs) * (tok_w / np.sum(tok_w))[:, None]
        grad_w = x_ctx.T @ (d_logits @ lm_head)
        return loss, grad_w

    loss0, g0 = _np_kl_step(w_proj)
    for _ in range(12):
        _, g = _np_kl_step(w_proj)
        w_proj -= 0.4 * g
    loss1, _ = _np_kl_step(w_proj)
    assert math.isfinite(loss0) and math.isfinite(loss1) and loss1 < loss0 * 0.75

    try:
        import torch

        torch.manual_seed(0)
        dh = torch.randn(15, 32, requires_grad=True)
        lm = torch.randn(128, 32)
        tk_i = torch.randint(0, 128, (15, 8))
        tk_l = torch.randn(15, 8)
        ww = torch.linspace(1.0, 4.0, 15)
        lt, pb, qb = _tiled_weighted_forward_kl_torch(dh, lm, tk_i, tk_l, ww, vocab_chunk=37)
        lt.backward()
        assert torch.isfinite(lt) and dh.grad is not None and torch.isfinite(dh.grad).all()
        assert pb.shape == (15,) and qb.shape == (15,)
    except ImportError:
        pass
    log(f"[PASS 4/7] Forward/backward MMFlash visual-weighted Forward-KL verified (loss {loss0:.4f} -> {loss1:.4f})")

    # Test 5: Block E[tau] evaluator & Hard 5-domain OOD gate (PASS + ABORT_REGRESSION)
    base_m = np.zeros((20, 15), dtype=bool)
    base_m[:, :3] = True  # E[tau] = 4.0
    tuned_m = np.zeros((20, 15), dtype=bool)
    tuned_m[:, :6] = True  # E[tau] = 7.0
    assert abs(compute_block_e_tau_np(base_m, 16) - 4.0) < 1e-9
    assert abs(compute_block_e_tau_np(tuned_m, 16) - 7.0) < 1e-9
    assert abs(compute_block_e_tau_np(tuned_m, 8) - 7.0) < 1e-9

    base_ood = {d: {"e_tau_b8": 3.5, "e_tau_b16": 4.2} for d in OCR_DOMAINS}
    good_ood = {d: {"e_tau_b8": 4.3, "e_tau_b16": 5.6} for d in OCR_DOMAINS}
    bad_ood = copy.deepcopy(good_ood)
    bad_ood["handwriting_forms"]["e_tau_b16"] = 3.9
    g_pass = evaluate_ood_domain_gate(base_ood, good_ood, primary_block_size=16)
    g_fail = evaluate_ood_domain_gate(base_ood, bad_ood, primary_block_size=16)
    assert g_pass["allow_export"] and g_pass["verdict"] == "PASS_EXPORT_APPROVED"
    assert not g_fail["allow_export"] and g_fail["verdict"] == "ABORTED_OOD_REGRESSION"
    log("[PASS 5/7] Block E[tau] (B=8,16) & hard 5-domain OOD gate (PASS + ABORT_OOD_REGRESSION) verified")

    # Test 6: Drop-in SGLang/vLLM Safetensors export + packaging + serving scripts + budget guard
    with tempfile.TemporaryDirectory(prefix="orion_e1_selftest_") as td:
        td_p = Path(td)
        exp_dir = td_p / "chandra2-mmflash-dpace"
        st_info = write_safetensors_numpy(
            exp_dir / "model.safetensors",
            {
                "fc.weight": w_proj.astype(np.float32),
                "hidden_norm.weight": np.ones((h_dim,), dtype=np.float32),
            },
            metadata={"format": "pt", "orion_session": "E1_self_test"},
        )
        hdr, _ = read_safetensors_header(exp_dir / "model.safetensors")
        assert "fc.weight" in hdr and hdr["fc.weight"]["shape"] == [h_dim, h_dim]
        write_strict_json(
            exp_dir / "config.json",
            {
                "architectures": ["DFlashDraftModel"],
                "block_size": 16,
                "dflash_config": {"target_layer_ids": list(DEFAULT_TARGET_LAYER_IDS), "mask_token_id": 0},
            },
        )
        write_rtx3090_serving_scripts(exp_dir, "chandra2-mmflash-dpace", DEFAULT_TEACHER_REPO)
        pkg = package_chunked_artifacts(
            exp_dir,
            {"job": "self_test_e1", "ood_domain_gate": g_pass, "export": st_info},
            td_p / "out_w5_chandra2_mmflash.tar.gz",
        )
        assert Path(pkg["tar_path"]).is_file() and pkg["size_bytes"] > 500
        assert (exp_dir / "sglang_launch_rtx3090.sh").is_file()
        assert (exp_dir / "vllm_launch_rtx3090.sh").is_file()

    stop_ok, _, _ = check_budget_guard(time.monotonic() - 3600.0, max_wall_min=45.0, cu_per_hour=13.0, cu_cap=25.0)
    assert stop_ok
    log("[PASS 6/7] Safetensors export, SGLang/vLLM RTX 3090 scripts, chunked packaging & budget guard verified")

    # Test 7: Self-source hygiene (pure ASCII, zero em/en-dashes, zero PII)
    src = Path(__file__).read_text(encoding="utf-8")
    assert all(ord(c) < 128 for c in src), "Non-ASCII byte in script source"
    assert "\u2014" not in src and "\u2013" not in src
    assert not re.search(r"/home/[a-zA-Z0-9_]+|192\.168\.|100\.\d+\.\d+\.\d+", src)
    elapsed = time.monotonic() - t0
    log(f"[PASS 7/7] Source hygiene (pure ASCII, 0 dashes, 0 PII) verified | total={elapsed:.2f}s")
    log("=== SESSION E1 (CHANDRA-OCR-2 MMFLASH) ALL 7 SELF-TESTS PASSED ===")
    return 0


DEFAULT_WORK_ROOT = Path(os.environ.get("ORION_WORK_ROOT") or ("/content" if Path("/content").is_dir() else "."))


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Session E1: Chandra-OCR-2 MMFlash Block-Diffusion D-PACE Trainer.")
    ap.add_argument("--self-test", action="store_true", help="Run offline pure-CPU self-test (<15s, 0 CU) and exit.")
    ap.add_argument("--teacher-repo", default=os.environ.get("ORION_CHANDRA2_TEACHER", DEFAULT_TEACHER_REPO))
    ap.add_argument("--mmflash-repo", default=os.environ.get("ORION_CHANDRA2_MMFLASH", DEFAULT_MMFLASH_REPO))
    ap.add_argument("--out-dir", default=os.environ.get("ORION_OUT_DIR", str(DEFAULT_WORK_ROOT / "out_chandra2_mmflash")))
    ap.add_argument("--out-tar", default=os.environ.get("ORION_OUT_TAR", str(DEFAULT_WORK_ROOT / "out_w5_chandra2_mmflash.tar.gz")))
    ap.add_argument("--n-per-domain", type=int, default=int(os.environ.get("ORION_OCR_N_PER_DOMAIN", "40")))
    ap.add_argument("--hf-augment", action="store_true", default=(os.environ.get("ORION_OCR_HF_AUGMENT", "1") != "0"))
    ap.add_argument("--hf-max-per-domain", type=int, default=int(os.environ.get("ORION_OCR_HF_MAX", "24")))
    ap.add_argument("--epochs", type=int, default=int(os.environ.get("ORION_EPOCHS", "3")))
    ap.add_argument("--lr", type=float, default=float(os.environ.get("ORION_LR", "1.5e-4")))
    ap.add_argument("--dpace-rho", type=float, default=float(os.environ.get("ORION_DPACE_RHO", "0.5")))
    ap.add_argument("--vis-beta", type=float, default=float(os.environ.get("ORION_VIS_BETA", "1.5")))
    ap.add_argument("--vis-kl-cap", type=float, default=float(os.environ.get("ORION_VIS_KL_CAP", "4.0")))
    ap.add_argument("--blocks-per-doc", type=int, default=int(os.environ.get("ORION_BLOCKS_PER_DOC", "6")))
    ap.add_argument("--max-seq-len", type=int, default=int(os.environ.get("ORION_MAX_SEQ_LEN", "2048")))
    ap.add_argument("--max-image-pixels", type=int, default=int(os.environ.get("ORION_MAX_IMAGE_PIXELS", "262144")))
    ap.add_argument("--min-overall-gain", type=float, default=float(os.environ.get("ORION_MIN_GAIN", "0.02")))
    ap.add_argument("--max-wall-min", type=float, default=float(os.environ.get("ORION_MAX_WALL_MIN", str(DEFAULT_MAX_WALL_MIN))))
    ap.add_argument("--cu-cap", type=float, default=float(os.environ.get("ORION_CU_CAP", str(DEFAULT_BUDGET_CU_CAP))))
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_known_args(argv)[0]


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()
    return run_colab_training(args)


if __name__ == "__main__":
    raise SystemExit(main())
