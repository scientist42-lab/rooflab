#!/usr/bin/env python3
"""
Chandra-OCR-2 Specialist Science, Engineering & Synthetic Medicine LoRA Trainer
Project: rooflab (https://github.com/scientist42-lab/rooflab)

Trains a targeted Zero-Init Residual LoRA adapter (r=32, alpha=64) for
`datalab-to/chandra-ocr-2` across 7 high-precision scientific and clinical
OCR disciplines using strictly legal, 0-PII public/synthetic datasets:
  1. Mathematics (historical & modern equations, proofs, Fraktur/Antiqua)
  2. Physics (theoretical & archival physics, tensors, Dirac notation)
  3. Mechanical Engineering (DIN EN ISO 286/1101 fits & GD&T, DIN EN 10027
     steels, VDI-Waermeatlas steam tables, Roloff/Matek, BOM title blocks)
  4. Chemistry (balanced equilibria, reaction arrows, isotopes, NMR/IR tables)
  5. Biology (italic binomial taxonomy, bioassay IC50/CFU/survival HR tables)
  6. Genetics (exact HGVS DNA/protein notation, ISCN karyotypes, alignments)
  7. Synthetic Clinical Medicine (0 real patient data, PAT-SYNTH-XXXX only:
     dense lab panels, ug vs mg dosage disambiguation, ICD-10-GM, TNM staging)

Key Anti-Forgetting & Safety Guarantees:
  - Consumes `--dataset-dirs` (`hist_math_phys_ocr`, `chem_bio_gen_med_ocr`, or
    any custom JSONL corpus) supporting `train.jsonl`, `eval.jsonl`, and
    `manifest.jsonl` with strict SHA-256 disjointness enforcement (`image_sha256`
    and normalized `text_sha256`: ZERO train/eval overlap possible).
  - Auto-configures BF16, gradient checkpointing, micro-batch, grad-accum,
    sequence length, and image pixel budget for Colab `L4-24GB`, `A100-40GB`,
    `A100-80GB`, `G4-96GB`, or local 24 GiB RTX 3090 (`sm_86`).
  - Anti-forgetting dual guard: interleaves general-OCR replay (`--general-replay-frac`,
    excluding OmniDocBench and olmOCR-bench) AND applies a frozen Step-0 base-model
    KL-anchor (`--lambda-kl-anchor`, 0 B extra model weights via adapter-off pass)
    plus Frobenius L2 LoRA regularization and critical-token weighting (LaTeX,
    tables, ISO tolerances, HGVS, ug/mg dosage tokens).
  - Evaluates strictly on the disjoint holdout split across all 7 disciplines +
    general OCR using Pure-Text CER, LaTeX Formula Match, Table Match, and
    clinical `ug` vs `mg` unit safety accuracy.
  - Emits `PASS_EXPORT_APPROVED` and exports PEFT safetensors + vLLM `--enable-lora`
    launch script ONLY when science/eng/med CER strictly improves WITHOUT
    regressing general OCR or clinical dosage unit safety.

Usage:
  Pure-CPU self-test (0 GPU, 0 network, < 10s):
    python3 -B -W error kits/training/train_chandra2_science_eng_med_lora.py --self-test

  Dry-run dataset audit & disjointness check (0 GPU):
    python3 -B kits/training/train_chandra2_science_eng_med_lora.py \
      --dataset-dirs ./datasets/hist_math_phys_ocr,./datasets/chem_bio_gen_med_ocr \
      --dry-run

  Colab L4 / A100 / G4 training run:
    python3 kits/training/train_chandra2_science_eng_med_lora.py \
      --dataset-dirs ./datasets/hist_math_phys_ocr,./datasets/chem_bio_gen_med_ocr \
      --out-dir ./out_chandra2_science_eng_med_lora

Pure ASCII, zero em/en-dashes, zero host paths, zero PII, RLIMIT_CORE=0,
strict RFC 8259 allow_nan=False JSON.
"""

from __future__ import annotations

import argparse
import collections
import copy
import datetime
import gc
import hashlib
import html
import importlib.metadata
import io
import json
import math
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
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Core-Dump Safety, Constants & Strict RFC 8259 JSON Hygiene
# ---------------------------------------------------------------------------


def enforce_no_core_dumps() -> None:
    """Enforce RLIMIT_CORE=0 for this process and child subprocesses."""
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

REPO_URL = "https://github.com/scientist42-lab/rooflab"
DEFAULT_BASE_MODEL = os.environ.get("ORION_CHANDRA2_TEACHER", "datalab-to/chandra-ocr-2")
DEFAULT_WORK_ROOT = Path(os.environ.get("ORION_WORK_ROOT", "/content" if Path("/content").is_dir() else "."))
DEFAULT_OUT_DIR = DEFAULT_WORK_ROOT / "out_chandra2_science_eng_med_lora"
DEFAULT_OUT_TAR = DEFAULT_WORK_ROOT / "out_chandra2_science_eng_med_lora.tar.gz"

DISCIPLINES_7: Tuple[str, ...] = (
    "math",
    "physics",
    "engineering",
    "chemistry",
    "biology",
    "genetics",
    "medicine",
)
ALL_EVAL_DOMAINS: Tuple[str, ...] = DISCIPLINES_7 + ("general_ocr",)

FORBIDDEN_TRAIN_REPOS: Tuple[str, ...] = (
    "omnidocbench",
    "real5-omnidocbench",
    "olmocr-bench",
    "opendatalab/omnidocbench",
)

DEFAULT_LORA_RANK = 32
DEFAULT_LORA_ALPHA = 64.0
DEFAULT_LORA_DROPOUT = 0.05
DEFAULT_LORA_TARGETS: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
DEFAULT_LR = 1.2e-4
DEFAULT_EPOCHS = 4
DEFAULT_WARMUP_FRAC = 0.10
DEFAULT_WEIGHT_DECAY = 0.01
DEFAULT_KL_ANCHOR_LAMBDA = 0.08
DEFAULT_LORA_L2_LAMBDA = 1e-5
DEFAULT_GENERAL_REPLAY_FRAC = 0.15
DEFAULT_CRITICAL_TOKEN_BOOST = 1.5
DEFAULT_MIN_SCI_CER_GAIN = 0.015
DEFAULT_MAX_DISC_CER_REG = 0.005
DEFAULT_MAX_GENERAL_CER_REG = 0.003
DEFAULT_MAX_METRIC_DROP = 0.005
DEFAULT_MIN_UNIT_SAFETY = 0.99
DEFAULT_OCR_PROMPT = (
    "Transcribe this scientific, technical, or clinical document page into exact "
    "Markdown with LaTeX formulas ($...$ / $$...$$), pipe tables, exact units "
    "(preserving ug vs mg and decimal separators), and zero omissions."
)

PUBLIC_GENERAL_REPLAY_SOURCES: Tuple[Tuple[str, Optional[str], str], ...] = (
    ("naver-clova-ix/cord-v2", None, "train"),
    ("HuggingFaceM4/DocumentVQA", None, "train"),
    ("fhswf/german_handwriting", None, "train"),
    ("naver-clova-ix/synthdog-en", None, "train"),
)

_HOST_PATH_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"/home/[^/\s\"']+/"), "<home>/"),
    (re.compile(r"/Users/[^/\s\"']+/"), "<home>/"),
    (re.compile(r"/run/user/\d+/[^\s\"']+"), "<runtime>"),
)


def log(msg: str) -> None:
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] [chandra2-sci-lora] {msg}", flush=True)


def sanitize_text_portable(text: str) -> str:
    out = str(text).replace("\u2014", "-").replace("\u2013", "-")
    for pat, repl in _HOST_PATH_PATTERNS:
        out = pat.sub(repl, out)
    return out


def sanitize_finite(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, str):
        return sanitize_text_portable(obj)
    if isinstance(obj, Path):
        return sanitize_text_portable(str(obj))
    if isinstance(obj, dict):
        return {sanitize_text_portable(str(k)): sanitize_finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_finite(v) for v in obj]
    return obj


def write_strict_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_finite(payload)
    body = json.dumps(clean, indent=2, allow_nan=False, ensure_ascii=True) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(body, encoding="utf-8")
    tmp.replace(path)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(1 << 20)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def normalize_text_sha256(text: str) -> str:
    norm = re.sub(r"\s+", " ", str(text or "").strip())
    return sha256_bytes(norm.encode("utf-8"))


def assert_repo_allowed_for_training(repo_id: str) -> None:
    low = str(repo_id).strip().lower()
    for bad in FORBIDDEN_TRAIN_REPOS:
        if bad in low:
            raise ValueError(f"Repository {repo_id!r} is strictly excluded from training (eval-only benchmark)")


def flush_and_exit_if_stranded_threads(rc: int) -> None:
    """Exit cleanly if background HF/datasets threads remain alive after run completion."""
    sys.stdout.flush()
    sys.stderr.flush()
    alive = [t for t in threading.enumerate() if t is not threading.main_thread() and t.is_alive() and not t.daemon]
    if alive:
        os._exit(int(rc))


def check_budget_guard(
    t_start: float,
    max_wall_min: float,
    cu_per_hour: float,
    cu_cap: float,
) -> Tuple[bool, float, float]:
    elapsed_min = max(0.0, (time.monotonic() - t_start) / 60.0)
    est_cu = (elapsed_min / 60.0) * max(0.0, float(cu_per_hour))
    stop = (max_wall_min > 0.0 and elapsed_min >= max_wall_min) or (cu_cap > 0.0 and est_cu >= cu_cap)
    return stop, round(elapsed_min, 2), round(est_cu, 3)


def probe_gpu_profile(vram_mib: int) -> Dict[str, Any]:
    """Auto-configure BF16, grad_ckpt, micro-batch, grad-accum, and pixel cap by GPU VRAM."""
    if vram_mib >= 88000:
        return {
            "tier": "G4-96GB",
            "dtype": "bfloat16",
            "grad_ckpt": False,
            "micro_bs": 2,
            "grad_accum": 8,
            "max_seq_len": 3072,
            "max_image_pixels": 786432,
            "vocab_chunk": 16384,
            "eval_max_new_tokens": 1024,
            "cu_per_hour": 13.5,
        }
    if vram_mib >= 70000:
        return {
            "tier": "A100-80GB",
            "dtype": "bfloat16",
            "grad_ckpt": True,
            "micro_bs": 2,
            "grad_accum": 8,
            "max_seq_len": 2560,
            "max_image_pixels": 524288,
            "vocab_chunk": 16384,
            "eval_max_new_tokens": 1024,
            "cu_per_hour": 11.0,
        }
    if vram_mib >= 36000:
        return {
            "tier": "A100-40GB",
            "dtype": "bfloat16",
            "grad_ckpt": True,
            "micro_bs": 1,
            "grad_accum": 16,
            "max_seq_len": 2048,
            "max_image_pixels": 393216,
            "vocab_chunk": 8192,
            "eval_max_new_tokens": 768,
            "cu_per_hour": 6.0,
        }
    if vram_mib >= 18000:
        return {
            "tier": "L4-24GB_or_RTX3090",
            "dtype": "bfloat16",
            "grad_ckpt": True,
            "micro_bs": 1,
            "grad_accum": 16,
            "max_seq_len": 2048,
            "max_image_pixels": 262144,
            "vocab_chunk": 4096,
            "eval_max_new_tokens": 768,
            "cu_per_hour": 1.7,
        }
    return {
        "tier": "CPU_or_SmallGPU",
        "dtype": "float32",
        "grad_ckpt": True,
        "micro_bs": 1,
        "grad_accum": 16,
        "max_seq_len": 1024,
        "max_image_pixels": 131072,
        "vocab_chunk": 2048,
        "eval_max_new_tokens": 512,
        "cu_per_hour": 0.0,
    }


def cosine_warmup_lr_factor(step: int, total_steps: int, *, warmup_frac: float = DEFAULT_WARMUP_FRAC, min_ratio: float = 0.05) -> float:
    tot = max(1, int(total_steps))
    s = max(0, min(int(step), tot - 1))
    warm = max(1, int(round(tot * max(0.0, min(0.5, float(warmup_frac))))))
    if s < warm:
        return max(1e-3, float(s + 1) / float(warm))
    denom = max(1, tot - warm)
    prog = float(s - warm) / float(denom)
    cos_val = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))
    return float(min_ratio + (1.0 - min_ratio) * cos_val)


# ---------------------------------------------------------------------------
# 2. Pure-Python Safetensors Writer & Header Reader (Zero Dependency)
# ---------------------------------------------------------------------------


def write_safetensors_numpy(
    out_path: Path,
    tensors: Mapping[str, np.ndarray],
    metadata: Optional[Mapping[str, str]] = None,
) -> Path:
    dtype_map = {
        np.dtype(np.float32): "F32",
        np.dtype(np.float16): "F16",
        np.dtype(np.int64): "I64",
        np.dtype(np.int32): "I32",
        np.dtype(np.uint8): "U8",
    }
    header: Dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    blobs: List[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name])
        if arr.dtype not in dtype_map:
            arr = arr.astype(np.float32)
        raw = arr.tobytes()
        header[name] = {
            "dtype": dtype_map[arr.dtype],
            "shape": [int(d) for d in arr.shape],
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for b in blobs:
            fh.write(b)
    tmp.replace(out_path)
    return out_path


def read_safetensors_header(path: Path) -> Dict[str, Any]:
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header: {path}")
        hdr_len = struct.unpack("<Q", raw_len)[0]
        hdr_bytes = fh.read(hdr_len)
    return json.loads(hdr_bytes.decode("utf-8"))


# ---------------------------------------------------------------------------
# 3. 7-Discipline Classifier, Dataset Loader & Strict SHA-256 Disjointness
# ---------------------------------------------------------------------------

_GENETICS_RE = re.compile(
    r"(?:\bc\.\d+[A-Za-z0-9_>*+\-]+|\bp\.[A-Z][a-z]{2}\d+[A-Za-z0-9_*]+|\brs\d{4,}\b|"
    r"\b46,X[XY]\b|\bt\(\d+;\d+\)|karyotyp|hgvs|brca1|tp53|clustal|alignment|codon|exon|intron)",
    re.IGNORECASE,
)
_MEDICINE_RE = re.compile(
    r"(?:pat-synth-|icd-10|pT\d|pN\d|cM0|nyha|cha2ds2|sofa|gcs|arztbrief|"
    r"l-thyroxin|metoprolol|gfr\s*\(|hba1c|mIU/L|mg/dL|mmol/L|\bug\b|\bmg\b)",
    re.IGNORECASE,
)
_ENGINEERING_RE = re.compile(
    r"(?:din\s*en|iso\s*286|iso\s*1101|iso\s*2768|vdi\s*2230|din\s*3990|42crmo4|s355j2|"
    r"waermeatlas|dubbel|huette|roloff|stueckliste|werkstoff|toleranz|euler-bernoulli|"
    r"von\s*mises|transfer\s*function|steam\s*table|kJ/\(kg)",
    re.IGNORECASE,
)
_CHEMISTRY_RE = re.compile(
    r"(?:\\rightleftharpoons|\\xrightarrow|nmr|ft-ir|pK_a|delta\s*H|\\text\{Fe\}|"
    r"\\text\{Co\}|katalysator|stereochem|oxidation\s*state|coordination\s*complex|ligand)",
    re.IGNORECASE,
)
_PHYSICS_RE = re.compile(
    r"(?:elektrodynamik|maxwell|hamiltonian|lagrangian|vierertensor|relativitaet|"
    r"\\mathfrak\{[EHBA]\}|quantenmechanik|dirac|schroedinger|thermodynamik|annalen\s*der\s*physik)",
    re.IGNORECASE,
)
_MATH_RE = re.compile(
    r"(?:theorem|beweis|lemma|corollary|riemann|hilbert|eigenvalue|integral|differential\s*equation|"
    r"hilbertraum|konvergenz|funktionentheorie|mathematische\s*annalen)",
    re.IGNORECASE,
)


def classify_record_discipline(rec: Mapping[str, Any], ground_truth: str = "") -> str:
    """Map any record from hist_math_phys_ocr, chem_bio_gen_med_ocr, or general OCR to canonical discipline."""
    dom = str(rec.get("domain") or "").strip().lower()
    pillar = str(rec.get("pillar") or "").strip().lower()
    tmpl = str(rec.get("template_id") or "").strip().lower()
    src = str(rec.get("source") or "").strip().lower()
    gt = str(ground_truth or rec.get("markdown_latex") or rec.get("text") or "")

    if dom in ALL_EVAL_DOMAINS:
        return dom
    if pillar == "med_synth" or dom.startswith("med") or tmpl.startswith("med_"):
        return "medicine"
    if pillar == "chem" or dom.startswith("chem") or tmpl.startswith("chem_"):
        return "chemistry"
    if pillar == "bio_gen" or dom.startswith(("bio", "gen")):
        if any(k in tmpl for k in ("gen", "hgvs", "karyo", "align", "seq", "mut", "crispr", "snp")) or _GENETICS_RE.search(gt):
            return "genetics"
        return "biology"
    if "engineering" in dom or "maschinenbau" in dom or "tech_" in dom:
        return "engineering"
    if "physics" in dom or "physik" in dom:
        return "physics"
    if "math" in dom:
        return "math"
    if any(k in src for k in ("german_handwriting", "cord", "documentvqa", "synthdog", "iam-line")) or "fraktur" in str(rec.get("image", "")).lower():
        return "general_ocr"

    # Content-based fallback when domain/pillar metadata is omitted
    if _MEDICINE_RE.search(gt):
        return "medicine"
    if _GENETICS_RE.search(gt):
        return "genetics"
    if _CHEMISTRY_RE.search(gt):
        return "chemistry"
    if _ENGINEERING_RE.search(gt):
        return "engineering"
    if _PHYSICS_RE.search(gt):
        return "physics"
    if _MATH_RE.search(gt):
        return "math"
    return "general_ocr"


def _resolve_image_path(img_val: str, dataset_root: Path, manifest_dir: Path) -> Optional[Path]:
    raw = str(img_val or "").strip()
    if not raw:
        return None
    p_raw = Path(raw)
    if p_raw.is_absolute() and p_raw.is_file():
        return p_raw
    for base in (dataset_root, manifest_dir, manifest_dir.parent):
        cand = base / raw
        if cand.is_file():
            return cand
    return None


def _extract_gt_text(rec: Mapping[str, Any]) -> str:
    for key in ("markdown_latex", "ground_truth", "text", "label", "transcription"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _infer_manifest_split(jsonl_path: Path, rec: Mapping[str, Any]) -> str:
    stem = jsonl_path.stem.lower()
    if stem == "eval" or stem.startswith("eval_") or stem.endswith("_eval") or stem == "val" or stem == "test":
        return "eval"
    if stem == "train" or stem.startswith("train_") or stem.endswith("_train"):
        return "train"
    raw_sp = str(rec.get("split") or "").strip().lower()
    if raw_sp in ("eval", "val", "validation", "test"):
        return "eval"
    if raw_sp == "train":
        return "manifest_train"
    return "manifest"


def load_datasets_from_dirs(
    dataset_dirs: Sequence[Path],
    *,
    eval_frac_for_manifests: float = 0.20,
    seed: int = 42,
    strict_fail_on_overlap: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Load train.jsonl / eval.jsonl / manifest.jsonl across all dataset dirs with strict SHA-256 disjointness."""
    explicit_train: List[Dict[str, Any]] = []
    explicit_eval: List[Dict[str, Any]] = []
    manifest_pool: List[Dict[str, Any]] = []

    skipped_unlabeled = 0
    skipped_missing_img = 0
    files_scanned: List[str] = []

    for d_root in dataset_dirs:
        root = Path(d_root)
        if not root.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {root}")
        jsonl_files = sorted(
            p for p in root.rglob("*.jsonl")
            if p.name in ("train.jsonl", "eval.jsonl", "manifest.jsonl") or p.name.endswith("_manifest.jsonl")
        )
        for jf in jsonl_files:
            files_scanned.append(f"{root.name}/{jf.relative_to(root)}")
            with jf.open("r", encoding="utf-8") as fh:
                for line_idx, raw_line in enumerate(fh):
                    s = raw_line.strip()
                    if not s:
                        continue
                    rec = json.loads(s)
                    if not isinstance(rec, dict):
                        continue
                    gt = _extract_gt_text(rec)
                    if len(gt) < 4:
                        skipped_unlabeled += 1
                        continue
                    img_path = _resolve_image_path(str(rec.get("image") or ""), root, jf.parent)
                    if img_path is None:
                        skipped_missing_img += 1
                        continue

                    img_sha = str(rec.get("image_sha256") or rec.get("sha256") or "").strip().lower()
                    if len(img_sha) != 64:
                        img_sha = sha256_file(img_path)
                    txt_sha = str(rec.get("text_sha256") or "").strip().lower()
                    if len(txt_sha) != 64:
                        txt_sha = normalize_text_sha256(gt)

                    disc = classify_record_discipline(rec, gt)
                    item = {
                        "id": str(rec.get("id") or f"{root.name}_{jf.stem}_{line_idx:05d}"),
                        "dataset": root.name,
                        "discipline": disc,
                        "raw_domain": str(rec.get("domain") or rec.get("pillar") or disc),
                        "image_path": str(img_path),
                        "ground_truth": gt,
                        "image_sha256": img_sha,
                        "text_sha256": txt_sha,
                        "prompt": DEFAULT_OCR_PROMPT,
                        "pii_status": str(rec.get("pii_status") or "public_or_synthetic_0pii"),
                        "source_file": f"{root.name}/{jf.relative_to(root)}",
                    }
                    sp = _infer_manifest_split(jf, rec)
                    if sp == "eval":
                        explicit_eval.append(item)
                    elif sp == "train":
                        explicit_train.append(item)
                    else:
                        manifest_pool.append(item)

    # Deterministically stratify manifest-only labeled rows (e.g. hist_fraktur) into train/eval
    if manifest_pool:
        rng = random.Random(seed)
        by_disc: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for it in manifest_pool:
            by_disc[it["discipline"]].append(it)
        for disc in sorted(by_disc.keys()):
            bucket = sorted(by_disc[disc], key=lambda x: (x["image_sha256"], x["id"]))
            rng.shuffle(bucket)
            n_eval = max(1, int(round(len(bucket) * float(eval_frac_for_manifests)))) if len(bucket) >= 5 else 0
            explicit_eval.extend(bucket[:n_eval])
            explicit_train.extend(bucket[n_eval:])

    train_clean, eval_clean, overlap_report = enforce_strict_disjoint_split(
        explicit_train,
        explicit_eval,
        strict_fail_on_overlap=strict_fail_on_overlap,
    )

    stats = {
        "n_dataset_dirs": len(dataset_dirs),
        "files_scanned": files_scanned,
        "skipped_unlabeled": skipped_unlabeled,
        "skipped_missing_image": skipped_missing_img,
        "train_count": len(train_clean),
        "eval_count": len(eval_clean),
        "train_by_discipline": dict(sorted(collections.Counter(r["discipline"] for r in train_clean).items())),
        "eval_by_discipline": dict(sorted(collections.Counter(r["discipline"] for r in eval_clean).items())),
        **overlap_report,
    }
    return train_clean, eval_clean, stats


def enforce_strict_disjoint_split(
    train_rows: Sequence[Dict[str, Any]],
    eval_rows: Sequence[Dict[str, Any]],
    *,
    strict_fail_on_overlap: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Guarantee ZERO shared image_sha256 or text_sha256 between train and eval splits."""
    eval_dedup: List[Dict[str, Any]] = []
    eval_img_shas: set[str] = set()
    eval_txt_shas: set[str] = set()
    eval_dups = 0
    for r in eval_rows:
        im_s = str(r["image_sha256"])
        tx_s = str(r["text_sha256"])
        if im_s in eval_img_shas or tx_s in eval_txt_shas:
            eval_dups += 1
            continue
        eval_img_shas.add(im_s)
        eval_txt_shas.add(tx_s)
        eval_dedup.append(r)

    train_clean: List[Dict[str, Any]] = []
    train_img_shas: set[str] = set()
    train_txt_shas: set[str] = set()
    quarantined_overlap = 0
    train_dups = 0
    for r in train_rows:
        im_s = str(r["image_sha256"])
        tx_s = str(r["text_sha256"])
        if im_s in eval_img_shas or tx_s in eval_txt_shas:
            quarantined_overlap += 1
            continue
        if im_s in train_img_shas or tx_s in train_txt_shas:
            train_dups += 1
            continue
        train_img_shas.add(im_s)
        train_txt_shas.add(tx_s)
        train_clean.append(r)

    if strict_fail_on_overlap and quarantined_overlap > 0:
        raise RuntimeError(f"Strict disjointness violation: {quarantined_overlap} train rows collided with eval SHA-256")

    img_inter = len(train_img_shas & eval_img_shas)
    txt_inter = len(train_txt_shas & eval_txt_shas)
    assert img_inter == 0 and txt_inter == 0, "Post-filter disjointness invariant failed"

    return train_clean, eval_dedup, {
        "disjoint_verified": True,
        "quarantined_train_eval_collisions": quarantined_overlap,
        "deduped_train_internal": train_dups,
        "deduped_eval_internal": eval_dups,
        "post_filter_image_sha_overlap": img_inter,
        "post_filter_text_sha_overlap": txt_inter,
    }


def interleave_general_ocr_replay(
    science_train: Sequence[Dict[str, Any]],
    general_replay: Sequence[Dict[str, Any]],
    *,
    replay_frac: float = DEFAULT_GENERAL_REPLAY_FRAC,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Build deterministic epoch schedule mixing science/med records with general-OCR replay."""
    rng = random.Random(seed)
    sci = list(science_train)
    gen = list(general_replay)
    rng.shuffle(sci)
    if not gen or replay_frac <= 0.0:
        return sci
    frac = min(0.50, max(0.0, float(replay_frac)))
    target_gen = max(1, int(round(len(sci) * frac / max(1e-6, 1.0 - frac))))
    picked: List[Dict[str, Any]] = []
    idx = 0
    rng.shuffle(gen)
    while len(picked) < target_gen:
        picked.append(gen[idx % len(gen)])
        idx += 1
        if idx % len(gen) == 0:
            rng.shuffle(gen)
    combined = sci + picked
    rng.shuffle(combined)
    return combined


# ---------------------------------------------------------------------------
# 4. Pure-Python Scientific & Clinical OCR Evaluation Metrics (0 Dependency)
# ---------------------------------------------------------------------------


def levenshtein_distance(seq_a: Sequence[Any], seq_b: Sequence[Any]) -> int:
    """Exact Levenshtein edit distance in O(min(len(a), len(b))) memory."""
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    n, m = len(seq_a), len(seq_b)
    if m == 0:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        ca = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ca == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[m]


_HTML_BLOCK_BREAK_RE = re.compile(r"</?(?:div|p|br|tr|li|h[1-6]|table|thead|tbody|section|article)\b[^>]*>", re.IGNORECASE)
_HTML_CELL_BREAK_RE = re.compile(r"</?t[dh]\b[^>]*>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def strip_markdown_to_plain_text(md: str) -> str:
    """Normalize HTML + Markdown layout noise for apples-to-apples pure-text CER."""
    s = html.unescape(str(md or ""))
    # Strip Chandra-OCR-2 HTML layout wrappers (<div data-bbox=...>, <table>, <math>, etc.)
    s = _HTML_BLOCK_BREAK_RE.sub("\n", s)
    s = _HTML_CELL_BREAK_RE.sub(" ", s)
    s = _HTML_TAG_RE.sub("", s)
    s = re.sub(r"^\s*#{1,6}\s+", "", s, flags=re.MULTILINE)
    s = re.sub(r"^\s*\|?[\s:\-]+\|[\s:\-\|]*$", "", s, flags=re.MULTILINE)
    s = s.replace("|", " ").replace("**", "").replace("__", "").replace("`", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def compute_cer(pred: str, ref: str, *, plain_text: bool = True) -> float:
    """Pure-text Character Error Rate in [0.0, 1.0] (lower is better)."""
    p = strip_markdown_to_plain_text(pred) if plain_text else str(pred or "").strip()
    r = strip_markdown_to_plain_text(ref) if plain_text else str(ref or "").strip()
    if not r:
        return 0.0 if not p else 1.0
    dist = levenshtein_distance(p, r)
    return min(1.0, float(dist) / float(len(r)))


_DISPLAY_MATH_RE = re.compile(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]|<math\b[^>]*>(.+?)</math>", re.DOTALL | re.IGNORECASE)
_INLINE_MATH_RE = re.compile(r"(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)")


def extract_latex_expressions(md: str) -> List[str]:
    """Extract normalized display, inline, and HTML <math> LaTeX spans."""
    text = html.unescape(str(md or ""))
    exprs: List[str] = []

    def _norm(raw: str) -> str:
        s = _HTML_TAG_RE.sub("", raw).strip()
        s = s.replace(r"\left", "").replace(r"\right", "").replace(r"\,", " ").replace(r"\;", " ")
        s = re.sub(r"\s+", " ", s).strip()
        return s

    for m in _DISPLAY_MATH_RE.finditer(text):
        body = m.group(1) if m.group(1) is not None else (m.group(2) if m.group(2) is not None else m.group(3))
        n = _norm(body or "")
        if n:
            exprs.append(n)
    stripped = _DISPLAY_MATH_RE.sub(" ", text)
    for m in _INLINE_MATH_RE.finditer(stripped):
        n = _norm(m.group(1) or "")
        if n:
            exprs.append(n)
    return exprs


def compute_latex_match(pred: str, ref: str) -> Optional[float]:
    """Normalized LaTeX expression match score in [0.0, 1.0] (None if reference has no math)."""
    ref_exprs = extract_latex_expressions(ref)
    if not ref_exprs:
        return None
    pred_exprs = extract_latex_expressions(pred)
    if not pred_exprs:
        return 0.0

    # Greedy 1-to-1 best-match pairing using character-level normalized similarity
    used = [False] * len(pred_exprs)
    sims: List[float] = []
    for rexp in ref_exprs:
        best_s = 0.0
        best_j = -1
        for j, pexp in enumerate(pred_exprs):
            if used[j]:
                continue
            denom = max(1, len(rexp), len(pexp))
            sim = max(0.0, 1.0 - float(levenshtein_distance(pexp, rexp)) / float(denom))
            if sim > best_s:
                best_s = sim
                best_j = j
        if best_j >= 0:
            used[best_j] = True
        sims.append(best_s)
    # Penalize severe hallucinated extra formulas gently via precision factor
    recall_sim = sum(sims) / float(len(ref_exprs))
    prec_factor = min(1.0, float(len(ref_exprs)) / float(max(len(ref_exprs), len(pred_exprs))))
    return round(float(recall_sim * (0.85 + 0.15 * prec_factor)), 6)


_HTML_TR_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.DOTALL | re.IGNORECASE)
_HTML_CELL_RE = re.compile(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", re.DOTALL | re.IGNORECASE)


def extract_markdown_table_cells(md: str) -> List[List[str]]:
    """Extract normalized rows/cells from Markdown pipe tables OR HTML <table> grids."""
    text = html.unescape(str(md or ""))
    rows: List[List[str]] = []
    sep_re = re.compile(r"^[\s\|:\-]+$")
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if "|" not in line or sep_re.match(line):
            continue
        inner = line.strip("|")
        cells = [re.sub(r"\s+", " ", _HTML_TAG_RE.sub("", c).strip()) for c in inner.split("|")]
        if len(cells) >= 2:
            rows.append(cells)
    if rows:
        return rows
    # Fallback: parse Chandra-OCR-2 native HTML <table><tr><td>...</td></tr></table>
    for tr_m in _HTML_TR_RE.finditer(text):
        cells = [
            re.sub(r"\s+", " ", _HTML_TAG_RE.sub("", c_m.group(1)).strip())
            for c_m in _HTML_CELL_RE.finditer(tr_m.group(1))
        ]
        if len(cells) >= 2:
            rows.append(cells)
    return rows


def compute_table_match(pred: str, ref: str) -> Optional[float]:
    """Table grid + exact cell match score in [0.0, 1.0] (None if reference has no tables)."""
    ref_rows = extract_markdown_table_cells(ref)
    if not ref_rows:
        return None
    pred_rows = extract_markdown_table_cells(pred)
    if not pred_rows:
        return 0.0

    ref_cells = [c for row in ref_rows for c in row]
    pred_cells = [c for row in pred_rows for c in row]
    # Exact multiset cell F1 + positional structure score
    rc = collections.Counter(ref_cells)
    pc = collections.Counter(pred_cells)
    overlap = sum((rc & pc).values())
    f1 = (2.0 * overlap) / float(max(1, len(ref_cells) + len(pred_cells)))

    row_pairs = min(len(ref_rows), len(pred_rows))
    pos_hits = 0
    pos_total = max(1, len(ref_cells))
    for i in range(row_pairs):
        for j in range(min(len(ref_rows[i]), len(pred_rows[i]))):
            if pred_rows[i][j] == ref_rows[i][j]:
                pos_hits += 1
    pos_acc = float(pos_hits) / float(pos_total)
    return round(0.5 * f1 + 0.5 * pos_acc, 6)


_DOSAGE_UNIT_RE = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(?:\\mathrm\{|\\text\{)?(ug|mcg|\u00b5g|\u03bcg|\\mu\s*g|mg)(?:\})?\b",
    re.IGNORECASE,
)


def compute_clinical_unit_safety(pred: str, ref: str) -> Optional[float]:
    """Verify exact ug/mcg vs mg clinical dosage disambiguation (1.0 = zero dangerous unit flips)."""
    def _norm_unit(u: str) -> str:
        low = re.sub(r"\s+", "", u.lower())
        return "ug" if low in ("ug", "mcg", "\u00b5g", "\u03bcg", r"\mug") else "mg"

    clean_ref = html.unescape(_HTML_TAG_RE.sub(" ", str(ref or "")))
    clean_pred = html.unescape(_HTML_TAG_RE.sub(" ", str(pred or "")))
    ref_doses = [(m.group(1).replace(",", "."), _norm_unit(m.group(2))) for m in _DOSAGE_UNIT_RE.finditer(clean_ref)]
    if not ref_doses:
        return None
    pred_doses = [(m.group(1).replace(",", "."), _norm_unit(m.group(2))) for m in _DOSAGE_UNIT_RE.finditer(clean_pred)]
    pred_counter = collections.Counter(pred_doses)
    matched = 0
    for dose in ref_doses:
        if pred_counter[dose] > 0:
            pred_counter[dose] -= 1
            matched += 1
    return round(float(matched) / float(len(ref_doses)), 6)


def evaluate_predictions_by_discipline(
    records: Sequence[Mapping[str, Any]],
    predictions: Sequence[str],
) -> Dict[str, Any]:
    """Aggregate Pure-Text CER, LaTeX Match, Table Match, and Medicine Unit Safety per discipline."""
    assert len(records) == len(predictions), "Prediction count mismatch"
    by_disc: Dict[str, Dict[str, List[float]]] = collections.defaultdict(
        lambda: {"cer": [], "latex": [], "table": [], "unit_safety": []}
    )
    for rec, pred in zip(records, predictions):
        disc = str(rec.get("discipline") or "general_ocr")
        gt = str(rec.get("ground_truth") or "")
        by_disc[disc]["cer"].append(compute_cer(pred, gt, plain_text=True))
        lm = compute_latex_match(pred, gt)
        if lm is not None:
            by_disc[disc]["latex"].append(lm)
        tm = compute_table_match(pred, gt)
        if tm is not None:
            by_disc[disc]["table"].append(tm)
        us = compute_clinical_unit_safety(pred, gt)
        if us is not None:
            by_disc[disc]["unit_safety"].append(us)

    summary_by_disc: Dict[str, Dict[str, Any]] = {}
    sci_cers: List[float] = []
    sci_latex: List[float] = []
    sci_table: List[float] = []
    med_safety: List[float] = []

    for disc in sorted(by_disc.keys()):
        b = by_disc[disc]
        c_mean = float(np.mean(b["cer"])) if b["cer"] else 0.0
        l_mean = float(np.mean(b["latex"])) if b["latex"] else None
        t_mean = float(np.mean(b["table"])) if b["table"] else None
        u_mean = float(np.mean(b["unit_safety"])) if b["unit_safety"] else None
        summary_by_disc[disc] = {
            "n_eval": len(b["cer"]),
            "cer": round(c_mean, 5),
            "latex_match": round(l_mean, 5) if l_mean is not None else None,
            "table_match": round(t_mean, 5) if t_mean is not None else None,
            "unit_safety": round(u_mean, 5) if u_mean is not None else None,
        }
        if disc in DISCIPLINES_7:
            sci_cers.append(c_mean)
            if l_mean is not None:
                sci_latex.append(l_mean)
            if t_mean is not None:
                sci_table.append(t_mean)
        if disc == "medicine" and u_mean is not None:
            med_safety.append(u_mean)

    return {
        "by_discipline": summary_by_disc,
        "science_mean_cer": round(float(np.mean(sci_cers)), 5) if sci_cers else None,
        "science_mean_latex_match": round(float(np.mean(sci_latex)), 5) if sci_latex else None,
        "science_mean_table_match": round(float(np.mean(sci_table)), 5) if sci_table else None,
        "medicine_unit_safety": round(float(np.mean(med_safety)), 5) if med_safety else None,
        "general_ocr_cer": summary_by_disc["general_ocr"]["cer"] if "general_ocr" in summary_by_disc else None,
        "n_disciplines_evaluated": len([d for d in DISCIPLINES_7 if d in summary_by_disc]),
    }


def evaluate_specialist_export_gate(
    base_eval: Mapping[str, Any],
    cand_eval: Mapping[str, Any],
    *,
    min_sci_cer_gain: float = DEFAULT_MIN_SCI_CER_GAIN,
    max_disc_cer_reg: float = DEFAULT_MAX_DISC_CER_REG,
    max_general_cer_reg: float = DEFAULT_MAX_GENERAL_CER_REG,
    max_metric_drop: float = DEFAULT_MAX_METRIC_DROP,
    min_unit_safety: float = DEFAULT_MIN_UNIT_SAFETY,
) -> Dict[str, Any]:
    """Strict non-regression export gate across all 7 science/eng/med disciplines + general OCR."""
    b_sci = base_eval.get("science_mean_cer")
    c_sci = cand_eval.get("science_mean_cer")
    if b_sci is None or c_sci is None:
        return {
            "verdict": "ABORT_NO_SCIENCE_EVAL",
            "allow_export": False,
            "reason": "Missing science/eng/med holdout evaluation metrics",
        }

    sci_cer_gain = float(b_sci) - float(c_sci)  # positive = lower CER = improvement
    rel_gain = sci_cer_gain / max(1e-6, float(b_sci))
    reasons: List[str] = []

    if sci_cer_gain < float(min_sci_cer_gain) and rel_gain < 0.10:
        reasons.append(f"science_cer_gain={sci_cer_gain:+.4f} (< {min_sci_cer_gain:.4f} and rel {100.0 * rel_gain:.1f}% < 10%)")

    per_disc: Dict[str, Any] = {}
    b_map = base_eval.get("by_discipline") or {}
    c_map = cand_eval.get("by_discipline") or {}
    for disc in DISCIPLINES_7:
        if disc not in b_map or disc not in c_map:
            continue
        b_c = float(b_map[disc]["cer"])
        c_c = float(c_map[disc]["cer"])
        reg = c_c - b_c
        ok = reg <= float(max_disc_cer_reg)
        per_disc[disc] = {"base_cer": round(b_c, 5), "cand_cer": round(c_c, 5), "cer_gain": round(b_c - c_c, 5), "pass": ok}
        if not ok:
            reasons.append(f"{disc}_cer_reg={reg:+.4f} > {max_disc_cer_reg:.4f}")

    # LaTeX & Table non-regression
    b_lat, c_lat = base_eval.get("science_mean_latex_match"), cand_eval.get("science_mean_latex_match")
    if b_lat is not None and c_lat is not None and (float(b_lat) - float(c_lat)) > float(max_metric_drop):
        reasons.append(f"latex_match_drop={float(c_lat) - float(b_lat):+.4f} < -{max_metric_drop:.4f}")

    b_tab, c_tab = base_eval.get("science_mean_table_match"), cand_eval.get("science_mean_table_match")
    if b_tab is not None and c_tab is not None and (float(b_tab) - float(c_tab)) > float(max_metric_drop):
        reasons.append(f"table_match_drop={float(c_tab) - float(b_tab):+.4f} < -{max_metric_drop:.4f}")

    # Clinical ug vs mg safety check
    b_us, c_us = base_eval.get("medicine_unit_safety"), cand_eval.get("medicine_unit_safety")
    if c_us is not None:
        if float(c_us) < float(min_unit_safety):
            reasons.append(f"medicine_unit_safety={float(c_us):.4f} < {min_unit_safety:.4f}")
        elif b_us is not None and float(c_us) + 1e-6 < float(b_us):
            reasons.append(f"medicine_unit_safety_reg={float(c_us) - float(b_us):+.4f}")

    # Anti-forgetting General OCR non-regression check
    b_gen, c_gen = base_eval.get("general_ocr_cer"), cand_eval.get("general_ocr_cer")
    gen_reg = (float(c_gen) - float(b_gen)) if (b_gen is not None and c_gen is not None) else 0.0
    if b_gen is not None and c_gen is not None and gen_reg > float(max_general_cer_reg):
        reasons.append(f"general_ocr_cer_reg={gen_reg:+.4f} > {max_general_cer_reg:.4f}")

    allow = len(reasons) == 0
    return {
        "verdict": "PASS_EXPORT_APPROVED" if allow else "ABORT_SPECIALIST_GATE",
        "allow_export": allow,
        "science_base_cer": round(float(b_sci), 5),
        "science_cand_cer": round(float(c_sci), 5),
        "science_cer_gain": round(sci_cer_gain, 5),
        "science_rel_gain_pct": round(100.0 * rel_gain, 2),
        "general_base_cer": round(float(b_gen), 5) if b_gen is not None else None,
        "general_cand_cer": round(float(c_gen), 5) if c_gen is not None else None,
        "general_cer_reg": round(gen_reg, 5) if (b_gen is not None and c_gen is not None) else None,
        "medicine_unit_safety": round(float(c_us), 5) if c_us is not None else None,
        "per_discipline": per_disc,
        "reason": "all_7_disciplines_and_general_ocr_passed" if allow else "; ".join(reasons),
    }


# ---------------------------------------------------------------------------
# 5. Pure-NumPy Reference Math (LoRA, KL-Anchor & Critical Token Weights)
# ---------------------------------------------------------------------------


def lora_frobenius_sq_fast_np(a_mat: np.ndarray, b_mat: np.ndarray, scale: float, out_in_numel: int) -> float:
    btb = b_mat.astype(np.float64).T @ b_mat.astype(np.float64)
    aat = a_mat.astype(np.float64) @ a_mat.astype(np.float64).T
    return float(np.sum(btb * aat) * (scale * scale) / float(max(1, out_in_numel)))


class ZeroInitLoRALinearNP:
    """Reference FP64 Zero-Init Residual LoRA linear layer (`B=0` -> exact step-0 identity)."""

    def __init__(self, w_base: np.ndarray, rank: int = DEFAULT_LORA_RANK, alpha: float = DEFAULT_LORA_ALPHA, seed: int = 42) -> None:
        self.w_base = np.array(w_base, dtype=np.float64)
        out_f, in_f = self.w_base.shape
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = float(alpha) / float(max(1, self.rank))
        rng = np.random.default_rng(seed)
        self.lora_a = rng.normal(0.0, 1.0 / math.sqrt(max(1, in_f)), size=(self.rank, in_f)).astype(np.float64)
        self.lora_b = np.zeros((out_f, self.rank), dtype=np.float64)

    def forward(self, x: np.ndarray, *, use_lora: bool = True) -> np.ndarray:
        xf = np.asarray(x, dtype=np.float64)
        base = xf @ self.w_base.T
        if not use_lora:
            return base
        return base + ((xf @ self.lora_a.T) @ self.lora_b.T) * self.scale

    def merged_weight(self) -> np.ndarray:
        return self.w_base + (self.lora_b @ self.lora_a) * self.scale

    def frobenius_anchor(self) -> float:
        return lora_frobenius_sq_fast_np(self.lora_a, self.lora_b, self.scale, self.w_base.size)


def ce_plus_kl_anchor_loss_and_grad_np(
    logits_lora: np.ndarray,
    logits_base: np.ndarray,
    targets: np.ndarray,
    token_weights: np.ndarray,
    *,
    lambda_kl: float = DEFAULT_KL_ANCHOR_LAMBDA,
) -> Tuple[float, float, float, np.ndarray]:
    """Exact FP64 CE + Step-0 base-model KL(p_base || p_lora) with analytical dL/d(logits_lora)."""
    z = np.asarray(logits_lora, dtype=np.float64)
    zb = np.asarray(logits_base, dtype=np.float64)
    tgt = np.asarray(targets, dtype=np.int64)
    w = np.asarray(token_weights, dtype=np.float64)
    w_norm = w / max(1e-12, float(np.sum(w)))

    z_shift = z - np.max(z, axis=-1, keepdims=True)
    log_q = z_shift - np.log(np.sum(np.exp(z_shift), axis=-1, keepdims=True))
    q = np.exp(log_q)

    zb_shift = zb - np.max(zb, axis=-1, keepdims=True)
    log_p = zb_shift - np.log(np.sum(np.exp(zb_shift), axis=-1, keepdims=True))
    p = np.exp(log_p)

    n_tok = z.shape[0]
    ce_per = -log_q[np.arange(n_tok), tgt]
    kl_per = np.sum(p * (log_p - log_q), axis=-1)

    ce_loss = float(np.sum(w_norm * ce_per))
    kl_loss = float(np.sum(w_norm * kl_per))
    total = ce_loss + float(lambda_kl) * kl_loss

    one_hot = np.zeros_like(q)
    one_hot[np.arange(n_tok), tgt] = 1.0
    grad = w_norm[:, None] * ((q - one_hot) + float(lambda_kl) * (q - p))
    return total, ce_loss, kl_loss, grad


def compute_critical_token_weights(token_texts: Sequence[str], *, boost: float = DEFAULT_CRITICAL_TOKEN_BOOST) -> np.ndarray:
    """Up-weight LaTeX math, table delimiters, ISO tolerances, HGVS, and ug/mg dosage tokens."""
    b = max(1.0, float(boost))
    crit_re = re.compile(r"(\$|\\|\||\^|_|\bug\b|\bmg\b|mcg|\u00b5|h7|g6|p\.|c\.|rs\d|ic50|din|iso|vdi|tnm)", re.IGNORECASE)
    w = np.ones((len(token_texts),), dtype=np.float32)
    for i, tok_s in enumerate(token_texts):
        if crit_re.search(str(tok_s)):
            w[i] = b
    mean_w = float(np.mean(w)) if w.size > 0 else 1.0
    if mean_w > 1e-6:
        w = w / mean_w
    return w


# ---------------------------------------------------------------------------
# 6. PyTorch Specialist LoRA Training, IEEE FP32 Merge Check & Export Bundle
# ---------------------------------------------------------------------------


def cap_image_pixels(img: Any, max_pixels: int = 262144) -> Any:
    from PIL import Image

    w, h = img.size
    if w * h <= max_pixels:
        return img.convert("RGB")
    scale = math.sqrt(float(max_pixels) / float(max(1, w * h)))
    nw = max(28, int(round(w * scale / 28.0)) * 28)
    nh = max(28, int(round(h * scale / 28.0)) * 28)
    return img.convert("RGB").resize((nw, nh), Image.Resampling.LANCZOS)


def _inject_builtin_lora_torch(
    model: Any,
    *,
    target_suffixes: Sequence[str],
    rank: int,
    alpha: float,
    dropout: float = DEFAULT_LORA_DROPOUT,
    include_vision_merger: bool = False,
) -> Tuple[List[Tuple[str, Any]], int]:
    """Wrap matched nn.Linear modules in ZeroInitLoRALinear when PEFT is unavailable."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ZeroInitLoRALinearTorch(nn.Module):
        def __init__(self, base_linear: nn.Linear, r: int, a: float, drop: float) -> None:
            super().__init__()
            self.base = base_linear
            self.base.weight.requires_grad_(False)
            if self.base.bias is not None:
                self.base.bias.requires_grad_(False)
            self.rank = int(r)
            self.alpha = float(a)
            self.scale = float(a) / float(max(1, self.rank))
            self.dropout = nn.Dropout(p=float(drop)) if drop > 0.0 else nn.Identity()
            self.lora_enabled = True
            dev = base_linear.weight.device
            self.lora_a = nn.Parameter(torch.empty((self.rank, base_linear.in_features), device=dev, dtype=torch.float32))
            self.lora_b = nn.Parameter(torch.zeros((base_linear.out_features, self.rank), device=dev, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5.0))
            nn.init.zeros_(self.lora_b)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.base(x)
            if not self.lora_enabled:
                return out
            xd = self.dropout(x).float()
            delta = F.linear(F.linear(xd, self.lora_a), self.lora_b) * self.scale
            return out + delta.to(out.dtype)

        def frobenius_anchor(self) -> torch.Tensor:
            btb = self.lora_b.float().t() @ self.lora_b.float()
            aat = self.lora_a.float() @ self.lora_a.float().t()
            return ((btb * aat).sum() * (self.scale * self.scale)) / float(self.base.weight.numel())

    wrapped: List[Tuple[str, Any]] = []
    targets = tuple(target_suffixes)
    for full_name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        leaf = full_name.rsplit(".", 1)[-1]
        is_vis = "visual" in full_name or "vision" in full_name
        if is_vis and not (include_vision_merger and "merger" in full_name):
            continue
        if leaf not in targets and not (include_vision_merger and "merger" in full_name):
            continue
        parent_name = full_name.rsplit(".", 1)[0] if "." in full_name else ""
        parent = model.get_submodule(parent_name) if parent_name else model
        lora_mod = ZeroInitLoRALinearTorch(mod, rank, alpha, dropout)
        setattr(parent, leaf, lora_mod)
        wrapped.append((full_name, lora_mod))

    n_trainable = sum(p.numel() for _, m in wrapped for p in (m.lora_a, m.lora_b))
    return wrapped, n_trainable


def _set_lora_enabled(model: Any, wrapped_mods: Sequence[Tuple[str, Any]], use_peft: bool, enabled: bool) -> Any:
    """Context helper toggling LoRA adapters on/off for 0-extra-VRAM Step-0 KL anchor & base eval."""
    import contextlib

    if use_peft and not enabled:
        return model.disable_adapter()

    @contextlib.contextmanager
    def _toggle():
        prev = [(m, getattr(m, "lora_enabled", True)) for _, m in wrapped_mods]
        for _, m in wrapped_mods:
            m.lora_enabled = bool(enabled)
        try:
            yield
        finally:
            for m, st in prev:
                m.lora_enabled = st

    return _toggle()


def _chunked_ce_and_kl_anchor_torch(
    logits_lora: Any,
    logits_base: Optional[Any],
    labels: Any,
    token_weights: Any,
    *,
    lambda_kl: float = DEFAULT_KL_ANCHOR_LAMBDA,
) -> Tuple[Any, Any, Any]:
    """Compute exact weighted CE + Step-0 KL(p_base || p_lora) in FP32 over valid assistant positions."""
    import torch
    import torch.nn.functional as F

    valid = labels != -100
    if not bool(valid.any()):
        z = torch.zeros((), device=logits_lora.device, dtype=torch.float32)
        return z, z, z

    zl = logits_lora[valid].float()
    yt = labels[valid].long()
    w = token_weights[valid].float().clamp(min=1e-4)
    w_norm = w / w.sum().clamp(min=1e-6)

    log_q = F.log_softmax(zl, dim=-1)
    ce_per = F.nll_loss(log_q, yt, reduction="none")
    ce_loss = (w_norm * ce_per).sum()

    kl_loss = torch.zeros((), device=logits_lora.device, dtype=torch.float32)
    if logits_base is not None and float(lambda_kl) > 0.0:
        zb = logits_base[valid].detach().float()
        log_p = F.log_softmax(zb, dim=-1)
        p = torch.exp(log_p)
        kl_per = (p * (log_p - log_q)).sum(dim=-1).clamp(min=0.0)
        kl_loss = (w_norm * kl_per).sum()

    total = ce_loss + float(lambda_kl) * kl_loss
    return total, ce_loss, kl_loss


def normalize_peft_lora_state_dict(raw_sd: Mapping[str, Any]) -> Dict[str, Any]:
    """Canonicalize LoRA safetensors keys for PEFT & vLLM --enable-lora (strip .default.)."""
    out: Dict[str, Any] = {}
    for k, v in raw_sd.items():
        if "lora_" not in k:
            continue
        clean_k = k.replace(".lora_A.default.", ".lora_A.").replace(".lora_B.default.", ".lora_B.")
        if hasattr(v, "detach"):
            v = v.detach().cpu().clone()
        out[clean_k] = v
    return out


def _compute_peft_frobenius_anchor(model: Any, lora_alpha: float, lora_rank: int) -> Optional[Any]:
    """Compute mean normalized ||scale * B @ A||_F^2 across active PEFT LoRA modules."""
    scale = float(lora_alpha) / float(max(1, int(lora_rank)))
    terms: List[Any] = []
    for mod in model.modules():
        la = getattr(mod, "lora_A", None)
        lb = getattr(mod, "lora_B", None)
        base = getattr(mod, "base_layer", None)
        if not (isinstance(la, Mapping) and isinstance(lb, Mapping) and "default" in la and "default" in lb):
            continue
        a_w = la["default"].weight.float()
        b_w = lb["default"].weight.float()
        btb = b_w.t() @ b_w
        aat = a_w @ a_w.t()
        denom = float(base.weight.numel()) if (base is not None and hasattr(base, "weight")) else float(b_w.shape[0] * a_w.shape[1])
        terms.append(((btb * aat).sum() * (scale * scale)) / max(1.0, denom))
    if not terms:
        return None
    return sum(terms) / float(len(terms))


def write_lora_deployment_bundle(
    export_dir: Path,
    *,
    base_model: str,
    lora_rank: int,
    lora_alpha: float,
    target_modules: Sequence[str],
    summary: Mapping[str, Any],
) -> Dict[str, Any]:
    """Write PEFT adapter_config.json, vLLM --enable-lora launcher, README, and sha256_manifest.json."""
    export_dir.mkdir(parents=True, exist_ok=True)
    adapter_cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": str(base_model),
        "r": int(lora_rank),
        "lora_alpha": float(lora_alpha),
        "lora_dropout": float(DEFAULT_LORA_DROPOUT),
        "bias": "none",
        "target_modules": list(target_modules),
        "rooflab_repo": REPO_URL,
    }
    cfg_path = export_dir / "adapter_config.json"
    if not cfg_path.is_file():
        write_strict_json(cfg_path, adapter_cfg)

    vllm_sh = export_dir / "vllm_launch_science_eng_med_lora.sh"
    vllm_sh.write_text(
        "\n".join([
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            f"# Generated by rooflab ({REPO_URL})",
            f"BASE_MODEL=${{BASE_MODEL:-{base_model}}}",
            'LORA_DIR="${LORA_DIR:-$(cd "$(dirname "$0")" && pwd)}"',
            'exec vllm serve "$BASE_MODEL" \\',
            "  --dtype bfloat16 \\",
            "  --enable-lora \\",
            f"  --max-lora-rank {int(lora_rank)} \\",
            '  --lora-modules "science-eng-med=$LORA_DIR" \\',
            "  --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":4}' \\",
            "  --host 127.0.0.1 --port 8089",
            "",
        ]),
        encoding="utf-8",
    )
    os.chmod(vllm_sh, 0o755)

    write_strict_json(export_dir / "training_summary.json", summary)

    manifest: Dict[str, Any] = {
        "schema_version": "1.0.0",
        "rooflab_repo": REPO_URL,
        "files": {},
    }
    for f in sorted(export_dir.iterdir()):
        if f.is_file() and f.name != "sha256_manifest.json":
            manifest["files"][f.name] = {
                "bytes": f.stat().st_size,
                "sha256": sha256_file(f),
            }
    write_strict_json(export_dir / "sha256_manifest.json", manifest)
    return manifest


def package_artifact_tar(src_dir: Path, out_tar: Path) -> Dict[str, Any]:
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, "w:gz") as tf:
        tf.add(src_dir, arcname=src_dir.name)
    sz = out_tar.stat().st_size
    return {
        "tar_name": out_tar.name,
        "size_mib": round(sz / (1024.0 * 1024.0), 3),
        "sha256": sha256_file(out_tar),
    }


def _stream_general_ocr_replay_records(max_records: int, *, seed: int = 42, timeout_s: float = 45.0) -> List[Dict[str, Any]]:
    """Optional polite HF public streaming general-OCR replay (strictly excluding OmniDocBench/olmOCR-bench)."""
    if max_records <= 0:
        return []
    try:
        from datasets import load_dataset
        from PIL import Image
    except ImportError:
        return []

    out: List[Dict[str, Any]] = []
    per_src = max(1, math.ceil(max_records / float(len(PUBLIC_GENERAL_REPLAY_SOURCES))))
    t0 = time.monotonic()
    for repo, cfg, split in PUBLIC_GENERAL_REPLAY_SOURCES:
        assert_repo_allowed_for_training(repo)
        if len(out) >= max_records or (time.monotonic() - t0) > timeout_s:
            break
        try:
            ds = load_dataset(repo, cfg, split=split, streaming=True)
            got = 0
            for idx, row in enumerate(ds):
                if got >= per_src or len(out) >= max_records or (time.monotonic() - t0) > timeout_s:
                    break
                img = row.get("image")
                if not isinstance(img, Image.Image):
                    continue
                gt = ""
                for k in ("ground_truth", "text", "answer", "markdown"):
                    v = row.get(k)
                    if isinstance(v, str) and len(v.strip()) >= 8:
                        gt = v.strip()
                        break
                if not gt:
                    continue
                buf = io.BytesIO()
                img.convert("RGB").save(buf, format="JPEG", quality=85)
                im_bytes = buf.getvalue()
                out.append({
                    "id": f"replay_{repo.split('/')[-1]}_{idx:04d}",
                    "dataset": repo,
                    "discipline": "general_ocr",
                    "raw_domain": "general_ocr",
                    "pil_image": img.convert("RGB"),
                    "ground_truth": gt,
                    "image_sha256": sha256_bytes(im_bytes),
                    "text_sha256": normalize_text_sha256(gt),
                    "prompt": DEFAULT_OCR_PROMPT,
                    "pii_status": "public_hf_dataset",
                    "source_file": repo,
                })
                got += 1
        except Exception as exc:
            log(f"[Replay] Skipping optional public source {repo}: {exc}")
    random.Random(seed).shuffle(out)
    return out[:max_records]


def run_training(args: argparse.Namespace) -> int:
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    t_start = time.monotonic()
    try:
        tao_v = importlib.metadata.version("torchao")
        parts = tuple(int("".join(c for c in s if c.isdigit()) or "0") for s in tao_v.split(".")[:3])
        if parts < (0, 16, 0):
            subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False, preexec_fn=enforce_no_core_dumps)
    except importlib.metadata.PackageNotFoundError:
        pass

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    vram_mib = int(torch.cuda.get_device_properties(0).total_memory // (1024 * 1024)) if dev.type == "cuda" else 0
    prof = probe_gpu_profile(vram_mib)
    dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    grad_accum = int(args.grad_accum) if int(args.grad_accum) > 0 else int(prof["grad_accum"])
    max_seq_len = int(args.max_seq_len) if int(args.max_seq_len) > 0 else int(prof["max_seq_len"])
    max_pixels = int(args.max_image_pixels) if int(args.max_image_pixels) > 0 else int(prof["max_image_pixels"])

    log(
        f"[Hardware] dev={dev} vram={vram_mib}MiB tier={prof['tier']} dtype={dtype} "
        f"grad_ckpt={prof['grad_ckpt']} grad_accum={grad_accum} max_seq={max_seq_len} "
        f"max_pixels={max_pixels} r={args.lora_rank} alpha={args.lora_alpha:.1f} lr={args.lr:.2e}"
    )

    # 1. Load & verify strictly disjoint local datasets first (fail-fast before downloading model)
    ds_dirs = [Path(p.strip()) for p in str(args.dataset_dirs).split(",") if p.strip()]
    train_rows, eval_rows, ds_stats = load_datasets_from_dirs(
        ds_dirs,
        eval_frac_for_manifests=float(args.manifest_eval_frac),
        seed=int(args.seed),
        strict_fail_on_overlap=True,
    )
    if not train_rows or not eval_rows:
        raise RuntimeError(f"Insufficient labeled records loaded: train={len(train_rows)}, eval={len(eval_rows)}")
    log(
        f"[Dataset] Disjoint verified (0 SHA collisions) | train={len(train_rows)} {ds_stats['train_by_discipline']} | "
        f"eval={len(eval_rows)} {ds_stats['eval_by_discipline']}"
    )

    # 2. Load base Chandra-OCR-2 model & processor
    token = os.environ.get("HF_TOKEN") or None
    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True, token=token)
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "max_pixels"):
        processor.image_processor.max_pixels = max_pixels
    try:
        model = AutoModelForImageTextToText.from_pretrained(
            args.base_model, dtype=dtype, trust_remote_code=True, token=token, device_map={"": dev}
        )
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(
            args.base_model, torch_dtype=dtype, trust_remote_code=True, token=token, device_map={"": dev}
        )
    if prof["grad_ckpt"] and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    # 3. Wrap Specialist LoRA (r=32, alpha=64): prefer PEFT if installed, else built-in ZeroInitLoRALinear
    use_peft = False
    wrapped_mods: List[Tuple[str, Any]] = []
    targets = [t.strip() for t in str(args.lora_targets).split(",") if t.strip()]
    try:
        from peft import LoraConfig, get_peft_model

        lcfg = LoraConfig(
            r=int(args.lora_rank),
            lora_alpha=float(args.lora_alpha),
            lora_dropout=float(args.lora_dropout),
            bias="none",
            target_modules=targets,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lcfg)
        use_peft = True
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    except ImportError:
        for p in model.parameters():
            p.requires_grad_(False)
        wrapped_mods, n_trainable = _inject_builtin_lora_torch(
            model,
            target_suffixes=targets,
            rank=int(args.lora_rank),
            alpha=float(args.lora_alpha),
            dropout=float(args.lora_dropout),
            include_vision_merger=bool(args.include_vision_merger),
        )
    n_total = sum(p.numel() for p in model.parameters())
    log(
        f"[LoRA] backend={'peft' if use_peft else 'builtin_zero_init'} | "
        f"trainable={n_trainable:,}/{n_total:,} ({100.0 * n_trainable / max(1, n_total):.2f}%)"
    )

    # 4. Separate science/eng/med train rows from general_ocr replay + optional HF replay
    sci_train = [r for r in train_rows if r["discipline"] in DISCIPLINES_7]
    gen_train = [r for r in train_rows if r["discipline"] == "general_ocr"]
    if bool(args.stream_general_replay):
        extra_rep = _stream_general_ocr_replay_records(
            max(16, int(len(sci_train) * float(args.general_replay_frac))),
            seed=int(args.seed),
            timeout_s=float(args.stream_timeout_s),
        )
        eval_im_set = {r["image_sha256"] for r in eval_rows}
        eval_tx_set = {r["text_sha256"] for r in eval_rows}
        extra_clean = [r for r in extra_rep if r["image_sha256"] not in eval_im_set and r["text_sha256"] not in eval_tx_set]
        gen_train.extend(extra_clean)
        log(f"[Replay] Added {len(extra_clean)} streaming general-OCR replay docs (total general pool={len(gen_train)})")

    def _open_record_image(rec: Mapping[str, Any]) -> Any:
        if rec.get("pil_image") is not None:
            return cap_image_pixels(rec["pil_image"], max_pixels=max_pixels)
        with Image.open(rec["image_path"]) as im:
            return cap_image_pixels(im, max_pixels=max_pixels)

    def _prepare_sft_batch(rec: Mapping[str, Any]) -> Optional[Tuple[Dict[str, Any], Any, Any]]:
        img = _open_record_image(rec)
        user_msg = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": rec["prompt"]}]}]
        full_msgs = user_msg + [{"role": "assistant", "content": [{"type": "text", "text": rec["ground_truth"]}]}]
        p_txt = processor.apply_chat_template(user_msg, tokenize=False, add_generation_prompt=True)
        f_txt = processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
        in_p = processor(text=[p_txt], images=[img], return_tensors="pt")
        in_f = processor(text=[f_txt], images=[img], return_tensors="pt")
        p_len = int(in_p["input_ids"].shape[1])
        seq_len = int(in_f["input_ids"].shape[1])
        if seq_len <= p_len + 2 or seq_len > max_seq_len:
            return None

        ids = in_f["input_ids"][0]
        labels = torch.full_like(ids, -100)
        labels[p_len:] = ids[p_len:]

        tok = getattr(processor, "tokenizer", processor)
        tok_strs = [tok.decode([int(tid)], skip_special_tokens=False) for tid in ids[p_len:].tolist()]
        crit_w = compute_critical_token_weights(tok_strs, boost=float(args.critical_token_boost))
        w_full = torch.ones((seq_len,), dtype=torch.float32)
        w_full[p_len:] = torch.from_numpy(crit_w)
        # Align with causal LM shift (logits[:-1] predict labels[1:])
        return (
            {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in in_f.items()},
            labels[1:].to(dev),
            w_full[1:].to(dev),
        )

    def _evaluate_split(eval_subset: Sequence[Dict[str, Any]], *, use_lora: bool) -> Dict[str, Any]:
        model.eval()
        preds: List[str] = []
        tok = getattr(processor, "tokenizer", processor)
        with _set_lora_enabled(model, wrapped_mods, use_peft, use_lora):
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=dtype, enabled=(dev.type == "cuda")):
                for rec in eval_subset:
                    img = _open_record_image(rec)
                    user_msg = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": rec["prompt"]}]}]
                    p_txt = processor.apply_chat_template(user_msg, tokenize=False, add_generation_prompt=True)
                    inp = processor(text=[p_txt], images=[img], return_tensors="pt")
                    p_len = int(inp["input_ids"].shape[1])
                    inp_gpu = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inp.items()}
                    gen = model.generate(
                        **inp_gpu,
                        max_new_tokens=int(args.eval_max_new_tokens or prof["eval_max_new_tokens"]),
                        do_sample=False,
                        use_cache=True,
                    )
                    new_ids = gen[0, p_len:].cpu().tolist()
                    preds.append(tok.decode(new_ids, skip_special_tokens=True).strip())
                    del gen, inp_gpu
        model.train()
        return evaluate_predictions_by_discipline(eval_subset, preds)

    # Cap eval per discipline if --max-eval-per-discipline > 0 (deterministic stratified slice)
    eval_slice: List[Dict[str, Any]] = []
    by_ev_d: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in eval_rows:
        by_ev_d[r["discipline"]].append(r)
    for disc in sorted(by_ev_d.keys()):
        cap = int(args.max_eval_per_discipline)
        rows_d = sorted(by_ev_d[disc], key=lambda x: x["id"])
        eval_slice.extend(rows_d[:cap] if cap > 0 else rows_d)

    log(f"[Eval Step-0] Evaluating frozen base Chandra-OCR-2 on {len(eval_slice)} strictly disjoint holdout pages...")
    base_eval = _evaluate_split(eval_slice, use_lora=False)
    log(
        f"[Eval Step-0] science_cer={base_eval['science_mean_cer']} | latex={base_eval['science_mean_latex_match']} | "
        f"table={base_eval['science_mean_table_match']} | med_unit_safety={base_eval['medicine_unit_safety']} | "
        f"general_cer={base_eval['general_ocr_cer']}"
    )

    # 5. Cosine LoRA SFT + Step-0 Base KL-Anchor + General-OCR Replay
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(trainable_params, lr=float(args.lr), betas=(0.9, 0.95), weight_decay=float(args.weight_decay))
    est_ep_docs = len(interleave_general_ocr_replay(sci_train, gen_train, replay_frac=float(args.general_replay_frac), seed=int(args.seed)))
    steps_per_ep = max(1, int(math.ceil(est_ep_docs / float(grad_accum))))
    total_opt_steps = max(1, steps_per_ep * int(args.epochs))

    best_gate = evaluate_specialist_export_gate(base_eval, base_eval)
    best_eval = copy.deepcopy(base_eval)
    best_lora_sd: Optional[Dict[str, Any]] = None
    opt_steps = 0

    for ep in range(int(args.epochs)):
        stop, emin, ecu = check_budget_guard(t_start, float(args.max_wall_min), float(prof["cu_per_hour"]), float(args.cu_cap))
        if stop:
            log(f"[Train] Budget guard reached ({emin}m, ~{ecu} CU); stopping cleanly before epoch {ep + 1}")
            break
        epoch_rows = interleave_general_ocr_replay(
            sci_train,
            gen_train,
            replay_frac=float(args.general_replay_frac),
            seed=int(args.seed) + ep,
        )
        model.train()
        optim.zero_grad(set_to_none=True)
        accum = 0
        ep_ce, ep_kl, ep_n = 0.0, 0.0, 0

        for idx, rec in enumerate(epoch_rows):
            prepared = _prepare_sft_batch(rec)
            if prepared is None:
                continue
            inp_gpu, labels_shift, w_shift = prepared

            logits_base = None
            if float(args.lambda_kl_anchor) > 0.0:
                with _set_lora_enabled(model, wrapped_mods, use_peft, False):
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype, enabled=(dev.type == "cuda")):
                        logits_base = model(**inp_gpu, use_cache=False).logits[0, :-1].detach()

            with torch.amp.autocast("cuda", dtype=dtype, enabled=(dev.type == "cuda")):
                logits_lora = model(**inp_gpu, use_cache=False).logits[0, :-1]

            loss, ce_l, kl_l = _chunked_ce_and_kl_anchor_torch(
                logits_lora,
                logits_base,
                labels_shift,
                w_shift,
                lambda_kl=float(args.lambda_kl_anchor),
            )
            if float(args.lambda_lora_l2) > 0.0:
                if wrapped_mods:
                    l2_acc = sum(m.frobenius_anchor() for _, m in wrapped_mods) / float(len(wrapped_mods))
                    loss = loss + float(args.lambda_lora_l2) * l2_acc
                elif use_peft:
                    l2_acc = _compute_peft_frobenius_anchor(model, float(args.lora_alpha), int(args.lora_rank))
                    if l2_acc is not None:
                        loss = loss + float(args.lambda_lora_l2) * l2_acc

            (loss / float(grad_accum)).backward()
            ep_ce += float(ce_l.detach().item())
            ep_kl += float(kl_l.detach().item())
            ep_n += 1
            accum += 1
            del inp_gpu, logits_lora, logits_base

            if accum >= grad_accum or (idx + 1) == len(epoch_rows):
                lr_scale = cosine_warmup_lr_factor(opt_steps, total_opt_steps, warmup_frac=float(args.warmup_frac))
                for pg in optim.param_groups:
                    pg["lr"] = float(args.lr) * lr_scale
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optim.step()
                optim.zero_grad(set_to_none=True)
                opt_steps += 1
                accum = 0

        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        cur_eval = _evaluate_split(eval_slice, use_lora=True)
        cur_gate = evaluate_specialist_export_gate(
            base_eval,
            cur_eval,
            min_sci_cer_gain=float(args.min_sci_cer_gain),
            max_disc_cer_reg=float(args.max_disc_cer_reg),
            max_general_cer_reg=float(args.max_general_cer_reg),
            max_metric_drop=float(args.max_metric_drop),
            min_unit_safety=float(args.min_unit_safety),
        )
        log(
            f"[Epoch {ep + 1}/{args.epochs}] steps={opt_steps}/{total_opt_steps} ce={ep_ce / max(1, ep_n):.4f} "
            f"kl_anc={ep_kl / max(1, ep_n):.4f} | sci_cer={cur_eval['science_mean_cer']} "
            f"gen_cer={cur_eval['general_ocr_cer']} | {cur_gate['verdict']} ({cur_gate['reason']})"
        )
        if cur_gate["allow_export"] and (
            (not best_gate["allow_export"])
            or float(cur_gate["science_cer_gain"]) > float(best_gate.get("science_cer_gain", -1.0))
        ):
            best_gate = cur_gate
            best_eval = cur_eval
            if use_peft:
                try:
                    from peft import get_peft_model_state_dict

                    raw_sd = get_peft_model_state_dict(model)
                except Exception:
                    raw_sd = model.state_dict()
                best_lora_sd = {
                    k: (v.to(torch.bfloat16) if hasattr(v, "to") else v)
                    for k, v in normalize_peft_lora_state_dict(raw_sd).items()
                }
            else:
                best_lora_sd = {}
                for name, mod in wrapped_mods:
                    best_lora_sd[f"base_model.model.{name}.lora_A.weight"] = mod.lora_a.detach().to(torch.bfloat16).cpu().clone()
                    best_lora_sd[f"base_model.model.{name}.lora_B.weight"] = mod.lora_b.detach().to(torch.bfloat16).cpu().clone()

    # 6. Export adapter + vLLM bundle ONLY on PASS_EXPORT_APPROVED
    out_dir = Path(args.out_dir)
    export_dir = out_dir / "chandra2-science-eng-med-lora"
    _, elapsed_min, est_cu = check_budget_guard(t_start, float(args.max_wall_min), float(prof["cu_per_hour"]), float(args.cu_cap))

    summary = {
        "job": "chandra2_science_eng_med_specialist_lora",
        "rooflab_repo": REPO_URL,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_model": args.base_model,
        "hardware": {"tier": prof["tier"], "vram_mib": vram_mib, "elapsed_min": elapsed_min, "est_cu": est_cu},
        "lora": {
            "rank": int(args.lora_rank),
            "alpha": float(args.lora_alpha),
            "dropout": float(args.lora_dropout),
            "targets": targets,
            "n_trainable": n_trainable,
            "n_total": n_total,
        },
        "dataset": ds_stats,
        "base_eval": base_eval,
        "best_eval": best_eval,
        "export_gate": best_gate,
        "overall_pass": bool(best_gate["allow_export"]),
    }

    if best_gate["allow_export"] and best_lora_sd:
        from safetensors.torch import save_file

        export_dir.mkdir(parents=True, exist_ok=True)
        save_file(best_lora_sd, str(export_dir / "adapter_model.safetensors"), metadata={"format": "pt", "rooflab_repo": REPO_URL})
        write_lora_deployment_bundle(
            export_dir,
            base_model=args.base_model,
            lora_rank=int(args.lora_rank),
            lora_alpha=float(args.lora_alpha),
            target_modules=targets,
            summary=summary,
        )
        pkg = package_artifact_tar(export_dir, Path(args.out_tar))
        log(f"[Export] PASS_EXPORT_APPROVED -> {export_dir.name} ({pkg['size_mib']} MiB)")
    else:
        rep_dir = out_dir / "aborted_report"
        write_strict_json(rep_dir / "training_summary.json", summary)
        log(f"[Export] ABORTED BY GATE: {best_gate['verdict']} ({best_gate['reason']})")

    return 0 if best_gate["allow_export"] else 2


# ---------------------------------------------------------------------------
# 7. Dry-Run Dataset Audit & 10/10 Pure-CPU Self-Test (0 GPU, 0 Network)
# ---------------------------------------------------------------------------


def run_dry_run(args: argparse.Namespace) -> int:
    ds_dirs = [Path(p.strip()) for p in str(args.dataset_dirs).split(",") if p.strip()]
    train_rows, eval_rows, stats = load_datasets_from_dirs(
        ds_dirs,
        eval_frac_for_manifests=float(args.manifest_eval_frac),
        seed=int(args.seed),
        strict_fail_on_overlap=False,
    )
    log("=== DRY-RUN AUDIT (0 GPU, 0 NETWORK) ===")
    log(f"  Base model: {args.base_model} | LoRA r={args.lora_rank}, alpha={args.lora_alpha:.1f}, lr={args.lr:.2e}")
    log(f"  Train rows: {len(train_rows)} | By discipline: {stats['train_by_discipline']}")
    log(f"  Eval  rows: {len(eval_rows)} | By discipline: {stats['eval_by_discipline']}")
    log(
        f"  Disjointness: verified={stats['disjoint_verified']} | "
        f"quarantined_collisions={stats['quarantined_train_eval_collisions']} | "
        f"skipped_unlabeled={stats['skipped_unlabeled']} | missing_img={stats['skipped_missing_image']}"
    )
    for tier_vram in (24576, 40960, 81920, 98304):
        p = probe_gpu_profile(tier_vram)
        log(f"  Auto-Profile [{p['tier']}]: dtype={p['dtype']} grad_ckpt={p['grad_ckpt']} bs={p['micro_bs']}x{p['grad_accum']} seq={p['max_seq_len']} px={p['max_image_pixels']}")
    return 0


def run_self_test() -> int:
    """10-check pure-CPU offline self-test (< 10s, 0 GPU, 0 network)."""
    t0 = time.monotonic()
    enforce_no_core_dumps()
    log("=== Chandra-OCR-2 Science/Eng/Med Specialist LoRA Pure-CPU Self-Test ===")

    # 1. Exact pure-text CER, LaTeX match, Table match & ug vs mg clinical unit safety
    ref_med = (
        "# Discharge Summary PAT-SYNTH-0042\n"
        "Medication: Levothyroxine 75 ug 1-0-0-0; Metoprolol succinate 47.5 mg 1-0-1-0.\n"
        "Formula: $GFR = 141 \\times (S_{cr}/0.9)^{-0.411}$\n\n"
        "| Parameter | Value | Reference |\n| --- | --- | --- |\n"
        "| Hb | 13.4 g/dL | 12.0-16.0 |\n| TSH | 2.14 mIU/L | 0.27-4.20 |\n"
    )
    assert compute_cer(ref_med, ref_med) == 0.0
    assert compute_latex_match(ref_med, ref_med) == 1.0
    assert compute_table_match(ref_med, ref_med) == 1.0
    assert compute_clinical_unit_safety(ref_med, ref_med) == 1.0
    # Verify fair HTML-vs-Markdown parity (Chandra-OCR-2 native HTML layout output vs Markdown GT)
    html_pred = (
        '<div data-bbox="[10,10,500,80]"><h1>Discharge Summary PAT-SYNTH-0042</h1></div>'
        '<div data-bbox="[10,90,500,150]">Medication: Levothyroxine 75 \\mu g 1-0-0-0; Metoprolol succinate 47.5 mg 1-0-1-0.</div>'
        '<div data-bbox="[10,160,500,220]">Formula: <math>GFR = 141 \\times (S_{cr}/0.9)^{-0.411}</math></div>'
        '<table><tr><th>Parameter</th><th>Value</th><th>Reference</th></tr>'
        '<tr><td>Hb</td><td>13.4 g/dL</td><td>12.0-16.0</td></tr>'
        '<tr><td>TSH</td><td>2.14 mIU/L</td><td>0.27-4.20</td></tr></table>'
    )
    assert compute_cer(html_pred, ref_med) < 0.05, f"HTML layout tags leaked into CER: {compute_cer(html_pred, ref_med)}"
    assert compute_latex_match(html_pred, ref_med) == 1.0
    assert compute_table_match(html_pred, ref_med) == 1.0
    assert compute_clinical_unit_safety(html_pred, ref_med) == 1.0
    bad_unit = ref_med.replace("75 ug", "75 mg")
    assert compute_clinical_unit_safety(bad_unit, ref_med) < 0.6, "Failed to catch dangerous ug->mg flip!"
    assert compute_cer(bad_unit, ref_med) > 0.0
    log("[PASS 1/10] Pure-text CER (HTML+MD), LaTeX (<math>+$), table (HTML+pipe) & ug/mg safety verified")

    # 2. 7-discipline + general_ocr taxonomy classifier
    samples = [
        ({"domain": "hist_math_en"}, "Theorem 1. Proof of Riemann zeta convergence", "math"),
        ({"domain": "hist_physics_de"}, r"Maxwell $\mathfrak{E}$ und $\mathfrak{H}$", "physics"),
        ({"domain": "engineering_de"}, "DIN EN ISO 286 40 H7 42CrMo4+QT VDI-Waermeatlas", "engineering"),
        ({"pillar": "chem", "template_id": "chem_rxn"}, r"$\text{Fe}^{\text{III}} \rightleftharpoons$", "chemistry"),
        ({"pillar": "bio_gen", "template_id": "bio_taxonomy"}, "Escherichia coli IC50 = 12,4 nM", "biology"),
        ({"pillar": "bio_gen", "template_id": "gen_hgvs"}, "BRCA1 c.5266dupC (p.Gln1756Profs*74) rs1801133", "genetics"),
        ({"pillar": "med_synth", "template_id": "med_lab"}, "PAT-SYNTH-0001 L-Thyroxin 75 ug ICD-10 I10.00", "medicine"),
        ({"source": "fhswf/german_handwriting"}, "Terminvorschlag bis Freitag", "general_ocr"),
    ]
    for rec, gt, expected in samples:
        got = classify_record_discipline(rec, gt)
        assert got == expected, f"Expected {expected}, got {got} for {rec}"
    log("[PASS 2/10] All 7 scientific/medical disciplines + general_ocr classifier verified")

    # 3. Multi-dir dataset loader (`train.jsonl`, `eval.jsonl`, `manifest.jsonl`) + SHA-256 disjointness
    with tempfile.TemporaryDirectory(prefix="chandra2_sci_lora_test_") as td:
        td_p = Path(td)
        d1 = td_p / "hist_math_phys_ocr"
        d2 = td_p / "chem_bio_gen_med_ocr"
        for sub in (d1 / "vintage_latex" / "images", d1 / "hist_fraktur" / "images", d2 / "images"):
            sub.mkdir(parents=True, exist_ok=True)

        def _mk_img(path: Path, tag: bytes) -> str:
            payload = b"SYNTH_IMG_" + tag
            path.write_bytes(payload)
            return sha256_bytes(payload)

        tr1_rows, ev1_rows, mf_rows = [], [], []
        for i, dom in enumerate(("hist_math_en", "hist_physics_de", "engineering_de")):
            p_tr = d1 / "vintage_latex" / "images" / f"tr_{i}.jpg"
            p_ev = d1 / "vintage_latex" / "images" / f"ev_{i}.jpg"
            s_tr = _mk_img(p_tr, f"tr1_{i}".encode())
            s_ev = _mk_img(p_ev, f"ev1_{i}".encode())
            tr1_rows.append({"image": f"vintage_latex/images/tr_{i}.jpg", "domain": dom, "markdown_latex": f"Train {dom} $x_{i}=1$", "sha256": s_tr})
            ev1_rows.append({"image": f"vintage_latex/images/ev_{i}.jpg", "domain": dom, "markdown_latex": f"Eval {dom} $y_{i}=2$", "sha256": s_ev})
        # Deliberately inject 1 overlapping collision into train to verify quarantine!
        tr1_rows.append(dict(ev1_rows[0]))
        for i in range(6):
            p_f = d1 / "hist_fraktur" / "images" / f"fr_{i}.jpg"
            s_f = _mk_img(p_f, f"fr_{i}".encode())
            mf_rows.append({"image": f"hist_fraktur/images/fr_{i}.jpg", "text": f"German line number {i}", "source": "fhswf/german_handwriting", "sha256": s_f})
        # Unlabeled scan row must be skipped cleanly
        (d1 / "real_scans_manifest.jsonl").write_text(json.dumps({"image": "vintage_latex/images/tr_0.jpg", "source": "ia"}) + "\n", encoding="utf-8")
        (d1 / "vintage_latex" / "train.jsonl").write_text("\n".join(json.dumps(r) for r in tr1_rows) + "\n", encoding="utf-8")
        (d1 / "vintage_latex" / "eval.jsonl").write_text("\n".join(json.dumps(r) for r in ev1_rows) + "\n", encoding="utf-8")
        (d1 / "hist_fraktur" / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in mf_rows) + "\n", encoding="utf-8")

        tr2_rows, ev2_rows = [], []
        for i, (pil, tmpl, txt) in enumerate((
            ("chem", "chem_rxn", r"Reaction $A \rightleftharpoons B$"),
            ("bio_gen", "bio_assay", "Escherichia coli IC50 = 12 nM"),
            ("bio_gen", "gen_hgvs", "BRCA1 c.5266dupC rs1801133"),
            ("med_synth", "med_panel", "PAT-SYNTH-0001 L-Thyroxin 75 ug"),
        )):
            p_tr = d2 / "images" / f"tr2_{i}.jpg"
            p_ev = d2 / "images" / f"ev2_{i}.jpg"
            tr2_rows.append({"id": f"t{i}", "pillar": pil, "template_id": tmpl, "image": f"images/tr2_{i}.jpg", "markdown_latex": f"TR {txt}", "image_sha256": _mk_img(p_tr, f"tr2_{i}".encode()), "text_sha256": normalize_text_sha256(f"TR {txt}")})
            ev2_rows.append({"id": f"e{i}", "pillar": pil, "template_id": tmpl, "image": f"images/ev2_{i}.jpg", "markdown_latex": f"EV {txt}", "image_sha256": _mk_img(p_ev, f"ev2_{i}".encode()), "text_sha256": normalize_text_sha256(f"EV {txt}")})
        (d2 / "train.jsonl").write_text("\n".join(json.dumps(r) for r in tr2_rows) + "\n", encoding="utf-8")
        (d2 / "eval.jsonl").write_text("\n".join(json.dumps(r) for r in ev2_rows) + "\n", encoding="utf-8")

        tr_loaded, ev_loaded, st = load_datasets_from_dirs([d1, d2], eval_frac_for_manifests=0.20, seed=42)
        assert st["disjoint_verified"] is True
        assert st["quarantined_train_eval_collisions"] == 1
        assert st["post_filter_image_sha_overlap"] == 0 and st["post_filter_text_sha_overlap"] == 0
        assert st["skipped_unlabeled"] == 1
        assert set(DISCIPLINES_7).issubset(set(st["eval_by_discipline"].keys()))
        assert "general_ocr" in st["eval_by_discipline"]
    log("[PASS 3/10] --dataset-dirs loader, 7+1 discipline coverage & strict SHA-256 disjointness verified")

    # 4. General-OCR replay interleaving + forbidden benchmark exclusion
    mix = interleave_general_ocr_replay(
        [{"id": f"s{i}", "discipline": "physics"} for i in range(85)],
        [{"id": f"g{i}", "discipline": "general_ocr"} for i in range(10)],
        replay_frac=0.15,
        seed=7,
    )
    gen_cnt = sum(1 for r in mix if r["discipline"] == "general_ocr")
    assert 0.12 <= gen_cnt / float(len(mix)) <= 0.18
    blocked = False
    try:
        assert_repo_allowed_for_training("opendatalab/OmniDocBench")
    except ValueError:
        blocked = True
    assert blocked, "OmniDocBench must be blocked from training!"
    log("[PASS 4/10] General-OCR replay interleaving (15%) & eval-only benchmark guard verified")

    # 5. GPU auto-profile matrix (L4, A100-40, A100-80, G4-96) + cosine warmup LR
    p_l4 = probe_gpu_profile(24576)
    p_a100 = probe_gpu_profile(81920)
    p_g4 = probe_gpu_profile(98304)
    assert p_l4["grad_ckpt"] is True and p_l4["micro_bs"] == 1 and p_l4["grad_accum"] == 16
    assert p_a100["tier"] == "A100-80GB" and p_g4["tier"] == "G4-96GB" and p_g4["grad_ckpt"] is False
    lrs = [cosine_warmup_lr_factor(s, 100, warmup_frac=0.10) for s in (0, 9, 50, 99)]
    assert lrs[0] < lrs[1] and abs(lrs[1] - 1.0) < 1e-6 and lrs[2] > lrs[3] >= 0.05
    log("[PASS 5/10] Colab L4/A100/G4 auto-profiles & cosine warmup LR schedule verified")

    # 6. Zero-Init Residual LoRA (r=32, alpha=64, B=0) identity, Frobenius L2 & FP32 merge parity
    rng = np.random.default_rng(13)
    w0 = rng.normal(0.0, 0.05, size=(64, 48))
    x_in = rng.normal(0.0, 1.0, size=(5, 48))
    lora_np = ZeroInitLoRALinearNP(w0, rank=DEFAULT_LORA_RANK, alpha=DEFAULT_LORA_ALPHA, seed=13)
    assert float(np.max(np.abs(lora_np.forward(x_in, use_lora=True) - lora_np.forward(x_in, use_lora=False)))) == 0.0
    assert lora_np.frobenius_anchor() == 0.0
    lora_np.lora_b = rng.normal(0.0, 0.01, size=lora_np.lora_b.shape)
    y_lora = lora_np.forward(x_in, use_lora=True)
    y_merged = x_in @ lora_np.merged_weight().T
    merge_err = float(np.max(np.abs(y_lora - y_merged)))
    assert merge_err < 1e-12, f"LoRA merge mismatch: {merge_err}"
    assert lora_np.frobenius_anchor() > 0.0
    log(f"[PASS 6/10] Zero-Init LoRA r=32/alpha=64 step-0 identity (0.0) & FP64 merge parity ({merge_err:.2e}) verified")

    # 7. Anti-forgetting CE + Step-0 KL anchor finite-difference gradient check & critical-token weights
    zl = rng.normal(0.0, 0.7, size=(6, 17))
    zb = rng.normal(0.0, 0.7, size=(6, 17))
    tgts = np.array([1, 4, 2, 11, 0, 9], dtype=np.int64)
    w_crit = compute_critical_token_weights(["the", "$", "75", "ug", "|", "normal"], boost=1.5)
    assert w_crit[3] > w_crit[0] and abs(float(np.mean(w_crit)) - 1.0) < 1e-5
    _, _, _, grad_ana = ce_plus_kl_anchor_loss_and_grad_np(zl, zb, tgts, w_crit, lambda_kl=DEFAULT_KL_ANCHOR_LAMBDA)
    eps = 1e-6
    max_g_err = 0.0
    for r_i in range(zl.shape[0]):
        for c_i in range(zl.shape[1]):
            zp = zl.copy()
            zm = zl.copy()
            zp[r_i, c_i] += eps
            zm[r_i, c_i] -= eps
            lp = ce_plus_kl_anchor_loss_and_grad_np(zp, zb, tgts, w_crit, lambda_kl=DEFAULT_KL_ANCHOR_LAMBDA)[0]
            lm = ce_plus_kl_anchor_loss_and_grad_np(zm, zb, tgts, w_crit, lambda_kl=DEFAULT_KL_ANCHOR_LAMBDA)[0]
            num_g = (lp - lm) / (2.0 * eps)
            max_g_err = max(max_g_err, abs(num_g - grad_ana[r_i, c_i]))
    assert max_g_err < 1e-7, f"KL-anchor grad mismatch: {max_g_err}"
    log(f"[PASS 7/10] CE + Step-0 KL-anchor finite-diff grad ({max_g_err:.2e}) & critical-token boost verified")

    # 8. Strict 7-discipline + general_ocr export gate (PASS vs general forgetting vs ug/mg flip)
    base_ev = {
        "by_discipline": {
            **{d: {"n_eval": 10, "cer": 0.080, "latex_match": 0.85, "table_match": 0.84, "unit_safety": (1.0 if d == "medicine" else None)} for d in DISCIPLINES_7},
            "general_ocr": {"n_eval": 20, "cer": 0.025, "latex_match": None, "table_match": None, "unit_safety": None},
        },
        "science_mean_cer": 0.080,
        "science_mean_latex_match": 0.85,
        "science_mean_table_match": 0.84,
        "medicine_unit_safety": 1.0,
        "general_ocr_cer": 0.025,
    }
    good_ev = copy.deepcopy(base_ev)
    for d in DISCIPLINES_7:
        good_ev["by_discipline"][d]["cer"] = 0.052
    good_ev["science_mean_cer"] = 0.052
    good_ev["science_mean_latex_match"] = 0.91
    good_ev["science_mean_table_match"] = 0.90
    good_ev["general_ocr_cer"] = 0.026  # +0.001 <= 0.003 allowed
    g_pass = evaluate_specialist_export_gate(base_ev, good_ev)
    assert g_pass["allow_export"] is True and g_pass["verdict"] == "PASS_EXPORT_APPROVED"

    forgot_ev = copy.deepcopy(good_ev)
    forgot_ev["general_ocr_cer"] = 0.036  # +0.011 > 0.003 -> ABORT!
    g_forgot = evaluate_specialist_export_gate(base_ev, forgot_ev)
    assert g_forgot["allow_export"] is False and "general_ocr_cer_reg" in g_forgot["reason"]

    unit_bad_ev = copy.deepcopy(good_ev)
    unit_bad_ev["medicine_unit_safety"] = 0.92
    g_unit = evaluate_specialist_export_gate(base_ev, unit_bad_ev)
    assert g_unit["allow_export"] is False and "medicine_unit_safety" in g_unit["reason"]
    log("[PASS 8/10] Strict 7-discipline + general-OCR anti-forgetting & ug/mg export gate verified")

    # 9. Safetensors + PEFT bundle + vLLM launcher + sha256_manifest + strict finite JSON
    with tempfile.TemporaryDirectory(prefix="chandra2_sci_export_") as td:
        ex_dir = Path(td) / "chandra2-science-eng-med-lora"
        norm_sd = normalize_peft_lora_state_dict({
            "base_model.model.layers.0.self_attn.q_proj.lora_A.default.weight": lora_np.lora_a.astype(np.float32),
            "base_model.model.layers.0.self_attn.q_proj.lora_B.default.weight": lora_np.lora_b.astype(np.float32),
            "base_model.model.layers.0.self_attn.q_proj.base_layer.weight": np.zeros((2, 2), dtype=np.float32),
        })
        assert set(norm_sd.keys()) == {
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight",
            "base_model.model.layers.0.self_attn.q_proj.lora_B.weight",
        }
        st_path = write_safetensors_numpy(
            ex_dir / "adapter_model.safetensors",
            norm_sd,
            metadata={"rooflab_repo": REPO_URL},
        )
        hdr = read_safetensors_header(st_path)
        assert "base_model.model.layers.0.self_attn.q_proj.lora_A.weight" in hdr
        manifest = write_lora_deployment_bundle(
            ex_dir,
            base_model=DEFAULT_BASE_MODEL,
            lora_rank=DEFAULT_LORA_RANK,
            lora_alpha=DEFAULT_LORA_ALPHA,
            target_modules=DEFAULT_LORA_TARGETS,
            summary={"gate": g_pass, "nan_guard": float("nan")},
        )
        assert "adapter_model.safetensors" in manifest["files"]
        assert "vllm_launch_science_eng_med_lora.sh" in manifest["files"]
        pkg = package_artifact_tar(ex_dir, Path(td) / "bundle.tar.gz")
        assert pkg["size_mib"] >= 0.0 and len(pkg["sha256"]) == 64
        sum_raw = (ex_dir / "training_summary.json").read_text(encoding="utf-8")
        assert "NaN" not in sum_raw and "/home/" not in sum_raw
    log("[PASS 9/10] PEFT safetensors, vLLM --enable-lora bundle, sha256_manifest & finite JSON verified")

    # 10. Source hygiene check (pure ASCII, 0 em/en-dashes, 0 host paths, rooflab URL present)
    src_text = Path(__file__).read_text(encoding="utf-8")
    assert all(ord(c) < 128 for c in src_text), "Non-ASCII byte detected in source!"
    assert "\u2014" not in src_text and "\u2013" not in src_text, "Em/en-dash detected!"
    assert REPO_URL in src_text, "Missing rooflab repository URL header!"
    assert not re.search(r"/home/[A-Za-z0-9._-]+", src_text), "Hardcoded host path detected!"
    log(f"[PASS 10/10] Source hygiene (pure ASCII, 0 dashes, 0 host paths, rooflab header) verified | total={time.monotonic() - t0:.2f}s")
    log("=== CHANDRA-OCR-2 SCIENCE/ENG/MED SPECIALIST LORA ALL 10/10 SELF-TESTS PASSED ===")
    return 0


# ---------------------------------------------------------------------------
# 8. CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Chandra-OCR-2 Specialist Science, Engineering & Synthetic Medicine LoRA Trainer (rooflab)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--base-model", default=DEFAULT_BASE_MODEL, help="Base VLM model repo or local path")
    p.add_argument("--dataset-dirs", default="./datasets/hist_math_phys_ocr,./datasets/chem_bio_gen_med_ocr", help="Comma-separated dataset root dirs containing train.jsonl / eval.jsonl / manifest.jsonl")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for adapter & reports")
    p.add_argument("--out-tar", type=Path, default=DEFAULT_OUT_TAR, help="Output .tar.gz bundle path")
    p.add_argument("--lora-rank", type=int, default=DEFAULT_LORA_RANK, help="LoRA rank r")
    p.add_argument("--lora-alpha", type=float, default=DEFAULT_LORA_ALPHA, help="LoRA alpha")
    p.add_argument("--lora-dropout", type=float, default=DEFAULT_LORA_DROPOUT, help="LoRA dropout")
    p.add_argument("--lora-targets", default=",".join(DEFAULT_LORA_TARGETS), help="Comma-separated linear projection suffixes")
    p.add_argument("--include-vision-merger", action="store_true", help="Also adapt vision-to-language merger projections")
    p.add_argument("--lr", type=float, default=DEFAULT_LR, help="Peak AdamW learning rate")
    p.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Training epochs")
    p.add_argument("--grad-accum", type=int, default=0, help="Gradient accumulation steps (0 = auto by GPU VRAM)")
    p.add_argument("--max-seq-len", type=int, default=0, help="Max sequence length (0 = auto by GPU VRAM)")
    p.add_argument("--max-image-pixels", type=int, default=0, help="Max image pixels (0 = auto by GPU VRAM)")
    p.add_argument("--warmup-frac", type=float, default=DEFAULT_WARMUP_FRAC, help="Cosine LR warmup fraction")
    p.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY, help="AdamW weight decay")
    p.add_argument("--lambda-kl-anchor", type=float, default=DEFAULT_KL_ANCHOR_LAMBDA, help="Step-0 base-model KL-anchor weight")
    p.add_argument("--lambda-lora-l2", type=float, default=DEFAULT_LORA_L2_LAMBDA, help="Frobenius L2 LoRA anchor weight")
    p.add_argument("--critical-token-boost", type=float, default=DEFAULT_CRITICAL_TOKEN_BOOST, help="Loss weight multiplier on LaTeX/table/unit tokens")
    p.add_argument("--general-replay-frac", type=float, default=DEFAULT_GENERAL_REPLAY_FRAC, help="General-OCR replay fraction per epoch")
    p.add_argument("--stream-general-replay", action="store_true", help="Stream additional public general-OCR replay docs from Hugging Face")
    p.add_argument("--stream-timeout-s", type=float, default=45.0, help="Timeout for optional public replay streaming")
    p.add_argument("--manifest-eval-frac", type=float, default=0.20, help="Holdout eval fraction for unsplit manifest.jsonl sources")
    p.add_argument("--max-eval-per-discipline", type=int, default=12, help="Max holdout pages per discipline during epoch eval (0 = all)")
    p.add_argument("--eval-max-new-tokens", type=int, default=0, help="Max generation tokens during eval (0 = auto by GPU)")
    p.add_argument("--min-sci-cer-gain", type=float, default=DEFAULT_MIN_SCI_CER_GAIN, help="Min mean 7-discipline CER reduction for PASS_EXPORT_APPROVED")
    p.add_argument("--max-disc-cer-reg", type=float, default=DEFAULT_MAX_DISC_CER_REG, help="Max allowed CER regression on any single science/med discipline")
    p.add_argument("--max-general-cer-reg", type=float, default=DEFAULT_MAX_GENERAL_CER_REG, help="Max allowed CER regression on general_ocr holdout")
    p.add_argument("--max-metric-drop", type=float, default=DEFAULT_MAX_METRIC_DROP, help="Max allowed drop in LaTeX or Table match")
    p.add_argument("--min-unit-safety", type=float, default=DEFAULT_MIN_UNIT_SAFETY, help="Min clinical ug vs mg dosage disambiguation accuracy")
    p.add_argument("--max-wall-min", type=float, default=55.0, help="Wall-clock budget guard in minutes")
    p.add_argument("--cu-cap", type=float, default=20.0, help="Compute-unit budget cap")
    p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    p.add_argument("--dry-run", action="store_true", help="Audit --dataset-dirs, verify disjointness, and print GPU profiles (0 GPU)")
    p.add_argument("--self-test", action="store_true", help="Run 10-check pure-CPU offline self-test (0 GPU, 0 network)")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    enforce_no_core_dumps()
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()
    if args.dry_run:
        return run_dry_run(args)
    rc = run_training(args)
    flush_and_exit_if_stranded_threads(rc)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
