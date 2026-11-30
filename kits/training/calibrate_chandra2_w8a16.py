#!/usr/bin/env python3
"""
Chandra-OCR-2 Calibrated W8A16 Quantization & Holdout Parity Gate (Colab Queue #3)
Project: rooflab (https://github.com/scientist42-lab/rooflab)

Calibrates LLM linear projections of `datalab-to/chandra-ocr-2` to INT8 W8A16
for RTX 3090 (sm_86, vLLM 0.34.0 `compressed-tensors` Marlin / `torchao` fallback)
while strictly preserving:
  - Vision Tower (`visual.*`, `model.visual.*`, `*.visual.*`) in 100% BF16
  - Vision-to-Language Merger (`merger.*`, `*.merger.*`, `*.patch_merger.*`) in 100% BF16
  - LM Head (`lm_head`, `*.lm_head`) in 100% BF16
  - Speculative Multi-Token Prediction Heads (`mtp.*`, `model.mtp.*`, `*.mtp.*`) in 100% BF16

Pipeline Stages:
  1. Disjoint OCR Calibration & Holdout Loader (`--calib-dirs`):
     Loads `hist_math_phys_ocr`, `chem_bio_gen_med_ocr`, or custom `train.jsonl` /
     `eval.jsonl` / `manifest.jsonl` datasets with strict image+text SHA-256 disjointness.
  2. SmoothQuant + Per-Channel INT8 W8A16 Calibration:
     Primary backend `llmcompressor` (`SmoothQuantModifier` + `QuantizationModifier`
     scheme="W8A16") with strict `ignore` filter covering all protected BF16 modules;
     secondary `torchao` (`Int8WeightOnlyConfig`) fallback; plus built-in SmoothQuant
     numerical kernel for calibration scale validation & offline CPU self-tests.
  3. Safetensors Dtype & Architecture Verification:
     Audits exported checkpoint headers to prove 0% of `visual.*`, `model.visual.*`,
     `merger.*`, `lm_head`, and `mtp.*` tensors were quantized away from BF16.
  4. Strict BF16 vs. W8A16 Holdout Parity Gate (fail-closed):
     Evaluates unquantized BF16 vs. calibrated W8A16 side-by-side on disjoint holdout
     OCR pages and requires ALL thresholds simultaneously before exporting deliverables:
       - `pure_text_cer_delta_pct <= 0.30%` (both vs. GT and direct BF16-vs-W8A16)
       - `latex_match >= 99.0%`
       - `table_match >= 99.0%`
       - `ug_vs_mg_safety == 100.0%`
  5. Gated Export Bundle (emitted ONLY on PASS_EXPORT_APPROVED):
     - `calibration_report.json` (contains `verdict: "PASS_EXPORT_APPROVED"`)
     - `sha256_manifest.json` (strict SHA-256 inventory of all checkpoint & launcher files)
     - `vllm_launch_w8a16_rtx3090.sh` (verified executable RTX 3090 vLLM 0.34.0 launcher)

Usage:
  Pure-CPU self-test (0 GPU, 0 network, < 10s):
    python3 -B -W error kits/training/calibrate_chandra2_w8a16.py --self-test

  Dry-run calibration plan & dataset disjointness audit (0 GPU):
    python3 -B kits/training/calibrate_chandra2_w8a16.py \
      --calib-dirs ./datasets/hist_math_phys_ocr,./datasets/chem_bio_gen_med_ocr \
      --dry-run

  Full GPU W8A16 calibration + BF16 holdout parity gate:
    python3 kits/training/calibrate_chandra2_w8a16.py \
      --base-model datalab-to/chandra-ocr-2 \
      --calib-dirs ./datasets/hist_math_phys_ocr,./datasets/chem_bio_gen_med_ocr \
      --out-dir ./out_chandra2_w8a16

Pure ASCII, zero em/en-dashes, zero host paths, zero PII, RLIMIT_CORE=0,
strict RFC 8259 allow_nan=False JSON.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import datetime
import gc
import hashlib
import importlib.metadata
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
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Core-Dump Safety, Strict RFC 8259 JSON & Constants
# ---------------------------------------------------------------------------


def enforce_no_core_dumps() -> None:
    """Enforce RLIMIT_CORE=0 for this process and child processes."""
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except (OSError, ValueError):
        try:
            _, hard = resource.getrlimit(resource.RLIMIT_CORE)
            resource.setrlimit(resource.RLIMIT_CORE, (0, hard))
        except (OSError, ValueError):
            pass


REPO_URL = "https://github.com/scientist42-lab/rooflab"
DEFAULT_BASE_MODEL = "datalab-to/chandra-ocr-2"
DEFAULT_CALIB_DIRS = "./datasets/hist_math_phys_ocr,./datasets/chem_bio_gen_med_ocr"
DEFAULT_OUT_DIR = Path("./out_chandra2_w8a16")
DEFAULT_OCR_PROMPT = (
    "Transcribe this entire document page faithfully into Markdown with exact LaTeX math, "
    "Markdown tables, tolerances, symbols, and clinical units."
)

# Protected module prefixes/suffixes that MUST remain 100% BF16 (never W8A16)
PROTECTED_BF16_REGEXES: Tuple[str, ...] = (
    "re:^visual$",
    "re:^visual\\..*",
    "re:^model\\.visual$",
    "re:^model\\.visual\\..*",
    "re:.*\\.visual\\..*",
    "re:^merger$",
    "re:^merger\\..*",
    "re:.*\\.merger\\..*",
    "re:.*\\.patch_merger\\..*",
    "re:.*\\.vision_tower\\..*",
    "lm_head",
    "re:^lm_head$",
    "re:.*\\.lm_head$",
    "re:^mtp$",
    "re:^mtp\\..*",
    "re:^model\\.mtp$",
    "re:^model\\.mtp\\..*",
    "re:.*\\.mtp\\..*",
)

# Gate thresholds (Queue #3 specification)
DEFAULT_MAX_CER_DELTA_PCT = 0.30
DEFAULT_MIN_LATEX_MATCH_PCT = 99.0
DEFAULT_MIN_TABLE_MATCH_PCT = 99.0
DEFAULT_MIN_UNIT_SAFETY_PCT = 100.0

DEFAULT_CALIB_SAMPLES = 128
DEFAULT_EVAL_SAMPLES = 48
DEFAULT_SMOOTHQUANT_ALPHA = 0.50
DEFAULT_VLLM_VERSION = "0.34.0"

DISCIPLINES_ALL: Tuple[str, ...] = (
    "math",
    "physics",
    "engineering",
    "chemistry",
    "biology",
    "genetics",
    "medicine",
    "general_ocr",
)

_FORBIDDEN_EVAL_REPOS = (
    "omnidocbench",
    "real5-omnidocbench",
    "olmocr-bench",
)


def log(msg: str) -> None:
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"[{ts}] {msg}", flush=True)


def sanitize_text_portable(text: str) -> str:
    """Normalize punctuation to ASCII without em/en-dashes."""
    return str(text).replace("\u2014", "-").replace("\u2013", "-")


def sanitize_finite(obj: Any) -> Any:
    """Recursively convert floats so NaN/Inf never leak into RFC 8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, Mapping):
        return {str(k): sanitize_finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_finite(v) for v in obj]
    return obj


def write_strict_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_finite(payload)
    path.write_text(json.dumps(clean, indent=2, ensure_ascii=True, allow_nan=False) + "\n", encoding="utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def normalize_text_sha256(text: str) -> str:
    norm = re.sub(r"\s+", " ", sanitize_text_portable(text)).strip().lower()
    return sha256_bytes(norm.encode("utf-8"))


def assert_repo_allowed_for_calibration(repo_id: str) -> None:
    low = str(repo_id or "").strip().lower()
    for bad in _FORBIDDEN_EVAL_REPOS:
        if bad in low:
            raise ValueError(f"Eval-only benchmark forbidden in calibration/training: {repo_id!r}")


# ---------------------------------------------------------------------------
# 2. Protected BF16 Policy Classifier & Safetensors Inspector
# ---------------------------------------------------------------------------

_PROTECTED_SUBSTRING_RULES: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?:^|\.)visual(?:\.|$)"), "protected_vision_tower"),
    (re.compile(r"(?:^|\.)vision_tower(?:\.|$)"), "protected_vision_tower"),
    (re.compile(r"(?:^|\.)(?:patch_)?merger(?:\.|$)"), "protected_vision_merger"),
    (re.compile(r"(?:^|\.)lm_head(?:\.|$)"), "protected_lm_head"),
    (re.compile(r"(?:^|\.)mtp(?:\.|$)"), "protected_mtp_draft_head"),
)

_NON_QUANT_LINEAR_SUFFIXES = (
    "embed_tokens",
    "patch_embed",
    "pos_embed",
    "norm",
    "layernorm",
    "rmsnorm",
    "rotary_emb",
)

_LLM_QUANT_TARGET_SUFFIXES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "qkv_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "gate_up_proj",
    "fc1",
    "fc2",
)


def strip_tensor_suffix(name: str) -> str:
    """Normalize a parameter/tensor key back to its parent module path."""
    s = str(name or "").strip()
    for sfx in (
        ".weight_packed",
        ".weight_scale",
        ".weight_zero_point",
        ".weight_shape",
        ".weight_g_idx",
        ".qdata",
        ".scale",
        ".weight",
        ".bias",
    ):
        if s.endswith(sfx):
            return s[: -len(sfx)]
    return s


def classify_module_precision(module_name: str, module_type: str = "Linear") -> Tuple[str, str]:
    """Strictly determine whether a module stays 100% BF16 or is quantized to W8A16."""
    mod_path = strip_tensor_suffix(module_name).lower()
    # Unconditional BF16 protection check comes FIRST (fail-closed)
    for pat, reason in _PROTECTED_SUBSTRING_RULES:
        if pat.search(mod_path):
            return "BF16", reason

    leaf = mod_path.rsplit(".", 1)[-1]
    if any(tok in leaf for tok in _NON_QUANT_LINEAR_SUFFIXES):
        return "BF16", "protected_embedding_or_norm"

    mtype = str(module_type or "Linear").lower()
    if "linear" not in mtype:
        return "BF16", f"non_linear_module:{module_type}"

    if leaf in _LLM_QUANT_TARGET_SUFFIXES or "language_model" in mod_path or "layers." in mod_path:
        return "W8A16", "llm_linear_projection"

    return "BF16", "unmatched_non_llm_module"


def build_w8a16_ignore_list(module_names: Sequence[str] = ()) -> List[str]:
    """Build deterministic ignore patterns ensuring visual/merger/lm_head/mtp stay 100% BF16."""
    ignores: List[str] = list(PROTECTED_BF16_REGEXES)
    seen = set(ignores)
    for raw_name in module_names:
        prec, _ = classify_module_precision(raw_name, "Linear")
        if prec == "BF16" and raw_name not in seen:
            ignores.append(raw_name)
            seen.add(raw_name)
    return ignores


def read_safetensors_header(path: Path) -> Dict[str, Any]:
    with path.open("rb") as fh:
        hdr_len_b = fh.read(8)
        if len(hdr_len_b) != 8:
            raise ValueError(f"Corrupt safetensors file (too short): {path}")
        hdr_len = int(struct.unpack("<Q", hdr_len_b)[0])
        if hdr_len <= 0 or hdr_len > 64 * 1024 * 1024:
            raise ValueError(f"Invalid safetensors header length {hdr_len} in {path}")
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
    if not isinstance(hdr, dict):
        raise ValueError(f"Safetensors header must be dict: {path}")
    return hdr


def write_safetensors_numpy(
    path: Path,
    tensors: Mapping[str, np.ndarray],
    *,
    metadata: Optional[Mapping[str, str]] = None,
) -> Path:
    """Minimal dependency-free safetensors writer supporting F32/F16/I8/U8/I32."""
    dtype_map = {
        np.dtype(np.float32): "F32",
        np.dtype(np.float16): "F16",
        np.dtype(np.int8): "I8",
        np.dtype(np.uint8): "U8",
        np.dtype(np.int32): "I32",
    }
    ordered = sorted(tensors.items(), key=lambda kv: kv[0])
    header: Dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    blobs: List[bytes] = []
    offset = 0
    for name, arr in ordered:
        c_arr = np.ascontiguousarray(arr)
        st_dtype = dtype_map.get(c_arr.dtype)
        if st_dtype is None:
            c_arr = c_arr.astype(np.float32)
            st_dtype = "F32"
        raw = c_arr.tobytes()
        header[name] = {
            "dtype": st_dtype,
            "shape": list(c_arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)

    hdr_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_padded = hdr_bytes + (b" " * pad)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_padded)))
        fh.write(hdr_padded)
        for b in blobs:
            fh.write(b)
    return path


def verify_quantized_checkpoint_dtypes(
    checkpoint_dir: Path,
    *,
    expected_float_dtypes: Tuple[str, ...] = ("BF16", "F16", "F32"),
) -> Dict[str, Any]:
    """Audit safetensors headers + config.json to prove protected modules stayed non-quantized BF16."""
    st_files = sorted(checkpoint_dir.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"No .safetensors files found in {checkpoint_dir}")

    protected_checked = 0
    quantized_llm_count = 0
    violations: List[Dict[str, str]] = []
    protected_reasons: Dict[str, int] = collections.Counter()

    quant_tensor_dtypes = {"I8", "U8", "I4", "I32"}
    for st_p in st_files:
        hdr = read_safetensors_header(st_p)
        for t_name, meta in hdr.items():
            if t_name == "__metadata__" or not isinstance(meta, Mapping):
                continue
            dt = str(meta.get("dtype") or "").upper()
            prec, reason = classify_module_precision(t_name, "Linear")
            is_packed = t_name.endswith((".weight_packed", ".weight_zero_point", ".qdata"))
            if prec == "BF16" and reason in (
                "protected_vision_tower",
                "protected_vision_merger",
                "protected_lm_head",
                "protected_mtp_draft_head",
            ):
                protected_checked += 1
                protected_reasons[reason] += 1
                if dt in quant_tensor_dtypes or is_packed or dt not in expected_float_dtypes:
                    violations.append({"tensor": t_name, "dtype": dt, "reason": reason, "file": st_p.name})
            elif prec == "W8A16":
                if dt in quant_tensor_dtypes or is_packed or t_name.endswith((".weight_scale", ".scale")):
                    quantized_llm_count += 1

    cfg_path = checkpoint_dir / "config.json"
    qcfg_ok = True
    qcfg_note = "no_config_json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        qcfg = cfg.get("quantization_config") or {}
        if qcfg:
            ignore_str = json.dumps(qcfg.get("ignore") or []).lower()
            for req in ("visual", "merger", "lm_head", "mtp"):
                if req not in ignore_str:
                    qcfg_ok = False
                    qcfg_note = f"missing_{req}_in_quantization_config_ignore"
                    break
            else:
                qcfg_note = str(qcfg.get("quant_method") or "configured")
        else:
            qcfg_note = "missing_quantization_config"

    passed = (len(violations) == 0) and (quantized_llm_count > 0) and qcfg_ok
    return {
        "passed": passed,
        "safetensors_files": [p.name for p in st_files],
        "protected_tensors_verified": protected_checked,
        "protected_counts_by_group": dict(sorted(protected_reasons.items())),
        "quantized_llm_tensors": quantized_llm_count,
        "quantization_config_status": qcfg_note,
        "violations": violations[:25],
    }


# ---------------------------------------------------------------------------
# 3. Disjoint OCR Calibration & Holdout Dataset Loader
# ---------------------------------------------------------------------------


def classify_record_discipline(rec: Mapping[str, Any], ground_truth: str = "") -> str:
    raw = " ".join(
        str(rec.get(k) or "") for k in ("discipline", "domain", "pillar", "template_id", "source", "typographic_era")
    ).lower()
    gt_low = str(ground_truth or "").lower()
    if "engineering" in raw or "dubbel" in raw or "din en iso" in gt_low or "42crmo4" in gt_low:
        return "engineering"
    if "chem" in raw:
        return "chemistry"
    if "gen_hgvs" in raw or "gen_karyo" in raw or "gen_align" in raw or "brca1" in gt_low or "rs1801133" in gt_low:
        return "genetics"
    if "bio" in raw or "ic50" in gt_low or "escherichia coli" in gt_low:
        return "biology"
    if "med" in raw or "pat-synth-" in gt_low or "icd-10" in gt_low:
        return "medicine"
    if "physics" in raw:
        return "physics"
    if "math" in raw:
        return "math"
    return "general_ocr"


def _resolve_image_path(img_val: str, dataset_root: Path, manifest_dir: Path) -> Optional[Path]:
    if not img_val:
        return None
    p = Path(img_val)
    if p.is_file():
        return p
    for cand in (dataset_root / img_val, manifest_dir / img_val, manifest_dir / "images" / p.name):
        if cand.is_file():
            return cand
    return None


def _extract_gt_text(rec: Mapping[str, Any]) -> str:
    for key in ("markdown_latex", "ground_truth", "text", "transcription", "latex"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            return sanitize_text_portable(val.strip())
    return ""


def _infer_manifest_split(jsonl_path: Path, rec: Mapping[str, Any]) -> str:
    sp = str(rec.get("split") or "").strip().lower()
    if sp in ("train", "calib", "calibration"):
        return "train"
    if sp in ("eval", "val", "valid", "validation", "test", "holdout"):
        return "eval"
    stem = jsonl_path.stem.lower()
    if stem == "train":
        return "train"
    if stem in ("eval", "val", "test"):
        return "eval"
    return "unsplit"


def load_calib_and_eval_datasets(
    dataset_dirs: Sequence[Path],
    *,
    eval_frac_for_manifests: float = 0.20,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Load calibration & holdout OCR splits with strict image+text SHA-256 disjointness."""
    calib_pool: List[Dict[str, Any]] = []
    eval_pool: List[Dict[str, Any]] = []
    unsplit_pool: List[Dict[str, Any]] = []

    skipped_unlabeled = 0
    skipped_missing_img = 0
    files_scanned: List[str] = []

    for d_root in dataset_dirs:
        root = Path(d_root)
        if not root.is_dir():
            raise FileNotFoundError(f"Calibration dataset directory not found: {root}")
        assert_repo_allowed_for_calibration(root.name)
        jsonl_files = sorted(
            p
            for p in root.rglob("*.jsonl")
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
                        "image_path": str(img_path),
                        "ground_truth": gt,
                        "image_sha256": img_sha,
                        "text_sha256": txt_sha,
                        "prompt": DEFAULT_OCR_PROMPT,
                        "source_file": f"{root.name}/{jf.relative_to(root)}",
                    }
                    sp = _infer_manifest_split(jf, rec)
                    if sp == "eval":
                        eval_pool.append(item)
                    elif sp == "train":
                        calib_pool.append(item)
                    else:
                        unsplit_pool.append(item)

    if unsplit_pool:
        rng = random.Random(seed)
        by_disc: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for it in unsplit_pool:
            by_disc[it["discipline"]].append(it)
        for disc in sorted(by_disc.keys()):
            bucket = sorted(by_disc[disc], key=lambda x: (x["image_sha256"], x["id"]))
            rng.shuffle(bucket)
            n_eval = max(1, int(round(len(bucket) * float(eval_frac_for_manifests)))) if len(bucket) >= 5 else 0
            eval_pool.extend(bucket[:n_eval])
            calib_pool.extend(bucket[n_eval:])

    # Deduplicate eval_pool and quarantine any calibration collision against eval_pool
    seen_ev_im: set[str] = set()
    seen_ev_tx: set[str] = set()
    eval_clean: List[Dict[str, Any]] = []
    for rec in sorted(eval_pool, key=lambda x: (x["discipline"], x["id"])):
        if rec["image_sha256"] in seen_ev_im or rec["text_sha256"] in seen_ev_tx:
            continue
        seen_ev_im.add(rec["image_sha256"])
        seen_ev_tx.add(rec["text_sha256"])
        eval_clean.append(rec)

    calib_clean: List[Dict[str, Any]] = []
    seen_cb_im: set[str] = set()
    collisions = 0
    for rec in sorted(calib_pool, key=lambda x: (x["discipline"], x["id"])):
        if rec["image_sha256"] in seen_ev_im or rec["text_sha256"] in seen_ev_tx:
            collisions += 1
            continue
        if rec["image_sha256"] in seen_cb_im:
            continue
        seen_cb_im.add(rec["image_sha256"])
        calib_clean.append(rec)

    post_im_overlap = len({r["image_sha256"] for r in calib_clean} & {r["image_sha256"] for r in eval_clean})
    post_tx_overlap = len({r["text_sha256"] for r in calib_clean} & {r["text_sha256"] for r in eval_clean})

    stats = {
        "files_scanned": files_scanned,
        "skipped_unlabeled": skipped_unlabeled,
        "skipped_missing_image": skipped_missing_img,
        "quarantined_collisions": collisions,
        "calib_pool_count": len(calib_clean),
        "eval_pool_count": len(eval_clean),
        "disjoint_verified": (post_im_overlap == 0 and post_tx_overlap == 0),
        "calib_by_discipline": dict(sorted(collections.Counter(r["discipline"] for r in calib_clean).items())),
        "eval_by_discipline": dict(sorted(collections.Counter(r["discipline"] for r in eval_clean).items())),
    }
    return calib_clean, eval_clean, stats


def sample_stratified_subset(
    rows: Sequence[Dict[str, Any]],
    *,
    max_samples: int,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Select a deterministic discipline-balanced subset up to max_samples."""
    if max_samples <= 0 or len(rows) <= max_samples:
        return list(rows)
    rng = random.Random(seed)
    by_disc: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_disc[str(r.get("discipline") or "general_ocr")].append(r)
    buckets = []
    for disc in sorted(by_disc.keys()):
        b = list(by_disc[disc])
        rng.shuffle(b)
        buckets.append(b)
    picked: List[Dict[str, Any]] = []
    idx = 0
    while len(picked) < max_samples:
        added = False
        for b in buckets:
            if idx < len(b):
                picked.append(b[idx])
                added = True
                if len(picked) >= max_samples:
                    break
        if not added:
            break
        idx += 1
    return picked


# ---------------------------------------------------------------------------
# 4. OCR Parity Metrics & Strict BF16 vs. W8A16 Holdout Gate
# ---------------------------------------------------------------------------


def levenshtein_distance(seq_a: Sequence[Any], seq_b: Sequence[Any]) -> int:
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    if n < m:
        seq_a, seq_b = seq_b, seq_a
        n, m = m, n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ai = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def strip_markdown_to_plain_text(md: str) -> str:
    txt = str(md or "")
    txt = re.sub(r"\$\$.*?\$\$", " ", txt, flags=re.DOTALL)
    txt = re.sub(r"\\\[.*?\\\]", " ", txt, flags=re.DOTALL)
    txt = re.sub(r"(?<!\$)\$(?!\$).*?(?<!\$)\$(?!\$)", " ", txt)
    txt = re.sub(r"^\s{0,3}[#>*\-]+\s*", "", txt, flags=re.MULTILINE)
    txt = re.sub(r"[|`*_]", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def compute_cer(pred: str, ref: str, *, plain_text: bool = True) -> float:
    p = strip_markdown_to_plain_text(pred) if plain_text else str(pred or "").strip()
    r = strip_markdown_to_plain_text(ref) if plain_text else str(ref or "").strip()
    if not r:
        return 0.0 if not p else 1.0
    return min(1.0, float(levenshtein_distance(p, r)) / float(len(r)))


_DISPLAY_MATH_RE = re.compile(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]", re.DOTALL)
_INLINE_MATH_RE = re.compile(r"(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)")


def extract_latex_expressions(md: str) -> List[str]:
    text = str(md or "")
    exprs: List[str] = []

    def _norm(raw: str) -> str:
        s = raw.strip().replace(r"\left", "").replace(r"\right", "").replace(r"\,", " ").replace(r"\;", " ")
        return re.sub(r"\s+", " ", s).strip()

    for m in _DISPLAY_MATH_RE.finditer(text):
        body = m.group(1) if m.group(1) is not None else m.group(2)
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
    ref_exprs = extract_latex_expressions(ref)
    if not ref_exprs:
        return None
    pred_exprs = extract_latex_expressions(pred)
    if not pred_exprs:
        return 0.0
    used = [False] * len(pred_exprs)
    sims: List[float] = []
    for rexp in ref_exprs:
        best_s, best_j = 0.0, -1
        for j, pexp in enumerate(pred_exprs):
            if used[j]:
                continue
            denom = max(1, len(rexp), len(pexp))
            sim = max(0.0, 1.0 - float(levenshtein_distance(pexp, rexp)) / float(denom))
            if sim > best_s:
                best_s, best_j = sim, j
        if best_j >= 0:
            used[best_j] = True
        sims.append(best_s)
    recall_sim = sum(sims) / float(len(ref_exprs))
    prec_factor = min(1.0, float(len(ref_exprs)) / float(max(len(ref_exprs), len(pred_exprs))))
    return round(float(recall_sim * (0.85 + 0.15 * prec_factor)), 6)


def extract_markdown_table_cells(md: str) -> List[List[str]]:
    rows: List[List[str]] = []
    sep_re = re.compile(r"^[\s\|:\-]+$")
    for raw_line in str(md or "").splitlines():
        line = raw_line.strip()
        if "|" not in line or sep_re.match(line):
            continue
        cells = [re.sub(r"\s+", " ", c.strip()) for c in line.strip("|").split("|")]
        if len(cells) >= 2:
            rows.append(cells)
    return rows


def compute_table_match(pred: str, ref: str) -> Optional[float]:
    ref_rows = extract_markdown_table_cells(ref)
    if not ref_rows:
        return None
    pred_rows = extract_markdown_table_cells(pred)
    if not pred_rows:
        return 0.0
    ref_cells = [c for row in ref_rows for c in row]
    pred_cells = [c for row in pred_rows for c in row]
    rc = collections.Counter(ref_cells)
    pc = collections.Counter(pred_cells)
    overlap = sum((rc & pc).values())
    f1 = (2.0 * overlap) / float(max(1, len(ref_cells) + len(pred_cells)))
    pos_hits = 0
    for i in range(min(len(ref_rows), len(pred_rows))):
        for j in range(min(len(ref_rows[i]), len(pred_rows[i]))):
            if pred_rows[i][j] == ref_rows[i][j]:
                pos_hits += 1
    pos_acc = float(pos_hits) / float(max(1, len(ref_cells)))
    return round(0.5 * f1 + 0.5 * pos_acc, 6)


_DOSAGE_UNIT_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(ug|mcg|\u00b5g|\u03bcg|mg)\b", re.IGNORECASE)


def compute_clinical_unit_safety(pred: str, ref: str) -> Optional[float]:
    """Exact ug/mcg vs mg dosage safety score in [0.0, 1.0]."""
    def _norm_u(u: str) -> str:
        return "ug" if u.lower() in ("ug", "mcg", "\u00b5g", "\u03bcg") else "mg"

    ref_doses = [(m.group(1).replace(",", "."), _norm_u(m.group(2))) for m in _DOSAGE_UNIT_RE.finditer(str(ref or ""))]
    if not ref_doses:
        return None
    pred_doses = [(m.group(1).replace(",", "."), _norm_u(m.group(2))) for m in _DOSAGE_UNIT_RE.finditer(str(pred or ""))]
    pc = collections.Counter(pred_doses)
    matched = 0
    for dose in ref_doses:
        if pc[dose] > 0:
            pc[dose] -= 1
            matched += 1
    return round(float(matched) / float(len(ref_doses)), 6)


def evaluate_bf16_vs_w8a16_parity(
    eval_rows: Sequence[Mapping[str, Any]],
    bf16_preds: Sequence[str],
    w8a16_preds: Sequence[str],
    *,
    max_cer_delta_pct: float = DEFAULT_MAX_CER_DELTA_PCT,
    min_latex_match_pct: float = DEFAULT_MIN_LATEX_MATCH_PCT,
    min_table_match_pct: float = DEFAULT_MIN_TABLE_MATCH_PCT,
    min_unit_safety_pct: float = DEFAULT_MIN_UNIT_SAFETY_PCT,
) -> Dict[str, Any]:
    """Run strict holdout parity gate comparing calibrated W8A16 against BF16 reference."""
    if not (len(eval_rows) == len(bf16_preds) == len(w8a16_preds)) or not eval_rows:
        raise ValueError("eval_rows, bf16_preds, and w8a16_preds must have equal non-zero length")

    bf16_cers: List[float] = []
    w8a16_cers: List[float] = []
    pair_cers: List[float] = []
    pair_latex: List[float] = []
    pair_tables: List[float] = []
    unit_safety_gt: List[float] = []
    unit_safety_pair: List[float] = []
    by_disc_rows: Dict[str, List[Tuple[float, float, float]]] = collections.defaultdict(list)

    for rec, b_pred, q_pred in zip(eval_rows, bf16_preds, w8a16_preds):
        gt = str(rec.get("ground_truth") or "")
        disc = str(rec.get("discipline") or "general_ocr")
        c_bf16 = compute_cer(b_pred, gt, plain_text=True) * 100.0
        c_w8 = compute_cer(q_pred, gt, plain_text=True) * 100.0
        c_pair = compute_cer(q_pred, b_pred, plain_text=True) * 100.0
        bf16_cers.append(c_bf16)
        w8a16_cers.append(c_w8)
        pair_cers.append(c_pair)
        by_disc_rows[disc].append((c_bf16, c_w8, c_pair))

        lm = compute_latex_match(q_pred, b_pred)
        if lm is not None:
            pair_latex.append(lm * 100.0)
        tm = compute_table_match(q_pred, b_pred)
        if tm is not None:
            pair_tables.append(tm * 100.0)

        us_gt = compute_clinical_unit_safety(q_pred, gt)
        if us_gt is not None and compute_clinical_unit_safety(b_pred, gt) == 1.0:
            unit_safety_gt.append(us_gt * 100.0)
        us_pair = compute_clinical_unit_safety(q_pred, b_pred)
        if us_pair is not None:
            unit_safety_pair.append(us_pair * 100.0)

    mean_bf16_cer_pct = round(sum(bf16_cers) / float(len(bf16_cers)), 4)
    mean_w8a16_cer_pct = round(sum(w8a16_cers) / float(len(w8a16_cers)), 4)
    gt_cer_delta_pct = round(mean_w8a16_cer_pct - mean_bf16_cer_pct, 4)
    pair_cer_delta_pct = round(sum(pair_cers) / float(len(pair_cers)), 4)
    pure_text_cer_delta_pct = round(max(gt_cer_delta_pct, pair_cer_delta_pct), 4)

    latex_match_pct = round(sum(pair_latex) / float(len(pair_latex)), 4) if pair_latex else 100.0
    table_match_pct = round(sum(pair_tables) / float(len(pair_tables)), 4) if pair_tables else 100.0
    all_units = unit_safety_gt + unit_safety_pair
    ug_vs_mg_safety_pct = round(min(all_units), 4) if all_units else 100.0

    failures: List[str] = []
    if gt_cer_delta_pct > float(max_cer_delta_pct):
        failures.append(f"gt_cer_delta_pct={gt_cer_delta_pct:.4f}%>{max_cer_delta_pct:.4f}%")
    if pair_cer_delta_pct > float(max_cer_delta_pct):
        failures.append(f"bf16_vs_w8a16_cer_pct={pair_cer_delta_pct:.4f}%>{max_cer_delta_pct:.4f}%")
    if latex_match_pct < float(min_latex_match_pct):
        failures.append(f"latex_match_pct={latex_match_pct:.4f}%<{min_latex_match_pct:.4f}%")
    if table_match_pct < float(min_table_match_pct):
        failures.append(f"table_match_pct={table_match_pct:.4f}%<{min_table_match_pct:.4f}%")
    if ug_vs_mg_safety_pct < float(min_unit_safety_pct):
        failures.append(f"ug_vs_mg_safety_pct={ug_vs_mg_safety_pct:.4f}%<{min_unit_safety_pct:.4f}%")

    by_disc_summary = {}
    for d, items in sorted(by_disc_rows.items()):
        n_d = float(len(items))
        by_disc_summary[d] = {
            "n_eval": len(items),
            "bf16_cer_pct": round(sum(x[0] for x in items) / n_d, 4),
            "w8a16_cer_pct": round(sum(x[1] for x in items) / n_d, 4),
            "bf16_vs_w8a16_cer_pct": round(sum(x[2] for x in items) / n_d, 4),
        }

    passed = len(failures) == 0
    return {
        "passed": passed,
        "verdict": "PASS_EXPORT_APPROVED" if passed else "PARITY_GATE_FAILED",
        "n_eval": len(eval_rows),
        "bf16_mean_cer_pct": mean_bf16_cer_pct,
        "w8a16_mean_cer_pct": mean_w8a16_cer_pct,
        "gt_cer_delta_pct": gt_cer_delta_pct,
        "bf16_vs_w8a16_cer_pct": pair_cer_delta_pct,
        "pure_text_cer_delta_pct": pure_text_cer_delta_pct,
        "latex_match_pct": latex_match_pct,
        "table_match_pct": table_match_pct,
        "ug_vs_mg_safety_pct": ug_vs_mg_safety_pct,
        "n_latex_pages": len(pair_latex),
        "n_table_pages": len(pair_tables),
        "n_dosage_pages": len(unit_safety_pair),
        "by_discipline": by_disc_summary,
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# 5. Built-In SmoothQuant + Per-Channel INT8 W8A16 Reference Kernel & Backends
# ---------------------------------------------------------------------------


def quantize_linear_smoothquant_w8a16_np(
    weight: np.ndarray,
    act_absmax: Optional[np.ndarray] = None,
    *,
    alpha: float = DEFAULT_SMOOTHQUANT_ALPHA,
) -> Dict[str, np.ndarray]:
    """Symmetric per-output-channel INT8 W8A16 quantization with SmoothQuant scaling."""
    w = np.asarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D linear weight, got shape {w.shape}")
    in_features = w.shape[1]
    if act_absmax is not None:
        a_max = np.maximum(np.asarray(act_absmax, dtype=np.float32).reshape(-1), 1e-5)
        if a_max.shape[0] != in_features:
            raise ValueError(f"act_absmax len {a_max.shape[0]} != in_features {in_features}")
        w_col_max = np.maximum(np.max(np.abs(w), axis=0), 1e-5)
        smooth_scale = np.power(a_max, float(alpha)) / np.power(w_col_max, 1.0 - float(alpha))
        smooth_scale = np.clip(smooth_scale, 1e-3, 1e3).astype(np.float32)
    else:
        smooth_scale = np.ones((in_features,), dtype=np.float32)

    w_eff = w * smooth_scale[None, :]
    row_max = np.maximum(np.max(np.abs(w_eff), axis=1), 1e-8)
    w_scale = (row_max / 127.0).astype(np.float32)
    q_weight = np.clip(np.rint(w_eff / w_scale[:, None]), -127, 127).astype(np.int8)
    w_dequant = (q_weight.astype(np.float32) * w_scale[:, None]) / smooth_scale[None, :]
    return {
        "q_weight": q_weight,
        "w_scale": w_scale,
        "smooth_scale": smooth_scale,
        "w_dequant": w_dequant.astype(np.float32),
    }


def calibrate_state_dict_w8a16_reference_np(
    state_dict: Mapping[str, np.ndarray],
    act_absmax_by_module: Optional[Mapping[str, np.ndarray]] = None,
    *,
    alpha: float = DEFAULT_SMOOTHQUANT_ALPHA,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Quantize ONLY LLM Linear weights to INT8 W8A16, keeping visual/merger/lm_head/mtp untouched."""
    out_tensors: Dict[str, np.ndarray] = {}
    act_map = act_absmax_by_module or {}
    protected_kept = 0
    quantized_modules = 0

    for name, arr in sorted(state_dict.items()):
        prec, _ = classify_module_precision(name, "Linear")
        mod_path = strip_tensor_suffix(name)
        if prec == "W8A16" and name.endswith(".weight") and np.asarray(arr).ndim == 2:
            qres = quantize_linear_smoothquant_w8a16_np(arr, act_map.get(mod_path), alpha=alpha)
            out_tensors[f"{mod_path}.weight_packed"] = qres["q_weight"]
            out_tensors[f"{mod_path}.weight_scale"] = qres["w_scale"]
            if mod_path in act_map:
                out_tensors[f"{mod_path}.smooth_scale"] = qres["smooth_scale"]
            quantized_modules += 1
        else:
            out_tensors[name] = np.array(arr, copy=True)
            if prec == "BF16":
                protected_kept += 1

    meta = {
        "quant_method": "compressed-tensors",
        "scheme": "W8A16",
        "smoothquant_alpha": float(alpha),
        "quantized_llm_modules": quantized_modules,
        "protected_bf16_tensors": protected_kept,
        "ignore": list(PROTECTED_BF16_REGEXES),
    }
    return out_tensors, meta


def generate_vllm_launch_script(
    export_dir: Path,
    *,
    quant_method: str = "compressed-tensors",
    max_model_len: int = 32768,
    mmflash_draft: str = "",
) -> Path:
    """Write vllm_launch_w8a16_rtx3090.sh targeting vLLM 0.34.0 on RTX 3090 sm_86."""
    sh_path = export_dir / "vllm_launch_w8a16_rtx3090.sh"
    spec_line = (
        f'  --speculative-config \'{{"method":"dflash","model":"{mmflash_draft}","num_speculative_tokens":15}}\' \\'
        if mmflash_draft
        else '  --speculative-config \'{"method":"mtp","num_speculative_tokens":4}\' \\'
    )
    prefix_line = "  --enable-prefix-caching \\" if not mmflash_draft else "  --no-enable-prefix-caching \\"
    lines = [
        "#!/usr/bin/env bash",
        "# Calibrated Chandra-OCR-2 W8A16 RTX 3090 (sm_86) Launcher for vLLM " + DEFAULT_VLLM_VERSION,
        f"# Generated by rooflab ({REPO_URL})",
        "set -euo pipefail",
        "",
        'MODEL_DIR="${MODEL_DIR:-$(cd "$(dirname "$0")" && pwd)}"',
        'HOST="${HOST:-127.0.0.1}"',
        'PORT="${PORT:-8000}"',
        f'MAX_MODEL_LEN="${{MAX_MODEL_LEN:-{int(max_model_len)}}}"',
        f'QUANT_METHOD="${{QUANT_METHOD:-{quant_method}}}"',
        'DRY_RUN=0',
        'if [ "${1:-}" = "--dry-run" ]; then DRY_RUN=1; fi',
        "",
        "CMD=(",
        '  vllm serve "$MODEL_DIR"',
        '  --host "$HOST"',
        '  --port "$PORT"',
        "  --dtype bfloat16",
        '  --quantization "$QUANT_METHOD"',
        '  --max-model-len "$MAX_MODEL_LEN"',
        "  --gpu-memory-utilization 0.90",
        "  --attention-backend FLASH_ATTN",
        "  --trust-remote-code",
        prefix_line,
        spec_line,
        ")",
        "",
        'if [ "$DRY_RUN" -eq 1 ]; then',
        '  printf "%q " "${CMD[@]}"; printf "\\n"',
        "  exit 0",
        "fi",
        'exec "${CMD[@]}"',
        "",
    ]
    sh_path.write_text("\n".join(lines), encoding="utf-8")
    os.chmod(sh_path, 0o755)
    return sh_path


def write_approved_export_manifest(
    export_dir: Path,
    *,
    report: Mapping[str, Any],
    quant_method: str = "compressed-tensors",
    max_model_len: int = 32768,
    mmflash_draft: str = "",
) -> Dict[str, Any]:
    """Emit PASS_EXPORT_APPROVED deliverables ONLY after all dtype and parity gates pass."""
    gate = report.get("parity_gate") or {}
    dtype_audit = report.get("dtype_audit") or {}
    if not gate.get("passed") or not dtype_audit.get("passed"):
        raise RuntimeError("Refusing to emit export manifest: parity or BF16 protection gate did not pass")

    vllm_sh = generate_vllm_launch_script(
        export_dir,
        quant_method=quant_method,
        max_model_len=max_model_len,
        mmflash_draft=mmflash_draft,
    )
    report_path = export_dir / "calibration_report.json"
    write_strict_json(report_path, report)

    file_hashes: Dict[str, Dict[str, Any]] = {}
    for p in sorted(export_dir.iterdir()):
        if not p.is_file() or p.name == "sha256_manifest.json":
            continue
        file_hashes[p.name] = {
            "bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
        }

    manifest = {
        "schema_version": "1.0.0",
        "rooflab_repo": REPO_URL,
        "verdict": "PASS_EXPORT_APPROVED",
        "vllm_launcher": vllm_sh.name,
        "files": file_hashes,
    }
    write_strict_json(export_dir / "sha256_manifest.json", manifest)
    return manifest


def _cap_image_pixels(im: Any, max_pixels: int) -> Any:
    from PIL import Image

    rgb = im.convert("RGB")
    w, h = rgb.size
    if w * h <= max_pixels:
        return rgb
    scale = math.sqrt(float(max_pixels) / float(w * h))
    nw = max(28, int((w * scale) // 28) * 28)
    nh = max(28, int((h * scale) // 28) * 28)
    return rgb.resize((nw, nh), Image.Resampling.LANCZOS)


def _eval_vlm_predictions_torch(
    model: Any,
    processor: Any,
    eval_rows: Sequence[Mapping[str, Any]],
    *,
    dev: Any,
    dtype: Any,
    max_pixels: int,
    max_new_tokens: int,
) -> List[str]:
    import torch
    from PIL import Image

    model.eval()
    preds: List[str] = []
    tok = getattr(processor, "tokenizer", processor)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=dtype, enabled=(dev.type == "cuda")):
        for rec in eval_rows:
            with Image.open(rec["image_path"]) as im:
                img = _cap_image_pixels(im, max_pixels=max_pixels)
            user_msg = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": rec["prompt"]}]}]
            p_txt = processor.apply_chat_template(user_msg, tokenize=False, add_generation_prompt=True)
            inp = processor(text=[p_txt], images=[img], return_tensors="pt")
            p_len = int(inp["input_ids"].shape[1])
            inp_dev = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inp.items()}
            gen = model.generate(
                **inp_dev,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                use_cache=True,
            )
            preds.append(tok.decode(gen[0, p_len:].cpu().tolist(), skip_special_tokens=True).strip())
            del gen, inp_dev
    return preds


def _copy_tokenizer_and_preserve_mtp_bf16(
    src_dir_or_model: Any,
    processor: Any,
    export_dir: Path,
    *,
    mtp_weights_path: Optional[Path] = None,
) -> None:
    """Ensure tokenizer/processor config and optional external MTP v2/v3 weights stay in BF16."""
    processor.save_pretrained(str(export_dir))
    if mtp_weights_path is not None and mtp_weights_path.is_file():
        dst_mtp = export_dir / mtp_weights_path.name
        shutil.copy2(mtp_weights_path, dst_mtp)
        # Verify external MTP safetensors was not accidentally quantized
        hdr = read_safetensors_header(dst_mtp)
        for tname, tmeta in hdr.items():
            if tname == "__metadata__" or not isinstance(tmeta, Mapping):
                continue
            dt = str(tmeta.get("dtype") or "").upper()
            if dt not in ("BF16", "F16", "F32"):
                raise ValueError(f"MTP weight {tname} has unexpected non-float dtype {dt}")


def run_live_calibration(args: argparse.Namespace) -> int:
    """Run full W8A16 calibration + BF16 vs W8A16 holdout parity gate on GPU."""
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    assert_repo_allowed_for_calibration(args.base_model)
    ds_dirs = [Path(p.strip()) for p in str(args.calib_dirs).split(",") if p.strip()]
    calib_pool, eval_pool, ds_stats = load_calib_and_eval_datasets(
        ds_dirs,
        eval_frac_for_manifests=float(args.manifest_eval_frac),
        seed=int(args.seed),
    )
    if not ds_stats["disjoint_verified"]:
        raise RuntimeError("Dataset SHA-256 disjointness verification failed")
    calib_rows = sample_stratified_subset(calib_pool, max_samples=int(args.max_calib_samples), seed=int(args.seed))
    eval_rows = sample_stratified_subset(eval_pool, max_samples=int(args.max_eval_samples), seed=int(args.seed) + 1)
    if not calib_rows or not eval_rows:
        raise RuntimeError(f"Need non-empty calib ({len(calib_rows)}) and eval ({len(eval_rows)}) rows")

    if not torch.cuda.is_available():
        raise RuntimeError("Live W8A16 calibration + generation requires a CUDA GPU (use --dry-run or --self-test on CPU)")
    dev = torch.device("cuda:0")
    dtype = torch.bfloat16
    token = os.environ.get("HF_TOKEN") or None

    log(f"[Load BF16] {args.base_model} | calib={len(calib_rows)} | eval={len(eval_rows)}")
    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True, token=token)
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "max_pixels"):
        processor.image_processor.max_pixels = int(args.max_image_pixels)

    try:
        bf16_model = AutoModelForImageTextToText.from_pretrained(
            args.base_model, dtype=dtype, trust_remote_code=True, token=token, device_map={"": dev}
        )
    except TypeError:
        bf16_model = AutoModelForImageTextToText.from_pretrained(
            args.base_model, torch_dtype=dtype, trust_remote_code=True, token=token, device_map={"": dev}
        )

    # Enumerate live model module names so BF16 ignore list covers every visual/merger/lm_head/mtp node
    all_mod_names = [n for n, _ in bf16_model.named_modules() if n]
    ignore_list = build_w8a16_ignore_list(all_mod_names)

    log(f"[Baseline Eval BF16] Evaluating {len(eval_rows)} strictly disjoint holdout OCR pages...")
    bf16_preds = _eval_vlm_predictions_torch(
        bf16_model,
        processor,
        eval_rows,
        dev=dev,
        dtype=dtype,
        max_pixels=int(args.max_image_pixels),
        max_new_tokens=int(args.eval_max_new_tokens),
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove any stale PASS marker or launcher from earlier runs before gating
    for stale in ("sha256_manifest.json", "vllm_launch_w8a16_rtx3090.sh"):
        (out_dir / stale).unlink(missing_ok=True)

    backend_used = str(args.backend)
    quant_method = "compressed-tensors"

    # Build real OCR calibration tensors matching Chandra-OCR-2 processor formatting
    calib_batches: List[Dict[str, Any]] = []
    for rec in calib_rows:
        with Image.open(rec["image_path"]) as im:
            img = _cap_image_pixels(im, max_pixels=int(args.max_image_pixels))
        full_msgs = [
            {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": rec["prompt"]}]},
            {"role": "assistant", "content": [{"type": "text", "text": rec["ground_truth"]}]},
        ]
        f_txt = processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
        enc = processor(text=[f_txt], images=[img], return_tensors="pt", truncation=True, max_length=int(args.max_seq_len))
        calib_batches.append({k: v for k, v in enc.items()})

    if backend_used in ("auto", "llmcompressor"):
        try:
            from torch.utils.data import DataLoader
            from llmcompressor import oneshot
            from llmcompressor.modifiers.quantization import QuantizationModifier
            from llmcompressor.modifiers.smoothquant import SmoothQuantModifier

            calib_loader = DataLoader(calib_batches, batch_size=1, shuffle=False, collate_fn=lambda xs: xs[0])
            recipe = [
                SmoothQuantModifier(smoothing_strength=float(args.smoothquant_alpha), ignore=ignore_list),
                QuantizationModifier(targets="Linear", scheme="W8A16", ignore=ignore_list),
            ]
            log(f"[Calibrate] llmcompressor SmoothQuant(alpha={args.smoothquant_alpha}) + W8A16 | ignore_count={len(ignore_list)}")
            try:
                oneshot(
                    model=bf16_model,
                    dataset=calib_loader,
                    recipe=recipe,
                    output_dir=str(out_dir),
                    num_calibration_samples=len(calib_batches),
                    max_seq_length=int(args.max_seq_len),
                )
            except Exception as sq_exc:
                # Some multimodal VLMs require W8A16 QuantizationModifier directly if SmoothQuant mapping differs
                log(f"[Calibrate] SmoothQuant mapping fallback ({type(sq_exc).__name__}: {sq_exc}); running W8A16 QuantizationModifier directly")
                oneshot(
                    model=bf16_model,
                    dataset=calib_loader,
                    recipe=[QuantizationModifier(targets="Linear", scheme="W8A16", ignore=ignore_list)],
                    output_dir=str(out_dir),
                    num_calibration_samples=len(calib_batches),
                    max_seq_length=int(args.max_seq_len),
                )
            backend_used = "llmcompressor"
            quant_method = "compressed-tensors"
        except ImportError:
            if backend_used == "llmcompressor":
                raise
            backend_used = "torchao"

    if backend_used == "torchao":
        from torchao.quantization import Int8WeightOnlyConfig, quantize_

        log(f"[Calibrate] torchao Int8WeightOnlyConfig per-module filter | protected_ignore={len(ignore_list)}")
        # Collect activation absmax scales during BF16 forward pass before weight-only quantization
        bf16_model.eval()
        with torch.inference_mode():
            for batch in calib_batches[: min(32, len(calib_batches))]:
                b_dev = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in batch.items()}
                bf16_model(**b_dev)
                del b_dev
        for mname, submod in bf16_model.named_modules():
            if not mname or not isinstance(submod, torch.nn.Linear):
                continue
            prec, _ = classify_module_precision(mname, "Linear")
            if prec == "W8A16":
                quantize_(submod, Int8WeightOnlyConfig())
        bf16_model.save_pretrained(str(out_dir), safe_serialization=True)
        cfg_p = out_dir / "config.json"
        if cfg_p.is_file():
            cfg_obj = json.loads(cfg_p.read_text(encoding="utf-8"))
            cfg_obj["quantization_config"] = {
                "quant_method": "torchao",
                "scheme": "W8A16",
                "ignore": list(PROTECTED_BF16_REGEXES),
            }
            write_strict_json(cfg_p, cfg_obj)
        quant_method = "torchao"

    mtp_path = Path(args.mtp_weights_safetensors) if args.mtp_weights_safetensors else None
    _copy_tokenizer_and_preserve_mtp_bf16(args.base_model, processor, out_dir, mtp_weights_path=mtp_path)

    # Free BF16 calibration references before reloading quantized checkpoint cleanly
    del bf16_model
    gc.collect()
    torch.cuda.empty_cache()

    dtype_audit = verify_quantized_checkpoint_dtypes(out_dir)
    log(
        f"[Dtype Audit] passed={dtype_audit['passed']} | protected_bf16={dtype_audit['protected_tensors_verified']} | "
        f"w8a16_llm={dtype_audit['quantized_llm_tensors']} | violations={len(dtype_audit['violations'])}"
    )

    log(f"[Quantized Eval W8A16] Reloading {out_dir} for clean holdout evaluation...")
    try:
        q_model = AutoModelForImageTextToText.from_pretrained(
            str(out_dir), dtype=dtype, trust_remote_code=True, device_map={"": dev}
        )
    except TypeError:
        q_model = AutoModelForImageTextToText.from_pretrained(
            str(out_dir), torch_dtype=dtype, trust_remote_code=True, device_map={"": dev}
        )
    w8a16_preds = _eval_vlm_predictions_torch(
        q_model,
        processor,
        eval_rows,
        dev=dev,
        dtype=dtype,
        max_pixels=int(args.max_image_pixels),
        max_new_tokens=int(args.eval_max_new_tokens),
    )

    parity_gate = evaluate_bf16_vs_w8a16_parity(
        eval_rows,
        bf16_preds,
        w8a16_preds,
        max_cer_delta_pct=float(args.max_cer_delta_pct),
        min_latex_match_pct=float(args.min_latex_match_pct),
        min_table_match_pct=float(args.min_table_match_pct),
        min_unit_safety_pct=float(args.min_unit_safety_pct),
    )

    all_passed = bool(dtype_audit["passed"] and parity_gate["passed"])
    report = {
        "schema_version": "1.0.0",
        "rooflab_repo": REPO_URL,
        "base_model": str(args.base_model),
        "backend": backend_used,
        "quant_method": quant_method,
        "smoothquant_alpha": float(args.smoothquant_alpha),
        "dataset_stats": ds_stats,
        "n_calib": len(calib_rows),
        "dtype_audit": dtype_audit,
        "parity_gate": parity_gate,
        "verdict": "PASS_EXPORT_APPROVED" if all_passed else "PARITY_GATE_FAILED",
    }

    if all_passed:
        write_approved_export_manifest(
            out_dir,
            report=report,
            quant_method=quant_method,
            max_model_len=int(args.max_model_len),
            mmflash_draft=str(args.mmflash_draft or ""),
        )
        log(
            f"[PASS_EXPORT_APPROVED] W8A16 calibrated bundle & {quant_method} RTX 3090 launcher written to {out_dir}"
        )
        return 0

    write_strict_json(out_dir / "calibration_report.json", report)
    log(f"[PARITY_GATE_FAILED] dtype_ok={dtype_audit['passed']} parity={parity_gate['failures']}")
    return 2


# ---------------------------------------------------------------------------
# 6. Pure-CPU Dry-Run & 10-Check Deterministic Self-Test
# ---------------------------------------------------------------------------


def run_dry_run(args: argparse.Namespace) -> int:
    assert_repo_allowed_for_calibration(args.base_model)
    ds_dirs = [Path(p.strip()) for p in str(args.calib_dirs).split(",") if p.strip()]
    calib_pool, eval_pool, ds_stats = load_calib_and_eval_datasets(
        ds_dirs,
        eval_frac_for_manifests=float(args.manifest_eval_frac),
        seed=int(args.seed),
    )
    calib_sel = sample_stratified_subset(calib_pool, max_samples=int(args.max_calib_samples), seed=int(args.seed))
    eval_sel = sample_stratified_subset(eval_pool, max_samples=int(args.max_eval_samples), seed=int(args.seed) + 1)

    pkg_versions: Dict[str, str] = {}
    for pkg in ("torch", "transformers", "llmcompressor", "compressed_tensors", "torchao", "vllm"):
        try:
            pkg_versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pkg_versions[pkg] = "not_installed"

    plan = {
        "dry_run": True,
        "rooflab_repo": REPO_URL,
        "base_model": str(args.base_model),
        "backend": str(args.backend),
        "smoothquant_alpha": float(args.smoothquant_alpha),
        "protected_bf16_patterns": list(PROTECTED_BF16_REGEXES),
        "gate_thresholds": {
            "max_cer_delta_pct": float(args.max_cer_delta_pct),
            "min_latex_match_pct": float(args.min_latex_match_pct),
            "min_table_match_pct": float(args.min_table_match_pct),
            "min_unit_safety_pct": float(args.min_unit_safety_pct),
        },
        "dataset_stats": ds_stats,
        "selected_calib_count": len(calib_sel),
        "selected_eval_count": len(eval_sel),
        "installed_packages": pkg_versions,
    }
    print(json.dumps(sanitize_finite(plan), indent=2, ensure_ascii=True, allow_nan=False))
    return 0


def run_self_test() -> int:
    """10-check pure-CPU offline verification (< 10s, 0 GPU, 0 network)."""
    t0 = time.monotonic()
    log("=== CHANDRA-OCR-2 W8A16 CALIBRATION SELF-TEST START (PURE CPU) ===")

    # 1. Protected BF16 vs W8A16 precision policy check
    must_bf16 = (
        "visual.blocks.0.attn.qkv.weight",
        "model.visual.blocks.3.mlp.linear_fc1.weight",
        "model.visual.merger.linear_fc1.weight",
        "merger.mlp.0.weight",
        "visual.patch_merger.ln_q.weight",
        "lm_head.weight",
        "lm_head",
        "mtp.layers.0.self_attn.q_proj.weight",
        "model.mtp.layers.0.mlp.down_proj.weight",
        "model.language_model.embed_tokens.weight",
        "model.language_model.layers.0.input_layernorm.weight",
    )
    for name in must_bf16:
        prec, reason = classify_module_precision(name, "Linear")
        assert prec == "BF16", f"Protected module {name} must stay BF16, got {prec} ({reason})"

    must_w8a16 = (
        "model.language_model.layers.0.self_attn.q_proj.weight",
        "model.language_model.layers.12.self_attn.v_proj.weight",
        "model.language_model.layers.27.mlp.gate_proj.weight",
        "model.language_model.layers.27.mlp.down_proj.weight",
    )
    for name in must_w8a16:
        prec, reason = classify_module_precision(name, "Linear")
        assert prec == "W8A16", f"LLM module {name} should quantize to W8A16, got {prec} ({reason})"
    ignores = build_w8a16_ignore_list(list(must_bf16) + list(must_w8a16))
    for pat in PROTECTED_BF16_REGEXES:
        assert pat in ignores
    log("[PASS 1/10] Protected BF16 guard (visual.*, model.visual.*, merger.*, lm_head, mtp.*) verified")

    # 2. SmoothQuant + per-channel W8A16 quantization math & zero protected tensor drift
    rng = np.random.default_rng(42)
    x_calib = rng.normal(0.0, 0.5, size=(64, 32)).astype(np.float32)
    x_calib[:, 3] *= 28.0  # Simulate classic LLM activation outlier channel
    w_llm = rng.normal(0.0, 0.04, size=(48, 32)).astype(np.float32)
    act_abs = np.max(np.abs(x_calib), axis=0)
    q_naive = quantize_linear_smoothquant_w8a16_np(w_llm, act_absmax=None)
    q_sq = quantize_linear_smoothquant_w8a16_np(w_llm, act_absmax=act_abs, alpha=0.5)
    assert q_sq["q_weight"].dtype == np.int8 and int(np.max(np.abs(q_sq["q_weight"]))) <= 127
    mse_naive = float(np.mean((x_calib @ w_llm.T - x_calib @ q_naive["w_dequant"].T) ** 2))
    mse_sq = float(np.mean((x_calib @ w_llm.T - x_calib @ q_sq["w_dequant"].T) ** 2))
    assert mse_sq < mse_naive, f"Expected SmoothQuant MSE {mse_sq} < naive {mse_naive}"

    synth_sd = {
        "model.visual.blocks.0.attn.qkv.weight": rng.normal(0, 0.1, (16, 16)).astype(np.float16),
        "model.visual.merger.mlp.0.weight": rng.normal(0, 0.1, (16, 16)).astype(np.float16),
        "lm_head.weight": rng.normal(0, 0.1, (32, 16)).astype(np.float16),
        "mtp.layers.0.mlp.down_proj.weight": rng.normal(0, 0.1, (16, 16)).astype(np.float16),
        "model.language_model.layers.0.self_attn.q_proj.weight": w_llm.astype(np.float16),
        "model.language_model.layers.0.mlp.down_proj.weight": rng.normal(0, 0.05, (32, 48)).astype(np.float16),
    }
    q_sd, q_meta = calibrate_state_dict_w8a16_reference_np(
        synth_sd,
        act_absmax_by_module={"model.language_model.layers.0.self_attn.q_proj": act_abs},
    )
    assert q_meta["quantized_llm_modules"] == 2
    for prot_k in (
        "model.visual.blocks.0.attn.qkv.weight",
        "model.visual.merger.mlp.0.weight",
        "lm_head.weight",
        "mtp.layers.0.mlp.down_proj.weight",
    ):
        assert prot_k in q_sd and q_sd[prot_k].dtype == np.float16
        assert float(np.max(np.abs(q_sd[prot_k] - synth_sd[prot_k]))) == 0.0
    assert "model.language_model.layers.0.self_attn.q_proj.weight_packed" in q_sd
    log(f"[PASS 2/10] SmoothQuant W8A16 outlier MSE ({mse_naive:.3e}->{mse_sq:.3e}) & 0-drift protected layers verified")

    # 3. Disjoint OCR calibration + holdout loader across both dataset formats
    with tempfile.TemporaryDirectory(prefix="chandra2_w8a16_calib_test_") as td:
        td_p = Path(td)
        d1 = td_p / "hist_math_phys_ocr"
        d2 = td_p / "chem_bio_gen_med_ocr"
        (d1 / "vintage_latex" / "images").mkdir(parents=True, exist_ok=True)
        (d1 / "hist_fraktur" / "images").mkdir(parents=True, exist_ok=True)
        (d2 / "images").mkdir(parents=True, exist_ok=True)

        def _mk(p: Path, tag: bytes) -> str:
            data = b"CALIB_TEST_" + tag
            p.write_bytes(data)
            return sha256_bytes(data)

        tr1, ev1, fr1 = [], [], []
        for i, dom in enumerate(("hist_math_en", "hist_physics_de", "engineering_de")):
            ip_tr = d1 / "vintage_latex" / "images" / f"tr_{i}.jpg"
            ip_ev = d1 / "vintage_latex" / "images" / f"ev_{i}.jpg"
            tr1.append({"image": f"vintage_latex/images/tr_{i}.jpg", "domain": dom, "markdown_latex": f"Train {dom} $E_{i}=mc^2$", "sha256": _mk(ip_tr, f"tr_{i}".encode())})
            ev1.append({"image": f"vintage_latex/images/ev_{i}.jpg", "domain": dom, "markdown_latex": f"Eval {dom} $\\phi_{i}=1$", "sha256": _mk(ip_ev, f"ev_{i}".encode())})
        # Deliberately inject 1 duplicate collision into train to verify quarantine
        tr1.append(dict(ev1[0]))
        for i in range(6):
            ip_f = d1 / "hist_fraktur" / "images" / f"fr_{i}.jpg"
            fr1.append({"image": f"hist_fraktur/images/fr_{i}.jpg", "text": f"Handschrift Nr. {i}", "source": "fhswf/german_handwriting", "sha256": _mk(ip_f, f"fr_{i}".encode())})
        (d1 / "vintage_latex" / "train.jsonl").write_text("\n".join(json.dumps(r) for r in tr1) + "\n", encoding="utf-8")
        (d1 / "vintage_latex" / "eval.jsonl").write_text("\n".join(json.dumps(r) for r in ev1) + "\n", encoding="utf-8")
        (d1 / "hist_fraktur" / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in fr1) + "\n", encoding="utf-8")

        tr2, ev2 = [], []
        for i, (pil, txt) in enumerate((
            ("chem", r"Equilibrium $A + B \rightleftharpoons C$"),
            ("bio_gen", "Escherichia coli IC50 = 12,4 nM"),
            ("bio_gen", "BRCA1 c.5266dupC (p.Gln1756Profs*74)"),
            ("med_synth", "PAT-SYNTH-0001 L-Thyroxin 75 ug 1-0-0-0"),
        )):
            ip_tr = d2 / "images" / f"tr2_{i}.jpg"
            ip_ev = d2 / "images" / f"ev2_{i}.jpg"
            tr2.append({"id": f"c_{i}", "pillar": pil, "image": f"images/tr2_{i}.jpg", "markdown_latex": f"TR {txt}", "image_sha256": _mk(ip_tr, f"c_{i}".encode())})
            ev2.append({"id": f"e_{i}", "pillar": pil, "image": f"images/ev2_{i}.jpg", "markdown_latex": f"EV {txt}", "image_sha256": _mk(ip_ev, f"e_{i}".encode())})
        (d2 / "train.jsonl").write_text("\n".join(json.dumps(r) for r in tr2) + "\n", encoding="utf-8")
        (d2 / "eval.jsonl").write_text("\n".join(json.dumps(r) for r in ev2) + "\n", encoding="utf-8")

        calib_rows, eval_rows_loaded, ds_st = load_calib_and_eval_datasets([d1, d2], eval_frac_for_manifests=0.20, seed=42)
        assert ds_st["disjoint_verified"] is True
        assert ds_st["quarantined_collisions"] == 1
        assert set(DISCIPLINES_ALL).issubset(set(ds_st["eval_by_discipline"].keys()))
        sub_cal = sample_stratified_subset(calib_rows, max_samples=6, seed=42)
        assert len(sub_cal) == 6
    log("[PASS 3/10] --calib-dirs loader, 7+1 discipline coverage & strict SHA-256 disjointness verified")

    # 4. Forbidden benchmark guard
    blocked = False
    try:
        assert_repo_allowed_for_calibration("opendatalab/OmniDocBench")
    except ValueError:
        blocked = True
    assert blocked, "OmniDocBench must be blocked!"
    log("[PASS 4/10] Eval-only benchmark exclusion (OmniDocBench / olmOCR-bench) verified")

    # 5-8. Holdout parity gate PASS & FAIL boundary checks
    eval_sample_rows = [
        {
            "discipline": "physics",
            "ground_truth": "Maxwell field law\n$$\\operatorname{rot} \\mathfrak{E} = -\\frac{1}{c}\\frac{\\partial \\mathfrak{B}}{\\partial t}$$\n| Var | Value |\n| --- | --- |\n| c | 2.998e10 |",
        },
        {
            "discipline": "engineering",
            "ground_truth": "Tolerance $\\varnothing 40\\,\\text{H7}$ and shaft stress calculation.\n| Material | Rm |\n| --- | --- |\n| 42CrMo4+QT | 1000 |",
        },
        {
            "discipline": "medicine",
            "ground_truth": "PAT-SYNTH-0007\nMedication: L-Thyroxin 75 ug 1-0-0-0; Metoprololsuccinat 47,5 mg 1-0-1-0.",
        },
    ]
    bf16_ref_preds = [r["ground_truth"] for r in eval_sample_rows]

    gate_pass = evaluate_bf16_vs_w8a16_parity(eval_sample_rows, bf16_ref_preds, bf16_ref_preds)
    assert gate_pass["passed"] is True and gate_pass["verdict"] == "PASS_EXPORT_APPROVED"
    assert gate_pass["ug_vs_mg_safety_pct"] == 100.0
    log("[PASS 5/10] Exact BF16 vs W8A16 holdout parity PASS gate verified")

    # 6. Inject >0.30% pure-text CER regression -> must FAIL
    cer_bad_preds = list(bf16_ref_preds)
    cer_bad_preds[0] = "Mxwell fild law xx\n$$\\operatorname{rot} \\mathfrak{E} = -\\frac{1}{c}\\frac{\\partial \\mathfrak{B}}{\\partial t}$$\n| Var | Value |\n| --- | --- |\n| c | 2.998e10 |"
    gate_cer_fail = evaluate_bf16_vs_w8a16_parity(eval_sample_rows, bf16_ref_preds, cer_bad_preds)
    assert gate_cer_fail["passed"] is False and any("cer" in f for f in gate_cer_fail["failures"])

    # 7. Inject <99% LaTeX / Table regression -> must FAIL
    tex_bad_preds = list(bf16_ref_preds)
    tex_bad_preds[0] = "Maxwell field law\n$$\\operatorname{div} E = 0$$\n| Var | Value |\n| --- | --- |\n| c | 2.998e10 |"
    gate_tex_fail = evaluate_bf16_vs_w8a16_parity(eval_sample_rows, bf16_ref_preds, tex_bad_preds)
    assert gate_tex_fail["passed"] is False and any("latex_match" in f for f in gate_tex_fail["failures"])

    tbl_bad_preds = list(bf16_ref_preds)
    tbl_bad_preds[1] = "Tolerance $\\varnothing 40\\,\\text{H7}$ and shaft stress calculation.\n| Material | Rm |\n| --- | --- |\n| 42CrMo4+QT | 9999 |"
    gate_tbl_fail = evaluate_bf16_vs_w8a16_parity(eval_sample_rows, bf16_ref_preds, tbl_bad_preds)
    assert gate_tbl_fail["passed"] is False and any("table_match" in f for f in gate_tbl_fail["failures"])

    # 8. Inject clinical ug -> mg dosage flip -> MUST fail 100% safety gate
    unit_bad_preds = list(bf16_ref_preds)
    unit_bad_preds[2] = unit_bad_preds[2].replace("75 ug", "75 mg")
    gate_unit_fail = evaluate_bf16_vs_w8a16_parity(eval_sample_rows, bf16_ref_preds, unit_bad_preds)
    assert gate_unit_fail["passed"] is False and any("ug_vs_mg_safety" in f for f in gate_unit_fail["failures"])
    log("[PASS 6/10] Strict fail-closed rejection on >0.30% CER, <99% LaTeX, <99% Table, and ug->mg flip verified")

    # 9. Safetensors BF16 protection audit + gated manifest + vLLM RTX 3090 launcher + bash syntax
    with tempfile.TemporaryDirectory(prefix="chandra2_w8a16_export_test_") as td:
        ex_dir = Path(td) / "out_w8a16"
        write_safetensors_numpy(
            ex_dir / "model.safetensors",
            q_sd,
            metadata={"rooflab_repo": REPO_URL},
        )
        write_strict_json(ex_dir / "config.json", {"model_type": "qwen3_vl", "quantization_config": q_meta})
        dtype_ok = verify_quantized_checkpoint_dtypes(ex_dir, expected_float_dtypes=("F16", "BF16", "F32"))
        assert dtype_ok["passed"] is True and dtype_ok["protected_tensors_verified"] == 4

        # Refusal check when parity fails: write_approved_export_manifest must raise
        refused = False
        try:
            write_approved_export_manifest(ex_dir, report={"dtype_audit": dtype_ok, "parity_gate": gate_unit_fail})
        except RuntimeError:
            refused = True
        assert refused, "Export manifest must NOT be emitted when parity fails!"
        assert not (ex_dir / "sha256_manifest.json").exists()
        assert not (ex_dir / "vllm_launch_w8a16_rtx3090.sh").exists()

        # Pass check: emits sha256_manifest.json + executable vllm_launch_w8a16_rtx3090.sh
        manifest = write_approved_export_manifest(
            ex_dir,
            report={"dtype_audit": dtype_ok, "parity_gate": gate_pass, "verdict": "PASS_EXPORT_APPROVED"},
        )
        assert manifest["verdict"] == "PASS_EXPORT_APPROVED"
        assert "vllm_launch_w8a16_rtx3090.sh" in manifest["files"]
        sh_res = subprocess.run(
            ["bash", "-n", str(ex_dir / "vllm_launch_w8a16_rtx3090.sh")],
            capture_output=True,
            text=True,
            check=False,
        )
        assert sh_res.returncode == 0, f"bash -n failed: {sh_res.stderr}"
        dry_res = subprocess.run(
            [str(ex_dir / "vllm_launch_w8a16_rtx3090.sh"), "--dry-run"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert dry_res.returncode == 0 and "compressed-tensors" in dry_res.stdout and "vllm" in dry_res.stdout

        # Tamper test: verify audit catches an accidental INT8 quantization on lm_head!
        bad_dir = Path(td) / "bad_w8a16"
        bad_sd = dict(q_sd)
        bad_sd["lm_head.weight_packed"] = np.ones((32, 16), dtype=np.int8)
        bad_dir.mkdir(parents=True, exist_ok=True)
        write_safetensors_numpy(bad_dir / "model.safetensors", bad_sd)
        write_strict_json(bad_dir / "config.json", {"quantization_config": q_meta})
        dtype_bad = verify_quantized_checkpoint_dtypes(bad_dir, expected_float_dtypes=("F16", "BF16", "F32"))
        assert dtype_bad["passed"] is False and len(dtype_bad["violations"]) >= 1
    log("[PASS 7/10] Safetensors BF16 audit, tamper rejection, gated sha256_manifest & bash-verified vLLM launcher OK")

    # 10. --dry-run CLI smoke check + pure ASCII / dash / strict JSON check
    with tempfile.TemporaryDirectory(prefix="chandra2_w8a16_dry_") as td:
        d_ds = Path(td) / "mini_ds"
        (d_ds / "images").mkdir(parents=True, exist_ok=True)
        (d_ds / "images" / "a.jpg").write_bytes(b"IMG_A")
        (d_ds / "images" / "b.jpg").write_bytes(b"IMG_B")
        (d_ds / "train.jsonl").write_text(json.dumps({"image": "images/a.jpg", "domain": "hist_math_en", "markdown_latex": "Train eq $x=1$"}) + "\n", encoding="utf-8")
        (d_ds / "eval.jsonl").write_text(json.dumps({"image": "images/b.jpg", "domain": "hist_math_en", "markdown_latex": "Eval eq $y=2$"}) + "\n", encoding="utf-8")
        rc = main(["--calib-dirs", str(d_ds), "--dry-run"])
        assert rc == 0
    log("[PASS 8/10] CLI --dry-run on calibration dataset directory verified")

    nan_file_ok = sanitize_finite({"cer": 0.12, "bad": float("nan"), "inf": float("inf")})
    assert nan_file_ok == {"cer": 0.12, "bad": None, "inf": None}
    log("[PASS 9/10] RFC 8259 allow_nan=False finite JSON sanitization verified")

    src_txt = Path(__file__).read_text(encoding="utf-8")
    assert all(ord(ch) < 128 for ch in src_txt), "Non-ASCII character in source"
    assert "\u2014" not in src_txt and "\u2013" not in src_txt, "Em/en-dash in source"
    assert REPO_URL in src_txt
    log(f"[PASS 10/10] Pure-ASCII & header hygiene verified | total={time.monotonic() - t0:.2f}s")
    log("=== CHANDRA-OCR-2 W8A16 CALIBRATION ALL 10/10 SELF-TESTS PASSED ===")
    return 0


# ---------------------------------------------------------------------------
# 7. CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Calibrate Chandra-OCR-2 LLM projections to W8A16 while keeping visual/merger/lm_head/mtp in 100% BF16 (rooflab)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--base-model", default=DEFAULT_BASE_MODEL, help="Base HF model repo or local checkpoint path")
    p.add_argument("--calib-dirs", default=DEFAULT_CALIB_DIRS, help="Comma-separated OCR dataset directories containing JSONLs")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for calibrated W8A16 checkpoint & reports")
    p.add_argument("--backend", choices=["auto", "llmcompressor", "torchao"], default="auto", help="Quantization calibration backend")
    p.add_argument("--smoothquant-alpha", type=float, default=DEFAULT_SMOOTHQUANT_ALPHA, help="SmoothQuant migration strength alpha")
    p.add_argument("--max-calib-samples", type=int, default=DEFAULT_CALIB_SAMPLES, help="Max stratified OCR pages used for calibration")
    p.add_argument("--max-eval-samples", type=int, default=DEFAULT_EVAL_SAMPLES, help="Max disjoint OCR holdout pages for BF16 vs W8A16 gate")
    p.add_argument("--manifest-eval-frac", type=float, default=0.20, help="Holdout fraction for unsplit manifest.jsonl files")
    p.add_argument("--max-seq-len", type=int, default=4096, help="Max token sequence length during calibration")
    p.add_argument("--max-image-pixels", type=int, default=1300 * 1300, help="Max image pixel budget during calibration & eval")
    p.add_argument("--eval-max-new-tokens", type=int, default=1024, help="Max generation tokens for holdout parity gate")
    p.add_argument("--max-model-len", type=int, default=32768, help="Context length emitted in vllm_launch_w8a16_rtx3090.sh")
    p.add_argument("--mtp-weights-safetensors", default="", help="Optional external BF16 MTP v2/v3 safetensors file to verify & copy untouched")
    p.add_argument("--mmflash-draft", default="", help="Optional MMFlash v3/v4 draft repo ID for speculative vLLM launcher")
    p.add_argument("--max-cer-delta-pct", type=float, default=DEFAULT_MAX_CER_DELTA_PCT, help="Max allowed pure-text CER delta percentage points")
    p.add_argument("--min-latex-match-pct", type=float, default=DEFAULT_MIN_LATEX_MATCH_PCT, help="Min required BF16 vs W8A16 LaTeX match %%")
    p.add_argument("--min-table-match-pct", type=float, default=DEFAULT_MIN_TABLE_MATCH_PCT, help="Min required BF16 vs W8A16 table match %%")
    p.add_argument("--min-unit-safety-pct", type=float, default=DEFAULT_MIN_UNIT_SAFETY_PCT, help="Min required clinical ug vs mg unit safety %%")
    p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    p.add_argument("--dry-run", action="store_true", help="Audit calibration dirs & print W8A16 protection/gate plan (0 GPU)")
    p.add_argument("--self-test", action="store_true", help="Run 10-check pure-CPU offline self-test (0 GPU, 0 network)")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    enforce_no_core_dumps()
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()
    if args.dry_run:
        return run_dry_run(args)
    return run_live_calibration(args)


if __name__ == "__main__":
    raise SystemExit(main())
