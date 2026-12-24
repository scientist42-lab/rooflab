#!/usr/bin/env python3
"""
rooflab - Universal BF16 9-Pillar Multi-Domain imatrix & KLD Verification Pipeline.

Hardware-independent quality pipeline built for 96 GB Blackwell G4 (sm_120), 80 GB H100 (sm_90),
A100 (sm_80), and L4 (sm_89) Colab runtimes. Produces portable, hardware-agnostic GGUF v3
importance matrices (.imatrix.gguf) directly from BF16/F16 reference weights (auto-falling back
to Q8_0 only when reference size exceeds 85 GiB or host VRAM is insufficient), then proves lower
KL-Divergence (llama-perplexity --kl-divergence) on held-out multi-domain text across all 9 pillars
before approving any .imatrix.gguf for shipping.

Locked 9-Pillar 100% Domain Mix (strictly disjoint from all P52 eval prompts):
  - cs_code      : 17% (Python/C++/CUDA/Shell, algorithms, systems & hardware architecture)
  - de_prose     : 14% (German technical & general prose, explanations, compound grammar)
  - de_legal_fin :  8% (German legal, finance, business, contracts, formal correspondence; DE=22%)
  - physics_math : 12% (Physics, math, LaTeX equations, SI units, probability & statistics)
  - biology_life : 11% (Molecular biology, biochemistry, genetics, medicine & neuroscience)
  - chem_eng     : 10% (Chemistry, reaction equations, materials, electronics & engineering)
  - long_ctx_rag :  9% (Long-context 4k-16k multi-file/log RAG & grounded Q&A, safely clamped)
  - json_agent   : 10% (Strict JSON, tool-calling, Markdown tables, unified diffs)
  - en_science   :  9% (English scientific papers, general reasoning, anti-overfit anchor)

Pipeline Stages:
  Stage 0: GPU & Environment Inspection (RLIMIT_CORE=0, sm_XX detection, VRAM budget check).
  Stage 1: Binary Discovery / Native CUDA Build (llama-imatrix, llama-quantize, llama-perplexity):
           Auto-discovers matching sm_120/sm_90/sm_80/sm_89 CT-1 binary caches (including
           orion_colab_bin_w5_native.tar.gz) or builds ONLY the 3 tools cleanly from
           llama.cpp @ e300919 (+ optional rooflab patches).
  Stage 2: Weighted 9-Pillar Calibration Corpus & Disjoint Held-Out KLD Eval Assembly:
           - Deficit-scheduled interleaving preserves the exact 9-pillar 100% ratio even on
             partial chunk runs.
           - Held-out KLD splits cover combined (all 9 pillars weighted) + de_prose, de_legal_fin,
             cs_code, json_agent, stem_science (physics_math+biology_life+chem_eng), long_ctx_rag.
           - Hard Anti-Contamination Guard enforces ZERO 8-word shingle overlap against all
             embedded P52 domain_bench.py prompts AND between calibration vs held-out KLD eval.
  Stage 3: BF16/F16 (or Q8_0 >85 GiB fallback) Reference Weight Resolution:
           Downloads pre-converted BF16/F16 GGUF (single or multi-shard) from Hugging Face OR
           converts BF16 safetensors via convert_hf_to_gguf.py --outtype bf16.
  Stage 4: Universal Multi-Domain imatrix Computation & GGUF v3 Structural Audit:
           Runs llama-imatrix --output-format gguf, verifies GGUF v3 header + non-empty tensors,
           and records llama-imatrix --show-statistics.
  Stage 5: Quantization & Two-Stage Reference KLD Verification Gate:
           1) Captures BF16 reference log-probs via llama-perplexity --save-all-logits.
           2) Quantizes target recipe with (a) new 9-pillar imatrix AND (b) vanilla/upstream base.
           3) Evaluates llama-perplexity --kl-divergence --kl-divergence-base across all splits.
           4) Enforces strict SHIP_PASS gate (strictly lower combined KLD, zero pillar regression,
              non-regressed Same-top-p); strips .imatrix.gguf on HOLD_REGRESS.
  Stage 6: Compact Hardware-Independent Artifact Packaging (< 40 MiB tar.gz):
           Packages portable .imatrix.gguf + imatrix_kld_report.json (allow_nan=False) +
           corpus_manifest.json + imatrix_statistics.txt (never packs multi-GB model GGUFs).

Offline pure-CPU self-test (zero GPU, zero network):
  python3 -W error job_w5_universal_bf16_imatrix.py --self-test

Environment knobs:
  - ORION_IMATRIX_MODEL            : {lfm3, gemma4-e2b, gemma4-26b, qwen36-35b, inkling2} (default: gemma4-e2b)
  - ORION_IMATRIX_QUANTS           : Comma-separated quant types for KLD gate (default: model spec)
  - ORION_IMATRIX_CALIB_CHUNKS     : Calibration chunks for llama-imatrix (default: 120)
  - ORION_IMATRIX_KLD_CHUNKS       : KLD eval chunks per domain split (default: 12)
  - ORION_IMATRIX_KLD_SPLITS       : Comma-separated KLD splits (default: combined,de_prose,de_legal_fin,cs_code,json_agent,stem_science,long_ctx_rag)
  - ORION_IMATRIX_CTX              : Context length for imatrix & KLD (default: 512)
  - ORION_IMATRIX_LONG_CTX_CLAMP   : Max chars per long_ctx_rag doc before chunk split (default: 24000)
  - ORION_IMATRIX_ENABLE_HF_CORPUS : "1" augments seed bank with open HF datasets (default: 1)
  - ORION_IMATRIX_REF_PATH         : Optional local path to existing BF16/F16/Q8_0 reference GGUF
  - ORION_IMATRIX_REF_REPO         : Optional HF repo override for reference GGUF/safetensors
  - ORION_IMATRIX_REF_FILE         : Optional HF filename/glob override inside ORION_IMATRIX_REF_REPO
  - ORION_IMATRIX_BASELINE_IMATRIX : Optional upstream .imatrix.gguf path to beat (else upstream/vanilla)
  - ORION_IMATRIX_KEEP_TEMP_GGUFS  : "1" retains quantized GGUFs on /content (default: 0)
  - ORION_BIN_CACHE_TAR            : Optional CT-1 prebuilt binary cache tar
  - ORION_PATCH_TAR                : Optional patched llama.cpp tar for native CUDA build
  - ORION_OUT_TAR                  : Output tar.gz path (default: /content/out_w5_imatrix_<model>.tar.gz)
  - HF_TOKEN                       : Optional Hugging Face token
"""

from __future__ import annotations

import argparse
import datetime
import fnmatch
import hashlib
import json
import math
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

try:
    import resource as _resource
except ImportError:
    _resource = None
resource: Any = _resource


# ---------------------------------------------------------------------------
# 1. Core-Dump Hygiene, Constants & Model Catalog
# ---------------------------------------------------------------------------


def enforce_no_core_dumps() -> None:
    """Enforce RLIMIT_CORE=0 for this process and all inherited subprocesses."""
    if resource is None:
        return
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
WORK_DIR = CONTENT_ROOT / "w5_imatrix_work"
MODELS_DIR = CONTENT_ROOT / "w5_imatrix_models"
OUT_DIR = CONTENT_ROOT / "w5_imatrix_out"
HARD_TAR_LIMIT_BYTES = 40 * 1024 * 1024  # Strictly < 40 MiB
BIN_CACHE_SCHEMA = "orion-colab-bin-cache-v1"
LLAMA_BASE_COMMIT = "e300919"
PATCH_OVERLAY_DIRS = ("ggml", "src", "common", "include", "tools", "tests")
MAX_BF16_DIRECT_GIB = 85.0
REQUIRED_BINS = ("llama-imatrix", "llama-quantize", "llama-perplexity")

DEFAULT_BIN_CACHE_CANDIDATES = (
    CONTENT_ROOT / "orion_colab_bin_w5_sm120.tar.gz",
    CONTENT_ROOT / "orion_colab_bin_w5_sm90.tar.gz",
    CONTENT_ROOT / "orion_colab_bin_w5_sm80.tar.gz",
    CONTENT_ROOT / "orion_colab_bin_w5_sm89.tar.gz",
    CONTENT_ROOT / "orion_colab_bin_w5_native.tar.gz",
    CONTENT_ROOT / "out_w5_bin_cache_native.tar.gz",
    CONTENT_ROOT / "out_colab_bin_cache.tar.gz",
)
DEFAULT_PATCH_CANDIDATES = (
    CONTENT_ROOT / "orion_patches.tar.gz",
    CONTENT_ROOT / "orion_patches_w3_frozen.tar.gz",
    CONTENT_ROOT / "orion_wave3_patches.tar.gz",
)


@dataclass(frozen=True)
class ModelImatrixSpec:
    key: str
    display_name: str
    arch: str
    est_bf16_gib: float
    est_q8_gib: float
    default_quants: Tuple[str, ...]
    output_tensor_type: Optional[str]
    token_embd_type: Optional[str]
    bf16_gguf_repos: Tuple[Tuple[str, Tuple[str, ...]], ...]
    q8_gguf_repos: Tuple[Tuple[str, Tuple[str, ...]], ...]
    hf_safetensors_repos: Tuple[str, ...]
    upstream_imatrix_hint: Optional[Tuple[str, str]]
    requires_orion_patches: bool
    est_g4_minutes: float
    est_g4_cu: float


MODEL_CATALOG: Dict[str, ModelImatrixSpec] = {
    "lfm3": ModelImatrixSpec(
        key="lfm3",
        display_name="LFM3-1.7B",
        arch="lfm3",
        est_bf16_gib=3.4,
        est_q8_gib=1.8,
        default_quants=("Q4_K_M", "Q4_0"),
        output_tensor_type="Q6_K",
        token_embd_type="Q6_K",
        bf16_gguf_repos=(
            ("LiquidAI/LFM3-1.7B-GGUF", ("*BF16*.gguf", "*F16*.gguf")),
            ("unsloth/LFM3-1.7B-GGUF", ("*BF16*.gguf", "*F16*.gguf")),
        ),
        q8_gguf_repos=(
            ("LiquidAI/LFM3-1.7B-GGUF", ("*Q8_0*.gguf",)),
            ("unsloth/LFM3-1.7B-GGUF", ("*Q8_0*.gguf",)),
        ),
        hf_safetensors_repos=("LiquidAI/LFM3-1.7B-Base", "LiquidAI/LFM3-1.7B"),
        upstream_imatrix_hint=None,
        requires_orion_patches=False,
        est_g4_minutes=6.0,
        est_g4_cu=1.00,
    ),
    "gemma4-e2b": ModelImatrixSpec(
        key="gemma4-e2b",
        display_name="Gemma-4-E2B-IT",
        arch="gemma4",
        est_bf16_gib=9.2,
        est_q8_gib=5.0,
        default_quants=("Q4_K_M", "Q4_0"),
        output_tensor_type="Q6_K",
        token_embd_type="Q6_K",
        bf16_gguf_repos=(
            ("unsloth/gemma-4-E2B-it-GGUF", ("*BF16*.gguf", "*F16*.gguf")),
            ("ggml-org/gemma-4-E2B-it-GGUF", ("*BF16*.gguf", "*F16*.gguf")),
        ),
        q8_gguf_repos=(
            ("unsloth/gemma-4-E2B-it-GGUF", ("*Q8_0*.gguf",)),
        ),
        hf_safetensors_repos=("unsloth/gemma-4-E2B-it", "google/gemma-4-E2B-it"),
        upstream_imatrix_hint=("unsloth/gemma-4-E2B-it-GGUF", "*imatrix*.gguf"),
        requires_orion_patches=False,
        est_g4_minutes=8.5,
        est_g4_cu=1.42,
    ),
    "gemma4-26b": ModelImatrixSpec(
        key="gemma4-26b",
        display_name="Gemma-4-26B-A4B-IT",
        arch="gemma4",
        est_bf16_gib=52.0,
        est_q8_gib=27.8,
        default_quants=("Q4_K_M", "Q4_0"),
        output_tensor_type="Q6_K",
        token_embd_type="Q6_K",
        bf16_gguf_repos=(
            ("unsloth/gemma-4-26B-A4B-it-GGUF", ("*BF16*.gguf", "*F16*.gguf")),
            ("unsloth/gemma-4-26B-A4B-it-qat-GGUF", ("*BF16*.gguf", "*F16*.gguf")),
        ),
        q8_gguf_repos=(
            ("unsloth/gemma-4-26B-A4B-it-GGUF", ("*Q8_0*.gguf",)),
        ),
        hf_safetensors_repos=("unsloth/gemma-4-26B-A4B-it", "google/gemma-4-26B-A4B-it"),
        upstream_imatrix_hint=("unsloth/gemma-4-26B-A4B-it-GGUF", "*imatrix*.gguf"),
        requires_orion_patches=False,
        est_g4_minutes=18.5,
        est_g4_cu=3.08,
    ),
    "qwen36-35b": ModelImatrixSpec(
        key="qwen36-35b",
        display_name="Qwen3.6-35B-A3B",
        arch="qwen35moe",
        est_bf16_gib=70.0,
        est_q8_gib=37.4,
        default_quants=("Q4_K_S", "IQ4_XS"),
        output_tensor_type="Q6_K",
        token_embd_type="Q6_K",
        bf16_gguf_repos=(
            ("unsloth/Qwen3.6-35B-A3B-GGUF", ("*BF16*.gguf", "*F16*.gguf")),
        ),
        q8_gguf_repos=(
            ("unsloth/Qwen3.6-35B-A3B-GGUF", ("*Q8_0*.gguf",)),
        ),
        hf_safetensors_repos=("Qwen/Qwen3.6-35B-A3B", "unsloth/Qwen3.6-35B-A3B"),
        upstream_imatrix_hint=("unsloth/Qwen3.6-35B-A3B-GGUF", "imatrix_unsloth.gguf"),
        requires_orion_patches=False,
        est_g4_minutes=23.5,
        est_g4_cu=3.92,
    ),
    "inkling2": ModelImatrixSpec(
        key="inkling2",
        display_name="Inkling-2-Mini",
        arch="inkling2_loop",
        est_bf16_gib=62.0,
        est_q8_gib=33.0,
        default_quants=("Q4_K_M", "IQ4_XS"),
        output_tensor_type="Q6_K",
        token_embd_type="Q6_K",
        bf16_gguf_repos=(
            ("unsloth/Inkling-2-Mini-GGUF", ("*BF16*.gguf", "*F16*.gguf")),
        ),
        q8_gguf_repos=(
            ("unsloth/Inkling-2-Mini-GGUF", ("*Q8_0*.gguf",)),
        ),
        hf_safetensors_repos=("unsloth/Inkling-2-Mini",),
        upstream_imatrix_hint=("unsloth/Inkling-2-Mini-GGUF", "*imatrix*.gguf"),
        requires_orion_patches=True,
        est_g4_minutes=22.0,
        est_g4_cu=3.67,
    ),
}


# ---------------------------------------------------------------------------
# 2. Logging, Strict JSON & Hashing Helpers
# ---------------------------------------------------------------------------


def log(msg: str) -> None:
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}Z] {msg}", flush=True)


def write_strict_json(path: Path, payload: Any) -> None:
    """Serialize JSON with allow_nan=False so NaN/Infinity can never leak."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")


def sha256_file(path: Path, chunk_bytes: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run_logged_cmd(
    cmd: Sequence[str],
    *,
    cwd: Optional[Path] = None,
    env: Optional[Mapping[str, str]] = None,
    log_path: Optional[Path] = None,
    timeout: Optional[float] = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    merged_env = dict(os.environ)
    if env:
        merged_env.update(env)
    proc = subprocess.run(
        list(cmd),
        cwd=str(cwd) if cwd else None,
        env=merged_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        timeout=timeout,
        check=False,
    )
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(proc.stdout or "", encoding="utf-8")
    if check and proc.returncode != 0:
        tail = (proc.stdout or "")[-1800:]
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n--- TAIL ---\n{tail}")
    return proc


# ---------------------------------------------------------------------------
# 3. Anti-Contamination Disjointness Guard & Locked 9-Pillar 100% Mix
# ---------------------------------------------------------------------------

# Locked 9-pillar 100% domain weights (combined German = 14% + 8% = 22%).
CALIB_DOMAIN_WEIGHTS: Dict[str, int] = {
    "cs_code": 17,
    "de_prose": 14,
    "de_legal_fin": 8,
    "physics_math": 12,
    "biology_life": 11,
    "chem_eng": 10,
    "long_ctx_rag": 9,
    "json_agent": 10,
    "en_science": 9,
}
CALIB_DOMAINS: Tuple[str, ...] = tuple(CALIB_DOMAIN_WEIGHTS.keys())
assert sum(CALIB_DOMAIN_WEIGHTS.values()) == 100

STEM_SUBDOMAINS: Tuple[str, ...] = ("physics_math", "biology_life", "chem_eng")
DEFAULT_KLD_SPLITS: Tuple[str, ...] = (
    "combined",
    "de_prose",
    "de_legal_fin",
    "cs_code",
    "json_agent",
    "stem_science",
    "long_ctx_rag",
)

# Exact excerpts from ThinkPad P52 domain_bench.py & A/B evaluation prompts.
# Any calibration or KLD eval segment sharing an 8-word shingle with these is rejected.
P52_EVAL_SENTINEL_TEXTS: Tuple[str, ...] = (
    "Refactor this C++ helper to add an explicit null-pointer guard and keep the exact signature: "
    "struct RingSlot { float * ptr; int cap; int head; int tail; }; bool ring_push(RingSlot * r, float v)",
    "Extend compute_stats(xs) below to also return median and iqr while preserving all existing keys: "
    "def compute_stats(xs: list[float]) -> dict[str, float]: n = len(xs) mean = sum(xs) / n",
    "Erklaere in vier kurzen Absaetzen, warum Speicherbandbreite bei grossen "
    "Mixture-of-Experts-Sprachmodellen haeufig den groessten Engpass darstellt und "
    "wie geschicktes Caching sowie spekulative Dekodierung helfen koennen.",
    "Erstelle eine kompakte Checkliste fuer reproduzierbare Leistungs-Messungen "
    "auf einem Laptop mit Waermedrosselung, inklusive Aufwaermphase, Konfidenzintervallen "
    "und Ueberwachung der Taktfrequenzen.",
    "Emit a JSON tool call to run rooflab stats ab on baseline [10.8, 10.9, 10.8] "
    "and candidate [12.4, 12.5, 12.4] with dry_run=false.",
    "Extract structured hardware records from: ThinkPad P52 workstation uses a Quadro P1000 with "
    "4 GB VRAM at 82.39 GB/s; Desktop uses an RTX 3090 with 24 GB at 820 GB/s; "
    "Mini-PC Strix Halo uses Radeon 8060S with 112 GB UMA at 215 GB/s.",
    "Slice V8 implements native sm_61 GQA-grouped FlashAttention decode with hard register cap "
    "ncols<=4 and toggle ORION_DISABLE_V8_FATTN_GQA=1. Candidate 2 generalizes AVX2 Q8_0 "
    "All-Heads GQA FlashAttention to DK=DV=256 with toggle ORION_DISABLE_CPU_FA_Q8_D256=1",
)


def _normalize_words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def extract_word_shingles(text: str, k: int = 8) -> Set[Tuple[str, ...]]:
    words = _normalize_words(text)
    if len(words) < k:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + k]) for i in range(len(words) - k + 1)}


def build_p52_sentinel_shingles(k: int = 8) -> Set[Tuple[str, ...]]:
    shingles: Set[Tuple[str, ...]] = set()
    for s in P52_EVAL_SENTINEL_TEXTS:
        shingles.update(extract_word_shingles(s, k=k))
    return shingles


def check_text_disjoint(
    text: str,
    forbidden_shingles: Set[Tuple[str, ...]],
    k: int = 8,
) -> Tuple[bool, int]:
    """Return (is_disjoint, overlap_count) against forbidden k-word shingles."""
    if not text.strip():
        return False, 0
    sh = extract_word_shingles(text, k=k)
    overlap = len(sh & forbidden_shingles)
    return overlap == 0, overlap


def clamp_long_context_doc(text: str, max_chars: int = 24000) -> str:
    """Safely clamp long_ctx_rag documents to prevent OOM or chunk blowup while preserving structure."""
    if len(text) <= max_chars:
        return text
    head_len = int(max_chars * 0.65)
    tail_len = max_chars - head_len - 32
    return text[:head_len].rstrip() + "\n[... clamped_segment ...]\n" + text[-max(0, tail_len) :].lstrip()


# Rich, strictly disjoint 9-pillar calibration seed bank (offline-ready + HF-augmented on Colab).
CALIB_SEED_BANK: Dict[str, Tuple[str, ...]] = {
    "cs_code": (
        "import heapq\n"
        "from dataclasses import dataclass\n"
        "from typing import Dict, List, Tuple\n\n"
        "@dataclass(order=True)\n"
        "class EdgeState:\n"
        "    dist: float\n"
        "    node: str\n\n"
        "def shortest_paths(adj: Dict[str, List[Tuple[str, float]]], start: str) -> Dict[str, float]:\n"
        "    best: Dict[str, float] = {start: 0.0}\n"
        "    pq: List[EdgeState] = [EdgeState(0.0, start)]\n"
        "    while pq:\n"
        "        cur = heapq.heappop(pq)\n"
        "        if cur.dist > best.get(cur.node, float('inf')):\n"
        "            continue\n"
        "        for nxt, weight in adj.get(cur.node, ()):\n"
        "            if weight < 0.0:\n"
        "                raise ValueError('negative edge weight unsupported')\n"
        "            cand = cur.dist + weight\n"
        "            if cand < best.get(nxt, float('inf')):\n"
        "                best[nxt] = cand\n"
        "                heapq.heappush(pq, EdgeState(cand, nxt))\n"
        "    return best\n",
        "#include <algorithm>\n#include <cstdint>\n#include <stdexcept>\n#include <vector>\n\n"
        "class FenwickTree {\npublic:\n"
        "    explicit FenwickTree(size_t n) : bit_(n + 1, 0) {}\n"
        "    void add(size_t idx, int64_t delta) {\n"
        "        if (idx >= bit_.size() - 1) throw std::out_of_range(\"index\");\n"
        "        for (size_t i = idx + 1; i < bit_.size(); i += i & -i) {\n"
        "            bit_[i] += delta;\n"
        "        }\n"
        "    }\n"
        "    int64_t prefix_sum(size_t idx) const {\n"
        "        int64_t total = 0;\n"
        "        for (size_t i = std::min(idx + 1, bit_.size() - 1); i > 0; i -= i & -i) {\n"
        "            total += bit_[i];\n"
        "        }\n"
        "        return total;\n"
        "    }\nprivate:\n    std::vector<int64_t> bit_;\n};\n",
        "Systems Architecture Note: In out-of-order superscalar pipelines, a reorder buffer (ROB) "
        "decouples speculative execution from architectural commit. Register renaming eliminates false "
        "write-after-read and write-after-write hazards by mapping logical registers onto a larger "
        "physical register file. Memory disambiguation predicts load-store aliases across the store "
        "queue, flushing only the younger dependent instructions when a true address collision occurs.",
        "__global__ void saxpy_coalesced(int n, float alpha, const float* __restrict__ x, float* __restrict__ y) {\n"
        "    int tid = blockIdx.x * blockDim.x + threadIdx.x;\n"
        "    int stride = blockDim.x * gridDim.x;\n"
        "    for (int i = tid; i < n; i += stride) {\n"
        "        y[i] = fmaf(alpha, x[i], y[i]);\n"
        "    }\n"
        "}\n",
    ),
    "de_prose": (
        "Die moderne Wasserversorgung in mitteleuropaeischen Staedten beruht auf einem fein abgestimmten "
        "Zusammenspiel aus Grundwasserfoerderung, Uferfiltrat, Speicherbecken und automatisierter "
        "Qualitaetsueberwachung. Sensoren messen kontinuierlich Leitfaehigkeit, Truebung und pH-Wert, "
        "waehrend hydraulische Modelle Druckschwankungen im Rohrnetz vorhersagen und Leckagen fruehzeitig "
        "lokalisieren. Besonders waehrend laengerer Trockenperioden im Sommer gewinnt die intelligente "
        "Steuerung von Pumpstationen an Bedeutung, um Grundwasserleiter dauerhaft zu schonen.",
        "In der historischen Architekturforschung zeigt die Analyse mittelalterlicher Dachstuehle, wie "
        "Zimmerleute ohne metallische Verbindungsmittel enorme Spannweiten sicher ueberbrueckten. Durch "
        "Verzapfungen, Holznaegel und gestaffelte Sprengwerke wurden Schubkraefte gezielt in die "
        "Aussenmauern abgeleitet. Dendrochronologische Untersuchungen der verwendeten Eichenbalken "
        "erlauben heute eine jahrgenaue Datierung der Bauphasen und dokumentieren Handelswege.",
        "Bei der Entwicklung nachhaltiger Schienenfahrzeuge stehen Leichtbaukonstruktionen aus "
        "Aluminiumstrangpressprofilen sowie hocheffiziente Leistungselektronik auf Siliziumkarbid-Basis "
        "im Mittelpunkt. Durch Rekuperation wird ein erheblicher Teil der Bremsenergie in das Oberleitungsnetz "
        "zurueckgespeist. Aerodynamisch optimierte Kopfformen senken sowohl den Energiebedarf bei hohen "
        "Reisegeschwindigkeiten als auch die Schallemission entlang dicht besiedelter Trassen.",
    ),
    "de_legal_fin": (
        "Musterklausel Werkvertrag (Vertraulichkeit und Leistungsabnahme): Der Auftragnehmer verpflichtet "
        "sich, saemtliche im Rahmen der Projektbearbeitung erlangten Geschaefts- und Betriebsgeheimnisse "
        "streng vertraulich zu behandeln und ausschliesslich zur Erfuellung der vereinbarten Werkleistung "
        "zu verwenden. Die Abnahme erfolgt schriftlich binnen vierzehn Werktagen nach Uebergabe des "
        "vollstaendigen Pruefprotokolls, sofern keine wesentlichen Maengel gemass Paragraf 640 BGB vorliegen.",
        "Jahresabschlussanalyse und Liquiditaetssteuerung: Bei der Bewertung mittelstaendischer Industrieunternehmen "
        "stellt die dynamische Kennzahl des operativen Cashflows ein verlaesslicheres Signal dar als der "
        "rein bilanzielle Jahresueberschuss. Steigende Vorratsbestaende und verlaengerte Forderungslaufzeiten "
        "binden Umlaufvermoegen und koennen trotz positiver Umsatzrendite zu kurzfristigen Finanzierungsluecken "
        "fuehren. Eine rollierende Dreizehn-Wochen-Liquiditaetsplanung sichert die Zahlungsfaehigkeit fruehzeitig ab.",
        "Geschaeftskorrespondenz (Fristgerechte Maengelanzeige): Sehr geehrte Damen und Herren, bezugnehmend "
        "auf Ihre Lieferung vom 14. April (Lieferschein Nr. 48192) zeigen wir hiermit gemaess Paragraf 377 HGB "
        "eine Abweichung der gelieferten Isolierglas-Einheiten von der vereinbarten Spezifikation an. Wir bitten "
        "um verbindliche Mitteilung eines Termins zur kostenfreien Nachlieferung innerhalb von zehn Werktagen.",
    ),
    "physics_math": (
        "Thermodynamics and Statistical Mechanics: For a canonical ensemble of N non-interacting classical "
        "harmonic oscillators in thermal equilibrium at temperature T, the single-oscillator partition function "
        "is Z_1 = k_B T / (hbar * omega). By the equipartition theorem, the mean internal energy is "
        "U = -d(ln Z)/d(beta) = N k_B T, giving constant-volume heat capacity C_V = N k_B (in J/K). "
        "In the quantum regime where hbar * omega >> k_B T, C_V decays exponentially as (hbar*omega/k_B T)^2 * exp(-hbar*omega/k_B T).",
        "Theorem (Spectral Decomposition for Real Symmetric Matrices): Let A in R^{n x n} satisfy A^T = A. "
        "Then there exists an orthogonal matrix Q (Q^T Q = I) and a diagonal matrix Lambda = diag(lambda_1, ..., lambda_n) "
        "with real eigenvalues such that A = Q Lambda Q^T. Proof sketch: Since A is real symmetric, "
        "lambda v^* v = v^* A v = conj(lambda) v^* v implies Im(lambda) = 0; induction on v^perp completes the proof.",
        "Electrodynamics (Maxwell Equations in Matter): In a linear isotropic dielectric with permittivity "
        "epsilon = epsilon_r * epsilon_0 and permeability mu = mu_r * mu_0, the phase velocity of an "
        "electromagnetic plane wave is v_p = 1 / sqrt(mu * epsilon) = c / n, where refractive index n = sqrt(mu_r * epsilon_r). "
        "Poynting flux S = E x H carries time-averaged intensity <S> = (1/2) * n * epsilon_0 * c * E_0^2 in W/m^2.",
    ),
    "biology_life": (
        "Molecular Biology (Eukaryotic Transcription Regulation): RNA polymerase II initiation requires "
        "assembly of general transcription factors (TFIIA through TFIIH) at core promoter elements such as "
        "TATA boxes or Initiator motifs. Chromatin remodeling complexes (SWI/SNF) slide nucleosomes in an "
        "ATP-dependent manner, while histone acetyltransferases neutralize lysine positive charges on H3/H4 "
        "tails to relax chromatin compaction and permit enhancer-promoter looping via the Mediator complex.",
        "Cellular Biochemistry (Oxidative Phosphorylation): NADH dehydrogenase (Complex I) transfers two "
        "electrons from NADH to ubiquinone while pumping four protons across the inner mitochondrial membrane. "
        "The resulting proton-motive force delta_p = delta_psi - (2.3 RT / F) * delta_pH drives rotational "
        "catalysis in F_0F_1-ATP synthase, coupling H+ translocation through the c-ring to conformational "
        "changes in the alpha_3 beta_3 catalytic hexamer that synthesize ATP from ADP and inorganic phosphate.",
        "Neuroscience (Synaptic Long-Term Potentiation): High-frequency presynaptic firing releases glutamate "
        "onto postsynaptic AMPA receptors, depolarizing the dendritic spine sufficiently to expel extracellular "
        "Mg2+ ions blocking NMDA receptor channels. Subsequent Ca2+ influx activates CaMKII autophosphorylation, "
        "promoting trafficking of additional AMPA receptor subunits to the postsynaptic density and strengthening "
        "excitatory postsynaptic potentials for hours to days.",
    ),
    "chem_eng": (
        "Inorganic Chemistry & Electrochemistry: In a lithium-ion battery with a layered NMC811 cathode "
        "(LiNi_0.8Mn_0.1Co_0.1O_2) and graphite anode (C_6), charging extracts Li+ ions from the oxide lattice "
        "and intercalates them into graphite: LiMO_2 + C_6 <-> Li_{1-x}MO_2 + Li_xC_6. The open-circuit "
        "cell potential follows the Nernst equation E = E^0 - (RT / (nF)) * ln(Q), while solid-electrolyte "
        "interphase (SEI) passivation controls irreversible capacity fade and impedance growth over cycle life.",
        "Organic Synthesis & Reaction Kinetics: Base-catalyzed ester hydrolysis (saponification) proceeds via "
        "nucleophilic acyl substitution: R-COOR' + OH^- -> [R-C(O^-)(OH)(OR')] -> R-COOH + R'O^- -> R-COO^- + R'OH. "
        "The rate law v = k[ester][OH^-] is second-order overall, and the irreversible proton transfer from the "
        "carboxylic acid to the alkoxide leaving group drives the equilibrium quantitatively to completion.",
        "Power Electronics & Control Engineering: In a synchronous buck DC-DC converter operating in continuous "
        "conduction mode (CCM) at switching frequency f_sw = 250 kHz, the steady-state duty ratio is D = V_out / V_in. "
        "Peak-to-peak inductor ripple current equals delta_I_L = (V_in - V_out) * D / (L * f_sw). Selecting "
        "low-ESR ceramic output capacitors and a type-III PID compensator ensures phase margin above 55 degrees "
        "across load transients while keeping output voltage ripple below 15 mV.",
    ),
    "long_ctx_rag": (
        "=== MULTI-FILE OPERATIONS INCIDENT PACKET (DOC-ID: OPS-2026-091) ===\n"
        "[FILE 1/3: service_topology.yaml]\n"
        "region: eu-central-1\n"
        "services:\n"
        "  - name: ingest-gateway\n    replicas: 6\n    max_conn_pool: 120\n    timeout_ms: 850\n"
        "  - name: ledger-writer\n    replicas: 3\n    wal_fsync_mode: group_commit_5ms\n    disk_iops_cap: 18000\n"
        "  - name: query-cache\n    replicas: 4\n    eviction_policy: lfu_decay\n    memory_limit_gib: 32\n\n"
        "[FILE 2/3: rolling_deploy_log.txt]\n"
        "09:12:04Z INFO ingest-gateway v4.18.2 rollout started (canary=1/6)\n"
        "09:14:19Z WARN ledger-writer wal_queue_depth=412 fsync_p99_ms=38.4 (threshold=15.0)\n"
        "09:15:02Z WARN ingest-gateway retry_storm_detected upstream=ledger-writer backoff_jitter=disabled\n"
        "09:15:44Z ERROR ingest-gateway pool_exhausted active=120/120 dropped_requests=1842\n"
        "09:17:11Z INFO oncall enabled jittered exponential backoff (base=50ms, max=1600ms) and raised wal_group_commit to 10ms\n"
        "09:19:30Z INFO ledger-writer wal_queue_depth=18 fsync_p99_ms=6.2 error_rate=0.00%\n\n"
        "[FILE 3/3: postmortem_qa.md]\n"
        "Question: What two configuration defects combined to exhaust the ingest-gateway connection pool?\n"
        "Grounded Answer: First, ledger-writer hit fsync_p99_ms=38.4 ms against its 15.0 ms threshold under "
        "wal_fsync_mode=group_commit_5ms. Second, ingest-gateway had backoff_jitter=disabled, triggering a "
        "synchronized retry storm that filled all 120/120 pool slots and dropped 1,842 requests until jittered "
        "backoff and group_commit_10ms restored fsync_p99_ms to 6.2 ms.\n",
        "=== LONG TECHNICAL SPECIFICATION EXTRACT (SPEC-RF-440) ===\n"
        "Section 4.1 Thermal Envelope: The outdoor optical transceiver chassis shall maintain laser diode "
        "junction temperatures between 15 C and 65 C across ambient conditions from -30 C to +55 C. "
        "Passive finned aluminum heat sinks dissipate up to 24 W continuously; above 48 C internal ambient, "
        "the controller steps down auxiliary diagnostic telemetry from 10 Hz to 1 Hz to save 1.8 W.\n"
        "Section 4.2 Forward Error Correction: Optical links exceeding 40 km single-mode fiber enable "
        "RS(255,239) Reed-Solomon FEC with 6.69% line-rate overhead, providing 6.2 dB net coding gain at "
        "post-FEC BER <= 1e-12. Pre-FEC BER alarms trigger at 1e-4 (warning) and 5e-4 (protection switch).\n"
        "Section 4.3 Grounded Extraction Task: Summarize thermal power-shedding threshold and protection-switch "
        "BER trigger verbatim.\n"
        "Grounded Answer: Telemetry drops from 10 Hz to 1 Hz above 48 C internal ambient (saving 1.8 W); "
        "RS(255,239) protection switch triggers at pre-FEC BER 5e-4 (warning at 1e-4).\n",
    ),
    "json_agent": (
        '{"api_version":"2026-03","request_id":"req_91042","tool_call":{"name":"inventory.reserve_stock",'
        '"arguments":{"warehouse_code":"DE-HAM-02","sku_lines":[{"sku":"SENS-408","qty":12,"lot":"B2026Q1"},'
        '{"sku":"VALV-119","qty":4,"lot":"B2026Q2"}],"priority":"expedited","idempotency_key":"ord-7712-r1"}},'
        '"response":{"status":"reserved","hold_expires_utc":"2026-04-12T18:30:00Z","allocated_lines":2}}',
        '{"event_type":"telemetry.rollup","cluster":"eu-central-grid","window_sec":300,"metrics":['
        '{"node":"substation-04","voltage_kv":110.42,"load_mw":38.7,"freq_hz":50.004,"breaker_closed":true},'
        '{"node":"substation-09","voltage_kv":109.98,"load_mw":41.2,"freq_hz":49.998,"breaker_closed":true}],'
        '"alerts":[],"checksum_sha256":"9a4f8b2c1d0e7a6b5c4d3e2f1a0b9c8d"}',
        "| Module | Latency_p50_ms | Latency_p99_ms | Status |\n"
        "|---|---:|---:|---|\n"
        "| parser-v2 | 1.42 | 3.18 | PASS |\n"
        "| planner-dag | 4.85 | 9.60 | PASS |\n"
        "| cache-index | 0.61 | 1.24 | PASS |\n\n"
        "```diff\n--- a/config/limits.toml\n+++ b/config/limits.toml\n@@ -4,2 +4,2 @@\n"
        "-max_inflight = 64\n+max_inflight = 96\n timeout_ms = 2500\n```",
    ),
    "en_science": (
        "Deep-sea hydrothermal vents along mid-ocean ridges support complex ecosystems entirely independent "
        "of sunlight. Chemosynthetic bacteria oxidize hydrogen sulfide and methane dissolved in superheated "
        "mineral plumes to fix carbon into organic compounds. Giant tube worms and specialized bivalves "
        "thrive in sharp thermal gradients where volcanic fluid meets near-freezing abyssal water, "
        "providing planetary scientists with an analog for icy-moon ocean habitability.",
        "The transition from mechanical escapements to quartz oscillators transformed global timekeeping "
        "and celestial navigation in the twentieth century. Piezoelectric crystal resonators vibrate at "
        "remarkably stable frequencies when driven by low-power electronic circuits, shrinking drift from "
        "seconds per day to milliseconds per year. Optical lattice clocks now measure gravitational redshift "
        "across millimeter elevation differences, opening applications in relativistic geodesy.",
        "Urban forestry programs increasingly evaluate street trees not merely as aesthetic amenities but as "
        "measurable civic infrastructure. Canopy shade lowers asphalt surface temperatures during heat waves, "
        "root systems intercept stormwater runoff before it overwhelms combined sewers, and multi-species "
        "planting reduces vulnerability to invasive pests across multi-decade lifespans.",
    ),
}

# Strictly held-out 9-pillar KLD evaluation seed bank (ZERO shingle overlap with CALIB_SEED_BANK or P52).
KLD_EVAL_SEED_BANK: Dict[str, Tuple[str, ...]] = {
    "cs_code": (
        "from collections import deque\n"
        "from typing import Dict, Iterable, List\n\n"
        "def topological_sort(nodes: Iterable[str], edges: Iterable[tuple[str, str]]) -> List[str]:\n"
        "    indeg: Dict[str, int] = {n: 0 for n in nodes}\n"
        "    graph: Dict[str, List[str]] = {n: [] for n in indeg}\n"
        "    for src, dst in edges:\n"
        "        graph.setdefault(src, []).append(dst)\n"
        "        indeg.setdefault(src, 0)\n"
        "        indeg[dst] = indeg.get(dst, 0) + 1\n"
        "    q = deque(sorted(n for n, d in indeg.items() if d == 0))\n"
        "    order: List[str] = []\n"
        "    while q:\n"
        "        u = q.popleft()\n"
        "        order.append(u)\n"
        "        for v in graph.get(u, ()):\n"
        "            indeg[v] -= 1\n"
        "            if indeg[v] == 0:\n"
        "                q.append(v)\n"
        "    if len(order) != len(indeg):\n"
        "        raise ValueError('cycle detected in directed graph')\n"
        "    return order\n",
        "#include <cstddef>\n#include <cstdint>\n#include <span>\n\n"
        "uint32_t crc32_ieee(std::span<const uint8_t> data) {\n"
        "    uint32_t crc = 0xFFFFFFFFu;\n"
        "    for (uint8_t byte : data) {\n"
        "        crc ^= static_cast<uint32_t>(byte);\n"
        "        for (int bit = 0; bit < 8; ++bit) {\n"
        "            uint32_t mask = -(crc & 1u);\n"
        "            crc = (crc >> 1) ^ (0xEDB88320u & mask);\n"
        "        }\n"
        "    }\n"
        "    return ~crc;\n"
        "}\n",
    ),
    "de_prose": (
        "Der Ausbau kommunaler Fernwaermenetze erfordert eine langfristige Abstimmung zwischen "
        "Geothermiebohrungen, industrieller Abwaermenutzung und der Sanierung aelterer Wohngebaeude. "
        "Niedrigere Vorlauftemperaturen reduzieren Waermeverluste in den Verteilleitungen erheblich, "
        "setzen jedoch hydraulisch abgeglichene Heizkoerper und gut gedaemmte Fassaden voraus.",
        "In alpinen Nationalparks erfassen Biologen seit Jahrzehnten die Hoehenwanderung lichtliebender "
        "Pflanzenarten entlang fester Beobachtungsflaechen. Steigende Jahresmitteltemperaturen verkuerzen "
        "die Schneedeckendauer, wodurch konkurrenzstarke Graeser aus tieferen Lagen allmaehlich in "
        "ehemals karge Felsfluren vordringen.",
    ),
    "de_legal_fin": (
        "Darlehensvertrag und Zinsbindungsfrist: Fuer das endfaellige Investitionsdarlehen ueber "
        "450.000 EUR wird ein gebundener Sollzinssatz von 3,85 Prozent p.a. fuer die Dauer von zehn "
        "Jahren vereinbart. Sondertilgungen bis zu fuenf Prozent der urspruenglichen Darlehenssumme "
        "pro Kalenderjahr sind kostenfrei zulaessig; bei vorzeitiger Gesamtabloesung berechnet die "
        "Kreditgeberin eine Vorfaelligkeitsentschaedigung nach der Aktiv-Passiv-Methode.",
        "Datenschutzrechtliche Auftragsverarbeitung (Art. 28 DSGVO): Der Auftragsverarbeiter "
        "dokumentiert technische und organisatorische Massnahmen zur Zugangskontrolle, Verschluesselung "
        "ruhender Datentraeger sowie revisionssicherer Protokollierung und unterrichtet den "
        "Verantwortlichen unverzueglich ueber meldepflichtige Schutzverletzungen.",
    ),
    "physics_math": (
        "Quantum Mechanics (Particle in a 1D Infinite Square Well): A particle of mass m confined to "
        "0 < x < L has normalized stationary states psi_n(x) = sqrt(2/L) * sin(n * pi * x / L) with "
        "discrete energy eigenvalues E_n = (n^2 * pi^2 * hbar^2) / (2 * m * L^2) for n = 1, 2, 3, ... "
        "Transition photon wavelength between levels n=2 and n=1 satisfies lambda = hc / (E_2 - E_1).",
        "Probability Theory (Poisson Process): If arrivals follow a homogeneous Poisson process with rate "
        "lambda > 0, inter-arrival times T_i are independent Exp(lambda) random variables, and the waiting "
        "time S_k = T_1 + ... + T_k follows a Gamma(k, lambda) distribution with mean k/lambda and variance k/lambda^2.",
    ),
    "biology_life": (
        "Genetics & CRISPR-Cas9 Editing: Guided by a 20-nucleotide spacer RNA adjacent to a 5'-NGG-3' "
        "protospacer adjacent motif (PAM), SpCas9 introduces a blunt double-strand break three base pairs "
        "upstream of the PAM via its HNH and RuvC nuclease domains. Mammalian cells repair the lesion "
        "predominantly by error-prone non-homologous end joining (NHEJ) or templated homology-directed repair.",
        "Immunology (Adaptive Humoral Response): Naive B lymphocytes recognizing cognate antigen via "
        "membrane-bound IgM/IgD internalize peptide fragments for MHC class II presentation to follicular "
        "helper T cells. Germinal center affinity maturation combines somatic hypermutation by AID with "
        "class-switch recombination to generate high-affinity IgG secreting plasma cells and memory B cells.",
    ),
    "chem_eng": (
        "Chemical Engineering (Distillation Column Design): In binary ideal vapor-liquid equilibrium obeying "
        "Raoult's Law with constant relative volatility alpha, the McCabe-Thiele graphical method steps between "
        "the equilibrium curve y = alpha*x / (1 + (alpha - 1)*x) and the rectifying/stripping operating lines "
        "to determine the minimum reflux ratio R_min and theoretical stage count N_t.",
        "Semiconductor Device Physics: In an enhancement-mode n-channel MOSFET operating in saturation "
        "(V_DS >= V_GS - V_th), drain current follows I_D = (1/2) * mu_n * C_ox * (W/L) * (V_GS - V_th)^2 * (1 + lambda_ch * V_DS). "
        "Transconductance g_m = dI_D / dV_GS = sqrt(2 * mu_n * C_ox * (W/L) * I_D) sets small-signal voltage gain.",
    ),
    "long_ctx_rag": (
        "=== ARCHIVED AUDIT DOSSIER (REF-AUD-2026-17) ===\n"
        "[EXCERPT A: storage_policy.conf]\n"
        "snapshot_retention_days = 45\n"
        "cold_tier_transition_days = 14\n"
        "erasure_coding_stripe = rs_8_3\n"
        "scrub_interval_hours = 168\n\n"
        "[EXCERPT B: quarterly_scrub_report.log]\n"
        "2026-03-01T02:00:00Z rack-03 verified 184,320 chunks checksum_errors=0 latent_sectors=0\n"
        "2026-03-08T02:00:00Z rack-07 verified 184,320 chunks checksum_errors=2 auto_repaired=2 stripe=rs_8_3\n"
        "2026-03-15T02:00:00Z rack-07 disk_slot_11 smart_reallocated=48 action=scheduled_proactive_swap\n\n"
        "[EXCERPT C: Grounded Verification Question]\n"
        "Question: Which rack experienced checksum errors and how were they resolved?\n"
        "Answer: rack-07 logged checksum_errors=2 on 2026-03-08, both auto_repaired via rs_8_3 erasure coding, "
        "followed by scheduled_proactive_swap of disk_slot_11 when smart_reallocated reached 48.\n",
    ),
    "json_agent": (
        '{"tool":"shipping.quote_parcel","version":"1.4","payload":{"origin_postal":"80331",'
        '"dest_postal":"20095","weight_grams":2450,"dimensions_cm":[35,25,18],"insured_eur":180.0},'
        '"result":{"carrier":"dhl_business","price_eur":7.49,"transit_days":2,"carbon_neutral":true}}',
        '{"workflow":"db.migrate_schema","change_id":"mig_2026_041","dry_run_mode":"validate_only",'
        '"tables":["invoices","line_items"],"steps":[{"op":"add_column","table":"invoices",'
        '"column":"vat_jurisdiction","type":"varchar(16)","nullable":false,"default":"DE"}]}',
    ),
    "en_science": (
        "Seismology & Earth Interior: Shear waves (S-waves) cannot propagate through fluids because liquids "
        "lack shear modulus, creating a sharp seismic shadow zone beyond 104 degrees epicentral distance "
        "that first demonstrated the molten state of Earth's outer iron-nickel core.",
        "Atmospheric Physics: Stratospheric ozone absorbs solar ultraviolet radiation between 200 nm and "
        "315 nm via the Chapman photodissociation cycle, producing the temperature inversion above the "
        "tropopause that dynamically suppresses vertical convection into the stratosphere.",
    ),
}


# Fast Parquet-only permissive HF streaming specs (ZERO camel-ai/*.zip 20k-file archive repos!).
HF_SHUFFLE_BUFFER_SIZE: int = 256
HF_PER_DATASET_TIMEOUT_S: float = 25.0

HF_DOMAIN_SPECS: Dict[str, Tuple[Tuple[str, Optional[str], str, str], ...]] = {
    "cs_code": (
        ("iamtarun/python_code_instructions_18k_alpaca", None, "train", "output"),
        ("ise-uiuc/Magicoder-Evol-Instruct-110K", None, "train", "response"),
        ("m-a-p/CodeFeedback-Filtered-Instruction", None, "train", "answer"),
    ),
    "de_prose": (
        ("wikimedia/wikipedia", "20231101.de", "train", "text"),
        ("FreedomIntelligence/alpaca-gpt4-deutsch", None, "train", "output"),
        ("mayflowergmbh/oasst_de", None, "train", "text"),
    ),
    "de_legal_fin": (
        ("DiscoResearch/germanrag", None, "train", "contexts"),
        ("wikimedia/wikipedia", "20231101.de", "train", "text"),
        ("FreedomIntelligence/alpaca-gpt4-deutsch", None, "train", "output"),
    ),
    "physics_math": (
        ("allenai/sciq", None, "train", "support"),
        ("meta-math/MetaMathQA", None, "train", "response"),
        ("openai/gsm8k", "main", "train", "answer"),
        ("TIGER-Lab/WebInstructSub", None, "train", "answer"),
    ),
    "biology_life": (
        ("qiaojin/PubMedQA", "pqa_artificial", "train", "long_answer"),
        ("allenai/sciq", None, "validation", "support"),
        ("TIGER-Lab/WebInstructSub", None, "train", "answer"),
    ),
    "chem_eng": (
        ("allenai/sciq", None, "test", "support"),
        ("TIGER-Lab/WebInstructSub", None, "train", "answer"),
        ("HuggingFaceH4/ultrachat_200k", None, "train_sft", "messages"),
    ),
    "long_ctx_rag": (
        ("DiscoResearch/germanrag", None, "train", "contexts"),
        ("rajpurkar/squad_v2", None, "train", "context"),
        ("HuggingFaceH4/ultrachat_200k", None, "train_sft", "messages"),
    ),
    "json_agent": (
        ("NousResearch/hermes-function-calling-v1", None, "train", "conversations"),
        ("glaiveai/glaive-function-calling-v2", None, "train", "chat"),
    ),
    "en_science": (
        ("Salesforce/wikitext", "wikitext-2-raw-v1", "train", "text"),
        ("wikimedia/wikipedia", "20231101.en", "train", "text"),
        ("HuggingFaceH4/ultrachat_200k", None, "train_sft", "messages"),
    ),
}


def _extract_hf_field_text(val: Any) -> str:
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, list):
        parts: List[str] = []
        for item in val[:8]:
            if isinstance(item, str):
                s = item.strip()
                if s:
                    parts.append(s)
            elif isinstance(item, Mapping):
                ct = str(item.get("content") or item.get("value") or item.get("text") or "").strip()
                if ct:
                    parts.append(ct)
        if parts:
            return "\n\n".join(parts).strip()
        return json.dumps(val, ensure_ascii=False).strip()
    if isinstance(val, Mapping):
        return json.dumps(val, ensure_ascii=False).strip()
    return ""


def _try_fetch_hf_domain_samples(
    domain: str,
    max_docs: int = 80,
    long_ctx_clamp: int = 24000,
    *,
    per_dataset_timeout_s: float = HF_PER_DATASET_TIMEOUT_S,
    shuffle_buffer_size: int = HF_SHUFFLE_BUFFER_SIZE,
    seed: int = 42,
    dataset_loader: Optional[Any] = None,
) -> List[str]:
    """Fast Parquet-only open HF streaming augmentation with strict <=25s per-dataset timeout."""
    if dataset_loader is None:
        try:
            from datasets import load_dataset as dataset_loader  # type: ignore
        except Exception:
            return []

    collected: List[str] = []
    min_len = 800 if domain == "long_ctx_rag" else 200
    max_len = long_ctx_clamp if domain == "long_ctx_rag" else 6000
    timeout_s = max(0.01, float(per_dataset_timeout_s))
    buf_sz = max(1, min(256, int(shuffle_buffer_size)))
    token = os.environ.get("HF_TOKEN") or None
    t_dom = time.monotonic()

    for idx_repo, (repo, cfg, split, field) in enumerate(HF_DOMAIN_SPECS.get(domain, ())):
        if len(collected) >= max_docs:
            break
        t_ds = time.monotonic()
        seen = 0
        max_scan = max(max_docs * 8, 256)
        try:
            ds = dataset_loader(repo, cfg, split=split, streaming=True, token=token)
            if hasattr(ds, "shuffle"):
                ds = ds.shuffle(seed=seed + idx_repo * 17, buffer_size=buf_sz)
            for row in ds:
                seen += 1
                if (time.monotonic() - t_ds) > timeout_s:
                    log(
                        f"[Corpus] Dataset {repo} hit {timeout_s:.1f}s timeout "
                        f"({len(collected)}/{max_docs} for {domain}); advancing"
                    )
                    break
                val = row.get(field) if isinstance(row, Mapping) else None
                cleaned = _extract_hf_field_text(val)
                if not cleaned:
                    if seen >= max_scan:
                        break
                    continue
                if domain == "long_ctx_rag" and len(cleaned) > max_len:
                    cleaned = clamp_long_context_doc(cleaned, max_chars=max_len)
                if min_len <= len(cleaned) <= max_len:
                    collected.append(cleaned)
                    if len(collected) >= max_docs:
                        break
                if seen >= max_scan:
                    break
        except Exception as exc:
            log(f"[Corpus] HF fallback note ({domain}/{repo}): {exc}")

    log(f"[Corpus] Bucket {domain}: {len(collected)}/{max_docs} HF docs in {time.monotonic() - t_dom:.1f}s")
    return collected


def _weighted_interleave(
    docs_by_domain: Mapping[str, Sequence[str]],
    weights: Mapping[str, int],
) -> List[str]:
    """Deficit-scheduled interleaving preserving exact domain proportions across prefixes."""
    cursors = {d: 0 for d in weights}
    emitted_chars = {d: 0 for d in weights}
    total_emitted = 0
    ordered: List[str] = []
    total_w = float(sum(weights.values()))

    while True:
        best_dom: Optional[str] = None
        best_deficit = -1e18
        for d, w in weights.items():
            dlist = docs_by_domain.get(d) or ()
            if cursors[d] >= len(dlist):
                continue
            target_frac = float(w) / total_w
            actual_frac = (float(emitted_chars[d]) / float(total_emitted)) if total_emitted > 0 else 0.0
            deficit = target_frac - actual_frac
            if deficit > best_deficit:
                best_deficit = deficit
                best_dom = d
        if best_dom is None:
            break
        doc = docs_by_domain[best_dom][cursors[best_dom]]
        cursors[best_dom] += 1
        emitted_chars[best_dom] += len(doc)
        total_emitted += len(doc)
        ordered.append(doc)
    return ordered


def assemble_corpora(
    out_dir: Path,
    *,
    target_total_calib_chars: int = 360000,
    target_eval_chars_per_domain: int = 12000,
    long_ctx_clamp_chars: int = 24000,
    enable_hf_augmentation: bool = True,
) -> Dict[str, Any]:
    """Assemble locked 9-pillar 100% calibration corpus & strictly disjoint held-out KLD eval splits."""
    out_dir.mkdir(parents=True, exist_ok=True)
    p52_shingles = build_p52_sentinel_shingles(k=8)

    # Fetch HF augmentation ONCE per pillar (disjointly split between calib and eval) to avoid duplicate streaming.
    hf_by_domain: Dict[str, List[str]] = {}
    if enable_hf_augmentation:
        for dom in CALIB_DOMAINS:
            hf_by_domain[dom] = _try_fetch_hf_domain_samples(
                dom,
                max_docs=90,
                long_ctx_clamp=long_ctx_clamp_chars,
                per_dataset_timeout_s=HF_PER_DATASET_TIMEOUT_S,
                shuffle_buffer_size=HF_SHUFFLE_BUFFER_SIZE,
            )

    # First assemble held-out KLD eval across all 9 pillars so calibration can NEVER overlap eval.
    eval_docs_by_domain: Dict[str, List[str]] = {}
    eval_shingles: Set[Tuple[str, ...]] = set()
    rejected_p52 = 0
    rejected_cross = 0

    for dom in CALIB_DOMAINS:
        docs: List[str] = []
        pool = list(KLD_EVAL_SEED_BANK[dom])
        hf_extra = hf_by_domain.get(dom, [])
        if hf_extra:
            pool.extend(hf_extra[len(hf_extra) // 2 :])
        total_chars = 0
        idx = 0
        while total_chars < target_eval_chars_per_domain and pool:
            base = pool[idx % len(pool)]
            cand = base if idx < len(pool) else f"[eval_block_{dom}_{idx}]\n{base}"
            if dom == "long_ctx_rag":
                cand = clamp_long_context_doc(cand, max_chars=long_ctx_clamp_chars)
            ok_p52, _ = check_text_disjoint(cand, p52_shingles, k=8)
            if not ok_p52:
                rejected_p52 += 1
                idx += 1
                if idx > len(pool) * 4:
                    break
                continue
            docs.append(cand)
            eval_shingles.update(extract_word_shingles(cand, k=8))
            total_chars += len(cand)
            idx += 1
        eval_docs_by_domain[dom] = docs

    forbidden_for_calib = p52_shingles | eval_shingles
    calib_docs_by_domain: Dict[str, List[str]] = {}
    for dom, weight in CALIB_DOMAIN_WEIGHTS.items():
        dom_target_chars = max(1200, int(round(target_total_calib_chars * (weight / 100.0))))
        docs = []
        pool = list(CALIB_SEED_BANK[dom])
        hf_extra = hf_by_domain.get(dom, [])
        if hf_extra:
            pool.extend(hf_extra[: max(1, len(hf_extra) // 2)])
        total_chars = 0
        idx = 0
        while total_chars < dom_target_chars and pool:
            base = pool[idx % len(pool)]
            cand = base if idx < len(pool) else f"[calib_block_{dom}_{idx}]\n{base}"
            if dom == "long_ctx_rag":
                cand = clamp_long_context_doc(cand, max_chars=long_ctx_clamp_chars)
            ok_p52, _ = check_text_disjoint(cand, p52_shingles, k=8)
            if not ok_p52:
                rejected_p52 += 1
                idx += 1
                if idx > len(pool) * 6:
                    break
                continue
            ok_all, _ = check_text_disjoint(cand, forbidden_for_calib, k=8)
            if not ok_all:
                rejected_cross += 1
                idx += 1
                if idx > len(pool) * 6:
                    break
                continue
            docs.append(cand)
            total_chars += len(cand)
            idx += 1
        calib_docs_by_domain[dom] = docs

    interleaved_calib = _weighted_interleave(calib_docs_by_domain, CALIB_DOMAIN_WEIGHTS)
    calib_text = "\n\n".join(interleaved_calib) + "\n"
    calib_path = out_dir / "universal_9pillar_calib.txt"
    calib_path.write_text(calib_text, encoding="utf-8")

    # Build held-out KLD eval files: each individual pillar + stem_science aggregate + combined 9-pillar weighted.
    eval_paths: Dict[str, Path] = {}
    eval_sha256: Dict[str, str] = {}
    for dom in CALIB_DOMAINS:
        txt = "\n\n".join(eval_docs_by_domain[dom]) + "\n"
        p = out_dir / f"kld_eval_{dom}.txt"
        p.write_text(txt, encoding="utf-8")
        eval_paths[dom] = p
        eval_sha256[dom] = sha256_text(txt)

    stem_weights = {d: CALIB_DOMAIN_WEIGHTS[d] for d in STEM_SUBDOMAINS}
    stem_txt = "\n\n".join(_weighted_interleave({d: eval_docs_by_domain[d] for d in STEM_SUBDOMAINS}, stem_weights)) + "\n"
    stem_path = out_dir / "kld_eval_stem_science.txt"
    stem_path.write_text(stem_txt, encoding="utf-8")
    eval_paths["stem_science"] = stem_path
    eval_sha256["stem_science"] = sha256_text(stem_txt)

    combined_eval_txt = "\n\n".join(_weighted_interleave(eval_docs_by_domain, CALIB_DOMAIN_WEIGHTS)) + "\n"
    combined_eval_path = out_dir / "kld_eval_combined.txt"
    combined_eval_path.write_text(combined_eval_txt, encoding="utf-8")
    eval_paths["combined"] = combined_eval_path
    eval_sha256["combined"] = sha256_text(combined_eval_txt)

    # Hard final verification: ZERO overlap between calib vs P52, eval vs P52, calib vs eval!
    ok_c_p52, ov_c_p52 = check_text_disjoint(calib_text, p52_shingles, k=8)
    ok_e_p52, ov_e_p52 = check_text_disjoint(combined_eval_txt, p52_shingles, k=8)
    ok_c_e, ov_c_e = check_text_disjoint(calib_text, extract_word_shingles(combined_eval_txt, k=8), k=8)
    if not (ok_c_p52 and ok_e_p52 and ok_c_e):
        raise RuntimeError(
            f"CONTAMINATION_DETECTED: calib_vs_p52={ov_c_p52}, eval_vs_p52={ov_e_p52}, calib_vs_eval={ov_c_e}"
        )

    calib_chars = {d: sum(len(x) for x in calib_docs_by_domain[d]) for d in CALIB_DOMAINS}
    tot_calib_chars = max(1, sum(calib_chars.values()))
    calib_shares_pct = {d: round(100.0 * calib_chars[d] / tot_calib_chars, 2) for d in CALIB_DOMAINS}
    german_combined_pct = round(calib_shares_pct["de_prose"] + calib_shares_pct["de_legal_fin"], 2)

    return {
        "calib_path": str(calib_path),
        "calib_sha256": sha256_text(calib_text),
        "calib_bytes": len(calib_text.encode("utf-8")),
        "target_weights_pct": dict(CALIB_DOMAIN_WEIGHTS),
        "calib_domain_chars": calib_chars,
        "calib_domain_shares_pct": calib_shares_pct,
        "german_combined_share_pct": german_combined_pct,
        "eval_paths": {k: str(v) for k, v in eval_paths.items()},
        "eval_sha256": eval_sha256,
        "disjointness_verified": True,
        "overlaps": {"calib_vs_p52": 0, "eval_vs_p52": 0, "calib_vs_eval": 0},
        "filtered_candidates": {"p52_rejected": rejected_p52, "cross_split_rejected": rejected_cross},
        "hf_augmentation_enabled": bool(enable_hf_augmentation),
    }


# ---------------------------------------------------------------------------
# 4. GPU Detection, Binary Discovery & Native Fallback CUDA Build
# ---------------------------------------------------------------------------


def probe_gpu_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "name": "unknown",
        "vram_mib": 0,
        "vram_gib": 0.0,
        "compute_cap": "0.0",
        "cuda_arch_digits": "80",
        "cuda_arch": "sm_80",
    }
    try:
        res = run_logged_cmd(
            ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
            check=True,
        )
        parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
        vram_mib = int(float(parts[1]))
        digits = parts[2].replace(".", "")
        info.update({
            "name": parts[0],
            "vram_mib": vram_mib,
            "vram_gib": round(vram_mib / 1024.0, 2),
            "compute_cap": parts[2],
            "cuda_arch_digits": digits,
            "cuda_arch": f"sm_{digits}",
        })
    except Exception as exc:
        log(f"WARNING: nvidia-smi probe failed: {exc}")
    return info


def select_reference_precision(spec: ModelImatrixSpec, vram_gib: float) -> Tuple[str, str]:
    """Select BF16/F16 reference when <= 85 GiB and fits GPU VRAM (+4 GiB headroom), else Q8_0."""
    if spec.est_bf16_gib <= MAX_BF16_DIRECT_GIB and (vram_gib <= 0.0 or vram_gib >= spec.est_bf16_gib + 4.0):
        return "BF16", f"bf16_fits_vram({spec.est_bf16_gib:.1f}GiB<={vram_gib:.1f}GiB)"
    if spec.est_bf16_gib > MAX_BF16_DIRECT_GIB:
        return "Q8_0", f"bf16_exceeds_85gib_cap({spec.est_bf16_gib:.1f}GiB)"
    return "Q8_0", f"vram_headroom_fallback({spec.est_bf16_gib:.1f}GiB>{vram_gib:.1f}GiB-4)"


def safe_extract_tar(tar_path: Path, dest_dir: Path) -> List[Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    extracted: List[Path] = []
    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf.getmembers():
            rel = Path(member.name)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Unsafe tar member path: {member.name}")
            out_path = (dest_dir / rel).resolve()
            if not str(out_path).startswith(str(dest_resolved) + os.sep) and out_path != dest_resolved:
                raise ValueError(f"Tar member escapes destination: {member.name}")
            if member.isdir():
                out_path.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                out_path.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is not None:
                    with src, out_path.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    extracted.append(out_path)
    return extracted


def discover_cached_imatrix_binaries(
    candidates: Sequence[Path],
    dest_dir: Path,
    cuda_arch_digits: str,
) -> Tuple[Optional[Dict[str, Path]], Dict[str, Any]]:
    """Discover a matching sm_XX CT-1 bin cache containing all 3 required binaries."""
    sm_tag = f"sm{cuda_arch_digits}"
    ordered = sorted(
        [p for p in candidates if p.is_file()],
        key=lambda p: (0 if sm_tag in p.name.lower() else 1, p.name),
    )
    for tar_path in ordered:
        sub = dest_dir / f"cache_{tar_path.stem}"
        try:
            safe_extract_tar(tar_path, sub)
        except Exception as exc:
            log(f"[BinCache] Skipping invalid tar {tar_path.name}: {exc}")
            continue
        root = sub / "orion_colab_bin_cache"
        man_path = root / "manifest.json"
        if not man_path.is_file():
            continue
        man = json.loads(man_path.read_text(encoding="utf-8"))
        if man.get("schema_version") != BIN_CACHE_SCHEMA:
            continue
        if str(man.get("cuda_arch_digits", "")) != str(cuda_arch_digits):
            continue
        root_res = root.resolve()
        for rel_s, meta in (man.get("files") or {}).items():
            if meta.get("is_symlink") and meta.get("link_target"):
                rel_p = Path(str(rel_s))
                target_raw = str(meta["link_target"])
                target_p = Path(target_raw)
                if rel_p.is_absolute() or ".." in rel_p.parts:
                    raise ValueError(f"Unsafe symlink destination path in manifest: {rel_s!r}")
                if target_p.is_absolute() or ".." in target_p.parts:
                    raise ValueError(f"Unsafe symlink target in manifest: {target_raw!r}")
                lp = root / rel_p
                lp_parent_res = lp.parent.resolve()
                if not lp_parent_res.is_relative_to(root_res):
                    raise ValueError(f"Symlink parent escapes cache root: {rel_s!r}")
                if not (lp_parent_res / target_p).resolve().is_relative_to(root_res):
                    raise ValueError(f"Symlink target escapes cache root: {target_raw!r}")
                if not lp.exists() and not lp.is_symlink():
                    lp.parent.mkdir(parents=True, exist_ok=True)
                    os.symlink(target_raw, lp)
        bins: Dict[str, Path] = {}
        ok = True
        for bname in REQUIRED_BINS:
            bp = root / "bin" / bname
            if not bp.is_file():
                ok = False
                break
            bp.chmod(bp.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            bins[bname] = bp
        if ok:
            return bins, {
                "source": "prebuilt_bin_cache",
                "cache_tar": str(tar_path),
                "cuda_arch": f"sm_{cuda_arch_digits}",
            }
    return None, {"source": "none", "reason": "no_matching_sm_cache_with_all_3_tools"}


def build_imatrix_tools_native(
    work_dir: Path,
    logs_dir: Path,
    cuda_arch_digits: str,
    patch_tar: Optional[Path] = None,
) -> Tuple[Dict[str, Path], Dict[str, Any]]:
    """Build ONLY llama-imatrix, llama-quantize, llama-perplexity cleanly for native sm_XX."""
    src_dir = work_dir / "llama.cpp"
    build_dir = src_dir / "build"
    if not src_dir.is_dir():
        run_logged_cmd(
            ["git", "clone", "--depth", "200", "https://github.com/ggml-org/llama.cpp.git", str(src_dir)],
            log_path=logs_dir / "git_clone.log",
            timeout=240.0,
        )
        run_logged_cmd(["git", "checkout", LLAMA_BASE_COMMIT], cwd=src_dir, log_path=logs_dir / "git_checkout.log")

    patch_applied = False
    if patch_tar and patch_tar.is_file():
        pdir = work_dir / "orion_patches_extracted"
        safe_extract_tar(patch_tar, pdir)
        for ov in PATCH_OVERLAY_DIRS:
            src_ov = pdir / ov
            if src_ov.is_dir():
                shutil.copytree(src_ov, src_dir / ov, dirs_exist_ok=True)
                patch_applied = True
        for pf in sorted(pdir.glob("*.patch")):
            res = run_logged_cmd(["git", "apply", "--check", str(pf)], cwd=src_dir, check=False)
            if res.returncode == 0:
                run_logged_cmd(["git", "apply", str(pf)], cwd=src_dir, check=True)
                patch_applied = True

    t0 = time.monotonic()
    cmake_cmd = [
        "cmake",
        "-B",
        str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DGGML_CUDA=ON",
        f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch_digits}",
        "-DGGML_OPENMP=ON",
        "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_EXAMPLES=OFF",
        "-DLLAMA_BUILD_SERVER=OFF",
    ]
    run_logged_cmd(cmake_cmd, cwd=src_dir, log_path=logs_dir / "cmake_configure.log", timeout=180.0)
    ncpu = max(2, os.cpu_count() or 4)
    run_logged_cmd(
        ["cmake", "--build", str(build_dir), "--target", *REQUIRED_BINS, "-j", str(ncpu)],
        cwd=src_dir,
        log_path=logs_dir / "cmake_build.log",
        timeout=600.0,
    )
    elapsed = round(time.monotonic() - t0, 2)
    bins: Dict[str, Path] = {}
    for bname in REQUIRED_BINS:
        bp = build_dir / "bin" / bname
        if not bp.is_file():
            raise RuntimeError(f"Expected built binary missing: {bp}")
        bins[bname] = bp
    return bins, {
        "source": "native_cuda_build",
        "cuda_arch": f"sm_{cuda_arch_digits}",
        "base_commit": LLAMA_BASE_COMMIT,
        "patch_applied": patch_applied,
        "build_elapsed_s": elapsed,
        "convert_script": str(src_dir / "convert_hf_to_gguf.py"),
    }


# ---------------------------------------------------------------------------
# 5. GGUF v3 imatrix Inspector & llama-perplexity KLD Output Parser
# ---------------------------------------------------------------------------


_MAX_IMATRIX_STR_LEN = 1_048_576
_MAX_IMATRIX_KEY_LEN = 4096
_MAX_IMATRIX_ARRAY_LEN = 1_000_000
_MAX_IMATRIX_ARRAY_DEPTH = 8
_MAX_IMATRIX_KV_COUNT = 65_536
_MAX_IMATRIX_TENSOR_COUNT = 131_072
_MAX_IMATRIX_NDIMS = 16


def inspect_imatrix_gguf(path: Path) -> Dict[str, Any]:
    """Read GGUF v3 header of an .imatrix.gguf file without external dependencies."""
    if not path.is_file():
        raise FileNotFoundError(f"imatrix GGUF missing: {path}")
    size_bytes = path.stat().st_size
    if size_bytes < 24:
        raise ValueError(f"imatrix GGUF truncated ({size_bytes} B): {path}")

    def _read_exact(f: Any, n: int) -> bytes:
        if n < 0:
            raise ValueError(f"Negative GGUF read size: {n}")
        if f.tell() + n > size_bytes:
            raise EOFError(f"Truncated GGUF stream (need {n}B at {f.tell()}B / {size_bytes}B)")
        buf = f.read(n)
        if len(buf) != n:
            raise EOFError(f"Truncated GGUF read (expected {n}B, got {len(buf)}B)")
        return buf

    def _skip_exact(f: Any, n: int) -> None:
        if n < 0:
            raise ValueError(f"Negative GGUF skip size: {n}")
        if f.tell() + n > size_bytes:
            raise EOFError(f"Truncated GGUF stream (seek +{n}B past {size_bytes}B)")
        f.seek(n, os.SEEK_CUR)

    def _read_str(f: Any, max_len: int = _MAX_IMATRIX_STR_LEN) -> str:
        n = struct.unpack("<Q", _read_exact(f, 8))[0]
        if n > max_len:
            raise ValueError(f"GGUF string length {n} exceeds cap {max_len}")
        return _read_exact(f, n).decode("utf-8", errors="replace")

    scalar_fmts = {
        0: "<B",
        1: "<b",
        2: "<H",
        3: "<h",
        4: "<I",
        5: "<i",
        6: "<f",
        7: "<?",
        10: "<Q",
        11: "<q",
        12: "<d",
    }

    def _read_val(f: Any, vtype: int, depth: int = 0) -> Any:
        if vtype in scalar_fmts:
            fmt = scalar_fmts[vtype]
            return struct.unpack(fmt, _read_exact(f, struct.calcsize(fmt)))[0]
        if vtype == 8:
            return _read_str(f)
        if vtype == 9:
            if depth >= _MAX_IMATRIX_ARRAY_DEPTH:
                raise ValueError(f"GGUF array nesting depth exceeded {_MAX_IMATRIX_ARRAY_DEPTH}")
            etype, length = struct.unpack("<IQ", _read_exact(f, 12))
            if length > _MAX_IMATRIX_ARRAY_LEN:
                raise ValueError(f"GGUF array length {length} exceeds cap {_MAX_IMATRIX_ARRAY_LEN}")
            if etype in scalar_fmts:
                fmt = scalar_fmts[etype]
                esz = struct.calcsize(fmt)
                keep = min(length, 64)
                vals = [struct.unpack(fmt, _read_exact(f, esz))[0] for _ in range(keep)]
                if length > keep:
                    _skip_exact(f, (length - keep) * esz)
                return vals
            vals_any: List[Any] = []
            for idx in range(length):
                v = _read_val(f, etype, depth=depth + 1)
                if idx < 64:
                    vals_any.append(v)
            return vals_any
        raise ValueError(f"Unsupported GGUF metadata type: {vtype}")

    with path.open("rb") as f:
        magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", _read_exact(f, 24))
        if magic != b"GGUF":
            raise ValueError(f"Invalid GGUF magic {magic!r} in {path}")
        if n_kv > _MAX_IMATRIX_KV_COUNT or n_tensors > _MAX_IMATRIX_TENSOR_COUNT:
            raise ValueError(
                f"GGUF header counts exceed bounds: tensors={n_tensors} (max {_MAX_IMATRIX_TENSOR_COUNT}), "
                f"kvs={n_kv} (max {_MAX_IMATRIX_KV_COUNT})"
            )
        kv: Dict[str, Any] = {}
        for _ in range(n_kv):
            key = _read_str(f, max_len=_MAX_IMATRIX_KEY_LEN)
            vtype = struct.unpack("<I", _read_exact(f, 4))[0]
            kv[key] = _read_val(f, vtype, depth=0)
        tensor_names: List[str] = []
        for _ in range(min(n_tensors, 8192)):
            tname = _read_str(f, max_len=_MAX_IMATRIX_KEY_LEN)
            nd = struct.unpack("<I", _read_exact(f, 4))[0]
            if nd > _MAX_IMATRIX_NDIMS:
                raise ValueError(f"GGUF tensor ndims={nd} exceeds cap {_MAX_IMATRIX_NDIMS} for {tname!r}")
            _skip_exact(f, 8 * nd + 12)
            tensor_names.append(tname)

    in_sum2_count = sum(1 for t in tensor_names if t.endswith(".in_sum2"))
    counts_count = sum(1 for t in tensor_names if t.endswith(".counts"))
    return {
        "valid_gguf": True,
        "version": int(version),
        "size_bytes": int(size_bytes),
        "sha256": sha256_file(path),
        "n_tensors": int(n_tensors),
        "n_kv": int(n_kv),
        "in_sum2_tensors": in_sum2_count,
        "counts_tensors": counts_count,
        "chunk_count": int(kv.get("imatrix.chunk_count", 0)),
        "chunk_size": int(kv.get("imatrix.chunk_size", 0)),
        "dataset": str(kv.get("imatrix.dataset", "")),
    }


def parse_perplexity_kld_output(stdout_text: str) -> Dict[str, Any]:
    """Parse exact llama-perplexity --kl-divergence summary metrics from stdout."""
    patterns_pair = {
        "mean_log_ppl_ratio": r"Mean\s+ln\(PPL\(Q\)/PPL\(base\)\)\s*:\s*([+-]?\d+(?:\.\d+)?)\s*(?:\+/-|±)\s*([+-]?\d+(?:\.\d+)?)",
        "mean_ppl_ratio": r"Mean\s+PPL\(Q\)/PPL\(base\)\s*:\s*([+-]?\d+(?:\.\d+)?)\s*(?:\+/-|±)\s*([+-]?\d+(?:\.\d+)?)",
        "mean_kld": r"Mean\s+KLD:\s*([+-]?\d+(?:\.\d+)?)\s*(?:\+/-|±)\s*([+-]?\d+(?:\.\d+)?)",
        "rms_dp_pct": r"RMS\s+(?:Δp|dp)\s*:\s*([+-]?\d+(?:\.\d+)?)\s*(?:\+/-|±)\s*([+-]?\d+(?:\.\d+)?)\s*%",
        "same_top_p_pct": r"Same\s+top\s+p:\s*([+-]?\d+(?:\.\d+)?)\s*(?:\+/-|±)\s*([+-]?\d+(?:\.\d+)?)\s*%",
    }
    patterns_single = {
        "max_kld": r"Maximum\s+KLD:\s*([+-]?\d+(?:\.\d+)?)",
        "p999_kld": r"99\.9%\s+KLD:\s*([+-]?\d+(?:\.\d+)?)",
        "p99_kld": r"99\.0%\s+KLD:\s*([+-]?\d+(?:\.\d+)?)",
        "p95_kld": r"95\.0%\s+KLD:\s*([+-]?\d+(?:\.\d+)?)",
        "p90_kld": r"90\.0%\s+KLD:\s*([+-]?\d+(?:\.\d+)?)",
        "median_kld": r"Median\s+KLD:\s*([+-]?\d+(?:\.\d+)?)",
    }

    parsed: Dict[str, Any] = {}
    for key, pat in patterns_pair.items():
        m = re.search(pat, stdout_text)
        if m:
            val = float(m.group(1))
            unc = float(m.group(2))
            if not (math.isfinite(val) and math.isfinite(unc)):
                raise ValueError(f"Non-finite KLD metric for {key}")
            parsed[key] = val
            parsed[f"{key}_unc"] = unc

    for key, pat in patterns_single.items():
        m = re.search(pat, stdout_text)
        if m:
            val = float(m.group(1))
            if not math.isfinite(val):
                raise ValueError(f"Non-finite KLD metric for {key}")
            parsed[key] = val

    if "mean_kld" not in parsed:
        raise ValueError("Failed to parse 'Mean KLD' from llama-perplexity --kl-divergence output")
    return parsed


def evaluate_kld_ship_gate(
    baseline_by_split: Mapping[str, Mapping[str, Any]],
    candidate_by_split: Mapping[str, Mapping[str, Any]],
    *,
    max_single_domain_regress_kld: float = 0.0025,
    max_same_top_p_drop_pp: float = 0.25,
) -> Dict[str, Any]:
    """Verify strictly lower KLD on combined eval and zero catastrophic domain regression."""
    if "combined" not in baseline_by_split or "combined" not in candidate_by_split:
        raise ValueError("Both baseline and candidate KLD maps must include 'combined'")

    per_split: Dict[str, Dict[str, Any]] = {}
    domain_regressions: List[str] = []
    for split_name in sorted(set(baseline_by_split.keys()) & set(candidate_by_split.keys())):
        b = baseline_by_split[split_name]
        c = candidate_by_split[split_name]
        b_kld = float(b["mean_kld"])
        c_kld = float(c["mean_kld"])
        delta_kld = c_kld - b_kld
        rel_pct = (100.0 * delta_kld / b_kld) if b_kld > 1e-12 else 0.0
        b_top = float(b.get("same_top_p_pct", 0.0))
        c_top = float(c.get("same_top_p_pct", 0.0))
        delta_top = c_top - b_top
        improved = c_kld < b_kld
        if split_name != "combined" and delta_kld > max_single_domain_regress_kld:
            domain_regressions.append(f"{split_name}:+{delta_kld:.6f}")
        per_split[split_name] = {
            "baseline_mean_kld": round(b_kld, 6),
            "candidate_mean_kld": round(c_kld, 6),
            "delta_mean_kld": round(delta_kld, 6),
            "rel_kld_change_pct": round(rel_pct, 3),
            "baseline_same_top_p_pct": round(b_top, 3),
            "candidate_same_top_p_pct": round(c_top, 3),
            "delta_same_top_p_pp": round(delta_top, 3),
            "improved": improved,
        }

    comb = per_split["combined"]
    combined_kld_improved = comb["candidate_mean_kld"] < comb["baseline_mean_kld"]
    top_p_ok = comb["delta_same_top_p_pp"] >= -max_same_top_p_drop_pp
    ship_pass = bool(combined_kld_improved and top_p_ok and not domain_regressions)

    return {
        "verdict": "SHIP_PASS" if ship_pass else "HOLD_REGRESS",
        "ship_pass": ship_pass,
        "combined_kld_improved": combined_kld_improved,
        "top_p_non_regressed": top_p_ok,
        "domain_regressions": domain_regressions,
        "per_split": per_split,
    }


# ---------------------------------------------------------------------------
# 6. Reference Weight Resolution, imatrix Run, Quantize & KLD Execution
# ---------------------------------------------------------------------------


def _is_auxiliary_gguf(rel_path: str) -> bool:
    """Return True for non-standalone auxiliary GGUFs (MTP/mmproj/draft/dspark/dflash/vision/audio heads)."""
    p = Path(rel_path)
    dir_parts = [part.lower() for part in p.parts[:-1]]
    fname = p.name.lower()
    aux_tokens = ("mtp", "mmproj", "draft", "drafter", "dspark", "dflash", "dfly", "eagle", "vision", "audio", "projector")
    if any(part in aux_tokens for part in dir_parts):
        return True
    if fname.startswith(("mtp-", "mtp_", "mmproj-", "mmproj_", "draft-", "draft_", "dspark-", "dspark_", "dflash-", "dflash_", "dfly-", "dfly_")):
        return True
    if any(tok in fname for tok in ("mmproj", "-mtp-", "_mtp_", "-mtp.", "-dspark-", "_dspark_", "-dflash", "_dflash", "-dfly-", "_dfly_")):
        return True
    return False


def select_matching_gguf_files(
    files: Sequence[str],
    patterns: Sequence[str],
    *,
    exclude_auxiliary: bool = True,
) -> List[str]:
    """Select single or multi-shard main GGUF files matching patterns, excluding MTP/mmproj heads."""
    filtered = [f for f in files if (not exclude_auxiliary or not _is_auxiliary_gguf(f))]
    matched: List[str] = []
    for pat in patterns:
        hits = sorted(
            (f for f in filtered if fnmatch.fnmatch(Path(f).name, pat) or fnmatch.fnmatch(f, pat)),
            key=lambda f: (len(Path(f).parts), f),
        )
        if hits:
            matched = hits
            break
    if not matched:
        return []

    first_shard = next((f for f in matched if "-00001-of-" in f), None)
    if first_shard:
        prefix = first_shard.split("-00001-of-")[0]
        return sorted(f for f in matched if f.startswith(prefix))
    return [matched[0]]


def _download_matching_gguf_from_repo(
    repo_id: str,
    patterns: Sequence[str],
    dest_dir: Path,
    token: Optional[str],
    *,
    exclude_auxiliary: bool = True,
) -> Optional[Path]:
    """Download single or multi-shard GGUF matching patterns; returns shard-1 path if found."""
    from huggingface_hub import HfApi, hf_hub_download  # type: ignore

    api = HfApi(token=token)
    files = api.list_repo_files(repo_id=repo_id)
    to_dl = select_matching_gguf_files(files, patterns, exclude_auxiliary=exclude_auxiliary)
    if not to_dl:
        return None

    local_paths: List[Path] = []
    for rel in to_dl:
        lp = Path(hf_hub_download(repo_id=repo_id, filename=rel, local_dir=str(dest_dir), token=token))
        local_paths.append(lp)
    return next((p for p in local_paths if "-00001-of-" in p.name), local_paths[0])


def resolve_reference_gguf(
    spec: ModelImatrixSpec,
    ref_precision: str,
    models_dir: Path,
    logs_dir: Path,
    convert_script: Optional[Path],
    token: Optional[str],
) -> Tuple[Path, Dict[str, Any]]:
    """Resolve BF16/F16 (or Q8_0 fallback) reference GGUF via local path, HF GGUF, or HF convert."""
    override_path = os.environ.get("ORION_IMATRIX_REF_PATH", "").strip()
    if override_path:
        p = Path(override_path)
        if not p.is_file():
            raise FileNotFoundError(f"ORION_IMATRIX_REF_PATH not found: {p}")
        return p, {"source": "local_override", "precision": ref_precision, "path": str(p)}

    override_repo = os.environ.get("ORION_IMATRIX_REF_REPO", "").strip()
    override_file = os.environ.get("ORION_IMATRIX_REF_FILE", "").strip()
    if override_repo:
        pats = (override_file,) if override_file else ("*BF16*.gguf", "*F16*.gguf", "*Q8_0*.gguf")
        lp = _download_matching_gguf_from_repo(override_repo, pats, models_dir / spec.key, token)
        if lp is not None:
            return lp, {"source": "hf_override_gguf", "repo": override_repo, "precision": ref_precision}

    repo_list = spec.bf16_gguf_repos if ref_precision == "BF16" else spec.q8_gguf_repos
    for repo_id, pats in repo_list:
        try:
            lp = _download_matching_gguf_from_repo(repo_id, pats, models_dir / spec.key, token)
            if lp is not None:
                return lp, {"source": "hf_gguf", "repo": repo_id, "precision": ref_precision, "file": lp.name}
        except Exception as exc:
            log(f"[RefGGUF] Repo {repo_id} skipped: {exc}")

    if ref_precision == "BF16" and convert_script and convert_script.is_file():
        from huggingface_hub import snapshot_download  # type: ignore

        for hf_repo in spec.hf_safetensors_repos:
            try:
                snap_dir = models_dir / f"{spec.key}_hf_bf16"
                snapshot_download(
                    repo_id=hf_repo,
                    local_dir=str(snap_dir),
                    ignore_patterns=["*.pt", "*.bin", "original/*"],
                    token=token,
                )
                out_gguf = models_dir / f"{spec.key}-BF16.gguf"
                run_logged_cmd(
                    [sys.executable, str(convert_script), str(snap_dir), "--outfile", str(out_gguf), "--outtype", "bf16"],
                    log_path=logs_dir / f"convert_bf16_{spec.key}.log",
                    timeout=900.0,
                )
                shutil.rmtree(snap_dir, ignore_errors=True)
                return out_gguf, {"source": "hf_converted_bf16", "repo": hf_repo, "precision": "BF16"}
            except Exception as exc:
                log(f"[RefGGUF] BF16 convert fallback {hf_repo} failed: {exc}")

    raise RuntimeError(f"Unable to resolve {ref_precision} reference GGUF for {spec.key}")


def build_quantize_cmd(
    quantize_bin: Path,
    ref_gguf: Path,
    out_gguf: Path,
    quant_type: str,
    *,
    imatrix_path: Optional[Path] = None,
    output_tensor_type: Optional[str] = None,
    token_embd_type: Optional[str] = None,
    n_threads: int = 8,
) -> List[str]:
    cmd: List[str] = [str(quantize_bin)]
    if imatrix_path is not None:
        cmd.extend(["--imatrix", str(imatrix_path)])
    if output_tensor_type:
        cmd.extend(["--output-tensor-type", output_tensor_type])
    if token_embd_type:
        cmd.extend(["--token-embedding-type", token_embd_type])
    cmd.extend([str(ref_gguf), str(out_gguf), quant_type, str(max(1, int(n_threads)))])
    return cmd


def build_imatrix_cmd(
    imatrix_bin: Path,
    ref_gguf: Path,
    calib_txt: Path,
    out_imatrix: Path,
    *,
    n_chunks: int = 120,
    n_ctx: int = 512,
    n_gpu_layers: int = 999,
) -> List[str]:
    return [
        str(imatrix_bin),
        "-m",
        str(ref_gguf),
        "-f",
        str(calib_txt),
        "-o",
        str(out_imatrix),
        "--output-format",
        "gguf",
        "--chunks",
        str(int(n_chunks)),
        "-c",
        str(int(n_ctx)),
        "-b",
        str(int(n_ctx)),
        "-ngl",
        str(int(n_gpu_layers)),
        "-fa",
        "on",
        "--no-ppl",
        "--save-frequency",
        "0",
        "--output-frequency",
        "20",
    ]


def build_perplexity_save_logits_cmd(
    ppl_bin: Path,
    ref_gguf: Path,
    eval_txt: Path,
    logits_out: Path,
    *,
    n_chunks: int = 12,
    n_ctx: int = 512,
    n_gpu_layers: int = 999,
) -> List[str]:
    return [
        str(ppl_bin),
        "-m",
        str(ref_gguf),
        "-f",
        str(eval_txt),
        "--save-all-logits",
        str(logits_out),
        "--chunks",
        str(int(n_chunks)),
        "-c",
        str(int(n_ctx)),
        "-b",
        str(int(n_ctx)),
        "-ngl",
        str(int(n_gpu_layers)),
        "-fa",
        "on",
    ]


def build_perplexity_kld_cmd(
    ppl_bin: Path,
    cand_gguf: Path,
    eval_txt: Path,
    base_logits: Path,
    *,
    n_chunks: int = 12,
    n_ctx: int = 512,
    n_gpu_layers: int = 999,
) -> List[str]:
    return [
        str(ppl_bin),
        "-m",
        str(cand_gguf),
        "-f",
        str(eval_txt),
        "--kl-divergence",
        "--kl-divergence-base",
        str(base_logits),
        "--chunks",
        str(int(n_chunks)),
        "-c",
        str(int(n_ctx)),
        "-b",
        str(int(n_ctx)),
        "-ngl",
        str(int(n_gpu_layers)),
        "-fa",
        "on",
    ]


def package_deliverables(out_dir: Path, out_tar: Path) -> Dict[str, Any]:
    """Package portable .imatrix.gguf + JSON reports into a strictly < 40 MiB tar.gz."""
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, "w:gz") as tf:
        for p in sorted(out_dir.rglob("*")):
            if not p.is_file():
                continue
            if p.suffix == ".bin" or (p.suffix == ".gguf" and not p.name.endswith(".imatrix.gguf")):
                continue
            tf.add(p, arcname=str(p.relative_to(out_dir)))
    tar_bytes = out_tar.stat().st_size
    if tar_bytes >= HARD_TAR_LIMIT_BYTES:
        raise RuntimeError(f"Output tarball exceeds 40 MiB cap: {tar_bytes} bytes ({out_tar})")
    return {
        "out_tar": str(out_tar),
        "size_bytes": int(tar_bytes),
        "size_mib": round(tar_bytes / (1024.0 * 1024.0), 3),
        "sha256": sha256_file(out_tar),
    }


def run_live_pipeline() -> int:
    model_key = os.environ.get("ORION_IMATRIX_MODEL", "gemma4-e2b").strip().lower()
    if model_key not in MODEL_CATALOG:
        raise ValueError(f"Unknown ORION_IMATRIX_MODEL={model_key!r}; expected one of {sorted(MODEL_CATALOG)}")
    spec = MODEL_CATALOG[model_key]
    quants_env = os.environ.get("ORION_IMATRIX_QUANTS", "").strip()
    target_quants = tuple(q.strip() for q in quants_env.split(",") if q.strip()) if quants_env else spec.default_quants
    calib_chunks = int(os.environ.get("ORION_IMATRIX_CALIB_CHUNKS", "120"))
    kld_chunks = int(os.environ.get("ORION_IMATRIX_KLD_CHUNKS", "12"))
    splits_env = os.environ.get("ORION_IMATRIX_KLD_SPLITS", "").strip()
    eval_splits = tuple(s.strip() for s in splits_env.split(",") if s.strip()) if splits_env else DEFAULT_KLD_SPLITS
    n_ctx = int(os.environ.get("ORION_IMATRIX_CTX", "512"))
    long_ctx_clamp = int(os.environ.get("ORION_IMATRIX_LONG_CTX_CLAMP", "24000"))
    enable_hf_corpus = os.environ.get("ORION_IMATRIX_ENABLE_HF_CORPUS", "1").strip() not in ("0", "false", "False")
    keep_temp_ggufs = os.environ.get("ORION_IMATRIX_KEEP_TEMP_GGUFS", "0").strip() in ("1", "true", "True")
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    out_tar = Path(os.environ.get("ORION_OUT_TAR", str(CONTENT_ROOT / f"out_w5_imatrix_{model_key}.tar.gz")))

    run_dir = WORK_DIR / model_key
    logs_dir = run_dir / "logs"
    corpus_dir = run_dir / "corpora"
    logits_dir = run_dir / "ref_logits"
    quant_dir = run_dir / "quantized"
    pack_dir = OUT_DIR / model_key
    for d in (run_dir, logs_dir, corpus_dir, logits_dir, quant_dir, pack_dir):
        d.mkdir(parents=True, exist_ok=True)

    t_start = time.monotonic()
    gpu = probe_gpu_info()
    ref_prec, ref_reason = select_reference_precision(spec, float(gpu["vram_gib"]))
    log(
        f"[Stage 0] Model={spec.display_name} ({spec.key}) | GPU={gpu['name']} ({gpu['cuda_arch']}, "
        f"{gpu['vram_gib']} GiB) | RefPrecision={ref_prec} ({ref_reason}) | Quants={target_quants}"
    )

    # Stage 1: Binary Discovery / Fallback Build
    bin_cands = list(DEFAULT_BIN_CACHE_CANDIDATES)
    env_cache = os.environ.get("ORION_BIN_CACHE_TAR", "").strip()
    if env_cache:
        bin_cands.insert(0, Path(env_cache))
    bins, bin_meta = discover_cached_imatrix_binaries(bin_cands, run_dir / "bin_cache", str(gpu["cuda_arch_digits"]))
    env_patch = os.environ.get("ORION_PATCH_TAR", "").strip()
    patch_tar = Path(env_patch) if (env_patch and Path(env_patch).is_file()) else next(
        (p for p in DEFAULT_PATCH_CANDIDATES if p.is_file()), None
    )
    if bins is None:
        log(f"[Stage 1] Building {', '.join(REQUIRED_BINS)} natively for {gpu['cuda_arch']}...")
        bins, bin_meta = build_imatrix_tools_native(run_dir, logs_dir, str(gpu["cuda_arch_digits"]), patch_tar=patch_tar)
    else:
        log(f"[Stage 1] Reused cached {gpu['cuda_arch']} binaries from {bin_meta.get('cache_tar')}")

    lib_dir = bins["llama-imatrix"].parent
    prev_ld = os.environ.get("LD_LIBRARY_PATH", "").strip()
    bin_env = {"LD_LIBRARY_PATH": ":".join([str(lib_dir), prev_ld]) if prev_ld else str(lib_dir)}

    # Stage 2: Assemble Locked 9-Pillar 100% Calibration & Disjoint Held-Out KLD Eval Corpora
    log("[Stage 2] Assembling locked 9-pillar 100% calibration corpus & disjoint held-out KLD eval set...")
    corpus_meta = assemble_corpora(
        corpus_dir,
        long_ctx_clamp_chars=long_ctx_clamp,
        enable_hf_augmentation=enable_hf_corpus,
    )
    write_strict_json(pack_dir / "corpus_manifest.json", corpus_meta)
    log(
        f"[Stage 2] Calib={corpus_meta['calib_bytes']} B | DE_total={corpus_meta['german_combined_share_pct']}% | "
        f"shares={corpus_meta['calib_domain_shares_pct']} | overlaps={corpus_meta['overlaps']}"
    )

    # Stage 3: Resolve Reference Weights
    conv_script = Path(bin_meta["convert_script"]) if "convert_script" in bin_meta else None
    ref_gguf, ref_meta = resolve_reference_gguf(spec, ref_prec, MODELS_DIR, logs_dir, conv_script, token)
    log(f"[Stage 3] Reference GGUF ready: {ref_gguf} ({ref_meta})")

    # Stage 4: Compute Portable Universal 9-Pillar .imatrix.gguf
    imatrix_out = pack_dir / f"{spec.key}_9pillar_{ref_prec.lower()}.imatrix.gguf"
    log(f"[Stage 4] Computing universal 9-pillar .imatrix.gguf ({calib_chunks} chunks, ctx={n_ctx})...")
    run_logged_cmd(
        build_imatrix_cmd(
            bins["llama-imatrix"],
            ref_gguf,
            Path(corpus_meta["calib_path"]),
            imatrix_out,
            n_chunks=calib_chunks,
            n_ctx=n_ctx,
        ),
        env=bin_env,
        log_path=logs_dir / "llama_imatrix.log",
        timeout=3600.0,
    )
    imatrix_info = inspect_imatrix_gguf(imatrix_out)
    stat_res = run_logged_cmd(
        [str(bins["llama-imatrix"]), "--in-file", str(imatrix_out), "--show-statistics"],
        env=bin_env,
        log_path=pack_dir / "imatrix_statistics.txt",
        check=False,
        timeout=120.0,
    )
    log(
        f"[Stage 4] imatrix GGUF verified: {imatrix_info['size_bytes']} B, "
        f"{imatrix_info['n_tensors']} tensors, chunks={imatrix_info['chunk_count']}, stat_rc={stat_res.returncode}"
    )

    # Stage 5: Reference Logits Capture + Baseline vs 9-Pillar imatrix KLD Gate
    base_logits_map: Dict[str, Path] = {}
    for sname in eval_splits:
        s_chunks = kld_chunks * 3 if sname == "combined" else kld_chunks
        lpath = logits_dir / f"ref_logits_{sname}.bin"
        log(f"[Stage 5a] Saving {ref_prec} reference logits for split={sname} (chunks={s_chunks})...")
        run_logged_cmd(
            build_perplexity_save_logits_cmd(
                bins["llama-perplexity"],
                ref_gguf,
                Path(corpus_meta["eval_paths"][sname]),
                lpath,
                n_chunks=s_chunks,
                n_ctx=n_ctx,
            ),
            env=bin_env,
            log_path=logs_dir / f"ref_logits_{sname}.log",
            timeout=1800.0,
        )
        base_logits_map[sname] = lpath

    baseline_imatrix: Optional[Path] = None
    baseline_label = "vanilla_no_imatrix"
    env_base_im = os.environ.get("ORION_IMATRIX_BASELINE_IMATRIX", "").strip()
    if env_base_im and Path(env_base_im).is_file():
        baseline_imatrix = Path(env_base_im)
        baseline_label = f"upstream_imatrix:{baseline_imatrix.name}"
    elif spec.upstream_imatrix_hint is not None:
        up_repo, up_pat = spec.upstream_imatrix_hint
        try:
            dl = _download_matching_gguf_from_repo(up_repo, (up_pat,), run_dir / "upstream_imatrix", token)
            if dl is not None and dl.is_file():
                baseline_imatrix = dl
                baseline_label = f"upstream_imatrix:{up_repo}/{dl.name}"
        except Exception as exc:
            log(f"[Stage 5b] Upstream imatrix lookup skipped ({up_repo}): {exc}")

    ncpu = max(2, os.cpu_count() or 4)
    quant_reports: Dict[str, Any] = {}
    all_pass = True
    for qtype in target_quants:
        q_base_gguf = quant_dir / f"{spec.key}_baseline_{qtype}.gguf"
        q_new_gguf = quant_dir / f"{spec.key}_orion_imatrix_{qtype}.gguf"
        log(f"[Stage 5b] Quantizing {qtype} baseline ({baseline_label}) vs 9-pillar imatrix...")
        run_logged_cmd(
            build_quantize_cmd(
                bins["llama-quantize"],
                ref_gguf,
                q_base_gguf,
                qtype,
                imatrix_path=baseline_imatrix,
                output_tensor_type=spec.output_tensor_type,
                token_embd_type=spec.token_embd_type,
                n_threads=ncpu,
            ),
            env=bin_env,
            log_path=logs_dir / f"quant_baseline_{qtype}.log",
            timeout=1800.0,
        )
        run_logged_cmd(
            build_quantize_cmd(
                bins["llama-quantize"],
                ref_gguf,
                q_new_gguf,
                qtype,
                imatrix_path=imatrix_out,
                output_tensor_type=spec.output_tensor_type,
                token_embd_type=spec.token_embd_type,
                n_threads=ncpu,
            ),
            env=bin_env,
            log_path=logs_dir / f"quant_orion_{qtype}.log",
            timeout=1800.0,
        )

        base_kld_map: Dict[str, Any] = {}
        new_kld_map: Dict[str, Any] = {}
        for sname in eval_splits:
            s_chunks = kld_chunks * 3 if sname == "combined" else kld_chunks
            r_base = run_logged_cmd(
                build_perplexity_kld_cmd(
                    bins["llama-perplexity"],
                    q_base_gguf,
                    Path(corpus_meta["eval_paths"][sname]),
                    base_logits_map[sname],
                    n_chunks=s_chunks,
                    n_ctx=n_ctx,
                ),
                env=bin_env,
                log_path=logs_dir / f"kld_baseline_{qtype}_{sname}.log",
                timeout=1800.0,
            )
            r_new = run_logged_cmd(
                build_perplexity_kld_cmd(
                    bins["llama-perplexity"],
                    q_new_gguf,
                    Path(corpus_meta["eval_paths"][sname]),
                    base_logits_map[sname],
                    n_chunks=s_chunks,
                    n_ctx=n_ctx,
                ),
                env=bin_env,
                log_path=logs_dir / f"kld_orion_{qtype}_{sname}.log",
                timeout=1800.0,
            )
            base_kld_map[sname] = parse_perplexity_kld_output(r_base.stdout)
            new_kld_map[sname] = parse_perplexity_kld_output(r_new.stdout)

        gate = evaluate_kld_ship_gate(base_kld_map, new_kld_map)
        all_pass = all_pass and gate["ship_pass"]
        quant_reports[qtype] = {
            "baseline_label": baseline_label,
            "baseline_kld": base_kld_map,
            "candidate_kld": new_kld_map,
            "gate": gate,
        }
        log(f"[Stage 5c] Quant {qtype}: verdict={gate['verdict']} combined={gate['per_split']['combined']}")

        if not keep_temp_ggufs:
            q_base_gguf.unlink(missing_ok=True)
            q_new_gguf.unlink(missing_ok=True)

    ship_passed_quants = [q for q, rep in quant_reports.items() if rep["gate"]["ship_pass"]]
    any_pass = bool(ship_passed_quants)
    if not any_pass:
        log("[Stage 6] KLD gate returned HOLD_REGRESS for all quants; stripping .imatrix.gguf from export tarball.")
        imatrix_out.unlink(missing_ok=True)
    elif not all_pass:
        log(
            f"[Stage 6] KLD gate PARTIAL_SHIP_PASS (passed={ship_passed_quants}); "
            "retaining verified .imatrix.gguf for passing quant recipes."
        )

    overall_verdict = "SHIP_PASS" if all_pass else ("PARTIAL_SHIP_PASS" if any_pass else "HOLD_REGRESS")
    report = {
        "schema_version": "orion-w5-universal-imatrix-v1",
        "model": asdict(spec),
        "gpu": gpu,
        "reference": ref_meta,
        "binaries": bin_meta,
        "corpus": {k: v for k, v in corpus_meta.items() if k not in ("calib_path", "eval_paths")},
        "imatrix_gguf": imatrix_info,
        "quant_kld_verification": quant_reports,
        "ship_passed_quants": ship_passed_quants,
        "overall_verdict": overall_verdict,
        "overall_ship_pass": bool(all_pass),
        "any_quant_ship_pass": bool(any_pass),
        "elapsed_s": round(time.monotonic() - t_start, 2),
    }
    write_strict_json(pack_dir / "imatrix_kld_report.json", report)
    tar_meta = package_deliverables(pack_dir, out_tar)
    log(f"[Stage 6] Packaged {tar_meta['out_tar']} ({tar_meta['size_mib']} MiB, verdict={report['overall_verdict']})")
    return 0 if any_pass else 2


# ---------------------------------------------------------------------------
# 7. Pure-CPU Offline Self-Test Suite (Zero GPU, Zero Network)
# ---------------------------------------------------------------------------


def _write_synthetic_imatrix_gguf(path: Path, n_chunks: int = 120) -> None:
    """Create a valid minimal GGUF v3 imatrix file for parser testing."""

    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs = [
        ("imatrix.chunk_count", 4, struct.pack("<I", n_chunks)),
        ("imatrix.chunk_size", 4, struct.pack("<I", 512)),
        ("imatrix.dataset", 8, _pack_str("universal_9pillar_calib.txt")),
    ]
    tensors = [
        ("blk.0.attn_q.weight.in_sum2", [128], 0, 0),
        ("blk.0.attn_q.weight.counts", [1], 0, 512),
    ]
    with path.open("wb") as f:
        f.write(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kvs)))
        for k, vt, payload in kvs:
            f.write(_pack_str(k))
            f.write(struct.pack("<I", vt))
            f.write(payload)
        for name, dims, gtype, off in tensors:
            f.write(_pack_str(name))
            f.write(struct.pack("<I", len(dims)))
            for d in dims:
                f.write(struct.pack("<Q", d))
            f.write(struct.pack("<IQ", gtype, off))
        f.write(b"\x00" * 1024)


def run_self_test() -> int:
    passed = 0

    def _ok(name: str) -> None:
        nonlocal passed
        passed += 1
        print(f"  [PASS {passed}] {name}")

    print("Running job_w5_universal_bf16_imatrix.py --self-test (pure CPU, offline, 9-pillar mix)...")

    # Test 1: RLIMIT_CORE=0, 5-model catalog & locked 9-pillar 100% weights
    if resource is not None:
        soft_core, _ = resource.getrlimit(resource.RLIMIT_CORE)
        assert soft_core == 0, f"Expected RLIMIT_CORE soft=0, got {soft_core}"
    assert set(MODEL_CATALOG.keys()) == {"lfm3", "gemma4-e2b", "gemma4-26b", "qwen36-35b", "inkling2"}
    assert len(CALIB_DOMAIN_WEIGHTS) == 9 and sum(CALIB_DOMAIN_WEIGHTS.values()) == 100
    assert CALIB_DOMAIN_WEIGHTS["de_prose"] + CALIB_DOMAIN_WEIGHTS["de_legal_fin"] == 22
    _ok("RLIMIT_CORE=0, 5-model catalog & locked 9-pillar 100% weights (DE=22%)")

    # Test 2: Reference precision selector across 96 GB G4 / 80 GB H100 / 24 GB L4
    assert select_reference_precision(MODEL_CATALOG["qwen36-35b"], 95.6)[0] == "BF16"
    assert select_reference_precision(MODEL_CATALOG["gemma4-26b"], 80.0)[0] == "BF16"
    assert select_reference_precision(MODEL_CATALOG["qwen36-35b"], 24.0)[0] == "Q8_0"
    assert select_reference_precision(MODEL_CATALOG["gemma4-e2b"], 24.0)[0] == "BF16"
    _ok("Reference BF16 vs Q8_0 precision selection across 96GB G4 / 80GB H100 / 24GB L4")

    with tempfile.TemporaryDirectory(prefix="orion_w5_imatrix_test_") as td:
        tmp = Path(td)

        # Test 3: Locked 9-pillar calibration balance + disjoint held-out KLD eval + long_ctx clamp
        cmeta = assemble_corpora(
            tmp / "corpora",
            target_total_calib_chars=90000,
            target_eval_chars_per_domain=3000,
            long_ctx_clamp_chars=8000,
            enable_hf_augmentation=False,
        )
        assert cmeta["disjointness_verified"] is True
        assert cmeta["overlaps"] == {"calib_vs_p52": 0, "eval_vs_p52": 0, "calib_vs_eval": 0}
        for dom, target_w in CALIB_DOMAIN_WEIGHTS.items():
            actual_w = cmeta["calib_domain_shares_pct"][dom]
            assert abs(actual_w - target_w) <= 3.0, f"Pillar {dom} drifted: {actual_w}% vs {target_w}%"
        assert 19.0 <= cmeta["german_combined_share_pct"] <= 25.0
        for sname in DEFAULT_KLD_SPLITS:
            assert Path(cmeta["eval_paths"][sname]).is_file(), f"Missing KLD eval split {sname}"
        clamped = clamp_long_context_doc("A" * 15000 + "B" * 15000, max_chars=4000)
        assert len(clamped) <= 4000 and "clamped_segment" in clamped
        leaked_ok, leaked_ov = check_text_disjoint(P52_EVAL_SENTINEL_TEXTS[0], build_p52_sentinel_shingles(8), k=8)
        assert (not leaked_ok) and leaked_ov > 0
        _ok("9-pillar weighted balance (within +/-3pp), all KLD splits, long_ctx clamp & zero contamination")

        # Test 4: Exact llama-imatrix / llama-quantize / llama-perplexity CLI shapes
        im_cmd = build_imatrix_cmd(Path("/b/llama-imatrix"), Path("/m/ref.gguf"), Path("/c/cal.txt"), Path("/o/x.imatrix.gguf"))
        assert "--output-format" in im_cmd and "gguf" in im_cmd and "--no-ppl" in im_cmd
        q_cmd = build_quantize_cmd(
            Path("/b/llama-quantize"),
            Path("/m/ref.gguf"),
            Path("/o/q4ks.gguf"),
            "Q4_K_S",
            imatrix_path=Path("/o/x.imatrix.gguf"),
            output_tensor_type="Q6_K",
            token_embd_type="Q6_K",
        )
        assert q_cmd[1:3] == ["--imatrix", "/o/x.imatrix.gguf"]
        assert "--output-tensor-type" in q_cmd and "Q4_K_S" in q_cmd
        save_cmd = build_perplexity_save_logits_cmd(Path("/b/llama-perplexity"), Path("/m/ref.gguf"), Path("/e/k.txt"), Path("/l/ref.bin"))
        assert "--save-all-logits" in save_cmd and "--kl-divergence" not in save_cmd
        kld_cmd = build_perplexity_kld_cmd(Path("/b/llama-perplexity"), Path("/o/q4ks.gguf"), Path("/e/k.txt"), Path("/l/ref.bin"))
        assert "--kl-divergence" in kld_cmd and "--kl-divergence-base" in kld_cmd
        _ok("Exact llama.cpp CLI flag verification (imatrix / quantize / perplexity KLD)")

        # Test 5: Exact llama-perplexity --kl-divergence stdout parser
        sample_stdout = (
            "Mean ln(PPL(Q)/PPL(base))     :   0.012450 ±   0.001200\n"
            "Mean PPL(Q)/PPL(base)         :   1.012528 ±   0.001215\n"
            "====== KL divergence statistics ======\n"
            "Mean    KLD:   0.041250 ±   0.001100\n"
            "Maximum KLD:   1.425100\n"
            "99.9%   KLD:   0.884200\n"
            "99.0%   KLD:   0.412000\n"
            "95.0%   KLD:   0.181000\n"
            "90.0%   KLD:   0.119000\n"
            "Median  KLD:   0.019500\n"
            "RMS Δp    :  3.412 ± 0.085 %\n"
            "Same top p: 93.840 ± 0.210 %\n"
        )
        parsed = parse_perplexity_kld_output(sample_stdout)
        assert abs(parsed["mean_kld"] - 0.04125) < 1e-9
        assert abs(parsed["p99_kld"] - 0.412) < 1e-9
        assert abs(parsed["same_top_p_pct"] - 93.84) < 1e-9
        assert abs(parsed["rms_dp_pct"] - 3.412) < 1e-9
        _ok("Exact llama-perplexity --kl-divergence stdout parser")

        # Test 6: Strict KLD ship gate across all 9-pillar splits (incl. STEM + DE legal/fin + long_ctx)
        base_map = {
            "combined": {"mean_kld": 0.0480, "same_top_p_pct": 93.1},
            "de_prose": {"mean_kld": 0.0560, "same_top_p_pct": 92.0},
            "de_legal_fin": {"mean_kld": 0.0540, "same_top_p_pct": 92.3},
            "cs_code": {"mean_kld": 0.0390, "same_top_p_pct": 94.5},
            "json_agent": {"mean_kld": 0.0450, "same_top_p_pct": 93.2},
            "stem_science": {"mean_kld": 0.0510, "same_top_p_pct": 92.6},
            "long_ctx_rag": {"mean_kld": 0.0470, "same_top_p_pct": 93.0},
        }
        good_cand = {
            "combined": {"mean_kld": 0.0375, "same_top_p_pct": 94.1},
            "de_prose": {"mean_kld": 0.0410, "same_top_p_pct": 93.4},
            "de_legal_fin": {"mean_kld": 0.0405, "same_top_p_pct": 93.5},
            "cs_code": {"mean_kld": 0.0345, "same_top_p_pct": 95.0},
            "json_agent": {"mean_kld": 0.0370, "same_top_p_pct": 94.0},
            "stem_science": {"mean_kld": 0.0395, "same_top_p_pct": 93.8},
            "long_ctx_rag": {"mean_kld": 0.0380, "same_top_p_pct": 93.9},
        }
        bad_stem_cand = dict(good_cand)
        bad_stem_cand["stem_science"] = {"mean_kld": 0.0620, "same_top_p_pct": 90.8}
        g_pass = evaluate_kld_ship_gate(base_map, good_cand)
        g_fail = evaluate_kld_ship_gate(base_map, bad_stem_cand)
        assert g_pass["verdict"] == "SHIP_PASS" and g_pass["ship_pass"] is True
        assert g_fail["verdict"] == "HOLD_REGRESS" and g_fail["ship_pass"] is False
        assert any("stem_science" in x for x in g_fail["domain_regressions"])
        _ok("Strict 9-pillar KLD SHIP_PASS / HOLD_REGRESS gate (incl. STEM regression trap)")

        # Test 7: Synthetic GGUF v3 imatrix inspector + CT-1 sm_120 cache discovery + <40 MiB packager
        im_path = tmp / "pack" / "gemma4-e2b_9pillar_bf16.imatrix.gguf"
        im_path.parent.mkdir(parents=True, exist_ok=True)
        _write_synthetic_imatrix_gguf(im_path, n_chunks=120)
        info = inspect_imatrix_gguf(im_path)
        assert info["valid_gguf"] and info["chunk_count"] == 120 and info["in_sum2_tensors"] == 1

        (im_path.parent / "huge_model_temp.gguf").write_bytes(b"MODEL" * 100)
        (im_path.parent / "ref_logits.bin").write_bytes(b"LOGITS" * 100)
        write_strict_json(im_path.parent / "imatrix_kld_report.json", {"ok": True, "gate": g_pass})
        tmeta = package_deliverables(im_path.parent, tmp / "out_w5_imatrix_test.tar.gz")
        with tarfile.open(tmeta["out_tar"], "r:gz") as tf:
            names = set(tf.getnames())
        assert "gemma4-e2b_9pillar_bf16.imatrix.gguf" in names
        assert "imatrix_kld_report.json" in names
        assert "huge_model_temp.gguf" not in names and "ref_logits.bin" not in names

        cache_root = tmp / "cbuild" / "orion_colab_bin_cache"
        (cache_root / "bin").mkdir(parents=True, exist_ok=True)
        for bname in REQUIRED_BINS:
            (cache_root / "bin" / bname).write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        write_strict_json(
            cache_root / "manifest.json",
            {"schema_version": BIN_CACHE_SCHEMA, "cuda_arch_digits": "120", "files": {}},
        )
        cache_tar = tmp / "orion_colab_bin_w5_sm120.tar.gz"
        with tarfile.open(cache_tar, "w:gz") as tf:
            tf.add(cache_root, arcname="orion_colab_bin_cache")
        found_bins, fmeta = discover_cached_imatrix_binaries([cache_tar], tmp / "extract_sm120", "120")
        assert found_bins is not None and set(found_bins.keys()) == set(REQUIRED_BINS)
        assert fmeta["source"] == "prebuilt_bin_cache"
        miss_bins, _ = discover_cached_imatrix_binaries([cache_tar], tmp / "extract_sm80", "80")
        assert miss_bins is None
        _ok("GGUF v3 imatrix inspector + <40 MiB safe packager + sm_120 CT-1 binary cache discovery")

        # Test 8: allow_nan=False strict JSON rejection
        nan_caught = False
        try:
            write_strict_json(tmp / "bad_nan.json", {"mean_kld": float("nan")})
        except ValueError:
            nan_caught = True
        assert nan_caught, "write_strict_json failed to reject NaN!"
        _ok("Strict JSON allow_nan=False enforcement verified")

        # Test 9: Parquet-only HF specs (zero camel-ai/*.zip), buffer_size<=256, and <=25s per-dataset timeout guard
        assert HF_SHUFFLE_BUFFER_SIZE <= 256 and 0.0 < HF_PER_DATASET_TIMEOUT_S <= 25.0
        for dom, entries in HF_DOMAIN_SPECS.items():
            assert len(entries) >= 2, f"Expected >=2 fallback repos for {dom}"
            for repo, _cfg, _sp, _fld in entries:
                assert "camel-ai" not in repo.lower(), f"Forbidden camel-ai zip repo found in {dom}: {repo}"
                assert not repo.lower().endswith(".zip"), f"Forbidden zip repo found in {dom}: {repo}"

        seen_repos: List[str] = []

        class _MockStream:
            def __init__(self, repo_name: str, field_name: str, slow: bool) -> None:
                self.repo_name = repo_name
                self.field_name = field_name
                self.slow = slow
                self.buf_used: Optional[int] = None

            def shuffle(self, seed: int = 0, buffer_size: int = 256) -> "_MockStream":
                self.buf_used = buffer_size
                assert buffer_size <= 256
                return self

            def __iter__(self):
                if self.slow:
                    for i in range(100):
                        time.sleep(0.03)
                        yield {self.field_name: f"slow row {i} " + ("physics " * 40)}
                else:
                    for i in range(5):
                        yield {self.field_name: f"fast parquet doc {i} " + ("mechanics " * 40)}

        def _mock_loader(repo: str, cfg: Any, split: str = "train", streaming: bool = True, token: Any = None):
            assert streaming is True
            seen_repos.append(repo)
            fld = next(f for r, _c, _s, f in HF_DOMAIN_SPECS["physics_math"] if r == repo)
            return _MockStream(repo, fld, slow=(len(seen_repos) == 1))

        t0_to = time.monotonic()
        docs_to = _try_fetch_hf_domain_samples(
            "physics_math",
            max_docs=4,
            per_dataset_timeout_s=0.05,
            shuffle_buffer_size=256,
            dataset_loader=_mock_loader,
        )
        elapsed_to = time.monotonic() - t0_to
        assert len(seen_repos) >= 2, f"Timeout failed to advance from slow repo: {seen_repos}"
        assert len(docs_to) == 4 and elapsed_to < 1.0, f"Unexpected timeout behavior: docs={len(docs_to)} dt={elapsed_to:.2f}s"
        _ok("Fast Parquet HF specs (0 camel-ai/*.zip), buffer_size<=256 & <=25s per-dataset timeout verified")

        # Test 10: Auxiliary MTP/mmproj exclusion & root-first GGUF selection
        e2b_files = [
            "MTP/mtp-gemma-4-E2B-it-BF16.gguf",
            "mmproj-BF16.gguf",
            "gemma-4-E2B-it-BF16.gguf",
            "gemma-4-E2B-it-Q4_K_M.gguf",
        ]
        assert select_matching_gguf_files(e2b_files, ("*BF16*.gguf", "*F16*.gguf")) == ["gemma-4-E2B-it-BF16.gguf"]
        g26_files = [
            "MTP/mtp-gemma-4-26B-A4B-it-BF16.gguf",
            "mmproj-BF16.gguf",
            "BF16/gemma-4-26B-A4B-it-BF16-00001-of-00002.gguf",
            "BF16/gemma-4-26B-A4B-it-BF16-00002-of-00002.gguf",
        ]
        assert select_matching_gguf_files(g26_files, ("*BF16*.gguf",)) == [
            "BF16/gemma-4-26B-A4B-it-BF16-00001-of-00002.gguf",
            "BF16/gemma-4-26B-A4B-it-BF16-00002-of-00002.gguf",
        ]
        ink_files = [
            "dspark/dspark-Inkling-2-Mini-BF16.gguf",
            "Inkling-2-Mini-BF16-00001-of-00002.gguf",
            "Inkling-2-Mini-BF16-00002-of-00002.gguf",
        ]
        assert select_matching_gguf_files(ink_files, ("*BF16*.gguf",)) == [
            "Inkling-2-Mini-BF16-00001-of-00002.gguf",
            "Inkling-2-Mini-BF16-00002-of-00002.gguf",
        ]
        _ok("Auxiliary MTP/mmproj/dspark GGUF exclusion & multi-shard BF16 selection verified")

    print(f"ALL {passed}/{passed} SELF-TESTS PASSED.")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Universal BF16 9-Pillar imatrix & KLD Gate")
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU offline self-tests and exit")
    args = ap.parse_args(argv)
    if args.self_test:
        return run_self_test()
    return run_live_pipeline()


if __name__ == "__main__":
    raise SystemExit(main())
