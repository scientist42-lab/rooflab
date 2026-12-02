"""Universal Lossless Multimodal/OCR Pipeline Benchmark & Runner (`rooflab ocr-bench`).

Pure Python >= 3.10 standard library (zero mandatory external deps, zero numpy,
zero em/en-dashes). Optional graceful auto-use of `pypdfium2` (PDF rasterization)
and `PIL` (lossless margin trimming / image format conversion) only when installed.

Stages measured per page and per concurrency level:
  1. Render / Decode (`render_ms`)
  2. Patch-aligned Preprocessing & Base64 Encode (`preprocess_ms`, `vision_tokens_est`)
  3. Bounded Async Prefetch Queue (`queue_wait_ms`, `gpu_idle_gap_ms`)
  4. Streaming OpenAI Vision Inference (`/v1/chat/completions`, Keep-Alive,
     speculative-burst-aware `step_cycle_ms`, live `detect_repeat_loop` guard)
  5. Zero-Loss OCR Parity Gate (`compute_ocr_parity`: exact CER, WER, Exact Match,
     HTML/Markdown Table Structure Match, LaTeX Math Block Match)
  6. Roofline & Pipeline Bottleneck Classifier (`MEMORY_BW_BOUND`,
     `VISION_PREFILL_BOUND`, `CPU_PREFETCH_STARVED`, `KV_OR_GRAPH_CLIFF`,
     `PARITY_FAIL`, `SWAP_THRASH_VOID`)

Outputs strict finite JSON (`schema_version="1.0.0"`, `allow_nan=False`)
compatible with `rooflab compare` and `rooflab card`, plus a <= 76-column pure-ASCII
Glass-Box table renderer and deterministic RTX 3090 `chandra-ocr-2` demo mode.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import io
import json
import math
import os
import queue
import re
import statistics
import struct
import threading
import time
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .api_bench import (
    _BURST_DELTA_MS,
    _MAX_CONCURRENCY,
    _MAX_ERR_READ_BYTES,
    _MAX_JSON_READ_BYTES,
    _MAX_ROUNDS,
    _MAX_SSE_BYTES,
    _MAX_SSE_LINE_BYTES,
    _MAX_TOKENS_CAP,
    _MAX_WARMUP,
    _KeepAliveClient,
    _MemorySampler,
    _assert_finite,
    _auto_detect_model,
    _bound_int,
    _clean_ascii,
    _parse_endpoint,
    _percentile,
    _validate_api_key,
    coalesce_step_cycles_ms,
)
from .card import _atomic_write_text

__all__ = [
    "OCR_BENCH_SCHEMA_VERSION",
    "OCR_PROMPT_PRESETS",
    "OCR_VERDICTS",
    "SUPPORTED_IMAGE_EXTS",
    "OcrPageSample",
    "OcrLevelSummary",
    "PageSource",
    "PreparedPage",
    "PrefetchPageQueue",
    "build_ocr_bench_parser",
    "classify_ocr_verdict",
    "compute_ocr_parity",
    "compute_vision_tokens_est",
    "detect_repeat_loop",
    "generate_synthetic_ocr_png",
    "load_ocr_pages",
    "ocr_bench_to_json",
    "preprocess_page",
    "read_proc_vm_swap_kb",
    "render_ocr_bench_table",
    "run_ocr_bench",
    "run_ocr_bench_cli",
    "run_ocr_bench_demo",
    "trim_image_margins",
]

OCR_BENCH_SCHEMA_VERSION = "1.0.0"

OCR_PROMPT_PRESETS: dict[str, str] = {
    "chandra": (
        "Convert this document page into clean structured HTML and Markdown "
        "preserving all tables, equations, headings, and reading order without omitting any text."
    ),
    "markdown": (
        "Extract the full contents of this document page as clean Markdown, "
        "preserving headings, lists, pipe tables, and LaTeX math."
    ),
    "html": (
        "Extract the full contents of this document page as clean semantic HTML, "
        "preserving <table>, <tr>, <td>, headings, and paragraphs accurately."
    ),
    "latex": (
        "Transcribe this document page accurately with all mathematical expressions "
        "and formulas formatted in LaTeX ($...$ and $$...$$)."
    ),
}

OCR_VERDICTS: tuple[str, ...] = (
    "MEMORY_BW_BOUND",
    "VISION_PREFILL_BOUND",
    "CPU_PREFETCH_STARVED",
    "KV_OR_GRAPH_CLIFF",
    "PARITY_FAIL",
    "SWAP_THRASH_VOID",
)

SUPPORTED_IMAGE_EXTS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp")

_DEFAULT_PATCH_ALIGN = 28
_DEFAULT_MIN_KEEP_MARGIN_PX = 16
_DEFAULT_MAX_TRIM_RATIO = 0.35
_MAX_PAGES_CAP = 512
_MAX_PREFETCH = 64
_MAX_IMAGE_DIM = 16384
_MIN_IMAGE_DIM = 16

_PDF_LOCK = threading.Lock()


@dataclass(frozen=True)
class PageSource:
    """Descriptor for an input page prior to rasterization/preprocessing."""

    page_idx: int
    source_kind: str
    source_id: str
    path: Path | None = None
    width: int = 1024
    height: int = 1408


@dataclass
class PreparedPage:
    """Rasterized, preprocessed, patch-aligned, base64-encoded document page."""

    page_idx: int
    source_id: str
    image_b64: str
    mime_type: str
    data_url: str
    orig_width: int
    orig_height: int
    proc_width: int
    proc_height: int
    aligned_width: int
    aligned_height: int
    patch_align: int
    vision_tokens_est: int
    trimmed: bool
    image_bytes_len: int
    render_ms: float
    preprocess_ms: float
    queue_wait_ms: float = 0.0
    gpu_idle_gap_ms: float = 0.0


@dataclass
class OcrPageSample:
    """Single completed multimodal OCR page inference measurement."""

    ok: bool
    concurrency: int
    request_idx: int
    page_idx: int
    source_id: str
    ttft_ms: float
    wall_ms: float
    render_ms: float
    preprocess_ms: float
    queue_wait_ms: float
    gpu_idle_gap_ms: float
    vision_tokens_est: int
    output_tokens: int
    decode_tps: float
    text: str = ""
    itl_ms_samples: list[float] = field(default_factory=list)
    step_cycle_ms_samples: list[float] = field(default_factory=list)
    speculative_burst_detected: bool = False
    loop_aborted: bool = False
    loop_aborts_triggered: int = 0
    loop_retried: bool = False
    loop_recovered: bool = False
    loop_pattern: str = ""
    loop_repeats: int = 0
    token_source: str = "usage.completion_tokens"
    error: str = ""
    gpu_start_t: float = 0.0
    gpu_end_t: float = 0.0
    server_predicted_ms_per_tok: float | None = None
    server_prompt_ms_per_tok: float | None = None


@dataclass
class OcrLevelSummary:
    """Aggregated stage-by-stage OCR throughput and latency summary for concurrency C."""

    concurrency: int
    requests_total: int
    requests_ok: int
    requests_failed: int
    level_wall_s: float
    total_output_tokens: int
    pages_per_min: float
    sec_per_page_p50: float
    sec_per_page_p95: float
    render_ms_p50: float
    preprocess_ms_p50: float
    queue_wait_ms_p50: float
    gpu_idle_gap_p50_ms: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    itl_p50_ms: float
    itl_p95_ms: float
    itl_p99_ms: float
    decode_tps: float
    per_stream_decode_tps: float
    aggregate_tps: float
    step_cycle_p50_ms: float
    step_cycle_p95_ms: float
    speculative_burst_detected: bool
    vision_tokens_mean: float
    loop_aborts: int
    scaling_vs_c1: float | None = None
    server_predicted_ms_per_tok: float | None = None
    config_label: str = ""


def _png_chunk(ctype: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(ctype)
    crc = zlib.crc32(payload, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)


def _make_rgb_scanline(width: int, spans: Sequence[tuple[int, int, tuple[int, int, int]]]) -> bytes:
    """Build one filter-0 RGB PNG scanline from colored (x_start, x_end, rgb) spans."""
    buf = bytearray(b"\xff" * (width * 3))
    for x0, x1, rgb in spans:
        lo = max(0, min(width, int(x0)))
        hi = max(lo, min(width, int(x1)))
        if hi <= lo:
            continue
        color = bytes((rgb[0] & 0xFF, rgb[1] & 0xFF, rgb[2] & 0xFF))
        buf[lo * 3 : hi * 3] = color * (hi - lo)
    return b"\x00" + bytes(buf)


def generate_synthetic_ocr_png(page_idx: int = 0, width: int = 1024, height: int = 1408) -> bytes:
    """Generate a deterministic, zero-dependency synthetic OCR document page PNG.

    Produces a valid 8-bit RGB PNG with generous white outer borders (supporting
    lossless margin-trim tests), header bar, structured text lines, table grid,
    and math formula block, without any PIL/numpy dependency or tEXt metadata.
    """
    if isinstance(page_idx, bool) or int(page_idx) < 0:
        raise ValueError(f"page_idx must be a non-negative integer, got {page_idx!r}")
    p_idx = int(page_idx)
    w = _bound_int("width", width, _MIN_IMAGE_DIM, _MAX_IMAGE_DIM)
    h = _bound_int("height", height, _MIN_IMAGE_DIM, _MAX_IMAGE_DIM)

    mx = max(24, min(w // 4, w // 10))
    my = max(24, min(h // 4, h // 12))
    content_x0 = mx
    content_x1 = max(content_x0 + 8, w - mx)
    content_w = content_x1 - content_x0

    seed_bytes = hashlib.sha256(f"orion-ocr-page-{p_idx}-{w}x{h}".encode("ascii")).digest()
    white_row = b"\x00" + (b"\xff\xff\xff" * w)
    header_row = _make_rgb_scanline(
        w,
        [(content_x0, content_x0 + int(content_w * 0.62), (24, 42, 74))],
    )
    rule_row = _make_rgb_scanline(w, [(content_x0, content_x1, (64, 72, 84))])
    table_cols = 4
    col_w = max(4, content_w // table_cols)
    cell_spans: list[tuple[int, int, tuple[int, int, int]]] = []
    for col in range(table_cols + 1):
        cx = min(content_x1 - 2, content_x0 + col * col_w)
        cell_spans.append((cx, cx + 2, (64, 72, 84)))
        if col < table_cols:
            bar_x0 = cx + max(2, col_w // 8)
            bar_len = max(2, int(col_w * (0.45 + 0.1 * ((p_idx + col) % 3))))
            cell_spans.append((bar_x0, min(cx + col_w - 2, bar_x0 + bar_len), (45, 52, 64)))
    table_row = _make_rgb_scanline(w, cell_spans)
    table_border_spans = [(cx, cx + 2, (64, 72, 84)) for cx in range(content_x0, content_x1 + 1, max(4, col_w))]
    table_pad_row = _make_rgb_scanline(w, table_border_spans)

    text_templates: list[bytes] = []
    for t_idx in range(6):
        spans: list[tuple[int, int, tuple[int, int, int]]] = []
        cur = content_x0
        seg = 0
        while cur < content_x1 - 8:
            bval = seed_bytes[(p_idx + t_idx * 5 + seg) % len(seed_bytes)]
            word_w = max(4, min(content_w // 5, 8 + (bval % max(8, content_w // 10))))
            gap_w = max(2, 4 + ((bval >> 3) % 8))
            if cur + word_w > content_x1:
                break
            spans.append((cur, cur + word_w, (32, 36, 42)))
            cur += word_w + gap_w
            seg += 1
        text_templates.append(_make_rgb_scanline(w, spans))

    math_w = max(8, content_w // 2)
    math_x0 = content_x0 + (content_w - math_w) // 2
    math_row = _make_rgb_scanline(w, [(math_x0, math_x0 + math_w, (20, 76, 120))])
    footer_row = _make_rgb_scanline(
        w,
        [(content_x0 + content_w // 3, content_x0 + (2 * content_w) // 3, (110, 118, 128))],
    )

    row_plan: list[bytes] = [white_row] * h
    y_end = h - my
    y = my

    def _fill(y_start: int, thickness: int, tmpl: bytes) -> int:
        stop = min(y_end, y_start + thickness)
        for yy in range(y_start, stop):
            row_plan[yy] = tmpl
        return stop

    header_h = max(2, min(14, h // 90))
    line_h = max(2, min(8, h // 160))
    gap_h = max(2, line_h)

    y = _fill(y, header_h, header_row)
    y = min(y_end, y + gap_h)
    y = _fill(y, max(1, line_h // 2), rule_row)
    y = min(y_end, y + gap_h * 2)

    # Paragraph block
    para_lines = max(3, min(10, (y_end - y) // max(1, (line_h + gap_h) * 3)))
    for li in range(para_lines):
        if y + line_h >= y_end:
            break
        y = _fill(y, line_h, text_templates[(p_idx + li) % len(text_templates)])
        y = min(y_end, y + gap_h)

    y = min(y_end, y + gap_h * 2)
    # Table block
    table_rows = 4
    for r in range(table_rows):
        if y + line_h * 3 >= y_end:
            break
        y = _fill(y, max(1, line_h // 2), rule_row)
        y = _fill(y, gap_h, table_pad_row)
        y = _fill(y, line_h, table_row)
        y = _fill(y, gap_h, table_pad_row)
    if y + max(1, line_h // 2) < y_end:
        y = _fill(y, max(1, line_h // 2), rule_row)

    y = min(y_end, y + gap_h * 2)
    # Math block
    if y + line_h * 2 < y_end:
        y = _fill(y, line_h + 2, math_row)
        y = min(y_end, y + gap_h * 2)

    # Lower paragraph lines
    li = 0
    while y + line_h + gap_h * 3 < y_end:
        y = _fill(y, line_h, text_templates[(p_idx + li + 2) % len(text_templates)])
        y = min(y_end, y + gap_h)
        li += 1

    # Footer bar at bottom of content area
    if y_end - max(2, line_h) > my:
        _fill(y_end - max(2, line_h), max(2, line_h), footer_row)

    raw_scanlines = b"".join(row_plan)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw_scanlines, level=1)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def compute_vision_tokens_est(width: int, height: int, patch_align: int = _DEFAULT_PATCH_ALIGN) -> int:
    """Estimate vision encoder tokens as ceil(h / patch_align) * ceil(w / patch_align)."""
    w = _bound_int("width", width, 1, _MAX_IMAGE_DIM * 4)
    h = _bound_int("height", height, 1, _MAX_IMAGE_DIM * 4)
    p = _bound_int("patch_align", patch_align, 1, 512)
    return int(math.ceil(h / p) * math.ceil(w / p))


def _import_pil_image() -> Any | None:
    try:
        from PIL import Image

        return Image
    except Exception:
        return None


def _import_pypdfium2() -> Any | None:
    try:
        import pypdfium2 as pdfium

        return pdfium
    except Exception:
        return None


def _parse_image_dimensions_stdlib(raw: bytes, ext_hint: str = "") -> tuple[int, int, str]:
    """Parse (width, height, mime_type) from PNG, JPEG, or WebP bytes in pure stdlib."""
    if raw.startswith(b"\x89PNG\r\n\x1a\n") and len(raw) >= 24 and raw[12:16] == b"IHDR":
        w, h = struct.unpack(">II", raw[16:24])
        if w > 0 and h > 0:
            return int(w), int(h), "image/png"

    if raw.startswith(b"\xff\xd8"):
        pos = 2
        n = len(raw)
        while pos + 4 <= n:
            if raw[pos] != 0xFF:
                pos += 1
                continue
            while pos < n and raw[pos] == 0xFF:
                pos += 1
            if pos >= n:
                break
            marker = raw[pos]
            pos += 1
            if marker in (0xD8, 0xD9, 0x00) or (0xD0 <= marker <= 0xD7):
                continue
            if pos + 2 > n:
                break
            seg_len = struct.unpack(">H", raw[pos : pos + 2])[0]
            if seg_len < 2 or pos + seg_len > n:
                break
            if (0xC0 <= marker <= 0xCF) and marker not in (0xC4, 0xC8, 0xCC):
                if pos + 7 <= n:
                    h, w = struct.unpack(">HH", raw[pos + 3 : pos + 7])
                    if w > 0 and h > 0:
                        return int(w), int(h), "image/jpeg"
            pos += seg_len

    if len(raw) >= 30 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        chunk_id = raw[12:16]
        if chunk_id == b"VP8 " and len(raw) >= 30 and raw[23:26] == b"\x9d\x01\x2a":
            w_raw, h_raw = struct.unpack("<HH", raw[26:30])
            w = w_raw & 0x3FFF
            h = h_raw & 0x3FFF
            if w > 0 and h > 0:
                return int(w), int(h), "image/webp"
        elif chunk_id == b"VP8L" and len(raw) >= 25 and raw[20] == 0x2F:
            bits = struct.unpack("<I", raw[21:25])[0]
            w = (bits & 0x3FFF) + 1
            h = ((bits >> 14) & 0x3FFF) + 1
            if w > 0 and h > 0:
                return int(w), int(h), "image/webp"
        elif chunk_id == b"VP8X" and len(raw) >= 30:
            w = 1 + int.from_bytes(raw[24:27], "little")
            h = 1 + int.from_bytes(raw[27:30], "little")
            if w > 0 and h > 0:
                return int(w), int(h), "image/webp"

    pil_img = _import_pil_image()
    if pil_img is not None:
        with pil_img.open(io.BytesIO(raw)) as im:
            w, h = im.size
            fmt = (im.format or ext_hint.lstrip(".") or "png").lower()
            mime = "image/jpeg" if fmt in ("jpg", "jpeg") else f"image/{fmt}"
            return int(w), int(h), mime

    raise ValueError(f"Unsupported or unreadable image format (hint={ext_hint!r}, bytes={len(raw)})")


def _clamp_axis_crop(
    orig_len: int,
    c0: int,
    c1: int,
    content0: int,
    content1: int,
    max_trim_ratio: float,
) -> tuple[int, int]:
    """Ensure trimmed span [c0, c1] preserves [content0, content1] and respects max_trim_ratio."""
    c0 = max(0, min(content0, c0))
    c1 = min(orig_len, max(content1, c1))
    min_len = max(1, int(math.ceil(orig_len * (1.0 - max_trim_ratio))))
    cur_len = c1 - c0
    if cur_len >= min_len:
        return c0, c1
    need = min_len - cur_len
    expand_left = need // 2
    expand_right = need - expand_left
    new0 = max(0, c0 - expand_left)
    rem_left = expand_left - (c0 - new0)
    new1 = min(orig_len, c1 + expand_right + rem_left)
    if new1 - new0 < min_len:
        new0 = max(0, new1 - min_len)
    new0 = min(new0, content0)
    new1 = max(new1, content1)
    return new0, new1


def trim_image_margins(
    image_bytes: bytes,
    *,
    min_keep_margin_px: int = _DEFAULT_MIN_KEEP_MARGIN_PX,
    max_trim_ratio: float = _DEFAULT_MAX_TRIM_RATIO,
    white_threshold: int = 250,
    ext_hint: str = "",
) -> tuple[bytes, tuple[int, int], tuple[int, int], bool]:
    """Losslessly trim pure-white outer borders when PIL is installed.

    Never clips non-white content, retains at least `min_keep_margin_px` around
    content bounds, and trims at most `max_trim_ratio` per dimension.
    Gracefully returns original bytes unmodified if PIL is unavailable.
    """
    keep_px = _bound_int("min_keep_margin_px", min_keep_margin_px, 0, 1024)
    ratio = float(max_trim_ratio)
    if not math.isfinite(ratio) or ratio < 0.0 or ratio > 0.9:
        raise ValueError(f"max_trim_ratio must be in [0.0, 0.9], got {max_trim_ratio!r}")
    thresh = _bound_int("white_threshold", white_threshold, 128, 255)

    orig_w, orig_h, _mime = _parse_image_dimensions_stdlib(image_bytes, ext_hint=ext_hint)
    pil_img = _import_pil_image()
    if pil_img is None or ratio <= 0.0:
        return image_bytes, (orig_w, orig_h), (orig_w, orig_h), False

    with pil_img.open(io.BytesIO(image_bytes)) as im:
        orig_w, orig_h = im.size
        gray = im.convert("L")
        mask = gray.point(lambda px: 255 if px < thresh else 0)
        bbox = mask.getbbox()
        if bbox is None:
            return image_bytes, (orig_w, orig_h), (orig_w, orig_h), False

        bx0, by0, bx1, by1 = bbox
        cx0 = max(0, bx0 - keep_px)
        cy0 = max(0, by0 - keep_px)
        cx1 = min(orig_w, bx1 + keep_px)
        cy1 = min(orig_h, by1 + keep_px)

        cx0, cx1 = _clamp_axis_crop(orig_w, cx0, cx1, bx0, bx1, ratio)
        cy0, cy1 = _clamp_axis_crop(orig_h, cy0, cy1, by0, by1, ratio)

        if cx0 == 0 and cy0 == 0 and cx1 == orig_w and cy1 == orig_h:
            return image_bytes, (orig_w, orig_h), (orig_w, orig_h), False

        cropped = im.crop((cx0, cy0, cx1, cy1))
        out_buf = io.BytesIO()
        cropped.save(out_buf, format="PNG")
        new_w, new_h = cropped.size
        return out_buf.getvalue(), (orig_w, orig_h), (int(new_w), int(new_h)), True


def _pad_bytes_to_patch_grid(image_bytes: bytes, patch_align: int) -> tuple[bytes, int, int, str]:
    """Pad image bottom/right with white to an exact multiple of patch_align when PIL is available."""
    w, h, mime = _parse_image_dimensions_stdlib(image_bytes)
    aligned_w = int(math.ceil(w / patch_align) * patch_align)
    aligned_h = int(math.ceil(h / patch_align) * patch_align)
    if w == aligned_w and h == aligned_h:
        return image_bytes, w, h, mime
    pil_img = _import_pil_image()
    if pil_img is None:
        return image_bytes, w, h, mime
    with pil_img.open(io.BytesIO(image_bytes)) as im:
        rgb = im.convert("RGB")
        canvas = pil_img.new("RGB", (aligned_w, aligned_h), (255, 255, 255))
        canvas.paste(rgb, (0, 0))
        buf = io.BytesIO()
        canvas.save(buf, format="PNG")
        return buf.getvalue(), aligned_w, aligned_h, "image/png"


def load_ocr_pages(
    input_path: str | Path | None = None,
    *,
    num_pages: int = 4,
    max_pages: int | None = None,
    width: int = 1024,
    height: int = 1408,
) -> list[PageSource]:
    """Load OCR page sources from a PDF, image file, image directory, or synthetic PNG generator."""
    cap = _bound_int("max_pages", max_pages, 1, _MAX_PAGES_CAP) if max_pages is not None else None
    if input_path is None:
        n_synth = _bound_int("num_pages", cap if cap is not None else num_pages, 1, _MAX_PAGES_CAP)
        w = _bound_int("width", width, _MIN_IMAGE_DIM, _MAX_IMAGE_DIM)
        h = _bound_int("height", height, _MIN_IMAGE_DIM, _MAX_IMAGE_DIM)
        return [
            PageSource(
                page_idx=i,
                source_kind="synthetic",
                source_id=f"synthetic:{i}",
                path=None,
                width=w,
                height=h,
            )
            for i in range(n_synth)
        ]

    p = Path(input_path)
    if not p.exists():
        raise FileNotFoundError(f"OCR input path does not exist: {p}")

    if p.is_dir():
        files = sorted(
            f
            for f in p.iterdir()
            if f.is_file() and f.suffix.lower() in SUPPORTED_IMAGE_EXTS
        )
        if not files:
            raise ValueError(f"No supported images ({', '.join(SUPPORTED_IMAGE_EXTS)}) found in {p}")
        if cap is not None:
            files = files[:cap]
        return [
            PageSource(page_idx=i, source_kind="image", source_id=f.name, path=f)
            for i, f in enumerate(files)
        ]

    ext = p.suffix.lower()
    if ext == ".pdf":
        pdfium = _import_pypdfium2()
        if pdfium is None:
            raise RuntimeError(
                "PDF input requires optional dependency 'pypdfium2' "
                "(install pypdfium2 or pass an image file/folder or synthetic pages)"
            )
        with _PDF_LOCK:
            doc = pdfium.PdfDocument(str(p))
            try:
                total_pdf_pages = len(doc)
            finally:
                doc.close()
        if total_pdf_pages <= 0:
            raise ValueError(f"PDF contains 0 pages: {p}")
        count = min(total_pdf_pages, cap) if cap is not None else min(total_pdf_pages, _MAX_PAGES_CAP)
        return [
            PageSource(page_idx=i, source_kind="pdf", source_id=f"{p.name}#p{i}", path=p)
            for i in range(count)
        ]

    if ext in SUPPORTED_IMAGE_EXTS:
        return [PageSource(page_idx=0, source_kind="image", source_id=p.name, path=p)]

    raise ValueError(
        f"Unsupported OCR input {p.name!r}; expected .pdf or {', '.join(SUPPORTED_IMAGE_EXTS)}"
    )


def _rasterize_source(source: PageSource, *, dpi: int = 144) -> tuple[bytes, str]:
    if source.source_kind == "synthetic":
        return generate_synthetic_ocr_png(source.page_idx, width=source.width, height=source.height), ".png"

    if source.source_kind == "image":
        if source.path is None:
            raise ValueError(f"Missing image path for {source.source_id}")
        return source.path.read_bytes(), source.path.suffix.lower()

    if source.source_kind == "pdf":
        if source.path is None:
            raise ValueError(f"Missing PDF path for {source.source_id}")
        pdfium = _import_pypdfium2()
        if pdfium is None:
            raise RuntimeError("PDF rendering requires optional 'pypdfium2' package")
        scale = max(0.5, float(dpi) / 72.0)
        with _PDF_LOCK:
            doc = pdfium.PdfDocument(str(source.path))
            try:
                page = doc[source.page_idx]
                try:
                    bitmap = page.render(scale=scale)
                    pil_obj = bitmap.to_pil()
                    buf = io.BytesIO()
                    pil_obj.save(buf, format="PNG")
                    return buf.getvalue(), ".png"
                finally:
                    page.close()
            finally:
                doc.close()

    raise ValueError(f"Unsupported PageSource kind: {source.source_kind!r}")


def preprocess_page(
    source: PageSource,
    *,
    trim_margins: bool = False,
    min_keep_margin_px: int = _DEFAULT_MIN_KEEP_MARGIN_PX,
    max_trim_ratio: float = _DEFAULT_MAX_TRIM_RATIO,
    patch_align: int = _DEFAULT_PATCH_ALIGN,
    pad_to_patch: bool = False,
    dpi: int = 144,
    render_hook: Callable[[PageSource], bytes] | None = None,
) -> PreparedPage:
    """Render, optionally trim margins, compute 28px patch grid tokens, and base64-encode a page."""
    p_align = _bound_int("patch_align", patch_align, 1, 512)

    t_r0 = time.perf_counter()
    if render_hook is not None:
        raw_bytes = bytes(render_hook(source))
        ext_hint = ".png"
    else:
        raw_bytes, ext_hint = _rasterize_source(source, dpi=dpi)
    render_ms = max(0.0, (time.perf_counter() - t_r0) * 1000.0)

    t_p0 = time.perf_counter()
    orig_w, orig_h, mime = _parse_image_dimensions_stdlib(raw_bytes, ext_hint=ext_hint)
    proc_bytes = raw_bytes
    proc_w, proc_h = orig_w, orig_h
    trimmed = False

    if trim_margins:
        proc_bytes, (orig_w, orig_h), (proc_w, proc_h), trimmed = trim_image_margins(
            raw_bytes,
            min_keep_margin_px=min_keep_margin_px,
            max_trim_ratio=max_trim_ratio,
            ext_hint=ext_hint,
        )
        if trimmed:
            mime = "image/png"

    if pad_to_patch:
        proc_bytes, proc_w, proc_h, mime = _pad_bytes_to_patch_grid(proc_bytes, p_align)
    elif mime != "image/png":
        pil_img = _import_pil_image()
        if pil_img is not None:
            with pil_img.open(io.BytesIO(proc_bytes)) as im:
                buf = io.BytesIO()
                im.convert("RGB").save(buf, format="PNG")
                proc_bytes = buf.getvalue()
                mime = "image/png"

    aligned_w = int(math.ceil(proc_w / p_align) * p_align)
    aligned_h = int(math.ceil(proc_h / p_align) * p_align)
    vision_tokens = compute_vision_tokens_est(proc_w, proc_h, patch_align=p_align)
    b64 = base64.b64encode(proc_bytes).decode("ascii")
    data_url = f"data:{mime};base64,{b64}"
    preprocess_ms = max(0.0, (time.perf_counter() - t_p0) * 1000.0)

    return PreparedPage(
        page_idx=source.page_idx,
        source_id=source.source_id,
        image_b64=b64,
        mime_type=mime,
        data_url=data_url,
        orig_width=orig_w,
        orig_height=orig_h,
        proc_width=proc_w,
        proc_height=proc_h,
        aligned_width=aligned_w,
        aligned_height=aligned_h,
        patch_align=p_align,
        vision_tokens_est=vision_tokens,
        trimmed=trimmed,
        image_bytes_len=len(proc_bytes),
        render_ms=round(render_ms, 3),
        preprocess_ms=round(preprocess_ms, 3),
    )


class PrefetchPageQueue:
    """Bounded async producer-consumer page rasterizer and preprocessor.

    Maintains a bounded pool (`prefetch`) preparing pages ahead of GPU inference
    while recording per-page `render_ms`, `preprocess_ms`, `queue_wait_ms`, and
    `gpu_idle_gap_ms` (merged GPU active interval gaps exposing `CPU_PREFETCH_STARVED`).
    """

    def __init__(
        self,
        pages: Sequence[PageSource],
        *,
        prefetch: int = 4,
        trim_margins: bool = False,
        min_keep_margin_px: int = _DEFAULT_MIN_KEEP_MARGIN_PX,
        max_trim_ratio: float = _DEFAULT_MAX_TRIM_RATIO,
        patch_align: int = _DEFAULT_PATCH_ALIGN,
        pad_to_patch: bool = False,
        dpi: int = 144,
        prepare_fn: Callable[[PageSource], PreparedPage] | None = None,
    ) -> None:
        self._pages = list(pages)
        self.prefetch = _bound_int("prefetch", prefetch, 0, _MAX_PREFETCH)
        self._trim_margins = bool(trim_margins)
        self._min_keep_margin_px = int(min_keep_margin_px)
        self._max_trim_ratio = float(max_trim_ratio)
        self._patch_align = int(patch_align)
        self._pad_to_patch = bool(pad_to_patch)
        self._dpi = int(dpi)
        self._prepare_fn = prepare_fn

        self._lock = threading.Lock()
        self._started = False
        self._closed = False
        self._pool: concurrent.futures.ThreadPoolExecutor | None = None
        self._producer_thread: threading.Thread | None = None
        self._sem: threading.BoundedSemaphore | None = None
        self._queue: queue.Queue[tuple[int, concurrent.futures.Future[PreparedPage]] | None] = queue.Queue(
            maxsize=max(1, self.prefetch)
        )
        self._inline_idx = 0
        self._stop_event = threading.Event()
        self._records: dict[int, dict[str, float]] = {}
        self._gpu_spans: list[tuple[int, float, float]] = []

    def _run_prepare(self, src: PageSource) -> PreparedPage:
        if self._prepare_fn is not None:
            return self._prepare_fn(src)
        return preprocess_page(
            src,
            trim_margins=self._trim_margins,
            min_keep_margin_px=self._min_keep_margin_px,
            max_trim_ratio=self._max_trim_ratio,
            patch_align=self._patch_align,
            pad_to_patch=self._pad_to_patch,
            dpi=self._dpi,
        )

    def start(self) -> PrefetchPageQueue:
        with self._lock:
            if self._started or self._closed:
                return self
            self._started = True
            if self.prefetch == 0 or not self._pages:
                return self
            self._sem = threading.BoundedSemaphore(self.prefetch)
            self._pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=self.prefetch,
                thread_name_prefix="ocr-prefetch",
            )
            self._producer_thread = threading.Thread(
                target=self._produce,
                name="ocr-prefetch-dispatch",
                daemon=True,
            )
            self._producer_thread.start()
        return self

    def _produce(self) -> None:
        assert self._sem is not None
        assert self._pool is not None
        try:
            for seq_idx, src in enumerate(self._pages):
                if self._stop_event.is_set():
                    break
                while not self._sem.acquire(timeout=0.05):
                    if self._stop_event.is_set():
                        return
                if self._stop_event.is_set():
                    self._sem.release()
                    return
                fut = self._pool.submit(self._run_prepare, src)
                while not self._stop_event.is_set():
                    try:
                        self._queue.put((seq_idx, fut), timeout=0.05)
                        break
                    except queue.Full:
                        continue
        finally:
            while not self._stop_event.is_set():
                try:
                    self._queue.put(None, timeout=0.05)
                    break
                except queue.Full:
                    continue

    def get(self, timeout: float | None = 120.0) -> tuple[int, PreparedPage] | None:
        """Pull the next prepared page in order; returns None when exhausted."""
        if not self._started:
            self.start()
        t_wait_0 = time.perf_counter()

        if self.prefetch == 0:
            with self._lock:
                if self._inline_idx >= len(self._pages):
                    return None
                seq_idx = self._inline_idx
                src = self._pages[seq_idx]
                self._inline_idx += 1
            prep = self._run_prepare(src)
            q_wait_ms = max(0.0, (time.perf_counter() - t_wait_0) * 1000.0)
            prep.queue_wait_ms = round(q_wait_ms, 3)
            with self._lock:
                self._records[seq_idx] = {
                    "render_ms": float(prep.render_ms),
                    "preprocess_ms": float(prep.preprocess_ms),
                    "queue_wait_ms": float(prep.queue_wait_ms),
                    "gpu_idle_gap_ms": 0.0,
                }
            return seq_idx, prep

        item = self._queue.get(timeout=timeout)
        if item is None:
            # Put sentinel back for other concurrent consumer workers!
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass
            return None

        seq_idx, fut = item
        try:
            prep = fut.result(timeout=timeout)
        finally:
            if self._sem is not None:
                try:
                    self._sem.release()
                except ValueError:
                    pass
        q_wait_ms = max(0.0, (time.perf_counter() - t_wait_0) * 1000.0)
        prep.queue_wait_ms = round(q_wait_ms, 3)
        with self._lock:
            self._records[seq_idx] = {
                "render_ms": float(prep.render_ms),
                "preprocess_ms": float(prep.preprocess_ms),
                "queue_wait_ms": float(prep.queue_wait_ms),
                "gpu_idle_gap_ms": 0.0,
            }
        return seq_idx, prep

    def record_gpu_span(self, seq_idx: int, start_t: float, end_t: float) -> float:
        """Record a completed GPU inference span and return its measured GPU idle gap (ms)."""
        s_t = float(start_t)
        e_t = max(s_t, float(end_t))
        with self._lock:
            self._gpu_spans.append((int(seq_idx), s_t, e_t))
            gaps = self._compute_gaps_locked()
            gap_ms = gaps.get(int(seq_idx), 0.0)
            if int(seq_idx) in self._records:
                self._records[int(seq_idx)]["gpu_idle_gap_ms"] = gap_ms
            return gap_ms

    def _compute_gaps_locked(self) -> dict[int, float]:
        if not self._gpu_spans:
            return {}
        ordered = sorted(self._gpu_spans, key=lambda x: (x[1], x[2], x[0]))
        gaps: dict[int, float] = {}
        first_idx, first_start, first_end = ordered[0]
        first_wait = float(self._records.get(first_idx, {}).get("queue_wait_ms", 0.0))
        gaps[first_idx] = round(first_wait, 3)
        active_end = first_end
        for seq_idx, start_t, end_t in ordered[1:]:
            gap_ms = max(0.0, (start_t - active_end) * 1000.0)
            gaps[seq_idx] = round(gap_ms, 3)
            if end_t > active_end:
                active_end = end_t
        return gaps

    def timings(self) -> list[dict[str, float]]:
        """Return ordered per-page stage timing dicts."""
        with self._lock:
            gaps = self._compute_gaps_locked()
            out: list[dict[str, float]] = []
            for seq_idx in sorted(self._records):
                rec = dict(self._records[seq_idx])
                if seq_idx in gaps:
                    rec["gpu_idle_gap_ms"] = gaps[seq_idx]
                out.append(rec)
            return out

    def summary(self) -> dict[str, float]:
        """Return p50/p95 stage timing summary across all dequeued pages."""
        rows = self.timings()
        renders = [r["render_ms"] for r in rows]
        preps = [r["preprocess_ms"] for r in rows]
        waits = [r["queue_wait_ms"] for r in rows]
        gaps = [r["gpu_idle_gap_ms"] for r in rows]
        return {
            "pages_dequeued": float(len(rows)),
            "render_ms_p50": round(_percentile(renders, 50.0), 3),
            "preprocess_ms_p50": round(_percentile(preps, 50.0), 3),
            "queue_wait_ms_p50": round(_percentile(waits, 50.0), 3),
            "queue_wait_ms_p95": round(_percentile(waits, 95.0), 3),
            "gpu_idle_gap_p50_ms": round(_percentile(gaps, 50.0), 3),
            "gpu_idle_gap_p95_ms": round(_percentile(gaps, 95.0), 3),
        }

    def __iter__(self) -> Any:
        self.start()
        while True:
            item = self.get()
            if item is None:
                break
            seq_idx, prep = item
            t0 = time.perf_counter()
            yield prep
            t1 = time.perf_counter()
            gap_ms = self.record_gpu_span(seq_idx, t0, t1)
            prep.gpu_idle_gap_ms = gap_ms

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._stop_event.set()
            pool = self._pool
            prod = self._producer_thread
            self._pool = None
            self._producer_thread = None
        if prod is not None and prod.is_alive():
            prod.join(timeout=2.0)
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)

    def __enter__(self) -> PrefetchPageQueue:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _is_nontrivial_loop_unit(unit: str) -> bool:
    stripped = unit.strip()
    if len(stripped) < 4 or len(set(stripped)) < 2:
        return False
    return any(ch.isalnum() for ch in unit)


def detect_repeat_loop(
    text: str,
    *,
    min_unit_len: int = 6,
    max_unit_len: int = 80,
    min_repeats: int = 12,
    tail_only: bool = False,
) -> dict[str, Any] | None:
    """Detect pathological consecutive substring loops (e.g. `<td></td>` or `\\hline ` x >= 12).

    Ignores normal Markdown pipe-table dividers (`|---|---|`), horizontal rules,
    and pure whitespace padding. Returns match metadata dict when detected, else None.
    """
    if not text:
        return None
    min_u = max(4, int(min_unit_len))
    max_u = max(min_u, int(max_unit_len))
    min_rep = max(2, int(min_repeats))
    if len(text) < min_u * min_rep:
        return None

    # 1. Fast O(max_u) suffix check (streaming hot path)
    tail_cap = max_u * min_rep + max_u
    tail = text[-tail_cap:] if len(text) > tail_cap else text
    max_k = min(max_u, len(tail) // min_rep)
    for k in range(min_u, max_k + 1):
        unit = tail[-k:]
        if tail[-2 * k : -k] != unit:
            continue
        if not _is_nontrivial_loop_unit(unit):
            continue
        pos = len(tail) - k
        reps = 1
        while pos >= k and tail[pos - k : pos] == unit:
            reps += 1
            pos -= k
        if reps >= min_rep:
            return {
                "detected": True,
                "pattern": unit,
                "unit_len": k,
                "repeats": reps,
                "at_tail": True,
            }

    if tail_only:
        return None

    # 2. General scan anywhere in text (bounded windowing)
    pattern = re.compile(rf"(.{{{min_u},{max_u}}}?)\1{{{min_rep - 1},}}", re.DOTALL)
    win_size = 8192
    overlap = max_u * min_rep + max_u
    step = max(1024, win_size - overlap)
    n = len(text)
    pos = 0
    while pos < n:
        chunk = text[pos : pos + win_size]
        for m in pattern.finditer(chunk):
            unit = m.group(1)
            if not _is_nontrivial_loop_unit(unit):
                continue
            reps = len(m.group(0)) // max(1, len(unit))
            if reps >= min_rep:
                return {
                    "detected": True,
                    "pattern": unit,
                    "unit_len": len(unit),
                    "repeats": reps,
                    "at_tail": (pos + m.end() == n),
                }
        if pos + win_size >= n:
            break
        pos += step
    return None


def _levenshtein(a: Sequence[Any], b: Sequence[Any]) -> int:
    """Exact Myers bit-parallel Levenshtein edit distance in pure Python stdlib."""
    if a == b:
        return 0
    start = 0
    na = len(a)
    nb = len(b)
    while start < na and start < nb and a[start] == b[start]:
        start += 1
    while na > start and nb > start and a[na - 1] == b[nb - 1]:
        na -= 1
        nb -= 1
    a_sub = a[start:na]
    b_sub = b[start:nb]
    if not a_sub:
        return len(b_sub)
    if not b_sub:
        return len(a_sub)
    if len(a_sub) < len(b_sub):
        a_sub, b_sub = b_sub, a_sub

    m = len(b_sub)
    peq: dict[Any, int] = {}
    for i, item in enumerate(b_sub):
        peq[item] = peq.get(item, 0) | (1 << i)
    mask = (1 << m) - 1
    vp = mask
    vn = 0
    score = m
    high_bit = 1 << (m - 1)
    for item in a_sub:
        eq = peq.get(item, 0)
        xv = eq | vn
        xh = (((eq & vp) + vp) ^ vp) | eq
        ph = vn | (~(xh | vp) & mask)
        mh = vp & xh
        if ph & high_bit:
            score += 1
        elif mh & high_bit:
            score -= 1
        ph = ((ph << 1) | 1) & mask
        mh = (mh << 1) & mask
        vp = mh | (~(xv | ph) & mask)
        vn = ph & xv
    return score


_MD_PIPE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_MD_PIPE_SEP_RE = re.compile(r"^\s*\|(?:\s*:?-{2,}:?\s*\|)+\s*$")
_DISPLAY_DOLLAR_RE = re.compile(r"(?<!\\)\$\$(.+?)(?<!\\)\$\$", re.DOTALL)
_DISPLAY_BRACKET_RE = re.compile(r"\\\[(.+?)\\\]", re.DOTALL)
_INLINE_DOLLAR_RE = re.compile(r"(?<!\\)\$(?!\$)([^$\n]+?)(?<!\\)\$")
_INLINE_PAREN_RE = re.compile(r"\\\((.+?)\\\)", re.DOTALL)


def _extract_table_signature(text: str) -> dict[str, Any]:
    html_counts = {
        "table": len(re.findall(r"<table\b", text, re.IGNORECASE)),
        "tr": len(re.findall(r"<tr\b", text, re.IGNORECASE)),
        "td": len(re.findall(r"<td\b", text, re.IGNORECASE)),
        "th": len(re.findall(r"<th\b", text, re.IGNORECASE)),
    }
    md_tables: list[tuple[int, int]] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if _MD_PIPE_ROW_RE.match(lines[i]):
            j = i
            block: list[str] = []
            while j < len(lines) and _MD_PIPE_ROW_RE.match(lines[j]):
                block.append(lines[j])
                j += 1
            if len(block) >= 2 and any(_MD_PIPE_SEP_RE.match(ln) for ln in block[1:3]):
                col_counts = [
                    max(0, len([cell for cell in ln.strip().strip("|").split("|")]))
                    for ln in block
                ]
                data_rows = sum(1 for ln in block if not _MD_PIPE_SEP_RE.match(ln))
                md_tables.append((data_rows, max(col_counts) if col_counts else 0))
            i = j
        else:
            i += 1
    return {
        "html": html_counts,
        "md_tables": md_tables,
        "has_tables": any(v > 0 for v in html_counts.values()) or bool(md_tables),
    }


def _extract_latex_blocks(text: str) -> list[str]:
    blocks: list[tuple[int, str]] = []
    masked = list(text)

    def _mask(start: int, end: int) -> None:
        for idx in range(start, end):
            masked[idx] = " "

    for pat, prefix in ((_DISPLAY_DOLLAR_RE, "$$"), (_DISPLAY_BRACKET_RE, "\\[")):
        for m in pat.finditer(text):
            blocks.append((m.start(), f"{prefix}:{' '.join(m.group(1).split())}"))
            _mask(m.start(), m.end())

    rem_text = "".join(masked)
    for pat, prefix in ((_INLINE_DOLLAR_RE, "$"), (_INLINE_PAREN_RE, "\\(")):
        for m in pat.finditer(rem_text):
            inner = " ".join(m.group(1).split())
            if inner:
                blocks.append((m.start(), f"{prefix}:{inner}"))

    blocks.sort(key=lambda item: item[0])
    return [b for _, b in blocks]


def _normalize_baseline_pages(
    baseline_pages: Sequence[str | Mapping[str, Any]] | Mapping[str, Any],
) -> dict[int, str]:
    if isinstance(baseline_pages, Mapping):
        if "pages" in baseline_pages and isinstance(baseline_pages["pages"], Sequence):
            return _normalize_baseline_pages(baseline_pages["pages"])
        out_map: dict[int, str] = {}
        for k, v in baseline_pages.items():
            idx = int(k)
            if isinstance(v, Mapping):
                out_map[idx] = str(v.get("text") if v.get("text") is not None else v.get("output") or "")
            else:
                out_map[idx] = str(v)
        return out_map

    out: dict[int, str] = {}
    for pos, item in enumerate(baseline_pages):
        if isinstance(item, Mapping):
            idx = int(item["page_idx"]) if "page_idx" in item else pos
            txt = item.get("text")
            if txt is None:
                txt = item.get("output", item.get("content", ""))
            out[idx] = str(txt)
        else:
            out[pos] = str(item)
    return out


def _normalize_candidate_pages(
    candidate_pages: Sequence[str | Mapping[str, Any] | OcrPageSample] | Mapping[str, Any],
) -> list[tuple[int, str]]:
    if isinstance(candidate_pages, Mapping):
        if "pages" in candidate_pages and isinstance(candidate_pages["pages"], Sequence):
            return _normalize_candidate_pages(candidate_pages["pages"])
        return [(int(k), str(v)) for k, v in sorted(candidate_pages.items(), key=lambda kv: int(kv[0]))]

    out: list[tuple[int, str]] = []
    for pos, item in enumerate(candidate_pages):
        if isinstance(item, OcrPageSample):
            out.append((item.page_idx, item.text))
        elif isinstance(item, Mapping):
            idx = int(item["page_idx"]) if "page_idx" in item else pos
            txt = item.get("text")
            if txt is None:
                txt = item.get("output", item.get("content", ""))
            out.append((idx, str(txt)))
        else:
            out.append((pos, str(item)))
    return out


def compute_ocr_parity(
    candidate_pages: Sequence[str | Mapping[str, Any] | OcrPageSample] | Mapping[str, Any],
    baseline_pages: Sequence[str | Mapping[str, Any]] | Mapping[str, Any],
    *,
    max_cer_pct: float = 0.0,
) -> dict[str, Any]:
    """Compute pure-stdlib OCR parity metrics (CER, WER, Exact, Table, LaTeX) and pass/fail gate."""
    max_cer = float(max_cer_pct)
    if not math.isfinite(max_cer) or max_cer < 0.0:
        raise ValueError(f"max_cer_pct must be finite >= 0.0, got {max_cer_pct!r}")

    ref_map = _normalize_baseline_pages(baseline_pages)
    cand_list = _normalize_candidate_pages(candidate_pages)
    if not ref_map or not cand_list:
        raise ValueError("Both candidate_pages and baseline_pages must be non-empty")

    total_char_edits = 0
    total_ref_chars = 0
    total_word_edits = 0
    total_ref_words = 0
    exact_matches = 0
    table_matches = 0
    latex_matches = 0
    tables_evaluated = 0
    latex_blocks_evaluated = 0
    page_cers: list[float] = []
    page_wers: list[float] = []
    per_page: list[dict[str, Any]] = []

    for pos, (page_idx, hyp) in enumerate(cand_list):
        if page_idx in ref_map:
            ref = ref_map[page_idx]
        elif pos in ref_map:
            ref = ref_map[pos]
        else:
            raise ValueError(f"Missing baseline reference for page_idx={page_idx}")

        char_edits = _levenshtein(ref, hyp)
        ref_chars = len(ref)
        if ref_chars > 0:
            p_cer = (char_edits / float(ref_chars)) * 100.0
        else:
            p_cer = 0.0 if char_edits == 0 else 100.0

        ref_words = ref.split()
        hyp_words = hyp.split()
        word_edits = _levenshtein(ref_words, hyp_words)
        ref_w_cnt = len(ref_words)
        if ref_w_cnt > 0:
            p_wer = (word_edits / float(ref_w_cnt)) * 100.0
        else:
            p_wer = 0.0 if word_edits == 0 else 100.0

        is_exact = ref == hyp
        ref_tbl = _extract_table_signature(ref)
        hyp_tbl = _extract_table_signature(hyp)
        tbl_ok = ref_tbl["html"] == hyp_tbl["html"] and ref_tbl["md_tables"] == hyp_tbl["md_tables"]
        if ref_tbl["has_tables"] or hyp_tbl["has_tables"]:
            tables_evaluated += 1

        ref_lat = _extract_latex_blocks(ref)
        hyp_lat = _extract_latex_blocks(hyp)
        lat_ok = ref_lat == hyp_lat
        latex_blocks_evaluated += len(ref_lat)

        total_char_edits += char_edits
        total_ref_chars += ref_chars
        total_word_edits += word_edits
        total_ref_words += ref_w_cnt
        exact_matches += 1 if is_exact else 0
        table_matches += 1 if tbl_ok else 0
        latex_matches += 1 if lat_ok else 0
        page_cers.append(p_cer)
        page_wers.append(p_wer)

        per_page.append(
            {
                "page_idx": page_idx,
                "cer_pct": round(p_cer, 4),
                "wer_pct": round(p_wer, 4),
                "exact_match": is_exact,
                "table_structure_match": tbl_ok,
                "latex_block_match": lat_ok,
                "char_edits": char_edits,
                "ref_chars": ref_chars,
                "word_edits": word_edits,
                "ref_words": ref_w_cnt,
            }
        )

    n = len(per_page)
    if total_ref_chars > 0:
        mean_cer = (total_char_edits / float(total_ref_chars)) * 100.0
    else:
        mean_cer = statistics.mean(page_cers) if page_cers else 0.0

    if total_ref_words > 0:
        mean_wer = (total_word_edits / float(total_ref_words)) * 100.0
    else:
        mean_wer = statistics.mean(page_wers) if page_wers else 0.0

    exact_ratio = exact_matches / float(n)
    table_ratio = table_matches / float(n)
    latex_ratio = latex_matches / float(n)
    parity_passed = bool(mean_cer <= max_cer)

    return {
        "evaluated": True,
        "pages_compared": n,
        "cer_pct": round(mean_cer, 4),
        "mean_cer_pct": round(mean_cer, 4),
        "macro_cer_pct": round(statistics.mean(page_cers), 4),
        "wer_pct": round(mean_wer, 4),
        "mean_wer_pct": round(mean_wer, 4),
        "exact_match_ratio": round(exact_ratio, 4),
        "exact_match_pct": round(exact_ratio * 100.0, 2),
        "table_structure_match_ratio": round(table_ratio, 4),
        "table_match_pct": round(table_ratio * 100.0, 2),
        "tables_evaluated": tables_evaluated,
        "latex_block_match_ratio": round(latex_ratio, 4),
        "latex_match_pct": round(latex_ratio * 100.0, 2),
        "latex_blocks_evaluated": latex_blocks_evaluated,
        "max_cer_pct": round(max_cer, 4),
        "parity_passed": parity_passed,
        "per_page": per_page,
    }


def read_proc_vm_swap_kb(pid: int | None = None) -> int:
    """Read VmSwap (kB) from `/proc/<pid>/status` (or `/proc/self/status`); returns 0 if unavailable."""
    target = "self" if pid is None else str(int(pid))
    path = Path(f"/proc/{target}/status")
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return 0
    m = re.search(r"^VmSwap:\s+(\d+)\s+kB", text, re.M)
    return int(m.group(1)) if m else 0


def _drain_or_close_sse(
    conn: Any,
    resp: Any,
    ka: _KeepAliveClient,
    *,
    saw_done: bool,
    deadline: float,
    total_bytes: int,
) -> None:
    if getattr(resp, "will_close", True):
        ka.close()
        return
    if saw_done and not resp.isclosed():
        while not resp.isclosed():
            rem = deadline - time.perf_counter()
            if rem <= 0.0:
                ka.close()
                break
            if getattr(conn, "sock", None) is not None:
                try:
                    conn.sock.settimeout(min(0.25, rem))
                except OSError:
                    pass
            tail_chunk = resp.read(4096)
            if not tail_chunk:
                break
            total_bytes += len(tail_chunk)
            if total_bytes > _MAX_SSE_BYTES:
                ka.close()
                break
        if not resp.isclosed():
            ka.close()
    elif not resp.isclosed():
        ka.close()


def _run_one_ocr_sse_request(
    *,
    url: str,
    model: str,
    prompt_text: str,
    page: PreparedPage,
    concurrency: int,
    request_idx: int,
    max_tokens: int,
    temperature: float,
    seed: int,
    timeout: float,
    api_key: str | None,
    include_stream_options: bool = True,
    allow_insecure_http: bool = False,
    loop_guard: bool = True,
    retry_on_loop: bool = False,
    loop_min_repeats: int = 12,
    client: _KeepAliveClient | None = None,
) -> OcrPageSample:
    scheme, host, port, base_path = _parse_endpoint(url)
    _validate_api_key(scheme, host, api_key, allow_insecure_http=allow_insecure_http)

    max_attempts = 2 if (loop_guard and retry_on_loop) else 1
    aborts_triggered = 0
    retried_flag = False
    last_pattern = ""
    last_repeats = 0

    own_client = client is None
    ka = client if client is not None else _KeepAliveClient(scheme, host, port, timeout)
    stream_opts = bool(include_stream_options)
    overall_deadline = time.perf_counter() + max(0.05, float(timeout))

    try:
        attempt = 0
        while attempt < max_attempts:
            cur_temp = float(temperature)
            cur_seed = int(seed)
            if attempt > 0:
                retried_flag = True
                cur_temp = 0.05 if cur_temp <= 0.0 else cur_temp
                cur_seed = int(seed) + 10007

            payload: dict[str, Any] = {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt_text},
                            {"type": "image_url", "image_url": {"url": page.data_url}},
                        ],
                    }
                ],
                "max_tokens": int(max_tokens),
                "temperature": cur_temp,
                "seed": cur_seed,
                "stream": True,
            }
            if stream_opts:
                payload["stream_options"] = {"include_usage": True}

            headers = {
                "Content-Type": "application/json",
                "Accept": "text/event-stream, application/json",
                "Connection": "keep-alive",
            }
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"

            body_bytes = json.dumps(payload).encode("utf-8")
            t0 = time.perf_counter()
            deadline = max(t0 + 0.05, overall_deadline)
            chunk_times: list[float] = []
            text_parts: list[str] = []
            acc_text = ""
            usage_completion_tokens: int | None = None
            timings_predicted_n: int | None = None
            server_predicted_ms_per_tok: float | None = None
            server_prompt_ms_per_tok: float | None = None
            attempt_loop_aborted = False

            def _capture_timings(timings_obj: Any) -> None:
                nonlocal timings_predicted_n, server_predicted_ms_per_tok, server_prompt_ms_per_tok
                if not isinstance(timings_obj, dict):
                    return
                pn = timings_obj.get("predicted_n")
                if isinstance(pn, int) and not isinstance(pn, bool):
                    timings_predicted_n = int(pn)
                pms = timings_obj.get("predicted_per_token_ms")
                if isinstance(pms, (int, float)) and not isinstance(pms, bool) and math.isfinite(float(pms)):
                    server_predicted_ms_per_tok = float(pms)
                prms = timings_obj.get("prompt_per_token_ms")
                if isinstance(prms, (int, float)) and not isinstance(prms, bool) and math.isfinite(float(prms)):
                    server_prompt_ms_per_tok = float(prms)

            try:
                conn, resp = ka.request_and_getresponse(
                    "POST",
                    f"{base_path}/chat/completions",
                    body=body_bytes,
                    headers=headers,
                )
                if resp.status == 400 and stream_opts:
                    resp.read(_MAX_ERR_READ_BYTES)
                    if getattr(resp, "will_close", True) or not resp.isclosed():
                        ka.close()
                    stream_opts = False
                    continue

                if resp.status != 200:
                    err_msg = resp.read(_MAX_ERR_READ_BYTES).decode("utf-8", errors="replace")[:300]
                    if getattr(resp, "will_close", True) or not resp.isclosed():
                        ka.close()
                    return OcrPageSample(
                        ok=False,
                        concurrency=concurrency,
                        request_idx=request_idx,
                        page_idx=page.page_idx,
                        source_id=page.source_id,
                        ttft_ms=0.0,
                        wall_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                        render_ms=page.render_ms,
                        preprocess_ms=page.preprocess_ms,
                        queue_wait_ms=page.queue_wait_ms,
                        gpu_idle_gap_ms=page.gpu_idle_gap_ms,
                        vision_tokens_est=page.vision_tokens_est,
                        output_tokens=0,
                        decode_tps=0.0,
                        error=f"HTTP {resp.status}: {err_msg}",
                        gpu_start_t=t0,
                        gpu_end_t=time.perf_counter(),
                    )

                ctype = (resp.getheader("Content-Type") or "").lower()
                if "application/json" in ctype and "event-stream" not in ctype:
                    raw_bytes = resp.read(_MAX_JSON_READ_BYTES + 1)
                    if len(raw_bytes) > _MAX_JSON_READ_BYTES:
                        raise ValueError(f"JSON response exceeded {_MAX_JSON_READ_BYTES}B cap")
                    raw_json = json.loads(raw_bytes.decode("utf-8"))
                    t_end = time.perf_counter()
                    chunk_times.append(t_end)
                    choices = raw_json.get("choices") or []
                    if choices:
                        msg = choices[0].get("message") or {}
                        content = msg.get("content")
                        if isinstance(content, str):
                            text_parts.append(content)
                            acc_text = content
                    usage = raw_json.get("usage") or {}
                    if isinstance(usage.get("completion_tokens"), int):
                        usage_completion_tokens = int(usage["completion_tokens"])
                    _capture_timings(raw_json.get("timings"))
                    if getattr(resp, "will_close", True) or not resp.isclosed():
                        ka.close()
                    if loop_guard:
                        loop_hit = detect_repeat_loop(acc_text, min_repeats=loop_min_repeats)
                        if loop_hit is not None:
                            attempt_loop_aborted = True
                            aborts_triggered += 1
                            last_pattern = str(loop_hit["pattern"])
                            last_repeats = int(loop_hit["repeats"])
                else:
                    total_bytes = 0
                    events_seen = 0
                    max_events = max(1024, int(max_tokens) * 16)
                    saw_done = False
                    while True:
                        remaining = deadline - time.perf_counter()
                        if remaining <= 0.0:
                            raise TimeoutError(f"SSE stream exceeded overall wall-clock deadline ({timeout}s)")
                        if getattr(conn, "sock", None) is not None:
                            try:
                                conn.sock.settimeout(remaining)
                            except OSError:
                                pass
                        raw_line = resp.readline(_MAX_SSE_LINE_BYTES)
                        if not raw_line:
                            break
                        total_bytes += len(raw_line)
                        if total_bytes > _MAX_SSE_BYTES:
                            raise ValueError(f"SSE stream exceeded {_MAX_SSE_BYTES}B cap")
                        if len(raw_line) >= _MAX_SSE_LINE_BYTES and not raw_line.endswith(b"\n"):
                            raise ValueError(f"SSE line exceeded {_MAX_SSE_LINE_BYTES}B cap")
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            saw_done = True
                            break
                        events_seen += 1
                        if events_seen > max_events:
                            raise ValueError(f"SSE event count exceeded cap ({max_events})")
                        try:
                            ev = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        choices = ev.get("choices") or []
                        piece = ""
                        if choices:
                            delta = choices[0].get("delta") or {}
                            raw_piece = delta.get("content")
                            if raw_piece is None:
                                raw_piece = delta.get("reasoning_content")
                            if isinstance(raw_piece, str) and raw_piece:
                                piece = raw_piece
                                chunk_times.append(time.perf_counter())
                                text_parts.append(piece)
                                acc_text += piece

                        usage = ev.get("usage")
                        if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
                            usage_completion_tokens = int(usage["completion_tokens"])
                        _capture_timings(ev.get("timings"))

                        if loop_guard and piece:
                            loop_hit = detect_repeat_loop(
                                acc_text,
                                min_repeats=loop_min_repeats,
                                tail_only=(len(piece) <= 64),
                            )
                            if loop_hit is not None:
                                attempt_loop_aborted = True
                                aborts_triggered += 1
                                last_pattern = str(loop_hit["pattern"])
                                last_repeats = int(loop_hit["repeats"])
                                ka.close()
                                break

                    t_end = time.perf_counter()
                    if not attempt_loop_aborted:
                        _drain_or_close_sse(
                            conn,
                            resp,
                            ka,
                            saw_done=saw_done,
                            deadline=deadline,
                            total_bytes=total_bytes,
                        )
            except Exception as exc:
                ka.close()
                return OcrPageSample(
                    ok=False,
                    concurrency=concurrency,
                    request_idx=request_idx,
                    page_idx=page.page_idx,
                    source_id=page.source_id,
                    ttft_ms=0.0,
                    wall_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    render_ms=page.render_ms,
                    preprocess_ms=page.preprocess_ms,
                    queue_wait_ms=page.queue_wait_ms,
                    gpu_idle_gap_ms=page.gpu_idle_gap_ms,
                    vision_tokens_est=page.vision_tokens_est,
                    output_tokens=0,
                    decode_tps=0.0,
                    error=f"{type(exc).__name__}: {exc}",
                    gpu_start_t=t0,
                    gpu_end_t=time.perf_counter(),
                )

            if attempt_loop_aborted and attempt + 1 < max_attempts:
                attempt += 1
                continue

            wall_s = max(t_end - t0, 1e-9)
            t_first = chunk_times[0] if chunk_times else t_end
            ttft_ms = max(0.0, (t_first - t0) * 1000.0)
            decode_s = max(0.0, t_end - t_first)

            if usage_completion_tokens is not None and not attempt_loop_aborted:
                out_tokens = usage_completion_tokens
                token_source = "usage.completion_tokens"
            elif timings_predicted_n is not None and not attempt_loop_aborted:
                out_tokens = timings_predicted_n
                token_source = "timings.predicted_n"
            else:
                out_tokens = len(chunk_times)
                token_source = "sse_chunks_est"

            itl_ms: list[float] = []
            if len(chunk_times) >= 2:
                for i in range(1, len(chunk_times)):
                    itl_ms.append(max(0.0, (chunk_times[i] - chunk_times[i - 1]) * 1000.0))
            elif out_tokens > 1 and decode_s > 0.0:
                itl_ms.append((decode_s * 1000.0) / float(out_tokens - 1))

            if out_tokens > 1 and decode_s > 1e-6:
                decode_tps = (out_tokens - 1) / decode_s
            elif out_tokens > 0:
                decode_tps = out_tokens / wall_s
            else:
                decode_tps = 0.0

            step_cycles = coalesce_step_cycles_ms(itl_ms)
            fast_frac = (
                sum(1 for dt in itl_ms if dt < _BURST_DELTA_MS) / float(len(itl_ms))
                if itl_ms
                else 0.0
            )
            spec_burst = bool(itl_ms and fast_frac >= 0.25 and decode_tps < 300.0)

            return OcrPageSample(
                ok=True,
                concurrency=concurrency,
                request_idx=request_idx,
                page_idx=page.page_idx,
                source_id=page.source_id,
                ttft_ms=round(ttft_ms, 3),
                wall_ms=round(wall_s * 1000.0, 3),
                render_ms=page.render_ms,
                preprocess_ms=page.preprocess_ms,
                queue_wait_ms=page.queue_wait_ms,
                gpu_idle_gap_ms=page.gpu_idle_gap_ms,
                vision_tokens_est=page.vision_tokens_est,
                output_tokens=int(out_tokens),
                decode_tps=round(decode_tps, 3),
                text="".join(text_parts),
                itl_ms_samples=[round(x, 3) for x in itl_ms],
                step_cycle_ms_samples=step_cycles,
                speculative_burst_detected=spec_burst,
                loop_aborted=attempt_loop_aborted,
                loop_aborts_triggered=aborts_triggered,
                loop_retried=retried_flag,
                loop_recovered=(retried_flag and not attempt_loop_aborted),
                loop_pattern=last_pattern,
                loop_repeats=last_repeats,
                token_source=token_source,
                gpu_start_t=t0,
                gpu_end_t=t_end,
                server_predicted_ms_per_tok=round(server_predicted_ms_per_tok, 3)
                if server_predicted_ms_per_tok is not None
                else None,
                server_prompt_ms_per_tok=round(server_prompt_ms_per_tok, 3)
                if server_prompt_ms_per_tok is not None
                else None,
            )
    finally:
        if own_client:
            ka.close()

    raise RuntimeError("unreachable")  # pragma: no cover


def classify_ocr_verdict(
    levels: Sequence[OcrLevelSummary | Mapping[str, Any]],
    memory: Mapping[str, Any],
    *,
    parity: Mapping[str, Any] | None = None,
    vm_swap_kb: int = 0,
    graph_vram_floor_mib: float = 144.0,
) -> dict[str, Any]:
    """Classify OCR pipeline bottleneck into one of the 6 OCR_VERDICTS."""
    def _lv_get(lv: Any, key: str, default: Any = 0.0) -> Any:
        return lv.get(key, default) if isinstance(lv, Mapping) else getattr(lv, key, default)

    # 1. Hard Swap Thrash safety breach
    if int(vm_swap_kb) > 0:
        return {
            "verdict": "SWAP_THRASH_VOID",
            "void": True,
            "reason": f"Non-zero process VmSwap={int(vm_swap_kb)} kB (> 0 kB safety ceiling); paging thrash detected.",
            "scaling_ratio": None,
            "min_free_vram_mib": memory.get("min_free_vram_mib"),
        }

    # 2. Hard Zero-Loss OCR Quality Gate failure
    if parity is not None and parity.get("evaluated") and parity.get("parity_passed") is False:
        return {
            "verdict": "PARITY_FAIL",
            "void": True,
            "reason": (
                f"OCR CER={float(parity.get('mean_cer_pct', 0.0)):.3f}% exceeded "
                f"gate <= {float(parity.get('max_cer_pct', 0.0)):.3f}%."
            ),
            "scaling_ratio": None,
            "min_free_vram_mib": memory.get("min_free_vram_mib"),
        }

    valid = [lv for lv in levels if int(_lv_get(lv, "requests_ok", 0)) > 0]
    min_free = memory.get("min_free_vram_mib")
    if not valid:
        return {
            "verdict": "KV_OR_GRAPH_CLIFF",
            "void": False,
            "reason": "No completed OCR SSE streams; endpoint unreachable, OOM, or timed out.",
            "scaling_ratio": None,
            "min_free_vram_mib": min_free,
        }

    ordered = sorted(valid, key=lambda lv: int(_lv_get(lv, "concurrency", 1)))
    c_lo = ordered[0]
    c_hi = ordered[-1]

    agg_lo = float(_lv_get(c_lo, "aggregate_tps", 0.0))
    agg_hi = float(_lv_get(c_hi, "aggregate_tps", 0.0))
    scaling_ratio = (
        round(agg_hi / max(1e-6, agg_lo), 3)
        if len(ordered) >= 2 and agg_lo > 0.0
        else None
    )
    ttft_lo = float(_lv_get(c_lo, "ttft_p50_ms", 0.0))
    ttft_hi = float(_lv_get(c_hi, "ttft_p95_ms", 0.0))
    ttft_ratio = (
        round(ttft_hi / max(1e-6, ttft_lo), 3)
        if len(ordered) >= 2 and ttft_lo > 0.0
        else None
    )

    eff_lo_p95 = (
        float(_lv_get(c_lo, "step_cycle_p95_ms", 0.0))
        if (_lv_get(c_lo, "speculative_burst_detected", False) and float(_lv_get(c_lo, "step_cycle_p95_ms", 0.0)) > 0.0)
        else float(_lv_get(c_lo, "itl_p95_ms", 0.0))
    )
    eff_hi_p95 = (
        float(_lv_get(c_hi, "step_cycle_p95_ms", 0.0))
        if (_lv_get(c_hi, "speculative_burst_detected", False) and float(_lv_get(c_hi, "step_cycle_p95_ms", 0.0)) > 0.0)
        else float(_lv_get(c_hi, "itl_p95_ms", 0.0))
    )

    # 3. KV / CUDA-Graph VRAM cliff check
    if min_free is not None and float(min_free) < float(graph_vram_floor_mib):
        return {
            "verdict": "KV_OR_GRAPH_CLIFF",
            "void": False,
            "reason": (
                f"Free VRAM dipped to {float(min_free):.1f} MiB "
                f"(< {graph_vram_floor_mib:.0f} MiB graph safety floor)."
            ),
            "scaling_ratio": scaling_ratio,
            "min_free_vram_mib": min_free,
        }
    if (
        len(ordered) >= 2
        and int(_lv_get(c_hi, "concurrency", 1)) > int(_lv_get(c_lo, "concurrency", 1))
        and (
            (scaling_ratio is not None and scaling_ratio < 0.85)
            or (ttft_ratio is not None and ttft_ratio > 4.0 and eff_hi_p95 > 1.8 * max(1.0, eff_lo_p95))
        )
    ):
        return {
            "verdict": "KV_OR_GRAPH_CLIFF",
            "void": False,
            "reason": (
                f"Concurrency C={_lv_get(c_hi, 'concurrency', 1)} collapsed OCR throughput/latency "
                f"(agg scale={scaling_ratio}, TTFT ratio={ttft_ratio})."
            ),
            "scaling_ratio": scaling_ratio,
            "min_free_vram_mib": min_free,
        }

    # 4. CPU Prefetch Starvation check across levels
    worst_gap_lv = max(ordered, key=lambda lv: float(_lv_get(lv, "gpu_idle_gap_p50_ms", 0.0)))
    gap_ms = float(_lv_get(worst_gap_lv, "gpu_idle_gap_p50_ms", 0.0))
    q_wait_ms = float(_lv_get(worst_gap_lv, "queue_wait_ms_p50", 0.0))
    page_ms = max(1.0, float(_lv_get(worst_gap_lv, "sec_per_page_p50", 0.0)) * 1000.0)
    if gap_ms > 5.0 and (gap_ms >= 0.20 * page_ms or q_wait_ms >= 0.20 * page_ms):
        return {
            "verdict": "CPU_PREFETCH_STARVED",
            "void": False,
            "reason": (
                f"GPU idle gap p50={gap_ms:.1f} ms (queue wait={q_wait_ms:.1f} ms vs "
                f"page={page_ms:.1f} ms); increase --prefetch or trim/rasterize faster."
            ),
            "scaling_ratio": scaling_ratio,
            "min_free_vram_mib": min_free,
        }

    # 5. Vision Encoder / Image-Patch Prefill Bound check
    c_ref = c_hi if len(ordered) >= 2 else c_lo
    ref_page_ms = max(1e-6, float(_lv_get(c_ref, "sec_per_page_p50", 0.0)) * 1000.0)
    ref_ttft_ms = float(_lv_get(c_ref, "ttft_p50_ms", 0.0))
    ttft_share = ref_ttft_ms / ref_page_ms
    if ref_ttft_ms >= 10.0 and ttft_share >= 0.50 and (scaling_ratio is None or scaling_ratio < 1.35):
        return {
            "verdict": "VISION_PREFILL_BOUND",
            "void": False,
            "reason": (
                f"Vision prefill TTFT={ref_ttft_ms:.1f} ms consumes {ttft_share * 100.0:.0f}% "
                "of per-page latency; enable margin trimming or patch-aligned resolution caps."
            ),
            "scaling_ratio": scaling_ratio,
            "min_free_vram_mib": min_free,
        }

    # 6. Memory-Bandwidth Bound (decode dominates or amortizes across concurrency)
    if scaling_ratio is not None and scaling_ratio >= 1.25:
        reason = (
            f"Aggregate OCR throughput scaled {scaling_ratio:.2f}x across "
            f"C={_lv_get(c_lo, 'concurrency', 1)}..{_lv_get(c_hi, 'concurrency', 1)}; "
            "weight reads amortize cleanly across concurrent page streams."
        )
    else:
        reason = (
            f"Decode bandwidth governs page time (TTFT share={ttft_share * 100.0:.0f}%, "
            f"GPU idle gap={gap_ms:.1f} ms); speculative MTP / batching raises pages/min."
        )
    return {
        "verdict": "MEMORY_BW_BOUND",
        "void": False,
        "reason": reason,
        "scaling_ratio": scaling_ratio,
        "min_free_vram_mib": min_free,
    }


def _load_baseline_arg(
    baseline_pages: Sequence[str | Mapping[str, Any]] | Mapping[str, Any] | str | Path | None,
) -> Sequence[str | Mapping[str, Any]] | Mapping[str, Any] | None:
    if baseline_pages is None:
        return None
    if isinstance(baseline_pages, (str, Path)):
        raw = json.loads(Path(baseline_pages).read_text(encoding="utf-8"))
        if not isinstance(raw, (dict, list)):
            raise ValueError(f"Expected JSON dict or list in baseline file {baseline_pages!r}")
        return raw
    return baseline_pages


def run_ocr_bench(
    url: str = "http://127.0.0.1:8081/v1",
    *,
    model: str | None = None,
    input_path: str | Path | None = None,
    num_pages: int = 4,
    max_pages: int | None = None,
    width: int = 1024,
    height: int = 1408,
    dpi: int = 144,
    prompt_preset: str = "chandra",
    prompt: str | None = None,
    concurrency: Sequence[int] = (1, 2, 4),
    rounds: int = 1,
    warmup: int = 0,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    seed: int = 42,
    timeout: float = 120.0,
    api_key: str | None = None,
    prefetch: int = 4,
    trim_margins: bool = False,
    min_keep_margin_px: int = _DEFAULT_MIN_KEEP_MARGIN_PX,
    max_trim_ratio: float = _DEFAULT_MAX_TRIM_RATIO,
    patch_align: int = _DEFAULT_PATCH_ALIGN,
    pad_to_patch: bool = False,
    cache_mode: str = "cold",
    loop_guard: bool = True,
    retry_on_loop: bool = False,
    loop_min_repeats: int = 12,
    baseline_pages: Sequence[str | Mapping[str, Any]] | Mapping[str, Any] | str | Path | None = None,
    max_cer_pct: float = 0.0,
    poll_memory: bool = True,
    poll_interval_ms: int = 50,
    device_index: int = 0,
    drm_sysfs_root: str | Path = "/sys/class/drm",
    graph_vram_floor_mib: float = 144.0,
    server_pid: int | None = None,
    allow_insecure_http: bool = False,
    prepare_fn: Callable[[PageSource], PreparedPage] | None = None,
) -> dict[str, Any]:
    """Run an end-to-end multimodal OCR pipeline concurrency sweep with parity & bottleneck verdict."""
    scheme, host, port, _base_path = _parse_endpoint(url)
    _validate_api_key(scheme, host, api_key, allow_insecure_http=allow_insecure_http)

    cache_mode_norm = str(cache_mode).strip().lower()
    if cache_mode_norm not in ("cold", "warm"):
        raise ValueError(f"cache_mode must be 'cold' or 'warm', got {cache_mode!r}")

    preset_norm = str(prompt_preset).strip().lower()
    if prompt is not None:
        base_prompt = str(prompt)
        if not base_prompt.strip():
            raise ValueError("Custom prompt must not be empty")
    else:
        if preset_norm not in OCR_PROMPT_PRESETS:
            raise ValueError(
                f"Unknown prompt_preset {prompt_preset!r}; expected one of {tuple(OCR_PROMPT_PRESETS)}"
            )
        base_prompt = OCR_PROMPT_PRESETS[preset_norm]

    rounds_i = _bound_int("rounds", rounds, 1, _MAX_ROUNDS)
    warmup_i = _bound_int("warmup", warmup, 0, _MAX_WARMUP)
    max_tokens_i = _bound_int("max_tokens", max_tokens, 1, _MAX_TOKENS_CAP)
    prefetch_i = _bound_int("prefetch", prefetch, 0, _MAX_PREFETCH)
    patch_align_i = _bound_int("patch_align", patch_align, 1, 512)
    timeout_f = float(timeout)
    if not math.isfinite(timeout_f) or timeout_f <= 0.0:
        raise ValueError(f"timeout must be a positive finite float, got {timeout!r}")

    conc_vals = [_bound_int("concurrency", c, 1, _MAX_CONCURRENCY) for c in concurrency]
    if not conc_vals:
        raise ValueError("concurrency must contain at least one level in [1, 256]")
    levels_clean = sorted(set(conc_vals))

    sources = load_ocr_pages(
        input_path,
        num_pages=num_pages,
        max_pages=max_pages,
        width=width,
        height=height,
    )
    baseline_loaded = _load_baseline_arg(baseline_pages)
    norm_url = url.strip().rstrip("/")
    run_salt = os.urandom(4).hex()

    def _format_prompt(tag: str) -> str:
        if cache_mode_norm == "cold":
            return f"[ocr-bench-run={run_salt}-{tag}] {base_prompt}"
        return base_prompt

    shared_client = _KeepAliveClient(scheme, host, port, timeout_f)
    resolved_model = model or _auto_detect_model(
        norm_url,
        api_key=api_key,
        timeout=min(15.0, timeout_f),
        allow_insecure_http=allow_insecure_http,
        client=shared_client,
    )

    sampler = _MemorySampler(
        enabled=poll_memory,
        poll_interval_ms=poll_interval_ms,
        device_index=device_index,
        drm_sysfs_root=drm_sysfs_root,
    )
    sampler.start()

    level_summaries: list[OcrLevelSummary] = []
    last_level_pages: list[OcrPageSample] = []
    prefix_cache_contaminated = False
    diagnostics: list[str] = []

    try:
        for w_idx in range(warmup_i):
            w_src = sources[w_idx % len(sources)]
            w_prep = (
                prepare_fn(w_src)
                if prepare_fn is not None
                else preprocess_page(
                    w_src,
                    trim_margins=trim_margins,
                    min_keep_margin_px=min_keep_margin_px,
                    max_trim_ratio=max_trim_ratio,
                    patch_align=patch_align_i,
                    pad_to_patch=pad_to_patch,
                    dpi=dpi,
                )
            )
            _ = _run_one_ocr_sse_request(
                url=norm_url,
                model=resolved_model,
                prompt_text=_format_prompt(f"w{w_idx}"),
                page=w_prep,
                concurrency=1,
                request_idx=w_idx,
                max_tokens=min(32, max_tokens_i),
                temperature=temperature,
                seed=seed + w_idx,
                timeout=timeout_f,
                api_key=api_key,
                allow_insecure_http=allow_insecure_http,
                loop_guard=loop_guard,
                retry_on_loop=retry_on_loop,
                loop_min_repeats=loop_min_repeats,
                client=shared_client,
            )

        c1_agg_tps: float | None = None
        for conc in levels_clean:
            reqs_per_round = max(len(sources), conc)
            round_sources = [
                sources[i % len(sources)]
                for _r in range(rounds_i)
                for i in range(reqs_per_round)
            ]
            samples_for_c: list[OcrPageSample] = []
            round_ttfts: list[list[float]] = []

            slot_clients = [shared_client] + [
                _KeepAliveClient(scheme, host, port, timeout_f) for _ in range(max(0, conc - 1))
            ]
            pq = PrefetchPageQueue(
                round_sources,
                prefetch=prefetch_i,
                trim_margins=trim_margins,
                min_keep_margin_px=min_keep_margin_px,
                max_trim_ratio=max_trim_ratio,
                patch_align=patch_align_i,
                pad_to_patch=pad_to_patch,
                dpi=dpi,
                prepare_fn=prepare_fn,
            )

            t_level_start = time.perf_counter()
            try:
                with pq:
                    barrier = threading.Barrier(conc) if conc > 1 else None

                    def _worker(slot: int) -> list[OcrPageSample]:
                        local_samples: list[OcrPageSample] = []
                        if barrier is not None:
                            try:
                                barrier.wait(timeout=10.0)
                            except threading.BrokenBarrierError:
                                pass
                        cli = slot_clients[slot]
                        while True:
                            item = pq.get(timeout=timeout_f)
                            if item is None:
                                break
                            seq_idx, prep = item
                            sample = _run_one_ocr_sse_request(
                                url=norm_url,
                                model=resolved_model,
                                prompt_text=_format_prompt(f"c{conc}-i{seq_idx}-p{prep.page_idx}"),
                                page=prep,
                                concurrency=conc,
                                request_idx=seq_idx,
                                max_tokens=max_tokens_i,
                                temperature=temperature,
                                seed=seed + seq_idx,
                                timeout=timeout_f,
                                api_key=api_key,
                                allow_insecure_http=allow_insecure_http,
                                loop_guard=loop_guard,
                                retry_on_loop=retry_on_loop,
                                loop_min_repeats=loop_min_repeats,
                                client=cli,
                            )
                            gap_ms = pq.record_gpu_span(seq_idx, sample.gpu_start_t, sample.gpu_end_t)
                            sample.gpu_idle_gap_ms = gap_ms
                            local_samples.append(sample)
                        return local_samples

                    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
                        futs = [pool.submit(_worker, s) for s in range(conc)]
                        for fut in futs:
                            samples_for_c.extend(fut.result())
                stage_timings = pq.timings()
                stage_summary = pq.summary()
            finally:
                for extra_client in slot_clients[1:]:
                    extra_client.close()

            level_wall_s = max(time.perf_counter() - t_level_start, 1e-9)
            samples_for_c.sort(key=lambda s: s.request_idx)
            for idx_s, s in enumerate(samples_for_c):
                if idx_s < len(stage_timings):
                    s.gpu_idle_gap_ms = float(stage_timings[idx_s]["gpu_idle_gap_ms"])
            last_level_pages = samples_for_c

            if cache_mode_norm == "cold" and rounds_i >= 2:
                ok_ordered = [s for s in samples_for_c if s.ok]
                for r_idx in range(rounds_i):
                    chunk = ok_ordered[r_idx * reqs_per_round : (r_idx + 1) * reqs_per_round]
                    if chunk:
                        round_ttfts.append([s.ttft_ms for s in chunk])
                per_round_p50 = [_percentile(vals, 50.0) for vals in round_ttfts if vals]
                if len(per_round_p50) >= 2 and per_round_p50[0] >= 20.0:
                    if any(rk < 0.60 * per_round_p50[0] for rk in per_round_p50[1:]):
                        prefix_cache_contaminated = True

            ok_samples = [s for s in samples_for_c if s.ok]
            ttfts = [s.ttft_ms for s in ok_samples]
            all_itls = [x for s in ok_samples for x in s.itl_ms_samples]
            all_step_cycles = [
                x
                for s in ok_samples
                for x in (s.step_cycle_ms_samples or coalesce_step_cycles_ms(s.itl_ms_samples))
            ]
            sec_pages = [s.wall_ms / 1000.0 for s in ok_samples]
            stream_tps = [s.decode_tps for s in ok_samples]
            mean_stream_tps = statistics.mean(stream_tps) if stream_tps else 0.0
            tot_toks = sum(s.output_tokens for s in ok_samples)
            agg_tps = round(float(tot_toks) / level_wall_s, 2) if ok_samples else 0.0
            pages_per_min = round((len(ok_samples) / level_wall_s) * 60.0, 2) if ok_samples else 0.0
            if c1_agg_tps is None and ok_samples and agg_tps > 0.0:
                c1_agg_tps = agg_tps

            fast_frac = (
                sum(1 for dt in all_itls if dt < _BURST_DELTA_MS) / float(len(all_itls))
                if all_itls
                else 0.0
            )
            spec_burst_lvl = bool(
                any(s.speculative_burst_detected for s in ok_samples)
                or (all_itls and fast_frac >= 0.25 and mean_stream_tps < 300.0)
            )
            srv_pred_vals = [
                s.server_predicted_ms_per_tok for s in ok_samples if s.server_predicted_ms_per_tok is not None
            ]
            srv_pred_mean = round(statistics.mean(srv_pred_vals), 3) if srv_pred_vals else None
            vis_toks = [float(s.vision_tokens_est) for s in samples_for_c]
            loop_abort_tot = sum(int(s.loop_aborts_triggered) for s in samples_for_c)
            scale = round(agg_tps / c1_agg_tps, 3) if (c1_agg_tps and c1_agg_tps > 0.0 and ok_samples) else None

            level_summaries.append(
                OcrLevelSummary(
                    concurrency=conc,
                    requests_total=len(samples_for_c),
                    requests_ok=len(ok_samples),
                    requests_failed=len(samples_for_c) - len(ok_samples),
                    level_wall_s=round(level_wall_s, 4),
                    total_output_tokens=int(tot_toks),
                    pages_per_min=pages_per_min,
                    sec_per_page_p50=round(_percentile(sec_pages, 50.0), 4),
                    sec_per_page_p95=round(_percentile(sec_pages, 95.0), 4),
                    render_ms_p50=round(stage_summary["render_ms_p50"], 3),
                    preprocess_ms_p50=round(stage_summary["preprocess_ms_p50"], 3),
                    queue_wait_ms_p50=round(stage_summary["queue_wait_ms_p50"], 3),
                    gpu_idle_gap_p50_ms=round(stage_summary["gpu_idle_gap_p50_ms"], 3),
                    ttft_p50_ms=round(_percentile(ttfts, 50.0), 2),
                    ttft_p95_ms=round(_percentile(ttfts, 95.0), 2),
                    itl_p50_ms=round(_percentile(all_itls, 50.0), 2),
                    itl_p95_ms=round(_percentile(all_itls, 95.0), 2),
                    itl_p99_ms=round(_percentile(all_itls, 99.0), 2),
                    decode_tps=round(mean_stream_tps, 2),
                    per_stream_decode_tps=round(mean_stream_tps, 2),
                    aggregate_tps=agg_tps,
                    step_cycle_p50_ms=round(_percentile(all_step_cycles, 50.0), 2),
                    step_cycle_p95_ms=round(_percentile(all_step_cycles, 95.0), 2),
                    speculative_burst_detected=spec_burst_lvl,
                    vision_tokens_mean=round(statistics.mean(vis_toks), 1) if vis_toks else 0.0,
                    loop_aborts=loop_abort_tot,
                    scaling_vs_c1=scale,
                    server_predicted_ms_per_tok=srv_pred_mean,
                    config_label=f"C={conc}",
                )
            )
    finally:
        shared_client.close()
        mem_stats = sampler.stop()

    vm_swap_kb = read_proc_vm_swap_kb(server_pid)
    mem_stats["vm_swap_kb"] = vm_swap_kb

    if prefix_cache_contaminated:
        diagnostics.append("PREFIX_CACHE_CONTAMINATED")

    parity_summary: dict[str, Any]
    ok_for_parity = [s for s in last_level_pages if s.ok]
    if baseline_loaded is not None and ok_for_parity:
        # Compare unique successful page outputs from highest/last concurrency level against baseline
        by_page: dict[int, OcrPageSample] = {}
        for s in ok_for_parity:
            if s.page_idx not in by_page:
                by_page[s.page_idx] = s
        parity_candidates = [by_page[idx] for idx in sorted(by_page)]
        parity_summary = compute_ocr_parity(
            parity_candidates,
            baseline_loaded,
            max_cer_pct=max_cer_pct,
        )
    else:
        parity_summary = {
            "evaluated": False,
            "pages_compared": 0,
            "cer_pct": 0.0,
            "mean_cer_pct": 0.0,
            "wer_pct": 0.0,
            "mean_wer_pct": 0.0,
            "exact_match_ratio": 1.0,
            "table_structure_match_ratio": 1.0,
            "latex_block_match_ratio": 1.0,
            "max_cer_pct": float(max_cer_pct),
            "parity_passed": True,
            "per_page": [],
        }

    verdict_info = classify_ocr_verdict(
        level_summaries,
        mem_stats,
        parity=parity_summary,
        vm_swap_kb=vm_swap_kb,
        graph_vram_floor_mib=graph_vram_floor_mib,
    )
    verdict_str = str(verdict_info["verdict"])
    is_void = bool(verdict_info.get("void", False))
    failure_reasons: list[str] = []
    if verdict_str == "SWAP_THRASH_VOID":
        failure_reasons.append(f"VMSWAP_NONZERO: {vm_swap_kb} kB > 0 kB")
    if verdict_str == "PARITY_FAIL":
        failure_reasons.append(
            f"VOID: PARITY_FAIL (CER={parity_summary['mean_cer_pct']:.3f}% > {parity_summary['max_cer_pct']:.3f}%)"
        )

    best_lv = max(level_summaries, key=lambda lv: lv.pages_per_min) if level_summaries else None
    total_loop_aborts = sum(lv.loop_aborts for lv in level_summaries)
    if total_loop_aborts > 0:
        diagnostics.append(f"LOOP_ABORTS={total_loop_aborts}")

    pages_out = [
        {
            "page_idx": s.page_idx,
            "source_id": s.source_id,
            "ok": s.ok,
            "concurrency": s.concurrency,
            "vision_tokens_est": s.vision_tokens_est,
            "output_tokens": s.output_tokens,
            "render_ms": s.render_ms,
            "preprocess_ms": s.preprocess_ms,
            "queue_wait_ms": s.queue_wait_ms,
            "gpu_idle_gap_ms": s.gpu_idle_gap_ms,
            "ttft_ms": s.ttft_ms,
            "wall_ms": s.wall_ms,
            "decode_tps": s.decode_tps,
            "loop_aborted": s.loop_aborted,
            "loop_aborts_triggered": s.loop_aborts_triggered,
            "loop_retried": s.loop_retried,
            "loop_recovered": s.loop_recovered,
            "text": s.text,
            "error": s.error,
        }
        for s in last_level_pages
    ]

    return {
        "schema_version": OCR_BENCH_SCHEMA_VERSION,
        "benchmark": "ocr_pipeline",
        "source_mode": "live",
        "provenance": "MEAS",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "url": norm_url,
        "model": resolved_model,
        "prompt_preset": preset_norm if prompt is None else "custom",
        "cache_mode": cache_mode_norm,
        "prefix_cache_contaminated": prefix_cache_contaminated,
        "prefetch": prefetch_i,
        "patch_align": patch_align_i,
        "trim_margins": bool(trim_margins),
        "loop_guard": bool(loop_guard),
        "diagnostics": diagnostics,
        "pages_per_min": best_lv.pages_per_min if best_lv else 0.0,
        "sec_per_page_p50": best_lv.sec_per_page_p50 if best_lv else 0.0,
        "sec_per_page_p95": best_lv.sec_per_page_p95 if best_lv else 0.0,
        "render_ms_p50": best_lv.render_ms_p50 if best_lv else 0.0,
        "preprocess_ms_p50": best_lv.preprocess_ms_p50 if best_lv else 0.0,
        "queue_wait_ms_p50": best_lv.queue_wait_ms_p50 if best_lv else 0.0,
        "ttft_p50_ms": best_lv.ttft_p50_ms if best_lv else 0.0,
        "ttft_p95_ms": best_lv.ttft_p95_ms if best_lv else 0.0,
        "decode_tps": best_lv.decode_tps if best_lv else 0.0,
        "aggregate_tps": best_lv.aggregate_tps if best_lv else 0.0,
        "step_cycle_p50_ms": best_lv.step_cycle_p50_ms if best_lv else 0.0,
        "step_cycle_p95_ms": best_lv.step_cycle_p95_ms if best_lv else 0.0,
        "speculative_burst_detected": best_lv.speculative_burst_detected if best_lv else False,
        "gpu_idle_gap_p50_ms": best_lv.gpu_idle_gap_p50_ms if best_lv else 0.0,
        "vision_tokens_mean": best_lv.vision_tokens_mean if best_lv else 0.0,
        "loop_aborts": total_loop_aborts,
        "peak_vram_mib": mem_stats.get("peak_vram_mib"),
        "vm_swap_kb": vm_swap_kb,
        "memory": mem_stats,
        "parity": parity_summary,
        "verdict": verdict_str,
        "void": is_void,
        "failure_reasons": failure_reasons,
        "roofline_verdict": verdict_info,
        "levels": [asdict(lv) for lv in level_summaries],
        "pages": pages_out,
    }


def _build_demo_arm_report(
    *,
    label: str,
    concurrency_levels: Sequence[OcrLevelSummary],
    peak_vram_mib: float,
    min_free_vram_mib: float,
    prefetch: int,
    pages_payload: list[dict[str, Any]],
    parity: dict[str, Any],
    verdict_info: dict[str, Any],
) -> dict[str, Any]:
    mem = {
        "poller_source": "demo_rtx3090_sim",
        "samples": 24,
        "peak_vram_mib": peak_vram_mib,
        "min_free_vram_mib": min_free_vram_mib,
        "peak_gtt_mib": None,
        "vm_swap_kb": 0,
    }
    best_lv = concurrency_levels[-1]
    return {
        "schema_version": OCR_BENCH_SCHEMA_VERSION,
        "benchmark": "ocr_pipeline",
        "source_mode": "demo",
        "provenance": "PRIOR",
        "label": label,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "url": "demo://rtx3090/chandra-ocr-2",
        "model": "chandra-ocr-2",
        "hardware": "RTX 3090 (24G GDDR6X, 936GB/s)",
        "prompt_preset": "chandra",
        "cache_mode": "cold",
        "prefetch": prefetch,
        "patch_align": 28,
        "trim_margins": False,
        "loop_guard": True,
        "diagnostics": [],
        "pages_per_min": best_lv.pages_per_min,
        "sec_per_page_p50": best_lv.sec_per_page_p50,
        "sec_per_page_p95": best_lv.sec_per_page_p95,
        "render_ms_p50": best_lv.render_ms_p50,
        "preprocess_ms_p50": best_lv.preprocess_ms_p50,
        "queue_wait_ms_p50": best_lv.queue_wait_ms_p50,
        "ttft_p50_ms": best_lv.ttft_p50_ms,
        "ttft_p95_ms": best_lv.ttft_p95_ms,
        "decode_tps": best_lv.decode_tps,
        "aggregate_tps": best_lv.aggregate_tps,
        "step_cycle_p50_ms": best_lv.step_cycle_p50_ms,
        "step_cycle_p95_ms": best_lv.step_cycle_p95_ms,
        "speculative_burst_detected": best_lv.speculative_burst_detected,
        "gpu_idle_gap_p50_ms": best_lv.gpu_idle_gap_p50_ms,
        "vision_tokens_mean": best_lv.vision_tokens_mean,
        "loop_aborts": 0,
        "peak_vram_mib": peak_vram_mib,
        "vm_swap_kb": 0,
        "memory": mem,
        "parity": parity,
        "verdict": verdict_info["verdict"],
        "void": False,
        "failure_reasons": [],
        "roofline_verdict": verdict_info,
        "levels": [asdict(lv) for lv in concurrency_levels],
        "pages": pages_payload,
    }


def run_ocr_bench_demo() -> dict[str, Any]:
    """Deterministic RTX 3090 `chandra-ocr-2` Stock C=1 vs `MMFlash + Prefetch + C=4` simulation."""
    vis_tokens = float(compute_vision_tokens_est(1024, 1408, patch_align=28))
    demo_texts = [
        (
            "# Quarterly Engineering Ledger (Page 1)\n"
            "<table><tr><th>Kernel</th><th>Bandwidth</th><th>Speedup</th></tr>"
            "<tr><td>MMFlash Q4</td><td>892 GB/s</td><td>2.41x</td></tr></table>\n"
            "$$E[\\tau] = \\sum_{k=1}^{4} P(\\mathrm{accept} \\ge k) = 3.18$$"
        ),
        (
            "# Document Throughput Audit (Page 2)\n"
            "| Stage | Stock C=1 | MMFlash+Prefetch C=4 |\n"
            "| --- | --- | --- |\n"
            "| Prefetch Gap | 68.0 ms | 0.4 ms |\n"
            "| Decode | 60.0 t/s | 108.0 t/s |\n"
            "Inline check $\\mathrm{CER} = 0.00\\%$ under greedy speculative verification."
        ),
        (
            "# Vision Patch Alignment (Page 3)\n"
            "Page geometry $1024 \\times 1408$ tiles cleanly on a $28\\text{ px}$ grid "
            "yielding $37 \\times 51 = 1887$ patches with zero content clipping.\n"
            "$$T_{\\text{page}} = T_{\\text{ttft}} + \\frac{N_{\\text{out}}}{R_{\\text{dec}}}$$"
        ),
        (
            "# Financial Reconciliation (Page 4)\n"
            "<table><tr><td>Item</td><td>Amount</td></tr>"
            "<tr><td>Compute Lease</td><td>$1420</td></tr>"
            "<tr><td>Storage</td><td>$185</td></tr></table>\n"
            "Verification status: BIT_EXACT greedy equivalence maintained."
        ),
    ]

    stock_pages = [{"page_idx": i, "text": txt} for i, txt in enumerate(demo_texts)]
    opt_pages = [{"page_idx": i, "text": txt} for i, txt in enumerate(demo_texts)]
    parity = compute_ocr_parity(opt_pages, stock_pages, max_cer_pct=0.0)

    stock_c1 = OcrLevelSummary(
        concurrency=1,
        requests_total=8,
        requests_ok=8,
        requests_failed=0,
        level_wall_s=63.104,
        total_output_tokens=3600,
        pages_per_min=7.61,
        sec_per_page_p50=7.888,
        sec_per_page_p95=8.24,
        render_ms_p50=42.0,
        preprocess_ms_p50=26.0,
        queue_wait_ms_p50=68.0,
        gpu_idle_gap_p50_ms=68.0,
        ttft_p50_ms=320.0,
        ttft_p95_ms=352.0,
        itl_p50_ms=16.67,
        itl_p95_ms=18.2,
        itl_p99_ms=19.4,
        decode_tps=60.0,
        per_stream_decode_tps=60.0,
        aggregate_tps=57.05,
        step_cycle_p50_ms=16.67,
        step_cycle_p95_ms=18.2,
        speculative_burst_detected=False,
        vision_tokens_mean=vis_tokens,
        loop_aborts=0,
        scaling_vs_c1=1.0,
        server_predicted_ms_per_tok=16.67,
        config_label="Stock C=1",
    )

    opt_c1 = OcrLevelSummary(
        concurrency=1,
        requests_total=8,
        requests_ok=8,
        requests_failed=0,
        level_wall_s=26.608,
        total_output_tokens=3600,
        pages_per_min=18.04,
        sec_per_page_p50=3.326,
        sec_per_page_p95=3.49,
        render_ms_p50=38.0,
        preprocess_ms_p50=18.0,
        queue_wait_ms_p50=0.3,
        gpu_idle_gap_p50_ms=0.3,
        ttft_p50_ms=285.0,
        ttft_p95_ms=310.0,
        itl_p50_ms=0.35,
        itl_p95_ms=24.8,
        itl_p99_ms=26.1,
        decode_tps=148.0,
        per_stream_decode_tps=148.0,
        aggregate_tps=135.3,
        step_cycle_p50_ms=21.6,
        step_cycle_p95_ms=24.8,
        speculative_burst_detected=True,
        vision_tokens_mean=vis_tokens,
        loop_aborts=0,
        scaling_vs_c1=1.0,
        server_predicted_ms_per_tok=6.76,
        config_label="MMFlash+Prefetch C=1",
    )
    opt_c2 = OcrLevelSummary(
        concurrency=2,
        requests_total=8,
        requests_ok=8,
        requests_failed=0,
        level_wall_s=14.628,
        total_output_tokens=3600,
        pages_per_min=32.81,
        sec_per_page_p50=3.657,
        sec_per_page_p95=3.86,
        render_ms_p50=38.0,
        preprocess_ms_p50=18.0,
        queue_wait_ms_p50=0.4,
        gpu_idle_gap_p50_ms=0.4,
        ttft_p50_ms=305.0,
        ttft_p95_ms=338.0,
        itl_p50_ms=0.4,
        itl_p95_ms=27.2,
        itl_p99_ms=28.9,
        decode_tps=134.2,
        per_stream_decode_tps=134.2,
        aggregate_tps=246.1,
        step_cycle_p50_ms=23.8,
        step_cycle_p95_ms=27.2,
        speculative_burst_detected=True,
        vision_tokens_mean=vis_tokens,
        loop_aborts=0,
        scaling_vs_c1=1.819,
        server_predicted_ms_per_tok=7.45,
        config_label="MMFlash+Prefetch C=2",
    )
    opt_c4 = OcrLevelSummary(
        concurrency=4,
        requests_total=8,
        requests_ok=8,
        requests_failed=0,
        level_wall_s=9.014,
        total_output_tokens=3600,
        pages_per_min=53.25,
        sec_per_page_p50=4.507,
        sec_per_page_p95=4.78,
        render_ms_p50=38.0,
        preprocess_ms_p50=18.0,
        queue_wait_ms_p50=0.5,
        gpu_idle_gap_p50_ms=0.5,
        ttft_p50_ms=340.0,
        ttft_p95_ms=385.0,
        itl_p50_ms=0.45,
        itl_p95_ms=31.4,
        itl_p99_ms=33.6,
        decode_tps=108.0,
        per_stream_decode_tps=108.0,
        aggregate_tps=399.38,
        step_cycle_p50_ms=29.6,
        step_cycle_p95_ms=31.4,
        speculative_burst_detected=True,
        vision_tokens_mean=vis_tokens,
        loop_aborts=0,
        scaling_vs_c1=2.952,
        server_predicted_ms_per_tok=9.26,
        config_label="MMFlash+Prefetch C=4",
    )

    stock_mem = {"min_free_vram_mib": 13156.0}
    opt_mem = {"min_free_vram_mib": 11396.0}
    stock_verdict = classify_ocr_verdict([stock_c1], stock_mem, parity=parity, vm_swap_kb=0)
    opt_verdict = classify_ocr_verdict([opt_c1, opt_c2, opt_c4], opt_mem, parity=parity, vm_swap_kb=0)

    baseline_report = _build_demo_arm_report(
        label="Stock C=1",
        concurrency_levels=[stock_c1],
        peak_vram_mib=11420.0,
        min_free_vram_mib=13156.0,
        prefetch=0,
        pages_payload=stock_pages,
        parity=parity,
        verdict_info=stock_verdict,
    )
    optimized_report = _build_demo_arm_report(
        label="MMFlash+Prefetch C=4",
        concurrency_levels=[opt_c4],
        peak_vram_mib=13180.0,
        min_free_vram_mib=11396.0,
        prefetch=4,
        pages_payload=opt_pages,
        parity=parity,
        verdict_info=opt_verdict,
    )

    pages_speedup = round(opt_c4.pages_per_min / stock_c1.pages_per_min, 2)
    agg_speedup = round(opt_c4.aggregate_tps / stock_c1.aggregate_tps, 2)
    decode_speedup = round(opt_c1.decode_tps / stock_c1.decode_tps, 2)
    idle_cut_pct = round(
        ((stock_c1.gpu_idle_gap_p50_ms - opt_c4.gpu_idle_gap_p50_ms) / stock_c1.gpu_idle_gap_p50_ms) * 100.0,
        2,
    )

    return {
        "schema_version": OCR_BENCH_SCHEMA_VERSION,
        "benchmark": "ocr_pipeline",
        "source_mode": "demo",
        "provenance": "PRIOR",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "url": "demo://rtx3090/chandra-ocr-2",
        "model": "chandra-ocr-2",
        "hardware": "RTX 3090 (24G GDDR6X, 936GB/s)",
        "prompt_preset": "chandra",
        "cache_mode": "cold",
        "prefetch": 4,
        "patch_align": 28,
        "trim_margins": False,
        "loop_guard": True,
        "diagnostics": [
            f"DEMO_SPEEDUP={pages_speedup:.2f}x pages/min",
            f"IDLE_GAP_REDUCTION={idle_cut_pct:.1f}%",
        ],
        "pages_per_min": opt_c4.pages_per_min,
        "sec_per_page_p50": opt_c4.sec_per_page_p50,
        "sec_per_page_p95": opt_c4.sec_per_page_p95,
        "render_ms_p50": opt_c4.render_ms_p50,
        "preprocess_ms_p50": opt_c4.preprocess_ms_p50,
        "queue_wait_ms_p50": opt_c4.queue_wait_ms_p50,
        "ttft_p50_ms": opt_c4.ttft_p50_ms,
        "ttft_p95_ms": opt_c4.ttft_p95_ms,
        "decode_tps": opt_c4.decode_tps,
        "aggregate_tps": opt_c4.aggregate_tps,
        "step_cycle_p50_ms": opt_c4.step_cycle_p50_ms,
        "step_cycle_p95_ms": opt_c4.step_cycle_p95_ms,
        "speculative_burst_detected": True,
        "gpu_idle_gap_p50_ms": opt_c4.gpu_idle_gap_p50_ms,
        "vision_tokens_mean": vis_tokens,
        "loop_aborts": 0,
        "peak_vram_mib": 13180.0,
        "vm_swap_kb": 0,
        "memory": {
            "poller_source": "demo_rtx3090_sim",
            "samples": 24,
            "peak_vram_mib": 13180.0,
            "min_free_vram_mib": 11396.0,
            "peak_gtt_mib": None,
            "vm_swap_kb": 0,
        },
        "parity": parity,
        "verdict": opt_verdict["verdict"],
        "void": False,
        "failure_reasons": [],
        "roofline_verdict": opt_verdict,
        "speedup": {
            "pages_per_min_x": pages_speedup,
            "aggregate_tps_x": agg_speedup,
            "single_stream_decode_x": decode_speedup,
            "gpu_idle_gap_reduction_pct": idle_cut_pct,
        },
        "baseline": baseline_report,
        "optimized": optimized_report,
        "levels": [asdict(stock_c1), asdict(opt_c1), asdict(opt_c2), asdict(opt_c4)],
        "pages": opt_pages,
    }


def render_ocr_bench_table(report: Mapping[str, Any], *, max_width: int = 76) -> str:
    """Render a crisp pure-ASCII Glass-Box OCR Pipeline table (<= 76 columns)."""
    w = max(64, min(76, int(max_width)))
    inner = w - 4
    bar = "+" + "-" * (w - 2) + "+"

    def _box_row(text: str) -> str:
        c = _clean_ascii(text)
        if len(c) > inner:
            c = c[: inner - 3] + "..."
        return f"| {c:<{inner}} |"

    def _box_wrapped(prefix: str, text: str) -> list[str]:
        import textwrap

        clean_t = _clean_ascii(text).strip()
        wrapped = textwrap.wrap(
            f"{prefix}{clean_t}",
            width=inner,
            subsequent_indent=" " * len(prefix),
            break_long_words=True,
            break_on_hyphens=False,
        )
        return [_box_row(ln) for ln in (wrapped or [prefix.rstrip()])]

    mem = report.get("memory") or {}
    verd = report.get("roofline_verdict") or {}
    parity = report.get("parity") or {}
    diags = list(report.get("diagnostics") or [])
    mode_tag = "DEMO" if report.get("source_mode") == "demo" else "LIVE"
    hw_str = str(report.get("hardware") or mem.get("poller_source") or "n/a")

    lines: list[str] = [
        bar,
        _box_row(f"ROOFLAB OCR BENCH [{mode_tag}] | {report.get('model', 'unknown')}"),
        _box_row(
            f"Endpoint: {report.get('url', '')} (preset={report.get('prompt_preset', 'chandra')}, "
            f"cache={report.get('cache_mode', 'cold')})"
        ),
        _box_row(
            f"HW: {hw_str} | Prefetch={report.get('prefetch', 0)} "
            f"Patch={report.get('patch_align', 28)}px Trim={bool(report.get('trim_margins', False))}"
        ),
        bar,
        _box_row(
            f"{'Cfg/Lvl':<12} {'pg/m':>5} {'s/pg':>5} {'Rnd/Pre':>7} "
            f"{'Gap':>4} {'TTFT':>5} {'Dec/Agg':>8} {'Step/ITL':>10} {'Ab':>2}"
        ),
        bar,
    ]

    for lv in report.get("levels") or []:
        conc_v = int(lv.get("concurrency", 1))
        ok_v = int(lv.get("requests_ok", 0))
        tot_v = int(lv.get("requests_total", 0))
        raw_cfg = str(lv.get("config_label") or f"C={conc_v}")
        if raw_cfg == f"C={conc_v}" and tot_v > 0:
            cand_cfg = f"C={conc_v} ({ok_v}/{tot_v})"
            cfg = cand_cfg if len(cand_cfg) <= 12 else f"C={conc_v} {ok_v}/{tot_v}"[:12]
        else:
            cfg = raw_cfg.replace("MMFlash+Prefetch ", "MMF+")[:12]
        ppm_s = f"{float(lv.get('pages_per_min', 0.0)):.1f}"
        spg_s = f"{float(lv.get('sec_per_page_p50', 0.0)):.2f}"
        rp_s = f"{float(lv.get('render_ms_p50', 0.0)):.0f}/{float(lv.get('preprocess_ms_p50', 0.0)):.0f}"
        gap_s = f"{float(lv.get('gpu_idle_gap_p50_ms', 0.0)):.1f}"
        ttft_s = f"{float(lv.get('ttft_p50_ms', 0.0)):.0f}ms"
        da_s = f"{float(lv.get('decode_tps', 0.0)):.0f}/{float(lv.get('aggregate_tps', 0.0)):.0f}"
        if lv.get("speculative_burst_detected") and float(lv.get("step_cycle_p50_ms") or 0.0) > 0.0:
            si_s = f"{float(lv['step_cycle_p50_ms']):.1f}/{float(lv['step_cycle_p95_ms']):.1f}*"
        else:
            si_s = f"{float(lv.get('itl_p50_ms', 0.0)):.1f}/{float(lv.get('itl_p95_ms', 0.0)):.1f}"
        ab_s = f"{int(lv.get('loop_aborts', 0))}"
        lines.append(
            _box_row(
                f"{cfg:<12} {ppm_s:>5} {spg_s:>5} {rp_s:>7} "
                f"{gap_s:>4} {ttft_s:>5} {da_s:>8} {si_s:>10} {ab_s:>2}"
            )
        )

    lines.append(bar)
    pv = f"{mem['peak_vram_mib']:.0f} MiB" if mem.get("peak_vram_mib") is not None else "n/a"
    sw = f"{int(report.get('vm_swap_kb', mem.get('vm_swap_kb', 0)))} kB"
    vt = f"{float(report.get('vision_tokens_mean', 0.0)):.0f}"
    lines.append(_box_row(f"Memory ({mem.get('poller_source', 'n/a')}): PeakVRAM={pv} VmSwap={sw} VisTok={vt}"))

    if parity.get("evaluated"):
        p_stat = "PASS" if parity.get("parity_passed") else "FAIL"
        lines.append(
            _box_row(
                f"Parity: {p_stat} CER={float(parity.get('mean_cer_pct', 0.0)):.2f}% "
                f"WER={float(parity.get('mean_wer_pct', 0.0)):.2f}% "
                f"Ex={float(parity.get('exact_match_ratio', 0.0)) * 100.0:.0f}% "
                f"Tbl={float(parity.get('table_structure_match_ratio', 0.0)) * 100.0:.0f}% "
                f"TeX={float(parity.get('latex_block_match_ratio', 0.0)) * 100.0:.0f}%"
            )
        )
    else:
        lines.append(_box_row("Parity: NOT_EVALUATED (pass --baseline JSON for CER=0.0% gate)"))

    speedup = report.get("speedup")
    if isinstance(speedup, Mapping):
        lines.append(
            _box_row(
                f"Demo Speedup: {float(speedup.get('pages_per_min_x', 1.0)):.2f}x pages/min | "
                f"{float(speedup.get('aggregate_tps_x', 1.0)):.2f}x agg t/s | "
                f"-{float(speedup.get('gpu_idle_gap_reduction_pct', 0.0)):.1f}% IdleGap"
            )
        )

    if diags:
        lines.extend(_box_wrapped("Diagnostics: ", ", ".join(str(d) for d in diags)))
    lines.append(_box_row(f"OCR Verdict: {report.get('verdict', verd.get('verdict', 'UNKNOWN'))}"))
    reason = str(verd.get("reason") or "")
    if reason:
        lines.extend(_box_wrapped("Why: ", reason))
    lines.append(bar)
    return "\n".join(lines) + "\n"


def ocr_bench_to_json(report: Mapping[str, Any]) -> str:
    """Serialize OCR pipeline benchmark report to strict finite JSON (allow_nan=False)."""
    _assert_finite(report)
    return json.dumps(report, indent=2, allow_nan=False) + "\n"


def build_ocr_bench_parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    """Configure an ArgumentParser for `rooflab ocr-bench`."""
    ap = parser or argparse.ArgumentParser(
        prog="rooflab ocr-bench",
        description="Universal Lossless Multimodal/OCR Pipeline Benchmark & Quality Gate.",
    )
    ap.add_argument(
        "--url",
        "--endpoint",
        dest="url",
        default="http://127.0.0.1:8081/v1",
        help="OpenAI-compatible base URL (default: http://127.0.0.1:8081/v1)",
    )
    ap.add_argument("--model", default=None, help="Optional model ID override (auto-detected via GET /models)")
    ap.add_argument(
        "--input",
        "-i",
        default=None,
        help="Optional PDF file, image file, or image directory (.png/.jpg/.webp); omits to run synthetic PNGs",
    )
    ap.add_argument("--pages", type=int, default=4, help="Synthetic page count or max pages from input (default: 4)")
    ap.add_argument("--width", type=int, default=1024, help="Synthetic PNG width (default: 1024)")
    ap.add_argument("--height", type=int, default=1408, help="Synthetic PNG height (default: 1408)")
    ap.add_argument("--dpi", type=int, default=144, help="PDF rasterization DPI when pypdfium2 installed (default: 144)")
    ap.add_argument(
        "--prompt-preset",
        choices=sorted(OCR_PROMPT_PRESETS),
        default="chandra",
        help="Preset OCR prompt mode (default: chandra)",
    )
    ap.add_argument("--prompt", default=None, help="Optional custom OCR prompt overriding --prompt-preset")
    ap.add_argument("--concurrency", default="1,2,4", help="Comma-separated concurrency levels (default: 1,2,4)")
    ap.add_argument("--rounds", type=int, default=1, help="Timed rounds per concurrency level (default: 1)")
    ap.add_argument("--warmup", type=int, default=0, help="Warmup requests before sweep (default: 0)")
    ap.add_argument("--max-tokens", type=int, default=2048, help="Max output tokens per page (default: 2048)")
    ap.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0)")
    ap.add_argument("--seed", type=int, default=42, help="Base deterministic seed (default: 42)")
    ap.add_argument("--timeout", type=float, default=120.0, help="Per-request HTTP/SSE timeout in seconds (default: 120)")
    ap.add_argument("--prefetch", type=int, default=4, help="Bounded background prefetch workers (default: 4)")
    ap.add_argument("--trim-margins", action="store_true", help="Losslessly trim outer white borders when PIL is installed")
    ap.add_argument("--min-keep-margin-px", type=int, default=16, help="Min margin retained when trimming (default: 16)")
    ap.add_argument("--max-trim-ratio", type=float, default=0.35, help="Max trim ratio per axis (default: 0.35)")
    ap.add_argument("--patch-align", type=int, default=28, help="Vision encoder patch tile size in px (default: 28)")
    ap.add_argument("--pad-to-patch", action="store_true", help="Pad image edges to exact patch_align grid when PIL available")
    ap.add_argument(
        "--cache-mode",
        choices=["cold", "warm"],
        default="cold",
        help="Prompt prefix cache mode: cold or warm (default: cold)",
    )
    ap.add_argument("--no-loop-guard", action="store_true", help="Disable live streaming repeat-loop abort guard")
    ap.add_argument("--retry-on-loop", action="store_true", help="Retry once at temperature=0.05 on repeat-loop abort")
    ap.add_argument(
        "--baseline",
        "--baseline-json",
        dest="baseline",
        default=None,
        help="Optional baseline OCR JSON path for zero-loss CER/WER/table/LaTeX gate",
    )
    ap.add_argument("--max-cer-pct", type=float, default=0.0, help="Maximum allowed CER %% for parity pass (default: 0.0)")
    ap.add_argument("--pid", type=int, default=None, help="Optional server PID for /proc/<pid>/status VmSwap tracking")
    ap.add_argument("--no-mem-poll", action="store_true", help="Disable background NVML/AMD sysfs memory polling")
    ap.add_argument("--api-key", default=None, help="Optional Bearer API key for OpenAI endpoint")
    ap.add_argument("--allow-insecure-http", action="store_true", help="Allow Bearer API key over non-loopback http://")
    ap.add_argument(
        "--demo",
        action="store_true",
        help="Run deterministic RTX 3090 chandra-ocr-2 Stock C=1 vs MMFlash+Prefetch C=4 simulation",
    )
    ap.add_argument("--json", action="store_true", help="Print strict finite JSON report to stdout")
    ap.add_argument("--out", default=None, help="Optional path to save strict finite JSON report")
    return ap


def run_ocr_bench_cli(args: argparse.Namespace) -> int:
    """Execute `rooflab ocr-bench` from parsed CLI arguments."""
    import sys

    try:
        if bool(getattr(args, "demo", False)):
            report = run_ocr_bench_demo()
        else:
            conc_raw = str(getattr(args, "concurrency", "1,2,4"))
            conc_levels = [int(tok.strip()) for tok in conc_raw.split(",") if tok.strip()]
            if not conc_levels:
                raise ValueError("Empty --concurrency list")
            pages_i = int(getattr(args, "pages", 4))
            inp = getattr(args, "input", None)
            report = run_ocr_bench(
                url=str(getattr(args, "url", "http://127.0.0.1:8081/v1")),
                model=getattr(args, "model", None),
                input_path=inp,
                num_pages=pages_i,
                max_pages=pages_i if inp is not None else None,
                width=int(getattr(args, "width", 1024)),
                height=int(getattr(args, "height", 1408)),
                dpi=int(getattr(args, "dpi", 144)),
                prompt_preset=str(getattr(args, "prompt_preset", "chandra")),
                prompt=getattr(args, "prompt", None),
                concurrency=conc_levels,
                rounds=int(getattr(args, "rounds", 1)),
                warmup=int(getattr(args, "warmup", 0)),
                max_tokens=int(getattr(args, "max_tokens", 2048)),
                temperature=float(getattr(args, "temperature", 0.0)),
                seed=int(getattr(args, "seed", 42)),
                timeout=float(getattr(args, "timeout", 120.0)),
                api_key=getattr(args, "api_key", None),
                prefetch=int(getattr(args, "prefetch", 4)),
                trim_margins=bool(getattr(args, "trim_margins", False)),
                min_keep_margin_px=int(getattr(args, "min_keep_margin_px", 16)),
                max_trim_ratio=float(getattr(args, "max_trim_ratio", 0.35)),
                patch_align=int(getattr(args, "patch_align", 28)),
                pad_to_patch=bool(getattr(args, "pad_to_patch", False)),
                cache_mode=str(getattr(args, "cache_mode", "cold")),
                loop_guard=not bool(getattr(args, "no_loop_guard", False)),
                retry_on_loop=bool(getattr(args, "retry_on_loop", False)),
                baseline_pages=getattr(args, "baseline", None),
                max_cer_pct=float(getattr(args, "max_cer_pct", 0.0)),
                poll_memory=not bool(getattr(args, "no_mem_poll", False)),
                server_pid=getattr(args, "pid", None),
                allow_insecure_http=bool(getattr(args, "allow_insecure_http", False)),
            )
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    out_path = getattr(args, "out", None)
    if out_path:
        _atomic_write_text(out_path, ocr_bench_to_json(report), mode=0o644)
    if getattr(args, "json", False):
        print(ocr_bench_to_json(report), end="")
    else:
        print(render_ocr_bench_table(report), end="")
    return 2 if report.get("void") is True else 0
