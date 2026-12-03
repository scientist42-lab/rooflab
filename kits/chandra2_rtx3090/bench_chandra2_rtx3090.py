#!/usr/bin/env python3
"""1-Click RTX 3090 (sm_86, 24 GiB) OCR Benchmark for Chandra-OCR-2.

Benchmarks any OpenAI-compatible SGLang, vLLM, or llama.cpp vision endpoint
using either user-supplied document images (--image) or 5 deterministic
synthetic OCR test pages (de_docs, math_latex, tables_html, handwriting_forms,
en_papers). Measures TTFT (s), decode throughput (t/s), total wall time
(s/page), and output token count across warmup + N timed runs per page, and
emits JSON + Markdown comparison tables across:
  - Stock BF16
  - W8A16 Marlin
  - W8A16 + MMFlash
  - W8A16 + Native MTP

Zero GPU usage in --self-test mode; zero external network dependencies.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import http.server
import io
import ipaddress
import json
import math
import os
import pathlib
import random
import statistics
import struct
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from typing import Any

try:
    from PIL import Image, ImageDraw, ImageFont

    HAS_PIL = True
except Exception:  # pragma: no cover
    HAS_PIL = False


CANONICAL_CONFIGS: list[str] = [
    "Stock BF16",
    "W8A16 Marlin",
    "W8A16 + MMFlash",
    "W8A16 + Native MTP",
]

SYNTHETIC_DOMAINS: list[str] = [
    "de_docs",
    "math_latex",
    "tables_html",
    "handwriting_forms",
    "en_papers",
]

DEFAULT_PROMPT = (
    "Convert this document page into clean Markdown with LaTeX math and HTML "
    "tables, preserving all text, headers, and numeric values verbatim."
)


def _load_font(size: int, bold: bool = False) -> Any:
    if not HAS_PIL:
        return None
    candidates = (
        [
            "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _minimal_png_bytes(width: int, height: int, seed: int) -> bytes:
    """Pure-stdlib deterministic grayscale PNG fallback if PIL is unavailable."""
    rng = random.Random(seed)
    rows: list[bytes] = []
    for y in range(height):
        row = bytearray([0])  # filter type 0
        bar = 40 if (24 <= y % 64 <= 32) else 245
        for x in range(width):
            val = bar if (40 <= x <= width - 40) else 250
            if bar == 40 and rng.random() < 0.25:
                val = 235
            row.append(val)
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 0, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, level=6))
        + chunk(b"IEND", b"")
    )


def render_synthetic_page(domain: str, width: int = 672, height: int = 896) -> bytes:
    """Render one deterministic synthetic OCR document page as PNG bytes."""
    if domain not in SYNTHETIC_DOMAINS:
        raise ValueError(f"Unknown synthetic domain: {domain}")
    seed_map = {d: 1009 + i * 97 for i, d in enumerate(SYNTHETIC_DOMAINS)}
    seed = seed_map[domain]

    if not HAS_PIL:
        return _minimal_png_bytes(width, height, seed)

    img = Image.new("RGB", (width, height), (252, 252, 250))
    draw = ImageDraw.Draw(img)
    f_title = _load_font(22, bold=True)
    f_head = _load_font(16, bold=True)
    f_body = _load_font(14, bold=False)
    f_small = _load_font(12, bold=False)

    draw.rectangle([(24, 24), (width - 24, height - 24)], outline=(180, 180, 180), width=1)
    y = 44

    if domain == "de_docs":
        draw.text((44, y), "PRUEFBERICHT & RECHNUNG Nr. 2026-0418", fill=(15, 25, 45), font=f_title)
        y += 38
        draw.line([(44, y), (width - 44, y)], fill=(40, 60, 90), width=2)
        y += 18
        lines = [
            "Aussteller: Nordwerk Messtechnik GmbH, Industriestr. 14, 80331 Muenchen",
            "Empfaenger: Labor fuer Angewandte Informatik, Aktenzeichen AZ-7741-DE",
            "Leistungszeitraum: 01.11.2026 bis 28.11.2026 | Zahlungsziel: 14 Tage netto",
            "",
            "1. Zusammenfassung der Pruefergebnisse",
            "Die thermische Stabilitaetspruefung der optischen Sensorbaugruppe S-42",
            "wurde ueber 72 Stunden bei einer Umgebungstemperatur von 23,5 C und",
            "einer relativen Luftfeuchte von 45 % durchgefuehrt. Alle Grenzwerte",
            "gemaess DIN EN 61010-1 wurden ohne Abweichung eingehalten.",
            "",
            "2. Kostenaufstellung (EUR)",
            "Pos. 10  Kalibrierung Spektralmodul       4,0 Std.   145,00    580,00 EUR",
            "Pos. 20  Dauerlauf-Protokollierung       12,0 Std.    95,00  1.140,00 EUR",
            "Pos. 30  Pruefplakette und Zertifikat     1,0 Stk.    85,00     85,00 EUR",
            "--------------------------------------------------------------------------",
            "Zwischensumme netto:                                         1.805,00 EUR",
            "Umsatzsteuer 19 %:                                             342,95 EUR",
            "Gesamtbetrag brutto:                                         2.147,95 EUR",
            "",
            "Hinweis: Bitte geben Sie bei Ueberweisung die Rechnungsnummer 2026-0418 an.",
        ]
        for ln in lines:
            font = f_head if ln.startswith(("1.", "2.", "Gesamtbetrag")) else f_body
            draw.text((44, y), ln, fill=(20, 20, 20), font=font)
            y += 26

    elif domain == "math_latex":
        draw.text((44, y), "Theorem 4.2: Spectral Convergence & Variational Bound", fill=(15, 25, 45), font=f_title)
        y += 40
        draw.line([(44, y), (width - 44, y)], fill=(40, 60, 90), width=2)
        y += 20
        lines = [
            "Let H be a separable Hilbert space and A: D(A) -> H a self-adjoint operator",
            "with discrete spectrum 0 < lambda_1 <= lambda_2 <= ... -> infinity.",
            "",
            "Definition (KL-Regularized Objective):",
            "  L(theta) = E_{x ~ p}[ sum_{t=1}^{T} w_t * D_KL( p_ref(.|x_<t) || q_theta(.|x_<t) ) ]",
            "  where w_t = (1 + beta * min(KL_vis(t), c_max)) * rho^{t - 1},  rho = 0.5.",
            "",
            "Proposition 1 (Expected Acceptance Length):",
            "  E[tau(K)] = 1 + sum_{j=1}^{K} prod_{i=1}^{j} alpha_i",
            "  For uniform acceptance alpha_i = alpha in (0, 1):",
            "  E[tau(K)] = (1 - alpha^{K+1}) / (1 - alpha).",
            "",
            "Lemma 2 (Integral Representation):",
            "  I(a, b) = integral_{0}^{infinity} x^{a - 1} exp(-b * x) dx = Gamma(a) / b^{a}",
            "  for Re(a) > 0 and Re(b) > 0.",
            "",
            "Matrix Factorization Identity:",
            "  || W - U * V^T ||_F^2 = sum_{i=1}^{m} sum_{j=1}^{n} (W_{ij} - <u_i, v_j>)^2",
            "  subject to rank(U) <= r,  r = 16,  eps = 1e-6.",
            "",
            "Proof Sketch: Apply Parseval's identity and monotone convergence to the",
            "truncated eigenbasis expansion; the residual decays as O(lambda_{r+1}^{-2}).",
        ]
        for ln in lines:
            font = f_head if ln.startswith(("Definition", "Proposition", "Lemma", "Matrix")) else f_body
            draw.text((44, y), ln, fill=(20, 20, 20), font=font)
            y += 28

    elif domain == "tables_html":
        draw.text((44, y), "Quarterly Telemetry & Inference Cost Summary (2026)", fill=(15, 25, 45), font=f_title)
        y += 40
        headers = ["Config", "Precision", "VRAM (GiB)", "TTFT (s)", "Decode (t/s)", "Pages/min"]
        rows = [
            ["Baseline", "BF16", "12.4", "0.42", "54.2", "18.6"],
            ["Marlin", "W8A16", "7.1", "0.39", "79.8", "26.1"],
            ["Native MTP", "W8A16+K4", "7.3", "0.40", "148.5", "41.4"],
            ["MMFlash B16", "BF16+B16", "13.6", "0.43", "182.0", "48.9"],
            ["MMFlash Q8", "W8A16+B16", "8.2", "0.40", "214.7", "55.2"],
            ["Batch-4", "W8A16+B16", "11.8", "0.51", "410.3", "96.4"],
        ]
        col_x = [44, 155, 255, 355, 445, 550, width - 44]
        row_h = 38
        # Header background
        draw.rectangle([(col_x[0], y), (col_x[-1], y + row_h)], fill=(230, 236, 245), outline=(60, 60, 60))
        for i, h in enumerate(headers):
            draw.text((col_x[i] + 6, y + 10), h, fill=(10, 20, 40), font=f_small)
            draw.line([(col_x[i], y), (col_x[i], y + row_h * (len(rows) + 1))], fill=(80, 80, 80), width=1)
        draw.line([(col_x[-1], y), (col_x[-1], y + row_h * (len(rows) + 1))], fill=(80, 80, 80), width=1)
        y += row_h
        for r_idx, row in enumerate(rows):
            bg = (248, 250, 252) if r_idx % 2 == 1 else (255, 255, 255)
            draw.rectangle([(col_x[0], y), (col_x[-1], y + row_h)], fill=bg, outline=(120, 120, 120))
            for i, cell in enumerate(row):
                draw.text((col_x[i] + 6, y + 10), cell, fill=(25, 25, 25), font=f_small)
            y += row_h
        y += 28
        notes = [
            "Table Notes:",
            "- Measurements collected on single 24 GiB Ampere sm_86 workstation.",
            "- Context length fixed at 32,768 tokens; image max_pixels = 262,144.",
            "- Mean page output length = 420 Markdown/HTML tokens.",
            "- All outputs audited for zero target-model logit drift.",
        ]
        for ln in notes:
            draw.text((44, y), ln, fill=(30, 30, 30), font=f_body)
            y += 26

    elif domain == "handwriting_forms":
        draw.text((44, y), "FIELD INSPECTION & LAB INTAKE FORM (REV 3.1)", fill=(15, 25, 45), font=f_title)
        y += 38
        fields = [
            ("Form ID:", "LAB-2026-08914"),
            ("Date / Time:", "2026-11-28  09:42 UTC"),
            ("Inspector:", "Dr. E. Lindner (Dept. 04)"),
            ("Sample Batch:", "B-3090-OCR-A7"),
            ("Ambient Temp:", "22.4 C    Humidity: 41 %"),
        ]
        for label, val in fields:
            draw.text((44, y), label, fill=(20, 20, 20), font=f_head)
            draw.rectangle([(190, y - 4), (width - 44, y + 24)], outline=(90, 90, 90), width=1)
            draw.text((200, y + 1), val, fill=(25, 45, 95), font=f_body)
            y += 38

        y += 10
        draw.text((44, y), "Inspection Checklist:", fill=(15, 25, 45), font=f_head)
        y += 30
        checks = [
            (True, "Visual seal intact and barcode scanned"),
            (True, "Calibration certificate attached (ID #CAL-992)"),
            (False, "Secondary moisture barrier required"),
            (True, "Approved for immediate archival OCR ingest"),
        ]
        for checked, label in checks:
            draw.rectangle([(52, y + 2), (68, y + 18)], outline=(40, 40, 40), width=2)
            if checked:
                draw.line([(54, y + 10), (59, y + 16), (67, y + 4)], fill=(20, 50, 120), width=2)
            draw.text((82, y), label, fill=(25, 25, 25), font=f_body)
            y += 30

        y += 14
        draw.text((44, y), "Handwritten Remarks:", fill=(15, 25, 45), font=f_head)
        y += 28
        draw.rectangle([(44, y), (width - 44, y + 140)], outline=(100, 100, 100), width=1)
        remarks = [
            "Page 2 corner slightly creased; contrast remains legible.",
            "Serial stamp reads 8841-K9; verified against ledger entry.",
            "Priority queue: normal (turnaround <= 24h).",
        ]
        ry = y + 16
        for ln in remarks:
            draw.text((58, ry), ln, fill=(30, 50, 105), font=f_body)
            ry += 32

        # Deterministic subtle scan speckle
        rng = random.Random(seed)
        px = img.load()
        for _ in range(1800):
            sx = rng.randint(25, width - 26)
            sy = rng.randint(25, height - 26)
            r, g, b = px[sx, sy]
            delta = rng.randint(-14, 6)
            px[sx, sy] = (
                max(0, min(255, r + delta)),
                max(0, min(255, g + delta)),
                max(0, min(255, b + delta)),
            )

    elif domain == "en_papers":
        draw.text((44, y), "Block-Diffusion Speculative Decoding for Multimodal OCR", fill=(15, 25, 45), font=f_title)
        y += 34
        draw.text((44, y), "Technical Note 2026-11 | Systems & Quantization Benchmark", fill=(70, 70, 70), font=f_small)
        y += 26
        draw.line([(44, y), (width - 44, y)], fill=(40, 60, 90), width=2)
        y += 20
        draw.text((44, y), "Abstract", fill=(15, 25, 45), font=f_head)
        y += 26
        abstract = [
            "Optical character recognition (OCR) models built on vision-language",
            "transformers exhibit strong local predictability once visual tokens",
            "are encoded. Unlike open-ended chat generation, structured document",
            "transcription repeats layout markup, column delimiters, LaTeX macros,",
            "and high-confidence alphanumeric spans.",
            "",
            "1. Motivation and Memory-Bandwidth Bottleneck",
            "During autoregressive decoding at batch size B = 1 on a 24 GiB GPU,",
            "each generated token streams the entire model weight matrix across",
            "GDDR6X memory bandwidth. Speculative decoding amortizes weight reads",
            "over E[tau] accepted tokens per target forward pass while preserving",
            "exact target-distribution output fidelity.",
            "",
            "2. Experimental Protocol",
            "We evaluate five out-of-distribution document domains covering German",
            "administrative forms, LaTeX equations, dense HTML tables, scanned",
            "checklists, and two-column technical prose. Each endpoint is warmed",
            "before collecting N = 3 timed streaming passes measuring TTFT (s),",
            "decode throughput (t/s), total wall time (s/page), and token count.",
        ]
        for ln in abstract:
            font = f_head if ln.startswith(("1.", "2.")) else f_body
            draw.text((44, y), ln, fill=(20, 20, 20), font=font)
            y += 26

    # Footer
    draw.line([(44, height - 56), (width - 44, height - 56)], fill=(190, 190, 190), width=1)
    draw.text(
        (44, height - 46),
        f"Synthetic OCR Benchmark Page | Domain: {domain} | Resolution: {width}x{height}",
        fill=(100, 100, 100),
        font=f_small,
    )

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def _detect_mime(path: pathlib.Path) -> str:
    ext = path.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        return "image/jpeg"
    if ext == ".webp":
        return "image/webp"
    return "image/png"


def load_pages(
    image_args: list[str],
    domains: list[str],
    save_synthetic_dir: str | None = None,
) -> list[dict[str, Any]]:
    """Build list of page descriptors: {name, mime, png_bytes, sha256}."""
    pages: list[dict[str, Any]] = []
    if image_args:
        resolved_files: list[pathlib.Path] = []
        for raw in image_args:
            p = pathlib.Path(raw)
            if p.is_dir():
                for child in sorted(p.iterdir()):
                    if child.is_file() and child.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                        resolved_files.append(child)
            elif p.is_file():
                resolved_files.append(p)
            else:
                raise FileNotFoundError(f"Image path not found: {raw}")
        if not resolved_files:
            raise ValueError("No supported image files found in --image paths")
        for fp in resolved_files:
            data = fp.read_bytes()
            pages.append(
                {
                    "name": fp.stem,
                    "source": str(fp.name),
                    "mime": _detect_mime(fp),
                    "bytes": data,
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            )
        return pages

    out_dir = pathlib.Path(save_synthetic_dir) if save_synthetic_dir else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    for dom in domains:
        data = render_synthetic_page(dom)
        if out_dir is not None:
            (out_dir / f"{dom}.png").write_bytes(data)
        pages.append(
            {
                "name": dom,
                "source": f"synthetic:{dom}",
                "mime": "image/png",
                "bytes": data,
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
    return pages


def _normalize_base_url(url: str) -> str:
    u = url.strip().rstrip("/")
    if u.endswith("/chat/completions"):
        u = u[: -len("/chat/completions")]
    return u


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Disable HTTP 3xx redirects to prevent SSRF/Bearer-leak redirect pivots."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        raise urllib.error.HTTPError(
            req.full_url,
            int(code),
            "HTTP redirects are disabled",
            headers,
            fp,
        )


_HTTP_OPENER = urllib.request.build_opener(_NoRedirectHandler())


def _is_loopback_host(host: str) -> bool:
    h = host.strip().lower().rstrip(".")
    if h in ("localhost", "localhost.localdomain"):
        return True
    try:
        ip = ipaddress.ip_address(h)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return bool(ip.ipv4_mapped.is_loopback)
    return bool(ip.is_loopback)


def _validate_request_security(url: str, api_key: str | None, allow_insecure_http: bool = False) -> None:
    parsed = urllib.parse.urlparse(url)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme {scheme!r}; expected http:// or https://")
    if api_key is not None and api_key != "":
        if "\r" in api_key or "\n" in api_key:
            raise ValueError("api_key must not contain CR/LF control characters")
        if scheme == "http" and not _is_loopback_host(parsed.hostname or "") and not allow_insecure_http:
            raise ValueError(
                "Refusing to send Authorization Bearer token over non-loopback http://; "
                "use https:// or pass --allow-insecure-http"
            )


def _build_headers(
    api_key: str | None,
    *,
    url: str | None = None,
    allow_insecure_http: bool = False,
) -> dict[str, str]:
    if url is not None:
        _validate_request_security(url, api_key, allow_insecure_http=allow_insecure_http)
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream, application/json",
    }
    if api_key:
        if "\r" in api_key or "\n" in api_key:
            raise ValueError("api_key must not contain CR/LF control characters")
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def auto_detect_model(
    base_url: str,
    api_key: str | None,
    timeout: float = 15.0,
    allow_insecure_http: bool = False,
) -> str:
    models_url = f"{base_url}/models"
    _validate_request_security(models_url, api_key, allow_insecure_http=allow_insecure_http)
    req = urllib.request.Request(
        models_url,
        headers=_build_headers(api_key, url=models_url, allow_insecure_http=allow_insecure_http),
        method="GET",
    )
    try:
        with _HTTP_OPENER.open(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        data = payload.get("data")
        if isinstance(data, list) and data:
            mid = data[0].get("id")
            if isinstance(mid, str) and mid.strip():
                return mid.strip()
    except Exception:
        pass
    return "datalab-to/chandra-ocr-2"


def _send_ocr_stream_request(
    base_url: str,
    model: str,
    page: dict[str, Any],
    prompt: str,
    max_tokens: int,
    temperature: float,
    seed: int,
    timeout: float,
    api_key: str | None,
    include_stream_options: bool = True,
    allow_insecure_http: bool = False,
) -> dict[str, Any]:
    b64 = base64.b64encode(page["bytes"]).decode("ascii")
    data_uri = f"data:{page['mime']};base64,{b64}"

    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
    }
    if include_stream_options:
        body["stream_options"] = {"include_usage": True}

    url = f"{base_url}/chat/completions"
    _validate_request_security(url, api_key, allow_insecure_http=allow_insecure_http)
    req_bytes = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=req_bytes,
        headers=_build_headers(api_key, url=url, allow_insecure_http=allow_insecure_http),
        method="POST",
    )

    t0 = time.perf_counter()
    t_first: float | None = None
    content_parts: list[str] = []
    non_empty_chunks = 0
    usage_completion_tokens: int | None = None
    timings_predicted_n: int | None = None
    timings_predicted_ms: float | None = None

    try:
        resp = _HTTP_OPENER.open(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        try:
            if exc.code == 400 and include_stream_options:
                exc.close()
                return _send_ocr_stream_request(
                    base_url=base_url,
                    model=model,
                    page=page,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    seed=seed,
                    timeout=timeout,
                    api_key=api_key,
                    include_stream_options=False,
                    allow_insecure_http=allow_insecure_http,
                )
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:500]
            except OSError:
                err_body = str(exc.reason or "")
        finally:
            try:
                exc.close()
            except Exception:
                pass
        raise RuntimeError(f"HTTP {exc.code} from {url}: {err_body}") from exc

    with resp:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "application/json" in ctype and "event-stream" not in ctype:
            raw_json = json.loads(resp.read().decode("utf-8"))
            t_end = time.perf_counter()
            t_first = t_end
            choices = raw_json.get("choices") or []
            if choices:
                msg = choices[0].get("message") or {}
                txt = msg.get("content") or ""
                if isinstance(txt, str):
                    content_parts.append(txt)
            usage = raw_json.get("usage") or {}
            if isinstance(usage.get("completion_tokens"), int):
                usage_completion_tokens = int(usage["completion_tokens"])
            timings = raw_json.get("timings") or {}
            if isinstance(timings.get("predicted_n"), int):
                timings_predicted_n = int(timings["predicted_n"])
            if isinstance(timings.get("predicted_ms"), (int, float)):
                timings_predicted_ms = float(timings["predicted_ms"])
        else:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                payload_str = line[5:].strip()
                if payload_str == "[DONE]":
                    break
                try:
                    ev = json.loads(payload_str)
                except json.JSONDecodeError:
                    continue

                choices = ev.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    piece = delta.get("content")
                    if piece is None:
                        piece = delta.get("reasoning_content")
                    if isinstance(piece, str) and piece:
                        if t_first is None:
                            t_first = time.perf_counter()
                        content_parts.append(piece)
                        non_empty_chunks += 1

                usage = ev.get("usage")
                if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
                    usage_completion_tokens = int(usage["completion_tokens"])

                timings = ev.get("timings")
                if isinstance(timings, dict):
                    if isinstance(timings.get("predicted_n"), int):
                        timings_predicted_n = int(timings["predicted_n"])
                    if isinstance(timings.get("predicted_ms"), (int, float)):
                        timings_predicted_ms = float(timings["predicted_ms"])

            t_end = time.perf_counter()

    wall_s = max(t_end - t0, 1e-9)
    if t_first is None:
        t_first = t_end
    ttft_s = max(t_first - t0, 0.0)
    decode_s = max(t_end - t_first, 0.0)

    if usage_completion_tokens is not None:
        out_tokens = usage_completion_tokens
        token_source = "usage.completion_tokens"
    elif timings_predicted_n is not None:
        out_tokens = timings_predicted_n
        token_source = "timings.predicted_n"
    else:
        out_tokens = non_empty_chunks
        token_source = "sse_chunks_est"

    if out_tokens > 1 and decode_s > 1e-6:
        decode_tps = (out_tokens - 1) / decode_s
    elif timings_predicted_n and timings_predicted_ms and timings_predicted_ms > 0:
        decode_tps = timings_predicted_n / (timings_predicted_ms / 1000.0)
    elif out_tokens > 0:
        decode_tps = out_tokens / wall_s
    else:
        decode_tps = 0.0

    effective_tps = out_tokens / wall_s if out_tokens > 0 else 0.0
    full_text = "".join(content_parts)

    return {
        "ttft_s": round(ttft_s, 6),
        "decode_s": round(decode_s, 6),
        "wall_s": round(wall_s, 6),
        "output_tokens": int(out_tokens),
        "decode_tps": round(decode_tps, 4),
        "effective_tps": round(effective_tps, 4),
        "token_source": token_source,
        "output_chars": len(full_text),
        "output_sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:16],
    }


def _safe_mean(vals: list[float]) -> float:
    return float(statistics.mean(vals)) if vals else 0.0


def _safe_stdev(vals: list[float]) -> float:
    return float(statistics.stdev(vals)) if len(vals) >= 2 else 0.0


def benchmark_endpoint(
    label: str,
    base_url: str,
    pages: list[dict[str, Any]],
    model: str | None = None,
    prompt: str = DEFAULT_PROMPT,
    warmup: int = 1,
    runs: int = 3,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    seed: int = 42,
    timeout: float = 300.0,
    api_key: str | None = None,
    quiet: bool = False,
    allow_insecure_http: bool = False,
) -> dict[str, Any]:
    norm_url = _normalize_base_url(base_url)
    _validate_request_security(norm_url, api_key, allow_insecure_http=allow_insecure_http)
    resolved_model = model or auto_detect_model(
        norm_url, api_key=api_key, allow_insecure_http=allow_insecure_http
    )

    if not quiet:
        print(f"[bench] label={label!r} url={norm_url} model={resolved_model} pages={len(pages)} warmup={warmup} runs={runs}")

    page_results: list[dict[str, Any]] = []
    all_ttft: list[float] = []
    all_decode_tps: list[float] = []
    all_wall: list[float] = []
    all_tokens: list[int] = []

    for page in pages:
        for w in range(warmup):
            _ = _send_ocr_stream_request(
                base_url=norm_url,
                model=resolved_model,
                page=page,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed + w,
                timeout=timeout,
                api_key=api_key,
                allow_insecure_http=allow_insecure_http,
            )

        timed_runs: list[dict[str, Any]] = []
        for r in range(runs):
            m = _send_ocr_stream_request(
                base_url=norm_url,
                model=resolved_model,
                page=page,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed + r,
                timeout=timeout,
                api_key=api_key,
                allow_insecure_http=allow_insecure_http,
            )
            timed_runs.append(m)

        ttfts = [x["ttft_s"] for x in timed_runs]
        dtps = [x["decode_tps"] for x in timed_runs]
        walls = [x["wall_s"] for x in timed_runs]
        toks = [x["output_tokens"] for x in timed_runs]

        all_ttft.extend(ttfts)
        all_decode_tps.extend(dtps)
        all_wall.extend(walls)
        all_tokens.extend(toks)

        p_entry = {
            "page": page["name"],
            "source": page["source"],
            "image_sha256": page["sha256"][:16],
            "runs": timed_runs,
            "mean_ttft_s": round(_safe_mean(ttfts), 4),
            "stdev_ttft_s": round(_safe_stdev(ttfts), 4),
            "mean_decode_tps": round(_safe_mean(dtps), 2),
            "stdev_decode_tps": round(_safe_stdev(dtps), 2),
            "mean_wall_s": round(_safe_mean(walls), 4),
            "stdev_wall_s": round(_safe_stdev(walls), 4),
            "mean_output_tokens": round(_safe_mean([float(t) for t in toks]), 1),
        }
        page_results.append(p_entry)
        if not quiet:
            print(
                f"  - {page['name']:<18} TTFT={p_entry['mean_ttft_s']:.3f}s  "
                f"Decode={p_entry['mean_decode_tps']:.1f} t/s  "
                f"Wall={p_entry['mean_wall_s']:.3f}s/page  "
                f"Tokens={p_entry['mean_output_tokens']:.0f}"
            )

    summary = {
        "pages": len(pages),
        "runs_per_page": runs,
        "total_timed_requests": len(all_wall),
        "mean_ttft_s": round(_safe_mean(all_ttft), 4),
        "mean_decode_tps": round(_safe_mean(all_decode_tps), 2),
        "mean_wall_s_per_page": round(_safe_mean(all_wall), 4),
        "mean_output_tokens": round(_safe_mean([float(t) for t in all_tokens]), 1),
        "total_output_tokens": int(sum(all_tokens)),
    }
    return {
        "label": label,
        "url": norm_url,
        "model": resolved_model,
        "warmup": warmup,
        "runs": runs,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "summary": summary,
        "per_page": page_results,
    }


def build_comparison_rows(entries: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    ordered_labels: list[str] = list(CANONICAL_CONFIGS)
    for k in entries:
        if k not in ordered_labels:
            ordered_labels.append(k)

    base_entry = entries.get("Stock BF16")
    base_wall = (
        base_entry["summary"]["mean_wall_s_per_page"]
        if base_entry and base_entry["summary"]["mean_wall_s_per_page"] > 0
        else None
    )
    base_tps = (
        base_entry["summary"]["mean_decode_tps"]
        if base_entry and base_entry["summary"]["mean_decode_tps"] > 0
        else None
    )

    rows: list[dict[str, Any]] = []
    for label in ordered_labels:
        ent = entries.get(label)
        if ent is None:
            rows.append(
                {
                    "configuration": label,
                    "status": "pending",
                    "pages": None,
                    "mean_ttft_s": None,
                    "mean_decode_tps": None,
                    "mean_wall_s_per_page": None,
                    "mean_output_tokens": None,
                    "wall_speedup_vs_stock_bf16": None,
                    "decode_speedup_vs_stock_bf16": None,
                }
            )
            continue

        s = ent["summary"]
        wall_spd = round(base_wall / s["mean_wall_s_per_page"], 2) if (base_wall and s["mean_wall_s_per_page"] > 0) else None
        dec_spd = round(s["mean_decode_tps"] / base_tps, 2) if (base_tps and s["mean_decode_tps"] > 0) else None
        rows.append(
            {
                "configuration": label,
                "status": "measured",
                "pages": s["pages"],
                "mean_ttft_s": s["mean_ttft_s"],
                "mean_decode_tps": s["mean_decode_tps"],
                "mean_wall_s_per_page": s["mean_wall_s_per_page"],
                "mean_output_tokens": s["mean_output_tokens"],
                "wall_speedup_vs_stock_bf16": wall_spd,
                "decode_speedup_vs_stock_bf16": dec_spd,
            }
        )
    return rows


def render_markdown_report(entries: dict[str, dict[str, Any]], comparison_rows: list[dict[str, Any]]) -> str:
    lines: list[str] = [
        "# Chandra-OCR-2 RTX 3090 Benchmark Report",
        "",
        "## Configuration Comparison (`Stock BF16` vs `W8A16 Marlin` vs `W8A16 + MMFlash` vs `W8A16 + Native MTP`)",
        "",
        "| Configuration | Status | Pages | Mean TTFT (s) | Decode (t/s) | Wall (s/page) | Output Tokens | Wall Speedup vs Stock BF16 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in comparison_rows:
        if r["status"] != "measured":
            lines.append(f"| `{r['configuration']}` | pending | - | - | - | - | - | - |")
        else:
            spd = f"{r['wall_speedup_vs_stock_bf16']:.2f}x" if r["wall_speedup_vs_stock_bf16"] is not None else "-"
            lines.append(
                f"| `{r['configuration']}` | measured | {r['pages']} | "
                f"{r['mean_ttft_s']:.3f} | {r['mean_decode_tps']:.1f} | "
                f"{r['mean_wall_s_per_page']:.3f} | {r['mean_output_tokens']:.1f} | {spd} |"
            )

    for label, ent in entries.items():
        lines.extend(
            [
                "",
                f"## Per-Page Breakdown: `{label}`",
                "",
                f"- Endpoint: `{ent['url']}` | Model: `{ent['model']}` | Warmup: `{ent['warmup']}` | Timed Runs/Page: `{ent['runs']}`",
                "",
                "| Page / Domain | Mean TTFT (s) | Decode (t/s) | Wall (s/page) | Output Tokens | Output SHA-256 (run 1) |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )
        for p in ent["per_page"]:
            sha = p["runs"][0]["output_sha256"] if p["runs"] else "-"
            lines.append(
                f"| `{p['page']}` | {p['mean_ttft_s']:.3f} | {p['mean_decode_tps']:.1f} | "
                f"{p['mean_wall_s']:.3f} | {p['mean_output_tokens']:.1f} | `{sha}` |"
            )
    lines.append("")
    return "\n".join(lines)


def _atomic_write_text(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _verify_finite(obj: Any) -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float detected: {obj}")
    elif isinstance(obj, dict):
        for v in obj.values():
            _verify_finite(v)
    elif isinstance(obj, list):
        for v in obj:
            _verify_finite(v)


def save_outputs(
    entries: dict[str, dict[str, Any]],
    out_json: pathlib.Path,
    out_md: pathlib.Path,
) -> dict[str, Any]:
    comparison_rows = build_comparison_rows(entries)
    payload = {
        "schema_version": "chandra2_rtx3090_bench_v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "canonical_configs": CANONICAL_CONFIGS,
        "comparison_table": comparison_rows,
        "runs_by_label": entries,
    }
    _verify_finite(payload)
    json_text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    md_text = render_markdown_report(entries, comparison_rows)
    _atomic_write_text(out_json, json_text)
    _atomic_write_text(out_md, md_text)
    return payload


def _load_merged_entries(paths: list[str]) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for raw in paths:
        data = json.loads(pathlib.Path(raw).read_text(encoding="utf-8"))
        if isinstance(data.get("runs_by_label"), dict):
            for k, v in data["runs_by_label"].items():
                merged[k] = v
        elif "label" in data and "summary" in data:
            merged[data["label"]] = data
        else:
            raise ValueError(f"Unrecognized benchmark JSON schema in {raw}")
    return merged


# ---------------------------------------------------------------------------
# Pure-CPU Self-Test (Mock OpenAI SSE server + Synthetic Page Audit, 0 GPU)
# ---------------------------------------------------------------------------


def _make_mock_handler(ttft_delay_s: float, token_delay_s: float, n_tokens: int, use_timings_only: bool = False):
    class MockOpenAIHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/v1/models":
                body = json.dumps({"object": "list", "data": [{"id": "datalab-to/chandra-ocr-2"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/v1/chat/completions":
                self.send_response(404)
                self.end_headers()
                return
            clen = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(clen)
            req = json.loads(raw.decode("utf-8"))
            msgs = req.get("messages") or []
            if not msgs:
                self.send_response(400)
                self.end_headers()
                return
            content = msgs[0].get("content") or []
            has_img = any(
                isinstance(c, dict)
                and c.get("type") == "image_url"
                and str((c.get("image_url") or {}).get("url", "")).startswith("data:image/")
                for c in content
            )
            if not has_img:
                self.send_response(400)
                self.end_headers()
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            time.sleep(ttft_delay_s)
            for i in range(n_tokens):
                if i > 0 and token_delay_s > 0:
                    time.sleep(token_delay_s)
                chunk = {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"content": f"tok{i} "}, "finish_reason": None}],
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                self.wfile.flush()

            final_ev: dict[str, Any] = {
                "id": "chatcmpl-mock",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            if use_timings_only:
                final_ev["timings"] = {
                    "predicted_n": n_tokens,
                    "predicted_ms": max(1.0, (n_tokens - 1) * token_delay_s * 1000.0),
                }
            else:
                final_ev["usage"] = {
                    "prompt_tokens": 384,
                    "completion_tokens": n_tokens,
                    "total_tokens": 384 + n_tokens,
                }
            self.wfile.write(f"data: {json.dumps(final_ev)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return MockOpenAIHandler


def run_self_test() -> int:
    t_start = time.perf_counter()

    # 1. Verify all 5 deterministic synthetic OCR pages
    pages_a = load_pages([], SYNTHETIC_DOMAINS)
    pages_b = load_pages([], SYNTHETIC_DOMAINS)
    assert len(pages_a) == 5, f"expected 5 pages, got {len(pages_a)}"
    for pa, pb in zip(pages_a, pages_b):
        assert pa["bytes"].startswith(b"\x89PNG\r\n\x1a\n"), f"invalid PNG header for {pa['name']}"
        assert pa["sha256"] == pb["sha256"], f"non-deterministic PNG for {pa['name']}"
        assert len(pa["bytes"]) > 1000, f"unexpectedly tiny PNG for {pa['name']}"

    # 2. Spin up two localhost mock OpenAI SSE servers (Stock BF16 vs W8A16 + MMFlash)
    srv_base = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), _make_mock_handler(ttft_delay_s=0.015, token_delay_s=0.004, n_tokens=16, use_timings_only=False)
    )
    srv_fast = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), _make_mock_handler(ttft_delay_s=0.010, token_delay_s=0.001, n_tokens=16, use_timings_only=True)
    )
    t_base = threading.Thread(target=srv_base.serve_forever, daemon=True)
    t_fast = threading.Thread(target=srv_fast.serve_forever, daemon=True)
    t_base.start()
    t_fast.start()

    try:
        url_base = f"http://127.0.0.1:{srv_base.server_address[1]}/v1"
        url_fast = f"http://127.0.0.1:{srv_fast.server_address[1]}/v1"

        res_base = benchmark_endpoint(
            label="Stock BF16",
            base_url=url_base,
            pages=pages_a,
            warmup=1,
            runs=3,
            max_tokens=64,
            quiet=True,
        )
        res_fast = benchmark_endpoint(
            label="W8A16 + MMFlash",
            base_url=url_fast,
            pages=pages_a,
            warmup=1,
            runs=3,
            max_tokens=64,
            quiet=True,
        )

        assert res_base["model"] == "datalab-to/chandra-ocr-2"
        assert res_base["summary"]["pages"] == 5
        assert res_base["summary"]["total_timed_requests"] == 15
        assert res_base["summary"]["mean_output_tokens"] == 16.0
        assert res_base["summary"]["mean_ttft_s"] >= 0.010
        assert res_base["summary"]["mean_decode_tps"] > 0.0
        assert res_base["per_page"][0]["runs"][0]["token_source"] == "usage.completion_tokens"
        assert res_fast["per_page"][0]["runs"][0]["token_source"] == "timings.predicted_n"
        assert res_fast["summary"]["mean_decode_tps"] > res_base["summary"]["mean_decode_tps"] * 1.5

        with tempfile.TemporaryDirectory(prefix="chandra2_bench_selftest_") as td:
            td_p = pathlib.Path(td)
            j1 = td_p / "base.json"
            m1 = td_p / "base.md"
            j2 = td_p / "fast.json"
            m2 = td_p / "fast.md"
            save_outputs({"Stock BF16": res_base}, j1, m1)
            save_outputs({"W8A16 + MMFlash": res_fast}, j2, m2)

            merged = _load_merged_entries([str(j1), str(j2)])
            out_j = td_p / "merged.json"
            out_m = td_p / "merged.md"
            payload = save_outputs(merged, out_j, out_m)
            md_txt = out_m.read_text(encoding="utf-8")

            assert len(payload["comparison_table"]) == 4
            for cfg in CANONICAL_CONFIGS:
                assert cfg in md_txt, f"missing canonical row {cfg}"
            row_map = {r["configuration"]: r for r in payload["comparison_table"]}
            assert row_map["Stock BF16"]["wall_speedup_vs_stock_bf16"] == 1.0
            assert row_map["W8A16 + MMFlash"]["wall_speedup_vs_stock_bf16"] > 1.5
            assert row_map["W8A16 Marlin"]["status"] == "pending"
            assert row_map["W8A16 + Native MTP"]["status"] == "pending"

            # Also verify --image loading from disk
            img_path = td_p / "sample.png"
            img_path.write_bytes(pages_a[0]["bytes"])
            loaded_img = load_pages([str(img_path)], SYNTHETIC_DOMAINS)
            assert len(loaded_img) == 1 and loaded_img[0]["sha256"] == pages_a[0]["sha256"]
    finally:
        srv_base.shutdown()
        srv_fast.shutdown()
        srv_base.server_close()
        srv_fast.server_close()

    dt = time.perf_counter() - t_start
    print(
        f"[SELF-TEST PASS] 5/5 synthetic pages deterministic (PIL={HAS_PIL}), "
        f"mock SSE usage+timings streaming verified, merge+Markdown 4-row table OK in {dt:.2f}s"
    )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="1-Click RTX 3090 OCR benchmark for Chandra-OCR-2 OpenAI-compatible endpoints."
    )
    ap.add_argument(
        "--url",
        default="http://127.0.0.1:30000/v1",
        help="OpenAI-compatible base URL (default: http://127.0.0.1:30000/v1)",
    )
    ap.add_argument(
        "--label",
        default="Stock BF16",
        help="Configuration label (e.g. 'Stock BF16', 'W8A16 Marlin', 'W8A16 + MMFlash', 'W8A16 + Native MTP')",
    )
    ap.add_argument(
        "--compare-urls",
        action="append",
        default=[],
        help="Optional repeatable LABEL=URL pairs to benchmark multiple running endpoints in one run",
    )
    ap.add_argument("--model", default=None, help="Model ID override (auto-detected from GET /models if omitted)")
    ap.add_argument(
        "--image",
        action="append",
        default=[],
        help="Path to input image or directory of images (default: generate 5 deterministic synthetic OCR pages)",
    )
    ap.add_argument(
        "--domains",
        default=",".join(SYNTHETIC_DOMAINS),
        help="Comma-separated synthetic OCR domains when --image is omitted",
    )
    ap.add_argument("--save-synthetic-dir", default=None, help="Optional directory to save generated synthetic PNGs")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT, help="OCR instruction prompt")
    ap.add_argument("--warmup", type=int, default=1, help="Warmup requests per page (default: 1)")
    ap.add_argument("--runs", "-n", type=int, default=3, help="Timed requests per page (default: 3)")
    ap.add_argument("--max-tokens", type=int, default=1024, help="Max output tokens per request (default: 1024)")
    ap.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0)")
    ap.add_argument("--seed", type=int, default=42, help="Base deterministic seed (default: 42)")
    ap.add_argument("--timeout", type=float, default=300.0, help="Per-request HTTP timeout in seconds (default: 300)")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"), help="Optional Bearer token")
    ap.add_argument(
        "--allow-insecure-http",
        action="store_true",
        help="Allow sending Bearer Authorization header over non-loopback plain http://",
    )
    ap.add_argument(
        "--merge-json",
        action="append",
        default=[],
        help="Optional prior benchmark JSON file(s) to merge into the 4-config comparison table",
    )
    ap.add_argument("--merge-only", action="store_true", help="Only merge --merge-json files without sending requests")
    ap.add_argument("--out-json", default="chandra2_rtx3090_bench.json", help="Output JSON report path")
    ap.add_argument("--out-md", default="chandra2_rtx3090_bench.md", help="Output Markdown report path")
    ap.add_argument("--self-test", action="store_true", help="Run pure-CPU self-test with mock OpenAI SSE server")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    entries = _load_merged_entries(args.merge_json) if args.merge_json else {}

    if not args.merge_only:
        domains = [d.strip() for d in args.domains.split(",") if d.strip()]
        pages = load_pages(args.image, domains, save_synthetic_dir=args.save_synthetic_dir)

        targets: list[tuple[str, str]] = []
        if args.compare_urls:
            for item in args.compare_urls:
                if "=" not in item:
                    raise ValueError(f"--compare-urls expects LABEL=URL, got: {item}")
                lbl, u = item.split("=", 1)
                targets.append((lbl.strip(), u.strip()))
        else:
            targets.append((args.label, args.url))

        for lbl, u in targets:
            entries[lbl] = benchmark_endpoint(
                label=lbl,
                base_url=u,
                pages=pages,
                model=args.model,
                prompt=args.prompt,
                warmup=args.warmup,
                runs=args.runs,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                seed=args.seed,
                timeout=args.timeout,
                api_key=args.api_key,
                allow_insecure_http=bool(args.allow_insecure_http),
            )

    if not entries:
        raise ValueError("No benchmark results to write (pass --url or --merge-json)")

    out_json = pathlib.Path(args.out_json)
    out_md = pathlib.Path(args.out_md)
    save_outputs(entries, out_json, out_md)

    print("")
    print(out_md.read_text(encoding="utf-8"))
    print(f"[saved] JSON -> {out_json} | Markdown -> {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
