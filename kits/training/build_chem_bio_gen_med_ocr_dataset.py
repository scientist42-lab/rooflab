#!/usr/bin/env python3
"""Life-Science & Clinical Synthetic OCR Dataset Builder (100% PII-Free & Legal OA/PD).

Builds a 4-pillar scientific and medical OCR corpus in discrete directories:
  1. chem/: Exact LaTeX-compiled chemistry pages (balanced equilibria and arrow
     conditions, oxidation states, isotopes, coordination complexes, R/S and E/Z
     stereochemistry, 1H/13C NMR & FT-IR tables, thermochemistry & pKa) plus
     optional polite public probes from US-Gov NIH PubChem / open datasets.
  2. bio_gen/: Exact LaTeX-compiled biology & genetics pages (exact HGVS DNA and
     protein notation, ISCN cytogenetic karyotypes, Clustal-style monospace DNA
     and amino-acid alignments with *:. consensus lines, italic binomial taxonomy,
     bioassay IC50/CFU/survival HR statistics) plus optional real PMC OA CC-BY and
     Internet Archive Biodiversity Heritage Library (BHL) public-domain scans.
  3. med_synth/: 100% synthetic German & English clinical/medical OCR pages (0 real
     patient data, strictly PAT-SYNTH-XXXX placeholders): dense lab panels with
     reference intervals & abnormal arrows, ug vs mg medication schedules, ICD-10-GM
     codes, TNM pathology staging, risk scores, and German Arztbrief abbreviations.
  4. train.jsonl & eval.jsonl: Strictly disjoint 80/20 split (zero shared image
     SHA-256, normalized ground-truth text SHA-256, or exact markdown_latex) plus
     a clean 2x2 visual contact sheet (preview_chem_bio_gen_med.png).

Enforces zero em/en-dashes, zero PII/local-path leaks, zero PNG metadata chunks,
strict single-page verification, and strict finite JSON/JSONL output.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from PIL import Image, ImageChops, ImageDraw, ImageFilter
except Exception as exc:
    raise RuntimeError(
        "Pillow (PIL) is required to run build_chem_bio_gen_med_ocr_dataset.py"
    ) from exc


USER_AGENT = "rooflab-chem-bio-med-ocr/1.0 (+https://github.com/scientist42-lab/rooflab)"
DEFAULT_OUT_DIR = os.environ.get("ORION_CHEM_BIO_MED_OCR_OUT", "./datasets/chem_bio_gen_med_ocr")

_MAX_IMAGE_BYTES = 16 * 1024 * 1024
_MAX_JSON_BYTES = 12 * 1024 * 1024
_MAX_PDF_BYTES = 20 * 1024 * 1024
_DISK_CAP_MIB_DEFAULT = 1150.0  # Stay safely below 1.2 GiB hard cap
_MAX_YEAR_US_PUBLIC_DOMAIN = 1924

_PRIVACY_CHECKS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("HOME_UNIX_PATH", re.compile("/" + r"home/[A-Za-z0-9._-]+")),
    ("HOME_MAC_PATH", re.compile("/" + r"Users/[A-Za-z0-9._-]+")),
    ("ROOT_UNIX_PATH", re.compile("/" + r"root/[A-Za-z0-9._/-]*")),
    ("WINDOWS_USER_PATH", re.compile(r"[A-Za-z]:\\Users\\[A-Za-z0-9._-]+")),
    ("RUN_USER_UID", re.compile("/" + r"run/user/[0-9]+")),
    ("EMAIL_ADDRESS", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("PRIVATE_LAN_IP", re.compile(r"\b(?:192\.168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b")),
    ("TAILSCALE_IP", re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")),
    ("SESSION_UUID", re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")),
    ("FORBIDDEN_DASH", re.compile(r"[\u2014\u2013]")),
)


def _clean_no_dash(text: str) -> str:
    return text.replace("\u2014", "-").replace("\u2013", "-")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalize_text_sha256(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.strip())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _write_jsonl_strict(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            line = json.dumps(dict(row), ensure_ascii=False, allow_nan=False)
            if "\u2014" in line or "\u2013" in line:
                raise ValueError(f"Forbidden em/en-dash in JSONL record for {path}")
            fh.write(line + "\n")


def _dir_bytes_used(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _audit_text_clean(text: str, *, context: str) -> list[str]:
    findings: list[str] = []
    for label, pat in _PRIVACY_CHECKS:
        for m in pat.finditer(text):
            findings.append(f"{context}: [{label}] {m.group(0)!r}")
    return findings


def _audit_png_clean(path: Path) -> list[str]:
    data = path.read_bytes()
    findings: list[str] = []
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return [f"{path.name}: not a valid PNG signature"]
    pos = 8
    while pos + 8 <= len(data):
        length, ctype = struct.unpack(">I4s", data[pos : pos + 8])
        end_pos = pos + 12 + length
        if end_pos > len(data):
            findings.append(f"{path.name}: truncated PNG chunk")
            break
        ctype_s = ctype.decode("ascii", errors="replace")
        if ctype_s in ("tEXt", "iTXt", "eXIf", "zTXt"):
            findings.append(f"{path.name}: forbidden metadata chunk {ctype_s}")
        pos = end_pos
        if ctype_s == "IEND":
            break
    if pos != len(data):
        findings.append(f"{path.name}: trailing PNG bytes after IEND")
    return findings


# ---------------------------------------------------------------------------
# Polite Rate-Limited HTTP Client (urllib stdlib only)
# ---------------------------------------------------------------------------

class _PoliteHttpClient:
    def __init__(self, min_interval_s: float = 0.35, timeout_s: float = 18.0) -> None:
        self._min_interval_s = max(0.1, float(min_interval_s))
        self._timeout_s = float(timeout_s)
        self._lock = threading.Lock()
        self._last_by_host: dict[str, float] = {}

    def _wait_host(self, url: str) -> None:
        host = urllib.parse.urlparse(url).netloc.lower()
        with self._lock:
            now = time.monotonic()
            prev = self._last_by_host.get(host, 0.0)
            wait = self._min_interval_s - (now - prev)
            if wait > 0:
                time.sleep(wait)
            self._last_by_host[host] = time.monotonic()

    def fetch_bytes(self, url: str, *, max_bytes: int = _MAX_IMAGE_BYTES) -> bytes:
        self._wait_host(url)
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "*/*",
            },
        )
        with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
            status = getattr(resp, "status", 200)
            if int(status) >= 400:
                raise RuntimeError(f"HTTP {status} for {url}")
            chunks: list[bytes] = []
            total = 0
            while True:
                buf = resp.read(65536)
                if not buf:
                    break
                total += len(buf)
                if total > max_bytes:
                    raise ValueError(f"Response exceeds max_bytes={max_bytes} for {url}")
                chunks.append(buf)
            return b"".join(chunks)

    def fetch_json(self, url: str) -> Any:
        raw = self.fetch_bytes(url, max_bytes=_MAX_JSON_BYTES)
        return json.loads(raw.decode("utf-8", errors="replace"))


# ---------------------------------------------------------------------------
# Safe LaTeX Text & Markdown Rendering Helpers
# ---------------------------------------------------------------------------

_UNICODE_PLAIN_TO_TEX: dict[str, str] = {
    "\u00b5": r"\textmu{}",
    "\u03bc": r"$\mu$",
    "\u00b0": r"$^\circ$",
    "\u00b1": r"$\pm$",
    "\u2191": r"$\uparrow$",
    "\u2193": r"$\downarrow$",
    "\u2265": r"$\ge$",
    "\u2264": r"$\le$",
    "\u00d7": r"$\times$",
    "\u00b7": r"$\cdot$",
    "\u2192": r"$\rightarrow$",
    "\u21cc": r"$\rightleftharpoons$",
    "\u03b1": r"$\alpha$",
    "\u03b2": r"$\beta$",
    "\u03b3": r"$\gamma$",
    "\u03b4": r"$\delta$",
    "\u0394": r"$\Delta$",
    "\u03bb": r"$\lambda$",
    "\u03bd": r"$\nu$",
    "\u03a9": r"$\Omega$",
    "\u2212": r"-",
    "\u00b2": r"$^2$",
    "\u00b3": r"$^3$",
}

_TEX_SPECIALS: dict[str, str] = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}

_ITALIC_TAG_RE = re.compile(r"\[I\](.*?)\[/I\]")
_CODE_TAG_RE = re.compile(r"\[C\](.*?)\[/C\]")


def _italic(text: str) -> str:
    return f"[I]{text}[/I]"


def _code_span(text: str) -> str:
    return f"[C]{text}[/C]"


def _tex_escape_plain(text: str) -> str:
    cleaned = _clean_no_dash(text)
    out: list[str] = []
    for ch in cleaned:
        if ch in _UNICODE_PLAIN_TO_TEX:
            out.append(_UNICODE_PLAIN_TO_TEX[ch])
        elif ch in _TEX_SPECIALS:
            out.append(_TEX_SPECIALS[ch])
        else:
            out.append(ch)
    return "".join(out)


def _split_math_spans(text: str) -> list[tuple[bool, str]]:
    """Split text into (is_math, segment) pairs preserving $...$ math expressions."""
    parts: list[tuple[bool, str]] = []
    pos = 0
    n = len(text)
    while pos < n:
        start = text.find("$", pos)
        if start == -1:
            parts.append((False, text[pos:]))
            break
        if start > pos:
            parts.append((False, text[pos:start]))
        end = text.find("$", start + 1)
        if end == -1:
            parts.append((False, text[start:]))
            break
        parts.append((True, text[start : end + 1]))
        pos = end + 1
    return parts


def _inline_to_tex(text: str) -> str:
    """Convert inline rich string (supporting $math$, [I]...[/I], [C]...[/C]) to TeX."""
    out: list[str] = []
    for is_math, seg in _split_math_spans(text):
        if is_math:
            out.append(seg)
            continue
        # Handle [I]...[/I] and [C]...[/C] inside plain spans
        tokens = re.split(r"(\[[IC]\].*?\[/[IC]\])", seg)
        for tok in tokens:
            if not tok:
                continue
            m_it = _ITALIC_TAG_RE.fullmatch(tok)
            if m_it:
                out.append(r"\textit{" + _tex_escape_plain(m_it.group(1)) + "}")
                continue
            m_cd = _CODE_TAG_RE.fullmatch(tok)
            if m_cd:
                out.append(r"\texttt{" + _tex_escape_plain(m_cd.group(1)) + "}")
                continue
            out.append(_tex_escape_plain(tok))
    return "".join(out)


def _inline_to_md(text: str) -> str:
    """Convert inline rich string ([I]...[/I] -> *...*, [C]...[/C] -> `...`) to Markdown."""
    res = _ITALIC_TAG_RE.sub(r"*\1*", text)
    res = _CODE_TAG_RE.sub(r"`\1`", res)
    return _clean_no_dash(res)


# ---------------------------------------------------------------------------
# Unified Structured Document -> Exact Paired TeX + Markdown+LaTeX Renderer
# ---------------------------------------------------------------------------

def _render_table_tex(headers: Sequence[str], rows: Sequence[Sequence[str]], *, col_spec: str | None = None) -> str:
    ncols = len(headers)
    spec = col_spec or ("l" + "l" * (ncols - 1))
    lines = [
        r"\begin{center}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.5pt}",
        rf"\begin{{tabular}}{{{spec}}}",
        r"\toprule",
        " & ".join(r"\textbf{" + _inline_to_tex(h) + "}" for h in headers) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(_inline_to_tex(c) for c in row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{center}"])
    return "\n".join(lines)


def _render_table_md(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    def _cell(val: str) -> str:
        return _inline_to_md(val).replace("|", r"\|")

    hdr_line = "| " + " | ".join(_cell(h) for h in headers) + " |"
    sep_line = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return "\n".join([hdr_line, sep_line, *body])


def _assemble_document(spec: Mapping[str, Any]) -> tuple[str, str]:
    """Build exact paired (tex_source, markdown_latex) from a structured page spec."""
    doc_style = str(spec.get("doc_style", "journal"))
    header_kicker = str(spec.get("kicker", ""))
    title = str(spec["title"])
    subtitle = str(spec.get("subtitle", ""))
    meta_lines: Sequence[str] = spec.get("meta_lines", ())
    blocks: Sequence[Mapping[str, Any]] = spec.get("blocks", ())
    footer_note = str(spec.get("footer", ""))

    # --- Markdown+LaTeX ground truth ---
    md_parts: list[str] = []
    if header_kicker:
        md_parts.append(_inline_to_md(header_kicker))
    md_parts.append(f"# {_inline_to_md(title)}")
    if subtitle:
        md_parts.append(_inline_to_md(subtitle))
    if meta_lines:
        md_parts.append("\n".join(f"- {_inline_to_md(m)}" for m in meta_lines))

    # --- LaTeX document ---
    font_cmd = r"\rmfamily" if doc_style == "journal" else r"\sffamily"
    tex_parts: list[str] = [
        r"\documentclass[10pt,a4paper]{article}",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{lmodern}",
        r"\usepackage{amsmath,mathtools,amssymb,booktabs,geometry,array,textcomp,xcolor}",
        r"\geometry{a4paper,top=15mm,bottom=15mm,left=16mm,right=16mm}",
        r"\pagestyle{empty}",
        r"\setlength{\parindent}{0pt}",
        r"\setlength{\parskip}{4pt}",
        r"\begin{document}",
        font_cmd,
    ]

    if doc_style == "clinical":
        if header_kicker:
            tex_parts.append(r"{\scriptsize\bfseries " + _inline_to_tex(header_kicker) + r"}\par")
        tex_parts.append(r"{\large\bfseries " + _inline_to_tex(title) + r"}\par")
        if subtitle:
            tex_parts.append(r"{\small " + _inline_to_tex(subtitle) + r"}\par")
        tex_parts.append(r"\vspace{2pt}\hrule\vspace{4pt}")
    else:
        if header_kicker:
            tex_parts.append(r"{\footnotesize\scshape " + _inline_to_tex(header_kicker) + r"}\par")
        tex_parts.append(r"{\large\bfseries " + _inline_to_tex(title) + r"}\par")
        if subtitle:
            tex_parts.append(r"{\small\itshape " + _inline_to_tex(subtitle) + r"}\par")
        tex_parts.append(r"\vspace{2pt}\hrule\vspace{4pt}")

    if meta_lines:
        tex_parts.append(r"\begin{small}")
        for mline in meta_lines:
            tex_parts.append(_inline_to_tex(mline) + r" \\")
        tex_parts.append(r"\end{small}\par\vspace{2pt}")

    for blk in blocks:
        btype = str(blk["type"])
        if btype == "section":
            heading = str(blk["heading"])
            md_parts.append(f"## {_inline_to_md(heading)}")
            tex_parts.append(r"\vspace{3pt}{\normalsize\bfseries " + _inline_to_tex(heading) + r"}\par")
        elif btype == "paragraph":
            text = str(blk["text"])
            md_parts.append(_inline_to_md(text))
            tex_parts.append(r"{\small " + _inline_to_tex(text) + r"}\par")
        elif btype == "equation":
            eq_tex = str(blk["latex"]).strip()
            eq_tag = str(blk.get("tag", "")).strip()
            if eq_tag:
                md_parts.append(f"$$\n{eq_tex} \\tag{{{eq_tag}}}\n$$")
                tex_parts.append(r"\begin{equation*}" + "\n" + eq_tex + rf" \tag{{{eq_tag}}}" + "\n" + r"\end{equation*}")
            else:
                md_parts.append(f"$$\n{eq_tex}\n$$")
                tex_parts.append(r"\begin{equation*}" + "\n" + eq_tex + "\n" + r"\end{equation*}")
        elif btype == "table":
            headers = blk["headers"]
            rows = blk["rows"]
            col_spec = blk.get("col_spec")
            caption = str(blk.get("caption", "")).strip()
            if caption:
                md_parts.append(f"**{_inline_to_md(caption)}**")
                tex_parts.append(r"{\footnotesize\bfseries " + _inline_to_tex(caption) + r"}\par\vspace{-2pt}")
            md_parts.append(_render_table_md(headers, rows))
            tex_parts.append(_render_table_tex(headers, rows, col_spec=col_spec))
        elif btype == "verbatim":
            lines = blk["lines"]
            raw_block = "\n".join(_clean_no_dash(ln) for ln in lines)
            md_parts.append("```text\n" + raw_block + "\n```")
            tex_parts.append(
                r"\par\vspace{2pt}\noindent\rule{\linewidth}{0.4pt}\par\vspace{-4pt}{\scriptsize"
                + "\n"
                + r"\begin{verbatim}"
                + "\n"
                + raw_block
                + "\n"
                + r"\end{verbatim}"
                + "\n"
                + r"}\vspace{-6pt}\noindent\rule{\linewidth}{0.4pt}\par\vspace{4pt}"
            )
        elif btype == "bullets":
            items = blk["items"]
            md_parts.append("\n".join(f"- {_inline_to_md(it)}" for it in items))
            tex_parts.append(r"\begin{small}\begin{itemize}\setlength{\itemsep}{1pt}\setlength{\parskip}{0pt}")
            for it in items:
                tex_parts.append(r"\item " + _inline_to_tex(it))
            tex_parts.append(r"\end{itemize}\end{small}")
        else:
            raise ValueError(f"Unknown block type: {btype}")

    if footer_note:
        md_parts.append(_inline_to_md(footer_note))
        tex_parts.append(r"\vfill\hrule\vspace{2pt}{\scriptsize " + _inline_to_tex(footer_note) + r"}")

    tex_parts.append(r"\end{document}")

    tex_src = _clean_no_dash("\n".join(tex_parts))
    md_gt = _clean_no_dash("\n\n".join(p for p in md_parts if p.strip()))
    return tex_src, md_gt


# ---------------------------------------------------------------------------
# Pillar 1: Chemistry Page Builders (chem/)
# ---------------------------------------------------------------------------

_CHEM_REACTIONS: tuple[dict[str, Any], ...] = (
    {
        "title_en": "Catalytic Hydrogenation & Isotope-Labeled Esterification",
        "title_de": "Katalytische Hydrierung & Isotopenmarkierte Veresterung",
        "eq1": r"\text{R}-\text{CH}=\text{CH}_2 + \text{H}_2 \xrightarrow[\Delta,\, 180^\circ\text{C},\; 20\,\text{bar}]{\text{Pd/C}\,(5\,\text{mol\%}),\;\text{EtOH}} \text{R}-\text{CH}_2-\text{CH}_3",
        "eq2": r"^{14}_{6}\text{CH}_3\text{CO}_2\text{H} + \text{C}_2\text{H}_5{}^{18}_{8}\text{OH} \xrightleftharpoons[\text{H}_2\text{O}]{\text{H}_2\text{SO}_4\,(\text{kat.}),\; 80^\circ\text{C}} {}^{14}_{6}\text{CH}_3\text{CO}_2{}^{18}_{8}\text{C}_2\text{H}_5 + \text{H}_2\text{O}",
        "substrates": ["(E)-2-Pentenoic acid", "(2R,3S)-3-Hydroxybutyrate", "(Z)-Stilbene", "(S)-Citronellol", "(2R,3S)-Dimethyltartrate"],
        "notes_en": "Isotopic tracing with $^{14}_{6}\\text{C}$ and $^{18}_{8}\\text{O}$ confirms acyl-oxygen bond retention during $\\text{H}_2\\text{SO}_4$-catalyzed esterification, while hydrogenation over $\\text{Pd/C}$ ($180^\\circ\\text{C}$) avoids hydrogenolysis of the labeled carboxyl group.",
        "notes_de": "Die Isotopenmarkierung mit $^{14}_{6}\\text{C}$ und $^{18}_{8}\\text{O}$ belegt den Erhalt der Acyl-Sauerstoff-Bindung im sauren Gleichgewicht, waehrend die Hydrierung an $\\text{Pd/C}$ bei $180^\\circ\\text{C}$ stereoselektiv ohne Decarboxylierung verlaeuft.",
        "cat_rows": [
            ("Pd/C (5 mol%)", "EtOH", "$180^\\circ\\text{C}$", "94%", "96% ee $(2R,3S)$"),
            ("PtO$_2$ (2 mol%)", "MeOH", "$65^\\circ\\text{C}$", "91%", "92% ee $(2R,3S)$"),
            ("Ru-BINAP (1 mol%)", "THF", "$80^\\circ\\text{C}$", "89%", "98% ee $(E)\\to(2R)$"),
            ("Raney-Ni", "i-PrOH", "$120^\\circ\\text{C}$", "84%", "78% de $(Z)$"),
        ],
    },
    {
        "title_en": "Asymmetric Reductive Amination & Carbonyl Reduction",
        "title_de": "Asymmetrische Reduktive Aminierung & Carbonylreduktion",
        "eq1": r"(E)-\text{Ph}-\text{CH}=\text{N}-\text{Bn} + \text{H}_2 \xrightarrow[\text{THF},\; 60^\circ\text{C}]{\text{Ir}^{\text{I}}\text{-Phos}\,(1\,\text{mol\%})} (1S)-\text{Ph}-\text{CH}(\text{NHBn})\text{H}",
        "eq2": r"^{13}_{6}\text{CH}_3\text{CO}\text{CH}_2\text{CO}_2\text{Et} \xrightarrow[\text{MeOH},\; 0^\circ\text{C}]{\text{NaBH}_4,\;\text{Ce}^{\text{III}}\text{Cl}_3} (3R)-^{13}_{6}\text{CH}_3\text{CH(OH)}\text{CH}_2\text{CO}_2\text{Et}",
        "substrates": ["(2R,3S)-beta-Hydroxyester", "(E)-beta-Nitrostyrene", "(Z)-alpha-Acetamidocinnamate", "(1S,2R)-Aminoindanol"],
        "notes_en": "Luche reduction employing $\\text{Ce}^{\\text{III}}$ suppresses $1,4$-conjugate addition and affords clean $1,2$-hydride delivery onto the $^{13}_{6}\\text{C}$-enriched carbonyl center.",
        "notes_de": "Die Luche-Reduktion mit $\\text{Ce}^{\\text{III}}$ unterdrueckt die $1,4$-Addition und liefert hochselektiv den $(3R)$-Alkohol am $^{13}_{6}\\text{C}$-markierten Carbonylkohlenstoff.",
        "cat_rows": [
            ("NaBH$_4$ / Ce$^{III}$Cl$_3$", "MeOH", "$0^\\circ\\text{C}$", "96%", "95:5 dr"),
            ("LiAlH$_4$ (1.2 eq)", "THF", "$-78^\\circ\\text{C}$", "92%", "98% ee $(R)$"),
            ("H$_2$, Pd/C", "EtOAc", "$180^\\circ\\text{C}$", "88%", "89% yield"),
            ("DIBAL-H (1.05 eq)", "CH$_2$Cl$_2$", "$-78^\\circ\\text{C}$", "90%", "94% Chemoselect."),
        ],
    },
    {
        "title_en": "Redox Catalysis with High-Valent Transition Metals",
        "title_de": "Redoxkatalyse mit Hochvalenten Uebergangsmetallen",
        "eq1": r"5\,\text{Fe}^{\text{II}} + \text{Mn}^{\text{VII}}\text{O}_4^- + 8\,\text{H}^+ \rightleftharpoons 5\,\text{Fe}^{\text{III}} + \text{Mn}^{\text{II}} + 4\,\text{H}_2\text{O}",
        "eq2": r"\text{R}-\text{CH}_2\text{OH} \xrightarrow[\text{MeCN},\; \Delta,\, 180^\circ\text{C}]{\text{Cr}^{\text{VI}}\text{O}_3 / \text{H}^+} \text{R}-\text{CO}_2\text{H} + \text{Cr}^{\text{III}}",
        "substrates": ["(2R,3S)-Butane-2,3-diol", "(E)-Cinnamyl alcohol", "(2S)-2-Methylpentanal", "(Z)-Hex-3-en-1-ol"],
        "notes_en": "Potentiometric titration of $\\text{Fe}^{\\text{II}}$ against $\\text{Mn}^{\\text{VII}}\\text{O}_4^-$ exhibits an equivalence jump near $E^\\circ = +1{,}51\\,\\text{V}$ vs. SHE at $pH < 1$.",
        "notes_de": "Die potentiometrische Titration von $\\text{Fe}^{\\text{II}}$ mit $\\text{Mn}^{\\text{VII}}\\text{O}_4^-$ zeigt bei $pH < 1$ einen scharfen Potentialsprung um $E^\\circ = +1{,}51\\,\\text{V}$ gegen SHE.",
        "cat_rows": [
            ("Mn$^{VII}$O$_4^-$ / H$^+$", "H$_2$O", "$25^\\circ\\text{C}$", "99%", "$E^\\circ = +1{,}51\\,\\text{V}$"),
            ("Cr$^{VI}$O$_3$ / Py", "CH$_2$Cl$_2$", "$20^\\circ\\text{C}$", "93%", "$E^\\circ = +1{,}33\\,\\text{V}$"),
            ("TEMPO / NaOCl", "H$_2$O/DCM", "$5^\\circ\\text{C}$", "95%", "97% ee retained"),
            ("Pd/C, O$_2$", "H$_2$O", "$180^\\circ\\text{C}$", "87%", "TON = 420"),
        ],
    },
    {
        "title_en": "Palladium-Catalyzed Cross-Coupling & Ligand Exchange",
        "title_de": "Palladium-katalysierte Kreuzkupplung & Ligandenaustausch",
        "eq1": r"\text{Ar}-\text{Br} + \text{R}-\text{B(OH)}_2 \xrightarrow[\text{K}_2\text{CO}_3,\; \text{H}_2\text{O/THF}]{\text{Pd}^{0}(\text{PPh}_3)_4,\; 85^\circ\text{C}} \text{Ar}-\text{R} \quad (\Delta H^\circ = -142\,\text{kJ/mol})",
        "eq2": r"[\text{Co}(\text{NH}_3)_5\text{Cl}]^{2+} + \text{H}_2\text{O} \xrightleftharpoons[k_{-1}]{k_1,\,\text{H}^+} [\text{Co}(\text{NH}_3)_5(\text{H}_2\text{O})]^{3+} + \text{Cl}^-",
        "substrates": ["(E)-2-Styrylboronic acid", "(2R,3S)-Oxirane derivative", "(Z)-Vinyl iodide", "4-(13C-Methyl)bromobenzene"],
        "notes_en": "Oxidative addition to $\\text{Pd}^{0}$ forms a planar $\\text{Pd}^{\\text{II}}$ intermediate with strict retention of $(E)$/$(Z)$ alkene stereochemistry.",
        "notes_de": "Die oxidative Addition an $\\text{Pd}^{0}$ fuehrt zu einem quadratisch-planaren $\\text{Pd}^{\\text{II}}$-Intermediat unter vollstaendigem Erhalt der $(E)$/$(Z)$-Konfiguration.",
        "cat_rows": [
            ("Pd(PPh$_3$)$_4$", "THF/H$_2$O", "$85^\\circ\\text{C}$", "92%", "$(E)/(Z) > 99:1$"),
            ("Pd$_2$(dba)$_3$ / SPhos", "Dioxane", "$100^\\circ\\text{C}$", "95%", "98% ee $(R)$"),
            ("Pd/C (heterog.)", "EtOH/H$_2$O", "$180^\\circ\\text{C}$", "89%", "Pd leach $< 2\\,\\text{ppm}$"),
            ("NiCl$_2$(dppf)", "DME", "$90^\\circ\\text{C}$", "83%", "94:6 E:Z"),
        ],
    },
)

_CHEM_COMPLEXES: tuple[dict[str, str], ...] = (
    {"formula": r"$[\text{Co}(\text{NH}_3)_6]\text{Cl}_3$", "ox": r"$\text{Co}^{\text{III}}$ ($d^6$, LS)", "geom": "Octahedral ($O_h$)", "delta_o": "22870", "mu": "0.00", "e0": "+0.10", "dg": "-9.6"},
    {"formula": r"$\text{K}_4[\text{Fe}(\text{CN})_6]$", "ox": r"$\text{Fe}^{\text{II}}$ ($d^6$, LS)", "geom": "Octahedral ($O_h$)", "delta_o": "33000", "mu": "0.00", "e0": "+0.36", "dg": "-34.7"},
    {"formula": r"$\text{K}_3[\text{Fe}(\text{CN})_6]$", "ox": r"$\text{Fe}^{\text{III}}$ ($d^5$, LS)", "geom": "Octahedral ($O_h$)", "delta_o": "35000", "mu": "2.25", "e0": "+0.77", "dg": "-74.3"},
    {"formula": r"$[\text{Fe}(\text{H}_2\text{O})_6]\text{SO}_4$", "ox": r"$\text{Fe}^{\text{II}}$ ($d^6$, HS)", "geom": "Octahedral ($O_h$)", "delta_o": "10400", "mu": "5.10", "e0": "-0.44", "dg": "+84.9"},
    {"formula": r"$cis-[\text{Pt}(\text{NH}_3)_2\text{Cl}_2]$", "ox": r"$\text{Pt}^{\text{II}}$ ($d^8$, LS)", "geom": "Sq. planar ($D_{4h}$)", "delta_o": "28400", "mu": "0.00", "e0": "+0.73", "dg": "-140.9"},
    {"formula": r"$[\text{Cr}(\text{en})_2\text{Cl}_2]\text{Cl}$", "ox": r"$\text{Cr}^{\text{III}}$ ($d^3$)", "geom": "Octahedral ($C_{2v}$)", "delta_o": "21900", "mu": "3.87", "e0": "-0.41", "dg": "+39.6"},
    {"formula": r"$[\text{Cu}(\text{H}_2\text{O})_6]^{2+}$", "ox": r"$\text{Cu}^{\text{II}}$ ($d^9$)", "geom": "Jahn-Teller ($D_{4h}$)", "delta_o": "12600", "mu": "1.92", "e0": "+0.34", "dg": "-65.6"},
    {"formula": r"$[\text{Mn}(\text{H}_2\text{O})_6]^{2+}$", "ox": r"$\text{Mn}^{\text{II}}$ ($d^5$, HS)", "geom": "Octahedral ($O_h$)", "delta_o": "7800", "mu": "5.92", "e0": "+1.51", "dg": "-145.7"},
    {"formula": r"$[\text{Ni}(\text{CN})_4]^{2-}$", "ox": r"$\text{Ni}^{\text{II}}$ ($d^8$, LS)", "geom": "Sq. planar ($D_{4h}$)", "delta_o": "31200", "mu": "0.00", "e0": "-0.26", "dg": "+50.2"},
    {"formula": r"$[\text{Ru}(\text{bpy})_3]\text{Cl}_2$", "ox": r"$\text{Ru}^{\text{II}}$ ($d^6$, LS)", "geom": "Octahedral ($D_3$)", "delta_o": "22100", "mu": "0.00", "e0": "+1.26", "dg": "-121.6"},
)

_CHEM_SPECTRA: tuple[dict[str, Any], ...] = (
    {
        "compound": "(2R,3S)-2-Amino-3-hydroxybutanoic acid (L-allo-Threonine-13C)",
        "formula": r"$^{13}_{6}\text{C}\text{C}_3\text{H}_9\text{NO}_3$",
        "solvent": r"$\text{D}_2\text{O}$ (500 MHz)",
        "opt_rot": r"$[\alpha]_D^{20} = +10{,}4^\circ$ ($c=2{,}0$, $\text{H}_2\text{O}$)",
        "pka": r"$pK_{a1} = 2{,}11$, $pK_{a2} = 9{,}10$",
        "ir": r"$\tilde{\nu}_{\max} = 3385\,(\text{O-H/N-H}),\; 1624\,(\text{COO}^-),\; 1104\,(\text{C-O})\,\text{cm}^{-1}$",
        "shifts": [
            ("C-1 (CO$_2^-$)", "173.4", "-", "-", "-", "Quarternary carbonyl"),
            ("C-2 (CH-NH$_3^+$)", "60.8", "3.84", "d", "$^3J_{\\text{HH}} = 4.2$ (1H)", "Chiral $(2R)$"),
            ("C-3 (CH-OH)", "66.5", "4.31", "dq", "$^3J_{\\text{HH}} = 4.2,\\; 6.4$ (1H)", "Chiral $(3S)$"),
            ("C-4 ($^{13}$CH$_3$)", "18.9", "1.21", "dd", "$^1J_{\\text{CH}} = 126.5,\\; 6.4$ (3H)", "Isotope $^{13}$C label"),
        ],
    },
    {
        "compound": "(E)-3-(4-Methoxyphenyl)prop-2-enoic acid (trans-p-Methoxycinnamic acid)",
        "formula": r"$\text{C}_{10}\text{H}_{10}\text{O}_3$",
        "solvent": r"$\text{DMSO}-d_6$ (400 MHz)",
        "opt_rot": r"Achiral $(E)$-alkene, $R_f = 0{,}42$ (EtOAc/Hex 1:2)",
        "pka": r"$pK_a = 4{,}54$ ($25^\circ\text{C}$, $\text{H}_2\text{O}$)",
        "ir": r"$\tilde{\nu}_{\max} = 2940\,(\text{O-H}),\; 1682\,(\text{C=O}),\; 1626\,(\text{C=C}),\; 982\,(\text{trans C-H})\,\text{cm}^{-1}$",
        "shifts": [
            ("C-1 (CO$_2$H)", "168.1", "12.24", "br s", "- (1H)", "Acid OH proton"),
            ("C-2 (=CH-CO)", "116.4", "6.38", "d", "$^3J_{\\text{HH}} = 15.9$ (1H)", "$(E)$-alkene alpha"),
            ("C-3 (Ar-CH=)", "144.2", "7.55", "d", "$^3J_{\\text{HH}} = 15.9$ (1H)", "$(E)$-alkene beta"),
            ("Ar-C2/C6", "130.1", "7.64", "d", "$^3J_{\\text{HH}} = 8.8$ (2H)", "Ortho-to-alkene"),
            ("OCH$_3$", "55.4", "3.80", "s", "- (3H)", "Aryl methoxy"),
        ],
    },
    {
        "compound": "(2R,3S)-Dimethyl 2,3-dihydroxysuccinate (meso-Tartrate-18O)",
        "formula": r"$\text{C}_6\text{H}_{10}{}^{18}_{8}\text{O}_2\text{O}_4$",
        "solvent": r"$\text{CDCl}_3$ (400 MHz)",
        "opt_rot": r"$[\alpha]_D^{20} = 0{,}0^\circ$ (meso $(2R,3S)$)",
        "pka": r"$pK_{a,\text{OH}} = 12{,}4$ (est.)",
        "ir": r"$\tilde{\nu}_{\max} = 3465\,(\text{O-H}),\; 1742\,(\text{C=O}),\; 1218\,(\text{C-}^{18}\text{O})\,\text{cm}^{-1}$",
        "shifts": [
            ("C-1/C-4 (C=O)", "172.0", "-", "-", "-", "Ester carbonyl"),
            ("C-2/C-3 (CH-OH)", "72.4", "4.56", "d", "$^3J_{\\text{HH}} = 6.2$ (2H)", "Symm. $(2R,3S)$"),
            ("OH (3,4)", "-", "3.14", "d", "$^3J_{\\text{HH}} = 6.2$ (2H)", "D$_2$O exchangeable"),
            ("OCH$_3$", "53.1", "3.83", "s", "- (6H)", "Methyl ester"),
        ],
    },
    {
        "compound": "(1S,2R)-2-Amino-1,2-diphenylethanol (15N-labeled)",
        "formula": r"$\text{C}_{14}\text{H}_{15}{}^{15}_{7}\text{NO}$",
        "solvent": r"$\text{CD}_3\text{OD}$ (500 MHz)",
        "opt_rot": r"$[\alpha]_D^{25} = -91{,}2^\circ$ ($c=1{,}0$, $\text{EtOH}$)",
        "pka": r"$pK_{a,\text{BH}^+} = 8{,}72$",
        "ir": r"$\tilde{\nu}_{\max} = 3350, 3290\,(\text{NH}_2),\; 3062\,(\text{Ar C-H}),\; 1054\,(\text{C-O})\,\text{cm}^{-1}$",
        "shifts": [
            ("C-1 (CH-OH)", "77.6", "4.74", "d", "$^3J_{\\text{HH}} = 5.4$ (1H)", "Benzylic $(1S)$"),
            ("C-2 (CH-$^{15}$NH$_2$)", "61.8", "4.09", "dd", "$^3J_{\\text{HH}} = 5.4,\\; ^2J_{\\text{NH}} = 2.1$ (1H)", "Chiral $(2R)$"),
            ("Ar-CH", "127.1-128.4", "7.19-7.34", "m", "- (10H)", "Two phenyl rings"),
        ],
    },
)

_CHEM_THERMO_SPECIES: tuple[dict[str, str], ...] = (
    {"name": "Acetic acid (aq)", "formula": r"$\text{CH}_3\text{CO}_2\text{H}$", "dh": "-485.8", "ds": "178.7", "pka": "4.76", "e0": "-"},
    {"name": "Formic acid (aq)", "formula": r"$\text{HCO}_2\text{H}$", "dh": "-425.4", "ds": "163.0", "pka": "3.75", "e0": "-0.20"},
    {"name": "Oxalic acid (aq)", "formula": r"$\text{H}_2\text{C}_2\text{O}_4$", "dh": "-825.1", "ds": "45.6", "pka": "1.25 / 4.27", "e0": "-0.49"},
    {"name": "Ammonium ion (aq)", "formula": r"$\text{NH}_4^+$", "dh": "-132.5", "ds": "113.4", "pka": "9.25", "e0": "+0.27"},
    {"name": "Phosphoric acid (aq)", "formula": r"$\text{H}_3\text{PO}_4$", "dh": "-1288.3", "ds": "158.2", "pka": "2.15 / 7.20", "e0": "-0.28"},
    {"name": "Permanganate (aq)", "formula": r"$\text{Mn}^{\text{VII}}\text{O}_4^-$", "dh": "-541.4", "ds": "191.2", "pka": "-", "e0": "+1.51"},
    {"name": "Dichromate (aq)", "formula": r"$\text{Cr}^{\text{VI}}_2\text{O}_7^{2-}$", "dh": "-1490.3", "ds": "261.9", "pka": "-", "e0": "+1.33"},
    {"name": "Iron(III) ion (aq)", "formula": r"$\text{Fe}^{\text{III}}(\text{aq})$", "dh": "-48.5", "ds": "-315.9", "pka": "2.19", "e0": "+0.77"},
    {"name": "Peroxide (aq)", "formula": r"$\text{H}_2\text{O}_2$", "dh": "-191.2", "ds": "143.9", "pka": "11.65", "e0": "+1.78"},
    {"name": "Deuterium oxide (l)", "formula": r"$^{2}_{1}\text{H}_2\text{O}$", "dh": "-294.6", "ds": "75.9", "pka": "7.48 ($pD/2$)", "e0": "-0.04"},
)


def _generate_chem_page_spec(idx: int, rng: random.Random) -> dict[str, Any]:
    tmpl = idx % 5
    lang = "de" if (idx % 2 == 1) else "en"
    rxn = _CHEM_REACTIONS[idx % len(_CHEM_REACTIONS)]
    temp_k = 298 + (idx % 9) * 15
    sub_pick = rxn["substrates"][idx % len(rxn["substrates"])]

    if tmpl == 0:
        title = rxn["title_de"] if lang == "de" else rxn["title_en"]
        kicker = (
            f"ORGANISCHE & ANALYTISCHE CHEMIE | PROTOKOLL CH-{101 + idx}"
            if lang == "de"
            else f"ORGANIC & CATALYTIC CHEMISTRY | RECORD CH-{101 + idx}"
        )
        intro = (
            f"Untersuchung des Substrats {sub_pick} unter Einsatz katalytischer Hydrierung "
            f"und isotopenmarkierter Reagenzien ($^{{14}}_{{6}}\\text{{C}}$, $^{{18}}_{{8}}\\text{{O}}$) bei $T = {temp_k}\\,\\text{{K}}$."
            if lang == "de"
            else f"Kinetic and stereochemical study of {sub_pick} using catalytic hydrogenation "
            f"and heavy-isotope tracing ($^{{14}}_{{6}}\\text{{C}}$, $^{{18}}_{{8}}\\text{{O}}$) at $T = {temp_k}\\,\\text{{K}}$."
        )
        notes = rxn["notes_de"] if lang == "de" else rxn["notes_en"]
        rows = list(rxn["cat_rows"])
        rng.shuffle(rows)
        return {
            "pillar": "chem",
            "template_id": "chem_rxn_equilibria",
            "lang": lang,
            "doc_style": "journal",
            "kicker": kicker,
            "title": title,
            "subtitle": f"Ref. Code CHEM-SYN-{idx + 1:03d} | T = {temp_k} K",
            "blocks": [
                {"type": "paragraph", "text": intro},
                {"type": "equation", "latex": rxn["eq1"], "tag": f"{idx + 1}.1"},
                {"type": "equation", "latex": rxn["eq2"], "tag": f"{idx + 1}.2"},
                {"type": "paragraph", "text": notes},
                {
                    "type": "table",
                    "caption": "Katalysator-Screening und Selektivitaet" if lang == "de" else "Catalyst Screening and Selectivity",
                    "headers": ["Catalyst / Reagent", "Solvent", "Temp.", "Yield", "Selectivity / Metric"],
                    "rows": rows,
                },
            ],
            "footer": f"Journal of Synthetic Chemical Reference (Corpus Series) | Page {idx + 1}",
        }

    if tmpl == 1:
        picked = rng.sample(_CHEM_COMPLEXES, 5)
        ox_pair = picked[0]["formula"]
        kicker = (
            f"ANORGANISCHE KOORDINATIONSCHEMIE | DATENBLATT IC-{201 + idx}"
            if lang == "de"
            else f"INORGANIC COORDINATION CHEMISTRY | SHEET IC-{201 + idx}"
        )
        title = (
            "Ligandenfeldaufspaltung, Oxidationsstufen & Redoxpotenziale"
            if lang == "de"
            else "Crystal-Field Splitting, Oxidation States & Redox Potentials"
        )
        intro = (
            f"Vergleich der Komplexstabilitaet und magnetischen Momente $\\mu_{{\\text{{eff}}}}$ ausgewaehlter $\\text{{Fe}}^{{\\text{{II}}/\\text{{III}}}}$, "
            f"$\\text{{Co}}^{{\\text{{III}}}}$ und $\\text{{Pt}}^{{\\text{{II}}}}$ Komplexe inklusive {ox_pair} bei $T = {temp_k}\\,\\text{{K}}$."
            if lang == "de"
            else f"Comparison of ligand-field stabilization $\\Delta_o$ and spin-only moments $\\mu_{{\\text{{eff}}}}$ across "
            f"$\\text{{Fe}}^{{\\text{{II}}/\\text{{III}}}}$, $\\text{{Co}}^{{\\text{{III}}}}$, and $\\text{{Pt}}^{{\\text{{II}}}}$ complexes including {ox_pair} at $T = {temp_k}\\,\\text{{K}}$."
        )
        eq_redox = (
            r"[\text{Co}(\text{NH}_3)_6]^{3+} + \text{Fe}^{\text{II}}(\text{CN})_6^{4-} "
            r"\rightleftharpoons [\text{Co}(\text{NH}_3)_6]^{2+} + \text{Fe}^{\text{III}}(\text{CN})_6^{3-}"
        )
        eq_cfse = (
            rf"\Delta G^\circ = -n F E^\circ,\qquad "
            rf"E(T) = E^\circ - \frac{{8.3145 \cdot {temp_k}}}{{96485 \cdot n}} \ln Q"
        )
        rows = [
            [c["formula"], c["ox"], c["geom"], c["delta_o"], c["mu"], c["e0"], c["dg"]]
            for c in picked
        ]
        return {
            "pillar": "chem",
            "template_id": "chem_coord_redox",
            "lang": lang,
            "doc_style": "journal",
            "kicker": kicker,
            "title": title,
            "subtitle": f"Coordination Series M-L-{idx + 1:03d} | SHE Reference 298.15 K",
            "blocks": [
                {"type": "paragraph", "text": intro},
                {"type": "equation", "latex": eq_redox, "tag": f"R{idx + 1}"},
                {"type": "equation", "latex": eq_cfse, "tag": f"E{idx + 1}"},
                {
                    "type": "table",
                    "caption": "Koordinationsgeometrie, Ligandenfeld & Elektrochemie" if lang == "de" else "Coordination Geometry, Crystal Field & Electrochemistry",
                    "headers": ["Complex", "Ox. / $d^n$", "Geometry", r"$\Delta_o$ (cm$^{-1}$)", r"$\mu_{\text{eff}}$ ($\mu_B$)", r"$E^\circ$ (V)", r"$\Delta G^\circ$ (kJ/mol)"],
                    "rows": rows,
                },
            ],
            "footer": f"Inorganic & Bioinorganic Spectroscopy Compendium | Page {idx + 1}",
        }

    if tmpl == 2:
        k_page = idx // 5
        spec = _CHEM_SPECTRA[k_page % len(_CHEM_SPECTRA)]
        delta_shift = round((k_page % 9) * 0.02 - 0.08, 2)
        rows = []
        for pos_lbl, c_ppm, h_ppm, mult, j_val, assign in spec["shifts"]:
            c_adj = c_ppm
            h_adj = h_ppm
            if c_ppm not in ("-", "") and "-" not in c_ppm:
                c_adj = f"{float(c_ppm) + delta_shift:.1f}"
            if h_ppm not in ("-", "") and "-" not in h_ppm:
                h_adj = f"{float(h_ppm) + delta_shift * 0.3:.2f}"
            rows.append([pos_lbl, c_adj, h_adj, mult, j_val, assign])
        kicker = (
            f"SPEKTROSKOPISCHE ANALYTIK (NMR & FT-IR) | PROBE SP-{301 + idx}"
            if lang == "de"
            else f"ANALYTICAL SPECTROSCOPY (NMR & FT-IR) | SAMPLE SP-{301 + idx}"
        )
        return {
            "pillar": "chem",
            "template_id": "chem_nmr_ir_spec",
            "lang": lang,
            "doc_style": "journal",
            "kicker": kicker,
            "title": spec["compound"],
            "subtitle": f"Formula: {spec['formula']} | Solvent: {spec['solvent']}",
            "meta_lines": [
                spec["opt_rot"],
                f"Acid-base constant: {spec['pka']}",
                f"FT-IR bands: {spec['ir']}",
            ],
            "blocks": [
                {
                    "type": "table",
                    "caption": r"$^{1}\text{H}$- und $^{13}\text{C}$-NMR Chemische Verschiebungen ($\delta$ in ppm, $J$ in Hz)"
                    if lang == "de"
                    else r"$^{1}\text{H}$ and $^{13}\text{C}$ NMR Chemical Shifts ($\delta$ in ppm, $J$ in Hz)",
                    "headers": ["Position", r"$\delta_{\text{C}}$ (ppm)", r"$\delta_{\text{H}}$ (ppm)", "Mult.", r"$J$ (Hz) / Int.", "Assignment"],
                    "rows": rows,
                },
                {
                    "type": "equation",
                    "latex": r"\delta = \frac{\nu_{\text{sample}} - \nu_{\text{TMS}}}{\nu_0} \times 10^6\,\text{ppm},\qquad \text{Karplus: } {}^3J_{\text{HH}}(\phi) = A\cos^2\phi + B\cos\phi + C",
                },
            ],
            "footer": f"Spectroscopic Reference Archive (Synthetic NMR/IR Record) | Page {idx + 1}",
        }

    if tmpl == 3:
        picked = rng.sample(_CHEM_THERMO_SPECIES, 6)
        ph_val = round(3.8 + (idx % 7) * 0.45, 2)
        pka_val = 4.76
        ratio_val = round(10 ** (ph_val - pka_val), 3)
        rows = [[s["name"], s["formula"], s["dh"], s["ds"], s["pka"], s["e0"]] for s in picked]
        return {
            "pillar": "chem",
            "template_id": "chem_thermo_acidbase",
            "lang": lang,
            "doc_style": "journal",
            "kicker": f"PHYSIKALISCHE CHEMIE & THERMODYNAMIK | TH-{401 + idx}" if lang == "de" else f"PHYSICAL CHEMISTRY & THERMODYNAMICS | TH-{401 + idx}",
            "title": "Saeure-Base-Gleichgewichte, Puffer & Standardenthalpien" if lang == "de" else "Acid-Base Equilibria, Buffers & Standard Enthalpies",
            "subtitle": f"Temperature T = {temp_k} K | Ionic strength I = 0.10 mol/L",
            "blocks": [
                {
                    "type": "paragraph",
                    "text": (
                        f"Fuer ein Acetat-Puffersystem bei $pH = {ph_val}$ ($pK_a = {pka_val}$) ergibt sich ein Konzentrationsverhaeltnis "
                        f"$[\\text{{A}}^-]/[\\text{{HA}}] = {ratio_val}$ nach Henderson-Hasselbalch."
                        if lang == "de"
                        else f"For an aqueous acetate buffer poised at $pH = {ph_val}$ ($pK_a = {pka_val}$), the conjugate ratio is "
                        f"$[\\text{{A}}^-]/[\\text{{HA}}] = {ratio_val}$ via the Henderson-Hasselbalch relation."
                    ),
                },
                {
                    "type": "equation",
                    "latex": rf"\text{{CH}}_3\text{{CO}}_2\text{{H}} + \text{{H}}_2\text{{O}} \rightleftharpoons \text{{CH}}_3\text{{CO}}_2^- + \text{{H}}_3\text{{O}}^+,\qquad pH = pK_a + \log_{{10}}\left(\frac{{[\text{{A}}^-]}}{{[\text{{HA}}]}}\right) = {ph_val}",
                    "tag": f"T{idx + 1}.1",
                },
                {
                    "type": "equation",
                    "latex": rf"\Delta_r G^\circ = \Delta_r H^\circ - {temp_k}\,\Delta_r S^\circ = -RT\ln K",
                    "tag": f"T{idx + 1}.2",
                },
                {
                    "type": "table",
                    "caption": "Thermochemische Standarddaten (298.15 K)" if lang == "de" else "Standard Thermochemical Data (298.15 K)",
                    "headers": ["Species", "Formula", r"$\Delta_f H^\circ$ (kJ/mol)", r"$S^\circ$ (J/mol$\cdot$K)", r"$pK_a$", r"$E^\circ$ (V)"],
                    "rows": rows,
                },
            ],
            "footer": f"Physical Chemistry Data Monograph (Clean Reference) | Page {idx + 1}",
        }

    # tmpl == 4: Isotope Kinetics & Radiochemistry
    t_half_c14 = 5730
    kie = round(5.8 + (idx % 8) * 0.35, 2)
    ea_kj = round(64.2 + (idx % 9) * 2.7, 1)
    isotopes = [
        [r"$^{14}_{6}\text{C}$", "5730 a", r"$\beta^-$ (0.156 MeV)", r"$^{14}_{7}\text{N}$", "Carbon dating / Mechanism"],
        [r"$^{32}_{15}\text{P}$", "14.29 d", r"$\beta^-$ (1.710 MeV)", r"$^{32}_{16}\text{S}$", "Nucleotide phosphorylation"],
        [r"$^{35}_{16}\text{S}$", "87.4 d", r"$\beta^-$ (0.167 MeV)", r"$^{35}_{17}\text{Cl}$", "Cysteine/Met labeling"],
        [r"$^{13}_{6}\text{C}$", "Stable (1.07%)", r"NMR $I = 1/2$", r"Stable", "2D HSQC / metabolomics"],
        [r"$^{18}_{8}\text{O}$", "Stable (0.20%)", r"MS $\Delta m = +2$", r"Stable", "Ester hydrolysis path"],
        [r"$^{2}_{1}\text{H}$ (D)", "Stable (0.015%)", r"KIE $k_H/k_D$", r"Stable", f"Rate test ($k_H/k_D = {kie}$)"],
    ]
    rng.shuffle(isotopes)
    return {
        "pillar": "chem",
        "template_id": "chem_isotope_kinetics",
        "lang": lang,
        "doc_style": "journal",
        "kicker": f"ISOTOPENCHEMIE & KINETIK | PROTOKOLL IK-{501 + idx}" if lang == "de" else f"ISOTOPE TRACING & CHEMICAL KINETICS | IK-{501 + idx}",
        "title": "Kinetischer Isotopeneffekt & Radioaktiver Zerfall" if lang == "de" else "Kinetic Isotope Effect & Tracer Kinetics",
        "subtitle": f"Activation Energy E_a = {ea_kj} kJ/mol | KIE k_H/k_D = {kie}",
        "blocks": [
            {
                "type": "paragraph",
                "text": (
                    f"Die C-H/C-$^2_1\\text{{H}}$ Bindungsspaltung im geschwindigkeitsbestimmenden Schritt liefert einen primaeren kinetischen Isotopeneffekt "
                    f"$k_{{\\text{{H}}}}/k_{{\\text{{D}}}} = {kie}$ bei $T = {temp_k}\\,\\text{{K}}$ ($E_a = {ea_kj}\\,\\text{{kJ/mol}}$)."
                    if lang == "de"
                    else f"Cleavage of the $\\text{{C}}-\\text{{H}}$ versus $\\text{{C}}-^{{2}}_{{1}}\\text{{H}}$ bond in the rate-limiting step gives a primary kinetic isotope effect "
                    f"$k_{{\\text{{H}}}}/k_{{\\text{{D}}}} = {kie}$ at $T = {temp_k}\\,\\text{{K}}$ ($E_a = {ea_kj}\\,\\text{{kJ/mol}}$)."
                ),
            },
            {
                "type": "equation",
                "latex": rf"^{{14}}_{{6}}\text{{C}} \longrightarrow ^{{14}}_{{7}}\text{{N}} + e^- + \bar{{\nu}}_e \quad (t_{{1/2}} = {t_half_c14}\,\text{{a}}),\qquad k(T) = A \exp\left(-\frac{{{ea_kj}\,\text{{kJ/mol}}}}{{RT}}\right)",
                "tag": f"K{idx + 1}",
            },
            {
                "type": "equation",
                "latex": r"(2R,3S)-\text{Substrate} \xrightarrow[\Delta,\, 180^\circ\text{C}]{\text{Pd/C},\;\text{D}_2} (2S,3S)-\text{Product}\; (\text{Walden inversion})",
            },
            {
                "type": "table",
                "caption": "Nukliddaten und Analytische Anwendungen" if lang == "de" else "Nuclide Properties and Tracer Applications",
                "headers": ["Nuclide", "Half-Life / Abund.", "Decay / Mode", "Product", "Application"],
                "rows": isotopes[:5],
            },
        ],
        "footer": f"Radiochemistry & Mechanistic Kinetics Series | Page {idx + 1}",
    }


# ---------------------------------------------------------------------------
# Pillar 2: Biology & Genetics Page Builders (bio_gen/)
# ---------------------------------------------------------------------------

_HGVS_BANK: tuple[dict[str, str], ...] = (
    {"gene": "BRCA1", "tx": "NM_007294.4", "hgvs_c": "c.5266dupC", "hgvs_p": "p.Gln1756Profs*74", "rsid": "rs80357906", "acmg": "Pathogenic", "af": "0.00018"},
    {"gene": "TP53", "tx": "NM_000546.6", "hgvs_c": "c.742C>T", "hgvs_p": "p.R248W", "rsid": "rs121912651", "acmg": "Pathogenic", "af": "0.00003"},
    {"gene": "MTHFR", "tx": "NM_005957.5", "hgvs_c": "c.665C>T", "hgvs_p": "p.Ala222Val", "rsid": "rs1801133", "acmg": "Risk Factor", "af": "0.31200"},
    {"gene": "CFTR", "tx": "NM_000492.4", "hgvs_c": "c.1521_1523delCTT", "hgvs_p": "p.Phe508del", "rsid": "rs113993960", "acmg": "Pathogenic", "af": "0.00720"},
    {"gene": "BRAF", "tx": "NM_004333.6", "hgvs_c": "c.1799T>A", "hgvs_p": "p.Val600Glu", "rsid": "rs113488022", "acmg": "Pathogenic", "af": "0.00001"},
    {"gene": "KRAS", "tx": "NM_004985.5", "hgvs_c": "c.35G>A", "hgvs_p": "p.Gly12Asp", "rsid": "rs121913529", "acmg": "Pathogenic", "af": "0.00001"},
    {"gene": "EGFR", "tx": "NM_005228.5", "hgvs_c": "c.2573T>G", "hgvs_p": "p.Leu858Arg", "rsid": "rs121434568", "acmg": "Pathogenic", "af": "0.00001"},
    {"gene": "PIK3CA", "tx": "NM_006218.4", "hgvs_c": "c.3140A>G", "hgvs_p": "p.His1047Arg", "rsid": "rs121913279", "acmg": "Pathogenic", "af": "0.00001"},
    {"gene": "APC", "tx": "NM_000038.6", "hgvs_c": "c.3927_3931delAAAGA", "hgvs_p": "p.Glu1309Aspfs*4", "rsid": "rs121913332", "acmg": "Pathogenic", "af": "0.00001"},
    {"gene": "PALB2", "tx": "NM_024675.4", "hgvs_c": "c.3113G>A", "hgvs_p": "p.Trp1038*", "rsid": "rs180177132", "acmg": "Pathogenic", "af": "0.00004"},
    {"gene": "JAK2", "tx": "NM_004972.4", "hgvs_c": "c.1849G>T", "hgvs_p": "p.Val617Phe", "rsid": "rs77375493", "acmg": "Pathogenic", "af": "0.00012"},
    {"gene": "HBB", "tx": "NM_000518.5", "hgvs_c": "c.20A>T", "hgvs_p": "p.Glu7Val", "rsid": "rs334", "acmg": "Pathogenic", "af": "0.00410"},
)

_KARYOTYPE_BANK: tuple[dict[str, str], ...] = (
    {"iscn": "46,XX,t(9;22)(q34;q11)", "locus": "BCR::ABL1 (Philadelphia)", "fish": "nuc ish(ABL1,BCR)x3(ABL1 con BCRx2)", "hr": "0.42", "ci": "0.29-0.61", "p": "< 0,001"},
    {"iscn": "46,XX,del(5)(q13q33)", "locus": "5q- syndrome (RPS14/EGR1)", "fish": "nuc ish(EGR1x1,D5S23x2)", "hr": "0.58", "ci": "0.41-0.82", "p": "0.002"},
    {"iscn": "46,XY,inv(16)(p13.1q22)", "locus": "CBFB::MYH11 fusion", "fish": "nuc ish(CBFB sep)", "hr": "0.39", "ci": "0.24-0.63", "p": "< 0,001"},
    {"iscn": "46,XX,t(15;17)(q24;q21)", "locus": "PML::RARA translocation", "fish": "nuc ish(PML,RARA)x3(PML con RARA x2)", "hr": "0.28", "ci": "0.17-0.46", "p": "< 0,001"},
    {"iscn": "47,XY,+21", "locus": "Trisomy 21 (HSA21)", "fish": "nuc ish(D21S259x3)", "hr": "1.18", "ci": "0.94-1.48", "p": "0.154"},
    {"iscn": "45,X", "locus": "Monosomy X (45,X)", "fish": "nuc ish(DXZ1x1,DYZ3x0)", "hr": "1.06", "ci": "0.82-1.37", "p": "0.640"},
    {"iscn": "46,XY,t(8;14)(q24;q32)", "locus": "MYC::IGH rearrangement", "fish": "nuc ish(MYC sep),(IGH con MYCx2)", "hr": "1.74", "ci": "1.28-2.36", "p": "< 0,001"},
    {"iscn": "46,XX,del(17)(p13.1)", "locus": "TP53 17p13.1 deletion", "fish": "nuc ish(TP53x1,D17Z1x2)", "hr": "2.31", "ci": "1.65-3.24", "p": "< 0,001"},
)

_SPECIES_BANK: tuple[str, ...] = (
    "Escherichia coli",
    "Drosophila melanogaster",
    "Saccharomyces cerevisiae",
    "Arabidopsis thaliana",
    "Caenorhabditis elegans",
    "Mus musculus",
    "Bacillus subtilis",
    "Staphylococcus aureus",
    "Danio rerio",
    "Pseudomonas aeruginosa",
)

_ALIGNMENT_MOTIFS: tuple[tuple[str, str, list[tuple[str, str]]], ...] = (
    (
        "Serine Protease Catalytic Triad (Protein MSA)",
        "protein",
        [
            ("E_coli_DegP   ", "142 VTVTNNHVVTGAQVVVSLTDGSLYAAKVVGSDPDTDLAVIKLK 184"),
            ("B_subtilis    ", "138 VTVTNNHVVDGAKVTVSLTDGSVYSAKVVGSDPDTDLAVLKVK 180"),
            ("S_cerevisiae  ", "151 ITVTNNHVVEGAKVTVSLTNGKTYQAKVVGSDPETDLAVLKID 193"),
            ("D_melanogaster", "164 VTLTNNHVVEGAKVTVTLSNGETYAAKVVGSDPETDLAVIKLD 206"),
        ],
    ),
    (
        "BRCA1 BRCT Conserved Domain (Amino-Acid MSA)",
        "protein",
        [
            ("H_sapiens_ref ", "1736 QELIKVVDVEEQQLEESGPHDLTETSYLPRQDLEGTPYLES 1776"),
            ("M_musculus    ", "1698 QELIKVVDVEEQQLEESGPHDLTETSYLPRQDVEGTPYLES 1738"),
            ("D_rerio       ", "1584 QELVKIVDVEEQQLDESGPHDLTESSYLPRQDLEATPHLES 1624"),
            ("D_melanogaster", "1412 QELLKVVDLDEQQLDESGPHDMTETTYLPRQDLQGVPYLDA 1452"),
        ],
    ),
    (
        "16S rRNA / Conserved Promoter Box (Nucleotide MSA)",
        "dna",
        [
            ("E_coli_K12    ", "512 GTGCCAGCAGCCGCGGTAATACGGAGGGTGCAAGCGTTAATCGGA 556"),
            ("B_subtilis_168", "518 GTGCCAGCAGCCGCGGTAATACGTAGGTGGCAAGCGTTGTCCGGA 562"),
            ("S_aureus      ", "515 GTGCCAGCAGCCGCGGTAATACGTAGGTGGCAAGCGTTATCCGGA 559"),
            ("P_aeruginosa  ", "509 GTGCCAGCAGCCGCGGTAATACGAAGGGTGCAAGCGTTAATCGGA 553"),
        ],
    ),
    (
        "TP53 DNA-Binding Loop L3 (Codons 235-260)",
        "protein",
        [
            ("H_sapiens_WT  ", "235 NYMCNSSCMGGMNRRPILTIITLEDSSGNLLGRNSFEVRVC 275"),
            ("H_sapiens_R248", "235 NYMCNSSCMGGMNWRPILTIITLEDSSGNLLGRNSFEVRVC 275"),
            ("M_musculus    ", "232 NYMCNSSCMGGMNRRPILTIITLEDSSGNLLGRDSFEVRVC 272"),
            ("D_rerio       ", "218 NYMCNSSCMGGMNRRPILTIITLETQEGQLLGRRSFEVRVC 258"),
        ],
    ),
)


def _compute_clustal_consensus(seqs: Sequence[str], kind: str) -> str:
    """Compute exact Clustal *, :, . consensus symbols from aligned sequences."""
    strong_groups = (
        set("STA"), set("NEQK"), set("NHQK"), set("NDEQ"),
        set("QHRK"), set("MILV"), set("MILF"), set("HY"), set("FYW"),
    )
    weak_groups = (
        set("CSA"), set("ATV"), set("SAG"), set("STNK"), set("STPA"),
        set("SGND"), set("SNDEQK"), set("NDEQHK"), set("NEQHRK"),
        set("FVLIM"), set("HFY"),
    )
    length = min(len(s) for s in seqs)
    out: list[str] = []
    for i in range(length):
        col = [s[i] for s in seqs]
        if any(ch in (" ", "-", ".") for ch in col):
            out.append(" ")
            continue
        uniq = set(col)
        if len(uniq) == 1:
            out.append("*")
        elif kind == "protein" and any(uniq <= grp for grp in strong_groups):
            out.append(":")
        elif kind == "protein" and any(uniq <= grp for grp in weak_groups):
            out.append(".")
        else:
            out.append(" ")
    return "".join(out)


def _format_alignment_block(motif_rows: Sequence[tuple[str, str]]) -> list[str]:
    """Build exact 3-part aligned lines preserving header offsets for monospace alignment."""
    # Each row: (label, "<start> <SEQ> <end>")
    parsed: list[tuple[str, str, str, str]] = []
    for lbl, body in motif_rows:
        p0, seq, p1 = body.split()
        parsed.append((lbl, p0, seq, p1))
    kind = "dna" if set("".join(p[2] for p in parsed)) <= set("ACGTUN") else "protein"
    cons = _compute_clustal_consensus([p[2] for p in parsed], kind)
    prefix_w = len(parsed[0][0]) + 1 + len(parsed[0][1]) + 1
    lines = [f"{lbl} {p0} {seq} {p1}" for lbl, p0, seq, p1 in parsed]
    lines.append((" " * prefix_w) + cons)
    return lines


def _generate_bio_gen_page_spec(idx: int, rng: random.Random) -> dict[str, Any]:
    tmpl = idx % 5
    lang = "de" if (idx % 2 == 1) else "en"
    sp1, sp2, sp3 = rng.sample(_SPECIES_BANK, 3)

    if tmpl == 0:
        # HGVS Variant Curation Panel
        lead = _HGVS_BANK[idx % len(_HGVS_BANK)]
        others = [v for v in _HGVS_BANK if v["gene"] != lead["gene"]]
        picked = [lead] + rng.sample(others, 5)
        rows = [
            [
                _italic(v["gene"]),
                v["tx"],
                f"{v['hgvs_c']} ({v['hgvs_p']})",
                v["rsid"],
                v["acmg"],
                v["af"],
            ]
            for v in picked
        ]
        # Ensure canonical examples BRCA1 / TP53 / rs1801133 appear prominently across pages
        canonical_note = (
            f"Referenz-Loci umfassen {_italic('BRCA1')} c.5266dupC (p.Gln1756Profs*74), {_italic('TP53')} p.R248W sowie rs1801133; "
            f"funktionelle Assays erfolgten in {_italic(sp1)} und {_italic(sp2)}."
            if lang == "de"
            else f"Benchmark curation loci include {_italic('BRCA1')} c.5266dupC (p.Gln1756Profs*74), {_italic('TP53')} p.R248W, and rs1801133; "
            f"functional complementation was evaluated in {_italic(sp1)} and {_italic(sp2)}."
        )
        return {
            "pillar": "bio_gen",
            "template_id": "bio_hgvs_variant_panel",
            "lang": lang,
            "doc_style": "journal",
            "kicker": f"MOLEKULARGENETIK & HGVS-NOMENKLATUR | PANEL GEN-{101 + idx}" if lang == "de" else f"MOLECULAR GENETICS & HGVS CURATION | PANEL GEN-{101 + idx}",
            "title": f"HGVS Variant Curation: {_italic(lead['gene'])} ({lead['hgvs_c']})",
            "subtitle": f"Reference Cohort REF-SEQ-PANEL-{idx + 1:03d} (Synthetic Gene Catalog, 0 PII)",
            "blocks": [
                {"type": "paragraph", "text": canonical_note},
                {
                    "type": "table",
                    "caption": "Kuratierte Keimbahn- und somatische Varianten (HGVS v21.0)" if lang == "de" else "Curated Germline and Somatic Variants (HGVS v21.0)",
                    "headers": ["Gene", "Transcript", "HGVS Coding & Protein", "dbSNP", "ACMG", "gnomAD AF"],
                    "rows": rows,
                },
                {
                    "type": "equation",
                    "latex": rf"\text{{OR}} = \frac{{a \cdot d}}{{b \cdot c}},\qquad p_{{\text{{Fisher}}}} < 0{{,}}001,\qquad N_{{\text{{cohort}}}} = {480 + idx * 12}",
                },
            ],
            "footer": f"Molecular Genetics & Variant Ontology Reference | Page {idx + 1}",
        }

    if tmpl == 1:
        # Cytogenetics ISCN Karyotypes & Survival
        k_lead = _KARYOTYPE_BANK[idx % len(_KARYOTYPE_BANK)]
        k_rows_src = [k_lead] + rng.sample([k for k in _KARYOTYPE_BANK if k["iscn"] != k_lead["iscn"]], 4)
        rows = [
            [
                _code_span(k["iscn"]),
                k["locus"],
                k["fish"],
                f"HR {k['hr']}",
                f"{k['ci']}",
                f"$p {k['p']}$" if "<" in k["p"] else f"$p = {k['p']}$",
            ]
            for k in k_rows_src
        ]
        note = (
            f"Zytogenetische Standardnomenklatur (ISCN) einschliesslich {_code_span('t(9;22)(q34;q11)')} und "
            f"{_code_span('46,XX,del(5)(q13q33)')}; Modellorganismen: {_italic(sp1)} und {_italic(sp3)}."
            if lang == "de"
            else f"Standard ISCN cytogenetic banding nomenclature including {_code_span('t(9;22)(q34;q11)')} and "
            f"{_code_span('46,XX,del(5)(q13q33)')}; comparative orthologs mapped in {_italic(sp1)} and {_italic(sp3)}."
        )
        return {
            "pillar": "bio_gen",
            "template_id": "bio_cytogenetics_iscn",
            "lang": lang,
            "doc_style": "journal",
            "kicker": f"ZYTOGENETIK & KARYOTYPISIERUNG | ATLAS CYTO-{201 + idx}" if lang == "de" else f"CYTOGENETICS & KARYOTYPING | ATLAS CYTO-{201 + idx}",
            "title": "ISCN Karyotypen, FISH-Sonden & Ueberlebensanalyse" if lang == "de" else "ISCN Karyotypes, FISH Mapping & Survival Outcomes",
            "subtitle": f"Lead Rearrangement: {_code_span(k_lead['iscn'])} | 95%-KI / 95% CI",
            "blocks": [
                {"type": "paragraph", "text": note},
                {
                    "type": "table",
                    "caption": "Karyotypen, Interphase-FISH und Cox-Regression" if lang == "de" else "Karyotypes, Interphase FISH and Cox Survival Regression",
                    "headers": ["ISCN Karyotype", "Locus / Fusion", "FISH Formula", "HR", "95%-KI / CI", "Log-rank p"],
                    "rows": rows,
                },
                {
                    "type": "equation",
                    "latex": r"h(t \mid X) = h_0(t)\exp(\beta_1 \text{ISCN} + \beta_2 \text{Age}),\qquad \text{HR} = e^{\beta_1}",
                },
            ],
            "footer": f"Cytogenetic Atlas & Biostatistical Compendium | Page {idx + 1}",
        }

    if tmpl == 2:
        # Sequence Alignment + Conservation *:.
        m_title, m_kind, m_rows = _ALIGNMENT_MOTIFS[idx % len(_ALIGNMENT_MOTIFS)]
        # Rotate subset or apply tiny point variation to keep every page distinct
        align_lines = _format_alignment_block(m_rows)
        ic50 = round(8.5 + ((idx // 5) % 14) * 0.9, 1)
        ic50_sd = round(0.9 + ((idx // 5) % 5) * 0.3, 1)
        rows = [
            [_italic(sp1), "WT (Control)", f"${ic50} \\pm {ic50_sd}\\,\\text{{nM}}$", "$10^6\\,\\text{CFU/mL}$", "1.00 (ref.)", "$p < 0{,}001$"],
            [_italic(sp2), "p.R248W / Variant", f"${ic50 * 2.4:.1f} \\pm {ic50_sd + 0.5:.1f}\\,\\text{{nM}}$", "$3{,}2 \\times 10^6\\,\\text{CFU/mL}$", "1.84 (95%-KI 1.42-2.38)", "$p = 0{,}002$"],
            [_italic(sp3), "BRCA1 c.5266dupC", f"${ic50 * 0.7:.1f} \\pm {ic50_sd:.1f}\\,\\text{{nM}}$", "$4{,}8 \\times 10^5\\,\\text{CFU/mL}$", "0.61 (95%-KI 0.44-0.85)", "$p = 0{,}004$"],
        ]
        return {
            "pillar": "bio_gen",
            "template_id": "bio_sequence_alignment",
            "lang": lang,
            "doc_style": "journal",
            "kicker": f"SEQUENZANALYSE & BIOINFORMATIK | MSA-{301 + idx}" if lang == "de" else f"SEQUENCE ALIGNMENT & PHYLOGENY | MSA-{301 + idx}",
            "title": f"{m_title} (Case #{idx + 1})",
            "subtitle": f"Model Organisms: {_italic(sp1)}, {_italic(sp2)}, {_italic(sp3)}",
            "blocks": [
                {
                    "type": "paragraph",
                    "text": (
                        f"Multiples Sequenzalignment ({m_kind.upper()}) mit Clustal-Konservierungszeile "
                        f"({(_code_span('*'))} identisch, ({(_code_span(':'))}) stark konserviert, ({(_code_span('.'))}) schwach konserviert)."
                        if lang == "de"
                        else f"Multiple sequence alignment ({m_kind.upper()}) with Clustal conservation markers "
                        f"({_code_span('*')} identical, {_code_span(':')} strongly similar, {_code_span('.')} weakly similar)."
                    ),
                },
                {"type": "verbatim", "lines": align_lines},
                {
                    "type": "table",
                    "caption": "Funktionelle Aktivitaet & Ueberlebensstatistik" if lang == "de" else "Functional Bioassay & Survival Parameters",
                    "headers": ["Organism", "Genotype / Motif", r"$IC_{50}$", "Viable Titer", "HR (95%-KI)", "$p$-Value"],
                    "rows": rows,
                },
            ],
            "footer": f"Comparative Genomics & Alignment Series | Page {idx + 1}",
        }

    if tmpl == 3:
        # Bioassay Pharmacology & Microbiology IC50 / CFU
        ic_base = round(10.2 + (idx % 12) * 0.85, 1)
        sd_base = round(1.1 + (idx % 6) * 0.25, 1)
        cfu_exp = 5 + (idx % 3)
        organisms = rng.sample(_SPECIES_BANK, 5)
        rows = []
        for j, org in enumerate(organisms):
            ic_v = round(ic_base * (1.0 + j * 0.42), 1)
            sd_v = round(sd_base + j * 0.2, 1)
            ic_fmt = str(ic_v).replace(".", ",") if lang == "de" else str(ic_v)
            sd_fmt = str(sd_v).replace(".", ",") if lang == "de" else str(sd_v)
            cfu_mult = round(1.4 + j * 0.6, 1)
            cfu_s = str(cfu_mult).replace(".", ",") if lang == "de" else str(cfu_mult)
            p_str = r"$p < 0{,}001$" if j < 3 else r"$p = 0{,}012$"
            rows.append([
                _italic(org),
                f"$IC_{{50}} = {ic_fmt} \\pm {sd_fmt}\\,\\text{{nM}}$",
                f"${cfu_s} \\times 10^{{{cfu_exp}}}\\,\\text{{CFU/mL}}$",
                f"{1.08 + j * 0.14:.2f}",
                p_str,
            ])
        return {
            "pillar": "bio_gen",
            "template_id": "bio_bioassay_microbiology",
            "lang": lang,
            "doc_style": "journal",
            "kicker": f"MIKROBIOLOGIE & BIOASSAY-STATISTIK | BIO-{401 + idx}" if lang == "de" else f"MICROBIOLOGY & DOSE-RESPONSE BIOASSAY | BIO-{401 + idx}",
            "title": "Hemmkonzentrationen (IC50), Keimzahlen & Taxonomie" if lang == "de" else "Inhibitory Concentrations (IC50), CFU Counts & Taxonomy",
            "subtitle": f"Primary Strain: {_italic(sp1)} | Secondary: {_italic(sp2)}",
            "blocks": [
                {
                    "type": "paragraph",
                    "text": (
                        f"Bestimmung der halbmaximalen Hemmkonzentration $IC_{{50}} = 12{{,}}4 \\pm 1{{,}}8\\,\\text{{nM}}$ (Referenzkalibrierung) gegenueber "
                        f"{_italic(sp1)} bei einer Einsaat von $10^6\\,\\text{{CFU/mL}}$ ($p < 0{{,}}001$)."
                        if lang == "de"
                        else f"Dose-response assay against {_italic(sp1)} seeded at $10^6\\,\\text{{CFU/mL}}$ with benchmark inhibition "
                        f"$IC_{{50}} = 12{{,}}4 \\pm 1{{,}}8\\,\\text{{nM}}$ ($p < 0{{,}}001$)."
                    ),
                },
                {
                    "type": "equation",
                    "latex": r"y(x) = A_{\min} + \frac{A_{\max} - A_{\min}}{1 + \left(x / \text{IC}_{50}\right)^{n_H}},\qquad \text{Log}_{10}\text{Red.} = \log_{10}\!\left(\frac{\text{CFU}_0}{\text{CFU}_t}\right)",
                    "tag": f"B{idx + 1}",
                },
                {
                    "type": "table",
                    "caption": "Spezies-spezifische Bioassay-Ergebnisse" if lang == "de" else "Species-Specific Bioassay Outcomes",
                    "headers": ["Taxon (Binomial)", r"Potency ($IC_{50}$)", "Inoculum / Endpoint", "Hill $n_H$", "Significance"],
                    "rows": rows,
                },
            ],
            "footer": f"Antimicrobial & Bioassay Quantitative Reference | Page {idx + 1}",
        }

    # tmpl == 4: Survival & Genetic Epidemiology (HR, 95%-KI, rsIDs, HGVS)
    variants_pick = rng.sample(_HGVS_BANK, 5)
    rows = []
    for k, v in enumerate(variants_pick):
        hr_val = round(0.55 + ((idx + k * 3) % 19) * 0.11, 2)
        lo = round(max(0.25, hr_val - 0.19), 2)
        hi = round(hr_val + 0.24, 2)
        p_txt = r"$p < 0{,}001$" if abs(hr_val - 1.0) > 0.35 else f"$p = {0.011 + k * 0.008:.3f}$"
        rows.append([
            _italic(v["gene"]),
            f"{v['hgvs_c']} ({v['rsid']})",
            f"{180 + k * 45 + (idx % 30)}",
            f"{hr_val:.2f}",
            f"{lo:.2f}-{hi:.2f}",
            p_txt,
        ])
    return {
        "pillar": "bio_gen",
        "template_id": "bio_survival_epidemiology",
        "lang": lang,
        "doc_style": "journal",
        "kicker": f"GENETISCHE EPIDEMIOLOGIE & BIOSTATISTIK | STAT-{501 + idx}" if lang == "de" else f"GENETIC EPIDEMIOLOGY & SURVIVAL STATS | STAT-{501 + idx}",
        "title": "Hazard Ratios (HR), Konfidenzintervalle & Allelfrequenzen" if lang == "de" else "Hazard Ratios (HR), Confidence Intervals & Allele Risk",
        "subtitle": f"Pathogen / Model Context: {_italic(sp1)} & {_italic(sp2)} | Cohort N = {820 + idx * 9}",
        "blocks": [
            {
                "type": "paragraph",
                "text": (
                    f"Multivariable Cox-Regressionsanalyse fuer Varianten wie {_italic('MTHFR')} rs1801133 und {_italic('BRCA1')} "
                    f"c.5266dupC (p.Gln1756Profs*74) mit Angabe von Hazard Ratio (HR) und 95%-KI."
                    if lang == "de"
                    else f"Multivariable Cox proportional hazards analysis across {_italic('MTHFR')} rs1801133 and {_italic('BRCA1')} "
                    f"c.5266dupC (p.Gln1756Profs*74) reporting Hazard Ratios (HR) and 95% confidence intervals."
                ),
            },
            {
                "type": "equation",
                "latex": r"p^2 + 2pq + q^2 = 1,\qquad \chi^2_{\text{HWE}} = \sum_{g} \frac{(O_g - E_g)^2}{E_g},\qquad \text{95\%-KI} = \exp\!\left(\hat{\beta} \pm 1{,}96\,\text{SE}(\hat{\beta})\right)",
            },
            {
                "type": "table",
                "caption": "Assoziation und Ueberlebensanalyse" if lang == "de" else "Genetic Association and Survival Table",
                "headers": ["Gene", "Variant / rsID", "n", "HR", "95%-KI / CI", "p-Value"],
                "rows": rows,
            },
        ],
        "footer": f"Biostatistics & Genetic Epidemiology Series (0 PII) | Page {idx + 1}",
    }


# ---------------------------------------------------------------------------
# Pillar 3: 100% Synthetic German & English Clinical OCR Builders (med_synth/)
# ---------------------------------------------------------------------------

_LAB_BANK: tuple[dict[str, Any], ...] = (
    {"name_de": "Haemoglobin (Hb)", "name_en": "Hemoglobin (Hb)", "unit": "g/dL", "lo": 12.0, "hi": 16.0, "base": 13.4, "dec": 1},
    {"name_de": "Leukozyten", "name_en": "WBC Count", "unit": "/nL", "lo": 4.0, "hi": 10.0, "base": 11.4, "dec": 1},
    {"name_de": "Thrombozyten", "name_en": "Platelets", "unit": "/nL", "lo": 150.0, "hi": 400.0, "base": 248.0, "dec": 0},
    {"name_de": "CRP (quant.)", "name_en": "C-Reactive Protein (CRP)", "unit": "mg/L", "lo": 0.0, "hi": 5.0, "base": 48.2, "dec": 1},
    {"name_de": "TSH basal", "name_en": "TSH", "unit": "mIU/L", "lo": 0.27, "hi": 4.20, "base": 2.14, "dec": 2},
    {"name_de": "GFR (CKD-EPI)", "name_en": "eGFR (CKD-EPI)", "unit": "mL/min/1,73 m^2", "lo": 90.0, "hi": 999.0, "base": 92.0, "dec": 0, "gt_ref": "> 90"},
    {"name_de": "Kreatinin", "name_en": "Creatinine", "unit": "mg/dL", "lo": 0.70, "hi": 1.20, "base": 0.94, "dec": 2},
    {"name_de": "HbA1c (IFCC/NGSP)", "name_en": "HbA1c", "unit": "%", "lo": 4.8, "hi": 5.9, "base": 6.8, "dec": 1},
    {"name_de": "Kalium (K+)", "name_en": "Potassium (K+)", "unit": "mmol/L", "lo": 3.5, "hi": 5.1, "base": 4.3, "dec": 1},
    {"name_de": "Natrium (Na+)", "name_en": "Sodium (Na+)", "unit": "mmol/L", "lo": 136.0, "hi": 145.0, "base": 139.0, "dec": 0},
    {"name_de": "Troponin T hs", "name_en": "Troponin T hs", "unit": "pg/mL", "lo": 0.0, "hi": 14.0, "base": 18.0, "dec": 0},
    {"name_de": "NT-proBNP", "name_en": "NT-proBNP", "unit": "pg/mL", "lo": 0.0, "hi": 125.0, "base": 640.0, "dec": 0},
    {"name_de": "INR (Quick)", "name_en": "INR", "unit": "Ratio", "lo": 0.85, "hi": 1.15, "base": 1.04, "dec": 2},
)

_MED_DRUGS: tuple[dict[str, str], ...] = (
    {"drug": "L-Thyroxin", "strength": "75 \u00b5g", "form": "Tbl.", "sched": "1-0-0-0", "note_de": "30 min vor Fruehstueck (Mikrogramm!)", "note_en": "30 min pre-breakfast (micrograms!)"},
    {"drug": "L-Thyroxin", "strength": "50 \u00b5g", "form": "Tbl.", "sched": "1-0-0-0", "note_de": "Nuechtern mit Wasser", "note_en": "Fasting with water"},
    {"drug": "Metoprololsuccinat", "strength": "47,5 mg", "form": "Retard-Tbl.", "sched": "1-0-1-0", "note_de": "HF-Ziel 60-70/min", "note_en": "HR target 60-70/min"},
    {"drug": "Fentanyl TTS", "strength": "25 \u00b5g/h", "form": "Pflaster", "sched": "alle 72 h", "note_de": "Hautstelle wechseln (ug/h!)", "note_en": "Rotate skin site (ug/h!)"},
    {"drug": "Formoterol / Budesonid", "strength": "12 \u00b5g / 200 \u00b5g", "form": "DPI", "sched": "1-0-1-0", "note_de": "Nach Inhalation Mund spuelen", "note_en": "Rinse mouth post-inhalation"},
    {"drug": "Ramipril", "strength": "5 mg", "form": "Tbl.", "sched": "1-0-0-0", "note_de": "RR-Ziel < 135/85 mmHg", "note_en": "BP target < 135/85 mmHg"},
    {"drug": "Apixaban", "strength": "5 mg", "form": "Film-Tbl.", "sched": "1-0-1-0", "note_de": "CHA2DS2-VASc beachten", "note_en": "Check eGFR (CKD-EPI)"},
    {"drug": "Digoxin", "strength": "0,25 mg", "form": "Tbl.", "sched": "1-0-0-0", "note_de": "Spiegelkontrolle alle 3 Mon.", "note_en": "Check trough serum level"},
    {"drug": "Colecalciferol (Vit. D3)", "strength": "20 \u00b5g", "form": "Kps.", "sched": "1-0-0-0", "note_de": "800 I.E. zu einer Mahlzeit", "note_en": "800 IU with meal"},
    {"drug": "Empagliflozin", "strength": "10 mg", "form": "Film-Tbl.", "sched": "1-0-0-0", "note_de": "Cardio-/Nephroprotektion", "note_en": "Cardio-renal protection"},
    {"drug": "Tiotropium", "strength": "18 \u00b5g", "form": "Inh.", "sched": "1-0-0-0", "note_de": "Einmal taeglich morgens", "note_en": "Once daily morning"},
    {"drug": "Pantoprazol", "strength": "40 mg", "form": "Magensaftres.", "sched": "1-0-0-0", "note_de": "Vor dem Fruehstueck", "note_en": "Before breakfast"},
)

_ICD10_BANK: tuple[tuple[str, str, str], ...] = (
    ("I10.00", "Essentielle (primaere) Hypertonie, nicht naeher bez.", "Essential hypertension"),
    ("E11.90", "Diabetes mellitus Typ 2 ohne Komplikationen", "Type 2 diabetes mellitus without complications"),
    ("I48.0", "Vorhofflimmern, paroxysmal", "Paroxysmal atrial fibrillation"),
    ("I50.13", "Linksherzinsuffizienz mit Beschwerden (NYHA III)", "Heart failure, NYHA Class III"),
    ("N18.3", "Chronische Nierenkrankheit, Stadium 3", "Chronic kidney disease, stage 3"),
    ("J44.10", "COPD mit akuter Exazerbation", "COPD with acute exacerbation"),
    ("E03.9", "Hypothyreose, nicht naeher bezeichnet", "Hypothyroidism, unspecified"),
    ("C50.4", "Boesartige Neubildung Brustdruese, oberer aeusserer Quadrant", "Malignant neoplasm of breast"),
)

_TNM_BANK: tuple[str, ...] = (
    "pT2a pN1(2/14) cM0 L1 V0 R0 G2",
    "ypT1c pN0(0/12 sn) cM0 L0 V0 R0 G2",
    "pT3b pN2a(4/18) cM0 L1 V1 Pn1 R0 G3",
    "pT1b pN0(0/10) cM0 L0 V0 R0 G1",
    "cT2 cN1 cM0 L1 V0 R0 G2",
)


def _fmt_num(val: float, dec: int, *, comma: bool) -> str:
    s = f"{val:.{dec}f}" if dec > 0 else f"{int(round(val))}"
    return s.replace(".", ",") if comma else s


def _make_lab_row(item: Mapping[str, Any], idx: int, *, comma: bool, force_exact: bool = False) -> list[str]:
    name = item["name_de"] if comma else item["name_en"]
    base = float(item["base"])
    lo = float(item["lo"])
    hi = float(item["hi"])
    dec = int(item["dec"])
    if force_exact:
        val = base
    else:
        delta = ((idx % 7) - 3) * (0.07 * max(1.0, base))
        val = max(0.2, base + delta)

    if item.get("gt_ref"):
        val_i = int(round(val))
        if val_i >= 90:
            val_str = "> 90"
            flag = "-"
        else:
            val_str = str(val_i)
            flag = "↓ (-)"
        ref_str = str(item["gt_ref"])
    else:
        val_str = _fmt_num(val, dec, comma=comma)
        if lo == 0.0:
            ref_str = f"< {_fmt_num(hi, dec, comma=comma)}"
        else:
            ref_str = f"({_fmt_num(lo, dec, comma=comma)}-{_fmt_num(hi, dec, comma=comma)})"
        if val > hi:
            flag = "↑ (+)"
        elif val < lo:
            flag = "↓ (-)"
        else:
            flag = "o.B." if comma else "Normal"

    unit = str(item["unit"]) if comma else str(item["unit"]).replace(",", ".")
    return [name, val_str, unit, ref_str, flag]


def _generate_med_synth_page_spec(idx: int, rng: random.Random) -> dict[str, Any]:
    tmpl = idx % 5
    k_page = idx // 5
    pat_id = f"PAT-SYNTH-{1001 + idx:04d}"
    case_id = f"FALL-SYNTH-{2001 + idx:04d}"
    rr_sys = 125 + (k_page % 5) * 5
    rr_dia = 78 + (k_page % 4) * 3
    hr = 68 + (k_page % 6) * 4
    spo2 = 95 + (k_page % 4)
    nyha = ["II", "III", "III", "II", "IV"][k_page % 5]
    cha2ds2 = 2 + (k_page % 4)
    sofa = 3 + (k_page % 5)
    gcs = 13 + (k_page % 3)

    if tmpl == 0:
        # German Laborbefund (dense panel with Hb, CRP, TSH, GFR, HbA1c, up/down flags)
        picked = list(_LAB_BANK[:9]) + rng.sample(list(_LAB_BANK[9:]), 2)
        rows = [_make_lab_row(it, idx + j, comma=True, force_exact=(j < 6 and idx % 4 == 0)) for j, it in enumerate(picked)]
        return {
            "pillar": "med_synth",
            "template_id": "med_lab_panel_de",
            "lang": "de",
            "doc_style": "clinical",
            "kicker": "SYNTHETISCHES KLINISCHES LABOR (0 ECHTDATEN) | MUSTERKLINIK",
            "title": f"Laborbefund ({pat_id})",
            "subtitle": f"Fallnummer: {case_id} | Patient: Musterperson (Synthetisch) | Alter: {52 + (idx % 28)} J.",
            "meta_lines": [
                f"Vitalparameter bei Blutentnahme: RR {rr_sys}/{rr_dia} mmHg, HF {hr}/min, SpO2 {spo2} %",
                f"Klinische Angaben: Z.n. Koronarangiographie o.B., V.a. Infektexazerbation, bds. Vesikulaeratmen.",
            ],
            "blocks": [
                {
                    "type": "table",
                    "caption": "Klinische Chemie, Haematologie & Endokrinologie (Referenzbereiche & Grenzwerte)",
                    "headers": ["Parameter", "Ergebnis", "Einheit", "Referenzbereich", "Flag"],
                    "rows": rows,
                },
                {
                    "type": "paragraph",
                    "text": (
                        f"Beurteilung (Synthetisch): Leukozytose und CRP-Erhoehung mit Klinik vereinbar; "
                        f"Schilddruesenparameter (TSH) unter L-Thyroxin 75 \u00b5g 1-0-0-0 euthyreot. "
                        f"Scores: NYHA {nyha}, CHA2DS2-VASc {cha2ds2}, GCS {gcs}."
                    ),
                },
            ],
            "footer": f"{pat_id} | 100% Synthetisches Musterdokument (keine Echtdaten) | Seite {idx + 1}",
        }

    if tmpl == 1:
        # Medication Schedule stressing ug vs mg
        lang = "en" if idx % 3 == 0 else "de"
        mandatory = list(_MED_DRUGS[:6])
        extra = rng.sample(list(_MED_DRUGS[6:]), 3)
        meds = mandatory + extra
        rows = [
            [
                m["drug"],
                m["strength"],
                m["form"],
                m["sched"],
                m["note_en"] if lang == "en" else m["note_de"],
            ]
            for m in meds
        ]
        icds = ", ".join(c[0] for c in rng.sample(_ICD10_BANK, 3))
        return {
            "pillar": "med_synth",
            "template_id": "med_medication_ug_mg",
            "lang": lang,
            "doc_style": "clinical",
            "kicker": "SYNTHETIC MEDICATION PLAN (0 PII)" if lang == "en" else "SYNTHETISCHER MEDIKATIONSPLAN (0 ECHTDATEN)",
            "title": f"Medication Schedule ({pat_id})" if lang == "en" else f"Bundeseinheitlicher Muster-Medikationsplan ({pat_id})",
            "subtitle": f"Case: {case_id} | ICD-10-GM: {icds} | Sample Patient (Synthetic)",
            "meta_lines": [
                f"Renal / Thyroid Snapshot: GFR (CKD-EPI) > 90 mL/min/1,73 m^2 | TSH 2,14 mIU/L | HbA1c 6,8 %",
                f"Vitals: RR {rr_sys}/{rr_dia} mmHg | HF {hr}/min | GCS {gcs} | NYHA {nyha}",
            ],
            "blocks": [
                {
                    "type": "table",
                    "caption": "Dosing Table (Explicit Microgram \u00b5g vs. Milligram mg Verification)",
                    "headers": ["Wirkstoff / Drug", "Staerke / Dose", "Form", "Schema", "Hinweis / Note"],
                    "rows": rows,
                },
                {
                    "type": "paragraph",
                    "text": (
                        "Safety Alert (Synthetic): Strictly verify \u00b5g vs. mg dosing units "
                        "(e.g., L-Thyroxin 75 \u00b5g 1-0-0-0 vs. Metoprololsuccinat 47,5 mg 1-0-1-0; "
                        "Fentanyl TTS 25 \u00b5g/h vs. Digoxin 0,25 mg)."
                    ),
                },
            ],
            "footer": f"{pat_id} | Synthetic Clinical OCR Training Record (0 Real Patient Data) | Page {idx + 1}",
        }

    if tmpl == 2:
        # German Arztbrief / Discharge Letter with Abbreviations, ICD-10-GM & Scores
        icds = rng.sample(_ICD10_BANK, 4)
        icd_bullets = [f"{code}: {desc_de}" for code, desc_de, _ in icds]
        med_pick = rng.sample(_MED_DRUGS, 4)
        med_rows = [[m["drug"], m["strength"], m["sched"], m["note_de"]] for m in med_pick]
        return {
            "pillar": "med_synth",
            "template_id": "med_discharge_de",
            "lang": "de",
            "doc_style": "clinical",
            "kicker": "SYNTHETISCHER ARZTBRIEF / ENTLASSUNGSBERICHT (MUSTERKLINIK, 0 PII)",
            "title": f"Entlassungsbericht Innere Medizin ({pat_id})",
            "subtitle": f"Fall-ID: {case_id} | Musterperson (Synthetisch) | Alter: {58 + (idx % 22)} J.",
            "blocks": [
                {"type": "section", "heading": "1. Diagnosen (ICD-10-GM)"},
                {"type": "bullets", "items": icd_bullets},
                {"type": "section", "heading": "2. Klinischer Verlauf & Befunde"},
                {
                    "type": "paragraph",
                    "text": (
                        f"Aufnahme bei AZ-Minderung und Belastungsdyspnoe ({nyha} NYHA). "
                        f"Befund: Patient in leicht reduziertem AZ, adipoeser EZ, Cor rhythmisch, "
                        f"Pulmo bds. belueftet, keine feuchten RGs, Abdomen weich o.B., keine Beinoedeme bds. "
                        f"V.a. infektgetriggerte Dekompensation bei Z.n. Vorhofflimmern (CHA2DS2-VASc {cha2ds2}, SOFA {sofa}, GCS {gcs}). "
                        f"Vitalwerte bei Entlassung: RR {rr_sys}/{rr_dia} mmHg, HF {hr}/min, AF 16/min, SpO2 {spo2} %."
                    ),
                },
                {
                    "type": "paragraph",
                    "text": (
                        f"Laborauszug: Hb 13,4 g/dL (12,0-16,0), CRP 48,2 mg/L ↑ (+), TSH 2,14 mIU/L, "
                        f"GFR (CKD-EPI) > 90 mL/min/1,73 m^2, HbA1c 6,8 % ↑ (+)."
                    ),
                },
                {
                    "type": "table",
                    "caption": "3. Entlassungsmedikation (inkl. \u00b5g/mg-Einheiten)",
                    "headers": ["Medikament", "Dosierung", "Einnahme", "Bemerkung"],
                    "rows": med_rows,
                },
            ],
            "footer": f"{pat_id} | Synthetischer Arztbrief ohne Echtdaten | Seite {idx + 1}",
        }

    if tmpl == 3:
        # Oncology Pathology & Tumor Board Summary with TNM Staging
        tnm = _TNM_BANK[k_page % len(_TNM_BANK)]
        lang = "de" if k_page % 2 == 1 else "en"
        ecog = k_page % 3
        ki67 = 15 + (k_page % 6) * 10
        nodes_pos = 1 + (k_page % 4)
        nodes_tot = 12 + (k_page % 7)
        tnm_custom = tnm if k_page % 3 == 0 else f"pT2a pN1({nodes_pos}/{nodes_tot}) cM0 L1 V0 R0 G{1 + (k_page % 3)}"
        bio_rows = [
            ["Estrogen Receptor (ER)", f"{80 + (k_page % 15)} % (IRS 12/12)", "Positive"],
            ["HER2 (IHC / ISH)", "Score 1+ (Ratio 1.1)", "Negative"],
            ["Ki-67 Proliferation", f"{ki67} %", "Intermediate/High"],
            ["PD-L1 (CPS / TPS)", f"CPS {5 + (k_page % 12)} / TPS {2 + (k_page % 8)} %", "Evaluated"],
            ["Mismatch Repair (MMR)", "MLH1/MSH2/MSH6/PMS2 intact", "pMMR / MSS"],
        ]
        return {
            "pillar": "med_synth",
            "template_id": "med_oncology_tnm_path",
            "lang": lang,
            "doc_style": "clinical",
            "kicker": "SYNTHETIC PATHOLOGY & TUMOR BOARD (0 PII)" if lang == "en" else "SYNTHETISCHES TUMORBOARD & PATHOLOGIE (0 ECHTDATEN)",
            "title": f"Histopathology & TNM Staging ({pat_id})",
            "subtitle": f"Case: {case_id} | ICD-10-GM: C50.4 / C18.7 | Performance: ECOG {ecog}",
            "meta_lines": [
                f"TNM Classification (UICC 8th ed.): {tnm_custom}",
                f"Performance & Risk Scores: ECOG {ecog}, GCS {gcs}, CHA2DS2-VASc {cha2ds2}, NYHA {nyha}",
            ],
            "blocks": [
                {
                    "type": "paragraph",
                    "text": (
                        f"Tumor Conference Note (Synthetic): Complete R0 resection confirmed; staging {tnm_custom}. "
                        f"Baseline labs: Hb 12,8 g/dL (12,0-16,0), CRP 14,6 mg/L ↑ (+), GFR (CKD-EPI) > 90 mL/min/1,73 m^2. "
                        f"Supportive regimen includes L-Thyroxin 75 \u00b5g 1-0-0-0, Filgrastim 300 \u00b5g s.c., and Dexamethason 4 mg."
                    ),
                },
                {
                    "type": "table",
                    "caption": "Immunohistochemistry & Biomarker Panel",
                    "headers": ["Marker", "Result", "Interpretation"],
                    "rows": bio_rows,
                },
            ],
            "footer": f"{pat_id} | Synthetic Pathology & TNM Training Sample | Page {idx + 1}",
        }

    # tmpl == 4: English ICU Clinical Summary & Mixed ug/mg Infusion Schedule
    lab_rows = [_make_lab_row(it, idx + j, comma=False, force_exact=(j < 4 and k_page % 3 == 0)) for j, it in enumerate(_LAB_BANK[:7])]
    ne_rate = round(0.04 + (idx % 6) * 0.02, 2)
    fent_rate = 25 + (idx % 3) * 25
    infusion_rows = [
        ["Norepinephrine (IV)", f"{ne_rate:.2f} \u00b5g/kg/min", "Continuous", "Titrate MAP >= 65 mmHg"],
        ["Fentanyl TTS", f"{fent_rate} \u00b5g/h", "q72h transdermal", "Strictly verify \u00b5g/h"],
        ["Levothyroxine", "100 \u00b5g", "1-0-0-0 PO/NG", "Morning fasting (\u00b5g!)"],
        ["Metoprolol succinate", "47.5 mg", "1-0-1-0 PO", "Hold if HR < 55/min"],
        ["Furosemide", "40 mg", "1-0-0-0 IV", "Strict fluid balance"],
    ]
    return {
        "pillar": "med_synth",
        "template_id": "med_icu_en",
        "lang": "en",
        "doc_style": "clinical",
        "kicker": "SYNTHETIC CRITICAL CARE & INTERNAL MEDICINE RECORD (0 REAL PATIENTS)",
        "title": f"ICU Progress & Medication Panel ({pat_id})",
        "subtitle": f"Case: {case_id} | Sample Patient (Synthetic) | Vitals: BP {rr_sys}/{rr_dia} mmHg, HR {hr}/min, SpO2 {spo2}%",
        "meta_lines": [
            f"Clinical Scores: SOFA {sofa} | GCS {gcs} | NYHA {nyha} | CHA2DS2-VASc {cha2ds2} | ICD-10: I10.00, E11.90, J44.10",
            f"Abbrev. Note: Z.n. / Hx stable coronary angiography o.B., V.a. resolving sepsis, bds. clear air entry.",
        ],
        "blocks": [
            {
                "type": "table",
                "caption": "Critical Care Laboratory Panel",
                "headers": ["Analyte", "Value", "Unit", "Ref. Range", "Flag"],
                "rows": lab_rows,
            },
            {
                "type": "table",
                "caption": "Infusion & Oral Schedule (\u00b5g/kg/min, \u00b5g, mg Disambiguation)",
                "headers": ["Medication", "Dose / Rate", "Schedule", "Clinical Note"],
                "rows": infusion_rows,
            },
        ],
        "footer": f"{pat_id} | Synthetic ICU Record (0 Real Patient Data) | Page {idx + 1}",
    }


# ---------------------------------------------------------------------------
# Scan Degradation & Single-Page TeX Compilation
# ---------------------------------------------------------------------------

def _resolve_tex_binaries(tex_engine: str) -> tuple[str, str]:
    pdftoppm = shutil.which("pdftoppm") or "/usr/bin/pdftoppm"
    if not Path(pdftoppm).is_file():
        raise FileNotFoundError(f"pdftoppm binary not found at {pdftoppm}")
    pref = "xelatex" if tex_engine == "xelatex" else "pdflatex"
    tex_bin = shutil.which(pref) or f"/usr/bin/{pref}"
    if not Path(tex_bin).is_file():
        alt_name = "pdflatex" if pref == "xelatex" else "xelatex"
        alt_bin = shutil.which(alt_name) or f"/usr/bin/{alt_name}"
        if Path(alt_bin).is_file():
            tex_bin = alt_bin
        else:
            raise FileNotFoundError(f"LaTeX compiler not found at {tex_bin}")
    return tex_bin, pdftoppm


def _compile_tex_single_page_png(
    tex_source: str,
    *,
    dpi: int = 200,
    tex_bin: str = "/usr/bin/pdflatex",
    pdftoppm_bin: str = "/usr/bin/pdftoppm",
) -> bytes:
    """Compile LaTeX source, assert exactly 1 PDF page, and return page-1 PNG bytes."""
    with tempfile.TemporaryDirectory(prefix="chem_bio_med_tex_") as td:
        td_p = Path(td)
        (td_p / "page.tex").write_text(tex_source, encoding="utf-8")
        res = subprocess.run(
            [tex_bin, "-interaction=nonstopmode", "-halt-on-error", "-no-shell-escape", "page.tex"],
            cwd=str(td_p),
            capture_output=True,
            text=True,
            timeout=35,
            check=False,
        )
        pdf_file = td_p / "page.pdf"
        if res.returncode != 0 or not pdf_file.is_file():
            raise RuntimeError(f"{Path(tex_bin).name} failed (rc={res.returncode}): {res.stdout[-500:]}")
        ppm = subprocess.run(
            [pdftoppm_bin, "-png", "-r", str(int(dpi)), "page.pdf", "outpage"],
            cwd=str(td_p),
            capture_output=True,
            text=True,
            timeout=35,
            check=False,
        )
        if ppm.returncode != 0:
            raise RuntimeError(f"pdftoppm failed (rc={ppm.returncode}): {ppm.stderr[-300:]}")
        pages = sorted(td_p.glob("outpage-*.png"))
        if len(pages) != 1:
            raise RuntimeError(f"Expected strictly 1 rendered PDF page, got {len(pages)}")
        return pages[0].read_bytes()


_JOURNAL_PROFILES = (
    "aged_journal_cream",
    "yellowed_archive_scan",
    "clean_offprint_microfilm",
    "bleedthrough_reprint",
)
_CLINICAL_PROFILES = (
    "clinic_flatbed_scan",
    "ward_laser_copy",
    "medical_chart_aged",
    "clinic_fax_200dpi",
)


def apply_scan_degradation(
    png_bytes: bytes,
    out_jpg: Path,
    *,
    profile: str,
    seed: int,
    bleed_ghost: Image.Image | None = None,
) -> tuple[int, int, str]:
    """Apply realistic journal/clinical scan degradation and save metadata-clean JPEG."""
    rng = random.Random(seed)
    with Image.open(io.BytesIO(png_bytes)) as raw_im:
        gray = raw_im.convert("L")
    w, h = gray.size

    if profile == "aged_journal_cream":
        paper_rgb = (242, 232, 206)
        ink_rgb = (28, 25, 22)
        skew = rng.uniform(-0.85, 0.85)
        blur_r = 0.28
        noise_alpha = 0.045
        gutter_strength = 0.14
        fox_count = 6
        jpeg_q = 86
    elif profile == "yellowed_archive_scan":
        paper_rgb = (236, 220, 184)
        ink_rgb = (35, 30, 24)
        skew = rng.uniform(-1.15, 1.15)
        blur_r = 0.36
        noise_alpha = 0.06
        gutter_strength = 0.20
        fox_count = 12
        jpeg_q = 84
    elif profile == "clean_offprint_microfilm":
        paper_rgb = (246, 242, 228)
        ink_rgb = (24, 22, 20)
        skew = rng.uniform(-0.45, 0.45)
        blur_r = 0.22
        noise_alpha = 0.03
        gutter_strength = 0.08
        fox_count = 3
        jpeg_q = 90
    elif profile == "bleedthrough_reprint":
        paper_rgb = (235, 221, 193)
        ink_rgb = (34, 30, 26)
        skew = rng.uniform(-1.05, 1.05)
        blur_r = 0.34
        noise_alpha = 0.055
        gutter_strength = 0.16
        fox_count = 9
        jpeg_q = 83
    elif profile == "clinic_flatbed_scan":
        paper_rgb = (249, 249, 247)
        ink_rgb = (20, 22, 26)
        skew = rng.uniform(-0.60, 0.60)
        blur_r = 0.18
        noise_alpha = 0.025
        gutter_strength = 0.04
        fox_count = 1
        jpeg_q = 91
    elif profile == "ward_laser_copy":
        paper_rgb = (244, 244, 241)
        ink_rgb = (24, 24, 24)
        skew = rng.uniform(-0.85, 0.85)
        blur_r = 0.26
        noise_alpha = 0.038
        gutter_strength = 0.07
        fox_count = 2
        jpeg_q = 86
    elif profile == "medical_chart_aged":
        paper_rgb = (244, 237, 218)
        ink_rgb = (28, 26, 24)
        skew = rng.uniform(-0.75, 0.75)
        blur_r = 0.25
        noise_alpha = 0.04
        gutter_strength = 0.10
        fox_count = 3
        jpeg_q = 87
    else:  # clinic_fax_200dpi
        paper_rgb = (245, 247, 245)
        ink_rgb = (22, 24, 25)
        skew = rng.uniform(-0.70, 0.70)
        blur_r = 0.28
        noise_alpha = 0.042
        gutter_strength = 0.05
        fox_count = 2
        jpeg_q = 82

    if blur_r > 0.0:
        gray = gray.filter(ImageFilter.GaussianBlur(radius=blur_r))

    lut_r = [int(ink_rgb[0] + (paper_rgb[0] - ink_rgb[0]) * (i / 255.0)) for i in range(256)]
    lut_g = [int(ink_rgb[1] + (paper_rgb[1] - ink_rgb[1]) * (i / 255.0)) for i in range(256)]
    lut_b = [int(ink_rgb[2] + (paper_rgb[2] - ink_rgb[2]) * (i / 255.0)) for i in range(256)]
    tinted = Image.merge("RGB", (gray.point(lut_r), gray.point(lut_g), gray.point(lut_b)))

    noise = Image.effect_noise((w, h), 16.0).convert("RGB")
    tinted = Image.blend(tinted, noise, noise_alpha)

    if bleed_ghost is not None:
        ghost_l = (
            bleed_ghost.resize((w, h), Image.Resampling.BILINEAR)
            .transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            .filter(ImageFilter.GaussianBlur(radius=0.8))
        )
        ghost_tint = Image.merge(
            "RGB",
            (
                ghost_l.point(lambda p: int(242 + (p / 255.0) * 13)),
                ghost_l.point(lambda p: int(237 + (p / 255.0) * 18)),
                ghost_l.point(lambda p: int(228 + (p / 255.0) * 27)),
            ),
        )
        tinted = ImageChops.multiply(tinted, ghost_tint)

    if gutter_strength > 0.01:
        on_left = (seed % 2 == 0)
        gutter_w = max(20, int(w * 0.11))
        strip = Image.new("L", (w, 1), 255)
        for x in range(gutter_w):
            frac = 1.0 - (x / float(gutter_w))
            shade = int(255 * (1.0 - gutter_strength * (frac * frac)))
            px = x if on_left else (w - 1 - x)
            strip.putpixel((px, 0), max(165, min(255, shade)))
        gutter_mask = strip.resize((w, h), Image.Resampling.NEAREST).convert("RGB")
        tinted = ImageChops.multiply(tinted, gutter_mask)

    if fox_count > 0:
        draw = ImageDraw.Draw(tinted)
        for _ in range(fox_count):
            fx = rng.randint(12, max(13, w - 13))
            fy = rng.randint(12, max(13, h - 13))
            rad = rng.randint(1, 2)
            col = (
                max(140, paper_rgb[0] - rng.randint(25, 55)),
                max(125, paper_rgb[1] - rng.randint(25, 60)),
                max(105, paper_rgb[2] - rng.randint(30, 65)),
            )
            draw.ellipse((fx - rad, fy - rad, fx + rad, fy + rad), fill=col)

    if abs(skew) > 0.05:
        tinted = tinted.rotate(skew, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=paper_rgb)

    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    tinted.save(buf, format="JPEG", quality=jpeg_q, optimize=True)
    data = buf.getvalue()
    out_jpg.write_bytes(data)
    return int(w), int(h), _sha256_bytes(data)


# ---------------------------------------------------------------------------
# Disjoint Corpus Builder Across All 3 Rendered Pillars
# ---------------------------------------------------------------------------

def build_rendered_pillar(
    out_dir: Path,
    *,
    pillar: str,
    count: int,
    eval_ratio: float,
    dpi: int,
    seed: int,
    tex_bin: str,
    pdftoppm_bin: str,
    workers: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compile & degrade `count` distinct pages for `pillar` and return disjoint (train, eval)."""
    if count <= 0:
        return [], []

    rng = random.Random(seed)
    gen_fn = {
        "chem": _generate_chem_page_spec,
        "bio_gen": _generate_bio_gen_page_spec,
        "med_synth": _generate_med_synth_page_spec,
    }[pillar]

    specs: list[tuple[int, dict[str, Any], str, str, str]] = []
    seen_md_hashes: set[str] = set()
    attempt = 0
    while len(specs) < count:
        spec = gen_fn(attempt, rng)
        attempt += 1
        tex_src, md_gt = _assemble_document(spec)
        txt_hash = _normalize_text_sha256(md_gt)
        if txt_hash in seen_md_hashes:
            continue
        seen_md_hashes.add(txt_hash)
        idx_num = len(specs)
        profiles = _CLINICAL_PROFILES if pillar == "med_synth" else _JOURNAL_PROFILES
        prof = profiles[idx_num % len(profiles)]
        specs.append((idx_num, spec, tex_src, md_gt, prof))
        if attempt > count * 8:
            raise RuntimeError(f"Unable to reach {count} unique specs for pillar={pillar}")

    img_dir = out_dir / pillar / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    first_png: bytes | None = None
    second_png: bytes | None = None
    ghost_for_zero: Image.Image | None = None
    ghost_for_rest: Image.Image | None = None
    if len(specs) > 4:
        first_png = _compile_tex_single_page_png(
            specs[0][2],
            dpi=dpi,
            tex_bin=tex_bin,
            pdftoppm_bin=pdftoppm_bin,
        )
        second_png = _compile_tex_single_page_png(
            specs[1][2],
            dpi=dpi,
            tex_bin=tex_bin,
            pdftoppm_bin=pdftoppm_bin,
        )
        with Image.open(io.BytesIO(first_png)) as gim0:
            ghost_for_rest = gim0.convert("L")
        with Image.open(io.BytesIO(second_png)) as gim1:
            ghost_for_zero = gim1.convert("L")

    def _render_one(item: tuple[int, dict[str, Any], str, str, str]) -> dict[str, Any]:
        idx_num, spec, tex_src, md_gt, prof = item
        if idx_num == 0 and first_png is not None:
            png_bytes = first_png
        elif idx_num == 1 and second_png is not None:
            png_bytes = second_png
        else:
            png_bytes = _compile_tex_single_page_png(
                tex_src,
                dpi=dpi,
                tex_bin=tex_bin,
                pdftoppm_bin=pdftoppm_bin,
            )
        rel_img = f"{pillar}/images/{pillar}_{idx_num + 1:04d}.jpg"
        out_jpg = out_dir / rel_img
        if prof in ("aged_journal_cream", "yellowed_archive_scan", "bleedthrough_reprint", "medical_chart_aged"):
            use_ghost = ghost_for_zero if idx_num == 0 else ghost_for_rest
        else:
            use_ghost = None
        w, h, img_sha = apply_scan_degradation(
            png_bytes,
            out_jpg,
            profile=prof,
            seed=seed * 1009 + idx_num,
            bleed_ghost=use_ghost,
        )
        return {
            "id": f"{pillar}_{idx_num + 1:04d}",
            "pillar": pillar,
            "template_id": str(spec["template_id"]),
            "lang": str(spec["lang"]),
            "image": rel_img,
            "width": w,
            "height": h,
            "image_sha256": img_sha,
            "text_sha256": _normalize_text_sha256(md_gt),
            "degradation_profile": prof,
            "license": "Synthetic-Public-Scientific-0PII",
            "pii_status": "verified_zero_pii",
            "markdown_latex": md_gt,
        }

    records: list[dict[str, Any]] = []
    max_w = max(1, min(int(workers), len(specs)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_w) as pool:
        futs = [pool.submit(_render_one, it) for it in specs]
        for fut in concurrent.futures.as_completed(futs):
            records.append(fut.result())

    records.sort(key=lambda r: r["id"])

    # Stratified disjoint 80/20 split by template_id so every template style appears in eval
    eval_target = max(1, int(round(len(records) * eval_ratio))) if (len(records) >= 2 and eval_ratio > 0) else 0
    by_tmpl: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_tmpl.setdefault(rec["template_id"], []).append(rec)

    eval_ids: set[str] = set()
    tmpl_keys = sorted(by_tmpl.keys())
    # Interleave picking last items per template deterministically
    pick_idx = 0
    while len(eval_ids) < eval_target:
        progressed = False
        for tk in tmpl_keys:
            bucket = by_tmpl[tk]
            pos = len(bucket) - 1 - (pick_idx // len(tmpl_keys))
            if pos >= 1:  # keep at least 1 in train per template
                cand = bucket[pos]
                if cand["id"] not in eval_ids:
                    eval_ids.add(cand["id"])
                    progressed = True
                    if len(eval_ids) >= eval_target:
                        break
        pick_idx += len(tmpl_keys)
        if not progressed:
            break
    if len(eval_ids) < eval_target:
        for rec in reversed(records):
            if rec["id"] not in eval_ids and len(records) - len(eval_ids) > 1:
                eval_ids.add(rec["id"])
                if len(eval_ids) >= eval_target:
                    break

    train_rows = [r for r in records if r["id"] not in eval_ids]
    eval_rows = [r for r in records if r["id"] in eval_ids]
    return train_rows, eval_rows


# ---------------------------------------------------------------------------
# Optional Legal Public Open-API Probes (PubChem US-Gov PD / PMC OA CC-BY / BHL)
# ---------------------------------------------------------------------------

_PUBCHEM_COMPOUNDS: tuple[str, ...] = (
    "aspirin",
    "caffeine",
    "glucose",
    "cisplatin",
    "penicillin G",
    "paracetamol",
    "adenosine",
    "cholesterol",
    "ibuprofen",
    "dopamine",
)


def probe_public_chemistry_apis(
    out_dir: Path,
    *,
    target_count: int,
    offline: bool,
    probe_log: dict[str, Any],
) -> list[dict[str, Any]]:
    """Politely probe NIH/NLM PubChem PUG REST (US-Gov PD) and HF DECIMER/USPTO metadata."""
    rows: list[dict[str, Any]] = []
    if offline or target_count <= 0:
        probe_log["chem_public_probes"] = "skipped_offline_or_zero"
        return rows

    client = _PoliteHttpClient(min_interval_s=0.35, timeout_s=15.0)
    probe_dir = out_dir / "chem" / "probes"
    probe_dir.mkdir(parents=True, exist_ok=True)
    ok_count = 0

    for comp in _PUBCHEM_COMPOUNDS:
        if len(rows) >= target_count:
            break
        q = urllib.parse.quote(comp)
        prop_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{q}/property/IUPACName,MolecularFormula,MolecularWeight,ConnectivitySMILES/JSON"
        png_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{q}/PNG?image_size=450x450"
        try:
            pjson = client.fetch_json(prop_url)
            props = pjson["PropertyTable"]["Properties"][0]
            raw_png = client.fetch_bytes(png_url, max_bytes=2 * 1024 * 1024)
            with Image.open(io.BytesIO(raw_png)) as im:
                rgb = im.convert("RGB")
                slug = re.sub(r"[^a-z0-9]+", "_", comp.lower()).strip("_")
                rel_path = f"chem/probes/pubchem_{slug}.png"
                clean_buf = io.BytesIO()
                rgb.save(clean_buf, format="PNG", optimize=True)
                clean_bytes = clean_buf.getvalue()
                (out_dir / rel_path).write_bytes(clean_bytes)
                rows.append({
                    "source": "PubChem_NIH_PUG_REST",
                    "license": "US_Gov_Public_Domain",
                    "compound": comp,
                    "cid": int(props["CID"]),
                    "molecular_formula": _clean_no_dash(str(props.get("MolecularFormula", ""))),
                    "iupac_name": _clean_no_dash(str(props.get("IUPACName", ""))),
                    "smiles": _clean_no_dash(str(props.get("ConnectivitySMILES", ""))),
                    "image": rel_path,
                    "width": rgb.width,
                    "height": rgb.height,
                    "sha256": _sha256_bytes(clean_bytes),
                    "url": png_url,
                })
                ok_count += 1
        except Exception as exc:
            probe_log.setdefault("chem_probe_errors", []).append(f"pubchem:{comp}:{type(exc).__name__}")

    # Optional non-blocking HF Datasets-Server probe for open DECIMER / USPTO reaction schemas
    hf_candidates = ("Kohulan/DECIMER", "yujieq/USPTO")
    hf_checked: dict[str, str] = {}
    for ds in hf_candidates:
        try:
            info = client.fetch_json(f"https://datasets-server.huggingface.co/is-valid?dataset={urllib.parse.quote(ds)}")
            hf_checked[ds] = str(info.get("viewer", False))
        except Exception as exc:
            hf_checked[ds] = f"unavailable:{type(exc).__name__}"

    probe_log["chem_pubchem_fetched"] = ok_count
    probe_log["chem_hf_dataset_probe"] = hf_checked
    return rows


def probe_public_bio_scans(
    out_dir: Path,
    *,
    target_count: int,
    offline: bool,
    probe_log: dict[str, Any],
) -> list[dict[str, Any]]:
    """Politely fetch CC-BY EuropePMC OA citations + pre-1925 BHL public-domain book page scans."""
    rows: list[dict[str, Any]] = []
    if offline or target_count <= 0:
        probe_log["bio_public_scans"] = "skipped_offline_or_zero"
        return rows

    client = _PoliteHttpClient(min_interval_s=0.45, timeout_s=18.0)
    scan_dir = out_dir / "bio_gen" / "real_scans"
    scan_dir.mkdir(parents=True, exist_ok=True)
    pdftoppm_bin = shutil.which("pdftoppm") or "/usr/bin/pdftoppm"

    # 1. Biodiversity Heritage Library (Internet Archive) verified pre-1925 public-domain scans
    bhl_fetched = 0
    try:
        ia_q = urllib.parse.quote("collection:biodiversity AND mediatype:texts AND date:[1870 TO 1922] AND (genetics OR botany OR anatomy)")
        search_url = (
            f"https://archive.org/advancedsearch.php?q={ia_q}"
            "&fl[]=identifier,title,creator,date,licenseurl&rows=8&page=1&output=json"
        )
        sjson = client.fetch_json(search_url)
        docs = sjson.get("response", {}).get("docs", [])
        for doc in docs:
            if len(rows) >= max(1, target_count // 2):
                break
            ident = str(doc.get("identifier", "")).strip()
            if not ident or not re.fullmatch(r"[A-Za-z0-9._-]+", ident):
                continue
            date_str = str(doc.get("date", ""))
            m_yr = re.search(r"\b(1[6-9]\d{2}|20[0-2]\d)\b", date_str)
            year = int(m_yr.group(1)) if m_yr else 9999
            if year > _MAX_YEAR_US_PUBLIC_DOMAIN:
                continue
            try:
                manifest = client.fetch_json(f"https://iiif.archive.org/iiif/{ident}/manifest.json")
                seqs = manifest.get("sequences", [])
                canvases = seqs[0].get("canvases", []) if seqs else []
                if len(canvases) < 12:
                    continue
                pick_idx = min(len(canvases) - 1, 14)
                img_svc = canvases[pick_idx].get("images", [{}])[0].get("resource", {}).get("service", {}).get("@id", "")
                if not img_svc:
                    continue
                img_url = img_svc.rstrip("/") + "/full/1100,/0/default.jpg"
                raw_img = client.fetch_bytes(img_url, max_bytes=8 * 1024 * 1024)
                with Image.open(io.BytesIO(raw_img)) as im:
                    rgb = im.convert("RGB")
                    rel_path = f"bio_gen/real_scans/bhl_{ident}_p{pick_idx}.jpg"
                    buf = io.BytesIO()
                    rgb.save(buf, format="JPEG", quality=85, optimize=True)
                    data = buf.getvalue()
                    (out_dir / rel_path).write_bytes(data)
                    rows.append({
                        "source": "BHL_InternetArchive_IIIF",
                        "license": "Public_Domain_Pre1925",
                        "identifier": ident,
                        "title": _clean_no_dash(str(doc.get("title", "")))[:160],
                        "year": year,
                        "image": rel_path,
                        "width": rgb.width,
                        "height": rgb.height,
                        "sha256": _sha256_bytes(data),
                        "url": img_url,
                    })
                    bhl_fetched += 1
            except Exception as exc:
                probe_log.setdefault("bio_bhl_errors", []).append(f"{ident}:{type(exc).__name__}")
    except Exception as exc:
        probe_log["bio_bhl_search_error"] = f"{type(exc).__name__}"

    # 2. Europe PMC CC-BY Open-Access PDF interior page sample (via official EuropePMC + NCBI OA service)
    pmc_fetched = 0
    if Path(pdftoppm_bin).is_file() and len(rows) < target_count:
        try:
            epmc_q = urllib.parse.quote('OPEN_ACCESS:Y AND LICENSE:"cc by" AND (BRCA1 OR TP53 OR karyotype)')
            epmc_url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query={epmc_q}&format=json&pageSize=6&resultType=lite"
            ej = client.fetch_json(epmc_url)
            results = ej.get("resultList", {}).get("result", [])
            for item in results:
                if len(rows) >= target_count or pmc_fetched >= max(2, target_count // 2):
                    break
                pmcid = str(item.get("pmcid", "")).strip()
                if not pmcid.startswith("PMC"):
                    continue
                try:
                    oa_xml = client.fetch_bytes(
                        f"https://pmc.ncbi.nlm.nih.gov/api/oa/oa.fcgi?id={urllib.parse.quote(pmcid)}",
                        max_bytes=512 * 1024,
                    )
                    root = ET.fromstring(oa_xml)
                    pdf_href = None
                    for link in root.findall(".//link"):
                        if link.attrib.get("format") == "pdf" and link.attrib.get("href"):
                            href = link.attrib["href"]
                            if href.startswith("ftp://ftp.ncbi.nlm.nih.gov/"):
                                href = "https://ftp.ncbi.nlm.nih.gov/" + href[len("ftp://ftp.ncbi.nlm.nih.gov/"):]
                            pdf_href = href
                            break
                    if not pdf_href or not pdf_href.startswith("https://"):
                        continue
                    pdf_bytes = client.fetch_bytes(pdf_href, max_bytes=_MAX_PDF_BYTES)
                    with tempfile.TemporaryDirectory(prefix="pmc_oa_") as td:
                        td_p = Path(td)
                        pdf_p = td_p / "art.pdf"
                        pdf_p.write_bytes(pdf_bytes)
                        ppm = subprocess.run(
                            [pdftoppm_bin, "-png", "-r", "150", "-f", "2", "-l", "2", "-singlefile", "art.pdf", "p2"],
                            cwd=str(td_p),
                            capture_output=True,
                            timeout=25,
                            check=False,
                        )
                        p2 = td_p / "p2.png"
                        if ppm.returncode == 0 and p2.is_file():
                            with Image.open(p2) as pim:
                                rgb = pim.convert("RGB")
                                rgb.thumbnail((1400, 1800), Image.Resampling.LANCZOS)
                                rel_path = f"bio_gen/real_scans/pmc_{pmcid}_p2.jpg"
                                buf = io.BytesIO()
                                rgb.save(buf, format="JPEG", quality=86, optimize=True)
                                data = buf.getvalue()
                                (out_dir / rel_path).write_bytes(data)
                                rows.append({
                                    "source": "EuropePMC_NCBI_OA",
                                    "license": "CC-BY",
                                    "pmcid": pmcid,
                                    "title": _clean_no_dash(str(item.get("title", "")))[:160],
                                    "image": rel_path,
                                    "width": rgb.width,
                                    "height": rgb.height,
                                    "sha256": _sha256_bytes(data),
                                    "url": pdf_href,
                                })
                                pmc_fetched += 1
                except Exception as exc:
                    probe_log.setdefault("bio_pmc_errors", []).append(f"{pmcid}:{type(exc).__name__}")
        except Exception as exc:
            probe_log["bio_pmc_search_error"] = f"{type(exc).__name__}"

    probe_log["bio_bhl_fetched"] = bhl_fetched
    probe_log["bio_pmc_oa_fetched"] = pmc_fetched
    return rows


# ---------------------------------------------------------------------------
# 2x2 Visual Contact Sheet (Clean PNG, 0 Metadata Chunks)
# ---------------------------------------------------------------------------

def build_preview_contact_sheet(out_dir: Path, all_rows: Sequence[Mapping[str, Any]]) -> Path:
    """Build 2x2 contact sheet: Chem | Genetics/HGVS // Biology/Alignment | Clinical Synth."""
    def _pick(predicate: Any) -> Mapping[str, Any] | None:
        for r in all_rows:
            if predicate(r):
                return r
        return None

    picks = [
        ("1. Chemistry (Chem/Eq/NMR/Complex)", _pick(lambda r: r["pillar"] == "chem")),
        ("2. Genetics (HGVS / ISCN Karyotype)", _pick(lambda r: r["pillar"] == "bio_gen" and r["template_id"] in ("bio_hgvs_variant_panel", "bio_cytogenetics_iscn"))),
        ("3. Biology (Alignment / Bioassay Stats)", _pick(lambda r: r["pillar"] == "bio_gen" and r["template_id"] in ("bio_sequence_alignment", "bio_bioassay_microbiology", "bio_survival_epidemiology"))),
        ("4. Synthetic Clinical (Lab / ug vs mg)", _pick(lambda r: r["pillar"] == "med_synth")),
    ]
    # Fallback fill if e.g. self-test only ran subset
    for i, (lbl, rec) in enumerate(picks):
        if rec is None and all_rows:
            picks[i] = (lbl, all_rows[i % len(all_rows)])

    cell_w, cell_h = 760, 1020
    pad = 24
    hdr_h = 34
    canvas = Image.new("RGB", (pad * 3 + cell_w * 2, pad * 3 + (cell_h + hdr_h) * 2), (244, 244, 242))
    draw = ImageDraw.Draw(canvas)

    coords = [
        (pad, pad),
        (pad * 2 + cell_w, pad),
        (pad, pad * 2 + cell_h + hdr_h),
        (pad * 2 + cell_w, pad * 2 + cell_h + hdr_h),
    ]
    for (x0, y0), (label, rec) in zip(coords, picks):
        draw.rectangle((x0, y0, x0 + cell_w, y0 + hdr_h), fill=(36, 44, 58))
        draw.text((x0 + 12, y0 + 9), _clean_no_dash(label), fill=(248, 250, 252))
        if rec is not None:
            img_p = out_dir / str(rec["image"])
            with Image.open(img_p) as im:
                tile = im.convert("RGB")
                tile.thumbnail((cell_w - 8, cell_h - 8), Image.Resampling.LANCZOS)
                frame = Image.new("RGB", (cell_w, cell_h), (255, 255, 255))
                ox = (cell_w - tile.width) // 2
                oy = (cell_h - tile.height) // 2
                frame.paste(tile, (ox, oy))
                canvas.paste(frame, (x0, y0 + hdr_h))
        draw.rectangle((x0, y0, x0 + cell_w, y0 + hdr_h + cell_h), outline=(120, 128, 140), width=2)

    out_png = out_dir / "preview_chem_bio_gen_med.png"
    buf = io.BytesIO()
    canvas.save(buf, format="PNG", optimize=True)
    out_png.write_bytes(buf.getvalue())
    return out_png


# ---------------------------------------------------------------------------
# End-to-End Orchestrator
# ---------------------------------------------------------------------------

def run_dataset_build(
    out_dir: Path,
    *,
    chem_count: int = 100,
    bio_gen_count: int = 100,
    med_synth_count: int = 100,
    chem_probe_count: int = 10,
    bio_probe_count: int = 8,
    eval_ratio: float = 0.20,
    dpi: int = 200,
    seed: int = 42,
    tex_engine: str = "pdflatex",
    workers: int = 4,
    offline: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    tex_bin, pdftoppm_bin = _resolve_tex_binaries(tex_engine)
    total_rendered = int(chem_count) + int(bio_gen_count) + int(med_synth_count)

    if dry_run:
        return {
            "dry_run": True,
            "out_dir": str(out_dir),
            "tex_bin": tex_bin,
            "pdftoppm_bin": pdftoppm_bin,
            "chem_count": chem_count,
            "bio_gen_count": bio_gen_count,
            "med_synth_count": med_synth_count,
            "total_rendered": total_rendered,
            "chem_probe_count": 0 if offline else chem_probe_count,
            "bio_probe_count": 0 if offline else bio_probe_count,
            "eval_ratio": eval_ratio,
            "dpi": dpi,
            "estimated_mib": round(total_rendered * 0.35, 1),
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    probe_log: dict[str, Any] = {}

    chem_train, chem_eval = build_rendered_pillar(
        out_dir,
        pillar="chem",
        count=chem_count,
        eval_ratio=eval_ratio,
        dpi=dpi,
        seed=seed + 101,
        tex_bin=tex_bin,
        pdftoppm_bin=pdftoppm_bin,
        workers=workers,
    )
    bio_train, bio_eval = build_rendered_pillar(
        out_dir,
        pillar="bio_gen",
        count=bio_gen_count,
        eval_ratio=eval_ratio,
        dpi=dpi,
        seed=seed + 202,
        tex_bin=tex_bin,
        pdftoppm_bin=pdftoppm_bin,
        workers=workers,
    )
    med_train, med_eval = build_rendered_pillar(
        out_dir,
        pillar="med_synth",
        count=med_synth_count,
        eval_ratio=eval_ratio,
        dpi=dpi,
        seed=seed + 303,
        tex_bin=tex_bin,
        pdftoppm_bin=pdftoppm_bin,
        workers=workers,
    )

    train_rows = chem_train + bio_train + med_train
    eval_rows = chem_eval + bio_eval + med_eval

    # Strict disjointness enforcement across image hashes, text hashes, and raw markdown_latex
    train_imgs = {r["image_sha256"] for r in train_rows}
    eval_imgs = {r["image_sha256"] for r in eval_rows}
    train_txts = {r["text_sha256"] for r in train_rows}
    eval_txts = {r["text_sha256"] for r in eval_rows}
    train_mds = {r["markdown_latex"] for r in train_rows}
    eval_mds = {r["markdown_latex"] for r in eval_rows}
    disjoint_ok = (
        not (train_imgs & eval_imgs)
        and not (train_txts & eval_txts)
        and not (train_mds & eval_mds)
    )
    if not disjoint_ok:
        raise RuntimeError("Train/eval disjointness check failed!")

    _write_jsonl_strict(out_dir / "train.jsonl", train_rows)
    _write_jsonl_strict(out_dir / "eval.jsonl", eval_rows)

    chem_probes = probe_public_chemistry_apis(
        out_dir, target_count=chem_probe_count, offline=offline, probe_log=probe_log
    )
    _write_jsonl_strict(out_dir / "chem" / "public_probes_manifest.jsonl", chem_probes)

    bio_scans = probe_public_bio_scans(
        out_dir, target_count=bio_probe_count, offline=offline, probe_log=probe_log
    )
    _write_jsonl_strict(out_dir / "bio_gen" / "public_scans_manifest.jsonl", bio_scans)

    preview_path = build_preview_contact_sheet(out_dir, train_rows + eval_rows)

    # Hygiene & PII verification across generated files
    hygiene_findings: list[str] = []
    hygiene_findings.extend(_audit_png_clean(preview_path))
    for jpath in (out_dir / "train.jsonl", out_dir / "eval.jsonl"):
        hygiene_findings.extend(_audit_text_clean(jpath.read_text(encoding="utf-8"), context=jpath.name))
    if hygiene_findings:
        raise RuntimeError(f"Hygiene audit failed: {hygiene_findings[:5]}")

    total_mib = round(_dir_bytes_used(out_dir) / (1024.0 * 1024.0), 2)
    if total_mib > _DISK_CAP_MIB_DEFAULT:
        raise RuntimeError(f"Dataset size {total_mib} MiB exceeds safety cap {_DISK_CAP_MIB_DEFAULT} MiB")

    pillar_counts = {
        "chem": {"train": len(chem_train), "eval": len(chem_eval), "total": len(chem_train) + len(chem_eval)},
        "bio_gen": {"train": len(bio_train), "eval": len(bio_eval), "total": len(bio_train) + len(bio_eval)},
        "med_synth": {"train": len(med_train), "eval": len(med_eval), "total": len(med_train) + len(med_eval)},
    }
    summary = {
        "schema_version": "1.0.0",
        "dataset": "chem_bio_gen_med_ocr",
        "out_dir": str(out_dir),
        "pillar_counts": pillar_counts,
        "train_count": len(train_rows),
        "eval_count": len(eval_rows),
        "disjoint_sha256_verified": disjoint_ok,
        "chem_public_probes_count": len(chem_probes),
        "bio_public_scans_count": len(bio_scans),
        "probe_log": probe_log,
        "preview_png": str(preview_path),
        "hygiene_findings": 0,
        "pii_status": "verified_zero_pii",
        "total_size_mib": total_mib,
    }
    (out_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


# ---------------------------------------------------------------------------
# Fast Local Self-Test (< 10s)
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    """Fast self-test: checks all 15 templates in-memory and renders 7 pages across all pillars (<10s)."""
    t0 = time.perf_counter()
    assert _inline_to_tex("BRCA1 p.Gln1756Profs*74 and " + _italic("Escherichia coli")) == r"BRCA1 p.Gln1756Profs*74 and \textit{Escherichia coli}"
    assert _inline_to_md("75 \u00b5g & " + _italic("BRCA1")) == "75 \u00b5g & *BRCA1*"
    assert _tex_escape_plain("75 \u00b5g 100%") == r"75 \textmu{}g 100\%"

    # Fast in-memory check over all 5 template families of every pillar
    mem_rng = random.Random(42)
    mem_md: list[str] = []
    for gen_fn in (_generate_chem_page_spec, _generate_bio_gen_page_spec, _generate_med_synth_page_spec):
        for k in range(5):
            spec = gen_fn(k, mem_rng)
            tex_s, md_s = _assemble_document(spec)
            assert tex_s and md_s
            assert not _audit_text_clean(md_s, context="selftest_mem")
            mem_md.append(md_s)
    all_mem_txt = "\n".join(mem_md)
    for required_tok in (
        r"\rightleftharpoons",
        r"^{14}_{6}\text{C}",
        r"[\text{Co}(\text{NH}_3)_6]\text{Cl}_3",
        "BRCA1",
        "c.5266dupC",
        "t(9;22)(q34;q11)",
        "*Escherichia coli*",
        "IC_{50}",
        "PAT-SYNTH-",
        "L-Thyroxin 75 \u00b5g",
        "47,5 mg",
        "GFR (CKD-EPI)",
        "pT2a pN1",
    ):
        assert required_tok in all_mem_txt, f"Missing expected domain token: {required_tok}"

    # Real pdflatex + pdftoppm + scan degradation + disjointness + 2x2 preview check
    with tempfile.TemporaryDirectory(prefix="chem_bio_med_selftest_") as td:
        td_p = Path(td)
        summary = run_dataset_build(
            td_p,
            chem_count=2,
            bio_gen_count=3,
            med_synth_count=2,
            chem_probe_count=0,
            bio_probe_count=0,
            eval_ratio=0.20,
            dpi=120,
            seed=42,
            workers=7,
            offline=True,
        )
        assert summary["disjoint_sha256_verified"] is True
        assert summary["train_count"] == 4
        assert summary["eval_count"] == 3
        assert summary["hygiene_findings"] == 0
        for jp in ("train.jsonl", "eval.jsonl"):
            rows = [json.loads(ln) for ln in (td_p / jp).read_text(encoding="utf-8").splitlines() if ln]
            assert rows
            for r in rows:
                assert (td_p / r["image"]).is_file()

        prev = td_p / "preview_chem_bio_gen_med.png"
        assert prev.is_file() and not _audit_png_clean(prev)

    dt = time.perf_counter() - t0
    print(f"[SELF-TEST PASS] 15 templates validated + 7 rendered pages (chem/bio_gen/med_synth), 0 PII, 0 dashes, disjoint 4/3 OK in {dt:.2f}s")
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Build 100% PII-free Life-Science (Chem, Bio/Genetics) & Synthetic Clinical OCR dataset."
    )
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help=f"Dataset output directory (default: {DEFAULT_OUT_DIR})")
    ap.add_argument("--chem-count", type=int, default=100, help="Rendered chemistry pages (default: 100)")
    ap.add_argument("--bio-gen-count", type=int, default=100, help="Rendered biology & genetics pages (default: 100)")
    ap.add_argument("--med-synth-count", type=int, default=100, help="Rendered 100%% synthetic clinical pages (default: 100)")
    ap.add_argument("--chem-probe-count", type=int, default=10, help="Optional PubChem US-Gov PD structure probes (default: 10)")
    ap.add_argument("--bio-probe-count", type=int, default=8, help="Optional PMC OA / BHL open-license sample scans (default: 8)")
    ap.add_argument("--count", type=int, default=None, help="Uniform override count per rendered pillar")
    ap.add_argument("--eval-ratio", type=float, default=0.20, help="Eval split fraction (default: 0.20)")
    ap.add_argument("--dpi", type=int, default=200, help="pdftoppm render DPI (default: 200)")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    ap.add_argument("--tex-engine", choices=["pdflatex", "xelatex"], default="pdflatex", help="LaTeX compiler (default: pdflatex)")
    ap.add_argument("--workers", type=int, default=4, help="Parallel compile/degrade workers (default: 4)")
    ap.add_argument("--offline", action="store_true", help="Skip optional public API probes")
    ap.add_argument("--dry-run", action="store_true", help="Validate TeX binaries and print build plan")
    ap.add_argument("--self-test", action="store_true", help="Run fast offline self-test (<10s)")
    return ap.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    c_n = int(args.count) if args.count is not None else int(args.chem_count)
    b_n = int(args.count) if args.count is not None else int(args.bio_gen_count)
    m_n = int(args.count) if args.count is not None else int(args.med_synth_count)

    res = run_dataset_build(
        Path(args.out_dir),
        chem_count=c_n,
        bio_gen_count=b_n,
        med_synth_count=m_n,
        chem_probe_count=int(args.chem_probe_count),
        bio_probe_count=int(args.bio_probe_count),
        eval_ratio=float(args.eval_ratio),
        dpi=int(args.dpi),
        seed=int(args.seed),
        tex_engine=str(args.tex_engine),
        workers=int(args.workers),
        offline=bool(args.offline),
        dry_run=bool(args.dry_run),
    )
    print(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
