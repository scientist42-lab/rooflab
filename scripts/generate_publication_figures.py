#!/usr/bin/env python3
"""Generate 4 consolidated publication-grade scientific figures for orion-opt-lab.

Aesthetic & Methodological Contract:
  - Rougier, Droettboom & Bourne (2014) "Ten Simple Rules for Better Figures"
    (PLOS Comput Biol 10(9): e1003833)
  - Gilles Castel (castel.dev) LaTeX / TikZ minimalist vector grammar:
    serif typography + STIX math, standardized 0.55 / 0.85 / 1.50 pt strokes,
    monochrome-first architecture with a restrained colorblind-safe 3-accent
    scholarly palette paired with distinct markers, line styles, and hatches
    for 100% grayscale print legibility.

Outputs (300 DPI optimized PNG with zero text metadata chunks + vector SVG):
  1. fig1_orion_architecture_and_throughput.{png,svg}
  2. fig2_system_model_v33_physics_and_validation.{png,svg}
  3. fig3_moe_cache_and_speculation_economics.{png,svg}
  4. fig4_long_context_and_hardware_tradeoffs.{png,svg}

Runs 100% offline out-of-the-box from frozen verified benchmark snapshots and
live orion_opt_lab physics modules, and optionally auto-ingests live JSONs from
--data-dir (or ORION_DATA_DIR) when present:
  - w5_11_longctx_fa_ab.json
  - opus_audit_context_ladder.json
  - opus_audit_vendor_probe.json
  - l3_l5_real_showdown.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence

# Ensure Matplotlib cache directory is always writable in sandboxed environments.
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mpl_orion_pub"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402
from PIL import Image, PngImagePlugin  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orion_opt_lab import instruction_roofline as ir  # noqa: E402

# =============================================================================
# 1. CASTEL + ROUGIER DESIGN TOKENS (Restrained Scholarly Palette & Strokes)
# =============================================================================
INK = "#111827"        # Primary deep ink (axes, text, TikZ strokes)
INK_MID = "#374151"    # Secondary labels & tick ink
INK_SUB = "#4B5563"    # Subtitles & muted annotations
GRID_COL = "#D1D5DB"   # Subtle horizontal hairline grids
WASH_NEUTRAL = "#F8FAFC"

# Restrained scholarly colorblind-safe accents (always paired with markers/hatches)
BLUE = "#005A9C"       # Academic Prussian Blue (primary live P52 / MEM / v3.3)
TEAL = "#007A5E"       # Deep Scholarly Teal (kept wins / Pareto / RTX 3090)
RED = "#B83A1D"        # Brick Vermilion (reverted / falsified / LSU / hard wall)
SLATE = "#64748B"      # Neutral Slate (baselines / reference / non-critical)
OCHRE = "#8A5A00"      # Deep Ochre (Strix Halo / 5th model series)
PLUM = "#6B3A75"       # Muted Academic Plum (6th model series in 6-model ladder)

WASH_BLUE = "#EBF3FA"
WASH_TEAL = "#E8F5F0"
WASH_RED = "#FBECE8"
WASH_OCHRE = "#FBF4E6"

LW_HAIR = 0.55
LW_SPINE = 0.85
LW_REF = 0.95
LW_DATA = 1.50


def apply_castel_rougier_style() -> None:
    """Apply Castel LaTeX/TikZ stroke grammar and Rougier 10-Simple-Rules defaults."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Liberation Serif"],
            "mathtext.fontset": "stix",
            "svg.fonttype": "none",
            "axes.unicode_minus": True,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "axes.edgecolor": INK,
            "axes.linewidth": LW_SPINE,
            "axes.labelcolor": INK,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.4,
            "xtick.color": INK_MID,
            "ytick.color": INK_MID,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "xtick.major.width": LW_HAIR,
            "ytick.major.width": LW_HAIR,
            "xtick.minor.width": 0.40,
            "ytick.minor.width": 0.40,
            "xtick.major.size": 3.2,
            "ytick.major.size": 3.2,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": LW_DATA,
            "hatch.linewidth": 0.55,
            "legend.frameon": False,
            "legend.fontsize": 7.3,
        }
    )


def despine(ax: plt.Axes, *, left: bool = False, bottom: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(not left)
    ax.spines["bottom"].set_visible(not bottom)


def panel_title(ax: plt.Axes, letter: str, text: str, pad: float = 8.0) -> None:
    """Nature/Castel panel heading: bold lowercase letter + regular title, flush left."""
    ax.set_title(
        rf"$\mathbf{{{letter}}}$  {text}",
        loc="left",
        pad=pad,
        fontsize=9.3,
        color=INK,
        fontweight="normal",
    )


def add_plate_header(fig: plt.Figure, title: str, subtitle: str, *, left_x: float = 0.045) -> None:
    """Minimalist LaTeX textbook plate header with a 0.55 pt hairline divider."""
    fig.text(
        left_x,
        0.972,
        title,
        ha="left",
        va="top",
        fontsize=12.2,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        left_x,
        0.946,
        subtitle,
        ha="left",
        va="top",
        fontsize=8.1,
        style="italic",
        color=INK_SUB,
    )
    line = Line2D(
        [left_x, 0.968],
        [0.925, 0.925],
        transform=fig.transFigure,
        color=INK,
        linewidth=LW_HAIR,
        alpha=0.45,
    )
    fig.add_artist(line)


def castel_callout(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    *,
    ha: str = "left",
    va: str = "top",
    fontsize: float = 6.9,
    fc: str = WASH_NEUTRAL,
    ec: str = INK_MID,
    transform: Any = None,
    zorder: int = 8,
) -> None:
    """Crisp rectilinear LaTeX/TikZ callout (zero drop shadows, zero rounded pills)."""
    ax.text(
        x,
        y,
        text,
        transform=transform if transform is not None else ax.transAxes,
        ha=ha,
        va=va,
        fontsize=fontsize,
        color=INK,
        linespacing=1.28,
        bbox={
            "boxstyle": "square,pad=0.38",
            "facecolor": fc,
            "edgecolor": ec,
            "linewidth": 0.65,
            "alpha": 0.94,
        },
        zorder=zorder,
    )


def tikz_arrow(
    ax: plt.Axes,
    xy_start: tuple[float, float],
    xy_end: tuple[float, float],
    *,
    color: str = INK,
    lw: float = LW_REF,
    style: str = "-|>",
    rad: float = 0.0,
    ls: str = "-",
    zorder: int = 6,
) -> None:
    arr = FancyArrowPatch(
        xy_start,
        xy_end,
        arrowstyle=f"{style},head_length=4.2,head_width=2.3",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        mutation_scale=1.0,
        zorder=zorder,
    )
    ax.add_patch(arr)


def strip_png_text_chunks(png_path: Path) -> int:
    """Strip all PNG text metadata chunks (tEXt, zTXt, iTXt) and return count remaining."""
    raw = png_path.read_bytes()
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a valid PNG: {png_path}")
    out = bytearray(raw[:8])
    pos = 8
    while pos < len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        chunk = raw[pos : pos + 12 + length]
        pos += 12 + length
        if ctype in (b"tEXt", b"zTXt", b"iTXt"):
            continue
        out.extend(chunk)
    png_path.write_bytes(bytes(out))

    # Verify zero text chunks remain
    rem = 0
    ver = png_path.read_bytes()
    pos = 8
    while pos < len(ver):
        length = struct.unpack(">I", ver[pos : pos + 4])[0]
        ctype = ver[pos + 4 : pos + 8]
        pos += 12 + length
        if ctype in (b"tEXt", b"zTXt", b"iTXt"):
            rem += 1
    return rem


def sanitize_svg_text(svg_path: Path) -> None:
    """Guarantee zero forbidden em-dash / en-dash characters in exported SVG."""
    txt = svg_path.read_text(encoding="utf-8")
    clean = txt.replace("\u2014", "-").replace("\u2013", "-")
    if clean != txt:
        svg_path.write_text(clean, encoding="utf-8")


def save_pub_figure(fig: plt.Figure, out_dir: Path, stem: str) -> dict[str, Any]:
    """Export 300 DPI optimized metadata-free PNG + lossless vector SVG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"

    fig.savefig(svg_path, format="svg", facecolor="#FFFFFF")
    sanitize_svg_text(svg_path)

    tmp_png = out_dir / f".{stem}.tmp.png"
    fig.savefig(tmp_png, format="png", dpi=300, facecolor="#FFFFFF")
    with Image.open(tmp_png) as img:
        rgb = img.convert("RGB")
        rgb.save(png_path, format="PNG", optimize=True, pnginfo=PngImagePlugin.PngInfo())
    tmp_png.unlink(missing_ok=True)

    rem_chunks = strip_png_text_chunks(png_path)
    if rem_chunks != 0:
        raise RuntimeError(f"Expected 0 PNG text chunks in {png_path}, found {rem_chunks}")

    plt.close(fig)
    png_sha = hashlib.sha256(png_path.read_bytes()).hexdigest()[:16]
    svg_sha = hashlib.sha256(svg_path.read_bytes()).hexdigest()[:16]
    return {
        "stem": stem,
        "png_path": str(png_path),
        "svg_path": str(svg_path),
        "png_bytes": png_path.stat().st_size,
        "svg_bytes": svg_path.stat().st_size,
        "png_sha256": png_sha,
        "svg_sha256": svg_sha,
        "png_text_chunks": rem_chunks,
    }


# =============================================================================
# 2. OPTIONAL LIVE DATA INGESTION (Falls Back Cleanly to Frozen Verified Data)
# =============================================================================
def _load_json_if_exists(data_dir: Path | None, filename: str) -> dict[str, Any] | None:
    if data_dir is None:
        return None
    p = data_dir / filename
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_external_data(data_dir: Path | None) -> dict[str, Any]:
    """Auto-ingest live JSONs when --data-dir / ORION_DATA_DIR provides them."""
    return {
        "w5_11": _load_json_if_exists(data_dir, "w5_11_longctx_fa_ab.json"),
        "context_ladder": _load_json_if_exists(data_dir, "opus_audit_context_ladder.json"),
        "vendor_probe": _load_json_if_exists(data_dir, "opus_audit_vendor_probe.json"),
        "l3_showdown": _load_json_if_exists(data_dir, "l3_l5_real_showdown.json"),
    }


def _extract_w5_11_forest_row(w5_11: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Parse optional live W5-11 A/B result into a forest-plot entry if present."""
    if not isinstance(w5_11, Mapping):
        return None
    # Support common summary schemas produced by our P52 A/B runners
    for key in ("inkling2_64k", "inkling2_32k", "inkling2_128k", "summary", "primary"):
        blk = w5_11.get(key)
        if isinstance(blk, Mapping) and "delta_pct" in blk:
            ci = blk.get("ci95_pct") or blk.get("ci_95") or [blk["delta_pct"], blk["delta_pct"]]
            verdict = str(blk.get("verdict", "KEPT")).upper()
            kept = "KEEP" in verdict or "WIN" in verdict
            return {
                "label": f"W5-11 (inkling2 {key.split('_')[-1]} CPU FA)",
                "delta": float(blk["delta_pct"]),
                "ci_lo": float(ci[0]),
                "ci_hi": float(ci[1]),
                "kept": kept,
                "tag": "KEPT" if kept else "REVERT",
            }
    return None


def _parse_context_ladder(
    ladder_json: Mapping[str, Any] | None,
) -> dict[str, list[dict[str, float]]]:
    """Parse live opus_audit_context_ladder.json into per-preset (ctx, tg, pp, ttft_s) rows."""
    parsed: dict[str, list[dict[str, float]]] = {}
    if not isinstance(ladder_json, Mapping):
        return parsed
    presets_blk = ladder_json.get("presets", ladder_json)
    if not isinstance(presets_blk, Mapping):
        return parsed
    for preset, pdata in presets_blk.items():
        if not isinstance(pdata, Mapping):
            continue
        pts = pdata.get("points") or pdata.get("ladder") or pdata.get("records")
        if not isinstance(pts, list):
            continue
        rows: list[dict[str, float]] = []
        for rec in pts:
            if not isinstance(rec, Mapping):
                continue
            ctx = rec.get("prompt_tokens") or rec.get("calibrated_prompt_tokens") or rec.get("target_ctx")
            tg = rec.get("tg_tps") or rec.get("tg")
            pp = rec.get("pp_tps") or rec.get("pp")
            ttft_ms = rec.get("ttft_ms")
            if ctx is None or tg is None:
                continue
            row = {
                "ctx": float(ctx),
                "tg": float(tg),
                "pp": float(pp) if pp is not None else float("nan"),
                "ttft_s": (float(ttft_ms) / 1000.0) if ttft_ms is not None else (
                    float(ctx) / float(pp) if (pp and float(pp) > 0) else float("nan")
                ),
            }
            rows.append(row)
        if rows:
            rows.sort(key=lambda r: r["ctx"])
            parsed[str(preset)] = rows
    return parsed


def _parse_l3_showdown(l3_json: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Return 6-policy 10%-VRAM 4-model mean hit rates (live JSON if present, else verified snapshot)."""
    # Frozen verified ground truth from SYSTEM_MODEL_V3_2.md Sec. 4 & l3_l5_real_showdown.json
    rows = [
        {
            "key": "least_stale",
            "label": "Least-Stale (MRU)",
            "mixed": 11.1,
            "decode": 12.1,
            "note": "Refuted (-24..-52 pp)",
            "status": "bad",
        },
        {
            "key": "sieve",
            "label": "SIEVE (NSDI'24)",
            "mixed": 55.6,
            "decode": 26.9,
            "note": "-22.8 pp cyclic collapse",
            "status": "collapse",
        },
        {
            "key": "lru",
            "label": "Plain LRU",
            "mixed": 45.7,
            "decode": 49.7,
            "note": "1.0x DMA baseline",
            "status": "neutral",
        },
        {
            "key": "s3fifo",
            "label": "S3-FIFO (SOSP'23)",
            "mixed": 55.9,
            "decode": 53.2,
            "note": "3.2x-4.8x PCIe DMA",
            "status": "neutral",
        },
        {
            "key": "class_lru_w4",
            "label": "Orion ClassLRU+W4",
            "mixed": 51.1,
            "decode": 53.8,
            "note": "Pareto: -68..-79% DMA",
            "status": "winner",
        },
        {
            "key": "belady_min",
            "label": "Belady MIN (Oracle)",
            "mixed": 71.7,
            "decode": 71.8,
            "note": "Upper bound (+bypass)",
            "status": "oracle",
        },
    ]
    if not isinstance(l3_json, Mapping):
        return rows
    # Attempt live extraction from l3_l5_real_showdown.json if structured with l3_results
    l3_res = l3_json.get("l3_results")
    if isinstance(l3_res, list) and l3_res:
        by_pol: dict[tuple[str, str], list[float]] = {}
        for item in l3_res:
            if not isinstance(item, Mapping):
                continue
            if abs(float(item.get("cache_ratio", 0.0)) - 0.10) > 0.015:
                continue
            wl = str(item.get("workload", ""))
            pols = item.get("policies", {})
            if isinstance(pols, Mapping):
                for pk, pv in pols.items():
                    if isinstance(pv, Mapping) and "hit_rate_pct" in pv:
                        by_pol.setdefault((pk, wl), []).append(float(pv["hit_rate_pct"]))
        for r in rows:
            m_vals = by_pol.get((r["key"], "mixed_general"))
            d_vals = by_pol.get((r["key"], "decode_sanity"))
            if m_vals and len(m_vals) >= 4:
                r["mixed"] = round(float(np.mean(m_vals)), 1)
            if d_vals and len(d_vals) >= 4:
                r["decode"] = round(float(np.mean(d_vals)), 1)
    return rows


# =============================================================================
# 3. FIGURE 1: ARCHITECTURE, THROUGHPUT, CONTROLLED A/B & MEMORY INVARIANTS
# =============================================================================
def build_figure_1(out_dir: Path, ext: Mapping[str, Any]) -> dict[str, Any]:
    fig = plt.figure(figsize=(14.2, 9.6), dpi=300)
    add_plate_header(
        fig,
        "Figure 1. Workstation Orion: Hardware Topology, 5-Wave Speedup, Controlled A/B Evidence, and Safety Invariants",
        "Bare-metal ThinkPad P52 (Intel i7-8850H 6C/12T AVX2, 32 GiB DDR4, Quadro P1000 sm_61 4 GiB) | 100% BIT_EXACT lossless stack (Waves 1-5)",
        left_x=0.036,
    )

    outer = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        left=0.132,
        right=0.968,
        top=0.892,
        bottom=0.062,
        height_ratios=[1.12, 1.00],
        width_ratios=[1.15, 1.00],
        hspace=0.36,
        wspace=0.33,
    )

    # -------------------------------------------------------------------------
    # PANEL a: Castel/TikZ Bus Topology (top) + Per-Model MECE Split (bottom)
    # -------------------------------------------------------------------------
    sub_a = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[0, 0], height_ratios=[0.50, 0.50], hspace=0.24
    )
    ax_top = fig.add_subplot(sub_a[0])
    ax_top.set_xlim(0, 100)
    ax_top.set_ylim(0, 100)
    ax_top.axis("off")
    panel_title(ax_top, "a", "Von-Neumann P52 Bus Topology & Per-Model Step Latency Split", pad=4.0)

    # Three crisp monochrome Castel/TikZ hardware nodes with generous 11-unit bus channels
    nodes = [
        (
            0.6,
            22.0,
            25.4,
            68.0,
            WASH_NEUTRAL,
            INK,
            "DDR4-2666 RAM",
            "32 GiB | 0 kB swap\n"
            r"$B_{\mathrm{rd}} = 30.37\;\mathrm{GB/s}$" + "\n"
            r"$B_{k20} = 20.32\;\mathrm{GB/s}$" + "\n"
            "mmap MoE (13-20 GiB)",
        ),
        (
            37.3,
            22.0,
            25.4,
            68.0,
            WASH_BLUE,
            BLUE,
            "i7-8850H CPU + IMC",
            "6C/12T AVX2 | 48 W PL1\n"
            "CPU-MoE MUL_MAT_ID\n"
            "W4-2B / W5-9 sampler\n"
            r"$k_{\mathrm{cpu,dma}} = 0.852$",
        ),
        (
            74.0,
            22.0,
            25.4,
            68.0,
            WASH_TEAL,
            TEAL,
            "Quadro P1000 (sm_61)",
            "4 SMs | 4 GiB GDDR5\n"
            r"$B_{\mathrm{gpu}} = 88.09\;\mathrm{GB/s}$" + "\n"
            "W5-1E-v2 occ=3/4 (0 B)\n"
            "ClassLRU+W4 | DKQ=512",
        ),
    ]
    for x0, y0, w, h, fc, ec, hdr, body in nodes:
        ax_top.add_patch(
            Rectangle((x0, y0), w, h, facecolor=fc, edgecolor=ec, linewidth=LW_SPINE, zorder=2)
        )
        # Thin internal header divider line (Castel style, NO colored banner fill!)
        ax_top.plot([x0, x0 + w], [y0 + h - 18.0, y0 + h - 18.0], color=ec, lw=LW_HAIR, zorder=3)
        ax_top.text(
            x0 + w * 0.5,
            y0 + h - 9.0,
            hdr,
            ha="center",
            va="center",
            fontsize=7.0,
            fontweight="bold",
            color=INK,
            zorder=4,
        )
        ax_top.text(
            x0 + 1.5,
            y0 + (h - 18.0) * 0.5,
            body,
            ha="left",
            va="center",
            fontsize=6.15,
            color=INK_MID,
            linespacing=1.34,
            zorder=4,
        )

    # Sharp TikZ bidirectional bus arrows in wide 11.3-unit clear gaps
    tikz_arrow(ax_top, (26.3, 60.0), (37.0, 60.0), color=INK, lw=0.90)
    tikz_arrow(ax_top, (37.0, 47.0), (26.3, 47.0), color=INK_SUB, lw=0.75, ls="--")
    ax_top.text(31.65, 76.0, "mmap\n20-23 GB/s", ha="center", va="center", fontsize=5.8, color=INK)

    tikz_arrow(ax_top, (63.0, 60.0), (73.7, 60.0), color=RED, lw=0.95)
    tikz_arrow(ax_top, (73.7, 47.0), (63.0, 47.0), color=INK_SUB, lw=0.75, ls="--")
    ax_top.text(
        68.35,
        76.5,
        "PCIe 3.0 x16\n12.83 GB/s\n" + r"$\alpha=6.9\,\mu\mathrm{s}$",
        ha="center",
        va="center",
        fontsize=5.65,
        color=RED,
    )

    # Bottom hairline 5-layer stack bar
    ax_top.plot([1.0, 99.0], [14.0, 14.0], color=INK, lw=LW_HAIR, alpha=0.4)
    layers_txt = [
        (10.5, "L0: Silicon Ceilings"),
        (30.5, "L1: sm_61 / AVX2"),
        (50.5, "L2: CPU||GPU Overlap"),
        (70.5, "L3: ClassLRU+W4"),
        (90.0, "L4: Spec & W5-9"),
    ]
    for lx, ltxt in layers_txt:
        ax_top.text(lx, 6.2, ltxt, ha="center", va="center", fontsize=6.15, color=INK_MID)
    for sx in (20.5, 40.5, 60.5, 80.5):
        ax_top.plot([sx, sx], [2.5, 11.5], color=GRID_COL, lw=0.6)

    # Bottom half of Panel a: Horizontal stacked latency split (ms/eval, Wave-5 live)
    ax_lat = fig.add_subplot(sub_a[1])
    lat_models = [
        "qwen36-35b",
        "lfm24b-dflash",
        "gemma4-26b",
        "inkling2-128k",
        "lfm3-dflash",
        "gemma4-e2b",
    ]
    # Verified Wave-5 live per-eval latency splits (ms/eval, aligned with W5-1E-v2 + W5-9)
    cpu_moe = np.array([76.0, 65.5, 56.0, 50.0, 0.0, 0.0])
    gpu_gddr = np.array([39.0, 23.0, 32.0, 18.0, 78.6, 40.6])
    pcie_sync = np.array([4.5, 4.3, 4.1, 11.8, 0.0, 0.0])
    host_dft = np.array([2.6, 2.3, 2.0, 3.0, 2.8, 4.2])
    tot_ms = cpu_moe + gpu_gddr + pcie_sync + host_dft

    yl = np.arange(len(lat_models))
    bh = 0.58
    ax_lat.barh(yl, cpu_moe, height=bh, color=BLUE, edgecolor=INK, lw=0.55, hatch="...", label="CPU-MoE (DDR4)")
    ax_lat.barh(
        yl,
        gpu_gddr,
        left=cpu_moe,
        height=bh,
        color=TEAL,
        edgecolor=INK,
        lw=0.55,
        label="GPU (GDDR5)",
    )
    ax_lat.barh(
        yl,
        pcie_sync,
        left=cpu_moe + gpu_gddr,
        height=bh,
        color=WASH_RED,
        edgecolor=RED,
        lw=0.65,
        hatch="///",
        label="PCIe / Sync",
    )
    ax_lat.barh(
        yl,
        host_dft,
        left=cpu_moe + gpu_gddr + pcie_sync,
        height=bh,
        color=SLATE,
        edgecolor=INK,
        lw=0.55,
        label="Host / Draft",
    )
    for i, total in enumerate(tot_ms):
        extra = " (48x sync)" if i == 3 else (" (post-W5-9)" if i in (1, 4) else "")
        ax_lat.text(
            total + 2.2,
            yl[i],
            f"{total:.1f} ms{extra}",
            va="center",
            ha="left",
            fontsize=6.7,
            color=INK,
        )
    ax_lat.set_yticks(yl)
    ax_lat.set_yticklabels(lat_models, fontsize=7.3, color=INK)
    ax_lat.set_xlim(0, 166)
    ax_lat.set_xlabel("Live Wave-5 step latency (ms / eval)", fontsize=7.8)
    ax_lat.xaxis.set_major_locator(mticker.MultipleLocator(25))
    ax_lat.grid(axis="x", color=GRID_COL, lw=LW_HAIR, alpha=0.45, linestyle=":")
    ax_lat.set_axisbelow(True)
    despine(ax_lat)
    ax_lat.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, 1.24),
        ncol=4,
        fontsize=6.6,
        columnspacing=0.9,
        handlelength=1.2,
        handletextpad=0.4,
    )

    # -------------------------------------------------------------------------
    # PANEL b: Verified 5-Wave End-to-End Decode Speedup (Baseline -> Wave 5)
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(outer[0, 1])
    panel_title(ax_b, "b", "End-to-End Decode Speedup (Baseline to Wave 5 Live)")

    sp_models = [
        "inkling2-128k\n(solo; 18.3 8-slot)",
        "gemma4-26b-mtp\n(26B MoE, 4B act.)",
        "qwen36-35b-dflash\n(35B MoE, 3B act.)",
        "lfm24b-dflash\n(24B MoE, 2B act.)",
        "lfm3-dflash\n(1.7B Q8_0 GPU)",
        "gemma4-e2b-mtp\n(2.4B Q4 GPU)",
    ]
    # Exact bare-metal P52 verified baseline vs Wave-5 locked live (3-domain confirm gates)
    base_tps = np.array([8.5, 18.7, 11.1, 19.7, 25.8, 35.0])
    w5_tps = np.array([12.08, 25.35, 26.66, 29.69, 48.13, 62.17])
    yb = np.arange(len(sp_models))
    bh_b = 0.34

    ax_b.barh(
        yb - bh_b * 0.52,
        base_tps,
        height=bh_b,
        color="#E5E7EB",
        edgecolor=SLATE,
        lw=0.70,
        hatch="///",
        label="Initial P52 baseline",
        zorder=3,
    )
    ax_b.barh(
        yb + bh_b * 0.52,
        w5_tps,
        height=bh_b,
        color=BLUE,
        edgecolor=INK,
        lw=0.70,
        label="Wave 5 live (W5-1E-v2 + W5-9)",
        zorder=3,
    )

    for i in range(len(sp_models)):
        mult = w5_tps[i] / base_tps[i]
        ax_b.text(
            base_tps[i] + 1.0,
            yb[i] - bh_b * 0.52,
            f"{base_tps[i]:.1f}",
            va="center",
            ha="left",
            fontsize=6.7,
            color=INK_SUB,
        )
        note_tag = " (T=0.1)" if i == 3 else ""
        ax_b.text(
            w5_tps[i] + 1.0,
            yb[i] + bh_b * 0.52,
            f"{w5_tps[i]:.2f}{note_tag}  ({mult:.2f}x)",
            va="center",
            ha="left",
            fontsize=7.2,
            fontweight="bold",
            color=INK,
        )

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(sp_models, fontsize=7.2, color=INK)
    ax_b.set_xlim(0, 84)
    ax_b.set_xlabel(r"Verified decode throughput ($\mathrm{tok/s}$, 3-domain suite)", fontsize=8.0)
    ax_b.xaxis.set_major_locator(mticker.MultipleLocator(15))
    ax_b.grid(axis="x", color=GRID_COL, lw=LW_HAIR, alpha=0.45, linestyle=":")
    ax_b.set_axisbelow(True)
    despine(ax_b)
    ax_b.legend(loc="lower right", bbox_to_anchor=(0.99, 0.14), fontsize=7.1)
    castel_callout(
        ax_b,
        0.98,
        0.04,
        "100% BIT_EXACT greedy parity\n7-prompt E2B peak: 71.5 tok/s (2.04x)",
        ha="right",
        va="bottom",
        fontsize=6.5,
        fc=WASH_NEUTRAL,
    )

    # -------------------------------------------------------------------------
    # PANEL c: Controlled Balanced A/B Forest Plot (KEPT vs Honest REVERTED)
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(outer[1, 0])
    panel_title(ax_c, "c", r"Wave-5 Controlled A/B Forest Plot ($95\%$ Student-$t$ CI)")

    # Every row is verbatim from verified P52 A/B JSON gates (zero cherry-picking)
    forest_rows = [
        {"label": "W5-1E qwen36 (MMQ)", "delta": 10.83, "ci_lo": 4.92, "ci_hi": 16.74, "kept": True, "tag": "3/3 STAT_WIN"},
        {"label": "W5-1E lfm3 (104r->64r)", "delta": 10.29, "ci_lo": 9.81, "ci_hi": 10.78, "kept": True, "tag": "3/3 STAT_WIN"},
        {"label": "W5-9 lfm24b (T=0.1*)", "delta": 7.60, "ci_lo": 4.55, "ci_hi": 10.65, "kept": True, "tag": "2/2 range*"},
        {"label": "W5-9 lfm3 (T=0.0 pen.)", "delta": 7.19, "ci_lo": 5.31, "ci_hi": 9.08, "kept": True, "tag": "4/4 STAT_WIN"},
        {"label": "W5-1E e2b (MMQ occ)", "delta": 2.32, "ci_lo": 0.86, "ci_hi": 3.78, "kept": True, "tag": "3/3 STAT_WIN"},
        # Honest REVERTED / DISPROVEN nulls
        {"label": "W5-7A qwen36 (q8_1)", "delta": -0.29, "ci_lo": -12.72, "ci_hi": 12.14, "kept": False, "tag": "REVERT (0/8)"},
        {"label": "W5-8 e2b (MMVQ)", "delta": -0.41, "ci_lo": -1.87, "ci_hi": 1.05, "kept": False, "tag": "REVERT (parity)"},
        {"label": "W5-6A qwen36 (AVX2)", "delta": -0.95, "ci_lo": -8.70, "ci_hi": 6.80, "kept": False, "tag": "REVERT (0/4)"},
        {"label": "W5-2 gemma26b (MDP)", "delta": -2.28, "ci_lo": -13.38, "ci_hi": 8.83, "kept": False, "tag": "REVERT (parity)"},
        {"label": "W5-10 lfm3 (LDS.128)", "delta": -4.09, "ci_lo": -4.33, "ci_hi": -3.86, "kept": False, "tag": "REVERT (0/4)"},
    ]
    w5_11_row = _extract_w5_11_forest_row(ext.get("w5_11"))
    if w5_11_row is not None:
        insert_idx = sum(1 for r in forest_rows if r["kept"]) if w5_11_row["kept"] else len(forest_rows)
        forest_rows.insert(insert_idx, w5_11_row)

    n_kept = sum(1 for r in forest_rows if r["kept"])
    n_tot = len(forest_rows)
    yc = np.arange(n_tot)[::-1]

    # Subtle flat shading for KEPT vs REVERTED bands
    ax_c.axhspan(n_tot - n_kept - 0.5, n_tot - 0.5, color=WASH_TEAL, alpha=0.55, zorder=0)
    ax_c.axhspan(-0.5, n_tot - n_kept - 0.5, color=WASH_RED, alpha=0.45, zorder=0)
    ax_c.axhline(n_tot - n_kept - 0.5, color=INK_MID, lw=0.70, ls="-", zorder=2)
    ax_c.axvline(0.0, color=INK, lw=LW_REF, ls="--", zorder=2)

    for idx, row in enumerate(forest_rows):
        yi = yc[idx]
        col = TEAL if row["kept"] else RED
        mkr = "o" if row["kept"] else "D"
        mfc = col if row["kept"] else "#FFFFFF"
        lo_err = max(0.0, row["delta"] - row["ci_lo"])
        hi_err = max(0.0, row["ci_hi"] - row["delta"])
        ax_c.errorbar(
            row["delta"],
            yi,
            xerr=[[lo_err], [hi_err]],
            fmt=mkr,
            color=col,
            mfc=mfc,
            mec=col,
            mew=1.1,
            ms=4.8,
            elinewidth=1.25,
            capsize=2.6,
            capthick=0.85,
            zorder=4,
        )
        sign = "+" if row["delta"] >= 0 else ""
        ax_c.text(
            18.0,
            yi,
            f"{sign}{row['delta']:.2f}%  [{row['tag']}]",
            va="center",
            ha="left",
            fontsize=6.55,
            color=col,
            fontweight="bold" if row["kept"] else "normal",
        )

    ax_c.text(-15.8, n_tot - 0.72, "KEPT", fontsize=6.8, fontweight="bold", color=TEAL, va="top")
    ax_c.text(-15.8, 0.0, "REVERTED", fontsize=6.8, fontweight="bold", color=RED, va="center")

    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([r["label"] for r in forest_rows], fontsize=7.0, color=INK)
    ax_c.set_xlim(-16.5, 32.5)
    ax_c.set_ylim(-0.65, n_tot - 0.35)
    ax_c.set_xticks([-15, -10, -5, 0, 5, 10, 15])
    ax_c.set_xlabel(r"Paired decode throughput delta $\Delta \mathrm{tg}$ (%)  (*2-pair AB/BA span)", fontsize=7.8)
    ax_c.grid(axis="x", color=GRID_COL, lw=LW_HAIR, alpha=0.38, linestyle=":")
    ax_c.set_axisbelow(True)
    despine(ax_c)

    # -------------------------------------------------------------------------
    # PANEL d: Hard Memory & Safety Invariants (Peak VRAM < 3,900 MiB & 0 Swap)
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(outer[1, 1])
    panel_title(ax_d, "d", r"Hard Memory Invariants (Peak VRAM $< 3{,}900\;\mathrm{MiB}$, Swap $= 0$)")

    v_presets = [
        "gemma4-e2b\n(128K)",
        "lfm3\n(32K)",
        "inkling2\n(256K)",
        "gemma4-26b\n(32K)",
        "qwen36\n(16K)",
        "lfm24b\n(40K)",
    ]
    # Exact verified peak VRAM from Wave-5 500 ms telemetry gates
    v_peak = np.array([2677, 2889, 3849, 3873, 3876, 3880])
    v_is_dense = [True, True, False, False, False, False]
    xd = np.arange(len(v_presets))
    bw_d = 0.56

    for i in range(len(v_presets)):
        fc = BLUE if v_is_dense[i] else TEAL
        ht = "" if v_is_dense[i] else "///"
        ax_d.bar(
            xd[i],
            v_peak[i],
            width=bw_d,
            color=fc if v_is_dense[i] else WASH_TEAL,
            edgecolor=INK if v_is_dense[i] else TEAL,
            lw=0.85,
            hatch=ht,
            zorder=3,
        )
        if v_is_dense[i]:
            ax_d.text(
                xd[i],
                v_peak[i] + 72,
                f"{v_peak[i]:,}",
                ha="center",
                va="bottom",
                fontsize=6.9,
                fontweight="bold",
                color=INK,
                zorder=5,
            )
        else:
            # Place tall hybrid MoE values crisply inside upper bar with white mask (zero wall collision!)
            ax_d.text(
                xd[i],
                v_peak[i] - 320,
                f"{v_peak[i]:,}",
                ha="center",
                va="center",
                fontsize=6.8,
                fontweight="bold",
                color=INK,
                bbox={"boxstyle": "square,pad=0.18", "facecolor": "#FFFFFF", "edgecolor": TEAL, "lw": 0.55},
                zorder=6,
            )

    ax_d.axhline(3900, color=RED, lw=1.05, ls="--", zorder=4)
    ax_d.text(
        -0.38,
        3962,
        "Hard safety wall: 3,900 MiB",
        fontsize=6.7,
        fontweight="bold",
        color=RED,
        va="bottom",
        ha="left",
        bbox={"boxstyle": "square,pad=0.10", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.92},
        zorder=6,
    )
    ax_d.axhline(4031, color=SLATE, lw=0.75, ls=":", zorder=4)
    ax_d.text(5.38, 4098, "P1000 physical: 4,031 MiB", fontsize=6.5, color=INK_SUB, ha="right", va="bottom")

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(v_presets, fontsize=6.9, color=INK)
    ax_d.set_ylim(0, 4780)
    ax_d.yaxis.set_major_locator(mticker.MultipleLocator(1000))
    ax_d.set_ylabel("Peak GPU VRAM (MiB)", fontsize=8.0)
    ax_d.grid(axis="y", color=GRID_COL, lw=LW_HAIR, alpha=0.45, linestyle=":")
    ax_d.set_axisbelow(True)
    despine(ax_d)

    # Compact invariant stamp cleanly in open top band (>4,150 MiB) + legend over short bars 0-1
    h_dense = mpatches.Patch(facecolor=BLUE, edgecolor=INK, lw=0.75, label="Full-GPU dense")
    h_moe = mpatches.Patch(facecolor=WASH_TEAL, edgecolor=TEAL, lw=0.80, hatch="///", label="Hybrid CPU-MoE")
    ax_d.legend(handles=[h_dense, h_moe], loc="upper left", bbox_to_anchor=(0.00, 0.80), fontsize=6.8)
    castel_callout(
        ax_d,
        0.015,
        0.985,
        r"6/6 presets verified: $\mathrm{VmSwap} = 0\;\mathrm{kB}$ | 0 fatal errors | 0 graph resets",
        ha="left",
        va="top",
        fontsize=6.55,
        fc=WASH_NEUTRAL,
    )

    return save_pub_figure(fig, out_dir, "fig1_orion_architecture_and_throughput")


# =============================================================================
# 4. FIGURE 2: SYSTEM MODEL V3.3 PHYSICS, VALIDATION & 4-GEN SILICON SCALING
# =============================================================================
def build_figure_2(out_dir: Path, ext: Mapping[str, Any]) -> dict[str, Any]:
    _ = ext
    fig = plt.figure(figsize=(13.8, 9.4), dpi=300)
    add_plate_header(
        fig,
        "Figure 2. System Model v3.3: 3-Pipe Instruction Roofline, Zero-Refit Validation, and 4-Generation Silicon Scaling",
        "First-principles MEM + ALU + LSU roofline (orion_opt_lab v3.3), P52 gray-box residual closure, 4-GPU scaling, and XShare + tail-wave physics",
    )

    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        left=0.068,
        right=0.968,
        top=0.890,
        bottom=0.072,
        hspace=0.38,
        wspace=0.29,
    )

    # -------------------------------------------------------------------------
    # PANEL a: Live 3-Pipe sm_61 Instruction Roofline (orion_opt_lab live!)
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    panel_title(ax_a, "a", r"3-Pipe $\mathrm{sm\_61}$ Instruction Roofline ($\mathrm{MEM} + \mathrm{ALU} + \mathrm{LSU}$, $p=4$)")

    gpu = ir.GPU_ARCH_SPECS["sm_61"]
    bw_peak = gpu.bw_peak_gbps  # 88.086 GB/s
    bw_dram = bw_peak * gpu.dram_controller_eff  # 82.387 GB/s
    wips_alu = gpu.sm_count * gpu.int_warp_inst_per_cycle_per_sm * gpu.clock_ghz * gpu.issue_efficiency
    wips_lsu = gpu.sm_count * gpu.lsu_warp_inst_per_cycle_per_sm * gpu.clock_ghz * gpu.issue_efficiency
    i_ridge_alu = wips_alu / bw_peak  # 0.2151
    i_ridge_lsu = wips_lsu / bw_peak  # 0.05379

    x_grid = np.geomspace(0.022, 0.78, 320)
    y_mem = np.full_like(x_grid, bw_dram)
    y_alu = np.minimum(bw_peak, wips_alu / x_grid)
    # Smooth Minkowski p=4 envelope (MEM + ALU baseline ceiling)
    p_norm = 4.0
    y_mink = bw_peak * ((gpu.dram_controller_eff ** (-p_norm)) + (i_ridge_alu / x_grid) ** (-p_norm)) ** (-1.0 / p_norm)

    ax_a.axhline(bw_peak, color=SLATE, lw=0.75, ls=":", zorder=1)
    ax_a.text(0.058, bw_peak + 1.6, r"Peak GDDR5 read: $88.09\;\mathrm{GB/s}$", fontsize=6.6, color=INK_SUB)

    ax_a.plot(x_grid, np.minimum(bw_dram, wips_alu / x_grid), color=INK, lw=LW_REF, ls="--", zorder=2, label="Hard MEM/ALU roof")
    ax_a.plot(x_grid, y_mink, color=BLUE, lw=LW_DATA, zorder=3, label=r"Minkowski $p=4$ ($\mathrm{MEM}+\mathrm{ALU}$)")

    # Vertical ridge markers for LSU (4:1 ratio) and ALU
    ax_a.axvline(i_ridge_lsu, color=RED, lw=0.90, ls=":", zorder=2)
    ax_a.text(
        i_ridge_lsu * 1.07,
        46.0,
        r"$I_{\mathrm{ridge}}^{\mathrm{LSU}} = 0.0538$" + "\n(1 LSU/SM, 4:1)",
        fontsize=6.5,
        color=RED,
        va="center",
    )
    ax_a.axvline(i_ridge_alu, color=BLUE, lw=0.85, ls="-.", alpha=0.75, zorder=2)
    ax_a.text(
        i_ridge_alu * 1.06,
        90.0,
        r"$I_{\mathrm{ridge}}^{\mathrm{ALU}} = 0.215$",
        fontsize=6.6,
        color=BLUE,
        va="bottom",
    )

    # Compute live points directly from orion_opt_lab.instruction_roofline
    r_fp32 = ir.predict_instruction_roofline("sm_61", "FP32", 1)
    r_q8_1 = ir.predict_instruction_roofline("sm_61", "Q8_0", 1)
    r_q40_1 = ir.predict_instruction_roofline("sm_61", "Q4_0", 1)
    r_q6k_1 = ir.predict_instruction_roofline("sm_61", "Q6_K", 1)
    r_q4k_1 = ir.predict_instruction_roofline("sm_61", "Q4_K", 1)
    r_q4k_4 = ir.predict_instruction_roofline("sm_61", "Q4_K", 4)
    r_q8_6_pre = ir.predict_instruction_roofline("sm_61", "Q8_0", 6, mmq_regs_override=104)
    r_q8_6_post = ir.predict_instruction_roofline("sm_61", "Q8_0", 6)
    r_q8_6_w510 = ir.predict_instruction_roofline("sm_61", "Q8_0", 6, mmq_lsu_dot_scale=9.5 / 20.5)

    # Plot B=1 MMVQ / GEMV points
    b1_pts = [
        (r_fp32, "FP32 B=1\n82.4 (obs 82.39)", (6, -15), "left", BLUE, "o"),
        (r_q8_1, "Q8_0 B=1 (73.9)", (8, 5), "left", BLUE, "o"),
        (r_q40_1, "Q4_0 B=1 (71.2)", (8, -9), "left", BLUE, "o"),
        (r_q6k_1, "Q6_K B=1 (60.9)", (-12, -10), "right", TEAL, "^"),
        (r_q4k_1, "Q4_K B=1 (59.0)\n35.9% unpack", (18, 12), "left", TEAL, "^"),
        (r_q4k_4, "Q4_K B=4 MMQ\n(36.1 GB/s)", (0, -19), "center", SLATE, "s"),
    ]
    for res, lbl, (dx, dy), ha, col, mkr in b1_pts:
        ax_a.scatter([res.i_inst_warp_per_byte], [res.predicted_bw_gbps], s=42, marker=mkr, color=col, edgecolor=INK, lw=0.7, zorder=5)
        ax_a.annotate(
            lbl,
            (res.i_inst_warp_per_byte, res.predicted_bw_gbps),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.4,
            color=INK,
            ha=ha,
            va="center",
            arrowprops={"arrowstyle": "-", "color": SLATE, "lw": 0.45} if abs(dx) > 10 or abs(dy) > 12 else None,
        )

    # Live measured P1000 Cold-L2 FP32 star & Warm-L2 U1 Q8_0 triangle
    ax_a.scatter([r_fp32.i_inst_warp_per_byte], [82.39], s=95, marker="*", color=OCHRE, edgecolor=INK, lw=0.6, zorder=6, label="Live P1000 Cold-L2 obs")
    ax_a.scatter([r_q8_1.i_inst_warp_per_byte], [80.70], s=40, marker="v", color=WASH_OCHRE, edgecolor=OCHRE, lw=0.9, zorder=6, label="Live P1000 U1 Q8_0 (80.7)")

    # Q8_0 B=6 LSU-bound ladder: Pre-W5-1E (104r) -> Post-W5-1E-v2 (64r) -> W5-10 model (reverted)
    x_q8 = r_q8_6_post.i_inst_warp_per_byte
    ax_a.scatter([x_q8], [r_q8_6_pre.predicted_bw_gbps], s=44, marker="s", color="#FFFFFF", edgecolor=RED, lw=1.1, zorder=5)
    ax_a.scatter([x_q8], [r_q8_6_post.predicted_bw_gbps], s=50, marker="s", color=TEAL, edgecolor=INK, lw=0.8, zorder=6)
    ax_a.scatter([x_q8], [r_q8_6_w510.predicted_bw_gbps], s=42, marker="x", color=RED, lw=1.2, zorder=6)
    tikz_arrow(ax_a, (x_q8, r_q8_6_pre.predicted_bw_gbps + 1.1), (x_q8, r_q8_6_post.predicted_bw_gbps - 1.0), color=TEAL, lw=1.15)
    ax_a.annotate(
        "Q8_0 B=6 LSU-bound\nW5-1E: 104r->64r (+10.3%)\nW5-10 pred 55.6 (REVERT)",
        (x_q8, r_q8_6_pre.predicted_bw_gbps),
        xytext=(-16, -24),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=6.35,
        color=INK,
        bbox={"boxstyle": "square,pad=0.26", "facecolor": WASH_NEUTRAL, "edgecolor": RED, "lw": 0.55},
        arrowprops={"arrowstyle": "-|>", "color": RED, "lw": 0.65},
    )

    ax_a.set_xscale("log")
    ax_a.set_xlim(0.022, 0.82)
    ax_a.set_ylim(0, 102)
    ax_a.set_xticks([0.03, 0.05, 0.1, 0.2, 0.4, 0.7])
    ax_a.xaxis.set_major_formatter(mticker.FixedFormatter(["0.03", "0.05", "0.10", "0.20", "0.40", "0.70"]))
    ax_a.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax_a.set_xlabel(r"Warp-instruction intensity $I_{\mathrm{inst}}$ ($\mathrm{warp\text{-}inst / B}$, log scale)", fontsize=7.9)
    ax_a.set_ylabel(r"Effective GDDR5 bandwidth ($\mathrm{GB/s}$)", fontsize=8.0)
    ax_a.grid(axis="y", color=GRID_COL, lw=LW_HAIR, alpha=0.45, linestyle=":")
    ax_a.set_axisbelow(True)
    despine(ax_a)
    ax_a.legend(loc="lower left", bbox_to_anchor=(0.01, 0.02), fontsize=6.5, handlelength=1.5)

    # -------------------------------------------------------------------------
    # PANEL b: Predicted vs Measured Latency (v3.2.1 Zero-Refit Validation)
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    panel_title(ax_b, "b", r"Zero-Refit Step Latency Validation (P52 $\mathrm{MAPE} = 2.27\%$)")

    # Exact #505 P52 prof2 decode validation (zero Layer-0 refits)
    val_pts = [
        ("gemma4-e2b", 39.28, 38.20, -2.75, (8, -10), "left"),
        ("lfm3-1.7b", 51.59, 50.98, -1.17, (8, -10), "left"),
        ("gemma4-26b", 107.86, 107.45, -0.38, (-10, 10), "right"),
        ("lfm24b", 116.28, 119.63, 2.89, (-14, 18), "right"),
        ("qwen36-35b", 121.27, 126.34, 4.18, (10, -14), "left"),
    ]
    xy_line = np.linspace(25, 145, 100)
    ax_b.fill_between(xy_line, xy_line * 0.95, xy_line * 1.05, color=BLUE, alpha=0.09, label=r"$\pm 5\%$ envelope")
    ax_b.plot(xy_line, xy_line * 0.90, color=SLATE, lw=0.65, ls=":", alpha=0.65)
    ax_b.plot(xy_line, xy_line * 1.10, color=SLATE, lw=0.65, ls=":", alpha=0.65, label=r"$\pm 10\%$ reference")
    ax_b.plot(xy_line, xy_line, color=INK, lw=LW_REF, ls="--", label=r"Identity $\hat{T} = T_{\mathrm{obs}}$")

    for name, t_obs, t_hat, err_pct, (dx, dy), ha in val_pts:
        ax_b.scatter([t_obs], [t_hat], s=52, marker="o", color=BLUE, edgecolor=INK, lw=0.8, zorder=5)
        sgn = "+" if err_pct >= 0 else ""
        ax_b.annotate(
            f"{name} ({sgn}{err_pct:.2f}%)",
            (t_obs, t_hat),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.7,
            color=INK,
            ha=ha,
            va="center",
            arrowprops={"arrowstyle": "-", "color": SLATE, "lw": 0.45},
        )

    # Honest outlier: inkling2 raw (137.30) vs clean (117.25) exposing +20.05 ms MAX_EVENTS flush
    ax_b.scatter([117.25], [104.50], s=50, marker="^", color="#FFFFFF", edgecolor=RED, lw=1.1, zorder=5, label="inkling2 (clean / raw flush)")
    ax_b.scatter([137.30], [104.50], s=44, marker="^", color=RED, edgecolor=INK, lw=0.65, alpha=0.55, zorder=4)
    tikz_arrow(ax_b, (135.2, 104.50), (119.3, 104.50), color=RED, lw=0.85, ls="--")
    ax_b.annotate(
        "inkling2: +20.1 ms\nMAX_EVENTS flush exposed",
        (127.0, 104.50),
        xytext=(-4, -22),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=6.4,
        color=RED,
    )

    castel_callout(
        ax_b,
        0.03,
        0.96,
        "5 non-flush P52 models (zero refits):\n"
        r"$\mathrm{MAPE} = 2.27\%$ (v2: $85.07\%$)" + "\n"
        r"Signed bias $= +0.55\%$ (geo $= 1.0055$)" + "\n"
        r"MECE conservation err $< 2 \times 10^{-8}\;\mu\mathrm{s}$",
        ha="left",
        va="top",
        fontsize=6.8,
        fc=WASH_BLUE,
        ec=BLUE,
    )

    ax_b.set_xlim(26, 144)
    ax_b.set_ylim(26, 144)
    ax_b.xaxis.set_major_locator(mticker.MultipleLocator(20))
    ax_b.yaxis.set_major_locator(mticker.MultipleLocator(20))
    ax_b.set_xlabel(r"Measured bare-metal step latency $T_{\mathrm{obs}}$ (ms / eval)", fontsize=8.0)
    ax_b.set_ylabel(r"Predicted step latency $\hat{T}$ (ms / eval)", fontsize=8.0)
    ax_b.grid(color=GRID_COL, lw=LW_HAIR, alpha=0.40, linestyle=":")
    ax_b.set_axisbelow(True)
    despine(ax_b)
    ax_b.legend(loc="lower right", bbox_to_anchor=(0.99, 0.02), fontsize=6.6)

    # -------------------------------------------------------------------------
    # PANEL c: 4-Generation Live Silicon Scaling (P1000 -> T4 -> L4 -> A100)
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    panel_title(ax_c, "c", r"4-Generation Live Silicon Scaling (Cold-L2 GEMV $\eta_q$)")

    skus = [
        "P1000 (sm_61)\n4 SMs | 88 GB/s",
        "T4 (sm_75)\n40 SMs | 280 GB/s",
        "L4 (sm_89)\n58 SMs | 258 GB/s",
        "A100 (sm_80)\n108 SMs | 1,702 GB/s",
    ]
    eta_fp32 = np.array([93.5, 94.0, 95.0, 99.4])
    eta_q8 = np.array([84.9, 84.0, 86.0, 77.2])
    eta_q4 = np.array([67.2, 78.7, 84.5, 53.5])

    xc = np.arange(len(skus))
    wc = 0.25
    b_fp = ax_c.bar(xc - wc, eta_fp32, width=wc, color=TEAL, edgecolor=INK, lw=0.70, label=r"FP32 GEMV $\eta$", zorder=3)
    b_q8 = ax_c.bar(xc, eta_q8, width=wc, color=WASH_BLUE, edgecolor=BLUE, lw=0.80, hatch="///", label=r"Q8_0 GEMV $\eta$", zorder=3)
    b_q4 = ax_c.bar(xc + wc, eta_q4, width=wc, color=WASH_RED, edgecolor=RED, lw=0.80, hatch="...", label=r"Q4_0 / Q4_K $\eta$", zorder=3)

    for bars, col in ((b_fp, INK), (b_q8, BLUE), (b_q4, RED)):
        for bar in bars:
            h = bar.get_height()
            ax_c.text(
                bar.get_x() + bar.get_width() * 0.5,
                h + 1.6,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=6.5,
                fontweight="bold" if col == RED and h < 60 else "normal",
                color=col,
            )

    castel_callout(
        ax_c,
        0.52,
        0.96,
        "Scaling inversion at 108 SMs (A100):\n"
        r"HBM is $19.3\times$ faster ($2\text{-}4\;\mathrm{ms/step}$)," + "\n"
        r"yet Q4_0 drops to $53.5\%$ & fixed $1.5\text{-}4.3\;\mathrm{ms}$" + "\n"
        r"host/tail overheads jump $1\text{-}5\% \rightarrow 25\text{-}65\%$.",
        ha="center",
        va="top",
        fontsize=6.6,
        fc=WASH_OCHRE,
        ec=OCHRE,
    )

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(skus, fontsize=7.0, color=INK)
    ax_c.set_ylim(0, 134)
    ax_c.set_yticks([0, 20, 40, 60, 80, 100])
    ax_c.set_ylabel(r"Cold-L2 GEMV BW attainment $\eta_q$ (%)", fontsize=8.0)
    ax_c.grid(axis="y", color=GRID_COL, lw=LW_HAIR, alpha=0.45, linestyle=":")
    ax_c.set_axisbelow(True)
    despine(ax_c)
    ax_c.legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), ncol=1, fontsize=6.7)

    # -------------------------------------------------------------------------
    # PANEL d: XShare Skewed Occupancy (B=8) & Multi-SM wave_eff_LT Closure
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    panel_title(ax_d, "d", r"XShare Skewed Occupancy ($B=8$) & Multi-SM $\mathrm{wave\_eff}_{\mathrm{LT}}$")

    moe_names = ["gemma4-26b\n(128, k=8)", "qwen36\n(256, k=8)", "lfm24b\n(64, k=4)", "inkling2\n(128, k=8)"]
    e_unif = np.array([51.6, 57.4, 25.8, 51.6])
    e_v31 = np.array([38.1, 42.1, 19.0, 38.1])
    e_v32 = np.array([31.3, 35.5, 17.2, 33.3])
    e_emp = np.array([32.1, 33.4, 17.6, 30.6])

    xd = np.arange(len(moe_names))
    wd = 0.24
    ax_d.bar(
        xd - wd,
        e_unif,
        width=wd,
        color="#E5E7EB",
        edgecolor=SLATE,
        lw=0.70,
        hatch="///",
        label=r"Uniform ($\gamma=0$, MAPE 62.0%)",
        zorder=3,
    )
    ax_d.bar(
        xd,
        e_v31,
        width=wd,
        color=WASH_BLUE,
        edgecolor=BLUE,
        lw=0.75,
        hatch="...",
        label=r"v3.1 ($\gamma=0.31$, MAPE 19.4%)",
        zorder=3,
    )
    ax_d.bar(
        xd + wd,
        e_v32,
        width=wd,
        color=BLUE,
        edgecolor=INK,
        lw=0.75,
        label=r"v3.3 $E_{\mathrm{skew}}$ (MAPE 4.98%)",
        zorder=3,
    )
    ax_d.scatter(
        xd + wd,
        e_emp,
        s=46,
        marker="D",
        color="#FFFFFF",
        edgecolor=INK,
        lw=1.35,
        zorder=5,
        label=r"Empirical $E_{\mathrm{emp}}$ (.mct1)",
    )

    for i in range(len(moe_names)):
        ax_d.text(xd[i] + wd, max(e_v32[i], e_emp[i]) + 1.8, f"{e_v32[i]:.1f}\n({e_emp[i]:.1f})", ha="center", va="bottom", fontsize=6.3, color=INK)

    # Zero-new-parameter multi-SM wave_eff_LT closure callout (verified model-weighted harmonic means)
    castel_callout(
        ax_d,
        0.98,
        0.97,
        r"XShare $z_{\mathrm{WH}}$: $+15.13 \rightarrow -0.06$ (PASS)" + "\n"
        r"Multi-SM $\mathrm{wave\_eff}_{\mathrm{LT}}$ (0 new params):" + "\n"
        "P1000 (4 SM): 0.998 (neutral; split-K NO_GO)\n"
        "L4 (58 SM): 0.916 (98.4% of -6.72% closed)\n"
        "A100/Blackwell split-K: +21..91% (B=1..8)",
        ha="right",
        va="top",
        fontsize=6.35,
        fc=WASH_NEUTRAL,
        ec=INK_MID,
    )

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(moe_names, fontsize=7.0, color=INK)
    ax_d.set_ylim(0, 78)
    ax_d.set_ylabel(r"Distinct active experts per layer ($B=8$)", fontsize=8.0)
    ax_d.grid(axis="y", color=GRID_COL, lw=LW_HAIR, alpha=0.45, linestyle=":")
    ax_d.set_axisbelow(True)
    despine(ax_d)
    ax_d.legend(loc="upper left", bbox_to_anchor=(0.00, 0.99), fontsize=6.4, handlelength=1.4)

    return save_pub_figure(fig, out_dir, "fig2_system_model_v33_physics_and_validation")


# =============================================================================
# 5. FIGURE 3: MOE CACHING, MRC SCALING, SPECULATION & KLD FALSIFICATION
# =============================================================================
def build_figure_3(out_dir: Path, ext: Mapping[str, Any]) -> dict[str, Any]:
    fig = plt.figure(figsize=(14.2, 9.5), dpi=300)
    add_plate_header(
        fig,
        "Figure 3. Sparse-MoE Caching, Calibrated Miss-Rate Scaling, Lossless Speculation, and KLD Falsification",
        "12 real .mct1 traces (1.19M tokens), 18 real L4 W14 drafter LoRAs, 0-KV DFly training, and strict KLD <= 0.01 quality gating",
        left_x=0.036,
    )

    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        left=0.128,
        right=0.968,
        top=0.890,
        bottom=0.072,
        hspace=0.38,
        wspace=0.40,
    )

    # -------------------------------------------------------------------------
    # PANEL a: 6-Policy L3 MoE Cache Showdown (10% VRAM, 12 real .mct1 traces)
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    panel_title(ax_a, "a", r"6-Policy L3 MoE Cache Showdown ($10\%$ VRAM, 4-Model Mean)")

    l3_rows = _parse_l3_showdown(ext.get("l3_showdown"))
    ya = np.arange(len(l3_rows))
    bh_a = 0.35
    mixed_vals = np.array([r["mixed"] for r in l3_rows])
    dec_vals = np.array([r["decode"] for r in l3_rows])

    ax_a.barh(
        ya + bh_a * 0.52,
        mixed_vals,
        height=bh_a,
        color=WASH_BLUE,
        edgecolor=BLUE,
        lw=0.75,
        hatch="///",
        label="Cold multi-domain (mixed_general)",
        zorder=3,
    )
    dec_colors = [
        RED if r["status"] in ("bad", "collapse") else (TEAL if r["status"] == "winner" else (SLATE if r["status"] == "oracle" else BLUE))
        for r in l3_rows
    ]
    ax_a.barh(
        ya - bh_a * 0.52,
        dec_vals,
        height=bh_a,
        color=dec_colors,
        edgecolor=INK,
        lw=0.70,
        label="Cyclic decode (decode_sanity)",
        zorder=3,
    )

    for i, r in enumerate(l3_rows):
        hi_x = max(r["mixed"], r["decode"])
        col = TEAL if r["status"] == "winner" else (RED if r["status"] in ("bad", "collapse") else INK_MID)
        ax_a.text(
            hi_x + 1.6,
            ya[i],
            f"{r['mixed']:.1f} / {r['decode']:.1f}%  ({r['note']})",
            va="center",
            ha="left",
            fontsize=6.5,
            fontweight="bold" if r["status"] in ("winner", "collapse") else "normal",
            color=col,
        )

    # Highlight SIEVE cyclic collapse arrow (55.6 -> 26.9%)
    tikz_arrow(ax_a, (54.5, 1 + bh_a * 0.52), (28.0, 1 - bh_a * 0.52), color=RED, lw=1.05, rad=0.18)

    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([r["label"] for r in l3_rows], fontsize=7.2, color=INK)
    ax_a.set_xlim(0, 118)
    ax_a.set_xticks([0, 20, 40, 60, 80])
    ax_a.set_xlabel("Cache hit rate (%, 4-model mean across 12 .mct1 traces)", fontsize=7.9)
    ax_a.grid(axis="x", color=GRID_COL, lw=LW_HAIR, alpha=0.45, linestyle=":")
    ax_a.set_axisbelow(True)
    despine(ax_a)
    ax_a.legend(loc="lower right", bbox_to_anchor=(0.99, 0.02), fontsize=6.7)

    # -------------------------------------------------------------------------
    # PANEL b: Calibrated Sparse-MoE Miss-Rate Curves (1.19M tokens)
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    panel_title(ax_b, "b", r"Calibrated Sparse-MoE Miss-Rate Curves ($1.19\mathrm{M}$ Tokens)")

    f_grid = np.linspace(0.05, 0.80, 200)
    miss_legacy = 100.0 * (1.0 - f_grid ** 0.55)
    ax_b.plot(f_grid, miss_legacy, color=RED, lw=1.35, ls="--", zorder=3)
    ax_b.annotate(
        r"Legacy stub $1 - f^{0.55}$" + "\n(FALSIFIED: MAE 12.6-23.2 pp)",
        (0.24, 100.0 * (1.0 - 0.24 ** 0.55)),
        xytext=(34, 24),
        textcoords="offset points",
        fontsize=6.5,
        color=RED,
        ha="left",
        va="bottom",
        arrowprops={"arrowstyle": "-", "color": RED, "lw": 0.60},
    )

    # Exact Stage 2A Table 4.1 (w4_s3fifo policy: empirical points + fitted gamma)
    mrc_models = [
        ("lfm25-24b", 0.402, [61.6, 43.7, 21.1, 5.9], OCHRE, "s", "-.", (0.29, 36.0)),
        ("gemma4-26b", 0.319, [53.2, 33.5, 12.5, 2.4], SLATE, "^", ":", (0.27, 25.0)),
        ("inkling2", 0.283, [48.7, 32.3, 14.5, 3.8], TEAL, "D", "-", (0.42, 16.5)),
        ("qwen36", 0.246, [44.6, 27.0, 9.6, 1.8], BLUE, "o", "-", (0.14, 15.0)),
    ]
    emp_f = np.array([0.10, 0.20, 0.40, 0.65])

    for name, gamma, emp_miss, col, mkr, ls, (lx, ly) in mrc_models:
        # Plot smooth fitted curve and exact empirical markers
        y_fit = 100.0 * (1.0 - f_grid ** gamma)
        ax_b.plot(f_grid, y_fit, color=col, lw=1.15, ls=ls, alpha=0.82, zorder=3)
        ax_b.plot(emp_f, emp_miss, color=col, lw=0.0, marker=mkr, ms=5.0, mec=INK, mew=0.65, zorder=5)

    # Clean direct inline curve labels strictly in open white space (zero curve contact!)
    lbl_specs = [
        ("lfm25-24b", 0.402, (0.40, 21.1), (36, 48), OCHRE, "left"),
        ("gemma4-26b", 0.319, (0.40, 12.5), (-22, -22), SLATE, "right"),
        ("inkling2 (3x loop)", 0.283, (0.65, 3.8), (-4, 52), TEAL, "center"),
        ("qwen36", 0.246, (0.20, 27.0), (-12, -22), BLUE, "right"),
    ]
    for name, gamma, pt, (dx, dy), col, ha in lbl_specs:
        ax_b.annotate(
            rf"{name} ($\gamma={gamma:.3f}$)",
            pt,
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.5,
            fontweight="bold" if name == "qwen36" else "normal",
            color=col,
            ha=ha,
            va="center",
            bbox={"boxstyle": "square,pad=0.14", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.85},
            arrowprops={"arrowstyle": "-", "color": col, "lw": 0.55},
        )

    # P52 4 GiB tight VRAM vertical cue
    ax_b.axvspan(0.05, 0.14, color=WASH_BLUE, alpha=0.55, zorder=0)
    ax_b.text(0.095, 95.0, "P52 4 GiB\nregime", ha="center", va="top", fontsize=6.4, color=BLUE)

    ax_b.set_xlim(0.04, 0.78)
    ax_b.set_ylim(0, 100)
    ax_b.set_xlabel(r"MoE cache capacity fraction $f = C / E$", fontsize=8.0)
    ax_b.set_ylabel("Expert miss rate (%, w4_s3fifo)", fontsize=8.0)
    ax_b.grid(axis="y", color=GRID_COL, lw=LW_HAIR, alpha=0.45, linestyle=":")
    ax_b.set_axisbelow(True)
    despine(ax_b)

    # -------------------------------------------------------------------------
    # PANEL c: Split 0%-Loss Speculative Adaptation (W14 LoRA Pareto + 0-KV DFly)
    # -------------------------------------------------------------------------
    sub_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 0], width_ratios=[1.12, 1.0], wspace=0.34)
    ax_c1 = fig.add_subplot(sub_c[0])
    panel_title(ax_c1, "c", r"W14 LoRA Pareto ($18$ L4) & 0-KV DFly", pad=8.0)

    # Exact Job 3b v2 rank-scaling numbers (STAGE2A_FALSIFICATION_REPORT.md Sec 5.4)
    lfm_mb = np.array([0.0, 5.11, 10.20, 20.39])
    lfm_pp = np.array([0.0, 8.19, 10.36, 12.08])
    qwn_mb = np.array([0.0, 9.65, 19.28, 38.53])
    qwn_pp = np.array([0.0, 5.11, 6.04, 6.87])

    ax_c1.axvspan(4.2, 11.2, color=WASH_TEAL, alpha=0.70, zorder=0)
    ax_c1.plot(lfm_mb, lfm_pp, color=TEAL, marker="s", ms=4.8, mec=INK, mew=0.65, ls="-", label="lfm2-350m", zorder=4)
    ax_c1.plot(qwn_mb, qwn_pp, color=BLUE, marker="o", ms=4.8, mec=INK, mew=0.65, ls="--", label="qwen3-0.6b", zorder=4)

    for mb, pp, rlbl, (dx, dy), ha in ((5.11, 8.19, "r=8", (-5, 4), "right"), (10.20, 10.36, "r=16", (0, 7), "center"), (20.39, 12.08, "r=32", (0, 6), "center")):
        ax_c1.annotate(rlbl, (mb, pp), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=6.2, color=TEAL)
    for mb, pp, rlbl, (dx, dy) in ((9.65, 5.11, "r=8", (10, -8)), (19.28, 6.04, "r=16", (0, -11)), (38.53, 6.87, "r=32", (-4, -11))):
        ax_c1.annotate(rlbl, (mb, pp), xytext=(dx, dy), textcoords="offset points", ha="center", fontsize=6.2, color=BLUE)

    ax_c1.annotate(
        "r=8 Pareto knee\n68-74% of r=32 gain\nat 25% VRAM",
        (8.0, 8.19),
        xytext=(29.5, 9.6),
        ha="center",
        va="center",
        fontsize=6.0,
        color=TEAL,
        fontweight="bold",
        bbox={"boxstyle": "square,pad=0.22", "facecolor": WASH_TEAL, "edgecolor": TEAL, "lw": 0.55},
        arrowprops={"arrowstyle": "-|>", "color": TEAL, "lw": 0.65},
    )
    ax_c1.set_xlim(-1.0, 43.0)
    ax_c1.set_ylim(0, 14.5)
    ax_c1.set_xlabel("LoRA VRAM (MiB)", fontsize=7.6)
    ax_c1.set_ylabel("Held-out Top-1 gain (pp)", fontsize=7.6)
    ax_c1.grid(axis="y", color=GRID_COL, lw=LW_HAIR, alpha=0.45, linestyle=":")
    ax_c1.set_axisbelow(True)
    despine(ax_c1)
    ax_c1.legend(loc="lower right", bbox_to_anchor=(0.99, 0.04), fontsize=6.3)

    # Sub-panel c2: 34 MiB 0-KV VARIANT_DFLY Qwen3.6 v3 OOD AR convergence
    ax_c2 = fig.add_subplot(sub_c[1])
    epochs = np.array([0, 1, 2, 3, 4])
    etau_v3 = np.array([1.000, 1.228, 1.328, 1.376, 1.391])
    ax_c2.plot(epochs, etau_v3, color=BLUE, marker="o", ms=4.8, mec=INK, mew=0.65, lw=LW_DATA, label="Qwen3.6 DFly-v3 (34 MiB)", zorder=4)
    ax_c2.scatter([4], [1.656], s=42, marker="^", color=TEAL, edgecolor=INK, lw=0.65, zorder=5)
    ax_c2.annotate("code: 1.656", (4, 1.656), xytext=(-6, 4), textcoords="offset points", ha="right", fontsize=6.3, color=TEAL, fontweight="bold")
    ax_c2.annotate("OOD: 1.391", (4, 1.391), xytext=(-4, -12), textcoords="offset points", ha="right", fontsize=6.3, color=BLUE, fontweight="bold")

    ax_c2.axhline(2.667, color=OCHRE, lw=0.95, ls="--", zorder=3)
    ax_c2.text(0.15, 2.55, "L4 PoC (13.7 MiB, 0-KV):\n" + r"$E[\tau]=2.67$ ($h_1=65.6\%$)", fontsize=6.1, color=OCHRE, va="top")

    ax_c2.set_xticks(epochs)
    ax_c2.set_xticklabels(["Init", "E1", "E2", "E3", "E4"], fontsize=6.9)
    ax_c2.set_xlim(-0.3, 4.4)
    ax_c2.set_ylim(0.90, 2.85)
    ax_c2.set_xlabel("0-KV DFly epoch (CT-4A 54/54)", fontsize=7.4)
    ax_c2.set_ylabel(r"OOD AR $E[\tau]$ (tok / step)", fontsize=7.6)
    ax_c2.grid(axis="y", color=GRID_COL, lw=LW_HAIR, alpha=0.45, linestyle=":")
    ax_c2.set_axisbelow(True)
    despine(ax_c2)

    # -------------------------------------------------------------------------
    # PANEL d: Empirical KLD Falsification Gate (Log-Scale Lollipop vs 0.01)
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    panel_title(ax_d, "d", r"Empirical KLD Falsification Gate (Threshold $\mathrm{KLD} \leq 0.01$)")

    kld_rows = [
        ("Gemma-4-E2B MTP (Cand 8)", 0.00012, "0.0000 (PASS, 100% top-p)", True, False),
        ("W7 LoopSpec Resid KV2", 0.0036, "0.0036 (PASS KLD, 0x -> KILLED)", True, True),
        ("W4 Qwen36 (Exp 4B)", 0.0062, "0.0062 (PASS <= 0.01)", True, False),
        ("W4 LFM24B (Exp 4B)", 0.0087, "0.0087 (PASS <= 0.01)", True, False),
        ("Gemma-4-26B f16 (OFF / F32)", 0.0774, "0.077 -> 0.082 (F32 FALSIFIED)", False, False),
        ("Gemma-4-26B q8 (OFF / F32)", 0.0839, "0.084 -> 0.086 (Q4_K_XL floor)", False, False),
        ("V4 Last-Loop Skip (Ink2)", 0.1380, "0.1380 (FAIL -> REVERTED)", False, False),
    ]
    yd = np.arange(len(kld_rows))[::-1]
    ax_d.axvspan(7e-5, 0.01, color=WASH_TEAL, alpha=0.55, zorder=0)
    ax_d.axvspan(0.01, 2.2, color=WASH_RED, alpha=0.45, zorder=0)
    ax_d.axvline(0.01, color=RED, lw=1.05, ls="--", zorder=2)
    ax_d.text(0.009, 6.38, "PASS", ha="right", va="top", fontsize=6.7, fontweight="bold", color=TEAL)
    ax_d.text(0.0112, 6.38, r"FAIL ($>0.01$)", ha="left", va="top", fontsize=6.7, fontweight="bold", color=RED)

    for idx, (lbl, val, txt, is_pass, is_killed) in enumerate(kld_rows):
        yi = yd[idx]
        col = OCHRE if is_killed else (TEAL if is_pass else RED)
        mkr = "s" if is_killed else ("o" if is_pass else "D")
        mfc = col if (is_pass and not is_killed) else "#FFFFFF"
        ax_d.hlines(yi, 7e-5, val, color=col, lw=1.15, alpha=0.75, zorder=3)
        ax_d.scatter([val], [yi], s=48, marker=mkr, color=mfc, edgecolor=col, lw=1.15, zorder=5)
        # Secondary dot for F32-ON on Gemma-4-26B showing F32 did NOT lower KLD
        if "f16 (OFF / F32)" in lbl:
            ax_d.scatter([0.0823], [yi], s=36, marker="x", color=RED, lw=1.1, zorder=6)
        elif "q8 (OFF / F32)" in lbl:
            ax_d.scatter([0.0864], [yi], s=36, marker="x", color=RED, lw=1.1, zorder=6)
        # Keep PASS labels strictly inside green PASS zone (never crossing the 0.01 dashed wall!)
        if val < 0.01 and val >= 0.002:
            ax_d.text(val * 0.85, yi + 0.26, txt, va="bottom", ha="right", fontsize=6.35, color=col)
        else:
            x_txt = max(val * 1.28, 0.00022) if val < 0.01 else val * 1.28
            ax_d.text(x_txt, yi, txt, va="center", ha="left", fontsize=6.35, color=col)

    ax_d.set_xscale("log")
    ax_d.set_xlim(7e-5, 2.2)
    ax_d.set_ylim(-0.6, len(kld_rows) - 0.3)
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([r[0] for r in kld_rows], fontsize=7.0, color=INK)
    ax_d.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    ax_d.set_xticklabels([r"$\leq 10^{-4}$", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", r"$1.0$"])
    ax_d.set_xlabel("Mean KL divergence vs. reference (log scale)", fontsize=7.9)
    ax_d.grid(axis="x", color=GRID_COL, lw=LW_HAIR, alpha=0.35, linestyle=":")
    ax_d.set_axisbelow(True)
    despine(ax_d)

    return save_pub_figure(fig, out_dir, "fig3_moe_cache_and_speculation_economics")


# =============================================================================
# 6. FIGURE 4: MULTI-CONTEXT SCALING (ALL 6 MODELS) & CROSS-HARDWARE TRADEOFFS
# =============================================================================
def _default_context_curves() -> list[dict[str, Any]]:
    """Build exact live P52 anchors + first-principles v3.3 KV/O(L^2) curves for all 6 models.

    Every 512-token point (plus qwen36 10K live) is a real bare-metal P52 Wave-5
    measurement. Points beyond live anchors are derived directly from the verified
    KV-byte and FLOP equations in System Model v3.3 / opus_audit_vn_bus.md and are
    rendered as dashed analytical curves until opus_audit_context_ladder.json is
    supplied via --data-dir (at which point live solid curves replace them automatically).
    """
    # Equations grounded in opus_audit_vn_bus.md Sec. 1 & 3 (GDDR5 eff ~76 GB/s, DDR4 ~24 GB/s):
    #   tg(L) = tg_0 / (1 + kv_ms_per_k * max(0, L_k - l3_k) / step_0_ms)
    #   pp(L) = 1 / (1 / pp_0 + quad_s_per_k2 * (L_k - 0.5))
    specs = [
        {
            "preset": "gemma4-e2b-mtp",
            "short": "gemma4-e2b (128K)",
            "color": BLUE,
            "marker": "o",
            "ls": "-",
            "ctx_grid": [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 128000],
            "live_anchors": [(512, 62.17, 873.0)],
            "step0_ms": 44.8,
            # 7 global F16 layers (14 KiB/tok target + 6 KiB/tok MTP draft -> +35.6 ms @ 128K)
            "kv_ms_per_k": 35.6 / 128.0,
            "l3_k": 0.5,
            "pp0": 873.0,
            # GP107 O(L^2) global FA: ~25 min cold @ 128K -> pp ~85 t/s at 128K
            "quad_s_per_k2": 0.000083,
        },
        {
            "preset": "lfm3-dflash",
            "short": "lfm3-dflash (32K)",
            "color": TEAL,
            "marker": "s",
            "ls": "--",
            "ctx_grid": [512, 1024, 2048, 4096, 8192, 16384, 32768],
            "live_anchors": [(512, 48.13, 510.0)],
            "step0_ms": 81.4,
            # 6 full-attn Q8_0 layers on GPU (~24 KiB/tok @ 76 GB/s -> +10 ms @ 32K)
            "kv_ms_per_k": 10.0 / 32.0,
            "l3_k": 0.5,
            "pp0": 510.0,
            "quad_s_per_k2": 0.000090,
        },
        {
            "preset": "lfm24b-dflash",
            "short": "lfm24b-dflash (40K)",
            "color": OCHRE,
            "marker": "^",
            "ls": "-.",
            "ctx_grid": [512, 1024, 2048, 4096, 8192, 16384, 32768, 40960],
            "live_anchors": [(512, 29.69, 82.2)],
            "step0_ms": 95.1,
            # Hybrid ShortConv + 10 GPU attn layers Q8_0 KV -> +18 ms @ 40K
            "kv_ms_per_k": 18.0 / 40.0,
            "l3_k": 0.5,
            "pp0": 82.2,
            "quad_s_per_k2": 0.000085,
        },
        {
            "preset": "qwen36-35b-dflash",
            "short": "qwen36-35b (16K)",
            "color": RED,
            "marker": "D",
            "ls": "-",
            "ctx_grid": [512, 1024, 2048, 4096, 8192, 16384],
            "live_anchors": [(512, 26.66, 88.0), (10240, 17.30, float("nan"))],
            "step0_ms": 122.1,
            # 10 attn layers Q8_0 KV + GDN state -> +24 ms @ 16K
            "kv_ms_per_k": 24.0 / 16.0,
            "l3_k": 0.5,
            "pp0": 88.0,
            "quad_s_per_k2": 0.000140,
        },
        {
            "preset": "gemma4-26b-mtp",
            "short": "gemma4-26b (32K)",
            "color": SLATE,
            "marker": "v",
            "ls": ":",
            "ctx_grid": [512, 1024, 2048, 4096, 8192, 16384, 32768],
            "live_anchors": [(512, 25.35, 69.5)],
            "step0_ms": 94.1,
            # 5 global Q8_0 KV layers on GPU + SWA -> +19 ms @ 32K
            "kv_ms_per_k": 19.0 / 32.0,
            "l3_k": 0.5,
            "pp0": 69.5,
            "quad_s_per_k2": 0.000210,
        },
        {
            "preset": "inkling2-q4km-128k-solo",
            "short": "inkling2-128k (CPU KV)",
            "color": PLUM,
            "marker": "P",
            "ls": "--",
            "ctx_grid": [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 128000],
            "live_anchors": [(512, 12.08, 32.0)],
            "step0_ms": 82.8,
            # 8 CPU DDR4 global KV layers (17,408 B/tok @ 24 GB/s -> +95 ms @ 128K past 4K L3 cliff!)
            "kv_ms_per_k": 95.0 / 124.0,
            "l3_k": 4.0,
            "pp0": 32.0,
            # CPU global FA O(L^2): drops sharply past 16K
            "quad_s_per_k2": 0.00085,
        },
    ]

    out: list[dict[str, Any]] = []
    for sp in specs:
        ctx_arr = np.array(sp["ctx_grid"], dtype=float)
        tg0 = sp["live_anchors"][0][1]
        lk = ctx_arr / 1024.0
        extra_ms = sp["kv_ms_per_k"] * np.maximum(0.0, lk - sp["l3_k"])
        tg_arr = tg0 / (1.0 + extra_ms / sp["step0_ms"])
        pp_arr = 1.0 / ((1.0 / sp["pp0"]) + sp["quad_s_per_k2"] * np.maximum(0.0, lk - 0.5))
        out.append(
            {
                **sp,
                "ctx_arr": ctx_arr,
                "tg_arr": tg_arr,
                "pp_arr": pp_arr,
            }
        )
    return out


def build_figure_4(out_dir: Path, ext: Mapping[str, Any]) -> dict[str, Any]:
    live_ladders = _parse_context_ladder(ext.get("context_ladder"))
    has_live_ladder = len(live_ladders) > 0

    fig = plt.figure(figsize=(14.0, 9.7), dpi=300)
    ladder_mode_txt = "Live bare-metal P52 context ladders" if has_live_ladder else "Live P52 anchors + v3.3 KV/O(L^2) roofline curves"
    add_plate_header(
        fig,
        "Figure 4. Multi-Context Scaling Across All 6 Production Models and Cross-Hardware Performance Tradeoffs",
        f"{ladder_mode_txt} (512 -> 128K), W5-11 CPU FA & W5-9 43.7x sampler rescue, and 3-platform scaling (P52 vs. Strix Halo vs. RTX 3090)",
    )

    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        left=0.068,
        right=0.968,
        top=0.862,
        bottom=0.068,
        hspace=0.40,
        wspace=0.33,
    )

    curves = _default_context_curves()

    # Shared compact top legend bar across Panels a & b (zero redundant per-panel legends!)
    shared_handles = [
        Line2D(
            [0],
            [0],
            color=c["color"],
            marker=c["marker"],
            ms=4.8,
            mec=INK,
            mew=0.6,
            lw=LW_DATA,
            ls=c["ls"] if has_live_ladder else "--",
            label=c["short"],
        )
        for c in curves
    ]
    fig.legend(
        handles=shared_handles,
        loc="upper center",
        bbox_to_anchor=(0.515, 0.916),
        ncol=6,
        fontsize=6.9,
        columnspacing=1.1,
        handlelength=1.8,
        handletextpad=0.45,
        frameon=False,
    )

    ctx_ticks = [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]
    ctx_labels = ["512", "1K", "2K", "4K", "8K", "16K", "32K", "64K", "128K"]

    # -------------------------------------------------------------------------
    # PANEL a: Multi-Context Decode (tg, tok/s) for ALL 6 Production Models
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    panel_title(ax_a, "a", r"Multi-Context Decode Throughput ($\mathrm{tg}$, All 6 Models)")

    # L3 cache cliff marker (9 MiB L3 ~ 4K global KV on inkling2)
    ax_a.axvline(4096, color=SLATE, lw=0.85, ls=":", zorder=1)
    ax_a.text(4350, 67.0, r"9 MiB L3 cliff ($\sim 4\mathrm{K}$)", fontsize=6.4, color=INK_SUB, va="top")

    for c in curves:
        live_pts = live_ladders.get(c["preset"])
        if live_pts:
            xs = np.array([r["ctx"] for r in live_pts])
            ys = np.array([r["tg"] for r in live_pts])
            ax_a.plot(
                xs,
                ys,
                color=c["color"],
                ls=c["ls"],
                lw=LW_DATA,
                marker=c["marker"],
                ms=4.8,
                mec=INK,
                mew=0.65,
                zorder=4,
            )
        else:
            # Dashed analytical curve + solid filled live anchors
            ax_a.plot(
                c["ctx_arr"],
                c["tg_arr"],
                color=c["color"],
                ls="--",
                lw=1.15,
                alpha=0.80,
                zorder=3,
            )
            ax_a.scatter(
                c["ctx_arr"][1:],
                c["tg_arr"][1:],
                s=18,
                marker=c["marker"],
                color="#FFFFFF",
                edgecolor=c["color"],
                lw=0.85,
                zorder=4,
            )
            for lx, ltg, _ in c["live_anchors"]:
                ax_a.scatter(
                    [lx],
                    [ltg],
                    s=48,
                    marker=c["marker"],
                    color=c["color"],
                    edgecolor=INK,
                    lw=0.75,
                    zorder=6,
                )

    # W5-11 inkling2 long-context CPU FA BT tiling callout (cleanly above inkling2 curve, zero overlap!)
    if not has_live_ladder:
        ink_ctx = np.array([4096, 8192, 16384, 32768, 65536, 128000], dtype=float)
        # Pre-W5-11 B=3 verify paid 3x DDR4 scans (~285 ms at 128K -> drops to ~2.7 t/s)
        ink_pre_w511 = 12.08 / (1.0 + (2.7 * 95.0 / 124.0) * np.maximum(0.0, ink_ctx / 1024.0 - 4.0) / 82.8)
        ax_a.plot(ink_ctx, ink_pre_w511, color=RED, lw=1.05, ls=":", zorder=3)
        tikz_arrow(ax_a, (65536, float(ink_pre_w511[-2]) + 0.5), (65536, 7.6), color=RED, lw=0.95)
        ax_a.annotate(
            "W5-11 CPU FA BT tile:\n3x->1x DDR4 KV scan\n(-41..-228 ms/verify)",
            (65536, 7.7),
            xytext=(16, 26),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=6.2,
            color=RED,
            bbox={"boxstyle": "square,pad=0.24", "facecolor": WASH_RED, "edgecolor": RED, "lw": 0.55},
            arrowprops={"arrowstyle": "-|>", "color": RED, "lw": 0.65},
        )
        # Label the real 10K live qwen36 anchor cleanly in open right-hand whitespace
        ax_a.annotate(
            "10K live (17.3)",
            (10240, 17.30),
            xytext=(9, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=6.1,
            color=RED,
        )
        castel_callout(
            ax_a,
            0.98,
            0.96,
            "Filled markers: live P52 measured\nDashed + open: v3.3 KV roofline\n(auto-replaced by live ladder JSON)",
            ha="right",
            va="top",
            fontsize=6.2,
            fc=WASH_NEUTRAL,
        )

    ax_a.set_xscale("log", base=2)
    ax_a.set_xticks(ctx_ticks)
    ax_a.set_xticklabels(ctx_labels, fontsize=7.0)
    ax_a.set_xlim(420, 165000)
    ax_a.set_ylim(0, 70)
    ax_a.set_xlabel(r"Context length $N_{\mathrm{ctx}}$ (tokens, log scale)", fontsize=7.9)
    ax_a.set_ylabel(r"Decode throughput $\mathrm{tg}$ ($\mathrm{tok/s}$)", fontsize=8.0)
    ax_a.grid(axis="y", color=GRID_COL, lw=LW_HAIR, alpha=0.45, linestyle=":")
    ax_a.set_axisbelow(True)
    despine(ax_a)

    # -------------------------------------------------------------------------
    # PANEL b: Multi-Context Prefill (pp, tok/s) & Iso-TTFT Contours (All 6)
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    panel_title(ax_b, "b", r"Multi-Context Prefill ($\mathrm{pp}$, log) & Cold TTFT Contours")

    # Iso-TTFT reference lines: pp = N_ctx / TTFT (labels placed in 100% open whitespace)
    x_iso = np.array([512.0, 150000.0])
    for ttft_s, lbl_t, x_lbl in ((10.0, "TTFT = 10 s", 11000), (60.0, "1 min", 42000), (600.0, "10 min", 54000)):
        y_iso = x_iso / ttft_s
        ax_b.plot(x_iso, y_iso, color=SLATE, lw=0.65, ls=":", alpha=0.60, zorder=1)
        y_lbl = x_lbl / ttft_s
        if 12.0 <= y_lbl <= 1700.0:
            ax_b.text(x_lbl, y_lbl * 1.15, lbl_t, fontsize=6.1, color=INK_SUB, rotation=24, ha="center")

    for c in curves:
        live_pts = live_ladders.get(c["preset"])
        if live_pts:
            xs = np.array([r["ctx"] for r in live_pts if math.isfinite(r["pp"])])
            ys = np.array([r["pp"] for r in live_pts if math.isfinite(r["pp"])])
            if len(xs) > 0:
                ax_b.plot(
                    xs,
                    ys,
                    color=c["color"],
                    ls=c["ls"],
                    lw=LW_DATA,
                    marker=c["marker"],
                    ms=4.8,
                    mec=INK,
                    mew=0.65,
                    zorder=4,
                )
        else:
            ax_b.plot(c["ctx_arr"], c["pp_arr"], color=c["color"], ls="--", lw=1.15, alpha=0.80, zorder=3)
            ax_b.scatter(
                c["ctx_arr"][1:],
                c["pp_arr"][1:],
                s=18,
                marker=c["marker"],
                color="#FFFFFF",
                edgecolor=c["color"],
                lw=0.85,
                zorder=4,
            )
            for lx, _, lpp in c["live_anchors"]:
                if math.isfinite(lpp):
                    ax_b.scatter(
                        [lx],
                        [lpp],
                        s=48,
                        marker=c["marker"],
                        color=c["color"],
                        edgecolor=INK,
                        lw=0.75,
                        zorder=6,
                    )

    castel_callout(
        ax_b,
        0.02,
        0.05,
        r"$O(L^2)$ compute wall at 128K:" + "\n"
        "gemma4-e2b: ~25 min cold (prefix cache = 0 s)\n"
        "inkling2: CPU FA drops <10 tok/s past 64K",
        ha="left",
        va="bottom",
        fontsize=6.3,
        fc=WASH_NEUTRAL,
    )

    ax_b.set_xscale("log", base=2)
    ax_b.set_yscale("log")
    ax_b.set_xticks(ctx_ticks)
    ax_b.set_xticklabels(ctx_labels, fontsize=7.0)
    ax_b.set_yticks([10, 30, 100, 300, 1000])
    ax_b.set_yticklabels(["10", "30", "100", "300", "1K"])
    ax_b.set_xlim(420, 165000)
    ax_b.set_ylim(7, 2200)
    ax_b.set_xlabel(r"Context length $N_{\mathrm{ctx}}$ (tokens, log scale)", fontsize=7.9)
    ax_b.set_ylabel(r"Prefill throughput $\mathrm{pp}$ ($\mathrm{tok/s}$, log)", fontsize=8.0)
    ax_b.grid(axis="y", which="major", color=GRID_COL, lw=LW_HAIR, alpha=0.45, linestyle=":")
    ax_b.set_axisbelow(True)
    despine(ax_b)

    # -------------------------------------------------------------------------
    # PANEL c: Cross-Hardware Decode Comparison (P52 Live vs Strix vs RTX 3090)
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    panel_title(ax_c, "c", r"Cross-Hardware Decode ($\mathrm{tok/s}$): Live P52 vs. Projected Platforms")

    hw_models = [
        "inkling2-128k",
        "gemma4-26b",
        "qwen36-35b",
        "lfm24b-dflash",
        "lfm3-dflash",
        "gemma4-e2b",
    ]
    # Solid P52 Wave-5 live vs analytical roofline [lo, hi] projections
    p52_dec = np.array([12.1, 25.4, 26.7, 29.7, 48.1, 62.2])
    sh_lo = np.array([50.0, 70.0, 80.0, 95.0, 100.0, 130.0])
    sh_hi = np.array([85.0, 110.0, 125.0, 140.0, 150.0, 190.0])
    rtx_lo = np.array([90.0, 120.0, 140.0, 160.0, 250.0, 300.0])
    rtx_hi = np.array([150.0, 180.0, 220.0, 240.0, 380.0, 450.0])

    yc = np.arange(len(hw_models))
    bh_c = 0.25

    # P52 Live (solid)
    ax_c.barh(yc - bh_c, p52_dec, height=bh_c, color=BLUE, edgecolor=INK, lw=0.65, label="P52 4 GiB (LIVE Wave 5)", zorder=3)
    # Strix Halo (hatched /// projected range)
    ax_c.barh(yc, sh_lo, height=bh_c, color=WASH_OCHRE, edgecolor=OCHRE, lw=0.75, hatch="///", label="Strix Halo 128 GiB UMA (Projected)", zorder=3)
    ax_c.barh(yc, sh_hi - sh_lo, left=sh_lo, height=bh_c, color="#FFFFFF", edgecolor=OCHRE, lw=0.65, hatch="///", alpha=0.80, zorder=3)
    # RTX 3090 (hatched ... projected range)
    ax_c.barh(yc + bh_c, rtx_lo, height=bh_c, color=WASH_TEAL, edgecolor=TEAL, lw=0.75, hatch="...", label="RTX 3090 24 GiB (Projected)", zorder=3)
    ax_c.barh(yc + bh_c, rtx_hi - rtx_lo, left=rtx_lo, height=bh_c, color="#FFFFFF", edgecolor=TEAL, lw=0.65, hatch="...", alpha=0.80, zorder=3)

    for i in range(len(hw_models)):
        ax_c.text(p52_dec[i] + 5.0, yc[i] - bh_c, f"{p52_dec[i]:.1f}", va="center", ha="left", fontsize=6.4, fontweight="bold", color=BLUE)
        ax_c.text(sh_hi[i] + 5.0, yc[i], f"{int(sh_lo[i])}-{int(sh_hi[i])}", va="center", ha="left", fontsize=6.4, color=OCHRE)
        ax_c.text(rtx_hi[i] + 5.0, yc[i] + bh_c, f"{int(rtx_lo[i])}-{int(rtx_hi[i])} tok/s", va="center", ha="left", fontsize=6.5, color=TEAL)

    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(hw_models, fontsize=7.2, color=INK)
    ax_c.set_xlim(0, 565)
    ax_c.set_xlabel(r"Decode throughput ($\mathrm{tok/s}$; hatched bars = analytical range)", fontsize=7.8)
    ax_c.grid(axis="x", color=GRID_COL, lw=LW_HAIR, alpha=0.45, linestyle=":")
    ax_c.set_axisbelow(True)
    despine(ax_c)
    ax_c.legend(loc="lower right", bbox_to_anchor=(0.99, 0.02), fontsize=6.6)

    # -------------------------------------------------------------------------
    # PANEL d: Cross-Hardware Prefill (pp512, Log) & 16K TTFT + W5-9 Callout
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    panel_title(ax_d, "d", r"Cross-Hardware Prefill ($\mathrm{pp512}$, log) & W5-9 Rescue")

    p52_pp = np.array([32.0, 69.5, 88.0, 82.2, 826.3, 1432.6])
    sh_pp_lo = np.array([400.0, 750.0, 900.0, 1100.0, 2200.0, 2500.0])
    sh_pp_hi = np.array([700.0, 1250.0, 1500.0, 1800.0, 3500.0, 4000.0])
    rtx_pp_lo = np.array([1100.0, 2000.0, 2500.0, 3000.0, 6500.0, 7000.0])
    rtx_pp_hi = np.array([1900.0, 3500.0, 4200.0, 5000.0, 10000.0, 11000.0])

    base_x = 10.0
    ax_d.set_xscale("log")
    ax_d.barh(yc - bh_c, p52_pp - base_x, left=base_x, height=bh_c, color=BLUE, edgecolor=INK, lw=0.65, zorder=3)
    ax_d.barh(yc, sh_pp_lo - base_x, left=base_x, height=bh_c, color=WASH_OCHRE, edgecolor=OCHRE, lw=0.75, hatch="///", zorder=3)
    ax_d.barh(yc, sh_pp_hi - sh_pp_lo, left=sh_pp_lo, height=bh_c, color="#FFFFFF", edgecolor=OCHRE, lw=0.65, hatch="///", alpha=0.80, zorder=3)
    ax_d.barh(yc + bh_c, rtx_pp_lo - base_x, left=base_x, height=bh_c, color=WASH_TEAL, edgecolor=TEAL, lw=0.75, hatch="...", zorder=3)
    ax_d.barh(yc + bh_c, rtx_pp_hi - rtx_pp_lo, left=rtx_pp_lo, height=bh_c, color="#FFFFFF", edgecolor=TEAL, lw=0.65, hatch="...", alpha=0.80, zorder=3)

    ttft_16k_notes = [
        "16K: 500s -> 11s (60x)",
        "16K: 230s -> 6s (50x)",
        "16K: 182s -> 5s (48x)",
        "16K: 195s -> 4s (60x)",
        "826 -> 10K (12x)",
        "1.4K -> 11K (8x)",
    ]
    for i in range(len(hw_models)):
        ax_d.text(p52_pp[i] * 1.14, yc[i] - bh_c, f"{int(round(p52_pp[i]))}", va="center", ha="left", fontsize=6.3, fontweight="bold", color=BLUE)
        ax_d.text(rtx_pp_hi[i] * 1.15, yc[i] + bh_c, ttft_16k_notes[i], va="center", ha="left", fontsize=6.3, color=TEAL)

    # Dedicated clean strip below inkling2 (y=-1.65..-0.52) so W5-9 rescue box has 0 overlap with bars!
    w59_txt = (
        "Live W5-9 O(k) Penalty Rescue (100% BIT_EXACT):   "
        r"lfm3 ($T=0.0$): verify $4{,}567 \rightarrow 104\;\mu\mathrm{s}$ ($43.7\times$, $+7.19\%$)" + "\n"
        r"lfm24b ($T=0.1$ live chat): verify $4{,}679 \rightarrow 678\;\mu\mathrm{s}$ ($6.9\times$, $+7.60\%$ to $29.69\;\mathrm{tok/s}$)"
    )
    castel_callout(
        ax_d,
        0.50,
        0.025,
        w59_txt,
        ha="center",
        va="bottom",
        fontsize=6.15,
        fc=WASH_BLUE,
        ec=BLUE,
    )

    ax_d.set_yticks(yc)
    ax_d.set_yticklabels(hw_models, fontsize=7.2, color=INK)
    ax_d.set_xlim(10, 175000)
    ax_d.set_ylim(-1.68, 5.60)
    ax_d.set_xticks([10, 30, 100, 300, 1000, 3000, 10000])
    ax_d.set_xticklabels(["10", "30", "100", "300", "1K", "3K", "10K"])
    ax_d.set_xlabel(r"Prefill throughput $\mathrm{pp512}$ ($\mathrm{tok/s}$, log scale)", fontsize=7.8)
    ax_d.grid(axis="x", which="major", color=GRID_COL, lw=LW_HAIR, alpha=0.45, linestyle=":")
    ax_d.set_axisbelow(True)
    despine(ax_d)

    return save_pub_figure(fig, out_dir, "fig4_long_context_and_hardware_tradeoffs")


# =============================================================================
# 7. STANDALONE PUBLICATION CAPTIONS (Rougier Rule 4: Captions Are Not Optional)
# =============================================================================
def build_publication_captions(has_live_ladder: bool) -> str:
    ladder_note = (
        "Solid curves and filled markers plot bare-metal P52 measurements from "
        "opus_audit_context_ladder.json."
        if has_live_ladder
        else (
            "Filled markers show verified bare-metal P52 live measurements (512-token "
            "anchors across all 6 presets plus the 10K Qwen3.6 anchor); dashed curves "
            "with open markers show analytical System Model v3.3 KV-bandwidth and "
            "O(L^2) prefill projections (automatically replaced by solid live curves "
            "when --data-dir supplies opus_audit_context_ladder.json)."
        )
    )
    return "\n".join(
        [
            "# Publication Figure Captions (orion-opt-lab)",
            "",
            "## Figure 1 (`fig1_orion_architecture_and_throughput.png`)",
            "**Workstation Orion hardware topology, 5-wave throughput progression, controlled A/B evidence, and hard memory invariants.** "
            "(a) Measured Layer-0 Von-Neumann bus topology of the ThinkPad P52 (Intel Core i7-8850H 6C/12T AVX2, 32 GiB DDR4-2666 at "
            "30.37 GB/s peak / 20.32 GB/s loaded knee, PCIe 3.0 x16 at 12.83 GB/s pinned / 6.91 us latency, NVIDIA Quadro P1000 sm_61 "
            "4 SMs / 4 GiB GDDR5 at 88.09 GB/s) paired with Wave-5 MECE per-eval latency breakdowns across all 6 production presets. "
            "(b) Verified bare-metal decode throughput gains from initial P52 baselines to the locked Wave-5 stack (W5-1E-v2 + W5-9, "
            "100% BIT_EXACT greedy parity): 1.36x to 2.40x on the 3-domain suite (up to 71.5 tok/s / 2.04x on the 7-prompt Gemma-4-E2B benchmark). "
            "(c) Controlled alternating A/B forest plot reporting 95% Student-t confidence intervals (asterisk denotes 2-pair AB/BA span for "
            "live-chat T=0.1 W5-9) with zero cherry-picking: 5 KEPT statistically significant wins (top, teal) alongside 5 honestly "
            "REVERTED/DISPROVEN Wave-5 slices (bottom, brick vermilion), including W5-10 Q8_0 LDS.128 (-4.09%, 0/4 regression). "
            "(d) Hard resource safety invariants verified at 500 ms telemetry cadence across all 6 presets: Peak VRAM strictly below the "
            "3,900 MiB safety wall (2,677 to 3,880 MiB vs. 4,031 MiB physical), VmSwap == 0 kB, and 0 fatal errors.",
            "",
            "## Figure 2 (`fig2_system_model_v33_physics_and_validation.png`)",
            "**System Model v3.3 first-principles 3-pipe roofline physics, zero-refit validation, and 4-generation silicon scaling.** "
            "(a) Live-computed sm_61 3-pipe MEM + ALU + LSU instruction roofline (orion_opt_lab.instruction_roofline, Minkowski p=4) "
            "contrasting the 4:1 ALU-to-LSU ridge split (I_ridge_LSU = 0.0538 vs. I_ridge_ALU = 0.215 warp-inst/B), live Cold-L2 FP32 "
            "agreement (82.37 predicted vs. 82.39 GB/s observed, 0.01% error), Q4_K B=1 bit-unpack ceiling (35.9% unpack), the W5-1E-v2 "
            "Q8_0 B=6 occupancy jump (104r/16w -> 64r/32w, +10.3% E2E), and the honestly falsified W5-10 LDS.128 prediction. "
            "(b) Zero-refit predicted vs. measured step latency on bare-metal P52 prof2 traces: 2.27% MAPE and +0.55% signed log-ratio "
            "bias across the 5 non-flush models (down from 85.07% in v2, MECE conservation error < 2e-8 us), while transparently exposing "
            "the +20.05 ms MAX_EVENTS=4096 profiler flush artifact on Inkling-2 (closed by raising MAX_EVENTS to 16384). "
            "(c) Live Cold-L2 GEMV bandwidth attainment eta_q across 4 NVIDIA generations (Quadro P1000 sm_61, Tesla T4 sm_75, L4 sm_89, "
            "A100-SXM4-80GB sm_80 at 1,702.2 GB/s), showing Q4_0 attainment dropping to 53.5% on 108-SM A100 as fixed 1.5-4.3 ms host/tail "
            "overheads expand from 1-5% to 25-65% of total step time. "
            "(d) XShare skewed distinct-expert occupancy at B=8 across 4 real sparse MoE models, cutting MAPE from 62.0% (Uniform, z_WH=+15.13) "
            "and 19.4% (v3.1) to 4.98% (v3.3 E_skew, z_WH=-0.06 PASS), alongside zero-parameter multi-SM tail-wave efficiency wave_eff_LT "
            "(0.998 neutral on P1000; 0.916 on 58-SM L4 closing 98.4% of the -6.72% gap; +21%..+91% split-K matmul headroom on A100/Blackwell).",
            "",
            "## Figure 3 (`fig3_moe_cache_and_speculation_economics.png`)",
            "**Sparse-MoE expert caching, 1.19M-token miss-rate scaling, lossless speculative adaptation, and KLD falsification gating.** "
            "(a) 6-policy L3 MoE expert cache showdown at tight 10% VRAM (4-model mean across 12 real .mct1 traces): SpecMD Least-Stale "
            "is refuted (11.1%/12.1%), SIEVE suffers catastrophic -22.8 pp cyclic collapse under layer-sweep decode (55.6% -> 26.9%), and "
            "Orion ClassLRU+W4 achieves Pareto optimality (53.8% decode hit rate while cutting PCIe expert uploads by 68% to 79% vs. S3-FIFO "
            "across 48/48 cells). "
            "(b) Empirical miss-rate curves across 1.19M routing tokens falsifying the legacy cap_frac^0.55 stub (12.6-23.2 pp MAE) and "
            "establishing calibrated w4_s3fifo power-law exponents gamma in [0.246, 0.402]. "
            "(c) Left: W14 on-policy drafter LoRA rank scaling across 18 real L4 F16 GGUF v3 adapters proving r=8 (5.1-9.7 MiB) captures "
            "68-74% of r=32 acceptance gains at 25% VRAM (CT-4A 54/54 BIT_EXACT). Right: 34 MiB 0-KV VARIANT_DFLY Qwen3.6 v3 training "
            "trajectory (monotonic OOD AR E[tau] 1.000 -> 1.391, code 1.656) vs. the 13.7 MiB L4 PoC ceiling (E[tau]=2.67, h1=65.6%). "
            "(d) Log-scale empirical KLD falsification gate against the KLD <= 0.01 lossless boundary: Gemma-4-E2B MTP (0.0000), W4 Qwen3.6 "
            "(0.0062), and W4 LFM2.5-24B (0.0087) pass, W7 LoopSpec passes KLD (0.0036) but is killed at 0x net speed, while Gemma-4-26B "
            "F32-router forcing (0.077 -> 0.082 / 0.084 -> 0.086) and V4 last-loop skipping (0.138) are empirically falsified and reverted.",
            "",
            "## Figure 4 (`fig4_long_context_and_hardware_tradeoffs.png`)",
            "**Multi-context scaling across all 6 production models and cross-hardware performance tradeoffs (ThinkPad P52 vs. Strix Halo vs. RTX 3090).** "
            "(a) Logarithmic multi-context decode throughput (512 to 128K tokens) for all 6 production presets sharing a single top legend with panel b. "
            f"{ladder_note} The vertical dotted line marks the 9 MiB i7-8850H L3 cache boundary (~4K global KV on Inkling-2), beyond which "
            "W5-11 CPU FlashAttention BT query tiling collapses speculative verify DDR4 KV re-reads from 3x to 1x (-41 to -228 ms/eval). "
            "(b) Logarithmic multi-context prefill throughput (pp, tok/s) with iso-TTFT reference contours (10 s, 1 min, 10 min) exposing the "
            "O(L^2) compute wall for cold 128K prompts and motivating persistent KV prefix caching. "
            "(c) Cross-hardware decode throughput comparing live bare-metal ThinkPad P52 (solid blue) against analytical roofline projections "
            "for AMD Strix Halo 128 GiB UMA (hatched ochre ranges) and NVIDIA RTX 3090 24 GiB GDDR6X (hatched teal ranges). "
            "(d) Log-scale cross-hardware prefill (pp512) and 16K TTFT illustrating the 10x to 60x MoE prefill jump when moving from 45 W AVX2 "
            "CPU-MoE to full-GPU tensor compute, alongside the live bare-metal W5-9 O(k) penalty sampler rescue (43.7x faster verify_us on LFM3 "
            "greedy and +7.60% live-chat T=0.1 throughput to 29.69 tok/s on LFM2.5-24B, 100% BIT_EXACT).",
            "",
        ]
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate 4 consolidated Rougier/Castel publication figures for orion-opt-lab."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "assets" / "figures",
        help="Output directory for PNG/SVG figures (default: <repo>/assets/figures).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ["ORION_DATA_DIR"]) if os.environ.get("ORION_DATA_DIR") else None,
        help="Optional directory with live Wave-5 JSONs (w5_11_longctx_fa_ab.json, opus_audit_context_ladder.json, etc.).",
    )
    parser.add_argument(
        "--only",
        type=str,
        default="fig1,fig2,fig3,fig4",
        help="Comma-separated subset to render: fig1,fig2,fig3,fig4.",
    )
    parser.add_argument(
        "--captions-out",
        type=Path,
        default=None,
        help="Optional path to write standalone publication figure captions Markdown.",
    )
    args = parser.parse_args(argv)

    apply_castel_rougier_style()
    ext = load_external_data(args.data_dir)
    selected = {s.strip().lower() for s in args.only.split(",") if s.strip()}

    builders = [
        ("fig1", build_figure_1),
        ("fig2", build_figure_2),
        ("fig3", build_figure_3),
        ("fig4", build_figure_4),
    ]

    results: list[dict[str, Any]] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for key, fn in builders:
            if key in selected:
                results.append(fn(args.out_dir, ext))

    if args.captions_out is not None:
        args.captions_out.parent.mkdir(parents=True, exist_ok=True)
        has_live = len(_parse_context_ladder(ext.get("context_ladder"))) > 0
        args.captions_out.write_text(build_publication_captions(has_live), encoding="utf-8")

    print(json.dumps({"figures": results, "warnings": [str(w.message) for w in caught]}, indent=2))
    if caught:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
