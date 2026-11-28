#!/usr/bin/env python3
"""Generate 4 consolidated publication-grade scientific figures for orion-opt-lab.

Design Standard:
  Strictly follows Rougier, Droettboom & Bourne (2014) "Ten Simple Rules for
  Better Figures" (PLOS Comput Biol 10(9): e1003833):
    - Clean sans-serif typography (DejaVu Sans) at generous readable sizes
    - Pure #FFFFFF canvas everywhere (zero tinted background bands, zero boxes)
    - Highlight vs. neutral gray hierarchy (Okabe-Ito focal blue/teal + vermilion
      alert reserved strictly for key focal findings; baselines/projections gray)
    - Redundant encoding (distinct markers, line styles, hatches) for B&W safety
    - 100% plain-English, self-explanatory labels with zero unexplained jargon
    - Standalone plain-English captions ("Takeaway / How to read this figure")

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
# 1. ROUGIER (2014) DESIGN TOKENS: Highlight vs. Neutral Gray, Pure White Canvas
# =============================================================================
INK = "#111827"         # Primary text & strong strokes
INK_MID = "#374151"     # Secondary labels
INK_SUB = "#4B5563"     # Subtitles & muted annotations
GRAY_DARK = "#4B5563"   # Secondary series dark gray
GRAY_MID = "#9CA3AF"    # Neutral gray bars / secondary curves
GRAY_LIGHT = "#D1D5DB"  # Baseline bars / light fill
GRAY_PALE = "#E5E7EB"   # Softest baseline fill
GRID_COL = "#E5E7EB"    # Subtle horizontal gridlines

# Okabe-Ito colorblind-safe focal accents (used strictly to spotlight key messages)
FOCAL_BLUE = "#0072B2"  # Primary spotlight: live verified Orion data / wins
FOCAL_TEAL = "#009E73"  # Secondary spotlight: Pareto winner / passed gate
ALERT_RED = "#D55E00"   # Alert spotlight: bottlenecks / reverted / rejected
MUTED_AMBER = "#B45309" # Sparing contrast only where 6 models coexist in Fig 4

LW_HAIR = 0.60
LW_SPINE = 0.85
LW_REF = 1.00
LW_DATA = 1.80


def apply_rougier_style() -> None:
    """Apply strict Rougier et al. (2014) PLOS Comput Biol sans-serif defaults."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "svg.fonttype": "none",
            "axes.unicode_minus": False,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "axes.edgecolor": INK_MID,
            "axes.linewidth": LW_SPINE,
            "axes.labelcolor": INK,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.0,
            "xtick.color": INK_MID,
            "ytick.color": INK_MID,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "xtick.major.width": LW_HAIR,
            "ytick.major.width": LW_HAIR,
            "xtick.minor.width": 0.45,
            "ytick.minor.width": 0.45,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": LW_DATA,
            "hatch.linewidth": 0.65,
            "legend.frameon": False,
            "legend.fontsize": 8.0,
        }
    )


def despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def panel_title(ax: plt.Axes, letter: str, text: str, pad: float = 9.0) -> None:
    """Clean Rougier bold sans-serif panel title aligned flush left."""
    ax.set_title(
        f"{letter}   {text}",
        loc="left",
        pad=pad,
        fontsize=10.3,
        fontweight="bold",
        color=INK,
    )


def add_figure_header(fig: plt.Figure, title: str, subtitle: str, *, left_x: float = 0.032) -> None:
    """Clean sans-serif title + plain-English 1-line subtitle + thin divider."""
    fig.text(left_x, 0.976, title, ha="left", va="top", fontsize=13.5, fontweight="bold", color=INK)
    fig.text(left_x, 0.949, subtitle, ha="left", va="top", fontsize=9.0, color=INK_SUB)
    fig.add_artist(
        Line2D(
            [left_x, 0.972],
            [0.928, 0.928],
            transform=fig.transFigure,
            color=GRAY_LIGHT,
            linewidth=0.85,
        )
    )


def draw_arrow(
    ax: plt.Axes,
    xy_start: tuple[float, float],
    xy_end: tuple[float, float],
    *,
    color: str = INK,
    lw: float = 1.2,
    style: str = "-|>",
    rad: float = 0.0,
    ls: str = "-",
    head_len: float = 4.6,
    head_wid: float = 2.6,
    zorder: int = 5,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            xy_start,
            xy_end,
            arrowstyle=f"{style},head_length={head_len},head_width={head_wid}",
            connectionstyle=f"arc3,rad={rad}",
            color=color,
            linewidth=lw,
            linestyle=ls,
            mutation_scale=1.0,
            zorder=zorder,
        )
    )


def strip_png_text_chunks(png_path: Path) -> int:
    """Strip all PNG text metadata chunks (tEXt, zTXt, iTXt) and verify 0 remain."""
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
    return {
        "stem": stem,
        "png_path": str(png_path),
        "svg_path": str(svg_path),
        "png_bytes": png_path.stat().st_size,
        "svg_bytes": svg_path.stat().st_size,
        "png_sha256": hashlib.sha256(png_path.read_bytes()).hexdigest()[:16],
        "svg_sha256": hashlib.sha256(svg_path.read_bytes()).hexdigest()[:16],
        "png_text_chunks": rem_chunks,
    }


# =============================================================================
# 2. OPTIONAL LIVE DATA INGESTION (Clean Offline Fallback to Verified Snapshots)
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
    return {
        "w5_11": _load_json_if_exists(data_dir, "w5_11_longctx_fa_ab.json"),
        "w5_11v2": _load_json_if_exists(data_dir, "w5_11v2_longctx_splitkv_ab.json"),
        "w5_12": _load_json_if_exists(data_dir, "w5_12_e2b_longctx_fa_ab.json"),
        "context_ladder": _load_json_if_exists(data_dir, "opus_audit_context_ladder.json"),
        "vendor_probe": _load_json_if_exists(data_dir, "opus_audit_vendor_probe.json"),
        "config_sweep": _load_json_if_exists(data_dir, "opus_audit_config_sweep.json"),
        "l3_showdown": _load_json_if_exists(data_dir, "l3_l5_real_showdown.json"),
    }


def _find_ab_entry(
    payload: Mapping[str, Any] | None,
    *,
    list_key: str = "results",
    tag: str,
    preset: str | None = None,
) -> Mapping[str, Any] | None:
    if not isinstance(payload, Mapping):
        return None
    items = payload.get(list_key)
    if not isinstance(items, list):
        return None
    for item in items:
        if not isinstance(item, Mapping):
            continue
        if str(item.get("tag", "")).lower() != tag.lower():
            continue
        if preset is not None and str(item.get("preset", "")) != preset:
            continue
        if isinstance(item.get("tg"), Mapping):
            return item
    return None


def _extract_wave5_longctx_rows(ext: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Extract live verified Wave-5 long-context A/B rows with offline verified defaults."""
    rows: dict[str, dict[str, Any]] = {
        "w5_11v2_qwen32k": {
            "label": "6-Core Split-KV (Qwen3.6 32K)",
            "delta": 35.23,
            "ci_lo": 30.29,
            "ci_hi": 40.18,
            "mean_off": 8.02,
            "mean_on": 10.84,
            "kept": True,
            "tag": "Kept",
        },
        "w5_11v2_ink64k": {
            "label": "6-Core Split-KV (Inkling-2 64K)",
            "delta": 10.90,
            "ci_lo": 6.90,
            "ci_hi": 14.89,
            "mean_off": 7.26,
            "mean_on": 8.05,
            "kept": True,
            "tag": "Kept",
        },
        "w5_12_e2b124k": {
            "label": "128K Attention Fix (E2B 124K)",
            "delta": 4.02,
            "ci_lo": 3.86,
            "ci_hi": 4.19,
            "mean_off": 15.39,
            "mean_on": 16.01,
            "kept": True,
            "tag": "Kept",
        },
        "w5_11_ink32k": {
            "label": "Long-Ctx Tile-Only (Ink2 32K)",
            "delta": -5.98,
            "ci_lo": -16.28,
            "ci_hi": 4.31,
            "mean_off": 8.85,
            "mean_on": 8.31,
            "kept": False,
            "tag": "Reverted",
        },
    }

    e_q32 = _find_ab_entry(ext.get("w5_11v2"), tag="32k", preset="qwen36-35b-128k")
    if e_q32 is not None:
        tg = e_q32["tg"]
        rows["w5_11v2_qwen32k"].update(
            {
                "delta": float(tg["mean_delta_pct"]),
                "ci_lo": float(tg["ci95_lo_pct"]),
                "ci_hi": float(tg["ci95_hi_pct"]),
                "mean_off": float(tg["mean_off"]),
                "mean_on": float(tg["mean_on"]),
            }
        )

    e_i64 = _find_ab_entry(ext.get("w5_11v2"), tag="64k", preset="inkling2-q4km-128k-solo")
    if e_i64 is not None:
        tg = e_i64["tg"]
        rows["w5_11v2_ink64k"].update(
            {
                "delta": float(tg["mean_delta_pct"]),
                "ci_lo": float(tg["ci95_lo_pct"]),
                "ci_hi": float(tg["ci95_hi_pct"]),
                "mean_off": float(tg["mean_off"]),
                "mean_on": float(tg["mean_on"]),
            }
        )

    e_e2b = _find_ab_entry(ext.get("w5_12"), tag="124k") or _find_ab_entry(ext.get("w5_12"), tag="124.5k")
    if e_e2b is not None:
        tg = e_e2b["tg"]
        rows["w5_12_e2b124k"].update(
            {
                "delta": float(tg["mean_delta_pct"]),
                "ci_lo": float(tg["ci95_lo_pct"]),
                "ci_hi": float(tg["ci95_hi_pct"]),
                "mean_off": float(tg["mean_off"]),
                "mean_on": float(tg["mean_on"]),
            }
        )

    e_w511 = _find_ab_entry(ext.get("w5_11"), list_key="inkling2_longctx_results", tag="32k")
    if e_w511 is not None:
        tg = e_w511["tg"]
        rows["w5_11_ink32k"].update(
            {
                "delta": float(tg["mean_delta_pct"]),
                "ci_lo": float(tg["ci95_lo_pct"]),
                "ci_hi": float(tg["ci95_hi_pct"]),
                "mean_off": float(tg["mean_off"]),
                "mean_on": float(tg["mean_on"]),
            }
        )

    return rows


def _parse_context_ladder(ladder_json: Mapping[str, Any] | None) -> dict[str, list[dict[str, float]]]:
    parsed: dict[str, list[dict[str, float]]] = {}
    if not isinstance(ladder_json, Mapping):
        return parsed
    presets_blk: Any = None
    res_blk = ladder_json.get("results")
    if isinstance(res_blk, Mapping) and isinstance(res_blk.get("context_ladder"), Mapping):
        presets_blk = res_blk["context_ladder"].get("presets")
    if presets_blk is None:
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
            ctx = (
                rec.get("target_ctx_tokens")
                or rec.get("prompt_tokens")
                or rec.get("calibrated_prompt_tokens")
                or rec.get("target_ctx")
            )
            tg = rec.get("tg_tps") or rec.get("tg")
            pp = rec.get("pp_tps") or rec.get("pp")
            ttft_ms = rec.get("ttft_ms")
            if ctx is None or tg is None:
                continue
            rows.append(
                {
                    "ctx": float(ctx),
                    "tg": float(tg),
                    "pp": float(pp) if pp is not None else float("nan"),
                    "ttft_s": (float(ttft_ms) / 1000.0) if ttft_ms is not None else (
                        float(ctx) / float(pp) if (pp and float(pp) > 0) else float("nan")
                    ),
                }
            )
        if rows:
            rows.sort(key=lambda r: r["ctx"])
            parsed[str(preset)] = rows
    return parsed


def _parse_l3_showdown(l3_json: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    rows = [
        {
            "key": "least_stale",
            "label": "Least-Stale (MRU)",
            "mixed": 11.1,
            "decode": 12.1,
            "note": "Fails: evicts hot experts",
            "status": "alert",
        },
        {
            "key": "sieve",
            "label": "SIEVE (NSDI 2024)",
            "mixed": 55.6,
            "decode": 26.9,
            "note": "Collapses -23 pp in decode loop",
            "status": "collapse",
        },
        {
            "key": "lru",
            "label": "Plain LRU",
            "mixed": 45.7,
            "decode": 49.7,
            "note": "1.0x PCIe traffic baseline",
            "status": "neutral",
        },
        {
            "key": "s3fifo",
            "label": "S3-FIFO (SOSP 2023)",
            "mixed": 55.9,
            "decode": 53.2,
            "note": "3.2x-4.8x more PCIe uploads",
            "status": "neutral",
        },
        {
            "key": "class_lru_w4",
            "label": "Orion Cache (Ours)",
            "mixed": 51.1,
            "decode": 53.8,
            "note": "Best: top decode & -75% PCIe traffic",
            "status": "focal",
        },
        {
            "key": "belady_min",
            "label": "Oracle Upper Bound",
            "mixed": 71.7,
            "decode": 71.8,
            "note": "Theoretical oracle ceiling",
            "status": "oracle",
        },
    ]
    if not isinstance(l3_json, Mapping):
        return rows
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
# 3. FIGURE 1: SYSTEM BLOCK DIAGRAM, SPEEDUPS, HONEST A/B & SAFETY LIMITS
# =============================================================================
def build_figure_1(out_dir: Path, ext: Mapping[str, Any]) -> dict[str, Any]:
    fig = plt.figure(figsize=(16.0, 10.6), dpi=300)
    add_figure_header(
        fig,
        "Figure 1. Running 35B AI Models on a 2018 4 GiB Laptop: System Architecture, Speedups & Honest A/B Evidence",
        "Bare-metal ThinkPad P52 (6-core Intel i7-8850H, 32 GiB DDR4, 4 GiB Quadro P1000) | 0% quality loss (bit-exact per A/B; KLD <= 0.01 gate)",
        left_x=0.030,
    )

    # =========================================================================
    # PANEL a (Full-Width Hero Top): Plain-English Hardware Block Diagram
    # =========================================================================
    ax_a = fig.add_axes([0.028, 0.460, 0.946, 0.440])
    ax_a.set_xlim(0, 160)
    ax_a.set_ylim(0, 100)
    ax_a.axis("off")
    panel_title(
        ax_a,
        "a",
        "Hybrid CPU + GPU System Block Diagram & Token Flow (Arrow Thickness = Measured Bandwidth)",
        pad=3.0,
    )

    def _rect(
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        fc: str = "#FFFFFF",
        ec: str = INK_MID,
        lw: float = 0.95,
        ls: str = "-",
        zorder: int = 2,
    ) -> None:
        ax_a.add_patch(
            Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder)
        )

    # --- Block 1: System RAM (x=0.6..26.0) ---
    _rect(0.6, 15.0, 25.4, 74.5, fc="#FFFFFF", ec=INK, lw=1.05, zorder=2)
    ax_a.plot([0.6, 26.0], [77.0, 77.0], color=GRAY_LIGHT, lw=0.85, zorder=3)
    ax_a.text(13.3, 85.4, "System RAM (32 GiB DDR4)", ha="center", va="center", fontsize=8.3, fontweight="bold", color=INK, zorder=4)
    ax_a.text(13.3, 80.2, "Zero disk swap (0 kB VmSwap)", ha="center", va="center", fontsize=7.2, color=INK_SUB, zorder=4)

    ram_slots = [
        (56.5, 18.0, "Cold MoE Experts (mmap)", "13-20 GiB streamed on demand"),
        (36.8, 17.5, "Long-Context Global KV", "8 CPU layers (up to 256K ctx)"),
        (17.2, 17.4, "Prompt Cache & Buffers", "1-4 GiB host KV + pinned ring"),
    ]
    for by, bh, btitle, bsub in ram_slots:
        _rect(2.0, by, 22.6, bh, fc="#FFFFFF", ec=GRAY_MID, lw=0.75, zorder=3)
        ax_a.text(13.3, by + bh - 5.0, btitle, ha="center", va="center", fontsize=7.4, fontweight="bold", color=INK, zorder=4)
        ax_a.text(13.3, by + 5.2, bsub, ha="center", va="center", fontsize=6.7, color=INK_SUB, zorder=4)

    # --- Wire 1: Dual-Channel RAM Bus (x=26.0..38.8, medium-thick neutral gray) ---
    draw_arrow(ax_a, (26.4, 52.0), (38.4, 52.0), color=GRAY_DARK, lw=2.8, style="<|-|>", head_len=5.0, head_wid=3.0, zorder=5)
    ax_a.text(
        32.4,
        57.5,
        "30.4 GB/s\nRAM Read\n(20.3 GB/s loaded)",
        ha="center",
        va="bottom",
        fontsize=7.1,
        fontweight="bold",
        color=INK,
        linespacing=1.25,
    )
    ax_a.text(
        32.4,
        45.5,
        "6-core Split-KV fix:\n-33 to -179 ms/step\n(+6% to +35% live)",
        ha="center",
        va="top",
        fontsize=6.7,
        color=INK_SUB,
        linespacing=1.25,
    )

    # --- Block 2: Host CPU Die (x=38.8..69.0, dashed chip boundary) ---
    _rect(38.8, 15.0, 30.2, 77.0, fc="#FFFFFF", ec=GRAY_DARK, lw=1.05, ls="--", zorder=1)
    ax_a.text(
        53.9,
        92.0,
        "Host CPU: Intel i7-8850H (6 Cores, AVX2, 48 W)",
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color=INK,
        bbox={"boxstyle": "square,pad=0.18", "facecolor": "#FFFFFF", "edgecolor": "none"},
        zorder=5,
    )

    _rect(40.2, 18.2, 7.6, 67.8, fc="#FFFFFF", ec=GRAY_MID, lw=0.80, zorder=3)
    ax_a.text(44.0, 74.0, "9 MiB\nL3 Cache", ha="center", va="center", fontsize=7.2, fontweight="bold", color=INK, linespacing=1.2, zorder=4)
    ax_a.text(44.0, 42.0, "Full at\n~4K ctx\n\nMisses\ngo to\nRAM", ha="center", va="center", fontsize=6.6, color=INK_SUB, linespacing=1.25, zorder=4)

    _rect(50.0, 52.0, 17.6, 34.0, fc="#FFFFFF", ec=INK_MID, lw=0.85, zorder=3)
    ax_a.text(58.8, 80.5, "2. Run Cold Experts", ha="center", va="center", fontsize=7.6, fontweight="bold", color=INK, zorder=4)
    ax_a.text(58.8, 65.0, "6 AVX2 cores (L1/L2)\nSparse MoE layers\n6 threads decode\n12 threads prefill", ha="center", va="center", fontsize=6.8, color=INK_MID, linespacing=1.28, zorder=4)

    _rect(50.0, 18.2, 17.6, 30.8, fc="#FFFFFF", ec=FOCAL_BLUE, lw=1.00, zorder=3)
    ax_a.text(58.8, 43.2, "4. Fast Token Sampler", ha="center", va="center", fontsize=7.5, fontweight="bold", color=FOCAL_BLUE, zorder=4)
    ax_a.text(58.8, 29.2, "Direct O(k) penalty fix:\n4.57 -> 0.10 ms (43.7x)\nZero-copy verify (0.2 ms)", ha="center", va="center", fontsize=6.7, color=INK_MID, linespacing=1.28, zorder=4)

    draw_arrow(ax_a, (47.9, 69.0), (49.9, 69.0), color=GRAY_DARK, lw=1.6, style="<|-|>", head_len=3.6, head_wid=2.2, zorder=5)
    draw_arrow(ax_a, (47.9, 33.6), (49.9, 33.6), color=GRAY_DARK, lw=1.4, style="<|-|>", head_len=3.6, head_wid=2.2, zorder=5)

    # --- Wire 2: Narrow PCIe 3.0 x16 Bridge (x=69.0..92.6, 23.6 units wide!) ---
    ax_a.text(80.8, 92.0, "Narrow PCIe 3.0 x16 Bridge", ha="center", va="center", fontsize=8.0, fontweight="bold", color=ALERT_RED)

    # Wire 2a: H2D Upload (Focal Teal solid)
    draw_arrow(ax_a, (69.3, 74.5), (92.3, 74.5), color=FOCAL_TEAL, lw=1.7, style="-|>", zorder=5)
    ax_a.text(80.8, 77.6, "3. Hot Cache Upload: 12.8 GB/s", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=FOCAL_TEAL)
    ax_a.text(80.8, 71.0, "Orion cache cuts PCIe traffic by 68-79%", ha="center", va="top", fontsize=6.7, color=INK_SUB)

    # Wire 2b: D2H Router Sync (Alert Vermilion dashed)
    draw_arrow(ax_a, (92.3, 52.0), (69.3, 52.0), color=ALERT_RED, lw=1.2, style="-|>", ls="--", zorder=5)
    ax_a.text(80.8, 55.1, "Router Sync Wait: 6.9 us latency", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=ALERT_RED)
    ax_a.text(80.8, 48.5, "19 us/layer (48x per token on Inkling-2)", ha="center", va="top", fontsize=6.7, color=INK_SUB)

    # Wire 2c: Parallel Speculative Overlap (Focal Blue dotted)
    draw_arrow(ax_a, (69.3, 29.5), (92.3, 29.5), color=FOCAL_BLUE, lw=1.2, style="<|-|>", ls=":", zorder=5)
    ax_a.text(80.8, 32.6, "Parallel Draft/Verify Overlap", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=FOCAL_BLUE)
    ax_a.text(80.8, 26.0, "GPU drafts while CPU runs cold experts", ha="center", va="top", fontsize=6.7, color=INK_SUB)

    # --- Block 3: GPU Compute Die (x=92.6..122.4, dashed chip boundary) ---
    _rect(92.6, 15.0, 29.8, 77.0, fc="#FFFFFF", ec=FOCAL_BLUE, lw=1.05, ls="--", zorder=1)
    ax_a.text(
        107.5,
        92.0,
        "GPU Compute: Quadro P1000 (4 SMs, 40 W)",
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color=FOCAL_BLUE,
        bbox={"boxstyle": "square,pad=0.18", "facecolor": "#FFFFFF", "edgecolor": "none"},
        zorder=5,
    )

    _rect(94.0, 50.0, 19.2, 36.0, fc="#FFFFFF", ec=FOCAL_BLUE, lw=1.00, zorder=3)
    ax_a.text(103.6, 80.5, "512 CUDA Cores (4 SMs)", ha="center", va="center", fontsize=7.5, fontweight="bold", color=INK, zorder=4)
    ax_a.text(
        103.6,
        64.5,
        "2x GPU occupancy fix (+10-11%)\n"
        "Native FlashAttention (0 scratch)\n"
        "Load/Store pipe 4x narrower\n"
        "than math units (0 spill)",
        ha="center",
        va="center",
        fontsize=6.7,
        color=INK_MID,
        linespacing=1.28,
        zorder=4,
    )

    _rect(94.0, 18.2, 19.2, 28.8, fc="#FFFFFF", ec=INK_MID, lw=0.85, zorder=3)
    ax_a.text(103.6, 41.5, "1. Draft & CUDA Graphs", ha="center", va="center", fontsize=7.5, fontweight="bold", color=FOCAL_BLUE, zorder=4)
    ax_a.text(
        103.6,
        28.2,
        "Small GPU drafter guesses tokens\n"
        "Multi-shape CUDA Graph replay\n"
        "Adaptive draft length by entropy",
        ha="center",
        va="center",
        fontsize=6.65,
        color=INK_MID,
        linespacing=1.28,
        zorder=4,
    )

    _rect(115.0, 18.2, 6.2, 67.8, fc="#FFFFFF", ec=GRAY_MID, lw=0.80, zorder=3)
    ax_a.text(118.1, 72.5, "512K\nL2", ha="center", va="center", fontsize=7.2, fontweight="bold", color=INK, linespacing=1.2, zorder=4)
    ax_a.text(118.1, 41.0, "86.5\nGB/s\n\n128 B\nlines", ha="center", va="center", fontsize=6.5, color=INK_SUB, linespacing=1.25, zorder=4)
    draw_arrow(ax_a, (113.3, 68.0), (114.9, 68.0), color=FOCAL_BLUE, lw=2.0, style="<|-|>", head_len=3.4, head_wid=2.0, zorder=5)
    draw_arrow(ax_a, (113.3, 32.6), (114.9, 32.6), color=GRAY_DARK, lw=1.5, style="<|-|>", head_len=3.4, head_wid=2.0, zorder=5)

    # --- Wire 3: 128-bit GDDR5 VRAM Bus (x=122.4..134.8, THICKEST BOLD BUS!) ---
    draw_arrow(ax_a, (122.8, 52.0), (134.4, 52.0), color=FOCAL_BLUE, lw=4.8, style="<|-|>", head_len=6.0, head_wid=3.6, zorder=5)
    ax_a.text(
        128.6,
        58.5,
        "88.1 GB/s\nVRAM Read\n(82.4 copy)",
        ha="center",
        va="bottom",
        fontsize=7.3,
        fontweight="bold",
        color=FOCAL_BLUE,
        linespacing=1.25,
    )
    ax_a.text(
        128.6,
        44.5,
        "6.9x faster\nthan PCIe\n(2.9x RAM)",
        ha="center",
        va="top",
        fontsize=6.9,
        fontweight="bold",
        color=INK,
        linespacing=1.25,
    )

    # --- Block 4: GPU VRAM (x=134.8..159.5) ---
    _rect(134.8, 15.0, 24.7, 74.5, fc="#FFFFFF", ec=INK, lw=1.05, zorder=2)
    ax_a.plot([134.8, 159.5], [77.0, 77.0], color=GRAY_LIGHT, lw=0.85, zorder=3)
    ax_a.text(147.15, 85.4, "GPU VRAM (4 GiB)", ha="center", va="center", fontsize=8.3, fontweight="bold", color=INK, zorder=4)
    ax_a.text(147.15, 80.2, "Hard limit < 3.9 GiB", ha="center", va="center", fontsize=7.2, fontweight="bold", color=ALERT_RED, zorder=4)

    vram_slots = [
        (62.5, 12.6, "Attention + Shared", "Always on GPU", GRAY_MID),
        (47.6, 13.0, "Hot-Expert Cache", "0.7-2.0 GiB (Orion)", FOCAL_TEAL),
        (32.7, 13.0, "Dense / Local KV", "16K-160K context", GRAY_MID),
        (17.8, 13.0, "Speculative Drafter", "56-633 MiB small head", FOCAL_BLUE),
    ]
    for by, bh, btitle, bsub, bec in vram_slots:
        _rect(136.2, by, 21.9, bh, fc="#FFFFFF", ec=bec, lw=0.85, zorder=3)
        ax_a.text(147.15, by + bh - 4.0, btitle, ha="center", va="center", fontsize=7.2, fontweight="bold", color=INK, zorder=4)
        ax_a.text(147.15, by + 3.8, bsub, ha="center", va="center", fontsize=6.5, color=INK_SUB, zorder=4)

    # --- Bottom Plain-English Flow & Bandwidth Ratio Strip (y=1..10.5) ---
    ax_a.plot([0.6, 159.5], [10.8, 10.8], color=GRAY_LIGHT, lw=0.85)
    ax_a.plot([1.0, 4.6], [5.2, 5.2], color=FOCAL_BLUE, lw=4.8, solid_capstyle="butt")
    ax_a.text(5.5, 5.2, "VRAM 88.1", va="center", ha="left", fontsize=7.3, fontweight="bold", color=FOCAL_BLUE)
    ax_a.plot([18.5, 22.1], [5.2, 5.2], color=GRAY_DARK, lw=2.8, solid_capstyle="butt")
    ax_a.text(23.0, 5.2, "RAM 30.4", va="center", ha="left", fontsize=7.3, fontweight="bold", color=INK)
    ax_a.plot([34.5, 38.1], [5.2, 5.2], color=ALERT_RED, lw=1.2, ls="--", solid_capstyle="butt")
    ax_a.text(39.0, 5.2, "PCIe 12.8 GB/s  (6.9 : 2.4 : 1.0)", va="center", ha="left", fontsize=7.3, color=INK_MID)
    ax_a.text(
        159.2,
        5.2,
        "Step flow:  1. Draft on GPU  ->  2. Cold MoE on CPU  ->  3. Cache hot experts (-75% PCIe)  ->  4. Fast sample (0.1 ms)",
        va="center",
        ha="right",
        fontsize=7.3,
        color=INK,
    )

    # =========================================================================
    # BOTTOM 3-COLUMN ROW (b, c, d)
    # =========================================================================
    bot = gridspec.GridSpec(
        1,
        3,
        figure=fig,
        left=0.092,
        right=0.974,
        top=0.402,
        bottom=0.068,
        width_ratios=[0.95, 1.24, 0.99],
        wspace=0.45,
    )

    # -------------------------------------------------------------------------
    # PANEL b: Live Token Speed: Before vs. After Optimization
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(bot[0, 0])
    panel_title(ax_b, "b", "Live Token Speed: Before vs. After")

    sp_models = [
        "Inkling-2 (128K)",
        "Gemma-4-26B",
        "Qwen3.6-35B",
        "LFM2.5-24B*",
        "LFM3-1.7B",
        "Gemma-4-E2B",
    ]
    base_tps = np.array([8.5, 18.7, 11.1, 19.7, 25.8, 35.0])
    w5_tps = np.array([12.08, 25.35, 26.66, 29.69, 48.13, 62.17])
    yb = np.arange(len(sp_models))
    bh_b = 0.36

    ax_b.barh(
        yb - bh_b * 0.52,
        base_tps,
        height=bh_b,
        color=GRAY_PALE,
        edgecolor=GRAY_MID,
        lw=0.75,
        hatch="///",
        label="Before (initial P52)",
        zorder=3,
    )
    ax_b.barh(
        yb + bh_b * 0.52,
        w5_tps,
        height=bh_b,
        color=FOCAL_BLUE,
        edgecolor=INK,
        lw=0.70,
        label="After (0% quality loss)",
        zorder=3,
    )

    for i in range(len(sp_models)):
        mult = w5_tps[i] / base_tps[i]
        ax_b.text(base_tps[i] + 1.2, yb[i] - bh_b * 0.52, f"{base_tps[i]:.1f}", va="center", ha="left", fontsize=7.4, color=INK_SUB)
        ax_b.text(
            w5_tps[i] + 1.2,
            yb[i] + bh_b * 0.52,
            f"{w5_tps[i]:.1f}  ({mult:.2f}x)",
            va="center",
            ha="left",
            fontsize=7.8,
            fontweight="bold",
            color=INK,
        )

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(sp_models, fontsize=8.1, color=INK)
    ax_b.set_xlim(0, 88)
    ax_b.set_xticks([0, 20, 40, 60, 80])
    ax_b.set_xlabel("Generation speed (tokens / second)", fontsize=8.7)
    ax_b.grid(axis="x", color=GRID_COL, lw=LW_HAIR, linestyle=":")
    ax_b.set_axisbelow(True)
    despine(ax_b)
    ax_b.legend(loc="lower right", bbox_to_anchor=(0.99, 0.16), fontsize=7.8)
    ax_b.text(
        0.98,
        0.03,
        "0% quality loss (bit-exact A/B; KLD <= 0.01)\n*LFM2.5 T=0.1; E2B 7-prompt peak 71.5 (2.04x)",
        transform=ax_b.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.0,
        color=INK_SUB,
        linespacing=1.28,
    )

    # -------------------------------------------------------------------------
    # PANEL c: Wave-5 Slices: 4 Shipped vs. 6 Reverted (1 Row Per Slice, 95% t-CI)
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(bot[0, 1])
    panel_title(ax_c, "c", "Wave-5 Slices: 4 Shipped vs. 6 Reverted (95% t-CI)")

    w5_long = _extract_wave5_longctx_rows(ext)
    # Strictly 1 symmetric row per Wave-5 slice at its primary ledger target preset (ledger #60..#69)
    forest_rows = [
        w5_long["w5_11v2_qwen32k"],
        {"label": "GPU Occupancy Fix (LFM3)", "delta": 10.29, "ci_lo": 9.81, "ci_hi": 10.78, "kept": True, "tag": "Kept"},
        {"label": "Fast Penalty Sampler (LFM3)", "delta": 7.19, "ci_lo": 5.31, "ci_hi": 9.08, "kept": True, "tag": "Kept"},
        w5_long["w5_12_e2b124k"],
        {"label": "Activation Quant Cache (LFM3)", "delta": 0.70, "ci_lo": -1.19, "ci_hi": 2.58, "kept": False, "tag": "Reverted"},
        {"label": "Low-Batch Unpack (Inkling-2)", "delta": -0.43, "ci_lo": -12.83, "ci_hi": 11.97, "kept": False, "tag": "Reverted"},
        {"label": "CPU Prefetch & Pin (Qwen3.6)", "delta": -0.95, "ci_lo": -8.70, "ci_hi": 6.80, "kept": False, "tag": "Reverted"},
        {"label": "Early Draft Stop (Gemma-26B)", "delta": -2.28, "ci_lo": -13.38, "ci_hi": 8.83, "kept": False, "tag": "Reverted"},
        {"label": "Shared-Mem Stride (LFM3)", "delta": -4.09, "ci_lo": -4.33, "ci_hi": -3.86, "kept": False, "tag": "Reverted"},
        w5_long["w5_11_ink32k"],
    ]

    n_kept = sum(1 for r in forest_rows if r["kept"])
    n_tot = len(forest_rows)
    yc = np.arange(n_tot)[::-1]

    # Pure white canvas (Rougier Rule 8: NO tinted background bands!)
    ax_c.axhline(n_tot - n_kept - 0.5, color=GRAY_LIGHT, lw=0.95, ls="-", zorder=1)
    ax_c.axvline(0.0, color=INK_MID, lw=LW_REF, ls="--", zorder=2)

    for idx, row in enumerate(forest_rows):
        yi = yc[idx]
        col = FOCAL_BLUE if row["kept"] else ALERT_RED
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
            mew=1.15,
            ms=5.0,
            elinewidth=1.30,
            capsize=2.6,
            capthick=0.90,
            zorder=4,
        )
        sign = "+" if row["delta"] >= 0 else ""
        ax_c.text(
            42.2,
            yi,
            f"{sign}{row['delta']:.1f}% ({row['tag']})",
            va="center",
            ha="left",
            fontsize=7.1,
            color=col,
            fontweight="bold" if row["kept"] else "normal",
        )

    ax_c.text(-17.5, n_tot - 0.55, "SHIPPED (4)", fontsize=7.3, fontweight="bold", color=FOCAL_BLUE, va="top")
    ax_c.text(17.5, 0.25, "REJECTED (6)", fontsize=7.3, fontweight="bold", color=ALERT_RED, va="center", ha="left")

    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([r["label"] for r in forest_rows], fontsize=7.3, color=INK)
    ax_c.set_xlim(-18.5, 67.5)
    ax_c.set_ylim(-0.65, n_tot - 0.35)
    ax_c.set_xticks([-15, 0, 15, 30, 45])
    ax_c.set_xlabel("Speed change vs. baseline (%, primary target preset)", fontsize=8.4)
    ax_c.grid(axis="x", color=GRID_COL, lw=LW_HAIR, linestyle=":")
    ax_c.set_axisbelow(True)
    despine(ax_c)

    # -------------------------------------------------------------------------
    # PANEL d: Per-Model Step Time Breakdown & Hard Safety Limits
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(bot[0, 2])
    panel_title(ax_d, "d", "Step Time & Memory Safety (<3.9 GiB)")

    lat_models = [
        "Qwen3.6-35B",
        "LFM2.5-24B",
        "Gemma-4-26B",
        "Inkling-2",
        "LFM3-1.7B",
        "Gemma-4-E2B",
    ]
    cpu_moe = np.array([76.0, 65.5, 56.0, 50.0, 0.0, 0.0])
    gpu_gddr = np.array([39.0, 23.0, 32.0, 18.0, 78.6, 40.6])
    pcie_sync = np.array([4.5, 4.3, 4.1, 11.8, 0.0, 0.0])
    host_dft = np.array([2.6, 2.3, 2.0, 3.0, 2.8, 4.2])
    tot_ms = cpu_moe + gpu_gddr + pcie_sync + host_dft
    peak_vram = [3876, 3880, 3873, 3849, 2889, 2677]

    yd = np.arange(len(lat_models))
    bh_d = 0.56
    ax_d.barh(yd, cpu_moe, height=bh_d, color=GRAY_LIGHT, edgecolor=INK_MID, lw=0.60, hatch="...", label="CPU Wait", zorder=3)
    ax_d.barh(yd, gpu_gddr, left=cpu_moe, height=bh_d, color=FOCAL_BLUE, edgecolor=INK, lw=0.60, label="GPU Work", zorder=3)
    ax_d.barh(
        yd,
        pcie_sync,
        left=cpu_moe + gpu_gddr,
        height=bh_d,
        color=ALERT_RED,
        edgecolor=INK,
        lw=0.60,
        hatch="///",
        label="PCIe Sync",
        zorder=3,
    )
    ax_d.barh(
        yd,
        host_dft,
        left=cpu_moe + gpu_gddr + pcie_sync,
        height=bh_d,
        color=GRAY_DARK,
        edgecolor=INK,
        lw=0.60,
        label="Host/Draft",
        zorder=3,
    )

    for i in range(len(lat_models)):
        ax_d.text(
            tot_ms[i] + 2.6,
            yd[i],
            f"{tot_ms[i]:.0f} ms  ({peak_vram[i] / 1024.0:.2f} GiB)",
            va="center",
            ha="left",
            fontsize=7.3,
            color=INK,
        )

    ax_d.set_yticks(yd)
    ax_d.set_yticklabels(lat_models, fontsize=8.0, color=INK)
    ax_d.set_xlim(0, 216)
    ax_d.set_ylim(-0.65, 7.55)
    ax_d.set_xticks([0, 40, 80, 120, 160])
    ax_d.set_xlabel("Step latency (ms / eval) & Peak VRAM", fontsize=8.7)
    ax_d.grid(axis="x", color=GRID_COL, lw=LW_HAIR, linestyle=":")
    ax_d.set_axisbelow(True)
    despine(ax_d)
    ax_d.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, 1.03),
        ncol=4,
        fontsize=7.1,
        columnspacing=0.6,
        handlelength=1.0,
        handletextpad=0.35,
    )
    ax_d.text(
        0.52,
        0.92,
        "Gated limits: <=3,880 MiB (3-dom) | <=3,898 (128K)*\n0 kB swap on KEPT runs (*3,910 sweep fixed)",
        transform=ax_d.transAxes,
        ha="center",
        va="top",
        fontsize=6.7,
        color=FOCAL_TEAL,
        fontweight="bold",
        linespacing=1.28,
    )

    return save_pub_figure(fig, out_dir, "fig1_orion_architecture_and_throughput")


# =============================================================================
# 4. FIGURE 2: PERFORMANCE MODEL PHYSICS, ACCURACY & MULTI-GPU SCALING
# =============================================================================
def build_figure_2(out_dir: Path, ext: Mapping[str, Any]) -> dict[str, Any]:
    _ = ext
    fig = plt.figure(figsize=(16.0, 10.4), dpi=300)
    add_figure_header(
        fig,
        "Figure 2. Six-Layer Performance Model: Hardware Ceilings to Statistical Verification & 4-GPU Scaling",
        "First-principles prediction stack (L0-L5) with zero per-model curve fitting, validated across 6 models and 4 NVIDIA GPU generations",
        left_x=0.030,
    )

    # =========================================================================
    # PANEL a (Full-Width Top Strip ~23% height): 6-Layer Measurement Stack
    # =========================================================================
    ax_s = fig.add_axes([0.028, 0.665, 0.946, 0.235])
    ax_s.set_xlim(0, 160)
    ax_s.set_ylim(0, 100)
    ax_s.axis("off")
    panel_title(
        ax_s,
        "a",
        "Six-Layer Measurement, Prediction & Verification Stack (L0 Hardware -> L5 Statistical Gate)",
        pad=3.0,
    )

    layers = [
        (
            "L0: Hardware Ceilings",
            "Measure real silicon first\n(zero curve-fitting)\nRAM 30.4 | PCIe 12.8\nVRAM 88.1 GB/s | 6.9 us",
            INK,
            1.0,
        ),
        (
            "L1: Kernel Roofline",
            "3-pipe GPU limit\n(Memory + Math + Load/Store)\nExplains bit-unpack &\noccupancy bottlenecks",
            FOCAL_BLUE,
            1.15,
        ),
        (
            "L2: CPU || GPU Schedule",
            "Hybrid step timeline\nOverlaps CPU MoE work\nwith GPU attention +\n19 us/layer PCIe sync",
            INK_MID,
            0.95,
        ),
        (
            "L3: MoE Cache Model",
            "Predicts GPU hit rate &\nactive experts per step\nReal skewed routing:\n62% -> 5.0% error",
            INK_MID,
            0.95,
        ),
        (
            "L4: Draft & Sampler",
            "Net tokens per step from\ndraft acceptance rate +\nfast O(k) penalty sampler\n(4.57 -> 0.10 ms, 43.7x)",
            INK_MID,
            0.95,
        ),
        (
            "L5: Statistical Gate",
            "Balanced A/B trials\n95% confidence interval\nBit-exact / KL <= 0.01\n< 3.9 GiB VRAM, 0 swap",
            FOCAL_TEAL,
            1.15,
        ),
    ]

    box_w = 23.6
    gap_w = 3.4
    start_x = 0.6
    for idx, (hdr, body, ec, lw_b) in enumerate(layers):
        x0 = start_x + idx * (box_w + gap_w)
        ax_s.add_patch(
            Rectangle((x0, 17.0), box_w, 72.0, facecolor="#FFFFFF", edgecolor=ec, linewidth=lw_b, zorder=2)
        )
        ax_s.plot([x0, x0 + box_w], [69.0, 69.0], color=GRAY_LIGHT, lw=0.85, zorder=3)
        ax_s.text(
            x0 + box_w * 0.5,
            79.0,
            hdr,
            ha="center",
            va="center",
            fontsize=7.9,
            fontweight="bold",
            color=ec if ec in (FOCAL_BLUE, FOCAL_TEAL) else INK,
            zorder=4,
        )
        ax_s.text(
            x0 + box_w * 0.5,
            43.0,
            body,
            ha="center",
            va="center",
            fontsize=7.2,
            color=INK_MID,
            linespacing=1.30,
            zorder=4,
        )
        if idx < len(layers) - 1:
            draw_arrow(
                ax_s,
                (x0 + box_w + 0.3, 53.0),
                (x0 + box_w + gap_w - 0.3, 53.0),
                color=GRAY_DARK,
                lw=1.35,
                head_len=4.0,
                head_wid=2.4,
                zorder=5,
            )

    ax_s.text(
        80.0,
        5.0,
        "Feedback loop:  Predicted vs. measured gap > 5% flags real software bugs (never refit hardware numbers)  ->  Example: exposed +20 ms profiler buffer bug in Panel c",
        ha="center",
        va="center",
        fontsize=7.6,
        color=INK_SUB,
    )

    # =========================================================================
    # BOTTOM 3-COLUMN ROW (b, c, d ~58% height)
    # =========================================================================
    bot = gridspec.GridSpec(
        1,
        3,
        figure=fig,
        left=0.058,
        right=0.974,
        top=0.585,
        bottom=0.080,
        width_ratios=[1.08, 1.00, 1.08],
        wspace=0.28,
    )

    # -------------------------------------------------------------------------
    # PANEL b: Why the GPU Stalls: Memory Bandwidth vs. Load/Store Limit (L1)
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(bot[0, 0])
    panel_title(ax_a, "b", "Why the GPU Stalls: Memory vs. Load/Store Limit")

    gpu = ir.GPU_ARCH_SPECS["sm_61"]
    bw_peak = gpu.bw_peak_gbps
    bw_dram = bw_peak * gpu.dram_controller_eff
    wips_alu = gpu.sm_count * gpu.int_warp_inst_per_cycle_per_sm * gpu.clock_ghz * gpu.issue_efficiency
    wips_lsu = gpu.sm_count * gpu.lsu_warp_inst_per_cycle_per_sm * gpu.clock_ghz * gpu.issue_efficiency
    i_ridge_alu = wips_alu / bw_peak
    i_ridge_lsu = wips_lsu / bw_peak

    x_grid = np.geomspace(0.022, 0.80, 320)
    p_norm = 4.0
    y_mink = bw_peak * ((gpu.dram_controller_eff ** (-p_norm)) + (i_ridge_alu / x_grid) ** (-p_norm)) ** (-1.0 / p_norm)

    ax_a.axhline(bw_peak, color=GRAY_LIGHT, lw=0.85, ls=":", zorder=1)
    ax_a.text(0.060, bw_peak + 1.8, "Peak VRAM read: 88.1 GB/s", fontsize=7.4, color=INK_SUB)

    ax_a.plot(x_grid, np.minimum(bw_dram, wips_alu / x_grid), color=GRAY_MID, lw=1.05, ls="--", zorder=2, label="Hard memory / math roof")
    ax_a.plot(x_grid, y_mink, color=FOCAL_BLUE, lw=LW_DATA, zorder=3, label="Predicted roofline ceiling")

    ax_a.axvline(i_ridge_lsu, color=ALERT_RED, lw=1.0, ls=":", zorder=2)
    ax_a.text(
        i_ridge_lsu * 1.07,
        46.5,
        "Load/Store pipe\n(4x narrower; caps\nQ8_0 B=6 below roof)",
        fontsize=7.1,
        color=ALERT_RED,
        va="center",
        linespacing=1.22,
    )
    ax_a.axvline(i_ridge_alu, color=GRAY_MID, lw=0.85, ls="-.", zorder=2)
    ax_a.text(i_ridge_alu * 1.06, 90.5, "Math limit (0.215)", fontsize=7.2, color=INK_SUB, va="bottom")

    r_fp32 = ir.predict_instruction_roofline("sm_61", "FP32", 1)
    r_q8_1 = ir.predict_instruction_roofline("sm_61", "Q8_0", 1)
    r_q40_1 = ir.predict_instruction_roofline("sm_61", "Q4_0", 1)
    r_q6k_1 = ir.predict_instruction_roofline("sm_61", "Q6_K", 1)
    r_q4k_1 = ir.predict_instruction_roofline("sm_61", "Q4_K", 1)
    r_q4k_4 = ir.predict_instruction_roofline("sm_61", "Q4_K", 4)
    r_q8_6_pre = ir.predict_instruction_roofline("sm_61", "Q8_0", 6, mmq_regs_override=104)
    r_q8_6_post = ir.predict_instruction_roofline("sm_61", "Q8_0", 6)
    r_q8_6_w510 = ir.predict_instruction_roofline("sm_61", "Q8_0", 6, mmq_lsu_dot_scale=9.5 / 20.5)

    pts = [
        (r_fp32, "Memory-bound\n(FP32: 82.4)", (8, -16), "left", GRAY_DARK, "o"),
        (r_q8_1, "8-bit (73.9)", (8, 5), "left", GRAY_DARK, "o"),
        (r_q40_1, "4-bit (71.2)", (8, -9), "left", GRAY_DARK, "o"),
        (r_q6k_1, "6-bit (60.9)", (-9, -10), "right", GRAY_DARK, "^"),
        (r_q4k_1, "4-bit Q4_K (59.0)\n36% bit-unpack", (14, 12), "left", FOCAL_BLUE, "^"),
        (r_q4k_4, "4-bit batch=4\n(36.1 GB/s)", (-4, -22), "center", GRAY_MID, "s"),
    ]
    for res, lbl, (dx, dy), ha, col, mkr in pts:
        ax_a.scatter([res.i_inst_warp_per_byte], [res.predicted_bw_gbps], s=46, marker=mkr, color=col, edgecolor=INK, lw=0.75, zorder=5)
        ax_a.annotate(
            lbl,
            (res.i_inst_warp_per_byte, res.predicted_bw_gbps),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.0,
            color=col if col == FOCAL_BLUE else INK,
            ha=ha,
            va="center",
            arrowprops={"arrowstyle": "-", "color": GRAY_MID, "lw": 0.55} if abs(dx) > 10 or abs(dy) > 14 else None,
        )

    ax_a.scatter([r_fp32.i_inst_warp_per_byte], [82.39], s=105, marker="*", color=FOCAL_BLUE, edgecolor=INK, lw=0.65, zorder=6, label="Measured P1000 FP32 (82.39)")

    x_q8 = r_q8_6_post.i_inst_warp_per_byte
    ax_a.scatter([x_q8], [r_q8_6_pre.predicted_bw_gbps], s=48, marker="s", color="#FFFFFF", edgecolor=ALERT_RED, lw=1.25, zorder=5)
    ax_a.scatter([x_q8], [r_q8_6_post.predicted_bw_gbps], s=54, marker="s", color=FOCAL_TEAL, edgecolor=INK, lw=0.85, zorder=6)
    ax_a.scatter([x_q8], [r_q8_6_w510.predicted_bw_gbps], s=44, marker="x", color=ALERT_RED, lw=1.35, zorder=6)
    draw_arrow(ax_a, (x_q8, r_q8_6_pre.predicted_bw_gbps + 1.3), (x_q8, r_q8_6_post.predicted_bw_gbps - 1.2), color=FOCAL_TEAL, lw=1.35)
    ax_a.annotate(
        "Load/Store stall (8-bit B=6):\nOccupancy fix: +10.3% live\nStride trick: -4.1% (reverted)",
        (x_q8, r_q8_6_pre.predicted_bw_gbps),
        xytext=(-14, -22),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=6.9,
        color=INK,
        linespacing=1.22,
        arrowprops={"arrowstyle": "-|>", "color": ALERT_RED, "lw": 0.70},
    )

    ax_a.set_xscale("log")
    ax_a.set_xlim(0.022, 0.85)
    ax_a.set_ylim(0, 102)
    ax_a.set_xticks([0.03, 0.05, 0.1, 0.2, 0.4, 0.7])
    ax_a.xaxis.set_major_formatter(mticker.FixedFormatter(["0.03", "0.05", "0.10", "0.20", "0.40", "0.70"]))
    ax_a.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax_a.set_xlabel("GPU instructions per weight byte (log scale)", fontsize=8.6)
    ax_a.set_ylabel("Effective VRAM bandwidth (GB/s)", fontsize=8.6)
    ax_a.grid(axis="y", color=GRID_COL, lw=LW_HAIR, linestyle=":")
    ax_a.set_axisbelow(True)
    despine(ax_a)
    ax_a.legend(loc="lower left", bbox_to_anchor=(0.01, 0.02), fontsize=7.1)

    # -------------------------------------------------------------------------
    # PANEL c: Zero-Refit Prediction Accuracy (2.27% 5-Model / 3.7% All-6)
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(bot[0, 1])
    panel_title(ax_b, "c", "Prediction Accuracy (2.27% / 3.7% Error)")

    val_pts = [
        ("Gemma-4-E2B (-2.8%)", 39.28, 38.20, (8, -12), "left"),
        ("LFM3-1.7B (-1.2%)", 51.59, 50.98, (8, -12), "left"),
        ("Gemma-4-26B (-0.4%)", 107.86, 107.45, (-14, 2), "right"),
        ("LFM2.5-24B (+2.9%)", 116.28, 119.63, (-16, 4), "right"),
        ("Qwen3.6-35B (+4.2%)", 121.27, 126.34, (-14, 14), "right"),
    ]
    xy_line = np.linspace(26, 150, 100)
    ax_b.plot(xy_line, xy_line * 0.95, color=GRAY_MID, lw=0.80, ls="--", label="+/- 5% error band")
    ax_b.plot(xy_line, xy_line * 1.05, color=GRAY_MID, lw=0.80, ls="--")
    ax_b.plot(xy_line, xy_line, color=INK, lw=1.15, ls="-", label="Exact match (Pred = Obs)")

    for lbl, t_obs, t_hat, (dx, dy), ha in val_pts:
        ax_b.scatter([t_obs], [t_hat], s=58, marker="o", color=FOCAL_BLUE, edgecolor=INK, lw=0.85, zorder=5)
        ax_b.annotate(
            lbl,
            (t_obs, t_hat),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.2,
            color=INK,
            ha=ha,
            va="center",
            arrowprops={"arrowstyle": "-", "color": GRAY_MID, "lw": 0.55},
        )

    ax_b.scatter([117.25], [104.50], s=54, marker="^", color="#FFFFFF", edgecolor=ALERT_RED, lw=1.25, zorder=5, label="Inkling-2 (-10.9% post-fix)")
    ax_b.scatter([137.30], [104.50], s=48, marker="^", color=ALERT_RED, edgecolor=INK, lw=0.7, alpha=0.65, zorder=4)
    draw_arrow(ax_b, (135.0, 104.50), (119.5, 104.50), color=ALERT_RED, lw=1.0, ls="--")
    ax_b.text(
        126.5,
        96.0,
        "Profiler buffer bug\n(+20 ms flush; fixed;\n-10.9% residual)",
        ha="center",
        va="top",
        fontsize=6.9,
        color=ALERT_RED,
        linespacing=1.22,
    )

    ax_b.text(
        0.04,
        0.96,
        "5 non-flush models (zero refits):\n"
        "Avg. error: 2.27% (bias +0.55%)\n"
        "All 6 incl. Inkling-2 (-10.9%): 3.7%",
        transform=ax_b.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        fontweight="bold",
        color=FOCAL_BLUE,
        linespacing=1.30,
    )

    ax_b.set_xlim(26, 152)
    ax_b.set_ylim(26, 152)
    ax_b.xaxis.set_major_locator(mticker.MultipleLocator(20))
    ax_b.yaxis.set_major_locator(mticker.MultipleLocator(20))
    ax_b.set_xlabel("Measured step latency (ms / step)", fontsize=8.6)
    ax_b.set_ylabel("Predicted step latency (ms / step)", fontsize=8.6)
    ax_b.grid(color=GRID_COL, lw=LW_HAIR, linestyle=":")
    ax_b.set_axisbelow(True)
    despine(ax_b)
    ax_b.legend(loc="lower right", bbox_to_anchor=(0.99, 0.02), fontsize=7.0)

    # -------------------------------------------------------------------------
    # PANEL d: 4-GPU Scaling & Skewed Expert Routing Summary
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(bot[0, 2])
    panel_title(ax_c, "d", "4-GPU Scaling & Skewed Expert Routing")

    skus = [
        "P1000\n4 SMs\n88 GB/s",
        "Tesla T4\n40 SMs\n280 GB/s",
        "L4\n58 SMs\n258 GB/s",
        "A100-80G\n108 SMs\n1,717 GB/s",
    ]
    eta_fp32 = np.array([93.5, 94.0, 95.0, 98.5])
    eta_q8 = np.array([84.9, 84.0, 86.0, 76.9])
    eta_q4 = np.array([67.2, 78.7, 84.5, 53.3])

    xc = np.arange(len(skus))
    wc = 0.27
    b_fp = ax_c.bar(xc - wc, eta_fp32, width=wc, color=GRAY_PALE, edgecolor=GRAY_MID, lw=0.75, label="FP32 (ideal)", zorder=3)
    b_q8 = ax_c.bar(xc, eta_q8, width=wc, color=GRAY_LIGHT, edgecolor=GRAY_DARK, lw=0.75, hatch="///", label="8-bit (Q8_0)", zorder=3)
    q4_cols = [FOCAL_BLUE, FOCAL_BLUE, FOCAL_BLUE, ALERT_RED]
    b_q4 = ax_c.bar(xc + wc, eta_q4, width=wc, color=q4_cols, edgecolor=INK, lw=0.75, label="4-bit (Q4_0/Q4_K)", zorder=3)

    for bars, is_q4, x_shift in ((b_fp, False, -0.02), (b_q8, False, 0.0), (b_q4, True, 0.04)):
        for idx, bar in enumerate(bars):
            h = bar.get_height()
            col = ALERT_RED if (is_q4 and idx == 3) else (FOCAL_BLUE if is_q4 else INK_SUB)
            lbl_txt = f"{h:.1f}%" if (is_q4 and idx == 3) else f"{h:.1f}"
            ax_c.text(
                bar.get_x() + bar.get_width() * 0.5 + x_shift,
                h + 2.0,
                lbl_txt,
                ha="center",
                va="bottom",
                fontsize=6.5,
                fontweight="bold" if is_q4 else "normal",
                color=col,
            )

    ax_c.text(
        0.99,
        0.98,
        "A100 4-bit drops to 53.3%;\n"
        "fixed 2-4 ms host overhead grows\n"
        "3% (P1000) -> 50%+ (A100)",
        transform=ax_c.transAxes,
        ha="right",
        va="top",
        fontsize=6.8,
        fontweight="bold",
        color=ALERT_RED,
        linespacing=1.24,
    )
    ax_c.text(
        0.99,
        0.79,
        "L3 Skewed Routing (Batch=8):\n"
        "Error 62% -> 5.0% (4 MoEs)\n"
        "Multi-SM tail wave closes\n"
        "98.4% of L4 gap (+21-91% A100)",
        transform=ax_c.transAxes,
        ha="right",
        va="top",
        fontsize=6.7,
        color=INK_MID,
        linespacing=1.22,
    )

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(skus, fontsize=7.6, color=INK)
    ax_c.set_ylim(0, 158)
    ax_c.set_yticks([0, 20, 40, 60, 80, 100])
    ax_c.set_ylabel("Measured VRAM bandwidth used (%)", fontsize=8.6)
    ax_c.grid(axis="y", color=GRID_COL, lw=LW_HAIR, linestyle=":")
    ax_c.set_axisbelow(True)
    despine(ax_c)
    ax_c.legend(loc="upper left", bbox_to_anchor=(0.00, 0.99), fontsize=7.1)

    return save_pub_figure(fig, out_dir, "fig2_system_model_v33_physics_and_validation")


# =============================================================================
# 5. FIGURE 3: MOE CACHING, RAM SCALING, DRAFTER ADAPTATION & QUALITY GATE
# =============================================================================
def build_figure_3(out_dir: Path, ext: Mapping[str, Any]) -> dict[str, Any]:
    fig = plt.figure(figsize=(14.8, 9.8), dpi=300)
    add_figure_header(
        fig,
        "Figure 3. Sparse-MoE GPU Caching, Drafter Adaptation & Strict Zero-Quality-Loss Gate",
        "1.19 million real expert-routing tokens across 4 MoE models, 18 trained drafter LoRAs, and strict quality verification (KL <= 0.01)",
        left_x=0.036,
    )

    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        left=0.145,
        right=0.968,
        top=0.888,
        bottom=0.072,
        hspace=0.40,
        wspace=0.42,
    )

    # -------------------------------------------------------------------------
    # PANEL a: Which GPU Expert Cache Policy Works Best? (10% VRAM Budget)
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    panel_title(ax_a, "a", "Which GPU Expert Cache Policy Works Best? (10% VRAM)")

    l3_rows = _parse_l3_showdown(ext.get("l3_showdown"))
    ya = np.arange(len(l3_rows))
    bh_a = 0.36
    mixed_vals = np.array([r["mixed"] for r in l3_rows])
    dec_vals = np.array([r["decode"] for r in l3_rows])

    ax_a.barh(
        ya + bh_a * 0.52,
        mixed_vals,
        height=bh_a,
        color=GRAY_PALE,
        edgecolor=GRAY_MID,
        lw=0.75,
        hatch="///",
        label="Mixed workload",
        zorder=3,
    )
    # Rougier Rule 6: Neutral Gray for ordinary policies, Focal Blue for Orion Winner, Alert Vermilion for failures
    dec_colors = [
        ALERT_RED if r["status"] in ("alert", "collapse") else (FOCAL_BLUE if r["status"] == "focal" else GRAY_MID)
        for r in l3_rows
    ]
    ax_a.barh(
        ya - bh_a * 0.52,
        dec_vals,
        height=bh_a,
        color=dec_colors,
        edgecolor=INK,
        lw=0.70,
        label="Decode loop (real generation)",
        zorder=3,
    )

    for i, r in enumerate(l3_rows):
        hi_x = max(r["mixed"], r["decode"])
        col = FOCAL_BLUE if r["status"] == "focal" else (ALERT_RED if r["status"] in ("alert", "collapse") else INK_SUB)
        ax_a.text(
            hi_x + 1.8,
            ya[i],
            f"{r['decode']:.1f}%  ({r['note']})",
            va="center",
            ha="left",
            fontsize=7.3,
            fontweight="bold" if r["status"] in ("focal", "collapse") else "normal",
            color=col,
        )

    draw_arrow(ax_a, (54.5, 1 + bh_a * 0.52), (28.2, 1 - bh_a * 0.52), color=ALERT_RED, lw=1.25, rad=0.18)

    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([r["label"] for r in l3_rows], fontsize=8.0, color=INK)
    ax_a.set_xlim(0, 128)
    ax_a.set_xticks([0, 20, 40, 60, 80])
    ax_a.set_xlabel("GPU cache hit rate (%, 4-model average)", fontsize=8.8)
    ax_a.grid(axis="x", color=GRID_COL, lw=LW_HAIR, linestyle=":")
    ax_a.set_axisbelow(True)
    despine(ax_a)
    ax_a.legend(loc="lower right", bbox_to_anchor=(0.99, 0.02), fontsize=7.5)

    # -------------------------------------------------------------------------
    # PANEL b: More GPU Cache = Fewer Slow RAM Reads (1.19M Tokens)
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    panel_title(ax_b, "b", "More GPU Cache = Fewer Slow RAM Reads (1.19M Tokens)")

    f_grid = np.linspace(0.05, 0.80, 200)
    miss_legacy = 100.0 * (1.0 - f_grid ** 0.55)
    ax_b.plot(f_grid, miss_legacy, color=ALERT_RED, lw=1.5, ls="--", zorder=3)
    ax_b.annotate(
        "Old textbook formula\n(wrong by 13-23 pp)",
        (0.24, 100.0 * (1.0 - 0.24 ** 0.55)),
        xytext=(34, 20),
        textcoords="offset points",
        fontsize=7.5,
        fontweight="bold",
        color=ALERT_RED,
        ha="left",
        va="bottom",
        arrowprops={"arrowstyle": "-", "color": ALERT_RED, "lw": 0.70},
    )

    # Neutral grays for 3 models + Focal Blue spotlight on Qwen3.6 (best cache reuse)
    mrc_models = [
        ("LFM2.5-24B (flattest)", 0.402, [61.6, 43.7, 21.1, 5.9], GRAY_DARK, "s", "-."),
        ("Gemma-4-26B", 0.319, [53.2, 33.5, 12.5, 2.4], GRAY_MID, "^", ":"),
        ("Inkling-2 (3x loop)", 0.283, [48.7, 32.3, 14.5, 3.8], GRAY_DARK, "D", "--"),
        ("Qwen3.6-35B (best reuse)", 0.246, [44.6, 27.0, 9.6, 1.8], FOCAL_BLUE, "o", "-"),
    ]
    emp_f = np.array([0.10, 0.20, 0.40, 0.65])
    for name, gamma, emp_miss, col, mkr, ls in mrc_models:
        lw_c = 1.9 if col == FOCAL_BLUE else 1.25
        ax_b.plot(f_grid, 100.0 * (1.0 - f_grid ** gamma), color=col, lw=lw_c, ls=ls, zorder=3)
        ax_b.plot(emp_f, emp_miss, color=col, lw=0.0, marker=mkr, ms=5.5, mec=INK, mew=0.70, zorder=5)

    # Pure white canvas: clean thin dotted reference line at 10% (NO shaded wash!)
    ax_b.axvline(0.10, color=GRAY_MID, lw=0.90, ls=":", zorder=1)
    ax_b.text(0.112, 95.0, "4 GiB laptop\ncache budget (~10%)", ha="left", va="top", fontsize=7.3, color=INK_SUB)

    lbl_specs = [
        ("LFM2.5-24B (flattest)", (0.40, 21.1), (36, 62), GRAY_DARK, "left"),
        ("Gemma-4-26B", (0.40, 12.5), (-18, -22), GRAY_DARK, "right"),
        ("Inkling-2 (3x loop)", (0.65, 3.8), (-4, 68), GRAY_DARK, "center"),
        ("Qwen3.6-35B\n(best reuse)", (0.20, 27.0), (-26, -34), FOCAL_BLUE, "left"),
    ]
    for txt, pt, (dx, dy), col, ha in lbl_specs:
        ax_b.annotate(
            txt,
            pt,
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.4,
            fontweight="bold" if col == FOCAL_BLUE else "normal",
            color=col,
            ha=ha,
            va="center",
            arrowprops={"arrowstyle": "-", "color": col, "lw": 0.60},
        )

    ax_b.set_xlim(0.04, 0.80)
    ax_b.set_ylim(0, 100)
    ax_b.set_xlabel("Fraction of experts cached on GPU", fontsize=8.8)
    ax_b.set_ylabel("Experts still read from slow RAM (%)", fontsize=8.8)
    ax_b.grid(axis="y", color=GRID_COL, lw=LW_HAIR, linestyle=":")
    ax_b.set_axisbelow(True)
    despine(ax_b)

    # -------------------------------------------------------------------------
    # PANEL c: Making Speculative Drafters Smarter Without Losing Base Quality
    # -------------------------------------------------------------------------
    sub_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 0], width_ratios=[1.12, 1.0], wspace=0.38)
    ax_c1 = fig.add_subplot(sub_c[0])
    panel_title(ax_c1, "c", "Smarter Drafters (0% Base Quality Loss)", pad=9.0)

    lfm_mb = np.array([0.0, 5.11, 10.20, 20.39])
    lfm_pp = np.array([0.0, 8.19, 10.36, 12.08])
    qwn_mb = np.array([0.0, 9.65, 19.28, 38.53])
    qwn_pp = np.array([0.0, 5.11, 6.04, 6.87])

    ax_c1.plot(lfm_mb, lfm_pp, color=FOCAL_BLUE, marker="s", ms=5.5, mec=INK, mew=0.70, ls="-", label="LFM2-350M drafter", zorder=4)
    ax_c1.plot(qwn_mb, qwn_pp, color=GRAY_DARK, marker="o", ms=5.5, mec=INK, mew=0.70, ls="--", label="Qwen3-0.6B drafter", zorder=4)

    for mb, pp, rlbl, (dx, dy), ha in ((5.11, 8.19, "r=8", (-6, 5), "right"), (10.20, 10.36, "r=16", (0, 8), "center"), (20.39, 12.08, "r=32", (0, 7), "center")):
        ax_c1.annotate(rlbl, (mb, pp), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=7.2, color=FOCAL_BLUE)
    for mb, pp, rlbl, (dx, dy) in ((9.65, 5.11, "r=8", (10, -10)), (19.28, 6.04, "r=16", (0, -12)), (38.53, 6.87, "r=32", (-4, -12))):
        ax_c1.annotate(rlbl, (mb, pp), xytext=(dx, dy), textcoords="offset points", ha="center", fontsize=7.2, color=GRAY_DARK)

    # Borderless direct callout (Rougier Rule 8: zero floating box!)
    ax_c1.annotate(
        "Sweet spot (r=8):\n~70% of max gain\nusing 25% VRAM",
        (6.0, 8.19),
        xytext=(29.0, 9.6),
        ha="center",
        va="center",
        fontsize=7.1,
        fontweight="bold",
        color=FOCAL_BLUE,
        linespacing=1.22,
        arrowprops={"arrowstyle": "-|>", "color": FOCAL_BLUE, "lw": 0.75},
    )
    ax_c1.set_xlim(-1.5, 43.0)
    ax_c1.set_ylim(0, 14.8)
    ax_c1.set_xlabel("Adapter VRAM size (MiB)", fontsize=8.3)
    ax_c1.set_ylabel("Draft accuracy gain (pp)", fontsize=8.3)
    ax_c1.grid(axis="y", color=GRID_COL, lw=LW_HAIR, linestyle=":")
    ax_c1.set_axisbelow(True)
    despine(ax_c1)
    ax_c1.legend(loc="lower right", bbox_to_anchor=(0.99, 0.04), fontsize=7.0)

    # Sub-panel c2: Zero-KV Drafter learning curve
    ax_c2 = fig.add_subplot(sub_c[1])
    epochs = np.array([0, 1, 2, 3, 4])
    etau_v3 = np.array([1.000, 1.228, 1.328, 1.376, 1.391])
    ax_c2.plot(epochs, etau_v3, color=FOCAL_BLUE, marker="o", ms=5.5, mec=INK, mew=0.70, lw=LW_DATA, zorder=4)
    ax_c2.scatter([4], [1.656], s=54, marker="^", color=FOCAL_TEAL, edgecolor=INK, lw=0.75, zorder=5)
    ax_c2.annotate("Code: 1.66", (4, 1.656), xytext=(-8, 5), textcoords="offset points", ha="right", fontsize=7.3, color=FOCAL_TEAL, fontweight="bold")
    ax_c2.annotate("Overall: 1.39", (4, 1.391), xytext=(-4, -14), textcoords="offset points", ha="right", fontsize=7.3, color=FOCAL_BLUE, fontweight="bold")

    ax_c2.axhline(2.667, color=GRAY_MID, lw=1.05, ls="--", zorder=3)
    ax_c2.text(0.1, 2.52, "Zero-KV prototype\nceiling: 2.67 tok/step\n(66% 1st-token hit)", fontsize=7.0, color=INK_SUB, va="top", linespacing=1.22)

    ax_c2.set_xticks(epochs)
    ax_c2.set_xticklabels(["Init", "Ep1", "Ep2", "Ep3", "Ep4"], fontsize=7.6)
    ax_c2.set_xlim(-0.35, 4.45)
    ax_c2.set_ylim(0.90, 2.88)
    ax_c2.set_xlabel("Zero-KV drafter epoch", fontsize=8.3)
    ax_c2.set_ylabel("Accepted tokens / step", fontsize=8.3)
    ax_c2.grid(axis="y", color=GRID_COL, lw=LW_HAIR, linestyle=":")
    ax_c2.set_axisbelow(True)
    despine(ax_c2)

    # -------------------------------------------------------------------------
    # PANEL d: Strict Zero-Quality-Loss Gate (KL Divergence <= 0.01)
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    panel_title(ax_d, "d", "Strict Zero-Quality-Loss Gate (KL Divergence <= 0.01)")

    kld_rows = [
        ("Gemma-4-E2B Drafter", 0.00012, "0.0000 (Passed & Shipped)", "pass"),
        ("Loop Self-Drafting", 0.0036, "0.0036 (0x speed -> Dropped)", "drop"),
        ("Qwen3.6 Hybrid Cache", 0.0062, "0.0062 (Passed & Shipped)", "pass"),
        ("LFM2.5 Hybrid Cache", 0.0087, "0.0087 (Passed & Shipped)", "pass"),
        ("Gemma-26B Float32 Router", 0.0774, "0.077 -> 0.082 (No fix, Rejected)", "fail"),
        ("Gemma-26B 8-bit KV Test", 0.0839, "0.084 -> 0.086 (Quant floor)", "fail"),
        ("Skip Last Model Loop", 0.1380, "0.1380 (Quality drop, Rejected)", "fail"),
    ]
    yd = np.arange(len(kld_rows))[::-1]

    # Pure white canvas (NO green/red shaded background bands!)
    ax_d.axvline(0.01, color=ALERT_RED, lw=1.2, ls="--", zorder=2)
    ax_d.text(0.0085, 6.42, "PASS (<= 0.01)", ha="right", va="top", fontsize=7.4, fontweight="bold", color=FOCAL_TEAL)
    ax_d.text(0.0120, 6.42, "REJECT (> 0.01)", ha="left", va="top", fontsize=7.4, fontweight="bold", color=ALERT_RED)

    for idx, (lbl, val, txt, status) in enumerate(kld_rows):
        yi = yd[idx]
        if status == "pass":
            col, mkr, mfc = FOCAL_TEAL, "o", FOCAL_TEAL
        elif status == "drop":
            col, mkr, mfc = GRAY_DARK, "s", "#FFFFFF"
        else:
            col, mkr, mfc = ALERT_RED, "D", "#FFFFFF"
        ax_d.hlines(yi, 7e-5, val, color=col, lw=1.35, alpha=0.80, zorder=3)
        ax_d.scatter([val], [yi], s=56, marker=mkr, color=mfc, edgecolor=col, lw=1.3, zorder=5)
        if "Float32 Router" in lbl:
            ax_d.scatter([0.0823], [yi], s=42, marker="x", color=ALERT_RED, lw=1.3, zorder=6)
        elif "8-bit KV" in lbl:
            ax_d.scatter([0.0864], [yi], s=42, marker="x", color=ALERT_RED, lw=1.3, zorder=6)

        if val < 0.01 and val >= 0.002:
            ax_d.text(val * 0.84, yi + 0.27, txt, va="bottom", ha="right", fontsize=7.1, color=col)
        else:
            x_txt = max(val * 1.32, 0.00024) if val < 0.01 else val * 1.32
            ax_d.text(x_txt, yi, txt, va="center", ha="left", fontsize=7.1, color=col)

    ax_d.set_xscale("log")
    ax_d.set_xlim(7e-5, 4.2)
    ax_d.set_ylim(-0.6, len(kld_rows) - 0.25)
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([r[0] for r in kld_rows], fontsize=7.8, color=INK)
    ax_d.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    ax_d.set_xticklabels(["<=1e-4", "1e-3", "0.01", "0.1", "1.0"])
    ax_d.set_xlabel("Quality drift vs. reference (KL divergence, log scale)", fontsize=8.6)
    ax_d.grid(axis="x", color=GRID_COL, lw=LW_HAIR, linestyle=":")
    ax_d.set_axisbelow(True)
    despine(ax_d)

    return save_pub_figure(fig, out_dir, "fig3_moe_cache_and_speculation_economics")


# =============================================================================
# 6. FIGURE 4: LIVE LONG-CONTEXT SCALING (ALL 6 MODELS) & 3 HARDWARE TIERS
# =============================================================================
def _default_live_context_curves() -> list[dict[str, Any]]:
    """Verified bare-metal ThinkPad P52 context ladders (opus_audit_context_ladder.json, 0 kB swap)."""
    specs: list[dict[str, Any]] = [
        {
            "preset": "gemma4-e2b-mtp",
            "short": "Gemma-4-E2B (128K GPU)",
            "color": FOCAL_BLUE,
            "marker": "o",
            "ls": "-",
            "points": [
                (1024, 67.382, 1182.760),
                (2048, 64.691, 1154.222),
                (4096, 60.562, 977.801),
                (8192, 53.967, 756.995),
                (16384, 45.080, 517.555),
                (32768, 33.056, 317.177),
                (65536, 20.772, 178.696),
                (124518, 12.403, 100.059),
            ],
        },
        {
            "preset": "lfm3-dflash",
            "short": "LFM3-1.7B (32K GPU)",
            "color": FOCAL_TEAL,
            "marker": "s",
            "ls": "--",
            "points": [
                (1024, 50.552, 716.272),
                (2048, 46.182, 741.601),
                (4096, 40.094, 704.001),
                (8192, 31.310, 636.654),
                (16384, 19.674, 529.244),
                (31129, 11.256, 400.394),
            ],
        },
        {
            "preset": "lfm24b-dflash",
            "short": "LFM2.5-24B (40K MoE)",
            "color": MUTED_AMBER,
            "marker": "^",
            "ls": "-.",
            "points": [
                (512, 22.840, 256.182),
                (1024, 28.546, 270.455),
                (2048, 28.235, 288.442),
                (4096, 26.085, 282.220),
                (8192, 21.864, 261.102),
                (16384, 20.242, 223.292),
                (32768, 17.611, 171.242),
                (38912, 15.531, 157.571),
            ],
        },
        {
            "preset": "qwen36-35b-dflash",
            "short": "Qwen3.6-35B (16K MoE)",
            "color": GRAY_DARK,
            "marker": "D",
            "ls": "-",
            "points": [
                (512, 25.110, 172.177),
                (1024, 25.861, 191.738),
                (2048, 22.921, 188.550),
                (4096, 22.315, 184.432),
                (8192, 18.297, 166.324),
                (15564, 12.371, 142.813),
            ],
        },
        {
            "preset": "gemma4-26b-mtp",
            "short": "Gemma-4-26B (32K MoE)",
            "color": GRAY_MID,
            "marker": "v",
            "ls": ":",
            "points": [
                (512, 24.057, 176.197),
                (1024, 23.054, 174.911),
                (2048, 19.580, 169.440),
                (4096, 18.587, 156.843),
                (8192, 17.901, 134.911),
                (16384, 17.068, 105.110),
                (31129, 14.220, 75.415),
            ],
        },
        {
            "preset": "inkling2-q4km-128k-solo",
            "short": "Inkling-2 (128K CPU KV)",
            "color": ALERT_RED,
            "marker": "P",
            "ls": "--",
            "points": [
                (1024, 10.656, 81.206),
                (2048, 11.760, 80.113),
                (4096, 10.312, 76.399),
                (8192, 10.375, 70.879),
                (16384, 8.922, 61.710),
                (32768, 9.087, 47.764),
                (65536, 7.315, 33.204),
                (131072, 5.045, 20.590),
            ],
        },
    ]

    out: list[dict[str, Any]] = []
    for sp in specs:
        pts = sp["points"]
        out.append(
            {
                **sp,
                "ctx_arr": np.array([p[0] for p in pts], dtype=float),
                "tg_arr": np.array([p[1] for p in pts], dtype=float),
                "pp_arr": np.array([p[2] for p in pts], dtype=float),
            }
        )
    return out


def build_figure_4(out_dir: Path, ext: Mapping[str, Any]) -> dict[str, Any]:
    live_ladders = _parse_context_ladder(ext.get("context_ladder"))
    w5_long = _extract_wave5_longctx_rows(ext)

    fig = plt.figure(figsize=(15.0, 10.2), dpi=300)
    add_figure_header(
        fig,
        "Figure 4. Long-Context Scaling (All 6 Models) & Performance Across 3 Hardware Tiers",
        "100% live bare-metal P52 context ladders (512 to 128K tokens, 0 kB swap), compared against AMD Strix Halo (128 GiB) and NVIDIA RTX 3090 (24 GiB)",
        left_x=0.042,
    )

    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        left=0.088,
        right=0.970,
        top=0.848,
        bottom=0.070,
        hspace=0.44,
        wspace=0.35,
    )

    curves = _default_live_context_curves()

    # Single shared top legend across Panels a & b (3 columns x 2 rows = 100% live measured!)
    shared_handles = [
        Line2D(
            [0],
            [0],
            color=c["color"],
            marker=c["marker"],
            ms=5.5,
            mec=INK,
            mew=0.7,
            lw=LW_DATA,
            ls=c["ls"],
            label=c["short"],
        )
        for c in curves
    ]
    fig.legend(
        handles=shared_handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.916),
        ncol=3,
        fontsize=8.0,
        columnspacing=1.8,
        handlelength=2.0,
        handletextpad=0.55,
        frameon=False,
    )

    ctx_ticks = [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]
    ctx_labels = ["512", "1K", "2K", "4K", "8K", "16K", "32K", "64K", "128K"]

    # -------------------------------------------------------------------------
    # PANEL a: Live Decode Speed (tokens/s) Across Context Length (512 to 128K)
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    panel_title(ax_a, "a", "Live Decode Speed (tokens/s) Across Context Length (512 to 128K)")

    ax_a.axvline(4096, color=GRAY_MID, lw=0.95, ls=":", zorder=1)
    ax_a.text(3650, 3.8, "CPU L3 cache\nfull (~4K)", fontsize=7.0, color=INK_SUB, ha="right", va="center", linespacing=1.18)

    for c in curves:
        live_pts = live_ladders.get(c["preset"])
        if live_pts:
            xs = np.array([r["ctx"] for r in live_pts], dtype=float)
            ys = np.array([r["tg"] for r in live_pts], dtype=float)
        else:
            xs = c["ctx_arr"]
            ys = c["tg_arr"]
        ax_a.plot(
            xs,
            ys,
            color=c["color"],
            ls=c["ls"],
            lw=LW_DATA,
            marker=c["marker"],
            ms=5.3,
            mec=INK,
            mew=0.7,
            zorder=4,
        )

    # Self-contained borderless callout for separate-protocol long-context A/B wins
    # (keeps the 6 live ladder curves 100% uncluttered and avoids cross-protocol overlay!)
    e2b_off = w5_long["w5_12_e2b124k"]["mean_off"]
    e2b_on = w5_long["w5_12_e2b124k"]["mean_on"]
    e2b_pct = w5_long["w5_12_e2b124k"]["delta"]
    q32_off = w5_long["w5_11v2_qwen32k"]["mean_off"]
    q32_on = w5_long["w5_11v2_qwen32k"]["mean_on"]
    q32_pct = w5_long["w5_11v2_qwen32k"]["delta"]
    ink64_off = w5_long["w5_11v2_ink64k"]["mean_off"]
    ink64_on = w5_long["w5_11v2_ink64k"]["mean_on"]
    ink64_pct = w5_long["w5_11v2_ink64k"]["delta"]

    ax_a.text(
        0.98,
        0.97,
        "100% live bare-metal P52 ladders (0 kB swap)",
        transform=ax_a.transAxes,
        ha="right",
        va="top",
        fontsize=6.9,
        fontweight="bold",
        color=INK,
    )
    ax_a.text(
        0.98,
        0.89,
        "Long-Ctx Bit-Exact A/B Wins (Edit Prompt):\n"
        f"Qwen3.6-128K 32K: {q32_off:.1f} -> {q32_on:.1f} (+{q32_pct:.1f}%, 4/4)\n"
        f"Inkling-2 64K: {ink64_off:.1f} -> {ink64_on:.1f} (+{ink64_pct:.1f}%, 4/4)\n"
        f"Gemma-4-E2B 124K: {e2b_off:.1f} -> {e2b_on:.1f} (+{e2b_pct:.1f}%, 4/4)",
        transform=ax_a.transAxes,
        ha="right",
        va="top",
        fontsize=6.5,
        color=FOCAL_BLUE,
        fontweight="bold",
        linespacing=1.30,
    )

    ax_a.set_xscale("log", base=2)
    ax_a.set_xticks(ctx_ticks)
    ax_a.set_xticklabels(ctx_labels, fontsize=7.9)
    ax_a.set_xlim(420, 175000)
    ax_a.set_ylim(0, 74)
    ax_a.set_xlabel("Context length (tokens, log scale)", fontsize=8.8)
    ax_a.set_ylabel("Decode speed (tokens / second)", fontsize=8.8)
    ax_a.grid(axis="y", color=GRID_COL, lw=LW_HAIR, linestyle=":")
    ax_a.set_axisbelow(True)
    despine(ax_a)

    # -------------------------------------------------------------------------
    # PANEL b: Live Prompt Processing Speed (prefill tokens/s) & Wait Time (TTFT)
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    panel_title(ax_b, "b", "Live Prompt Processing Speed (prefill) & Wait Time (TTFT)")

    x_iso = np.array([512.0, 165000.0])
    for ttft_s, lbl_t, x_lbl in (
        (10.0, "Wait: 10 s", 8500),
        (60.0, "Wait: 1 min", 36000),
        (600.0, "Wait: 10 min", 118000),
        (3600.0, "Wait: 1 hr", 112000),
    ):
        ax_b.plot(x_iso, x_iso / ttft_s, color=GRAY_MID, lw=0.75, ls=":", alpha=0.75, zorder=1)
        y_lbl = x_lbl / ttft_s
        if 12.0 <= y_lbl <= 1850.0:
            ax_b.text(x_lbl, y_lbl * 1.22, lbl_t, fontsize=7.1, color=INK_SUB, rotation=24, ha="center")

    for c in curves:
        live_pts = live_ladders.get(c["preset"])
        if live_pts:
            xs = np.array([r["ctx"] for r in live_pts if math.isfinite(r["pp"])], dtype=float)
            ys = np.array([r["pp"] for r in live_pts if math.isfinite(r["pp"])], dtype=float)
        else:
            xs = c["ctx_arr"]
            ys = c["pp_arr"]
        if len(xs) > 0:
            ax_b.plot(
                xs,
                ys,
                color=c["color"],
                ls=c["ls"],
                lw=LW_DATA,
                marker=c["marker"],
                ms=5.3,
                mec=INK,
                mew=0.7,
                zorder=4,
            )

    ax_b.text(
        0.03,
        0.05,
        "Quadratic attention wall at 128K (live P52):\n"
        "Gemma-4-E2B: 20.7 min | Inkling-2: 106 min\n"
        "(0 s wait when prefix cache is warm)",
        transform=ax_b.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.2,
        color=INK_SUB,
        linespacing=1.28,
    )

    ax_b.set_xscale("log", base=2)
    ax_b.set_yscale("log")
    ax_b.set_xticks(ctx_ticks)
    ax_b.set_xticklabels(ctx_labels, fontsize=7.9)
    ax_b.set_yticks([10, 30, 100, 300, 1000])
    ax_b.set_yticklabels(["10", "30", "100", "300", "1K"])
    ax_b.set_xlim(420, 175000)
    ax_b.set_ylim(8, 2500)
    ax_b.set_xlabel("Prompt length (tokens, log scale)", fontsize=8.8)
    ax_b.set_ylabel("Prompt processing speed (tok/s, log)", fontsize=8.8)
    ax_b.grid(axis="y", which="major", color=GRID_COL, lw=LW_HAIR, linestyle=":")
    ax_b.set_axisbelow(True)
    despine(ax_b)

    # -------------------------------------------------------------------------
    # PANEL c: Decode Speed Across 3 Hardware Tiers (Focal Blue vs Neutral Gray)
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    panel_title(ax_c, "c", "Decode Speed Across 3 Hardware Tiers")

    hw_models = ["Inkling-2", "Gemma-4-26B", "Qwen3.6-35B", "LFM2.5-24B", "LFM3-1.7B", "Gemma-4-E2B"]
    p52_dec = np.array([12.1, 25.4, 26.7, 29.7, 48.1, 62.2])
    sh_lo = np.array([50.0, 70.0, 80.0, 95.0, 100.0, 130.0])
    sh_hi = np.array([85.0, 110.0, 125.0, 140.0, 150.0, 190.0])
    rtx_lo = np.array([90.0, 120.0, 140.0, 160.0, 250.0, 300.0])
    rtx_hi = np.array([150.0, 180.0, 220.0, 240.0, 380.0, 450.0])

    yc = np.arange(len(hw_models))
    bh_c = 0.25

    # Rougier Rule 6: Solid Focal Blue for Measured Live P52, Neutral Hatched Grays for Projected Tiers!
    ax_c.barh(yc - bh_c, p52_dec, height=bh_c, color=FOCAL_BLUE, edgecolor=INK, lw=0.70, label="ThinkPad P52 4 GiB (Measured Live)", zorder=3)
    ax_c.barh(yc, sh_lo, height=bh_c, color=GRAY_PALE, edgecolor=GRAY_DARK, lw=0.75, hatch="///", label="AMD Strix Halo 128 GiB (Projected)", zorder=3)
    ax_c.barh(yc, sh_hi - sh_lo, left=sh_lo, height=bh_c, color="#FFFFFF", edgecolor=GRAY_DARK, lw=0.65, hatch="///", zorder=3)
    ax_c.barh(yc + bh_c, rtx_lo, height=bh_c, color=GRAY_LIGHT, edgecolor=INK, lw=0.75, hatch="...", label="NVIDIA RTX 3090 24 GiB (Projected)", zorder=3)
    ax_c.barh(yc + bh_c, rtx_hi - rtx_lo, left=rtx_lo, height=bh_c, color="#FFFFFF", edgecolor=INK, lw=0.65, hatch="...", zorder=3)

    for i in range(len(hw_models)):
        ax_c.text(p52_dec[i] + 6.0, yc[i] - bh_c, f"{p52_dec[i]:.1f}", va="center", ha="left", fontsize=7.4, fontweight="bold", color=FOCAL_BLUE)
        ax_c.text(sh_hi[i] + 6.0, yc[i], f"{int(sh_lo[i])}-{int(sh_hi[i])}", va="center", ha="left", fontsize=7.3, color=INK_SUB)
        ax_c.text(rtx_hi[i] + 6.0, yc[i] + bh_c, f"{int(rtx_lo[i])}-{int(rtx_hi[i])} tok/s", va="center", ha="left", fontsize=7.4, color=INK)

    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(hw_models, fontsize=8.0, color=INK)
    ax_c.set_xlim(0, 585)
    ax_c.set_xlabel("Decode speed (tokens/s; hatched = projected range)", fontsize=8.6)
    ax_c.grid(axis="x", color=GRID_COL, lw=LW_HAIR, linestyle=":")
    ax_c.set_axisbelow(True)
    despine(ax_c)
    ax_c.legend(loc="lower right", bbox_to_anchor=(0.99, 0.02), fontsize=7.4)

    # -------------------------------------------------------------------------
    # PANEL d: Prompt Prefill Speed (512-1K tok) & 16K Wait Time Across 3 Tiers
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    panel_title(ax_d, "d", "Prompt Prefill Speed (512-1K) & 16K Wait Across 3 Tiers")

    p52_pp = np.array([81.2, 176.2, 172.2, 256.2, 716.3, 1182.8])
    sh_pp_lo = np.array([400.0, 750.0, 900.0, 1100.0, 2200.0, 2500.0])
    sh_pp_hi = np.array([700.0, 1250.0, 1500.0, 1800.0, 3500.0, 4000.0])
    rtx_pp_lo = np.array([1100.0, 2000.0, 2500.0, 3000.0, 6500.0, 7000.0])
    rtx_pp_hi = np.array([1900.0, 3500.0, 4200.0, 5000.0, 10000.0, 11000.0])

    base_x = 10.0
    ax_d.set_xscale("log")
    ax_d.barh(yc - bh_c, p52_pp - base_x, left=base_x, height=bh_c, color=FOCAL_BLUE, edgecolor=INK, lw=0.70, zorder=3)
    ax_d.barh(yc, sh_pp_lo - base_x, left=base_x, height=bh_c, color=GRAY_PALE, edgecolor=GRAY_DARK, lw=0.75, hatch="///", zorder=3)
    ax_d.barh(yc, sh_pp_hi - sh_pp_lo, left=sh_pp_lo, height=bh_c, color="#FFFFFF", edgecolor=GRAY_DARK, lw=0.65, hatch="///", zorder=3)
    ax_d.barh(yc + bh_c, rtx_pp_lo - base_x, left=base_x, height=bh_c, color=GRAY_LIGHT, edgecolor=INK, lw=0.75, hatch="...", zorder=3)
    ax_d.barh(yc + bh_c, rtx_pp_hi - rtx_pp_lo, left=rtx_pp_lo, height=bh_c, color="#FFFFFF", edgecolor=INK, lw=0.65, hatch="...", zorder=3)

    ttft_16k_notes = [
        "16K wait: 4.4m -> 11 s (24x)",
        "16K wait: 2.6m -> 6 s (26x)",
        "16K wait: 1.8m -> 5 s (22x)",
        "16K wait: 1.2m -> 4 s (18x)",
        "716 -> 10K tok/s (14x)",
        "1.2K -> 11K tok/s (9x)",
    ]
    for i in range(len(hw_models)):
        ax_d.text(p52_pp[i] * 1.15, yc[i] - bh_c, f"{int(round(p52_pp[i]))}", va="center", ha="left", fontsize=7.3, fontweight="bold", color=FOCAL_BLUE)
        ax_d.text(rtx_pp_hi[i] * 1.16, yc[i] + bh_c, ttft_16k_notes[i], va="center", ha="left", fontsize=7.2, color=INK)

    # Borderless callout in dedicated open space below Inkling-2 (zero overlap!)
    ax_d.text(
        0.50,
        0.02,
        "Live P52 Rescues:  Fast Penalty Sampler 43.7x verify (4.57 -> 0.10 ms; +7.2% greedy LFM3, 4/4);\n"
        "Qwen3.6 batch threads 12 -> 8 adds +11%..+23% short prefill (3,910 MiB sweep excursion fixed)",
        transform=ax_d.transAxes,
        ha="center",
        va="bottom",
        fontsize=6.9,
        fontweight="bold",
        color=FOCAL_BLUE,
        linespacing=1.28,
    )

    ax_d.set_yticks(yc)
    ax_d.set_yticklabels(hw_models, fontsize=8.0, color=INK)
    ax_d.set_xlim(10, 320000)
    ax_d.set_ylim(-1.68, 5.60)
    ax_d.set_xticks([10, 30, 100, 300, 1000, 3000, 10000])
    ax_d.set_xticklabels(["10", "30", "100", "300", "1K", "3K", "10K"])
    ax_d.set_xlabel("Prompt prefill speed (tokens/s, log scale)", fontsize=8.6)
    ax_d.grid(axis="x", which="major", color=GRID_COL, lw=LW_HAIR, linestyle=":")
    ax_d.set_axisbelow(True)
    despine(ax_d)

    return save_pub_figure(fig, out_dir, "fig4_long_context_and_hardware_tradeoffs")


# =============================================================================
# 7. PLAIN-ENGLISH SELF-EXPLANATORY CAPTIONS (Rougier Rule 4)
# =============================================================================
def build_publication_captions(has_live_ladder: bool = True) -> str:
    _ = has_live_ladder
    return "\n".join(
        [
            "# Plain-English Publication Figure Captions (orion-opt-lab)",
            "",
            "## Figure 1 (`fig1_orion_architecture_and_throughput.png`)",
            "**Takeaway / How to read this figure:** Modern 24B-35B Mixture-of-Experts (MoE) AI models run 1.36x to 2.40x faster on a "
            "2018 4 GiB laptop with zero quality loss by keeping hot layers and small drafters on the fast 88.1 GB/s GPU, streaming "
            "cold experts from 30.4 GB/s system RAM, and balancing long-context attention across all 6 CPU cores. "
            "(a) Physical hardware block diagram of the ThinkPad P52 (Intel Core i7-8850H 6-core CPU, 32 GiB DDR4 RAM, 4 GiB NVIDIA "
            "Quadro P1000 GPU) with wire widths proportional to measured bandwidth (VRAM 88.1 : RAM 30.4 : PCIe 12.8 GB/s = 6.9 : 2.4 : 1.0) "
            "and numbered 4-step token flow. "
            "(b) Live bare-metal generation speed before vs. after optimization across all 6 models (0% quality loss: bit-exact per A/B "
            "or KLD <= 0.01 gate; per-session verified anchors: E2B 62.2 / Qwen3.6 26.7 / Gemma-26B 25.4 from W5-1E-v2, LFM3 48.1 from "
            "W5-10 OFF, LFM2.5-24B 29.7 from W5-9 T=0.1, Inkling-2 12.1 from W5-6A OFF; E2B 7-prompt peak 71.5 tok/s / 2.04x). "
            "(c) Symmetric 1-row-per-slice Wave-5 A/B forest plot with 95% Student-t CIs at each slice's primary ledger target preset: "
            "4 shipped wins in blue (+35.2% Qwen3.6-128K 32K 6-core split-KV, +10.3% LFM3 GPU occupancy, +7.2% LFM3 fast penalty sampler, "
            "+4.0% E2B 124.5K GPU attention) alongside all 6 reverted Wave-5 experiments in vermilion (reconciled with ledger #60..#69). "
            "(d) Per-model step latency split (CPU wait, GPU work, PCIe sync, host/draft) paired with verified peak GPU VRAM (<= 3,880 MiB "
            "on 3-domain A/B, <= 3,898 MiB across 128K ladders; 0 kB swap on KEPT runs; 1 desktop sweep excursion at 3,910 MiB fixed via "
            "qwen36 moe-cache-mib 710 -> 672).",
            "",
            "## Figure 2 (`fig2_system_model_v33_physics_and_validation.png`)",
            "**Takeaway / How to read this figure:** Instead of guessing optimizations by trial and error, a 6-layer first-principles "
            "measurement and prediction model (L0 hardware ceilings through L5 statistical gating) predicts real laptop speed within 2.27% "
            "error on the 5 non-flush models (3.7% across all 6 including Inkling-2's -10.9% post-fix residual) with zero curve-fitting. "
            "(a) End-to-end 6-layer stack (L0 Hardware Ceilings -> L1 Kernel Roofline -> L2 CPU||GPU Schedule -> L3 MoE Cache Model -> "
            "L4 Draft & Sampler -> L5 Statistical Gate) showing how real hardware probes drive every prediction and catch real bugs "
            "without ever refitting silicon constants. "
            "(b) GPU roofline chart (L1) for the Quadro P1000 showing memory bandwidth (88.1 GB/s peak), math units, and the 4x narrower "
            "Load/Store pipe (which caps Q8_0 batch=6 below the MEM/ALU roof until our occupancy fix delivered +10.3% live speed; reverted "
            "-4.1% shared-memory stride experiment marked honestly). "
            "(c) Predicted vs. measured step latency across all 6 bare-metal models (5 non-flush models: 2.27% avg. error, +0.55% bias; "
            "all 6 including Inkling-2's -10.9% post-fix residual after fixing the +20 ms profiler flush bug: 3.7% avg. error). "
            "(d) Measured VRAM bandwidth utilization across 4 NVIDIA GPU generations (P1000, T4, L4, A100-80GB at 1,717 GB/s: 98.5% / "
            "76.9% / 53.3%) where 4-bit utilization drops to 53.3% on A100 as fixed 2-4 ms CPU/host overheads grow from ~3% to over 50%, "
            "alongside L3 skewed expert routing (62% -> 5.0% error across 4 MoEs) and multi-SM wave efficiency (98.4% L4 closure).",
            "",
            "## Figure 3 (`fig3_moe_cache_and_speculation_economics.png`)",
            "**Takeaway / How to read this figure:** Smart GPU expert caching cuts slow PCIe traffic by up to 79%, tiny 5-10 MiB drafter "
            "adapters boost speculation without touching base weights, and a strict quality gate rejects any change exceeding 0.01 KL divergence. "
            "(a) Head-to-head comparison of 6 GPU expert cache policies at a tight 10% VRAM budget across 4 MoE models: Least-Stale fails (12%), "
            "SIEVE collapses by 23 percentage points during layer-by-layer decode loops, and our Orion cache delivers the highest decode hit rate "
            "(53.8%) while cutting PCIe uploads by 68% to 79% vs. S3-FIFO (71.8% theoretical oracle ceiling). "
            "(b) Measured miss-rate curves across 1.19 million routing tokens proving the old textbook formula overpredicts misses by 13-23 pp "
            "and showing Qwen3.6-35B has the strongest hot-expert reuse. "
            "(c) Left: Training 18 domain drafter LoRAs shows rank-8 adapters (5-10 MiB) capture ~70% of max accuracy gain at 25% VRAM cost "
            "with 0% base quality change. Right: A 34 MiB zero-KV drafter climbs steadily from 1.00 to 1.39 accepted tokens/step (1.66 on code) "
            "toward the 2.67 prototype ceiling. "
            "(d) Strict quality gate on a log scale against the 0.01 KL-divergence limit: shipped changes pass in teal, zero-speed loop "
            "self-drafting is dropped in gray, and quality-drifting experiments (Gemma-4-26B Float32 router test, skipping the last loop) are rejected in vermilion.",
            "",
            "## Figure 4 (`fig4_long_context_and_hardware_tradeoffs.png`)",
            "**Takeaway / How to read this figure:** Across 100% live bare-metal P52 context ladders (512 to 128K tokens, 0 kB swap), long-context "
            "decoding slows once KV caches spill out of L3/L2 and prompt processing hits quadratic attention walls at 128K (20.7 min on Gemma-4-E2B, "
            "106 min on Inkling-2 when cold), while targeted 6-core split-KV and 128K GPU attention fixes recover +4% to +35% speed bit-identically "
            "and moving to unified memory (Strix Halo) or a 24 GiB GPU (RTX 3090) unlocks 3x-8x faster decoding and 9x-26x faster 16K prefill. "
            "(a) 100% live bare-metal decode speed (tokens/s) from 512 to 128K across all 6 models sharing one top legend with panel b, "
            "paired with a self-contained callout summarizing our separate edit-prompt bit-exact controlled A/B wins: Qwen3.6-128K 32K "
            "8.0 -> 10.8 tok/s (+35.2%, 4/4), Inkling-2 64K 7.3 -> 8.1 tok/s (+10.9%, 4/4), and Gemma-4-E2B 124.5K 15.4 -> 16.0 tok/s (+4.0%, 4/4). "
            "(b) 100% live bare-metal prompt-processing speed (prefill tokens/s, log scale) with 10 s, 1 min, 10 min, and 1 hr wait-time contours "
            "showing exact cold 128K prompt wait times (0 s when prefix cache is warm). "
            "(c) Decode speed comparing measured live ThinkPad P52 (solid blue) against projected ranges for AMD Strix Halo 128 GiB and "
            "NVIDIA RTX 3090 24 GiB (neutral hatched gray). "
            "(d) Log-scale prompt prefill speed (512-1K tokens) and live 16K prompt wait times across the 3 hardware tiers, alongside our live "
            "fast penalty sampler rescue (43.7x faster verify, +7.2% greedy LFM3 4/4) and Qwen3.6 batch-thread tuning (+11%..+23% short prefill; "
            "3,910 MiB desktop sweep excursion fixed via qwen36 moe-cache-mib 710 -> 672).",
            "",
        ]
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate 4 consolidated Rougier (2014) publication figures for orion-opt-lab."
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
        help="Optional path to write standalone plain-English publication captions Markdown.",
    )
    args = parser.parse_args(argv)

    apply_rougier_style()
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
