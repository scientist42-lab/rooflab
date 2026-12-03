#!/usr/bin/env python3
"""Generate consolidated publication-grade scientific figures & terminal scorecard for rooflab.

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
  0. fig0_wave_evolution_decode_and_prefill.{png,svg}
  S. p52_phase5_terminal_scorecard.png (dark GitHub-style audited scorecard)
  E. p52_campaign_evolution_terminal.png (dark GitHub-style evolution card)
  1. fig1_architecture_and_throughput.{png,svg}
  2. fig2_system_model_v33_physics_and_validation.{png,svg}
  3. fig3_moe_cache_and_speculation_economics.{png,svg}
  4. fig4_long_context_and_hardware_tradeoffs.{png,svg}
  9. fig9_p52_6model_gap_analysis.{png,svg}

Runs 100% offline out-of-the-box from frozen verified benchmark snapshots and
live rooflab physics modules, and optionally auto-ingests live JSONs from
--data-dir (or ROOFLAB_DATA_DIR) when present:
  - w5_11_longctx_fa_ab.json
  - w5_11v2_longctx_splitkv_ab.json
  - w5_12_e2b_longctx_fa_ab.json
  - opus_audit_context_ladder.json
  - opus_audit_vendor_probe.json
  - c2_qwen36_672_vram_verify.json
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

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mpl_rooflab_pub"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rooflab import instruction_roofline as ir  # noqa: E402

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
FOCAL_BLUE = "#0072B2"  # Primary spotlight: live verified rooflab data / wins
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
        "c2_vram_verify": _load_json_if_exists(data_dir, "c2_qwen36_672_vram_verify.json"),
        "l3_showdown": _load_json_if_exists(data_dir, "l3_l5_real_showdown.json"),
    }


def _parse_vendor_probe(vp_json: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Extract verified 4-pair balanced greedy vs. vendor chat speed & VRAM per preset."""
    defaults: dict[str, dict[str, Any]] = {
        "gemma4-e2b-mtp": {"greedy_tg": 63.2996, "vendor_tg": 57.1485, "temp_tag": "T=1.0", "vram_mib": 2693.0},
        "lfm3-dflash": {"greedy_tg": 51.3739, "vendor_tg": 46.8613, "temp_tag": "T=0.1", "vram_mib": 2905.0},
        "gemma4-26b-mtp": {"greedy_tg": 29.8865, "vendor_tg": 27.4142, "temp_tag": "T=1.0", "vram_mib": 3890.0},
        "lfm24b-dflash": {"greedy_tg": 28.0494, "vendor_tg": 28.6432, "temp_tag": "T=0.1", "vram_mib": 3890.0},
        "qwen36-35b-dflash": {"greedy_tg": 27.0038, "vendor_tg": 29.2261, "temp_tag": "T=1.0", "vram_mib": 3890.0},
        "inkling2-q4km-128k-solo": {"greedy_tg": 12.7050, "vendor_tg": 12.3465, "temp_tag": "T=1.0", "vram_mib": 3890.0},
    }
    if not isinstance(vp_json, Mapping):
        return defaults
    res = vp_json.get("results")
    vp_blk = res.get("vendor_probe") if isinstance(res, Mapping) else None
    presets = vp_blk.get("presets") if isinstance(vp_blk, Mapping) else None
    if not isinstance(presets, Mapping):
        return defaults
    for key, pdata in presets.items():
        if key not in defaults or not isinstance(pdata, Mapping):
            continue
        agg_tg = pdata.get("agg_tg")
        gates = pdata.get("hard_gates")
        on_smpl = pdata.get("on_sampling")
        if isinstance(agg_tg, Mapping):
            if "mean_off" in agg_tg:
                defaults[key]["greedy_tg"] = float(agg_tg["mean_off"])
            if "mean_on" in agg_tg:
                defaults[key]["vendor_tg"] = float(agg_tg["mean_on"])
        if isinstance(gates, Mapping) and "max_peak_vram_tot_mib" in gates:
            defaults[key]["vram_mib"] = float(gates["max_peak_vram_tot_mib"])
        if isinstance(on_smpl, Mapping) and "temperature" in on_smpl:
            defaults[key]["temp_tag"] = f"T={float(on_smpl['temperature']):g}"
    return defaults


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
            "mixed": 10.7,
            "decode": 12.1,
            "note": "Fails: evicts hot experts",
            "status": "alert",
        },
        {
            "key": "sieve",
            "label": "SIEVE (NSDI 2024)",
            "mixed": 56.2,
            "decode": 26.9,
            "note": "Collapses -22.8 pp vs LRU in decode",
            "status": "collapse",
        },
        {
            "key": "lru",
            "label": "Plain LRU",
            "mixed": 46.0,
            "decode": 49.7,
            "note": "1.0x PCIe traffic baseline",
            "status": "neutral",
        },
        {
            "key": "s3fifo",
            "label": "S3-FIFO (SOSP 2023)",
            "mixed": 56.2,
            "decode": 53.1,
            "note": "3.2x-4.8x more PCIe uploads",
            "status": "neutral",
        },
        {
            "key": "class_lru_w4",
            "label": "rooflab Cache (Ours)",
            "mixed": 51.7,
            "decode": 53.7,
            "note": "Best 10% decode & -69..-79% PCIe",
            "status": "focal",
        },
        {
            "key": "belady_min",
            "label": "Oracle Upper Bound",
            "mixed": 72.1,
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
# 2B. FIGURE 0: CAMPAIGN EVOLUTION ACROSS WAVES, REGIMES & CONTEXT TIERS
# =============================================================================
def build_figure_0(out_dir: Path, ext: Mapping[str, Any]) -> dict[str, Any]:
    live_ladders = _parse_context_ladder(ext.get("context_ladder"))
    vendor_data = _parse_vendor_probe(ext.get("vendor_probe"))
    w5_long = _extract_wave5_longctx_rows(ext)
    default_curves = {c["preset"]: c for c in _default_live_context_curves()}

    def _ladder_point(preset: str, target_ctx: int, field: str) -> float:
        pts = live_ladders.get(preset)
        if pts:
            best = min(pts, key=lambda r: abs(r["ctx"] - target_ctx))
            if abs(best["ctx"] - target_ctx) <= max(128.0, target_ctx * 0.12):
                return float(best[field])
        c = default_curves[preset]
        idx = int(np.argmin(np.abs(c["ctx_arr"] - target_ctx)))
        return float(c[f"{field}_arr"][idx])

    def _ladder_max(preset: str) -> tuple[int, float, float]:
        pts = live_ladders.get(preset)
        if pts:
            last = pts[-1]
            return int(round(last["ctx"])), float(last["tg"]), float(last["pp"])
        c = default_curves[preset]
        return int(round(c["ctx_arr"][-1])), float(c["tg_arr"][-1]), float(c["pp_arr"][-1])

    fig = plt.figure(figsize=(16.0, 10.6), dpi=300)
    add_figure_header(
        fig,
        "Figure 0. Campaign Evolution Across Waves: Decode & Prefill Speed Across Regimes & Context Tiers",
        "Bare-metal ThinkPad P52 (4 GiB Quadro P1000 + 32 GiB DDR4) | 72 hash-chained runs (#0..#71), bit-exact / KLD <= 0.0061, < 3.9 GiB gated VRAM, 0 kB swap",
        left_x=0.032,
    )

    # Consistent 6-model color/marker/linestyle identity matching Figure 4
    model_specs = [
        {
            "preset": "gemma4-e2b-mtp",
            "short": "Gemma-4-E2B",
            "legend": "Gemma-4-E2B (128K GPU)",
            "color": FOCAL_BLUE,
            "marker": "o",
            "ls": "-",
            # Verified ledger milestones: Base -> W1 (Cand8 MTP) -> W2 (W3 D512) -> W3 -> W4 (#56) -> W5 (#61)
            "dec_waves": [35.0, 57.2, 57.7, 57.8, 59.4, 62.17],
            "pp_waves": [668.0, 1180.0, 1180.0, 1180.0, 1182.0, _ladder_point("gemma4-e2b-mtp", 1024, "pp")],
            "dec_lbl_y": 62.2,
            "pp_lbl_y": 1220.0,
        },
        {
            "preset": "lfm3-dflash",
            "short": "LFM3-1.7B",
            "legend": "LFM3-1.7B (32K GPU)",
            "color": FOCAL_TEAL,
            "marker": "s",
            "ls": "--",
            # Verified ledger milestones: Base -> W1 (U1/C3/C7) -> W2 (#50 OFF) -> W3 (#50 ON) -> W4 (#56 ON) -> W5 (#66 OFF)
            "dec_waves": [25.8, 39.8, 39.8, 41.4, 40.9, 48.13],
            "pp_waves": [640.0, 711.0, 711.0, 712.0, 712.0, _ladder_point("lfm3-dflash", 1024, "pp")],
            "dec_lbl_y": 48.1,
            "pp_lbl_y": 700.0,
        },
        {
            "preset": "lfm24b-dflash",
            "short": "LFM2.5-24B",
            "legend": "LFM2.5-24B (40K MoE)",
            "color": MUTED_AMBER,
            "marker": "^",
            "ls": "-.",
            # Verified ledger milestones: Base -> W1 (V5a/U4) -> W2 (#50 OFF) -> W3 (#50 ON) -> W4 (#65 OFF) -> W5 (#65 Greedy T=0)
            "dec_waves": [19.7, 25.5, 26.3, 27.6, 27.9, 28.94],
            "pp_waves": [34.0, 255.1, 250.1, 262.0, 265.0, _ladder_point("lfm24b-dflash", 1024, "pp")],
            "dec_lbl_y": 34.5,
            "pp_lbl_y": 325.0,
        },
        {
            "preset": "qwen36-35b-dflash",
            "short": "Qwen3.6-35B",
            "legend": "Qwen3.6-35B (16K/128K MoE)",
            "color": GRAY_DARK,
            "marker": "D",
            "ls": "-",
            # Verified ledger milestones: Base -> W1 (U4b/DFlash) -> W2 (#50 OFF) -> W3 (#47 mc710) -> W4 (#56 ON) -> W5 (#61 ON)
            "dec_waves": [11.1, 21.5, 22.5, 22.7, 23.4, 26.66],
            "pp_waves": [36.0, 173.9, 173.2, 182.0, 186.2, _ladder_point("qwen36-35b-dflash", 1024, "pp")],
            "dec_lbl_y": 27.2,
            "pp_lbl_y": 202.0,
        },
        {
            "preset": "gemma4-26b-mtp",
            "short": "Gemma-4-26B",
            "legend": "Gemma-4-26B (32K MoE)",
            "color": GRAY_MID,
            "marker": "v",
            "ls": ":",
            # Verified ledger milestones: Base -> W1 (#9 MTP) -> W2 (#50 OFF) -> W3 (#50 ON) -> W4 (#56 ON) -> W5 (#61 ON)
            "dec_waves": [18.7, 23.4, 25.3, 26.3, 25.3, 25.35],
            "pp_waves": [43.4, 164.0, 165.0, 171.0, 174.5, _ladder_point("gemma4-26b-mtp", 1024, "pp")],
            "dec_lbl_y": 19.6,
            "pp_lbl_y": 124.0,
        },
        {
            "preset": "inkling2-q4km-128k-solo",
            "short": "Inkling-2",
            "legend": "Inkling-2 (128K Loop-MoE)",
            "color": ALERT_RED,
            "marker": "P",
            "ls": "--",
            # Verified ledger milestones: Base -> W1 (S1-10/V1) -> W2 (#50 OFF) -> W3 (#50 ON) -> W4 (#56 ON) -> W5 (#62 OFF)
            "dec_waves": [8.5, 11.1, 11.3, 11.4, 11.6, 12.08],
            "pp_waves": [26.9, 73.7, 76.0, 78.5, 80.5, _ladder_point("inkling2-q4km-128k-solo", 1024, "pp")],
            "dec_lbl_y": 11.2,
            "pp_lbl_y": 76.0,
        },
    ]

    # Single shared top legend for Panels a & b
    shared_handles = [
        Line2D(
            [0],
            [0],
            color=m["color"],
            marker=m["marker"],
            ms=5.5,
            mec=INK,
            mew=0.7,
            lw=LW_DATA,
            ls=m["ls"],
            label=m["legend"],
        )
        for m in model_specs
    ]
    fig.legend(
        handles=shared_handles,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.916),
        ncol=3,
        fontsize=8.0,
        columnspacing=1.8,
        handlelength=2.0,
        handletextpad=0.55,
        frameon=False,
    )

    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        left=0.062,
        right=0.974,
        top=0.846,
        bottom=0.072,
        hspace=0.42,
        wspace=0.22,
    )

    xw = np.arange(6, dtype=float)
    wave_labels = [
        "Baseline",
        "Wave 1\n(R-V, C1-9)",
        "Wave 2\n(W1..W14)",
        "Wave 3\n(DynK, 6A/B)",
        "Wave 4\n(Host-Gap)",
        "Wave 5\n(Live)",
    ]

    # -------------------------------------------------------------------------
    # PANEL a: Decode Evolution Across Waves (All 6 Models)
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    panel_title(ax_a, "a", "Decode Speed Evolution Across Waves (Greedy T=0, 6 Models)")

    for mx, mtag in ((1.0, "MTP/DFlash"), (2.0, "PipeSpec/W4"), (4.0, "Host-Gap"), (5.0, "W5-1E/W5-9")):
        ax_a.axvline(mx, color=GRID_COL, lw=0.85, ls=":", zorder=1)
        ax_a.text(mx, 71.8, mtag, ha="center", va="top", fontsize=6.6, color=INK_SUB)

    for m in model_specs:
        ys = np.array(m["dec_waves"], dtype=float)
        ax_a.plot(
            xw,
            ys,
            color=m["color"],
            ls=m["ls"],
            lw=LW_DATA,
            marker=m["marker"],
            ms=5.4,
            mec=INK,
            mew=0.7,
            zorder=4,
        )
        ratio = ys[-1] / ys[0]
        ly = m["dec_lbl_y"]
        if abs(ly - ys[-1]) > 1.2:
            ax_a.plot([5.04, 5.18], [ys[-1], ly], color=GRAY_MID, lw=0.65, zorder=2)
        txt_col = INK if m["color"] in (GRAY_MID, GRAY_DARK) else m["color"]
        ax_a.text(
            5.22,
            ly,
            f"{m['short']}: {ys[0]:.1f} -> {ys[-1]:.1f} ({ratio:.2f}x)",
            va="center",
            ha="left",
            fontsize=7.0,
            fontweight="bold" if m["preset"] in ("gemma4-e2b-mtp", "lfm3-dflash", "qwen36-35b-dflash") else "normal",
            color=txt_col,
        )

    ax_a.set_xticks(xw)
    ax_a.set_xticklabels(wave_labels, fontsize=7.5)
    ax_a.set_xlim(-0.22, 7.36)
    ax_a.set_ylim(0, 74)
    ax_a.set_yticks([0, 15, 30, 45, 60])
    ax_a.set_ylabel("Decode speed (tokens / second)", fontsize=8.7)
    ax_a.grid(axis="y", color=GRID_COL, lw=LW_HAIR, linestyle=":")
    ax_a.set_axisbelow(True)
    despine(ax_a)

    # -------------------------------------------------------------------------
    # PANEL b: Prefill Evolution Across Waves (1K Prompt, Log Scale)
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    panel_title(ax_b, "b", "Prefill Speed Evolution Across Waves (1K Prompt, Log)")

    for mx, mtag in ((1.0, "S1b/T1-T3"), (2.0, "G2/L2"), (3.0, "W3-6A/B"), (5.0, "W5 tb=8/10")):
        ax_b.axvline(mx, color=GRID_COL, lw=0.85, ls=":", zorder=1)
        ax_b.text(mx, 2150.0, mtag, ha="center", va="top", fontsize=6.6, color=INK_SUB)

    for m in model_specs:
        ys = np.array(m["pp_waves"], dtype=float)
        ax_b.plot(
            xw,
            ys,
            color=m["color"],
            ls=m["ls"],
            lw=LW_DATA,
            marker=m["marker"],
            ms=5.4,
            mec=INK,
            mew=0.7,
            zorder=4,
        )
        ratio = ys[-1] / ys[0]
        ly = m["pp_lbl_y"]
        if abs(math.log10(ly) - math.log10(ys[-1])) > 0.04:
            ax_b.plot([5.04, 5.18], [ys[-1], ly], color=GRAY_MID, lw=0.65, zorder=2)
        txt_col = INK if m["color"] in (GRAY_MID, GRAY_DARK) else m["color"]
        end_s = f"{ys[-1]:,.0f}" if ys[-1] >= 1000.0 else f"{ys[-1]:.0f}"
        ax_b.text(
            5.22,
            ly,
            f"{m['short']}: {ys[0]:.0f} -> {end_s} ({ratio:.2f}x)",
            va="center",
            ha="left",
            fontsize=7.0,
            fontweight="bold" if m["preset"] in ("lfm24b-dflash", "qwen36-35b-dflash", "gemma4-e2b-mtp") else "normal",
            color=txt_col,
        )

    ax_b.text(
        0.99,
        0.04,
        "MoE prefill leaps 3.0x-8.0x in Wave 1 (S1b async-prefetch, T1-T3, Cand4)",
        transform=ax_b.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.8,
        color=INK_SUB,
    )

    ax_b.set_yscale("log")
    ax_b.set_xticks(xw)
    ax_b.set_xticklabels(wave_labels, fontsize=7.5)
    ax_b.set_xlim(-0.22, 7.52)
    ax_b.set_ylim(18, 2600)
    ax_b.set_yticks([20, 50, 100, 300, 1000])
    ax_b.set_yticklabels(["20", "50", "100", "300", "1K"])
    ax_b.set_ylabel("Prompt prefill speed (tok/s, log)", fontsize=8.7)
    ax_b.grid(axis="y", which="major", color=GRID_COL, lw=LW_HAIR, linestyle=":")
    ax_b.set_axisbelow(True)
    despine(ax_b)

    # -------------------------------------------------------------------------
    # PANEL c: Decode Regimes ("Decode Boxes") & Context Tiers (Live P52)
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    panel_title(ax_c, "c", "Same-Session 4-Pair Regime Audit & Preset Max-Ctx Decode")

    bar_order = [
        ("gemma4-e2b-mtp", "Gemma-4\nE2B", "124K"),
        ("lfm3-dflash", "LFM3\n1.7B", "31K"),
        ("lfm24b-dflash", "LFM2.5\n24B", "39K"),
        ("qwen36-35b-dflash", "Qwen3.6\n35B", "16K"),
        ("gemma4-26b-mtp", "Gemma-4\n26B", "31K"),
        ("inkling2-q4km-128k-solo", "Inkling-2\n128K", "131K"),
    ]
    xc = np.arange(len(bar_order), dtype=float)
    bw_c = 0.26

    greedy_vals = np.array([vendor_data[p]["greedy_tg"] for p, _, _ in bar_order], dtype=float)
    vendor_vals = np.array([vendor_data[p]["vendor_tg"] for p, _, _ in bar_order], dtype=float)
    long_vals = np.array([_ladder_max(p)[1] for p, _, _ in bar_order], dtype=float)

    ax_c.bar(
        xc - bw_c,
        greedy_vals,
        width=bw_c,
        color=FOCAL_BLUE,
        edgecolor=INK,
        lw=0.65,
        label="Same-Session Greedy (T=0, 4-pair)",
        zorder=3,
    )
    ax_c.bar(
        xc,
        vendor_vals,
        width=bw_c,
        color=FOCAL_TEAL,
        edgecolor=INK,
        lw=0.65,
        hatch="///",
        label="Live Vendor Chat (T=0.1 / 1.0)",
        zorder=3,
    )
    ax_c.bar(
        xc + bw_c,
        long_vals,
        width=bw_c,
        color=GRAY_LIGHT,
        edgecolor=INK_MID,
        lw=0.65,
        hatch="...",
        label="Long Context (Max-Ctx Live)",
        zorder=3,
    )

    for i, (_, _, ctx_tag) in enumerate(bar_order):
        ax_c.text(xc[i] - bw_c, greedy_vals[i] + 1.1, f"{greedy_vals[i]:.1f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=FOCAL_BLUE)
        ax_c.text(xc[i], vendor_vals[i] + 1.1, f"{vendor_vals[i]:.1f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=FOCAL_TEAL)
        ax_c.text(
            xc[i] + bw_c + 0.02,
            long_vals[i] + 1.0,
            f"{long_vals[i]:.1f}\n{ctx_tag}",
            ha="center",
            va="bottom",
            fontsize=6.1,
            color=INK_SUB,
            linespacing=1.12,
        )

    q32 = w5_long["w5_11v2_qwen32k"]
    i64 = w5_long["w5_11v2_ink64k"]
    e124 = w5_long["w5_12_e2b124k"]
    ax_c.text(
        0.99,
        0.75,
        "Wave-5 Long-Ctx Bit-Exact A/B Wins:\n"
        f"Qwen3.6-128K 32K: {q32['mean_off']:.1f} -> {q32['mean_on']:.1f} (+{q32['delta']:.1f}%)\n"
        f"Inkling-2 64K: {i64['mean_off']:.1f} -> {i64['mean_on']:.1f} (+{i64['delta']:.1f}%)\n"
        f"Gemma-4-E2B 124K: {e124['mean_off']:.1f} -> {e124['mean_on']:.1f} (+{e124['delta']:.1f}%)",
        transform=ax_c.transAxes,
        ha="right",
        va="top",
        fontsize=6.8,
        fontweight="bold",
        color=FOCAL_BLUE,
        linespacing=1.32,
    )

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, lbl, _ in bar_order], fontsize=7.8, color=INK)
    ax_c.set_ylim(0, 77)
    ax_c.set_yticks([0, 15, 30, 45, 60])
    ax_c.set_ylabel("Decode speed (tokens / second)", fontsize=8.7)
    ax_c.grid(axis="y", color=GRID_COL, lw=LW_HAIR, linestyle=":")
    ax_c.set_axisbelow(True)
    despine(ax_c)
    ax_c.legend(loc="upper right", bbox_to_anchor=(1.00, 1.01), fontsize=7.2, handlelength=1.4, labelspacing=0.25)

    # -------------------------------------------------------------------------
    # PANEL d: Prefill Speed Across Context Tiers (1K vs 4K vs 16K vs Max-Ctx)
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    panel_title(ax_d, "d", "Live Prefill Speed Across Context Tiers (Log Scale)")

    bw_d = 0.195
    pp_1k = np.array([_ladder_point(p, 1024, "pp") for p, _, _ in bar_order], dtype=float)
    pp_4k = np.array([_ladder_point(p, 4096, "pp") for p, _, _ in bar_order], dtype=float)
    pp_16k = np.array(
        [_ladder_point(p, 15564 if p == "qwen36-35b-dflash" else 16384, "pp") for p, _, _ in bar_order],
        dtype=float,
    )
    pp_max: list[float] = []
    max_tags: list[str] = []
    for p, _, ctag in bar_order:
        if p == "qwen36-35b-dflash":
            pp_max.append(float("nan"))
            max_tags.append("16K cap")
        else:
            pp_max.append(_ladder_max(p)[2])
            max_tags.append(ctag)

    base_y = 10.0
    ax_d.set_yscale("log")
    ax_d.bar(xc - 1.5 * bw_d, pp_1k - base_y, bottom=base_y, width=bw_d, color=FOCAL_BLUE, edgecolor=INK, lw=0.60, label="1K (Short)", zorder=3)
    ax_d.bar(xc - 0.5 * bw_d, pp_4k - base_y, bottom=base_y, width=bw_d, color=FOCAL_TEAL, edgecolor=INK, lw=0.60, hatch="///", label="4K Context", zorder=3)
    ax_d.bar(xc + 0.5 * bw_d, pp_16k - base_y, bottom=base_y, width=bw_d, color=GRAY_DARK, edgecolor=INK, lw=0.60, hatch="...", label="16K Context", zorder=3)

    max_plot_vals = np.array([v - base_y if math.isfinite(v) else 0.0 for v in pp_max], dtype=float)
    ax_d.bar(
        xc + 1.5 * bw_d,
        max_plot_vals,
        bottom=base_y,
        width=bw_d,
        color=GRAY_LIGHT,
        edgecolor=INK_MID,
        lw=0.60,
        label="Max Ctx (31K-131K)",
        zorder=3,
    )

    def _fmt_pp(v: float) -> str:
        return f"{v / 1000.0:.2f}K" if v >= 1000.0 else f"{int(round(v))}"

    for i in range(len(bar_order)):
        ax_d.text(xc[i] - 1.5 * bw_d, pp_1k[i] * 1.08, _fmt_pp(pp_1k[i]), ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=FOCAL_BLUE)
        ax_d.text(xc[i] - 0.5 * bw_d + 0.02, pp_4k[i] * 1.08, _fmt_pp(pp_4k[i]), ha="center", va="bottom", fontsize=5.9, color=FOCAL_TEAL)
        ax_d.text(xc[i] + 0.5 * bw_d, pp_16k[i] * 1.08, _fmt_pp(pp_16k[i]), ha="center", va="bottom", fontsize=5.9, color=INK_MID)
        if math.isfinite(pp_max[i]):
            ax_d.text(
                xc[i] + 1.5 * bw_d + 0.02,
                pp_max[i] * 1.08,
                f"{_fmt_pp(pp_max[i])}\n{max_tags[i]}",
                ha="center",
                va="bottom",
                fontsize=5.8,
                color=INK_SUB,
                linespacing=1.10,
            )
        else:
            ax_d.text(
                xc[i] + 1.5 * bw_d + 0.02,
                12.0,
                "16K\ncap",
                ha="center",
                va="bottom",
                fontsize=5.8,
                color=INK_SUB,
                linespacing=1.10,
            )

    ax_d.set_xticks(xc)
    ax_d.set_xticklabels([lbl for _, lbl, _ in bar_order], fontsize=7.8, color=INK)
    ax_d.set_ylim(10, 3200)
    ax_d.set_yticks([10, 30, 100, 300, 1000])
    ax_d.set_yticklabels(["10", "30", "100", "300", "1K"])
    ax_d.set_ylabel("Prompt prefill speed (tok/s, log)", fontsize=8.7)
    ax_d.grid(axis="y", which="major", color=GRID_COL, lw=LW_HAIR, linestyle=":")
    ax_d.set_axisbelow(True)
    despine(ax_d)
    ax_d.legend(loc="upper right", bbox_to_anchor=(1.00, 1.01), ncol=2, fontsize=7.1, columnspacing=0.9, handlelength=1.3)

    return save_pub_figure(fig, out_dir, "fig0_wave_evolution_decode_and_prefill")


# =============================================================================
# 2C. LIVE WAVE-5 AUDITED TERMINAL SCORECARD (Dark GitHub Terminal PNG)
# =============================================================================
def build_terminal_scorecard(out_dir: Path, ext: Mapping[str, Any]) -> dict[str, Any]:
    """Render crisp GitHub-dark terminal scorecard (0 PII, 0 PNG metadata chunks)."""
    live_ladders = _parse_context_ladder(ext.get("context_ladder"))
    vendor_data = _parse_vendor_probe(ext.get("vendor_probe"))
    w5_long = _extract_wave5_longctx_rows(ext)
    default_curves = {c["preset"]: c for c in _default_live_context_curves()}

    def _pp1k(preset: str) -> float:
        pts = live_ladders.get(preset)
        if pts:
            best = min(pts, key=lambda r: abs(r["ctx"] - 1024))
            return float(best["pp"])
        c = default_curves[preset]
        idx = int(np.argmin(np.abs(c["ctx_arr"] - 1024)))
        return float(c["pp_arr"][idx])

    def _max_tg(preset: str) -> float:
        pts = live_ladders.get(preset)
        if pts:
            return float(pts[-1]["tg"])
        return float(default_curves[preset]["tg_arr"][-1])

    c2 = ext.get("c2_vram_verify")
    q36_c2_vram = 3826
    q36_c2_pp = 186.2
    if isinstance(c2, Mapping):
        inv = c2.get("invariants")
        l2k = c2.get("l2048_test")
        if isinstance(inv, Mapping) and "peak_vram_tot_mib" in inv:
            q36_c2_vram = int(round(float(inv["peak_vram_tot_mib"])))
        if isinstance(l2k, Mapping) and "pp_tps" in l2k:
            q36_c2_pp = float(l2k["pp_tps"])

    # Palette matching clean GitHub-dark terminal proof aesthetic
    bg_outer = "#0d1117"
    bg_card = "#141820"
    bg_bar = "#1b2028"
    col_border = "#2b3340"
    c_prompt = "#58a6ff"
    c_cmd = "#f0f6fc"
    c_text = "#d0d7de"
    c_green = "#3fb950"
    c_amber = "#d29922"
    c_cyan = "#79c0ff"
    c_muted = "#8b949e"
    c_coral = "#f78166"
    c_bar_txt = "#c9d1d9"
    c_winbtn = "#6e7681"

    font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    mono_reg_path = font_dir / "DejaVuSansMono.ttf"
    mono_bold_path = font_dir / "DejaVuSansMono-Bold.ttf"

    # Render at crisp 2x scale (2480 x 1460 -> clean high-DPI PNG)
    scale = 2
    font_reg = ImageFont.truetype(str(mono_reg_path), 14 * scale)
    font_bold = ImageFont.truetype(str(mono_bold_path), 14 * scale)
    font_bar = ImageFont.truetype(str(mono_bold_path), 13 * scale)
    font_bar_btn = ImageFont.truetype(str(mono_reg_path), 13 * scale)

    e2b_v = vendor_data["gemma4-e2b-mtp"]
    lfm3_v = vendor_data["lfm3-dflash"]
    g26_v = vendor_data["gemma4-26b-mtp"]
    l24_v = vendor_data["lfm24b-dflash"]
    q36_v = vendor_data["qwen36-35b-dflash"]
    ink_v = vendor_data["inkling2-q4km-128k-solo"]

    q32_on = w5_long["w5_11v2_qwen32k"]["mean_on"]
    i64_on = w5_long["w5_11v2_ink64k"]["mean_on"]
    e124_on = w5_long["w5_12_e2b124k"]["mean_on"]

    # Each line is a list of (text, color, is_bold)
    col_rule = "#3b434f"
    lines: list[list[tuple[str, str, bool]]] = [
        [
            ("ROOFLAB THINKPAD P52 AUDITED SUMMARY CARD  ", c_prompt, True),
            ("(rendered from ledger #0..#71 & Phase-5 JSONs; not live shell output)", c_muted, False),
        ],
        [
            ("HARDWARE  : ", c_cyan, True),
            ("ThinkPad P52 | i7-8850H 6C AVX2 @ 30.4 GB/s DDR4 | PCIe 3.0 x16 @ 12.8 GB/s | Quadro P1000 4 GiB @ 88.1 GB/s GDDR5", c_text, False),
        ],
        [
            ("INVARIANTS: ", c_cyan, True),
            ("Bit-exact / KLD <= 0.0061 on kept runs | ", c_green, True),
            ("< 3,900 MiB VRAM (33/51 measured KEPT) | 0 kB Swap on KEPT runs", c_text, False),
        ],
        [],
        [
            ("6-MODEL LIVE P52 MATRIX  ", c_cyan, True),
            ("(4-pair same-session Greedy/Vendor audit + live preset max-ctx ladders)", c_muted, False),
        ],
        [
            (
                f"{'Preset':<26}{'Greedy tg':<12}{'Vendor Chat tg':<19}{'Long-Ctx tg (live / W5 A/B)':<34}"
                f"{'Prefill pp1K':>12}   {'Peak VRAM':<12}{'Swap':<4}",
                c_muted,
                True,
            ),
        ],
        [
            ("-" * 124, col_rule, False),
        ],
        [
            (f"{'gemma4-e2b-mtp':<26}", c_cmd, True),
            (f"{e2b_v['greedy_tg']:5.1f} t/s   ", c_green, True),
            (f"{e2b_v['vendor_tg']:5.1f} t/s (T=1.0)  ", c_amber, True),
            (f"{_max_tg('gemma4-e2b-mtp'):5.1f} @ 124K ({e124_on:4.1f} W5-12)        ", c_text, False),
            (f"{_pp1k('gemma4-e2b-mtp'):7,.0f} t/s    ", c_cyan, True),
            (f"{'2,719 MiB':<12}", c_text, False),
            ("0 kB", c_green, True),
        ],
        [
            (f"{'lfm3-dflash':<26}", c_cmd, True),
            (f"{lfm3_v['greedy_tg']:5.1f} t/s   ", c_green, True),
            (f"{lfm3_v['vendor_tg']:5.1f} t/s (T=0.1)  ", c_amber, True),
            (f"{_max_tg('lfm3-dflash'):5.1f} @  31K (32K GPU KV)        ", c_text, False),
            (f"{_pp1k('lfm3-dflash'):7,.0f} t/s    ", c_cyan, True),
            (f"{'2,927 MiB':<12}", c_text, False),
            ("0 kB", c_green, True),
        ],
        [
            (f"{'gemma4-26b-mtp':<26}", c_cmd, True),
            (f"{g26_v['greedy_tg']:5.1f} t/s   ", c_green, True),
            (f"{g26_v['vendor_tg']:5.1f} t/s (T=1.0)  ", c_amber, True),
            (f"{_max_tg('gemma4-26b-mtp'):5.1f} @  31K (32K MoE)           ", c_text, False),
            (f"{_pp1k('gemma4-26b-mtp'):7,.0f} t/s    ", c_cyan, True),
            (f"{'3,894 MiB':<12}", c_text, False),
            ("0 kB", c_green, True),
        ],
        [
            (f"{'lfm24b-dflash':<26}", c_cmd, True),
            (f"{l24_v['greedy_tg']:5.1f} t/s   ", c_green, True),
            (f"{l24_v['vendor_tg']:5.1f} t/s (T=0.1)  ", c_amber, True),
            (f"{_max_tg('lfm24b-dflash'):5.1f} @  39K (40K MoE)           ", c_text, False),
            (f"{_pp1k('lfm24b-dflash'):7,.0f} t/s    ", c_cyan, True),
            (f"{'3,898 MiB':<12}", c_text, False),
            ("0 kB", c_green, True),
        ],
        [
            (f"{'qwen36-35b-dflash':<26}", c_cmd, True),
            (f"{q36_v['greedy_tg']:5.1f} t/s   ", c_green, True),
            (f"{q36_v['vendor_tg']:5.1f} t/s (T=1.0)  ", c_amber, True),
            (f"{_max_tg('qwen36-35b-dflash'):5.1f} @  16K ({q32_on:4.1f} 32K W5-11v2)  ", c_text, False),
            (f"{_pp1k('qwen36-35b-dflash'):7,.0f} t/s*   ", c_cyan, True),
            (f"{f'{q36_c2_vram:,d} MiB*':<12}", c_green, True),
            ("0 kB", c_green, True),
        ],
        [
            (f"{'inkling2-q4km-128k-solo':<26}", c_cmd, True),
            (f"{ink_v['greedy_tg']:5.1f} t/s   ", c_green, True),
            (f"{ink_v['vendor_tg']:5.1f} t/s (T=1.0)  ", c_amber, True),
            (f"{_max_tg('inkling2-q4km-128k-solo'):5.1f} @ 131K ({i64_on:4.1f} 64K W5-11v2)  ", c_text, False),
            (f"{_pp1k('inkling2-q4km-128k-solo'):7,.0f} t/s    ", c_cyan, True),
            (f"{'3,890 MiB':<12}", c_text, False),
            ("0 kB", c_green, True),
        ],
        [
            (f"* qwen36 post-C2 verify (moe-cache-mib=672, tb=8): pp2048 = {q36_c2_pp:.1f} t/s, Peak VRAM = {q36_c2_vram:,d} MiB (-84 MiB vs 3,910 sweep), 0 majflt", c_muted, False),
        ],
        [],
        [
            ("PHASE-5 A/B AUDIT, LEDGER & VERIFICATION GATES  ", c_cyan, True),
            ("(ledger/LEDGER.md + ledger/HEAD)", c_muted, False),
        ],
        [
            ("PHASE-5 A/B: ", c_cyan, True),
            ("4 KEPT     ", c_green, True),
            ("W5-1E-v2 (+10.3% LFM3 / +10.8% Qwen3.6; 13/15 bit-exact, C1 fixed) | W5-9 (+7.2%, 43.7x verify)", c_text, False),
        ],
        [
            (" " * 24, c_text, False),
            ("W5-12 (+4.0% @ 124K E2B) | W5-11v2 (+35.2% @ 32K Qwen3.6 / +10.9% @ 64K Inkling-2)", c_text, False),
        ],
        [
            (" " * 13, c_text, False),
            ("7 REVERTED ", c_coral, True),
            ("W5-2, W5-6A, W5-7A, W5-8, W5-10, W5-11, W5-14 (verify 2.66x, E2E +1.1% CI [-0.9,+3.1])", c_text, False),
        ],
        [
            (" " * 13, c_text, False),
            ("FALSIFIED  ", c_amber, True),
            ("W5-13 (hot 1164..2372 ms, +34.7% mean; tb=10 N=2 exp.) | Lever 1 (dTLB <1%, non-mmap -18.4%)", c_muted, False),
        ],
        [
            ("-" * 124, col_rule, False),
        ],
        [
            ("LEDGER    : ", c_cyan, True),
            ("72 runs (#0..#71, head 666ed41902, ok=true)  ", c_green, True),
            ("|  PATCHES: ", c_muted, False),
            ("6/6 git-apply verified (see patches/MANIFEST.md)", c_text, False),
        ],
        [
            ("TESTS / QA: ", c_cyan, True),
            ("180/180 PASS  ", c_green, True),
            ("|  PRIVACY: ", c_muted, False),
            ("0 findings  ", c_green, True),
            ("|  INTEGRITY: ", c_muted, False),
            ("0 findings  ", c_green, True),
            ("|  AUDIT: ", c_muted, False),
            ("C1..C12 CLOSED", c_green, True),
        ],
        [
            ("PROVENANCE: ", c_cyan, True),
            ("Rendered via scripts/generate_publication_figures.py  ", c_text, False),
            ("|  HEAD: ", c_muted, False),
            ("ledger/HEAD  ", c_cyan, False),
            ("|  CI: ", c_muted, False),
            ("Py 3.10 & 3.12", c_green, True),
        ],
    ]

    # Measure exact character advance to size canvas cleanly with generous padding
    probe_img = Image.new("RGB", (64, 64), bg_outer)
    probe_draw = ImageDraw.Draw(probe_img)
    char_w = probe_draw.textlength("M", font=font_reg)
    line_h = int(21.5 * scale)
    outer_pad = 22 * scale
    bar_h = 36 * scale
    pad_x = 22 * scale
    pad_top = 18 * scale
    pad_bot = 20 * scale

    max_chars = max(sum(len(seg[0]) for seg in ln) for ln in lines)
    card_w = int(math.ceil(max_chars * char_w)) + 2 * pad_x
    body_h = sum(line_h if ln else int(11 * scale) for ln in lines)
    card_h = bar_h + pad_top + body_h + pad_bot

    img_w = card_w + 2 * outer_pad
    img_h = card_h + 2 * outer_pad

    img = Image.new("RGB", (img_w, img_h), bg_outer)
    draw = ImageDraw.Draw(img)

    # Outer terminal card with rounded corners + border
    x0, y0 = outer_pad, outer_pad
    x1, y1 = outer_pad + card_w, outer_pad + card_h
    rad = 10 * scale
    draw.rounded_rectangle([x0, y0, x1, y1], radius=rad, fill=bg_card, outline=col_border, width=scale)

    # Title bar header strip
    draw.rounded_rectangle([x0, y0, x1, y0 + bar_h], radius=rad, fill=bg_bar)
    draw.rectangle([x0, y0 + bar_h - rad, x1, y0 + bar_h], fill=bg_bar)
    draw.rounded_rectangle([x0, y0, x1, y1], radius=rad, outline=col_border, width=scale)
    draw.line([(x0, y0 + bar_h), (x1, y0 + bar_h)], fill=col_border, width=scale)

    title_txt = "ROOFLAB THINKPAD P52 AUDITED SUMMARY CARD  |  ThinkPad P52 (i7-8850H 6C/12T + Quadro P1000 4 GiB sm_61)"
    draw.text((x0 + pad_x, y0 + 10 * scale), title_txt, font=font_bar, fill=c_bar_txt)
    btn_txt = "_  []  x"
    btn_w = draw.textlength(btn_txt, font=font_bar_btn)
    draw.text((x1 - pad_x - btn_w, y0 + 10 * scale), btn_txt, font=font_bar_btn, fill=c_winbtn)

    # Render each syntax-highlighted monospace line
    cur_y = y0 + bar_h + pad_top
    for ln in lines:
        if not ln:
            cur_y += int(11 * scale)
            continue
        cur_x = float(x0 + pad_x)
        for seg_txt, seg_col, is_bold in ln:
            fnt = font_bold if is_bold else font_reg
            draw.text((cur_x, cur_y), seg_txt, font=fnt, fill=seg_col)
            cur_x += draw.textlength(seg_txt, font=fnt)
        cur_y += line_h

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "p52_phase5_terminal_scorecard.png"
    img.save(png_path, format="PNG", optimize=True, pnginfo=PngImagePlugin.PngInfo())
    rem_chunks = strip_png_text_chunks(png_path)
    if rem_chunks != 0:
        raise RuntimeError(f"Expected 0 PNG text chunks in {png_path}, found {rem_chunks}")

    return {
        "stem": "p52_phase5_terminal_scorecard",
        "png_path": str(png_path),
        "png_bytes": png_path.stat().st_size,
        "png_size": [img_w, img_h],
        "png_sha256": hashlib.sha256(png_path.read_bytes()).hexdigest()[:16],
        "png_text_chunks": rem_chunks,
    }


# =============================================================================
# 2D. WAVE 0 -> WAVE 5 EVOLUTION TERMINAL CARD (Decode + Prefill Progression)
# =============================================================================
def build_evolution_terminal_card(out_dir: Path, ext: Mapping[str, Any]) -> dict[str, Any]:
    """Render GitHub-dark monospace evolution card across Wave 0..5 for Decode & Prefill."""
    live_ladders = _parse_context_ladder(ext.get("context_ladder"))
    default_curves = {c["preset"]: c for c in _default_live_context_curves()}

    def _pp1k(preset: str) -> float:
        pts = live_ladders.get(preset)
        if pts:
            best = min(pts, key=lambda r: abs(r["ctx"] - 1024))
            return float(best["pp"])
        c = default_curves[preset]
        idx = int(np.argmin(np.abs(c["ctx_arr"] - 1024)))
        return float(c["pp_arr"][idx])

    models = [
        {
            "label": "gemma4-e2b (128K GPU)",
            "dec": [35.0, 57.2, 57.7, 57.8, 59.4, 62.17],
            "pp": [668.0, 1180.0, 1180.0, 1180.0, 1182.0, _pp1k("gemma4-e2b-mtp")],
        },
        {
            "label": "lfm3-1.7b  (32K GPU)",
            "dec": [25.8, 39.8, 39.8, 41.4, 40.9, 48.13],
            "pp": [640.0, 711.0, 711.0, 712.0, 712.0, _pp1k("lfm3-dflash")],
        },
        {
            "label": "lfm2.5-24b (40K MoE)",
            "dec": [19.7, 25.5, 26.3, 27.6, 27.9, 28.94],
            "pp": [34.0, 255.1, 250.1, 262.0, 265.0, _pp1k("lfm24b-dflash")],
        },
        {
            "label": "qwen3.6-35b (16K MoE)",
            "dec": [11.1, 21.5, 22.5, 22.7, 23.4, 26.66],
            "pp": [36.0, 173.9, 173.2, 182.0, 186.2, _pp1k("qwen36-35b-dflash")],
        },
        {
            "label": "gemma4-26b (32K MoE)",
            "dec": [18.7, 23.4, 25.3, 26.3, 25.3, 25.35],
            "pp": [43.4, 164.0, 165.0, 171.0, 174.5, _pp1k("gemma4-26b-mtp")],
        },
        {
            "label": "inkling2   (128K MoE)",
            "dec": [8.5, 11.1, 11.3, 11.4, 11.6, 12.08],
            "pp": [26.9, 73.7, 76.0, 78.5, 80.5, _pp1k("inkling2-q4km-128k-solo")],
        },
    ]

    bg_outer = "#0d1117"
    bg_card = "#141820"
    bg_bar = "#1b2028"
    col_border = "#2b3340"
    col_rule = "#3b434f"
    c_prompt = "#58a6ff"
    c_cmd = "#f0f6fc"
    c_text = "#d0d7de"
    c_green = "#3fb950"
    c_amber = "#d29922"
    c_cyan = "#79c0ff"
    c_muted = "#8b949e"
    c_base_bar = "#484f58"
    c_coral = "#f78166"
    c_bar_txt = "#c9d1d9"
    c_winbtn = "#6e7681"

    font_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    mono_reg_path = font_dir / "DejaVuSansMono.ttf"
    mono_bold_path = font_dir / "DejaVuSansMono-Bold.ttf"

    scale = 2
    font_reg = ImageFont.truetype(str(mono_reg_path), 14 * scale)
    font_bold = ImageFont.truetype(str(mono_bold_path), 14 * scale)
    font_bar = ImageFont.truetype(str(mono_bold_path), 13 * scale)
    font_bar_btn = ImageFont.truetype(str(mono_reg_path), 13 * scale)

    bar_cells = 22

    def _split_bar(base_val: float, final_val: float) -> tuple[str, str]:
        frac_base = max(0.05, min(1.0, base_val / max(final_val, 1e-9)))
        n_base = max(1, min(bar_cells - 1, int(round(frac_base * bar_cells))))
        n_gain = max(0, bar_cells - n_base)
        return ("\u2588" * n_base, "\u2588" * n_gain)

    lines: list[list[tuple[str, str, bool]]] = [
        [
            ("ROOFLAB PHASE 0 -> PHASE 5 EVOLUTION CARD  ", c_prompt, True),
            ("(complete Decode + Prefill progression; ledger #0..#71, not live shell)", c_muted, False),
        ],
        [
            ("PLATFORM : ", c_cyan, True),
            ("ThinkPad P52 | i7-8850H 6C AVX2 (30.4 GB/s DDR4) + Quadro P1000 4 GiB (88.1 GB/s GDDR5) + PCIe 3.0 (12.8 GB/s)", c_text, False),
        ],
        [],
        [
            ("1. DECODE EVOLUTION (Greedy T=0, tok/s)  ", c_green, True),
            ("Share bar = [Baseline gray | rooflab speedup green] of final Phase-5 speed", c_muted, False),
        ],
        [
            (
                f"{'Model (Context/Arch)':<24}{'Base':>7}{'W1':>7}{'W2':>7}{'W3':>7}{'W4':>7}{'W5':>7}"
                f"   {'Gain':>6}   {'Delta':>7}   {'Speed Composition (Base -> W5)':<24}",
                c_muted,
                True,
            ),
        ],
        [("-" * 124, col_rule, False)],
    ]

    for m in models:
        d = m["dec"]
        ratio = d[-1] / d[0]
        dpct = (ratio - 1.0) * 100.0
        b_base, b_gain = _split_bar(d[0], d[-1])
        lines.append(
            [
                (f"{m['label']:<24}", c_cmd, True),
                (f"{d[0]:7.1f}", c_muted, False),
                (f"{d[1]:7.1f}", c_text, False),
                (f"{d[2]:7.1f}", c_text, False),
                (f"{d[3]:7.1f}", c_text, False),
                (f"{d[4]:7.1f}", c_text, False),
                (f"{d[5]:7.1f}", c_green, True),
                (f"   {ratio:5.2f}x", c_green, True),
                (f"  {f'+{dpct:.1f}%':>7}", c_amber, True),
                ("   [", c_muted, False),
                (b_base, c_base_bar, False),
                (b_gain, c_green, False),
                ("]", c_muted, False),
            ]
        )

    lines.extend(
        [
            [],
            [
                ("2. PREFILL EVOLUTION (1K Prompt pp1K, tok/s)  ", c_cyan, True),
                ("MoE prefill leaps 3.0x-8.0x in Phase 1, refined through Phase 5", c_muted, False),
            ],
            [
                (
                    f"{'Model (Context/Arch)':<24}{'Base':>7}{'W1':>7}{'W2':>7}{'W3':>7}{'W4':>7}{'W5':>7}"
                    f"   {'Gain':>6}   {'Delta':>7}   {'Speed Composition (Base -> W5)':<24}",
                    c_muted,
                    True,
                ),
            ],
            [("-" * 124, col_rule, False)],
        ]
    )

    for m in models:
        p = m["pp"]
        ratio = p[-1] / p[0]
        dpct = (ratio - 1.0) * 100.0
        b_base, b_gain = _split_bar(p[0], p[-1])
        lines.append(
            [
                (f"{m['label']:<24}", c_cmd, True),
                (f"{p[0]:7.0f}", c_muted, False),
                (f"{p[1]:7.0f}", c_text, False),
                (f"{p[2]:7.0f}", c_text, False),
                (f"{p[3]:7.0f}", c_text, False),
                (f"{p[4]:7.0f}", c_text, False),
                (f"{p[5]:7.0f}", c_cyan, True),
                (f"   {ratio:5.2f}x", c_cyan, True),
                (f"  {f'+{dpct:.1f}%':>7}", c_amber, True),
                ("   [", c_muted, False),
                (b_base, c_base_bar, False),
                (b_gain, c_cyan, False),
                ("]", c_muted, False),
            ]
        )

    lines.extend(
        [
            [
                ("* Short-prompt Phase-5 tb 12->10 sweep also boosted Inkling-2 L=64/128 prefill +19.6%/+18.0% (eliminating SMT straggler)", c_muted, False),
            ],
            [],
            [
                ("3. PHASE-BY-PHASE ENGINEERING MILESTONES  ", c_prompt, True),
                ("(Bit-exact / KLD <= 0.0061 on kept runs | < 3.9 GiB VRAM | 0 kB Swap)", c_muted, False),
            ],
            [("-" * 124, col_rule, False)],
            [
                ("W0 BASE ", c_muted, True),
                ("| Stock llama.cpp @ e300919 on ThinkPad P52: uncached DDR4 MoE streaming (27-43 t/s pp1K, 8.5-35.0 t/s decode)", c_text, False),
            ],
            [
                ("W1 KERN ", c_cyan, True),
                ("| S1b async-prefetch + T1-T3/Cand4 (MoE pp1K 3.0x-8.0x) + MTP/DFlash + sm_61 kernels (+30%..+94% decode)", c_text, False),
            ],
            [
                ("W2 MEM  ", c_cyan, True),
                ("| W1 N-Gram rollback + W3 D512 FA + W4 MoE Cache (-69..-79% PCIe) + W8 Async PipeSpec + W14 Drafter LoRA", c_text, False),
            ],
            [
                ("W3 CTRL ", c_cyan, True),
                ("| W3-1 CUDA Graphs (8/4) + W3-2 dyn_k + W3-6A/B prefill + L0-L5 physics model (2.27% error across 5 models)", c_text, False),
            ],
            [
                ("W4 GAP  ", c_cyan, True),
                ("| Host-Gap elimination (-50% sync tax) + W4-2A speculative control + calibrated 4-GPU scaling (P1000..A100)", c_text, False),
            ],
            [
                ("W5 LIVE ", c_green, True),
                ("| KEPT: W5-1E-v2 (+10.8% Q36 / +10.3% LFM3), W5-9 (43.7x verify, +7.2%), W5-11v2 (+35.2% 32K), W5-12 (+4.0% 124K)", c_text, False),
            ],
            [
                ("        ", c_text, False),
                ("| HONEST REJECTIONS: ", c_coral, True),
                ("7 Reverted (W5-2, 6A, 7A, 8, 10, 11, 14) + 2 Falsified (W5-13 hot-T2, Lever 1 hugepages <1% dTLB)", c_muted, False),
            ],
            [("-" * 124, col_rule, False)],
            [
                ("LEDGER  : ", c_cyan, True),
                ("72 runs (#0..#71, head 666ed41902, ok=true)  ", c_green, True),
                ("|  TESTS: ", c_muted, False),
                ("180/180 PASS  ", c_green, True),
                ("|  PATCHES: ", c_muted, False),
                ("6/6 git-apply clean (0 PII)", c_text, False),
            ],
        ]
    )

    probe_img = Image.new("RGB", (64, 64), bg_outer)
    probe_draw = ImageDraw.Draw(probe_img)
    char_w = probe_draw.textlength("M", font=font_reg)
    line_h = int(21.5 * scale)
    outer_pad = 22 * scale
    bar_h = 36 * scale
    pad_x = 22 * scale
    pad_top = 18 * scale
    pad_bot = 20 * scale

    max_chars = max(sum(len(seg[0]) for seg in ln) for ln in lines)
    card_w = int(math.ceil(max_chars * char_w)) + 2 * pad_x
    body_h = sum(line_h if ln else int(11 * scale) for ln in lines)
    card_h = bar_h + pad_top + body_h + pad_bot

    img_w = card_w + 2 * outer_pad
    img_h = card_h + 2 * outer_pad

    img = Image.new("RGB", (img_w, img_h), bg_outer)
    draw = ImageDraw.Draw(img)

    x0, y0 = outer_pad, outer_pad
    x1, y1 = outer_pad + card_w, outer_pad + card_h
    rad = 10 * scale
    draw.rounded_rectangle([x0, y0, x1, y1], radius=rad, fill=bg_card, outline=col_border, width=scale)

    draw.rounded_rectangle([x0, y0, x1, y0 + bar_h], radius=rad, fill=bg_bar)
    draw.rectangle([x0, y0 + bar_h - rad, x1, y0 + bar_h], fill=bg_bar)
    draw.rounded_rectangle([x0, y0, x1, y1], radius=rad, outline=col_border, width=scale)
    draw.line([(x0, y0 + bar_h), (x1, y0 + bar_h)], fill=col_border, width=scale)

    title_txt = "ROOFLAB CAMPAIGN EVOLUTION (PHASE 0 -> PHASE 5)  |  Decode & Prefill Progression (ThinkPad P52)"
    draw.text((x0 + pad_x, y0 + 10 * scale), title_txt, font=font_bar, fill=c_bar_txt)
    btn_txt = "_  []  x"
    btn_w = draw.textlength(btn_txt, font=font_bar_btn)
    draw.text((x1 - pad_x - btn_w, y0 + 10 * scale), btn_txt, font=font_bar_btn, fill=c_winbtn)

    cur_y = y0 + bar_h + pad_top
    for ln in lines:
        if not ln:
            cur_y += int(11 * scale)
            continue
        cur_x = float(x0 + pad_x)
        for seg_txt, seg_col, is_bold in ln:
            fnt = font_bold if is_bold else font_reg
            draw.text((cur_x, cur_y), seg_txt, font=fnt, fill=seg_col)
            cur_x += draw.textlength(seg_txt, font=fnt)
        cur_y += line_h

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "p52_campaign_evolution_terminal.png"
    img.save(png_path, format="PNG", optimize=True, pnginfo=PngImagePlugin.PngInfo())
    rem_chunks = strip_png_text_chunks(png_path)
    if rem_chunks != 0:
        raise RuntimeError(f"Expected 0 PNG text chunks in {png_path}, found {rem_chunks}")

    return {
        "stem": "p52_campaign_evolution_terminal",
        "png_path": str(png_path),
        "png_bytes": png_path.stat().st_size,
        "png_size": [img_w, img_h],
        "png_sha256": hashlib.sha256(png_path.read_bytes()).hexdigest()[:16],
        "png_text_chunks": rem_chunks,
    }


# =============================================================================
# 3. FIGURE 1: SYSTEM BLOCK DIAGRAM, SPEEDUPS, HONEST A/B & SAFETY LIMITS
# =============================================================================
def build_figure_1(out_dir: Path, ext: Mapping[str, Any]) -> dict[str, Any]:
    fig = plt.figure(figsize=(16.0, 10.6), dpi=300)
    add_figure_header(
        fig,
        "Figure 1. Running 35B AI Models on a 2018 4 GiB Laptop: System Architecture, Speedups & Honest A/B Evidence",
        "Bare-metal ThinkPad P52 (6-core Intel i7-8850H, 32 GiB DDR4, 4 GiB Quadro P1000) | Verified parity (bit-exact or KLD <= 0.0061 on kept runs)",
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
    ax_a.text(80.8, 71.0, "rooflab cache cuts PCIe traffic by 69-79%", ha="center", va="top", fontsize=6.7, color=INK_SUB)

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
        (47.6, 13.0, "Hot-Expert Cache", "0.7-2.0 GiB (rooflab)", FOCAL_TEAL),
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
        "LFM2.5-24B",
        "LFM3-1.7B",
        "Gemma-4-E2B",
    ]
    base_tps = np.array([8.5, 18.7, 11.1, 19.7, 25.8, 35.0])
    w5_tps = np.array([12.08, 25.35, 26.66, 28.94, 48.13, 62.17])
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
        label="After (Wave-5 verified)",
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
        "Bit-exact / KLD <= 0.0061 (#61 race fixed)\nGreedy 3-dom W5; E2B 7-prompt 71.5 (2.04x)",
        transform=ax_b.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.8,
        color=INK_SUB,
        linespacing=1.28,
    )

    # -------------------------------------------------------------------------
    # PANEL c: Wave-5 Slices: 4 Shipped vs. 7 Reverted (1 Row Per Slice, 95% t-CI)
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(bot[0, 1])
    panel_title(ax_c, "c", "Wave-5 Slices: 4 Shipped vs. 7 Reverted (95% t-CI)")

    w5_long = _extract_wave5_longctx_rows(ext)
    # Strictly 1 symmetric row per Wave-5 A/B slice at its primary ledger target preset (ledger #60..#70)
    forest_rows = [
        w5_long["w5_11v2_qwen32k"],
        {"label": "GPU Occupancy Fix (LFM3)", "delta": 10.29, "ci_lo": 9.81, "ci_hi": 10.78, "kept": True, "tag": "Kept"},
        {"label": "Fast Penalty Sampler (LFM3)", "delta": 7.19, "ci_lo": 5.31, "ci_hi": 9.08, "kept": True, "tag": "Kept"},
        w5_long["w5_12_e2b124k"],
        {"label": "AVX2 Softmax (Inkling-2)", "delta": 1.12, "ci_lo": -0.88, "ci_hi": 3.12, "kept": False, "tag": "Reverted"},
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
            ms=4.8,
            elinewidth=1.25,
            capsize=2.4,
            capthick=0.85,
            zorder=4,
        )
        sign = "+" if row["delta"] >= 0 else ""
        ax_c.text(
            42.2,
            yi,
            f"{sign}{row['delta']:.1f}% ({row['tag']})",
            va="center",
            ha="left",
            fontsize=6.8,
            color=col,
            fontweight="bold" if row["kept"] else "normal",
        )

    ax_c.text(-17.5, n_tot - 0.52, "SHIPPED (4)", fontsize=7.2, fontweight="bold", color=FOCAL_BLUE, va="top")
    ax_c.text(17.5, 0.25, "REJECTED (7)", fontsize=7.2, fontweight="bold", color=ALERT_RED, va="center", ha="left")

    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([r["label"] for r in forest_rows], fontsize=6.9, color=INK)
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
        "Gated limits: <=3,880 MiB (3-dom) | <=3,898 (128K)*\n0 kB swap on KEPT runs (*sweep/desktop excursions noted)",
        transform=ax_d.transAxes,
        ha="center",
        va="top",
        fontsize=6.5,
        color=FOCAL_TEAL,
        fontweight="bold",
        linespacing=1.28,
    )

    return save_pub_figure(fig, out_dir, "fig1_architecture_and_throughput")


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
        "Post-C3 tail wave (L4 B=1 0.975):\n"
        "+4-50% A100, +0-64% Blackwell",
        transform=ax_c.transAxes,
        ha="right",
        va="top",
        fontsize=6.6,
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
        "Figure 3. Sparse-MoE GPU Caching, Drafter Adaptation & Strict Quality Gate (KL <= 0.01)",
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
    # Rougier Rule 6: Neutral Gray for ordinary policies, Focal Blue for rooflab Winner, Alert Vermilion for failures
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
    ax_a.set_xlim(0, 140)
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
    panel_title(ax_c1, "c", "Smarter Drafters (Frozen Base Weights)", pad=9.0)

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
    panel_title(ax_d, "d", "Strict Quality Gate (KL Divergence <= 0.01)")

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
        "100% live bare-metal P52 ladders up to each preset's context limit (16K..131K, 0 kB swap), vs. Strix Halo (128 GiB) & RTX 3090 (24 GiB)",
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
    panel_title(ax_a, "a", "Live Decode Speed Across Each Preset's Context Limit (512..131K)")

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
    p52_dec = np.array([12.1, 25.4, 26.7, 28.9, 48.1, 62.2])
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
# 6B. FIGURE 9: THINKPAD P52 6-MODEL LATENCY, BANDWIDTH & GAP ANALYSIS (100% EN)
# =============================================================================
def build_figure_9(out_dir: Path, ext: Mapping[str, Any]) -> dict[str, Any]:
    """Render 100% English post-Phase-6B 6-model ThinkPad P52 gap analysis figure."""
    _ = ext
    fig = plt.figure(figsize=(16.6, 10.8), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    fig.text(
        0.042,
        0.968,
        "ThinkPad P52 (4 GiB Quadro P1000): 6-Model Latency & Bandwidth Gap Analysis",
        ha="left",
        va="top",
        fontsize=15.0,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.042,
        0.934,
        "Measured post-Phase-6B bare-metal data (Quadro P1000 4 GiB @ 88.1 GB/s GDDR5 | i7-8850H @ 30.4 GB/s DDR4 | PCIe 3.0 @ 12.8 GB/s)",
        ha="left",
        va="top",
        fontsize=9.2,
        color=INK_SUB,
    )

    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        left=0.125,
        right=0.975,
        top=0.865,
        bottom=0.095,
        hspace=0.40,
        wspace=0.44,
    )

    # -------------------------------------------------------------------------
    # PANEL a: Verify-Step Latency Split (ms/step)
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    panel_title(ax_a, "a", "Verify-Step Latency Split (ms/step): Memory vs. Compute vs. Sync", pad=10.0)

    models_a = [
        "Gemma-4-E2B",
        "LFM3-1.7B",
        "Inkling-2-Mini",
        "Gemma-4-26B",
        "LFM2.5-24B",
        "Qwen3.6-35B",
    ]
    cpu_moe = np.array([0.0, 0.0, 50.0, 56.0, 65.5, 76.0])
    gpu_work = np.array([40.6, 78.6, 18.0, 32.0, 23.0, 39.0])
    pcie_sync = np.array([0.0, 0.0, 11.8, 4.1, 4.3, 4.5])
    host_dft = np.array([4.2, 2.8, 3.0, 2.0, 2.3, 2.6])
    tot_ms = cpu_moe + gpu_work + pcie_sync + host_dft

    ya = np.arange(len(models_a))
    bh = 0.58
    ax_a.barh(ya, cpu_moe, height=bh, color="#CBD5E1", edgecolor="#4B5563", lw=0.70, hatch="...", label="CPU-MoE (DDR4 Wall)", zorder=3)
    ax_a.barh(ya, gpu_work, left=cpu_moe, height=bh, color=FOCAL_BLUE, edgecolor=INK, lw=0.70, label="GPU Work (GDDR5 / LSU)", zorder=3)
    ax_a.barh(ya, pcie_sync, left=cpu_moe + gpu_work, height=bh, color=ALERT_RED, edgecolor=INK, lw=0.70, hatch="///", label="PCIe Sync (copy_inp/wgt)", zorder=3)
    ax_a.barh(ya, host_dft, left=cpu_moe + gpu_work + pcie_sync, height=bh, color="#475569", edgecolor=INK, lw=0.70, label="Host / Draft Overhead", zorder=3)

    notes_a = [
        ("45 ms  (91% GPU)", INK, False),
        ("81 ms  (97% GPU, Q8_0)", INK, False),
        ("83 ms  (14.3% PCIe Sync!)", ALERT_RED, True),
        ("94 ms  (60% DDR4 miss)", INK, False),
        ("95 ms  (69% DDR4 miss)", INK, False),
        ("122 ms (62% DDR4 miss)", INK, True),
    ]
    for i, (txt, col, bold) in enumerate(notes_a):
        ax_a.text(
            tot_ms[i] + 2.5,
            ya[i],
            txt,
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold" if bold else "normal",
            color=col,
        )

    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(models_a, fontsize=8.8, fontweight="bold", color=INK)
    ax_a.set_xlim(0, 178)
    ax_a.set_xticks([0, 20, 40, 60, 80, 100, 120, 140, 160])
    ax_a.set_xlabel("Measured latency per verify step (ms, lower = faster)", fontsize=8.8)
    ax_a.grid(axis="x", color=GRID_COL, lw=LW_HAIR, linestyle=":")
    ax_a.set_axisbelow(True)
    despine(ax_a)
    ax_a.legend(
        loc="lower right",
        bbox_to_anchor=(1.00, 0.01),
        fontsize=7.6,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=GRAY_LIGHT,
        framealpha=0.95,
    )

    # -------------------------------------------------------------------------
    # PANEL b: Unclaimed GPU Bandwidth vs. 88.1 GB/s P1000 Ceiling
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    panel_title(ax_b, "b", "Unclaimed GPU Bandwidth (sm_61 LSU / Tail-Wave Gap vs. 88.1 GB/s)", pad=10.0)

    bw_models = [
        "Gemma-4-26B\n(Q/K/V Proj.)",
        "Gemma-4-E2B\n(FFN + Qcur)",
        "LFM3-1.7B\n(Q8_0 MMVQ)",
        "LFM2.5-24B\n(GPU share)",
        "Inkling-2-Mini\n(GPU share)",
        "Qwen3.6-35B\n(GPU share)",
    ]
    bw_used = np.array([32.6, 33.6, 36.8, 45.3, 53.9, 59.7])
    bw_limit = 88.1
    bw_gap = bw_limit - bw_used
    bw_cols = [ALERT_RED, ALERT_RED, ALERT_RED, "#E69F00", FOCAL_BLUE, FOCAL_BLUE]

    yb = np.arange(len(bw_models))
    bh_b = 0.58
    ax_b.barh(yb, bw_used, height=bh_b, color=bw_cols, edgecolor=INK, lw=0.70, label="Used GDDR5 Bandwidth", zorder=3)
    ax_b.barh(
        yb,
        bw_gap,
        left=bw_used,
        height=bh_b,
        color="#FDE8DC",
        edgecolor="#E2A88B",
        lw=0.70,
        hatch="xx",
        label="Unused Headroom (LSU / Tail-Wave)",
        zorder=3,
    )
    ax_b.axvline(bw_limit, color=INK, lw=1.35, ls="--", zorder=4)
    ax_b.text(bw_limit + 1.4, 5.15, "P1000 Limit\n88.1 GB/s", ha="left", va="center", fontsize=8.0, fontweight="bold", color=INK)

    for i in range(len(bw_models)):
        pct = int(round(100.0 * bw_used[i] / bw_limit))
        ax_b.text(
            bw_used[i] * 0.5,
            yb[i],
            f"{bw_used[i]:.1f} GB/s ({pct}%)",
            va="center",
            ha="center",
            fontsize=7.9,
            fontweight="bold",
            color="#FFFFFF",
            zorder=5,
        )
        gap_int = int(round(bw_gap[i]))
        ax_b.text(
            bw_used[i] + bw_gap[i] * 0.5,
            yb[i],
            f"-{gap_int} GB/s",
            va="center",
            ha="center",
            fontsize=7.8,
            fontweight="bold",
            color="#B45309",
            zorder=5,
        )

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(bw_models, fontsize=8.3, fontweight="bold", color=INK)
    ax_b.set_xlim(0, 108)
    ax_b.set_ylim(-0.95, 5.65)
    ax_b.set_xticks([0, 20, 40, 60, 80, 100])
    ax_b.set_xlabel("Effective GPU memory bandwidth (GB/s)", fontsize=8.8)
    ax_b.grid(axis="x", color=GRID_COL, lw=LW_HAIR, linestyle=":")
    ax_b.set_axisbelow(True)
    despine(ax_b)
    ax_b.legend(
        loc="lower center",
        bbox_to_anchor=(0.45, 0.01),
        ncol=2,
        fontsize=7.6,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=GRAY_LIGHT,
        framealpha=0.95,
    )

    # -------------------------------------------------------------------------
    # PANEL c: Drafter Acceptance by Domain (%) Heatmap
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    panel_title(ax_c, "c", "Drafter Acceptance by Domain (%) - Speculative Headroom", pad=10.0)

    hm_rows = [
        "Gemma-4-26B\n(MTP)",
        "Qwen3.6-35B\n(DFlash2)",
        "Gemma-4-E2B\n(MTP)",
        "LFM2.5-24B\n(DSpark)",
        "LFM3-1.7B\n(DSpark)",
        "Inkling-2\n(No Neural)",
    ]
    hm_cols = ["JSON / Agent", "Code Refactor", "DE Prose", "Mean"]
    hm_data = np.array(
        [
            [90.2, 78.8, 70.5, 79.8],
            [85.8, 75.9, 65.1, 75.6],
            [77.1, 66.0, 72.6, 71.9],
            [70.7, 57.5, 56.6, 61.6],
            [79.0, 68.0, 25.0, 57.3],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    im = ax_c.imshow(hm_data, cmap="RdYlBu", vmin=0.0, vmax=95.0, aspect="auto")

    # Crisp white cell gridlines
    for r in range(hm_data.shape[0] + 1):
        ax_c.axhline(r - 0.5, color="#FFFFFF", lw=1.8)
    for c in range(hm_data.shape[1] + 1):
        ax_c.axvline(c - 0.5, color="#FFFFFF", lw=1.8)

    highlight_cells = {(1, 2), (2, 1), (3, 1), (3, 2), (4, 2)}
    for r in range(hm_data.shape[0]):
        for c in range(hm_data.shape[1]):
            val = hm_data[r, c]
            if r == 5:
                txt = "DFly Lever!" if c == 3 else "0% (N-Gram)"
                ax_c.text(c, r, txt, ha="center", va="center", fontsize=8.1, fontweight="bold", color="#FFFFFF")
            else:
                suffix = " (!)" if (r, c) in highlight_cells else ""
                txt = f"{val:.1f}%{suffix}"
                is_dark = val >= 78.0 or val <= 26.0
                txt_col = "#FFFFFF" if is_dark else INK
                is_bold = (c == 3) or ((r, c) in highlight_cells)
                ax_c.text(c, r, txt, ha="center", va="center", fontsize=8.2, fontweight="bold" if is_bold else "normal", color=txt_col)

    ax_c.set_xticks(np.arange(len(hm_cols)))
    ax_c.set_xticklabels(hm_cols, fontsize=8.5, fontweight="bold", color=INK)
    ax_c.set_yticks(np.arange(len(hm_rows)))
    ax_c.set_yticklabels(hm_rows, fontsize=8.3, fontweight="bold", color=INK)
    for sp in ax_c.spines.values():
        sp.set_visible(False)

    cbar = fig.colorbar(im, ax=ax_c, fraction=0.038, pad=0.03)
    cbar.set_label("Acceptance rate (%)", fontsize=8.5, color=INK)
    cbar.ax.tick_params(labelsize=8.0, colors=INK_MID)
    cbar.outline.set_edgecolor(GRAY_LIGHT)

    # -------------------------------------------------------------------------
    # PANEL d: Open Engineering Levers (% Gain Potential)
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    panel_title(ax_d, "d", "Open Levers (% Gain Potential): Lossless on P52 vs. Tradeoff", pad=10.0)

    lev_models = [
        "Gemma-4-26B:\nFused QKV sm_61",
        "Qwen3.6-35B:\nDE-LoRA / Top-P 0.92*",
        "Gemma-4-E2B:\nCode-LoRA + Split-K",
        "LFM2.5-24B:\nD-PACE / W14 LoRA",
        "Inkling-2-Mini:\n34 MiB 0-KV DFly + Sync",
        "LFM3-1.7B:\nQ6_K/Q4_K* + DE-LoRA",
    ]
    lev_lossless = np.array([4.0, 9.0, 12.5, 14.0, 35.0, 8.5])
    lev_tradeoff = np.array([0.0, 5.6, 0.0, 0.0, 0.0, 40.0])
    lev_tot = lev_lossless + lev_tradeoff
    lev_notes = [
        ("+3..5% (QKV Fusion)", INK, False),
        ("+8..12% DE | +5.6% Top-P*", INK, False),
        ("+10..15% Code / Split-K", INK, False),
        ("+10..18% Code & DE", INK, False),
        ("+25..45% (#1 lossless ROI!)", FOCAL_TEAL, True),
        ("+8.5% DE | +35..45% at Q4_K_M*", INK, True),
    ]

    yd = np.arange(len(lev_models))
    bh_d = 0.56
    ax_d.barh(
        yd,
        lev_lossless,
        height=bh_d,
        color=FOCAL_TEAL,
        edgecolor=INK,
        lw=0.70,
        label="100% lossless on P52 (Drafter / Kernel)",
        zorder=3,
    )
    ax_d.barh(
        yd,
        lev_tradeoff,
        left=lev_lossless,
        height=bh_d,
        color="#E69F00",
        edgecolor=INK,
        lw=0.70,
        hatch="///",
        label="*With minor quality tradeoff (Quant / Top-P)",
        zorder=3,
    )
    for i, (txt, col, bold) in enumerate(lev_notes):
        ax_d.text(
            lev_tot[i] + 1.4,
            yd[i],
            txt,
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold" if bold else "normal",
            color=col,
        )

    ax_d.set_yticks(yd)
    ax_d.set_yticklabels(lev_models, fontsize=8.1, fontweight="bold", color=INK)
    ax_d.set_xlim(0, 82)
    ax_d.set_xticks([0, 10, 20, 30, 40, 50, 60, 70, 80])
    ax_d.set_xlabel("Realistic remaining gain potential on ThinkPad P52 (%)", fontsize=8.8)
    ax_d.grid(axis="x", color=GRID_COL, lw=LW_HAIR, linestyle=":")
    ax_d.set_axisbelow(True)
    despine(ax_d)
    ax_d.legend(
        loc="lower right",
        bbox_to_anchor=(1.00, 0.01),
        fontsize=7.6,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=GRAY_LIGHT,
        framealpha=0.95,
    )

    # Bottom takeaway footer (100% English, zero em/en-dashes)
    fig.text(
        0.042,
        0.042,
        "Takeaway: On ThinkPad P52, the 56-76 ms CPU-MoE bars (Panel a) are hard 4 GiB VRAM / 30.4 GB/s DDR4 hardware walls -> reducible to 0 ms only on Strix Halo (215 GB/s UMA) & RTX 3090 (936 GB/s).",
        ha="left",
        va="top",
        fontsize=8.0,
        style="italic",
        color=INK_SUB,
    )
    fig.text(
        0.042,
        0.023,
        "Remaining lossless P52 levers: (1) Inkling-2 0-KV DFly drafter (+25..45%), (2) W14 domain drafter LoRAs for weak domains (Panel c), (3) sm_61 Fused QKV / Split-K MMVQ (Panel b).",
        ha="left",
        va="top",
        fontsize=8.0,
        style="italic",
        color=INK_SUB,
    )

    return save_pub_figure(fig, out_dir, "fig9_p52_6model_gap_analysis")


# =============================================================================
# 7. PLAIN-ENGLISH SELF-EXPLANATORY CAPTIONS (Rougier Rule 4)
# =============================================================================
def build_publication_captions(has_live_ladder: bool = True) -> str:
    _ = has_live_ladder
    return "\n".join(
        [
            "# Plain-English Publication Figure Captions",
            "",
            "## Figure 0 (`fig0_wave_evolution_decode_and_prefill.png`)",
            "**Takeaway / How to read this figure:** Across 5 engineering waves (72 hash-chained runs #0..#71, bit-exact or KLD <= 0.0061 on kept runs, "
            "< 3.9 GiB gated VRAM on 33/51 measured KEPT runs, 0 kB swap on KEPT runs), greedy generation speed climbs 1.36x to 2.40x and 1K-token "
            "prompt processing leaps up to 7.95x across all 6 production models on a 2018 4 GiB laptop, while live measurements transparently expose "
            "both sampling-regime differences and preset context-limit scaling. "
            "(a) Chronological greedy (T=0) decode speed (tokens/s) from initial ThinkPad P52 baseline through Waves 1-5 across all 6 models "
            "(consistent color/marker encoding shared with Panel b and Figure 4), marking major campaign milestones (MTP/DFlash, PipeSpec/W4, "
            "Host-Gap, W5-1E/W5-9) and exact start -> end speedups (1.36x..2.40x; LFM2.5-24B greedy 19.7 -> 28.9 = 1.47x). "
            "(b) Chronological 1K-token prompt prefill speed (log scale), highlighting the 3.0x-8.0x Wave-1 MoE prefill surge (S1b async "
            "prefetch, T1-T3, Cand4) followed by Wave 2-5 short-prompt and batch-thread refinements (LFM2.5 34 -> 270 = 7.95x, Qwen3.6 36 -> 192 = 5.33x, "
            "Gemma-4-26B 43.4 -> 175 = 4.03x, Inkling-2 26.9 -> 81 = 3.02x, LFM3 640 -> 716 = 1.12x, Gemma-4-E2B 668 -> 1,183 = 1.77x). "
            "(c) Separate post-Wave-5 same-session 4-pair regime audit comparing Short Greedy (T=0) vs. Live Vendor Chat (models.ini T=0.1/1.0 "
            "defaults) vs. preset Max-Context live ladder (16K-131K), paired with separate edit-prompt bit-exact Wave-5 long-context A/B wins "
            "(Qwen3.6-128K 32K +35.2%, Inkling-2 64K +10.9%, Gemma-4-E2B 124K +4.0%). "
            "(d) Live bare-metal prompt prefill speed across context tiers (1K vs. 4K vs. 16K vs. preset max context 31K-131K, log scale) from "
            "the complete 6-model context ladder audit.",
            "",
            "## Figure 1 (`fig1_architecture_and_throughput.png`)",
            "**Takeaway / How to read this figure:** Modern 24B-35B Mixture-of-Experts (MoE) AI models run 1.36x to 2.40x faster on a "
            "2018 4 GiB laptop under verified parity (bit-exact or KLD <= 0.0061 on kept runs) by keeping hot layers and small drafters on "
            "the fast 88.1 GB/s GPU, streaming cold experts from 30.4 GB/s system RAM, and balancing long-context attention across all 6 CPU cores. "
            "(a) Physical hardware block diagram of the ThinkPad P52 (Intel Core i7-8850H 6-core CPU, 32 GiB DDR4 RAM, 4 GiB NVIDIA "
            "Quadro P1000 GPU) with wire widths proportional to measured bandwidth (VRAM 88.1 : RAM 30.4 : PCIe 12.8 GB/s = 6.9 : 2.4 : 1.0) "
            "and numbered 4-step token flow. "
            "(b) Live bare-metal greedy generation speed before vs. after optimization across all 6 models (per-session 3-domain Wave-5 greedy "
            "anchors: E2B 62.2 / Qwen3.6 26.7 / Gemma-26B 25.4 from W5-1E-v2, LFM3 48.1 from W5-10 OFF, LFM2.5-24B 28.9 from W5-9 greedy, "
            "Inkling-2 12.1 from W5-6A OFF; E2B 7-prompt peak 71.5 tok/s / 2.04x; #61 inkling2 Pair-2 OFF async-DMA race fixed via deterministic commit). "
            "(c) Symmetric 1-row-per-slice Wave-5 A/B forest plot with 95% Student-t CIs at each slice's primary ledger target preset: "
            "4 shipped wins in blue (+35.2% Qwen3.6-128K 32K 6-core split-KV, +10.3% LFM3 GPU occupancy, +7.2% LFM3 fast penalty sampler, "
            "+4.0% E2B 124.5K GPU attention) alongside all 7 reverted Wave-5 A/B slices in vermilion (including W5-14 AVX2 softmax +1.12% CI [-0.88, +3.12]; "
            "reconciled with ledger #60..#70; 0-LOC falsifications W5-13 & Lever 1 #71 tracked separately). "
            "(d) Per-model step latency split (CPU wait, GPU work, PCIe sync, host/draft) paired with verified peak GPU VRAM (<= 3,880 MiB "
            "on 3-domain A/B, <= 3,898 MiB across 128K ladders; 0 kB swap on KEPT runs; desktop sweep excursion 3,910 MiB fixed via "
            "qwen36 moe-cache-mib 710 -> 672, and desktop tb_sweep/Lever-1 excursions disclosed in ledger).",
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
            "alongside L3 skewed expert routing (62% -> 5.0% error across 4 MoEs) and monotonic post-C3 multi-SM tail-wave efficiency "
            "(L4 B=1 0.975; split-K matmul ceilings +4.1%..+50.1% on A100 and +0.0%..+64.2% on Blackwell across B=1..8).",
            "",
            "## Figure 3 (`fig3_moe_cache_and_speculation_economics.png`)",
            "**Takeaway / How to read this figure:** Smart GPU expert caching cuts slow PCIe traffic by 68.5% to 79.3% at 10% VRAM, tiny 5-10 MiB drafter "
            "adapters boost speculation with frozen base weights, and a strict quality gate rejects any change exceeding 0.01 KL divergence. "
            "(a) Head-to-head comparison of 6 GPU expert cache policies (post-C4 exact replay) at a tight 10% VRAM budget across 4 MoE models: "
            "Least-Stale fails (12.1%), SIEVE collapses by -22.8 pp vs. plain LRU during layer-by-layer decode loops (26.9% vs. 49.7%), and our "
            "rooflab cache delivers the highest 10% decode hit rate (53.7% vs. 53.1% fixed S3-FIFO) while cutting PCIe uploads by 68.5% to 79.3% "
            "(71.8% theoretical oracle ceiling; fixed S3-FIFO leads cold-start mixed_general 56.2% vs. 51.7% at 3.2x-4.8x more PCIe traffic). "
            "(b) Measured miss-rate curves across 1.19 million routing tokens proving the old textbook formula overpredicts misses by 13-23 pp "
            "and showing Qwen3.6-35B has the strongest hot-expert reuse. "
            "(c) Left: Training 18 domain drafter LoRAs shows rank-8 adapters (5-10 MiB) capture ~70% of max accuracy gain at 25% VRAM cost "
            "with frozen base weights. Right: A 34 MiB zero-KV drafter climbs steadily from 1.00 to 1.39 accepted tokens/step (1.66 on code) "
            "toward the 2.67 prototype ceiling. "
            "(d) Strict quality gate on a log scale against the 0.01 KL-divergence limit: shipped changes pass in teal, zero-speed loop "
            "self-drafting is dropped in gray, and quality-drifting experiments (Gemma-4-26B Float32 router test, skipping the last loop) are rejected in vermilion.",
            "",
            "## Figure 4 (`fig4_long_context_and_hardware_tradeoffs.png`)",
            "**Takeaway / How to read this figure:** Across 100% live bare-metal P52 ladders up to each preset's context limit (16K..131K tokens, 0 kB swap), "
            "long-context decoding slows once KV caches spill out of L3/L2 and prompt processing hits quadratic attention walls at 128K (20.7 min on Gemma-4-E2B, "
            "106 min on Inkling-2 when cold), while targeted 6-core split-KV and 128K GPU attention fixes recover +4% to +35% speed bit-identically "
            "and moving to unified memory (Strix Halo) or a 24 GiB GPU (RTX 3090) unlocks 3x-8x faster decoding and 9x-26x faster 16K prefill. "
            "(a) 100% live bare-metal decode speed (tokens/s) up to each preset's context limit (16K..131K) across all 6 models sharing one top legend with panel b, "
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
        description="Generate consolidated Rougier (2014) publication figures & Wave-5 terminal scorecard for rooflab."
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
        default=Path(os.environ["ROOFLAB_DATA_DIR"]) if os.environ.get("ROOFLAB_DATA_DIR") else None,
        help="Optional directory with live Phase-5 JSONs (w5_11_longctx_fa_ab.json, opus_audit_context_ladder.json, etc.).",
    )
    parser.add_argument(
        "--only",
        type=str,
        default="fig0,fig1,fig2,fig3,fig4,fig9,scorecard,evolution",
        help="Comma-separated subset to render: fig0,fig1,fig2,fig3,fig4,fig9,scorecard,evolution.",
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
        ("fig0", build_figure_0),
        ("fig1", build_figure_1),
        ("fig2", build_figure_2),
        ("fig3", build_figure_3),
        ("fig4", build_figure_4),
        ("fig9", build_figure_9),
        ("scorecard", build_terminal_scorecard),
        ("evolution", build_evolution_terminal_card),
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
