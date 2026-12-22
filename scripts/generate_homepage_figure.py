#!/usr/bin/env python3
"""Generate the rooflab README homepage benchmark & physical-limits figure.

Outputs a dark, publication-grade PNG comparing:
  - Stock llama.cpp (same native GGUF, Q8_0 KV, 0 swap)
  - Shipped rooflab v0.6.2 (300 W cap, N=6 AB/BA, 0% quality loss)
  - Work-in-progress v0.7.0 dev markers (350 W TDP, internal RTX 3090 runs)
  - Measured P2 DRAM + GDN state ceiling (861.5 GB/s at 9501 MHz P2 clock)
  - Current measured graph+host cap (P2 DRAM + state + CUDA Graph launch + host sync)
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


@dataclass(frozen=True)
class ModelRow:
    name: str
    sublabel: str
    section: str  # "plain" or "spec"
    stock_tps: float
    shipped_tps: float | None  # None when row only has stock + WIP dev preview
    shipped_kind: str  # "plain", "cli", "spec", "none"
    graph_cap_tps: float
    p2_dram_tps: float
    dev_tps: float | None = None
    dev_note: str = ""
    gain_text: str = ""
    right_sub: str = ""
    is_saturated: bool = False


ROWS: list[ModelRow] = [
    # --- Plain B=1 single-token decode ---
    ModelRow(
        name="Gemma-4-E2B",
        sublabel="Plain (UD-Q4_K_XL)",
        section="plain",
        stock_tps=228.4,
        shipped_tps=398.1,
        shipped_kind="plain",
        graph_cap_tps=475.0,
        p2_dram_tps=675.0,
        gain_text="1.74x",
        right_sub="84% cap",
    ),
    ModelRow(
        name="LFM2.5-24B-A2B",
        sublabel="Plain (Q4_0)",
        section="plain",
        stock_tps=275.0,
        shipped_tps=391.7,
        shipped_kind="plain",
        graph_cap_tps=521.0,
        p2_dram_tps=587.0,
        dev_tps=440.6,
        dev_note="dev 440.6 (WIP)",
        gain_text="1.42x",
        right_sub="75% -> 85%",
    ),
    ModelRow(
        name="Gemma-4-26B-A4B",
        sublabel="Plain (UD-Q4_K_XL)",
        section="plain",
        stock_tps=158.6,
        shipped_tps=279.3,
        shipped_kind="plain",
        graph_cap_tps=365.0,
        p2_dram_tps=393.0,
        dev_tps=314.1,
        dev_note="dev 314.1 (WIP)",
        gain_text="1.76x",
        right_sub="77% -> 86%",
    ),
    ModelRow(
        name="Gemma-4-E4B",
        sublabel="Plain (UD-Q4_K_XL)",
        section="plain",
        stock_tps=151.3,
        shipped_tps=231.5,
        shipped_kind="plain",
        graph_cap_tps=277.0,
        p2_dram_tps=332.0,
        gain_text="1.53x",
        right_sub="84% cap",
    ),
    ModelRow(
        name="Qwen3.6-35B-A3B",
        sublabel="Plain (UD-IQ4_XS, GDN)",
        section="plain",
        stock_tps=142.5,
        shipped_tps=219.8,
        shipped_kind="plain",
        graph_cap_tps=275.0,
        p2_dram_tps=329.0,
        gain_text="1.54x",
        right_sub="80% cap",
    ),
    ModelRow(
        name="Qwen4-35B-A3B",
        sublabel="Plain (UD-IQ4_XS, 350 W)",
        section="plain",
        stock_tps=128.3,
        shipped_tps=None,
        shipped_kind="none",
        graph_cap_tps=262.0,
        p2_dram_tps=310.0,
        dev_tps=209.3,
        dev_note="dev 209.3 (WIP)",
        gain_text="1.63x*",
        right_sub="dev 80% cap",
    ),
    ModelRow(
        name="Inkling-2-Mini-48L",
        sublabel="Plain (UD-IQ4_XS)",
        section="plain",
        stock_tps=60.1,
        shipped_tps=133.6,
        shipped_kind="plain",
        graph_cap_tps=199.0,
        p2_dram_tps=229.0,
        dev_tps=142.6,
        dev_note="dev 142.6 (WIP)",
        gain_text="2.22x",
        right_sub="67% -> 72%",
    ),
    ModelRow(
        name="Qwen3.8-27B",
        sublabel="Plain (UD-Q4_K_XL, GDN)",
        section="plain",
        stock_tps=41.4,
        shipped_tps=46.3,
        shipped_kind="plain",
        graph_cap_tps=50.0,
        p2_dram_tps=51.3,
        gain_text="1.12x",
        right_sub="93% sat.",
        is_saturated=True,
    ),
    # --- Lossless speculative decoding (can exceed plain B=1 limits) ---
    ModelRow(
        name="Gemma-4-26B-A4B",
        sublabel="Lossless MTP (K=6 / dev n=3)",
        section="spec",
        stock_tps=150.9,
        shipped_tps=384.2,
        shipped_kind="spec",
        graph_cap_tps=365.0,
        p2_dram_tps=393.0,
        dev_tps=469.3,
        dev_note="dev 469.3 (Q4_0 MTP n=3, WIP)",
        gain_text="2.55x",
        right_sub="1.05x -> 1.29x",
    ),
    ModelRow(
        name="Qwen3.6-35B-A3B",
        sublabel="Lossless DFlash2",
        section="spec",
        stock_tps=168.3,
        shipped_tps=273.4,
        shipped_kind="spec",
        graph_cap_tps=275.0,
        p2_dram_tps=329.0,
        gain_text="1.62x",
        right_sub="99% cap",
    ),
    ModelRow(
        name="Qwen4-35B-A3B",
        sublabel="Lossless MTP (K=1 CLI / dev n=3)",
        section="spec",
        stock_tps=128.3,
        shipped_tps=147.1,
        shipped_kind="cli",
        graph_cap_tps=262.0,
        p2_dram_tps=310.0,
        dev_tps=288.2,
        dev_note="dev 288.2 (MTP n=3, WIP)",
        gain_text="1.15x",
        right_sub="CLI -> 1.10x",
    ),
    ModelRow(
        name="Qwen3.8-27B",
        sublabel="Lossless MTP K=6 / dev Tree-15",
        section="spec",
        stock_tps=73.8,
        shipped_tps=100.5,
        shipped_kind="spec",
        graph_cap_tps=50.0,
        p2_dram_tps=51.3,
        dev_tps=167.6,
        dev_note="dev 167.6 (IQ4_XS Tree-15, WIP)",
        gain_text="1.36x",
        right_sub="2.01x cap",
    ),
]


def render_homepage_figure(out_path: pathlib.Path) -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    bg = "#0b111b"
    panel = "#101826"
    card_bg = "#121c2c"
    border = "#243247"
    grid_col = "#1c283b"
    text_hi = "#f1f5f9"
    text_mid = "#94a3b8"
    text_dim = "#64748b"

    col_stock = "#475569"
    col_plain = "#38bdf8"
    col_cli = "#2dd4bf"
    col_spec = "#818cf8"
    col_dev = "#34d399"
    col_floor = "#fb923c"
    col_dram = "#facc15"

    fig = plt.figure(figsize=(14.5, 11.8), dpi=200, facecolor=bg)
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=bg)
    ax_bg.set_xlim(0.0, 1.0)
    ax_bg.set_ylim(0.0, 1.0)
    ax_bg.axis("off")

    # --- Header ---
    ax_bg.text(
        0.045,
        0.957,
        "ROOFLAB  |  SINGLE RTX 3090 (24 GB, P2 RO-STREAM 861.5 GB/S @ 9501 MHZ)",
        color=col_plain,
        fontsize=9.4,
        fontweight="bold",
        va="center",
    )
    ax_bg.text(
        0.045,
        0.922,
        "Stock llama.cpp vs. rooflab + Measured Physical Decode Limits",
        color=text_hi,
        fontsize=20.2,
        fontweight="bold",
        va="center",
    )
    ax_bg.text(
        0.045,
        0.888,
        "Same native GGUFs, Q8_0 KV, 0 swap, 0% quality loss. Dashed amber = P2 DRAM+state roof (861.5 GB/s); solid orange = current graph+host cap.",
        color=text_mid,
        fontsize=9.1,
        va="center",
    )

    # Top-right version badge
    badge = FancyBboxPatch(
        (0.805, 0.911),
        0.150,
        0.044,
        boxstyle="round,pad=0.004,rounding_size=0.010",
        facecolor=card_bg,
        edgecolor=border,
        linewidth=1.1,
    )
    ax_bg.add_patch(badge)
    ax_bg.text(
        0.880,
        0.933,
        "v0.6.3  |  MIT",
        color=col_plain,
        fontsize=10.5,
        fontweight="bold",
        ha="center",
        va="center",
    )

    # --- Three KPI Summary Cards ---
    cards = [
        (
            0.045,
            "1.67x",
            col_dev,
            "Shipped v0.6.2 avg speedup",
            "15/15 wins (300 W); up to 2.55x spec",
        ),
        (
            0.355,
            "-41%",
            col_plain,
            "Lower GPU energy/tok",
            "NVML GPU board power only (v0.6.2)",
        ),
        (
            0.665,
            "7-33%",
            col_floor,
            "Gap to current graph+host cap",
            "Plain B=1 (P2 DRAM+state + Graph/Host)",
        ),
    ]
    for x0, big_num, accent, heading, sub in cards:
        rect = FancyBboxPatch(
            (x0, 0.798),
            0.290,
            0.068,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            facecolor=card_bg,
            edgecolor=border,
            linewidth=1.0,
        )
        ax_bg.add_patch(rect)
        ax_bg.text(
            x0 + 0.016,
            0.832,
            big_num,
            color=accent,
            fontsize=17.5,
            fontweight="bold",
            va="center",
        )
        ax_bg.text(
            x0 + 0.112,
            0.845,
            heading,
            color=text_hi,
            fontsize=9.4,
            fontweight="bold",
            va="center",
        )
        ax_bg.text(
            x0 + 0.112,
            0.816,
            sub,
            color=text_mid,
            fontsize=7.9,
            va="center",
        )

    # --- Main Chart Outer Panel ---
    panel_box = FancyBboxPatch(
        (0.045, 0.072),
        0.910,
        0.706,
        boxstyle="round,pad=0.004,rounding_size=0.014",
        facecolor=panel,
        edgecolor=border,
        linewidth=1.0,
    )
    ax_bg.add_patch(panel_box)

    # --- Legend Row inside panel ---
    leg_y = 0.756
    leg_items = [
        (0.060, "box", col_stock, "Stock llama.cpp"),
        (0.165, "box", col_plain, "rooflab v0.6.2 (Plain)"),
        (0.298, "box", col_cli, "v0.6.2 CLI K=1"),
        (0.398, "box", col_spec, "v0.6.2 Lossless Spec"),
        (0.530, "diamond", col_dev, "v0.7.0 dev (work in progress)"),
        (0.715, "solid_tick", col_floor, "Current graph+host cap"),
        (0.862, "dash_tick", col_dram, "P2 DRAM roof"),
    ]
    for lx, kind, col, label in leg_items:
        if kind == "box":
            ax_bg.add_patch(
                FancyBboxPatch(
                    (lx, leg_y - 0.0055),
                    0.011,
                    0.011,
                    boxstyle="round,pad=0.0,rounding_size=0.002",
                    facecolor=col,
                    edgecolor="none",
                )
            )
        elif kind == "diamond":
            ax_bg.scatter(
                [lx + 0.0055],
                [leg_y],
                marker="D",
                s=42,
                color=col,
                edgecolors=bg,
                linewidths=0.9,
                zorder=5,
            )
        elif kind == "solid_tick":
            ax_bg.plot([lx + 0.0045, lx + 0.0045], [leg_y - 0.0085, leg_y + 0.0085], color=col, lw=2.6)
        elif kind == "dash_tick":
            ax_bg.plot(
                [lx + 0.0045, lx + 0.0045],
                [leg_y - 0.0085, leg_y + 0.0085],
                color=col,
                lw=2.0,
                linestyle=(0, (2.2, 1.5)),
            )
        ax_bg.text(
            lx + 0.015,
            leg_y,
            label,
            color=text_hi if kind != "box" or col != col_stock else text_mid,
            fontsize=8.0,
            fontweight="bold" if kind in ("solid_tick", "diamond") else "normal",
            va="center",
        )

    # --- Plot Axes ---
    ax = fig.add_axes([0.275, 0.112, 0.562, 0.618], facecolor="none")
    ax.set_xlim(0.0, 735.0)

    row_step = 1.18
    y_positions: list[float] = []
    cur_y = 0.0
    spec_divider_y = 0.0
    spec_header_y = 0.0
    for idx, _row in enumerate(ROWS):
        if idx == 8:
            spec_divider_y = cur_y + 0.42
            spec_header_y = cur_y + 0.06
            cur_y -= 0.72
        y_positions.append(cur_y)
        cur_y -= row_step

    y_min = y_positions[-1] - 0.78
    y_max = y_positions[0] + 0.76
    ax.set_ylim(y_min, y_max)

    xticks = [0, 100, 200, 300, 400, 500, 600, 700]
    for xt in xticks:
        ax.axvline(xt, color=grid_col, linestyle="--", linewidth=0.8, zorder=0)

    ax.set_xticks(xticks)
    ax.set_xticklabels([str(x) if x != 700 else "700 tok/s" for x in xticks], color=text_mid, fontsize=8.8)
    ax.set_yticks([])
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(border)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.tick_params(axis="x", colors=text_mid, length=3)

    # Right column header ("Gain / Cap")
    ax.text(
        782.0,
        y_max - 0.08,
        "Gain / Cap",
        color=col_dev,
        fontsize=9.0,
        fontweight="bold",
        ha="center",
        va="center",
        clip_on=False,
    )

    # Speculative section divider & heading
    ax.axhline(spec_divider_y, color=border, linewidth=0.9, linestyle="-", xmin=-0.38, xmax=1.18, clip_on=False)
    ax.text(
        0.0,
        spec_header_y,
        "LOSSLESS SPECULATIVE DECODING  (CAN EXCEED PLAIN B=1 LIMITS)",
        color=col_spec,
        fontsize=8.3,
        fontweight="bold",
        va="center",
    )

    for row, y in zip(ROWS, y_positions):
        ax.text(
            -16.0,
            y + 0.15,
            row.name,
            color=text_hi,
            fontsize=9.7,
            fontweight="bold",
            ha="right",
            va="center",
            clip_on=False,
        )
        ax.text(
            -16.0,
            y - 0.18,
            row.sublabel,
            color=col_spec if row.section == "spec" else text_mid,
            fontsize=8.0,
            ha="right",
            va="center",
            clip_on=False,
        )

        # Background track to current graph+host cap (plain rows)
        if row.section == "plain":
            ax.barh(
                y + 0.01,
                row.graph_cap_tps,
                height=0.52,
                color="#172334",
                edgecolor="none",
                zorder=1,
            )

        # Shipped bar (upper) & Stock bar (lower)
        if row.shipped_tps is not None:
            bar_col = col_plain if row.shipped_kind == "plain" else (col_cli if row.shipped_kind == "cli" else col_spec)
            ax.barh(y + 0.14, row.shipped_tps, height=0.26, color=bar_col, edgecolor="none", zorder=3)
            ax.barh(y - 0.15, row.stock_tps, height=0.22, color=col_stock, edgecolor="none", zorder=3)
        else:
            # Stock-only baseline with WIP dev diamond (Qwen4-35B Plain B=1)
            ax.barh(y - 0.02, row.stock_tps, height=0.26, color=col_stock, edgecolor="none", zorder=3)

        # Solid orange tick: Current graph+host cap
        tick_h = 0.36
        ax.plot(
            [row.graph_cap_tps, row.graph_cap_tps],
            [y - tick_h, y + tick_h],
            color=col_floor,
            linewidth=2.5 if row.section == "plain" else 2.1,
            solid_capstyle="round",
            zorder=5,
        )

        # Dashed amber tick: P2 DRAM+State roof (861.5 GB/s)
        if abs(row.p2_dram_tps - row.graph_cap_tps) >= 10.0:
            ax.plot(
                [row.p2_dram_tps, row.p2_dram_tps],
                [y - 0.31, y + 0.31],
                color=col_dram,
                linewidth=1.8,
                linestyle=(0, (2.2, 1.5)),
                alpha=0.9,
                zorder=4,
            )

        if row.name == "Qwen3.8-27B" and row.section == "plain":
            ax.text(
                row.p2_dram_tps + 11.0,
                y + 0.14,
                "46.3 vs 41.4 stock   |   50.0 cap / 51.3 P2 DRAM",
                color=text_hi,
                fontsize=8.3,
                fontweight="bold",
                va="center",
                zorder=6,
            )
            ax.text(
                row.p2_dram_tps + 11.0,
                y - 0.17,
                "near physical saturation (93% of cap, 90% of P2 DRAM)",
                color=col_floor,
                fontsize=7.9,
                va="center",
                zorder=6,
            )
        else:
            if row.shipped_tps is not None:
                ax.text(
                    row.stock_tps + 6.0,
                    y - 0.15,
                    f"{row.stock_tps:.1f}",
                    color=text_mid,
                    fontsize=7.9,
                    va="center",
                    zorder=6,
                )
            else:
                ax.text(
                    row.stock_tps - 6.0,
                    y - 0.02,
                    f"{row.stock_tps:.1f}",
                    color=text_hi,
                    fontsize=8.1,
                    fontweight="bold",
                    ha="right",
                    va="center",
                    zorder=6,
                )

            if row.dev_tps is not None:
                stem_x0 = row.shipped_tps if row.shipped_tps is not None else row.stock_tps
                stem_y = y + 0.14 if row.shipped_tps is not None else y - 0.02

                if row.shipped_tps is not None:
                    if row.section == "spec" and row.name == "Gemma-4-26B-A4B":
                        ax.text(
                            row.graph_cap_tps - 8.0,
                            y + 0.14,
                            f"{row.shipped_tps:.1f}",
                            color="#07101c",
                            fontsize=8.3,
                            fontweight="bold",
                            ha="right",
                            va="center",
                            zorder=6,
                        )
                    else:
                        ax.text(
                            row.shipped_tps - 6.0,
                            y + 0.14,
                            f"{row.shipped_tps:.1f}",
                            color="#07101c",
                            fontsize=8.2,
                            fontweight="bold",
                            ha="right",
                            va="center",
                            zorder=6,
                        )

                ax.plot(
                    [stem_x0, row.dev_tps],
                    [stem_y, stem_y],
                    color=col_dev,
                    linewidth=1.6,
                    linestyle=":",
                    zorder=5,
                )
                ax.scatter(
                    [row.dev_tps],
                    [stem_y],
                    marker="D",
                    s=54,
                    color=col_dev,
                    edgecolors=bg,
                    linewidths=1.0,
                    zorder=7,
                )

                if row.section == "plain":
                    ax.text(
                        row.dev_tps,
                        y + 0.42 if row.shipped_tps is not None else y + 0.30,
                        row.dev_note,
                        color=col_dev,
                        fontsize=7.8,
                        fontweight="bold",
                        ha="center",
                        va="center",
                        zorder=7,
                    )
                elif row.name == "Qwen4-35B-A3B":
                    ax.text(
                        row.dev_tps,
                        y + 0.43,
                        row.dev_note,
                        color=col_dev,
                        fontsize=7.9,
                        fontweight="bold",
                        ha="center",
                        va="center",
                        zorder=7,
                    )
                else:
                    ax.text(
                        row.dev_tps + 10.0,
                        y + 0.14,
                        row.dev_note,
                        color=col_dev,
                        fontsize=8.1,
                        fontweight="bold",
                        va="center",
                        zorder=7,
                    )
            else:
                if row.section == "spec" and row.name == "Qwen3.6-35B-A3B":
                    ax.text(
                        row.shipped_tps - 7.0,
                        y + 0.14,
                        f"{row.shipped_tps:.1f}",
                        color="#07101c",
                        fontsize=8.4,
                        fontweight="bold",
                        ha="right",
                        va="center",
                        zorder=6,
                    )
                else:
                    ax.text(
                        row.shipped_tps + 7.0,
                        y + 0.14,
                        f"{row.shipped_tps:.1f}",
                        color=text_hi,
                        fontsize=8.6,
                        fontweight="bold",
                        va="center",
                        zorder=6,
                    )

            # Cap & P2 DRAM roof labels (collision-free)
            tick_gap = row.p2_dram_tps - row.graph_cap_tps
            if row.section == "plain":
                if tick_gap >= 85.0:
                    ax.text(
                        row.graph_cap_tps + 8.0,
                        y - 0.12,
                        f"{int(round(row.graph_cap_tps))} cap",
                        color=col_floor,
                        fontsize=8.0,
                        fontweight="bold",
                        va="center",
                        zorder=6,
                    )
                    ax.text(
                        row.p2_dram_tps + 8.0,
                        y + 0.12,
                        f"{int(round(row.p2_dram_tps))} P2",
                        color=col_dram,
                        fontsize=7.9,
                        va="center",
                        zorder=6,
                    )
                else:
                    ax.text(
                        row.p2_dram_tps + 8.0,
                        y + 0.13,
                        f"{int(round(row.p2_dram_tps))} P2 DRAM",
                        color=col_dram,
                        fontsize=7.8,
                        va="center",
                        zorder=6,
                    )
                    ax.text(
                        row.p2_dram_tps + 8.0,
                        y - 0.16,
                        f"{int(round(row.graph_cap_tps))} cap",
                        color=col_floor,
                        fontsize=8.0,
                        fontweight="bold",
                        va="center",
                        zorder=6,
                    )
            else:
                if row.name == "Gemma-4-26B-A4B":
                    ax.text(
                        row.graph_cap_tps - 8.0,
                        y - 0.21,
                        "365 plain cap",
                        color=col_floor,
                        fontsize=7.7,
                        ha="right",
                        va="center",
                        zorder=6,
                    )
                    ax.text(
                        row.p2_dram_tps + 8.0,
                        y - 0.21,
                        "393 P2",
                        color=col_dram,
                        fontsize=7.7,
                        ha="left",
                        va="center",
                        zorder=6,
                    )
                elif row.name == "Qwen3.6-35B-A3B":
                    ax.text(
                        row.p2_dram_tps + 8.0,
                        y + 0.13,
                        "329 P2 DRAM",
                        color=col_dram,
                        fontsize=7.8,
                        va="center",
                        zorder=6,
                    )
                    ax.text(
                        row.p2_dram_tps + 8.0,
                        y - 0.16,
                        "275 plain cap",
                        color=col_floor,
                        fontsize=7.9,
                        fontweight="bold",
                        va="center",
                        zorder=6,
                    )
                elif row.name == "Qwen4-35B-A3B":
                    ax.text(
                        row.graph_cap_tps - 8.0,
                        y - 0.21,
                        "262 plain cap",
                        color=col_floor,
                        fontsize=7.7,
                        ha="right",
                        va="center",
                        zorder=6,
                    )
                    ax.text(
                        row.p2_dram_tps + 8.0,
                        y - 0.21,
                        "310 P2 DRAM",
                        color=col_dram,
                        fontsize=7.7,
                        ha="left",
                        va="center",
                        zorder=6,
                    )
                elif row.name == "Qwen3.8-27B":
                    ax.text(
                        row.graph_cap_tps + 5.0,
                        y - 0.50,
                        "50.0 plain cap (51.3 P2)",
                        color=col_floor,
                        fontsize=7.5,
                        ha="left",
                        va="center",
                        zorder=6,
                    )

        # Right-hand gain pill + cap utilization subtext
        pill_x = 748.0
        pill_w = 68.0
        pill_h = 0.40
        pill_edge = col_floor if row.is_saturated else col_dev
        pill_box = FancyBboxPatch(
            (pill_x, y + 0.01),
            pill_w,
            pill_h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor="#0d1b26",
            edgecolor=pill_edge,
            linewidth=0.95,
            clip_on=False,
            zorder=5,
        )
        ax.add_patch(pill_box)
        ax.text(
            pill_x + pill_w / 2.0,
            y + 0.01 + pill_h / 2.0,
            row.gain_text,
            color=col_floor if row.is_saturated else col_dev,
            fontsize=8.6,
            fontweight="bold",
            ha="center",
            va="center",
            clip_on=False,
            zorder=6,
        )
        ax.text(
            pill_x + pill_w / 2.0,
            y - 0.24,
            row.right_sub,
            color=col_floor if row.is_saturated else text_mid,
            fontsize=7.6,
            ha="center",
            va="center",
            clip_on=False,
            zorder=6,
        )

    # --- Clean 2-Line Footer ---
    ax_bg.text(
        0.045,
        0.044,
        "P2 DRAM roof = 861.5 GB/s (9501 MHz compute P2) / (active weights + 2x R+W GDN state, MTP excluded). Graph+host cap adds measured CUDA Graph launch + TB3 host sync.",
        color=text_dim,
        fontsize=7.6,
        va="center",
    )
    ax_bg.text(
        0.045,
        0.022,
        "*v0.7.0 dev markers are work in progress (350 W TDP, greedy single-suite; full N=6 AB/BA & public release pending; v0.6.2 bars @ 300 W cap; Qwen3.8-27B Tree-15 uses IQ4_XS).",
        color=text_dim,
        fontsize=7.5,
        va="center",
    )
    ax_bg.text(
        0.955,
        0.022,
        "github.com/scientist42-lab/rooflab",
        color=text_mid,
        fontsize=8.4,
        ha="right",
        va="center",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor=bg, metadata={})
    plt.close(fig)


def main() -> int:
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    out = repo_root / "assets" / "figures" / "01_rtx3090_speedups_v063.png"
    render_homepage_figure(out)
    print(f"Wrote {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
