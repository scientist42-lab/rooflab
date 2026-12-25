"""Zero-dependency shareable Markdown proof-card renderer (`rooflab card --md`).

Pure Python >= 3.10 standard library (zero numpy, zero matplotlib, zero em/en-dashes).
Renders a copy-paste-ready GitHub / Hugging Face Model Card / Reddit Markdown block
from any `bench-api`, `compare`, `autopilot`, `fit`, `tier_b_probe`, or `ab_gate`
JSON report, preserving strict VOID safety propagation and deterministic fingerprints.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .card import (
    _ascii_clean,
    _atomic_write_text,
    _extract_card_view,
    _to_float,
)

__all__ = [
    "render_markdown_card",
    "write_markdown_card",
]

_ROOFLAB_REPO_URL = "https://github.com/scientist42-lab/rooflab"


def _md_prose(text: Any, max_chars: int = 180) -> str:
    """Return single-line, ASCII-clean prose for headings and blockquotes."""
    clean = " ".join(_ascii_clean(text).split())
    if len(clean) > max_chars:
        clean = clean[: max(1, max_chars - 3)] + "..."
    return clean


def _md_cell(text: Any, max_chars: int = 96) -> str:
    """Return a single-line, ASCII-clean, pipe-escaped Markdown table cell."""
    return _md_prose(text, max_chars=max_chars).replace("|", "\\|")


def _md_code_span(text: Any, max_chars: int = 160) -> str:
    """Wrap sanitized inline text in backticks safely even if text contains backticks."""
    clean = " ".join(_ascii_clean(text).split())
    if len(clean) > max_chars:
        clean = clean[: max(1, max_chars - 3)] + "..."
    if not clean:
        return "`n/a`"
    fence = "``" if "`" in clean else "`"
    pad = " " if (clean.startswith("`") or clean.endswith("`")) else ""
    return f"{fence}{pad}{clean}{pad}{fence}"


def _validate_image_url(image_url: str | None) -> str | None:
    """Validate an optional Markdown image URL/path to prevent broken links or unsafe schemes."""
    if image_url is None:
        return None
    raw = _ascii_clean(image_url).strip()
    if not raw:
        return None
    if any(ch.isspace() or ch in "()<>\"'" for ch in raw):
        raise ValueError(f"Invalid image_url (contains whitespace or unsafe punctuation): {raw!r}")
    low = raw.lower()
    if ":" in low.split("/", 1)[0] and not low.startswith(("https://", "http://")):
        raise ValueError(f"Unsupported image_url scheme (expected http://, https://, or relative path): {raw!r}")
    return raw


def _render_compare_rows(report: Mapping[str, Any], *, is_void: bool) -> list[str]:
    arms = report.get("arms") or {}
    label_a = _md_cell((arms.get("a") or {}).get("label") or "Arm A", 28)
    label_b = _md_cell((arms.get("b") or {}).get("label") or "Arm B", 28)
    metrics = [m for m in (report.get("metrics") or []) if isinstance(m, Mapping)]
    rows: list[str] = []
    for item in metrics:
        key = _md_cell(item.get("label") or item.get("key") or "metric", 32)
        va = _to_float(item.get("val_a"))
        vb = _to_float(item.get("val_b"))
        if va is None and vb is None:
            continue
        unit = _md_cell(item.get("unit") or "", 12)
        suffix = f" {unit}" if unit else ""
        va_s = f"`{va:.2f}{suffix}`" if va is not None else "`n/a`"
        vb_s = f"`{vb:.2f}{suffix}`" if vb is not None else "`n/a`"
        if is_void:
            delta_s = "`VOID`"
        else:
            dp = _to_float(item.get("delta_pct"))
            delta_s = f"`{dp:+.2f}%`" if dp is not None else "`n/a`"
        rows.append(f"| {key} | {va_s} | {vb_s} | {delta_s} |")
    if not rows:
        return []
    return [
        "",
        f"| Metric | {label_a} | {label_b} | Delta |",
        "| :--- | ---: | ---: | ---: |",
        *rows,
    ]


def _render_fit_rows(report: Mapping[str, Any], *, max_rows: int = 8) -> list[str]:
    models = [m for m in (report.get("models") or []) if isinstance(m, Mapping)]
    if not models:
        return []
    rows: list[str] = []
    for m in models[:max_rows]:
        raw_name = str(m.get("model_name") or m.get("name") or "model")
        quant = str(m.get("quant") or "").strip()
        if quant and quant.lower() not in raw_name.lower():
            raw_name = f"{raw_name} ({quant})"
        name = _md_cell(raw_name, 44)
        mode = _md_cell(m.get("placement_mode") or "?", 22)
        vram_raw = m.get("vram_used_mib") if m.get("vram_used_mib") is not None else m.get("est_primary_mem_mib")
        vram = _to_float(vram_raw)
        ctx = _to_float(m.get("max_safe_ctx"))
        tg = _to_float(m.get("pred_tg_tps"))
        vram_s = f"`{vram:.0f}`" if vram is not None else "`n/a`"
        ctx_s = f"`{round(ctx)}`" if ctx is not None else "`n/a`"
        tg_s = f"`{tg:.1f}`" if tg is not None else "`n/a`"
        rows.append(f"| {name} | `{mode}` | {vram_s} | {ctx_s} | {tg_s} |")
    return [
        "",
        "| Model | Placement | VRAM (MiB) | Safe Ctx | Pred tg (t/s) |",
        "| :--- | :--- | ---: | ---: | ---: |",
        *rows,
    ]


def render_markdown_card(
    report: Mapping[str, Any],
    *,
    title: str | None = None,
    command: str | None = None,
    image_url: str | None = None,
) -> str:
    """Render a copy-paste-ready Markdown proof card for model cards, issues, or posts."""
    safe_img = _validate_image_url(image_url)
    view = _extract_card_view(report, title_override=title)

    pct = view["pct_ceiling"]
    if view["is_void"]:
        pct_text = "VOID"
    elif pct is None:
        pct_text = "n/a"
    else:
        pct_text = f"{max(0.0, min(100.0, float(pct))):.1f}%"

    title_clean = _md_prose(view["title"], 72)
    prov = _md_prose(view["prov_badge"], 12)
    hw_name = _md_code_span(view["hw_name"], 48)
    topo = _md_code_span(view["topology"], 28)
    engine = _md_code_span(view["engine"], 28)
    btag = _md_code_span(view["bottleneck_tag"], 16)

    lines: list[str] = [f"### rooflab Scorecard: {title_clean} [{prov}]"]
    if safe_img is not None:
        lines.append("")
        lines.append(f"![rooflab scorecard: {title_clean}]({safe_img})")

    lines.extend(
        [
            "",
            (
                f"**Hardware:** {hw_name} | **Topology:** {topo} | "
                f"**Engine:** {engine} | **Silicon Ceiling:** `{pct_text}` ({btag})"
            ),
            "",
            "| KPI | Value | Detail | Notes |",
            "| :--- | :--- | :--- | :--- |",
        ]
    )

    for lbl, val, sub, note in view["kpis"]:
        lbl_s = _md_cell(lbl, 24)
        val_s = _md_code_span(val, 24)
        sub_s = _md_cell(sub, 44)
        note_s = _md_cell(note, 48) if note else "-"
        lines.append(f"| {lbl_s} | {val_s} | {sub_s} | {note_s} |")

    if view["schema"] == "compare":
        lines.extend(_render_compare_rows(report, is_void=bool(view["is_void"])))
    elif view["schema"] == "fit":
        lines.extend(_render_fit_rows(report))

    summary_prefix = "**VOID:**" if view["is_void"] else "**Summary:**"
    lines.extend(["", f"> {summary_prefix} {_md_prose(view['insight'], 180)}"])

    if command is not None and _ascii_clean(command).strip():
        lines.extend(["", f"**Reproduce:** {_md_code_span(command, 220)}"])

    lines.extend(
        [
            "",
            (
                f"*Verified with [rooflab]({_ROOFLAB_REPO_URL}) (`uvx rooflab doctor`) | "
                f"schema=`{_md_cell(view['schema'], 16)}` | "
                f"fingerprint `{_md_cell(view['fingerprint'], 16)}` | "
                f"ts=`{_md_cell(view['timestamp'], 24)}`*"
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def write_markdown_card(
    report: Mapping[str, Any],
    out_path: str | Path,
    *,
    title: str | None = None,
    command: str | None = None,
    image_url: str | None = None,
) -> Path:
    """Render a Markdown proof card and atomically write it to `out_path`, returning the Path."""
    md = render_markdown_card(report, title=title, command=command, image_url=image_url)
    return _atomic_write_text(out_path, md, mode=0o644)
