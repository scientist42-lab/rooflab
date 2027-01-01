"""Cross-Engine Fair Referee Benchmark (`rooflab shootout`).

Pure Python stdlib (zero NumPy/matplotlib required; emits strict JSON receipt,
Markdown table, and crisp pure-stdlib SVG chart, plus optional PNG when
matplotlib is available).

Benchmarks two or more OpenAI-compatible inference endpoints (`llama-server`,
`ninfer-all`, `Strata`, `Gufo`, `vLLM`, `SGLang`, `Ollama`) apples-to-apples:
  - Identical deterministic prompts across user-chosen context lengths
    (`--contexts 1024,16384,65536`)
  - Counterbalanced AB/BA interleaving (`--pairs N`) with exact paired
    permutation p-values (`analyze_paired_ab`)
  - Simultaneous throughput (`tok/s`), `TTFT` (ms), energy (`J/tok` via
    TelemetrySampler), `Peak VRAM` (MiB), `VmSwap` (kB), and greedy output
    parity (`exact_match_rate` + `CER` against baseline) so lossy speedups
    cannot win silently.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import hashlib
import json
import math
import re
import statistics
import time
from pathlib import Path
from typing import Any

from .api_bench import run_api_bench
from .engine_compare import _compute_char_error_rate
from .live_monitor import TelemetrySampler
from .stats_gate import analyze_paired_ab

SHOOTOUT_SCHEMA_VERSION = "1.0.0"

_PAD_SENTENCES: tuple[str, ...] = (
    "Memory bandwidth limits single-stream autoregressive decode whenever active weights exceed cache residency.",
    "Counterbalanced AB/BA scheduling prevents thermal boost sag from appearing as synthetic kernel speedup.",
    "Exact rejection sampling preserves zero total variation distance when verifying speculative draft blocks.",
    "Page-table translation misses and buffered pagecache duplication can silently trigger host swap stalls.",
)

_EVAL_QUESTION = (
    "\n\nTask: In four short numbered bullet points, summarize the hardware bottleneck, "
    "measurement discipline, speculative parity rule, and memory hygiene rule stated above."
)


def _clean_ascii(text: Any) -> str:
    s = str(text).replace("\u2014", "-").replace("\u2013", "-")
    s = re.sub(r"[\x00-\x1f\x7f]+", " ", s)
    return s.encode("ascii", errors="replace").decode("ascii").strip()


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        v = float(val)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def parse_arm_spec(raw: str) -> dict[str, Any]:
    """Parse `name=http://host:port/v1` (or `name=url|model_id`) CLI arm spec."""
    text = str(raw or "").strip()
    if "=" not in text:
        raise ValueError(f"Invalid --arm spec {raw!r}: expected NAME=URL (e.g. llama=http://127.0.0.1:8080/v1)")
    name_part, rest = text.split("=", 1)
    name = _clean_ascii(name_part).strip()
    if not name or not re.match(r"^[A-Za-z0-9._-]+$", name):
        raise ValueError(f"Invalid arm name {name_part!r}: use letters, digits, '.', '_', '-'")
    model = None
    url = rest.strip()
    if "|" in url:
        url, model = [p.strip() for p in url.split("|", 1)]
        model = model or None
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"Invalid arm URL {url!r}: must start with http:// or https://")
    return {"name": name, "url": url, "model": model}


def build_context_prompt(target_tokens: int, *, pair_idx: int = 0, salt: str = "rooflab") -> str:
    """Build a deterministic prompt scaled to approximately `target_tokens` (~4 chars/token)."""
    n_tok = max(64, int(target_tokens))
    # Approximate 4 characters per BPE token; reserve ~45 tokens for header + task suffix
    target_chars = max(120, (n_tok - 45) * 4)
    header = f"[rooflab-shootout ctx={n_tok} pair={pair_idx} salt={_clean_ascii(salt)}]\n"
    parts: list[str] = [header]
    cur = len(header)
    i = 0
    while cur < target_chars:
        line = f"S{i:05d}: {_PAD_SENTENCES[(i + pair_idx) % len(_PAD_SENTENCES)]}\n"
        parts.append(line)
        cur += len(line)
        i += 1
    parts.append(_EVAL_QUESTION)
    return "".join(parts)


def _mean_window_power_w(
    samples: Sequence[Mapping[str, Any]],
    t_start_ms: float,
    t_end_ms: float,
) -> float | None:
    vals: list[float] = []
    for s in samples:
        ts = _finite_float(s.get("t_ms"))
        pw = _finite_float(s.get("power_w"))
        if ts is not None and pw is not None and pw > 0.0 and t_start_ms <= ts <= t_end_ms:
            vals.append(pw)
    return (sum(vals) / len(vals)) if vals else None


def _default_arm_probe(
    arm: Mapping[str, Any],
    prompt: str,
    *,
    max_tokens: int,
    temperature: float,
    seed: int,
    timeout: float,
    allow_insecure_http: bool,
) -> dict[str, Any]:
    bench = run_api_bench(
        url=str(arm["url"]),
        model=arm.get("model"),
        api_key=arm.get("api_key"),
        concurrency=[1],
        rounds=1,
        warmup=0,
        max_tokens=int(max_tokens),
        temperature=float(temperature),
        seed=int(seed),
        timeout=float(timeout),
        prompts=[prompt],
        poll_memory=True,
        allow_insecure_http=bool(allow_insecure_http),
        record_outputs=True,
    )
    levels = bench.get("levels") or []
    lv0 = levels[0] if levels else {}
    recs = lv0.get("recorded_outputs") or []
    r0 = recs[0] if recs else {}
    mem = bench.get("memory") or {}
    tps = _finite_float(lv0.get("per_stream_decode_tps"))
    if tps is None:
        tps = _finite_float(lv0.get("aggregate_tps"))
    return {
        "decode_tps": tps,
        "ttft_ms": _finite_float(lv0.get("ttft_p50_ms")),
        "peak_vram_mib": _finite_float(mem.get("peak_vram_mib")),
        "vm_swap_kb": _finite_float(mem.get("max_vm_swap_kb")) or 0.0,
        "output_text": str(r0.get("output_text") or ""),
        "output_sha256": str(r0.get("output_sha256") or ""),
        "power_w": None,
        "j_per_tok": None,
    }


def run_shootout(
    arms: Sequence[Mapping[str, Any]],
    *,
    contexts: Sequence[int] = (1024, 16384),
    pairs: int = 6,
    max_tokens: int = 128,
    temperature: float = 0.0,
    seed: int = 42,
    baseline_arm: str | None = None,
    max_cer: float = 0.02,
    allow_swap: bool = False,
    allow_insecure_http: bool = False,
    timeout: float = 180.0,
    telemetry_interval_ms: float = 100.0,
    runner_fn: Callable[[Mapping[str, Any], str, int, int], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute a counterbalanced multi-context cross-engine shootout."""
    if len(arms) < 2:
        raise ValueError("shootout requires at least 2 --arm endpoints")
    if pairs < 1:
        raise ValueError("pairs must be >= 1")
    norm_arms = [
        {
            "name": _clean_ascii(a["name"]),
            "url": str(a.get("url") or ""),
            "model": a.get("model"),
            "api_key": a.get("api_key"),
        }
        for a in arms
    ]
    arm_names = [a["name"] for a in norm_arms]
    if len(set(arm_names)) != len(arm_names):
        raise ValueError(f"Duplicate arm names in shootout: {arm_names}")

    base_name = _clean_ascii(baseline_arm) if baseline_arm else arm_names[0]
    if base_name not in arm_names:
        raise ValueError(f"Baseline arm {base_name!r} not in arms {arm_names}")

    ctx_list = [int(c) for c in contexts if int(c) > 0]
    if not ctx_list:
        raise ValueError("At least one positive context length is required")

    context_results: list[dict[str, Any]] = []
    t0_wall = time.monotonic()
    telemetry_samples: list[dict[str, Any]] = []

    def _run_all(sampler_samples: list[dict[str, Any]]) -> None:
        for ctx_len in ctx_list:
            per_arm_trials: dict[str, list[dict[str, Any]]] = {n: [] for n in arm_names}
            pair_prompt_hashes: list[str] = []
            for p_idx in range(int(pairs)):
                prompt = build_context_prompt(ctx_len, pair_idx=p_idx)
                p_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
                pair_prompt_hashes.append(p_hash)
                order = list(norm_arms) if (p_idx % 2 == 0) else list(reversed(norm_arms))
                for arm in order:
                    t_s = (time.monotonic() - t0_wall) * 1000.0
                    if runner_fn is not None:
                        res = dict(runner_fn(arm, prompt, ctx_len, p_idx))
                    else:
                        res = _default_arm_probe(
                            arm,
                            prompt,
                            max_tokens=max_tokens,
                            temperature=temperature,
                            seed=seed,
                            timeout=timeout,
                            allow_insecure_http=allow_insecure_http,
                        )
                    t_e = (time.monotonic() - t0_wall) * 1000.0
                    tps = _finite_float(res.get("decode_tps"))
                    pw = _finite_float(res.get("power_w"))
                    if pw is None:
                        pw = _mean_window_power_w(sampler_samples, t_s, t_e)
                    jpt = _finite_float(res.get("j_per_tok"))
                    if jpt is None and pw is not None and tps is not None and tps > 0.0:
                        jpt = pw / tps
                    out_txt = str(res.get("output_text") or "")
                    out_sha = str(res.get("output_sha256") or "")
                    if not out_sha and out_txt:
                        out_sha = hashlib.sha256(out_txt.encode("utf-8")).hexdigest()
                    per_arm_trials[arm["name"]].append(
                        {
                            "pair_idx": p_idx,
                            "order_reversed": bool(p_idx % 2 == 1),
                            "decode_tps": tps,
                            "ttft_ms": _finite_float(res.get("ttft_ms")),
                            "peak_vram_mib": _finite_float(res.get("peak_vram_mib")),
                            "vm_swap_kb": _finite_float(res.get("vm_swap_kb")) or 0.0,
                            "power_w": round(pw, 3) if pw is not None else None,
                            "j_per_tok": round(jpt, 4) if jpt is not None else None,
                            "output_sha256": out_sha,
                            "output_text": out_txt,
                        }
                    )

            base_trials = per_arm_trials[base_name]
            base_tps_seq = [t["decode_tps"] for t in base_trials if t["decode_tps"] is not None]
            base_texts = [t["output_text"] for t in base_trials]
            base_shas = [t["output_sha256"] for t in base_trials]

            arm_summaries: list[dict[str, Any]] = []
            for name in arm_names:
                trials = per_arm_trials[name]
                tps_vals = [t["decode_tps"] for t in trials if t["decode_tps"] is not None]
                ttft_vals = [t["ttft_ms"] for t in trials if t["ttft_ms"] is not None]
                vram_vals = [t["peak_vram_mib"] for t in trials if t["peak_vram_mib"] is not None]
                jpt_vals = [t["j_per_tok"] for t in trials if t["j_per_tok"] is not None]
                swap_vals = [t["vm_swap_kb"] for t in trials]

                mean_tps = round(statistics.mean(tps_vals), 2) if tps_vals else None
                med_ttft = round(statistics.median(ttft_vals), 2) if ttft_vals else None
                peak_vram = round(max(vram_vals), 1) if vram_vals else None
                mean_jpt = round(statistics.mean(jpt_vals), 4) if jpt_vals else None
                max_swap = round(max(swap_vals), 1) if swap_vals else 0.0

                is_base = name == base_name
                delta_pct: float | None = 0.0 if is_base else None
                p_perm: float | None = None
                if not is_base and len(tps_vals) == len(base_tps_seq) and len(tps_vals) >= 2:
                    ab = analyze_paired_ab(base_tps_seq, tps_vals)
                    delta_pct = round(ab.mean_delta_pct, 2)
                    p_perm = round(ab.perm_p_two_sided, 6)
                elif not is_base and mean_tps is not None and base_tps_seq:
                    bmean = statistics.mean(base_tps_seq)
                    if bmean > 0:
                        delta_pct = round(((mean_tps - bmean) / bmean) * 100.0, 2)

                # Parity vs baseline on greedy outputs
                cand_texts = [t["output_text"] for t in trials]
                cand_shas = [t["output_sha256"] for t in trials]
                if is_base:
                    exact_pct = 100.0
                    cer = 0.0
                    parity_ok = True
                    parity_status = "BASELINE"
                elif any(base_texts) and any(cand_texts):
                    matches = sum(1 for a, b in zip(base_shas, cand_shas) if a and a == b)
                    exact_pct = round((matches / max(1, len(base_shas))) * 100.0, 1)
                    cer = round(_compute_char_error_rate(base_texts, cand_texts), 5)
                    parity_ok = cer <= float(max_cer)
                    parity_status = (
                        "EXACT"
                        if exact_pct == 100.0
                        else ("PASS_CER" if parity_ok else "PARITY_FAIL")
                    )
                else:
                    exact_pct = None
                    cer = None
                    parity_ok = True
                    parity_status = "UNMEASURED"

                swap_ok = bool(allow_swap or max_swap <= 0.0)
                eligible = bool(parity_ok and swap_ok and mean_tps is not None)
                arm_summaries.append(
                    {
                        "arm": name,
                        "is_baseline": is_base,
                        "decode_tps": mean_tps,
                        "delta_vs_base_pct": delta_pct,
                        "p_perm": p_perm,
                        "ttft_p50_ms": med_ttft,
                        "j_per_tok": mean_jpt,
                        "peak_vram_mib": peak_vram,
                        "max_vm_swap_kb": max_swap,
                        "exact_match_pct": exact_pct,
                        "cer": cer,
                        "parity_status": parity_status,
                        "eligible": eligible,
                        "void_reasons": (
                            ([] if parity_ok else [f"CER {cer} > max_cer {max_cer}"])
                            + ([] if swap_ok else [f"VmSwap {max_swap} kB > 0"])
                        ),
                    }
                )

            elig = [a for a in arm_summaries if a["eligible"] and a["decode_tps"] is not None]
            winner = max(elig, key=lambda x: float(x["decode_tps"]))["arm"] if elig else None
            context_results.append(
                {
                    "context_tokens": ctx_len,
                    "pairs": int(pairs),
                    "prompt_sha256_prefix": pair_prompt_hashes[0] if pair_prompt_hashes else "",
                    "winner": winner,
                    "arms": arm_summaries,
                }
            )

    if runner_fn is None:
        with TelemetrySampler(interval_ms=float(telemetry_interval_ms)) as sampler:
            _run_all(sampler.samples)
            telemetry_samples = list(sampler.samples)
    else:
        _run_all(telemetry_samples)

    return {
        "schema_version": SHOOTOUT_SCHEMA_VERSION,
        "baseline_arm": base_name,
        "arms": arm_names,
        "contexts": ctx_list,
        "pairs": int(pairs),
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "seed": int(seed),
        "max_cer": float(max_cer),
        "allow_swap": bool(allow_swap),
        "telemetry_sample_count": len(telemetry_samples),
        "results": context_results,
    }


def shootout_to_json(report: Mapping[str, Any]) -> str:
    """Serialize shootout report to strict finite JSON."""
    return json.dumps(report, indent=2, allow_nan=False) + "\n"


def render_shootout_markdown(report: Mapping[str, Any]) -> str:
    """Render publication-ready Markdown shootout report (zero em/en-dashes)."""
    lines = [
        "# Rooflab Cross-Engine Shootout Report",
        "",
        f"- Baseline arm: `{report['baseline_arm']}` | Pairs per context: `{report['pairs']}` (counterbalanced AB/BA) | `max_tokens={report['max_tokens']}` | `temp={report['temperature']}` | `max_cer={report['max_cer']}`",
        "",
        "| Context | Arm | Decode (tok/s) | Delta vs Base | p_perm | TTFT p50 (ms) | J/tok | Peak VRAM (MiB) | VmSwap (kB) | Parity |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for ctx_row in report.get("results") or []:
        ctx_lbl = f"{ctx_row['context_tokens']}"
        for a in ctx_row.get("arms") or []:
            tps_s = f"{a['decode_tps']:.2f}" if a.get("decode_tps") is not None else "n/a"
            d_s = "BASE" if a.get("is_baseline") else (f"{a['delta_vs_base_pct']:+.2f}%" if a.get("delta_vs_base_pct") is not None else "n/a")
            p_s = f"{a['p_perm']:.4f}" if a.get("p_perm") is not None else "-"
            ttft_s = f"{a['ttft_p50_ms']:.1f}" if a.get("ttft_p50_ms") is not None else "n/a"
            j_s = f"{a['j_per_tok']:.3f}" if a.get("j_per_tok") is not None else "n/a"
            v_s = f"{a['peak_vram_mib']:.0f}" if a.get("peak_vram_mib") is not None else "n/a"
            sw_s = f"{a['max_vm_swap_kb']:.0f}"
            par_s = str(a.get("parity_status") or "?")
            if a.get("cer") is not None and not a.get("is_baseline"):
                par_s = f"{par_s} (CER {a['cer']:.4f})"
            if not a.get("eligible"):
                par_s = f"VOID: {par_s}"
            arm_lbl = f"**{a['arm']}**" if a["arm"] == ctx_row.get("winner") else a["arm"]
            lines.append(
                f"| `{ctx_lbl}` | {arm_lbl} | `{tps_s}` | `{d_s}` | `{p_s}` | `{ttft_s}` | `{j_s}` | `{v_s}` | `{sw_s}` | {par_s} |"
            )
    lines.append("")
    return "\n".join(lines)


def render_shootout_svg(report: Mapping[str, Any]) -> str:
    """Render a clean zero-dependency publication SVG grouped bar chart."""
    results = list(report.get("results") or [])
    arm_names = list(report.get("arms") or [])
    palette = ["#38BDF8", "#10B981", "#F59E0B", "#F43F5E", "#A78BFA"]

    width = 960
    height = 500
    pad_l, pad_r, pad_t, pad_b = 82, 40, 86, 84
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    max_tps = 1.0
    for r in results:
        for a in r.get("arms") or []:
            v = _finite_float(a.get("decode_tps"))
            if v is not None and v > max_tps:
                max_tps = v
    y_max = max_tps * 1.18

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="#0F172A"/>',
        '<text x="40" y="38" fill="#F8FAFC" font-family="sans-serif" font-size="20" font-weight="700">Rooflab Cross-Engine Shootout (Counterbalanced AB/BA)</text>',
        f'<text x="40" y="60" fill="#94A3B8" font-family="sans-serif" font-size="12">Baseline: {_clean_ascii(report.get("baseline_arm"))} | Pairs={report.get("pairs")} | max_cer={report.get("max_cer")} | VmSwap=0 enforced</text>',
    ]

    # Grid lines
    for i in range(5):
        frac = i / 4.0
        y = pad_t + plot_h * (1.0 - frac)
        val = y_max * frac
        svg.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" stroke="#1E293B" stroke-width="1"/>')
        svg.append(f'<text x="{pad_l - 10}" y="{y + 4:.1f}" text-anchor="end" fill="#94A3B8" font-family="sans-serif" font-size="11">{val:.0f}</text>')

    # Grouped bars
    n_groups = max(1, len(results))
    n_arms = max(1, len(arm_names))
    group_w = plot_w / n_groups
    bar_area = group_w * 0.68
    bar_w = bar_area / n_arms

    for g_idx, r in enumerate(results):
        gx = pad_l + g_idx * group_w + (group_w - bar_area) / 2.0
        ctx_lbl = f"{r['context_tokens']} ctx"
        svg.append(
            f'<text x="{gx + bar_area / 2.0:.1f}" y="{pad_t + plot_h + 24}" text-anchor="middle" fill="#E2E8F0" font-family="sans-serif" font-size="13" font-weight="600">{ctx_lbl}</text>'
        )
        by_arm = {a["arm"]: a for a in r.get("arms") or []}
        for a_idx, aname in enumerate(arm_names):
            a = by_arm.get(aname) or {}
            v = _finite_float(a.get("decode_tps")) or 0.0
            bh = (v / y_max) * plot_h
            bx = gx + a_idx * bar_w + 2
            by = pad_t + plot_h - bh
            color = palette[a_idx % len(palette)]
            opacity = "1.0" if a.get("eligible", True) else "0.35"
            svg.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{max(4.0, bar_w - 4):.1f}" height="{max(1.0, bh):.1f}" rx="3" fill="{color}" fill-opacity="{opacity}"/>'
            )
            lbl = f"{v:.1f}" if a.get("eligible", True) else f"{v:.1f} VOID"
            svg.append(
                f'<text x="{bx + (bar_w - 4) / 2.0:.1f}" y="{max(pad_t + 12, by - 6):.1f}" text-anchor="middle" fill="#F8FAFC" font-family="sans-serif" font-size="11" font-weight="600">{lbl}</text>'
            )

    # Legend
    lx = pad_l
    ly = height - 24
    for a_idx, aname in enumerate(arm_names):
        color = palette[a_idx % len(palette)]
        svg.append(f'<rect x="{lx}" y="{ly - 10}" width="12" height="12" rx="2" fill="{color}"/>')
        svg.append(f'<text x="{lx + 18}" y="{ly}" fill="#E2E8F0" font-family="sans-serif" font-size="12">{_clean_ascii(aname)}</text>')
        lx += 120 + len(aname) * 6

    svg.append("</svg>\n")
    return "\n".join(svg)


def write_shootout_artifacts(report: Mapping[str, Any], out_dir: str | Path) -> dict[str, str]:
    """Write JSON receipt, Markdown table, and zero-dep SVG chart into `out_dir`."""
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    p_json = od / "shootout_receipt.json"
    p_md = od / "shootout_report.md"
    p_svg = od / "shootout_chart.svg"
    p_json.write_text(shootout_to_json(report), encoding="utf-8")
    p_md.write_text(render_shootout_markdown(report), encoding="utf-8")
    p_svg.write_text(render_shootout_svg(report), encoding="utf-8")
    return {"json": str(p_json), "markdown": str(p_md), "svg": str(p_svg)}


SHOOTOUT_ENGINE_PRESETS: dict[str, tuple[str, ...]] = {
    "ampere-gguf-3way": ("llamacpp", "llamampere", "decodrs"),
    "gguf-2way-decodrs": ("llamacpp", "decodrs"),
    "gguf-2way-llamampere": ("llamacpp", "llamampere"),
}


def build_shootout_arm_plan(
    model: str | Path,
    *,
    engines: Sequence[str] | str = "ampere-gguf-3way",
    host: str = "127.0.0.1",
    base_port: int = 8080,
    ctx_size: int = 8192,
    kv_dtype: str = "f16",
    parallel: int = 1,
) -> dict[str, Any]:
    """Build apples-to-apples OpenAI shootout arm specs + launch commands for GGUF engines.

    Enforces identical context length, lossless KV dtype (TVD=0 default), and parallel slots
    across `llamacpp`, `llamampere`, and `decodrs` endpoints.
    """
    from .engine_adapters import get_engine_adapter

    if isinstance(engines, str):
        if engines in SHOOTOUT_ENGINE_PRESETS:
            engine_list = list(SHOOTOUT_ENGINE_PRESETS[engines])
        else:
            engine_list = [e.strip() for e in engines.split(",") if e.strip()]
    else:
        engine_list = [str(e).strip() for e in engines if str(e).strip()]
    if len(engine_list) < 2:
        raise ValueError("build_shootout_arm_plan requires at least 2 engines")

    arms: list[dict[str, Any]] = []
    plan = {
        "ctx_size": int(ctx_size),
        "kv_dtype": str(kv_dtype),
        "parallel": int(parallel),
    }
    for idx, eng in enumerate(engine_list):
        adapter = get_engine_adapter(eng)
        port = int(base_port) + idx
        url = f"http://{_clean_ascii(host)}:{port}/v1"
        launch_cmd = adapter.render_launch_cmd(model, plan, host=host, port=port)
        arms.append(
            {
                "name": adapter.name,
                "engine": adapter.name,
                "url": url,
                "port": port,
                "arm_cli_arg": f"{adapter.name}={url}",
                "launch_cmd": launch_cmd,
            }
        )
    cli_args = " ".join(f"--arm {a['arm_cli_arg']}" for a in arms)
    return {
        "model": str(model),
        "ctx_size": int(ctx_size),
        "kv_dtype": str(kv_dtype),
        "parallel": int(parallel),
        "arms": arms,
        "shootout_cli_cmd": f"rooflab shootout {cli_args} --contexts 1024,{int(ctx_size)} --pairs 6 --max-cer 0.02",
    }
