"""Pure-stdlib unit tests for shareable Markdown proof cards (`rooflab card --md`)."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

import rooflab
from rooflab.card_md import render_markdown_card, write_markdown_card

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _sample_bench_api_report(*, swap_kb: int = 0) -> dict:
    return {
        "schema_version": "1.0.0",
        "timestamp_utc": "2026-12-25T19:00:00Z",
        "model": "Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS",
        "hardware": "NVIDIA RTX 3090",
        "topology": "discrete_cuda",
        "url": "http://127.0.0.1:8080/v1",
        "engine": "llamacpp",
        "provenance": "MEAS",
        "pct_silicon_ceiling": 84.2,
        "memory": {
            "poller_source": "nvml",
            "peak_vram_mib": 11840.0,
            "vram_cap_mib": 24576.0,
            "min_free_vram_mib": 12736.0,
            "vm_swap_kb": swap_kb,
        },
        "levels": [
            {
                "concurrency": 1,
                "per_stream_decode_tps": 86.4,
                "aggregate_tps": 86.4,
                "ttft_p50_ms": 42.0,
                "itl_p50_ms": 11.5,
                "itl_p95_ms": 12.2,
                "requests_ok": 8,
                "requests_total": 8,
                "scaling_vs_c1": 1.0,
            }
        ],
        "roofline_verdict": {
            "verdict": "MEMORY_BW_BOUND",
            "reason": "Decode hits 84.2% of RTX 3090 P2 STREAM bandwidth",
        },
    }


def _sample_compare_report(*, void: bool = False) -> dict:
    return {
        "schema_version": "1.0.0",
        "timestamp_utc": "2026-12-25T19:05:00Z",
        "void": void,
        "void_reasons": ["Host swap exceeded 0 kB on Arm B"] if void else [],
        "verdict": "VOID" if void else "WIN_B",
        "winner_label": "VOID" if void else "Nagi E18c",
        "arms": {
            "a": {"label": "Unsloth UD-IQ2_XXS", "hardware": "RTX 3090", "schema": "bench-api", "engine": "llamacpp", "provenance": "MEAS"},
            "b": {"label": "Nagi E18c", "hardware": "RTX 3090", "schema": "bench-api", "engine": "llamacpp", "provenance": "MEAS"},
        },
        "metrics": [
            {"key": "tg_tps", "label": "Decode tg", "unit": "t/s", "val_a": 84.0, "val_b": 86.4, "delta_pct": 2.86},
            {"key": "pp_tps", "label": "Prefill pp", "unit": "t/s", "val_a": 1240.0, "val_b": 1275.0, "delta_pct": 2.82},
            {"key": "peak_vram_mib", "label": "Peak VRAM", "unit": "MiB", "val_a": 11850.0, "val_b": 11840.0, "delta_pct": -0.08},
            {"key": "vm_swap_kb", "label": "VmSwap", "unit": "kB", "val_a": 0.0, "val_b": 64.0 if void else 0.0, "delta_pct": 0.0},
            {"key": "pct_silicon_ceiling", "label": "Silicon Ceiling", "unit": "%", "val_a": 81.9, "val_b": 84.2, "delta_pct": 2.81},
        ],
        "primary_stats": {
            "paired_student_t": {
                "mean_delta_pct": 2.86,
                "ci95_low_pct": 2.10,
                "ci95_high_pct": 3.62,
                "p_value": 0.0012,
            }
        },
    }


def _sample_fit_report() -> dict:
    return {
        "schema_version": "1.0.0",
        "timestamp_utc": "2026-12-25T19:10:00Z",
        "kv_dtype": "q8_0",
        "hardware": {
            "name": "NVIDIA RTX 3090 (24 GiB)",
            "topology": "discrete_cuda",
            "provenance": "MEAS/B",
            "vram_usable_mib": 23000.0,
        },
        "counts": {"total": 2, "runnable": 2},
        "recommendations": {
            "fastest_runnable": "Nagi-IQ2_XXS",
            "largest_runnable": "Nagi-IQ2_XXS",
        },
        "models": [
            {
                "model_name": "Nagi-IQ2_XXS",
                "placement_mode": "ALL_GPU",
                "vram_used_mib": 11240.0,
                "max_safe_ctx": 65536,
                "pred_tg_tps": 84.5,
                "pred_pp_tps": 1350.0,
                "pct_silicon_ceiling": 88.0,
                "recommended_engine": "llamacpp",
            },
            {
                "model_name": "Unsloth-UD-IQ2_XXS",
                "placement_mode": "ALL_GPU",
                "vram_used_mib": 11244.0,
                "max_safe_ctx": 65536,
                "pred_tg_tps": 84.4,
                "pred_pp_tps": 1345.0,
                "pct_silicon_ceiling": 87.9,
                "recommended_engine": "llamacpp",
            },
        ],
    }


class TestMarkdownCard(unittest.TestCase):
    def test_bench_api_markdown_card_and_lazy_exports(self) -> None:
        self.assertIs(rooflab.render_markdown_card, render_markdown_card)
        self.assertIs(rooflab.write_markdown_card, write_markdown_card)

        md = render_markdown_card(
            _sample_bench_api_report(),
            command="uvx rooflab bench-api --url http://127.0.0.1:8080/v1 --out api.json",
            image_url="assets/scorecard.svg",
        )
        self.assertIn("### rooflab Scorecard: Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS [MEAS/B]", md)
        self.assertIn("![rooflab scorecard: Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS](assets/scorecard.svg)", md)
        self.assertIn("`86.4 t/s`", md)
        self.assertIn("`84.2%`", md)
        self.assertIn("Verified with [rooflab](https://github.com/scientist42-lab/rooflab)", md)
        self.assertIn("**Reproduce:** `uvx rooflab bench-api", md)
        self.assertNotIn("\u2014", md)
        self.assertNotIn("\u2013", md)

    def test_compare_and_void_suppression(self) -> None:
        md_ok = render_markdown_card(_sample_compare_report(void=False))
        self.assertIn("[MEAS/B]", md_ok)
        self.assertIn("| Decode tg | `84.00 t/s` | `86.40 t/s` | `+2.86%` |", md_ok)
        self.assertIn("Paired t: +2.86%", md_ok)

        md_void = render_markdown_card(_sample_compare_report(void=True))
        self.assertIn("[VOID]", md_void)
        self.assertIn("> **VOID:**", md_void)
        self.assertIn("| Decode tg | `84.00 t/s` | `86.40 t/s` | `VOID` |", md_void)
        self.assertNotIn("+2.86%", md_void)

        md_swap_void = render_markdown_card(_sample_bench_api_report(swap_kb=128))
        self.assertIn("[VOID]", md_swap_void)
        self.assertIn("`VOID`", md_swap_void)

    def test_fit_markdown_card_includes_model_table(self) -> None:
        md = render_markdown_card(_sample_fit_report())
        self.assertIn("[EST]", md)
        self.assertIn("| Model | Placement | VRAM (MiB) | Safe Ctx | Pred tg (t/s) |", md)
        self.assertIn("| Nagi-IQ2_XXS | `ALL_GPU` | `11240` | `65536` | `84.5` |", md)
        self.assertIn("| Unsloth-UD-IQ2_XXS | `ALL_GPU` | `11244` | `65536` | `84.4` |", md)

    def test_sanitization_and_image_url_validation(self) -> None:
        rep = _sample_bench_api_report()
        rep["model"] = "Bad | Model\nName \u2014 with dashes"
        rep["roofline_verdict"]["reason"] = "Reason | with pipe"
        md = render_markdown_card(rep)
        self.assertIn("### rooflab Scorecard: Bad | Model Name - with dashes [MEAS/B]", md)
        self.assertNotIn("\u2014", md)
        self.assertNotIn("\u2013", md)

        fit_live = _sample_fit_report()
        fit_live["models"][0].pop("vram_used_mib")
        fit_live["models"][0]["est_primary_mem_mib"] = 3227.0
        fit_live["models"][0].pop("pred_pp_tps")
        fit_live["models"][0]["pred_pp512_tps"] = 14300.5
        fit_live["models"][0]["quant"] = "Q8_0"
        fit_live["models"][1]["model_name"] = "Pipe | Model"
        md_live = render_markdown_card(fit_live)
        self.assertIn("| Nagi-IQ2_XXS (Q8_0) | `ALL_GPU` | `3227` | `65536` | `84.5` |", md_live)
        self.assertIn("| Pipe \\| Model | `ALL_GPU` |", md_live)
        self.assertIn("`3227 MiB`", md_live)
        self.assertIn("`14300 t/s`", md_live)

        with self.assertRaises(ValueError):
            render_markdown_card(rep, image_url="javascript:alert(1)")
        with self.assertRaises(ValueError):
            render_markdown_card(rep, image_url="https://example.com/a b.svg")

    def test_write_markdown_card_atomic_and_refuses_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = pathlib.Path(tmp)
            out_md = tmp_dir / "proof.md"
            written = write_markdown_card(_sample_fit_report(), out_md, title="RTX 3090 Fit")
            self.assertEqual(written, out_md)
            txt = out_md.read_text(encoding="utf-8")
            self.assertIn("RTX 3090 Fit", txt)

            victim = tmp_dir / "victim.md"
            victim.write_text("do-not-overwrite", encoding="utf-8")
            sym = tmp_dir / "link.md"
            try:
                sym.symlink_to(victim)
            except (OSError, NotImplementedError):
                return
            with self.assertRaises(OSError):
                write_markdown_card(_sample_fit_report(), sym)
            self.assertEqual(victim.read_text(encoding="utf-8"), "do-not-overwrite")

    def test_cli_card_md_without_numpy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = pathlib.Path(tmp)
            rep_path = tmp_dir / "compare.json"
            out_path = tmp_dir / "card.md"
            rep_path.write_text(json.dumps(_sample_compare_report(void=False)), encoding="utf-8")

            script = (
                "import io, sys\n"
                "from contextlib import redirect_stdout\n"
                "sys.modules['numpy'] = None\n"
                "from rooflab.cli import main\n"
                "buf = io.StringIO()\n"
                "with redirect_stdout(buf):\n"
                f"    rc1 = main(['card', {str(rep_path)!r}, '--md', '--command', 'uvx rooflab compare a.json b.json'])\n"
                "assert rc1 == 0, rc1\n"
                "out1 = buf.getvalue()\n"
                "assert 'Verified with [rooflab]' in out1 and '+2.86%' in out1, out1\n"
                f"rc2 = main(['card', {str(rep_path)!r}, '--md', '--out', {str(out_path)!r}, '--image-url', 'https://example.com/c.svg'])\n"
                "assert rc2 == 0, rc2\n"
                "print('CARD_MD_CLI_OK')\n"
            )
            env = dict(os.environ)
            env["PYTHONPATH"] = str(REPO_ROOT)
            proc = subprocess.run(
                [sys.executable, "-B", "-c", script],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            self.assertIn("CARD_MD_CLI_OK", proc.stdout)
            file_txt = out_path.read_text(encoding="utf-8")
            self.assertIn("![rooflab scorecard:", file_txt)
            self.assertIn("https://example.com/c.svg", file_txt)


if __name__ == "__main__":
    unittest.main()
