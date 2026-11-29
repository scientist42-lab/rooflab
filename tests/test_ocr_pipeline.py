"""Pure-CPU unit tests for orion_opt_lab.ocr_pipeline (`rooflab ocr-bench`)."""

from __future__ import annotations

import contextlib
import http.server
import io
import json
import math
import os
import struct
import sys
import tempfile
import threading
import time
import unittest
import zlib
from pathlib import Path
from typing import Any
from unittest import mock

from orion_opt_lab.card import render_svg_card
from orion_opt_lab.compare import compare_runs
from orion_opt_lab.ocr_pipeline import (
    OCR_BENCH_SCHEMA_VERSION,
    OCR_PROMPT_PRESETS,
    OCR_VERDICTS,
    OcrLevelSummary,
    PageSource,
    PreparedPage,
    PrefetchPageQueue,
    build_ocr_bench_parser,
    classify_ocr_verdict,
    compute_ocr_parity,
    compute_vision_tokens_est,
    detect_repeat_loop,
    generate_synthetic_ocr_png,
    load_ocr_pages,
    ocr_bench_to_json,
    preprocess_page,
    render_ocr_bench_table,
    run_ocr_bench,
    run_ocr_bench_cli,
    run_ocr_bench_demo,
    trim_image_margins,
)


def _parse_png_chunks_strict(png_bytes: bytes) -> tuple[int, int, list[str]]:
    if not png_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        raise AssertionError("Missing PNG magic signature")
    pos = 8
    chunks: list[str] = []
    width = 0
    height = 0
    while pos + 8 <= len(png_bytes):
        length, ctype = struct.unpack(">I4s", png_bytes[pos : pos + 8])
        end_pos = pos + 12 + length
        if end_pos > len(png_bytes):
            raise AssertionError(f"Truncated PNG chunk at {pos}")
        payload = png_bytes[pos + 8 : pos + 8 + length]
        expected_crc = struct.unpack(">I", png_bytes[pos + 8 + length : end_pos])[0]
        actual_crc = (zlib.crc32(payload, zlib.crc32(ctype)) & 0xFFFFFFFF)
        if actual_crc != expected_crc:
            raise AssertionError(f"CRC mismatch in {ctype!r}: {actual_crc:#x} != {expected_crc:#x}")
        cname = ctype.decode("ascii")
        chunks.append(cname)
        if cname == "IHDR":
            width, height = struct.unpack(">II", payload[:8])
        pos = end_pos
        if cname == "IEND":
            break
    if pos != len(png_bytes):
        raise AssertionError(f"Trailing bytes after IEND: {len(png_bytes) - pos}")
    return width, height, chunks


def _ref_dp_levenshtein(a: Any, b: Any) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


class TestOcrPipeline(unittest.TestCase):
    def test_synthetic_png_crc_zero_deps_and_vision_tokens(self) -> None:
        with mock.patch.dict(sys.modules, {"numpy": None, "PIL": None, "pypdfium2": None}):
            png0 = generate_synthetic_ocr_png(0, width=1024, height=1408)
            png0_repeat = generate_synthetic_ocr_png(0, width=1024, height=1408)
            png1 = generate_synthetic_ocr_png(1, width=1024, height=1408)

            self.assertEqual(png0, png0_repeat)
            self.assertNotEqual(png0, png1)

            w, h, chunks = _parse_png_chunks_strict(png0)
            self.assertEqual((w, h), (1024, 1408))
            self.assertEqual(chunks, ["IHDR", "IDAT", "IEND"])
            for forbidden in ("tEXt", "iTXt", "zTXt", "eXIf"):
                self.assertNotIn(forbidden, chunks)

            # 28px patch grid calculation: ceil(1024/28)=37, ceil(1408/28)=51 -> 1887
            self.assertEqual(compute_vision_tokens_est(1024, 1408, patch_align=28), 1887)
            self.assertEqual(compute_vision_tokens_est(280, 560, patch_align=28), 200)
            self.assertEqual(compute_vision_tokens_est(29, 29, patch_align=28), 4)

            # Graceful margin trim fallback when PIL unavailable
            trimmed_bytes, orig_sz, new_sz, did_trim = trim_image_margins(png0)
            self.assertFalse(did_trim)
            self.assertEqual(orig_sz, (1024, 1408))
            self.assertEqual(new_sz, (1024, 1408))
            self.assertEqual(trimmed_bytes, png0)

            # Preprocess synthetic page completely without PIL/numpy
            pages = load_ocr_pages(None, num_pages=2, width=1024, height=1408)
            prep = preprocess_page(pages[0], trim_margins=True, patch_align=28)
            self.assertEqual(prep.vision_tokens_est, 1887)
            self.assertEqual((prep.aligned_width, prep.aligned_height), (1036, 1428))
            self.assertTrue(prep.data_url.startswith("data:image/png;base64,"))
            self.assertFalse(prep.trimmed)

    def test_margin_trim_and_loaders_with_optional_pil_and_pdf(self) -> None:
        # Optional PIL test when PIL is available in environment
        pil_image_mod: Any = None
        try:
            from PIL import Image as _pil_img

            pil_image_mod = _pil_img
        except ImportError:
            pil_image_mod = None

        png = generate_synthetic_ocr_png(0, width=560, height=784)
        if pil_image_mod is not None:
            with pil_image_mod.open(io.BytesIO(png)) as im:
                self.assertEqual(im.size, (560, 784))

            trimmed_bytes, orig_sz, new_sz, did_trim = trim_image_margins(
                png,
                min_keep_margin_px=16,
                max_trim_ratio=0.35,
            )
            self.assertTrue(did_trim)
            self.assertEqual(orig_sz, (560, 784))
            self.assertLess(new_sz[0], orig_sz[0])
            self.assertLess(new_sz[1], orig_sz[1])
            self.assertGreaterEqual(new_sz[0], math.ceil(560 * 0.65))
            self.assertGreaterEqual(new_sz[1], math.ceil(784 * 0.65))
            w_t, h_t, chunks_t = _parse_png_chunks_strict(trimmed_bytes)
            self.assertEqual((w_t, h_t), new_sz)
            self.assertEqual(chunks_t[0], "IHDR")

            prep_trim = preprocess_page(
                PageSource(0, "synthetic", "synthetic:0", width=560, height=784),
                trim_margins=True,
                pad_to_patch=True,
                patch_align=28,
            )
            self.assertTrue(prep_trim.trimmed)
            self.assertEqual(prep_trim.proc_width % 28, 0)
            self.assertEqual(prep_trim.proc_height % 28, 0)

        # Directory & image file loader + PDF graceful error when pypdfium2 absent
        with tempfile.TemporaryDirectory() as tmpd:
            tdir = Path(tmpd)
            p_png = tdir / "page_a.png"
            p_png.write_bytes(png)
            p_jpg = tdir / "page_b.jpg"
            p_jpg.write_bytes(
                b"\xff\xd8\xff\xc0\x00\x0b\x08" + struct.pack(">HH", 640, 480) + b"\x01\x01\x11\x00\xff\xd9"
            )
            # Minimal valid WebP VP8X header (width=320, height=240 stored as dim-1)
            p_webp = tdir / "page_c.webp"
            p_webp.write_bytes(
                b"RIFF\x18\x00\x00\x00WEBPVP8X\x0a\x00\x00\x00\x00\x00\x00\x00"
                + (319).to_bytes(3, "little")
                + (239).to_bytes(3, "little")
            )
            p_pdf = tdir / "doc.pdf"
            p_pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")

            loaded_dir = load_ocr_pages(tdir)
            self.assertEqual([p.source_id for p in loaded_dir], ["page_a.png", "page_b.jpg", "page_c.webp"])
            with mock.patch.dict(sys.modules, {"numpy": None, "PIL": None}):
                prep_jpg = preprocess_page(loaded_dir[1], patch_align=28)
                self.assertEqual((prep_jpg.orig_width, prep_jpg.orig_height), (480, 640))
                self.assertEqual(prep_jpg.mime_type, "image/jpeg")
                self.assertEqual(prep_jpg.vision_tokens_est, math.ceil(640 / 28) * math.ceil(480 / 28))
                prep_webp = preprocess_page(loaded_dir[2], patch_align=28)
                self.assertEqual((prep_webp.orig_width, prep_webp.orig_height), (320, 240))
                self.assertEqual(prep_webp.mime_type, "image/webp")

            with mock.patch.dict(sys.modules, {"pypdfium2": None}):
                with self.assertRaises(RuntimeError):
                    load_ocr_pages(p_pdf)

            # Mocked pypdfium2 loader & renderer
            if pil_image_mod is not None:
                class _FakeBitmap:
                    def __init__(self, p_idx: int) -> None:
                        self.p_idx = p_idx

                    def to_pil(self) -> Any:
                        return pil_image_mod.open(io.BytesIO(generate_synthetic_ocr_png(self.p_idx, 280, 392)))

                class _FakePdfPage:
                    def __init__(self, p_idx: int) -> None:
                        self.p_idx = p_idx

                    def render(self, scale: float = 1.0) -> _FakeBitmap:
                        return _FakeBitmap(self.p_idx)

                    def close(self) -> None:
                        return None

                class _FakePdfDoc:
                    def __init__(self, path_str: str) -> None:
                        self.path_str = path_str

                    def __len__(self) -> int:
                        return 2

                    def __getitem__(self, idx: int) -> _FakePdfPage:
                        return _FakePdfPage(idx)

                    def close(self) -> None:
                        return None

                fake_pdfium = type("_FakePdfium", (), {"PdfDocument": _FakePdfDoc})
                with mock.patch.dict(sys.modules, {"pypdfium2": fake_pdfium}):
                    pdf_pages = load_ocr_pages(p_pdf)
                    self.assertEqual([p.source_id for p in pdf_pages], ["doc.pdf#p0", "doc.pdf#p1"])
                    pdf_prep = preprocess_page(pdf_pages[1], patch_align=28)
                    self.assertEqual((pdf_prep.orig_width, pdf_prep.orig_height), (280, 392))
                    self.assertEqual(pdf_prep.vision_tokens_est, 140)

    def test_detect_repeat_loop(self) -> None:
        # Catches pathological HTML cell loops
        hit_td = detect_repeat_loop("<table><tr>" + ("<td></td>" * 15))
        self.assertIsNotNone(hit_td)
        assert hit_td is not None
        self.assertTrue(hit_td["detected"])
        self.assertEqual(hit_td["pattern"], "<td></td>")
        self.assertGreaterEqual(hit_td["repeats"], 15)

        # Catches mid-text loop as well
        hit_mid = detect_repeat_loop("<table>" + ("<td></td>" * 15) + "</table>")
        self.assertIsNotNone(hit_mid)

        # Catches LaTeX \hline loop
        hit_tex = detect_repeat_loop("\\begin{tabular}{|c|}" + ("\\hline " * 14))
        self.assertIsNotNone(hit_tex)
        assert hit_tex is not None
        self.assertIn("hline", hit_tex["pattern"])

        # Catches 12..80 char repeating block
        block = "<tr><td>empty</td></tr>"
        hit_blk = detect_repeat_loop("<table>" + (block * 12))
        self.assertIsNotNone(hit_blk)

        # Below threshold (11 repeats) is not flagged
        self.assertIsNone(detect_repeat_loop("<table>" + ("<td></td>" * 11)))

        # Normal 20-row HTML table is ignored
        normal_html = "<table>" + "".join(
            f"<tr><td>Row {i}</td><td>{i * 1.25:.2f}</td><td>OK</td></tr>"
            for i in range(20)
        ) + "</table>"
        self.assertIsNone(detect_repeat_loop(normal_html))

        # Wide 20-column Markdown pipe table and horizontal dividers are ignored
        wide_md = (
            "| " + " | ".join(f"Col{i}" for i in range(20)) + " |\n"
            + "|---" * 20 + "|\n"
            + "| " + " | ".join(f"v{i}" for i in range(20)) + " |\n"
            + "-" * 80 + "\n"
            + "=" * 80 + "\n"
        )
        self.assertIsNone(detect_repeat_loop(wide_md))

    def test_compute_ocr_parity_and_levenshtein(self) -> None:
        from orion_opt_lab.ocr_pipeline import _levenshtein

        # Exactness check of Myers Levenshtein vs reference DP
        for a, b in [
            ("", ""),
            ("abc", ""),
            ("kitten", "sitting"),
            ("<table><tr><td>1</td></tr></table>", "<table><tr><th>1</th></tr></table>"),
            ("a b c d e", "a x c y e z"),
        ]:
            self.assertEqual(_levenshtein(a, b), _ref_dp_levenshtein(a, b))

        baseline = [
            (
                "# Invoice 1\n"
                "<table><tr><th>Item</th><th>Qty</th></tr>"
                "<tr><td>GPU</td><td>4</td></tr></table>\n"
                "$$E = mc^2$$"
            ),
            (
                "| Metric | Value |\n| --- | --- |\n| Speed | 42.1 |\n"
                "Inline $\\alpha + \\beta = \\gamma$."
            ),
        ]

        # 1. Exact lossless match -> 0.0% CER/WER, 1.0 table & LaTeX match
        res_ok = compute_ocr_parity(baseline, baseline, max_cer_pct=0.0)
        self.assertTrue(res_ok["parity_passed"])
        self.assertEqual(res_ok["cer_pct"], 0.0)
        self.assertEqual(res_ok["wer_pct"], 0.0)
        self.assertEqual(res_ok["exact_match_ratio"], 1.0)
        self.assertEqual(res_ok["table_structure_match_ratio"], 1.0)
        self.assertEqual(res_ok["latex_block_match_ratio"], 1.0)

        # 2. Single character error -> PARITY_FAIL under strict max_cer_pct=0.0
        bad_cand = [baseline[0].replace("GPU", "CPU"), baseline[1]]
        res_fail = compute_ocr_parity(bad_cand, baseline, max_cer_pct=0.0)
        self.assertFalse(res_fail["parity_passed"])
        self.assertGreater(res_fail["mean_cer_pct"], 0.0)
        self.assertLess(res_fail["exact_match_ratio"], 1.0)
        self.assertEqual(res_fail["table_structure_match_ratio"], 1.0)

        v_fail = classify_ocr_verdict(
            [
                OcrLevelSummary(
                    concurrency=1, requests_total=2, requests_ok=2, requests_failed=0,
                    level_wall_s=1.0, total_output_tokens=100, pages_per_min=120.0,
                    sec_per_page_p50=0.5, sec_per_page_p95=0.5, render_ms_p50=1.0,
                    preprocess_ms_p50=1.0, queue_wait_ms_p50=0.1, gpu_idle_gap_p50_ms=0.1,
                    ttft_p50_ms=20.0, ttft_p95_ms=22.0, itl_p50_ms=5.0, itl_p95_ms=6.0,
                    itl_p99_ms=6.5, decode_tps=200.0, per_stream_decode_tps=200.0,
                    aggregate_tps=200.0, step_cycle_p50_ms=5.0, step_cycle_p95_ms=6.0,
                    speculative_burst_detected=False, vision_tokens_mean=1887.0, loop_aborts=0,
                )
            ],
            {"min_free_vram_mib": 2000.0},
            parity=res_fail,
        )
        self.assertEqual(v_fail["verdict"], "PARITY_FAIL")
        self.assertTrue(v_fail["void"])

        # 3. Relaxed CER threshold (e.g., 5.0%) passes small diff, while table/LaTeX mismatch tracked
        res_tol = compute_ocr_parity(bad_cand, baseline, max_cer_pct=5.0)
        self.assertTrue(res_tol["parity_passed"])

        struct_bad = [
            baseline[0].replace("<td>4</td>", "").replace("E = mc^2", "E = mc^3"),
            "| Metric | Value | Extra |\n| --- | --- | --- |\n| Speed | 42.1 | x |\n",
        ]
        res_struct = compute_ocr_parity(struct_bad, baseline, max_cer_pct=50.0)
        self.assertEqual(res_struct["table_structure_match_ratio"], 0.0)
        self.assertEqual(res_struct["latex_block_match_ratio"], 0.0)

    def test_prefetch_queue_timing_and_cpu_prefetch_starved(self) -> None:
        sources = load_ocr_pages(None, num_pages=4, width=112, height=112)

        def _fast_prepare(src: PageSource) -> PreparedPage:
            return preprocess_page(
                src,
                patch_align=28,
                render_hook=lambda s: (time.sleep(0.002), generate_synthetic_ocr_png(s.page_idx, s.width, s.height))[1],
            )

        def _slow_prepare(src: PageSource) -> PreparedPage:
            return preprocess_page(
                src,
                patch_align=28,
                render_hook=lambda s: (time.sleep(0.045), generate_synthetic_ocr_png(s.page_idx, s.width, s.height))[1],
            )

        # 1. Well-fed prefetch=4 pipeline keeps GPU idle gap tiny
        with PrefetchPageQueue(sources, prefetch=4, prepare_fn=_fast_prepare) as pq_fast:
            for _prep in pq_fast:
                time.sleep(0.025)
            fast_summary = pq_fast.summary()
        self.assertEqual(fast_summary["pages_dequeued"], 4.0)
        self.assertLess(fast_summary["gpu_idle_gap_p50_ms"], 8.0)

        # 2. Starved prefetch=0 / slow CPU render exposes CPU_PREFETCH_STARVED
        with PrefetchPageQueue(sources, prefetch=0, prepare_fn=_slow_prepare) as pq_slow:
            for _prep in pq_slow:
                time.sleep(0.005)
            slow_rows = pq_slow.timings()
            slow_summary = pq_slow.summary()

        self.assertEqual(len(slow_rows), 4)
        self.assertGreaterEqual(slow_summary["render_ms_p50"], 40.0)
        self.assertGreaterEqual(slow_summary["queue_wait_ms_p50"], 40.0)
        self.assertGreaterEqual(slow_summary["gpu_idle_gap_p50_ms"], 40.0)

        starved_lvl = OcrLevelSummary(
            concurrency=1, requests_total=4, requests_ok=4, requests_failed=0,
            level_wall_s=0.2, total_output_tokens=64, pages_per_min=1200.0,
            sec_per_page_p50=0.05, sec_per_page_p95=0.055,
            render_ms_p50=slow_summary["render_ms_p50"],
            preprocess_ms_p50=slow_summary["preprocess_ms_p50"],
            queue_wait_ms_p50=slow_summary["queue_wait_ms_p50"],
            gpu_idle_gap_p50_ms=slow_summary["gpu_idle_gap_p50_ms"],
            ttft_p50_ms=2.0, ttft_p95_ms=3.0, itl_p50_ms=0.5, itl_p95_ms=0.8, itl_p99_ms=0.9,
            decode_tps=200.0, per_stream_decode_tps=200.0, aggregate_tps=320.0,
            step_cycle_p50_ms=0.5, step_cycle_p95_ms=0.8, speculative_burst_detected=False,
            vision_tokens_mean=16.0, loop_aborts=0,
        )
        verdict = classify_ocr_verdict([starved_lvl], {"min_free_vram_mib": 2000.0})
        self.assertEqual(verdict["verdict"], "CPU_PREFETCH_STARVED")

    def test_classifier_all_verdicts_and_security_guards(self) -> None:
        base_lv = OcrLevelSummary(
            concurrency=1, requests_total=4, requests_ok=4, requests_failed=0,
            level_wall_s=4.0, total_output_tokens=400, pages_per_min=60.0,
            sec_per_page_p50=1.0, sec_per_page_p95=1.1, render_ms_p50=5.0,
            preprocess_ms_p50=2.0, queue_wait_ms_p50=0.2, gpu_idle_gap_p50_ms=0.2,
            ttft_p50_ms=50.0, ttft_p95_ms=60.0, itl_p50_ms=10.0, itl_p95_ms=11.0,
            itl_p99_ms=12.0, decode_tps=100.0, per_stream_decode_tps=100.0,
            aggregate_tps=100.0, step_cycle_p50_ms=10.0, step_cycle_p95_ms=11.0,
            speculative_burst_detected=False, vision_tokens_mean=1887.0, loop_aborts=0,
        )

        # SWAP_THRASH_VOID
        v_swap = classify_ocr_verdict([base_lv], {"min_free_vram_mib": 2000.0}, vm_swap_kb=1024)
        self.assertEqual(v_swap["verdict"], "SWAP_THRASH_VOID")
        self.assertTrue(v_swap["void"])

        # KV_OR_GRAPH_CLIFF
        v_cliff = classify_ocr_verdict([base_lv], {"min_free_vram_mib": 80.0})
        self.assertEqual(v_cliff["verdict"], "KV_OR_GRAPH_CLIFF")

        # VISION_PREFILL_BOUND (TTFT >= 50% of page time without concurrency scaling)
        vis_lv = OcrLevelSummary(**{**base_lv.__dict__, "ttft_p50_ms": 650.0, "ttft_p95_ms": 680.0})
        v_vis = classify_ocr_verdict([vis_lv], {"min_free_vram_mib": 2000.0})
        self.assertEqual(v_vis["verdict"], "VISION_PREFILL_BOUND")

        # MEMORY_BW_BOUND (clean C=1 -> C=4 scaling)
        c4_lv = OcrLevelSummary(**{**base_lv.__dict__, "concurrency": 4, "aggregate_tps": 280.0})
        v_mem = classify_ocr_verdict([base_lv, c4_lv], {"min_free_vram_mib": 2000.0})
        self.assertEqual(v_mem["verdict"], "MEMORY_BW_BOUND")

        self.assertEqual(
            set(OCR_VERDICTS),
            {
                "MEMORY_BW_BOUND",
                "VISION_PREFILL_BOUND",
                "CPU_PREFETCH_STARVED",
                "KV_OR_GRAPH_CLIFF",
                "PARITY_FAIL",
                "SWAP_THRASH_VOID",
            },
        )

        # Security / input validation inherited from api_bench
        with self.assertRaises(ValueError):
            run_ocr_bench("http://user:pass@127.0.0.1:8081/v1", poll_memory=False)
        with self.assertRaises(ValueError):
            run_ocr_bench("http://192.0.2.10:8081/v1", api_key="secret", poll_memory=False)
        with self.assertRaises(ValueError):
            run_ocr_bench("http://127.0.0.1:8081/v1", api_key="bad\r\nkey", poll_memory=False)
        with self.assertRaises(ValueError):
            run_ocr_bench("http://127.0.0.1:8081/v1", cache_mode="invalid", poll_memory=False)

    def test_live_http_vision_sse_keepalive_burst_loop_guard_and_parity(self) -> None:
        state_lock = threading.Lock()
        setup_count = 0
        req_count = 0
        seen_payloads: list[dict[str, Any]] = []
        mode = {
            "emit_loop": False,
            "recover_on_temp": False,
            "corrupt_text": False,
        }

        page_texts = [
            "<table><tr><td>Page 0</td><td>100</td></tr></table>\n$$x^2 + y^2 = z^2$$",
            "<table><tr><td>Page 1</td><td>200</td></tr></table>\n$$a^2 + b^2 = c^2$$",
        ]

        class MockVisionSSEHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def setup(self) -> None:
                nonlocal setup_count
                import socket as _sock

                super().setup()
                with contextlib.suppress(OSError):
                    self.request.setsockopt(_sock.IPPROTO_TCP, _sock.TCP_NODELAY, 1)
                with state_lock:
                    setup_count += 1

            def do_GET(self) -> None:
                if self.path.rstrip("/") == "/v1/models":
                    body = json.dumps({"object": "list", "data": [{"id": "mock-chandra-ocr-2"}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()
                    self.wfile.write(body)
                    self.wfile.flush()
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:
                nonlocal req_count
                clen = int(self.headers.get("Content-Length") or "0")
                payload = json.loads(self.rfile.read(clen).decode("utf-8"))
                with state_lock:
                    req_count += 1
                    seen_payloads.append(payload)
                    cur_temp = float(payload.get("temperature", 0.0))
                    emit_loop = mode["emit_loop"] and not (mode["recover_on_temp"] and cur_temp > 0.0)
                    corrupt = mode["corrupt_text"]

                prompt_txt = str(payload["messages"][0]["content"][0]["text"])
                p_idx = 1 if "-p1" in prompt_txt else 0

                if emit_loop:
                    # Stream a stalling loop: 60 x "<td></td>" with 50ms gaps (3.0s+ if not aborted)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    head_ev = f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'content': '<table><tr>'}}]})}\n\n"
                    self.wfile.write(head_ev.encode("utf-8"))
                    self.wfile.flush()
                    for _ in range(60):
                        try:
                            ev = f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'content': '<td></td>'}}]})}\n\n"
                            self.wfile.write(ev.encode("utf-8"))
                            self.wfile.flush()
                            time.sleep(0.05)
                        except OSError:
                            return
                    try:
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except OSError:
                        pass
                    return

                target_txt = page_texts[p_idx]
                if corrupt:
                    target_txt = target_txt.replace("Page", "CORRUPTED")

                # Split into 5 chunks: 3 bursty chunks (<0.5ms), then 25ms verify gap, then 2 chunks + usage/timings
                n = len(target_txt)
                step = max(1, n // 5)
                chunks = [
                    target_txt[0:step],
                    target_txt[step : 2 * step],
                    target_txt[2 * step : 3 * step],
                    target_txt[3 * step : 4 * step],
                    target_txt[4 * step :],
                ]
                part_a = "".join(
                    f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'content': c}}]})}\n\n"
                    for c in chunks[:3]
                ).encode("utf-8")
                tail_ev = {
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 512, "completion_tokens": 5, "total_tokens": 517},
                    "timings": {"predicted_n": 5, "predicted_per_token_ms": 6.5, "prompt_per_token_ms": 0.4},
                }
                part_b = (
                    "".join(
                        f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'content': c}}]})}\n\n"
                        for c in chunks[3:]
                    )
                    + f"data: {json.dumps(tail_ev)}\n\n"
                    + "data: [DONE]\n\n"
                ).encode("utf-8")

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(part_a) + len(part_b)))
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                time.sleep(0.006)
                self.wfile.write(part_a)
                self.wfile.flush()
                time.sleep(0.025)
                self.wfile.write(part_b)
                self.wfile.flush()

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockVisionSSEHandler)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}/v1"

            # A. Cold run + Keep-Alive reuse + speculative burst + exact baseline parity + zero numpy
            with mock.patch.dict(sys.modules, {"numpy": None}):
                rep_ok = run_ocr_bench(
                    url,
                    num_pages=2,
                    width=280,
                    height=392,
                    concurrency=(1,),
                    rounds=1,
                    warmup=1,
                    prefetch=4,
                    cache_mode="cold",
                    prompt_preset="chandra",
                    baseline_pages=page_texts,
                    max_cer_pct=0.0,
                    poll_memory=False,
                )

            # 1 GET /models + 1 warmup POST + 2 page POSTs over 1 Keep-Alive TCP socket!
            self.assertEqual(setup_count, 1)
            self.assertEqual(req_count, 3)
            self.assertEqual(rep_ok["model"], "mock-chandra-ocr-2")
            self.assertEqual(rep_ok["schema_version"], OCR_BENCH_SCHEMA_VERSION)
            self.assertFalse(rep_ok["void"])
            self.assertEqual(rep_ok["parity"]["cer_pct"], 0.0)
            self.assertTrue(rep_ok["parity"]["parity_passed"])
            self.assertEqual(rep_ok["loop_aborts"], 0)

            # Verify multimodal image_url & preset prompt sent
            last_msg = seen_payloads[-1]["messages"][0]["content"]
            self.assertEqual(last_msg[0]["type"], "text")
            self.assertIn(OCR_PROMPT_PRESETS["chandra"], last_msg[0]["text"])
            self.assertEqual(last_msg[1]["type"], "image_url")
            self.assertTrue(last_msg[1]["image_url"]["url"].startswith("data:image/png;base64,"))

            lv0 = rep_ok["levels"][0]
            self.assertTrue(lv0["speculative_burst_detected"])
            self.assertGreaterEqual(lv0["step_cycle_p50_ms"], 20.0)
            self.assertGreater(lv0["pages_per_min"], 0.0)

            tbl = render_ocr_bench_table(rep_ok)
            for line in tbl.splitlines():
                self.assertLessEqual(len(line), 76)
                self.assertNotIn("\u2014", line)
                self.assertNotIn("\u2013", line)

            # B. Corrupted OCR output -> PARITY_FAIL + void=True
            mode["corrupt_text"] = True
            rep_bad = run_ocr_bench(
                url,
                model="mock-chandra-ocr-2",
                num_pages=2,
                width=280,
                height=392,
                concurrency=(1,),
                cache_mode="warm",
                baseline_pages=page_texts,
                max_cer_pct=0.0,
                poll_memory=False,
            )
            self.assertEqual(rep_bad["verdict"], "PARITY_FAIL")
            self.assertTrue(rep_bad["void"])
            self.assertFalse(rep_bad["parity"]["parity_passed"])
            self.assertGreater(rep_bad["parity"]["cer_pct"], 0.0)

            # Verify compare_runs propagates hard VOID from PARITY_FAIL
            cmp_void = compare_runs(rep_ok, rep_bad)
            self.assertTrue(cmp_void["void"])

            # C. Live repeat-loop guard early abort (without retry)
            mode["corrupt_text"] = False
            mode["emit_loop"] = True
            mode["recover_on_temp"] = False
            t_loop0 = time.perf_counter()
            rep_loop = run_ocr_bench(
                url,
                model="mock-chandra-ocr-2",
                num_pages=1,
                width=280,
                height=392,
                concurrency=(1,),
                loop_guard=True,
                retry_on_loop=False,
                poll_memory=False,
            )
            loop_wall = time.perf_counter() - t_loop0
            self.assertLess(loop_wall, 2.5)
            self.assertGreaterEqual(rep_loop["loop_aborts"], 1)
            self.assertLess(rep_loop["pages"][0]["output_tokens"], 40)
            self.assertTrue(rep_loop["pages"][0]["loop_aborted"])

            # D. Repeat-loop guard with retry_on_loop=True retries at temperature=0.05 and recovers
            seen_payloads.clear()
            mode["recover_on_temp"] = True
            rep_rec = run_ocr_bench(
                url,
                model="mock-chandra-ocr-2",
                num_pages=1,
                width=280,
                height=392,
                concurrency=(1,),
                temperature=0.0,
                loop_guard=True,
                retry_on_loop=True,
                baseline_pages=[page_texts[0]],
                max_cer_pct=0.0,
                poll_memory=False,
            )
            self.assertEqual(len(seen_payloads), 2)
            self.assertEqual(seen_payloads[0]["temperature"], 0.0)
            self.assertAlmostEqual(seen_payloads[1]["temperature"], 0.05, places=4)
            self.assertEqual(rep_rec["loop_aborts"], 1)
            self.assertFalse(rep_rec["pages"][0]["loop_aborted"])
            self.assertTrue(rep_rec["pages"][0]["loop_recovered"])
            self.assertTrue(rep_rec["parity"]["parity_passed"])

            # E. CLI --baseline JSON file + PARITY_FAIL returns exit code 2, plus SWAP_THRASH_VOID
            mode["emit_loop"] = False
            mode["recover_on_temp"] = False
            mode["corrupt_text"] = True
            with tempfile.TemporaryDirectory() as tmpd:
                base_json = Path(tmpd) / "baseline.json"
                base_json.write_text(json.dumps({"pages": [{"page_idx": 0, "text": page_texts[0]}]}), encoding="utf-8")
                cli_args = build_ocr_bench_parser().parse_args([
                    "--url", url,
                    "--model", "mock-chandra-ocr-2",
                    "--pages", "1",
                    "--width", "280",
                    "--height", "392",
                    "--concurrency", "1",
                    "--baseline", str(base_json),
                    "--no-mem-poll",
                ])
                cli_buf = io.StringIO()
                with contextlib.redirect_stdout(cli_buf):
                    rc_fail = run_ocr_bench_cli(cli_args)
                self.assertEqual(rc_fail, 2)
                self.assertIn("PARITY_FAIL", cli_buf.getvalue())

            mode["corrupt_text"] = False
            with mock.patch("orion_opt_lab.ocr_pipeline.read_proc_vm_swap_kb", return_value=2048):
                rep_swap = run_ocr_bench(
                    url,
                    model="mock-chandra-ocr-2",
                    num_pages=1,
                    width=280,
                    height=392,
                    concurrency=(1,),
                    poll_memory=False,
                )
            self.assertEqual(rep_swap["verdict"], "SWAP_THRASH_VOID")
            self.assertTrue(rep_swap["void"])
            self.assertEqual(rep_swap["vm_swap_kb"], 2048)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_demo_mode_ascii_table_compare_card_and_cli_hooks(self) -> None:
        with mock.patch.dict(sys.modules, {"numpy": None, "PIL": None, "pypdfium2": None}):
            demo = run_ocr_bench_demo()
            self.assertEqual(demo["schema_version"], OCR_BENCH_SCHEMA_VERSION)
            self.assertEqual(demo["model"], "chandra-ocr-2")
            self.assertFalse(demo["void"])
            self.assertEqual(demo["vm_swap_kb"], 0)
            self.assertEqual(demo["parity"]["cer_pct"], 0.0)
            self.assertTrue(demo["parity"]["parity_passed"])
            self.assertGreater(demo["speedup"]["pages_per_min_x"], 5.0)

            # Strict finite JSON round-trip
            raw_json = ocr_bench_to_json(demo)
            self.assertEqual(json.loads(raw_json)["schema_version"], OCR_BENCH_SCHEMA_VERSION)

            # Table <= 76 cols and zero em/en-dashes
            tbl = render_ocr_bench_table(demo)
            self.assertIn("ROOFLAB OCR BENCH", tbl)
            self.assertIn("chandra-ocr-2", tbl)
            self.assertIn("CER=0.00%", tbl)
            for line in tbl.splitlines():
                self.assertLessEqual(len(line), 76)
                self.assertNotIn("\u2014", line)
                self.assertNotIn("\u2013", line)

            # Compatible with rooflab compare and rooflab card
            cmp_rep = compare_runs(demo["baseline"], demo["optimized"])
            self.assertFalse(cmp_rep["void"])
            self.assertEqual(cmp_rep["verdict"], "B_WINS")
            cmp_metrics = {m["key"]: m for m in cmp_rep["metrics"]}
            self.assertGreater(cmp_metrics["tg_tps"]["delta_pct"], 50.0)
            svg = render_svg_card(demo)
            self.assertIn("<svg", svg)

            # Fresh-process import + demo execution with numpy/PIL/pypdfium2 blocked
            import subprocess

            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    (
                        "import sys, json\n"
                        "sys.modules['numpy'] = None\n"
                        "sys.modules['PIL'] = None\n"
                        "sys.modules['pypdfium2'] = None\n"
                        "from orion_opt_lab.ocr_pipeline import run_ocr_bench_demo, ocr_bench_to_json\n"
                        "rep = run_ocr_bench_demo()\n"
                        "data = json.loads(ocr_bench_to_json(rep))\n"
                        "assert data['parity']['cer_pct'] == 0.0\n"
                        "print('ZERO_DEPS_OK')\n"
                    ),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("ZERO_DEPS_OK", proc.stdout)

            # CLI parser & runner hooks
            parser = build_ocr_bench_parser()
            with tempfile.TemporaryDirectory() as tmpd:
                out_json = Path(tmpd) / "ocr_demo.json"
                args = parser.parse_args(["--demo", "--json", "--out", str(out_json)])
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = run_ocr_bench_cli(args)
                self.assertEqual(rc, 0)
                self.assertTrue(out_json.is_file())
                loaded = json.loads(buf.getvalue())
                self.assertEqual(loaded["model"], "chandra-ocr-2")
                self.assertEqual(json.loads(out_json.read_text(encoding="utf-8"))["parity"]["cer_pct"], 0.0)


if __name__ == "__main__":
    unittest.main()
