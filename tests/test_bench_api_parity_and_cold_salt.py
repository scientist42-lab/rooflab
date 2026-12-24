"""Unit tests for bench-api frozen-prompt cold-cache parity, CLI prompts/salt, compare diffs, and >300 t/s burst detection."""

from __future__ import annotations

import contextlib
import http.server
import io
import json
from pathlib import Path
import socket
import tempfile
import threading
import time
from typing import Any
import unittest

from rooflab import cli
from rooflab.api_bench import (
    detect_speculative_burst,
    load_prompts_file,
    render_api_bench_table,
    run_api_bench,
)
from rooflab.compare import (
    compare_runs,
    compare_to_json,
    render_compare_ascii,
    render_compare_markdown,
)


def _start_mock_openai_server(
    *,
    response_fn: Any,
    ttft_fn: Any | None = None,
    burst_delay_s: float = 0.0,
) -> tuple[http.server.ThreadingHTTPServer, str, list[dict[str, Any]]]:
    seen: list[dict[str, Any]] = []
    lock = threading.Lock()

    class _Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def setup(self) -> None:
            super().setup()
            try:
                self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass

        def do_GET(self) -> None:
            body = json.dumps({"object": "list", "data": [{"id": "mock-dflash2-model"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        def do_POST(self) -> None:
            clen = int(self.headers.get("Content-Length") or "0")
            payload = json.loads(self.rfile.read(clen).decode("utf-8"))
            with lock:
                req_num = len(seen)
                seen.append(payload)

            prompt = str(payload["messages"][0]["content"])
            if ttft_fn is not None:
                sleep_s = float(ttft_fn(req_num, prompt))
                if sleep_s > 0.0:
                    time.sleep(sleep_s)

            chunks = list(response_fn(req_num, prompt, payload))
            events = [
                f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'content': ch}}]})}\n\n"
                for ch in chunks
            ]
            tail = {
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": len(chunks), "total_tokens": 12 + len(chunks)},
            }
            events.append(f"data: {json.dumps(tail)}\n\n")
            events.append("data: [DONE]\n\n")

            if burst_delay_s > 0.0 and len(chunks) >= 6:
                half = len(chunks) // 2
                part_a = "".join(events[:half]).encode("utf-8")
                part_b = "".join(events[half:]).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(part_a) + len(part_b)))
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                self.wfile.write(part_a)
                self.wfile.flush()
                time.sleep(burst_delay_s)
                self.wfile.write(part_b)
                self.wfile.flush()
            else:
                full = "".join(events).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(full)))
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                self.wfile.write(full)
                self.wfile.flush()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1", seen


class TestBenchApiParityAndColdSalt(unittest.TestCase):
    def test_load_prompts_file_supports_json_jsonl_and_txt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            p_json = root / "prompts.json"
            p_json.write_text(json.dumps({"prompts": ["Alpha prompt", {"prompt": "Beta prompt"}]}), encoding="utf-8")
            self.assertEqual(load_prompts_file(p_json), ["Alpha prompt", "Beta prompt"])

            p_jsonl = root / "prompts.jsonl"
            p_jsonl.write_text('{"text": "Line one"}\n\n"Line two"\n', encoding="utf-8")
            self.assertEqual(load_prompts_file(p_jsonl), ["Line one", "Line two"])

            p_txt = root / "prompts.txt"
            p_txt.write_text("# Markdown heading prompt\n\nSecond prompt\n", encoding="utf-8")
            self.assertEqual(load_prompts_file(p_txt), ["# Markdown heading prompt", "Second prompt"])

            p_empty = root / "empty.txt"
            p_empty.write_text("   \n\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_prompts_file(p_empty)

    def test_cold_salt_validation_and_deterministic_cross_lane_prompts(self) -> None:
        with self.assertRaises(ValueError):
            run_api_bench("http://127.0.0.1:8081/v1", cache_mode="warm", cold_salt="pair0", poll_memory=False)
        with self.assertRaises(ValueError):
            run_api_bench("http://127.0.0.1:8081/v1", cache_mode="cold-frozen", cold_salt="pair0", poll_memory=False)
        with self.assertRaises(ValueError):
            run_api_bench("http://127.0.0.1:8081/v1", cache_mode="cold", cold_salt="bad salt!", poll_memory=False)

        srv, url, seen = _start_mock_openai_server(
            response_fn=lambda _i, prompt, _p: ["ok ", "ans ", prompt[-6:]],
        )
        try:
            rep_a = run_api_bench(
                url,
                prompts=("Frozen prompt one", "Frozen prompt two"),
                concurrency=(1, 2),
                rounds=1,
                warmup=0,
                max_tokens=16,
                cache_mode="cold",
                cold_salt="pair0",
                record_outputs=True,
                poll_memory=False,
            )
            prompts_a = [p["messages"][0]["content"] for p in seen]
            seen.clear()

            rep_b = run_api_bench(
                url,
                prompts=("Frozen prompt one", "Frozen prompt two"),
                concurrency=(1, 2),
                rounds=1,
                warmup=0,
                max_tokens=16,
                cache_mode="cold",
                cold_salt="pair0",
                record_outputs=True,
                poll_memory=False,
            )
            prompts_b = [p["messages"][0]["content"] for p in seen]
        finally:
            srv.shutdown()
            srv.server_close()

        self.assertEqual(rep_a["cold_salt"], "pair0")
        self.assertEqual(rep_a["cold_salt_source"], "explicit")
        self.assertEqual(sorted(prompts_a), sorted(prompts_b))
        self.assertTrue(all(p.startswith("[bench-run=pair0-") for p in prompts_a))
        self.assertIn("cache=cold(salt=pair0)", render_api_bench_table(rep_a))

        cmp_exact = compare_runs(rep_a, rep_b, label_a="Stock", label_b="AX")
        op = cmp_exact["output_parity"]
        self.assertIsNotNone(op)
        self.assertEqual(op["status"], "EXACT_MATCH")
        self.assertEqual(op["compared_requests"], 3)
        self.assertEqual(op["prompts_identical"], 3)
        self.assertEqual(op["exact_matches"], 3)
        self.assertEqual(op["exact_match_pct"], 100.0)

    def test_cold_frozen_keeps_prompts_unmodified_and_flags_contamination(self) -> None:
        # Round 1 slow TTFT (120 ms) -> Round 2 fast TTFT (2 ms) simulates leaked prefix cache
        srv, url, seen = _start_mock_openai_server(
            response_fn=lambda _i, _pr, _p: ["tok0 ", "tok1 ", "tok2"],
            ttft_fn=lambda req_num, _pr: 0.12 if req_num == 0 else 0.002,
        )
        try:
            rep = run_api_bench(
                url,
                prompts=("Exact frozen prompt",),
                concurrency=(1,),
                rounds=2,
                warmup=0,
                max_tokens=16,
                cache_mode="cold-frozen",
                poll_memory=False,
            )
        finally:
            srv.shutdown()
            srv.server_close()

        self.assertEqual(rep["cache_mode"], "cold-frozen")
        self.assertIsNone(rep["cold_salt"])
        self.assertEqual(rep["cold_salt_source"], "none")
        self.assertEqual([p["messages"][0]["content"] for p in seen], ["Exact frozen prompt", "Exact frozen prompt"])
        self.assertTrue(rep["prefix_cache_contaminated"])
        self.assertIn("PREFIX_CACHE_CONTAMINATED", rep["diagnostics"])

    def test_cli_prompts_file_record_outputs_and_compare_divergence_and_prompt_mismatch(self) -> None:
        # Lane A deterministic output
        srv_a, url_a, seen_a = _start_mock_openai_server(
            response_fn=lambda _i, _pr, _p: ["hello ", "world ", "42"],
        )
        # Lane B diverges on request 1 at C=2
        srv_b, url_b, seen_b = _start_mock_openai_server(
            response_fn=lambda _i, pr, _p: (
                ["hello ", "world ", "99"] if "Second" in pr else ["hello ", "world ", "42"]
            ),
        )
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                pfile = root / "frozen.jsonl"
                pfile.write_text('{"prompt": "First frozen"}\n{"prompt": "Second frozen"}\n', encoding="utf-8")
                out_a = root / "stock.json"
                out_b = root / "ax.json"

                for url, out_p in ((url_a, out_a), (url_b, out_b)):
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        rc = cli.main(
                            [
                                "bench-api",
                                "--url", url,
                                "--prompts-file", str(pfile),
                                "--concurrency", "1,2",
                                "--rounds", "1",
                                "--warmup", "0",
                                "--max-tokens", "16",
                                "--temperature", "0.0",
                                "--seed", "7",
                                "--cache-mode", "cold-frozen",
                                "--record-outputs",
                                "--no-mem-poll",
                                "--out", str(out_p),
                            ]
                        )
                    self.assertEqual(rc, 0)

                rep_a = json.loads(out_a.read_text(encoding="utf-8"))
                rep_b = json.loads(out_b.read_text(encoding="utf-8"))
                self.assertEqual(rep_a["seed"], 7)
                self.assertEqual(rep_a["temperature"], 0.0)
                self.assertEqual(rep_a["prompt_count"], 2)
                self.assertTrue(rep_a["record_outputs"])
                self.assertEqual(seen_a[0]["seed"], 7)
                self.assertEqual(seen_b[0]["temperature"], 0.0)

                cmp_div = compare_runs(rep_a, rep_b, label_a="Stock-SGLang", label_b="AX-SGLang")
                op = cmp_div["output_parity"]
                self.assertEqual(op["status"], "DIVERGED")
                self.assertEqual(op["compared_requests"], 3)
                self.assertEqual(op["prompts_identical"], 3)
                self.assertEqual(op["exact_matches"], 2)
                self.assertEqual(op["by_concurrency"]["1"]["matched"], 1)
                self.assertEqual(op["by_concurrency"]["2"]["matched"], 1)
                self.assertEqual(op["by_concurrency"]["2"]["total"], 2)
                self.assertEqual(len(op["mismatches"]), 1)
                self.assertEqual(op["mismatches"][0]["first_diff_char"], 12)

                ascii_tbl = render_compare_ascii(cmp_div)
                self.assertIn("Output Parity [DIVERGED]: 2/3", ascii_tbl)
                self.assertNotIn("\u2013", ascii_tbl)
                self.assertNotIn("\u2014", ascii_tbl)
                for line in ascii_tbl.splitlines():
                    self.assertLessEqual(len(line), 78)

                md_tbl = render_compare_markdown(cmp_div)
                self.assertIn("### Output Agreement (Cross-Lane Parity)", md_tbl)
                self.assertIn("`C=2`: `1/2`", md_tbl)
                self.assertNotIn("\u2013", md_tbl)
                self.assertNotIn("\u2014", md_tbl)
                json.loads(compare_to_json(cmp_div))

                # Random salts across two cold runs must be caught as PROMPT_MISMATCH in compare
                rep_r1 = run_api_bench(url_a, concurrency=(1,), rounds=1, warmup=0, cache_mode="cold", poll_memory=False)
                rep_r2 = run_api_bench(url_a, concurrency=(1,), rounds=1, warmup=0, cache_mode="cold", poll_memory=False)
                cmp_mm = compare_runs(rep_r1, rep_r2)
                self.assertEqual(cmp_mm["output_parity"]["status"], "PROMPT_MISMATCH")
                self.assertEqual(cmp_mm["output_parity"]["prompts_identical"], 0)
                self.assertIn("--cold-salt", cmp_mm["output_parity"]["advisory"])
        finally:
            srv_a.shutdown()
            srv_a.server_close()
            srv_b.shutdown()
            srv_b.server_close()

    def test_detect_speculative_burst_above_300_tps_and_rejects_plain_fast_streams(self) -> None:
        # 1. Fast MTP at ~384 tok/s (9 ms verify pauses + 0.1 ms intra-burst tokens): MUST detect True
        mtp_384 = [9.1, 0.1, 0.1, 0.2, 9.0, 0.1, 0.1, 9.3, 0.1, 0.1, 0.1]
        self.assertTrue(detect_speculative_burst(mtp_384))

        # 2. Ultra-fast speculative at ~600 tok/s (4.8 ms verify + 0.1 ms bursts): MUST detect True
        spec_600 = [4.8, 0.1, 0.1, 4.9, 0.1, 0.1, 4.7, 0.1, 0.1]
        self.assertTrue(detect_speculative_burst(spec_600))

        # 3. Low-acceptance speculative (E[tau]~1.4, fast_frac=0.375): MUST detect True
        low_acc = [10.0, 10.0, 0.1, 10.0, 0.1, 10.0, 10.0, 0.1]
        self.assertTrue(detect_speculative_burst(low_acc))

        # 4. Uniformly fast plain decode at ~550 tok/s: MUST stay False
        plain_550 = [1.8, 1.8, 1.9, 1.8, 1.8, 1.8, 1.9, 1.8]
        self.assertFalse(detect_speculative_burst(plain_550))

        # 5. Noisy plain decode at ~380 tok/s: MUST stay False
        plain_380 = [2.5, 2.7, 2.6, 2.4, 2.8, 1.9, 2.6, 2.5]
        self.assertFalse(detect_speculative_burst(plain_380))

        # 6. End-to-end live SSE >300 tok/s burst stream (48 tokens with 25 ms verify pause -> >1,800 t/s ideal,
        # still >450 t/s even under ~70 ms virtualized macOS CI timer jitter; warmup=1 removes cold-socket hiccup)
        srv, url, _ = _start_mock_openai_server(
            response_fn=lambda _i, _pr, _p: [f"t{k} " for k in range(48)],
            burst_delay_s=0.025,
        )
        try:
            rep = run_api_bench(
                url,
                concurrency=(1,),
                rounds=1,
                warmup=1,
                max_tokens=64,
                cache_mode="cold-frozen",
                poll_memory=False,
            )
        finally:
            srv.shutdown()
            srv.server_close()

        lv0 = rep["levels"][0]
        self.assertGreater(lv0["per_stream_decode_tps"], 300.0)
        self.assertTrue(lv0["speculative_burst_detected"])
        self.assertGreaterEqual(lv0["step_cycle_p50_ms"], 15.0)

    def test_prompt_queue_and_mirrored_concurrency_sweep_and_compare_parity(self) -> None:
        # 5 frozen prompts run in mirrored sweep 1,2,2,1 (rounds=1 -> 10 requests per C across 2 passes)
        frozen_5 = [f"Prompt #{i}" for i in range(5)]
        execution_log: list[str] = []

        def _resp_a(_i: int, pr: str, _p: dict[str, Any]) -> list[str]:
            execution_log.append(pr)
            return ["ans ", pr]

        p4_lock = threading.Lock()
        p4_seen = {"count": 0}

        def _resp_b(_req_num: int, pr: str, _p: dict[str, Any]) -> list[str]:
            # Passes run sequentially (C=1 p0, C=2 p0, C=2 p1, C=1 p1), so Prompt #4's 3rd arrival is always C=2 pass 1.
            if pr == "Prompt #4":
                with p4_lock:
                    p4_seen["count"] += 1
                    c = p4_seen["count"]
                if c == 3:
                    return ["ans ", "DIFF"]
            return ["ans ", pr]

        srv_a, url_a, _ = _start_mock_openai_server(response_fn=_resp_a)
        srv_b, url_b, _ = _start_mock_openai_server(response_fn=_resp_b)
        try:
            with tempfile.TemporaryDirectory() as td:
                pfile = Path(td) / "five.json"
                pfile.write_text(json.dumps(frozen_5), encoding="utf-8")
                out_a = Path(td) / "arm_a.json"
                out_b = Path(td) / "arm_b.json"

                for url, out_p in ((url_a, out_a), (url_b, out_b)):
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        rc = cli.main(
                            [
                                "bench-api",
                                "--url", url,
                                "--prompts-file", str(pfile),
                                "--prompt-queue",
                                "--concurrency", "1,2,2,1",
                                "--rounds", "1",
                                "--warmup", "0",
                                "--max-tokens", "16",
                                "--cache-mode", "cold-frozen",
                                "--record-outputs",
                                "--no-mem-poll",
                                "--out", str(out_p),
                            ]
                        )
                    self.assertEqual(rc, 0)

                rep_a = json.loads(out_a.read_text(encoding="utf-8"))
                rep_b = json.loads(out_b.read_text(encoding="utf-8"))

                # Exact schedule preserved (not deduplicated)
                self.assertEqual(rep_a["concurrency_schedule"], [1, 2, 2, 1])
                self.assertTrue(rep_a["prompt_queue"])
                self.assertEqual(
                    [(p["step_idx"], p["concurrency"], p["pass_idx"], p["requests_total"]) for p in rep_a["sweep_passes"]],
                    [(0, 1, 0, 5), (1, 2, 0, 5), (2, 2, 1, 5), (3, 1, 1, 5)],
                )

                # Pooled levels: 10 requests per C (5 prompts x 2 mirrored passes)
                self.assertEqual([lv["concurrency"] for lv in rep_a["levels"]], [1, 2])
                self.assertEqual([lv["requests_total"] for lv in rep_a["levels"]], [10, 10])
                self.assertEqual([lv["passes"] for lv in rep_a["levels"]], [2, 2])

                # ASCII table stays <= 78 cols and shows queue=all + Schedule
                tbl = render_api_bench_table(rep_a)
                self.assertIn("queue=all", tbl)
                self.assertIn("Schedule: 1,2,2,1", tbl)
                for line in tbl.splitlines():
                    self.assertLessEqual(len(line), 78)

                # Compare matches all 20 requests (10 at C=1, 10 at C=2) and catches the 1 divergence at C=2
                cmp_rep = compare_runs(rep_a, rep_b, label_a="Stock", label_b="AX")
                op = cmp_rep["output_parity"]
                self.assertEqual(op["status"], "DIVERGED")
                self.assertEqual(op["compared_requests"], 20)
                self.assertEqual(op["prompts_identical"], 20)
                self.assertEqual(op["exact_matches"], 19)
                self.assertEqual(op["by_concurrency"]["1"]["matched"], 10)
                self.assertEqual(op["by_concurrency"]["1"]["total"], 10)
                self.assertEqual(op["by_concurrency"]["2"]["matched"], 9)
                self.assertEqual(op["by_concurrency"]["2"]["total"], 10)

            # Mirrored return-pass TTFT collapse in cold-frozen (rounds=1!) MUST trigger PREFIX_CACHE_CONTAMINATED
            srv_c, url_c, _ = _start_mock_openai_server(
                response_fn=lambda _i, _pr, _p: ["a ", "b"],
                ttft_fn=lambda req_num, _pr: 0.08 if req_num == 0 else 0.002,
            )
            try:
                rep_c = run_api_bench(
                    url_c,
                    prompts=("Single prompt",),
                    concurrency=(1, 1),
                    rounds=1,
                    warmup=0,
                    max_tokens=8,
                    cache_mode="cold-frozen",
                    prompt_queue=True,
                    poll_memory=False,
                )
            finally:
                srv_c.shutdown()
                srv_c.server_close()
            self.assertTrue(rep_c["prefix_cache_contaminated"])
            self.assertIn("PREFIX_CACHE_CONTAMINATED", rep_c["diagnostics"])
        finally:
            srv_a.shutdown()
            srv_a.server_close()
            srv_b.shutdown()
            srv_b.server_close()


if __name__ == "__main__":
    unittest.main()
