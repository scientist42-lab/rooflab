"""Pure-CPU unit tests for orion_opt_lab.model_fit and orion_opt_lab.api_bench.

Zero GPU, zero external network: exercises all 5 hardware targets (P52 sm_61,
RTX 3090 sm_86, AMD Strix Halo gfx1151 UMA, Apple Metal UMA, CPU-only), local
GGUF v3 scanning, local http.server mock OpenAI SSE streaming concurrency sweeps,
AMD sysfs GTT/VRAM polling, all 4 Roofline Bottleneck Verdicts, pure-ASCII
<= 78-col Glass-Box tables, and strict finite JSON serialization.
"""

from __future__ import annotations

import http.server
import json
import pathlib
import struct
import tempfile
import threading
import time
import unittest
from typing import Any

from orion_opt_lab.api_bench import (
    ConcurrencyLevelSummary,
    ROOFLINE_VERDICTS,
    api_bench_to_json,
    classify_roofline_verdict,
    read_amd_sysfs_memory_mib,
    render_api_bench_table,
    run_api_bench,
)
from orion_opt_lab.dag_solver import SiliconModel
from orion_opt_lab.model_fit import (
    FIT_HARDWARE_PROFILES,
    FitModelSpec,
    fit_matrix_to_json,
    render_fit_table,
    run_fit_matrix,
)


def _write_synthetic_gguf_v3(
    path: pathlib.Path,
    *,
    arch: str = "llama",
    name: str = "Synthetic-8B-Q4_K",
    n_layers: int = 32,
    n_exp: int = 0,
    k_act: int = 0,
    tensor_bytes_mib: float = 4800.0,
) -> None:
    """Write a minimal valid GGUF v3 header + tensor table (~1 KiB on disk) for unit tests."""

    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs: list[tuple[str, int, bytes]] = [
        ("general.architecture", 8, _pack_str(arch)),
        ("general.name", 8, _pack_str(name)),
        (f"{arch}.block_count", 4, struct.pack("<I", n_layers)),
        (f"{arch}.embedding_length", 4, struct.pack("<I", 4096)),
        (f"{arch}.attention.head_count_kv", 4, struct.pack("<I", 8)),
        (f"{arch}.attention.key_length", 4, struct.pack("<I", 128)),
        (f"{arch}.context_length", 4, struct.pack("<I", 65536)),
    ]
    if n_exp > 0:
        kvs.append((f"{arch}.expert_count", 4, struct.pack("<I", n_exp)))
        kvs.append((f"{arch}.expert_used_count", 4, struct.pack("<I", k_act)))

    # Q4_K (type 12): 256 elems -> 144 bytes
    target_bytes = int(tensor_bytes_mib * 1024 * 1024)
    n_blocks = max(1, target_bytes // 144)
    n_elems = n_blocks * 256

    tensors: list[tuple[str, tuple[int, ...], int]] = []
    if n_exp > 0:
        shared_elems = max(256, int(n_elems * 0.15) // 256 * 256)
        exp_elems = max(256, (n_elems - shared_elems) // 256 * 256)
        tensors.append(("token_embd.weight", (4096, 32768), 12))
        tensors.append(("blk.0.attn_q.weight", (shared_elems,), 12))
        tensors.append(("blk.0.ffn_gate_exps.weight", (exp_elems,), 12))
    else:
        tensors.append(("token_embd.weight", (4096, 32768), 12))
        tensors.append(("blk.0.ffn_gate.weight", (n_elems,), 12))

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for k, vt, raw_v in kvs:
        buf += _pack_str(k)
        buf += struct.pack("<I", vt)
        buf += raw_v
    offset = 0
    for tname, dims, tid in tensors:
        buf += _pack_str(tname)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", tid, offset)
        offset += 64
    path.write_bytes(bytes(buf))


def _make_mock_sse_server(
    *,
    ttft_s: float = 0.012,
    token_delay_s: float = 0.002,
    n_tokens: int = 12,
    reject_stream_options: bool = False,
    use_timings_only: bool = False,
    serialize_requests: bool = False,
) -> http.server.ThreadingHTTPServer:
    lock = threading.Lock()

    class MockSSEHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/v1/models":
                body = json.dumps({"object": "list", "data": [{"id": "mock-orion-model"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/v1/chat/completions":
                self.send_response(404)
                self.end_headers()
                return
            clen = int(self.headers.get("Content-Length") or "0")
            req = json.loads(self.rfile.read(clen).decode("utf-8"))
            if reject_stream_options and "stream_options" in req:
                body = b'{"error":"unsupported stream_options"}'
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            def _emit() -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                time.sleep(ttft_s)
                for i in range(n_tokens):
                    if i > 0 and token_delay_s > 0.0:
                        time.sleep(token_delay_s)
                    ev = {
                        "id": "chatcmpl-test",
                        "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {"content": f"w{i} "}, "finish_reason": None}],
                    }
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                tail: dict[str, Any] = {
                    "id": "chatcmpl-test",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                if use_timings_only:
                    tail["timings"] = {"predicted_n": n_tokens, "predicted_ms": max(1.0, (n_tokens - 1) * token_delay_s * 1000.0)}
                else:
                    tail["usage"] = {"prompt_tokens": 32, "completion_tokens": n_tokens, "total_tokens": 32 + n_tokens}
                self.wfile.write(f"data: {json.dumps(tail)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

            if serialize_requests:
                with lock:
                    _emit()
            else:
                _emit()

    return http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockSSEHandler)


class TestModelFitMatrix(unittest.TestCase):
    def _assert_ascii_78_cols(self, table: str) -> None:
        self.assertNotIn("\u2014", table)
        self.assertNotIn("\u2013", table)
        self.assertTrue(all(ord(c) < 128 for c in table))
        for line in table.splitlines():
            self.assertLessEqual(len(line), 78, f"Line exceeded 78 cols ({len(line)}): {line}")

    def test_p52_rtx3090_strix_halo_apple_cpu_placements(self) -> None:
        p52_rep = run_fit_matrix("p52")
        rtx_rep = run_fit_matrix("rtx3090")
        strix_rep = run_fit_matrix("strix-halo")
        apple_rep = run_fit_matrix("apple-metal")
        cpu_rep = run_fit_matrix("cpu-only")

        p52_by_key = {(m["model_name"], m["quant"]): m for m in p52_rep["models"]}
        rtx_by_key = {(m["model_name"], m["quant"]): m for m in rtx_rep["models"]}
        strix_by_key = {(m["model_name"], m["quant"]): m for m in strix_rep["models"]}
        apple_by_key = {(m["model_name"], m["quant"]): m for m in apple_rep["models"]}
        cpu_by_key = {(m["model_name"], m["quant"]): m for m in cpu_rep["models"]}

        # P52 (4 GiB discrete): small dense = FULL_GPU, sparse MoE = HYBRID_MOE_CACHE, 70B BF16 = OOM
        self.assertEqual(p52_by_key[("Gemma-4-E2B", "Q4_K_M")]["placement_mode"], "FULL_GPU")
        self.assertEqual(p52_by_key[("Qwen3.6-35B-A3B", "Q4_K_M")]["placement_mode"], "HYBRID_MOE_CACHE")
        self.assertGreater(p52_by_key[("Qwen3.6-35B-A3B", "Q4_K_M")]["moe_cache_mib"], 0.0)
        self.assertEqual(p52_by_key[("Llama-3.3-70B", "BF16")]["placement_mode"], "OOM")

        # RTX 3090 (24 GiB discrete): 35B MoE & 32B dense fit FULL_GPU; 70B Q4 fits CPU_ONLY; 70B BF16 OOM
        self.assertEqual(rtx_by_key[("Qwen3.6-35B-A3B", "Q4_K_M")]["placement_mode"], "FULL_GPU")
        self.assertEqual(rtx_by_key[("Qwen3-32B", "Q4_K_M")]["placement_mode"], "FULL_GPU")
        self.assertEqual(rtx_by_key[("Llama-3.3-70B", "BF16")]["placement_mode"], "OOM")
        self.assertGreater(
            rtx_by_key[("Gemma-4-E2B", "Q4_K_M")]["pred_tg_tps"],
            p52_by_key[("Gemma-4-E2B", "Q4_K_M")]["pred_tg_tps"],
        )

        # AMD Strix Halo (128 GiB UMA): 70B Q4 and 80B MoE fit FULL_UMA; 70B BF16 OOM (>114 GiB cap)
        self.assertEqual(strix_by_key[("Llama-3.3-70B", "Q4_K_M")]["placement_mode"], "FULL_UMA")
        self.assertEqual(strix_by_key[("Qwen3-80B-A6B", "Q4_K_M")]["placement_mode"], "FULL_UMA")
        self.assertEqual(strix_by_key[("Llama-3.3-70B", "BF16")]["placement_mode"], "OOM")

        # Apple Metal (64 GiB UMA): 35B MoE fits FULL_UMA, 70B BF16 OOM
        self.assertEqual(apple_by_key[("Qwen3.6-35B-A3B", "Q4_K_M")]["placement_mode"], "FULL_UMA")
        self.assertEqual(apple_by_key[("Llama-3.3-70B", "BF16")]["placement_mode"], "OOM")

        # CPU-only: never FULL_GPU or FULL_UMA
        for m in cpu_rep["models"]:
            self.assertIn(m["placement_mode"], ("CPU_ONLY", "OOM"))
        self.assertEqual(cpu_by_key[("Gemma-4-E2B", "Q4_K_M")]["placement_mode"], "CPU_ONLY")
        self.assertEqual(cpu_by_key[("Llama-3.3-70B", "BF16")]["placement_mode"], "OOM")

        # Glass-Box ASCII tables & strict finite JSON for all 5 platforms
        for rep in (p52_rep, rtx_rep, strix_rep, apple_rep, cpu_rep):
            tbl = render_fit_table(rep)
            self._assert_ascii_78_cols(tbl)
            jtxt = fit_matrix_to_json(rep)
            parsed = json.loads(jtxt)
            self.assertEqual(parsed["schema_version"], "1.0.0")
            self.assertEqual(len(parsed["models"]), len(rep["models"]))

    def test_graph_vram_floor_reduces_max_safe_ctx(self) -> None:
        tight_model = FitModelSpec(
            model_name="Tight-3B",
            quant="Q4_K_M",
            params_b=3.0,
            total_weight_mib=3000.0,
            shared_weight_mib=3000.0,
            n_layers=32,
            n_kv_layers=32,
            kv_elems_per_layer_per_token=2048,
            native_ctx=65536,
        )
        rep_lo_floor = run_fit_matrix("p52", catalog=[tight_model], graph_vram_floor_mib=72.0)
        rep_hi_floor = run_fit_matrix("p52", catalog=[tight_model], graph_vram_floor_mib=400.0)
        self.assertGreaterEqual(
            rep_lo_floor["models"][0]["max_safe_ctx"],
            rep_hi_floor["models"][0]["max_safe_ctx"],
        )

    def test_accepts_raw_silicon_model_and_local_gguf_dir(self) -> None:
        custom_sil = SiliconModel(
            profile_id="sm_86",
            bw_gpu_gbps=850.0,
            bw_cpu_gbps=55.0,
            gpu_cc_major=8,
            gpu_sm_count=82,
            gpu_quant_tops=142.0,
        )
        with tempfile.TemporaryDirectory(prefix="orion_fit_gguf_") as td:
            td_p = pathlib.Path(td)
            _write_synthetic_gguf_v3(td_p / "dense-8b-Q4_K.gguf", arch="llama", name="Dense-8B-Local", tensor_bytes_mib=4800.0)
            _write_synthetic_gguf_v3(
                td_p / "moe-26b-Q4_K.gguf",
                arch="qwen35moe",
                name="MoE-26B-Local",
                n_layers=32,
                n_exp=128,
                k_act=8,
                tensor_bytes_mib=13500.0,
            )
            # Sidecar mmproj file must be skipped cleanly
            (td_p / "mmproj-vision-f16.gguf").write_bytes(b"NOT_A_MODEL")

            rep = run_fit_matrix(custom_sil, models_dir=td_p)
            self.assertEqual(rep["source_kind"], "models_dir")
            self.assertEqual(len(rep["models"]), 2)
            names = {m["model_name"] for m in rep["models"]}
            self.assertEqual(names, {"Dense-8B-Local", "MoE-26B-Local"})
            for m in rep["models"]:
                self.assertEqual(m["placement_mode"], "FULL_GPU")
                self.assertGreater(m["pred_tg_tps"], 0.0)
                self.assertGreater(m["pred_pp512_tps"], 0.0)
                self.assertGreater(m["pct_silicon_ceiling"], 0.0)
                self.assertLessEqual(m["pct_silicon_ceiling"], 100.0)


class TestApiBench(unittest.TestCase):
    def _assert_ascii_78_cols(self, table: str) -> None:
        self.assertNotIn("\u2014", table)
        self.assertNotIn("\u2013", table)
        self.assertTrue(all(ord(c) < 128 for c in table))
        for line in table.splitlines():
            self.assertLessEqual(len(line), 78, f"Line exceeded 78 cols ({len(line)}): {line}")

    def test_sse_concurrency_sweep_memory_bw_bound_and_timings_retry(self) -> None:
        srv = _make_mock_sse_server(
            ttft_s=0.012,
            token_delay_s=0.002,
            n_tokens=12,
            reject_stream_options=True,
            use_timings_only=True,
            serialize_requests=False,
        )
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
            rep = run_api_bench(
                url,
                concurrency=(1, 2, 4),
                rounds=1,
                warmup=1,
                max_tokens=32,
                poll_memory=False,
            )
        finally:
            srv.shutdown()
            srv.server_close()

        self.assertEqual(rep["model"], "mock-orion-model")
        self.assertEqual(len(rep["levels"]), 3)
        for lv, expected_c in zip(rep["levels"], (1, 2, 4)):
            self.assertEqual(lv["concurrency"], expected_c)
            self.assertEqual(lv["requests_ok"], expected_c)
            self.assertEqual(lv["requests_failed"], 0)
            self.assertEqual(lv["total_output_tokens"], 12 * expected_c)
            self.assertGreater(lv["ttft_p50_ms"], 5.0)
            self.assertGreaterEqual(lv["ttft_p95_ms"], lv["ttft_p50_ms"])
            self.assertGreater(lv["per_stream_decode_tps"], 0.0)
            self.assertGreater(lv["aggregate_tps"], 0.0)

        # Parallel mock server scales aggregate t/s strongly across C=1->4 -> MEMORY_BW_BOUND
        self.assertEqual(rep["roofline_verdict"]["verdict"], "MEMORY_BW_BOUND")
        self.assertGreater(rep["levels"][2]["aggregate_tps"], rep["levels"][0]["aggregate_tps"] * 2.0)

        tbl = render_api_bench_table(rep)
        self._assert_ascii_78_cols(tbl)
        parsed = json.loads(api_bench_to_json(rep))
        self.assertEqual(parsed["schema_version"], "1.0.0")

    def test_serialized_mock_server_classified_compute_bound(self) -> None:
        srv = _make_mock_sse_server(
            ttft_s=0.015,
            token_delay_s=0.002,
            n_tokens=10,
            serialize_requests=True,
        )
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
            rep = run_api_bench(
                url,
                concurrency=(1, 2),
                rounds=1,
                warmup=0,
                max_tokens=32,
                poll_memory=False,
            )
        finally:
            srv.shutdown()
            srv.server_close()

        self.assertIn(rep["roofline_verdict"]["verdict"], ("COMPUTE_BOUND", "KV_OR_GRAPH_CLIFF"))
        self.assertLess(rep["levels"][1]["scaling_vs_c1"], 1.25)

    def test_all_four_roofline_verdicts_explicit(self) -> None:
        # 1. KV_OR_GRAPH_CLIFF via low free VRAM
        lv_c1 = ConcurrencyLevelSummary(1, 1, 1, 0, 1.0, 100, 50.0, 55.0, 9.5, 10.2, 100.0, 100.0, 1.0)
        lv_c4_good = ConcurrencyLevelSummary(4, 4, 4, 0, 1.2, 400, 70.0, 85.0, 11.0, 12.5, 85.0, 333.3, 3.33)
        v_cliff = classify_roofline_verdict([lv_c1, lv_c4_good], {"min_free_vram_mib": 48.0}, graph_vram_floor_mib=144.0)
        self.assertEqual(v_cliff["verdict"], "KV_OR_GRAPH_CLIFF")

        # 2. MEMORY_BW_BOUND (strong scaling, safe VRAM)
        v_mem = classify_roofline_verdict([lv_c1, lv_c4_good], {"min_free_vram_mib": 850.0}, graph_vram_floor_mib=144.0)
        self.assertEqual(v_mem["verdict"], "MEMORY_BW_BOUND")

        # 3. COMPUTE_BOUND (flat aggregate throughput, tight ITL)
        lv_c4_flat = ConcurrencyLevelSummary(4, 4, 4, 0, 3.9, 400, 140.0, 160.0, 38.0, 41.0, 26.0, 102.5, 1.025)
        v_comp = classify_roofline_verdict([lv_c1, lv_c4_flat], {"min_free_vram_mib": 1200.0}, graph_vram_floor_mib=144.0)
        self.assertEqual(v_comp["verdict"], "COMPUTE_BOUND")

        # 4. DISPATCH_OR_HOST_BOUND (high ITL p95/p50 jitter without strong scaling)
        lv_c1_jit = ConcurrencyLevelSummary(1, 1, 1, 0, 1.0, 100, 40.0, 45.0, 6.0, 18.0, 100.0, 100.0, 1.0)
        lv_c2_jit = ConcurrencyLevelSummary(2, 2, 2, 0, 1.8, 200, 60.0, 75.0, 10.0, 25.0, 58.0, 111.0, 1.11)
        v_disp = classify_roofline_verdict([lv_c1_jit, lv_c2_jit], {"min_free_vram_mib": 1200.0}, graph_vram_floor_mib=144.0)
        self.assertEqual(v_disp["verdict"], "DISPATCH_OR_HOST_BOUND")

        for v in (v_cliff, v_mem, v_comp, v_disp):
            self.assertIn(v["verdict"], ROOFLINE_VERDICTS)

    def test_amd_sysfs_gtt_vram_poller_fallback(self) -> None:
        with tempfile.TemporaryDirectory(prefix="orion_amd_sysfs_") as td:
            dev = pathlib.Path(td) / "card1" / "device"
            dev.mkdir(parents=True)
            mib = 1024 * 1024
            (dev / "mem_info_vram_used").write_text(str(512 * mib), encoding="utf-8")
            (dev / "mem_info_vram_total").write_text(str(512 * mib), encoding="utf-8")
            (dev / "mem_info_gtt_used").write_text(str(24576 * mib), encoding="utf-8")
            (dev / "mem_info_gtt_total").write_text(str(106000 * mib), encoding="utf-8")

            snap = read_amd_sysfs_memory_mib(td)
            self.assertIsNotNone(snap)
            assert snap is not None
            self.assertAlmostEqual(snap["vram_used_mib"], 512.0, places=1)
            self.assertAlmostEqual(snap["gtt_used_mib"], 24576.0, places=1)
            self.assertAlmostEqual(snap["gtt_total_mib"], 106000.0, places=1)
            self.assertAlmostEqual(snap["free_mib"], 106000.0 - (512.0 + 24576.0), places=1)


class TestCliFitAndBenchApi(unittest.TestCase):
    def test_cli_fit_strix_halo_and_auto(self) -> None:
        import contextlib
        import io
        from orion_opt_lab import cli

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(["fit", "--profile", "strix-halo"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("ORION MODEL FIT MATRIX", out)
        self.assertIn("FULL_UMA", out)
        self.assertNotIn("\u2014", out)
        self.assertNotIn("\u2013", out)
        for line in out.splitlines():
            self.assertLessEqual(len(line), 78)

        buf_auto = io.StringIO()
        with contextlib.redirect_stdout(buf_auto):
            rc_auto = cli.main(["fit", "--profile", "auto", "--json"])
        self.assertEqual(rc_auto, 0)
        parsed = json.loads(buf_auto.getvalue())
        self.assertEqual(parsed["schema_version"], "1.0.0")
        self.assertGreater(len(parsed["models"]), 0)

    def test_cli_bench_api_mock_endpoint(self) -> None:
        import contextlib
        import io
        from orion_opt_lab import cli

        srv = _make_mock_sse_server(ttft_s=0.010, token_delay_s=0.002, n_tokens=8)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli.main(
                    [
                        "bench-api",
                        "--url",
                        url,
                        "--concurrency",
                        "1,2",
                        "--max-tokens",
                        "16",
                        "--warmup",
                        "0",
                        "--no-mem-poll",
                    ]
                )
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("ORION API BENCH", out)
            self.assertIn("Roofline Verdict:", out)
            self.assertNotIn("\u2014", out)
            self.assertNotIn("\u2013", out)
            for line in out.splitlines():
                self.assertLessEqual(len(line), 78)

            buf_j = io.StringIO()
            with contextlib.redirect_stdout(buf_j):
                rc_j = cli.main(
                    [
                        "bench-api",
                        "--url",
                        url,
                        "--concurrency",
                        "1",
                        "--max-tokens",
                        "16",
                        "--warmup",
                        "0",
                        "--no-mem-poll",
                        "--json",
                    ]
                )
            self.assertEqual(rc_j, 0)
            parsed = json.loads(buf_j.getvalue())
            self.assertEqual(parsed["model"], "mock-orion-model")
            self.assertIn(parsed["roofline_verdict"]["verdict"], ROOFLINE_VERDICTS)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
