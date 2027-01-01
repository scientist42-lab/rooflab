"""Pure-CPU unit tests for rooflab.model_fit and rooflab.api_bench.

Zero GPU, zero external network: exercises all 5 hardware targets (P52 sm_61,
RTX 3090 sm_86, AMD Strix Halo gfx1151 UMA, Apple Metal UMA, CPU-only), local
GGUF v3 scanning, local http.server mock OpenAI SSE streaming concurrency sweeps,
AMD sysfs GTT/VRAM polling, all 4 Roofline Bottleneck Verdicts, pure-ASCII
<= 78-col Glass-Box tables, and strict finite JSON serialization.
"""

from __future__ import annotations

import ctypes
import http.server
import json
import os
import pathlib
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import asdict
from types import SimpleNamespace
from typing import Any, Callable
from unittest import mock

from rooflab.api_bench import (
    ConcurrencyLevelSummary,
    ROOFLINE_VERDICTS,
    api_bench_to_json,
    classify_roofline_verdict,
    coalesce_step_cycles_ms,
    read_amd_sysfs_memory_mib,
    render_api_bench_table,
    run_api_bench,
)
from rooflab.dag_solver import SiliconModel
from rooflab.model_fit import (
    FIT_HARDWARE_PROFILES,
    FitModelSpec,
    evaluate_model_fit,
    fit_matrix_to_json,
    inspect_remote_hf_gguf,
    inspect_remote_hf_model,
    inspect_remote_hf_safetensors,
    load_gguf_fit_spec,
    render_fit_table,
    resolve_fit_hardware,
    run_fit_matrix,
    scan_gguf_dir,
    scan_models_dir,
)
from rooflab.roofline_probe import (
    BUILTIN_PROFILES,
    NVML_FI_DEV_MEMORY_TEMP,
    benchmark_host_memory_gbs,
    detect_host_hardware,
    detect_host_silicon,
    probe_nvml_device_telemetry,
    synthesize_silicon_profile_json,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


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
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def setup(self) -> None:
            super().setup()
            try:
                self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass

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

    def test_resolve_fit_hardware_real_profiles_schemas_and_provenance(self) -> None:
        a100_path = REPO_ROOT / "profiles" / "colab_a100_sm80.json"
        p52_path = REPO_ROOT / "profiles" / "orion_p52_v2.json"

        env_a100 = resolve_fit_hardware(a100_path)
        self.assertEqual(env_a100.topology, "discrete_cuda")
        self.assertGreater(env_a100.vram_usable_mib, 75000.0)
        self.assertNotEqual(env_a100.vram_usable_mib, 23000.0)
        self.assertNotEqual(env_a100.vram_usable_mib, 3900.0)
        self.assertEqual(env_a100.host_ram_usable_mib, 0.0)
        self.assertEqual(env_a100.provenance, "MEASURED")

        rep_a100 = run_fit_matrix(a100_path)
        self.assertEqual(rep_a100["hardware"]["provenance"], "MEASURED")
        by_key = {(m["model_name"], m["quant"]): m for m in rep_a100["models"]}
        self.assertEqual(by_key[("Qwen3-80B-A6B", "Q4_K_M")]["placement_mode"], "FULL_GPU")
        self.assertEqual(by_key[("Llama-3.3-70B", "Q4_K_M")]["placement_mode"], "FULL_GPU")

        env_p52 = resolve_fit_hardware(p52_path)
        self.assertEqual(env_p52.topology, "discrete_cuda")
        self.assertAlmostEqual(env_p52.vram_usable_mib, 3857.3, places=1)
        self.assertAlmostEqual(env_p52.host_ram_usable_mib, round(31836.0 * 0.86, 1), places=1)
        self.assertEqual(env_p52.provenance, "MEASURED")

        with tempfile.TemporaryDirectory(prefix="orion_fit_schemas_") as td:
            td_p = pathlib.Path(td)

            # device_meta + host_meta + probe_results + usable_vram_mib schema
            dev_meta_json = td_p / "device_meta_profile.json"
            dev_meta_json.write_text(
                json.dumps(
                    {
                        "schema_version": "2.0.0",
                        "device_meta": {
                            "name": "Custom L40S",
                            "arch": "sm_89",
                            "total_vram_mib": 49152.0,
                            "usable_vram_mib": 47000.0,
                        },
                        "host_meta": {"total_ram_mib": 131072.0},
                        "probe_results": {
                            "measured": True,
                            "gpu_mem": {"peak_read_gbps": 864.0},
                            "cpu": {"peak_read_gbps": 92.0},
                        },
                    }
                ),
                encoding="utf-8",
            )
            env_dm = resolve_fit_hardware(dev_meta_json)
            self.assertEqual(env_dm.vram_usable_mib, 47000.0)
            self.assertAlmostEqual(env_dm.host_ram_usable_mib, round(131072.0 * 0.86, 1), places=1)
            self.assertEqual(env_dm.silicon.bw_gpu_gbps, 864.0)
            self.assertEqual(env_dm.silicon.bw_cpu_gbps, 92.0)
            self.assertEqual(env_dm.provenance, "MEASURED")

            # Legacy total_vram_bytes + host_memory schema (no P52/3090 fallback)
            legacy_json = td_p / "legacy_profile.json"
            legacy_json.write_text(
                json.dumps(
                    {
                        "gpu_device": {
                            "name": "Legacy 48G",
                            "arch": "sm_86",
                            "total_vram_bytes": 48 * 1024 * 1024 * 1024,
                        },
                        "host_memory": {"total_bytes": 96 * 1024 * 1024 * 1024},
                    }
                ),
                encoding="utf-8",
            )
            env_leg = resolve_fit_hardware(legacy_json)
            self.assertAlmostEqual(env_leg.vram_usable_mib, round(49152.0 * 0.94, 1), places=1)
            self.assertAlmostEqual(env_leg.host_ram_usable_mib, round(98304.0 * 0.86, 1), places=1)
            self.assertEqual(env_leg.provenance, "PRIOR")

            # Synthesized prior JSON must keep provenance="PRIOR"
            syn_json = td_p / "syn_prior.json"
            syn_json.write_text(
                json.dumps(synthesize_silicon_profile_json(BUILTIN_PROFILES["rtx-3090"])),
                encoding="utf-8",
            )
            env_syn = resolve_fit_hardware(syn_json)
            self.assertEqual(env_syn.provenance, "PRIOR")
            self.assertEqual(env_syn.vram_usable_mib, 23000.0)

    def test_gguf_quant_types_31_to_40_multishard_mla_kv_and_vlm_projector(self) -> None:
        def _pack_str(s: str) -> bytes:
            b = s.encode("utf-8")
            return struct.pack("<Q", len(b)) + b

        def _write_custom_gguf(
            out_path: pathlib.Path,
            kvs: list[tuple[str, int, bytes]],
            tensors: list[tuple[str, tuple[int, ...], int]],
        ) -> None:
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
            out_path.write_bytes(bytes(buf))

        with tempfile.TemporaryDirectory(prefix="orion_gguf_adv_") as td:
            td_p = pathlib.Path(td)

            # 1. GGML quant types 34 (TQ1_0), 35 (TQ2_0), 39 (MXFP4), 40 (NVFP4)
            for tid, label, blk, bsz in (
                (34, "TQ1_0", 256, 54),
                (35, "TQ2_0", 256, 66),
                (39, "MXFP4", 32, 17),
                (40, "NVFP4", 64, 36),
            ):
                n_blocks = 16384
                n_elems = n_blocks * blk
                expected_mib = round((n_blocks * bsz) / (1024.0 * 1024.0), 2)
                qp = td_p / f"quant-{label.lower()}.gguf"
                _write_custom_gguf(
                    qp,
                    [
                        ("general.architecture", 8, _pack_str("llama")),
                        ("general.name", 8, _pack_str(f"Model-{label}")),
                        ("llama.block_count", 4, struct.pack("<I", 16)),
                        ("llama.embedding_length", 4, struct.pack("<I", 2048)),
                        ("llama.attention.head_count_kv", 4, struct.pack("<I", 4)),
                        ("llama.attention.key_length", 4, struct.pack("<I", 128)),
                    ],
                    [("blk.0.ffn_gate.weight", (n_elems,), tid)],
                )
                spec_q = load_gguf_fit_spec(qp)
                self.assertEqual(spec_q.quant, label)
                self.assertAlmostEqual(spec_q.total_weight_mib, max(1.0, expected_mib), places=2)

            # 2. Multi-shard aggregation (-00001-of-00002.gguf + -00002-of-00002.gguf) + DeepSeek MLA KV
            shard1 = td_p / "deepseek-mla-00001-of-00002.gguf"
            shard2 = td_p / "deepseek-mla-00002-of-00002.gguf"
            # Type 12 (Q4_K): 256 elems -> 144 B. Use 1,048,576 blocks -> 144 MiB per shard = 288 MiB total.
            n_el_shard = 1048576 * 256
            _write_custom_gguf(
                shard1,
                [
                    ("general.architecture", 8, _pack_str("deepseek2")),
                    ("general.name", 8, _pack_str("DeepSeek-MLA-Test")),
                    ("deepseek2.block_count", 4, struct.pack("<I", 61)),
                    ("deepseek2.embedding_length", 4, struct.pack("<I", 7168)),
                    ("deepseek2.attention.head_count_kv", 4, struct.pack("<I", 128)),
                    ("deepseek2.attention.key_length", 4, struct.pack("<I", 192)),
                    ("deepseek2.attention.kv_lora_rank", 4, struct.pack("<I", 512)),
                    ("deepseek2.attention.qk_rope_head_dim", 4, struct.pack("<I", 64)),
                    ("deepseek2.context_length", 4, struct.pack("<I", 131072)),
                ],
                [
                    ("token_embd.weight", (4096, 4096), 12),
                    ("blk.0.attn_kv_a_mqa.weight", (n_el_shard,), 12),
                ],
            )
            _write_custom_gguf(
                shard2,
                [("general.split.no", 4, struct.pack("<I", 1))],
                [("blk.31.ffn_gate.weight", (n_el_shard,), 12)],
            )

            # 3. VLM model with embedded vision/clip/mmproj projector tensors + matching mmproj sidecar
            vlm_p = td_p / "qwen-vl-7b-q4_k.gguf"
            mmproj_p = td_p / "mmproj-qwen-vl-f16.gguf"
            # 1048576 elems F16 (type 1, 2B/elem) = 2.0 MiB projector in main + 4.0 MiB in sidecar
            _write_custom_gguf(
                vlm_p,
                [
                    ("general.architecture", 8, _pack_str("qwen2vl")),
                    ("general.name", 8, _pack_str("Qwen-VL-Test")),
                    ("qwen2vl.block_count", 4, struct.pack("<I", 28)),
                    ("qwen2vl.embedding_length", 4, struct.pack("<I", 3584)),
                    ("qwen2vl.attention.head_count_kv", 4, struct.pack("<I", 4)),
                    ("qwen2vl.attention.key_length", 4, struct.pack("<I", 128)),
                ],
                [
                    ("blk.0.attn_q.weight", (n_el_shard,), 12),
                    ("vision.patch_embd.weight", (1048576,), 1),
                    ("clip.merger.weight", (1048576,), 1),
                ],
            )
            _write_custom_gguf(
                mmproj_p,
                [("general.architecture", 8, _pack_str("clip"))],
                [("mmproj.visual.fc1.weight", (2 * 1048576,), 1)],
            )

            scanned = scan_gguf_dir(td_p)
            self.assertEqual(len(scanned), 6)  # 4 quant files + 1 aggregated multi-shard + 1 VLM (mmproj not separate row)
            self.assertEqual(len(scan_models_dir(td_p)), 6)

            by_name = {s.model_name: s for s in scanned}
            mla = by_name["DeepSeek-MLA-Test"]
            self.assertEqual(mla.shard_count, 2)
            # Both shards (144 MiB + 144 MiB + ~9 MiB embd) must be aggregated (> 280 MiB, NOT ~153 MiB!)
            self.assertGreater(mla.total_weight_mib, 280.0)
            self.assertTrue(mla.is_mla)
            self.assertEqual(mla.kv_elems_per_layer_per_token, 512 + 64)
            # Exact MLA F16 KV: 61 * 1024 * 576 * 2 / (1024*1024) = 68.625 -> 68.62 MiB (NOT ~5856 MiB GQA!)
            self.assertAlmostEqual(mla.estimate_kv_mib(1024, "f16"), 68.62, places=1)

            vlm = by_name["Qwen-VL-Test"]
            # 2 MiB + 2 MiB embedded + 4 MiB paired mmproj sidecar = 8.0 MiB projector accounted
            self.assertAlmostEqual(vlm.vision_projector_mib, 8.0, places=1)
            self.assertGreaterEqual(vlm.total_weight_mib, 152.0)

    def test_synthesize_silicon_profile_marks_synthetic_probes_not_ok_and_prior(self) -> None:
        for pname, prof in BUILTIN_PROFILES.items():
            raw = synthesize_silicon_profile_json(prof)
            self.assertEqual(raw["provenance"], "PRIOR", msg=pname)
            self.assertTrue(raw["synthetic"], msg=pname)
            self.assertFalse(raw["probe1_cpu_imc"]["ok"], msg=pname)
            self.assertTrue(raw["probe1_cpu_imc"]["synthetic"], msg=pname)
            self.assertEqual(raw["probe1_cpu_imc"]["provenance"], "PRIOR", msg=pname)
            self.assertFalse(raw["derived"]["cpu"]["loaded_latency"]["ok"], msg=pname)
            self.assertGreater(raw["derived"]["cpu"]["loaded_latency"]["b_knee_20pct_gbps"], 0.0, msg=pname)
            if raw["gpu_available"]:
                for pkey in (
                    "probe2_pcie_bus",
                    "probe3_coupled_contention",
                    "probe4_gpu_control_path",
                    "probe5_gpu_mem_controller",
                ):
                    self.assertFalse(raw[pkey]["ok"], msg=f"{pname}:{pkey}")
                    self.assertTrue(raw[pkey]["synthetic"], msg=f"{pname}:{pkey}")
                    self.assertEqual(raw[pkey]["provenance"], "PRIOR", msg=f"{pname}:{pkey}")
                self.assertFalse(raw["derived"]["gpu_control"]["loggp"]["ok"], msg=pname)
                self.assertGreater(raw["derived"]["gpu_mem"]["peak_read_gbps"], 0.0, msg=pname)

            # SiliconModel.from_silicon_json must still load numeric priors cleanly
            smod = SiliconModel.from_silicon_json(raw)
            self.assertGreater(smod.bw_cpu_gbps, 0.0)

    def test_amd_ryzen_8845hs_64g_not_misclassified_as_strix_halo(self) -> None:
        with tempfile.TemporaryDirectory(prefix="orion_8845hs_") as td:
            root = pathlib.Path(td)
            drm = root / "drm"
            card_dev = drm / "card1" / "device"
            card_dev.mkdir(parents=True)
            (card_dev / "vendor").write_text("0x1002\n", encoding="utf-8")
            (card_dev / "device").write_text("0x15bf\n", encoding="utf-8")
            (card_dev / "mem_info_vram_total").write_text(str(512 * 1024 * 1024) + "\n", encoding="utf-8")
            (card_dev / "mem_info_vram_used").write_text(str(64 * 1024 * 1024) + "\n", encoding="utf-8")
            (card_dev / "mem_info_gtt_total").write_text(str(49152 * 1024 * 1024) + "\n", encoding="utf-8")
            (card_dev / "mem_info_gtt_used").write_text(str(1024 * 1024 * 1024) + "\n", encoding="utf-8")

            ttm = root / "ttm"
            ttm.mkdir(parents=True)
            pages_48g = (49152 * 1024 * 1024) // 4096
            (ttm / "pages_limit").write_text(f"{pages_48g}\n", encoding="utf-8")

            proc = root / "proc"
            proc.mkdir(parents=True)
            ram_kb = 64 * 1024 * 1024
            (proc / "meminfo").write_text(
                f"MemTotal:       {ram_kb} kB\n"
                f"MemAvailable:   {int(ram_kb * 0.90)} kB\n"
                f"SwapTotal:      0 kB\n"
                f"SwapFree:       0 kB\n",
                encoding="utf-8",
            )
            (proc / "cpuinfo").write_text(
                "processor\t: 0\nmodel name\t: AMD Ryzen 7 8845HS w/ Radeon 780M Graphics\n"
                "physical id\t: 0\ncore id\t: 0\ncpu cores\t: 8\n"
                "flags\t: avx2 fma f16c avx512f\n",
                encoding="utf-8",
            )

            def _which(name: str) -> str | None:
                return f"/usr/bin/{name}" if name == "rocminfo" else None

            def _cmd(cmd: list[str], **_: Any) -> Any:
                if cmd[0] == "rocminfo":
                    return SimpleNamespace(returncode=0, stdout="Name: gfx1103\nMarketing Name: AMD Radeon 780M\n")
                return SimpleNamespace(returncode=1, stdout="")

            det = detect_host_silicon(
                drm_root=drm,
                ttm_root=ttm,
                proc_root=proc,
                cmd_runner=_cmd,
                which_fn=_which,
                system_name="Linux",
            )
            self.assertEqual(det["profile_name"], "amd_uma_prior")
            self.assertEqual(det["gpu_arch"], "gfx1103")
            self.assertNotEqual(det["gpu_arch"], "gfx1151")
            self.assertLess(det["hardware_profile"].gpu_mem_bw_gbs, 100.0)
            self.assertTrue(any("uncalibrated" in w.lower() for w in det["os_warnings"]))

            # Explicit PCI ID 0x1586 (without gfx1151 string) DOES match Strix Halo
            (card_dev / "device").write_text("0x1586\n", encoding="utf-8")
            (proc / "cpuinfo").write_text(
                "processor\t: 0\nmodel name\t: AMD Engineering Sample\ncpu cores\t: 16\nflags\t: avx2\n",
                encoding="utf-8",
            )
            det_halo = detect_host_silicon(
                drm_root=drm,
                ttm_root=ttm,
                proc_root=proc,
                which_fn=lambda _: None,
                system_name="Linux",
            )
            self.assertEqual(det_halo["profile_name"], "strix-halo-128g")
            self.assertEqual(det_halo["hardware_profile"].gpu_mem_bw_gbs, 215.0)

    def test_nvml_field82_pstate_bar1_helper_and_numpy_optional_mem_bench(self) -> None:
        # 1. Unavailable NVML (non-NVIDIA host / missing library) falls back cleanly to None without crashing
        def _missing_loader(_name: str) -> Any:
            raise OSError("libnvidia-ml.so.1 not found")

        miss = probe_nvml_device_telemetry(0, lib_loader=_missing_loader)
        self.assertFalse(miss["available"])
        self.assertIsNone(miss["memory_temp_c"])
        self.assertIsNone(miss["pstate"])
        self.assertIsNone(miss["bar1_total_mib"])
        self.assertIsNone(miss["rebar_enabled"])

        # 2. Mocked NVML returning Field 82 (94 C), P2 pstate, and 24 GiB ReBAR BAR1
        seen_field_ids: list[int] = []

        class _MockNvmlLib:
            def __init__(self) -> None:
                self.shutdown_called = False

            def nvmlInit_v2(self) -> int:
                return 0

            def nvmlDeviceGetHandleByIndex_v2(self, idx: Any, handle_ptr: Any) -> int:
                ctypes.cast(handle_ptr, ctypes.POINTER(ctypes.c_void_p))[0] = ctypes.c_void_p(0x1234)
                return 0

            def nvmlDeviceGetFieldValues(self, _handle: Any, count: Any, values_arr: Any) -> int:
                for i in range(int(count.value)):
                    seen_field_ids.append(int(values_arr[i].fieldId))
                    if int(values_arr[i].fieldId) == NVML_FI_DEV_MEMORY_TEMP:
                        values_arr[i].nvmlReturn = 0
                        values_arr[i].valueType = 1  # NVML_VALUE_TYPE_UNSIGNED_INT
                        values_arr[i].value.uiVal = 94
                return 0

            def nvmlDeviceGetPerformanceState(self, _handle: Any, pstate_ptr: Any) -> int:
                ctypes.cast(pstate_ptr, ctypes.POINTER(ctypes.c_int))[0] = 2
                return 0

            def nvmlDeviceGetBAR1MemoryInfo(self, _handle: Any, bar1_ptr: Any) -> int:
                mib = 1024 * 1024
                bar1_obj = ctypes.cast(bar1_ptr, ctypes.POINTER(ctypes.c_ulonglong))
                bar1_obj[0] = 24576 * mib  # bar1Total
                bar1_obj[1] = 24000 * mib  # bar1Free
                bar1_obj[2] = 576 * mib    # bar1Used
                return 0

            def nvmlShutdown(self) -> int:
                self.shutdown_called = True
                return 0

        mock_lib = _MockNvmlLib()
        ok_nv = probe_nvml_device_telemetry(0, lib_loader=lambda _n: mock_lib)
        self.assertTrue(ok_nv["available"])
        self.assertEqual(seen_field_ids, [82])
        self.assertEqual(ok_nv["memory_temp_c"], 94.0)
        self.assertEqual(ok_nv["pstate"], 2)
        self.assertEqual(ok_nv["pstate_label"], "P2")
        self.assertEqual(ok_nv["bar1_total_mib"], 24576.0)
        self.assertEqual(ok_nv["bar1_used_mib"], 576.0)
        self.assertEqual(ok_nv["bar1_free_mib"], 24000.0)
        self.assertTrue(ok_nv["rebar_enabled"])
        self.assertTrue(mock_lib.shutdown_called)

        # 3. Verify benchmark_host_memory_gbs fallback runs without numpy
        with mock.patch.dict(sys.modules, {"numpy": None}):
            bw = benchmark_host_memory_gbs(array_mib=2, repeats=2)
            self.assertGreater(bw, 0.0)

    def test_inspect_remote_hf_gguf_range_fetch_mla_multishard_and_growth(self) -> None:
        def _pack_str(s: str) -> bytes:
            b = s.encode("utf-8")
            return struct.pack("<Q", len(b)) + b

        # Build a synthetic DeepSeek-MLA MoE GGUF header > 256 KiB (~320 KiB) followed by dummy weights
        # so range_fetcher must grow 256 KiB -> 512 KiB (< 2 MiB) and never download the weight tail.
        kvs = [
            ("general.architecture", 8, _pack_str("deepseek2")),
            ("general.name", 8, _pack_str("DeepSeek-V3-Remote-MLA")),
            ("deepseek2.block_count", 4, struct.pack("<I", 61)),
            ("deepseek2.embedding_length", 4, struct.pack("<I", 7168)),
            ("deepseek2.attention.head_count_kv", 4, struct.pack("<I", 128)),
            ("deepseek2.attention.key_length", 4, struct.pack("<I", 192)),
            ("deepseek2.attention.kv_lora_rank", 4, struct.pack("<I", 512)),
            ("deepseek2.attention.qk_rope_head_dim", 4, struct.pack("<I", 64)),
            ("deepseek2.expert_count", 4, struct.pack("<I", 256)),
            ("deepseek2.expert_used_count", 4, struct.pack("<I", 8)),
            ("deepseek2.context_length", 4, struct.pack("<I", 131072)),
        ]
        # Add dummy tensors so metadata exceeds 256 KiB (e.g. ~320 KiB), staying well under 2 MiB.
        n_el_main = 1048576 * 256  # 144 MiB in Q4_K (tid=12)
        tensors: list[tuple[str, tuple[int, ...], int]] = [
            ("token_embd.weight", (4096, 4096), 12),
            ("blk.0.attn_kv_a_mqa.weight", (n_el_main,), 12),
            ("blk.0.ffn_gate_exps.weight", (n_el_main * 4,), 12),
            ("vision.patch_embd.weight", (1048576,), 1),  # 2.0 MiB F16 projector
        ]
        for idx in range(7000):
            tensors.append((f"blk.0.meta_pad_{idx:05d}.weight", (32,), 12))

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
        header_len = len(buf)
        self.assertGreater(header_len, 256 * 1024)
        self.assertLess(header_len, 512 * 1024)
        # Pad simulated large file blob with 4 MiB tail that must never be fetched
        full_blob = bytes(buf) + (b"\xAA" * (4 * 1024 * 1024))
        total_remote_bytes = 2_147_483_648  # 2 GiB simulated shard size

        range_calls: list[tuple[str, int, int]] = []

        def _mock_range_fetcher(url: str, start: int, end: int) -> tuple[bytes, int]:
            range_calls.append((url, start, end))
            self.assertGreaterEqual(start, 0)
            self.assertLess(end, 2 * 1024 * 1024)
            return full_blob[start : end + 1], total_remote_bytes

        with mock.patch.dict(sys.modules, {"numpy": None}):
            spec = inspect_remote_hf_gguf(
                "hf://unsloth/DeepSeek-V3-GGUF/DeepSeek-V3-Q4_K-00001-of-00003.gguf",
                range_fetcher=_mock_range_fetcher,
            )

        # Must resolve HuggingFace URL, fetch non-overlapping 256 KiB -> next 256 KiB chunks, and probe 0-0 for shards 2 & 3
        self.assertEqual(
            range_calls[0],
            ("https://huggingface.co/unsloth/DeepSeek-V3-GGUF/resolve/main/DeepSeek-V3-Q4_K-00001-of-00003.gguf", 0, 262143),
        )
        self.assertEqual(
            range_calls[1],
            ("https://huggingface.co/unsloth/DeepSeek-V3-GGUF/resolve/main/DeepSeek-V3-Q4_K-00001-of-00003.gguf", 262144, 524287),
        )
        self.assertEqual(len(range_calls), 4)
        self.assertEqual(spec.model_name, "DeepSeek-V3-Remote-MLA")
        self.assertEqual(spec.quant, "Q4_K")
        self.assertEqual(spec.n_layers, 61)
        self.assertEqual(spec.n_experts, 256)
        self.assertEqual(spec.active_experts, 8)
        self.assertTrue(spec.is_mla)
        self.assertEqual(spec.kv_lora_rank, 512)
        self.assertEqual(spec.kv_elems_per_layer_per_token, 512 + 64)
        self.assertAlmostEqual(spec.vision_projector_mib, 2.0, places=1)
        self.assertEqual(spec.shard_count, 3)
        # 3 shards * 2 GiB = 6144 MiB summed via HEAD/total size
        self.assertAlmostEqual(spec.total_weight_mib, 6144.0, places=1)

    def test_inspect_remote_hf_safetensors_chandra2_deepseek_mla_and_awq_gptq_mlx(self) -> None:
        files: dict[str, str] = {
            # 1. Dense BF16 VLM (Chandra-OCR-2 / Qwen3.5 style with linear+full attention)
            "https://huggingface.co/datalab-to/chandra-ocr-2/resolve/main/config.json": json.dumps(
                {
                    "architectures": ["Qwen3_5ForConditionalGeneration"],
                    "model_type": "qwen3_5",
                    "torch_dtype": "bfloat16",
                    "text_config": {
                        "hidden_size": 2560,
                        "num_hidden_layers": 32,
                        "num_attention_heads": 16,
                        "num_key_value_heads": 4,
                        "head_dim": 256,
                        "intermediate_size": 9216,
                        "vocab_size": 248320,
                        "max_position_embeddings": 65536,
                        "layer_types": ["linear_attention"] * 24 + ["full_attention"] * 8,
                    },
                    "vision_config": {
                        "hidden_size": 1152,
                        "depth": 27,
                        "intermediate_size": 4304,
                    },
                }
            ),
            "https://huggingface.co/datalab-to/chandra-ocr-2/resolve/main/model.safetensors.index.json": json.dumps(
                {
                    "metadata": {"total_size": 10737418240},  # 10 GiB = 10240 MiB
                    "weight_map": {
                        "model.language_model.embed_tokens.weight": "model-00001-of-00003.safetensors",
                        "model.visual.patch_embed.proj.weight": "model-00002-of-00003.safetensors",
                        "model.visual.merger.mlp.0.weight": "model-00003-of-00003.safetensors",
                    },
                }
            ),
            # 2. DeepSeek MLA MoE FP8
            "https://huggingface.co/deepseek-ai/DeepSeek-R1/resolve/main/config.json": json.dumps(
                {
                    "architectures": ["DeepseekV3ForCausalLM"],
                    "model_type": "deepseek_v3",
                    "hidden_size": 7168,
                    "num_hidden_layers": 61,
                    "num_attention_heads": 128,
                    "num_key_value_heads": 128,
                    "head_dim": 128,
                    "kv_lora_rank": 512,
                    "qk_rope_head_dim": 64,
                    "qk_nope_head_dim": 128,
                    "v_head_dim": 128,
                    "q_lora_rank": 1536,
                    "num_local_experts": 256,
                    "num_experts_per_tok": 8,
                    "moe_intermediate_size": 2048,
                    "intermediate_size": 18432,
                    "first_k_dense_replace": 3,
                    "n_shared_experts": 1,
                    "vocab_size": 129280,
                    "max_position_embeddings": 131072,
                    "torch_dtype": "bfloat16",
                    "quantization_config": {"quant_method": "fp8", "activation_scheme": "dynamic"},
                }
            ),
            "https://huggingface.co/deepseek-ai/DeepSeek-R1/resolve/main/model.safetensors.index.json": json.dumps(
                {
                    "metadata": {"total_size": 671000000000},
                    "weight_map": {
                        "model.layers.0.self_attn.kv_a_proj_with_mqa.weight": "model-00001-of-00163.safetensors",
                        "model.layers.3.mlp.experts.0.gate_proj.weight": "model-00002-of-00163.safetensors",
                        "model.layers.60.mlp.experts.255.down_proj.weight": "model-00163-of-00163.safetensors",
                    },
                }
            ),
            # 3. AWQ without index.json (config-only fallback)
            "https://huggingface.co/Qwen/Qwen3-8B-AWQ/resolve/main/config.json": json.dumps(
                {
                    "model_type": "qwen3",
                    "hidden_size": 4096,
                    "num_hidden_layers": 36,
                    "num_attention_heads": 32,
                    "num_key_value_heads": 8,
                    "head_dim": 128,
                    "intermediate_size": 12288,
                    "vocab_size": 151936,
                    "torch_dtype": "float16",
                    "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128},
                }
            ),
            # 4. MLX 4-bit
            "https://huggingface.co/mlx-community/Qwen3-4B-4bit/resolve/main/config.json": json.dumps(
                {
                    "model_type": "qwen3",
                    "hidden_size": 2560,
                    "num_hidden_layers": 36,
                    "num_attention_heads": 32,
                    "num_key_value_heads": 8,
                    "head_dim": 128,
                    "intermediate_size": 9728,
                    "vocab_size": 151936,
                    "quantization": {"group_size": 64, "bits": 4},
                }
            ),
        }

        fetched_urls: list[str] = []

        def _mock_http_fetcher(url: str) -> bytes:
            fetched_urls.append(url)
            if url not in files:
                raise FileNotFoundError(url)
            return files[url].encode("utf-8")

        with mock.patch.dict(sys.modules, {"numpy": None}):
            chandra = inspect_remote_hf_safetensors("hf://datalab-to/chandra-ocr-2", http_fetcher=_mock_http_fetcher)
            ds = inspect_remote_hf_safetensors("hf://deepseek-ai/DeepSeek-R1", http_fetcher=_mock_http_fetcher)
            awq = inspect_remote_hf_safetensors("hf://Qwen/Qwen3-8B-AWQ", http_fetcher=_mock_http_fetcher)
            mlx = inspect_remote_hf_safetensors("hf://mlx-community/Qwen3-4B-4bit", http_fetcher=_mock_http_fetcher)

            rep = run_fit_matrix(
                "rtx3090",
                hf_uris=["hf://datalab-to/chandra-ocr-2", "hf://Qwen/Qwen3-8B-AWQ"],
                http_fetcher=_mock_http_fetcher,
            )

        self.assertEqual(chandra.model_name, "chandra-ocr-2")
        self.assertEqual(chandra.quant, "BF16")
        self.assertEqual(chandra.n_layers, 32)
        self.assertEqual(chandra.n_kv_layers, 8)
        self.assertEqual(chandra.shard_count, 3)
        self.assertAlmostEqual(chandra.total_weight_mib, 10240.0, places=1)
        self.assertGreater(chandra.vision_projector_mib, 500.0)

        self.assertEqual(ds.model_name, "DeepSeek-R1")
        self.assertEqual(ds.quant, "FP8")
        self.assertTrue(ds.is_mla)
        self.assertEqual(ds.kv_lora_rank, 512)
        self.assertEqual(ds.kv_elems_per_layer_per_token, 576)
        self.assertEqual(ds.n_experts, 256)
        self.assertEqual(ds.active_experts, 8)
        self.assertEqual(ds.shard_count, 3)
        self.assertGreater(ds.expert_weight_mib, 500000.0)
        self.assertGreater(ds.params_b, 600.0)

        self.assertEqual(awq.quant, "AWQ")
        self.assertGreater(awq.total_weight_mib, 3000.0)
        self.assertLess(awq.total_weight_mib, 6500.0)
        self.assertEqual(mlx.quant, "MLX4")
        self.assertGreater(mlx.total_weight_mib, 1500.0)

        self.assertEqual(rep["source_kind"], "hf_remote")
        self.assertEqual(len(rep["models"]), 2)
        for m in rep["models"]:
            self.assertEqual(m["placement_mode"], "FULL_GPU")
            self.assertGreater(m["pred_tg_tps"], 0.0)
            self.assertGreater(m["pred_pp512_tps"], 0.0)

    def test_lm_head_tied_untied_ple_dflash_and_safetensors_accounting(self) -> None:
        from rooflab.layer_model import analyze_layer_xray, load_silicon_roofs

        def _pack_str(s: str) -> bytes:
            b = s.encode("utf-8")
            return struct.pack("<Q", len(b)) + b

        def _write_custom_gguf(
            out_path: pathlib.Path,
            kvs: list[tuple[str, int, bytes]],
            tensors: list[tuple[str, tuple[int, ...], int]],
        ) -> None:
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
            out_path.write_bytes(bytes(buf))

        # F16 (tid=1): 2 bytes/elem -> 524,288 elems = 1.0 MiB exact
        elem_per_mib_f16 = 512 * 1024

        with tempfile.TemporaryDirectory(prefix="orion_lm_head_fit_") as td:
            td_p = pathlib.Path(td)

            # 1. Tied GGUF (Gemma-4-26B pattern): token_embd.weight present, output.weight absent,
            #    plus token_embd_norm.weight (8 KiB F32) which must stay in shared_weight_mib.
            tied_p = td_p / "gemma4-tied-moe.gguf"
            _write_custom_gguf(
                tied_p,
                [
                    ("general.architecture", 8, _pack_str("gemma4")),
                    ("general.name", 8, _pack_str("Gemma4-Tied-Test")),
                    ("gemma4.block_count", 4, struct.pack("<I", 30)),
                    ("gemma4.embedding_length", 4, struct.pack("<I", 2816)),
                    ("gemma4.expert_count", 4, struct.pack("<I", 128)),
                    ("gemma4.expert_used_count", 4, struct.pack("<I", 8)),
                    ("gemma4.attention.head_count_kv", 4, struct.pack("<I", 8)),
                    ("gemma4.attention.key_length", 4, struct.pack("<I", 256)),
                ],
                [
                    ("token_embd.weight", (400 * elem_per_mib_f16,), 1),       # 400.0 MiB tied lm_head
                    ("token_embd_norm.weight", (2048,), 0),                     # 8 KiB F32 (0.0078 MiB) -> shared
                    ("blk.0.attn_q.weight", (1000 * elem_per_mib_f16,), 1),     # 1000.0 MiB shared
                    ("blk.0.ffn_gate_exps.weight", (1600 * elem_per_mib_f16,), 1),  # 1600.0 MiB (100.0 active)
                ],
            )
            tied_spec = load_gguf_fit_spec(tied_p)
            self.assertTrue(tied_spec.tied_embeddings)
            self.assertAlmostEqual(tied_spec.lm_head_mib, 400.0, places=2)
            self.assertAlmostEqual(tied_spec.token_embd_mib, 0.0, places=2)
            self.assertAlmostEqual(tied_spec.shared_weight_mib, 1000.01, places=2)
            self.assertAlmostEqual(tied_spec.active_weight_mib, 1500.01, places=1)
            self.assertAlmostEqual(
                tied_spec.shared_weight_mib + tied_spec.expert_weight_mib + tied_spec.lm_head_mib + tied_spec.token_embd_mib,
                tied_spec.total_weight_mib,
                places=1,
            )

            # Verify evaluate_model_fit propagates lm_head_mib into ceiling and HYBRID_MOE_CACHE placement
            rtx_env = resolve_fit_hardware("sm_86")
            tied_fit = evaluate_model_fit(tied_spec, rtx_env)
            self.assertAlmostEqual(tied_fit.active_weight_mib, round(tied_spec.active_weight_mib, 1), places=1)
            exp_ceil_rtx = rtx_env.silicon.bw_gpu_gbps / ((tied_spec.active_weight_mib * 1024.0 * 1024.0) / 1e9)
            self.assertAlmostEqual(tied_fit.silicon_ceiling_tg_tps, round(exp_ceil_rtx, 2), places=1)

            # Verify evaluate_model_fit enforces lm_head_mib in HYBRID_MOE_CACHE eligibility & primary budget
            min_kv = tied_spec.estimate_kv_mib(8192, "q8_0")
            self.assertAlmostEqual(min_kv, 1020.0, places=1)
            just_below_hyb = resolve_fit_hardware(
                rtx_env.silicon,
                vram_usable_mib=2500.0,  # > shared(1000)+200+1020+128=2348, < +lm_head(400)=2748
                host_ram_usable_mib=16000.0,
                graph_vram_floor_mib=0.0,
                runtime_overhead_mib=200.0,
            )
            self.assertEqual(evaluate_model_fit(tied_spec, just_below_hyb).placement_mode, "CPU_ONLY")

            tight_hyb_env = resolve_fit_hardware(
                rtx_env.silicon,
                vram_usable_mib=2900.0,
                host_ram_usable_mib=16000.0,
                graph_vram_floor_mib=0.0,
                runtime_overhead_mib=200.0,
            )
            hyb_fit = evaluate_model_fit(tied_spec, tight_hyb_env)
            self.assertEqual(hyb_fit.placement_mode, "HYBRID_MOE_CACHE")
            self.assertGreaterEqual(hyb_fit.est_primary_mem_mib, tied_spec.shared_weight_mib + tied_spec.lm_head_mib + 200.0)

            # 2. Untied GGUF (Qwen3.6-35B pattern): token_embd.weight + output.weight
            untied_p = td_p / "qwen36-untied.gguf"
            _write_custom_gguf(
                untied_p,
                [
                    ("general.architecture", 8, _pack_str("qwen35moe")),
                    ("general.name", 8, _pack_str("Qwen36-Untied-Test")),
                    ("qwen35moe.block_count", 4, struct.pack("<I", 40)),
                    ("qwen35moe.embedding_length", 4, struct.pack("<I", 2048)),
                    ("qwen35moe.expert_count", 4, struct.pack("<I", 64)),
                    ("qwen35moe.expert_used_count", 4, struct.pack("<I", 8)),
                ],
                [
                    ("token_embd.weight", (512 * elem_per_mib_f16,), 1),        # 512.0 MiB lookup only
                    ("output.weight", (384 * elem_per_mib_f16,), 1),            # 384.0 MiB active lm_head
                    ("blk.0.attn_q.weight", (600 * elem_per_mib_f16,), 1),      # 600.0 MiB shared
                    ("blk.0.ffn_gate_exps.weight", (800 * elem_per_mib_f16,), 1),   # 800.0 MiB (100.0 active)
                ],
            )
            untied_spec = load_gguf_fit_spec(untied_p)
            self.assertFalse(untied_spec.tied_embeddings)
            self.assertAlmostEqual(untied_spec.lm_head_mib, 384.0, places=2)
            self.assertAlmostEqual(untied_spec.token_embd_mib, 512.0, places=2)
            self.assertAlmostEqual(untied_spec.shared_weight_mib, 600.0, places=2)
            self.assertAlmostEqual(untied_spec.active_weight_mib, 600.0 + 384.0 + 100.0, places=2)

            # 3. Gemma-4-E2B PLE GGUF: token_embd.weight is tied lm_head (active),
            #    while per_layer_token_embd.weight stays lookup-only in token_embd_mib (excluded from active).
            ple_p = td_p / "gemma4-e2b-ple.gguf"
            _write_custom_gguf(
                ple_p,
                [
                    ("general.architecture", 8, _pack_str("gemma4")),
                    ("general.name", 8, _pack_str("Gemma4-E2B-PLE-Test")),
                    ("gemma4.block_count", 4, struct.pack("<I", 35)),
                    ("gemma4.embedding_length", 4, struct.pack("<I", 1536)),
                ],
                [
                    ("token_embd.weight", (216 * elem_per_mib_f16,), 1),            # 216.0 MiB active tied lm_head
                    ("per_layer_token_embd.weight", (1260 * elem_per_mib_f16,), 1), # 1260.0 MiB PLE lookup only
                    ("blk.0.ffn_gate.weight", (1008 * elem_per_mib_f16,), 1),       # 1008.0 MiB shared
                ],
            )
            ple_spec = load_gguf_fit_spec(ple_p)
            self.assertTrue(ple_spec.tied_embeddings)
            self.assertAlmostEqual(ple_spec.lm_head_mib, 216.0, places=2)
            self.assertAlmostEqual(ple_spec.token_embd_mib, 1260.0, places=2)
            self.assertAlmostEqual(ple_spec.shared_weight_mib, 1008.0, places=2)
            self.assertAlmostEqual(ple_spec.active_weight_mib, 1008.0 + 216.0, places=2)
            self.assertAlmostEqual(ple_spec.total_weight_mib, 1008.0 + 216.0 + 1260.0, places=2)

            # 4. DFlash drafter GGUF: neither token_embd.weight nor output.weight -> lm_head_mib == 0
            dft_p = td_p / "dflash-drafter.gguf"
            _write_custom_gguf(
                dft_p,
                [
                    ("general.architecture", 8, _pack_str("dflash")),
                    ("general.name", 8, _pack_str("DFlash-Drafter-Test")),
                    ("dflash.block_count", 4, struct.pack("<I", 6)),
                    ("dflash.embedding_length", 4, struct.pack("<I", 2048)),
                ],
                [
                    ("blk.0.attn_q.weight", (290 * elem_per_mib_f16,), 1),
                ],
            )
            dft_spec = load_gguf_fit_spec(dft_p)
            self.assertFalse(dft_spec.tied_embeddings)
            self.assertEqual(dft_spec.lm_head_mib, 0.0)
            self.assertEqual(dft_spec.token_embd_mib, 0.0)
            self.assertAlmostEqual(dft_spec.active_weight_mib, dft_spec.shared_weight_mib, places=2)

        # 5. Remote HF safetensors: tie_word_embeddings=True vs False + X-Ray embed_lm_head_mib bridge
        def _st_fetcher(tied_flag: bool) -> Callable[[str], bytes]:
            cfg_json = json.dumps(
                {
                    "model_type": "qwen3",
                    "hidden_size": 2560,
                    "num_hidden_layers": 32,
                    "num_attention_heads": 20,
                    "num_key_value_heads": 4,
                    "intermediate_size": 6912,
                    "vocab_size": 200000,
                    "tie_word_embeddings": tied_flag,
                }
            )
            idx_json = json.dumps(
                {
                    "metadata": {"total_size": 4000 * 1024 * 1024},
                    "weight_map": {"model.layers.0.self_attn.q_proj.weight": "model-00001-of-00001.safetensors"},
                }
            )

            def _fetch(url: str) -> bytes:
                if url.endswith("config.json"):
                    return cfg_json.encode("utf-8")
                if url.endswith("model.safetensors.index.json"):
                    return idx_json.encode("utf-8")
                raise FileNotFoundError(url)

            return _fetch

        st_tied = inspect_remote_hf_safetensors("hf://org/qwen3-tied", http_fetcher=_st_fetcher(True))
        st_untied = inspect_remote_hf_safetensors("hf://org/qwen3-untied", http_fetcher=_st_fetcher(False))
        self.assertTrue(st_tied.tied_embeddings)
        self.assertEqual(st_tied.token_embd_mib, 0.0)
        self.assertGreater(st_tied.lm_head_mib, 100.0)
        self.assertAlmostEqual(st_tied.active_weight_mib, st_tied.shared_weight_mib + st_tied.lm_head_mib, places=2)

        self.assertFalse(st_untied.tied_embeddings)
        self.assertGreater(st_untied.token_embd_mib, 100.0)
        self.assertGreater(st_untied.lm_head_mib, 100.0)
        self.assertAlmostEqual(st_untied.active_weight_mib, st_untied.shared_weight_mib + st_untied.lm_head_mib, places=2)

        # Verify cli.py embed_lm_head_mib handoff preserves tied lm_head bytes into layer_model
        md_tied = asdict(st_tied)
        md_tied["is_sparse_moe"] = bool(st_tied.is_sparse_moe)
        md_tied["embed_lm_head_mib"] = (
            float(st_tied.lm_head_mib)
            if st_tied.tied_embeddings
            else (float(st_tied.token_embd_mib) + float(st_tied.lm_head_mib))
        )
        rep_xray = analyze_layer_xray(md_tied, load_silicon_roofs("rtx3090"))
        self.assertAlmostEqual(
            rep_xray.breakdown.embed_lm_head_mb_per_tok,
            (st_tied.lm_head_mib * 1024.0 * 1024.0) / 1e6,
            places=1,
        )

    def test_looped_transformer_gguf_active_weight_accounting(self) -> None:
        """Prove looped transformers multiply per-token active reads without inflating physical VRAM."""
        import struct

        def _pack_str(s: str) -> bytes:
            b = s.encode("utf-8")
            return struct.pack("<Q", len(b)) + b

        def _pack_bool_array(vals: list[bool]) -> bytes:
            return struct.pack("<IQ", 7, len(vals)) + b"".join(struct.pack("<?", bool(v)) for v in vals)

        def _write_gguf(
            out_path: pathlib.Path,
            kvs: list[tuple[str, int, bytes]],
            tensors: list[tuple[str, tuple[int, ...], int]],
        ) -> None:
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
            out_path.write_bytes(bytes(buf))

        # F16 (tid=1): 2 bytes/elem -> 524,288 elems = 1.0 MiB exact
        elem_per_mib_f16 = 512 * 1024

        # Build 24 physical blocks matching Inkling-2-Mini geometry:
        # prelude [0..6): 6 blks, core [6..18): 12 blks (loop x3 + loop_* ctrl x2), epilogue [18..24): 6 blks.
        blk_tensors: list[tuple[str, tuple[int, ...], int]] = [
            ("token_embd.weight", (460 * elem_per_mib_f16,), 1),  # 460 MiB lookup only
            ("output.weight", (360 * elem_per_mib_f16,), 1),      # 360 MiB active lm_head (1x)
        ]
        for bi in range(24):
            # 28 MiB regular shared + 544 MiB experts (8/128 = 34 MiB active) per physical block
            blk_tensors.append((f"blk.{bi}.attn_q.weight", (28 * elem_per_mib_f16,), 1))
            blk_tensors.append((f"blk.{bi}.ffn_gate_exps.weight", (544 * elem_per_mib_f16,), 1))
            if 6 <= bi < 18:
                # 9 MiB loop controller per core block (runs on passes 1..2 -> 2x total, 1x extra)
                blk_tensors.append((f"blk.{bi}.loop_q_ctrl_down.weight", (9 * elem_per_mib_f16,), 1))

        swa_pat = [True, True, True, True, True, False] * 4  # 20 SWA + 4 Global across 24 phys blocks

        with tempfile.TemporaryDirectory(prefix="orion_looped_fit_") as td:
            td_p = pathlib.Path(td)

            # 1. Core-looped GGUF (inkling2_loop pattern: blocks [6, 18) x 3 -> 48 logical passes)
            looped_p = td_p / "inkling2-loop-test.gguf"
            _write_gguf(
                looped_p,
                [
                    ("general.architecture", 8, _pack_str("inkling2_loop")),
                    ("general.name", 8, _pack_str("Inkling2-Loop-Test")),
                    ("inkling2_loop.block_count", 4, struct.pack("<I", 24)),
                    ("inkling2_loop.embedding_length", 4, struct.pack("<I", 2304)),
                    ("inkling2_loop.expert_count", 4, struct.pack("<I", 128)),
                    ("inkling2_loop.expert_used_count", 4, struct.pack("<I", 8)),
                    ("inkling2_loop.attention.head_count_kv", 4, struct.pack("<I", 8)),
                    ("inkling2_loop.attention.key_length", 4, struct.pack("<I", 128)),
                    ("inkling2_loop.attention.sliding_window", 4, struct.pack("<I", 1024)),
                    ("inkling2_loop.attention.sliding_window_pattern", 9, _pack_bool_array(swa_pat)),
                    ("inkling2_loop.loop.start", 4, struct.pack("<I", 6)),
                    ("inkling2_loop.loop.end", 4, struct.pack("<I", 18)),
                    ("inkling2_loop.loop.count", 4, struct.pack("<I", 3)),
                ],
                blk_tensors,
            )
            spec_loop = load_gguf_fit_spec(looped_p)
            # Physical VRAM weights MUST stay un-multiplied
            phys_shared = 24 * 28.0 + 12 * 9.0  # 780.0 MiB
            phys_exp = 24 * 544.0               # 13056.0 MiB
            phys_total = 460.0 + 360.0 + phys_shared + phys_exp
            self.assertAlmostEqual(spec_loop.shared_weight_mib, phys_shared, places=2)
            self.assertAlmostEqual(spec_loop.expert_weight_mib, phys_exp, places=2)
            self.assertAlmostEqual(spec_loop.total_weight_mib, phys_total, places=2)
            # Loop metadata & logical KV slots
            self.assertEqual(spec_loop.loop_count, 3)
            self.assertEqual(spec_loop.loop_start, 6)
            self.assertEqual(spec_loop.loop_end, 18)
            self.assertEqual(spec_loop.n_layers, 24)
            self.assertEqual(spec_loop.n_logical_layers, 48)
            self.assertEqual(spec_loop.n_kv_layers, 48)
            self.assertEqual(spec_loop.n_swa_layers, 40)
            # Per-token active read bytes:
            # extra shared = 12 * 28 * (3 - 1) + 12 * 9 * (3 - 2) = 672 + 108 = 780 MiB
            # extra exp pool = 12 * 544 * (3 - 1) = 13056 MiB -> active extra exp = 13056 * (8/128) = 816 MiB
            exp_active_shared = phys_shared + 780.0
            exp_active_exp = (phys_exp + 13056.0) * (8.0 / 128.0)  # 1632.0 MiB
            exp_active_total = exp_active_shared + 360.0 + exp_active_exp  # 3552.0 MiB (~3.725 GB)
            self.assertAlmostEqual(spec_loop.loop_extra_shared_mib, 780.0, places=2)
            self.assertAlmostEqual(spec_loop.loop_extra_expert_mib, 13056.0, places=2)
            self.assertAlmostEqual(spec_loop.active_weight_mib, exp_active_total, places=2)

            rtx_env = resolve_fit_hardware("sm_86")
            fit_loop = evaluate_model_fit(spec_loop, rtx_env)
            self.assertEqual(fit_loop.placement_mode, "FULL_GPU")
            self.assertAlmostEqual(fit_loop.total_weight_mib, round(phys_total, 1), places=1)
            self.assertAlmostEqual(fit_loop.active_weight_mib, round(exp_active_total, 1), places=1)
            exp_ceil = rtx_env.silicon.bw_gpu_gbps / ((exp_active_total * 1024.0 * 1024.0) / 1e9)
            self.assertAlmostEqual(fit_loop.silicon_ceiling_tg_tps, round(exp_ceil, 2), places=1)
            self.assertTrue(any("Looped transformer" in h for h in fit_loop.diagnostic_hints))

            # 2. Non-looped control GGUF (identical tensors, no loop metadata -> 100% unchanged)
            nonloop_p = td_p / "nonloop-control.gguf"
            _write_gguf(
                nonloop_p,
                [
                    ("general.architecture", 8, _pack_str("qwen3moe")),
                    ("general.name", 8, _pack_str("NonLoop-Control")),
                    ("qwen3moe.block_count", 4, struct.pack("<I", 24)),
                    ("qwen3moe.embedding_length", 4, struct.pack("<I", 2304)),
                    ("qwen3moe.expert_count", 4, struct.pack("<I", 128)),
                    ("qwen3moe.expert_used_count", 4, struct.pack("<I", 8)),
                ],
                blk_tensors,
            )
            spec_plain = load_gguf_fit_spec(nonloop_p)
            self.assertEqual(spec_plain.loop_count, 1)
            self.assertEqual(spec_plain.n_logical_layers, 24)
            self.assertEqual(spec_plain.loop_extra_shared_mib, 0.0)
            self.assertEqual(spec_plain.loop_extra_expert_mib, 0.0)
            plain_active = phys_shared + 360.0 + phys_exp * (8.0 / 128.0)  # 1956.0 MiB
            self.assertAlmostEqual(spec_plain.active_weight_mib, plain_active, places=2)
            self.assertGreater(spec_loop.active_weight_mib, 1.8 * spec_plain.active_weight_mib)

            # 3. Full-model looped GGUF (nanbeige `<arch>.num_loops` pattern: all 12 blocks x 2 -> 24 logical)
            full_tensors = [
                ("token_embd.weight", (200 * elem_per_mib_f16,), 1),  # tied lm_head (1x)
            ] + [
                (f"blk.{bi}.attn_q.weight", (50 * elem_per_mib_f16,), 1)
                for bi in range(12)
            ]
            nanbeige_p = td_p / "nanbeige-full-loop.gguf"
            _write_gguf(
                nanbeige_p,
                [
                    ("general.architecture", 8, _pack_str("nanbeige")),
                    ("general.name", 8, _pack_str("Nanbeige-Loop-Test")),
                    ("nanbeige.block_count", 4, struct.pack("<I", 12)),
                    ("nanbeige.embedding_length", 4, struct.pack("<I", 2048)),
                    ("nanbeige.num_loops", 4, struct.pack("<I", 2)),
                ],
                full_tensors,
            )
            spec_nb = load_gguf_fit_spec(nanbeige_p)
            self.assertEqual(spec_nb.loop_count, 2)
            self.assertEqual(spec_nb.loop_start, 0)
            self.assertEqual(spec_nb.loop_end, 12)
            self.assertEqual(spec_nb.n_logical_layers, 24)
            self.assertEqual(spec_nb.n_kv_layers, 24)
            self.assertAlmostEqual(spec_nb.total_weight_mib, 800.0, places=2)
            self.assertAlmostEqual(spec_nb.shared_weight_mib, 600.0, places=2)
            self.assertAlmostEqual(spec_nb.lm_head_mib, 200.0, places=2)
            # Active = 600 * 2 (looped blocks) + 200 * 1 (lm_head) = 1400.0 MiB
            self.assertAlmostEqual(spec_nb.active_weight_mib, 1400.0, places=2)


class TestApiBench(unittest.TestCase):
    def _assert_ascii_78_cols(self, table: str) -> None:
        self.assertNotIn("\u2014", table)
        self.assertNotIn("\u2013", table)
        self.assertTrue(all(ord(c) < 128 for c in table))
        for line in table.splitlines():
            self.assertLessEqual(len(line), 78, f"Line exceeded 78 cols ({len(line)}): {line}")

    def test_sse_concurrency_sweep_memory_bw_bound_and_timings_retry(self) -> None:
        # Use ~136 ms simulated server sleep per request so 4-way concurrency stays
        # comfortably above 2.0x of C=1 even under noisy 3-core macOS/Windows CI scheduling.
        srv = _make_mock_sse_server(
            ttft_s=0.04,
            token_delay_s=0.008,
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
        # Use ~430 ms of serialized server work across 3 rounds (~1.29 s at C=1) so a
        # single virtualized CI VM scheduling stall (macOS/Windows) cannot inflate C=4/C=1 >= 1.25x.
        srv = _make_mock_sse_server(
            ttft_s=0.08,
            token_delay_s=0.05,
            n_tokens=8,
            serialize_requests=True,
        )
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
            rep = run_api_bench(
                url,
                concurrency=(1, 2, 4),
                rounds=3,
                warmup=1,
                max_tokens=32,
                poll_memory=False,
            )
        finally:
            srv.shutdown()
            srv.server_close()

        self.assertIn(rep["roofline_verdict"]["verdict"], ("COMPUTE_BOUND", "KV_OR_GRAPH_CLIFF"))
        self.assertLess(rep["levels"][-1]["scaling_vs_c1"], 1.25)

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
            self.assertAlmostEqual(snap["free_mib"], (512.0 + 106000.0) - (512.0 + 24576.0), places=1)


class TestCliFitAndBenchApi(unittest.TestCase):
    def test_cli_fit_strix_halo_and_auto(self) -> None:
        import contextlib
        import io
        from rooflab import cli

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(["fit", "--profile", "strix-halo"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("ROOFLAB MODEL FIT MATRIX", out)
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
        from rooflab import cli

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
            self.assertIn("ROOFLAB API BENCH", out)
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

    def test_cli_probe_list_engines_and_tier_b_zero_numpy(self) -> None:
        import contextlib
        import io
        import subprocess

        # 1. Fresh-process zero-numpy check for `python3 -B -m rooflab probe --list-engines` and lazy exports
        script = (
            "import json, sys\n"
            "sys.modules['numpy'] = None\n"
            "import rooflab\n"
            "from rooflab import cli\n"
            "assert callable(rooflab.inspect_remote_hf_gguf)\n"
            "assert callable(rooflab.inspect_remote_hf_safetensors)\n"
            "assert callable(rooflab.detect_available_engines)\n"
            "assert callable(rooflab.run_tier_b_probe)\n"
            "assert cli.main(['probe', '--list-engines', '--json']) == 0\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", script],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        listed = json.loads(proc.stdout)
        names = [e["name"] for e in listed["engines"]]
        self.assertEqual(names, ["llamacpp", "vllm", "sglang", "ollama", "mlx", "openai-http"])

        # 2. ASCII table formatting for `rooflab probe --list-engines`
        from rooflab import cli as rooflab_cli

        buf_tbl = io.StringIO()
        with mock.patch.dict(sys.modules, {"numpy": None}):
            with contextlib.redirect_stdout(buf_tbl):
                rc_tbl = rooflab_cli.main(["probe", "--list-engines"])
        self.assertEqual(rc_tbl, 0)
        tbl_out = buf_tbl.getvalue()
        self.assertIn("ROOFLAB AVAILABLE INFERENCE ENGINES", tbl_out)
        self.assertIn("llamacpp", tbl_out)
        self.assertIn("vllm", tbl_out)
        for line in tbl_out.splitlines():
            self.assertLessEqual(len(line), 78)

        # 3. `rooflab probe --engine --test-backend-ops ... --llama-bench ... --model ... --backend ... --out ...`
        with tempfile.TemporaryDirectory(prefix="orion_cli_tierb_") as td:
            out_v4 = pathlib.Path(td) / "silicon_profile_v4.json"
            captured: dict[str, Any] = {}

            def _fake_run_tier_b(**kwargs: Any) -> dict[str, Any]:
                captured.update(kwargs)
                return {
                    "schema_version": "4.0.0",
                    "gpu_available": True,
                    "host_meta": {"cpu_model": "MockCPU", "physical_cores": 8, "total_ram_mib": 65536},
                    "gpu_device": {"name": "MockGPU", "arch": "sm_86", "total_vram_mib": 24576},
                    "facts": {
                        "gpu_mem_bw_gbps": {"value": 812.5, "prov": "MEAS", "tier": "B"},
                        "cpu_mem_bw_gbps": {"value": 54.2, "prov": "MEAS", "tier": "B"},
                        "flash_attn_long_ctx_floor_us": {"value": 420.0, "prov": "MEAS", "tier": "B"},
                    },
                    "tier_b": {
                        "status": "MEASURED",
                        "target_devices": ["CUDA0"],
                        "eta_q": {"Q4_K": {"1": 0.91, "4": 0.85, "8": 0.79}},
                    },
                }

            buf_eng = io.StringIO()
            with mock.patch.dict(sys.modules, {"numpy": None}):
                with mock.patch("rooflab.tier_b_probe.run_tier_b_probe", side_effect=_fake_run_tier_b):
                    with contextlib.redirect_stdout(buf_eng):
                        rc_eng = rooflab_cli.main(
                            [
                                "probe",
                                "--engine",
                                "--test-backend-ops",
                                "/mock/test-backend-ops",
                                "--llama-bench",
                                "/mock/llama-bench-a",
                                "--llama-bench",
                                "/mock/llama-bench-b",
                                "--model",
                                "/mock/model.gguf",
                                "--backend",
                                "CUDA0,CPU",
                                "--out",
                                str(out_v4),
                            ]
                        )
            self.assertEqual(rc_eng, 0)
            self.assertEqual(captured["test_backend_ops_bin"], "/mock/test-backend-ops")
            self.assertEqual(captured["llama_bench_bin"], ["/mock/llama-bench-a", "/mock/llama-bench-b"])
            self.assertEqual(captured["model_path"], "/mock/model.gguf")
            self.assertEqual(captured["backend"], "CUDA0,CPU")
            self.assertEqual(captured["out_path"], str(out_v4))
            self.assertTrue(out_v4.is_file())
            written = json.loads(out_v4.read_text(encoding="utf-8"))
            self.assertEqual(written["facts"]["gpu_mem_bw_gbps"]["prov"], "MEAS")
            self.assertIn("ROOFLAB TIER-B ENGINE AUTO-CALIBRATOR", buf_eng.getvalue())

    def test_cli_fit_hf_and_autopilot_multi_engine_zero_numpy(self) -> None:
        import contextlib
        import io
        from rooflab import cli as rooflab_cli

        mock_files: dict[str, bytes] = {
            "https://huggingface.co/datalab-to/chandra-ocr-2/resolve/main/config.json": json.dumps(
                {
                    "architectures": ["Qwen3_5ForConditionalGeneration"],
                    "model_type": "qwen3_5",
                    "torch_dtype": "bfloat16",
                    "text_config": {
                        "hidden_size": 2560,
                        "num_hidden_layers": 32,
                        "num_attention_heads": 16,
                        "num_key_value_heads": 4,
                        "head_dim": 256,
                        "intermediate_size": 9216,
                        "vocab_size": 248320,
                        "max_position_embeddings": 65536,
                        "layer_types": ["linear_attention"] * 24 + ["full_attention"] * 8,
                    },
                    "vision_config": {"hidden_size": 1152, "depth": 27, "intermediate_size": 4304},
                }
            ).encode("utf-8"),
            "https://huggingface.co/datalab-to/chandra-ocr-2/resolve/main/model.safetensors.index.json": json.dumps(
                {
                    "metadata": {"total_size": 10737418240},
                    "weight_map": {"model.visual.patch_embed.proj.weight": "model-00001-of-00002.safetensors"},
                }
            ).encode("utf-8"),
        }

        class _FakeResp:
            def __init__(self, body: bytes) -> None:
                self._body = body
                self.headers = {"Content-Length": str(len(body))}
                self.status = 200

            def read(self, n: int = -1) -> bytes:
                return self._body if n < 0 else self._body[:n]

            def __enter__(self) -> "_FakeResp":
                return self

            def __exit__(self, *_args: Any) -> None:
                return None

        def _fake_urlopen(req: Any, timeout: float = 20.0) -> _FakeResp:
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if url not in mock_files:
                raise FileNotFoundError(url)
            return _FakeResp(mock_files[url])

        buf_fit = io.StringIO()
        buf_fit_j = io.StringIO()
        with mock.patch.dict(sys.modules, {"numpy": None}):
            with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
                with contextlib.redirect_stdout(buf_fit):
                    rc_fit = rooflab_cli.main(
                        [
                            "fit",
                            "--profile",
                            "rtx3090",
                            "--hf",
                            "hf://datalab-to/chandra-ocr-2",
                            "--engine",
                            "vllm",
                        ]
                    )
                with contextlib.redirect_stdout(buf_fit_j):
                    rc_fit_j = rooflab_cli.main(
                        [
                            "fit",
                            "--profile",
                            "rtx3090",
                            "--hf",
                            "hf://datalab-to/chandra-ocr-2",
                            "--engine",
                            "vllm",
                            "--json",
                        ]
                    )
        self.assertEqual(rc_fit, 0)
        self.assertEqual(rc_fit_j, 0)
        fit_ascii = buf_fit.getvalue()
        self.assertIn("chandra-ocr-2", fit_ascii)
        self.assertIn("vllm serve", fit_ascii)
        for line in fit_ascii.splitlines():
            self.assertLessEqual(len(line), 78)
        fit_json = json.loads(buf_fit_j.getvalue())
        self.assertEqual(fit_json["source_kind"], "hf_remote")
        self.assertEqual(fit_json["engine_recommendations"][0]["engine"], "vllm")
        self.assertIn("vllm serve datalab-to/chandra-ocr-2", fit_json["engine_recommendations"][0]["launch_cmd"])

        # Test `rooflab autopilot --engine <engine>` across vllm, sglang, ollama, mlx, openai-http, llamacpp
        with tempfile.TemporaryDirectory(prefix="orion_ap_engines_") as td:
            for eng, expected_cmd in (
                ("vllm", "vllm serve"),
                ("sglang", "sglang.launch_server"),
                ("ollama", "ollama run"),
                ("mlx", "mlx_lm.server"),
                ("openai-http", "rooflab bench-api"),
                ("llamacpp", "llama-server"),
            ):
                out_d = pathlib.Path(td) / eng
                buf_ap = io.StringIO()
                with mock.patch.dict(sys.modules, {"numpy": None}):
                    with contextlib.redirect_stdout(buf_ap):
                        rc_ap = rooflab_cli.main(
                            [
                                "autopilot",
                                "--workload",
                                "qwen36-35b-a3b",
                                "--profile",
                                "rtx3090",
                                "--engine",
                                eng,
                                "--plan-only",
                                "--json",
                                "--out-dir",
                                str(out_d),
                            ]
                        )
                self.assertEqual(rc_ap, 0, msg=f"engine={eng}")
                ap_json = json.loads(buf_ap.getvalue())
                self.assertEqual(ap_json["engine_adapter"]["engine"], eng)
                self.assertIn(expected_cmd, ap_json["engine_adapter"]["launch_cmd"])
                self.assertTrue((out_d / f"engine_launch_{eng}.sh").is_file())
                self.assertTrue((out_d / ap_json["engine_adapter"]["config_file"]).is_file())

            # Also verify non-JSON ASCII output for `rooflab autopilot --engine vllm`
            out_vllm_ascii = pathlib.Path(td) / "vllm_ascii"
            buf_ap_txt = io.StringIO()
            with mock.patch.dict(sys.modules, {"numpy": None}):
                with contextlib.redirect_stdout(buf_ap_txt):
                    rc_ap_txt = rooflab_cli.main(
                        [
                            "autopilot",
                            "--workload",
                            "qwen36-35b-a3b",
                            "--profile",
                            "rtx3090",
                            "--engine",
                            "vllm",
                            "--plan-only",
                            "--out-dir",
                            str(out_vllm_ascii),
                        ]
                    )
            self.assertEqual(rc_ap_txt, 0)
            txt_out = buf_ap_txt.getvalue()
            self.assertIn("ENGINE ADAPTER [vllm]", txt_out)
            self.assertIn("vllm serve", txt_out)
            self.assertNotIn("\u2014", txt_out)
            self.assertNotIn("\u2013", txt_out)
            for line in txt_out.splitlines():
                self.assertLessEqual(len(line), 78)


class TestHardeningRegressions(unittest.TestCase):
    def test_remote_hf_ssrf_scheme_ip_redirects_shard_dos_hf_token_and_projector(self) -> None:
        import io as _io
        import os
        import urllib.error
        import urllib.request
        from rooflab.model_fit import (
            _ValidatingHTTPRedirectHandler,
            _default_http_fetcher,
            _parse_hf_uri,
        )

        # 1. Scheme, credential, traversal, query/fragment, control-char, and IP-literal rejections
        cred_url = "https://" + "user:pass" + "@huggingface.co/org/repo/model.gguf"
        cred_hf = "hf://" + "user" + "@evil.invalid/repo/model.gguf"
        priv_ip_url = "https://" + "10." + "0.0.1/model.gguf"
        bad_uris = [
            "http://huggingface.co/org/repo/model.gguf",
            "file:///etc/passwd",
            "ftp://huggingface.co/org/repo/model.gguf",
            cred_url,
            "https://huggingface.co/org/repo/../../etc/passwd",
            "hf://org/repo/../../secret.gguf",
            cred_hf,
            "https://huggingface.co/org/repo/model.gguf?download=true",
            "https://huggingface.co/org/repo/model.gguf#frag",
            "hf://org/repo/model.gguf\r\nX-Injected: 1",
            "https://127.0.0.1/model.gguf",
            "https://169.254.169.254/latest/meta-data/config.json",
            priv_ip_url,
            "https://[::1]/model.gguf",
            "https://localhost/model.gguf",
        ]
        for uri in bad_uris:
            with self.subTest(uri=uri):
                with self.assertRaises(ValueError):
                    _parse_hf_uri(uri)

        # 2. DNS resolution rejecting private/loopback IP via socket.getaddrinfo
        with mock.patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("127.0.0.1", 443))]):
            with self.assertRaises(ValueError):
                _default_http_fetcher("https://rebind.example.com/config.json", 4096)

        # 3. Redirect handler + OpenerDirector: blocks http://, private IP, >5 hops; strips Authorization
        from rooflab.model_fit import _build_hf_opener

        opener = _build_hf_opener()
        with self.assertRaises(urllib.error.URLError):
            opener.open("http://huggingface.co/x")

        handler = _ValidatingHTTPRedirectHandler()
        orig_req = urllib.request.Request(
            "https://huggingface.co/org/repo/resolve/main/config.json",
            headers={"Authorization": "Bearer secret_tok"},
        )
        with mock.patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("104.18.0.1", 443))]):
            with self.assertRaises(ValueError):
                handler.redirect_request(orig_req, _io.BytesIO(), 302, "Found", {}, "http://huggingface.co/x")
            with self.assertRaises(ValueError):
                handler.redirect_request(orig_req, _io.BytesIO(), 302, "Found", {}, "https://127.0.0.1/secret")
            cross_req = handler.redirect_request(
                orig_req,
                _io.BytesIO(),
                302,
                "Found",
                {},
                "https://cdn-lfs.example.org/blob?X-Amz-Signature=abc",
            )
            assert cross_req is not None
            self.assertNotIn("Authorization", cross_req.headers)
            self.assertEqual(getattr(cross_req, "_redirect_count", 0), 1)
            cur_req = cross_req
            for hop in range(2, 6):
                cur_req = handler.redirect_request(
                    cur_req, _io.BytesIO(), 302, "Found", {}, f"https://cdn-lfs.example.org/hop{hop}"
                )
                assert cur_req is not None
            with self.assertRaises(ValueError):
                handler.redirect_request(cur_req, _io.BytesIO(), 302, "Found", {}, "https://cdn-lfs.example.org/hop6")

        # 4. HF_TOKEN and HUGGING_FACE_HUB_TOKEN Bearer auth header sent to HuggingFace host
        seen_auth: list[str | None] = []

        class _FakeResp:
            status = 200
            headers = {"Content-Length": "2"}

            def read(self, n: int = -1) -> bytes:
                return b"{}"[:n] if n >= 0 else b"{}"

            def __enter__(self) -> "_FakeResp":
                return self

            def __exit__(self, *_args: Any) -> None:
                return None

        def _fake_urlopen(req: Any, timeout: float = 20.0) -> _FakeResp:
            seen_auth.append(req.headers.get("Authorization"))
            return _FakeResp()

        tok_a = "tok_" + "alpha_123"
        tok_b = "tok_" + "beta_456"
        with mock.patch.dict(os.environ, {"HF_TOKEN": tok_a, "HUGGING_FACE_HUB_TOKEN": ""}, clear=False):
            with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
                _ = _default_http_fetcher("https://huggingface.co/org/repo/resolve/main/config.json", 4096)
        with mock.patch.dict(os.environ, {"HF_TOKEN": "", "HUGGING_FACE_HUB_TOKEN": tok_b}, clear=False):
            with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
                _ = _default_http_fetcher("https://huggingface.co/org/repo/resolve/main/config.json", 4096)
        self.assertEqual(seen_auth, [f"Bearer {tok_a}", f"Bearer {tok_b}"])

        # 5. Shard-DoS cap (> 128 shards) for GGUF and safetensors
        with self.assertRaises(ValueError):
            inspect_remote_hf_gguf(
                "hf://org/repo/model-00001-of-00200.gguf",
                range_fetcher=lambda _u, _s, _e: (b"", 0),
            )
        too_many_shards_idx = json.dumps(
            {
                "metadata": {"total_size": 1024 * 1024 * 1024},
                "weight_map": {f"layer.{i}.weight": f"model-{i:05d}-of-00130.safetensors" for i in range(130)},
            }
        )
        cfg_ok = json.dumps({"model_type": "llama", "hidden_size": 4096, "num_hidden_layers": 32})
        with self.assertRaises(ValueError):
            inspect_remote_hf_safetensors(
                "hf://org/huge-shards",
                http_fetcher=lambda u: (cfg_ok if u.endswith("config.json") else too_many_shards_idx).encode("utf-8"),
            )

        # 6. Invalid JSON in model.safetensors.index.json handled cleanly
        st_bad_idx = inspect_remote_hf_safetensors(
            "hf://org/bad-index",
            http_fetcher=lambda u: (cfg_ok if u.endswith("config.json") else "<html>Not JSON</html>").encode("utf-8"),
        )
        self.assertEqual(st_bad_idx.shard_count, 1)
        self.assertGreater(st_bad_idx.total_weight_mib, 0.0)

        # 7. VLM projector subtracted from text-decode shared_weight_mib
        with tempfile.TemporaryDirectory(prefix="orion_vlm_proj_") as td:
            def _pack_s(s: str) -> bytes:
                b = s.encode("utf-8")
                return struct.pack("<Q", len(b)) + b

            vlm_path = pathlib.Path(td) / "vlm.gguf"
            kvs = [
                ("general.architecture", 8, _pack_s("qwen2vl")),
                ("general.name", 8, _pack_s("VLM-Proj-Sub")),
                ("qwen2vl.block_count", 4, struct.pack("<I", 28)),
                ("qwen2vl.embedding_length", 4, struct.pack("<I", 2048)),
                ("qwen2vl.attention.head_count_kv", 4, struct.pack("<I", 4)),
                ("qwen2vl.attention.key_length", 4, struct.pack("<I", 128)),
            ]
            # 10 MiB text weight (F16: 5*1024*1024 elems) + 4 MiB projector (F16: 2*1024*1024 elems)
            tensors = [
                ("blk.0.attn_q.weight", (5 * 1024 * 1024,), 1),
                ("vision.patch_embd.weight", (2 * 1024 * 1024,), 1),
            ]
            buf = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)))
            for k, vt, rv in kvs:
                buf += _pack_s(k) + struct.pack("<I", vt) + rv
            for tn, dims, tid in tensors:
                buf += _pack_s(tn) + struct.pack("<I", len(dims))
                for d in dims:
                    buf += struct.pack("<Q", d)
                buf += struct.pack("<IQ", tid, 0)
            vlm_path.write_bytes(bytes(buf))
            vspec = load_gguf_fit_spec(vlm_path)
            self.assertAlmostEqual(vspec.total_weight_mib, 14.0, places=1)
            self.assertAlmostEqual(vspec.vision_projector_mib, 4.0, places=1)
            self.assertAlmostEqual(vspec.shared_weight_mib, 10.0, places=1)

    def test_hostile_gguf_bounds_in_model_fit_and_wsp_inspect(self) -> None:
        from rooflab.model_fit import _parse_gguf_stream
        from rooflab.wsp_inspect import parse_gguf_header

        def _pack_s(s: str) -> bytes:
            b = s.encode("utf-8")
            return struct.pack("<Q", len(b)) + b

        with tempfile.TemporaryDirectory(prefix="orion_hostile_gguf_") as td:
            td_p = pathlib.Path(td)

            # 1. Huge kv_count (> 65536)
            p_kv = td_p / "huge_kv.gguf"
            p_kv.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 100_000))
            with self.assertRaises(ValueError):
                parse_gguf_header(p_kv)
            with p_kv.open("rb") as f, self.assertRaises(ValueError):
                _parse_gguf_stream(f, total_len=p_kv.stat().st_size, source_label="huge_kv")

            # 2. Huge string_len (> 1 MiB)
            p_str = td_p / "huge_str.gguf"
            p_str.write_bytes(
                b"GGUF"
                + struct.pack("<IQQ", 3, 0, 1)
                + _pack_s("general.name")
                + struct.pack("<I", 8)
                + struct.pack("<Q", 50 * 1024 * 1024)
            )
            with self.assertRaises(ValueError):
                parse_gguf_header(p_str)
            with p_str.open("rb") as f, self.assertRaises(ValueError):
                _parse_gguf_stream(f, total_len=p_str.stat().st_size, source_label="huge_str")

            # 3. Excessive array_depth (> 4)
            p_arr = td_p / "deep_arr.gguf"
            raw = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + _pack_s("deep"))
            for _ in range(5):
                raw += struct.pack("<I", 9) + struct.pack("<IQ", 9, 1)
            raw += struct.pack("<I", 4)
            p_arr.write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                parse_gguf_header(p_arr)
            with p_arr.open("rb") as f, self.assertRaises(ValueError):
                _parse_gguf_stream(f, total_len=p_arr.stat().st_size, source_label="deep_arr")

            # 4. Invalid general.alignment (non-power-of-two, zero, bool)
            for align_vt, align_raw in (
                (4, struct.pack("<I", 12)),
                (4, struct.pack("<I", 0)),
                (7, struct.pack("<?", True)),
            ):
                p_align = td_p / "bad_align.gguf"
                p_align.write_bytes(
                    b"GGUF"
                    + struct.pack("<IQQ", 3, 0, 1)
                    + _pack_s("general.alignment")
                    + struct.pack("<I", align_vt)
                    + align_raw
                )
                with self.assertRaises(ValueError):
                    parse_gguf_header(p_align)

            # 5. Huge tensor_count (> 131072), ndims (> 16), key_len (> 4096), array_count (> 1_000_000)
            p_tc = td_p / "huge_tc.gguf"
            p_tc.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 200_000, 0))
            with self.assertRaises(ValueError):
                parse_gguf_header(p_tc)
            with p_tc.open("rb") as f, self.assertRaises(ValueError):
                _parse_gguf_stream(f, total_len=p_tc.stat().st_size, source_label="huge_tc")

            p_key = td_p / "huge_key.gguf"
            p_key.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 8192))
            with self.assertRaises(ValueError):
                parse_gguf_header(p_key)

            p_ndims = td_p / "huge_ndims.gguf"
            p_ndims.write_bytes(
                b"GGUF" + struct.pack("<IQQ", 3, 1, 0) + _pack_s("t0") + struct.pack("<I", 32)
            )
            with self.assertRaises(ValueError):
                parse_gguf_header(p_ndims)

            p_acnt = td_p / "huge_acnt.gguf"
            p_acnt.write_bytes(
                b"GGUF"
                + struct.pack("<IQQ", 3, 0, 1)
                + _pack_s("arr")
                + struct.pack("<I", 9)
                + struct.pack("<IQ", 4, 2_000_000)
            )
            with self.assertRaises(ValueError):
                parse_gguf_header(p_acnt)

    def test_strix_halo_sysfs_connector_skip_and_api_bench_hardening(self) -> None:
        from rooflab.api_bench import _clean_ascii, _parse_endpoint

        # 1. Strix Halo sysfs: skips card0-DP-1 connector and computes v_tot + g_tot
        with tempfile.TemporaryDirectory(prefix="orion_strix_sysfs_") as td:
            root = pathlib.Path(td)
            (root / "card0-DP-1" / "device").mkdir(parents=True)
            (root / "card0-DP-1" / "device" / "mem_info_vram_used").write_text("999999999999\n", encoding="utf-8")
            dev = root / "card0" / "device"
            dev.mkdir(parents=True)
            mib = 1024 * 1024
            (dev / "mem_info_vram_total").write_text(str(16384 * mib) + "\n", encoding="utf-8")
            (dev / "mem_info_vram_used").write_text(str(1024 * mib) + "\n", encoding="utf-8")
            (dev / "mem_info_gtt_total").write_text(str(114688 * mib) + "\n", encoding="utf-8")
            (dev / "mem_info_gtt_used").write_text(str(8192 * mib) + "\n", encoding="utf-8")

            snap = read_amd_sysfs_memory_mib(root)
            assert snap is not None
            self.assertAlmostEqual(snap["used_mib"], 9216.0, places=1)
            self.assertAlmostEqual(snap["free_mib"], (16384.0 + 114688.0) - 9216.0, places=1)

        # 2. _parse_endpoint rejects bad schemes, empty host, bad port, CRLF
        for bad_url in (
            "file:///etc/passwd",
            "ftp://127.0.0.1/v1",
            "http://:8080/v1",
            "http://127.0.0.1:0/v1",
            "http://127.0.0.1:70000/v1",
            "http://127.0.0.1:8080/v1\r\nEvil: 1",
        ):
            with self.assertRaises(ValueError):
                _parse_endpoint(bad_url)

        # 3. Cleartext api_key over non-loopback http:// rejected unless allow_insecure_http=True; CRLF api_key rejected
        with self.assertRaises(ValueError):
            run_api_bench("http://192.0.2.10:8080/v1", api_key="secret", poll_memory=False)
        with self.assertRaises(ValueError):
            run_api_bench("http://127.0.0.1:8080/v1", api_key="bad\r\nkey", poll_memory=False)

        # 4. Concurrency / rounds / warmup / max_tokens bounds
        for bad_kw in (
            {"concurrency": (0,)},
            {"concurrency": (257,)},
            {"rounds": 0},
            {"rounds": 101},
            {"warmup": -1},
            {"warmup": 33},
            {"max_tokens": 0},
            {"max_tokens": 16385},
        ):
            with self.assertRaises(ValueError):
                run_api_bench("http://127.0.0.1:8080/v1", poll_memory=False, **bad_kw)

        # 5. _clean_ascii strips control chars
        cleaned = _clean_ascii("ok\x1b[31m\x00\x07\x7f\n\tline")
        self.assertFalse(any(ord(c) < 32 or ord(c) == 127 for c in cleaned))

    def test_engine_adapters_fp8_gate_injection_and_detect_hardening(self) -> None:
        from rooflab.engine_adapters import (
            LlamaCppAdapter,
            MlxAdapter,
            OllamaAdapter,
            OpenAIHttpAdapter,
            SglangAdapter,
            VllmAdapter,
        )

        # 1. VllmAdapter & SglangAdapter gate FP8 KV cache on cc >= 8.9 (sm_86 RTX 3090 falls back to auto)
        vllm = VllmAdapter()
        sgl = SglangAdapter()
        cmd_3090 = vllm.render_launch_cmd(
            "Qwen/Qwen3-8B",
            {"kv_cache_dtype": "fp8", "stage0_hardware": {"gpu_arch": "sm_86"}},
        )
        self.assertIn("--kv-cache-dtype auto", cmd_3090)
        self.assertNotIn("--kv-cache-dtype fp8", cmd_3090)
        cmd_ada = vllm.render_launch_cmd("Qwen/Qwen3-8B", {"kv_cache_dtype": "fp8", "gpu_arch": "sm_89"})
        self.assertIn("--kv-cache-dtype fp8", cmd_ada)

        sgl_3090 = sgl.render_launch_cmd("Qwen/Qwen3-8B", {"kv_cache_dtype": "fp8_e5m2", "gpu_arch": "sm_86"})
        self.assertIn("--kv-cache-dtype auto", sgl_3090)
        self.assertNotIn("fp8_e5m2", sgl_3090)
        sgl_cfg = sgl.render_config_snippet("Qwen/Qwen3-8B", {"kv_cache_dtype": "fp8_e5m2", "gpu_arch": "sm_86"})
        self.assertFalse(sgl_cfg.lstrip().startswith("#"))
        parsed_sgl = json.loads(sgl_cfg)
        self.assertEqual(parsed_sgl["kv_cache_dtype"], "auto")

        # 2. Env-key injection rejection & LlamaCpp KV allowlist & VllmAdapter speculative_config JSON validation
        lcpp = LlamaCppAdapter(orion_fork=True)
        with self.assertRaises(ValueError):
            lcpp.validate_knobs({"ORION_BAD;rm -rf /": "1"})
        with self.assertRaises(ValueError):
            vllm.validate_knobs({"env_vars": {"BAD KEY": "1"}})
        _, unsup_kv = lcpp.validate_knobs({"kv_dtype": "fp8", "cache_type_k": "q8_0\nevil"})
        self.assertIn("kv_dtype", unsup_kv)
        self.assertIn("cache_type_k", unsup_kv)
        _, unsup_spec = vllm.validate_knobs({"speculative_config": "not-json\nfoo"})
        self.assertIn("speculative_config", unsup_spec)

        # 3. OllamaAdapter separates daemon serve env and quotes Modelfile FROM with spaces
        ol = OllamaAdapter()
        ol_cmd = ol.render_launch_cmd("/models/my model/qwen.gguf", {"kv_dtype": "q8_0"})
        self.assertIn("ollama serve", ol_cmd)
        self.assertIn("ollama create", ol_cmd)
        self.assertIn("ollama run", ol_cmd)
        ol_cfg = ol.render_config_snippet('/models/my "model"/qwen.gguf', {"kv_dtype": "q8_0"})
        self.assertIn('FROM "/models/my \\"model\\"/qwen.gguf"', ol_cfg)

        # 4. MlxAdapter returns available=False on Linux; SglangAdapter.detect(cmd_runner=None) does not fail
        mlx_linux = MlxAdapter().detect(
            which_fn=lambda x: "/usr/local/bin/mlx_lm.server" if "mlx" in x else None,
            system_name="linux",
        )
        self.assertFalse(mlx_linux.available)
        sgl_info = sgl.detect(which_fn=lambda x: "/nonexistent/sglang" if x == "sglang" else None, cmd_runner=None)
        self.assertTrue(sgl_info.available)

        # 5. OpenAIHttpAdapter quotes shell arguments & rejects newline injection
        oai = OpenAIHttpAdapter()
        with self.assertRaises(ValueError):
            oai.render_config_snippet("model", {"base_url": "http://127.0.0.1:8000/v1\nrm -rf /"})
        oai_cfg = oai.render_config_snippet("model with spaces;id", {"host": "127.0.0.1", "port": 8000})
        self.assertIn("'model with spaces;id'", oai_cfg)

    def test_ledger_force_safe_import_and_symlink_rejection(self) -> None:
        from rooflab.ledger import LedgerEntry, append_entry, import_legacy_runs_jsonl

        with tempfile.TemporaryDirectory(prefix="orion_ledger_sec_") as td:
            root = pathlib.Path(td)
            src_ok = root / "legacy_ok.jsonl"
            src_ok.write_text(json.dumps({"id": "OK1", "verdict": "REVERTED", "target": "m"}) + "\n", encoding="utf-8")
            dst = root / "runs.chained.jsonl"
            self.assertEqual(import_legacy_runs_jsonl(src_ok, dst), 1)
            orig_bytes = dst.read_text(encoding="utf-8")

            # Corrupt source with force=True MUST NOT destroy existing dst!
            src_bad = root / "legacy_bad.jsonl"
            src_bad.write_text("{not valid json\n", encoding="utf-8")
            with self.assertRaises(json.JSONDecodeError):
                import_legacy_runs_jsonl(src_bad, dst, force=True)
            self.assertEqual(dst.read_text(encoding="utf-8"), orig_bytes)

            # Same-path import rejected
            with self.assertRaises(ValueError):
                import_legacy_runs_jsonl(dst, dst, force=True)

            # Symlink rejection for both import_legacy_runs_jsonl and append_entry
            sym = root / "sym_ledger.jsonl"
            sym.symlink_to(dst)
            with self.assertRaises((OSError, ValueError)):
                import_legacy_runs_jsonl(src_ok, sym, force=True)
            entry = LedgerEntry(
                seq=0,
                timestamp_utc="2026-11-29T00:00:00Z",
                slice_id="S_SYM",
                hardware_profile="orion-p52",
                target_model="m",
                hypothesis="h",
                kill_switch="KS",
                verdict="REVERTED",
                ab_pairs_won=0,
                ab_pairs_total=3,
                pp_delta_pct=0.0,
                tg_delta_pct=0.0,
                parity_status="NOT_RUN",
                kld_delta=None,
                peak_vram_mib=0,
                vram_cap_mib=3900,
                vm_swap_kb=0,
                unit_tests_passed="1/1",
            )
            with self.assertRaises(OSError):
                append_entry(sym, entry)

            # Non-empty file missing trailing newline still appends cleanly
            no_nl = root / "no_nl.jsonl"
            append_entry(no_nl, entry)
            no_nl.write_text(no_nl.read_text(encoding="utf-8").rstrip("\n"), encoding="utf-8")
            append_entry(no_nl, entry)
            lines = [json.loads(ln) for ln in no_nl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines), 2)

            # Corrupt tail missing entry_hash rejected cleanly
            bad_tail = root / "bad_tail.jsonl"
            bad_tail.write_text('{"seq": 0}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                append_entry(bad_tail, entry)

    def test_api_bench_cache_mode_keep_alive_and_speculative_burst(self) -> None:
        # 1. Invalid cache_mode rejected
        with self.assertRaises(ValueError):
            run_api_bench("http://127.0.0.1:8081/v1", cache_mode="bogus", poll_memory=False)

        # 2. Speculative burst coalescing math & verdict suppression of false cliff/jitter
        cycles = coalesce_step_cycles_ms([0.1, 0.1, 0.1, 90.0, 0.1, 0.1, 92.0])
        self.assertEqual(cycles, [90.3, 92.2])
        burst_c1 = ConcurrencyLevelSummary(
            concurrency=1,
            requests_total=1,
            requests_ok=1,
            requests_failed=0,
            level_wall_s=1.0,
            total_output_tokens=16,
            ttft_p50_ms=30.0,
            ttft_p95_ms=32.0,
            itl_p50_ms=0.2,
            itl_p95_ms=90.0,
            per_stream_decode_tps=40.0,
            aggregate_tps=40.0,
            scaling_vs_c1=1.0,
            itl_p99_ms=92.0,
            step_cycle_p50_ms=90.3,
            step_cycle_p95_ms=92.2,
            speculative_burst_detected=True,
            server_predicted_ms_per_tok=25.0,
        )
        verdict_burst = classify_roofline_verdict([burst_c1], {"min_free_vram_mib": 2000.0})
        self.assertEqual(verdict_burst["verdict"], "MEMORY_BW_BOUND")
        self.assertLess(verdict_burst["itl_p95_to_p50"], 1.1)

        # 3. HTTP/1.1 Keep-Alive connection reuse + cold salt uniqueness vs warm reuse + contamination detector
        seen_prompts: list[str] = []
        setup_count = 0
        req_count = 0
        state_lock = threading.Lock()
        mode_cfg = {"simulate_contamination": False, "drop_after_first": False}

        class KeepAliveSSEHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def setup(self) -> None:
                nonlocal setup_count
                import socket as _sock
                super().setup()
                try:
                    self.request.setsockopt(_sock.IPPROTO_TCP, _sock.TCP_NODELAY, 1)
                except OSError:
                    pass
                with state_lock:
                    setup_count += 1

            def do_GET(self) -> None:
                if self.path.rstrip("/") == "/v1/models":
                    body = json.dumps({"object": "list", "data": [{"id": "ka-spec-model"}]}).encode("utf-8")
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
                    cur_req = req_count
                    seen_prompts.append(str(payload["messages"][0]["content"]))
                    if mode_cfg["drop_after_first"] and cur_req == 2:
                        self.close_connection = True
                        return

                # Simulate cold round 1 slow TTFT (140 ms) -> round 2 fast TTFT (2 ms) if contamination test
                if mode_cfg["simulate_contamination"] and cur_req == 1:
                    time.sleep(0.14)
                else:
                    time.sleep(0.002)

                # Emit bursty speculative chunks: 3 tokens fast (<0.5ms), then 20ms verify delay, 2 tokens fast
                events = []
                for idx in range(5):
                    events.append(
                        f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'content': f't{idx} '}}]})}\n\n"
                    )
                tail = {
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 16, "completion_tokens": 5, "total_tokens": 21},
                    "timings": {
                        "predicted_n": 5,
                        "predicted_per_token_ms": 4.25,
                        "prompt_per_token_ms": 1.15,
                    },
                }
                events.append(f"data: {json.dumps(tail)}\n\n")
                events.append("data: [DONE]\n\n")

                if mode_cfg["simulate_contamination"]:
                    full_body = "".join(events).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(full_body)))
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()
                    self.wfile.write(full_body)
                    self.wfile.flush()
                    return

                # Stream with Content-Length precomputed so HTTP/1.1 Keep-Alive stays open while emitting timed chunks
                part_a = "".join(events[:3]).encode("utf-8")
                part_b = "".join(events[3:]).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(part_a) + len(part_b)))
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                self.wfile.write(part_a)
                self.wfile.flush()
                # Keep the simulated verify pause wide enough that virtualized macOS CI
                # timer jitter cannot push step-cycle p95/p50 above the 2.2x host-bound gate.
                time.sleep(0.140)
                self.wfile.write(part_b)
                self.wfile.flush()

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), KeepAliveSSEHandler)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}/v1"

            # A. Cold mode + HTTP/1.1 Keep-Alive reuse across warmup + 3 rounds + burst timings
            rep_cold = run_api_bench(
                url,
                concurrency=(1,),
                rounds=3,
                warmup=1,
                max_tokens=32,
                cache_mode="cold",
                poll_memory=False,
            )
            self.assertEqual(rep_cold["cache_mode"], "cold")
            self.assertFalse(rep_cold["prefix_cache_contaminated"])
            self.assertEqual(rep_cold["diagnostics"], [])
            # 1 GET /models + 1 warmup POST + 3 measured POSTs = 5 requests over 1 single Keep-Alive TCP socket!
            self.assertEqual(setup_count, 1)
            self.assertEqual(len(seen_prompts), 4)
            self.assertEqual(len(set(seen_prompts)), 4)
            self.assertTrue(all(p.startswith("[bench-run=") for p in seen_prompts))

            lv0 = rep_cold["levels"][0]
            self.assertTrue(lv0["speculative_burst_detected"])
            self.assertGreaterEqual(lv0["step_cycle_p50_ms"], 20.0)
            self.assertGreaterEqual(lv0["itl_p99_ms"], lv0["itl_p95_ms"])
            self.assertAlmostEqual(lv0["server_predicted_ms_per_tok"], 4.25, places=2)
            self.assertEqual(rep_cold["roofline_verdict"]["verdict"], "MEMORY_BW_BOUND")

            # B. Warm mode reuses exact identical prompts + handles RemoteDisconnected reconnect cleanly
            seen_prompts.clear()
            setup_count = 0
            req_count = 0
            mode_cfg["drop_after_first"] = True
            rep_warm = run_api_bench(
                url,
                model="ka-spec-model",
                concurrency=(1,),
                rounds=3,
                warmup=0,
                max_tokens=32,
                cache_mode="warm",
                prompts=("Static prompt",),
                poll_memory=False,
            )
            self.assertEqual(rep_warm["cache_mode"], "warm")
            self.assertFalse(rep_warm["prefix_cache_contaminated"])
            self.assertEqual(rep_warm["levels"][0]["requests_ok"], 3)
            self.assertEqual(set(seen_prompts), {"Static prompt"})
            self.assertEqual(setup_count, 2)  # Initial connect + 1 clean reconnect on dropped socket

            # C. Cold mode contamination detection (round 1 TTFT ~35ms -> round 2 TTFT ~3ms < 60%)
            req_count = 0
            mode_cfg["drop_after_first"] = False
            mode_cfg["simulate_contamination"] = True
            rep_contam = run_api_bench(
                url,
                model="ka-spec-model",
                concurrency=(1,),
                rounds=2,
                warmup=0,
                max_tokens=32,
                cache_mode="cold",
                poll_memory=False,
            )
            self.assertTrue(rep_contam["prefix_cache_contaminated"])
            self.assertIn("PREFIX_CACHE_CONTAMINATED", rep_contam["diagnostics"])
            tbl = render_api_bench_table(rep_contam)
            self.assertIn("PREFIX_CACHE_CONTAMINATED", tbl)
            for line in tbl.splitlines():
                self.assertLessEqual(len(line), 78)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_pcie_downgrade_vocab_d2h_p2_clock_and_tail_wave_diagnostics(self) -> None:
        from rooflab.dag_solver import SiliconModel
        from rooflab.doctor import run_doctor
        from rooflab.model_fit import FitHardwareEnvelope, FitModelSpec
        from rooflab.roofline_probe import detect_host_hardware, estimate_pcie_unidir_gbps

        # 1. PCIe x4 downgrade scaling & idle ASPM gen1 -> max gen3 resolution
        bw_x4 = estimate_pcie_unidir_gbps(1, 4, pcie_gen_max=3, pstate=8)
        bw_x16 = estimate_pcie_unidir_gbps(3, 16, pcie_gen_max=3, pstate=0)
        self.assertAlmostEqual(bw_x4, 3.25, places=2)
        self.assertAlmostEqual(bw_x16, 13.0, places=2)

        # 2. FitModelSpec + FitHardwareEnvelope detects >3% vocab D2H, P2 mem clock clamp, & small-K/tail-wave
        sil = SiliconModel(
            profile_id="sm_86",
            bw_gpu_gbps=865.0,
            bw_cpu_gbps=50.0,
            beta_h2d_gbps=3.25,
            beta_d2h_gbps=3.09,
            gpu_cc_major=8,
            gpu_sm_count=82,
        )
        env = FitHardwareEnvelope(
            name="RTX 3090 Gen3 x4",
            topology="discrete_cuda",
            silicon=sil,
            vram_usable_mib=23000.0,
            host_ram_usable_mib=57344.0,
            pcie_gen=3,
            pcie_gen_max=3,
            pcie_width=4,
            pcie_width_max=16,
            pstate=0,
            mem_clock_mhz=9501.0,
            max_mem_clock_mhz=9751.0,
            pcie_downgraded=True,
            p2_clamped=True,
        )
        g4_like = FitModelSpec(
            model_name="Gemma-4-26B-Q4_0",
            quant="Q4_0",
            params_b=25.2,
            total_weight_mib=13574.0,
            shared_weight_mib=1673.0,
            expert_weight_mib=11486.0,
            lm_head_mib=415.0,
            tied_embeddings=True,
            architecture="gemma4",
            expert_count=128,
            experts_active=8,
            n_layers=30,
            n_kv_layers=30,
            n_swa_layers=25,
            sliding_window=1024,
            kv_elems_per_layer_per_token=1024,
            d_model=2816,
            dense_ff_dim=2112,
            expert_ff_dim=704,
            vocab_size=262144,
        )
        rep = run_fit_matrix(env, catalog=[g4_like])
        m = rep["models"][0]
        expected_d2h_us = round((262144.0 * 4.0) / (3.09 * 1000.0), 2)
        self.assertAlmostEqual(m["vocab_d2h_us"], expected_d2h_us, places=1)
        self.assertGreater(m["vocab_d2h_pct_tpot"], 3.0)
        warns = " ".join(m["diagnostic_warnings"])
        hints = " ".join(m["diagnostic_hints"])
        self.assertIn("PCIe link downgraded", warns)
        self.assertIn("GPU-Argmax", warns)
        self.assertIn("P2-clamped", warns)
        self.assertIn("K=704", hints)
        self.assertIn("Router tail-wave", hints)
        tbl = render_fit_table(rep)
        for line in tbl.splitlines():
            self.assertLessEqual(len(line), 78)

        # 3. Doctor detects P0 subtle clocks.mem < clocks.max.mem (9501 < 9751) & >3% vocab D2H on x4
        doc = run_doctor(
            host_info={
                "system": "linux",
                "cpu_model": "Mock",
                "physical_cores": 8,
                "ram_total_mib": 65536,
                "ram_available_mib": 50000,
                "swap_used_mib": 0,
                "scaling_governor": "performance",
                "rlimit_core": (0, 0),
                "gpus": [
                    {
                        "vendor": "NVIDIA",
                        "name": "NVIDIA GeForce RTX 3090",
                        "cc_major": 8,
                        "cc_minor": 6,
                        "vram_total_mib": 24576,
                        "vram_used_mib": 100,
                        "pcie_gen": 3,
                        "pcie_gen_max": 3,
                        "pcie_width": 4,
                        "pcie_width_max": 16,
                        "pstate": 0,
                        "pstate_label": "P0",
                        "mem_clock_mhz": 9501.0,
                        "max_mem_clock_mhz": 9751.0,
                        "bar1_total_mib": 24576.0,
                        "rebar_enabled": True,
                    }
                ],
            }
        )
        cmap = {c["id"]: c for c in doc["checks"]}
        self.assertEqual(cmap["nvidia_gpu0_p2_clamp"]["status"], "WARN")
        self.assertEqual(cmap["nvidia_gpu0_vocab_d2h"]["status"], "WARN")
        self.assertIn("-bs", cmap["nvidia_gpu0_vocab_d2h"]["fix_cmd"])

        # 4. CUDA_VISIBLE_DEVICES selects target GPU UUID cleanly
        def _fake_runner(cmd: Any, **_kw: Any) -> tuple[int, str]:
            cmd_s = " ".join(cmd)
            if "clocks.max.memory" in cmd_s:
                return (
                    0,
                    "0, GPU-p1000, P8, 405, 3004, 1, 3, 16, 16\n"
                    "1, GPU-rtx3090, P8, 405, 9751, 1, 3, 4, 16\n",
                )
            if "compute_cap" in cmd_s:
                return (
                    0,
                    "Quadro P1000, 4096, 100, 3996, 6.1, 1, 16\n"
                    "NVIDIA GeForce RTX 3090, 24576, 100, 24476, 8.6, 1, 4\n",
                )
            return (1, "")

        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-rtx3090"}):
            from rooflab.roofline_probe import _profile_from_detected_host

            host_det = detect_host_hardware(
                bench_mem=False,
                cmd_runner=_fake_runner,
                which_fn=lambda n: "/usr/bin/nvidia-smi" if n == "nvidia-smi" else None,
            )
            prof, _ = _profile_from_detected_host(host_det)
            self.assertEqual(prof.gpu_arch, "sm_86")
            self.assertAlmostEqual(prof.pcie_bw_gbs, 3.25, places=2)


if __name__ == "__main__":
    unittest.main()
