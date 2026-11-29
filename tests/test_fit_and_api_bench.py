"""Pure-CPU unit tests for orion_opt_lab.model_fit and orion_opt_lab.api_bench.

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
import pathlib
import struct
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from typing import Any
from unittest import mock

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
    load_gguf_fit_spec,
    render_fit_table,
    resolve_fit_hardware,
    run_fit_matrix,
    scan_gguf_dir,
    scan_models_dir,
)
from orion_opt_lab.roofline_probe import (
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
