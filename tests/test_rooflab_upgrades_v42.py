"""Offline CPU-only unit & CLI tests for rooflab v4.2 upgrades (#1100 1..6)."""

from __future__ import annotations

import hashlib
import io
import json
import random
import struct
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from rooflab import cli, cuda_microbench, doctor, model_fit, stats_gate
from rooflab.contract_smoke import build_contract_cases, run_contract_smoke
from rooflab.engine_compare import (
    aggregate_engine_reports,
    render_engine_compare_ascii,
    run_engine_compare,
)
from rooflab.falsification_ledger import (
    append_calibration_entry,
    check_known_falsifications,
    load_falsification_registry,
    render_calibration_ascii,
    render_falsifications_ascii,
    summarize_calibration_ledger,
)
from rooflab.parity_gate import (
    compute_op_nmse,
    compute_step0_logits_kl,
    detect_moe_router_nearties,
    evaluate_three_stage_parity,
    render_parity_gate_ascii,
)


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _build_synthetic_q4_0_gguf(
    path: Path,
    *,
    vocab_size: int = 32000,
    low_entropy: bool = False,
) -> Path:
    """Create a tiny valid GGUF v3 Q4_0 file with tensor payload blocks."""
    # Metadata: general.architecture="llama", llama.vocab_size=vocab_size, general.alignment=32
    kv_items = [
        (_pack_gguf_str("general.architecture"), 8, _pack_gguf_str("llama")),
        (_pack_gguf_str("general.name"), 8, _pack_gguf_str("Synthetic-Q4-Test")),
        (_pack_gguf_str("general.alignment"), 4, struct.pack("<I", 32)),
        (_pack_gguf_str("llama.block_count"), 4, struct.pack("<I", 2)),
        (_pack_gguf_str("llama.embedding_length"), 4, struct.pack("<I", 512)),
        (_pack_gguf_str("llama.attention.head_count_kv"), 4, struct.pack("<I", 4)),
        (_pack_gguf_str("llama.vocab_size"), 4, struct.pack("<I", vocab_size)),
    ]

    # Single weight tensor blk.0.ffn_gate.weight: [512, 256] elements = 131072 elems = 4096 Q4_0 blocks * 18B = 73728B
    rows, cols = 512, 256
    n_elems = rows * cols
    n_blocks = n_elems // 32
    n_bytes = n_blocks * 18  # Q4_0 id=2 (32 elems, 18 B)

    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, 1, len(kv_items)))
    for k_b, vt, v_b in kv_items:
        buf.extend(k_b)
        buf.extend(struct.pack("<I", vt))
        buf.extend(v_b)

    # Tensor info: blk.0.ffn_gate.weight, 2D [cols, rows], tid=2 (Q4_0), offset=0
    buf.extend(_pack_gguf_str("blk.0.ffn_gate.weight"))
    buf.extend(struct.pack("<IQQIQ", 2, cols, rows, 2, 0))

    # Align data section to 32 bytes
    pad = (32 - (len(buf) % 32)) % 32
    buf.extend(b"\x00" * pad)

    if low_entropy:
        # Uniform low-entropy Q4_0 weights -> high compression saving (>80%)
        payload = bytes([0x3C, 0x00] + [0x00] * 16) * n_blocks
    else:
        rng = random.Random(42)
        payload_ba = bytearray()
        for _ in range(n_blocks):
            payload_ba.extend(struct.pack("<H", 0x3C00))
            payload_ba.extend(rng.randbytes(16))
        payload = bytes(payload_ba)
    assert len(payload) == n_bytes
    buf.extend(payload)

    path.write_bytes(bytes(buf))
    return path


class _MockServerState:
    def __init__(
        self,
        *,
        fail_on_nprobs_1: bool = False,
        omit_probs: bool = False,
        use_top_logprobs_key: bool = False,
        enforce_bool_logprobs: bool = True,
        bad_content_logprobs: bool = False,
        empty_content_logprobs: bool = False,
        use_openai_content_logprobs: bool = False,
    ) -> None:
        self.requests_seen: list[dict[str, object]] = []
        self.fail_on_nprobs_1 = fail_on_nprobs_1
        self.omit_probs = omit_probs
        self.use_top_logprobs_key = use_top_logprobs_key
        self.enforce_bool_logprobs = enforce_bool_logprobs
        self.bad_content_logprobs = bad_content_logprobs
        self.empty_content_logprobs = empty_content_logprobs
        self.use_openai_content_logprobs = use_openai_content_logprobs


def _make_mock_contract_server(**state_kw: object) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockContractHandler)
    srv.mock_state = _MockServerState(**state_kw)  # type: ignore[attr-defined]
    return srv


class _MockContractHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return None

    def _state(self) -> _MockServerState:
        return self.server.mock_state  # type: ignore[attr-defined]

    def do_GET(self) -> None:
        if self.path.endswith("/models"):
            body = json.dumps({"data": [{"id": "mock-gemma4-q4"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        st = self._state()
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length > 0 else b"{}"
        payload = json.loads(raw.decode("utf-8"))
        st.requests_seen.append({"path": self.path, "payload": payload})

        if st.enforce_bool_logprobs and "logprobs" in payload:
            if not isinstance(payload["logprobs"], bool):
                err = json.dumps({"error": "logprobs must be boolean (server-common.cpp:1690)"}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return

        npb = int(payload.get("n_probs") or 0)
        if st.fail_on_nprobs_1 and npb == 1:
            err = json.dumps({"error": "simulated n_probs=1 regression"}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)
            return

        resp: dict[str, object] = {
            "id": "cmpl-mock",
            "model": payload.get("model", "mock"),
            "tokens_predicted": int(payload.get("max_tokens") or 4),
            "choices": [
                {
                    "index": 0,
                    "text": " 43, 44",
                    "finish_reason": "length",
                }
            ],
            "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
        }
        if npb > 0 and not st.omit_probs:
            if st.empty_content_logprobs:
                resp["choices"][0]["logprobs"] = {"content": []}  # type: ignore[index]
            elif st.bad_content_logprobs:
                resp["choices"][0]["logprobs"] = {"content": [{"token": " 43", "logprob": "bad"}]}  # type: ignore[index]
            elif st.use_openai_content_logprobs:
                top_c = [{"token": f"tok_{i}", "logprob": round(-0.05 * (i + 1), 4)} for i in range(min(npb, 20))]
                resp["choices"][0]["logprobs"] = {  # type: ignore[index]
                    "content": [{"token": " 43", "logprob": -0.05, "top_logprobs": top_c}]
                }
            elif st.use_top_logprobs_key:
                top = [{"id": i + 1, "token": f"tok_{i}", "logprob": round(-0.05 * (i + 1), 4)} for i in range(min(npb, 20))]
                resp["completion_probabilities"] = [{"id": 1, "token": " 43", "logprob": -0.05, "top_logprobs": top}]
            else:
                top = [{"token": f"tok_{i}", "prob": round(1.0 / float(max(1, npb)), 5)} for i in range(min(npb, 20))]
                resp["completion_probabilities"] = [{"content": " 43", "top_probs": top}]

        body = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class TestUpgrade1LayerProbe3PathCache(unittest.TestCase):
    def test_cu_source_separates_ldg_ldcg_ldcs_and_warmup(self) -> None:
        cu = cuda_microbench.generate_layer_probe_cu()
        self.assertIn("template <int CacheMode>", cu)
        self.assertIn("__ldg(&buf[idx])", cu)
        self.assertIn("__ldcg(&buf[idx])", cu)
        self.assertIn("__ldcs(&buf[idx])", cu)
        self.assertIn("probe_uint4_ws_read_kernel<0>", cu)
        self.assertIn("probe_uint4_ws_read_kernel<1>", cu)
        self.assertIn("probe_uint4_ws_read_kernel<2>", cu)
        self.assertIn("vram_stream_ldcs_gbps", cu)
        self.assertIn("L1_bw_gbps", cu)
        self.assertIn("--warmup-only", cu)
        self.assertNotIn("\u2014", cu)
        self.assertNotIn("\u2013", cu)

    def test_parse_and_render_3path_cache_metrics_width_and_fallback(self) -> None:
        sample = {
            "mode": "layer_probe",
            "gpu_name": "RTX 3090",
            "cc_major": 8,
            "cc_minor": 6,
            "sm_count": 82,
            "l2_hw_mb": 6.0,
            "smem_per_sm_bytes": 102400,
            "L1_bw_gbps": 7680.5,
            "L1_cliff_mb": 0.125,
            "L2_bw_gbps": 2208.2,
            "L2_cliff_mb": 9.745,
            "vram_stream_gbps": 859.49,
            "vram_stream_ldg_gbps": 857.10,
            "vram_stream_ldcs_gbps": 864.20,
            "cache_paths": {
                "ldg_l1_l2": {"peak_gbps": 7680.5, "cliff_mb": 0.125, "stream_gbps": 857.10},
                "ldcg_l2_only": {"peak_gbps": 2208.2, "cliff_mb": 9.745, "stream_gbps": 859.49},
                "ldcs_streaming": {"stream_gbps": 864.20, "ws_2mb_gbps": 871.0},
            },
            "l1_l2_ldg_curve": [{"ws_mb": 0.0625, "gbps": 7680.5, "passes": 1024, "kernel_us": 44.0}],
            "l2_sweep_curve": [{"ws_mb": 2.0, "gbps": 2208.2, "passes": 512, "kernel_us": 486.0}],
        }
        rep = cuda_microbench.parse_layer_probe_stdout(json.dumps(sample) + "\n")
        pv = rep["probe_vector"]
        self.assertAlmostEqual(pv["L1_bw_gbps"], 7680.5, places=1)
        self.assertAlmostEqual(pv["vram_stream_ldcs_gbps"], 864.2, places=1)
        self.assertEqual(rep["cross_layer_couplings"]["layers"]["layer1_smem_l1_l2"]["l1_bw_gbps"], 7680.5)
        ascii_box = cuda_microbench.render_layer_probe_ascii(rep)
        self.assertIn("L1(ldg)=7680", ascii_box)
        self.assertIn("ldcs=864.2", ascii_box)
        for line in ascii_box.splitlines():
            self.assertLessEqual(len(line), 78)

    def test_run_layer_probe_runs_warmup_before_telemetry_sampler(self) -> None:
        events: list[str] = []

        class _OrderSampler:
            def __init__(self, *args: object, **kwargs: object) -> None:
                self.samples: list[dict[str, object]] = []

            def __enter__(self) -> "_OrderSampler":
                events.append("sampler_enter")
                return self

            def __exit__(self, *args: object) -> None:
                events.append("sampler_exit")

        class _CP:
            returncode = 0
            stderr = ""
            stdout = json.dumps({"mode": "layer_probe", "sm_count": 82, "L2_bw_gbps": 2208.2, "vram_stream_gbps": 859.5}) + "\n"

        def _fake_sub(cmd: list[str], *args: object, **kwargs: object) -> _CP:
            events.append("warmup" if "--warmup-only" in cmd else "probe")
            return _CP()

        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            nvcc_p = cdir / "nvcc"
            nvcc_p.write_text("#!/bin/sh\n", encoding="utf-8")
            sig = hashlib.sha256(
                f"{hashlib.sha256(cuda_microbench.generate_layer_probe_cu().encode('utf-8')).hexdigest()}|{nvcc_p}|sm_86".encode("utf-8")
            ).hexdigest()[:16]
            bin_p = cdir / f"orion_layer_probe_sm_86_{sig}"
            bin_p.write_text("#!/bin/sh\n", encoding="utf-8")
            bin_p.chmod(0o755)
            with (
                mock.patch("rooflab.hw_probe.find_nvcc", return_value=str(nvcc_p)),
                mock.patch("rooflab.hw_probe.detect_cuda_arch", return_value="sm_86"),
                mock.patch("rooflab.cuda_microbench.TelemetrySampler", _OrderSampler),
                mock.patch("rooflab.cuda_microbench.subprocess.run", side_effect=_fake_sub),
            ):
                rep = cuda_microbench.run_layer_probe(arch="sm_86", cache_dir=cdir)

        self.assertTrue(rep["warmup_performed"])
        self.assertEqual(events, ["warmup", "sampler_enter", "probe", "sampler_exit"])


class TestUpgrade2ThreeStageMoeParityGate(unittest.TestCase):
    def test_exact_pass_and_stats_gate_reexport(self) -> None:
        self.assertIs(stats_gate.evaluate_three_stage_parity, evaluate_three_stage_parity)
        rep = evaluate_three_stage_parity(
            op_checks=[{"name": "mul_mat_q4_0", "ref_fp32": [1.0, -2.0, 3.0], "cand": [1.0001, -2.0, 3.0], "upstream": [1.0002, -2.0, 3.0]}],
            step0_checks=[{"prompt_id": "p0", "logits_off": [4.0, 1.0, -2.0], "logits_on": [4.0, 1.0001, -2.0]}],
            router_events=[{"layer": 8, "top_k": 2, "logits": [2.0, 1.5, 0.2, -0.5], "selected_off": [0, 1], "selected_on": [0, 1]}],
            token_exact_match=True,
        )
        self.assertTrue(rep["passed"])
        self.assertEqual(rep["verdict"], "PASS_EXACT")

    def test_stage1_op_nmse_fail(self) -> None:
        r = compute_op_nmse([1.0, 2.0, 3.0], [1.5, 2.5, 3.5], upstream=[1.001, 2.001, 3.001])
        self.assertFalse(r["passed"])
        rep = evaluate_three_stage_parity(
            op_checks=[{"name": "bad_op", "ref_fp32": [1.0, 2.0], "cand": [2.0, 3.0], "upstream_nmse": 1e-5}],
        )
        self.assertFalse(rep["passed"])
        self.assertEqual(rep["verdict"], "FAIL_OP_NMSE")

    def test_moe_neartie_routes_to_ppl_pass_and_drift_fail(self) -> None:
        # Layer 8 near-tie (< 1e-5 between k=2 rank #2 and #3) flips selected expert on 1-ULP rounding
        tie_logits_off = [3.0, 1.000004, 1.000000, -1.0]
        tie_logits_on = [3.0, 1.000000, 1.000005, -1.0]
        step0 = compute_step0_logits_kl([5.0, 1.0, 0.5], [5.0001, 1.0, 0.5])
        self.assertTrue(step0["passed"])
        nt = detect_moe_router_nearties(
            [{"layer": 8, "top_k": 2, "logits_off": tie_logits_off, "logits_on": tie_logits_on}],
            eps=1e-5,
        )
        self.assertTrue(nt["near_tie_detected"])
        self.assertEqual(nt["explained_flips"], 1)
        self.assertEqual(nt["unexplained_flips"], 0)
        self.assertEqual(nt["affected_layers"], [8])

        # Without PPL supplied -> NEEDS_PPL_VERIFICATION
        rep_need = evaluate_three_stage_parity(
            step0_checks=[{"logits_off": [5.0, 1.0], "logits_on": [5.0001, 1.0]}],
            router_events=[{"layer": 8, "top_k": 2, "logits_off": tie_logits_off, "logits_on": tie_logits_on}],
            token_exact_match=False,
        )
        self.assertFalse(rep_need["passed"])
        self.assertEqual(rep_need["verdict"], "NEEDS_PPL_VERIFICATION")
        self.assertTrue(rep_need["routed_to_ppl"])

        # With |Delta PPL| = 0.002 <= 0.005 -> ROUTED_TO_PPL_PASS
        rep_pass = evaluate_three_stage_parity(
            step0_checks=[{"logits_off": [5.0, 1.0], "logits_on": [5.0001, 1.0]}],
            router_events=[{"layer": 8, "top_k": 2, "logits_off": tie_logits_off, "logits_on": tie_logits_on}],
            token_exact_match=False,
            ppl_off=7.120,
            ppl_on=7.122,
        )
        self.assertTrue(rep_pass["passed"])
        self.assertEqual(rep_pass["verdict"], "ROUTED_TO_PPL_PASS")

        # With |Delta PPL| = 0.015 > 0.005 -> FAIL_PPL_DRIFT
        rep_fail = evaluate_three_stage_parity(
            step0_checks=[{"logits_off": [5.0, 1.0], "logits_on": [5.0001, 1.0]}],
            router_events=[{"layer": 8, "top_k": 2, "logits_off": tie_logits_off, "logits_on": tie_logits_on}],
            token_exact_match=False,
            ppl_off=7.120,
            ppl_on=7.135,
        )
        self.assertFalse(rep_fail["passed"])
        self.assertEqual(rep_fail["verdict"], "FAIL_PPL_DRIFT")

    def test_unexplained_router_flip_fails_even_with_small_ppl(self) -> None:
        rep = evaluate_three_stage_parity(
            router_events=[{"layer": 3, "top_k": 2, "logits_off": [4.0, 2.0, 0.5, -1.0], "selected_off": [0, 1], "selected_on": [0, 2]}],
            token_exact_match=False,
            ppl_off=7.120,
            ppl_on=7.120,
        )
        self.assertFalse(rep["passed"])
        self.assertEqual(rep["verdict"], "FAIL_UNEXPLAINED_ROUTER_FLIP")

    def test_parity_gate_cli_json_and_ascii(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            in_p = Path(td) / "parity.json"
            in_p.write_text(
                json.dumps(
                    {
                        "op_checks": [{"name": "op0", "ref_fp32": [1.0, 2.0], "cand": [1.0, 2.0], "upstream_nmse": 1e-6}],
                        "step0_checks": [{"logits_off": [3.0, 0.5], "logits_on": [3.0, 0.5001]}],
                        "router_events": [{"layer": 8, "top_k": 2, "logits_off": [2.0, 1.000003, 1.000001], "logits_on": [2.0, 1.000000, 1.000004]}],
                        "token_exact_match": False,
                        "ppl_off": 6.400,
                        "ppl_on": 6.401,
                    }
                ),
                encoding="utf-8",
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["parity-gate", "--input", str(in_p), "--json"])
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            self.assertEqual(out["verdict"], "ROUTED_TO_PPL_PASS")

            ascii_s = render_parity_gate_ascii(out)
            for line in ascii_s.splitlines():
                self.assertLessEqual(len(line), 78)


class TestUpgrade3ContractSmoke(unittest.TestCase):
    def test_full_grid_case_count(self) -> None:
        self.assertEqual(len(build_contract_cases(full_matrix=False)), 7)
        self.assertEqual(len(build_contract_cases(full_matrix=True)), 72)

    def test_contract_smoke_against_live_mock_http_and_cli(self) -> None:
        srv = _make_mock_contract_server()
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
            rep = run_contract_smoke(url=url, max_tokens=4, timeout_s=3.0, require_probs_field=True)
            self.assertTrue(rep["all_passed"])
            self.assertTrue(rep["full_parameter_coverage"])
            self.assertTrue(rep["within_time_budget"])
            self.assertEqual(rep["n_cases"], 7)
            # 6 np=1 cases + 1 np=4 case = 10 HTTP POST calls
            self.assertEqual(len(srv.mock_state.requests_seen), 10)  # type: ignore[attr-defined]

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["contract-smoke", "--url", url, "--require-probs"])
            self.assertEqual(rc, 0)
            for line in buf.getvalue().splitlines():
                self.assertLessEqual(len(line), 78)

            # Inject regression on n_probs=1 -> CLI must exit 2 and flag failure
            srv.mock_state.fail_on_nprobs_1 = True  # type: ignore[attr-defined]
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli.main(["contract-smoke", "--url", url, "--json"])
            self.assertEqual(rc2, 2)
            bad_rep = json.loads(buf2.getvalue())
            self.assertFalse(bad_rep["all_passed"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_remote_cleartext_api_key_rejected(self) -> None:
        with self.assertRaises(ValueError):
            run_contract_smoke(url="http://example.com/v1", api_key="secret-token")


class TestUpgrade4FitDeepDiagnostics(unittest.TestCase):
    def test_entropy_sampler_nogo_vs_go_and_fit_deep_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mdir_rand = Path(td) / "rand"
            mdir_rand.mkdir()
            p_rand = _build_synthetic_q4_0_gguf(mdir_rand / "gemma4-rand-Q4_0.gguf", vocab_size=262144, low_entropy=False)

            mdir_zero = Path(td) / "zero"
            mdir_zero.mkdir()
            p_zero = _build_synthetic_q4_0_gguf(mdir_zero / "sparse-zero-Q4_0.gguf", vocab_size=262144, low_entropy=True)

            ent_rand = model_fit.analyze_gguf_entropy(p_rand)
            self.assertEqual(ent_rand["status"], "SAMPLED")
            self.assertEqual(ent_rand["compression_verdict"], "NO-GO")
            self.assertLess(ent_rand["realistic_gpu_saving_pct"], 20.0)
            self.assertLess(ent_rand["elapsed_ms"], 1500.0)

            ent_zero = model_fit.analyze_gguf_entropy(p_zero)
            self.assertEqual(ent_zero["compression_verdict"], "GO")
            self.assertGreater(ent_zero["realistic_gpu_saving_pct"], 50.0)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["fit", "--profile", "rtx3090", "--models-dir", str(mdir_rand), "--deep", "--json"])
            self.assertEqual(rc, 0)
            rep = json.loads(buf.getvalue())
            self.assertTrue(rep["deep"])
            m0 = rep["models"][0]
            da = m0["deep_analysis"]
            self.assertEqual(da["entropy_analysis"]["compression_verdict"], "NO-GO")
            self.assertGreaterEqual(da["batch_crossover"]["mmvq_to_mmq_crossover_b"], 8)
            tbl = {row["batch_size"]: row for row in da["pcie_d2h_table"]}
            self.assertEqual(sorted(tbl.keys()), [1, 8, 16])
            self.assertEqual(tbl[1]["vocab_d2h_bytes"], 262144 * 4)
            self.assertAlmostEqual(tbl[8]["pcie_d2h_us"] / 8.0, tbl[1]["pcie_d2h_us"], delta=0.01)
            self.assertAlmostEqual(tbl[16]["pcie_d2h_us"] / 16.0, tbl[1]["pcie_d2h_us"], delta=0.01)

            # ASCII mode <= 78 cols
            buf_txt = io.StringIO()
            with redirect_stdout(buf_txt):
                rc2 = cli.main(["fit", "--profile", "rtx3090", "--models-dir", str(mdir_rand), "--deep"])
            self.assertEqual(rc2, 0)
            self.assertIn("DEEP DIAGNOSTICS", buf_txt.getvalue())
            for line in buf_txt.getvalue().splitlines():
                self.assertLessEqual(len(line), 78)

    def test_entropy_sampler_prioritizes_large_quantized_weights_over_small_f32_headers(self) -> None:
        """Regression test: small low-entropy F32 header tensors must not trigger false GO on quantized models."""
        import struct

        def _pack_str(s: str) -> bytes:
            b = s.encode("utf-8")
            return struct.pack("<Q", len(b)) + b

        # Deterministic high-entropy pseudo-random bytes (LFSR / xorshift-like PRNG)
        def _high_entropy_bytes(n: int, seed: int = 0x9E3779B9) -> bytes:
            out = bytearray(n)
            x = seed & 0xFFFFFFFF
            for i in range(n):
                x ^= (x << 13) & 0xFFFFFFFF
                x ^= (x >> 17) & 0xFFFFFFFF
                x ^= (x << 5) & 0xFFFFFFFF
                out[i] = x & 0xFF
            return bytes(out)

        with tempfile.TemporaryDirectory() as td:
            # 1. Quantized NVFP4 GGUF with 50 small zero-heavy F32 tensors at header start
            #    followed by 2 large high-entropy NVFP4 weight matrices (tid=40, blk=64, type_sz=36).
            p_mixed = Path(td) / "inkling-like-nvfp4.gguf"
            kvs = [
                ("general.architecture", 8, _pack_str("inkling2_loop")),
                ("general.name", 8, _pack_str("Inkling-Entropy-Regression")),
                ("general.alignment", 4, struct.pack("<I", 32)),
            ]
            # 50 small F32 tensors (tid=0, 16 KiB each = 800 KiB total) with all-zero low entropy
            small_payload = b"\x00" * 16384
            # 2 large NVFP4 tensors (tid=40, 20000 blocks x 36 B = 720,000 B each = 1.44 MB total > 50% mass)
            big_n_el = 20000 * 64
            big_nb = 20000 * 36
            big_payload_a = _high_entropy_bytes(big_nb, seed=0x12345678)
            big_payload_b = _high_entropy_bytes(big_nb, seed=0x87654321)

            tensors = []
            payloads = []
            offset = 0
            for idx in range(50):
                tensors.append((f"blk.{idx % 12}.loop_q_ctrl_down_{idx}.weight", (4096,), 0, offset))
                payloads.append(small_payload)
                offset += len(small_payload)
            for idx, pay in enumerate((big_payload_a, big_payload_b)):
                tensors.append((f"blk.{idx}.ffn_gate_up_exps.weight", (big_n_el,), 40, offset))
                payloads.append(pay)
                offset += len(pay)

            buf = bytearray()
            buf += b"GGUF"
            buf += struct.pack("<IQQ", 3, len(tensors), len(kvs))
            for k, vt, rv in kvs:
                buf += _pack_str(k) + struct.pack("<I", vt) + rv
            for tname, dims, tid, off in tensors:
                buf += _pack_str(tname) + struct.pack("<I", len(dims))
                for d in dims:
                    buf += struct.pack("<Q", d)
                buf += struct.pack("<IQ", tid, off)
            pad = (32 - (len(buf) % 32)) % 32
            buf += b"\x00" * pad
            for pay in payloads:
                buf += pay
            p_mixed.write_bytes(bytes(buf))

            ent = model_fit.analyze_gguf_entropy(p_mixed, max_tensors=40)
            self.assertEqual(ent["status"], "SAMPLED")
            self.assertEqual(ent["dominant_sampled_quant"], "NVFP4")
            self.assertEqual(ent["compression_verdict"], "NO-GO")
            self.assertLess(ent["realistic_gpu_saving_pct"], 5.0)
            self.assertEqual(ent["tensor_selection_strategy"], "size_desc_byte_weighted")
            self.assertGreater(ent["quantized_weight_bytes_total"], ent["fp_auxiliary_bytes_total"])
            self.assertGreater(ent["weight_coverage_pct"], 60.0)
            self.assertIn("NVFP4", ent["sampled_qtype_bytes"])
            self.assertNotIn("F32", ent["sampled_qtype_bytes"])

            # 2. Pure BF16 skewed-exponent checkpoint (zero quantized tensors) must still sample BF16 -> GO
            p_bf16 = Path(td) / "bf16-skewed.gguf"
            bf_pay = (b"\x3f\x80" * 65536)  # 128 KiB highly skewed BF16 weights
            buf2 = bytearray()
            buf2 += b"GGUF"
            buf2 += struct.pack("<IQQ", 3, 1, 2)
            for k, vt, rv in (
                ("general.architecture", 8, _pack_str("llama")),
                ("general.alignment", 4, struct.pack("<I", 32)),
            ):
                buf2 += _pack_str(k) + struct.pack("<I", vt) + rv
            buf2 += _pack_str("blk.0.ffn_gate.weight") + struct.pack("<IQ", 1, 65536) + struct.pack("<IQ", 30, 0)
            pad2 = (32 - (len(buf2) % 32)) % 32
            buf2 += b"\x00" * pad2 + bf_pay
            p_bf16.write_bytes(bytes(buf2))

            ent_bf16 = model_fit.analyze_gguf_entropy(p_bf16)
            self.assertEqual(ent_bf16["dominant_sampled_quant"], "BF16")
            self.assertEqual(ent_bf16["compression_verdict"], "GO")
            self.assertGreater(ent_bf16["realistic_gpu_saving_pct"], 50.0)


class TestUpgrade5EngineCompare(unittest.TestCase):
    def test_aggregate_parity_disqualification_and_telemetry_gain(self) -> None:
        rep_llama = {
            "engine": "llama.cpp",
            "tps": 245.3,
            "tokens_per_page": 500.0,
            "peak_vram_mib": 14800.0,
            "vm_swap_kb": 0,
            "t_start_ms": 0.0,
            "t_end_ms": 400.0,
            "iter_tps": [244.0, 246.6],
            "outputs": ["Invoice total 123.45 EUR"],
        }
        rep_vllm = {
            "engine": "vLLM",
            "tps": 195.0,
            "tokens_per_page": 500.0,
            "peak_vram_mib": 18200.0,
            "vm_swap_kb": 0,
            "t_start_ms": 500.0,
            "t_end_ms": 900.0,
            "iter_tps": [194.0, 196.0],
            "outputs": ["Invoice total 123.45 EUR"],
        }
        rep_sglang_bad = {
            "engine": "SGLang",
            "tps": 310.0,
            "tokens_per_page": 500.0,
            "peak_vram_mib": 19100.0,
            "vm_swap_kb": 0,
            "t_start_ms": 1000.0,
            "t_end_ms": 1400.0,
            "iter_tps": [309.0, 311.0],
            "outputs": ["CORRUPT GARBAGE TEXT"],
        }
        tel = [
            {"t_ms": 100.0, "temp_c": 58.0, "power_w": 245.0, "clk_sm_mhz": 1800.0, "vm_swap_kb": 0},
            {"t_ms": 300.0, "temp_c": 59.0, "power_w": 245.0, "clk_sm_mhz": 1800.0, "vm_swap_kb": 0},
            {"t_ms": 600.0, "temp_c": 60.0, "power_w": 292.5, "clk_sm_mhz": 1800.0, "vm_swap_kb": 0},
            {"t_ms": 800.0, "temp_c": 60.0, "power_w": 292.5, "clk_sm_mhz": 1800.0, "vm_swap_kb": 0},
            {"t_ms": 1100.0, "temp_c": 61.0, "power_w": 310.0, "clk_sm_mhz": 1800.0, "vm_swap_kb": 0},
            {"t_ms": 1300.0, "temp_c": 61.0, "power_w": 310.0, "clk_sm_mhz": 1800.0, "vm_swap_kb": 0},
        ]

        cmp_rep = aggregate_engine_reports([rep_llama, rep_vllm, rep_sglang_bad], telemetry_samples=tel)
        self.assertTrue(cmp_rep["void"])  # SGLang failed CER parity -> cannot win despite higher raw t/s
        self.assertEqual(cmp_rep["winner"], "llamacpp")
        by_eng = {e["engine"]: e for e in cmp_rep["engines"]}
        self.assertEqual(by_eng["llamacpp"]["j_per_tok"], round(245.0 / 245.3, 4))
        self.assertEqual(by_eng["vllm"]["j_per_tok"], round(292.5 / 195.0, 4))
        self.assertEqual(by_eng["vllm"]["parity"]["status"], "PASS")
        self.assertFalse(by_eng["sglang"]["parity"]["passed"])
        self.assertFalse(by_eng["sglang"]["eligible"])

        ascii_s = render_engine_compare_ascii(cmp_rep)
        for line in ascii_s.splitlines():
            self.assertLessEqual(len(line), 78)

        # CLI test cleanly passing when only clean arms included
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "llama.json"
            p2 = Path(td) / "vllm.json"
            pt = Path(td) / "tel.json"
            p1.write_text(json.dumps(rep_llama), encoding="utf-8")
            p2.write_text(json.dumps(rep_vllm), encoding="utf-8")
            pt.write_text(json.dumps({"samples": tel}), encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["engine-compare", "--input", str(p1), "--input", str(p2), "--telemetry-log", str(pt), "--json"])
            self.assertEqual(rc, 0)
            cli_out = json.loads(buf.getvalue())
            self.assertEqual(cli_out["winner"], "llamacpp")

    def test_run_engine_compare_uses_100ms_telemetry_sampler(self) -> None:
        observed_intervals: list[float] = []

        class _Fake100Sampler:
            def __init__(self, *, interval_ms: float = 100.0, **kwargs: object) -> None:
                observed_intervals.append(float(interval_ms))
                self.samples = [
                    {"t_ms": 50.0, "power_w": 220.0, "clk_sm_mhz": 1850.0, "vm_swap_kb": 0},
                ]

            def __enter__(self) -> "_Fake100Sampler":
                return self

            def __exit__(self, *args: object) -> None:
                return None

        with mock.patch("rooflab.engine_compare.TelemetrySampler", _Fake100Sampler):
            rep = run_engine_compare(
                [
                    {"engine": "llamacpp", "tps": 200.0, "outputs": ["ok"]},
                    {"engine": "vllm", "tps": 150.0, "outputs": ["ok"]},
                ],
                runner_fn=lambda spec: {"engine": spec["engine"], "tps": spec["tps"], "outputs": spec["outputs"], "peak_vram_mib": 14000.0},
            )
        self.assertEqual(observed_intervals, [100.0])
        self.assertFalse(rep["void"])
        self.assertEqual(rep["winner"], "llamacpp")


class TestUpgrade6FalsificationRegistryAndCalibration(unittest.TestCase):
    def test_registry_schema_hygiene_and_screening(self) -> None:
        reg = load_falsification_registry()
        self.assertGreaterEqual(reg["count"], 6)
        raw_txt = json.dumps(reg)
        self.assertNotIn("/home/", raw_txt)
        self.assertNotIn("\u2014", raw_txt)
        self.assertNotIn("\u2013", raw_txt)

        res_bad = check_known_falsifications(
            flags=["--lora-draft", "foo.gguf"],
            kv_dtype="q4_0",
            cache_op="__ldg",
            realistic_entropy_saving_pct=3.98,
        )
        self.assertEqual(res_bad["verdict"], "DISPROVEN_WARNING")
        ids = {m["id"] for m in res_bad["matches"]}
        self.assertIn("FALS-RUNTIME-LORA-DRAFT", ids)
        self.assertIn("FALS-KV-Q4_0-QUALITY", ids)
        self.assertIn("FALS-L2-PROBE-LDG-POISON", ids)
        self.assertIn("FALS-ENTROPY-GGUF-Q4Q5", ids)

        res_clean = check_known_falsifications(flags=["--spec-type", "mtp", "-bs"], kv_dtype="f16")
        self.assertEqual(res_clean["verdict"], "CLEAR")
        self.assertEqual(res_clean["flagged_count"], 0)

        for line in render_falsifications_ascii(res_bad).splitlines():
            self.assertLessEqual(len(line), 78)

    def test_calibration_ledger_mape_and_doctor_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cal_p = Path(td) / "cal.jsonl"
            append_calibration_entry(cal_p, model_name="gemma4-26b", predicted_us=4950.0, measured_us=5000.0, hardware_profile="rtx3090")
            append_calibration_entry(cal_p, model_name="gemma4-e4b", predicted_us=2970.0, measured_us=3000.0, hardware_profile="rtx3090")
            summ = summarize_calibration_ledger(cal_p)
            self.assertEqual(summ["n_entries"], 2)
            self.assertAlmostEqual(summ["mape_pct"], 1.0, places=2)
            self.assertAlmostEqual(summ["signed_bias_pct"], -1.0, places=2)
            self.assertAlmostEqual(summ["calibration_scale_factor"], round(8000.0 / 7920.0, 5), places=4)

            for line in render_calibration_ascii(summ).splitlines():
                self.assertLessEqual(len(line), 78)

            doc_warn = doctor.run_doctor(
                host_info={"system": "Linux", "cpu_model": "Test", "physical_cores": 8, "ram_total_mib": 32768, "ram_available_mib": 24000, "swap_used_mib": 0, "gpus": []},
                check_flags=["--lora-draft"],
                kv_dtype="q4_0",
                calibration_ledger=cal_p,
            )
            chk_map = {c["id"]: c for c in doc_warn["checks"]}
            self.assertEqual(chk_map["falsification_guard"]["status"], "WARN")
            self.assertEqual(chk_map["roofline_calibration"]["status"], "PASS")
            self.assertAlmostEqual(doc_warn["calibration_summary"]["mape_pct"], 1.0, places=2)

            buf1 = io.StringIO()
            with redirect_stdout(buf1):
                rc1 = cli.main(["falsifications", "list", "--json"])
            self.assertEqual(rc1, 0)
            self.assertGreaterEqual(json.loads(buf1.getvalue())["count"], 6)

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli.main(["falsifications", "check", "--flag=--lora-draft", "--strict"])
            self.assertEqual(rc2, 2)

            buf2b = io.StringIO()
            with redirect_stdout(buf2b):
                rc2b = cli.main(["falsifications", "check", "--kv-dtype", "q4_0", "--strict"])
            self.assertEqual(rc2b, 2)
            self.assertIn("FALS-KV-Q4_0-QUALITY", buf2b.getvalue())

            buf3 = io.StringIO()
            with redirect_stdout(buf3):
                rc3 = cli.main(["calibration", "report", str(cal_p)])
            self.assertEqual(rc3, 0)
            self.assertIn("MAPE=1.0%", buf3.getvalue())

    def test_wave4_podg_falsifications_registered_and_screened(self) -> None:
        from rooflab.falsification_ledger import _BUILTIN_FALLBACK_ENTRIES

        reg = load_falsification_registry()
        self.assertGreaterEqual(reg["count"], 13)
        self.assertGreaterEqual(reg["count"], len(_BUILTIN_FALLBACK_ENTRIES))
        ids_all = {e["id"] for e in reg["entries"]}
        expected_new = {
            "FALS-SPEC-CONF-DYNK-FULLGPU",
            "FALS-SM86-LDCG-SOA128",
            "FALS-LFM25-DSPARK-LORA",
            "FALS-ENTROPY-ZIPSERV-3BIT4BIT",
            "FALS-LMHEAD-CAUCHY-SCHWARZ-EXACT",
            "FALS-RMSNORM-PER-CTA-PROLOGUE",
            "FALS-IQ3S-SWIGLU-SMEM-LUT",
        }
        self.assertTrue(expected_new.issubset(ids_all))

        # 1. ORION_SPEC_CONF_DYNK=1 flags, while ORION_SPEC_CONF_DYNK=0 stays CLEAR
        r_dynk_on = check_known_falsifications(flags=["ORION_SPEC_CONF_DYNK=1"])
        self.assertEqual(r_dynk_on["verdict"], "DISPROVEN_WARNING")
        self.assertIn("FALS-SPEC-CONF-DYNK-FULLGPU", {m["id"] for m in r_dynk_on["matches"]})
        r_dynk_off = check_known_falsifications(flags=["ORION_SPEC_CONF_DYNK=0", "-bs"], kv_dtype="f16")
        self.assertEqual(r_dynk_off["verdict"], "CLEAR")

        # 2. ld.global.cg / __ldcg on sm_86 Q4_0 SoA-128 flags, while pure L2 __ldcg probe stays CLEAR
        r_ldcg_soa = check_known_falsifications(cache_op="__ldcg", proposal_text="sm_86 Q4_0 SoA-128 kernel")
        self.assertIn("FALS-SM86-LDCG-SOA128", {m["id"] for m in r_ldcg_soa["matches"]})
        r_ldcg_ptx = check_known_falsifications(cache_op="ld.global.cg")
        self.assertIn("FALS-SM86-LDCG-SOA128", {m["id"] for m in r_ldcg_ptx["matches"]})
        r_ldcg_probe = check_known_falsifications(cache_op="__ldcg")
        self.assertEqual(r_ldcg_probe["verdict"], "CLEAR")

        # 3. LFM2.5-24B DSpark LoRA fine-tune flags
        r_lfm = check_known_falsifications(proposal_text="Train LFM2.5-24B DSpark LoRA fine-tune")
        self.assertIn("FALS-LFM25-DSPARK-LORA", {m["id"] for m in r_lfm["matches"]})

        # 4. ZipServ/DFloat11 on 4-bit/3-bit GGUFs flags via keyword and <15% realistic saving
        r_zip = check_known_falsifications(proposal_text="ZipServ on NVFP4/IQ3_S GGUF", realistic_entropy_saving_pct=3.5)
        self.assertIn("FALS-ENTROPY-ZIPSERV-3BIT4BIT", {m["id"] for m in r_zip["matches"]})
        r_bf16_ok = check_known_falsifications(realistic_entropy_saving_pct=25.0)
        self.assertEqual(r_bf16_ok["verdict"], "CLEAR")

        # 5. Exact Cauchy-Schwarz / SVD upper-bound lm_head pruning flags, while plain exact lm_head GEMV stays CLEAR
        r_lmcs = check_known_falsifications(proposal_text="Exact Cauchy-Schwarz lm_head pruning with SVD residual")
        self.assertIn("FALS-LMHEAD-CAUCHY-SCHWARZ-EXACT", {m["id"] for m in r_lmcs["matches"]})
        r_lmok = check_known_falsifications(proposal_text="Exact full lm_head SoA-128 GEMV + GPU argmax")
        self.assertEqual(r_lmok["verdict"], "CLEAR")

        # 6. Per-CTA RMSNorm->Q8_1 prologue replication inside GEMV flags, while single shared RMSNorm->side_q8 stays CLEAR
        r_rms_bad = check_known_falsifications(proposal_text="Replicate RMS_NORM->Q8_1 in per-CTA GEMV prologue")
        self.assertIn("FALS-RMSNORM-PER-CTA-PROLOGUE", {m["id"] for m in r_rms_bad["matches"]})
        r_rms_ok = check_known_falsifications(proposal_text="Single shared RMSNorm->Q8_1 writing side_q8 for GEMV")
        self.assertEqual(r_rms_ok["verdict"], "CLEAR")

        # 7. SMEM-LUT staging for IQ3_S SwiGLU flags, while baseline SoA-32 IQ3_S SwiGLU + strided MoE Down stays CLEAR
        r_iq3_bad = check_known_falsifications(proposal_text="Stage iq3s_grid LUT in SMEM for IQ3_S SwiGLU kernel")
        self.assertIn("FALS-IQ3S-SWIGLU-SMEM-LUT", {m["id"] for m in r_iq3_bad["matches"]})
        r_iq3_ok = check_known_falsifications(proposal_text="Baseline SoA-32 IQ3_S SwiGLU + 246-CTA strided IQ3_S MoE Down")
        self.assertEqual(r_iq3_ok["verdict"], "CLEAR")

        # CLI list & strict check coverage + ASCII width <= 78
        buf_list = io.StringIO()
        with redirect_stdout(buf_list):
            rc_list = cli.main(["falsifications", "list"])
        self.assertEqual(rc_list, 0)
        list_out = buf_list.getvalue()
        for fid in expected_new:
            self.assertIn(fid, list_out)
        for line in list_out.splitlines():
            self.assertLessEqual(len(line), 78)

        buf_chk = io.StringIO()
        with redirect_stdout(buf_chk):
            rc_chk = cli.main(["falsifications", "check", "--flag=ORION_SPEC_CONF_DYNK=1", "--strict"])
        self.assertEqual(rc_chk, 2)
        self.assertIn("FALS-SPEC-CONF-DYNK-FULLGPU", buf_chk.getvalue())


class TestV42EdgeCasesAndZeroNumpy(unittest.TestCase):
    def test_zero_numpy_all_v42_modules(self) -> None:
        import os
        import subprocess
        import sys

        repo_root = Path(__file__).resolve().parents[1]
        script = (
            "import sys\n"
            "sys.modules['numpy'] = None\n"
            "from rooflab.parity_gate import evaluate_three_stage_parity\n"
            "from rooflab.contract_smoke import build_contract_cases\n"
            "from rooflab.model_fit import run_fit_matrix\n"
            "from rooflab.engine_compare import aggregate_engine_reports\n"
            "from rooflab.falsification_ledger import check_known_falsifications\n"
            "p = evaluate_three_stage_parity(token_exact_match=True)\n"
            "assert p['passed'] is True\n"
            "assert len(build_contract_cases()) == 7\n"
            "f = run_fit_matrix('rtx3090', deep=True)\n"
            "assert f['deep'] is True\n"
            "e = aggregate_engine_reports([{'engine':'llamacpp','tps':100.0,'outputs':['a']},{'engine':'vllm','tps':90.0,'outputs':['a']}])\n"
            "assert e['winner'] == 'llamacpp'\n"
            "c = check_known_falsifications(kv_dtype='f16')\n"
            "assert c['verdict'] == 'CLEAR'\n"
            "print('V42_ZERO_NUMPY_OK')\n"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(repo_root)
        cp = subprocess.run([sys.executable, "-B", "-c", script], cwd=str(repo_root), env=env, capture_output=True, text=True, check=False)
        self.assertEqual(cp.returncode, 0, msg=f"stderr={cp.stderr}")
        self.assertIn("V42_ZERO_NUMPY_OK", cp.stdout)

    def test_parity_gate_kl_fail_and_nonfinite_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compute_step0_logits_kl([1.0, float("nan")], [1.0, 2.0])
        rep = evaluate_three_stage_parity(
            step0_checks=[{"logits_off": [8.0, 0.0, 0.0], "logits_on": [0.0, 8.0, 0.0]}],
            kl_tol=1e-4,
        )
        self.assertFalse(rep["passed"])
        self.assertEqual(rep["verdict"], "FAIL_STEP0_LOGITS")

    def test_contract_smoke_chat_mode_and_missing_probs_fail(self) -> None:
        srv = _make_mock_contract_server(omit_probs=True)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
            rep = run_contract_smoke(url=url, endpoint_kind="chat", max_tokens=4, timeout_s=3.0, require_probs_field=True)
            self.assertFalse(rep["all_passed"])
            self.assertTrue(any(r["path"].endswith("/chat/completions") for r in srv.mock_state.requests_seen))  # type: ignore[attr-defined]
        finally:
            srv.shutdown()
            srv.server_close()

    def test_fit_deep_catalog_prior_mode_and_ascii(self) -> None:
        rep = model_fit.run_fit_matrix("rtx3090", deep=True)
        self.assertTrue(rep["deep"])
        self.assertGreater(len(rep["models"]), 0)
        da = rep["models"][0]["deep_analysis"]
        self.assertEqual(da["entropy_analysis"]["status"], "CATALOG_OR_REMOTE_PRIOR")
        self.assertEqual(da["entropy_analysis"]["compression_verdict"], "NO-GO")
        txt = model_fit.render_fit_table(rep)
        for line in txt.splitlines():
            self.assertLessEqual(len(line), 78)

    def test_engine_compare_swap_void_vs_allow_swap(self) -> None:
        a = {"engine": "llamacpp", "tps": 200.0, "vm_swap_kb": 0, "outputs": ["ok"]}
        b = {"engine": "vllm", "tps": 220.0, "vm_swap_kb": 1024, "outputs": ["ok"]}
        rep_void = aggregate_engine_reports([a, b], allow_swap=False)
        self.assertTrue(rep_void["void"])
        self.assertEqual(rep_void["winner"], "llamacpp")
        rep_allow = aggregate_engine_reports([a, b], allow_swap=True)
        self.assertFalse(rep_allow["void"])
        self.assertEqual(rep_allow["winner"], "vllm")

    def test_calibration_cli_add_and_multi_hw_breakdown(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cal_p = Path(td) / "cal_cli.jsonl"
            buf1 = io.StringIO()
            with redirect_stdout(buf1):
                rc1 = cli.main(["calibration", "add", str(cal_p), "--model", "qwen36", "--predicted-us", "1050", "--measured-us", "1000", "--hardware", "rtx3090", "--op", "decode"])
            self.assertEqual(rc1, 0)
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli.main(["calibration", "add", str(cal_p), "--model", "lfm24b", "--predicted-us", "18000", "--measured-us", "20000", "--hardware", "orion-p52", "--op", "prefill"])
            self.assertEqual(rc2, 0)
            summ = summarize_calibration_ledger(cal_p)
            self.assertEqual(summ["n_entries"], 2)
            self.assertIn("rtx3090", summ["by_hardware"])
            self.assertIn("orion-p52", summ["by_hardware"])
            self.assertAlmostEqual(summ["mape_pct"], 7.5, places=2)

    def test_falsifications_list_filter_and_cli_ascii(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["falsifications", "list", "--category", "weight_compression"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("FALS-ENTROPY-GGUF-Q4Q5", out)
        for line in out.splitlines():
            self.assertLessEqual(len(line), 78)

    def test_rooflab_lazy_exports_resolve_all_v42_apis(self) -> None:
        import rooflab as lab

        for sym in (
            "evaluate_three_stage_parity",
            "run_contract_smoke",
            "analyze_gguf_entropy",
            "aggregate_engine_reports",
            "run_engine_compare",
            "load_falsification_registry",
            "check_known_falsifications",
            "append_calibration_entry",
            "summarize_calibration_ledger",
        ):
            self.assertTrue(callable(getattr(lab, sym)), msg=f"missing lazy export {sym}")

    def test_find_nvcc_cuda_home_fallback_no_pii(self) -> None:
        from rooflab.hw_probe import find_nvcc

        with tempfile.TemporaryDirectory() as td:
            fake_bin = Path(td) / "bin"
            fake_bin.mkdir()
            nvcc_f = fake_bin / "nvcc"
            nvcc_f.write_text("#!/bin/sh\n", encoding="utf-8")
            with (
                mock.patch("rooflab.hw_probe.shutil.which", return_value=None),
                mock.patch.dict("os.environ", {"ORION_NVCC": "", "CUDA_HOME": td}, clear=False),
            ):
                self.assertEqual(find_nvcc(), str(nvcc_f))

    def test_contract_smoke_completions_bool_logprobs_and_top_logprobs(self) -> None:
        srv = _make_mock_contract_server(use_top_logprobs_key=True)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            rep = run_contract_smoke(url=url, endpoint_kind="completions", max_tokens=4, timeout_s=3.0, require_probs_field=True)
            self.assertTrue(rep["all_passed"])
            self.assertEqual(rep["n_passed"], 7)
            nprobs_reqs = [r["payload"] for r in srv.mock_state.requests_seen if int(r["payload"].get("n_probs") or 0) > 0]  # type: ignore[attr-defined]
            self.assertGreaterEqual(len(nprobs_reqs), 3)
            for pl in nprobs_reqs:
                self.assertIs(pl["logprobs"], True)
                self.assertEqual(pl["top_logprobs"], min(20, int(pl["n_probs"])))
            c_20 = [c for c in rep["cases"] if c["n_probs"] == 20][0]
            self.assertEqual(c_20["max_probs_seen"], 20)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
