"""Offline CPU-only regression tests for security, privacy, license, and scientific audit fixes."""

from __future__ import annotations

import importlib.util
import io
import json
import math
import os
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from rooflab import cuda_microbench, domain_bench, evolve, hw_probe_v2, optimize
from rooflab.card import write_svg_card
from rooflab.contract_smoke import build_contract_cases, run_contract_smoke
from rooflab.diagnose import parse_prometheus_metrics
from rooflab.doctor import VALID_CHECK_STATUSES, render_doctor_ascii, run_doctor
from rooflab.engine_compare import _slice_telemetry_window, aggregate_engine_reports, run_engine_compare
from rooflab.falsification_ledger import (
    check_known_falsifications,
    load_falsification_registry,
    summarize_calibration_ledger,
)
from rooflab.hw_probe import find_nvcc, normalize_cuda_arch
from rooflab.live_monitor import TelemetrySampler, correlate_telemetry
from rooflab.parity_gate import (
    compute_op_nmse,
    compute_step0_logits_kl,
    detect_moe_router_nearties,
    evaluate_three_stage_parity,
)
from rooflab.patch_exporter import export_sanitized_patches, scrub_patch_text
from rooflab.stats_gate import analyze_paired_ab

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_imatrix_module():
    path = REPO_ROOT / "kits" / "training" / "job_w5_universal_bf16_imatrix.py"
    spec = importlib.util.spec_from_file_location("job_w5_universal_bf16_imatrix", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class _SSEState:
    def __init__(self, *, token_delay_s: float) -> None:
        self.token_delay_s = float(token_delay_s)


class _MockSSEHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return None

    def do_GET(self) -> None:
        if self.path.endswith("/models"):
            body = json.dumps({"data": [{"id": "mock-sse-model"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        _ = self.rfile.read(length) if length > 0 else b"{}"
        st: _SSEState = self.server.sse_state  # type: ignore[attr-defined]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        for idx in range(6):
            if st.token_delay_s > 0.0:
                time.sleep(st.token_delay_s)
            ev = {"choices": [{"index": 0, "delta": {"content": f"t{idx} "}}]}
            self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
            self.wfile.flush()
        done_meta = {"choices": [], "usage": {"prompt_tokens": 8, "completion_tokens": 6}}
        self.wfile.write(f"data: {json.dumps(done_meta)}\n\n".encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def _make_sse_server(token_delay_s: float) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockSSEHandler)
    srv.sse_state = _SSEState(token_delay_s=token_delay_s)  # type: ignore[attr-defined]
    return srv


class _FlexState:
    def __init__(self, *, redirect_to: str | None = None, oversized: bool = False, prom_text: str = "") -> None:
        self.redirect_to = redirect_to
        self.oversized = oversized
        self.prom_text = prom_text


class _FlexHTTPHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return None

    def do_GET(self) -> None:
        st: _FlexState = self.server.flex_state  # type: ignore[attr-defined]
        if st.redirect_to is not None:
            self.send_response(302)
            self.send_header("Location", st.redirect_to)
            self.end_headers()
            return
        raw = st.prom_text.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self) -> None:
        st: _FlexState = self.server.flex_state  # type: ignore[attr-defined]
        length = int(self.headers.get("Content-Length") or 0)
        _ = self.rfile.read(length) if length > 0 else b"{}"
        if st.redirect_to is not None:
            self.send_response(302)
            self.send_header("Location", st.redirect_to)
            self.end_headers()
            return
        body_obj = {"choices": [{"message": {"content": "x" * 64}}], "usage": {"prompt_tokens": 4, "completion_tokens": 2}}
        raw = json.dumps(body_obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def _make_flex_server(**kw: object) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _FlexHTTPHandler)
    srv.flex_state = _FlexState(**kw)  # type: ignore[attr-defined]
    return srv


class _ContractState:
    def __init__(self, *, logprobs_payload: object = None, force_500: bool = False) -> None:
        self.logprobs_payload = logprobs_payload
        self.force_500 = force_500


class _ContractEdgeHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return None

    def do_GET(self) -> None:
        if self.path.endswith("/models"):
            raw = json.dumps({"data": [{"id": "edge-mock"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        st: _ContractState = self.server.cstate  # type: ignore[attr-defined]
        length = int(self.headers.get("Content-Length") or 0)
        raw_in = self.rfile.read(length) if length > 0 else b"{}"
        payload = json.loads(raw_in.decode("utf-8"))
        if st.force_500:
            self.send_response(500)
            self.end_headers()
            return
        c0: dict[str, object] = {"index": 0, "text": " 43, 44", "finish_reason": "length"}
        if int(payload.get("n_probs") or 0) > 0 and st.logprobs_payload is not None:
            c0["logprobs"] = st.logprobs_payload
        resp = {
            "id": "cmpl-edge",
            "tokens_predicted": 4,
            "choices": [c0],
            "usage": {"prompt_tokens": 4, "completion_tokens": 4},
        }
        raw = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def _make_contract_edge_server(**kw: object) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _ContractEdgeHandler)
    srv.cstate = _ContractState(**kw)  # type: ignore[attr-defined]
    return srv


class TestSecurityAndHardeningFixes(unittest.TestCase):
    def test_layer_probe_cache_rejects_symlink_mode_and_reports_nonzero_stack_spill(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            real_c = td_p / "real_cache"
            real_c.mkdir(mode=0o700)
            sym_c = td_p / "sym_cache"
            sym_c.symlink_to(real_c)
            fake_nvcc = td_p / "nvcc"
            fake_nvcc.write_text("#!/bin/sh\n", encoding="utf-8")

            with (
                mock.patch("rooflab.hw_probe.find_nvcc", return_value=str(fake_nvcc)),
                mock.patch("rooflab.hw_probe.detect_cuda_arch", return_value="sm_86"),
            ):
                with self.assertRaises(PermissionError):
                    cuda_microbench.run_layer_probe(arch="sm_86", cache_dir=sym_c)

                if os.name != "nt":
                    bad_mode_dir = td_p / "world_writable"
                    bad_mode_dir.mkdir(mode=0o777)
                    bad_mode_dir.chmod(0o777)
                    with self.assertRaises(PermissionError):
                        cuda_microbench.run_layer_probe(arch="sm_86", cache_dir=bad_mode_dir)

                # Non-zero ptxas stack frame must flip ptxas_zero_spills to False
                ptxas_stack_stderr = (
                    "ptxas info    : Compiling entry function '_Z8test_lpv' for 'sm_86'\n"
                    "ptxas info    : Function properties for _Z8test_lpv\n"
                    "    24 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
                    "ptxas info    : Used 48 registers, 0 bytes smem\n"
                )
                probe_stdout = json.dumps(
                    {"mode": "layer_probe", "sm_count": 82, "L2_bw_gbps": 2200.0, "vram_stream_gbps": 860.0}
                ) + "\n"

                def _fake_sub(cmd: list[str], *args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
                    if str(fake_nvcc) in cmd[0]:
                        out_idx = cmd.index("-o") + 1
                        Path(cmd[out_idx]).write_text("#!/bin/sh\n", encoding="utf-8")
                        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr=ptxas_stack_stderr)
                    return subprocess.CompletedProcess(cmd, 0, stdout=probe_stdout, stderr="")

                xdg_dir = td_p / "xdg_cache"
                with (
                    mock.patch.dict("os.environ", {"XDG_CACHE_HOME": str(xdg_dir)}, clear=False),
                    mock.patch("rooflab.cuda_microbench.subprocess.run", side_effect=_fake_sub),
                    mock.patch("rooflab.cuda_microbench.TelemetrySampler") as m_ts,
                ):
                    m_ts.return_value.__enter__.return_value.samples = []
                    rep = cuda_microbench.run_layer_probe(arch="sm_86")

                self.assertFalse(rep["ptxas_zero_spills"])
                default_cuda_cache = xdg_dir / "rooflab" / "cuda_cache"
                self.assertTrue(default_cuda_cache.is_dir())
                if os.name != "nt":
                    self.assertEqual(stat.S_IMODE(default_cuda_cache.stat().st_mode), 0o700)

    def test_omp_barrier_probe_rejects_symlink_and_bad_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            real_c = td_p / "real_omp"
            real_c.mkdir(mode=0o700)
            sym_c = td_p / "sym_omp"
            sym_c.symlink_to(real_c)
            with mock.patch("rooflab.hw_probe_v2._find_omp_cxx", return_value="/usr/bin/g++"):
                with self.assertRaises(PermissionError):
                    hw_probe_v2._run_native_omp_barrier_probe(4, 5, 10, cache_dir=sym_c)
                if os.name != "nt":
                    bad_dir = td_p / "bad_omp_mode"
                    bad_dir.mkdir(mode=0o777)
                    bad_dir.chmod(0o777)
                    with self.assertRaises(PermissionError):
                        hw_probe_v2._run_native_omp_barrier_probe(4, 5, 10, cache_dir=bad_dir)

    def test_imatrix_symlink_traversal_gguf_caps_and_ld_library_path(self) -> None:
        mod = _load_imatrix_module()
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            outside = td_p / "outside.txt"
            outside.write_text("keep", encoding="utf-8")

            # Build tarball with unsafe manifest symlink escaping cache root
            for bad_entry in (
                {"bin/evil": {"is_symlink": True, "link_target": "/etc/passwd"}},
                {"bin/evil": {"is_symlink": True, "link_target": "../../outside.txt"}},
                {"../../escape_link": {"is_symlink": True, "link_target": "llama-imatrix"}},
            ):
                tar_p = td_p / "sm86_cache.tar.gz"
                man = {
                    "schema_version": mod.BIN_CACHE_SCHEMA,
                    "cuda_arch_digits": "86",
                    "files": bad_entry,
                }
                man_bytes = json.dumps(man).encode("utf-8")
                with tarfile.open(tar_p, "w:gz") as tf:
                    ti = tarfile.TarInfo("orion_colab_bin_cache/manifest.json")
                    ti.size = len(man_bytes)
                    tf.addfile(ti, io.BytesIO(man_bytes))
                with self.assertRaises(ValueError):
                    mod.discover_cached_imatrix_binaries([tar_p], td_p / "dest", "86")

            # Malicious GGUF bounds (n_kv exceeds cap)
            bad_gguf = td_p / "evil.imatrix.gguf"
            bad_gguf.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 1, 999999))
            with self.assertRaises(ValueError):
                mod.inspect_imatrix_gguf(bad_gguf)

        # Verify no trailing colon in LD_LIBRARY_PATH construction logic
        src = (REPO_ROOT / "kits" / "training" / "job_w5_universal_bf16_imatrix.py").read_text(encoding="utf-8")
        self.assertIn('":".join([str(lib_dir), prev_ld])', src)

    def test_domain_bench_and_diagnose_url_scheme_redirect_and_remote_key_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_j = Path(td) / "distill.jsonl"
            with self.assertRaises(ValueError):
                domain_bench.collect_self_distillation_dataset(
                    endpoint_url="file:///etc/passwd",
                    model="m1",
                    out_jsonl=out_j,
                    domains=["code_edit"],
                )
            with self.assertRaises(ValueError):
                domain_bench.collect_self_distillation_dataset(
                    endpoint_url="http://example.com/v1",
                    model="m1",
                    out_jsonl=out_j,
                    api_key="secret",
                    domains=["code_edit"],
                )
            with self.assertRaises(ValueError):
                parse_prometheus_metrics("file:///etc/passwd")

            srv_redir = _make_flex_server(redirect_to="http://127.0.0.1:9/evil")
            th_r = threading.Thread(target=srv_redir.serve_forever, daemon=True)
            th_r.start()
            try:
                url_r = f"http://127.0.0.1:{srv_redir.server_address[1]}"
                with self.assertRaises(urllib.error.HTTPError) as cm1:
                    domain_bench.collect_self_distillation_dataset(
                        endpoint_url=url_r,
                        model="m1",
                        out_jsonl=out_j,
                        domains=["code_edit"],
                    )
                cm1.exception.close()
                with self.assertRaises(urllib.error.HTTPError) as cm2:
                    parse_prometheus_metrics(f"{url_r}/metrics")
                cm2.exception.close()
            finally:
                srv_redir.shutdown()
                srv_redir.server_close()

            srv_ok = _make_flex_server(prom_text="llamacpp:tokens_predicted_total 42\n")
            th_ok = threading.Thread(target=srv_ok.serve_forever, daemon=True)
            th_ok.start()
            try:
                url_ok = f"http://127.0.0.1:{srv_ok.server_address[1]}"
                snap = parse_prometheus_metrics(f"{url_ok}/metrics")
                self.assertEqual(snap.tokens_predicted_total, 42.0)
                res = domain_bench.collect_self_distillation_dataset(
                    endpoint_url=url_ok,
                    model="m1",
                    out_jsonl=out_j,
                    domains=["code_edit"],
                )
                self.assertGreater(res["written_records"], 0)
                self.assertTrue(out_j.is_file())
            finally:
                srv_ok.shutdown()
                srv_ok.server_close()

    def test_optimize_delegates_gguf_parsing_to_hardened_wsp_inspect(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mal = Path(td) / "malicious_nested.gguf"
            # Version 3, 1 tensor, 1 KV with extreme kv_count -> rejected by wsp_inspect bounds
            mal.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 1, 5_000_000))
            with self.assertRaises(ValueError):
                optimize.read_gguf_model_geometry(mal)

    def test_card_rejects_symlink_parent_and_hw_probe_patch_exporter_hardening(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            real_dir = td_p / "real_out"
            real_dir.mkdir()
            sym_dir = td_p / "sym_out"
            sym_dir.symlink_to(real_dir)
            sample_fit = {
                "schema_version": "1.0.0",
                "kv_dtype": "q8_0",
                "hardware": {"name": "RTX 3090", "topology": "discrete_cuda", "vram_usable_mib": 23000, "provenance": "MEAS/B"},
                "counts": {"FULL_GPU": 1, "OOM": 0},
                "recommendations": {"fastest_runnable": "M", "largest_runnable": "M"},
                "models": [{"model_name": "M", "placement_mode": "FULL_GPU", "pred_tg_tps": 100.0, "vram_used_mib": 12000.0}],
            }
            with self.assertRaises(ValueError):
                write_svg_card(sample_fit, sym_dir / "card.svg")
            self.assertEqual(list(real_dir.iterdir()), [])

            # Invalid CUDA arch specs must raise ValueError
            for bad_arch in ("sm_86; rm -rf /", "compute_80 && id", "bogus_arch", "sm_1"):
                with self.assertRaises(ValueError):
                    normalize_cuda_arch(bad_arch)

            # patch_exporter rejects flag injection in base_ref
            with self.assertRaises(ValueError):
                export_sanitized_patches(td_p, td_p / "out", base_ref="--output=/tmp/evil")

        # Expanded PII patterns scrubbed
        mac_p = "/Us" + "ers/alice/proj"
        win_p = "C:\\Us" + "ers\\bob\\repo"
        fake_mail = "dev" + "@corp.example"
        fake_uuid = "-".join(["deadbeef", "1234", "5678", "9abc", "def012345678"])
        cleaned = scrub_patch_text(f"+// {mac_p} {win_p} {fake_mail} {fake_uuid}\n")
        self.assertNotIn("alice", cleaned)
        self.assertNotIn("bob", cleaned)
        self.assertNotIn("corp.example", cleaned)
        self.assertNotIn("deadbeef", cleaned)

        # find_nvcc has no hardcoded local username ai-stack path
        hp_src = (REPO_ROOT / "rooflab" / "hw_probe.py").read_text(encoding="utf-8")
        self.assertNotIn(".cuda12", hp_src)
        with (
            mock.patch("rooflab.hw_probe.shutil.which", return_value=None),
            mock.patch.dict("os.environ", {"ROOFLAB_NVCC": "", "ORION_NVCC": "", "CUDA_HOME": "", "CUDA_PATH": ""}, clear=False),
            mock.patch("rooflab.hw_probe.Path.is_file", return_value=False),
        ):
            self.assertIsNone(find_nvcc())

    def test_notices_gemma_license_and_shell_json_escaping(self) -> None:
        notices = (REPO_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
        self.assertIn("The ggml authors", notices)
        self.assertIn("NVIDIA", notices)
        license_txt = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertTrue(license_txt.startswith("MIT License\n"))
        self.assertTrue(license_txt.rstrip().endswith("SOFTWARE."))
        self.assertIn("THIRD_PARTY_NOTICES.md", (REPO_ROOT / "README.md").read_text(encoding="utf-8"))
        self.assertIn("THIRD_PARTY_NOTICES.md", (REPO_ROOT / "patches" / "MANIFEST.md").read_text(encoding="utf-8"))
        self.assertIn("Gemma Terms of Use", (REPO_ROOT / "docs" / "DRAFTERS.md").read_text(encoding="utf-8"))

        # Verify shell scripts escape DRAFT_DIR safely with json.dumps even under quotes
        for sh_rel in (
            Path("kits/chandra2_rtx3090/serve_chandra2_maxstack.sh"),
            Path("kits/chandra2_rtx3090/chandra2-mmflash-dpace/vllm_launch_rtx3090.sh"),
        ):
            sh_txt = (REPO_ROOT / sh_rel).read_text(encoding="utf-8")
            self.assertIn("json.dumps", sh_txt)
        payload_s = json.dumps({"method": "dflash", "model": 'a"b; $(evil)', "num_speculative_tokens": 15})
        parsed = json.loads(payload_s)
        self.assertEqual(parsed["model"], 'a"b; $(evil)')


class TestScientificAndIntegrityFixesV43(unittest.TestCase):
    def test_run_engine_compare_live_http_levels_and_edge_cases(self) -> None:
        # Use 0 ms vs 45 ms so Windows 15.625 ms timer quantum never collapses fast/slow into one tick.
        srv_fast = _make_sse_server(token_delay_s=0.0)
        srv_slow = _make_sse_server(token_delay_s=0.045)
        t1 = threading.Thread(target=srv_fast.serve_forever, daemon=True)
        t2 = threading.Thread(target=srv_slow.serve_forever, daemon=True)
        t1.start()
        t2.start()
        try:
            u_fast = f"http://127.0.0.1:{srv_fast.server_address[1]}/v1"
            u_slow = f"http://127.0.0.1:{srv_slow.server_address[1]}/v1"
            with mock.patch("rooflab.engine_compare.TelemetrySampler") as m_ts:
                m_ts.return_value.__enter__.return_value.samples = []
                rep = run_engine_compare(
                    [
                        {"engine": "llamacpp", "url": u_fast, "rounds": 1, "warmup": 0, "max_tokens": 6, "outputs": ["ok"]},
                        {"engine": "vllm", "url": u_slow, "rounds": 1, "warmup": 0, "max_tokens": 6, "outputs": ["ok"]},
                    ],
                    baseline_engine="llamacpp",
                    runner_fn=None,
                )
            self.assertFalse(rep["void"])
            self.assertEqual(rep["winner"], "llamacpp")
            by_eng = {e["engine"]: e for e in rep["engines"]}
            self.assertGreater(by_eng["llamacpp"]["tps"], by_eng["vllm"]["tps"])
            self.assertGreater(by_eng["vllm"]["tps"], 0.0)
        finally:
            srv_fast.shutdown()
            srv_fast.server_close()
            srv_slow.shutdown()
            srv_slow.server_close()

        # Edge cases: preserve 0.0, slice telemetry returns [] on 0 matches, empty outputs fail, confound disqualifies
        self.assertEqual(_slice_telemetry_window([{"t_ms": 5000.0}], 0.0, 100.0), [])
        zero_rep = aggregate_engine_reports(
            [
                {"engine": "llamacpp", "tps": 100.0, "outputs": ["a"]},
                {"engine": "vllm", "tps": 0.0, "tg_tps": 999.0, "outputs": ["a"]},
            ]
        )
        vllm_row = [e for e in zero_rep["engines"] if e["engine"] == "vllm"][0]
        self.assertEqual(vllm_row["tps"], 0.0)
        self.assertFalse(vllm_row["eligible"])

        empty_out_rep = aggregate_engine_reports(
            [
                {"engine": "llamacpp", "tps": 100.0, "outputs": []},
                {"engine": "vllm", "tps": 200.0, "outputs": []},
            ]
        )
        v_empty = [e for e in empty_out_rep["engines"] if e["engine"] == "vllm"][0]
        self.assertFalse(v_empty["parity"]["passed"])
        self.assertTrue(empty_out_rep["void"])
        self.assertEqual(empty_out_rep["winner"], "llamacpp")
        self.assertFalse(v_empty["eligible"])

        # Confounded telemetry disqualifies confounded candidate
        conf_tel = [
            {"t_ms": float(i * 100), "temp_c": 55.0 + i * 5.0, "clk_sm_mhz": 1950.0 - i * 80.0, "power_w": 300.0}
            for i in range(8)
        ]
        conf_rep = aggregate_engine_reports(
            [
                {"engine": "llamacpp", "tps": 150.0, "iter_tps": [150.0, 150.0], "t_start_ms": 0.0, "t_end_ms": 300.0, "outputs": ["ok"]},
                {"engine": "vllm", "tps": 200.0, "iter_tps": [200.0, 200.0], "t_start_ms": 400.0, "t_end_ms": 700.0, "outputs": ["ok"]},
            ],
            telemetry_samples=conf_tel,
        )
        self.assertTrue(conf_rep["confound_warning"])
        self.assertEqual(conf_rep["verdict"], "VOID_CONFOUND")
        self.assertFalse([e for e in conf_rep["engines"] if e["engine"] == "vllm"][0]["eligible"])

    def test_parity_gate_inconclusive_sym_kl_neartie_flip_topk_and_tolerances(self) -> None:
        empty = evaluate_three_stage_parity()
        self.assertFalse(empty["passed"])
        self.assertEqual(empty["verdict"], "INCONCLUSIVE")

        # Reverse KL (on -> off) exceeding tol must fail even when forward KL is tight or vice versa
        sym_fail = compute_step0_logits_kl([6.0, 0.0], [1.0, 1.0], kl_tol=0.1)
        self.assertFalse(sym_fail["passed"])

        # Asymmetric spike where reverse KL > kl_tol while forward KL <= kl_tol
        asym = compute_step0_logits_kl([10.0, 0.0], [1.0, 1.0], kl_tol=1.0)
        if asym["kl_off_to_on"] <= 1.0 < asym["kl_on_to_off"]:
            self.assertFalse(asym["passed"])

        # Intra-top-k permutation must NOT be flagged as router flip
        nt_perm = detect_moe_router_nearties(
            [{"layer": 2, "top_k": 2, "logits_off": [3.0, 2.0, 0.0], "selected_off": [0, 1], "selected_on": [1, 0]}]
        )
        self.assertEqual(nt_perm["router_flip_count"], 0)

        # Near-tie with ZERO flips cannot excuse token mismatch
        rep_noflip = evaluate_three_stage_parity(
            router_events=[{"layer": 8, "top_k": 2, "logits_off": [3.0, 1.000001, 1.000000, -1.0], "logits_on": [3.0, 1.000002, 1.000000, -1.0]}],
            token_exact_match=False,
            ppl_off=7.0,
            ppl_on=7.0,
        )
        self.assertFalse(rep_noflip["passed"])
        self.assertEqual(rep_noflip["verdict"], "FAIL_TOKEN_MISMATCH")

        for bad_kw in ({"kl_tol": -1e-3}, {"ppl_tol": float("nan")}, {"router_tie_eps": float("inf")}, {"nmse_margin_factor": 0.5}):
            with self.assertRaises(ValueError):
                evaluate_three_stage_parity(**bad_kw)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            compute_op_nmse([1.0], [1.0], abs_floor_nmse=-1.0)

    def test_contract_smoke_budget_coverage_and_openai_logprobs_checks(self) -> None:
        # Empty OpenAI choices[0].logprobs.content must fail when probs required
        srv_empty = _make_contract_edge_server(logprobs_payload={"content": []})
        srv_good = _make_contract_edge_server(
            logprobs_payload={"content": [{"token": " 43", "logprob": -0.05, "top_logprobs": [{"token": " 43", "logprob": -0.05}]}]}
        )
        te = threading.Thread(target=srv_empty.serve_forever, daemon=True)
        tg = threading.Thread(target=srv_good.serve_forever, daemon=True)
        te.start()
        tg.start()
        try:
            rep_bad = run_contract_smoke(
                url=f"http://127.0.0.1:{srv_empty.server_address[1]}/v1",
                require_probs_field=True,
                cases=build_contract_cases(full_matrix=False)[:3],
            )
            self.assertFalse(rep_bad["all_passed"])

            # Subset cases miss full_parameter_coverage -> all_passed must be False
            rep_partial = run_contract_smoke(
                url=f"http://127.0.0.1:{srv_good.server_address[1]}/v1",
                require_probs_field=True,
                cases=build_contract_cases(full_matrix=False)[:2],
            )
            self.assertFalse(rep_partial["full_parameter_coverage"])
            self.assertFalse(rep_partial["all_passed"])

            # Exceeded time budget must set all_passed False
            rep_slow = run_contract_smoke(
                url=f"http://127.0.0.1:{srv_good.server_address[1]}/v1",
                require_probs_field=True,
                max_total_s=0.0,
            )
            self.assertFalse(rep_slow["within_time_budget"])
            self.assertFalse(rep_slow["all_passed"])
        finally:
            srv_empty.shutdown()
            srv_empty.server_close()
            srv_good.shutdown()
            srv_good.server_close()

    def test_falsification_dynamic_thresholds_layerskip_and_calibration_bounds(self) -> None:
        reg = load_falsification_registry()
        e0 = [e for e in reg["entries"] if e["id"] == "FALS-ENTROPY-GGUF-Q4Q5"][0]
        self.assertIn("UD-Q4_K_XL", e0["measured_evidence"])
        self.assertNotIn("Q4_K_M", e0["measured_evidence"])

        with tempfile.TemporaryDirectory() as td:
            custom_reg = Path(td) / "reg.json"
            custom_reg.write_text(
                json.dumps(
                    {
                        "schema_version": "1.0.0",
                        "entries": [
                            {
                                "id": "FALS-ENTROPY-GGUF-Q4Q5",
                                "category": "weight_compression",
                                "trigger_rules": {"max_realistic_saving_pct": 5.0},
                                "title": "custom threshold",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            r_ok = check_known_falsifications(realistic_entropy_saving_pct=6.0, registry_path=custom_reg)
            self.assertEqual(r_ok["verdict"], "CLEAR")
            r_hit = check_known_falsifications(realistic_entropy_saving_pct=4.5, registry_path=custom_reg)
            self.assertEqual(r_hit["verdict"], "DISPROVEN_WARNING")

        r_ls = check_known_falsifications(speedup=0.85)
        self.assertTrue(any(m["id"] == "FALS-DENSE-LAYERSKIP-SPEC" for m in r_ls["matches"]))

        with self.assertRaises(ValueError):
            summarize_calibration_ledger([{"predicted_us": 100.0, "measured_us": 0.0}])
        with self.assertRaises(ValueError):
            summarize_calibration_ledger([{"predicted_us": math.nan, "measured_us": 100.0}])

    def test_correlate_telemetry_no_halfsplit_swap_split_finite_and_windows(self) -> None:
        samples = [
            {
                "t_ms": 0.0,
                "temp_c": 60.0,
                "clk_sm_mhz": 1800.0,
                "power_w": float("nan"),
                "process_vm_swap_kb": 0,
                "host_swap_used_kb": 4096,
                "host_swap_delta_kb": 0,
            },
            {
                "t_ms": 100.0,
                "temp_c": 62.0,
                "clk_sm_mhz": 1800.0,
                "power_w": 220.0,
                "process_vm_swap_kb": 0,
                "host_swap_used_kb": 4096,
                "host_swap_delta_kb": 0,
            },
        ]
        # No arm_labels -> gain must be None (no silent half-split fabrication)
        c_no_arm = correlate_telemetry([100.0, 102.0, 80.0, 81.0], samples)
        self.assertIsNone(c_no_arm["raw_gain_pct"])
        self.assertIsNone(c_no_arm["clock_adjusted_gain_pct"])
        self.assertEqual(c_no_arm["sensor_summary"]["power_max_w"], 220.0)
        self.assertEqual(c_no_arm["sensor_summary"]["max_process_vm_swap_kb"], 0)
        self.assertEqual(c_no_arm["sensor_summary"]["max_host_swap_used_kb"], 4096)
        self.assertEqual(c_no_arm["sensor_summary"]["max_host_swap_delta_kb"], 0)
        # Pre-existing host swap with 0 process swap and 0 delta must NOT trigger swap alarm
        self.assertFalse(any(r["code"] == "VMSWAP_NONZERO_CONTAMINATION" for r in c_no_arm["recommendations"]))

        # analyze_paired_ab forwards explicit per-iteration windows to correlate_telemetry
        seen_items: list[list[dict[str, object]]] = []

        def _spy_corr(seq, *args, **kwargs):
            seen_items.append(list(seq))
            return {"confound_warning": False}

        with mock.patch("rooflab.live_monitor.correlate_telemetry", side_effect=_spy_corr):
            analyze_paired_ab(
                [100.0, 100.0],
                [80.0, 80.0],
                higher_is_better=False,
                pair_orders=["AB", "BA"],
                telemetry_samples=samples,
                iter_windows_ms=[(0.0, 20.0), (20.0, 35.0), (35.0, 50.0), (50.0, 75.0)],
            )
        self.assertEqual(len(seen_items), 1)
        self.assertEqual(seen_items[0][0]["t_start_ms"], 0.0)
        self.assertEqual(seen_items[0][3]["t_end_ms"], 75.0)

        # Separate swap reader helper checks process vs host swap in synthetic /proc
        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td)
            (pdir / "1234").mkdir()
            (pdir / "1234" / "status").write_text("VmRSS:\t1024 kB\nVmSwap:\t64 kB\n", encoding="utf-8")
            (pdir / "meminfo").write_text("SwapTotal:\t8192 kB\nSwapFree:\t4096 kB\n", encoding="utf-8")
            with TelemetrySampler(target_pid=1234, proc_root=pdir, sample_fn=lambda: {"available": True, "temp_c": 50.0}) as _:
                pass
            # Direct breakdown verify via private helper
            from rooflab.live_monitor import _read_swap_breakdown

            sb = _read_swap_breakdown(1234, proc_root=pdir, baseline_sys_swap_kb=4000)
            self.assertEqual(sb["process_vm_swap_kb"], 64)
            self.assertEqual(sb["host_swap_used_kb"], 4096)
            self.assertEqual(sb["host_swap_delta_kb"], 96)

    def test_sass_ffma_regex_excludes_fadd_fmul_and_evolve_rejects_empty(self) -> None:
        sass = """
\tcode for sm_86
\t\tFunction : _Z4testv
\t/*0000*/ FFMA R4, R2, R3, R4 ;
\t/*0010*/ FADD R4, R4, R5 ;
\t/*0020*/ FMUL R4, R4, R6 ;
\t/*0030*/ EXIT ;
"""
        parsed = cuda_microbench.parse_cuobjdump_sass(sass)["_Z4testv"]
        self.assertEqual(parsed["ffma_ops"], 1)
        self.assertEqual(parsed["fma_ops"], 1)
        self.assertEqual(parsed["unfused_add_ops"], 1)
        self.assertEqual(parsed["unfused_mul_ops"], 1)
        self.assertEqual(parsed["compute_ops"], 3)

        self.assertFalse(evolve.check_differential_equivalence([], [])["passed"])
        self.assertFalse(evolve.check_differential_equivalence(None, None)["passed"])
        self.assertFalse(evolve.check_differential_equivalence(None, None, cand_int=[], ref_int=[])["passed"])

    def test_doctor_p2_bw_loss_nvidia_params_rebar_fallback_and_multi_gpu_p2p(self) -> None:
        base_host = {
            "system": "linux",
            "cpu_model": "Mock EPYC CPU",
            "physical_cores": 16,
            "ram_total_mib": 131072,
            "ram_available_mib": 115000,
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
                    "vram_used_mib": 120,
                    "vram_stream_gbps": 883.2,
                    "pcie_gen": 3,
                    "pcie_gen_max": 4,
                    "pcie_width": 4,
                    "pcie_width_max": 16,
                    "display_active": False,
                    "pstate": 2,
                    "pstate_label": "P2",
                    "mem_clock_mhz": 9501.0,
                    "max_mem_clock_mhz": 9751.0,
                    "memory_temp_c": 72.0,
                    "bar1_total_mib": 24576.0,
                    "rebar_enabled": True,
                }
            ],
        }
        rep_p2 = run_doctor(host_info=base_host)
        cmap_p2 = {c["id"]: c for c in rep_p2["checks"]}
        p2_chk = cmap_p2["nvidia_gpu0_p2_clamp"]
        self.assertEqual(p2_chk["status"], "WARN")
        self.assertIn("-2.6%", p2_chk["measured"])
        self.assertIn("-23 GB/s", p2_chk["measured"])
        self.assertIn("user-space", p2_chk["detail"].lower())
        self.assertNotIn("nvidia_multi_gpu_p2p", cmap_p2)

        # Fallback estimate when vram_stream_gbps is omitted still quantifies GB/s loss
        host_no_bw = json.loads(json.dumps(base_host))
        del host_no_bw["gpus"][0]["vram_stream_gbps"]
        rep_p2_ref = run_doctor(host_info=host_no_bw)
        p2_ref = {c["id"]: c for c in rep_p2_ref["checks"]}["nvidia_gpu0_p2_clamp"]
        self.assertIn("GB/s", p2_ref["measured"])

        # Mock /proc/driver/nvidia/params (RmProfilingAdminOnly=1 vs 0) keeps overall PASS
        healthy_gpu = dict(base_host["gpus"][0], pstate=0, pstate_label="P0", mem_clock_mhz=9751.0, pcie_gen=4, pcie_width=16)
        healthy_host = dict(base_host, gpus=[healthy_gpu])
        with tempfile.TemporaryDirectory() as td:
            p_restricted = Path(td) / "params_restricted"
            p_restricted.write_text("ModifyDeviceFiles: 1\nRmProfilingAdminOnly: 1\n", encoding="utf-8")
            rep_admin1 = run_doctor(host_info=healthy_host, nvidia_params_path=p_restricted)
            self.assertEqual(rep_admin1["overall_status"], "PASS")
            self.assertEqual(rep_admin1["summary"]["warn"], 0)
            self.assertEqual(rep_admin1["recommendations"], [])
            prof1 = {c["id"]: c for c in rep_admin1["checks"]}["nvidia_profiling_counters"]
            self.assertIn(prof1["status"], VALID_CHECK_STATUSES)
            self.assertEqual(prof1["status"], "PASS")
            self.assertEqual(prof1["fix_cmd"], "options nvidia NVreg_RestrictProfilingToAdminUsers=0")
            ascii1 = render_doctor_ascii(rep_admin1)
            self.assertIn("Tip: options nvidia NVreg_RestrictProfilingToAdminUsers=0", ascii1)

            # proc_root layout also works
            proc_sub = Path(td) / "driver" / "nvidia"
            proc_sub.mkdir(parents=True)
            (proc_sub / "params").write_text("RmProfilingAdminOnly: 0\n", encoding="utf-8")
            rep_admin0 = run_doctor(host_info=healthy_host, proc_root=td)
            prof0 = {c["id"]: c for c in rep_admin0["checks"]}["nvidia_profiling_counters"]
            self.assertEqual(prof0["status"], "PASS")
            self.assertEqual(prof0["fix_cmd"], "")
            self.assertIn("unlocked", prof0["measured"])

        # nvidia-smi BAR1 fallback when bar1_total_mib is missing + multi-GPU topo -p2p r
        seen_cmds: list[list[str]] = []

        def _fake_smi(cmd, **_kwargs):
            seen_cmds.append(list(cmd))
            if "--query-gpu=index" in " ".join(cmd):
                return (
                    0,
                    "0, P0, 9751, 9751, 4, 4, 16, 16, Disabled\n"
                    "1, P0, 9751, 9751, 4, 4, 16, 16, Disabled\n",
                )
            if cmd == ["nvidia-smi", "-q", "-d", "MEMORY"]:
                return (
                    0,
                    "GPU 00000000:01:00.0\n"
                    "    BAR1 Memory Usage\n"
                    "        Total                             : 256 MiB\n"
                    "GPU 00000000:41:00.0\n"
                    "    BAR1 Memory Usage\n"
                    "        Total                             : 24576 MiB\n",
                )
            if cmd == ["nvidia-smi", "topo", "-p2p", "r"]:
                return (
                    0,
                    "        GPU0    GPU1\n"
                    "GPU0     X      CNS\n"
                    "GPU1    CNS      X\n"
                    "Legend:\n"
                    "  X    = Self\n",
                )
            return (1, "")

        g0_nobar = {
            "vendor": "NVIDIA",
            "name": "NVIDIA GeForce RTX 3090",
            "cc_major": 8,
            "cc_minor": 6,
            "vram_total_mib": 24576,
            "vram_used_mib": 100,
            "memory_temp_c": 70.0,
        }
        g1_nobar = dict(g0_nobar)
        dual_host = dict(healthy_host, gpus=[g0_nobar, g1_nobar])
        rep_dual = run_doctor(host_info=dual_host, cmd_runner=_fake_smi)
        cmap_dual = {c["id"]: c for c in rep_dual["checks"]}
        self.assertEqual(cmap_dual["nvidia_gpu0_rebar_bar1"]["status"], "WARN")
        self.assertIn("256 MiB", cmap_dual["nvidia_gpu0_rebar_bar1"]["measured"])
        self.assertEqual(cmap_dual["nvidia_gpu1_rebar_bar1"]["status"], "PASS")
        self.assertEqual(cmap_dual["nvidia_multi_gpu_p2p"]["status"], "WARN")
        self.assertIn("0/2 directional pairs OK", cmap_dual["nvidia_multi_gpu_p2p"]["measured"])
        self.assertIn("CNS:2", cmap_dual["nvidia_multi_gpu_p2p"]["measured"])

        # OK P2P matrix -> PASS
        def _fake_smi_ok(cmd, **_kwargs):
            if cmd == ["nvidia-smi", "topo", "-p2p", "r"]:
                return (0, "        GPU0    GPU1\nGPU0     X      OK\nGPU1    OK       X\n")
            return _fake_smi(cmd)

        rep_dual_ok = run_doctor(host_info=dual_host, cmd_runner=_fake_smi_ok)
        cmap_dual_ok = {c["id"]: c for c in rep_dual_ok["checks"]}
        self.assertEqual(cmap_dual_ok["nvidia_multi_gpu_p2p"]["status"], "PASS")
        self.assertEqual(cmap_dual_ok["nvidia_gpu0_rebar_bar1"]["status"], "WARN")

    def test_layer_probe_atlas_v3_sanitized_schema_and_values(self) -> None:
        atlas_path = REPO_ROOT / "profiles" / "layer_probe_atlas_v3.json"
        self.assertTrue(atlas_path.is_file())
        raw = atlas_path.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", raw)
        self.assertNotIn("\u2013", raw)
        self.assertNotIn("/" + "root/", raw)
        self.assertNotIn("/" + "home/", raw)
        self.assertNotIn("/" + "tmp/", raw)
        data = json.loads(raw, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        self.assertIn("gpu", data)
        self.assertEqual(
            data["gpu"]["architectures"],
            ["sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_103", "sm_120"],
        )
        self.assertEqual(data["plugin_slots"]["sm_80"]["status"], "INGESTED")
        self.assertEqual(data["plugin_slots"]["sm_103"]["status"], "INGESTED")
        self.assertEqual(data["plugin_slots"]["sm_120"]["status"], "INGESTED")
        for arch, exp_name, exp_sms, exp_l2_cliff, req_ptxas in (
            ("sm_75", "Tesla T4", 40, 4.496, True),
            ("sm_80", "NVIDIA A100-SXM4-80GB", 108, 39.572, True),
            ("sm_86", "NVIDIA GeForce RTX 3090", 82, 9.754, True),
            ("sm_89", "NVIDIA L4", 58, 56.488, True),
            ("sm_90", "NVIDIA H100 80GB HBM3", 132, 49.158, False),
            ("sm_103", "NVIDIA B300 SXM6 PC", 148, 4.509, True),
            ("sm_120", "NVIDIA RTX PRO 6000 Blackwell Server Edition", 188, 193.585, True),
        ):
            self.assertIn(arch, data["profiles"])
            prof = data["profiles"][arch]
            pv = prof["probe_vector"]
            self.assertEqual(pv["gpu_name"], exp_name)
            self.assertEqual(pv["sm_count"], exp_sms)
            self.assertAlmostEqual(pv["L2_cliff_mb"], exp_l2_cliff, places=3)
            if req_ptxas:
                self.assertTrue(prof["ptxas_zero_spills"])
            else:
                self.assertTrue(all(row.get("local_bytes", 0) == 0 for row in prof["occupancy_matrix"]))
            self.assertFalse(prof["binary"].startswith("/"))

    def test_ingest_layer_probe_atlas_plugin_hooks_and_cli(self) -> None:
        from contextlib import redirect_stdout
        from rooflab import cli

        atlas_path = REPO_ROOT / "profiles" / "layer_probe_atlas_v3.json"
        existing = json.loads(atlas_path.read_text(encoding="utf-8"))

        # Reject sensitive paths inside telemetry text & strip binary directory paths cleanly.
        leak_rep = {
            "ok": True,
            "arch": "sm_80",
            "binary": "/" + "root/.cache/orion/orion_layer_probe_sm_80",
            "probe_vector": {"gpu_name": "NVIDIA A100", "cc_major": 8, "cc_minor": 0, "sm_count": 108},
            "telemetry_recommendations": [{"code": "WARN", "action": "See " + "/" + "home/alice/secret.log"}],
        }
        with self.assertRaises(ValueError):
            cuda_microbench.sanitize_layer_probe_report(leak_rep)

        nan_rep = {
            "ok": True,
            "arch": "sm_80",
            "binary": "/" + "root/.cache/orion_layer_probe_sm_80",
            "probe_vector": {
                "gpu_name": "NVIDIA A100",
                "cc_major": 8,
                "cc_minor": 0,
                "sm_count": 108,
                "L2_cliff_mb": float("nan"),
            },
        }
        with self.assertRaises(ValueError):
            cuda_microbench.sanitize_layer_probe_report(nan_rep)

        def _make_sample(arch: str, name: str, cc_maj: int, cc_min: int, sms: int, bw: float) -> dict[str, object]:
            return {
                "schema_version": "1.0.0",
                "ok": True,
                "arch": arch,
                "binary": f"/" + f"root/.cache/rooflab/orion_layer_probe_{arch}_deadbeef",
                "probe_vector": {
                    "gpu_name": f"{name} \u2014 Test",
                    "cc_major": cc_maj,
                    "cc_minor": cc_min,
                    "sm_count": sms,
                    "alpha_fma_vs_add_shfl": 1.45,
                    "max_co_resident_blocks": sms * 16,
                    "L1_bw_gbps": 1400.0,
                    "L1_cliff_mb": 0.125,
                    "L2_bw_gbps": 5000.0,
                    "L2_cliff_mb": 38.5,
                    "vram_stream_gbps": bw,
                    "vram_stream_ldg_gbps": bw - 10.0,
                    "vram_stream_ldcs_gbps": bw - 5.0,
                    "cuda_graph_us_per_node": 0.85,
                    "cuda_graph_launch_overhead_us": 1.9,
                    "atomic_grid_barrier_us": 1.1,
                    "threadfence_us": 0.2,
                    "pcie_d2h_gbps": 25.0,
                    "pcie_h2d_gbps": 24.5,
                    "pcie_logits_1mb_d2h_us": 45.0,
                    "measured_sm_ghz": 1.41,
                    "l2_hw_mb": 40.0,
                    "barrier_max_blocks_per_sm": 16,
                },
                "cache_paths": {"ldcs_streaming": {"ws_2mb_gbps": 6000.0}},
                "telemetry_summary": {
                    "pcie_link_width": 16,
                    "pcie_link_width_max": 16,
                    "power_max_w": 180.0,
                    "clk_mem_min_mhz": 1215.0,
                    "clk_mem_max_mhz": 1215.0,
                    "throttled_sample_count": 0,
                    "max_process_vm_swap_kb": 0,
                },
            }

        sm80 = _make_sample("sm_80", "NVIDIA A100-SXM4-40GB", 8, 0, 108, 1555.0)
        sm120 = _make_sample("sm_120", "NVIDIA GeForce RTX 5090", 12, 0, 170, 1790.0)
        with tempfile.TemporaryDirectory() as td:
            p80 = Path(td) / "sm80.json"
            p120 = Path(td) / "sm120.json"
            out_p = Path(td) / "atlas_out.json"
            p80.write_text(json.dumps(sm80), encoding="utf-8")
            p120.write_text(json.dumps(sm120), encoding="utf-8")

            stdout_buf = io.StringIO()
            with redirect_stdout(stdout_buf):
                rc = cli.main(
                    [
                        "cuda-bench",
                        "atlas-ingest",
                        "--atlas",
                        str(atlas_path),
                        "--in",
                        str(p80),
                        "--in",
                        str(p120),
                        "--out",
                        str(out_p),
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0)
            merged = json.loads(out_p.read_text(encoding="utf-8"))
            self.assertEqual(
                merged["gpu"]["architectures"],
                ["sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_103", "sm_120"],
            )
            self.assertEqual(merged["plugin_slots"]["sm_80"]["status"], "INGESTED")
            self.assertEqual(merged["plugin_slots"]["sm_103"]["status"], "INGESTED")
            self.assertEqual(merged["plugin_slots"]["sm_120"]["status"], "INGESTED")
            self.assertEqual(merged["profiles"]["sm_80"]["binary"], "orion_layer_probe_sm_80_deadbeef")
            self.assertEqual(merged["profiles"]["sm_120"]["probe_vector"]["gpu_name"], "NVIDIA GeForce RTX 5090 - Test")
            self.assertNotIn("\u2014", json.dumps(merged))

    def test_rtx_trilogy_atlas_v3_and_fit_profiles(self) -> None:
        from rooflab.model_fit import FIT_HARDWARE_PROFILES, resolve_fit_hardware

        trilogy_path = REPO_ROOT / "profiles" / "rtx_trilogy_atlas_v3.json"
        self.assertTrue(trilogy_path.is_file())
        raw = trilogy_path.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", raw)
        self.assertNotIn("\u2013", raw)
        self.assertNotIn("/" + "root/", raw)
        self.assertNotIn("/" + "home/", raw)
        data = json.loads(raw, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        self.assertEqual(data["gpu"]["architectures"], ["sm_86", "sm_89", "sm_120"])
        for arch, exp_name, exp_sms, exp_bw in (
            ("sm_86", "NVIDIA GeForce RTX 3090", 82, 862.32),
            ("sm_89", "NVIDIA GeForce RTX 4090", 128, 946.05),
            ("sm_120", "NVIDIA GeForce RTX 5090", 170, 1671.2),
        ):
            pv = data["profiles"][arch]["probe_vector"]
            self.assertEqual(pv["gpu_name"], exp_name)
            self.assertEqual(pv["sm_count"], exp_sms)
            self.assertAlmostEqual(pv["vram_stream_gbps"], exp_bw, places=2)
            self.assertTrue(data["profiles"][arch]["ptxas_zero_spills"])
            self.assertFalse(data["profiles"][arch]["binary"].startswith("/"))

        for key, exp_bw, exp_sms in (("rtx4090", 946.37, 128), ("rtx5090", 1671.20, 170)):
            self.assertIn(key, FIT_HARDWARE_PROFILES)
            env = resolve_fit_hardware(key)
            self.assertAlmostEqual(env.silicon.bw_gpu_gbps, exp_bw, places=2)
            self.assertEqual(env.silicon.gpu_sm_count, exp_sms)

        chk = json.loads((REPO_ROOT / "data" / "bf16_fp8_nvfp4_rtx5090_check.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(chk["nvfp4_scaled_mm_4096x17408x5120_tflops"], 1380.9, places=1)
        self.assertAlmostEqual(chk["nvfp4_total_size_gb"], 21.921, places=3)
        bench5090 = json.loads((REPO_ROOT / "data" / "rtx5090_trilogy_bench.json").read_text(encoding="utf-8"))
        self.assertEqual(bench5090["test_backend_ops_sm120"]["passed"], 11872)
        self.assertEqual(bench5090["test_backend_ops_sm120"]["total"], 11874)
        self.assertEqual(bench5090["ptxas_sm120_audit"]["fattn.cu"]["nonzero_spills"], 0)
        self.assertEqual(bench5090["ptxas_sm120_audit"]["rope.cu"]["nonzero_spills"], 0)
        oz4090 = json.loads((REPO_ROOT / "data" / "ozaki_fp64_sm_89_rtx4090_sweep.json").read_text(encoding="utf-8"))
        oz5090 = json.loads((REPO_ROOT / "data" / "ozaki_fp64_sm_120_rtx5090_sweep.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(oz4090["points"][-3]["speedup_vs_native"], 5.7159, places=3)
        self.assertAlmostEqual(oz5090["points"][-3]["speedup_vs_native"], 6.4232, places=3)

    def test_hbm_datacenter_atlas_v3_and_h200_ozaki(self) -> None:
        hbm_path = REPO_ROOT / "profiles" / "hbm_datacenter_atlas_v3.json"
        self.assertTrue(hbm_path.is_file())
        raw = hbm_path.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", raw)
        self.assertNotIn("\u2013", raw)
        self.assertNotIn("/" + "root/", raw)
        self.assertNotIn("/" + "home/", raw)
        data = json.loads(raw, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        self.assertEqual(data["gpu"]["architectures"], ["sm_80", "sm_90", "sm_103"])
        pv_h200 = data["profiles"]["sm_90"]["probe_vector"]
        self.assertEqual(pv_h200["gpu_name"], "NVIDIA H200")
        self.assertEqual(pv_h200["sm_count"], 132)
        self.assertAlmostEqual(pv_h200["vram_stream_gbps"], 3998.56, places=2)
        self.assertAlmostEqual(pv_h200["L2_cliff_mb"], 53.483, places=3)
        self.assertTrue(data["profiles"]["sm_90"]["ptxas_zero_spills"])
        self.assertFalse(data["profiles"]["sm_90"]["binary"].startswith("/"))

        oz_h200_raw = (REPO_ROOT / "data" / "ozaki_fp64_sm_90_h200_sxm.json").read_text(encoding="utf-8")
        self.assertNotIn("/" + "root/", oz_h200_raw)
        oz_h200 = json.loads(oz_h200_raw)
        speedups = [pt["speedup_vs_native"] for pt in oz_h200["points"]]
        self.assertAlmostEqual(min(speedups), 0.0439, places=3)
        self.assertAlmostEqual(max(speedups), 0.1462, places=3)
        self.assertTrue(all(pt["hpc_fp64_verdict"] == "NO-GO" for pt in oz_h200["points"]))

    def test_blackwell_workstation_atlas_qwen27b_564_and_sass_anatomy(self) -> None:
        bw_path = REPO_ROOT / "profiles" / "blackwell_workstation_atlas_v3.json"
        self.assertTrue(bw_path.is_file())
        bw_raw = bw_path.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", bw_raw)
        self.assertNotIn("\u2013", bw_raw)
        self.assertNotIn("/" + "home/", bw_raw)
        self.assertNotIn("/" + "root/", bw_raw)
        bw = json.loads(bw_raw, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        self.assertEqual(bw["gpu"]["architectures"], ["sm_86", "sm_89", "sm_120"])
        pv_ws = bw["profiles"]["sm_120"]["probe_vector"]
        self.assertEqual(pv_ws["gpu_name"], "NVIDIA RTX PRO 6000 Blackwell Workstation Edition")
        self.assertEqual(pv_ws["sm_count"], 188)
        self.assertAlmostEqual(pv_ws["vram_stream_gbps"], 1610.11, places=2)
        self.assertAlmostEqual(pv_ws["L2_cliff_mb"], 192.878, places=3)
        self.assertTrue(bw["profiles"]["sm_120"]["ptxas_zero_spills"])

        oz_ws = json.loads((REPO_ROOT / "data" / "ozaki_fp64_sm_120_rtx_pro_6000_ws.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(oz_ws["speedup_vs_native"], 3.7432, places=3)
        self.assertEqual(oz_ws["hpc_fp64_verdict"], "GO_HPC_FP64_EMULATION")
        self.assertEqual(oz_ws["llm_decode_verdict"], "NO-GO (HARD_PHYSICS)")

        q27 = json.loads((REPO_ROOT / "data" / "qwen38_27b_564_parity.json").read_text(encoding="utf-8"))
        self.assertEqual(q27["n_prompts_total"], 564)
        self.assertEqual(q27["overall_stock_correct"], 402)
        self.assertEqual(q27["overall_orion_correct"], 402)
        self.assertAlmostEqual(q27["overall_exact_verdict_match_pct"], 98.94, places=2)
        self.assertEqual(q27["benchmarks"]["mmlu"]["exact_text_match"], "200/200")
        self.assertEqual(q27["stock_arm"]["nan_count"], 0)
        self.assertEqual(q27["orion_arm"]["nan_count"], 0)

        sass = json.loads((REPO_ROOT / "data" / "w5_top_kernels_sass_anatomy.json").read_text(encoding="utf-8"))
        self.assertEqual(sass["audit_methodology"]["binary_cross_check"]["total_kernels_audited_across_8_families"], 568)
        self.assertEqual(sass["audit_methodology"]["binary_cross_check"]["total_spilling_kernels_across_8_families"], 2)

        # Verify Wave 5 pre-ingested reports & rollback runbook exist cleanly
        runbook = (REPO_ROOT / "docs" / "ROLLBACK_AND_RELEASE_RUNBOOK.md").read_text(encoding="utf-8")
        self.assertNotIn("\u2014", runbook)
        self.assertNotIn("\u2013", runbook)
        self.assertNotIn("Run" + "Pod", runbook)
        for sw in (
            "ORION_DISABLE_G4_W5",
            "ORION_DISABLE_INKLING_W5",
            "ORION_DISABLE_QWEN_W5_P18",
            "ORION_DISABLE_SOA128_VERIFY_W5",
            "ORION_DISABLE_W5_P20",
            "ORION_DISABLE_GDN_W6",
            "ORION_DISABLE_SOA32_W6",
            "ORION_DISABLE_INKLING_W6",
            "ORION_DISABLE_G4_PLE_W6",
            "ORION_DISABLE_W6_LABD",
            "ORION_DISABLE_MTP_DRAFT_VOCAB",
            "ORION_DISABLE_Q8_MQ_FATTN",
            "ORION_DISABLE_W6_GPU_SAMPLER",
        ):
            self.assertIn(sw, runbook)
        for fname in (
            "16_wave5_g4_26b_sm120_fix_report.json",
            "17_wave5_inkling_w5_superfusion_report.json",
            "wave5_15b19b_live_sanity.json",
            "w5_local_spec_dflash_q40_ab.json",
        ):
            fp = REPO_ROOT / "data" / fname
            self.assertTrue(fp.is_file(), msg=f"missing {fname}")
            raw_j = fp.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", raw_j)
            self.assertNotIn("\u2013", raw_j)
            self.assertNotIn("/" + "home/", raw_j)
            json.loads(raw_j, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))

    def test_doctor_p2_clamp_sub_tdp_power_and_nvml_ctypes_guidance(self) -> None:
        import ctypes
        from rooflab.roofline_probe import probe_nvml_device_telemetry

        class _MockNvmlClockPower:
            def __init__(self) -> None:
                self.shutdown_called = False

            def nvmlInit_v2(self) -> int:
                return 0

            def nvmlDeviceGetHandleByIndex_v2(self, _idx: Any, handle_ptr: Any) -> int:
                ctypes.cast(handle_ptr, ctypes.POINTER(ctypes.c_void_p))[0] = ctypes.c_void_p(0x5678)
                return 0

            def nvmlDeviceGetPerformanceState(self, _h: Any, pstate_ptr: Any) -> int:
                ctypes.cast(pstate_ptr, ctypes.POINTER(ctypes.c_int))[0] = 2
                return 0

            def nvmlDeviceGetClockInfo(self, _h: Any, clock_type: Any, val_ptr: Any) -> int:
                ctypes.cast(val_ptr, ctypes.POINTER(ctypes.c_uint))[0] = 9501 if int(clock_type.value) == 2 else 0
                return 0

            def nvmlDeviceGetMaxClockInfo(self, _h: Any, clock_type: Any, val_ptr: Any) -> int:
                ctypes.cast(val_ptr, ctypes.POINTER(ctypes.c_uint))[0] = 9751 if int(clock_type.value) == 2 else 0
                return 0

            def nvmlDeviceGetPowerManagementLimit(self, _h: Any, val_ptr: Any) -> int:
                ctypes.cast(val_ptr, ctypes.POINTER(ctypes.c_uint))[0] = 300000
                return 0

            def nvmlDeviceGetPowerManagementDefaultLimit(self, _h: Any, val_ptr: Any) -> int:
                ctypes.cast(val_ptr, ctypes.POINTER(ctypes.c_uint))[0] = 350000
                return 0

            def nvmlDeviceGetPowerManagementLimitConstraints(self, _h: Any, min_ptr: Any, max_ptr: Any) -> int:
                ctypes.cast(min_ptr, ctypes.POINTER(ctypes.c_uint))[0] = 100000
                ctypes.cast(max_ptr, ctypes.POINTER(ctypes.c_uint))[0] = 400000
                return 0

            def nvmlShutdown(self) -> int:
                self.shutdown_called = True
                return 0

        mock_nvml = _MockNvmlClockPower()
        tel = probe_nvml_device_telemetry(0, lib_loader=lambda _n: mock_nvml)
        self.assertTrue(tel["available"])
        self.assertEqual(tel["mem_clock_mhz"], 9501.0)
        self.assertEqual(tel["max_mem_clock_mhz"], 9751.0)
        self.assertEqual(tel["power_limit_w"], 300.0)
        self.assertEqual(tel["default_power_limit_w"], 350.0)
        self.assertEqual(tel["max_power_limit_w"], 400.0)
        self.assertTrue(mock_nvml.shutdown_called)

        # Sub-TDP (300 W < 350 W) + P2 clamp even when pstate is None via mem_clock_mhz < max_mem_clock_mhz
        clamped_host = {
            "system": "linux",
            "cpu_model": "Mock Host",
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
                    "vram_used_mib": 200,
                    "pcie_gen": 4,
                    "pcie_gen_max": 4,
                    "pcie_width": 16,
                    "pcie_width_max": 16,
                    "pstate": None,
                    "mem_clock_mhz": 9501.0,
                    "max_mem_clock_mhz": 9751.0,
                    "power_limit_w": 300.0,
                    "default_power_limit_w": 350.0,
                    "memory_temp_c": 70.0,
                    "bar1_total_mib": 24576.0,
                    "rebar_enabled": True,
                }
            ],
        }
        rep = run_doctor(host_info=clamped_host)
        cmap = {c["id"]: c for c in rep["checks"]}
        self.assertEqual(cmap["nvidia_gpu0_p2_clamp"]["status"], "WARN")
        self.assertIn("libnvidia-ml.so.1", cmap["nvidia_gpu0_p2_clamp"]["fix_cmd"])
        self.assertIn("nvmlDeviceSetMemoryLockedClocks", cmap["nvidia_gpu0_p2_clamp"]["fix_cmd"])
        self.assertIn("nvmlDeviceSetMemClkVfOffset(h,500)", cmap["nvidia_gpu0_p2_clamp"]["fix_cmd"])
        self.assertIn("nvmlDeviceResetMemoryLockedClocks", cmap["nvidia_gpu0_p2_clamp"]["fix_cmd"])
        self.assertEqual(cmap["nvidia_gpu0_power_limit"]["status"], "WARN")
        self.assertIn("300 W / 350 W default TDP", cmap["nvidia_gpu0_power_limit"]["measured"])
        self.assertIn("libnvidia-ml.so.1", cmap["nvidia_gpu0_power_limit"]["fix_cmd"])
        self.assertIn("nvmlDeviceSetPowerManagementLimit", cmap["nvidia_gpu0_power_limit"]["fix_cmd"])
        self.assertIn("nvidia-smi -i 0 -pl 350", cmap["nvidia_gpu0_power_limit"]["fix_cmd"])
        box = render_doctor_ascii(rep)
        self.assertIn("libnvidia-ml.so.1", box)

        # nvidia-smi query fallback passes 350 W vs 350 W default TDP cleanly
        def _fake_smi_full(cmd, **_kw):
            s = " ".join(cmd)
            if "--query-gpu=index" in s:
                return (0, "0, P0, 9751, 9751, 4, 4, 16, 16, Disabled\n")
            if "--query-gpu=power.limit" in s:
                return (0, "350.00, 350.00, 400.00, 0\n")
            return (1, "")

        base_smi_host = dict(clamped_host)
        base_smi_host["gpus"] = [
            {
                "vendor": "NVIDIA",
                "name": "NVIDIA GeForce RTX 3090",
                "cc_major": 8,
                "cc_minor": 6,
                "vram_total_mib": 24576,
                "vram_used_mib": 200,
                "memory_temp_c": 70.0,
                "bar1_total_mib": 24576.0,
                "rebar_enabled": True,
            }
        ]
        rep_ok = run_doctor(host_info=base_smi_host, cmd_runner=_fake_smi_full)
        cmap_ok = {c["id"]: c for c in rep_ok["checks"]}
        self.assertEqual(cmap_ok["nvidia_gpu0_p2_clamp"]["status"], "PASS")
        self.assertEqual(cmap_ok["nvidia_gpu0_power_limit"]["status"], "PASS")
        self.assertIn("350 W / 350 W default TDP", cmap_ok["nvidia_gpu0_power_limit"]["measured"])


if __name__ == "__main__":
    unittest.main()
