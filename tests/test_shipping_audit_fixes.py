"""Regression tests for shipping-and-launch audit P0/P1 fixes (#1512 & #1513).

100% pure Python stdlib (zero numpy, zero GPU, zero network calls).
"""

from __future__ import annotations

import contextlib
import http.server
import importlib.util
import io
import json
import os
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
import zlib
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]

from rooflab import cli
from rooflab.api_bench import run_api_bench
from rooflab.cuda_microbench import ARCH_LIMITS, arch_limits_dict, compute_occupancy
from rooflab.discover import (
    DEFAULT_ATLAS_PATH,
    _extract_doctor_context,
    _extract_model_context,
    run_discover,
)
from rooflab.doctor import run_doctor
from rooflab.hw_probe import _validate_cache_dir, compile_hw_probe
from rooflab.ledger import LedgerEntry, append_entry
from rooflab.live_monitor import _http_get_text
from rooflab.model_fit import resolve_fit_hardware, run_fit_matrix
from rooflab.stats_gate import ab_stats_to_markdown, analyze_paired_ab
from rooflab.tier_b_probe import run_tier_b_probe


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_png_with_chunk(ctype: bytes, payload: bytes) -> bytes:
    def _chunk(ct: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ct + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ct + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00\x00\x00\x00")
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(ctype, payload) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


class TestP0ReportDiscoverAndPackaging(unittest.TestCase):
    def test_report_profile_auto_and_rtx3090_cli_succeeds(self) -> None:
        fake_host = {
            "platform": "linux x86_64",
            "system": "linux",
            "machine": "x86_64",
            "cpu_model": "Synthetic CPU",
            "logical_cpus": 16,
            "physical_cores": 8,
            "cpu_isa": ["AVX2"],
            "ram_total_mib": 65536,
            "ram_available_mib": 58000,
            "swap_used_mib": 0,
            "gpus": [],
            "ttm": {},
            "backends_detected": {},
            "os_warnings": [],
        }
        env_auto = resolve_fit_hardware("auto")
        self.assertGreater(env_auto.host_ram_usable_mib, 0.0)

        with mock.patch("rooflab.doctor.detect_host_hardware", return_value=fake_host):
            for prof in ("auto", "rtx3090"):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    rc = cli.main(["report", "--profile", prof, "--json"])
                self.assertEqual(rc, 0, msg=f"report --profile {prof} failed")
                data = json.loads(out.getvalue())
                self.assertIn("doctor", data)
                self.assertIn("fit", data)
                self.assertIn("discover", data)
                self.assertGreater(len(data["fit"]["models"]), 0)

    def test_discover_consumes_real_fit_models_and_doctor_host_gpus_and_kb_swap(self) -> None:
        real_fit = run_fit_matrix(hardware="rtx3090", kv_dtype="q8_0")
        self.assertIn("models", real_fit)
        self.assertNotIn("results", real_fit)

        fake_host_swap_kb = {
            "platform": "linux x86_64",
            "system": "linux",
            "machine": "x86_64",
            "cpu_model": "Test Xeon",
            "logical_cpus": 16,
            "physical_cores": 8,
            "cpu_isa": ["AVX2"],
            "ram_total_mib": 65536,
            "ram_available_mib": 50000,
            "swap_used_mib": 0,
            "vm_swap_kb": 512,
            "gpus": [
                {
                    "vendor": "NVIDIA",
                    "name": "NVIDIA GeForce RTX 3090",
                    "arch": "sm_86",
                    "cc_major": 8,
                    "cc_minor": 6,
                    "vram_total_mib": 24576,
                    "vram_free_mib": 23000,
                    "pstate": 2,
                    "mem_clock_mhz": 9251.0,
                    "max_mem_clock_mhz": 9751.0,
                    "power_limit_w": 300.0,
                    "default_power_limit_w": 350.0,
                    "pcie_link_width": 4,
                    "pcie_link_width_max": 16,
                    "uuid": "GPU-" + "-".join(["12345678", "1234", "1234", "1234", "123456789abc"]),
                }
            ],
            "ttm": {},
            "backends_detected": {"cuda": True},
            "os_warnings": [],
        }
        with mock.patch("rooflab.doctor.detect_host_hardware", return_value=fake_host_swap_kb):
            real_doc = run_doctor()

        # UUID must be stripped before serialization in doctor report
        self.assertNotIn("uuid", real_doc["host"]["gpus"][0])
        self.assertNotIn("-".join(["12345678", "1234", "1234", "1234", "123456789abc"]), json.dumps(real_doc))

        m_ctx = _extract_model_context(fit_data=real_fit)
        self.assertEqual(m_ctx["source"], "fit_json")
        self.assertGreater(m_ctx["active_weight_mib"], 0.0)

        d_ctx = _extract_doctor_context(real_doc)
        self.assertEqual(d_ctx["gpu_names"], ["NVIDIA GeForce RTX 3090"])
        self.assertTrue(d_ctx["p2_clamped"])
        self.assertTrue(d_ctx["pcie_downgraded"])
        # Exact kB preservation (512 kB, NOT 512 * 1024 = 524288 kB!)
        self.assertEqual(d_ctx["vm_swap_kb"], 512)

        rep = run_discover(fit_data=real_fit, doctor_data=real_doc, arch="sm_86")
        self.assertEqual(rep["target"]["model_name"], m_ctx["model_name"])
        self.assertTrue(rep["target"]["probe_available"])

        # Also check MiB conversion when only SwapUsed=300 MiB is reported
        doc_mib = {
            "overall_status": "WARN",
            "host": {"gpus": []},
            "checks": [{"id": "host_swap_used", "status": "WARN", "measured": "SwapUsed=300 MiB"}],
        }
        d_ctx_mib = _extract_doctor_context(doc_mib)
        self.assertEqual(d_ctx_mib["vm_swap_kb"], 300 * 1024)

    def test_packaged_default_atlas_exists_and_loads_probe(self) -> None:
        self.assertTrue(DEFAULT_ATLAS_PATH.is_file())
        self.assertEqual(DEFAULT_ATLAS_PATH.name, "layer_probe_atlas_v3.json")
        rep = run_discover(arch="sm_86")
        self.assertTrue(rep["target"]["probe_available"])
        self.assertGreater(rep["measured_ceiling"]["stream_bw_gbps"], 800.0)


class TestP1SecurityPrivacyAndHardening(unittest.TestCase):
    def test_tier_b_probe_strips_uuid_and_host_paths(self) -> None:
        fake_uuid = "GPU-" + "-".join(["aaaaaaaa", "bbbb", "cccc", "dddd", "eeeeeeeeeeee"])
        fake_home = "/" + "home/" + "alice"
        mock_host = {
            "platform": "linux x86_64",
            "system": "linux",
            "machine": "x86_64",
            "cpu_model": "Test CPU",
            "logical_cpus": 8,
            "physical_cores": 4,
            "cpu_isa": ["AVX2"],
            "ram_total_mib": 32768,
            "ram_available_mib": 28000,
            "swap_used_mib": 0,
            "gpus": [
                {
                    "vendor": "NVIDIA",
                    "name": "NVIDIA GeForce RTX 3090",
                    "arch": "sm_86",
                    "cc_major": 8,
                    "cc_minor": 6,
                    "is_uma": False,
                    "vram_total_mib": 24576,
                    "vram_free_mib": 24000,
                    "uuid": fake_uuid,
                }
            ],
            "ttm": {},
            "backends_detected": {"cuda": True},
            "os_warnings": [],
        }
        from types import SimpleNamespace

        prof = run_tier_b_probe(
            test_backend_ops_bin=f"{fake_home}/builds/test-backend-ops",
            llama_bench_bin=f"{fake_home}/builds/llama-bench",
            compare_llama_bench_bin=f"{fake_home}/builds2/llama-bench",
            model_path=f"{fake_home}/models/demo.gguf",
            backend="CUDA0",
            host_info=mock_host,
            cmd_runner=lambda *_: SimpleNamespace(returncode=1, stdout="", stderr=""),
            which_fn=lambda _: None,
            nvml_probe_fn=lambda idx: {"available": True, "device_index": idx, "uuid": fake_uuid, "pstate": 0},
        )
        dumped = json.dumps(prof, allow_nan=False)
        self.assertNotIn(fake_uuid, dumped)
        self.assertNotIn(fake_home, dumped)
        self.assertEqual(prof["tier_b"]["test_backend_ops_bin"], "test-backend-ops")
        self.assertEqual(prof["tier_b"]["llama_bench_bin"], "llama-bench")
        self.assertEqual(prof["tier_b"]["compare_llama_bench_bin"], "llama-bench")

    def test_hw_probe_cache_dir_and_symlink_defenses(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            real_dir = td_p / "real_cache"
            real_dir.mkdir(mode=0o777)
            os.chmod(real_dir, 0o777)
            validated = _validate_cache_dir(real_dir)
            self.assertEqual(validated, real_dir)
            if os.name != "nt":
                self.assertEqual(stat.S_IMODE(os.lstat(real_dir).st_mode) & 0o022, 0)

            sym_dir = td_p / "sym_cache"
            sym_dir.symlink_to(real_dir)
            with self.assertRaises(OSError):
                _validate_cache_dir(sym_dir)

            # Symlinked target bin_path must be rejected
            src = td_p / "fake.cu"
            src.write_text("int main(){return 0;}\n", encoding="utf-8")
            with mock.patch("rooflab.hw_probe.find_cxx", return_value="/usr/bin/g++"):
                import hashlib

                src_hash = hashlib.sha256(src.read_bytes()).hexdigest()
                sig = f"{src_hash}|/usr/bin/g++|cpu_only"
                bkey = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:16]
                exe_suf = ".exe" if os.name == "nt" else ""
                target_bin = real_dir / f"orion_hw_probe_cpu_only_{bkey}{exe_suf}"
                target_bin.symlink_to(src)
                with self.assertRaises(OSError):
                    compile_hw_probe(cpu_only=True, cache_dir=real_dir, source_path=src)

    def test_no_redirect_ssrf_and_bearer_guard(self) -> None:
        class _RedirectHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(302)
                self.send_header("Location", "http://169.254.169.254/latest/meta-data/")
                self.end_headers()

            def do_POST(self) -> None:
                try:
                    clen = int(self.headers.get("Content-Length") or "0")
                except ValueError:
                    clen = 0
                if clen > 0:
                    self.rfile.read(clen)
                self.do_GET()

            def log_message(self, format: str, *args: object) -> None:
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RedirectHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            # live_monitor._http_get_text must refuse 302 redirect and return None
            res = _http_get_text(f"http://127.0.0.1:{port}/metrics", timeout=1.0)
            self.assertIsNone(res)

            # bench_chandra2_rtx3090 must refuse non-loopback http Bearer token by default
            bch = _load_module(
                "bench_chandra2_rtx3090_test",
                REPO_ROOT / "kits" / "chandra2_rtx3090" / "bench_chandra2_rtx3090.py",
            )
            with self.assertRaises(ValueError):
                bch._validate_request_security("http://192.0.2.10:8000/v1/models", "tok-secret", allow_insecure_http=False)
            # Loopback http and https are allowed; opt-in --allow-insecure-http is allowed
            bch._validate_request_security("http://127.0.0.1:8000/v1/models", "tok-secret", allow_insecure_http=False)
            bch._validate_request_security("https://api.example.com/v1/models", "tok-secret", allow_insecure_http=False)
            bch._validate_request_security("http://192.0.2.10:8000/v1/models", "tok-secret", allow_insecure_http=True)
            with self.assertRaises(ValueError):
                bch._validate_request_security("http://127.0.0.1:8000/v1/models", "bad\r\nkey")

            # Redirect must fail inside _send_ocr_stream_request (no redirect following)
            page = {"bytes": b"\x89PNG\r\n\x1a\n", "mime": "image/png"}
            with self.assertRaises(RuntimeError) as ctx:
                bch._send_ocr_stream_request(
                    base_url=f"http://127.0.0.1:{port}",
                    model="m",
                    page=page,
                    prompt="p",
                    max_tokens=4,
                    temperature=0.0,
                    seed=1,
                    timeout=2.0,
                    api_key=None,
                )
            self.assertIn("HTTP 302", str(ctx.exception))
        finally:
            srv.shutdown()
            srv.server_close()

    def test_privacy_audit_hardened_rules(self) -> None:
        pa = _load_module("privacy_audit_test", REPO_ROOT / "scripts" / "privacy_audit.py")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Forbidden secret filenames
            for fn in (".env", ".env.prod", "tls.pem", "id.key", "cert.p12", ".netrc", ".pypirc", ".npmrc"):
                (root / fn).write_text("placeholder\n", encoding="utf-8")

            # 2. Expanded API key patterns + forbidden draft dir token + strict email allowlist
            tok_lines = [
                "rpa_" + "A" * 20,
                "github_" + "pat_" + "B" * 24,
                "gh" + "u_" + "C" * 24,
                "sk-or-" + "v1-" + "D" * 20,
                "py" + "pi-" + "E" * 24,
                "AS" + "IA" + "0123456789ABCDEF",
                "xo" + "xb-" + "1234567890-abcdef",
                "sk_" + "live_" + "F" * 20,
                "leak_" + "soc" + "ial_drafts_path",
                "other_user@" + "users.noreply.github.com",
                "scientist42-lab@" + "users.noreply.github.com",
            ]
            (root / "notes.txt").write_text("\n".join(tok_lines) + "\n", encoding="utf-8")

            # 3. .gitignore entry for draft dir must be allowed cleanly
            (root / ".gitignore").write_text("soc" + "ial_drafts/\n", encoding="utf-8")

            # 4. Non-UTF-8 Latin-1 file must still be audited (not skipped!)
            bad_latin1 = b"caf\xe9 " + ("/" + "home/" + "alice\n").encode("ascii")
            (root / "latin1.txt").write_bytes(bad_latin1)

            # 5. PNG zTXt zip-bomb (> 1 MiB decompressed) must be bounded and flagged
            big_comp = zlib.compress(b"A" * (1200 * 1024))
            (root / "bomb.png").write_bytes(_make_png_with_chunk(b"zTXt", b"Comment\x00\x00" + big_comp))

            issues = pa.scan_repo(root)
            joined = "\n".join(issues)
            self.assertEqual(joined.count("[FORBIDDEN_SECRET_FILE]"), 8)
            self.assertGreaterEqual(joined.count("[API_KEY_PATTERN]"), 8)
            drafts_lbl = "[SOC" + "IAL_DRAFTS_REF]"
            self.assertIn(drafts_lbl, joined)
            self.assertNotIn(f".gitignore:1: {drafts_lbl}", joined)
            self.assertIn("other_user@" + "users.noreply.github.com", joined)
            self.assertNotIn("scientist42-lab@" + "users.noreply.github.com", joined)
            self.assertIn("latin1.txt:1: [HOME_UNIX_PATH]", joined)
            self.assertIn("[PNG_DECOMP_LIMIT]", joined)

    def test_training_kits_shell_quoting_and_trust_remote_code_default_false(self) -> None:
        g4_path = REPO_ROOT / "kits" / "training" / "train_gemma4_qat_mtp_dpace_a100.py"
        g4_src = g4_path.read_text(encoding="utf-8")
        self.assertIn('Path("/content").is_dir()', g4_src)
        self.assertIn("--trust-remote-code", g4_src)
        self.assertIn("trust_remote_code: bool = False", g4_src)

        mm_path = REPO_ROOT / "kits" / "training" / "train_chandra2_mmflash_v2.py"
        mm_src = mm_path.read_text(encoding="utf-8")
        self.assertIn("shlex.quote(teacher_repo)", mm_src)
        self.assertIn('Path("/content").is_dir()', mm_src)
        self.assertIn("--trust-remote-code", mm_src)

        if importlib.util.find_spec("numpy") is not None:
            g4 = _load_module("train_gemma4_qat_mtp_test", g4_path)
            self.assertFalse(g4.parse_args([]).trust_remote_code)
            self.assertTrue(g4.parse_args(["--trust-remote-code"]).trust_remote_code)

            mm = _load_module("train_chandra2_mmflash_v2_test", mm_path)
            args_mm = mm.parse_args([])
            self.assertFalse(args_mm.trust_remote_code)
            self.assertTrue(mm.parse_args(["--trust-remote-code"]).trust_remote_code)

            with tempfile.TemporaryDirectory() as td:
                exp = Path(td)
                evil_repo = "org/model; echo injected"
                mm.write_mmflash_v2_deployment_bundle(exp, "demo", evil_repo, "warm")
                sh_txt = (exp / "vllm_launch_rtx3090.sh").read_text(encoding="utf-8")
                self.assertIn("'org/model; echo injected'", sh_txt)
                self.assertIn("json.dumps", sh_txt)


class TestP1GatingStrictExitCodesAndNegatives(unittest.TestCase):
    def test_bench_api_void_on_http500_and_nonzero_vmswap_returns_exit_2(self) -> None:
        class _Fail500Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"data": [{"id": "fail-model"}]}')

            def do_POST(self) -> None:
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b"internal error")

            def log_message(self, format: str, *args: object) -> None:
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Fail500Handler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli.main([
                    "bench-api",
                    "--url", f"http://127.0.0.1:{port}/v1",
                    "--concurrency", "1",
                    "--rounds", "1",
                    "--warmup", "0",
                    "--no-mem-poll",
                    "--json",
                ])
            self.assertEqual(rc, 2)
            rep = json.loads(buf.getvalue())
            self.assertTrue(rep["void"])
            self.assertIn("ALL_REQUESTS_FAILED", rep["diagnostics"])
        finally:
            srv.shutdown()
            srv.server_close()

        # Non-zero VmSwap must also mark report void=True and return exit 2 even when requests succeed
        class _OkSseHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"data": [{"id": "ok-model"}]}')

            def do_POST(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"hi"}}],"usage":{"completion_tokens":2}}\n\n')
                self.wfile.write(b"data: [DONE]\n\n")

            def log_message(self, format: str, *args: object) -> None:
                pass

        srv2 = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _OkSseHandler)
        port2 = srv2.server_address[1]
        t2 = threading.Thread(target=srv2.serve_forever, daemon=True)
        t2.start()
        try:
            with mock.patch("rooflab.api_bench._read_proc_self_vm_swap_kb", return_value=4096):
                buf2 = io.StringIO()
                with contextlib.redirect_stdout(buf2):
                    rc2 = cli.main([
                        "bench-api",
                        "--url", f"http://127.0.0.1:{port2}/v1",
                        "--concurrency", "1",
                        "--rounds", "1",
                        "--warmup", "0",
                        "--no-mem-poll",
                        "--json",
                    ])
            self.assertEqual(rc2, 2)
            rep2 = json.loads(buf2.getvalue())
            self.assertTrue(rep2["void"])
            self.assertEqual(rep2["vm_swap_kb"], 4096)
            self.assertIn("SWAP_THRASH_VOID", rep2["diagnostics"])
        finally:
            srv2.shutdown()
            srv2.server_close()

    def test_stats_ab_confound_warning_vetoes_stat_win_and_exits_2(self) -> None:
        # Apparent +10% gain entirely explained by GPU SM clock boost difference (1500 vs 1900 MHz)
        off_v = [100.0, 100.2, 99.8, 100.1]
        on_v = [110.0, 110.2, 109.9, 110.1]
        # Build telemetry samples covering 8 sequential windows (AB, BA, BA, AB)
        orders = ["AB", "BA", "BA", "AB"]
        seq_arms = []
        for o in orders:
            seq_arms.extend(("off", "on") if o == "AB" else ("on", "off"))
        tel_samples = []
        t_cur = 0.0
        for arm in seq_arms:
            clk = 1900.0 if arm == "on" else 1500.0
            for k in range(5):
                tel_samples.append({
                    "t_ms": t_cur + k * 20.0,
                    "clk_sm_mhz": clk,
                    "clk_mem_mhz": 9751.0,
                    "temp_c": 60.0,
                    "power_w": 250.0,
                    "thermal_throttled": False,
                    "vm_swap_kb": 0,
                })
            t_cur += 100.0

        st = analyze_paired_ab(off_v, on_v, pair_orders=orders, telemetry_samples=tel_samples)
        self.assertTrue(st.telemetry_correlation is not None and st.telemetry_correlation["confound_warning"])
        self.assertEqual(st.stat_verdict, "VOID_CONFOUND")
        self.assertNotEqual(st.stat_verdict, "STAT_WIN")
        self.assertIn("VOID_CONFOUND", st.summary_line)
        md = ab_stats_to_markdown(st)
        self.assertIn("Telemetry Covariate Control", md)
        self.assertIn("confound_warning=True", md)

        with tempfile.TemporaryDirectory() as td:
            tel_p = Path(td) / "tel.json"
            tel_p.write_text(json.dumps({"samples": tel_samples}), encoding="utf-8")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = cli.main([
                    "stats", "ab",
                    "--off", "100.0,100.2,99.8,100.1",
                    "--on", "110.0,110.2,109.9,110.1",
                    "--orders", "AB,BA,BA,AB",
                    "--telemetry-log", str(tel_p),
                ])
            self.assertEqual(rc, 2)
            self.assertEqual(json.loads(out.getvalue())["stat_verdict"], "VOID_CONFOUND")

    def test_strict_exit_2_on_doctor_bubble_trace_and_discover(self) -> None:
        fake_fail_doc = {
            "schema_version": "1.0.0",
            "timestamp_utc": "2026-12-02T00:00:00Z",
            "read_only": True,
            "overall_status": "FAIL",
            "summary": {"total": 1, "pass": 0, "warn": 0, "fail": 1, "unknown": 0},
            "host": {"system": "linux", "cpu_model": "CPU", "physical_cores": 8, "ram_total_mib": 32768, "ram_available_mib": 16000, "swap_used_mib": 0, "gpus": []},
            "checks": [{"id": "fake_fail", "status": "FAIL", "title": "Fail", "measured": "bad", "fix_cmd": ""}],
            "recommendations": [],
            "falsification_guard": None,
            "calibration_summary": None,
        }
        with mock.patch("rooflab.doctor.run_doctor", return_value=fake_fail_doc):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["doctor", "--json"]), 0)
                self.assertEqual(cli.main(["doctor", "--strict", "--json"]), 2)

        with tempfile.TemporaryDirectory() as td:
            tr_p = Path(td) / "trace.jsonl"
            ev = {
                "op_idx": 0,
                "token_idx": 0,
                "layer_id": 0,
                "split_id": 0,
                "backend": "CUDA0",
                "op_type": "MUL_MAT",
                "op_name": "ffn_gate-0",
                "host_start_us": 0.0,
                "host_end_us": 10.0,
                "gpu_start_us": 0.0,
                "gpu_end_us": 100.0,
                "bytes_read": 1_000_000_000,
                "bytes_written": 1_000_000,
            }
            tr_p.write_text(json.dumps(ev) + "\n", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["bubble-trace", str(tr_p), "--fit-active-bytes", "1700000000", "--json"]), 0)
                self.assertEqual(cli.main(["bubble-trace", str(tr_p), "--fit-active-bytes", "1700000000", "--strict", "--json"]), 2)
                self.assertEqual(cli.main(["discover", "--arch", "sm_86", "--trace-bytes-read", "1000000000", "--fit-active-bytes", "1700000000", "--json"]), 0)
                self.assertEqual(cli.main(["discover", "--arch", "sm_86", "--trace-bytes-read", "1000000000", "--fit-active-bytes", "1700000000", "--strict", "--json"]), 2)

    def test_top_level_cli_error_handler_and_negative_cli_gates(self) -> None:
        # 1. Missing file produces clean ERROR: on stderr + exit 2 (no raw traceback)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc_miss = cli.main(["bubble-trace", "/nonexistent_orion_trace_xyz.jsonl"])
        self.assertEqual(rc_miss, 2)
        self.assertIn("ERROR:", err.getvalue())
        self.assertNotIn("Traceback", err.getvalue())

        # 2. Tampered ledger verify exits 1
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "runs.jsonl"
            append_entry(
                lp,
                LedgerEntry(
                    seq=0, timestamp_utc="2026-12-02T00:00:00Z", slice_id="S1",
                    hardware_profile="rtx3090", target_model="demo", hypothesis="h",
                    kill_switch="ORION_DISABLE_DEMO", verdict="KEPT",
                    ab_pairs_won=3, ab_pairs_total=3, pp_delta_pct=1.0, tg_delta_pct=2.0,
                    parity_status="BIT_EXACT", kld_delta=0.0, peak_vram_mib=1000,
                    vram_cap_mib=24000, vm_swap_kb=0, unit_tests_passed="PASS", notes="ok",
                ),
            )
            lp.write_text(lp.read_text(encoding="utf-8").replace("1000", "1001"), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                rc_led = cli.main(["ledger", "verify", str(lp)])
            self.assertEqual(rc_led, 1)

            # 3. falsifications check --strict exits 2 on disproven ORION_SPEC_CONF_DYNK=1
            with contextlib.redirect_stdout(io.StringIO()):
                rc_fal = cli.main(["falsifications", "check", "--flag=ORION_SPEC_CONF_DYNK=1", "--strict"])
            self.assertEqual(rc_fal, 2)

            # 4. calibration negative: non-positive measured_us returns exit 2
            cal_p = Path(td) / "cal.jsonl"
            err_cal = io.StringIO()
            with contextlib.redirect_stderr(err_cal):
                rc_cal = cli.main([
                    "calibration", "add", str(cal_p),
                    "--model", "demo", "--predicted-us", "100", "--measured-us", "-5",
                ])
            self.assertEqual(rc_cal, 2)

            # 5. atlas-ingest rejects raw PII path in probe payload
            bad_probe = Path(td) / "bad_probe.json"
            bad_probe.write_text(json.dumps({"gpu_name": "/" + "home/" + "alice/gpu"}), encoding="utf-8")
            err_ai = io.StringIO()
            with contextlib.redirect_stderr(err_ai):
                rc_ai = cli.main(["cuda-bench", "atlas-ingest", "--in", str(bad_probe)])
            self.assertEqual(rc_ai, 2)

        # 6. contract-smoke negative on HTTP 500 server returns exit 2
        class _BadContractHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"data": [{"id": "m"}]}')

            def do_POST(self) -> None:
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b"boom")

            def log_message(self, format: str, *args: object) -> None:
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _BadContractHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                rc_cs = cli.main(["contract-smoke", "--url", f"http://127.0.0.1:{port}/v1", "--json"])
            self.assertNotEqual(rc_cs, 0)
        finally:
            srv.shutdown()
            srv.server_close()

        # 7. spec-control boundary inputs (alpha=0.0, alpha=1.0, k_max=0, out-of-range clamped safely)
        buf_a0 = io.StringIO()
        with contextlib.redirect_stdout(buf_a0):
            self.assertEqual(cli.main(["spec-control", "--alpha", "0.0", "--t-verify-base", "10.0", "--t-draft-step", "1.0"]), 0)
        self.assertEqual(json.loads(buf_a0.getvalue())["optimal_k"], 0)
        buf_a1 = io.StringIO()
        with contextlib.redirect_stdout(buf_a1):
            self.assertEqual(cli.main(["spec-control", "--alpha", "1.0", "--t-verify-base", "10.0", "--t-draft-step", "1.0"]), 0)
        self.assertGreater(json.loads(buf_a1.getvalue())["optimal_k"], 0)
        buf_k0 = io.StringIO()
        with contextlib.redirect_stdout(buf_k0):
            self.assertEqual(cli.main(["spec-control", "--alpha", "0.85", "--t-verify-base", "10.0", "--t-draft-step", "1.0", "--k-max", "0"]), 0)
        self.assertEqual(json.loads(buf_k0.getvalue())["optimal_k"], 0)
        from rooflab.spec_control import pav_monotone_nondecreasing

        with self.assertRaises(ValueError):
            pav_monotone_nondecreasing([1.0, 2.0], weights=[1.0])

        # 8. 7-gen ARCH_LIMITS (sm_75, sm_80, sm_103, sm_120) + unknown-arch ValueError
        for arch in ("sm_61", "sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_103", "sm_120"):
            self.assertIn(arch, ARCH_LIMITS)
            occ = compute_occupancy(48, 4096, 128, arch=arch)
            self.assertEqual(occ["arch"], arch)
            self.assertGreater(occ["occupancy_pct"], 0.0)
            self.assertEqual(arch_limits_dict(arch)["arch"], arch)
        with self.assertRaises(ValueError):
            compute_occupancy(48, 0, 128, arch="sm_999")
        with self.assertRaises(ValueError):
            arch_limits_dict("sm_999")
        for arch_cli in ("sm_80", "sm_120"):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(cli.main(["cuda-bench", "occ", "--regs", "48", "--arch", arch_cli]), 0)
            self.assertEqual(json.loads(buf.getvalue())["arch"], arch_cli)


if __name__ == "__main__":
    unittest.main()
