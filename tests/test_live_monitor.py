"""Pure-CPU unit tests for rooflab.live_monitor (rooflab live & --web).

Zero numpy, zero external web frameworks, zero sudo: verifies URL/bind
validation, Prometheus parsing (llama.cpp, orion_layer_op_ms, orion_moe_*,
vLLM, SGLang), nvidia-smi CSV & NVML ctypes (including 0 mW mobile Pascal),
LinuxPmuSampler (IMC DDR4 + RAPL via mocked perf_event_open), /proc host
stats (/proc/stat, meminfo, VmSwap alarm, schedstat wait contention),
DemoTelemetrySimulator, 72-col ANSI TUI rendering, and live ThreadingHTTPServer
GET /, /api/frame, and /api/stream SSE responses on 127.0.0.1:0.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import io
import json
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from rooflab.live_monitor import (
    BOTTLENECK_CODES,
    DEFAULT_ENDPOINT_URL,
    DEFAULT_WEB_HOST,
    DEFAULT_WEB_PORT,
    BusLimits,
    DemoTelemetrySimulator,
    LatencyBreakdown,
    LinuxPmuSampler,
    LiveTelemetryCollector,
    NvmlSampler,
    build_latency_breakdown,
    build_web_dashboard_html,
    classify_bottleneck,
    create_live_web_server,
    main_live,
    parse_nvidia_smi_csv,
    parse_prometheus_metrics,
    render_tui_frame,
    run_live_cli,
    run_live_tui,
    sample_host_linux,
    sample_llamacpp_slots,
    sample_nvidia_gpu,
    sample_ollama_ps,
    validate_endpoint_url,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


class _FakeSubprocResult:
    def __init__(self, returncode: int, stdout: str) -> None:
        self.returncode = returncode
        self.stdout = stdout


class TestUrlAndBindValidation(unittest.TestCase):
    def test_valid_and_rejected_endpoint_urls(self) -> None:
        self.assertEqual(validate_endpoint_url(DEFAULT_ENDPOINT_URL), "http://127.0.0.1:8081")
        self.assertEqual(validate_endpoint_url("https://localhost:8443/v1/"), "https://localhost:8443/v1")

        bad_urls = (
            "",
            "   ",
            "127.0.0.1:8081",
            "ftp://127.0.0.1:8081",
            "file:///etc/passwd",
            "javascript:alert(1)",
            "http://user:pass@127.0.0.1:8081",
            "http://127.0.0.1:8081/metrics?foo=1",
            "http://127.0.0.1:99999",
            "http://127.0.0.1:8081\nX-Inject: 1",
        )
        for bad in bad_urls:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    validate_endpoint_url(bad)

    def test_cli_rejects_bad_url_and_bad_port(self) -> None:
        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            rc = main_live(["--url", "file:///etc/passwd", "--demo", "--once"])
        self.assertEqual(rc, 2)
        self.assertIn("Unsupported endpoint URL scheme", err_buf.getvalue())
        ns = argparse.Namespace(
            url=DEFAULT_ENDPOINT_URL,
            demo=True,
            web=True,
            host=DEFAULT_WEB_HOST,
            port=0,
            interval=1.0,
            once=False,
            json_stream=False,
            no_color=False,
            pid=None,
            roof=None,
            width=72,
            open_browser=False,
        )
        err_buf2 = io.StringIO()
        with contextlib.redirect_stderr(err_buf2):
            self.assertEqual(run_live_cli(ns), 2)
        self.assertIn("Port out of range", err_buf2.getvalue())
        self.assertEqual(DEFAULT_WEB_PORT, 8765)


class TestPrometheusAndEngineSamplers(unittest.TestCase):
    def test_parse_llamacpp_and_orion_layer_op_metrics(self) -> None:
        prom_text = """
# HELP llamacpp:predicted_tokens_seconds Average token generation speed
# TYPE llamacpp:predicted_tokens_seconds gauge
llamacpp:predicted_tokens_seconds 28.8
llamacpp:prompt_tokens_seconds 152.4
llamacpp:kv_cache_usage_ratio 0.345
llamacpp:requests_processing 2
orion_layer_op_ms{op="moe_cpu"} 18.40
orion_layer_op_ms{op="attn_kv"} 5.20
orion_layer_op_ms{op="dense_gpu"} 1.10
orion_layer_op_ms{op="ssm"} 0.90
orion_layer_op_ms{op="pcie_copy"} 1.50
orion_layer_op_ms{op="topk"} 0.45
orion_layer_op_ms{op="draft_verify"} 2.15
orion_layer_op_ms{op="gpu_idle"} 1.30
orion_layer_op_ms{op="other"} 1.00
orion_moe_cache_hit_ratio 0.875
orion_moe_unique_experts_per_step 4.65
orion_pcie_h2d_bytes_per_tok 104857600
orion_pcie_d2h_bytes_per_tok 524288
orion_itl_p50_ms 34.2
orion_itl_p95_ms 38.9
orion_itl_p99_ms 41.5
"""
        parsed = parse_prometheus_metrics(prom_text)
        self.assertEqual(parsed["engine_detected"], "llamacpp")
        self.assertAlmostEqual(parsed["tok_s_decode"], 28.8, places=2)
        self.assertAlmostEqual(parsed["tok_s_prompt"], 152.4, places=2)
        self.assertAlmostEqual(parsed["kv_cache_pct"], 34.5, places=2)
        self.assertEqual(parsed["requests_running"], 2)
        self.assertAlmostEqual(parsed["moe_cache_hit_pct"], 87.5, places=2)
        self.assertAlmostEqual(parsed["moe_unique_experts_per_step"], 4.65, places=2)
        self.assertAlmostEqual(parsed["itl_p50_ms"], 34.2, places=2)
        self.assertAlmostEqual(parsed["itl_p95_ms"], 38.9, places=2)
        self.assertAlmostEqual(parsed["itl_p99_ms"], 41.5, places=2)

        bd = build_latency_breakdown(
            tok_s_decode=parsed["tok_s_decode"],
            orion_layer_op_ms=parsed["orion_layer_op_ms"],
            measured_ddr4_gbps=30.0,
            vram_bw_pct=60.0,
            pcie_bytes_per_tok=105_381_888.0,
        )
        self.assertEqual(bd.source, "measured_ops")
        labels = [c["label"] for c in bd.components]
        self.assertEqual(
            labels,
            [
                "Stage 3a: MoE CPU",
                "Stage 3b: Attn+KV",
                "Stage 4: Kernel/Idle",
                "Stage 5: Spec/Batch",
                "Stage 6: Residual",
            ],
        )
        by_lbl = {c["label"]: c for c in bd.components}
        self.assertAlmostEqual(by_lbl["Stage 3a: MoE CPU"]["ms"], 18.40, places=2)
        self.assertGreater(by_lbl["Stage 3a: MoE CPU"]["mb_per_tok"], 500.0)
        self.assertGreater(by_lbl["Stage 3a: MoE CPU"]["ideal_ms"], 10.0)
        self.assertEqual(by_lbl["Stage 3a: MoE CPU"]["provenance"], "IMC")
        self.assertAlmostEqual(by_lbl["Stage 3b: Attn+KV"]["ms"], 7.20, places=2)
        # pcie_copy (1.50) + topk (0.45) + gpu_idle (1.30) = 3.25 ms
        self.assertAlmostEqual(by_lbl["Stage 4: Kernel/Idle"]["ms"], 3.25, places=2)
        self.assertEqual(by_lbl["Stage 4: Kernel/Idle"]["provenance"], "CUDA-EV")
        self.assertAlmostEqual(by_lbl["Stage 5: Spec/Batch"]["ms"], 2.15, places=2)
        self.assertGreater(bd.explained_pct, 85.0)
        self.assertGreater(bd.total_mb_per_tok, 500.0)
        for comp in bd.components:
            self.assertNotIn("L3", comp["layer"])
            self.assertNotIn("L4", comp["layer"])
            self.assertNotIn("L5", comp["layer"])

    def test_parse_llamacpp_rate_fallback_vllm_and_sglang(self) -> None:
        p0 = parse_prometheus_metrics("llamacpp:tokens_predicted_total 1000\n")
        p1 = parse_prometheus_metrics(
            "llamacpp:tokens_predicted_total 1060\n",
            prev_counters=p0["counters"],
            dt_s=2.0,
        )
        self.assertEqual(p1["engine_detected"], "llamacpp")
        self.assertAlmostEqual(p1["tok_s_decode"], 30.0, places=2)

        vllm_0 = parse_prometheus_metrics(
            'vllm:gpu_cache_usage_perc{model_name="qwen2.5-14b"} 0.42\n'
            'vllm:num_requests_running{model_name="qwen2.5-14b"} 3\n'
            'vllm:generation_tokens_total{model_name="qwen2.5-14b"} 500\n'
        )
        vllm_1 = parse_prometheus_metrics(
            'vllm:gpu_cache_usage_perc{model_name="qwen2.5-14b"} 0.46\n'
            'vllm:num_requests_running{model_name="qwen2.5-14b"} 4\n'
            'vllm:generation_tokens_total{model_name="qwen2.5-14b"} 590\n'
            'vllm:time_per_output_token_seconds{model_name="qwen2.5-14b",quantile="0.95"} 0.028\n',
            prev_counters=vllm_0["counters"],
            dt_s=2.0,
        )
        self.assertEqual(vllm_1["engine_detected"], "vllm")
        self.assertEqual(vllm_1["active_model"], "qwen2.5-14b")
        self.assertAlmostEqual(vllm_1["kv_cache_pct"], 46.0, places=2)
        self.assertEqual(vllm_1["requests_running"], 4)
        self.assertAlmostEqual(vllm_1["tok_s_decode"], 45.0, places=2)
        self.assertAlmostEqual(vllm_1["itl_p95_ms"], 28.0, places=2)

        sgl = parse_prometheus_metrics(
            'sglang:token_usage{model_name="llama3-8b"} 0.58\n'
            'sglang:num_running_reqs{model_name="llama3-8b"} 5\n'
        )
        self.assertEqual(sgl["engine_detected"], "sglang")
        self.assertEqual(sgl["active_model"], "llama3-8b")
        self.assertAlmostEqual(sgl["kv_cache_pct"], 58.0, places=2)
        self.assertEqual(sgl["requests_running"], 5)

    def test_sample_llamacpp_slots_and_ollama_ps(self) -> None:
        slots = sample_llamacpp_slots(
            DEFAULT_ENDPOINT_URL,
            http_get=lambda _u, _t: json.dumps(
                [
                    {"id": 0, "is_processing": True, "n_ctx": 8192, "model": "gemma4-26b"},
                    {"id": 1, "is_processing": False, "n_ctx": 8192},
                ]
            ),
        )
        self.assertTrue(slots["available"])
        self.assertEqual(slots["slots_total"], 2)
        self.assertEqual(slots["slots_processing"], 1)
        self.assertEqual(slots["n_ctx"], 8192)
        self.assertEqual(slots["model"], "gemma4-26b")

        oll = sample_ollama_ps(
            "http://127.0.0.1:11434",
            http_get=lambda _u, _t: json.dumps(
                {
                    "models": [
                        {
                            "name": "qwen2.5:14b",
                            "size": 8 * 1024 * 1024 * 1024,
                            "size_vram": 4 * 1024 * 1024 * 1024,
                        }
                    ]
                }
            ),
        )
        self.assertTrue(oll["available"])
        self.assertEqual(oll["active_model"], "qwen2.5:14b")
        self.assertAlmostEqual(oll["size_mib"], 8192.0, places=1)
        self.assertAlmostEqual(oll["size_vram_mib"], 4096.0, places=1)


class TestNvidiaAndNvmlSamplers(unittest.TestCase):
    def test_nvidia_smi_csv_and_thermal_throttle_detection(self) -> None:
        healthy_csv = "Quadro P1000, 74, 62, 3680, 4031, 71, [Not Supported], [Not Supported], 0x0000000000000001\n"
        healthy = parse_nvidia_smi_csv(healthy_csv)
        self.assertTrue(healthy["available"])
        self.assertEqual(healthy["name"], "Quadro P1000")
        self.assertFalse(healthy["thermal_throttled"])
        self.assertIsNone(healthy["power_w"])

        hot_hex = "Quadro P1000, 95, 88, 3750, 4031, 93, 44.2, 45.0, 0x0000000000000020\n"
        hot1 = parse_nvidia_smi_csv(hot_hex)
        self.assertTrue(hot1["thermal_throttled"])
        self.assertIn("SW_THERMAL", hot1["throttle_reasons"])
        self.assertAlmostEqual(hot1["power_w"], 44.2, places=1)

        hot_txt = "NVIDIA GeForce RTX 3090, 99, 91, 20000, 24576, 94, 345.0, 350.0, SwThermalSlowdown\n"
        hot2 = parse_nvidia_smi_csv(hot_txt)
        self.assertTrue(hot2["thermal_throttled"])
        self.assertIn("SwThermalSlowdown", hot2["throttle_reasons"])

        sampled = sample_nvidia_gpu(
            cmd_runner=lambda *_a, **_k: _FakeSubprocResult(0, hot_hex),
            enable_nvml_pcie=False,
        )
        self.assertTrue(sampled["thermal_throttled"])
        self.assertEqual(sampled["vram_used_mib"], 3750.0)

    def test_nvml_sampler_pcie_and_mobile_pascal_zero_power_none(self) -> None:
        class _FakeNvmlLib:
            def __init__(self) -> None:
                self.closed = False

            def nvmlInit_v2(self) -> int:
                return 0

            def nvmlDeviceGetHandleByIndex_v2(self, _idx, handle_ptr) -> int:
                ctypes.cast(handle_ptr, ctypes.POINTER(ctypes.c_void_p))[0] = ctypes.c_void_p(42)
                return 0

            def nvmlDeviceGetName(self, _h, buf, _sz) -> int:
                ctypes.memmove(buf, b"Quadro P1000\x00", 13)
                return 0

            def nvmlDeviceGetUtilizationRates(self, _h, ut_ptr) -> int:
                ut_ptr._obj.gpu = 72
                ut_ptr._obj.memory = 61
                return 0

            def nvmlDeviceGetMemoryInfo_v2(self, _h, mem_ptr) -> int:
                mib = 1024 * 1024
                mem_ptr._obj.total = 4031 * mib
                mem_ptr._obj.used = 3600 * mib
                mem_ptr._obj.free = 431 * mib
                return 0

            def nvmlDeviceGetTemperature(self, _h, _sensor, val_ptr) -> int:
                val_ptr._obj.value = 69
                return 0

            def nvmlDeviceGetPowerUsage(self, _h, p_ptr) -> int:
                # Mobile Pascal reports 0 mW (unsupported) -> must become None!
                p_ptr._obj.value = 0
                return 0

            def nvmlDeviceGetPowerManagementLimit(self, _h, _l_ptr) -> int:
                return 3  # NVML_ERROR_NOT_SUPPORTED

            def nvmlDeviceGetCurrentClocksEventReasons(self, _h, r_ptr) -> int:
                r_ptr._obj.value = 0x20  # SW_THERMAL
                return 0

            def nvmlDeviceGetPcieThroughput(self, _h, counter, val_ptr) -> int:
                # 1,500,000 KB/s TX + 1,000,000 KB/s RX = 2,500,000 * 1024 B/s = 2.56 GB/s
                val_ptr._obj.value = 1_500_000 if int(counter.value) == 0 else 1_000_000
                return 0

            def nvmlShutdown(self) -> int:
                self.closed = True
                return 0

        fake_lib = _FakeNvmlLib()
        with NvmlSampler(lib_loader=lambda _name: fake_lib) as nv:
            self.assertTrue(nv.available)
            snap = nv.sample(fallback_smi=False)
        self.assertTrue(fake_lib.closed)
        self.assertEqual(snap["name"], "Quadro P1000")
        self.assertIsNone(snap["power_w"])
        self.assertIsNone(snap["power_limit_w"])
        self.assertTrue(snap["thermal_throttled"])
        self.assertAlmostEqual(snap["measured_pcie_gbps"], 2.56, places=2)


class TestLinuxPmuAndProcSamplers(unittest.TestCase):
    def test_linux_pmu_sampler_imc_and_rapl_and_fd_close(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pmu_root = pathlib.Path(tmp) / "devices"
            imc_ev = pmu_root / "uncore_imc" / "events"
            imc_fmt = pmu_root / "uncore_imc" / "format"
            imc_ev.mkdir(parents=True)
            imc_fmt.mkdir(parents=True)
            (pmu_root / "uncore_imc" / "type").write_text("13\n", encoding="utf-8")
            (pmu_root / "uncore_imc" / "cpumask").write_text("0\n", encoding="utf-8")
            (imc_fmt / "event").write_text("config:0-7\n", encoding="utf-8")
            (imc_ev / "data_reads").write_text("event=0x01\n", encoding="utf-8")
            (imc_ev / "data_reads.scale").write_text("6.103515625e-5\n", encoding="utf-8")
            (imc_ev / "data_reads.unit").write_text("MiB\n", encoding="utf-8")
            (imc_ev / "data_writes").write_text("event=0x02\n", encoding="utf-8")
            (imc_ev / "data_writes.scale").write_text("6.103515625e-5\n", encoding="utf-8")
            (imc_ev / "data_writes.unit").write_text("MiB\n", encoding="utf-8")

            rapl_ev = pmu_root / "power" / "events"
            rapl_fmt = pmu_root / "power" / "format"
            rapl_ev.mkdir(parents=True)
            rapl_fmt.mkdir(parents=True)
            (pmu_root / "power" / "type").write_text("23\n", encoding="utf-8")
            (pmu_root / "power" / "cpumask").write_text("0\n", encoding="utf-8")
            (rapl_fmt / "event").write_text("config:0-7\n", encoding="utf-8")
            (rapl_ev / "energy-pkg").write_text("event=0x02\n", encoding="utf-8")
            (rapl_ev / "energy-pkg.scale").write_text("2.3283064365386963e-10\n", encoding="utf-8")
            (rapl_ev / "energy-pkg.unit").write_text("Joules\n", encoding="utf-8")
            (rapl_ev / "energy-ram").write_text("event=0x03\n", encoding="utf-8")
            (rapl_ev / "energy-ram.scale").write_text("2.3283064365386963e-10\n", encoding="utf-8")
            (rapl_ev / "energy-ram.unit").write_text("Joules\n", encoding="utf-8")

            # Map (type, config) -> fd (100..103)
            fd_map: dict[tuple[int, int], int] = {
                (13, 1): 100,
                (13, 2): 101,
                (23, 2): 102,
                (23, 3): 103,
            }
            # 1s step deltas:
            # IMC read: 400,000,000 raw * 64 B = 25.6 GB/s; write: 100,000,000 * 64 B = 6.4 GB/s -> 32.0 GB/s
            # RAPL pkg: 25.0 J / 2.3283e-10 = 107,374,182,400 ticks; ram: 2.5 J -> 10,737,418,240 ticks
            reads_seq = {
                100: [1000, 1000 + 400_000_000],
                101: [2000, 2000 + 100_000_000],
                102: [5000, 5000 + 107_374_182_400],
                103: [6000, 6000 + 10_737_418_240],
            }
            closed_fds: list[int] = []
            mono_vals = iter([10.0, 11.0])

            def fake_syscall(_nr, attr_ref, _pid, _cpu, _group, _flags) -> int:
                attr = attr_ref._obj
                return fd_map.get((int(attr.type), int(attr.config)), -1)

            def fake_read(fd: int, _n: int) -> bytes:
                val = reads_seq[fd].pop(0)
                return struct.pack("Q", val)

            with LinuxPmuSampler(
                sys_pmu_root=pmu_root,
                syscall_fn=fake_syscall,
                read_fd_fn=fake_read,
                close_fd_fn=lambda fd: closed_fds.append(fd),
                monotonic_fn=lambda: next(mono_vals),
            ) as pmu:
                self.assertTrue(pmu.imc_available)
                self.assertTrue(pmu.rapl_available)
                snap = pmu.sample()

            self.assertEqual(sorted(closed_fds), [100, 101, 102, 103])
            self.assertAlmostEqual(snap["measured_ddr4_read_gbps"], 25.6, places=2)
            self.assertAlmostEqual(snap["measured_ddr4_write_gbps"], 6.4, places=2)
            self.assertAlmostEqual(snap["measured_ddr4_gbps"], 32.0, places=2)
            self.assertAlmostEqual(snap["cpu_pkg_w"], 25.0, places=1)
            self.assertAlmostEqual(snap["dram_w"], 2.5, places=1)

            # EACCES graceful fallback
            eacces_pmu = LinuxPmuSampler(
                sys_pmu_root=pmu_root,
                syscall_fn=lambda *_a: -1,
            )
            self.assertFalse(eacces_pmu.open())
            empty_snap = eacces_pmu.sample()
            self.assertIsNone(empty_snap["measured_ddr4_gbps"])
            self.assertIsNone(empty_snap["cpu_pkg_w"])
            eacces_pmu.close()

    def test_proc_stat_meminfo_vmswap_alarm_and_schedstat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc_root = pathlib.Path(tmp) / "proc"
            proc_root.mkdir()
            (proc_root / "stat").write_text(
                "cpu  1000 0 200 8800 0 0 0 0 0 0\ncpu0 500 0 100 4400 0 0 0 0 0 0\n",
                encoding="utf-8",
            )
            (proc_root / "meminfo").write_text(
                "MemTotal:       32600000 kB\n"
                "MemAvailable:   14000000 kB\n"
                "SwapTotal:       8000000 kB\n"
                "SwapFree:        7998000 kB\n",
                encoding="utf-8",
            )
            pid_dir = proc_root / "4242"
            pid_dir.mkdir()
            (pid_dir / "comm").write_text("llama-server\n", encoding="utf-8")
            (pid_dir / "status").write_text("Name:\tllama-server\nVmRSS:\t12000000 kB\nVmSwap:\t   4096 kB\n", encoding="utf-8")
            (pid_dir / "schedstat").write_text("10000000 2000000 100\n", encoding="utf-8")

            cpu_state: dict[str, tuple[int, int]] = {}
            sched_state: dict[str, tuple[int, int]] = {}
            s1 = sample_host_linux(proc_root=proc_root, cpu_state=cpu_state, sched_state=sched_state)
            self.assertTrue(s1["available"])
            self.assertEqual(s1["target_pid"], 4242)
            self.assertEqual(s1["target_comm"], "llama-server")
            self.assertEqual(s1["vm_swap_kb"], 4096)
            self.assertTrue(s1["swap_thrash_alarm"])

            # Update /proc/stat (+800 active, +200 idle => 80.0% CPU) and schedstat (+900ms run, +100ms wait => 10.0% wait)
            (proc_root / "stat").write_text(
                "cpu  1600 0 400 9000 0 0 0 0 0 0\n",
                encoding="utf-8",
            )
            (pid_dir / "schedstat").write_text("910000000 102000000 350\n", encoding="utf-8")
            s2 = sample_host_linux(proc_root=proc_root, cpu_state=cpu_state, sched_state=sched_state)
            self.assertAlmostEqual(s2["cpu_util_pct"], 80.0, places=1)
            self.assertAlmostEqual(s2["cpu_sched_wait_pct"], 10.0, places=1)

            # Verify LiveTelemetryCollector surfaces SWAP_THRASH_ALARM when VmSwap > 0 kB
            collector = LiveTelemetryCollector(
                endpoint_url=DEFAULT_ENDPOINT_URL,
                proc_root=proc_root,
                http_get=lambda _u, _t: "llamacpp:predicted_tokens_seconds 25.0\n",
                gpu_sampler=lambda: {"available": True, "name": "Quadro P1000", "vram_used_mib": 3200.0, "vram_total_mib": 4031.0},
                host_sampler=lambda _pid: s2,
                enable_pmu=False,
            )
            frame = collector.next_frame()
            self.assertEqual(frame.bottleneck_code, "SWAP_THRASH_ALARM")
            self.assertEqual(frame.bus_limits.swap_used_kb, 4096)
            collector.close()


class TestBottleneckAndLiveIntegration(unittest.TestCase):
    def test_bottleneck_priority_matrix(self) -> None:
        bd = build_latency_breakdown(tok_s_decode=20.0, ram_bw_pct=80.0, vram_bw_pct=40.0)
        code_swap, _, _ = classify_bottleneck(
            bus_limits=BusLimits(swap_used_kb=128, thermal_throttled=True, vram_total_mib=4031, vram_used_mib=4000),
            latency_breakdown=bd,
            kv_cache_pct=95.0,
            requests_running=1,
            tok_s_decode=15.0,
            roof_tok_s=33.4,
            roof_pct=44.9,
        )
        self.assertEqual(code_swap, "SWAP_THRASH_ALARM")

        code_therm, _, _ = classify_bottleneck(
            bus_limits=BusLimits(swap_used_kb=0, thermal_throttled=True, temp_c=94.0, throttle_reasons="HW_THERMAL"),
            latency_breakdown=bd,
            kv_cache_pct=40.0,
            requests_running=1,
            tok_s_decode=20.0,
            roof_tok_s=33.4,
            roof_pct=59.9,
        )
        self.assertEqual(code_therm, "THERMAL_THROTTLE")

        code_vram, _, _ = classify_bottleneck(
            bus_limits=BusLimits(vram_total_mib=4031.0, vram_used_mib=3920.0),
            latency_breakdown=bd,
            kv_cache_pct=40.0,
            requests_running=1,
            tok_s_decode=20.0,
            roof_tok_s=33.4,
            roof_pct=59.9,
        )
        self.assertEqual(code_vram, "VRAM_PRESSURE")

        code_idle, _, _ = classify_bottleneck(
            bus_limits=BusLimits(),
            latency_breakdown=LatencyBreakdown(),
            kv_cache_pct=0.0,
            requests_running=0,
            tok_s_decode=0.0,
            roof_tok_s=33.4,
            roof_pct=0.0,
        )
        self.assertEqual(code_idle, "IDLE")
        self.assertIn(code_swap, BOTTLENECK_CODES)

    def test_collector_fuses_pmu_nvml_and_prometheus_sensors(self) -> None:
        class _StubPmu(LinuxPmuSampler):
            def __init__(self) -> None:
                super().__init__(sys_pmu_root="/nonexistent")

            def sample(self) -> dict:
                return {
                    "imc_available": True,
                    "rapl_available": True,
                    "measured_ddr4_gbps": 31.2,
                    "cpu_pkg_w": 24.0,
                    "dram_w": 3.0,
                }

        prom_payload = (
            "llamacpp:predicted_tokens_seconds 27.0\n"
            "llamacpp:prompt_tokens_seconds 140.0\n"
            "llamacpp:kv_cache_usage_ratio 0.5\n"
            "llamacpp:requests_processing 1\n"
            'orion_layer_op_ms{op="moe_cpu"} 22.0\n'
            'orion_layer_op_ms{op="attn_kv"} 6.0\n'
            'orion_layer_op_ms{op="gpu_idle"} 4.0\n'
            "orion_moe_cache_hit_ratio 0.88\n"
            "orion_moe_unique_experts_per_step 4.2\n"
        )
        collector = LiveTelemetryCollector(
            endpoint_url=DEFAULT_ENDPOINT_URL,
            pmu_sampler=_StubPmu(),
            http_get=lambda url, _t: prom_payload if url.endswith("/metrics") else "[]",
            gpu_sampler=lambda: {
                "available": True,
                "name": "Quadro P1000",
                "gpu_util_pct": 70.0,
                "vram_bw_pct": 58.0,
                "vram_used_mib": 3500.0,
                "vram_total_mib": 4031.0,
                "temp_c": 68.0,
                "power_w": None,
                "power_limit_w": None,
                "thermal_throttled": False,
                "throttle_reasons": "None",
                "measured_pcie_gbps": 2.1,
            },
            host_sampler=lambda _pid: {
                "available": True,
                "cpu_util_pct": 85.0,
                "ram_used_mib": 16000.0,
                "ram_total_mib": 31836.0,
                "vm_swap_kb": 0,
                "cpu_sched_wait_pct": 1.2,
            },
        )
        frame = collector.next_frame()
        self.assertEqual(frame.sensor_badges["ddr4"], "IMC")
        self.assertEqual(frame.sensor_badges["power"], "RAPL")
        self.assertEqual(frame.sensor_badges["pcie"], "NVML")
        self.assertEqual(frame.sensor_badges["ops"], "CUDA-EV")
        # 27 W / 27 tok/s = 1.0 J/tok and 1.0 tok/s/W
        self.assertAlmostEqual(frame.joules_per_tok, 1.0, places=2)
        self.assertAlmostEqual(frame.tok_s_per_watt, 1.0, places=2)
        self.assertAlmostEqual(frame.gpu_idle_ms, 4.0, places=2)
        self.assertAlmostEqual(frame.moe_cache_hit_pct, 88.0, places=1)
        self.assertAlmostEqual(frame.moe_unique_experts_per_step, 4.2, places=2)
        self.assertEqual([s["stage"] for s in frame.stages], [1, 2, 3, 4, 5, 6])
        collector.close()


class TestDemoSimulatorTuiAndWebServer(unittest.TestCase):
    def test_demo_simulator_calibration_and_tui_width(self) -> None:
        sim = DemoTelemetrySimulator(interval_s=1.0, base_timestamp=1732888800.0)
        f0 = sim.next_frame()
        self.assertEqual(f0.source_mode, "demo")
        self.assertAlmostEqual(f0.tok_s_decode, 28.8, places=2)
        self.assertAlmostEqual(f0.roof_tok_s, 33.4, places=2)
        self.assertAlmostEqual(f0.bus_limits.ram_bw_pct, 89.0, places=1)
        self.assertAlmostEqual(f0.bus_limits.vram_bw_pct, 62.0, places=1)
        self.assertAlmostEqual(f0.bus_limits.pcie_bw_pct, 18.0, places=1)
        self.assertEqual(f0.bus_limits.swap_used_kb, 0)
        self.assertAlmostEqual(f0.latency_breakdown.explained_pct, 95.0, places=1)
        self.assertEqual(f0.bottleneck_code, "DDR4_MOE_LIMIT")
        self.assertEqual([s["stage"] for s in f0.stages], [1, 2, 3, 4, 5, 6])
        self.assertGreater(f0.latency_breakdown.total_mb_per_tok, 900.0)
        self.assertGreater(f0.latency_breakdown.ideal_total_ms, 20.0)

        f1 = sim.next_frame()
        self.assertEqual(len(f1.history_tok_s), 2)

        tui_plain = render_tui_frame(f1, width=72, color=False)
        self.assertNotIn("\u2014", tui_plain)
        self.assertNotIn("\u2013", tui_plain)
        self.assertIn("DDR4_MOE_LIMIT", tui_plain)
        self.assertIn("Next Win:", tui_plain)
        self.assertIn("[IMC]", tui_plain)
        self.assertIn("MB/t", tui_plain)
        # Sequential Stage 1..6 headers and zero L1..L5 stage collisions
        positions = [tui_plain.index(f"[Stage {idx}]") for idx in range(1, 7)]
        self.assertEqual(positions, sorted(positions))
        for bad_tok in ("L3 MoE", "L3 Attn", "L4 Kernel", "L5 Spec", "L4="):
            self.assertNotIn(bad_tok, tui_plain)
        for line in tui_plain.splitlines():
            self.assertLessEqual(len(line), 74, f"TUI line exceeded 74 cols: {line!r}")

        buf = io.StringIO()
        rc = run_live_tui(sim, once=True, json_stream=True, stream=buf)
        self.assertEqual(rc, 0)
        parsed_line = json.loads(buf.getvalue().strip())
        self.assertEqual(parsed_line["source_mode"], "demo")
        self.assertEqual(len(parsed_line["stages"]), 6)

    def test_cp1252_stdout_auto_ascii_fallback_without_unicode_error(self) -> None:
        sim = DemoTelemetrySimulator(interval_s=1.0, base_timestamp=1732888800.0)
        f0 = sim.next_frame()
        f1 = sim.next_frame()

        ascii_direct = render_tui_frame(f1, width=72, color=False, ascii_only=True)
        self.assertTrue(all(ord(ch) < 128 for ch in ascii_direct))
        for line in ascii_direct.splitlines():
            self.assertLessEqual(len(line), 74, f"ASCII TUI line exceeded 74 cols: {line!r}")

        raw_bytes = io.BytesIO()
        cp1252_out = io.TextIOWrapper(raw_bytes, encoding="cp1252", errors="strict")
        rc = run_live_tui(sim, once=True, no_color=True, width=72, stream=cp1252_out)
        self.assertEqual(rc, 0)
        cp1252_out.flush()
        decoded = raw_bytes.getvalue().decode("cp1252", errors="strict")
        self.assertIn("ROOFLAB LIVE [DEMO]", decoded)
        self.assertIn("[Stage 1]", decoded)
        self.assertIn("[Stage 6]", decoded)
        self.assertIn("DDR4_MOE_LIMIT", decoded)
        self.assertTrue(all(ord(ch) < 128 for ch in decoded))
        for line in decoded.splitlines():
            self.assertLessEqual(len(line), 74, f"cp1252 line exceeded 74 cols: {line!r}")
        cp1252_out.detach()

        # Even if a custom stream advertises utf-8 but rejects a non-ASCII frame glyph, fallback succeeds
        class _SelectiveStream:
            encoding = "utf-8"

            def __init__(self) -> None:
                self.chunks: list[str] = []

            def isatty(self) -> bool:
                return False

            def write(self, text: str) -> int:
                if any(ord(ch) >= 128 for ch in text):
                    raise UnicodeEncodeError("cp1252", text, 0, 1, "mock reject")
                self.chunks.append(text)
                return len(text)

            def flush(self) -> None:
                return None

        sel = _SelectiveStream()
        f_bad = DemoTelemetrySimulator(interval_s=1.0).next_frame()
        rc_fallback = run_live_tui(
            type("_FixedSim", (), {"next_frame": staticmethod(lambda: f_bad)})(),
            once=True,
            no_color=True,
            stream=sel,
        )
        self.assertEqual(rc_fallback, 0)
        joined = "".join(sel.chunks)
        self.assertIn("ROOFLAB LIVE [DEMO]", joined)
        self.assertIn("+---", joined)
        self.assertGreater(len(f0.stages), 0)

    def test_web_dashboard_http_api_and_sse_stream_on_ephemeral_port(self) -> None:
        html_doc = build_web_dashboard_html()
        self.assertNotIn("\u2014", html_doc)
        self.assertNotIn("\u2013", html_doc)
        self.assertNotIn("http://", html_doc.lower())
        self.assertNotIn("https://", html_doc.lower())
        stage_pos = [html_doc.index(f"[Stage {idx}]") for idx in range(1, 7)]
        self.assertEqual(stage_pos, sorted(stage_pos))
        for bad_tok in ("L3 MoE", "L3 Attn", "L4 Kernel", "L5 Spec"):
            self.assertNotIn(bad_tok, html_doc)

        sim = DemoTelemetrySimulator(interval_s=0.1, base_timestamp=1732888800.0)
        srv = create_live_web_server(sim, host="127.0.0.1", port=0, interval_s=0.1)
        port = srv.server_address[1]
        thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{port}"

            # 1. GET /
            with urllib.request.urlopen(f"{base}/", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                csp = resp.headers.get("Content-Security-Policy", "")
                self.assertIn("default-src 'none'", csp)
                self.assertEqual(resp.headers.get("X-Content-Type-Options"), "nosniff")
                body = resp.read().decode("utf-8")
                self.assertIn("<!DOCTYPE html>", body)
                self.assertIn("tpsChart", body)
                self.assertNotIn("http://", body.lower())
                self.assertNotIn("https://", body.lower())

            # 2. GET /api/frame
            with urllib.request.urlopen(f"{base}/api/frame", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                frame_json = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(frame_json["source_mode"], "demo")
                self.assertEqual(frame_json["active_model"], "gemma4-26b-a4b-q4km-mtp")
                self.assertIn("bus_limits", frame_json)
                self.assertIn("latency_breakdown", frame_json)
                self.assertIn("sensor_badges", frame_json)

            # 3. GET /api/stream (SSE)
            with urllib.request.urlopen(f"{base}/api/stream", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
                first_line = resp.readline().decode("utf-8").strip()
                self.assertTrue(first_line.startswith("data: "), msg=f"Unexpected SSE line: {first_line!r}")
                sse_payload = json.loads(first_line[len("data: ") :])
                self.assertEqual(sse_payload["source_mode"], "demo")
                self.assertEqual(len(sse_payload["latency_breakdown"]["components"]), 5)

            # 4. GET /missing -> 404 with security headers
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(f"{base}/missing", timeout=2.0)
            self.assertEqual(ctx.exception.code, 404)
            self.assertEqual(ctx.exception.headers.get("X-Content-Type-Options"), "nosniff")
            ctx.exception.close()
        finally:
            srv.shutdown_live()
            thread.join(timeout=2.0)

    def test_zero_numpy_subprocess_execution(self) -> None:
        script = (
            "import json, sys\n"
            "sys.modules['numpy'] = None\n"
            "from rooflab.live_monitor import main_live\n"
            "rc1 = main_live(['--demo', '--once', '--no-color'])\n"
            "assert rc1 == 0\n"
            "rc2 = main_live(['--demo', '--once', '--json-stream'])\n"
            "assert rc2 == 0\n"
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
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        lines = proc.stdout.splitlines()
        last_json = json.loads(lines[-1])
        self.assertEqual(last_json["source_mode"], "demo")
        self.assertEqual(last_json["bottleneck_code"], "DDR4_MOE_LIMIT")

    def test_telemetry_sampler_and_clean_vs_confounded_correlation(self) -> None:
        import time
        from pathlib import Path

        from rooflab import cli
        from rooflab.live_monitor import TelemetrySampler, correlate_telemetry
        from rooflab.stats_gate import analyze_paired_ab

        # 1. Offline mocked TelemetrySampler background capture (no GPU needed)
        tick = {"t": 0.0, "seq": 0}

        def _fake_clock() -> float:
            tick["t"] += 0.055
            return tick["t"]

        def _fake_sample() -> dict[str, Any]:
            tick["seq"] += 1
            return {
                "temp_c": 62.0 + 0.1 * tick["seq"],
                "power_w": 240.0,
                "clk_sm_mhz": 1875.0,
                "clk_mem_mhz": 9751.0,
                "clk_mem_max_mhz": 9751.0,
                "pstate": 0,
                "throttle_reasons": "None",
                "thermal_throttled": False,
                "pcie_link_width": 16,
                "pcie_link_width_max": 16,
                "pcie_tx_mbps": 120.0,
                "pcie_rx_mbps": 90.0,
                "vram_used_mib": 14500.0,
                "vm_swap_kb": 0,
            }

        with TelemetrySampler(interval_ms=20.0, sample_fn=_fake_sample, clock_fn=_fake_clock) as ts:
            deadline = time.monotonic() + 1.5
            while len(ts.samples) < 3 and time.monotonic() < deadline:
                time.sleep(0.01)
        captured = ts.samples
        self.assertGreaterEqual(len(captured), 2)
        for req_k in (
            "t_ms",
            "temp_c",
            "power_w",
            "clk_sm_mhz",
            "clk_mem_mhz",
            "pstate",
            "throttle_reasons",
            "pcie_link_width",
            "pcie_tx_mbps",
            "pcie_rx_mbps",
            "vram_used_mib",
            "vm_swap_kb",
        ):
            self.assertIn(req_k, captured[0])

        # 2. Clean gain scenario: 20% faster ON with stable SM clock & low steady temp -> no confound
        clean_samples = [
            {
                "t_ms": float(i * 50),
                "temp_c": 64.0 + (0.05 if i % 2 else 0.0),
                "power_w": 250.0,
                "clk_sm_mhz": 1875.0 + (2.0 if i % 2 == 0 else -2.0),
                "clk_mem_mhz": 9751.0,
                "clk_mem_max_mhz": 9751.0,
                "pstate": 0,
                "throttle_reasons": "None",
                "thermal_throttled": False,
                "pcie_link_width": 16,
                "pcie_link_width_max": 16,
                "vram_used_mib": 15000.0,
                "vm_swap_kb": 0,
            }
            for i in range(16)
        ]
        clean_lats = [1000.0, 800.0, 802.0, 1002.0, 801.0, 998.0, 999.0, 799.0]
        clean_arms = ["off", "on", "on", "off", "on", "off", "off", "on"]
        c_clean = correlate_telemetry(clean_lats, clean_samples, arm_labels=clean_arms, higher_is_better=False)
        self.assertTrue(c_clean["available"])
        self.assertFalse(c_clean["confound_warning"])
        self.assertAlmostEqual(c_clean["raw_gain_pct"], 19.91, delta=0.5)
        self.assertAlmostEqual(c_clean["clock_adjusted_gain_pct"], 19.91, delta=0.8)
        self.assertEqual(c_clean["recommendations"], [])

        # 3. Confounded scenario: thermal throttle + SM clock drop from 1920 -> 1480 MHz + x4 PCIe + P2 clamp + L2 cliff
        conf_samples = []
        conf_lats = []
        conf_arms = []
        # Pair 0..3: OFF happens at hot throttled state (or gradual cool->hot sag across sequential samples)
        clks = [1920.0, 1890.0, 1780.0, 1710.0, 1620.0, 1550.0, 1490.0, 1450.0]
        temps = [56.0, 61.0, 68.0, 74.0, 79.0, 83.0, 86.0, 88.0]
        arms = ["on", "on", "on", "on", "off", "off", "off", "off"]
        for i, (ck, tp, ar) in enumerate(zip(clks, temps, arms)):
            # Pure clock/thermal effect: latency scales inversely with SM clock, ZERO real optimization gain!
            lat = 1000.0 * (1920.0 / ck)
            conf_lats.append(lat)
            conf_arms.append(ar)
            conf_samples.append(
                {
                    "t_ms": float(i * 100 + 50),
                    "temp_c": tp,
                    "power_w": 345.0,
                    "clk_sm_mhz": ck,
                    "clk_mem_mhz": 9501.0,
                    "clk_mem_max_mhz": 9751.0,
                    "pstate": 2,
                    "throttle_reasons": "SW_THERMAL" if tp >= 80.0 else "None",
                    "thermal_throttled": tp >= 80.0,
                    "pcie_link_width": 4,
                    "pcie_link_width_max": 16,
                    "pcie_tx_mbps": 240.0,
                    "pcie_rx_mbps": 180.0,
                    "vram_used_mib": 16500.0,
                    "vm_swap_kb": 0,
                }
            )
        c_conf = correlate_telemetry(
            conf_lats,
            conf_samples,
            arm_labels=conf_arms,
            higher_is_better=False,
            l2_cliff_mb=6.0,
            working_set_mb=16.0,
        )
        self.assertTrue(c_conf["confound_warning"])
        self.assertGreater(c_conf["raw_gain_pct"], 10.0)
        self.assertLess(abs(c_conf["clock_adjusted_gain_pct"]), 5.0)
        self.assertLess(c_conf["correlations"]["clk_sm_mhz_r"], -0.8)
        self.assertGreater(c_conf["correlations"]["temp_c_r"], 0.8)
        rec_codes = {r["code"] for r in c_conf["recommendations"]}
        self.assertIn("PCIE_DOWNSIZE_ENABLE_BS_ARGMAX", rec_codes)
        self.assertIn("P2_MEM_CLOCK_CLAMP", rec_codes)
        self.assertIn("POWER_OR_THERMAL_THROTTLE", rec_codes)
        self.assertIn("L2_CLIFF_SHRINK_TILE", rec_codes)

        # 4. analyze_paired_ab & `rooflab stats ab --telemetry-log` integration
        ab_res = analyze_paired_ab(
            [1000.0, 1002.0, 999.0, 1001.0],
            [800.0, 801.0, 799.0, 800.0],
            higher_is_better=False,
            pair_orders=["AB", "BA", "BA", "AB"],
            telemetry_samples=clean_samples,
        )
        self.assertIsNotNone(ab_res.telemetry_correlation)
        self.assertFalse(ab_res.telemetry_correlation["confound_warning"])

        with tempfile.TemporaryDirectory() as td:
            tlog = Path(td) / "tel.json"
            tlog.write_text(json.dumps({"samples": clean_samples}), encoding="utf-8")
            import io
            from contextlib import redirect_stdout

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main([
                    "stats",
                    "ab",
                    "--off",
                    "1000,1002,999,1001",
                    "--on",
                    "800,801,799,800",
                    "--orders",
                    "AB,BA,BA,AB",
                    "--lower-is-better",
                    "--telemetry-log",
                    str(tlog),
                ])
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertIn("telemetry_correlation", parsed)
            self.assertFalse(parsed["telemetry_correlation"]["confound_warning"])

        # 5. Idle-to-boost startup ramp (210->1980 MHz, P8->P2) + parametric sweep must not fire false throttle
        ramp_samples = [
            {
                "t_ms": 10.0,
                "temp_c": 34.0,
                "power_w": 32.8,
                "clk_sm_mhz": 210.0,
                "clk_mem_mhz": 405.0,
                "clk_mem_max_mhz": 9751.0,
                "pstate": 8,
                "throttle_reasons": "None",
                "thermal_throttled": False,
                "pcie_link_width": 4,
                "pcie_link_width_max": 16,
                "vm_swap_kb": 0,
            },
            {
                "t_ms": 100.0,
                "temp_c": 37.0,
                "power_w": 110.0,
                "clk_sm_mhz": 1980.0,
                "clk_mem_mhz": 9501.0,
                "clk_mem_max_mhz": 9751.0,
                "pstate": 2,
                "throttle_reasons": "None",
                "thermal_throttled": False,
                "pcie_link_width": 4,
                "pcie_link_width_max": 16,
                "vm_swap_kb": 0,
            },
        ]
        sweep_lats = [
            {"latency_us": 480.0, "t_start_ms": 50.0, "t_end_ms": 70.0},
            {"latency_us": 520.0, "t_start_ms": 70.0, "t_end_ms": 90.0},
            {"latency_us": 1190.0, "t_start_ms": 90.0, "t_end_ms": 110.0},
            {"latency_us": 1210.0, "t_start_ms": 110.0, "t_end_ms": 130.0},
        ]
        c_ramp = correlate_telemetry(
            sweep_lats,
            ramp_samples,
            higher_is_better=False,
            l2_cliff_mb=9.745,
            working_set_mb=256.0,
            parametric_sweep=True,
        )
        self.assertFalse(c_ramp["confound_warning"])
        ramp_codes = {r["code"] for r in c_ramp["recommendations"]}
        self.assertNotIn("POWER_OR_THERMAL_THROTTLE", ramp_codes)
        self.assertIn("P2_MEM_CLOCK_CLAMP", ramp_codes)
        p2_rec = [r for r in c_ramp["recommendations"] if r["code"] == "P2_MEM_CLOCK_CLAMP"][0]
        self.assertIn("9501/", p2_rec["signal"])

    def test_ols_covariates_no_zero_dof_false_confound_on_two_scalar_arms(self) -> None:
        from rooflab.engine_compare import aggregate_engine_reports
        from rooflab.live_monitor import correlate_telemetry

        # Reproduces Bonus A (#1458/#1459): 2 scalar arm summaries (len=1/arm -> n=2, 0 DoF)
        # with benign 0.35% clock wiggle (2750.2 vs 2760.0 MHz) must NOT collapse gain to 0.0%
        # or fire a false VOID_CONFOUND.
        samples = [
            {"t_ms": 0.0, "temp_c": 41.0, "clk_sm_mhz": 2750.2, "power_w": 220.0, "vm_swap_kb": 0},
            {"t_ms": 100.0, "temp_c": 41.5, "clk_sm_mhz": 2750.2, "power_w": 221.0, "vm_swap_kb": 0},
            {"t_ms": 500.0, "temp_c": 42.0, "clk_sm_mhz": 2760.0, "power_w": 230.0, "vm_swap_kb": 0},
            {"t_ms": 600.0, "temp_c": 42.5, "clk_sm_mhz": 2760.0, "power_w": 231.0, "vm_swap_kb": 0},
        ]
        corr = correlate_telemetry(
            [
                {"value": 152.56, "t_start_ms": 0.0, "t_end_ms": 100.0},
                {"value": 247.82, "t_start_ms": 500.0, "t_end_ms": 600.0},
            ],
            samples,
            arm_labels=["OFF", "ON"],
            higher_is_better=True,
        )
        self.assertFalse(corr["confound_warning"])
        self.assertEqual(corr["ols_adjustment"]["predictors"], [])
        self.assertFalse(corr["ols_adjustment"]["within_arm_ols"])
        self.assertEqual(corr["ols_adjustment"]["r2_explained"], 0.0)
        self.assertAlmostEqual(corr["clock_adjusted_gain_pct"], corr["raw_gain_pct"], places=2)
        self.assertGreater(corr["clock_adjusted_gain_pct"], 60.0)

        rep = aggregate_engine_reports(
            [
                {"engine": "stock", "tps": 152.56, "t_start_ms": 0.0, "t_end_ms": 100.0, "outputs": ["ok"]},
                {"engine": "orion", "tps": 247.82, "t_start_ms": 500.0, "t_end_ms": 600.0, "outputs": ["ok"]},
            ],
            baseline_engine="stock",
            telemetry_samples=samples,
        )
        self.assertEqual(rep["verdict"], "PASS")
        self.assertFalse(rep["confound_warning"])
        self.assertEqual(rep["winner"], "orion")
        orion_row = [e for e in rep["engines"] if e["engine"] == "orion"][0]
        self.assertGreater(orion_row["clock_adjusted_gain_pct"], 60.0)

        # Single-arm with n < 4 also refuses to overfit covariates
        c_small = correlate_telemetry(
            [100.0, 102.0, 104.0],
            [
                {"t_ms": 0.0, "temp_c": 40.0, "clk_sm_mhz": 2750.0, "power_w": 200.0, "vm_swap_kb": 0},
                {"t_ms": 100.0, "temp_c": 41.0, "clk_sm_mhz": 2755.0, "power_w": 200.0, "vm_swap_kb": 0},
                {"t_ms": 200.0, "temp_c": 42.0, "clk_sm_mhz": 2760.0, "power_w": 200.0, "vm_swap_kb": 0},
            ],
        )
        self.assertEqual(c_small["ols_adjustment"]["predictors"], [])
        self.assertEqual(c_small["ols_adjustment"]["r2_explained"], 0.0)


if __name__ == "__main__":
    unittest.main()
