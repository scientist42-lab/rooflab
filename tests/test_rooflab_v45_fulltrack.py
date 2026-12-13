"""Comprehensive unit tests for rooflab v4.5 full-track physical limit & measurement VOID laws."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from rooflab.bubble_trace import (
    TraceEvent,
    check_trace_bytes_integrity,
    effective_sparse_op_bytes,
    is_sparse_table_op,
)
from rooflab.cli import main as cli_main
from rooflab.compare import compare_runs
from rooflab.discover import run_discover
from rooflab.doctor import run_doctor
from rooflab.hw_arch_probe import (
    compute_wire_peak_gbps,
    parse_active_nvml_csv,
    parse_hw_arch_probe_output,
)
from rooflab.layer_model import analyze_layer_xray
from rooflab.perf_gate import (
    build_runpod_ncu_nsys_plan,
    calibrate_gtimer_3point,
    parse_ncu_graph_csv,
)


class TestRooflabV45FullTrack(unittest.TestCase):
    # --- S1: Doctor idle-P8, Ampere+ GDDR6X Field-82, PCIe AER ---
    def test_doctor_idle_p8_and_gddr6x_field82_warn(self) -> None:
        host = {
            "system": "Linux",
            "ram_total_mib": 65536,
            "ram_available_mib": 48000,
            "rlimit_core": (0, 0),
            "gpus": [
                {
                    "vendor": "NVIDIA",
                    "name": "NVIDIA GeForce RTX 3090",
                    "vram_total_mib": 24576,
                    "vram_used_mib": 120,
                    "pci_bus_id": "0000:08:00.0",
                }
            ],
            "pcie_aer": {"0": {"correctable": 3, "nonfatal": 0, "fatal": 0}},
        }
        nvml = {
            "available": True,
            "name": "NVIDIA GeForce RTX 3090",
            "pstate": 8,
            "pstate_label": "P8",
            "cc_major": 8,
            "memory_temp_c": None,
            "mem_clock_mhz": 405,
            "max_mem_clock_mhz": 9751,
            "sm_clock_mhz": 210,
            "max_sm_clock_mhz": 2100,
            "power_limit_w": 350.0,
            "default_power_limit_w": 350.0,
            "pcie_gen": 3,
            "pcie_max_gen": 4,
            "pcie_width": 4,
            "pcie_max_width": 16,
            "vram_total_mib": 24576,
            "vram_used_mib": 120,
            "mem_clock_drop_detected": None,
        }
        rep = run_doctor(host_info=host, nvml_info=nvml)
        by_id = {c["id"]: c for c in rep["checks"]}
        # Idle P8 and unavailable Ampere+ Field-82 must never emit vacuous PASS; status is UNKNOWN with actionable detail.
        self.assertEqual(by_id["nvidia_gpu0_p2_clamp"]["status"], "UNKNOWN")
        self.assertIn("unverified", by_id["nvidia_gpu0_p2_clamp"]["measured"].lower())
        self.assertEqual(by_id["nvidia_gpu0_memory_temp"]["status"], "UNKNOWN")
        self.assertIn("probe failed", by_id["nvidia_gpu0_memory_temp"]["measured"].lower())
        self.assertEqual(by_id["nvidia_gpu0_pcie_aer"]["status"], "WARN")
        self.assertIn("correctable=3", by_id["nvidia_gpu0_pcie_aer"]["measured"])

    def test_doctor_pcie_aer_fatal_fails(self) -> None:
        host = {
            "system": "Linux",
            "ram_total_mib": 65536,
            "ram_available_mib": 48000,
            "rlimit_core": (0, 0),
            "gpus": [{"vendor": "NVIDIA", "name": "RTX 3090", "pci_bus_id": "0000:08:00.0"}],
            "pcie_aer": {"0": {"correctable": 0, "nonfatal": 1, "fatal": 0}},
        }
        rep = run_doctor(host_info=host, nvml_info={"available": True, "pstate": "P2", "mem_clock_mhz": 9501, "max_mem_clock_mhz": 9751})
        by_id = {c["id"]: c for c in rep["checks"]}
        self.assertEqual(by_id["nvidia_gpu0_pcie_aer"]["status"], "FAIL")

    # --- S2: 3D Controller Deep Probe + 4-Tier BW + Active NVML ---
    def test_hw_arch_probe_wire_peak_and_parse(self) -> None:
        self.assertAlmostEqual(compute_wire_peak_gbps(384, 9501.0), 912.096, places=2)
        self.assertAlmostEqual(compute_wire_peak_gbps(384, 9751.0), 936.096, places=2)

        idle_nvml = parse_active_nvml_csv(["P8, 405 MHz, 9751 MHz, 210 MHz, 22.0 W, 38, 1, 4, 0x1"])
        self.assertFalse(idle_nvml["active_load_verified"])
        self.assertEqual(idle_nvml["void_reason"], "TELEMETRY_MISSED_LOAD_IDLE_ONLY")

        sample_stdout = """
DEVICE: NVIDIA GeForce RTX 3090 | SMs=82 L2=6.0 MiB persistL2Max=4.12 MiB bus=384bit memClk=9751MHz copyEngines=2 smem/SM=100KB
ld.ca   (L1+L2 cached): 881.16 GB/s
ld.cs   (streaming)   : 878.88 GB/s
__ldg   (RO texture)  : 881.38 GB/s
cp.async.cg (16B)     : 883.61 GB/s
50%R/50%W (STREAM)    : 828.72 GB/s
streams= 1            : 843.00 GB/s
streams= 64           : 836.20 GB/s
ws= 2048 KiB          : 7710.00 GB/s
Default (no pin): 100 us | L2 Pinned: 99.28 us | delta +0.72%
unique_addrs= 1: 1068.50 us
unique_addrs= 65536: 3.55 us
grid= 82 (1.0 waves)  : 689.80 GB/s
grid= 246 (3.0 waves) : 769.60 GB/s
40L Serial Graph: 588.90 us | Parallel 2-Stream Graph: 440.90 us | speedup +25.10%
Q4_0 bit-unpack (dp4a): 49820.0 GB/s
IQ4_XS cmem-LUT       : 361.7 GB/s
"""
        nvml_active = ["P2, 9501 MHz, 9751 MHz, 1995 MHz, 178.0 W, 52, 3, 4, 0x0"]
        parsed = parse_hw_arch_probe_output(sample_stdout, nvml_lines=nvml_active)
        bt = parsed["bandwidth_tiers"]
        self.assertAlmostEqual(bt["wire_peak_gbps"], 912.1, places=1)
        self.assertAlmostEqual(bt["read_only_gbps"], 883.61, places=2)
        self.assertAlmostEqual(bt["stream_rw_gbps"], 828.72, places=2)
        self.assertTrue(bt["p2_clamped"])
        self.assertAlmostEqual(parsed["parallel_roads"]["saved_us"], 148.0, places=1)
        self.assertAlmostEqual(parsed["sm_quant_alu_gbps"]["iq4_xs_cmem_lut"], 361.7, places=1)

    # --- S3: Full-Track Limit / Abstand + LoopLM + ctx=0 mirage ---
    def test_xray_full_track_limit_and_looplm(self) -> None:
        model = {
            "name": "Inkling-2-Mini-Loop3",
            "n_layers": 24,
            "n_embd": 2048,
            "n_head": 16,
            "n_head_kv": 4,
            "vocab_size": 151936,
            "tied_embeddings": False,
            "loop_count": 3,
            "loop_start": 6,
            "loop_end": 18,
            "loop_extra_shared_mib": 400.0,
            "loop_extra_expert_mib": 1400.0,
            "active_weight_mib": 3592.0,
            "total_weight_mib": 6500.0,
            "shared_weight_mib": 1200.0,
            "expert_weight_mib": 4800.0,
            "embed_lm_head_mib": 500.0,
            "is_moe": True,
            "n_expert": 64,
            "n_expert_used": 6,
            "quant": "Q4_K_M",
            "context_len": 128,
        }
        rep = analyze_layer_xray(model, "rtx3090", measured_tok_s=155.0)
        ft = rep.full_track_limit
        self.assertIsNotNone(ft)
        self.assertIn("physical_limit_tps", ft)
        self.assertIn("pct_of_limit", ft)
        self.assertIn("abstand_tps", ft)
        self.assertIn("abstand_us", ft)
        self.assertGreater(ft["physical_limit_tps"], 200.0)
        self.assertTrue(ft.get("ctx_0_mirage_warning"))
        self.assertAlmostEqual(ft["active_weight_mib"], 3592.0, places=1)
        self.assertEqual(ft["loop_count"], 3)

    # --- S4: Fused SET_ROWS / GET_ROWS sparse cap + two-sided VOID ---
    def test_bubble_trace_fused_set_rows_and_overcount_void(self) -> None:
        ev_fused_set = TraceEvent(
            op_idx=10,
            op_name="k_cache_set",
            op_type="FUSED:RMS_NORM->SET_ROWS",
            backend="gpu",
            start_us=0.0,
            end_us=5.0,
            host_start_us=0.0,
            host_end_us=5.0,
            bytes_read=30_600_000,
            bytes_written=30_600_000,
        )
        self.assertTrue(is_sparse_table_op(ev_fused_set))
        eff_r, eff_w = effective_sparse_op_bytes(ev_fused_set, batch_size=1)
        self.assertLessEqual(eff_r, 16384.0)
        self.assertLessEqual(eff_w, 16384.0)

        ev_fused_get = TraceEvent(
            op_idx=1,
            op_name="embd_lookup",
            op_type="FUSED:GET_ROWS->SCALE",
            backend="gpu",
            start_us=0.0,
            end_us=3.0,
            host_start_us=0.0,
            host_end_us=3.0,
            bytes_read=540_000_000,
            bytes_written=8192,
        )
        self.assertTrue(is_sparse_table_op(ev_fused_get))
        gr, gw = effective_sparse_op_bytes(ev_fused_get, batch_size=1)
        self.assertLessEqual(gr, 16384.0)
        self.assertEqual(gw, 8192.0)

        over = check_trace_bytes_integrity(4_500_000_000, 3_600_000_000)
        self.assertTrue(over["trace_bytes_overcount_warning"])
        self.assertTrue(over["trace_bytes_void"])
        self.assertEqual(over["status"], "OVERCOUNT_WARNING")

        under = check_trace_bytes_integrity(3_100_000_000, 3_600_000_000)
        self.assertTrue(under["trace_bytes_underreport_warning"])
        self.assertTrue(under["trace_bytes_void"])
        self.assertEqual(under["status"], "UNDERREPORT_WARNING")

        clean = check_trace_bytes_integrity(3_650_000_000, 3_600_000_000)
        self.assertFalse(clean["trace_bytes_void"])
        self.assertEqual(clean["status"], "OK")

    # --- S5: 3-Point %%globaltimer calibrator ---
    def test_gtimer_3point_calibrator_clean_and_voids(self) -> None:
        # True graph = 3000 us, stamp bias = 0.45 us/stamp, n_ops = 400 (S=800, 200, 2)
        c_ok = calibrate_gtimer_3point(
            3000.0 + 0.45 * 800,
            3000.0 + 0.45 * 200,
            3000.0 + 0.45 * 2,
            n_ops=400,
            same_process=True,
            nvml_active={"active_load_verified": True, "throttled_sample_count": 0},
            min_op_ticks=2.0,
        )
        self.assertFalse(c_ok["void"])
        self.assertAlmostEqual(c_ok["stamp_bias_us"], 0.45, places=3)
        self.assertAlmostEqual(c_ok["estimated_true_graph_us"], 3000.0, places=1)
        self.assertTrue(c_ok["timer_floor_dominated"])

        c_xproc = calibrate_gtimer_3point(3360.0, 3090.0, 3001.0, n_ops=400, same_process=False)
        self.assertTrue(c_xproc["void"])
        self.assertTrue(any("CROSS_PROCESS_VOID" in r for r in c_xproc["void_reasons"]))

        c_idle = calibrate_gtimer_3point(
            3360.0, 3090.0, 3001.0, n_ops=400, same_process=True, nvml_active={"active_load_verified": False}
        )
        self.assertTrue(c_idle["void"])
        self.assertTrue(any("CONFOUNDED_VOID" in r for r in c_idle["void_reasons"]))

    # --- S6: Discover parallel-road scanner & no double-credit GPU ARGMAX ---
    def test_discover_parallel_road_and_in_graph_argmax(self) -> None:
        bt_data = {
            "trace_bytes_read": 3_600_000_000,
            "in_graph_argmax_active": True,
            "top_critical_ops": [{"op_type": "ARGMAX", "duration_us": 4.2}],
        }
        fit_data = {
            "hardware": {"gpu_name": "RTX 3090", "bw_gpu_gbps": 883.6, "topology": "discrete_gpu"},
            "models": [
                {
                    "model_name": "Gemma-4-26B-A4B",
                    "quant": "Q4_K_M",
                    "is_sparse_moe": True,
                    "n_layers": 30,
                    "expert_count": 128,
                    "experts_active": 8,
                    "active_weight_mib": 3435.0,
                    "vocab_size": 262144,
                    "silicon_ceiling_tg_tps": 250.0,
                }
            ],
        }
        rep = run_discover(fit_data=fit_data, bubble_trace_data=bt_data, measured_tps=180.0, stream_gbps=883.6, arch="sm_86")
        by_id = {o["id"]: o for o in rep["opportunities"]}
        self.assertIn("L2_parallel_road_overlap", by_id)
        self.assertEqual(by_id["L2_parallel_road_overlap"]["status"], "GO")
        self.assertEqual(by_id["L4_pcie_gpu_argmax_sampling"]["status"], "NO-GO")
        self.assertEqual(by_id["L4_pcie_gpu_argmax_sampling"]["est_savings_us"], 0.0)

    # --- S7: Compare GGUF SHA256 VOID + Runpod ncu/nsys plan & CSV parser ---
    def test_compare_gguf_sha256_mismatch_void(self) -> None:
        arm_a = {"label": "local", "model": "gemma4.gguf", "gguf_sha256": "aaaa11112222", "tg_tps": 180.0, "vm_swap_kb": 0}
        arm_b = {"label": "runpod", "model": "gemma4.gguf", "gguf_sha256": "bbbb33334444", "tg_tps": 195.0, "vm_swap_kb": 0}
        cmp_bad = compare_runs(arm_a, arm_b)
        self.assertTrue(cmp_bad["void"])
        self.assertTrue(any("GGUF_SHA256_MISMATCH" in r for r in cmp_bad["void_reasons"]))

        arm_b_ok = {**arm_b, "gguf_sha256": "aaaa11112222"}
        cmp_ok = compare_runs(arm_a, arm_b_ok)
        self.assertFalse(cmp_ok["void"])

    def test_runpod_ncu_nsys_plan_and_csv_parser(self) -> None:
        plan = build_runpod_ncu_nsys_plan("./llama-bench", "/models/gemma4.gguf", gguf_sha256="deadbeef")
        self.assertIn("--cuda-graph-trace=node", plan["nsys_command"])
        self.assertIn("--graph-profiling node", plan["ncu_command"])
        self.assertIn("--clock-control none", plan["ncu_command"])
        self.assertIn("--cache-control none", plan["ncu_warm_graph_command"])
        self.assertIn("--replay-mode kernel", plan["ncu_warm_graph_command"])
        self.assertNotIn("--replay-mode application", plan["ncu_warm_graph_command"])
        self.assertIn("dram__bytes_read.sum", plan["ncu_command"])
        self.assertIn("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum", plan["ncu_command"])
        self.assertIn("lts__gcomp_input_sectors.sum", plan["ncu_command"])
        self.assertIn("smsp__pcsamp_warps_issue_stalled_long_scoreboard", plan["ncu_command"])

        csv_sample = (
            '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
            '"0","mul_mat_vec_q","dram__bytes_read.sum","Mbyte","3800.0"\n'
            '"0","mul_mat_vec_q","dram__bytes_write.sum","Mbyte","25.0"\n'
            '"0","mul_mat_vec_q","sm__warps_active.avg.pct_of_peak_sustained_active","%","68.5"\n'
        )
        parsed = parse_ncu_graph_csv(csv_sample, expected_active_bytes=3_500_000_000.0)
        self.assertEqual(parsed["parsed_rows"], 3)
        self.assertAlmostEqual(parsed["sector_amplification_ratio"], 3800.0 / 3500.0, places=3)

    # --- CLI smoke for hw-arch-probe & pipeline-viz ---
    def test_cli_hw_arch_probe_emit_cu(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_cu = Path(td) / "probe.cu"
            rc = cli_main(["hw-arch-probe", "--emit-cu", str(out_cu)])
            self.assertEqual(rc, 0)
            self.assertIn("k_scattered_streams", out_cu.read_text(encoding="utf-8"))

    def test_pipeline_viz_4layer_and_html(self) -> None:
        sample_trace = {
            "n_ops": 4,
            "graph_span_med_us": 600.0,
            "ops": [
                {"idx": 0, "op_type": "GET_ROWS", "op_name": "node_0", "layer_id": -1, "bytes_read": 415_000_000, "bytes_written": 11264, "med_us": 5.0},
                {"idx": 1, "op_type": "FUSED:MUL_MAT->MUL_MAT", "op_name": "Vcur-5", "layer_id": 5, "bytes_read": 15_000_000, "bytes_written": 36864, "med_us": 20.0},
                {"idx": 2, "op_type": "FUSED:RMS_NORM->SET_ROWS", "op_name": "cache_v_l5", "layer_id": 5, "bytes_read": 30_600_000, "bytes_written": 30_600_000, "med_us": 4.0},
                {"idx": 3, "op_type": "FUSED:MUL_MAT->ARGMAX", "op_name": "greedy_argmax_0", "layer_id": -1, "bytes_read": 415_000_000, "bytes_written": 4, "med_us": 510.0},
            ],
        }
        with tempfile.TemporaryDirectory() as td:
            tr_p = Path(td) / "tr.json"
            html_p = Path(td) / "viz.html"
            out_p = Path(td) / "viz.json"
            tr_p.write_text(json.dumps(sample_trace), encoding="utf-8")
            rc = cli_main([
                "pipeline-viz", "--trace", str(tr_p),
                "--model-name", "Test-MoE", "--quant", "UD-Q4_K_XL",
                "--fit-active-mb", "430.0", "--measured-tps", "1500.0",
                "--html", str(html_p), "--out", str(out_p),
            ])
            self.assertEqual(rc, 0)
            rep = json.loads(out_p.read_text(encoding="utf-8"))
            self.assertEqual(rep["layer0_macro"]["byte_integrity_status"], "OK")
            self.assertTrue(rep["layer0_macro"]["conservation_ok"])
            self.assertGreaterEqual(len(rep["detected_anomalies"]), 2)
            self.assertIn("<svg", html_p.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
