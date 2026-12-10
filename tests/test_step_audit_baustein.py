"""Unit tests for Baustein step-audit conservation engine & CLI (`rooflab.step_audit`)."""

from __future__ import annotations

import json
from pathlib import Path

from rooflab.cli import main as cli_main
from rooflab.step_audit import _extract_live_tps, run_step_audit


def _load_renderer():
    from rooflab import step_render

    return step_render


def _sample_gstep(*, batch_b: int = 1, tot_cal_us: float = 1000.0, sum_cal_us: float = 1000.0) -> dict:
    # Step 0: large DRAM GEMV (50 MB in 60 us = 833 GB/s -> >=85% P2 936.1)
    # Step 1: stalled DRAM GEMV (20 MB in 40 us = 500 GB/s -> <85% P2)
    # Step 2: L2-resident micro-op (<4 MB: 0.5 MB in 20 us -> l2_micro, NOT DRAM-bound)
    # Step 3: FlashAttn compute/FA step (1.0 MB in 30 us -> compute_fa)
    scale = sum_cal_us / 150.0
    steps = [
        {
            "idx": 0, "layer": 0, "op_type": "MUL_MAT", "op_name": "ffn_up-0",
            "w_name": "blk.0.ffn_up.weight", "w_type": "q4_0", "w_shape": [2560, 9216, 1],
            "n_fused": 1, "is_colbound": 0,
            "bytes_r": 49_900_000, "bytes_w": 100_000, "bytes_phys": 50_000_000,
            "raw_us": 60.0 * scale + 0.75, "cal_us": 60.0 * scale,
        },
        {
            "idx": 1, "layer": 0, "op_type": "MUL_MAT", "op_name": "attn_output-0",
            "w_name": "blk.0.attn_output.weight", "w_type": "q4_0", "w_shape": [2048, 2048, 1],
            "n_fused": 1, "is_colbound": 0,
            "bytes_r": 19_900_000, "bytes_w": 100_000, "bytes_phys": 20_000_000,
            "raw_us": 40.0 * scale + 0.75, "cal_us": 40.0 * scale,
        },
        {
            "idx": 2, "layer": 0, "op_type": "FUSED:RMS_NORM->MUL", "op_name": "attn_norm-0",
            "w_name": "", "w_type": "-", "w_shape": [0, 0, 0],
            "n_fused": 2, "is_colbound": 0,
            "bytes_r": 400_000, "bytes_w": 100_000, "bytes_phys": 500_000,
            "raw_us": 20.0 * scale + 0.75, "cal_us": 20.0 * scale,
        },
        {
            "idx": 3, "layer": 0, "op_type": "FLASH_ATTN_EXT", "op_name": "fattn-0",
            "w_name": "", "w_type": "f16", "w_shape": [0, 0, 0],
            "n_fused": 1, "is_colbound": 0,
            "bytes_r": 900_000, "bytes_w": 100_000, "bytes_phys": 1_000_000,
            "raw_us": 30.0 * scale + 0.75, "cal_us": 30.0 * scale,
        },
    ]
    return {
        "gpu_name": "NVIDIA GeForce RTX 3090",
        "sm_count": 82,
        "mem_clock_mhz": 9751.0,
        "live_mem_mhz": 9501.0,
        "bus_bits": 384,
        "bus_peak_gbps": 936.1,
        "measured_ro_stream_gbps": 870.9,
        "n_nodes": 4,
        "batch_B": batch_b,
        "graph_sig": "abc",
        "n_steps": len(steps),
        "n_meas": 20,
        "stamp_overhead_us": 0.75,
        "wall_span_us": tot_cal_us + len(steps) * 0.75,
        "tot_raw_us": tot_cal_us + len(steps) * 0.75,
        "sum_cal_us": sum_cal_us,
        "tot_cal_us": tot_cal_us,
        "steps": steps,
    }


def test_baustein_classification_l2_p2_p0_and_conservation(tmp_path: Path) -> None:
    mod = _load_renderer()
    gpath = tmp_path / "g_b1.json"
    gpath.write_text(json.dumps(_sample_gstep(batch_b=1, tot_cal_us=150.0, sum_cal_us=150.0)), encoding="utf-8")

    # 5000 tok/s -> T_wall = 200 us, T_graph = 150 us -> Launch+Host = 50 us
    m = mod.load_model_data({"name": "TestB1", "gstep_json": str(gpath), "live_greedy_tps": 5000.0})
    assert m["clocks"]["p2_clamp_flagged"] is True
    assert m["clocks"]["p0_mem_mhz"] == 9751.0
    assert abs(m["clocks"]["p0_peak_gbps"] - 936.1) < 0.1
    assert abs(m["live_wall_us"] - 200.0) < 1e-6
    assert abs(m["host_gap_us"] - 50.0) < 1e-6
    assert abs(sum(m["wb_us"]) - m["live_wall_us"]) < 1e-6
    assert m["residual_pct"] < 1.0

    # Verify L2/Micro (<4MB) separation and Eff_BW_wall
    assert m["wb_cnt"][mod.WB_IDX["vram_ge85"]] == 1
    assert m["wb_cnt"][mod.WB_IDX["vram_stall"]] == 1
    assert m["wb_cnt"][mod.WB_IDX["l2_micro"]] == 1
    assert m["wb_cnt"][mod.WB_IDX["compute_fa"]] == 1
    assert abs(m["eff_bw_wall_gbps"] - (71.5 * 1e3 / 200.0)) < 1e-3


def test_multistream_and_b_gt_1_no_negative_host_gap(tmp_path: Path) -> None:
    mod = _load_renderer()
    # Two-stream overlap inside graph (sum_cal_us = 300 > tot_cal_us = 180) and B=4
    gpath = tmp_path / "g_b4.json"
    gpath.write_text(json.dumps(_sample_gstep(batch_b=4, tot_cal_us=180.0, sum_cal_us=300.0)), encoding="utf-8")

    # Even if user passes per-token live_greedy_tps=4000 (250 us/tok) while tot_cal_us=180, or high tps 10000 (100 us/tok < 180 us/step):
    m = mod.load_model_data({"name": "TestB4", "gstep_json": str(gpath), "live_greedy_tps": 10000.0})
    assert m["host_gap_us"] >= 0.0
    assert m["stream_overlap_us"] == 120.0
    assert abs(sum(m["wb_us"]) - m["live_wall_us"]) < 1e-6
    assert m["residual_pct"] < 1.0


def test_extract_live_tps_llama_bench_json_and_render_cli(tmp_path: Path) -> None:
    sample_stdout = '[{"n_prompt": 32, "n_gen": 0, "avg_ts": 2500.0}, {"n_prompt": 0, "n_gen": 40, "avg_ts": 312.45}]'
    assert abs(_extract_live_tps(sample_stdout) - 312.45) < 1e-6

    gpath = tmp_path / "g_cli.json"
    gpath.write_text(json.dumps(_sample_gstep(batch_b=1, tot_cal_us=150.0, sum_cal_us=150.0)), encoding="utf-8")
    out_md = tmp_path / "out.md"
    out_png = tmp_path / "out.png"
    out_sum = tmp_path / "summary.json"
    rc = cli_main([
        "step-audit", str(gpath),
        "--name", "CLI-Smoke",
        "--live-tps", "5000",
        "--out-md", str(out_md),
        "--out-png", str(out_png),
        "--out-summary-json", str(out_sum),
    ])
    assert rc == 0
    md_txt = out_md.read_text(encoding="utf-8")
    assert "\u2013" not in md_txt and "\u2014" not in md_txt
    assert "Eff_BW_wall" in md_txt
    assert out_png.exists()
    summary = json.loads(out_sum.read_text(encoding="utf-8"))
    assert summary["schema"] == "orion_baustein_step_audit_v2"
    assert summary["models"][0]["conservation"]["residual_pct"] < 1.0
    # Verify legacy run_step_audit positional/keyword compatibility
    res = run_step_audit(str(gpath), out_md=str(out_md), out_png=str(out_png), model_name="Compat", live_tps=5000.0)
    assert res["mode"] == "render_only"


def test_strided_set_rows_clamped_to_l2_micro(tmp_path: Path) -> None:
    mod = _load_renderer()
    g = _sample_gstep(batch_b=4, tot_cal_us=153.0, sum_cal_us=153.0)
    g["steps"].append({
        "idx": 4, "layer": -1, "op_type": "SET_ROWS", "op_name": "cache_ple_r_l1 (view)",
        "w_name": "", "w_type": "-", "w_shape": [0, 0, 0], "n_fused": 1, "is_colbound": 0,
        "bytes_r": 425_996, "bytes_w": 9_663_676_416, "bytes_phys": 9_664_102_412,
        "raw_us": 3.75, "cal_us": 3.0,
    })
    gpath = tmp_path / "g_sr.json"
    gpath.write_text(json.dumps(g), encoding="utf-8")
    m = mod.load_model_data({"name": "StridedSR", "gstep_json": str(gpath), "live_step_wall_us": 153.0})
    assert m["tot_phys_mb"] < 80.0
    assert m["wb_cnt"][mod.WB_IDX["l2_micro"]] == 2


def test_moe_b4_wire_mb_consistent_across_tables(tmp_path: Path) -> None:
    mod = _load_renderer()
    g = {
        "gpu_name": "NVIDIA GeForce RTX 3090",
        "sm_count": 82,
        "mem_clock_mhz": 9751.0,
        "live_mem_mhz": 9501.0,
        "bus_bits": 384,
        "bus_peak_gbps": 936.1,
        "measured_ro_stream_gbps": 870.9,
        "n_nodes": 1,
        "batch_B": 4,
        "graph_sig": "moe4",
        "n_steps": 1,
        "n_meas": 20,
        "stamp_overhead_us": 0.75,
        "wall_span_us": 100.75,
        "tot_raw_us": 100.75,
        "sum_cal_us": 100.0,
        "tot_cal_us": 100.0,
        "steps": [
            {
                "idx": 0, "layer": 0, "op_type": "MUL_MAT_ID", "op_name": "ffn_moe-0",
                "w_name": "blk.0.ffn_up_exps.weight", "w_type": "q4_K", "w_shape": [512, 2048, 256],
                "n_fused": 1, "is_colbound": 0,
                "bytes_r": 100_000_000, "bytes_w": 100_000, "bytes_phys": 100_100_000,
                "raw_us": 100.75, "cal_us": 100.0,
            }
        ],
    }
    gpath = tmp_path / "g_moe4.json"
    gpath.write_text(json.dumps(g), encoding="utf-8")
    m = mod.load_model_data({"name": "MoEB4", "gstep_json": str(gpath), "live_step_wall_us": 100.0})
    summary = mod.build_summary_dict([m])
    sm = summary["models"][0]
    assert sm["tot_logical_mb"] > sm["tot_phys_mb"]
    assert abs(sum(m["wb_mb"]) - m["tot_phys_mb"]) < 1e-6
    assert m["steps"][0]["phys_gbps"] <= 960.1 * 1.01
    if summary["ranked_gaps_unfiltered"]:
        rg = summary["ranked_gaps_unfiltered"][0]
        assert rg["step_gbps"] <= 960.1 * 1.01
        assert abs(rg["phys_mb_per_step"] - sm["tot_phys_mb"]) < 0.05

