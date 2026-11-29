"""Cross-hardware unit tests for multi-vendor roofline, discovery, and `orion-opt-lab autopilot`.

100% CPU-only (zero GPU allocation, zero real host mutation, zero PII).
"""

from __future__ import annotations

import io
import json
import os
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from orion_opt_lab.autopilot import (
    MAX_BOX_WIDTH,
    MemoryWatch,
    _build_candidate_flags_and_why,
    build_physics_pruned_l9_sweep,
    check_aa_self_determinism,
    compute_hybrid_layer_offload,
    evaluate_safety_void,
    render_autopilot_glass_box,
    resolve_llama_bench_bin,
    run_autopilot,
)
from orion_opt_lab.cli import main as cli_main
from orion_opt_lab.dag_solver import (
    SiliconModel,
    _resolve_roofline_arch,
    gpu_mem_attainment_details,
    predict_hybrid_step,
)
from orion_opt_lab.hw_probe import profile_from_silicon_json, validate_silicon_profile
from orion_opt_lab.instruction_roofline import GPU_ARCH_SPECS, predict_instruction_roofline
from orion_opt_lab.ledger import LedgerEntry, append_entry, verify_ledger
from orion_opt_lab.roofline_probe import (
    BUILTIN_PROFILES,
    detect_host_hardware,
    detect_host_silicon,
    synthesize_silicon_profile_json,
)


def _write_synthetic_gguf(
    path: Path,
    *,
    arch: str = "qwen2",
    model_name: str = "Synthetic-8B-Q4_K",
    n_layers: int = 32,
    expert_count: int = 0,
    expert_used: int = 0,
    embed_dim: int = 4096,
    ffn_dim: int = 11008,
    quant_id: int = 12,  # Q4_K
) -> Path:
    """Write a minimal valid GGUF v3 header + tensor table (no weight payload required)."""
    def _s(val: str) -> bytes:
        b = val.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    tensors: list[tuple[str, tuple[int, ...], int]] = [
        ("token_embd.weight", (embed_dim, 32000), quant_id),
        ("output.weight", (embed_dim, 32000), quant_id),
    ]
    for i in range(n_layers):
        tensors.append((f"blk.{i}.attn_q.weight", (embed_dim, embed_dim), quant_id))
        tensors.append((f"blk.{i}.attn_k.weight", (embed_dim, embed_dim // 4), quant_id))
        tensors.append((f"blk.{i}.attn_v.weight", (embed_dim, embed_dim // 4), quant_id))
        tensors.append((f"blk.{i}.attn_output.weight", (embed_dim, embed_dim), quant_id))
        if expert_count > 0:
            tensors.append((f"blk.{i}.ffn_gate_inp.weight", (embed_dim, expert_count), 0))
            tensors.append((f"blk.{i}.ffn_gate_exps.weight", (embed_dim, ffn_dim, expert_count), quant_id))
            tensors.append((f"blk.{i}.ffn_up_exps.weight", (embed_dim, ffn_dim, expert_count), quant_id))
            tensors.append((f"blk.{i}.ffn_down_exps.weight", (ffn_dim, embed_dim, expert_count), quant_id))
        else:
            tensors.append((f"blk.{i}.ffn_gate.weight", (embed_dim, ffn_dim), quant_id))
            tensors.append((f"blk.{i}.ffn_up.weight", (embed_dim, ffn_dim), quant_id))
            tensors.append((f"blk.{i}.ffn_down.weight", (ffn_dim, embed_dim), quant_id))

    kvs: list[tuple[str, int, bytes]] = [
        ("general.architecture", 8, _s(arch)),
        ("general.name", 8, _s(model_name)),
        (f"{arch}.block_count", 4, struct.pack("<I", n_layers)),
        (f"{arch}.attention.head_count", 4, struct.pack("<I", 32)),
        (f"{arch}.attention.head_count_kv", 4, struct.pack("<I", 8)),
        (f"{arch}.attention.key_length", 4, struct.pack("<I", 128)),
        (f"{arch}.embedding_length", 4, struct.pack("<I", embed_dim)),
        (f"{arch}.context_length", 4, struct.pack("<I", 32768)),
    ]
    if expert_count > 0:
        kvs.append((f"{arch}.expert_count", 4, struct.pack("<I", expert_count)))
        kvs.append((f"{arch}.expert_used_count", 4, struct.pack("<I", expert_used)))

    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
    for k, vt, payload in kvs:
        buf.extend(_s(k))
        buf.extend(struct.pack("<I", vt))
        buf.extend(payload)
    offset = 0
    for tname, dims, tid in tensors:
        buf.extend(_s(tname))
        buf.extend(struct.pack("<I", len(dims)))
        for d in dims:
            buf.extend(struct.pack("<Q", d))
        buf.extend(struct.pack("<IQ", tid, offset))
        offset += 4096
    path.write_bytes(bytes(buf))
    return path


class TestMultiVendorRoofline(unittest.TestCase):
    def test_gpu_arch_specs_multi_vendor_present_and_roofline_valid(self) -> None:
        for arch in ("gfx1151", "gfx1100", "gfx1030", "apple_metal_uma"):
            self.assertIn(arch, GPU_ARCH_SPECS)
            spec = GPU_ARCH_SPECS[arch]
            self.assertGreater(spec.sm_count, 0)
            self.assertGreater(spec.bw_peak_gbps, 50.0)
            for q in ("Q4_0", "Q4_K", "Q8_0"):
                res = predict_instruction_roofline(arch, q, batch_size=1)
                self.assertGreater(res.eta_pred, 0.15)
                self.assertLessEqual(res.eta_pred, 1.0)
                self.assertGreater(res.predicted_bw_gbps, 10.0)

        self.assertTrue(GPU_ARCH_SPECS["gfx1151"].is_uma)
        self.assertEqual(GPU_ARCH_SPECS["gfx1151"].vendor, "amd")
        self.assertTrue(GPU_ARCH_SPECS["apple_metal_uma"].is_uma)
        self.assertEqual(GPU_ARCH_SPECS["apple_metal_uma"].vendor, "apple")
        self.assertFalse(GPU_ARCH_SPECS["apple_metal_uma"].dp4a_native)
        self.assertFalse(GPU_ARCH_SPECS["gfx1100"].is_uma)

    def test_resolve_roofline_arch_and_uma_pool_alpha_across_5_classes(self) -> None:
        expected = {
            "orion-p52": ("sm_61", False, 0.0),
            "rtx-3090": ("sm_86", False, 0.0),
            "strix-halo-128g": ("gfx1151", True, 0.18),
            "apple-silicon-uma": ("apple_metal_uma", True, 0.18),
            "cpu-only": (None, False, 0.0),
        }
        for pname, (exp_arch, exp_uma, exp_alpha) in expected.items():
            raw = synthesize_silicon_profile_json(BUILTIN_PROFILES[pname])
            self.assertEqual(validate_silicon_profile(raw), [])
            smod = SiliconModel.from_silicon_json(raw)
            self.assertEqual(_resolve_roofline_arch(smod), exp_arch, msg=pname)
            self.assertEqual(smod.is_uma, exp_uma, msg=pname)
            self.assertAlmostEqual(smod.uma_pool_alpha, exp_alpha, places=3, msg=pname)

            # Round-trip via profile_from_silicon_json -> from_vn_profile preserves uma_pool_alpha & gpu_arch
            vn_prof = profile_from_silicon_json(raw)
            smod_vn = SiliconModel.from_vn_profile(vn_prof)
            self.assertEqual(_resolve_roofline_arch(smod_vn), exp_arch, msg=f"vn:{pname}")
            self.assertAlmostEqual(smod_vn.uma_pool_alpha, exp_alpha, places=3, msg=f"vn:{pname}")

            if exp_arch is not None:
                att = gpu_mem_attainment_details(smod, batch_size=1, n_gpu_launches=200, quant_type="Q4_K", use_instruction_roofline=True)
                self.assertEqual(att["source"], "v32_instruction_roofline")
                self.assertGreater(att["eta"], 0.25)
                step = predict_hybrid_step(
                    smod,
                    gpu_bytes=2000.0 * 1024.0 * 1024.0,
                    cpu_bytes=0.0,
                    n_gpu_launches=200,
                    quant_type="Q4_K",
                    use_instruction_roofline=True,
                )
                self.assertGreater(step["overlapped_us"], 100.0)


class TestMultiVendorHostDiscovery(unittest.TestCase):
    def _make_mock_amd_sysfs(self, root: Path, *, ttm_pages_limit: int, ram_gib: int = 128, card_name: str = "card10") -> tuple[Path, Path, Path]:
        drm = root / "drm"
        card_dev = drm / card_name / "device"
        card_dev.mkdir(parents=True)
        (card_dev / "vendor").write_text("0x1002\n", encoding="utf-8")
        (card_dev / "mem_info_vram_total").write_text(str(512 * 1024 * 1024) + "\n", encoding="utf-8")
        (card_dev / "mem_info_vram_used").write_text(str(128 * 1024 * 1024) + "\n", encoding="utf-8")
        (card_dev / "mem_info_gtt_total").write_text(str(98304 * 1024 * 1024) + "\n", encoding="utf-8")
        (card_dev / "mem_info_gtt_used").write_text(str(4096 * 1024 * 1024) + "\n", encoding="utf-8")

        ttm = root / "ttm"
        ttm.mkdir(parents=True)
        (ttm / "pages_limit").write_text(f"{ttm_pages_limit}\n", encoding="utf-8")
        (ttm / "page_pool_size").write_text(f"{ttm_pages_limit // 2}\n", encoding="utf-8")

        proc = root / "proc"
        proc.mkdir(parents=True)
        ram_kb = ram_gib * 1024 * 1024
        (proc / "meminfo").write_text(
            f"MemTotal:       {ram_kb} kB\n"
            f"MemAvailable:   {int(ram_kb * 0.90)} kB\n"
            f"SwapTotal:      8388608 kB\n"
            f"SwapFree:       8388608 kB\n",
            encoding="utf-8",
        )
        (proc / "cpuinfo").write_text(
            "processor\t: 0\nmodel name\t: AMD Ryzen AI Max+ 395\nphysical id\t: 0\ncore id\t: 0\n"
            "cpu cores\t: 16\nflags\t: avx2 fma f16c avx512f avx512_vnni avx512_bf16\n",
            encoding="utf-8",
        )
        return drm, ttm, proc

    def test_amd_sysfs_gtt_used_free_and_ttm_low_pages_limit_warning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 32 GiB pages_limit on 128 GiB RAM = 25% (< 50% -> must warn with GRUB fix!)
            low_pages = (32768 * 1024 * 1024) // 4096
            drm, ttm, proc = self._make_mock_amd_sysfs(Path(td), ttm_pages_limit=low_pages, ram_gib=128)

            def _mock_which(name: str) -> str | None:
                return f"/usr/bin/{name}" if name in ("rocminfo", "vulkaninfo", "amd-smi") else None

            def _mock_cmd(cmd: list[str], **_: Any) -> Any:
                if cmd[0] == "rocminfo":
                    return SimpleNamespace(returncode=0, stdout="Name: gfx1151\nMarketing Name: AMD Radeon 8060S\n")
                if cmd[0] == "vulkaninfo":
                    return SimpleNamespace(
                        returncode=0,
                        stdout="deviceName = AMD Radeon 8060S (RADV GFX1151)\ndriverID = DRIVER_ID_MESA_RADV\n",
                    )
                return SimpleNamespace(returncode=1, stdout="")

            host = detect_host_hardware(
                drm_root=drm,
                ttm_root=ttm,
                proc_root=proc,
                cmd_runner=_mock_cmd,
                which_fn=_mock_which,
                system_name="Linux",
            )
            self.assertEqual(len(host["gpus"]), 1)
            gpu = host["gpus"][0]
            self.assertEqual(gpu["vendor"], "AMD")
            self.assertEqual(gpu["arch"], "gfx1151")
            self.assertEqual(gpu["vram_total_mib"], 512)
            self.assertEqual(gpu["vram_used_mib"], 128)
            self.assertEqual(gpu["vram_free_mib"], 384)
            self.assertEqual(gpu["gtt_total_mib"], 98304)
            self.assertEqual(gpu["gtt_used_mib"], 4096)
            self.assertEqual(gpu["gtt_free_mib"], 94208)

            self.assertTrue(host["ttm"]["below_half_ram"])
            self.assertEqual(host["ttm"]["pages_limit_mib"], 32768)
            grub_warns = [w for w in host["os_warnings"] if "amdgpu.gttsize=" in w and "ttm.pages_limit=" in w]
            self.assertEqual(len(grub_warns), 1)

            det = detect_host_silicon(host_info=host)
            self.assertEqual(det["topology_class"], "uma_amd_apu")
            self.assertEqual(det["gpu_arch"], "gfx1151")
            self.assertEqual(det["memory_summary"]["gtt_free_mib"], 94208)
            bk_names = [b["backend"] for b in det["backend_recommendations"]]
            self.assertIn("vulkan-radv", bk_names)
            self.assertIn("rocm-hip", bk_names)

    def test_amd_ttm_healthy_above_half_ram_emits_no_grub_warning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 96 GiB pages_limit on 128 GiB RAM = 75% (>= 50% -> healthy, no GRUB warning!)
            ok_pages = (98304 * 1024 * 1024) // 4096
            drm, ttm, proc = self._make_mock_amd_sysfs(Path(td), ttm_pages_limit=ok_pages, ram_gib=128)
            host = detect_host_hardware(
                drm_root=drm,
                ttm_root=ttm,
                proc_root=proc,
                which_fn=lambda _: None,
                system_name="Linux",
            )
            self.assertFalse(host["ttm"]["below_half_ram"])
            self.assertEqual(host["ttm"]["pages_limit_mib"], 98304)
            grub_warns = [w for w in host["os_warnings"] if "amdgpu.gttsize=" in w]
            self.assertEqual(grub_warns, [])

    def test_apple_darwin_sysctl_detection(self) -> None:
        def _mock_sysctl(cmd: list[str], **_: Any) -> Any:
            key = cmd[-1]
            mapping = {
                "machdep.cpu.brand_string": "Apple M4 Max",
                "hw.memsize": str(64 * 1024 * 1024 * 1024),
                "hw.physicalcpu": "16",
                "hw.logicalcpu": "16",
            }
            return SimpleNamespace(returncode=0, stdout=mapping.get(key, "") + "\n")

        host = detect_host_hardware(
            cmd_runner=_mock_sysctl,
            which_fn=lambda _: None,
            system_name="Darwin",
        )
        det = detect_host_silicon(host_info=host)
        self.assertEqual(det["topology_class"], "uma_apple_metal")
        self.assertEqual(det["gpu_arch"], "apple_metal_uma")
        self.assertTrue(det["silicon_model"].is_uma)
        self.assertGreater(det["silicon_model"].uma_pool_alpha, 0.0)


class TestAutopilotCrossHardware(unittest.TestCase):
    def test_end_to_end_plan_only_all_5_hardware_classes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dense_gguf = _write_synthetic_gguf(root / "qwen3-8b-q4_k.gguf", model_name="Qwen3-8B-Q4_K", n_layers=32)
            drafter_gguf = _write_synthetic_gguf(
                root / "qwen3-0.6b-draft.gguf", model_name="Qwen3-0.6B-Draft", n_layers=12, embed_dim=1024, ffn_dim=2816
            )

            cases = [
                ("p52", None, "qwen36-35b-a3b", None, "discrete_cuda", "sm_61"),
                ("rtx3090", dense_gguf, None, drafter_gguf, "discrete_cuda", "sm_86"),
                ("strix-halo", dense_gguf, None, None, "uma_amd_apu", "gfx1151"),
                ("apple", dense_gguf, None, None, "uma_apple_metal", "apple_metal_uma"),
                ("cpu", dense_gguf, None, None, "cpu_only", "cpu"),
            ]

            for prof, m_path, wl_preset, d_path, exp_topo, exp_arch in cases:
                out_dir = root / f"out_{prof}"
                buf = io.StringIO()
                summary = run_autopilot(
                    model_path=m_path,
                    workload_preset=wl_preset,
                    drafter_path=d_path,
                    profile=prof,
                    plan_only=True,
                    out_dir=out_dir,
                    stream=buf,
                )
                self.assertEqual(summary["stage0_hardware"]["topology_class"], exp_topo, msg=prof)
                self.assertEqual(summary["stage0_hardware"]["gpu_arch"], exp_arch, msg=prof)

                # All 5 artifacts exist and are valid
                for fname in (
                    "host_silicon_profile.json",
                    "autopilot_preset.ini",
                    "run_optimized.sh",
                    "autopilot_report.md",
                    "autopilot_summary.json",
                ):
                    fpath = out_dir / fname
                    self.assertTrue(fpath.is_file(), msg=f"{prof}:{fname}")
                    content = fpath.read_text(encoding="utf-8")
                    self.assertNotIn("\u2014", content, msg=f"em-dash in {prof}:{fname}")
                    self.assertNotIn("\u2013", content, msg=f"en-dash in {prof}:{fname}")

                # Valid v2 silicon profile & strict finite JSON
                sil_loaded = json.loads((out_dir / "host_silicon_profile.json").read_text(encoding="utf-8"))
                self.assertEqual(validate_silicon_profile(sil_loaded), [], msg=prof)
                _ = json.dumps(json.loads((out_dir / "autopilot_summary.json").read_text(encoding="utf-8")), allow_nan=False)

                # run_optimized.sh executable bit (POSIX)
                if os.name != "nt":
                    mode = os.stat(out_dir / "run_optimized.sh").st_mode
                    self.assertTrue(bool(mode & stat.S_IXUSR), msg=f"not executable: {prof}")

                # 3 Pareto candidates: speed, long_ctx, multi_slot
                tiers = [c["tier"] for c in summary["stage1_plan"]["pareto_candidates"]]
                self.assertEqual(tiers, ["speed", "long_ctx", "multi_slot"], msg=prof)

                # Hardware-specific assertions (stock llama-server by default)
                knobs = summary["stage1_plan"]["selected_knobs"]
                flags = summary["stage1_plan"]["recommended_flags"]
                if prof == "p52":
                    self.assertEqual(knobs["placement"], "hybrid_moe_cache")
                    self.assertNotIn("--moe-cache-mib", flags)
                elif prof == "rtx3090":
                    self.assertEqual(knobs["placement"], "full_gpu")
                    self.assertIn("-ngl", flags)
                    self.assertIn("-fa", flags)
                    self.assertIn(knobs["ubatch"], (1024, 2048))
                    self.assertGreaterEqual(knobs["spec_draft_n_max"], 5)
                    self.assertLessEqual(knobs["spec_draft_n_max"], 8)
                elif prof == "strix-halo":
                    self.assertEqual(knobs["placement"], "full_gpu")
                    self.assertEqual(knobs["load_mode"], "none")
                    self.assertIn("--no-mmap", flags)
                    bk_list = [b["backend"] for b in summary["stage0_hardware"]["backend_recommendations"]]
                    self.assertEqual(bk_list[:2], ["vulkan-radv", "rocm-hip"])
                elif prof == "apple":
                    self.assertEqual(knobs["placement"], "full_gpu")
                    self.assertEqual(knobs["load_mode"], "none")
                    self.assertIn("--no-mmap", flags)
                elif prof == "cpu":
                    self.assertEqual(knobs["placement"], "cpu_only")
                    self.assertIn("0", flags[flags.index("-ngl") + 1 : flags.index("-ngl") + 2])

                # Glass-Box ASCII output strictly <= 78 cols, 0 em/en-dashes, pure ASCII
                terminal_out = buf.getvalue()
                self.assertIn("STAGE 0: HARDWARE DISCOVERY", terminal_out)
                self.assertIn("Von-Neumann Bottleneck Breakdown", terminal_out)
                self.assertIn("Chosen Flags (1-Line Physics 'Why')", terminal_out)
                self.assertNotIn("\u2014", terminal_out)
                self.assertNotIn("\u2013", terminal_out)
                for line in terminal_out.splitlines():
                    self.assertLessEqual(len(line), MAX_BOX_WIDTH, msg=f"{prof} line too wide ({len(line)}): {line}")
                    line.encode("ascii")

    def test_physics_pruned_taguchi_l9_sweep_and_cliff_pruning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "p52_sweep"
            buf = io.StringIO()
            # Run --sweep on P52 hybrid MoE (tight 4 GiB VRAM + 144 MiB CUDA-Graph cliff -> should prune OOM/cliff candidates!)
            summary = run_autopilot(
                workload_preset="qwen36-35b-a3b",
                profile="p52",
                plan_only=True,
                sweep=True,
                out_dir=out_dir,
                stream=buf,
            )
            sw = summary["stage1_5_sweep"]
            self.assertIsNotNone(sw)
            self.assertEqual(sw["array"], "L9")
            self.assertEqual(sw["n_design_runs"], 9)
            self.assertEqual(sw["n_feasible"] + sw["n_pruned"], 9)
            self.assertGreater(sw["n_feasible"], 0)
            self.assertGreater(sw["n_pruned"], 0)
            self.assertIn("STAGE 1.5: PHYSICS-PRUNED TAGUCHI L9 SWEEP", buf.getvalue())
            # Also verify measured sweep_runner callback works
            calls: list[dict[str, Any]] = []

            def _mock_eval(params: dict[str, Any]) -> float:
                calls.append(params)
                return 22.5 + (1.5 if params.get("ubatch") == 8 else 0.0)

            summary2 = run_autopilot(
                workload_preset="qwen36-35b-a3b",
                profile="rtx3090",
                plan_only=True,
                sweep=True,
                sweep_runner=_mock_eval,
                out_dir=Path(td) / "rtx_sweep",
                quiet=True,
            )
            self.assertEqual(summary2["stage1_5_sweep"]["evaluation_mode"], "measured")
            self.assertGreater(len(calls), 0)

    def test_stage2_run_ab_mocked_gate_and_live_pair_lines(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "ab_out"
            captured: dict[str, Any] = {}

            def _mock_ab_gate(**kwargs: Any) -> dict[str, Any]:
                captured.update(kwargs)
                return {
                    "label": kwargs["label"],
                    "pairs_executed": 3,
                    "off_values": [14.20, 14.15, 14.30],
                    "on_values": [17.80, 17.95, 18.05],
                    "pair_order": ["OFF/ON", "ON/OFF", "OFF/ON"],
                    "parity_status": "BIT_EXACT",
                    "peak_vram_mib": 3420.0,
                    "max_swap_delta_kb": 0,
                    "gate_passed": True,
                    "failure_reasons": [],
                    "stats": {
                        "pct_delta": 26.02,
                        "ci_low_pct": 24.5,
                        "ci_high_pct": 27.6,
                        "stat_verdict": "STAT_WIN",
                    },
                }

            buf = io.StringIO()
            summary = run_autopilot(
                workload_preset="qwen36-35b-a3b",
                profile="p52",
                llama_server_bin="llama-server",
                plan_only=False,
                run_ab=True,
                pairs=3,
                out_dir=out_dir,
                ab_runner=_mock_ab_gate,
                stream=buf,
            )
            self.assertEqual(summary["mode"], "run_ab")
            self.assertEqual(captured["pairs"], 3)
            st2 = summary["stage2_ab_gate"]
            self.assertEqual(st2["status"], "EXECUTED")
            self.assertTrue(st2["gate_passed"])
            self.assertEqual(st2["verdict"], "STAT_WIN")
            self.assertEqual(len(st2["pair_lines"]), 3)
            out_txt = buf.getvalue()
            self.assertIn("STAT_WIN", out_txt)
            self.assertIn("BIT_EXACT", out_txt)
            self.assertIn("Pair 1 (OFF/ON)", out_txt)
            for line in out_txt.splitlines():
                self.assertLessEqual(len(line), MAX_BOX_WIDTH)

    def test_cli_autopilot_plan_only_and_json_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_ascii = Path(td) / "cli_ascii"
            buf_ascii = io.StringIO()
            with redirect_stdout(buf_ascii):
                rc1 = cli_main(
                    [
                        "autopilot",
                        "--workload",
                        "qwen36-35b-a3b",
                        "--profile",
                        "strix-halo",
                        "--plan-only",
                        "--sweep",
                        "--out-dir",
                        str(out_ascii),
                    ]
                )
            self.assertEqual(rc1, 0)
            self.assertIn("ORION AUTOPILOT // STAGE 0", buf_ascii.getvalue())
            self.assertTrue((out_ascii / "autopilot_summary.json").is_file())

            out_json = Path(td) / "cli_json"
            buf_json = io.StringIO()
            with redirect_stdout(buf_json):
                rc2 = cli_main(
                    [
                        "autopilot",
                        "--workload",
                        "qwen36-35b-a3b",
                        "--profile",
                        "rtx3090",
                        "--plan-only",
                        "--json",
                        "--out-dir",
                        str(out_json),
                    ]
                )
            self.assertEqual(rc2, 0)
            parsed = json.loads(buf_json.getvalue())
            self.assertEqual(parsed["stage0_hardware"]["gpu_arch"], "sm_86")
            self.assertNotIn("glass_box_ascii", parsed)

    def test_dynamic_ngl_budget_zero_drafter_and_no_long_ctx_duplication(self) -> None:
        # (a) Exact memory-budget layer sizing instead of hardcoded n_layers // 2
        ngl_fit = compute_hybrid_layer_offload(
            n_layers=32,
            total_weight_mib=10000.0,
            token_embd_mib=400.0,  # 300 MiB/layer
            usable_vram_mib=7000.0,
            kv_mib=500.0,
            draft_mib=0.0,
            runtime_overhead_mib=256.0,
            graph_vram_floor_mib=144.0,
        )
        self.assertEqual(ngl_fit, 20)  # (7000 - 900) // 300 == 20, NOT 32 // 2 == 16
        self.assertEqual(
            compute_hybrid_layer_offload(
                n_layers=32,
                total_weight_mib=10000.0,
                token_embd_mib=400.0,
                usable_vram_mib=500.0,
                kv_mib=500.0,
            ),
            0,
        )

        # Verify _build_candidate_flags_and_why uses memory-budget -ngl for hybrid_layer_split
        fake_wl = SimpleNamespace(
            n_layers=32,
            total_weight_mib=10000.0,
            token_embd_mib=400.0,
            is_sparse_moe=False,
            draft_kind="none",
            draft_weight_mib=0.0,
            draft_kv_mib=0.0,
            estimate_kv_mib=lambda _kv: 500.0,
        )
        fake_opt = {
            "stage1_static_config": {
                "placement": "hybrid_layer_split",
                "kv_dtype": "q8_0",
                "kv_location": "vram",
                "moe_cache_mib": 0.0,
                "ubatch": 512,
                "env_vars": {},
                "constraint_proof": {"graph_vram_floor_mib": 144.0},
            },
            "model_summary": {"draft_kind": "none"},
            "stage2_online_policy": {"table": []},
        }
        flags, _, _, knobs = _build_candidate_flags_and_why(
            opt_report=fake_opt,
            geom=SimpleNamespace(workload=fake_wl),
            ctx_size=8192,
            slots=1,
            topology_class="discrete_cuda",
            gpu_arch="sm_86",
            phys_cores=8,
            usable_gpu_mib=7000.0,
            model_arg="model.gguf",
            drafter_arg=None,
            backend_recs=[],
        )
        self.assertIn("-ngl", flags)
        self.assertEqual(flags[flags.index("-ngl") + 1], "20")
        self.assertEqual(knobs["ngl"], 20)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dense_gguf = _write_synthetic_gguf(root / "dense-8b.gguf", model_name="Dense-8B", n_layers=32)

            # Missing --drafter must NOT fabricate 420 MiB
            with self.assertRaises(FileNotFoundError):
                run_autopilot(
                    model_path=dense_gguf,
                    drafter_path=root / "does_not_exist_drafter.gguf",
                    profile="rtx3090",
                    plan_only=True,
                    out_dir=root / "bad_draft",
                    quiet=True,
                )

            # Omitted --drafter -> 0.0 MiB drafter footprint, even on preset workload
            summary = run_autopilot(
                workload_preset="qwen36-35b-a3b",
                profile="p52",
                drafter_path=None,
                plan_only=True,
                out_dir=root / "p52_nodraft",
                quiet=True,
            )
            st1 = summary["stage1_plan"]
            self.assertIsNone(st1["drafter_summary"])
            self.assertEqual(st1["drafter_weight_mib"], 0.0)
            self.assertEqual(st1["model_summary"]["drafter_weight_mib"], 0.0)
            self.assertEqual(st1["selected_knobs"]["spec_draft_n_max"], 0)
            self.assertNotIn("-md", st1["recommended_flags"])
            self.assertNotIn("--spec-type", st1["recommended_flags"])

            # long_ctx tier must not silently duplicate speed tier on tight 4 GiB P52
            cands = {c["tier"]: c for c in st1["pareto_candidates"]}
            speed_c = cands["speed"]
            long_c = cands["long_ctx"]
            if long_c["feasible"]:
                self.assertGreater(long_c["ctx_size"], speed_c["ctx_size"])
            else:
                self.assertEqual(long_c["status"], "infeasible")
                self.assertEqual(long_c["placement"], "infeasible")

    def test_stage15_propagation_physics_proxy_label_and_llama_bench_target(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dense_gguf = _write_synthetic_gguf(root / "qwen-8b.gguf", model_name="Qwen-8B", n_layers=32)

            # 1) Without sweep_runner: explicitly labeled physics_proxy_projection & empirical=False
            out_proxy = root / "proxy_out"
            buf_proxy = io.StringIO()
            sum_proxy = run_autopilot(
                model_path=dense_gguf,
                profile="rtx3090",
                plan_only=True,
                sweep=True,
                out_dir=out_proxy,
                stream=buf_proxy,
            )
            sw_p = sum_proxy["stage1_5_sweep"]
            self.assertEqual(sw_p["mode"], "physics_proxy_projection")
            self.assertEqual(sw_p["evaluation_mode"], "physics_proxy_projection")
            self.assertFalse(sw_p["empirical"])
            self.assertIn("physics_proxy_projection", buf_proxy.getvalue())
            self.assertIn("empirical=False", buf_proxy.getvalue())
            report_md = (out_proxy / "autopilot_report.md").read_text(encoding="utf-8")
            self.assertIn("physics_proxy_projection", report_md)

            # 2) With sweep_runner: winning params propagate to Stage 2 (--run-ab) and Stage 3 artifacts
            def _prefer_custom(params: dict[str, Any]) -> float:
                score = 20.0
                if params.get("ubatch") == 2048:
                    score += 10.0
                if params.get("threads") == 6:
                    score += 5.0
                if params.get("kv_dtype") == "f16":
                    score += 4.0
                if params.get("mmap_mode") == "no-mmap":
                    score += 3.0
                return score

            fake_bin_dir = root / "bin"
            fake_bin_dir.mkdir()
            fake_srv = fake_bin_dir / "llama-server"
            fake_srv.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_bench = fake_bin_dir / "llama-bench"
            fake_bench.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            self.assertEqual(resolve_llama_bench_bin(str(fake_srv)), str(fake_bench))

            captured_ab: dict[str, Any] = {}

            def _capture_ab(**kwargs: Any) -> dict[str, Any]:
                captured_ab.update(kwargs)
                return {
                    "label": kwargs["label"],
                    "pairs_executed": 3,
                    "off_values": [20.0, 20.1, 19.9],
                    "on_values": [28.0, 28.2, 28.1],
                    "pair_order": ["OFF/ON", "ON/OFF", "OFF/ON"],
                    "parity_status": "BIT_EXACT",
                    "peak_vram_mib": 12000.0,
                    "max_swap_delta_kb": 0,
                    "gate_passed": True,
                    "failure_reasons": [],
                    "stats": {"pct_delta": 40.5, "ci_low_pct": 39.0, "ci_high_pct": 42.0, "stat_verdict": "STAT_WIN"},
                }

            out_meas = root / "meas_out"
            sum_meas = run_autopilot(
                model_path=dense_gguf,
                profile="rtx3090",
                llama_server_bin=str(fake_srv),
                plan_only=False,
                run_ab=True,
                sweep=True,
                sweep_runner=_prefer_custom,
                ab_runner=_capture_ab,
                out_dir=out_meas,
                quiet=True,
            )
            sw_m = sum_meas["stage1_5_sweep"]
            self.assertEqual(sw_m["mode"], "measured")
            self.assertTrue(sw_m["empirical"])
            self.assertTrue(sw_m["applied_to_stage2_and_3"])
            self.assertEqual(sum_meas["stage1_plan"]["selected_knobs"]["ubatch"], 2048)
            self.assertEqual(sum_meas["stage1_plan"]["selected_knobs"]["threads"], 6)
            self.assertEqual(sum_meas["stage1_plan"]["selected_knobs"]["kv_dtype"], "f16")
            self.assertEqual(sum_meas["stage1_plan"]["selected_knobs"]["load_mode"], "none")

            # Stage 3 preset.ini and run_optimized.sh got the sweep winners
            ini_txt = (out_meas / "autopilot_preset.ini").read_text(encoding="utf-8")
            self.assertIn("ubatch-size = 2048", ini_txt)
            self.assertIn("threads = 6", ini_txt)
            self.assertIn("cache-type-k = f16", ini_txt)
            self.assertIn("no-mmap = true", ini_txt)
            sh_txt = (out_meas / "run_optimized.sh").read_text(encoding="utf-8")
            sh_norm = " ".join(sh_txt.replace("\\\n", " ").split())
            self.assertIn("-ub 2048", sh_norm)
            self.assertIn("-t 6", sh_norm)
            self.assertIn("-ctk f16", sh_norm)
            self.assertIn("--no-mmap", sh_norm)

            # Stage 2 used sibling llama-bench (NOT llama-server) with sweep params
            cmd_on = captured_ab["cmd_on"]
            self.assertIsInstance(cmd_on, list)
            self.assertEqual(Path(cmd_on[0]).name, "llama-bench")
            self.assertIn("-o", cmd_on)
            self.assertIn("json", cmd_on)
            self.assertIn("2048", cmd_on[cmd_on.index("-ub") + 1 : cmd_on.index("-ub") + 2])
            self.assertIn("f16", cmd_on[cmd_on.index("-ctk") + 1 : cmd_on.index("-ctk") + 2])
            self.assertIn("0", cmd_on[cmd_on.index("-mmp") + 1 : cmd_on.index("-mmp") + 2])
            self.assertIn("1", cmd_on[cmd_on.index("-fa") + 1 : cmd_on.index("-fa") + 2])
            self.assertNotIn("-lm", cmd_on)

            # 3) Missing sibling llama-bench without override errors/skips cleanly instead of running llama-server
            no_bench_srv = root / "only_srv_dir" / "llama-server"
            no_bench_srv.parent.mkdir()
            no_bench_srv.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            sum_nobench = run_autopilot(
                model_path=dense_gguf,
                profile="rtx3090",
                llama_server_bin=str(no_bench_srv),
                plan_only=False,
                run_ab=True,
                which_fn=lambda _: None,
                out_dir=root / "nobench_out",
                quiet=True,
            )
            self.assertEqual(sum_nobench["stage2_ab_gate"]["status"], "SKIPPED_MISSING_LLAMA_BENCH")
            self.assertFalse(sum_nobench["stage2_ab_gate"]["gate_passed"])
            self.assertIn("llama-bench", sum_nobench["stage2_ab_gate"]["instructions"])

    def test_memory_watch_safety_void_and_aa_self_determinism(self) -> None:
        # evaluate_safety_void hard breaches
        self.assertEqual(
            evaluate_safety_void(3400.0, 3900.0, 2048.0, 98304.0, 0, allow_swap=False),
            {"void": False, "verdict": "SAFE", "reasons": []},
        )
        vram_bad = evaluate_safety_void(3950.0, 3900.0, 0.0, None, 0)
        self.assertTrue(vram_bad["void"])
        self.assertEqual(vram_bad["verdict"], "VOID")
        gtt_bad = evaluate_safety_void(500.0, 512.0, 100000.0, 98304.0, 0)
        self.assertTrue(gtt_bad["void"])
        self.assertEqual(gtt_bad["verdict"], "VOID")
        swap_bad = evaluate_safety_void(500.0, 3900.0, None, None, 128, allow_swap=False)
        self.assertTrue(swap_bad["void"])
        self.assertEqual(swap_bad["verdict"], "VOID")
        swap_ok = evaluate_safety_void(500.0, 3900.0, None, None, 128, allow_swap=True)
        self.assertFalse(swap_ok["void"])

        # A/A self-determinism check
        self.assertEqual(check_aa_self_determinism(["tokA", "tokB"], ["tokA", "tokB"]), "BIT_EXACT_ELIGIBLE")
        self.assertEqual(check_aa_self_determinism(["tokA", "tokB"], ["tokA", "tokC"]), "STATISTICAL_KLD_REQUIRED")
        self.assertEqual(check_aa_self_determinism([], []), "STATISTICAL_KLD_REQUIRED")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            drm = root / "drm"
            card_dev = drm / "card10" / "device"
            card_dev.mkdir(parents=True)
            (card_dev / "mem_info_vram_used").write_text(str(256 * 1024 * 1024) + "\n", encoding="utf-8")
            (card_dev / "mem_info_gtt_used").write_text(str(4096 * 1024 * 1024) + "\n", encoding="utf-8")

            proc = root / "proc"
            pdir = proc / "4242"
            pdir.mkdir(parents=True)
            (pdir / "status").write_text("Name:\ttest\nVmSwap:\t   512 kB\n", encoding="utf-8")

            with MemoryWatch(
                poll_interval_ms=20,
                pid=4242,
                drm_root=drm,
                proc_root=proc,
                nvml_sampler=lambda: 3980.0,
                enable_nvml=False,
            ) as mw:
                snap = mw.sample_once()
                self.assertAlmostEqual(snap["vram_used_mib"], 3980.0, places=1)
                self.assertAlmostEqual(snap["gtt_used_mib"], 4096.0, places=1)
                self.assertEqual(snap["vm_swap_kb"], 512)
            safety = mw.check_safety(vram_cap_mib=3900.0, gtt_cap_mib=2048.0, allow_swap=False)
            self.assertTrue(safety["void"])
            self.assertEqual(safety["verdict"], "VOID")
            self.assertEqual(len(safety["reasons"]), 3)

            # Stage 2 VOID suppresses deltas & rankings completely
            def _void_ab_runner(**kwargs: Any) -> dict[str, Any]:
                return {
                    "label": kwargs["label"],
                    "pairs_executed": 3,
                    "off_values": [10.0, 10.0, 10.0],
                    "on_values": [15.0, 15.0, 15.0],
                    "pair_order": ["OFF/ON", "ON/OFF", "OFF/ON"],
                    "parity_status": "BIT_EXACT",
                    "peak_vram_mib": 4100.0,
                    "max_swap_delta_kb": 64,
                    "gate_passed": True,
                    "failure_reasons": [],
                    "stats": {"pct_delta": 50.0, "stat_verdict": "STAT_WIN"},
                }

            dense_gguf = _write_synthetic_gguf(root / "dense.gguf", n_layers=16)
            sum_void = run_autopilot(
                model_path=dense_gguf,
                profile="p52",
                vram_cap_mib=3900.0,
                plan_only=False,
                run_ab=True,
                ab_runner=_void_ab_runner,
                out_dir=root / "void_out",
                quiet=True,
            )
            st2 = sum_void["stage2_ab_gate"]
            self.assertEqual(st2["verdict"], "VOID")
            self.assertTrue(st2["void"])
            self.assertFalse(st2["gate_passed"])
            self.assertIsNone(st2["stats"])
            self.assertEqual(st2["off_values"], [])
            self.assertEqual(st2["on_values"], [])

    def test_cpu_only_kept_ledger_entry_and_gpu_cap_enforcement(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "cpu_ledger.jsonl"
            cpu_zero = LedgerEntry(
                seq=0,
                timestamp_utc="2026-11-29T00:00:00Z",
                slice_id="CPU_SLICE_1",
                hardware_profile="epyc-cpu-only",
                target_model="Dense-8B",
                hypothesis="Enable AVX512 repacking",
                kill_switch="ORION_CPU_REPACK",
                verdict="KEPT",
                ab_pairs_won=3,
                ab_pairs_total=3,
                pp_delta_pct=8.5,
                tg_delta_pct=6.2,
                parity_status="BIT_EXACT",
                kld_delta=None,
                peak_vram_mib=0,
                vram_cap_mib=0,
                vm_swap_kb=0,
                unit_tests_passed="10/10",
                notes="CPU-only run with 0 MiB VRAM cap",
            )
            append_entry(lp, cpu_zero, enforce_invariants=True)
            cpu_none_peak = LedgerEntry(
                seq=0,
                timestamp_utc="2026-11-29T00:01:00Z",
                slice_id="CPU_SLICE_2",
                hardware_profile="host-server",
                target_model="Dense-8B",
                hypothesis="NUMA pin",
                kill_switch="ORION_NUMA_PIN",
                verdict="KEPT",
                ab_pairs_won=3,
                ab_pairs_total=3,
                pp_delta_pct=2.1,
                tg_delta_pct=3.4,
                parity_status="BIT_EXACT",
                kld_delta=None,
                peak_vram_mib=None,
                vram_cap_mib=0,
                vm_swap_kb=0,
                unit_tests_passed="10/10",
                metadata={"cpu_only": True},
            )
            append_entry(lp, cpu_none_peak, enforce_invariants=True)
            ver = verify_ledger(lp, min_entries=2)
            self.assertTrue(ver["ok"], msg=ver["issues"])

            # GPU profile with vram_cap_mib=0 MUST still fail!
            bad_gpu = LedgerEntry(
                seq=0,
                timestamp_utc="2026-11-29T00:02:00Z",
                slice_id="GPU_BAD_CAP",
                hardware_profile="orion-p52",
                target_model="Dense-8B",
                hypothesis="Invalid zero cap on GPU",
                kill_switch="KS",
                verdict="KEPT",
                ab_pairs_won=3,
                ab_pairs_total=3,
                pp_delta_pct=1.0,
                tg_delta_pct=1.0,
                parity_status="BIT_EXACT",
                kld_delta=None,
                peak_vram_mib=0,
                vram_cap_mib=0,
                vm_swap_kb=0,
                unit_tests_passed="10/10",
            )
            with self.assertRaises(ValueError):
                append_entry(lp, bad_gpu, enforce_invariants=True)

    def test_zero_numpy_cli_smoke_fit_autopilot_and_evolve_audit(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as td:
            out_ap = Path(td) / "no_np_ap"
            script = (
                "import sys\n"
                "sys.modules['numpy'] = None\n"
                "from orion_opt_lab import cli\n"
                "rc_fit = cli.main(['fit', '--profile', 'strix-halo'])\n"
                "assert rc_fit == 0, f'fit rc={rc_fit}'\n"
                "rc_ap = cli.main(['autopilot', '--workload', 'qwen36-35b-a3b', '--profile', 'rtx3090', "
                "'--plan-only', '--out-dir', sys.argv[1]])\n"
                "assert rc_ap == 0, f'autopilot rc={rc_ap}'\n"
            )
            proc = subprocess.run(
                [sys.executable, "-B", "-c", script, str(out_ap)],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            self.assertIn("ORION AUTOPILOT // STAGE 0", proc.stdout)
            self.assertTrue((out_ap / "autopilot_summary.json").is_file())

            # evolve record without explicit --stages-passed emits explicit audit warning & is not promoted
            arch_p = Path(td) / "ev_arch.jsonl"
            with redirect_stdout(io.StringIO()):
                self.assertEqual(cli_main(["evolve", "init", str(arch_p), "--slice-id", "S1"]), 0)
            out_ev = io.StringIO()
            err_ev = io.StringIO()
            with redirect_stdout(out_ev), redirect_stderr(err_ev):
                rc_ev = cli_main(
                    [
                        "evolve",
                        "record",
                        str(arch_p),
                        "--cand-id",
                        "c1",
                        "--slice-id",
                        "S1",
                        "--mutation",
                        "test",
                        "--regs",
                        "40",
                        "--occ",
                        "50.0",
                        "--bw",
                        "60.0",
                        "--speedup",
                        "5.0",
                    ]
                )
            self.assertEqual(rc_ev, 2)
            ev_data = json.loads(out_ev.getvalue())
            self.assertFalse(ev_data["stages_passed_explicit"])
            self.assertFalse(ev_data["all_stages_passed"])
            self.assertFalse(ev_data["promoted_to_elite"])
            self.assertIn("--stages-passed", ev_data["audit_warning"])
            self.assertIn("--stages-passed", err_ev.getvalue())

    def test_autopilot_missing_local_model_hf_routing_full_path_and_fork_flags(self) -> None:
        from orion_opt_lab.autopilot import _build_run_script
        from orion_opt_lab.model_fit import FitModelSpec

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) Non-existent local model raises FileNotFoundError (NO silent qwen36 substitution)
            with self.assertRaises(FileNotFoundError):
                run_autopilot(
                    model_path=root / "missing_model.gguf",
                    profile="rtx3090",
                    plan_only=True,
                    out_dir=root / "missing_out",
                    quiet=True,
                )

            # 2) Full resolved path preserved in llama-bench, run_optimized.sh, autopilot_preset.ini
            (root / "sub").mkdir(parents=True, exist_ok=True)
            dense_gguf = _write_synthetic_gguf(root / "sub" / "my-model.gguf", model_name="My-Model", n_layers=32)
            draft_gguf = _write_synthetic_gguf(root / "sub" / "my-draft.gguf", model_name="My-Draft", n_layers=4)
            srv_dir = root / "bin"
            srv_dir.mkdir(parents=True, exist_ok=True)
            srv_bin = srv_dir / "llama-server"
            bench_bin = srv_dir / "llama-bench"
            srv_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            bench_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

            captured_ab: dict[str, Any] = {}

            def _fake_ab(**kwargs: Any) -> dict[str, Any]:
                captured_ab.update(kwargs)
                return {
                    "pairs_executed": 3,
                    "gate_passed": True,
                    "off_values": [100.0, 100.1, 100.2],
                    "on_values": [125.0, 125.1, 125.2],
                    "pair_order": ["AB", "BA", "AB"],
                    "peak_vram_mib": 12000.0,
                    "max_swap_delta_kb": 0,
                    "parity_status": "BIT_EXACT",
                    "stats": {"stat_verdict": "STAT_WIN", "pct_delta": 25.0, "ci_low_pct": 24.0, "ci_high_pct": 26.0},
                }

            sum_stock = run_autopilot(
                model_path=dense_gguf,
                drafter_path=draft_gguf,
                llama_server_bin=str(srv_bin),
                orion_fork=False,
                profile="rtx3090",
                plan_only=False,
                run_ab=True,
                ab_runner=_fake_ab,
                out_dir=root / "stock_out",
                quiet=True,
            )
            resolved_model = str(dense_gguf.resolve())
            resolved_draft = str(draft_gguf.resolve())
            flags_stock = sum_stock["stage1_plan"]["recommended_flags"]
            self.assertEqual(flags_stock[flags_stock.index("-m") + 1], resolved_model)
            self.assertEqual(flags_stock[flags_stock.index("-md") + 1], resolved_draft)
            self.assertIn("--draft-max", flags_stock)
            self.assertNotIn("--spec-draft-n-max", flags_stock)
            self.assertNotIn("--spec-type", flags_stock)
            self.assertNotIn("--moe-cache-mib", flags_stock)

            cmd_off = captured_ab["cmd_off"]
            cmd_on = captured_ab["cmd_on"]
            self.assertEqual(cmd_off[cmd_off.index("-m") + 1], resolved_model)
            self.assertEqual(cmd_on[cmd_on.index("-m") + 1], resolved_model)
            self.assertIn("-mmp", cmd_on)
            self.assertIn("-fa", cmd_on)

            sh_txt = (root / "stock_out" / "run_optimized.sh").read_text(encoding="utf-8")
            ini_txt = (root / "stock_out" / "autopilot_preset.ini").read_text(encoding="utf-8")
            self.assertIn("DEFAULT_LLAMA_SERVER=", sh_txt)
            self.assertIn('LLAMA_SERVER="${LLAMA_SERVER:-${DEFAULT_LLAMA_SERVER}}"', sh_txt)
            self.assertIn(resolved_model, sh_txt)
            self.assertIn(f"model = {resolved_model}", ini_txt)
            self.assertIn(f"model-draft = {resolved_draft}", ini_txt)
            self.assertNotIn("moe-cache-mib =", ini_txt)

            # 3) orion_fork=True enables fork-only flags (--moe-cache-mib, --spec-type/--spec-draft-n-max)
            sum_fork = run_autopilot(
                workload_preset="qwen36-35b-a3b",
                drafter_path=draft_gguf,
                profile="p52",
                orion_fork=True,
                plan_only=True,
                out_dir=root / "fork_p52",
                quiet=True,
            )
            fork_flags = sum_fork["stage1_plan"]["recommended_flags"]
            self.assertIn("--moe-cache-mib", fork_flags)
            self.assertIn("--spec-draft-n-max", fork_flags)
            self.assertNotIn("--draft-max", fork_flags)
            self.assertIn("moe-cache-mib =", (root / "fork_p52" / "autopilot_preset.ini").read_text(encoding="utf-8"))

            # Also verify self-draft (no -md) gates --spec-type draft-dflash2 + --spec-draft-n-max behind orion_fork
            fake_opt = {
                "stage1_static_config": {"placement": "full_gpu", "kv_dtype": "q8_0", "ubatch": 1024, "moe_cache_mib": 0},
                "model_summary": {"draft_kind": "draft-dflash2"},
                "stage2_online_policy": {"table": [{"k_star": 5}]},
            }
            fake_geom = SimpleNamespace(
                workload=SimpleNamespace(is_sparse_moe=False, n_layers=32, total_weight_mib=4000.0, token_embd_mib=100.0)
            )
            f_stock, _, _, _ = _build_candidate_flags_and_why(
                opt_report=fake_opt, geom=fake_geom, ctx_size=8192, slots=1,
                topology_class="discrete_cuda", gpu_arch="sm_86", phys_cores=8, usable_gpu_mib=23000.0,
                model_arg="/abs/m.gguf", drafter_arg=None, backend_recs=[], orion_fork=False,
            )
            self.assertIn("--draft-max", f_stock)
            self.assertNotIn("--spec-type", f_stock)
            self.assertNotIn("--spec-draft-n-max", f_stock)

            f_fork, _, _, _ = _build_candidate_flags_and_why(
                opt_report=fake_opt, geom=fake_geom, ctx_size=8192, slots=1,
                topology_class="discrete_cuda", gpu_arch="sm_86", phys_cores=8, usable_gpu_mib=23000.0,
                model_arg="/abs/m.gguf", drafter_arg=None, backend_recs=[], orion_fork=True,
            )
            self.assertIn("--spec-type", f_fork)
            self.assertIn("draft-dflash2", f_fork)
            self.assertIn("--spec-draft-n-max", f_fork)
            self.assertNotIn("--draft-max", f_fork)

            # 4) hf:// URI routes via inspect_remote_hf_model cleanly
            seen_hf: list[str] = []
            hf_spec = FitModelSpec(
                model_name="Remote-Qwen-14B",
                quant="Q4_K_M",
                params_b=14.0,
                total_weight_mib=8200.0,
                shared_weight_mib=8000.0,
                token_embd_mib=200.0,
                n_layers=40,
                n_kv_layers=40,
                kv_elems_per_layer_per_token=1024,
                d_model=5120,
                native_ctx=32768,
                source="hf://org/Remote-Qwen-14B/model.gguf",
            )

            def _fake_inspect(uri: str) -> FitModelSpec:
                seen_hf.append(uri)
                return hf_spec

            sum_hf = run_autopilot(
                model_path="hf://org/Remote-Qwen-14B/model.gguf",
                profile="rtx3090",
                plan_only=True,
                hf_inspect_fn=_fake_inspect,
                out_dir=root / "hf_out",
                quiet=True,
            )
            self.assertEqual(seen_hf, ["hf://org/Remote-Qwen-14B/model.gguf"])
            self.assertEqual(sum_hf["stage1_plan"]["model_summary"]["source"], "hf_remote")
            self.assertEqual(sum_hf["stage1_plan"]["model_summary"]["path"], "hf://org/Remote-Qwen-14B/model.gguf")

            # 5) Shell injection defense & unsafe env key rejection
            script_safe = _build_run_script(
                llama_server_bin="llama-server; rm -rf /\n#injected\x1b[31m",
                flags=["-m", "model.gguf"],
                env_vars={"GOOD_KEY_1": "val\x1b[31m\nok"},
                profile_name="rtx3090\n#bad",
                topology_class="discrete_cuda",
            )
            self.assertNotIn("\x1b", script_safe)
            self.assertNotIn("\n#injected", script_safe)
            self.assertIn("DEFAULT_LLAMA_SERVER='", script_safe)
            self.assertEqual(script_safe.count("rm -rf /"), 1)
            with self.assertRaises(ValueError):
                _build_run_script(
                    llama_server_bin="llama-server",
                    flags=["-m", "x"],
                    env_vars={"BAD;KEY": "1"},
                    profile_name="rtx3090",
                    topology_class="discrete_cuda",
                )

            # 6) MemoryWatch records telemetry_errors, traces child PID swap, & rejects symlinks
            mock_proc = root / "mock_proc"
            (mock_proc / "1000").mkdir(parents=True)
            (mock_proc / "1000" / "status").write_text("Name:\tparent\nPPid:\t1\nVmSwap:\t0 kB\n", encoding="utf-8")
            (mock_proc / "2000").mkdir(parents=True)
            (mock_proc / "2000" / "status").write_text("Name:\tchild\nPPid:\t1000\nVmSwap:\t4096 kB\n", encoding="utf-8")

            def _boom_nvml() -> float | None:
                raise RuntimeError("nvml_probe_boom")

            mw = MemoryWatch(pid=1000, proc_root=mock_proc, drm_root=root / "nodrm", nvml_sampler=_boom_nvml)
            snap = mw.sample_once()
            self.assertEqual(snap["vm_swap_kb"], 4096)
            ws = mw.summary()
            self.assertGreaterEqual(ws["telemetry_error_count"], 1)
            self.assertTrue(any("nvml_probe_boom" in e for e in ws["telemetry_errors"]))

            # Symlink rejection on autopilot summary write
            sym_dir = root / "sym_out"
            sym_dir.mkdir()
            real_target = root / "victim.json"
            real_target.write_text("keep", encoding="utf-8")
            try:
                (sym_dir / "autopilot_summary.json").symlink_to(real_target)
            except (OSError, NotImplementedError):
                pass
            else:
                with self.assertRaises(OSError):
                    run_autopilot(
                        workload_preset="qwen36-35b-a3b",
                        profile="rtx3090",
                        plan_only=True,
                        out_dir=sym_dir,
                        quiet=True,
                    )
                self.assertEqual(real_target.read_text(encoding="utf-8"), "keep")


if __name__ == "__main__":
    unittest.main()
