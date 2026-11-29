"""Cross-hardware unit tests for multi-vendor roofline, discovery, and `orion-opt-lab autopilot`.

100% CPU-only (zero GPU allocation, zero real host mutation, zero PII).
"""

from __future__ import annotations

import io
import json
import os
import stat
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from orion_opt_lab.autopilot import (
    MAX_BOX_WIDTH,
    build_physics_pruned_l9_sweep,
    render_autopilot_glass_box,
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

                # run_optimized.sh executable bit
                mode = os.stat(out_dir / "run_optimized.sh").st_mode
                self.assertTrue(bool(mode & stat.S_IXUSR), msg=f"not executable: {prof}")

                # 3 Pareto candidates: speed, long_ctx, multi_slot
                tiers = [c["tier"] for c in summary["stage1_plan"]["pareto_candidates"]]
                self.assertEqual(tiers, ["speed", "long_ctx", "multi_slot"], msg=prof)

                # Hardware-specific assertions
                knobs = summary["stage1_plan"]["selected_knobs"]
                flags = summary["stage1_plan"]["recommended_flags"]
                if prof == "p52":
                    self.assertEqual(knobs["placement"], "hybrid_moe_cache")
                    self.assertIn("--moe-cache-mib", flags)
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


if __name__ == "__main__":
    unittest.main()
