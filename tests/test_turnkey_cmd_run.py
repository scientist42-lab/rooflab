"""Zero-GPU, zero-NumPy unit tests for `rooflab cmd` and `rooflab run` (`rooflab.turnkey`).

Covers synthetic minimal GGUF v3 headers:
  - Standard dense and sparse MoE models (< 0.1s parse, 0 MiB VRAM)
  - Lazy-PLE detection (`per_layer_token_embd.weight` -> `--lazy-mode auto`)
  - 1L-MTP detection (`blk.40.*`, `qwen4exp`, `nextn_predict_layers` -> `--spec-draft-n-max 1`)
  - Non-MTP 48L model false-positive guard (`blk.40.*` inside 48L model)
  - CUDA arch specificity (`sm_86` -> `ORION_DISABLE_R2_SM86=1` vs `sm_89`/`sm_90`)
  - VRAM overflow warnings (dense partial offload, MoE hybrid offload, excessive `--ctx`)
  - NVIDIA P2 memory clock clamp warning via mocked `nvidia-smi`
  - Safe `--dry-run` default vs mocked `--exec` and missing `--bin` validation
  - Strict zero-`numpy` CLI execution and finite JSON output
"""

from __future__ import annotations

import io
import json
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest import mock

from rooflab.cli import build_parser, main
from rooflab.turnkey import (
    build_turnkey_plan,
    execute_turnkey_plan,
    inspect_gguf_turnkey,
    render_turnkey_plan,
    turnkey_plan_to_json,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _pack_gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_synthetic_gguf(
    path: pathlib.Path,
    *,
    arch: str = "llama",
    name: str = "Synthetic-8B-Q4_K",
    n_layers: int = 32,
    n_exp: int = 0,
    k_act: int = 0,
    tensor_bytes_mib: float = 4800.0,
    include_ple: bool = False,
    ple_mib: float = 640.0,
    extra_tensors: list[tuple[str, tuple[int, ...], int]] | None = None,
    extra_kvs: list[tuple[str, int, bytes]] | None = None,
    native_ctx: int = 65536,
) -> pathlib.Path:
    """Create a tiny valid GGUF v3 header + tensor table on disk (~1-2 KiB)."""
    kvs: list[tuple[str, int, bytes]] = [
        ("general.architecture", 8, _pack_gguf_str(arch)),
        ("general.name", 8, _pack_gguf_str(name)),
        (f"{arch}.block_count", 4, struct.pack("<I", n_layers)),
        (f"{arch}.embedding_length", 4, struct.pack("<I", 4096)),
        (f"{arch}.attention.head_count_kv", 4, struct.pack("<I", 8)),
        (f"{arch}.attention.key_length", 4, struct.pack("<I", 128)),
        (f"{arch}.context_length", 4, struct.pack("<I", native_ctx)),
    ]
    if n_exp > 0:
        kvs.append((f"{arch}.expert_count", 4, struct.pack("<I", n_exp)))
        kvs.append((f"{arch}.expert_used_count", 4, struct.pack("<I", k_act)))
    if extra_kvs:
        kvs.extend(extra_kvs)

    # Q4_K (type 12): 256 elems -> 144 bytes
    target_bytes = max(144, int(tensor_bytes_mib * 1024 * 1024))
    n_blocks = max(1, target_bytes // 144)
    n_elems = n_blocks * 256

    tensors: list[tuple[str, tuple[int, ...], int]] = [
        ("token_embd.weight", (4096, 32768), 12),
    ]
    if n_exp > 0:
        shared_elems = max(256, (int(n_elems * 0.12) // 256) * 256)
        exp_elems = max(256, ((n_elems - shared_elems) // 256) * 256)
        tensors.append(("blk.0.attn_q.weight", (shared_elems,), 12))
        tensors.append(("blk.0.ffn_gate_exps.weight", (exp_elems,), 12))
    else:
        tensors.append(("blk.0.ffn_gate.weight", (n_elems,), 12))

    if include_ple:
        ple_bytes = max(144, int(ple_mib * 1024 * 1024))
        ple_elems = max(256, (ple_bytes // 144) * 256)
        tensors.append(("per_layer_token_embd.weight", (ple_elems,), 12))

    if extra_tensors:
        tensors.extend(extra_tensors)

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for k, vt, raw_v in kvs:
        buf += _pack_gguf_str(k)
        buf += struct.pack("<I", vt)
        buf += raw_v

    offset = 0
    for tname, dims, tid in tensors:
        buf += _pack_gguf_str(tname)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", int(d))
        buf += struct.pack("<IQ", int(tid), int(offset))
        offset += 64

    path.write_bytes(bytes(buf))
    return path


def _make_nvidia_smi_runner(
    *,
    gpu_name: str = "NVIDIA GeForce RTX 3090",
    vram_total_mib: int = 24576,
    vram_used_mib: int = 512,
    vram_free_mib: int = 24064,
    compute_cap: str = "8.6",
    pcie_gen: int = 4,
    pcie_width: int = 16,
    pstate: str = "P0",
    mem_clk_mhz: int = 9751,
    max_mem_clk_mhz: int = 9751,
) -> object:
    """Create a deterministic mock subprocess.run for nvidia-smi queries."""

    def _runner(cmd: list[str], **_kwargs: object) -> SimpleNamespace:
        joined = " ".join(str(x) for x in cmd)
        if "nvidia-smi" in joined and "compute_cap" in joined:
            out = (
                f"{gpu_name}, {vram_total_mib}, {vram_used_mib}, {vram_free_mib}, "
                f"{compute_cap}, {pcie_gen}, {pcie_width}\n"
            )
            return SimpleNamespace(returncode=0, stdout=out, stderr="")
        if "nvidia-smi" in joined and "clocks.current.memory" in joined:
            out = (
                f"0, GPU-TEST-0001, {pstate}, {mem_clk_mhz}, {max_mem_clk_mhz}, "
                f"{pcie_gen}, {pcie_gen}, {pcie_width}, {pcie_width}\n"
            )
            return SimpleNamespace(returncode=0, stdout=out, stderr="")
        return SimpleNamespace(returncode=1, stdout="", stderr="unsupported")

    return _runner


class TestTurnkeyCmdAndRun(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = pathlib.Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_standard_dense_and_moe_gguf_header_inspection_and_rationales(self) -> None:
        dense_path = _write_synthetic_gguf(
            self.tmp_dir / "dense-8b-q4k.gguf",
            arch="llama",
            name="Dense-8B-Q4K",
            n_layers=32,
            tensor_bytes_mib=4800.0,
        )
        moe_path = _write_synthetic_gguf(
            self.tmp_dir / "moe-26b-q4k.gguf",
            arch="gemma4moe",
            name="MoE-26B-A4B",
            n_layers=30,
            n_exp=128,
            k_act=8,
            tensor_bytes_mib=13200.0,
        )

        spec_d, feat_d = inspect_gguf_turnkey(dense_path)
        self.assertEqual(spec_d.architecture, "llama")
        self.assertFalse(feat_d.is_sparse_moe)
        self.assertFalse(feat_d.has_lazy_ple)
        self.assertFalse(feat_d.has_1l_mtp)
        self.assertLess(feat_d.parse_time_ms, 100.0)

        plan_d = build_turnkey_plan(dense_path, profile="rtx3090", port=8081)
        self.assertEqual(plan_d.placement_mode, "FULL_GPU")
        self.assertFalse(plan_d.vram_overflow)
        self.assertEqual(plan_d.ngl_selected, 99)
        self.assertEqual(plan_d.env_vars.get("ORION_DISABLE_R2_SM86"), "1")
        self.assertIn("-ngl 99", plan_d.shell_command)
        self.assertIn("-fa on", plan_d.shell_command)
        self.assertIn("-ctk q8_0 -ctv q8_0", plan_d.shell_command)
        self.assertIn("--backend-sampling", plan_d.shell_command)
        self.assertIn("--port 8081", plan_d.shell_command)
        self.assertNotIn("--lazy-mode", plan_d.shell_command)
        self.assertNotIn("--spec-draft-n-max", plan_d.shell_command)
        self.assertGreaterEqual(len(plan_d.rationales), 7)
        for r in plan_d.rationales:
            self.assertTrue(r.flag.strip())
            self.assertTrue(r.rationale.strip())
            self.assertNotIn("\n", r.rationale)

        plan_m = build_turnkey_plan(moe_path, profile="rtx3090")
        self.assertTrue(plan_m.features.is_sparse_moe)
        self.assertEqual(plan_m.features.expert_count, 128)
        self.assertEqual(plan_m.features.experts_active, 8)
        self.assertEqual(plan_m.placement_mode, "FULL_GPU")
        self.assertFalse(plan_m.vram_overflow)
        rendered = render_turnkey_plan(plan_m, version="0.6.2")
        self.assertIn("MoE 8/128", rendered)
        self.assertNotIn("\u2014", rendered)
        self.assertNotIn("\u2013", rendered)

    def test_lazy_ple_detection_emits_lazy_mode_auto(self) -> None:
        ple_path = _write_synthetic_gguf(
            self.tmp_dir / "gemma4-e4b-ple.gguf",
            arch="gemma4",
            name="Gemma-4-E4B-IT",
            n_layers=35,
            tensor_bytes_mib=3200.0,
            include_ple=True,
            ple_mib=1100.0,
        )
        plan = build_turnkey_plan(ple_path, profile="rtx3090")
        self.assertTrue(plan.features.has_lazy_ple)
        self.assertGreater(plan.features.ple_mib, 500.0)
        self.assertIn("per_layer_token_embd.weight", plan.features.ple_tensors)
        self.assertIn("--lazy-mode auto", plan.shell_command)
        ple_rats = [r for r in plan.rationales if r.flag == "--lazy-mode auto"]
        self.assertEqual(len(ple_rats), 1)
        self.assertIn("per_layer_token_embd.weight", ple_rats[0].rationale)

    def test_1l_mtp_detection_blk40_qwen4exp_and_48l_negative_guard(self) -> None:
        blk40_path = _write_synthetic_gguf(
            self.tmp_dir / "qwen-40l-mtp.gguf",
            arch="qwen35moe",
            name="Qwen-40L-1L-MTP",
            n_layers=40,
            n_exp=128,
            k_act=8,
            tensor_bytes_mib=14000.0,
            extra_tensors=[("blk.40.ffn_gate.weight", (4096, 256), 12)],
        )
        qwen4_path = _write_synthetic_gguf(
            self.tmp_dir / "qwen4exp-model.gguf",
            arch="qwen4exp",
            name="Qwen4Exp-Test",
            n_layers=40,
            tensor_bytes_mib=12000.0,
        )
        normal_48l_path = _write_synthetic_gguf(
            self.tmp_dir / "inkling-48l-normal.gguf",
            arch="llama",
            name="Normal-48L",
            n_layers=48,
            tensor_bytes_mib=6000.0,
            extra_tensors=[("blk.40.attn_q.weight", (4096, 256), 12)],
        )

        plan_blk40 = build_turnkey_plan(blk40_path, profile="rtx3090")
        self.assertTrue(plan_blk40.features.has_1l_mtp)
        self.assertIn("--spec-draft-n-max 1", plan_blk40.shell_command)
        self.assertIn("blk.40", plan_blk40.features.mtp_reason)

        plan_q4 = build_turnkey_plan(qwen4_path, profile="rtx3090")
        self.assertTrue(plan_q4.features.has_1l_mtp)
        self.assertIn("--spec-draft-n-max 1", plan_q4.shell_command)
        self.assertIn("qwen4exp", plan_q4.features.mtp_reason)

        plan_48l = build_turnkey_plan(normal_48l_path, profile="rtx3090")
        self.assertFalse(plan_48l.features.has_1l_mtp)
        self.assertNotIn("--spec-draft-n-max", plan_48l.shell_command)

    def test_sm86_vs_sm89_and_sm90_env_flag_gating(self) -> None:
        model_path = _write_synthetic_gguf(
            self.tmp_dir / "arch-check.gguf",
            arch="llama",
            name="Arch-Check-8B",
            n_layers=32,
            tensor_bytes_mib=4800.0,
        )

        # Profile-based checks
        plan_86 = build_turnkey_plan(model_path, profile="rtx3090")
        plan_89 = build_turnkey_plan(model_path, profile="rtx4090")
        plan_90 = build_turnkey_plan(model_path, profile="sm_90")

        self.assertEqual(plan_86.gpu_arch, "sm_86")
        self.assertEqual(plan_86.env_vars, {"ORION_DISABLE_R2_SM86": "1"})
        self.assertIn("ORION_DISABLE_R2_SM86=1", plan_86.shell_command)

        self.assertEqual(plan_89.gpu_arch, "sm_89")
        self.assertNotIn("ORION_DISABLE_R2_SM86", plan_89.env_vars)
        self.assertNotIn("ORION_DISABLE_R2_SM86", plan_89.shell_command)

        self.assertEqual(plan_90.gpu_arch, "sm_90")
        self.assertNotIn("ORION_DISABLE_R2_SM86", plan_90.env_vars)
        self.assertNotIn("ORION_DISABLE_R2_SM86", plan_90.shell_command)

        # Live auto-detection checks via mocked nvidia-smi
        which_nvidia = lambda name: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None
        plan_auto_86 = build_turnkey_plan(
            model_path,
            profile="auto",
            cmd_runner=_make_nvidia_smi_runner(gpu_name="NVIDIA GeForce RTX 3090", compute_cap="8.6"),
            which_fn=which_nvidia,
            nvml_probe_fn=lambda _idx: {},
            system_name="Linux",
        )
        plan_auto_89 = build_turnkey_plan(
            model_path,
            profile="auto",
            cmd_runner=_make_nvidia_smi_runner(gpu_name="NVIDIA GeForce RTX 4090", compute_cap="8.9"),
            which_fn=which_nvidia,
            nvml_probe_fn=lambda _idx: {},
            system_name="Linux",
        )
        plan_auto_90 = build_turnkey_plan(
            model_path,
            profile="auto",
            cmd_runner=_make_nvidia_smi_runner(
                gpu_name="NVIDIA H100 SXM",
                vram_total_mib=81920,
                vram_free_mib=80000,
                compute_cap="9.0",
            ),
            which_fn=which_nvidia,
            nvml_probe_fn=lambda _idx: {},
            system_name="Linux",
        )

        self.assertEqual(plan_auto_86.gpu_arch, "sm_86")
        self.assertIn("ORION_DISABLE_R2_SM86=1", plan_auto_86.shell_command)
        self.assertEqual(plan_auto_89.gpu_arch, "sm_89")
        self.assertNotIn("ORION_DISABLE_R2_SM86", plan_auto_89.shell_command)
        self.assertEqual(plan_auto_90.gpu_arch, "sm_90")
        self.assertNotIn("ORION_DISABLE_R2_SM86", plan_auto_90.shell_command)

    def test_vram_overflow_warnings_for_dense_and_moe(self) -> None:
        huge_dense = _write_synthetic_gguf(
            self.tmp_dir / "huge-dense-70b.gguf",
            arch="llama",
            name="Huge-Dense-70B",
            n_layers=80,
            tensor_bytes_mib=36000.0,
        )
        huge_moe = _write_synthetic_gguf(
            self.tmp_dir / "huge-moe-60b.gguf",
            arch="qwen35moe",
            name="Huge-MoE-60B",
            n_layers=40,
            n_exp=256,
            k_act=8,
            tensor_bytes_mib=29000.0,
        )

        plan_dense = build_turnkey_plan(huge_dense, profile="rtx3090", ctx=8192)
        self.assertTrue(plan_dense.vram_overflow)
        self.assertLess(plan_dense.ngl_selected, 80)
        self.assertIn("VRAM_OVERFLOW", [w.code for w in plan_dense.warnings])

        plan_moe = build_turnkey_plan(huge_moe, profile="rtx3090", ctx=8192)
        self.assertTrue(plan_moe.vram_overflow)
        self.assertEqual(plan_moe.placement_mode, "HYBRID_MOE_CACHE")
        self.assertIn("-ot", plan_moe.argv)
        self.assertIn(".ffn_.*_exps.=CPU", plan_moe.argv)
        self.assertIn("'.ffn_.*_exps.=CPU'", plan_moe.shell_command)
        self.assertIn("VRAM_OVERFLOW", [w.code for w in plan_moe.warnings])

    def test_ctx_overflow_and_cpu_only_fallback(self) -> None:
        tight_model = _write_synthetic_gguf(
            self.tmp_dir / "tight-dense-16b.gguf",
            arch="llama",
            name="Tight-Dense-16B",
            n_layers=32,
            tensor_bytes_mib=18000.0,
            native_ctx=131072,
        )
        plan_ctx_oom = build_turnkey_plan(tight_model, profile="rtx3090", ctx=131072)
        self.assertTrue(plan_ctx_oom.vram_overflow)
        self.assertIn("VRAM_OVERFLOW", [w.code for w in plan_ctx_oom.warnings])

        plan_cpu = build_turnkey_plan(tight_model, profile="cpu")
        self.assertEqual(plan_cpu.placement_mode, "CPU_ONLY")
        self.assertEqual(plan_cpu.ngl_selected, 0)
        self.assertIn("-ngl 0", plan_cpu.shell_command)
        self.assertNotIn("--backend-sampling", plan_cpu.shell_command)
        self.assertNotIn("ORION_DISABLE_R2_SM86", plan_cpu.shell_command)

    def test_p2_clock_clamp_warning_vs_healthy_p0(self) -> None:
        model_path = _write_synthetic_gguf(
            self.tmp_dir / "p2-test.gguf",
            arch="llama",
            name="P2-Test-8B",
            n_layers=32,
            tensor_bytes_mib=4800.0,
        )
        which_nvidia = lambda name: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None

        plan_p2 = build_turnkey_plan(
            model_path,
            profile="auto",
            cmd_runner=_make_nvidia_smi_runner(
                compute_cap="8.6",
                pstate="P2",
                mem_clk_mhz=9501,
                max_mem_clk_mhz=9751,
            ),
            which_fn=which_nvidia,
            nvml_probe_fn=lambda _idx: {},
            system_name="Linux",
        )
        self.assertTrue(plan_p2.p2_clamped)
        p2_warns = [w for w in plan_p2.warnings if w.code == "P2_CLOCK_CLAMP"]
        self.assertEqual(len(p2_warns), 1)
        self.assertIn("9501", p2_warns[0].message)
        self.assertIn("rooflab doctor", p2_warns[0].fix)

        plan_p0 = build_turnkey_plan(
            model_path,
            profile="auto",
            cmd_runner=_make_nvidia_smi_runner(
                compute_cap="8.6",
                pstate="P0",
                mem_clk_mhz=9751,
                max_mem_clk_mhz=9751,
            ),
            which_fn=which_nvidia,
            nvml_probe_fn=lambda _idx: {},
            system_name="Linux",
        )
        self.assertFalse(plan_p0.p2_clamped)
        self.assertNotIn("P2_CLOCK_CLAMP", [w.code for w in plan_p0.warnings])

    def test_dry_run_vs_exec_and_missing_binary_guard(self) -> None:
        model_path = _write_synthetic_gguf(
            self.tmp_dir / "exec-test.gguf",
            arch="llama",
            name="Exec-Test-8B",
            n_layers=32,
            tensor_bytes_mib=4800.0,
        )
        fake_bin = self.tmp_dir / "llama-server"
        fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

        # 1. `rooflab run` default dry-run does NOT invoke subprocess.run
        out_buf = io.StringIO()
        with (
            mock.patch("subprocess.run") as mock_sub,
            redirect_stdout(out_buf),
        ):
            rc = main(["run", str(model_path), "--profile", "rtx3090", "--bin", str(fake_bin)])
        self.assertEqual(rc, 0)
        mock_sub.assert_not_called()
        self.assertIn("Dry-run mode", out_buf.getvalue())
        self.assertIn("Flag Rationale:", out_buf.getvalue())

        # 2. `--dry-run` overrides `--exec` safely
        out_buf2 = io.StringIO()
        with (
            mock.patch("subprocess.run") as mock_sub2,
            redirect_stdout(out_buf2),
        ):
            rc2 = main(["run", str(model_path), "--profile", "rtx3090", "--bin", str(fake_bin), "--exec", "--dry-run"])
        self.assertEqual(rc2, 0)
        mock_sub2.assert_not_called()

        # 3. `--exec` with nonexistent `--bin` fails cleanly (rc=2) without launching subprocess
        missing_bin = self.tmp_dir / "does-not-exist-llama-server"
        out_miss = io.StringIO()
        err_miss = io.StringIO()
        with (
            mock.patch("subprocess.run") as mock_sub_miss,
            redirect_stdout(out_miss),
            redirect_stderr(err_miss),
        ):
            rc_miss = main(["run", str(model_path), "--profile", "rtx3090", "--bin", str(missing_bin), "--exec"])
        self.assertEqual(rc_miss, 2)
        mock_sub_miss.assert_not_called()
        self.assertIn("not found", err_miss.getvalue().lower())

        # 4. `--exec` with existing `--bin` calls subprocess.run with exact argv + sm_86 env
        captured: dict[str, object] = {}

        def _fake_run(argv: list[str], *, env: dict[str, str], check: bool = False) -> SimpleNamespace:
            captured["argv"] = list(argv)
            captured["env"] = dict(env)
            captured["check"] = check
            return SimpleNamespace(returncode=0)

        out_exec = io.StringIO()
        with (
            mock.patch("subprocess.run", side_effect=_fake_run),
            redirect_stdout(out_exec),
        ):
            rc_exec = main([
                "run",
                str(model_path),
                "--profile",
                "rtx3090",
                "--bin",
                str(fake_bin),
                "--ctx",
                "8192",
                "--port",
                "9090",
                "--host",
                "0.0.0.0",
                "--exec",
            ])
        self.assertEqual(rc_exec, 0)
        argv_called = captured["argv"]
        env_called = captured["env"]
        assert isinstance(argv_called, list)
        assert isinstance(env_called, dict)
        self.assertEqual(argv_called[0], str(fake_bin))
        self.assertIn("-c", argv_called)
        self.assertEqual(argv_called[argv_called.index("-c") + 1], "8192")
        self.assertEqual(argv_called[argv_called.index("--port") + 1], "9090")
        self.assertEqual(argv_called[argv_called.index("--host") + 1], "0.0.0.0")
        self.assertEqual(env_called.get("ORION_DISABLE_R2_SM86"), "1")

        # 5. Direct execute_turnkey_plan helper test
        plan = build_turnkey_plan(model_path, profile="rtx4090", bin_path=str(fake_bin))
        rc_direct = execute_turnkey_plan(
            plan,
            exec_cmd=True,
            runner=lambda argv, env, check=False: SimpleNamespace(returncode=17),
            base_env={},
        )
        self.assertEqual(rc_direct, 17)

        # 6. PID-1 Docker path flushes stdout/stderr and replaces process via os.execvpe
        class _ExecSentinel(BaseException):
            pass

        exec_calls: list[tuple[str, list[str], dict[str, str]]] = []

        def _fake_execvpe(file: str, argv: list[str], env: dict[str, str]) -> None:
            exec_calls.append((file, list(argv), dict(env)))
            raise _ExecSentinel()

        with (
            mock.patch("rooflab.turnkey.os.getpid", return_value=1),
            mock.patch("rooflab.turnkey.os.execvpe", side_effect=_fake_execvpe),
            mock.patch.object(sys.stdout, "flush", wraps=sys.stdout.flush) as mock_out_flush,
            mock.patch.object(sys.stderr, "flush", wraps=sys.stderr.flush) as mock_err_flush,
        ):
            with self.assertRaises(_ExecSentinel):
                execute_turnkey_plan(plan, exec_cmd=True, base_env={"ORION_TEST": "1"})

        self.assertGreaterEqual(mock_out_flush.call_count, 1)
        self.assertGreaterEqual(mock_err_flush.call_count, 1)
        self.assertEqual(len(exec_calls), 1)
        self.assertEqual(exec_calls[0][0], str(fake_bin))
        self.assertEqual(exec_calls[0][1][0], str(fake_bin))
        self.assertEqual(exec_calls[0][2].get("ORION_TEST"), "1")

    def test_cli_cmd_json_and_zero_numpy_isolation(self) -> None:
        model_path = _write_synthetic_gguf(
            self.tmp_dir / "zero-numpy-ple-mtp.gguf",
            arch="qwen4exp",
            name="Qwen4Exp-PLE-Test",
            n_layers=40,
            tensor_bytes_mib=11000.0,
            include_ple=True,
            ple_mib=512.0,
        )
        parser = build_parser()
        ns_cmd = parser.parse_args(["cmd", str(model_path), "--ctx", "16384", "--port", "8085", "--profile", "rtx3090"])
        self.assertEqual(ns_cmd.cmd, "cmd")
        ns_run = parser.parse_args(["run", str(model_path), "--dry-run", "--bin", "./llama-server"])
        self.assertEqual(ns_run.cmd, "run")

        script = (
            "import io, json, sys\n"
            "from contextlib import redirect_stdout\n"
            "sys.modules['numpy'] = None\n"
            "sys.modules['scipy'] = None\n"
            "from rooflab.cli import main\n"
            "buf = io.StringIO()\n"
            "with redirect_stdout(buf):\n"
            f"    rc = main(['cmd', {str(model_path)!r}, '--profile', 'rtx3090', '--json'])\n"
            "assert rc == 0, rc\n"
            "data = json.loads(buf.getvalue())\n"
            "assert data['features']['has_lazy_ple'] is True\n"
            "assert data['features']['has_1l_mtp'] is True\n"
            "assert '--lazy-mode auto' in data['shell_command']\n"
            "assert '--spec-draft-n-max 1' in data['shell_command']\n"
            "assert 'ORION_DISABLE_R2_SM86=1' in data['shell_command']\n"
            "print('TURNKEY_ZERO_NUMPY_OK')\n"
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
        self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        self.assertIn("TURNKEY_ZERO_NUMPY_OK", proc.stdout)

        # Verify turnkey_plan_to_json strict finite serialization
        plan = build_turnkey_plan(model_path, profile="rtx3090")
        parsed_json = json.loads(turnkey_plan_to_json(plan))
        self.assertEqual(parsed_json["gpu_arch"], "sm_86")
        self.assertTrue(parsed_json["features"]["has_lazy_ple"])
        self.assertTrue(parsed_json["features"]["has_1l_mtp"])

    def test_recipes_config_ple_and_draft_flags(self) -> None:
        from rooflab.turnkey import get_turnkey_recipe, list_turnkey_recipes, load_turnkey_ini_config

        recipes = list_turnkey_recipes()
        self.assertGreaterEqual(len(recipes), 15)
        ids = {r["id"] for r in recipes}
        self.assertTrue({"qwen4-35b-24gb", "gemma4-26b-24gb-mtp", "qwen36-35b-128gb-uma", "qwen38-27b-24gb"}.issubset(ids))
        for rec in recipes:
            cfg_p = REPO_ROOT / str(rec["config_file"])
            doc_p = REPO_ROOT / str(rec["doc_path"])
            self.assertTrue(cfg_p.is_file(), f"Missing config_file for {rec['id']}: {cfg_p}")
            self.assertTrue(doc_p.is_file(), f"Missing doc_path for {rec['id']}: {doc_p}")
            sec, cfg_dict = load_turnkey_ini_config(cfg_p, section=str(rec["config_section"]))
            self.assertEqual(sec, rec["config_section"])
            self.assertIn("model", cfg_dict)

        q4_rec = get_turnkey_recipe("qwen4-35b-24gb")
        self.assertEqual(q4_rec["spec_draft_n_max"], 1)

        # CLI --list-recipes works with zero model argument
        buf_list = io.StringIO()
        with redirect_stdout(buf_list):
            rc_list = main(["run", "--list-recipes", "--json"])
        self.assertEqual(rc_list, 0)
        listed = json.loads(buf_list.getvalue())
        self.assertEqual(listed["count"], len(recipes))

        # Recipe + --ple + --draft + explicit --ctx override
        q4_model = _write_synthetic_gguf(
            self.tmp_dir / "qwen4-test.gguf",
            arch="qwen4exp",
            name="Qwen4-35B-A3B-Test",
            n_layers=40,
            n_exp=256,
            k_act=8,
            tensor_bytes_mib=18000.0,
            include_ple=True,
            ple_mib=10240.0,
        )
        ple_file = self.tmp_dir / "engram-Q8_0.gguf_file"
        ple_file.write_bytes(b"PLE")
        draft_file = self.tmp_dir / "drafter.gguf"
        draft_file.write_bytes(b"DFT")

        plan_q4 = build_turnkey_plan(
            q4_model,
            profile="rtx3090",
            recipe="qwen4-35b-24gb",
            ple_path=str(ple_file),
            ctx=32768,
        )
        self.assertEqual(plan_q4.recipe_id, "qwen4-35b-24gb")
        self.assertEqual(plan_q4.ctx_selected, 32768)
        self.assertIn("--lazy-mode auto", plan_q4.shell_command)
        self.assertIn("--ple", plan_q4.argv)
        self.assertIn("--spec-type", plan_q4.argv)
        self.assertEqual(plan_q4.argv[plan_q4.argv.index("--spec-draft-n-max") + 1], "1")
        self.assertEqual(plan_q4.env_vars.get("ORION_DISABLE_R2_SM86"), "1")

        # Strix Halo UMA recipe must emit --no-mmap and --draft
        plan_uma = build_turnkey_plan(
            q4_model,
            profile="strix-halo",
            recipe="gemma4-26b-128gb-uma",
            draft_path=str(draft_file),
        )
        self.assertIn("--no-mmap", plan_uma.argv)
        self.assertIn("-md", plan_uma.argv)
        self.assertIn("-ngld", plan_uma.argv)

        # --config .ini file loading with explicit section
        ini_path = self.tmp_dir / "custom.ini"
        ini_path.write_text(
            "version = 1\n[*]\ncache-type-k = f16\nubatch-size = 512\n\n"
            f"[test-sec]\nmodel = {q4_model}\nctx-size = 12288\nparallel = 4\n",
            encoding="utf-8",
        )
        buf_cfg = io.StringIO()
        with redirect_stdout(buf_cfg):
            rc_cfg = main(["cmd", "--config", str(ini_path), "--section", "test-sec", "--profile", "rtx4090", "--json"])
        self.assertEqual(rc_cfg, 0)
        cfg_plan = json.loads(buf_cfg.getvalue())
        self.assertEqual(cfg_plan["ctx_selected"], 12288)
        self.assertEqual(cfg_plan["kv_dtype"], "f16")
        self.assertIn("--parallel", cfg_plan["argv"])
        self.assertEqual(cfg_plan["config_source"], "custom.ini[test-sec]")


if __name__ == "__main__":
    unittest.main()
