"""Unit tests for Package G (/teamwork P1 #5, #6, #8):
- P1 #5: SASS-representative Cold-L2 __dp4a eta_q(B) probe, zero-spill ptxas check,
         native OpenMP C++ barrier probe + explicit GIL fallback provenance, and
         M2 probe1b/4b/5b wiring in orion_hw_probe.cu (CPU-only compile & E2E).
- P1 #6: Separated deterministic parity lab arm vs async production performance A/B
         and zero-fork 50 ms ctypes NVML C-API VRAM polling with nvidia-smi fallback.
- P1 #8: Variance-normalized Page-Hinkley GhostHitCusum (eliminating stationary false
         resets) and closed-loop Huber-EWMA + exact PAV SpeculativeKController.
"""

from __future__ import annotations

import json
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from rooflab.cuda_microbench import (
    generate_eta_q_anchor_probe_cu,
    verify_ptxas_zero_spill,
)
from rooflab.dag_solver import SiliconModel
from rooflab.hw_probe import (
    CSRC_PATH,
    compile_hw_probe,
    fit_silicon_parameters,
)
from rooflab.hw_probe_v2 import measure_cpu_omp_barrier_us
from rooflab.hysteresis_cache import GhostHitCusum, replay_moe_trace
from rooflab.spec_control import (
    SpeculativeKController,
    expected_unique_experts_cc,
    pav_monotone_nondecreasing,
)
from rooflab.test_runner import (
    DEFAULT_NVML_VRAM_POLL_INTERVAL_MS,
    run_oneshot_gate,
)


class _FakeNvmlPoller:
    """In-memory mock of NvmlVramPoller emitting a transient VRAM spike at 50 ms cadence."""

    def __init__(self, series_mib: list[float]) -> None:
        self._series = list(series_mib)
        self._idx = 0
        self.calls = 0
        self.closed = False
        self.available = True

    def sample_vram_mib(self) -> tuple[float | None, float | None]:
        self.calls += 1
        val = self._series[min(self._idx, len(self._series) - 1)]
        self._idx += 1
        return (val, max(0.0, 4096.0 - val))

    def close(self) -> None:
        self.closed = True


class TestP1SassProbesAndM2Wiring(unittest.TestCase):
    def test_eta_q_anchor_probe_cu_is_sass_representative(self) -> None:
        src = generate_eta_q_anchor_probe_cu(
            quants=("Q4_K", "Q4_0", "Q6_K", "Q8_0"),
            batch_sizes=(1, 4, 8),
            rows_m=4096,
            cols_k=4096,
            l2_flush_mib=32,
            samples=11,
        )
        for token in (
            "struct block_q8_1",
            "sizeof(block_q8_1) == 36",
            "struct block_q4_0",
            "sizeof(block_q4_0) == 18",
            "struct block_q8_0",
            "sizeof(block_q8_0) == 34",
            "struct block_q4_K",
            "sizeof(block_q4_K) == 144",
            "struct block_q6_K",
            "sizeof(block_q6_K) == 210",
            "QI4_0 = 4",
            "__dp4a",
            "get_int_b2",
            "unpack_q4_k_scale_min",
            "mmvq_q4_0_dp4a_kernel",
            "mmvq_q8_0_dp4a_kernel",
            "mmvq_q4_k_dp4a_kernel",
            "mmvq_q6_k_dp4a_kernel",
            "mmq_smem_dp4a_kernel",
            "__shared__ int32_t tile_w",
            "l2_flush_kernel",
            "cudaDevAttrL2CacheSize",
            "--ptxas-options=-v",
            "kernel_regime",
        ):
            self.assertIn(token, src, f"Missing SASS-representative token: {token}")
        self.assertTrue(src.isascii())
        self.assertNotIn("\u2014", src)
        self.assertNotIn("\u2013", src)

    def test_verify_ptxas_zero_spill_passes_and_rejects(self) -> None:
        clean_log = "\n".join(
            [
                "ptxas info    : Compiling entry function 'mmvq_q4_0_dp4a_kernel' for 'sm_61'",
                "ptxas info    : Function properties for mmvq_q4_0_dp4a_kernel",
                "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads",
                "ptxas info    : Used 44 registers, 352 bytes cmem[0]",
                "ptxas info    : Compiling entry function 'mmq_smem_dp4a_kernel' for 'sm_61'",
                "ptxas info    : Function properties for mmq_smem_dp4a_kernel",
                "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads",
                "ptxas info    : Used 56 registers, 5248 bytes smem, 368 bytes cmem[0]",
            ]
        )
        ok_res = verify_ptxas_zero_spill(clean_log, threads_per_block=128, arch="sm_61")
        self.assertTrue(ok_res["ok"])
        self.assertTrue(ok_res["zero_spill_ok"])
        self.assertEqual(ok_res["n_kernels"], 2)
        self.assertEqual(ok_res["max_spill_bytes"], 0)
        self.assertEqual(ok_res["max_regs"], 56)
        self.assertEqual(ok_res["spilling_kernels"], [])

        spill_log = clean_log + "\n" + "\n".join(
            [
                "ptxas info    : Compiling entry function 'bad_spilling_kernel' for 'sm_61'",
                "ptxas info    : Function properties for bad_spilling_kernel",
                "    24 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads",
                "ptxas info    : Used 64 registers, 352 bytes cmem[0]",
            ]
        )
        bad_res = verify_ptxas_zero_spill(spill_log, threads_per_block=128, arch="sm_61")
        self.assertFalse(bad_res["ok"])
        self.assertFalse(bad_res["zero_spill_ok"])
        self.assertEqual(bad_res["max_spill_bytes"], 32)
        self.assertEqual(bad_res["spilling_kernels"], ["bad_spilling_kernel"])

        empty_res = verify_ptxas_zero_spill("")
        self.assertFalse(empty_res["ok"])
        self.assertEqual(empty_res["n_kernels"], 0)

    def test_measure_cpu_omp_barrier_native_openmp_and_explicit_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            if shutil.which("g++") or shutil.which("clang++"):
                native = measure_cpu_omp_barrier_us(
                    n_threads=2,
                    n_samples=11,
                    iters_per_sample=40,
                    warmup=1,
                    prefer_native_omp=True,
                    cache_dir=tmp,
                )
                self.assertTrue(native["ok"])
                self.assertGreater(native["omp_barrier_us"], 0.0)
                self.assertEqual(native["n_samples"], 11)
                self.assertLessEqual(native["median_ci_lo"], native["omp_barrier_us"])
                self.assertLessEqual(native["omp_barrier_us"], native["median_ci_hi"])
                self.assertIn(native["method"], ("openmp_fork_join", "atomic_spin_barrier"))
                if native.get("openmp_enabled"):
                    self.assertEqual(native["method"], "openmp_fork_join")
                    self.assertEqual(native["provenance"], "native_openmp_cpp")
                    self.assertFalse(native["fallback_used"])

            fb = measure_cpu_omp_barrier_us(
                n_threads=2,
                n_samples=7,
                iters_per_sample=25,
                warmup=1,
                prefer_native_omp=False,
            )
            self.assertTrue(fb["ok"])
            self.assertEqual(fb["method"], "python_threading_barrier")
            self.assertEqual(fb["provenance"], "python_gil_futex_fallback")
            self.assertTrue(fb["fallback_used"])
            self.assertIn("GIL", str(fb.get("fallback_warning", "")))

    def test_measure_cpu_omp_barrier_openmp_compile_timeout_falls_back_to_pthread_and_cleans_tmp(self) -> None:
        calls: list[tuple[list[str], float | None]] = []

        def _fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            timeout_val = kwargs.get("timeout")
            calls.append((list(cmd), float(timeout_val) if isinstance(timeout_val, (int, float)) else None))
            if "-fopenmp" in cmd:
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=float(timeout_val or 0.0))
            if "-pthread" in cmd:
                out_path = Path(cmd[cmd.index("-o") + 1])
                out_path.write_bytes(b"#!/bin/sh\nexit 0\n")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            payload = json.dumps(
                {
                    "mode": "omp_barrier_probe",
                    "method": "atomic_spin_barrier",
                    "threads": 2,
                    "iters_per_sample": 40,
                    "sink": 0,
                    "samples_us": [1.1, 1.2, 1.0, 1.3, 1.1, 1.2, 1.1],
                }
            )
            return subprocess.CompletedProcess(cmd, 0, stdout=payload + "\n", stderr="")

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("subprocess.run", side_effect=_fake_run):
                res = measure_cpu_omp_barrier_us(
                    n_threads=2,
                    n_samples=7,
                    iters_per_sample=40,
                    warmup=1,
                    prefer_native_omp=True,
                    cache_dir=tmp,
                    cxx_compiler="/usr/bin/clang++",
                )
            self.assertTrue(res["ok"])
            self.assertEqual(res["method"], "atomic_spin_barrier")
            self.assertEqual(res["provenance"], "native_pthread_cpp")
            self.assertFalse(res["openmp_enabled"])
            self.assertTrue(res["fallback_used"])
            self.assertEqual(len(calls), 3)
            self.assertGreaterEqual(calls[0][1] or 0.0, 120.0)
            self.assertGreaterEqual(calls[1][1] or 0.0, 120.0)
            self.assertGreaterEqual(calls[2][1] or 0.0, 60.0)
            leftovers = [p.name for p in Path(tmp).iterdir() if p.name.startswith(".omp_barrier_")]
            self.assertEqual(leftovers, [])

    def test_orion_hw_probe_cu_m2_wiring_and_cpu_only_e2e(self) -> None:
        src = CSRC_PATH.read_text(encoding="utf-8")
        for token in (
            "#include <omp.h>",
            "#include <cuda_fp16.h>",
            "probe1b_omp_barrier",
            "probe4b_small_op_floor",
            "probe5b_eta_q_anchors",
            "probe5b_block_q8_1",
            "__dp4a",
            "probe5b_get_int_b2",
            "probe5b_mmq_smem_dp4a_kernel",
        ):
            self.assertIn(token, src, f"Missing M2 token in orion_hw_probe.cu: {token}")
        self.assertTrue(src.isascii())
        self.assertNotIn("\u2014", src)
        self.assertNotIn("\u2013", src)

        if not (shutil.which("g++") or shutil.which("clang++")):
            self.skipTest("No C++ compiler available for CPU-only orion_hw_probe compile test")

        with tempfile.TemporaryDirectory() as tmp:
            built = compile_hw_probe(cache_dir=tmp, cpu_only=True, force_rebuild=True)
            self.assertTrue(Path(built["binary"]).is_file())
            self.assertEqual(built["mode"], "cpu_only")
            res = subprocess.run(
                [built["binary"], "--cpu-only", "--quick", "--no-pmu", "--trials", "3", "--warmup", "1"],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr[-400:])
            raw = json.loads(res.stdout)
            p1b = raw.get("probe1b_omp_barrier")
            self.assertIsInstance(p1b, dict)
            self.assertTrue(p1b["ok"])
            self.assertEqual(len(p1b["samples_us"]), 3)
            self.assertIn(p1b["method"], ("openmp_fork_join", "atomic_spin_barrier"))
            if built.get("openmp_enabled"):
                self.assertTrue(p1b["openmp_enabled"])
                self.assertEqual(p1b["method"], "openmp_fork_join")
            self.assertIsNone(raw.get("probe4b_small_op_floor"))
            self.assertIsNone(raw.get("probe5b_eta_q_anchors"))

            raw["derived"] = fit_silicon_parameters(raw)
            model = SiliconModel.from_silicon_json(raw)
            self.assertGreater(model.omp_barrier_us, 0.0)


class TestP1GateDeterminismAndNvmlPoller(unittest.TestCase):
    def test_separate_parity_arm_preserves_async_prod_perf_arm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "invocations.log"
            py_exe = sys.executable
            script_code = (
                "import os, sys, pathlib; "
                "mode = os.environ.get('ORION_MOE_DETERMINISTIC_COMMIT', 'UNSET'); "
                "side = sys.argv[1]; "
                "log = pathlib.Path(sys.argv[2]); "
                "open(log, 'a').write(f'{side}:{mode}\\n'); "
                "val = 10.0 if side == 'OFF' else 12.0; "
                "print(f'OUTPUT: token_seq_ok'); "
                "print(f'metric={val:.2f}')"
            )
            cmd_off = [py_exe, "-c", script_code, "OFF", str(log_file)]
            cmd_on = [py_exe, "-c", script_code, "ON", str(log_file)]

            fake_nvml = _FakeNvmlPoller([2100.0])
            with mock.patch("rooflab.test_runner._open_nvml_vram_poller", return_value=fake_nvml):
                rep = run_oneshot_gate(
                    label="SeparateParityArm",
                    cmd_off=cmd_off,
                    cmd_on=cmd_on,
                    pairs=3,
                    check_parity=True,
                    parity_regex=r"OUTPUT: ([^\n]+)",
                    cooldown=False,
                    vram_cap_mib=3900.0,
                )

            self.assertTrue(rep["gate_passed"], msg=rep["failure_reasons"])
            self.assertEqual(rep["perf_arm_moe_commit_mode"], "async_prod")
            self.assertFalse(rep["deterministic_moe_commit"])
            self.assertTrue(rep["separate_parity_arm"])
            self.assertIsNotNone(rep["parity_arm"])
            self.assertTrue(rep["parity_arm"]["deterministic_moe_commit"])
            self.assertEqual(rep["parity_arm"]["parity_status"], "BIT_EXACT")

            lines = [ln.strip() for ln in log_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            # First 2 calls are the separated deterministic parity arm (=1); next 6 are timed A/B (=0)
            self.assertEqual(len(lines), 8)
            self.assertEqual(lines[:2], ["OFF:1", "ON:1"])
            for ln in lines[2:]:
                self.assertTrue(ln.endswith(":0"), f"Timed perf arm must use async prod mode=0, got {ln}")

            # Opt-in deterministic lab mode overrides timed A/B arm to =1 and emits warning
            log_file_det = Path(tmp) / "invocations_det.log"
            cmd_off_d = [py_exe, "-c", script_code, "OFF", str(log_file_det)]
            cmd_on_d = [py_exe, "-c", script_code, "ON", str(log_file_det)]
            with mock.patch("rooflab.test_runner._open_nvml_vram_poller", return_value=_FakeNvmlPoller([2100.0])):
                rep_det = run_oneshot_gate(
                    label="DeterministicLabOptIn",
                    cmd_off=cmd_off_d,
                    cmd_on=cmd_on_d,
                    pairs=3,
                    check_parity=True,
                    parity_regex=r"OUTPUT: ([^\n]+)",
                    deterministic_moe_commit=True,
                    cooldown=False,
                    vram_cap_mib=3900.0,
                )
            self.assertEqual(rep_det["perf_arm_moe_commit_mode"], "deterministic_lab")
            self.assertFalse(rep_det["separate_parity_arm"])
            self.assertTrue(any("ORION_MOE_DETERMINISTIC_COMMIT=1" in w for w in rep_det["warnings"]))
            det_lines = [ln.strip() for ln in log_file_det.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(det_lines), 6)
            for ln in det_lines:
                self.assertTrue(ln.endswith(":1"), f"Lab mode should run with =1, got {ln}")

    def test_nvml_capi_50ms_poller_zero_subprocess_and_fallback(self) -> None:
        py_exe = sys.executable
        cmd_off = [py_exe, "-c", "import time; time.sleep(0.18); print('metric=10.0')"]
        cmd_on = [py_exe, "-c", "import time; time.sleep(0.18); print('metric=12.0')"]

        fake_nvml = _FakeNvmlPoller([2000.0, 2400.0, 3725.0, 2100.0])
        with (
            mock.patch("rooflab.test_runner._open_nvml_vram_poller", return_value=fake_nvml),
            mock.patch(
                "rooflab.test_runner.sample_telemetry",
                side_effect=AssertionError("sample_telemetry subprocess must not run when NVML C-API is active"),
            ),
        ):
            rep = run_oneshot_gate(
                label="Nvml50msZeroFork",
                cmd_off=cmd_off,
                cmd_on=cmd_on,
                pairs=3,
                check_parity=False,
                cooldown=False,
                vram_cap_mib=3900.0,
            )

        self.assertTrue(rep["gate_passed"], msg=rep["failure_reasons"])
        self.assertEqual(rep["vram_poller_backend"], "nvml_capi")
        self.assertEqual(rep["vram_poll_interval_ms"], DEFAULT_NVML_VRAM_POLL_INTERVAL_MS)
        self.assertTrue(rep["observer_safe_polling"])
        self.assertGreaterEqual(rep["peak_vram_mib"], 3725.0)
        self.assertTrue(fake_nvml.closed)
        self.assertGreaterEqual(fake_nvml.calls, 4)

        # Fallback to nvidia-smi at 500 ms when NVML is unavailable
        fast_off = [py_exe, "-c", "print('metric=10.0')"]
        fast_on = [py_exe, "-c", "print('metric=12.0')"]
        with (
            mock.patch("rooflab.test_runner._open_nvml_vram_poller", return_value=None),
            mock.patch(
                "rooflab.test_runner.sample_telemetry",
                return_value={"gpu_vram_used_mib": 1820.0, "swap_used_kb": 0},
            ) as mock_tel,
        ):
            rep_fb = run_oneshot_gate(
                label="NvmlFallbackNvidiaSmi",
                cmd_off=fast_off,
                cmd_on=fast_on,
                pairs=3,
                check_parity=False,
                cooldown=False,
                vram_cap_mib=3900.0,
            )
        self.assertTrue(rep_fb["gate_passed"], msg=rep_fb["failure_reasons"])
        self.assertEqual(rep_fb["vram_poller_backend"], "nvidia_smi_fallback")
        self.assertEqual(rep_fb["vram_poll_interval_ms"], 500)
        self.assertTrue(rep_fb["observer_safe_polling"])
        self.assertAlmostEqual(rep_fb["peak_vram_mib"], 1820.0, places=1)
        self.assertGreater(mock_tel.call_count, 0)


class TestP1VarianceNormalizedCusumAndClosedLoopSpec(unittest.TestCase):
    def test_ghost_hit_cusum_stationary_false_reset_elimination_and_shift_sensitivity(self) -> None:
        # 1. Stationary binomial streams across diverse base rates: < 1 false reset per 10k misses (312 windows)
        n_windows = 312
        win_m = 32
        for base_p in (0.05, 0.15, 0.25, 0.40):
            norm_resets = []
            legacy_resets = []
            for seed in range(6):
                rng = random.Random(1000 + int(base_p * 100) * 17 + seed)
                c_norm = GhostHitCusum(baseline_rate=0.08, normalize_variance=True)
                c_leg = GhostHitCusum(baseline_rate=0.08, normalize_variance=False)
                for _ in range(n_windows):
                    gh = sum(1 for _ in range(win_m) if rng.random() < base_p)
                    c_norm.update(gh, win_m)
                    c_leg.update(gh, win_m)
                norm_resets.append(c_norm.shifts_detected)
                legacy_resets.append(c_leg.shifts_detected)
            mean_norm = sum(norm_resets) / float(len(norm_resets))
            mean_leg = sum(legacy_resets) / float(len(legacy_resets))
            self.assertLess(
                mean_norm,
                1.0,
                f"Variance-normalized CUSUM exceeded 1.0 false resets at stationary p={base_p}: {mean_norm}",
            )
            if base_p >= 0.25:
                self.assertGreater(
                    mean_leg,
                    20.0,
                    f"Expected legacy unnormalized CUSUM to false-reset heavily at p={base_p}",
                )

        # 2. Overdispersed stationary Beta-Binomial (bursty MoE routing): still < 1.5 resets / 10k misses
        od_resets = []
        for seed in range(6):
            rng = random.Random(9000 + seed)
            c_od = GhostHitCusum(baseline_rate=0.08, normalize_variance=True)
            for _ in range(n_windows):
                p_draw = rng.betavariate(2.5, 10.0)
                gh = sum(1 for _ in range(win_m) if rng.random() < p_draw)
                c_od.update(gh, win_m)
            od_resets.append(c_od.shifts_detected)
        self.assertLess(sum(od_resets) / float(len(od_resets)), 1.5)

        # 3. Genuine abrupt shift (p=0.08 -> p=0.45): fires within <= 3 windows
        c_shift = GhostHitCusum(baseline_rate=0.08, normalize_variance=True)
        for _ in range(10):
            self.assertFalse(c_shift.update(3, 32))
        fired_at = None
        for step_idx in range(1, 6):
            if c_shift.update(15, 32):
                fired_at = step_idx
                break
        self.assertIsNotNone(fired_at)
        self.assertLessEqual(fired_at, 3)
        self.assertEqual(c_shift.admit_margin, 1.0)
        self.assertEqual(c_shift.half_life, c_shift.relaxed_half_life)

        # 4. EN->DE domain shift trace replay still outperforms static_guard
        en_trace = [(0, i % 4) for i in range(400)]
        de_trace = [(0, 4 + (i % 4)) for i in range(400)]
        full_trace = en_trace + de_trace
        res_static = replay_moe_trace(full_trace, capacity_slots=4, policy="static_guard", base_margin=1.5)
        res_cusum = replay_moe_trace(full_trace, capacity_slots=4, policy="cusum_guard", base_margin=1.5)
        self.assertGreaterEqual(res_cusum["hit_rate"], res_static["hit_rate"])

    def test_pav_monotone_nondecreasing_properties(self) -> None:
        raw = [20.0, 22.0, 19.0, 25.0, 48.0, 46.0]
        fitted = pav_monotone_nondecreasing(raw)
        self.assertEqual(len(fitted), len(raw))
        for i in range(len(fitted) - 1):
            self.assertLessEqual(fitted[i], fitted[i + 1] + 1e-12)
        self.assertAlmostEqual(sum(fitted) / len(fitted), sum(raw) / len(raw), places=6)
        # Sharp upward cliff at index 4..5 is preserved (~47 ms)
        self.assertGreater(fitted[4], 40.0)
        self.assertLess(fitted[2], 23.0)

        # Weighted PAV pulls lighter noisy points toward heavier anchored points
        w_fit = pav_monotone_nondecreasing([24.0, 20.0], weights=[1.0, 9.0])
        self.assertAlmostEqual(w_fit[0], 20.4, places=5)
        self.assertAlmostEqual(w_fit[1], 20.4, places=5)

    def test_speculative_k_controller_closed_loop_huber_and_cliff_adaptation(self) -> None:
        ctrl = SpeculativeKController(
            t_verify_base_ms=20.0,
            t_draft_step_ms=2.0,
            k_max=6,
            initial_k=4,
            min_dwell_steps=2,
            hysteresis_margin_pct=2.0,
            latency_ewma_eta=0.25,
            huber_clip_frac=0.35,
            shift_unclamp_streak=3,
        )
        # Warm up steady state with smooth flat verify cost (~20..22 ms) and high acceptance
        for b, tv in ((1, 20.0), (2, 20.5), (3, 21.0), (4, 21.5), (5, 22.0), (6, 22.5)):
            ctrl.observe_latency(b, tv, t_draft_ms=2.0 * max(1, b - 1), drafted_k=max(1, b - 1))
        for _ in range(5):
            st = ctrl.step(4, 4, t_verify_ms=22.0, t_draft_ms=8.0)
        self.assertTrue(st["closed_loop_active"])
        self.assertGreaterEqual(st["current_k"], 4)

        # 1. Single-step 95 ms outlier at B=5 must be Huber-clamped (no collapse)
        obs_spike = ctrl.observe_latency(5, 95.0)
        self.assertLess(obs_spike["verify_ewma_ms"], 26.0)
        st_after_spike = ctrl.step(ctrl.current_k, min(ctrl.current_k, 4))
        self.assertGreaterEqual(st_after_spike["current_k"], 4)

        # 2. Persistent 144 MiB skip_low_vram cliff at B>=5 (52 ms) triggers unclamp & lowers K*
        for _ in range(6):
            ctrl.observe_latency(5, 52.0)
            ctrl.observe_latency(6, 56.0)
            ctrl.observe_latency(7, 60.0)
            st_cliff = ctrl.step(ctrl.current_k, min(ctrl.current_k, 3), t_verify_ms=21.0 if ctrl.current_k <= 2 else 52.0, t_draft_ms=2.5 * max(1, ctrl.current_k))

        table = ctrl.live_verify_cost_table()
        for i in range(len(table) - 1):
            self.assertLessEqual(table[i], table[i + 1] + 1e-6)
        self.assertGreater(table[4], 38.0)
        self.assertLessEqual(st_cliff["current_k"], 3)
        self.assertGreater(st_cliff["live_t_draft_step_ms"], 2.0)

        # 3. Verify gamma=0.31 routing correlation sign matches dag_solver convention
        u_indep = expected_unique_experts_cc(128, 8, 5, gamma=0.0)
        u_corr = expected_unique_experts_cc(128, 8, 5, gamma=0.31)
        u_ident = expected_unique_experts_cc(128, 8, 5, gamma=1.0)
        self.assertGreater(u_indep, u_corr)
        self.assertGreater(u_corr, u_ident)
        self.assertAlmostEqual(u_ident, 8.0, places=6)


if __name__ == "__main__":
    unittest.main()
