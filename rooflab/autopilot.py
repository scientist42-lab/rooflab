"""Cross-Hardware 1-Command Autonomous Optimizer (`rooflab autopilot`).

Unified 4-stage pipeline with Glass-Box pure-ASCII live terminal output (<= 78 cols):
  Stage 0: Multi-vendor host hardware auto-discovery (NVIDIA CUDA, AMD ROCm/Vulkan
           UMA + TTM/GTT health check, Apple Silicon Metal UMA, CPU-only) + emits
           Layer-0 v2 `host_silicon_profile.json`.
  Stage 1: GGUF target (+ optional drafter) geometry parsing, coupled Von-Neumann
           solver across Top-K Pareto profiles (`speed`, `long_ctx`, `multi_slot`),
           hardware-specific backend/flag matrix, Von-Neumann Bottleneck Breakdown
           (% of Silicon Ceiling), and explicit 1-line "Why" per chosen flag.
  Stage 1.5 (opt-in `--sweep`): Physics-pruned Taguchi L9 orthogonal array centered
           around the Von-Neumann optimum (`doe_tuner.py`), dropping infeasible
           OOM / CUDA-Graph cliff points before execution.
  Stage 2 (opt-in `--run-ab`): Alternating AB/BA benchmark gate (`test_runner.py`)
           with live per-pair Glass-Box line (delta %, 95% CI, Peak VRAM/GTT, Swap,
           Parity, STAT_WIN/REJECT). Gracefully skipped under `--plan-only`.
  Stage 3: Emits ready-to-use `autopilot_preset.ini`, executable `run_optimized.sh`,
           `autopilot_report.md`, and strict finite `autopilot_summary.json`.
"""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import shutil
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, TextIO

from .card import _atomic_write_text
from .dag_solver import SiliconModel, predict_hybrid_step
from .discover import (
    DEFAULT_ATLAS_PATH,
    _extract_atlas_context,
    compute_measured_ceiling_target,
    load_json_strict,
)
from .hw_probe import validate_silicon_profile
from .optimize import (
    OPTIMIZE_SCHEMA_VERSION,
    ModelGeometry,
    build_online_k_table,
    compute_moe_admission_margin,
    evaluate_candidate_theta,
    fit_silicon_parameters,
    geometry_from_preset,
    load_alpha_curve,
    load_mrc_source,
    profile_from_silicon_json,
    read_gguf_model_geometry,
    solve_coupled_optimum,
)
from .roofline_probe import detect_host_silicon
from .vn_framework import WorkloadSpec

__all__ = [
    "AUTOPILOT_SCHEMA_VERSION",
    "MAX_BOX_WIDTH",
    "MemoryWatch",
    "build_llama_bench_flags",
    "build_physics_pruned_l9_sweep",
    "check_aa_self_determinism",
    "compute_hybrid_layer_offload",
    "evaluate_safety_void",
    "render_autopilot_glass_box",
    "resolve_llama_bench_bin",
    "run_autopilot",
]

AUTOPILOT_SCHEMA_VERSION = "1.0.0"
MAX_BOX_WIDTH = 78


# ---------------------------------------------------------------------------
# Pure-ASCII Glass-Box Formatting Helpers (<= 78 cols, 0 em/en-dashes)
# ---------------------------------------------------------------------------


_CTRL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _ascii_clean(text: Any) -> str:
    """Enforce strict pure-ASCII with zero em/en-dashes and stripped ASCII control chars."""
    cleaned = (
        str(text if text is not None else "")
        .replace("\u2014", "-")
        .replace("\u2013", "-")
        .replace("\u2212", "-")
        .replace("\u00d7", "x")
        .replace("\u2264", "<=")
        .replace("\u2265", ">=")
        .replace("\t", " ")
    )
    cleaned = _CTRL_CHARS_RE.sub(" ", cleaned)
    return cleaned.encode("ascii", errors="replace").decode("ascii")


def _wrap_line(text: str, max_len: int) -> list[str]:
    clean = _ascii_clean(text)
    if len(clean) <= max_len:
        return [clean]
    out: list[str] = []
    cur = clean
    while len(cur) > max_len:
        cut = cur.rfind(" ", 0, max_len + 1)
        if cut <= max_len // 3:
            cut = max_len
        out.append(cur[:cut].rstrip())
        cur = "  " + cur[cut:].lstrip()
    if cur.strip():
        out.append(cur)
    return out or [""]


def _box_panel(title: str, body_lines: list[str], width: int = MAX_BOX_WIDTH) -> str:
    w = min(MAX_BOX_WIDTH, max(60, int(width)))
    inner = w - 4
    border = "+" + "-" * (w - 2) + "+"
    rows = [border]
    for tline in _wrap_line(title, inner):
        rows.append(f"| {tline:<{inner}} |")
    rows.append(border)
    for line in body_lines:
        if line == "---":
            rows.append(border)
            continue
        for wline in _wrap_line(line, inner):
            rows.append(f"| {wline:<{inner}} |")
    rows.append(border)
    return "\n".join(rows)


def _ascii_bar(pct: float, width: int = 16) -> str:
    p = max(0.0, min(100.0, float(pct)))
    filled = int(round((p / 100.0) * width))
    return "[" + ("#" * filled) + ("." * (width - filled)) + "]"


def _sanitize_for_json(obj: Any) -> Any:
    """Guarantee strict finite JSON values (no NaN/Inf)."""
    if isinstance(obj, float):
        return round(obj, 6) if math.isfinite(obj) else 0.0
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Universal MemoryWatch, Hard VOID Safety Gate, and A/A Determinism Check
# ---------------------------------------------------------------------------


def evaluate_safety_void(
    peak_vram_mib: float | None,
    vram_cap_mib: float | None,
    peak_gtt_mib: float | None = None,
    gtt_cap_mib: float | None = None,
    vm_swap_kb: int | float | None = 0,
    allow_swap: bool = False,
) -> dict[str, Any]:
    """Evaluate hard safety invariants; any breach triggers VOID (zero deltas/rankings allowed)."""
    reasons: list[str] = []

    if peak_vram_mib is not None:
        v_val = float(peak_vram_mib)
        if not math.isfinite(v_val) or v_val < 0.0:
            reasons.append(f"INVALID_VRAM_TELEMETRY: peak_vram_mib={peak_vram_mib!r}")
        elif vram_cap_mib is not None and math.isfinite(float(vram_cap_mib)) and float(vram_cap_mib) >= 0.0:
            if v_val > float(vram_cap_mib):
                reasons.append(f"VRAM_CAP_EXCEEDED: {v_val:.1f} MiB > {float(vram_cap_mib):.1f} MiB")

    if peak_gtt_mib is not None:
        g_val = float(peak_gtt_mib)
        if not math.isfinite(g_val) or g_val < 0.0:
            reasons.append(f"INVALID_GTT_TELEMETRY: peak_gtt_mib={peak_gtt_mib!r}")
        elif gtt_cap_mib is not None and math.isfinite(float(gtt_cap_mib)) and float(gtt_cap_mib) >= 0.0:
            if g_val > float(gtt_cap_mib):
                reasons.append(f"GTT_CAP_EXCEEDED: {g_val:.1f} MiB > {float(gtt_cap_mib):.1f} MiB")

    if not allow_swap and vm_swap_kb is not None:
        s_val = float(vm_swap_kb)
        if not math.isfinite(s_val) or s_val < 0.0:
            reasons.append(f"INVALID_VMSWAP_TELEMETRY: vm_swap_kb={vm_swap_kb!r}")
        elif s_val > 0.0:
            reasons.append(f"VMSWAP_NONZERO: {int(round(s_val))} kB > 0 kB")

    if reasons:
        return {"void": True, "verdict": "VOID", "reasons": reasons}
    return {"void": False, "verdict": "SAFE", "reasons": []}


def check_aa_self_determinism(outputs_a1: Any, outputs_a2: Any) -> str:
    """Verify A/A self-determinism before permitting bit-exact parity claims."""
    if isinstance(outputs_a1, (str, bytes)) and isinstance(outputs_a2, (str, bytes)):
        if len(outputs_a1) == 0 or len(outputs_a2) == 0:
            return "STATISTICAL_KLD_REQUIRED"
        return "BIT_EXACT_ELIGIBLE" if outputs_a1 == outputs_a2 else "STATISTICAL_KLD_REQUIRED"

    if isinstance(outputs_a1, Sequence) and isinstance(outputs_a2, Sequence):
        seq1 = list(outputs_a1)
        seq2 = list(outputs_a2)
        if not seq1 or len(seq1) != len(seq2):
            return "STATISTICAL_KLD_REQUIRED"
        return "BIT_EXACT_ELIGIBLE" if all(a == b for a, b in zip(seq1, seq2)) else "STATISTICAL_KLD_REQUIRED"

    if outputs_a1 is None or outputs_a2 is None:
        return "STATISTICAL_KLD_REQUIRED"
    return "BIT_EXACT_ELIGIBLE" if outputs_a1 == outputs_a2 else "STATISTICAL_KLD_REQUIRED"


class MemoryWatch:
    """Universal 20 Hz (50 ms) memory & swap watchdog across NVML VRAM, AMD sysfs, and /proc/<pid> tree."""

    def __init__(
        self,
        *,
        poll_interval_ms: int = 50,
        pid: int | None = None,
        drm_root: str | Path = "/sys/class/drm",
        proc_root: str | Path = "/proc",
        nvml_sampler: Callable[[], float | None] | None = None,
        enable_nvml: bool = True,
    ) -> None:
        self.poll_interval_ms = max(10, int(poll_interval_ms))
        self.pid: int | None = int(pid) if pid is not None else os.getpid()
        self.drm_root = Path(drm_root)
        self.proc_root = Path(proc_root)
        self.nvml_sampler = nvml_sampler
        self.enable_nvml = bool(enable_nvml)

        self.peak_vram_mib: float = 0.0
        self.peak_gtt_mib: float = 0.0
        self.peak_vm_swap_kb: int = 0
        self.saw_vram: bool = False
        self.saw_gtt: bool = False
        self.invalid_telemetry_seen: bool = False
        self.sample_count: int = 0
        self.telemetry_errors: list[str] = []

        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._nvml_poller: Any = None

    def _record_error(self, source: str, exc_or_msg: BaseException | str) -> None:
        if isinstance(exc_or_msg, BaseException):
            entry = _ascii_clean(f"{source}: {type(exc_or_msg).__name__}: {exc_or_msg}")
        else:
            entry = _ascii_clean(f"{source}: {exc_or_msg}")
        with self._lock:
            if entry not in self.telemetry_errors and len(self.telemetry_errors) < 64:
                self.telemetry_errors.append(entry)

    def set_pid(self, pid: int | None) -> None:
        with self._lock:
            self.pid = int(pid) if pid is not None else None

    def _collect_pid_tree(self, root_pid: int) -> list[int]:
        seen: set[int] = {int(root_pid)}
        queue: list[int] = [int(root_pid)]
        ppid_map: dict[int, list[int]] | None = None
        while queue:
            cur = queue.pop(0)
            children_found: list[int] = []
            task_dir = self.proc_root / str(cur) / "task"
            if task_dir.is_dir():
                try:
                    for tid_dir in task_dir.iterdir():
                        ch_file = tid_dir / "children"
                        if ch_file.is_file():
                            raw = ch_file.read_text(encoding="utf-8", errors="ignore")
                            for tok in raw.split():
                                if tok.isdigit():
                                    children_found.append(int(tok))
                except OSError as exc:
                    self._record_error(f"proc_task:{cur}", exc)
            else:
                if ppid_map is None:
                    ppid_map = {}
                    try:
                        for entry in self.proc_root.iterdir():
                            if not entry.name.isdigit():
                                continue
                            cpid = int(entry.name)
                            st_f = entry / "status"
                            if not st_f.is_file():
                                continue
                            try:
                                st_txt = st_f.read_text(encoding="utf-8", errors="ignore")
                            except OSError as exc:
                                self._record_error(f"proc_status:{cpid}", exc)
                                continue
                            pm = re.search(r"^PPid:\s+(\d+)", st_txt, re.M)
                            if pm:
                                ppid_map.setdefault(int(pm.group(1)), []).append(cpid)
                    except OSError as exc:
                        self._record_error("proc_root", exc)
                children_found.extend(ppid_map.get(cur, ()))

            for ch in children_found:
                if ch not in seen:
                    seen.add(ch)
                    queue.append(ch)
        return sorted(seen)

    def _read_amd_sysfs_mib(self) -> tuple[float | None, float | None]:
        if not self.drm_root.is_dir():
            return (None, None)
        mib = 1024.0 * 1024.0
        vram_vals: list[float] = []
        gtt_vals: list[float] = []
        try:
            entries = sorted(self.drm_root.iterdir())
        except OSError as exc:
            self._record_error("amd_sysfs_dir", exc)
            return (None, None)
        for entry in entries:
            name = entry.name
            if not name.startswith("card") or "-" in name:
                continue
            dev = entry / "device"
            if not dev.is_dir():
                continue
            vf = dev / "mem_info_vram_used"
            gf = dev / "mem_info_gtt_used"
            if vf.is_file():
                try:
                    raw = vf.read_text(encoding="utf-8", errors="ignore").strip()
                    val = float(int(raw)) / mib
                    if not math.isfinite(val) or val < 0.0:
                        self._record_error(f"amd_sysfs:{name}:vram", f"invalid value {raw!r}")
                        with self._lock:
                            self.invalid_telemetry_seen = True
                    else:
                        vram_vals.append(val)
                except (OSError, ValueError) as exc:
                    self._record_error(f"amd_sysfs:{name}:vram", exc)
            if gf.is_file():
                try:
                    raw = gf.read_text(encoding="utf-8", errors="ignore").strip()
                    val = float(int(raw)) / mib
                    if not math.isfinite(val) or val < 0.0:
                        self._record_error(f"amd_sysfs:{name}:gtt", f"invalid value {raw!r}")
                        with self._lock:
                            self.invalid_telemetry_seen = True
                    else:
                        gtt_vals.append(val)
                except (OSError, ValueError) as exc:
                    self._record_error(f"amd_sysfs:{name}:gtt", exc)
        vram_res = max(vram_vals) if vram_vals else None
        gtt_res = max(gtt_vals) if gtt_vals else None
        return (vram_res, gtt_res)

    def _read_proc_vm_swap_kb(self, pid: int | None) -> int:
        if pid is None or not self.proc_root.is_dir():
            return 0
        total_swap_kb = 0
        for target_pid in self._collect_pid_tree(int(pid)):
            status_path = self.proc_root / str(target_pid) / "status"
            try:
                text = status_path.read_text(encoding="utf-8", errors="ignore")
            except (FileNotFoundError, ProcessLookupError):
                continue
            except OSError as exc:
                self._record_error(f"proc_status:{target_pid}", exc)
                continue
            m = re.search(r"^VmSwap:\s+(-?\d+)\s+kB", text, re.M)
            if m:
                val = int(m.group(1))
                if val < 0:
                    self._record_error(f"proc_vmswap:{target_pid}", f"negative VmSwap={val}")
                    with self._lock:
                        self.invalid_telemetry_seen = True
                else:
                    total_swap_kb += val
        return total_swap_kb

    def _read_nvml_vram_mib(self) -> float | None:
        if self.nvml_sampler is not None:
            try:
                val = self.nvml_sampler()
                if val is None:
                    return None
                fval = float(val)
                if not math.isfinite(fval) or fval < 0.0:
                    self._record_error("nvml_sampler", f"invalid VRAM sample {val!r}")
                    with self._lock:
                        self.invalid_telemetry_seen = True
                    return None
                return fval
            except Exception as exc:
                self._record_error("nvml_sampler", exc)
                return None
        if self._nvml_poller is not None and bool(getattr(self._nvml_poller, "available", False)):
            try:
                used_m, _ = self._nvml_poller.sample_vram_mib()
                if used_m is None:
                    return None
                fval = float(used_m)
                if not math.isfinite(fval) or fval < 0.0:
                    self._record_error("nvml_poller", f"invalid VRAM sample {used_m!r}")
                    with self._lock:
                        self.invalid_telemetry_seen = True
                    return None
                return fval
            except Exception as exc:
                self._record_error("nvml_poller", exc)
                return None
        return None

    def sample_once(self) -> dict[str, Any]:
        with self._lock:
            target_pid = self.pid
        nvml_vram = self._read_nvml_vram_mib()
        amd_vram, amd_gtt = self._read_amd_sysfs_mib()
        swap_kb = self._read_proc_vm_swap_kb(target_pid)

        vram_candidates = [v for v in (nvml_vram, amd_vram) if v is not None]
        vram_cur = max(vram_candidates) if vram_candidates else None

        with self._lock:
            if vram_cur is not None:
                self.saw_vram = True
                self.peak_vram_mib = max(self.peak_vram_mib, float(vram_cur))
            if amd_gtt is not None:
                self.saw_gtt = True
                self.peak_gtt_mib = max(self.peak_gtt_mib, float(amd_gtt))
            self.peak_vm_swap_kb = max(self.peak_vm_swap_kb, int(swap_kb))
            self.sample_count += 1

        return {
            "vram_used_mib": round(float(vram_cur), 2) if vram_cur is not None else None,
            "gtt_used_mib": round(float(amd_gtt), 2) if amd_gtt is not None else None,
            "vm_swap_kb": int(swap_kb),
        }

    def start(self) -> "MemoryWatch":
        if self._thread is not None and self._thread.is_alive():
            return self
        if self.nvml_sampler is None and self.enable_nvml and self._nvml_poller is None:
            try:
                from .test_runner import NvmlVramPoller

                poller = NvmlVramPoller(device_index=0)
                if poller.open():
                    self._nvml_poller = poller
            except Exception as exc:
                self._nvml_poller = None
                self._record_error("nvml_init", exc)
        self._stop_evt.clear()
        try:
            self.sample_once()
        except Exception as exc:
            self._record_error("watch_start_sample", exc)
        poll_s = max(0.01, float(self.poll_interval_ms) / 1000.0)

        def _loop() -> None:
            while not self._stop_evt.wait(poll_s):
                try:
                    self.sample_once()
                except Exception as exc:
                    self._record_error("watch_loop", exc)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict[str, Any]:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        try:
            self.sample_once()
        except Exception as exc:
            self._record_error("watch_stop_sample", exc)
        if self._nvml_poller is not None:
            try:
                self._nvml_poller.close()
            except Exception as exc:
                self._record_error("nvml_close", exc)
            self._nvml_poller = None
        return self.summary()

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "poll_interval_ms": self.poll_interval_ms,
                "sample_count": self.sample_count,
                "peak_vram_mib": round(self.peak_vram_mib, 2),
                "peak_gtt_mib": round(self.peak_gtt_mib, 2),
                "peak_vm_swap_kb": int(self.peak_vm_swap_kb),
                "vram_telemetry_seen": self.saw_vram,
                "gtt_telemetry_seen": self.saw_gtt,
                "invalid_telemetry_seen": self.invalid_telemetry_seen,
                "telemetry_errors": list(self.telemetry_errors),
                "telemetry_error_count": len(self.telemetry_errors),
            }

    def check_safety(
        self,
        *,
        vram_cap_mib: float | None = None,
        gtt_cap_mib: float | None = None,
        allow_swap: bool = False,
    ) -> dict[str, Any]:
        snap = self.summary()
        return evaluate_safety_void(
            peak_vram_mib=snap["peak_vram_mib"] if snap["vram_telemetry_seen"] else None,
            vram_cap_mib=vram_cap_mib,
            peak_gtt_mib=snap["peak_gtt_mib"] if snap["gtt_telemetry_seen"] else None,
            gtt_cap_mib=gtt_cap_mib,
            vm_swap_kb=snap["peak_vm_swap_kb"],
            allow_swap=allow_swap,
        )

    def __enter__(self) -> "MemoryWatch":
        return self.start()

    def __exit__(self, *_: Any) -> None:
        self.stop()


def compute_hybrid_layer_offload(
    *,
    n_layers: int,
    total_weight_mib: float,
    token_embd_mib: float,
    usable_vram_mib: float,
    kv_mib: float = 0.0,
    draft_mib: float = 0.0,
    runtime_overhead_mib: float = 256.0,
    graph_vram_floor_mib: float = 144.0,
) -> int:
    """Compute exact memory-budget GPU layer count (-ngl) without hardcoded n_layers // 2."""
    n_l = max(1, int(n_layers))
    layer_pool_mib = max(1.0, float(total_weight_mib) - max(0.0, float(token_embd_mib)))
    per_layer_mib = max(1.0, layer_pool_mib / float(n_l))
    reserve_mib = (
        max(0.0, float(kv_mib))
        + max(0.0, float(draft_mib))
        + max(0.0, float(runtime_overhead_mib))
        + max(0.0, float(graph_vram_floor_mib))
    )
    return max(0, min(n_l, int((float(usable_vram_mib) - reserve_mib) // max(1.0, per_layer_mib))))


def resolve_llama_bench_bin(
    llama_server_bin: str | None = None,
    *,
    which_fn: Callable[[str], str | None] | None = None,
) -> str | None:
    """Locate sibling `llama-bench` next to `--llama-server` or on PATH."""
    which = which_fn or shutil.which
    if llama_server_bin:
        srv_p = Path(llama_server_bin)
        candidates: list[Path] = []
        if srv_p.parent != Path(".") or os.sep in str(llama_server_bin):
            candidates.append(srv_p.parent / "llama-bench")
            candidates.append(srv_p.parent / "llama-bench.exe")
        resolved_srv = which(str(llama_server_bin))
        if resolved_srv:
            r_parent = Path(resolved_srv).parent
            candidates.append(r_parent / "llama-bench")
            candidates.append(r_parent / "llama-bench.exe")
        for cand in candidates:
            if cand.is_file():
                return str(cand)
    return which("llama-bench")


def build_llama_bench_flags(
    model_arg: str,
    knobs: dict[str, Any],
    opt_flags: list[str],
) -> list[str]:
    """Translate Autopilot optimized knobs into safe non-daemon `llama-bench -o json` CLI flags."""
    flags = [
        "-m",
        str(model_arg),
        "-o",
        "json",
        "-r",
        "1",
        "-p",
        "0",
        "-n",
        "128",
    ]
    ngl_val = knobs.get("ngl")
    if ngl_val is None and "-ngl" in opt_flags:
        idx = opt_flags.index("-ngl")
        if idx + 1 < len(opt_flags):
            ngl_val = opt_flags[idx + 1]
    if ngl_val is not None:
        flags.extend(["-ngl", str(ngl_val)])
    flags.extend(["-fa", "1" if bool(knobs.get("flash_attn", True)) else "0"])
    kv_dtype = str(knobs.get("kv_dtype") or "q8_0")
    flags.extend(["-ctk", kv_dtype, "-ctv", kv_dtype])
    flags.extend(["-ub", str(int(knobs.get("ubatch", 512)))])
    flags.extend(["-t", str(int(knobs.get("threads", 4)))])
    flags.extend(["-mmp", "0" if str(knobs.get("load_mode", "mmap")) == "none" else "1"])
    if str(knobs.get("kv_location", "vram")) == "ddr4" and str(knobs.get("placement")) != "cpu_only":
        flags.extend(["-nkvo", "1"])
    if str(knobs.get("placement")) == "hybrid_moe_cache":
        flags.extend(["-ot", r"\.ffn_.*_exps=CPU"])
    return flags


# ---------------------------------------------------------------------------
# Hardware-Specific Flag Synthesis & 1-Line "Why" Rationales
# ---------------------------------------------------------------------------


def _select_runtime_ubatch(
    topology_class: str,
    placement: str,
    solver_ubatch: int,
    usable_gpu_mib: float,
) -> tuple[int, str]:
    """Select serving micro-batch `-ub` per hardware topology and placement."""
    if placement == "hybrid_moe_cache":
        return (
            int(solver_ubatch),
            f"Verify/decode micro-batch={solver_ubatch} keeps hybrid MoE expert fan-out and VRAM scratch below cliff.",
        )
    if topology_class == "discrete_cuda" and usable_gpu_mib >= 16000.0 and placement == "full_gpu":
        return (
            2048 if usable_gpu_mib >= 22000.0 else 1024,
            "Large prefill micro-batch saturates Tensor Core GEMM tiles on 24 GiB GDDR6X without VRAM pressure.",
        )
    if topology_class in ("uma_amd_apu", "uma_apple_metal", "discrete_rocm") and placement == "full_gpu":
        return (
            1024,
            "1024-token micro-batch balances prompt prefill throughput against UMA/RDNA scratchpad residency.",
        )
    if placement == "cpu_only":
        return (
            512,
            "512-token micro-batch fits CPU L2/L3 cache tiles during prompt processing while avoiding RAM spikes.",
        )
    return (
        512,
        "Balanced 512-token micro-batch avoids transient VRAM spikes during prompt ingestion.",
    )


def _select_spec_draft_max(
    topology_class: str,
    placement: str,
    solver_k_star: int,
    has_drafter: bool,
    is_moe: bool,
) -> tuple[int, str]:
    if not has_drafter:
        return 0, "No drafter GGUF supplied; speculative decoding disabled."
    if placement == "cpu_only":
        return 0, "Disabled on CPU-only placement where extra verification weights amplify DDR bandwidth."
    if topology_class == "discrete_cuda" and placement == "full_gpu" and not is_moe:
        k_val = max(5, min(8, solver_k_star if solver_k_star >= 5 else 6))
        return k_val, f"Full-GPU dense verify amortizes GDDR6X reads up to K={k_val} draft tokens per step."
    if topology_class == "discrete_cuda" and placement == "full_gpu" and is_moe:
        k_val = max(3, min(6, solver_k_star if solver_k_star >= 3 else 5))
        return k_val, f"Full-GPU MoE verify caps draft depth at K={k_val} before unique-expert fan-out saturates bus."
    k_val = max(2, min(4, solver_k_star if solver_k_star > 0 else 3))
    return k_val, f"Bounded draft depth K={k_val} avoids MoE expert fan-out cliff on constrained VRAM/UMA bus."


def _build_candidate_flags_and_why(
    *,
    opt_report: dict[str, Any],
    geom: Any,
    ctx_size: int,
    slots: int,
    topology_class: str,
    gpu_arch: str,
    phys_cores: int,
    usable_gpu_mib: float,
    model_arg: str,
    drafter_arg: str | None,
    backend_recs: list[dict[str, Any]],
    drafter_weight_mib: float = 0.0,
    orion_fork: bool = False,
) -> tuple[list[str], dict[str, str], list[dict[str, str]], dict[str, Any]]:
    """Build hardware-specific llama-server flags, env vars, and explicit 1-line 'Why' rationales."""
    best = opt_report["stage1_static_config"]
    cp = best.get("constraint_proof") or {}
    ms = opt_report["model_summary"]
    wl = geom.workload
    placement = str(best["placement"])
    kv_dtype = str(best["kv_dtype"])
    kv_loc = str(best.get("kv_location", "vram"))
    is_moe = bool(wl.is_sparse_moe)
    moe_cache_mib = int(round(float(best.get("moe_cache_mib", 0.0))))
    k_table = (opt_report.get("stage2_online_policy") or {}).get("table") or []
    solver_k_star = max((int(r.get("k_star", 0)) for r in k_table), default=0)

    ubatch, ub_why = _select_runtime_ubatch(
        topology_class, placement, int(best.get("ubatch", 8)), usable_gpu_mib
    )
    has_drafter = bool(drafter_arg) or str(ms.get("draft_kind", "none")) != "none"
    k_draft, k_why = _select_spec_draft_max(topology_class, placement, solver_k_star, has_drafter, is_moe)

    flags: list[str] = ["-m", model_arg, "-fit", "off", "-c", str(ctx_size)]
    rationales: list[dict[str, str]] = []
    env_vars: dict[str, str] = dict(best.get("env_vars") or {})

    # 1. Placement / -ngl / --moe-cache-mib (fork-only)
    if placement == "full_gpu":
        ngl_val = 99
        flags.extend(["-ngl", "99"])
        if topology_class in ("uma_amd_apu", "uma_apple_metal"):
            rationales.append(
                {
                    "flag": "-ngl 99",
                    "why": f"Model ({wl.total_weight_mib:.0f} MiB) fits inside {usable_gpu_mib:.0f} MiB UMA GPU pool; zero CPU-GPU split.",
                }
            )
        else:
            rationales.append(
                {
                    "flag": "-ngl 99",
                    "why": f"All {wl.n_layers} layers + KV fit inside {usable_gpu_mib:.0f} MiB VRAM; zero PCIe weight traffic.",
                }
            )
    elif placement == "hybrid_moe_cache":
        ngl_val = 99
        flags.extend(["-ngl", "99", "-ot", r"\.ffn_.*_exps=CPU"])
        rationales.append(
            {
                "flag": "-ngl 99 -ot \\.ffn_.*_exps=CPU",
                "why": "Pins dense attention/shared tensors on GPU while streaming sparse MoE experts from host RAM.",
            }
        )
        if orion_fork and moe_cache_mib >= 64:
            flags.extend(["--moe-cache-mib", str(moe_cache_mib)])
            cliff_note = (
                "clamped below 144 MiB CUDA-Graph skip cliff"
                if topology_class == "discrete_cuda"
                else "sized for hot-expert hit rate"
            )
            rationales.append(
                {
                    "flag": f"--moe-cache-mib {moe_cache_mib}",
                    "why": f"Caches hot routed MoE experts in VRAM ({cliff_note}); cuts host RAM traffic.",
                }
            )
    elif placement == "hybrid_layer_split":
        kv_reserve = float(wl.estimate_kv_mib(kv_dtype)) if kv_loc != "ddr4" else 0.0
        draft_reserve = (
            float(drafter_weight_mib)
            if drafter_weight_mib > 0.0
            else ((float(wl.draft_weight_mib) + float(wl.draft_kv_mib)) if has_drafter else 0.0)
        )
        graph_floor = float(cp.get("graph_vram_floor_mib") or 0.0) if topology_class == "discrete_cuda" else 0.0
        rt_ovh = 256.0 if topology_class != "cpu_only" else 0.0
        ngl_val = compute_hybrid_layer_offload(
            n_layers=int(wl.n_layers),
            total_weight_mib=float(wl.total_weight_mib),
            token_embd_mib=float(wl.token_embd_mib),
            usable_vram_mib=float(usable_gpu_mib),
            kv_mib=kv_reserve,
            draft_mib=draft_reserve,
            runtime_overhead_mib=rt_ovh,
            graph_vram_floor_mib=graph_floor,
        )
        flags.extend(["-ngl", str(ngl_val)])
        rationales.append(
            {
                "flag": f"-ngl {ngl_val}",
                "why": f"Memory-budget layer offload ({ngl_val}/{wl.n_layers} layers) fits {usable_gpu_mib:.0f} MiB VRAM safely without OOM.",
            }
        )
    else:
        ngl_val = 0
        flags.extend(["-ngl", "0"])
        rationales.append(
            {
                "flag": "-ngl 0",
                "why": "CPU-only execution avoids invalid GPU offload and routes full model through host DRAM IMC.",
            }
        )

    # 2. FlashAttention (-fa)
    flags.extend(["-fa", "on"])
    if topology_class == "discrete_cuda" and gpu_arch != "sm_61":
        fa_why = f"Enables fused {gpu_arch} Tensor Core FlashAttention and lossless Q8_0 KV cache."
    elif topology_class == "uma_amd_apu":
        fa_why = "Reduces attention memory traffic on unified LPDDR5X bus and unlocks Q8_0 KV cache."
    elif topology_class == "uma_apple_metal":
        fa_why = "Uses fused Metal FlashAttention kernel to minimize unified memory round-trips."
    else:
        fa_why = "Enables fused FlashAttention tiling and permits lossless Q8_0 KV quantization."
    rationales.append({"flag": "-fa on", "why": fa_why})

    # 3. KV Cache (-ctk / -ctv)
    flags.extend(["-ctk", kv_dtype, "-ctv", kv_dtype])
    kv_why = (
        "Lossless Q8_0 KV halves KV VRAM/bandwidth vs F16 with negligible perplexity impact."
        if kv_dtype == "q8_0"
        else "F16 KV selected where headroom is abundant and maximum numerical fidelity is desired."
    )
    rationales.append({"flag": f"-ctk {kv_dtype} -ctv {kv_dtype}", "why": kv_why})
    if kv_loc == "ddr4" and placement != "cpu_only":
        flags.append("--no-kv-offload")
        rationales.append(
            {
                "flag": "--no-kv-offload",
                "why": "Places global KV in host RAM so VRAM stays clear for weights and graph floor.",
            }
        )

    # 4. UMA memory loading (--no-mmap / load-mode none)
    load_mode = "mmap"
    if topology_class in ("uma_amd_apu", "uma_apple_metal"):
        load_mode = "none"
        flags.append("--no-mmap")
        rationales.append(
            {
                "flag": "--no-mmap (load-mode none)",
                "why": "Avoids UMA double-buffering between OS page cache and GPU GTT/Metal wired pool.",
            }
        )
    else:
        rationales.append(
            {
                "flag": "mmap (default)",
                "why": "Discrete VRAM/CPU topology benefits from OS page-cached mmap startup without GTT duplication.",
            }
        )

    # 5. Micro-batch (-ub)
    flags.extend(["-ub", str(ubatch)])
    rationales.append({"flag": f"-ub {ubatch}", "why": ub_why})

    # 6. CPU threads (-t)
    t_rec = max(1, int(phys_cores))
    if topology_class == "discrete_cuda" and placement == "full_gpu":
        t_rec = min(8, max(2, phys_cores // 2 if phys_cores >= 4 else phys_cores))
        t_why = f"Caps host helper threads at {t_rec} so full-GPU token dispatch avoids OS wake jitter."
    elif topology_class == "uma_amd_apu":
        t_rec = min(12, max(4, phys_cores))
        t_why = f"Uses {t_rec} Zen physical cores for sampling/host work without competing with iGPU LPDDR5X."
    else:
        t_why = f"Matches {t_rec} physical CPU cores to saturate host DRAM IMC without SMT thrashing."
    flags.extend(["-t", str(t_rec)])
    rationales.append({"flag": f"-t {t_rec}", "why": t_why})

    # 7. Multi-slot serving (-np)
    if slots > 1:
        flags.extend(["-np", str(slots), "--kv-unified", "--cont-batching"])
        rationales.append(
            {
                "flag": f"-np {slots} --kv-unified --cont-batching",
                "why": f"Shares one unified KV pool across {slots} concurrent slots with continuous batching.",
            }
        )

    # 8. Speculative decoding (--draft-max on stock llama-server; Orion-fork uses --spec-type/--spec-draft-n-max)
    if drafter_arg and k_draft > 0:
        if orion_fork:
            flags.extend(["-md", drafter_arg, "-ngld", "99", "--spec-draft-n-max", str(k_draft)])
            rationales.append({"flag": f"--spec-draft-n-max {k_draft}", "why": k_why})
        else:
            flags.extend(["-md", drafter_arg, "-ngld", "99", "--draft-max", str(k_draft)])
            rationales.append({"flag": f"--draft-max {k_draft}", "why": k_why})
    elif has_drafter and k_draft > 0:
        spec_type = str(ms.get("draft_kind", "draft-dflash2"))
        if orion_fork:
            flags.extend(["--spec-type", spec_type, "--spec-draft-n-max", str(k_draft)])
            rationales.append({"flag": f"--spec-draft-n-max {k_draft}", "why": k_why})
        else:
            flags.extend(["--draft-max", str(k_draft)])
            rationales.append({"flag": f"--draft-max {k_draft}", "why": k_why})

    # Clean env vars for non-hybrid placements (keep W4 vars only for hybrid MoE cache)
    if placement != "hybrid_moe_cache":
        env_vars = {}
    if topology_class == "uma_amd_apu":
        primary_bk = backend_recs[0]["backend"] if backend_recs else "vulkan-radv"
        env_vars.setdefault("ORION_PREFERRED_BACKEND", primary_bk)
        if primary_bk == "rocm-hip":
            env_vars.setdefault("HSA_ENABLE_SDMA", "0")

    knobs = {
        "placement": placement,
        "ngl": ngl_val,
        "kv_dtype": kv_dtype,
        "kv_location": kv_loc,
        "ubatch": ubatch,
        "threads": t_rec,
        "moe_cache_mib": moe_cache_mib,
        "load_mode": load_mode,
        "spec_draft_n_max": k_draft,
        "flash_attn": True,
        "ctx_size": ctx_size,
        "parallel_slots": slots,
    }
    return flags, env_vars, rationales, knobs


# ---------------------------------------------------------------------------
# Von-Neumann Bottleneck Breakdown (% of Silicon Ceiling) & Live STREAM Anchor
# ---------------------------------------------------------------------------


def _reanchor_silicon_from_layer_probe(
    *,
    sil_model: SiliconModel,
    sil_profile: dict[str, Any],
    gpu_name: str,
    gpu_arch: str,
    profile_name: str,
    topology_class: str,
    layer_probe_path: str | Path | None = None,
    layer_probe_data: Mapping[str, Any] | None = None,
    atlas_path: str | Path | None = None,
    has_explicit_silicon_json: bool = False,
) -> tuple[SiliconModel, dict[str, Any], dict[str, Any], Mapping[str, Any] | None]:
    """Re-anchor SiliconModel & silicon_profile GPU STREAM BW from live layer-probe/atlas."""
    prior_bw = round(float(sil_model.bw_gpu_gbps), 2)
    meta: dict[str, Any] = {
        "reanchored": False,
        "prior_bw_gpu_gbps": prior_bw,
        "live_stream_gbps": prior_bw,
        "stream_source": "silicon_profile",
    }
    loaded_lp: Mapping[str, Any] | None = None
    explicit_probe = layer_probe_data is not None or layer_probe_path is not None or atlas_path is not None
    if layer_probe_data is not None:
        loaded_lp = layer_probe_data
    elif layer_probe_path is not None:
        loaded_lp = load_json_strict(layer_probe_path)
    elif atlas_path is not None:
        loaded_lp = load_json_strict(atlas_path)
    elif topology_class == "discrete_cuda" and not has_explicit_silicon_json and DEFAULT_ATLAS_PATH.is_file():
        loaded_lp = load_json_strict(DEFAULT_ATLAS_PATH)

    if loaded_lp is None or topology_class == "cpu_only":
        return sil_model, sil_profile, meta, None

    eff_arch = gpu_arch if str(gpu_arch).startswith("sm_") else None
    if not eff_arch:
        low_prof = str(profile_name or "").lower()
        if "rtx3090" in low_prof or "3090" in str(gpu_name or "").lower():
            eff_arch = "sm_86"
        elif "p52" in low_prof or "p1000" in str(gpu_name or "").lower():
            eff_arch = "sm_61"

    atlas_ctx = _extract_atlas_context(loaded_lp, arch=eff_arch, preferred_gpu_name=gpu_name)
    live_bw = float(atlas_ctx.get("vram_stream_gbps") or 0.0)
    if not (atlas_ctx.get("probe_available") and live_bw > 0.0):
        return sil_model, sil_profile, meta, (loaded_lp if explicit_probe else None)

    is_prior_prof = str(sil_profile.get("provenance") or "").upper() == "PRIOR" or bool(sil_profile.get("synthetic"))
    if has_explicit_silicon_json and not explicit_probe and not is_prior_prof:
        return sil_model, sil_profile, meta, None

    new_sil_profile = dict(sil_profile)
    derived = dict(new_sil_profile.get("derived") or {})
    gmem = dict(derived.get("gpu_mem") or {})
    gmem["peak_read_gbps"] = round(live_bw, 2)
    gmem["peak_copy_gbps"] = round(live_bw, 2)
    l2_bw = float(atlas_ctx.get("l2_bw_gbps") or 0.0)
    if l2_bw > 0.0:
        gmem["l2_peak_read_gbps"] = round(l2_bw, 2)
    derived["gpu_mem"] = gmem
    new_sil_profile["derived"] = derived
    if isinstance(new_sil_profile.get("probe5_gpu_mem_controller"), Mapping):
        p5 = dict(new_sil_profile["probe5_gpu_mem_controller"])
        p5["peak_read_gbps"] = round(live_bw, 2)
        p5["peak_copy_gbps"] = round(live_bw, 2)
        if l2_bw > 0.0:
            p5["l2_peak_read_gbps"] = round(l2_bw, 2)
        new_sil_profile["probe5_gpu_mem_controller"] = p5

    new_model = replace(sil_model, bw_gpu_gbps=live_bw)
    meta = {
        "reanchored": abs(live_bw - prior_bw) >= 0.5,
        "prior_bw_gpu_gbps": prior_bw,
        "live_stream_gbps": round(live_bw, 2),
        "stream_source": str(atlas_ctx.get("source") or "layer_probe"),
    }
    return new_model, new_sil_profile, meta, (loaded_lp if explicit_probe else None)


def _compute_bottleneck_breakdown(
    opt_report: dict[str, Any],
    geom: Any,
    silicon: SiliconModel,
    topology_class: str,
    opt_knobs: dict[str, Any] | None = None,
    *,
    reanchor_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Decompose step latency into MEM, ALU, PCIe/UMA, Launch/Barrier, and Graph Cliff shares."""
    best = opt_report["stage1_static_config"]
    cp = best["constraint_proof"]
    wl = geom.workload
    placement = str(best["placement"])

    active_expert_mib = (
        float(wl.expert_weight_mib) * (float(wl.experts_active) / float(max(1, wl.expert_count)))
        if wl.is_sparse_moe
        else 0.0
    )
    active_total_mib = max(1.0, float(wl.shared_weight_mib) + active_expert_mib)
    if placement == "full_gpu":
        gpu_mib, cpu_mib, pcie_kib, pcie_xfers, launches = active_total_mib, 0.0, 64.0, 2, wl.n_layers * 10
    elif placement == "hybrid_moe_cache":
        hit_est = min(0.80, float(best.get("moe_cache_mib", 0.0)) / max(1.0, float(wl.expert_weight_mib)) * 2.2)
        gpu_mib = float(wl.shared_weight_mib) + active_expert_mib * hit_est
        cpu_mib = max(0.0, active_expert_mib * (1.0 - hit_est))
        pcie_kib, pcie_xfers, launches = wl.n_layers * 16.0, wl.n_layers * 2, wl.n_layers * 12
    elif placement == "hybrid_layer_split":
        ngl_val = int(opt_knobs.get("ngl", wl.n_layers // 2)) if opt_knobs else (wl.n_layers // 2)
        offload_frac = max(0.0, min(1.0, float(ngl_val) / float(max(1, int(wl.n_layers)))))
        gpu_mib, cpu_mib = active_total_mib * offload_frac, active_total_mib * (1.0 - offload_frac)
        pcie_kib, pcie_xfers, launches = wl.n_layers * 8.0, wl.n_layers, wl.n_layers * 8
    else:
        gpu_mib, cpu_mib, pcie_kib, pcie_xfers, launches = 0.0, active_total_mib, 0.0, 0, 0

    dag = predict_hybrid_step(
        silicon,
        gpu_bytes=gpu_mib * 1024.0 * 1024.0,
        cpu_bytes=cpu_mib * 1024.0 * 1024.0,
        pcie_act_bytes=pcie_kib * 1024.0,
        n_pcie_xfers=pcie_xfers,
        n_gpu_launches=launches,
        use_cuda_graph=(placement != "cpu_only"),
        quant_type=str(best.get("quant_type") or wl.weight_dtype),
        use_instruction_roofline=True,
        free_vram_mib=cp.get("free_vram_mib"),
        graph_vram_floor_mib=float(cp.get("graph_vram_floor_mib") or 144.0),
    )

    mem_us = float(dag.get("t_gpu_mem_us") or 0.0) + float(dag.get("t_cpu_eff_us") or 0.0)
    alu_us = float(dag.get("t_gpu_comp_us") or 0.0)
    pcie_uma_us = float(dag.get("t_pcie_act_us") or 0.0) + float(dag.get("t_dma_us") or 0.0)
    if silicon.is_uma and silicon.uma_pool_alpha > 0.0 and mem_us > 0.0:
        uma_share_us = mem_us * min(0.25, silicon.uma_pool_alpha * 0.5)
        pcie_uma_us += uma_share_us
        mem_us = max(0.0, mem_us - uma_share_us)
    cliff_pen = float(cp.get("skip_low_vram_penalty_us") or dag.get("skip_low_vram_penalty_us") or 0.0)
    cliff_hit = bool(cp.get("graph_cliff_active", dag.get("graph_cliff_active", False)))
    launch_us = max(
        0.0,
        float(dag.get("t_ctrl_us") or 0.0) - cliff_pen
        + float(dag.get("t_gpu_small_us") or 0.0)
        + float(dag.get("t_sync_router_us") or 0.0),
    )
    total_us = max(1e-6, mem_us + alu_us + pcie_uma_us + launch_us + cliff_pen)

    shares = {
        "mem_pct": round(100.0 * mem_us / total_us, 1),
        "alu_pct": round(100.0 * alu_us / total_us, 1),
        "pcie_uma_pct": round(100.0 * pcie_uma_us / total_us, 1),
        "launch_barrier_pct": round(100.0 * launch_us / total_us, 1),
        "graph_cliff_pct": round(100.0 * cliff_pen / total_us, 1),
    }

    active_gb = (active_total_mib * 1024.0 * 1024.0) / 1e9
    eff_bw = float(silicon.bw_cpu_gbps) if placement == "cpu_only" else max(1.0, float(silicon.bw_gpu_gbps))
    ceiling_tps = eff_bw / max(1e-6, active_gb)
    exp_tpot = max(0.1, float(opt_report["search_stats"]["expected_tpot_ms"]))
    pred_tps = 1000.0 / exp_tpot
    pct_ceiling = min(100.0, max(0.0, 100.0 * pred_tps / max(1e-6, ceiling_tps)))
    rm = dict(reanchor_meta or {})
    mc = compute_measured_ceiling_target(
        vram_stream_gbps=eff_bw,
        active_weight_mib=active_total_mib,
        measured_tps=pred_tps,
        measured_source="autopilot_pred_tg",
        stream_source=str(rm.get("stream_source") or ("cpu_dram" if placement == "cpu_only" else "silicon_profile")),
        prior_bw_gbps=rm.get("prior_bw_gpu_gbps") if (placement != "cpu_only" and rm.get("reanchored")) else None,
        is_speculative=bool(str(wl.draft_kind) != "none"),
    )

    dominant = max(
        [
            ("MEMORY_BW", shares["mem_pct"]),
            ("ALU_COMPUTE", shares["alu_pct"]),
            ("UMA_CONTENTION" if silicon.is_uma else "PCIE_DMA", shares["pcie_uma_pct"]),
            ("LAUNCH_BARRIER", shares["launch_barrier_pct"]),
            ("GRAPH_CLIFF", shares["graph_cliff_pct"]),
        ],
        key=lambda x: x[1],
    )[0]

    # Highest-ROI next opportunity tailored to bottleneck + topology
    if cliff_hit:
        next_roi = "Reduce --moe-cache-mib or KV footprint to stay >=144 MiB above CUDA-Graph skip cliff."
    elif topology_class == "uma_amd_apu":
        next_roi = "A/B vulkan-radv vs rocm-hip (rocWMMA) and verify ttm.pages_limit >= 80% RAM for full UMA speed."
    elif topology_class == "discrete_cuda" and placement == "hybrid_moe_cache":
        next_roi = "Collect real MCT1 MoE trace + run --sweep to maximize hot-expert cache hit rate & K*(H_sem)."
    elif topology_class == "discrete_cuda" and placement == "full_gpu":
        next_roi = "Add a fast small drafter (-md) with K=5..8 or run --sweep on ubatch/KV to push past memory wall."
    elif topology_class == "uma_apple_metal":
        next_roi = "Benchmark Q4_K vs Q8_0 KV + draft model to amortize Apple unified LPDDR5X decode reads."
    else:
        next_roi = "Ensure NUMA-local allocation, Transparent HugePages (always), and Q4_0/Q4_K repacked weights."

    return {
        "dominant_bottleneck": dominant,
        "predicted_tok_s": round(pred_tps, 2),
        "active_weight_mib": round(active_total_mib, 2),
        "silicon_ceiling_tok_s": round(ceiling_tps, 2),
        "pct_of_silicon_ceiling": round(pct_ceiling, 1),
        "stream_100pct_tps": mc.get("stream_100pct_tps"),
        "target_95pct_tps": mc.get("target_95pct_tps"),
        "measured_stream_pct": mc.get("measured_stream_pct"),
        "gap_to_95pct_us": mc.get("gap_to_95pct_us"),
        "headroom_status": mc.get("headroom_status"),
        "measured_ceiling": mc,
        "graph_cliff_triggered": cliff_hit,
        "shares_pct": shares,
        "components_us": {
            "mem_us": round(mem_us, 1),
            "alu_us": round(alu_us, 1),
            "pcie_uma_us": round(pcie_uma_us, 1),
            "launch_barrier_us": round(launch_us, 1),
            "graph_cliff_us": round(cliff_pen, 1),
        },
        "next_highest_roi": next_roi,
    }


# ---------------------------------------------------------------------------
# Stage 1.5 (Opt-In `--sweep`): Physics-Pruned Taguchi L9 Orthogonal Sweep
# ---------------------------------------------------------------------------


def _centered_int_levels(center: int, candidates: list[int]) -> list[int]:
    """Pick 3 ordered levels centered around `center` from an ordered ladder."""
    uniq = sorted(set(int(x) for x in candidates if int(x) > 0))
    if center not in uniq:
        uniq = sorted(set(uniq + [int(center)]))
    idx = uniq.index(int(center))
    if len(uniq) <= 3:
        return uniq
    if idx == 0:
        return uniq[:3]
    if idx == len(uniq) - 1:
        return uniq[-3:]
    return [uniq[idx - 1], uniq[idx], uniq[idx + 1]]


def build_physics_pruned_l9_sweep(
    *,
    silicon: SiliconModel,
    topology_class: str,
    opt_report: dict[str, Any],
    geom: Any,
    base_knobs: dict[str, Any],
    usable_gpu_mib: float,
    total_vram_mib: float,
    graph_vram_floor_mib: float = 144.0,
    sweep_runner: Callable[[dict[str, Any]], float] | None = None,
) -> dict[str, Any]:
    """Build and evaluate a physics-pruned Taguchi L9 orthogonal array centered on the VN optimum."""
    from .doe_tuner import Factor, analyze_taguchi, generate_taguchi_design

    placement = str(base_knobs["placement"])
    wl = geom.workload
    best = opt_report["stage1_static_config"]
    cp = best["constraint_proof"]
    base_vram = float(cp.get("peak_vram_mib") or 0.0)
    base_tpot = max(0.5, float(opt_report["search_stats"]["expected_tpot_ms"]))
    phys_t = max(1, int(base_knobs["threads"]))
    has_drafter = int(base_knobs.get("spec_draft_n_max") or 0) > 0

    # Construct 4x3 Taguchi L9 factor space centered on the physics optimum
    if topology_class == "uma_amd_apu":
        ub_lvls = _centered_int_levels(int(base_knobs["ubatch"]), [256, 512, 1024, 2048])
        t_lvls = _centered_int_levels(phys_t, [4, 8, 12, 16])
        factors = [
            Factor("backend", ["vulkan-radv", "rocm-hip"]),
            Factor("ubatch", ub_lvls),
            Factor("threads", t_lvls),
            Factor("kv_dtype", ["q8_0", "f16"]),
        ]
    elif placement == "hybrid_moe_cache":
        mc = max(64, int(base_knobs["moe_cache_mib"]))
        mc_lo = max(0, int(round((mc * 0.75) / 32.0)) * 32)
        mc_hi = int(round((mc * 1.35) / 32.0)) * 32
        mc_lvls = sorted({mc_lo, mc, max(mc + 192, mc_hi)})
        ub_lvls = _centered_int_levels(int(base_knobs["ubatch"]), [4, 8, 16, 32])
        t_lvls = _centered_int_levels(phys_t, [4, 5, 6, 8, 12])
        if has_drafter:
            k_lvls = _centered_int_levels(max(2, int(base_knobs["spec_draft_n_max"])), [2, 3, 4])
            fourth_factor = Factor("spec_draft_n_max", k_lvls)
        else:
            fourth_factor = Factor("kv_dtype", ["q8_0", "f16"])
        factors = [
            Factor("moe_cache_mib", mc_lvls),
            Factor("ubatch", ub_lvls),
            Factor("threads", t_lvls),
            fourth_factor,
        ]
    elif topology_class == "cpu_only":
        ub_lvls = _centered_int_levels(int(base_knobs["ubatch"]), [128, 256, 512, 1024])
        t_lvls = _centered_int_levels(phys_t, [max(1, phys_t - 2), phys_t, phys_t + 2])
        factors = [
            Factor("ubatch", ub_lvls),
            Factor("threads", t_lvls),
            Factor("kv_dtype", ["q8_0", "f16"]),
            Factor("mmap_mode", ["mmap", "no-mmap"]),
        ]
    else:
        ub_lvls = _centered_int_levels(int(base_knobs["ubatch"]), [512, 1024, 2048])
        t_lvls = _centered_int_levels(phys_t, [2, 4, 6, 8, 12])
        if has_drafter:
            k_lvls = _centered_int_levels(max(3, int(base_knobs["spec_draft_n_max"])), [3, 5, 8])
            fourth_factor = Factor("spec_draft_n_max", k_lvls)
        else:
            fourth_factor = Factor("mmap_mode", ["mmap", "no-mmap"])
        factors = [
            Factor("ubatch", ub_lvls),
            Factor("threads", t_lvls),
            Factor("kv_dtype", ["q8_0", "f16"]),
            fourth_factor,
        ]

    design = generate_taguchi_design(factors)
    kv_q8_mib = float(wl.estimate_kv_mib("q8_0"))
    feasible_runs: list[dict[str, Any]] = []
    pruned_runs: list[dict[str, Any]] = []
    all_responses: list[float] = []

    def _estimate_run_vram_and_prune(params: dict[str, Any]) -> tuple[float, str | None]:
        est_v = base_vram
        if "moe_cache_mib" in params:
            est_v += float(params["moe_cache_mib"]) - float(base_knobs["moe_cache_mib"])
        p_kv = params.get("kv_dtype") or params.get("kv_type")
        if p_kv == "f16" and base_knobs["kv_dtype"] == "q8_0":
            est_v += kv_q8_mib
        elif p_kv == "q8_0" and base_knobs["kv_dtype"] == "f16":
            est_v -= 0.5 * kv_q8_mib
        ub_p = int(params.get("ubatch", base_knobs["ubatch"]))
        k_p = int(params.get("spec_draft_n_max", base_knobs["spec_draft_n_max"]))
        scratch_delta = 0.0
        if placement == "hybrid_moe_cache":
            scratch_delta = max(0.0, (ub_p - int(base_knobs["ubatch"])) * 1.5) + max(0.0, (k_p - 2) * 8.0)
        est_v = max(0.0, est_v + scratch_delta)

        reason: str | None = None
        if placement != "cpu_only" and usable_gpu_mib > 0.0 and est_v > usable_gpu_mib:
            reason = f"OOM: est_vram={est_v:.0f} MiB > usable_gpu={usable_gpu_mib:.0f} MiB"
        elif (
            topology_class == "discrete_cuda"
            and not silicon.is_uma
            and total_vram_mib > 0.0
            and (total_vram_mib - est_v) < graph_vram_floor_mib
        ):
            headroom = total_vram_mib - est_v
            reason = f"GRAPH_CLIFF: headroom={headroom:.0f} MiB < {graph_vram_floor_mib:.0f} MiB floor"
        return est_v, reason

    is_empirical = sweep_runner is not None
    mode_label = "measured" if is_empirical else "physics_proxy_projection"

    for run in design["runs"]:
        params = dict(run["params"])
        est_vram, prune_reason = _estimate_run_vram_and_prune(params)

        if prune_reason is not None:
            pruned_runs.append(
                {
                    "run_id": run["run_id"],
                    "params": params,
                    "est_vram_mib": round(est_vram, 1),
                    "prune_reason": prune_reason,
                }
            )
            all_responses.append(0.1)
            continue

        if sweep_runner is not None:
            score_tps = max(0.1, float(sweep_runner(params)))
            source = "measured"
        else:
            mult = 1.0
            if params.get("backend") == "rocm-hip":
                mult *= 0.97
            if params.get("kv_dtype") == "f16":
                mult *= 0.96
            if params.get("mmap_mode") == "no-mmap" and topology_class == "cpu_only":
                mult *= 0.99
            if "moe_cache_mib" in params:
                delta_mc = float(params["moe_cache_mib"]) - float(base_knobs["moe_cache_mib"])
                mult *= 1.0 + max(-0.08, min(0.06, delta_mc / max(512.0, float(wl.expert_weight_mib or 2048.0))))
            t_p = int(params.get("threads", phys_t))
            if t_p != phys_t:
                mult *= max(0.88, 1.0 - 0.015 * abs(t_p - phys_t))
            if int(params.get("ubatch", base_knobs["ubatch"])) != int(base_knobs["ubatch"]):
                mult *= 0.985
            score_tps = round((1000.0 / base_tpot) * mult, 3)
            source = "physics_proxy_projection"

        all_responses.append(score_tps)
        feasible_runs.append(
            {
                "run_id": run["run_id"],
                "params": params,
                "est_vram_mib": round(est_vram, 1),
                "tok_s": round(score_tps, 3),
                "source": source,
            }
        )

    analysis = analyze_taguchi(design, all_responses, higher_is_better=True)
    best_feasible = max(feasible_runs, key=lambda r: r["tok_s"]) if feasible_runs else None
    rec_params = dict(analysis["recommended_optimal_params"])
    _, rec_prune_reason = _estimate_run_vram_and_prune(rec_params)
    if rec_prune_reason is not None and best_feasible is not None:
        rec_params = dict(best_feasible["params"])

    return {
        "mode": mode_label,
        "empirical": is_empirical,
        "array": design["array"],
        "n_design_runs": design["n_runs"],
        "full_grid_runs": design["full_grid_runs"],
        "speedup_vs_grid": design["speedup_vs_grid"],
        "n_feasible": len(feasible_runs),
        "n_pruned": len(pruned_runs),
        "pruned_runs": pruned_runs,
        "feasible_runs": feasible_runs,
        "factor_ranks": analysis["factor_ranks"],
        "recommended_params": rec_params,
        "best_feasible_run": best_feasible,
        "evaluation_mode": mode_label,
    }


# ---------------------------------------------------------------------------
# Artifact Writers (`preset.ini`, `run_optimized.sh`, `autopilot_report.md`)
# ---------------------------------------------------------------------------


def _set_flag_pair(flags: list[str], flag: str, value: str) -> None:
    if flag in flags:
        idx = flags.index(flag)
        if idx + 1 < len(flags):
            flags[idx + 1] = value
            return
    flags.extend([flag, value])


def _remove_flag_with_arg(flags: list[str], flag: str) -> None:
    while flag in flags:
        idx = flags.index(flag)
        if idx + 1 < len(flags):
            del flags[idx : idx + 2]
        else:
            del flags[idx]


def _apply_sweep_recommendations(
    *,
    opt_knobs: dict[str, Any],
    opt_flags: list[str],
    opt_env: dict[str, str],
    flag_rationales: list[dict[str, str]],
    sweep_result: dict[str, Any] | None,
    has_drafter: bool,
    orion_fork: bool = False,
) -> None:
    """Propagate Stage 1.5 recommended_params cleanly into Stage 2 & Stage 3 flags/knobs/env."""
    if not sweep_result:
        return
    rec = sweep_result.get("recommended_params") or {}
    if not rec:
        return

    applied: dict[str, Any] = {}
    if "ubatch" in rec and rec["ubatch"] is not None:
        ub = max(1, int(rec["ubatch"]))
        opt_knobs["ubatch"] = ub
        _set_flag_pair(opt_flags, "-ub", str(ub))
        applied["ubatch"] = ub

    if "threads" in rec and rec["threads"] is not None:
        th = max(1, int(rec["threads"]))
        opt_knobs["threads"] = th
        _set_flag_pair(opt_flags, "-t", str(th))
        applied["threads"] = th

    kv_val = rec.get("kv_type") if rec.get("kv_type") is not None else rec.get("kv_dtype")
    if kv_val is not None:
        kvd = str(kv_val)
        opt_knobs["kv_dtype"] = kvd
        _set_flag_pair(opt_flags, "-ctk", kvd)
        _set_flag_pair(opt_flags, "-ctv", kvd)
        applied["kv_dtype"] = kvd

    if "moe_cache_mib" in rec and rec["moe_cache_mib"] is not None:
        mc = max(0, int(round(float(rec["moe_cache_mib"]))))
        opt_knobs["moe_cache_mib"] = mc
        if orion_fork and mc >= 64:
            _set_flag_pair(opt_flags, "--moe-cache-mib", str(mc))
        else:
            _remove_flag_with_arg(opt_flags, "--moe-cache-mib")
        applied["moe_cache_mib"] = mc

    if has_drafter and "spec_draft_n_max" in rec and rec["spec_draft_n_max"] is not None:
        k = max(0, int(rec["spec_draft_n_max"]))
        opt_knobs["spec_draft_n_max"] = k
        draft_flag = "--spec-draft-n-max" if orion_fork else "--draft-max"
        other_flag = "--draft-max" if orion_fork else "--spec-draft-n-max"
        _remove_flag_with_arg(opt_flags, other_flag)
        if k > 0:
            _set_flag_pair(opt_flags, draft_flag, str(k))
        else:
            _remove_flag_with_arg(opt_flags, draft_flag)
        applied["spec_draft_n_max"] = k

    if "no_mmap" in rec or "mmap_mode" in rec:
        use_no_mmap = (
            bool(rec["no_mmap"])
            if "no_mmap" in rec
            else (str(rec["mmap_mode"]).strip().lower() in ("no-mmap", "none", "true", "1"))
        )
        opt_knobs["load_mode"] = "none" if use_no_mmap else "mmap"
        if use_no_mmap:
            if "--no-mmap" not in opt_flags:
                opt_flags.append("--no-mmap")
        else:
            while "--no-mmap" in opt_flags:
                opt_flags.remove("--no-mmap")
        applied["load_mode"] = opt_knobs["load_mode"]

    if "backend" in rec and rec["backend"]:
        bk = str(rec["backend"])
        opt_knobs["backend"] = bk
        opt_env["ORION_PREFERRED_BACKEND"] = bk
        if bk == "rocm-hip":
            opt_env["HSA_ENABLE_SDMA"] = "0"
        elif opt_env.get("HSA_ENABLE_SDMA") == "0":
            opt_env.pop("HSA_ENABLE_SDMA", None)
        applied["backend"] = bk

    if applied:
        sweep_result["applied_to_stage2_and_3"] = True
        mode_tag = str(sweep_result.get("mode") or "physics_proxy_projection")
        flag_rationales.append(
            {
                "flag": "Stage 1.5 Sweep",
                "why": f"Applied {mode_tag} winning params ({json.dumps(applied, sort_keys=True)}) to Stage 2/3.",
            }
        )


def _build_preset_ini(
    *,
    model_name: str,
    model_arg: str,
    drafter_arg: str | None,
    knobs: dict[str, Any],
    flags: list[str],
    env_vars: dict[str, str],
    profile_name: str,
    topology_class: str,
    orion_fork: bool = False,
) -> str:
    safe_model_name = _ascii_clean(model_name).strip()
    safe_model_arg = _ascii_clean(model_arg).strip()
    safe_drafter_arg = _ascii_clean(drafter_arg).strip() if drafter_arg else None
    safe_profile = _ascii_clean(profile_name).strip()
    safe_topo = _ascii_clean(topology_class).strip()
    safe_kv = _ascii_clean(knobs["kv_dtype"]).strip()
    section = "".join(ch if (ch.isalnum() or ch in "-_.") else "-" for ch in safe_model_name).strip("-") or "autopilot-model"
    lines = [
        f"# Auto-generated by rooflab autopilot (profile={safe_profile}, topology={safe_topo})",
        f"[{section}]",
        f"model = {safe_model_arg}",
        f"ctx-size = {int(knobs['ctx_size'])}",
        f"ubatch-size = {int(knobs['ubatch'])}",
        f"threads = {int(knobs['threads'])}",
        "flash-attn = on",
        f"cache-type-k = {safe_kv}",
        f"cache-type-v = {safe_kv}",
        "fit = off",
    ]
    if knobs["placement"] == "full_gpu":
        lines.append("n-gpu-layers = 99")
    elif knobs["placement"] == "hybrid_moe_cache":
        lines.append("n-gpu-layers = 99")
        lines.append(r"override-tensor = \.ffn_.*_exps=CPU")
        if orion_fork and int(knobs.get("moe_cache_mib", 0)) >= 64:
            lines.append(f"moe-cache-mib = {int(knobs['moe_cache_mib'])}")
    elif knobs["placement"] == "hybrid_layer_split":
        ngl_val = knobs.get("ngl")
        if ngl_val is None and "-ngl" in flags:
            ngl_idx = flags.index("-ngl") + 1
            ngl_val = flags[ngl_idx] if ngl_idx < len(flags) else 0
        lines.append(f"n-gpu-layers = {ngl_val if ngl_val is not None else 0}")
    else:
        lines.append("n-gpu-layers = 0")
    if knobs["load_mode"] == "none":
        lines.append("no-mmap = true")
    if knobs["kv_location"] == "ddr4" and knobs["placement"] != "cpu_only":
        lines.append("no-kv-offload = true")
    if knobs["parallel_slots"] > 1:
        lines.append(f"parallel = {int(knobs['parallel_slots'])}")
        lines.append("kv-unified = true")
        lines.append("cont-batching = true")
    if safe_drafter_arg and int(knobs.get("spec_draft_n_max", 0)) > 0:
        lines.append(f"model-draft = {safe_drafter_arg}")
        lines.append("n-gpu-layers-draft = 99")
        lines.append(f"draft-max = {int(knobs['spec_draft_n_max'])}")
    elif int(knobs.get("spec_draft_n_max", 0)) > 0:
        lines.append(f"draft-max = {int(knobs['spec_draft_n_max'])}")
    for k, v in sorted(env_vars.items()):
        ks = str(k)
        if not _ENV_KEY_RE.match(ks):
            raise ValueError(f"Unsafe environment variable key: {k!r}")
        lines.append(f"# env: {ks}={_ascii_clean(v).strip()}")
    return "\n".join(_ascii_clean(ln) for ln in lines) + "\n"


def _build_run_script(
    *,
    llama_server_bin: str,
    flags: list[str],
    env_vars: dict[str, str],
    profile_name: str,
    topology_class: str,
    host: str = "127.0.0.1",
    port: int = 8081,
) -> str:
    safe_bin = _CTRL_CHARS_RE.sub("", str(llama_server_bin or "llama-server")).strip() or "llama-server"
    safe_profile = _ascii_clean(profile_name).strip()
    safe_topo = _ascii_clean(topology_class).strip()
    safe_host = _ascii_clean(host).strip() or "127.0.0.1"
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"# Auto-generated by rooflab autopilot (profile={safe_profile}, topology={safe_topo})",
        f"DEFAULT_LLAMA_SERVER={shlex.quote(safe_bin)}",
        'LLAMA_SERVER="${LLAMA_SERVER:-${DEFAULT_LLAMA_SERVER}}"',
    ]
    for k, v in sorted(env_vars.items()):
        ks = str(k)
        if not _ENV_KEY_RE.match(ks):
            raise ValueError(f"Unsafe environment variable key: {k!r}")
        lines.append(f"export {ks}={shlex.quote(_ascii_clean(v))}")
    quoted_flags = " \\\n  ".join(shlex.quote(_ascii_clean(f)) for f in flags)
    lines.append('exec "${LLAMA_SERVER}" \\')
    lines.append(f"  --host {shlex.quote(safe_host)} --port {int(port)} \\")
    lines.append(f"  {quoted_flags} \\")
    lines.append('  "$@"')
    return "\n".join(lines) + "\n"


def _build_markdown_report(summary: dict[str, Any]) -> str:
    st0 = summary["stage0_hardware"]
    st1 = summary["stage1_plan"]
    bn = st1["bottleneck_breakdown"]
    mem = st0["memory_summary"]
    lines = [
        "# rooflab Autopilot Report",
        "",
        "## Stage 0: Hardware Discovery & OS Health",
        f"- **Profile:** `{st0['profile_name']}` (`{st0['topology_class']}` / `{st0['gpu_arch']}`)",
        f"- **GPU:** {st0['gpu_name']} | Usable GPU Pool: {mem['usable_gpu_mib']} MiB | UMA: {mem['is_uma']}",
        f"- **CPU / RAM:** {st0['cpu_model']} ({st0['cpu_cores']}C) | RAM: {mem['ram_total_mib']} MiB | Swap Used: {mem['swap_used_mib']} MiB",
    ]
    if mem.get("gtt_total_mib") is not None:
        lines.append(f"- **AMD GTT Pool:** {mem['gtt_free_mib']}/{mem['gtt_total_mib']} MiB free")
    if st0["os_warnings"]:
        lines.append("")
        lines.append("### OS / Kernel Health Warnings")
        for w in st0["os_warnings"]:
            lines.append(f"- {w}")

    lines.extend(
        [
            "",
            "## Stage 1: Coupled Physics Plan & Top-K Pareto Candidates",
            f"- **Model:** {st1['model_summary']['name']} ({st1['model_summary']['total_weight_mib']:.1f} MiB, {st1['model_summary']['weight_dtype']})",
            f"- **Dominant Bottleneck:** `{bn['dominant_bottleneck']}` ({bn['pct_of_silicon_ceiling']:.1f}% of {bn['silicon_ceiling_tok_s']:.1f} t/s silicon ceiling)",
        ]
    )
    if bn.get("stream_100pct_tps") is not None:
        lines.append(
            f"- **Measured STREAM Target:** 100% = {float(bn['stream_100pct_tps']):.2f} t/s "
            f"| Target 95% = {float(bn['target_95pct_tps']):.2f} t/s "
            f"| Utilization = {float(bn['measured_stream_pct']):.2f}% "
            f"| Gap to 95% = {float(bn['gap_to_95pct_us']):.2f} us/tok "
            f"| Status: `{bn.get('headroom_status')}`"
        )
    lines.extend(
        [
            "",
            "| Candidate | Placement | Ctx | Slots | KV | ubatch | VRAM (MiB) | Pred (t/s) |",
            "|---|---|---:|---:|---|---:|---:|---:|",
        ]
    )
    for cand in st1["pareto_candidates"]:
        if not cand.get("feasible", True):
            lines.append(
                f"| {cand['tier']} | infeasible | {cand['ctx_size']} | {cand['parallel_slots']} | "
                f"- | - | - | - |"
            )
        else:
            lines.append(
                f"| {cand['tier']} | {cand['placement']} | {cand['ctx_size']} | {cand['parallel_slots']} | "
                f"{cand['kv_dtype']} | {cand['ubatch']} | {cand['vram_mib']:.0f} | {cand['predicted_tok_s']:.2f} |"
            )

    lines.extend(["", "### Backend Matrix"])
    for bk in st0["backend_recommendations"]:
        lines.append(f"- **P{bk['priority']} `{bk['backend']}`** (detected={bk['detected']}): {bk['why']}")

    lines.extend(["", "### Chosen Flags & 1-Line Rationales"])
    for item in st1["flag_rationales"]:
        lines.append(f"- `{item['flag']}`: {item['why']}")

    if summary.get("stage1_5_sweep"):
        sw = summary["stage1_5_sweep"]
        sw_mode = sw.get("mode", sw.get("evaluation_mode", "physics_proxy_projection"))
        sw_emp = sw.get("empirical", sw_mode == "measured")
        lines.extend(
            [
                "",
                f"## Stage 1.5: Physics-Pruned Taguchi {sw['array']} Sweep",
                f"- **Mode:** `{sw_mode}` (`empirical={sw_emp}`)",
                f"- **Design:** {sw['n_design_runs']} runs ({sw['speedup_vs_grid']}x smaller than {sw['full_grid_runs']}-point full grid)",
                f"- **Physics Pruning:** {sw['n_feasible']} feasible, {sw['n_pruned']} pruned (OOM/Graph Cliff)",
                f"- **Recommended Factors:** `{json.dumps(sw['recommended_params'], sort_keys=True)}`",
            ]
        )

    st2 = summary["stage2_ab_gate"]
    lines.extend(["", "## Stage 2: Empirical A/B Gate"])
    if st2["status"] == "SKIPPED_PLAN_ONLY":
        lines.append("- Skipped (`--plan-only` mode). Re-run with `--run-ab --llama-server <bin>` to measure empirical AB/BA delta.")
    elif st2["status"] == "SKIPPED_MISSING_LLAMA_BENCH":
        lines.append(f"- **Error/Skipped (`SKIPPED_MISSING_LLAMA_BENCH`):** {st2.get('instructions', 'llama-bench missing')}")
    elif st2.get("verdict") == "VOID" or st2.get("void"):
        lines.append(
            f"- **Verdict:** `VOID` (hard safety breach; zero deltas/rankings permitted) | "
            f"Reasons: {', '.join(st2.get('failure_reasons') or [])}"
        )
    else:
        lines.append(f"- **Verdict:** `{st2.get('verdict', 'UNKNOWN')}` | Gate Passed: `{st2.get('gate_passed')}`")
        if st2.get("stats"):
            s = st2["stats"]
            lines.append(
                f"- **Delta:** {s.get('pct_delta', 0.0):+.2f}% | 95% CI: [{s.get('ci_low_pct', 0.0):+.2f}%, {s.get('ci_high_pct', 0.0):+.2f}%] | "
                f"Peak VRAM: {st2.get('peak_vram_mib', 0.0):.1f} MiB | Swap Delta: {st2.get('max_swap_delta_kb', 0)} kB"
            )
        if isinstance(st2.get("measured_ceiling"), Mapping) and st2["measured_ceiling"].get("available"):
            mc2 = st2["measured_ceiling"]
            lines.append(
                f"- **Empirical STREAM Utilization:** `{mc2.get('measured_tps')} t/s` = `{mc2.get('measured_stream_pct')}%` "
                f"of `{mc2.get('stream_100pct_tps')} t/s` (Target 95%: `{mc2.get('target_95pct_tps')} t/s`, "
                f"Gap: `{mc2.get('gap_to_95pct_us')} us/tok`, Status: `{mc2.get('headroom_status')}`)"
            )

    lines.extend(
        [
            "",
            "## Next Highest-ROI Opportunity",
            f"- {bn['next_highest_roi']}",
        ]
    )
    disc = summary.get("stage1_discover")
    if isinstance(disc, dict) and disc.get("opportunities"):
        lines.extend(
            [
                "",
                "## Inside-Out 5-Layer Opportunity Scan (`rooflab discover`)",
                "",
                "| Rank | Layer | ID | Status | Est. Save (us/tok) | Stop Threshold |",
                "|---:|---|---|---|---:|---|",
            ]
        )
        for opp in disc.get("opportunities") or []:
            lines.append(
                f"| {opp.get('rank')} | {opp.get('layer_label')} | `{opp.get('id')}` | "
                f"`{opp.get('status')}` | {float(opp.get('est_savings_us', 0.0)):.1f} | {opp.get('stop_threshold')} |"
            )
        fb = disc.get("nogo_feedback_loop") or {}
        if fb.get("promoted_ids"):
            lines.append("")
            lines.append(f"- **Post-Wave `RECHECK_PROMOTED`:** `{', '.join(fb['promoted_ids'])}`")
        if fb.get("entries"):
            lines.append("")
            lines.append("### NO-GO Post-Mortem Feedback Loop")
            for ent in fb["entries"]:
                lines.append(
                    f"- `{ent.get('id')}` [`{ent.get('failure_class')}`]: {ent.get('root_cause_why')} "
                    f"| Recheck: {ent.get('recheck_trigger')} | Pivot: {ent.get('pivot_hypothesis')}"
                )
    return "\n".join(_ascii_clean(ln) for ln in lines) + "\n"


# ---------------------------------------------------------------------------
# Glass-Box Live Terminal Rendering (<= 78 cols, pure ASCII)
# ---------------------------------------------------------------------------


def render_autopilot_glass_box(summary: dict[str, Any], *, width: int = MAX_BOX_WIDTH) -> str:
    """Render all Autopilot stages into clean <=78-column pure-ASCII Glass-Box panels."""
    st0 = summary["stage0_hardware"]
    st1 = summary["stage1_plan"]
    bn = st1["bottleneck_breakdown"]
    mem = st0["memory_summary"]
    panels: list[str] = []

    # Stage 0 Panel
    s0_lines = [
        f"Profile : {st0['profile_name']} [{st0['topology_class']} / {st0['gpu_arch']}]",
        f"GPU     : {st0['gpu_name']}",
        f"CPU/RAM : {st0['cpu_model']} ({st0['cpu_cores']}C) | RAM {mem['ram_total_mib']} MiB | Swap {mem['swap_used_mib']} MiB",
    ]
    if mem["is_uma"] and mem.get("gtt_total_mib") is not None:
        s0_lines.append(
            f"UMA/GTT : Usable {mem['usable_gpu_mib']} MiB | GTT free {mem['gtt_free_mib']}/{mem['gtt_total_mib']} MiB"
        )
    elif mem["vram_total_mib"] > 0:
        s0_lines.append(
            f"VRAM    : Free {mem['vram_free_mib']}/{mem['vram_total_mib']} MiB | Usable cap {mem['usable_gpu_mib']} MiB"
        )
    else:
        s0_lines.append("VRAM    : None (CPU-only DRAM bandwidth mode)")
    bk_str = ", ".join(f"P{b['priority']}:{b['backend']}" for b in st0["backend_recommendations"])
    s0_lines.append(f"Backends: {bk_str}")
    if st0["os_warnings"]:
        s0_lines.append("---")
        s0_lines.append("OS / Kernel Health:")
        for w in st0["os_warnings"]:
            s0_lines.append(f"  [!] {w}")
    panels.append(_box_panel("ROOFLAB AUTOPILOT // STAGE 0: HARDWARE DISCOVERY & OS HEALTH", s0_lines, width))

    # Stage 1 Panel
    ms = st1["model_summary"]
    sh = bn["shares_pct"]
    s1_lines = [
        f"Model   : {ms['name']} ({ms['total_weight_mib']:.0f} MiB, {ms['weight_dtype']}, L={ms['n_layers']})",
    ]
    if st1.get("drafter_summary"):
        ds = st1["drafter_summary"]
        s1_lines.append(f"Drafter : {ds['name']} ({ds['total_weight_mib']:.0f} MiB, {ds['weight_dtype']})")
    s1_lines.extend(
        [
            "---",
            "Top-K Pareto Frontier (Coupled Von-Neumann Solver):",
            "  Tier        Placement          Ctx    Slots  KV    VRAM    Pred t/s",
        ]
    )
    for c in st1["pareto_candidates"]:
        if not c.get("feasible", True):
            s1_lines.append(
                f"  {c['tier']:<11} {'infeasible':<18} {c['ctx_size']:<6} {c['parallel_slots']:<6} "
                f"{'-':<5} {'-':>6}  {'-':>6}"
            )
        else:
            s1_lines.append(
                f"  {c['tier']:<11} {c['placement']:<18} {c['ctx_size']:<6} {c['parallel_slots']:<6} "
                f"{c['kv_dtype']:<5} {c['vram_mib']:>5.0f}M  {c['predicted_tok_s']:>6.2f}"
            )
    s1_lines.extend(
        [
            "---",
            f"Von-Neumann Bottleneck Breakdown ({bn['pct_of_silicon_ceiling']:.1f}% of {bn['silicon_ceiling_tok_s']:.1f} t/s ceiling):",
        ]
    )
    if bn.get("stream_100pct_tps") is not None:
        s1_lines.append(
            f"STREAM  : {float(bn['stream_100pct_tps']):.1f}t/s 95%={float(bn['target_95pct_tps']):.1f} "
            f"| {float(bn['measured_stream_pct']):.1f}% [{bn.get('headroom_status')}] gap={float(bn['gap_to_95pct_us']):.0f}us"
        )
    s1_lines.extend(
        [
            f"  MEM BW        {_ascii_bar(sh['mem_pct'])} {sh['mem_pct']:5.1f}%  (dom: {bn['dominant_bottleneck']})",
            f"  ALU Compute   {_ascii_bar(sh['alu_pct'])} {sh['alu_pct']:5.1f}%",
            f"  PCIe / UMA    {_ascii_bar(sh['pcie_uma_pct'])} {sh['pcie_uma_pct']:5.1f}%",
            f"  Launch/Barr   {_ascii_bar(sh['launch_barrier_pct'])} {sh['launch_barrier_pct']:5.1f}%",
            f"  Graph Cliff   {_ascii_bar(sh['graph_cliff_pct'])} {sh['graph_cliff_pct']:5.1f}%",
            "---",
            "Chosen Flags (1-Line Physics 'Why'):",
        ]
    )
    for item in st1["flag_rationales"]:
        s1_lines.append(f"  {item['flag']}: {item['why']}")
    panels.append(_box_panel("ROOFLAB AUTOPILOT // STAGE 1: PHYSICS PLAN & PARETO MATRIX", s1_lines, width))

    # Optional Stage 1.5 Taguchi L9 Sweep Panel
    if summary.get("stage1_5_sweep"):
        sw = summary["stage1_5_sweep"]
        sw_mode = sw.get("mode", sw.get("evaluation_mode", "physics_proxy_projection"))
        sw_emp = sw.get("empirical", sw_mode == "measured")
        sw_lines = [
            f"Array   : Taguchi {sw['array']} ({sw['n_design_runs']} runs vs {sw['full_grid_runs']} full grid = {sw['speedup_vs_grid']}x faster)",
            f"Pruning : {sw['n_feasible']} feasible, {sw['n_pruned']} pruned before run (OOM / Graph Cliff)",
            f"Mode    : {sw_mode} (empirical={sw_emp})",
            f"Params  : {json.dumps(sw['recommended_params'], sort_keys=True)}",
        ]
        if sw["pruned_runs"]:
            for pr in sw["pruned_runs"][:3]:
                sw_lines.append(f"  [PRUNED #{pr['run_id']}] {pr['prune_reason']}")
        panels.append(_box_panel("ROOFLAB AUTOPILOT // STAGE 1.5: PHYSICS-PRUNED TAGUCHI L9 SWEEP", sw_lines, width))

    # Stage 2 Panel
    st2 = summary["stage2_ab_gate"]
    s2_lines: list[str] = []
    if st2["status"] == "SKIPPED_PLAN_ONLY":
        s2_lines.append("Status  : SKIPPED (--plan-only mode; 0 GPU runs executed)")
        s2_lines.append("Run live: add --run-ab --llama-server /path/to/llama-server")
    elif st2["status"] == "SKIPPED_MISSING_LLAMA_BENCH":
        s2_lines.append("Status  : SKIPPED_MISSING_LLAMA_BENCH (sibling llama-bench missing)")
        s2_lines.append(f"Action  : {st2.get('instructions', 'Build llama-bench next to llama-server')}")
    elif st2.get("verdict") == "VOID" or st2.get("void"):
        s2_lines.append("Verdict : VOID | GatePassed=False (HARD SAFETY BREACH)")
        s2_lines.append("Deltas  : suppressed (0 deltas/rankings allowed from a VOID trial)")
        for r in st2.get("failure_reasons") or []:
            s2_lines.append(f"  [VOID] {r}")
    else:
        s2_lines.append(
            f"Verdict : {st2.get('verdict', 'UNKNOWN')} | GatePassed={st2.get('gate_passed')} | Parity={st2.get('parity_status', 'N/A')}"
        )
        for pline in st2.get("pair_lines") or []:
            s2_lines.append(f"  {pline}")
        s = st2.get("stats") or {}
        s2_lines.append(
            f"Summary : delta={s.get('pct_delta', 0.0):+.2f}% 95%CI=[{s.get('ci_low_pct', 0.0):+.2f}%,{s.get('ci_high_pct', 0.0):+.2f}%] "
            f"PeakVRAM={st2.get('peak_vram_mib', 0.0):.0f}M Swap={st2.get('max_swap_delta_kb', 0)}kB"
        )
        if isinstance(st2.get("measured_ceiling"), Mapping) and st2["measured_ceiling"].get("available"):
            mc2 = st2["measured_ceiling"]
            s2_lines.append(
                f"STREAM  : {float(mc2['measured_tps']):.1f}t/s={float(mc2['measured_stream_pct']):.1f}% of "
                f"{float(mc2['stream_100pct_tps']):.1f} [{mc2.get('headroom_status')}]"
            )
    panels.append(_box_panel("ROOFLAB AUTOPILOT // STAGE 2: EMPIRICAL AB/BA GATE", s2_lines, width))

    # Optional Inside-Out 5-Layer Discover Panel (enabled by default)
    disc = summary.get("stage1_discover")
    if isinstance(disc, dict) and disc.get("opportunities"):
        r1 = disc.get("rank1_pick")
        cnt = disc.get("counts") or {}
        d_lines = [
            f"Counts  : GO={cnt.get('GO', 0)} RECHECK={cnt.get('RECHECK_PROMOTED', 0)} PROBE={cnt.get('PROBE_REQUIRED', 0)} NO-GO={cnt.get('NO-GO', 0)}",
        ]
        if isinstance(r1, dict):
            d_lines.append(f"Rank #1 : {r1.get('id')} (+{float(r1.get('est_savings_us', 0.0)):.1f}us) {r1.get('title')}")
        for opp in (disc.get("opportunities") or [])[:5]:
            d_lines.append(
                f"  #{opp.get('rank')} [{opp.get('status')}] {opp.get('id')} (+{float(opp.get('est_savings_us', 0.0)):.1f}us)"
            )
        fb = disc.get("nogo_feedback_loop") or {}
        if fb.get("promoted_ids"):
            d_lines.append(f"Promoted: {', '.join(fb['promoted_ids'])}")
        panels.append(_box_panel("ROOFLAB AUTOPILOT // INSIDE-OUT 5-LAYER DISCOVER", d_lines, width))

    # Stage 3 Final Summary Card
    arts = summary["stage3_artifacts"]
    s3_lines = [
        f"Silicon : {arts['host_silicon_profile']}",
        f"Preset  : {arts['autopilot_preset_ini']}",
        f"Script  : {arts['run_optimized_sh']} (executable 0755)",
        f"Report  : {arts['autopilot_report_md']}",
        f"JSON    : {arts['autopilot_summary_json']}",
    ]
    if arts.get("autopilot_discover_json"):
        s3_lines.append(f"Discover: {arts['autopilot_discover_json']}")
    s3_lines.extend(
        [
            "---",
            f"Next Highest-ROI Lever: {bn['next_highest_roi']}",
        ]
    )
    panels.append(_box_panel("ROOFLAB AUTOPILOT // STAGE 3: ARTIFACTS & NEXT ROI LEVER", s3_lines, width))
    return "\n".join(panels) + "\n"


# ---------------------------------------------------------------------------
# Main Autopilot Entrypoint
# ---------------------------------------------------------------------------


def _format_ab_pair_lines(ab_report: dict[str, Any]) -> list[str]:
    off_vals = list(ab_report.get("off_values") or [])
    on_vals = list(ab_report.get("on_values") or [])
    orders = list(ab_report.get("pair_order") or [])
    peak_v = float(ab_report.get("peak_vram_mib") or 0.0)
    swap_kb = int(ab_report.get("max_swap_delta_kb") or 0)
    par = str(ab_report.get("parity_status") or "N/A")
    stats = ab_report.get("stats") or {}
    verdict = str(stats.get("stat_verdict") or ("STAT_WIN" if ab_report.get("gate_passed") else "REJECT"))
    ci_lo = float(stats.get("ci_low_pct") or 0.0)
    ci_hi = float(stats.get("ci_high_pct") or 0.0)
    out: list[str] = []
    for idx, (v_off, v_on) in enumerate(zip(off_vals, on_vals), start=1):
        ord_s = orders[idx - 1] if idx - 1 < len(orders) else ("OFF/ON" if idx % 2 == 1 else "ON/OFF")
        d_pct = (100.0 * (v_on - v_off) / v_off) if abs(v_off) > 1e-9 else 0.0
        out.append(
            f"Pair {idx} ({ord_s}): OFF={v_off:.2f} ON={v_on:.2f} d={d_pct:+.2f}% "
            f"CI=[{ci_lo:+.1f},{ci_hi:+.1f}]% VRAM={peak_v:.0f}M Swap={swap_kb}kB {par} {verdict}"
        )
    return out


def _geometry_from_hf_spec(
    spec: Any,
    *,
    ctx_override: int | None = None,
    parallel_slots: int = 1,
    draft_kind_override: str = "none",
) -> ModelGeometry:
    """Adapt a model_fit.FitModelSpec from `inspect_remote_hf_model` into ModelGeometry."""
    from .model_fit import _normalize_quant_for_roofline

    q_norm = _normalize_quant_for_roofline(str(spec.quant))
    n_layers = max(1, int(spec.n_layers))
    n_kv = max(1, int(spec.n_kv_layers))
    n_swa = max(0, int(spec.n_swa_layers))
    ctx_sz = int(ctx_override) if ctx_override is not None else int(min(32768, max(2048, int(spec.native_ctx or 32768))))
    draft_kind = "none" if draft_kind_override == "none" else str(draft_kind_override)
    wl = WorkloadSpec(
        model_name=str(spec.model_name),
        architecture=str(spec.architecture or "llama"),
        total_weight_mib=float(spec.total_weight_mib),
        shared_weight_mib=float(spec.shared_weight_mib),
        expert_weight_mib=float(spec.expert_weight_mib),
        token_embd_mib=float(spec.token_embd_mib),
        weight_dtype=q_norm,
        expert_count=int(spec.expert_count),
        experts_active=int(spec.experts_active),
        n_layers=n_layers,
        n_kv_layers=n_kv,
        n_swa_layers=n_swa,
        sliding_window=int(spec.sliding_window),
        kv_elems_per_layer_per_token=max(128, int(spec.kv_elems_per_layer_per_token)),
        d_model=max(256, int(spec.d_model)),
        ctx_size=ctx_sz,
        parallel_slots=max(1, int(parallel_slots)),
        draft_kind=draft_kind,
        routing_correlation_gamma=float(spec.mrc_gamma),
    )
    has_shared = bool(wl.is_sparse_moe and float(spec.shared_weight_mib) > 0.0)
    return ModelGeometry(
        workload=wl,
        has_shared_expert=has_shared,
        shared_expert_mib=round(float(spec.shared_weight_mib) * 0.16, 4) if has_shared else 0.0,
        preset_key=str(spec.source or ""),
    )


def _solve_coupled_for_geometry(
    *,
    silicon_profile: dict[str, Any],
    geom: ModelGeometry,
    vram_budget_mib: float | None = None,
    avoid_graph_cliff: bool = True,
    desktop_vram_mib: float = 0.0,
    graph_vram_floor_mib: float = 144.0,
    horizon_sec: float = 60.0,
    use_instruction_roofline: bool = True,
    apply_tail_wave: bool = True,
) -> dict[str, Any]:
    """Run optimize.py coupled solver against a pre-built ModelGeometry (for hf:// URIs)."""
    raw_silicon = dict(silicon_profile)
    if not raw_silicon.get("derived"):
        raw_silicon["derived"] = fit_silicon_parameters(raw_silicon)
    silicon = SiliconModel.from_silicon_json(raw_silicon)
    vn_prof = profile_from_silicon_json(raw_silicon)
    prim = vn_prof.primary_tier()
    host = vn_prof.host_tier()
    eff_vram_cap = float(vram_budget_mib) if vram_budget_mib is not None else (prim.usable_mib if prim else 0.0)
    raw_total_vram = float((raw_silicon.get("gpu_device") or {}).get("vram_total_mib") or (prim.capacity_mib if prim else 0.0))
    eff_total_vram = max(eff_vram_cap, raw_total_vram) if raw_total_vram > 0.0 else eff_vram_cap
    host_cap = host.usable_mib
    ovh_mib = vn_prof.runtime_overhead_mib

    mrc, mrc_cal, mrc_src, delta_h_w4 = load_mrc_source(None, geom)
    alpha_curve = load_alpha_curve(None, None)
    wl = geom.workload
    placements = (
        ["full_gpu", "hybrid_moe_cache", "hybrid_layer_split", "cpu_only"]
        if wl.is_sparse_moe
        else ["full_gpu", "hybrid_layer_split", "cpu_only"]
    )
    kv_dtypes = ["q8_0", "f16"]
    overlap_modes = ["serial", "intra_gpu_cpu", "shared_expert_parallel"] if geom.has_shared_expert else ["serial", "intra_gpu_cpu"]
    w4_phys_rec = compute_moe_admission_margin(
        silicon,
        max(0.25, geom.expert_mib_each) * 1024.0 * 1024.0,
        async_hide_frac=0.95,
    )
    w4_profiles = [
        {
            "name": "w4_physics_adaptive",
            "guard_enabled": True,
            "admit_margin": float(w4_phys_rec["admit_margin"]),
            "ghost_margin": float(w4_phys_rec["ghost_margin"]),
            "reset_mult": int(w4_phys_rec["reset_mult"]),
        },
        {"name": "w4_balanced", "guard_enabled": True, "admit_margin": 1.0, "ghost_margin": 0.5, "reset_mult": 8},
        {"name": "w4_strict", "guard_enabled": True, "admit_margin": 1.25, "ghost_margin": 0.8, "reset_mult": 8},
        {"name": "w4_off", "guard_enabled": False, "admit_margin": 1.0, "ghost_margin": 0.5, "reset_mult": 8},
    ]
    ub_grid = [8, 4, 16, 32]
    h_grid = (0.2, 0.6, 1.0, 1.5, 2.0, 2.8)
    eval_k_for_static = 2 if (alpha_curve.calibrated and wl.draft_kind != "none") else 0

    best_score = float("inf")
    best_cand: dict[str, Any] | None = None
    candidates_tested = 0
    candidates_feasible = 0

    for pl in placements:
        for kv_dt in kv_dtypes:
            if pl == "hybrid_moe_cache":
                draft_m = (wl.draft_weight_mib + wl.draft_kv_mib) if wl.draft_kind != "none" else 0.0
                replay_sav = min(180.0, wl.n_recurrent_layers * 5.2) if wl.n_recurrent_layers > 0 else 0.0
                eff_ovh = max(128.0, ovh_mib - 0.5 * replay_sav)
                kv_m = wl.estimate_kv_mib(kv_dt)
                t0_kv_m = kv_m if (wl.shared_weight_mib + kv_m + draft_m + eff_ovh <= eff_vram_cap) else (
                    wl.estimate_kv_mib(kv_dt, include_global=False, include_swa=True)
                    if (wl.has_iswa and wl.shared_weight_mib + wl.estimate_kv_mib(kv_dt, include_global=False, include_swa=True) + draft_m + eff_ovh <= eff_vram_cap)
                    else 0.0
                )
                max_cache = max(0.0, min(wl.expert_weight_mib, eff_vram_cap - (wl.shared_weight_mib + t0_kv_m + draft_m + eff_ovh)))
                grid_pts = {round(max_cache * frac, 1) for frac in (0.0, 0.25, 0.5, 0.75, 0.85, 0.92, 0.95)}
                if avoid_graph_cliff and not silicon.is_uma and eff_total_vram > 0.0:
                    b_ver_est = max(1, eval_k_for_static + 1)
                    est_scratch = 8.0 * float(b_ver_est) if b_ver_est >= 2 else 0.0
                    fixed_vram = wl.shared_weight_mib + t0_kv_m + draft_m + eff_ovh
                    raw_cliff_safe = eff_total_vram - max(0.0, float(desktop_vram_mib)) - float(graph_vram_floor_mib) - est_scratch - fixed_vram
                    grid_pts.add(round(max(0.0, min(max_cache, math.floor(raw_cliff_safe / 16.0) * 16.0)), 1))
                cache_grid = sorted(grid_pts)
            else:
                cache_grid = [0.0]

            ovl_list = overlap_modes if pl == "hybrid_moe_cache" else ["serial"]
            w4_list = w4_profiles if pl == "hybrid_moe_cache" else [w4_profiles[0]]
            ub_list = ub_grid if pl == "hybrid_moe_cache" else [8]

            for mc in cache_grid:
                for ovl in ovl_list:
                    for w4p in w4_list:
                        for ub in ub_list:
                            candidates_tested += 1
                            probe_c = evaluate_candidate_theta(
                                silicon=silicon, raw_silicon=raw_silicon, geom=geom,
                                placement=pl, kv_dtype=kv_dt, flash_attn=True,
                                moe_cache_mib=mc, moe_cache_cpu_share=0.98,
                                overlap_mode=ovl, w4_profile=w4p, ubatch=ub,
                                k_draft=eval_k_for_static, h_sem=1.0,
                                alpha_curve=alpha_curve, mrc=mrc, delta_h_w4=delta_h_w4,
                                vram_budget_mib=eff_vram_cap, host_usable_cap_mib=host_cap,
                                runtime_overhead_mib=ovh_mib, horizon_sec=horizon_sec, kld_audit=None,
                                total_vram_mib=eff_total_vram, desktop_vram_mib=desktop_vram_mib,
                                graph_vram_floor_mib=graph_vram_floor_mib, avoid_graph_cliff=avoid_graph_cliff,
                                quant_type=None, use_instruction_roofline=use_instruction_roofline,
                                layer_dims=None, apply_tail_wave=apply_tail_wave,
                            )
                            if not probe_c["feasible"]:
                                continue
                            candidates_feasible += 1
                            tpots = [
                                evaluate_candidate_theta(
                                    silicon=silicon, raw_silicon=raw_silicon, geom=geom,
                                    placement=pl, kv_dtype=kv_dt, flash_attn=True,
                                    moe_cache_mib=mc, moe_cache_cpu_share=0.98,
                                    overlap_mode=ovl, w4_profile=w4p, ubatch=ub,
                                    k_draft=eval_k_for_static, h_sem=hs,
                                    alpha_curve=alpha_curve, mrc=mrc, delta_h_w4=delta_h_w4,
                                    vram_budget_mib=eff_vram_cap, host_usable_cap_mib=host_cap,
                                    runtime_overhead_mib=ovh_mib, horizon_sec=horizon_sec, kld_audit=None,
                                    total_vram_mib=eff_total_vram, desktop_vram_mib=desktop_vram_mib,
                                    graph_vram_floor_mib=graph_vram_floor_mib, avoid_graph_cliff=avoid_graph_cliff,
                                    quant_type=None, use_instruction_roofline=use_instruction_roofline,
                                    layer_dims=None, apply_tail_wave=apply_tail_wave,
                                )["tpot_ms"]
                                for hs in h_grid
                            ]
                            score = sum(tpots) / float(len(tpots))
                            if score < best_score - 1e-6 or (
                                abs(score - best_score) <= 1e-6
                                and best_cand is not None
                                and ovl == "serial"
                                and best_cand["overlap_mode"] != "serial"
                            ):
                                best_score = score
                                best_cand = probe_c

    if best_cand is None:
        raise ValueError("No feasible configuration satisfies VRAM, host RAM, KLD, and thermal constraints")

    k_table = build_online_k_table(
        best_static=best_cand, silicon=silicon, raw_silicon=raw_silicon, geom=geom,
        alpha_curve=alpha_curve, mrc=mrc, delta_h_w4=delta_h_w4,
        vram_budget_mib=eff_vram_cap, host_usable_cap_mib=host_cap,
        runtime_overhead_mib=ovh_mib, horizon_sec=horizon_sec, kld_audit=None,
        total_vram_mib=eff_total_vram, desktop_vram_mib=desktop_vram_mib,
        graph_vram_floor_mib=graph_vram_floor_mib, avoid_graph_cliff=avoid_graph_cliff,
        quant_type=None, use_instruction_roofline=use_instruction_roofline,
        layer_dims=None, apply_tail_wave=apply_tail_wave,
    )
    w4p = best_cand["w4_profile"]
    env_vars = {
        "ORION_DISABLE_MOE_INTRA_OVERLAP": "1" if best_cand["overlap_mode"] == "serial" else "0",
        "ORION_DISABLE_W4_MOE_ADMISSION_GUARD": "0" if w4p["guard_enabled"] else "1",
        "ORION_W4_ADMIT_MARGIN": f"{float(w4p['admit_margin']):.2f}",
        "ORION_W4_GHOST_MARGIN": f"{float(w4p['ghost_margin']):.2f}",
        "ORION_W4_RESET_MULT": str(int(w4p["reset_mult"])),
    }
    return {
        "schema_version": OPTIMIZE_SCHEMA_VERSION,
        "silicon_summary": {
            "profile_id": silicon.profile_id,
            "bw_gpu_gbps": round(silicon.bw_gpu_gbps, 2),
            "bw_cpu_gbps": round(silicon.bw_cpu_gbps, 2),
            "k_cpu_dma": round(silicon.k_cpu_dma, 3),
            "vram_budget_mib": round(eff_vram_cap, 1),
            "is_uma": silicon.is_uma,
        },
        "model_summary": {
            "model_name": wl.model_name,
            "architecture": wl.architecture,
            "expert_count": wl.expert_count,
            "experts_active": wl.experts_active,
            "n_layers": wl.n_layers,
            "has_shared_expert": geom.has_shared_expert,
            "shared_expert_mib": geom.shared_expert_mib,
            "router_f32_required": geom.router_f32_required,
            "draft_kind": wl.draft_kind,
            "mrc_calibrated": mrc_cal,
            "mrc_source": mrc_src,
        },
        "search_stats": {
            "candidates_tested": candidates_tested,
            "candidates_feasible": candidates_feasible,
            "expected_tpot_ms": round(best_score, 3),
        },
        "stage1_static_config": {
            "placement": best_cand["placement"],
            "kv_dtype": best_cand["kv_dtype"],
            "flash_attn": best_cand["flash_attn"],
            "kv_location": best_cand["kv_location"],
            "moe_cache_mib": best_cand["moe_cache_mib"],
            "moe_cache_cpu_share": best_cand["moe_cache_cpu_share"],
            "ubatch": best_cand["ubatch"],
            "overlap_mode": best_cand["overlap_mode"],
            "thm1_overlap": best_cand["thm1"],
            "r_min_eff": best_cand["r_min_eff"],
            "w4_margins": {
                "guard_enabled": bool(w4p["guard_enabled"]),
                "admit_margin": float(w4p["admit_margin"]),
                "ghost_margin": float(w4p["ghost_margin"]),
                "reset_mult": int(w4p["reset_mult"]),
            },
            "w4_physics_recommendation": w4_phys_rec,
            "eta_gpu_mem": best_cand["eta_gpu_mem"],
            "eta_source": best_cand["eta_source"],
            "quant_type": best_cand["quant_type"],
            "wave_eff_lt": best_cand["wave_eff_lt"],
            "tail_wave_applied": best_cand["tail_wave_applied"],
            "env_vars": env_vars,
            "constraint_proof": best_cand["constraint_proof"],
        },
        "stage2_online_policy": {
            "alpha_calibrated": alpha_curve.calibrated,
            "alpha_mode": alpha_curve.mode,
            "hysteresis_margin_pct": 2.0,
            "min_dwell_steps": 2,
            "table": k_table,
        },
    }


def _safe_tel_num(val: Any) -> tuple[float | None, bool]:
    """Return (float_val_or_None, is_invalid_telemetry)."""
    if val is None:
        return (None, False)
    if isinstance(val, bool):
        return (None, True)
    try:
        f = float(val)
    except (TypeError, ValueError):
        return (None, True)
    if not math.isfinite(f) or f < 0.0:
        return (f, True)
    return (f, False)


def run_autopilot(
    *,
    model_path: str | Path | None = None,
    hf_uri: str | None = None,
    workload_preset: str | None = None,
    drafter_path: str | Path | None = None,
    llama_server_bin: str | None = None,
    orion_fork: bool = False,
    profile: str = "auto",
    silicon_json_path: str | Path | None = None,
    ctx_override: int | None = None,
    parallel_slots: int = 1,
    vram_cap_mib: float | None = None,
    gtt_cap_mib: float | None = None,
    allow_swap: bool = False,
    plan_only: bool = True,
    run_ab: bool = False,
    pairs: int = 3,
    sweep: bool = False,
    out_dir: str | Path = ".",
    json_mode: bool = False,
    quiet: bool = False,
    stream: TextIO | None = None,
    host_info: dict[str, Any] | None = None,
    drm_root: str | Path | None = None,
    ttm_root: str | Path | None = None,
    ab_runner: Callable[..., dict[str, Any]] | None = None,
    sweep_runner: Callable[[dict[str, Any]], float] | None = None,
    cmd_runner: Callable[..., Any] | None = None,
    which_fn: Callable[[str], str | None] | None = None,
    hf_inspect_fn: Callable[[str], Any] | None = None,
    system_name: str | None = None,
    enable_discover: bool = True,
    layer_probe_path: str | Path | None = None,
    layer_probe_data: Mapping[str, Any] | None = None,
    atlas_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run the 4-stage cross-hardware rooflab Autopilot pipeline and write ready-to-run artifacts."""
    out_path = Path(out_dir)
    if out_path.is_symlink():
        raise OSError(f"Refusing symlink output directory: {out_path}")
    out_path.mkdir(parents=True, exist_ok=True)
    effective_run_ab = bool(run_ab) and not bool(plan_only and not run_ab)
    if run_ab:
        effective_run_ab = True

    # --- STAGE 0: Multi-Vendor Host Discovery & OS Health ---
    det = detect_host_silicon(
        profile_override=None if str(profile).lower() == "auto" else profile,
        silicon_json_path=silicon_json_path,
        host_info=host_info,
        drm_root=drm_root,
        ttm_root=ttm_root,
        cmd_runner=cmd_runner,
        which_fn=which_fn,
        system_name=system_name,
    )
    sil_profile = _sanitize_for_json(det["silicon_profile"])
    sil_model: SiliconModel = det["silicon_model"]
    hw_prof = det["hardware_profile"]
    topology_class = str(det["topology_class"])
    gpu_arch = str(det["gpu_arch"])
    mem_summary = dict(det["memory_summary"])
    backend_recs = det["backend_recommendations"]

    sil_model, sil_profile, reanchor_meta, explicit_atlas_lp = _reanchor_silicon_from_layer_probe(
        sil_model=sil_model,
        sil_profile=sil_profile,
        gpu_name=str(hw_prof.gpu_name or det["profile_name"]),
        gpu_arch=gpu_arch,
        profile_name=str(det["profile_name"]),
        topology_class=topology_class,
        layer_probe_path=layer_probe_path,
        layer_probe_data=layer_probe_data,
        atlas_path=atlas_path,
        has_explicit_silicon_json=(silicon_json_path is not None),
    )
    sil_profile = _sanitize_for_json(sil_profile)
    val_errs = validate_silicon_profile(sil_profile)
    if val_errs:
        raise ValueError("Synthesized host_silicon_profile.json failed validation: " + "; ".join(val_errs))

    sil_json_file = out_path / "host_silicon_profile.json"
    _atomic_write_text(sil_json_file, json.dumps(sil_profile, indent=2, allow_nan=False) + "\n", mode=0o644)

    eff_usable_gpu_mib = float(mem_summary["usable_gpu_mib"])
    if vram_cap_mib is not None:
        req_cap = max(0.0, float(vram_cap_mib))
        eff_usable_gpu_mib = min(eff_usable_gpu_mib, req_cap) if eff_usable_gpu_mib > 0.0 else req_cap
        mem_summary["vram_cap_override_mib"] = round(req_cap, 1)
    vram_budget_arg = eff_usable_gpu_mib if vram_cap_mib is not None else None

    # --- STAGE 1: Model (+ Optional Drafter) Geometry & Top-K Pareto Solver ---
    drafter_summary: dict[str, Any] | None = None
    drafter_exec_arg: str | None = None
    drafter_display_label: str | None = None
    drafter_weight_mib = 0.0
    draft_kind_arg = "none"
    if drafter_path is not None:
        df = Path(drafter_path)
        if not df.is_file():
            raise FileNotFoundError(f"Drafter GGUF not found: {drafter_path}")
        drafter_exec_arg = str(df.resolve())
        drafter_display_label = df.name
        draft_kind_arg = "draft-dflash2"
        dgeom = read_gguf_model_geometry(df)
        drafter_weight_mib = round(float(dgeom.workload.total_weight_mib), 2)
        drafter_summary = {
            "name": dgeom.workload.model_name,
            "display_label": drafter_display_label,
            "path": drafter_exec_arg,
            "arch": dgeom.workload.architecture,
            "total_weight_mib": drafter_weight_mib,
            "weight_dtype": dgeom.workload.weight_dtype,
            "n_layers": int(dgeom.workload.n_layers),
        }

    raw_mp = str(model_path).strip() if model_path is not None else ""
    eff_hf = str(hf_uri).strip() if hf_uri is not None else ""
    local_model_arg: Path | str | None = model_path
    if raw_mp.startswith("hf://"):
        if eff_hf and eff_hf != raw_mp:
            raise ValueError("Pass either hf:// --model or --hf, not conflicting URIs")
        eff_hf = raw_mp
        local_model_arg = None
    elif local_model_arg is not None and eff_hf:
        raise ValueError("Specify either local --model path or --hf URI, not both")

    model_file: Path | None = None
    model_source = "preset"
    if local_model_arg is not None:
        model_file = Path(local_model_arg)
        if not model_file.is_file():
            raise FileNotFoundError(f"Model GGUF not found: {local_model_arg}")
        model_file = model_file.resolve()
        geom = read_gguf_model_geometry(model_file, ctx_override=ctx_override, parallel_slots=parallel_slots)
        model_exec_arg = str(model_file)
        model_display_label = model_file.name
        model_source = "local_gguf"
    elif eff_hf:
        from .model_fit import inspect_remote_hf_model

        inspector = hf_inspect_fn or inspect_remote_hf_model
        hf_spec = inspector(eff_hf)
        geom = _geometry_from_hf_spec(
            hf_spec,
            ctx_override=ctx_override,
            parallel_slots=parallel_slots,
            draft_kind_override=draft_kind_arg,
        )
        model_exec_arg = eff_hf
        model_display_label = str(hf_spec.model_name)
        model_source = "hf_remote"
    else:
        preset_key = workload_preset or "qwen36-35b-a3b"
        geom = geometry_from_preset(
            preset_key,
            ctx_override=ctx_override,
            parallel_slots=parallel_slots,
            draft_kind_override=draft_kind_arg,
        )
        model_exec_arg = f"{preset_key}.gguf"
        model_display_label = f"{preset_key}.gguf"
        model_source = "preset"

    base_ctx = int(ctx_override or geom.workload.ctx_size)
    long_ctx_target = max(base_ctx * 2, 32768) if eff_usable_gpu_mib >= 16000 else max(base_ctx * 2, 16384)
    multi_slot_target = max(2, int(parallel_slots))

    tier_specs = [
        ("speed", base_ctx, 1),
        ("long_ctx", long_ctx_target, 1),
        ("multi_slot", base_ctx, multi_slot_target),
    ]

    pareto_candidates: list[dict[str, Any]] = []
    primary_opt: dict[str, Any] | None = None
    for tier_name, t_ctx, t_slots in tier_specs:
        eff_ctx, eff_slots = t_ctx, t_slots
        try:
            if model_source == "hf_remote":
                tier_wl = replace(geom.workload, ctx_size=eff_ctx, parallel_slots=eff_slots)
                tier_geom = replace(geom, workload=tier_wl)
                opt_r = _solve_coupled_for_geometry(
                    silicon_profile=sil_profile,
                    geom=tier_geom,
                    vram_budget_mib=vram_budget_arg,
                    avoid_graph_cliff=not sil_model.is_uma,
                )
            else:
                opt_r = solve_coupled_optimum(
                    silicon_path=sil_profile,
                    model_path=model_file if model_source == "local_gguf" else None,
                    workload_preset=None if model_source == "local_gguf" else (workload_preset or "qwen36-35b-a3b"),
                    vram_budget_mib=vram_budget_arg,
                    ctx_override=t_ctx,
                    parallel_slots=t_slots,
                    draft_kind=draft_kind_arg,
                    use_instruction_roofline=True,
                    apply_tail_wave=True,
                    avoid_graph_cliff=not sil_model.is_uma,
                )
        except ValueError as exc:
            if tier_name == "speed":
                raise
            pareto_candidates.append(
                {
                    "tier": tier_name,
                    "feasible": False,
                    "status": "infeasible",
                    "placement": "infeasible",
                    "infeasible_reason": str(exc),
                    "ctx_size": int(eff_ctx),
                    "parallel_slots": int(eff_slots),
                    "kv_dtype": "n/a",
                    "ubatch": 0,
                    "threads": 0,
                    "moe_cache_mib": 0,
                    "load_mode": "n/a",
                    "spec_draft_n_max": 0,
                    "vram_mib": 0.0,
                    "host_ram_mib": 0.0,
                    "tpot_ms": 0.0,
                    "predicted_tok_s": 0.0,
                    "flags": [],
                    "env_vars": {},
                }
            )
            continue

        if tier_name == "long_ctx" and eff_ctx <= base_ctx:
            pareto_candidates.append(
                {
                    "tier": tier_name,
                    "feasible": False,
                    "status": "infeasible",
                    "placement": "infeasible",
                    "infeasible_reason": f"long_ctx target ({eff_ctx}) does not exceed speed ctx ({base_ctx})",
                    "ctx_size": int(eff_ctx),
                    "parallel_slots": int(eff_slots),
                    "kv_dtype": "n/a",
                    "ubatch": 0,
                    "threads": 0,
                    "moe_cache_mib": 0,
                    "load_mode": "n/a",
                    "spec_draft_n_max": 0,
                    "vram_mib": 0.0,
                    "host_ram_mib": 0.0,
                    "tpot_ms": 0.0,
                    "predicted_tok_s": 0.0,
                    "flags": [],
                    "env_vars": {},
                }
            )
            continue

        if tier_name == "speed":
            primary_opt = opt_r
        bc = opt_r["stage1_static_config"]
        cp = bc["constraint_proof"]
        exp_tpot = max(0.1, float(opt_r["search_stats"]["expected_tpot_ms"]))
        t_flags, t_env, _, t_knobs = _build_candidate_flags_and_why(
            opt_report=opt_r,
            geom=geom,
            ctx_size=eff_ctx,
            slots=eff_slots,
            topology_class=topology_class,
            gpu_arch=gpu_arch,
            phys_cores=hw_prof.cpu_cores,
            usable_gpu_mib=eff_usable_gpu_mib,
            model_arg=model_exec_arg,
            drafter_arg=drafter_exec_arg,
            backend_recs=backend_recs,
            drafter_weight_mib=drafter_weight_mib,
            orion_fork=orion_fork,
        )
        pareto_candidates.append(
            {
                "tier": tier_name,
                "feasible": True,
                "status": "feasible",
                "placement": str(bc["placement"]),
                "ctx_size": int(eff_ctx),
                "parallel_slots": int(eff_slots),
                "kv_dtype": str(bc["kv_dtype"]),
                "ubatch": int(t_knobs["ubatch"]),
                "threads": int(t_knobs["threads"]),
                "moe_cache_mib": int(t_knobs["moe_cache_mib"]),
                "load_mode": str(t_knobs["load_mode"]),
                "spec_draft_n_max": int(t_knobs["spec_draft_n_max"]),
                "vram_mib": round(float(cp["peak_vram_mib"]), 1),
                "host_ram_mib": round(float(cp.get("peak_host_ram_mib", 0.0)), 1),
                "tpot_ms": round(exp_tpot, 2),
                "predicted_tok_s": round(1000.0 / exp_tpot, 2),
                "flags": t_flags,
                "env_vars": t_env,
            }
        )

    assert primary_opt is not None
    opt_flags, opt_env, flag_rationales, opt_knobs = _build_candidate_flags_and_why(
        opt_report=primary_opt,
        geom=geom,
        ctx_size=base_ctx,
        slots=int(parallel_slots),
        topology_class=topology_class,
        gpu_arch=gpu_arch,
        phys_cores=hw_prof.cpu_cores,
        usable_gpu_mib=eff_usable_gpu_mib,
        model_arg=model_exec_arg,
        drafter_arg=drafter_exec_arg,
        backend_recs=backend_recs,
        drafter_weight_mib=drafter_weight_mib,
        orion_fork=orion_fork,
    )
    bottleneck = _compute_bottleneck_breakdown(
        primary_opt,
        geom,
        sil_model,
        topology_class,
        opt_knobs=opt_knobs,
        reanchor_meta=reanchor_meta,
    )

    # --- Optional STAGE 1.5: Physics-Pruned Taguchi L9 Sweep (`--sweep`) ---
    sweep_result: dict[str, Any] | None = None
    if sweep:
        sweep_result = build_physics_pruned_l9_sweep(
            silicon=sil_model,
            topology_class=topology_class,
            opt_report=primary_opt,
            geom=geom,
            base_knobs=opt_knobs,
            usable_gpu_mib=eff_usable_gpu_mib,
            total_vram_mib=float(mem_summary["vram_total_mib"]),
            sweep_runner=sweep_runner,
        )
        _apply_sweep_recommendations(
            opt_knobs=opt_knobs,
            opt_flags=opt_flags,
            opt_env=opt_env,
            flag_rationales=flag_rationales,
            sweep_result=sweep_result,
            has_drafter=bool(drafter_exec_arg) or str(geom.workload.draft_kind) != "none",
            orion_fork=orion_fork,
        )

    # --- STAGE 2: Optional Empirical AB/BA Gate (`--run-ab` via sibling `llama-bench`) ---
    eff_gtt_cap = (
        float(gtt_cap_mib)
        if gtt_cap_mib is not None
        else (float(mem_summary["gtt_total_mib"]) if mem_summary.get("gtt_total_mib") is not None else None)
    )
    eff_vram_safety_cap: float | None = (
        float(vram_cap_mib)
        if vram_cap_mib is not None
        else (eff_usable_gpu_mib if (topology_class != "cpu_only" and eff_usable_gpu_mib > 0.0) else None)
    )

    emp_on_tps: float | None = None
    emp_off_tps: float | None = None
    if effective_run_ab:
        bench_bin = resolve_llama_bench_bin(llama_server_bin, which_fn=which_fn)
        if ab_runner is None and bench_bin is None:
            missing_msg = (
                f"llama-bench not found next to {llama_server_bin or 'llama-server'} or on PATH. "
                "Build sibling llama-bench (e.g. `cmake --build build --target llama-bench`) "
                "or run with `--plan-only`."
            )
            stage2_ab: dict[str, Any] = {
                "status": "SKIPPED_MISSING_LLAMA_BENCH",
                "pairs": 0,
                "gate_passed": False,
                "verdict": "MISSING_LLAMA_BENCH",
                "void": False,
                "parity_status": "NOT_RUN",
                "peak_vram_mib": 0.0,
                "peak_gtt_mib": 0.0,
                "max_swap_delta_kb": 0,
                "pair_lines": [],
                "stats": None,
                "failure_reasons": [missing_msg],
                "instructions": missing_msg,
            }
        else:
            eff_bench = bench_bin or "llama-bench"
            baseline_cmd = [
                eff_bench,
                "-m",
                str(model_exec_arg),
                "-o",
                "json",
                "-r",
                "1",
                "-p",
                "0",
                "-n",
                "128",
            ]
            optimized_cmd = [eff_bench] + build_llama_bench_flags(model_exec_arg, opt_knobs, opt_flags)
            vram_cap = float(eff_vram_safety_cap) if eff_vram_safety_cap is not None else 4096.0
            gate_kwargs: dict[str, Any] = {
                "label": f"autopilot-{det['profile_name']}",
                "cmd_off": baseline_cmd,
                "cmd_on": optimized_cmd,
                "pairs": int(pairs),
                "vram_cap_mib": vram_cap,
                "allow_no_vram": (topology_class in ("cpu_only", "uma_apple_metal", "uma_amd_apu")),
                "cooldown": False,
            }
            watch_summary: dict[str, Any] | None = None
            if ab_runner is None:
                from .test_runner import run_oneshot_gate

                gate_kwargs["metric_regex"] = r'"avg_ts"\s*:\s*([0-9]+(?:\.[0-9]+)?)'
                with MemoryWatch(
                    poll_interval_ms=50,
                    drm_root=drm_root or "/sys/class/drm",
                    enable_nvml=(topology_class != "cpu_only"),
                ) as mw:
                    ab_raw = run_oneshot_gate(**gate_kwargs)
                watch_summary = mw.summary()
            else:
                ab_raw = ab_runner(**gate_kwargs)
                if isinstance(ab_raw.get("memory_watch"), dict):
                    watch_summary = ab_raw["memory_watch"]

            raw_vram = ab_raw.get("peak_vram_mib")
            vram_val, vram_bad = _safe_tel_num(raw_vram)
            peak_vram_obs = float(vram_val) if (vram_val is not None and not vram_bad) else 0.0
            if watch_summary and watch_summary.get("vram_telemetry_seen"):
                wv, wv_bad = _safe_tel_num(watch_summary.get("peak_vram_mib"))
                if wv_bad:
                    vram_bad = True
                    raw_vram = watch_summary.get("peak_vram_mib")
                elif wv is not None:
                    peak_vram_obs = max(peak_vram_obs, wv)

            raw_gtt = ab_raw.get("peak_gtt_mib")
            gtt_val, gtt_bad = _safe_tel_num(raw_gtt)
            peak_gtt_obs: float | None = float(gtt_val) if (gtt_val is not None and not gtt_bad) else None
            if watch_summary and watch_summary.get("gtt_telemetry_seen"):
                wg, wg_bad = _safe_tel_num(watch_summary.get("peak_gtt_mib"))
                if wg_bad:
                    gtt_bad = True
                    raw_gtt = watch_summary.get("peak_gtt_mib")
                elif wg is not None:
                    peak_gtt_obs = max(peak_gtt_obs, wg) if peak_gtt_obs is not None else wg

            raw_swap = ab_raw.get("max_swap_delta_kb")
            swap_val, swap_bad = _safe_tel_num(raw_swap)
            wswap_raw = watch_summary.get("peak_vm_swap_kb") if watch_summary else None
            wswap_val, wswap_bad = _safe_tel_num(wswap_raw)
            if wswap_bad:
                swap_bad = True
                raw_swap = wswap_raw

            watch_errors = list((watch_summary or {}).get("telemetry_errors") or [])
            watch_invalid = bool((watch_summary or {}).get("invalid_telemetry_seen", False))

            swap_obs = max(
                int(round(swap_val)) if (swap_val is not None and not swap_bad) else 0,
                int(round(wswap_val)) if (wswap_val is not None and not wswap_bad) else 0,
            )

            safety = evaluate_safety_void(
                peak_vram_mib=raw_vram if vram_bad else (
                    peak_vram_obs if (raw_vram is not None or (watch_summary and watch_summary.get("vram_telemetry_seen"))) else None
                ),
                vram_cap_mib=eff_vram_safety_cap,
                peak_gtt_mib=raw_gtt if gtt_bad else peak_gtt_obs,
                gtt_cap_mib=eff_gtt_cap,
                vm_swap_kb=raw_swap if swap_bad else swap_obs,
                allow_swap=bool(allow_swap),
            )
            if watch_invalid and not safety["void"]:
                safety = {
                    "void": True,
                    "verdict": "VOID",
                    "reasons": ["INVALID_WATCH_TELEMETRY: corrupted telemetry sample observed"],
                }

            failure_reasons = list(ab_raw.get("failure_reasons") or [])
            if safety["void"]:
                for r in safety["reasons"]:
                    if r not in failure_reasons:
                        failure_reasons.append(r)
                stage2_ab = {
                    "status": "EXECUTED",
                    "pairs": int(ab_raw.get("pairs_executed", pairs)),
                    "gate_passed": False,
                    "verdict": "VOID",
                    "void": True,
                    "safety_void": safety,
                    "parity_status": "VOID",
                    "peak_vram_mib": round(peak_vram_obs, 1),
                    "peak_gtt_mib": round(peak_gtt_obs, 1) if peak_gtt_obs is not None else None,
                    "max_swap_delta_kb": int(swap_obs),
                    "off_values": [],
                    "on_values": [],
                    "pair_order": list(ab_raw.get("pair_order") or []),
                    "pair_lines": [],
                    "stats": None,
                    "memory_watch": watch_summary,
                    "telemetry_errors": watch_errors,
                    "failure_reasons": failure_reasons,
                }
            else:
                ab_stats = ab_raw.get("stats") or {}
                emp_on_vals = [
                    float(x)
                    for x in (ab_raw.get("on_values") or [])
                    if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x)) and float(x) > 0.0
                ]
                emp_off_vals = [
                    float(x)
                    for x in (ab_raw.get("off_values") or [])
                    if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x)) and float(x) > 0.0
                ]
                emp_on_tps = (sum(emp_on_vals) / len(emp_on_vals)) if emp_on_vals else None
                emp_off_tps = (sum(emp_off_vals) / len(emp_off_vals)) if emp_off_vals else None
                st2_mc: dict[str, Any] | None = None
                if emp_on_tps is not None:
                    bn_mc = bottleneck.get("measured_ceiling") or {}
                    st2_bw = bn_mc.get("stream_bw_gbps") or sil_model.bw_gpu_gbps
                    st2_mib = bn_mc.get("active_weight_mib") or bottleneck.get("active_weight_mib")
                    st2_mc = compute_measured_ceiling_target(
                        vram_stream_gbps=st2_bw,
                        active_weight_mib=st2_mib,
                        measured_tps=emp_on_tps,
                        measured_source="stage2_ab_on_mean",
                        stream_source=str(bn_mc.get("stream_source") or reanchor_meta.get("stream_source") or "silicon_profile"),
                        prior_bw_gbps=reanchor_meta.get("prior_bw_gpu_gbps") if reanchor_meta.get("reanchored") else None,
                        is_speculative=bool(str(geom.workload.draft_kind) != "none"),
                    )
                    if emp_off_tps is not None:
                        off_mc = compute_measured_ceiling_target(
                            vram_stream_gbps=st2_bw,
                            active_weight_mib=st2_mib,
                            measured_tps=emp_off_tps,
                            measured_source="stage2_ab_off_mean",
                            stream_source=str(bn_mc.get("stream_source") or reanchor_meta.get("stream_source") or "silicon_profile"),
                        )
                        st2_mc["off_measured_tps"] = off_mc.get("measured_tps")
                        st2_mc["off_measured_stream_pct"] = off_mc.get("measured_stream_pct")
                        st2_mc["off_gap_to_95pct_us"] = off_mc.get("gap_to_95pct_us")
                        st2_mc["off_headroom_status"] = off_mc.get("headroom_status")
                stage2_ab = {
                    "status": "EXECUTED",
                    "pairs": int(ab_raw.get("pairs_executed", pairs)),
                    "gate_passed": bool(ab_raw.get("gate_passed", False)),
                    "verdict": str(ab_stats.get("stat_verdict") or ("STAT_WIN" if ab_raw.get("gate_passed") else "REJECT")),
                    "void": False,
                    "safety_void": safety,
                    "parity_status": str(ab_raw.get("parity_status", "N/A")),
                    "peak_vram_mib": round(peak_vram_obs, 1),
                    "peak_gtt_mib": round(peak_gtt_obs, 1) if peak_gtt_obs is not None else None,
                    "max_swap_delta_kb": int(swap_obs),
                    "off_values": list(ab_raw.get("off_values") or []),
                    "on_values": list(ab_raw.get("on_values") or []),
                    "pair_order": list(ab_raw.get("pair_order") or []),
                    "pair_lines": _format_ab_pair_lines(ab_raw),
                    "stats": ab_stats,
                    "measured_ceiling": st2_mc,
                    "memory_watch": watch_summary,
                    "telemetry_errors": watch_errors,
                    "failure_reasons": failure_reasons,
                }
    else:
        stage2_ab = {
            "status": "SKIPPED_PLAN_ONLY",
            "pairs": 0,
            "gate_passed": None,
            "verdict": "PLAN_ONLY",
            "void": False,
            "parity_status": "NOT_RUN",
            "peak_vram_mib": 0.0,
            "max_swap_delta_kb": 0,
            "pair_lines": [],
            "stats": None,
            "failure_reasons": [],
        }

    # --- STAGE 3: Inside-Out 5-Layer Discovery + Post-Wave NO-GO Feedback + Artifacts ---
    discover_report: dict[str, Any] | None = None
    discover_file = out_path / "autopilot_discover.json"
    if enable_discover:
        from .discover import run_discover, write_discover_json

        wl_d = geom.workload
        speed_cand = pareto_candidates[0] if pareto_candidates else {}
        speed_tg = float(speed_cand.get("predicted_tok_s") or 0.0)
        speed_us = (1_000_000.0 / speed_tg) if speed_tg > 0.0 else 5000.0
        ab_stats = (stage2_ab or {}).get("stats") or {}
        ab_delta = float(ab_stats.get("pct_delta") or 0.0) if (stage2_ab or {}).get("status") == "EXECUTED" else 0.0
        post_ab_us = (speed_us / (1.0 + ab_delta / 100.0)) if (ab_delta > -95.0 and ab_delta != 0.0) else speed_us
        synth_fit = {
            "hardware": {
                "name": hw_prof.gpu_name or det["profile_name"],
                "topology": topology_class,
                "profile_id": det["profile_name"],
                "is_uma": bool(mem_summary.get("is_uma")),
                "bw_gpu_gbps": round(float(sil_model.bw_gpu_gbps), 2),
                "beta_d2h_gbps": round(float(sil_model.beta_d2h_gbps), 2),
            },
            "results": [
                {
                    "model_name": wl_d.model_name,
                    "quant": wl_d.weight_dtype,
                    "architecture": wl_d.architecture,
                    "total_weight_mib": round(float(wl_d.total_weight_mib), 2),
                    "active_weight_mib": round(float(wl_d.shared_weight_mib + (wl_d.expert_weight_mib * (float(wl_d.experts_active) / float(max(1, wl_d.expert_count))) if wl_d.is_sparse_moe else 0.0)), 2),
                    "expert_count": int(wl_d.expert_count),
                    "experts_active": int(wl_d.experts_active),
                    "n_layers": int(wl_d.n_layers),
                    "is_sparse_moe": bool(wl_d.is_sparse_moe),
                    "pred_tg_tps": round(speed_tg, 2),
                    "measured_tg_tps": round(emp_on_tps, 2) if emp_on_tps is not None else None,
                    "silicon_ceiling_tg_tps": bottleneck.get("stream_100pct_tps"),
                    "placement_mode": str(speed_cand.get("placement") or "full_gpu").upper(),
                }
            ],
        }
        warn_txt = " ".join(str(w).lower() for w in (det.get("os_warnings") or ()))
        synth_doc = {
            "overall_status": "WARN" if det.get("os_warnings") else "PASS",
            "devices": {
                "nvidia_gpus": (
                    [{"name": hw_prof.gpu_name, "pstate": 2 if "p2" in warn_txt else 0}]
                    if topology_class == "discrete_cuda"
                    else []
                )
            },
            "checks": [],
        }
        resolved_b = [f"flag:{f}" for f in opt_flags if f in ("-fa", "--no-mmap")]
        non_cuda_atlas = (
            None
            if topology_class == "discrete_cuda"
            else {
                "summary": {},
                "gpu": {"devices": {}, "name": hw_prof.gpu_name, "arch": gpu_arch},
                "plugin_slots": {},
            }
        )
        eff_disc_atlas = explicit_atlas_lp if explicit_atlas_lp is not None else non_cuda_atlas
        eff_disc_stream = float(reanchor_meta["live_stream_gbps"]) if (reanchor_meta.get("reanchored") and topology_class != "cpu_only") else None
        discover_report = run_discover(
            atlas_data=eff_disc_atlas,
            fit_data=synth_fit,
            doctor_data=synth_doc,
            arch=gpu_arch if topology_class == "discrete_cuda" else gpu_arch,
            baseline_us=(1_000_000.0 / emp_on_tps) if emp_on_tps is not None else post_ab_us,
            measured_tps=emp_on_tps if emp_on_tps is not None else (speed_tg if speed_tg > 0.0 else None),
            stream_gbps=eff_disc_stream,
            is_speculative=bool(str(geom.workload.draft_kind) != "none"),
            prev_t_tok_us=speed_us if ab_delta >= 15.0 else None,
            resolved_blockers=resolved_b,
            run_recheck=True,
        )
        write_discover_json(discover_report, discover_file)

    preset_file = out_path / "autopilot_preset.ini"
    script_file = out_path / "run_optimized.sh"
    report_file = out_path / "autopilot_report.md"
    summary_file = out_path / "autopilot_summary.json"

    preset_text = _build_preset_ini(
        model_name=str(geom.workload.model_name),
        model_arg=model_exec_arg,
        drafter_arg=drafter_exec_arg,
        knobs=opt_knobs,
        flags=opt_flags,
        env_vars=opt_env,
        profile_name=str(det["profile_name"]),
        topology_class=topology_class,
        orion_fork=orion_fork,
    )
    _atomic_write_text(preset_file, preset_text, mode=0o644)

    script_text = _build_run_script(
        llama_server_bin=llama_server_bin or "llama-server",
        flags=opt_flags,
        env_vars=opt_env,
        profile_name=str(det["profile_name"]),
        topology_class=topology_class,
    )
    _atomic_write_text(script_file, script_text, mode=0o755)

    stage3_arts: dict[str, Any] = {
        "host_silicon_profile": sil_json_file.name,
        "autopilot_preset_ini": preset_file.name,
        "run_optimized_sh": script_file.name,
        "autopilot_report_md": report_file.name,
        "autopilot_summary_json": summary_file.name,
    }
    if enable_discover and discover_report is not None:
        stage3_arts["autopilot_discover_json"] = discover_file.name

    raw_summary: dict[str, Any] = {
        "schema_version": AUTOPILOT_SCHEMA_VERSION,
        "mode": "run_ab" if effective_run_ab else "plan_only",
        "orion_fork": bool(orion_fork),
        "stage0_hardware": {
            "profile_name": det["profile_name"],
            "topology_class": topology_class,
            "gpu_arch": gpu_arch,
            "gpu_name": hw_prof.gpu_name,
            "cpu_model": hw_prof.cpu_model,
            "cpu_cores": hw_prof.cpu_cores,
            "memory_summary": mem_summary,
            "backend_recommendations": backend_recs,
            "os_warnings": list(det["os_warnings"]),
        },
        "stage1_plan": {
            "model_summary": {
                "name": geom.workload.model_name,
                "display_label": model_display_label,
                "path": model_exec_arg,
                "source": model_source,
                "arch": geom.workload.architecture,
                "total_weight_mib": round(float(geom.workload.total_weight_mib), 2),
                "shared_weight_mib": round(float(geom.workload.shared_weight_mib), 2),
                "expert_weight_mib": round(float(geom.workload.expert_weight_mib), 2),
                "drafter_weight_mib": drafter_weight_mib,
                "n_layers": int(geom.workload.n_layers),
                "weight_dtype": geom.workload.weight_dtype,
                "is_sparse_moe": bool(geom.workload.is_sparse_moe),
            },
            "drafter_summary": drafter_summary,
            "drafter_weight_mib": drafter_weight_mib,
            "selected_knobs": opt_knobs,
            "recommended_flags": opt_flags,
            "env_vars": opt_env,
            "flag_rationales": flag_rationales,
            "pareto_candidates": pareto_candidates,
            "bottleneck_breakdown": bottleneck,
        },
        "stage1_5_sweep": sweep_result,
        "stage2_ab_gate": stage2_ab,
        "stage3_artifacts": stage3_arts,
    }
    if discover_report is not None:
        raw_summary["stage1_discover"] = discover_report
    summary: dict[str, Any] = _sanitize_for_json(raw_summary)

    report_md = _build_markdown_report(summary)
    _atomic_write_text(report_file, report_md, mode=0o644)
    _atomic_write_text(summary_file, json.dumps(summary, indent=2, allow_nan=False) + "\n", mode=0o644)

    glass_box = render_autopilot_glass_box(summary)
    summary["glass_box_ascii"] = glass_box

    out_stream = stream if stream is not None else sys.stdout
    if not quiet:
        if json_mode:
            payload = dict(summary)
            payload.pop("glass_box_ascii", None)
            out_stream.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        else:
            out_stream.write(glass_box)

    return summary
