"""Turnkey zero-allocation GGUF launch command generator and runner (pure stdlib).

Implements `rooflab cmd` and `rooflab run`:
  - Reads local GGUF v2/v3 headers in < 0.1s (0 MiB VRAM, pure stdlib struct)
  - Detects host GPU/VRAM/architecture via existing roofline_probe/model_fit helpers
  - Detects Lazy-PLE tensors (`per_layer_token_embd.weight`) and 1L-MTP models
    (`blk.40.*`, `qwen4exp`, `nextn_predict_layers`, `nextn`/`mtp` tensors)
  - Flags P2 memory clock clamp, PCIe downgrade, and VRAM overflow hazards
  - Emits an immediately copy-pasteable `llama-server` command (compatible with
    both stock and patched llama.cpp) with a 1-line rationale per flag
  - Safely defaults to dry-run; executes via `subprocess` only when `--exec` is set
"""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .dag_solver import SiliconModel
from .engine_adapters import _parse_cc_value
from .model_fit import (
    FIT_HARDWARE_PROFILES,
    FitHardwareEnvelope,
    FitModelSpec,
    FitResult,
    _RE_BLK_TENSOR,
    _RE_SHARD_GGUF,
    _build_fit_spec_from_parsed,
    _discover_shard_siblings,
    _parse_single_gguf_raw,
    envelope_from_detected,
    evaluate_model_fit,
    resolve_fit_hardware,
)
from .roofline_probe import detect_host_silicon

__all__ = [
    "TurnkeyFlagRationale",
    "TurnkeyGgufFeatures",
    "TurnkeyPlan",
    "TurnkeyWarning",
    "build_turnkey_plan",
    "execute_turnkey_plan",
    "inspect_gguf_turnkey",
    "render_turnkey_plan",
    "turnkey_plan_to_json",
]

_EXTRA_DATACENTER_PROFILES: dict[str, dict[str, Any]] = {
    "a100": {
        "name": "NVIDIA A100 80GB SXM4 (sm_80 80 GiB)",
        "arch": "sm_80",
        "cc_major": 8,
        "bw_gpu_gbps": 1663.9,
        "vram_usable_mib": 78000.0,
        "sm_count": 108,
    },
    "sm_80": {
        "name": "NVIDIA A100 80GB SXM4 (sm_80 80 GiB)",
        "arch": "sm_80",
        "cc_major": 8,
        "bw_gpu_gbps": 1663.9,
        "vram_usable_mib": 78000.0,
        "sm_count": 108,
    },
    "l4": {
        "name": "NVIDIA L4 (sm_89 24 GiB)",
        "arch": "sm_89",
        "cc_major": 8,
        "bw_gpu_gbps": 270.0,
        "vram_usable_mib": 22500.0,
        "sm_count": 58,
    },
    "sm_89": {
        "name": "NVIDIA GeForce RTX 4090 (sm_89 24 GiB)",
        "arch": "sm_89",
        "cc_major": 8,
        "bw_gpu_gbps": 946.37,
        "vram_usable_mib": 23000.0,
        "sm_count": 128,
    },
    "h100": {
        "name": "NVIDIA H100 SXM (sm_90 80 GiB)",
        "arch": "sm_90",
        "cc_major": 9,
        "bw_gpu_gbps": 2952.7,
        "vram_usable_mib": 78000.0,
        "sm_count": 132,
    },
    "sm_90": {
        "name": "NVIDIA H100 SXM (sm_90 80 GiB)",
        "arch": "sm_90",
        "cc_major": 9,
        "bw_gpu_gbps": 2952.7,
        "vram_usable_mib": 78000.0,
        "sm_count": 132,
    },
    "h200": {
        "name": "NVIDIA H200 SXM (sm_90 141 GiB)",
        "arch": "sm_90",
        "cc_major": 9,
        "bw_gpu_gbps": 3998.56,
        "vram_usable_mib": 138000.0,
        "sm_count": 132,
    },
    "sm_120": {
        "name": "NVIDIA GeForce RTX 5090 (sm_120 32 GiB)",
        "arch": "sm_120",
        "cc_major": 12,
        "bw_gpu_gbps": 1671.2,
        "vram_usable_mib": 30800.0,
        "sm_count": 170,
    },
}

_SM_RE = re.compile(r"\bsm_(\d{2,3})\b", re.IGNORECASE)


@dataclass(frozen=True)
class TurnkeyGgufFeatures:
    """GGUF header-derived structural features relevant for turnkey launch flags."""

    model_path: str
    model_name: str
    architecture: str
    quant: str
    params_b: float
    n_layers: int
    native_ctx: int
    shard_count: int
    total_weight_mib: float
    active_weight_mib: float
    is_sparse_moe: bool
    expert_count: int
    experts_active: int
    has_lazy_ple: bool
    ple_mib: float
    ple_tensors: tuple[str, ...]
    has_1l_mtp: bool
    mtp_layer_count: int
    mtp_reason: str
    parse_time_ms: float


@dataclass(frozen=True)
class TurnkeyWarning:
    """Actionable hardware or memory warning surfaced before launch."""

    code: str
    severity: str  # WARN or ERROR
    message: str
    fix: str = ""


@dataclass(frozen=True)
class TurnkeyFlagRationale:
    """One CLI flag or environment variable paired with its 1-line rationale."""

    flag: str
    rationale: str
    kind: str = "arg"  # "env" or "arg"


@dataclass(frozen=True)
class TurnkeyPlan:
    """Complete turnkey llama-server launch plan with rationales and safety checks."""

    features: TurnkeyGgufFeatures
    hardware_name: str
    topology: str
    gpu_arch: str
    vram_usable_mib: float
    host_ram_usable_mib: float
    p2_clamped: bool
    pstate: int | None
    mem_clock_mhz: float | None
    max_mem_clock_mhz: float | None
    pcie_downgraded: bool
    placement_mode: str
    binary_display: str
    binary_resolved: str | None
    binary_found: bool
    ctx_selected: int
    kv_dtype: str
    kv_est_mib: float
    ngl_selected: int
    est_vram_required_mib: float
    vram_overflow: bool
    host: str
    port: int
    env_vars: dict[str, str]
    argv: list[str]
    shell_command: str
    multiline_command: str
    rationales: list[TurnkeyFlagRationale] = field(default_factory=list)
    warnings: list[TurnkeyWarning] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _assert_finite(obj: Any) -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float in turnkey report: {obj!r}")
    elif isinstance(obj, dict):
        for v in obj.values():
            _assert_finite(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _assert_finite(v)


def _quote_arg(arg: str) -> str:
    if not arg:
        return "''"
    if re.fullmatch(r"[A-Za-z0-9_./:=,@+-]+", arg):
        return arg
    return shlex.quote(arg)


def _extract_gpu_arch(env: FitHardwareEnvelope, detected: Mapping[str, Any] | None = None) -> str:
    if detected is not None:
        garch = str(detected.get("gpu_arch") or "").strip().lower()
        if garch:
            return garch
    for cand in (env.silicon.profile_id, env.name, env.description):
        m = _SM_RE.search(str(cand or ""))
        if m:
            return f"sm_{m.group(1)}"
    pid = str(env.silicon.profile_id or "").strip().lower()
    if pid:
        return pid
    if env.topology == "cpu_only":
        return "cpu_only"
    cc = _parse_cc_value(env.name)
    if cc is not None and cc[0] > 0:
        return f"sm_{cc[0]}{cc[1]}"
    return env.topology


def _resolve_turnkey_hardware(
    profile: str | Path | FitHardwareEnvelope = "auto",
    *,
    cmd_runner: Callable[..., Any] | None = None,
    which_fn: Callable[[str], str | None] | None = None,
    nvml_probe_fn: Callable[[int], Mapping[str, Any] | None] | None = None,
    system_name: str | None = None,
) -> tuple[FitHardwareEnvelope, str]:
    """Resolve hardware profile cleanly, reusing roofline_probe + model_fit helpers."""
    if isinstance(profile, FitHardwareEnvelope):
        return profile, _extract_gpu_arch(profile)

    prof_s = str(profile).strip()
    low = prof_s.lower()
    if low == "auto":
        det = detect_host_silicon(
            cmd_runner=cmd_runner,
            which_fn=which_fn,
            nvml_probe_fn=nvml_probe_fn,
            system_name=system_name,
        )
        env = envelope_from_detected(det)
        return env, _extract_gpu_arch(env, detected=det)

    if low in _EXTRA_DATACENTER_PROFILES and low not in FIT_HARDWARE_PROFILES:
        spec = _EXTRA_DATACENTER_PROFILES[low]
        sil = SiliconModel(
            profile_id=str(spec["arch"]),
            bw_cpu_gbps=64.0,
            bw_gpu_gbps=float(spec["bw_gpu_gbps"]),
            alpha_us=3.5,
            beta_h2d_gbps=28.0,
            beta_d2h_gbps=28.0,
            is_uma=False,
            gpu_cc_major=int(spec["cc_major"]),
            gpu_sm_count=int(spec["sm_count"]),
        )
        env = FitHardwareEnvelope(
            name=str(spec["name"]),
            topology="discrete_cuda",
            silicon=sil,
            vram_usable_mib=float(spec["vram_usable_mib"]),
            host_ram_usable_mib=131072.0,
            graph_vram_floor_mib=160.0,
            runtime_overhead_mib=700.0,
            description=str(spec["name"]),
            provenance="PRIOR",
        )
        return env, str(spec["arch"])

    env = resolve_fit_hardware(prof_s)
    return env, _extract_gpu_arch(env)


def inspect_gguf_turnkey(model_path: str | Path) -> tuple[FitModelSpec, TurnkeyGgufFeatures]:
    """Read local GGUF v2/v3 header in < 0.1s (0 MiB VRAM) and extract turnkey features."""
    t0 = time.perf_counter()
    p = Path(model_path)
    if not p.is_file():
        raise FileNotFoundError(f"GGUF model file not found: {p}")

    shards = _discover_shard_siblings(p)
    parsed_shards = [_parse_single_gguf_raw(s) for s in shards]
    first_path = Path(shards[0])
    m_shard = _RE_SHARD_GGUF.match(first_path.name)
    default_stem = m_shard.group("base") if m_shard else first_path.stem

    spec = _build_fit_spec_from_parsed(
        parsed_shards,
        default_stem=default_stem,
        source=first_path.name,
    )

    # Aggregate metadata & tensor names from already-parsed shard dicts (zero re-reads)
    meta: dict[str, Any] = {}
    ple_bytes = 0
    ple_tensors: list[str] = []
    mtp_tensor_hits: list[str] = []
    extra_blk_indices: set[int] = set()
    blk40_hits: list[str] = []

    for ps in parsed_shards:
        for k, v in (ps.get("meta") or {}).items():
            if k not in meta or meta[k] is None:
                meta[k] = v
        ple_bytes += int(ps.get("ple_emb_b") or 0)
        for entry in ps.get("tensor_entries") or ():
            tname = str(entry[0])
            low = tname.lower()
            if "per_layer_token_embd" in low or "per_layer_embd" in low:
                ple_tensors.append(tname)
            if "nextn" in low or low.startswith("mtp.") or ".mtp." in low:
                mtp_tensor_hits.append(tname)
            m_blk = _RE_BLK_TENSOR.match(tname)
            if m_blk is not None:
                bi = int(m_blk.group(1))
                if bi >= spec.n_layers:
                    extra_blk_indices.add(bi)
                if bi == 40 and spec.n_layers <= 40:
                    blk40_hits.append(tname)

    arch_low = spec.architecture.lower()
    nextn_meta_key = ""
    nextn_meta_val = 0
    for k, v in meta.items():
        kl = str(k).lower()
        if kl == "nextn_predict_layers" or kl.endswith(".nextn_predict_layers"):
            try:
                iv = int(v)
            except (TypeError, ValueError):
                iv = 0
            if iv > nextn_meta_val:
                nextn_meta_val = iv
                nextn_meta_key = str(k)

    has_lazy_ple = bool(ple_tensors or ple_bytes > 0)
    ple_mib = round(ple_bytes / (1024.0 * 1024.0), 2)

    has_1l_mtp = False
    mtp_reason = ""
    mtp_layer_count = 0
    if nextn_meta_val >= 1:
        has_1l_mtp = True
        mtp_layer_count = nextn_meta_val
        mtp_reason = f"{nextn_meta_key}={nextn_meta_val}"
    elif blk40_hits:
        has_1l_mtp = True
        mtp_layer_count = max(1, len(extra_blk_indices))
        mtp_reason = f"extra MTP block tensor {blk40_hits[0]} (block_count={spec.n_layers})"
    elif extra_blk_indices:
        has_1l_mtp = True
        mtp_layer_count = len(extra_blk_indices)
        first_extra = min(extra_blk_indices)
        mtp_reason = f"extra MTP block blk.{first_extra}.* beyond block_count={spec.n_layers}"
    elif mtp_tensor_hits:
        has_1l_mtp = True
        mtp_layer_count = 1
        mtp_reason = f"MTP tensor {mtp_tensor_hits[0]}"
    elif "qwen4exp" in arch_low:
        has_1l_mtp = True
        mtp_layer_count = 1
        mtp_reason = f"architecture={spec.architecture}"

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    features = TurnkeyGgufFeatures(
        model_path=str(model_path),
        model_name=spec.model_name,
        architecture=spec.architecture,
        quant=spec.quant,
        params_b=round(float(spec.params_b), 2),
        n_layers=int(spec.n_layers),
        native_ctx=int(spec.native_ctx),
        shard_count=int(spec.shard_count),
        total_weight_mib=round(float(spec.total_weight_mib), 2),
        active_weight_mib=round(float(spec.active_weight_mib), 2),
        is_sparse_moe=bool(spec.is_sparse_moe),
        expert_count=int(spec.expert_count),
        experts_active=int(spec.experts_active),
        has_lazy_ple=has_lazy_ple,
        ple_mib=ple_mib,
        ple_tensors=tuple(ple_tensors[:4]),
        has_1l_mtp=has_1l_mtp,
        mtp_layer_count=int(mtp_layer_count),
        mtp_reason=mtp_reason,
        parse_time_ms=elapsed_ms,
    )
    return spec, features


def _choose_auto_ctx(spec: FitModelSpec, fit: FitResult) -> int:
    """Pick a fast, VRAM-safe default context length."""
    cap = int(spec.native_ctx) if spec.native_ctx > 0 else 16384
    if fit.max_safe_ctx > 0:
        cap = min(cap, int(fit.max_safe_ctx))
    else:
        return min(4096, cap)
    for tier in (16384, 8192, 4096, 2048, 1024):
        if cap >= tier:
            return tier
    return max(512, cap)


def _resolve_binary(
    bin_arg: str | None,
    *,
    which_fn: Callable[[str], str | None] | None = None,
) -> tuple[str, str | None, bool]:
    """Return (display_binary, resolved_path_or_none, exists_bool)."""
    which = which_fn or shutil.which
    if bin_arg is not None and str(bin_arg).strip():
        raw = str(bin_arg).strip()
        p = Path(raw)
        if p.is_file():
            return raw, str(p), True
        found = which(raw)
        if found:
            return raw, found, True
        return raw, None, False

    found = which("llama-server")
    if found:
        return "llama-server", found, True
    local_cand = Path("./llama-server")
    if local_cand.is_file():
        return "./llama-server", str(local_cand), True
    return "./llama-server", None, False


def build_turnkey_plan(
    model_path: str | Path,
    *,
    bin_path: str | None = None,
    ctx: int | None = None,
    port: int = 8080,
    host: str = "127.0.0.1",
    profile: str | Path | FitHardwareEnvelope = "auto",
    kv_dtype: str = "q8_0",
    cmd_runner: Callable[..., Any] | None = None,
    which_fn: Callable[[str], str | None] | None = None,
    nvml_probe_fn: Callable[[int], Mapping[str, Any] | None] | None = None,
    system_name: str | None = None,
) -> TurnkeyPlan:
    """Inspect a GGUF header + target hardware and construct a turnkey launch plan."""
    if ctx is not None and int(ctx) < 256:
        raise ValueError(f"--ctx must be >= 256, got {ctx}")
    if int(port) < 1 or int(port) > 65535:
        raise ValueError(f"--port must be in 1..65535, got {port}")
    kv_norm = str(kv_dtype or "q8_0").strip().lower()
    if kv_norm not in ("q8_0", "f16", "q4_0"):
        raise ValueError(f"Unsupported --kv-dtype {kv_dtype!r}; choose q8_0, f16, or q4_0")

    spec, features = inspect_gguf_turnkey(model_path)
    env, gpu_arch = _resolve_turnkey_hardware(
        profile,
        cmd_runner=cmd_runner,
        which_fn=which_fn,
        nvml_probe_fn=nvml_probe_fn,
        system_name=system_name,
    )
    fit = evaluate_model_fit(spec, env, kv_dtype=kv_norm)

    ctx_selected = int(ctx) if ctx is not None else _choose_auto_ctx(spec, fit)
    kv_est_mib = round(float(spec.estimate_kv_mib(ctx_selected, kv_dtype=kv_norm)), 2)

    # With Lazy-PLE enabled, lookup-only per-layer embeddings stream on demand instead
    # of pinning full VRAM alongside weights.
    resident_weight_mib = max(
        0.0,
        float(spec.total_weight_mib) - (float(features.ple_mib) if features.has_lazy_ple else 0.0),
    )
    overhead_mib = float(env.runtime_overhead_mib) + float(env.graph_vram_floor_mib)
    est_full_gpu_mib = round(resident_weight_mib + kv_est_mib + overhead_mib, 1)

    warnings: list[TurnkeyWarning] = []
    is_cpu_only = env.topology == "cpu_only" or env.vram_usable_mib <= 0.0
    vram_overflow = False
    moe_cpu_offload = False

    if is_cpu_only:
        ngl_selected = 0
        placement_mode = "CPU_ONLY"
    elif est_full_gpu_mib <= env.vram_usable_mib:
        ngl_selected = 99
        placement_mode = "FULL_UMA" if env.topology in ("uma_amd_apu", "uma_apple_metal") else "FULL_GPU"
    else:
        vram_overflow = True
        if spec.is_sparse_moe and (spec.shared_weight_mib + spec.lm_head_mib + kv_est_mib + overhead_mib) <= env.vram_usable_mib:
            ngl_selected = 99
            moe_cpu_offload = True
            placement_mode = "HYBRID_MOE_CACHE"
            warnings.append(
                TurnkeyWarning(
                    code="VRAM_OVERFLOW",
                    severity="WARN",
                    message=(
                        f"Full model + {ctx_selected} ctx needs ~{est_full_gpu_mib:.0f} MiB, "
                        f"exceeding {env.vram_usable_mib:.0f} MiB usable VRAM; offloading MoE experts to host RAM."
                    ),
                    fix="Reduce --ctx, use a smaller quant, or keep -ot .ffn_.*_exps.=CPU for hybrid MoE serving.",
                )
            )
        else:
            avail_for_weights = max(0.0, env.vram_usable_mib - kv_est_mib - overhead_mib)
            frac = avail_for_weights / max(1.0, resident_weight_mib)
            ngl_selected = max(0, min(spec.n_layers, int(math.floor(frac * spec.n_layers))))
            placement_mode = "PARTIAL_GPU_OFFLOAD" if ngl_selected > 0 else "OOM"
            safe_ctx_hint = (
                f" Safe full-GPU context ceiling: {fit.max_safe_ctx} tokens."
                if fit.max_safe_ctx > 0 and resident_weight_mib + overhead_mib < env.vram_usable_mib
                else " Consider a smaller quantization or lower --ctx."
            )
            warnings.append(
                TurnkeyWarning(
                    code="VRAM_OVERFLOW",
                    severity="WARN",
                    message=(
                        f"Model weights + {ctx_selected} ctx need ~{est_full_gpu_mib:.0f} MiB, "
                        f"exceeding {env.vram_usable_mib:.0f} MiB usable VRAM "
                        f"(clamped to -ngl {ngl_selected}/{spec.n_layers})."
                    ),
                    fix=f"Lower --ctx or use a smaller quant to fit inside {env.vram_usable_mib:.0f} MiB VRAM.{safe_ctx_hint}",
                )
            )

    if env.p2_clamped:
        clk_detail = ""
        if env.mem_clock_mhz is not None and env.max_mem_clock_mhz is not None:
            clk_detail = f" ({env.mem_clock_mhz:.0f} < {env.max_mem_clock_mhz:.0f} MHz)"
        pstate_detail = f"P{env.pstate}" if env.pstate is not None else "P2"
        warnings.append(
            TurnkeyWarning(
                code="P2_CLOCK_CLAMP",
                severity="WARN",
                message=(
                    f"NVIDIA CUDA Force P2 memory clock clamp detected ({pstate_detail}{clk_detail}); "
                    f"GDDR memory bandwidth is throttled below P0 peak."
                ),
                fix="Run `rooflab doctor` for zero-dep NVML P0 memory-clock restore commands.",
            )
        )

    if env.pcie_downgraded:
        warnings.append(
            TurnkeyWarning(
                code="PCIE_DOWNGRADED",
                severity="WARN",
                message=(
                    f"PCIe link is running below maximum width/gen "
                    f"(Gen{env.pcie_gen} x{env.pcie_width} vs max Gen{env.pcie_gen_max} x{env.pcie_width_max}); "
                    f"keep --backend-sampling enabled to avoid logit D2H stalls."
                ),
                fix="Verify primary x16 slot seating and keep --backend-sampling active.",
            )
        )

    if ctx is not None and spec.native_ctx > 0 and ctx_selected > spec.native_ctx:
        warnings.append(
            TurnkeyWarning(
                code="CTX_EXCEEDS_NATIVE",
                severity="WARN",
                message=(
                    f"Requested --ctx {ctx_selected} exceeds GGUF native context length ({spec.native_ctx})."
                ),
                fix=f"Use --ctx {spec.native_ctx} or lower unless RoPE scaling is intended.",
            )
        )

    env_vars: dict[str, str] = {}
    rationales: list[TurnkeyFlagRationale] = []

    if gpu_arch.lower() == "sm_86":
        env_vars["ORION_DISABLE_R2_SM86"] = "1"
        rationales.append(
            TurnkeyFlagRationale(
                flag="ORION_DISABLE_R2_SM86=1",
                rationale="Disables sm_86 R2 regression path on Ampere GPUs (ignored safely by stock llama.cpp).",
                kind="env",
            )
        )

    bin_display, bin_resolved, bin_found = _resolve_binary(bin_path, which_fn=which_fn)
    argv: list[str] = [bin_display]

    model_str = str(model_path)
    moe_desc = f", MoE {spec.experts_active}/{spec.expert_count}" if spec.is_sparse_moe else ""
    argv.extend(["-m", model_str])
    rationales.append(
        TurnkeyFlagRationale(
            flag=f"-m {_quote_arg(model_str)}",
            rationale=(
                f"Target GGUF ({spec.architecture}, {spec.quant}, "
                f"{features.total_weight_mib:.1f} MiB, {spec.n_layers}L{moe_desc})."
            ),
        )
    )

    argv.extend(["-ngl", str(ngl_selected)])
    if is_cpu_only:
        ngl_why = "No discrete/UMA GPU VRAM detected; runs all layers on host CPU."
    elif moe_cpu_offload:
        ngl_why = f"Offloads shared layers to GPU ({env.vram_usable_mib:.0f} MiB VRAM) while experts spill to host RAM."
    elif vram_overflow:
        ngl_why = f"Partial GPU offload ({ngl_selected}/{spec.n_layers} layers) to avoid exceeding {env.vram_usable_mib:.0f} MiB VRAM."
    else:
        ngl_why = f"Offloads all {spec.n_layers} layers to GPU (~{est_full_gpu_mib:.0f} / {env.vram_usable_mib:.0f} MiB usable VRAM)."
    rationales.append(TurnkeyFlagRationale(flag=f"-ngl {ngl_selected}", rationale=ngl_why))

    if moe_cpu_offload:
        argv.extend(["-ot", ".ffn_.*_exps.=CPU"])
        rationales.append(
            TurnkeyFlagRationale(
                flag="-ot .ffn_.*_exps.=CPU",
                rationale="Keeps sparse MoE expert FFN weights in host RAM to fit inside usable GPU VRAM.",
            )
        )

    argv.extend(["-c", str(ctx_selected)])
    rationales.append(
        TurnkeyFlagRationale(
            flag=f"-c {ctx_selected}",
            rationale=f"Context window of {ctx_selected} tokens (~{kv_est_mib:.1f} MiB {kv_norm} KV cache; native max {spec.native_ctx}).",
        )
    )

    argv.extend(["-fa", "on"])
    rationales.append(
        TurnkeyFlagRationale(
            flag="-fa on",
            rationale="Enables FlashAttention for faster attention decode/prefill and lower KV scratch memory.",
        )
    )

    argv.extend(["-ctk", kv_norm, "-ctv", kv_norm])
    if kv_norm == "q8_0":
        kv_why = "Quantizes K/V cache to Q8_0, halving KV VRAM and bandwidth vs F16 with lossless parity."
    elif kv_norm == "f16":
        kv_why = "Uses full-precision F16 K/V cache (2x KV VRAM vs Q8_0)."
    else:
        kv_why = "Quantizes K/V cache to Q4_0 for maximum context capacity (tradeoff vs Q8_0 precision)."
    rationales.append(TurnkeyFlagRationale(flag=f"-ctk {kv_norm} -ctv {kv_norm}", rationale=kv_why))

    if features.has_lazy_ple:
        argv.extend(["--lazy-mode", "auto"])
        ple_label = features.ple_tensors[0] if features.ple_tensors else "per_layer_token_embd.weight"
        rationales.append(
            TurnkeyFlagRationale(
                flag="--lazy-mode auto",
                rationale=f"Detected Lazy-PLE tensor ({ple_label}, {features.ple_mib:.1f} MiB); streams per-layer embeddings lazily.",
            )
        )

    if not is_cpu_only:
        argv.append("--backend-sampling")
        rationales.append(
            TurnkeyFlagRationale(
                flag="--backend-sampling",
                rationale="Runs token sampling on GPU to avoid full-vocab logit PCIe D2H stalls (stock & patched llama.cpp).",
            )
        )

    if features.has_1l_mtp:
        argv.extend(["--spec-draft-n-max", "1"])
        rationales.append(
            TurnkeyFlagRationale(
                flag="--spec-draft-n-max 1",
                rationale=f"Detected 1L-MTP model ({features.mtp_reason}); enables lossless 1-step inline MTP drafting.",
            )
        )

    argv.extend(["--host", str(host), "--port", str(int(port))])
    rationales.append(
        TurnkeyFlagRationale(
            flag=f"--host {host} --port {int(port)}",
            rationale=f"Exposes OpenAI-compatible HTTP API on http://{host}:{int(port)}.",
        )
    )

    env_prefix = " ".join(f"{k}={_quote_arg(v)}" for k, v in env_vars.items())
    quoted_argv = [_quote_arg(tok) for tok in argv]
    cmd_single = " ".join(quoted_argv)
    shell_command = f"{env_prefix} {cmd_single}".strip()

    # Build clean multi-line copy-paste command grouping flag/value pairs
    first_line = f"{env_prefix} {quoted_argv[0]}".strip()
    lines = [first_line]
    idx = 1
    while idx < len(quoted_argv):
        tok = quoted_argv[idx]
        if tok == "-ctk" and idx + 3 < len(quoted_argv) and quoted_argv[idx + 2] == "-ctv":
            lines.append(f"  {tok} {quoted_argv[idx + 1]} {quoted_argv[idx + 2]} {quoted_argv[idx + 3]}")
            idx += 4
        elif tok == "--host" and idx + 3 < len(quoted_argv) and quoted_argv[idx + 2] == "--port":
            lines.append(f"  {tok} {quoted_argv[idx + 1]} {quoted_argv[idx + 2]} {quoted_argv[idx + 3]}")
            idx += 4
        elif tok.startswith("-") and idx + 1 < len(quoted_argv) and not quoted_argv[idx + 1].startswith("-"):
            lines.append(f"  {tok} {quoted_argv[idx + 1]}")
            idx += 2
        else:
            lines.append(f"  {tok}")
            idx += 1
    multiline_command = " \\\n".join(lines)

    return TurnkeyPlan(
        features=features,
        hardware_name=env.name,
        topology=env.topology,
        gpu_arch=gpu_arch,
        vram_usable_mib=round(float(env.vram_usable_mib), 1),
        host_ram_usable_mib=round(float(env.host_ram_usable_mib), 1),
        p2_clamped=bool(env.p2_clamped),
        pstate=env.pstate,
        mem_clock_mhz=env.mem_clock_mhz,
        max_mem_clock_mhz=env.max_mem_clock_mhz,
        pcie_downgraded=bool(env.pcie_downgraded),
        placement_mode=placement_mode,
        binary_display=bin_display,
        binary_resolved=bin_resolved,
        binary_found=bin_found,
        ctx_selected=ctx_selected,
        kv_dtype=kv_norm,
        kv_est_mib=kv_est_mib,
        ngl_selected=ngl_selected,
        est_vram_required_mib=est_full_gpu_mib,
        vram_overflow=vram_overflow,
        host=str(host),
        port=int(port),
        env_vars=env_vars,
        argv=argv,
        shell_command=shell_command,
        multiline_command=multiline_command,
        rationales=rationales,
        warnings=warnings,
    )


def render_turnkey_plan(
    plan: TurnkeyPlan,
    *,
    is_run: bool = False,
    will_exec: bool = False,
    version: str = "",
) -> str:
    """Render a clean pure-ASCII summary with copy-paste command and 1-line rationales."""
    ver_tag = f" (v{version})" if version else ""
    f = plan.features
    moe_tag = f", MoE {f.experts_active}/{f.expert_count}" if f.is_sparse_moe else ""
    ple_tag = f"yes ({f.ple_mib:.1f} MiB)" if f.has_lazy_ple else "no"
    mtp_tag = f"yes ({f.mtp_reason})" if f.has_1l_mtp else "no"
    lines: list[str] = [
        "=" * 78,
        f"ROOFLAB TURNKEY LAUNCHER{ver_tag}",
        "=" * 78,
        f"Model    : {f.model_name} ({f.architecture}, {f.quant}, {f.total_weight_mib:.1f} MiB, {f.n_layers}L{moe_tag})",
        f"Hardware : {plan.hardware_name} | Arch: {plan.gpu_arch} | Usable VRAM: {plan.vram_usable_mib:.0f} MiB",
        f"Inspect  : Header={f.parse_time_ms:.2f} ms (0 MiB VRAM) | Lazy-PLE={ple_tag} | 1L-MTP={mtp_tag}",
        f"Placement: {plan.placement_mode} | Est VRAM: {plan.est_vram_required_mib:.0f} MiB | KV ({plan.kv_dtype}): {plan.kv_est_mib:.1f} MiB",
    ]
    if plan.warnings:
        lines.append("")
        lines.append("Warnings:")
        for w in plan.warnings:
            lines.append(f"  [{w.severity}] [{w.code}] {w.message}")
            if w.fix:
                lines.append(f"         Fix: {w.fix}")

    lines.append("")
    lines.append("Copy-Paste Command:")
    for cl in plan.multiline_command.splitlines():
        lines.append(f"  {cl}")

    lines.append("")
    lines.append("Flag Rationale:")
    max_flag_w = min(32, max((len(r.flag) for r in plan.rationales), default=12))
    for r in plan.rationales:
        lines.append(f"  {r.flag:<{max_flag_w}} : {r.rationale}")

    if is_run and not will_exec:
        lines.append("")
        lines.append("Dry-run mode (safe default): pass --exec to launch llama-server.")
        if not plan.binary_found:
            lines.append(
                f"Note: '{plan.binary_display}' was not found on PATH; pass --bin /path/to/llama-server with --exec."
            )
    return "\n".join(lines)


def execute_turnkey_plan(
    plan: TurnkeyPlan,
    *,
    exec_cmd: bool = False,
    runner: Callable[..., Any] | None = None,
    base_env: Mapping[str, str] | None = None,
) -> int:
    """Execute a TurnkeyPlan when exec_cmd=True after verifying binary existence."""
    if not exec_cmd:
        return 0

    if not plan.binary_found or not plan.binary_resolved:
        raise FileNotFoundError(
            f"llama-server binary not found: {plan.binary_display!r}. "
            f"Pass --bin /path/to/llama-server or install the prebuilt binary."
        )

    exec_argv = [plan.binary_resolved] + list(plan.argv[1:])
    merged_env = dict(os.environ if base_env is None else base_env)
    merged_env.update(plan.env_vars)

    run_fn = runner or subprocess.run
    proc = run_fn(exec_argv, env=merged_env, check=False)
    rc = getattr(proc, "returncode", 0)
    return int(rc)


def turnkey_plan_to_json(plan: TurnkeyPlan) -> str:
    payload = plan.to_dict()
    _assert_finite(payload)
    return json.dumps(payload, indent=2, allow_nan=False)
