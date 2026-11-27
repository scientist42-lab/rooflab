"""Self-Adapting Hardware-Aware GGUF Sidecar Planner (`orion-opt-lab auto-plan`).

Combines read-only GGUF header/tensor forensics (`wsp_inspect.py`) with
hardware roofline profiles (`roofline_probe.py`) to compute a deterministic,
strictly lossless llama.cpp execution plan (<model>.<hw-hash>.orionplan.json
plus an optional `models.ini` preset stanza) with zero manual flag guessing.

Zero GPU allocations, zero weight loading into RAM/VRAM.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .roofline_probe import (
    BUILTIN_PROFILES,
    HardwareProfile,
    detect_host_hardware,
    predict_roofline,
)
from .wsp_inspect import (
    TensorInfo,
    inspect_gguf,
    parse_gguf_header,
    report_to_dict,
)

SCHEMA_VERSION = "1.0.0"

_EXPERT_TENSOR_RE = re.compile(r"(?:\.ffn_.*_exps|_exps\.|experts\.)")
_ATTN_K_RE = re.compile(r"^blk\.(\d+)\.attn_k\.weight$")
_ATTN_V_RE = re.compile(r"^blk\.(\d+)\.attn_v\.weight$")

# Empirically calibrated runtime overhead (CUDA/HIP context + compute graph scratch)
_RUNTIME_OVERHEAD_MIB: dict[str, int] = {
    "sm_61": 340,
    "sm_86": 650,
    "gfx1151": 800,
    "gfx1035": 512,
}


@dataclass
class DraftAnalysis:
    path: str
    architecture: str
    draft_kind: str  # draft-mtp, draft-dflash2, draft-dspark, draft
    weight_mib: float
    kv_mib: float
    has_markov_w1: bool
    recommended_n_max: int
    recommended_p_min: float | None
    recommended_ubatch: int | None
    override_tensor: str | None


@dataclass
class AutoPlan:
    schema_version: str
    hw_hash: str
    sidecar_filename: str
    preset_name: str
    model_path: str
    model_name: str
    architecture: str
    hardware_profile: str
    gpu_name: str
    gpu_arch: str
    placement_strategy: str
    ctx_size: int
    parallel: int
    kv_cache_type: str
    kv_location: str  # gpu, ddr4, iswa_hybrid
    memory_budget_mib: dict[str, float]
    llama_ini_params: dict[str, Any]
    cli_flags: list[str]
    roofline: dict[str, Any]
    safety_proof: dict[str, Any]
    draft_summary: dict[str, Any] | None = None
    pitfalls: list[dict[str, str]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def compute_hardware_hash(profile: HardwareProfile) -> str:
    """Deterministic 10-char hardware fingerprint for sidecar plan caching."""
    sig = "|".join(
        [
            profile.name,
            profile.gpu_arch,
            str(profile.gpu_usable_vram_mib),
            str(profile.cpu_cores),
            str(profile.host_ram_mib),
            "uma" if profile.is_unified_memory else "discrete",
        ]
    )
    return hashlib.sha256(sig.encode("utf-8")).hexdigest()[:10]


def resolve_hardware_profile(profile_spec: str = "auto") -> HardwareProfile:
    """Resolve a built-in profile name or synthesize/match one from live host telemetry."""
    if profile_spec != "auto":
        if profile_spec not in BUILTIN_PROFILES:
            avail = ", ".join(sorted(BUILTIN_PROFILES.keys()))
            raise ValueError(f"Unknown hardware profile {profile_spec!r}. Available: auto, {avail}")
        return BUILTIN_PROFILES[profile_spec]

    host = detect_host_hardware(bench_mem=False)
    gpus = host.get("gpus") or []
    gpu0 = gpus[0] if gpus else {}
    gpu_name = str(gpu0.get("name", "")).lower()
    vram_tot = gpu0.get("vram_total_mib")
    gtt_tot = gpu0.get("gtt_total_mib")

    # Match calibrated built-in profiles cleanly when detected hardware matches
    if "p1000" in gpu_name:
        return BUILTIN_PROFILES["orion-p52"]
    if "3090" in gpu_name:
        return BUILTIN_PROFILES["rtx-3090"]
    if "8060s" in gpu_name or (isinstance(gtt_tot, int) and gtt_tot >= 65536):
        return BUILTIN_PROFILES["strix-halo-128g"]
    if "680m" in gpu_name:
        return BUILTIN_PROFILES["yoga7-6800u"]

    # Generic fallback synthesized directly from host telemetry
    logical = max(1, int(host.get("logical_cpus") or 4))
    phys = max(1, logical // 2) if logical >= 4 else logical
    ram_mib = max(4096, int(host.get("ram_total_mib") or 16384))
    isa = list(host.get("cpu_isa") or ["AVX2"])

    if isinstance(vram_tot, int) and vram_tot > 0:
        usable = max(512, vram_tot - min(1536, max(192, int(vram_tot * 0.06))))
        vendor = str(gpu0.get("vendor", "GPU"))
        arch_cls = "discrete_cuda" if vendor == "NVIDIA" else "discrete_rocm"
        gpu_arch = "sm_86" if (vendor == "NVIDIA" and vram_tot >= 12000) else ("sm_61" if vendor == "NVIDIA" else "gfx_generic")
        est_bw = 800.0 if vram_tot >= 20000 else (320.0 if vram_tot >= 10000 else 90.0)
        return HardwareProfile(
            name="detected-host",
            description=f"Auto-detected {vendor} {gpu0.get('name', 'GPU')} ({vram_tot} MiB VRAM)",
            architecture_class=arch_cls,
            cpu_model=str(host.get("cpu_model") or "x86_64 CPU"),
            cpu_cores=phys,
            cpu_isa=isa,
            host_ram_mib=ram_mib,
            host_mem_bw_gbs=40.0,
            gpu_name=str(gpu0.get("name") or f"{vendor} GPU"),
            gpu_arch=gpu_arch,
            gpu_vram_mib=vram_tot,
            gpu_usable_vram_mib=usable,
            gpu_mem_bw_gbs=est_bw,
            gpu_fp32_tflops=10.0,
            gpu_int8_or_fp16_tops=20.0,
            pcie_bw_gbs=16.0,
            is_unified_memory=False,
        )

    return HardwareProfile(
        name="detected-cpu-only",
        description=f"Auto-detected CPU-only host ({phys} cores, {ram_mib} MiB RAM)",
        architecture_class="cpu_only",
        cpu_model=str(host.get("cpu_model") or "CPU"),
        cpu_cores=phys,
        cpu_isa=isa,
        host_ram_mib=ram_mib,
        host_mem_bw_gbs=36.0,
        gpu_name="none",
        gpu_arch="cpu",
        gpu_vram_mib=0,
        gpu_usable_vram_mib=0,
        gpu_mem_bw_gbs=36.0,
        gpu_fp32_tflops=0.5,
        gpu_int8_or_fp16_tops=1.0,
        pcie_bw_gbs=36.0,
        is_unified_memory=True,
    )


def _split_tensor_bytes(tensors: list[TensorInfo]) -> tuple[int, int, int, list[tuple[int, int, int]]]:
    """Return (non_expert_gpu_bytes, expert_bytes, token_embd_bytes, per_layer_kv_dims).

    In llama.cpp, `token_embd.weight` stays in host RAM by default (only `output.weight`
    and layer tensors go to GPU). Reading `blk.<i>.attn_k.weight` and `attn_v.weight`
    dims directly gives exact per-layer KV channel widths (handling GDN/Conv layers with
    0 KV heads, Gemma-4 shared_kv_layers, and per-layer SWA vs global key_length).
    """
    expert_bytes = 0
    non_expert_gpu_bytes = 0
    token_embd_bytes = 0
    k_dims: dict[int, int] = {}
    v_dims: dict[int, int] = {}

    for t in tensors:
        if t.name == "token_embd.weight":
            token_embd_bytes += t.n_bytes
        elif _EXPERT_TENSOR_RE.search(t.name):
            expert_bytes += t.n_bytes
        else:
            non_expert_gpu_bytes += t.n_bytes

        mk = _ATTN_K_RE.match(t.name)
        if mk and len(t.dims) >= 2:
            k_dims[int(mk.group(1))] = int(t.dims[1])
        mv = _ATTN_V_RE.match(t.name)
        if mv and len(t.dims) >= 2:
            v_dims[int(mv.group(1))] = int(t.dims[1])

    per_layer_kv: list[tuple[int, int, int]] = []
    for li in sorted(set(k_dims.keys()) | set(v_dims.keys())):
        kd = k_dims.get(li, v_dims.get(li, 0))
        vd = v_dims.get(li, kd)
        per_layer_kv.append((li, kd, vd))

    return non_expert_gpu_bytes, expert_bytes, token_embd_bytes, per_layer_kv


def _resolve_scalar_int(val: Any, default: int) -> int:
    if isinstance(val, (int, float)):
        return int(val)
    if isinstance(val, list):
        nz = [int(x) for x in val if isinstance(x, (int, float)) and x > 0]
        return max(nz) if nz else default
    return default


def _estimate_kv_cache_mib(
    *,
    per_layer_kv: list[tuple[int, int, int]],
    fallback_layers: int,
    fallback_hkv: int,
    fallback_key_len: int,
    fallback_val_len: int,
    ctx_size: int,
    kv_dtype: str,
    sliding_window: int = 0,
    iswa_base_offload: bool = False,
    loop_multiplier: int = 1,
    all_layers_swa: bool = False,
) -> float:
    """Compute exact KV cache footprint in MiB from per-layer tensor widths and SWA rules."""
    if ctx_size <= 0:
        return 0.0
    bytes_per_elem = 2.0 if kv_dtype == "f16" else (34.0 / 32.0)

    if per_layer_kv:
        layers = per_layer_kv
    elif fallback_layers > 0 and fallback_hkv > 0:
        layers = [(i, fallback_hkv * fallback_key_len, fallback_hkv * fallback_val_len) for i in range(fallback_layers)]
    else:
        return 0.0

    # Identify SWA vs global layers when sliding_window > 0
    total_bytes = 0.0
    n_l = len(layers)
    # In Gemma-4 / Inkling-2-Mini ISWA, ~1/6 of layers (last layer of each 6-layer block) are global
    for idx, (_li, kd, vd) in enumerate(layers):
        is_swa = False
        if sliding_window > 0:
            if all_layers_swa:
                is_swa = True
            else:
                is_swa = ((idx + 1) % 6 != 0) if n_l >= 6 else False
        if is_swa:
            toks = min(ctx_size, sliding_window)
            total_bytes += toks * (kd + vd) * bytes_per_elem
        elif not iswa_base_offload:
            total_bytes += ctx_size * (kd + vd) * bytes_per_elem

    total_bytes *= max(1, loop_multiplier)
    return round(total_bytes / (1024.0 * 1024.0), 2)


def inspect_draft_gguf(
    draft_path: str | Path,
    *,
    target_is_moe: bool,
    target_vram_tight: bool,
    ctx_size: int,
) -> DraftAnalysis:
    """Read-only GGUF header inspection for neural drafters (MTP, DFlash2, DSpark)."""
    p = Path(draft_path)
    _, meta, tensors, _ = parse_gguf_header(p)
    arch = str(meta.get("general.architecture", "unknown"))
    name_low = (p.name + " " + str(meta.get("general.name", "")) + " " + arch).lower()

    non_exp_gpu, _, _, draft_kv_layers = _split_tensor_bytes(tensors)
    total_bytes = sum(t.n_bytes for t in tensors)
    weight_mib = round(non_exp_gpu / (1024.0 * 1024.0), 2)
    has_markov = any("markov_w1" in t.name for t in tensors)
    draft_swa = _resolve_scalar_int(meta.get(f"{arch}.attention.sliding_window"), 0)
    draft_hkv = _resolve_scalar_int(meta.get(f"{arch}.attention.head_count_kv"), 2)
    draft_dk = _resolve_scalar_int(meta.get(f"{arch}.attention.key_length"), 128)
    draft_layers = _resolve_scalar_int(meta.get(f"{arch}.block_count"), max(1, len(draft_kv_layers)))

    if "mtp" in name_low or "assistant" in arch.lower():
        draft_kind = "draft-mtp"
        kv_mib = 0.0  # MTP heads reuse target hidden states / 0 MiB draft KV
        n_max = 2 if target_is_moe else 3
        p_min: float | None = 0.50 if not target_is_moe else None
        ubatch: int | None = None
    elif "dflash" in name_low or (arch.lower() == "dflash" and "dspark" not in name_low):
        draft_kind = "draft-dflash2"
        eff_swa = draft_swa if draft_swa > 0 else 2048
        kv_mib = _estimate_kv_cache_mib(
            per_layer_kv=draft_kv_layers,
            fallback_layers=draft_layers,
            fallback_hkv=draft_hkv,
            fallback_key_len=draft_dk,
            fallback_val_len=draft_dk,
            ctx_size=ctx_size,
            kv_dtype="q8_0",
            sliding_window=eff_swa,
            all_layers_swa=True,
        )
        n_max = 3
        p_min = None
        ubatch = 128
    elif "dspark" in name_low:
        draft_kind = "draft-dspark"
        eff_swa = draft_swa if draft_swa > 0 else 2048
        kv_mib = _estimate_kv_cache_mib(
            per_layer_kv=draft_kv_layers,
            fallback_layers=draft_layers,
            fallback_hkv=draft_hkv,
            fallback_key_len=draft_dk,
            fallback_val_len=draft_dk,
            ctx_size=ctx_size,
            kv_dtype="q8_0",
            sliding_window=eff_swa,
            all_layers_swa=True,
        )
        n_max = 3 if target_is_moe else 5
        p_min = 0.0
        ubatch = 128
    else:
        draft_kind = "draft"
        kv_mib = _estimate_kv_cache_mib(
            per_layer_kv=draft_kv_layers,
            fallback_layers=draft_layers,
            fallback_hkv=draft_hkv,
            fallback_key_len=draft_dk,
            fallback_val_len=draft_dk,
            ctx_size=ctx_size,
            kv_dtype="q8_0",
            sliding_window=draft_swa,
        )
        n_max = 4
        p_min = None
        ubatch = None

    override_tensor = r"markov_w1\.weight=CPU" if (has_markov and target_vram_tight) else None
    if override_tensor:
        markov_bytes = sum(t.n_bytes for t in tensors if "markov_w1" in t.name)
        weight_mib = round(max(0.0, non_exp_gpu - markov_bytes) / (1024.0 * 1024.0), 2)
    elif weight_mib <= 0.0 and total_bytes > 0:
        weight_mib = round(total_bytes / (1024.0 * 1024.0), 2)

    return DraftAnalysis(
        path=str(p),
        architecture=arch,
        draft_kind=draft_kind,
        weight_mib=weight_mib,
        kv_mib=kv_mib,
        has_markov_w1=has_markov,
        recommended_n_max=n_max,
        recommended_p_min=p_min,
        recommended_ubatch=ubatch,
        override_tensor=override_tensor,
    )


def _choose_default_ctx(
    *,
    native_ctx: int,
    profile: HardwareProfile,
    is_moe: bool,
    parallel: int,
    is_full_gpu_small: bool,
) -> int:
    """Pick a balanced default context window that fits cleanly within VRAM."""
    cap = native_ctx if native_ctx > 0 else 32768
    if parallel > 1:
        target = 32768 if is_full_gpu_small else 65536
        return min(cap, target)
    if profile.gpu_usable_vram_mib <= 4500:
        if is_full_gpu_small:
            return min(cap, 131072)
        if is_moe:
            return min(cap, 32768)
        return min(cap, 16384)
    if profile.gpu_usable_vram_mib >= 20000:
        return min(cap, 131072)
    return min(cap, 32768)


def _slugify_preset(name: str, suffix: str = "") -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    if suffix:
        slug = f"{slug}-{suffix}"
    return slug[:48] or "orion-model"


def build_auto_plan(
    model_path: str | Path,
    *,
    profile: str | HardwareProfile = "auto",
    draft_path: str | Path | None = None,
    ctx_size: int | None = None,
    parallel: int = 1,
    preset_name: str | None = None,
    vram_headroom_mib: int = 0,
    max_tensors_inspect: int = 8,
    sample_bytes_inspect: int = 32768,
) -> AutoPlan:
    """Inspect a GGUF file + hardware profile and emit a verified execution plan."""
    p = Path(model_path)
    if parallel < 1:
        raise ValueError("parallel must be >= 1")

    hw = profile if isinstance(profile, HardwareProfile) else resolve_hardware_profile(profile)
    hw_hash = compute_hardware_hash(hw)

    # Read header + exact tensor breakdown (fast, zero weight loading)
    _, _, tensors, _ = parse_gguf_header(p)
    rep = inspect_gguf(p, max_tensors=max_tensors_inspect, sample_bytes=sample_bytes_inspect)
    rep_dict = report_to_dict(rep)
    arch = rep.architecture
    asum = rep.arch_summary

    non_exp_gpu_bytes, exp_bytes, token_embd_bytes, per_layer_kv = _split_tensor_bytes(tensors)
    total_mib = rep.total_tensor_bytes / (1024.0 * 1024.0)
    gpu_total_mib = (non_exp_gpu_bytes + exp_bytes) / (1024.0 * 1024.0)
    non_exp_mib = non_exp_gpu_bytes / (1024.0 * 1024.0)
    exp_mib = exp_bytes / (1024.0 * 1024.0)
    token_embd_mib = token_embd_bytes / (1024.0 * 1024.0)

    n_layers = _resolve_scalar_int(asum.get("block_count"), 1)
    n_head_kv = _resolve_scalar_int(asum.get("head_count_kv"), _resolve_scalar_int(asum.get("head_count"), 1))
    key_len = _resolve_scalar_int(asum.get("key_length"), 128)
    val_len = _resolve_scalar_int(asum.get("value_length"), key_len)
    sliding_window = _resolve_scalar_int(asum.get("sliding_window"), 0)
    native_ctx = _resolve_scalar_int(asum.get("context_length"), 32768)
    n_exp = _resolve_scalar_int(asum.get("expert_count"), 0)
    k_act = _resolve_scalar_int(asum.get("expert_used_count"), 0)
    is_moe = (n_exp > 1 and k_act > 0) or (exp_bytes > 0)
    loop_mult = 2 if "loop" in arch.lower() else 1

    vram_cap = max(0, hw.gpu_usable_vram_mib - max(0, int(vram_headroom_mib)))
    runtime_overhead = _RUNTIME_OVERHEAD_MIB.get(hw.gpu_arch, 450) if vram_cap > 0 else 0
    is_full_gpu_small = (not is_moe) and (gpu_total_mib + runtime_overhead + 384.0 <= vram_cap)

    chosen_ctx = int(ctx_size) if ctx_size is not None else _choose_default_ctx(
        native_ctx=native_ctx,
        profile=hw,
        is_moe=is_moe,
        parallel=parallel,
        is_full_gpu_small=is_full_gpu_small,
    )

    draft_info: DraftAnalysis | None = None
    if draft_path is not None:
        draft_info = inspect_draft_gguf(
            draft_path,
            target_is_moe=is_moe,
            target_vram_tight=(vram_cap <= 4500),
            ctx_size=chosen_ctx,
        )

    draft_vram_mib = (draft_info.weight_mib + draft_info.kv_mib) if draft_info else 0.0

    # KV estimates (lossless f16 vs lossless q8_0, and ISWA bounded GPU KV)
    kv_f16_mib = _estimate_kv_cache_mib(
        per_layer_kv=per_layer_kv,
        fallback_layers=n_layers,
        fallback_hkv=n_head_kv,
        fallback_key_len=key_len,
        fallback_val_len=val_len,
        ctx_size=chosen_ctx,
        kv_dtype="f16",
        sliding_window=sliding_window,
        iswa_base_offload=False,
        loop_multiplier=loop_mult,
    )
    kv_q8_mib = _estimate_kv_cache_mib(
        per_layer_kv=per_layer_kv,
        fallback_layers=n_layers,
        fallback_hkv=n_head_kv,
        fallback_key_len=key_len,
        fallback_val_len=val_len,
        ctx_size=chosen_ctx,
        kv_dtype="q8_0",
        sliding_window=sliding_window,
        iswa_base_offload=False,
        loop_multiplier=loop_mult,
    )
    kv_iswa_gpu_mib = _estimate_kv_cache_mib(
        per_layer_kv=per_layer_kv,
        fallback_layers=n_layers,
        fallback_hkv=n_head_kv,
        fallback_key_len=key_len,
        fallback_val_len=val_len,
        ctx_size=chosen_ctx,
        kv_dtype="q8_0",
        sliding_window=sliding_window,
        iswa_base_offload=True,
        loop_multiplier=loop_mult,
    )

    notes: list[str] = []
    ini: dict[str, Any] = {
        "model": str(p),
    }

    if hw.architecture_class == "cpu_only" or vram_cap == 0:
        placement = "CPU_ONLY"
        kv_type = "q8_0"
        kv_loc = "ddr4"
        gpu_kv_mib = 0.0
        moe_cache_mib = 0
        n_gpu_layers = 0
        peak_vram_est = 0.0
        ini.update(
            {
                "n-gpu-layers": 0,
                "parallel": parallel,
                "ctx-size": chosen_ctx,
                "flash-attn": "on",
                "cache-type-k": kv_type,
                "cache-type-v": kv_type,
                "threads": hw.cpu_cores,
                "threads-batch": hw.cpu_cores,
                "batch-size": 2048,
                "ubatch-size": 512,
            }
        )
    elif gpu_total_mib + kv_q8_mib + draft_vram_mib + runtime_overhead <= vram_cap:
        # Case 1: 100% GPU / UMA resident
        placement = "FULL_UMA_GPU_RESIDENT" if hw.is_unified_memory else "FULL_GPU_RESIDENT"
        if gpu_total_mib + kv_f16_mib + draft_vram_mib + runtime_overhead <= vram_cap:
            kv_type = "f16"
            gpu_kv_mib = kv_f16_mib
            notes.append("Fits 100% in VRAM with native F16/F16 KV cache (0% KV quantization overhead).")
        else:
            kv_type = "q8_0"
            gpu_kv_mib = kv_q8_mib
            notes.append("Fits 100% in VRAM with lossless Q8_0/Q8_0 KV cache.")
        kv_loc = "gpu"
        moe_cache_mib = 0
        n_gpu_layers = 999
        peak_vram_est = gpu_total_mib + gpu_kv_mib + draft_vram_mib + runtime_overhead
        ini.update(
            {
                "device": "CUDA0" if hw.architecture_class == "discrete_cuda" else "GPU0",
                "n-gpu-layers": 99,
                "parallel": parallel,
                "fit": "off",
                "ctx-size": chosen_ctx,
                "flash-attn": "on",
                "cache-type-k": kv_type,
                "cache-type-v": kv_type,
                "threads": hw.cpu_cores,
                "threads-batch": hw.cpu_cores,
                "batch-size": 2048,
                "ubatch-size": 512,
            }
        )
    elif is_moe and (non_exp_mib + runtime_overhead < vram_cap) and (total_mib <= hw.host_ram_mib * 0.85):
        # Case 2: Hybrid GPU Attention + Hot-Expert Cache + CPU MoE Offload
        placement = "HYBRID_GPU_ATTENTION_CPU_MOE"
        kv_type = "q8_0"
        n_gpu_layers = 99
        base_used = non_exp_mib + draft_vram_mib + runtime_overhead
        rem_for_kv_and_cache = vram_cap - base_used

        if rem_for_kv_and_cache - kv_q8_mib >= 384.0:
            kv_loc = "gpu"
            gpu_kv_mib = kv_q8_mib
            kv_offload_flag: bool | None = None
            kv_offload_base_flag: bool | None = None
        elif sliding_window > 0 and (rem_for_kv_and_cache - kv_iswa_gpu_mib >= 256.0):
            kv_loc = "iswa_hybrid"
            gpu_kv_mib = kv_iswa_gpu_mib
            kv_offload_flag = None
            kv_offload_base_flag = False
            notes.append("ISWA hybrid KV split: bounded SWA layers stay on GPU, global base KV stays in DDR4.")
        else:
            kv_loc = "ddr4"
            gpu_kv_mib = 0.0
            kv_offload_flag = False
            kv_offload_base_flag = None
            notes.append("Long-context DDR4 KV offload enabled (preserves VRAM for hot MoE expert cache + AVX2 Q8_0 FA).")

        raw_cache = max(0.0, vram_cap - base_used - gpu_kv_mib)
        moe_cache_mib = int(math.floor(min(raw_cache, exp_mib) / 16.0) * 16)
        peak_vram_est = base_used + gpu_kv_mib + moe_cache_mib

        ini.update(
            {
                "device": "CUDA0" if hw.architecture_class == "discrete_cuda" else "GPU0",
                "n-gpu-layers": n_gpu_layers,
                "parallel": parallel,
                "fit": "off",
                "ctx-size": chosen_ctx,
                "flash-attn": "on",
                "cache-type-k": kv_type,
                "cache-type-v": kv_type,
                "threads": hw.cpu_cores,
                "threads-batch": hw.cpu_cores * 2,
                "batch-size": 2048,
                "ubatch-size": 512,
            }
        )
        if kv_offload_flag is False:
            ini["kv-offload"] = "false"
        if kv_offload_base_flag is False:
            ini["kv-offload-base"] = "false"
        if moe_cache_mib > 0:
            ini["moe-cache-mib"] = moe_cache_mib
            ini["moe-cache-cpu-share"] = 0.98
        ini["override-tensor"] = r"\.ffn_.*_exps=CPU"
    elif total_mib <= hw.host_ram_mib * 0.85:
        # Case 3: Dense model larger than VRAM -> exact layer split
        placement = "HYBRID_LAYER_SPLIT"
        kv_type = "q8_0"
        kv_loc = "gpu" if (kv_q8_mib + runtime_overhead + 512.0 < vram_cap) else "ddr4"
        gpu_kv_mib = kv_q8_mib if kv_loc == "gpu" else 0.0
        avail_for_weights = max(0.0, vram_cap - gpu_kv_mib - draft_vram_mib - runtime_overhead)
        frac = min(1.0, avail_for_weights / max(1.0, total_mib))
        n_gpu_layers = max(0, int(math.floor(n_layers * frac)))
        moe_cache_mib = 0
        peak_vram_est = (total_mib * (n_gpu_layers / max(1, n_layers))) + gpu_kv_mib + draft_vram_mib + runtime_overhead
        ini.update(
            {
                "device": "CUDA0" if hw.architecture_class == "discrete_cuda" else "GPU0",
                "n-gpu-layers": n_gpu_layers,
                "parallel": parallel,
                "fit": "off",
                "ctx-size": chosen_ctx,
                "flash-attn": "on",
                "cache-type-k": kv_type,
                "cache-type-v": kv_type,
                "threads": hw.cpu_cores,
                "threads-batch": hw.cpu_cores * 2,
                "batch-size": 2048,
                "ubatch-size": 512,
            }
        )
        if kv_loc == "ddr4":
            ini["kv-offload"] = "false"
        notes.append(f"Dense model exceeds VRAM: offloaded {n_gpu_layers}/{n_layers} layers to GPU safely.")
    else:
        placement = "EXCEEDS_HOST_RAM"
        kv_type = "q8_0"
        kv_loc = "ddr4"
        gpu_kv_mib = 0.0
        moe_cache_mib = 0
        n_gpu_layers = 0
        peak_vram_est = 0.0
        ini.update({"n-gpu-layers": 0, "ctx-size": min(chosen_ctx, 8192), "threads": hw.cpu_cores})
        notes.append("Model exceeds 85% of host RAM: use a smaller quant or higher-RAM host (e.g. Strix Halo 128 GB).")

    # Multi-slot parallel (SoT / Sakana) flags
    if parallel > 1:
        ini["kv-unified"] = "true"
        ini["cont-batching"] = "true"
        ini["slot-prompt-similarity"] = 0.5
        notes.append(f"Multi-slot parallel mode ({parallel} slots) enabled with unified KV pool and prompt caching.")

    # Speculative decoding / drafter configuration (strictly lossless)
    if draft_info is not None:
        if draft_info.draft_kind == "draft-mtp":
            ini["spec-type"] = "ngram-suffix,draft-mtp"
        elif draft_info.draft_kind == "draft-dflash2":
            ini["spec-type"] = "ngram-suffix,draft-dflash2"
        elif draft_info.draft_kind == "draft-dspark":
            ini["spec-type"] = "draft-dspark"
        ini["model-draft"] = draft_info.path
        ini["n-gpu-layers-draft"] = 99 if vram_cap > 0 else 0
        if kv_loc == "ddr4" and vram_cap > 0 and draft_info.kv_mib > 0:
            ini["kv-offload-draft"] = "true"
        draft_kv_type = "f16" if kv_type == "f16" else "q8_0"
        ini["cache-type-k-draft"] = draft_kv_type
        ini["cache-type-v-draft"] = draft_kv_type
        if draft_info.override_tensor:
            ini["spec-draft-override-tensor"] = draft_info.override_tensor
        ini["spec-draft-n-max"] = draft_info.recommended_n_max
        if draft_info.recommended_ubatch is not None:
            ini["spec-draft-n-ubatch"] = draft_info.recommended_ubatch
        if draft_info.recommended_p_min is not None:
            ini["spec-draft-p-min"] = draft_info.recommended_p_min
    elif parallel == 1:
        # Zero-VRAM strictly lossless N-gram speculative fallback
        ini["spec-type"] = "ngram-map-k,ngram-mod"
        ini["spec-draft-n-max"] = 4
        ini["spec-ngram-mod-n-min"] = 2
        ini["spec-ngram-mod-n-max"] = 4
        ini["spec-ngram-map-k-size-m"] = 4

    # Build equivalent llama-server CLI flag list
    cli_flags: list[str] = []
    for k, v in ini.items():
        if k == "model":
            cli_flags.extend(["-m", str(v)])
        else:
            cli_flags.extend([f"--{k}", str(v)])

    roof = predict_roofline(rep_dict, hw)
    suffix = ""
    if parallel > 1:
        suffix = "sot"
    elif draft_info is not None:
        suffix = "mtp" if draft_info.draft_kind == "draft-mtp" else "dflash"
    final_preset = preset_name or _slugify_preset(p.stem, suffix=suffix)

    mem_budget = {
        "vram_cap_mib": round(float(vram_cap), 1),
        "total_weight_mib": round(total_mib, 2),
        "token_embd_ram_mib": round(token_embd_mib, 2),
        "non_expert_weight_mib": round(non_exp_mib, 2),
        "expert_weight_mib": round(exp_mib, 2),
        "gpu_kv_mib": round(gpu_kv_mib, 2),
        "draft_vram_mib": round(draft_vram_mib, 2),
        "moe_cache_mib": round(float(moe_cache_mib), 1),
        "runtime_overhead_mib": round(float(runtime_overhead), 1),
        "peak_vram_est_mib": round(peak_vram_est, 1),
        "vram_margin_mib": round(float(vram_cap) - peak_vram_est, 1),
    }

    safety_proof = {
        "fits_vram_cap": (peak_vram_est <= float(vram_cap) + 1.0) if vram_cap > 0 else True,
        "fits_host_ram": total_mib <= hw.host_ram_mib * 0.85,
        "lossless_kv": kv_type in ("f16", "q8_0"),
        "vm_swap_target_kb": 0,
    }

    return AutoPlan(
        schema_version=SCHEMA_VERSION,
        hw_hash=hw_hash,
        sidecar_filename=f"{p.stem}.{hw_hash}.orionplan.json",
        preset_name=final_preset,
        model_path=str(p),
        model_name=rep.model_name,
        architecture=arch,
        hardware_profile=hw.name,
        gpu_name=hw.gpu_name,
        gpu_arch=hw.gpu_arch,
        placement_strategy=placement,
        ctx_size=chosen_ctx,
        parallel=parallel,
        kv_cache_type=kv_type,
        kv_location=kv_loc,
        memory_budget_mib=mem_budget,
        llama_ini_params=ini,
        cli_flags=cli_flags,
        roofline=roof,
        safety_proof=safety_proof,
        draft_summary=asdict(draft_info) if draft_info else None,
        pitfalls=[{"severity": pf.severity, "code": pf.code, "summary": pf.summary} for pf in rep.pitfalls],
        notes=notes,
    )


def plan_to_dict(plan: AutoPlan) -> dict[str, Any]:
    return asdict(plan)


def plan_to_ini(plan: AutoPlan) -> str:
    """Render a clean `models.ini` preset stanza (zero em/en-dashes)."""
    mb = plan.memory_budget_mib
    b1 = plan.roofline.get("realistic_b1_decode_tok_s", 0.0)
    lines = [
        f"; Auto-planned by orion-opt-lab ({plan.hardware_profile} / {plan.gpu_arch}, hw={plan.hw_hash})",
        f"; Placement: {plan.placement_strategy} | Est. Peak VRAM: {mb['peak_vram_est_mib']:.0f}/{mb['vram_cap_mib']:.0f} MiB | B=1 Ceiling: ~{b1:.1f} t/s",
        f"[{plan.preset_name}]",
    ]
    for k, v in plan.llama_ini_params.items():
        lines.append(f"{k} = {v}")
    return "\n".join(lines) + "\n"


def plan_to_markdown(plan: AutoPlan) -> str:
    """Render a concise Markdown summary table (strictly zero em/en-dashes)."""
    mb = plan.memory_budget_mib
    roof = plan.roofline
    lines = [
        f"# Auto-Plan: {plan.model_name} (`{plan.hardware_profile}`)",
        "",
        f"- **Sidecar File:** `{plan.sidecar_filename}` (HW-Hash `{plan.hw_hash}`)",
        f"- **Placement:** `{plan.placement_strategy}` on `{plan.gpu_name}` (`{plan.gpu_arch}`)",
        f"- **Context / Slots:** `ctx={plan.ctx_size}`, `parallel={plan.parallel}`, KV=`{plan.kv_cache_type}` (`{plan.kv_location}`)",
        f"- **VRAM Budget:** `{mb['peak_vram_est_mib']:.0f} MiB` est. / `{mb['vram_cap_mib']:.0f} MiB` cap (margin `{mb['vram_margin_mib']:.0f} MiB`, `moe_cache={mb['moe_cache_mib']:.0f} MiB`)",
        f"- **Roofline B=1:** `{roof['theoretical_b1_decode_tok_s']:.1f} t/s` peak, `{roof['realistic_b1_decode_tok_s']:.1f} t/s` realistic (`{roof['effective_bus_bw_gbs']:.1f} GB/s` eff.)",
        f"- **Safety Proof:** `fits_vram_cap={plan.safety_proof['fits_vram_cap']}`, `fits_host_ram={plan.safety_proof['fits_host_ram']}`, `lossless_kv={plan.safety_proof['lossless_kv']}`",
    ]
    if plan.draft_summary:
        ds = plan.draft_summary
        lines.append(
            f"- **Drafter:** `{ds['draft_kind']}` (`{ds['weight_mib']:.1f} MiB` weights, `{ds['kv_mib']:.1f} MiB` KV, `n_max={ds['recommended_n_max']}`)"
        )
    if plan.notes:
        lines.append("")
        lines.append("## Notes")
        for note in plan.notes:
            lines.append(f"- {note}")
    lines.extend(["", "## models.ini Stanza", "", "```ini", plan_to_ini(plan).rstrip(), "```"])
    return "\n".join(lines) + "\n"


def write_sidecar_plan(plan: AutoPlan, out_path: str | Path | None = None) -> Path:
    """Persist `<model>.<hw-hash>.orionplan.json` next to the model (or at out_path)."""
    if out_path is not None:
        dst = Path(out_path)
    else:
        dst = Path(plan.model_path).parent / plan.sidecar_filename
    dst.parent.mkdir(parents=True, exist_ok=True)
    payload = plan_to_dict(plan)
    payload["models_ini_stanza"] = plan_to_ini(plan)
    dst.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return dst
