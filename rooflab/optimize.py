"""Coupled Offline + Online Latency Optimization Engine (`rooflab optimize`).

Solves the joint 5-layer inverse design problem across L4 <-> L3 <-> L2 <-> L1 <-> L0:
  - Pure-stdlib full-table GGUF v2/v3 geometry reader (0 MiB VRAM, zero numpy)
    detecting both `ffn_*_shexp` (Qwen3.5/3.6) and co-located dense FFN + MoE
    (`blk.<il>.ffn_(gate|up|down|gate_up).weight` + `ffn_.*_exps`, Gemma-4-26B).
  - Exact deterministic enumeration over placement, KV dtype, MoE cache MiB,
    Theorem-1 overlap mode auto-gating, W4 hysteresis margins, and `-ub` under
    hard VRAM, VmSwap==0, KLD<=1e-4, and thermal/power constraints.
  - Stage 2 monotone piecewise-constant online runtime policy table K*(H_sem).
  - Stage 3 Gray-Box 5% residual guard flagging CODE_FIX_BEATS_FLAGS when live
    trace residual exceeds 5%.
"""

from __future__ import annotations

import json
import math
import os
import re
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Sequence

from .dag_solver import (
    SiliconModel,
    compute_moe_admission_margin,
    evaluate_overlap_theorem1,
    loggp_control_us,
    predict_hybrid_step,
)
from .diagnose import diagnose_session, parse_mct1_trace
from .hw_probe import fit_silicon_parameters, profile_from_silicon_json, validate_silicon_profile
from .hysteresis_cache import EmpiricalMRC, compute_r_min, replay_moe_trace
from .instruction_roofline import MatrixShapeSpec
from .spec_control import expected_unique_experts_cc
from .vn_framework import KV_BYTES_PER_ELEM, REFERENCE_WORKLOADS, WorkloadSpec
from .wsp_inspect import parse_gguf_header

OPTIMIZE_SCHEMA_VERSION = "1.0.0"

# Empirical Stage 2A Exp 2 power-law MRC exponents h(f) = f**gamma (replaces legacy 0.55).
# Standardized uniformly on Orion's default-ON W4 S3-FIFO/W-TinyLFU policy (cpu_share=0.98):
# qwen36=0.2458 (0.246), inkling2=0.2835 (0.283), gemma4-26b=0.3188 (0.319), lfm25-24b=0.4021 (0.402).
EMPIRICAL_STAGE2A_MRC_GAMMA: dict[str, float] = {
    "qwen36-35b-a3b": 0.246,
    "qwen35moe": 0.246,
    "inkling2-mini-256k": 0.283,
    "inkling2": 0.283,
    "inkling2_loop": 0.283,
    "gemma4-26b-a4b": 0.319,
    "gemma4moe": 0.319,
    "lfm25-24b-a2b": 0.402,
    "lfm2moe": 0.402,
}

PRESET_HAS_SHARED_EXPERT: dict[str, bool] = {
    "qwen36-35b-a3b": True,
    "gemma4-26b-a4b": True,
    "lfm25-24b-a2b": False,
    "inkling2-mini-256k": False,
    "moe-80b-a6b-q4": False,
}

PRESET_SHEXP_SHARE_OF_SHARED: dict[str, float] = {
    "qwen36-35b-a3b": 0.16,
    "gemma4-26b-a4b": 0.22,
}

# Pure-stdlib GGUF constants (zero numpy dependency)
_GGUF_MAGIC = b"GGUF"
_SCALAR_FMT: dict[int, tuple[str, int]] = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}
_GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
}

_RE_SHEXP_TENSOR = re.compile(r"^blk\.(\d+)\.ffn_(?:gate|up|down|gate_up)_shexp")
_RE_MOE_EXP_TENSOR = re.compile(r"^blk\.(\d+)\.ffn_.*_exps")
_RE_DENSE_FFN_TENSOR = re.compile(r"^blk\.(\d+)\.ffn_(?:gate|up|down|gate_up)\.weight$")


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _sigmoid(x: float) -> float:
    if x >= 40.0:
        return 1.0
    if x <= -40.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


# ---------------------------------------------------------------------------
# 1. Pure-Stdlib Full-Table GGUF v2/v3 Geometry Reader (Zero numpy)
# ---------------------------------------------------------------------------


@dataclass
class ModelGeometry:
    workload: WorkloadSpec
    has_shared_expert: bool = False
    shared_expert_mib: float = 0.0
    dtype_breakdown_bytes: dict[str, int] = field(default_factory=dict)
    preset_key: str | None = None
    router_f32_required: bool = False
    layer_dims: tuple[MatrixShapeSpec, ...] = ()

    @property
    def expert_mib_each(self) -> float:
        if not self.workload.is_sparse_moe:
            return 0.0
        denom = max(1, self.workload.expert_count * max(1, self.workload.n_layers))
        return max(0.1, self.workload.expert_weight_mib / float(denom))


def read_gguf_model_geometry(path: str | Path, *, ctx_override: int | None = None, parallel_slots: int = 1) -> ModelGeometry:
    """Pure-stdlib GGUF v2/v3 header + full tensor-table scanner (0 MiB VRAM, zero numpy)."""
    p = Path(path)
    _version, raw_meta, tensors, _data_offset = parse_gguf_header(p, max_array_store=256)
    meta: dict[str, Any] = {
        k: v
        for k, v in raw_meta.items()
        if not k.startswith(("clip.", "vision.", "mmproj.", "audio."))
    }

    arch = str(meta.get("general.architecture") or "unknown")
    model_name = str(meta.get("general.name") or p.stem)

    def _arch_int(suffix: str, default: int = 0) -> int:
        v = meta.get(f"{arch}.{suffix}")
        if isinstance(v, list) and v:
            return int(max(int(x) for x in v if x is not None))
        if isinstance(v, dict):
            return default
        return int(v) if v is not None else default

    n_layers = max(1, _arch_int("block_count", 32))
    n_exp = _arch_int("expert_count", 0)
    k_act = _arch_int("expert_used_count", 0)
    h_kv_raw = meta.get(f"{arch}.attention.head_count_kv")
    h_kv = max(1, _arch_int("attention.head_count_kv", 4))
    dk_full = max(32, _arch_int("attention.key_length", 128))
    dv_full = max(32, _arch_int("attention.value_length", dk_full))
    dk_swa = max(32, _arch_int("attention.key_length_swa", dk_full))
    dv_swa = max(32, _arch_int("attention.value_length_swa", dk_swa))
    swa = _arch_int("attention.sliding_window", 0)
    swa_pattern = meta.get(f"{arch}.attention.sliding_window_pattern")
    shared_kv_layers = _arch_int("attention.shared_kv_layers", 0)
    d_model = max(256, _arch_int("embedding_length", 2048))
    ctx_len = int(ctx_override or _arch_int("context_length", 32768) or 32768)

    dtype_bytes: dict[str, int] = {}
    total_b = emb_b = exp_b = shexp_b = 0
    shexp_layers: set[int] = set()
    moe_exp_layers: set[int] = set()
    dense_ffn_layers: set[int] = set()
    dense_ffn_bytes_by_layer: dict[int, int] = {}
    kv_attn_layers: set[int] = set()
    recurrent_layers: set[int] = set()
    scanned_layer_dims: list[MatrixShapeSpec] = []

    for tinfo in tensors:
        tname = tinfo.name
        dims = tinfo.dims
        t_label = tinfo.ggml_type
        nb = int(tinfo.n_bytes)
        total_b += nb
        dtype_bytes[t_label] = dtype_bytes.get(t_label, 0) + nb

        low = tname.lower()
        if low.startswith("blk."):
            parts_blk = low.split(".")
            if len(parts_blk) >= 3 and parts_blk[1].isdigit():
                blk_id = int(parts_blk[1])
                sub_name = ".".join(parts_blk[2:])
                if (
                    sub_name.startswith("attn_k.")
                    or sub_name.startswith("attn_v.")
                    or sub_name.startswith("attn_qkv.")
                ):
                    kv_attn_layers.add(blk_id)
                elif (
                    sub_name.startswith("shortconv.")
                    or sub_name.startswith("ssm_")
                    or sub_name.startswith("ssm.")
                    or sub_name.startswith("gdn_")
                    or sub_name.startswith("rwkv")
                ):
                    recurrent_layers.add(blk_id)
        if (
            len(dims) >= 2
            and int(dims[0]) >= 64
            and int(dims[1]) >= 64
            and (
                (low.startswith("blk.") and (".attn_" in low or ".ffn_" in low))
                or low == "output.weight"
            )
            and "norm" not in low
            and "bias" not in low
            and "scale" not in low
        ):
            q_norm = "FP32" if t_label == "F32" else t_label
            is_moe_t = bool(len(dims) >= 3 and _RE_MOE_EXP_TENSOR.match(tname) is not None)
            act_exp = max(1, k_act) if is_moe_t else 1
            eff_nb = (
                int(round(nb * float(act_exp) / float(max(1, int(dims[2])))))
                if is_moe_t and int(dims[2]) > 0
                else int(nb)
            )
            scanned_layer_dims.append(
                MatrixShapeSpec(
                    name=tname,
                    rows_m=int(dims[1]),
                    cols_k=int(dims[0]),
                    quant=q_norm,
                    n_bytes=max(1, eff_nb),
                    is_moe=is_moe_t,
                    active_experts=act_exp,
                )
            )
        if "token_embd" in low or "per_layer_embd" in low or "per_layer_token" in low or low.startswith("output."):
            emb_b += nb
        elif (m := _RE_SHEXP_TENSOR.match(tname)) is not None:
            shexp_layers.add(int(m.group(1)))
            shexp_b += nb
        elif (m := _RE_MOE_EXP_TENSOR.match(tname)) is not None:
            moe_exp_layers.add(int(m.group(1)))
            exp_b += nb
        elif (m := _RE_DENSE_FFN_TENSOR.match(tname)) is not None:
            lid = int(m.group(1))
            dense_ffn_layers.add(lid)
            dense_ffn_bytes_by_layer[lid] = dense_ffn_bytes_by_layer.get(lid, 0) + nb

    colocated_shexp_layers = moe_exp_layers & dense_ffn_layers
    has_shared_expert = bool(n_exp > 1 and (bool(shexp_layers) or bool(colocated_shexp_layers)))
    if not shexp_layers and colocated_shexp_layers:
        shexp_b = sum(dense_ffn_bytes_by_layer.get(lid, 0) for lid in colocated_shexp_layers)

    mib = 1024.0 * 1024.0
    tot_mib = total_b / mib
    emb_mib = emb_b / mib
    exp_mib = exp_b / mib
    sh_mib = max(0.0, tot_mib - emb_mib - exp_mib)
    dom_dtype = max(dtype_bytes.items(), key=lambda kv: kv[1])[0] if dtype_bytes else "Q4_K"
    arch_low = arch.lower()
    # Ground-truth hybrid KV vs O(1)-recurrent layer count directly from GGUF blk.{i}.* tensors.
    # Qwen3.5/3.6/3.8 GDN layers have BOTH `attn_qkv.weight` AND `ssm_*`, so recurrent takes precedence.
    pure_kv_layers = kv_attn_layers - recurrent_layers
    if recurrent_layers or pure_kv_layers:
        n_rec = len(recurrent_layers)
        n_kv = len(pure_kv_layers)
    elif isinstance(h_kv_raw, list) and len(h_kv_raw) >= n_layers and any(int(h or 0) <= 0 for h in h_kv_raw[:n_layers]):
        n_rec = sum(1 for h in h_kv_raw[:n_layers] if int(h or 0) <= 0)
        n_kv = max(1, n_layers - n_rec)
    else:
        is_hybrid_rec = any(tok in arch_low for tok in ("qwen35", "lfm2", "mamba", "jamba", "nemotron_h"))
        n_rec = int(round(n_layers * 0.75)) if is_hybrid_rec else 0
        n_kv = max(1, n_layers - n_rec)

    if isinstance(swa_pattern, list) and swa > 0:
        if pure_kv_layers:
            kv_indices = sorted(i for i in pure_kv_layers if 0 <= i < len(swa_pattern))
        else:
            n_uniq = max(1, min(len(swa_pattern), n_layers - max(0, shared_kv_layers)))
            kv_indices = list(range(n_uniq))
        n_swa = sum(1 for i in kv_indices if bool(swa_pattern[i]))
        swa_hkv_vals = [
            int(h_kv_raw[i]) for i in kv_indices
            if bool(swa_pattern[i]) and isinstance(h_kv_raw, list) and i < len(h_kv_raw)
        ]
        full_hkv_vals = [
            int(h_kv_raw[i]) for i in kv_indices
            if not bool(swa_pattern[i]) and isinstance(h_kv_raw, list) and i < len(h_kv_raw)
        ]
        h_kv_swa = int(round(sum(swa_hkv_vals) / len(swa_hkv_vals))) if swa_hkv_vals else h_kv
        h_kv_full = int(round(sum(full_hkv_vals) / len(full_hkv_vals))) if full_hkv_vals else h_kv
    else:
        n_swa = int(round(n_kv * (5.0 / 6.0))) if (swa > 0 and n_kv >= 6) else 0
        h_kv_swa = h_kv
        h_kv_full = h_kv
    kv_elems_full = max(128, h_kv_full * (dk_full + dv_full))
    kv_elems_swa = max(128, h_kv_swa * (dk_swa + dv_swa))

    wl = WorkloadSpec(
        model_name=model_name,
        architecture=arch,
        total_weight_mib=round(tot_mib, 4),
        shared_weight_mib=round(sh_mib, 4),
        expert_weight_mib=round(exp_mib, 4),
        token_embd_mib=round(emb_mib, 4),
        weight_dtype=dom_dtype,
        expert_count=n_exp,
        experts_active=k_act,
        n_layers=n_layers,
        n_kv_layers=n_kv,
        n_swa_layers=n_swa,
        n_recurrent_layers=n_rec,
        sliding_window=swa,
        kv_elems_per_layer_per_token=kv_elems_full,
        kv_elems_swa_per_layer_per_token=kv_elems_swa,
        d_model=d_model,
        ctx_size=ctx_len,
        parallel_slots=max(1, int(parallel_slots)),
    )
    return ModelGeometry(
        workload=wl,
        has_shared_expert=has_shared_expert,
        shared_expert_mib=round(shexp_b / mib, 4),
        dtype_breakdown_bytes=dtype_bytes,
        router_f32_required=bool("gemma4" in arch.lower() and n_exp > 1),
        layer_dims=tuple(scanned_layer_dims),
    )


def geometry_from_preset(
    preset_key: str,
    *,
    ctx_override: int | None = None,
    parallel_slots: int = 1,
    draft_kind_override: str = "auto",
    shared_expert_override: str = "auto",
) -> ModelGeometry:
    if preset_key not in REFERENCE_WORKLOADS:
        raise ValueError(f"Unknown workload preset {preset_key!r}; choose from {sorted(REFERENCE_WORKLOADS)}")
    base = REFERENCE_WORKLOADS[preset_key]
    data = asdict(base)
    if ctx_override is not None:
        data["ctx_size"] = int(ctx_override)
    data["parallel_slots"] = max(1, int(parallel_slots))
    if draft_kind_override != "auto":
        data["draft_kind"] = draft_kind_override
        if draft_kind_override == "none":
            data["draft_weight_mib"] = 0.0
            data["draft_kv_mib"] = 0.0
    wl = WorkloadSpec(**data)
    has_sh = PRESET_HAS_SHARED_EXPERT.get(preset_key, False)
    if shared_expert_override == "yes":
        has_sh = True
    elif shared_expert_override == "no":
        has_sh = False
    sh_frac = PRESET_SHEXP_SHARE_OF_SHARED.get(preset_key, 0.16 if has_sh else 0.0)
    return ModelGeometry(
        workload=wl,
        has_shared_expert=has_sh,
        shared_expert_mib=round(wl.shared_weight_mib * sh_frac, 4) if has_sh else 0.0,
        preset_key=preset_key,
        router_f32_required=bool("gemma4" in wl.architecture.lower() and wl.is_sparse_moe),
    )


# ---------------------------------------------------------------------------
# 2. Alpha(H_sem) Control Law & MRC Loader
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AlphaEntropyCurve:
    calibrated: bool = False
    mode: str = "uncalibrated"
    beta_0: float = 2.10
    beta_1: float = -1.65
    scalar_alpha: float | None = None
    pos_decay: tuple[float, ...] = ()
    t_dr_fixed_ms: float | None = None
    c_dr_ms: float | None = None

    def alpha_at(self, h_sem: float) -> float:
        if self.scalar_alpha is not None:
            return _clamp(self.scalar_alpha, 0.0, 0.9999)
        return _clamp(_sigmoid(self.beta_0 + self.beta_1 * float(h_sem)), 0.0, 0.9999)

    def survival_curve(self, h_sem: float, k: int) -> list[float]:
        a = self.alpha_at(h_sem)
        out: list[float] = []
        prod = 1.0
        for j in range(max(0, int(k))):
            fac = self.pos_decay[j] if j < len(self.pos_decay) else 1.0
            prod *= _clamp(a * fac, 0.0, 0.9999)
            out.append(prod)
        return out

    def expected_accepted(self, h_sem: float, k: int) -> float:
        return 1.0 + sum(self.survival_curve(h_sem, k))


def load_alpha_curve(alpha_curve_arg: str | Path | None, alpha_scalar: float | None) -> AlphaEntropyCurve:
    if alpha_curve_arg is not None:
        s = str(alpha_curve_arg).strip()
        p = Path(s)
        if p.exists() and p.is_file():
            raw = json.loads(p.read_text(encoding="utf-8"))
            b0 = float(raw.get("beta_0", raw.get("beta0", 2.10)))
            b1 = float(raw.get("beta_1", raw.get("beta1", -1.65)))
            pd = tuple(float(x) for x in (raw.get("pos_decay") or ()))
            t_fix = float(raw["t_dr_fixed_ms"]) if raw.get("t_dr_fixed_ms") is not None else None
            c_dr = float(raw["c_dr_ms"]) if raw.get("c_dr_ms") is not None else None
            return AlphaEntropyCurve(True, "exp3a_json", b0, b1, None, pd, t_fix, c_dr)
        if "," in s:
            parts = [float(x.strip()) for x in s.split(",", 1)]
            return AlphaEntropyCurve(True, "inline_logistic", parts[0], parts[1])
        raise ValueError(f"Invalid --alpha-curve {s!r}: pass JSON file path or 'beta0,beta1'")
    if alpha_scalar is not None:
        return AlphaEntropyCurve(True, "scalar_alpha", scalar_alpha=_clamp(float(alpha_scalar), 0.0, 0.9999))
    return AlphaEntropyCurve(False, "uncalibrated_reference_curve")


def _power_law_mrc(gamma: float, label: str) -> EmpiricalMRC:
    pts = [(0.0, 0.0)]
    for i in range(1, 21):
        f = i / 20.0
        pts.append((f, round(min(1.0, f ** float(gamma)), 5)))
    return EmpiricalMRC.from_points(pts, label=label)


def _match_exp2_model_entry(models_d: dict[str, Any], geom: ModelGeometry) -> tuple[str | None, dict[str, Any] | None]:
    """Match a model entry in Stage 2A Exp 2 mrc_curves.json by exact, short-ID, or normalized family key."""
    for key in (geom.preset_key, geom.workload.model_name, geom.workload.architecture):
        if key and key in models_d and isinstance(models_d[key], dict):
            return (str(key), models_d[key])

    arch_low = geom.workload.architecture.lower()
    norm_id = re.sub(r"[^a-z0-9]+", "", f"{geom.preset_key or ''} {geom.workload.model_name} {arch_low}".lower())
    family_aliases: list[tuple[bool, tuple[str, ...]]] = [
        ("qwen36" in norm_id or "qwen35moe" in norm_id, ("qwen36", "qwen3635ba3b", "qwen35moe")),
        (
            (arch_low == "gemma4" and geom.workload.is_sparse_moe)
            or ("gemma4" in norm_id and "26b" in norm_id)
            or "gemma4moe" in norm_id,
            ("gemma426b", "gemma426ba4b", "gemma4moe"),
        ),
        (
            "lfm2moe" in norm_id
            or ("lfm25" in norm_id and geom.workload.is_sparse_moe)
            or ("lfm24b" in norm_id and geom.workload.is_sparse_moe),
            ("lfm2524b", "lfm2524ba2b", "lfm24b", "lfm2moe"),
        ),
        (
            "inkling2" in norm_id or ("inkling" in norm_id and geom.workload.is_sparse_moe),
            ("inkling2", "inkling2mini256k", "inkling2loop"),
        ),
    ]
    norm_to_orig = {re.sub(r"[^a-z0-9]+", "", str(k).lower()): (str(k), v) for k, v in models_d.items() if isinstance(v, dict)}
    for matched, aliases in family_aliases:
        if not matched:
            continue
        for al in aliases:
            if al in norm_to_orig:
                return norm_to_orig[al]
    for nk, (orig_k, val) in norm_to_orig.items():
        if nk and (nk in norm_id or norm_id in nk):
            return (orig_k, val)
    return (None, None)


def load_mrc_source(
    mrc_path: str | Path | None,
    geom: ModelGeometry,
) -> tuple[EmpiricalMRC | None, bool, str, float]:
    """Load EmpiricalMRC from JSON curves, MCT1 trace, JSON heatmap, or calibrated Stage 2A defaults."""
    if mrc_path is not None:
        p = Path(mrc_path)
        raw_head = p.read_bytes()[:4]
        if raw_head == b"MCT1":
            mct = parse_mct1_trace(p)
            mrc = EmpiricalMRC.from_trace(mct["trace"], max(1, mct["total_distinct_experts"]), label=f"mct1:{p.stem}")
            slots = max(8, int(round(0.25 * max(8, mct["total_distinct_experts"]))))
            r_lru = replay_moe_trace(mct["trace"], capacity_slots=slots, policy="lru")
            r_cus = replay_moe_trace(mct["trace"], capacity_slots=slots, policy="cusum_guard")
            delta_w4 = max(0.0, float(r_cus["hit_rate"]) - float(r_lru["hit_rate"]))
            return (mrc, True, "mct1_trace", round(delta_w4, 4))
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "entries" in raw:
            entries = sorted(raw["entries"], key=lambda e: int(e.get("count", 0)), reverse=True)
            tot = max(1, sum(int(e.get("count", 0)) for e in entries))
            n_tot = max(len(entries), max(1, geom.workload.expert_count * geom.workload.n_layers))
            cum = 0
            pts: list[tuple[float, float]] = [(0.0, 0.0)]
            for idx, ent in enumerate(entries, start=1):
                cum += int(ent.get("count", 0))
                if idx == len(entries) or idx % max(1, len(entries) // 20) == 0:
                    pts.append((min(1.0, idx / float(n_tot)), min(1.0, cum / float(tot))))
            return (EmpiricalMRC.from_points(pts, label="heatmap_v1"), True, "heatmap_v1_json", 0.0)
        if isinstance(raw, dict):
            # Stage 2A Exp 2 mrc_curves.json: match short-ID/normalized key and parse
            # pure_domain_aggregate.{w4_s3fifo|baseline_classlru}.curve (or fitted_power_exponent fallback),
            # while remaining backwards-compatible with simple {"points": ...} / {"gamma": ...} files.
            models_d = raw.get("models") if isinstance(raw.get("models"), dict) else raw
            matched_key, cand = _match_exp2_model_entry(models_d, geom)
            if cand is None:
                cand = raw
            pda = cand.get("pure_domain_aggregate") if isinstance(cand.get("pure_domain_aggregate"), dict) else None
            if pda is not None:
                for pol in ("w4_s3fifo", "baseline_classlru"):
                    pol_d = pda.get(pol)
                    if not isinstance(pol_d, dict):
                        continue
                    curve = pol_d.get("curve")
                    if isinstance(curve, list) and curve:
                        pts_c: list[tuple[float, float]] = [(0.0, 0.0)]
                        for row in curve:
                            if isinstance(row, dict) and "cap_frac" in row:
                                hr = row.get("steady_hit_rate", row.get("hit_rate"))
                                if hr is not None:
                                    pts_c.append((_clamp(float(row["cap_frac"]), 0.0, 1.0), _clamp(float(hr), 0.0, 1.0)))
                        if len(pts_c) > 1:
                            pts_c.sort(key=lambda xy: xy[0])
                            if pts_c[-1][0] < 1.0:
                                pts_c.append((1.0, 1.0))
                            tag = f"{matched_key or 'model'}:{pol}"
                            return (EmpiricalMRC.from_points(pts_c, label=f"exp2_mrc:{tag}"), True, f"exp2_mrc_json:{tag}", 0.0)
                    lpc = pol_d.get("legacy_pow055_comparison")
                    if isinstance(lpc, dict) and lpc.get("fitted_power_exponent") is not None:
                        g = float(lpc["fitted_power_exponent"])
                        tag = f"{matched_key or 'model'}:{pol}"
                        return (_power_law_mrc(g, f"exp2_gamma:{tag}:{g:.3f}"), True, f"exp2_gamma_json:{tag}:{g:.3f}", 0.0)
            if "points" in cand and isinstance(cand["points"], list):
                pts_j = [(float(pt[0]), float(pt[1])) for pt in cand["points"]]
                return (EmpiricalMRC.from_points(pts_j, label="exp2_mrc_points"), True, "exp2_mrc_json", 0.0)
            if "gamma" in cand:
                g = float(cand["gamma"])
                return (_power_law_mrc(g, f"exp2_gamma_{g:.3f}"), True, f"exp2_gamma_{g:.3f}", 0.0)

    # Calibrated Stage 2A Exp 2 model defaults (standardized on w4_s3fifo: qwen36=0.246, inkling2=0.283, gemma4-26b=0.319, lfm25-24b=0.402)
    for key in (geom.preset_key, geom.workload.architecture.lower()):
        if key and key in EMPIRICAL_STAGE2A_MRC_GAMMA:
            g = EMPIRICAL_STAGE2A_MRC_GAMMA[key]
            return (_power_law_mrc(g, f"stage2a_exp2_w4_gamma_{g:.3f}"), True, f"stage2a_exp2_w4_gamma_{g:.3f}", 0.0)
    # Normalized case-insensitive match on GGUF general.name / architecture (including real gemma4 MoE)
    arch_low = geom.workload.architecture.lower()
    norm_id = re.sub(r"[^a-z0-9]+", "", f"{geom.workload.model_name} {arch_low}".lower())
    if (arch_low == "gemma4" and geom.workload.is_sparse_moe) or ("gemma4" in norm_id and "26b" in norm_id) or "gemma4moe" in norm_id:
        g = 0.319
        return (_power_law_mrc(g, f"stage2a_exp2_w4_gamma_{g:.3f}"), True, f"stage2a_exp2_w4_gamma_{g:.3f}", 0.0)
    if "qwen36" in norm_id or "qwen35moe" in norm_id:
        g = 0.246
        return (_power_law_mrc(g, f"stage2a_exp2_w4_gamma_{g:.3f}"), True, f"stage2a_exp2_w4_gamma_{g:.3f}", 0.0)
    if "inkling2" in norm_id or ("inkling" in norm_id and geom.workload.is_sparse_moe):
        g = 0.283
        return (_power_law_mrc(g, f"stage2a_exp2_w4_gamma_{g:.3f}"), True, f"stage2a_exp2_w4_gamma_{g:.3f}", 0.0)
    if "lfm2moe" in norm_id or ("lfm25" in norm_id and geom.workload.is_sparse_moe) or ("lfm24b" in norm_id and geom.workload.is_sparse_moe):
        g = 0.402
        return (_power_law_mrc(g, f"stage2a_exp2_w4_gamma_{g:.3f}"), True, f"stage2a_exp2_w4_gamma_{g:.3f}", 0.0)

    return (None, False, "uncalibrated_linear_floor", 0.0)


# ---------------------------------------------------------------------------
# 3. Coupled Candidate Evaluator & Hard Feasibility Constraints (10.2 - 10.3)
# ---------------------------------------------------------------------------


def _eval_mrc_hit(
    m_cache_mib: float,
    expert_weight_mib: float,
    rho_exp: float,
    mrc: EmpiricalMRC | None,
    delta_h_w4: float,
) -> float:
    if expert_weight_mib <= 0.0 or m_cache_mib <= 0.0:
        return 0.0
    f_eff = _clamp((m_cache_mib / expert_weight_mib) / max(1.0, rho_exp), 0.0, 1.0)
    base_h = mrc.predict_hit_rate(f_eff) if mrc is not None else f_eff
    return _clamp(base_h + max(0.0, delta_h_w4), 0.0, 1.0)


def _draft_step_ms(
    wl: WorkloadSpec,
    silicon: SiliconModel,
    k: int,
    alpha_curve: AlphaEntropyCurve,
) -> float:
    if k <= 0 or wl.draft_kind == "none":
        return 0.0
    if wl.draft_kind in ("draft-dflash2", "draft-dspark"):
        if alpha_curve.t_dr_fixed_ms is not None and alpha_curve.c_dr_ms is not None:
            return max(0.05, alpha_curve.t_dr_fixed_ms + alpha_curve.c_dr_ms * float(k))
        d_mib = max(40.0, wl.draft_weight_mib + wl.draft_kv_mib)
        t_one = (d_mib * 1024.0 * 1024.0 / 1e9) / max(0.5, silicon.bw_gpu_gbps) * 1e3
        return 0.55 * t_one + 0.18 * t_one * float(k)
    if wl.draft_kind == "ngram-suffix":
        return 0.05 * float(k)
    d_mib = max(25.0, wl.draft_weight_mib + wl.draft_kv_mib)
    t_step = (d_mib * 1024.0 * 1024.0 / 1e9) / max(0.5, silicon.bw_gpu_gbps) * 1e3
    return t_step * float(k)


def _sustained_silicon(silicon: SiliconModel, raw_silicon: dict[str, Any], horizon_sec: float) -> tuple[SiliconModel, str]:
    der = raw_silicon.get("derived") or {}
    therm = der.get("thermal_coupling") or {}
    pl1_win = float((therm.get("rapl_constraints") or {}).get("pl1_time_window_s") or 28.0)
    if silicon.shared_tdp_detected and horizon_sec > pl1_win:
        eff = SiliconModel(
            **{
                **asdict(silicon),
                "bw_cpu_gbps": max(0.5, silicon.bw_cpu_gbps * _clamp(silicon.cpu_clock_ret_both, 0.5, 1.0)),
                "bw_gpu_gbps": max(0.5, silicon.bw_gpu_gbps * _clamp(silicon.gpu_clock_ret_both, 0.5, 1.0)),
            }
        )
        return (eff, "PL1_SUSTAINED_DERATED")
    return (silicon, "PL1_SAFE")


def _probe6_has_hard_thermal_fault(raw_silicon: dict[str, Any]) -> bool:
    der_therm = (raw_silicon.get("derived") or {}).get("thermal_coupling") or {}
    both_der = (der_therm.get("phases_nvml") or {}).get("both") or {}
    if both_der and bool(both_der.get("hard_fault_detected", False)):
        return True
    p6 = raw_silicon.get("probe6_thermal_coupling") or {}
    both = (p6.get("phases") or {}).get("both") or {}
    nv = both.get("nvml_throttle") or {}
    return bool(nv.get("hard_fault_detected", False))


def evaluate_candidate_theta(
    *,
    silicon: SiliconModel,
    raw_silicon: dict[str, Any],
    geom: ModelGeometry,
    placement: str,
    kv_dtype: str,
    flash_attn: bool,
    moe_cache_mib: float,
    moe_cache_cpu_share: float,
    overlap_mode: str,
    w4_profile: dict[str, Any],
    ubatch: int,
    k_draft: int,
    h_sem: float,
    alpha_curve: AlphaEntropyCurve,
    mrc: EmpiricalMRC | None,
    delta_h_w4: float,
    vram_budget_mib: float,
    host_usable_cap_mib: float,
    runtime_overhead_mib: float,
    horizon_sec: float = 60.0,
    kld_audit: dict[str, Any] | None = None,
    total_vram_mib: float | None = None,
    desktop_vram_mib: float = 0.0,
    graph_vram_floor_mib: float = 144.0,
    verify_batch_scratch_mib: float | None = None,
    avoid_graph_cliff: bool = True,
    quant_type: str | None = None,
    use_instruction_roofline: bool = True,
    layer_dims: Sequence[Any] | None = None,
    apply_tail_wave: bool = True,
) -> dict[str, Any]:
    """Evaluate one candidate theta under hard constraints + coupled L4..L0 physics."""
    wl = geom.workload
    reasons: list[str] = []

    # Constraint 3: Quality Lossless Gate (KLD <= 1e-4)
    if kv_dtype not in ("f16", "q8_0"):
        reasons.append(f"lossy_kv_dtype:{kv_dtype}")
    if kv_dtype == "q8_0" and not flash_attn:
        reasons.append("q8_0_kv_requires_flash_attn")
    if kld_audit is not None:
        recs = kld_audit.get("configs") if isinstance(kld_audit.get("configs"), list) else [kld_audit]
        for rec in recs:
            if not isinstance(rec, dict):
                continue
            r_kv = rec.get("kv_dtype")
            r_ub = rec.get("ubatch")
            r_fa = rec.get("flash_attn")
            if (r_kv is None or r_kv == kv_dtype) and (r_ub is None or int(r_ub) == int(ubatch)) and (r_fa is None or bool(r_fa) == bool(flash_attn)):
                if float(rec.get("mean_kld", 0.0)) > 1e-4:
                    reasons.append(f"kld_exceeds_1e-4:{rec.get('mean_kld')}")
                if rec.get("same_top_p_pct") is not None and float(rec["same_top_p_pct"]) <= 99.5:
                    reasons.append(f"top_p_below_99.5:{rec.get('same_top_p_pct')}")

    # Placement & Overlap structural validity
    if overlap_mode == "shared_expert_parallel" and not geom.has_shared_expert:
        reasons.append("shared_expert_parallel_without_shared_expert")
    if placement == "hybrid_moe_cache" and not wl.is_sparse_moe:
        reasons.append("hybrid_moe_cache_on_dense_model")
    if placement == "full_gpu" and vram_budget_mib <= 0.0:
        reasons.append("no_gpu_vram_for_full_gpu")

    # Constraint 4: Thermal hard fault rejection for simultaneous dual-domain overlap
    if overlap_mode != "serial" and _probe6_has_hard_thermal_fault(raw_silicon):
        reasons.append("probe6_hard_thermal_fault_0xE0")

    # Memory footprint accounting
    kv_mib = wl.estimate_kv_mib(kv_dtype)
    draft_mib = (wl.draft_weight_mib + wl.draft_kv_mib) if (wl.draft_kind != "none" and placement != "cpu_only") else 0.0
    replay_sav = min(180.0, wl.n_recurrent_layers * 5.2) if wl.n_recurrent_layers > 0 else 0.0
    eff_ovh = max(128.0, runtime_overhead_mib - 0.5 * replay_sav) if placement != "cpu_only" else 0.0

    kv_on_gpu = placement != "cpu_only"
    if placement == "full_gpu":
        t0_w = wl.shared_weight_mib + wl.expert_weight_mib
        t1_w = wl.token_embd_mib
        t0_kv = kv_mib
        eff_cache = 0.0
    elif placement == "hybrid_moe_cache":
        t0_w = wl.shared_weight_mib
        t1_w = wl.expert_weight_mib + wl.token_embd_mib
        if (t0_w + kv_mib + draft_mib + eff_ovh) <= vram_budget_mib:
            t0_kv = kv_mib
        elif wl.has_iswa and (t0_w + wl.estimate_kv_mib(kv_dtype, include_global=False, include_swa=True) + draft_mib + eff_ovh) <= vram_budget_mib:
            t0_kv = wl.estimate_kv_mib(kv_dtype, include_global=False, include_swa=True)
        else:
            t0_kv = 0.0
            kv_on_gpu = False
        eff_cache = max(0.0, float(moe_cache_mib))
    elif placement == "hybrid_layer_split":
        avail_w = max(0.0, vram_budget_mib - draft_mib - eff_ovh - kv_mib)
        t0_w = min(wl.shared_weight_mib + wl.expert_weight_mib, avail_w)
        t1_w = max(0.0, wl.total_weight_mib - t0_w)
        t0_kv = kv_mib if avail_w > 0.0 else 0.0
        kv_on_gpu = t0_kv > 0.0
        eff_cache = 0.0
    else:  # cpu_only
        t0_w = 0.0
        t1_w = wl.total_weight_mib
        t0_kv = 0.0
        kv_on_gpu = False
        eff_cache = 0.0

    peak_vram = round(t0_w + t0_kv + draft_mib + eff_cache + eff_ovh, 2) if placement != "cpu_only" else 0.0
    t1_kv = max(0.0, kv_mib - t0_kv)
    if silicon.is_uma:
        peak_host = round(wl.total_weight_mib + kv_mib + draft_mib + runtime_overhead_mib, 2)
    else:
        peak_host = round(t1_w + t1_kv + 384.0, 2)

    # Constraint 1: VRAM budget
    if placement != "cpu_only" and peak_vram > vram_budget_mib + 0.5:
        reasons.append(f"vram_exceeds_cap:{peak_vram:.1f}>{vram_budget_mib:.1f}")
    # Constraint 2: Zero Swap (VmSwap == 0)
    if peak_host > host_usable_cap_mib + 0.5:
        reasons.append(f"host_ram_exceeds_cap:{peak_host:.1f}>{host_usable_cap_mib:.1f}")

    if reasons:
        return {"feasible": False, "reject_reasons": reasons}

    # Coupled L4 -> L3 -> L2 -> L0 physics
    sil_eff, therm_regime = _sustained_silicon(silicon, raw_silicon, horizon_sec)
    b_ver = max(1, int(k_draft) + 1)
    loop_m = wl.effective_loop_multiplier
    mib = 1024.0 * 1024.0
    s_exp_bytes = geom.expert_mib_each * mib

    if wl.is_sparse_moe:
        e_act = expected_unique_experts_cc(wl.expert_count, wl.experts_active, b_ver, wl.routing_correlation_gamma)
        rho_exp = e_act / float(max(1, wl.experts_active))
    else:
        e_act, rho_exp = 0.0, 1.0

    # Hard eff_max_batch = 8 cliff (src/llama-moe-cache.cpp:1324)
    w4_on = bool(w4_profile.get("guard_enabled", True))
    admit_margin = float(w4_profile.get("admit_margin", 1.0))
    w4_phys = compute_moe_admission_margin(
        sil_eff,
        max(0.25, geom.expert_mib_each) * mib,
        async_hide_frac=0.95 if moe_cache_cpu_share > 0.0 else 0.0,
    )
    if placement == "full_gpu":
        h_eff = 1.0 if wl.is_sparse_moe else 0.0
    elif placement == "hybrid_moe_cache":
        if b_ver > 8 or ubatch > 8:
            h_eff = 0.0
        else:
            h_eff = _eval_mrc_hit(eff_cache, wl.expert_weight_mib, rho_exp, mrc, delta_h_w4 if w4_on else 0.0)
            if w4_on and h_eff > 0.0:
                # Over-strict admission above physical break-even delays admitting genuinely hot experts
                over_strict = max(0.0, admit_margin - float(w4_phys["admit_margin"]))
                if over_strict > 1e-6:
                    h_eff = max(0.0, h_eff - min(0.03, 0.015 * over_strict))
    else:
        h_eff = 0.0
    miss_rate = max(0.0, 1.0 - h_eff)

    rmin = compute_r_min(
        expert_mib=max(0.25, geom.expert_mib_each),
        bw_cpu_gbps=sil_eff.bw_cpu_gbps,
        bw_gpu_gbps=sil_eff.bw_gpu_gbps,
        alpha_us=sil_eff.alpha_us,
        beta_h2d_gbps=sil_eff.beta_h2d_gbps,
        k_cpu_dma=sil_eff.k_cpu_dma,
        k_dma_cpu=sil_eff.k_dma_cpu,
        async_hide_frac=0.95 if moe_cache_cpu_share > 0.0 else 0.0,
        bw_cpu_knee_gbps=sil_eff.bw_cpu_knee_gbps,
    )
    # Admission probability p_admit decreases when W4 guard enforces R_min^eff
    p_admit = _clamp(1.0 / max(1.0, rmin.r_min_eff * admit_margin), 0.05, 0.55) if w4_on else 1.0

    # Active bytes per tier
    kv_act = wl.estimate_active_kv_bytes(kv_dtype)
    kv_gpu_b = kv_act if kv_on_gpu else 0.0
    kv_cpu_b = kv_act - kv_gpu_b
    shared_all_b = wl.shared_weight_mib * mib * loop_m
    shexp_b = geom.shared_expert_mib * mib * loop_m
    shared_attn_b = max(0.0, shared_all_b - shexp_b)
    routed_total_b = e_act * float(wl.n_layers) * s_exp_bytes * loop_m if wl.is_sparse_moe else 0.0

    if placement == "full_gpu":
        gpu_bytes = shared_all_b + routed_total_b + kv_act
        cpu_bytes = 0.0
        dma_upload_bytes = 0.0
        n_dma_uploads = 0
        defer_dma = True
        n_splits = 0
    elif placement == "cpu_only":
        gpu_bytes = 0.0
        cpu_bytes = shared_all_b + routed_total_b + kv_act
        dma_upload_bytes = 0.0
        n_dma_uploads = 0
        defer_dma = True
        n_splits = 0
    elif placement == "hybrid_layer_split":
        f0 = _clamp(t0_w / max(1e-6, wl.shared_weight_mib + wl.expert_weight_mib), 0.0, 1.0)
        gpu_bytes = f0 * (shared_all_b + routed_total_b) + kv_gpu_b
        cpu_bytes = (1.0 - f0) * (shared_all_b + routed_total_b) + kv_cpu_b
        dma_upload_bytes = 0.0
        n_dma_uploads = 0
        defer_dma = True
        n_splits = 2
    else:  # hybrid_moe_cache
        if moe_cache_cpu_share > 0.0:
            gpu_bytes = shared_attn_b + shexp_b + kv_gpu_b + h_eff * routed_total_b
            cpu_bytes = miss_rate * routed_total_b + kv_cpu_b
            dma_upload_bytes = (1.0 - moe_cache_cpu_share) * miss_rate * routed_total_b * p_admit
            n_dma_uploads = int(round(max(1.0, dma_upload_bytes / max(1.0, s_exp_bytes)))) if dma_upload_bytes > 0.0 else 0
            defer_dma = True
        else:
            gpu_bytes = shared_attn_b + shexp_b + kv_gpu_b + routed_total_b
            cpu_bytes = kv_cpu_b
            dma_upload_bytes = miss_rate * routed_total_b
            n_dma_uploads = int(round(max(1.0, dma_upload_bytes / max(1.0, s_exp_bytes)))) if dma_upload_bytes > 0.0 else 0
            defer_dma = False
        n_splits = int(round(wl.n_layers * loop_m * 2))

    # Theorem-1 Overlap Auto-Gating (Section 10.2)
    t_cpu_miss_us = (cpu_bytes / 1e9) / max(0.1, sil_eff.bw_cpu_gbps) * 1e6
    t_gpu_hits_us = ((h_eff * routed_total_b) / 1e9) / max(0.1, sil_eff.bw_gpu_gbps) * 1e6 if placement == "hybrid_moe_cache" else 0.0
    t_gpu_shexp_us = (shexp_b / 1e9) / max(0.1, sil_eff.bw_gpu_gbps) * 1e6
    if overlap_mode == "shared_expert_parallel":
        d_gpu_shadow = t_gpu_hits_us + t_gpu_shexp_us
    elif overlap_mode == "intra_gpu_cpu":
        # intra_gpu_cpu overlaps cached GPU hits only (shared expert remains serialized!);
        # Stage 2A Exp 1 T4 pure-MoE A/B proved pure-MoE shadow fraction is <= 0.03 (not 0.25).
        d_gpu_shadow = t_gpu_hits_us if geom.has_shared_expert else (0.03 * t_gpu_hits_us)
    else:
        d_gpu_shadow = 0.0

    # Sync + IMC contention + TDP tax for intra-layer overlap across all effective MoE passes
    eff_passes = float(wl.n_layers) * loop_m
    g_split_sync = eff_passes * (sil_eff.alpha_us + sil_eff.t_sync_us + sil_eff.d2h_flag_us) if overlap_mode != "serial" else 0.0
    k_cd = _clamp(sil_eff.k_cpu_dma, 0.1, 1.0)
    # Concurrent GPU+CPU split introduces IMC/PCIe cross-traffic contention tax when k_cd < 1
    ovl_cont_tax = (
        min(d_gpu_shadow, t_cpu_miss_us) * (1.0 - k_cd) * (0.45 if not geom.has_shared_expert else 0.12)
        if (overlap_mode != "serial" and not sil_eff.is_uma)
        else 0.0
    )
    ovl_tdp_tax = (
        min(d_gpu_shadow, t_cpu_miss_us) * max(0.0, 1.0 - min(sil_eff.cpu_clock_ret_both, sil_eff.gpu_clock_ret_both))
        if (overlap_mode != "serial" and sil_eff.shared_tdp_detected)
        else 0.0
    )
    thm1 = evaluate_overlap_theorem1(
        d_x_us=d_gpu_shadow,
        d_y_shadow_us=t_cpu_miss_us,
        delta_cont_us=ovl_cont_tax,
        delta_tdp_us=ovl_tdp_tax,
        g_async_us=g_split_sync,
    )
    # Effective step prediction (System Model v3.4: B_k20 barrier, FLOPS roofline, S1b copy_wgt cliff,
    # partial shadow, and M3 144 MiB CUDA-Graph skip_low_vram cliff awareness)
    n_gpu_launches = wl.n_layers * (12 if placement != "cpu_only" else 0)
    pcie_act_bytes = float(n_splits) * float(b_ver) * float(wl.d_model) * 4.0
    use_graph = placement == "full_gpu" or (avoid_graph_cliff and placement == "hybrid_moe_cache" and not silicon.is_uma)
    eff_total_vram_mib: float | None = None
    eff_free_vram_mib: float | None = None
    eff_verify_scratch_mib = 0.0
    if avoid_graph_cliff and placement != "cpu_only" and not silicon.is_uma:
        raw_tot = float((raw_silicon.get("gpu_device") or {}).get("vram_total_mib") or 0.0)
        if total_vram_mib is not None and float(total_vram_mib) > 0.0:
            eff_total_vram_mib = float(total_vram_mib)
        elif raw_tot > 0.0:
            eff_total_vram_mib = max(float(vram_budget_mib), raw_tot)
        else:
            eff_total_vram_mib = float(vram_budget_mib)
        eff_free_vram_mib = eff_total_vram_mib - peak_vram - max(0.0, float(desktop_vram_mib))
        if verify_batch_scratch_mib is not None:
            eff_verify_scratch_mib = max(0.0, float(verify_batch_scratch_mib))
        else:
            # Verify-batch activation + CUDA-Graph capture transient scratch (~8 MiB * B for B >= 2)
            eff_verify_scratch_mib = round(8.0 * float(b_ver), 1) if b_ver >= 2 else 0.0

    gpu_w_bytes = max(0.0, gpu_bytes - kv_gpu_b)
    if wl.is_sparse_moe and e_act > 0.0 and gpu_w_bytes > 0.0:
        routed_gpu_b = max(0.0, gpu_w_bytes - shared_all_b)
        b_eff_exp = (float(b_ver) * float(max(1, wl.experts_active))) / max(1.0, e_act)
        b_eff_c = (min(shared_all_b, gpu_w_bytes) * float(b_ver) + routed_gpu_b * b_eff_exp) / max(1.0, gpu_w_bytes)
    else:
        b_eff_c = float(b_ver)

    if placement == "hybrid_moe_cache" and cpu_bytes > 0.0:
        n_cpu_moe_splits = int(round(wl.n_layers * loop_m))
    elif placement in ("cpu_only", "hybrid_layer_split") and cpu_bytes > 0.0:
        n_cpu_moe_splits = int(round(wl.n_layers * loop_m * 2))
    else:
        n_cpu_moe_splits = 0
    stage_wgt_bytes = 0.0
    n_wgt_stages = 0
    stage_pinned = True
    if placement == "hybrid_moe_cache" and (b_ver > 8 or ubatch > 8):
        # S1b copy_wgt PCIe cliff when eff_max_batch=8 is exceeded (uncached pageable mmap staging)
        stage_wgt_bytes = routed_total_b if ubatch > 8 else max(0.0, (1.0 - moe_cache_cpu_share) * routed_total_b)
        n_wgt_stages = int(round(wl.n_layers * loop_m))
        stage_pinned = False

    t_gpu_raw_us = (max(0.0, gpu_bytes) / 1e9) / max(0.1, sil_eff.bw_gpu_gbps) * 1e6
    sh_ovl_frac = _clamp(d_gpu_shadow / max(1.0, t_gpu_raw_us), 0.0, 1.0) if overlap_mode != "serial" else 0.0
    eff_quant = quant_type if quant_type is not None else (wl.weight_dtype if use_instruction_roofline else None)
    eff_layer_dims = layer_dims if layer_dims is not None else (geom.layer_dims if geom.layer_dims else None)
    eff_apply_tw = bool(apply_tail_wave and eff_layer_dims)
    hyb = predict_hybrid_step(
        sil_eff,
        gpu_bytes=gpu_bytes,
        gpu_weight_bytes=gpu_w_bytes,
        b_eff_compute=b_eff_c,
        cpu_bytes=cpu_bytes,
        pcie_act_bytes=pcie_act_bytes,
        n_pcie_xfers=n_splits,
        dma_upload_bytes=dma_upload_bytes,
        n_dma_uploads=n_dma_uploads,
        n_gpu_launches=n_gpu_launches,
        n_cpu_splits=n_cpu_moe_splits,
        batch_size=b_ver,
        stage_wgt_bytes=stage_wgt_bytes,
        n_wgt_stages=n_wgt_stages,
        stage_pinned=stage_pinned,
        gpu_overlap_shadow_frac=sh_ovl_frac,
        use_cuda_graph=use_graph,
        overlap_gpu_cpu=(overlap_mode != "serial"),
        defer_dma_after_cpu=defer_dma,
        quant_type=eff_quant,
        use_instruction_roofline=bool(use_instruction_roofline),
        free_vram_mib=eff_free_vram_mib,
        graph_vram_floor_mib=graph_vram_floor_mib,
        verify_batch_scratch_mib=eff_verify_scratch_mib,
        layer_dims=eff_layer_dims,
        apply_tail_wave=eff_apply_tw,
    )
    t_sync_extra_us = (
        float(n_splits) * (sil_eff.d2h_flag_us if not sil_eff.is_uma else 0.0)
        if n_cpu_moe_splits < 2
        else 0.0
    )
    t_ver_serial_us = float(hyb["serial_us"]) + t_sync_extra_us
    if overlap_mode == "serial":
        t_ver_us = t_ver_serial_us
    else:
        # Subtract Theorem-1 net gain (if negative, overlap is genuinely slower than serial!)
        t_ver_us = max(float(hyb["overlapped_us"]), t_ver_serial_us - float(thm1["net_gain_us"]))

    t_draft_ms = _draft_step_ms(wl, sil_eff, k_draft, alpha_curve)
    e_tau = alpha_curve.expected_accepted(h_sem, k_draft) if k_draft > 0 else 1.0
    step_ms = t_draft_ms + (t_ver_us / 1000.0)
    tpot_ms = step_ms / max(1.0, e_tau)

    return {
        "feasible": True,
        "placement": placement,
        "kv_dtype": kv_dtype,
        "flash_attn": flash_attn,
        "kv_location": "gpu" if kv_on_gpu else "ddr4",
        "moe_cache_mib": round(eff_cache, 1),
        "moe_cache_cpu_share": moe_cache_cpu_share,
        "overlap_mode": overlap_mode,
        "w4_profile": w4_profile,
        "ubatch": ubatch,
        "k_draft": k_draft,
        "e_act": round(e_act, 3),
        "h_eff": round(h_eff, 4),
        "r_min_eff": rmin.r_min_eff,
        "thm1": thm1,
        "t_copy_wgt_ms": round(float(hyb["t_copy_wgt_us"]) / 1000.0, 3),
        "t_draft_ms": round(t_draft_ms, 3),
        "t_verify_ms": round(t_ver_us / 1000.0, 3),
        "step_ms": round(step_ms, 3),
        "e_tau": round(e_tau, 4),
        "tpot_ms": round(tpot_ms, 4),
        "tok_s": round(1000.0 / max(1e-6, tpot_ms), 2),
        "graph_cliff_active": bool(hyb["graph_cliff_active"]),
        "skip_low_vram_penalty_us": float(hyb["skip_low_vram_penalty_us"]),
        "recommended_mc_trim_mib": float(hyb["recommended_mc_trim_mib"]),
        "eta_gpu_mem": float(hyb["eta_gpu_mem"]),
        "eta_source": str(hyb["eta_source"]),
        "quant_type": hyb["quant_type"],
        "wave_eff_lt": float(hyb["wave_eff_lt"]),
        "tail_wave_applied": bool(hyb["tail_wave_applied"]),
        "constraint_proof": {
            "peak_vram_mib": peak_vram,
            "vram_budget_mib": round(vram_budget_mib, 1),
            "vram_headroom_mib": round(max(0.0, vram_budget_mib - peak_vram), 1),
            "free_vram_mib": round(eff_free_vram_mib, 1) if eff_free_vram_mib is not None else None,
            "verify_batch_scratch_mib": round(eff_verify_scratch_mib, 1),
            "graph_vram_floor_mib": round(float(graph_vram_floor_mib), 1),
            "graph_cliff_active": bool(hyb["graph_cliff_active"]),
            "skip_low_vram_penalty_us": float(hyb["skip_low_vram_penalty_us"]),
            "recommended_mc_trim_mib": float(hyb["recommended_mc_trim_mib"]),
            "peak_host_ram_mib": peak_host,
            "host_usable_cap_mib": round(host_usable_cap_mib, 1),
            "vm_swap_risk_kb": 0,
            "kld_bound": "<= 1e-4 (lossless)",
            "thermal_regime": therm_regime,
        },
    }


# ---------------------------------------------------------------------------
# 4. Two-Stage Exact Solver + Online K*(H_sem) Policy Table + Stage 3 Guard
# ---------------------------------------------------------------------------


def build_online_k_table(
    *,
    best_static: dict[str, Any],
    silicon: SiliconModel,
    raw_silicon: dict[str, Any],
    geom: ModelGeometry,
    alpha_curve: AlphaEntropyCurve,
    mrc: EmpiricalMRC | None,
    delta_h_w4: float,
    vram_budget_mib: float,
    host_usable_cap_mib: float,
    runtime_overhead_mib: float,
    horizon_sec: float,
    kld_audit: dict[str, Any] | None,
    total_vram_mib: float | None = None,
    desktop_vram_mib: float = 0.0,
    graph_vram_floor_mib: float = 144.0,
    avoid_graph_cliff: bool = True,
    quant_type: str | None = None,
    use_instruction_roofline: bool = True,
    layer_dims: Sequence[Any] | None = None,
    apply_tail_wave: bool = True,
) -> list[dict[str, Any]]:
    """Build merged monotone piecewise-constant K*(H_sem) lookup table over [0.0, 3.6] nats."""
    wl = geom.workload
    k_max = 0 if (wl.draft_kind == "none" or best_static["placement"] == "cpu_only") else min(8, max(5, wl.draft_n_max + 2))
    raw_rows: list[dict[str, Any]] = []
    prev_k_cap = k_max
    for idx in range(12):
        h_lo = round(idx * 0.3, 2)
        h_hi = round((idx + 1) * 0.3, 2)
        h_mid = 0.5 * (h_lo + h_hi)
        ev0 = evaluate_candidate_theta(
            silicon=silicon, raw_silicon=raw_silicon, geom=geom,
            placement=best_static["placement"], kv_dtype=best_static["kv_dtype"],
            flash_attn=best_static["flash_attn"], moe_cache_mib=best_static["moe_cache_mib"],
            moe_cache_cpu_share=best_static["moe_cache_cpu_share"],
            overlap_mode=best_static["overlap_mode"], w4_profile=best_static["w4_profile"],
            ubatch=best_static["ubatch"], k_draft=0, h_sem=h_mid,
            alpha_curve=alpha_curve, mrc=mrc, delta_h_w4=delta_h_w4,
            vram_budget_mib=vram_budget_mib, host_usable_cap_mib=host_usable_cap_mib,
            runtime_overhead_mib=runtime_overhead_mib, horizon_sec=horizon_sec, kld_audit=kld_audit,
            total_vram_mib=total_vram_mib, desktop_vram_mib=desktop_vram_mib,
            graph_vram_floor_mib=graph_vram_floor_mib, avoid_graph_cliff=avoid_graph_cliff,
            quant_type=quant_type, use_instruction_roofline=use_instruction_roofline,
            layer_dims=layer_dims, apply_tail_wave=apply_tail_wave,
        )
        best_ev = ev0
        for kk in range(1, prev_k_cap + 1):
            cand = evaluate_candidate_theta(
                silicon=silicon, raw_silicon=raw_silicon, geom=geom,
                placement=best_static["placement"], kv_dtype=best_static["kv_dtype"],
                flash_attn=best_static["flash_attn"], moe_cache_mib=best_static["moe_cache_mib"],
                moe_cache_cpu_share=best_static["moe_cache_cpu_share"],
                overlap_mode=best_static["overlap_mode"], w4_profile=best_static["w4_profile"],
                ubatch=best_static["ubatch"], k_draft=kk, h_sem=h_mid,
                alpha_curve=alpha_curve, mrc=mrc, delta_h_w4=delta_h_w4,
                vram_budget_mib=vram_budget_mib, host_usable_cap_mib=host_usable_cap_mib,
                runtime_overhead_mib=runtime_overhead_mib, horizon_sec=horizon_sec, kld_audit=kld_audit,
                total_vram_mib=total_vram_mib, desktop_vram_mib=desktop_vram_mib,
                graph_vram_floor_mib=graph_vram_floor_mib, avoid_graph_cliff=avoid_graph_cliff,
                quant_type=quant_type, use_instruction_roofline=use_instruction_roofline,
                layer_dims=layer_dims, apply_tail_wave=apply_tail_wave,
            )
            if cand["feasible"] and cand["tpot_ms"] < best_ev["tpot_ms"] - 1e-4:
                best_ev = cand
        chosen_k = int(best_ev["k_draft"])
        prev_k_cap = min(prev_k_cap, chosen_k)  # enforce strict monotonicity in H_sem
        raw_rows.append({
            "h_lo": h_lo,
            "h_hi": h_hi,
            "alpha_mid": round(alpha_curve.alpha_at(h_mid), 3),
            "k_star": chosen_k,
            "e_tau": round(float(best_ev["e_tau"]), 2),
            "pred_tpot_ms": round(float(best_ev["tpot_ms"]), 2),
            "pred_tok_s": round(float(best_ev["tok_s"]), 2),
            "speedup_vs_k0": round(float(ev0["tpot_ms"]) / max(1e-6, float(best_ev["tpot_ms"])), 2),
        })

    # Merge adjacent bins sharing identical k_star
    merged: list[dict[str, Any]] = []
    for row in raw_rows:
        if merged and merged[-1]["k_star"] == row["k_star"]:
            m = merged[-1]
            m["h_hi"] = row["h_hi"]
            m["_rows"].append(row)
        else:
            merged.append({**row, "_rows": [row]})
    out: list[dict[str, Any]] = []
    for m in merged:
        rs = m["_rows"]
        mid_r = rs[len(rs) // 2]
        out.append({
            "h_lo": m["h_lo"],
            "h_hi": m["h_hi"],
            "alpha_mid": mid_r["alpha_mid"],
            "k_star": m["k_star"],
            "e_tau": mid_r["e_tau"],
            "pred_tpot_ms": mid_r["pred_tpot_ms"],
            "pred_tok_s": mid_r["pred_tok_s"],
            "speedup_vs_k0": mid_r["speedup_vs_k0"],
        })
    return out


def solve_coupled_optimum(
    *,
    silicon_path: str | Path | dict[str, Any],
    model_path: str | Path | None = None,
    workload_preset: str | None = None,
    mrc_path: str | Path | None = None,
    trace_path: str | Path | None = None,
    alpha_curve_arg: str | Path | None = None,
    alpha_scalar: float | None = None,
    kld_audit_path: str | Path | dict[str, Any] | None = None,
    vram_budget_mib: float | None = None,
    ctx_override: int | None = None,
    parallel_slots: int = 1,
    horizon_sec: float = 60.0,
    draft_kind: str = "auto",
    shared_expert: str = "auto",
    desktop_vram_mib: float = 0.0,
    graph_vram_floor_mib: float = 144.0,
    avoid_graph_cliff: bool = True,
    quant_type: str | None = None,
    use_instruction_roofline: bool = True,
    layer_dims: Sequence[Any] | None = None,
    apply_tail_wave: bool = True,
) -> dict[str, Any]:
    """Solve Stage 1 static config, Stage 2 online K*(H_sem), and Stage 3 5% residual guard."""
    if isinstance(silicon_path, dict):
        raw_silicon = dict(silicon_path)
    else:
        raw_silicon = json.loads(Path(silicon_path).read_text(encoding="utf-8"))
    val_errs = validate_silicon_profile(raw_silicon)
    if val_errs:
        raise ValueError(f"Invalid silicon_profile.json: {'; '.join(val_errs[:3])}")
    if not raw_silicon.get("derived"):
        raw_silicon["derived"] = fit_silicon_parameters(raw_silicon)
    silicon = SiliconModel.from_silicon_json(raw_silicon)
    vn_prof = profile_from_silicon_json(raw_silicon)

    if model_path is not None:
        geom = read_gguf_model_geometry(model_path, ctx_override=ctx_override, parallel_slots=parallel_slots)
        if draft_kind != "auto":
            geom.workload.draft_kind = draft_kind
        if shared_expert == "yes":
            geom.has_shared_expert = True
            if geom.shared_expert_mib <= 0.0:
                geom.shared_expert_mib = round(geom.workload.shared_weight_mib * 0.16, 4)
        elif shared_expert == "no":
            geom.has_shared_expert = False
            geom.shared_expert_mib = 0.0
    elif workload_preset is not None:
        geom = geometry_from_preset(
            workload_preset,
            ctx_override=ctx_override,
            parallel_slots=parallel_slots,
            draft_kind_override=draft_kind,
            shared_expert_override=shared_expert,
        )
    else:
        raise ValueError("Provide either --model <model.gguf> or --workload <preset_key>")

    prim = vn_prof.primary_tier()
    host = vn_prof.host_tier()
    eff_vram_cap = float(vram_budget_mib) if vram_budget_mib is not None else (prim.usable_mib if prim else 0.0)
    raw_total_vram = float((raw_silicon.get("gpu_device") or {}).get("vram_total_mib") or (prim.capacity_mib if prim else 0.0))
    eff_total_vram = max(eff_vram_cap, raw_total_vram) if raw_total_vram > 0.0 else eff_vram_cap
    host_cap = host.usable_mib
    ovh_mib = vn_prof.runtime_overhead_mib

    mrc, mrc_cal, mrc_src, delta_h_w4 = load_mrc_source(mrc_path, geom)
    alpha_curve = load_alpha_curve(alpha_curve_arg, alpha_scalar)
    if isinstance(kld_audit_path, dict):
        kld_audit = dict(kld_audit_path)
    elif kld_audit_path is not None:
        kld_audit = json.loads(Path(kld_audit_path).read_text(encoding="utf-8"))
    else:
        kld_audit = None

    wl = geom.workload
    placements = ["full_gpu", "hybrid_moe_cache", "hybrid_layer_split", "cpu_only"] if wl.is_sparse_moe else ["full_gpu", "hybrid_layer_split", "cpu_only"]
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
                # Compute max feasible MoE cache headroom and sweep structured fractions (keeping >=5% safety headroom)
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
                    cliff_safe = max(0.0, min(max_cache, math.floor(raw_cliff_safe / 16.0) * 16.0))
                    grid_pts.add(round(cliff_safe, 1))
                    # Also include verify-B=4 cliff-safe anchor when speculative drafting is active
                    if wl.draft_kind != "none":
                        raw_b4_safe = eff_total_vram - max(0.0, float(desktop_vram_mib)) - float(graph_vram_floor_mib) - 32.0 - fixed_vram
                        grid_pts.add(round(max(0.0, min(max_cache, math.floor(raw_b4_safe / 16.0) * 16.0)), 1))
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
                            # Quick feasibility check at h_mid = 1.0
                            probe_c = evaluate_candidate_theta(
                                silicon=silicon, raw_silicon=raw_silicon, geom=geom,
                                placement=pl, kv_dtype=kv_dt, flash_attn=True,
                                moe_cache_mib=mc, moe_cache_cpu_share=0.98,
                                overlap_mode=ovl, w4_profile=w4p, ubatch=ub,
                                k_draft=eval_k_for_static, h_sem=1.0,
                                alpha_curve=alpha_curve, mrc=mrc, delta_h_w4=delta_h_w4,
                                vram_budget_mib=eff_vram_cap, host_usable_cap_mib=host_cap,
                                runtime_overhead_mib=ovh_mib, horizon_sec=horizon_sec, kld_audit=kld_audit,
                                total_vram_mib=eff_total_vram, desktop_vram_mib=desktop_vram_mib,
                                graph_vram_floor_mib=graph_vram_floor_mib, avoid_graph_cliff=avoid_graph_cliff,
                                quant_type=quant_type, use_instruction_roofline=use_instruction_roofline,
                                layer_dims=layer_dims, apply_tail_wave=apply_tail_wave,
                            )
                            if not probe_c["feasible"]:
                                continue
                            candidates_feasible += 1
                            # Expected TPOT across entropy prior grid
                            tpots = [
                                evaluate_candidate_theta(
                                    silicon=silicon, raw_silicon=raw_silicon, geom=geom,
                                    placement=pl, kv_dtype=kv_dt, flash_attn=True,
                                    moe_cache_mib=mc, moe_cache_cpu_share=0.98,
                                    overlap_mode=ovl, w4_profile=w4p, ubatch=ub,
                                    k_draft=eval_k_for_static, h_sem=hs,
                                    alpha_curve=alpha_curve, mrc=mrc, delta_h_w4=delta_h_w4,
                                    vram_budget_mib=eff_vram_cap, host_usable_cap_mib=host_cap,
                                    runtime_overhead_mib=ovh_mib, horizon_sec=horizon_sec, kld_audit=kld_audit,
                                    total_vram_mib=eff_total_vram, desktop_vram_mib=desktop_vram_mib,
                                    graph_vram_floor_mib=graph_vram_floor_mib, avoid_graph_cliff=avoid_graph_cliff,
                                    quant_type=quant_type, use_instruction_roofline=use_instruction_roofline,
                                    layer_dims=layer_dims, apply_tail_wave=apply_tail_wave,
                                )["tpot_ms"]
                                for hs in h_grid
                            ]
                            score = sum(tpots) / float(len(tpots))
                            # Tie-break toward higher VRAM safety headroom & cleaner serial overlap when equal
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

    # Stage 2: Online K*(H_sem) policy table
    k_table = build_online_k_table(
        best_static=best_cand, silicon=silicon, raw_silicon=raw_silicon, geom=geom,
        alpha_curve=alpha_curve, mrc=mrc, delta_h_w4=delta_h_w4,
        vram_budget_mib=eff_vram_cap, host_usable_cap_mib=host_cap,
        runtime_overhead_mib=ovh_mib, horizon_sec=horizon_sec, kld_audit=kld_audit,
        total_vram_mib=eff_total_vram, desktop_vram_mib=desktop_vram_mib,
        graph_vram_floor_mib=graph_vram_floor_mib, avoid_graph_cliff=avoid_graph_cliff,
        quant_type=quant_type, use_instruction_roofline=use_instruction_roofline,
        layer_dims=layer_dims, apply_tail_wave=apply_tail_wave,
    )

    # Exact llama-server flags & env vars (matching llama-moe-cache-policy.h:52-61 & llama-moe-cache.cpp:355)
    flags = ["-fit", "off", "-c", str(wl.ctx_size), "-fa", "on", "-ctk", best_cand["kv_dtype"], "-ctv", best_cand["kv_dtype"], "-ub", str(best_cand["ubatch"])]
    if best_cand["placement"] == "full_gpu":
        flags.extend(["-ngl", "99"])
    elif best_cand["placement"] == "hybrid_moe_cache":
        flags.extend(["-ngl", "99", "-ot", r"\.ffn_.*_exps=CPU"])
        if best_cand["moe_cache_mib"] >= 64.0:
            flags.extend(["--moe-cache-mib", str(int(round(best_cand["moe_cache_mib"])))])
    elif best_cand["placement"] == "hybrid_layer_split":
        flags.extend(["-ngl", str(max(1, wl.n_layers // 2))])
    else:
        flags.extend(["-ngl", "0", "-t", str(vn_prof.cpu_cores)])
    if best_cand["kv_location"] == "ddr4":
        flags.append("--no-kv-offload")
    if wl.parallel_slots > 1:
        flags.extend(["-np", str(wl.parallel_slots), "--kv-unified", "--cont-batching"])
    top_k_star = max((row["k_star"] for row in k_table), default=0)
    if wl.draft_kind != "none" and top_k_star > 0 and best_cand["placement"] != "cpu_only":
        flags.extend(["--spec-type", wl.draft_kind, "--spec-draft-n-max", str(top_k_star)])

    w4p = best_cand["w4_profile"]
    env_vars = {
        "ORION_DISABLE_MOE_INTRA_OVERLAP": "1" if best_cand["overlap_mode"] == "serial" else "0",
        "ORION_DISABLE_W4_MOE_ADMISSION_GUARD": "0" if w4p["guard_enabled"] else "1",
        "ORION_W4_ADMIT_MARGIN": f"{float(w4p['admit_margin']):.2f}",
        "ORION_W4_GHOST_MARGIN": f"{float(w4p['ghost_margin']):.2f}",
        "ORION_W4_RESET_MULT": str(int(w4p["reset_mult"])),
    }

    # Stage 3: Gray-Box 5.0% Residual Guard (Section 10.4, reusing diagnose_session filtering & neg-skip dedup)
    if trace_path is not None:
        eff_trace_dims = layer_dims if layer_dims is not None else (geom.layer_dims if geom.layer_dims else None)
        eff_trace_quant = quant_type if quant_type is not None else (wl.weight_dtype if use_instruction_roofline else None)
        gb = diagnose_session(
            silicon_path=raw_silicon,
            trace_path=trace_path,
            quant_type=eff_trace_quant,
            use_instruction_roofline=bool(use_instruction_roofline),
            layer_dims=eff_trace_dims,
            apply_tail_wave=bool(apply_tail_wave and eff_trace_dims),
            free_vram_mib=best_cand["constraint_proof"].get("free_vram_mib"),
            graph_vram_floor_mib=graph_vram_floor_mib,
            verify_batch_scratch_mib=float(best_cand["constraint_proof"].get("verify_batch_scratch_mib") or 0.0),
        )["gray_box_residual"]
        unexpl = float(gb["unexplained_pct"])
        if unexpl > 5.0:
            guard = {
                "status": "CODE_FIX_BEATS_FLAGS",
                "threshold_pct": 5.0,
                "unexplained_pct": unexpl,
                "mean_residual_ms": gb["mean_residual_ms"],
                "mean_nis": gb["mean_nis"],
                "primary_residual_source": gb["primary_residual_source"],
                "sub_residuals_ms": gb["sub_residuals_ms"],
                "message": (
                    f"|T_wall - T_hat|/T_wall = {unexpl:.1f}% > 5.0% "
                    f"(root: {gb['primary_residual_source']}); run `rooflab diagnose` before flag sweeps!"
                ),
            }
        else:
            guard = {
                "status": "MODEL_VALIDATED",
                "threshold_pct": 5.0,
                "unexplained_pct": unexpl,
                "mean_residual_ms": gb["mean_residual_ms"],
                "mean_nis": gb["mean_nis"],
                "primary_residual_source": gb["primary_residual_source"],
                "sub_residuals_ms": gb["sub_residuals_ms"],
                "message": f"Residual {unexpl:.1f}% <= 5.0%; offline predictions validated.",
            }
    else:
        guard = {
            "status": "NO_LIVE_TRACE",
            "threshold_pct": 5.0,
            "unexplained_pct": None,
            "mean_residual_ms": None,
            "mean_nis": None,
            "primary_residual_source": None,
            "sub_residuals_ms": None,
            "message": "Pass --trace <prof2.jsonl> to enable live 5% Gray-Box residual guard.",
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
            "llama_server_flags": flags,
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
        "stage3_gray_box_guard": guard,
    }


# ---------------------------------------------------------------------------
# 5. <=74-Column Pure ASCII Formatter (Section 10.5)
# ---------------------------------------------------------------------------


def optimize_report_to_ascii(plan: dict[str, Any], max_width: int = 74) -> str:
    """Render strict <=74-column ASCII Coupled Optimizer report (zero em/en-dashes)."""
    w = max(60, min(74, int(max_width)))
    inner = w - 4
    border = "+" + "-" * (w - 2) + "+"

    def _row(text: str) -> str:
        c = text.replace("\t", " ").replace("\u2014", "-").replace("\u2013", "-")
        clipped = c if len(c) <= inner else (c[: inner - 3] + "...")
        return f"| {clipped:<{inner}} |"

    ss = plan["silicon_summary"]
    ms = plan["model_summary"]
    s1 = plan["stage1_static_config"]
    s2 = plan["stage2_online_policy"]
    s3 = plan["stage3_gray_box_guard"]
    cp = s1["constraint_proof"]
    w4 = s1["w4_margins"]
    sh_s = "YES" if ms["has_shared_expert"] else "NO"
    thm_net_ms = float(s1["thm1_overlap"]["net_gain_us"]) / 1000.0
    w4_lbl = "ENABLED" if w4["guard_enabled"] else "DISABLED"

    lines = [
        border,
        _row("ROOFLAB COUPLED OPTIMIZER (OFFLINE CONFIG + ONLINE K*(H_sem) POLICY)"),
        border,
        _row(f"Silicon: {ss['profile_id']} (VRAM={ss['bw_gpu_gbps']:.1f} CPU={ss['bw_cpu_gbps']:.1f} k_cd={ss['k_cpu_dma']:.3f} cap={ss['vram_budget_mib']:.0f} MiB)"),
        _row(f"Model: {ms['model_name']} (E={ms['expert_count']} k={ms['experts_active']} {ms['n_layers']}L shexp={sh_s} draft={ms['draft_kind']})"),
        border,
        _row("STAGE 1: OPTIMAL STATIC OFFLINE CONFIG (ALL HARD CONSTRAINTS PASS)"),
        _row(f"  Placement   : {s1['placement']} (kv={s1['kv_dtype']}@{s1['kv_location']} fa={1 if s1['flash_attn'] else 0})"),
        _row(f"  MoE Cache   : {s1['moe_cache_mib']:.0f} MiB (cpu_share={s1['moe_cache_cpu_share']:.2f}) | -ub {s1['ubatch']} (mrc={ms['mrc_source']})"),
        _row(f"  Overlap     : {s1['overlap_mode']} (Thm1 net={thm_net_ms:+.2f}ms, shexp={sh_s})"),
        _row(f"  W4 Guard    : {w4_lbl} (admit={w4['admit_margin']:.2f} ghost={w4['ghost_margin']:.2f} rst={w4['reset_mult']}x R={s1['r_min_eff']:.2f})"),
        _row(f"  Safety Proof: VRAM={cp['peak_vram_mib']:.0f}/{cp['vram_budget_mib']:.0f}MiB Swap=0kB KLD<=1e-4 {cp['thermal_regime']}"),
        border,
        _row(f"STAGE 2: ONLINE POLICY TABLE K*(H_sem) ({s2['alpha_mode']}, hyst=2.0%)"),
        _row("  H_sem (nats) | alpha | K* | E[tau] | TPOT(ms) | tok/s | vs K=0"),
    ]
    for r in s2["table"]:
        lines.append(
            _row(
                f"  {r['h_lo']:4.2f} - {r['h_hi']:4.2f}  | {r['alpha_mid']:5.3f} | {r['k_star']:2d} |  {r['e_tau']:4.2f}  |  {r['pred_tpot_ms']:6.2f}  | {r['pred_tok_s']:5.1f} | {r['speedup_vs_k0']:5.2f}x"
            )
        )
    lines.extend([
        border,
        _row(f"STAGE 3: GRAY-BOX RESIDUAL GUARD (threshold={s3['threshold_pct']:.1f}%)"),
    ])
    if s3["status"] == "CODE_FIX_BEATS_FLAGS":
        lines.append(_row(f"  [WARN: CODE_FIX_BEATS_FLAGS] |T_wall-T_hat|/T_wall = {s3['unexplained_pct']:.1f}% > 5.0%"))
        src = s3["primary_residual_source"]
        sv = s3["sub_residuals_ms"][src]
        lines.append(_row(f"  Root: {src} ({sv:+.2f}ms/ev); run `rooflab diagnose` first!"))
    elif s3["status"] == "MODEL_VALIDATED":
        lines.append(_row(f"  [PASS: MODEL_VALIDATED] |T_wall-T_hat|/T_wall = {s3['unexplained_pct']:.1f}% <= 5.0%"))
    else:
        lines.append(_row("  [INFO: NO_LIVE_TRACE] Pass --trace <prof2.jsonl> to validate model."))
    lines.append(border)
    return "\n".join(lines) + "\n"
