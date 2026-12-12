"""Physics-Powered Model Fit Matrix (`rooflab fit`).

Pure Python stdlib module combining llmfit-style catalog/directory scanning with
rooflab's Von-Neumann Layer-0/1 physics (`dag_solver.predict_hybrid_step`).

Evaluates local GGUF models (via `optimize.read_gguf_model_geometry`, with a
pure-stdlib GGUF v2/v3 fallback when optional dependencies are unavailable) or
a built-in reference catalog of dense and sparse-MoE models (1.7B..70B+,
Q4_0/Q4_K_M/Q8_0/BF16) against any `SiliconModel` or named target profile
(P52 sm_61, RTX 3090 sm_86, AMD Strix Halo gfx1151 UMA, Apple Metal UMA,
CPU-only).

Outputs per-model placement mode (`FULL_GPU`, `FULL_UMA`, `HYBRID_MOE_CACHE`,
`CPU_ONLY`, `OOM`), max safe context (`8K..256K`) respecting
`graph_vram_floor_mib` / GTT cap, predicted `pp512` and `tg` t/s, `% of Silicon
Ceiling`, pure-ASCII Glass-Box Fit Table (<= 78 cols), and strict JSON
(`allow_nan=False`).
"""

from __future__ import annotations

import inspect
import io
import ipaddress
import json
import math
import os
import re
import socket
import struct
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Callable, Sequence

from .dag_solver import SiliconModel, predict_hybrid_step

MODEL_FIT_SCHEMA_VERSION = "1.0.0"

CTX_LADDER: tuple[int, ...] = (8192, 16384, 32768, 65536, 131072, 262144)

KV_BPE: dict[str, float] = {
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34.0 / 32.0,
    "q4_0": 18.0 / 32.0,
}

QUANT_BYTES_PER_WEIGHT: dict[str, float] = {
    "F32": 4.0,
    "FP32": 4.0,
    "F16": 2.0,
    "FP16": 2.0,
    "BF16": 2.0,
    "F8_E4M3": 1.0,
    "FP8": 1.0,
    "INT8": 1.0,
    "W8A16": 17.0 / 16.0,
    "GPTQ8": 17.0 / 16.0,
    "MLX8": 17.0 / 16.0,
    "BNB8": 1.05,
    "AWQ": 9.0 / 16.0,
    "AWQ4": 9.0 / 16.0,
    "GPTQ4": 9.0 / 16.0,
    "W4A16": 9.0 / 16.0,
    "BNB4": 9.0 / 16.0,
    "MLX4": 9.0 / 16.0,
    "INT4": 9.0 / 16.0,
    "Q8_0": 34.0 / 32.0,
    "Q6_K": 210.0 / 256.0,
    "Q5_K": 176.0 / 256.0,
    "Q5_1": 24.0 / 32.0,
    "Q5_0": 22.0 / 32.0,
    "Q4_K": 144.0 / 256.0,
    "Q4_K_M": 144.0 / 256.0,
    "Q4_K_S": 144.0 / 256.0,
    "Q4_1": 20.0 / 32.0,
    "Q4_0": 18.0 / 32.0,
    "IQ4_NL": 18.0 / 32.0,
    "IQ4_XS": 136.0 / 256.0,
    "MXFP4": 17.0 / 32.0,
    "NVFP4": 36.0 / 64.0,
    "Q3_K": 110.0 / 256.0,
    "IQ3_S": 110.0 / 256.0,
    "IQ3_XXS": 98.0 / 256.0,
    "Q2_K": 84.0 / 256.0,
    "Q2_0": 18.0 / 64.0,
    "IQ2_S": 82.0 / 256.0,
    "IQ2_XS": 74.0 / 256.0,
    "IQ2_XXS": 66.0 / 256.0,
    "TQ2_0": 66.0 / 256.0,
    "TQ1_0": 54.0 / 256.0,
    "I2_S": 0.25,
    "IQ1_M": 56.0 / 256.0,
    "IQ1_S": 50.0 / 256.0,
    "Q1_0": 18.0 / 128.0,
}

_EMPIRICAL_MRC_GAMMA: dict[str, float] = {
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

# Pure-stdlib GGUF v2/v3 tables and bounds (zero numpy dependency)
_GGUF_MAGIC = b"GGUF"
MAX_KV_COUNT = 65536
MAX_TENSOR_COUNT = 131072
MAX_NDIMS = 16
MAX_KEY_BYTES = 4096
MAX_STR_BYTES = 1 * 1024 * 1024
MAX_ARRAY_COUNT = 1_000_000
MAX_ARRAY_DEPTH = 4
MAX_REMOTE_SHARD_COUNT = 128
MAX_REMOTE_REDIRECTS = 5
_RE_SHARD_GGUF = re.compile(r"^(?P<base>.+)-(?P<idx>\d{4,6})-of-(?P<total>\d{4,6})\.gguf$", re.IGNORECASE)
_RE_BLK_TENSOR = re.compile(r"^blk\.(\d+)\.(.+)$", re.IGNORECASE)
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
    31: ("Q4_0_4_4", 32, 18),
    32: ("Q4_0_4_8", 32, 18),
    33: ("Q4_0_8_8", 32, 18),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    36: ("IQ4_NL_4_4", 32, 18),
    37: ("IQ4_NL_4_8", 32, 18),
    38: ("IQ4_NL_8_8", 32, 18),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
    41: ("Q1_0", 128, 18),
    42: ("Q2_0", 64, 18),
    43: ("F8_E4M3", 1, 1),
}


@dataclass(frozen=True)
class FitHardwareEnvelope:
    """Target hardware envelope pairing Layer-0 SiliconModel with memory caps."""

    name: str
    topology: str  # discrete_cuda, uma_amd_apu, uma_apple_metal, cpu_only
    silicon: SiliconModel
    vram_usable_mib: float
    host_ram_usable_mib: float
    graph_vram_floor_mib: float = 144.0
    runtime_overhead_mib: float = 340.0
    description: str = ""
    provenance: str = "PRIOR"
    pcie_gen: int | None = None
    pcie_gen_max: int | None = None
    pcie_width: int | None = None
    pcie_width_max: int | None = None
    pstate: int | None = None
    mem_clock_mhz: float | None = None
    max_mem_clock_mhz: float | None = None
    pcie_downgraded: bool = False
    p2_clamped: bool = False


@dataclass(frozen=True)
class FitModelSpec:
    """Compact model architecture + weight footprint descriptor for fit scoring."""

    model_name: str
    quant: str
    params_b: float
    total_weight_mib: float
    shared_weight_mib: float
    expert_weight_mib: float = 0.0
    token_embd_mib: float = 0.0
    architecture: str = "llama"
    expert_count: int = 0
    experts_active: int = 0
    n_layers: int = 32
    n_kv_layers: int = 32
    n_swa_layers: int = 0
    sliding_window: int = 0
    kv_elems_per_layer_per_token: int = 1024
    d_model: int = 4096
    native_ctx: int = 131072
    mrc_gamma: float = 0.31
    source: str = "catalog"
    vision_projector_mib: float = 0.0
    shard_count: int = 1
    is_mla: bool = False
    kv_lora_rank: int = 0
    lm_head_mib: float = 0.0
    tied_embeddings: bool = False
    vocab_size: int = 0
    dense_ff_dim: int = 0
    expert_ff_dim: int = 0
    local_paths: tuple[str, ...] = ()
    loop_count: int = 1
    loop_start: int = 0
    loop_end: int = 0
    loop_extra_shared_mib: float = 0.0
    loop_extra_expert_mib: float = 0.0
    ple_emb_mib: float = 0.0
    nextn_predict_layers: int = 0
    nextn_shared_weight_mib: float = 0.0
    nextn_expert_weight_mib: float = 0.0
    hc_weight_mib: float = 0.0
    hc_count: int = 0
    hc_low_rank: int = 0
    n_recurrent_layers: int = 0
    recurrent_state_mib: float = 0.0
    indexer_kpool_elems_per_layer_per_token: int = 0
    indexer_top_k: int = 0
    kv_elems_swa_per_layer_per_token: int = 0
    n_kv_shared_layers: int = 0
    n_swa_shared_layers: int = 0

    @property
    def n_experts(self) -> int:
        return self.expert_count

    @property
    def active_experts(self) -> int:
        return self.experts_active

    @property
    def is_sparse_moe(self) -> bool:
        return self.expert_count > 1 and self.experts_active > 0 and self.expert_weight_mib > 0.0

    @property
    def n_backbone_layers(self) -> int:
        if 0 < self.nextn_predict_layers < self.n_layers:
            return self.n_layers - self.nextn_predict_layers
        return max(1, self.n_layers)

    @property
    def _loop_span(self) -> int:
        if self.loop_count <= 1:
            return 0
        if 0 <= self.loop_start < self.loop_end <= self.n_backbone_layers:
            return self.loop_end - self.loop_start
        return max(0, self.n_backbone_layers)

    @property
    def n_logical_layers(self) -> int:
        base_layers = self.n_backbone_layers
        if self.loop_count > 1:
            return base_layers + (self.loop_count - 1) * self._loop_span
        return base_layers

    @property
    def _effective_loop_extra_shared_mib(self) -> float:
        if self.loop_count <= 1:
            return 0.0
        if self.loop_extra_shared_mib > 0.0 or self.loop_extra_expert_mib > 0.0:
            return max(0.0, self.loop_extra_shared_mib)
        span_frac = float(self._loop_span) / float(max(1, self.n_backbone_layers))
        base_shared = max(0.0, self.shared_weight_mib - self.nextn_shared_weight_mib)
        return base_shared * span_frac * float(self.loop_count - 1)

    @property
    def _effective_loop_extra_expert_mib(self) -> float:
        if self.loop_count <= 1 or not self.is_sparse_moe:
            return 0.0
        if self.loop_extra_shared_mib > 0.0 or self.loop_extra_expert_mib > 0.0:
            return max(0.0, self.loop_extra_expert_mib)
        span_frac = float(self._loop_span) / float(max(1, self.n_backbone_layers))
        base_exp = max(0.0, self.expert_weight_mib - self.nextn_expert_weight_mib)
        return base_exp * span_frac * float(self.loop_count - 1)

    @property
    def active_shared_weight_mib(self) -> float:
        return max(0.0, self.shared_weight_mib - self.nextn_shared_weight_mib) + self._effective_loop_extra_shared_mib

    @property
    def active_expert_weight_mib(self) -> float:
        if not self.is_sparse_moe:
            return 0.0
        frac = min(1.0, float(self.experts_active) / float(max(1, self.expert_count)))
        base_exp = max(0.0, self.expert_weight_mib - self.nextn_expert_weight_mib)
        return (base_exp + self._effective_loop_extra_expert_mib) * frac

    @property
    def nextn_active_weight_mib(self) -> float:
        if self.nextn_shared_weight_mib <= 0.0 and self.nextn_expert_weight_mib <= 0.0:
            return 0.0
        exp_act = 0.0
        if self.is_sparse_moe and self.nextn_expert_weight_mib > 0.0:
            frac = min(1.0, float(self.experts_active) / float(max(1, self.expert_count)))
            exp_act = self.nextn_expert_weight_mib * frac
        return max(0.0, self.nextn_shared_weight_mib) + exp_act

    @property
    def active_weight_mib(self) -> float:
        return self.active_shared_weight_mib + self.lm_head_mib + self.active_expert_weight_mib

    def _kv_class_elems(self, ctx_len: int, n_layers: int, n_swa_layers: int) -> int:
        """K+V elements spanned by n_layers attention layers (n_swa_layers of them sliding-window)."""
        n_swa = max(0, min(n_layers, n_swa_layers))
        n_glob = max(0, n_layers - n_swa)
        swa_toks = min(ctx_len, self.sliding_window) if self.sliding_window > 0 else ctx_len
        glob_elems = self.kv_elems_per_layer_per_token
        swa_elems = self.kv_elems_swa_per_layer_per_token or glob_elems
        return n_swa * swa_toks * swa_elems + n_glob * ctx_len * glob_elems

    def estimate_kv_shared_read_mib(self, ctx_len: int, kv_dtype: str = "q8_0") -> float:
        """Per-token K+V bytes re-read by layers that reuse an earlier layer's cache (no extra VRAM)."""
        if ctx_len <= 0 or self.n_kv_shared_layers <= 0:
            return 0.0
        bpe = KV_BPE.get(kv_dtype.lower(), KV_BPE["q8_0"])
        tot_elems = self._kv_class_elems(ctx_len, self.n_kv_shared_layers, self.n_swa_shared_layers)
        return round((float(tot_elems) * bpe) / (1024.0 * 1024.0), 2)

    def estimate_qsa_kv_mib(self, ctx_len: int, kv_dtype: str = "q8_0") -> float:
        """Estimate attention K+V cache VRAM footprint (excluding indexer kpool and recurrent state)."""
        if ctx_len <= 0 or self.n_kv_layers <= 0:
            return 0.0
        bpe = KV_BPE.get(kv_dtype.lower(), KV_BPE["q8_0"])
        tot_elems = self._kv_class_elems(ctx_len, self.n_kv_layers, self.n_swa_layers)
        return round((float(tot_elems) * bpe) / (1024.0 * 1024.0), 2)

    def estimate_indexer_kpool_mib(self, ctx_len: int, kv_dtype: str = "q8_0") -> float:
        """Estimate sparse-attention Lightning Indexer key/kpool VRAM footprint."""
        if ctx_len <= 0 or self.n_kv_layers <= 0 or self.indexer_kpool_elems_per_layer_per_token <= 0:
            return 0.0
        bpe = KV_BPE.get(kv_dtype.lower(), KV_BPE["q8_0"])
        tot_elems = self.n_kv_layers * ctx_len * self.indexer_kpool_elems_per_layer_per_token
        return round((float(tot_elems) * bpe) / (1024.0 * 1024.0), 2)

    def estimate_recurrent_state_mib(self, n_seq: int = 1) -> float:
        """Estimate constant per-sequence GDN/SSM/PLE recurrent state VRAM footprint."""
        if n_seq <= 0 or self.recurrent_state_mib <= 0.0:
            return 0.0
        return round(float(self.recurrent_state_mib) * float(n_seq), 2)

    def estimate_kv_mib(self, ctx_len: int, kv_dtype: str = "q8_0") -> float:
        """Estimate total per-sequence KV + indexer kpool + recurrent state VRAM footprint."""
        if ctx_len <= 0 or (self.n_kv_layers <= 0 and self.recurrent_state_mib <= 0.0):
            return 0.0
        bpe = KV_BPE.get(kv_dtype.lower(), KV_BPE["q8_0"])
        kv_mib = 0.0
        if self.n_kv_layers > 0:
            tot_elems = self._kv_class_elems(ctx_len, self.n_kv_layers, self.n_swa_layers)
            if self.indexer_kpool_elems_per_layer_per_token > 0:
                tot_elems += self.n_kv_layers * ctx_len * self.indexer_kpool_elems_per_layer_per_token
            kv_mib = (float(tot_elems) * bpe) / (1024.0 * 1024.0)
        return round(kv_mib + max(0.0, float(self.recurrent_state_mib)), 2)

    def estimate_kv_state_traffic_mib(self, ctx_len: int, kv_dtype: str = "q8_0") -> float:
        """Estimate per-token decode VRAM traffic for KV read, indexer scan, and recurrent R/W."""
        if ctx_len <= 0 or (self.n_kv_layers <= 0 and self.recurrent_state_mib <= 0.0):
            return 0.0
        shared_read_mib = self.estimate_kv_shared_read_mib(ctx_len, kv_dtype)
        if self.recurrent_state_mib <= 0.0 and self.indexer_kpool_elems_per_layer_per_token <= 0:
            return round(self.estimate_kv_mib(ctx_len, kv_dtype) + shared_read_mib, 2)
        bpe = KV_BPE.get(kv_dtype.lower(), KV_BPE["q8_0"])
        eff_attn_ctx = min(ctx_len, self.indexer_top_k) if self.indexer_top_k > 0 else ctx_len
        kv_read_mib = self.estimate_qsa_kv_mib(eff_attn_ctx, kv_dtype)
        idx_scan_mib = 0.0
        if self.n_kv_layers > 0 and self.indexer_kpool_elems_per_layer_per_token > 0:
            # Lightning Indexer scans the single active bank of indexer keys per token.
            scan_elems = (
                self.indexer_kpool_elems_per_layer_per_token // 2
                if self.indexer_kpool_elems_per_layer_per_token >= 256
                else self.indexer_kpool_elems_per_layer_per_token
            )
            idx_scan_mib = (float(self.n_kv_layers * ctx_len * scan_elems) * bpe) / (1024.0 * 1024.0)
        # Recurrent state is both read and written on every decode token (2x footprint).
        rec_rw_mib = 2.0 * max(0.0, float(self.recurrent_state_mib))
        return round(kv_read_mib + shared_read_mib + idx_scan_mib + rec_rw_mib, 2)


@dataclass
class FitResult:
    """Single model evaluation against a target FitHardwareEnvelope."""

    model_name: str
    quant: str
    params_b: float
    is_sparse_moe: bool
    source: str
    placement_mode: str  # FULL_GPU, FULL_UMA, HYBRID_MOE_CACHE, CPU_ONLY, OOM
    kv_dtype: str
    max_safe_ctx: int
    total_weight_mib: float
    active_weight_mib: float
    est_primary_mem_mib: float
    est_host_mem_mib: float
    moe_cache_mib: float
    moe_hit_rate_est: float
    pred_pp512_tps: float
    pred_tg_tps: float
    silicon_ceiling_tg_tps: float
    pct_silicon_ceiling: float
    bottleneck: str
    reason: str
    vision_projector_mib: float = 0.0
    vocab_size: int = 0
    vocab_d2h_us: float = 0.0
    vocab_d2h_pct_tpot: float = 0.0
    active_backbone_mib: float = 0.0
    active_lm_head_mib: float = 0.0
    lm_head_traffic_pct: float = 0.0
    ple_host_mib: float = 0.0
    active_hc_mib: float = 0.0
    hc_traffic_pct: float = 0.0
    nextn_active_mib: float = 0.0
    recurrent_state_mib: float = 0.0
    kv_cache_at_max_ctx_mib: float = 0.0
    indexer_kpool_at_max_ctx_mib: float = 0.0
    diagnostic_warnings: list[str] = field(default_factory=list)
    diagnostic_hints: list[str] = field(default_factory=list)


def _make_builtin_envelopes() -> dict[str, FitHardwareEnvelope]:
    p52 = SiliconModel(
        profile_id="sm_61",
        bw_cpu_gbps=36.71,
        bw_gpu_gbps=82.39,
        alpha_us=8.2,
        beta_h2d_gbps=12.95,
        beta_d2h_gbps=13.03,
        k_cpu_dma=0.702,
        k_dma_cpu=0.865,
        t_launch_us=9.4,
        t_graph_node_us=0.68,
        t_sync_us=1.9,
        d2h_flag_us=7.6,
        is_uma=False,
        gpu_cc_major=6,
        gpu_sm_count=4,
        gpu_fp32_tflops=1.55,
        gpu_quant_tops=6.22,
        gpu_l2_bytes=1048576,
        cpu_phys_cores=6,
        omp_barrier_us=1.686,
        small_op_floor_us=1.568,
    )
    rtx3090 = SiliconModel(
        profile_id="sm_86",
        bw_cpu_gbps=50.0,
        bw_gpu_gbps=820.0,
        alpha_us=4.5,
        beta_h2d_gbps=24.0,
        beta_d2h_gbps=24.0,
        k_cpu_dma=0.85,
        k_dma_cpu=0.90,
        t_launch_us=4.0,
        t_graph_node_us=0.40,
        t_sync_us=1.2,
        d2h_flag_us=3.5,
        is_uma=False,
        gpu_cc_major=8,
        gpu_sm_count=82,
        gpu_fp32_tflops=35.6,
        gpu_quant_tops=142.0,
        gpu_l2_bytes=6291456,
        cpu_phys_cores=8,
    )
    rtx4090 = SiliconModel(
        profile_id="sm_89",
        bw_cpu_gbps=60.0,
        bw_gpu_gbps=946.37,
        alpha_us=4.0,
        beta_h2d_gbps=26.19,
        beta_d2h_gbps=26.31,
        k_cpu_dma=0.85,
        k_dma_cpu=0.90,
        t_launch_us=1.907,
        t_graph_node_us=0.8288,
        t_sync_us=0.6963,
        d2h_flag_us=2.0,
        is_uma=False,
        gpu_cc_major=8,
        gpu_sm_count=128,
        gpu_fp32_tflops=82.6,
        gpu_quant_tops=660.6,
        gpu_l2_bytes=75497472,
        cpu_phys_cores=16,
    )
    rtx5090 = SiliconModel(
        profile_id="sm_120",
        bw_cpu_gbps=75.0,
        bw_gpu_gbps=1671.20,
        alpha_us=3.5,
        beta_h2d_gbps=56.33,
        beta_d2h_gbps=56.35,
        k_cpu_dma=0.85,
        k_dma_cpu=0.90,
        t_launch_us=1.548,
        t_graph_node_us=0.6301,
        t_sync_us=0.8723,
        d2h_flag_us=1.5,
        is_uma=False,
        gpu_cc_major=12,
        gpu_sm_count=170,
        gpu_fp32_tflops=104.8,
        gpu_quant_tops=1380.9,
        gpu_l2_bytes=100663296,
        cpu_phys_cores=16,
    )
    strix_halo = SiliconModel(
        profile_id="gfx1151",
        bw_cpu_gbps=215.0,
        bw_gpu_gbps=215.0,
        alpha_us=0.0,
        beta_h2d_gbps=215.0,
        beta_d2h_gbps=215.0,
        k_cpu_dma=1.0,
        k_dma_cpu=1.0,
        t_launch_us=5.0,
        t_graph_node_us=0.50,
        t_sync_us=1.2,
        d2h_flag_us=0.0,
        is_uma=True,
        uma_pool_alpha=0.18,
        gpu_cc_major=0,
        gpu_sm_count=40,
        gpu_fp32_tflops=23.0,
        gpu_quant_tops=59.0,
        gpu_l2_bytes=33554432,
        cpu_phys_cores=16,
    )
    apple_metal = SiliconModel(
        profile_id="apple_metal_uma",
        bw_cpu_gbps=360.0,
        bw_gpu_gbps=360.0,
        alpha_us=0.0,
        beta_h2d_gbps=360.0,
        beta_d2h_gbps=360.0,
        k_cpu_dma=1.0,
        k_dma_cpu=1.0,
        t_launch_us=3.5,
        t_graph_node_us=0.35,
        t_sync_us=1.0,
        d2h_flag_us=0.0,
        is_uma=True,
        uma_pool_alpha=0.15,
        gpu_cc_major=0,
        gpu_sm_count=40,
        gpu_fp32_tflops=14.2,
        gpu_quant_tops=54.0,
        gpu_l2_bytes=41943048,
        cpu_phys_cores=14,
    )
    cpu_only = SiliconModel(
        profile_id="cpu_only",
        bw_cpu_gbps=75.0,
        bw_gpu_gbps=0.5,
        alpha_us=0.0,
        beta_h2d_gbps=75.0,
        beta_d2h_gbps=75.0,
        k_cpu_dma=1.0,
        k_dma_cpu=1.0,
        t_launch_us=0.0,
        t_graph_node_us=0.0,
        t_sync_us=0.0,
        d2h_flag_us=0.0,
        is_uma=False,
        gpu_cc_major=0,
        gpu_sm_count=0,
        gpu_fp32_tflops=0.0,
        gpu_quant_tops=0.0,
        gpu_l2_bytes=0,
        cpu_phys_cores=16,
    )
    return {
        "p52": FitHardwareEnvelope(
            name="ThinkPad P52 (Quadro P1000 sm_61 4 GiB)",
            topology="discrete_cuda",
            silicon=p52,
            vram_usable_mib=3900.0,
            host_ram_usable_mib=27000.0,
            graph_vram_floor_mib=72.0,
            runtime_overhead_mib=340.0,
            description="4 GiB GDDR5 (82.4 GB/s) + 32 GiB DDR4 (36.7 GB/s), PCIe 3.0 x16",
        ),
        "rtx3090": FitHardwareEnvelope(
            name="NVIDIA RTX 3090 (sm_86 24 GiB)",
            topology="discrete_cuda",
            silicon=rtx3090,
            vram_usable_mib=23000.0,
            host_ram_usable_mib=57344.0,
            graph_vram_floor_mib=144.0,
            runtime_overhead_mib=650.0,
            description="24 GiB GDDR6X (820 GB/s sustained) + 64 GiB DDR4/5, PCIe 4.0 x16",
        ),
        "rtx4090": FitHardwareEnvelope(
            name="NVIDIA GeForce RTX 4090 (sm_89 24 GiB)",
            topology="discrete_cuda",
            silicon=rtx4090,
            vram_usable_mib=23000.0,
            host_ram_usable_mib=57344.0,
            graph_vram_floor_mib=144.0,
            runtime_overhead_mib=650.0,
            description="24 GiB GDDR6X (946.4 GB/s measured STREAM, 72 MiB L2, 128 SMs), PCIe 4.0 x16",
        ),
        "rtx5090": FitHardwareEnvelope(
            name="NVIDIA GeForce RTX 5090 (sm_120 32 GiB)",
            topology="discrete_cuda",
            silicon=rtx5090,
            vram_usable_mib=30800.0,
            host_ram_usable_mib=57344.0,
            graph_vram_floor_mib=160.0,
            runtime_overhead_mib=700.0,
            description="32 GiB GDDR7 (1,671.2 GB/s measured STREAM, 96 MiB L2, 170 SMs, 1,380.9 TF NVFP4), PCIe 5.0 x16",
        ),
        "strix-halo": FitHardwareEnvelope(
            name="AMD Strix Halo (gfx1151 128 GiB UMA)",
            topology="uma_amd_apu",
            silicon=strix_halo,
            vram_usable_mib=106000.0,
            host_ram_usable_mib=114688.0,
            graph_vram_floor_mib=0.0,
            runtime_overhead_mib=800.0,
            description="128 GiB LPDDR5X-8000 UMA (~215 GB/s sustained, ~106 GiB GTT pool)",
        ),
        "apple-metal": FitHardwareEnvelope(
            name="Apple Silicon Metal (64 GiB UMA)",
            topology="uma_apple_metal",
            silicon=apple_metal,
            vram_usable_mib=49152.0,
            host_ram_usable_mib=57344.0,
            graph_vram_floor_mib=0.0,
            runtime_overhead_mib=650.0,
            description="64 GiB Unified Memory (~360 GB/s sustained, 48 GiB wired GPU cap)",
        ),
        "cpu-only": FitHardwareEnvelope(
            name="Workstation CPU-Only (16C 64 GiB DDR5)",
            topology="cpu_only",
            silicon=cpu_only,
            vram_usable_mib=0.0,
            host_ram_usable_mib=57344.0,
            graph_vram_floor_mib=0.0,
            runtime_overhead_mib=512.0,
            description="16-core AVX2/AVX-512 host, 64 GiB DDR5 (~75 GB/s sustained)",
        ),
    }


FIT_HARDWARE_PROFILES: dict[str, FitHardwareEnvelope] = _make_builtin_envelopes()

_PROFILE_ALIASES: dict[str, str] = {
    "p52": "p52",
    "orion-p52": "p52",
    "orion-p52-p1000": "p52",
    "sm_61": "p52",
    "rtx3090": "rtx3090",
    "rtx-3090": "rtx3090",
    "rtx-3090-discrete": "rtx3090",
    "sm_86": "rtx3090",
    "rtx4090": "rtx4090",
    "rtx-4090": "rtx4090",
    "rtx-4090-discrete": "rtx4090",
    "rtx5090": "rtx5090",
    "rtx-5090": "rtx5090",
    "rtx-5090-discrete": "rtx5090",
    "strix-halo": "strix-halo",
    "strix-halo-128g": "strix-halo",
    "amd-strix-halo-apu": "strix-halo",
    "gfx1151": "strix-halo",
    "apple": "apple-metal",
    "apple-metal": "apple-metal",
    "apple-silicon": "apple-metal",
    "apple-silicon-uma": "apple-metal",
    "apple_metal_uma": "apple-metal",
    "metal": "apple-metal",
    "cpu": "cpu-only",
    "cpu-only": "cpu-only",
    "cpu_only": "cpu-only",
    "epyc-cpu-only": "cpu-only",
}


REFERENCE_FIT_CATALOG: tuple[FitModelSpec, ...] = (
    FitModelSpec(
        model_name="LFM3-1.7B",
        quant="Q8_0",
        params_b=1.7,
        total_weight_mib=1761.0,
        shared_weight_mib=1761.0,
        architecture="lfm2",
        n_layers=24,
        n_kv_layers=6,
        kv_elems_per_layer_per_token=1024,
        d_model=2048,
        native_ctx=131072,
    ),
    FitModelSpec(
        model_name="Gemma-4-E2B",
        quant="Q4_K_M",
        params_b=2.6,
        total_weight_mib=2498.6,
        shared_weight_mib=1850.0,
        token_embd_mib=432.6,
        lm_head_mib=216.0,
        tied_embeddings=True,
        architecture="gemma4",
        n_layers=35,
        n_kv_layers=15,
        n_swa_layers=12,
        sliding_window=512,
        kv_elems_per_layer_per_token=1024,
        kv_elems_swa_per_layer_per_token=512,
        n_kv_shared_layers=20,
        n_swa_shared_layers=16,
        d_model=1536,
        native_ctx=131072,
    ),
    FitModelSpec(
        model_name="Qwen3-4B",
        quant="Q4_K_M",
        params_b=4.0,
        total_weight_mib=2620.0,
        shared_weight_mib=2420.0,
        token_embd_mib=200.0,
        architecture="qwen3",
        n_layers=36,
        n_kv_layers=36,
        kv_elems_per_layer_per_token=1024,
        d_model=2560,
        native_ctx=131072,
    ),
    FitModelSpec(
        model_name="Chandra-OCR-2-5B",
        quant="BF16",
        params_b=5.3,
        total_weight_mib=10600.0,
        shared_weight_mib=9600.0,
        token_embd_mib=1000.0,
        architecture="qwen35",
        n_layers=32,
        n_kv_layers=8,
        kv_elems_per_layer_per_token=1024,
        d_model=2560,
        native_ctx=65536,
    ),
    FitModelSpec(
        model_name="Llama-3.1-8B",
        quant="Q4_K_M",
        params_b=8.0,
        total_weight_mib=4920.0,
        shared_weight_mib=4520.0,
        token_embd_mib=400.0,
        architecture="llama",
        n_layers=32,
        n_kv_layers=32,
        kv_elems_per_layer_per_token=2048,
        d_model=4096,
        native_ctx=131072,
    ),
    FitModelSpec(
        model_name="Llama-3.1-8B",
        quant="Q8_0",
        params_b=8.0,
        total_weight_mib=8540.0,
        shared_weight_mib=7940.0,
        token_embd_mib=600.0,
        architecture="llama",
        n_layers=32,
        n_kv_layers=32,
        kv_elems_per_layer_per_token=2048,
        d_model=4096,
        native_ctx=131072,
    ),
    FitModelSpec(
        model_name="Qwen3-14B",
        quant="Q4_K_M",
        params_b=14.8,
        total_weight_mib=8950.0,
        shared_weight_mib=8450.0,
        token_embd_mib=500.0,
        architecture="qwen3",
        n_layers=40,
        n_kv_layers=40,
        kv_elems_per_layer_per_token=2048,
        d_model=5120,
        native_ctx=131072,
    ),
    FitModelSpec(
        model_name="LFM2.5-24B-A2B",
        quant="Q4_0",
        params_b=24.0,
        total_weight_mib=12953.6,
        shared_weight_mib=1100.0,
        expert_weight_mib=11553.6,
        token_embd_mib=0.0,
        lm_head_mib=300.0,
        tied_embeddings=True,
        architecture="lfm2moe",
        expert_count=64,
        experts_active=4,
        n_layers=40,
        n_kv_layers=10,
        kv_elems_per_layer_per_token=1024,
        d_model=2048,
        native_ctx=131072,
        mrc_gamma=0.402,
    ),
    FitModelSpec(
        model_name="Gemma-4-26B-A4B",
        quant="Q4_K_M",
        params_b=26.0,
        total_weight_mib=13588.5,
        shared_weight_mib=1900.0,
        expert_weight_mib=11288.5,
        token_embd_mib=0.0,
        lm_head_mib=400.0,
        tied_embeddings=True,
        architecture="gemma4moe",
        expert_count=128,
        experts_active=8,
        n_layers=30,
        n_kv_layers=30,
        n_swa_layers=25,
        sliding_window=1024,
        kv_elems_per_layer_per_token=2048,
        kv_elems_swa_per_layer_per_token=4096,
        d_model=2816,
        native_ctx=131072,
        mrc_gamma=0.319,
    ),
    FitModelSpec(
        model_name="Qwen3-32B",
        quant="Q4_K_M",
        params_b=32.8,
        total_weight_mib=19800.0,
        shared_weight_mib=19100.0,
        token_embd_mib=700.0,
        architecture="qwen3",
        n_layers=64,
        n_kv_layers=64,
        kv_elems_per_layer_per_token=2048,
        d_model=5120,
        native_ctx=131072,
    ),
    FitModelSpec(
        model_name="Qwen3.6-35B-A3B",
        quant="Q4_K_M",
        params_b=35.0,
        total_weight_mib=19927.0,
        shared_weight_mib=1700.0,
        expert_weight_mib=17877.0,
        token_embd_mib=175.0,
        lm_head_mib=175.0,
        tied_embeddings=False,
        architecture="qwen35moe",
        expert_count=256,
        experts_active=8,
        n_layers=40,
        n_kv_layers=10,
        kv_elems_per_layer_per_token=1024,
        d_model=2048,
        native_ctx=262144,
        mrc_gamma=0.246,
    ),
    FitModelSpec(
        model_name="Llama-3.3-70B",
        quant="Q4_K_M",
        params_b=70.6,
        total_weight_mib=42500.0,
        shared_weight_mib=41500.0,
        token_embd_mib=1000.0,
        architecture="llama",
        n_layers=80,
        n_kv_layers=80,
        kv_elems_per_layer_per_token=2048,
        d_model=8192,
        native_ctx=131072,
    ),
    FitModelSpec(
        model_name="Qwen3-80B-A6B",
        quant="Q4_K_M",
        params_b=80.0,
        total_weight_mib=46000.0,
        shared_weight_mib=3200.0,
        expert_weight_mib=42000.0,
        token_embd_mib=800.0,
        architecture="qwen3moe",
        expert_count=128,
        experts_active=8,
        n_layers=48,
        n_kv_layers=48,
        kv_elems_per_layer_per_token=1024,
        d_model=4096,
        native_ctx=131072,
        mrc_gamma=0.28,
    ),
    FitModelSpec(
        model_name="Llama-3.3-70B",
        quant="BF16",
        params_b=70.6,
        total_weight_mib=136000.0,
        shared_weight_mib=134500.0,
        token_embd_mib=1500.0,
        architecture="llama",
        n_layers=80,
        n_kv_layers=80,
        kv_elems_per_layer_per_token=2048,
        d_model=8192,
        native_ctx=131072,
    ),
)


def _first_finite_float(candidates: Sequence[tuple[dict[str, Any] | None, str]]) -> float | None:
    """Return the first finite non-boolean numeric value from (mapping, key) pairs."""
    for mapping, key in candidates:
        if not isinstance(mapping, dict) or key not in mapping:
            continue
        val = mapping.get(key)
        if val is None or isinstance(val, bool):
            continue
        try:
            fv = float(val)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fv):
            return fv
    return None


def _detect_silicon_json_provenance(raw: dict[str, Any]) -> str:
    """Return 'MEASURED' if silicon JSON contains measured probe evidence, else 'PRIOR'."""
    if raw.get("synthetic") is True:
        return "PRIOR"
    prov_raw = str(raw.get("provenance") or "").strip().upper()
    if prov_raw == "PRIOR":
        return "PRIOR"
    if prov_raw == "MEASURED":
        return "MEASURED"

    probe_results = raw.get("probe_results")
    if isinstance(probe_results, dict) and probe_results:
        if probe_results.get("synthetic") is True:
            return "PRIOR"
        if probe_results.get("measured") is True or probe_results.get("ok") is True:
            return "MEASURED"
        for sub in probe_results.values():
            if isinstance(sub, dict) and not sub.get("synthetic") and (sub.get("ok") is True or sub.get("measured") is True):
                return "MEASURED"

    if raw.get("probe_binary"):
        return "MEASURED"

    for pk in (
        "probe1_cpu_imc",
        "probe2_pcie_bus",
        "probe3_coupled_contention",
        "probe4_gpu_control_path",
        "probe5_gpu_mem_controller",
        "probe6_thermal_coupling",
    ):
        blk = raw.get(pk)
        if not isinstance(blk, dict) or not blk:
            continue
        if blk.get("synthetic") is True or blk.get("ok") is False or blk.get("measured") is False:
            continue
        if blk.get("ok") is True or blk.get("measured") is True:
            return "MEASURED"
        for val in blk.values():
            if isinstance(val, dict) and ("median" in val or "n" in val):
                return "MEASURED"
            if isinstance(val, list) and len(val) > 0:
                return "MEASURED"

    der = raw.get("derived")
    if isinstance(der, dict):
        ll = ((der.get("cpu") or {}).get("loaded_latency") or {}) if isinstance(der.get("cpu"), dict) else {}
        lg = ((der.get("gpu_control") or {}).get("loggp") or {}) if isinstance(der.get("gpu_control"), dict) else {}
        if (isinstance(ll, dict) and ll.get("ok") is True and not ll.get("synthetic")) or (
            isinstance(lg, dict) and lg.get("ok") is True and not lg.get("synthetic")
        ):
            return "MEASURED"

    return "PRIOR"


def _normalize_silicon_json_for_solver(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize diverse silicon JSON schemas (profiles/*.json, device_meta/probe_results, legacy) for SiliconModel."""
    norm: dict[str, Any] = dict(raw)
    dev_meta = raw.get("device_meta") if isinstance(raw.get("device_meta"), dict) else {}
    gpu_dev = raw.get("gpu_device") if isinstance(raw.get("gpu_device"), dict) else {}
    gdev = {**dev_meta, **gpu_dev}
    if gdev:
        norm["gpu_device"] = gdev

    if "gpu_available" not in norm:
        arch_s = str(gdev.get("arch") or "").strip().lower()
        has_vram = (_first_finite_float([
            (gdev, "total_vram_mib"),
            (gdev, "vram_total_mib"),
            (gdev, "usable_vram_mib"),
            (gdev, "free_vram_mib"),
            (gdev, "vram_mib"),
            (gdev, "total_vram_bytes"),
            (gdev, "total_global_mem_bytes"),
            (raw, "total_vram_mib"),
            (raw, "total_vram_bytes"),
        ]) or 0.0) > 0.0
        norm["gpu_available"] = bool(has_vram or (arch_s and arch_s not in ("cpu", "cpu_only")))

    probe_results = raw.get("probe_results") if isinstance(raw.get("probe_results"), dict) else {}
    if probe_results:
        der = dict(norm.get("derived") or {}) if isinstance(norm.get("derived"), dict) else {}
        cpu_d = dict(der.get("cpu") or {}) if isinstance(der.get("cpu"), dict) else {}
        gmem_d = dict(der.get("gpu_mem") or {}) if isinstance(der.get("gpu_mem"), dict) else {}
        pcie_d = dict(der.get("pcie") or {}) if isinstance(der.get("pcie"), dict) else {}
        if isinstance(probe_results.get("cpu"), dict):
            for k, v in probe_results["cpu"].items():
                cpu_d.setdefault(k, v)
        if isinstance(probe_results.get("cpu_imc"), dict):
            for k, v in probe_results["cpu_imc"].items():
                cpu_d.setdefault(k, v)
        if "bw_cpu_gbps" in probe_results and "peak_read_gbps" not in cpu_d:
            cpu_d["peak_read_gbps"] = probe_results["bw_cpu_gbps"]
        if isinstance(probe_results.get("gpu_mem"), dict):
            for k, v in probe_results["gpu_mem"].items():
                gmem_d.setdefault(k, v)
        if isinstance(probe_results.get("gpu_mem_controller"), dict):
            for k, v in probe_results["gpu_mem_controller"].items():
                gmem_d.setdefault(k, v)
        if "bw_gpu_gbps" in probe_results and "peak_read_gbps" not in gmem_d:
            gmem_d["peak_read_gbps"] = probe_results["bw_gpu_gbps"]
        if isinstance(probe_results.get("pcie"), dict):
            for k, v in probe_results["pcie"].items():
                pcie_d.setdefault(k, v)
        if cpu_d:
            der["cpu"] = cpu_d
        if gmem_d:
            der["gpu_mem"] = gmem_d
        if pcie_d:
            der["pcie"] = pcie_d
        if der:
            norm["derived"] = der

    return norm


def envelope_from_detected(det: Mapping[str, Any]) -> FitHardwareEnvelope:
    """Build a FitHardwareEnvelope from `detect_host_silicon()` output."""
    hw_prof = det["hardware_profile"]
    mem = det["memory_summary"]
    topo = str(det["topology_class"])
    garch = str(det.get("gpu_arch") or "")
    is_cpu = topo == "cpu_only"
    is_uma = topo in ("uma_amd_apu", "uma_apple_metal")
    vram_usable = 0.0 if is_cpu else float(mem.get("usable_gpu_mib") or hw_prof.gpu_usable_vram_mib or 0.0)
    ram_tot = float(mem.get("ram_total_mib") or hw_prof.host_ram_mib or 32768.0)
    host_usable = max(1024.0, ram_tot * 0.86)
    floor_mib = 0.0 if (is_cpu or is_uma) else (72.0 if garch == "sm_61" else 144.0)
    overhead_mib = 800.0 if topo == "uma_amd_apu" else (340.0 if garch == "sm_61" else 650.0)
    pcie_l = dict(det.get("pcie_link") or {})
    clk_s = dict(det.get("clock_state") or {})
    return FitHardwareEnvelope(
        name=str(hw_prof.description or hw_prof.name),
        topology=topo,
        silicon=det["silicon_model"],
        vram_usable_mib=round(vram_usable, 1),
        host_ram_usable_mib=round(host_usable, 1),
        graph_vram_floor_mib=floor_mib,
        runtime_overhead_mib=overhead_mib,
        description=str(hw_prof.description or ""),
        provenance=str(det.get("provenance") or "PRIOR"),
        pcie_gen=pcie_l.get("gen"),
        pcie_gen_max=pcie_l.get("gen_max"),
        pcie_width=pcie_l.get("width"),
        pcie_width_max=pcie_l.get("width_max"),
        pstate=clk_s.get("pstate"),
        mem_clock_mhz=clk_s.get("mem_clock_mhz"),
        max_mem_clock_mhz=clk_s.get("max_mem_clock_mhz"),
        pcie_downgraded=bool(pcie_l.get("downgraded", False)),
        p2_clamped=bool(clk_s.get("p2_clamped", False)),
    )


_envelope_from_detected = envelope_from_detected


def _resolve_auto_fit_hardware() -> FitHardwareEnvelope:
    from .roofline_probe import detect_host_silicon

    return envelope_from_detected(detect_host_silicon())


def resolve_fit_hardware(
    target: FitHardwareEnvelope | SiliconModel | str | Path = "p52",
    *,
    vram_usable_mib: float | None = None,
    host_ram_usable_mib: float | None = None,
    graph_vram_floor_mib: float | None = None,
    runtime_overhead_mib: float | None = None,
) -> FitHardwareEnvelope:
    """Resolve a profile name, silicon JSON path, SiliconModel, or FitHardwareEnvelope."""
    if isinstance(target, FitHardwareEnvelope):
        env = target
    elif isinstance(target, SiliconModel):
        pid = target.profile_id.lower()
        if pid in _PROFILE_ALIASES:
            base = FIT_HARDWARE_PROFILES[_PROFILE_ALIASES[pid]]
        elif target.is_uma:
            base = FIT_HARDWARE_PROFILES["apple-metal" if "apple" in pid or "metal" in pid else "strix-halo"]
        elif target.gpu_cc_major > 0 or target.gpu_sm_count > 0:
            base = FIT_HARDWARE_PROFILES["p52" if target.gpu_cc_major == 6 else "rtx3090"]
        else:
            base = FIT_HARDWARE_PROFILES["cpu-only"]
        env = FitHardwareEnvelope(
            name=f"SiliconModel ({target.profile_id})",
            topology=base.topology,
            silicon=target,
            vram_usable_mib=base.vram_usable_mib,
            host_ram_usable_mib=base.host_ram_usable_mib,
            graph_vram_floor_mib=0.0 if target.is_uma or base.topology == "cpu_only" else base.graph_vram_floor_mib,
            runtime_overhead_mib=base.runtime_overhead_mib,
            description=base.description,
            provenance="PRIOR",
        )
    elif isinstance(target, (str, Path)):
        s = str(target).strip()
        key = _PROFILE_ALIASES.get(s.lower())
        if s.lower() == "auto":
            env = _resolve_auto_fit_hardware()
        elif key is not None:
            env = FIT_HARDWARE_PROFILES[key]
        else:
            p = Path(s)
            if not p.is_file():
                raise ValueError(
                    f"Unknown hardware profile or missing silicon JSON: {target!r}. "
                    f"Built-ins: {sorted(FIT_HARDWARE_PROFILES)} (or 'auto')"
                )
            raw = json.loads(p.read_text(encoding="utf-8"))
            norm_raw = _normalize_silicon_json_for_solver(raw)
            sil = SiliconModel.from_silicon_json(norm_raw)
            provenance = _detect_silicon_json_provenance(raw)

            dev_meta = raw.get("device_meta") if isinstance(raw.get("device_meta"), dict) else {}
            gpu_dev = raw.get("gpu_device") if isinstance(raw.get("gpu_device"), dict) else {}
            gdev = {**dev_meta, **gpu_dev}
            hmeta = raw.get("host_meta") if isinstance(raw.get("host_meta"), dict) else {}
            hmem = raw.get("host_memory") if isinstance(raw.get("host_memory"), dict) else (
                raw.get("memory") if isinstance(raw.get("memory"), dict) else {}
            )
            hcpu = raw.get("host_cpu") if isinstance(raw.get("host_cpu"), dict) else {}
            p1 = raw.get("probe1_cpu_imc") if isinstance(raw.get("probe1_cpu_imc"), dict) else {}
            der = raw.get("derived") if isinstance(raw.get("derived"), dict) else {}
            dcpu = der.get("cpu") if isinstance(der.get("cpu"), dict) else {}
            probe_results = raw.get("probe_results") if isinstance(raw.get("probe_results"), dict) else {}
            vn_prof = raw.get("vn_profile") if isinstance(raw.get("vn_profile"), dict) else {}
            vn_tiers = vn_prof.get("tiers") if isinstance(vn_prof.get("tiers"), dict) else {}
            vn_vram = vn_tiers.get("vram") if isinstance(vn_tiers.get("vram"), dict) else {}
            vn_uma = vn_tiers.get("uma") if isinstance(vn_tiers.get("uma"), dict) else {}
            vn_ram = vn_tiers.get("host_ram") if isinstance(vn_tiers.get("host_ram"), dict) else {}

            has_gpu = bool(norm_raw.get("gpu_available"))
            is_uma = bool(gdev.get("integrated", False) or sil.is_uma)
            arch_low = str(gdev.get("arch") or sil.gpu_arch or sil.profile_id or "").strip().lower()
            gpu_name_low = str(gdev.get("name") or "").strip().lower()
            vendor_low = str(gdev.get("vendor") or "").strip().lower()

            if not has_gpu or arch_low in ("cpu", "cpu_only"):
                topology = "cpu_only"
            elif is_uma:
                if "apple" in arch_low or "metal" in arch_low or "apple" in gpu_name_low or vendor_low == "apple":
                    topology = "uma_apple_metal"
                else:
                    topology = "uma_amd_apu"
            elif arch_low.startswith("gfx") or vendor_low == "amd":
                topology = "discrete_rocm"
            else:
                topology = "discrete_cuda"

            # Parse total & usable VRAM across v2 profiles/*.json, device_meta, probe_results, and legacy schemas
            total_vram_mib = _first_finite_float([
                (gdev, "total_vram_mib"),
                (gdev, "vram_total_mib"),
                (gdev, "vram_mib"),
                (raw, "total_vram_mib"),
                (probe_results, "total_vram_mib"),
                (vn_vram, "capacity_mib"),
                (vn_uma, "capacity_mib"),
            ])
            if total_vram_mib is None:
                total_vram_b = _first_finite_float([
                    (gdev, "total_vram_bytes"),
                    (gdev, "total_global_mem_bytes"),
                    (raw, "total_vram_bytes"),
                    (probe_results, "total_vram_bytes"),
                ])
                if total_vram_b is not None:
                    total_vram_mib = total_vram_b / (1024.0 * 1024.0)

            explicit_usable_vram = _first_finite_float([
                (gdev, "usable_vram_mib"),
                (gdev, "gpu_usable_vram_mib"),
                (raw, "usable_vram_mib"),
                (probe_results, "usable_vram_mib"),
            ])
            free_vram_mib = _first_finite_float([
                (gdev, "free_vram_mib"),
                (gdev, "vram_free_mib"),
                (probe_results, "free_vram_mib"),
            ])
            gtt_total_mib = _first_finite_float([(gdev, "gtt_total_mib")])
            gtt_free_mib = _first_finite_float([(gdev, "gtt_free_mib")])

            if topology == "cpu_only":
                vram_cap = 0.0
            elif explicit_usable_vram is not None and explicit_usable_vram >= 0.0:
                vram_cap = float(explicit_usable_vram)
            elif is_uma and gtt_total_mib is not None and gtt_total_mib > float(total_vram_mib or 0.0):
                if gtt_free_mib is not None or free_vram_mib is not None:
                    vram_cap = max(0.0, float(free_vram_mib or total_vram_mib or 0.0) + float(gtt_free_mib or gtt_total_mib or 0.0))
                else:
                    vram_cap = max(0.0, (float(total_vram_mib or 0.0) + float(gtt_total_mib)) * 0.94)
            elif free_vram_mib is not None and free_vram_mib > 0.0:
                vram_cap = float(free_vram_mib)
                if total_vram_mib is not None and total_vram_mib > 0.0:
                    vram_cap = min(vram_cap, float(total_vram_mib))
            elif total_vram_mib is not None and total_vram_mib > 0.0:
                vram_cap = float(total_vram_mib) * 0.94
            else:
                vram_cap = 0.0

            # Parse host RAM across host_meta, probe1_cpu_imc, derived.cpu, vn_profile, and legacy host_memory
            explicit_usable_ram = _first_finite_float([
                (hmeta, "usable_ram_mib"),
                (hmem, "usable_mib"),
                (hmem, "usable_ram_mib"),
                (raw, "usable_ram_mib"),
                (probe_results, "usable_ram_mib"),
            ])
            if explicit_usable_ram is not None and explicit_usable_ram >= 0.0:
                host_cap = float(explicit_usable_ram)
            else:
                host_total_mib = _first_finite_float([
                    (hmeta, "total_ram_mib"),
                    (p1, "total_ram_mib"),
                    (dcpu, "total_ram_mib"),
                    (hmem, "total_mib"),
                    (hmem, "total_ram_mib"),
                    (hcpu, "total_ram_mib"),
                    (vn_ram, "capacity_mib"),
                    (raw, "total_ram_mib"),
                    (probe_results, "total_ram_mib"),
                ])
                if host_total_mib is None:
                    host_total_b = _first_finite_float([
                        (hmeta, "total_ram_bytes"),
                        (hmem, "total_bytes"),
                        (raw, "total_ram_bytes"),
                    ])
                    if host_total_b is not None:
                        host_total_mib = host_total_b / (1024.0 * 1024.0)
                if host_total_mib is not None and host_total_mib > 0.0:
                    host_cap = float(host_total_mib) * 0.86
                else:
                    avail_ram = _first_finite_float([
                        (hmeta, "available_ram_mib"),
                        (hmeta, "avail_ram_mib"),
                        (dcpu, "avail_ram_mib"),
                        (hmem, "available_mib"),
                    ])
                    host_cap = max(0.0, float(avail_ram)) if (avail_ram is not None and avail_ram > 0.0) else 0.0

            default_floor = 0.0 if topology in ("cpu_only", "uma_amd_apu", "uma_apple_metal", "discrete_rocm") else (
                72.0 if sil.gpu_cc_major == 6 else 144.0
            )
            default_overhead = (
                512.0
                if topology == "cpu_only"
                else (800.0 if topology == "uma_amd_apu" else (340.0 if sil.gpu_cc_major == 6 else 650.0))
            )
            resolved_floor = _first_finite_float([
                (raw, "graph_vram_floor_mib"),
                (gdev, "graph_vram_floor_mib"),
            ])
            resolved_overhead = _first_finite_float([
                (raw, "runtime_overhead_mib"),
                (vn_prof, "runtime_overhead_mib"),
                (gdev, "runtime_overhead_mib"),
            ])

            env = FitHardwareEnvelope(
                name=str(gdev.get("name") or hmeta.get("cpu_model") or f"JSON ({sil.profile_id})"),
                topology=topology,
                silicon=sil,
                vram_usable_mib=round(max(0.0, vram_cap), 1),
                host_ram_usable_mib=round(max(0.0, host_cap), 1),
                graph_vram_floor_mib=float(default_floor if resolved_floor is None else max(0.0, resolved_floor)),
                runtime_overhead_mib=float(default_overhead if resolved_overhead is None else max(0.0, resolved_overhead)),
                description=f"Loaded from {p.name} (provenance={provenance})",
                provenance=provenance,
            )
    else:
        raise TypeError(f"Unsupported hardware target type: {type(target).__name__}")

    from dataclasses import replace as _dc_replace

    return _dc_replace(
        env,
        vram_usable_mib=float(env.vram_usable_mib if vram_usable_mib is None else max(0.0, vram_usable_mib)),
        host_ram_usable_mib=float(env.host_ram_usable_mib if host_ram_usable_mib is None else max(0.0, host_ram_usable_mib)),
        graph_vram_floor_mib=float(env.graph_vram_floor_mib if graph_vram_floor_mib is None else max(0.0, graph_vram_floor_mib)),
        runtime_overhead_mib=float(env.runtime_overhead_mib if runtime_overhead_mib is None else max(0.0, runtime_overhead_mib)),
    )


def _read_exact(f: BinaryIO, n: int, *, total_len: int | None = None) -> bytes:
    if n < 0:
        raise ValueError(f"Negative GGUF read size: {n}")
    if total_len is not None and f.tell() + n > total_len:
        raise EOFError(f"Truncated GGUF stream (expected {n}B at {f.tell()}, total={total_len}B)")
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"Truncated GGUF stream (expected {n}B, got {len(buf)}B)")
    return buf


def _read_str(f: BinaryIO, *, max_bytes: int = MAX_STR_BYTES, total_len: int | None = None) -> str:
    (slen,) = struct.unpack("<Q", _read_exact(f, 8, total_len=total_len))
    if slen > max_bytes:
        raise ValueError(f"GGUF string length {slen} exceeds cap {max_bytes}")
    return _read_exact(f, slen, total_len=total_len).decode("utf-8", errors="replace")


def _skip_exact(f: BinaryIO, n: int, *, total_len: int | None = None) -> None:
    if n < 0:
        raise ValueError(f"Negative GGUF skip size: {n}")
    if n == 0:
        return
    if total_len is not None:
        cur = f.tell()
        if cur + n > total_len:
            raise EOFError(f"Truncated GGUF stream (seek +{n}B past {total_len}B)")
    f.seek(n, os.SEEK_CUR)


def _read_kv_val(
    f: BinaryIO,
    vtype: int,
    *,
    total_len: int | None = None,
    depth: int = 0,
) -> Any:
    if vtype in _SCALAR_FMT:
        fmt, sz = _SCALAR_FMT[vtype]
        return struct.unpack(fmt, _read_exact(f, sz, total_len=total_len))[0]
    if vtype == 8:
        return _read_str(f, max_bytes=MAX_STR_BYTES, total_len=total_len)
    if vtype == 9:
        if depth >= MAX_ARRAY_DEPTH:
            raise ValueError(f"GGUF array nesting depth exceeded {MAX_ARRAY_DEPTH}")
        et, cnt = struct.unpack("<IQ", _read_exact(f, 12, total_len=total_len))
        if cnt > MAX_ARRAY_COUNT:
            raise ValueError(f"GGUF array count {cnt} exceeds cap {MAX_ARRAY_COUNT}")
        if et in _SCALAR_FMT:
            fmt, sz = _SCALAR_FMT[et]
            nbytes = cnt * sz
            if cnt <= 256:
                return list(struct.unpack("<" + fmt[1] * cnt, _read_exact(f, nbytes, total_len=total_len)))
            _skip_exact(f, nbytes, total_len=total_len)
            return None
        if et == 8:
            if total_len is not None and f.tell() + cnt * 8 > total_len:
                raise EOFError(f"Truncated GGUF string array of {cnt} items")
            for _ in range(cnt):
                (slen,) = struct.unpack("<Q", _read_exact(f, 8, total_len=total_len))
                if slen > MAX_STR_BYTES:
                    raise ValueError(f"GGUF string element length {slen} exceeds cap {MAX_STR_BYTES}")
                _skip_exact(f, slen, total_len=total_len)
            return None
        if et == 9:
            if total_len is not None and f.tell() + cnt * 12 > total_len:
                raise EOFError(f"Truncated GGUF nested array of {cnt} items")
            for _ in range(cnt):
                _read_kv_val(f, et, total_len=total_len, depth=depth + 1)
            return None
        raise ValueError(f"Unsupported GGUF array element type: {et}")
    raise ValueError(f"Unsupported GGUF value type: {vtype}")


def _is_projector_tensor(tname: str) -> bool:
    low = tname.lower()
    return (
        low.startswith(("vision.", "clip.", "mmproj.", "visual.", "v."))
        or "mm_projector" in low
        or "vision_model" in low
    )


def _parse_gguf_stream(
    f: BinaryIO,
    *,
    total_len: int | None,
    source_label: str,
    file_bytes: int | None = None,
    allow_partial_header: bool = False,
    remote_total_bytes: int | None = None,
) -> dict[str, Any]:
    """Pure-stdlib GGUF v2/v3 header + tensor table parser on any seekable BinaryIO stream."""
    if _read_exact(f, 4, total_len=total_len) != _GGUF_MAGIC:
        raise ValueError(f"Not a valid GGUF file: {source_label}")
    version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(f, 20, total_len=total_len))
    if version not in (2, 3):
        raise ValueError(f"Unsupported GGUF version: {version}")
    if kv_count > MAX_KV_COUNT or tensor_count > MAX_TENSOR_COUNT:
        raise ValueError(
            f"Unreasonable GGUF header counts: tensors={tensor_count} (max {MAX_TENSOR_COUNT}), "
            f"kvs={kv_count} (max {MAX_KV_COUNT})"
        )

    meta: dict[str, Any] = {}
    dtype_bytes: dict[str, int] = {}
    compute_dtype_bytes: dict[str, int] = {}
    total_b = token_embd_b = ple_emb_b = output_b = exp_b = proj_b = total_params = 0
    vocab_size = 0
    expert_ff_dim = 0
    ssm_conv_channels = 0
    ple_conv_channels = 0
    partial_header = False
    tensor_entries: list[tuple[str, str, int, int, int, int]] = []
    data_offset: int | None = None

    try:
        for _ in range(kv_count):
            k = _read_str(f, max_bytes=MAX_KEY_BYTES, total_len=total_len)
            (vt,) = struct.unpack("<I", _read_exact(f, 4, total_len=total_len))
            meta[k] = _read_kv_val(f, vt, total_len=total_len)

        is_bitnet_arch = str(meta.get("general.architecture") or "").lower().startswith("bitnet")
        for _ in range(tensor_count):
            tname = _read_str(f, max_bytes=MAX_KEY_BYTES, total_len=total_len)
            (ndims,) = struct.unpack("<I", _read_exact(f, 4, total_len=total_len))
            if ndims > MAX_NDIMS:
                raise ValueError(f"Unreasonable GGUF tensor ndims={ndims} for {tname}")
            dims = struct.unpack("<" + "Q" * ndims, _read_exact(f, 8 * ndims, total_len=total_len))
            tid, _offset = struct.unpack("<IQ", _read_exact(f, 12, total_len=total_len))
            if tid == 36 and is_bitnet_arch:
                t_label, blk_sz, t_sz = "I2_S", 128, 32
            else:
                t_label, blk_sz, t_sz = _GGML_TYPES.get(tid, (f"UNKNOWN_{tid}", 1, 0))
            n_el = 1
            for d in dims:
                n_el *= int(d)
            total_params += n_el
            if t_label == "I2_S":
                nb = ((n_el + blk_sz - 1) // blk_sz) * t_sz + 32
            else:
                nb = ((n_el + blk_sz - 1) // blk_sz) * t_sz if t_sz > 0 else 0
            total_b += nb
            dtype_bytes[t_label] = dtype_bytes.get(t_label, 0) + nb
            tensor_entries.append((tname, t_label, int(_offset), nb, blk_sz, t_sz))
            low = tname.lower()
            if _is_projector_tensor(tname):
                proj_b += nb
            elif "per_layer_embd" in low or "per_layer_token" in low:
                ple_emb_b += nb
            elif "token_embd" in low and "norm" not in low:
                compute_dtype_bytes[t_label] = compute_dtype_bytes.get(t_label, 0) + nb
                token_embd_b += nb
                if len(dims) == 2 and vocab_size == 0:
                    vocab_size = int(max(dims[0], dims[1]))
            elif low in ("output.weight", "lm_head.weight") or (low.startswith("output.") and "norm" not in low):
                compute_dtype_bytes[t_label] = compute_dtype_bytes.get(t_label, 0) + nb
                output_b += nb
                if len(dims) == 2 and vocab_size == 0:
                    vocab_size = int(max(dims[0], dims[1]))
            elif "_exps" in low:
                compute_dtype_bytes[t_label] = compute_dtype_bytes.get(t_label, 0) + nb
                exp_b += nb
                if "ffn_down_exps" in low and len(dims) >= 2 and expert_ff_dim == 0:
                    expert_ff_dim = int(dims[0])
            else:
                compute_dtype_bytes[t_label] = compute_dtype_bytes.get(t_label, 0) + nb
                if "ssm_conv1d" in low and len(dims) == 2 and ssm_conv_channels == 0:
                    ssm_conv_channels = int(max(dims[0], dims[1]))
                elif "ple_conv1d" in low and len(dims) == 2 and ple_conv_channels == 0:
                    ple_conv_channels = int(max(dims[0], dims[1]))
    except EOFError:
        if (
            allow_partial_header
            and remote_total_bytes is not None
            and total_len is not None
            and remote_total_bytes > total_len
            and "general.architecture" in meta
        ):
            partial_header = True
        else:
            raise

    if not partial_header:
        try:
            align = max(1, int(meta.get("general.alignment") or 32))
            cur_pos = f.tell()
            data_offset = ((cur_pos + align - 1) // align) * align
        except Exception:
            data_offset = None

    emb_b = token_embd_b + ple_emb_b + output_b
    eff_file_bytes = int(
        remote_total_bytes
        if remote_total_bytes is not None
        else (file_bytes if file_bytes is not None else (total_len or total_b))
    )
    return {
        "source_label": source_label,
        "meta": meta,
        "dtype_bytes": dtype_bytes,
        "compute_dtype_bytes": compute_dtype_bytes,
        "total_b": total_b,
        "emb_b": emb_b,
        "token_embd_b": token_embd_b,
        "ple_emb_b": ple_emb_b,
        "output_b": output_b,
        "exp_b": exp_b,
        "proj_b": proj_b,
        "total_params": total_params,
        "file_bytes": eff_file_bytes,
        "partial_header": partial_header,
        "vocab_size": vocab_size,
        "expert_ff_dim": expert_ff_dim,
        "ssm_conv_channels": ssm_conv_channels,
        "ple_conv_channels": ple_conv_channels,
        "tensor_entries": tensor_entries,
        "data_offset": data_offset,
    }


def _parse_single_gguf_raw(path: Path) -> dict[str, Any]:
    """Pure-stdlib GGUF v2/v3 header + tensor table parser returning raw metadata & byte sums."""
    fsize = path.stat().st_size
    with path.open("rb") as f:
        parsed = _parse_gguf_stream(
            f,
            total_len=fsize,
            source_label=path.name,
            file_bytes=fsize,
        )
    parsed["path"] = path
    return parsed


def _gguf_kv_layout(
    meta: dict[str, Any],
    arch: str,
    *,
    n_backbone_layers: int,
    loop_count: int,
    loop_start: int,
    loop_end: int,
    rec_flags: Sequence[bool] | None,
    swa: int,
    h_kv: int,
    dk_full: int,
    dv_full: int,
) -> dict[str, int] | None:
    """Exact per-layer K+V cache layout from GGUF metadata (mirrors llama.cpp llama_hparams / llama_kv_cache).

    llama.cpp stores n_head_kv(il) * (n_embd_head_k(il) + n_embd_head_v(il)) elements per cached token for
    every layer that owns a cache. Sliding-window layers use attention.key_length_swa / value_length_swa,
    layers whose head_count_kv entry is 0 are recurrent (LFM2 shortconv) and own no cache, and the trailing
    attention.shared_kv_layers layers reuse an earlier layer's cache (Gemma-4 E2B / E4B). Returns None when
    the file carries none of that per-layer metadata, or when the attention / sliding-window layer set is
    only known heuristically, so the caller keeps its single-geometry estimate unchanged.
    """
    n = int(n_backbone_layers)
    if n <= 0:
        return None

    def _pos_int(key: str) -> int:
        val = meta.get(f"{arch}.attention.{key}")
        return int(val) if isinstance(val, int) and not isinstance(val, bool) and val > 0 else 0

    hkv_raw = meta.get(f"{arch}.attention.head_count_kv")
    hkv_list = [int(x or 0) for x in hkv_raw[:n]] if isinstance(hkv_raw, list) and len(hkv_raw) >= n else None
    swa_pat = meta.get(f"{arch}.attention.sliding_window_pattern")
    swa_flags = (
        [bool(x) for x in swa_pat[:n]] if (swa > 0 and isinstance(swa_pat, list) and len(swa_pat) >= n) else None
    )
    kl_swa = _pos_int("key_length_swa")
    vl_swa = _pos_int("value_length_swa")
    shared = _pos_int("shared_kv_layers")
    if not 0 < shared <= n - 2:  # llama.cpp requires at least two cache-owning layers
        shared = 0
    if hkv_list is None and swa_flags is None and kl_swa <= 0 and vl_swa <= 0 and shared <= 0:
        return None
    if swa > 0 and swa_flags is None:
        return None
    if hkv_list is not None and any(h <= 0 for h in hkv_list):
        attn = [h > 0 for h in hkv_list]  # llama.cpp LFM2: is_recr(il) == (n_head_kv(il) == 0)
        if rec_flags is not None:
            attn = [a and not bool(r) for a, r in zip(attn, rec_flags)]
    elif rec_flags is not None:
        attn = [not bool(r) for r in rec_flags]
    else:
        return None

    dk_swa = kl_swa if kl_swa > 0 else dk_full
    dv_swa = vl_swa if vl_swa > 0 else dv_full
    n_own = n - shared
    n_kv = n_swa = n_rec = n_sh = n_sh_swa = 0
    el_glob = el_swa = 0
    for il in range(n):
        w = loop_count if (loop_count > 1 and loop_start <= il < loop_end) else 1
        if not attn[il]:
            n_rec += w
            continue
        is_swa = swa_flags is not None and swa_flags[il]
        if il >= n_own:
            n_sh += w
            n_sh_swa += w if is_swa else 0
            continue
        hk = hkv_list[il] if hkv_list is not None else h_kv
        n_kv += w
        if is_swa:
            n_swa += w
            el_swa += w * hk * (dk_swa + dv_swa)
        else:
            el_glob += w * hk * (dk_full + dv_full)
    if n_kv <= 0:
        return None
    n_glob = n_kv - n_swa
    e_swa = (el_swa + n_swa // 2) // n_swa if n_swa > 0 else 0
    e_glob = (el_glob + n_glob // 2) // n_glob if n_glob > 0 else e_swa
    return dict(
        n_kv=n_kv,
        n_swa=n_swa,
        n_recurrent=n_rec,
        kv_elems=e_glob,
        kv_elems_swa=0 if e_swa == e_glob else e_swa,
        n_shared=n_sh,
        n_swa_shared=n_sh_swa,
    )


def _build_fit_spec_from_parsed(
    parsed_shards: Sequence[dict[str, Any]],
    *,
    default_stem: str,
    source: str,
    shard_count_override: int | None = None,
    mm_parsed: dict[str, Any] | None = None,
) -> FitModelSpec:
    """Build a FitModelSpec from one or more parsed GGUF header/tensor dicts."""
    if not parsed_shards:
        raise ValueError("No parsed GGUF shards supplied")

    meta: dict[str, Any] = {}
    dtype_bytes: dict[str, int] = {}
    compute_dtype_bytes: dict[str, int] = {}
    total_b = emb_b = token_embd_b = ple_emb_b = output_b = exp_b = proj_b = total_params = total_file_bytes = 0
    any_partial = False
    for ps in parsed_shards:
        for k, v in ps["meta"].items():
            if k not in meta or meta[k] is None:
                meta[k] = v
        total_b += int(ps["total_b"])
        emb_b += int(ps["emb_b"])
        if "token_embd_b" in ps or "ple_emb_b" in ps or "output_b" in ps:
            token_embd_b += int(ps.get("token_embd_b", 0))
            ple_emb_b += int(ps.get("ple_emb_b", 0))
            output_b += int(ps.get("output_b", 0))
        else:
            token_embd_b += int(ps["emb_b"])
        exp_b += int(ps["exp_b"])
        proj_b += int(ps["proj_b"])
        total_params += int(ps["total_params"])
        total_file_bytes += int(ps["file_bytes"])
        if ps.get("partial_header"):
            any_partial = True
        for t_lbl, nb in ps["dtype_bytes"].items():
            dtype_bytes[t_lbl] = dtype_bytes.get(t_lbl, 0) + int(nb)
        for t_lbl, nb in ps.get("compute_dtype_bytes", ps["dtype_bytes"]).items():
            compute_dtype_bytes[t_lbl] = compute_dtype_bytes.get(t_lbl, 0) + int(nb)

    if mm_parsed is not None:
        mm_bytes = int(mm_parsed["total_b"]) or int(mm_parsed["file_bytes"])
        proj_b += mm_bytes
        total_b += mm_bytes
        total_params += int(mm_parsed["total_params"])
        total_file_bytes += int(mm_parsed["file_bytes"])

    arch = str(meta.get("general.architecture") or "unknown")
    model_name = str(meta.get("general.name") or default_stem)

    def _meta_int(key: str, default: int = 0) -> int:
        v = meta.get(key)
        if isinstance(v, list) and v:
            nums = [int(x) for x in v if x is not None]
            return int(max(nums)) if nums else default
        return int(v) if v is not None else default

    def _arch_int(suffix: str, default: int = 0) -> int:
        return _meta_int(f"{arch}.{suffix}", default)

    n_layers = max(1, _arch_int("block_count", 32))
    n_exp = _arch_int("expert_count", 0)
    k_act = _arch_int("expert_used_count", 0)
    h_kv = max(1, _arch_int("attention.head_count_kv", 4))
    # llama.cpp defaults the head dim to embedding_length / head_count when attention.key_length is absent
    # (LFM2: 2048 / 32 = 64); the historical 128 is kept only when head_count is absent as well.
    hq_raw = meta.get(f"{arch}.attention.head_count")
    if isinstance(hq_raw, list):
        hq_raw = hq_raw[0] if hq_raw else 0
    h_q = int(hq_raw) if isinstance(hq_raw, int) and not isinstance(hq_raw, bool) else 0
    key_len = _arch_int("attention.key_length", 0)
    emb_len = _arch_int("embedding_length", 0)
    if key_len <= 0 and h_q > 0 and emb_len >= h_q:
        key_len = emb_len // h_q
    dkq = max(32, key_len if key_len > 0 else 128)
    dv = _arch_int("attention.value_length", 0) or dkq
    swa = _arch_int("attention.sliding_window", 0)
    d_model = max(256, _arch_int("embedding_length", 2048))
    native_ctx = max(8192, _arch_int("context_length", 32768) or 32768)

    # DeepSeek MLA KV compression: (kv_lora_rank + qk_rope_head_dim) per layer per token
    kv_lora_rank = (
        _arch_int("attention.kv_lora_rank", 0)
        or _arch_int("kv_lora_rank", 0)
        or _meta_int("kv_lora_rank", 0)
    )
    qk_rope_head_dim = (
        _arch_int("attention.qk_rope_head_dim", 0)
        or _arch_int("qk_rope_head_dim", 0)
        or _meta_int("qk_rope_head_dim", 0)
        or _arch_int("rope.dimension_count", 0)
        or _meta_int("rope.dimension_count", 0)
    )
    is_mla = kv_lora_rank > 0
    if is_mla:
        kv_elems = max(1, kv_lora_rank + max(0, qk_rope_head_dim))
    else:
        kv_elems = max(128, h_kv * (dkq + dv))

    mib = 1024.0 * 1024.0
    total_mib = max(1.0, total_b / mib) if total_b > 0 else max(1.0, total_file_bytes / mib)
    emb_mib = emb_b / mib
    exp_mib = exp_b / mib
    proj_mib = proj_b / mib
    shared_mib = max(1.0, total_mib - emb_mib - exp_mib - proj_mib)

    tie_flag: bool | None = None
    for tk in (f"{arch}.tie_word_embeddings", "general.tie_word_embeddings", "tie_word_embeddings"):
        if tk in meta and meta[tk] is not None:
            tie_flag = bool(meta[tk])
            break

    if output_b > 0:
        tied = False
        lm_head_b = output_b
        lookup_emb_b = token_embd_b + ple_emb_b
    elif token_embd_b > 0:
        if any_partial and tie_flag is False:
            tied = False
            lm_head_b = 0
            lookup_emb_b = token_embd_b + ple_emb_b
        else:
            tied = True
            lm_head_b = token_embd_b
            lookup_emb_b = ple_emb_b
    else:
        tied = bool(tie_flag) if tie_flag is not None else False
        lm_head_b = 0
        lookup_emb_b = ple_emb_b

    lm_head_mib = lm_head_b / mib
    lookup_emb_mib = lookup_emb_b / mib
    _dom_src = compute_dtype_bytes if compute_dtype_bytes else dtype_bytes
    dom_quant = max(_dom_src.items(), key=lambda kv: kv[1])[0] if _dom_src else "Q4_K"
    if not dtype_bytes:
        ft = meta.get("general.file_type")
        _ft_map = {
            0: "F32",
            1: "F16",
            2: "Q4_0",
            3: "Q4_1",
            7: "Q8_0",
            10: "Q2_K",
            11: "Q3_K",
            12: "Q3_K",
            13: "Q3_K",
            14: "Q4_K_S",
            15: "Q4_K_M",
            16: "Q5_K",
            17: "Q5_K",
            18: "Q6_K",
            30: "BF16",
        }
        if isinstance(ft, int) and ft in _ft_map:
            dom_quant = _ft_map[ft]
        else:
            q_match = re.search(
                r"(IQ[1-4]_[A-Z0-9]+|TQ[12]_0|MXFP4|NVFP4|Q[1-8]_[A-Z0-9_]+|BF16|F16|F32)",
                default_stem.upper(),
            )
            if q_match:
                dom_quant = q_match.group(1)

    loop_count = max(
        1,
        _arch_int("loop.count", 0)
        or _arch_int("num_loops", 0)
        or _arch_int("loop_count", 0)
        or _arch_int("n_loop", 0)
        or _meta_int("loop.count", 0)
        or _meta_int("num_loops", 0)
        or 1,
    )
    loop_start = 0
    loop_end = 0
    loop_extra_shared_b = 0
    loop_extra_exp_b = 0
    if loop_count > 1:
        raw_start = -1
        for sk in (f"{arch}.loop.start", f"{arch}.loop_start", "loop.start"):
            if sk in meta and meta[sk] is not None:
                raw_start = _meta_int(sk, -1)
                break
        raw_end = -1
        for ek in (f"{arch}.loop.end", f"{arch}.loop_end", "loop.end"):
            if ek in meta and meta[ek] is not None:
                raw_end = _meta_int(ek, -1)
                break
        if 0 <= raw_start < raw_end <= n_layers:
            loop_start = raw_start
            loop_end = raw_end
        else:
            # Full-model looping (e.g., `<arch>.num_loops` without explicit core span)
            loop_start = 0
            loop_end = n_layers

        for ps in parsed_shards:
            for tentry in ps.get("tensor_entries") or ():
                tname = str(tentry[0])
                nb = int(tentry[3])
                if nb <= 0:
                    continue
                low = tname.lower()
                if (
                    _is_projector_tensor(tname)
                    or "per_layer_embd" in low
                    or "per_layer_token" in low
                    or ("token_embd" in low and "norm" not in low)
                    or low in ("output.weight", "lm_head.weight")
                    or (low.startswith("output.") and "norm" not in low)
                ):
                    continue
                m_blk = _RE_BLK_TENSOR.match(tname)
                if m_blk is None:
                    continue
                bi = int(m_blk.group(1))
                if not (loop_start <= bi < loop_end):
                    continue
                suf_low = m_blk.group(2).lower()
                if "_exps" in suf_low:
                    loop_extra_exp_b += nb * (loop_count - 1)
                elif suf_low.startswith("loop_") or ".loop_" in suf_low:
                    # Loop controllers execute on passes 1..loop_count-1 (total loop_count - 1 times;
                    # 1x is already inside physical shared_weight_mib).
                    loop_extra_shared_b += nb * max(0, loop_count - 2)
                else:
                    loop_extra_shared_b += nb * (loop_count - 1)

    _re_hc_tensor = re.compile(r"(?:^|\.)(?:hc_|mhc_|hyper_conn|output_hc_)", re.IGNORECASE)
    hc_count = _arch_int("hyper_connection.count", 0) or _arch_int("mhc.count", 0)
    hc_low_rank = _arch_int("hyper_connection.low_rank", 0) or _arch_int("mhc.low_rank", 0)

    nextn_predict_layers = max(
        0,
        _arch_int("nextn_predict_layers", 0)
        or _meta_int("nextn_predict_layers", 0),
    )
    has_tensor_entries = any(bool(ps.get("tensor_entries")) for ps in parsed_shards)
    if nextn_predict_layers == 0 and has_tensor_entries:
        nextn_blks_seen: set[int] = set()
        for ps in parsed_shards:
            for tentry in ps.get("tensor_entries") or ():
                m_blk = _RE_BLK_TENSOR.match(str(tentry[0]))
                if m_blk is not None and ".nextn." in f".{m_blk.group(2).lower()}":
                    nextn_blks_seen.add(int(m_blk.group(1)))
        if nextn_blks_seen and len(nextn_blks_seen) < n_layers:
            nextn_predict_layers = len(nextn_blks_seen)

    n_backbone_layers = (
        n_layers - nextn_predict_layers
        if (0 < nextn_predict_layers < n_layers)
        else n_layers
    )
    nextn_start = n_backbone_layers

    nextn_shared_b = 0
    nextn_exp_b = 0
    hc_active_b = 0
    ssm_layers_seen: set[int] = set()
    if has_tensor_entries:
        for ps in parsed_shards:
            for tentry in ps.get("tensor_entries") or ():
                tname = str(tentry[0])
                nb = int(tentry[3])
                if nb <= 0:
                    continue
                low = tname.lower()
                if (
                    _is_projector_tensor(tname)
                    or "per_layer_embd" in low
                    or "per_layer_token" in low
                    or ("token_embd" in low and "norm" not in low)
                    or low in ("output.weight", "lm_head.weight")
                    or (low.startswith("output.") and "norm" not in low)
                ):
                    continue
                m_blk = _RE_BLK_TENSOR.match(tname)
                if m_blk is not None:
                    bi = int(m_blk.group(1))
                    suf_low = m_blk.group(2).lower()
                    is_nextn_t = (bi >= nextn_start) or suf_low.startswith("nextn.") or (".nextn." in suf_low)
                    if is_nextn_t:
                        if "_exps" in suf_low:
                            nextn_exp_b += nb
                        else:
                            nextn_shared_b += nb
                        continue
                    if suf_low.startswith("ssm_") or ".ssm_" in suf_low:
                        ssm_layers_seen.add(bi)
                    if "_exps" not in suf_low and _re_hc_tensor.search(suf_low):
                        hc_active_b += nb
                elif _re_hc_tensor.search(low):
                    hc_active_b += nb
    elif nextn_predict_layers > 0 and n_layers > nextn_predict_layers:
        frac_nextn = float(nextn_predict_layers) / float(n_layers)
        nextn_shared_b = int(round((shared_mib * mib) * frac_nextn))
        nextn_exp_b = int(round(float(exp_b) * frac_nextn))

    nextn_shared_mib = nextn_shared_b / mib
    nextn_exp_mib = nextn_exp_b / mib
    hc_weight_mib = hc_active_b / mib

    loop_extra_shared_mib = loop_extra_shared_b / mib
    loop_extra_exp_mib = loop_extra_exp_b / mib
    n_logical = (
        n_backbone_layers + (loop_count - 1) * (loop_end - loop_start)
        if loop_count > 1
        else n_backbone_layers
    )

    rec_mask = meta.get(f"{arch}.attention.recurrent_layers")
    full_attn_int = _arch_int("full_attention_interval", 0)
    is_hybrid_arch = any(tok in arch.lower() for tok in ("qwen35", "lfm2", "qwen4"))
    if isinstance(rec_mask, list) and len(rec_mask) >= n_backbone_layers:
        bb_mask = rec_mask[:n_backbone_layers]
        base_n_rec = sum(1 for flag in bb_mask if bool(flag))
        base_n_kv = sum(1 for flag in bb_mask if not bool(flag))
    elif full_attn_int > 1:
        base_n_kv = max(1, n_backbone_layers // full_attn_int)
        base_n_rec = max(0, n_backbone_layers - base_n_kv)
    elif ssm_layers_seen:
        base_n_rec = len(ssm_layers_seen)
        base_n_kv = max(0, n_backbone_layers - base_n_rec)
    elif is_hybrid_arch:
        base_n_kv = max(1, n_backbone_layers - int(round(n_backbone_layers * 0.75)))
        base_n_rec = max(0, n_backbone_layers - base_n_kv)
    else:
        base_n_kv = n_backbone_layers
        base_n_rec = 0

    if loop_count > 1:
        if isinstance(rec_mask, list) and len(rec_mask) >= n_backbone_layers:
            n_recurrent = sum(
                (loop_count if loop_start <= idx < loop_end else 1)
                for idx, flag in enumerate(rec_mask[:n_backbone_layers])
                if bool(flag)
            )
            n_kv = max(0, n_logical - n_recurrent)
        elif is_hybrid_arch or base_n_rec > 0:
            rec_frac = float(base_n_rec) / float(max(1, n_backbone_layers))
            n_recurrent = int(round(n_logical * rec_frac))
            n_kv = max(1, n_logical - n_recurrent)
        else:
            n_kv = n_logical
            n_recurrent = 0
        swa_pat = meta.get(f"{arch}.attention.sliding_window_pattern")
        if swa > 0 and isinstance(swa_pat, list) and len(swa_pat) == n_layers:
            n_swa = sum(
                (loop_count if loop_start <= idx < loop_end else 1)
                for idx, flag in enumerate(swa_pat)
                if bool(flag)
            )
            n_swa = min(n_kv, n_swa)
        else:
            n_swa = int(round(n_kv * (5.0 / 6.0))) if (swa > 0 and n_kv >= 6) else 0
    else:
        n_kv = base_n_kv
        n_recurrent = base_n_rec
        n_swa = int(round(n_kv * (5.0 / 6.0))) if (swa > 0 and n_kv >= 6) else 0
        if swa > 0 and "dflash" in arch.lower():
            # Block drafters apply the sliding window to every draft layer (no global-attention layers).
            n_swa = n_kv

    # Exact per-layer K+V layout (per-layer head_count_kv, SWA head dims, shared-KV layers) when the GGUF carries it
    if isinstance(rec_mask, list) and len(rec_mask) >= n_backbone_layers:
        rec_flags: list[bool] | None = [bool(flag) for flag in rec_mask[:n_backbone_layers]]
    elif full_attn_int <= 1 and ssm_layers_seen:
        rec_flags = [bi in ssm_layers_seen for bi in range(n_backbone_layers)]
    elif full_attn_int > 1 or is_hybrid_arch:
        rec_flags = None
    else:
        rec_flags = [False] * n_backbone_layers
    kv_layout = None if is_mla else _gguf_kv_layout(
        meta,
        arch,
        n_backbone_layers=n_backbone_layers,
        loop_count=loop_count,
        loop_start=loop_start,
        loop_end=loop_end,
        rec_flags=rec_flags,
        swa=swa,
        h_kv=h_kv,
        dk_full=dkq,
        dv_full=dv,
    )
    kv_elems_swa = n_kv_shared = n_swa_shared = 0
    if kv_layout is not None:
        n_kv = kv_layout["n_kv"]
        n_swa = kv_layout["n_swa"]
        n_recurrent = kv_layout["n_recurrent"]
        kv_elems = kv_layout["kv_elems"]
        kv_elems_swa = kv_layout["kv_elems_swa"]
        n_kv_shared = kv_layout["n_shared"]
        n_swa_shared = kv_layout["n_swa_shared"]

    # Constant per-sequence GDN/SSM recurrent state + conv ring state (+ PLE conv1d state)
    ssm_state_size = _arch_int("ssm.state_size", 0)
    ssm_inner_size = _arch_int("ssm.inner_size", 0)
    ssm_group_count = _arch_int("ssm.group_count", 0)
    ssm_conv_kernel = _arch_int("ssm.conv_kernel", 0)
    ssm_conv_ch = max((int(ps.get("ssm_conv_channels") or 0) for ps in parsed_shards), default=0)
    ple_conv_ch = max((int(ps.get("ple_conv_channels") or 0) for ps in parsed_shards), default=0)

    rec_state_b = 0
    if n_recurrent > 0 and ssm_state_size > 0 and ssm_inner_size > 0:
        s_bytes_per_layer = ssm_state_size * ssm_inner_size * 4
        conv_ch = (
            ssm_conv_ch
            if ssm_conv_ch > 0
            else (
                ssm_inner_size + 2 * ssm_group_count * ssm_state_size
                if ssm_group_count > 0
                else ssm_inner_size
            )
        )
        r_bytes_per_layer = max(0, ssm_conv_kernel - 1) * conv_ch * 4 if ssm_conv_kernel > 1 else 0
        rec_state_b += n_recurrent * (s_bytes_per_layer + r_bytes_per_layer)

    ple_layers_meta = meta.get(f"{arch}.ple.layers")
    n_ple_conv_layers = (
        len(ple_layers_meta)
        if isinstance(ple_layers_meta, list)
        else (1 if ple_conv_ch > 0 else 0)
    )
    ple_conv_kernel = _arch_int("ple.conv_kernel", 0)
    ple_ngram = max(1, _arch_int("ple.ngram_size", 1))
    if n_ple_conv_layers > 0 and ple_conv_kernel > 1:
        eff_ple_ch = ple_conv_ch if ple_conv_ch > 0 else max(1, hc_count) * d_model
        rec_state_b += n_ple_conv_layers * ple_ngram * (ple_conv_kernel - 1) * eff_ple_ch * 4
    recurrent_state_mib = rec_state_b / mib

    # Sparse-attention Lightning Indexer key / kpool elements per KV layer per token
    idx_klen = _arch_int("attention.indexer.key_length", 0) or _arch_int("indexer.key_length", 0)
    idx_top_k = _arch_int("attention.indexer.top_k", 0) or _arch_int("indexer.top_k", 0)
    comp_ratios = meta.get(f"{arch}.attention.compress_ratios")
    has_compress_kpool = isinstance(comp_ratios, list) and any(
        int(x or 0) > 1 for x in comp_ratios[:n_backbone_layers]
    )
    idx_kpool_elems = (idx_klen * 2) if (idx_klen > 0 and has_compress_kpool) else max(0, idx_klen)

    if total_params > 0:
        params_b = round(total_params / 1e9, 2)
    else:
        bpw_est = QUANT_BYTES_PER_WEIGHT.get(dom_quant.upper(), 0.62)
        params_b = round(((total_mib * mib) / max(0.15, bpw_est)) / 1e9, 2)
    gamma = float(_EMPIRICAL_MRC_GAMMA.get(arch.lower(), 0.31))

    vocab_from_shards = max((int(ps.get("vocab_size") or 0) for ps in parsed_shards), default=0)
    expert_ff_from_shards = max((int(ps.get("expert_ff_dim") or 0) for ps in parsed_shards), default=0)
    vocab_size = max(0, _arch_int("vocab_size", 0) or _meta_int("vocab_size", 0) or vocab_from_shards)
    dense_ff_dim = max(0, _arch_int("feed_forward_length", 0))
    expert_ff_dim = max(0, _arch_int("expert_feed_forward_length", 0) or expert_ff_from_shards)

    return FitModelSpec(
        model_name=model_name,
        quant=dom_quant,
        params_b=max(0.1, params_b),
        total_weight_mib=round(total_mib, 2),
        shared_weight_mib=round(shared_mib, 2),
        expert_weight_mib=round(exp_mib, 2),
        token_embd_mib=round(lookup_emb_mib, 2),
        architecture=arch,
        expert_count=n_exp,
        experts_active=k_act,
        n_layers=n_layers,
        n_kv_layers=n_kv,
        n_swa_layers=n_swa,
        sliding_window=swa,
        kv_elems_per_layer_per_token=kv_elems,
        d_model=d_model,
        native_ctx=native_ctx,
        mrc_gamma=gamma,
        source=source,
        vision_projector_mib=round(proj_mib, 2),
        shard_count=int(shard_count_override if shard_count_override is not None else len(parsed_shards)),
        is_mla=is_mla,
        kv_lora_rank=kv_lora_rank,
        lm_head_mib=round(lm_head_mib, 2),
        tied_embeddings=tied,
        vocab_size=vocab_size,
        dense_ff_dim=dense_ff_dim,
        expert_ff_dim=expert_ff_dim,
        local_paths=tuple(str(ps["path"]) for ps in parsed_shards if ps.get("path") is not None),
        loop_count=loop_count,
        loop_start=loop_start,
        loop_end=loop_end,
        loop_extra_shared_mib=round(loop_extra_shared_mib, 2),
        loop_extra_expert_mib=round(loop_extra_exp_mib, 2),
        ple_emb_mib=round(ple_emb_b / mib, 2),
        nextn_predict_layers=nextn_predict_layers,
        nextn_shared_weight_mib=round(nextn_shared_mib, 2),
        nextn_expert_weight_mib=round(nextn_exp_mib, 2),
        hc_weight_mib=round(hc_weight_mib, 2),
        hc_count=hc_count,
        hc_low_rank=hc_low_rank,
        n_recurrent_layers=n_recurrent,
        recurrent_state_mib=round(recurrent_state_mib, 2),
        indexer_kpool_elems_per_layer_per_token=idx_kpool_elems,
        indexer_top_k=idx_top_k,
        kv_elems_swa_per_layer_per_token=kv_elems_swa,
        n_kv_shared_layers=n_kv_shared,
        n_swa_shared_layers=n_swa_shared,
    )


def _aggregate_gguf_shards(
    shards: Sequence[Path],
    *,
    mmproj_path: Path | None = None,
) -> FitModelSpec:
    """Aggregate one or more GGUF shard files (plus optional mmproj sidecar) into a FitModelSpec."""
    parsed_shards = [_parse_single_gguf_raw(Path(s)) for s in shards]
    if not parsed_shards:
        raise ValueError("No GGUF shards supplied")

    mm_parsed = _parse_single_gguf_raw(mmproj_path) if (mmproj_path is not None and mmproj_path.is_file()) else None
    first_path = Path(shards[0])
    m_shard = _RE_SHARD_GGUF.match(first_path.name)
    default_stem = m_shard.group("base") if m_shard else first_path.stem

    return _build_fit_spec_from_parsed(
        parsed_shards,
        default_stem=default_stem,
        source=first_path.name,
        mm_parsed=mm_parsed,
    )


def _read_gguf_stdlib_fallback(path: Path) -> FitModelSpec:
    """Pure-stdlib GGUF v2/v3 header + tensor table parser (0 MiB VRAM, zero numpy)."""
    return _aggregate_gguf_shards([path])


def _discover_shard_siblings(path: Path) -> list[Path]:
    """Find all matching multi-shard GGUF files in the same directory sorted by shard index."""
    m = _RE_SHARD_GGUF.match(path.name)
    if m is None:
        return [path]
    base_low = m.group("base").lower()
    total_i = int(m.group("total"))
    found: list[tuple[int, Path]] = []
    for cand in path.parent.glob("*.gguf"):
        cm = _RE_SHARD_GGUF.match(cand.name)
        if cm is not None and cm.group("base").lower() == base_low and int(cm.group("total")) == total_i:
            found.append((int(cm.group("idx")), cand))
    if not found:
        return [path]
    found.sort(key=lambda item: item[0])
    return [item[1] for item in found]


def load_gguf_fit_spec(path: str | Path, *, mmproj_path: str | Path | None = None) -> FitModelSpec:
    """Read a single or multi-shard GGUF model (plus optional mmproj) using pure stdlib."""
    p = Path(path)
    shards = _discover_shard_siblings(p)
    mm_p = Path(mmproj_path) if mmproj_path is not None else None
    return _aggregate_gguf_shards(shards, mmproj_path=mm_p)


def _match_mmproj_sidecar(model_base_name: str, mmproj_candidates: Sequence[Path]) -> Path | None:
    """Match a valid mmproj sidecar in the same directory to a VLM GGUF by stem prefix."""
    stem_low = model_base_name.lower()
    stem_toks = [t for t in re.split(r"[^a-z0-9]+", stem_low) if t and t not in ("gguf", "q4", "q5", "q6", "q8", "k", "m", "s", "f16", "bf16")]
    prefix = "-".join(stem_toks[:2]) if len(stem_toks) >= 2 else (stem_toks[0] if stem_toks else "")
    for cand in mmproj_candidates:
        cand_low = cand.name.lower()
        if prefix and len(prefix) >= 4 and prefix in cand_low:
            try:
                _parse_single_gguf_raw(cand)
                return cand
            except Exception:
                continue
    return None


def scan_models_dir(models_dir: str | Path, *, recursive: bool = True) -> list[FitModelSpec]:
    """Scan a local directory of GGUF files, aggregating multi-shard models and VLM mmproj sidecars."""
    root = Path(models_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Models directory does not exist: {models_dir}")
    pattern_iter = root.rglob("*.gguf") if recursive else root.glob("*.gguf")

    mmproj_by_dir: dict[Path, list[Path]] = {}
    shard_groups: dict[tuple[Path, str, int], list[tuple[int, Path]]] = {}
    single_files: list[Path] = []

    for fp in sorted(pattern_iter):
        low = fp.name.lower()
        if "imatrix" in low:
            continue
        if "mmproj" in low:
            mmproj_by_dir.setdefault(fp.parent, []).append(fp)
            continue
        m = _RE_SHARD_GGUF.match(fp.name)
        if m is not None:
            key = (fp.parent, m.group("base").lower(), int(m.group("total")))
            shard_groups.setdefault(key, []).append((int(m.group("idx")), fp))
        else:
            single_files.append(fp)

    logical_entries: list[tuple[Path, list[Path], str]] = []
    for (_parent, base_low, _total), items in shard_groups.items():
        items.sort(key=lambda it: it[0])
        paths = [it[1] for it in items]
        logical_entries.append((paths[0], paths, base_low))
    for fp in single_files:
        logical_entries.append((fp, [fp], fp.stem))
    logical_entries.sort(key=lambda ent: str(ent[0]))

    specs: list[FitModelSpec] = []
    for first_p, shards, base_name in logical_entries:
        mm_match = _match_mmproj_sidecar(base_name, mmproj_by_dir.get(first_p.parent, ()))
        try:
            specs.append(_aggregate_gguf_shards(shards, mmproj_path=mm_match))
        except Exception:
            continue
    return specs


scan_gguf_dir = scan_models_dir


_MAX_REMOTE_GGUF_INITIAL_BYTES = 256 * 1024
_MAX_REMOTE_GGUF_BYTES = 2 * 1024 * 1024
_MAX_REMOTE_CONFIG_BYTES = 64 * 1024
_MAX_REMOTE_INDEX_BYTES = 2 * 1024 * 1024
_HF_HTTP_TIMEOUT_S = 20.0


def _is_forbidden_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        if _is_forbidden_ip(ip.ipv4_mapped):
            return True
    return bool(
        ip.is_loopback
        or ip.is_private
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
        or not ip.is_global
    )


def _validate_https_url_for_ssrf(
    url: str,
    *,
    resolve_dns: bool = True,
    allow_query: bool = False,
) -> urllib.parse.SplitResult:
    raw_in = str(url)
    if re.search(r"[\x00-\x1f\x7f]", raw_in):
        raise ValueError("Remote URL must not contain ASCII control characters")
    raw = raw_in.strip()
    if not raw:
        raise ValueError("Remote URL must not be empty")
    if not allow_query and ("?" in raw or "#" in raw):
        raise ValueError(f"Remote HF URL must not contain query '?' or fragment '#': {url!r}")
    if "#" in raw:
        raise ValueError(f"Remote URL must not contain fragment '#': {url!r}")
    if "\\" in raw:
        raise ValueError(f"Remote URL must not contain backslash: {url!r}")

    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme.lower() != "https":
        raise ValueError(f"Only https:// remote URLs are allowed (got {parsed.scheme!r}): {url!r}")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError(f"Credentials (user@host) are forbidden in remote URLs: {url!r}")
    host = parsed.hostname
    if not host or not host.strip() or "%" in host or any(ch.isspace() for ch in host):
        raise ValueError(f"Remote URL requires a valid non-empty hostname: {url!r}")
    try:
        port_val = parsed.port
    except ValueError as exc:
        raise ValueError(f"Invalid port in remote URL {url!r}: {exc}") from exc
    if port_val is not None and (port_val < 1 or port_val > 65535):
        raise ValueError(f"Port out of range [1, 65535] in remote URL: {url!r}")

    if not allow_query:
        for seg in parsed.path.split("/"):
            decoded = urllib.parse.unquote(seg)
            if seg in (".", "..") or decoded in (".", "..") or ".." in decoded or "\\" in decoded:
                raise ValueError(f"Unsafe path traversal segment '..' in remote URL: {url!r}")
        if ".." in parsed.path:
            raise ValueError(f"Unsafe '..' sequence in remote URL: {url!r}")

    host_low = host.lower().rstrip(".")
    if (
        host_low in ("localhost", "localhost.localdomain")
        or host_low.endswith((".localhost", ".local", ".internal"))
    ):
        raise ValueError(f"Blocked loopback/local remote hostname {host!r}: {url!r}")
    try:
        lit_ip = ipaddress.ip_address(host_low)
    except ValueError:
        lit_ip = None
    if lit_ip is not None and _is_forbidden_ip(lit_ip):
        raise ValueError(f"Blocked non-public remote IP literal {host!r}: {url!r}")

    if resolve_dns:
        eff_port = port_val or 443
        try:
            addr_infos = socket.getaddrinfo(host_low, eff_port, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise urllib.error.URLError(f"DNS resolution failed for {host_low!r}: {exc}") from exc
        if not addr_infos:
            raise ValueError(f"No IP addresses resolved for remote host {host_low!r}")
        for info in addr_infos:
            sockaddr = info[4]
            if not sockaddr:
                continue
            ip_str = str(sockaddr[0]).split("%", 1)[0]
            ip_obj = ipaddress.ip_address(ip_str)
            if _is_forbidden_ip(ip_obj):
                raise ValueError(f"Blocked remote host {host_low!r} resolving to forbidden IP {ip_str}")

    return parsed


class _ValidatingHTTPRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler enforcing max 5 hops, https:// only, and non-private DNS/IP resolution."""

    max_repeats = MAX_REMOTE_REDIRECTS
    max_redirections = MAX_REMOTE_REDIRECTS

    def _check_and_prepare(self, req: urllib.request.Request, newurl: str) -> tuple[str, int]:
        if not newurl or re.search(r"[\x00-\x1f\x7f]", newurl):
            raise ValueError(f"Invalid redirect Location header: {newurl!r}")
        joined = urllib.parse.urljoin(req.full_url, newurl.strip())
        _validate_https_url_for_ssrf(joined, resolve_dns=True, allow_query=True)
        count = int(getattr(req, "_redirect_count", 0)) + 1
        if count > MAX_REMOTE_REDIRECTS:
            raise ValueError(f"Exceeded max {MAX_REMOTE_REDIRECTS} HTTP redirects for {req.full_url}")
        return joined, count

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        joined, count = self._check_and_prepare(req, newurl)
        new_req = super().redirect_request(req, fp, code, msg, headers, joined)
        if new_req is None:
            return None
        setattr(new_req, "_redirect_count", count)
        old_host = (urllib.parse.urlsplit(req.full_url).hostname or "").lower().rstrip(".")
        new_host = (urllib.parse.urlsplit(new_req.full_url).hostname or "").lower().rstrip(".")
        if old_host != new_host:
            for hdr_dict in (new_req.headers, new_req.unredirected_hdrs):
                for hk in [k for k in hdr_dict if k.lower() == "authorization"]:
                    del hdr_dict[hk]
        return new_req

    def http_error_302(self, req: urllib.request.Request, fp: Any, code: int, msg: str, headers: Any) -> Any:
        if "location" in headers:
            raw_loc = headers["location"]
        elif "uri" in headers:
            raw_loc = headers["uri"]
        else:
            return None
        joined, _ = self._check_and_prepare(req, raw_loc)
        new_req = self.redirect_request(req, fp, code, msg, headers, joined)
        if new_req is None:
            return None
        if hasattr(req, "redirect_dict"):
            visited = new_req.redirect_dict = req.redirect_dict
            if visited.get(joined, 0) >= self.max_repeats:
                raise ValueError(f"Redirect loop detected for {joined}")
        else:
            visited = new_req.redirect_dict = req.redirect_dict = {}
        visited[joined] = visited.get(joined, 0) + 1
        try:
            fp.read(4096)
        except Exception:
            pass
        fp.close()
        return self.parent.open(new_req, timeout=req.timeout)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def _build_hf_opener() -> urllib.request.OpenerDirector:
    opener = urllib.request.OpenerDirector()
    for handler in (
        urllib.request.UnknownHandler(),
        urllib.request.HTTPSHandler(),
        urllib.request.HTTPDefaultErrorHandler(),
        _ValidatingHTTPRedirectHandler(),
        urllib.request.HTTPErrorProcessor(),
    ):
        opener.add_handler(handler)
    return opener


def _get_hf_auth_header(url: str) -> dict[str, str]:
    parsed = urllib.parse.urlsplit(url)
    host_low = (parsed.hostname or "").lower().rstrip(".")
    if not (
        host_low in ("huggingface.co", "hf.co")
        or host_low.endswith((".huggingface.co", ".hf.co"))
    ):
        return {}
    token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if not token:
        return {}
    if re.search(r"[\x00-\x1f\x7f]", token):
        raise ValueError("Invalid control characters in HF_TOKEN / HUGGING_FACE_HUB_TOKEN")
    return {"Authorization": f"Bearer {token}"}


def _open_hf_request(req: urllib.request.Request, *, timeout: float) -> Any:
    _validate_https_url_for_ssrf(req.full_url, resolve_dns=False, allow_query=True)
    urlopen_fn = urllib.request.urlopen
    if getattr(urlopen_fn, "__module__", None) != "urllib.request":
        return urlopen_fn(req, timeout=timeout)
    _validate_https_url_for_ssrf(req.full_url, resolve_dns=True, allow_query=True)
    return _build_hf_opener().open(req, timeout=timeout)


def _parse_hf_uri(hf_uri: str) -> dict[str, str]:
    """Parse hf://org/repo[/file], hf://org/repo@rev[/file], or HTTPS HuggingFace URLs."""
    raw_in = str(hf_uri)
    if re.search(r"[\x00-\x1f\x7f]", raw_in):
        raise ValueError("HF URI must not contain ASCII control characters")
    raw = raw_in.strip()
    if not raw:
        raise ValueError("Empty HF URI")
    if "?" in raw or "#" in raw or "\\" in raw:
        raise ValueError(f"HF URI must not contain '?', '#', or '\\': {hf_uri!r}")
    if ".." in raw or ".." in urllib.parse.unquote(raw):
        raise ValueError(f"HF URI must not contain '..' path traversal: {hf_uri!r}")

    if raw.startswith("hf://"):
        body = raw[len("hf://") :].strip("/")
        parts = [p for p in body.split("/") if p]
        if len(parts) < 2:
            raise ValueError(f"Invalid hf:// URI (expected hf://<org>/<repo>[/<path>]): {hf_uri!r}")
        for seg in parts:
            dec = urllib.parse.unquote(seg)
            if seg in (".", "..") or dec in (".", "..") or "/" in dec or "\\" in dec:
                raise ValueError(f"Unsafe path segment in hf:// URI: {hf_uri!r}")
        org = parts[0]
        repo_part = parts[1]
        if "@" in org or ":" in org:
            raise ValueError(f"Credentials or port syntax not allowed in hf:// org: {hf_uri!r}")
        if "@" in repo_part:
            if repo_part.count("@") > 1:
                raise ValueError(f"Invalid @rev syntax in hf:// URI: {hf_uri!r}")
            repo, rev = repo_part.split("@", 1)
        else:
            repo, rev = repo_part, "main"
        if not org or not repo or not rev or ":" in repo or ":" in rev:
            raise ValueError(f"Invalid hf:// URI (missing org/repo/rev): {hf_uri!r}")
        subpath = "/".join(parts[2:])
        base_resolve = f"https://huggingface.co/{org}/{repo}/resolve/{rev}"
        return {
            "org": org,
            "repo": repo,
            "rev": rev,
            "subpath": subpath,
            "base_resolve": base_resolve,
            "resolve_url": f"{base_resolve}/{subpath}" if subpath else base_resolve,
            "is_hf": "1",
        }

    parsed = _validate_https_url_for_ssrf(raw, resolve_dns=False, allow_query=False)
    host_low = (parsed.hostname or "").lower().rstrip(".")
    netloc_host = f"[{host_low}]" if ":" in host_low else host_low
    netloc_out = f"{netloc_host}:{parsed.port}" if parsed.port else netloc_host
    path_parts = [p for p in parsed.path.split("/") if p]
    if host_low in ("huggingface.co", "www.huggingface.co", "hf.co", "www.hf.co"):
        if len(path_parts) < 2:
            raise ValueError(f"Invalid HuggingFace URL (missing org/repo): {hf_uri!r}")
        org, repo = path_parts[0], path_parts[1]
        if len(path_parts) >= 4 and path_parts[2] in ("resolve", "blob", "raw", "tree"):
            rev = path_parts[3]
            subpath = "/".join(path_parts[4:])
        else:
            rev = "main"
            subpath = "/".join(path_parts[2:])
        base_resolve = f"https://{netloc_out}/{org}/{repo}/resolve/{rev}"
        return {
            "org": org,
            "repo": repo,
            "rev": rev,
            "subpath": subpath,
            "base_resolve": base_resolve,
            "resolve_url": f"{base_resolve}/{subpath}" if subpath else base_resolve,
            "is_hf": "1",
        }

    clean_path = parsed.path.rstrip("/")
    base_url = f"https://{netloc_out}{clean_path}"
    filename = path_parts[-1] if path_parts else ""
    repo_guess = path_parts[-2] if (filename == "config.json" and len(path_parts) >= 2) else (filename or netloc_out)
    return {
        "org": "",
        "repo": repo_guess,
        "rev": "main",
        "subpath": filename,
        "base_resolve": base_url.rsplit("/", 1)[0] if filename == "config.json" else base_url,
        "resolve_url": base_url,
        "is_hf": "",
    }


def _parse_content_range_total(header_val: str | None) -> int | None:
    if not header_val:
        return None
    m = re.search(r"/(\d+)\s*$", header_val.strip())
    if m:
        try:
            val = int(m.group(1))
            return val if val > 0 else None
        except ValueError:
            return None
    return None


def _default_range_fetcher(url: str, start: int, end: int) -> tuple[bytes, int | None]:
    headers = {
        "Range": f"bytes={int(start)}-{int(end)}",
        "Accept-Encoding": "identity",
        "User-Agent": "rooflab/0.3",
    }
    headers.update(_get_hf_auth_header(url))
    req = urllib.request.Request(url, headers=headers, method="GET")
    max_len = max(1, int(end) - int(start) + 1)
    with _open_hf_request(req, timeout=_HF_HTTP_TIMEOUT_S) as resp:
        status = getattr(resp, "status", 200)
        cr_header = resp.headers.get("Content-Range")
        if int(start) > 0 and status == 200 and not cr_header:
            raise ValueError(f"Remote server ignored Range request at offset {start}: {url}")
        data = resp.read(max_len)
        total = _parse_content_range_total(cr_header)
        if total is None:
            cl = resp.headers.get("Content-Length") or resp.headers.get("X-Linked-Size")
            if cl and status == 200:
                try:
                    total = int(cl)
                except ValueError:
                    total = None
        return data, total


def _default_head_content_length(url: str) -> int | None:
    headers = {"Accept-Encoding": "identity", "User-Agent": "rooflab/0.3"}
    headers.update(_get_hf_auth_header(url))
    req = urllib.request.Request(url, headers=headers, method="HEAD")
    try:
        with _open_hf_request(req, timeout=_HF_HTTP_TIMEOUT_S) as resp:
            for hname in ("X-Linked-Size", "Content-Length"):
                val = resp.headers.get(hname)
                if val:
                    try:
                        n = int(val)
                        if n > 0:
                            return n
                    except ValueError:
                        pass
    except ValueError:
        raise
    except Exception:
        pass
    try:
        _, total = _default_range_fetcher(url, 0, 0)
        return total
    except ValueError:
        raise
    except Exception:
        return None


def _default_http_fetcher(url: str, max_bytes: int) -> bytes:
    headers = {"Accept-Encoding": "identity", "User-Agent": "rooflab/0.3"}
    headers.update(_get_hf_auth_header(url))
    req = urllib.request.Request(url, headers=headers, method="GET")
    with _open_hf_request(req, timeout=_HF_HTTP_TIMEOUT_S) as resp:
        raw = resp.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise ValueError(f"Remote metadata exceeds {max_bytes}B cap: {url}")
        return raw


def _invoke_range_fetcher(
    fetcher: Callable[..., Any],
    url: str,
    start: int,
    end: int,
) -> tuple[bytes, int | None, bool]:
    """Call range_fetcher(url, start, end) returning (bytes, total_size_or_None, has_total_tuple)."""
    res = fetcher(url, start, end)
    if isinstance(res, tuple):
        if len(res) < 2:
            raise ValueError("range_fetcher tuple must be (bytes, total_size_or_None)")
        data = bytes(res[0])
        tot = int(res[1]) if res[1] is not None else None
        return data, tot, True
    if isinstance(res, (bytes, bytearray, memoryview)):
        return bytes(res), None, False
    raise TypeError(f"range_fetcher returned unsupported type: {type(res).__name__}")


def _invoke_http_fetcher(fetcher: Callable[..., Any], url: str, max_bytes: int) -> Any:
    """Invoke http_fetcher(url, max_bytes) or 1-arg http_fetcher(url)."""
    try:
        sig = inspect.signature(fetcher)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
        ]
        if len(params) == 1 and params[0].kind != inspect.Parameter.VAR_POSITIONAL:
            return fetcher(url)
    except (TypeError, ValueError):
        pass
    try:
        return fetcher(url, max_bytes)
    except TypeError:
        return fetcher(url)


def _decode_json_payload(payload: Any, *, source: str) -> dict[str, Any]:
    if isinstance(payload, dict):
        return payload
    if isinstance(payload, (bytes, bytearray, memoryview)):
        payload = bytes(payload).decode("utf-8")
    if isinstance(payload, str):
        parsed = json.loads(payload)
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON object from {source}, got {type(parsed).__name__}")
        return parsed
    raise TypeError(f"Unsupported HTTP payload type from {source}: {type(payload).__name__}")


def inspect_remote_hf_gguf(
    hf_uri: str,
    *,
    range_fetcher: Callable[..., Any] | None = None,
    head_fetcher: Callable[[str], int | None] | None = None,
) -> FitModelSpec:
    """Inspect a remote hf:// or HTTPS GGUF via HTTP Range requests (<= 2 MiB header read)."""
    info = _parse_hf_uri(hf_uri)
    resolve_url = info["resolve_url"]
    subpath = info["subpath"] or urllib.parse.urlsplit(resolve_url).path.rsplit("/", 1)[-1]
    filename = subpath.rsplit("/", 1)[-1] if subpath else ""
    if not filename or not filename.lower().endswith(".gguf"):
        raise ValueError(f"Remote GGUF URI must point to a .gguf file: {hf_uri!r}")

    m_shard = _RE_SHARD_GGUF.match(filename)
    shard_count = int(m_shard.group("total")) if m_shard is not None else 1
    if shard_count < 1 or shard_count > MAX_REMOTE_SHARD_COUNT:
        raise ValueError(
            f"Remote GGUF shard_count={shard_count} outside allowed range [1, {MAX_REMOTE_SHARD_COUNT}]"
        )
    if m_shard is not None:
        shard_idx = int(m_shard.group("idx"))
        if shard_idx < 1 or shard_idx > shard_count:
            raise ValueError(f"Invalid remote GGUF shard index {shard_idx} of {shard_count}: {filename!r}")

    fetcher = range_fetcher if range_fetcher is not None else _default_range_fetcher
    supports_total_tuple = range_fetcher is None

    def _fetch_and_parse(url: str, label: str) -> tuple[dict[str, Any], int | None]:
        nonlocal supports_total_tuple
        acc = bytearray()
        next_total = _MAX_REMOTE_GGUF_INITIAL_BYTES
        last_err: Exception | None = None
        remote_total: int | None = None
        while next_total <= _MAX_REMOTE_GGUF_BYTES:
            start = len(acc)
            target_end = min(_MAX_REMOTE_GGUF_BYTES, next_total) - 1
            if remote_total is not None:
                target_end = min(target_end, remote_total - 1)
            if target_end < start:
                break
            chunk, r_tot, has_tuple = _invoke_range_fetcher(fetcher, url, start, target_end)
            if has_tuple:
                supports_total_tuple = True
            if r_tot is not None:
                remote_total = r_tot
            if not chunk:
                if last_err is None:
                    last_err = EOFError(f"Empty response at byte offset {start} for {url}")
                break
            acc.extend(chunk)
            is_last_step = (next_total * 2) > _MAX_REMOTE_GGUF_BYTES or (
                remote_total is not None and len(acc) >= remote_total
            )
            try:
                parsed = _parse_gguf_stream(
                    io.BytesIO(acc),
                    total_len=len(acc),
                    source_label=label,
                    file_bytes=remote_total if remote_total is not None else len(acc),
                    allow_partial_header=is_last_step,
                    remote_total_bytes=remote_total,
                )
                return parsed, remote_total
            except EOFError as exc:
                last_err = exc
                if len(acc) < (target_end + 1):
                    break
                if remote_total is not None and len(acc) >= remote_total:
                    break
                next_total *= 2
        assert last_err is not None
        raise last_err

    parsed_main, main_remote_total = _fetch_and_parse(resolve_url, filename)
    default_stem = m_shard.group("base") if m_shard is not None else filename[:-5]

    if m_shard is not None and shard_count > 1:
        base_name = m_shard.group("base")
        idx_width = len(m_shard.group("idx"))
        total_str = m_shard.group("total")
        url_dir = resolve_url.rsplit("/", 1)[0]
        shard_urls = [
            f"{url_dir}/{base_name}-{i:0{idx_width}d}-of-{total_str}.gguf"
            for i in range(1, shard_count + 1)
        ]

        # If user pointed to shard > 1 and it lacks architecture KV keys, fetch shard 1 metadata too.
        if int(m_shard.group("idx")) != 1 and "general.architecture" not in parsed_main["meta"]:
            try:
                parsed_s1, s1_tot = _fetch_and_parse(shard_urls[0], f"{base_name}-00001-of-{total_str}.gguf")
                for k, v in parsed_s1["meta"].items():
                    if k not in parsed_main["meta"] or parsed_main["meta"][k] is None:
                        parsed_main["meta"][k] = v
                if main_remote_total is None and s1_tot is not None:
                    main_remote_total = s1_tot
            except ValueError:
                raise
            except Exception:
                pass

        # Sum HEAD Content-Length across all N shards if available
        shard_lengths: list[int] = []
        cur_idx = int(m_shard.group("idx"))
        for i, s_url in enumerate(shard_urls, start=1):
            slen: int | None = None
            if head_fetcher is not None:
                try:
                    slen = head_fetcher(s_url)
                except ValueError:
                    raise
                except Exception:
                    slen = None
            elif range_fetcher is None:
                slen = _default_head_content_length(s_url)
            elif supports_total_tuple:
                if i == cur_idx and main_remote_total is not None:
                    slen = main_remote_total
                else:
                    try:
                        _, s_tot, _ = _invoke_range_fetcher(fetcher, s_url, 0, 0)
                        slen = s_tot
                    except ValueError:
                        raise
                    except Exception:
                        slen = None
            if slen is None or int(slen) <= 0:
                shard_lengths = []
                break
            shard_lengths.append(int(slen))

        if len(shard_lengths) == shard_count:
            total_head_bytes = sum(shard_lengths)
            if total_head_bytes > int(parsed_main["total_b"]):
                old_total_b = int(parsed_main["total_b"])
                if old_total_b > 0:
                    extra_b = total_head_bytes - old_total_b
                    non_emb = max(1, old_total_b - int(parsed_main["emb_b"]) - int(parsed_main["proj_b"]))
                    exp_frac = max(0.0, min(1.0, float(parsed_main["exp_b"]) / float(non_emb)))
                    parsed_main["exp_b"] = int(parsed_main["exp_b"]) + int(round(extra_b * exp_frac))
                    parsed_main["total_params"] = int(
                        round(float(parsed_main["total_params"]) * (float(total_head_bytes) / float(old_total_b)))
                    )
                parsed_main["total_b"] = total_head_bytes
                parsed_main["file_bytes"] = total_head_bytes

    return _build_fit_spec_from_parsed(
        [parsed_main],
        default_stem=default_stem,
        source=str(hf_uri).strip(),
        shard_count_override=shard_count,
    )


def _extract_hf_quant_and_bpw(cfg: dict[str, Any], text_cfg: dict[str, Any]) -> tuple[str, float, bool]:
    """Extract (quant_label, bytes_per_weight, is_mlx) from HF config.json."""
    qcfg = cfg.get("quantization_config") or text_cfg.get("quantization_config")
    mlx_qcfg = cfg.get("quantization") if isinstance(cfg.get("quantization"), dict) else None
    is_mlx = mlx_qcfg is not None and "bits" in mlx_qcfg

    if is_mlx and mlx_qcfg is not None:
        bits = int(mlx_qcfg.get("bits") or 4)
        q_lbl = f"MLX{bits}"
        bpw = QUANT_BYTES_PER_WEIGHT.get(q_lbl, (bits / 8.0) * 1.125)
        return q_lbl, bpw, True

    if isinstance(qcfg, dict) and qcfg:
        qmethod = str(qcfg.get("quant_method") or qcfg.get("format") or "").strip().lower()
        bits_raw = qcfg.get("bits") or qcfg.get("w_bit") or qcfg.get("weight_bits")
        bits = int(bits_raw) if bits_raw is not None else 0

        if "awq" in qmethod:
            bits = bits or 4
            q_lbl = "AWQ" if bits == 4 else f"AWQ{bits}"
            return q_lbl, QUANT_BYTES_PER_WEIGHT.get(q_lbl, (bits / 8.0) * 1.125), False
        if "gptq" in qmethod:
            bits = bits or 4
            q_lbl = f"GPTQ{bits}"
            return q_lbl, QUANT_BYTES_PER_WEIGHT.get(q_lbl, (bits / 8.0) * 1.125), False
        if "fp8" in qmethod or "f8" in qmethod:
            return "FP8", 1.0, False
        if "compressed-tensors" in qmethod:
            groups = qcfg.get("config_groups")
            if isinstance(groups, dict):
                for grp in groups.values():
                    if isinstance(grp, dict) and isinstance(grp.get("weights"), dict):
                        wcfg = grp["weights"]
                        nbits = int(wcfg.get("num_bits") or 8)
                        wtype = str(wcfg.get("type") or "").lower()
                        if "float" in wtype and nbits == 8:
                            return "FP8", 1.0, False
                        if nbits == 4:
                            return "W4A16", QUANT_BYTES_PER_WEIGHT["W4A16"], False
                        if nbits == 8:
                            return "W8A16", QUANT_BYTES_PER_WEIGHT["W8A16"], False
            return "W8A16", QUANT_BYTES_PER_WEIGHT["W8A16"], False
        if "bitsandbytes" in qmethod or qcfg.get("load_in_4bit") or qcfg.get("load_in_8bit"):
            if qcfg.get("load_in_4bit") or bits == 4:
                return "BNB4", QUANT_BYTES_PER_WEIGHT["BNB4"], False
            return "BNB8", QUANT_BYTES_PER_WEIGHT["BNB8"], False
        if bits in (4, 8):
            q_lbl = f"INT{bits}"
            return q_lbl, QUANT_BYTES_PER_WEIGHT.get(q_lbl, bits / 8.0), False

    raw_dtype = str(text_cfg.get("torch_dtype") or cfg.get("torch_dtype") or text_cfg.get("dtype") or cfg.get("dtype") or "bfloat16").lower()
    if "float8" in raw_dtype or "fp8" in raw_dtype or "f8_e4m3" in raw_dtype:
        return "FP8", 1.0, False
    if "bfloat16" in raw_dtype or "bf16" in raw_dtype:
        return "BF16", 2.0, False
    if "float16" in raw_dtype or "fp16" in raw_dtype:
        return "F16", 2.0, False
    if "float32" in raw_dtype or "fp32" in raw_dtype:
        return "F32", 4.0, False
    return "BF16", 2.0, False


def inspect_remote_hf_safetensors(
    hf_uri: str,
    *,
    http_fetcher: Callable[..., Any] | None = None,
) -> FitModelSpec:
    """Inspect a remote HuggingFace safetensors/vLLM/SGLang/MLX repo via config.json + optional index.json."""
    info = _parse_hf_uri(hf_uri)
    subpath = info["subpath"].strip("/")
    base_resolve = info["base_resolve"].rstrip("/")
    if info["is_hf"]:
        if subpath and not subpath.endswith(".json"):
            prefix = f"{base_resolve}/{subpath}"
        else:
            prefix = base_resolve
        config_url = f"{prefix}/config.json"
        index_url = f"{prefix}/model.safetensors.index.json"
        single_st_url = f"{prefix}/model.safetensors"
    else:
        if info["resolve_url"].endswith("/config.json"):
            config_url = info["resolve_url"]
            prefix = config_url.rsplit("/", 1)[0]
        else:
            prefix = base_resolve
            config_url = f"{prefix}/config.json"
        index_url = f"{prefix}/model.safetensors.index.json"
        single_st_url = f"{prefix}/model.safetensors"

    fetcher = http_fetcher if http_fetcher is not None else _default_http_fetcher
    cfg = _decode_json_payload(
        _invoke_http_fetcher(fetcher, config_url, _MAX_REMOTE_CONFIG_BYTES),
        source=config_url,
    )

    index_data: dict[str, Any] | None = None
    idx_raw: Any = None
    try:
        idx_raw = _invoke_http_fetcher(fetcher, index_url, _MAX_REMOTE_INDEX_BYTES)
    except (FileNotFoundError, KeyError, urllib.error.HTTPError, urllib.error.URLError):
        idx_raw = None
    if idx_raw:
        try:
            index_data = _decode_json_payload(idx_raw, source=index_url)
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError, TypeError):
            index_data = None

    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
    vis_cfg = cfg.get("vision_config") if isinstance(cfg.get("vision_config"), dict) else {}

    def _cfg_get(key: str, default: Any = None) -> Any:
        if key in text_cfg and text_cfg[key] is not None:
            return text_cfg[key]
        if key in cfg and cfg[key] is not None:
            return cfg[key]
        return default

    def _cfg_int(key: str, default: int = 0) -> int:
        val = _cfg_get(key, None)
        if val is None or isinstance(val, bool):
            return default
        try:
            return int(val)
        except (TypeError, ValueError):
            return default

    arch_list = cfg.get("architectures") if isinstance(cfg.get("architectures"), list) else []
    arch_raw = str(_cfg_get("model_type") or (arch_list[0] if arch_list else "llama")).strip()
    arch_low = arch_raw.lower()

    model_name = str(info["repo"] or arch_raw or "hf-model")
    d_model = max(256, _cfg_int("hidden_size", 0) or _cfg_int("d_model", 0) or _cfg_int("n_embd", 4096))
    n_layers = max(1, _cfg_int("num_hidden_layers", 0) or _cfg_int("n_layer", 0) or _cfg_int("num_layers", 32))
    n_heads = max(1, _cfg_int("num_attention_heads", 0) or _cfg_int("n_head", 32))
    n_kv_heads = max(1, _cfg_int("num_key_value_heads", 0) or n_heads)
    head_dim = max(32, _cfg_int("head_dim", 0) or (d_model // max(1, n_heads)))
    has_explicit_ffn = (_cfg_int("intermediate_size", 0) > 0) or (_cfg_int("moe_intermediate_size", 0) > 0)
    inter_size = _cfg_int("intermediate_size", 0) or (d_model * 4)
    has_explicit_vocab = _cfg_int("vocab_size", 0) > 0
    vocab_size = _cfg_int("vocab_size", 32000)
    native_ctx = max(
        8192,
        _cfg_int("max_position_embeddings", 0) or _cfg_int("max_seq_len", 0) or _cfg_int("seq_length", 32768) or 32768,
    )

    kv_lora_rank = _cfg_int("kv_lora_rank", 0)
    qk_rope_head_dim = _cfg_int("qk_rope_head_dim", 0) or _cfg_int("rope_head_dim", 0)
    is_mla = kv_lora_rank > 0
    if is_mla:
        kv_elems = max(1, kv_lora_rank + max(0, qk_rope_head_dim))
    else:
        kv_elems = max(128, n_kv_heads * head_dim * 2)

    n_exp = (
        _cfg_int("num_local_experts", 0)
        or _cfg_int("n_routed_experts", 0)
        or _cfg_int("num_experts", 0)
    )
    k_act = (
        _cfg_int("num_experts_per_tok", 0)
        or _cfg_int("num_activated_experts", 0)
        or _cfg_int("experts_per_token", 0)
    )

    layer_types = _cfg_get("layer_types")
    swa = _cfg_int("sliding_window", 0)
    use_swa = bool(_cfg_get("use_sliding_window", False))
    if isinstance(layer_types, list) and layer_types:
        lt_low = [str(x).lower() for x in layer_types]
        n_swa = sum(1 for x in lt_low if "sliding" in x)
        n_kv = sum(1 for x in lt_low if ("full_attention" in x or "sliding" in x or "qsa" in x))
        if n_kv <= 0:
            n_kv = sum(1 for x in lt_low if not any(tok in x for tok in ("linear", "ssm", "mamba", "conv", "gdn", "recurrent")))
        n_kv = max(1, n_kv)
    else:
        hf_full_attn_int = _cfg_int("full_attention_interval", 0)
        is_hybrid_lin = any(tok in arch_low for tok in ("qwen35", "qwen3_5", "qwen4", "lfm2"))
        if hf_full_attn_int > 1:
            n_kv = max(1, n_layers // hf_full_attn_int)
        elif is_hybrid_lin:
            n_kv = max(1, n_layers - int(round(n_layers * 0.75)))
        else:
            n_kv = n_layers
        is_gemma_swa = ("gemma" in arch_low and swa > 0) or use_swa
        n_swa = int(round(n_kv * (5.0 / 6.0))) if (is_gemma_swa and swa > 0 and n_kv >= 6) else 0

    quant_label, bpw, is_mlx = _extract_hf_quant_and_bpw(cfg, text_cfg)

    # Analytical parameter estimate across embeddings, attention (MLA or GQA), FFN/MoE, and vision tower
    tied = bool(_cfg_get("tie_word_embeddings", False))
    emb_params = vocab_size * d_model * (1 if tied else 2)
    if is_mla:
        q_lora_rank = _cfg_int("q_lora_rank", 0)
        qk_nope = _cfg_int("qk_nope_head_dim", 128)
        v_head = _cfg_int("v_head_dim", 128)
        if q_lora_rank > 0:
            q_proj_p = d_model * q_lora_rank + q_lora_rank * n_heads * (qk_nope + max(0, qk_rope_head_dim))
        else:
            q_proj_p = d_model * n_heads * (qk_nope + max(0, qk_rope_head_dim))
        kv_proj_p = d_model * (kv_lora_rank + max(0, qk_rope_head_dim)) + kv_lora_rank * n_heads * (qk_nope + v_head)
        o_proj_p = n_heads * v_head * d_model
        attn_per_layer = q_proj_p + kv_proj_p + o_proj_p
    else:
        q_dim = n_heads * head_dim
        kv_dim = n_kv_heads * head_dim
        attn_per_layer = d_model * q_dim + 2 * d_model * kv_dim + q_dim * d_model

    first_k_dense = min(n_layers, max(0, _cfg_int("first_k_dense_replace", 0)))
    moe_layers = max(0, n_layers - first_k_dense) if n_exp > 1 else 0
    dense_layers = n_layers - moe_layers
    moe_inter = _cfg_int("moe_intermediate_size", 0) or inter_size
    n_shared_exp = _cfg_int("n_shared_experts", 0)
    shared_exp_inter = _cfg_int("shared_expert_intermediate_size", 0) or (n_shared_exp * moe_inter)

    dense_ffn_params = dense_layers * 3 * d_model * inter_size
    routed_exp_params = moe_layers * n_exp * 3 * d_model * moe_inter
    shared_exp_params = moe_layers * (3 * d_model * shared_exp_inter + d_model * n_exp)

    vis_params = 0
    if vis_cfg:
        vh = int(vis_cfg.get("hidden_size") or 1152)
        vd = int(vis_cfg.get("depth") or vis_cfg.get("num_hidden_layers") or 24)
        vi = int(vis_cfg.get("intermediate_size") or (vh * 4))
        vis_params = vd * (4 * vh * vh + 3 * vh * vi) + 4 * vh * d_model

    lm_params = emb_params + n_layers * attn_per_layer + dense_ffn_params + routed_exp_params + shared_exp_params
    total_params_est = lm_params + vis_params
    vis_bpw = 2.0 if (vis_cfg and bpw < 2.0 and not is_mlx) else bpw

    weight_map = index_data.get("weight_map") if (index_data and isinstance(index_data.get("weight_map"), dict)) else {}
    shard_count = max(1, len({str(v) for v in weight_map.values() if v})) if weight_map else 1
    if shard_count > MAX_REMOTE_SHARD_COUNT:
        raise ValueError(
            f"Remote safetensors shard_count={shard_count} exceeds maximum allowed {MAX_REMOTE_SHARD_COUNT}"
        )

    index_total_size = 0
    if index_data and isinstance(index_data.get("metadata"), dict):
        try:
            index_total_size = int(index_data["metadata"].get("total_size") or 0)
        except (TypeError, ValueError):
            index_total_size = 0

    if index_total_size > 0:
        total_weight_bytes = index_total_size
    else:
        head_st_bytes = _default_head_content_length(single_st_url) if http_fetcher is None else None
        if head_st_bytes is not None and head_st_bytes > 0:
            total_weight_bytes = head_st_bytes
        else:
            total_weight_bytes = int(round(lm_params * bpw + vis_params * vis_bpw))

    mib = 1024.0 * 1024.0
    total_mib = max(1.0, total_weight_bytes / mib)

    if index_total_size > 0:
        params_from_bytes = total_weight_bytes / max(0.25, bpw)
        if has_explicit_ffn and has_explicit_vocab and total_params_est > 0:
            rel_diff = abs(total_params_est * bpw - total_weight_bytes) / float(total_weight_bytes)
            eff_params = total_params_est if rel_diff <= 0.35 else params_from_bytes
        else:
            eff_params = params_from_bytes
    else:
        eff_params = total_params_est
    params_b = round(max(0.1, eff_params / 1e9), 2)

    if vis_params > 0:
        vis_mib_est = (vis_params * vis_bpw) / mib
        proj_mib = round(min(total_mib * 0.45, vis_mib_est), 2)
    elif weight_map:
        vis_keys = sum(
            1
            for k in weight_map
            if any(tok in str(k).lower() for tok in ("visual.", "vision_tower", "vision_model", "merger.", "multi_modal_projector"))
        )
        proj_mib = round(total_mib * (vis_keys / float(max(1, len(weight_map)))), 2) if vis_keys > 0 else 0.0
    else:
        proj_mib = 0.0

    if n_exp > 1:
        if weight_map:
            exp_keys = sum(1 for k in weight_map if "experts" in str(k).lower() and "shared" not in str(k).lower())
            exp_key_frac = exp_keys / float(max(1, len(weight_map)))
        else:
            exp_key_frac = 0.0
        if routed_exp_params > 0 and has_explicit_ffn:
            exp_frac = routed_exp_params / float(max(1, total_params_est))
        elif exp_key_frac > 0.15:
            exp_frac = max(0.75, min(0.95, exp_key_frac))
        else:
            exp_frac = 0.88
        exp_mib = round(total_mib * max(0.35, min(0.96, exp_frac)), 2)
    else:
        exp_mib = 0.0

    emb_frac = min(0.25, emb_params / float(max(1, total_params_est))) if has_explicit_vocab else 0.05
    emb_mib = round(min(max(0.0, total_mib - exp_mib - proj_mib), total_mib * emb_frac), 2)
    shared_mib = round(max(1.0, total_mib - emb_mib - exp_mib - proj_mib), 2)
    if tied:
        lm_head_mib = emb_mib
        lookup_emb_mib = 0.0
    else:
        lm_head_mib = round(0.5 * emb_mib, 2)
        lookup_emb_mib = round(max(0.0, emb_mib - lm_head_mib), 2)
    gamma = float(_EMPIRICAL_MRC_GAMMA.get(arch_low, 0.31))
    loop_count = max(1, _cfg_int("loop_count", 0) or _cfg_int("num_loops", 0) or _cfg_int("n_loops", 0) or 1)
    loop_start = 0
    loop_end = 0
    if loop_count > 1:
        raw_ls = _cfg_int("loop_start", -1)
        raw_le = _cfg_int("loop_end", -1)
        if 0 <= raw_ls < raw_le <= n_layers:
            loop_start, loop_end = raw_ls, raw_le
        else:
            loop_start, loop_end = 0, n_layers
        n_logical_hf = n_layers + (loop_count - 1) * (loop_end - loop_start)
        scale_kv = float(n_logical_hf) / float(max(1, n_layers))
        n_kv = max(1, int(round(n_kv * scale_kv)))
        n_swa = min(n_kv, int(round(n_swa * scale_kv))) if n_swa > 0 else 0

    return FitModelSpec(
        model_name=model_name,
        quant=quant_label,
        params_b=params_b,
        total_weight_mib=round(total_mib, 2),
        shared_weight_mib=shared_mib,
        expert_weight_mib=exp_mib,
        token_embd_mib=lookup_emb_mib,
        architecture=arch_raw,
        expert_count=n_exp,
        experts_active=k_act,
        n_layers=n_layers,
        n_kv_layers=n_kv,
        n_swa_layers=n_swa,
        sliding_window=swa,
        kv_elems_per_layer_per_token=kv_elems,
        d_model=d_model,
        native_ctx=native_ctx,
        mrc_gamma=gamma,
        source=str(hf_uri).strip(),
        vision_projector_mib=proj_mib,
        shard_count=shard_count,
        is_mla=is_mla,
        kv_lora_rank=kv_lora_rank,
        lm_head_mib=lm_head_mib,
        tied_embeddings=tied,
        loop_count=loop_count,
        loop_start=loop_start,
        loop_end=loop_end,
    )


def inspect_remote_hf_model(
    hf_uri: str,
    *,
    range_fetcher: Callable[..., Any] | None = None,
    http_fetcher: Callable[..., Any] | None = None,
    head_fetcher: Callable[[str], int | None] | None = None,
) -> FitModelSpec:
    """Inspect either a remote GGUF file URI or a remote safetensors/vLLM/SGLang/MLX repo URI."""
    info = _parse_hf_uri(hf_uri)
    target_path = (info["subpath"] or urllib.parse.urlsplit(info["resolve_url"]).path).lower()
    if target_path.endswith(".gguf"):
        return inspect_remote_hf_gguf(hf_uri, range_fetcher=range_fetcher, head_fetcher=head_fetcher)
    return inspect_remote_hf_safetensors(hf_uri, http_fetcher=http_fetcher)


def _normalize_quant_for_roofline(quant: str) -> str:
    q = quant.upper().strip()
    if q.startswith("Q4_K"):
        return "Q4_K"
    if q.startswith("Q6_K"):
        return "Q6_K"
    if q.startswith(("Q8", "FP8", "F8_", "GPTQ8", "BNB8", "MLX8", "W8A16", "INT8")):
        return "Q8_0"
    if q.startswith(("Q4_0", "IQ4_", "MXFP4", "NVFP4", "AWQ", "GPTQ4", "BNB4", "MLX4", "W4A16", "INT4")):
        return "Q4_0"
    if q in ("F32", "FP32", "F16", "FP16", "BF16", "F64"):
        return "FP32"
    return "Q4_K"


def _max_safe_ctx_for_budget(model: FitModelSpec, free_for_kv_mib: float, kv_dtype: str) -> int:
    best = 0
    for ctx in CTX_LADDER:
        if ctx > model.native_ctx and best > 0:
            break
        if model.estimate_kv_mib(ctx, kv_dtype) <= free_for_kv_mib:
            best = ctx
    return best


def evaluate_model_fit(
    model: FitModelSpec,
    hardware: FitHardwareEnvelope,
    *,
    kv_dtype: str = "q8_0",
) -> FitResult:
    """Classify placement, max safe context, pp512/tg speed, and % of silicon ceiling."""
    sil = hardware.silicon
    is_cpu_only = hardware.topology == "cpu_only" or hardware.vram_usable_mib <= 0.0
    is_uma = bool(sil.is_uma or hardware.topology in ("uma_amd_apu", "uma_apple_metal"))
    floor_mib = 0.0 if (is_uma or is_cpu_only) else hardware.graph_vram_floor_mib
    overhead = hardware.runtime_overhead_mib
    primary_cap = max(0.0, hardware.vram_usable_mib - floor_mib)
    host_cap = max(0.0, hardware.host_ram_usable_mib)

    min_kv_mib = model.estimate_kv_mib(CTX_LADDER[0], kv_dtype)
    q_bpw = QUANT_BYTES_PER_WEIGHT.get(model.quant.upper(), 0.62)
    q_norm = _normalize_quant_for_roofline(model.quant)
    mib_to_b = 1024.0 * 1024.0

    # 1. Placement classification & max safe context
    placement = "OOM"
    max_ctx = 0
    moe_cache_mib = 0.0
    hit_rate = 0.0
    est_primary_mib = 0.0
    est_host_mib = 0.0
    reason = ""

    gpu_shared_mib = model.shared_weight_mib + model.lm_head_mib
    full_req_base = model.total_weight_mib + overhead
    if not is_cpu_only and (full_req_base + min_kv_mib) <= primary_cap:
        placement = "FULL_UMA" if is_uma else "FULL_GPU"
        max_ctx = _max_safe_ctx_for_budget(model, primary_cap - full_req_base, kv_dtype)
        kv_at_ctx = model.estimate_kv_mib(max_ctx, kv_dtype)
        est_primary_mib = round(full_req_base + kv_at_ctx, 1)
        est_host_mib = est_primary_mib if is_uma else round(overhead * 0.5, 1)
        reason = f"Full weights + {max_ctx // 1024}K {kv_dtype} KV resident in {'UMA/GTT' if is_uma else 'VRAM'}."
    elif (
        not is_cpu_only
        and not is_uma
        and model.ple_emb_mib > 0.0
        and (full_req_base - model.ple_emb_mib + min_kv_mib) <= primary_cap
        and (model.ple_emb_mib + overhead) <= host_cap
    ):
        placement = "FULL_GPU"
        vram_req_base = full_req_base - model.ple_emb_mib
        max_ctx = _max_safe_ctx_for_budget(model, primary_cap - vram_req_base, kv_dtype)
        kv_at_ctx = model.estimate_kv_mib(max_ctx, kv_dtype)
        est_primary_mib = round(vram_req_base + kv_at_ctx, 1)
        est_host_mib = round(model.ple_emb_mib + overhead * 0.5, 1)
        reason = (
            f"Full compute weights + {max_ctx // 1024}K {kv_dtype} KV in VRAM; "
            f"{model.ple_emb_mib:.0f} MiB PLE table in host RAM (lazy lookup)."
        )
    elif (
        not is_cpu_only
        and not is_uma
        and model.is_sparse_moe
        and (model.total_weight_mib + min_kv_mib + overhead) <= host_cap
        and (gpu_shared_mib + overhead + min_kv_mib + 128.0) <= primary_cap
    ):
        placement = "HYBRID_MOE_CACHE"
        # Reserve at least 256 MiB (or 15% of primary_cap) for MoE expert cache when picking safe ctx
        min_cache_reserve = min(max(128.0, 0.15 * primary_cap), model.expert_weight_mib)
        free_for_kv = primary_cap - (gpu_shared_mib + overhead + min_cache_reserve)
        max_ctx = _max_safe_ctx_for_budget(model, max(min_kv_mib, free_for_kv), kv_dtype)
        if max_ctx == 0:
            max_ctx = CTX_LADDER[0]
        kv_at_ctx = model.estimate_kv_mib(max_ctx, kv_dtype)
        avail_cache = max(0.0, primary_cap - (gpu_shared_mib + overhead + kv_at_ctx))
        moe_cache_mib = round(min(model.expert_weight_mib, avail_cache), 1)
        cache_frac = max(0.0, min(1.0, moe_cache_mib / max(1.0, model.expert_weight_mib)))
        hit_rate = round(cache_frac ** max(0.15, min(0.85, model.mrc_gamma)), 4)
        est_primary_mib = round(gpu_shared_mib + kv_at_ctx + moe_cache_mib + overhead, 1)
        est_host_mib = round(model.total_weight_mib + overhead, 1)
        reason = f"Shared+KV on GPU, {moe_cache_mib:.0f} MiB MoE cache (~{hit_rate * 100.0:.0f}% hit), cold experts on CPU."
    elif (model.total_weight_mib + min_kv_mib + overhead) <= host_cap:
        placement = "CPU_ONLY"
        max_ctx = _max_safe_ctx_for_budget(model, host_cap - (model.total_weight_mib + overhead), kv_dtype)
        kv_at_ctx = model.estimate_kv_mib(max_ctx, kv_dtype)
        est_primary_mib = 0.0
        est_host_mib = round(model.total_weight_mib + kv_at_ctx + overhead, 1)
        reason = f"Exceeds primary VRAM/GTT; fits host RAM up to {max_ctx // 1024}K {kv_dtype} KV."
    else:
        placement = "OOM"
        max_ctx = 0
        est_primary_mib = round(model.total_weight_mib + min_kv_mib + overhead, 1)
        est_host_mib = est_primary_mib
        reason = f"Needs {est_host_mib:.0f} MiB (> {host_cap:.0f} MiB usable RAM & {primary_cap:.0f} MiB primary cap)."
        return FitResult(
            model_name=model.model_name,
            quant=model.quant,
            params_b=model.params_b,
            is_sparse_moe=model.is_sparse_moe,
            source=model.source,
            placement_mode=placement,
            kv_dtype=kv_dtype,
            max_safe_ctx=0,
            total_weight_mib=round(model.total_weight_mib, 1),
            active_weight_mib=round(model.active_weight_mib, 1),
            est_primary_mem_mib=est_primary_mib,
            est_host_mem_mib=est_host_mib,
            moe_cache_mib=0.0,
            moe_hit_rate_est=0.0,
            pred_pp512_tps=0.0,
            pred_tg_tps=0.0,
            silicon_ceiling_tg_tps=0.0,
            pct_silicon_ceiling=0.0,
            bottleneck="MEMORY_CAPACITY",
            reason=reason,
            vision_projector_mib=round(model.vision_projector_mib, 2),
            vocab_size=int(model.vocab_size),
            active_backbone_mib=round(model.active_shared_weight_mib + model.active_expert_weight_mib, 1),
            active_lm_head_mib=round(model.lm_head_mib, 1),
            lm_head_traffic_pct=round(100.0 * model.lm_head_mib / max(1e-6, model.active_weight_mib), 1),
            ple_host_mib=round(model.ple_emb_mib, 1),
            active_hc_mib=round(model.hc_weight_mib, 1),
            hc_traffic_pct=round(100.0 * model.hc_weight_mib / max(1e-6, model.active_weight_mib), 1),
            nextn_active_mib=round(model.nextn_active_weight_mib, 1),
            recurrent_state_mib=round(model.recurrent_state_mib, 2),
        )

    # 2. Von-Neumann Layer-0/1 step prediction for tg (B=1) and pp512 (B=512)
    n_exec_layers = max(1, model.n_logical_layers)
    active_shared_b = (model.active_shared_weight_mib + model.lm_head_mib) * mib_to_b
    active_exp_b = model.active_expert_weight_mib * mib_to_b
    kv_eval_b = model.estimate_kv_state_traffic_mib(min(max_ctx, 2048), kv_dtype) * mib_to_b
    free_vram_after = max(0.0, hardware.vram_usable_mib - est_primary_mib) if not is_cpu_only else None

    if placement in ("FULL_GPU", "FULL_UMA"):
        gpu_b_tg = active_shared_b + active_exp_b + kv_eval_b
        cpu_b_tg = 0.0
        n_launches = max(16, n_exec_layers * 14)
        n_splits = 0
        n_pcie = 0
        pcie_act_b = 0.0
        ceiling_bw = max(0.5, sil.bw_gpu_gbps)
        ceiling_tg = ceiling_bw / max(1e-6, (active_shared_b + active_exp_b) / 1e9)
    elif placement == "HYBRID_MOE_CACHE":
        gpu_b_tg = active_shared_b + active_exp_b * hit_rate + kv_eval_b
        cpu_b_tg = active_exp_b * (1.0 - hit_rate)
        n_launches = max(16, n_exec_layers * 16)
        n_splits = max(2, n_exec_layers)
        n_pcie = max(2, n_exec_layers)
        pcie_act_b = float(n_exec_layers) * float(model.d_model) * 4.0
        t_ideal_gpu = (gpu_b_tg / 1e9) / max(0.5, sil.bw_gpu_gbps)
        t_ideal_cpu = (cpu_b_tg / 1e9) / max(0.5, sil.bw_cpu_gbps)
        ceiling_tg = 1.0 / max(1e-6, max(t_ideal_gpu, t_ideal_cpu))
    else:  # CPU_ONLY
        gpu_b_tg = 0.0
        cpu_b_tg = active_shared_b + active_exp_b + kv_eval_b
        n_launches = 0
        n_splits = max(2, n_exec_layers)
        n_pcie = 0
        pcie_act_b = 0.0
        ceiling_bw = max(0.5, sil.bw_cpu_gbps)
        ceiling_tg = ceiling_bw / max(1e-6, (active_shared_b + active_exp_b) / 1e9)

    tg_pred = predict_hybrid_step(
        sil,
        gpu_bytes=gpu_b_tg,
        cpu_bytes=cpu_b_tg,
        pcie_act_bytes=pcie_act_b,
        n_pcie_xfers=n_pcie,
        n_gpu_launches=n_launches,
        use_cuda_graph=(placement in ("FULL_GPU", "FULL_UMA", "HYBRID_MOE_CACHE")),
        overlap_gpu_cpu=(placement == "HYBRID_MOE_CACHE"),
        batch_size=1,
        gpu_weight_bytes=max(0.0, gpu_b_tg - kv_eval_b),
        bytes_per_weight=q_bpw,
        n_cpu_splits=n_splits,
        quant_type=q_norm,
        use_instruction_roofline=(placement in ("FULL_GPU", "FULL_UMA", "HYBRID_MOE_CACHE")),
        free_vram_mib=free_vram_after,
        graph_vram_floor_mib=floor_mib,
    )
    tg_us = max(1.0, float(tg_pred["overlapped_us"]))
    pred_tg_tps = round(1e6 / tg_us, 2)

    # pp512: batch=512; for sparse MoE, multiple experts activate across 512 tokens
    pp_batch = 512
    if model.is_sparse_moe:
        u_512_frac = 1.0 - ((1.0 - float(model.experts_active) / float(max(1, model.expert_count))) ** min(64, pp_batch))
        pp_base_exp_mib = max(0.0, model.expert_weight_mib - model.nextn_expert_weight_mib)
        pp_exp_weight_b = (pp_base_exp_mib + model._effective_loop_extra_expert_mib) * mib_to_b * max(
            u_512_frac, float(model.experts_active) / float(max(1, model.expert_count))
        )
    else:
        pp_exp_weight_b = 0.0

    if placement in ("FULL_GPU", "FULL_UMA"):
        gpu_w_pp = active_shared_b + pp_exp_weight_b
        cpu_b_pp = 0.0
        cpu_comp_b_pp = 0.0
        n_splits_pp = 0
    elif placement == "HYBRID_MOE_CACHE":
        gpu_w_pp = active_shared_b + pp_exp_weight_b * hit_rate
        cpu_b_pp = pp_exp_weight_b * (1.0 - hit_rate)
        cpu_comp_b_pp = float(pp_batch) * active_exp_b * (1.0 - hit_rate)
        n_splits_pp = max(2, n_exec_layers)
    else:
        gpu_w_pp = 0.0
        cpu_b_pp = active_shared_b + pp_exp_weight_b
        cpu_comp_b_pp = float(pp_batch) * (active_shared_b + active_exp_b)
        n_splits_pp = max(2, n_exec_layers)

    pp_pred = predict_hybrid_step(
        sil,
        gpu_bytes=gpu_w_pp,
        cpu_bytes=cpu_b_pp,
        pcie_act_bytes=pcie_act_b * float(pp_batch) * 0.25 if placement == "HYBRID_MOE_CACHE" else 0.0,
        n_pcie_xfers=n_pcie,
        n_gpu_launches=n_launches,
        use_cuda_graph=False,
        overlap_gpu_cpu=(placement == "HYBRID_MOE_CACHE"),
        batch_size=pp_batch,
        gpu_weight_bytes=gpu_w_pp,
        b_eff_compute=float(pp_batch),
        bytes_per_weight=q_bpw,
        n_cpu_splits=n_splits_pp,
        cpu_compute_bytes=cpu_comp_b_pp,
        quant_type=q_norm,
        use_instruction_roofline=(placement in ("FULL_GPU", "FULL_UMA", "HYBRID_MOE_CACHE")),
    )
    pp_us = max(1.0, float(pp_pred["overlapped_us"]))
    pred_pp512_tps = round((float(pp_batch) * 1e6) / pp_us, 1)

    # For CPU-only without GPU compute, ensure pp512 reflects realistic AVX2/AVX-512 FLOPs ceiling
    if placement == "CPU_ONLY":
        phys_c = sil.cpu_phys_cores if sil.cpu_phys_cores > 0 else 8
        flops_512 = 2.0 * float(pp_batch) * ((active_shared_b + active_exp_b) / max(0.25, q_bpw))
        cpu_tops = max(0.15, float(phys_c) * 0.048)
        t_comp_us = (flops_512 / 1e12) / cpu_tops * 1e6
        pred_pp512_tps = round((float(pp_batch) * 1e6) / max(pp_us, t_comp_us), 1)

    pct_ceil = round(max(0.0, min(100.0, 100.0 * pred_tg_tps / max(1e-6, ceiling_tg))), 1)

    if bool(tg_pred.get("graph_cliff_active")):
        bottleneck = "GRAPH_CLIFF"
    elif placement == "HYBRID_MOE_CACHE" and float(tg_pred["t_cpu_eff_us"]) >= float(tg_pred["t_gpu_us"]):
        bottleneck = "CPU_DDR_MOE"
    elif placement == "CPU_ONLY":
        bottleneck = "HOST_DDR_BW"
    elif float(tg_pred["t_gpu_small_us"]) + float(tg_pred["t_ctrl_us"]) > 0.35 * tg_us:
        bottleneck = "DISPATCH_FLOOR"
    else:
        bottleneck = "UMA_BW" if is_uma else "VRAM_BW"

    diag_warnings: list[str] = []
    diag_hints: list[str] = []

    bw_d2h = max(0.2, float(sil.beta_d2h_gbps))
    has_discrete_gpu = placement in ("FULL_GPU", "HYBRID_MOE_CACHE") and not is_uma and not is_cpu_only
    vocab_n = max(0, int(model.vocab_size))
    vocab_d2h_us = round((float(vocab_n) * 4.0) / (bw_d2h * 1000.0), 2) if (has_discrete_gpu and vocab_n > 0) else 0.0
    vocab_d2h_pct_tpot = round(100.0 * vocab_d2h_us / max(1.0, tg_us), 2) if vocab_d2h_us > 0.0 else 0.0

    width_down = (
        hardware.pcie_width is not None
        and hardware.pcie_width_max is not None
        and int(hardware.pcie_width) < int(hardware.pcie_width_max)
    )
    gen_down = (
        hardware.pcie_gen is not None
        and hardware.pcie_gen_max is not None
        and int(hardware.pcie_gen) < int(hardware.pcie_gen_max)
        and (hardware.pstate is None or int(hardware.pstate) <= 2)
    )
    if has_discrete_gpu and (hardware.pcie_downgraded or width_down or gen_down):
        link_cur = f"Gen{hardware.pcie_gen or '?'} x{hardware.pcie_width or '?'}"
        link_max = f"Gen{hardware.pcie_gen_max or '?'} x{hardware.pcie_width_max or '?'}"
        diag_warnings.append(
            f"PCIe link downgraded ({link_cur} < max {link_max}, D2H~{bw_d2h:.2f} GB/s)."
        )
    if has_discrete_gpu and vocab_d2h_pct_tpot > 3.0:
        diag_warnings.append(
            f"Logits D2H ~{vocab_d2h_us:.1f} us ({vocab_d2h_pct_tpot:.1f}% of {tg_us:.0f} us TPOT > 3%) "
            f"for vocab={vocab_n} @ {bw_d2h:.2f} GB/s; use -bs / GPU-Argmax to cut D2H copy."
        )

    p2_active = (
        hardware.p2_clamped
        or hardware.pstate == 2
        or (
            hardware.mem_clock_mhz is not None
            and hardware.max_mem_clock_mhz is not None
            and float(hardware.max_mem_clock_mhz) > 0.0
            and (hardware.pstate is None or int(hardware.pstate) <= 2)
            and float(hardware.mem_clock_mhz) < 0.99 * float(hardware.max_mem_clock_mhz)
        )
    )
    if has_discrete_gpu and p2_active:
        clk_s = (
            f" ({hardware.mem_clock_mhz:.0f}/{hardware.max_mem_clock_mhz:.0f} MHz)"
            if (hardware.mem_clock_mhz is not None and hardware.max_mem_clock_mhz is not None)
            else ""
        )
        diag_warnings.append(
            f"GPU memory clock P2-clamped{clk_s}; verify P0 peak clocks.mem under load."
        )

    # Tail-wave & small-K kernel alignment diagnostics
    q_up = model.quant.upper()
    if q_up in ("Q4_0", "IQ4_NL", "NVFP4") or q_norm in ("Q4_0",):
        dims_checked: list[int] = []
        for kdim in (model.expert_ff_dim, model.dense_ff_dim, model.d_model):
            if kdim > 0 and kdim not in dims_checked:
                dims_checked.append(kdim)
        small_k = [k for k in dims_checked if k % 512 != 0]
        if small_k:
            parts = []
            for k in small_k[:3]:
                n_blk = k // 32
                tail_blk = n_blk % 16
                parts.append(f"K={k}({n_blk}blks,tail={tail_blk})")
            diag_hints.append(
                f"Small-K/tail-block {q_up} dims {', '.join(parts)}: prefer width-16/uint4 tail-peel MMVQ over K=512-padded path."
            )

    if model.is_sparse_moe and sil.gpu_sm_count > 0 and has_discrete_gpu:
        router_blks = max(1, (int(model.expert_count) + 3) // 4)
        if router_blks < sil.gpu_sm_count:
            wave_pct = round(100.0 * float(router_blks) / float(max(1, sil.gpu_sm_count)), 1)
            diag_hints.append(
                f"Router tail-wave underfill: {model.expert_count} experts -> ~{router_blks}/{sil.gpu_sm_count} SMs ({wave_pct}% wave); use deterministic split-K."
            )

    if model.loop_count > 1:
        diag_hints.append(
            f"Looped transformer ({model.n_layers} phys -> {model.n_logical_layers} logical passes, "
            f"blocks [{model.loop_start},{model.loop_end}) x{model.loop_count}): "
            f"per-token active reads {model.active_weight_mib:.1f} MiB "
            f"({(model.active_weight_mib * mib_to_b) / 1e9:.2f} GB)."
        )

    act_backbone_mib = round(model.active_shared_weight_mib + model.active_expert_weight_mib, 1)
    act_lm_head_mib = round(model.lm_head_mib, 1)
    act_total_mib = max(1e-6, model.active_weight_mib)
    lm_head_pct = round(100.0 * model.lm_head_mib / act_total_mib, 1)
    act_hc_mib = round(model.hc_weight_mib, 1)
    hc_pct = round(100.0 * model.hc_weight_mib / act_total_mib, 1)
    nextn_act_mib = round(model.nextn_active_weight_mib, 1)
    rec_state_mib = round(model.recurrent_state_mib, 2)
    kv_at_max_ctx_mib = model.estimate_qsa_kv_mib(max_ctx, kv_dtype) if max_ctx > 0 else 0.0
    idx_at_max_ctx_mib = model.estimate_indexer_kpool_mib(max_ctx, kv_dtype) if max_ctx > 0 else 0.0

    if lm_head_pct >= 25.0 and model.lm_head_mib > 0.0:
        diag_hints.append(
            f"LM head dominance: {act_lm_head_mib:.1f} MiB ({lm_head_pct:.1f}% of per-token active reads) -- quantizing/sharing lm_head or vocab shortlisting is a primary decode lever."
        )
    if hc_pct >= 8.0 and model.hc_weight_mib > 0.0:
        hc_str = f"{model.hc_count}-stream " if model.hc_count > 0 else ""
        diag_hints.append(
            f"Hyper-Connection overhead: {hc_str}{act_hc_mib:.1f} MiB ({hc_pct:.1f}% of active reads) -- fusing HC down/gate/up/mix chains eliminates launch and bandwidth valleys."
        )
    if model.n_recurrent_layers > 0 and (rec_state_mib > 0.0 or idx_at_max_ctx_mib > 0.0):
        idx_s = f" + {idx_at_max_ctx_mib:.1f} MiB indexer kpool" if idx_at_max_ctx_mib > 0.0 else ""
        diag_hints.append(
            f"Hybrid state layout: {model.n_recurrent_layers} recurrent ({rec_state_mib:.1f} MiB O(1) state) + "
            f"{model.n_kv_layers} KV ({kv_at_max_ctx_mib:.1f} MiB{idx_s} @ {_fmt_ctx(max_ctx)} {kv_dtype})."
        )
    if model.nextn_predict_layers > 0 and nextn_act_mib > 0.0:
        diag_hints.append(
            f"Inline {model.nextn_predict_layers}L-MTP head: {nextn_act_mib:.1f} MiB/draft step (excluded from plain B=1 active reads; kept in resident VRAM budget)."
        )

    return FitResult(
        model_name=model.model_name,
        quant=model.quant,
        params_b=model.params_b,
        is_sparse_moe=model.is_sparse_moe,
        source=model.source,
        placement_mode=placement,
        kv_dtype=kv_dtype,
        max_safe_ctx=int(max_ctx),
        total_weight_mib=round(model.total_weight_mib, 1),
        active_weight_mib=round(model.active_weight_mib, 1),
        est_primary_mem_mib=est_primary_mib,
        est_host_mem_mib=est_host_mib,
        moe_cache_mib=moe_cache_mib,
        moe_hit_rate_est=hit_rate,
        pred_pp512_tps=pred_pp512_tps,
        pred_tg_tps=pred_tg_tps,
        silicon_ceiling_tg_tps=round(ceiling_tg, 2),
        pct_silicon_ceiling=pct_ceil,
        bottleneck=bottleneck,
        reason=reason,
        vision_projector_mib=round(model.vision_projector_mib, 2),
        vocab_size=vocab_n,
        vocab_d2h_us=vocab_d2h_us,
        vocab_d2h_pct_tpot=vocab_d2h_pct_tpot,
        active_backbone_mib=act_backbone_mib,
        active_lm_head_mib=act_lm_head_mib,
        lm_head_traffic_pct=lm_head_pct,
        ple_host_mib=round(model.ple_emb_mib, 1),
        active_hc_mib=act_hc_mib,
        hc_traffic_pct=hc_pct,
        nextn_active_mib=nextn_act_mib,
        recurrent_state_mib=rec_state_mib,
        kv_cache_at_max_ctx_mib=kv_at_max_ctx_mib,
        indexer_kpool_at_max_ctx_mib=idx_at_max_ctx_mib,
        diagnostic_warnings=diag_warnings,
        diagnostic_hints=diag_hints,
    )


def analyze_gguf_entropy(
    paths: Sequence[str | Path] | str | Path,
    *,
    max_tensors: int = 40,
    max_bytes_per_tensor: int = 65536,
    time_budget_s: float = 1.8,
) -> dict[str, Any]:
    """Fast <= 2s pure-stdlib GGUF weight Shannon entropy probe & Go/No-Go compression gate.

    Prioritizes the largest weight tensors (sorted by byte size descending, separating quantized
    weights from floating-point norms/auxiliary tensors) and weights each sampled tensor's byte
    histogram by its actual tensor byte size so small F32/BF16 metadata/control tensors cannot
    skew compression estimates on multi-gigabyte quantized checkpoints.
    """
    import time

    fp_dtypes = frozenset({"F32", "F16", "BF16", "F64"})
    t0 = time.monotonic()
    path_list = [Path(paths)] if isinstance(paths, (str, Path)) else [Path(p) for p in paths]
    weighted_byte_counts = [0.0] * 256
    total_weighted_bytes = 0.0
    total_sampled_bytes = 0
    covered_weight_bytes = 0
    total_model_bytes = 0
    quantized_weight_bytes_total = 0
    fp_auxiliary_bytes_total = 0
    tensors_sampled = 0
    sampled_files: list[str] = []
    qtype_weight_bytes: dict[str, int] = {}

    for p in path_list:
        if not p.is_file() or (time.monotonic() - t0) >= float(time_budget_s):
            continue
        sampled_files.append(p.name)
        fsize = p.stat().st_size
        with p.open("rb") as fh:
            parsed = _parse_gguf_stream(fh, total_len=fsize, source_label=p.name, file_bytes=fsize)
            data_off = parsed.get("data_offset")
            entries = list(parsed.get("tensor_entries") or ())
            if data_off is None or not entries:
                continue

            eligible: list[tuple[str, str, int, int, int, int]] = []
            quant_eligible: list[tuple[str, str, int, int, int, int]] = []
            file_total_b = 0
            file_quant_b = 0
            for ent in entries:
                tname, t_label, rel_off, nb, _blk_sz, _t_sz = ent
                nb_i = int(nb)
                if nb_i <= 0:
                    continue
                low = str(tname).lower()
                is_norm = "norm" in low
                is_fp = (t_label in fp_dtypes) or t_label.startswith("UNKNOWN_")
                file_total_b += nb_i
                if is_fp or is_norm:
                    fp_auxiliary_bytes_total += nb_i
                else:
                    quantized_weight_bytes_total += nb_i
                    file_quant_b += nb_i
                if (int(data_off) + int(rel_off)) >= fsize:
                    continue
                if not is_norm:
                    eligible.append(ent)
                    if not is_fp:
                        quant_eligible.append(ent)
            total_model_bytes += file_total_b

            # On quantized models (>= 50% quantized weight mass), sample the largest quantized
            # matrix weights so small F32/BF16 controllers/scales/biases do not produce false GOs.
            # On true FP16/BF16/F32 checkpoints, sample the largest non-norm FP weight matrices.
            if quant_eligible and file_quant_b >= int(0.50 * file_total_b):
                candidates = quant_eligible
            elif eligible:
                candidates = eligible
            else:
                candidates = [ent for ent in entries if int(ent[3]) > 0 and (int(data_off) + int(ent[2]) < fsize)]

            # Sort strictly by byte size descending (tie-break by tensor name for determinism)
            candidates.sort(key=lambda ent: (-int(ent[3]), str(ent[0])))

            for ent in candidates[: max(1, int(max_tensors))]:
                if (time.monotonic() - t0) >= float(time_budget_s):
                    break
                _tname, t_label, rel_off, nb, _blk_sz, t_sz = ent
                nb_i = int(nb)
                abs_off = int(data_off) + int(rel_off)
                avail = max(0, fsize - abs_off)
                read_len = min(nb_i, int(max_bytes_per_tensor), avail)
                if t_sz > 1 and read_len >= t_sz:
                    read_len = (read_len // t_sz) * t_sz
                if read_len <= 0:
                    continue
                fh.seek(abs_off, os.SEEK_SET)
                buf = fh.read(read_len)
                if not buf:
                    continue
                nbuf = len(buf)
                local_counts = [0] * 256
                for b in buf:
                    local_counts[b] += 1
                weight_scale = float(nb_i) / float(nbuf)
                for bv, cnt in enumerate(local_counts):
                    if cnt:
                        weighted_byte_counts[bv] += float(cnt) * weight_scale
                total_weighted_bytes += float(nb_i)
                total_sampled_bytes += nbuf
                covered_weight_bytes += nb_i
                tensors_sampled += 1
                qtype_weight_bytes[t_label] = qtype_weight_bytes.get(t_label, 0) + nb_i

    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
    if total_sampled_bytes <= 0 or total_weighted_bytes <= 0.0:
        return {
            "status": "NO_PAYLOAD_SAMPLED",
            "sampled_files": sampled_files,
            "tensors_sampled": 0,
            "bytes_sampled": 0,
            "elapsed_ms": elapsed_ms,
            "byte_entropy_bits": None,
            "nibble_entropy_bits": None,
            "ideal_saving_pct": 0.0,
            "realistic_gpu_saving_pct": 0.0,
            "compression_verdict": "NO-GO",
            "recommendation": "Use Speculative Decoding (MTP/DFlash/N-gram) or Megakernel fusion.",
            "tensor_selection_strategy": "size_desc_byte_weighted",
            "weight_coverage_pct": 0.0,
            "quantized_weight_bytes_total": int(quantized_weight_bytes_total),
            "fp_auxiliary_bytes_total": int(fp_auxiliary_bytes_total),
            "sampled_qtype_bytes": {},
        }

    inv_tot = 1.0 / total_weighted_bytes
    h_byte = 0.0
    for c in weighted_byte_counts:
        if c > 0.0:
            prob = c * inv_tot
            h_byte -= prob * math.log2(prob)

    nibble_counts = [0.0] * 16
    for bv, c in enumerate(weighted_byte_counts):
        if c > 0.0:
            nibble_counts[bv & 0x0F] += c
            nibble_counts[(bv >> 4) & 0x0F] += c
    inv_nib = 0.5 * inv_tot
    h_nibble = 0.0
    for c in nibble_counts:
        if c > 0.0:
            prob = c * inv_nib
            h_nibble -= prob * math.log2(prob)

    ideal_saving_pct = max(0.0, (1.0 - (h_byte / 8.0)) * 100.0)
    # Subtract realistic ~7.5% GPU entropy-table/metadata decode tax before break-even
    realistic_gpu_saving_pct = max(0.0, ideal_saving_pct - 7.5)
    verdict = "GO" if realistic_gpu_saving_pct >= 20.0 else "NO-GO"
    dom_q = max(qtype_weight_bytes.items(), key=lambda kv: kv[1])[0] if qtype_weight_bytes else "UNKNOWN"
    coverage_pct = round(
        min(100.0, (100.0 * float(covered_weight_bytes)) / float(max(1, total_model_bytes))),
        2,
    )
    recommendation = (
        "Skewed weight distribution exceeds 20% GPU break-even; entropy compression viable."
        if verdict == "GO"
        else f"Ideal {ideal_saving_pct:.2f}% / realistic {realistic_gpu_saving_pct:.2f}% (<20% GPU break-even for {dom_q}); use Speculative Decoding (MTP/DFlash/N-gram) or Megakernel fusion."
    )

    return {
        "status": "SAMPLED",
        "sampled_files": sampled_files,
        "dominant_sampled_quant": dom_q,
        "tensors_sampled": tensors_sampled,
        "bytes_sampled": total_sampled_bytes,
        "elapsed_ms": elapsed_ms,
        "byte_entropy_bits": round(h_byte, 4),
        "nibble_entropy_bits": round(h_nibble, 4),
        "ideal_saving_pct": round(ideal_saving_pct, 2),
        "realistic_gpu_saving_pct": round(realistic_gpu_saving_pct, 2),
        "compression_verdict": verdict,
        "recommendation": recommendation,
        "tensor_selection_strategy": "size_desc_byte_weighted",
        "weight_coverage_pct": coverage_pct,
        "quantized_weight_bytes_total": int(quantized_weight_bytes_total),
        "fp_auxiliary_bytes_total": int(fp_auxiliary_bytes_total),
        "sampled_qtype_bytes": {
            k: int(v) for k, v in sorted(qtype_weight_bytes.items(), key=lambda kv: (-kv[1], kv[0]))
        },
    }


def compute_deep_batch_diagnostics(
    model: FitModelSpec,
    hardware: FitHardwareEnvelope,
    result: FitResult,
) -> dict[str, Any]:
    """Compute MMVQ->MMQ/mmq-few crossover and exact B=1,8,16 PCIe D2H cost table."""
    sil = hardware.silicon
    is_cpu_only = hardware.topology == "cpu_only" or hardware.vram_usable_mib <= 0.0
    is_uma = bool(sil.is_uma or hardware.topology in ("uma_amd_apu", "uma_apple_metal"))
    discrete_gpu = (not is_uma) and (not is_cpu_only) and result.placement_mode in ("FULL_GPU", "HYBRID_MOE_CACHE")

    q_up = model.quant.upper()
    vocab_n = int(model.vocab_size) if int(model.vocab_size) > 0 else 128256
    vocab_source = "gguf_or_catalog" if int(model.vocab_size) > 0 else "fallback_128k"
    bw_d2h = max(0.2, float(sil.beta_d2h_gbps))
    base_step_us = max(1.0, (1e6 / float(result.pred_tg_tps)) if result.pred_tg_tps > 0.0 else 5000.0)

    # Arithmetic vs bandwidth balance estimates when MMQ TensorCore/DP4A beats MMVQ
    bw_gpu = max(1.0, float(sil.bw_gpu_gbps))
    dp4a_tops = max(1.0, float(getattr(sil, "gpu_dp4a_tops", 0.0) or (bw_gpu * 0.04)))
    ridge_b = max(2, int(round((dp4a_tops * 1e3) / max(1.0, bw_gpu))))
    if q_up.startswith("Q4_0"):
        crossover_b = min(12, max(8, ridge_b // 4 if ridge_b >= 16 else 8))
        crossover_note = f"Q4_0 prefers MMVQ at B=1..{crossover_b}, switching to MMQ TensorCore above B={crossover_b}."
    elif q_up.startswith(("Q4_K", "Q5_K", "Q6_K", "IQ4_XS")):
        crossover_b = 3
        crossover_note = f"{q_up} enters mmq-few regime at B>=3 and full MMQ at B>=8."
    else:
        crossover_b = min(16, max(4, ridge_b // 6 if ridge_b >= 12 else 6))
        crossover_note = f"{q_up} shifts from MMVQ to mmq-few/MMQ around B={crossover_b}."

    pcie_table: list[dict[str, Any]] = []
    for b in (1, 8, 16):
        d2h_bytes = b * vocab_n * 4
        d2h_us = round(float(d2h_bytes) / (bw_d2h * 1000.0), 3) if discrete_gpu else 0.0
        d2h_ms = round(d2h_us / 1000.0, 3)
        step_compute_us = base_step_us * (1.0 + 0.035 * float(b - 1))
        pct_tax = round(100.0 * d2h_us / max(1.0, step_compute_us + d2h_us), 2) if d2h_us > 0.0 else 0.0
        if is_cpu_only:
            regime = "CPU_GEMV" if b == 1 else "CPU_GEMM"
        elif b == 1:
            regime = "MMVQ"
        elif b < crossover_b:
            regime = "MMVQ_wide" if q_up.startswith("Q4_0") else "mmq-few"
        elif b < 16:
            regime = "mmq-few"
        else:
            regime = "MMQ_TensorCore"
        pcie_table.append(
            {
                "batch_size": b,
                "kernel_regime": regime,
                "vocab_d2h_bytes": int(d2h_bytes),
                "vocab_d2h_mib": round(float(d2h_bytes) / (1024.0 * 1024.0), 3),
                "pcie_d2h_us": d2h_us,
                "pcie_d2h_ms": d2h_ms,
                "pct_step_without_gpu_argmax": pct_tax,
            }
        )

    return {
        "batch_crossover": {
            "quant": model.quant,
            "mmvq_to_mmq_crossover_b": int(crossover_b),
            "note": crossover_note,
        },
        "vocab_size_used": vocab_n,
        "vocab_source": vocab_source,
        "pcie_d2h_gbps": round(bw_d2h, 2) if discrete_gpu else None,
        "pcie_d2h_table": pcie_table,
    }


def _normalize_hf_uris(hf_uris: Sequence[str] | str | None) -> list[str]:
    if not hf_uris:
        return []
    raw_items = [hf_uris] if isinstance(hf_uris, str) else list(hf_uris)
    out: list[str] = []
    for item in raw_items:
        for tok in str(item).split(","):
            s = tok.strip()
            if s:
                out.append(s)
    return out


def run_fit_matrix(
    hardware: FitHardwareEnvelope | SiliconModel | str | Path = "p52",
    *,
    models_dir: str | Path | None = None,
    catalog: Sequence[FitModelSpec] | None = None,
    hf_uris: Sequence[str] | str | None = None,
    range_fetcher: Callable[..., Any] | None = None,
    http_fetcher: Callable[..., Any] | None = None,
    head_fetcher: Callable[[str], int | None] | None = None,
    kv_dtype: str = "q8_0",
    vram_usable_mib: float | None = None,
    host_ram_usable_mib: float | None = None,
    graph_vram_floor_mib: float | None = None,
    runtime_overhead_mib: float | None = None,
    recursive: bool = True,
    deep: bool = False,
) -> dict[str, Any]:
    """Evaluate local GGUF models, remote hf:// repos/GGUFs, or reference catalog against target hardware."""
    env = resolve_fit_hardware(
        hardware,
        vram_usable_mib=vram_usable_mib,
        host_ram_usable_mib=host_ram_usable_mib,
        graph_vram_floor_mib=graph_vram_floor_mib,
        runtime_overhead_mib=runtime_overhead_mib,
    )
    hf_list = _normalize_hf_uris(hf_uris)
    if catalog is not None:
        models = list(catalog)
        source_kind = "custom_catalog"
        if hf_list:
            models.extend(
                inspect_remote_hf_model(
                    u,
                    range_fetcher=range_fetcher,
                    http_fetcher=http_fetcher,
                    head_fetcher=head_fetcher,
                )
                for u in hf_list
            )
            source_kind = "custom_catalog+hf_remote"
    elif models_dir is not None or hf_list:
        models = []
        kinds: list[str] = []
        if models_dir is not None:
            models.extend(scan_models_dir(models_dir, recursive=recursive))
            kinds.append("models_dir")
        if hf_list:
            models.extend(
                inspect_remote_hf_model(
                    u,
                    range_fetcher=range_fetcher,
                    http_fetcher=http_fetcher,
                    head_fetcher=head_fetcher,
                )
                for u in hf_list
            )
            kinds.append("hf_remote")
        source_kind = "+".join(kinds)
    else:
        models = list(REFERENCE_FIT_CATALOG)
        source_kind = "reference_catalog"

    results = [evaluate_model_fit(m, env, kv_dtype=kv_dtype) for m in models]

    counts: dict[str, int] = {
        "FULL_GPU": 0,
        "FULL_UMA": 0,
        "HYBRID_MOE_CACHE": 0,
        "CPU_ONLY": 0,
        "OOM": 0,
    }
    for r in results:
        counts[r.placement_mode] = counts.get(r.placement_mode, 0) + 1

    runnable = [r for r in results if r.placement_mode != "OOM"]
    best_speed = max(runnable, key=lambda r: r.pred_tg_tps) if runnable else None
    best_large = max(runnable, key=lambda r: (r.params_b, r.pred_tg_tps)) if runnable else None

    model_dicts: list[dict[str, Any]] = []
    for spec, res in zip(models, results):
        row = asdict(res)
        if deep:
            batch_diag = compute_deep_batch_diagnostics(spec, env, res)
            if spec.local_paths:
                ent = analyze_gguf_entropy(spec.local_paths)
            else:
                ent = {
                    "status": "CATALOG_OR_REMOTE_PRIOR",
                    "sampled_files": [],
                    "tensors_sampled": 0,
                    "bytes_sampled": 0,
                    "elapsed_ms": 0.0,
                    "byte_entropy_bits": None,
                    "nibble_entropy_bits": None,
                    "ideal_saving_pct": 0.0,
                    "realistic_gpu_saving_pct": 0.0,
                    "compression_verdict": "NO-GO",
                    "recommendation": "Empirical prior for Q4/Q5 (<4%..8% net < 20%): prefer Speculative Decoding or Megakernel fusion.",
                }
            row["deep_analysis"] = {
                **batch_diag,
                "entropy_analysis": ent,
            }
        model_dicts.append(row)

    out_rep: dict[str, Any] = {
        "schema_version": MODEL_FIT_SCHEMA_VERSION,
        "source_kind": source_kind,
        "kv_dtype": kv_dtype,
        "deep": bool(deep),
        "hardware": {
            "name": env.name,
            "topology": env.topology,
            "profile_id": env.silicon.profile_id,
            "is_uma": env.silicon.is_uma,
            "bw_gpu_gbps": env.silicon.bw_gpu_gbps,
            "bw_cpu_gbps": env.silicon.bw_cpu_gbps,
            "beta_d2h_gbps": env.silicon.beta_d2h_gbps,
            "pcie_gen": env.pcie_gen,
            "pcie_gen_max": env.pcie_gen_max,
            "pcie_width": env.pcie_width,
            "pcie_width_max": env.pcie_width_max,
            "pcie_downgraded": bool(env.pcie_downgraded),
            "p2_clamped": bool(env.p2_clamped),
            "mem_clock_mhz": env.mem_clock_mhz,
            "max_mem_clock_mhz": env.max_mem_clock_mhz,
            "vram_usable_mib": env.vram_usable_mib,
            "host_ram_usable_mib": env.host_ram_usable_mib,
            "graph_vram_floor_mib": env.graph_vram_floor_mib,
            "runtime_overhead_mib": env.runtime_overhead_mib,
            "provenance": env.provenance,
        },
        "counts": counts,
        "recommendations": {
            "fastest_runnable": best_speed.model_name if best_speed else None,
            "largest_runnable": best_large.model_name if best_large else None,
        },
        "models": model_dicts,
    }
    return out_rep


def _fmt_ctx(ctx: int) -> str:
    if ctx <= 0:
        return "-"
    if ctx >= 1024 and ctx % 1024 == 0:
        return f"{ctx // 1024}K"
    return str(ctx)


def _short_mode(mode: str) -> str:
    return {
        "FULL_GPU": "FULL_GPU",
        "FULL_UMA": "FULL_UMA",
        "HYBRID_MOE_CACHE": "HYB_MOE",
        "CPU_ONLY": "CPU_ONLY",
        "OOM": "OOM",
    }.get(mode, mode[:8])


def _clean_ascii(text: str) -> str:
    s = text.replace("\u2014", "-").replace("\u2013", "-").replace("\t", " ")
    s = re.sub(r"[\x00-\x1f\x7f]+", " ", s)
    return s.encode("ascii", errors="replace").decode("ascii")


def render_fit_table(report: dict[str, Any], *, max_width: int = 78) -> str:
    """Render a crisp pure-ASCII Glass-Box Model Fit Table (strictly <= max_width cols)."""
    w = max(68, min(78, int(max_width)))
    inner = w - 4
    bar = "+" + "-" * (w - 2) + "+"

    def _box_row(text: str) -> str:
        c = _clean_ascii(text)
        if len(c) > inner:
            c = c[: inner - 3] + "..."
        return f"| {c:<{inner}} |"

    hw = report["hardware"]
    counts = report["counts"]
    lines: list[str] = [
        bar,
        _box_row(f"ROOFLAB MODEL FIT MATRIX | {hw['name']}"),
        _box_row(
            f"Topo={hw['topology']} | Pri={hw['vram_usable_mib']:.0f}MiB "
            f"RAM={hw['host_ram_usable_mib']:.0f}MiB Floor={hw['graph_vram_floor_mib']:.0f}MiB"
        ),
        _box_row(
            f"BW: GPU={hw['bw_gpu_gbps']:.1f} GB/s  CPU={hw['bw_cpu_gbps']:.1f} GB/s  "
            f"KV={report['kv_dtype']}"
        ),
        bar,
        _box_row(f"{'Model':<19} {'Quant':<6} {'Mode':<8} {'MaxCtx':>6} {'pp512':>7} {'tg':>7} {'%Ceil':>6}"),
        bar,
    ]

    for m in report["models"]:
        mname = _clean_ascii(str(m["model_name"]))
        if len(mname) > 19:
            mname = mname[:16] + "..."
        q = _clean_ascii(str(m["quant"]))[:6]
        mode = _short_mode(str(m["placement_mode"]))
        ctx_s = _fmt_ctx(int(m["max_safe_ctx"]))
        if m["placement_mode"] == "OOM":
            pp_s = "-"
            tg_s = "-"
            ceil_s = "-"
        else:
            pp_s = f"{float(m['pred_pp512_tps']):.0f}"
            tg_s = f"{float(m['pred_tg_tps']):.1f}"
            ceil_s = f"{float(m['pct_silicon_ceiling']):.0f}%"
        lines.append(
            _box_row(f"{mname:<19} {q:<6} {mode:<8} {ctx_s:>6} {pp_s:>7} {tg_s:>7} {ceil_s:>6}")
        )

    lines.append(bar)
    lines.append(
        _box_row(
            f"Summary: GPU={counts.get('FULL_GPU', 0)} UMA={counts.get('FULL_UMA', 0)} "
            f"HYB={counts.get('HYBRID_MOE_CACHE', 0)} CPU={counts.get('CPU_ONLY', 0)} OOM={counts.get('OOM', 0)}"
        )
    )
    recs = report.get("recommendations") or {}
    lines.append(
        _box_row(
            f"Top Speed: {recs.get('fastest_runnable') or 'none'} | "
            f"Largest Fit: {recs.get('largest_runnable') or 'none'}"
        )
    )
    # Surface up to 2 unique hardware/model diagnostic warnings cleanly within 78 cols
    seen_diags: list[str] = []
    for m in report["models"]:
        for w_msg in (m.get("diagnostic_warnings") or []):
            s_msg = f"[{m.get('model_name', '')[:12]}] {w_msg}"
            if s_msg not in seen_diags:
                seen_diags.append(s_msg)
    if seen_diags:
        lines.append(bar)
        for d_line in seen_diags[:2]:
            lines.append(_box_row(f"WARN: {d_line}"))
    if report.get("deep"):
        lines.append(bar)
        lines.append(_box_row("DEEP DIAGNOSTICS (Shannon Entropy | MMVQ->MMQ | PCIe D2H B=1/8/16)"))
        for m in (report.get("models") or [])[:4]:
            da = m.get("deep_analysis") or {}
            ea = da.get("entropy_analysis") or {}
            bc = da.get("batch_crossover") or {}
            tbl = da.get("pcie_d2h_table") or ()
            d2h_s = "/".join(f"B{row['batch_size']}={row['pcie_d2h_ms']:.2f}ms" for row in tbl)
            lines.append(
                _box_row(
                    f"{str(m.get('model_name') or '')[:16]}: Ent={ea.get('compression_verdict', 'NO-GO')} "
                    f"({float(ea.get('realistic_gpu_saving_pct') or 0.0):.1f}% net) | XOver B={bc.get('mmvq_to_mmq_crossover_b', '?')}"
                )
            )
            if d2h_s:
                lines.append(_box_row(f"  PCIe D2H ({da.get('vocab_size_used', 0)}v): {d2h_s}"))
            act_tot = float(m.get("active_weight_mib") or 0.0)
            act_lm = float(m.get("active_lm_head_mib") or 0.0)
            lm_pct = float(m.get("lm_head_traffic_pct") or 0.0)
            ple_h = float(m.get("ple_host_mib") or 0.0)
            if act_tot > 0.0:
                bb_pct = max(0.0, 100.0 - lm_pct)
                bar_w = 18
                lm_cells = max(0, min(bar_w, int(round(bar_w * lm_pct / 100.0))))
                bb_cells = bar_w - lm_cells
                stack = "[" + ("#" * bb_cells) + ("=" * lm_cells) + "]"
                ple_s = f" | PLE={ple_h:.0f}MiB host" if ple_h > 0.0 else ""
                lines.append(
                    _box_row(f"  Read/tok: {stack} BB={bb_pct:.0f}% LM={lm_pct:.0f}% ({act_lm:.0f}MiB){ple_s}")
                )
            act_hc = float(m.get("active_hc_mib") or 0.0)
            hc_pct_v = float(m.get("hc_traffic_pct") or 0.0)
            rec_st = float(m.get("recurrent_state_mib") or 0.0)
            idx_kp = float(m.get("indexer_kpool_at_max_ctx_mib") or 0.0)
            nextn_m = float(m.get("nextn_active_mib") or 0.0)
            if act_hc > 0.0 or rec_st > 0.0 or idx_kp > 0.0 or nextn_m > 0.0:
                hyb_parts: list[str] = []
                if act_hc > 0.0:
                    hyb_parts.append(f"HC={act_hc:.0f}M({hc_pct_v:.1f}%)")
                if rec_st > 0.0:
                    hyb_parts.append(f"Rec={rec_st:.1f}M")
                if idx_kp > 0.0:
                    hyb_parts.append(f"IdxK={idx_kp:.0f}M")
                if nextn_m > 0.0:
                    hyb_parts.append(f"MTP={nextn_m:.1f}M")
                lines.append(_box_row("  Hybrid  : " + " | ".join(hyb_parts)))
    lines.append(bar)
    return "\n".join(lines) + "\n"


def _assert_finite(obj: Any) -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float in model_fit output: {obj}")
    elif isinstance(obj, dict):
        for v in obj.values():
            _assert_finite(v)
    elif isinstance(obj, list):
        for v in obj:
            _assert_finite(v)


def fit_matrix_to_json(report: dict[str, Any]) -> str:
    """Serialize fit matrix report to strict finite JSON (allow_nan=False)."""
    _assert_finite(report)
    return json.dumps(report, indent=2, allow_nan=False) + "\n"


# ---------------------------------------------------------------------------
# Qwen4-35B-A3B-DFlash2 shared-head block drafter: exact geometry-derived sizing
# ---------------------------------------------------------------------------

DFLASH2_SIZING_SCHEMA_VERSION = "rooflab_dflash2_sizing_v1"
DFLASH2_QUANTS: tuple[str, ...] = ("Q4_0", "Q4_K_M", "Q8_0", "BF16")
DFLASH2_TARGET_MODEL = "Qwen4-35B-A3B-UD-IQ4_XS"

# Measured single RTX 3090 anchors for the target (plain c=1, 16K ctx, q8_0 KV, lazy PLE in host RAM).
QWEN4_35B_A3B_UD_IQ4_XS_PLAIN_VRAM_MIB = 19290.0
QWEN4_35B_A3B_UD_IQ4_XS_PLAIN_CTX = 16384
QWEN4_35B_A3B_UD_IQ4_XS_PLE_HOST_MIB = 10986.57

_GGML_BLOCK_GEOMETRY: dict[str, tuple[int, int]] = {lbl: (blk, sz) for lbl, blk, sz in _GGML_TYPES.values()}
_DFLASH2_BASE_MATRIX_TYPE: dict[str, str] = {"Q4_0": "Q4_0", "Q4_K_M": "Q4_K", "Q8_0": "Q8_0", "BF16": "BF16"}


@dataclass(frozen=True)
class DFlash2DraftGeometry:
    """Exact `DFlash2DraftModel` hyper-parameters (defaults: Qwen4-35B-A3B-DFlash2)."""

    model_name: str = "Qwen4-35B-A3B-DFlash2"
    architecture: str = "DFlash2DraftModel"
    target_model: str = DFLASH2_TARGET_MODEL
    num_hidden_layers: int = 5
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 128
    sliding_window: int = 2048
    block_size: int = 8
    has_embed_tokens: bool = False
    target_layer_ids: tuple[int, ...] = (19, 23, 27, 31, 35)

    def __post_init__(self) -> None:
        for fname in (
            "num_hidden_layers",
            "hidden_size",
            "intermediate_size",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "sliding_window",
            "block_size",
        ):
            val = getattr(self, fname)
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"DFlash2 geometry field {fname} must be a positive int, got {val!r}")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be a multiple of num_key_value_heads")
        ids = tuple(self.target_layer_ids)
        if not ids or any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in ids):
            raise ValueError("target_layer_ids must be a non-empty tuple of non-negative ints")
        if any(b <= a for a, b in zip(ids, ids[1:])):
            raise ValueError("target_layer_ids must be strictly ascending")
        if self.has_embed_tokens:
            raise ValueError(
                "has_embed_tokens=True is not a shared-head drafter; size it from its GGUF via load_gguf_fit_spec()"
            )

    @property
    def kv_elems_per_layer_per_token(self) -> int:
        """K + V cache elements per draft layer per cached token."""
        return 2 * self.num_key_value_heads * self.head_dim

    def tensor_shapes(self) -> list[tuple[str, tuple[int, ...], int]]:
        """Canonical tensor list as (gguf_name, gguf_dims (n_in, n_out), layer_idx or -1)."""
        h = self.hidden_size
        ff = self.intermediate_size
        q_dim = self.num_attention_heads * self.head_dim
        kv_dim = self.num_key_value_heads * self.head_dim
        out: list[tuple[str, tuple[int, ...], int]] = []
        for i in range(self.num_hidden_layers):
            out.extend(
                [
                    (f"blk.{i}.attn_norm.weight", (h,), i),
                    (f"blk.{i}.attn_q.weight", (h, q_dim), i),
                    (f"blk.{i}.attn_k.weight", (h, kv_dim), i),
                    (f"blk.{i}.attn_v.weight", (h, kv_dim), i),
                    (f"blk.{i}.attn_q_norm.weight", (self.head_dim,), i),
                    (f"blk.{i}.attn_k_norm.weight", (self.head_dim,), i),
                    (f"blk.{i}.attn_output.weight", (q_dim, h), i),
                    (f"blk.{i}.ffn_norm.weight", (h,), i),
                    (f"blk.{i}.ffn_gate.weight", (h, ff), i),
                    (f"blk.{i}.ffn_up.weight", (h, ff), i),
                    (f"blk.{i}.ffn_down.weight", (ff, h), i),
                ]
            )
        out.append(("fc.weight", (len(self.target_layer_ids) * h, h), -1))
        out.append(("hidden_norm.weight", (h,), -1))
        out.append(("output_norm.weight", (h,), -1))
        return out


QWEN4_35B_A3B_DFLASH2 = DFlash2DraftGeometry()


def _normalize_dflash2_quant(quant: str) -> str:
    q = str(quant).strip().upper()
    if q not in DFLASH2_QUANTS:
        raise ValueError(f"Unsupported DFlash2 drafter quant {quant!r} (supported: {', '.join(DFLASH2_QUANTS)})")
    return q


def _use_more_bits(i_layer: int, n_layers: int) -> bool:
    """Stock llama-quantize `use_more_bits` layer selector for the *_K_M mixes."""
    return i_layer < n_layers // 8 or i_layer >= 7 * n_layers // 8 or (i_layer - n_layers // 8) % 3 == 2


def dflash2_tensor_table(
    quant: str,
    geometry: DFlash2DraftGeometry | None = None,
) -> list[dict[str, Any]]:
    """Exact per-tensor GGML type and byte table for a DFlash2 drafter quantization.

    1-D norm gains stay F32. 2-D matrices use the base type of the quant; `Q4_K_M`
    follows the stock llama-quantize mix (Q6_K for `attn_v` and `ffn_down` on
    `use_more_bits` layers, Q4_K elsewhere). No `token_embd`, `output`, or
    per-layer lookup tensors exist: the drafter shares the target embedding and head.
    """
    q = _normalize_dflash2_quant(quant)
    geo = geometry if geometry is not None else QWEN4_35B_A3B_DFLASH2
    base_type = _DFLASH2_BASE_MATRIX_TYPE[q]
    rows: list[dict[str, Any]] = []
    for name, dims, layer_idx in geo.tensor_shapes():
        if len(dims) == 1:
            t_label = "F32"
        elif q == "Q4_K_M" and name.endswith((".attn_v.weight", ".ffn_down.weight")) and _use_more_bits(
            layer_idx, geo.num_hidden_layers
        ):
            t_label = "Q6_K"
        else:
            t_label = base_type
        blk_sz, t_sz = _GGML_BLOCK_GEOMETRY[t_label]
        if dims[0] % blk_sz != 0:
            raise ValueError(
                f"{name}: row length {dims[0]} is not a multiple of the {t_label} block ({blk_sz}); "
                "exact sizing unsupported for this geometry"
            )
        n_el = 1
        for d in dims:
            n_el *= int(d)
        rows.append(
            {
                "name": name,
                "dims": [int(d) for d in dims],
                "ggml_type": t_label,
                "n_elems": n_el,
                "n_bytes": (n_el // blk_sz) * t_sz,
            }
        )
    return rows


def dflash2_weight_bytes(quant: str, geometry: DFlash2DraftGeometry | None = None) -> int:
    """Exact drafter tensor-data bytes (== bytes read by one draft block step)."""
    return sum(int(r["n_bytes"]) for r in dflash2_tensor_table(quant, geometry))


def dflash2_kv_bytes(
    ctx_len: int,
    kv_dtype: str = "q8_0",
    geometry: DFlash2DraftGeometry | None = None,
) -> int:
    """Exact drafter K+V cache bytes: every layer is capped at the sliding window."""
    geo = geometry if geometry is not None else QWEN4_35B_A3B_DFLASH2
    kd = str(kv_dtype).strip().lower()
    if kd not in KV_BPE:
        raise ValueError(f"Unsupported KV dtype {kv_dtype!r} (supported: {', '.join(sorted(KV_BPE))})")
    toks = max(0, min(int(ctx_len), geo.sliding_window))
    elems = geo.num_hidden_layers * toks * geo.kv_elems_per_layer_per_token
    return int(round(float(elems) * KV_BPE[kd]))


def dflash2_fit_spec(quant: str, geometry: DFlash2DraftGeometry | None = None) -> FitModelSpec:
    """Build the exact shared-head drafter FitModelSpec (`lm_head_mib == 0`, no embedding, no PLE)."""
    q = _normalize_dflash2_quant(quant)
    geo = geometry if geometry is not None else QWEN4_35B_A3B_DFLASH2
    table = dflash2_tensor_table(q, geo)
    w_mib = round(sum(int(r["n_bytes"]) for r in table) / (1024.0 * 1024.0), 2)
    return FitModelSpec(
        model_name=geo.model_name,
        quant=q,
        params_b=round(sum(int(r["n_elems"]) for r in table) / 1e9, 4),
        total_weight_mib=w_mib,
        shared_weight_mib=w_mib,
        expert_weight_mib=0.0,
        token_embd_mib=0.0,
        architecture="dflash",
        n_layers=geo.num_hidden_layers,
        n_kv_layers=geo.num_hidden_layers,
        n_swa_layers=geo.num_hidden_layers,
        sliding_window=geo.sliding_window,
        kv_elems_per_layer_per_token=geo.kv_elems_per_layer_per_token,
        d_model=geo.hidden_size,
        native_ctx=CTX_LADDER[-1],
        source="dflash2-geometry",
        lm_head_mib=0.0,
        tied_embeddings=False,
        vocab_size=0,
        dense_ff_dim=geo.intermediate_size,
        ple_emb_mib=0.0,
    )


def size_dflash2_pair(
    quant: str,
    *,
    target: FitModelSpec | None = None,
    hardware: FitHardwareEnvelope | SiliconModel | str | Path = "rtx3090",
    ctx_len: int = QWEN4_35B_A3B_UD_IQ4_XS_PLAIN_CTX,
    kv_dtype: str = "q8_0",
    draft_kv_dtype: str | None = None,
    geometry: DFlash2DraftGeometry | None = None,
) -> dict[str, Any]:
    """Exact drafter active bytes/step and paired VRAM sizing next to its target.

    The drafter owns no `lm_head` or embedding (`lm_head_mib == 0`): the target head it
    re-reads per step is reported separately and never counted as drafter bytes or VRAM.
    Target PLE lookup tables stay in host RAM and are excluded from every VRAM figure.

    With `target=None` the target side is the measured RTX 3090 plain footprint
    (`QWEN4_35B_A3B_UD_IQ4_XS_PLAIN_VRAM_MIB` at 16K q8_0, runtime included); pass a
    `FitModelSpec` (for example from `load_gguf_fit_spec`) to size from tensor bytes.
    """
    q = _normalize_dflash2_quant(quant)
    geo = geometry if geometry is not None else QWEN4_35B_A3B_DFLASH2
    if isinstance(ctx_len, bool) or not isinstance(ctx_len, int) or ctx_len <= 0:
        raise ValueError(f"ctx_len must be a positive int, got {ctx_len!r}")
    ctx = int(ctx_len)
    env = resolve_fit_hardware(hardware)
    mib = 1024.0 * 1024.0

    table = dflash2_tensor_table(q, geo)
    w_bytes = sum(int(r["n_bytes"]) for r in table)
    type_bytes: dict[str, int] = {}
    for r in table:
        type_bytes[r["ggml_type"]] = type_bytes.get(r["ggml_type"], 0) + int(r["n_bytes"])
    d_kv_dtype = str(draft_kv_dtype or kv_dtype).strip().lower()
    d_kv_bytes = dflash2_kv_bytes(ctx, d_kv_dtype, geo)
    d_vram_mib = (w_bytes + d_kv_bytes) / mib

    t_weights_mib: float | None = None
    t_kv_mib: float | None = None
    t_runtime_mib: float | None = None
    shared_head_bytes: int | None = None
    if target is not None:
        target_source = "fit_spec"
        target_name = f"{target.model_name}-{target.quant}"
        t_weights_mib = max(0.0, target.total_weight_mib - target.ple_emb_mib)
        t_kv_mib = target.estimate_kv_mib(ctx, kv_dtype)
        t_runtime_mib = float(env.runtime_overhead_mib)
        t_ple_mib = float(target.ple_emb_mib)
        t_ctx = ctx
        shared_head_bytes = int(round(target.lm_head_mib * mib))
        target_vram_mib = t_weights_mib + t_kv_mib + t_runtime_mib
    else:
        target_source = "measured_rtx3090_plain"
        target_name = geo.target_model
        t_ple_mib = QWEN4_35B_A3B_UD_IQ4_XS_PLE_HOST_MIB
        t_ctx = QWEN4_35B_A3B_UD_IQ4_XS_PLAIN_CTX
        target_vram_mib = QWEN4_35B_A3B_UD_IQ4_XS_PLAIN_VRAM_MIB

    is_host_only = env.topology == "cpu_only" or env.vram_usable_mib <= 0.0
    floor_mib = 0.0 if (env.silicon.is_uma or is_host_only) else float(env.graph_vram_floor_mib)
    cap_mib = max(0.0, float(env.vram_usable_mib) - floor_mib)
    pair_mib = target_vram_mib + d_vram_mib

    report: dict[str, Any] = {
        "schema_version": DFLASH2_SIZING_SCHEMA_VERSION,
        "drafter": geo.model_name,
        "drafter_architecture": geo.architecture,
        "quant": q,
        "target": target_name,
        "target_source": target_source,
        "hardware": env.name,
        "ctx_len": ctx,
        "kv_dtype": str(kv_dtype).strip().lower(),
        "draft_kv_dtype": d_kv_dtype,
        "tensor_count": len(table),
        "param_count": sum(int(r["n_elems"]) for r in table),
        "ggml_type_bytes": dict(sorted(type_bytes.items())),
        "draft_weight_bytes": w_bytes,
        "draft_weight_mib": round(w_bytes / mib, 2),
        "draft_token_embd_mib": 0.0,
        "draft_lm_head_mib": 0.0,
        "draft_ple_mib": 0.0,
        "draft_active_bytes_per_step": w_bytes,
        "draft_active_mib_per_step": round(w_bytes / mib, 2),
        "draft_block_size": geo.block_size,
        "draft_active_bytes_per_block_token": round(w_bytes / float(geo.block_size), 1),
        "shared_lm_head_bytes_per_step": shared_head_bytes,
        "draft_kv_window_tokens": min(ctx, geo.sliding_window),
        "draft_kv_bytes": d_kv_bytes,
        "draft_kv_mib": round(d_kv_bytes / mib, 2),
        "draft_vram_increment_mib": round(d_vram_mib, 2),
        "target_ctx_len": t_ctx,
        "target_vram_weight_mib": None if t_weights_mib is None else round(t_weights_mib, 2),
        "target_kv_mib": None if t_kv_mib is None else round(t_kv_mib, 2),
        "target_runtime_overhead_mib": None if t_runtime_mib is None else round(t_runtime_mib, 2),
        "target_vram_mib": round(target_vram_mib, 2),
        "target_ple_host_mib": round(t_ple_mib, 2),
        "pair_vram_mib": round(pair_mib, 2),
        "vram_cap_mib": round(cap_mib, 2),
        "vram_headroom_mib": round(cap_mib - pair_mib, 2),
        "fits_vram": bool(cap_mib > 0.0 and pair_mib <= cap_mib),
    }
    _assert_finite(report)
    return report


def size_dflash2_pair_matrix(
    *,
    quants: Sequence[str] = DFLASH2_QUANTS,
    target: FitModelSpec | None = None,
    hardware: FitHardwareEnvelope | SiliconModel | str | Path = "rtx3090",
    ctx_len: int = QWEN4_35B_A3B_UD_IQ4_XS_PLAIN_CTX,
    kv_dtype: str = "q8_0",
    draft_kv_dtype: str | None = None,
    geometry: DFlash2DraftGeometry | None = None,
) -> dict[str, Any]:
    """Size every drafter quantization (default Q4_0, Q4_K_M, Q8_0, BF16) against one target."""
    geo = geometry if geometry is not None else QWEN4_35B_A3B_DFLASH2
    rows = [
        size_dflash2_pair(
            q,
            target=target,
            hardware=hardware,
            ctx_len=ctx_len,
            kv_dtype=kv_dtype,
            draft_kv_dtype=draft_kv_dtype,
            geometry=geo,
        )
        for q in quants
    ]
    if not rows:
        raise ValueError("At least one drafter quant is required")
    geo_d = asdict(geo)
    geo_d["target_layer_ids"] = list(geo.target_layer_ids)
    report: dict[str, Any] = {
        "schema_version": DFLASH2_SIZING_SCHEMA_VERSION,
        "geometry": geo_d,
        "target": rows[0]["target"],
        "target_source": rows[0]["target_source"],
        "rows": rows,
    }
    _assert_finite(report)
    return report
