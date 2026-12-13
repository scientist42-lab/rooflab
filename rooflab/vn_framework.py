"""Lean Von-Neumann Hardware/Workload Core & Coupled Roofline/Placement Solver.

Slimmed core (~435 LOC) fixing all 4 structural bugs of the legacy monolith:
  1. Per-tier compute FLOPs (GPU vs CPU split, MoE k_active vs u_eff, partial
     looped-layer streaming, and live ReplaySSM Tier-0 VRAM deduction).
  2. Empirical MRC hit-rate delegation to `hysteresis_cache` (no power-law stub).
  3. Coupled Layer-0 `hw-probe` physics (`k_cpu_dma`, `k_dma_cpu`, PCIe
     `alpha + size/beta`, GPU/CPU DAG overlap) delegated to `dag_solver`.
  4. Online EWMA speculative control delegated to `spec_control` (no static priors).
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from .dag_solver import SiliconModel, predict_hybrid_step
from .hysteresis_cache import EmpiricalMRC, compute_r_min, estimate_hit_rate
from .roofline_probe import BUILTIN_PROFILES, HardwareProfile
from .spec_control import EwmaAcceptanceEstimator, expected_unique_experts_cc, make_moe_verify_cost_fn, solve_optimal_k
from .wsp_inspect import inspect_gguf, report_to_dict

SCHEMA_VERSION = "2.0.0"
DEFAULT_BUS_EFFICIENCY = 0.85
EMPIRICAL_DTYPE_ENTROPY_BITS = {"F32": 6.60, "F16": 6.07, "BF16": 6.20, "Q8_0": 7.72, "Q6_K": 7.94, "Q5_K": 7.86, "Q4_K": 7.79, "Q4_0": 7.65, "Q3_K": 7.74, "Q2_K": 7.68, "IQ4_XS": 7.81}
DTYPE_BYTES_PER_PARAM = {"F32": 4.0, "F16": 2.0, "BF16": 2.0, "Q8_0": 34.0 / 32.0, "Q6_K": 210.0 / 256.0, "Q5_K": 176.0 / 256.0, "Q4_K": 144.0 / 256.0, "Q4_0": 18.0 / 32.0, "Q3_K": 110.0 / 256.0, "Q2_K": 84.0 / 256.0, "IQ4_XS": 136.0 / 256.0}
KV_BYTES_PER_ELEM = {"f16": 2.0, "q8_0": 34.0 / 32.0}


class HardwareDomain(str, Enum):
    DISCRETE_PCIE = "discrete_pcie"; UNIFIED_MEMORY = "unified_memory"
    CPU_ONLY = "cpu_only"; HYBRID_SPLIT_PLANE = "hybrid_split_plane"


class TierKind(str, Enum):
    ONCHIP = "onchip"; VRAM = "vram"; UMA = "uma"; HOST_RAM = "host_ram"; NVME = "nvme"; CLOUD = "cloud"


class ExecutionRegime(str, Enum):
    FULL_GPU_RESIDENT = "FULL_GPU_RESIDENT"; FULL_UMA_RESIDENT = "FULL_UMA_RESIDENT"
    HYBRID_MOE_CACHE = "HYBRID_MOE_CACHE"; HYBRID_LAYER_SPLIT = "HYBRID_LAYER_SPLIT"
    CPU_ONLY_RESIDENT = "CPU_ONLY_RESIDENT"; NVME_STREAMING_REQUIRED = "NVME_STREAMING_REQUIRED"


@dataclass(frozen=True)
class TierSpec:
    tier_id: str; name: str; kind: TierKind; capacity_mib: float; measured_bw_gbs: float
    latency_us: float; alloc_granularity_bytes: int; physical_pool_id: str; bg_headroom_mib: float = 0.0
    @property
    def usable_mib(self) -> float:
        return max(0.0, self.capacity_mib - self.bg_headroom_mib)

@dataclass(frozen=True)
class InterconnectSpec:
    src_tier: str; dst_tier: str; measured_bw_gbs: float; zero_copy: bool = False; pinned_supported: bool = True

@dataclass(frozen=True)
class ComputeUnitSpec:
    unit_id: str; arch: str; attached_tier: str; isa_features: tuple[str, ...]; fp32_tflops: float; quant_tops: float
    regs_per_sm: int = 0; smem_per_sm_bytes: int = 0; slow_f2f_ratio: float = 1.0
    tdp_domain: str = "discrete"; excluded_reason: str | None = None

@dataclass(frozen=True)
class ThermalEnvelope:
    max_start_temp_c: float = 80.0; aa_decode_cv_pct: float = 1.0; aa_prefill_cv_pct: float = 2.5
    clock_jitter_ratio: float = 1.0; tdp_cap_watts: float | None = None

@dataclass
class VonNeumannProfile:
    profile_id: str; name: str; description: str; domain: HardwareDomain
    tiers: dict[str, TierSpec]; interconnects: list[InterconnectSpec]; compute_units: dict[str, ComputeUnitSpec]
    thermal: ThermalEnvelope = field(default_factory=ThermalEnvelope)
    runtime_overhead_mib: float = 340.0; cpu_cores: int = 6
    backend_quirks: dict[str, Any] = field(default_factory=dict); notes: list[str] = field(default_factory=list)

    def is_unified_memory(self) -> bool:
        return self.domain == HardwareDomain.UNIFIED_MEMORY or any(t.kind == TierKind.UMA for t in self.tiers.values())
    def primary_tier(self) -> TierSpec | None:
        return next((t for t in self.tiers.values() if t.kind in (TierKind.VRAM, TierKind.UMA)), None)
    def host_tier(self) -> TierSpec:
        for k in (TierKind.HOST_RAM, TierKind.UMA):
            t = next((x for x in self.tiers.values() if x.kind == k), None)
            if t is not None:
                return t
        raise ValueError(f"Profile {self.profile_id!r} lacks host/UMA tier")
    def storage_tier(self) -> TierSpec | None:
        return next((t for t in self.tiers.values() if t.kind == TierKind.NVME), None)
    def active_compute_units(self) -> list[ComputeUnitSpec]:
        return [u for u in self.compute_units.values() if u.excluded_reason is None]
    def primary_compute_unit(self) -> ComputeUnitSpec:
        active = self.active_compute_units()
        if not active:
            raise ValueError(f"Profile {self.profile_id!r} has no active compute units")
        prim = self.primary_tier()
        return next((u for u in active if prim is not None and u.attached_tier == prim.tier_id), active[0])
    def host_compute_unit(self) -> ComputeUnitSpec | None:
        host = self.host_tier()
        return next((u for u in self.active_compute_units() if u.attached_tier == host.tier_id), None)
    def _edge(self, src: str, dst: str) -> InterconnectSpec | None:
        return next((e for e in self.interconnects if e.src_tier == src and e.dst_tier == dst), None)
    def transfer_bw_gbs(self, src: str, dst: str) -> float:
        if src == dst:
            return self.tiers[src].measured_bw_gbs
        edge = self._edge(src, dst)
        if edge is not None:
            return edge.measured_bw_gbs
        if src in self.tiers and dst in self.tiers and self.tiers[src].physical_pool_id == self.tiers[dst].physical_pool_id:
            return min(self.tiers[src].measured_bw_gbs, self.tiers[dst].measured_bw_gbs)
        return 0.0
    def is_zero_copy_edge(self, src: str, dst: str) -> bool:
        edge = self._edge(src, dst)
        return True if src == dst else (edge.zero_copy if edge is not None else (src in self.tiers and dst in self.tiers and self.tiers[src].physical_pool_id == self.tiers[dst].physical_pool_id))
    def hardware_hash(self) -> str:
        p, h, cu = self.primary_tier(), self.host_tier(), self.primary_compute_unit()
        return hashlib.sha256(f"{self.profile_id}|{self.domain.value}|{cu.arch}|{int(round(p.usable_mib)) if p else 0}|{int(round(h.usable_mib))}|{self.cpu_cores}".encode()).hexdigest()[:10]
    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["domain"] = self.domain.value
        for t in raw["tiers"].values():
            t["kind"] = t["kind"].value if isinstance(t["kind"], TierKind) else str(t["kind"])
        return raw
    @classmethod
    def from_hardware_profile(cls, p: HardwareProfile) -> "VonNeumannProfile":
        if p.architecture_class == "cpu_only" or p.gpu_vram_mib <= 0:
            return _preset(p.name, p.name, p.description, HardwareDomain.CPU_ONLY, host_mib=p.host_ram_mib, host_bg=max(2048.0, p.host_ram_mib * 0.12), host_bw=p.host_mem_bw_gbs, cpu_cores=p.cpu_cores, cpu_isa=tuple(p.cpu_isa), cpu_tops=max(0.5, float(p.gpu_int8_or_fp16_tops)), overhead=384.0)
        dom = HardwareDomain.UNIFIED_MEMORY if p.is_unified_memory else HardwareDomain.DISCRETE_PCIE
        quirks = {"require_no_mmap": True, "ab_rocm_vs_vulkan": True} if p.gpu_arch == "gfx1151" else {}
        return _preset(p.name, p.name, p.description, dom, gpu_mib=p.gpu_vram_mib, gpu_bg=max(0.0, float(p.gpu_vram_mib - p.gpu_usable_vram_mib)), gpu_bw=p.gpu_mem_bw_gbs, gpu_arch=p.gpu_arch, gpu_fp32=p.gpu_fp32_tflops, gpu_tops=p.gpu_int8_or_fp16_tops, host_mib=p.host_ram_mib, host_bg=max(3072.0, p.host_ram_mib * 0.12), host_bw=p.host_mem_bw_gbs, pcie_bw=p.pcie_bw_gbs, cpu_cores=p.cpu_cores, cpu_isa=tuple(p.cpu_isa), overhead=800.0 if p.gpu_arch == "gfx1151" else (340.0 if p.gpu_arch == "sm_61" else 650.0), quirks=quirks)


HardwareGraph = VonNeumannProfile


def _preset(
    pid: str, name: str, desc: str, domain: HardwareDomain, *, host_mib: float, host_bg: float, host_bw: float,
    cpu_cores: int, cpu_isa: tuple[str, ...] = ("AVX2", "FMA"), cpu_fp32: float = 0.74, cpu_tops: float = 1.49,
    gpu_mib: float = 0.0, gpu_bg: float = 0.0, gpu_bw: float = 0.0, gpu_arch: str = "none", gpu_fp32: float = 0.0,
    gpu_tops: float = 0.0, pcie_bw: float = 12.95, pcie_d2h: float | None = None, nvme_bw: float = 3.0,
    overhead: float = 340.0, thermal: ThermalEnvelope | None = None, quirks: dict[str, Any] | None = None,
    excluded_igpu: ComputeUnitSpec | None = None, measured: bool = False,
) -> VonNeumannProfile:
    is_uma = domain == HardwareDomain.UNIFIED_MEMORY
    pool_h = "unified_pool" if is_uma else "host_dram"
    tiers = {"host_ram": TierSpec("host_ram", "Host RAM", TierKind.HOST_RAM, float(host_mib), float(host_bw), 0.09, 4096, pool_h, float(host_bg)), "nvme": TierSpec("nvme", "NVMe", TierKind.NVME, 1024.0 * 1024.0, float(nvme_bw), 40.0, 4096, "nvme0")}
    edges = [InterconnectSpec("nvme", "host_ram", float(nvme_bw), False, False)]
    compute = {"cpu": ComputeUnitSpec("cpu", "x86_cpu", "host_ram", cpu_isa, cpu_fp32, cpu_tops, tdp_domain="cpu_pkg")}
    if domain != HardwareDomain.CPU_ONLY and gpu_mib > 0:
        tid, tk = ("uma", TierKind.UMA) if is_uma else ("vram", TierKind.VRAM)
        tiers[tid] = TierSpec(tid, f"{name} Primary", tk, float(gpu_mib), float(gpu_bw), 0.11 if is_uma else 0.25, 4096 if is_uma else 256, pool_h if is_uma else "gpu_vram", float(gpu_bg))
        xbw, xbw_d2h = (float(gpu_bw), float(gpu_bw)) if is_uma else (float(pcie_bw), float(pcie_d2h or pcie_bw))
        edges = [InterconnectSpec("host_ram", tid, xbw, is_uma, True), InterconnectSpec(tid, "host_ram", xbw_d2h, is_uma, True)] + edges
        compute["gpu"] = ComputeUnitSpec("gpu", gpu_arch, tid, ("__dp4a",) if gpu_arch == "sm_61" else ("__dp4a", "tensor_core", "fp16"), gpu_fp32, gpu_tops, slow_f2f_ratio=0.25 if gpu_arch == "sm_61" else 1.0, tdp_domain="soc" if is_uma else "dgpu")
    if excluded_igpu is not None:
        compute[excluded_igpu.unit_id] = excluded_igpu
    return VonNeumannProfile(pid, name, desc, domain, tiers, edges, compute, thermal or ThermalEnvelope(), overhead, cpu_cores, {"measured_silicon_profile": measured, **(quirks or {})})


VN_PROFILES: dict[str, VonNeumannProfile] = {
    "orion-p52-p1000": _preset("orion-p52-p1000", "ThinkPad P52 (i7-8850H + Quadro P1000)", "Measured i7-8850H + Quadro P1000 sm_61", HardwareDomain.DISCRETE_PCIE, gpu_mib=4031.0, gpu_bg=131.0, gpu_bw=82.39, gpu_arch="sm_61", gpu_fp32=1.55, gpu_tops=6.22, host_mib=31836.0, host_bg=4836.0, host_bw=36.71, pcie_bw=12.95, pcie_d2h=13.03, cpu_cores=6, cpu_isa=("AVX2", "FMA", "F16C"), cpu_fp32=0.744, cpu_tops=1.488, overhead=340.0, thermal=ThermalEnvelope(80.0, 0.525, 2.310, 2364.0 / 3674.0, 45.0), quirks={"cuda_arch": "sm_61", "pcie_alpha_us": 8.2, "k_cpu_dma": 0.702, "k_dma_cpu": 0.865, "launch_bubble_us": 9.4, "graph100_per_node_us": 0.68}, excluded_igpu=ComputeUnitSpec("igpu", "intel_gen9_uhd630", "host_ram", (), 0.44, 0.44, tdp_domain="cpu_pkg", excluded_reason="Competes for 45W TDP and DDR4"), measured=True),
    "amd-strix-halo-apu": _preset("amd-strix-halo-apu", "AMD Strix Halo 128 GiB UMA (ref)", "Reference UMA APU (calibrate via hw-probe)", HardwareDomain.UNIFIED_MEMORY, gpu_mib=114688.0, gpu_bg=8688.0, gpu_bw=215.0, gpu_arch="gfx1151", gpu_fp32=23.0, gpu_tops=59.0, host_mib=131072.0, host_bg=16384.0, host_bw=215.0, cpu_cores=16, cpu_fp32=2.4, cpu_tops=6.0, overhead=800.0, quirks={"zero_copy_uma": True, "require_no_mmap": True, "ab_rocm_vs_vulkan": True, "uma_pool_alpha": 0.18}),
    "rtx-3090-discrete": _preset("rtx-3090-discrete", "RTX 3090 24 GiB (ref)", "Reference sm_86 discrete GPU", HardwareDomain.DISCRETE_PCIE, gpu_mib=24576.0, gpu_bg=1576.0, gpu_bw=820.0, gpu_arch="sm_86", gpu_fp32=35.6, gpu_tops=142.0, host_mib=65536.0, host_bg=8192.0, host_bw=50.0, pcie_bw=24.0, cpu_cores=8, cpu_fp32=1.1, cpu_tops=2.2, overhead=650.0, quirks={"cuda_arch": "sm_86", "k_cpu_dma": 0.85, "k_dma_cpu": 0.90}),
    "epyc-cpu-only": _preset("epyc-cpu-only", "Server 64C CPU-Only (ref)", "Reference 64C DDR5 CPU-only host", HardwareDomain.CPU_ONLY, host_mib=262144.0, host_bg=16384.0, host_bw=280.0, cpu_cores=64, cpu_fp32=4.5, cpu_tops=18.0, overhead=512.0),
}


@dataclass
class WorkloadSpec:
    model_name: str; architecture: str; total_weight_mib: float; shared_weight_mib: float
    expert_weight_mib: float = 0.0; token_embd_mib: float = 0.0; weight_dtype: str = "Q4_K"
    byte_entropy_bits: float | None = None; expert_count: int = 0; experts_active: int = 0
    n_layers: int = 32; n_kv_layers: int = 32; n_swa_layers: int = 0; n_recurrent_layers: int = 0
    sliding_window: int = 0; kv_elems_per_layer_per_token: int = 512; kv_elems_swa_per_layer_per_token: int = 0; d_model: int = 2048
    ctx_size: int = 32768; eval_ctx_tokens: int = 512; parallel_slots: int = 1
    loop_count: int = 1; looped_layer_fraction: float = 1.0; draft_kind: str = "none"
    draft_weight_mib: float = 0.0; draft_kv_mib: float = 0.0; draft_n_max: int = 3
    domain: str = "general"; routing_correlation_gamma: float = 0.31

    def __post_init__(self) -> None:
        if self.byte_entropy_bits is None:
            self.byte_entropy_bits = EMPIRICAL_DTYPE_ENTROPY_BITS.get(self.weight_dtype.upper(), 7.79)
        part = self.shared_weight_mib + self.expert_weight_mib + self.token_embd_mib
        if self.total_weight_mib <= 0.0 and part > 0.0:
            self.total_weight_mib = round(part, 4)
        elif abs(part - self.total_weight_mib) > 1e-3:
            rem = self.total_weight_mib - self.expert_weight_mib - self.token_embd_mib
            if rem >= 0.0:
                self.shared_weight_mib = round(rem, 4)
            else:
                self.total_weight_mib = round(part, 4)

    @property
    def is_sparse_moe(self) -> bool:
        return self.expert_count > 1 and self.experts_active > 0 and self.expert_weight_mib > 0.0
    @property
    def has_iswa(self) -> bool:
        return self.sliding_window > 0 and 0 < self.n_swa_layers < self.n_kv_layers
    @property
    def effective_loop_multiplier(self) -> float:
        return 1.0 + (max(1, int(self.loop_count)) - 1) * max(0.0, min(1.0, float(self.looped_layer_fraction)))
    def _kv_bytes(self, kv_dtype: str, toks: int, slots: int, include_global: bool, include_swa: bool) -> float:
        if toks <= 0 or self.n_kv_layers <= 0:
            return 0.0
        bpe = KV_BYTES_PER_ELEM.get(kv_dtype, KV_BYTES_PER_ELEM["q8_0"])
        n_swa = max(0, min(self.n_kv_layers, self.n_swa_layers))
        n_glob = max(0, self.n_kv_layers - n_swa)
        swa_elems = self.kv_elems_swa_per_layer_per_token if self.kv_elems_swa_per_layer_per_token > 0 else self.kv_elems_per_layer_per_token
        swa_tok = min(toks, self.sliding_window) if self.sliding_window > 0 else toks
        tot_elems = (n_swa * swa_tok * swa_elems if include_swa else 0.0) + (n_glob * toks * self.kv_elems_per_layer_per_token if include_global else 0.0)
        return float(tot_elems * bpe * self.effective_loop_multiplier * max(1, slots))
    def estimate_kv_mib(self, kv_dtype: str, *, include_global: bool = True, include_swa: bool = True) -> float:
        return round(self._kv_bytes(kv_dtype, self.ctx_size, self.parallel_slots, include_global, include_swa) / (1024.0 * 1024.0), 2)
    def estimate_active_kv_bytes(self, kv_dtype: str, eval_tokens: int | None = None, *, include_global: bool = True, include_swa: bool = True) -> float:
        return self._kv_bytes(kv_dtype, self.eval_ctx_tokens if eval_tokens is None else eval_tokens, 1, include_global, include_swa)
    @classmethod
    def from_gguf_file(cls, path: str | Path, **kwargs: Any) -> "WorkloadSpec":
        rep = report_to_dict(inspect_gguf(path))
        a = rep.get("arch_summary", {})
        arch = str(a.get("architecture") or "unknown")
        tot_mib = float(rep.get("total_tensor_bytes") or 0.0) / (1024.0 * 1024.0)
        n_exp, k_act, n_l = int(a.get("expert_count") or 0), int(a.get("expert_used_count") or 0), int(a.get("block_count") or 32)
        h_kv, dkq, swa = int(a.get("head_count_kv") or 4), int(a.get("key_length") or 128), int(a.get("sliding_window") or 0)
        dbd = rep.get("dtype_breakdown") or {}
        emb = min(tot_mib * 0.08, 450.0) if tot_mib > 200.0 else tot_mib * 0.05
        exp = max(0.0, (tot_mib - emb) * 0.86) if (n_exp > 1 and k_act > 0) else 0.0
        is_q35 = "qwen35" in arch.lower()
        return cls(str(rep.get("model_name") or "unknown-gguf"), arch, round(tot_mib, 4), round(max(0.0, tot_mib - emb - exp), 4), round(exp, 4), round(emb, 4), max(dbd.items(), key=lambda kv: kv[1])[0] if dbd else "Q4_K", None, n_exp, k_act, n_l, max(1, n_l - int(round(n_l * 0.75))) if is_q35 else n_l, int(round(n_l * (5.0 / 6.0))) if (swa > 0 and n_l >= 6) else 0, int(round(n_l * 0.75)) if is_q35 else 0, swa, max(128, 2 * h_kv * dkq), int(a.get("embedding_length") or 2048), **kwargs)


REFERENCE_WORKLOADS: dict[str, WorkloadSpec] = {
    "lfm3-1.7b-q8": WorkloadSpec("LFM3-1.7B-Q8_0", "lfm2", 1761.0, 1761.0, weight_dtype="Q8_0", n_layers=24, n_kv_layers=6, n_recurrent_layers=18, kv_elems_per_layer_per_token=1024, ctx_size=163840, draft_kind="draft-dspark", draft_weight_mib=180.0, draft_kv_mib=24.0, draft_n_max=5),
    "gemma4-e2b-q4": WorkloadSpec("Gemma-4-E2B-it-UD-Q4_K_XL", "gemma4", 2498.6, 1850.0, token_embd_mib=648.6, weight_dtype="Q4_K", n_layers=35, n_kv_layers=20, n_swa_layers=16, sliding_window=1024, kv_elems_per_layer_per_token=1024, d_model=1536, ctx_size=131072, draft_kind="draft-mtp", draft_weight_mib=56.49, draft_n_max=3),
    "qwen36-35b-a3b": WorkloadSpec("Qwen3.6-35B-A3B-UD-Q4_K_S", "qwen35moe", 19927.0, 1700.0, 17877.0, 350.0, "Q4_K", expert_count=256, experts_active=8, n_layers=40, n_kv_layers=10, n_recurrent_layers=30, kv_elems_per_layer_per_token=1024, ctx_size=24576, eval_ctx_tokens=1024, draft_kind="draft-dflash2", draft_weight_mib=310.0, draft_kv_mib=28.69, draft_n_max=3),
    "gemma4-26b-a4b": WorkloadSpec("Gemma-4-26B-A4B-it-UD-Q4_K_XL", "gemma4moe", 13588.5, 1900.0, 11288.5, 400.0, "Q4_K", expert_count=128, experts_active=8, n_layers=30, n_kv_layers=30, n_swa_layers=25, sliding_window=1024, kv_elems_per_layer_per_token=1024, d_model=2816, ctx_size=32768, eval_ctx_tokens=1024, draft_kind="draft-mtp", draft_weight_mib=110.0, draft_n_max=2),
    "lfm25-24b-a2b": WorkloadSpec("LFM2.5-24B-A2B-QAD-Q4_0", "lfm2moe", 12953.6, 1100.0, 11553.6, 300.0, "Q4_0", expert_count=64, experts_active=4, n_layers=40, n_kv_layers=10, n_recurrent_layers=30, kv_elems_per_layer_per_token=1024, ctx_size=49152, eval_ctx_tokens=1024, draft_kind="draft-dspark", draft_weight_mib=210.0, draft_kv_mib=24.0, draft_n_max=3),
    "inkling2-mini-256k": WorkloadSpec("Inkling-2-Mini-UD-Q4_K_M", "inkling2", 15841.3, 1800.0, 13691.3, 350.0, "Q4_K", expert_count=128, experts_active=8, n_layers=24, n_kv_layers=24, n_swa_layers=20, sliding_window=1024, kv_elems_per_layer_per_token=1024, ctx_size=262144, eval_ctx_tokens=2048, loop_count=3, looped_layer_fraction=0.50),
    "moe-80b-a6b-q4": WorkloadSpec("Sparse-MoE-80B-A6B-Q4_K", "qwen3moe", 46000.0, 3200.0, 42000.0, 800.0, "Q4_K", expert_count=128, experts_active=8, n_layers=48, n_kv_layers=48, kv_elems_per_layer_per_token=1024, d_model=4096, ctx_size=32768, eval_ctx_tokens=1024, draft_kind="draft-dflash2", draft_weight_mib=420.0, draft_kv_mib=36.0),
    "dense-70b-f16": WorkloadSpec("Dense-70B-F16", "llama", 136000.0, 135000.0, token_embd_mib=1000.0, weight_dtype="F16", n_layers=80, n_kv_layers=80, kv_elems_per_layer_per_token=2048, d_model=8192, ctx_size=8192),
}


@dataclass
class RegimeClassification:
    regime: ExecutionRegime; hardware_domain: HardwareDomain; kv_dtype: str; kv_location: str
    bottleneck_wall: str; shannon_regime: str; fits_primary_tier: bool; fits_host_ram: bool; reason: str

@dataclass
class RooflineSolution:
    batch_size: int; total_active_bytes: float; tier0_active_bytes: float; tier1_active_bytes: float
    tier2_active_bytes: float; pcie_xfer_bytes: float; active_flops: float
    gpu_compute_time_ms: float; cpu_compute_time_ms: float; bottleneck_wall: str
    effective_bus_bw_gbs: float; mem_time_ms: float; xfer_time_ms: float; compute_time_ms: float
    serial_step_ms: float; overlap_step_ms: float; r_min_eff: float
    realistic_b1_tok_s: float; overlap_ceiling_tok_s: float; byte_conservation_error: float

@dataclass
class SpeculativeAnalysis:
    weight_dtype: str; byte_entropy_bits: float; entropy_coding_viable: bool; draft_kind: str
    calibrated: bool; observed_alpha: float; optimal_k: int
    expected_accepted_tokens: float; predicted_spec_speedup: float; beats_plain_decode: bool

@dataclass
class FrameworkPlan:
    schema_version: str; hw_hash: str; profile_id: str; hardware_domain: str; model_name: str; architecture: str
    regime: str; kv_dtype: str; kv_location: str; ctx_size: int; parallel_slots: int
    tier0_weight_mib: float; tier1_weight_mib: float; tier2_weight_mib: float
    moe_cache_mib: float; moe_cache_hit_rate_est: float; moe_hit_rate_calibrated: bool
    replay_ssm_enabled: bool; replay_ssm_savings_mib: float; runtime_overhead_mib: float
    peak_tier0_mib: float; tier0_usable_cap_mib: float; peak_host_ram_mib: float; host_usable_cap_mib: float
    roofline: RooflineSolution; speculation: SpeculativeAnalysis; predicted_best_tok_s: float
    safety_proof: dict[str, Any]; cli_flags: list[str]; notes: list[str] = field(default_factory=list)


def resolve_vn_profile(profile_id: str) -> VonNeumannProfile:
    if profile_id in VN_PROFILES:
        return VN_PROFILES[profile_id]
    if profile_id in BUILTIN_PROFILES:
        return VonNeumannProfile.from_hardware_profile(BUILTIN_PROFILES[profile_id])
    raise ValueError(f"Unknown hardware profile {profile_id!r}")


def classify_regime(profile: VonNeumannProfile, workload: WorkloadSpec, *, kv_dtype: str | None = None, extra_vram_headroom_mib: float = 0.0) -> RegimeClassification:
    host, prim = profile.host_tier(), profile.primary_tier()
    t0_cap, host_cap = (max(0.0, prim.usable_mib - max(0.0, extra_vram_headroom_mib)) if prim else 0.0), host.usable_mib
    shannon = "ENTROPY_CODING_VIABLE" if float(workload.byte_entropy_bits or 7.79) / 8.0 < 0.85 else "SHANNON_NOISE_FLOOR"
    f16_kv, q8_kv = workload.estimate_kv_mib("f16"), workload.estimate_kv_mib("q8_0")
    draft_mib, gpu_w = workload.draft_weight_mib + workload.draft_kv_mib, workload.shared_weight_mib + workload.expert_weight_mib
    fits_host = (workload.total_weight_mib + q8_kv + profile.runtime_overhead_mib) <= host_cap
    wall = "COMPUTE_BOUND" if (2.0 * max(1, workload.parallel_slots)) >= (profile.primary_compute_unit().quant_tops * 1000.0) / max(1.0, prim.measured_bw_gbs if prim else host.measured_bw_gbs) else "MEMORY_BOUND"
    if profile.domain == HardwareDomain.CPU_ONLY or prim is None:
        if not fits_host:
            return RegimeClassification(ExecutionRegime.NVME_STREAMING_REQUIRED, profile.domain, "q8_0", "ddr4", wall, shannon, False, False, "Exceeds host RAM.")
        ksel = kv_dtype or ("f16" if (workload.total_weight_mib + f16_kv + profile.runtime_overhead_mib) <= host_cap else "q8_0")
        return RegimeClassification(ExecutionRegime.CPU_ONLY_RESIDENT, profile.domain, ksel, "ddr4", wall, shannon, True, True, "CPU-only DRAM residency.")
    if (gpu_w + q8_kv + draft_mib + profile.runtime_overhead_mib) <= t0_cap:
        ksel = kv_dtype or ("f16" if (gpu_w + f16_kv + draft_mib + profile.runtime_overhead_mib) <= t0_cap else "q8_0")
        is_u = profile.is_unified_memory()
        return RegimeClassification(ExecutionRegime.FULL_UMA_RESIDENT if is_u else ExecutionRegime.FULL_GPU_RESIDENT, profile.domain, ksel, "uma" if is_u else "gpu", wall, shannon, True, True, "Full residency inside primary tier.")
    if not fits_host:
        return RegimeClassification(ExecutionRegime.NVME_STREAMING_REQUIRED, profile.domain, kv_dtype or "q8_0", "ddr4", wall, shannon, False, False, "Exceeds host RAM.")
    ksel = kv_dtype or "q8_0"
    base_n = workload.shared_weight_mib + draft_mib + profile.runtime_overhead_mib
    kloc = ("uma" if profile.is_unified_memory() else "gpu") if (base_n + workload.estimate_kv_mib(ksel)) <= t0_cap else ("iswa_hybrid" if (workload.has_iswa and (base_n + workload.estimate_kv_mib(ksel, include_global=False, include_swa=True)) <= t0_cap) else "ddr4")
    return RegimeClassification(ExecutionRegime.HYBRID_MOE_CACHE if workload.is_sparse_moe else ExecutionRegime.HYBRID_LAYER_SPLIT, profile.domain, ksel, kloc, wall, shannon, False, True, f"Hybrid placement ({kloc} KV).")


def solve_roofline(
    profile: VonNeumannProfile, workload: WorkloadSpec, *, regime: ExecutionRegime | None = None,
    kv_dtype: str = "q8_0", kv_location: str = "gpu", batch_size: int = 1, tier0_dense_fraction: float = 1.0,
    moe_cache_hit_rate: float = 0.0, tier2_stream_fraction: float = 0.0, efficiency: float = DEFAULT_BUS_EFFICIENCY,
    async_dma_hide_frac: float = 0.90,
) -> RooflineSolution:
    eff_b = max(1, int(batch_size))
    reg = regime or classify_regime(profile, workload, kv_dtype=kv_dtype).regime
    prim, host, nvme, smod = profile.primary_tier(), profile.host_tier(), profile.storage_tier(), SiliconModel.from_vn_profile(profile)
    loop_m = workload.effective_loop_multiplier
    shared_b = workload.shared_weight_mib * 1024.0 * 1024.0 * loop_m
    if workload.is_sparse_moe:
        u_eff = expected_unique_experts_cc(workload.expert_count, workload.experts_active, eff_b, workload.routing_correlation_gamma)
        per_exp = (workload.expert_weight_mib * 1024.0 * 1024.0) / float(workload.expert_count)
        exp_mem_b, exp_comp_b = u_eff * per_exp * loop_m, float(workload.experts_active) * per_exp * loop_m
    else:
        exp_mem_b = exp_comp_b = 0.0
    kv_act = workload.estimate_active_kv_bytes(kv_dtype)
    total_act = shared_b + exp_mem_b + kv_act
    t0_b = t1_b = t2_b = pcie_b = 0.0
    n_xfers = 0
    if reg in (ExecutionRegime.FULL_GPU_RESIDENT, ExecutionRegime.FULL_UMA_RESIDENT):
        t0_b, f0_comp = total_act, 1.0
    elif reg == ExecutionRegime.CPU_ONLY_RESIDENT:
        t1_b, f0_comp = total_act, 0.0
    elif reg in (ExecutionRegime.HYBRID_MOE_CACHE, ExecutionRegime.HYBRID_LAYER_SPLIT):
        f0, h = max(0.0, min(1.0, tier0_dense_fraction)), (max(0.0, min(1.0, moe_cache_hit_rate)) if reg == ExecutionRegime.HYBRID_MOE_CACHE else 0.0)
        t0_b, t1_b = f0 * shared_b + h * exp_mem_b, (1.0 - f0) * shared_b + (1.0 - h) * exp_mem_b
        swa_b = min(kv_act, workload.estimate_active_kv_bytes(kv_dtype, include_global=False, include_swa=True)) if kv_location == "iswa_hybrid" else (kv_act if kv_location in ("gpu", "uma") else 0.0)
        t0_b, t1_b = t0_b + swa_b, t1_b + (kv_act - swa_b)
        if prim is not None and not profile.is_zero_copy_edge(prim.tier_id, host.tier_id):
            n_xfers = int(round((workload.n_layers if reg == ExecutionRegime.HYBRID_MOE_CACHE else 1) * loop_m * 2))
            pcie_b = float(n_xfers) * eff_b * workload.d_model * 4.0
        f0_comp = (f0 * shared_b + h * exp_comp_b) / max(1.0, shared_b + exp_comp_b)
    else:
        f2 = max(0.05, min(1.0, tier2_stream_fraction or 0.5))
        t2_b, t1_b, pcie_b, f0_comp = f2 * (shared_b + exp_mem_b), (1.0 - f2) * (shared_b + exp_mem_b) + kv_act, f2 * (shared_b + exp_mem_b), 0.0

    active_flops = 2.0 * ((shared_b + exp_comp_b) / DTYPE_BYTES_PER_PARAM.get(workload.weight_dtype.upper(), 0.5625)) * eff_b
    cu_p, cu_h = profile.primary_compute_unit(), profile.host_compute_unit() or profile.primary_compute_unit()
    gpu_cs = (active_flops * f0_comp) / (max(0.05, cu_p.quant_tops) * 1e12) if prim else 0.0
    cpu_cs = (active_flops * (1.0 - f0_comp)) / (max(0.05, cu_h.quant_tops) * 1e12)
    comp_s = max(gpu_cs, cpu_cs)

    t2_us = (t2_b / 1e9) / max(0.1, nvme.measured_bw_gbs if nvme else 3.0) * 1e6
    hyb = predict_hybrid_step(smod, gpu_bytes=t0_b, cpu_bytes=t1_b, pcie_act_bytes=pcie_b if t2_b <= 0.0 else 0.0, n_pcie_xfers=n_xfers if t2_b <= 0.0 else 0, overlap_gpu_cpu=True, defer_dma_after_cpu=True)
    xfer_us = hyb["t_pcie_act_us"] if t2_b <= 0.0 else t2_us
    mem_s, serial_s, overlap_s = (hyb["t_gpu_us"] + hyb["t_cpu_solo_us"] + t2_us) / 1e6, max((hyb["serial_us"] + t2_us) / 1e6, gpu_cs + cpu_cs), max((hyb["overlapped_us"] + t2_us) / 1e6, comp_s)
    r_min = compute_r_min(expert_mib=max(0.25, workload.expert_weight_mib / max(1, workload.expert_count * max(1, workload.n_layers))), bw_cpu_gbps=smod.bw_cpu_gbps, bw_gpu_gbps=smod.bw_gpu_gbps, alpha_us=smod.alpha_us, beta_h2d_gbps=smod.beta_h2d_gbps, k_cpu_dma=smod.k_cpu_dma, k_dma_cpu=smod.k_dma_cpu, async_hide_frac=async_dma_hide_frac).r_min_eff if (workload.is_sparse_moe and prim and not profile.is_unified_memory()) else 0.0
    eff = max(0.1, min(1.0, efficiency))
    return RooflineSolution(eff_b, round(total_act, 1), round(t0_b, 1), round(t1_b, 1), round(t2_b, 1), round(pcie_b, 1), round(active_flops, 1), round(gpu_cs * 1e3, 3), round(cpu_cs * 1e3, 3), "COMPUTE_BOUND" if comp_s > (mem_s + xfer_us / 1e6) else "MEMORY_BOUND", round((total_act / 1e9) / max(1e-12, mem_s), 2) if total_act > 0 else 0.0, round(mem_s * 1e3, 3), round(xfer_us / 1e3, 3), round(comp_s * 1e3, 3), round(serial_s * 1e3, 3), round(overlap_s * 1e3, 3), round(r_min, 3), round((eff_b / max(1e-12, serial_s)) * eff, 2), round((eff_b / max(1e-12, overlap_s)) * eff, 2), round(abs((t0_b + t1_b + t2_b) - total_act), 6))


def estimate_shannon_and_speculation(
    profile: VonNeumannProfile, workload: WorkloadSpec, *, regime: ExecutionRegime, kv_dtype: str = "q8_0",
    kv_location: str = "gpu", tier0_dense_fraction: float = 1.0, moe_cache_hit_rate: float = 0.0,
    alpha_override: float | None = None, estimator: EwmaAcceptanceEstimator | None = None, overlap_frac: float = 0.0,
) -> SpeculativeAnalysis:
    h8 = float(workload.byte_entropy_bits or 7.79)
    if workload.draft_kind == "none":
        return SpeculativeAnalysis(workload.weight_dtype, round(h8, 3), (h8 / 8.0) < 0.85, "none", False, 0.0, 0, 1.0, 1.0, False)
    r1 = solve_roofline(profile, workload, regime=regime, kv_dtype=kv_dtype, kv_location=kv_location, tier0_dense_fraction=tier0_dense_fraction, moe_cache_hit_rate=moe_cache_hit_rate)
    draft_bw = profile.primary_tier().measured_bw_gbs if profile.primary_tier() else profile.host_tier().measured_bw_gbs  # type: ignore[union-attr]
    t_draft = (1.0 if workload.draft_kind == "draft-mtp" else 0.75) * (((workload.draft_weight_mib + workload.draft_kv_mib) * 1024.0 * 1024.0) / 1e9) / max(1.0, draft_bw) * 1e3
    v_fn = make_moe_verify_cost_fn(t_verify_base_ms=max(0.1, r1.serial_step_ms), expert_count=workload.expert_count, experts_active=workload.experts_active, expert_time_share=(r1.tier1_active_bytes / max(1.0, r1.total_active_bytes)) if workload.is_sparse_moe else 0.0, gamma=workload.routing_correlation_gamma)
    sol = solve_optimal_k(t_verify_base_ms=max(0.1, r1.serial_step_ms), t_draft_step_ms=t_draft, k_max=max(1, workload.draft_n_max), alpha=alpha_override, estimator=estimator, t_verify_fn=v_fn, overlap_frac=overlap_frac)
    return SpeculativeAnalysis(workload.weight_dtype, round(h8, 3), (h8 / 8.0) < 0.85, workload.draft_kind, sol.calibrated, sol.alpha_effective, sol.optimal_k, sol.expected_accepted_tokens, sol.expected_speedup, sol.beats_plain_decode)


def optimize_placement(
    profile: VonNeumannProfile, workload: WorkloadSpec, *, ctx_size: int | None = None, parallel_slots: int | None = None,
    extra_vram_headroom_mib: float = 0.0, kv_dtype_override: str | None = None, mrc_curve: EmpiricalMRC | None = None,
    observed_alpha: float | None = None, alpha_estimator: EwmaAcceptanceEstimator | None = None,
) -> FrameworkPlan:
    eff_wl = WorkloadSpec(**{**asdict(workload), "ctx_size": workload.ctx_size if ctx_size is None else int(ctx_size), "parallel_slots": max(1, workload.parallel_slots if parallel_slots is None else int(parallel_slots))})
    cls_res = classify_regime(profile, eff_wl, kv_dtype=kv_dtype_override, extra_vram_headroom_mib=extra_vram_headroom_mib)
    reg, kv_dtype, kv_loc = cls_res.regime, cls_res.kv_dtype, cls_res.kv_location
    prim, host = profile.primary_tier(), profile.host_tier()
    t0_cap, host_cap = (max(0.0, prim.usable_mib - max(0.0, extra_vram_headroom_mib)) if prim else 0.0), host.usable_mib
    replay_ssm = eff_wl.n_recurrent_layers > 0
    replay_sav = round(min(180.0, eff_wl.n_recurrent_layers * 5.2), 1) if replay_ssm else 0.0
    overhead = round(max(128.0, profile.runtime_overhead_mib - replay_sav * 0.5), 1) if (replay_ssm and prim) else (profile.runtime_overhead_mib if prim else 0.0)
    tot_kv = eff_wl.estimate_kv_mib(kv_dtype)
    t0_kv = tot_kv if kv_loc in ("gpu", "uma") else (eff_wl.estimate_kv_mib(kv_dtype, include_global=False, include_swa=True) if kv_loc == "iswa_hybrid" else 0.0)
    t1_kv, draft_t0 = max(0.0, round(tot_kv - t0_kv, 2)), ((eff_wl.draft_weight_mib + eff_wl.draft_kv_mib) if (prim and t0_cap > 0.0) else 0.0)
    t0_w = t1_w = t2_w = moe_cache = moe_hit = t2_f = 0.0
    hit_cal, t0_f, notes = False, 1.0, []

    if reg in (ExecutionRegime.FULL_GPU_RESIDENT, ExecutionRegime.FULL_UMA_RESIDENT):
        t0_w, t1_w, moe_hit, hit_cal = eff_wl.shared_weight_mib + eff_wl.expert_weight_mib, eff_wl.token_embd_mib, (1.0 if eff_wl.is_sparse_moe else 0.0), True
    elif reg == ExecutionRegime.CPU_ONLY_RESIDENT:
        t1_w, draft_t0, overhead = eff_wl.total_weight_mib, 0.0, 0.0
    elif reg in (ExecutionRegime.HYBRID_MOE_CACHE, ExecutionRegime.HYBRID_LAYER_SPLIT):
        t0_w = min(eff_wl.shared_weight_mib, max(0.0, t0_cap - t0_kv - draft_t0 - overhead))
        t1_w, t0_f = eff_wl.total_weight_mib - t0_w, (t0_w / max(1e-6, eff_wl.shared_weight_mib) if eff_wl.shared_weight_mib > 0 else 1.0)
        if reg == ExecutionRegime.HYBRID_MOE_CACHE:
            moe_cache = round(min(eff_wl.expert_weight_mib, max(0.0, t0_cap - (t0_w + t0_kv + draft_t0 + overhead)) * 0.92), 1)
            moe_hit, hit_cal = estimate_hit_rate(moe_cache, eff_wl.expert_weight_mib, mrc=mrc_curve)
    else:
        ram_w = max(0.0, host_cap - t1_kv - profile.runtime_overhead_mib)
        t1_w, t2_w, draft_t0, overhead = min(eff_wl.total_weight_mib, ram_w), max(0.0, eff_wl.total_weight_mib - min(eff_wl.total_weight_mib, ram_w)), 0.0, 0.0
        t2_f = t2_w / max(1e-6, eff_wl.total_weight_mib)

    peak_t0 = round(t0_w + t0_kv + draft_t0 + moe_cache + overhead, 1) if prim else 0.0
    peak_host = round(t0_w + t1_w + tot_kv + draft_t0 + profile.runtime_overhead_mib, 1) if profile.is_unified_memory() else (round(t1_w + t1_kv + profile.runtime_overhead_mib, 1) if prim is None else round(t1_w + t1_kv + 384.0, 1))
    roof = solve_roofline(profile, eff_wl, regime=reg, kv_dtype=kv_dtype, kv_location=kv_loc, tier0_dense_fraction=t0_f, moe_cache_hit_rate=moe_hit, tier2_stream_fraction=t2_f)
    spec = estimate_shannon_and_speculation(profile, eff_wl, regime=reg, kv_dtype=kv_dtype, kv_location=kv_loc, tier0_dense_fraction=t0_f, moe_cache_hit_rate=moe_hit, alpha_override=observed_alpha, estimator=alpha_estimator)
    best_tps = round(roof.realistic_b1_tok_s * (spec.predicted_spec_speedup if spec.beats_plain_decode else 1.0), 2)
    if not spec.calibrated and eff_wl.draft_kind != "none":
        notes.append("Speculative acceptance uncalibrated: run live EWMA micro-probe (--alpha).")

    flags = ["-fit", "off", "-c", str(eff_wl.ctx_size), "-fa", "on", "-ctk", kv_dtype, "-ctv", kv_dtype]
    if profile.backend_quirks.get("require_no_mmap"):
        flags.extend(["--load-mode", "none"])
    if reg in (ExecutionRegime.FULL_GPU_RESIDENT, ExecutionRegime.FULL_UMA_RESIDENT):
        flags.extend(["-ngl", "99"])
    elif reg == ExecutionRegime.HYBRID_MOE_CACHE:
        flags.extend(["-ngl", "99", "-ot", r"\.ffn_.*_exps=CPU"] + (["--moe-cache-mib", str(int(moe_cache))] if moe_cache >= 128.0 else []))
    elif reg == ExecutionRegime.HYBRID_LAYER_SPLIT:
        flags.extend(["-ngl", str(max(1, int(round(eff_wl.n_layers * t0_f))))])
    else:
        flags.extend(["-ngl", "0", "-t", str(profile.cpu_cores)])
    flags.extend(["--no-kv-offload"] if kv_loc == "ddr4" else (["--no-kv-offload-base"] if kv_loc == "iswa_hybrid" else []))
    if eff_wl.parallel_slots > 1:
        flags.extend(["-np", str(eff_wl.parallel_slots), "--kv-unified", "--cont-batching"])
    if eff_wl.draft_kind != "none" and spec.optimal_k > 0 and reg != ExecutionRegime.NVME_STREAMING_REQUIRED:
        flags.extend(["--spec-type", eff_wl.draft_kind, "--spec-draft-n-max", str(spec.optimal_k)])

    safety = {"fits_tier0_cap": (peak_t0 <= t0_cap + 1.0) if prim else True, "fits_host_ram": peak_host <= host_cap + 1.0 and t2_w <= 1e-3, "vm_swap_target_kb": 0, "lossless_kv_floor": kv_dtype in ("f16", "q8_0"), "weight_conservation_ok": abs((t0_w + t1_w + t2_w) - eff_wl.total_weight_mib) < 1e-2, "active_byte_conservation_ok": roof.byte_conservation_error < 1.0}
    return FrameworkPlan(SCHEMA_VERSION, profile.hardware_hash(), profile.profile_id, profile.domain.value, eff_wl.model_name, eff_wl.architecture, reg.value, kv_dtype, kv_loc, eff_wl.ctx_size, eff_wl.parallel_slots, round(t0_w, 2), round(t1_w, 2), round(t2_w, 2), moe_cache, moe_hit, hit_cal, replay_ssm, replay_sav, overhead, peak_t0, round(t0_cap, 1), peak_host, round(host_cap, 1), roof, spec, best_tps, safety, flags, notes)


def framework_plan_to_dict(plan: FrameworkPlan) -> dict[str, Any]:
    return asdict(plan)

def framework_plan_to_ascii(plan: FrameworkPlan, max_width: int = 74) -> str:
    w = max(56, min(74, int(max_width)))
    inner, bar = w - 4, "+" + "-" * (w - 2) + "+"
    def _row(s: str) -> str:
        c = s.replace("\t", " ").replace("\u2014", "-").replace("\u2013", "-")
        return f"| {(c[: inner - 3] + '...') if len(c) > inner else c:<{inner}} |"
    r, sp = plan.roofline, plan.speculation
    ok = "PASS" if (plan.safety_proof["fits_tier0_cap"] and plan.safety_proof["fits_host_ram"]) else "FAIL"
    sp_s = f"{sp.draft_kind} K*={sp.optimal_k} ({sp.predicted_spec_speedup:.2f}x, a={sp.observed_alpha:.2f})" if sp.calibrated else (f"{sp.draft_kind} (probe req)" if sp.draft_kind != "none" else "none")
    return "\n".join([bar, _row(f"ROOFLAB VN CORE PLAN [{plan.profile_id}] hw={plan.hw_hash}"), bar, _row(f"Model  : {plan.model_name} ({plan.architecture}) -> {plan.regime}"), _row(f"Weights: T0={plan.tier0_weight_mib:.0f} T1={plan.tier1_weight_mib:.0f} T2={plan.tier2_weight_mib:.0f} MiB | KV={plan.kv_dtype}@{plan.kv_location}"), _row(f"Tier-0 : {plan.peak_tier0_mib:.0f}/{plan.tier0_usable_cap_mib:.0f} MiB (Cache={plan.moe_cache_mib:.0f}, R_min={r.r_min_eff:.2f}) | {ok}"), _row(f"Decode : Serial={r.realistic_b1_tok_s:.2f} t/s | OvlCeil={r.overlap_ceiling_tok_s:.2f} t/s | {r.bottleneck_wall}"), _row(f"Spec   : {sp_s} | Best={plan.predicted_best_tok_s:.2f} t/s"), bar]) + "\n"
