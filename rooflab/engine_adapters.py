"""Multi-Engine Adapter Layer for rooflab (Pure Python stdlib >= 3.10).

Provides a unified, honest EngineAdapter Protocol and registry across 8 engines:
  1. llamacpp    - Stock llama.cpp (llama-server / llama-bench / test-backend-ops),
                   auto-detecting vulkan/hip/cuda/metal/cpu and rejecting ORION_*
                   fork-only knobs unless orion_fork=True.
  2. vllm        - vLLM (`vllm serve`, PagedAttention, Marlin, FP8 KV, speculative).
  3. sglang      - SGLang (`python3 -m sglang.launch_server`, RadixAttention).
  4. ollama      - Ollama (`Modelfile` + OLLAMA_FLASH_ATTENTION / OLLAMA_KV_CACHE_TYPE).
  5. mlx         - Apple Silicon MLX-LM (`mlx_lm.server`, Metal UMA, wired-memory aware).
  6. openai-http - Universal OpenAI-compatible HTTP adapter (TabbyAPI/ExLlamaV3,
                   OpenVINO, TensorRT-LLM, etc.) emitting launch template +
                   `rooflab bench-api` verification command.
  7. decodrs     - Rust + handwritten sm_86 PTX inference engine (`decodrs-server`,
                   Apache-2.0 lingster/decodrs) with OpenAI HTTP server and DFlash.
  8. llamampere  - Ampere-tuned llama.cpp fork (`llamAmpere`, MIT JakeATX/llamAmpere)
                   with lossless GPU logit filter & DFlash VRAM fix (rejects lossy
                   SJ-KVaRN / Turbo3 / LSA knobs unless explicitly opted in).
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

__all__ = [
    "DecodrsAdapter",
    "ENGINE_ADAPTER_ALIASES",
    "ENGINE_NAMES",
    "EngineAdapter",
    "EngineCapabilities",
    "EngineInfo",
    "LlamAmpereAdapter",
    "LlamaCppAdapter",
    "MlxAdapter",
    "OllamaAdapter",
    "OpenAIHttpAdapter",
    "SglangAdapter",
    "VllmAdapter",
    "detect_available_engines",
    "get_engine_adapter",
    "list_engine_adapters",
    "recommend_engine_for_model",
]

ENGINE_NAMES: tuple[str, ...] = (
    "llamacpp",
    "vllm",
    "sglang",
    "ollama",
    "mlx",
    "openai-http",
    "decodrs",
    "llamampere",
)

ENGINE_ADAPTER_ALIASES: dict[str, tuple[str, bool]] = {
    "llamacpp": ("llamacpp", False),
    "llama.cpp": ("llamacpp", False),
    "llama-cpp": ("llamacpp", False),
    "llama_cpp": ("llamacpp", False),
    "llama-server": ("llamacpp", False),
    "llamacpp-orion": ("llamacpp", True),
    "llamacpp_orion": ("llamacpp", True),
    "orion-llamacpp": ("llamacpp", True),
    "vllm": ("vllm", False),
    "sglang": ("sglang", False),
    "ollama": ("ollama", False),
    "mlx": ("mlx", False),
    "mlx-lm": ("mlx", False),
    "mlx_lm": ("mlx", False),
    "openai-http": ("openai-http", False),
    "openai_http": ("openai-http", False),
    "openai": ("openai-http", False),
    "http": ("openai-http", False),
    "tabbyapi": ("openai-http", False),
    "exllamav3": ("openai-http", False),
    "openvino": ("openai-http", False),
    "tensorrt-llm": ("openai-http", False),
    "trt-llm": ("openai-http", False),
    "decodrs": ("decodrs", False),
    "decodrs-server": ("decodrs", False),
    "decodrs_server": ("decodrs", False),
    "llamampere": ("llamampere", False),
    "llama-ampere": ("llamampere", False),
    "llama_ampere": ("llamampere", False),
    "llamampere-server": ("llamampere", False),
}

_ORION_FORK_ONLY_KNOBS: frozenset[str] = frozenset(
    {
        "moe_cache_mib",
        "orion_w4_admit_margin",
        "orion_w4_ghost_margin",
        "orion_w4_reset_mult",
        "orion_disable_moe_intra_overlap",
        "orion_disable_w4_moe_admission_guard",
        "orion_cuda_profile",
        "orion_moe_deterministic_commit",
        "orion_preferred_backend",
    }
)


@dataclass(frozen=True)
class EngineCapabilities:
    """Declared feature support and capability flags for an inference engine."""

    engine: str
    formats: tuple[str, ...] = ()
    backends: tuple[str, ...] = ()
    supports_paged_attention: bool = False
    supports_radix_attention: bool = False
    supports_flash_attn: bool = False
    supports_kv_quant: bool = False
    supported_kv_dtypes: tuple[str, ...] = ()
    supports_speculative: bool = False
    supports_moe_offload: bool = False
    supports_moe_cache: bool = False
    supports_orion_env: bool = False
    supports_tensor_parallel: bool = False
    supports_no_mmap: bool = False
    supports_marlin: bool = False
    supports_wired_memory_limit: bool = False
    supports_openai_http: bool = True
    supports_kernel_probe: bool = False
    features: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EngineInfo:
    """Runtime detection metadata for a single inference engine adapter."""

    name: str
    display_name: str
    available: bool
    binary_path: str | None = None
    version: str | None = None
    backends: tuple[str, ...] = ()
    orion_fork: bool = False
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@runtime_checkable
class EngineAdapter(Protocol):
    """Contract implemented by every inference engine adapter."""

    name: str
    display_name: str

    def detect(
        self,
        *,
        which_fn: Callable[[str], str | None] | None = None,
        cmd_runner: Callable[..., Any] | None = None,
        env: Mapping[str, str] | None = None,
        system_name: str | None = None,
        orion_fork: bool | None = None,
    ) -> EngineInfo: ...

    def capabilities(
        self,
        info: EngineInfo | None = None,
        *,
        orion_fork: bool | None = None,
    ) -> EngineCapabilities: ...

    def validate_knobs(
        self,
        plan_knobs: Mapping[str, Any],
        *,
        orion_fork: bool | None = None,
        info: EngineInfo | None = None,
    ) -> tuple[dict[str, Any], dict[str, str]]: ...

    def render_launch_cmd(
        self,
        model: str | Path | Mapping[str, Any] | Any,
        plan: Mapping[str, Any] | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
        orion_fork: bool | None = None,
    ) -> str: ...

    def render_config_snippet(
        self,
        model: str | Path | Mapping[str, Any] | Any,
        plan: Mapping[str, Any] | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
        orion_fork: bool | None = None,
    ) -> str: ...


def _run_cmd_capture(
    cmd: Sequence[str],
    *,
    cmd_runner: Callable[..., Any] | None = None,
    timeout: float = 4.0,
) -> tuple[int, str, str]:
    runner = cmd_runner or subprocess.run
    try:
        try:
            res = runner(
                list(cmd),
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except TypeError:
            res = runner(list(cmd))
    except Exception:
        return 1, "", ""
    if isinstance(res, tuple):
        rc = int(res[0]) if len(res) >= 1 else 1
        out = str(res[1]) if len(res) >= 2 and res[1] is not None else ""
        err = str(res[2]) if len(res) >= 3 and res[2] is not None else ""
        return rc, out, err
    if isinstance(res, str):
        return 0, res, ""
    rc = int(getattr(res, "returncode", 1))
    out = str(getattr(res, "stdout", "") or "")
    err = str(getattr(res, "stderr", "") or "")
    return rc, out, err


def _extract_model_meta(model: str | Path | Mapping[str, Any] | Any) -> dict[str, Any]:
    """Normalize string path, hf:// URI, FitModelSpec, or dict into model metadata."""
    if isinstance(model, Path):
        raw_str = str(model)
        return {
            "model_arg": raw_str,
            "model_name": model.name or "model",
            "quant": "",
            "is_gguf": raw_str.lower().endswith(".gguf"),
            "is_hf": False,
        }
    if isinstance(model, str):
        s = model.strip() or "model"
        hf_repo = s
        if s.startswith("hf://"):
            rest = s[5:].strip("/")
            parts = rest.split("/")
            if len(parts) >= 2:
                hf_repo = f"{parts[0]}/{parts[1]}"
        return {
            "model_arg": s,
            "hf_repo": hf_repo,
            "model_name": Path(s).name if "/" in s or s.endswith(".gguf") else s,
            "quant": "",
            "is_gguf": s.lower().endswith(".gguf"),
            "is_hf": s.startswith("hf://") or ("/" in s and not s.startswith("/") and not s.endswith(".gguf")),
        }
    if isinstance(model, Mapping):
        raw_arg = (
            model.get("model_path")
            or model.get("hf_uri")
            or model.get("model_id")
            or model.get("model")
            or model.get("source")
            or model.get("model_name")
            or "model"
        )
        raw_str = str(raw_arg)
        hf_repo = str(model.get("hf_repo") or raw_str)
        if hf_repo.startswith("hf://"):
            parts = hf_repo[5:].strip("/").split("/")
            if len(parts) >= 2:
                hf_repo = f"{parts[0]}/{parts[1]}"
        return {
            "model_arg": raw_str,
            "hf_repo": hf_repo,
            "model_name": str(model.get("model_name") or Path(raw_str).name or raw_str),
            "quant": str(model.get("quant") or model.get("weight_dtype") or ""),
            "architecture": str(model.get("architecture") or ""),
            "native_ctx": int(model.get("native_ctx") or model.get("max_safe_ctx") or 0),
            "is_sparse_moe": bool(model.get("is_sparse_moe", False)),
            "is_gguf": raw_str.lower().endswith(".gguf") or str(model.get("source_format", "")).lower() == "gguf",
            "is_hf": raw_str.startswith("hf://") or str(model.get("source_format", "")).lower() == "safetensors",
        }
    raw_arg = (
        getattr(model, "model_path", None)
        or getattr(model, "hf_uri", None)
        or getattr(model, "source", None)
        or getattr(model, "model_name", None)
        or "model"
    )
    raw_str = str(raw_arg)
    hf_repo = raw_str
    if raw_str.startswith("hf://"):
        parts = raw_str[5:].strip("/").split("/")
        if len(parts) >= 2:
            hf_repo = f"{parts[0]}/{parts[1]}"
    return {
        "model_arg": raw_str,
        "hf_repo": hf_repo,
        "model_name": str(getattr(model, "model_name", None) or Path(raw_str).name or raw_str),
        "quant": str(getattr(model, "quant", None) or ""),
        "architecture": str(getattr(model, "architecture", None) or ""),
        "native_ctx": int(getattr(model, "native_ctx", 0) or getattr(model, "max_safe_ctx", 0) or 0),
        "is_sparse_moe": bool(getattr(model, "is_sparse_moe", False)),
        "is_gguf": raw_str.lower().endswith(".gguf"),
        "is_hf": raw_str.startswith("hf://"),
    }


def _extract_plan_knobs(plan: Mapping[str, Any] | None) -> dict[str, Any]:
    """Flatten autopilot summaries, optimize reports, FitResult dicts, or raw knob dicts."""
    if not plan:
        return {}
    out: dict[str, Any] = {}
    if isinstance(plan.get("stage1_plan"), Mapping):
        st1 = plan["stage1_plan"]
        if isinstance(st1.get("selected_knobs"), Mapping):
            out.update(dict(st1["selected_knobs"]))
        if isinstance(st1.get("env_vars"), Mapping):
            out["env_vars"] = dict(st1["env_vars"])
        if isinstance(st1.get("model_summary"), Mapping):
            out.setdefault("model_summary", dict(st1["model_summary"]))
    if isinstance(plan.get("selected_knobs"), Mapping):
        out.update(dict(plan["selected_knobs"]))
    if isinstance(plan.get("stage1_static_config"), Mapping):
        out.update(dict(plan["stage1_static_config"]))
    for k, v in plan.items():
        if k in ("stage1_plan", "selected_knobs", "stage1_static_config"):
            continue
        if k == "env_vars" and isinstance(v, Mapping):
            merged_env = dict(out.get("env_vars") or {})
            merged_env.update(dict(v))
            out["env_vars"] = merged_env
        else:
            out[k] = v

    # Normalize FitResult fields if passed directly
    if "max_safe_ctx" in out and "ctx_size" not in out and out["max_safe_ctx"]:
        out["ctx_size"] = int(out["max_safe_ctx"])
    if "placement_mode" in out and "placement" not in out:
        pm = str(out["placement_mode"]).lower()
        if pm in ("full_gpu", "full_uma"):
            out["placement"] = "full_gpu"
        elif pm == "hybrid_moe_cache":
            out["placement"] = "hybrid_moe_cache"
        elif pm == "cpu_only":
            out["placement"] = "cpu_only"
    return out


_ENV_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LLAMACPP_VALID_KV_DTYPES: frozenset[str] = frozenset({"f16", "bf16", "q8_0", "q4_0"})
_SM_ARCH_RE = re.compile(r"sm_(\d{2,3})\b", re.IGNORECASE)
_PROFILE_CC_MAP: dict[str, tuple[int, int]] = {
    "p52": (6, 1),
    "orion-p52": (6, 1),
    "orion-p52-p1000": (6, 1),
    "rtx3090": (8, 6),
    "rtx-3090": (8, 6),
    "rtx-3090-discrete": (8, 6),
    "a100": (8, 0),
    "colab-a100": (8, 0),
    "l4": (8, 9),
    "l40": (8, 9),
    "l40s": (8, 9),
    "rtx4090": (8, 9),
    "h100": (9, 0),
    "h200": (9, 0),
    "b200": (10, 0),
}
_GPU_CC_META_KEYS: frozenset[str] = frozenset(
    {
        "gpu_arch",
        "cc",
        "gpu_cc",
        "compute_capability",
        "cc_major",
        "cc_minor",
        "gpu_cc_major",
        "gpu_cc_minor",
    }
)


def _validate_env_key(key: Any) -> str:
    ks = str(key)
    if not _ENV_KEY_RE.fullmatch(ks):
        raise ValueError(f"Invalid environment variable key {key!r}: must match [A-Za-z_][A-Za-z0-9_]*")
    return ks


def _validate_no_ctrl(val: Any, *, field: str = "value") -> str:
    s = str(val)
    if re.search(r"[\r\n\x00]", s):
        raise ValueError(f"Disallowed control characters (CR/LF/NUL) in {field}: {val!r}")
    return s


def _strip_ctrl_comment(val: Any) -> str:
    return re.sub(r"[\x00-\x1f\x7f]+", " ", str(val)).strip()


def _yaml_quote(val: Any) -> str:
    return json.dumps(_validate_no_ctrl(val, field="YAML value"), ensure_ascii=True)


def _format_modelfile_from(val: Any) -> str:
    s = _validate_no_ctrl(val, field="Modelfile FROM")
    if any(ch.isspace() or ch in ('"', "'", "\\", "#") for ch in s):
        escaped = s.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return s


def _validate_all_env_vars(knobs: Mapping[str, Any]) -> None:
    for k, v in knobs.items():
        ks = str(k)
        if ks.upper().startswith("ORION_"):
            _validate_env_key(ks)
            if v is not None:
                _validate_no_ctrl(v, field=ks)
    env_map = knobs.get("env_vars")
    if isinstance(env_map, Mapping):
        for ek, ev in env_map.items():
            eks = _validate_env_key(ek)
            if ev is not None:
                _validate_no_ctrl(ev, field=f"env_vars[{eks}]")


def _parse_cc_value(val: Any) -> tuple[int, int] | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (tuple, list)) and len(val) >= 2:
        try:
            return int(val[0]), int(val[1])
        except (TypeError, ValueError):
            return None
    if isinstance(val, (int, float)):
        s = f"{float(val):.2f}".rstrip("0").rstrip(".")
        if "." in s:
            maj_s, min_s = s.split(".", 1)
            return int(maj_s), int(min_s[0])
        iv = int(val)
        if iv >= 10:
            ds = str(iv)
            return int(ds[:-1]), int(ds[-1])
        return iv, 0
    if isinstance(val, str):
        s = val.strip().lower()
        if not s:
            return None
        m = _SM_ARCH_RE.search(s)
        if m:
            ds = m.group(1)
            return int(ds[:-1]), int(ds[-1])
        if s in _PROFILE_CC_MAP:
            return _PROFILE_CC_MAP[s]
        m_dot = re.fullmatch(r"(\d+)\.(\d+)", s)
        if m_dot:
            return int(m_dot.group(1)), int(m_dot.group(2))
        if s.startswith(("gfx", "apple", "cpu")):
            return (0, 0)
    return None


def _extract_gpu_cc(
    knobs: Mapping[str, Any] | None = None,
    m: Mapping[str, Any] | None = None,
    info: EngineInfo | None = None,
) -> tuple[int, int] | None:
    sources: list[Mapping[str, Any]] = []
    if knobs:
        sources.append(knobs)
        for nested in ("stage0_hardware", "hardware"):
            sub = knobs.get(nested)
            if isinstance(sub, Mapping):
                sources.append(sub)
    if m:
        sources.append(m)
    if info is not None and isinstance(info.details, Mapping):
        sources.append(info.details)

    for src in sources:
        maj = src.get("cc_major") if src.get("cc_major") is not None else src.get("gpu_cc_major")
        if maj is not None and not isinstance(maj, bool):
            try:
                maj_i = int(maj)
                mn = src.get("cc_minor") if src.get("cc_minor") is not None else src.get("gpu_cc_minor")
                min_i = int(mn) if (mn is not None and not isinstance(mn, bool)) else 0
                if maj_i > 0:
                    return (maj_i, min_i)
            except (TypeError, ValueError):
                pass
        for key in ("gpu_cc", "cc", "compute_capability", "gpu_arch", "arch", "profile_id", "profile_name", "profile"):
            if key in src:
                parsed = _parse_cc_value(src.get(key))
                if parsed is not None:
                    return parsed
    return None


def _collect_orion_env_keys(knobs: Mapping[str, Any]) -> dict[str, Any]:
    """Collect and validate any ORION_* keys passed at top level or inside env_vars."""
    _validate_all_env_vars(knobs)
    found: dict[str, Any] = {}
    for k, v in knobs.items():
        ks = str(k)
        if ks.upper().startswith("ORION_"):
            found[ks] = v
    env_map = knobs.get("env_vars")
    if isinstance(env_map, Mapping):
        for ek, ev in env_map.items():
            eks = str(ek)
            if eks.upper().startswith("ORION_"):
                found[eks] = ev
    return found


def _safe_preset_name(name: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in "-_.") else "-" for ch in name).strip("-.")
    return cleaned or "rooflab-model"


def _strip_hf_prefix(model_meta: Mapping[str, Any]) -> str:
    raw = str(model_meta.get("model_arg") or "model")
    if raw.startswith("hf://"):
        repo = str(model_meta.get("hf_repo") or raw[5:])
        return repo
    return raw


class LlamaCppAdapter:
    """Adapter for stock llama.cpp (and opt-in Orion fork when orion_fork=True)."""

    name: str = "llamacpp"
    display_name: str = "llama.cpp"

    def __init__(self, *, orion_fork: bool = False) -> None:
        self.default_orion_fork = bool(orion_fork)

    def _detect_backends(
        self,
        *,
        server_bin: str | None,
        bench_bin: str | None,
        which_fn: Callable[[str], str | None],
        cmd_runner: Callable[..., Any] | None,
        system_name: str,
    ) -> tuple[str, ...]:
        backends: list[str] = []
        probe_bin = bench_bin or server_bin or which_fn("llama-cli")
        if probe_bin and (cmd_runner is not None or Path(probe_bin).is_file()):
            rc, out, err = _run_cmd_capture([probe_bin, "--list-devices"], cmd_runner=cmd_runner)
            txt = f"{out}\n{err}".lower()
            if rc == 0 or "available devices" in txt:
                if "cuda" in txt:
                    backends.append("cuda")
                if "vulkan" in txt:
                    backends.append("vulkan")
                if "rocm" in txt or "hip" in txt:
                    backends.append("hip")
                if "metal" in txt or "mtl" in txt:
                    backends.append("metal")

        if not backends:
            if system_name == "darwin":
                backends.append("metal")
            if which_fn("nvidia-smi") or which_fn("nvcc"):
                backends.append("cuda")
            if which_fn("rocminfo") or which_fn("hipconfig") or which_fn("amd-smi"):
                backends.append("hip")
            if which_fn("vulkaninfo"):
                backends.append("vulkan")
        if "cpu" not in backends:
            backends.append("cpu")
        return tuple(dict.fromkeys(backends))

    def detect(
        self,
        *,
        which_fn: Callable[[str], str | None] | None = None,
        cmd_runner: Callable[..., Any] | None = None,
        env: Mapping[str, str] | None = None,
        system_name: str | None = None,
        orion_fork: bool | None = None,
    ) -> EngineInfo:
        which = which_fn or shutil.which
        sys_name = (system_name or platform.system()).strip().lower()
        server_bin = which("llama-server")
        bench_bin = which("llama-bench")
        cli_bin = which("llama-cli")
        tbo_bin = which("test-backend-ops")
        primary = server_bin or bench_bin or cli_bin or tbo_bin

        fork_flag = self.default_orion_fork if orion_fork is None else bool(orion_fork)
        version_str: str | None = None
        if primary and (cmd_runner is not None or Path(primary).is_file()):
            if server_bin and orion_fork is None and not fork_flag:
                rc_h, out_h, err_h = _run_cmd_capture([server_bin, "--help"], cmd_runner=cmd_runner)
                help_txt = f"{out_h}\n{err_h}"
                if rc_h == 0 and ("--moe-cache-mib" in help_txt or "ORION_" in help_txt):
                    fork_flag = True
            ver_bin = server_bin or bench_bin or cli_bin
            if ver_bin:
                rc_v, out_v, err_v = _run_cmd_capture([ver_bin, "--version"], cmd_runner=cmd_runner)
                v_txt = (out_v or err_v).strip().splitlines()
                if rc_v == 0 and v_txt:
                    version_str = v_txt[0][:120]

        backends = self._detect_backends(
            server_bin=server_bin,
            bench_bin=bench_bin,
            which_fn=which,
            cmd_runner=cmd_runner,
            system_name=sys_name,
        )
        return EngineInfo(
            name=self.name,
            display_name="llama.cpp (rooflab patchset)" if fork_flag else "llama.cpp (stock)",
            available=bool(primary),
            binary_path=primary,
            version=version_str,
            backends=backends,
            orion_fork=fork_flag,
            details={
                "llama_server": server_bin,
                "llama_bench": bench_bin,
                "llama_cli": cli_bin,
                "test_backend_ops": tbo_bin,
            },
        )

    def capabilities(
        self,
        info: EngineInfo | None = None,
        *,
        orion_fork: bool | None = None,
    ) -> EngineCapabilities:
        fork_flag = (
            bool(orion_fork)
            if orion_fork is not None
            else (bool(info.orion_fork) if info is not None else self.default_orion_fork)
        )
        backends = info.backends if (info is not None and info.backends) else ("vulkan", "hip", "cuda", "metal", "cpu")
        feats = [
            "FLASH_ATTN",
            "KV_QUANT",
            "SPEC_DECODE",
            "MOE_OFFLOAD",
            "NO_MMAP",
            "OPENAI_HTTP",
            "KERNEL_PROBE",
        ]
        if fork_flag:
            feats.extend(["MOE_CACHE", "ORION_ENV"])
        return EngineCapabilities(
            engine=self.name,
            formats=("gguf",),
            backends=tuple(backends),
            supports_paged_attention=False,
            supports_radix_attention=False,
            supports_flash_attn=True,
            supports_kv_quant=True,
            supported_kv_dtypes=("f16", "bf16", "q8_0", "q4_0"),
            supports_speculative=True,
            supports_moe_offload=True,
            supports_moe_cache=fork_flag,
            supports_orion_env=fork_flag,
            supports_tensor_parallel=False,
            supports_no_mmap=True,
            supports_marlin=False,
            supports_wired_memory_limit=False,
            supports_openai_http=True,
            supports_kernel_probe=True,
            features=tuple(feats),
        )

    def validate_knobs(
        self,
        plan_knobs: Mapping[str, Any],
        *,
        orion_fork: bool | None = None,
        info: EngineInfo | None = None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        knobs = _extract_plan_knobs(plan_knobs)
        fork_flag = (
            bool(orion_fork)
            if orion_fork is not None
            else (bool(info.orion_fork) if info is not None else self.default_orion_fork)
        )
        supported: dict[str, Any] = {}
        unsupported: dict[str, str] = {}

        allowed_keys = {
            "placement",
            "ngl",
            "n_gpu_layers",
            "ctx_size",
            "c",
            "ubatch",
            "batch",
            "threads",
            "threads_batch",
            "flash_attn",
            "fa",
            "kv_dtype",
            "kv_type",
            "cache_type_k",
            "cache_type_v",
            "kv_location",
            "no_kv_offload",
            "load_mode",
            "no_mmap",
            "mmap_mode",
            "parallel_slots",
            "parallel",
            "override_tensor",
            "ot",
            "cpu_moe",
            "n_cpu_moe",
            "drafter",
            "draft_model",
            "spec_draft_n_max",
            "draft_max",
            "spec_type",
            "backend",
            "host",
            "port",
            "model",
            "model_summary",
        }
        foreign_reasons = {
            "quantization": "llama.cpp uses GGUF pre-quantized files instead of runtime --quantization.",
            "gpu_memory_utilization": "vLLM-only flag; llama.cpp controls VRAM via -ngl, -c, and -ot.",
            "mem_fraction_static": "SGLang-only flag; llama.cpp controls VRAM via -ngl, -c, and -ot.",
            "speculative_algorithm": "SGLang-only flag; llama.cpp uses -md / --spec-type / --draft-max.",
            "speculative_config": "vLLM-only JSON knob; llama.cpp uses -md / --draft-max.",
            "kv_bits": "MLX-only flag; llama.cpp uses -ctk / -ctv (f16, q8_0, q4_0).",
            "num_gpu": "Ollama Modelfile parameter; llama.cpp uses -ngl / --n-gpu-layers.",
            "paged_attention": "vLLM PagedAttention is not a llama.cpp CLI knob.",
            "radix_attention": "SGLang RadixAttention is not a llama.cpp CLI knob.",
            "marlin": "vLLM Marlin kernel is not applicable to GGUF llama.cpp.",
            "wired_limit_mb": "macOS sysctl iogpu.wired_limit_mb is advisory only (never set by llama.cpp).",
        }

        orion_envs = _collect_orion_env_keys(knobs)
        if not fork_flag:
            for env_k, env_v in orion_envs.items():
                unsupported[env_k] = (
                    f"Stock llama.cpp rejects rooflab patchset-only knob {env_k}={env_v!r} "
                    "(pass orion_fork=True or use llamacpp-orion adapter)."
                )
        else:
            for env_k, env_v in orion_envs.items():
                supported[env_k] = env_v

        for k, v in knobs.items():
            kl = str(k).lower()
            if str(k).upper().startswith("ORION_"):
                continue
            if k == "env_vars" and isinstance(v, Mapping):
                clean_env: dict[str, Any] = {}
                for ek, ev in v.items():
                    eks = _validate_env_key(ek)
                    if ev is not None:
                        _validate_no_ctrl(ev, field=f"env_vars[{eks}]")
                    if eks.upper().startswith("ORION_"):
                        continue
                    clean_env[eks] = ev
                if clean_env:
                    supported["env_vars"] = clean_env
                continue
            if kl in ("kv_dtype", "kv_type", "cache_type_k", "cache_type_v"):
                if v is None:
                    unsupported[k] = f"llama.cpp {k} expects one of {sorted(_LLAMACPP_VALID_KV_DTYPES)}, got None."
                    continue
                kvd = str(v).strip().lower()
                if kvd not in _LLAMACPP_VALID_KV_DTYPES:
                    unsupported[k] = (
                        f"llama.cpp {k} expects one of {sorted(_LLAMACPP_VALID_KV_DTYPES)}, got {v!r}."
                    )
                    continue
                supported[k] = kvd
                continue
            if kl in ("moe_cache_mib", "--moe-cache-mib"):
                if fork_flag:
                    supported[k] = v
                else:
                    unsupported[k] = (
                        "Stock llama.cpp has no --moe-cache-mib flag (rooflab patchset-only); "
                        "use -ot '\\.ffn_.*_exps=CPU' or --cpu-moe instead."
                    )
                continue
            if kl in _ORION_FORK_ONLY_KNOBS:
                if fork_flag:
                    supported[k] = v
                else:
                    unsupported[k] = f"Stock llama.cpp requires orion_fork=True for {k}."
                continue
            if kl in foreign_reasons:
                unsupported[k] = foreign_reasons[kl]
                continue
            if kl in allowed_keys:
                supported[k] = v
            else:
                unsupported[k] = f"Unsupported or unrecognized llama.cpp knob: {k}"

        return supported, unsupported

    def render_launch_argv(
        self,
        model: str | Path | Mapping[str, Any] | Any,
        plan: Mapping[str, Any] | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
        orion_fork: bool | None = None,
    ) -> list[str]:
        m = _extract_model_meta(model)
        knobs = _extract_plan_knobs(plan)
        valid, _ = self.validate_knobs(knobs, orion_fork=orion_fork)
        fork_flag = self.default_orion_fork if orion_fork is None else bool(orion_fork)

        ctx = int(valid.get("ctx_size") or valid.get("c") or m.get("native_ctx") or 8192)
        kv_k = str(valid.get("cache_type_k") or valid.get("kv_dtype") or valid.get("kv_type") or "q8_0").lower()
        kv_v = str(valid.get("cache_type_v") or valid.get("kv_dtype") or valid.get("kv_type") or kv_k).lower()
        ubatch = int(valid.get("ubatch") or 512)
        threads = int(valid.get("threads") or 4)
        placement = str(valid.get("placement") or "full_gpu")
        ngl = valid.get("ngl") if valid.get("ngl") is not None else valid.get("n_gpu_layers")
        if ngl is None:
            ngl = 0 if placement == "cpu_only" else 99
        model_arg = _validate_no_ctrl(m["model_arg"], field="model")
        host_val = _validate_no_ctrl(valid.get("host") or host, field="host")

        argv = [
            "llama-server",
            "-m",
            model_arg,
            "--host",
            host_val,
            "--port",
            str(int(valid.get("port") or port)),
            "-fit",
            "off",
            "-c",
            str(ctx),
            "-ngl",
            str(int(ngl)),
        ]
        if valid.get("flash_attn", True):
            argv.extend(["-fa", "on"])
        argv.extend(["-ctk", kv_k, "-ctv", kv_v, "-ub", str(ubatch), "-t", str(threads)])

        if placement == "hybrid_moe_cache" or valid.get("override_tensor") or valid.get("ot"):
            ot_val = _validate_no_ctrl(
                valid.get("override_tensor") or valid.get("ot") or r"\.ffn_.*_exps=CPU",
                field="override_tensor",
            )
            argv.extend(["-ot", ot_val])
            if fork_flag and int(valid.get("moe_cache_mib") or 0) >= 64:
                argv.extend(["--moe-cache-mib", str(int(valid["moe_cache_mib"]))])
        elif valid.get("cpu_moe"):
            argv.append("--cpu-moe")

        load_mode = str(valid.get("load_mode") or "")
        if valid.get("no_mmap") or load_mode == "none" or str(valid.get("mmap_mode") or "") == "no-mmap":
            argv.append("--no-mmap")
        if valid.get("no_kv_offload") or str(valid.get("kv_location") or "") == "ddr4":
            if placement != "cpu_only":
                argv.append("--no-kv-offload")

        slots = int(valid.get("parallel_slots") or valid.get("parallel") or 1)
        if slots > 1:
            argv.extend(["-np", str(slots), "--kv-unified", "--cont-batching"])

        drafter = valid.get("drafter") or valid.get("draft_model")
        k_draft = int(valid.get("spec_draft_n_max") or valid.get("draft_max") or 0)
        if drafter and k_draft > 0:
            argv.extend(["-md", _validate_no_ctrl(drafter, field="drafter"), "-ngld", "99", "--draft-max", str(k_draft)])
        elif k_draft > 0 and valid.get("spec_type"):
            argv.extend(["--spec-type", _validate_no_ctrl(valid["spec_type"], field="spec_type"), "--draft-max", str(k_draft)])
        return argv

    def render_launch_cmd(
        self,
        model: str | Path | Mapping[str, Any] | Any,
        plan: Mapping[str, Any] | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
        orion_fork: bool | None = None,
    ) -> str:
        knobs = _extract_plan_knobs(plan)
        valid, _ = self.validate_knobs(knobs, orion_fork=orion_fork)
        fork_flag = self.default_orion_fork if orion_fork is None else bool(orion_fork)
        argv = self.render_launch_argv(model, plan, host=host, port=port, orion_fork=fork_flag)
        env_prefix: list[str] = []
        env_map = valid.get("env_vars") if isinstance(valid.get("env_vars"), Mapping) else {}
        for ek, ev in sorted(env_map.items()):
            eks = _validate_env_key(ek)
            env_prefix.append(f"{eks}={shlex.quote(_validate_no_ctrl(ev, field=eks))}")
        if fork_flag:
            for ek, ev in sorted(valid.items()):
                if str(ek).upper().startswith("ORION_") and ek not in env_map:
                    eks = _validate_env_key(ek)
                    env_prefix.append(f"{eks}={shlex.quote(_validate_no_ctrl(ev, field=eks))}")
        cmd_str = " ".join(shlex.quote(tok) for tok in argv)
        return f"{' '.join(env_prefix)} {cmd_str}".strip() if env_prefix else cmd_str

    def render_config_snippet(
        self,
        model: str | Path | Mapping[str, Any] | Any,
        plan: Mapping[str, Any] | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
        orion_fork: bool | None = None,
    ) -> str:
        m = _extract_model_meta(model)
        knobs = _extract_plan_knobs(plan)
        fork_flag = self.default_orion_fork if orion_fork is None else bool(orion_fork)
        valid, unsupported = self.validate_knobs(knobs, orion_fork=fork_flag)
        section = _safe_preset_name(str(m["model_name"]))
        ctx = int(valid.get("ctx_size") or valid.get("c") or m.get("native_ctx") or 8192)
        kv_k = str(valid.get("cache_type_k") or valid.get("kv_dtype") or valid.get("kv_type") or "q8_0").lower()
        kv_v = str(valid.get("cache_type_v") or valid.get("kv_dtype") or valid.get("kv_type") or kv_k).lower()
        ubatch = int(valid.get("ubatch") or 512)
        threads = int(valid.get("threads") or 4)
        placement = str(valid.get("placement") or "full_gpu")
        ngl = valid.get("ngl") if valid.get("ngl") is not None else (0 if placement == "cpu_only" else 99)
        model_arg = _validate_no_ctrl(m["model_arg"], field="model")
        host_val = _validate_no_ctrl(valid.get("host") or host, field="host")

        lines = [
            f"# llama.cpp ({'rooflab patchset' if fork_flag else 'stock'}) models.ini snippet",
            f"[{section}]",
            f"model = {model_arg}",
            f"host = {host_val}",
            f"port = {int(valid.get('port') or port)}",
            f"ctx-size = {ctx}",
            f"n-gpu-layers = {int(ngl)}",
            f"ubatch-size = {ubatch}",
            f"threads = {threads}",
            f"flash-attn = {'on' if valid.get('flash_attn', True) else 'off'}",
            f"cache-type-k = {kv_k}",
            f"cache-type-v = {kv_v}",
            "fit = off",
        ]
        if placement == "hybrid_moe_cache" or valid.get("override_tensor"):
            ot_val = _validate_no_ctrl(
                valid.get("override_tensor") or r"\.ffn_.*_exps=CPU",
                field="override_tensor",
            )
            lines.append(f"override-tensor = {ot_val}")
            if fork_flag and int(valid.get("moe_cache_mib") or 0) >= 64:
                lines.append(f"moe-cache-mib = {int(valid['moe_cache_mib'])}")
        if valid.get("no_mmap") or str(valid.get("load_mode") or "") == "none":
            lines.append("no-mmap = true")
        if int(valid.get("parallel_slots") or 1) > 1:
            lines.append(f"parallel = {int(valid['parallel_slots'])}")
            lines.append("kv-unified = true")
            lines.append("cont-batching = true")
        if unsupported:
            lines.append(
                "# Rejected unsupported knobs: "
                + ", ".join(_strip_ctrl_comment(k) for k in sorted(unsupported))
            )
        return "\n".join(lines) + "\n"


class VllmAdapter:
    """Adapter for vLLM (`vllm serve`, PagedAttention, Marlin, FP8 KV)."""

    name: str = "vllm"
    display_name: str = "vLLM"

    def detect(
        self,
        *,
        which_fn: Callable[[str], str | None] | None = None,
        cmd_runner: Callable[..., Any] | None = None,
        env: Mapping[str, str] | None = None,
        system_name: str | None = None,
        orion_fork: bool | None = None,
    ) -> EngineInfo:
        which = which_fn or shutil.which
        vllm_bin = which("vllm")
        avail = bool(vllm_bin)
        if not avail and which_fn is None:
            try:
                avail = importlib.util.find_spec("vllm") is not None
            except (ImportError, ValueError):
                avail = False
        ver: str | None = None
        if vllm_bin and (cmd_runner is not None or Path(vllm_bin).is_file()):
            rc, out, err = _run_cmd_capture([vllm_bin, "--version"], cmd_runner=cmd_runner)
            lines = (out or err).strip().splitlines()
            if rc == 0 and lines:
                ver = lines[-1][:120]
        backends: list[str] = []
        if which("nvidia-smi") or which("nvcc"):
            backends.append("cuda")
        if which("rocminfo") or which("amd-smi"):
            backends.append("hip")
        if not backends:
            backends.append("cpu")
        return EngineInfo(
            name=self.name,
            display_name=self.display_name,
            available=avail,
            binary_path=vllm_bin,
            version=ver,
            backends=tuple(backends),
            orion_fork=False,
            details={"paged_attention": True, "marlin": True},
        )

    def capabilities(
        self,
        info: EngineInfo | None = None,
        *,
        orion_fork: bool | None = None,
    ) -> EngineCapabilities:
        backends = info.backends if (info is not None and info.backends) else ("cuda", "hip", "cpu")
        return EngineCapabilities(
            engine=self.name,
            formats=("safetensors", "huggingface", "awq", "gptq", "fp8", "marlin", "gguf"),
            backends=tuple(backends),
            supports_paged_attention=True,
            supports_radix_attention=False,
            supports_flash_attn=True,
            supports_kv_quant=True,
            supported_kv_dtypes=("auto", "fp8", "fp8_e5m2", "fp8_e4m3"),
            supports_speculative=True,
            supports_moe_offload=False,
            supports_moe_cache=False,
            supports_orion_env=False,
            supports_tensor_parallel=True,
            supports_no_mmap=False,
            supports_marlin=True,
            supports_wired_memory_limit=False,
            supports_openai_http=True,
            supports_kernel_probe=False,
            features=("PAGED_ATTENTION", "MARLIN", "FLASH_ATTN", "KV_QUANT", "SPEC_DECODE", "TENSOR_PARALLEL", "OPENAI_HTTP"),
        )

    def validate_knobs(
        self,
        plan_knobs: Mapping[str, Any],
        *,
        orion_fork: bool | None = None,
        info: EngineInfo | None = None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        knobs = _extract_plan_knobs(plan_knobs)
        supported: dict[str, Any] = {}
        unsupported: dict[str, str] = {}

        for ek, ev in _collect_orion_env_keys(knobs).items():
            unsupported[ek] = f"vLLM does not support llama.cpp patchset env var {ek}={ev!r}."

        valid_kv = {"auto", "fp8", "fp8_e5m2", "fp8_e4m3"}
        valid_quants = {
            "awq",
            "awq_marlin",
            "gptq",
            "gptq_marlin",
            "marlin",
            "fp8",
            "bitsandbytes",
            "compressed-tensors",
            "gguf",
            "none",
        }
        vllm_allowed = {
            "quantization",
            "gpu_memory_utilization",
            "max_model_len",
            "ctx_size",
            "kv_cache_dtype",
            "kv_dtype",
            "speculative_config",
            "drafter",
            "draft_model",
            "spec_draft_n_max",
            "tensor_parallel_size",
            "tp",
            "max_num_seqs",
            "parallel_slots",
            "enable_prefix_caching",
            "enforce_eager",
            "dtype",
            "marlin",
            "host",
            "port",
            "model",
            "model_summary",
            "placement",
            "flash_attn",
            "threads",
        } | _GPU_CC_META_KEYS
        gpu_cc = _extract_gpu_cc(knobs, {}, info=info)
        for k, v in knobs.items():
            kl = str(k).lower()
            if str(k).upper().startswith("ORION_") or k == "env_vars" or kl in ("stage0_hardware", "hardware"):
                continue
            if kl in _ORION_FORK_ONLY_KNOBS:
                unsupported[k] = f"vLLM does not support rooflab patchset-only knob {k}."
                continue
            if kl in ("no_mmap", "load_mode", "mmap_mode", "ngl", "n_gpu_layers", "override_tensor", "ot", "kv_bits", "num_gpu", "mem_fraction_static", "speculative_algorithm"):
                unsupported[k] = f"{k} is not a native vLLM serve knob."
                continue
            if kl == "kv_cache_dtype":
                kv_s = str(v).strip().lower()
                if kv_s not in valid_kv:
                    unsupported[k] = f"vLLM --kv-cache-dtype expects one of {sorted(valid_kv)}, got {v!r}."
                    continue
                if kv_s != "auto" and gpu_cc is not None and gpu_cc < (8, 9):
                    unsupported[k] = (
                        f"vLLM FP8 KV cache ({kv_s}) requires cc >= 8.9 (Ada/Hopper); "
                        f"falling back to 'auto' on sm_{gpu_cc[0]}{gpu_cc[1]}."
                    )
                    continue
            if kl == "speculative_config" and v is not None:
                if isinstance(v, Mapping):
                    try:
                        json.dumps(dict(v), allow_nan=False)
                    except (TypeError, ValueError) as exc:
                        unsupported[k] = f"Invalid vLLM speculative_config mapping: {exc}"
                        continue
                elif isinstance(v, str):
                    s_spec = v.strip()
                    if s_spec:
                        try:
                            parsed_spec = json.loads(s_spec)
                            if not isinstance(parsed_spec, dict):
                                unsupported[k] = "vLLM speculative_config JSON string must decode to an object."
                                continue
                            json.dumps(parsed_spec, allow_nan=False)
                        except (json.JSONDecodeError, TypeError, ValueError) as exc:
                            unsupported[k] = f"Invalid vLLM speculative_config JSON: {exc}"
                            continue
                else:
                    unsupported[k] = (
                        f"vLLM speculative_config must be a mapping or JSON object string, got {type(v).__name__}."
                    )
                    continue
            if kl == "quantization" and v is not None:
                qs = str(v).lower()
                if qs not in valid_quants:
                    unsupported[k] = f"Unknown vLLM --quantization {v!r}."
                    continue
            if kl == "gpu_memory_utilization":
                try:
                    u = float(v)
                    if not (0.05 <= u <= 1.0):
                        unsupported[k] = f"gpu_memory_utilization must be in [0.05, 1.0], got {v!r}."
                        continue
                except (TypeError, ValueError):
                    unsupported[k] = f"Invalid gpu_memory_utilization: {v!r}."
                    continue
            if kl in vllm_allowed:
                supported[k] = v
            else:
                unsupported[k] = f"Unsupported vLLM knob: {k}"
        return supported, unsupported

    def _resolve_quant_and_kv(
        self,
        valid: Mapping[str, Any],
        m: Mapping[str, Any],
        *,
        hardware_ctx: Mapping[str, Any] | None = None,
    ) -> tuple[str | None, str, str | None]:
        quant = valid.get("quantization")
        if quant is None:
            mq = str(m.get("quant") or "").lower()
            if "awq" in mq:
                quant = "awq_marlin"
            elif "gptq" in mq:
                quant = "gptq_marlin"
            elif "fp8" in mq:
                quant = "fp8"
            elif valid.get("marlin"):
                quant = "awq_marlin"
        elif str(quant).lower() in ("awq", "gptq") and valid.get("marlin", True):
            quant = f"{str(quant).lower()}_marlin"
        elif str(quant).lower() == "none":
            quant = None

        gpu_cc = _extract_gpu_cc(hardware_ctx or valid, m)
        kv_raw = str(valid.get("kv_cache_dtype") or valid.get("kv_dtype") or "auto").strip().lower()
        if kv_raw in ("fp8", "fp8_e4m3", "fp8_e5m2"):
            if gpu_cc is not None and gpu_cc < (8, 9):
                kv_cache_dtype = "auto"
            else:
                kv_cache_dtype = kv_raw
        elif kv_raw == "q8_0":
            kv_cache_dtype = "fp8" if (gpu_cc is not None and gpu_cc >= (8, 9)) else "auto"
        else:
            kv_cache_dtype = "auto"

        spec_cfg = valid.get("speculative_config")
        spec_json: str | None = None
        if isinstance(spec_cfg, Mapping):
            spec_json = json.dumps(dict(spec_cfg), separators=(",", ":"), sort_keys=True, allow_nan=False)
        elif isinstance(spec_cfg, str) and spec_cfg.strip():
            parsed_spec = json.loads(spec_cfg.strip())
            spec_json = json.dumps(parsed_spec, separators=(",", ":"), sort_keys=True, allow_nan=False)
        elif valid.get("drafter") or valid.get("draft_model"):
            draft_m = _validate_no_ctrl(valid.get("drafter") or valid.get("draft_model"), field="drafter")
            k_spec = max(1, int(valid.get("spec_draft_n_max") or 5))
            spec_json = json.dumps(
                {"model": draft_m, "num_speculative_tokens": k_spec},
                separators=(",", ":"),
                sort_keys=True,
                allow_nan=False,
            )
        return (str(quant) if quant else None), kv_cache_dtype, spec_json

    def render_launch_argv(
        self,
        model: str | Path | Mapping[str, Any] | Any,
        plan: Mapping[str, Any] | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 8000,
        orion_fork: bool | None = None,
    ) -> list[str]:
        m = _extract_model_meta(model)
        knobs = _extract_plan_knobs(plan)
        valid, _ = self.validate_knobs(knobs)
        model_id = _validate_no_ctrl(_strip_hf_prefix(m), field="model")
        host_val = _validate_no_ctrl(valid.get("host") or host, field="host")
        quant, kv_dtype, spec_json = self._resolve_quant_and_kv(valid, m, hardware_ctx=knobs)
        gpu_util = float(valid.get("gpu_memory_utilization") or 0.90)
        max_len = int(valid.get("max_model_len") or valid.get("ctx_size") or m.get("native_ctx") or 8192)
        tp = int(valid.get("tensor_parallel_size") or valid.get("tp") or 1)
        max_seqs = int(valid.get("max_num_seqs") or valid.get("parallel_slots") or 0)

        argv = [
            "vllm",
            "serve",
            model_id,
            "--host",
            host_val,
            "--port",
            str(int(valid.get("port") or port)),
        ]
        if quant:
            argv.extend(["--quantization", quant])
        argv.extend(
            [
                "--gpu-memory-utilization",
                f"{gpu_util:.2f}",
                "--max-model-len",
                str(max_len),
                "--kv-cache-dtype",
                kv_dtype,
            ]
        )
        if valid.get("enable_prefix_caching", True):
            argv.append("--enable-prefix-caching")
        if tp > 1:
            argv.extend(["--tensor-parallel-size", str(tp)])
        if max_seqs > 1:
            argv.extend(["--max-num-seqs", str(max_seqs)])
        if spec_json:
            argv.extend(["--speculative-config", spec_json])
        return argv

    def render_launch_cmd(
        self,
        model: str | Path | Mapping[str, Any] | Any,
        plan: Mapping[str, Any] | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 8000,
        orion_fork: bool | None = None,
    ) -> str:
        argv = self.render_launch_argv(model, plan, host=host, port=port, orion_fork=orion_fork)
        return " ".join(shlex.quote(tok) for tok in argv)

    def render_config_snippet(
        self,
        model: str | Path | Mapping[str, Any] | Any,
        plan: Mapping[str, Any] | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 8000,
        orion_fork: bool | None = None,
    ) -> str:
        m = _extract_model_meta(model)
        knobs = _extract_plan_knobs(plan)
        valid, unsupported = self.validate_knobs(knobs)
        model_id = _validate_no_ctrl(_strip_hf_prefix(m), field="model")
        host_val = _validate_no_ctrl(valid.get("host") or host, field="host")
        quant, kv_dtype, spec_json = self._resolve_quant_and_kv(valid, m, hardware_ctx=knobs)
        gpu_util = float(valid.get("gpu_memory_utilization") or 0.90)
        max_len = int(valid.get("max_model_len") or valid.get("ctx_size") or m.get("native_ctx") or 8192)
        lines = [
            "# vLLM serve config YAML (PagedAttention + Marlin)",
            f"model: {_yaml_quote(model_id)}",
            f"host: {_yaml_quote(host_val)}",
            f"port: {int(valid.get('port') or port)}",
            f"gpu-memory-utilization: {gpu_util:.2f}",
            f"max-model-len: {max_len}",
            f"kv-cache-dtype: {_yaml_quote(kv_dtype)}",
            f"enable-prefix-caching: {'true' if valid.get('enable_prefix_caching', True) else 'false'}",
        ]
        if quant:
            lines.append(f"quantization: {_yaml_quote(quant)}")
        if spec_json:
            lines.append(f"speculative-config: {_yaml_quote(spec_json)}")
        if unsupported:
            lines.append(
                "# Rejected unsupported knobs: "
                + ", ".join(_strip_ctrl_comment(k) for k in sorted(unsupported))
            )
        return "\n".join(lines) + "\n"


class SglangAdapter:
    """Adapter for SGLang (`python3 -m sglang.launch_server`, RadixAttention)."""

    name: str = "sglang"
    display_name: str = "SGLang"

    def detect(
        self,
        *,
        which_fn: Callable[[str], str | None] | None = None,
        cmd_runner: Callable[..., Any] | None = None,
        env: Mapping[str, str] | None = None,
        system_name: str | None = None,
        orion_fork: bool | None = None,
    ) -> EngineInfo:
        which = which_fn or shutil.which
        sglang_bin = which("sglang")
        avail = bool(sglang_bin)
        has_mod_spec = False
        if not avail and which_fn is None:
            try:
                has_mod_spec = importlib.util.find_spec("sglang") is not None
            except (ImportError, ValueError):
                has_mod_spec = False
            avail = has_mod_spec
        ver: str | None = None
        if avail:
            if cmd_runner is not None:
                rc, out, err = _run_cmd_capture(["python3", "-m", "sglang.launch_server", "--help"], cmd_runner=cmd_runner)
                lines = (out or err).strip().splitlines()
                if rc == 0 and lines:
                    ver = "sglang.launch_server"
            elif sglang_bin and Path(sglang_bin).is_file():
                rc, out, err = _run_cmd_capture([sglang_bin, "--version"])
                lines = (out or err).strip().splitlines()
                if rc == 0 and lines:
                    ver = lines[-1][:120]
            elif which_fn is None and has_mod_spec:
                rc, out, err = _run_cmd_capture([sys.executable, "-m", "sglang.launch_server", "--help"])
                lines = (out or err).strip().splitlines()
                if rc == 0 and lines:
                    ver = "sglang.launch_server"
        backends: list[str] = []
        if which("nvidia-smi") or which("nvcc"):
            backends.append("cuda")
        if which("rocminfo") or which("amd-smi"):
            backends.append("hip")
        if not backends:
            backends.append("cpu")
        return EngineInfo(
            name=self.name,
            display_name=self.display_name,
            available=avail,
            binary_path=sglang_bin or ("python3 -m sglang.launch_server" if avail else None),
            version=ver,
            backends=tuple(backends),
            orion_fork=False,
            details={"radix_attention": True},
        )

    def capabilities(
        self,
        info: EngineInfo | None = None,
        *,
        orion_fork: bool | None = None,
    ) -> EngineCapabilities:
        backends = info.backends if (info is not None and info.backends) else ("cuda", "hip", "cpu")
        return EngineCapabilities(
            engine=self.name,
            formats=("safetensors", "huggingface", "fp8", "awq", "gptq"),
            backends=tuple(backends),
            supports_paged_attention=True,
            supports_radix_attention=True,
            supports_flash_attn=True,
            supports_kv_quant=True,
            supported_kv_dtypes=("auto", "fp8_e5m2", "fp8_e4m3"),
            supports_speculative=True,
            supports_moe_offload=False,
            supports_moe_cache=False,
            supports_orion_env=False,
            supports_tensor_parallel=True,
            supports_no_mmap=False,
            supports_marlin=False,
            supports_wired_memory_limit=False,
            supports_openai_http=True,
            supports_kernel_probe=False,
            features=("RADIX_ATTENTION", "PAGED_ATTENTION", "FLASH_ATTN", "KV_QUANT", "SPEC_DECODE", "TENSOR_PARALLEL", "OPENAI_HTTP"),
        )

    def validate_knobs(
        self,
        plan_knobs: Mapping[str, Any],
        *,
        orion_fork: bool | None = None,
        info: EngineInfo | None = None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        knobs = _extract_plan_knobs(plan_knobs)
        supported: dict[str, Any] = {}
        unsupported: dict[str, str] = {}
        for ek, ev in _collect_orion_env_keys(knobs).items():
            unsupported[ek] = f"SGLang does not support llama.cpp patchset env var {ek}={ev!r}."

        valid_kv = {"auto", "fp8_e5m2", "fp8_e4m3"}
        valid_spec = {"eagle", "eagle3", "nextn", "standalone"}
        allowed = {
            "mem_fraction_static",
            "gpu_memory_utilization",
            "context_length",
            "ctx_size",
            "kv_cache_dtype",
            "kv_dtype",
            "speculative_algorithm",
            "speculative_draft_model_path",
            "drafter",
            "draft_model",
            "speculative_num_steps",
            "spec_draft_n_max",
            "quantization",
            "tp",
            "tensor_parallel_size",
            "max_running_requests",
            "parallel_slots",
            "disable_radix_cache",
            "host",
            "port",
            "model",
            "model_summary",
            "placement",
            "threads",
        } | _GPU_CC_META_KEYS
        gpu_cc = _extract_gpu_cc(knobs, {}, info=info)
        for k, v in knobs.items():
            kl = str(k).lower()
            if str(k).upper().startswith("ORION_") or k == "env_vars" or kl in ("stage0_hardware", "hardware"):
                continue
            if kl in _ORION_FORK_ONLY_KNOBS:
                unsupported[k] = f"SGLang does not support rooflab patchset-only knob {k}."
                continue
            if kl in ("no_mmap", "load_mode", "ngl", "n_gpu_layers", "override_tensor", "ot", "kv_bits", "num_gpu", "speculative_config"):
                unsupported[k] = f"{k} is not a native SGLang launch_server knob."
                continue
            if kl == "kv_cache_dtype":
                kv_s = str(v).strip().lower()
                if kv_s not in valid_kv:
                    unsupported[k] = f"SGLang --kv-cache-dtype expects {sorted(valid_kv)}, got {v!r}."
                    continue
                if kv_s != "auto" and gpu_cc is not None and gpu_cc < (8, 9):
                    unsupported[k] = (
                        f"SGLang FP8 KV cache ({kv_s}) requires cc >= 8.9 (Ada/Hopper); "
                        f"falling back to 'auto' on sm_{gpu_cc[0]}{gpu_cc[1]}."
                    )
                    continue
            if kl == "speculative_algorithm" and v is not None and str(v).lower() not in valid_spec:
                unsupported[k] = f"SGLang --speculative-algorithm expects {sorted(valid_spec)}, got {v!r}."
                continue
            if kl in allowed:
                supported[k] = v
            else:
                unsupported[k] = f"Unsupported SGLang knob: {k}"
        return supported, unsupported

    def _resolve_params(
        self,
        valid: Mapping[str, Any],
        m: Mapping[str, Any],
        *,
        hardware_ctx: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        mem_frac = float(valid.get("mem_fraction_static") or valid.get("gpu_memory_utilization") or 0.88)
        ctx_len = int(valid.get("context_length") or valid.get("ctx_size") or m.get("native_ctx") or 8192)
        gpu_cc = _extract_gpu_cc(hardware_ctx or valid, m)
        kv_raw = str(valid.get("kv_cache_dtype") or valid.get("kv_dtype") or "auto").strip().lower()
        if kv_raw in ("fp8", "fp8_e5m2"):
            kv_dtype = "auto" if (gpu_cc is not None and gpu_cc < (8, 9)) else "fp8_e5m2"
        elif kv_raw == "fp8_e4m3":
            kv_dtype = "auto" if (gpu_cc is not None and gpu_cc < (8, 9)) else "fp8_e4m3"
        elif kv_raw == "q8_0":
            kv_dtype = "fp8_e5m2" if (gpu_cc is not None and gpu_cc >= (8, 9)) else "auto"
        else:
            kv_dtype = "auto"
        spec_alg = valid.get("speculative_algorithm")
        draft_p = valid.get("speculative_draft_model_path") or valid.get("drafter") or valid.get("draft_model")
        if spec_alg is None and draft_p:
            spec_alg = "EAGLE"
        return {
            "mem_fraction_static": mem_frac,
            "context_length": ctx_len,
            "kv_cache_dtype": kv_dtype,
            "speculative_algorithm": _validate_no_ctrl(str(spec_alg).upper(), field="speculative_algorithm") if spec_alg else None,
            "draft_path": _validate_no_ctrl(draft_p, field="draft_path") if draft_p else None,
            "spec_steps": int(valid.get("speculative_num_steps") or valid.get("spec_draft_n_max") or 0),
            "quantization": _validate_no_ctrl(valid["quantization"], field="quantization") if valid.get("quantization") else None,
            "tp": int(valid.get("tp") or valid.get("tensor_parallel_size") or 1),
            "disable_radix": bool(valid.get("disable_radix_cache", False)),
        }

    def render_launch_argv(
        self,
        model: str | Path | Mapping[str, Any] | Any,
        plan: Mapping[str, Any] | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 30000,
        orion_fork: bool | None = None,
    ) -> list[str]:
        m = _extract_model_meta(model)
        knobs = _extract_plan_knobs(plan)
        valid, _ = self.validate_knobs(knobs)
        p = self._resolve_params(valid, m, hardware_ctx=knobs)
        model_path = _validate_no_ctrl(_strip_hf_prefix(m), field="model")
        host_val = _validate_no_ctrl(valid.get("host") or host, field="host")
        argv = [
            "python3",
            "-m",
            "sglang.launch_server",
            "--model-path",
            model_path,
            "--host",
            host_val,
            "--port",
            str(int(valid.get("port") or port)),
            "--mem-fraction-static",
            f"{p['mem_fraction_static']:.2f}",
            "--context-length",
            str(p["context_length"]),
            "--kv-cache-dtype",
            p["kv_cache_dtype"],
        ]
        if p["quantization"]:
            argv.extend(["--quantization", str(p["quantization"])])
        if p["tp"] > 1:
            argv.extend(["--tp", str(p["tp"])])
        if p["speculative_algorithm"]:
            argv.extend(["--speculative-algorithm", p["speculative_algorithm"]])
            if p["draft_path"]:
                argv.extend(["--speculative-draft-model-path", p["draft_path"]])
            if p["spec_steps"] > 0:
                argv.extend(["--speculative-num-steps", str(p["spec_steps"])])
        if p["disable_radix"]:
            argv.append("--disable-radix-cache")
        return argv

    def render_launch_cmd(
        self,
        model: str | Path | Mapping[str, Any] | Any,
        plan: Mapping[str, Any] | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 30000,
        orion_fork: bool | None = None,
    ) -> str:
        argv = self.render_launch_argv(model, plan, host=host, port=port, orion_fork=orion_fork)
        return " ".join(shlex.quote(tok) for tok in argv)

    def render_config_snippet(
        self,
        model: str | Path | Mapping[str, Any] | Any,
        plan: Mapping[str, Any] | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 30000,
        orion_fork: bool | None = None,
    ) -> str:
        m = _extract_model_meta(model)
        knobs = _extract_plan_knobs(plan)
        valid, _unsupported = self.validate_knobs(knobs)
        p = self._resolve_params(valid, m, hardware_ctx=knobs)
        cfg = {
            "engine": "sglang",
            "radix_attention": not p["disable_radix"],
            "model_path": _validate_no_ctrl(_strip_hf_prefix(m), field="model"),
            "host": _validate_no_ctrl(valid.get("host") or host, field="host"),
            "port": int(valid.get("port") or port),
            "mem_fraction_static": round(p["mem_fraction_static"], 2),
            "context_length": p["context_length"],
            "kv_cache_dtype": p["kv_cache_dtype"],
        }
        if p["speculative_algorithm"]:
            cfg["speculative_algorithm"] = p["speculative_algorithm"]
        if p["draft_path"]:
            cfg["speculative_draft_model_path"] = p["draft_path"]
        return json.dumps(cfg, indent=2, allow_nan=False) + "\n"


class OllamaAdapter:
    """Adapter for Ollama (`Modelfile` + OLLAMA_FLASH_ATTENTION / OLLAMA_KV_CACHE_TYPE)."""

    name: str = "ollama"
    display_name: str = "Ollama"

    def detect(
        self,
        *,
        which_fn: Callable[[str], str | None] | None = None,
        cmd_runner: Callable[..., Any] | None = None,
        env: Mapping[str, str] | None = None,
        system_name: str | None = None,
        orion_fork: bool | None = None,
    ) -> EngineInfo:
        which = which_fn or shutil.which
        sys_name = (system_name or platform.system()).strip().lower()
        ollama_bin = which("ollama")
        ver: str | None = None
        if ollama_bin and (cmd_runner is not None or Path(ollama_bin).is_file()):
            rc, out, err = _run_cmd_capture([ollama_bin, "--version"], cmd_runner=cmd_runner)
            lines = (out or err).strip().splitlines()
            if rc == 0 and lines:
                ver = lines[0][:120]
        backends: list[str] = []
        if sys_name == "darwin":
            backends.append("metal")
        if which("nvidia-smi") or which("nvcc"):
            backends.append("cuda")
        if which("rocminfo") or which("amd-smi"):
            backends.append("hip")
        backends.append("cpu")
        return EngineInfo(
            name=self.name,
            display_name=self.display_name,
            available=bool(ollama_bin),
            binary_path=ollama_bin,
            version=ver,
            backends=tuple(dict.fromkeys(backends)),
            orion_fork=False,
        )

    def capabilities(
        self,
        info: EngineInfo | None = None,
        *,
        orion_fork: bool | None = None,
    ) -> EngineCapabilities:
        backends = info.backends if (info is not None and info.backends) else ("cuda", "hip", "metal", "cpu")
        return EngineCapabilities(
            engine=self.name,
            formats=("gguf", "ollama"),
            backends=tuple(backends),
            supports_paged_attention=False,
            supports_radix_attention=False,
            supports_flash_attn=True,
            supports_kv_quant=True,
            supported_kv_dtypes=("f16", "q8_0", "q4_0"),
            supports_speculative=False,
            supports_moe_offload=False,
            supports_moe_cache=False,
            supports_orion_env=False,
            supports_tensor_parallel=False,
            supports_no_mmap=False,
            supports_marlin=False,
            supports_wired_memory_limit=False,
            supports_openai_http=True,
            supports_kernel_probe=False,
            features=("FLASH_ATTN", "KV_QUANT", "OPENAI_HTTP"),
        )

    def validate_knobs(
        self,
        plan_knobs: Mapping[str, Any],
        *,
        orion_fork: bool | None = None,
        info: EngineInfo | None = None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        knobs = _extract_plan_knobs(plan_knobs)
        supported: dict[str, Any] = {}
        unsupported: dict[str, str] = {}
        for ek, ev in _collect_orion_env_keys(knobs).items():
            unsupported[ek] = f"Ollama does not support rooflab patchset env var {ek}={ev!r}."

        valid_kv = {"f16", "q8_0", "q4_0"}
        allowed = {
            "num_ctx",
            "ctx_size",
            "num_gpu",
            "ngl",
            "n_gpu_layers",
            "num_thread",
            "threads",
            "flash_attn",
            "kv_dtype",
            "ollama_kv_cache_type",
            "num_parallel",
            "parallel_slots",
            "temperature",
            "host",
            "port",
            "model",
            "model_summary",
            "placement",
        }
        for k, v in knobs.items():
            kl = str(k).lower()
            if str(k).upper().startswith("ORION_") or k == "env_vars":
                continue
            if kl in _ORION_FORK_ONLY_KNOBS:
                unsupported[k] = f"Ollama does not support rooflab patchset-only knob {k}."
                continue
            if kl in ("drafter", "draft_model", "spec_draft_n_max", "speculative_config", "speculative_algorithm"):
                if v:
                    unsupported[k] = "Ollama does not support speculative draft decoding."
                continue
            if kl in ("override_tensor", "ot", "no_mmap", "load_mode", "ubatch", "no_kv_offload", "gpu_memory_utilization", "mem_fraction_static", "kv_bits"):
                unsupported[k] = f"Ollama Modelfile does not expose {k}."
                continue
            if kl in ("kv_dtype", "ollama_kv_cache_type") and str(v).lower() not in valid_kv:
                unsupported[k] = f"OLLAMA_KV_CACHE_TYPE supports {sorted(valid_kv)}, got {v!r}."
                continue
            if kl in allowed:
                supported[k] = v
            else:
                unsupported[k] = f"Unsupported Ollama knob: {k}"
        return supported, unsupported

    def _resolve_env_and_params(self, valid: Mapping[str, Any], m: Mapping[str, Any]) -> dict[str, Any]:
        ctx = int(valid.get("num_ctx") or valid.get("ctx_size") or m.get("native_ctx") or 8192)
        placement = str(valid.get("placement") or "full_gpu")
        raw_ngl = valid.get("num_gpu")
        if raw_ngl is None:
            raw_ngl = valid.get("ngl") if valid.get("ngl") is not None else valid.get("n_gpu_layers")
        num_gpu = int(raw_ngl) if raw_ngl is not None else (0 if placement == "cpu_only" else 99)
        num_thread = int(valid.get("num_thread") or valid.get("threads") or 4)
        fa = 1 if valid.get("flash_attn", True) else 0
        kv_t = str(valid.get("ollama_kv_cache_type") or valid.get("kv_dtype") or "q8_0").lower()
        if kv_t not in ("f16", "q8_0", "q4_0"):
            kv_t = "q8_0"
        num_par = int(valid.get("num_parallel") or valid.get("parallel_slots") or 1)
        return {
            "num_ctx": ctx,
            "num_gpu": num_gpu,
            "num_thread": num_thread,
            "flash_attn": fa,
            "kv_type": kv_t,
            "num_parallel": num_par,
        }

    def render_launch_argv(
        self,
        model: str | Path | Mapping[str, Any] | Any,
        plan: Mapping[str, Any] | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 11434,
        orion_fork: bool | None = None,
    ) -> list[str]:
        m = _extract_model_meta(model)
        preset = _safe_preset_name(str(m["model_name"])).lower()
        return ["ollama", "run", preset]

    def render_launch_cmd(
        self,
        model: str | Path | Mapping[str, Any] | Any,
        plan: Mapping[str, Any] | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 11434,
        orion_fork: bool | None = None,
    ) -> str:
        m = _extract_model_meta(model)
        valid, _ = self.validate_knobs(plan or {})
        p = self._resolve_env_and_params(valid, m)
        preset = _safe_preset_name(str(m["model_name"])).lower()
        env_parts = [
            f"OLLAMA_FLASH_ATTENTION={p['flash_attn']}",
            f"OLLAMA_KV_CACHE_TYPE={p['kv_type']}",
        ]
        if p["num_parallel"] > 1:
            env_parts.append(f"OLLAMA_NUM_PARALLEL={p['num_parallel']}")
        env_prefix = " ".join(env_parts)
        return (
            f"# Daemon env (apply to ollama serve process): {env_prefix} ollama serve\n"
            f"ollama create {shlex.quote(preset)} -f Modelfile && ollama run {shlex.quote(preset)}"
        )

    def render_config_snippet(
        self,
        model: str | Path | Mapping[str, Any] | Any,
        plan: Mapping[str, Any] | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 11434,
        orion_fork: bool | None = None,
    ) -> str:
        m = _extract_model_meta(model)
        valid, unsupported = self.validate_knobs(plan or {})
        p = self._resolve_env_and_params(valid, m)
        from_arg = _format_modelfile_from(m["model_arg"])
        env_parts = [
            f"OLLAMA_FLASH_ATTENTION={p['flash_attn']}",
            f"OLLAMA_KV_CACHE_TYPE={p['kv_type']}",
        ]
        if p["num_parallel"] > 1:
            env_parts.append(f"OLLAMA_NUM_PARALLEL={p['num_parallel']}")
        lines = [
            "# Ollama Modelfile generated by rooflab",
            f"FROM {from_arg}",
            f"PARAMETER num_ctx {p['num_ctx']}",
            f"PARAMETER num_gpu {p['num_gpu']}",
            f"PARAMETER num_thread {p['num_thread']}",
            "",
            "# Server daemon environment variables (set for 'ollama serve', not 'ollama run'):",
            f"# OLLAMA_FLASH_ATTENTION={p['flash_attn']}",
            f"# OLLAMA_KV_CACHE_TYPE={p['kv_type']}",
        ]
        if p["num_parallel"] > 1:
            lines.append(f"# OLLAMA_NUM_PARALLEL={p['num_parallel']}")
        lines.append(f"# Daemon command: {' '.join(env_parts)} ollama serve")
        if unsupported:
            lines.append(
                "# Rejected unsupported knobs: "
                + ", ".join(_strip_ctrl_comment(k) for k in sorted(unsupported))
            )
        return "\n".join(lines) + "\n"


class MlxAdapter:
    """Adapter for Apple Silicon MLX-LM (`mlx_lm.server`, Metal UMA, wired-memory aware)."""

    name: str = "mlx"
    display_name: str = "MLX-LM (Apple Silicon Metal UMA)"

    def detect(
        self,
        *,
        which_fn: Callable[[str], str | None] | None = None,
        cmd_runner: Callable[..., Any] | None = None,
        env: Mapping[str, str] | None = None,
        system_name: str | None = None,
        orion_fork: bool | None = None,
    ) -> EngineInfo:
        which = which_fn or shutil.which
        sys_name = (system_name or platform.system()).strip().lower()
        is_macos = sys_name == "darwin"
        mlx_bin = which("mlx_lm.server") or which("mlx_lm") if is_macos else None
        avail = bool(mlx_bin) if is_macos else False
        if is_macos and not avail and which_fn is None:
            try:
                avail = importlib.util.find_spec("mlx_lm") is not None
            except (ImportError, ValueError):
                avail = False

        wired_mb: int | None = None
        if is_macos:
            rc, out, _ = _run_cmd_capture(["sysctl", "-n", "iogpu.wired_limit_mb"], cmd_runner=cmd_runner)
            if rc == 0 and out.strip().isdigit():
                wired_mb = int(out.strip())

        backends = ("metal",) if is_macos else ()
        return EngineInfo(
            name=self.name,
            display_name=self.display_name,
            available=bool(avail and is_macos),
            binary_path=(mlx_bin or "python3 -m mlx_lm.server") if (avail and is_macos) else None,
            version=None,
            backends=backends,
            orion_fork=False,
            details={"wired_limit_mb": wired_mb, "metal_uma": is_macos},
        )

    def capabilities(
        self,
        info: EngineInfo | None = None,
        *,
        orion_fork: bool | None = None,
    ) -> EngineCapabilities:
        return EngineCapabilities(
            engine=self.name,
            formats=("mlx", "safetensors", "huggingface"),
            backends=("metal",),
            supports_paged_attention=False,
            supports_radix_attention=False,
            supports_flash_attn=True,
            supports_kv_quant=True,
            supported_kv_dtypes=("f16", "8", "4", "q8_0", "q4_0"),
            supports_speculative=True,
            supports_moe_offload=False,
            supports_moe_cache=False,
            supports_orion_env=False,
            supports_tensor_parallel=False,
            supports_no_mmap=False,
            supports_marlin=False,
            supports_wired_memory_limit=True,
            supports_openai_http=True,
            supports_kernel_probe=False,
            features=("METAL_UMA", "FLASH_ATTN", "KV_QUANT", "SPEC_DECODE", "WIRED_MEMORY_AWARENESS", "OPENAI_HTTP"),
        )

    def validate_knobs(
        self,
        plan_knobs: Mapping[str, Any],
        *,
        orion_fork: bool | None = None,
        info: EngineInfo | None = None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        knobs = _extract_plan_knobs(plan_knobs)
        supported: dict[str, Any] = {}
        unsupported: dict[str, str] = {}
        for ek, ev in _collect_orion_env_keys(knobs).items():
            unsupported[ek] = f"MLX-LM does not support rooflab patchset env var {ek}={ev!r}."

        allowed = {
            "model",
            "max_tokens",
            "kv_bits",
            "kv_dtype",
            "kv_group_size",
            "quantized_kv_start",
            "draft_model",
            "drafter",
            "num_draft_tokens",
            "spec_draft_n_max",
            "prompt_cache_bytes",
            "wired_limit_mb",
            "ctx_size",
            "host",
            "port",
            "model_summary",
            "placement",
        }
        for k, v in knobs.items():
            kl = str(k).lower()
            if str(k).upper().startswith("ORION_") or k == "env_vars":
                continue
            if kl in _ORION_FORK_ONLY_KNOBS:
                unsupported[k] = f"MLX-LM does not support rooflab patchset-only knob {k}."
                continue
            if kl in ("ngl", "n_gpu_layers", "no_mmap", "load_mode", "gpu_memory_utilization", "mem_fraction_static", "override_tensor", "ot", "num_gpu"):
                unsupported[k] = f"{k} is not applicable on Apple Silicon MLX Metal UMA."
                continue
            if kl == "kv_bits" and v is not None:
                try:
                    kb = int(v)
                    if kb not in (4, 8):
                        unsupported[k] = f"MLX --kv-bits must be 4 or 8 (or None for fp16), got {v!r}."
                        continue
                except (TypeError, ValueError):
                    unsupported[k] = f"Invalid --kv-bits value: {v!r}."
                    continue
            if kl in allowed:
                supported[k] = v
            else:
                unsupported[k] = f"Unsupported MLX-LM knob: {k}"
        return supported, unsupported

    def _resolve_mlx_opts(self, valid: Mapping[str, Any], m: Mapping[str, Any]) -> dict[str, Any]:
        max_tokens = int(valid.get("max_tokens") or min(8192, int(valid.get("ctx_size") or m.get("native_ctx") or 4096)))
        kv_bits = valid.get("kv_bits")
        if kv_bits is None:
            kvd = str(valid.get("kv_dtype") or "").lower()
            if kvd in ("q8_0", "8"):
                kv_bits = 8
            elif kvd in ("q4_0", "4"):
                kv_bits = 4
        draft = valid.get("draft_model") or valid.get("drafter")
        wired_mb = valid.get("wired_limit_mb")
        return {
            "max_tokens": max_tokens,
            "kv_bits": int(kv_bits) if kv_bits is not None else None,
            "kv_group_size": int(valid.get("kv_group_size") or 64),
            "draft_model": str(draft) if draft else None,
            "num_draft_tokens": int(valid.get("num_draft_tokens") or valid.get("spec_draft_n_max") or 0),
            "wired_limit_mb": int(wired_mb) if wired_mb is not None else None,
        }

    def render_launch_argv(
        self,
        model: str | Path | Mapping[str, Any] | Any,
        plan: Mapping[str, Any] | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
        orion_fork: bool | None = None,
    ) -> list[str]:
        m = _extract_model_meta(model)
        valid, _ = self.validate_knobs(plan or {})
        opts = self._resolve_mlx_opts(valid, m)
        model_id = _validate_no_ctrl(_strip_hf_prefix(m), field="model")
        host_val = _validate_no_ctrl(valid.get("host") or host, field="host")
        argv = [
            "mlx_lm.server",
            "--model",
            model_id,
            "--host",
            host_val,
            "--port",
            str(int(valid.get("port") or port)),
            "--max-tokens",
            str(opts["max_tokens"]),
        ]
        if opts["kv_bits"] is not None:
            argv.extend(["--kv-bits", str(opts["kv_bits"]), "--kv-group-size", str(opts["kv_group_size"])])
        if opts["draft_model"]:
            argv.extend(["--draft-model", _validate_no_ctrl(opts["draft_model"], field="draft_model")])
            if opts["num_draft_tokens"] > 0:
                argv.extend(["--num-draft-tokens", str(opts["num_draft_tokens"])])
        return argv

    def render_launch_cmd(
        self,
        model: str | Path | Mapping[str, Any] | Any,
        plan: Mapping[str, Any] | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
        orion_fork: bool | None = None,
    ) -> str:
        argv = self.render_launch_argv(model, plan, host=host, port=port, orion_fork=orion_fork)
        return " ".join(shlex.quote(tok) for tok in argv)

    def render_config_snippet(
        self,
        model: str | Path | Mapping[str, Any] | Any,
        plan: Mapping[str, Any] | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 8080,
        orion_fork: bool | None = None,
    ) -> str:
        m = _extract_model_meta(model)
        valid, unsupported = self.validate_knobs(plan or {})
        opts = self._resolve_mlx_opts(valid, m)
        model_id = _validate_no_ctrl(_strip_hf_prefix(m), field="model")
        host_val = _validate_no_ctrl(valid.get("host") or host, field="host")
        wired_note = (
            f"sudo sysctl iogpu.wired_limit_mb={opts['wired_limit_mb']}"
            if opts["wired_limit_mb"] is not None
            else "sysctl iogpu.wired_limit_mb  # advisory check only; never auto-applied"
        )
        lines = [
            "# MLX-LM Apple Silicon Metal UMA configuration",
            f"# Wired-memory awareness: {_strip_ctrl_comment(wired_note)}",
            f"model: {_yaml_quote(model_id)}",
            f"host: {_yaml_quote(host_val)}",
            f"port: {int(valid.get('port') or port)}",
            f"max_tokens: {opts['max_tokens']}",
        ]
        if opts["kv_bits"] is not None:
            lines.append(f"kv_bits: {opts['kv_bits']}")
            lines.append(f"kv_group_size: {opts['kv_group_size']}")
        if opts["draft_model"]:
            lines.append(f"draft_model: {_yaml_quote(opts['draft_model'])}")
        if unsupported:
            lines.append(
                "# Rejected unsupported knobs: "
                + ", ".join(_strip_ctrl_comment(k) for k in sorted(unsupported))
            )
        return "\n".join(lines) + "\n"


class OpenAIHttpAdapter:
    """Universal adapter for any OpenAI-compatible HTTP endpoint (TabbyAPI/ExLlamaV3, OpenVINO, TensorRT-LLM)."""

    name: str = "openai-http"
    display_name: str = "OpenAI-Compatible HTTP"

    def detect(
        self,
        *,
        which_fn: Callable[[str], str | None] | None = None,
        cmd_runner: Callable[..., Any] | None = None,
        env: Mapping[str, str] | None = None,
        system_name: str | None = None,
        orion_fork: bool | None = None,
    ) -> EngineInfo:
        which = which_fn or shutil.which
        detected_backends: list[str] = ["http"]
        if which("tabby") or which("tabbyapi"):
            detected_backends.append("exllamav3")
        if which("ovms") or which("benchmark_app"):
            detected_backends.append("openvino")
        if which("trtllm-serve") or which("trtllm-build"):
            detected_backends.append("tensorrt-llm")
        return EngineInfo(
            name=self.name,
            display_name=self.display_name,
            available=True,
            binary_path="rooflab bench-api",
            version="openai-v1",
            backends=tuple(detected_backends),
            orion_fork=False,
            details={"supported_targets": ["TabbyAPI/ExLlamaV3", "OpenVINO", "TensorRT-LLM", "generic"]},
        )

    def capabilities(
        self,
        info: EngineInfo | None = None,
        *,
        orion_fork: bool | None = None,
    ) -> EngineCapabilities:
        return EngineCapabilities(
            engine=self.name,
            formats=("openai-http", "exl3", "openvino-ir", "trt-llm", "gguf", "safetensors"),
            backends=info.backends if (info is not None and info.backends) else ("http",),
            supports_paged_attention=False,
            supports_radix_attention=False,
            supports_flash_attn=False,
            supports_kv_quant=False,
            supported_kv_dtypes=(),
            supports_speculative=False,
            supports_moe_offload=False,
            supports_moe_cache=False,
            supports_orion_env=False,
            supports_tensor_parallel=False,
            supports_no_mmap=False,
            supports_marlin=False,
            supports_wired_memory_limit=False,
            supports_openai_http=True,
            supports_kernel_probe=False,
            features=("OPENAI_HTTP", "UNIVERSAL_BENCH_API"),
        )

    def validate_knobs(
        self,
        plan_knobs: Mapping[str, Any],
        *,
        orion_fork: bool | None = None,
        info: EngineInfo | None = None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        knobs = _extract_plan_knobs(plan_knobs)
        supported: dict[str, Any] = {}
        unsupported: dict[str, str] = {}
        for ek, ev in _collect_orion_env_keys(knobs).items():
            unsupported[ek] = f"OpenAI-HTTP plane cannot control server-side patchset env var {ek}={ev!r}."

        allowed = {
            "base_url",
            "url",
            "host",
            "port",
            "model",
            "api_key_env",
            "max_tokens",
            "concurrency",
            "rounds",
            "warmup",
            "ctx_size",
            "backend_hint",
            "model_summary",
        }
        for k, v in knobs.items():
            kl = str(k).lower()
            if str(k).upper().startswith("ORION_") or k == "env_vars":
                continue
            if kl in _ORION_FORK_ONLY_KNOBS:
                unsupported[k] = f"OpenAI-HTTP generic adapter cannot pass fork-only knob {k}."
                continue
            if kl in allowed:
                supported[k] = v
            else:
                unsupported[k] = (
                    f"Server-internal knob {k!r} is outside OpenAI HTTP wire protocol; "
                    "configure it in the target server launch template."
                )
        return supported, unsupported

    def render_launch_cmd(
        self,
        model: str | Path | Mapping[str, Any] | Any,
        plan: Mapping[str, Any] | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 8000,
        orion_fork: bool | None = None,
    ) -> str:
        m = _extract_model_meta(model)
        valid, _ = self.validate_knobs(plan or {})
        eff_host = _validate_no_ctrl(valid.get("host") or host, field="host")
        eff_port = int(valid.get("port") or port)
        base_url = _validate_no_ctrl(valid.get("base_url") or valid.get("url") or f"http://{eff_host}:{eff_port}/v1", field="base_url")
        max_tokens = int(valid.get("max_tokens") or 128)
        conc = _validate_no_ctrl(valid.get("concurrency") or "1,2,4", field="concurrency")
        model_id = _validate_no_ctrl(_strip_hf_prefix(m), field="model")
        hint = str(valid.get("backend_hint") or "generic").lower()
        if hint in ("tabbyapi", "exllamav3", "exl3"):
            tpl = f"# Launch TabbyAPI / ExLlamaV3 server on {_strip_ctrl_comment(base_url)} (config.yml)"
        elif hint in ("openvino", "ovms"):
            tpl = f"# Launch OpenVINO GenAI / OVMS OpenAI server on {_strip_ctrl_comment(base_url)}"
        elif hint in ("tensorrt-llm", "trt-llm", "trtllm"):
            tpl = f"# Launch: trtllm-serve {shlex.quote(model_id)} --host {shlex.quote(eff_host)} --port {shlex.quote(str(eff_port))}"
        else:
            tpl = (
                "# Launch target OpenAI-compatible server (TabbyAPI/ExLlamaV3, OpenVINO, TensorRT-LLM) on "
                + _strip_ctrl_comment(base_url)
            )
        verify_cmd = (
            f"rooflab bench-api --url {shlex.quote(base_url)} --model {shlex.quote(model_id)} "
            f"--concurrency {shlex.quote(conc)} --max-tokens {shlex.quote(str(max_tokens))}"
        )
        return f"{tpl}\n{verify_cmd}"

    def render_config_snippet(
        self,
        model: str | Path | Mapping[str, Any] | Any,
        plan: Mapping[str, Any] | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 8000,
        orion_fork: bool | None = None,
    ) -> str:
        m = _extract_model_meta(model)
        valid, unsupported = self.validate_knobs(plan or {})
        eff_host = _validate_no_ctrl(valid.get("host") or host, field="host")
        eff_port = int(valid.get("port") or port)
        base_url = _validate_no_ctrl(valid.get("base_url") or valid.get("url") or f"http://{eff_host}:{eff_port}/v1", field="base_url")
        model_id = _validate_no_ctrl(_strip_hf_prefix(m), field="model")
        max_tokens = int(valid.get("max_tokens") or 128)
        ctx = int(valid.get("ctx_size") or m.get("native_ctx") or 8192)
        lines = [
            "# Universal OpenAI-HTTP launch & verification template",
            f"endpoint_url: {_yaml_quote(base_url)}",
            f"model: {_yaml_quote(model_id)}",
            f"max_seq_len: {ctx}",
            "# Templates by runtime:",
            f"#   TabbyAPI / ExLlamaV3 : python main.py --config config.yml  # model_name: {_strip_ctrl_comment(model_id)}",
            f"#   OpenVINO GenAI       : ovms --rest_port {shlex.quote(str(eff_port))} --source_model {shlex.quote(model_id)}",
            f"#   TensorRT-LLM         : trtllm-serve {shlex.quote(model_id)} --host {shlex.quote(eff_host)} --port {shlex.quote(str(eff_port))}",
            "# Verification command:",
            (
                f"rooflab bench-api --url {shlex.quote(base_url)} --model {shlex.quote(model_id)} "
                f"--concurrency 1,2,4 --max-tokens {shlex.quote(str(max_tokens))}"
            ),
        ]
        if unsupported:
            lines.append(
                "# Server-side only knobs (configure in runtime template): "
                + ", ".join(_strip_ctrl_comment(k) for k in sorted(unsupported))
            )
        return "\n".join(lines) + "\n"


_DECODRS_VALID_KV_DTYPES: frozenset[str] = frozenset({"f16", "q8_0", "q4_0"})
_DECODRS_VALID_BACKENDS: frozenset[str] = frozenset({"cpu", "gpu", "gpu2"})
_LLAMAMPERE_LOSSY_KV_DTYPES: frozenset[str] = frozenset({"sjkvarn4", "sjkvarn", "turbo3", "turbo4"})
_LLAMAMPERE_LOSSY_KNOBS: frozenset[str] = frozenset({"lsa", "lsa_ratio", "turbo3", "sjkvarn4", "amp_integer"})


class DecodrsAdapter:
    """Adapter for decodrs (Rust + handwritten sm_86 PTX inference engine, Apache-2.0 lingster/decodrs)."""

    name: str = "decodrs"
    display_name: str = "decodrs (Rust + sm_86 PTX)"

    def detect(
        self,
        *,
        which_fn: Callable[[str], str | None] | None = None,
        cmd_runner: Callable[..., Any] | None = None,
        env: Mapping[str, str] | None = None,
        system_name: str | None = None,
        orion_fork: bool | None = None,
    ) -> EngineInfo:
        which = which_fn or shutil.which
        srv_bin = which("decodrs-server") or which("decodrs")
        version_str: str | None = None
        backends: tuple[str, ...] = ("cuda", "cpu")
        if srv_bin:
            rc, out, err = _run_cmd_capture([srv_bin, "--version"], cmd_runner=cmd_runner)
            txt = (out + "\n" + err).strip()
            if rc == 0 and txt:
                version_str = txt.splitlines()[0].strip()
        return EngineInfo(
            name=self.name,
            display_name=self.display_name,
            available=bool(srv_bin),
            binary_path=srv_bin,
            version=version_str,
            backends=backends if srv_bin else (),
            orion_fork=False,
            details={"decodrs_server": srv_bin, "target_arch": "sm_86"},
        )

    def capabilities(
        self,
        info: EngineInfo | None = None,
        *,
        orion_fork: bool | None = None,
    ) -> EngineCapabilities:
        backends = info.backends if (info is not None and info.backends) else ("cuda", "cpu")
        return EngineCapabilities(
            engine=self.name,
            formats=("gguf",),
            backends=tuple(backends),
            supports_paged_attention=False,
            supports_radix_attention=False,
            supports_flash_attn=True,
            supports_kv_quant=True,
            supported_kv_dtypes=("f16", "q8_0", "q4_0"),
            supports_speculative=True,
            supports_moe_offload=True,
            supports_moe_cache=True,
            supports_orion_env=False,
            supports_tensor_parallel=False,
            supports_no_mmap=False,
            supports_marlin=False,
            supports_wired_memory_limit=False,
            supports_openai_http=True,
            supports_kernel_probe=False,
            features=("SM86_PTX", "FLASH_ATTN", "KV_QUANT", "SPEC_DECODE", "EXPERT_CACHE", "OPENAI_HTTP"),
        )

    def validate_knobs(
        self,
        plan_knobs: Mapping[str, Any],
        *,
        orion_fork: bool | None = None,
        info: EngineInfo | None = None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        knobs = _extract_plan_knobs(plan_knobs)
        supported: dict[str, Any] = {}
        unsupported: dict[str, str] = {}
        for ek, ev in _collect_orion_env_keys(knobs).items():
            unsupported[ek] = f"decodrs rejects llama.cpp/Orion fork env var {ek}={ev!r}."

        allowed = {
            "ctx_size",
            "c",
            "parallel",
            "parallel_slots",
            "np",
            "kv_dtype",
            "cache_type_k",
            "cache_type_v",
            "backend",
            "spec_type",
            "dflash_model",
            "expert_cache",
            "gemma4_mode",
            "host",
            "port",
            "model",
            "model_summary",
            "mock",
        }
        for k, v in knobs.items():
            kl = str(k).lower()
            if str(k).upper().startswith("ORION_") or k == "env_vars":
                continue
            if kl in _ORION_FORK_ONLY_KNOBS:
                unsupported[k] = f"decodrs does not support Orion llama.cpp knob {k}."
                continue
            if kl in ("kv_dtype", "cache_type_k", "cache_type_v"):
                kvd = str(v or "").strip().lower()
                if kvd not in _DECODRS_VALID_KV_DTYPES:
                    unsupported[k] = f"decodrs {k} expects one of {sorted(_DECODRS_VALID_KV_DTYPES)}, got {v!r}."
                else:
                    supported[k] = kvd
                continue
            if kl == "backend":
                bk = str(v or "").strip().lower()
                if bk not in _DECODRS_VALID_BACKENDS:
                    unsupported[k] = f"decodrs backend expects one of {sorted(_DECODRS_VALID_BACKENDS)}, got {v!r}."
                else:
                    supported[k] = bk
                continue
            if kl in allowed:
                supported[k] = v
            else:
                unsupported[k] = f"Knob {k!r} is not supported by decodrs-server CLI."
        return supported, unsupported

    def render_launch_cmd(
        self,
        model: str | Path | Mapping[str, Any] | Any,
        plan: Mapping[str, Any] | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 8082,
        orion_fork: bool | None = None,
    ) -> str:
        m = _extract_model_meta(model)
        valid, _ = self.validate_knobs(plan or {})
        eff_host = _validate_no_ctrl(valid.get("host") or host, field="host")
        eff_port = int(valid.get("port") or port)
        ctx = int(valid.get("ctx_size") or valid.get("c") or m.get("native_ctx") or 8192)
        np_val = int(valid.get("parallel") or valid.get("parallel_slots") or valid.get("np") or 1)
        backend = str(valid.get("backend") or "gpu")
        kv_k = str(valid.get("cache_type_k") or valid.get("kv_dtype") or "f16")
        kv_v = str(valid.get("cache_type_v") or valid.get("kv_dtype") or "f16")

        env_parts: list[str] = []
        if valid.get("dflash_model"):
            env_parts.append(f"DECODRS_Q4_DFLASH={shlex.quote(_validate_no_ctrl(valid['dflash_model'], field='dflash_model'))}")
        if valid.get("expert_cache"):
            env_parts.append(f"DECODRS_Q4_EXPERT_CACHE={shlex.quote(_validate_no_ctrl(valid['expert_cache'], field='expert_cache'))}")
        if valid.get("gemma4_mode"):
            env_parts.append(f"DECODRS_GEMMA4_MODE={shlex.quote(_validate_no_ctrl(valid['gemma4_mode'], field='gemma4_mode'))}")

        cmd_parts = [
            "decodrs-server",
            "-m",
            shlex.quote(_validate_no_ctrl(m["model_arg"], field="model")),
            "--backend",
            shlex.quote(backend),
            "--host",
            shlex.quote(eff_host),
            "--port",
            shlex.quote(str(eff_port)),
            "-c",
            shlex.quote(str(ctx)),
            "-np",
            shlex.quote(str(np_val)),
            "-ctk",
            shlex.quote(kv_k),
            "-ctv",
            shlex.quote(kv_v),
        ]
        if valid.get("spec_type"):
            cmd_parts.extend(["--spec-type", shlex.quote(_validate_no_ctrl(valid["spec_type"], field="spec_type"))])
        if valid.get("mock"):
            cmd_parts.append("--mock")
        prefix = (" ".join(env_parts) + " ") if env_parts else ""
        return prefix + " ".join(cmd_parts)

    def render_config_snippet(
        self,
        model: str | Path | Mapping[str, Any] | Any,
        plan: Mapping[str, Any] | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 8082,
        orion_fork: bool | None = None,
    ) -> str:
        m = _extract_model_meta(model)
        valid, unsupported = self.validate_knobs(plan or {})
        eff_host = _validate_no_ctrl(valid.get("host") or host, field="host")
        eff_port = int(valid.get("port") or port)
        lines = [
            "# decodrs-server (Rust + sm_86 PTX) launch template",
            f"engine: {_yaml_quote(self.name)}",
            f"model: {_yaml_quote(m['model_arg'])}",
            f"endpoint_url: {_yaml_quote(f'http://{eff_host}:{eff_port}/v1')}",
            f"launch_cmd: {_yaml_quote(self.render_launch_cmd(model, plan, host=eff_host, port=eff_port))}",
        ]
        if unsupported:
            lines.append(
                "# Ignored unsupported knobs: "
                + ", ".join(_strip_ctrl_comment(k) for k in sorted(unsupported))
            )
        return "\n".join(lines) + "\n"


class LlamAmpereAdapter:
    """Adapter for JakeATX/llamAmpere (MIT) with lossless-first TVD=0 guardrails."""

    name: str = "llamampere"
    display_name: str = "llamAmpere (Ampere sm_86 llama.cpp fork)"

    def detect(
        self,
        *,
        which_fn: Callable[[str], str | None] | None = None,
        cmd_runner: Callable[..., Any] | None = None,
        env: Mapping[str, str] | None = None,
        system_name: str | None = None,
        orion_fork: bool | None = None,
    ) -> EngineInfo:
        which = which_fn or shutil.which
        srv_bin = which("llamampere-server") or which("llama-ampere-server")
        version_str: str | None = None
        if srv_bin:
            rc, out, err = _run_cmd_capture([srv_bin, "--version"], cmd_runner=cmd_runner)
            txt = (out + "\n" + err).strip()
            if rc == 0 and txt:
                version_str = txt.splitlines()[0].strip()
        return EngineInfo(
            name=self.name,
            display_name=self.display_name,
            available=bool(srv_bin),
            binary_path=srv_bin,
            version=version_str,
            backends=("cuda", "cpu") if srv_bin else (),
            orion_fork=False,
            details={"llamampere_server": srv_bin, "lossless_default": True},
        )

    def capabilities(
        self,
        info: EngineInfo | None = None,
        *,
        orion_fork: bool | None = None,
    ) -> EngineCapabilities:
        backends = info.backends if (info is not None and info.backends) else ("cuda", "cpu")
        return EngineCapabilities(
            engine=self.name,
            formats=("gguf",),
            backends=tuple(backends),
            supports_paged_attention=False,
            supports_radix_attention=False,
            supports_flash_attn=True,
            supports_kv_quant=True,
            supported_kv_dtypes=("f16", "bf16", "q8_0", "q4_0"),
            supports_speculative=True,
            supports_moe_offload=True,
            supports_moe_cache=False,
            supports_orion_env=False,
            supports_tensor_parallel=False,
            supports_no_mmap=True,
            supports_marlin=False,
            supports_wired_memory_limit=False,
            supports_openai_http=True,
            supports_kernel_probe=True,
            features=("FLASH_ATTN", "KV_QUANT", "SPEC_DECODE", "GPU_LOGIT_FILTER", "DFLASH_VRAM_FIX", "LOSSY_KV_GUARD"),
        )

    def validate_knobs(
        self,
        plan_knobs: Mapping[str, Any],
        *,
        orion_fork: bool | None = None,
        info: EngineInfo | None = None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        knobs = _extract_plan_knobs(plan_knobs)
        allow_lossy = bool(knobs.get("allow_lossy_kv", False))
        supported: dict[str, Any] = {}
        unsupported: dict[str, str] = {}
        for ek, ev in _collect_orion_env_keys(knobs).items():
            unsupported[ek] = f"llamAmpere rejects Orion-only env var {ek}={ev!r}."

        allowed = {
            "ctx_size",
            "c",
            "ngl",
            "n_gpu_layers",
            "parallel",
            "parallel_slots",
            "flash_attn",
            "fa",
            "kv_dtype",
            "cache_type_k",
            "cache_type_v",
            "no_mmap",
            "gpu_logit_filter",
            "dflash2_plan_slots",
            "drafter",
            "draft_model",
            "draft_max",
            "allow_lossy_kv",
            "host",
            "port",
            "model",
            "model_summary",
        }
        for k, v in knobs.items():
            kl = str(k).lower()
            if str(k).upper().startswith("ORION_") or k == "env_vars":
                continue
            if kl in _ORION_FORK_ONLY_KNOBS:
                unsupported[k] = f"llamAmpere does not support Orion fork-only knob {k}."
                continue
            if kl in _LLAMAMPERE_LOSSY_KNOBS and not allow_lossy:
                unsupported[k] = (
                    f"Lossy llamAmpere knob {k!r} rejected by default TVD=0 lossless policy "
                    "(pass allow_lossy_kv=True only for explicit lossy experiments)."
                )
                continue
            if kl in ("kv_dtype", "cache_type_k", "cache_type_v"):
                kvd = str(v or "").strip().lower()
                if kvd in _LLAMAMPERE_LOSSY_KV_DTYPES and not allow_lossy:
                    unsupported[k] = (
                        f"Lossy KV dtype {kvd!r} (SJ-KVaRN/Turbo3) rejected by default TVD=0 policy."
                    )
                elif kvd not in _LLAMACPP_VALID_KV_DTYPES and not (allow_lossy and kvd in _LLAMAMPERE_LOSSY_KV_DTYPES):
                    unsupported[k] = f"llamAmpere {k} expects lossless KV dtype in {sorted(_LLAMACPP_VALID_KV_DTYPES)}, got {v!r}."
                else:
                    supported[k] = kvd
                continue
            if kl in allowed:
                supported[k] = v
            else:
                unsupported[k] = f"Knob {k!r} is not supported by llamAmpere adapter."
        return supported, unsupported

    def render_launch_cmd(
        self,
        model: str | Path | Mapping[str, Any] | Any,
        plan: Mapping[str, Any] | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 8081,
        orion_fork: bool | None = None,
    ) -> str:
        m = _extract_model_meta(model)
        valid, _ = self.validate_knobs(plan or {})
        eff_host = _validate_no_ctrl(valid.get("host") or host, field="host")
        eff_port = int(valid.get("port") or port)
        ctx = int(valid.get("ctx_size") or valid.get("c") or m.get("native_ctx") or 8192)
        ngl = int(valid.get("ngl") if valid.get("ngl") is not None else (valid.get("n_gpu_layers") if valid.get("n_gpu_layers") is not None else 999))
        np_val = int(valid.get("parallel") or valid.get("parallel_slots") or 1)
        kv_k = str(valid.get("cache_type_k") or valid.get("kv_dtype") or "f16")
        kv_v = str(valid.get("cache_type_v") or valid.get("kv_dtype") or "f16")

        env_parts = [
            f"LLAMA_GPU_LOGIT_FILTER={1 if valid.get('gpu_logit_filter', True) else 0}",
        ]
        if valid.get("dflash2_plan_slots"):
            env_parts.append("LLAMA_DFLASH2_PLAN_SLOTS=1")

        cmd_parts = [
            "llamampere-server",
            "-m",
            shlex.quote(_validate_no_ctrl(m["model_arg"], field="model")),
            "--host",
            shlex.quote(eff_host),
            "--port",
            shlex.quote(str(eff_port)),
            "-ngl",
            shlex.quote(str(ngl)),
            "-c",
            shlex.quote(str(ctx)),
            "-np",
            shlex.quote(str(np_val)),
            "-fa",
            "on",
            "-ctk",
            shlex.quote(kv_k),
            "-ctv",
            shlex.quote(kv_v),
        ]
        if valid.get("no_mmap", True):
            cmd_parts.append("--no-mmap")
        draft = valid.get("draft_model") or valid.get("drafter")
        if draft:
            cmd_parts.extend(["-md", shlex.quote(_validate_no_ctrl(draft, field="draft_model"))])
            if valid.get("draft_max"):
                cmd_parts.extend(["--draft-max", shlex.quote(str(int(valid["draft_max"])))])
        return " ".join(env_parts) + " " + " ".join(cmd_parts)

    def render_config_snippet(
        self,
        model: str | Path | Mapping[str, Any] | Any,
        plan: Mapping[str, Any] | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 8081,
        orion_fork: bool | None = None,
    ) -> str:
        m = _extract_model_meta(model)
        valid, unsupported = self.validate_knobs(plan or {})
        eff_host = _validate_no_ctrl(valid.get("host") or host, field="host")
        eff_port = int(valid.get("port") or port)
        lines = [
            "# llamAmpere (lossless sm_86 subset) launch template",
            f"engine: {_yaml_quote(self.name)}",
            f"model: {_yaml_quote(m['model_arg'])}",
            f"endpoint_url: {_yaml_quote(f'http://{eff_host}:{eff_port}/v1')}",
            f"launch_cmd: {_yaml_quote(self.render_launch_cmd(model, plan, host=eff_host, port=eff_port))}",
        ]
        if unsupported:
            lines.append(
                "# Rejected or unsupported knobs: "
                + ", ".join(_strip_ctrl_comment(k) for k in sorted(unsupported))
            )
        return "\n".join(lines) + "\n"


_ADAPTER_CLASSES: dict[str, type[Any]] = {
    "llamacpp": LlamaCppAdapter,
    "vllm": VllmAdapter,
    "sglang": SglangAdapter,
    "ollama": OllamaAdapter,
    "mlx": MlxAdapter,
    "openai-http": OpenAIHttpAdapter,
    "decodrs": DecodrsAdapter,
    "llamampere": LlamAmpereAdapter,
}


def list_engine_adapters() -> list[str]:
    """Return canonical registered engine adapter names."""
    return list(ENGINE_NAMES)


def get_engine_adapter(name: str, *, orion_fork: bool | None = None) -> EngineAdapter:
    """Resolve an EngineAdapter instance by canonical name or alias."""
    key = str(name or "").strip().lower()
    if key not in ENGINE_ADAPTER_ALIASES:
        raise ValueError(
            f"Unknown engine adapter {name!r}. Available: {', '.join(ENGINE_NAMES)}"
        )
    canon, alias_fork = ENGINE_ADAPTER_ALIASES[key]
    if canon == "llamacpp":
        eff_fork = bool(orion_fork) if orion_fork is not None else alias_fork
        return LlamaCppAdapter(orion_fork=eff_fork)
    return _ADAPTER_CLASSES[canon]()


def detect_available_engines(
    *,
    which_fn: Callable[[str], str | None] | None = None,
    cmd_runner: Callable[..., Any] | None = None,
    env: Mapping[str, str] | None = None,
    system_name: str | None = None,
) -> list[EngineInfo]:
    """Detect all 6 engine adapters on the current host and return EngineInfo objects."""
    results: list[EngineInfo] = []
    for name in ENGINE_NAMES:
        adapter = get_engine_adapter(name)
        results.append(
            adapter.detect(
                which_fn=which_fn,
                cmd_runner=cmd_runner,
                env=env,
                system_name=system_name,
            )
        )
    return results


def recommend_engine_for_model(
    model: str | Path | Mapping[str, Any] | Any,
    *,
    preferred_engine: str = "auto",
    topology_class: str | None = None,
    which_fn: Callable[[str], str | None] | None = None,
    cmd_runner: Callable[..., Any] | None = None,
    system_name: str | None = None,
    orion_fork: bool | None = None,
) -> tuple[EngineAdapter, EngineInfo]:
    """Select the best EngineAdapter for a model format + host topology."""
    pref = str(preferred_engine or "auto").strip().lower()
    if pref != "auto":
        adapter = get_engine_adapter(pref, orion_fork=orion_fork)
        info = adapter.detect(
            which_fn=which_fn,
            cmd_runner=cmd_runner,
            system_name=system_name,
            orion_fork=orion_fork,
        )
        return adapter, info

    m = _extract_model_meta(model)
    detected = {
        info.name: info
        for info in detect_available_engines(
            which_fn=which_fn,
            cmd_runner=cmd_runner,
            system_name=system_name,
        )
    }
    sys_name = (system_name or platform.system()).strip().lower()
    is_apple = (topology_class == "uma_apple_metal") or (sys_name == "darwin")
    if m.get("is_gguf"):
        priority = ["llamacpp", "ollama", "vllm", "openai-http"]
    elif is_apple:
        priority = ["mlx", "llamacpp", "ollama", "openai-http"]
    else:
        priority = ["vllm", "sglang", "llamacpp", "ollama", "openai-http"]

    for ename in priority:
        info = detected.get(ename)
        if info is not None and info.available:
            return get_engine_adapter(ename, orion_fork=orion_fork), info

    fallback = "llamacpp" if m.get("is_gguf") else ("mlx" if is_apple else "openai-http")
    adapter = get_engine_adapter(fallback, orion_fork=orion_fork)
    return adapter, detected[adapter.name]
