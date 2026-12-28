"""Privacy-scrubbed community hardware submission URL builder & Hardware Matrix renderer.

Pure Python >= 3.10 standard library (zero numpy, zero network calls, zero em/en-dashes).
Produces 1-click prefilled GitHub Hardware Profile issue URLs matching
`.github/ISSUE_TEMPLATE/hardware_profile.yml` with GPU UUIDs, usernames, local paths,
and private IPv4 addresses scrubbed by construction.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

__all__ = [
    "DEFAULT_SUBMISSION_REPO",
    "build_hardware_submission_url",
    "render_hardware_matrix_markdown",
    "sanitize_probe_receipt",
]

DEFAULT_SUBMISSION_REPO = "scientist42-lab/rooflab"

_REPO_SLUG_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_GPU_UUID_RE = re.compile(r"GPU-[0-9a-fA-F-]{8,}", re.IGNORECASE)
_POSIX_HOME_RE = re.compile(r"/(?:home|Users)/[^\s/\"'`,;)]+(?:/[^\s\"'`,;)]*)?")
_WIN_USER_RE = re.compile(r"[A-Za-z]:\\Users\\[^\s\\\"'`,;)]+(?:\\[^\s\"'`,;)]*)?")
_PRIVATE_IP_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    r"|192\.168\.\d{1,3}\.\d{1,3}"
    r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
)

_SENSITIVE_KEYS = frozenset(
    {
        "uuid",
        "gpu_uuid",
        "serial",
        "serial_number",
        "hostname",
        "host_name",
        "node",
        "machine_id",
        "username",
        "user",
        "home",
        "ip",
        "ip_address",
        "mac",
        "mac_address",
    }
)

_PATH_KEYS = frozenset(
    {
        "binary",
        "llama_bench",
        "test_backend_ops",
        "model_path",
        "out_path",
        "probe_binary",
    }
)


def _clean_text(raw: Any) -> str:
    s = str(raw or "").replace("\u2014", "-").replace("\u2013", "-")
    s = _GPU_UUID_RE.sub("<redacted-gpu-uuid>", s)
    s = _PRIVATE_IP_RE.sub("<private-ip>", s)

    def _scrub_posix(match: re.Match[str]) -> str:
        tail = match.group(0).rstrip("/").rsplit("/", 1)[-1]
        return f"<path>/{tail}" if tail else "<path>"

    def _scrub_win(match: re.Match[str]) -> str:
        tail = match.group(0).rstrip("\\").rsplit("\\", 1)[-1]
        return f"<path>/{tail}" if tail else "<path>"

    s = _POSIX_HOME_RE.sub(_scrub_posix, s)
    s = _WIN_USER_RE.sub(_scrub_win, s)
    return s


def _sanitize_value(val: Any, *, key_name: str = "") -> Any:
    if val is None or isinstance(val, bool):
        return val
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, str):
        cleaned = _clean_text(val)
        if key_name in _PATH_KEYS and ("/" in cleaned or "\\" in cleaned):
            leaf = cleaned.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
            return leaf or "<binary>"
        return cleaned
    if isinstance(val, Mapping):
        out: dict[str, Any] = {}
        for k, v in val.items():
            ks = str(k)
            if ks.lower() in _SENSITIVE_KEYS:
                continue
            out[ks] = _sanitize_value(v, key_name=ks.lower())
        return out
    if isinstance(val, (list, tuple)):
        return [_sanitize_value(item, key_name=key_name) for item in val]
    return _clean_text(val)


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def sanitize_probe_receipt(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return a deep privacy-scrubbed copy of a probe report with a SHA-256 fingerprint."""
    from . import __version__

    cleaned = _sanitize_value(dict(payload))
    if not isinstance(cleaned, dict):
        cleaned = {}
    cleaned["rooflab_version"] = __version__
    cleaned.pop("receipt_fingerprint", None)
    canon = json.dumps(cleaned, sort_keys=True, ensure_ascii=True, allow_nan=False)
    cleaned["receipt_fingerprint"] = hashlib.sha256(canon.encode("utf-8")).hexdigest()[:12]
    return cleaned


def _pick_primary_gpu(receipt: Mapping[str, Any]) -> dict[str, Any]:
    host = receipt.get("detected_host")
    if isinstance(host, Mapping):
        gpus = [g for g in (host.get("gpus") or []) if isinstance(g, Mapping)]
        if gpus:
            return dict(
                max(
                    gpus,
                    key=lambda g: (
                        0 if g.get("is_uma") else 1,
                        _to_float(g.get("vram_total_mib")) or 0.0,
                    ),
                )
            )
    gdev = receipt.get("gpu_device")
    if isinstance(gdev, Mapping) and gdev:
        return dict(gdev)
    gpus_top = [g for g in (receipt.get("gpus") or []) if isinstance(g, Mapping)]
    if gpus_top:
        return dict(
            max(
                gpus_top,
                key=lambda g: (
                    0 if g.get("is_uma") else 1,
                    _to_float(g.get("vram_total_mib")) or 0.0,
                ),
            )
        )
    return {}


def _classify_platform(receipt: Mapping[str, Any], gpu: Mapping[str, Any]) -> str:
    host = receipt.get("detected_host") if isinstance(receipt.get("detected_host"), Mapping) else receipt
    system = str(host.get("system") or (receipt.get("host_meta") or {}).get("os") or "").lower()
    vendor = str(gpu.get("vendor") or "").lower()
    name = str(gpu.get("name") or "").lower()
    arch = str(gpu.get("arch") or "").lower()
    is_uma = bool(gpu.get("is_uma") or gpu.get("integrated"))
    vram_mib = _to_float(gpu.get("vram_total_mib") or gpu.get("total_vram_mib"))

    if "apple" in vendor or "apple" in name or system == "darwin":
        return "Apple Silicon (Metal / MLX)"
    if "amd" in vendor or "radeon" in name or arch.startswith("gfx"):
        return "AMD Unified Memory / APU (ROCm HIP / Vulkan RADV)"
    if "nvidia" in vendor or "geforce" in name or "rtx" in name or "quadro" in name or arch.startswith("sm_"):
        if (not is_uma) and vram_mib is not None and 0.0 < vram_mib <= 8704.0:
            return "Low-VRAM Hybrid Laptop (4-8 GiB dGPU + DDR4/DDR5)"
        return "NVIDIA Discrete GPU (CUDA / Tensor Cores)"
    return "CPU-Only Server / Workstation"


def _build_specs_summary(receipt: Mapping[str, Any], gpu: Mapping[str, Any]) -> tuple[str, str]:
    host = receipt.get("detected_host") if isinstance(receipt.get("detected_host"), Mapping) else receipt
    hmeta = receipt.get("host_meta") if isinstance(receipt.get("host_meta"), Mapping) else {}
    gpu_name = str(gpu.get("name") or "").strip()
    cpu_model = str(host.get("cpu_model") or hmeta.get("cpu_model") or "").strip()
    vram_mib = _to_float(gpu.get("vram_total_mib") or gpu.get("total_vram_mib"))
    gtt_mib = _to_float(gpu.get("gtt_total_mib"))
    ram_mib = _to_float(host.get("ram_total_mib") or hmeta.get("ram_total_mib"))
    os_plat = str(host.get("platform") or hmeta.get("platform") or host.get("system") or "unknown")
    arch = str(gpu.get("arch") or "").strip()

    if gpu_name and vram_mib is not None:
        hw_label = f"{gpu_name} ({round(vram_mib / 1024.0)} GiB)"
    elif gpu_name:
        hw_label = gpu_name
    elif cpu_model:
        hw_label = cpu_model
    else:
        hw_label = "Unknown Host"

    vram_line = (
        f"{vram_mib:.0f} MiB ({vram_mib / 1024.0:.1f} GiB)"
        if vram_mib is not None
        else "n/a"
    )
    if gtt_mib is not None:
        vram_line += f" / GTT {gtt_mib:.0f} MiB"
    ram_line = f"{ram_mib:.0f} MiB ({ram_mib / 1024.0:.1f} GiB)" if ram_mib is not None else "n/a"
    pcie_gen = gpu.get("pcie_gen")
    pcie_w = gpu.get("pcie_width")
    pcie_s = f"Gen{pcie_gen} x{pcie_w}" if (pcie_gen and pcie_w) else "n/a"
    arch_s = arch or "n/a"

    spec_lines = [
        f"- OS & kernel: {os_plat}",
        f"- GPU / arch: {gpu_name or 'CPU-only'} ({arch_s}) | PCIe: {pcie_s}",
        f"- CPU: {cpu_model or 'unknown'} ({host.get('physical_cores') or hmeta.get('physical_cores') or '?'} cores)",
        f"- VRAM / Unified memory: {vram_line}",
        f"- System RAM: {ram_line}",
        f"- rooflab version / receipt fingerprint: {receipt.get('rooflab_version', '?')} / {receipt.get('receipt_fingerprint', '?')}",
    ]
    return hw_label, "\n".join(spec_lines)


def build_hardware_submission_url(
    payload: Mapping[str, Any],
    *,
    repo: str = DEFAULT_SUBMISSION_REPO,
    max_url_len: int = 7500,
) -> dict[str, Any]:
    """Build a 1-click prefilled GitHub Hardware Profile submission URL from a probe report."""
    repo_clean = str(repo or "").strip()
    if not _REPO_SLUG_RE.fullmatch(repo_clean):
        raise ValueError(f"Invalid GitHub repo slug: {repo!r} (expected 'owner/repo')")

    receipt = sanitize_probe_receipt(payload)
    gpu = _pick_primary_gpu(receipt)
    platform = _classify_platform(receipt, gpu)
    hw_name, specs = _build_specs_summary(receipt, gpu)
    title = f"[Hardware Profile]: {hw_name}"
    base_url = f"https://github.com/{repo_clean}/issues/new"

    def _encode(json_text: str) -> str:
        params = {
            "template": "hardware_profile.yml",
            "title": title,
            "hardware_name": hw_name,
            "platform": platform,
            "specs": specs,
            "silicon_json": json_text,
        }
        return f"{base_url}?{urlencode(params)}"

    pretty_json = json.dumps(receipt, indent=2, ensure_ascii=True, allow_nan=False)
    url = _encode(pretty_json)
    truncated = False

    if len(url) > max_url_len:
        compact_json = json.dumps(receipt, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
        url = _encode(compact_json)

    if len(url) > max_url_len:
        host = receipt.get("detected_host") if isinstance(receipt.get("detected_host"), Mapping) else {}
        slim = {
            "rooflab_version": receipt.get("rooflab_version"),
            "receipt_fingerprint": receipt.get("receipt_fingerprint"),
            "primary_gpu": gpu,
            "cpu_model": host.get("cpu_model"),
            "physical_cores": host.get("physical_cores"),
            "ram_total_mib": host.get("ram_total_mib"),
            "system": host.get("system"),
            "facts": receipt.get("facts") if isinstance(receipt.get("facts"), Mapping) else None,
            "note": "Full JSON truncated for URL length; attach --out file if needed.",
        }
        slim_clean = {k: v for k, v in slim.items() if v is not None}
        url = _encode(json.dumps(slim_clean, separators=(",", ":"), ensure_ascii=True, allow_nan=False))
        truncated = True

    return {
        "url": url,
        "title": title,
        "hardware_name": hw_name,
        "platform": platform,
        "specs": specs,
        "sanitized_receipt": receipt,
        "truncated_json": truncated,
        "url_length": len(url),
    }


def _collect_bundle_entries(bundles_dir: Path) -> list[dict[str, Any]]:
    """Extract Hardware Matrix rows from checked-in `bundles/*.json` artifacts."""
    if not bundles_dir.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    for path in sorted(bundles_dir.glob("*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(raw, Mapping):
            continue
        schema = str(raw.get("schema_version") or "")
        if schema not in ("rooflab_bundle_v1", "atlas_bundle_v1"):
            continue
        prov = raw.get("provenance") if isinstance(raw.get("provenance"), Mapping) else {}
        pgpu = prov.get("primary_gpu") if isinstance(prov.get("primary_gpu"), Mapping) else {}
        rec_map = raw.get("records") if schema == "rooflab_bundle_v1" else raw.get("probes")
        if not isinstance(rec_map, Mapping):
            continue

        metrics_by_name: dict[str, float] = {}
        for rec in rec_map.values():
            if not isinstance(rec, Mapping):
                continue
            for m in rec.get("metrics") or []:
                if not isinstance(m, Mapping):
                    continue
                mname = str(m.get("name") or "")
                mval = _to_float(m.get("value"))
                if mname and mval is not None and mname not in metrics_by_name:
                    metrics_by_name[mname] = mval

        bw = metrics_by_name.get("silicon.gpu_bw_gbps") or metrics_by_name.get("dram.bw_128mib_cached")
        if bw is None or bw <= 0.0:
            continue
        hw_name = str(
            pgpu.get("name")
            or prov.get("hardware_label")
            or prov.get("board_product")
            or raw.get("bundle_id")
            or path.stem
        )
        arch = str(pgpu.get("arch") or "")
        if not arch:
            m_arch = re.search(
                r"\b(sm_\d+|gfx\d+|apple-m\d+|metal)\b",
                hw_name + " " + str(prov.get("platform") or ""),
                re.IGNORECASE,
            )
            arch = m_arch.group(1).lower() if m_arch else "-"
        sm_cnt = metrics_by_name.get("silicon.sm_count")
        vram_mib = metrics_by_name.get("silicon.vram_mib") or _to_float(pgpu.get("vram_total_mib"))
        l2_mib = metrics_by_name.get("silicon.l2_mib")
        mem_parts: list[str] = []
        if vram_mib is not None and vram_mib > 0:
            mem_parts.append(f"{vram_mib / 1024.0:.1f} GiB" + (" UMA" if pgpu.get("is_uma") else ""))
        if l2_mib is not None and l2_mib > 0:
            mem_parts.append(f"L2 {l2_mib:.0f} MiB")
        rows.append(
            {
                "hardware": _clean_text(hw_name),
                "arch": _clean_text(arch),
                "compute_units": f"{int(sm_cnt)} SMs" if sm_cnt is not None and sm_cnt > 0 else "-",
                "memory": " / ".join(mem_parts) if mem_parts else "-",
                "gpu_bw_gbps": float(bw),
                "pcie_d2h_gbps": metrics_by_name.get("silicon.pcie_d2h_gbps"),
                "source": f"bundles/{path.name}",
            }
        )
    return rows


def _collect_profile_entries(profiles_dir: Path, *, bundles_dir: Path | None = None) -> list[dict[str, Any]]:
    from .dag_solver import SiliconModel

    scan_paths = sorted(profiles_dir.glob("*.json"))
    community_dir = profiles_dir / "community"
    if community_dir.is_dir():
        scan_paths.extend(sorted(community_dir.glob("*.json")))

    rows: list[dict[str, Any]] = []
    for path in scan_paths:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(raw, Mapping):
            continue
        rel_src = path.relative_to(profiles_dir).as_posix()

        if str(raw.get("atlas_type") or "").startswith("cuda_layer_probe_v3_"):
            profs = raw.get("profiles") or {}
            dev_map = ((raw.get("gpu") or {}).get("devices") or {}) if isinstance(raw.get("gpu"), Mapping) else {}
            for arch_key, prof in sorted(profs.items()):
                if not isinstance(prof, Mapping):
                    continue
                pv = prof.get("probe_vector") or {}
                if not isinstance(pv, Mapping):
                    continue
                bw = _to_float(pv.get("vram_stream_gbps"))
                if bw is None or bw <= 0.0:
                    continue
                dev_info = dev_map.get(arch_key) if isinstance(dev_map, Mapping) else {}
                gpu_name = str(
                    pv.get("gpu_name")
                    or (dev_info.get("name") if isinstance(dev_info, Mapping) else None)
                    or arch_key
                )
                sm_cnt = pv.get("sm_count")
                l2_mb = _to_float(pv.get("l2_hw_mb") or pv.get("L2_cliff_mb"))
                pcie = _to_float(pv.get("pcie_d2h_gbps"))
                rows.append(
                    {
                        "hardware": _clean_text(gpu_name),
                        "arch": _clean_text(prof.get("arch") or arch_key),
                        "compute_units": f"{int(sm_cnt)} SMs" if isinstance(sm_cnt, (int, float)) else "-",
                        "memory": f"L2 {l2_mb:.0f} MiB" if l2_mb is not None else "-",
                        "gpu_bw_gbps": bw,
                        "pcie_d2h_gbps": pcie,
                        "source": f"profiles/{rel_src}",
                    }
                )
        else:
            try:
                sm = SiliconModel.from_silicon_json(str(path))
            except (OSError, ValueError, KeyError, TypeError):
                continue
            gd = raw.get("gpu_device") if isinstance(raw.get("gpu_device"), Mapping) else {}
            hw_name = str(gd.get("name") or sm.profile_name or path.stem)
            arch = str(gd.get("arch") or sm.gpu_arch or "-")
            vram_mib = _to_float(gd.get("total_vram_mib") or gd.get("gtt_total_mib"))
            mem_s = f"{vram_mib / 1024.0:.1f} GiB" if vram_mib is not None else "-"
            if gd.get("integrated"):
                mem_s += " UMA"
            rows.append(
                {
                    "hardware": _clean_text(hw_name),
                    "arch": _clean_text(arch),
                    "compute_units": "-",
                    "memory": mem_s,
                    "gpu_bw_gbps": float(sm.bw_gpu_gbps),
                    "pcie_d2h_gbps": _to_float(sm.beta_d2h_gbps) if sm.beta_d2h_gbps > 0 else None,
                    "source": f"profiles/{rel_src}",
                }
            )

    bdir = bundles_dir if bundles_dir is not None else (profiles_dir.parent / "bundles")
    rows.extend(_collect_bundle_entries(bdir))

    # Merge same (hardware, arch) entries: combine VRAM + L2 + SMs and keep highest measured BW.
    dedup: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        key = (r["hardware"].lower(), r["arch"].lower())
        prev = dedup.get(key)
        if prev is None:
            dedup[key] = dict(r)
            continue
        if prev["gpu_bw_gbps"] >= r["gpu_bw_gbps"]:
            merged, other = dict(prev), r
        else:
            merged, other = dict(r), prev
        if merged["compute_units"] == "-" and other["compute_units"] != "-":
            merged["compute_units"] = other["compute_units"]
        m_mem, o_mem = merged["memory"], other["memory"]
        if m_mem == "-" and o_mem != "-":
            merged["memory"] = o_mem
        elif m_mem != "-" and o_mem != "-" and o_mem not in m_mem:
            if "GiB" in o_mem and "L2" in m_mem and "GiB" not in m_mem:
                merged["memory"] = f"{o_mem} / {m_mem}"
            elif "GiB" in m_mem and "L2" in o_mem and "L2" not in m_mem:
                merged["memory"] = f"{m_mem} / {o_mem}"
        if merged["pcie_d2h_gbps"] is None and other["pcie_d2h_gbps"] is not None:
            merged["pcie_d2h_gbps"] = other["pcie_d2h_gbps"]
        dedup[key] = merged
    return sorted(dedup.values(), key=lambda x: (-x["gpu_bw_gbps"], x["hardware"]))


def render_hardware_matrix_markdown(
    profiles_dir: str | Path,
    *,
    bundles_dir: str | Path | None = None,
) -> str:
    """Render a verified Markdown Hardware Roofline Matrix from `profiles/*.json` and `bundles/*.json`."""
    pdir = Path(profiles_dir)
    bdir = Path(bundles_dir) if bundles_dir is not None else None
    entries = _collect_profile_entries(pdir, bundles_dir=bdir)

    lines = [
        "# Verified Hardware Roofline Matrix",
        "",
        "Measured Layer-0/Tier-B silicon baselines shipped in `profiles/` (zero spec-sheet guesses). Every row below is generated directly from checked-in JSON probe artifacts.",
        "",
        "## Add Your GPU / APU / Mac in 10 Seconds",
        "",
        "Want your hardware in this matrix (Apple M1-M4, RTX 3060/4070/4080/5080, AMD RX 7900 XTX / 9070 XT, Jetson Orin / Thor, Intel Arc, or multi-GPU servers)? Run one zero-install command to generate a privacy-scrubbed receipt and 1-click GitHub submission link (UUIDs, usernames, local paths, and private IPs are automatically redacted):",
        "",
        "```bash",
        "uvx rooflab probe --detect-only --submit-url",
        "# Or with measured llama-bench / test-backend-ops bandwidth:",
        "uvx rooflab probe --engine llamacpp --out silicon_profile_v4.json --submit-url",
        "```",
        "",
        "## Verified Silicon Baselines",
        "",
        "| Hardware | Arch | Compute Units | Memory / L2 | Measured GPU BW (GB/s) | PCIe D2H (GB/s) | Profile Source |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | :--- |",
    ]

    for row in entries:
        hw = row["hardware"].replace("|", "\\|")
        arch = row["arch"].replace("|", "\\|")
        cu = row["compute_units"].replace("|", "\\|")
        mem = row["memory"].replace("|", "\\|")
        bw_s = f"`{row['gpu_bw_gbps']:.1f}`"
        pcie_s = f"`{row['pcie_d2h_gbps']:.1f}`" if row["pcie_d2h_gbps"] is not None else "-"
        src = f"`{row['source']}`"
        lines.append(f"| {hw} | `{arch}` | {cu} | {mem} | {bw_s} | {pcie_s} | {src} |")

    lines.extend(
        [
            "",
            "## Most Wanted Community Hardware",
            "",
            "- **Apple Silicon (Metal / MLX):** M1/M2/M3/M4 Pro, Max, and Ultra",
            "- **NVIDIA Consumer & Edge:** RTX 3060/3080/4070/4080/5070/5080, Jetson AGX Orin / Thor",
            "- **AMD Discrete & APU:** RX 7900 XTX, RX 9070 XT, MI300X, Ryzen AI laptops",
            "- **Intel Discrete / Arc:** Arc A770, Arc B580",
            "",
            "*Generated from checked-in `profiles/*.json` via `rooflab.render_hardware_matrix_markdown`.*",
        ]
    )
    return "\n".join(lines) + "\n"
