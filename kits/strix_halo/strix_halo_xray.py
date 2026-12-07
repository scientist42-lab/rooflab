#!/usr/bin/env python3
"""AMD Strix Halo (gfx1151, 128 GiB LPDDR5X UMA) Day-1 X-Ray, Benchmark & Comparison Kit.

Read-only hardware diagnostics (--doctor), paired N=6 AB/BA power-sampled llama-bench
harness with c(B=1..8) speculative verify curve and AMDGCN register/spill audit (--bench),
Okabe-Ito 3-hardware publication showdown plotter (--compare-chart), and fast pure-CPU
offline self-test (--self-test).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

try:
    import resource as _resource
except ImportError:
    _resource = None
resource: Any = _resource


def _ensure_repo_on_syspath() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    root_str = str(repo_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return repo_root


REPO_ROOT = _ensure_repo_on_syspath()

from rooflab.cuda_microbench import (
    analyze_sass_hot_windows,
    audit_binary_sass,
    parse_amdgcn_disasm,
)
from rooflab.stats_gate import (
    analyze_paired_ab,
    build_balanced_ab_schedule,
)


SCHEMA_VERSION = "strix_halo_xray_v1"

OKABE_ITO: dict[str, str] = {
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "reddish_purple": "#CC79A7",
    "neutral": "#6B7280",
    "dark": "#111827",
}

# Verified hardware baselines from the rooflab repository and slice artifacts.
VERIFIED_BASELINES: dict[str, dict[str, Any]] = {
    "thinkpad_p52_sm61": {
        "label": "ThinkPad P52 (sm_61 + DDR4)",
        "short_label": "P52 sm_61",
        "power_w_est": 75.0,
        "models": {
            "Gemma-4-E2B": {"tok_s": 83.2},
            "Gemma-4-26B": {"tok_s": 35.1},
            "LFM2.5-24B": {"tok_s": 32.6},
            "Qwen3.6-35B": {"tok_s": 31.6},
        },
    },
    "rtx3090_fe_sm86": {
        "label": "RTX 3090 FE (sm_86, 300W)",
        "short_label": "RTX 3090 FE",
        "power_w_est": 300.0,
        "models": {
            "Qwen3.6-35B": {"tok_s": 206.5, "tok_s_np4": 296.5, "mode": "DFlash2"},
            "Gemma-4-26B": {"tok_s": 197.9, "tok_s_np4": 328.8, "mode": "MTP"},
            "LFM2.5-24B": {"tok_s": 279.0, "tok_s_np4": 492.7, "mode": "Plain"},
        },
    },
}

DEFAULT_MODEL_ORDER: tuple[str, ...] = (
    "Qwen3.6-35B",
    "Gemma-4-26B",
    "LFM2.5-24B",
    "Gemma-4-E2B",
)

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_FORBIDDEN_CHUNKS = frozenset({b"tEXt", b"zTXt", b"iTXt", b"eXIf"})

CmdRunner = Callable[[Sequence[str], int], tuple[int, str, str]]


def disable_core_dumps() -> None:
    """Disable POSIX core dumps cleanly for privacy and safety."""
    if resource is None:
        return
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except (ValueError, OSError, AttributeError):
        pass


def ascii_clean(text: str) -> str:
    """Convert text to strict printable ASCII, replacing em/en dashes cleanly."""
    cleaned = (
        str(text)
        .replace("\u2014", "--")
        .replace("\u2013", "-")
        .replace("\u2212", "-")
        .replace("\u00d7", "x")
        .replace("\u2265", ">=")
        .replace("\u2264", "<=")
    )
    return cleaned.encode("ascii", errors="replace").decode("ascii")


def _assert_finite_json(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
    elif isinstance(obj, Mapping):
        for key, val in obj.items():
            if not isinstance(key, str):
                raise ValueError(f"Non-string JSON key at {path}: {key!r}")
            _assert_finite_json(val, f"{path}.{key}")
    elif isinstance(obj, (list, tuple)):
        for idx, val in enumerate(obj):
            _assert_finite_json(val, f"{path}[{idx}]")


def strict_json_dumps(payload: Any) -> str:
    """Serialize payload to strict RFC 8259 ASCII JSON with allow_nan=False."""
    _assert_finite_json(payload)
    text = json.dumps(payload, indent=2, sort_keys=False, allow_nan=False, ensure_ascii=True)
    return ascii_clean(text) + "\n"


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        tmp_path.replace(path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, ascii_clean(text).encode("ascii"))


def strip_png_text_chunks(png_path: Path) -> int:
    """Remove PNG tEXt/zTXt/iTXt/eXIf metadata chunks cleanly via pure stdlib struct."""
    raw = png_path.read_bytes()
    if len(raw) < len(_PNG_SIGNATURE) or not raw.startswith(_PNG_SIGNATURE):
        raise ValueError(f"Not a valid PNG file: {png_path.name}")
    pos = len(_PNG_SIGNATURE)
    kept: list[bytes] = [_PNG_SIGNATURE]
    removed = 0
    while pos + 8 <= len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        chunk_type = raw[pos + 4 : pos + 8]
        chunk_end = pos + 12 + length
        if chunk_end > len(raw):
            raise ValueError(f"Truncated PNG chunk at offset {pos}")
        chunk_bytes = raw[pos:chunk_end]
        if chunk_type in _PNG_FORBIDDEN_CHUNKS:
            removed += 1
        else:
            kept.append(chunk_bytes)
        pos = chunk_end
        if chunk_type == b"IEND":
            break
    if removed > 0 or pos != len(raw):
        atomic_write_bytes(png_path, b"".join(kept))
    return removed


def sanitize_svg_text(svg_path: Path) -> None:
    """Strip generator metadata tags and enforce pure ASCII on SVG outputs."""
    raw = svg_path.read_text(encoding="utf-8", errors="replace")
    cleaned = re.sub(r"<metadata>.*?</metadata>", "", raw, flags=re.DOTALL)
    cleaned = re.sub(r"<!--.*?-->", "", cleaned, flags=re.DOTALL)
    atomic_write_text(svg_path, cleaned)


def default_cmd_runner(argv: Sequence[str], timeout_sec: int = 120) -> tuple[int, str, str]:
    """Execute a subprocess safely without shell=True."""
    try:
        env = os.environ.copy()
        env.pop("DISPLAY", None)
        env.pop("WAYLAND_DISPLAY", None)
        radeon_icd = Path("/usr/share/vulkan/icd.d/radeon_icd.json")
        if radeon_icd.exists() and "VK_ICD_FILENAMES" not in env:
            env["VK_ICD_FILENAMES"] = str(radeon_icd)
        proc = subprocess.run(
            list(argv),
            capture_output=True,
            text=True,
            env=env,
            timeout=max(1, int(timeout_sec)),
            check=False,
        )
        return int(proc.returncode), proc.stdout or "", proc.stderr or ""
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return 124, out, f"Timed out after {timeout_sec}s: {err}"
    except OSError as exc:
        return 127, "", str(exc)


def _read_text_if_exists(path: Path) -> str | None:
    try:
        if path.exists() and path.is_file():
            return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    return None


def _read_int_if_exists(path: Path) -> int | None:
    raw = _read_text_if_exists(path)
    if raw is None or not raw:
        return None
    try:
        return int(raw.splitlines()[0].strip())
    except ValueError:
        return None


def _parse_cmdline_kv(cmdline: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for token in cmdline.split():
        if "=" in token:
            k, v = token.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _read_mem_total_gib(proc_root: Path) -> float | None:
    raw = _read_text_if_exists(proc_root / "meminfo")
    if not raw:
        return None
    for line in raw.splitlines():
        if line.startswith("MemTotal:"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    kib = int(parts[1])
                    return round(kib / (1024.0 * 1024.0), 2)
                except ValueError:
                    return None
    return None


def discover_power_sensors(sys_root: Path = Path("/sys")) -> dict[str, Any]:
    """Discover readable Linux hwmon power/energy sensors and RAPL fallback paths."""
    hwmon_power: list[dict[str, str]] = []
    hwmon_energy: list[dict[str, str]] = []
    rapl_energy: list[dict[str, str]] = []

    drm_root = sys_root / "class" / "drm"
    if drm_root.exists():
        for card in sorted(drm_root.glob("card[0-9]*")):
            if "-" in card.name:
                continue
            hwmon_dir = card / "device" / "hwmon"
            if not hwmon_dir.exists():
                continue
            for mon in sorted(hwmon_dir.glob("hwmon*")):
                mon_name = _read_text_if_exists(mon / "name") or mon.name
                for pfile in ("power1_average", "power1_input"):
                    cand = mon / pfile
                    if _read_int_if_exists(cand) is not None:
                        hwmon_power.append(
                            {
                                "card": card.name,
                                "sensor_name": mon_name,
                                "kind": pfile,
                                "path": str(cand),
                            }
                        )
                        break
                ecand = mon / "energy1_input"
                if _read_int_if_exists(ecand) is not None:
                    hwmon_energy.append(
                        {
                            "card": card.name,
                            "sensor_name": mon_name,
                            "kind": "energy1_input",
                            "path": str(ecand),
                        }
                    )

    powercap_root = sys_root / "class" / "powercap"
    if powercap_root.exists():
        for zone in sorted(powercap_root.glob("intel-rapl*")):
            ecand = zone / "energy_uj"
            val = _read_int_if_exists(ecand)
            if val is not None:
                zname = _read_text_if_exists(zone / "name") or zone.name
                max_range = _read_int_if_exists(zone / "max_energy_range_uj")
                rapl_energy.append(
                    {
                        "zone": zone.name,
                        "name": zname,
                        "path": str(ecand),
                        "max_range_uj": str(max_range) if max_range is not None else "",
                    }
                )

    active_mode = "unavailable"
    if hwmon_power:
        active_mode = "hwmon_power_uw"
    elif hwmon_energy:
        active_mode = "hwmon_energy_uj"
    elif rapl_energy:
        active_mode = "rapl_energy_uj"

    return {
        "active_mode": active_mode,
        "hwmon_power": hwmon_power,
        "hwmon_energy": hwmon_energy,
        "rapl_energy": rapl_energy,
    }


class PowerSampler:
    """Observer-safe background power sampler using Linux hwmon with RAPL fallback."""

    def __init__(
        self,
        *,
        sys_root: Path = Path("/sys"),
        interval_sec: float = 0.20,
    ) -> None:
        self.sys_root = sys_root
        self.interval_sec = max(0.05, float(interval_sec))
        self.sensors = discover_power_sensors(sys_root)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples_w: list[float] = []
        self.active_samples_w: list[float] = []
        self.source: str = str(self.sensors["active_mode"])
        self._busy_paths: list[Path] = []
        drm_root = sys_root / "class" / "drm"
        if drm_root.exists():
            for card in sorted(drm_root.glob("card[0-9]*")):
                if "-" not in card.name and _read_text_if_exists(card / "device" / "vendor") == "0x1002":
                    bp = card / "device" / "gpu_busy_percent"
                    if bp.exists():
                        self._busy_paths.append(bp)

    def _is_gpu_busy(self) -> bool:
        if not self._busy_paths:
            return False
        for bp in self._busy_paths:
            pct = _read_int_if_exists(bp)
            if pct is not None and pct >= 50:
                return True
        return False

    def _read_instant_watts(self) -> float | None:
        total_w = 0.0
        found = False
        for item in self.sensors["hwmon_power"]:
            val_uw = _read_int_if_exists(Path(item["path"]))
            if val_uw is not None and val_uw >= 0:
                total_w += float(val_uw) / 1_000_000.0
                found = True
        return total_w if found else None

    def _read_energy_uj(self, entries: Sequence[Mapping[str, str]]) -> tuple[int, int | None] | None:
        for item in entries:
            val_uj = _read_int_if_exists(Path(item["path"]))
            if val_uj is not None and val_uj >= 0:
                max_r_str = str(item.get("max_range_uj") or "")
                max_r = int(max_r_str) if max_r_str.isdigit() else None
                return val_uj, max_r
        return None

    def _run_loop(self) -> None:
        prev_energy: tuple[int, int | None] | None = None
        prev_ts: float | None = None
        energy_entries: Sequence[Mapping[str, str]] = (
            self.sensors["hwmon_energy"]
            if self.source == "hwmon_energy_uj"
            else self.sensors["rapl_energy"]
        )

        if self.source in ("hwmon_energy_uj", "rapl_energy_uj") and energy_entries:
            prev_energy = self._read_energy_uj(energy_entries)
            prev_ts = time.monotonic()

        while not self._stop_event.wait(self.interval_sec):
            if self.source == "hwmon_power_uw":
                w = self._read_instant_watts()
                if w is not None and math.isfinite(w):
                    self.samples_w.append(w)
                    if self._is_gpu_busy():
                        self.active_samples_w.append(w)
            elif self.source in ("hwmon_energy_uj", "rapl_energy_uj") and energy_entries:
                now_ts = time.monotonic()
                cur_energy = self._read_energy_uj(energy_entries)
                if (
                    prev_energy is not None
                    and cur_energy is not None
                    and prev_ts is not None
                ):
                    dt = now_ts - prev_ts
                    if dt > 1e-4:
                        delta_uj = cur_energy[0] - prev_energy[0]
                        if delta_uj < 0 and prev_energy[1] is not None:
                            delta_uj += prev_energy[1]
                        if delta_uj >= 0:
                            watts = (float(delta_uj) / 1_000_000.0) / dt
                            if math.isfinite(watts):
                                self.samples_w.append(watts)
                                if self._is_gpu_busy():
                                    self.active_samples_w.append(watts)
                prev_energy = cur_energy
                prev_ts = now_ts

    def start(self) -> None:
        if self.source == "unavailable":
            return
        if self.source == "hwmon_power_uw":
            first_w = self._read_instant_watts()
            if first_w is not None and math.isfinite(first_w):
                self.samples_w.append(first_w)
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="strix_power_sampler")
        self._thread.daemon = True
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if not self.samples_w:
            return {
                "source": self.source,
                "n_samples": 0,
                "n_active_samples": 0,
                "mean_watts": None,
                "active_mean_watts": None,
                "peak_watts": None,
            }
        active_mean = (
            round(float(statistics.fmean(self.active_samples_w)), 2)
            if len(self.active_samples_w) >= 2
            else None
        )
        return {
            "source": self.source,
            "n_samples": len(self.samples_w),
            "n_active_samples": len(self.active_samples_w),
            "mean_watts": round(float(statistics.fmean(self.samples_w)), 2),
            "active_mean_watts": active_mean,
            "peak_watts": round(float(max(self.samples_w)), 2),
        }


def run_doctor(
    *,
    proc_root: Path = Path("/proc"),
    sys_root: Path = Path("/sys"),
    which_fn: Callable[[str], str | None] = shutil.which,
    cmd_runner: CmdRunner = default_cmd_runner,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Perform read-only AMD Strix Halo system diagnostics and return an actionable checklist."""
    checks: list[dict[str, Any]] = []
    eff_env = dict(os.environ if env is None else env)

    mem_total_gib = _read_mem_total_gib(proc_root)
    cmdline = _read_text_if_exists(proc_root / "cmdline") or ""
    kv = _parse_cmdline_kv(cmdline)

    ttm_pages_mod = _read_int_if_exists(sys_root / "module" / "ttm" / "parameters" / "pages_limit")
    ttm_pool_mod = _read_int_if_exists(sys_root / "module" / "ttm" / "parameters" / "page_pool_size")
    amdgpu_gtt_mod = _read_int_if_exists(sys_root / "module" / "amdgpu" / "parameters" / "gttsize")

    gtt_mib = None
    if "amdgpu.gttsize" in kv:
        try:
            gtt_mib = int(kv["amdgpu.gttsize"])
        except ValueError:
            gtt_mib = None
    elif amdgpu_gtt_mod is not None and amdgpu_gtt_mod > 0:
        gtt_mib = amdgpu_gtt_mod

    ttm_pages = None
    if "ttm.pages_limit" in kv:
        try:
            ttm_pages = int(kv["ttm.pages_limit"])
        except ValueError:
            ttm_pages = None
    elif ttm_pages_mod is not None and ttm_pages_mod > 0:
        ttm_pages = ttm_pages_mod

    iommu_val = kv.get("amd_iommu") or kv.get("iommu")
    gtt_gib = round(float(gtt_mib) / 1024.0, 2) if gtt_mib is not None else None
    ttm_gib = round((float(ttm_pages) * 4096.0) / (1024.0 ** 3), 2) if ttm_pages is not None else None

    if mem_total_gib is not None and mem_total_gib >= 90.0:
        ttm_ok = (ttm_gib is not None and ttm_gib >= 96.0) or (gtt_gib is not None and gtt_gib >= 96.0)
        cmdline_status = "PASS" if ttm_ok else "WARN"
        cmdline_rec = (
            "Large GTT/TTM pool configured for 128 GiB UMA."
            if ttm_ok
            else (
                "Linux defaults cap TTM at ~50% RAM (~64 GiB). To unlock ~110-120 GiB for large MoE models, "
                "add kernel boot params: amdgpu.gttsize=122880 ttm.pages_limit=31457280 amd_iommu=off"
            )
        )
    else:
        cmdline_status = "PASS" if (ttm_pages is not None or gtt_mib is not None) else "INFO"
        cmdline_rec = (
            "Kernel TTM/GTT overrides detected."
            if cmdline_status == "PASS"
            else "Check GRUB kernel parameters if planning >50% RAM unified GPU allocation."
        )

    checks.append(
        {
            "id": "kernel_cmdline_ttm",
            "name": "Kernel Cmdline & TTM/GTT Unified Memory Limits",
            "status": cmdline_status,
            "summary": (
                f"MemTotal={mem_total_gib if mem_total_gib is not None else 'n/a'} GiB, "
                f"gttsize={gtt_gib if gtt_gib is not None else 'default'} GiB, "
                f"ttm.pages_limit={ttm_gib if ttm_gib is not None else 'default'} GiB, "
                f"iommu={iommu_val or 'default'}"
            ),
            "details": {
                "mem_total_gib": mem_total_gib,
                "amdgpu_gttsize_mib": gtt_mib,
                "ttm_pages_limit": ttm_pages,
                "ttm_page_pool_size": kv.get("ttm.page_pool_size") or ttm_pool_mod,
                "iommu": iommu_val,
            },
            "recommendation": cmdline_rec,
        }
    )

    drm_cards: list[dict[str, Any]] = []
    amd_cards: list[dict[str, Any]] = []
    drm_root = sys_root / "class" / "drm"
    if drm_root.exists():
        for card in sorted(drm_root.glob("card[0-9]*")):
            if "-" in card.name:
                continue
            dev = card / "device"
            vendor = (_read_text_if_exists(dev / "vendor") or "").lower()
            device = (_read_text_if_exists(dev / "device") or "").lower()
            vram_bytes = _read_int_if_exists(dev / "mem_info_vram_total")
            gtt_bytes = _read_int_if_exists(dev / "mem_info_gtt_total")
            busy_pct = _read_int_if_exists(dev / "gpu_busy_percent")
            card_info = {
                "card": card.name,
                "vendor": vendor or None,
                "device": device or None,
                "vram_gib": round(vram_bytes / (1024.0 ** 3), 2) if vram_bytes is not None else None,
                "gtt_gib": round(gtt_bytes / (1024.0 ** 3), 2) if gtt_bytes is not None else None,
                "gpu_busy_percent": busy_pct,
            }
            drm_cards.append(card_info)
            if vendor == "0x1002":
                amd_cards.append(card_info)

    power_info = discover_power_sensors(sys_root)
    if amd_cards:
        primary_amd = amd_cards[0]
        gtt_val = primary_amd.get("gtt_gib")
        vram_val = primary_amd.get("vram_gib")
        has_power = power_info["active_mode"] != "unavailable"
        drm_status = "PASS" if (gtt_val is not None and gtt_val >= 32.0 and has_power) else "WARN"
        drm_rec = (
            "Use --no-mmap (-mmp 0) in llama.cpp/llama-bench so unified memory does not double-pin page cache + GTT."
            if has_power
            else "AMD DRM device found, but hwmon power1_average/energy1_input unreadable; benchmark will report N/A for Watts unless RAPL is readable."
        )
        drm_summary = (
            f"{primary_amd['card']} AMD device={primary_amd['device'] or 'n/a'} "
            f"VRAM={vram_val if vram_val is not None else 'n/a'} GiB, "
            f"GTT={gtt_val if gtt_val is not None else 'n/a'} GiB, "
            f"power={power_info['active_mode']}"
        )
    elif drm_cards:
        drm_status = "INFO"
        drm_summary = f"Found {len(drm_cards)} DRM card(s), none AMD vendor 0x1002 (power={power_info['active_mode']})."
        drm_rec = "Non-AMD host detected; verify AMD Strix Halo target before running Day-1 APU sweeps."
    else:
        drm_status = "INFO"
        drm_summary = f"No /sys/class/drm/card* entries accessible (power={power_info['active_mode']})."
        drm_rec = "Run on bare-metal Linux Strix Halo host for full amdgpu sysfs telemetry."

    checks.append(
        {
            "id": "drm_sysfs_uma",
            "name": "DRM sysfs VRAM/GTT Split & Power Telemetry",
            "status": drm_status,
            "summary": drm_summary,
            "details": {
                "cards": drm_cards,
                "power_sensors": power_info,
            },
            "recommendation": drm_rec,
        }
    )

    vk_bin = which_fn("vulkaninfo")
    vk_status = "WARN"
    vk_radv = False
    vk_gfx1151 = False
    vk_summary = "vulkaninfo not found in PATH."
    vk_rec = "Install vulkan-tools and Mesa RADV (radv driver recommended baseline on Strix Halo)."
    if vk_bin:
        rc, out, err = cmd_runner([vk_bin, "--summary"], 15)
        combined = (out + "\n" + err).strip()
        if rc != 0 and not combined:
            rc, out, err = cmd_runner([vk_bin], 20)
            combined = (out + "\n" + err).strip()
        lower = combined.lower()
        vk_radv = "radv" in lower or "mesa" in lower
        vk_gfx1151 = any(tok in lower for tok in ("gfx1151", "strix halo", "radeon 8060s", "radeon 8050s"))
        has_amd_vk = vk_radv or "amd" in lower or "radeon" in lower
        if rc == 0 and (vk_radv or vk_gfx1151):
            vk_status = "PASS"
            vk_summary = f"vulkaninfo ok (RADV={vk_radv}, StrixHalo/gfx1151={vk_gfx1151})."
            vk_rec = "Pin RADV explicitly if AMDVLK is also installed via VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.x86_64.json."
        elif rc == 0 and has_amd_vk:
            vk_status = "WARN"
            vk_summary = f"vulkaninfo ok, AMD GPU found but RADV={vk_radv}, gfx1151={vk_gfx1151}."
            vk_rec = "Verify Mesa RADV (rather than AMDVLK) is active for cooperative matrix / llama.cpp Vulkan speed."
        else:
            vk_status = "INFO" if rc == 0 else "WARN"
            vk_summary = f"vulkaninfo exited rc={rc} without AMD RADV device."
            vk_rec = "Ensure /dev/dri/renderD* permissions (video/render groups) and Mesa Vulkan ICD are configured."

    checks.append(
        {
            "id": "vulkan_radv",
            "name": "Vulkan RADV / gfx1151 Device Discovery",
            "status": vk_status,
            "summary": vk_summary,
            "details": {
                "vulkaninfo_path": vk_bin,
                "radv_detected": vk_radv,
                "gfx1151_or_strix_detected": vk_gfx1151,
                "vk_driver_files_env": eff_env.get("VK_DRIVER_FILES"),
            },
            "recommendation": vk_rec,
        }
    )

    rocm_bin = which_fn("rocminfo")
    rocm_smi_bin = which_fn("rocm-smi")
    rocm_gfx1151 = False
    rocm_agents: list[str] = []
    if rocm_bin:
        rc, out, err = cmd_runner([rocm_bin], 20)
        text = out + "\n" + err
        for match in re.finditer(r"^\s*Name:\s*(\S+)", text, flags=re.MULTILINE):
            agent = match.group(1).strip()
            if agent not in rocm_agents:
                rocm_agents.append(agent)
        rocm_gfx1151 = "gfx1151" in text.lower()
        if rc == 0 and rocm_gfx1151:
            rocm_status = "PASS"
            rocm_summary = f"rocminfo detected gfx1151 ({len(rocm_agents)} agents; rocm-smi={'yes' if rocm_smi_bin else 'no'})."
            rocm_rec = "Test ROCm HIP with HSA_ENABLE_SDMA=0 / hipBLASLt vs rocWMMA and compare against Vulkan RADV via --bench."
        elif rc == 0 and rocm_agents:
            rocm_status = "WARN"
            rocm_summary = f"rocminfo listed agents {rocm_agents[:4]}, gfx1151 not matched."
            rocm_rec = "If running Strix Halo, ensure ROCm >=6.4 with gfx1151 support or set HSA_OVERRIDE_GFX_VERSION carefully."
        else:
            rocm_status = "WARN"
            rocm_summary = f"rocminfo rc={rc} without GPU agents."
            rocm_rec = "Check render/video group membership or rely on Mesa Vulkan RADV backend."
    else:
        rocm_status = "WARN"
        rocm_summary = f"rocminfo not installed (rocm-smi={'yes' if rocm_smi_bin else 'no'})."
        rocm_rec = "Vulkan RADV still works out of the box; install ROCm toolkit if benchmarking HIP/rocWMMA."

    checks.append(
        {
            "id": "rocm_hip",
            "name": "ROCm / HIP Agents & Tools",
            "status": rocm_status,
            "summary": rocm_summary,
            "details": {
                "rocminfo_path": rocm_bin,
                "rocm_smi_path": rocm_smi_bin,
                "gfx1151_detected": rocm_gfx1151,
                "agents": rocm_agents[:8],
            },
            "recommendation": rocm_rec,
        }
    )

    llama_bench_bin = which_fn("llama-bench")
    rocobjdump_bin = which_fn("rocobjdump")
    llvm_objdump_bin = which_fn("llvm-objdump")
    cuobjdump_bin = which_fn("cuobjdump")
    tools_status = "PASS" if llama_bench_bin else "WARN"
    checks.append(
        {
            "id": "bench_and_disasm_tools",
            "name": "llama-bench & Disassembler Availability",
            "status": tools_status,
            "summary": (
                f"llama-bench={'found' if llama_bench_bin else 'missing'}, "
                f"rocobjdump={'found' if rocobjdump_bin else 'missing'}, "
                f"llvm-objdump={'found' if llvm_objdump_bin else 'missing'}"
            ),
            "details": {
                "llama_bench": llama_bench_bin,
                "rocobjdump": rocobjdump_bin,
                "llvm_objdump": llvm_objdump_bin,
                "cuobjdump": cuobjdump_bin,
            },
            "recommendation": (
                "Ready for --bench."
                if llama_bench_bin
                else "Build llama-bench (e.g. build-strix-vk/bin/llama-bench and build-strix-rocm/bin/llama-bench) and pass --bin-a / --bin-b."
            ),
        }
    )

    counts = {"PASS": 0, "WARN": 0, "FAIL": 0, "INFO": 0}
    for item in checks:
        counts[item["status"]] = counts.get(item["status"], 0) + 1

    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "doctor",
        "overall_status": "WARN" if counts["WARN"] > 0 or counts["FAIL"] > 0 else "PASS",
        "counts": counts,
        "checks": checks,
    }


def format_doctor_text(report: Mapping[str, Any]) -> str:
    lines = [
        f"=== AMD Strix Halo Day-1 Doctor ({report['overall_status']}) ===",
        "",
    ]
    for chk in report["checks"]:
        lines.append(f"[{chk['status']}] {chk['name']}")
        lines.append(f"  Summary: {chk['summary']}")
        lines.append(f"  Advice:  {chk['recommendation']}")
    lines.append("")
    counts = report["counts"]
    lines.append(
        f"Checklist totals: PASS={counts['PASS']} WARN={counts['WARN']} "
        f"FAIL={counts['FAIL']} INFO={counts['INFO']}"
    )
    return ascii_clean("\n".join(lines) + "\n")


def parse_llama_bench_json(raw_stdout: str) -> list[dict[str, Any]]:
    """Parse llama-bench -o json output (array or line-delimited JSON objects)."""
    text = raw_stdout.strip()
    if not text:
        raise ValueError("llama-bench produced empty output")
    start_arr = text.find("[")
    end_arr = text.rfind("]")
    if start_arr != -1 and end_arr > start_arr:
        parsed = json.loads(text[start_arr : end_arr + 1])
        if isinstance(parsed, list) and parsed:
            return [dict(item) for item in parsed if isinstance(item, Mapping)]
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        line_s = line.strip()
        if line_s.startswith("{") and line_s.endswith("}"):
            obj = json.loads(line_s)
            if isinstance(obj, Mapping):
                rows.append(dict(obj))
    if not rows:
        raise ValueError("Could not parse JSON rows from llama-bench output")
    return rows


def extract_decode_tok_s(rows: Sequence[Mapping[str, Any]]) -> float:
    """Extract generation throughput (tok/s) from parsed llama-bench rows."""
    candidates = [r for r in rows if int(r.get("n_gen", 0) or 0) > 0]
    chosen = candidates[-1] if candidates else rows[-1]
    if "avg_ts" in chosen and chosen["avg_ts"] is not None:
        val = float(chosen["avg_ts"])
        if val > 0.0:
            return val
    avg_ns = float(chosen.get("avg_ns", 0.0) or 0.0)
    n_gen = int(chosen.get("n_gen", 0) or 0)
    if avg_ns > 0.0 and n_gen > 0:
        return float(n_gen) / (avg_ns / 1e9)
    raise ValueError(f"Missing valid avg_ts or avg_ns in llama-bench row: {chosen!r}")


def extract_prompt_latency_ms(rows: Sequence[Mapping[str, Any]]) -> float:
    """Extract per-call prompt-eval / verify latency (ms) from llama-bench rows."""
    candidates = [r for r in rows if int(r.get("n_prompt", 0) or 0) > 0]
    chosen = candidates[0] if candidates else rows[0]
    if "avg_ns" in chosen and chosen["avg_ns"] is not None:
        ns = float(chosen["avg_ns"])
        if ns > 0.0:
            return ns / 1_000_000.0
    if "avg_ts" in chosen and chosen["avg_ts"] is not None:
        ts = float(chosen["avg_ts"])
        n_prompt = int(chosen.get("n_prompt", 0) or 0)
        if ts > 0.0 and n_prompt > 0:
            return (float(n_prompt) / ts) * 1000.0
    raise ValueError(f"Missing valid prompt latency in llama-bench row: {chosen!r}")


_NO_MMAP_FLAG_CACHE: dict[str, list[str]] = {}


def _detect_no_mmap_flags(bin_path: str) -> list[str]:
    key = str(bin_path)
    if key in _NO_MMAP_FLAG_CACHE:
        return list(_NO_MMAP_FLAG_CACHE[key])
    flags = ["-mmp", "0"]
    if Path(key).is_file():
        rc, out, err = default_cmd_runner([key, "--help"], 5)
        help_txt = (out + "\n" + err) if rc == 0 else ""
        if "--load-mode" in help_txt or "-lm," in help_txt:
            flags = ["-lm", "none"]
    _NO_MMAP_FLAG_CACHE[key] = flags
    return list(flags)


def build_llama_bench_cmd(
    bin_path: str,
    model_path: str,
    *,
    ngl: int = 99,
    n_prompt: int = 0,
    n_gen: int = 128,
    reps: int = 1,
    no_mmap: bool = True,
    flash_attn: bool = True,
    kv_type: str = "q8_0",
    extra_args: Sequence[str] = (),
) -> list[str]:
    argv = [
        str(bin_path),
        "-m",
        str(model_path),
        "-ngl",
        str(int(ngl)),
        "-p",
        str(int(n_prompt)),
        "-n",
        str(int(n_gen)),
        "-r",
        str(int(reps)),
        "-o",
        "json",
    ]
    if no_mmap:
        argv.extend(_detect_no_mmap_flags(bin_path))
    if flash_attn:
        argv.extend(["-fa", "1"])
    if kv_type and kv_type.lower() != "f16":
        argv.extend(["-ctk", kv_type, "-ctv", kv_type])
    argv.extend(str(x) for x in extra_args)
    return argv


def _run_timed_llama_bench(
    argv: Sequence[str],
    *,
    sys_root: Path,
    power_interval_sec: float,
    cmd_runner: CmdRunner,
    timeout_sec: int = 300,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    sampler = PowerSampler(sys_root=sys_root, interval_sec=power_interval_sec)
    sampler.start()
    try:
        rc, stdout, stderr = cmd_runner(argv, timeout_sec)
    finally:
        power_summary = sampler.stop()
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(argv)}\n{stderr.strip()}")
    return parse_llama_bench_json(stdout), power_summary


def audit_amdgcn_binary(
    binary_path: str | Path,
    *,
    which_fn: Callable[[str], str | None] = shutil.which,
    cmd_runner: CmdRunner = default_cmd_runner,
    threads_per_block: int = 128,
    top_k: int = 10,
) -> dict[str, Any]:
    """Audit AMDGCN VGPR/SGPR/scratch spill pressure on .s assembly or ROCm .so/.hsaco binary."""
    path = Path(binary_path)
    if not path.exists():
        return {
            "binary": path.name,
            "status": "SKIPPED",
            "reason": f"Binary or assembly file not found: {path.name}",
            "n_kernels_audited": 0,
            "max_vgprs": 0,
            "max_sgprs": 0,
            "total_scratch_spill_ops": 0,
            "top_hot_windows": [],
        }

    disasm_text = ""
    audit_source = ""
    if path.suffix.lower() in (".s", ".asm", ".amdgcn"):
        disasm_text = path.read_text(encoding="utf-8", errors="replace")
        audit_source = "amdgcn_asm"
    else:
        disasm_candidates: list[list[str]] = []
        rocobj = which_fn("rocobjdump")
        llvm_obj = which_fn("llvm-objdump")
        if rocobj:
            disasm_candidates.append([rocobj, "-d", str(path)])
            disasm_candidates.append([rocobj, str(path)])
        if llvm_obj:
            disasm_candidates.append([llvm_obj, "-d", "--mcpu=gfx1151", str(path)])
            disasm_candidates.append([llvm_obj, "-d", str(path)])

        for cmd in disasm_candidates:
            rc, out, _ = cmd_runner(cmd, 60)
            if rc == 0 and (".amdhsa_kernel" in out or "s_endpgm" in out or "v_mfma" in out or "v_wmma" in out):
                disasm_text = out
                audit_source = Path(cmd[0]).name
                break

    if disasm_text:
        kernels = parse_amdgcn_disasm(disasm_text)
        if kernels:
            analysis = analyze_sass_hot_windows(
                list(kernels.values()),
                arch="gfx_amdgcn",
                threads_per_block=threads_per_block,
                top_k=top_k,
            )
            all_k = list(analysis.get("all_kernels", []))
            top_windows = [dict(item) for item in analysis.get("top_hot_windows", [])]
            for item in top_windows:
                raw_k = kernels.get(str(item.get("name", "")), {})
                if "sgprs" not in item:
                    item["sgprs"] = int(raw_k.get("sgprs", 0) or 0)
            max_vgprs = max((int(k.get("regs", 0) or 0) for k in all_k), default=0)
            max_sgprs = max((int(k.get("sgprs", 0) or 0) for k in kernels.values()), default=0)
            total_spills = sum(int(k.get("spill_ops", 0) or 0) for k in all_k)
            return {
                "binary": path.name,
                "status": "OK",
                "audit_source": audit_source,
                "arch": "gfx_amdgcn",
                "n_kernels_audited": int(analysis.get("n_kernels_audited", len(all_k))),
                "n_kernels_flagged": int(analysis.get("n_kernels_flagged", 0)),
                "max_vgprs": max_vgprs,
                "max_sgprs": max_sgprs,
                "total_scratch_spill_ops": total_spills,
                "flag_summary": dict(analysis.get("flag_summary", {})),
                "top_hot_windows": top_windows,
            }

    try:
        sass_res = audit_binary_sass(
            path,
            arch="gfx1151",
            threads_per_block=threads_per_block,
            top_k=top_k,
        )
        all_k = list(sass_res.get("all_kernels", []))
        top_k_list = list(sass_res.get("top_hot_windows", []))
        max_vgprs = max(
            (int(k.get("regs", 0) or 0) for k in (all_k or top_k_list)),
            default=0,
        )
        max_sgprs = max(
            (int(k.get("sgprs", 0) or 0) for k in (all_k or top_k_list)),
            default=0,
        )
        total_spills = sum(int(k.get("spill_ops", 0) or 0) for k in (all_k or top_k_list))
        return {
            "binary": path.name,
            "status": str(sass_res.get("status", "OK")),
            "audit_source": "audit_binary_sass",
            "arch": str(sass_res.get("arch", "gfx1151")),
            "n_kernels_audited": int(sass_res.get("n_kernels_audited", len(all_k))),
            "n_kernels_flagged": int(sass_res.get("n_kernels_flagged", 0)),
            "max_vgprs": max_vgprs,
            "max_sgprs": max_sgprs,
            "total_scratch_spill_ops": total_spills,
            "flag_summary": dict(sass_res.get("flag_summary", {})),
            "top_hot_windows": top_k_list,
        }
    except Exception as exc:
        return {
            "binary": path.name,
            "status": "SKIPPED",
            "reason": ascii_clean(str(exc)),
            "n_kernels_audited": 0,
            "max_vgprs": 0,
            "max_sgprs": 0,
            "total_scratch_spill_ops": 0,
            "top_hot_windows": [],
        }


def _discover_rocm_libraries(bin_b: str) -> list[Path]:
    cand_paths: list[Path] = []
    b_path = Path(bin_b)
    if b_path.exists():
        parent = b_path.parent
        for pattern in ("*ggml-hip*.so", "*ggml-amd*.so", "*.hsaco"):
            for found in sorted(parent.glob(pattern)):
                if found not in cand_paths:
                    cand_paths.append(found)
    return cand_paths[:2]


def _normalize_verdict(stat_verdict: str) -> str:
    if stat_verdict in ("STAT_WIN", "STAT_REGRESSION"):
        return stat_verdict
    return "TIE"


def _compute_efficiency(tok_s: float, watts: float | None) -> tuple[float | None, float | None]:
    if watts is None or watts <= 0.0 or tok_s <= 0.0:
        return None, None
    return round(watts / tok_s, 4), round(tok_s / watts, 4)


def run_benchmark(
    *,
    model_path: str,
    bin_a: str,
    bin_b: str,
    model_name: str | None = None,
    label_a: str = "Vulkan_RADV",
    label_b: str = "ROCm_HIP",
    n_pairs: int = 6,
    ngl: int = 99,
    n_prompt_decode: int = 0,
    n_gen_decode: int = 128,
    verify_batches: Sequence[int] = (1, 2, 3, 4, 5, 6, 7, 8),
    audit_binaries: Sequence[str] = (),
    no_mmap: bool = True,
    flash_attn: bool = True,
    kv_type: str = "q8_0",
    extra_args_a: Sequence[str] = (),
    extra_args_b: Sequence[str] = (),
    power_interval_sec: float = 0.20,
    sys_root: Path = Path("/sys"),
    which_fn: Callable[[str], str | None] = shutil.which,
    cmd_runner: CmdRunner = default_cmd_runner,
) -> dict[str, Any]:
    """Run paired N=6 AB/BA decode benchmark, c(B=1..8) verify curve, and AMDGCN audit."""
    if int(n_pairs) < 2:
        raise ValueError("n_pairs must be >= 2")

    inferred_name = model_name or Path(model_path).stem
    sched = build_balanced_ab_schedule(int(n_pairs), start_with="AB")
    orders: list[str] = list(sched["orders"])

    a_tok_s: list[float] = []
    b_tok_s: list[float] = []
    a_watts: list[float] = []
    b_watts: list[float] = []
    pair_records: list[dict[str, Any]] = []

    cmd_a_decode = build_llama_bench_cmd(
        bin_a,
        model_path,
        ngl=ngl,
        n_prompt=n_prompt_decode,
        n_gen=n_gen_decode,
        reps=1,
        no_mmap=no_mmap,
        flash_attn=flash_attn,
        kv_type=kv_type,
        extra_args=extra_args_a,
    )
    cmd_b_decode = build_llama_bench_cmd(
        bin_b,
        model_path,
        ngl=ngl,
        n_prompt=n_prompt_decode,
        n_gen=n_gen_decode,
        reps=1,
        no_mmap=no_mmap,
        flash_attn=flash_attn,
        kv_type=kv_type,
        extra_args=extra_args_b,
    )

    power_source = "unavailable"
    for idx, order in enumerate(orders, start=1):
        arms = ("A", "B") if order == "AB" else ("B", "A")
        pair_res: dict[str, Any] = {"pair_index": idx, "order": order}
        for arm in arms:
            argv = cmd_a_decode if arm == "A" else cmd_b_decode
            rows, pwr = _run_timed_llama_bench(
                argv,
                sys_root=sys_root,
                power_interval_sec=power_interval_sec,
                cmd_runner=cmd_runner,
            )
            tok_s = round(extract_decode_tok_s(rows), 4)
            mean_w = pwr.get("active_mean_watts") if pwr.get("active_mean_watts") is not None else pwr["mean_watts"]
            if pwr["source"] != "unavailable":
                power_source = str(pwr["source"])
            j_per_tok, tok_per_j = _compute_efficiency(tok_s, mean_w)
            arm_key = "arm_a" if arm == "A" else "arm_b"
            pair_res[arm_key] = {
                "tok_s": tok_s,
                "mean_watts": mean_w,
                "joules_per_tok": j_per_tok,
                "tok_per_joule": tok_per_j,
                "power_samples": pwr["n_samples"],
            }
            if arm == "A":
                a_tok_s.append(tok_s)
                if mean_w is not None:
                    a_watts.append(float(mean_w))
            else:
                b_tok_s.append(tok_s)
                if mean_w is not None:
                    b_watts.append(float(mean_w))

        pair_res["delta_b_vs_a_pct"] = round(
            ((pair_res["arm_b"]["tok_s"] - pair_res["arm_a"]["tok_s"]) / pair_res["arm_a"]["tok_s"]) * 100.0,
            3,
        )
        pair_records.append(pair_res)

    ab_stats = analyze_paired_ab(
        a_tok_s,
        b_tok_s,
        higher_is_better=True,
        pair_orders=orders,
    )

    a_mean_w = round(float(statistics.fmean(a_watts)), 2) if a_watts else None
    b_mean_w = round(float(statistics.fmean(b_watts)), 2) if b_watts else None
    a_j_tok, a_tok_j = _compute_efficiency(ab_stats.mean_off, a_mean_w)
    b_j_tok, b_tok_j = _compute_efficiency(ab_stats.mean_on, b_mean_w)

    verify_curve: list[dict[str, Any]] = []
    base_a_ms: float | None = None
    base_b_ms: float | None = None
    for b_size in verify_batches:
        b_int = int(b_size)
        cmd_a_v = build_llama_bench_cmd(
            bin_a,
            model_path,
            ngl=ngl,
            n_prompt=b_int,
            n_gen=1,
            reps=1,
            no_mmap=no_mmap,
            flash_attn=flash_attn,
            kv_type=kv_type,
            extra_args=extra_args_a,
        )
        cmd_b_v = build_llama_bench_cmd(
            bin_b,
            model_path,
            ngl=ngl,
            n_prompt=b_int,
            n_gen=1,
            reps=1,
            no_mmap=no_mmap,
            flash_attn=flash_attn,
            kv_type=kv_type,
            extra_args=extra_args_b,
        )
        rows_a_v, _ = _run_timed_llama_bench(
            cmd_a_v,
            sys_root=sys_root,
            power_interval_sec=power_interval_sec,
            cmd_runner=cmd_runner,
        )
        rows_b_v, _ = _run_timed_llama_bench(
            cmd_b_v,
            sys_root=sys_root,
            power_interval_sec=power_interval_sec,
            cmd_runner=cmd_runner,
        )
        ms_a = round(extract_prompt_latency_ms(rows_a_v), 3)
        ms_b = round(extract_prompt_latency_ms(rows_b_v), 3)
        if base_a_ms is None:
            base_a_ms = ms_a
        if base_b_ms is None:
            base_b_ms = ms_b
        verify_curve.append(
            {
                "batch_b": b_int,
                "a_ms": ms_a,
                "b_ms": ms_b,
                "a_norm": round(ms_a / max(1e-6, base_a_ms), 3),
                "b_norm": round(ms_b / max(1e-6, base_b_ms), 3),
            }
        )

    audit_targets = [Path(p) for p in audit_binaries] if audit_binaries else _discover_rocm_libraries(bin_b)
    amdgcn_audits = [
        audit_amdgcn_binary(target, which_fn=which_fn, cmd_runner=cmd_runner)
        for target in audit_targets
    ]

    verdict_norm = _normalize_verdict(ab_stats.stat_verdict)
    winner_label = label_b if verdict_norm == "STAT_WIN" else (label_a if verdict_norm == "STAT_REGRESSION" else "TIE")

    backend_a_summary = {
        "label": label_a,
        "binary": Path(bin_a).name,
        "mean_tok_s": round(float(ab_stats.mean_off), 2),
        "std_tok_s": round(float(ab_stats.std_off), 3),
        "cv_pct": round(float(ab_stats.cv_off_pct), 2),
        "mean_watts": a_mean_w,
        "joules_per_tok": a_j_tok,
        "tok_per_joule": a_tok_j,
        "samples_tok_s": a_tok_s,
    }
    backend_b_summary = {
        "label": label_b,
        "binary": Path(bin_b).name,
        "mean_tok_s": round(float(ab_stats.mean_on), 2),
        "std_tok_s": round(float(ab_stats.std_on), 3),
        "cv_pct": round(float(ab_stats.cv_on_pct), 2),
        "mean_watts": b_mean_w,
        "joules_per_tok": b_j_tok,
        "tok_per_joule": b_tok_j,
        "samples_tok_s": b_tok_s,
    }

    best_backend = (
        backend_b_summary
        if backend_b_summary["mean_tok_s"] >= backend_a_summary["mean_tok_s"]
        else backend_a_summary
    )

    stats_block = {
        "n_pairs": ab_stats.n_pairs,
        "schedule_orders": list(ab_stats.pair_orders),
        "schedule_str": sched["schedule_str"],
        "mean_delta_b_vs_a_pct": ab_stats.mean_delta_pct,
        "median_delta_pct": ab_stats.median_delta_pct,
        "t_ci95_low_pct": ab_stats.t_ci95_low_pct,
        "t_ci95_high_pct": ab_stats.t_ci95_high_pct,
        "boot_ci95_low_pct": ab_stats.boot_ci95_low_pct,
        "boot_ci95_high_pct": ab_stats.boot_ci95_high_pct,
        "perm_p_two_sided": ab_stats.perm_p_two_sided,
        "wins_b_over_a": ab_stats.wins,
        "observed_mde95_pct": ab_stats.observed_mde95_pct,
        "raw_stat_verdict": ab_stats.stat_verdict,
        "verdict": verdict_norm,
        "winner": winner_label,
        "summary_line": ascii_clean(ab_stats.summary_line),
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "bench",
        "hardware": "AMD Strix Halo (gfx1151, 128 GiB LPDDR5X UMA)",
        "model_name": ascii_clean(inferred_name),
        "model_file": Path(model_path).name,
        "power_source": power_source,
        "bench_config": {
            "ngl": int(ngl),
            "n_prompt_decode": int(n_prompt_decode),
            "n_gen_decode": int(n_gen_decode),
            "no_mmap": bool(no_mmap),
            "flash_attn": bool(flash_attn),
            "kv_type": kv_type,
        },
        "backend_a": backend_a_summary,
        "backend_b": backend_b_summary,
        "best_backend": {
            "label": best_backend["label"],
            "mean_tok_s": best_backend["mean_tok_s"],
            "mean_watts": best_backend["mean_watts"],
            "joules_per_tok": best_backend["joules_per_tok"],
            "tok_per_joule": best_backend["tok_per_joule"],
        },
        "paired_stats": stats_block,
        "pairs": pair_records,
        "verify_curve": verify_curve,
        "amdgcn_audit": amdgcn_audits,
    }


def format_bench_markdown(payload: Mapping[str, Any]) -> str:
    """Render a clean shareable Markdown scorecard from benchmark JSON payload."""
    a = payload["backend_a"]
    b = payload["backend_b"]
    st = payload["paired_stats"]
    lines = [
        f"# Strix Halo Day-1 X-Ray Scorecard: {payload['model_name']}",
        "",
        f"- Hardware: `{payload['hardware']}`",
        f"- Schedule: `N={st['n_pairs']}` alternating `{st['schedule_str']}` (`first-arm balanced`)",
        f"- Verdict (`{b['label']}` vs `{a['label']}`): **`{st['verdict']}`** (winner: `{st['winner']}`, "
        f"delta `{st['mean_delta_b_vs_a_pct']:+.2f}%`, 95% t-CI `[{st['t_ci95_low_pct']:+.2f}%, {st['t_ci95_high_pct']:+.2f}%]`, "
        f"p=`{st['perm_p_two_sided']:.4f}`)",
        "",
        "| Backend | Decode (tok/s) | CV% | Mean Power (W) | Energy (J/tok) | Efficiency (tok/J) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in (a, b):
        w_str = f"{arm['mean_watts']:.2f}" if arm["mean_watts"] is not None else "N/A"
        j_str = f"{arm['joules_per_tok']:.4f}" if arm["joules_per_tok"] is not None else "N/A"
        tj_str = f"{arm['tok_per_joule']:.3f}" if arm["tok_per_joule"] is not None else "N/A"
        lines.append(
            f"| {arm['label']} | {arm['mean_tok_s']:.2f} | {arm['cv_pct']:.2f}% | {w_str} | {j_str} | {tj_str} |"
        )

    vcurve = payload.get("verify_curve") or []
    if vcurve:
        lines.extend(
            [
                "",
                "## Speculative Verify Latency Curve `c(B=1..8)`",
                "",
                f"| Batch B | {a['label']} (ms) | {b['label']} (ms) | {a['label']} c(B)/c(1) | {b['label']} c(B)/c(1) |",
                "| ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for pt in vcurve:
            lines.append(
                f"| {pt['batch_b']} | {pt['a_ms']:.3f} | {pt['b_ms']:.3f} | {pt['a_norm']:.3f}x | {pt['b_norm']:.3f}x |"
            )

    audits = payload.get("amdgcn_audit") or []
    if audits:
        lines.extend(["", "## AMDGCN Kernel Register & Spill Audit", ""])
        for aud in audits:
            lines.append(
                f"- `{aud['binary']}` (`{aud['status']}`): kernels=`{aud.get('n_kernels_audited', 0)}`, "
                f"max_vgprs=`{aud.get('max_vgprs', 0)}`, max_sgprs=`{aud.get('max_sgprs', 0)}`, "
                f"scratch_spill_ops=`{aud.get('total_scratch_spill_ops', 0)}`"
            )

    lines.append("")
    lines.append("Reproduced with `rooflab/kits/strix_halo` (https://github.com/scientist42-lab/rooflab).")
    return ascii_clean("\n".join(lines) + "\n")


def _extract_strix_models_for_chart(data: Mapping[str, Any]) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], str, str]:
    models_map: dict[str, dict[str, Any]] = {}
    label_a = "Vulkan_RADV"
    label_b = "ROCm_HIP"
    if isinstance(data.get("models"), list) and data["models"]:
        first = data["models"][0]
        label_a = str(first.get("backend_a", {}).get("label", label_a))
        label_b = str(first.get("backend_b", {}).get("label", label_b))
        curve = list(first.get("verify_curve") or data.get("verify_curve") or [])
        for entry in data["models"]:
            mname = str(entry.get("model_name", "Unknown"))
            ba = entry.get("backend_a", {})
            bb = entry.get("backend_b", {})
            best = entry.get("best_backend", {})
            tok_a = float(ba.get("mean_tok_s", 0.0) or 0.0)
            tok_b = float(bb.get("mean_tok_s", 0.0) or 0.0)
            best_tok = float(best.get("mean_tok_s") or max(tok_a, tok_b))
            models_map[mname] = {
                "tok_s": best_tok,
                "a_tok_s": tok_a,
                "b_tok_s": tok_b,
                "a_j_tok": ba.get("joules_per_tok"),
                "b_j_tok": bb.get("joules_per_tok"),
                "best_j_tok": best.get("joules_per_tok"),
            }
        return models_map, curve, label_a, label_b

    mname = str(data.get("model_name", "Qwen3.6-35B"))
    ba = data.get("backend_a", {})
    bb = data.get("backend_b", {})
    best = data.get("best_backend", {})
    label_a = str(ba.get("label", label_a))
    label_b = str(bb.get("label", label_b))
    tok_a = float(ba.get("mean_tok_s", 0.0) or 0.0)
    tok_b = float(bb.get("mean_tok_s", 0.0) or 0.0)
    best_tok = float(best.get("mean_tok_s") or max(tok_a, tok_b))
    models_map[mname] = {
        "tok_s": best_tok,
        "a_tok_s": tok_a,
        "b_tok_s": tok_b,
        "a_j_tok": ba.get("joules_per_tok"),
        "b_j_tok": bb.get("joules_per_tok"),
        "best_j_tok": best.get("joules_per_tok"),
    }
    curve = list(data.get("verify_curve") or [])
    return models_map, curve, label_a, label_b


def generate_comparison_chart(
    json_path: str | Path,
    *,
    out_prefix: str | Path | None = None,
    dpi: int = 300,
) -> dict[str, Any]:
    """Generate Okabe-Ito 300 DPI PNG + SVG 3-hardware showdown figure."""
    if importlib.util.find_spec("matplotlib") is None:
        raise RuntimeError(
            "matplotlib is required for --compare-chart (install matplotlib, or run --doctor / --bench without it)."
        )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    src_path = Path(json_path)
    payload = json.loads(src_path.read_text(encoding="utf-8"))
    strix_models, verify_curve, label_a, label_b = _extract_strix_models_for_chart(payload)

    ordered_models = list(DEFAULT_MODEL_ORDER)
    for mname in strix_models:
        if mname not in ordered_models:
            ordered_models.append(mname)

    p52_vals = [VERIFIED_BASELINES["thinkpad_p52_sm61"]["models"].get(m, {}).get("tok_s") for m in ordered_models]
    rtx_b1_vals = [VERIFIED_BASELINES["rtx3090_fe_sm86"]["models"].get(m, {}).get("tok_s") for m in ordered_models]
    rtx_np4_vals = [VERIFIED_BASELINES["rtx3090_fe_sm86"]["models"].get(m, {}).get("tok_s_np4") for m in ordered_models]
    strix_a_vals = [strix_models.get(m, {}).get("a_tok_s") for m in ordered_models]
    strix_b_vals = [strix_models.get(m, {}).get("b_tok_s") for m in ordered_models]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.edgecolor": "#374151",
            "axes.linewidth": 0.9,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "svg.hashsalt": "orion-strix-halo",
            "svg.fonttype": "path",
        }
    )

    fig = plt.figure(figsize=(13.6, 6.4), dpi=int(dpi))
    gs = GridSpec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.0, 1.05], wspace=0.28, hspace=0.42)
    ax_decode = fig.add_subplot(gs[:, 0])
    ax_eff = fig.add_subplot(gs[0, 1])
    ax_curve = fig.add_subplot(gs[1, 1])

    for ax in (ax_decode, ax_eff, ax_curve):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#E5E7EB", linestyle="--", linewidth=0.7, zorder=0)

    x_idx = list(range(len(ordered_models)))
    width = 0.20

    def _plot_bar_group(offset: float, vals: Sequence[float | None], color: str, label: str, hatch: str | None = None) -> None:
        xs = [x + offset for x, v in zip(x_idx, vals) if v is not None and v > 0.0]
        ys = [float(v) for v in vals if v is not None and v > 0.0]
        if not xs:
            return
        bars = ax_decode.bar(
            xs,
            ys,
            width=width * 0.92,
            color=color,
            edgecolor="#1F2937",
            linewidth=0.6,
            label=label,
            hatch=hatch,
            zorder=3,
        )
        for bar, yv in zip(bars, ys):
            ax_decode.text(
                bar.get_x() + bar.get_width() / 2.0,
                yv + 6.0,
                f"{yv:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color=OKABE_ITO["dark"],
                rotation=90 if yv > 95.0 else 0,
            )

    _plot_bar_group(-1.5 * width, p52_vals, OKABE_ITO["orange"], "ThinkPad P52 (sm_61 + DDR4)")
    _plot_bar_group(-0.5 * width, rtx_b1_vals, OKABE_ITO["bluish_green"], "RTX 3090 FE (300W, B=1)")
    _plot_bar_group(0.5 * width, strix_a_vals, OKABE_ITO["blue"], f"Strix Halo ({label_a})")
    _plot_bar_group(1.5 * width, strix_b_vals, OKABE_ITO["vermilion"], f"Strix Halo ({label_b})")

    for i, np4_v in enumerate(rtx_np4_vals):
        if np4_v is not None and np4_v > 0.0:
            ax_decode.plot(
                i - 0.5 * width,
                float(np4_v),
                marker="D",
                markersize=5.5,
                color=OKABE_ITO["dark"],
                markerfacecolor=OKABE_ITO["yellow"],
                zorder=4,
                label="RTX 3090 -np 4 peak" if i == 0 else None,
            )
            ax_decode.text(
                i - 0.5 * width,
                float(np4_v) + 12.0,
                f"-np4 {float(np4_v):.1f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=OKABE_ITO["dark"],
            )

    all_y = [float(v) for seq in (p52_vals, rtx_b1_vals, rtx_np4_vals, strix_a_vals, strix_b_vals) for v in seq if v]
    y_max = max(all_y) * 1.18 if all_y else 120.0
    ax_decode.set_ylim(0.0, y_max)
    ax_decode.set_xticks(x_idx)
    ax_decode.set_xticklabels(ordered_models, fontsize=9.2)
    ax_decode.set_ylabel("Decode Throughput (tok/s)")
    ax_decode.set_title("A. Decode Throughput: P52 vs RTX 3090 vs Strix Halo")
    ax_decode.legend(frameon=False, fontsize=8.2, loc="upper right")

    eff_labels: list[str] = []
    eff_vals: list[float] = []
    eff_colors: list[str] = []
    first_model = next(iter(strix_models.values()), {})
    first_name = next(iter(strix_models.keys()), "Qwen3.6-35B")
    p52_ref_tok = VERIFIED_BASELINES["thinkpad_p52_sm61"]["models"].get(first_name, {}).get("tok_s", 31.6)
    rtx_ref_tok = VERIFIED_BASELINES["rtx3090_fe_sm86"]["models"].get(first_name, {}).get("tok_s", 206.5)
    eff_labels.append(f"P52 (~75W)\n{first_name}")
    eff_vals.append(round(75.0 / float(p52_ref_tok), 3))
    eff_colors.append(OKABE_ITO["orange"])
    eff_labels.append(f"RTX 3090 (300W)\n{first_name}")
    eff_vals.append(round(300.0 / float(rtx_ref_tok), 3))
    eff_colors.append(OKABE_ITO["bluish_green"])
    if first_model.get("a_j_tok") is not None:
        eff_labels.append(f"Strix Halo\n{label_a}")
        eff_vals.append(float(first_model["a_j_tok"]))
        eff_colors.append(OKABE_ITO["blue"])
    if first_model.get("b_j_tok") is not None:
        eff_labels.append(f"Strix Halo\n{label_b}")
        eff_vals.append(float(first_model["b_j_tok"]))
        eff_colors.append(OKABE_ITO["vermilion"])

    ex = list(range(len(eff_labels)))
    ebars = ax_eff.bar(ex, eff_vals, width=0.52, color=eff_colors, edgecolor="#1F2937", linewidth=0.6, zorder=3)
    for bar, val in zip(ebars, eff_vals):
        ax_eff.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(eff_vals) * 0.03,
            f"{val:.2f} J/tok",
            ha="center",
            va="bottom",
            fontsize=8.2,
        )
    ax_eff.set_ylim(0.0, max(eff_vals) * 1.24 if eff_vals else 3.0)
    ax_eff.set_xticks(ex)
    ax_eff.set_xticklabels(eff_labels, fontsize=8.3)
    ax_eff.set_ylabel("Energy per Token (J/tok, lower better)")
    ax_eff.set_title("B1. Decode Energy Efficiency (J/tok)")

    if verify_curve:
        bs = [int(pt["batch_b"]) for pt in verify_curve]
        a_ms = [float(pt["a_ms"]) for pt in verify_curve]
        b_ms = [float(pt["b_ms"]) for pt in verify_curve]
        ax_curve.plot(bs, a_ms, marker="o", linewidth=2.0, color=OKABE_ITO["blue"], label=label_a, zorder=3)
        ax_curve.plot(bs, b_ms, marker="s", linewidth=2.0, color=OKABE_ITO["vermilion"], label=label_b, zorder=3)
        ax_curve.set_xticks(bs)
        ax_curve.set_xlabel("Speculative Verify Batch Size B (tokens)")
        ax_curve.set_ylabel("Verify Latency c(B) (ms)")
        ax_curve.set_title("B2. Speculative Verify Cost Curve c(B=1..8)")
        ax_curve.legend(frameon=False, fontsize=8.5, loc="upper left")
    else:
        ax_curve.text(0.5, 0.5, "No verify_curve points in JSON", ha="center", va="center", transform=ax_curve.transAxes)
        ax_curve.set_title("B2. Speculative Verify Cost Curve c(B=1..8)")

    fig.suptitle(
        "AMD Strix Halo (gfx1151 UMA) vs ThinkPad P52 & RTX 3090 FE",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    prefix = Path(out_prefix) if out_prefix is not None else src_path.with_name(f"{src_path.stem}_comparison")
    png_path = prefix.with_suffix(".png")
    svg_path = prefix.with_suffix(".svg")
    png_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(str(png_path), dpi=int(dpi), bbox_inches="tight", metadata={"Software": None})
    fig.savefig(str(svg_path), bbox_inches="tight", metadata={"Creator": None})
    plt.close(fig)

    strip_png_text_chunks(png_path)
    sanitize_svg_text(svg_path)

    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "compare-chart",
        "png_path": str(png_path),
        "svg_path": str(svg_path),
        "png_bytes": png_path.stat().st_size,
        "svg_bytes": svg_path.stat().st_size,
    }


def _mock_doctor_fixture(root: Path) -> tuple[Path, Path]:
    proc_root = root / "proc"
    sys_root = root / "sys"
    proc_root.mkdir(parents=True, exist_ok=True)
    (proc_root / "cmdline").write_text(
        "BOOT_IMAGE=/vmlinuz root=/dev/nvme0n1p2 amdgpu.gttsize=122880 ttm.pages_limit=31457280 amd_iommu=off quiet\n",
        encoding="utf-8",
    )
    (proc_root / "meminfo").write_text("MemTotal:       131800000 kB\n", encoding="utf-8")

    hwmon0 = sys_root / "class" / "drm" / "card0" / "device" / "hwmon" / "hwmon0"
    hwmon0.mkdir(parents=True, exist_ok=True)
    (sys_root / "class" / "drm" / "card0" / "device" / "vendor").write_text("0x1002\n", encoding="utf-8")
    (sys_root / "class" / "drm" / "card0" / "device" / "device").write_text("0x1586\n", encoding="utf-8")
    (sys_root / "class" / "drm" / "card0" / "device" / "mem_info_vram_total").write_text(str(512 * 1024 * 1024) + "\n", encoding="utf-8")
    (sys_root / "class" / "drm" / "card0" / "device" / "mem_info_gtt_total").write_text(str(120 * 1024 * 1024 * 1024) + "\n", encoding="utf-8")
    (sys_root / "class" / "drm" / "card0" / "device" / "gpu_busy_percent").write_text("0\n", encoding="utf-8")
    (hwmon0 / "name").write_text("amdgpu\n", encoding="utf-8")
    (hwmon0 / "power1_average").write_text("68000000\n", encoding="utf-8")
    return proc_root, sys_root


_SAMPLE_AMDGCN_KERNEL = """\
.amdhsa_kernel moe_q4k_gfx1151
\t.amdhsa_next_free_vgpr 96
\t.amdhsa_next_free_sgpr 64
\t.amdhsa_group_segment_fixed_size 4096
; kernel body
\tbuffer_load_ushort v4, v2, s[0:3], 0 offen
\ts_waitcnt vmcnt(0)
\tscratch_store_dword off, v4, off
\ts_barrier
\tv_fma_f32 v6, v4, v5, v6
\ts_endpgm
"""


def run_self_test() -> dict[str, Any]:
    """Run fast pure-CPU offline self-test (<5s) exercising all X-Ray subcommands."""
    with tempfile.TemporaryDirectory(prefix="strix_selftest_") as tmp_dir:
        tmp = Path(tmp_dir)
        proc_root, sys_root = _mock_doctor_fixture(tmp)

        def _fake_which(name: str) -> str | None:
            known = {
                "vulkaninfo": "vulkaninfo",
                "rocminfo": "rocminfo",
                "rocm-smi": "rocm-smi",
                "llama-bench": "llama-bench",
                "rocobjdump": "rocobjdump",
            }
            return known.get(name)

        def _fake_runner(argv: Sequence[str], _timeout: int) -> tuple[int, str, str]:
            cmd0 = Path(argv[0]).name
            if cmd0 == "vulkaninfo":
                return 0, "GPU0: AMD Radeon Graphics (RADV GFX1151)\ndriverName = radv\n", ""
            if cmd0 == "rocminfo":
                return 0, "Agent 1\n  Name: gfx1151\n", ""
            if cmd0 == "rocobjdump":
                return 0, _SAMPLE_AMDGCN_KERNEL, ""

            n_prompt = 0
            n_gen = 128
            for idx, tok in enumerate(argv):
                if tok == "-p" and idx + 1 < len(argv):
                    n_prompt = int(argv[idx + 1])
                elif tok == "-n" and idx + 1 < len(argv):
                    n_gen = int(argv[idx + 1])
            is_b = "rocm" in Path(argv[0]).name.lower()
            if n_prompt > 0 and n_gen == 1:
                ms = (14.0 + 1.45 * n_prompt) if not is_b else (12.2 + 1.15 * n_prompt)
                row = [{"n_prompt": n_prompt, "n_gen": 1, "avg_ns": int(ms * 1_000_000.0)}]
                return 0, json.dumps(row), ""
            tok_s = 72.4 if is_b else 65.8
            row = [{"n_prompt": 0, "n_gen": n_gen, "avg_ts": tok_s, "avg_ns": int((n_gen / tok_s) * 1e9)}]
            return 0, json.dumps(row), ""

        doc_res = run_doctor(proc_root=proc_root, sys_root=sys_root, which_fn=_fake_which, cmd_runner=_fake_runner)
        assert doc_res["overall_status"] == "PASS", f"Expected doctor PASS, got {doc_res}"

        asm_path = tmp / "sample_gfx1151.s"
        asm_path.write_text(_SAMPLE_AMDGCN_KERNEL, encoding="utf-8")

        bin_a = tmp / "llama-bench-vk"
        bin_b = tmp / "llama-bench-rocm"
        bin_a.write_text("#!/bin/sh\n", encoding="utf-8")
        bin_b.write_text("#!/bin/sh\n", encoding="utf-8")

        bench_res = run_benchmark(
            model_path=str(tmp / "Qwen3.6-35B-A3B-Q4_K_M.gguf"),
            bin_a=str(bin_a),
            bin_b=str(bin_b),
            model_name="Qwen3.6-35B",
            n_pairs=6,
            audit_binaries=[str(asm_path)],
            power_interval_sec=0.05,
            sys_root=sys_root,
            which_fn=_fake_which,
            cmd_runner=_fake_runner,
        )
        assert bench_res["paired_stats"]["verdict"] == "STAT_WIN"
        assert bench_res["backend_a"]["joules_per_tok"] is not None
        assert len(bench_res["verify_curve"]) == 8
        assert bench_res["amdgcn_audit"][0]["max_vgprs"] == 96
        assert bench_res["amdgcn_audit"][0]["total_scratch_spill_ops"] == 1

        json_text = strict_json_dumps(bench_res)
        md_text = format_bench_markdown(bench_res)
        assert "\u2014" not in json_text and "\u2013" not in json_text
        assert "\u2014" not in md_text and "\u2013" not in md_text

        json_path = tmp / "strix_halo_xray.json"
        atomic_write_text(json_path, json_text)

        chart_status = "SKIPPED_NO_MATPLOTLIB"
        if importlib.util.find_spec("matplotlib") is not None:
            chart_res = generate_comparison_chart(json_path, out_prefix=tmp / "strix_showdown", dpi=150)
            png_raw = Path(chart_res["png_path"]).read_bytes()
            for chunk in _PNG_FORBIDDEN_CHUNKS:
                assert chunk not in png_raw, f"Unexpected PNG chunk {chunk!r}"
            svg_raw = Path(chart_res["svg_path"]).read_text(encoding="utf-8")
            assert "\u2014" not in svg_raw and "\u2013" not in svg_raw
            chart_status = "PASS"

        return {
            "schema_version": SCHEMA_VERSION,
            "mode": "self-test",
            "status": "PASS",
            "doctor_overall": doc_res["overall_status"],
            "bench_verdict": bench_res["paired_stats"]["verdict"],
            "amdgcn_max_vgprs": bench_res["amdgcn_audit"][0]["max_vgprs"],
            "chart_status": chart_status,
        }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AMD Strix Halo (gfx1151) Day-1 X-Ray, Benchmark & 3-Hardware Comparison Kit",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--doctor", action="store_true", help="Run read-only Day-1 Strix Halo diagnostics.")
    mode.add_argument("--bench", action="store_true", help="Run paired N=6 AB/BA llama-bench + power + c(B=1..8).")
    mode.add_argument("--compare-chart", metavar="JSON", help="Plot 3-hardware Okabe-Ito comparison PNG + SVG.")
    mode.add_argument("--self-test", action="store_true", help="Run fast pure-CPU offline self-test.")

    parser.add_argument("--model", help="Path to GGUF model for --bench.")
    parser.add_argument("--model-name", help="Display model name (e.g. Qwen3.6-35B).")
    parser.add_argument("--bin-a", default="llama-bench", help="Backend A llama-bench binary (default: Vulkan_RADV).")
    parser.add_argument("--bin-b", default="llama-bench", help="Backend B llama-bench binary (default: ROCm_HIP).")
    parser.add_argument("--label-a", default="Vulkan_RADV", help="Label for Backend A.")
    parser.add_argument("--label-b", default="ROCm_HIP", help="Label for Backend B.")
    parser.add_argument("--pairs", type=int, default=6, help="Number of AB/BA pairs (default: 6).")
    parser.add_argument("--ngl", type=int, default=99, help="GPU layers offload count (default: 99).")
    parser.add_argument("--n-prompt-decode", type=int, default=0, help="Prompt tokens during decode pass (default: 0).")
    parser.add_argument("--n-gen-decode", type=int, default=128, help="Generated tokens per decode pass (default: 128).")
    parser.add_argument("--verify-batches", default="1,2,3,4,5,6,7,8", help="Comma-separated B values for c(B) curve.")
    parser.add_argument("--skip-verify-curve", action="store_true", help="Skip c(B=1..8) verify sweep.")
    parser.add_argument("--audit-binary", action="append", default=[], help="Optional .so/.hsaco/.s for AMDGCN audit.")
    parser.add_argument("--kv-type", default="q8_0", help="KV cache type passed to -ctk/-ctv (default: q8_0).")
    parser.add_argument("--allow-mmap", action="store_true", help="Do not pass -mmp 0 (default disables mmap).")
    parser.add_argument("--no-flash-attn", action="store_true", help="Do not pass -fa 1.")
    parser.add_argument("--extra-args-a", default="", help="Extra space-separated args for Backend A.")
    parser.add_argument("--extra-args-b", default="", help="Extra space-separated args for Backend B.")
    parser.add_argument("--out-json", help="Output JSON file path.")
    parser.add_argument("--out-md", help="Output Markdown scorecard path (for --bench).")
    parser.add_argument("--out-prefix", help="Output PNG/SVG path prefix (for --compare-chart).")
    parser.add_argument("--dpi", type=int, default=300, help="Chart PNG DPI (default: 300).")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    disable_core_dumps()
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.self_test:
        res = run_self_test()
        sys.stdout.write(strict_json_dumps(res))
        return 0

    if args.doctor:
        doc = run_doctor()
        sys.stdout.write(format_doctor_text(doc))
        if args.out_json:
            atomic_write_text(Path(args.out_json), strict_json_dumps(doc))
        return 0

    if args.bench:
        if not args.model:
            parser.error("--bench requires --model <path-to-model.gguf>")
        batches = (
            ()
            if args.skip_verify_curve
            else tuple(int(tok.strip()) for tok in str(args.verify_batches).split(",") if tok.strip())
        )
        res = run_benchmark(
            model_path=args.model,
            bin_a=args.bin_a,
            bin_b=args.bin_b,
            model_name=args.model_name,
            label_a=args.label_a,
            label_b=args.label_b,
            n_pairs=args.pairs,
            ngl=args.ngl,
            n_prompt_decode=args.n_prompt_decode,
            n_gen_decode=args.n_gen_decode,
            verify_batches=batches,
            audit_binaries=args.audit_binary,
            no_mmap=not args.allow_mmap,
            flash_attn=not args.no_flash_attn,
            kv_type=args.kv_type,
            extra_args_a=tuple(args.extra_args_a.split()) if args.extra_args_a else (),
            extra_args_b=tuple(args.extra_args_b.split()) if args.extra_args_b else (),
        )
        md_text = format_bench_markdown(res)
        json_text = strict_json_dumps(res)
        out_json = Path(args.out_json) if args.out_json else Path("strix_halo_xray.json")
        out_md = Path(args.out_md) if args.out_md else out_json.with_suffix(".md")
        atomic_write_text(out_json, json_text)
        atomic_write_text(out_md, md_text)
        sys.stdout.write(md_text)
        return 0

    if args.compare_chart:
        chart_res = generate_comparison_chart(
            args.compare_chart,
            out_prefix=args.out_prefix,
            dpi=args.dpi,
        )
        sys.stdout.write(strict_json_dumps(chart_res))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
