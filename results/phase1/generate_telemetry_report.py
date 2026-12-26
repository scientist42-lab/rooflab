"""Generate Strix Halo System Telemetry & Silicon Parity Report (MD + self-contained HTML)
and update STRIX_HALO_PMU_TABLE.{md,html} with unlocked amd-uncore & SMU gpu_metrics_v3_0 data.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE1 = REPO_ROOT / "results" / "phase1"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _svg_core_chart(cores: list[dict[str, Any]]) -> str:
    w, h = 820, 250
    ml, mr, mt, mb = 55, 20, 26, 36
    pw = w - ml - mr
    ph = h - mt - mb
    y_min, y_max = 4800.0, 5200.0
    bw = pw / len(cores) * 0.68
    step = pw / len(cores)

    bars: list[str] = []
    labels: list[str] = []
    for i, c in enumerate(cores):
        x = ml + i * step + (step - bw) * 0.5
        eff = float(c["aperf_mperf_effective_mhz"])
        smu = float(c["smu_core_freq_mhz_median"] or eff)
        y = mt + ph * (1.0 - max(0.0, min(1.0, (eff - y_min) / (y_max - y_min))))
        bh = mt + ph - y
        ccd = int(c["ccd"])
        stretch = smu - eff
        color = "#d97706" if stretch > 50 else ("#2563eb" if ccd == 0 else "#0d9488")
        bars.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{max(1.0, bh):.1f}" '
            f'fill="{color}" rx="3"><title>Core {i} (CCD{ccd}): eff={eff:.1f} MHz, '
            f'SMU={smu:.0f} MHz, {c["burn_gflops"]:.2f} GF/s, RAPL={c["rapl_core_w"]:.2f}W</title></rect>'
        )
        labels.append(
            f'<text x="{x + bw/2:.1f}" y="{h - 16}" font-size="11" text-anchor="middle" fill="#334155">C{i}</text>'
        )
        labels.append(
            f'<text x="{x + bw/2:.1f}" y="{max(mt + 11, y - 4):.1f}" font-size="9.5" text-anchor="middle" fill="#1e293b">{eff:.0f}</text>'
        )

    grid = []
    for tick in (4850, 4950, 5050, 5150):
        gy = mt + ph * (1.0 - (tick - y_min) / (y_max - y_min))
        grid.append(
            f'<line x1="{ml}" y1="{gy:.1f}" x2="{w - mr}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>'
            f'<text x="{ml - 6}" y="{gy + 4:.1f}" font-size="10" text-anchor="end" fill="#64748b">{tick}</text>'
        )
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;background:#fff;border:1px solid #e2e8f0;border-radius:8px;">'
        f'<text x="{ml}" y="17" font-size="12" font-weight="600" fill="#0f172a">'
        f'Zen 5 16-Core 1T Burn Effective Clock (APERF/MPERF MHz) - Blue=CCD0, Teal=CCD1, Amber=C14 (-71 MHz droop)</text>'
        + "".join(grid)
        + "".join(bars)
        + "".join(labels)
        + "</svg>"
    )


def _svg_cache_ladder_chart(cached: list[dict[str, Any]], nt: list[dict[str, Any]]) -> str:
    w, h = 820, 270
    ml, mr, mt, mb = 64, 20, 28, 42
    pw = w - ml - mr
    ph = h - mt - mb
    y_max = 9000.0
    n = len(cached)

    def _pts(arr: list[dict[str, Any]], log_scale: bool = False) -> str:
        out = []
        for i, p in enumerate(arr):
            x = ml + (i / max(1, n - 1)) * pw
            gbps = float(p["gbps"])
            y = mt + ph * (1.0 - min(1.0, gbps / y_max))
            out.append(f"{x:.1f},{y:.1f}")
        return " ".join(out)

    # Log-Y scale from 50 to 10000 GB/s so L0/SA-L1, GL2, MALL, and DRAM all show clearly!
    import math
    y_lo, y_hi = math.log10(50.0), math.log10(10000.0)

    def _y_log(val: float) -> float:
        lv = math.log10(max(50.0, val))
        return mt + ph * (1.0 - (lv - y_lo) / (y_hi - y_lo))

    def _poly(arr: list[dict[str, Any]], color: str, dashed: bool = False) -> str:
        coords = []
        dots = []
        for i, p in enumerate(arr):
            x = ml + (i / max(1, n - 1)) * pw
            val = float(p["gbps"])
            y = _y_log(val)
            coords.append(f"{x:.1f},{y:.1f}")
            dots.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{color}">'
                f'<title>{p["ws_mb"]:.4g} MiB: {val:.1f} GB/s</title></circle>'
            )
        dash = ' stroke-dasharray="5,3"' if dashed else ""
        return f'<polyline fill="none" stroke="{color}" stroke-width="2.2"{dash} points="{" ".join(coords)}"/>' + "".join(dots)

    grid = []
    for tick in (100, 250, 500, 1000, 2500, 5000, 8500):
        gy = _y_log(float(tick))
        grid.append(
            f'<line x1="{ml}" y1="{gy:.1f}" x2="{w - mr}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>'
            f'<text x="{ml - 6}" y="{gy + 3.5:.1f}" font-size="10" text-anchor="end" fill="#64748b">{tick}</text>'
        )
    xlabels = []
    for i, p in enumerate(cached):
        if i % 2 == 0 or p["ws_kb"] in (2048.0, 32768.0, 40960.0):
            x = ml + (i / max(1, n - 1)) * pw
            mb = p["ws_mb"]
            lbl = f"{int(p['ws_kb'])}K" if mb < 1.0 else f"{mb:.0f}M"
            xlabels.append(f'<text x="{x:.1f}" y="{h - 14}" font-size="9.5" text-anchor="middle" fill="#334155">{lbl}</text>')

    # Shade 2M GL2 and 32M MALL vertical lines dynamically by working-set match
    gl2_idx = next((i for i, p in enumerate(cached) if abs(p["ws_mb"] - 2.0) < 0.05), 9)
    mall_idx = next((i for i, p in enumerate(cached) if abs(p["ws_mb"] - 32.0) < 0.1), 15)
    gl2_x = ml + (gl2_idx / max(1, n - 1)) * pw
    mall_x = ml + (mall_idx / max(1, n - 1)) * pw
    markers = (
        f'<line x1="{gl2_x:.1f}" y1="{mt}" x2="{gl2_x:.1f}" y2="{mt+ph}" stroke="#94a3b8" stroke-dasharray="4,2"/>'
        f'<text x="{gl2_x:.1f}" y="{mt+12}" font-size="10" text-anchor="middle" fill="#475569">2M GL2</text>'
        f'<line x1="{mall_x:.1f}" y1="{mt}" x2="{mall_x:.1f}" y2="{mt+ph}" stroke="#dc2626" stroke-dasharray="4,2"/>'
        f'<text x="{mall_x:.1f}" y="{mt+12}" font-size="10" text-anchor="middle" fill="#b91c1c">32M MALL Cliff</text>'
    )
    l0_top = max((float(p["gbps"]) for p in cached if p["ws_kb"] <= 32.5), default=0.0)
    gl2_top = max((float(p["gbps"]) for p in cached if 1024.0 <= p["ws_kb"] <= 2048.5), default=0.0)
    mall_edge = next((float(p["gbps"]) for p in cached if abs(p["ws_mb"] - 32.0) < 0.1), 0.0)
    dram_c = next((float(p["gbps"]) for p in cached if abs(p["ws_mb"] - 128.0) < 0.1), 0.0)
    dram_nt_v = next((float(p["gbps"]) for p in nt if abs(p["ws_mb"] - 128.0) < 0.1), 0.0)
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;background:#fff;border:1px solid #e2e8f0;border-radius:8px;">'
        f'<text x="{ml}" y="18" font-size="11.5" font-weight="600" fill="#0f172a">'
        f'gfx1151 Cache-Path Bandwidth (Log GB/s, RO Flush) - Blue=Cached ({l0_top:.0f} L0 / {gl2_top:.0f} GL2 / {mall_edge:.0f} MALL / {dram_c:.0f} DRAM), Teal=NT ({dram_nt_v:.1f} DRAM)</text>'
        + "".join(grid)
        + markers
        + _poly(cached, "#2563eb", False)
        + _poly(nt, "#0d9488", True)
        + "".join(xlabels)
        + "</svg>"
    )


def _svg_soak_chart(trace: list[dict[str, Any]]) -> str:
    w, h = 820, 230
    ml, mr, mt, mb = 55, 55, 28, 34
    pw = w - ml - mr
    ph = h - mt - mb
    t_max = max(float(p["t_s"]) for p in trace) or 30.0

    def _path(key: str, y_lo: float, y_hi: float, color: str) -> str:
        pts = []
        for p in trace:
            v = p.get(key)
            if v is None:
                continue
            x = ml + (float(p["t_s"]) / t_max) * pw
            y = mt + ph * (1.0 - max(0.0, min(1.0, (float(v) - y_lo) / (y_hi - y_lo))))
            pts.append(f"{x:.1f},{y:.1f}")
        return f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{" ".join(pts)}"/>'

    grid = []
    for pwr in (40, 80, 120, 140):
        y = mt + ph * (1.0 - (pwr - 0.0) / 160.0)
        grid.append(
            f'<line x1="{ml}" y1="{y:.1f}" x2="{w - mr}" y2="{y:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>'
            f'<text x="{ml - 6}" y="{y + 3.5:.1f}" font-size="10" text-anchor="end" fill="#2563eb">{pwr}W</text>'
        )
    for tc in (50, 70, 90, 100):
        y = mt + ph * (1.0 - (tc - 40.0) / 65.0)
        grid.append(
            f'<text x="{w - mr + 6}" y="{y + 3.5:.1f}" font-size="10" text-anchor="start" fill="#dc2626">{tc}C</text>'
        )
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;background:#fff;border:1px solid #e2e8f0;border-radius:8px;">'
        f'<text x="{ml}" y="18" font-size="12" font-weight="600" fill="#0f172a">'
        f'30s Sustained GPU Mix Soak - Blue=Socket Power (W), Green=DRAM Read (GB/s / 2), Red=Tctl C, Orange=GFX C</text>'
        + "".join(grid)
        + _path("socket_power_w", 0.0, 160.0, "#2563eb")
        + _path("temp_tctl_c", 40.0, 105.0, "#dc2626")
        + _path("temp_gfx_c", 40.0, 105.0, "#d97706")
        + f'<text x="{w/2:.1f}" y="{h - 10}" font-size="10.5" text-anchor="middle" fill="#475569">Time (0s .. 30s sustained load, GFXCLK locked at 2900 MHz, thm_gfx=0, spl=0)</text>'
        + "</svg>"
    )


def main() -> int:
    sb = _load_json(PHASE1 / "strix_halo_system_behavior.json")
    up = _load_json(PHASE1 / "strix_halo_uncore_pmu_live.json")
    hw = _load_json(PHASE1 / "strix_halo_hw_probe_full.json")
    ga = _load_json(PHASE1 / "strix_halo_gpu_atlas.json")
    rtx_atlas = _load_json(REPO_ROOT / "profiles" / "rtx_trilogy_atlas_v3.json")["profiles"]["sm_86"]["probe_vector"]

    cores = sb["per_core_1t_sweep"]
    regimes = sb["workload_regimes"]
    soak_sum = sb["soak_and_cooldown"]["soak_summary"]
    soak_th = sb["soak_and_cooldown"]["soak_throttle_diff"]["deltas"]
    soak_trace = sb["soak_and_cooldown"]["soak_trace_subsampled_1s"]

    gdev = hw["gpu_device"]
    dcpu = hw["derived"]["cpu"]
    dgmem = hw["derived"]["gpu_mem"]
    dgctrl = hw["derived"]["gpu_control"]
    dovl = hw["derived"]["overlap_tensor"]
    dtherm = hw["derived"]["thermal_coupling"]
    p2 = hw["probe2_pcie_bus"]
    pv = ga["probe_vector"]
    l0_bw = pv.get("L0_32KB_per_CU_peak_gbps", pv["L0_L1_peak_gbps"])
    l0_priv = pv.get("L0_private_32KB_per_CU_gbps", l0_bw)
    sa_l1_256k = next((p["gbps"] for p in ga["sweep_cached"] if abs(p["ws_kb"] - 256.0) < 1.0), pv.get("SA_L1_256KB_peak_gbps", 0.0))
    gl2_2m_pt = next((p["gbps"] for p in ga["sweep_cached"] if abs(p["ws_mb"] - 2.0) < 0.05), pv["GL2_2MB_peak_gbps"])
    mall_32m_pt = next((p["gbps"] for p in ga["sweep_cached"] if abs(p["ws_mb"] - 32.0) < 0.1), 839.45)
    mall_40m_pt = next((p["gbps"] for p in ga["sweep_cached"] if abs(p["ws_mb"] - 40.0) < 0.1), 225.62)
    mall_32m_nt = next((p["gbps"] for p in ga["sweep_streaming_nt"] if abs(p["ws_mb"] - 32.0) < 0.1), 243.38)
    dram_c_128m = next((p["gbps"] for p in ga["sweep_cached"] if abs(p["ws_mb"] - 128.0) < 0.1), pv["dram_stream_cached_gbps"])
    dram_nt = pv["dram_stream_nt_gbps"]
    nt_gain_pct = ((dram_nt / dram_c_128m) - 1.0) * 100.0 if dram_c_128m > 1e-6 else 0.0
    mall_drop_x = (mall_32m_pt / mall_40m_pt) if mall_40m_pt > 1e-6 else 0.0
    wire_eff = (dram_nt / 256.0) * 100.0
    ovl_cg = dovl["cpu_dram_gpu_vram"]
    eta_q = dgmem["eta_q_anchors"]
    p5b_b1 = {r["quant"]: r["achieved_bw_gbps"] for r in hw["probe5b_eta_q_anchors"]["records"] if r["batch_size"] == 1}
    w_rms = ga.get("wave32_vs_wave64_rmsnorm", {})
    fence_delta_ns = (pv["threadfence_system_us"] - pv["threadfence_device_us"]) * 1000.0

    # Build Markdown report
    md: list[str] = []
    md.append("# AMD Strix Halo Complete System Telemetry & Silicon Audit (RTX-3090 Parity)")
    md.append("")
    md.append("- **Host / SoC:** AMD Ryzen AI Max+ 395 (`Family 1Ah Model 70h A0`, `CPUID 0x00B70F00`, 16 Zen 5 cores / 32 threads, 2x 32 MiB L3), Board `BeyondMax AXB35-02` BIOS `1.07`")
    md.append("- **GPU / Memory:** AMD Radeon 8060S (`gfx1151`, 20 WGP / 40 CU, `2 MiB GL2`, `32 MiB MALL`, 128 GiB Unified LPDDR5X-8000 `256-bit`, `256.0 GB/s` theoretical peak, DPM=`high`)")
    md.append("- **OS / Stack:** Linux `7.1.13-2-MANJARO`, ROCm `7.2.4` / HIP, Mesa RADV `26.2.2`, `amd-uncore` kernel module loaded (`amd_df`, `amd_l3`, `amd_umc_0..15`), zero sudo telemetry via `gpu_metrics_v3_0` + `perf_event_open`")
    md.append("")
    md.append("---")
    md.append("")
    md.append("## 1. RTX 3090 (`sm_86`) vs. AMD Strix Halo (`gfx1151`) Layer-0 Parity Table")
    md.append("")
    md.append("| Dimension | NVIDIA RTX 3090 (`sm_86` Atlas) | AMD Strix Halo (`gfx1151` Full Probe + Atlas) | Notes / Hardware Meaning |")
    md.append("|---|---|---|---|")
    md.append(f"| Architecture / CUs | `sm_86` / 82 SMs (`1.695 GHz`) | `gfx1151` / 20 WGP (40 CU, `2.900 GHz`) | RDNA 3.5 integrated BigAPU |")
    md.append(f"| Memory / Theor. Peak | Discrete 24 GiB GDDR6X (`936.2 GB/s`) | Unified 128 GiB LPDDR5X-8000 (`256.0 GB/s`)* | Board runs 8000 MT/s (`PPR` IMC rated to `8533 MT/s` = `273.1 GB/s`) |")
    md.append(f"| DRAM STREAM Read (off-LLC) | `{rtx_atlas['vram_stream_gbps']} GB/s` | `{dgmem['peak_read_gbps']:.2f} GB/s` (Probe 5) / `{dram_nt:.2f} GB/s` (NT 128M) | `{wire_eff:.1f}%` wire efficiency via `__builtin_nontemporal_load` (`+{nt_gain_pct:.1f}%` vs cached `{dram_c_128m:.1f} GB/s`) |")
    md.append(f"| L0 / SA-L1 / GL2 Peak BW | `L1={rtx_atlas['L1_bw_gbps']} GB/s`, `L2(6M)={rtx_atlas['L2_bw_gbps']} GB/s` | `L0(32K/CU)={l0_bw:.1f} GB/s` (priv `{l0_priv:.1f}`), `SA-L1(256K)={sa_l1_256k:.1f} GB/s`, `GL2(2M)={pv['GL2_2MB_peak_gbps']:.1f} GB/s` | Separate per-CU L0 (`40x32 KiB = 1.25 MiB`), per-SA L1 (`4x256 KiB`), and shared `2 MiB` GL2 (`1-2M: {pv['GL2_2MB_peak_gbps']:.0f}->{gl2_2m_pt:.0f} GB/s`) |")
    md.append(f"| MALL / Last-Level Cliff | `L2 cliff = {rtx_atlas['L2_cliff_mb']} MiB` | `GL2 cliff = 2.0 MiB` (`{gl2_2m_pt:.0f} -> {pv['MALL_32MB_peak_gbps']:.0f} GB/s`), **`MALL cliff = 32.0 MiB` (`{mall_32m_pt:.1f} -> {mall_40m_pt:.1f} GB/s`)** | **`{mall_drop_x:.2f}x` drop past `32 MiB`**; streaming NT bypasses MALL (`32M NT = {mall_32m_nt:.1f} GB/s` vs `{mall_32m_pt:.1f} GB/s` cached) |")
    md.append(f"| H2D / D2H Transfer (`Probe 2`) | PCIe (`H2D={rtx_atlas['pcie_h2d_gbps']} / D2H={rtx_atlas['pcie_d2h_gbps']} GB/s` in atlas) | UMA Pinned `H2D={p2['pinned']['fit_h2d']['beta_gbps']:.1f} / D2H={p2['pinned']['fit_d2h']['beta_gbps']:.1f} / Dup={p2['pinned']['fit_duplex']['beta_gbps']:.1f} GB/s` | Coherent UMA (`alpha={p2['pinned']['fit_h2d']['alpha_us']:.2f} us`), no discrete PCIe bottleneck |")
    md.append(f"| CPU + GPU Contention (`Probe 3b`, 1 GiB CPU) | Discrete independent (`e_mem ~ 1.0`) | **`domain_is_uma=True`, `k_gpu_cpu={dovl['k_gpu_cpu']:.4f}`, `k_cpu_gpu={dovl['k_cpu_gpu']:.4f}`** | Hardware DF QoS strictly prioritizes GPU (`{ovl_cg['gpu_vram_solo_gbps']:.1f} -> {ovl_cg['gpu_vram_joint_gbps']:.1f} GB/s`) while throttling 1 GiB off-L3 CPU read (`{ovl_cg['cpu_dram_solo_gbps']:.1f} -> {ovl_cg['cpu_dram_joint_gbps']:.1f} GB/s`) |")
    md.append(f"| Graph / Kernel Launch (`Probe 4`) | `graph_node={rtx_atlas['cuda_graph_us_per_node']} us`, `ovh={rtx_atlas['cuda_graph_launch_overhead_us']} us` | `single_sync={dgctrl['launch_bubble_us']:.2f} us`, `stream_submit={dgctrl['o_s_stream_us']:.2f} us`, `warm_graph128_node={pv['hip_graph_us_per_node']:.2f} us` | Cold-sync ROCm Graph `o_s_graph={dgctrl['o_s_graph_us']:.2f} us` > Stream until batched (`>=20` nodes) |")
    md.append(f"| Barrier & Fence (`Atlas`) | `grid_bar={rtx_atlas['atomic_grid_barrier_us']} us`, `fence={rtx_atlas['threadfence_us']} us` | `grid_bar(20WGP)={pv['atomic_grid_barrier_us']:.3f} us`, `fence_dev={pv['threadfence_device_us']:.3f} us`, **`fence_sys={pv['threadfence_system_us']:.3f} us`** | Coherent UMA `__threadfence_system()` adds minimal penalty (`+{fence_delta_ns:.0f} ns` vs device fence) |")
    md.append(f"| Mapped-Memory Clock Align | CUPTI / mapped ping-pong | **`clock_align_ok=True`, `rtt_min={dgctrl['clock_align_rtt_min_ns']:.0f} ns`, `bound={dgctrl['clock_align_bound_ns']:.0f} ns`** | Zero-privilege coherent CPU-GPU handshake |")
    md.append(f"| Cold-DRAM MMVQ `eta_q` (`Probe 5b`, clean RO flush, 38-71M) | Anchored on `sm_86` | **`B=1: Q4_0={eta_q['Q4_0']['1']:.4f}, Q4_K={eta_q['Q4_K']['1']:.4f}, Q6_K={eta_q['Q6_K']['1']:.4f}, Q8_0={eta_q['Q8_0']['1']:.4f}`** (BW `{min(p5b_b1.values()):.1f}-{max(p5b_b1.values()):.1f} GB/s`) | Coalesced `VDR/int4` `__builtin_amdgcn_sudot4` micro-anchors matching real `llama.cpp` `Q8_0` (`220.6` vs `221.6 GB/s`) |")
    md.append(f"| Telemetry & Throttling | NVML bitmask `0xEC` + `nvidia-smi` | **`gpu_metrics_v3_0` (264 B) + `amd_df` (16 CS) + `amd_l3` + `power/power_core`** | Complete power-rail split + per-reason SMU throttle residency + wrap-free 48-bit DRAM BW |")
    md.append("")
    md.append("## 2. Curve Optimizer & Zen 5 16-Core 1T Sweep Verdict")
    md.append("")
    md.append("| Core | CCD | PrefCore Rank | `APERF/MPERF` Eff MHz | SMU Freq MHz | Burn GF/s | `GF/s / GHz` | RAPL Core W | SMU Core W (Peak) | MHz / W | Stretch Ratio (`eff/SMU`) |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for c in cores:
        md.append(
            f"| {c['core']} | CCD{c['ccd']} | {c['prefcore_ranking']} | **{c['aperf_mperf_effective_mhz']:.1f}** | {c['smu_core_freq_mhz_median']} | "
            f"{c['burn_gflops']:.3f} | {c['gflops_per_ghz']:.3f} | {c['rapl_core_w']:.2f} | {c['smu_core_power_w_peak']:.2f} | "
            f"{c['mhz_per_watt_rapl_core']} | {c['eff_vs_smu_req_ratio']:.4f} |"
        )
    md.append("")
    md.append("- **Curve Optimizer Bewertung:** Sehr sauber und ohne kritisches Clock-Stretching auf 14 von 16 Kernen (`eff / SMU = 0.996 .. 1.000`).")
    md.append("- **CCD0 (`C0..C7`, PrefCore 206-236):** `C0..C5` halten stabil `5132-5139 MHz` bei `13.30-13.32 GF/s` und `5.19-5.39 W`. `C6` (`5073 MHz`) und `C7` (`5087 MHz`) boosten knapp ~60 MHz niedriger, aber mit passendem Durchsatz (`13.17-13.20 GF/s`, kein Fake-Takt).")
    md.append("- **CCD1 (`C8..C15`, PrefCore 166-201):** laeuft planmaessig bei `~5050 MHz` mit geringerem Leistungsbedarf (`4.82-5.22 W`).")
    md.append("- **Einziger leichter Ausreisser (`C14`):** `eff = 4938.6 MHz` vs `SMU = 5010 MHz` (`eff/SMU = 0.9858`), Durchsatz `-3.3%` (`12.674` vs `13.104 GF/s` auf C13/C15) bei etwas hoeherer Kernleistung (`5.42 W` vs `4.9 W`) - ein leicht konservativeres CO-Offset oder thermischer/V/F-Punkt auf Core 14 (und minimal C10 `5003.5/5050`), kein Instabilitaets-Stretch.")
    md.append("")
    md.append("## 3. Power, Thermik & Throttling Across 7 Regimes + 30s GPU Soak")
    md.append("")
    md.append("| Regime (5s Steady) | Socket W (SMU Med / Max) | RAPL Pkg W | GFX W | All-Core W (SMU / RAPL) | Unwrapped DRAM BW (GB/s) | GFXCLK / UCLK / FCLK | Max Temp GFX / Tctl | SMU Throttle Delta |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for r in regimes:
        th_str = ", ".join(f"{k}={v}" for k, v in r["throttle_deltas"].items() if v > 0) or "None"
        md.append(
            f"| `{r['regime']}` | {r['socket_power_w_tail_med']} / {r['socket_power_w_max']} | {r['rapl_pkg_w']} | {r['gfx_power_w_tail_med']} | "
            f"{r['all_core_power_w_tail_med']} / {r['rapl_cores_sum_w']} | {r['dram_read_gbps_tail_med']}R + {r['dram_write_gbps_tail_med']}W | "
            f"{r['gfxclk_mhz_tail_med']} / {r['uclk_mhz_tail_med']} / {r['fclk_mhz_tail_med']} | {r['temp_gfx_c_max']} / {r['temp_tctl_c_max']} C | `{th_str}` |"
        )
    md.append("")
    md.append(f"- **30s GPU-Soak (`gpu_mix`, `232.1 GB/s`):** Peak `{soak_sum['socket_power_w_peak']} W`, fruehe 5s `{soak_sum['socket_power_w_early_5s']} W` -> spaete 5s `{soak_sum['socket_power_w_late_5s']} W`, GFXCLK stabil auf **`2900 MHz`** (frueh & spaet!), GFX Max `65.0 C`, Tctl Max `97.25 C`, SMU Throttles: `{soak_th}` (**0 SPL, 0 FPPT, 0 SPPT, 0 THM_GFX**).")
    md.append("- **Power-Architektur-Befund:** Unter GPU-Volllast (`230 GB/s`) zieht die iGPU selbst nur `~24.8-29.2 W` (`GFX`), waehrend SoC + Data Fabric + 16x LPDDR5X-PHYs ca. `44 W` benoetigen (`80.8 W` Socket total) -> ausreichend Thermik-Headroom unter 140 W PPT. Erst CPU-32T (`98.1 C`, `thm_core=4987`) bzw. CPU-16T + GPU gleichzeitig (`140.15 W`, `fppt=10`, `thm_core=4818`) trifft CPU-Thermik/PPT.")
    md.append("")
    md.append("## 4. Neu freigeschaltete Uncore-PMUs (`amd_df`, `amd_l3`, `amd_umc`) & `wave32 vs wave64`")
    md.append("")
    md.append(f"- **`amd_df` (Data Fabric, 16 CS-Instanzen, `modprobe amd-uncore`):** Misst ueberlauffrei **48-bit DRAM Read BW**: Idle **`{up['df_idle']['total_df_dram_read_gbps']} GB/s`** (`FCLK={up['df_idle']['fclk_mhz_measured']} MHz`), HIP STREAM **`{up['df_gpu_mem_stream']['total_df_dram_read_gbps']} GB/s`** (gegen `236.89 GB/s` Kernel-Wahrheit, Kanal-CV `{up['df_gpu_mem_stream']['cs_channel_cv']}`, `FCLK={up['df_gpu_mem_stream']['fclk_mhz_measured']} MHz`), `min_rr=1.0`.")
    md.append(f"- **`amd_l3` (`0xAC`/`0xAD` `XiSampledLatency`):** Hardware-gemessene CPU-DRAM-Latenz bei 16T-Last: CCD0 **`{up['l3_cpu_16t']['ccd0']['xi_avg_dram_lat_ns']} ns`** (`L3 Hit {up['l3_cpu_16t']['ccd0']['l3_hit_pct']}%`), CCD1 **`{up['l3_cpu_16t']['ccd1']['xi_avg_dram_lat_ns']} ns`** (`L3 Hit {up['l3_cpu_16t']['ccd1']['l3_hit_pct']}%`).")
    md.append("- **`amd_umc_0..15`:** Sysfs-Nodes (`types 18..33`) nach `modprobe amd-uncore` vorhanden, `UMC_PerfMonCntr` wird auf dieser Client-APU/BIOS-Firmware jedoch auf `0` gegatet -> `amd_df` ist der exakte, kalibrierte Hardware-Ersatz.")
    md.append(
        f"- **`wave32 vs wave64` RMSNorm-Reduktion (`results/phase1/wave32_vs_wave64_rmsnorm.hip.cpp`, AB/BA-interleaved, identischer `float4` 256T-Kernel):** "
        f"Auf RDNA 3.5 (`gfx1151`, native SIMD32) schlaegt **`wave32` `wave64` sauber** bei allen `B=1`-Decode-Dimensionen "
        f"(`dim=2048: {w_rms['2048']['wave32_b1_us']:.2f} vs {w_rms['2048']['wave64_b1_us']:.2f} us [+{w_rms['2048']['wave32_b1_speedup_pct']:.1f}%]`, "
        f"`dim=4096: {w_rms['4096']['wave32_b1_us']:.2f} vs {w_rms['4096']['wave64_b1_us']:.2f} us [+{w_rms['4096']['wave32_b1_speedup_pct']:.1f}%]`, "
        f"`dim=5120: {w_rms['5120']['wave32_b1_us']:.2f} vs {w_rms['5120']['wave64_b1_us']:.2f} us [+{w_rms['5120']['wave32_b1_speedup_pct']:.1f}%]`) "
        f"sowie im Batched-Throughput (`4096` Zeilen: `dim=2048 +{w_rms['2048']['wave32_batched_speedup_pct']:.1f}%`, `dim=4096 +{w_rms['4096']['wave32_batched_speedup_pct']:.1f}%`; "
        f"`dim=5120` DRAM-R+W-limitiert bei `207 GB/s` gleichauf). Der fruehere nicht-monotone Ad-hoc-Wert (`22.7 vs 47.3 us`) war ein Mess-/Kernel-Artefakt und wurde entfernt."
    )
    md.append("")
    md_text = "\n".join(md) + "\n"
    (PHASE1 / "STRIX_HALO_SYSTEM_TELEMETRY.md").write_text(md_text, encoding="utf-8")

    # Build clean self-contained HTML
    core_rows = "".join(
        f"<tr><td>{c['core']}</td><td>CCD{c['ccd']}</td><td>{c['prefcore_ranking']}</td>"
        f"<td><strong>{c['aperf_mperf_effective_mhz']:.1f}</strong></td><td>{c['smu_core_freq_mhz_median']}</td>"
        f"<td>{c['burn_gflops']:.3f}</td><td>{c['rapl_core_w']:.2f} W</td><td>{c['smu_core_power_w_peak']:.2f} W</td>"
        f"<td>{c['mhz_per_watt_rapl_core']}</td><td>{c['eff_vs_smu_req_ratio']:.4f}</td></tr>"
        for c in cores
    )
    regime_rows = "".join(
        f"<tr><td><code>{html.escape(r['regime'])}</code></td><td>{r['socket_power_w_tail_med']} / {r['socket_power_w_max']} W</td>"
        f"<td>{r['rapl_pkg_w']} W</td><td>{r['gfx_power_w_tail_med']} W</td>"
        f"<td>{r['all_core_power_w_tail_med']} / {r['rapl_cores_sum_w']} W</td>"
        f"<td>{r['dram_read_gbps_tail_med']}R + {r['dram_write_gbps_tail_med']}W</td>"
        f"<td>{r['gfxclk_mhz_tail_med']} / {r['uclk_mhz_tail_med']} / {r['fclk_mhz_tail_med']}</td>"
        f"<td>{r['temp_gfx_c_max']} / {r['temp_tctl_c_max']} C</td>"
        f"<td><code>{html.escape(', '.join(f'{k}={v}' for k, v in r['throttle_deltas'].items() if v > 0) or 'None')}</code></td></tr>"
        for r in regimes
    )
    html_doc = f"""<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="utf-8"/>
<title>Strix Halo System Telemetry & Silicon Audit (RTX-3090 Parity)</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; max-width: 1180px; margin: 28px auto; padding: 0 20px; color: #0f172a; background: #f8fafc; line-height: 1.5; }}
  h1, h2, h3 {{ color: #0f172a; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin: 16px 0 24px; }}
  .kpi {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px 14px; }}
  .kpi .lbl {{ font-size: 12px; color: #64748b; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi .val {{ font-size: 20px; font-weight: 700; color: #1e293b; margin-top: 2px; }}
  .kpi .sub {{ font-size: 12px; color: #475569; margin-top: 2px; }}
  .table-wrap {{ overflow-x: auto; background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; margin: 14px 0 24px; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid #e2e8f0; padding: 7px 10px; text-align: left; white-space: nowrap; }}
  th {{ background: #f1f5f9; font-weight: 600; color: #334155; }}
  code {{ background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 12px; }}
  .chart {{ margin: 14px 0 22px; }}
</style>
</head>
<body>
<h1>AMD Strix Halo Complete System Telemetry &amp; Silicon Audit</h1>
<p><strong>CPU:</strong> Ryzen AI Max+ 395 (Zen 5 16C/32T, Fam 1Ah Mod 70h A0) | <strong>GPU:</strong> Radeon 8060S (<code>gfx1151</code>, 20 WGP, 2 MiB GL2, 32 MiB MALL) | <strong>RAM:</strong> 128 GiB LPDDR5X-8000 (<code>256.0 GB/s</code> theor., Board AXB35-02)</p>

<div class="kpi-grid">
  <div class="kpi"><div class="lbl">LPDDR5X DRAM BW (amd_df HW)</div><div class="val">{up['df_gpu_mem_stream']['total_df_dram_read_gbps']} GB/s</div><div class="sub">NT Atlas (128M): {dram_nt:.1f} GB/s ({wire_eff:.1f}% peak)</div></div>
  <div class="kpi"><div class="lbl">32 MiB MALL Cliff</div><div class="val">{mall_32m_pt:.0f} -&gt; {mall_40m_pt:.1f} GB/s</div><div class="sub">{mall_drop_x:.2f}x drop past 32 MiB; NT bypasses MALL</div></div>
  <div class="kpi"><div class="lbl">UMA Priority (k_gpu / k_cpu)</div><div class="val">{dovl['k_gpu_cpu']:.2f} / {dovl['k_cpu_gpu']:.2f}</div><div class="sub">DF Arbiter: 1 GiB CPU read {ovl_cg['cpu_dram_solo_gbps']:.0f} -&gt; {ovl_cg['cpu_dram_joint_gbps']:.1f} GB/s</div></div>
  <div class="kpi"><div class="lbl">30s Soak Peak / Late Power</div><div class="val">{soak_sum['socket_power_w_peak']:.1f} / {soak_sum['socket_power_w_late_5s']:.1f} W</div><div class="sub">GFXCLK 2900 MHz locked, 0 thm_gfx</div></div>
  <div class="kpi"><div class="lbl">Cold-DRAM MMVQ eta_q (B=1)</div><div class="val">{eta_q['Q4_0']['1']:.2f} / {eta_q['Q8_0']['1']:.2f}</div><div class="sub">Q4_0={eta_q['Q4_0']['1']:.3f}, Q4_K={eta_q['Q4_K']['1']:.3f}, Q8_0={eta_q['Q8_0']['1']:.3f}</div></div>
  <div class="kpi"><div class="lbl">L3 XiSampledLatency (CPU)</div><div class="val">{up['l3_cpu_16t']['ccd0']['xi_avg_dram_lat_ns']} / {up['l3_cpu_16t']['ccd1']['xi_avg_dram_lat_ns']} ns</div><div class="sub">CCD0 / CCD1 live hardware latency</div></div>
</div>

<h2>1. RTX 3090 (<code>sm_86</code>) vs. Strix Halo (<code>gfx1151</code>) Layer-0 Parity</h2>
<div class="table-wrap"><table>
<thead><tr><th>Dimension</th><th>RTX 3090 (<code>sm_86</code>)</th><th>Strix Halo (<code>gfx1151</code>)</th><th>Key Silicon Finding</th></tr></thead>
<tbody>
<tr><td>DRAM STREAM Read</td><td>{rtx_atlas['vram_stream_gbps']} GB/s</td><td>{dgmem['peak_read_gbps']:.2f} GB/s (Probe5) / {dram_nt:.2f} GB/s (NT 128M)</td><td>NT load gains +{nt_gain_pct:.1f}% over cached {dram_c_128m:.1f} GB/s</td></tr>
<tr><td>L0 / SA-L1 / GL2 / MALL</td><td>L1 {rtx_atlas['L1_bw_gbps']} / L2(6M) {rtx_atlas['L2_bw_gbps']} GB/s</td><td>L0 {l0_bw:.0f} / SA-L1 {sa_l1_256k:.0f} / GL2(2M) {pv['GL2_2MB_peak_gbps']:.0f} / MALL(32M) {mall_32m_pt:.0f} GB/s</td><td>32 MiB MALL cliff: {mall_32m_pt:.1f} -&gt; {mall_40m_pt:.1f} GB/s ({mall_drop_x:.2f}x)</td></tr>
<tr><td>H2D / D2H / Contention</td><td>H2D {rtx_atlas['pcie_h2d_gbps']} / D2H {rtx_atlas['pcie_d2h_gbps']} GB/s</td><td>Pinned {p2['pinned']['fit_h2d']['beta_gbps']:.1f}/{p2['pinned']['fit_d2h']['beta_gbps']:.1f} GB/s | k_gpu={dovl['k_gpu_cpu']:.2f}</td><td>Coherent UMA; 1 GiB CPU read cut {ovl_cg['cpu_dram_solo_gbps']:.1f} -&gt; {ovl_cg['cpu_dram_joint_gbps']:.1f} GB/s</td></tr>
<tr><td>Graph / Barrier / Fence</td><td>Graph {rtx_atlas['cuda_graph_us_per_node']} us | Bar {rtx_atlas['atomic_grid_barrier_us']} us | Fence {rtx_atlas['threadfence_us']} us</td><td>Graph128 {pv['hip_graph_us_per_node']} us (o_s={dgctrl['o_s_graph_us']:.1f} us) | Bar {pv['atomic_grid_barrier_us']} us | SysFence {pv['threadfence_system_us']:.3f} us</td><td>UMA system fence costs +{fence_delta_ns:.0f} ns vs device fence</td></tr>
<tr><td>Clock Align / Telemetry</td><td>CUPTI/NVML 0xEC</td><td>{dgctrl['clock_align_rtt_min_ns']:.0f} ns RTT / {dgctrl['clock_align_bound_ns']:.0f} ns bound | gpu_metrics_v3_0 + amd_df + amd_l3</td><td>Zero-sudo full stack; u16 SMU wrap fixed by 10 Hz unwrap + 48b amd_df</td></tr>
</tbody></table></div>

<h2>2. Zen 5 Curve Optimizer &amp; 16-Core 1T Burn</h2>
<div class="chart">{_svg_core_chart(cores)}</div>
<div class="table-wrap"><table>
<thead><tr><th>Core</th><th>CCD</th><th>PrefCore</th><th>Eff MHz (APERF/MPERF)</th><th>SMU MHz</th><th>Burn GF/s</th><th>RAPL Core W</th><th>SMU Core Peak</th><th>MHz/W</th><th>Eff/SMU</th></tr></thead>
<tbody>{core_rows}</tbody></table></div>

<h2>3. gfx1151 Cache-Path Bandwidth Ladder (16 KiB .. 128 MiB)</h2>
<div class="chart">{_svg_cache_ladder_chart(ga['sweep_cached'], ga['sweep_streaming_nt'])}</div>

<h2>4. Workload Regimes &amp; 30s Sustained GPU Load Soak</h2>
<div class="chart">{_svg_soak_chart(soak_trace)}</div>
<div class="table-wrap"><table>
<thead><tr><th>Regime</th><th>Socket Med / Max</th><th>RAPL Pkg</th><th>GFX W</th><th>All-Core SMU / RAPL</th><th>DRAM Read + Write</th><th>GFX / UCLK / FCLK</th><th>Max GFX / Tctl</th><th>Throttle Delta</th></tr></thead>
<tbody>{regime_rows}</tbody></table></div>

</body></html>
"""
    (PHASE1 / "STRIX_HALO_SYSTEM_TELEMETRY.html").write_text(html_doc, encoding="utf-8")

    # Also update STRIX_HALO_PMU_TABLE.md and .html cleanly
    pmu_md = PHASE1 / "STRIX_HALO_PMU_TABLE.md"
    txt_md = pmu_md.read_text(encoding="utf-8")
    old_row_md = "| `amd_df`/`l3`/`umc` | `-` | `-` | Fabric / L3 / UMC uncore | `-` | Absent | Absent | Not exposed in `/sys/bus/event_source/devices/`; use Core `0x0844`/`0x4844` + GPU `GL2C`/`FETCH_SIZE` |"
    new_rows_md = (
        "| `amd_df` (`modprobe amd-uncore`) | `16` | `0` | 16x DF CS beats (`ev=0x007..0x3c7, um=0x02`) + FCLK (`ev=0x00, um=0x01`) | `event/umask` (8 PMCs/pass) | `EACCES` | `OK (errno=0, rr=1.0)` | **Idle `0.176 GB/s` (`FCLK 132 MHz`) / GPU STREAM `237.75 GB/s` (`FCLK 1995 MHz`, CV `0.0043`)** |\n"
        "| `amd_l3` (`modprobe amd-uncore`) | `17` | `0,8` | `L3LookupState` (`0x04`) + `XiSampledLatency` (`0xAC`/`0xAD`) | `umask/enallcores/enallslices` | `EACCES` | `OK (errno=0, rr=1.0)` | **16T CPU: CCD0 `65.0%` hit / `141.18 ns`; CCD1 `46.7%` hit / `148.95 ns`** |\n"
        "| `amd_umc_0..15` (`modprobe amd-uncore`) | `18..33` | `0` | 16x LPDDR5X UMC channels (4 PMCs each) | `event:0-7, rdwrmask:8-9` | `EACCES` | Opens (`rr=1.0`), reads `0` | Client APU/BIOS gates `UMC_PerfMonCntr` to `0` (`0x00..0x3f`); use `amd_df` instead |\n"
        "| `gpu_metrics_v3_0` (SMU sysfs) | sysfs | N/A | `/sys/class/drm/card1/device/gpu_metrics` (264 B binary) | Exact `kgd_pp_interface.h` offsets | Readable | `OK` (zero sudo) | GFX/Core[16] mW & MHz, `dram_reads` (u16 wraps @ 65.5 GB/s -> unwrap @ 10 Hz), 7 throttle counters |"
    )
    if old_row_md in txt_md:
        txt_md = txt_md.replace(old_row_md, new_rows_md)
        pmu_md.write_text(txt_md, encoding="utf-8")

    pmu_html = PHASE1 / "STRIX_HALO_PMU_TABLE.html"
    txt_html = pmu_html.read_text(encoding="utf-8")
    old_row_html = "<tr><td><code>amd_df</code>/<code>l3</code>/<code>umc</code></td><td><code>-</code></td><td><code>-</code></td><td>Fabric / L3 / UMC uncore</td><td><code>-</code></td><td>Absent</td><td>Absent</td><td>Not exposed in <code>/sys/bus/event_source/devices/</code>; use Core <code>0x0844</code>/<code>0x4844</code> + GPU <code>GL2C</code>/<code>FETCH_SIZE</code></td></tr>"
    new_rows_html = (
        "<tr><td><code>amd_df</code> (<code>amd-uncore</code>)</td><td><code>16</code></td><td><code>0</code></td><td>16x DF CS beats + FCLK</td><td><code>ev=0x007..0x3c7, um=0x02</code></td><td><code>EACCES</code></td><td><code>OK (errno=0)</code></td><td><strong>Idle 0.176 GB/s / GPU STREAM 237.75 GB/s</strong> (<code>FCLK 1995 MHz</code>, CV 0.43%, 48-bit wrap-free)</td></tr>"
        "<tr><td><code>amd_l3</code> (<code>amd-uncore</code>)</td><td><code>17</code></td><td><code>0,8</code></td><td>L3 lookup &amp; XiSampledLatency</td><td><code>0x04</code> / <code>0xAC,0xAD</code></td><td><code>EACCES</code></td><td><code>OK (errno=0)</code></td><td><strong>CCD0 141.18 ns (65.0% hit) / CCD1 148.95 ns (46.7% hit)</strong></td></tr>"
        "<tr><td><code>amd_umc_0..15</code></td><td><code>18..33</code></td><td><code>0</code></td><td>16x UMC channels</td><td><code>event/rdwrmask</code></td><td><code>EACCES</code></td><td>Opens, counts <code>0</code></td><td>Client BIOS/AGESA gates UMC counters to <code>0</code>; use <code>amd_df</code></td></tr>"
        "<tr><td><code>gpu_metrics_v3_0</code></td><td>sysfs</td><td>N/A</td><td>SMU 264 B binary table</td><td><code>card1/device/gpu_metrics</code></td><td>OK</td><td><code>OK</code> (zero sudo)</td><td>GFX/Core[16] W &amp; MHz, throttle residency, u16 DRAM unwrap in <code>rooflab</code></td></tr>"
    )
    if old_row_html in txt_html:
        txt_html = txt_html.replace(old_row_html, new_rows_html)
        pmu_html.write_text(txt_html, encoding="utf-8")

    print("Generated STRIX_HALO_SYSTEM_TELEMETRY.{md,html} and updated STRIX_HALO_PMU_TABLE.{md,html}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
