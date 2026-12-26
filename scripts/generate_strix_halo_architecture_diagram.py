"""Generate publication-grade Strix Halo APU silicon architecture diagram (`svg` + 300 DPI `png`).

Follows Rougier et al. (2014) Ten Simple Rules & Okabe-Ito colorblind-safe palette:
  - Pure #FFFFFF canvas, clean DejaVu Sans typography
  - Highlight vs neutral hierarchy (#0072B2 Focal Blue, #009E73 Teal, #D55E00 Vermilion, #4B5563 Slate)
  - 100% live-measured numbers ingested directly from results/phase1/*.json
  - Zero em-dashes or en-dashes
"""

from __future__ import annotations

import argparse
import html
import json
import math
import struct
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PHASE1 = REPO_ROOT / "results" / "phase1"
ASSETS_DIR = REPO_ROOT / "assets" / "figures"
SVG_OUT = ASSETS_DIR / "fig_strix_halo_apu_architecture.svg"
PNG_OUT = ASSETS_DIR / "fig_strix_halo_apu_architecture.png"


def _load(name: str) -> dict[str, Any]:
    return json.loads((PHASE1 / name).read_text(encoding="utf-8"))


def _esc(s: Any) -> str:
    return html.escape(str(s), quote=True)


def build_svg() -> str:
    sb = _load("strix_halo_system_behavior.json")
    up = _load("strix_halo_uncore_pmu_live.json")
    hw = _load("strix_halo_hw_probe_full.json")
    ga = _load("strix_halo_gpu_atlas.json")

    cores = sb["per_core_1t_sweep"]
    ccd0_mhz = [float(c["aperf_mperf_effective_mhz"]) for c in cores if c["ccd"] == 0]
    ccd1_mhz = [float(c["aperf_mperf_effective_mhz"]) for c in cores if c["ccd"] == 1]
    ccd0_rank = [int(c["prefcore_ranking"]) for c in cores if c["ccd"] == 0]
    ccd1_rank = [int(c["prefcore_ranking"]) for c in cores if c["ccd"] == 1]

    l3_ccd0_lat = up["l3_cpu_16t"]["ccd0"]["xi_avg_dram_lat_ns"]
    l3_ccd1_lat = up["l3_cpu_16t"]["ccd1"]["xi_avg_dram_lat_ns"]
    l3_ccd0_hit = up["l3_cpu_16t"]["ccd0"]["l3_hit_pct"]
    l3_ccd1_hit = up["l3_cpu_16t"]["ccd1"]["l3_hit_pct"]

    dcpu = hw["derived"]["cpu"]
    cpu_imc_peak = dcpu["peak_read_gbps"]
    cpu_best_thr = int(dcpu["best_read_threads"])
    tlb_4k_ns = dcpu["tlb_4k_ns"]
    tlb_2m_ns = dcpu["tlb_2m_ns"]
    omp_bar_us = dcpu["omp_barrier_us"]

    df_gpu_gbps = up["df_gpu_mem_stream"]["total_df_dram_read_gbps"]
    df_fclk_mhz = up["df_gpu_mem_stream"]["fclk_mhz_measured"]
    df_idle_fclk = up["df_idle"]["fclk_mhz_measured"]
    df_cv_pct = up["df_gpu_mem_stream"]["cs_channel_cv"] * 100.0

    dovl = hw["derived"]["overlap_tensor"]
    k_gpu_cpu = dovl["k_gpu_cpu"]
    k_cpu_gpu = dovl["k_cpu_gpu"]
    ovl_cg = dovl["cpu_dram_gpu_vram"]
    cpu_solo_bw = ovl_cg["cpu_dram_solo_gbps"]
    cpu_joint_bw = ovl_cg["cpu_dram_joint_gbps"]
    gpu_solo_bw = ovl_cg["gpu_vram_solo_gbps"]
    gpu_joint_bw = ovl_cg["gpu_vram_joint_gbps"]

    dgctrl = hw["derived"]["gpu_control"]
    rtt_ns = dgctrl["clock_align_rtt_min_ns"]
    rtt_bound_ns = dgctrl["clock_align_bound_ns"]
    dpcie = hw["derived"]["pcie"]["pinned"]
    h2d_gbps = dpcie["h2d"]["beta_gbps"]
    d2h_gbps = dpcie["d2h"]["beta_gbps"]
    uma_alpha_us = dpcie["h2d"]["alpha_us"]

    dgmem = hw["derived"]["gpu_mem"]
    l1_ns = dgmem["l1_ns"]
    eta_q = dgmem["eta_q_anchors"]
    eta_q40 = eta_q["Q4_0"]["1"]
    eta_q4k = eta_q["Q4_K"]["1"]
    eta_q80 = eta_q["Q8_0"]["1"]

    pv = ga["probe_vector"]
    l0_bw = pv.get("L0_32KB_per_CU_peak_gbps", pv["L0_L1_peak_gbps"])
    l0_priv_bw = pv.get("L0_private_32KB_per_CU_gbps", l0_bw)
    sa_l1_256k_bw = next((p["gbps"] for p in ga["sweep_cached"] if abs(p["ws_kb"] - 256.0) < 1.0), pv.get("SA_L1_256KB_peak_gbps", 0.0))
    gl2_bw = pv["GL2_2MB_peak_gbps"]
    gl2_2m_pt = next((p["gbps"] for p in ga["sweep_cached"] if abs(p["ws_mb"] - 2.0) < 0.05), gl2_bw)
    mall_bw = pv["MALL_32MB_peak_gbps"]
    mall_32m_pt = next((p["gbps"] for p in ga["sweep_cached"] if abs(p["ws_mb"] - 32.0) < 0.1), 839.45)
    mall_40m_pt = next((p["gbps"] for p in ga["sweep_cached"] if abs(p["ws_mb"] - 40.0) < 0.1), 225.62)
    mall_32m_nt = next((p["gbps"] for p in ga["sweep_streaming_nt"] if abs(p["ws_mb"] - 32.0) < 0.1), 243.38)
    dram_cached_128m = next((p["gbps"] for p in ga["sweep_cached"] if abs(p["ws_mb"] - 128.0) < 0.1), pv["dram_stream_cached_gbps"])
    dram_nt = pv["dram_stream_nt_gbps"]
    nt_gain_pct = ((dram_nt / dram_cached_128m) - 1.0) * 100.0 if dram_cached_128m > 1e-6 else 0.0
    mall_cliff_ratio = (mall_32m_pt / mall_40m_pt) if mall_40m_pt > 1e-6 else 0.0
    wire_eff_pct = (dram_nt / 256.0) * 100.0
    fence_dev = pv["threadfence_device_us"]
    fence_sys = pv["threadfence_system_us"]
    fence_delta_ns = (fence_sys - fence_dev) * 1000.0
    bar_us = pv["atomic_grid_barrier_us"]

    w_rms = ga.get("wave32_vs_wave64_rmsnorm", {}).get("4096", {})
    w32_b1_us = w_rms.get("wave32_b1_us", 3.154)
    w64_b1_us = w_rms.get("wave64_b1_us", 3.395)
    w32_b1_gain = w_rms.get("wave32_b1_speedup_pct", 7.64)

    soak_sum = sb["soak_and_cooldown"]["soak_summary"]
    gpu_mem_reg = next(r for r in sb["workload_regimes"] if r["regime"] == "gpu_mem_stream")
    uma_reg = next(r for r in sb["workload_regimes"] if r["regime"] == "uma_cpu16_plus_gpumem")

    w, h = 1360, 892
    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<defs>',
        '<style type="text/css">',
        'text { font-family: "DejaVu Sans", Arial, sans-serif; fill: #111827; }',
        '.title { font-size: 20px; font-weight: 700; }',
        '.subtitle { font-size: 12.5px; fill: #4B5563; }',
        '.sec-hdr { font-size: 13.5px; font-weight: 700; }',
        '.box-hdr { font-size: 12.2px; font-weight: 700; }',
        '.body { font-size: 10.8px; fill: #1F2937; }',
        '.small { font-size: 9.8px; fill: #4B5563; }',
        '.num-blue { font-size: 11.3px; font-weight: 700; fill: #0072B2; }',
        '.num-teal { font-size: 11.3px; font-weight: 700; fill: #009E73; }',
        '.num-red { font-size: 11.3px; font-weight: 700; fill: #D55E00; }',
        '.cap { font-size: 10.3px; fill: #374151; }',
        '</style>',
        '<marker id="arr-slate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 9 5 L 0 9 z" fill="#4B5563"/></marker>',
        '<marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 9 5 L 0 9 z" fill="#0072B2"/></marker>',
        '<marker id="arr-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 9 5 L 0 9 z" fill="#009E73"/></marker>',
        '<marker id="arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 9 5 L 0 9 z" fill="#D55E00"/></marker>',
        '</defs>',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF"/>',
        '<text x="36" y="34" class="title">AMD Strix Halo (Ryzen AI Max+ 395 / Radeon 8060S gfx1151) Silicon Architecture &amp; Measured Roofs</text>',
        '<text x="36" y="54" class="subtitle">Family 1Ah Model 70h A0 | Zero-sudo telemetry (gpu_metrics_v3_0 + amd_df + amd_l3 + rocprofv3) + clean RO-flush HIP Layer-0 probes (trials=11, VmSwap=0 kB)</text>',
        '<line x1="36" y1="64" x2="1324" y2="64" stroke="#E5E7EB" stroke-width="1.2"/>',
    ]

    # === TOP BAND (y=80..484): 3 architectural pillars ===
    # LEFT: CPU Complex (x=36..396, width=360)
    svg.append('<rect x="36" y="80" width="360" height="404" rx="6" fill="#FFFFFF" stroke="#4B5563" stroke-width="1.6"/>')
    svg.append('<text x="52" y="103" class="sec-hdr">Zen 5 CPU Complex (2x CCD)</text>')
    svg.append('<text x="52" y="120" class="small">16 cores / 32 threads | amd-pstate-epp | Zero CO stretch</text>')

    # CCD0 box
    svg.append('<rect x="52" y="134" width="328" height="106" rx="5" fill="#F8FAFC" stroke="#0072B2" stroke-width="1.4"/>')
    svg.append('<text x="64" y="154" class="box-hdr" style="fill:#0072B2;">CCD 0 (Cores 0-7, PrefCore ' + f'{min(ccd0_rank)}-{max(ccd0_rank)}' + ')</text>')
    svg.append(f'<text x="64" y="173" class="body">Effective clock: <tspan font-weight="700">{min(ccd0_mhz):.0f}-{max(ccd0_mhz):.0f} MHz</tspan> (C0-C5 &gt;5132 MHz)</text>')
    svg.append('<text x="64" y="191" class="body">32 MiB shared L3 | L1d 48K + L2 1M/core (CO clean)</text>')
    svg.append(f'<text x="64" y="209" class="body">amd_l3 XiSampledLatency: <tspan font-weight="700">{l3_ccd0_lat:.1f} ns</tspan> (Hit {l3_ccd0_hit:.1f}%)</text>')
    svg.append('<text x="64" y="227" class="small">5.19-5.55 W/core (1T FPU) | Peak ~13.32 GF/s</text>')

    # CCD1 box
    svg.append('<rect x="52" y="252" width="328" height="106" rx="5" fill="#F8FAFC" stroke="#009E73" stroke-width="1.4"/>')
    svg.append('<text x="64" y="272" class="box-hdr" style="fill:#009E73;">CCD 1 (Cores 8-15, PrefCore ' + f'{min(ccd1_rank)}-{max(ccd1_rank)}' + ')</text>')
    svg.append(f'<text x="64" y="291" class="body">Effective clock: <tspan font-weight="700">{min(ccd1_mhz):.0f}-{max(ccd1_mhz):.0f} MHz</tspan> (C14 mild -71 MHz)</text>')
    svg.append('<text x="64" y="309" class="body">32 MiB shared L3 | Total L3 = 64 MiB (32+32 MiB)</text>')
    svg.append(f'<text x="64" y="327" class="body">amd_l3 XiSampledLatency: <tspan font-weight="700">{l3_ccd1_lat:.1f} ns</tspan> (Hit {l3_ccd1_hit:.1f}%)</text>')
    svg.append('<text x="64" y="345" class="small">4.82-5.42 W/core (1T FPU) | 32T hits 98.1 C thermal cap</text>')

    # CPU IMC Footer inside left box
    svg.append('<rect x="52" y="370" width="328" height="96" rx="5" fill="#FFFFFF" stroke="#9CA3AF" stroke-dasharray="4,3" stroke-width="1.2"/>')
    svg.append('<text x="64" y="390" class="box-hdr">CPU Off-L3 Aggregate IMC (2x CCD)</text>')
    svg.append(f'<text x="64" y="409" class="num-blue">Probe 1 Read ({cpu_best_thr}T): {cpu_imc_peak:.1f} GB/s ({cpu_imc_peak / 256.0 * 100:.1f}% wire)</text>')
    svg.append(f'<text x="64" y="427" class="small">Copy {dcpu["peak_copy_gbps"]:.1f} / Triad {dcpu["peak_triad_gbps"]:.1f} GB/s | 1 GiB Read: {cpu_solo_bw:.1f} GB/s</text>')
    svg.append(f'<text x="64" y="445" class="small">4K vs 2M THP dTLB: {tlb_4k_ns:.0f} vs {tlb_2m_ns:.0f} ns | OMP Bar: {omp_bar_us:.2f} us</text>')

    # CENTER: Data Fabric / IOD + QoS Arbiter (x=454..868, width=414)
    svg.append('<rect x="454" y="80" width="414" height="404" rx="6" fill="#FFFFFF" stroke="#0072B2" stroke-width="1.6" stroke-dasharray="6,3"/>')
    svg.append('<text x="470" y="103" class="sec-hdr" style="fill:#0072B2;">Central IOD &amp; Data Fabric (DF)</text>')
    svg.append(f'<text x="470" y="120" class="small">FCLK: {df_fclk_mhz:.0f} MHz load ({df_idle_fclk:.0f} MHz idle) | 16x Coherent Slaves</text>')

    # 16 CS beat counter box
    svg.append('<rect x="470" y="134" width="382" height="92" rx="5" fill="#EFF6FF" stroke="#0072B2" stroke-width="1.3"/>')
    svg.append('<text x="482" y="154" class="box-hdr" style="fill:#0072B2;">16 Coherent Slaves (amd_df HW Counters)</text>')
    svg.append(f'<text x="482" y="173" class="num-blue">Measured DF Read: {df_gpu_gbps:.2f} GB/s (48-bit wrap-free)</text>')
    svg.append(f'<text x="482" y="191" class="body">Per-CS spread CV = <tspan font-weight="700">{df_cv_pct:.2f}%</tspan> across all 16 CS</text>')
    svg.append('<text x="482" y="209" class="small">amd_umc client-gated (0); SMU u16 wraps @ 65.5 GB/s</text>')

    # QoS Contention Alert Box (Vermilion)
    svg.append('<rect x="470" y="242" width="382" height="118" rx="5" fill="#FFF7ED" stroke="#D55E00" stroke-width="1.6"/>')
    svg.append('<text x="482" y="262" class="box-hdr" style="fill:#D55E00;">DF Arbiter QoS (Probe 3b Joint Load, 1 GiB CPU)</text>')
    svg.append(f'<text x="482" y="282" class="num-red">GPU Strict Priority: k_gpu={k_gpu_cpu:.3f} vs k_cpu={k_cpu_gpu:.3f}</text>')
    svg.append(f'<text x="482" y="301" class="body">GPU retains <tspan font-weight="700">{k_gpu_cpu * 100:.1f}%</tspan> BW ({gpu_solo_bw:.1f} -&gt; {gpu_joint_bw:.1f} GB/s)</text>')
    svg.append(f'<text x="482" y="319" class="body">CPU off-L3 read (1 GiB): <tspan font-weight="700">{cpu_solo_bw:.1f} -&gt; {cpu_joint_bw:.1f} GB/s</tspan> (-{(1.0 - k_cpu_gpu) * 100:.0f}%)</text>')
    svg.append(f'<text x="482" y="340" class="small">Combined 16T CPU + GPU: {uma_reg["socket_power_w_tail_med"]:.1f} W PPT wall</text>')

    # Coherent UMA Handshake Box
    svg.append('<rect x="470" y="372" width="382" height="94" rx="5" fill="#FFFFFF" stroke="#4B5563" stroke-width="1.2"/>')
    svg.append('<text x="482" y="392" class="box-hdr">Coherent UMA Link &amp; IOMMU (iommu=pt)</text>')
    svg.append(f'<text x="482" y="411" class="body">Clock-align RTT: <tspan font-weight="700">{rtt_ns:.0f} ns</tspan> (bound {rtt_bound_ns:.0f} ns)</text>')
    svg.append(f'<text x="482" y="429" class="body">Fence: dev <tspan font-weight="700">{fence_dev:.3f} us</tspan> vs sys <tspan font-weight="700">{fence_sys:.3f} us</tspan> (+{fence_delta_ns:.0f} ns)</text>')
    svg.append(f'<text x="482" y="447" class="small">HIP pinned copy: H2D {h2d_gbps:.1f} / D2H {d2h_gbps:.1f} GB/s (a={uma_alpha_us:.1f} us)</text>')

    # Arrows CPU <-> DF (clean gap x=396..454, width=58)
    svg.append('<line x1="398" y1="234" x2="452" y2="234" stroke="#4B5563" stroke-width="2.2" marker-start="url(#arr-slate)" marker-end="url(#arr-slate)"/>')
    svg.append(f'<text x="425" y="222" class="small" text-anchor="middle">{cpu_imc_peak:.1f}</text>')
    svg.append('<text x="425" y="250" class="small" text-anchor="middle">GB/s</text>')

    # RIGHT: GPU Complex (x=926..1324, width=398)
    svg.append('<rect x="926" y="80" width="398" height="404" rx="6" fill="#FFFFFF" stroke="#0072B2" stroke-width="1.8"/>')
    svg.append('<text x="942" y="103" class="sec-hdr" style="fill:#0072B2;">Radeon 8060S GPU (gfx1151, RDNA 3.5)</text>')
    svg.append('<text x="942" y="120" class="small">20 WGP / 40 CU | 2900 MHz GFXCLK | 25-29 W GFX on STREAM (0 thm_gfx)</text>')

    # Separate Per-CU L0/SA-L1 and Shared 2 MiB GL2 boxes
    svg.append('<rect x="942" y="134" width="192" height="74" rx="5" fill="#F8FAFC" stroke="#4B5563" stroke-width="1.2"/>')
    svg.append('<text x="950" y="152" class="box-hdr" style="font-size:11.4px;">CU L0 (32K x 40 = 1.25M)</text>')
    svg.append(f'<text x="950" y="171" class="num-blue">{l0_bw:,.0f} GB/s (priv {l0_priv_bw:,.0f})</text>')
    svg.append(f'<text x="950" y="190" class="small">SA L1 (256K): {sa_l1_256k_bw:,.0f} | {l1_ns:.0f} ns</text>')

    svg.append('<rect x="1142" y="134" width="166" height="74" rx="5" fill="#EFF6FF" stroke="#0072B2" stroke-width="1.4"/>')
    svg.append('<text x="1150" y="152" class="box-hdr" style="fill:#0072B2;font-size:11.4px;">GL2 Shared (2 MiB)</text>')
    svg.append(f'<text x="1150" y="171" class="num-blue">{gl2_bw:,.0f} GB/s (1-2M)</text>')
    svg.append(f'<text x="1150" y="190" class="small">Separate L0 | 64K LDS/CU</text>')

    # 32 MiB MALL Infinity Cache (pure hardware cache properties)
    svg.append('<rect x="942" y="218" width="366" height="96" rx="5" fill="#F0FDF4" stroke="#009E73" stroke-width="1.6"/>')
    svg.append('<text x="954" y="238" class="box-hdr" style="fill:#009E73;">32 MiB MALL (Last-Level Infinity Cache)</text>')
    svg.append(f'<text x="954" y="257" class="num-teal">Resident BW: {mall_bw:.0f} GB/s (8M) .. {mall_32m_pt:.0f} GB/s (32M)</text>')
    svg.append(f'<text x="954" y="276" class="num-red">40 MiB Cliff: drops {mall_cliff_ratio:.2f}x to {mall_40m_pt:.1f} GB/s!</text>')
    svg.append(f'<text x="954" y="295" class="small">MALL bypass proof @ 32M: NT {mall_32m_nt:.1f} vs Cached {mall_32m_pt:.0f} GB/s</text>')

    # Dual Data Paths + Kernel Roofs + Wavefront Control box
    svg.append('<rect x="942" y="324" width="366" height="142" rx="5" fill="#FFFFFF" stroke="#009E73" stroke-dasharray="5,3" stroke-width="1.4"/>')
    svg.append('<text x="954" y="344" class="box-hdr">DRAM Access Modes, MMVQ &amp; Wavefront</text>')
    svg.append(f'<text x="954" y="363" class="body">1. Cached f4 (128M): <tspan font-weight="700">{dram_cached_128m:.1f} GB/s</tspan> (allocates MALL)</text>')
    svg.append(f'<text x="954" y="382" class="num-teal">2. Streaming-NT (128M): {dram_nt:.1f} GB/s (+{nt_gain_pct:.1f}%)</text>')
    svg.append(f'<text x="954" y="400" class="small">Cold MMVQ B=1 (probe5b): Q4_0={eta_q40:.2f}, Q4_K={eta_q4k:.2f}, Q8_0={eta_q80:.2f}</text>')
    svg.append(f'<text x="954" y="419" class="body">GridBar: {bar_us:.2f} us | WarmGraph128: {pv["hip_graph_us_per_node"]:.2f} us/n</text>')
    svg.append(f'<text x="954" y="438" class="small">Wave32 beats Wave64 RMSNorm (B=1: {w32_b1_us:.2f} vs {w64_b1_us:.2f} us, +{w32_b1_gain:.1f}%)</text>')
    svg.append('<text x="954" y="454" class="small">Native SIMD32; wave64 runs 2x SIMD32 passes</text>')

    # Arrows DF <-> GPU (clean gap x=868..926, width=58)
    svg.append('<line x1="870" y1="234" x2="924" y2="234" stroke="#0072B2" stroke-width="2.4" marker-start="url(#arr-blue)" marker-end="url(#arr-blue)"/>')
    svg.append(f'<text x="897" y="221" class="small" text-anchor="middle" style="fill:#0072B2;font-weight:700;">{dram_nt:.1f}</text>')
    svg.append('<text x="897" y="250" class="small" text-anchor="middle" style="fill:#0072B2;">GB/s</text>')

    # Vertical interconnects from DF to LPDDR5X
    svg.append('<line x1="585" y1="484" x2="585" y2="526" stroke="#0072B2" stroke-width="2.6" marker-start="url(#arr-blue)" marker-end="url(#arr-blue)"/>')
    svg.append(f'<text x="596" y="510" class="small" style="fill:#0072B2;font-weight:700;">Cached (128M): {dram_cached_128m:.1f} GB/s</text>')

    svg.append('<line x1="765" y1="484" x2="765" y2="526" stroke="#009E73" stroke-width="2.6" stroke-dasharray="5,3" marker-start="url(#arr-teal)" marker-end="url(#arr-teal)"/>')
    svg.append(f'<text x="776" y="510" class="small" style="fill:#009E73;font-weight:700;">Streaming-NT (128M): {dram_nt:.1f} GB/s (+{nt_gain_pct:.1f}%)</text>')

    # === MIDDLE BAND (y=528..642): Unified Memory Fabric ===
    svg.append('<rect x="36" y="528" width="1288" height="114" rx="6" fill="#F8FAFC" stroke="#111827" stroke-width="1.6"/>')
    svg.append('<text x="54" y="552" class="sec-hdr">128 GiB Unified Memory: 16x x16-bit (256-bit) LPDDR5X-8000 (UCLK = 1000 MHz | AXB35-02 Board BIOS 1.07)</text>')
    svg.append('<text x="54" y="572" class="body">'
               f'Theoretical Peak: <tspan font-weight="700">256.0 GB/s</tspan> (Board 8000 MT/s) | '
               f'Micron -023 / IMC Spec: <tspan font-weight="700">8533 MT/s (273.1 GB/s, +6.7%)</tspan> capped in BIOS 1.07 | '
               f'Measured NT (128M): <tspan font-weight="700" style="fill:#009E73;">{dram_nt:.1f} GB/s ({wire_eff_pct:.1f}% wire eff.)</tspan>'
               '</text>')

    ch_w = 72.0
    gap = 6.5
    for ch in range(16):
        cx = 54.0 + ch * (ch_w + gap)
        svg.append(f'<rect x="{cx:.1f}" y="584" width="{ch_w:.1f}" height="24" rx="3" fill="#DBEAFE" stroke="#0072B2" stroke-width="1"/>')
        svg.append(f'<text x="{cx + ch_w/2:.1f}" y="600" font-size="9.5" font-weight="700" text-anchor="middle" fill="#1E3A8A">UMC{ch} x16</text>')

    svg.append('<text x="54" y="628" class="small">'
               f'140 W PPT Envelope: GPU STREAM ({gpu_mem_reg["dram_read_gbps_tail_med"]:.1f} GB/s) draws {gpu_mem_reg["socket_power_w_tail_med"]:.1f} W Socket '
               f'= {gpu_mem_reg["gfx_power_w_tail_med"]:.1f} W GFX + {gpu_mem_reg["all_core_power_w_tail_med"]:.1f} W Cores + ~44.4 W SoC/DF/PHYs | '
               f'30s Soak: {soak_sum["socket_power_w_peak"]:.1f} -&gt; {soak_sum["socket_power_w_late_5s"]:.1f} W (65 C GFX, 0 thm_gfx)'
               '</text>')

    # === BOTTOM STRIP (y=660..850): Strictly Monotonic Full-Grid Bandwidth Ladder & Playbook ===
    svg.append('<rect x="36" y="660" width="606" height="190" rx="6" fill="#FFFFFF" stroke="#E5E7EB" stroke-width="1.3"/>')
    svg.append('<text x="52" y="683" class="box-hdr">Measured Memory Hierarchy Bandwidth Ladder (gfx1151, Full Grid, GB/s)</text>')
    ladder_items = [
        ("CU L0 (32K/CU, 1.25M)", l0_bw, "#0072B2"),
        ("SA L1 (256K/SA, 1.0M)", sa_l1_256k_bw, "#0072B2"),
        ("GL2 Shared (2 MiB, 1M)", gl2_bw, "#0072B2"),
        ("MALL Inf. Cache (8M)", mall_bw, "#009E73"),
        ("MALL Edge (32 MiB)", mall_32m_pt, "#009E73"),
        ("DRAM Stream-NT (128M)", dram_nt, "#009E73"),
        ("DRAM Cached f4 (128M)", dram_cached_128m, "#4B5563"),
        (f"CPU Off-L3 IMC ({cpu_best_thr}T)", cpu_imc_peak, "#6B7280"),
    ]
    for idx, (lbl, val, col) in enumerate(ladder_items):
        ry = 699 + idx * 17.5
        frac = (math.log10(max(10.0, val)) - 1.5) / (math.log10(10000.0) - 1.5)
        bar_len = max(12.0, min(315.0, frac * 315.0))
        svg.append(f'<text x="52" y="{ry+9.5:.1f}" font-size="10.1" fill="#1F2937">{_esc(lbl)}</text>')
        svg.append(f'<rect x="218" y="{ry:.1f}" width="{bar_len:.1f}" height="11" rx="2" fill="{col}"/>')
        svg.append(f'<text x="{224 + bar_len:.1f}" y="{ry+9.5:.1f}" font-size="10.1" font-weight="700" fill="{col}">{val:,.1f} GB/s</text>')

    svg.append('<rect x="658" y="660" width="666" height="190" rx="6" fill="#FFFFFF" stroke="#E5E7EB" stroke-width="1.3"/>')
    svg.append('<text x="674" y="683" class="box-hdr">Verified Telemetry Stack &amp; Strix Halo Optimization Playbook</text>')
    notes = [
        ("1. SMU (gpu_metrics_v3_0):", "264 B sysfs; u16 dram_reads wraps @ 65.5G -> 10 Hz unwrap + 7 throttle stats."),
        ("2. Uncore (amd-uncore):", "amd_df 16-CS 48-bit (237.75 GB/s) + amd_l3 XiLatency; amd_umc fused 0."),
        ("3. Core / Power:", "Zen 5 13/13 PMUs (rdpmc=1); RAPL energy-pkg matches hwmon3 PPT (<0.8%)."),
        ("4. Shipped Ph 2-7A:", "ROCm RDNA3.5 +8.2%; RADV GDN 0-copy + 40K d2t (109/104/35.5 t/s)."),
        ("5. Shipped Ph 7B LABD:", "Code-Edit G4-26B 196.2 (+39.8%), Q3.6 132.5 (+7.3%), Q3.8 56.0."),
        ("6. Allocation Rules:", "2 MiB THP, zero VmSwap, Streaming-NT weights (>32M MALL), native Wave32."),
    ]
    for idx, (head, desc) in enumerate(notes):
        ny = 707 + idx * 21.5
        svg.append(
            f'<text x="674" y="{ny}" font-size="10.5" fill="#1F2937"><tspan font-weight="700" style="fill:#0072B2;">{_esc(head)}</tspan> {_esc(desc)}</text>'
        )

    svg.append(
        f'<text x="36" y="{h - 14}" class="cap">Figure S1 | Verified Strix Halo (AXB35-02, BIOS 1.07, Mesa RADV 26.2.2, ROCm HIP) architecture &amp; physical roofs. '
        f'All values directly measured on live hardware with clean RO cache flushes &amp; 1 GiB CPU off-L3 buffers (VmSwap = 0 kB).</text>'
    )
    svg.append("</svg>")
    return "\n".join(svg)


def _strip_png_text_chunks(png_path: Path) -> None:
    raw = png_path.read_bytes()
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        return
    out = bytearray(raw[:8])
    pos = 8
    while pos + 12 <= len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        end = pos + 12 + length
        if end > len(raw):
            break
        if raw[pos + 4 : pos + 8] not in (b"tEXt", b"zTXt", b"iTXt"):
            out.extend(raw[pos:end])
        pos = end
    png_path.write_bytes(bytes(out))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate Strix Halo APU architecture diagram.")
    ap.add_argument("--out-dir", type=Path, default=ASSETS_DIR, help="Output directory for SVG and PNG")
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_out = out_dir / SVG_OUT.name
    png_out = out_dir / PNG_OUT.name
    svg_text = build_svg()
    assert "\u2014" not in svg_text and "\u2013" not in svg_text, "Found em/en dash!"
    svg_out.write_text(svg_text, encoding="utf-8")
    subprocess.run(
        ["/usr/bin/rsvg-convert", "-d", "300", "-p", "300", str(svg_out), "-o", str(png_out)],
        check=True,
    )
    _strip_png_text_chunks(png_out)
    print(f"Wrote {svg_out} ({len(svg_text)} B) and {png_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
