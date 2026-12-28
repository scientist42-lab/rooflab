# Verified Hardware Roofline Matrix

Measured Layer-0/Tier-B silicon baselines shipped in `profiles/` (zero spec-sheet guesses). Every row below is generated directly from checked-in JSON probe artifacts.

## Add Your GPU / APU / Mac in 10 Seconds

Want your hardware in this matrix (Apple M1-M4, RTX 3060/4070/4080/5080, AMD RX 7900 XTX / 9070 XT, Jetson Orin / Thor, Intel Arc, or multi-GPU servers)? Run one zero-install command to generate a privacy-scrubbed receipt and 1-click GitHub submission link (UUIDs, usernames, local paths, and private IPs are automatically redacted):

```bash
uvx rooflab probe --detect-only --submit-url
# Or collect a standardized, validated rooflab_bundle_v1 artifact (doctor + probe + CSV/MD diff):
uvx rooflab bundle collect --out my_host_bundle.json --submit-url
uvx rooflab bundle compare bundles/strix_halo_gfx1151_v070.json my_host_bundle.json --format md
# Or with measured llama-bench / test-backend-ops bandwidth:
uvx rooflab probe --engine llamacpp --out silicon_profile_v4.json --submit-url
```

See [docs/BUNDLE_SCHEMA.md](BUNDLE_SCHEMA.md) for submitting a validated `rooflab_bundle_v1` JSON directly via PR under `bundles/` (automatically checked by CI).

## Verified Silicon Baselines

| Hardware | Arch | Compute Units | Memory / L2 | Measured GPU BW (GB/s) | PCIe D2H (GB/s) | Profile Source |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| NVIDIA B300 SXM6 PC | `sm_103` | 148 SMs | L2 126 MiB | `5664.1` | `56.4` | `profiles/hbm_datacenter_atlas_v3.json` |
| NVIDIA H200 | `sm_90` | 132 SMs | L2 60 MiB | `3998.6` | `54.4` | `profiles/hbm_datacenter_atlas_v3.json` |
| NVIDIA H100 80GB HBM3 | `sm_90` | 132 SMs | L2 50 MiB | `2952.7` | `42.1` | `profiles/layer_probe_atlas_v3.json` |
| NVIDIA A100-SXM4-80GB | `sm_80` | 108 SMs | 79.3 GiB / L2 40 MiB | `1717.1` | `13.2` | `profiles/colab_a100_sm80.json` |
| NVIDIA GeForce RTX 5090 | `sm_120` | 170 SMs | L2 96 MiB | `1671.2` | `56.4` | `profiles/rtx_trilogy_atlas_v3.json` |
| NVIDIA RTX PRO 6000 Blackwell Workstation Edition | `sm_120` | 188 SMs | L2 128 MiB | `1610.1` | `14.1` | `profiles/blackwell_workstation_atlas_v3.json` |
| NVIDIA RTX PRO 6000 Blackwell Server Edition | `sm_120` | 188 SMs | L2 128 MiB | `1491.8` | `56.2` | `profiles/layer_probe_atlas_v3.json` |
| NVIDIA GeForce RTX 4090 | `sm_89` | 128 SMs | L2 72 MiB | `946.0` | `26.3` | `profiles/blackwell_workstation_atlas_v3.json` |
| NVIDIA GeForce RTX 3090 | `sm_86` | 82 SMs | L2 6 MiB | `862.3` | `2.9` | `profiles/blackwell_workstation_atlas_v3.json` |
| Tesla T4 | `sm_75` | 40 SMs | 14.6 GiB / L2 4 MiB | `279.9` | `13.1` | `profiles/colab_t4_v2.json` |
| NVIDIA L4 | `sm_89` | 58 SMs | 22.0 GiB / L2 48 MiB | `258.9` | `13.2` | `profiles/layer_probe_atlas_v3.json` |
| AMD Radeon 8060S Graphics | `gfx1151` | - | 124.0 GiB UMA | `225.0` | `70.2` | `profiles/strix_halo_v2.json` |
| Quadro P1000 | `sm_61` | - | 3.9 GiB | `88.1` | `13.1` | `profiles/orion_p52_v2.json` |

## Most Wanted Community Hardware

- **Apple Silicon (Metal / MLX):** M1/M2/M3/M4 Pro, Max, and Ultra
- **NVIDIA Consumer & Edge:** RTX 3060/3080/4070/4080/5070/5080, Jetson AGX Orin / Thor
- **AMD Discrete & APU:** RX 7900 XTX, RX 9070 XT, MI300X, Ryzen AI laptops
- **Intel Discrete / Arc:** Arc A770, Arc B580

*Generated from checked-in `profiles/*.json` via `rooflab.render_hardware_matrix_markdown`.*
