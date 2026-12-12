# Experiment Ledger (Hash-Chained)

| # | Slice | Hardware | Model | Verdict | A/B | pp | tg | Parity | Peak VRAM | Swap | Hash |
|---:|---|---|---|---|---|---:|---:|---|---:|---:|---|
| 0 | `U1_mmvq_q4_q8_q4k` | `orion-p52` | `gemma4-e2b` | **KEPT** | 3/3 | n/a | +8.69% | `BIT_EXACT` | n/a | 0 kB | `59f9501b3d` |
| 1 | `U1_mmvq_q4_q8_q4k` | `orion-p52` | `lfm3-1.7b` | **KEPT** | 3/3 | n/a | +5.37% | `BIT_EXACT` | n/a | 0 kB | `d6f2b808a3` |
| 2 | `U1_mmvq_q4_q8_q4k` | `orion-p52` | `lfm24b` | **KEPT** | 3/3 | n/a | +5.37% | `BIT_EXACT` | n/a | 0 kB | `2b15d79dcd` |
| 3 | `U1_mmvq_q4_q8_q4k` | `orion-p52` | `gemma4-26b` | **KEPT** | 3/3 | n/a | +6.41% | `BIT_EXACT` | n/a | 0 kB | `f3d39f6ae5` |
| 4 | `U1_mmvq_q4_q8_q4k` | `orion-p52` | `qwen36-35b` | **KEPT** | 3/3 | n/a | +3.13% | `BIT_EXACT` | n/a | 0 kB | `f274c48353` |
| 5 | `U2_gdn_pascal` | `orion-p52` | `qwen36-35b-pp` | **KEPT** | 3/3 | +4.23% | n/a | `BIT_EXACT` | n/a | 0 kB | `5f96b40145` |
| 6 | `U2_gdn_pascal` | `orion-p52` | `qwen36-35b-tg` | **KEPT** | 3/3 | n/a | +3.36% | `BIT_EXACT` | n/a | 0 kB | `53f94cf277` |
| 7 | `U3_fattn_h2_smem` | `orion-p52` | `gemma4-e2b-pp1024` | **REVERTED** | 0/3 | -11.76% | n/a | `NOT_RUN` | n/a | 0 kB | `9788b04626` |
| 8 | `U4_fused_mmvq_pascal` | `orion-p52` | `gemma4-e2b+lfm3` | **REVERTED** | 0/3 | n/a | -1.22% | `NOT_RUN` | n/a | 0 kB | `c7dfb201a9` |
| 9 | `U4_drafter_pack` | `orion-p52` | `gemma4-26b-mtp` | **KEPT** | 3/3 | n/a | +8.17% | `BIT_EXACT` | n/a | 0 kB | `cc635b6538` |
| 10 | `U4_drafter_pack` | `orion-p52` | `qwen36-35b-dflash` | **KEPT** | 3/3 | n/a | +9.15% | `BIT_EXACT` | n/a | 0 kB | `2b6218b9d6` |
| 11 | `U4_drafter_pack` | `orion-p52` | `lfm24b-dflash` | **KEPT** | 3/3 | n/a | +4.68% | `BIT_EXACT` | n/a | 0 kB | `46bf00be84` |
| 12 | `U4_drafter_pack` | `orion-p52` | `lfm3-dflash` | **KEPT** | 3/3 | n/a | +2.06% | `BIT_EXACT` | n/a | 0 kB | `2737ca2318` |
| 13 | `U5_mmq_load_tiles_ldg32` | `orion-p52` | `micro_lab` | **DISPROVEN** | 0/3 | n/a | -14.42% | `NOT_RUN` | n/a | 0 kB | `37d2a79076` |
| 14 | `V1_cuda_graph_multishape` | `orion-p52` | `qwen36-35b-dflash` | **KEPT** | 3/3 | n/a | +1.49% | `BIT_EXACT` | n/a | 0 kB | `fbe4620bc5` |
| 15 | `V2_q8k_avx2_and_flat` | `orion-p52` | `qwen36-35b` | **REVERTED** | 2/3 | n/a | +0.27% | `NOT_RUN` | n/a | 0 kB | `70c118de82` |
| 16 | `V3a_dflash2_row0_skip` | `orion-p52` | `qwen36-35b-dflash` | **REVERTED** | 1/3 | n/a | -0.91% | `NOT_RUN` | n/a | 0 kB | `3a61813c8f` |
| 17 | `V4` | `orion-p52` | `multi-preset` | **REVERTED** | 0/3 | n/a | n/a | `NOT_RUN` | n/a | 0 kB | `86c72db3b2` |
| 18 | `V5` | `orion-p52` | `multi-preset` | **KEPT** | 3/3 | n/a | n/a | `BIT_EXACT` | n/a | 0 kB | `db1da7476e` |
| 19 | `V6` | `orion-p52` | `multi-preset` | **KEPT** | 3/3 | n/a | n/a | `BIT_EXACT` | n/a | 0 kB | `6d269f4607` |
| 20 | `V8` | `orion-p52` | `multi-preset` | **KEPT** | 3/3 | n/a | n/a | `BIT_EXACT` | n/a | 0 kB | `bc49fba9ca` |
| 21 | `Cand1_FRSpec_VocabTrim` | `orion-p52` | `qwen36-35b+gemma4-26b` | **REVERTED** | 0/3 | n/a | -8.30% | `FAIL` | 3840 MiB | 0 kB | `f3d14d008c` |
| 22 | `Cand2_AVX2_FA_D256_128k_dflash` | `orion-p52` | `qwen36-35b-128k-dflash` | **KEPT** | 3/3 | +93.70% | +54.10% | `BIT_EXACT` | 3778 MiB | 0 kB | `b7751a17fa` |
| 23 | `Cand3A_DFlash2_ConvFusion` | `orion-p52` | `qwen36-35b-dflash` | **REVERTED** | 0/3 | n/a | +0.00% | `BIT_EXACT` | 3824 MiB | 0 kB | `f5dcd67edd` |
| 24 | `Cand3C1_Adaptive_DraftLength` | `orion-p52` | `lfm3-dflash+qwen36-35b-dflash` | **KEPT** | 3/3 | n/a | +20.77% | `BIT_EXACT` | 3867 MiB | 0 kB | `e4a2b5b837` |
| 25 | `Cand3C2_NGramSuffix_HybridSpec` | `orion-p52` | `qwen36-35b-dflash+128k+gemma4-26b-mtp` | **KEPT** | 3/3 | n/a | +12.58% | `BIT_EXACT` | 3871 MiB | 0 kB | `a01d4d4e7e` |
| 26 | `Cand4_AVX2_Q4K_Q6K_2x4_GEMM` | `orion-p52` | `qwen36-35b-pp128+dflash+inkling2` | **KEPT** | 3/3 | +8.58% | +0.00% | `BIT_EXACT` | 3856 MiB | 0 kB | `e825045167` |
| 27 | `Cand5_V7_Pascal_SM61_MMQ` | `orion-p52` | `gemma4-26b-mtp+qwen36-35b-dflash` | **KEPT** | 3/3 | +1.70% | +2.31% | `BIT_EXACT` | 3749 MiB | 0 kB | `0221bf24fe` |
| 28 | `Cand6A_SetRows_Q8_0_Warp` | `orion-p52` | `gemma4-26b-mtp+lfm3+qwen36-35b-dflash` | **KEPT** | 7/7 | +0.59% | +0.63% | `BIT_EXACT` | 3733 MiB | 0 kB | `23bf925b27` |
| 29 | `Cand6B_Rope_QKNorm_SetRows_Fusion` | `orion-p52` | `gemma4-26b-mtp+lfm24b-dflash+qwen36-35b-dflash+lfm3` | **REVERTED** | 2/7 | +0.23% | -0.02% | `BIT_EXACT` | 3733 MiB | 0 kB | `9941cf3064` |
| 30 | `Cand7A_LFM_ShortConv_6to1_Fusion` | `orion-p52` | `lfm3+lfm3-dflash+lfm24b+lfm24b-dflash` | **KEPT** | 7/7 | +1.70% | +1.97% | `BIT_EXACT` | 3711 MiB | 0 kB | `0f1bfedcb3` |
| 31 | `Cand7B_DSpark_Cleanup_32K_Loop` | `orion-p52` | `lfm3-dflash+lfm24b-dflash+inkling2-iq4xs-dflash` | **KEPT** | 7/7 | +1.67% | +2.42% | `BIT_EXACT` | 3711 MiB | 0 kB | `354896de08` |
| 32 | `Cand8_Gemma4_E2B_77M_MTP_Q4_0` | `orion-p52` | `gemma4-e2b-mtp` | **KEPT** | 3/3 | +0.22% | +67.60% | `BIT_EXACT` | 2759 MiB | 0 kB | `fa204b0dcf` |
| 33 | `Cand9_ZeroVRAM_Config_SoT_Cache_HTML` | `orion-p52` | `gemma4-e2b-mtp+gemma4-e2b-sot+inkling2-all12` | **KEPT** | 3/3 | +90.88% | +34.46% | `BIT_EXACT` | 3697 MiB | 0 kB | `b05b57f688` |
| 34 | `W1` | `orion_p52_sm61` | `qwen36-35b, qwen36-35b-dflash, qwen36-35b-128k, lfm3, lfm24b, lfm24b-dflash` | **KEPT** | 3/3 | +2.71% | +2.48% | `BIT_EXACT` | 3716 MiB | 0 kB | `37e9c69b8d` |
| 35 | `W3` | `orion-p52-p1000-sm61` | `gemma4-26b-mtp,gemma4-e2b-mtp,inkling2-q4km-128k-solo` | **KEPT** | 3/3 | +0.00% | +6.01% | `BIT_EXACT` | 3863 MiB | 0 kB | `dccb9cc08f` |
| 36 | `W7` | `colab_l4_24gb_sm89` | `inkling2-q4km-128k-solo` | **DISPROVEN** | 0/0 | +0.00% | +0.00% | `FAIL` | n/a | 0 kB | `5bb9b4ba85` |
| 37 | `G2_L2` | `orion_p52_sm61_i7_8850h` | `qwen36-35b-dflash,gemma4-26b-mtp,lfm24b-dflash,inkling2-q4km-128k-solo` | **KEPT** | 3/3 | +19.41% | +1.33% | `BIT_EXACT` | 3867 MiB | 0 kB | `35e1764ee6` |
| 38 | `W14` | `orion_p52_sm61_i7_8850h` | `gemma4-e2b-mtp,qwen36-35b-dflash,lfm24b-dflash,gemma4-26b-mtp` | **KEPT** | 4/4 | +0.00% | +0.00% | `BIT_EXACT` | 3869 MiB | 0 kB | `8c600f61bb` |
| 39 | `W4` | `orion-p52` | `qwen36-35b+gemma4-26b+lfm24b+inkling2` | **KEPT** | 3/3 | +9.52% | +10.61% | `BIT_EXACT` | 3865 MiB | 0 kB | `4533cd8f70` |
| 40 | `W8` | `orion-p52` | `qwen36-35b-dflash+lfm24b-dflash+gemma4-26b-mtp` | **KEPT** | 3/3 | +36.07% | +4.51% | `BIT_EXACT` | 3843 MiB | 0 kB | `d51e92c367` |
| 41 | `W3-1` | `orion_p52_sm61+colab_l4_sm89` | `lfm24b-dflash,qwen36-35b-dflash,gemma4-26b-mtp,lfm3-dflash` | **KEPT** | 1/1 | +10.50% | +2.83% | `BIT_EXACT` | 3881 MiB | 0 kB | `4283325721` |
| 42 | `W3-2` | `orion_p52_sm61` | `qwen36-35b-dflash,lfm3-dflash,gemma4-26b-mtp,lfm24b-dflash` | **KEPT** | 3/3 | +0.08% | +4.05% | `KLD_PASS` | 3881 MiB | 0 kB | `e9f75b3280` |
| 43 | `W3-4_CPU_MOE` | `orion_p52_sm61` | `qwen36-35b-dflash,lfm24b-dflash,gemma4-26b-mtp` | **REVERTED** | 0/3 | -2.50% | -3.11% | `BIT_EXACT` | 3860 MiB | 0 kB | `da28f5815e` |
| 44 | `W3-4_ROUTER_F32_KLD` | `colab_l4_sm89` | `gemma4-26b` | **DISPROVEN** | 0/0 | +0.00% | +0.00% | `FAIL` | n/a | 0 kB | `1ced86d9cb` |
| 45 | `W3-5` | `orion_p52_sm61+colab_t4_l4` | `all_6_models+138_colab_traces` | **KEPT** | 0/0 | +0.00% | +0.00% | `BIT_EXACT` | n/a | 0 kB | `4738187f25` |
| 46 | `W3-6A` | `orion_p52_sm61` | `inkling2-q4km,inkling2-q4km-128k-solo` | **KEPT** | 2/3 | +20.00% | +10.43% | `KLD_PASS` | 3885 MiB | 0 kB | `4a3e2e5686` |
| 47 | `W3-6B` | `orion_p52_sm61` | `qwen36-35b-dflash` | **KEPT** | 1/1 | +18.36% | +5.91% | `KLD_PASS` | 3825 MiB | 0 kB | `b0b175c57d` |
| 48 | `W3-7_DFLY` | `orion_p52_sm61+colab_l4_sm89` | `VARIANT_DFLY (Qwen3.5-0.8B PoC + llama.cpp runtime)` | **KEPT** | 0/0 | +0.00% | +0.00% | `BIT_EXACT` | 14 MiB | 0 kB | `39f7fb0261` |
| 49 | `W3_296_CT4A` | `colab_l4_sm89` | `Qwen3.6-35B-A3B + Qwen3.5-0.8B (248320 vocab)` | **KEPT** | 3/3 | +0.00% | +5.20% | `BIT_EXACT` | n/a | 0 kB | `3b90c5d9cd` |
| 50 | `W3_COMBINED_P52` | `orion_p52_sm61` | `lfm24b-dflash,gemma4-26b-mtp,lfm3-dflash,inkling2-q4km-128k-solo,qwen36-35b-dflash` | **KEPT** | 3/3 | +20.00% | +5.07% | `KLD_PASS` | 3885 MiB | 0 kB | `19e5218b8c` |
| 51 | `W4-1` | `orion_p52_sm61` | `gemma4-e2b-mtp,lfm24b-dflash,gemma4-26b-mtp` | **REVERTED** | 0/1 | +0.00% | -6.10% | `FAIL` | 3879 MiB | 0 kB | `afed72d153` |
| 52 | `W4-2A` | `orion_p52_sm61` | `qwen36-35b-dflash,lfm3-dflash` | **KEPT** | 1/1 | +0.00% | +1.41% | `KLD_PASS` | 3869 MiB | 0 kB | `f55e03e49e` |
| 53 | `W4-2B` | `orion_p52_sm61` | `gemma4-e2b-mtp,gemma4-26b-mtp,qwen36-35b-dflash,lfm3-dflash,lfm24b-dflash` | **KEPT** | 1/1 | +0.00% | +5.05% | `BIT_EXACT` | 3869 MiB | 0 kB | `ea74a6ce51` |
| 54 | `W4-3A` | `orion_p52_sm61` | `qwen36-35b-dflash` | **KEPT** | 1/1 | +0.00% | +6.23% | `BIT_EXACT` | 3869 MiB | 0 kB | `f2d3b49233` |
| 55 | `W4-3B` | `orion_p52_sm61` | `inkling2-q4km-128k-solo` | **KEPT** | 1/1 | +0.00% | +3.91% | `BIT_EXACT` | 3859 MiB | 0 kB | `b6b58c04b8` |
| 56 | `W4_COMBINED_P52` | `orion_p52_sm61` | `gemma4-e2b-mtp,lfm3-dflash,gemma4-26b-mtp,lfm24b-dflash,qwen36-35b-dflash,inkling2-q4km-128k-solo` | **KEPT** | 3/3 | +24.42% | +5.84% | `KLD_PASS` | 3879 MiB | 0 kB | `418e092bf3` |
| 57 | `W4-C2` | `colab_l4_sm89` | `Qwen3.6-35B-A3B + Qwen3.5-0.8B (generalist r=16 merged Q4_0/Q4_K_M)` | **KEPT** | 3/3 | +0.00% | +6.28% | `BIT_EXACT` | 478 MiB | 0 kB | `56e6516fb7` |
| 58 | `W4-C2A` | `colab_l4_sm89` | `Gemma-4-26B-A4B-it-qat + Gemma-4-E2B-it-qat MTP drafters` | **KEPT** | 3/3 | +0.00% | +6.88% | `BIT_EXACT` | 240 MiB | 0 kB | `8d0197cce0` |
| 59 | `W4_SYSMODEL_V3_1` | `orion_p52_sm61+colab_t4_l4` | `all_6_models+138_colab_traces` | **KEPT** | 0/0 | +0.00% | +0.00% | `BIT_EXACT` | n/a | 0 kB | `0daff4677b` |
| 60 | `W5-2_MDP_STOP` | `orion_p52_sm61` | `gemma4-26b-mtp,gemma4-e2b-mtp,qwen36-35b-dflash` | **REVERTED** | 1/3 | -10.50% | -2.28% | `FAIL` | 3873 MiB | 0 kB | `2d43ade252` |
| 61 | `W5-1E-v2_MMQ_SM61` | `orion_p52_sm61` | `gemma4-e2b-mtp,lfm3-dflash,gemma4-26b-mtp,qwen36-35b-dflash,inkling2-q4km-128k-solo` | **KEPT** | 3/3 | +3.15% | +10.29% | `BIT_EXACT_4OF5` | 3873 MiB | 0 kB | `cf5daf50fd` |
| 62 | `W5-6A_CPU_MOE` | `orion_p52_sm61` | `qwen36-35b-dflash,gemma4-26b-mtp,lfm24b-dflash,inkling2-q4km-128k-solo` | **REVERTED** | 1/3 | +0.03% | -0.95% | `BIT_EXACT` | 3883 MiB | 0 kB | `9edcda4d85` |
| 63 | `W5-7A_Q81_CACHE` | `orion_p52_sm61` | `gemma4-e2b-mtp,lfm3-dflash,qwen36-35b-dflash,gemma4-26b-mtp` | **REVERTED** | 2/3 | +0.24% | +0.70% | `BIT_EXACT` | 3873 MiB | 0 kB | `d6322ea130` |
| 64 | `W5-8_VECQ` | `orion_p52_sm61` | `inkling2-q4km-128k-solo,qwen36-35b-dflash,gemma4-e2b-mtp,gemma4-26b-mtp` | **REVERTED** | 1/3 | +2.37% | -0.43% | `FAIL` | 3895 MiB | 514328 kB | `27a9764dd1` |
| 65 | `W5-9_PENALTY_OPT` | `orion_p52_sm61` | `lfm3-dflash,lfm24b-dflash,gemma4-e2b-mtp,qwen36-35b-dflash` | **KEPT** | 4/4 | +1.40% | +7.19% | `BIT_EXACT` | 3880 MiB | 0 kB | `87e06a591f` |
| 66 | `W5-10_Q8_LDS128` | `orion_p52_sm61` | `lfm3-dflash,gemma4-e2b-mtp,qwen36-35b-dflash` | **REVERTED** | 0/4 | -1.33% | -4.09% | `BIT_EXACT` | 3876 MiB | 0 kB | `283e0f1676` |
| 67 | `W5-11_LONGCTX_FA` | `orion_p52_sm61` | `inkling2-q4km-128k-solo,lfm3-dflash` | **REVERTED** | 1/4 | n/a | -5.98% | `BIT_EXACT` | 3890 MiB | 193492 kB | `682377e586` |
| 68 | `W5-12_E2B_LONGCTX_FA` | `orion_p52_sm61` | `gemma4-e2b-mtp` | **KEPT** | 4/4 | n/a | +4.02% | `BIT_EXACT` | 2653 MiB | 0 kB | `09243d3da1` |
| 69 | `W5-11v2_LONGCTX_SPLITKV` | `orion_p52_sm61` | `inkling2-q4km-128k-solo,qwen36-35b-128k` | **KEPT** | 4/4 | n/a | +35.23% | `BIT_EXACT` | 3890 MiB | 0 kB | `bce8be1b90` |
| 70 | `W5-14_DIST_AVX2` | `orion_p52_sm61` | `inkling2-q4km-128k-solo` | **REVERTED** | 3/4 | n/a | +1.12% | `BIT_EXACT` | 3890 MiB | 0 kB | `fd67571b0c` |
| 71 | `HEBEL1_HUGEPAGES_PMU` | `orion_p52_sm61` | `lfm24b-dflash,inkling2-q4km-128k-solo` | **DISPROVEN** | 0/4 | -15.59% | -18.44% | `BIT_EXACT` | 3928 MiB | 0 kB | `ef9be7663b` |
| 72 | `W6A_R1_CACHE_RAM` | `orion_p52_sm61` | `qwen36-35b-dflash` | **REVERTED** | 5/6 | +7.83% | +4.79% | `BIT_EXACT` | 3904 MiB | 0 kB | `fd3ab9b011` |
| 73 | `W6A_R3_SPEC_UNLOCK` | `orion_p52_sm61` | `lfm3-dflash,gemma4-e2b-mtp,gemma4-26b-mtp,qwen36-35b-dflash` | **KEPT** | 6/6 | n/a | +1.47% | `BIT_EXACT` | 2978 MiB | 0 kB | `5fbff225e8` |
| 74 | `W6A_R6_QWEN36_128K_NGRAM_SUFFIX` | `orion_p52_sm61` | `qwen36-35b-128k` | **KEPT** | 6/6 | n/a | +8.82% | `BIT_EXACT` | 3898 MiB | 0 kB | `a4ecc82488` |
| 75 | `W5_A3B_GEMMA4_26B_MC944` | `orion_p52_sm61` | `gemma4-26b-mtp` | **REVERTED** | 6/6 | n/a | +2.70% | `FAIL` | 3868 MiB | 0 kB | `1f5bc39f9d` |
| 76 | `W6A_R3B_QWEN36_NMAX5_MC600` | `orion_p52_sm61` | `qwen36-35b-dflash` | **DISPROVEN** | 3/6 | n/a | -1.58% | `FAIL` | 3896 MiB | 0 kB | `99c301471e` |
| 77 | `W6A_R7B_W4_ADMIT_MARGIN` | `orion_p52_sm61` | `lfm24b-dflash,gemma4-26b-mtp` | **DISPROVEN** | 0/6 | n/a | -3.40% | `FAIL` | 3869 MiB | 0 kB | `c15a6c60af` |
| 78 | `W6A_R2_LOCAL_DRAFTERS` | `orion_p52_sm61` | `gemma4-e2b-mtp,qwen36-35b-dflash` | **DISPROVEN** | 0/6 | n/a | -20.63% | `FAIL` | 2771 MiB | 0 kB | `822b4fbd97` |
| 79 | `W6A_SLICE_M1_CLOSED_LOOP_DYNK` | `orion_p52_sm61` | `lfm3-dflash,gemma4-e2b-mtp,qwen36-35b-dflash` | **REVERTED** | 1/6 | n/a | -2.74% | `BIT_EXACT` | 3889 MiB | 0 kB | `c238a8ae2b` |
| 80 | `PR1_STOCK_E300919_E2E_AB` | `orion_p52_sm61` | `gemma-4-E2B-it-qat-UD-Q4_K_XL` | **KEPT** | 6/6 | n/a | +9.46% | `BIT_EXACT` | 1604 MiB | 0 kB | `5ab64d00d5` |
| 81 | `W6A_PKG_E_VRAM72_MOE_CACHE` | `orion_p52_sm61` | `qwen36-35b-128k-dflash,gemma4-26b-mtp,qwen36-35b-dflash,lfm24b-dflash` | **KEPT** | 6/6 | -0.13% | +5.65% | `KLD_PASS` | 3910 MiB | 0 kB | `14efd914b6` |
| 82 | `W6B_GATE_A_W8_PREDRAFT` | `orion_p52_sm61` | `gemma4-26b-mtp,lfm24b-dflash,qwen36-35b-dflash` | **DISPROVEN** | 3/6 | n/a | +0.41% | `FAIL` | 3934 MiB | 0 kB | `5c4e56fa5b` |
| 83 | `W6B_GATE_B_O1_MOE_TOP_P` | `orion_p52_sm61` | `gemma4-26b-mtp,qwen36-35b-dflash` | **DISPROVEN** | 6/6 | n/a | +5.58% | `KLD_PASS` | 3932 MiB | 0 kB | `1ce6ceffb9` |
| 84 | `W6B_GATE_C_M5_ADAPTIVE_MARGIN` | `orion_p52_sm61` | `gemma4-26b-mtp,qwen36-35b-dflash,lfm24b-dflash` | **DISPROVEN** | 0/6 | n/a | -3.49% | `FAIL` | 3908 MiB | 0 kB | `581706dc8b` |
| 85 | `W5_F_GEMMA4_E2B_DPACE` | `orion_p52_sm61` | `gemma4-e2b-mtp` | **DISPROVEN** | 0/6 | n/a | -3.67% | `FAIL` | 2782 MiB | 0 kB | `1558d89df4` |
| 86 | `W5_C_QWEN36_DFLASH2_DPACE` | `orion_p52_sm61` | `qwen36-35b-dflash` | **DISPROVEN** | 2/6 | n/a | -1.66% | `FAIL` | 3920 MiB | 0 kB | `364fc6259b` |
| 87 | `SLICE_M6_Q40_SM61_MMVQ` | `orion_p52_sm61` | `gemma4-e2b-mtp,lfm24b-dflash,gemma4-26b-mtp` | **KEPT** | 6/6 | n/a | +7.26% | `BIT_EXACT` | 2753 MiB | 0 kB | `a218bddb90` |
| 88 | `SLICE_M7V2_CPU_MOE_AND_TOPK` | `orion_p52_sm61` | `gemma4-26b-mtp,inkling2-q4km-128k-solo,lfm24b-dflash,qwen36-35b-dflash` | **KEPT** | 6/6 | +4.29% | +4.18% | `BIT_EXACT` | 3894 MiB | 0 kB | `521a3f924a` |
| 89 | `SLICE_M6B_Q80_SM61_MMVQ` | `orion_p52_sm61` | `lfm3-dflash,lfm3` | **KEPT** | 6/6 | +1.12% | +6.87% | `BIT_EXACT` | 3430 MiB | 0 kB | `b2d464b4c3` |
| 90 | `W5_SESSION_D_BF16_IMATRIX` | `colab_a100_80gb` | `gemma4-e2b,lfm3-1.7b` | **KEPT** | 3/4 | n/a | +0.00% | `KLD_PASS` | n/a | 0 kB | `0e5a70c81f` |
| 91 | `SLICE_M8_LAYER_PROFILE_METRICS` | `orion_p52_sm61` | `gemma4-26b-mtp,gemma4-e2b-mtp` | **KEPT** | 4/6 | -0.23% | +0.83% | `BIT_EXACT` | 3793 MiB | 0 kB | `d10456075a` |
| 92 | `W122B` | `orion_rtx3090_sm86` | `chandra-ocr-2,qwen4-35b,medgemma2-26b,lfm25-24b` | **KEPT** | 6/6 | n/a | +5.19% | `KLD_PASS` | 9126 MiB | 0 kB | `2d895dc1b2` |
| 93 | `W123A` | `orion_rtx3090_sm86` | `chandra-ocr-2,lfm25-24b-dspark` | **KEPT** | 6/6 | n/a | +12.86% | `BIT_EXACT` | n/a | 0 kB | `a2e1a7d07f` |
| 94 | `W123B` | `orion_rtx3090_sm86` | `chandra-ocr-2,medgemma2-e4b` | **KEPT** | 6/6 | -4.03% | n/a | `BIT_EXACT` | n/a | 0 kB | `978fb833c8` |
| 95 | `Gemma4-qatopt-a045` | `orion_rtx3090_sm86` | `gemma-4-26B-A4B-it-mtp-Q4_0` | **KEPT** | 6/6 | n/a | +3.27% | `BIT_EXACT` | n/a | 0 kB | `d30c61c3b3` |
| 96 | `Qwen4-v070-gate` | `orion_rtx3090_sm86` | `Qwen4-35B-A3B-UD-IQ4_XS` | **KEPT** | 6/6 | -11.14% | +71.89% | `BIT_EXACT` | n/a | 0 kB | `829dc56676` |
| 97 | `ColBound-v4` | `orion_rtx3090_sm86` | `gemma-4-26B-lm_head` | **DISPROVEN** | 0/128 | n/a | -23.20% | `BIT_EXACT` | 759 MiB | 0 kB | `7a5e7e2815` |
| 98 | `Chandra-ub4096` | `orion_rtx3090_sm86` | `chandra-ocr-2` | **KEPT** | 3/3 | -3.35% | +1.25% | `BIT_EXACT` | 9033 MiB | 0 kB | `2701b7867c` |
| 99 | `Job-B-v21` | `colab_l4_highmem` | `gemma-4-26B-A4B-it-mtp-Q4_0` | **DISPROVEN** | 6/10 | n/a | +0.04% | `BIT_EXACT` | n/a | 0 kB | `6f266eb2b2` |
| 100 | `Job-C-v2-5arch` | `colab_a100_80gb` | `llama.cpp-v0.7.0-38390c3ac` | **KEPT** | 0/0 | n/a | n/a | `BIT_EXACT` | n/a | 0 kB | `ea0890bbb3` |
| 101 | `W124-1B` | `orion_rtx3090_sm86` | `chandra-ocr-2` | **KEPT** | 6/6 | n/a | +14.80% | `KLD_PASS` | n/a | 0 kB | `6cf9cc6725` |
| 102 | `Qwen4-compact-48exp-IQ2_S` | `orion_rtx3090_sm86` | `Qwen4-35B-A3B-compact-48exp-IQ2_S-Q4_0` | **DISPROVEN** | 0/3 | n/a | -16.08% | `BIT_EXACT` | 21203 MiB | 0 kB | `ddc3b1d0ef` |
| 103 | `W125-AUTO-SPEC-FIX` | `orion_rtx3090_sm86` | `chandra-ocr-2` | **KEPT** | 0/0 | n/a | n/a | `BIT_EXACT` | 16222 MiB | 0 kB | `79b62602b5` |
| 104 | `W125-DRAFTER-B16` | `orion_rtx3090_sm86` | `chandra-ocr-2` | **DISPROVEN** | 0/1 | n/a | -0.49% | `FAIL` | n/a | 0 kB | `4dfd1629ac` |
| 105 | `W125-B2A` | `orion_rtx3090_sm86` | `chandra-ocr-2` | **DISPROVEN** | 4/4 | n/a | +0.66% | `BIT_EXACT` | n/a | 0 kB | `8e25ff191d` |
| 106 | `Qwen4-Q1-SideDMA` | `orion_rtx3090_sm86` | `Qwen4-35B-A3B-UD-IQ4_XS` | **DISPROVEN** | 0/1 | n/a | -19.80% | `NOT_RUN` | n/a | 0 kB | `f89f15c4ba` |
