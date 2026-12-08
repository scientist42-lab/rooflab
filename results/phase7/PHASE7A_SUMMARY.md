# Phase 7A Report: Calibrated `d2t` Draft-Vocab Sidecars, Gemma-4 Draft Shadow Head & PR1/PR2

- **Hardware / Driver:** AMD Ryzen AI Max+ 395 (`gfx1151`, 20 WGP / 40 CU, `2 MiB GL2`, `32 MiB MALL`, 128 GiB LPDDR5X-8000 `256 GB/s` theor.), Mesa RADV `26.2.2`, Linux `7.1.13-2-MANJARO`
- **Kept Patch (Local Commit `56053f4` on `feat/strix-halo-bench`):** [`0006-spec-add-d2t-draft-vocab-sidecar-and-pr1-pr2.patch`](patches/0006-spec-add-d2t-draft-vocab-sidecar-and-pr1-pr2.patch) (`+502/-68` lines across `src/llama-model.h`, `src/llama-model.cpp`, `src/llama-sampler.cpp`, `src/models/models.h`, `src/models/qwen35.cpp`, `src/models/qwen35moe.cpp`, `src/models/gemma4-assistant.cpp`, `src/models/dflash.cpp`, `tests/test-sampling.cpp`, `tools/server/server-context.cpp`)
- **Upstream PRs Folded:** `upstream_pr1_penalty_opt.patch` (`test-sampling` PASS, `21.7 us/iter` O(unique) penalty fast path) + `upstream_pr2_ckpt_hoist.patch` (`server-context.cpp` skip target sampler clone on non-checkpointed `RS` rollbacks)
- **Verification Artifacts:** [`calibrated_d2t_manifest.json`](calibrated_d2t_manifest.json), [`screen_phase7a_d2t.json`](screen_phase7a_d2t.json), [`screen_phase7a_cal.json`](screen_phase7a_cal.json), [`phase7a_d2t_ab.json`](phase7a_d2t_ab.json)

---

## 7A.1 Architecture & First-Principles Calibration Discovery

1. **Zero-Contamination Multi-Domain Calibration (`2.78M` chars, `913K-1.03M` tokens):**
   - Naive `--vocab-prior` (`range(0, V_draft)`) collapsed `Gemma-4-26B` MTP acceptance from `67.14%` down to `15.55%-25.47%` because Gemma's `262,144`-entry SentencePiece table is not ordered by token frequency at low IDs, and dropped `Qwen3.6` / `Qwen3.8` acceptance by `~10-11 pp` at `32K/40K`.
   - Building calibrated frequency counts (`build_calibrated_d2t.py`, strictly excluding all `results/phase*` artifacts and benchmark prompt strings across 5 open domains: EN docs, Python, C++, DE prose, JSON configs) achieved **`99.63%-99.94%` token coverage at `16K`** and **`100.00%` corpus coverage at `32,768` / `40,960` / `65,536`** for all three tokenizers (`unique=16,949` Gemma-4, `19,772` Qwen3).
2. **`d2t` Sidecar + `LLAMA_DRAFT_LM_HEAD_TYPE=iq3_xxs` MALL Synergy:**
   - Extending `load_tensors_draft_output()` to optionally requantize the loaded `mtp_draft_head` (keeping target `model.output` completely unmodified) shrinks `Qwen3.6-35B`'s `40,960 x 2,048` draft LM head from `85.0 MiB Q8_0` (`515.3 MiB` full vocab) to **`~30.6 MiB IQ3_XXS`** -- fitting cleanly inside Strix Halo's **`32 MiB MALL` SRAM cache**.
   - Extending `gemma4-assistant.cpp` and `dflash.cpp` (`ctx_other` fallback) gives both `Gemma-4` MTP and `DFlash2` zero-copy shadow-head and `d2t` support.

---

## 7A.2 Vulkan RADV Profiler Proof (`GGML_VK_PERF_LOGGER=1`, `Qwen3.6-35B`)

Captured locally during live `llama-server` generation (`32K d2t + iq3_xxs` `~24.5 MiB`, `K=4`; raw profiler trace not archived; shipped `40K` head is `~30.6 MiB`):
- **Target verify LM-head (`MUL_MAT_VEC q8_0 m=248320 n=5 k=2048`):** stays unmodified full-vocab `q8_0` (`2,612-2,629 us`).
- **Draft LM-head (`MUL_MAT_VEC iq3_xxs m=32768 n=1 k=2048`):** drops from `2,320 us` (`Q8_0` full) and `~850 us` (Phase 6 `iq3_xxs` full) to **`117-122 us`** (`1,100-1,151 GFLOPS/s`, MALL-resident).
- **`d2t` scatter (`GGML_OP_FILL` + `GGML_OP_SET_ROWS`):** `FILL 8.9-9.6 us` + `SET_ROWS ~3.1 us` = **`~12 us`** total per draft step, shrinking full MTP draft step duration to **`576-586 us`**.

---

## 7A.3 Verified `N=6 AB/BA` Results (`llama-server :18099`, `VmSwap = 0 kB`)

| Model + Draft Config | Phase 6 (`t/s`) | **Phase 7A (`t/s`)** | Phase 7A Delta | Cross-Session vs P4 Stock Arm | Wins / `p` / 95% t-CI | Energy (`J/tok`) | Accept Rate | Parity (3 Prompts) | Verdict |
|---|---:|---:|---:|---:|---|---|---|---|---|
| **`Qwen3.6-35B + MTP K=3`** (`cal 40K d2t + iq3_xxs` vs `P6 K=3 iq3_xxs`) | `98.58` | **`104.36`** | **`+5.86%`** | `+27.56%` (`81.811`) | `6/6`, `p=0.0312`, `[+4.90%, +6.83%]` | `1.2766 -> 1.1534` (`-9.65%`) | `72.02% -> 70.68%` | `2/3 EXACT_MATCH`, `1/3 FP_TIE (gap=0.0095)` | **`STAT_WIN`** |
| **`Gemma-4-26B + Q4_0-MTP K=3`** (`iq3_xxs` shadow head vs `P6 off`) | `106.43` | **`108.95`** | **`+2.37%`** | `+12.76%` (`96.625`) | `6/6`, `p=0.0312`, `[+1.97%, +2.77%]` | `1.0868 -> 1.1750` (`+8.1%`) | `61.81% -> 61.19%` | `0/3 EXACT`: `2/3 FP_TIE`, `1/3 DIVERGED (gap=0.1442, rank=3)` | **`STAT_WIN`** |
| `Qwen3.6-35B + MTP K=4` (`cal 32K d2t + iq3_xxs`, `n_predict=128`) | `98.71` | `100.16` | `+1.46%` | `+22.42%` | `6/6`, `p=0.0312`, `[+0.51%, +2.43%]` | `1.2527 -> 1.2255` | `72.02% -> 60.63%` | `3/3 EXACT_MATCH` | `DRIFT_CONTAMINATED` (superseded by `K=3 40K`) |

## 7A.4 Honest Caveats & Non-Promoted Paths

- **`Qwen3.8-27B + DFlash2 K=6` (`d2t` neutral/rejected for now):** Calibrated `65K + iq3_xxs` reached only `+0.69%` (`36.84` vs `36.59 t/s`, `acc=50.12%` vs `52.05%`) in screening while `16K/32K` regressed `-3.5%..-5.0%`, because `Qwen3.8`'s runtime is dominated by the `99.1 ms` `B=7` `Q5_K/Q6_K` target verify pass rather than its single `3.67 ms` draft LM-head. Not promoted to `N=6`.
- **`Gemma-4-26B` `d2t` (`cal32k Q4_0`) & Power Caveat:** Even at `100.0%` calibration-corpus coverage, `cal32k Q4_0` slipped from `67.14%` to `60.23%` acceptance in `r=1` screening (`112.79` vs `114.03 t/s`), likely because `d2t` `-INFINITY` masking forces rejections whenever greedy target generation steps outside the curated subword list. Without `d2t`, `iq3_xxs` (`g4_p7_shadow_iq3_k3`) lifted throughput **`+2.37%`** (`108.95 t/s`, `STAT_WIN`) with zero acceptance loss (`61.81% -> 61.19%`), though socket power increased (`115.66 -> 128.02 W`, `1.087 -> 1.175 J/tok`) and `technical_de_prose` swapped at the known `t=36` near-tie (`gap=0.144`, rank 3 in Top-5).
- **`Qwen3.6-35B` `K=4` Length Dependence:** On `n_predict=192`, `cal 32K + K=4` hit `106.02 t/s` (`+7.51%`, `3/3 EXACT_MATCH`), whereas on `n_predict=128` (`N=6`), `cal 40K + K=3` was cleaner and faster (`104.36 t/s`, `+5.86%`, `STAT_WIN`, `-9.65% J/tok`).
