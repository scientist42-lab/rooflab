# Phase 6 Report: A2 Draft-Only Shadow LM Head (`output_draft`) & `DFlash2` Anchor Skip

- **Hardware / Driver:** AMD Ryzen AI Max+ 395 (`gfx1151`, 20 WGP / 40 CU, `2 MiB GL2`, `32 MiB MALL`, 128 GiB LPDDR5X-8000 `256 GB/s` theor.), Mesa RADV `26.2.2`, Linux `7.1.13-2-MANJARO`
- **Kept Patch (Local Commit `c7665f8` on `feat/strix-halo-bench`):** [`0005-spec-add-draft-only-shadow-LM-head-and-skip-DFlash2-.patch`](patches/0005-spec-add-draft-only-shadow-LM-head-and-skip-DFlash2-.patch) (`+233/-65` lines across `src/llama-model.h`, `src/llama-model.cpp`, `src/models/qwen35.cpp`, `src/models/qwen35moe.cpp`, `src/models/dflash.cpp`, `src/models/dflash2.cpp`)
- **Raw Verification Artifacts:** [`screen_a2.json`](screen_a2.json), [`screen_a2_round2.json`](screen_a2_round2.json), [`a2_draft_lm_head_ab.json`](a2_draft_lm_head_ab.json)

---

## 6.1 Root Cause & Design (`0%` Target Quality Impact)

1. **A2a (`LLAMA_DRAFT_LM_HEAD_TYPE` Shadow LM Head):** Target verification MUST keep unmodified full-precision `model.output` (`Q8_0` on `Qwen3.6-35B`, `Q6_K` on `Qwen3.8-27B`) so rejection sampling stays mathematically lossless. However, MTP (`src/models/qwen35.cpp`, `qwen35moe.cpp`) and DFlash (`src/models/dflash.cpp`) reused that same heavy `model.output` solely to propose draft guesses. `llama_model_base::load_tensors_draft_output()` builds an optional low-bit `output_draft.weight` in VRAM/UMA at load time (16 CPU threads via `ggml_quantize_chunk`), wired exclusively into MTP and `DFlash` draft graphs while leaving target verification on unmodified `model.output`.
2. **A2b (`DFlash2` Skip Unused Anchor Position `0`):** In `src/models/dflash2.cpp`, block position `0` is the already-known anchor token (`packed` row `0` is zeros; `score_run` uses only `anchor_id` from `inp_tokens`). `graph_dflash2` now slices `cur_cand = cur[:, 1..tokens_per_block-1, :]`, reducing DFlash2 LM-head, `top_k`, `get_rows`, and `dflash_selector_hidden` width from `n=7` to `n=6` (`K=6`) and clears `res->t_logits = nullptr` since DFlash2 reads only `dflash2_lattice` (`t_h_nextn`).

---

## 6.2 Screening (`Qwen3.6-35B + MTP` & `Qwen3.8-27B + DFlash2`)

### `Qwen3.6-35B + MTP` (`screen_a2.py` / `screen_a2_round2.py`)

| Quant (`LLAMA_DRAFT_LM_HEAD_TYPE`) | `K` | Screen (`t/s`) | Accept Rate (`acc/gen`) | Parity | Notes |
|---|---:|---:|---:|---|---|
| `off` (`Q8_0`, Phase 5) | `2` | `88.33` | `83.80%` (`238/284`) | `3/3` | Warm Phase 5 baseline |
| `q4_0` / `q4_k` | `2` | `89.79` / `92.53` | `82.87%` / `83.51%` | `3/3` | Moderate gain |
| `iq4_xs` | `2` / `3` / `4` | `94.82` / `96.02` / `91.67` | `84.45%` / `72.91%` / `63.70%` | `3/3` | Highest `K=2` accept rate |
| `iq3_s` | `2` / `3` / `4` | `96.22` / `94.03` / `98.02` | `81.03%` / `70.49%` / `65.39%` | `3/3` | Fast `K=2`, beaten at `K=3` by `iq3_xxs` |
| `iq3_xxs` | `2` | `95.74` | `82.58%` (`237/287`) | `3/3` | Same-`K` A2 winner (`N=6` promoted) |
| **`iq3_xxs`** | **`3`** | **`99.06 - 100.00`** | **`72.02%` (`260/361`)** | **`3/3`** | **Overall `K*` winner (`N=6` promoted)** |

### `Qwen3.8-27B + DFlash2` (`K=6` & `K=7` Screen)

| Config (`head_type`, `draft`, `K`) | Screen (`t/s`) | Accept Rate (`acc/gen`) | Parity | Decision |
|---|---:|---:|---|---|
| `p5_k6_off` (`Q4_K_M`, `K=6`, Phase 5) | `34.84 - 35.01` | `49.74%` (`283/569`) | `3/3` | Baseline |
| `p6_k6_off_a2b` (`A2b` only, `K=6`) | `35.26` (`+0.71%`) | `49.74%` (`283/569`) | `3/3` | Bit-exact acceptance preserved |
| **`p6_k6_iq3_xxs` (`A2b + iq3_xxs`, `K=6`)** | **`35.61 - 35.68`** | **`49.56%` (`283/571`)** | **`3/3`** | **`N=6` promoted (unmodified draft GGUF)** |
| `p6_q4_0_iq3_xxs` (`Q4_0` draft GGUF, `K=6`) | `35.95` | `49.82%` (`283/568`) | `1/3` | Optional extra body quant |
| `p6_q3km_*` (`Q3_K_M` draft GGUF, `K=6`) | `33.40 - 33.46` | `44.43% - 45.86%` | `1..2/3` | **REJECTED** |
| `p6_k7_q4_0` / `q3_k` (`K=7`) | `33.80` / `33.38` | `41.32%` / `41.26%` | `2/3` | **REJECTED** |

---

## 6.3 Profiler Verification (`GGML_VK_PERF_LOGGER=1`)

- **`Qwen3.6-35B + MTP` (`K=3`, `LLAMA_DRAFT_LM_HEAD_TYPE=iq3_xxs`):**
  - Target verify LM-Head (`m=248320, k=2048`): stays unmodified **`q8_0`** (`n=4`: `2,535 us`).
  - Draft LM-Head (`m=248320, n=1, k=2048`): drops from `2,320 us` (`q8_0`) to **`850 - 855 us`** (`iq3_xxs`, **`-63.3%`**); full draft pass drops `2,760 -> 1,282..1,317 us`.
- **`Qwen3.8-27B + DFlash2` (`K=6`, `A2b + iq3_xxs`):**
  - Target verify LM-Head (`m=248320, k=5120`): stays unmodified **`q6_K`** (`n=7`: `5,633 us`).
  - Draft LM-Head (`m=248320, k=5120`): shrinks from `n=7 q6_K` (`5,670 us`) to `n=6 iq3_xxs` (**`3,666 - 3,687 us`**, **`-35%`**); DFlash2 pass drops `12.24 -> 9.90..9.92 ms`.

---

## 6.4 Final Verified `N=6 AB/BA` Results (`with_probs=False` Symmetric, `VmSwap = 0 kB`)

| Model + Config | Phase 5 (`t/s`) | **Phase 6 (`t/s`)** | Phase 6 Delta | Cumul. vs Phase 3 Stock | Wins / `p` / 95% t-CI | Energy (`J/tok`) | Accept Rate | Parity (3 Prompts) | Verdict |
|---|---:|---:|---:|---:|---|---|---|---|---|
| **`Qwen3.6-35B + MTP K=2`** (`iq3_xxs` vs `off`) | `88.128` | **`97.112`** | **`+10.19%`** | `+18.70%` (`81.811`) | `6/6`, `p=0.0312`, `[+8.92%, +11.49%]` | `1.3539 -> 1.3095` | `83.80% -> 82.58%` | **`3/3 EXACT_MATCH`** | **`STAT_WIN`** |
| **`Qwen3.6-35B + MTP K=3`** (`iq3_xxs` vs `K=2 off`) | `89.445` | **`99.726`** | **`+11.49%`** | **`+21.90%`** (`81.811`) | `6/6`, `p=0.0312`, `[+9.99%, +13.00%]` | `1.2860 -> 1.2741` | `83.80% -> 72.02%` | **`3/3 EXACT_MATCH`** | **`STAT_WIN`** |
| **`Qwen3.8-27B + DFlash2 K=6`** (`A2b + iq3_xxs` vs `off`) | `35.061` | **`35.517`** | **`+1.30%`** | **`+15.39%`** (`30.779`) | `5/6`, `p=0.0625`, `[+0.35%, +2.26%]` | `4.0441 -> 4.0243` | `49.74% -> 49.56%` | **`3/3 EXACT_MATCH`** | **`STAT_WIN`** |
