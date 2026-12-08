# Phase 7B Report: Lookup-Augmented Block Drafting (LABD) on Strix Halo Vulkan RADV

- **Hardware / Driver:** AMD Ryzen AI Max+ 395 (`gfx1151`, 20 WGP / 40 CU, `2 MiB GL2`, `32 MiB MALL`, 128 GiB LPDDR5X-8000 `256 GB/s` theor.), Mesa RADV `26.2.2`, Linux `7.1.13-2-MANJARO`
- **Kept Patch (Local Commit `151c833` on `feat/strix-halo-bench`):** [`0007-spec-add-labd-lookup-fusion.patch`](patches/0007-spec-add-labd-lookup-fusion.patch) (`+961/-22` lines across `common/speculative.h`, `common/speculative.cpp`, `tools/server/server-context.cpp`, kill-switch `ORION_DISABLE_W6_LABD=1`)
- **Verification Artifacts:** [`screen_phase7b_labd_hg.json`](screen_phase7b_labd_hg.json), [`phase7b_labd_ab.json`](phase7b_labd_ab.json), [`run_phase7b_verify.py`](run_phase7b_verify.py)

---

## 7B.1 Mechanism & Strix Halo Ablation Discoveries

1. **Zero-Cost Suffix Automaton (`O(1)` amortized / incremental tail index):**
   - `orion_labd_sync_sam` + `orion_labd_suffix_lookup` maintains a per-slot bounded Suffix Automaton (`65,536` tokens max window) over the prompt + generated suffix.
   - `orion_labd_fuse_proposal` overrides low-entropy copied heads when verbatim match length clears `nmin`/`nstrong` and expands verified draft blocks from `K=3` up to **`K_LONG=15`** (`long_block_used`) on non-RS models (`Gemma-4-26B`), while `orion_labd_try_chain` bypasses the neural draft model completely (`chain_minmatch=20`) when two consecutive saturated rounds confirm an active verbatim span (`+7.30%` on `Qwen3.6-35B` and `+3.22%` on `Qwen3.8-27B`, even though recurrent `RS` KV constraints keep their verify cap at `K=3` / `K=6`).
2. **Strix Halo Cold-Guard Tuning (Why Default CUDA Thresholds Were Retuned):**
   - Initial CUDA-era thresholds (`nmin=6, nstrong=8, nmin_tail=4, long_min=6, chain_minmatch=10`) false-triggered on short Cold prompts, regressing Cold throughput `-2.27%` (`Gemma-4-26B`) and `-2.62%` (`Qwen3.6-35B`).
   - Isolating `nmin=32` / `nmin_tail=32` proved zero structural overhead (`-0.04%` Gemma-4, `+0.14%` Qwen3.6, `3/3 EXACT_MATCH`).
   - Adding a `!prev_missed && st.last_drafted_k > 0` hysteresis guard to `orion_labd_try_chain` entry plus raising default span thresholds (`nmin=16, nmax=32, nstrong=16, nmin_tail=12, long_min=16, chain_minmatch=20, k_long=15`) produced no statistically significant Cold change across all three models (`-0.20%` / `+0.23%` / `-0.05%`, all `3/3 EXACT_MATCH`).
3. **Why `bundle_f_02` (Server Host-Gap Overlap) Was Reverted:**
   - Ablation isolated `bundle_f_02` alone (`ORION_DISABLE_W6_LABD=1`) as `-0.35%` (`Gemma-4`), `-0.42%` (`Qwen3.6`), and `+0.66%` (`Qwen3.8`) on single-stream Vulkan RADV, so `bundle_f_02` was cleanly reverted rather than shipped.
4. **Why `Qwen3.6-35B` Keeps `ORION_LABD_ALLOW_RS_CKPT=0`:**
   - Enabling full `RS` DeltaNet checkpoints (`ORION_LABD_ALLOW_RS_CKPT=1`) scored `+7.56%` on `Qwen3.6-35B` Edit (`133.57 t/s`) vs `+8.28%` / `+7.77%` with `rs_cap` kept in place, so keeping `allow_rs_ckpt=false` is both faster and simpler.
5. **`Q8_1 MMVQ -> FP16 CoopMat` Vulkan Heuristic Explanation (`de_spec_edit` Cross-Check):**
   - Under default Vulkan heuristics, small verify batches (`B <= 8`, Phase 7A) use `Q8_1`-quantized activations (`ggml_vk_should_use_mmvq`) whereas `K_LONG=15` (`B=16`, Phase 7B) switches to unquantized `FP16` CoopMat GEMM. On `Gemma-4-26B` `de_spec_edit` at `t_diff=136`, that activation-quantization transition appeared as `gap=0.7335`.
   - Running **both** Phase 7A and Phase 7B with `GGML_VK_DISABLE_MMVQ=1` (`FP16` activations on both arms) verified **`1/3 EXACT_MATCH`** and **`2/3 FP_REDUCTION_TIE_BREAK`** (`json_config_edit` `gap=0.1269`, `de_spec_edit` `gap=0.1453 <= 0.146`, rank 2), and `Qwen3.8-27B` Edit likewise hit `3/3 EXACT_MATCH` under `GGML_VK_DISABLE_MMVQ=1` (`+6.44%`), confirming no LABD or rollback bug despite the default-config diff (`1/3 EXACT, 1/3 FP_TIE gap=0.1631, 1/3 DIVERGED gap=0.7335 at t=136`). Also tested `K_LONG=7` vs `K_LONG=15` on `Gemma-4-26B` Edit (`+41.40%` vs `+48.34%` screen), confirming `K_LONG=15` is strictly faster.

---

## 7B.2 Verified `N=6 AB/BA` Results (`llama-server :18099`, `VmSwap = 0 kB`)

### Standard Cold Suite (`n_predict=128`, No-Significant-Change Gate)

| Model + Draft Config | P4 Stock Arm (`t/s`) | P6 (`t/s`) | P7A Baseline (`t/s`) | **P7B LABD (`t/s`)** | P7B vs P7A Delta | Wins / `p` / 95% t-CI | Energy (`J/tok`) | Accept Rate | Parity (3 Prompts) | Verdict |
|---|---:|---:|---:|---:|---:|---|---|---|---|---|
| **`Gemma-4-26B + Q4_0-MTP K=3`** (`iq3_xxs`) | `96.63` | `106.43` | `110.61` | **`110.39`** | `-0.20%` | `1/6`, `p=0.2812`, `[-0.77%, +0.38%]` | `1.0879 -> 1.1020` | `61.19% -> 60.71%` | **`3/3 EXACT_MATCH`** | `NEUTRAL_OR_UNDERPOWERED` (Clean Cold Pass) |
| **`Qwen3.6-35B + MTP K=3`** (`cal 40K d2t + iq3_xxs`) | `81.81` | `98.58` | `103.24` | **`103.47`** | `+0.23%` | `4/6`, `p=0.5312`, `[-0.55%, +1.01%]` | `1.1282 -> 1.1260` | `70.68% -> 70.68%` | **`3/3 EXACT_MATCH`** | `NEUTRAL_OR_UNDERPOWERED` (Clean Cold Pass) |
| **`Qwen3.8-27B + DFlash2 K=6`** (`iq3_xxs`) | `30.78` | `35.52` | `36.08` | **`36.06`** | `-0.05%` | `2/6`, `p=0.4688`, `[-0.28%, +0.17%]` | `3.8738 -> 3.8886` | `49.56% -> 49.56%` | **`3/3 EXACT_MATCH`** | `NEUTRAL_OR_UNDERPOWERED` (Clean Cold Pass) |

### Code-Edit / Refactor Suite (`n_predict=192`, `N=6 AB/BA`, `VmSwap = 0 kB`)

| Model + Draft Config | P7A (`t/s`) | **P7B LABD (`t/s`)** | P7B vs P7A Delta | Wins / `p` / 95% t-CI | Energy (`J/tok`) | Accept Rate | Parity (3 Prompts) | Verdict |
|---|---:|---:|---:|---|---|---|---|---|
| **`Gemma-4-26B + Q4_0-MTP K=3`** (`iq3_xxs`) | `140.29` | **`196.16`** | **`+39.83%`** | `6/6`, `p=0.0312`, `[+39.27%, +40.39%]` | `0.8629 -> 0.6340` (`-26.5%`) | `97.26% -> 90.39%` (`K->15`) | Def: `1/3 EXACT, 1/3 FP_TIE (0.1631), 1/3 DIVERGED (0.7335)`; `nommvq`: `1/3 EXACT, 2/3 FP_TIE (<=0.146)` | **`STAT_WIN`** |
| **`Qwen3.6-35B + MTP K=3`** (`cal 40K d2t + iq3_xxs`) | `123.52` | **`132.54`** | **`+7.30%`** | `6/6`, `p=0.0312`, `[+6.67%, +7.93%]` | `0.9695 -> 0.9065` (`-6.5%`) | `95.71% -> 97.04%` | **`3/3 EXACT_MATCH`** | **`STAT_WIN`** |
| **`Qwen3.8-27B + DFlash2 K=6`** (`iq3_xxs`) | `54.25` | **`55.99`** | **`+3.22%`** | `6/6`, `p=0.0312`, `[+3.04%, +3.39%]` | `2.6094 -> 2.5215` (`-3.4%`) | `84.55% -> 84.16%` | **`3/3 EXACT_MATCH`** | **`STAT_WIN`** |
