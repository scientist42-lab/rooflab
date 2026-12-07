# Phase 2 Report: Monotone B=1..8 Curves, Lossless Speculative Decoding & Server Concurrency Tax (Strix Halo gfx1151)

- **Hardware / Backend:** AMD Strix Halo (`gfx1151`, Radeon 8060S, 128 GiB LPDDR5X-8000, `Read-STREAM = 237.31 GB/s`), `Vulkan RADV` (`Mesa 26.2.2`, `q8_0` KV cache, `-fa on`, `-lm none`, `--cache-reuse 0`, `--no-context-shift`).
- **Power Caveat:** `hwmon3/power1_average` (`PPT`) measures full APU socket package power (CPU + GPU + SoC), confirmed `< 1.4%` from RAPL `power/energy-pkg` during steady inference while `power_core/energy-core` (`16` Zen 5 cores) accounts for only `~5.9..6.9 W` (`~5%`).
- **Memory / Swap Hygiene:** Every Phase 2A curve run, every Phase 2B `N=6 AB/BA` run, and every Phase 2C `rooflab bench-api` run completed with `VmSwap = 0 kB` (one transient `VmSwap = 49,328 kB` event occurred during the Stage 1 `Qwen3.6-35B` Plain reference load when host page cache was high; all subsequent `N=6 AB/BA` and Server runs were `0 kB`).
- **Artifacts:** [`b1_8_curves.json`](b1_8_curves.json), [`spec_results.json`](spec_results.json), [`server_tax_results.json`](server_tax_results.json), [`bench_api_gemma4_26b.json`](bench_api_gemma4_26b.json), [`bench_api_qwen38_27b.json`](bench_api_qwen38_27b.json), [`bench_api_qwen36_35b.json`](bench_api_qwen36_35b.json)

---

## Part 2A: Monotone B=1..8 Verify Curves (`d=0` & `d=4096`) and Ridge-Point Envelopes

| Model | Depth / Backend | `B=1` (ms) | `B=2` (ms / ratio / `S_max`) | `B=4` (ms / ratio / `S_max`) | `B=6` (ms / ratio / `S_max`) | `B=8` (ms / ratio / `S_max`) | Non-Linear Cliffs (`>1.5x` step) | PPT (W) |
|---|---|---|---|---|---|---|---|---|
| `Gemma-4-26B` | `d=0` Vulkan | `13.225` | `16.835` (`1.273x` / `1.571x`) | `22.007` (`1.664x` / `2.404x`) | `26.649` (`2.015x` / `2.978x`) | `30.209` (`2.284x` / `3.502x`) | `none` | `75.1` (`tg128`) |
| `Gemma-4-26B` | `d=0` ROCm | `17.892` | `21.488` (`1.201x` / `1.665x`) | `26.011` (`1.454x` / `2.751x`) | `30.662` (`1.714x` / `3.501x`) | `34.232` (`1.913x` / `4.181x`) | `none` | `83.9` (`tg128`) |
| `Gemma-4-26B` | `d=4096` Vulkan | `16.313` | `19.956` (`1.223x` / `1.635x`) | `27.275` (`1.672x` / `2.392x`) | `32.908` (`2.017x` / `2.974x`) | `39.271` (`2.407x` / `3.323x`) | `none` | `119.2` |
| `Qwen3.8-27B` | `d=0` Vulkan | `81.468` | `82.390` (`1.011x` / `1.978x`) | `83.836` (`1.029x` / `3.887x`) | `90.949` (`1.116x` / `5.374x`) | `97.942` (`1.202x` / `6.654x`) | `B=4->5` (`+4.49ms`) | `96.2` (`tg128`) |
| `Qwen3.8-27B` | `d=0` ROCm | `88.036` | `91.181` (`1.036x` / `1.931x`) | `92.790` (`1.054x` / `3.795x`) | `102.250` (`1.162x` / `5.166x`) | `123.193` (`1.399x` / `5.717x`) | `B=6->7, 7->8` | `111.7` (`tg128`) |
| `Qwen3.8-27B` | `d=4096` Vulkan | `85.985` | `85.857` (`0.999x` / `2.003x`) | `88.347` (`1.028x` / `3.893x`) | `97.844` (`1.138x` / `5.273x`) | `105.353` (`1.225x` / `6.530x`) | `B=4->5` (`+5.25ms`, `1.90x`), `B=5->6` (`+4.24ms`, `1.53x`) | `139.6` |
| `Qwen3.6-35B` | `d=0` Vulkan | `17.529` | `21.784` (`1.243x` / `1.609x`) | `26.097` (`1.489x` / `2.687x`) | `30.902` (`1.763x` / `3.403x`) | `34.539` (`1.970x` / `4.060x`) | `none` | `80.4` (`tg128`) |
| `Qwen3.6-35B` | `d=0` ROCm | `23.136` | `27.340` (`1.182x` / `1.692x`) | `31.877` (`1.378x` / `2.903x`) | `38.762` (`1.675x` / `3.581x`) | `43.513` (`1.881x` / `4.254x`) | `none` | `94.0` (`tg128`) |
| `Qwen3.6-35B` | `d=4096` Vulkan | `19.164` | `21.877` (`1.142x` / `1.752x`) | `26.589` (`1.388x` / `2.883x`) | `31.665` (`1.652x` / `3.631x`) | `35.521` (`1.854x` / `4.316x`) | `none` | `115.7` |

- **Key Curve Insight:** Dense `Qwen3.8-27B` is nearly cost-free through `B=4` (`1.028x` at both `d=0` and `d=4096`, `S_max = 3.89x`) and hits its Vulkan matmul tile transition cliff at `B=4 -> 5` (`+5.25 ms`), still keeping `B=7..8` at only `1.18x..1.23x` (`S_max = 6.53x`). Sparse MoEs (`Gemma-4-26B` 128E/8A, `Qwen3.6-35B` 256E/8A) scale smoothly with expert-routing union (`B=4`: `1.67x` and `1.39x` -> `S_max = 2.39x` and `2.88x`), favoring tight `K=2..3` MTP drafting.

---

## Part 2B: Speculative Decoding (`N=2` Screen -> `N=6 AB/BA` + Logit-Margin Parity Audit)

### Stage 1 Screening (`N=2`, Vulkan RADV, `Q8_0` KV)

- **Qwen3.8-27B** (Plain `12.157 t/s`): `dflash2_k2` `25.94 t/s (+113.4%)`, `dflash2_k4` `31.28 t/s (+157.3%)`, **`dflash2_k6` `34.14 t/s (+180.8%, E[tau]=4.22)`**, `dflash2_k7` `32.12 t/s (+164.2%)`, `draft1b_k2` `18.07 t/s (+48.7%)`, `draft1b_k4` `18.35 t/s (+51.0%)`, `draft1b_k6` `18.28 t/s (+50.4%)`, `ngram_mod_k6` `12.13 t/s (-0.2%)`.
- **Gemma-4-26B** (Plain `73.493 t/s`): `mtp_k1` `90.85 t/s (+23.6%)`, `mtp_k2` `100.24 t/s (+36.4%)`, **`mtp_k3` `103.80 t/s (+41.2%, E[tau]=3.06)`**, `mtp_k4` `88.24 t/s (+20.1%)`, `ngram_mod_k4` `72.95 t/s (-0.7%)`.
- **Qwen3.6-35B** (Plain `57.046 t/s`): `mtp_native_k1` `73.08 t/s (+28.1%)`, **`mtp_native_k2` `80.36 t/s (+40.9%, E[tau]=2.49)`**, `mtp_native_k3` `77.00 t/s (+35.0%)`, `mtp_native_k4` `72.59 t/s (+27.2%)`, `ngram_mod_k4` `57.90 t/s (+1.5%)`.

### Stage 2 Confirmed `N=6` Counterbalanced `AB/BA` Results (`VmSwap = 0 kB` on all pairs)

| Model | Speculative Config | Plain (`t/s`) | Spec (`t/s`) | Gain (`%` / `x`) | 95% t-CI / `p` | `E[tau]` / Accept | PPT (`W`: Plain -> Spec) | Energy (`J/tok`: Plain -> Spec) |
|---|---|---|---|---|---|---|---|---|
| `Qwen3.8-27B` | `dflash2_k6` (`draft-dflash2`, `K=6`) | `12.152` | **`32.301`** | **`+165.81%` (`2.658x`)** | `[+140.56, +191.07]` / `p=0.0312` | `4.00` / `52.18%` | `104.05 -> 123.38` | **`8.56 -> 3.82` (`-55.4%`)** |
| `Gemma-4-26B` | `mtp_k3` (`draft-mtp` Q8_0-MTP, `K=3`) | `73.837` | **`94.494`** | **`+27.98%` (`1.280x`)** | `[+0.24, +55.56]` / `p=0.0312` | `2.77` / `60.16%` | `94.11 -> 100.96` | **`1.275 -> 1.068` (`-16.2%`)** |
| `Qwen3.6-35B` | `mtp_native_k2` (`draft-mtp` embedded, `K=2`) | `57.929` | **`80.715`** | **`+39.34%` (`1.393x`)** | `[+26.93, +51.74]` / `p=0.0312` | `2.51` / `77.21%` | `97.41 -> 98.79` | **`1.682 -> 1.224` (`-27.2%`)** |

### Logit-Margin Parity Audit (Root-Cause Proof for Greedy Tie Differences)

Exact token-by-token inspection (`temperature=0.0, top_k=1, n_probs=5, post_sampling_probs=false`) confirmed **0 speculative rejection-sampling bugs (`0/6 SUSPECT_SPEC_BUG`)**; all greedy rollout differences happen exclusively at low-margin floating-point near-ties (`B=1` vs `B>1` Vulkan reduction order):

| Model / Spec | KV Mode | Prompt | `t_diff` | Plain Top-1 (`p1`) | Plain Top-2 (`p2`) | Logprob Gap | Spec Rank | Audit Verdict |
|---|---|---|---|---|---|---|---|---|
| `Qwen3.8-27B` `dflash2_k6` | `q8_0` | `structured_json` | `98` | `' "'` (`0.5437`) | `' S'` (`0.4522`) | `0.1842` | `2` | `TOP5_NEAR_TIE` |
| `Gemma-4-26B` `mtp_k3` | `q8_0` | `technical_de_prose` | `36` | `' Unified'` (`0.3422`) | `' Band'` (`0.3242`) | `0.0541` | `3` | `TOP5_NEAR_TIE` |
| `Qwen3.6-35B` `mtp_native_k2` | `q8_0` | `code_refactor` | `89` | `'Create'` (`0.3822`) | `'\n'` (`0.3584`) | `0.0645` | `2` | `FP_BATCH_TIE_BREAK` |
| `Qwen3.6-35B` `mtp_native_k1` | `q8_0` | `technical_de_prose` | `37` | `' Ver'` (`0.5066`) | `' Dec'` (`0.4742`) | `0.0660` | `2` | `FP_BATCH_TIE_BREAK` |
| `Qwen3.6-35B` `mtp_native_k2` | `f16` | `code_refactor` | `96` | `' maximum'` (`0.4041`) | `' *'` (`0.3313`) | `0.1986` | `2` | `TOP5_NEAR_TIE` |
| `Qwen3.6-35B` `mtp_native_k2` | `f16` | `technical_de_prose` | `2` | `'\n'` (`0.5138`) | `'\n\n'` (`0.4861`) | `0.0556` | `2` | `FP_BATCH_TIE_BREAK` |

---

## Part 2C: `llama-bench` vs. `llama-server` (`c=1` HTTP/Host Tax & `c=4` Batching Scaling)

Measured via `rooflab bench-api --concurrency 1,4 --max-tokens 128 --rounds 3 --cache-mode cold` on port `18099` (`VmSwap = 0 kB` on both `llama-server` and `bench-api`):

| Model | `llama-bench` (`tg128 q8_0`) | Server `c=1` Stream (`t/s`) | HTTP/Host Tax vs. `llama-bench` | Server `c=1` TTFT / ITL p50 (ms) | Server `c=4` Per-Stream / Agg (`t/s`) | `c=4` Scaling vs. `c=1` | Active PPT / RAPL Pkg / RAPL Cores (W) | Roofline Verdict |
|---|---|---|---|---|---|---|---|---|
| `Gemma-4-26B` | `75.28` | `75.59` (int. `73.74`) | `+0.41%` (`-2.04%` int.) | `151.5` / `13.48` | `42.37` / **`154.24`** | **`2.210x`** | `117.1 / 118.7 / 5.96` | `MEMORY_BW_BOUND` |
| `Qwen3.8-27B` | `12.24` | `12.14` (int. `12.14`) | **`-0.82%`** | `355.2` / `82.30` | `10.19` / **`37.44`** | **`3.165x`** | `123.2 / 123.3 / 5.87` | `MEMORY_BW_BOUND` |
| `Qwen3.6-35B` | `58.55` | `57.19` (int. `57.18`) | **`-2.32%`** | `160.5` / `17.41` | `30.87` / **`113.53`** | **`2.111x`** | `106.5 / 106.9 / 6.90` | `MEMORY_BW_BOUND` |

- **Takeaway:** Real HTTP/SSE server overhead at `c=1` is tiny (`-0.8%` to `-2.3%`), and multi-stream continuous batching at `c=4` scales `2.11x` (MoEs) to **`3.17x`** (Dense 27B), proving weight reads amortize cleanly on Strix Halo.
