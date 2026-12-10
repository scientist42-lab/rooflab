# Qwen4-35B-A3B `v0.7.0` Release Gate & PLE Precision Audit

This document tracks the `rooflab v0.7.0` readiness gate for **`Qwen/Qwen4-35B-A3B`** (`qwen4exp`: 30 GDN + 10 QSA + 4-stream hyper-connections + 256E/8A MoE + `per_layer_token_embd.weight` PLE + inline 1L-MTP `blk.40.*`) on standard `.gguf` files, including our code-level and hardware-physics audit of `IQ4_NL` vs `Q8_0` vs `BF16` engram/PLE tables (`--ple`).

---

## 1. Code-Level Proof: `Q8_0` & `BF16` PLE Tables Work Natively at `0` Extra VRAM

Inspecting the `v0.7.0` `llama.cpp` inference stack (`src/models/qwen4exp.cpp`, `src/llama-model.cpp`, `ggml/src/ggml-cuda/ggml-cuda.cu`, `common/arg.cpp`) confirms full zero-patch support for Unsloth's standalone `engram/*.gguf_file` shards (`IQ4_NL`, `Q5_1`, `Q8_0`, `BF16`):

1. **CLI Shard Override (`common/arg.cpp`):** `--ple <path>` (alias for `--shard`) mounts any standalone engram table shard directly alongside `00001-of-00002.gguf` without modifying or renaming split headers.
2. **Inline Host Gather (`src/models/qwen4exp.cpp`, `build_inp_ple()`):** Accepts every `ggml_type` with `ggml_get_type_traits(type)->to_float != nullptr` (`IQ4_NL`, `Q5_1`, `Q8_0`, `BF16`, `F32`) and keeps the table in host RAM (`0 B` extra GPU VRAM).
3. **CUDA `GPU WHILE` Layer-0 Overlap (`ggml/src/ggml-cuda/ggml-cuda.cu`):** The async host worker thread hashes the n-gram window, issues `madvise(..., MADV_WILLNEED)` per accessed row (`ple_row_bytes`), dequantizes `n_heads` rows (`2,048` floats = fixed `8 KB` F32 payload) into pinned host memory via `to_float`, and issues `cudaMemcpyAsync(..., 8 KB, H2D)` behind Layer 0 compute (`~96.5 us`).
   - **GPU transfer & compute delta across `IQ4_NL` / `Q8_0` / `BF16`:** **`0 B` extra VRAM, `0 B` extra H2D (`8 KB/tok` fixed), `0` GPU kernel changes.**
   - **CPU dequant cost:** `BF16 -> F32` (`uint16 << 16`) is strictly simpler than `IQ4_NL` nonlinear 4-bit LUT dequantization.

### Host RAM Residency Physics (Why `32 GB` vs `64 GB+` Hosts Differ)

| Engram Table (`unsloth/Qwen4-35B-A3B-GGUF/engram/`) | Row Bytes (`ne0=128`) | Table Size | Rel. RMSE vs BF16 | Unsloth Mean KLD (`UD-Q4_K_XL`) | Host Page-Cache Physics |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `IQ4_NL` (default bundled shard 2) | `72 B` | `11.52 GB` | `0.0758` | `0.0375` | Fits warm in `>= 24 GB` RAM (`0` `majflt`) |
| **`Q8_0`** (`--ple engram-Q8_0.gguf_file`) | `136 B` | `21.76 GB` | `0.0053` | **`0.0352`** *(matches BF16)* | **Sweet spot for `32 GB` RAM hosts**: matches BF16 KLD without exceeding OS page cache |
| **`BF16`** (`--ple engram-BF16.gguf_file`) | `256 B` | `40.96 GB` | `0.0000` | **`0.0352`** *(exact checkpoint)* | **Best on `>= 64 GB` RAM / `128 GB` Strix Halo UMA** (`0` `majflt`); on `<= 32 GB` RAM cold n-gram lookups exceed RAM and trigger NVMe `majflt` |

*Recommendation encoded in `rooflab` recipes (`configs/models/qwen4-35b-a3b.ini`):* use `IQ4_NL` on `<= 24 GB` RAM, **`Q8_0` on `32 GB` RAM**, and **`BF16` on `>= 64 GB` RAM / `128 GB` Strix Halo UMA**.

---

## 2. Historical vs. Target `v0.7.0` RTX 3090 Baseline (`UD-IQ4_XS`, `VmSwap = 0 kB`)

| Regime | Measured Reference | Provenance |
| :--- | ---: | :--- |
| Stock `llama.cpp` `b12631` Plain `B=1` (350 W) | `128.25 t/s` (`19.3 GiB` VRAM, `2,506.9 mJ/tok`) | Verified Day-1 audit (`v0.6.2` README) |
| Stock `llama.cpp` `b12631` Inline MTP `K=3` *(default trap)* | `127.84 t/s` (`-0.3%` vs Plain) | Verified Day-1 audit |
| Stock `llama.cpp` `b12631` Inline MTP `K=1` (`rooflab` CLI fix) | `147.07 t/s` (`+14.7%`, `-11.6% J/tok`) | Verified Day-1 audit |
| `rooflab` `v0.7.0` Candidate Stack *(pending gate)* | Pending same-harness `N=6 AB/BA` gate | Pre-release candidate; requires unified same-harness Stock-vs-Final `N=6 AB/BA` gate (`p_perm <= 0.03125`, `VmSwap = 0 kB`) before public `v0.7.0` tag |

*(For reference, `ninfer-all` reports `173.7 t/s` Plain on RTX 3090 using smaller `GSQ-RCO IQ3_S` in a proprietary `.ninfer` format; `rooflab v0.7.0` stays on standard upstream `UD-IQ4_XS` GGUF.)*

---

## 3. Pre-Release `v0.7.0` Verification Checklist

Run the automated same-harness gate script (`scripts/bench_qwen4_v070_gate.py`) once the host NVIDIA kernel driver matches userspace:

1. **Direct Same-Harness Stock (`b12631`) vs `v0.7.0` `N=6 AB/BA` Gate (`p_perm <= 0.03125`, `VmSwap = 0 kB`):**
   ```bash
   python3 scripts/bench_qwen4_v070_gate.py \
     --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
     --stock-bin /path/to/stock-b12631/llama-bench \
     --cand-bin /path/to/v070/llama-bench \
     --gpu-index 1 --pairs 6 \
     --out data/qwen4_v070_same_harness_gate.json
   ```
2. **Live PLE Throughput/Hygiene Gate (`IQ4_NL` vs `Q8_0` vs `BF16` via `llama-server --ple`):**
   ```bash
   python3 scripts/bench_qwen4_v070_gate.py \
     --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
     --cand-bin /path/to/v070/llama-bench \
     --server-bin /path/to/v070/llama-server \
     --ple-arms IQ4_NL=default,Q8_0=/path/to/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
     --gpu-index 1 --pairs 6 \
     --out data/qwen4_v070_ple_precision_gate.json
   ```
3. **5-Arch `sm_80/86/89/90/120` `ptxas` `0`-Spill + `test-backend-ops` + Logit KLD Parity Audit** (prefer high-vCPU Runpod/Colab offload).
4. **Publish `v0.7.0` Tarball + Trigger GHCR Docker Image (`docker-cuda.yml`) + Update [docs/models/qwen4-35b-a3b.md](models/qwen4-35b-a3b.md).**
