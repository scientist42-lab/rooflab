# RTX 3090 FE (`sm_86`) Lossless Gemma-4-26B-A4B Optimization Benchmarks

Verified raw measurements, statistical certification (`rooflab stats ab`, `rooflab spec-control`), PTXAS register/spill audits, and exact `768/768` bit-exact parity proofs on NVIDIA GeForce RTX 3090 Founders Edition (`82` SMs, `24,576 MiB` GDDR6X, `300 W`, measured `865.2 GB/s` in `P2`, `rooflab fit` ceiling `251.22 t/s` for plain `B=1`).

All kernel slices (`R3`, `R5`, `R6`, `R7`, `R8`) ship with individual runtime kill-switches (`ORION_DISABLE_R*_SM86=1`) and are exported as PII-free patches under [`../../patches/`](../../patches/).

## Summary Progression (`Gemma-4-26B-A4B`, QAT `Q4_0`, `30` Layers, `128` Experts / `8` Active)

| Stage / Regime | Speed (t/s) | vs Baseline | Roofline / Ceiling | Quality Parity |
|---|---:|---:|---:|---|
| Baseline Plain `B=1` (`llama-bench tg128`) | `176.46` | `+0.00%` | `70.2%` of `251.2` | Reference |
| `+ R3 + R5 + R6` (`tg128`) | `195.87` | `+11.00%` | `78.0%` | `768/768` bit-exact (`0.0000000`) |
| `+ R7` Inline `Q8_1` (`tg128`, `N=6 AB/BA`) | `199.47` | `+13.04%` | `79.4%` | `768/768` bit-exact (`0.0000000`) |
| `llama-server` Plain `B=1` (`N=6 AB/BA`) | `189.58` | `+11.81%` (vs `169.56`) | Engine + HTTP | `768/768` bit-exact (`0.0000000`) |
| `llama-server C=4` Concurrent (`N=6 AB/BA`) | `322.24` | `+4.15%` (vs `309.41`) | Aggregate 4-Slot | Lossless (`-np 4`) |
| **Single-Request Lossless MTP + N-Gram (`K=6`) 4-Domain Mean** | **`320.95`** | **`+89.28%` vs `169.56`** | **`+5.19%` over BASE+MTP** | `6/6` Kernel Parity (`0.0000000`) |
| Single-Request Code (`HumanEval/LRU`) | **`422.59`** | `2.49x` Plain | `94%` acceptance | Lossless MTP Verify |
| Single-Request JSON Agent | **`384.65`** | `2.27x` Plain | `92%` acceptance | Lossless MTP Verify |
| Single-Request Math | **`247.12`** | `+45.7%` Plain | `87%` acceptance | Lossless MTP Verify |
| Single-Request German Prose | **`229.44`** | `+35.3%` Plain | `73%` acceptance | Lossless MTP Verify |

## Reproducible Recipes

### 1. Single-Request Maximum Lossless Speed (`320.95 t/s` Mean, up to `422.59 t/s` Code)
Requires full GPU offload + `241 MiB` MTP drafter (`mtp-gemma-4-26B-A4B-it.gguf`) + F16 KV cache:

```bash
CUDA_VISIBLE_DEVICES=0 ORION_DISABLE_R2_SM86=1 llama-server \
  -m gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf -ngl 999 \
  -md mtp-gemma-4-26B-A4B-it.gguf -ngld 999 \
  --spec-type ngram-suffix,draft-mtp --spec-draft-n-max 6 --spec-draft-p-min 0 \
  -fa on -ctk f16 -ctv f16 -c 4096
```

### 2. Multi-Slot Concurrent Throughput (`322.24 t/s` Aggregate across `4` Slots)

```bash
CUDA_VISIBLE_DEVICES=0 ORION_DISABLE_R2_SM86=1 llama-server \
  -m gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf -ngl 999 \
  -fa on -ctk q8_0 -ctv q8_0 -np 4 -c 8192
```

## Building with the Exported Patches from GitHub

```bash
git clone https://github.com/scientist42-lab/rooflab.git
git clone https://github.com/ggml-org/llama.cpp.git && cd llama.cpp
git apply ../rooflab/patches/01_cuda_kernels.patch
git apply ../rooflab/patches/03_speculative_and_models.patch
cmake -B build-sm86 -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DGGML_CUDA_FA_ALL_QUANTS=ON
cmake --build build-sm86 --target llama-bench llama-server -j
```

See [`gemma-4-26b-a4b.json`](gemma-4-26b-a4b.json) for full raw `AB/BA` trial arrays, `ptxas` register/spill logs, `ORION_CUDA_PROFILE=2` X-Ray traces, cross-model reuse, and Google Colab (`L4` / `A100` / `H100` / `T4`) notes.
