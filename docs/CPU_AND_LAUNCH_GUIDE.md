# CPU AVX2 / AMD Zen Path & Launch Readiness Guide

This guide documents the verified **CPU-only and hybrid CPU-GPU (`AVX2` + AMD `Zen`)** optimization stack in `patches/02_cpu_avx2_kernels.patch` alongside the pre-launch audit checklist required before releasing benchmarks or builds.

---

## 1. Verified CPU `AVX2` & AMD `Zen` Kernel Path (`patches/02_cpu_avx2_kernels.patch`)

All CPU optimizations live inside `ggml/src/ggml-cpu/` (`8` files, `380,936` B, `25,013/25,013` CPU `test-backend-ops` and `5,861/5,861` CPU `FLASH_ATTN_EXT` PASS in audited builds) with runtime `ORION_DISABLE_*` kill-switches:

### A. Quantized GEMV / GEMM & Weight Packing (`arch/x86/quants.c`)
- **Branchless 8-wide AVX2 `UE4M3 -> FP32`:** Bit-exact across all `256` `u8` values (`Slice I2`).
- **Zero-Unpack Lo/Hi AVX2 `NVFP4` (`ORION_DISABLE_NVFP4_LOHI`, `ORION_DISABLE_NVFP4_4ROW`):** Packs activations into `(lo-nibble, hi-nibble)` layout to remove `unpacklo`/`unpackhi_epi64` shuffles and cut Port-5 micro-ops by `> 2.2x`.
- **Multi-Row `Q4_0` / `Q4_K` / `Q6_K` AVX2 (`ORION_DISABLE_Q1_AVX2`, `ORION_DISABLE_R1_Q40_OPT`, `ORION_DISABLE_M12_DDR4`, `ORION_DISABLE_CAND4_Q4K_Q6K_GEMM`):** Shares activation reads across output rows to lift DDR4/DDR5/LPDDR5X arithmetic intensity.

### B. Fused CPU MoE Super-Op (`ggml-cpu.c`)
- **Single-Pass Gate + Up + GLU (`ORION_DISABLE_S2_GATE_UP_FUSE`, `ORION_DISABLE_V6_CPU_FUSE`):** Quantizes `src1` once, keeps gate and up accumulators hot in L1d stack buffers, applies exact `SWIGLU`/`GEGLU`, and eliminates extra RAM round-trips.
- **Whole-MoE Super-Op (`ORION_DISABLE_M7_EXPERT_FUSE`, `ORION_DISABLE_M7_OMP_BARRIER`, `ORION_DISABLE_CPU_MOE_FUSE`):** Fuses `gate+up+GLU -> in-L1d Q8_0/Q8_K quant -> down -> canonical 0..K-1 reduction`, cutting OpenMP thread barriers (`900 -> 318` barriers per token on hybrid runs) while preserving canonical summation order.

### C. Contiguous & Split-KV CPU FlashAttention (`ops.cpp`)
- **Single-Query Contiguous All-Heads Sweep (`ORION_DISABLE_CPU_FA_Q8`, `ORION_DISABLE_CPU_FA_CONTIG`, `ORION_DISABLE_CPU_FA_Q8_D256`, `ORION_DISABLE_K3_FA`, `ORION_DISABLE_W5_LONGCTX_SPLITKV`):** Reads interleaved KV heads sequentially per token (`1,088 B/tok` on Inkling-2-Mini, `544 B/tok` on Qwen3.6-35B) instead of striding across TLB pages `n_kv_head` times (`4.61x` at `19.2K` on Inkling-2-Mini).

### D. Remaining `ulmBLAS` CPU Audit Gaps (`llama.cpp` Target Roadmap)
Independent inspection of upstream `ggml-cpu` (`docs/OPUS55_VS_HYDROGEN_DELTA.md` / paper Table 6) identified three structural gaps when scaling beyond `B=1` on Intel/AMD `AVX2`:
1. `ggml/src/ggml-cpu/arch/x86/repack.cpp`: `acc_rows[16]` fills all `16/16` AVX2 YMM registers (causing stack spills) and lacks `KC` loop blocking or `_mm_prefetch`.
2. `ggml/src/ggml-cpu/simd-gemm.h`: `GEMM_RM=6, GEMM_RN=2` (`15/16` YMMs) omits `MC x KC x NC` cache tiling.
3. `ggml/src/ggml-cpu/llamafile/sgemm.cpp` (`tinyBLAS`): returns `false` whenever `m % 4 != 0` (`B=1..3, 5..7` verify microbatches), falling back off packed kernels unless zero-padded.

---

## 2. Intel Hybrid DDR4 vs. AMD Zen (`Zen 3+ / Zen 5` UMA) Setup Rules

| Host Architecture | Build Flags & Threading | `mmap` & Memory Hygiene | Verified Constraints |
| :--- | :--- | :--- | :--- |
| **Hybrid Discrete CUDA + Intel AVX2 (`DDR4/DDR5`)** | `-DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON`; apply `02_cpu_avx2` + `03_speculative` + `04_memory_moe`; pin physical cores (`-t 6`) | Keep `mmap` + `--cache-ram 512` + `ulimit -c 0`; enforce `VmSwap = 0 kB` | Never use `--load-mode none` on 32 GiB Linux CUDA hosts (`9.68x` slower cold load, `-18.44%` decode in `Hebel 1` falsification) |
| **AMD Zen UMA (`Strix Halo gfx1151` 128 GiB)** | Apply `02_cpu_avx2` + `03_speculative` + `04_memory_moe`; compile `Vulkan RADV` and `ROCm HIP`; assign physical Zen cores to host/sampling | Set `--no-mmap` (`-lm none`) to eliminate GTT + page-cache double residency; keep `-ngl 99` (`FULL_UMA`) | Linux `ttm.pages_limit` & `page_pool_size` must exceed model footprint (`~112 GiB` on `128 GiB`); partial CPU/GPU split slows both via `uma_pool_alpha` |
| **Pure CPU-Only Server (`EPYC` / `Zen` / `Xeon`)** | `-DGGML_CUDA=OFF -DGGML_AVX2=ON` (enable `AVX-512` if supported); match `-t` to physical L3-sharing cores (`CCX`/NUMA aware) | Keep `ORION_DISABLE_W5_LONGCTX_SPLITKV=0` on `Q8_0` KV | Monitor `VmSwap = 0 kB`; check `rooflab doctor` scaling governor (`performance`) |

---

## 3. Launch Readiness Checklist

Run all checks cleanly before publishing builds, patches, or profiles:

```bash
# 1. Offline regression suite (0 GPU, zero numpy required)
python3 -B -m unittest discover -s tests -q

# 2. Structural integrity, markdown links, JSON finiteness, dash check, patch manifest parity
python3 -B scripts/repo_integrity_check.py .

# 3. Zero-PII, secret, local-path, UUID, and dash audit
python3 -B scripts/privacy_audit.py .

# 4. Tamper-evident experiment ledger chain check
EXPECT_HEAD="$(tr -d ' \t\r\n' < ledger/HEAD)"
python3 -B -m rooflab ledger verify ledger/orion_runs.chained.jsonl --min-entries 92 --expect-head "$EXPECT_HEAD"

# 5. Live hardware & GPU pre-flight diagnostic (P2 clamp, sub-TDP cap, PCIe width, ReBAR, Field 82, swap)
python3 -B -m rooflab doctor

# 6. Inside-Out 5-layer opportunity scanner & post-release NO-GO feedback audit
python3 -B -m rooflab discover --atlas profiles/layer_probe_atlas_v3.json --md

# 7. Community GPU Atlas + default discover bundle (sanitized JSON + privacy gate)
bash scripts/benchmark_your_gpu.sh ./gpu_atlas_contribution
```

Confirm all items before tagging or pushing:
- `[ ]` `rooflab doctor` reports `0` critical `FAIL` items and P0 memory clocks / full TDP on benchmark nodes.
- `[ ]` Every `.patch` file in `patches/` matches its exact byte size and SHA-256 in `patches/MANIFEST.md`.
- `[ ]` `scripts/repo_integrity_check.py .`, `scripts/privacy_audit.py .`, and `unittest discover` all pass with `0` findings.
- `[ ]` Temporary cloud instances terminated (`0` active VMs) and `VmSwap = 0 kB` verified across runs.
