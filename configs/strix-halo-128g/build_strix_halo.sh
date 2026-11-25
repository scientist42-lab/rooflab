#!/usr/bin/env bash
# Ready-to-run AMD Strix Halo (Ryzen AI Max+ 395, 128 GiB LPDDR5X-8000, gfx1151 UMA) build script
# Builds BOTH Vulkan RADV and ROCm HIP (WITHOUT ROCWMMA_FATTN baseline) so you can A/B test cleanly.
# Verified Strix Halo traps:
#   1) ALWAYS pass --no-mmap at runtime (avoids ROCm perf cliffs & slow Vulkan model loads).
#   2) A/B test -DGGML_HIP_ROCWMMA_FATTN=ON against OFF + Vulkan RADV on long-context prefill!
set -euo pipefail

LLAMA_DIR="${1:-./llama.cpp}"
MODE="${2:-both}" # vulkan | rocm | rocm-wmma | both

EXTRA_CMAKE=()
if command -v ccache >/dev/null 2>&1; then
  EXTRA_CMAKE+=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
fi
if command -v mold >/dev/null 2>&1; then
  EXTRA_CMAKE+=(-DCMAKE_EXE_LINKER_FLAGS="-fuse-ld=mold" -DCMAKE_SHARED_LINKER_FLAGS="-fuse-ld=mold")
fi

build_vulkan() {
  cmake -S "${LLAMA_DIR}" -B "${LLAMA_DIR}/build-strix-vk" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_VULKAN=ON \
    -DGGML_NATIVE=ON \
    "${EXTRA_CMAKE[@]}"
  cmake --build "${LLAMA_DIR}/build-strix-vk" --target llama-server llama-cli llama-bench -j"$(nproc)"
}

build_rocm() {
  local wmma_flag="${1:-OFF}"
  local suffix="build-strix-rocm"
  if [[ "${wmma_flag}" == "ON" ]]; then
    suffix="build-strix-rocm-wmma"
  fi
  cmake -S "${LLAMA_DIR}" -B "${LLAMA_DIR}/${suffix}" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_HIP=ON \
    -DAMDGPU_TARGETS=gfx1151 \
    -DGGML_HIP_ROCWMMA_FATTN="${wmma_flag}" \
    -DGGML_NATIVE=ON \
    "${EXTRA_CMAKE[@]}"
  cmake --build "${LLAMA_DIR}/${suffix}" --target llama-server llama-cli llama-bench -j"$(nproc)"
}

case "${MODE}" in
  vulkan)    build_vulkan ;;
  rocm)      build_rocm OFF ;;
  rocm-wmma) build_rocm ON ;;
  both)      build_vulkan; build_rocm OFF ;;
  *)         echo "Usage: $0 [llama_dir] [vulkan|rocm|rocm-wmma|both]" >&2; exit 1 ;;
esac
