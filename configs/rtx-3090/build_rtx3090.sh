#!/usr/bin/env bash
# Ready-to-run NVIDIA RTX 3090 (24 GiB GDDR6X, sm_86) build script for llama.cpp
set -euo pipefail

LLAMA_DIR="${1:-./llama.cpp}"
BUILD_DIR="${LLAMA_DIR}/build-rtx3090"

export NVCC_PREPEND_FLAGS="--threads 0"

EXTRA_CMAKE=()
if command -v sccache >/dev/null 2>&1; then
  EXTRA_CMAKE+=(-DCMAKE_C_COMPILER_LAUNCHER=sccache -DCMAKE_CXX_COMPILER_LAUNCHER=sccache -DCMAKE_CUDA_COMPILER_LAUNCHER=sccache)
elif command -v ccache >/dev/null 2>&1; then
  EXTRA_CMAKE+=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache)
fi

if command -v mold >/dev/null 2>&1; then
  EXTRA_CMAKE+=(-DCMAKE_EXE_LINKER_FLAGS="-fuse-ld=mold" -DCMAKE_SHARED_LINKER_FLAGS="-fuse-ld=mold")
fi

cmake -S "${LLAMA_DIR}" -B "${BUILD_DIR}" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DGGML_CUDA_FA_ALL_QUANTS=ON \
  -DGGML_CUDA_GRAPHS=ON \
  -DGGML_NATIVE=ON \
  "${EXTRA_CMAKE[@]}"

cmake --build "${BUILD_DIR}" --target llama-server llama-cli llama-bench test-backend-ops -j"$(nproc)"
echo "RTX 3090 build ready in ${BUILD_DIR}/bin"
