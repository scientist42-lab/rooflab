#!/usr/bin/env bash
# Multi-architecture NVIDIA CUDA build script for patched llama.cpp (sm_80/86/89/90/120+).
# Auto-detects CUDA_ARCH from nvidia-smi or accepts an explicit architecture via CLI/env.
set -euo pipefail

LLAMA_DIR=""
CLI_ARCH=""
BUILD_DIR="${BUILD_DIR:-}"
TARGETS_STR="${TARGETS:-llama-server llama-cli llama-bench}"
JOBS="${JOBS:-}"
PTXAS_V=0
GENERATOR="${CMAKE_GENERATOR:-Ninja}"
EXTRA_USER_CMAKE=()

usage() {
  cat <<'EOF'
Usage:
  bash scripts/build_cuda.sh <llama.cpp-dir> [CUDA_ARCH] [options] [-- <extra cmake args>]

Examples:
  bash scripts/build_cuda.sh ./llama.cpp
  bash scripts/build_cuda.sh ./llama.cpp 86
  CUDA_ARCH=89 bash scripts/build_cuda.sh ./llama.cpp
  bash scripts/build_cuda.sh ./llama.cpp --arch 120 --targets "llama-server llama-bench"

Options:
  --arch <arch>         Target CUDA arch (e.g. 80, 86, 89, 90, 120, 8.6, sm_86, or "86;89").
  --build-dir <dir>     Override CMake build directory (default: <llama.cpp-dir>/build-sm<arch>).
  --targets "<list>"    Space-separated CMake targets (default: "llama-server llama-cli llama-bench").
  --with-tests          Also build test-backend-ops, test-spec-k-controller, test-spec-v2-tree.
  --ptxas-v             Enable --ptxas-options=-v for register/spill auditing.
  -j, --jobs <N>        Parallel build jobs (default: nproc).
  -h, --help            Show this help message.
EOF
}

normalize_arch() {
  local raw="$1"
  local cleaned=""
  local part=""
  local out=()
  IFS=';,' read -r -a parts <<< "${raw}"
  for part in "${parts[@]}"; do
    part="${part//[[:space:]]/}"
    part="${part#sm_}"
    part="${part#compute_}"
    part="${part//./}"
    if [[ -n "${part}" ]]; then
      out+=("${part}")
    fi
  done
  cleaned="$(IFS=';'; echo "${out[*]}")"
  echo "${cleaned}"
}

detect_cuda_arch() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi not found; pass CUDA_ARCH explicitly (e.g. CUDA_ARCH=86)." >&2
    exit 1
  fi

  local query_out=""
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" && "${CUDA_VISIBLE_DEVICES}" != "-1" ]]; then
    if query_out="$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES}" --query-gpu=compute_cap --format=csv,noheader 2>/dev/null)"; then
      :
    else
      query_out="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader)"
    fi
  else
    query_out="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader)"
  fi

  local caps=()
  local line=""
  local norm=""
  while IFS= read -r line; do
    norm="$(normalize_arch "${line}")"
    if [[ "${norm}" =~ ^[0-9]+$ ]]; then
      caps+=("${norm}")
    fi
  done <<< "${query_out}"

  if [[ ${#caps[@]} -eq 0 ]]; then
    echo "ERROR: Could not detect GPU compute capability via nvidia-smi; set CUDA_ARCH explicitly." >&2
    exit 1
  fi

  # Pick highest detected compute capability so multi-GPU hosts with a display GPU
  # default cleanly to the primary compute GPU.
  local best="${caps[0]}"
  local c=""
  local unique_count=0
  local seen=" "
  for c in "${caps[@]}"; do
    if [[ "${seen}" != *" ${c} "* ]]; then
      seen="${seen}${c} "
      unique_count=$((unique_count + 1))
    fi
    if (( c > best )); then
      best="${c}"
    fi
  done

  if (( unique_count > 1 )); then
    echo "[rooflab] Detected multiple GPU compute capabilities (${seen# }); auto-selecting sm_${best}." >&2
    echo "[rooflab] Override with CUDA_ARCH=\"86;89\" or --arch <arch> if needed." >&2
  fi
  echo "${best}"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --arch)
      CLI_ARCH="${2:-}"
      shift 2
      ;;
    --build-dir)
      BUILD_DIR="${2:-}"
      shift 2
      ;;
    --targets)
      TARGETS_STR="${2:-}"
      shift 2
      ;;
    --with-tests)
      TARGETS_STR="${TARGETS_STR} test-backend-ops test-spec-k-controller test-spec-v2-tree"
      shift
      ;;
    --ptxas-v)
      PTXAS_V=1
      shift
      ;;
    -j|--jobs)
      JOBS="${2:-}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      EXTRA_USER_CMAKE+=("$@")
      break
      ;;
    -*)
      echo "ERROR: Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      if [[ -z "${LLAMA_DIR}" ]]; then
        LLAMA_DIR="$1"
      elif [[ -z "${CLI_ARCH}" ]]; then
        CLI_ARCH="$1"
      else
        echo "ERROR: Unexpected extra argument: $1" >&2
        usage >&2
        exit 2
      fi
      shift
      ;;
  esac
done

LLAMA_DIR="${LLAMA_DIR:-./llama.cpp}"
if [[ ! -d "${LLAMA_DIR}" ]]; then
  echo "ERROR: llama.cpp directory does not exist: ${LLAMA_DIR}" >&2
  exit 1
fi

if [[ -n "${CLI_ARCH}" ]]; then
  CUDA_ARCH="$(normalize_arch "${CLI_ARCH}")"
elif [[ -n "${CUDA_ARCH:-}" ]]; then
  CUDA_ARCH="$(normalize_arch "${CUDA_ARCH}")"
else
  CUDA_ARCH="$(detect_cuda_arch)"
fi

if [[ -z "${CUDA_ARCH}" ]]; then
  echo "ERROR: Empty CUDA_ARCH after normalization." >&2
  exit 1
fi

ARCH_TAG="${CUDA_ARCH//;/-}"
if [[ -z "${BUILD_DIR}" ]]; then
  BUILD_DIR="${LLAMA_DIR}/build-sm${ARCH_TAG}"
fi

if [[ -z "${JOBS}" ]]; then
  if command -v nproc >/dev/null 2>&1; then
    JOBS="$(nproc)"
  else
    JOBS=4
  fi
fi

if [[ "${GENERATOR}" == "Ninja" ]] && ! command -v ninja >/dev/null 2>&1; then
  echo "ERROR: Ninja not found in PATH. Install ninja-build or set CMAKE_GENERATOR=\"Unix Makefiles\"." >&2
  exit 1
fi

EXTRA_CMAKE=()
if command -v sccache >/dev/null 2>&1; then
  EXTRA_CMAKE+=(
    -DCMAKE_C_COMPILER_LAUNCHER=sccache
    -DCMAKE_CXX_COMPILER_LAUNCHER=sccache
    -DCMAKE_CUDA_COMPILER_LAUNCHER=sccache
  )
elif command -v ccache >/dev/null 2>&1; then
  EXTRA_CMAKE+=(
    -DCMAKE_C_COMPILER_LAUNCHER=ccache
    -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
    -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache
  )
fi

if command -v mold >/dev/null 2>&1; then
  EXTRA_CMAKE+=(
    -DCMAKE_EXE_LINKER_FLAGS="-fuse-ld=mold"
    -DCMAKE_SHARED_LINKER_FLAGS="-fuse-ld=mold"
  )
fi

if [[ "${PTXAS_V}" -eq 1 ]]; then
  EXTRA_CMAKE+=(-DCMAKE_CUDA_FLAGS="--ptxas-options=-v")
fi

# Split whitespace-separated target list safely
read -r -a TARGET_ARR <<< "${TARGETS_STR}"

echo "[rooflab] Configuring llama.cpp CUDA build:"
echo "  Source dir : ${LLAMA_DIR}"
echo "  Build dir  : ${BUILD_DIR}"
echo "  CUDA arch  : ${CUDA_ARCH}"
echo "  Generator  : ${GENERATOR}"
echo "  Targets    : ${TARGET_ARR[*]}"

cmake -S "${LLAMA_DIR}" -B "${BUILD_DIR}" -G "${GENERATOR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_BUILD_TOOLS=ON \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
  -DGGML_CUDA_FA_ALL_QUANTS=ON \
  -DGGML_CUDA_GRAPHS=ON \
  -DGGML_NATIVE=ON \
  "${EXTRA_CMAKE[@]}" \
  "${EXTRA_USER_CMAKE[@]}"

cmake --build "${BUILD_DIR}" --target "${TARGET_ARR[@]}" -j"${JOBS}"
echo "[rooflab] CUDA build ready in ${BUILD_DIR}/bin"
