#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XRAY_PY="${SCRIPT_DIR}/strix_halo_xray.py"

MODE="all"
MODEL_PATH=""
MODEL_NAME=""
BIN_A=""
BIN_B=""
LABEL_A="Vulkan_RADV"
LABEL_B="ROCm_HIP"
PAIRS="6"
OUT_DIR="./strix_halo_day1_out"
AUDIT_BIN=""
CHART_JSON=""
DRY_RUN="0"

usage() {
  cat <<'EOF'
Usage: run_strix_halo_day1.sh [OPTIONS]

AMD Strix Halo (gfx1151, 128 GiB UMA) 1-Click Day-1 Runner

Modes:
  --doctor                Run read-only Day-1 doctor checklist only
  --bench                 Run paired N=6 AB/BA benchmark + power + c(B=1..8)
  --compare-chart JSON    Generate Okabe-Ito 3-hardware PNG + SVG chart
  --self-test             Run offline pure-CPU self-test (<5s)
  (default with --model)  Run doctor -> bench -> compare-chart end-to-end

Options:
  --model PATH            Path to GGUF model (required for --bench / full run)
  --model-name NAME       Display name (e.g. Qwen3.6-35B)
  --bin-a PATH            Backend A llama-bench binary (default: auto or Vulkan)
  --bin-b PATH            Backend B llama-bench binary (default: auto or ROCm)
  --label-a NAME          Label for Backend A (default: Vulkan_RADV)
  --label-b NAME          Label for Backend B (default: ROCm_HIP)
  --pairs N               Number of AB/BA pairs (default: 6)
  --audit-binary PATH     Optional .so/.hsaco/.s path for AMDGCN register audit
  --out-dir DIR           Output directory (default: ./strix_halo_day1_out)
  --dry-run               Print commands without executing them
  -h, --help              Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --doctor) MODE="doctor"; shift ;;
    --bench) MODE="bench"; shift ;;
    --compare-chart) MODE="compare-chart"; CHART_JSON="${2:?Missing JSON path}"; shift 2 ;;
    --self-test) MODE="self-test"; shift ;;
    --model) MODEL_PATH="${2:?Missing model path}"; shift 2 ;;
    --model-name) MODEL_NAME="${2:?Missing model name}"; shift 2 ;;
    --bin-a) BIN_A="${2:?Missing bin-a path}"; shift 2 ;;
    --bin-b) BIN_B="${2:?Missing bin-b path}"; shift 2 ;;
    --label-a) LABEL_A="${2:?Missing label-a}"; shift 2 ;;
    --label-b) LABEL_B="${2:?Missing label-b}"; shift 2 ;;
    --pairs) PAIRS="${2:?Missing pairs count}"; shift 2 ;;
    --audit-binary) AUDIT_BIN="${2:?Missing audit binary}"; shift 2 ;;
    --out-dir) OUT_DIR="${2:?Missing out-dir}"; shift 2 ;;
    --dry-run) DRY_RUN="1"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

run_cmd() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    printf '[dry-run]'
    printf ' %q' "$@"
    printf '\n'
    return 0
  fi
  "$@"
}

resolve_default_bins() {
  if [[ -z "${BIN_A}" ]]; then
    if [[ -x "./build-strix-vk/bin/llama-bench" ]]; then
      BIN_A="./build-strix-vk/bin/llama-bench"
    elif command -v llama-bench >/dev/null 2>&1; then
      BIN_A="$(command -v llama-bench)"
    else
      BIN_A="llama-bench"
    fi
  fi
  if [[ -z "${BIN_B}" ]]; then
    if [[ -x "./build-strix-rocm/bin/llama-bench" ]]; then
      BIN_B="./build-strix-rocm/bin/llama-bench"
    elif [[ -x "./build-strix-rocm-wmma/bin/llama-bench" ]]; then
      BIN_B="./build-strix-rocm-wmma/bin/llama-bench"
    else
      BIN_B="${BIN_A}"
    fi
  fi
}

if [[ "${MODE}" == "self-test" ]]; then
  run_cmd python3 -B -W error "${XRAY_PY}" --self-test
  exit 0
fi

if [[ "${MODE}" == "doctor" ]]; then
  if [[ "${DRY_RUN}" != "1" ]]; then
    mkdir -p "${OUT_DIR}"
  fi
  run_cmd python3 -B "${XRAY_PY}" --doctor --out-json "${OUT_DIR}/strix_halo_doctor.json"
  exit 0
fi

if [[ "${MODE}" == "compare-chart" ]]; then
  if [[ "${DRY_RUN}" != "1" ]]; then
    mkdir -p "${OUT_DIR}"
  fi
  run_cmd python3 -B "${XRAY_PY}" --compare-chart "${CHART_JSON}" --out-prefix "${OUT_DIR}/strix_halo_comparison"
  exit 0
fi

if [[ -z "${MODEL_PATH}" ]]; then
  echo "Error: --model <path-to-model.gguf> is required for --bench or full Day-1 run." >&2
  usage >&2
  exit 2
fi

resolve_default_bins
if [[ "${DRY_RUN}" != "1" ]]; then
  mkdir -p "${OUT_DIR}"
fi

OUT_JSON="${OUT_DIR}/strix_halo_xray.json"
OUT_MD="${OUT_DIR}/strix_halo_xray.md"

if [[ "${MODE}" == "all" ]]; then
  run_cmd python3 -B "${XRAY_PY}" --doctor --out-json "${OUT_DIR}/strix_halo_doctor.json"
fi

BENCH_ARGS=(
  python3 -B "${XRAY_PY}"
  --bench
  --model "${MODEL_PATH}"
  --bin-a "${BIN_A}"
  --bin-b "${BIN_B}"
  --label-a "${LABEL_A}"
  --label-b "${LABEL_B}"
  --pairs "${PAIRS}"
  --out-json "${OUT_JSON}"
  --out-md "${OUT_MD}"
)
if [[ -n "${MODEL_NAME}" ]]; then
  BENCH_ARGS+=(--model-name "${MODEL_NAME}")
fi
if [[ -n "${AUDIT_BIN}" ]]; then
  BENCH_ARGS+=(--audit-binary "${AUDIT_BIN}")
fi

run_cmd "${BENCH_ARGS[@]}"

if [[ "${MODE}" == "all" ]]; then
  if [[ "${DRY_RUN}" == "1" ]] || python3 -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('matplotlib') else 1)"; then
    run_cmd python3 -B "${XRAY_PY}" --compare-chart "${OUT_JSON}" --out-prefix "${OUT_DIR}/strix_halo_comparison"
  else
    echo "[info] matplotlib not installed; skipping --compare-chart PNG/SVG plot."
  fi
fi
