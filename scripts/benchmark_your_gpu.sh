#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 rooflab contributors
#
# 1-Command Community GPU Atlas Contribution & Diagnostic Bundle
# Runs read-only `rooflab doctor` + `rooflab cuda-bench layer-probe`, sanitizes paths/PII,
# verifies compatibility with `rooflab cuda-bench atlas-ingest`, runs `rooflab discover`
# by default (pass --no-discover or ENABLE_DISCOVER=0 to skip), and runs `privacy_audit.py`.

set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/benchmark_your_gpu.sh [--no-discover] [OUT_DIR]

Options:
  --no-discover          Skip default Inside-Out 5-layer `rooflab discover` step

Environment variables (optional):
  GPU_INDEX=0            CUDA device index passed via CUDA_VISIBLE_DEVICES (default: 0)
  CUDA_ARCH=""           Optional SM override (e.g. sm_80, sm_86, sm_89, sm_90, sm_120)
  TIMEOUT_S=20           Layer-probe execution timeout in seconds (default: 20)
  LOCK_FILE=""           Optional flock file path for exclusive GPU locking
  ENABLE_DISCOVER=1      Run Inside-Out 5-layer discovery by default (0 disables)
  PYTHON_BIN=python3     Python >= 3.10 interpreter (zero numpy required)

Outputs written to OUT_DIR (default: ./gpu_atlas_contribution):
  - doctor_<arch>.json                 Hardware, P2 clock, sub-TDP, ReBAR & PCIe diagnostics
  - layer_probe_<arch>.json            Empirical Layer 0..3 probe report
  - sanitized_atlas_<arch>.json        Sanitized plug-in atlas check (`atlas-ingest`)
  - discover_<arch>.json               Ranked Inside-Out 5-layer opportunity + NO-GO loop report
EOF
}

ENABLE_DISCOVER="${ENABLE_DISCOVER:-1}"
OUT_DIR_ARG=""
for arg in "$@"; do
    case "${arg}" in
        -h|--help)
            usage
            exit 0
            ;;
        --no-discover)
            ENABLE_DISCOVER="0"
            ;;
        *)
            if [[ -z "${OUT_DIR_ARG}" ]]; then
                OUT_DIR_ARG="${arg}"
            fi
            ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_DIR="${OUT_DIR_ARG:-./gpu_atlas_contribution}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
GPU_INDEX="${GPU_INDEX:-0}"
CUDA_ARCH="${CUDA_ARCH:-}"
TIMEOUT_S="${TIMEOUT_S:-20}"
LOCK_FILE="${LOCK_FILE:-}"

mkdir -p "${OUT_DIR}"
ulimit -c 0

ARCH_TAG="${CUDA_ARCH:-auto}"
DOCTOR_JSON="${OUT_DIR}/doctor_${ARCH_TAG}.json"
PROBE_JSON="${OUT_DIR}/layer_probe_${ARCH_TAG}.json"
ATLAS_MERGE_JSON="${OUT_DIR}/sanitized_atlas_${ARCH_TAG}.json"
DISCOVER_JSON="${OUT_DIR}/discover_${ARCH_TAG}.json"
REPO_ATLAS="${REPO_ROOT}/profiles/layer_probe_atlas_v3.json"

run_with_optional_lock() {
    if [[ -n "${LOCK_FILE}" ]] && command -v flock >/dev/null 2>&1; then
        flock "${LOCK_FILE}" timeout "${TIMEOUT_S}s" "$@"
    else
        timeout "${TIMEOUT_S}s" "$@"
    fi
}

echo "[1/5] Running rooflab doctor (read-only zero-root check)..."
PYTHONPATH="${REPO_ROOT}" "${PYTHON_BIN}" -B -m rooflab doctor --out "${DOCTOR_JSON}" || true

echo "[2/5] Running rooflab cuda-bench layer-probe (CUDA_VISIBLE_DEVICES=${GPU_INDEX}, timeout=${TIMEOUT_S}s)..."
PROBE_ARGS=(-B -m rooflab cuda-bench layer-probe --timeout "${TIMEOUT_S}" --out "${PROBE_JSON}")
if [[ -n "${CUDA_ARCH}" ]]; then
    PROBE_ARGS+=(--arch "${CUDA_ARCH}")
fi
CUDA_VISIBLE_DEVICES="${GPU_INDEX}" PYTHONPATH="${REPO_ROOT}" \
    run_with_optional_lock "${PYTHON_BIN}" "${PROBE_ARGS[@]}"

echo "[3/5] Validating & sanitizing report via rooflab cuda-bench atlas-ingest..."
INGEST_ARGS=(-B -m rooflab cuda-bench atlas-ingest --in "${PROBE_JSON}" --out "${ATLAS_MERGE_JSON}")
if [[ -f "${REPO_ATLAS}" ]]; then
    INGEST_ARGS+=(--atlas "${REPO_ATLAS}")
fi
PYTHONPATH="${REPO_ROOT}" "${PYTHON_BIN}" "${INGEST_ARGS[@]}"

echo "[4/5] Running Inside-Out 5-layer rooflab discover..."
if [[ "${ENABLE_DISCOVER}" != "0" ]]; then
    PYTHONPATH="${REPO_ROOT}" "${PYTHON_BIN}" -B -m rooflab discover \
        --atlas "${PROBE_JSON}" \
        --doctor "${DOCTOR_JSON}" \
        --out "${DISCOVER_JSON}"
else
    echo "      Skipped (--no-discover / ENABLE_DISCOVER=0)."
fi

echo "[5/5] Running zero-PII privacy audit on ${OUT_DIR}..."
if [[ -f "${REPO_ROOT}/scripts/privacy_audit.py" ]]; then
    "${PYTHON_BIN}" -B "${REPO_ROOT}/scripts/privacy_audit.py" "${OUT_DIR}"
fi

echo ""
echo "Contribution bundle ready in: ${OUT_DIR}"
echo "  - ${DOCTOR_JSON}"
echo "  - ${PROBE_JSON}"
echo "  - ${ATLAS_MERGE_JSON}"
if [[ "${ENABLE_DISCOVER}" != "0" ]]; then
    echo "  - ${DISCOVER_JSON}"
fi
echo "Submit via .github/ISSUE_TEMPLATE/hardware_profile.yml (review outputs first to confirm zero private paths)."
