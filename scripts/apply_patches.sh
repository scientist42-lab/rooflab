#!/usr/bin/env bash
# Apply, verify, or cleanly reverse the rooflab v0.6.0 llama.cpp patchset
# against upstream ggml-org/llama.cpp commit e300919cc704ddde3a8a8346a8714f57eeeee71b (b12631).
set -euo pipefail

EXPECTED_BASE_SHA="e300919cc704ddde3a8a8346a8714f57eeeee71b"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PATCH_FILE="${REPO_ROOT}/patches/rooflab_v060_cumulative.patch"

MODE="apply"
CHECK_ONLY=0
LLAMA_DIR=""

usage() {
  cat <<'EOF'
Usage:
  bash scripts/apply_patches.sh <llama.cpp-dir>
  bash scripts/apply_patches.sh --check <llama.cpp-dir>
  bash scripts/apply_patches.sh --reverse <llama.cpp-dir>
  bash scripts/apply_patches.sh --check --reverse <llama.cpp-dir>

Options:
  --check           Dry-run verification only (does not modify working tree).
  --reverse, -R     Cleanly reverse the rooflab v0.6.0 patchset back to stock llama.cpp.
  -h, --help        Show this help message.

Expected upstream ggml-org/llama.cpp base commit:
  e300919cc704ddde3a8a8346a8714f57eeeee71b (tag: b12631)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --check)
      CHECK_ONLY=1
      shift
      ;;
    --reverse|-R)
      MODE="reverse"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "ERROR: Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      if [[ -n "${LLAMA_DIR}" ]]; then
        echo "ERROR: Unexpected extra positional argument: $1" >&2
        usage >&2
        exit 2
      fi
      LLAMA_DIR="$1"
      shift
      ;;
  esac
done

if [[ -z "${LLAMA_DIR}" ]]; then
  echo "ERROR: Missing <llama.cpp-dir> argument." >&2
  usage >&2
  exit 2
fi

if [[ ! -d "${LLAMA_DIR}" ]]; then
  echo "ERROR: Directory does not exist: ${LLAMA_DIR}" >&2
  exit 1
fi

if [[ ! -f "${PATCH_FILE}" ]]; then
  echo "ERROR: Cumulative patch not found: ${PATCH_FILE}" >&2
  exit 1
fi

if ! git -C "${LLAMA_DIR}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  echo "ERROR: ${LLAMA_DIR} is not a git repository." >&2
  exit 1
fi

CURRENT_SHA="$(git -C "${LLAMA_DIR}" rev-parse HEAD)"
if [[ "${CURRENT_SHA}" != "${EXPECTED_BASE_SHA}" ]]; then
  echo "WARNING: ${LLAMA_DIR} HEAD is ${CURRENT_SHA}" >&2
  echo "         Expected upstream base: ${EXPECTED_BASE_SHA} (b12631)." >&2
  echo "         To match the tested base, run:" >&2
  echo "           git -C \"${LLAMA_DIR}\" checkout ${EXPECTED_BASE_SHA}" >&2
fi

if [[ "${MODE}" == "reverse" ]]; then
  echo "[rooflab] Checking clean reverse of rooflab_v060_cumulative.patch in ${LLAMA_DIR}..."
  if ! git -C "${LLAMA_DIR}" apply -R --check "${PATCH_FILE}"; then
    echo "ERROR: Patchset does not reverse cleanly in ${LLAMA_DIR}." >&2
    exit 1
  fi
  if [[ "${CHECK_ONLY}" -eq 1 ]]; then
    echo "[rooflab] OK: reverse check passed (dry-run; working tree unchanged)."
    exit 0
  fi
  git -C "${LLAMA_DIR}" apply -R "${PATCH_FILE}"
  echo "[rooflab] OK: reversed rooflab v0.6.0 patchset cleanly. Working tree restored to stock llama.cpp."
  exit 0
fi

# Forward check / apply mode
if git -C "${LLAMA_DIR}" apply -R --check "${PATCH_FILE}" >/dev/null 2>&1; then
  echo "[rooflab] OK: rooflab v0.6.0 patchset is already applied to ${LLAMA_DIR}."
  exit 0
fi

echo "[rooflab] Verifying clean apply (--whitespace=error) of rooflab_v060_cumulative.patch..."
if ! git -C "${LLAMA_DIR}" apply --check --whitespace=error "${PATCH_FILE}"; then
  echo "ERROR: Patchset failed clean-apply check against ${LLAMA_DIR} (HEAD=${CURRENT_SHA})." >&2
  echo "       Make sure ${LLAMA_DIR} is clean and checked out at ${EXPECTED_BASE_SHA}." >&2
  exit 1
fi

if [[ "${CHECK_ONLY}" -eq 1 ]]; then
  echo "[rooflab] OK: clean-apply check passed (dry-run; working tree unchanged)."
  exit 0
fi

git -C "${LLAMA_DIR}" apply --whitespace=error "${PATCH_FILE}"
echo "[rooflab] OK: applied rooflab v0.6.0 patchset cleanly to ${LLAMA_DIR} (base ${EXPECTED_BASE_SHA})."
echo "[rooflab] Next: bash scripts/build_cuda.sh \"${LLAMA_DIR}\""
echo "[rooflab] Undo: bash scripts/apply_patches.sh --reverse \"${LLAMA_DIR}\""
