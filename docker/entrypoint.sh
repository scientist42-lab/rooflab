#!/usr/bin/env bash
set -euo pipefail

BIN_DIR="/opt/rooflab/bin"
SERVER_BIN="${ROOFLAB_LLAMA_BIN:-${BIN_DIR}/llama-server}"
CONFIGS_DIR="${ROOFLAB_CONFIGS_DIR:-/etc/rooflab/configs}"

print_help() {
  cat <<'EOF'
rooflab-llamacpp CUDA container (0-spill sm_80..sm_120 + standard GGUFs)

Quickstart (1 command, auto-detects GPU arch, Lazy-PLE, 1L-MTP, KV quant):
  docker run --rm --gpus all -p 8080:8080 -v "$PWD/models:/models" \
    ghcr.io/scientist42-lab/rooflab-llamacpp:cuda /models/model.gguf

Modes:
  /models/model.gguf [rooflab run opts]   Auto-plan and launch llama-server on 0.0.0.0:8080
  serve /models/model.gguf [opts]         Explicit alias for auto-plan + launch
  serve --recipe <name> /models/m.gguf    Launch using a built-in hardware/model recipe
  --models-preset <file> [llama args]     Pass flags directly to llama-server
  llama-server | llama-bench | llama-cli  Run the bundled 0-spill binary directly
  rooflab <subcommand>                    Run rooflab CLI (doctor, fit, cmd, run, live, stats)

Built-in recipes directory inside container: /etc/rooflab/configs
EOF
}

auto_sm86_guard() {
  if [[ -n "${ORION_DISABLE_R2_SM86:-}" ]]; then
    return 0
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    local cc=""
    cc="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '[:space:]' || true)"
    if [[ "${cc}" == "8.6" ]]; then
      export ORION_DISABLE_R2_SM86=1
    fi
  fi
}

if [[ $# -eq 0 || "$1" == "-h" || "$1" == "--help" || "$1" == "help" ]]; then
  print_help
  exit 0
fi

cmd="$1"

case "${cmd}" in
  serve)
    shift
    exec rooflab run --bin "${SERVER_BIN}" --host 0.0.0.0 --port "${PORT:-8080}" --exec "$@"
    ;;
  llama-server)
    shift
    auto_sm86_guard
    exec "${BIN_DIR}/llama-server" "$@"
    ;;
  llama-bench)
    shift
    auto_sm86_guard
    exec "${BIN_DIR}/llama-bench" "$@"
    ;;
  llama-cli)
    shift
    auto_sm86_guard
    exec "${BIN_DIR}/llama-cli" "$@"
    ;;
  rooflab)
    shift
    exec rooflab "$@"
    ;;
  bash|sh|/bin/bash|/bin/sh)
    exec "$@"
    ;;
esac

# Direct GGUF file argument: run turnkey auto-launcher on 0.0.0.0:8080
if [[ "${cmd}" == *.gguf || -f "${cmd}" ]]; then
  exec rooflab run --bin "${SERVER_BIN}" --host 0.0.0.0 --port "${PORT:-8080}" --exec "$@"
fi

# Leading flag (e.g. -m ..., --models-preset ..., --version): forward to llama-server
if [[ "${cmd}" == -* ]]; then
  auto_sm86_guard
  exec "${SERVER_BIN}" "$@"
fi

# Fallback: execute requested command directly
exec "$@"
