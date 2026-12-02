#!/usr/bin/env bash
# Unified Chandra-OCR-2 Maximum-Stack Launcher
# Supports RTX 3090 (sm_86, 24 GiB), RTX 4090, A100, H100, and llama.cpp GGUF.
#
# Profiles:
#   mmflash-bf16   : 100% lossless BF16 + Scientist42/chandra-ocr-2-mmflash-dpace-v3 (B=16)
#   mmflash-w8a16  : W8A16 Marlin + Scientist42/chandra-ocr-2-mmflash-dpace-v3 (peak 24 GiB speed)
#   mtp-v2-radix   : Scientist42/chandra-ocr-2-mtp-dpace-v2 (0 B extra VRAM) + Radix/Prefix cache
#   mtp-v2-w8a16   : W8A16 Marlin + MTP v2 + Radix/Prefix cache (max N=4..8 batch throughput)
set -euo pipefail

PROFILE="mmflash-bf16"
ENGINE="sglang"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
MODEL_DIR=""
DRAFT_DIR=""
MMPROJ_PATH=""
QUANT_METHOD="${QUANT_METHOD:-}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: serve_chandra2_maxstack.sh [OPTIONS]

Unified launcher for all 4 verified stackable Chandra-OCR-2 serving profiles.

Options:
  --profile NAME       mmflash-bf16 | mmflash-w8a16 | mtp-v2-radix | mtp-v2-w8a16
                       (default: mmflash-bf16)
  --engine NAME        sglang | vllm | llamacpp (default: sglang)
  --port PORT          Server HTTP port (default: 8000)
  --host ADDR          Bind host address (default: 127.0.0.1)
  --model-dir PATH     Target model HF repo ID, local snapshot dir, or .gguf path
  --draft-dir PATH     Optional drafter HF repo ID, local dir, or .gguf override
  --mmproj PATH        Optional GGUF vision projector (.gguf) for --engine llamacpp
  --quant-method NAME  Quantization backend for *-w8a16 profiles
                       (default: compressed-tensors; e.g. gptq_marlin, awq_marlin, fp8)
  --max-model-len N    Max context length (default: 32768)
  --dry-run            Print exact launch command without starting the server
  -h, --help           Show this help message and exit

Profiles:
  mmflash-bf16   100% lossless BF16 + Scientist42/chandra-ocr-2-mmflash-dpace (B=16)
  mmflash-w8a16  W8A16 Marlin + Scientist42/chandra-ocr-2-mmflash-dpace (low-batch peak)
  mtp-v2-radix   Scientist42/chandra-ocr-2-mtp-dpace-v2 (0 B VRAM) + Radix/PrefixCache
  mtp-v2-w8a16   W8A16 Marlin + MTP v2 + Radix/PrefixCache (max C=4..8 batch throughput)

Examples:
  ./serve_chandra2_maxstack.sh --profile mmflash-bf16 --engine sglang --port 8000 --dry-run
  ./serve_chandra2_maxstack.sh --profile mtp-v2-radix --engine vllm --port 8000 --dry-run
  ./serve_chandra2_maxstack.sh --profile mtp-v2-radix --engine llamacpp --port 8080 --dry-run
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --profile)
      [ "$#" -ge 2 ] || { echo "ERROR: --profile requires a value" >&2; exit 2; }
      PROFILE="$2"; shift 2 ;;
    --engine)
      [ "$#" -ge 2 ] || { echo "ERROR: --engine requires a value" >&2; exit 2; }
      ENGINE="$2"; shift 2 ;;
    --port)
      [ "$#" -ge 2 ] || { echo "ERROR: --port requires a value" >&2; exit 2; }
      PORT="$2"; shift 2 ;;
    --host)
      [ "$#" -ge 2 ] || { echo "ERROR: --host requires a value" >&2; exit 2; }
      HOST="$2"; shift 2 ;;
    --model-dir)
      [ "$#" -ge 2 ] || { echo "ERROR: --model-dir requires a value" >&2; exit 2; }
      MODEL_DIR="$2"; shift 2 ;;
    --draft-dir)
      [ "$#" -ge 2 ] || { echo "ERROR: --draft-dir requires a value" >&2; exit 2; }
      DRAFT_DIR="$2"; shift 2 ;;
    --mmproj)
      [ "$#" -ge 2 ] || { echo "ERROR: --mmproj requires a value" >&2; exit 2; }
      MMPROJ_PATH="$2"; shift 2 ;;
    --quant-method)
      [ "$#" -ge 2 ] || { echo "ERROR: --quant-method requires a value" >&2; exit 2; }
      QUANT_METHOD="$2"; shift 2 ;;
    --max-model-len)
      [ "$#" -ge 2 ] || { echo "ERROR: --max-model-len requires a value" >&2; exit 2; }
      MAX_MODEL_LEN="$2"; shift 2 ;;
    --dry-run)
      DRY_RUN=1; shift ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      usage >&2
      exit 2 ;;
  esac
done

case "${PROFILE}" in
  mmflash-bf16|mmflash-w8a16|mtp-v2-radix|mtp-v2-w8a16) ;;
  *)
    echo "ERROR: Invalid --profile '${PROFILE}'. Expected mmflash-bf16|mmflash-w8a16|mtp-v2-radix|mtp-v2-w8a16" >&2
    exit 2 ;;
esac

case "${ENGINE}" in
  sglang|vllm|llamacpp) ;;
  *)
    echo "ERROR: Invalid --engine '${ENGINE}'. Expected sglang|vllm|llamacpp" >&2
    exit 2 ;;
esac

if ! [[ "${PORT}" =~ ^[0-9]+$ ]] || [ "${PORT}" -lt 1 ] || [ "${PORT}" -gt 65535 ]; then
  echo "ERROR: Invalid --port '${PORT}'" >&2
  exit 2
fi

if ! [[ "${MAX_MODEL_LEN}" =~ ^[0-9]+$ ]] || [ "${MAX_MODEL_LEN}" -lt 512 ]; then
  echo "ERROR: Invalid --max-model-len '${MAX_MODEL_LEN}'" >&2
  exit 2
fi

if [ "${ENGINE}" = "llamacpp" ] && { [ "${PROFILE}" = "mmflash-bf16" ] || [ "${PROFILE}" = "mmflash-w8a16" ]; }; then
  echo "ERROR: Profile '${PROFILE}' uses DFlash block diffusion (requires --engine sglang or vllm; use mtp-v2-radix/mtp-v2-w8a16 for llamacpp)" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
IS_W8A16=0
IS_MMFLASH=0
if [ "${PROFILE}" = "mmflash-w8a16" ] || [ "${PROFILE}" = "mtp-v2-w8a16" ]; then
  IS_W8A16=1
fi
if [ "${PROFILE}" = "mmflash-bf16" ] || [ "${PROFILE}" = "mmflash-w8a16" ]; then
  IS_MMFLASH=1
fi

if [ -z "${MODEL_DIR}" ]; then
  if [ "${ENGINE}" = "llamacpp" ]; then
    if [ "${IS_W8A16}" -eq 1 ]; then
      MODEL_DIR="${SCRIPT_DIR}/chandra2_gguf/chandra-ocr-2-Q4_K_M.gguf"
    else
      MODEL_DIR="${SCRIPT_DIR}/chandra2_gguf/chandra-ocr-2-Q8_0.gguf"
    fi
  elif [ "${IS_MMFLASH}" -eq 1 ]; then
    MODEL_DIR="datalab-to/chandra-ocr-2"
  else
    MODEL_DIR="${SCRIPT_DIR}/chandra-ocr-2-mtp-v2-repacked"
  fi
fi

if [ "${DRY_RUN}" -eq 0 ] && [ "${ENGINE}" != "llamacpp" ] && [ "${IS_MMFLASH}" -eq 0 ] && [ ! -d "${MODEL_DIR}" ]; then
  echo "ERROR: Repacked MTP v2 model directory not found: ${MODEL_DIR}" >&2
  echo "Create it once from Scientist42/chandra-ocr-2-mtp-dpace-v2 (0 B extra VRAM):" >&2
  echo "  hf download Scientist42/chandra-ocr-2-mtp-dpace-v2 --local-dir ./chandra2-mtp-v2" >&2
  echo "  python3 ./chandra2-mtp-v2/repack_chandra2_mtp_v2.py --base-model datalab-to/chandra-ocr-2 --mtp-safetensors ./chandra2-mtp-v2/model-mtp-dpace-v2.safetensors --out-dir \"${MODEL_DIR}\"" >&2
  exit 2
fi

if [ -z "${DRAFT_DIR}" ]; then
  if [ "${ENGINE}" = "llamacpp" ]; then
    DRAFT_DIR="${SCRIPT_DIR}/chandra2_gguf/mtp-chandra-ocr-2-v2-Q8_0.gguf"
  elif [ "${IS_MMFLASH}" -eq 1 ]; then
    DRAFT_DIR="Scientist42/chandra-ocr-2-mmflash-dpace-v3"
  else
    DRAFT_DIR="${MODEL_DIR}"
  fi
fi

if [ -z "${MMPROJ_PATH}" ]; then
  MMPROJ_PATH="${SCRIPT_DIR}/chandra2_gguf/mmproj-chandra-ocr-2-f16.gguf"
fi

if [ "${IS_W8A16}" -eq 1 ] && [ -z "${QUANT_METHOD}" ]; then
  QUANT_METHOD="compressed-tensors"
fi

ENV_PREFIX=()
CMD=()

if [ "${ENGINE}" = "sglang" ]; then
  ENV_PREFIX=("SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1")
  CMD=(
    python3 -m sglang.launch_server
    --model-path "${MODEL_DIR}"
    --host "${HOST}"
    --port "${PORT}"
    --dtype bfloat16
    --context-length "${MAX_MODEL_LEN}"
    --attention-backend flashinfer
    --mm-attention-backend sdpa
    --trust-remote-code
  )
  if [ "${IS_W8A16}" -eq 1 ]; then
    CMD+=(--quantization "${QUANT_METHOD}")
  fi
  if [ "${IS_MMFLASH}" -eq 1 ]; then
    CMD+=(
      --speculative-algorithm DFLASH
      --speculative-draft-model-path "${DRAFT_DIR}"
      --speculative-dflash-block-size 16
      --disable-radix-cache
    )
  else
    # RadixAttention prefix caching stays enabled for high-batch N>=4 throughput
    CMD+=(
      --mem-fraction-static 0.85
      --speculative-algorithm EAGLE
      --speculative-num-steps 4
      --speculative-eagle-topk 1
      --speculative-num-draft-tokens 5
    )
  fi
elif [ "${ENGINE}" = "vllm" ]; then
  CMD=(
    vllm serve "${MODEL_DIR}"
    --host "${HOST}"
    --port "${PORT}"
    --dtype bfloat16
    --max-model-len "${MAX_MODEL_LEN}"
    --gpu-memory-utilization 0.90
    --attention-backend FLASH_ATTN
  )
  if [ "${IS_W8A16}" -eq 1 ]; then
    CMD+=(--quantization "${QUANT_METHOD}")
  fi
  if [ "${IS_MMFLASH}" -eq 1 ]; then
    SPEC_JSON="$(python3 -c 'import json, sys; print(json.dumps({"method": "dflash", "model": sys.argv[1], "num_speculative_tokens": 15}))' "${DRAFT_DIR}")"
    CMD+=(--speculative-config "${SPEC_JSON}")
  else
    CMD+=(
      --enable-prefix-caching
      --speculative-config '{"method":"mtp","num_speculative_tokens":4}'
    )
  fi
else
  LLAMA_SERVER_BIN="${LLAMA_SERVER_BIN:-llama-server}"
  CMD=(
    "${LLAMA_SERVER_BIN}"
    -m "${MODEL_DIR}"
    --mmproj "${MMPROJ_PATH}"
    -md "${DRAFT_DIR}"
    --spec-type draft-mtp
    --spec-draft-n-max 4
    -ngl 99
    -ngld 99
    -fa on
    -ctk q8_0
    -ctv q8_0
    -c "${MAX_MODEL_LEN}"
    --host "${HOST}"
    --port "${PORT}"
  )
fi

if [ "${DRY_RUN}" -eq 1 ]; then
  echo "# Profile: ${PROFILE} | Engine: ${ENGINE} | Endpoint: http://${HOST}:${PORT}/v1"
  if [ "${#ENV_PREFIX[@]}" -gt 0 ]; then
    printf "%s " "${ENV_PREFIX[@]}"
  fi
  printf "%q " "${CMD[@]}"
  printf "\n"
  exit 0
fi

if [ "${#ENV_PREFIX[@]}" -gt 0 ]; then
  exec env "${ENV_PREFIX[@]}" "${CMD[@]}"
fi
exec "${CMD[@]}"
