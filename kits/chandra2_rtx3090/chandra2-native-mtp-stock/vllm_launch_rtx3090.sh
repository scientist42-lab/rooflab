#!/usr/bin/env bash
# RTX 3090 (sm_86, 24 GiB) vLLM Serving for Stock Chandra-OCR-2 Native Qwen3.5 MTP
# Uses built-in 15-tensor mtp.* head (zero-shot E[tau] 2.53..3.93 across 5 OCR domains)
# plus Automatic Prefix Caching. Set QUANT_ARGS='--quantization compressed-tensors' if using
# a W8A16 Marlin quantized checkpoint (note: sm_86 Ampere uses W8A16 Marlin, not native FP8).
set -euo pipefail
MODEL_PATH="${1:-datalab-to/chandra-ocr-2}"
PORT="${PORT:-8000}"
NUM_SPEC="${NUM_SPEC:-4}"
vllm serve "${MODEL_PATH}" \
  --port "${PORT}" \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --attention-backend FLASH_ATTN \
  --speculative-config '{"method":"mtp","num_speculative_tokens":4}' \
  ${QUANT_ARGS:-}
