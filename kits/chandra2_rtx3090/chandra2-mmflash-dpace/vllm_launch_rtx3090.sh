#!/usr/bin/env bash
# RTX 3090 (sm_86, 24 GiB) vLLM DFlash Serving Launch for Chandra-OCR-2 + MMFlash
set -euo pipefail
DRAFT_DIR="${1:-$(dirname "$0")}"
vllm serve datalab-to/chandra-ocr-2 \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --attention-backend FLASH_ATTN \
  --speculative-config "{\"method\": \"dflash\", \"model\": \"${DRAFT_DIR}\", \"num_speculative_tokens\": 15}"
