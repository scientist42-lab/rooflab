#!/usr/bin/env bash
# RTX 3090 (sm_86, 24 GiB) SGLang Serving for Stock Chandra-OCR-2 Native Qwen3.5 MTP
# RadixAttention prefix caching is enabled by default; sm_86 uses flashinfer + sdpa.
set -euo pipefail
MODEL_PATH="${1:-datalab-to/chandra-ocr-2}"
PORT="${PORT:-30000}"
SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1 python3 -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --port "${PORT}" \
  --dtype bfloat16 \
  --mem-fraction-static 0.85 \
  --speculative-algorithm EAGLE \
  --speculative-num-steps 4 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 5 \
  --attention-backend flashinfer \
  --mm-attention-backend sdpa
