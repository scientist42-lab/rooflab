#!/usr/bin/env bash
# RTX 3090 (sm_86, 24 GiB) SGLang DFLASH Serving Launch for Chandra-OCR-2 + MMFlash
# Note: sm_86 uses flashinfer/triton/fa2 (fa3 requires Hopper sm_90).
set -euo pipefail
DRAFT_DIR="${1:-$(dirname "$0")}"
SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1 python3 -m sglang.launch_server \
  --model-path datalab-to/chandra-ocr-2 \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path "${DRAFT_DIR}" \
  --speculative-dflash-block-size 16 \
  --dtype bfloat16 \
  --attention-backend flashinfer \
  --mm-attention-backend sdpa \
  --disable-radix-cache \
  --trust-remote-code
