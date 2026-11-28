#!/usr/bin/env bash
# RTX 3090 (sm_86, 24 GiB) & ThinkPad P52 llama.cpp Native MTP Conversion & Serving
# Stock datalab-to/chandra-ocr-2 ships all 15 canonical mtp.* tensors built-in.
set -euo pipefail
LLAMA_CPP_DIR="${1:?Pass path to llama.cpp checkout}"
HF_MODEL_DIR="${2:?Pass path to local datalab-to/chandra-ocr-2 HF snapshot}"
GGUF_DIR="${3:-./chandra2_gguf}"
mkdir -p "${GGUF_DIR}"
if [ ! -f "${GGUF_DIR}/chandra-ocr-2-Q8_0.gguf" ]; then
  python3 "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" "${HF_MODEL_DIR}" --no-nextn --outtype q8_0 --outfile "${GGUF_DIR}/chandra-ocr-2-Q8_0.gguf"
fi
if [ ! -f "${GGUF_DIR}/mtp-chandra-ocr-2-Q8_0.gguf" ]; then
  python3 "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" "${HF_MODEL_DIR}" --mtp --outtype q8_0 --outfile "${GGUF_DIR}/mtp-chandra-ocr-2-Q8_0.gguf"
fi
if [ ! -f "${GGUF_DIR}/mmproj-chandra-ocr-2-f16.gguf" ]; then
  python3 "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" "${HF_MODEL_DIR}" --mmproj --outtype f16 --outfile "${GGUF_DIR}/mmproj-chandra-ocr-2-f16.gguf"
fi
exec "${LLAMA_CPP_DIR}/build/bin/llama-server" \
  -m "${GGUF_DIR}/chandra-ocr-2-Q8_0.gguf" \
  --mmproj "${GGUF_DIR}/mmproj-chandra-ocr-2-f16.gguf" \
  -md "${GGUF_DIR}/mtp-chandra-ocr-2-Q8_0.gguf" \
  --spec-type draft-mtp --spec-draft-n-max 4 \
  -ngl 99 -ngld 99 -fa on -ctk q8_0 -ctv q8_0 -c 32768 --port 8080
