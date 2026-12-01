#!/usr/bin/env bash
# Start VibeVoice-ASR on vLLM (run on the Linux GPU machine, 24 GB+ VRAM).
#
# BEFORE RUNNING: check the VibeVoice-ASR model card on Hugging Face for
#   - the exact model ID
#   - the vLLM version / plugin it needs
#   - recommended max context length for 60-minute audio
# and update the variables below to match.
set -euo pipefail

MODEL_ID="${MODEL_ID:-microsoft/VibeVoice-ASR}"   # TODO: confirm on Hugging Face
SERVED_NAME="${SERVED_NAME:-vibevoice-asr}"        # name clients and LiteLLM use
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"            # long-context profile for long audio
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"

echo "Starting vLLM: $MODEL_ID as '$SERVED_NAME' on port $PORT"
echo "Cold start is usually 1-2 minutes. Wait for 'Application startup complete'."

vllm serve "$MODEL_ID" \
  --served-model-name "$SERVED_NAME" \
  --port "$PORT" \
  --dtype bfloat16 \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --trust-remote-code
