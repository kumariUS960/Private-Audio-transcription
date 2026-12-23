#!/usr/bin/env bash
# Start VibeVoice-ASR on vLLM with Microsoft's official plugin (Linux GPU box, 24 GB+ VRAM).
#
# Plain `vllm serve microsoft/VibeVoice-ASR` does NOT work: the model needs the
# VibeVoice vLLM plugin, generated tokenizer files and
# `--chat-template-content-format openai`. Microsoft's start_server.py does all of
# that inside the vllm/vllm-openai image, and serves the model as "vibevoice".
#
# Usage:
#   bash serving/start_vllm.sh            # start (clones VibeVoice on first run)
#   docker logs -f vibevoice-vllm         # wait for "Application startup complete"
#   docker rm -f vibevoice-vllm           # stop
#
# Options (env vars): VIBEVOICE_DIR, VLLM_IMAGE, PORT, MAX_MODEL_LEN, GPU_MEM_UTIL, MAX_NUM_SEQS, HF_CACHE, BIND_ADDR
set -euo pipefail

VIBEVOICE_DIR="${VIBEVOICE_DIR:-$HOME/VibeVoice}"      # clone of github.com/microsoft/VibeVoice
VLLM_IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:v0.14.1}"   # version Microsoft's README uses
NAME="${NAME:-vibevoice-vllm}"
BIND_ADDR="${BIND_ADDR:-0.0.0.0}"                     # address to listen on; the API has no password
LOCAL="$BIND_ADDR"; [ "$LOCAL" = "0.0.0.0" ] && LOCAL=localhost
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"                # start_server.py default; enough for 60 min
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.8}"                    # start_server.py default
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"       # keep weights between restarts

if [ ! -d "$VIBEVOICE_DIR/vllm_plugin" ]; then
  echo "Cloning microsoft/VibeVoice into $VIBEVOICE_DIR"
  git clone https://github.com/microsoft/VibeVoice.git "$VIBEVOICE_DIR"
fi

# DGX Spark is ARM64: the image must have an arm64 variant.
ARCH="$(uname -m)"
if [ "$ARCH" = "aarch64" ] || [ "$ARCH" = "arm64" ]; then
  if ! docker manifest inspect "$VLLM_IMAGE" 2>/dev/null | grep -q '"arm64"'; then
    echo "WARNING: $VLLM_IMAGE may have no arm64 build. On DGX Spark use an NVIDIA vLLM"
    echo "         container for ARM64 and set VLLM_IMAGE=... before running this script."
  fi
fi

docker rm -f "$NAME" >/dev/null 2>&1 || true
mkdir -p "$HF_CACHE"

echo "Starting $VLLM_IMAGE as '$NAME' on port $PORT (model served as 'vibevoice')"
docker run -d --gpus all --name "$NAME" --ipc=host \
  -p "$BIND_ADDR:$PORT:$PORT" \
  -v "$VIBEVOICE_DIR:/app" -w /app \
  -v "$HF_CACHE:/root/.cache/huggingface" \
  --entrypoint bash "$VLLM_IMAGE" \
  -c "python3 /app/vllm_plugin/scripts/start_server.py \
        --port $PORT \
        --max-model-len $MAX_MODEL_LEN \
        --gpu-memory-utilization $GPU_MEM_UTIL \
        --max-num-seqs $MAX_NUM_SEQS"

START=$(date +%s)
echo "Waiting for http://$LOCAL:$PORT/v1/models (first run downloads ~14 GB and installs deps)..."
until curl -sf "http://$LOCAL:$PORT/v1/models" >/dev/null; do
  if ! docker ps -q -f "name=^${NAME}$" | grep -q .; then
    echo "Container exited. Last log lines:"; docker logs --tail 50 "$NAME"; exit 1
  fi
  sleep 5
done
echo "Ready after $(( $(date +%s) - START )) s (record this as cold start in docs/runbook.md)."
curl -s "http://$LOCAL:$PORT/v1/models"; echo
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
