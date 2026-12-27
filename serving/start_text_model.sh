#!/usr/bin/env bash
# Text model for call analysis (gpt-oss-20b) on the shared DGX Spark. Not run on the Spark yet.
# Run it AFTER transcription, never alongside the speech model.
#
#   DOWNLOAD=yes bash start_text_model.sh   # first time only: downloads the model, agree this with the team
#   bash start_text_model.sh                # later
#   docker stop text-model-vllm             # when finished
set -e
NAME=text-model-vllm
ADDR=${BIND_ADDR:-$(tailscale ip -4 | head -1)}   # Tailscale or 127.0.0.1 only, never every address

if [ -z "$ADDR" ] || [ "$ADDR" = "0.0.0.0" ]; then
  echo "Set BIND_ADDR to the Tailscale address or 127.0.0.1. Not starting."
  exit 1
fi
if docker ps --format '{{.Names}}' | grep -qx vibevoice-vllm; then
  echo "The speech model is running. Stop it first. Not starting."
  exit 1
fi
avail=$(awk '/MemAvailable/ {print int($2/1024/1024)}' /proc/meminfo)
if [ "$avail" -lt 60 ]; then
  echo "Only ${avail} GB available (need 60). Not starting."
  exit 1
fi

if docker inspect "$NAME" >/dev/null 2>&1; then
  docker start "$NAME"
else
  offline=1
  [ "$DOWNLOAD" = "yes" ] && offline=0
  # --oom-score-adj: if the machine runs out of memory, Linux should end this container first.
  docker run -d --gpus all --name "$NAME" --ipc=host -p "$ADDR:8003:8000" \
    --memory 32g --memory-swap 32g --oom-score-adj 800 \
    -e HF_HUB_OFFLINE="$offline" \
    -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
    --entrypoint vllm vllm/vllm-openai:v0.14.1 \
    serve openai/gpt-oss-20b --served-model-name gpt-oss-20b \
    --max-model-len 16384 --gpu-memory-utilization 0.2 --max-num-seqs 2
fi
docker ps --filter name=$NAME
free -h
