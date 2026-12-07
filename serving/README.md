# Serving (Person A)

Runs VibeVoice-ASR on vLLM with an OpenAI-compatible API.

## Steps

1. On the GPU machine (Linux, 24 GB+ VRAM, Docker with the NVIDIA container toolkit):
   nothing to pip install; everything runs in the `vllm/vllm-openai` image.
2. Start the server (clones github.com/microsoft/VibeVoice to `~/VibeVoice` on first run,
   then runs Microsoft's `vllm_plugin/scripts/start_server.py` in Docker):
   ```bash
   bash serving/start_vllm.sh
   ```
   It waits until `/v1/models` answers and prints the cold start time and GPU memory.
   The model is served as **`vibevoice`**. Tune with env vars: `PORT`, `MAX_MODEL_LEN`
   (default 65536), `GPU_MEM_UTIL` (default 0.8), `VLLM_IMAGE`.
   **DGX Spark (ARM64):** the script warns if the image has no arm64 build; set
   `VLLM_IMAGE` to an ARM64 vLLM container in that case.
3. Logs and stop:
   ```bash
   docker logs -f vibevoice-vllm
   docker rm -f vibevoice-vllm
   ```
4. Send a short clip straight to vLLM:
   ```bash
   python serving/test_request.py samples/team_meeting.wav --hotwords "Acme Corp,DGX Spark"
   ```
5. Point the gateway at it: in `gateway/litellm_config.yaml` set `api_base: http://<gpu-host>:8000/v1`.

## Fallback

If vLLM can't serve the model's audio input, wrap the model's own Hugging Face
inference code in a small FastAPI app exposing the same `/v1/chat/completions`
shape (copy the structure of `gateway/mock_backend.py`). Nothing else changes.

## Record in docs/runbook.md

- Cold start time, VRAM used (`nvidia-smi`), seconds of processing per minute of audio
- Largest audio length that worked
