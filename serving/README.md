# Serving (Person A)

Runs VibeVoice-ASR on vLLM with an OpenAI-compatible API.

## Steps

1. On the GPU machine (Linux, 24 GB+ VRAM):
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -r serving/requirements.txt
   ```
2. Read the VibeVoice-ASR model card. Confirm the model ID and the vLLM version.
   Request format is already confirmed against Microsoft's plugin (2026-12-02):
   audio as an `audio_url` data URI plus VibeVoice's trained prompt; the client
   does this. Microsoft's launcher serves the model as `vibevoice`.
3. Start the server:
   ```bash
   bash serving/start_vllm.sh
   ```
4. Check it's up:
   ```bash
   curl http://localhost:8000/v1/models
   ```
5. Send a short clip straight to vLLM:
   ```bash
   python serving/test_request.py samples/short.wav --hotwords "Acme,DGX Spark"
   ```

## Fallback

If vLLM can't serve the model's audio input, wrap the model's own Hugging Face
inference code in a small FastAPI app exposing the same `/v1/chat/completions`
shape (copy the structure of `gateway/mock_backend.py`). Nothing else changes.

## Record in docs/runbook.md

- Cold start time, VRAM used (`nvidia-smi`), seconds of processing per minute of audio
- Largest audio length that worked
