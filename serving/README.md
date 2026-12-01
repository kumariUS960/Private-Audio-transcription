# Serving (Person A)

Runs VibeVoice-ASR on vLLM with an OpenAI-compatible API.

## Steps

1. On the GPU machine (Linux, 24 GB+ VRAM):
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -r serving/requirements.txt
   ```
2. Read the VibeVoice-ASR model card. Confirm the model ID, the vLLM version,
   and **how audio must be sent** (this scaffold assumes the standard
   `input_audio` content part in a chat message). Update `start_vllm.sh` and,
   if needed, `client/transcribe.py::build_messages`.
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
