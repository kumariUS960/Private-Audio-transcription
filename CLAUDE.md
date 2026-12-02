# CLAUDE.md: project context for Claude Code

Read this first. It carries over the context from the planning chat (Nov 30 to Dec 2, 2026).

## The task
- GenAI Protos R&D PoC, assigned by the manager to Vraj and one teammate (two people).
- Rebuild this case study: "Private Long-Form Audio Transcription with Speaker Labels and Timestamps"
  (genaiprotos.com case study preview). A client needed sensitive recordings (board meetings, calls)
  transcribed on their own infrastructure, with Who / When / What segments, hotwords, streaming output,
  up to 60 min per pass, behind a gateway.
- Case study stack: VibeVoice-ASR (Qwen2.5-7B based, ~14 GB BF16, 24 GB VRAM min) on vLLM, on NVIDIA DGX Spark,
  exposed through a LiteLLM gateway (access control, discovery, 30 RPM / 30k TPM). 1 to 2 min cold start,
  then about real time.
- Tech stack is free to change; a better approach is welcome.
- **Deadline: Thu Dec 10, 2026.** Draft to manager Dec 9. Feature freeze Dec 7.
- GPU hardware is decided by the manager and was not confirmed as of Dec 2.
  Rule agreed: if no 24 GB+ GPU by Dec 3, make the CPU engine (below) the demo backend.

## Chosen approach
- Main engine: `microsoft/VibeVoice-ASR` (7B) on vLLM via Microsoft's official plugin, behind LiteLLM.
- Planned extras ("better than the case study"):
  1. Live mic mode with `microsoft/VibeVoice-ASR-Streaming-7B` (WebSocket `/v1/stream`, 1.5 to 2 s latency,
     no timestamps in its raw output, released checkpoints target sessions up to ~8 min).
  2. CPU fallback: VibeVoice-ASR-BitNet via `github.com/microsoft/VibeASR.cpp` (1.58 GB, faster than real time
     on Apple M-series; `asr_infer --prompt-format json --context "<hotwords>" --greedy`).
  3. Eval numbers for the report: WER, cpWER, DER, RTF.
  4. Repetition-loop auto-recovery (port of VibeVoice `vllm_plugin/tests/test_api_auto_recover.py`).
- Folder ownership (see README): `serving/` Person A, `gateway/` + `app/` Person B, `client/` shared.

## VibeVoice request/response facts (verified against Microsoft's plugin code, Dec 2)
- Audio goes as `{"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64,..."}}`, before the text part.
  NOT `input_audio` (the streaming server rejects anything but audio_url).
- System prompt: `You are a helpful assistant that transcribes audio input into text output in JSON format.`
- User text: `This is a {duration:.2f} seconds audio, please transcribe it with these keys: Start time, End time, Speaker ID, Content`
  With hotwords: `This is a {duration:.2f} seconds audio, with extra info: {hotwords}\n\nPlease transcribe it with these keys: ...`
- Output: ONE JSON array, often on one line: `[{"Start time": 0.0, "End time": 4.2, "Speaker ID": 0, "Content": "..."}]`.
  Speaker IDs are 0-based ints; the client maps them to `S1, S2...` (schema.json).
- Use `max_tokens=32768`, `temperature=0`.
- Launch (GPU box): clone github.com/microsoft/VibeVoice, then
  `docker run -d --gpus all --name vibevoice-vllm --ipc=host -p 8000:8000 -v $(pwd):/app -w /app --entrypoint bash vllm/vllm-openai:v0.14.1 -c "python3 /app/vllm_plugin/scripts/start_server.py"`
  It serves the model as **`vibevoice`**. `serving/start_vllm.sh` (plain `vllm serve`) will NOT work as written:
  the plugin, generated tokenizer files and `--chat-template-content-format openai` are required.
  On DGX Spark (ARM64), check the image runs on ARM64.
- LiteLLM: tested Dec 2, passes `audio_url` parts through unchanged. Backends must end streams with a
  `finish_reason: "stop"` chunk or LiteLLM errors. rpm/tpm in config are NOT enforced without a DB:
  needs Postgres (a local `docker run postgres:16` is fine) + virtual keys with rpm_limit/tpm_limit.

## Done so far (Dec 2, uncommitted: review `git diff`, commit on a branch, open a PR)
- `client/transcribe.py`: official prompt with audio duration (soundfile, ffprobe fallback for m4a),
  `audio_url` data URI, streaming brace-matching parser (`SegmentStreamParser`) that handles the real JSON array,
  60-min check, `max_tokens`. Old JSON-lines and `[0.0-4.2] S1: text` inputs still parse.
- `gateway/mock_backend.py`: mimics the real plugin (audio_url only, real keys, uneven token-like chunks,
  finish_reason chunk). Serves model names `vibevoice` and `vibevoice-asr`.
- `gateway/litellm_config.yaml`: `model: openai/vibevoice`.
- `client/test_parser.py`: real-format tests (random stream splits, braces inside quotes, cut-off stream,
  cumulative-text guard, prompt and message shape). Run: `cd client && python3 test_parser.py`.
- `app/streamlit_app.py` + `app/brand.css` + `app/assets/` + `.streamlit/config.toml`: GenAI Protos branding
  (brand guide at ~/Downloads/brand-guidelines/BRAND-GUIDELINES.md): Primary Blue #1F5BF0, Charcoal #2B2828,
  Navy #0B1B29, page #F7FAFF, Google Sans, 2 px corners, logo navbar, pill speaker tags, navy stats band,
  brand status colours. Model text is HTML-escaped. Logic unchanged.
- `run_ui.command`: double-click launcher (macOS). Creates `.venv`, installs UI deps, starts the mock on :8001
  and the UI on http://localhost:8501.
- Verified end to end: client to mock, client to LiteLLM :4000 to mock, Streamlit app against mock.
  Real model NOT tested yet (no GPU).

## Next steps
1. Commit today's changes (branch e.g. `fix/real-model-format`), PR, teammate review.
2. Person A: replace `serving/start_vllm.sh` with the official Docker launcher above; record cold start,
   VRAM, RTF, longest audio in `docs/runbook.md`.
3. GPU decision (Dec 3). If none: build the VibeASR.cpp CPU engine as the demo backend.
4. Live mode page (streaming server WebSocket), exports (SRT/VTT/TXT), repetition-loop recovery.
5. Rate limiting with Postgres + LiteLLM virtual keys.
6. Eval on a real multi-speaker recording (samples/team_meeting.wav uses the same TTS voice for S1 and S3).
7. Case study document + demo video by Dec 9, following the brand guide and the style of
   "AI News Chatbot - Case Study.pdf" in the brand-guidelines folder.

## Conventions
- No em dashes in documents. Direct, concise writing.
- Keep `schema.json` as the contract; change it only with the teammate.
- Never commit audio except the synthetic samples, model weights, or `.env`.
