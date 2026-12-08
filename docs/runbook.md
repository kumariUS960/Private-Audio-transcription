# Runbook

Fill this in as you measure things. Target numbers come from the case study.

## Start-up order

1. vLLM on the GPU machine: `bash serving/start_vllm.sh` (Docker + Microsoft plugin; returns when `/v1/models` answers)
2. Gateway (one-time: `pip install prisma` and `prisma generate --schema $(python -c "import litellm,os;print(os.path.dirname(litellm.__file__))")/proxy/schema.prisma`):
   `DATABASE_URL=postgresql://$USER@localhost:5432/litellm_poc litellm --config gateway/litellm_config.yaml --port 4000 --num_workers 1`
   then a key per client: `python gateway/create_key.py --alias board-meetings` (30 RPM / 30k TPM)
3. App: `streamlit run app/streamlit_app.py`

## Measurements

| Item                              | Target (case study) | Measured | Notes |
|-----------------------------------|---------------------|----------|-------|
| Weights size (BF16)               | ~14 GB              |          |       |
| Minimum VRAM                      | 24 GB               |          |       |
| Cold start                        | 1–2 min             |          |       |
| Processing speed                  | ~real time          |          |       |
| Longest audio in one request      | 60 min              |          |       |
| Time to first streamed segment    | –                   |          |       |
| Rate limit                        | 30 req/min, 30k tok/min | **Enforced** per key | Own hook `gateway/rate_limit.py` + virtual keys (Postgres), `--num_workers 1` |

## Test log

| Date | Audio file | Length | Speakers | Hotwords used | Result / issues |
|------|------------|--------|----------|---------------|-----------------|
| 2026-12-01 | team_meeting.wav (mock) | 58 s | 3 | Acme Corp, DGX Spark | App → mock: streaming, labels, timestamps, hotwords, JSON download OK. Text is fake (mock). |
| 2026-12-01 | team_meeting.wav (mock) | 58 s | 3 | Acme Corp, DGX Spark | Client → **LiteLLM :4000** → mock: audio + hotwords pass through gateway OK. |
| 2026-12-01 | – | – | – | – | Gateway auth: master key accepted; wrong key rejected (400 "No connected db"). |
| 2026-12-01 | test.wav × 35 rapid requests | 1 s | – | – | **Rate limit not enforced**: all 35 returned 200. `usage-based-routing-v2` tried: inconsistent, reverted. |
| 2026-12-01 | gateway_test.wav (mock) | 3 s | 3 | Acme Corp, DGX Spark | **Full chain App → LiteLLM :4000 → mock** OK; gateway log shows `POST /v1/chat/completions 200`. |
| 2026-12-02 | team_meeting.wav (new mock, real VibeVoice format) | 58 s | 3 | Acme Corp, DGX Spark | **Client fixed for the real model**: official prompt + `audio_url` + JSON-array parser. Client → mock and client → **LiteLLM :4000** → mock: 5 segments, S1/S2/S3, hotwords in text, first segment after 0.8 s. Streamlit app loads and uses the same call path. |
| 2026-12-02 | – | – | – | – | LiteLLM passes `audio_url` parts through unchanged (checked on the receiving side). Gateway model changed to `openai/vibevoice` (name served by Microsoft's launcher). |
| 2026-12-02 | 61-min synthetic wav | 61 min | – | – | Rejected in the client before sending: "Audio is 61.0 min; the model handles up to 60 min". |
| 2026-12-02 | old `input_audio` request | – | – | – | Mock now rejects it like the real plugin: "VibeVoice expects 'audio_url' with a base64 data URI". |
| 2026-12-02 | team_meeting.wav (mock, `MOCK_LOOP=1`) | 58 s | 3 | Acme Corp, DGX Spark | **Loop recovery**: first answer loops after 3 segments; client stops it, resumes from segment 1 at temperature 0.2, gets all 5 segments, no duplicates. With `--no-recover` the same stream ends after 3 segments with no error. SRT export checked. Not yet tested on the real model (assistant-prefix continuation is what Microsoft's client does). |
| 2026-12-02 | Streamlit app vs `MOCK_LOOP=1` mock | 5 s | 3 | – | Browser check: recovery message shows, 5 segments, JSON/SRT/VTT/TXT buttons. Stats band overflowed at 1024 px; fixed (wraps 2x2). |
| 2026-12-02 | rate limit, LiteLLM 1.77 built-in | – | – | – | Postgres + virtual key `rpm_limit=3`, 5 rapid requests per key, 6 keys. Default: 5/5 always pass. v3 limiter (`EXPERIMENTAL_MULTI_INSTANCE_RATE_LIMITING`): 2 to 5 pass, random. With Redis: same. **Cause: LiteLLM starts several worker processes, each with its own counters.** `--num_workers 1`: 5 of 6 keys limited correctly, 1 let all 5 through. |
| 2026-12-02 | rate limit, own hook `gateway/rate_limit.py`, `--num_workers 1` | – | – | – | 10 of 10 keys exact: `200 200 200 429 429`, streaming and non-streaming. Default key (30 RPM), 33 requests in 1 s: 30 × 200, 3 × 429 "Rate limit reached: 30 requests per minute for this key. Retry in 60 s." with `Retry-After: 60`. Wrong key: 401 "Invalid proxy server token" (was the unclear 400 "No connected db"). |
| 2026-12-07 | 5 new samples: `audio 1.wav` (25 s), `audi 2.wav` (17 s), `aud 3.wav` (39 s, ~86% silence), `aud 4.wav` (58 s, no silent gaps, clips at full scale), `aud 5.wav` (58 s, **byte-identical to team_meeting.wav**). All 16 kHz mono WAV. | 17–58 s | – | Acme Corp, DGX Spark | **Mock only, text is fake.** Client → mock, client → **LiteLLM :4000** (virtual key, 6 × 200) and Streamlit app: every file transcribed, 5 segments / 3 speakers, durations read correctly (file names with spaces OK), all timestamps inside the audio, JSON/SRT/VTT/TXT exported. First segment after ~2.9 s: the 400-char display lag of loop recovery (mock answer is ~600 chars). No reference transcripts yet, so no WER/DER. |
| 2026-12-07 | loop-recovery display buffer (mock) | 17 s, 58 s | 3 | – | Buffer now configurable (`--loop-buffer`, `TRANSCRIBE_LOOP_BUFFER`, app sidebar), default 150 (was a fixed 400). First segment, median of 3: **400 → 2.84 s, 150 → 1.52 s, 0 → 0.75 s** (team_meeting.wav; audi 2.wav 2.96 / 1.61 / 0.69 s). Total time unchanged (~3.5 s). With `MOCK_LOOP=1`, buffers 150 and 0 both recover: 5 clean segments, no looping text shown. |

### Failure cases (2026-12-01, via client → LiteLLM → mock)

| # | Case | Result | OK? |
|---|------|--------|-----|
| 1 | Wrong API key | 400 "No connected db" (rejected; message is unclear until DB/virtual keys exist) | ✅ rejected |
| 2 | Wrong model name | 400 "Invalid model name … call /v1/models" | ✅ |
| 3 | Unsupported file (.txt) | Client stops before sending: "Unsupported audio type" | ✅ |
| 4 | Missing file | FileNotFoundError | ✅ |
| 5 | Gateway unreachable | APIConnectionError "Connection error" | ✅ |
| 6 | Request with no audio | 400 "No audio content part in request" (from mock; real vLLM error to be checked) | ✅ |

Note: the CLI prints full Python tracebacks for these; the app shows them as a red error box.

## Known gaps (local setup, no GPU)

- **Rate limiting across several gateway instances** would need a shared store (Redis). One gateway
  with `--num_workers 1` is enough for the PoC.
- **Real transcription** needs a GPU with 24 GB+ VRAM; everything so far uses the mock.

## Troubleshooting

- **Out of memory on start:** `GPU_MEM_UTIL=0.7 MAX_MODEL_LEN=32768 bash serving/start_vllm.sh` (shorter max audio).
- **429 from gateway:** the key hit 30 requests or 30k tokens in the last 60 s; the `Retry-After` header says how long to wait.
- **Limit leaks (more than 30/min get through):** the gateway was started without `--num_workers 1`.
- **"Unable to find Prisma binaries" on gateway start:** run the one-time `prisma generate` above.
- **400 "No connected db":** gateway started without `DATABASE_URL`; only the master key works then.
- **"File does not exist" / "No such file":** your terminal is in the wrong folder; `cd private-audio-transcription` first.
- **LiteLLM warns it can't fetch the model cost map:** harmless (no internet access needed).
- **Timeouts on long audio:** check `timeout` in `gateway/litellm_config.yaml` and the client.
- **"The model kept repeating itself after 3 restarts":** the loop recovery gave up. Segments up to that point are kept. Try a shorter clip, other hotwords, or `--no-recover` to see the raw output.
- **Segments not parsed:** print the raw model output. The parser (`SegmentStreamParser` in
  `client/transcribe.py`) expects JSON objects inside VibeVoice's array; key names are mapped in `normalize()`.
- **"Could not read the length of this file":** convert to WAV or install ffmpeg (needed for m4a).
- **"Stream ended before a finish_reason was received" from LiteLLM:** the backend closed the stream
  without a final `finish_reason` chunk. Real vLLM sends it; a hand-written mock must too.
