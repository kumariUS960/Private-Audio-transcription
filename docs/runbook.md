# Runbook

Fill this in as you measure things. Target numbers come from the case study.

## Start-up order

1. vLLM on the GPU machine: `bash serving/start_vllm.sh` (wait for "Application startup complete")
2. Gateway: `litellm --config gateway/litellm_config.yaml --port 4000`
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
| Rate limit                        | 30 req/min, 30k tok/min | **Not enforced** | Needs Postgres + virtual keys (see below) |

## Test log

| Date | Audio file | Length | Speakers | Hotwords used | Result / issues |
|------|------------|--------|----------|---------------|-----------------|
| 2026-12-01 | team_meeting.wav (mock) | 58 s | 3 | Acme Corp, DGX Spark | App → mock: streaming, labels, timestamps, hotwords, JSON download OK. Text is fake (mock). |
| 2026-12-01 | team_meeting.wav (mock) | 58 s | 3 | Acme Corp, DGX Spark | Client → **LiteLLM :4000** → mock: audio + hotwords pass through gateway OK. |
| 2026-12-01 | – | – | – | – | Gateway auth: master key accepted; wrong key rejected (400 "No connected db"). |
| 2026-12-01 | test.wav × 35 rapid requests | 1 s | – | – | **Rate limit not enforced**: all 35 returned 200. `usage-based-routing-v2` tried: inconsistent, reverted. |

| 2026-12-01 | gateway_test.wav (mock) | 3 s | 3 | Acme Corp, DGX Spark | **Full chain App → LiteLLM :4000 → mock** OK; gateway log shows `POST /v1/chat/completions 200`. |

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

- **Rate limiting** needs a Postgres database for LiteLLM. Then set `DATABASE_URL`, enable
  `database_url` in `gateway/litellm_config.yaml`, and create keys with
  `POST /key/generate` using `rpm_limit: 30, tpm_limit: 30000`. Request a DB from infra (Vimal).
- **Real transcription** needs a GPU with 24 GB+ VRAM; everything so far uses the mock.

## Troubleshooting

- **Out of memory on start:** lower `MAX_MODEL_LEN` or `GPU_MEM_UTIL` in `serving/start_vllm.sh`.
- **429 from gateway:** you hit the rate limit (only once DB + virtual keys are set up); wait a minute.
- **400 "No connected db":** you used a key other than the master key; virtual keys need the database.
- **"File does not exist" / "No such file":** your terminal is in the wrong folder; `cd private-audio-transcription` first.
- **LiteLLM warns it can't fetch the model cost map:** harmless (no internet access needed).
- **Timeouts on long audio:** check `timeout` in `gateway/litellm_config.yaml` and the client.
- **Segments not parsed:** print the raw model output and adjust `parse_line()` in `client/transcribe.py`.
