# Private Audio Transcription (POC)

Private, long-form audio transcription with **speaker labels and timestamps**.
Audio never leaves our own infrastructure.

```
 App / Client ──► LiteLLM gateway ──► vLLM ──► VibeVoice-ASR (GPU, 24 GB+ VRAM)
   (app/,           (gateway/)        (serving/)
    client/)
```

Output is a list of segments (see [schema.json](schema.json)):

```json
{"speaker": "S1", "start": 0.0, "end": 4.2, "text": "Let's review the Q3 numbers"}
```

The model itself answers in VibeVoice's own format (one JSON array with `Start time`, `End time`,
`Speaker ID` 0/1/2, `Content`). `client/transcribe.py` sends VibeVoice's trained prompt and
converts each segment to the format above as it streams in. The mock returns the same real format.

## Folder ownership

| Folder      | Owner                         | What's in it                               |
|-------------|-------------------------------|--------------------------------------------|
| `serving/`  | Person A – Model & Serving    | vLLM launch script, direct model test       |
| `gateway/`  | Person B – Gateway            | LiteLLM config, mock backend (no GPU)       |
| `client/`   | Shared                        | Python client, prompt builder, parser       |
| `app/`      | Person B – App                | Streamlit demo UI                           |
| `docs/`     | Both                          | Runbook, measurements                       |
| `samples/`  | Both                          | Test audio (git-ignored)                    |

## Quick start (no GPU needed – uses the mock backend)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env

# Terminal 1 – mock model (pretends to be vLLM)
python gateway/mock_backend.py

# Terminal 2 – transcribe straight against the mock
python client/transcribe.py samples/any.wav --base-url http://localhost:8001/v1 --hotwords "Acme,DGX Spark"

# Terminal 3 – demo UI
streamlit run app/streamlit_app.py
```

To go through the gateway too: `litellm --config gateway/litellm_config.yaml --port 4000`
and point the client at `http://localhost:4000/v1` with your `LITELLM_MASTER_KEY`.

## Real model (GPU machine)

See [serving/README.md](serving/README.md).
Then change `api_base` in `gateway/litellm_config.yaml` from the mock (port 8001) to vLLM (port 8000).

## Workflow

- Branch per person: `serving-setup`, `gateway-setup`, merge via pull requests.
- Agreed contract = `schema.json`. Change it only together.
- Daily 10-minute check-in.
