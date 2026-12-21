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

## Setup (once)

Python 3.12 or 3.13. Everything goes into a project virtual environment, `.venv/` (git-ignored),
including the spaCy English models used for redaction (`en_core_web_lg`, the default, and
`en_core_web_sm` for fast tests). The models are listed in `requirements.txt` as packages, so no
separate download step is needed; the first install fetches about 600 MB.

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Windows (PowerShell): `python -m venv .venv`, `.venv\Scripts\activate`, then the same `pip` lines and
`copy .env.example .env`.

Check it works:

```bash
python -m pytest call_analytics/tests -q
```

After that, run every command below with the environment active (`source .venv/bin/activate`).
`run_ui.command` uses the same `.venv`.

## Quick start (no GPU needed – uses the mock backend)

```powershell
# Terminal 1 – mock model (pretends to be vLLM)
python gateway/mock_backend.py

# Terminal 2 – transcribe straight against the mock
python client/transcribe.py samples/any.wav --base-url http://localhost:8001/v1 --hotwords "Acme,DGX Spark"

# Terminal 3 – demo UI
streamlit run app/streamlit_app.py
```

Save as subtitles or text: `--out outputs/meeting.srt` (also `.vtt`, `.txt`, `.json`).
The app has the same four download buttons.

**Repetition loops.** On long audio the model can get stuck repeating a phrase. The client
watches for this (port of Microsoft's `test_api_auto_recover.py`), stops the stream and resumes
from the last good segment with light sampling (temperature 0.2, 0.3, 0.4; 3 retries).
While it watches, each segment is shown once the model has written 150 more characters
(about one segment). Change it with `--loop-buffer N` or `TRANSCRIBE_LOOP_BUFFER=N` (the app
reads the env var); Microsoft's client uses 400. `--no-recover` turns the check off and shows segments at once.
To demo it: `MOCK_LOOP=1 python gateway/mock_backend.py`.

The app shows no connection settings: endpoint, key and model come from `TRANSCRIBE_BASE_URL`,
`TRANSCRIBE_API_KEY` and `TRANSCRIBE_MODEL` (environment or `.env`). Hotwords are highlighted in
the transcript.

To go through the gateway too: `litellm --config gateway/litellm_config.yaml --port 4000 --num_workers 1`
and point the client at `http://localhost:4000/v1` with your `LITELLM_MASTER_KEY`.

## Evaluation

`eval/evaluate.py` scores a transcript against a reference: WER, cpWER (words + speakers),
DER (who spoke when, needs reference times) and RTF (processing time / audio length).

```bash
python eval/evaluate.py --audio samples/team_meeting.wav --ref samples/team_meeting_expected.txt \
    --hotwords "Acme Corp,DGX Spark,VibeVoice,LiteLLM,Raj" --base-url http://localhost:8000/v1 --model vibevoice
python eval/evaluate.py --hyp outputs/meeting.json --ref reference.json   # existing transcript
```

References can be `.json` (schema.json segments), `.txt` (`S1: text` per line) or `.rttm`.

## Call analytics (in progress)

Batch pipeline for customer care calls: ingest, stereo transcription, redaction, per-call
analysis, scenarios, dashboard. Plan and status: [docs/call-analytics-plan.md](docs/call-analytics-plan.md).
Settings: `config/call_analytics.yaml`. Data goes to `data/` (git-ignored).

```bash
python -m call_analytics ingest --source ./data/incoming   # register recordings (safe to rerun)
python -m call_analytics status                            # how many at each stage
python -m call_analytics ingest --from-fixtures            # 12 synthetic calls, no audio or GPU needed
python fixtures/audio/make_stereo.py                       # synthetic stereo test calls from samples/ into data/test_audio
python -m call_analytics ingest --source data/test_audio   # registered as origin synthetic_audio
python -m call_analytics transcribe                        # stereo: each channel through the gateway, one timeline
python -m call_analytics check-gateway                     # the gateway sees the batch key and refuses a bad key
python -m call_analytics redact                            # remove personal details (Presidio)
python -m call_analytics redaction-report                  # recall on planted details, and what must be kept
python -m call_analytics analyse                           # per-call LLM analysis through the gateway
python -m call_analytics analyse --reanalyse               # again, e.g. after a prompt or rubric change
python -m call_analytics classify                          # reclassify scenarios after editing config/scenarios.yaml
python -m call_analytics analysis-report                   # compare with the fixtures' expected labels, Other share
python -m call_analytics discover-scenarios                # not built yet: needs 200+ real calls
python -m call_analytics load-db                           # analysed calls into data/analytics.sqlite (rerun any time)
python -m call_analytics aggregates                        # dashboard numbers with their call ids
python -m call_analytics aggregates --origin real --json   # only real calls; --scenario NAME lists a bar's calls
python -m call_analytics aggregates --backend mock-llm      # only calls analysed by one backend
streamlit run app/dashboard/dashboard.py                    # dashboard on http://127.0.0.1:8502
                                                            # config dashboard.presentation_mode: false for the sidebar view
python -m call_analytics chat "Which scenarios have the most calls?"   # chat over the data (needs the chat key)
python -m call_analytics chat-eval                          # score the chat's router on 20 questions
                                                            # dashboard: add ?page=chat, or use the Chat link in the header
python -m call_analytics build-knowledge                    # draft training material per scenario (batch key)
python -m call_analytics export-knowledge --status approved --format md   # data/knowledge/<scenario>.md
                                                            # dashboard: ?page=knowledge to review and approve items
python -m pytest call_analytics/tests
```

Knowledge review: approving or unapproving asks for a reviewer label, and every action is kept in an insert-only log.
There is no login in this PoC: the label is whatever the reviewer types. Real access control (sign-in, roles, who may
approve) comes at deployment.

Chat key (once): with the gateway running, `python gateway/create_key.py --alias call-analytics-chat`, then put the
printed key in `.env` as `CALL_ANALYTICS_CHAT_API_KEY=...`. Restart the gateway first if it was started before the
`call-analytics-chat-llm` alias existed.

`analyse` calls model `call-analytics-llm` on the gateway (`http://localhost:4000/v1`) with the key in
`CALL_ANALYTICS_API_KEY`: the dedicated batch key, never the demo key. Its limits and models are in
`gateway/key_limits.yaml`. Create it once (gateway running with `DATABASE_URL`, see docs/runbook.md):

```bash
python gateway/create_key.py --alias call-analytics-batch
```

and put the printed `sk-...` in `.env` as `CALL_ANALYTICS_API_KEY`. For a quick local test without the database
you may set it to the master key; call_analytics then warns that it shares the default limits.
Without a GPU, run the mock text model
(`python gateway/mock_llm.py`, port 8002) and the gateway; the mock's answers are valid but not accurate,
so `analysis-report` scores against it mean nothing. Severity levels: `config/severity.yaml`. Scenarios:
`config/scenarios.yaml` (one per call, picked by a second LLM call; `Other` is the fallback).

## Real model (GPU machine)

See [serving/README.md](serving/README.md).
Then change `api_base` in `gateway/litellm_config.yaml` from the mock (port 8001) to vLLM (port 8000).

## Workflow

- Branch per person: `serving-setup`, `gateway-setup`, merge via pull requests.
- Agreed contract = `schema.json`. Change it only together.
- Daily 10-minute check-in.
