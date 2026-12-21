# Call analytics: handover

For the teammate picking this up. Everything runs on your own machine or server. No cloud model or API is used.

Related documents: the brief (`docs/call-analytics-brief.md`), the plan with decisions per milestone
(`docs/call-analytics-plan.md`), the gateway runbook (`docs/runbook.md`) and the main `README.md`.

**State today:** the whole chain works on synthetic data with **mock** speech and text models. No real model has been
run and no real recording has been processed.

## 1. What exists

- A batch pipeline for customer care calls: ingest, transcribe, redact, analyse, classify, load into a database.
- A dashboard with counts per scenario, severity, outcome, sentiment and hold time, with drill-down to the exact line.
- A chat page and `chat` command that answer from fixed query functions, never from free SQL.
- A knowledge page and export: draft training material per scenario, approved by a reviewer.
- The original long-audio transcription demo (`app/streamlit_app.py`, `client/`), which still works as before.

## 2. Architecture

A recording is registered in a manifest, transcribed per stereo channel through the LiteLLM gateway, and the raw
transcript is written to a restricted folder. A redaction step (Presidio plus our own patterns) removes personal
details, and every later stage reads only the redacted copy. A text model, again through the gateway, returns a
structured analysis whose quotes are checked against the transcript. The results go into SQLite, which the dashboard,
chat and knowledge builder read.

```mermaid
flowchart LR
    A[Recordings<br/>data/incoming] --> B[ingest<br/>manifest.sqlite]
    B --> C[transcribe<br/>gateway to ASR]
    C --> D[restricted/raw<br/>unredacted]
    D --> E[redact]
    E --> F[transcripts<br/>redacted]
    F --> G[analyse + classify<br/>gateway to LLM]
    G --> H[load-db<br/>analytics.sqlite]
    H --> I[dashboard]
    H --> J[chat]
    H --> K[build-knowledge<br/>knowledge.sqlite]
    K --> L[review and export]
```

| Part | Where |
|---|---|
| Command line (all stages) | `call_analytics/__main__.py` |
| Ingest, manifest, sources | `call_analytics/ingest.py`, `manifest.py`, `sources.py` (SharePoint is a stub) |
| Transcription | `call_analytics/transcribe_calls.py`, `audio.py`, using `client/transcribe.py` |
| Redaction | `call_analytics/redact.py`, `redaction_eval.py` |
| Analysis and scenarios | `call_analytics/analyse.py`, `classify.py`, `prompts.py`, `llm.py`, `stats.py` |
| Database and numbers | `call_analytics/db.py`, `aggregates.py`, `dashboard_data.py` |
| Chat | `call_analytics/chat.py`, `chat_tools.py`, `chat_eval.py` |
| Knowledge | `call_analytics/knowledge.py` |
| Errors and logging | `call_analytics/safe.py` (one sanitiser, one log line per stage) |
| Pages | `app/dashboard/` (`dashboard.py`, `chat_page.py`, `knowledge_page.py`, own `.streamlit/config.toml`) |
| Gateway, mocks, keys | `gateway/` |
| Real speech model serving | `serving/` |
| Settings | `config/` |
| Synthetic data and labels | `fixtures/` |
| Tests | `call_analytics/tests/` |
| Run data (never committed) | `data/` |

## 3. Setup from scratch

Python 3.12 or 3.13, and a local Postgres (needed for virtual keys). All commands run from the repo root.

**Environment**

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

The requirements install the two spaCy English models as packages.

**Gateway database (once)**

```bash
createdb litellm_poc
```

```bash
prisma generate --schema $(python -c "import litellm,os;print(os.path.dirname(litellm.__file__))")/proxy/schema.prisma
```

**`.env`**

```bash
cp .env.example .env
```

Set `LITELLM_MASTER_KEY` to a long random value of your own starting with `sk-`. The example value is a public
placeholder. `.env` is git-ignored: never commit it.

**Start the services** (one terminal each). The mocks stand in for the GPU models.

```bash
python gateway/mock_backend.py
```

```bash
python gateway/mock_llm.py
```

```bash
set -a; source .env; set +a; cd gateway && DATABASE_URL=postgresql://$USER@localhost:5432/litellm_poc LITELLM_LOCAL_MODEL_COST_MAP=True litellm --config litellm_config.yaml --host 127.0.0.1 --port 4000 --num_workers 1
```

`--num_workers 1` is required for the rate limits to hold. `LITELLM_LOCAL_MODEL_COST_MAP=True` stops LiteLLM fetching
a price list from the internet. The two mocks listen on all network interfaces, so run them only on a machine or
network you trust.

**Create the two keys** (gateway running):

```bash
python gateway/create_key.py --alias call-analytics-batch
```

```bash
python gateway/create_key.py --alias call-analytics-chat
```

Put the first in `.env` as `CALL_ANALYTICS_API_KEY` and the second as `CALL_ANALYTICS_CHAT_API_KEY`. The batch key is
for all batch jobs; the chat key may call only the chat model. Their limits are in `gateway/key_limits.yaml` and are
placeholders.

```bash
python -m call_analytics check-gateway
```

**Config files**

| File | Holds |
|---|---|
| `config/call_analytics.yaml` | paths, channels, gateway, ASR, redaction, LLM, chat, knowledge, minimum group size |
| `config/scenarios.yaml` | scenario list (a placeholder until discovery on real calls) |
| `config/severity.yaml` | severity rubric, put into the prompt word for word |
| `config/hotwords.txt` | product and plan terms sent to the speech model (placeholder) |
| `gateway/litellm_config.yaml` | model aliases and where they point |
| `gateway/key_limits.yaml` | per-key limits and allowed models |

## 4. Running it

**Demo data, end to end** (needs the services above):

```bash
python -m call_analytics ingest --from-fixtures
```

```bash
python -m call_analytics redact
```

```bash
python -m call_analytics analyse
```

```bash
python -m call_analytics load-db
```

That loads the 12 hand-written calls. To get the larger dashboard set (90 templated calls), see
`fixtures/build_fixtures.py --generate-bulk`. To exercise real audio handling, build synthetic stereo files and run
transcription:

```bash
python fixtures/audio/make_stereo.py
```

```bash
python -m call_analytics ingest --source data/test_audio
```

```bash
python -m call_analytics transcribe
```

**All commands** (`python -m call_analytics <command> --help` for options):

| Command | Does |
|---|---|
| `ingest`, `status` | register recordings (safe to rerun); count calls per stage |
| `transcribe` | speech to text through the gateway |
| `redact`, `redaction-report` | remove personal details; recall on planted details |
| `analyse`, `analyse --reanalyse`, `classify` | analysis; redo it; redo scenarios only |
| `analysis-report` | compare with the fixtures' expected labels |
| `load-db`, `aggregates` | fill the database; print the dashboard numbers with call ids |
| `chat "question"`, `chat-eval`, `chat-eval --set heldout` | ask; score the router |
| `build-knowledge`, `export-knowledge` | draft training material; write markdown |
| `check-gateway` | keys are accepted and bad keys refused |
| `discover-scenarios` | not built yet |

**Dashboard, chat and knowledge pages**

```bash
streamlit run app/dashboard/dashboard.py
```

Opens on http://127.0.0.1:8502 (add `--server.port 8503` for another port). Chat is `?page=chat`, knowledge is
`?page=knowledge`, and the header links to both. The pages load nothing from the internet and listen on localhost only.

On the knowledge page, type a reviewer label, then approve or unapprove items. Export what is approved:

```bash
python -m call_analytics export-knowledge --status approved --format md
```

**Tests** (mocked speech and text models):

```bash
python -m pytest call_analytics/tests
```

The older scripts run from their own folders: `client/test_parser.py`, `app/test_highlight.py`,
`eval/test_evaluate.py`, `gateway/test_rate_limit.py`, `gateway/test_mock_llm.py`.

## 5. Design decisions and safety rules

- **Local only.** Every speech and text call goes through the local LiteLLM gateway. No cloud APIs.
- **No agent identity.** No agent names or ids in the analysis tables, and agents are never ranked or compared. The
  chat refuses such questions before any model call.
- **Redaction before analysis.** Unredacted text lives only in `data/restricted/raw`, and only the redaction step
  reads it.
- **Small-group rule.** Groups smaller than `aggregates.min_group_size` (5) show counts only, no percentage or average.
- **Origin separation.** Every call is `real`, `synthetic_text` or `synthetic_audio`, and numbers are never mixed
  without saying so. Any audio without a `.synthetic.json` marker next to it is treated as `real`.
- **Compliance gate.** No real customer recording is processed until compliance has confirmed in writing. **This is a
  team rule, not a check in the code:** anything put in `data/incoming` and ingested will be processed.
- **Verified evidence only.** A quote is shown only if it was found in the transcript, and what is shown is the whole
  redacted line read from the database by segment id (cut after about 200 characters).
- **Chat cannot run SQL.** The model picks one of a fixed set of functions on a read-only database. No function
  returns a customer or agent identifier. An answer with a number not in the data is replaced by a plain summary.
- **Knowledge is reviewed.** Items start as drafts with their source calls. Approval needs a reviewer label and is
  recorded in an insert-only log.
- **Safe errors.** Error messages and logs pass through one sanitiser so call text does not leak into them.

## 6. Known limits

- **The models are mocks.** Their output is well formed but not accurate, so no accuracy figure means anything yet.
- **The mock finds one problem per call** and uses a small set of stock descriptions and steps.
- **The mock chat router is rule-based.** It gets 20 of 20 on the questions it was written for and 5 of 10 on the
  held-out set. Only a real model run says how good routing is.
- **The refusal check is a regex backstop.** New phrasings can get past it. The stronger protection is that no
  function returns agent or customer identity.
- **No login.** Anyone who can open the page can approve, under any label they type. Real access control comes at
  deployment.
- **Redaction will miss some details**, especially names said in unusual ways. It has only been measured on synthetic
  calls. Place names on their own are kept by default.
- **Placeholders:** scenarios, hotwords, product names, key limits and the agent channel.
- **Not built:** SharePoint source, scenario discovery, scale testing.

## 7. Checklist: first real recordings

Do this only after the GPU models are serving, or the results will be mock text.

- [ ] Written compliance confirmation received. Ask about place names (`redaction.redact_place_names`) at the same time.
- [ ] `channels.agent_channel` confirmed with the business, then `channels.confirmed: true`.
- [ ] Product names and terms updated in `redaction.keep_terms` and `config/hotwords.txt`.
- [ ] Fresh manifest and databases. Move the demo run out of the way, inside `data/` so it stays git-ignored:
      `mkdir -p data/demo_backup && mv data/manifest.sqlite data/analytics.sqlite data/knowledge.sqlite data/restricted data/transcripts data/analysis data/demo_backup/`
- [ ] Real keys: a new random master key, new batch and chat keys, no example values.
- [ ] Gateway aliases point at the real local models, and the `model_info` mock label is removed.
- [ ] Real recordings go only in `data/incoming/`. Never in `samples/`, never committed.
- [ ] Run on 10 calls: `ingest --limit 10`, `transcribe`, `redact`.
- [ ] Before analysing, check redaction by hand on **every** one of those calls: read `data/transcripts` against the
      audio. Fix the rules and repeat if anything personal is left.
- [ ] `analyse`, `load-db`, then spot-check the dashboard and the evidence lines.
- [ ] Only then scale up.

## 8. Checklist: GPU

- [ ] Serve the speech model (`serving/README.md`) and point `vibevoice-asr` at it.
- [ ] Serve a local text model with structured output and point `call-analytics-llm` and `call-analytics-chat-llm` at it.
- [ ] Measure ASR throughput (audio seconds per wall clock second, VRAM, cold start) and record it in `docs/runbook.md`.
      Then set `asr.workers` and the key limits from it.
- [ ] Word error rate on a few reference clips with `eval/evaluate.py` (it also gives cpWER, DER and RTF).
- [ ] Rerun `chat-eval` and `chat-eval --set heldout` on the real model.
- [ ] Hand-label 50 to 100 calls and measure classification accuracy (scenario, severity, outcome).
- [ ] Scenario discovery on 200 or more calls (`discover-scenarios` still has to be built), then update
      `config/scenarios.yaml` and run `classify`.
- [ ] Scale test with 1,000 calls: run time, failures, rate limit waits, dashboard speed.
