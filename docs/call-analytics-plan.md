# Call Analytics Extension: Plan

Status: approved 2026-12-16 with the changes in section 0. M1 done and committed. M2a done and committed. M2b, M3, M4 and M5 done and committed. M6 done and committed. M7 done (2026-12-16), waiting for review.
Branch: `feat/call-analytics` (from `origin/main` at `6825361`).
Brief: [call-analytics-brief.md](call-analytics-brief.md).

## 0. Review decisions (2026-12-16)

1. **Scale is to be measured.** vLLM processes each file in one pass and batches concurrent requests, so throughput
   on a GPU cannot be inferred from the mock. New config switch `transcription_mode: per_channel | mono_mix`
   (default `per_channel`); `mono_mix` sends one mixed file and halves ASR work if needed later.
2. **One batch key, not one per stage.** One dedicated key for all call_analytics jobs, with its own higher limits
   set in the gateway config. Existing demo keys and defaults unchanged.
3. **Gateway folder may be changed** (`gateway/mock_backend.py`, new `gateway/mock_llm.py`). New modes are opt-in
   and off by default; every change to `gateway/` is listed in the milestone summary.
4. **Hold time:** from `[Music]` tags when present, else periods where both channels are silent for more than
   10 s (`hold.silence_threshold_s` in config). The method used is recorded in `stats.hold_method`
   (`music_tags`, `both_silent` or `none`).
5. **Two LLM calls per recording.** `scenario` is removed from the M4 extraction schema; M5 adds it.
6. **pytest** for the new package; existing test scripts unchanged.
7. **Order:** the synthetic fixtures are built first in M2 (M2a), before stereo transcription (M2b), so M3 to M7
   can be developed against them.

## 1. What exists today (checked in the repo)

| Brief says | Where it lives | How it runs | Notes |
|---|---|---|---|
| VibeVoice-ASR on vLLM, mock for now | `serving/start_vllm.sh` (real), `gateway/mock_backend.py` (mock, port 8001) | `python gateway/mock_backend.py` | Mock returns the real VibeVoice format (one JSON array, `Start time`, `End time`, `Speaker ID`, `Content`) with 5 fixed meeting lines, stretched to the audio length. Hotwords are echoed into the text. |
| LiteLLM gateway, keys, 30 RPM limiter | `gateway/litellm_config.yaml`, `gateway/rate_limit.py`, `gateway/create_key.py` | `litellm --config gateway/litellm_config.yaml --port 4000 --num_workers 1` | Own sliding-window hook: 30 RPM **and 30k TPM** per key. Per-key limits need Postgres + virtual keys; without a DB everyone shares the master key's budget. Only one model is configured: `vibevoice-asr`. |
| Demo web app | `app/streamlit_app.py`, `app/brand.css`, `app/highlight.py`, `.streamlit/config.toml` | `streamlit run app/streamlit_app.py` or `./run_ui.command` | Single page, Streamlit 1.47. Upload, hotwords, streaming segments, stats card, JSON/SRT/VTT/TXT export (`client/exports.py`). |
| Repetition-loop recovery | `client/transcribe.py` (`segments_with_recovery`) | used by `transcribe()` / `transcribe_bytes()` | Reusable as is: I will call `transcribe_bytes()` per channel. |
| Evaluation tool | `eval/evaluate.py` | `python eval/evaluate.py ...` | WER, cpWER, DER, RTF. |
| Output format | `schema.json` | | Client output is `{"speaker": "S1", "start", "end", "text"}`. The raw model output uses `Start time` / `End time` / `Speaker ID` / `Content`; the client converts it. |

**Tests** are plain assert scripts, one per folder, run from inside that folder:
`cd client && python3 test_parser.py` (same for `app/test_highlight.py`, `eval/test_evaluate.py`,
`gateway/test_rate_limit.py`). All four pass today on system Python 3.13.
pytest 8 is installed but not used. For the new package I will use **pytest** (`python3 -m pytest call_analytics/tests`), because fixtures and temp folders make the batch and DB tests much shorter. The existing scripts stay as they are.

**Environment found:** no `.venv` in the repo (the README and `run_ui.command` create one). System Python 3.13 has
PyYAML, jsonschema, spaCy 3.8 (only `en_core_web_sm`), pandas, altair, numpy. Missing: `presidio-analyzer`,
`presidio-anonymizer`, `soundfile` (a pip dry run shows Presidio installs on 3.13).

## 2. Conflicts and risks to decide on

1. **Throughput: to be measured.** 2,000 calls with two channels is about 270 to 530 hours of audio. How long
   that takes depends on how well vLLM batches concurrent requests on the real GPU, so it will be measured, not
   estimated from the mock. `transcription_mode: mono_mix` is the switch to halve ASR work if needed.
2. **Rate limits will throttle batches.** The gateway allows 30 requests and 30k tokens per minute per key. One
   analysis call is about 3k tokens (transcript plus schema plus output), so one key manages about 10 calls per
   minute. Decision: one batch key `call-analytics-batch` with its own higher limits, used by every call_analytics
   job; the client backs off on HTTP 429 using `Retry-After`. Demo keys keep 30 RPM / 30k TPM.
3. **No LLM is chosen or served.** The gateway has no text model. I will add a `call-analytics-llm` entry pointing
   at a new mock LLM. The real model name, endpoint and GPU (it competes with ASR for VRAM) are open.
4. **8 kHz telephone audio.** VibeVoice-ASR was not described as trained on 8 kHz telephony. The client will send
   each channel at a configurable rate (`asr.resample_hz`, default: keep the original). Accuracy on 8 kHz must be
   measured with `eval/evaluate.py` once a GPU exists.
5. **Non-speech tags (`[Music]`, `[Silence]`, `[Noise]`) are unverified.** I could not confirm from the repo that
   VibeVoice-ASR emits them, and the mock does not. I will make the tag list configurable, add an optional mock
   mode that emits `[Music]`, and compute hold time from whatever tags arrive.
6. **One channel can still produce several speaker IDs.** The model diarizes inside each channel, so crosstalk or
   echo can give `Speaker ID` 1 on the agent channel. Role always comes from the channel; the model's own ID is
   kept only as `model_speaker` for debugging.
7. **Scenario in two places.** Decided: two LLM calls. The M4 extraction schema has no `scenario`; M5 classifies
   and adds `scenario` to `analysis.json`.
8. **Guided choice through LiteLLM.** The gateway sets `drop_params: true`, which may drop vLLM-only params like
   `guided_choice`. To avoid that, both steps use the standard `response_format: {"type": "json_schema"}`; the
   scenario is a JSON schema `enum` in shuffled order, which vLLM enforces the same way. To be confirmed on the real
   stack.
9. **Transcript schema versus `schema.json`.** The brief's transcript uses integer speaker IDs with roles; the
   existing contract uses `S1`, `S2`. I will not touch `schema.json` (team rule) and add a separate
   `call_analytics/schemas/transcript.schema.json`.
10. **Web fonts.** `.streamlit/config.toml` loads Google Sans from `fonts.googleapis.com`. That is not a model call,
    but the dashboard will show call content, so you may want the font bundled locally. Not changed unless you say so.
11. **spaCy model.** Presidio works best with `en_core_web_lg` (about 560 MB download, once). Only `en_core_web_sm`
    is installed. The model name will be a config value; tests use the small model.

## 3. Design overview

```
data/incoming/*.wav ─► ingest ─► transcribe (2 channels via gateway) ─► redact ─► analyse ─► classify ─► load DB ─► dashboard
                       │          data/restricted/raw/<id>.json         data/transcripts/<id>.json   data/analysis/<id>.json
                       └──────── SQLite manifest (status per file) ─────────────────────────────────────────────────┘
```

- New Python package `call_analytics/` at the repo root, run as `python -m call_analytics <command>`.
- Every stage is a batch command that picks files by status from the manifest, so reruns skip finished work,
  retry `failed` files and can be stopped at any time. `--limit N` and `--workers N` on every stage.
- All settings in `config/call_analytics.yaml`; scenarios and severity in their own YAML files the business edits.
- ASR and LLM both go through the gateway (`base_url` + `api_key` + model name from config). Swapping mocks for real
  models is a config change only.
- Data folders (`data/`) are git-ignored. `data/restricted/` holds raw (unredacted) transcripts; nothing after
  redaction reads from it.
- No agent names or IDs anywhere in analysis tables, and no per-agent views.

### Config files (new)

`config/call_analytics.yaml` (paths, gateway, models, channel mapping, hotwords, retries, workers):
```yaml
paths: { data_dir: data, incoming: data/incoming, raw_dir: data/restricted/raw, ... }
gateway: { base_url: http://localhost:4000/v1, api_key_env: CALL_ANALYTICS_API_KEY }   # the batch key
asr: { model: vibevoice-asr, transcription_mode: per_channel, resample_hz: null, hotwords_file: config/hotwords.txt, hotwords_version: v1 }
hold: { silence_threshold_s: 10 }
channels: { agent_channel: 0, confirmed: false }   # warning logged while confirmed is false
non_speech_tags: ["[Music]", "[Silence]", "[Noise]"]
hold_tags: ["[Music]"]
llm: { model: call-analytics-llm, max_attempts: 5, temperature: 0.0, temperature_step: 0.1 }
redaction: { nlp_model: en_core_web_lg, entities: [...], custom_patterns: { ACCOUNT_ID: ..., ORDER_ID: ..., TICKET_ID: ... } }
```
plus `config/hotwords.txt`, `config/scenarios.yaml`, `config/severity.yaml`.

## 4. Files per milestone

Every milestone ends with passing tests (new and the four existing scripts), a short summary, and a stop for review.

### M1: Ingest from a local folder
Add:
- `call_analytics/__init__.py`, `__main__.py` (argparse CLI: `ingest`, later `transcribe`, `redact`, `analyse`, `classify`, `load-db`, `run`, `status`)
- `call_analytics/config.py`: loads and validates the YAML, resolves paths, warns when `channels.confirmed` is false
- `call_analytics/sources.py`: `RecordingSource` interface (`list_items()`, `fetch(item, dest)`), `LocalFolderSource`,
  `SharePointSource` stub with the TODO (app registration with `Lists.SelectedOperations.Selected`, `driveItem`
  delta query, `deltaLink` stored between runs)
- `call_analytics/manifest.py`: SQLite `manifest` table (file_id, file_name, sha256, size, status, error,
  created_at, updated_at, plus stage timestamps); status moves `new` > `transcribed` > `redacted` > `analysed`,
  any stage can set `failed` with the stage name, reruns retry failed items from that stage. File id is the sha256,
  so a renamed copy is not processed twice.
- `config/call_analytics.yaml`, `config/hotwords.txt`
- `call_analytics/tests/test_sources.py`, `test_manifest.py`, `conftest.py`
Change: `.gitignore` (add `data/`), `requirements.txt` (PyYAML, jsonschema, pytest), README (short section).

### M2a: Synthetic fixtures (first)
Add:
- `call_analytics/schemas/transcript.schema.json` (section 7 of the brief, plus `stats.hold_method`)
- `fixtures/transcripts/*.json`: 12 hand-written synthetic calls, `"synthetic": true`, covering billing dispute,
  double charge, delivery delay, login problem, refund status, plan change, cancellation, technical fault and
  repeats with different outcomes (resolved, escalated, angry customer). They include fake names, phone and
  account numbers (some spoken as words) so redaction has something to find.
- `--from-fixtures` flag: registers fixtures in the manifest as already transcribed so later stages run on them
- `call_analytics/tests/test_fixtures.py` (every fixture validates, ids unique, all synthetic)
- Built: dialogues are hand-written in `fixtures/dialogues.yaml` (with the expected scenario, outcome and
  severity per call, kept out of the transcripts); `python3 fixtures/build_fixtures.py` adds timing and stats
  and writes the JSON. Shared code: `call_analytics/stats.py` (talk and hold time), `call_analytics/schemas/`
  (schema plus consistency checks). Both are reused in M2b.

### M2b: Stereo transcription
Add:
- `call_analytics/audio.py`: read stereo file, split into two mono WAVs in memory (numpy + soundfile), optional
  resample, reject files that are not 2-channel with a clear error
- `call_analytics/transcribe_calls.py`: `per_channel` mode calls the existing `client/transcribe.transcribe_bytes()`
  once per channel (keeps hotwords and loop recovery), maps channel to role, tags non-speech segments
  (`speaker: null`), merges by start time; `mono_mix` mode sends one mixed file and keeps the model's speaker IDs
  with `role_source: "model"` and role `unknown`. Computes `agent_talk_s`, `customer_talk_s` and hold time
  (`[Music]` tags, else both channels silent over the threshold, measured from the audio; `hold_method` recorded).
  Writes raw transcript JSON to `data/restricted/raw/`; HTTP 429 back-off
- Batch key: `gateway/rate_limit.py` gets optional per-alias limits read from `gateway/key_limits.yaml`
  (`call-analytics-batch`: higher rpm/tpm); keys without an entry behave exactly as today.
  `gateway/create_key.py` gets `--models` so one key covers ASR and LLM. `.env.example` gets
  `CALL_ANALYTICS_API_KEY`.
  Built early, with M4 (2026-12-16), since M4 is the first stage that calls the gateway. Checked against the real
  gateway with Postgres: the alias limit applies instead of the key's own, a demo key keeps its 30/30k and cannot
  call `call-analytics-llm`. `call_analytics` reads only `CALL_ANALYTICS_API_KEY`, refuses the demo key and warns
  when it is the master key.
- `fixtures/audio/make_stereo.py`: builds a short synthetic stereo WAV (tones and silence) for tests; no real audio
- Tests: `test_audio.py`, `test_transcribe_calls.py` (ASR mocked, both modes, both hold methods)
Change: `gateway/mock_backend.py`: opt-in `MOCK_TAGS=1` that adds a `[Music]` segment. Off by default.
- Built (2026-12-16): as above, plus:
  - Hold fallback: speech periods are measured from the audio energy of both channels (`hold.silence_dbfs`,
    30 ms frames) and passed to `stats.hold_time`, so the result does not depend on ASR timing.
  - A channel that is silent throughout (`asr.silent_channel_dbfs`) is not sent to the ASR model.
  - Origin: the manifest and transcripts record `origin` = `real`, `synthetic_text` (fixtures) or
    `synthetic_audio`. `make_stereo.py` writes `<file>.synthetic.json` next to each test file; ingest marks those
    recordings `synthetic_audio`. `status` shows the counts; old manifests get the column on open.
  - Test audio: `fixtures/audio/make_stereo.py` builds 4 files from the demo clips in `samples/` into
    `data/test_audio/` (git-ignored, not committed): team meeting on the agent channel with a silent customer
    channel; a two-party call with a 15 s hold and 3 s of silence at each end (each clip trimmed of its own
    quiet); the same at 8 kHz; a mono file. Unit tests use generated tones.
  - Hold counts only gaps between the first and last speech of the call; leading and trailing silence is not hold.
  - No customer speech (customer channel silent, or no customer lines) or unknown roles (`mono_mix`): the
    extraction prompt and schema leave out sentiment, `sentiment` is stored as null, `meta.speech` is
    `no_customer_speech` or `roles_unknown` and is also a flag; no sentiment quote flags. These calls count in
    totals; `analysis-report` (and M6 averages) leave them out of mood and sentiment.
  - Batch key proof: `check-gateway` asks the gateway who the configured key is (`/key/info`: alias
    `call-analytics-batch`, both models) and sends one request with an invalid key (refused, 401). After a run,
    the gateway's spend log (`"LiteLLM_SpendLogs"` joined with `"LiteLLM_VerificationToken"`) shows every request
    under `call-analytics-batch`. It is written in batches about once a minute and `startTime` is UTC; an earlier
    check compared it with local time (IST) and wrongly found nothing.
  - Not done: `MOCK_TAGS=1` in `gateway/mock_backend.py`. The `[Music]` path is covered by unit tests with a fake
    ASR instead, so the gateway folder is unchanged in M2b.
  - End to end through the gateway with the batch key and the mock ASR (`ingest`, `transcribe`, `redact`, `analyse`
    with classification, `classify`): 3 stereo files transcribed, redacted, analysed; the mono file failed in
    `per_channel` with the intended message and went through in `mono_mix`. Hold time 15.0 s (`both_silent`) on
    the hold files at 16 and 8 kHz. Limits seen: the mock ASR ignores the audio and returns its fixed meeting script
    for each channel stretched over the whole file, so text and talk times are meaningless until the real model.

### M3: Redaction
Add:
- `call_analytics/redact.py`: one Presidio `AnalyzerEngine` + `AnonymizerEngine` per batch; replace findings with
  `<ENTITY_TYPE>`; custom regex recognisers for `ACCOUNT_ID`, `ORDER_ID`, `TICKET_ID` from config; a spoken-number
  recogniser that finds runs of number words ("four five one two", "double seven") and redacts them as the
  matching ID type or `NUMBER_SEQUENCE`; counts per entity type into `redactions`; writes the redacted transcript
  to `data/transcripts/` and never copies raw text forward
- Tests: `test_redact.py` (names, phones, emails, account and order numbers, spoken digits, counts, raw text
  absent from output). Uses `en_core_web_sm` so tests run without the large model.
Change: `requirements.txt` (presidio-analyzer, presidio-anonymizer).
- Built: `call_analytics/redact.py` (Presidio plus config patterns and spoken numbers; overlapping findings merged
  so nothing leaks), `call_analytics/redaction_eval.py` and `fixtures/pii_labels.yaml` (every planted detail),
  commands `redact` and `redaction-report`. All recogniser patterns are in `config/call_analytics.yaml`.

### M4: Per-call analysis
Add:
- `call_analytics/schemas/analysis.schema.json` (section 7 without `scenario`; enums for outcome and severity filled from config at load)
- `call_analytics/llm.py`: OpenAI client to the gateway, `response_format` JSON schema, validation, up to 5 attempts
  with temperature +0.1 each, 429 back-off
- `call_analytics/analyse.py`: builds the prompt from the redacted transcript (segments with times and roles),
  checks every evidence quote appears in the transcript (exact match, and a second check ignoring case and spacing),
  stores `quote_found` per quote and a `flags` list, writes `data/analysis/<id>.json`; `--reanalyse` reruns without
  re-transcribing
- `gateway/mock_llm.py`: OpenAI-compatible mock text model (port 8002) that reads the transcript in the prompt and
  returns schema-valid, plausible output using keyword rules (scenario words, outcome phrases, quotes copied from
  real customer lines). Optional `MOCK_LLM_BAD=1` returns invalid JSON first to exercise retries.
- Tests: `test_llm.py` (retry ladder, failure after 5), `test_analyse.py` (quote checks, file output), `test_mock_llm.py`
Change: `gateway/litellm_config.yaml` (add the `call-analytics-llm` model pointing at port 8002), `run_ui.command`
(also start the mock LLM).
- Built: `prompts.py` puts the field definitions, outcome definitions and the severity rubric from
  `config/severity.yaml` (word for word, with its version) into the prompt, then the redacted transcript as
  `[start] ROLE: text` lines. `analyse.py` refuses any transcript without a redaction label, and checks every quote
  (problems, steps, sentiment) against the redacted text: `exact`, `normalised` (case, spacing, punctuation, curly
  quotes), `wrong_speaker` (a sentiment quote from an agent line) or `not_found`, plus the claimed start time within
  2 s. Each failure becomes a flag, as does a call reason outside 15 to 20 words. `llm.py` treats an empty gateway
  reply as a failed attempt; HTTP 429 waits for Retry-After without using an attempt. `analyse --reanalyse` requeues
  analysed calls (`Manifest.requeue`). `analysis-report` (`analysis_eval.py`) scores outcome, worst severity and
  mood (lowest customer score: -2 angry, -1 frustrated or anxious, 0 calm, +1/+2 positive) against
  `fixtures/dialogues.yaml`; only this command reads the expected labels. The mock LLM reads no files.
  `run_ui.command` is not changed yet (deferred to M7, when the dashboard needs it).

### M5: Scenarios and severity
Add:
- `config/scenarios.yaml` (11 placeholder scenarios with a one-line description each, `Other` last),
  `config/severity.yaml` (4 placeholder levels with the rubric text, fed into the analysis prompt)
- `call_analytics/classify.py`: one call per transcript, scenario as a shuffled `enum` (seeded by call id, so runs
  are repeatable), writes into `analysis.json`; `report` prints the share of calls in `Other`
- `call_analytics/discover.py`: `discover_scenarios` stub with the TnT-LLM docstring (20-word summaries, taxonomy
  built and revised over batches of 200, review pass, about 10 labels); exits with "needs 200+ real calls"
- Tests: `test_classify.py` (only allowed labels, shuffle is per call and repeatable, Other share)
- Built: the scenario call runs inside `analyse`, right after extraction, on the same redacted transcript. The
  named options are shuffled per call (seed from the call id) and `Other` stays last as the fallback; the answer is
  an `enum` in the JSON schema, validated and retried like extraction. `scenario` is stored after `call_reason`,
  with the list version, option order and attempts in `meta.scenario`. `classify` reclassifies analysed calls
  without re-extracting (after a list change); a failed reclassification keeps the old scenario. If the scenario
  call fails on a call's first run, the extraction is kept and the scenario is stored as `Unclassified` (set in
  `config/scenarios.yaml`, never offered to the model), counted apart from `Other`; `classify` retries it.
  `analysis-report` adds scenario accuracy, the share of calls in `Other` (over all analysis files), and a check
  that the list covers every expected scenario in `fixtures/dialogues.yaml` (it does: 10 used of 11 names). The
  severity rubric was already wired in M4. `discover-scenarios` prints that it needs 200+ real calls.
  Note: run with the batch key. With the master key the two prompts per call go over the default 30k tokens
  per minute and the client waits on 429s (seen on the 12 fixtures: 61 s instead of under 1 s).

### M6: Database and aggregates
Add:
- `call_analytics/db.py`: SQLite schema `calls`, `segments`, `call_analysis`, `scenarios`, `problems`, `evidence`
  (no agent columns), idempotent loader (`load-db` replaces a call's rows), aggregate queries: calls by scenario,
  severity mix per scenario, resolution rate per scenario, average sentiment change per scenario, average hold time,
  plus a drill-down query (call ids behind any bar)
- Tests: `test_db.py` (load all 12 fixtures through mock analysis, check aggregates by hand, reload is idempotent,
  no column name contains "agent_name" or "agent_id")
- Built (2026-12-16): `data/analytics.sqlite` (`paths.analytics_db`), loaded only from the analysis files and the
  redacted transcripts. `load-db` replaces each call's rows and removes calls whose analysis file is gone.
  - `calls.origin` (`real`, `synthetic_text`, `synthetic_audio`) for the dashboard filter; every aggregate takes
    an origin filter.
  - No agent identifiers and no file names or hashes (a real file name can hold a name); calls are known by
    call_id only. Call ids are random (`call_` + 16 random hex characters, set at ingest), never derived from
    the file name or contents; which file an id belongs to is stored only in the manifest under `data/`, which
    finds duplicates by SHA-256. Fixtures keep their `syn_NNN` ids. `agent_behaviours` are stored per call and only ever counted across calls.
  - Aggregates (`db.py`): summary cards (calls analysed, share resolved on the call, average sentiment change,
    share with a Critical problem, average hold time), calls by scenario, severity mix per scenario (each call
    once, by its worst problem), resolution rate per scenario, sentiment start, end and change per scenario,
    hold time overall and per scenario. Every row carries the call ids behind it; `drill_down` lists the calls
    for any scenario, severity and outcome.
  - Small groups (`aggregates.min_group_size`, default 5): every percentage and average carries its `n`; below
    the threshold only counts and call ids are returned (`small_group: true`).
  - Resolution rate: defined once, in `aggregates.RESOLUTION_DEFINITION` (shown by `aggregates` and the
    dashboard). Resolved on the call / analysed calls with customer speech; escalated, callback promised,
    unresolved and unrecognised outcomes are in the denominator only; `no_customer_speech` calls are in neither;
    `roles_unknown` calls are included.
  - Backend: each analysis file records the model behind the gateway alias (asked from `/model/info`, never
    taken from config; `unknown` if it cannot be read). Stored in `call_analysis.backend`, filterable
    (`aggregates --backend`), and every result row lists the `backends` in it. Query code is in
    `aggregates.py`; `db.py` holds the schema and loading.
  - Calls without sentiment (`no_customer_speech`, `roles_unknown`) count in every total and are left out of
    sentiment averages; their ids are listed as `excluded_call_ids`.
  - Commands: `load-db`; `aggregates` (tables, `--json` with every call id, `--origin`, and drill-down with
    `--scenario`, `--severity`, `--outcome`).

### M7: Dashboard
Add:
- `app/pages/1_Call_analytics.py`: cards (calls analysed, share resolved on call, average sentiment change, share
  Critical, average hold time), four Altair charts (calls by scenario, severity mix, resolution rate, sentiment
  start versus end), bar click opens the call list (Streamlit `on_select`), call view shows the redacted transcript
  with evidence quotes highlighted; "Synthetic data" banner when any loaded call has `synthetic: true`
- `app/analytics_view.py`: HTML helpers (escaped text, quote highlighting) reusing `brand.css` classes
- Tests: `app/test_analytics_view.py`
Change: rename nothing. Streamlit turns `app/pages/` into a page list; `streamlit_app.py` stays the first page, so
the existing demo is unchanged. Small additions to `brand.css` for cards and the banner.

## 5. How I will check each milestone

- New: `python3 -m pytest call_analytics/tests app/test_analytics_view.py`
- Existing: the four assert scripts, unchanged.
- End to end with mocks: `python -m call_analytics run --from-fixtures` then the dashboard in the browser.
- M2 also end to end through the gateway (mock ASR on 8001, LiteLLM on 4000) with the synthetic stereo WAV.

## 6. Questions for you

Plan questions: answered in section 0.

Open questions (need an answer from the business before real calls are processed):
1. **City names (compliance).** Is a city or place name on its own ("stuck at the Leeds depot") personal data?
   Today it is kept (`redaction.redact_place_names: false`), because delivery and fault analysis needs it and
   a city alone rarely identifies a person. Towns inside a full street address are always removed. Compliance to
   confirm; switching to `true` removes every place name Presidio finds.
2. **Severity rubric.** `config/severity.yaml` is the brief's placeholder (`version: v1-placeholder`).
3. **Product names.** `redaction.keep_terms` is a placeholder list; it needs the real plan and product catalogue.
- Built (2026-12-16): `app/dashboard/dashboard.py`, a separate app from the demo, reading only `data/analytics.sqlite`
  (opened read-only). Numbers come from `aggregates.py`; `call_analytics/dashboard_data.py` picks filters and
  labels, and computes no totals, averages or rates.
  - One origin at a time (default real if any, else the origin with the most calls), plus a scenario filter.
  - Warning banner "Synthetic data, mock model: numbers are not meaningful" when the origin is not real, or
    any transcription or analysis backend is mock or unknown.
  - Transcription backend: `transcribe` asks the gateway what is behind the ASR alias and stores it as
    `processing.asr_backend`, then `calls.asr_backend` (`aggregates --asr-backend`). The mock ASR serves the
    real model's name, so `gateway/litellm_config.yaml` labels it (`model_info.backend: mock-vibevoice`);
    remove that label when pointing at the real vLLM. Hand-written fixtures are `fixture`.
  - `aggregates` prints a warning when origins are mixed and `--origin` was not given.
  - Presentation mode (`dashboard.presentation_mode`, default true): no sidebar, banner or "Showing" line; one
    origin, `dashboard.default_origin` (default synthetic_text); scenario dropdown beside the title; the data
    details and the warning are in a closed "About this data" panel at the bottom; `dashboard.show_demo_tag`
    (default false) adds a "Demo data" pill for synthetic data or a mock or unknown model. With
    presentation_mode false the page is as described above.
  - Dashboard volume: 90 generated calls (`build_fixtures.py --generate-bulk`, written into `dialogues.yaml`
    with `bulk: true`, transcripts in `fixtures/transcripts/bulk/`), loaded by `ingest --from-fixtures` with the
    12 hand-written ones. They are templated, so they are for filling the dashboard, not for judging accuracy;
    the mock LLM never reads them or their labels.
  - Loads nothing from the internet: system fonts, local images, and `app/dashboard/.streamlit/config.toml`
    (bundled theme font, 127.0.0.1 only, no usage statistics), which applies to the dashboard alone.
  - Five cards; calls, severity mix, resolution rate, sentiment change and hold time per scenario; `n` on every
    bar; counts only below `min_group_size`; each chart has a table with its call ids.
  - Drill-down by scenario, worst severity and outcome: summary, problems and redacted evidence quotes.
    Model text is shown with `st.text` only. Calls left out of sentiment are listed separately.
  - Colours: severity is one blue, darkest for Critical, fixed by severity rank; single series are blue;
    sentiment that got worse is red. Checked with a colour-blindness validator.
  - Run: `.venv/bin/streamlit run app/dashboard/dashboard.py` (serves http://127.0.0.1:8502)
  - Tests: `test_dashboard.py` (loading, filters, labels, and headless `AppTest` runs with synthetic, empty and
    missing databases).

## Errors and logs carry no transcript text
`call_analytics/safe.py` is the one place that decides what an error or a log line may say. An error is
stored (`manifest.error`) and logged as its type plus a short fixed message: for example
`BadRequestError: gateway returned HTTP 400` or `LLMError: no valid answer after 5 attempts ...`. Quoted values,
model replies, request bodies and gateway error bodies (which can echo the redacted transcript) are never kept.
Errors from our own code (`SafeError`, `LLMError`, `AudioError`) keep their message, which is written in fixed
words. Anything else is stored as `details withheld`. At `-v`, a stack trace shows frames only. Each stage logs
one INFO line: `stage=<name> done=N failed=N skipped=N seconds=S` (transcribe, redact, analyse, load-db).

## Segment ids
Every segment in a call analytics transcript has an optional integer `id` (0, 1, 2... in time order), written by
`transcribe_calls.py` and `build_fixtures.py` after the segments are merged and sorted. The validator requires
that, when present, ids are on all segments and equal the position. Redaction keeps them. `segments.idx` in the
analytics database is this id (position, for older files without ids). The public reference to a segment is the
call id plus the segment id. The demo's `schema.json` is not affected; the id field is only in
`call_analytics/schemas/transcript.schema.json` and is optional.

## Evidence points at a segment
Each evidence row in `analytics.sqlite` (schema version 4) has `verified`, `segment_id`, `segment_start` and
`segment_end`, filled where the quote is matched against the redacted transcript (`analyse.check_evidence`). The
reference to the exact moment is call id plus segment id. A quote that was not found, or was found only in the
wrong speaker's line, has `verified = 0` and no segment. `aggregates.call_detail` is the one place evidence is
read: for an unverified row it returns no quote and no segment, and the dashboard shows "not verified" instead.
Rebuild after upgrading with `analyse --reanalyse` then `load-db`.

## Problem-level counts
`aggregates.problem_counts()` counts problems (rows of the `problems` table) per scenario, per severity and per
scenario and severity, with `n_problems` and `n_calls` side by side and the call ids behind each row. It is
separate from the call-level aggregates, whose `calls` count each call once (the severity mix uses the worst
problem). `n_problems >= n_calls`; across severities `n_calls` overlap because a call can have problems of two
severities. Counts only, so `min_group_size` hides nothing; `small` marks groups below it. It is in `all_aggregates`
under `problem_counts`.

## Failed recordings
The manifest keeps, per failed recording, the stage (`failed_stage`), the retry count (`attempts`, which goes up
by one each time the stage fails again) and the error, already reduced to a type and fixed message (see "Errors
and logs"). There is no history: a success clears the error. `status` lists them (call id, stage, attempts, error
cut short) and its total includes them. `load-db` leaves a failed recording out of the database even if an older
run left an analysis file for it, reports how many failed (`failed` in its summary and its stage log line), and
stores the count per stage in the `failed_recordings` table. The dashboard shows it under "About this data"
(and as a caption when presentation mode is off). Errors stored before the sanitiser existed are not rewritten.

## Chat alias and chat key
The chat uses its own gateway alias, `call-analytics-chat-llm` (config `chat.model`), separate from
`call-analytics-llm` (`llm.model`); both point at the mock text model for now. Its key, alias `call-analytics-chat`,
is created with `python gateway/create_key.py --alias call-analytics-chat`, may use only the chat alias, and has
placeholder limits (60 requests and 200k tokens a minute, `gateway/key_limits.yaml`, to confirm). The batch key
keeps its models (`vibevoice-asr`, `call-analytics-llm`). `llm.chat_key()` reads only
`CALL_ANALYTICS_CHAT_API_KEY` and refuses the demo, master and batch keys; a missing key is an error, never a
fallback. `check-gateway` also checks the chat key when it is set: right alias, only the chat model, and the
gateway refuses it for the batch text model and for ASR.

## M8: the chat
A question goes through four plain steps. (1) A refusal check, written as rules, runs before any model call or
query: it refuses ranking, scoring, comparing or identifying agents, and looking up or identifying customers.
(2) The route step: the chat model (`chat.model`) picks one of ten fixed query functions and its arguments, as
structured output. It never writes SQL. (3) The function runs over the analytics database opened read-only
(`call_analytics/chat_tools.py`); arguments are checked against allowed values, limits are clamped, groups below
`aggregates.min_group_size` give counts only. (4) The answer step writes the answer from the returned data. Text
that came from transcripts goes into delimited QUOTED TEXT blocks with an instruction to treat it as quoted
material, never as instructions. The code then checks the answer (no call id the data did not contain, no links)
and adds n and the call ids itself.

- **Functions:** `count_calls`, `calls_by_scenario`, `severity_mix`, `resolution_rate`, `sentiment_change`,
  `hold_time`, `top_problems`, `list_calls`, `get_call_summary`, `search_segments`. Each returns its data, `n` and
  the call ids behind it. The origin is pinned (the dashboard's `dashboard.default_origin`; the CLI's `--origin`).
- **Search:** SQLite FTS5 over the redacted segments only (table `segments_fts`, built by `load-db`, schema
  version 4 databases need one `load-db` to get it). The user's words are cut into plain words, each quoted, and
  passed as one bound parameter, so no search operator can get through. The search sits behind the
  `SegmentSearch` interface, so a semantic search can replace the inside later. What the user typed to search for
  is never echoed back: the answer, the page and the logs show only its word count.
- **Evidence:** `list_calls` and `get_call_summary` return verified evidence with its segment id and time range.
  Unverified evidence is never returned. The Chat page links each cited call to that exact segment in the
  call view (`?call=<id>&seg=<n>`).
- **Logging:** function name, argument values and the number of call ids. Never transcript, question or answer text.
  Errors from the model or gateway go through `call_analytics/safe.py` like every other stage.
- **Key:** the chat key only (see "Chat alias and chat key"). Both steps use `call-analytics-chat-llm`.
- **Evaluation:** `fixtures/chat_questions.yaml` holds 20 questions (11 answerable, 3 refused, 3 the data cannot
  answer, 3 small group). Only `call_analytics/chat_eval.py` reads it. `python -m call_analytics chat-eval` scores
  the route step per category. The mock router is rule-based and was written with these questions in view, so its
  score shows the plumbing works, not how a real model will do. Rerun it on the GPU model.
- **Mock:** `gateway/mock_llm.py` has a keyword router and template answers for the two chat steps. It reads no
  fixtures or expected labels.
- **Held-out set:** `fixtures/chat_questions_heldout.yaml` has 10 questions written after the mock router was fixed
  (`chat-eval --set heldout`). The mock scores 2 of 7 answerable, 2 of 2 refused, 1 of 1 cannot-answer. The five
  misses are plain vocabulary gaps in the keyword router ("kind of call", "ended without a fix", "unhappy",
  "wait time", "usually end"). The file is for the real model.
- **Refusals:** the route step has a `refuse` option so the model can decline, and the plain rules stay as a
  backstop that runs first. Questions that start with "who", name an agent number, ask for a name, phone number or
  postcode, or look for one customer are refused. Plural, aggregate questions are not.
- **No identifiers:** every result is checked for identifier keys (agent, customer, caller, name, phone, email and
  so on) and refused if one appears; e-mail addresses and 7+ digit runs left in transcript text are removed. The
  database has no such columns. A call is identified only by its call id.

## M9: knowledge base and training material
Turns the analysed calls into reviewable material per scenario. It never scores, ranks or names an agent.

- **Storage:** tables `knowledge_items` (id, scenario, origin, kind, text, status, created_at, source_call_count) and
  `knowledge_sources` (item_id, call_id, segment_id), in `data/knowledge.sqlite` (`paths.knowledge_db`). It is a
  separate file on purpose: `load-db` rebuilds `analytics.sqlite`, and a reviewer's approvals must survive that.
  `origin` is an extra column so real and synthetic items never mix. Kinds: overview, typical_customer_phrases,
  common_problems, resolution_paths_that_worked, what_did_not_work, tips, practice_scenario, quiz_question.
- **Rules in the database itself:** status is `draft` or `approved`; inserts are always draft; only the status column
  can be updated (a trigger refuses any other change); sources cannot be edited; an item with no sources cannot be
  approved. `add_item` refuses an item without sources.
- **Build:** `python -m call_analytics build-knowledge [--scenario NAME] [--origin ...]`. Map step (no model): each
  call becomes its summary, problems, resolution steps, outcome and verified customer lines. Combine step: one
  request per scenario to `call-analytics-llm` with the batch key (never the chat key), structured output, retries as
  in analysis; a call id or quote reference that is not in the data makes the model try again. One scenario failing
  does not stop the others; errors go through the central sanitiser.
- **What is kept:** resolution paths cite only resolved calls, what did not work only escalated or unresolved calls.
  Items with quotation marks (outside typical phrases), redaction tags, e-mail or number-like text, agent numbers or
  names, or agent ranking words are dropped. Practice scenarios and quizzes may not copy a customer line or cite call
  ids. Quotes are never written by the model: it names a verified customer line by reference and the code copies the
  redacted text and its segment id from the database. Unverified lines are never offered.
- **Small groups:** a scenario with fewer calls than `aggregates.min_group_size` gets no items, only "not enough
  calls yet" with its count (CLI and page); the model is not asked.
- **Rebuilding:** drafts of the scenario are replaced; approved items stay, and kinds that already have an approved
  item are not regenerated.
- **Review:** dashboard page `?page=knowledge` (header link "Knowledge"): one card per scenario, items with their
  call links (segment links for quotes), status, Approve and Unapprove buttons. The buttons call
  `knowledge.set_status`, the only write path: a validated id and status, one UPDATE of the status column. There is
  no login, so anyone who can open the page can approve.
- **Export:** `python -m call_analytics export-knowledge --status approved --format md` writes one markdown file per
  scenario to `data/knowledge/` (git-ignored). Files it wrote earlier that no longer apply are removed (recognised by
  their first line); other files are left alone.

## Changes from the M8 and M9 review
- **outcome_mix(scenario):** an eleventh chat function: count per outcome, with n and call ids; below the minimum
  group size the shares are left out. The held-out question about how double charge calls end now expects it.
- **Product names in refusals:** the name rule is given `redaction.keep_terms`, the ASR hotwords (the product list)
  and the scenario and severity names, so "Compare Premium and Basic plans" is allowed and "Compare Sam and Priya"
  is refused. "Basic Plan" and "Premium Plan" were added to the placeholder keep list.
- **Approval log:** table `knowledge_approval_log` (item_id, action approve or unapprove, reviewer, at) in
  `data/knowledge.sqlite`. Triggers make it insert only and refuse a status change that has no log entry. The
  Knowledge page requires a reviewer label, kept for the session. The label is typed, not verified.
- **Quotes:** typical customer phrases and every displayed evidence quote are the whole redacted segment, read by
  segment id and cut at a word boundary after about 200 characters. Verification and the redaction tag drop are
  unchanged.
- **Mock wording:** mock problems are short descriptions and mock steps are imperative sentences.

