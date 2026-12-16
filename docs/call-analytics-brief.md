# Call Analytics Extension: Development Brief

You are extending an existing private audio transcription PoC into a tool that analyses customer care calls and supports team training. Read this whole brief, then explore the repo before writing any code.

## 1. What already exists (verify in the repo)

- VibeVoice-ASR served on vLLM, currently running against a **mock model** (no GPU yet), so transcripts are placeholder text.
- A LiteLLM gateway in front of it that handles API keys and a custom rate limiter (30 requests per minute per key).
- A demo web app: upload audio, hotwords, streaming segments, stats band, JSON / SRT / VTT export, branded UI.
- Automatic recovery for repetition loops, and an evaluation tool for accuracy and speed.
- The ASR output format is a JSON-like list of segments with `Start`, `End`, `Speaker`, `Content`.

Find where each of these lives, how they are run, and how tests are run. Reuse them; do not rebuild them.

## 2. Goal

Turn transcription into call analysis: pull recordings from a folder, transcribe them, remove personal data, save structured transcripts, then extract per-call insights, group calls into about 10 recurring customer scenarios, and show the results in a dashboard. Later phases add a chatbot, a knowledge structure and training material.

## 3. Decisions already made

- **Calls:** customer care calls.
- **Goal:** overall insights across calls. **Not** scoring individual agents. Do not store agent names or IDs in analysis tables, and never rank agents.
- **Audio:** stereo, agent and customer on separate channels. English only for now. Calls run 4 to 8 minutes and may get longer.
- **Everything runs locally.** No cloud APIs, no external calls, for any model (speech, redaction, LLM, embeddings).
- **Scale target:** batches of 1,000 to 2,000 calls later. Design every stage as a resumable batch job.

## 4. Still unknown (do not block on these; make them configurable)

- Which stereo channel is the agent and which is the customer. Make it a config value, default `agent_channel: 0`, and log a warning that it is unconfirmed.
- The severity levels and scenario list. Use the placeholders in section 7 from config files the business can edit later.
- SharePoint access. Build a local folder source now behind an interface; add Microsoft Graph later.
- GPU access. Everything must work end to end with the mock ASR and a mock LLM.
- Compliance approval. **Do not process any real customer recording.** Use only synthetic or existing test audio.

## 5. Ground rules

- Explore first, then write a short plan to `docs/call-analytics-plan.md` listing the files you will add or change, and stop for my review before coding.
- After that, work one milestone at a time. Finish each with passing tests and a short summary, then stop for review.
- Keep the existing demo app and its endpoints working. Add, don't break.
- Put settings in config files, not code: paths, channel mapping, hotwords, model names, endpoints, scenario list, severity rubric.
- All LLM and ASR calls go through the existing LiteLLM gateway, so swapping mock for real models is a config change.
- Write tests for each module. Mock the ASR and LLM in tests.
- Docs and comments: plain English, no em dashes.
- If something in the repo contradicts this brief, tell me rather than guessing.

## 6. Milestones

### M1: Ingest from a local folder
- A `RecordingSource` interface with a `LocalFolderSource` implementation. Leave a `SharePointSource` stub with a TODO describing the Graph approach (app registration with `Lists.SelectedOperations.Selected`, `driveItem` delta query, `deltaLink` saved between runs).
- A SQLite manifest table: file id, file name, sha256, size, status (`new`, `transcribed`, `redacted`, `analysed`, `failed`), error, timestamps. Reruns skip finished files and retry failed ones.
- CLI entry point, for example `python -m call_analytics ingest --source ./data/incoming`.

### M2: Stereo transcription
- Split each stereo file into two mono channels (agent, customer) using the channel mapping from config.
- Send each channel separately through the existing gateway with the hotwords list from config. Reuse the existing repetition-loop recovery.
- Merge both channel results into one timeline sorted by start time. Role comes from the channel, with `role_source: "channel"`.
- Keep non-speech tags such as `[Music]`, `[Silence]`, `[Noise]` as segments with `speaker: null`; compute hold time from `[Music]`.
- Write one transcript JSON per call (schema in section 7).
- **Synthetic fixtures:** because the mock ASR returns placeholder text, also create `fixtures/transcripts/` with 12 hand-written, clearly synthetic customer care transcripts in the same schema (billing dispute, double charge, delivery delay, login problem, refund status, plan change, cancellation request, technical fault, and a few repeats with different outcomes, some resolved, some escalated, some angry customers). Add a `--from-fixtures` flag so later stages can run on these. Mark every fixture `"synthetic": true`.

### M3: Redaction
- Use Microsoft Presidio (analyzer + anonymizer), loaded once per batch.
- Replace findings with entity type tags, for example `<PERSON>`, `<PHONE_NUMBER>`.
- Add custom recognisers for account, order and ticket numbers (patterns in config), and handle numbers spoken as words ("four five one two").
- Record redaction counts per entity type in the transcript JSON. Keep raw transcripts in a separate restricted folder; every later stage reads only redacted text.

### M4: Per-call analysis
- One LLM call per redacted transcript through the gateway, using JSON schema structured output (vLLM `response_format` / guided JSON). Schema in section 7.
- A mock LLM mode that returns schema-valid, plausible output derived from the fixture text, so the pipeline and dashboard can be built now.
- Validate every output against the schema; retry up to 5 times, raising temperature by 0.1 each time; mark the call failed after that.
- Verify every evidence quote appears word for word in the transcript; flag any that don't.
- Store the result as a separate `analysis.json` per call, so calls can be re-analysed without re-transcribing.

### M5: Scenarios and severity
- `config/scenarios.yaml` with the placeholder scenario list (section 7) plus `Other`. `config/severity.yaml` with the placeholder rubric.
- Classification step: the LLM picks exactly one scenario per call from the list (guided choice). Shuffle the option order per call.
- Report the share of calls in `Other`.
- Leave a `discover_scenarios` command stubbed with a docstring describing the TnT-LLM approach (summarise each call in about 20 words, build and revise a taxonomy over batches of 200, review pass, target about 10 labels). It will only be run once 200+ real calls exist.

### M6: Database and aggregates
- SQLite tables: `calls`, `segments`, `call_analysis`, `scenarios`, `problems`, `evidence`. No agent identifiers.
- Aggregate queries for the dashboard: calls by scenario, severity mix per scenario, resolution rate per scenario, average sentiment change per scenario, average hold time.

### M7: Dashboard
- Add pages to the existing demo app, reusing its brand styling.
- Cards: calls analysed, share resolved on the call, average sentiment change, share Critical, average hold time.
- Charts: calls by scenario, severity mix by scenario, resolution rate by scenario, sentiment start versus end by scenario.
- Every bar opens the list of calls behind it; every call opens its transcript with evidence quotes highlighted.
- Show a visible "synthetic data" banner whenever fixtures are in use.

**Not in scope yet:** real SharePoint connection, real recordings, the chatbot, training material, scenario discovery, GPU scale tests.

## 7. Schemas and placeholders

### Transcript JSON (one per call)
```json
{
  "call_id": "2026-12-14_0042",
  "synthetic": false,
  "source": { "type": "local_folder", "file_name": "call_0042.wav", "sha256": "..." },
  "audio": { "duration_s": 412.6, "channels": 2, "sample_rate_hz": 8000 },
  "processing": { "asr_model": "VibeVoice-ASR", "hotwords_version": "v1", "redaction": "presidio", "processed_at": "2026-12-15T10:02:00Z" },
  "speakers": [
    { "id": 0, "role": "agent", "role_source": "channel", "channel": 0 },
    { "id": 1, "role": "customer", "role_source": "channel", "channel": 1 }
  ],
  "segments": [
    { "start": 0.0, "end": 6.4, "speaker": 0, "text": "Thank you for calling, my name is <PERSON>." },
    { "start": 6.9, "end": 14.2, "speaker": 1, "text": "Hi, my card was charged twice for the same order." },
    { "start": 14.2, "end": 52.0, "speaker": null, "text": "[Music]" }
  ],
  "stats": { "hold_time_s": 37.8, "agent_talk_s": 180.2, "customer_talk_s": 150.4 },
  "redactions": { "PERSON": 2, "PHONE_NUMBER": 1, "ACCOUNT_ID": 1 }
}
```

### Analysis JSON (one per call, enforce as JSON schema)
```json
{
  "call_id": "2026-12-14_0042",
  "call_reason": "Customer was charged twice for one online order and wants a refund.",
  "scenario": "Billing dispute",
  "problems": [
    { "description": "Duplicate charge on one order", "severity": "Critical",
      "evidence": { "quote": "my card was charged twice", "start": 6.9 } }
  ],
  "resolution": {
    "steps": [ { "action": "Verified both charges", "evidence": { "quote": "...", "start": 61.0 } } ],
    "outcome": "resolved_on_call",
    "confirmed_with_customer": true
  },
  "agent_behaviours": {
    "verified_identity": true, "acknowledged_problem": true, "explained_cause": false,
    "set_expectations": true, "offered_alternative": false, "summarised_next_steps": true
  },
  "sentiment": {
    "start": { "score": -2, "evidence": "..." },
    "middle": { "score": -1, "evidence": "..." },
    "end": { "score": 1, "evidence": "..." }
  }
}
```
- `call_reason`: one sentence, 15 to 20 words, one reason only.
- `outcome`: one of `resolved_on_call`, `escalated`, `callback_promised`, `unresolved`.
- Sentiment score: integer from -2 (very negative) to +2 (very positive).
- `severity`: one of the levels in `config/severity.yaml`.

### Placeholder scenarios (`config/scenarios.yaml`)
Billing dispute; Payment or double charge; Delivery or order delay; Refund status; Account access or login; Plan or product change; Cancellation request; Technical fault; Information request; Complaint about previous service; Other.

### Placeholder severity rubric (`config/severity.yaml`)
- **Critical:** money lost, legal or regulatory exposure, or the customer threatens to leave or escalate.
- **High:** service unusable, or repeat contact for the same issue.
- **Medium:** service degraded but a workaround exists.
- **Low:** information request, no fault.

## 8. First step

Explore the repo, then write `docs/call-analytics-plan.md` with: what you found (stack, how the gateway and mock are run, where the demo app lives, how tests run), the files you will add or change per milestone, and any conflicts with this brief. Stop and wait for my review.
