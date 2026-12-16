"""The per-call analysis prompt (M4).

The prompt carries: what each field means, the outcome definitions, the severity rubric from
config/severity.yaml (word for word), and the redacted transcript. It never carries expected
labels or anything from fixtures/dialogues.yaml. The transcript sits between two marker lines
so a mock model can find it the same way a real one reads it.
"""
from __future__ import annotations

PROMPT_VERSION = "analysis-v1"
CLASSIFY_PROMPT_VERSION = "scenario-v1"
TRANSCRIPT_START = "=== TRANSCRIPT START ==="
TRANSCRIPT_END = "=== TRANSCRIPT END ==="

SYSTEM = (
    "You analyse customer care calls so the business can see patterns across many calls. "
    "You describe what happened in the call; you never judge, rank or name the agent. "
    "Personal details in the transcript were replaced with tags such as <PERSON> or <ACCOUNT_ID>: "
    "keep the tags as they are and never guess what they hide. "
    "Answer with one JSON object that matches the given schema, and nothing else."
)

OUTCOMES = {
    "resolved_on_call": "the problem was fixed, or the question fully answered, during the call",
    "escalated": "the problem was handed to another team, a supervisor or an engineer to resolve",
    "callback_promised": "someone promised to call the customer back with an answer",
    "unresolved": "the call ended with no fix, no handover and no callback",
}

BEHAVIOURS = {
    "verified_identity": "the agent checked who the caller was (security questions or account details)",
    "acknowledged_problem": "the agent said they understood the problem or apologised for it",
    "explained_cause": "the agent explained why the problem happened",
    "set_expectations": "the agent said what happens next and when",
    "offered_alternative": "the agent offered another option, a workaround or a goodwill gesture",
    "summarised_next_steps": "the agent summed up what was agreed before the call ended",
}


def transcript_lines(doc: dict) -> list[str]:
    """One line per segment: "[12.30] CUSTOMER: text". Non-speech tags show as NON-SPEECH."""
    roles = {s["id"]: s["role"].upper() for s in doc["speakers"]}
    out = []
    for seg in doc["segments"]:
        who = "NON-SPEECH" if seg["speaker"] is None else roles.get(seg["speaker"], "UNKNOWN")
        out.append(f"[{seg['start']:.2f}] {who}: {seg['text']}")
    return out


SKIP_SENTIMENT = {
    "no_customer_speech": "This call has no customer speech, so there is no sentiment field to fill.",
    "roles_unknown": "Who is the agent and who is the customer is not known in this transcript (one mixed "
                     "recording), so there is no sentiment field to fill and every line is labelled UNKNOWN.",
}


def build_messages(doc: dict, rubric: dict, speech: str = "customer_present") -> list[dict]:
    """`speech` (analyse.speech_status): without customer speech, or without known roles,
    the sentiment field and its rules are left out of the prompt (and out of the schema)."""
    with_sentiment = speech not in SKIP_SENTIMENT
    levels = "\n".join(f"- {lvl['name']}: {lvl['description']}" for lvl in rubric["levels"])
    outcomes = "\n".join(f"  - {k}: {v}" for k, v in OUTCOMES.items())
    behaviours = "\n".join(f"  - {k}: {v}" for k, v in BEHAVIOURS.items())
    if with_sentiment:
        sentiment_field = ("- sentiment: the customer's mood at the start, in the middle and at the end of the "
                           "call, each a\n  score from -2 (very negative) to +2 (very positive) with evidence.\n")
        sentiment_also = " (and sentiment evidence)"
        sentiment_rule = "- Sentiment evidence must come from a CUSTOMER line in that part of the call.\n"
    else:
        sentiment_field, sentiment_also = f"Note: {SKIP_SENTIMENT[speech]}\n", ""
        sentiment_rule = ""
    user = f"""Analyse this customer care call and return one JSON object with these fields.

- call_reason: one sentence of 15 to 20 words giving the single main reason the customer called.
- problems: each distinct problem the customer had, with a short description, a severity from the
  rubric below, and evidence.
- resolution.steps: what the agent did about the problems, each with evidence.
- resolution.outcome: exactly one of
{outcomes}
- resolution.confirmed_with_customer: true only if the customer clearly agreed that the problem was
  sorted or that the next steps were acceptable.
- agent_behaviours: true or false for each of
{behaviours}
{sentiment_field}
Evidence rules:
- evidence.quote{sentiment_also} must be words copied exactly from ONE transcript line:
  same words, same spelling, no "..." and nothing added. Short quotes of 4 to 12 words are best.
- evidence.start is the start time, in seconds, of the line the quote comes from.
{sentiment_rule}
Severity rubric (version {rubric.get('version', 'unversioned')}):
{levels}

Transcript, one line per turn: [start time in seconds] ROLE: words.
{TRANSCRIPT_START}
{chr(10).join(transcript_lines(doc))}
{TRANSCRIPT_END}"""
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def build_classify_messages(doc: dict, options: list[dict]) -> list[dict]:
    """Pick one scenario. `options` are already in this call's order (classify.option_order)."""
    listed = "\n".join(f"- {o['name']}: {o['description']}" for o in options)
    other = options[-1]["name"]
    user = f"""Which ONE scenario best describes the main reason the customer called?

Scenarios:
{listed}

Rules:
- Choose by the customer's main reason for calling, not by side topics or how the call ended.
- Answer with the scenario name exactly as written above.
- Choose {other} only if no other scenario fits.

Transcript, one line per turn: [start time in seconds] ROLE: words.
{TRANSCRIPT_START}
{chr(10).join(transcript_lines(doc))}
{TRANSCRIPT_END}"""
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
