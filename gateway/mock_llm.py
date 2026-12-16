"""Fake text model for call analysis, so the pipeline can be built without a GPU.

OpenAI-compatible, like vLLM: POST /v1/chat/completions with `response_format` JSON schema.
It sees ONLY the request: the redacted transcript in the prompt and the schema. It reads no
files (not the fixtures, not their labels), so it can never score better than its
keyword rules allow. Its answers are always valid against the schema it is sent; the quotes
it gives are copied from transcript lines.

Run:  python gateway/mock_llm.py          (listens on http://localhost:8002, model "mock-llm")
      MOCK_LLM_BAD=1 python gateway/mock_llm.py
          answers at temperature 0 are broken JSON, so the client's retries (temperature
          0.1, 0.2, ...) can be seen working. Off by default.
"""
from __future__ import annotations

import json
import os
import re
import time
import uuid

MODEL_NAMES = ["mock-llm"]
START, END = "=== TRANSCRIPT START ===", "=== TRANSCRIPT END ==="
LINE = re.compile(r"^\[(\d+(?:\.\d+)?)\] ([A-Z-]+): (.*)$")

CRITICAL_WORDS = ["charged twice", "twice", "refund", "ombudsman", "cancel", "other providers",
                  "dispute", "chargeback", "paid", "money", "leave"]
HIGH_WORDS = ["third time", "again", "dropping", "drops", "locked", "can't get", "keeps", "complaint",
              "nobody ever called", "not working"]
LOW_WORDS = ["just calling to check", "check on", "question", "wondering", "upgrade"]
NEGATIVE = ["not happy", "joking", "fed up", "frustrat", "worried", "angry", "ridiculous", "unacceptable",
            "third time", "nobody", "done", "panicked", "hoops", "honestly", "really not", "goodbye"]
POSITIVE = ["thank", "brilliant", "perfect", "great", "lovely", "appreciate", "better", "thrilled", "relieved"]


# --------------------------------------------------------------------------- #
# The "model": keyword rules over the transcript in the prompt
# --------------------------------------------------------------------------- #
def parse_transcript(prompt: str) -> list[dict]:
    if START not in prompt or END not in prompt:
        return []
    block = prompt.split(START, 1)[1].split(END, 1)[0]
    lines = []
    for raw in block.strip().splitlines():
        m = LINE.match(raw.strip())
        if m:
            lines.append({"start": float(m[1]), "role": m[2], "text": m[3]})
    return lines


def quote(text: str, n: int = 8) -> str:
    """The first n words of a line, copied exactly."""
    words = text.split()
    return " ".join(words[:n])


def evidence(line: dict, n: int = 8) -> dict:
    return {"quote": quote(line["text"], n), "start": line["start"]}


def has(text: str, words: list[str]) -> bool:
    t = text.lower()
    return any(w in t for w in words)


def score_line(text: str) -> int:
    t = text.lower()
    return sum(w in t for w in POSITIVE) - sum(w in t for w in NEGATIVE)


def analyse(prompt: str, schema: dict) -> dict:
    """A schema-valid analysis made from the transcript in the prompt."""
    props = schema.get("properties", {})
    levels = props["problems"]["items"]["properties"]["severity"]["enum"]
    outcomes = props["resolution"]["properties"]["outcome"]["enum"]
    lines = [l for l in parse_transcript(prompt) if l["role"] != "NON-SPEECH"]
    customer = [l for l in lines if l["role"] == "CUSTOMER"] or lines or [{"start": 0.0, "role": "", "text": "no speech"}]
    agent = [l for l in lines if l["role"] == "AGENT"] or customer
    cust_text = " ".join(l["text"] for l in customer)
    agent_text = " ".join(l["text"] for l in agent)

    # the problem: first long customer line, preferring one with a problem word
    long = [l for l in customer[:8] if len(l["text"].split()) >= 8] or customer
    problem = next((l for l in long if has(l["text"], CRITICAL_WORDS + HIGH_WORDS)), long[0])

    words = [w.strip(".,!?") for w in problem["text"].split()][:13]
    reason = ["The", "customer", "called", "because"] + [w for w in words if w]
    if len(reason) < 15:
        reason += "and wanted help from customer care to sort it out".split()[: 15 - len(reason)]
    call_reason = " ".join(reason[:20]) + "."

    level = 2
    if has(cust_text, CRITICAL_WORDS):
        level = 0
    elif has(cust_text, HIGH_WORDS):
        level = 1
    elif has(problem["text"], LOW_WORDS):
        level = 3
    severity = levels[min(level, len(levels) - 1)]

    tail = " ".join(l["text"] for l in agent[len(agent) * 3 // 5:]).lower()
    if has(tail, ["call you back", "callback", "call you by", "speak tomorrow"]):
        outcome = "callback_promised"
    elif has(tail, ["billing team", "engineer", "network team", "supervisor", "escalat", "raise it", "raised"]):
        outcome = "escalated"
    elif has(tail, ["can't", "cannot", "not able", "nothing"]):
        outcome = "unresolved"
    else:
        outcome = "resolved_on_call"
    if outcome not in outcomes:
        outcome = outcomes[0]

    actions = [l for l in agent if has(l["text"], ["i've", "i'll", "i can", "let me"])][:3]
    steps = [{"action": "Agent said: " + quote(l["text"], 12), "evidence": evidence(l)} for l in actions]

    thirds = [customer[:max(1, len(customer) // 3)],
              customer[len(customer) // 3: max(len(customer) // 3 + 1, 2 * len(customer) // 3)],
              customer[2 * len(customer) // 3:] or customer[-1:]]
    sentiment = {}
    for name, part in zip(("start", "middle", "end"), thirds):
        part = part or customer
        strongest = max(part, key=lambda l: abs(score_line(l["text"])))
        total = sum(score_line(l["text"]) for l in part)
        sentiment[name] = {"score": max(-2, min(2, total)), "evidence": quote(strongest["text"])}

    return {
        "call_reason": call_reason,
        "problems": [{"description": "Customer said: " + quote(problem["text"], 12),
                      "severity": severity, "evidence": evidence(problem)}],
        "resolution": {
            "steps": steps,
            "outcome": outcome,
            "confirmed_with_customer": has(" ".join(l["text"] for l in customer[-3:]),
                                           ["thank", "great", "perfect", "brilliant", "lovely", "okay"]),
        },
        "agent_behaviours": {
            "verified_identity": has(agent_text, ["confirm", "security", "verified", "date of birth"]),
            "acknowledged_problem": has(agent_text, ["sorry", "i understand", "frustrating"]),
            "explained_cause": has(agent_text, ["because", "that's why", "looks like", "the reason"]),
            "set_expectations": has(agent_text, ["within", "working days", "tomorrow", "next bill", "by five"]),
            "offered_alternative": has(agent_text, ["what i can do", "i can offer", "alternatively", "instead",
                                                    "goodwill", "booster"]),
            "summarised_next_steps": has(agent_text, ["to sum up", "to recap", "so in short", "so to recap"]),
        },
        "sentiment": sentiment,
    }


# Scenario keywords: generic phrases for the placeholder names. Only names present in the request's
# enum can be chosen; anything else falls back to the last option (Other).
SCENARIO_WORDS = {
    "Payment or double charge": ["charged twice", "twice", "double", "payment failed", "taken my money"],
    "Billing dispute": ["bill", "invoice", "overcharged", "charge on"],
    "Delivery or order delay": ["delivery", "parcel", "arrived", "courier", "order", "dispatch"],
    "Refund status": ["refund"],
    "Account access or login": ["log in", "login", "locked out", "password", "sign in"],
    "Plan or product change": ["upgrade", "downgrade", "change my plan", "switch", "add-on"],
    "Cancellation request": ["cancel", "leave", "end my contract"],
    "Technical fault": ["not working", "dropping", "drops", "router", "signal", "no internet", "broadband"],
    "Information request": ["wondering", "quick question", "just calling to check"],
    "Complaint about previous service": ["complaint", "last time", "nobody ever called", "promised"],
}


def classify(prompt: str, options: list[str]) -> dict:
    """Score each allowed scenario by keyword hits in the customer's first lines."""
    lines = [l for l in parse_transcript(prompt) if l["role"] == "CUSTOMER"][:6]
    text = " ".join(l["text"] for l in lines).lower()
    scores = {name: sum(text.count(w) for w in SCENARIO_WORDS.get(name, [])) for name in options}
    best = max(options, key=lambda n: (scores[n], -options.index(n)))
    return {"scenario": best if scores[best] > 0 else options[-1]}


def respond(body: dict) -> str:
    """The text the model sends back for one chat request."""
    messages = body.get("messages", [])
    prompt = "\n".join(m["content"] for m in messages if isinstance(m.get("content"), str))
    rf = body.get("response_format") or {}
    schema = (rf.get("json_schema") or {}).get("schema")
    if os.getenv("MOCK_LLM_BAD") == "1" and not body.get("temperature"):
        return '{"call_reason": "broken'                 # cut off, like a model that ran out
    if not schema:
        return "I can only answer with a JSON schema in response_format."
    options = schema.get("properties", {}).get("scenario", {}).get("enum")
    if options and "problems" not in schema.get("properties", {}):
        return json.dumps(classify(prompt, options), ensure_ascii=False)
    wanted = schema.get("properties", {})
    answer = {k: v for k, v in analyse(prompt, schema).items() if k in wanted}   # only fields asked for
    return json.dumps(answer, ensure_ascii=False)


# --------------------------------------------------------------------------- #
# HTTP server
# --------------------------------------------------------------------------- #
def create_app():
    # FastAPI resolves the `Request` annotation by name in this module, so it must be a
    # module global (this file uses `from __future__ import annotations`).
    global Request
    from fastapi import FastAPI, Request
    from fastapi.responses import StreamingResponse

    app = FastAPI(title="Mock call-analysis LLM")

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": n, "object": "model", "owned_by": "mock"} for n in MODEL_NAMES]}

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        answer = respond(body)
        prompt_len = sum(len(str(m.get("content", ""))) for m in body.get("messages", []))
        usage = {"prompt_tokens": prompt_len // 4, "completion_tokens": len(answer) // 4,
                 "total_tokens": (prompt_len + len(answer)) // 4}
        cid, created, model = f"chatcmpl-{uuid.uuid4().hex[:12]}", int(time.time()), body.get("model", MODEL_NAMES[0])
        if not body.get("stream"):
            return {"id": cid, "object": "chat.completion", "created": created, "model": model,
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": answer}}],
                    "usage": usage}

        def gen():
            for delta, finish in (({"role": "assistant", "content": answer}, None), ({}, "stop")):
                yield "data: " + json.dumps({"id": cid, "object": "chat.completion.chunk", "created": created,
                                             "model": model, "choices": [{"index": 0, "delta": delta,
                                                                          "finish_reason": finish}]}) + "\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")

    return app


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(create_app(), host="0.0.0.0", port=8002)
