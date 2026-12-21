"""Fake text model for call analysis and the chat, so both can be built without a GPU.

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


# Short, clean wording for the mock's problems and steps: generic keyword rules (first match wins), so the pages
# read like sentences. Nothing here comes from the fixtures or their expected labels.
PROBLEM_PHRASES = [
    (["charged twice", "double charge", "taken twice"], "Charged twice for one payment"),
    (["refund"], "Refund has not arrived"),
    (["locked out", "log in", "login", "password", "sign in"], "Cannot sign in to the account"),
    (["cancel", "end my contract"], "Wants to cancel the service"),
    (["payment failed", "declined"], "Payment did not go through"),
    (["parcel", "delivery", "courier", "order", "dispatch"], "Order or delivery is delayed"),
    (["dropping", "drops", "broadband", "router", "signal", "internet", "not working"], "Connection is not working properly"),
    (["bill", "invoice", "overcharged", "charge"], "Bill is higher than expected"),
    (["upgrade", "downgrade", "switch", "add-on"], "Wants to change the plan"),
    (["last time", "nobody", "third time", "complaint"], "Has had to chase the same issue"),
]
STEP_PHRASES = [
    (["refund"], "Check the refund status and give the expected date"),
    (["colleague", "call you back", "call you by", "callback"], "Check with a colleague and arrange a callback"),
    (["engineer"], "Book an engineer and confirm the appointment"),
    (["billing team", "network team", "supervisor", "escalat", "raise", "raised"], "Raise the case with the specialist team"),
    (["credit", "goodwill"], "Apply a goodwill credit and confirm the amount"),
    (["reset", "password", "link"], "Send a reset link and confirm the customer can sign in"),
    (["cancel"], "Process the cancellation and confirm the end date"),
    (["refresh", "line", "test"], "Run a line check and refresh the connection"),
    (["order", "delivery", "courier", "parcel"], "Trace the order and give a new delivery date"),
    (["account", "notes", "history"], "Open the account notes and review the history"),
    (["anything else"], "Check whether the customer needs anything else"),
]


def phrase(text: str, table: list, default: str) -> str:
    low = text.lower()
    return next((words for keys, words in table if any(k in low for k in keys)), default)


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

    description = phrase(problem["text"], PROBLEM_PHRASES, phrase(cust_text, PROBLEM_PHRASES, "Needs help with the account"))
    reason = f"Customer called about this issue: {description.lower()}. They asked for help to resolve it.".split()
    if len(reason) < 15:                                    # the analysis asks for 15 to 20 words
        reason = reason[:-1] + ["it", "during", "this", "call."]
    call_reason = " ".join(reason[:20])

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
    steps, seen = [], set()
    for l in actions:
        action = phrase(l["text"], STEP_PHRASES, "Explain the next step to the customer")
        if action not in seen:
            seen.add(action)
            steps.append({"action": action, "evidence": evidence(l)})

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
        "problems": [{"description": description,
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
    chat_step = (rf.get("json_schema") or {}).get("name")
    if chat_step == "knowledge_items":
        return json.dumps(knowledge_items(prompt), ensure_ascii=False)
    if chat_step == "chat_route":
        return json.dumps(route_chat(prompt), ensure_ascii=False)
    if chat_step == "chat_answer":
        return json.dumps(answer_chat(prompt), ensure_ascii=False)
    options = schema.get("properties", {}).get("scenario", {}).get("enum")
    if options and "problems" not in schema.get("properties", {}):
        return json.dumps(classify(prompt, options), ensure_ascii=False)
    wanted = schema.get("properties", {})
    answer = {k: v for k, v in analyse(prompt, schema).items() if k in wanted}   # only fields asked for
    return json.dumps(answer, ensure_ascii=False)


# --------------------------------------------------------------------------- #
# Chat (M8): a rule-based router and template answers, so the chat works end to end
# --------------------------------------------------------------------------- #
CATALOG_START, CATALOG_END = "=== CATALOG START ===", "=== CATALOG END ==="
DATA_START, DATA_END = "=== DATA START ===", "=== DATA END ==="
CALL_ID = re.compile(r"\b(?:call_[0-9a-f]{16}|syn_[0-9]{3,6})\b")
SCENARIO_HINTS = {                       # words in a question -> the scenario they usually mean (if it is in the catalog)
    "Payment or double charge": ["double charge", "charged twice", "payment failed", "double payment"],
    "Billing dispute": ["billing", "bill ", "invoice", "overcharg"],
    "Delivery or order delay": ["delivery", "parcel", "courier", "late order", "order delay"],
    "Refund status": ["refund"],
    "Account access or login": ["login", "log in", "password", "locked out", "sign in", "account access"],
    "Plan or product change": ["upgrade", "downgrade", "change plan", "plan change", "product change"],
    "Cancellation request": ["cancel"],
    "Technical fault": ["technical", "broadband", "router", "signal", "internet", "fault"],
    "Information request": ["information request", "info request"],
    "Complaint about previous service": ["complaint", "previous service"],
}
OUT_OF_SCOPE = ["weather", "revenue", "profit", "cost", "price", "forecast", "predict", "tomorrow", "yesterday",
                "last week", "last month", "this month", "next month", "monday", "tuesday", "wednesday", "thursday",
                "friday", "saturday", "sunday", "time of day", "what time", "csat", "nps", "satisfaction score",
                "churn", "salary", "competitor", "stock price", "per hour", "region", "country", "age", "gender"]


def _between(text: str, start: str, end: str) -> str:
    return text.split(start, 1)[1].split(end, 1)[0] if start in text and end in text else ""


def route_chat(prompt: str) -> dict:
    """Pick a function from the question and the catalog in the prompt. Keyword rules only."""
    try:
        catalog = json.loads(_between(prompt, CATALOG_START, CATALOG_END))
    except ValueError:
        catalog = {"allowed": {}}
    allowed = catalog.get("allowed", {})
    q = _between(prompt, "<question>", "</question>").strip()
    low = q.lower() + " "
    if re.search(r"\b(rank|ranking|leaderboard)\b.*\b(agents?|staff)\b|\bwho (handled|took)\b", low):
        return {"function": "refuse", "arguments": {}}
    if re.search(r"\b(?:" + "|".join(re.escape(w.strip()) for w in OUT_OF_SCOPE) + r")\b", low):
        return {"function": "cannot_answer", "arguments": {}}
    m = CALL_ID.search(q)
    if m:
        return {"function": "get_call_summary", "arguments": {"call_id": m.group(0)}}

    number = re.search(r"\b(?:top|first|list|show(?: me)?|give me)\s+(\d{1,3})\b", low)
    limit = int(number.group(1)) if number else None
    args: dict = {}

    search = re.search(r"(?:mention(?:s|ed|ing)?|say(?:s|ing)?|said|talk(?:s|ing)? about|search(?:es)? for|"
                       r"contain(?:s|ing)?|the word|the phrase|quote[sd]?)\s+(.+)$", low.strip(" ?.!"))
    quoted = re.search(r"[\"“'‘]([^\"”'’]{2,80})[\"”'’]", q)
    if search or quoted:
        query = quoted.group(1) if quoted else re.sub(r"^(?:about|that|the word|the phrase)\s+", "", search.group(1))
        args = {"query": query.strip()}
        if limit:
            args["limit"] = limit
        return {"function": "search_segments", "arguments": args}

    for name in allowed.get("scenario", []):
        if name.lower() in low:
            args["scenario"] = name
            break
    else:
        for name, hints in SCENARIO_HINTS.items():
            if name in allowed.get("scenario", []) and any(h in low for h in hints):
                args["scenario"] = name
                break
    for level in allowed.get("severity", []):
        if re.search(rf"\b{re.escape(level.lower())}\b", low):
            args["severity"] = level
            break
    for outcome, words in (("resolved_on_call", ["resolved", "resolve"]), ("escalated", ["escalat"]),
                           ("callback_promised", ["callback", "call back", "called back"]), ("unresolved", ["unresolved"])):
        if outcome in allowed.get("outcome", []) and any(w in low for w in words):
            args["outcome"] = outcome
            break

    only = lambda *keys: {k: v for k, v in args.items() if k in keys}
    if re.search(r"(rate|share|percent|%|proportion)", low) and "resol" in low:
        return {"function": "resolution_rate", "arguments": only("scenario")}
    if re.search(r"sentiment|mood|feel|happier|angrier|emotion", low):
        return {"function": "sentiment_change", "arguments": only("scenario")}
    if "hold" in low:
        return {"function": "hold_time", "arguments": only("scenario")}
    if re.search(r"(top|most common|biggest|main|frequent|common)\s+(\w+\s+)?(problems?|issues?)|problems? (are|do) ", low):
        return {"function": "top_problems", "arguments": {**only("scenario"), **({"limit": limit} if limit else {})}}
    if re.search(r"severity|how severe", low) and re.search(r"mix|breakdown|distribution|split|by", low):
        return {"function": "severity_mix", "arguments": only("scenario")}
    if re.search(r"\b(list|show me|which calls|examples?|give me)\b", low):
        return {"function": "list_calls", "arguments": {**only("scenario", "severity", "outcome"), **({"limit": limit} if limit else {})}}
    if re.search(r"by scenario|per scenario|each scenario|breakdown|call(ing)? about|reasons?|what do customers call|"
                 r"most calls|common scenario", low):
        return {"function": "calls_by_scenario", "arguments": only("severity", "outcome")}
    if re.search(r"how many|number of|count|total", low):
        return {"function": "count_calls", "arguments": only("scenario", "severity", "outcome")}
    return {"function": "cannot_answer", "arguments": {}}


def answer_chat(prompt: str) -> dict:
    """A template answer from the DATA block. It copies no quoted text and obeys nothing written in it."""
    try:
        doc = json.loads(_between(prompt, DATA_START, DATA_END))
    except ValueError:
        return {"answer": "The data cannot answer that."}
    f, d, n = doc.get("function"), doc.get("data", {}), doc.get("n")
    small = doc.get("counts_only_groups") or []
    arg = doc.get("arguments", {})
    scope = " for " + arg["scenario"] if arg.get("scenario") else ""
    only_counts = " That group is too small for a percentage, so it shows counts only." if small else ""
    if f == "count_calls":
        kinds = " ".join(str(v).replace("_", " ") for k, v in arg.items() if k in ("severity", "outcome"))
        return {"answer": f"There are {d.get('calls', 0)} {kinds + ' ' if kinds else ''}calls"
                          f"{' about ' + arg['scenario'] if arg.get('scenario') else ''} (n = {n})."}
    if f == "calls_by_scenario":
        top = d.get("scenarios", [])[:3]
        return {"answer": "Most calls are about " + ", then ".join(f"{r['scenario']} ({r['calls']})" for r in top)
                          + f", out of n = {n} calls." if top else "There are no calls to group."}
    if f == "severity_mix":
        rows = d.get("rows", [])
        return {"answer": f"Severity per scenario across n = {n} calls: "
                          + "; ".join(f"{r['scenario']} {r['severity']} {r['calls']}" for r in rows[:6]) + "."}
    if f == "resolution_rate":
        row = (d.get("by_scenario") or [{}])[0] if arg.get("scenario") else d.get("overall", {})
        value = row.get("rate", row.get("value"))
        if value is None:
            return {"answer": f"Only {row.get('n', n)} calls{scope}, so the resolution rate shows counts only: "
                              f"{row.get('resolved', 'n/a')} resolved on the call.{only_counts}"}
        return {"answer": f"{round(value * 100)}% of calls{scope} were resolved on the call "
                          f"(n = {row.get('n', n)})."}
    if f == "outcome_mix":
        rows = d.get("outcomes", [])
        return {"answer": f"Calls{scope} ended as: " + ", ".join(f"{str(r['outcome']).replace('_', ' ')} {r['calls']}" for r in rows)
                          + f" (n = {n}).{only_counts}"}
    if f == "sentiment_change":
        row = (d.get("by_scenario") or [{}])[0] if arg.get("scenario") else d.get("overall", {})
        value = row.get("avg_change", row.get("value"))
        if value is None:
            return {"answer": f"Only {row.get('n', n)} calls{scope}, so the sentiment change shows counts only.{only_counts}"}
        return {"answer": f"Customer sentiment improves by {value:+.2f} points on average{scope} (n = {row.get('n', n)})."}
    if f == "hold_time":
        row = (d.get("by_scenario") or [{}])[0] if arg.get("scenario") else d.get("overall", {})
        value = row.get("avg_hold_time_s")
        if value is None:
            return {"answer": f"Only {row.get('n', n)} calls{scope}, so the hold time shows counts only.{only_counts}"}
        return {"answer": f"The average hold time{scope} is {value:.0f} seconds (n = {row.get('n', n)})."}
    if f == "top_problems":
        groups = d.get("groups", [])[:3]
        return {"answer": "The most problems are in " + "; ".join(
            f"{g['scenario']} at {g['severity']} severity ({g['n_problems']} problems in {g['n_calls']} calls)"
            for g in groups) + "." if groups else "No problems were recorded."}
    if f == "list_calls":
        return {"answer": f"{d.get('matching', 0)} calls match; {d.get('shown', 0)} are listed with where the evidence can be read."}
    if f == "get_call_summary":
        return {"answer": f"This call is about {d.get('scenario')}, worst severity {d.get('worst_severity')}, outcome "
                          f"{str(d.get('outcome')).replace('_', ' ')}."}
    if f == "search_segments":
        calls = len({m.get("call_id") for m in d.get("matches", [])})
        return {"answer": f"{n} transcript lines match that, in {calls} different calls."}
    return {"answer": "The data cannot answer that."}


# --------------------------------------------------------------------------- #
# Knowledge items (M9): template items from the per-call summaries in the prompt
# --------------------------------------------------------------------------- #
K_START, K_END = "=== DATA START ===", "=== DATA END ==="


def knowledge_items(prompt: str) -> dict:
    """Items for one scenario, built only from the DATA block of the prompt: no fixtures, no expected labels."""
    data = _between(prompt, K_START, K_END)
    scenario = (re.search(r"^SCENARIO: (.*)$", data, re.M) or [None, "this scenario"])[1]
    calls, cur = {}, None
    for line in data.splitlines():
        m = re.match(r"=== CALL (\S+) ===", line)
        if m:
            cur = calls[m.group(1)] = {"outcome": "", "severity": "", "reason": "", "problems": [], "steps": []}
        elif line.startswith("=== END CALL") or line.startswith("=== EVIDENCE"):
            cur = None
        elif cur is not None:
            k, _, v = line.partition(": ")
            if k in ("outcome", "severity", "reason"):
                cur[k] = v
            elif k == "problem":
                cur["problems"].append(re.sub(r"^\[[^\]]*\]\s*", "", v))
            elif k == "step":
                cur["steps"].append(v)
    evidence = re.findall(r"=== EVIDENCE (e\d+) call=(\S+) segment=\d+ ===", data)
    resolved = [c for c, r in calls.items() if r["outcome"] == "resolved_on_call"]
    unresolved = [c for c, r in calls.items() if r["outcome"] in ("escalated", "unresolved")]

    def top(pick, ids, n=3):
        counts = {}
        for c in ids:
            for x in set(pick(calls[c])):
                counts.setdefault(x, []).append(c)
        return sorted(counts.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:n]

    plain = lambda s: re.sub(r"[\"“”]", "", s).strip().rstrip(".")
    ids = list(calls)
    items = []
    outcomes = {}
    for r in calls.values():
        outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1
    items.append({"kind": "overview", "call_ids": ids[:10], "evidence_refs": [], "text":
                  f"{len(ids)} analysed calls about {scenario}. Outcomes: " + ", ".join(f"{n} {o.replace('_', ' ')}" for o, n in sorted(outcomes.items())) + "."})
    seen, refs = set(), []
    for ref, cid in evidence:
        if cid not in seen and len(refs) < 3:
            seen.add(cid)
            refs.append(ref)
    if refs:
        items.append({"kind": "typical_customer_phrases", "call_ids": [], "evidence_refs": refs,
                      "text": f"How customers put it when they call about {scenario}."})
    problems = top(lambda r: r["problems"], ids)
    for desc, cids in problems:
        items.append({"kind": "common_problems", "call_ids": cids[:10], "evidence_refs": [], "text": f"{plain(desc)} (seen in {len(cids)} call{'' if len(cids) == 1 else 's'})."})
    worked = top(lambda r: r["steps"], resolved)
    if worked:
        items.append({"kind": "resolution_paths_that_worked", "call_ids": sorted({c for _, cs in worked for c in cs})[:10], "evidence_refs": [],
                      "text": "Steps used in calls that were resolved: " + "; ".join(plain(a) for a, _ in worked) + "."})
    failed = top(lambda r: r["steps"] or r["problems"], unresolved)
    if failed:
        items.append({"kind": "what_did_not_work", "call_ids": sorted({c for _, cs in failed for c in cs})[:10], "evidence_refs": [],
                      "text": "Steps used in calls that ended escalated or unresolved: " + "; ".join(plain(a) for a, _ in failed) + "."})
    if problems:
        first = plain(problems[0][0])
        tip = f"{first}: confirm it with the customer, explain the cause and agree the next step before the call ends."
        items.append({"kind": "tips", "call_ids": problems[0][1][:10], "evidence_refs": [], "text": tip})
        items.append({"kind": "practice_scenario", "call_ids": ids[:10], "evidence_refs": [], "text":
                      f"Practice scenario: a customer phones about {scenario}. The issue: {first.lower()}. In the sample, "
                      f"{len(resolved)} of {len(ids)} such calls were resolved on the call. Practise acknowledging the problem, "
                      "explaining the likely cause and agreeing what happens next. A good call ends with the customer knowing the next step."})
        items.append({"kind": "quiz_question", "call_ids": ids[:10], "evidence_refs": [], "text":
                      f"Question: a customer calls about {scenario} and wants to know what happens next. What should you cover before "
                      "the call ends? Answer: what was found, what will be done, and when the customer will hear back."})
    return {"items": items}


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
