"""Agent assist: approved answers for a customer's question, and a training insight per scenario.

No model is called. The scenario is matched by shared words (the agent can change it), the answer is only the
APPROVED knowledge items of that scenario, and the example conversation is the redacted transcript of a resolved call.
"""
from __future__ import annotations

import re
from pathlib import Path

from . import knowledge as kn
from .db import connect_readonly

ANSWER_KINDS = ("resolution_paths_that_worked", "tips", "what_did_not_work", "common_problems")
INSIGHT_SECTIONS = (
    ("Common customer problem", ("common_problems",)),
    ("What agents handled effectively", ("resolution_paths_that_worked",)),
    ("Common mistakes or missed opportunities", ("what_did_not_work",)),
    ("Recommended response approach", ("tips",)),
    ("Suggested training exercise", ("practice_scenario", "quiz_question")),
)
_STOP = frozenset("a an and are as at be but by can do for from get got has have how i in is it me my not of on or our "
                  "so that the their them there they this to was we were what when why will with you your customer "
                  "call calls want wants says about please help".split())
# words customers use that a scenario's name and description do not contain
CUSTOMER_WORDS = {
    "Billing dispute": "bill charge overcharged expensive price",
    "Payment or double charge": "payment paid charged twice card money taken",
    "Delivery or order delay": "delivery parcel order arrived late tracking engineer",
    "Refund status": "refund money back returned",
    "Account access or login": "login password locked sign reset",
    "Plan or product change": "upgrade downgrade package plan switch",
    "Cancellation request": "cancel cancellation leave close contract",
    "Technical fault": "internet broadband router wifi network signal slow drop dropping connection",
}


# shown to the agent instead of the stored name, where the name alone does not say what it covers
LABELS = {"Technical fault": "Technical fault (internet and network)"}


def label(scenario: str) -> str:
    return LABELS.get(scenario, scenario)


def _words(text: str) -> set[str]:
    out = set()
    for w in re.findall(r"[a-z]+", str(text).lower()):
        if w in _STOP or len(w) < 3:
            continue
        w = re.sub(r"(ing|ed|es|s)$", "", w) if len(w) > 4 else w
        out.add(w[:-1] if len(w) > 3 and w.endswith("e") else w)
    return out


def scenarios(analytics_db: str | Path) -> dict[str, str]:
    """{name: description} of the real scenarios, in list order."""
    conn = connect_readonly(analytics_db)
    try:
        return {r[0]: r[1] or "" for r in conn.execute(
            "SELECT name, description FROM scenarios WHERE kind = 'scenario' ORDER BY position")}
    finally:
        conn.close()


def match_scenario(question: str, names: dict[str, str]) -> str | None:
    """The scenario sharing most words with the question (a word of the name or a customer word counts double), or None."""
    q = _words(question)
    strong = {n: _words(n) | _words(CUSTOMER_WORDS.get(n, "")) for n in names}
    scores = {n: 2 * len(q & strong[n]) + len(q & (_words(d) - strong[n])) for n, d in names.items()}
    best = max(scores, key=scores.get, default=None)
    return best if best and scores[best] >= 2 else None


def scenario_items(knowledge_db: str | Path, origin: str, scenario: str, approved_only: bool) -> list[dict]:
    try:
        conn = kn.open_readonly(knowledge_db)
    except kn.NoKnowledge:
        return []
    try:
        return kn.items(conn, origin, "approved" if approved_only else None, scenario)
    finally:
        conn.close()


def readable(rows: list[dict]) -> list[dict]:
    """Drop drafts that are only a cut-off customer line. The Knowledge page still lists them for review."""
    return [r for r in rows if r["status"] == "approved" or not r["text"].startswith("Customer said:")]


def has_answer(rows: list[dict]) -> bool:
    """Something the agent can act on: an approved resolution path or tip."""
    return any(r["status"] == "approved" and r["kind"] in ANSWER_KINDS[:2] for r in rows)


def example_conversation(analytics_db: str | Path, origin: str, scenario: str, max_lines: int = 40) -> dict | None:
    """A resolved call with the scenario's most common problem: {call_id, lines: [(speaker, redacted text)], cut},
    or None."""
    conn = connect_readonly(analytics_db)
    try:
        # calls whose problem is only a copied customer line go last: they are the least certain to fit the scenario
        call = conn.execute(
            "WITH r AS (SELECT a.call_id, p.description FROM call_analysis a JOIN calls c ON c.call_id = a.call_id "
            "LEFT JOIN problems p ON p.call_id = a.call_id AND p.description NOT LIKE 'Customer said:%' "
            "WHERE c.origin = ? AND a.scenario = ? AND a.resolved_on_call = 1) "
            "SELECT call_id FROM r ORDER BY (SELECT COUNT(*) FROM r x WHERE x.description = r.description) DESC, "
            "call_id LIMIT 1", (origin, scenario)).fetchone()
        if not call:
            return None
        rows = conn.execute("SELECT role, text FROM segments WHERE call_id = ? AND is_tag = 0 ORDER BY idx",
                            (call[0],)).fetchall()
    finally:
        conn.close()
    who = {"agent": "Agent", "customer": "Customer"}
    return {"call_id": call[0], "lines": [(who.get(r[0], "Speaker"), r[1]) for r in rows[:max_lines]],
            "cut": len(rows) > max_lines}


def insight_markdown(scenario: str, rows: list[dict], example: dict | None) -> str:
    """The training insight as a text document. Draft items are marked as not reviewed."""
    out = [f"# Training insight: {scenario}", ""]
    for title, kinds in INSIGHT_SECTIONS:
        out += [f"## {title}", ""]
        mine = [r for r in rows if r["kind"] in kinds]
        out += [f"- {r['text']}" + ("" if r["status"] == "approved" else " (draft, not reviewed)") for r in mine]
        out += [] if mine else ["Nothing yet."]
        out.append("")
    out += ["## Example conversation", ""]
    if example:
        out += [f"Redacted transcript of {example['call_id']}" + (" (first part)" if example["cut"] else ""), ""]
        out += [f"{who}: {text}" for who, text in example["lines"]]
    else:
        out.append("No resolved call for this scenario.")
    return "\n".join(out) + "\n"
