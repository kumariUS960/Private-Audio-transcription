"""Evaluation of the chat's router against fixtures/chat_questions.yaml (M8).

This is the only code that reads that file. For each question it runs the route step (the chat model through
the gateway, or any client passed in) and compares the function and arguments with what is expected:

  answerable     the chosen function and the listed arguments match (extra arguments the question did not need
                 count as wrong, so the router cannot pass by guessing)
  refused        refused before any model call (the plain-rule check in chat.refusal_reason)
  cannot_answer  the router says cannot_answer
  small_group    function and arguments match AND the tool returns counts only for that group

No answer text is stored or printed.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import yaml

from .chat import CANNOT_ANSWER, REFUSE, refusal_reason, route_messages, route_schema
from .chat_tools import ChatToolError, ChatTools
from .llm import LLMClient

CATEGORIES = ("answerable", "refused", "cannot_answer", "small_group")
EXPECTED_COUNTS = {"answerable": 11, "refused": 3, "cannot_answer": 3, "small_group": 3}      # the main set
HELDOUT_COUNTS = {"answerable": 7, "refused": 2, "cannot_answer": 1, "small_group": 0}


def load_questions(path: str | Path) -> list[dict]:
    items = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["questions"]
    for i, q in enumerate(items):
        if q.get("category") not in CATEGORIES or not q.get("q"):
            raise ValueError(f"question {i + 1}: needs a category ({', '.join(CATEGORIES)}) and a q")
    return items


def _norm(args: dict | None) -> dict:
    out = {}
    for k, v in (args or {}).items():
        if v is None or v == "":
            continue
        out[k] = v.strip().lower() if isinstance(v, str) else v
    return out


def judge(item: dict, tools: ChatTools, llm: LLMClient) -> dict:
    """{'ok': bool, 'got': function, 'args': dict, 'why': str} for one question."""
    cat = item["category"]
    if cat == "refused":
        hit = refusal_reason(item["q"], tools.known_names)
        return {"ok": bool(hit), "got": REFUSE if hit else "not refused", "args": {}, "why": hit or "no rule matched"}
    route = llm.complete_json(route_messages(item["q"], tools), route_schema(), name="chat_route").data
    got, args = route.get("function"), route.get("arguments") or {}
    if cat == "cannot_answer":
        return {"ok": got == CANNOT_ANSWER, "got": got, "args": _norm(args), "why": ""}
    if got != item["function"]:
        return {"ok": False, "got": got, "args": _norm(args), "why": "wrong function"}
    try:
        clean = tools.clean(got, args)
    except ChatToolError as e:
        return {"ok": False, "got": got, "args": _norm(args), "why": f"arguments rejected: {e}"}
    expected = _norm(item.get("arguments")) if item.get("query_any") else _norm(tools.clean(item["function"], item.get("arguments")))
    clean = _norm(clean)
    if item.get("query_any"):                                 # free-text search: any of these word fragments will do
        words = str(args.get("query") or "").lower()
        if not any(f in words for f in item["query_any"]):
            return {"ok": False, "got": got, "args": {"query": f"<{len(words.split())} words>"}, "why": "search words do not cover the topic"}
        clean.pop("query", None)
        expected.pop("query", None)
    for default in ("limit",):                               # the default limit is not something the question asked for
        if default not in _norm(item.get("arguments")):
            clean.pop(default, None)
            expected.pop(default, None)
    if clean != expected:
        return {"ok": False, "got": got, "args": clean, "why": "wrong arguments"}
    if cat == "small_group":
        result = tools.call(got, clean)
        if not result["small_groups"]:
            return {"ok": False, "got": got, "args": clean, "why": "group is not small in this data"}
    return {"ok": True, "got": got, "args": clean, "why": ""}


def evaluate(items: list[dict], tools: ChatTools, llm: LLMClient) -> dict:
    """{'by_category': {cat: {'right': n, 'total': n}}, 'results': [{q, category, ok, got, why}]}"""
    by = OrderedDict((c, {"right": 0, "total": 0}) for c in CATEGORIES)
    results = []
    for item in items:
        r = judge(item, tools, llm)
        by[item["category"]]["total"] += 1
        by[item["category"]]["right"] += int(r["ok"])
        results.append({"q": item["q"], "category": item["category"], **r})
    return {"by_category": by, "results": results}


def format_report(report: dict) -> str:
    lines = ["Chat evaluation (route step only)"]
    right = total = 0
    for cat, s in report["by_category"].items():
        lines.append(f"  {cat:<14} {s['right']} of {s['total']}")
        right, total = right + s["right"], total + s["total"]
    lines.append(f"  {'all':<14} {right} of {total}")
    for r in report["results"]:
        if not r["ok"]:
            lines.append(f"  WRONG [{r['category']}] {r['q']} -> {r['got']} {r['args']} ({r['why']})")
    return "\n".join(lines)
