"""The fixed, read-only query functions the chat can use (M8).

The model never writes SQL. It chooses one function and its arguments; the arguments are checked here
against allowed values; the function runs over data/analytics.sqlite opened read-only and returns
numbers, the call ids behind them and `n`. Percentages and averages follow aggregates.min_group_size:
below it a group shows counts only.

Functions (arguments in brackets):
  count_calls(filters)            calls_by_scenario(filters)      severity_mix(scenario)
  resolution_rate(scenario)       sentiment_change(scenario)      hold_time(scenario)
  outcome_mix(scenario)
  top_problems(scenario, limit)   list_calls(scenario, severity, outcome, limit)
  get_call_summary(call_id)       search_segments(query, limit)
filters = origin, scenario, severity, outcome, backend. The origin of the chat is pinned by whoever opens
it (the dashboard's dashboard.default_origin): real and synthetic calls are never mixed in one answer.

Text from transcripts (segment text, quotes, problem descriptions, call reasons) is only ever returned in
fields the caller must treat as quoted material, never as instructions. Evidence that was not verified
against the transcript is never returned (aggregates.call_detail is the one place evidence is read).

Logging: function name, validated arguments and the number of call ids. A search query is logged as its
word count only. Never transcript text, never answer text.
"""
from __future__ import annotations

import logging
import re
import sqlite3
from pathlib import Path
from typing import Callable, Protocol

from . import aggregates as ag
from .db import connect_readonly
from .manifest import ORIGINS
from .safe import SafeError

log = logging.getLogger("call_analytics")

CALL_ID = re.compile(r"^(call_[0-9a-f]{16}|syn_[0-9]{3,6})$")
OUTCOMES = ("resolved_on_call", "escalated", "callback_promised", "unresolved")
DEFAULT_LIMIT = 10
MAX_LIMIT = {"list_calls": 50, "top_problems": 20, "search_segments": 25}
MAX_QUERY_CHARS = 200
MAX_QUERY_TERMS = 8
STOPWORDS = frozenset("a an and are as at be but by can do does for from had has have how i if in is it its me my "
                      "of on or our so than that the their them then there these they this to us was we were what "
                      "when where which who why will with you your about customers customer calls call say said "
                      "mention mentioned mentions".split())

QUOTE_KEYS = ("text", "quote", "example", "description", "call_reason")      # fields that carry transcript text
# Keys no result may carry: a call is only ever identified by its call id. Checked on every result (see _guard).
FORBIDDEN_KEYS = frozenset({"agent", "agent_id", "agent_name", "agents", "customer", "customer_id", "customer_name",
                            "customers", "caller", "caller_id", "caller_name", "name", "names", "phone", "email",
                            "address", "speaker", "speaker_id", "speaker_name", "employee", "staff", "operator",
                            "account", "account_number", "person", "user", "user_id"})
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_DIGITS = re.compile(r"\+?\d(?:[\s().-]?\d){6,}")


def scrub_text(text: str) -> str:
    """Last line of defence behind redaction: an e-mail address or a run of 7 or more digits that is still in
    transcript text is removed before the chat sees it."""
    return _DIGITS.sub("<number removed>", _EMAIL.sub("<email removed>", text))


def _guard(value, key: str = ""):
    """Walks a result: refuses identifier keys, scrubs transcript text fields."""
    if isinstance(value, dict):
        for k in value:
            if str(k).lower() in FORBIDDEN_KEYS:
                raise ChatToolError("internal error: a result carried an identifier field, so it was withheld")
        return {k: _guard(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_guard(v, key) for v in value]
    if isinstance(value, str) and key in QUOTE_KEYS:
        return scrub_text(value)
    return value


FILTERS = ("origin", "scenario", "severity", "outcome", "backend")
FUNCTIONS: dict[str, tuple[str, tuple[str, ...]]] = {
    "count_calls": ("How many calls match the filters.", FILTERS),
    "calls_by_scenario": ("How many calls there are per scenario (what customers call about).", FILTERS),
    "severity_mix": ("Calls per scenario by their worst problem's severity.", ("scenario",)),
    "resolution_rate": ("Share of calls resolved on the call, overall and per scenario.", ("scenario",)),
    "outcome_mix": ("How calls ended: the count of each outcome (resolved on the call, escalated, callback promised, "
                    "unresolved), overall or for one scenario.", ("scenario",)),
    "sentiment_change": ("Average change in customer sentiment from the start to the end of calls.", ("scenario",)),
    "hold_time": ("Average hold time of calls, overall and per scenario.", ("scenario",)),
    "top_problems": ("The scenario and severity groups with the most problems, with an example of each.",
                     ("scenario", "limit")),
    "list_calls": ("A list of calls (id, scenario, severity, outcome and evidence) matching the filters.",
                   ("scenario", "severity", "outcome", "limit")),
    "get_call_summary": ("One call's summary, problems and verified evidence, by its call id.", ("call_id",)),
    "search_segments": ("Find transcript lines (redacted) that contain a word or phrase.", ("query", "limit")),
}
CANNOT_ANSWER = "cannot_answer"


class ChatToolError(SafeError, ValueError):
    """A request the tools refuse: unknown function, bad argument. The message is fixed words plus, at most,
    the list of allowed values: it never repeats what the model or the user sent."""


def _word(text: str) -> str:
    """A name from a request, shown back only if it is a plain identifier."""
    return text if isinstance(text, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,40}", text) else "?"


def product_names(cfg) -> list[str]:
    """Product and plan names from config: redaction.keep_terms and the ASR hotwords. The refusal rule does not
    take these for people's names."""
    return [str(t) for t in cfg.get("redaction.keep_terms", []) or []] + cfg.hotwords()


def tokenise(query: str) -> list[str]:
    """Lower-case words (letters, digits, apostrophes) of a search text, without filler words."""
    words = re.findall(r"[a-z0-9]+(?:'[a-z]+)?", str(query).lower())
    return [w for w in words if w not in STOPWORDS][:MAX_QUERY_TERMS]


# ---- segment search: a clean interface, so a semantic search can replace the inside later -------------
class SegmentSearch(Protocol):
    def search(self, conn: sqlite3.Connection, query: str, origin: str | None, limit: int) -> list[dict]:
        """Rows of {call_id, segment_id, start, end, role, text} (redacted text), best match first."""


class FtsSegmentSearch:
    """SQLite FTS5 over the redacted segments. The user's words never reach the query as syntax: they are
    tokenised to [a-z0-9'] words, each wrapped in double quotes (so no FTS operator can appear), joined
    with a space (all words must be present) and passed as ONE bound parameter."""

    def search(self, conn, query, origin, limit):
        terms = tokenise(query)
        if not terms:
            raise ChatToolError("search_segments needs a word or phrase to look for")
        match = " ".join(f'"{t}"' for t in terms)
        sql = ("SELECT segments_fts.call_id AS call_id, segments_fts.seg_id AS segment_id, s.start_s AS start, "
               "s.end_s AS end, s.role AS role, s.text AS text "
               "FROM segments_fts JOIN segments s ON s.call_id = segments_fts.call_id AND s.idx = segments_fts.seg_id "
               "JOIN calls c ON c.call_id = s.call_id WHERE segments_fts MATCH ?")
        args: list = [match]
        if origin:
            sql += " AND c.origin = ?"
            args.append(origin)
        sql += " ORDER BY rank, s.call_id, s.idx LIMIT ?"
        args.append(limit)
        try:
            return [dict(r) for r in conn.execute(sql, args)]
        except sqlite3.OperationalError as e:                 # no index: an old database
            raise ChatToolError("the search index is missing: run load-db") from e


# ---- the tools -----------------------------------------------------------------------------------------
class ChatTools:
    """Typed, read-only queries over the analytics database."""

    def __init__(self, db_path: str | Path, origin: str | None = None,
                 min_group_size: int = ag.DEFAULT_MIN_GROUP_SIZE, search: SegmentSearch | None = None,
                 products: list[str] | tuple[str, ...] = ()) -> None:
        if origin is not None and origin not in ORIGINS:
            raise ChatToolError("unknown origin")
        self.conn = connect_readonly(db_path)                 # SQLite URI mode=ro: a write attempt fails
        self.conn.execute("PRAGMA query_only = ON")
        self.origin = origin
        self.min_group_size = min_group_size
        self.search = search or FtsSegmentSearch()
        self.scenarios = [r["name"] for r in self.conn.execute("SELECT name FROM scenarios ORDER BY position")]
        self.severities = ag.severity_levels(self.conn)
        # words that may be capitalised in a question without being a person's name
        self.known_names = [*products, *self.scenarios, *self.severities]
        self.backends = [r[0] for r in self.conn.execute("SELECT DISTINCT backend FROM call_analysis ORDER BY 1")]

    def close(self) -> None:
        self.conn.close()

    # ---- what the model is told it may use ----
    def catalog(self) -> dict:
        return {"functions": {n: {"what": d, "arguments": list(a)} for n, (d, a) in FUNCTIONS.items()},
                "allowed": {"scenario": self.scenarios, "severity": self.severities, "outcome": list(OUTCOMES),
                            "backend": self.backends, "origin": [self.origin] if self.origin else list(ORIGINS)},
                "limits": {"limit": f"1 to {max(MAX_LIMIT.values())}, default {DEFAULT_LIMIT}"},
                "call_id": "call_ followed by 16 hex characters, or syn_ followed by digits"}

    # ---- argument checks ----
    def _pick(self, kind: str, value, allowed: list[str]) -> str:
        if not isinstance(value, str):
            raise ChatToolError(f"{kind} must be one of: {', '.join(allowed)}")
        norm = lambda s: re.sub(r"[\s_]+", " ", s.strip().lower())
        for a in allowed:
            if norm(a) == norm(value):
                return a
        raise ChatToolError(f"unknown {kind}; it must be one of: {', '.join(allowed)}")

    def clean(self, function: str, arguments: dict | None) -> dict:
        """The arguments, checked and in canonical form. Raises ChatToolError for anything not allowed."""
        if function not in FUNCTIONS:
            raise ChatToolError("unknown function; the chat can only use: " + ", ".join(FUNCTIONS))
        arguments = arguments or {}
        if not isinstance(arguments, dict):
            raise ChatToolError("arguments must be an object")
        accepted = FUNCTIONS[function][1]
        out: dict = {}
        for name, value in arguments.items():
            if value is None or value == "":
                continue
            if name not in accepted:
                raise ChatToolError(f"{_word(name)} is not an argument of {function}; it takes: {', '.join(accepted)}")
            if name == "origin":
                out[name] = self._pick("origin", value, list(ORIGINS))
                if self.origin and out[name] != self.origin:
                    raise ChatToolError("this chat is pinned to one origin; it cannot look at another")
            elif name == "scenario":
                out[name] = self._pick("scenario", value, self.scenarios)
            elif name == "severity":
                out[name] = self._pick("severity", value, self.severities)
            elif name == "outcome":
                out[name] = self._pick("outcome", value, list(OUTCOMES))
            elif name == "backend":
                out[name] = self._pick("backend", value, self.backends)
            elif name == "limit":
                if isinstance(value, bool) or not (isinstance(value, int) or (isinstance(value, str) and value.strip().isdigit())):
                    raise ChatToolError("limit must be a whole number")
                out[name] = max(1, min(int(value), MAX_LIMIT.get(function, DEFAULT_LIMIT)))      # clamped, not rejected
            elif name == "call_id":
                if not isinstance(value, str) or not CALL_ID.match(value.strip()):
                    raise ChatToolError("call_id must look like call_ plus 16 hex characters, or syn_ plus digits")
                out[name] = value.strip()
            elif name == "query":
                if not isinstance(value, str) or len(value) > MAX_QUERY_CHARS or not tokenise(value):
                    raise ChatToolError(f"query must be a word or phrase of at most {MAX_QUERY_CHARS} characters")
                out[name] = value.strip()
        if function == "get_call_summary" and "call_id" not in out:
            raise ChatToolError("get_call_summary needs a call_id")
        if function == "search_segments" and "query" not in out:
            raise ChatToolError("search_segments needs a query")
        if function in ("list_calls", "top_problems", "search_segments"):
            out.setdefault("limit", DEFAULT_LIMIT)
        return out

    # ---- running a function ----
    def call(self, function: str, arguments: dict | None = None) -> dict:
        args = self.clean(function, arguments)
        result = getattr(self, f"_{function}")(args)
        # What the user typed to search for is never echoed back (not in logs, not in the answer, not on the page):
        # it could be a name or a number. Only its word count is shown.
        shown = {k: (f"<{len(tokenise(v))} words>" if k == "query" else v) for k, v in args.items()}
        log.info("chat tool=%s args=%s call_ids=%d", function, shown, len(result["call_ids"]))
        return {"function": function, "arguments": shown, **_guard(result)}

    def _filters(self, args: dict, scenario: bool = True) -> ag.Filters:
        origin = args.get("origin") or self.origin
        return ag.Filters(origins=(origin,) if origin else (), scenario=args.get("scenario") if scenario else None,
                          backends=(args["backend"],) if args.get("backend") else (),
                          min_group_size=self.min_group_size)

    def _out(self, n: int, call_ids: list[str], data: dict, small: list[str] | None = None) -> dict:
        small = sorted(set(small or []))
        return {"n": n, "call_ids": call_ids, "data": data, "small_groups": small, "counts_only": bool(small)}

    @staticmethod
    def _drop_ids(row: dict) -> dict:
        return {k: v for k, v in row.items() if k not in ("call_ids", "resolved_call_ids", "hold_call_ids",
                                                           "excluded_call_ids", "backends", "asr_backends")}

    def _count_calls(self, a: dict) -> dict:
        rows = ag.drill_down(self.conn, self._filters(a), a.get("severity"), a.get("outcome"))
        ids = [r["call_id"] for r in rows]
        return self._out(len(ids), ids, {"calls": len(ids)})

    def _calls_by_scenario(self, a: dict) -> dict:
        rows = ag.drill_down(self.conn, self._filters(a), a.get("severity"), a.get("outcome"))
        by: dict[str, list[str]] = {}
        for r in rows:
            by.setdefault(r["scenario"], []).append(r["call_id"])
        order = ag._scenario_order(self.conn)
        scenarios = [{"scenario": s, "calls": len(ids)} for s, ids in
                     sorted(by.items(), key=lambda kv: (-len(kv[1]), order.get(kv[0], 999)))]
        return self._out(len(rows), [r["call_id"] for r in rows], {"scenarios": scenarios})

    def _severity_mix(self, a: dict) -> dict:
        rows = ag.severity_mix(self.conn, self._filters(a))
        ids = sorted({c for r in rows for c in r["call_ids"]})
        return self._out(len(ids), ids, {"rows": [self._drop_ids(r) for r in rows]})

    def _resolution_rate(self, a: dict) -> dict:
        f = self._filters(a)
        rows = ag.resolution_rate(self.conn, f)
        overall = ag.summary(self.conn, f)["share_resolved_on_call"]
        ids = sorted({c for r in rows for c in r["call_ids"]})
        small = [r["scenario"] for r in rows if r["small_group"]] + (["overall"] if overall["small_group"] else [])
        return self._out(len(ids), ids, {"definition": ag.resolution_definition(self.min_group_size),
                                         "overall": self._drop_ids(overall), "by_scenario": [self._drop_ids(r) for r in rows]},
                         small)

    def _outcome_mix(self, a: dict) -> dict:
        m = ag.outcome_mix(self.conn, self._filters(a))
        small = [a.get("scenario") or "overall"] if m["small_group"] else []
        return self._out(m["n"], m["call_ids"], {"calls": m["calls"], "outcomes": [self._drop_ids(r) for r in m["rows"]]}, small)

    def _sentiment_change(self, a: dict) -> dict:
        f = self._filters(a)
        rows = ag.sentiment_change(self.conn, f)
        overall = ag.summary(self.conn, f)["avg_sentiment_change"]
        ids = sorted({c for r in rows for c in r["call_ids"]})
        small = [r["scenario"] for r in rows if r["small_group"]] + (["overall"] if overall["small_group"] else [])
        return self._out(len(ids), ids, {"scale": "average end minus start, each from -2 to +2",
                                         "overall": self._drop_ids(overall), "by_scenario": [self._drop_ids(r) for r in rows]},
                         small)

    def _hold_time(self, a: dict) -> dict:
        h = ag.hold_time(self.conn, self._filters(a))
        ids = h["overall"]["call_ids"]
        small = [r["scenario"] for r in h["by_scenario"] if r["small_group"]] + (
            ["overall"] if h["overall"]["small_group"] else [])
        return self._out(len(ids), ids, {"overall": self._drop_ids(h["overall"]),
                                         "by_scenario": [self._drop_ids(r) for r in h["by_scenario"]]}, small)

    def problem_groups(self, a: dict) -> list[dict]:
        """The topic and severity groups behind a top_problems answer, biggest first, each with its call ids."""
        a = {"limit": MAX_LIMIT["top_problems"], **a}
        rows = ag.problem_counts(self.conn, self._filters(a))["by_scenario_severity"]
        return sorted(rows, key=lambda r: (-r["n_problems"], r["scenario"], r["severity"]))[:a["limit"]]

    def _top_problems(self, a: dict) -> dict:
        pc = ag.problem_counts(self.conn, self._filters(a))
        rows = self.problem_groups(a)
        out, ids = [], set()
        for r in rows:
            example = self.conn.execute(
                "SELECT p.description FROM problems p JOIN call_analysis x ON x.call_id = p.call_id "
                "WHERE x.scenario = ? AND p.severity = ? ORDER BY p.call_id, p.idx LIMIT 1",
                (r["scenario"], r["severity"])).fetchone()
            out.append({"scenario": r["scenario"], "severity": r["severity"], "n_problems": r["n_problems"],
                        "n_calls": r["n_calls"], "small_group": r["small"],
                        "example": example[0] if example else None, "quoted": ["example"]})
            ids.update(r["call_ids"])
        return self._out(len(ids), sorted(ids), {"note": pc["note"], "groups": out},
                         [f"{r['scenario']} / {r['severity']}" for r in rows if r["small"]])

    def _evidence(self, call_id: str, limit: int | None = None) -> tuple[list[dict], int]:
        """(verified evidence with segment id and time range, number of unverified items). Never a quote
        that was not found in the transcript."""
        detail = ag.call_detail(self.conn, call_id)
        good = [{k: e[k] for k in ("kind", "ref", "segment_id", "segment_start", "segment_end", "quote")}
                for e in detail["evidence"] if e["verified"]]
        return (good[:limit] if limit else good), sum(not e["verified"] for e in detail["evidence"])

    def _list_calls(self, a: dict) -> dict:
        rows = ag.drill_down(self.conn, self._filters(a), a.get("severity"), a.get("outcome"))
        shown = rows[:a["limit"]]
        calls = []
        for r in shown:
            evidence, _ = self._evidence(r["call_id"], limit=2)
            calls.append({"call_id": r["call_id"], "scenario": r["scenario"], "worst_severity": r["worst_severity"],
                          "outcome": r["outcome"], "evidence": evidence, "quoted": ["evidence.quote"]})
        return self._out(len(rows), [r["call_id"] for r in shown], {"matching": len(rows), "shown": len(shown), "calls": calls})

    def _get_call_summary(self, a: dict) -> dict:
        cid = a["call_id"]
        row = self.conn.execute(
            "SELECT a.call_id, c.origin, a.scenario, a.call_reason, a.worst_severity, a.outcome, a.speech, "
            "a.sentiment_start, a.sentiment_end, c.hold_time_s, c.duration_s FROM call_analysis a "
            "JOIN calls c ON c.call_id = a.call_id WHERE a.call_id = ?", (cid,)).fetchone()
        if row is None or (self.origin and row["origin"] != self.origin):
            raise ChatToolError("no call with that id in this data")
        detail = ag.call_detail(self.conn, cid)
        evidence, unverified = self._evidence(cid)
        data = {k: row[k] for k in ("call_id", "scenario", "worst_severity", "outcome", "speech", "sentiment_start",
                                    "sentiment_end", "hold_time_s", "duration_s")}
        data.update({"call_reason": row["call_reason"],
                     "problems": [{"severity": p["severity"], "description": p["description"]} for p in detail["problems"]],
                     "evidence": evidence, "evidence_not_verified": unverified,
                     "quoted": ["call_reason", "problems.description", "evidence.quote"]})
        return self._out(1, [cid], data)

    def _search_segments(self, a: dict) -> dict:
        rows = self.search.search(self.conn, a["query"], self.origin, a["limit"])
        ids = sorted({r["call_id"] for r in rows})
        return self._out(len(rows), ids, {"matches": [{**r, "quoted": ["text"]} for r in rows],
                                          "query_words": len(tokenise(a["query"]))})
