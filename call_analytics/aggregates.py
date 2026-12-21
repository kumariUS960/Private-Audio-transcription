"""Every number the CLI and the dashboard show, computed here from data/analytics.sqlite.

Nothing is recomputed elsewhere, so `python -m call_analytics aggregates` and the dashboard
always agree. Every result takes the same filters (origin, scenario, backend) and carries:
  * the call ids behind each number, so it can be traced;
  * `n`, the number of calls a percentage or average was computed over;
  * `backends` and `asr_backends`, the analysis and transcription backends (mock or real model
    names) present in it.

Small groups (config aggregates.min_group_size, default 5): when n is below it, percentages
and averages are None and `small_group` is True. Counts and call ids are always returned.

Sentiment averages leave out calls without sentiment (no customer speech, unknown roles).
No query returns agent names, ids or rankings; the database does not hold them.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, replace
from typing import Iterable

from .manifest import ORIGINS

DEFAULT_MIN_GROUP_SIZE = 5

# THE definition of the resolution rate. The dashboard and CLI show this text.
RESOLUTION_DEFINITION = (
    "Resolution rate = calls whose outcome is resolved_on_call, divided by the analysed calls in the group that "
    "had customer speech.\n"
    "- Escalated, callback promised, unresolved and any unrecognised outcome count in the denominator, not in the "
    "numerator.\n"
    "- Calls with no customer speech are left out of both: there was nobody whose problem could be resolved.\n"
    "- Calls with unknown roles (mono recordings) are included: the conversation exists.\n"
    "- The outcome is the analysis model's reading of the call. It does not check that the problem stayed fixed.\n"
    "- Groups smaller than {min_group_size} calls show counts only, no percentage."
)


def resolution_definition(min_group_size: int = DEFAULT_MIN_GROUP_SIZE) -> str:
    return RESOLUTION_DEFINITION.format(min_group_size=min_group_size)


@dataclass(frozen=True)
class Filters:
    origins: tuple[str, ...] = ()           # empty: all
    scenario: str | None = None
    backends: tuple[str, ...] = ()          # analysis backends; empty: all
    asr_backends: tuple[str, ...] = ()      # transcription backends; empty: all
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE

    def __post_init__(self):
        object.__setattr__(self, "origins", tuple(self.origins or ()))
        object.__setattr__(self, "backends", tuple(self.backends or ()))
        object.__setattr__(self, "asr_backends", tuple(self.asr_backends or ()))
        bad = [o for o in self.origins if o not in ORIGINS]
        if bad:
            raise ValueError(f"unknown origin {bad[0]!r}; use one of {', '.join(ORIGINS)}")

    def where(self) -> tuple[str, list]:
        sql, args = "", []
        for col, values in (("c.origin", self.origins), ("a.backend", self.backends),
                            ("c.asr_backend", self.asr_backends),
                            ("a.scenario", (self.scenario,) if self.scenario else ())):
            if values:
                sql += f" AND {col} IN ({', '.join('?' * len(values))})"
                args += list(values)
        return sql, args

    def share(self, part: int, n: int) -> float | None:
        return round(part / n, 3) if n >= max(1, self.min_group_size) else None

    def average(self, value: float | None, n: int) -> float | None:
        return round(value, 2) if value is not None and n >= max(1, self.min_group_size) else None

    def small(self, n: int) -> bool:
        return n < self.min_group_size


BASE = "FROM call_analysis a JOIN calls c ON c.call_id = a.call_id WHERE 1=1"
HAS_CUSTOMER = "(a.speech IS NULL OR a.speech != 'no_customer_speech')"


def _rows(conn: sqlite3.Connection, select: str, f: Filters, tail: str = "") -> list[sqlite3.Row]:
    where, args = f.where()
    return conn.execute(f"SELECT {select} {BASE}{where} {tail}", args).fetchall()


def _split(value: str | None) -> list[str]:
    return sorted(set(value.split(","))) if value else []


def _scenario_order(conn) -> dict[str, int]:
    return {r["name"]: r["position"] for r in conn.execute("SELECT name, position FROM scenarios")}


def backends_present(conn, f: Filters = Filters()) -> list[str]:
    return sorted(r["backend"] for r in _rows(conn, "DISTINCT a.backend", f))


def asr_backends_present(conn, f: Filters = Filters()) -> list[str]:
    return sorted(r["asr_backend"] for r in _rows(conn, "DISTINCT c.asr_backend", f))


def origin_counts(conn) -> dict[str, int]:
    return {r[0]: r[1] for r in conn.execute("SELECT origin, COUNT(*) FROM calls GROUP BY origin")}


def origins_present(conn) -> list[str]:
    found = {r[0] for r in conn.execute("SELECT DISTINCT origin FROM calls")}
    return [o for o in ORIGINS if o in found]


def scenarios_present(conn, f: Filters = Filters()) -> list[str]:
    order = _scenario_order(conn)
    names = [r["scenario"] for r in _rows(conn, "DISTINCT a.scenario", replace(f, scenario=None))]
    return sorted((n for n in names if n), key=lambda n: order.get(n, 999))


def severity_levels(conn) -> list[str]:
    """Severity names, most severe first, as they appear in the data."""
    rows = conn.execute("SELECT severity, MIN(severity_rank) r FROM problems GROUP BY severity ORDER BY r, severity")
    return [r["severity"] for r in rows]


def failed_recordings(conn) -> dict:
    """Recordings that failed a stage when the database was loaded: {"total": n, "by_stage": {...}}.
    They are not calls here and are in no other number. An older database without the table has none."""
    try:
        by_stage = {r["stage"]: r["n"] for r in conn.execute("SELECT stage, n FROM failed_recordings ORDER BY stage")}
    except sqlite3.OperationalError:
        by_stage = {}
    return {"total": sum(by_stage.values()), "by_stage": by_stage}


def calls_by_scenario(conn, f: Filters = Filters()) -> list[dict]:
    rows = _rows(conn, "a.scenario, COUNT(*) n, GROUP_CONCAT(a.call_id) ids, GROUP_CONCAT(a.backend) be, GROUP_CONCAT(c.asr_backend) asr", f,
                 "GROUP BY a.scenario")
    order = _scenario_order(conn)
    return sorted(({"scenario": r["scenario"], "calls": r["n"], "call_ids": _split(r["ids"]),
                    "backends": _split(r["be"]), "asr_backends": _split(r["asr"])} for r in rows),
                  key=lambda d: (-d["calls"], order.get(d["scenario"], 999)))


def severity_mix(conn, f: Filters = Filters()) -> list[dict]:
    """Counts per scenario and worst severity: each call once, by its most severe problem."""
    rows = _rows(conn, "a.scenario, a.worst_severity sev, a.worst_severity_rank rk, COUNT(*) n, "
                       "GROUP_CONCAT(a.call_id) ids, GROUP_CONCAT(a.backend) be, GROUP_CONCAT(c.asr_backend) asr", f,
                 "GROUP BY a.scenario, a.worst_severity")
    order = _scenario_order(conn)
    rows = sorted(rows, key=lambda r: (order.get(r["scenario"], 999), 99 if r["rk"] is None else r["rk"]))
    return [{"scenario": r["scenario"], "severity": r["sev"], "calls": r["n"], "call_ids": _split(r["ids"]),
             "backends": _split(r["be"]), "asr_backends": _split(r["asr"])} for r in rows]


PROBLEM_COUNTS_NOTE = (
    "Problem-level counts: one row per problem, so a call with two problems counts twice in n_problems. "
    "n_calls is the number of different calls that have at least one problem in the group, so n_problems >= n_calls. "
    "Across severities the n_calls overlap (a call with a Critical and a High problem is in both); the call-level "
    "severity mix counts each call once, by its worst problem. Counts only: no percentages.")


def problem_counts(conn, f: Filters = Filters()) -> dict:
    """Problems per scenario and per severity, with n_problems and n_calls side by side.

    Kept apart from the call-level aggregates, whose `calls` count each call once. Every row lists the
    calls behind it. Nothing here is a share or an average, so min_group_size does not hide anything;
    `small` tells the reader the group has fewer calls than min_group_size."""
    where, args = f.where()
    order = _scenario_order(conn)

    def rows(select: str, group: str) -> list[sqlite3.Row]:
        return conn.execute(
            f"SELECT {select}, COUNT(*) n_problems, COUNT(DISTINCT p.call_id) n_calls, "
            f"GROUP_CONCAT(DISTINCT p.call_id) ids, GROUP_CONCAT(DISTINCT a.backend) be, "
            f"GROUP_CONCAT(DISTINCT c.asr_backend) asr "
            f"FROM problems p JOIN call_analysis a ON a.call_id = p.call_id JOIN calls c ON c.call_id = a.call_id "
            f"WHERE 1=1{where} GROUP BY {group}", args).fetchall()

    def row(r, **keys) -> dict:
        ids = _split(r["ids"])
        return {**keys, "n_problems": r["n_problems"], "n_calls": r["n_calls"], "call_ids": ids,
                "small": f.small(r["n_calls"]), "backends": _split(r["be"]), "asr_backends": _split(r["asr"])}

    by_scenario = sorted((row(r, scenario=r["scenario"]) for r in rows("a.scenario", "a.scenario")),
                         key=lambda d: (-d["n_problems"], order.get(d["scenario"], 999)))
    by_severity = [row(r, severity=r["severity"]) for r in
                   sorted(rows("p.severity, MIN(p.severity_rank) rk", "p.severity"), key=lambda r: r["rk"])]
    both = sorted(rows("a.scenario, p.severity, MIN(p.severity_rank) rk", "a.scenario, p.severity"),
                  key=lambda r: (order.get(r["scenario"], 999), r["rk"]))
    total = conn.execute(
        f"SELECT COUNT(*) n_problems, COUNT(DISTINCT p.call_id) n_calls, GROUP_CONCAT(DISTINCT p.call_id) ids "
        f"FROM problems p JOIN call_analysis a ON a.call_id = p.call_id JOIN calls c ON c.call_id = a.call_id "
        f"WHERE 1=1{where}", args).fetchone()
    return {"note": PROBLEM_COUNTS_NOTE,
            "total": {"n_problems": total["n_problems"], "n_calls": total["n_calls"], "call_ids": _split(total["ids"])},
            "by_scenario": by_scenario, "by_severity": by_severity,
            "by_scenario_severity": [row(r, scenario=r["scenario"], severity=r["severity"]) for r in both]}


def resolution_rate(conn, f: Filters = Filters()) -> list[dict]:
    """Per scenario, by RESOLUTION_DEFINITION. `calls` = all calls, `n` = the denominator."""
    rows = _rows(conn,
                 f"a.scenario, COUNT(*) calls, SUM({HAS_CUSTOMER}) n, "
                 f"SUM({HAS_CUSTOMER} AND a.resolved_on_call) resolved, GROUP_CONCAT(a.backend) be, GROUP_CONCAT(c.asr_backend) asr, "
                 f"GROUP_CONCAT(CASE WHEN {HAS_CUSTOMER} THEN a.call_id END) ids, "
                 f"GROUP_CONCAT(CASE WHEN {HAS_CUSTOMER} AND a.resolved_on_call THEN a.call_id END) rids, "
                 f"GROUP_CONCAT(CASE WHEN NOT {HAS_CUSTOMER} THEN a.call_id END) xids", f, "GROUP BY a.scenario")
    order = _scenario_order(conn)
    return sorted(({"scenario": r["scenario"], "calls": r["calls"], "n": r["n"], "resolved": r["resolved"],
                    "rate": f.share(r["resolved"], r["n"]), "small_group": f.small(r["n"]),
                    "call_ids": _split(r["ids"]), "resolved_call_ids": _split(r["rids"]),
                    "excluded_call_ids": _split(r["xids"]), "backends": _split(r["be"]), "asr_backends": _split(r["asr"])} for r in rows),
                  key=lambda d: order.get(d["scenario"], 999))


def sentiment_change(conn, f: Filters = Filters()) -> list[dict]:
    """Average start, end and change (end minus start) per scenario. `n` = calls with sentiment."""
    rows = _rows(conn,
                 "a.scenario, COUNT(*) calls, COUNT(a.sentiment_change) n, AVG(a.sentiment_start) s, "
                 "AVG(a.sentiment_end) e, AVG(a.sentiment_change) d, GROUP_CONCAT(a.backend) be, GROUP_CONCAT(c.asr_backend) asr, "
                 "GROUP_CONCAT(CASE WHEN a.sentiment_change IS NOT NULL THEN a.call_id END) ids, "
                 "GROUP_CONCAT(CASE WHEN a.sentiment_change IS NULL THEN a.call_id END) xids", f,
                 "GROUP BY a.scenario")
    order = _scenario_order(conn)
    return sorted(({"scenario": r["scenario"], "calls": r["calls"], "n": r["n"],
                    "avg_start": f.average(r["s"], r["n"]), "avg_end": f.average(r["e"], r["n"]),
                    "avg_change": f.average(r["d"], r["n"]), "small_group": f.small(r["n"]),
                    "call_ids": _split(r["ids"]), "excluded_call_ids": _split(r["xids"]),
                    "backends": _split(r["be"]), "asr_backends": _split(r["asr"])} for r in rows), key=lambda d: order.get(d["scenario"], 999))


def hold_time(conn, f: Filters = Filters()) -> dict:
    """Average hold time over all calls, and per scenario; with the calls that had any hold."""
    def shape(r) -> dict:
        return {"calls": r["n"], "n": r["n"], "avg_hold_time_s": f.average(r["avg_hold"], r["n"]),
                "small_group": f.small(r["n"]), "calls_with_hold": r["with_hold"], "call_ids": _split(r["ids"]),
                "hold_call_ids": _split(r["hids"]), "backends": _split(r["be"]), "asr_backends": _split(r["asr"])}

    cols = ("COUNT(*) n, AVG(c.hold_time_s) avg_hold, SUM(c.hold_time_s > 0) with_hold, "
            "GROUP_CONCAT(a.backend) be, GROUP_CONCAT(c.asr_backend) asr, GROUP_CONCAT(a.call_id) ids, "
            "GROUP_CONCAT(CASE WHEN c.hold_time_s > 0 THEN a.call_id END) hids")
    overall = _rows(conn, cols, f)
    order = _scenario_order(conn)
    by_scenario = [{"scenario": r["g"], **shape(r)}
                   for r in _rows(conn, f"a.scenario g, {cols}", f, "GROUP BY a.scenario")]
    empty = {"calls": 0, "n": 0, "avg_hold_time_s": None, "small_group": True, "calls_with_hold": 0,
             "call_ids": [], "hold_call_ids": [], "backends": [], "asr_backends": []}
    return {"overall": shape(overall[0]) if overall and overall[0]["n"] else empty,
            "by_scenario": sorted(by_scenario, key=lambda d: order.get(d["scenario"], 999))}


def summary(conn, f: Filters = Filters()) -> dict:
    """The five dashboard cards. Each: value (None for small groups), count, n, call ids."""
    rows = _rows(conn, "a.call_id, a.resolved_on_call, a.sentiment_change, a.worst_severity_rank, a.speech, "
                       "a.backend, c.asr_backend, c.hold_time_s, c.origin", f)
    n = len(rows)
    ids = sorted(r["call_id"] for r in rows)
    talked = [r for r in rows if r["speech"] != "no_customer_speech"]
    resolved = sorted(r["call_id"] for r in talked if r["resolved_on_call"])
    scored = [r for r in rows if r["sentiment_change"] is not None]
    critical = sorted(r["call_id"] for r in rows if r["worst_severity_rank"] == 0)
    total_change = sum(r["sentiment_change"] for r in scored)
    total_hold = sum(r["hold_time_s"] for r in rows)

    def card(value, count, size, call_ids, **extra):
        return {"value": value, "count": count, "n": size, "small_group": f.small(size), "call_ids": call_ids, **extra}

    return {
        "calls_analysed": {"value": n, "n": n, "call_ids": ids},
        "share_resolved_on_call": card(
            f.share(len(resolved), len(talked)), len(resolved), len(talked), resolved,
            excluded_call_ids=sorted(r["call_id"] for r in rows if r["speech"] == "no_customer_speech")),
        "avg_sentiment_change": card(
            f.average(total_change / len(scored) if scored else None, len(scored)), len(scored), len(scored),
            sorted(r["call_id"] for r in scored),
            excluded_call_ids=sorted(r["call_id"] for r in rows if r["sentiment_change"] is None)),
        "share_critical": card(f.share(len(critical), n), len(critical), n, critical),
        "avg_hold_time_s": card(f.average(total_hold / n if n else None, n), n, n, ids),
        "by_origin": {o: sum(r["origin"] == o for r in rows) for o in ORIGINS},
        "backends": sorted({r["backend"] for r in rows}),
        "asr_backends": sorted({r["asr_backend"] for r in rows}),
    }


def drill_down(conn, f: Filters = Filters(), severity: str | None = None, outcome: str | None = None) -> list[dict]:
    """The calls behind any bar: the shared filters, plus worst severity and outcome."""
    where, args = f.where()
    for col, val in (("a.worst_severity", severity), ("a.outcome", outcome)):
        if val:
            where += f" AND {col} = ?"
            args.append(val)
    rows = conn.execute(f"SELECT a.call_id, c.origin, a.scenario, a.worst_severity, a.outcome, a.call_reason, "
                        f"a.speech, a.backend, c.asr_backend, a.sentiment_start, a.sentiment_end, c.hold_time_s, c.duration_s "
                        f"{BASE}{where} ORDER BY a.call_id", args).fetchall()
    return [dict(r) for r in rows]


def call_detail(conn, call_id: str) -> dict:
    """One call's problems and evidence quotes (redacted text only)."""
    problems = [dict(r) for r in conn.execute(
        "SELECT idx, description, severity FROM problems WHERE call_id=? ORDER BY severity_rank, idx", (call_id,))]
    evidence = []
    for r in conn.execute(
            "SELECT e.kind, e.ref, e.label, e.quote, e.match, e.verified, e.segment_id, e.segment_start, e.segment_end, "
            "s.text AS segment_text FROM evidence e LEFT JOIN segments s ON s.call_id = e.call_id AND s.idx = e.segment_id "
            "WHERE e.call_id=? ORDER BY e.kind, CASE e.ref WHEN 'start' THEN 0 WHEN 'middle' THEN 1 WHEN 'end' THEN 2 "
            "ELSE CAST(e.ref AS INTEGER) END", (call_id,)):
        e = dict(r)
        segment_text = e.pop("segment_text")
        e["verified"] = bool(e["verified"])
        if not e["verified"]:       # the one place evidence is read: an unverified quote is never handed on
            e["quote"] = e["segment_id"] = e["segment_start"] = e["segment_end"] = None
        else:                       # show the whole redacted line, not the model's fragment of it
            e["quote"] = cap_text(segment_text) if segment_text else None
        evidence.append(e)
    return {"call_id": call_id, "problems": problems, "evidence": evidence}


QUOTE_CAP = 200


def cap_text(text: str, limit: int = QUOTE_CAP) -> str:
    """A transcript line for display: whole if short, else cut at a word boundary and marked with ..."""
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    cut = text[:limit + 1].rsplit(" ", 1)[0] if " " in text[:limit + 1] else text[:limit]
    return cut.rstrip(" ,;:.") + " ..."


def outcome_mix(conn, f: Filters = Filters()) -> dict:
    """How the calls ended. Every analysed call counts once; `share` is None below min_group_size (counts only)."""
    rows = _rows(conn, "a.call_id, a.outcome", f)
    n = len(rows)
    by: dict[str, list[str]] = {}
    for r in rows:
        by.setdefault(r["outcome"] or "unknown", []).append(r["call_id"])
    return {"calls": n, "n": n, "small_group": f.small(n), "call_ids": sorted(r["call_id"] for r in rows),
            "rows": [{"outcome": o, "calls": len(ids), "share": f.share(len(ids), n), "call_ids": sorted(ids)}
                     for o, ids in sorted(by.items(), key=lambda kv: (-len(kv[1]), kv[0]))]}


def call_segments(conn, call_id: str) -> list[dict]:
    """The redacted transcript of one call, in order: id, start, end, role, text. Tags like [Music] are
    included with role None. This is the text the evidence ids point into."""
    return [dict(r) for r in conn.execute(
        "SELECT idx AS id, start_s AS start, end_s AS end, role, is_tag, text FROM segments "
        "WHERE call_id=? ORDER BY idx", (call_id,))]


def all_aggregates(conn, f: Filters = Filters()) -> dict:
    return {"origins": list(f.origins or ORIGINS), "scenario": f.scenario,
            "backends": backends_present(conn, f), "asr_backends": asr_backends_present(conn, f),
            "min_group_size": f.min_group_size,
            "resolution_definition": resolution_definition(f.min_group_size), "summary": summary(conn, f),
            "calls_by_scenario": calls_by_scenario(conn, f), "severity_mix": severity_mix(conn, f),
            "resolution_rate": resolution_rate(conn, f), "sentiment_change": sentiment_change(conn, f),
            "hold_time": hold_time(conn, f), "problem_counts": problem_counts(conn, f)}


def severity_ranks(conn) -> dict[str, int]:
    """Severity name -> rank (0 is the most severe), so a level keeps its colour under any filter."""
    rows = conn.execute("SELECT severity, MIN(severity_rank) r FROM problems GROUP BY severity ORDER BY r, severity")
    return {r["severity"]: r["r"] for r in rows}


def outcomes_present(conn, f: Filters = Filters()) -> list[str]:
    return sorted(r["outcome"] for r in _rows(conn, "DISTINCT a.outcome", f) if r["outcome"])
