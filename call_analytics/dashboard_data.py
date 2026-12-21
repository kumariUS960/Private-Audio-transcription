"""Loading and filtering for the dashboard (app/dashboard.py), without any Streamlit code.

Numbers come from aggregates.py only. This module picks the filters and turns results into
labelled chart rows; it computes no totals, averages or rates of its own.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from . import aggregates as ag
from .db import NoDatabase, connect_readonly

# Only one origin is ever shown. Real opens first if present, else the one with the most calls
# (this order breaks ties).
ORIGIN_PREFERENCE = ("real", "synthetic_audio", "synthetic_text")
ORIGIN_LABELS = {"real": "Real recordings", "synthetic_audio": "Synthetic audio (demo clips)",
                 "synthetic_text": "Synthetic transcripts (fixtures)"}
WARNING = "Synthetic data, mock model: numbers are not meaningful"


@dataclass(frozen=True)
class Settings:
    presentation_mode: bool = True
    default_origin: str = "synthetic_text"      # the only origin shown in presentation mode
    show_demo_tag: bool = False


def settings(cfg) -> Settings:
    d = Settings()
    s = Settings(bool(cfg.get("dashboard.presentation_mode", d.presentation_mode)),
                 cfg.get("dashboard.default_origin", d.default_origin),
                 bool(cfg.get("dashboard.show_demo_tag", d.show_demo_tag)))
    if s.default_origin not in ORIGIN_PREFERENCE:
        raise ValueError(f"dashboard.default_origin must be one of {', '.join(ORIGIN_PREFERENCE)}")
    return s


@dataclass
class View:
    origin: str
    scenario: str | None
    agg: dict                                   # aggregates.all_aggregates for this origin and scenario
    scenarios: list[str]                        # all scenarios of this origin, for the pickers
    severity_ranks: dict[str, int]
    outcomes: list[str]
    speech: dict[str, str] = field(default_factory=dict)      # call_id -> speech status
    failed: dict = field(default_factory=dict)                # aggregates.failed_recordings (all origins)


def origin_options(db_path: str | Path) -> tuple[list[str], str | None]:
    """(origins present, the one to open first). Empty when there is no data. Raises NoDatabase."""
    conn = connect_readonly(db_path)
    try:
        counts = ag.origin_counts(conn)
    finally:
        conn.close()
    ordered = [o for o in ORIGIN_PREFERENCE if o in counts]
    if not ordered:
        return [], None
    return ordered, "real" if "real" in counts else max(ordered, key=counts.get)


def _filters(origin: str, scenario: str | None, min_group_size: int) -> ag.Filters:
    if not origin:                              # an empty tuple would mean "all origins mixed"
        raise ValueError("the dashboard shows exactly one origin at a time")
    return ag.Filters(origins=(origin,), scenario=scenario or None, min_group_size=min_group_size)


def load_view(db_path: str | Path, origin: str, scenario: str | None = None,
              min_group_size: int = ag.DEFAULT_MIN_GROUP_SIZE) -> View:
    f = _filters(origin, scenario, min_group_size)
    conn = connect_readonly(db_path)
    try:
        speech = {r["call_id"]: r["speech"] for r in ag.drill_down(conn, f)}
        return View(origin=origin, scenario=scenario or None, agg=ag.all_aggregates(conn, f),
                    scenarios=ag.scenarios_present(conn, f), severity_ranks=ag.severity_ranks(conn),
                    outcomes=ag.outcomes_present(conn, f), speech=speech, failed=ag.failed_recordings(conn))
    finally:
        conn.close()


def drill(db_path: str | Path, origin: str, scenario: str | None = None, severity: str | None = None,
          outcome: str | None = None, limit: int = 25, offset: int = 0) -> tuple[list[dict], list[str]]:
    """(one page of calls with problems and quotes, every matching call id)."""
    conn = connect_readonly(db_path)
    try:
        f = _filters(origin, scenario, ag.DEFAULT_MIN_GROUP_SIZE)
        rows = ag.drill_down(conn, f, severity, outcome)
        page = [{**r, **ag.call_detail(conn, r["call_id"])} for r in rows[offset:offset + limit]]
        return page, [r["call_id"] for r in rows]
    finally:
        conn.close()


def warning_reasons(view: View) -> list[str]:
    """Why the numbers must not be trusted. Empty for real data analysed by real models."""
    reasons = []
    if view.origin != "real":
        reasons.append(f"data: {ORIGIN_LABELS.get(view.origin, view.origin)}")
    for label, key in (("transcription model", "asr_backends"), ("analysis model", "backends")):
        bad = [b for b in view.agg[key] if "mock" in b.lower() or "unknown" in b.lower()]
        if bad:
            reasons.append(f"{label}: {', '.join(bad)}")
    return reasons


def local_css(css: str) -> str:
    """The brand stylesheet without anything fetched from the internet (its web font import)."""
    css = re.sub(r"@import[^\n]*\n", "", css)
    return re.sub(r"url\(\s*['\"]?(?:https?:)?//[^)]*\)", "none", css)


def about_lines(view: View) -> list[tuple[str, str]]:
    """What the "About this data" panel says about where the numbers come from."""
    return [("Origin", ORIGIN_LABELS.get(view.origin, view.origin)),
            ("Analysis backend", ", ".join(view.agg["backends"]) or "none"),
            ("Transcription backend", ", ".join(view.agg["asr_backends"]) or "none"),
            ("Failed recordings", failed_text(view.failed))]


def failed_text(failed: dict) -> str:
    if not failed or not failed.get("total"):
        return "none"
    stages = ", ".join(f"{k} {v}" for k, v in failed["by_stage"].items())
    return f"{failed['total']} ({stages}); they are not in these numbers"


def small_group_rule(min_group_size: int) -> str:
    return f"Percentages and averages need at least {min_group_size} calls. Smaller groups show counts only."


# ---- labelled rows for cards and charts ----------------------------------------------
def pct(value: float) -> str:
    return f"{value:.0%}"


def signed(value: float) -> str:
    return f"{value:+.2f}" if value else "0.00"


def cards(view: View) -> list[dict]:
    """The five cards: {label, value, note, call_ids}. Small groups show counts, never a ratio."""
    s = view.agg["summary"]

    def share(label: str, key: str) -> dict:
        c = s[key]
        counts = f"{c['count']} of {c['n']} calls"
        if c["value"] is None:
            return {"label": label, "value": f"{c['count']} of {c['n']}", "note": "too few calls for a %",
                    "call_ids": c["call_ids"]}
        return {"label": label, "value": pct(c["value"]), "note": counts, "call_ids": c["call_ids"]}

    def average(label: str, key: str, fmt) -> dict:
        c = s[key]
        if c["value"] is None:
            return {"label": label, "value": f"n={c['n']}", "note": "too few calls for an average",
                    "call_ids": c["call_ids"]}
        return {"label": label, "value": fmt(c["value"]), "note": f"n={c['n']} calls", "call_ids": c["call_ids"]}

    total = s["calls_analysed"]
    return [{"label": "Calls analysed", "value": str(total["value"]), "note": f"n={total['n']} calls",
             "call_ids": total["call_ids"]},
            share("Resolved on the call", "share_resolved_on_call"),
            average("Avg sentiment change", "avg_sentiment_change", signed),
            share("With a Critical problem", "share_critical"),
            average("Avg hold time", "avg_hold_time_s", lambda v: f"{v:.0f} s")]


def _by_volume(view: View, rows: list[dict]) -> list[dict]:
    """Every chart lists scenarios in the same order as "Calls by scenario"."""
    order = {r["scenario"]: i for i, r in enumerate(view.agg["calls_by_scenario"])}
    return sorted(rows, key=lambda r: order.get(r["scenario"], len(order)))


def calls_rows(view: View) -> list[dict]:
    return [{"scenario": r["scenario"], "value": r["calls"], "n": r["calls"],
             "label": f"{r['calls']} call{'' if r['calls'] == 1 else 's'}", "call_ids": r["call_ids"]}
            for r in view.agg["calls_by_scenario"]]


def severity_rows(view: View) -> list[dict]:
    totals = {r["scenario"]: r["calls"] for r in view.agg["calls_by_scenario"]}
    return [{"scenario": r["scenario"], "severity": r["severity"], "value": r["calls"], "n": totals[r["scenario"]],
             "rank": view.severity_ranks.get(r["severity"], len(view.severity_ranks)), "call_ids": r["call_ids"]}
            for r in view.agg["severity_mix"]]


def resolution_rows(view: View) -> list[dict]:
    out = []
    for r in view.agg["resolution_rate"]:
        label = (f"{r['resolved']} of {r['n']} (too few for a %)" if r["rate"] is None
                 else f"{pct(r['rate'])}  ({r['resolved']} of {r['n']})")
        out.append({"scenario": r["scenario"], "value": r["rate"], "n": r["n"], "label": label,
                    "call_ids": r["call_ids"]})
    return _by_volume(view, out)


def sentiment_rows(view: View) -> list[dict]:
    out = []
    for r in view.agg["sentiment_change"]:
        label = (f"n={r['n']} (too few to average)" if r["avg_change"] is None
                 else f"{signed(r['avg_change'])}  (n={r['n']})")
        out.append({"scenario": r["scenario"], "value": r["avg_change"], "n": r["n"], "label": label,
                    "start": r["avg_start"], "end": r["avg_end"], "call_ids": r["call_ids"]})
    return _by_volume(view, out)


def hold_rows(view: View) -> list[dict]:
    out = []
    for r in view.agg["hold_time"]["by_scenario"]:
        label = (f"n={r['n']}, {r['calls_with_hold']} with hold" if r["avg_hold_time_s"] is None
                 else f"{r['avg_hold_time_s']:.0f} s  (n={r['n']})")
        out.append({"scenario": r["scenario"], "value": r["avg_hold_time_s"], "n": r["n"], "label": label,
                    "call_ids": r["call_ids"]})
    return _by_volume(view, out)


def excluded_from_sentiment(view: View) -> list[dict]:
    ids = view.agg["summary"]["avg_sentiment_change"]["excluded_call_ids"]
    reasons = {"no_customer_speech": "no customer speech", "roles_unknown": "speaker roles unknown (mono)"}
    return [{"call_id": c, "reason": reasons.get(view.speech.get(c), view.speech.get(c) or "no sentiment")}
            for c in ids]
