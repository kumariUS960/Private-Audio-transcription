"""M6: the analytics database (SQLite) and the aggregate queries the dashboard uses.

    python -m call_analytics load-db                    # (re)build from the analysis files
    python -m call_analytics aggregates [--origin real] [--json]

Built only from redacted data: the analysis files (paths.analysis) and the redacted transcripts
(paths.transcripts); never the restricted raw folder. `load-db` is idempotent: each call's rows
are replaced, and calls whose analysis file is gone are removed, so the database always mirrors
the analysis folder.

No agent identifiers anywhere: no agent names or ids, and no file names either (a real
recording's file name can hold a name). Calls are identified by call_id only. Nothing is ranked
by agent; agent_behaviours are only counted across calls.

Queries live in aggregates.py. The database is derived data: when its layout changes
(SCHEMA_VERSION), the next connect drops the tables and `load-db` rebuilds them.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .config import Config
from .safe import logged_stage
from .manifest import ORIGINS

SCHEMA_VERSION = 4
TABLES = ("evidence", "problems", "segments", "segments_fts", "call_analysis", "calls", "scenarios",
          "failed_recordings")

BEHAVIOURS = ("verified_identity", "acknowledged_problem", "explained_cause", "set_expectations",
              "offered_alternative", "summarised_next_steps")

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS scenarios (
    name          TEXT PRIMARY KEY,
    description   TEXT,
    position      INTEGER NOT NULL,          -- order in config/scenarios.yaml
    kind          TEXT NOT NULL CHECK (kind IN ('scenario', 'other', 'unclassified')),
    list_version  TEXT
);
CREATE TABLE IF NOT EXISTS calls (
    call_id             TEXT PRIMARY KEY,
    origin              TEXT NOT NULL CHECK (origin IN ({", ".join(f"'{o}'" for o in ORIGINS)})),
    synthetic           INTEGER NOT NULL,
    source_type         TEXT,
    duration_s          REAL,
    channels            INTEGER,
    sample_rate_hz      INTEGER,
    transcription_mode  TEXT,
    asr_model           TEXT,               -- the gateway alias used
    asr_backend         TEXT NOT NULL,      -- the model behind it, "fixture" (hand written), or unknown
    redaction           TEXT,
    redaction_count     INTEGER NOT NULL DEFAULT 0,
    hold_time_s         REAL,
    hold_method         TEXT,
    agent_talk_s        REAL,
    customer_talk_s     REAL,
    loaded_at           TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS segments (
    call_id   TEXT NOT NULL REFERENCES calls (call_id) ON DELETE CASCADE,
    idx       INTEGER NOT NULL,
    start_s   REAL NOT NULL,
    end_s     REAL NOT NULL,
    role      TEXT,                          -- agent, customer, unknown; NULL for tags like [Music]
    is_tag    INTEGER NOT NULL,
    text      TEXT NOT NULL,                 -- redacted
    PRIMARY KEY (call_id, idx)
);
-- Full-text index over the REDACTED segment text only (built from the segments table by load-db).
-- The chat searches it; the porter tokenizer lets "refunds" find "refund".
CREATE VIRTUAL TABLE IF NOT EXISTS segments_fts USING fts5(
    text, call_id UNINDEXED, seg_id UNINDEXED, tokenize = 'porter unicode61');
CREATE TABLE IF NOT EXISTS failed_recordings (  -- from the manifest at load time: recordings that failed a stage
    stage  TEXT PRIMARY KEY,                -- transcribe, redact or analyse
    n      INTEGER NOT NULL                 -- how many failed there; they are not in any number here
);
CREATE TABLE IF NOT EXISTS call_analysis (
    call_id                 TEXT PRIMARY KEY REFERENCES calls (call_id) ON DELETE CASCADE,
    scenario                TEXT REFERENCES scenarios (name),
    call_reason             TEXT,
    outcome                 TEXT,
    resolved_on_call        INTEGER NOT NULL,
    confirmed_with_customer INTEGER,
    worst_severity          TEXT,
    worst_severity_rank     INTEGER,         -- 0 = most severe, order of config/severity.yaml
    problem_count           INTEGER NOT NULL,
    speech                  TEXT,            -- customer_present, no_customer_speech, roles_unknown
    sentiment_start         INTEGER,         -- NULL when there is no sentiment (see speech)
    sentiment_middle        INTEGER,
    sentiment_end           INTEGER,
    sentiment_change        INTEGER,         -- end minus start
    {", ".join(f"{b} INTEGER" for b in BEHAVIOURS)},
    quotes_found            INTEGER,
    quotes_total            INTEGER,
    flags                   TEXT,            -- JSON list
    model                   TEXT,            -- the gateway alias used
    backend                 TEXT NOT NULL,   -- the model behind it: mock-llm, a real model name, or unknown
    prompt_version          TEXT,
    severity_rubric_version TEXT,
    scenario_list_version   TEXT,
    analysed_at             TEXT
);
CREATE TABLE IF NOT EXISTS problems (
    call_id        TEXT NOT NULL REFERENCES calls (call_id) ON DELETE CASCADE,
    idx            INTEGER NOT NULL,
    description    TEXT,
    severity       TEXT,
    severity_rank  INTEGER,
    PRIMARY KEY (call_id, idx)
);
CREATE TABLE IF NOT EXISTS evidence (
    call_id        TEXT NOT NULL REFERENCES calls (call_id) ON DELETE CASCADE,
    kind           TEXT NOT NULL CHECK (kind IN ('problem', 'resolution_step', 'sentiment')),
    ref            TEXT NOT NULL,            -- problem/step index, or start/middle/end
    label          TEXT,                     -- the step's action, or the sentiment score
    quote          TEXT NOT NULL,            -- redacted text, as the model quoted it
    claimed_start  REAL,
    match          TEXT,                     -- exact, normalised, wrong_speaker, not_found
    verified       INTEGER NOT NULL DEFAULT 0, -- 1 only if the quote was found in the right speaker's line
    segment_id     INTEGER,                  -- the transcript segment it was found in (NULL if not verified)
    segment_start  REAL,
    segment_end    REAL,
    PRIMARY KEY (call_id, kind, ref)
);
CREATE INDEX IF NOT EXISTS calls_origin ON calls (origin);
CREATE INDEX IF NOT EXISTS analysis_scenario ON call_analysis (scenario);
"""


def connect(path: str | Path) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    if conn.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
        conn.execute("PRAGMA foreign_keys = OFF")
        for table in TABLES:
            conn.execute(f"DROP TABLE IF EXISTS {table}")
        conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    conn.commit()
    return conn


# ---- loading ------------------------------------------------------------------------
@dataclass
class LoadSummary:
    loaded: int = 0
    removed: int = 0
    skipped: list[str] = field(default_factory=list)
    failed: int = 0                                           # recordings that failed a pipeline stage (manifest)
    failed_by_stage: dict[str, int] = field(default_factory=dict)

    def line(self) -> str:
        skip = f", skipped {len(self.skipped)} ({'; '.join(self.skipped[:3])})" if self.skipped else ""
        failed = (f", {self.failed} recording{'s' if self.failed != 1 else ''} failed and not included ("
                  + ", ".join(f"{k} {v}" for k, v in sorted(self.failed_by_stage.items())) + ")") if self.failed else ""
        return f"loaded {self.loaded} calls, removed {self.removed}{skip}{failed}"


def load_scenarios_table(conn: sqlite3.Connection, scenarios) -> None:
    conn.execute("DELETE FROM scenarios WHERE name NOT IN (SELECT DISTINCT scenario FROM call_analysis "
                 "WHERE scenario IS NOT NULL)")
    rows = [(s["name"], s.get("description"), i, "other" if s["name"] == scenarios.other else "scenario",
             scenarios.version) for i, s in enumerate(scenarios.items)]
    rows.append((scenarios.unclassified, "The scenario call failed; rerun classify.", len(rows), "unclassified",
                 scenarios.version))
    conn.executemany("INSERT INTO scenarios (name, description, position, kind, list_version) VALUES (?,?,?,?,?) "
                     "ON CONFLICT (name) DO UPDATE SET description=excluded.description, position=excluded.position, "
                     "kind=excluded.kind, list_version=excluded.list_version", rows)


def _ensure_scenario(conn: sqlite3.Connection, name: str | None) -> None:
    """A scenario from an older list still loads (kind scenario, after the configured ones)."""
    if name and not conn.execute("SELECT 1 FROM scenarios WHERE name=?", (name,)).fetchone():
        pos = conn.execute("SELECT COALESCE(MAX(position), -1) + 1 FROM scenarios").fetchone()[0]
        conn.execute("INSERT INTO scenarios (name, description, position, kind, list_version) "
                     "VALUES (?, 'not in the current list', ?, 'scenario', NULL)", (name, pos))


def asr_backend_of(processing: dict) -> str:
    """Which model transcribed the call. Hand-written fixtures were never transcribed."""
    if processing.get("asr_backend"):
        return processing["asr_backend"]
    return "fixture" if processing.get("asr_model") == "synthetic-fixture" else "unknown"


def backend_of(meta: dict) -> str:
    """Which model produced this analysis. A scenario reclassified on another backend is
    shown as both, e.g. "model-a+mock-llm"."""
    first = meta.get("backend") or "unknown"
    second = (meta.get("scenario") or {}).get("backend") or first
    return first if second == first else f"{first}+{second}"


def load_call(conn: sqlite3.Connection, analysis: dict, doc: dict, origin: str, severity_rank: dict) -> None:
    """Replace every row of one call (inside the caller's transaction)."""
    cid = analysis["call_id"]
    conn.execute("DELETE FROM calls WHERE call_id=?", (cid,))         # cascades to the other tables
    meta = analysis.get("meta", {})
    stats, audio, proc = doc["stats"], doc["audio"], doc["processing"]
    conn.execute(
        "INSERT INTO calls (call_id, origin, synthetic, source_type, duration_s, channels, sample_rate_hz, "
        "transcription_mode, asr_model, asr_backend, redaction, redaction_count, hold_time_s, hold_method, agent_talk_s, "
        "customer_talk_s, loaded_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (cid, origin, int(origin != "real"), doc["source"]["type"], audio["duration_s"], audio["channels"],
         audio["sample_rate_hz"], proc.get("transcription_mode"), proc.get("asr_model"), asr_backend_of(proc), proc.get("redaction"),
         sum(doc.get("redactions", {}).values()), stats["hold_time_s"], stats["hold_method"],
         stats["agent_talk_s"], stats["customer_talk_s"], datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")))

    roles = {s["id"]: s["role"] for s in doc["speakers"]}
    conn.executemany(
        "INSERT INTO segments (call_id, idx, start_s, end_s, role, is_tag, text) VALUES (?,?,?,?,?,?,?)",
        [(cid, s.get("id", i), s["start"], s["end"], None if s["speaker"] is None else roles.get(s["speaker"], "unknown"),
          int(s["speaker"] is None), s["text"]) for i, s in enumerate(doc["segments"])])

    problems = analysis["problems"]
    ranks = [severity_rank.get(p["severity"], len(severity_rank)) for p in problems]
    worst = problems[ranks.index(min(ranks))]["severity"] if problems else None
    sent = analysis.get("sentiment")
    scores = [sent[k]["score"] for k in ("start", "middle", "end")] if sent else [None, None, None]
    behaviours = analysis.get("agent_behaviours", {})
    scenario = analysis.get("scenario")
    _ensure_scenario(conn, scenario)
    res = analysis["resolution"]
    conn.execute(
        f"INSERT INTO call_analysis (call_id, scenario, call_reason, outcome, resolved_on_call, "
        f"confirmed_with_customer, worst_severity, worst_severity_rank, problem_count, speech, sentiment_start, "
        f"sentiment_middle, sentiment_end, sentiment_change, {', '.join(BEHAVIOURS)}, quotes_found, quotes_total, "
        f"flags, model, backend, prompt_version, severity_rubric_version, scenario_list_version, analysed_at) "
        f"VALUES ({', '.join('?' * (23 + len(BEHAVIOURS)))})",
        (cid, scenario, analysis.get("call_reason"), res["outcome"], int(res["outcome"] == "resolved_on_call"),
         int(res.get("confirmed_with_customer", False)), worst, min(ranks) if ranks else None, len(problems),
         meta.get("speech", "customer_present" if sent else None), *scores,
         scores[2] - scores[0] if sent else None,
         *[None if b not in behaviours else int(behaviours[b]) for b in BEHAVIOURS],
         meta.get("quotes_found"), meta.get("quotes_total"), json.dumps(meta.get("flags", [])), meta.get("model"),
         backend_of(meta), meta.get("prompt_version"), meta.get("severity_rubric_version"),
         (meta.get("scenario") or {}).get("list_version"), meta.get("analysed_at")))

    conn.executemany(
        "INSERT INTO problems (call_id, idx, description, severity, severity_rank) VALUES (?,?,?,?,?)",
        [(cid, i, p["description"], p["severity"], r) for i, (p, r) in enumerate(zip(problems, ranks))])

    checks = {c["path"]: c for c in meta.get("evidence_checks", [])}
    by_start = {}                                   # old analysis files have no segment id: find it by start time
    for i, s in enumerate(doc["segments"]):
        by_start.setdefault(s["start"], (s.get("id", i), s["end"]))

    def where(c: dict) -> tuple:
        """(verified, segment_id, start, end). A quote that was not found in the right speaker's line
        has no segment: the dashboard and chat never show it as a quote."""
        if c.get("match") not in ("exact", "normalised"):
            return 0, None, None, None
        start = c.get("segment_start")
        sid, end = (c["segment_id"], c["segment_end"]) if "segment_id" in c else by_start.get(start, (None, None))
        return 1, sid, start, end

    rows = []
    for i, p in enumerate(problems):
        c = checks.get(f"problems/{i}/evidence", {})
        rows.append((cid, "problem", str(i), None, p["evidence"]["quote"], p["evidence"]["start"],
                     c.get("match"), *where(c)))
    for i, st in enumerate(res.get("steps", [])):
        c = checks.get(f"resolution/steps/{i}/evidence", {})
        rows.append((cid, "resolution_step", str(i), st["action"], st["evidence"]["quote"], st["evidence"]["start"],
                     c.get("match"), *where(c)))
    if sent:
        for part in ("start", "middle", "end"):
            c = checks.get(f"sentiment/{part}/evidence", {})
            rows.append((cid, "sentiment", part, str(sent[part]["score"]), sent[part]["evidence"], None,
                         c.get("match"), *where(c)))
    conn.executemany("INSERT INTO evidence (call_id, kind, ref, label, quote, claimed_start, match, verified, "
                     "segment_id, segment_start, segment_end) VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)


@logged_stage("load-db")
def load_db(cfg: Config, manifest=None) -> LoadSummary:
    """Rebuild the database from paths.analysis and paths.transcripts (idempotent)."""
    from .analyse import load_rubric
    from .classify import load_scenarios
    rank = {lvl["name"]: i for i, lvl in enumerate(load_rubric(cfg)["levels"])}
    scenarios = load_scenarios(cfg)
    origins = {r["file_id"]: r["origin"] for r in manifest.rows()} if manifest is not None else {}
    # a recording that failed a stage is in no number, even if an older run left an analysis file for it
    failed_ids = {r["file_id"] for r in manifest.failed_rows()} if manifest is not None else set()
    s = LoadSummary()
    files = sorted(cfg.path("analysis").glob("*.json"))
    conn = connect(cfg.path("analytics_db"))
    try:
        with conn:
            load_scenarios_table(conn, scenarios)
            present = set()
            for path in files:
                if path.stem in failed_ids:
                    continue
                analysis = json.loads(path.read_text(encoding="utf-8"))
                tpath = cfg.path("transcripts") / path.name
                if not tpath.exists():
                    s.skipped.append(f"{path.stem}: no redacted transcript")
                    continue
                doc = json.loads(tpath.read_text(encoding="utf-8"))
                if not doc["processing"].get("redaction"):
                    s.skipped.append(f"{path.stem}: transcript not redacted")
                    continue
                origin = (origins.get(path.stem) or doc.get("origin") or analysis.get("meta", {}).get("origin")
                          or ("synthetic_text" if doc["synthetic"] else "real"))
                load_call(conn, analysis, doc, origin, rank)
                present.add(path.stem)
                s.loaded += 1
            stale = [r[0] for r in conn.execute("SELECT call_id FROM calls") if r[0] not in present]
            conn.executemany("DELETE FROM calls WHERE call_id=?", [(c,) for c in stale])
            s.removed = len(stale)
            s.failed_by_stage = manifest.failed_by_stage() if manifest is not None else {}
            s.failed = sum(s.failed_by_stage.values())
            conn.execute("DELETE FROM segments_fts")
            conn.execute("INSERT INTO segments_fts (text, call_id, seg_id) "
                         "SELECT text, call_id, idx FROM segments WHERE is_tag = 0")
            conn.execute("DELETE FROM failed_recordings")
            conn.executemany("INSERT INTO failed_recordings (stage, n) VALUES (?,?)", sorted(s.failed_by_stage.items()))
    finally:
        conn.close()
    return s


class NoDatabase(Exception):
    """There is no usable analytics database yet."""


def connect_readonly(path: str | Path) -> sqlite3.Connection:
    """For readers (the dashboard): never creates, changes or drops anything."""
    path = Path(path).resolve()
    if not path.is_file():
        raise NoDatabase(f"no analytics database at {path}")
    conn = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
    except sqlite3.DatabaseError as e:
        conn.close()
        raise NoDatabase(f"{path} is not a database: {e}") from e
    if version != SCHEMA_VERSION:
        conn.close()
        raise NoDatabase(f"{path} has layout {version}, this code needs {SCHEMA_VERSION}")
    return conn
