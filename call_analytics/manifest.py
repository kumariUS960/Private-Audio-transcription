"""SQLite manifest: one row per recording, tracking how far it has got.

Status flow:  new -> transcribed -> redacted -> analysed
Any stage can set `failed`; the row then remembers which stage failed (failed_stage)
and the error. Each stage picks up rows waiting for it plus rows that failed in it,
so a rerun skips finished files and retries failed ones.

file_id is derived from the sha256 of the audio, so the same recording under
another name or folder is not processed twice.
"""
from __future__ import annotations

import secrets
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from .safe import safe_error

STATUSES = ("new", "transcribed", "redacted", "analysed", "failed")
# stage -> (status it needs, status it sets)
STAGES = {
    "transcribe": ("new", "transcribed"),
    "redact": ("transcribed", "redacted"),
    "analyse": ("redacted", "analysed"),
}

ORIGINS = ("real", "synthetic_text", "synthetic_audio")

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS manifest (
    file_id          TEXT PRIMARY KEY,
    file_name        TEXT NOT NULL,
    sha256           TEXT NOT NULL UNIQUE,
    size             INTEGER NOT NULL,
    source_type      TEXT NOT NULL,
    source_ref       TEXT NOT NULL,
    source_modified  REAL,
    audio_path       TEXT,
    synthetic        INTEGER NOT NULL DEFAULT 0,
    origin           TEXT NOT NULL DEFAULT 'real'
                     CHECK (origin IN ('real', 'synthetic_text', 'synthetic_audio')),
    status           TEXT NOT NULL DEFAULT 'new'
                     CHECK (status IN ({", ".join(f"'{s}'" for s in STATUSES)})),
    failed_stage     TEXT,
    error            TEXT,
    attempts         INTEGER NOT NULL DEFAULT 0,
    created_at       TEXT NOT NULL,
    updated_at       TEXT NOT NULL,
    transcribed_at   TEXT,
    redacted_at      TEXT,
    analysed_at      TEXT
);
CREATE INDEX IF NOT EXISTS manifest_status ON manifest (status, failed_stage);
CREATE INDEX IF NOT EXISTS manifest_source ON manifest (source_type, source_ref);

-- Files whose audio is already registered under another name or folder. Kept so
-- reruns skip them without hashing again (unless their size or time changes).
CREATE TABLE IF NOT EXISTS duplicates (
    source_type      TEXT NOT NULL,
    source_ref       TEXT NOT NULL,
    size             INTEGER NOT NULL,
    source_modified  REAL,
    sha256           TEXT NOT NULL,
    file_id          TEXT NOT NULL REFERENCES manifest (file_id),
    seen_at          TEXT NOT NULL,
    PRIMARY KEY (source_type, source_ref)
);

-- Files that could not be read or hashed. They have no file_id yet; the next
-- ingest run tries them again and removes the row on success.
CREATE TABLE IF NOT EXISTS ingest_errors (
    source_type  TEXT NOT NULL,
    source_ref   TEXT NOT NULL,
    error        TEXT NOT NULL,
    at           TEXT NOT NULL,
    PRIMARY KEY (source_type, source_ref)
);
"""


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_file_id() -> str:
    """A random call id. Never derived from the file name or its contents: ids appear in
    analysis files, the database and the dashboard, and must reveal nothing about the recording.
    Which file an id belongs to is stored only in the manifest (under data/)."""
    return f"call_{secrets.token_hex(8)}"


class Manifest:
    """Thread-safe wrapper around the manifest database (one connection, one lock)."""

    def __init__(self, db_path: str | Path) -> None:
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        with self._lock, self.conn:
            if self.path != Path(":memory:"):
                self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.executescript(SCHEMA)
            cols = {r[1] for r in self.conn.execute("PRAGMA table_info(manifest)")}
            if "origin" not in cols:      # manifests made before M2b
                self.conn.execute("ALTER TABLE manifest ADD COLUMN origin TEXT NOT NULL DEFAULT 'real'")
                self.conn.execute("UPDATE manifest SET origin='synthetic_text' WHERE synthetic=1")

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "Manifest":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---- ingest ---------------------------------------------------------------
    def known_unchanged(self, source_type: str, source_ref: str, size: int,
                        modified: float) -> str | None:
        """'registered' or 'duplicate' if this exact source file (same place, size and time)
        was seen before, else None. Lets reruns skip hashing files that have not changed.
        """
        args = (source_type, source_ref, size, modified)
        where = "source_type=? AND source_ref=? AND size=? AND source_modified=?"
        if self.conn.execute(f"SELECT 1 FROM manifest WHERE {where}", args).fetchone():
            return "registered"
        if self.conn.execute(f"SELECT 1 FROM duplicates WHERE {where}", args).fetchone():
            return "duplicate"
        return None

    def add_duplicate(self, *, source_type: str, source_ref: str, size: int,
                      source_modified: float | None, sha256: str, file_id: str) -> None:
        """Remember a file whose audio is already registered as file_id."""
        with self._lock, self.conn:
            self.conn.execute(
                "INSERT INTO duplicates (source_type, source_ref, size, source_modified, sha256, file_id, "
                "seen_at) VALUES (?,?,?,?,?,?,?) ON CONFLICT (source_type, source_ref) DO UPDATE SET "
                "size=excluded.size, source_modified=excluded.source_modified, sha256=excluded.sha256, "
                "file_id=excluded.file_id, seen_at=excluded.seen_at",
                (source_type, source_ref, size, source_modified, sha256, file_id, now()))
            self.conn.execute("DELETE FROM ingest_errors WHERE source_type=? AND source_ref=?",
                              (source_type, source_ref))

    def update_source_time(self, file_id: str, modified: float) -> None:
        """A registered file was touched but its audio is the same: store the new time so the
        next run skips it without hashing."""
        with self._lock, self.conn:
            self.conn.execute("UPDATE manifest SET source_modified=? WHERE file_id=?", (modified, file_id))

    def duplicates(self) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM duplicates ORDER BY source_ref").fetchall()

    def add(self, *, sha256: str, file_name: str, size: int, source_type: str, source_ref: str,
            source_modified: float | None = None, audio_path: str | None = None,
            synthetic: bool = False, origin: str | None = None, status: str = "new",
            file_id: str | None = None) -> tuple[str, bool]:
        """Register a recording. Returns (file_id, inserted). inserted is False for a duplicate.

        file_id defaults to a new random id; fixtures pass their own call_id. Duplicates are
        found by sha256 (kept in the manifest only) and return the existing row's id.
        """
        if status not in STATUSES or status == "failed":
            raise ValueError(f"cannot add a recording with status {status!r}")
        fid = file_id or new_file_id()
        origin = origin or ("synthetic_text" if synthetic else "real")
        if origin not in ORIGINS:
            raise ValueError(f"unknown origin {origin!r}")
        synthetic = synthetic or origin != "real"
        ts = now()
        stamps = {"transcribed": "transcribed_at", "redacted": "redacted_at", "analysed": "analysed_at"}
        with self._lock, self.conn:
            cur = self.conn.execute(
                "INSERT OR IGNORE INTO manifest (file_id, file_name, sha256, size, source_type, source_ref, "
                "source_modified, audio_path, synthetic, origin, status, created_at, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (fid, file_name, sha256, size, source_type, source_ref, source_modified, audio_path,
                 int(synthetic), origin, status, ts, ts))
            inserted = cur.rowcount == 1
            if not inserted:
                row = self.conn.execute("SELECT file_id FROM manifest WHERE sha256=?", (sha256,)).fetchone()
                fid = row[0] if row else fid
            if inserted and status in stamps:
                self.conn.execute(f"UPDATE manifest SET {stamps[status]}=? WHERE file_id=?", (ts, fid))
            self.conn.execute("DELETE FROM ingest_errors WHERE source_type=? AND source_ref=?",
                              (source_type, source_ref))
        return fid, inserted

    def add_ingest_error(self, source_type: str, source_ref: str, error: str) -> None:
        with self._lock, self.conn:
            self.conn.execute(
                "INSERT INTO ingest_errors (source_type, source_ref, error, at) VALUES (?,?,?,?) "
                "ON CONFLICT (source_type, source_ref) DO UPDATE SET error=excluded.error, at=excluded.at",
                (source_type, source_ref, error, now()))

    def ingest_errors(self) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM ingest_errors ORDER BY source_ref").fetchall()

    # ---- stages -------------------------------------------------------------
    def pending(self, stage: str, limit: int | None = None) -> list[sqlite3.Row]:
        """Rows a stage should process: waiting for it, or failed in it before."""
        need, _ = _stage(stage)
        sql = ("SELECT * FROM manifest WHERE status=? OR (status='failed' AND failed_stage=?) "
               "ORDER BY created_at, rowid")
        args: tuple = (need, stage)
        if limit is not None:
            sql += " LIMIT ?"
            args += (int(limit),)
        return self.conn.execute(sql, args).fetchall()

    def mark_done(self, file_id: str, stage: str) -> None:
        _, done = _stage(stage)
        ts = now()
        with self._lock, self.conn:
            cur = self.conn.execute(
                f"UPDATE manifest SET status=?, failed_stage=NULL, error=NULL, {done}_at=?, updated_at=? "
                "WHERE file_id=?", (done, ts, ts, file_id))
        if cur.rowcount != 1:
            raise KeyError(file_id)

    def mark_failed(self, file_id: str, stage: str, error: BaseException | str) -> None:
        """Record the failure. Pass the exception: it is reduced to its type and a fixed message
        (safe.safe_error), so no transcript or model text is ever stored here. A plain string is
        stored as given, for messages written in our own code."""
        if isinstance(error, BaseException):
            error = safe_error(error)
        _stage(stage)
        with self._lock, self.conn:
            cur = self.conn.execute(
                "UPDATE manifest SET status='failed', failed_stage=?, error=?, attempts=attempts+1, "
                "updated_at=? WHERE file_id=?", (stage, error[:2000], now(), file_id))
        if cur.rowcount != 1:
            raise KeyError(file_id)

    def requeue(self, stage: str) -> int:
        """Send every row this stage finished back to it (for example, re-analyse after a prompt
        change). Returns how many rows were requeued. Earlier stages are not repeated."""
        need, done = _stage(stage)
        with self._lock, self.conn:
            cur = self.conn.execute(f"UPDATE manifest SET status=?, {done}_at=NULL, updated_at=? WHERE status=?",
                                    (need, now(), done))
        return cur.rowcount

    # ---- reading ------------------------------------------------------------
    def get(self, file_id: str) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM manifest WHERE file_id=?", (file_id,)).fetchone()

    def rows(self) -> Iterator[sqlite3.Row]:
        yield from self.conn.execute("SELECT * FROM manifest ORDER BY created_at, rowid")

    def counts(self) -> dict[str, int]:
        out = {s: 0 for s in STATUSES}
        for status, n in self.conn.execute("SELECT status, COUNT(*) FROM manifest GROUP BY status"):
            out[status] = n
        return out

    def origins(self) -> dict[str, int]:
        return dict(self.conn.execute("SELECT origin, COUNT(*) FROM manifest GROUP BY origin").fetchall())

    def failed_rows(self) -> list[sqlite3.Row]:
        """Failed recordings: file_id (the call id), failed_stage, attempts, and the error, which is
        already reduced to a type and a fixed message (safe.py)."""
        return self.conn.execute("SELECT file_id, failed_stage, attempts, error FROM manifest "
                                 "WHERE status='failed' ORDER BY failed_stage, file_id").fetchall()

    def failed_by_stage(self) -> dict[str, int]:
        return dict(self.conn.execute(
            "SELECT failed_stage, COUNT(*) FROM manifest WHERE status='failed' GROUP BY failed_stage"))


def _stage(stage: str) -> tuple[str, str]:
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}; expected one of {list(STAGES)}")
    return STAGES[stage]
