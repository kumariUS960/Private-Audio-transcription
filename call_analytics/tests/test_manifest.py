import re
import hashlib
import sqlite3
import threading

import pytest

from call_analytics.manifest import Manifest


def add(m, sha, **kw):
    args = dict(sha256=sha, file_name=f"{sha}.wav", size=10, source_type="local_folder",
                source_ref=f"{sha}.wav", source_modified=1.0)
    args.update(kw)
    return m.add(**args)


@pytest.fixture
def m(tmp_path):
    with Manifest(tmp_path / "m.sqlite") as man:
        yield man


def test_add_and_duplicate(m):
    fid, inserted = add(m, "a" * 64)
    assert inserted and re.fullmatch(r"call_[0-9a-f]{16}", fid) and "aaaa" * 4 not in fid
    row = m.get(fid)
    assert row["status"] == "new" and row["created_at"] and row["error"] is None
    assert add(m, "a" * 64, source_ref="other.wav") == (fid, False)
    assert m.counts()["new"] == 1


def test_stage_flow_and_retry(m):
    a, _ = add(m, "a" * 64)
    b, _ = add(m, "b" * 64)
    assert [r["file_id"] for r in m.pending("transcribe")] == [a, b]
    assert m.pending("redact") == []

    m.mark_done(a, "transcribe")
    m.mark_failed(b, "transcribe", "connection refused")
    assert m.get(a)["status"] == "transcribed" and m.get(a)["transcribed_at"]
    rb = m.get(b)
    assert (rb["status"], rb["failed_stage"], rb["error"], rb["attempts"]) == \
        ("failed", "transcribe", "connection refused", 1)

    # rerun: the finished one is skipped, the failed one is retried
    assert [r["file_id"] for r in m.pending("transcribe")] == [b]
    # a failure in one stage is not picked up by another
    assert [r["file_id"] for r in m.pending("redact")] == [a]

    m.mark_done(b, "transcribe")
    rb = m.get(b)
    assert rb["status"] == "transcribed" and rb["error"] is None and rb["failed_stage"] is None
    assert m.counts() == {"new": 0, "transcribed": 2, "redacted": 0, "analysed": 0, "failed": 0}


def test_full_flow_timestamps(m):
    a, _ = add(m, "a" * 64)
    for stage in ("transcribe", "redact", "analyse"):
        m.mark_done(a, stage)
    row = m.get(a)
    assert row["status"] == "analysed"
    assert row["transcribed_at"] and row["redacted_at"] and row["analysed_at"]


def test_add_as_transcribed_for_fixtures(m):
    a, _ = add(m, "f" * 64, synthetic=True, status="transcribed")
    row = m.get(a)
    assert row["status"] == "transcribed" and row["synthetic"] == 1 and row["transcribed_at"]
    assert [r["file_id"] for r in m.pending("redact")] == [a]


def test_limit_and_bad_input(m):
    for c in "abc":
        add(m, c * 64)
    assert len(m.pending("transcribe", limit=2)) == 2
    with pytest.raises(ValueError):
        m.pending("dance")
    with pytest.raises(ValueError):
        add(m, "d" * 64, status="failed")
    with pytest.raises(KeyError):
        m.mark_done("call_missing", "transcribe")
    with pytest.raises(sqlite3.IntegrityError):
        m.conn.execute("UPDATE manifest SET status='weird'")


def test_known_unchanged(m):
    fid, _ = add(m, "a" * 64, source_ref="x/a.wav", size=10, source_modified=5.0)
    assert m.known_unchanged("local_folder", "x/a.wav", 10, 5.0) == "registered"
    assert m.known_unchanged("local_folder", "x/a.wav", 10, 6.0) is None
    assert m.known_unchanged("local_folder", "x/a.wav", 11, 5.0) is None

    m.add_duplicate(source_type="local_folder", source_ref="y/copy.wav", size=10,
                    source_modified=7.0, sha256="a" * 64, file_id=fid)
    assert m.known_unchanged("local_folder", "y/copy.wav", 10, 7.0) == "duplicate"
    assert m.known_unchanged("local_folder", "y/copy.wav", 10, 8.0) is None
    assert [d["file_id"] for d in m.duplicates()] == [fid]
    assert m.counts()["new"] == 1                    # a duplicate is not a recording


def test_persists_between_runs(tmp_path):
    with Manifest(tmp_path / "m.sqlite") as m:
        a, _ = add(m, "a" * 64)
        m.mark_failed(a, "transcribe", "boom")
    with Manifest(tmp_path / "m.sqlite") as m:
        assert m.get(a)["status"] == "failed"
        assert m.failed_by_stage() == {"transcribe": 1}


def test_threads_can_update(m):
    ids = [add(m, hashlib.sha256(bytes([i])).hexdigest())[0] for i in range(40)]
    threads = [threading.Thread(target=m.mark_done, args=(fid, "transcribe")) for fid in ids]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert m.counts()["transcribed"] == 40


def test_ingest_errors_cleared_on_success(m):
    m.add_ingest_error("local_folder", "bad.wav", "PermissionError")
    m.add_ingest_error("local_folder", "bad.wav", "PermissionError again")
    assert [e["error"] for e in m.ingest_errors()] == ["PermissionError again"]
    add(m, "a" * 64, source_ref="bad.wav")
    assert m.ingest_errors() == []


def test_call_ids_are_random_not_from_name_or_content(tmp_path):
    """Ids must reveal nothing: not the file name, not a hash of the file."""
    import hashlib
    ids = []
    for run in ("one", "two"):
        with Manifest(tmp_path / f"{run}.sqlite") as m:
            sha = hashlib.sha256(b"same audio").hexdigest()
            fid, _ = m.add(sha256=sha, file_name="John_Smith_refund.wav", size=10, source_type="local_folder",
                           source_ref="John_Smith_refund.wav")
            ids.append(fid)
            again, inserted = m.add(sha256=sha, file_name="copy.wav", size=10, source_type="local_folder",
                                    source_ref="copy.wav")
            assert (again, inserted) == (fid, False)             # duplicate still found by content
            assert sha[:8] not in fid and "john" not in fid.lower() and "smith" not in fid.lower()
    assert ids[0] != ids[1]                                      # same file, different ids
