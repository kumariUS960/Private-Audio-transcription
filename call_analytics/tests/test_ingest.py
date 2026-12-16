import hashlib
import os

import pytest

from call_analytics.__main__ import main
from call_analytics.ingest import ingest, make_source
from call_analytics.manifest import Manifest
from call_analytics.sources import LocalFolderSource, SharePointSource

from .conftest import write_audio


def source(folder, recursive=True):
    return LocalFolderSource(folder, {".wav", ".flac"}, recursive=recursive)


def test_lists_only_audio(incoming):
    write_audio(incoming, "a.wav")
    write_audio(incoming, "B.WAV", b"other")
    write_audio(incoming, "sub/c.flac", b"third")
    write_audio(incoming, "notes.txt", b"x")
    write_audio(incoming, ".hidden.wav", b"y")
    refs = [i.source_ref for i in source(incoming).list_items()]
    assert refs == ["B.WAV", "a.wav", "sub/c.flac"]
    assert [i.source_ref for i in source(incoming, recursive=False).list_items()] == ["B.WAV", "a.wav"]


def test_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        source(tmp_path / "nope")


def test_sharepoint_is_a_stub():
    with pytest.raises(NotImplementedError, match="stub"):
        SharePointSource()
    assert "deltaLink" in SharePointSource.__doc__
    assert "Lists.SelectedOperations.Selected" in SharePointSource.__doc__


def test_ingest_and_rerun(incoming, tmp_path):
    a = write_audio(incoming, "a.wav", b"aaa")
    write_audio(incoming, "b.wav", b"bbb")
    with Manifest(tmp_path / "m.sqlite") as m:
        s = ingest(source(incoming), m, tmp_path)
        assert (s.found, s.added, s.already) == (2, 2, 0)
        row = next(r for r in m.rows() if r["sha256"] == hashlib.sha256(b"aaa").hexdigest())
        assert row["file_name"] == "a.wav" and row["size"] == 3 and row["status"] == "new"
        assert row["audio_path"] == str(a.resolve())

        s = ingest(source(incoming), m, tmp_path)       # rerun: nothing new
        assert (s.found, s.added, s.already) == (2, 0, 2)

        os.utime(a, (1, 1))                             # touched, same content
        s = ingest(source(incoming), m, tmp_path)
        assert (s.added, s.already, s.duplicates) == (0, 2, 0)
        src = source(incoming)
        src.sha256 = lambda item, dest: pytest.fail("rehashed a touched file twice")
        assert ingest(src, m, tmp_path).already == 2   # new time stored: no hashing now
        assert m.counts()["new"] == 2


def test_duplicate_content_skipped(incoming, tmp_path):
    write_audio(incoming, "a.wav", b"same")
    write_audio(incoming, "copy/a_again.wav", b"same")
    with Manifest(tmp_path / "m.sqlite") as m:
        s = ingest(source(incoming), m, tmp_path)
        assert (s.added, s.duplicates) == (1, 1)
        assert s.duplicate_of == {"copy/a_again.wav": "a.wav"}


def test_duplicates_not_rehashed_on_rerun(incoming, tmp_path, monkeypatch):
    write_audio(incoming, "a.wav", b"same")
    copy = write_audio(incoming, "copy/a_again.wav", b"same")
    src = source(incoming)
    with Manifest(tmp_path / "m.sqlite") as m:
        ingest(src, m, tmp_path)
        assert [d["source_ref"] for d in m.duplicates()] == ["copy/a_again.wav"]

        hashed = []
        real = src.sha256
        monkeypatch.setattr(src, "sha256", lambda item, dest: hashed.append(item.source_ref) or real(item, dest))
        s = ingest(src, m, tmp_path)                     # rerun: nothing hashed at all
        assert hashed == []
        assert (s.added, s.already, s.duplicates) == (0, 1, 1)
        assert s.duplicate_of == {}                      # no new warning either

        copy.write_bytes(b"now different audio")         # the copy changes: hashed and added
        s = ingest(src, m, tmp_path)
        assert hashed == ["copy/a_again.wav"]
        assert (s.added, s.duplicates) == (1, 0)


def test_limit(incoming, tmp_path):
    for i in range(5):
        write_audio(incoming, f"{i}.wav", bytes([i]))
    with Manifest(tmp_path / "m.sqlite") as m:
        assert ingest(source(incoming), m, tmp_path, limit=2).added == 2
        assert ingest(source(incoming), m, tmp_path).added == 3


def test_unreadable_file_recorded_then_retried(incoming, tmp_path, monkeypatch):
    write_audio(incoming, "a.wav", b"aaa")
    src = source(incoming)
    real = src.sha256

    def broken(item, dest):
        raise PermissionError("no access")
    monkeypatch.setattr(src, "sha256", broken)
    with Manifest(tmp_path / "m.sqlite") as m:
        s = ingest(src, m, tmp_path)
        assert (s.added, s.failed) == (0, 1)
        assert m.ingest_errors()[0]["source_ref"] == "a.wav"

        monkeypatch.setattr(src, "sha256", real)
        s = ingest(src, m, tmp_path)
        assert (s.added, s.failed) == (1, 0)
        assert m.ingest_errors() == []


def test_make_source_uses_config(make_config, incoming):
    cfg = make_config()
    assert make_source(cfg).folder == incoming.resolve()
    with pytest.raises(NotImplementedError):
        make_source(make_config(**{"ingest.source_type": "sharepoint"}))


def test_cli(make_config, incoming, tmp_path, capsys, caplog):
    import yaml
    cfg = make_config()
    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(yaml.safe_dump(cfg.data))
    write_audio(incoming, "a.wav", b"aaa")

    assert main(["--config", str(cfg_file), "ingest", "--source", str(incoming)]) == 0
    out = capsys.readouterr()
    assert "added 1" in out.out
    assert "NOT confirmed" in caplog.text

    caplog.clear()
    assert main(["status", "--config", str(cfg_file), "-v"]) == 0     # options after the command too
    assert "new          1" in capsys.readouterr().out
    assert "NOT confirmed" not in caplog.text                           # status does not nag

    assert main(["--config", str(cfg_file), "ingest", "--source", str(tmp_path / "nope")]) == 2
    assert "not found" in capsys.readouterr().err
