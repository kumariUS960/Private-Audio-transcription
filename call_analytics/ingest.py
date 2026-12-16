"""M1: register recordings from a source in the manifest.

Safe to rerun: files already registered are skipped (unchanged files without even
being hashed again), and files that could not be read last time are tried again.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from .config import Config
from .manifest import Manifest
from .schemas import transcript_errors
from .sources import LocalFolderSource, RecordingSource, SharePointSource, file_sha256

log = logging.getLogger("call_analytics")


@dataclass
class IngestSummary:
    found: int = 0
    added: int = 0
    already: int = 0        # this file was registered before
    duplicates: int = 0     # same audio already registered from another file name or folder
    failed: int = 0
    duplicate_of: dict[str, str] = field(default_factory=dict)

    def line(self) -> str:
        return (f"found {self.found}, added {self.added}, already registered {self.already}, "
                f"duplicates {self.duplicates}, failed {self.failed}")


def make_source(cfg: Config, source: str | Path | None = None) -> RecordingSource:
    kind = cfg.get("ingest.source_type", "local_folder")
    if kind == "sharepoint":
        return SharePointSource()
    folder = Path(source).expanduser() if source else cfg.path("incoming")
    return LocalFolderSource(folder, cfg.extensions(), recursive=cfg.get("ingest.recursive", True))


def synthetic_audio_marker(audio_path: Path) -> bool:
    """A test recording built from demo audio has <file>.synthetic.json next to it
    (fixtures/audio/make_stereo.py). Real recordings never do."""
    marker = Path(audio_path).with_name(Path(audio_path).name + ".synthetic.json")
    if not marker.exists():
        return False
    try:
        return json.loads(marker.read_text(encoding="utf-8")).get("synthetic_audio") is True
    except ValueError:
        return False


def ingest(source: RecordingSource, manifest: Manifest, download_dir: Path,
           limit: int | None = None) -> IngestSummary:
    s = IngestSummary()
    for item in source.list_items():
        if limit is not None and s.added >= limit:
            break
        s.found += 1
        seen = manifest.known_unchanged(item.source_type, item.source_ref, item.size, item.modified)
        if seen == "registered":
            s.already += 1
            continue
        if seen == "duplicate":
            s.duplicates += 1
            continue
        try:
            path, digest = source.sha256(item, download_dir)
        except OSError as e:
            s.failed += 1
            manifest.add_ingest_error(item.source_type, item.source_ref, f"{type(e).__name__}: {e}")
            log.error("Could not read %s: %s", item.source_ref, e)
            continue
        origin = "synthetic_audio" if synthetic_audio_marker(path) else "real"
        fid, inserted = manifest.add(sha256=digest, file_name=item.file_name, size=item.size,
                                     source_type=item.source_type, source_ref=item.source_ref,
                                     source_modified=item.modified, audio_path=str(path), origin=origin)
        if inserted:
            s.added += 1
            log.info("Added %s as %s", item.source_ref, fid)
            continue
        existing = manifest.get(fid)
        if existing["source_type"] == item.source_type and existing["source_ref"] == item.source_ref:
            s.already += 1          # same file, only its timestamp changed
            manifest.update_source_time(fid, item.modified)
        else:
            s.duplicates += 1
            s.duplicate_of[item.source_ref] = existing["source_ref"]
            manifest.add_duplicate(source_type=item.source_type, source_ref=item.source_ref,
                                   size=item.size, source_modified=item.modified, sha256=digest,
                                   file_id=fid)
            log.warning("Skipped %s: same audio as %s (%s)", item.source_ref, existing["source_ref"], fid)
    return s


def ingest_fixtures(cfg: Config, manifest: Manifest, folder: Path | None = None) -> IngestSummary:
    """Register the synthetic transcripts in fixtures/transcripts/ as already transcribed.

    Each one is checked against the transcript schema and must say "synthetic": true. It is
    copied to the raw transcript folder under its call_id, where the redaction step will look
    for it, and enters the manifest with status `transcribed` and synthetic = 1. Later stages
    then run on fixtures exactly as they would on recordings.
    """
    folder = Path(folder) if folder else cfg.path("fixtures")
    raw_dir = cfg.path("raw_transcripts")
    tags = cfg.get("non_speech_tags")
    s = IngestSummary()
    for path in sorted(folder.glob("*.json")):
        s.found += 1
        st = path.stat()
        if manifest.known_unchanged("fixture", path.name, st.st_size, st.st_mtime):
            s.already += 1
            continue
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            errors = transcript_errors(doc, tags)
            if not errors and doc.get("synthetic") is not True:
                errors = ['fixtures must say "synthetic": true']
        except (OSError, ValueError) as e:
            errors = [f"{type(e).__name__}: {e}"]
        if errors:
            s.failed += 1
            manifest.add_ingest_error("fixture", path.name, "; ".join(errors)[:2000])
            log.error("Fixture %s is not valid: %s", path.name, errors[0])
            continue
        call_id = doc["call_id"]
        fid, inserted = manifest.add(sha256=file_sha256(path), file_name=path.name, size=st.st_size,
                                     source_type="fixture", source_ref=path.name,
                                     source_modified=st.st_mtime, synthetic=True,
                                     status="transcribed", file_id=call_id)
        if not inserted:
            s.already += 1
            log.warning("Fixture %s is already registered as %s; kept the existing entry "
                        "(use a fresh data folder to load a changed fixture)", path.name, fid)
            continue
        raw_dir.mkdir(parents=True, exist_ok=True)
        (raw_dir / f"{call_id}.json").write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
        s.added += 1
        log.info("Added fixture %s as %s", path.name, call_id)
    return s
