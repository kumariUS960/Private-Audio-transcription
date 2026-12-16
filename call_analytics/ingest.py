"""M1: register recordings from a source in the manifest.

Safe to rerun: files already registered are skipped (unchanged files without even
being hashed again), and files that could not be read last time are tried again.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from .config import Config
from .manifest import Manifest
from .sources import LocalFolderSource, RecordingSource, SharePointSource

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
        fid, inserted = manifest.add(sha256=digest, file_name=item.file_name, size=item.size,
                                     source_type=item.source_type, source_ref=item.source_ref,
                                     source_modified=item.modified, audio_path=str(path))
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
