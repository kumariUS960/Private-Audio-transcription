"""Where recordings come from.

`RecordingSource` is the interface every source implements. Today there is
`LocalFolderSource`; `SharePointSource` is a stub for later.
"""
from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

CHUNK = 1024 * 1024


@dataclass(frozen=True)
class RecordingItem:
    """One recording as the source sees it, before it is downloaded or hashed."""
    source_type: str
    source_ref: str      # stable id inside the source: relative path, or a driveItem id
    file_name: str
    size: int
    modified: float      # seconds since epoch, as reported by the source


class RecordingSource(ABC):
    type: str = ""

    @abstractmethod
    def list_items(self) -> Iterator[RecordingItem]:
        """Every recording the source currently holds (or, for delta sources, the changes)."""

    @abstractmethod
    def fetch(self, item: RecordingItem, dest_dir: Path) -> Path:
        """Make the recording available as a local file and return its path.

        Sources that already hold local files return the original path, without copying.
        """

    def sha256(self, item: RecordingItem, dest_dir: Path) -> tuple[Path, str]:
        path = self.fetch(item, dest_dir)
        return path, file_sha256(path)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


class LocalFolderSource(RecordingSource):
    type = "local_folder"

    def __init__(self, folder: str | Path, extensions: set[str], recursive: bool = True) -> None:
        self.folder = Path(folder).expanduser().resolve()
        if not self.folder.is_dir():
            raise FileNotFoundError(f"Source folder not found: {self.folder}")
        self.extensions = {e.lower() for e in extensions}
        self.recursive = recursive

    def list_items(self) -> Iterator[RecordingItem]:
        pattern = "**/*" if self.recursive else "*"
        for p in sorted(self.folder.glob(pattern), key=lambda f: f.relative_to(self.folder).as_posix()):
            if not p.is_file() or p.suffix.lower() not in self.extensions or p.name.startswith("."):
                continue
            st = p.stat()
            yield RecordingItem(self.type, p.relative_to(self.folder).as_posix(), p.name,
                                st.st_size, st.st_mtime)

    def fetch(self, item: RecordingItem, dest_dir: Path) -> Path:
        return self.folder / item.source_ref


class SharePointSource(RecordingSource):
    """Not implemented yet. Planned approach with Microsoft Graph:

    TODO:
      * Access: an Entra ID app registration with the `Lists.SelectedOperations.Selected`
        application permission, granted by an admin on the one document library that holds
        the recordings only (not tenant-wide `Sites.Read.All`). Client credentials flow;
        the secret or certificate comes from the environment, never from config files.
      * Listing: `GET /drives/{drive-id}/root:/{folder}:/delta` (driveItem delta query).
        The first run pages through every item; each response ends with an
        `@odata.deltaLink`. Save that link (for example in the manifest database) and call it on
        the next run to receive only new, changed or deleted items.
      * Each driveItem gives `id` (use as source_ref), `name`, `size`,
        `lastModifiedDateTime` and `file.hashes` (quickXorHash, not sha256, so we still hash after
        download).
      * fetch(): download `/drives/{drive-id}/items/{id}/content` to dest_dir, streaming, with
        retry on HTTP 429/503 using the `Retry-After` header.
      * Deleted items in the delta feed: mark them in the manifest; do not delete analysis.
    Blocked on: compliance approval and an app registration from IT.
    """
    type = "sharepoint"

    def __init__(self, *args, **kwargs) -> None:
        raise NotImplementedError(
            "SharePointSource is a stub. Use ingest.source_type: local_folder for now "
            "(see the TODO in call_analytics/sources.py for the Microsoft Graph plan).")

    def list_items(self) -> Iterator[RecordingItem]:  # pragma: no cover
        raise NotImplementedError

    def fetch(self, item: RecordingItem, dest_dir: Path) -> Path:  # pragma: no cover
        raise NotImplementedError
