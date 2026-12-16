"""Load and check config/call_analytics.yaml.

Settings live in the YAML file, not in code. Relative paths in the file are resolved
from the repo root, so commands work from any folder.
"""
from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "config" / "call_analytics.yaml"

# Paths that hold call data and must never be committed (fixtures are committed on purpose).
DATA_PATHS = ("data_dir", "incoming", "manifest_db", "raw_transcripts", "transcripts",
              "analysis", "analytics_db")
DATA_FILES = ("manifest_db", "analytics_db")

TRANSCRIPTION_MODES = ("per_channel", "mono_mix")
SOURCE_TYPES = ("local_folder", "sharepoint")

log = logging.getLogger("call_analytics")


class ConfigError(ValueError):
    pass


class Config:
    """Read-only view of the YAML settings with a few checked helpers."""

    def __init__(self, data: dict[str, Any], root: Path = REPO_ROOT) -> None:
        self.data = data
        self.root = root
        self._check()

    # ---- access -------------------------------------------------------------
    def get(self, dotted: str, default: Any = None) -> Any:
        """get("asr.model") -> value, or default when any part is missing."""
        node: Any = self.data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def require(self, dotted: str) -> Any:
        value = self.get(dotted)
        if value is None:
            raise ConfigError(f"Missing setting '{dotted}' in the call analytics config")
        return value

    def path(self, name: str) -> Path:
        """A path from the `paths` section, made absolute from the repo root."""
        return self.resolve(self.require(f"paths.{name}"))

    def resolve(self, value: str | Path) -> Path:
        p = Path(value).expanduser()
        return p if p.is_absolute() else self.root / p

    @property
    def agent_channel(self) -> int:
        return int(self.require("channels.agent_channel"))

    @property
    def customer_channel(self) -> int:
        return 1 - self.agent_channel

    def hotwords(self) -> list[str]:
        """Hotwords from asr.hotwords_file: one per line, # comments and blank lines ignored."""
        name = self.get("asr.hotwords_file")
        if not name:
            return []
        f = self.resolve(name)
        if not f.exists():
            raise ConfigError(f"Hotwords file not found: {f}")
        lines = (line.strip() for line in f.read_text(encoding="utf-8").splitlines())
        return [line for line in lines if line and not line.startswith("#")]

    def extensions(self) -> set[str]:
        return {e.lower() if e.startswith(".") else "." + e.lower()
                for e in self.get("ingest.extensions", [".wav"])}

    # ---- checks -------------------------------------------------------------
    def _check(self) -> None:
        ch = self.get("channels.agent_channel")
        if ch not in (0, 1):
            raise ConfigError(f"channels.agent_channel must be 0 or 1, got {ch!r}")
        mode = self.get("asr.transcription_mode", "per_channel")
        if mode not in TRANSCRIPTION_MODES:
            raise ConfigError(f"asr.transcription_mode must be one of {TRANSCRIPTION_MODES}, got {mode!r}")
        src = self.get("ingest.source_type", "local_folder")
        if src not in SOURCE_TYPES:
            raise ConfigError(f"ingest.source_type must be one of {SOURCE_TYPES}, got {src!r}")
        threshold = self.get("hold.silence_threshold_s", 10)
        if not isinstance(threshold, (int, float)) or threshold <= 0:
            raise ConfigError(f"hold.silence_threshold_s must be a positive number, got {threshold!r}")

    def unignored_data_paths(self) -> list[Path]:
        """Configured data paths inside this git repo that git would NOT ignore.

        Folders are checked with a file inside them. Returns [] when git is not available
        or a path is outside the repo (then git cannot commit it anyway).
        """
        if not shutil.which("git") or not (self.root / ".git").exists():
            return []
        bad = []
        for name in DATA_PATHS:
            if self.get(f"paths.{name}") is None:
                continue
            p = self.path(name).resolve()
            try:
                rel = p.relative_to(self.root.resolve())
            except ValueError:
                continue
            probe = rel if name in DATA_FILES else rel / "probe_call.json"
            r = subprocess.run(["git", "-C", str(self.root), "check-ignore", "-q", "--no-index",
                                probe.as_posix()], capture_output=True)
            if r.returncode == 1:          # 0 = ignored, 1 = not ignored, 128 = error
                bad.append(p)
        return bad

    def warn_unconfirmed(self) -> None:
        """Log the channel mapping warning the brief asks for, until the business confirms it."""
        if not self.get("channels.confirmed", False):
            log.warning("Channel mapping is NOT confirmed: assuming the agent is on channel %d and the "
                        "customer on channel %d. Set channels.confirmed: true once the business confirms it.",
                        self.agent_channel, self.customer_channel)


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a YAML mapping")
    return Config(data)
