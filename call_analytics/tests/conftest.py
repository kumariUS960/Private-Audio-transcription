"""Shared test helpers: a config whose data folders live in a temp directory."""
from pathlib import Path

import pytest
import yaml

from call_analytics.config import DEFAULT_CONFIG, Config


@pytest.fixture
def make_config(tmp_path):
    """make_config(**overrides) -> Config based on the real file, with data paths under tmp_path.

    Overrides use dotted keys: make_config(**{"channels.agent_channel": 1}).
    """
    def _make(**overrides) -> Config:
        data = yaml.safe_load(DEFAULT_CONFIG.read_text())
        for name in ("data_dir", "incoming", "manifest_db", "raw_transcripts", "transcripts",
                     "analysis", "analytics_db"):
            data["paths"][name] = str(tmp_path / Path(data["paths"][name]).relative_to("data")
                                      if data["paths"][name] != "data" else tmp_path)
        for dotted, value in overrides.items():
            node = data
            *parents, last = dotted.split(".")
            for part in parents:
                node = node.setdefault(part, {})
            node[last] = value
        return Config(data)
    return _make


@pytest.fixture
def incoming(tmp_path) -> Path:
    folder = tmp_path / "incoming"
    folder.mkdir()
    return folder


def write_audio(folder: Path, name: str, content: bytes = b"RIFF fake audio") -> Path:
    p = folder / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(content)
    return p
