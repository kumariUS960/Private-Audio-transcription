"""Call data must never be committable, wherever the config puts it."""
import subprocess

import pytest

from call_analytics.config import REPO_ROOT, Config, load_config


def ignored(rel: str) -> bool:
    r = subprocess.run(["git", "-C", str(REPO_ROOT), "check-ignore", "-q", "--no-index", rel])
    return r.returncode == 0


def test_every_configured_data_path_is_ignored():
    assert load_config().unignored_data_paths() == []


@pytest.mark.parametrize("rel", [
    "data/manifest.sqlite", "data/manifest.sqlite-wal", "data/analytics.sqlite",
    "data/restricted/raw/call_1.json", "data/transcripts/call_1.json", "data/analysis/call_1.json",
    "data/incoming/call_1.wav",
    # moved out of data/ in config: still covered
    "store/manifest.sqlite", "elsewhere/restricted/raw/call_1.json", "elsewhere/x.sqlite3",
])
def test_patterns(rel):
    assert ignored(rel), rel


def test_fixtures_are_not_ignored():
    assert not ignored("fixtures/transcripts/syn_001.json")
    assert not ignored("config/call_analytics.yaml")


def test_unignored_path_is_reported():
    data = load_config().data
    data = {**data, "paths": {**data["paths"], "transcripts": "fixtures/redacted_out"}}
    bad = Config(data).unignored_data_paths()
    assert [p.relative_to(REPO_ROOT).as_posix() for p in bad] == ["fixtures/redacted_out"]
