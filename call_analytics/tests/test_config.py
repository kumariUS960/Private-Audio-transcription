import logging

import pytest

from call_analytics.config import REPO_ROOT, ConfigError, load_config


def test_real_config_loads():
    cfg = load_config()
    assert cfg.agent_channel == 0 and cfg.customer_channel == 1
    assert cfg.get("asr.transcription_mode") == "per_channel"
    assert cfg.get("hold.silence_threshold_s") == 10
    assert cfg.path("incoming") == REPO_ROOT / "data" / "incoming"
    assert "refund" in cfg.hotwords()
    assert not any(h.startswith("#") for h in cfg.hotwords())


def test_missing_key_gives_default_or_error(make_config):
    cfg = make_config()
    assert cfg.get("no.such.key", 5) == 5
    with pytest.raises(ConfigError):
        cfg.require("no.such.key")


@pytest.mark.parametrize("key,value", [
    ("channels.agent_channel", 2),
    ("asr.transcription_mode", "stereo"),
    ("ingest.source_type", "ftp"),
    ("hold.silence_threshold_s", 0),
])
def test_bad_values_rejected(make_config, key, value):
    with pytest.raises(ConfigError):
        make_config(**{key: value})


def test_agent_channel_one_swaps_customer(make_config):
    cfg = make_config(**{"channels.agent_channel": 1})
    assert (cfg.agent_channel, cfg.customer_channel) == (1, 0)


def test_unconfirmed_channel_warning(make_config, caplog):
    with caplog.at_level(logging.WARNING, logger="call_analytics"):
        make_config().warn_unconfirmed()
    assert "NOT confirmed" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="call_analytics"):
        make_config(**{"channels.confirmed": True}).warn_unconfirmed()
    assert caplog.text == ""


def test_extensions_normalised(make_config):
    assert make_config(**{"ingest.extensions": ["WAV", ".Flac"]}).extensions() == {".wav", ".flac"}
