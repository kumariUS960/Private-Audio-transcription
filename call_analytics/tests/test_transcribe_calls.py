"""M2b: per-channel and mono-mix transcription, roles, merging, hold time, stage behaviour."""
import json

import numpy as np
import pytest
import soundfile as sf

from call_analytics.ingest import ingest, make_source, synthetic_audio_marker
from call_analytics.manifest import Manifest
from call_analytics.schemas import transcript_errors
from call_analytics.transcribe_calls import merge, run_transcription, to_segments, transcribe_audio
from call_analytics.audio import read_audio

from .test_audio import quiet, tone

SR = 16000


def stereo_file(path, agent, customer, sr=SR):
    n = max(len(agent), len(customer))
    sf.write(path, np.stack([np.pad(agent, (0, n - len(agent))), np.pad(customer, (0, n - len(customer)))], axis=1),
             sr, subtype="PCM_16")
    return path


class FakeAsr:
    """Returns segments placed where the channel is loud, so timings match the audio."""

    def __init__(self, extra=None):
        self.calls = []
        self.extra = extra or []

    def __call__(self, wav, hotwords):
        import io
        from call_analytics.audio import speech_intervals
        x, sr = sf.read(io.BytesIO(wav), dtype="float32")
        self.calls.append({"sr": sr, "seconds": len(x) / sr, "hotwords": hotwords})
        segs = [{"speaker": "S1", "start": a, "end": b, "text": f"words {i}"}
                for i, (a, b) in enumerate(speech_intervals(x, sr, -45))]
        return segs + self.extra


def two_party(tmp_path, name="call.wav", hold=15.0, sr=SR):
    agent = np.concatenate([tone(3, sr=sr), quiet(hold + 4, sr=sr), tone(2, sr=sr)])
    customer = np.concatenate([quiet(3 + hold, sr=sr), tone(4, 330, sr=sr), quiet(2, sr=sr)])
    return stereo_file(tmp_path / name, agent, customer, sr)


def test_per_channel_roles_and_merge(make_config, tmp_path):
    cfg = make_config()
    asr = FakeAsr()
    speakers, segs, notes = transcribe_audio(read_audio(two_party(tmp_path)), cfg, asr, "per_channel")
    assert [(s["id"], s["role"], s["channel"], s["role_source"]) for s in speakers] == \
        [(0, "agent", 0, "channel"), (1, "customer", 1, "channel")]
    assert [s["speaker"] for s in segs] == [0, 1, 0]                    # agent, customer, agent
    assert [s["start"] for s in segs] == sorted(s["start"] for s in segs)
    assert all(s["model_speaker"] == 0 for s in segs)
    assert len(asr.calls) == 2 and asr.calls[0]["hotwords"] == cfg.hotwords() and notes == []


def test_channel_mapping_from_config(make_config, tmp_path):
    cfg = make_config()
    cfg.data["channels"]["agent_channel"] = 1
    speakers, segs, _ = transcribe_audio(read_audio(two_party(tmp_path)), cfg, FakeAsr(), "per_channel")
    assert speakers[0] == {"id": 0, "role": "agent", "role_source": "channel", "channel": 1}
    assert segs[0]["speaker"] == 1                         # channel 0 speaks first and is now the customer


def test_silent_channel_is_not_sent(make_config, tmp_path):
    asr = FakeAsr()
    path = stereo_file(tmp_path / "one.wav", tone(3), quiet(3))
    speakers, segs, notes = transcribe_audio(read_audio(path), make_config(), asr, "per_channel")
    assert len(asr.calls) == 1 and "customer channel 1 silent" in notes[0]
    assert {s["speaker"] for s in segs} == {0}


def test_mono_mix(make_config, tmp_path):
    asr = FakeAsr()
    speakers, segs, _ = transcribe_audio(read_audio(two_party(tmp_path)), make_config(), asr, "mono_mix")
    assert len(asr.calls) == 1
    assert speakers == [{"id": 0, "role": "unknown", "role_source": "model", "channel": None}]
    assert all("model_speaker" not in s for s in segs)
    mono = tmp_path / "mono.wav"
    sf.write(mono, tone(2), SR)
    transcribe_audio(read_audio(mono), make_config(), FakeAsr(), "mono_mix")          # mono is fine here
    with pytest.raises(ValueError, match="stereo"):
        transcribe_audio(read_audio(mono), make_config(), FakeAsr(), "per_channel")


def test_tags_and_clamping():
    raw = [{"speaker": "S2", "start": 1, "end": 2, "text": "hello"},
           {"speaker": "S1", "start": 3, "end": 9, "text": "[Music]"},
           {"speaker": "S1", "start": 8, "end": 12, "text": "late"}]
    segs = to_segments(raw, 1, 10.0, {"[Music]"})
    assert segs[0] == {"start": 1, "end": 2, "speaker": 1, "text": "hello", "model_speaker": 1}
    assert segs[1]["speaker"] is None and "model_speaker" not in segs[1]
    assert segs[2]["end"] == 10.0                                          # clamped to the audio
    both = merge([dict(segs[1])], [dict(segs[1])])
    assert len(both) == 1                                                   # same tag on both channels once


def stage(make_config, tmp_path, files, mode="per_channel", marker=False):
    cfg = make_config()
    cfg.data["asr"]["transcription_mode"] = mode
    incoming = cfg.path("incoming")
    incoming.mkdir(parents=True, exist_ok=True)
    for f in files:
        f.rename(incoming / f.name)
        if marker:
            (incoming / (f.name + ".synthetic.json")).write_text('{"synthetic_audio": true}')
    m = Manifest(cfg.path("manifest_db"))
    ingest(make_source(cfg), m, cfg.path("data_dir") / "downloads")
    return cfg, m


def test_stage_writes_valid_raw_transcripts(make_config, tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    cfg, m = stage(make_config, tmp_path, [two_party(src), two_party(src, "call_8k.wav", sr=8000)], marker=True)
    s = run_transcription(cfg, m, asr=FakeAsr(), workers=2)
    assert (s.done, s.failed) == (2, 0) and m.counts()["transcribed"] == 2
    for row in m.rows():
        assert row["origin"] == "synthetic_audio" and row["synthetic"] == 1
        doc = json.loads((cfg.path("raw_transcripts") / f"{row['file_id']}.json").read_text())
        assert transcript_errors(doc, cfg.get("non_speech_tags")) == []
        assert [s["id"] for s in doc["segments"]] == list(range(len(doc["segments"])))     # numbered after the merge
        assert doc["origin"] == "synthetic_audio" and doc["processing"]["redaction"] is None
        assert doc["processing"]["transcription_mode"] == "per_channel"
        assert doc["stats"]["hold_method"] == "both_silent"
        assert abs(doc["stats"]["hold_time_s"] - 15.0) < 0.2
        assert doc["stats"]["agent_talk_s"] > 4 and doc["stats"]["customer_talk_s"] > 3
    rates = sorted(json.loads(p.read_text())["audio"]["sample_rate_hz"] for p in cfg.path("raw_transcripts").glob("*.json"))
    assert rates == [8000, 16000]
    assert run_transcription(cfg, m, asr=FakeAsr()).done == 0                     # nothing left
    m.close()


def test_music_tags_win_over_silence(make_config, tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    cfg, m = stage(make_config, tmp_path, [two_party(src)])
    asr = FakeAsr(extra=[{"speaker": "S1", "start": 4.0, "end": 10.0, "text": "[Music]"}])
    run_transcription(cfg, m, asr=asr)
    row = next(m.rows())
    doc = json.loads((cfg.path("raw_transcripts") / f"{row['file_id']}.json").read_text())
    assert doc["stats"]["hold_method"] == "music_tags" and doc["stats"]["hold_time_s"] == 6.0
    assert row["origin"] == "real"                                     # no marker file
    m.close()


def test_mono_file_fails_clearly_and_others_continue(make_config, tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    mono = src / "mono.wav"
    sf.write(mono, tone(2), SR)
    cfg, m = stage(make_config, tmp_path, [mono, two_party(src)])
    s = run_transcription(cfg, m, asr=FakeAsr(), workers=1)
    assert (s.done, s.failed) == (1, 1)
    failed = [r for r in m.rows() if r["status"] == "failed"][0]
    assert failed["failed_stage"] == "transcribe" and "mono_mix" in failed["error"]
    m.close()


def test_asr_error_marks_failed_then_retry_works(make_config, tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    cfg, m = stage(make_config, tmp_path, [two_party(src)])

    def broken(wav, hotwords):
        raise RuntimeError("gateway down")
    assert run_transcription(cfg, m, asr=broken).failed == 1
    assert run_transcription(cfg, m, asr=FakeAsr()).done == 1
    m.close()


def test_marker_must_say_synthetic_audio(tmp_path):
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"x")
    assert not synthetic_audio_marker(wav)
    (tmp_path / "a.wav.synthetic.json").write_text('{"synthetic_audio": false}')
    assert not synthetic_audio_marker(wav)
    (tmp_path / "a.wav.synthetic.json").write_text("not json")
    assert not synthetic_audio_marker(wav)
    (tmp_path / "a.wav.synthetic.json").write_text('{"synthetic_audio": true}')
    assert synthetic_audio_marker(wav)


def test_old_manifest_gets_origin_column(tmp_path):
    import sqlite3
    db = tmp_path / "old.sqlite"
    m = Manifest(db)
    m.close()
    conn = sqlite3.connect(db)
    conn.execute("ALTER TABLE manifest DROP COLUMN origin")
    conn.execute("INSERT INTO manifest (file_id, file_name, sha256, size, source_type, source_ref, synthetic, "
                 "status, created_at, updated_at) VALUES ('f','f','" + "a" * 64 + "',1,'fixture','f',1,'new','t','t')")
    conn.commit()
    conn.close()
    m = Manifest(db)
    assert m.get("f")["origin"] == "synthetic_text"
    m.close()


def test_trailing_and_leading_silence_not_counted(make_config, tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    agent = np.concatenate([quiet(5), tone(3), quiet(15), quiet(4), tone(2), quiet(25)])
    customer = np.concatenate([quiet(5), quiet(3 + 15), tone(4, 330), quiet(2), quiet(25)])
    cfg, m = stage(make_config, tmp_path, [stereo_file(src / "edges.wav", agent, customer)])
    run_transcription(cfg, m, asr=FakeAsr())
    row = next(m.rows())
    doc = json.loads((cfg.path("raw_transcripts") / f"{row['file_id']}.json").read_text())
    assert doc["stats"]["hold_method"] == "both_silent"
    assert abs(doc["stats"]["hold_time_s"] - 15.0) < 0.2           # not 5 + 15 + 25
    m.close()


def test_backend_label_from_the_gateway(make_config):
    """A model_info.backend label wins over the model name (the mock ASR shares the real name)."""
    import httpx
    from call_analytics.llm import gateway_backend
    cfg = make_config()
    rows = [{"model_name": "vibevoice-asr", "litellm_params": {"model": "openai/vibevoice"},
             "model_info": {"backend": "mock-vibevoice"}}]
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"data": rows})))
    assert gateway_backend(cfg, "k", client, alias="vibevoice-asr") == "mock-vibevoice"
    rows[0]["model_info"] = {"id": "x"}
    assert gateway_backend(cfg, "k", client, alias="vibevoice-asr") == "vibevoice"


def test_gateway_config_labels_the_mock_asr():
    import yaml
    from call_analytics.config import REPO_ROOT
    models = yaml.safe_load((REPO_ROOT / "gateway" / "litellm_config.yaml").read_text())["model_list"]
    asr = next(m for m in models if m["model_name"] == "vibevoice-asr")
    if ":8001" in asr["litellm_params"]["api_base"]:                 # still pointing at the mock
        assert "mock" in asr["model_info"]["backend"]
