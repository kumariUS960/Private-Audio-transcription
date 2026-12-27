"""Sample calls on the Transcribe page: only synthetic calls with audio are listed."""
import json
import sys

from call_analytics.config import REPO_ROOT

sys.path[:0] = [str(REPO_ROOT / "app"), str(REPO_ROOT / "app" / "dashboard")]

import sample_calls  # noqa: E402


def write(run, name, synthetic, audio=True):
    (run / "restricted" / "raw").mkdir(parents=True, exist_ok=True)
    (run / "incoming").mkdir(exist_ok=True)
    doc = {"synthetic": synthetic, "source": {"file_name": name},
           "segments": [{"start": 0, "end": 1, "speaker": None, "text": "[Silence]"},
                        {"start": 1, "end": 2, "speaker": 1, "text": "Hello"}]}
    (run / "restricted" / "raw" / f"{name}.json").write_text(json.dumps(doc), encoding="utf-8")
    if audio:
        (run / "incoming" / name).write_bytes(b"RIFF")


def test_only_synthetic_calls_with_audio_are_listed(tmp_path):
    write(tmp_path, "ok.wav", True)
    write(tmp_path, "real.wav", False)
    write(tmp_path, "gone.wav", True, audio=False)
    calls = sample_calls.samples(tmp_path)
    assert list(calls) == ["ok.wav"]
    assert [(t["speaker"], t["text"]) for t in calls["ok.wav"][1]] == [("Customer", "Hello")]


def test_no_saved_results_is_empty(tmp_path):
    assert sample_calls.samples(tmp_path) == {}
