"""Evaluation page scoring: silence markers are not words, and only synthetic calls with a script are scored."""
import json
import sys

from call_analytics.config import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "app" / "dashboard"))

import evaluation_page  # noqa: E402


def test_score(tmp_path):
    raw, scripts = tmp_path / "restricted" / "raw", tmp_path / "scripts"
    raw.mkdir(parents=True)
    scripts.mkdir()
    (scripts / "syn_001.json").write_text(json.dumps({"segments": [{"speaker": 0, "text": "Hello, how are you?"}]}))
    for name, synthetic in (("syn_001.wav", True), ("syn_999.wav", True), ("real.wav", False)):
        doc = {"synthetic": synthetic, "source": {"file_name": name},
               "segments": [{"speaker": None, "text": "[Silence]"}, {"speaker": 0, "text": "hello how is you"}]}
        (raw / f"{name}.json").write_text(json.dumps(doc))
    assert evaluation_page.score(tmp_path, scripts) == [
        {"call": "syn_001", "words": 4, "errors": 1, "wer": 0.25, "cpwer": 0.25}]
