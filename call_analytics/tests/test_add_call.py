import yaml

from call_analytics import add_call as ac
from call_analytics import dashboard_data as dd
from call_analytics.config import REPO_ROOT, load_config
from call_analytics.redact import Redactor

SEGMENTS = [
    {"speaker": "S1", "start": 0.0, "end": 4.0, "text": "Good morning, customer care. How can I help?"},
    {"speaker": "S2", "start": 4.5, "end": 9.0, "text": "I was charged twice and I want a refund. I am not happy."},
    {"speaker": "S1", "start": 9.5, "end": 14.0, "text": "I'm sorry. Let me check the payment and raise it with billing."},
    {"speaker": "S2", "start": 14.5, "end": 17.0, "text": "Great, thank you."},
]


def test_add_call_stores_a_redacted_call_and_replaces_it(tmp_path):
    raw = yaml.safe_load((REPO_ROOT / "config" / "call_analytics.yaml").read_text(encoding="utf-8"))
    raw["paths"]["analytics_db"] = str(tmp_path / "analytics.sqlite")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    cfg = load_config(path)
    redactor, llm = Redactor(cfg, nlp_model="en_core_web_sm"), ac.stand_in_llm(cfg)

    doc = ac.build_doc(cfg, SEGMENTS, "a.wav", b"audio-one", "S1", "vibevoice-asr")
    result = ac.add_call(cfg, doc, redactor=redactor, llm=llm)
    ac.add_call(cfg, doc, redactor=redactor, llm=llm)                     # again: replaced, not counted twice

    assert result["scenario"] == "Payment or double charge"
    assert result["backend"] == "mock-llm"
    assert dd.origin_options(ac.db_path(cfg)) == (["synthetic_audio"], "synthetic_audio")
    view = dd.load_view(ac.db_path(cfg), "synthetic_audio", None, 5)
    assert view.agg["summary"]["calls_analysed"]["value"] == 1
    ac.clear(cfg)
    assert dd.origin_options(ac.db_path(cfg)) == ([], None)
