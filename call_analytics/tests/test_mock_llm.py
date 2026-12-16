"""The mock LLM: valid, transcript-driven, and blind to the expected labels."""
import builtins
import json
import pathlib

import pytest
from jsonschema import Draft202012Validator

from call_analytics.analyse import analysis_schema, check_evidence, load_rubric
from call_analytics.config import REPO_ROOT, load_config
from call_analytics.prompts import build_messages

FIXTURES = sorted((REPO_ROOT / "fixtures" / "transcripts").glob("*.json"))
CFG = load_config()
RUBRIC = load_rubric(CFG)
SCHEMA = analysis_schema(RUBRIC)


def ask(mock_llm, doc, temperature=0.0):
    body = {"model": "mock-llm", "temperature": temperature, "messages": build_messages(doc, RUBRIC),
            "response_format": {"type": "json_schema", "json_schema": {"name": "call_analysis", "schema": SCHEMA}}}
    return mock_llm.respond(body)


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_answers_are_valid_and_quotes_real(mock_llm, path):
    doc = json.loads(path.read_text())
    out = json.loads(ask(mock_llm, doc))
    assert list(Draft202012Validator(SCHEMA).iter_errors(out)) == []
    assert 15 <= len(out["call_reason"].split()) <= 20
    checks = check_evidence(out, doc)
    assert all(c["match"] == "exact" for c in checks), checks
    assert all(c.get("start_ok", True) for c in checks)


def test_reads_no_files(mock_llm, monkeypatch):
    doc = json.loads(FIXTURES[0].read_text())

    def refuse(*a, **k):
        raise AssertionError("the mock LLM tried to read a file")
    monkeypatch.setattr(builtins, "open", refuse)
    monkeypatch.setattr(pathlib.Path, "read_text", refuse)
    monkeypatch.setattr(pathlib.Path, "read_bytes", refuse)
    json.loads(ask(mock_llm, doc))
    source = (REPO_ROOT / "gateway" / "mock_llm.py")
    monkeypatch.undo()
    text = source.read_text()
    assert "dialogues.yaml" not in text and "import yaml" not in text and "labels.yaml" not in text


def test_answer_follows_the_transcript(mock_llm):
    doc = json.loads(FIXTURES[5].read_text())        # syn_006, a calm plan change
    calm = json.loads(ask(mock_llm, doc))
    for seg in doc["segments"]:
        if seg["speaker"] == 1:
            seg["text"] = "I am not happy, you charged me twice and I want a refund."
    angry = json.loads(ask(mock_llm, doc))
    assert calm["problems"][0]["severity"] != "Critical"
    assert angry["problems"][0]["severity"] == "Critical"
    assert angry["sentiment"]["start"]["score"] < calm["sentiment"]["start"]["score"]


def test_bad_mode_breaks_only_temperature_zero(mock_llm, monkeypatch):
    doc = json.loads(FIXTURES[0].read_text())
    monkeypatch.setenv("MOCK_LLM_BAD", "1")
    with pytest.raises(json.JSONDecodeError):
        json.loads(ask(mock_llm, doc, temperature=0.0))
    json.loads(ask(mock_llm, doc, temperature=0.1))


def test_no_schema_no_json(mock_llm):
    assert not mock_llm.respond({"messages": [{"role": "user", "content": "hi"}]}).startswith("{")


def test_http_app(mock_llm):
    """The real HTTP endpoint, as the gateway calls it (plain and streamed)."""
    from fastapi.testclient import TestClient
    doc = json.loads(FIXTURES[0].read_text())
    body = {"model": "mock-llm", "temperature": 0, "messages": build_messages(doc, RUBRIC),
            "response_format": {"type": "json_schema", "json_schema": {"name": "call_analysis", "schema": SCHEMA}}}
    client = TestClient(mock_llm.create_app())
    assert client.get("/v1/models").json()["data"][0]["id"] == "mock-llm"
    r = client.post("/v1/chat/completions", json=body)
    assert r.status_code == 200
    out = json.loads(r.json()["choices"][0]["message"]["content"])
    assert list(Draft202012Validator(SCHEMA).iter_errors(out)) == []
    r = client.post("/v1/chat/completions", json={**body, "stream": True})
    chunks = [json.loads(l[6:]) for l in r.text.splitlines() if l.startswith("data: {")]
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"        # LiteLLM needs this chunk
