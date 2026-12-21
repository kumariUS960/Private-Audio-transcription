"""The analysis stage: prompt, evidence checks, batch run, re-analysis."""
import json

import pytest
from jsonschema import Draft202012Validator

from call_analytics.analyse import (analysis_schema, check_evidence, find_quote, flags_for, load_rubric,
                                    run_analysis)
from call_analytics.analysis_eval import evaluate_analysis
from call_analytics.classify import load_scenarios
from call_analytics.config import REPO_ROOT, load_config
from call_analytics.llm import LLMClient
from call_analytics.prompts import build_messages

from .conftest import FakeClient

CFG = load_config()
RUBRIC = load_rubric(CFG)
SCENARIOS = load_scenarios(CFG)
DOC = json.loads((REPO_ROOT / "fixtures" / "transcripts" / "syn_001.json").read_text())


# ---- prompt ------------------------------------------------------------------------
def test_prompt_has_rubric_word_for_word_and_the_transcript():
    system, user = build_messages(DOC, RUBRIC)
    text = user["content"]
    for level in RUBRIC["levels"]:
        assert f"- {level['name']}: {level['description']}" in text
    assert f"version {RUBRIC['version']}" in text
    assert "[0.00]" not in text and "AGENT: Good morning" in text
    assert "NON-SPEECH: [Music]" in text
    assert "never judge, rank or name the agent" in system["content"]


def test_prompt_has_no_expected_labels():
    text = json.dumps(build_messages(DOC, RUBRIC))
    assert "customer_mood" not in text and "expected" not in text.lower()


def test_severity_enum_from_config():
    schema = analysis_schema(RUBRIC)
    assert schema["properties"]["problems"]["items"]["properties"]["severity"]["enum"] == \
        ["Critical", "High", "Medium", "Low"]
    assert "scenario" not in schema["properties"]                   # M5 adds it


# ---- evidence checks ----------------------------------------------------------------
SEGS = [{"start": 1.0, "end": 2.0, "speaker": 1, "text": "Hi, it's <PERSON>. My card was charged  twice!"},
        {"start": 3.0, "end": 4.0, "speaker": 0, "text": "I’m sorry to hear that."}]


@pytest.mark.parametrize("quote,expected", [
    ("My card was charged  twice!", "exact"),
    ("it's <PERSON>", "exact"),
    ("my card was charged twice", "normalised"),        # case, spacing, punctuation
    ("I'm sorry to hear that", "normalised"),           # curly apostrophe
    ("my card was charged three times", "not_found"),
    ("charged twice. I'm sorry", "not_found"),          # across two lines
    ("", "not_found"),
])
def test_find_quote(quote, expected):
    assert find_quote(quote, SEGS)[0] == expected


def analysis_with(quote="My card was charged", start=1.0, sentiment_quote="My card was charged", reason_words=16):
    point = {"score": 0, "evidence": sentiment_quote}
    return {"call_reason": " ".join(["word"] * reason_words),
            "problems": [{"description": "d", "severity": "High", "evidence": {"quote": quote, "start": start}}],
            "resolution": {"steps": [], "outcome": "resolved_on_call", "confirmed_with_customer": True},
            "agent_behaviours": {}, "sentiment": {"start": point, "middle": point, "end": point}}


def doc_with(segs):
    return {"speakers": [{"id": 0, "role": "agent"}, {"id": 1, "role": "customer"}], "segments": segs}


def test_checks_carry_the_segment_id_and_time_range():
    import copy
    doc = doc_with(copy.deepcopy(SEGS))
    for i, s in enumerate(doc["segments"]):
        s["id"] = 10 + i                                            # ids need not equal positions
    a = analysis_with("I'm sorry to hear that", 3.0, "My card was charged")
    checks = {c["path"]: c for c in check_evidence(a, doc)}
    assert checks["problems/0/evidence"]["segment_id"] == 11
    assert checks["sentiment/start/evidence"]["segment_id"] == 10
    for c in checks.values():
        seg = next(s for s in doc["segments"] if s["id"] == c["segment_id"])
        assert (c["segment_start"], c["segment_end"]) == (seg["start"], seg["end"])
    bad = check_evidence(analysis_with("never said", 1.0, "I'm sorry to hear that"), doc)    # wrong speaker + not found
    assert {c["match"] for c in bad} == {"not_found", "wrong_speaker"}
    assert all("segment_id" not in c and "segment_end" not in c for c in bad)
    plain = check_evidence(a, doc_with(copy.deepcopy(SEGS)))                      # no ids: position
    assert {c["segment_id"] for c in plain} == {0, 1}


def test_evidence_checks_and_flags():
    a = analysis_with()
    checks = check_evidence(a, doc_with(SEGS))
    assert [c["match"] for c in checks] == ["exact"] * 4 and all(c.get("start_ok", True) for c in checks)
    assert flags_for(a, checks) == []

    a = analysis_with(quote="charged three times", start=1.0, sentiment_quote="sorry to hear that", reason_words=9)
    flags = flags_for(a, check_evidence(a, doc_with(SEGS)))
    assert "quote_not_found: problems/0/evidence" in flags
    assert "quote_wrong_speaker: sentiment/start/evidence" in flags          # an agent line as customer mood
    assert "call_reason_length: 9 words (want 15 to 20)" in flags

    a = analysis_with(start=30.0)
    assert "quote_start_mismatch: problems/0/evidence" in flags_for(a, check_evidence(a, doc_with(SEGS)))


def test_quotes_are_checked_against_redacted_text():
    redacted = [{"start": 1.0, "end": 2.0, "speaker": 1, "text": "Hi, it's <PERSON>."}]
    assert find_quote("it's Daniel Okafor", redacted)[0] == "not_found"
    assert find_quote("it's <PERSON>", redacted)[0] == "exact"


# ---- batch stage --------------------------------------------------------------------
def test_stage_analyses_all_redacted_calls(redacted_fixtures, tmp_path):
    cfg, m = redacted_fixtures
    import shutil
    shutil.rmtree(cfg.path("raw_transcripts"))           # proves the stage never reads the raw folder
    fake = FakeClient()
    s = run_analysis(cfg, m, llm=LLMClient(cfg, client=fake), workers=3)
    assert (s.done, s.failed) == (12, 0)
    assert m.counts()["analysed"] == 12
    schema = analysis_schema(RUBRIC)
    for path in sorted(cfg.path("analysis").glob("*.json")):
        a = json.loads(path.read_text())
        llm_part = {k: v for k, v in a.items() if k not in ("call_id", "meta", "scenario")}
        assert list(Draft202012Validator(schema).iter_errors(llm_part)) == []
        meta = a["meta"]
        assert a["call_id"] == path.stem and meta["synthetic"] is True
        assert meta["quotes_found"] == meta["quotes_total"] > 0
        assert meta["severity_rubric_version"] == RUBRIC["version"] and meta["attempts"] == 1
        assert a["scenario"] in SCENARIOS.names and list(a)[:3] == ["call_id", "call_reason", "scenario"]
        assert meta["scenario"]["list_version"] == SCENARIOS.version and meta["scenario"]["attempts"] == 1
    assert run_analysis(cfg, m, llm=LLMClient(cfg, client=fake)).done == 0          # nothing left

    report = evaluate_analysis(cfg.path("analysis"), [l["name"] for l in RUBRIC["levels"]], SCENARIOS)
    assert len(report.rows) == 12 and report.not_in_list == []
    assert len(report.missing) == 90 and min(report.missing) == "syn_013"      # generated calls, not loaded here
    assert len(report.scenarios_seen) == 12 and 0 <= report.other_share <= 1
    assert f"Calls in Other: " in report.markdown()
    assert "in Other" in s.line()
    assert report.quotes_found == report.quotes_total


def test_stage_retries_then_fails_and_rerun_recovers(redacted_fixtures, mock_llm):
    cfg, m = redacted_fixtures
    broken = FakeClient(lambda body: "not json")
    s = run_analysis(cfg, m, limit=2, llm=LLMClient(cfg, client=broken), workers=1)
    assert (s.done, s.failed) == (0, 2)
    assert len(broken.requests) == 10                                   # 5 attempts per call
    row = m.get("syn_001")
    assert row["status"] == "failed" and row["failed_stage"] == "analyse" and "5 attempts" in row["error"]

    s = run_analysis(cfg, m, llm=LLMClient(cfg, client=FakeClient()))
    assert (s.done, s.failed) == (12, 0)


def test_retry_recorded_in_meta(redacted_fixtures, monkeypatch, mock_llm):
    cfg, m = redacted_fixtures
    monkeypatch.setenv("MOCK_LLM_BAD", "1")
    run_analysis(cfg, m, limit=1, llm=LLMClient(cfg, client=FakeClient(mock_llm.respond)))
    meta = json.loads((cfg.path("analysis") / "syn_001.json").read_text())["meta"]
    assert (meta["attempts"], meta["temperature"]) == (2, 0.1) and len(meta["failed_attempts"]) == 1


def test_refuses_unredacted_transcript(redacted_fixtures):
    cfg, m = redacted_fixtures
    path = cfg.path("transcripts") / "syn_001.json"
    doc = json.loads(path.read_text())
    doc["processing"]["redaction"] = None
    path.write_text(json.dumps(doc))
    s = run_analysis(cfg, m, limit=1, llm=LLMClient(cfg, client=FakeClient()))
    assert s.failed == 1 and "not redacted" in m.get("syn_001")["error"]


def test_reanalyse(redacted_fixtures):
    cfg, m = redacted_fixtures
    run_analysis(cfg, m, llm=LLMClient(cfg, client=FakeClient()))
    fake = FakeClient()
    s = run_analysis(cfg, m, llm=LLMClient(cfg, client=fake), reanalyse=True)
    assert s.done == 12 and len(fake.requests) == 24              # extraction + scenario per call
    assert m.counts()["analysed"] == 12


# ---- calls without customer speech or with unknown roles ------------------------------
from call_analytics.analyse import analyse_call, speech_status, without_sentiment  # noqa: E402


def doc_variant(kind):
    doc = json.loads(json.dumps(DOC))
    if kind == "no_customer":
        doc["segments"] = [s for s in doc["segments"] if s["speaker"] != 1]
    elif kind == "unknown":
        doc["speakers"] = [{"id": 0, "role": "unknown", "role_source": "model", "channel": None},
                           {"id": 1, "role": "unknown", "role_source": "model", "channel": None}]
    return doc


def test_speech_status():
    assert speech_status(DOC) == "customer_present"
    assert speech_status(doc_variant("no_customer")) == "no_customer_speech"
    assert speech_status(doc_variant("unknown")) == "roles_unknown"


@pytest.mark.parametrize("kind, status", [("no_customer", "no_customer_speech"), ("unknown", "roles_unknown")])
def test_no_sentiment_when_no_customer_or_unknown_roles(make_config, kind, status):
    fake = FakeClient()
    llm = LLMClient(make_config(), client=fake)
    schema = analysis_schema(RUBRIC)
    a = analyse_call(doc_variant(kind), llm, RUBRIC, schema)
    sent = fake.requests[0]
    assert "sentiment" not in sent["response_format"]["json_schema"]["schema"]["properties"]
    assert "sentiment" not in sent["response_format"]["json_schema"]["schema"]["required"]
    assert "- sentiment:" not in sent["messages"][1]["content"] and "no sentiment field" in sent["messages"][1]["content"]
    assert a["sentiment"] is None and a["meta"]["speech"] == status
    assert status in a["meta"]["flags"]
    assert not any("wrong_speaker" in f for f in a["meta"]["flags"])
    assert not any(c["path"].startswith("sentiment") for c in a["meta"]["evidence_checks"])


def test_customer_present_keeps_sentiment(make_config):
    a = analyse_call(DOC, LLMClient(make_config(), client=FakeClient()), RUBRIC, analysis_schema(RUBRIC))
    assert a["sentiment"] and a["meta"]["speech"] == "customer_present" and a["meta"]["flags"] == []


def test_without_sentiment_schema():
    s = without_sentiment(analysis_schema(RUBRIC))
    assert "sentiment" not in s["properties"] and "sentiment" not in s["required"]
    assert "sentiment" in analysis_schema(RUBRIC)["properties"]          # original untouched
